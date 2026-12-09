#!/usr/bin/env python3
"""Verify H14 single-kernel biased linear and matmul+const-bias(+relu) fusion."""

import json
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "research"))

import test_h14_parity  # noqa: E402

COMPILER = Path(sys.argv[1]).resolve()
ORACLES = ROOT / "research/oracles/h14"


def make_blob(arrays_raw):
    buf = bytearray(64)
    buf[0] = 1
    buf[4] = 2
    offsets = []
    for raw in arrays_raw:
        off = len(buf)
        offsets.append(off)
        hdr = bytearray(64)
        struct.pack_into("<I", hdr, 0, 0xDEADBEEF)
        hdr[4] = 1
        struct.pack_into("<I", hdr, 8, 2)
        struct.pack_into("<I", hdr, 12, len(raw))
        struct.pack_into("<I", hdr, 16, off + 64)
        buf.extend(hdr)
        buf.extend(raw)
    return bytes(buf), offsets


def pattern_fp16(count, seed):
    out = bytearray(count * 2)
    for i in range(count):
        bits = 0x2C00 | ((i * 29 + seed * 7 + 1) & 0x0FFF)
        struct.pack_into("<H", out, i * 2, bits)
    return bytes(out)


def compile_mil(mil_text, model_root, output, target="H14", fmt="anec", schedule="per-op"):
    mil_path = model_root / "model.mil"
    mil_path.write_text(mil_text)
    cmd = [
        str(COMPILER),
        "--mil",
        str(mil_path),
        "--model-root",
        str(model_root),
        "--target",
        target,
        "--format",
        fmt,
        "--output",
        str(output),
    ]
    if schedule is not None:
        cmd.extend(["--schedule", schedule])
    return subprocess.run(cmd, capture_output=True, text=True)


def task_registers(task_bytes):
    words = struct.unpack(f"<{len(task_bytes) // 4}I", task_bytes)
    cursor = 8 + (1 if (words[7] & 3) == 3 else 0)
    regs = {}
    while cursor < len(words):
        header = words[cursor]
        cursor += 1
        base = header & 0x7FFF
        if header & 0x80000000:
            mask = (header >> 15) & 0xFFFF
            regs[base * 4] = words[cursor]
            cursor += 1
            for bit in range(16):
                if (mask >> bit) & 1:
                    regs[(base + 1 + bit) * 4] = words[cursor]
                    cursor += 1
        else:
            count = ((header >> 15) & 0x3F) + 1
            for idx in range(count):
                regs[(base + idx) * 4] = words[cursor]
                cursor += 1
    return regs


def load_program(output_dir, fmt):
    manifest = json.loads((output_dir / "manifest.json").read_text())
    if fmt == "anec":
        tasks, constants = test_h14_parity.anec_contents(
            (output_dir / "program-0.anec").read_bytes()
        )[:2]
        return manifest, tasks, constants
    payload = (output_dir / "program-0.hwx").read_bytes()
    sections, _ = test_h14_parity.unpack_commands(payload)[:2]
    text = sections["__TEXT", "__text"]
    const = sections["__TEXT", "__const"]
    tasks = test_h14_parity.split_h14_tasks(
        payload[text["offset"] : text["offset"] + text["size"]]
    )
    constants = payload[const["offset"] : const["offset"] + const["size"]]
    return manifest, tasks, constants


def expected_biased_constants(k_red, n_cols, w_raw, b_raw):
    chunks = n_cols // 256
    plane_span = (k_red + 1) * 16 * 2
    lane_bytes = ((chunks * plane_span) + 63) & ~63
    packed = bytearray(lane_bytes * 16)
    for chunk in range(chunks):
        chunk_off = chunk * plane_span
        start = chunk * 256
        for group in range(16):
            for lane in range(16):
                col = start + group * 16 + lane
                cur = group * lane_bytes + chunk_off + lane * 2
                packed[cur : cur + 2] = b_raw[col * 2 : col * 2 + 2]
                cur += 32
                src = col * k_red * 2
                for _ in range(k_red):
                    packed[cur : cur + 2] = w_raw[src : src + 2]
                    cur += 32
                    src += 2
    return bytes(packed), lane_bytes


def check_oracle_parity(root):
    for name, expected_fused in [
        ("chain_pair_mm_bias_d256_s64", ["a4"]),
        ("chain_pair_mm_bias_relu_d256_s64", ["a4", "r5"]),
    ]:
        oracle = json.loads((ORACLES / f"{name}.json").read_text())
        cdir = root / name
        cdir.mkdir()
        test_h14_parity.write_weights(oracle, cdir)
        for fmt in ("anec", "hwx"):
            out_dir = cdir / f"out_{fmt}"
            r = compile_mil(oracle["mil"], cdir, out_dir, fmt=fmt, schedule="chain")
            assert r.returncode == 0, f"{name} ({fmt}): {r.stdout}{r.stderr}"
            manifest, tasks, constants = load_program(out_dir, fmt)
            assert manifest["schedule"] == "chain"
            assert manifest["encoder"] == "composed-chain"
            assert manifest["taskDescriptors"] == 2
            assert manifest["fused"] == expected_fused
            test_h14_parity.assert_tasks(tasks, oracle)
            test_h14_parity.assert_constants(constants, oracle)


def check_biased_linear_and_equivalence(root):
    shapes = [
        (1, 256, 256),
        (2, 512, 256),
        (8, 512, 1024),
        (64, 256, 256),
        (64, 512, 512),
        (64, 1024, 1024),
        (64, 2048, 2048),
        (64, 4096, 2048),
    ]
    for m_rows, k_red, n_cols in shapes:
        cdir = root / f"shape_{m_rows}_{k_red}_{n_cols}"
        cdir.mkdir()
        w_raw = pattern_fp16(n_cols * k_red, m_rows + k_red)
        b_raw = pattern_fp16(n_cols, n_cols)
        blob, offs = make_blob([w_raw, b_raw])
        (cdir / "weights.bin").write_bytes(blob)
        exp_const, exp_lane = expected_biased_constants(k_red, n_cols, w_raw, b_raw)

        in_shape = f"[1, {m_rows}, {k_red}]" if m_rows > 1 else f"[1, {k_red}]"
        out_shape = f"[1, {m_rows}, {n_cols}]" if m_rows > 1 else f"[1, {n_cols}]"
        linear_mil = (
            "program(1.3)\n[buildInfo = dict<string, string>({})]\n{\n"
            f"  func main<ios18>(tensor<fp16, {in_shape}> x) {{\n"
            f'    tensor<fp16, [{n_cols}, {k_red}]> w = const()[name = string("w"), val = tensor<fp16, [{n_cols}, {k_red}]>(BLOBFILE(path = string("@model_path/weights.bin"), offset = uint64({offs[0]})))];\n'
            f'    tensor<fp16, [{n_cols}]> b = const()[name = string("b"), val = tensor<fp16, [{n_cols}]>(BLOBFILE(path = string("@model_path/weights.bin"), offset = uint64({offs[1]})))];\n'
            f'    tensor<fp16, {out_shape}> y = linear(x = x, weight = w, bias = b)[name = string("y")];\n'
            "  } -> (y);\n}\n"
        )
        for fmt in ("anec", "hwx"):
            out_dir = cdir / f"lin_{fmt}"
            r = compile_mil(linear_mil, cdir, out_dir, fmt=fmt, schedule="per-op")
            assert r.returncode == 0, f"linear {(m_rows, k_red, n_cols)} ({fmt}): {r.stdout}{r.stderr}"
            manifest, tasks, constants = load_program(out_dir, fmt)
            assert manifest["taskDescriptors"] == 2
            assert constants == exp_const
            regs = task_registers(tasks[1])
            assert regs[0x00D04] == 0x00101C10, hex(regs[0x00D04])
            for lane in range(1, 16):
                assert regs[0x0195C + (lane - 1) * 4] == lane * exp_lane
            for lane in range(16):
                assert regs[0x01998 + lane * 4] == exp_lane

        # Biased linear + relu in chain schedule matches 0x00111c10 and exact constants.
        lin_relu_mil = (
            "program(1.3)\n[buildInfo = dict<string, string>({})]\n{\n"
            f"  func main<ios18>(tensor<fp16, {in_shape}> x) {{\n"
            f'    tensor<fp16, [{n_cols}, {k_red}]> w = const()[name = string("w"), val = tensor<fp16, [{n_cols}, {k_red}]>(BLOBFILE(path = string("@model_path/weights.bin"), offset = uint64({offs[0]})))];\n'
            f'    tensor<fp16, [{n_cols}]> b = const()[name = string("b"), val = tensor<fp16, [{n_cols}]>(BLOBFILE(path = string("@model_path/weights.bin"), offset = uint64({offs[1]})))];\n'
            f'    tensor<fp16, {out_shape}> m = linear(x = x, weight = w, bias = b)[name = string("m")];\n'
            f'    tensor<fp16, {out_shape}> y = relu(x = m)[name = string("y")];\n'
            "  } -> (y);\n}\n"
        )
        out_lr = cdir / "lin_relu"
        r = compile_mil(lin_relu_mil, cdir, out_lr, fmt="anec", schedule="chain")
        assert r.returncode == 0, f"linear+relu {(m_rows, k_red, n_cols)}: {r.stdout}{r.stderr}"
        _, lr_tasks, lr_consts = load_program(out_lr, "anec")
        assert lr_consts == exp_const
        assert task_registers(lr_tasks[1])[0x00D04] == 0x00111C10

    # Verify linear(x, w, b) and commutative matmul + add(b, m) emit identical tasks & constants.
    cdir = root / "equiv"
    cdir.mkdir()
    w_raw = pattern_fp16(512 * 256, 11)
    b_raw = pattern_fp16(512, 13)
    blob, offs = make_blob([w_raw, b_raw])
    (cdir / "weights.bin").write_bytes(blob)
    lin_mil = (
        "program(1.3)\n[buildInfo = dict<string, string>({})]\n{\n"
        "  func main<ios18>(tensor<fp16, [1, 64, 256]> x) {\n"
        f'    tensor<fp16, [512, 256]> w = const()[name = string("w"), val = tensor<fp16, [512, 256]>(BLOBFILE(path = string("@model_path/weights.bin"), offset = uint64({offs[0]})))];\n'
        f'    tensor<fp16, [512]> b = const()[name = string("b"), val = tensor<fp16, [512]>(BLOBFILE(path = string("@model_path/weights.bin"), offset = uint64({offs[1]})))];\n'
        '    tensor<fp16, [1, 64, 512]> y = linear(x = x, weight = w, bias = b)[name = string("y")];\n'
        "  } -> (y);\n}\n"
    )
    mm_add_mil = (
        "program(1.3)\n[buildInfo = dict<string, string>({})]\n{\n"
        "  func main<ios18>(tensor<fp16, [1, 64, 256]> x) {\n"
        f'    tensor<fp16, [512, 256]> w = const()[name = string("w"), val = tensor<fp16, [512, 256]>(BLOBFILE(path = string("@model_path/weights.bin"), offset = uint64({offs[0]})))];\n'
        f'    tensor<fp16, [512]> b = const()[name = string("b"), val = tensor<fp16, [512]>(BLOBFILE(path = string("@model_path/weights.bin"), offset = uint64({offs[1]})))];\n'
        '    bool f = const()[name = string("f"), val = bool(false)];\n'
        '    bool t = const()[name = string("t"), val = bool(true)];\n'
        '    tensor<fp16, [1, 64, 512]> m = matmul(transpose_x = f, transpose_y = t, x = x, y = w)[name = string("m")];\n'
        '    tensor<fp16, [1, 64, 512]> y = add(x = b, y = m)[name = string("y")];\n'
        "  } -> (y);\n}\n"
    )
    assert compile_mil(lin_mil, cdir, cdir / "lin", schedule="per-op").returncode == 0
    assert compile_mil(mm_add_mil, cdir, cdir / "mm_add", schedule="chain").returncode == 0
    _, t1, c1 = load_program(cdir / "lin", "anec")
    _, t2, c2 = load_program(cdir / "mm_add", "anec")
    assert t1 == t2 and c1 == c2


def check_refusals(root):
    cdir = root / "refusals"
    cdir.mkdir()
    w_raw = pattern_fp16(256 * 256, 1)
    b_raw = pattern_fp16(256, 2)
    b_bad = pattern_fp16(128, 3)
    b_2d = pattern_fp16(64 * 256, 4)
    blob, offs = make_blob([w_raw, b_raw, b_bad, b_2d])
    (cdir / "weights.bin").write_bytes(blob)

    # 1. H17 and H18 must still reject biased linear with linear-bias-unsupported.
    lin_mil = (
        "program(1.3)\n[buildInfo = dict<string, string>({})]\n{\n"
        "  func main<ios18>(tensor<fp16, [1, 64, 256]> x) {\n"
        f'    tensor<fp16, [256, 256]> w = const()[name = string("w"), val = tensor<fp16, [256, 256]>(BLOBFILE(path = string("@model_path/weights.bin"), offset = uint64({offs[0]})))];\n'
        f'    tensor<fp16, [256]> b = const()[name = string("b"), val = tensor<fp16, [256]>(BLOBFILE(path = string("@model_path/weights.bin"), offset = uint64({offs[1]})))];\n'
        '    tensor<fp16, [1, 64, 256]> y = linear(x = x, weight = w, bias = b)[name = string("y")];\n'
        "  } -> (y);\n}\n"
    )
    for target, prefix in [("H17", "h17"), ("H18", "h18")]:
        r = compile_mil(lin_mil, cdir, cdir / f"rej_{target}", target=target, fmt="hwx", schedule=None)
        assert r.returncode != 0
        assert f"{prefix}.linear-bias-unsupported" in r.stdout + r.stderr, r.stderr

    # 2. Wrong bias length on H14 linear.
    bad_len_mil = lin_mil.replace("tensor<fp16, [256]> b", "tensor<fp16, [128]> b").replace(
        f"tensor<fp16, [256]>(BLOBFILE(path = string(\"@model_path/weights.bin\"), offset = uint64({offs[1]})))",
        f"tensor<fp16, [128]>(BLOBFILE(path = string(\"@model_path/weights.bin\"), offset = uint64({offs[2]})))",
    )
    r = compile_mil(bad_len_mil, cdir, cdir / "rej_len", schedule="per-op")
    assert r.returncode != 0 and "h14.unsupported-program" in r.stdout + r.stderr

    # 3. Double bias: linear(x, w, b) + add(m, b) refused in chain schedule.
    double_bias_mil = (
        "program(1.3)\n[buildInfo = dict<string, string>({})]\n{\n"
        "  func main<ios18>(tensor<fp16, [1, 64, 256]> x) {\n"
        f'    tensor<fp16, [256, 256]> w = const()[name = string("w"), val = tensor<fp16, [256, 256]>(BLOBFILE(path = string("@model_path/weights.bin"), offset = uint64({offs[0]})))];\n'
        f'    tensor<fp16, [256]> b = const()[name = string("b"), val = tensor<fp16, [256]>(BLOBFILE(path = string("@model_path/weights.bin"), offset = uint64({offs[1]})))];\n'
        '    tensor<fp16, [1, 64, 256]> m = linear(x = x, weight = w, bias = b)[name = string("m")];\n'
        '    tensor<fp16, [1, 64, 256]> y = add(x = m, y = b)[name = string("y")];\n'
        "  } -> (y);\n}\n"
    )
    r = compile_mil(double_bias_mil, cdir, cdir / "rej_double_bias", schedule="chain")
    assert r.returncode != 0 and "h14.chain-unrepresentable-edge" in r.stdout + r.stderr

    # 4. Non-broadcast constant [1, 64, 256] add refused in chain schedule.
    non_bcast_mil = (
        "program(1.3)\n[buildInfo = dict<string, string>({})]\n{\n"
        "  func main<ios18>(tensor<fp16, [1, 64, 256]> x) {\n"
        f'    tensor<fp16, [256, 256]> w = const()[name = string("w"), val = tensor<fp16, [256, 256]>(BLOBFILE(path = string("@model_path/weights.bin"), offset = uint64({offs[0]})))];\n'
        f'    tensor<fp16, [1, 64, 256]> b = const()[name = string("b"), val = tensor<fp16, [1, 64, 256]>(BLOBFILE(path = string("@model_path/weights.bin"), offset = uint64({offs[3]})))];\n'
        '    bool f = const()[name = string("f"), val = bool(false)];\n'
        '    bool t = const()[name = string("t"), val = bool(true)];\n'
        '    tensor<fp16, [1, 64, 256]> m = matmul(transpose_x = f, transpose_y = t, x = x, y = w)[name = string("m")];\n'
        '    tensor<fp16, [1, 64, 256]> y = add(x = m, y = b)[name = string("y")];\n'
        "  } -> (y);\n}\n"
    )
    r = compile_mil(non_bcast_mil, cdir, cdir / "rej_non_bcast", schedule="chain")
    assert r.returncode != 0 and "h14.chain-unrepresentable-edge" in r.stdout + r.stderr

    # 5. Runtime add after matmul still refused in chain schedule.
    runtime_add_mil = (
        "program(1.3)\n[buildInfo = dict<string, string>({})]\n{\n"
        "  func main<ios18>(tensor<fp16, [1, 64, 256]> x, tensor<fp16, [1, 64, 256]> z) {\n"
        f'    tensor<fp16, [256, 256]> w = const()[name = string("w"), val = tensor<fp16, [256, 256]>(BLOBFILE(path = string("@model_path/weights.bin"), offset = uint64({offs[0]})))];\n'
        '    bool f = const()[name = string("f"), val = bool(false)];\n'
        '    bool t = const()[name = string("t"), val = bool(true)];\n'
        '    tensor<fp16, [1, 64, 256]> m = matmul(transpose_x = f, transpose_y = t, x = x, y = w)[name = string("m")];\n'
        '    tensor<fp16, [1, 64, 256]> y = add(x = m, y = z)[name = string("y")];\n'
        "  } -> (y);\n}\n"
    )
    r = compile_mil(runtime_add_mil, cdir, cdir / "rej_runtime_add", schedule="chain")
    assert r.returncode != 0 and "h14.chain-unrepresentable-edge" in r.stdout + r.stderr


def main():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        check_oracle_parity(root)
        check_biased_linear_and_equivalence(root)
        check_refusals(root)
    print(
        "H14 biased linear: PASS "
        "(2 byte-exact Apple bias oracles in anec+hwx, 8 shapes x linear(anec+hwx)+linear_relu, "
        "linear==matmul+add equivalence, 6 fail-closed refusals)"
    )


if __name__ == "__main__":
    main()

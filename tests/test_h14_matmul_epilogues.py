#!/usr/bin/env python3
"""Verify H14 single-kernel matmul/linear NE epilogue fusions (LUTs and scalar scale)."""

import hashlib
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

LUT_ORACLE_CASE = {
    "exp": "unary_exp_c64",
    "gelu": "unary_gelu_c64",
    "leaky_relu": "unary_leaky_relu_c64",
    "sigmoid": "unary_sigmoid_c64",
    "silu": "unary_silu_c64",
    "sqrt": "unary_sqrt_c64",
    "tanh": "unary_tanh_c64",
    "elu": "unary_elu_c64",
}


def make_weight_blob(n_cols, k_red):
    # Deterministic non-trivial fp16 pattern (distinct per lane and column).
    raw = bytearray(n_cols * k_red * 2)
    for idx in range(n_cols * k_red):
        # Small finite fp16 bit patterns in [0x2c00, 0x3bff].
        bits = 0x2c00 | ((idx * 17 + 3) & 0x0fff)
        struct.pack_into("<H", raw, idx * 2, bits)
    buf = bytearray(64)
    buf[0] = 1
    buf[4] = 2
    hdr = bytearray(64)
    struct.pack_into("<I", hdr, 0, 0xDEADBEEF)
    hdr[4] = 1
    struct.pack_into("<I", hdr, 8, 2)
    struct.pack_into("<I", hdr, 12, len(raw))
    struct.pack_into("<I", hdr, 16, 128)
    buf.extend(hdr)
    buf.extend(raw)
    return bytes(buf)


def compile_mil(mil_text, model_root, output, fmt="anec", schedule="chain"):
    mil_path = model_root / "model.mil"
    mil_path.write_text(mil_text)
    return subprocess.run(
        [
            str(COMPILER),
            "--mil",
            str(mil_path),
            "--model-root",
            str(model_root),
            "--target",
            "H14",
            "--format",
            fmt,
            "--schedule",
            schedule,
            "--output",
            str(output),
        ],
        capture_output=True,
        text=True,
    )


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


def epilogue_snippet(kind, out_shape, scale=None, commutative=False):
    if kind == "scale":
        if commutative:
            return (
                f'    fp16 sc = const()[name = string("sc"), val = fp16({scale})];\n'
                f'    tensor<fp16, {out_shape}> y = mul(x = sc, y = m)[name = string("y")];'
            )
        return (
            f'    fp16 sc = const()[name = string("sc"), val = fp16({scale})];\n'
            f'    tensor<fp16, {out_shape}> y = mul(x = m, y = sc)[name = string("y")];'
        )
    if kind == "gelu":
        return f'    tensor<fp16, {out_shape}> y = gelu(x = m, mode = string("EXACT"))[name = string("y")];'
    if kind == "elu":
        return f'    tensor<fp16, {out_shape}> y = elu(x = m, alpha = fp32(1.0))[name = string("y")];'
    if kind == "leaky_relu":
        return f'    tensor<fp16, {out_shape}> y = leaky_relu(x = m, alpha = fp32(0.125))[name = string("y")];'
    return f'    tensor<fp16, {out_shape}> y = {kind}(x = m)[name = string("y")];'


def build_chain_mil(m_rows, k_red, n_cols, producer_op, epilogue_code):
    in_shape = f"[1, {m_rows}, {k_red}]" if m_rows > 1 else f"[1, {k_red}]"
    out_shape = f"[1, {m_rows}, {n_cols}]" if m_rows > 1 else f"[1, {n_cols}]"
    if producer_op == "linear":
        prod = f'    tensor<fp16, {out_shape}> m = linear(x = x, weight = w)[name = string("m")];'
    else:
        prod = (
            '    bool f = const()[name = string("f"), val = bool(false)];\n'
            '    bool t = const()[name = string("t"), val = bool(true)];\n'
            f'    tensor<fp16, {out_shape}> m = matmul(transpose_x = f, transpose_y = t, x = x, y = w)[name = string("m")];'
        )
    return (
        "program(1.3)\n"
        "[buildInfo = dict<string, string>({})]\n"
        "{\n"
        f"  func main<ios18>(tensor<fp16, {in_shape}> x) {{\n"
        f'    tensor<fp16, [{n_cols}, {k_red}]> w = const()[name = string("w"), val = tensor<fp16, [{n_cols}, {k_red}]>(BLOBFILE(path = string("@model_path/weights.bin"), offset = uint64(64)))];\n'
        f"{prod}\n"
        f"{epilogue_code}\n"
        "  } -> (y);\n"
        "}\n"
    )


def check_oracle_parity(root):
    for name in (
        "chain_pair_mm_mul_d256_s64",
        "chain_pair_mm_gelu_d256_s64",
        "chain_pair_mm_silu_d256_s64",
    ):
        oracle = json.loads((ORACLES / f"{name}.json").read_text())
        case_dir = root / name
        case_dir.mkdir()
        test_h14_parity.write_weights(oracle, case_dir)
        for fmt in ("anec", "hwx"):
            out_dir = case_dir / f"out_{fmt}"
            result = compile_mil(oracle["mil"], case_dir, out_dir, fmt=fmt, schedule="chain")
            assert result.returncode == 0, f"{name} ({fmt}): {result.stdout}{result.stderr}"
            manifest, tasks, constants = load_program(out_dir, fmt)
            assert manifest["schedule"] == "chain"
            assert manifest["encoder"] == "composed-chain"
            assert manifest["taskDescriptors"] == 2
            test_h14_parity.assert_tasks(tasks, oracle)
            test_h14_parity.assert_constants(constants, oracle)


def check_lut_epilogues(root):
    # Compile standalone matmul baseline at (64, 256, 256) so we verify exact
    # per-lane weight preservation behind every prepended 128-byte LUT.
    base_dir = root / "lut_base"
    base_dir.mkdir()
    (base_dir / "weights.bin").write_bytes(make_weight_blob(256, 256))
    base_mil = (
        "program(1.3)\n[buildInfo = dict<string, string>({})]\n{\n"
        "  func main<ios18>(tensor<fp16, [1, 64, 256]> x) {\n"
        '    tensor<fp16, [256, 256]> w = const()[name = string("w"), val = tensor<fp16, [256, 256]>(BLOBFILE(path = string("@model_path/weights.bin"), offset = uint64(64)))];\n'
        '    bool f = const()[name = string("f"), val = bool(false)];\n'
        '    bool t = const()[name = string("t"), val = bool(true)];\n'
        '    tensor<fp16, [1, 64, 256]> m = matmul(transpose_x = f, transpose_y = t, x = x, y = w)[name = string("m")];\n'
        "  } -> (m);\n}\n"
    )
    res = compile_mil(base_mil, base_dir, base_dir / "out", fmt="anec", schedule="per-op")
    assert res.returncode == 0, res.stderr
    _, _, base_consts = load_program(base_dir / "out", "anec")
    old_plane = len(base_consts) // 16
    assert old_plane == 8192

    for op_name, unary_case in LUT_ORACLE_CASE.items():
        unary_oracle = json.loads((ORACLES / f"{unary_case}.json").read_text())
        expected_lut_sha = unary_oracle["constant_section"]["sha256"]
        for producer_op in ("matmul", "linear"):
            for fmt in ("anec", "hwx"):
                case_dir = root / f"lut_{producer_op}_{op_name}_{fmt}"
                case_dir.mkdir()
                (case_dir / "weights.bin").write_bytes(make_weight_blob(256, 256))
                ep = epilogue_snippet(op_name, "[1, 64, 256]")
                mil = build_chain_mil(64, 256, 256, producer_op, ep)
                out_dir = case_dir / "out"
                r = compile_mil(mil, case_dir, out_dir, fmt=fmt, schedule="chain")
                assert r.returncode == 0, f"{producer_op}+{op_name} ({fmt}): {r.stdout}{r.stderr}"
                manifest, tasks, constants = load_program(out_dir, fmt)
                assert manifest["schedule"] == "chain"
                assert manifest["taskDescriptors"] == 2
                assert manifest["fused"] == ["y"]
                regs = task_registers(tasks[1])
                assert regs[0x00D04] == 0x00121C00, hex(regs[0x00D04])
                expected_scale = 0x00003DC5 if op_name == "exp" else 0x00003C00
                assert regs[0x00D10] == expected_scale, hex(regs[0x00D10])
                new_plane = old_plane + 128
                assert len(constants) == 16 * new_plane
                for lane in range(16):
                    if lane > 0:
                        assert regs[0x0195C + (lane - 1) * 4] == lane * new_plane
                    assert regs[0x01998 + lane * 4] == new_plane
                    lane_bytes = constants[lane * new_plane : (lane + 1) * new_plane]
                    assert hashlib.sha256(lane_bytes[:128]).hexdigest() == expected_lut_sha
                    assert lane_bytes[128:] == base_consts[lane * old_plane : (lane + 1) * old_plane]


def check_scale_and_shapes(root):
    # Test scalar mul (positive, negative, zero, commutative) and large shapes.
    cases = [
        (1, 256, 256, "matmul", "scale", 0.125, False, 0x3000),
        (2, 512, 256, "linear", "scale", -0.5, False, 0xB800),
        (8, 512, 1024, "matmul", "scale", 0.0, True, 0x0000),
        (64, 4096, 2048, "matmul", "scale", 1.5, True, 0x3E00),
        (64, 4096, 2048, "matmul", "gelu", None, False, 0x3C00),
        (64, 2048, 2048, "linear", "silu", None, False, 0x3C00),
    ]
    for idx, (m_rows, k_red, n_cols, prod, kind, scale, commut, exp_d10) in enumerate(cases):
        case_dir = root / f"shape_{idx}_{kind}"
        case_dir.mkdir()
        (case_dir / "weights.bin").write_bytes(make_weight_blob(n_cols, k_red))
        out_shape = f"[1, {m_rows}, {n_cols}]" if m_rows > 1 else f"[1, {n_cols}]"
        ep = epilogue_snippet(kind, out_shape, scale=scale, commutative=commut)
        mil = build_chain_mil(m_rows, k_red, n_cols, prod, ep)
        out_dir = case_dir / "out"
        r = compile_mil(mil, case_dir, out_dir, fmt="anec", schedule="chain")
        assert r.returncode == 0, f"case {idx}: {r.stdout}{r.stderr}"
        manifest, tasks, constants = load_program(out_dir, "anec")
        regs = task_registers(tasks[1])
        assert regs[0x00D10] == exp_d10, f"case {idx}: {hex(regs[0x00D10])} != {hex(exp_d10)}"
        old_plane = (k_red * n_cols * 2) // 16
        if kind == "scale":
            assert regs[0x00D04] == 0x00101C00
            assert len(constants) == 16 * old_plane
        else:
            assert regs[0x00D04] == 0x00121C00
            assert len(constants) == 16 * (old_plane + 128)


def check_refusals(root):
    case_dir = root / "refusals"
    case_dir.mkdir()
    (case_dir / "weights.bin").write_bytes(make_weight_blob(256, 256))
    bad_epilogues = [
        ("rsqrt", '    tensor<fp16, [1, 64, 256]> y = rsqrt(x = m, epsilon = fp32(1e-6))[name = string("y")];'),
        ("softplus", '    tensor<fp16, [1, 64, 256]> y = softplus(x = m)[name = string("y")];'),
        ("abs", '    tensor<fp16, [1, 64, 256]> y = abs(x = m)[name = string("y")];'),
        ("elu_alpha2", '    tensor<fp16, [1, 64, 256]> y = elu(x = m, alpha = fp32(2.0))[name = string("y")];'),
        ("lrelu_alpha", '    tensor<fp16, [1, 64, 256]> y = leaky_relu(x = m, alpha = fp32(0.25))[name = string("y")];'),
        ("mul_self", '    tensor<fp16, [1, 64, 256]> y = mul(x = m, y = m)[name = string("y")];'),
        ("two_epilogues", '    tensor<fp16, [1, 64, 256]> g = gelu(x = m, mode = string("EXACT"))[name = string("g")];\n    tensor<fp16, [1, 64, 256]> y = relu(x = g)[name = string("y")];'),
    ]
    for label, ep in bad_epilogues:
        mil = build_chain_mil(64, 256, 256, "matmul", ep)
        r = compile_mil(mil, case_dir, case_dir / f"out_{label}", fmt="anec", schedule="chain")
        assert r.returncode != 0, f"{label} unexpectedly succeeded"
        assert "h14.chain-unrepresentable-edge" in r.stdout + r.stderr, f"{label}: {r.stdout}{r.stderr}"

    # Elementwise producer must still refuse non-relu epilogues (LUT and scalar mul).
    for label, ep in [
        ("add_gelu", '    tensor<fp16, [1, 512, 1, 1]> y = gelu(x = t, mode = string("EXACT"))[name = string("y")];'),
        ("add_scale", '    fp16 sc = const()[name = string("sc"), val = fp16(0.5)];\n    tensor<fp16, [1, 512, 1, 1]> y = mul(x = t, y = sc)[name = string("y")];'),
    ]:
        mil = (
            "program(1.3)\n[buildInfo = dict<string, string>({})]\n{\n"
            "  func main<ios18>(tensor<fp16, [1, 512, 1, 1]> x, tensor<fp16, [1, 512, 1, 1]> y0) {\n"
            '    tensor<fp16, [1, 512, 1, 1]> t = add(x = x, y = y0)[name = string("t")];\n'
            f"{ep}\n"
            "  } -> (y);\n}\n"
        )
        r = compile_mil(mil, case_dir, case_dir / f"out_{label}", fmt="anec", schedule="chain")
        assert r.returncode != 0, f"{label} unexpectedly succeeded"
        assert "h14.chain-unrepresentable-edge" in r.stdout + r.stderr, f"{label}: {r.stdout}{r.stderr}"


def main():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        check_oracle_parity(root)
        check_lut_epilogues(root)
        check_scale_and_shapes(root)
        check_refusals(root)
    print(
        "H14 matmul NE epilogues: PASS "
        "(3 byte-exact Apple chain oracles in anec+hwx, 8 LUT ops x matmul/linear x anec/hwx, "
        "6 scalar/large-shape cases, 9 fail-closed refusals)"
    )


if __name__ == "__main__":
    main()

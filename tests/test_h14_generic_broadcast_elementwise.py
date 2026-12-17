#!/usr/bin/env python3
"""Verify H14 generic broadcast binary and scalar elementwise compilation."""

import json
import pathlib
import struct
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "research"))
import mint_oracles  # noqa: E402


def pe_bank_pad(r514: int) -> int:
    rem = r514 % 0x400
    if rem == 0:
        return 0x20
    if rem == 0x200:
        return 0x10
    return 0


def l2_row_bytes(width: int) -> int:
    return max(16, ((width * 2 + 15) // 16) * 16)


def spatial_udw(channels: int, height: int) -> int:
    return (2 * channels * height * 64) * 3 // 102400


def unary_udw(channels: int) -> int:
    return (channels * 9) // 2048


def split_h14_tasks(text_bytes: bytes):
    assert len(text_bytes) % 4 == 0
    words = struct.unpack(f"<{len(text_bytes) // 4}I", text_bytes)
    tasks = []
    idx = 0
    while idx < len(words):
        twords = (words[idx] >> 16) & 0x7FF
        if twords == 0:
            idx += 4
            continue
        tasks.append(words[idx : idx + twords])
        idx = ((idx + twords + 3) // 4) * 4
    return tasks


def decode_h14_regs(task_words):
    extra = 1 if (task_words[7] & 3) == 3 else 0
    i = 8 + extra
    regs = {}
    while i < len(task_words):
        hdr = task_words[i]
        i += 1
        base = (hdr & 0x7FFF) * 4
        if hdr & 0x80000000:
            mask = (hdr >> 15) & 0xFFFF
            regs[base] = task_words[i]
            i += 1
            for bit in range(16):
                if mask & (1 << bit):
                    regs[base + (bit + 1) * 4] = task_words[i]
                    i += 1
        else:
            count = ((hdr >> 15) & 0x3F) + 1
            for k in range(count):
                regs[base + k * 4] = task_words[i]
                i += 1
    return regs


def make_broadcast_mil(op: str, x_shape, y_shape) -> str:
    xc, xh, xw = x_shape
    yc, yh, yw = y_shape
    return (
        "program(1.3)\n"
        "[buildInfo = dict<string, string>({})]\n"
        "{\n"
        f"  func main<ios18>(tensor<fp16, [1, {xc}, {xh}, {xw}]> x, "
        f"tensor<fp16, [1, {yc}, {yh}, {yw}]> y) {{\n"
        f"    tensor<fp16, [1, {xc}, {xh}, {xw}]> out = "
        f'{op}(x = x, y = y)[name = string("out")];\n'
        "  } -> (out);\n"
        "}\n"
    )


def make_scalar_mil(op: str, shape, scalar_val: str = "0.5") -> str:
    c, h, w = shape
    return (
        "program(1.3)\n"
        "[buildInfo = dict<string, string>({})]\n"
        "{\n"
        f"  func main<ios18>(tensor<fp16, [1, {c}, {h}, {w}]> x) {{\n"
        f'    fp16 sc = const()[name = string("sc"), val = fp16({scalar_val})];\n'
        f"    tensor<fp16, [1, {c}, {h}, {w}]> out = "
        f'{op}(x = x, y = sc)[name = string("out")];\n'
        "  } -> (out);\n"
        "}\n"
    )


def run_compile(compiler: pathlib.Path, mil: str, target: str, fmt: str, work: pathlib.Path):
    mil_path = work / "model.mil"
    out_dir = work / f"out_{target}_{fmt}"
    mil_path.write_text(mil)
    proc = subprocess.run(
        [
            str(compiler),
            "--mil",
            str(mil_path),
            "--model-root",
            str(work),
            "--target",
            target,
            "--format",
            fmt,
            "--output",
            str(out_dir),
        ],
        capture_output=True,
        text=True,
    )
    return proc, out_dir


def parse_anec_header(blob: bytes):
    assert len(blob) >= 0x1000, f"ANEC too short: {len(blob)}"
    (
        content_size,
        first_task_bytes,
        task_count,
        stream_bytes,
        consts_size,
        input_count,
        output_count,
    ) = struct.unpack_from("<QIIQQII", blob, 0)
    assert len(blob) == 0x1000 + content_size
    assert first_task_bytes > 0 and stream_bytes >= first_task_bytes
    return task_count, stream_bytes, input_count, output_count, blob[0x1000 : 0x1000 + stream_bytes]


def parse_hwx_tasks_and_udw(hwx_path: pathlib.Path, anec_stream: bytes):
    hwx_bytes = hwx_path.read_bytes()
    parsed = mint_oracles.parse_hwx(hwx_bytes, "h14")
    assert parsed["task_decode_errors"] == 0, f"HWX task decode errors: {parsed['task_decode_errors']}"
    assert anec_stream in hwx_bytes, "HWX binary does not carry exact ANEC task stream"
    tasks = split_h14_tasks(anec_stream)
    assert len(parsed["task_descriptors"]) == len(tasks)
    udw = int(parsed["program_descriptor"]["trailing_words"][28], 16)
    return parsed, tasks, udw


def verify_broadcast(compiler: pathlib.Path, tmp: pathlib.Path) -> int:
    cases = []
    # Cover all 3 modes, both spatial sizes, both ops, and all 3 bank-padding regimes:
    # W=8 (l2Row=16): C=16(0x100,+0), C=32(0x200,+0x10), C=48(0x300,+0), C=80(0x500,+0),
    #                 C=128(0x800,+0x20), C=192(0xc00,+0x20), C=512(0x2000,+0x20), C=1024(0x4000,+0x20)
    # W=16 (l2Row=32): C=16(0x200,+0x10), C=32(0x400,+0x20), C=48(0x600,+0x10), C=80(0xa00,+0x10),
    #                  C=128(0x1000,+0x20), C=256(0x2000,+0x20), C=512(0x4000,+0x20), C=1024(0x8000,+0x20)
    channels_by_hw = {
        8: (16, 32, 48, 80, 128, 192, 512, 1024),
        16: (16, 32, 48, 80, 128, 256, 512, 1024),
    }
    for op in ("add", "mul"):
        for hw, chans in channels_by_hw.items():
            for c in chans:
                for mode, operand in (
                    ("111", (1, 1, 1)),
                    ("c11", (c, 1, 1)),
                    ("1hw", (1, hw, hw)),
                ):
                    cases.append((op, mode, (c, hw, hw), operand))
        # Pin exact admitted r534 <= 0x84200 channel maxima for every broadcast mode
        cases.extend([
            (op, "111", (4224, 8, 8), (1, 1, 1)),
            (op, "c11", (3744, 8, 8), (3744, 1, 1)),
            (op, "1hw", (4224, 8, 8), (1, 8, 8)),
            (op, "111", (1040, 16, 16), (1, 1, 1)),
            (op, "1hw", (1040, 16, 16), (1, 16, 16)),
        ])

    for idx, (op, mode, shape, operand) in enumerate(cases):
        c, h, w = shape
        mil = make_broadcast_mil(op, shape, operand)
        work = tmp / f"bcast_{idx}"
        work.mkdir()

        proc_anec, out_anec = run_compile(compiler, mil, "H14", "anec", work)
        assert proc_anec.returncode == 0, f"ANEC failed {op} {shape} {operand}: {proc_anec.stderr}"
        anec_tc, _, anec_in, anec_out, anec_stream = parse_anec_header(
            (out_anec / "program-0.anec").read_bytes()
        )
        assert anec_tc == 2 and anec_in == 2 and anec_out == 1
        manifest = json.loads((out_anec / "manifest.json").read_text())
        assert len(manifest["programs"][0]["inputs"]) == 2

        proc_hwx, out_hwx = run_compile(compiler, mil, "H14", "hwx", work)
        assert proc_hwx.returncode == 0, f"HWX failed {op} {shape} {operand}: {proc_hwx.stderr}"
        _, tasks, udw = parse_hwx_tasks_and_udw(out_hwx / "program-0.hwx", anec_stream)
        assert len(tasks) == 2, f"expected 2 tasks, got {len(tasks)}"

        t0_regs = decode_h14_regs(tasks[0])
        t1_regs = decode_h14_regs(tasks[1])
        lr = l2_row_bytes(w)
        r514 = c * lr
        r510 = r514 + pe_bank_pad(r514)
        t0_sram = 0x10 if mode == "111" else (c * 16 if mode == "c11" else h * 32)
        exp_534 = r510 * h + t0_sram
        exp_t1_udw = spatial_udw(c, h)

        if mode == "c11":
            assert tasks[0][1] == unary_udw(c), f"t0 hdr1 mismatch for {op} {shape}"
            assert t0_regs[0x00C] == c and t0_regs[0x010] == c
            for reg in (0x508, 0x510, 0x514, 0x518):
                assert t0_regs[reg] == c * 16, f"t0 reg {reg:#x} mismatch for {shape}"
            assert t1_regs[0x508] == c * 16
        elif mode == "1hw":
            assert tasks[0][1] == 0
            assert t1_regs[0x508] == h * 32
        else:
            assert tasks[0][1] == 0

        assert tasks[1][1] == exp_t1_udw, f"t1 hdr1 mismatch {tasks[1][1]} != {exp_t1_udw}"
        assert udw == exp_t1_udw, f"program descriptor udw mismatch {udw} != {exp_t1_udw}"
        assert t1_regs[0x00C] == c and t1_regs[0x010] == c
        assert t1_regs[0x50C] == lr
        assert t1_regs[0x510] == r510, f"r510 mismatch {t1_regs[0x510]:#x} != {r510:#x}"
        assert t1_regs[0x514] == r514 and t1_regs[0x518] == r514
        assert t1_regs[0x534] == exp_534, f"r534 mismatch {t1_regs[0x534]:#x} != {exp_534:#x}"

    return len(cases)


def verify_spatial_scalar(compiler: pathlib.Path, tmp: pathlib.Path) -> int:
    cases = []
    for op in ("add", "mul"):
        for hw in (8, 16):
            for c in (16, 32, 48, 80, 96, 128, 256, 512, 1024):
                cases.append((op, (c, hw, hw)))
        # Pin exact admitted r534 <= 0x84200 spatial-scalar channel maxima
        cases.append((op, (4224, 8, 8)))
        cases.append((op, (1056, 16, 16)))

    for idx, (op, shape) in enumerate(cases):
        c, h, w = shape
        mil = make_scalar_mil(op, shape)
        work = tmp / f"sp_scalar_{idx}"
        work.mkdir()

        proc_anec, out_anec = run_compile(compiler, mil, "H14", "anec", work)
        assert proc_anec.returncode == 0, f"ANEC failed {op} {shape}: {proc_anec.stderr}"
        anec_tc, _, anec_in, anec_out, anec_stream = parse_anec_header(
            (out_anec / "program-0.anec").read_bytes()
        )
        assert anec_tc == 1 and anec_in == 1 and anec_out == 1

        proc_hwx, out_hwx = run_compile(compiler, mil, "H14", "hwx", work)
        assert proc_hwx.returncode == 0, f"HWX failed {op} {shape}: {proc_hwx.stderr}"
        _, tasks, udw = parse_hwx_tasks_and_udw(out_hwx / "program-0.hwx", anec_stream)
        assert len(tasks) == 1

        regs = decode_h14_regs(tasks[0])
        lr = l2_row_bytes(w)
        r514 = c * lr
        r510 = r514 + pe_bank_pad(r514)
        exp_534 = r510 * h
        exp_udw = spatial_udw(c, h)

        assert tasks[0][1] == exp_udw and udw == exp_udw
        assert regs[0x00C] == c and regs[0x010] == c
        assert regs[0x50C] == lr
        assert regs[0x510] == r510
        assert regs[0x514] == r514 and regs[0x518] == r514
        assert regs[0x534] == exp_534

    return len(cases)


def verify_channel_scalar(compiler: pathlib.Path, tmp: pathlib.Path) -> int:
    ops = ("add", "mul", "maximum", "minimum", "sub")
    channels = (16, 32, 48, 96, 128, 256, 768, 1024, 2048, 4096, 16384)
    count = 0
    for op in ops:
        uses_pe_pad = op in ("add", "mul", "sub")
        for c in channels:
            shape = (c, 1, 1)
            mil = make_scalar_mil(op, shape)
            work = tmp / f"c11_scalar_{op}_{c}"
            work.mkdir()

            proc_anec, out_anec = run_compile(compiler, mil, "H14", "anec", work)
            assert proc_anec.returncode == 0, f"ANEC failed {op} {shape}: {proc_anec.stderr}"
            anec_tc, _, anec_in, anec_out, anec_stream = parse_anec_header(
                (out_anec / "program-0.anec").read_bytes()
            )
            assert anec_tc == 1 and anec_in == 1 and anec_out == 1

            proc_hwx, out_hwx = run_compile(compiler, mil, "H14", "hwx", work)
            assert proc_hwx.returncode == 0, f"HWX failed {op} {shape}: {proc_hwx.stderr}"
            _, tasks, udw = parse_hwx_tasks_and_udw(out_hwx / "program-0.hwx", anec_stream)
            assert len(tasks) == 1

            regs = decode_h14_regs(tasks[0])
            r514 = c * 16
            r510 = r514 + (pe_bank_pad(r514) if uses_pe_pad else 0)
            exp_udw = unary_udw(c)

            assert tasks[0][1] == exp_udw and udw == exp_udw
            assert regs[0x00C] == c and regs[0x010] == c
            assert regs[0x510] == r510, f"{op} c={c}: r510={regs[0x510]:#x} != {r510:#x}"
            assert regs[0x514] == r514 and regs[0x518] == r514
            assert regs[0x534] == r510
            count += 1
    return count


def verify_refusals(compiler: pathlib.Path, tmp: pathlib.Path) -> int:
    refusal_cases = [
        # Non-multiple-of-16 channels (and unflattened element count not divisible by 16)
        ("H14", make_broadcast_mil("add", (24, 8, 8), (24, 1, 1))),
        ("H14", make_broadcast_mil("mul", (72, 16, 16), (1, 16, 16))),
        ("H14", make_scalar_mil("add", (3, 3, 3))),
        ("H14", make_scalar_mil("add", (24, 1, 1))),
        # Unsupported spatial extents (total elements > 16384 so flat fallback also refuses)
        ("H14", make_broadcast_mil("add", (64, 4, 4), (64, 1, 1))),
        ("H14", make_broadcast_mil("add", (64, 32, 32), (1, 1, 1))),
        ("H14", make_broadcast_mil("mul", (64, 8, 16), (64, 1, 1))),
        ("H14", make_scalar_mil("add", (64, 32, 32))),
        ("H14", make_scalar_mil("mul", (256, 8, 16))),
        # Unsupported broadcast ops & operand layouts
        ("H14", make_broadcast_mil("sub", (128, 8, 8), (128, 1, 1))),
        ("H14", make_broadcast_mil("maximum", (128, 8, 8), (1, 8, 8))),
        ("H14", make_broadcast_mil("add", (128, 8, 8), (128, 1, 8))),
        ("H14", make_broadcast_mil("add", (128, 8, 8), (1, 8, 1))),
        # Unsupported scalar ops (spatial non-add/mul with flat > 16384, and 2-task real_div)
        ("H14", make_scalar_mil("sub", (512, 8, 8))),
        ("H14", make_scalar_mil("maximum", (512, 8, 8))),
        ("H14", make_scalar_mil("real_div", (128, 1, 1))),
        # Non-0.5 scalar constant on non-affine ops must stay rejected
        ("H14", make_scalar_mil("maximum", (128, 1, 1), "1.0")),
        ("H14", make_scalar_mil("minimum", (128, 1, 1), "2.0")),
        # Exceeds single-tile PE L2 SRAM budget (exact max+16 for every mode) / channel ceiling
        ("H14", make_broadcast_mil("add", (4240, 8, 8), (1, 1, 1))),
        ("H14", make_broadcast_mil("add", (3760, 8, 8), (3760, 1, 1))),
        ("H14", make_broadcast_mil("add", (4240, 8, 8), (1, 8, 8))),
        ("H14", make_broadcast_mil("add", (1056, 16, 16), (1, 1, 1))),
        ("H14", make_broadcast_mil("add", (1040, 16, 16), (1040, 1, 1))),
        ("H14", make_broadcast_mil("add", (1056, 16, 16), (1, 16, 16))),
        ("H14", make_broadcast_mil("mul", (2048, 16, 16), (1, 1, 1))),
        ("H14", make_scalar_mil("add", (4240, 8, 8))),
        ("H14", make_scalar_mil("add", (1072, 16, 16))),
        ("H14", make_scalar_mil("add", (2048, 16, 16))),
        ("H14", make_scalar_mil("add", (16400, 1, 1))),
        # H17 / H18 unaffected by H14-only generic expansion
        ("H17", make_broadcast_mil("add", (128, 8, 8), (128, 1, 1))),
        ("H18", make_broadcast_mil("mul", (128, 16, 16), (1, 16, 16))),
        ("H17", make_scalar_mil("add", (128, 8, 8))),
        ("H18", make_scalar_mil("add", (128, 1, 1))),
    ]
    for idx, (target, mil) in enumerate(refusal_cases):
        work = tmp / f"refuse_{idx}"
        work.mkdir()
        proc, _ = run_compile(compiler, mil, target, "anec", work)
        assert proc.returncode != 0, f"expected refusal for case {idx} on {target}:\n{mil}"
    return len(refusal_cases)


def main() -> int:
    if len(sys.argv) != 2:
        print(f"usage: {sys.argv[0]} <mil-hwxc>", file=sys.stderr)
        return 2
    compiler = pathlib.Path(sys.argv[1]).resolve()
    with tempfile.TemporaryDirectory(prefix="h14_generic_bcast_") as td:
        tmp = pathlib.Path(td)
        n_bcast = verify_broadcast(compiler, tmp)
        n_sp_sc = verify_spatial_scalar(compiler, tmp)
        n_c11_sc = verify_channel_scalar(compiler, tmp)
        n_ref = verify_refusals(compiler, tmp)
    print(
        f"test_h14_generic_broadcast_elementwise: PASS "
        f"({n_bcast} broadcast ANEC+HWX, {n_sp_sc} spatial scalar ANEC+HWX, "
        f"{n_c11_sc} channel scalar ANEC+HWX, {n_ref} refusals)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Verify H14 generic last-axis (axis=3) LayerNorm, Softmax, and Reduce compilation."""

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


def fp32_bits(value: float) -> int:
    return struct.unpack("<I", struct.pack("<f", value))[0]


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


def parse_anec(blob: bytes):
    assert len(blob) >= 0x1000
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
    assert input_count == 1 and output_count == 1
    return task_count, blob[0x1000 : 0x1000 + stream_bytes]


def make_layernorm_mil(shape, axes, eps_str="1e-5") -> str:
    shape_str = ", ".join(str(d) for d in shape)
    axes_str = ", ".join(str(a) for a in axes)
    return (
        "program(1.3)\n"
        "[buildInfo = dict<string, string>({})]\n"
        "{\n"
        f"  func main<ios18>(tensor<fp16, [{shape_str}]> x) {{\n"
        f'    tensor<int32, [{len(axes)}]> ax = const()[name = string("ax"), '
        f"val = tensor<int32, [{len(axes)}]>([{axes_str}])];\n"
        f"    tensor<fp16, [{shape_str}]> out = "
        f'layer_norm(axes = ax, epsilon = fp32({eps_str}), x = x)[name = string("out")];\n'
        "  } -> (out);\n"
        "}\n"
    )


def make_softmax_mil(shape, axis: int) -> str:
    shape_str = ", ".join(str(d) for d in shape)
    return (
        "program(1.3)\n"
        "[buildInfo = dict<string, string>({})]\n"
        "{\n"
        f"  func main<ios18>(tensor<fp16, [{shape_str}]> x) {{\n"
        f'    int32 ax = const()[name = string("ax"), val = int32({axis})];\n'
        f"    tensor<fp16, [{shape_str}]> out = "
        f'softmax(axis = ax, x = x)[name = string("out")];\n'
        "  } -> (out);\n"
        "}\n"
    )


def make_reduce_mil(op: str, in_shape, out_shape, axes, keep_dims: bool) -> str:
    in_s = ", ".join(str(d) for d in in_shape)
    out_s = ", ".join(str(d) for d in out_shape)
    ax_s = ", ".join(str(a) for a in axes)
    kd_s = "true" if keep_dims else "false"
    return (
        "program(1.3)\n"
        "[buildInfo = dict<string, string>({})]\n"
        "{\n"
        f"  func main<ios18>(tensor<fp16, [{in_s}]> x) {{\n"
        f'    tensor<int32, [{len(axes)}]> ax = const()[name = string("ax"), '
        f"val = tensor<int32, [{len(axes)}]>([{ax_s}])];\n"
        f'    bool kd = const()[name = string("kd"), val = bool({kd_s})];\n'
        f"    tensor<fp16, [{out_s}]> out = "
        f'{op}(axes = ax, keep_dims = kd, x = x)[name = string("out")];\n'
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


def verify_hwx_matches_anec(hwx_path: pathlib.Path, anec_stream: bytes, expected_tasks: int):
    hwx_bytes = hwx_path.read_bytes()
    parsed = mint_oracles.parse_hwx(hwx_bytes, "h14")
    assert parsed["task_decode_errors"] == 0
    assert anec_stream in hwx_bytes
    assert len(parsed["task_descriptors"]) == expected_tasks
    udw = int(parsed["program_descriptor"]["trailing_words"][28], 16)
    assert udw == 0
    return split_h14_tasks(anec_stream)


def verify_layernorm_11w(compiler: pathlib.Path, tmp: pathlib.Path) -> int:
    count = 0
    eps_cases = [("1e-5", 0x00A8), ("1e-3", 0x1419), ("0.01", 0x211F)]
    for w in (32, 256, 1024, 2048):
        log2w = w.bit_length() - 1
        dims = 0x10000 | w
        inv_w = fp32_bits(1.0 / float(w))
        for eps_str, eps_fp16 in eps_cases:
            mil = make_layernorm_mil([1, 1, 1, w], [3], eps_str)
            work = tmp / f"ln_{w}_{eps_fp16:04x}"
            work.mkdir()

            p_a, d_a = run_compile(compiler, mil, "H14", "anec", work)
            assert p_a.returncode == 0, f"LN {w} eps={eps_str} ANEC failed: {p_a.stderr}"
            tc, stream = parse_anec((d_a / "program-0.anec").read_bytes())
            assert tc == 3

            p_h, d_h = run_compile(compiler, mil, "H14", "hwx", work)
            assert p_h.returncode == 0, f"LN {w} eps={eps_str} HWX failed: {p_h.stderr}"
            tasks = verify_hwx_matches_anec(d_h / "program-0.hwx", stream, 3)

            r0, r1, r2 = (decode_h14_regs(t) for t in tasks)
            assert r0[0x000] == dims and r0[0x014] == dims and r0[0x030] == log2w
            for reg in (0x50C, 0x510, 0x514, 0x518):
                assert r0[reg] == w * 2
            assert r0[0x90C] == inv_w
            assert r1[0x000] == dims and r1[0x014] == dims and r1[0x030] == log2w
            assert r1[0x90C] == inv_w
            assert r1[0x908] == (0x3C000000 | eps_fp16)
            assert r2[0x000] == dims and r2[0x014] == dims and r2[0x030] == log2w
            assert r2[0x534] == w * 2 + 0x40
            count += 1

    # Rank-1 [256] and rank-2 [1, 256] match rank-4 [1, 1, 1, 256]
    base_anec = (tmp / "ln_256_00a8" / "out_H14_anec" / "program-0.anec").read_bytes()
    for tag, shape, axes in (("r1", [256], [0]), ("r2", [1, 256], [1])):
        work = tmp / f"ln_rank_{tag}"
        work.mkdir()
        p_a, d_a = run_compile(compiler, make_layernorm_mil(shape, axes), "H14", "anec", work)
        assert p_a.returncode == 0, f"LN {tag} failed: {p_a.stderr}"
        assert (d_a / "program-0.anec").read_bytes() == base_anec
        count += 1
    return count


def verify_softmax_11w(compiler: pathlib.Path, tmp: pathlib.Path) -> int:
    count = 0
    for w in (256, 1024, 2048):
        log2w = w.bit_length() - 1
        dims = 0x10000 | w
        buf = w * 2 + 0x10
        mil = make_softmax_mil([1, 1, 1, w], 3)
        work = tmp / f"sm11w_{w}"
        work.mkdir()

        p_a, d_a = run_compile(compiler, mil, "H14", "anec", work)
        assert p_a.returncode == 0, f"SM 1x1x{w} ANEC failed: {p_a.stderr}"
        tc, stream = parse_anec((d_a / "program-0.anec").read_bytes())
        assert tc == 5

        p_h, d_h = run_compile(compiler, mil, "H14", "hwx", work)
        assert p_h.returncode == 0, f"SM 1x1x{w} HWX failed: {p_h.stderr}"
        tasks = verify_hwx_matches_anec(d_h / "program-0.hwx", stream, 5)

        regs = [decode_h14_regs(t) for t in tasks]
        for r in regs:
            assert r[0x000] == dims and r[0x014] == dims
        assert regs[0][0x030] == log2w and regs[0][0x508] == buf
        for reg in (0x50C, 0x510, 0x514, 0x518):
            assert regs[0][reg] == w * 2
        assert regs[1][0x508] == buf
        assert regs[3][0x030] == log2w
        assert regs[4][0x030] == log2w and regs[4][0x534] == buf
        count += 1
    return count


def verify_softmax_c1w(compiler: pathlib.Path, tmp: pathlib.Path) -> int:
    cases = [
        (8, 32),
        (16, 32),
        (16, 64),
        (16, 128),
        (32, 64),
        (32, 128),
        (48, 64),
        (48, 128),
        (64, 32),
        (96, 64),
        (128, 32),
        (128, 64),
        (256, 32),
    ]
    for c, w in cases:
        log2w = w.bit_length() - 1
        s = 7 - log2w
        dims = 0x10000 | w
        w_bytes = w * 2
        cw_bytes = c * w_bytes
        red_bytes = max(16, ((c * 2 + 15) // 16) * 16)
        tot_bytes = cw_bytes + red_bytes
        t1_30 = (s << 4) | log2w
        t2_hdr7 = 0x40001 if c <= 8 else 0x50001
        t2_38 = (0x180001 if c <= 8 else 0x200001) | (s << 16) | (s << 12) | (s << 8)

        mil = make_softmax_mil([1, c, 1, w], 3)
        work = tmp / f"smc1w_{c}_{w}"
        work.mkdir()

        p_a, d_a = run_compile(compiler, mil, "H14", "anec", work)
        assert p_a.returncode == 0, f"SM {c}x1x{w} ANEC failed: {p_a.stderr}"
        tc, stream = parse_anec((d_a / "program-0.anec").read_bytes())
        assert tc == 5

        p_h, d_h = run_compile(compiler, mil, "H14", "hwx", work)
        assert p_h.returncode == 0, f"SM {c}x1x{w} HWX failed: {p_h.stderr}"
        tasks = verify_hwx_matches_anec(d_h / "program-0.hwx", stream, 5)
        r = [decode_h14_regs(t) for t in tasks]

        for ri in r:
            assert ri[0x000] == dims and ri[0x014] == dims
            assert ri[0x00C] == c and ri[0x010] == c
        assert r[0][0x030] == log2w and r[0][0x508] == tot_bytes
        assert r[0][0x50C] == w_bytes and r[0][0x111C] == w_bytes
        assert r[0][0x510] == cw_bytes and r[0][0x514] == cw_bytes and r[0][0x518] == cw_bytes
        assert r[1][0x030] == t1_30 and r[1][0x508] == tot_bytes and r[1][0x534] == red_bytes
        assert tasks[2][7] == t2_hdr7 and r[2][0x038] == t2_38
        assert r[2][0x508] == red_bytes and r[2][0x534] == red_bytes
        assert r[3][0x030] == log2w and r[3][0x508] == red_bytes
        assert r[4][0x030] == log2w and r[4][0x51C] == red_bytes and r[4][0x534] == tot_bytes
        assert r[4][0x1514] == w_bytes
    return len(cases)


# Task-0 registers of the decoded single-task {C,1,W} axis-3 reduce oracles in
# H14NormTemplates.inc, read straight out of the template streams (not derived
# from the compiler's patch formulas). They pin the r534 scaling law at five
# measured points: r534 == r510 on w=64 at c=1, 8, and 64, and r534 == 4 * r510
# on w=128 at both c=1 and c=8 -- the 4x is measured at two channel counts, not
# a uniform guess applied to every non-64 width.
REDUCE_ORACLE_TASK0_REGS = {
    (1, 64): (0x0080, 0x0080),
    (8, 64): (0x0420, 0x0420),
    (64, 64): (0x2020, 0x2020),
    (1, 128): (0x0040, 0x0100),
    (8, 128): (0x0210, 0x0840),
}


def verify_reduce_c1w(compiler: pathlib.Path, tmp: pathlib.Path) -> int:
    count = 0
    cases = [(c, 64) for c in (8, 16, 24, 32, 40, 48, 56, 64)] + [
        (c, 128) for c in (8, 16, 24, 32)
    ]
    for op in ("reduce_sum", "reduce_mean", "reduce_max"):
        for c, w in cases:
            mil = make_reduce_mil(op, [1, c, 1, w], [1, c, 1, 1], [3], True)
            work = tmp / f"red_{op}_{c}_{w}"
            work.mkdir()

            p_a, d_a = run_compile(compiler, mil, "H14", "anec", work)
            assert p_a.returncode == 0, f"{op} {c}x1x{w} ANEC failed: {p_a.stderr}"
            tc, stream = parse_anec((d_a / "program-0.anec").read_bytes())
            assert tc == 1

            p_h, d_h = run_compile(compiler, mil, "H14", "hwx", work)
            assert p_h.returncode == 0, f"{op} {c}x1x{w} HWX failed: {p_h.stderr}"
            tasks = verify_hwx_matches_anec(d_h / "program-0.hwx", stream, 1)
            r0 = decode_h14_regs(tasks[0])

            r514 = c * 0x80 if w == 64 else c * 0x40
            r510 = r514 + pe_bank_pad(r514)
            r534 = r510 if w == 64 else r510 * 4
            assert r0[0x00C] == c and r0[0x010] == c
            assert r0[0x514] == r514 and r0[0x518] == r514
            if (c, w) in REDUCE_ORACLE_TASK0_REGS:
                oracle_r510, oracle_r534 = REDUCE_ORACLE_TASK0_REGS[(c, w)]
                assert r0[0x510] == oracle_r510 and r0[0x534] == oracle_r534
            assert r0[0x510] == r510
            assert r0[0x534] == r534
            count += 1

        # The {1,1,W} shapes compile through the exact-template path rather
        # than the generic anchor; their decoded oracles are the c=1
        # measurement of the r534 law asserted above.
        for c, w in ((1, 64), (1, 128)):
            mil = make_reduce_mil(op, [1, c, 1, w], [1, c, 1, 1], [3], True)
            work = tmp / f"red_{op}_c{c}_w{w}"
            work.mkdir()
            p_a, d_a = run_compile(compiler, mil, "H14", "anec", work)
            assert p_a.returncode == 0, f"{op} {c}x1x{w} ANEC failed: {p_a.stderr}"
            tc, stream = parse_anec((d_a / "program-0.anec").read_bytes())
            assert tc == 1
            r0 = decode_h14_regs(split_h14_tasks(stream)[0])
            oracle_r510, oracle_r534 = REDUCE_ORACLE_TASK0_REGS[(c, w)]
            assert r0[0x510] == oracle_r510 and r0[0x534] == oracle_r534
            count += 1
    return count


def verify_refusals(compiler: pathlib.Path, tmp: pathlib.Path) -> int:
    refusals = [
        # Non-power-of-two widths on {1,1,W}
        ("H14", make_layernorm_mil([1, 1, 1, 96], [3])),
        ("H14", make_layernorm_mil([1, 1, 1, 384], [3])),
        ("H14", make_softmax_mil([1, 1, 1, 192], 3)),
        ("H14", make_softmax_mil([1, 1, 1, 384], 3)),
        # Out-of-bounds widths on {1,1,W}
        ("H14", make_layernorm_mil([1, 1, 1, 16], [3])),
        ("H14", make_layernorm_mil([1, 1, 1, 4096], [3])),
        ("H14", make_softmax_mil([1, 1, 1, 32], 3)),
        ("H14", make_softmax_mil([1, 1, 1, 4096], 3)),
        # Invalid LayerNorm epsilon on generic {1,1,256}
        ("H14", make_layernorm_mil([1, 1, 1, 256], [3], "0.0")),
        ("H14", make_layernorm_mil([1, 1, 1, 256], [3], "-1e-5")),
        # Softmax {C,1,W} invalid width, alignment, or >16 KiB zero-UDW budget
        ("H14", make_softmax_mil([1, 16, 1, 16], 3)),
        ("H14", make_softmax_mil([1, 16, 1, 256], 3)),
        ("H14", make_softmax_mil([1, 12, 1, 64], 3)),
        ("H14", make_softmax_mil([1, 24, 1, 64], 3)),
        ("H14", make_softmax_mil([1, 144, 1, 64], 3)),
        ("H14", make_softmax_mil([1, 80, 1, 128], 3)),
        # Reduce {C,1,W} invalid width, alignment, >8 KiB budget, or keep_dims=false
        ("H14", make_reduce_mil("reduce_sum", [1, 16, 1, 32], [1, 16, 1, 1], [3], True)),
        ("H14", make_reduce_mil("reduce_mean", [1, 16, 1, 256], [1, 16, 1, 1], [3], True)),
        ("H14", make_reduce_mil("reduce_max", [1, 12, 1, 64], [1, 12, 1, 1], [3], True)),
        ("H14", make_reduce_mil("reduce_sum", [1, 72, 1, 64], [1, 72, 1, 1], [3], True)),
        ("H14", make_reduce_mil("reduce_mean", [1, 40, 1, 128], [1, 40, 1, 1], [3], True)),
        ("H14", make_reduce_mil("reduce_sum", [1, 16, 1, 64], [1, 16, 1], [3], False)),
        # H17 / H18 unaffected
        ("H17", make_layernorm_mil([1, 1, 1, 256], [3])),
        ("H18", make_softmax_mil([1, 16, 1, 64], 3)),
    ]
    for idx, (target, mil) in enumerate(refusals):
        work = tmp / f"refuse_{idx}"
        work.mkdir()
        proc, _ = run_compile(compiler, mil, target, "anec" if target == "H14" else "hwx", work)
        assert proc.returncode != 0, f"expected refusal for case {idx} on {target}:\n{mil}"
    return len(refusals)


def main() -> int:
    if len(sys.argv) != 2:
        print(f"usage: {sys.argv[0]} <mil-hwxc>", file=sys.stderr)
        return 2
    compiler = pathlib.Path(sys.argv[1]).resolve()
    with tempfile.TemporaryDirectory(prefix="h14_generic_last_axis_norm_") as td:
        tmp = pathlib.Path(td)
        n_ln = verify_layernorm_11w(compiler, tmp)
        n_sm11 = verify_softmax_11w(compiler, tmp)
        n_smc1 = verify_softmax_c1w(compiler, tmp)
        n_red = verify_reduce_c1w(compiler, tmp)
        n_ref = verify_refusals(compiler, tmp)
    print(
        f"test_h14_generic_last_axis_norm: PASS "
        f"({n_ln} LayerNorm, {n_sm11} Softmax-1x1xW, {n_smc1} Softmax-Cx1xW, "
        f"{n_red} Reduce-Cx1xW, {n_ref} refusals)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

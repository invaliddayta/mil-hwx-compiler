#!/usr/bin/env python3
"""H14 generic {c, 1, 1} channel reduction envelope (reduce_sum, reduce_mean, reduce_max).

Verifies that:
- all 24 decoded Apple H14 {c, 1, 1} -> {1, 1, 1} axis-1 reduction templates
  (c in 64..4096 keep_dims=true plus c=512 keep_dims=false) satisfy the exact
  5/6/7-word interpolation invariant from the decoded c64/c512 templates;
- non-oracle channel counts 16 <= c <= 16384 with c % 16 == 0 (including
  non-power-of-two transformer widths 48, 96, 192, 384, 768, 1536, 3072,
  6144, 11008, 14336, 16384) compile cleanly in both anec and hwx formats,
  for both keep_dims=true and keep_dims=false (and rank-3 [c, 1, 1] inputs);
- every emitted ANEC task stream differs from the decoded c512 oracle ONLY at
  the exact expected shape/DMA/descriptor/scale word indices, with exact
  16384-byte zero constants and exact tile-aligned input/output surface layouts;
- out-of-envelope shapes (non-16-aligned channels, c > 16384, spatial shapes,
  non-channel axes, wrong output shapes, non-reduce norm ops at non-oracle
  widths, and non-H14 targets) fail closed.

Usage: test_h14_generic_reduce.py [path-to-mil-hwxc]
"""
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research"))
import mint_oracles  # noqa: E402
from timeouts import scaled_timeout  # noqa: E402

COMPILER = Path(sys.argv[1] if len(sys.argv) > 1 else ROOT / "build/mil-hwxc").resolve()

ORACLE_CHANNELS = (64, 128, 256, 512, 1024, 2048, 4096)
NON_ORACLE_CHANNELS = (16, 32, 48, 96, 192, 384, 768, 1536, 3072, 6144, 11008, 14336, 16384)
OPS = ("reduce_sum", "reduce_mean", "reduce_max")


def fp32_bits(value: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(value)))[0]


def align_tile(nbytes: int) -> int:
    return (nbytes + 0x3FFF) & ~0x3FFF


def reduce_mil(op: str, in_shape, out_shape, axes, keep_dims: bool) -> str:
    in_dims = ", ".join(str(d) for d in in_shape)
    out_dims = ", ".join(str(d) for d in out_shape)
    ax_list = ", ".join(str(a) for a in axes)
    kd = "true" if keep_dims else "false"
    return (
        'program(1.3)\n[buildInfo = dict<string, string>({})]\n{\n'
        f'  func main<ios18>(tensor<fp16, [{in_dims}]> x) {{\n'
        f'    tensor<int32, [{len(axes)}]> axes = const()[name = string("axes"), '
        f'val = tensor<int32, [{len(axes)}]>([{ax_list}])];\n'
        f'    bool kd = const()[name = string("kd"), val = bool({kd})];\n'
        f'    tensor<fp16, [{out_dims}]> y = {op}(x = x, axes = axes, keep_dims = kd)'
        '[name = string("y")];\n'
        '  } -> (y);\n}\n'
    )


def compile_mil(mil_text: str, fmt: str = "anec", target: str = "H14",
                expect_ok: bool = True):
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        mil_path = root / "model.mil"
        out_dir = root / "out"
        out_dir.mkdir()
        mil_path.write_text(mil_text)
        res = subprocess.run(
            [
                str(COMPILER),
                "--mil", str(mil_path),
                "--model-root", str(root),
                "--output", str(out_dir),
                "--target", target,
                "--format", fmt,
            ],
            capture_output=True,
            text=True,
            timeout=scaled_timeout(30),
        )
        if expect_ok:
            if res.returncode != 0:
                raise AssertionError(
                    f"expected compile success ({target}/{fmt}), got {res.returncode}: {res.stderr}"
                )
            ext = ".anec" if fmt == "anec" else ".hwx"
            matches = sorted(out_dir.glob(f"*{ext}"))
            if len(matches) != 1:
                raise AssertionError(f"expected 1 {ext} output, got {matches}")
            return matches[0].read_bytes()
        return res


def parse_anec(blob: bytes):
    assert len(blob) >= 0x1000, f"ANEC too short: {len(blob)}"
    (content_size, first_task_bytes, task_count, stream_bytes,
     consts_size, input_count, output_count) = struct.unpack_from("<QIIQQII", blob, 0)
    assert task_count == 1, f"expected 1 task, got {task_count}"
    assert stream_bytes == 200 and first_task_bytes == 184, (
        f"unexpected task stream sizes: stream={stream_bytes}, first={first_task_bytes}"
    )
    assert consts_size == 16384, f"expected 16384B constants, got {consts_size}"
    assert input_count == 1 and output_count == 1
    assert content_size == 256 + 16384, f"unexpected content_size {content_size}"
    tiles = struct.unpack_from("<32I", blob, 0x28)
    out_layout = struct.unpack_from("<6Q", blob, 0xA8 + 4 * 48)
    in_layout = struct.unpack_from("<6Q", blob, 0xA8 + 5 * 48)
    content = blob[0x1000:]
    assert len(content) == content_size, f"unexpected ANEC content length {len(content)}"
    words = list(struct.unpack_from("<50I", content, 0))
    pad = content[200:256]
    consts = content[256:]
    assert pad == b"\x00" * 56, "non-zero padding between task stream and constants"
    assert consts == b"\x00" * 16384, "reduction constant section should be 16384 zero bytes"
    return tiles, in_layout, out_layout, words


def expected_word_overrides(op: str, c: int):
    if op == "reduce_sum":
        return {
            5: (c * 7) // 4096,
            15: (c << 16) | 0x0001,
            18: (c << 16) | 0x0001,
            19: c,
            36: c * 32,
        }
    if op == "reduce_mean":
        return {
            5: (c * 7) // 4096,
            15: (c << 16) | 0x0001,
            18: (c << 16) | 0x0001,
            19: c,
            36: c * 32,
            38: fp32_bits(1.0 / float(c)),
        }
    if op == "reduce_max":
        return {
            5: (c * 9) // 2048,
            16: c,
            20: (c << 16) | 0x4001,
            33: c * 16,
            34: c * 16,
            35: c * 16,
            37: c * 16,
        }
    raise ValueError(op)


def main() -> int:
    # 1. Verify all 21 oracle sizes + 3 keep_dims=false c512 oracles satisfy exact rule
    baselines = {}
    oracle_checks = 0
    for op in OPS:
        base_blob = compile_mil(reduce_mil(op, [1, 512, 1, 1], [1, 1, 1, 1], [1], True), "anec")
        _, _, _, base_words = parse_anec(base_blob)
        baselines[op] = base_words
        for c in ORACLE_CHANNELS:
            for kd in ([True, False] if c == 512 else [True]):
                out_shape = [1, 1, 1, 1] if kd else [1, 1, 1]
                blob = compile_mil(reduce_mil(op, [1, c, 1, 1], out_shape, [1], kd), "anec")
                tiles, in_layout, out_layout, words = parse_anec(blob)
                assert tiles[4] == 1, f"expected 1 output tile, got {tiles[4]}"
                assert tiles[5] == align_tile(c * 64) // 16384, (
                    f"{op} c={c}: input tiles {tiles[5]} != {align_tile(c * 64) // 16384}"
                )
                assert in_layout == (1, c, 1, 1, 64, 64), f"bad input layout {in_layout}"
                assert out_layout == (1, 1, 1, 1, 64, 64), f"bad output layout {out_layout}"
                expected = list(base_words)
                for idx, val in expected_word_overrides(op, c).items():
                    expected[idx] = val
                assert words == expected, (
                    f"oracle {op} c={c} kd={kd} deviated from interpolation rule"
                )
                oracle_checks += 1

    # 2. Verify non-oracle channel counts 16..16384 in ANEC & HWX, keep_dims true & false
    generic_anec_checks = 0
    generic_hwx_checks = 0
    for op in OPS:
        base_words = baselines[op]
        base_hwx = compile_mil(reduce_mil(op, [1, 512, 1, 1], [1, 1, 1, 1], [1], True), "hwx")
        base_hwx_const = mint_oracles.parse_hwx(base_hwx, "h14")["constant_section"]
        for c in NON_ORACLE_CHANNELS:
            anec_true = compile_mil(reduce_mil(op, [1, c, 1, 1], [1, 1, 1, 1], [1], True), "anec")
            anec_false = compile_mil(reduce_mil(op, [1, c, 1, 1], [1, 1, 1], [1], False), "anec")
            assert anec_true == anec_false, (
                f"{op} c={c}: keep_dims=true and keep_dims=false ANEC diverged"
            )
            tiles, in_layout, out_layout, words = parse_anec(anec_true)
            assert tiles[4] == 1
            assert tiles[5] == align_tile(c * 64) // 16384
            assert in_layout == (1, c, 1, 1, 64, 64)
            assert out_layout == (1, 1, 1, 1, 64, 64)
            expected = list(base_words)
            for idx, val in expected_word_overrides(op, c).items():
                expected[idx] = val
            diffs = [i for i, (a, b) in enumerate(zip(words, expected)) if a != b]
            assert not diffs, (
                f"{op} c={c}: unexpected word diffs at {diffs}: "
                + ", ".join(f"w[{i}]=0x{words[i]:08x}!=0x{expected[i]:08x}" for i in diffs)
            )
            generic_anec_checks += 2

            hwx_true = compile_mil(reduce_mil(op, [1, c, 1, 1], [1, 1, 1, 1], [1], True), "hwx")
            parsed_hwx = mint_oracles.parse_hwx(hwx_true, "h14")
            assert parsed_hwx["task_decode_errors"] == 0
            assert len(parsed_hwx["task_descriptors"]) == 1
            assert parsed_hwx["constant_section"] == base_hwx_const
            assert struct.pack("<50I", *expected) in hwx_true, (
                f"{op} c={c}: HWX binary does not carry exact expected 50-word task stream"
            )
            generic_hwx_checks += 1

        # Also check rank-3 [c, 1, 1] with axes=[0] (keep_dims=true -> [1,1,1], false -> [1,1])
        r3_true = compile_mil(reduce_mil(op, [768, 1, 1], [1, 1, 1], [0], True), "anec")
        r3_false = compile_mil(reduce_mil(op, [768, 1, 1], [1, 1], [0], False), "anec")
        r4_true = compile_mil(reduce_mil(op, [1, 768, 1, 1], [1, 1, 1, 1], [1], True), "anec")
        assert r3_true == r4_true and r3_false == r4_true, (
            f"{op}: rank-3 [768,1,1] axes=[0] should match rank-4 [1,768,1,1] axes=[1]"
        )
        generic_anec_checks += 2

    # 3. Verify fail-closed refusals
    refusals = [
        ("c=1 unaligned", reduce_mil("reduce_sum", [1, 1, 1, 1], [1, 1, 1, 1], [1], True), "H14", "h14.norm-outside-envelope"),
        ("c=8 unaligned", reduce_mil("reduce_mean", [1, 8, 1, 1], [1, 1, 1, 1], [1], True), "H14", "h14.norm-outside-envelope"),
        ("c=24 unaligned", reduce_mil("reduce_max", [1, 24, 1, 1], [1, 1, 1, 1], [1], True), "H14", "h14.norm-outside-envelope"),
        ("c=100 unaligned", reduce_mil("reduce_sum", [1, 100, 1, 1], [1, 1, 1, 1], [1], True), "H14", "h14.norm-outside-envelope"),
        ("c=16400 over-cap", reduce_mil("reduce_sum", [1, 16400, 1, 1], [1, 1, 1, 1], [1], True), "H14", "h14.norm-outside-envelope"),
        ("c=32768 over-cap", reduce_mil("reduce_mean", [1, 32768, 1, 1], [1, 1, 1, 1], [1], True), "H14", "h14.norm-outside-envelope"),
        ("c=65536 over-cap", reduce_mil("reduce_max", [1, 65536, 1, 1], [1, 1, 1, 1], [1], True), "H14", "h14.norm-outside-envelope"),
        ("spatial [1,192,4,4]", reduce_mil("reduce_sum", [1, 192, 4, 4], [1, 1, 4, 4], [1], True), "H14", "h14.norm-outside-envelope"),
        ("non-channel axis=2", reduce_mil("reduce_sum", [1, 768, 1, 1], [1, 768, 1, 1], [2], True), "H14", "h14.norm-outside-envelope"),
        ("non-channel axis=3", reduce_mil("reduce_mean", [1, 768, 1, 1], [1, 768, 1, 1], [3], True), "H14", "h14.norm-outside-envelope"),
        ("wrong output [1,2,1,1]", reduce_mil("reduce_max", [1, 768, 1, 1], [1, 2, 1, 1], [1], True), "H14", "h14.norm-outside-envelope"),
        ("softmax spatial [1,768,4,4] refused", (
            'program(1.3)\n[buildInfo = dict<string, string>({})]\n{\n'
            '  func main<ios18>(tensor<fp16, [1, 768, 4, 4]> x) {\n'
            '    int32 ax = const()[name = string("ax"), val = int32(1)];\n'
            '    tensor<fp16, [1, 768, 4, 4]> y = softmax(x = x, axis = ax)[name = string("y")];\n'
            '  } -> (y);\n}\n'
        ), "H14", "h14.norm-outside-envelope"),
        ("layer_norm spatial [1,768,4,4] refused", (
            'program(1.3)\n[buildInfo = dict<string, string>({})]\n{\n'
            '  func main<ios18>(tensor<fp16, [1, 768, 4, 4]> x) {\n'
            '    tensor<int32, [1]> ax = const()[name = string("ax"), val = tensor<int32, [1]>([1])];\n'
            '    tensor<fp16, [1, 768, 4, 4]> y = layer_norm(x = x, axes = ax, epsilon = fp32(1e-5))[name = string("y")];\n'
            '  } -> (y);\n}\n'
        ), "H14", "h14.norm-outside-envelope"),
        ("H17 reduce_sum refused", reduce_mil("reduce_sum", [1, 768, 1, 1], [1, 1, 1, 1], [1], True), "H17", "h17.outside-parity-envelope"),
        ("H18 reduce_mean refused", reduce_mil("reduce_mean", [1, 768, 1, 1], [1, 1, 1, 1], [1], True), "H18", "h18.outside-parity-envelope"),
    ]
    for label, mil_text, target, expected_err in refusals:
        res = compile_mil(mil_text, "anec" if target == "H14" else "hwx", target, expect_ok=False)
        assert res.returncode != 0, f"refusal {label} unexpectedly succeeded"
        assert expected_err in res.stderr, (
            f"refusal {label}: expected {expected_err!r} in stderr, got {res.stderr!r}"
        )

    print(
        f"H14 generic reduce: PASS ({oracle_checks} oracle checks, "
        f"{generic_anec_checks} generic ANEC checks, {generic_hwx_checks} HWX checks, "
        f"{len(refusals)} fail-closed refusals)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

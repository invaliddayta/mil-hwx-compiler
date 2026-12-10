#!/usr/bin/env python3
"""H14 generic spatial pooling and spatial layer_norm envelope.

Verifies that:
- all 24 decoded Apple H14 spatial templates across (32, 4, 4), (64, 8, 8),
  and (128, 16, 16) for global spatial pooling (reduce_{sum,mean,max} axes=[2,3]),
  full-tensor reduction (reduce_{sum,mean,max} axes=[1,2,3]), spatial 2D
  layer_norm (axes=[2,3]), and full-tensor 3D layer_norm (axes=[1,2,3]) match
  the closed-form synthesis from the (64, 8, 8) anchor bit-for-bit;
- novel out-of-template shapes (non-power-of-two channels exercising 0x0/0x10/0x20
  L2 bank-conflict padding, multi-page 64 KiB L2 masks 0x1/0x3/0x7, rectangular
  spatial shapes, H=2/4/8/16/32, W in 1..32 for reductions and W in 1..16 for
  spatial layer_norm, non-pow2 H for full-tensor reduce, and custom fp16 epsilon
  values for spatial layer_norm) compile cleanly in both anec and hwx formats
  with exact synthesized task streams and layouts;
- out-of-envelope shapes (non-pow2 H where required, W > 32 for reductions,
  W > 16 for spatial layer_norm, unaligned channels, keep_dims=false, L2 SRAM
  overflow > 512 KiB, wrong output shapes, invalid epsilon, and non-H14 targets)
  fail closed.

Usage: test_h14_generic_spatial_norm.py [path-to-mil-hwxc]
"""
import re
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

ORACLE_SHAPES = ((32, 4, 4), (64, 8, 8), (128, 16, 16))
REDUCE_OPS = ("reduce_sum", "reduce_mean", "reduce_max")
OP_ENUM = {
    "reduce_sum": "ReduceSum",
    "reduce_mean": "ReduceMean",
    "reduce_max": "ReduceMax",
    "layer_norm": "LayerNorm",
}


def fp32_bits(value: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(value)))[0]


def fp16_bits(value: float) -> int:
    return struct.unpack("<H", struct.pack("<e", float(value)))[0]


def align_up(value: int, align: int) -> int:
    return (value + align - 1) // align * align


def align_tile(nbytes: int) -> int:
    return (nbytes + 0x3FFF) & ~0x3FFF


def l2_row(width: int) -> int:
    return max(16, align_up(width * 2, 16))


def pe_bank_pad(stride_bytes: int) -> int:
    if stride_bytes == 0:
        return 0
    rem = stride_bytes % 0x400
    if rem == 0:
        return 0x20
    if rem == 0x200:
        return 0x10
    return 0


def l2_page_mask(live_bytes: int) -> int:
    pages = (live_bytes + 0xFFFF) // 0x10000
    assert 1 <= pages < 32
    return (1 << pages) - 1


def log2_pow2(value: int) -> int:
    shift = 0
    while (1 << shift) < value:
        shift += 1
    assert (1 << shift) == value
    return shift


def load_norm_templates():
    inc = (ROOT / "plugins/H14/H14NormTemplates.inc").read_text()
    arrays = {}
    for m in re.finditer(r"(\w+)\[\]\s*=\s*\{([^}]+)\};", inc):
        arrays[m.group(1)] = [int(x, 16) for x in re.findall(r"0x[0-9a-fA-F]+", m.group(2))]
    entries = {}
    for e in re.findall(
        r"\{NormOperation::(\w+),\s*\{(\d+),\s*(\d+),\s*(\d+)\},\s*\{(\d+),\s*(\d+),\s*(\d+)\},\s*"
        r"0x([0-9a-fA-F]+),\s*(true|false),\s*NormConstants::(\w+),\s*(\w+),\s*std::size\(\11\),\s*"
        r"(\d+),\s*(\d+),\s*0x([0-9a-fA-F]+),\s*0x([0-9a-fA-F]+),\s*0x([0-9a-fA-F]+)\}",
        inc,
    ):
        op, ic, ih, iw, oc, oh, ow, mask, kd, _ck, arr, tc, cb, prc, udw, sdw = e
        key = (op, (int(ic), int(ih), int(iw)), (int(oc), int(oh), int(ow)), int(mask, 16), kd == "true")
        entries[key] = {
            "words": arrays[arr],
            "tc": int(tc),
            "cb": int(cb),
            "prc": int(prc, 16),
            "udw": int(udw, 16),
            "sdw": int(sdw, 16),
        }
    return entries


def task_spans(words):
    spans = []
    pos = 0
    while pos < len(words):
        n = (words[pos] >> 16) & 0x7FF
        if n == 0:
            pos = min(pos + 4, len(words))
            continue
        spans.append((pos, pos + n))
        pos = min((pos + n + 3) & ~3, len(words))
    return spans


def find_reg_word_idx(words, start: int, end: int, target_addr: int) -> int:
    i = start + 8
    while i < end:
        cmd = words[i]
        top = cmd >> 28
        if top >= 0x8:
            base_addr = (cmd & 0x7FFF) * 4
            mask = (cmd >> 15) & 0xFFFF
            if base_addr == target_addr:
                return i + 1
            idx = i + 2
            for bit in range(16):
                if mask & (1 << bit):
                    if base_addr + (bit + 1) * 4 == target_addr:
                        return idx
                    idx += 1
            i = idx
        elif top == 0x2:
            i += 3
        elif (cmd >> 16) == 0:
            if cmd * 4 == target_addr:
                return i + 1
            i += 2
        else:
            raise AssertionError(f"unexpected H14 task record word 0x{cmd:08x}")
    raise KeyError(f"register 0x{target_addr:x} not found in task [{start}, {end})")


def synthesize_expected(templates, op: str, c: int, h: int, w: int, mask: int,
                        epsilon_bits: int = 0x00A8):
    op_enum = OP_ENUM[op]
    in_row = align_up(w * 2, 64)
    in_plane = in_row * h
    in_bytes = c * in_plane
    l2r = l2_row(w)

    if op in REDUCE_OPS and mask == 0x0C:
        anchor = templates[(op_enum, (64, 8, 8), (64, 1, 1), 0x0C, True)]
        words = list(anchor["words"])
        s0, e0 = task_spans(words)[0]
        udw = ((in_bytes + c * 64) * 3) // 102400
        r514 = c * l2r
        r510 = r514 + pe_bank_pad(r514)
        r534 = r510 * h
        words[s0 + 1] = udw
        for addr, val in (
            (0x000, (h << 16) | w), (0x00C, c), (0x010, c), (0x014, (h << 16) | w),
            (0x02C, h), (0x030, (log2_pow2(h) << 4) | 4),
            (0x50C, l2r), (0x510, r510), (0x514, r514), (0x518, r514), (0x534, r534),
            (0x1118, in_row), (0x111C, in_plane),
        ):
            words[find_reg_word_idx(words, s0, e0, addr)] = val
        if op == "reduce_mean":
            words[find_reg_word_idx(words, s0, e0, 0x90C)] = fp32_bits(1.0 / (h * w))
        return words, udw, 0, anchor["tc"], anchor["cb"]

    if op in REDUCE_OPS and mask == 0x0E:
        anchor = templates[(op_enum, (64, 8, 8), (1, 1, 1), 0x0E, True)]
        words = list(anchor["words"])
        s0, e0 = task_spans(words)[0]
        udw = ((in_bytes + 64) * 3) // 102400
        r518 = h * l2r
        r510 = r518 + pe_bank_pad(r518)
        r534 = r510 * c
        words[s0 + 1] = udw
        for addr, val in (
            (0x000, (c << 16) | w), (0x004, h), (0x014, (c << 16) | w), (0x018, h),
            (0x02C, c),
            (0x50C, l2r), (0x510, r510), (0x514, l2r), (0x518, r518), (0x534, r534),
            (0x1118, in_plane), (0x1120, in_row),
        ):
            words[find_reg_word_idx(words, s0, e0, addr)] = val
        if op == "reduce_mean":
            words[find_reg_word_idx(words, s0, e0, 0x90C)] = fp32_bits(1.0 / (c * h * w))
        return words, udw, 0, anchor["tc"], anchor["cb"]

    if op == "layer_norm" and mask == 0x0C:
        anchor = templates[(op_enum, (64, 8, 8), (64, 8, 8), 0x0C, True)]
        words = list(anchor["words"])
        spans = task_spans(words)
        udw = (in_bytes * 3) // 102400
        r514 = c * l2r
        r510 = r514 + pe_bank_pad(r514)
        r534 = r510 * h + 4 * c
        mask64k = l2_page_mask(r534)
        r030 = (log2_pow2(h) << 4) | 4
        inv_hw = fp32_bits(1.0 / (h * w))
        s0, e0 = spans[0]
        words[s0 + 1] = udw
        words[s0 + 6] = mask64k
        for addr, val in (
            (0x000, (h << 16) | w), (0x00C, c), (0x010, c), (0x014, (h << 16) | w),
            (0x02C, h), (0x030, r030),
            (0x508, 4 * c), (0x50C, l2r), (0x510, r510), (0x514, r514), (0x518, r514),
            (0x90C, inv_hw), (0x1118, in_row), (0x111C, in_plane),
        ):
            words[find_reg_word_idx(words, s0, e0, addr)] = val
        s1, e1 = spans[1]
        words[s1 + 6] = mask64k
        for addr, val in (
            (0x000, (h << 16) | w), (0x00C, c), (0x010, c), (0x014, (h << 16) | w),
            (0x02C, h), (0x030, r030),
            (0x51C, 4 * c), (0x520, l2r), (0x524, r510), (0x534, 2 * c),
            (0x908, 0x3C000000 | epsilon_bits), (0x90C, inv_hw),
        ):
            words[find_reg_word_idx(words, s1, e1, addr)] = val
        s2, e2 = spans[2]
        words[s2 + 1] = udw
        for addr, val in (
            (0x000, (h << 16) | w), (0x00C, c), (0x010, c), (0x014, (h << 16) | w),
            (0x02C, h), (0x030, r030),
            (0x508, 4 * c), (0x50C, l2r), (0x510, r510), (0x524, 2 * c), (0x534, r534),
            (0x1510, in_row), (0x1514, in_plane),
        ):
            words[find_reg_word_idx(words, s2, e2, addr)] = val
        return words, udw, 0, anchor["tc"], anchor["cb"]

    if op == "layer_norm" and mask == 0x0E:
        anchor = templates[(op_enum, (64, 8, 8), (64, 8, 8), 0x0E, True)]
        words = list(anchor["words"])
        spans = task_spans(words)
        t0_udw = (in_bytes * 3) // 102400
        t2_udw = (2 * in_bytes * 3) // 102400
        t0_r518 = h * l2r
        t0_r510 = t0_r518 + pe_bank_pad(t0_r518)
        mask64k = l2_page_mask(t0_r510 * c + 0x40)
        t2_r514 = c * l2r
        t2_r510 = t2_r514 + pe_bank_pad(t2_r514)
        t2_r534 = t2_r510 * h + 0x40
        inv_chw = fp32_bits(1.0 / (c * h * w))
        s0, e0 = spans[0]
        words[s0 + 1] = t0_udw
        words[s0 + 6] = mask64k
        for addr, val in (
            (0x000, (c << 16) | w), (0x004, h), (0x014, (c << 16) | w), (0x018, h),
            (0x50C, l2r), (0x510, t0_r510), (0x514, l2r), (0x518, t0_r518),
            (0x90C, inv_chw), (0x1118, in_plane), (0x1120, in_row),
        ):
            words[find_reg_word_idx(words, s0, e0, addr)] = val
        s1, e1 = spans[1]
        words[s1 + 6] = mask64k
        for addr, val in (
            (0x000, (c << 16) | w), (0x004, h), (0x014, (c << 16) | w), (0x018, h),
            (0x02C, c), (0x524, t0_r510), (0x528, l2r),
            (0x908, 0x3C000000 | epsilon_bits), (0x90C, inv_chw),
        ):
            words[find_reg_word_idx(words, s1, e1, addr)] = val
        s2, e2 = spans[2]
        words[s2 + 1] = t2_udw
        for addr, val in (
            (0x000, (h << 16) | w), (0x00C, c), (0x010, c), (0x014, (h << 16) | w),
            (0x02C, h), (0x030, (log2_pow2(h) << 4) | 4),
            (0x50C, l2r), (0x510, t2_r510), (0x514, t2_r514), (0x518, t2_r514), (0x534, t2_r534),
            (0x1118, in_row), (0x111C, in_plane), (0x1510, in_row), (0x1514, in_plane),
        ):
            words[find_reg_word_idx(words, s2, e2, addr)] = val
        return words, t2_udw, in_bytes, anchor["tc"], anchor["cb"]

    raise AssertionError(f"unsupported ({op}, 0x{mask:02x})")


def reduce_mil(op: str, in_shape, out_shape, axes, keep_dims: bool = True) -> str:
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


def layernorm_mil(shape, axes, epsilon: float = 1e-5) -> str:
    dims = ", ".join(str(d) for d in shape)
    ax_list = ", ".join(str(a) for a in axes)
    return (
        'program(1.3)\n[buildInfo = dict<string, string>({})]\n{\n'
        f'  func main<ios18>(tensor<fp16, [{dims}]> x) {{\n'
        f'    tensor<int32, [{len(axes)}]> axes = const()[name = string("axes"), '
        f'val = tensor<int32, [{len(axes)}]>([{ax_list}])];\n'
        f'    tensor<fp16, [{dims}]> y = layer_norm(x = x, axes = axes, epsilon = fp32({epsilon!r}))'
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
            assert len(matches) == 1, f"expected 1 {ext} output, got {matches}"
            return matches[0].read_bytes()
        return res


def parse_anec(blob: bytes, expected_words: int, expected_tc: int, expected_cb: int):
    assert len(blob) >= 0x1000
    (content_size, _first_task_bytes, task_count, stream_bytes,
     consts_size, input_count, output_count) = struct.unpack_from("<QIIQQII", blob, 0)
    assert task_count == expected_tc, f"task_count {task_count} != {expected_tc}"
    assert stream_bytes == expected_words * 4, f"stream_bytes {stream_bytes} != {expected_words * 4}"
    assert consts_size == expected_cb, f"consts_size {consts_size} != {expected_cb}"
    assert input_count == 1 and output_count == 1
    const_off = align_up(stream_bytes, 0x40)
    assert content_size == const_off + consts_size
    tiles = struct.unpack_from("<32I", blob, 0x28)
    out_layout = struct.unpack_from("<6Q", blob, 0xA8 + 4 * 48)
    in_layout = struct.unpack_from("<6Q", blob, 0xA8 + 5 * 48)
    content = blob[0x1000:]
    assert len(content) == content_size
    words = list(struct.unpack_from(f"<{expected_words}I", content, 0))
    assert content[stream_bytes:const_off] == b"\x00" * (const_off - stream_bytes)
    assert content[const_off:] == b"\x00" * consts_size
    return tiles, in_layout, out_layout, words


def expected_surface(c: int, h: int, w: int):
    row = align_up(w * 2, 64)
    plane = row * h
    return (1, c, h, w, plane, row)


def expected_tiles(c: int, h: int, w: int) -> int:
    row = align_up(w * 2, 64)
    return align_tile(c * h * row) // 16384


def check_hwx(hwx: bytes, expected_tc: int, expected_udw: int, expected_sdw: int):
    parsed = mint_oracles.parse_hwx(hwx, "h14")
    assert parsed["task_decode_errors"] == 0, f"HWX decode errors: {parsed['task_decode_errors']}"
    assert len(parsed["task_descriptors"]) == expected_tc
    pdesc = parsed["programs"][0] if "programs" in parsed else parsed["program_descriptor"]
    trailing = [int(x, 16) for x in pdesc["trailing_words"]]
    assert trailing[28] == expected_udw, f"HWX udw 0x{trailing[28]:x} != 0x{expected_udw:x}"
    assert trailing[18] == expected_sdw, f"HWX sdw 0x{trailing[18]:x} != 0x{expected_sdw:x}"


def verify_oracle_invariants(templates):
    checked = 0
    for op in (*REDUCE_OPS, "layer_norm"):
        for mask in (0x0C, 0x0E):
            for c, h, w in ORACLE_SHAPES:
                out = (c, 1, 1) if (op in REDUCE_OPS and mask == 0x0C) else (
                    (1, 1, 1) if (op in REDUCE_OPS and mask == 0x0E) else (c, h, w)
                )
                oracle = templates[(OP_ENUM[op], (c, h, w), out, mask, True)]
                got_words, got_udw, got_sdw, _, _ = synthesize_expected(templates, op, c, h, w, mask)
                assert got_words == oracle["words"], f"word mismatch for {op} mask=0x{mask:02x} {(c,h,w)}"
                assert got_udw == oracle["udw"], f"udw mismatch for {op} mask=0x{mask:02x} {(c,h,w)}"
                assert got_sdw == oracle["sdw"], f"sdw mismatch for {op} mask=0x{mask:02x} {(c,h,w)}"
                checked += 1
    assert checked == 24
    print(f"PASS: 24/24 decoded H14 spatial pooling/layer_norm templates match closed-form synthesis bit-for-bit")


def verify_novel_shapes(templates):
    compiled = 0

    # 1. Global spatial pooling (axes=[2,3]) across non-oracle C/H/W & bank-pad regimes
    ax23_shapes = (
        (16, 2, 4),    # minimal C=16, H=2 (r030=0x14), r514=0x100 (pad=0)
        (48, 8, 8),    # non-pow2 C=48, r514=0x300 (pad=0)
        (96, 8, 8),    # r514=0x600 -> peBankPad=0x10
        (96, 16, 16),  # r514=0xc00 -> peBankPad=0x20
        (64, 4, 12),   # rectangular H != W, l2Row=0x20
        (32, 8, 24),   # rectangular W=24, l2Row=0x30
        (64, 32, 8),   # H=32 (r030=0x54)
        (256, 16, 16), # multi-page large spatial surface
        (32, 4, 1),    # W=1, H>1
        (64, 16, 32),  # W=32 max width within 64B row
    )
    for op in REDUCE_OPS:
        for c, h, w in ax23_shapes:
            mil = reduce_mil(op, (1, c, h, w), (1, c, 1, 1), (2, 3), True)
            exp_words, _udw, _sdw, tc, cb = synthesize_expected(templates, op, c, h, w, 0x0C)
            blob = compile_mil(mil, fmt="anec")
            tiles, in_l, out_l, got_words = parse_anec(blob, len(exp_words), tc, cb)
            assert got_words == exp_words, f"{op} ax23 {(c,h,w)} stream mismatch"
            assert in_l == expected_surface(c, h, w)
            assert out_l == expected_surface(c, 1, 1)
            assert tiles[5] == expected_tiles(c, h, w)
            assert tiles[4] == expected_tiles(c, 1, 1)
            hwx = compile_mil(mil, fmt="hwx")
            check_hwx(hwx, tc, _udw, _sdw)
            compiled += 1

    # 2. Full-tensor spatial reduction (axes=[1,2,3]), including non-pow2 H
    ax123_shapes = (
        (32, 2, 4),
        (48, 6, 6),    # non-pow2 C and non-pow2 H
        (96, 8, 8),
        (64, 12, 10),  # rectangular non-pow2 H
        (128, 32, 8),  # r518=0x200 -> peBankPad=0x10
        (256, 16, 16),
        (64, 16, 32),  # r518=0x400 -> peBankPad=0x20
        (32, 4, 1),
    )
    for op in REDUCE_OPS:
        for c, h, w in ax123_shapes:
            mil = reduce_mil(op, (1, c, h, w), (1, 1, 1, 1), (1, 2, 3), True)
            exp_words, _udw, _sdw, tc, cb = synthesize_expected(templates, op, c, h, w, 0x0E)
            blob = compile_mil(mil, fmt="anec")
            tiles, in_l, out_l, got_words = parse_anec(blob, len(exp_words), tc, cb)
            assert got_words == exp_words, f"{op} ax123 {(c,h,w)} stream mismatch"
            assert in_l == expected_surface(c, h, w)
            assert out_l == expected_surface(1, 1, 1)
            assert tiles[5] == expected_tiles(c, h, w)
            assert tiles[4] == expected_tiles(1, 1, 1)
            hwx = compile_mil(mil, fmt="hwx")
            check_hwx(hwx, tc, _udw, _sdw)
            compiled += 1

    # 3. Spatial 2D layer_norm (axes=[2,3]) + custom fp16 epsilon
    ln_ax23_cases = (
        ((16, 2, 4), 1e-5),
        ((48, 8, 8), 1e-5),
        ((96, 8, 8), 1e-4),    # r514=0x600 (pad=0x10) + custom eps
        ((96, 16, 16), 1e-3),  # r514=0xc00 (pad=0x20) + custom eps
        ((192, 16, 16), 1e-5), # hdr[6]=0x3 (2 pages)
        ((256, 16, 16), 1e-2), # hdr[6]=0x7 (3 pages) + custom eps
        ((64, 4, 12), 1e-5),
        ((64, 32, 8), 1e-5),
    )
    for (c, h, w), eps in ln_ax23_cases:
        mil = layernorm_mil((1, c, h, w), (2, 3), epsilon=eps)
        exp_words, _udw, _sdw, tc, cb = synthesize_expected(templates, "layer_norm", c, h, w, 0x0C, fp16_bits(eps))
        blob = compile_mil(mil, fmt="anec")
        tiles, in_l, out_l, got_words = parse_anec(blob, len(exp_words), tc, cb)
        assert got_words == exp_words, f"layer_norm ax23 {(c,h,w)} eps={eps} stream mismatch"
        assert in_l == expected_surface(c, h, w)
        assert out_l == expected_surface(c, h, w)
        assert tiles[5] == expected_tiles(c, h, w)
        assert tiles[4] == expected_tiles(c, h, w)
        hwx = compile_mil(mil, fmt="hwx")
        check_hwx(hwx, tc, _udw, _sdw)
        compiled += 1

    # 4. Full-tensor 3D layer_norm (axes=[1,2,3]) + custom fp16 epsilon + scratchDescriptorWord
    ln_ax123_cases = (
        ((32, 2, 4), 1e-5),
        ((64, 4, 12), 1e-4),
        ((96, 8, 8), 1e-5),    # C=96 multiple of 32, t2 pad=0x10
        ((96, 16, 16), 1e-3),  # t0 pad=0x10, t2 pad=0x20
        ((192, 16, 16), 1e-5), # hdr[6]=0x3
        ((256, 16, 16), 1e-2), # hdr[6]=0x7
        ((64, 32, 8), 1e-5),
    )
    for (c, h, w), eps in ln_ax123_cases:
        mil = layernorm_mil((1, c, h, w), (1, 2, 3), epsilon=eps)
        exp_words, _udw, _sdw, tc, cb = synthesize_expected(templates, "layer_norm", c, h, w, 0x0E, fp16_bits(eps))
        blob = compile_mil(mil, fmt="anec")
        tiles, in_l, out_l, got_words = parse_anec(blob, len(exp_words), tc, cb)
        assert got_words == exp_words, f"layer_norm ax123 {(c,h,w)} eps={eps} stream mismatch"
        assert in_l == expected_surface(c, h, w)
        assert out_l == expected_surface(c, h, w)
        assert tiles[5] == expected_tiles(c, h, w)
        assert tiles[4] == expected_tiles(c, h, w)
        hwx = compile_mil(mil, fmt="hwx")
        check_hwx(hwx, tc, _udw, _sdw)
        compiled += 1

    print(f"PASS: {compiled} novel spatial pooling/layer_norm ANEC+HWX compilations verified bit-for-bit")


def verify_fail_closed():
    rejections = [
        ("reduce_sum ax23 non-pow2 H=6", reduce_mil("reduce_sum", (1, 64, 6, 6), (1, 64, 1, 1), (2, 3), True), "H14"),
        ("reduce_mean ax23 W>32", reduce_mil("reduce_mean", (1, 64, 8, 40), (1, 64, 1, 1), (2, 3), True), "H14"),
        ("reduce_max ax23 C unaligned", reduce_mil("reduce_max", (1, 24, 8, 8), (1, 24, 1, 1), (2, 3), True), "H14"),
        ("reduce_sum ax23 keep_dims=false", reduce_mil("reduce_sum", (1, 48, 8, 8), (1, 48), (2, 3), False), "H14"),
        ("reduce_sum ax23 H=64", reduce_mil("reduce_sum", (1, 64, 64, 8), (1, 64, 1, 1), (2, 3), True), "H14"),
        ("reduce_sum ax23 SRAM overflow", reduce_mil("reduce_sum", (1, 1024, 32, 32), (1, 1024, 1, 1), (2, 3), True), "H14"),
        ("reduce_mean ax123 C=16 < 32", reduce_mil("reduce_mean", (1, 16, 8, 8), (1, 1, 1, 1), (1, 2, 3), True), "H14"),
        ("reduce_max ax123 W>32", reduce_mil("reduce_max", (1, 64, 8, 40), (1, 1, 1, 1), (1, 2, 3), True), "H14"),
        ("reduce_sum ax123 H=1", reduce_mil("reduce_sum", (1, 48, 1, 8), (1, 1, 1, 1), (1, 2, 3), True), "H14"),
        ("reduce_sum ax123 SRAM overflow", reduce_mil("reduce_sum", (1, 1024, 32, 32), (1, 1, 1, 1), (1, 2, 3), True), "H14"),
        ("layer_norm ax23 non-pow2 H=12", layernorm_mil((1, 64, 12, 8), (2, 3)), "H14"),
        ("layer_norm ax23 W=17 > 16", layernorm_mil((1, 64, 8, 17), (2, 3)), "H14"),
        ("layer_norm ax23 W=32 > 16", layernorm_mil((1, 64, 8, 32), (2, 3)), "H14"),
        ("layer_norm ax23 W>32", layernorm_mil((1, 64, 8, 40), (2, 3)), "H14"),
        ("layer_norm ax23 zero eps", layernorm_mil((1, 48, 8, 8), (2, 3), epsilon=0.0), "H14"),
        ("layer_norm ax23 neg eps", layernorm_mil((1, 48, 8, 8), (2, 3), epsilon=-1e-5), "H14"),
        ("layer_norm ax123 C=48 not %32", layernorm_mil((1, 48, 8, 8), (1, 2, 3)), "H14"),
        ("layer_norm ax123 W=17 > 16", layernorm_mil((1, 64, 8, 17), (1, 2, 3)), "H14"),
        ("layer_norm ax123 W=32 > 16", layernorm_mil((1, 64, 8, 32), (1, 2, 3)), "H14"),
        ("layer_norm ax123 SRAM overflow", layernorm_mil((1, 1024, 32, 16), (1, 2, 3)), "H14"),
        ("reduce_sum ax23 wrong output", reduce_mil("reduce_sum", (1, 48, 8, 8), (1, 48, 8, 1), (2, 3), True), "H14"),
        ("non-H14 target H17", reduce_mil("reduce_sum", (1, 48, 8, 8), (1, 48, 1, 1), (2, 3), True), "H17"),
        ("non-H14 target H18", layernorm_mil((1, 48, 8, 8), (2, 3)), "H18"),
    ]
    for label, mil, target in rejections:
        res = compile_mil(mil, fmt="anec", target=target, expect_ok=False)
        assert res.returncode != 0, f"expected fail-closed rejection for {label}"
    print(f"PASS: {len(rejections)}/{len(rejections)} out-of-envelope cases fail closed")


def main():
    if not COMPILER.is_file():
        raise SystemExit(f"compiler not found: {COMPILER}")
    templates = load_norm_templates()
    verify_oracle_invariants(templates)
    verify_novel_shapes(templates)
    verify_fail_closed()


if __name__ == "__main__":
    main()

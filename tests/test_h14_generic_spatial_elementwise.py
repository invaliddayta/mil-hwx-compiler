#!/usr/bin/env python3
"""Verify H14 generic spatial same-shape binary and LUT unary elementwise."""

from __future__ import annotations

import pathlib
import re
import struct
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "research"))
import mint_oracles  # noqa: E402

INC_PATH = ROOT / "plugins" / "H14" / "H14ElementwiseTemplates.inc"

BINARY_OPS = [
    (0, "add"),
    (1, "mul"),
    (2, "maximum"),
    (3, "minimum"),
    (4, "sub"),
]

UNARY_OPS = [
    (2, "gelu", 'mode = string("EXACT")'),
    (7, "silu", None),
    (6, "sigmoid", None),
    (9, "tanh", None),
    (12, "elu", "alpha = fp32(1.0)"),
    (3, "leaky_relu", "alpha = fp32(0.125)"),
    (10, "gelu", 'mode = string("SIGMOID_APPROXIMATION")'),
    (11, "gelu", 'mode = string("TANH_APPROXIMATION")'),
    (1, "exp", None),
]


def parse_templates():
    txt = INC_PATH.read_text()
    arrays = {}
    for m in re.finditer(
        r"static constexpr std::uint32_t (kH14Text\d+)\[\] = \{(.*?)\};",
        txt,
        re.S,
    ):
        arrays[m.group(1)] = [
            int(x, 16) for x in re.findall(r"0x[0-9a-fA-F]{8}", m.group(2))
        ]
    consts = {}
    for m in re.finditer(
        r"static constexpr ConstantRun (kH14Constants\d+)\[\] = \{(.*?)\};",
        txt,
        re.S,
    ):
        runs = [
            (int(a), int(b, 16), int(c))
            for a, b, c in re.findall(
                r"\{\s*(\d+),\s*(0x[0-9a-fA-F]+),\s*(\d+)\s*\}", m.group(2)
            )
        ]
        consts[m.group(1)] = runs

    pat = re.compile(
        r"\{\s*ElementwiseKind::(\w+),\s*(\d+),\s*\{\s*(\d+),\s*(\d+),\s*(\d+)\s*\},"
        r"\s*\{\s*(\d+),\s*(\d+),\s*(\d+)\s*\},\s*(kH14Text\d+),\s*std::size\(\9\),"
        r"\s*(\d+),\s*(kH14Constants\d+|nullptr),\s*(?:std::size\(\11\)|0),"
        r"\s*(\d+),\s*(0x[0-9a-fA-F]+),\s*(0x[0-9a-fA-F]+)\s*\}"
    )
    entries = {}
    for r in pat.findall(txt):
        kind, op = r[0], int(r[1])
        a = (int(r[2]), int(r[3]), int(r[4]))
        b = (int(r[5]), int(r[6]), int(r[7]))
        entries[(kind, op, a, b)] = {
            "text_sym": r[8],
            "tasks": int(r[9]),
            "const_sym": None if r[10] == "nullptr" else r[10],
            "const_bytes": int(r[11]),
            "sdw": int(r[12], 16),
            "udw": int(r[13], 16),
        }
    return arrays, consts, entries


def expand_runs(runs, size: int) -> bytes:
    buf = bytearray(size)
    for index, bits, count in runs:
        for i in range(count):
            pos = (index + i) * 2
            buf[pos] = bits & 0xFF
            buf[pos + 1] = (bits >> 8) & 0xFF
    return bytes(buf)


def decode_stream(stream: bytes):
    assert len(stream) % 4 == 0
    words = struct.unpack("<" + "I" * (len(stream) // 4), stream)
    tasks = []
    off = 0
    while off < len(words):
        nwords = (words[off] >> 16) & 0x7FF
        if not nwords:
            off = min(off + 4, len(words))
            continue
        hdr = list(words[off : off + 8])
        extra = 1 if (hdr[7] & 3) == 3 else 0
        cur = off + 8 + extra
        end = off + nwords
        regs = {}
        while cur < end:
            h = words[cur]
            base = h & 0x7FFF
            if h & 0x80000000:
                mask = (h >> 15) & 0xFFFF
                cur += 1
                regs[base * 4] = words[cur]
                cur += 1
                for bit in range(16):
                    if (mask >> bit) & 1:
                        regs[(base + 1 + bit) * 4] = words[cur]
                        cur += 1
            else:
                cnt = ((h >> 15) & 0x3F) + 1
                cur += 1
                for k in range(cnt):
                    regs[(base + k) * 4] = words[cur]
                    cur += 1
        tasks.append((hdr, regs))
        off = min(((off + nwords + 3) // 4) * 4, len(words))
    return tasks


def patch_reg(words, addr: int, val: int):
    words = list(words)
    off = 4
    nwords = (words[off] >> 16) & 0x7FF
    extra = 1 if (words[off + 7] & 3) == 3 else 0
    cur = off + 8 + extra
    end = off + nwords
    while cur < end:
        h = words[cur]
        base = h & 0x7FFF
        if h & 0x80000000:
            mask = (h >> 15) & 0xFFFF
            if addr == base * 4:
                words[cur + 1] = val
                return words
            if addr > base * 4:
                bit = addr // 4 - base - 1
                if bit < 16 and ((mask >> bit) & 1):
                    prec = 1 + sum((mask >> lo) & 1 for lo in range(bit))
                    words[cur + 1 + prec] = val
                    return words
            cur += 1 + 1 + bin(mask).count("1")
        else:
            cnt = ((h >> 15) & 0x3F) + 1
            if base * 4 <= addr < (base + cnt) * 4:
                words[cur + 1 + (addr // 4 - base)] = val
                return words
            cur += 1 + cnt
    raise KeyError(f"register 0x{addr:04x} not found")


def pe_bank_pad(stride: int) -> int:
    if stride == 0:
        return 0
    rem = stride % 0x400
    if rem == 0:
        return 0x20
    if rem == 0x200:
        return 0x10
    return 0


def log2_pow2(v: int) -> int:
    s = 0
    while (1 << s) < v:
        s += 1
    return s


def synth_binary_words(arrays, entries, op: int, c: int, h: int, w: int):
    anchor = entries[("BinaryRuntime", op, (64, 8, 8), (64, 8, 8))]
    ws = list(arrays[anchor["text_sym"]])
    l2_row = max(16, (w * 2 + 15) & ~15)
    in_row = (w * 2 + 63) & ~63
    plane = h * in_row
    surf = c * plane
    r514 = c * l2_row
    r510 = r514 + pe_bank_pad(r514)
    r51c = r510 * h
    r534 = 2 * r51c
    udw = (3 * surf) * 3 // 102400
    ws[4 + 1] = udw
    hw = (h << 16) | w
    r30 = (log2_pow2(h) << 4) | 4
    for addr, val in {
        0x0000: hw,
        0x000C: c,
        0x0010: c,
        0x0014: hw,
        0x002C: h,
        0x0030: r30,
        0x050C: l2_row,
        0x0510: r510,
        0x0514: r514,
        0x0518: r514,
        0x051C: r51c,
        0x0520: l2_row,
        0x0524: r510,
        0x0528: r514,
        0x052C: r514,
        0x0534: r534,
        0x1118: in_row,
        0x111C: plane,
        0x1130: in_row,
        0x1134: plane,
        0x1510: in_row,
        0x1514: plane,
    }.items():
        ws = patch_reg(ws, addr, val)
    return ws, anchor["sdw"], udw


def synth_unary_words(arrays, entries, op: int, c: int, h: int, w: int):
    anchor = entries[("Unary", 2, (64, 8, 8), (64, 8, 8))]
    ws = list(arrays[anchor["text_sym"]])
    l2_row = max(16, (w * 2 + 15) & ~15)
    in_row = (w * 2 + 63) & ~63
    plane = h * in_row
    surf = c * plane
    r514 = c * l2_row
    r510 = r514 + l2_row + 0x10
    r534 = r510 * h
    udw = (2 * surf + 128) * 3 // 102400
    ws[4 + 1] = udw
    hw = (h << 16) | w
    r38 = 0x00200001 | ((7 - log2_pow2(w)) << 16)
    for addr, val in {
        0x0000: hw,
        0x000C: c,
        0x0010: c,
        0x0014: hw,
        0x002C: h,
        0x0038: r38,
        0x050C: l2_row,
        0x0510: r510,
        0x0514: r514,
        0x0518: r514,
        0x0534: r534,
        0x0D10: 0x00003DC5 if op == 1 else 0x00003C00,
        0x1118: in_row,
        0x111C: plane,
        0x1510: in_row,
        0x1514: plane,
    }.items():
        ws = patch_reg(ws, addr, val)
    return ws, anchor["sdw"], udw


def parse_anec(blob: bytes):
    assert len(blob) >= 0x1000, f"ANEC too short: {len(blob)}"
    (
        content_size,
        first_task_bytes,
        task_count,
        stream_bytes,
        consts_size,
        in_count,
        out_count,
    ) = struct.unpack_from("<QIIQQII", blob, 0)
    tiles = struct.unpack_from("<32I", blob, 0x28)
    outputs = [
        struct.unpack_from("<6Q", blob, 0xA8 + (4 - i) * 48)
        for i in range(out_count)
    ]
    inputs = [
        struct.unpack_from("<6Q", blob, 0xA8 + (5 + i) * 48)
        for i in range(in_count)
    ]
    content = blob[0x1000:]
    assert len(content) == content_size
    task_stream = content[:stream_bytes]
    padded_stream = (stream_bytes + 0x3F) & ~0x3F
    constants = content[padded_stream : padded_stream + consts_size]
    return {
        "task_count": task_count,
        "first_task_bytes": first_task_bytes,
        "task_stream": task_stream,
        "constants": constants,
        "inputs": inputs,
        "outputs": outputs,
        "tiles": tiles,
    }


def make_binary_mil(op_name: str, c: int, h: int, w: int, fuse_relu: bool = False) -> str:
    shape = f"[1, {c}, {h}, {w}]"
    if fuse_relu:
        return (
            'program(1.3)\n'
            '[buildInfo = dict<string, string>({})]\n'
            '{\n'
            f'  func main<ios18>(tensor<fp16, {shape}> x, tensor<fp16, {shape}> y) {{\n'
            f'    tensor<fp16, {shape}> mid = {op_name}(x = x, y = y)[name = string("op0")];\n'
            f'    tensor<fp16, {shape}> out = relu(x = mid)[name = string("op1")];\n'
            '  } -> (out);\n'
            '}\n'
        )
    return (
        'program(1.3)\n'
        '[buildInfo = dict<string, string>({})]\n'
        '{\n'
        f'  func main<ios18>(tensor<fp16, {shape}> x, tensor<fp16, {shape}> y) {{\n'
        f'    tensor<fp16, {shape}> out = {op_name}(x = x, y = y)[name = string("op0")];\n'
        '  } -> (out);\n'
        '}\n'
    )


def make_unary_mil(op_name: str, extra_arg: str | None, c: int, h: int, w: int) -> str:
    shape = f"[1, {c}, {h}, {w}]"
    args = f"x = x, {extra_arg}" if extra_arg else "x = x"
    return (
        'program(1.3)\n'
        '[buildInfo = dict<string, string>({})]\n'
        '{\n'
        f'  func main<ios18>(tensor<fp16, {shape}> x) {{\n'
        f'    tensor<fp16, {shape}> out = {op_name}({args})[name = string("op0")];\n'
        '  } -> (out);\n'
        '}\n'
    )


def compile_mil(
    compiler: pathlib.Path,
    mil_text: str,
    fmt: str,
    target: str = "H14",
    schedule: str | None = None,
):
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        mil_path = root / "model.mil"
        out_dir = root / "out"
        out_dir.mkdir()
        mil_path.write_text(mil_text)
        cmd = [
            str(compiler),
            "--mil",
            str(mil_path),
            "--model-root",
            str(root),
            "--output",
            str(out_dir),
            "--target",
            target,
            "--format",
            fmt,
        ]
        if schedule:
            cmd.extend(["--schedule", schedule])
        proc = subprocess.run(cmd, capture_output=True, text=True)
        ext = ".anec" if fmt == "anec" else ".hwx"
        matches = sorted(out_dir.glob(f"*{ext}"))
        data = matches[0].read_bytes() if len(matches) == 1 else b""
        return proc.returncode, data, proc.stderr


def main() -> int:
    if len(sys.argv) != 2:
        print(f"usage: {sys.argv[0]} PATH_TO_MIL_HWXC", file=sys.stderr)
        return 64
    compiler = pathlib.Path(sys.argv[1])
    arrays, consts, entries = parse_templates()

    # 1. Verify 18/18 decoded Apple H14 spatial templates word-for-word bit-exact.
    decoded_checked = 0
    for op, _ in BINARY_OPS:
        for shape in [(64, 8, 8), (128, 16, 16)]:
            exp = entries[("BinaryRuntime", op, shape, shape)]
            got_ws, got_sdw, got_udw = synth_binary_words(arrays, entries, op, *shape)
            assert got_ws == arrays[exp["text_sym"]], f"binary template mismatch op={op} {shape}"
            assert got_sdw == exp["sdw"] and got_udw == exp["udw"]
            decoded_checked += 1
    for op in (2, 7):
        for shape in [(64, 8, 8), (128, 16, 16), (256, 32, 32), (768, 16, 16)]:
            exp = entries[("Unary", op, shape, shape)]
            got_ws, got_sdw, got_udw = synth_unary_words(arrays, entries, op, *shape)
            assert got_ws == arrays[exp["text_sym"]], f"unary template mismatch op={op} {shape}"
            assert got_sdw == exp["sdw"] and got_udw == exp["udw"]
            decoded_checked += 1
    assert decoded_checked == 18
    print(f"PASS: {decoded_checked}/18 decoded H14 spatial elementwise templates bit-exact")

    # Build reference LUT table map from {64, 1, 1} templates (or {768, 1, 1} for gelu approx)
    lut_by_op = {}
    for (kind, op, a, _), info in entries.items():
        if kind == "Unary" and info["const_bytes"] == 128 and info["const_sym"]:
            lut_by_op.setdefault(
                op, expand_runs(consts[info["const_sym"]], info["const_bytes"])
            )

    # 2. Novel out-of-template spatial BinaryRuntime ANEC + HWX checks across
    #    all 5 ops, H in {4, 8, 16}, non-square W, and all 3 bank-padding regimes.
    novel_bin_shapes = [
        (48, 4, 4),    # r514=0x300 (pad 0x00)
        (64, 4, 16),   # H=4, W=16 max (l2Row=0x20, r514=0x800, pad 0x20)
        (32, 8, 8),    # r514=0x200 (pad 0x10)
        (96, 8, 8),    # r514=0x600 (pad 0x10)
        (80, 8, 12),   # non-square W=12 (l2Row=0x20, r514=0xa00, pad 0x10)
        (64, 16, 12),  # non-square H=16, W=12 (l2Row=0x20, r514=0x800, pad 0x20)
        (160, 16, 16), # r514=0x1400 (pad 0x20)
        (256, 16, 16), # r514=0x2000 (pad 0x20, r534=0x40400)
        (512, 16, 16), # r514=0x4000 (pad 0x20, r534=0x80400 <= 0x80a00)
    ]
    novel_compiled = 0
    for op, op_name in BINARY_OPS:
        for c, h, w in novel_bin_shapes:
            assert ("BinaryRuntime", op, (c, h, w), (c, h, w)) not in entries
            mil = make_binary_mil(op_name, c, h, w)
            rc, anec_bytes, err = compile_mil(compiler, mil, "anec")
            assert rc == 0, f"ANEC failed for binary {op_name} {(c,h,w)}: {err}"
            anec = parse_anec(anec_bytes)
            exp_ws, exp_sdw, exp_udw = synth_binary_words(arrays, entries, op, c, h, w)
            exp_stream = struct.pack("<" + "I" * len(exp_ws), *exp_ws)
            assert anec["task_count"] == 1
            assert anec["task_stream"] == exp_stream, f"stream mismatch binary {op_name} {(c,h,w)}"
            in_row = (w * 2 + 63) & ~63
            plane = h * in_row
            exp_tiles = (c * plane + 0x3FFF) // 0x4000
            assert anec["inputs"] == [(1, c, h, w, plane, in_row), (1, c, h, w, plane, in_row)]
            assert anec["outputs"] == [(1, c, h, w, plane, in_row)]
            assert anec["tiles"][4] == exp_tiles
            assert anec["tiles"][5] == exp_tiles
            assert anec["tiles"][6] == exp_tiles

            rc2, hwx_bytes, err2 = compile_mil(compiler, mil, "hwx")
            assert rc2 == 0, f"HWX failed for binary {op_name} {(c,h,w)}: {err2}"
            parsed = mint_oracles.parse_hwx(hwx_bytes, "h14")
            tw = [
                int(x, 16) if isinstance(x, str) else x
                for x in parsed["program_descriptor"]["trailing_words"]
            ]
            assert tw[20] == exp_sdw, f"prc mismatch {op_name} {(c,h,w)}: {tw[20]:#x} != {exp_sdw:#x}"
            assert tw[28] == exp_udw, f"udw mismatch {op_name} {(c,h,w)}: {tw[28]:#x} != {exp_udw:#x}"
            novel_compiled += 1

    # 3. Verify composed --schedule chain spatial binary + relu fusion!
    fused_checked = 0
    for op, op_name in BINARY_OPS:
        for c, h, w in [(96, 8, 8), (160, 16, 16)]:
            mil = make_binary_mil(op_name, c, h, w, fuse_relu=True)
            rc, anec_bytes, err = compile_mil(compiler, mil, "anec", schedule="chain")
            assert rc == 0, f"fused binary+relu failed {op_name} {(c,h,w)}: {err}"
            anec = parse_anec(anec_bytes)
            assert anec["task_count"] == 1
            tasks = decode_stream(anec["task_stream"])
            assert (tasks[0][1][0x0900] & 0x20) == 0x20, f"ReLU bit not set for {op_name} {(c,h,w)}"
            rc2, hwx_bytes, err2 = compile_mil(compiler, mil, "hwx", schedule="chain")
            assert rc2 == 0, f"fused binary+relu HWX failed {op_name} {(c,h,w)}: {err2}"
            fused_checked += 1

    # 4. Novel out-of-template spatial LUT Unary ANEC + HWX checks across all 9 ops.
    novel_unary_shapes = [
        (128, 8, 8),
        (192, 8, 8),
        (64, 16, 16),
        (96, 16, 16),
        (256, 16, 16),
        (512, 16, 16),
        (64, 32, 32),
        (128, 32, 32),
        (192, 32, 32),
    ]
    for op, op_name, extra in UNARY_OPS:
        for c, h, w in novel_unary_shapes:
            assert ("Unary", op, (c, h, w), (c, h, w)) not in entries
            mil = make_unary_mil(op_name, extra, c, h, w)
            rc, anec_bytes, err = compile_mil(compiler, mil, "anec")
            assert rc == 0, f"ANEC failed for unary {op_name}({extra}) {(c,h,w)}: {err}"
            anec = parse_anec(anec_bytes)
            exp_ws, exp_sdw, exp_udw = synth_unary_words(arrays, entries, op, c, h, w)
            exp_stream = struct.pack("<" + "I" * len(exp_ws), *exp_ws)
            assert anec["task_count"] == 1
            assert anec["task_stream"] == exp_stream, f"stream mismatch unary {op_name} {(c,h,w)}"
            assert anec["constants"] == lut_by_op[op], f"LUT constant mismatch unary {op_name}"
            in_row = (w * 2 + 63) & ~63
            plane = h * in_row
            exp_tiles = (c * plane + 0x3FFF) // 0x4000
            assert anec["inputs"] == [(1, c, h, w, plane, in_row)]
            assert anec["outputs"] == [(1, c, h, w, plane, in_row)]
            assert anec["tiles"][4] == exp_tiles
            assert anec["tiles"][5] == exp_tiles

            rc2, hwx_bytes, err2 = compile_mil(compiler, mil, "hwx")
            assert rc2 == 0, f"HWX failed for unary {op_name} {(c,h,w)}: {err2}"
            parsed = mint_oracles.parse_hwx(hwx_bytes, "h14")
            tw = [
                int(x, 16) if isinstance(x, str) else x
                for x in parsed["program_descriptor"]["trailing_words"]
            ]
            assert tw[20] == exp_sdw, f"prc mismatch unary {op_name} {(c,h,w)}: {tw[20]:#x} != {exp_sdw:#x}"
            assert tw[28] == exp_udw, f"udw mismatch unary {op_name} {(c,h,w)}"
            novel_compiled += 1

    print(
        f"PASS: {novel_compiled} novel spatial ANEC+HWX compilations + "
        f"{fused_checked} fused spatial binary+relu verified"
    )

    # 5. H17/H18 target isolation guards (use C*H*W > 65520 for unary so it
    #    does not flatten into the cross-generation {C,1,1} genericUnary path).
    guards = 0
    for target in ("H17", "H18"):
        for mil in (
            make_binary_mil("add", 96, 8, 8),
            make_unary_mil("gelu", 'mode = string("EXACT")', 128, 32, 32),
        ):
            rc, _, _ = compile_mil(compiler, mil, "hwx", target=target)
            assert rc != 0, f"{target} unexpectedly accepted H14-only spatial shape"
            guards += 1

    # 6. Fail-closed rejections on H14.
    #    Note: avoid shapes whose flattened C*H*W hits an existing {C,1,1} template
    #    (e.g. avoid C*H*W in {64,96,128,200,256,300,512,768,1024,2048,3072,4096,8192,16384}).
    reject_mils = [
        # Binary spatial rejections (use C*H*W > 16384 where needed so shapes
        # do not flatten into the {C,1,1} genericBinary envelope).
        ("binary real_div spatial", make_binary_mil("real_div", 96, 8, 8)),
        ("binary C not mult 16", make_binary_mil("add", 136, 16, 8)),
        ("binary C < 16", make_binary_mil("mul", 10, 64, 32)),
        ("binary H not pow2 in {4,8,16}", make_binary_mil("add", 512, 6, 6)),
        ("binary H=32 out of decoded 0x30", make_binary_mil("add", 64, 32, 16)),
        ("binary W=17 > 16", make_binary_mil("add", 128, 8, 17)),
        ("binary W=32 > 16", make_binary_mil("mul", 128, 8, 32)),
        ("binary W > 32", make_binary_mil("sub", 64, 8, 40)),
        ("binary L2 overflow", make_binary_mil("add", 528, 16, 16)),
        # Unary spatial rejections (use C*H*W > 65520 so shapes do not flatten
        # into the {C,1,1} genericUnary envelope).
        ("unary non-square", make_unary_mil("gelu", 'mode = string("EXACT")', 544, 8, 16)),
        ("unary H=4 out of decoded 0x38", make_unary_mil("gelu", 'mode = string("EXACT")', 4112, 4, 4)),
        ("unary H=64 out of decoded 0x38", make_unary_mil("silu", None, 64, 64, 64)),
        ("unary r514 not mult 0x400 (8x8)", make_unary_mil("gelu", 'mode = string("EXACT")', 1056, 8, 8)),
        ("unary r514 not mult 0x400 (16x16)", make_unary_mil("silu", None, 272, 16, 16)),
        ("unary L2 overflow (32x32)", make_unary_mil("gelu", 'mode = string("EXACT")', 272, 32, 32)),
        ("unary unsupported abs spatial", make_unary_mil("abs", None, 128, 32, 32)),
        ("unary unsupported sqrt spatial", make_unary_mil("sqrt", None, 128, 32, 32)),
        ("unary unsupported rsqrt spatial", make_unary_mil("rsqrt", "epsilon = fp32(1e-6)", 128, 32, 32)),
        ("unary unsupported softplus spatial", make_unary_mil("softplus", None, 128, 32, 32)),
    ]
    for label, mil in reject_mils:
        rc, _, _ = compile_mil(compiler, mil, "hwx")
        assert rc != 0, f"fail-closed violation: {label} unexpectedly succeeded"

    print(
        f"PASS: {guards}/{guards} H17/H18 isolation guards + "
        f"{len(reject_mils)}/{len(reject_mils)} fail-closed rejections"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

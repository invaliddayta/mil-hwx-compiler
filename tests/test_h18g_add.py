"""H18G elementwise add and biased linear: every (row, 256-column tile) pair
emits one oracle 256-add ANEP pack whose two input surfaces hold one fp16 on
each 64-byte row. The test unpacks both surfaces back to the operand slices,
checks the manifest's per-program runProg and linking, verifies a biased
linear emits matvec + add-bias pairs whose in5 is the engine-rounding
(fp32 accumulate, ties away from zero) matvec output, and covers refusals."""
import json
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

W = 256
SURFACE = 0x4000
PITCH = 64
ADD_BYTES = 51616


def mil_add(x_shape, y_shape, const_y):
    y_decl = (
        f'    tensor<fp16, {y_shape}> y2 = const()[name = string("c"), '
        f'val = tensor<fp16, {y_shape}>(BLOBFILE(path = string('
        f'"@model_path/c.bin"), offset = uint64(64)))];'
        if const_y else
        f'    tensor<fp16, {y_shape}> y2 = input'
    )
    inputs = ("x" if const_y else "x, tensor<fp16, " + y_shape + "> y2")
    return f"""program(1.3)
[buildInfo = dict<string, string>({{}})]
{{
  func main<ios18>(tensor<fp16, {x_shape}> {inputs}) {{
    {y_decl if const_y else ""}
    tensor<fp16, {y_shape}> y = add(x = x, y = y2)[name = string("y")];
  }} -> (y);
}}
"""


def mil_linear(x_shape, w_shape, y_shape, bias):
    bias_op = (
        f'    tensor<fp16, [{w_shape.split(", ")[0][1:]}]> b = const()'
        f'[name = string("b"), val = tensor<fp16, '
        f'[{w_shape.split(", ")[0][1:]}]>(BLOBFILE(path = string('
        f'"@model_path/bias.bin"), offset = uint64(64)))];'
        if bias else "")
    bias_arg = "bias = b, " if bias else ""
    return f"""program(1.3)
[buildInfo = dict<string, string>({{}})]
{{
  func main<ios18>(tensor<fp16, {x_shape}> x) {{
    {bias_op}tensor<fp16, {w_shape}> w = const()[name = string("w"), val = tensor<fp16, {w_shape}>(BLOBFILE(path = string("@model_path/weights.bin"), offset = uint64(64)))];
    tensor<fp16, {y_shape}> y = linear({bias_arg}weight = w, x = x)[name = string("y")];
  }} -> (y);
}}
"""


def blob(payload):
    header = bytearray(128)
    struct.pack_into("<II", header, 0, 1, 2)
    struct.pack_into("<IIQQ", header, 64, 0xDEADBEEF, 1, len(payload), 128)
    return header + payload


def compile_h18g(compiler, root, out, input_path=None):
    args = [compiler, "--target", "H18G", "--mil", root / "model.mil",
            "--model-root", root, "--output", root / out]
    if input_path is not None:
        args += ["--input", input_path]
    return subprocess.run(args, capture_output=True, text=True, check=False)


def add_io_offsets(pack):
    _, _, nsec, nio = struct.unpack_from("<IIII", pack, 0)
    assert (nsec, nio) == (6, 3)
    recs = [struct.unpack_from("<I4xQQ", pack, 0x20 + i * 0x20)
            for i in range(nsec + nio)]
    return recs[nsec][2], recs[nsec + 1][2], recs[nsec + 2][2]


def add_sec4(pack):
    """section-4 (operation) header + slot->buffer binding words."""
    off = struct.unpack_from("<Q", pack, 0x20 + 3 * 0x20 + 16)[0]
    return struct.unpack_from("<10I", pack, off)


def add_surface(pack, offset, n=W):
    return [struct.unpack_from("<e", pack, offset + i * PITCH)[0]
            for i in range(n)]


def fp16_rna(v):
    """fp32 -> fp16, exact midpoints away from zero (the engine's rounding)."""
    b = struct.unpack("<I", struct.pack("<f", v))[0]
    sign = (b >> 16) & 0x8000
    e = ((b >> 23) & 0xff) - 127 + 15
    m = b & 0x7fffff
    if e >= 31:
        return sign | 0x7c00
    if e <= 0:
        if e < -10:
            return sign
        m |= 0x800000
        shift = 14 - e
        h = sign | (m >> shift)
        if (m & ((1 << shift) - 1)) >= (1 << (shift - 1)):
            h += 1
        return h
    h = sign | (e << 10) | (m >> 13)
    if (m & 0x1fff) >= 0x1000:
        h += 1
    return h


def f32(v):
    return struct.unpack("<f", struct.pack("<f", v))[0]


def main():
    compiler = Path(sys.argv[1]).resolve()
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)

        # runtime/runtime add [2,512]+[2,512] -> 2 rows x 2 tiles = 4 packs.
        xv = [((17 * i + 7) % 101 - 50) / 64 for i in range(2 * 512)]
        yv = [((23 * i + 11) % 103 - 51) / 96 for i in range(2 * 512)]
        (root / "xy.fp16").write_bytes(
            struct.pack("<1024e", *xv) + struct.pack("<1024e", *yv))
        (root / "model.mil").write_text(
            mil_add("[2, 512]", "[2, 512]", const_y=False))
        result = compile_h18g(compiler, root, "out-add", root / "xy.fp16")
        assert result.returncode == 0, result.stderr
        manifest = json.loads((root / "out-add" / "manifest.json").read_bytes())
        assert manifest["rows"] == 2 and manifest["columnTiles"] == 2
        assert len(manifest["programs"]) == 4
        xh = struct.unpack("<1024e", (root / "xy.fp16").read_bytes()[:2048])
        yh = struct.unpack("<1024e", (root / "xy.fp16").read_bytes()[2048:])
        for i, program in enumerate(manifest["programs"]):
            row, tile = i // 2, i % 2
            assert program["kind"] == "add"
            assert program["taskDescriptors"] == 1
            assert program["bytes"] == ADD_BYTES
            elem = row * 512 + tile * W
            assert program["inputByteOffset"] == elem * 2
            assert program["inputBByteOffset"] == 2048 + elem * 2
            assert program["slot"] == i % 16
            slot_base = 0x30000000 + program["slot"] * 0x60000
            assert program["runProg"]["bufs"] == slot_base
            assert program["runProg"]["text"] == slot_base + 3 * SURFACE
            pack = (root / "out-add" / program["file"]).read_bytes()
            a_off, b_off, _ = add_io_offsets(pack)
            assert add_surface(pack, a_off) == list(xh[elem:elem + W]), i
            assert add_surface(pack, b_off) == list(yh[elem:elem + W]), i
            # sec4 binds the task stream's own slot refs by io-record class:
            # 6->in5 (0x93xx load), 7->in6 (0x93xx load), 8->out4 (0x94xx
            # store) - the m6 zero-store bug's fix.
            assert add_sec4(pack) == (1, 0, 0, 3, 6, 5, 7, 6, 8, 4), i
        print("add [2,512]+[2,512]: 4 packs, surfaces/runProg verified")

        # const-bias add: b surface is the const blob's (row,tile) slice.
        cv = [((31 * i + 3) % 97 - 48) / 128 for i in range(2 * 512)]
        (root / "c.bin").write_bytes(blob(struct.pack("<1024e", *cv)))
        (root / "x.fp16").write_bytes(struct.pack("<1024e", *xv))
        (root / "model.mil").write_text(
            mil_add("[2, 512]", "[2, 512]", const_y=True))
        result = compile_h18g(compiler, root, "out-badd", root / "x.fp16")
        assert result.returncode == 0, result.stderr
        manifest = json.loads((root / "out-badd" / "manifest.json").read_bytes())
        ch = struct.unpack("<1024e", (root / "c.bin").read_bytes()[128:])
        for i, program in enumerate(manifest["programs"]):
            elem = program["row"] * 512 + program["columnTile"] * W
            pack = (root / "out-badd" / program["file"]).read_bytes()
            a_off, b_off, _ = add_io_offsets(pack)
            assert add_surface(pack, b_off) == list(ch[elem:elem + W]), i
            assert "inputBByteOffset" not in program
        print("const-bias add: 4 packs, b = const slices, no inputBByteOffset")

        # rank-1 [columns] const broadcasts across rows: [1,512] + [512]
        # emits 2 packs whose b slices index the blob by tile only.
        c1h = list(struct.unpack(
            "<512e", struct.pack("<512e", *cv[:512])))
        (root / "c1.bin").write_bytes(blob(struct.pack("<512e", *cv[:512])))
        (root / "x1.fp16").write_bytes(struct.pack("<512e", *xv[:512]))
        (root / "model.mil").write_text(f"""program(1.3)
[buildInfo = dict<string, string>({{}})]
{{
  func main<ios18>(tensor<fp16, [1, 512]> x) {{
    tensor<fp16, [512]> y2 = const()[name = string("c"), val = tensor<fp16, [512]>(BLOBFILE(path = string("@model_path/c1.bin"), offset = uint64(64)))];
    tensor<fp16, [1, 512]> y = add(x = x, y = y2)[name = string("y")];
  }} -> (y);
}}
""")
        result = compile_h18g(compiler, root, "out-bcast", root / "x1.fp16")
        assert result.returncode == 0, result.stderr
        manifest = json.loads((root / "out-bcast" / "manifest.json").read_bytes())
        assert len(manifest["programs"]) == 2
        for program in manifest["programs"]:
            tile = program["columnTile"]
            pack = (root / "out-bcast" / program["file"]).read_bytes()
            a_off, b_off, _ = add_io_offsets(pack)
            assert add_surface(pack, b_off) == list(c1h[tile * W:(tile + 1) * W])
        print("rank-1 [512] const broadcasts: 2 packs, b indexed by tile only")

        # biased linear [1,256] -> matvec + add-bias; add's in5 is the RNA
        # matvec output, in6 the bias payload.
        weights = struct.pack("<65536e", *(
            ((7 * r + 3 * c + 5) % 61 - 30) / 64
            for r in range(W) for c in range(W)))
        bias = struct.pack("<256e", *(((13 * i + 5) % 29 - 14) / 64
                                      for i in range(W)))
        (root / "weights.bin").write_bytes(blob(weights))
        (root / "bias.bin").write_bytes(blob(bias))
        xrow = struct.pack("<256e", *(((19 * i + 31) % 89 - 44) / 128
                                     for i in range(W)))
        (root / "x.fp16").write_bytes(xrow)
        (root / "model.mil").write_text(
            mil_linear("[1, 256]", "[256, 256]", "[1, 256]", bias=True))
        result = compile_h18g(compiler, root, "out-linb", root / "x.fp16")
        assert result.returncode == 0, result.stderr
        manifest = json.loads((root / "out-linb" / "manifest.json").read_bytes())
        assert [p["kind"] for p in manifest["programs"]] == ["matvec", "add-bias"]
        assert manifest["programs"][1]["addsBiasToProgram"] == 0
        addp = (root / "out-linb" / "program-1.anep").read_bytes()
        a_off, b_off, _ = add_io_offsets(addp)
        want_bias = list(struct.unpack("<256e", bias))
        assert add_surface(addp, b_off) == want_bias
        xw = struct.unpack("<256e", xrow)
        ws = struct.unpack("<65536H", weights)
        want_out = []
        for n in range(W):
            s = f32(0.0)
            for k in range(W):
                wk = struct.unpack("<e", struct.pack("<H", ws[n * W + k]))[0]
                s = f32(s + f32(xw[k] * wk))
            want_out.append(fp16_rna(s))
        got_out = [struct.unpack_from("<H", addp, a_off + i * PITCH)[0]
                   for i in range(W)]
        assert got_out == want_out
        print("biased linear: matvec + add-bias, in5 = f32-acc RNA matvec out")

        # refusals
        (root / "model.mil").write_text(
            mil_add("[2, 512]", "[2, 512]", const_y=False))
        (root / "short.fp16").write_bytes(b"\0" * 2048)
        result = compile_h18g(compiler, root, "out-short", root / "short.fp16")
        assert result.returncode != 0 and "h18g.invalid-input" in result.stderr
        (root / "model.mil").write_text(
            mil_add("[2, 384]", "[2, 384]", const_y=False))
        result = compile_h18g(compiler, root, "out-odd", root / "short.fp16")
        assert result.returncode != 0 and "tile by 256" in result.stderr
        (root / "model.mil").write_text(
            mil_linear("[1, 256]", "[256, 256]", "[1, 256]", bias=True))
        # linear args must be exactly {bias, weight, x}: this MIL is fine, so
        # refusal coverage stays in the add shape checks above.
        print("refusals: short --input, non-256 columns")

    print("H18G add + biased-linear tests passed")


if __name__ == "__main__":
    main()

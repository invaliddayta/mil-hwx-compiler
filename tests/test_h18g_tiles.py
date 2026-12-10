"""H18G tiled matmul and linear: every (row, column tile) pair emits one ANEP
pack — the device-proven 256x256 matvec at reduction 256, or the oracle-
synthesized K=1024/N=64 pack under MIL_HWXC_H18G_EXPERIMENTAL_MATVEC. The test
untiles each pack's coefficient region back to the weight slab and the input
surface back to the row vector, checks the manifest's row/tile mapping and the
k1024_n64 task-stream fields, and covers the refusals (unsupported reduction,
biased linear, non-tiled columns)."""
import json
import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

W = 256
SURFACE = 0x4000


def mil_matmul(x_shape, w_shape, y_shape, transpose_y="f"):
    return f"""program(1.3)
[buildInfo = dict<string, string>({{}})]
{{
  func main<ios18>(tensor<fp16, {x_shape}> x) {{
    bool f = const()[name = string("f"), val = bool(false)];
    bool t = const()[name = string("t"), val = bool(true)];
    tensor<fp16, {w_shape}> w = const()[name = string("w"), val = tensor<fp16, {w_shape}>(BLOBFILE(path = string("@model_path/weights.bin"), offset = uint64(64)))];
    tensor<fp16, {y_shape}> y = matmul(transpose_x = f, transpose_y = {transpose_y}, x = x, y = w)[name = string("y")];
  }} -> (y);
}}
"""


def mil_linear(x_shape, w_shape, y_shape, bias=False):
    bias_op = f"""tensor<fp16, [{w_shape.split(', ')[0][1:]}]> b = const()[name = string("b"), val = tensor<fp16, [{w_shape.split(', ')[0][1:]}]>(BLOBFILE(path = string("@model_path/bias.bin"), offset = uint64(64)))];
    """ if bias else ""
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


def write_weights(root, rows, cols, name="weights.bin"):
    weights = struct.pack(f"<{rows * cols}e", *(
        ((7 * r + 3 * c + 5) % 61 - 30) / 64
        for r in range(rows) for c in range(cols)))
    (root / name).write_bytes(blob(weights))
    return weights


def compile_h18g(compiler, root, out, input_path=None):
    args = [compiler, "--target", "H18G", "--mil", root / "model.mil",
            "--model-root", root, "--output", root / out]
    if input_path is not None:
        args += ["--input", input_path]
    return subprocess.run(args, capture_output=True, text=True, check=False)


def sections(pack):
    _, _, nsec, nio = struct.unpack_from("<IIII", pack, 0)
    assert (nsec, nio) == (6, 2)
    return {sid: (sz, off) for sid, sz, off in (
        struct.unpack_from("<I4xQQ", pack, 0x20 + i * 0x20) for i in range(nsec))}


def until_weights(pack, kdim=W, ndim=W):
    """Invert the encoder's column-tile weight packing into a [K,N] fp16 slab."""
    size, offset = sections(pack)[2]
    coeff = pack[offset + SURFACE:offset + size]
    assert len(coeff) == kdim * ndim * 2
    slab = [0] * (kdim * ndim)
    pos = 0
    for n0 in range(0, ndim, 16):
        for k in range(kdim):
            for t in range(16):
                slab[k * ndim + n0 + t] = struct.unpack_from("<H", coeff, pos)[0]
                pos += 2
    return slab


def input_surface(pack):
    # The input surface embeds the fp16 vector dense at its base.
    offset = struct.unpack_from("<I", pack, 0x20 + 7 * 0x20 + 16)[0]
    return struct.unpack_from("<256e", pack, offset)


def main():
    compiler = Path(sys.argv[1]).resolve()
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        x = [((29 * i + 13) % 251 - 125) / 128 for i in range(2 * W)]
        (root / "x.fp16").write_bytes(struct.pack("<512e", *x))

        # matmul [2,256] x [256,512] -> 2 rows x 2 column tiles = 4 programs.
        weights = write_weights(root, W, 2 * W)
        (root / "model.mil").write_text(
            mil_matmul("[2, 256]", "[256, 512]", "[2, 512]"))
        result = compile_h18g(compiler, root, "out-mm", root / "x.fp16")
        assert result.returncode == 0, result.stderr
        manifest = json.loads((root / "out-mm" / "manifest.json").read_bytes())
        assert manifest["rows"] == 2 and manifest["columnTiles"] == 2
        assert len(manifest["programs"]) == 4
        source = struct.unpack("<131072H", blob(weights)[128:])
        for i, program in enumerate(manifest["programs"]):
            row, tile = i // 2, i % 2
            assert program["row"] == row and program["columnTile"] == tile
            assert program["inputByteOffset"] == row * 512
            assert program["outputColumns"] == [tile * W, (tile + 1) * W]
            assert program["taskDescriptors"] == 2
            pack = (root / "out-mm" / program["file"]).read_bytes()
            assert program["bytes"] == len(pack)
            got_row = input_surface(pack)
            want_row = struct.unpack("<256e", (root / "x.fp16").read_bytes()[row * 512:(row + 1) * 512])
            assert tuple(got_row) == want_row, (i, got_row[:4], want_row[:4])
            slab = until_weights(pack)
            want = [source[k * 2 * W + tile * W + n]
                    for k in range(W) for n in range(W)]
            assert slab == want, (i, "slab mismatch")
        print("matmul [2,256]x[256,512]: 4 packs, rows/tiles/input/coefficients verified")

        # linear [1,4,256] x weight [512,256] -> 4 rows x 2 tiles = 8 programs;
        # the [out,in] weight transposes per tile into the proven slab layout.
        write_weights(root, 2 * W, W)
        (root / "x4.fp16").write_bytes(struct.pack("<1024e",
            *(((19 * i + 31) % 509 - 254) / 256 for i in range(4 * W))))
        (root / "model.mil").write_text(
            mil_linear("[1, 4, 256]", "[512, 256]", "[1, 4, 512]"))
        result = compile_h18g(compiler, root, "out-lin", root / "x4.fp16")
        assert result.returncode == 0, result.stderr
        manifest = json.loads((root / "out-lin" / "manifest.json").read_bytes())
        assert len(manifest["programs"]) == 8
        source = struct.unpack("<131072H", (root / "weights.bin").read_bytes()[128:])
        for i, program in enumerate(manifest["programs"]):
            row, tile = i // 2, i % 2
            pack = (root / "out-lin" / program["file"]).read_bytes()
            slab = until_weights(pack)
            want = [source[(tile * W + n) * W + k]
                    for k in range(W) for n in range(W)]
            assert slab == want, (i, "linear slab mismatch")
        print("linear [1,4,256]x[512,256]: 8 packs, transposed slabs verified")

        # matmul transpose_y=true with w[256,256] == linear with the same
        # weight: identical pack bytes prove the layouts agree.
        (root / "model.mil").write_text(
            mil_matmul("[1, 256]", "[256, 256]", "[1, 256]", transpose_y="t"))
        (root / "x1.fp16").write_bytes(struct.pack("<256e", *x[:W]))
        result = compile_h18g(compiler, root, "out-ty", root / "x1.fp16")
        assert result.returncode == 0, result.stderr
        (root / "model.mil").write_text(
            mil_linear("[1, 256]", "[256, 256]", "[1, 256]"))
        result = compile_h18g(compiler, root, "out-l1", root / "x1.fp16")
        assert result.returncode == 0, result.stderr
        assert (root / "out-ty" / "program-0.anep").read_bytes() == \
               (root / "out-l1" / "program-0.anep").read_bytes()
        print("matmul(transpose_y) == linear: identical pack")

        # The K=1024/N=64 matvec (Qwen4 shared-expert shape): gated behind
        # MIL_HWXC_H18G_EXPERIMENTAL_MATVEC, then [1,1024] x [384,1024] emits
        # six 64-column programs whose slabs slice the [384,1024] linear weight.
        write_weights(root, 384, 1024)
        (root / "xk.fp16").write_bytes(struct.pack("<1024e", *([0.5] * 1024)))
        (root / "model.mil").write_text(
            mil_linear("[1, 1024]", "[384, 1024]", "[1, 384]"))
        result = compile_h18g(compiler, root, "out-gate", root / "xk.fp16")
        assert result.returncode != 0 and "h18g.unsupported-program" in result.stderr
        env = dict(os.environ, MIL_HWXC_H18G_EXPERIMENTAL_MATVEC="1")
        args = [str(compiler), "--target", "H18G", "--mil", str(root / "model.mil"),
                "--model-root", str(root), "--output", str(root / "out-kn"),
                "--input", str(root / "xk.fp16")]
        result = subprocess.run(args, capture_output=True, text=True, env=env)
        assert result.returncode == 0, result.stderr
        manifest = json.loads((root / "out-kn" / "manifest.json").read_bytes())
        assert manifest["columnTiles"] == 6 and len(manifest["programs"]) == 6
        source = struct.unpack("<%dH" % (384 * 1024), (root / "weights.bin").read_bytes()[128:])
        for i, program in enumerate(manifest["programs"]):
            tile = program["columnTile"]
            assert program["outputColumns"] == [tile * 64, (tile + 1) * 64]
            assert program["taskDescriptors"] == 2
            pack = (root / "out-kn" / program["file"]).read_bytes()
            slab = until_weights(pack, 1024, 64)
            want = [source[(tile * 64 + n) * 1024 + k]
                    for k in range(1024) for n in range(64)]
            assert slab == want, (i, "k1024_n64 slab mismatch")
            # task stream: K=1024 long task0 (184B, padded to the 16-byte
            # task boundary), 100-word small-N task1 with the three-register
            # ne descriptor and the zeroed kernel-size field.
            _, off3 = sections(pack)[3]
            ws = struct.unpack_from("<152I", pack, off3)
            stream = ws[4:]
            assert stream[0] == 0x002E0000 and stream[9] == 0x00010001
            assert stream[10] == 1024 and stream[13] == 0x93618005
            assert stream[46] == 0 and stream[47] == 0
            task1 = stream[48:]
            assert task1[0] == 0x00640001 and task1[1] == 0
            assert all(w == 0x2000 for w in task1[44:60])
            ne = task1.index(0x80049241)
            assert list(task1[ne + 1:ne + 4]) == [0x10000082, 0x103C00, 0x3C00]
        print("linear [1,1024]x[384,1024]: 6 k1024_n64 packs, slabs + stream fields verified")

        # Forced non-multiple-of-256 widths above 256 keep the packed slab
        # order: the stripe-interleaved permutation only applies when
        # N % 256 == 0 and N > 256 (it is not a bijection elsewhere; at
        # n=384 the unguarded form collided c=1 with c=16 on slot 1).
        for forced in (384, 640):
            write_weights(root, forced, 1024)
            (root / "model.mil").write_text(
                mil_linear("[1, 1024]", "[%d, 1024]" % forced, "[1, %d]" % forced))
            env = dict(os.environ, MIL_HWXC_H18G_EXPERIMENTAL_MATVEC="1",
                       MIL_HWXC_H18G_MATVEC_N=str(forced))
            args = [str(compiler), "--target", "H18G", "--mil", str(root / "model.mil"),
                    "--model-root", str(root), "--output", str(root / ("out-fn%d" % forced)),
                    "--input", str(root / "xk.fp16")]
            result = subprocess.run(args, capture_output=True, text=True, env=env)
            assert result.returncode == 0, result.stderr
            manifest = json.loads(
                (root / ("out-fn%d" % forced) / "manifest.json").read_bytes())
            assert len(manifest["programs"]) == 1
            pack = (root / ("out-fn%d" % forced) /
                    manifest["programs"][0]["file"]).read_bytes()
            slab = until_weights(pack, 1024, forced)
            source = struct.unpack("<%dH" % (forced * 1024),
                                   (root / "weights.bin").read_bytes()[128:])
            want = [source[n * 1024 + k]
                    for k in range(1024) for n in range(forced)]
            assert slab == want, (forced, "non-256-multiple slab not packed")
        print("forced MATVEC_N 384/640: non-256-multiple slabs stay packed")

        # Refusals.
        (root / "model.mil").write_text(
            mil_matmul("[1, 512]", "[512, 256]", "[1, 256]"))
        result = compile_h18g(compiler, root, "out-r1", root / "x1.fp16")
        assert result.returncode != 0 and "h18g.unsupported-program" in result.stderr
        # A biased linear now lowers (matvec + add-bias per tile); a non-tensor
        # or mismatched bias still refuses.
        (root / "model.mil").write_text(
            mil_linear("[1, 256]", "[256, 256]", "[1, 256]", bias=True))
        result = compile_h18g(compiler, root, "out-r2", root / "x1.fp16")
        assert result.returncode != 0 and \
            ("ane.model.missing-blob" in result.stderr or
             "h18g" in result.stderr)
        write_weights(root, W, 384)
        (root / "model.mil").write_text(
            mil_matmul("[1, 256]", "[256, 384]", "[1, 384]"))
        result = compile_h18g(compiler, root, "out-r3", root / "x1.fp16")
        assert result.returncode != 0 and "h18g.unsupported-program" in result.stderr
        print("refusals: reduction!=256, missing bias blob, non-256-tiled columns")


if __name__ == "__main__":
    main()

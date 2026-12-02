"""H18G elu (LUT) lowering: one fp16 elu emits the LUT-template ANEP pack
recovered from the h18 elu oracle - the ne-block LUT descriptor write
(op8002 family, reg 0x4900), the kern endpoint 0x44, and the embedded
second task copy patched in lockstep. The emitted pack is byte-compared
against the staged wax-elu-v12 rung when its fixture is present.

The pack AbortTQs on the T8152 device, so the compiler refuses elu on
H18G unless MIL_HWXC_H18G_EXPERIMENTAL_ELU=1 is set; the encoding checks
below set it."""
import hashlib
import json
import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

LUT_PACK_BYTES = 70240
LUT_STREAM_WRITE = 0x80021240
LUT_KERN = 0x24009544
LUT_KERN_HDR = 0x00009544
STAGED_V12 = Path("/lib/firmware/wax-elu-v12.bin")
EXPERIMENTAL = "MIL_HWXC_H18G_EXPERIMENTAL_ELU"


def mil_elu(shape, alpha="fp32(1.0)"):
    return f"""program(1.3)
[buildInfo = dict<string, string>({{}})]
{{
  func main<ios18>(tensor<fp16, {shape}> x) {{
    tensor<fp16, {shape}> y = elu(x = x, alpha = {alpha})[name = string("y")];
  }} -> (y);
}}
"""


def compile_h18g(compiler, root, input_path=None, experimental=True):
    args = [compiler, "--target", "H18G", "--mil", str(root / "model.mil"),
            "--model-root", str(root), "--output", str(root / "out")]
    if input_path is not None:
        args += ["--input", str(input_path)]
    env = {k: v for k, v in os.environ.items() if k != EXPERIMENTAL}
    if experimental:
        env[EXPERIMENTAL] = "1"
    return subprocess.run(args, capture_output=True, text=True, check=False, env=env)


def records(pack):
    """(section id -> (off, size)) plus the io record list.
    Header records are (id, size, offset) triples."""
    _, _, nsec, nio = struct.unpack_from("<IIII", pack, 0)
    secs = {}
    recs = []
    for i in range(nsec + nio):
        sid, size, off = struct.unpack_from("<I4xQQ", pack, 0x20 + i * 0x20)
        recs.append((sid, size, off))
        if i < nsec:
            secs[sid] = (off, size)
    return secs, recs[nsec:]


def u32(data, word_index):
    return struct.unpack_from("<I", data, word_index * 4)[0]


def main():
    compiler = Path(sys.argv[1]).resolve()
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)

        xv = [((17 * i + 7) % 101 - 50) / 64 for i in range(256)]
        (root / "x.fp16").write_bytes(struct.pack("<256e", *xv))
        (root / "model.mil").write_text(mil_elu("[1, 256, 1, 1]"))
        result = compile_h18g(compiler, root, root / "x.fp16", experimental=False)
        assert result.returncode == 65, (result.returncode, result.stderr)
        assert "h18g.unsupported-program" in result.stderr, result.stderr
        assert EXPERIMENTAL in result.stderr, result.stderr
        assert not (root / "out" / "manifest.json").exists()
        print("elu on H18G refused without the experimental switch")

        result = compile_h18g(compiler, root, root / "x.fp16")
        assert result.returncode == 0, result.stderr

        manifest = json.loads((root / "out" / "manifest.json").read_bytes())
        assert len(manifest["programs"]) == 1
        program = manifest["programs"][0]
        assert program["kind"] == "elu"
        assert program["elements"] == 256
        assert program["bytes"] == LUT_PACK_BYTES
        rp = program["runProg"]
        assert rp["text"] == 0x30010000 and rp["kern"] == 0x30018000

        pack = (root / "out" / program["file"]).read_bytes()
        assert pack[:4] == b"ANEP"
        sec, io = records(pack)
        assert sorted(sec) == [1, 2, 3, 4, 5, 7], sorted(sec)
        surface_off = io[0][2]  # buf5 input surface pack offset
        assert io[0][1] == 0x8000

        # sec3 taskstream: retarget records at word indices 15, 47, 61.
        s3_off = sec[3][0]
        checks = [(15, LUT_KERN_HDR), (47, LUT_STREAM_WRITE), (61, LUT_KERN)]
        for idx, want in checks:
            got = u32(pack, s3_off // 4 + idx)
            assert got == want, f"sec3 word {idx}: 0x{got:08x} != 0x{want:08x}"

        # The embedded second task copy in buf5's surface (at +0x43e0)
        # carries the same three retargeted words at surface word indices
        # 0x1103 / 0x1123 / 0x1131.
        for idx, want in zip((0x1103, 0x1123, 0x1131),
                             (LUT_KERN_HDR, LUT_STREAM_WRITE, LUT_KERN)):
            got = u32(pack, surface_off // 4 + idx)
            assert got == want, \
                f"surface word {idx:#x}: 0x{got:08x} != 0x{want:08x}"

        # Input rows: one fp16 per 64-byte row over the surface's head.
        for i in range(256):
            got = struct.unpack_from("<e", pack, surface_off + i * 64)[0]
            assert got == xv[i], f"input row {i}: {got} != {xv[i]}"

        if STAGED_V12.exists():
            v12 = STAGED_V12.read_bytes()
            emitted = hashlib.md5(pack).hexdigest()
            want = hashlib.md5(v12).hexdigest()
            assert emitted == want, \
                f"emitted {emitted} != staged v12 {want}"
            print("byte-identical to staged wax-elu-v12.bin")

        print("elu [1,256,1,1]: LUT template pack verified")

        # refusals: alpha != 1.0, missing/mismatched --input, oversize.
        (root / "model.mil").write_text(
            mil_elu("[1, 256, 1, 1]", "fp32(0.5)"))
        result = compile_h18g(compiler, root, root / "x.fp16")
        assert result.returncode != 0, "alpha=0.5 should refuse"
        (root / "model.mil").write_text(mil_elu("[1, 256, 1, 1]"))
        (root / "short.fp16").write_bytes(struct.pack("<128e", *xv[:128]))
        result = compile_h18g(compiler, root, root / "short.fp16")
        assert result.returncode != 0, "short --input should refuse"
        (root / "model.mil").write_text(mil_elu("[1, 4096, 1, 1]"))
        (root / "big.fp16").write_bytes(struct.pack("<4096e", *([0] * 4096)))
        result = compile_h18g(compiler, root, root / "big.fp16")
        assert result.returncode != 0, "4096-element elu should refuse"
        print("refusals: alpha, short input, oversize")


if __name__ == "__main__":
    main()

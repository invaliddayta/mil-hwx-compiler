#!/usr/bin/env python3
"""Probe battery for BLOBFILE payload-offset semantics.

Case 1 (abs128): subheader at 64, absolute payload offset 128 - the layout
every current packager must emit. The compiler must accept it.

Case 2 (rel24): subheader at 64, header-relative payload offset 24 (legacy
packagers wrote 24 = right after the subheader). An absolute read of 24
returns a window shifted by the whole 64-byte chunk header, silently
miscompiling the constant. The compiler must reject it loudly with
ane.model.legacy-relative-blob-offset.

Case 3 (abs0): subheader at 64, absolute payload offset 0 - a file-start
read where the constant's leading elements are the blob header, as Apple's
artifacts and the parity fixtures carry it. The compiler must accept it.

Run:  tools/probe_blob_offset.py build/mil-hwxc
"""
import os
import struct
import subprocess
import sys

MIL = '''program(1.3)
[buildInfo = dict<string, string>({})]
{
  func main<ios18>(tensor<fp16, [1, 512]> x) {
    bool f = const()[name = string("f"), val = bool(false)];
    bool ty = const()[name = string("ty"), val = bool(true)];
    tensor<fp16, [512, 512]> w = const()[name = string("w"), val = tensor<fp16, [512, 512]>(BLOBFILE(path = string("@model_path/weights.bin"), offset = uint64(64)))];
    tensor<fp16, [1, 512]> product = matmul(transpose_x = f, transpose_y = ty, x = x, y = w)[name = string("product")];
  } -> (product);
}
'''


def main(hwxc: str) -> int:
    import numpy as np

    rng = np.random.default_rng(1)
    blob = rng.uniform(-1, 1, (512, 512)).astype(np.float16).tobytes()
    base = os.environ.get("PROBE_DIR", "/tmp/probe_blob_offset")
    ok = True

    def case(name, header, expect_programs, expect_error):
        nonlocal ok
        d = os.path.join(base, name)
        os.makedirs(os.path.join(d, "model"), exist_ok=True)
        os.makedirs(os.path.join(d, "out"), exist_ok=True)
        with open(os.path.join(d, "model", "weights.bin"), "wb") as f:
            f.write(header + blob)
        with open(os.path.join(d, "matvec.mil"), "w") as f:
            f.write(MIL)
        r = subprocess.run([hwxc, "--mil", os.path.join(d, "matvec.mil"),
                            "--model-root", os.path.join(d, "model"),
                            "--target", "H13", "--output", os.path.join(d, "out")],
                           capture_output=True, text=True, check=False)
        n = len([f for f in os.listdir(os.path.join(d, "out")) if f.endswith(".anec")])
        log = (r.stdout + r.stderr).strip()
        good = (r.returncode == 0) == (expect_programs > 0) and \
            n == expect_programs and \
            (expect_error in log if expect_error else True)
        ok &= good
        last = log.splitlines()[-1][:100] if log else "(clean)"
        print(f"{name:<8} programs={n} expect={expect_programs} "
              f"{'OK' if good else 'FAIL'} | {last}")

    h_abs = bytearray(128)
    struct.pack_into("<IIQQ", h_abs, 64, 0xDEADBEEF, 1, len(blob), 128)
    case("abs128", bytes(h_abs), 1, None)

    h_rel = bytearray(88)
    struct.pack_into("<IIQQ", h_rel, 64, 0xDEADBEEF, 1, len(blob), 24)
    case("rel24", bytes(h_rel), 0, "ane.model.legacy-relative-blob-offset")

    # payloadOffset=0 is an absolute file-start read: the constant's leading
    # elements are the blob header, the way Apple's loader resolves it.
    h_zero = bytearray(128)
    struct.pack_into("<IIQQ", h_zero, 64, 0xDEADBEEF, 1, len(blob), 0)
    case("abs0", bytes(h_zero), 1, None)

    print("PROBE-DONE" if ok else "PROBE-FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(__doc__)
        raise SystemExit(2)
    sys.exit(main(sys.argv[1]))

#!/usr/bin/env python3
"""Pin the H13 K-split input window: each split matvec program must cover its exact
512-channel slice of the reduction.

A [1, 2048] x [512, 2048] transpose_y matmul lowers to four source-qualified matvec
programs plus a partial-sum add tree. Program i must pair input channel j of its
surface with weight column 512*i + j, and its manifest input slice must read
elementOffset 512*i over 512 elements.

Regression: a 64-byte read shift in the weight constant once rotated every packed
lane by -32 columns, so program i silently covered [512*i-32, 512*i+480); the first
32 lanes of program 0 held header bytes and the last 32 reduction columns were never
multiplied. Decode the packed weights back to source columns and pin the window.
"""
import json
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

from timeouts import scaled_timeout

COMPILER = str(Path(sys.argv[1] if len(sys.argv) > 1 else "build/mil-hwxc").resolve())

K = 2048
N = 512
ROWS_PER_BLOCK = 32
BLOCK_BYTES = 0x8000
HEADER_BYTES = 0x1000
CONSTANT_OFFSET = 0x280

MIL = """program(1.3)
[buildInfo = dict<string, string>({})]
{
  func main<ios18>(tensor<fp16, [1, 2048]> x) {
    bool f = const()[name = string("f"), val = bool(false)];
    bool ty = const()[name = string("ty"), val = bool(true)];
    tensor<fp16, [512, 2048]> w = const()[name = string("w"), val = tensor<fp16, [512, 2048]>(BLOBFILE(path = string("@model_path/weights.bin"), offset = uint64(64)))];
    tensor<fp16, [1, 512]> product = matmul(transpose_x = f, transpose_y = ty, x = x, y = w)[name = string("product")];
  } -> (product);
}
"""


def lane(program, block, j):
    """32 fp16 values for input-channel lane j inside one 0x8000 block."""
    start = HEADER_BYTES + CONSTANT_OFFSET + block * BLOCK_BYTES + j * 64
    return struct.unpack_from("<32e", program, start)


def main():
    weights = []  # w[n][k], n in [0, N), k in [0, K), fp16
    for n in range(N):
        for k in range(K):
            weights.append(struct.pack("<e", ((n * 4093 + k * 1021) % 8177 - 4088) / 512.0))
    blob = b"".join(weights)
    header = bytearray(128)
    struct.pack_into("<IIQQ", header, 64, 0xDEADBEEF, 1, len(blob), 128)

    failures = []
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        model = tmp / "model"
        model.mkdir()
        (model / "weights.bin").write_bytes(bytes(header) + blob)
        mil = tmp / "matmul.mil"
        mil.write_text(MIL)
        out = tmp / "package"
        subprocess.run(
            [COMPILER, "--mil", str(mil), "--model-root", str(model),
             "--target", "H13", "--output", str(out)],
            check=True, capture_output=True, text=True,
            timeout=scaled_timeout(120))
        programs = [p.read_bytes() for p in sorted(out.glob("program-*.anec"))]
        manifest = json.loads((out / "manifest.json").read_text())

    # four K-split matvecs at reductions 0, 512, 1024, 1536, then the add tree
    if len(programs) != 7:
        failures.append(f"expected 7 programs (4 matvecs + add tree), got {len(programs)}")
    if failures:
        print("FAIL H13 K-split window: " + "; ".join(failures))
        return 1

    def w(n, k):
        return struct.unpack_from("<e", blob, (n * K + k) * 2)[0]

    for i in range(4):
        data = programs[i]
        entry = manifest["programs"][i]
        slices = [inp.get("slice") for inp in entry.get("inputs", []) if inp.get("slice")]
        expect = {"elementOffset": 512 * i, "elementCount": 512,
                  "physicalElements": 512, "tensor": "x"}
        if expect not in slices:
            failures.append(f"program-{i}: input slice {slices} missing {expect}")
            continue
        bad = 0
        for block in range(16):
            for j in range(512):
                got = lane(data, block, j)
                k = 512 * i + j
                want = tuple(w(block * ROWS_PER_BLOCK + r, k) for r in range(ROWS_PER_BLOCK))
                if got != want:
                    bad += 1
                    if bad == 1:
                        hit = next(
                            (c for c in range(K)
                             if got == tuple(w(block * ROWS_PER_BLOCK + r, c)
                                             for r in range(ROWS_PER_BLOCK))),
                            None)
                        failures.append(
                            f"program-{i} block-{block} lane-{j}: holds weight column "
                            f"{hit}, expected {k}")
        if bad:
            failures.append(f"program-{i}: {bad} lane(s) outside the [512*{i}, 512*{i}+512) window")

    for i in range(4, len(manifest["programs"])):
        names = {inp.get("name") or (inp.get("slice") or {}).get("tensor")
                 for inp in manifest["programs"][i].get("inputs", [])}
        if not any(name and name.startswith("$h13.product.partial") for name in names):
            failures.append(f"program-{i}: expected partial-sum inputs, got {sorted(names)}")

    if failures:
        print("FAIL H13 K-split window:")
        for f in failures:
            print("  " + f)
        return 1
    print("PASS H13 K-split window: 4 matvecs cover [512i, 512i+512) exactly, add tree wired")
    return 0


if __name__ == "__main__":
    sys.exit(main())

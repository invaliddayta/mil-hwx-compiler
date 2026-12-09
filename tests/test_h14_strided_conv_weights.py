#!/usr/bin/env python3
"""H14 stride-2 convolutions rewrite KDMA plane offsets and sizes to match weight sparsity.

Stride-2 1x1 convolutions use zero-skipping plane compression, so the packed
constant section grows or shrinks with the weight values (both +0.0 and -0.0
are skipped). encodeConvParity must therefore accept non-oracle weights and
update KDMA registers 0x195c..0x1994 (plane 1..15 offsets) and 0x1998..0x19d4
(plane 0..15 sizes) instead of rejecting any constant section whose size
differs from the oracle's captured sparsity.

Usage: tests/test_h14_strided_conv_weights.py [path-to-mil-hwxc]
"""
import json
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

from timeouts import scaled_timeout

ROOT = Path(__file__).resolve().parents[1]
COMPILER = Path(sys.argv[1] if len(sys.argv) > 1 else ROOT / "build/mil-hwxc").resolve()

HEADER_BYTES = 4096
TILE_BYTES = 16384


def write_blob(path: Path, halfwords: list[int]) -> None:
    payload = struct.pack(f"<{len(halfwords)}H", *halfwords)
    header = bytearray(128)
    struct.pack_into("<I", header, 0, 1)
    struct.pack_into("<I", header, 4, 2)
    struct.pack_into("<I", header, 64, 0xDEADBEEF)
    struct.pack_into("<I", header, 68, 1)
    struct.pack_into("<I", header, 72, len(payload))
    struct.pack_into("<Q", header, 80, 128)
    path.write_bytes(bytes(header) + payload)


def expected_plane_sizes(cin: int, cout: int, bias: bool, weights: list[int]) -> list[int]:
    lanes = cout // 16
    padding = lanes // 2 - 2 if lanes >= 4 else 0
    sizes = []
    for group in range(16):
        first = group * lanes
        body_bytes = 1  # hoisted lead zero byte
        for row in range(cin):
            for base in range(0, lanes, 8):
                end = min(base + 8, lanes)
                nonzero = 0
                for lane in range(base, end):
                    half = weights[(first + lane) * cin + row]
                    if half & 0x7FFF:
                        nonzero += 1
                body_bytes += 2 + nonzero * 2
            body_bytes += padding
        plane_bytes = (lanes * 2 if bias else 0) + 2 + body_bytes
        sizes.append((plane_bytes + 63) // 64 * 64)
    return sizes


def parse_first_task_registers(stream: bytes) -> dict[int, int]:
    words = struct.unpack_from(f"<{len(stream) // 4}I", stream, 0)
    pos = 0
    while pos < len(words) and ((words[pos] >> 16) & 0x7FF) == 0:
        pos += 4
    task_words = (words[pos] >> 16) & 0x7FF
    assert task_words >= 8, f"unexpected task word count {task_words}"
    task = words[pos : pos + task_words]
    idx = 8 + (1 if (task[7] & 3) == 3 else 0)
    regs: dict[int, int] = {}
    while idx < len(task):
        header = task[idx]
        base = (header & 0x7FFF) * 4
        if header & 0x80000000:
            mask = (header >> 15) & 0xFFFF
            regs[base] = task[idx + 1]
            cursor = 2
            for bit in range(16):
                if mask & (1 << bit):
                    regs[base + (bit + 1) * 4] = task[idx + cursor]
                    cursor += 1
            idx += cursor
        else:
            count = ((header >> 15) & 0x3F) + 1
            for offset in range(count):
                regs[base + offset * 4] = task[idx + 1 + offset]
            idx += 1 + count
    return regs


def make_weights(cin: int, cout: int, mode: str) -> list[int]:
    total = cout * cin
    if mode == "dense":
        # All non-zero fp16 values (0x3800 = 0.5, 0x3C00 = 1.0, 0xB800 = -0.5)
        palette = (0x3800, 0x3C00, 0xB800, 0x3400)
        return [palette[i % len(palette)] for i in range(total)]
    if mode == "all_zero":
        return [0x0000 if i % 2 == 0 else 0x8000 for i in range(total)]
    if mode == "asymmetric":
        lanes = cout // 16
        out = [0x0000] * total
        for group in range(16):
            for lane in range(lanes):
                channel = group * lanes + lane
                for row in range(cin):
                    # Distinct density per plane, with -0.0 mixed into skipped slots.
                    if (row + lane) % 16 <= group:
                        out[channel * cin + row] = 0x3400
                    elif group % 2 == 0:
                        out[channel * cin + row] = 0x8000
        return out
    raise ValueError(f"unknown weight mode: {mode}")


def compile_and_check(cin: int, cout: int, spatial: int, bias: bool, mode: str) -> None:
    oh = (spatial + 1) // 2
    ow = (spatial + 1) // 2
    weights = make_weights(cin, cout, mode)
    want_planes = expected_plane_sizes(cin, cout, bias, weights)
    want_const_bytes = sum(want_planes)
    want_offsets = []
    running = 0
    for plane, size in enumerate(want_planes):
        if plane > 0:
            want_offsets.append(running)
        running += size

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        write_blob(root / "weights.bin", weights)
        bias_decl = ""
        bias_arg = ""
        if bias:
            write_blob(root / "bias.bin", [0x3800] * cout)
            bias_decl = (
                f'    tensor<fp16, [{cout}]> b = const()[name = string("b"), '
                f'val = tensor<fp16, [{cout}]>(BLOBFILE(path = string("@model_path/bias.bin"), '
                f'offset = uint64(64)))];\n'
            )
            bias_arg = "bias = b, "
        mil = (
            "program(1.3)\n"
            "[buildInfo = dict<string, string>({})]\n"
            "{\n"
            f"  func main<ios18>(tensor<fp16, [1, {cin}, {spatial}, {spatial}]> x) {{\n"
            '    string pt = const()[name = string("pt"), val = string("same")];\n'
            '    tensor<int32, [2]> st = const()[name = string("st"), val = tensor<int32, [2]>([2, 2])];\n'
            '    tensor<int32, [4]> pd = const()[name = string("pd"), val = tensor<int32, [4]>([0, 0, 0, 0])];\n'
            '    tensor<int32, [2]> dl = const()[name = string("dl"), val = tensor<int32, [2]>([1, 1])];\n'
            '    int32 gp = const()[name = string("gp"), val = int32(1)];\n'
            f'    tensor<fp16, [{cout}, {cin}, 1, 1]> w = const()[name = string("w"), '
            f'val = tensor<fp16, [{cout}, {cin}, 1, 1]>(BLOBFILE(path = string("@model_path/weights.bin"), '
            f'offset = uint64(64)))];\n'
            f"{bias_decl}"
            f'    tensor<fp16, [1, {cout}, {oh}, {ow}]> y = conv({bias_arg}'
            'dilations = dl, groups = gp, pad = pd, pad_type = pt, strides = st, weight = w, x = x)'
            '[name = string("y")];\n'
            "  } -> (y);\n"
            "}\n"
        )
        mil_path = root / "conv.mil"
        mil_path.write_text(mil)

        for fmt in ("anec", "hwx"):
            out = root / f"out_{fmt}"
            subprocess.run(
                [
                    str(COMPILER),
                    "--mil", str(mil_path),
                    "--model-root", str(root),
                    "--target", "H14",
                    "--format", fmt,
                    "--output", str(out),
                ],
                check=True,
                capture_output=True,
                text=True,
                timeout=scaled_timeout(120),
            )
            manifest = json.loads((out / "manifest.json").read_text())
            assert manifest["programs"][0]["constantBytes"] == want_const_bytes, (
                f"{fmt} {cin}x{cout} bias={bias} {mode}: manifest constantBytes "
                f"{manifest['programs'][0]['constantBytes']} != {want_const_bytes}"
            )

        anec_files = sorted((root / "out_anec").glob("program-*.anec"))
        assert len(anec_files) == 1
        blob = anec_files[0].read_bytes()
        content_size, _, task_count, stream_size, const_size = struct.unpack_from("<QIIQQ", blob, 0)
        tiles0 = struct.unpack_from("<I", blob, 40)[0]
        assert task_count == 1
        assert const_size == want_const_bytes
        assert len(blob) == HEADER_BYTES + content_size
        assert tiles0 == (content_size + TILE_BYTES - 1) // TILE_BYTES

        regs = parse_first_task_registers(blob[HEADER_BYTES : HEADER_BYTES + stream_size])
        got_offsets = [regs[0x195C + p * 4] for p in range(15)]
        got_sizes = [regs[0x1998 + p * 4] for p in range(16)]
        assert got_sizes == want_planes, (
            f"{cin}x{cout} bias={bias} {mode}: KDMA sizes {got_sizes} != {want_planes}"
        )
        assert got_offsets == want_offsets, (
            f"{cin}x{cout} bias={bias} {mode}: KDMA offsets {got_offsets} != {want_offsets}"
        )


def main() -> int:
    cases = [
        (64, 64, 16, False, "dense"),
        (64, 64, 16, False, "asymmetric"),
        (64, 64, 16, False, "all_zero"),
        (64, 64, 16, True, "dense"),
        (64, 64, 16, True, "asymmetric"),
        (64, 64, 16, True, "all_zero"),
        (64, 128, 16, True, "asymmetric"),
        (128, 64, 16, False, "dense"),
    ]
    for case in cases:
        compile_and_check(*case)
    print(f"H14 strided conv dynamic KDMA planes: PASS ({len(cases)} cases, anec+hwx)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

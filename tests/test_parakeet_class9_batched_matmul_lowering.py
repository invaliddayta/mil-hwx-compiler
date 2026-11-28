#!/usr/bin/env python3
"""Parakeet lowering class 9: batched matmul beyond the attention geometries.

The decoded batched envelope covered (375,128,749), (375,375,128),
(375,128,375) and the (375,1024,128) head projection. Class 9 adds the
encoder's real shapes: non-square columns, const-weight packing, and the
attention K/V geometries, captured as research/oracles/h13/mmr4_*.json
(minted by class9_matmul() in research/mint_oracles.py, constant-weight
cases with the per-index payload so packing verifies word-for-word).

Every case asserts the manifest encoder and task count, then a byte-exact
task stream against the oracle reconstruction (name_second for the
runtime-operand family, per the strict-bind gate), then a byte-exact
constant section against the retained Apple bytes for packed cases —
including the 209-task transpose_y prefix forms the older batched CLI
loop skips.
"""
import json
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

from timeouts import scaled_timeout

compiler = str(Path(sys.argv[1] if len(sys.argv) > 1 else "build/mil-hwxc").resolve())
captures = sorted(
    path for path in
    Path(__file__).resolve().parents[1].glob("research/oracles/h13/mmr*_*.json")
    if path.stem.startswith(("mmr3_", "mmr4_")))


def reconstruct_task(td, name_second=False):
    words = [int(w, 16) for w in td["header_words"]]
    flat = {}
    for block in td["blocks"].values():
        for address, value in block["words"].items():
            flat[int(address, 16)] = int(value, 16)
    if name_second and flat.get(0x13800, 0x00008880) != 0x00008880:
        # Strict-bind: runtime-y descriptors stamp source-2 naming channel 6.
        words[8] = (words[8] & ~(0x1F << 6)) | (6 << 6)
        flat[0x13804] = 0x00033880
    for record in td["records"]:
        words.append(int(record["header"], 16))
        base = int(record["address"], 16)
        for index in range(record["count"]):
            words.append(flat[base + index * 4])
    return words


def capture_stream(record, name_second=False):
    words_list = [reconstruct_task(t, name_second)
                  for t in record["task_descriptors"]]
    stream = bytearray()
    offset = 0
    for index, words in enumerate(words_list):
        blob = struct.pack(f"<{len(words)}I", *words)
        if len(stream) < offset + len(blob):
            stream.extend(b"\0" * (offset + len(blob) - len(stream)))
        linked = list(words)
        linked[0] = (linked[0] & ~0x00FF0000) | 0x00400000
        stream[offset:offset + len(blob)] = struct.pack(
            f"<{len(linked)}I", *linked)
        offset = words[7] if index + 1 < len(words_list) else 0
    return bytes(stream)


def anec_task_stream(path):
    data = path.read_bytes()
    size = struct.unpack_from("<Q", data, 16)[0]
    return data[0x1000:0x1000 + size]


with tempfile.TemporaryDirectory(prefix="mil-hwx-class9-") as temporary:
    root = Path(temporary)
    verified = 0
    for capture in captures:
        record = json.loads(capture.read_text())
        assert not record.get("error"), capture.stem
        params = record["parameters"]
        packed = params["const_weight"]
        if packed:
            payload = capture.with_suffix(".weights.bin").read_bytes()
            blob_header = struct.pack("<IxxxxQQ", 0xDEADBEEF, len(payload),
                                      64 + 24)
            (root / "weights.bin").write_bytes(
                b"\0" * 64 + blob_header + payload)
        mil = root / f"{capture.stem}.mil"
        mil.write_text(record["mil"])
        package = root / f"out-{capture.stem}"
        run = subprocess.run(
            [compiler, "--mil", str(mil), "--model-root", str(root),
             "--output", str(package), "--target", "H13"],
            capture_output=True, text=True, timeout=scaled_timeout(300),
            check=False)
        assert run.returncode == 0, capture.stem + ": " + run.stderr
        manifest = json.loads((package / "manifest.json").read_text())
        assert len(manifest["programs"]) == 1
        program = manifest["programs"][0]
        assert program["encoder"] == (
            "apple-parity-batched-matvec" if packed
            else "apple-parity-batched-matmul"), capture.stem
        assert program["taskDescriptors"] == \
            record["program_descriptor"]["task_count"], capture.stem
        assert anec_task_stream(package / "program-0.anec") == \
            capture_stream(record, name_second=not packed), capture.stem
        const_bin = capture.with_suffix(".const.bin")
        if const_bin.exists():
            anec = (package / "program-0.anec").read_bytes()
            task_size = struct.unpack_from("<Q", anec, 16)[0]
            consts_off = (task_size + 127) // 128 * 128
            consts_size = struct.unpack_from("<Q", anec, 24)[0]
            emitted = anec[0x1000 + consts_off:
                           0x1000 + consts_off + consts_size]
            assert emitted == const_bin.read_bytes(), capture.stem
        verified += 1
    assert verified == len(captures) >= 8, verified

print("parakeet class9 batched matmul lowering: PASS")

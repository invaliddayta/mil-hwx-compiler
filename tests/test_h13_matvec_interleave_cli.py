#!/usr/bin/env python3
import json
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'tools'), str(ROOT / 'research')]
from research import inspect_anec
from timeouts import scaled_timeout

compiler = str(Path(sys.argv[1] if len(sys.argv) > 1 else "build/mil-hwxc").resolve())


def blobfile(payload):
    out = bytearray(128 + len(payload))
    struct.pack_into('<IIQQ', out, 64, 0xDEADBEEF, 1, len(payload), 128)
    out[128:] = payload
    return bytes(out)


def matvec_mil(m, k, n):
    return f'''program(1.3)
[buildInfo = dict<string, string>({{}})]
{{
  func main<ios18>(tensor<fp16, [{m}, {k}]> x) {{
    bool f = const()[name = string("f"), val = bool(false)];
    bool t = const()[name = string("t"), val = bool(true)];
    tensor<fp16, [{n}, {k}]> W = const()[name = string("W"), val = tensor<fp16, [{n}, {k}]>(BLOBFILE(path = string("@model_path/weights.bin"), offset = uint64(64)))];
    tensor<fp16, [{m}, {n}]> y = matmul(x = x, y = W, transpose_x = f, transpose_y = t)[name = string("y")];
  }} -> (y);
}}
'''


def interleave_order(k, n):
    """The measured 16-column block order of an m>512 envelope result
    (research/h13-td-fields.md): entry o is the logical block index the
    device stores at physical block slot o, identical across rows for a
    given (reduction, columns)."""
    if k == 512 and n == 2048:
        table = [0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15]
        return [64 * (o & 1) + ((o >> 1) & 3) + 4 * table[o >> 3]
                for o in range(n // 16)]
    if k == 2048 and n in (1024, 2048):
        lanes = n // 256
        return [(o % lanes) * 16 + o // lanes for o in range(n // 16)]
    raise ValueError(f'unmeasured order at k={k} n={n}')


def permuted_surface(binding, dense):
    """Writes logical fp16 rows onto the physical surface the way the
    m>512 device tasks do: each row's logical 16-column block j lands at
    physical block slot o where columnBlockOrder[o] == j."""
    nchw = binding['nchw']
    height, width, row = nchw[2], nchw[3], nchw[5]
    order = binding['columnBlockOrder']
    physical = bytearray(binding['allocationBytes'])
    for r in range(height):
        base = r * row
        for o, j in enumerate(order):
            for i in range(16):
                physical[base + (o * 16 + i) * 2:
                         base + (o * 16 + i) * 2 + 2] = \
                    dense[(r * width + j * 16 + i) * 2:
                          (r * width + j * 16 + i) * 2 + 2]
    return bytes(physical)


with tempfile.TemporaryDirectory(prefix="mil-hwx-h13-interleave-") as directory:
    root = Path(directory)
    cases = [(m, k, n)
             for k, n in ((2048, 2048), (2048, 1024), (512, 2048))
             for m in (640, 768, 1024, 2048)] + [(512, 2048, 2048)]
    for m, k, n in cases:
        mil = root / f'm{m}.mil'
        mil.write_text(matvec_mil(m, k, n))
        (root / 'weights.bin').write_bytes(
            blobfile(b'\x00' * (n * k * 2)))
        out = root / f'm{m}-k{k}-n{n}'
        run = subprocess.run(
            [compiler, '--mil', str(mil), '--model-root', str(root),
             '--target', 'H13', '--output', str(out)],
            capture_output=True, text=True, check=False,
            timeout=scaled_timeout(60))
        assert run.returncode == 0, run.stdout + run.stderr
        manifest = json.loads((out / 'manifest.json').read_text())
        assert len(manifest['programs']) == 1, \
            f'm={m} k={k} n={n}: {[p.get("operation") for p in manifest["programs"]]}'
        program = manifest['programs'][0]
        # Dispatch pin: each minted row must lower to exactly one
        # apple-parity-matvec envelope program with its task count
        # (1 + K*N/2^19), never the slicer fanout the geometry used to take.
        expected_tasks = 1 + k * n // (1 << 19)
        assert program['encoder'] == 'apple-parity-matvec', \
            f'm={m} k={k} n={n}: {program["encoder"]}'
        assert program['taskDescriptors'] == expected_tasks, \
            f'm={m} k={k} n={n}: {program["taskDescriptors"]} tasks'
        binding = program['outputs'][0]
        order = binding.get('columnBlockOrder')
        if m <= 512:
            assert order is None, \
                f'm={m} k={k} n={n}: m<=512 result must stay row-major'
            continue
        assert order == interleave_order(k, n), \
            f'm={m} k={k} n={n}: manifest columnBlockOrder differs from ' \
            f'the measured device order'
        # Round trip: a surface written in the device's block order reads
        # back as the logical tensor, and packing produces the same
        # physical bytes the device writes.
        dense = bytes(range(256)) * (m * n * 2 // 256)
        physical = permuted_surface(binding, dense)
        assert bytes(inspect_anec.convert_tensor(binding, physical, False)) \
            == dense, f'm={m} k={k} n={n}: permuted read lost elements'
        assert bytes(inspect_anec.convert_tensor(binding, dense, True)) \
            == physical, f'm={m} k={k} n={n}: pack does not match device order'
        print(f'OK m={m} k={k} n={n} block order round trips')
print("h13 matvec interleave cli: PASS")

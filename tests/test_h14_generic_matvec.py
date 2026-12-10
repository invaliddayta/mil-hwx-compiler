#!/usr/bin/env python3
"""H14 generic (M, K, N) two-task constant-weight matmul/linear encoder.

Verifies that:
1. All held-out Apple H14 two-task matvec oracles not in H14MatvecTemplates.inc
   (env_mm_r2rb / env_mm_r3rb across M in {1, 16, 32, 128} x K, N in {2048,
   4096, 8192} plus small-K/small-N probes k128_n256, k256_n32, k256_n64)
   reproduce every register word, Task 0 cycle count (hdr[1]), and Task 0 L2
   page mask (hdr[6]) — with Task 1 hdr[1] within +/-1 of Apple's bandwidth
   hint and accounting for the three hardware reset defaults omitted by Apple's
   scatter-record encoder (0x0000c = 16, 0x00010 = 16, 0x0001c = 3).
   These 54 held-out Apple oracles independently verify the KDMA plane-stride
   and register encoding conventions.
2. Non-oracle generic geometries across all five L2 row buckets, non-power-of-
   two M/K/N, linear, transpose_y=false, and fused matmul+relu emit valid
   ANEC and HWX programs with consistent register/KDMA indexing and surface
   invariants (including Task 1 0x00038 = 0x10200001 for rows > 64).
3. Geometries outside the H14 generic envelope (and H17/H18 non-oracle shapes)
   fail closed with outside-parity-envelope.

Usage: test_h14_generic_matvec.py [path-to-mil-hwxc]
"""
import json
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
ORACLES_DIR = ROOT / "research/oracles/h14"

HEADER_BYTES = 0x1000
HEADER_CONTENT_SIZE_OFFSET = 0x000
HEADER_FIRST_TASK_OFFSET = 0x008
HEADER_TASK_COUNT_OFFSET = 0x00C
HEADER_TASK_BYTES_OFFSET = 0x010
HEADER_CONST_BYTES_OFFSET = 0x018
HEADER_IO_COUNTS_OFFSET = 0x020
HEADER_TILES_OFFSET = 0x028
HEADER_NCHW_OFFSET = 0x0A8
NCHW_BYTES = 48
CHANNELS = 32
INPUT_CHANNEL, OUTPUT_CHANNEL = 5, 4
TILE_BYTES = 16384

# Hardware reset defaults omitted by Apple's scatter-record encoder when a
# register matches its reset value.
HW_RESET_DEFAULTS = {
    0x0000c: 16,
    0x00010: 16,
    0x0001c: 3,
}


def decode_anec_tasks(blob):
    task_bytes = struct.unpack_from("<Q", blob, HEADER_TASK_BYTES_OFFSET)[0]
    task_count = struct.unpack_from("<I", blob, HEADER_TASK_COUNT_OFFSET)[0]
    stream = blob[HEADER_BYTES : HEADER_BYTES + task_bytes]
    tasks = []
    offset = 0
    while offset < len(stream):
        words = (struct.unpack_from("<I", stream, offset)[0] >> 16) & 0x7FF
        if not words:
            offset = min(offset + 16, len(stream))
            continue
        end = offset + words * 4
        hdr = list(struct.unpack_from("<8I", stream, offset))
        extra = 4 if (hdr[7] & 3) == 3 else 0
        cur = offset + 32 + extra
        regs = {}
        while cur + 4 <= end:
            rec_hdr = struct.unpack_from("<I", stream, cur)[0]
            base = rec_hdr & 0x7FFF
            cur += 4
            if rec_hdr & 0x80000000:
                mask = (rec_hdr >> 15) & 0xFFFF
                regs[base * 4] = struct.unpack_from("<I", stream, cur)[0]
                cur += 4
                for bit in range(16):
                    if (mask >> bit) & 1:
                        regs[(base + 1 + bit) * 4] = struct.unpack_from("<I", stream, cur)[0]
                        cur += 4
            else:
                cnt = ((rec_hdr >> 15) & 0x3F) + 1
                for i in range(cnt):
                    regs[(base + i) * 4] = struct.unpack_from("<I", stream, cur)[0]
                    cur += 4
        tasks.append((hdr, regs))
        offset = min((end + 15) & ~15, len(stream))
    assert len(tasks) == task_count, f"decoded {len(tasks)} tasks != header {task_count}"
    return tasks


def make_weights_blob(k, n):
    nbytes = k * n * 2
    header = bytearray(128)
    struct.pack_into("<IIQQ", header, 64, 0xDEADBEEF, 1, nbytes, 128)
    return bytes(header) + bytes(nbytes)


def matvec_mil(m, k, n, kind="matmul_ty1"):
    if kind == "linear":
        return (
            'program(1.3)\n[buildInfo = dict<string, string>({})]\n{\n'
            f'  func main<ios18>(tensor<fp16, [{m}, {k}]> x) {{\n'
            f'    tensor<fp16, [{n}, {k}]> w = const()[name = string("w"), '
            f'val = tensor<fp16, [{n}, {k}]>(BLOBFILE(path = string("@model_path/weights.bin"), offset = uint64(64)))];\n'
            f'    tensor<fp16, [{m}, {n}]> product = linear(x = x, weight = w)[name = string("product")];\n'
            '  } -> (product);\n}\n'
        )
    if kind == "matmul_ty0":
        return (
            'program(1.3)\n[buildInfo = dict<string, string>({})]\n{\n'
            f'  func main<ios18>(tensor<fp16, [{m}, {k}]> x) {{\n'
            '    bool f = const()[name = string("f"), val = bool(false)];\n'
            f'    tensor<fp16, [{k}, {n}]> w = const()[name = string("w"), '
            f'val = tensor<fp16, [{k}, {n}]>(BLOBFILE(path = string("@model_path/weights.bin"), offset = uint64(64)))];\n'
            f'    tensor<fp16, [{m}, {n}]> product = matmul(transpose_x = f, transpose_y = f, x = x, y = w)[name = string("product")];\n'
            '  } -> (product);\n}\n'
        )
    if kind == "matmul_relu":
        return (
            'program(1.3)\n[buildInfo = dict<string, string>({})]\n{\n'
            f'  func main<ios18>(tensor<fp16, [{m}, {k}]> x) {{\n'
            '    bool f = const()[name = string("f"), val = bool(false)];\n'
            '    bool ty = const()[name = string("ty"), val = bool(true)];\n'
            f'    tensor<fp16, [{n}, {k}]> w = const()[name = string("w"), '
            f'val = tensor<fp16, [{n}, {k}]>(BLOBFILE(path = string("@model_path/weights.bin"), offset = uint64(64)))];\n'
            f'    tensor<fp16, [{m}, {n}]> product = matmul(transpose_x = f, transpose_y = ty, x = x, y = w)[name = string("product")];\n'
            f'    tensor<fp16, [{m}, {n}]> out = relu(x = product)[name = string("out")];\n'
            '  } -> (out);\n}\n'
        )
    return (
        'program(1.3)\n[buildInfo = dict<string, string>({})]\n{\n'
        f'  func main<ios18>(tensor<fp16, [{m}, {k}]> x) {{\n'
        '    bool f = const()[name = string("f"), val = bool(false)];\n'
        '    bool ty = const()[name = string("ty"), val = bool(true)];\n'
        f'    tensor<fp16, [{n}, {k}]> w = const()[name = string("w"), '
        f'val = tensor<fp16, [{n}, {k}]>(BLOBFILE(path = string("@model_path/weights.bin"), offset = uint64(64)))];\n'
        f'    tensor<fp16, [{m}, {n}]> product = matmul(transpose_x = f, transpose_y = ty, x = x, y = w)[name = string("product")];\n'
        '  } -> (product);\n}\n'
    )


def compile_matvec(m, k, n, kind="matmul_ty1", target="H14", fmt="anec", check=True):
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        model = tmp / "model"
        model.mkdir()
        (model / "weights.bin").write_bytes(make_weights_blob(k, n))
        mil = tmp / "matvec.mil"
        mil.write_text(matvec_mil(m, k, n, kind=kind))
        out = tmp / "package"
        cmd = [
            str(COMPILER),
            "--mil", str(mil),
            "--model-root", str(model),
            "--target", target,
            "--output", str(out),
        ]
        if fmt != "anec":
            cmd += ["--format", fmt]
        if kind == "matmul_relu":
            cmd += ["--schedule", "chain"]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=scaled_timeout(120))
        if check:
            assert res.returncode == 0, f"{target} ({m},{k},{n}) {kind} {fmt} failed: {res.stderr}"
            ext = "hwx" if fmt == "hwx" else "anec"
            progs = sorted(out.glob(f"program-*.{ext}"))
            assert len(progs) == 1, f"expected 1 {ext}, got {len(progs)}"
            return progs[0].read_bytes()
        return res


def verify_held_out_oracles():
    oracle_paths = sorted(
        list(ORACLES_DIR.glob("env_mm_r2rb_*_tx0_ty1.json"))
        + list(ORACLES_DIR.glob("env_mm_r3rb_*_tx0_ty1_b1.json"))
        + [
            ORACLES_DIR / "h14mv_mask_m1_k128_n256.json",
            ORACLES_DIR / "h14mv_mask_m1_k256_n32.json",
            ORACLES_DIR / "h14mv_mask_m1_k256_n64.json",
        ]
    )
    checked = 0
    for path in oracle_paths:
        if not path.exists():
            continue
        data = json.loads(path.read_text())
        if data.get("error"):
            continue
        tds = data.get("task_descriptors") or []
        if len(tds) != 2:
            continue
        params = data.get("parameters", {})
        if "rows" in params:
            m, k, n = params["rows"], params["reduction"], params["columns"]
        else:
            parts = path.stem.split("_")
            m = int([p for p in parts if p.startswith("m") and p[1:].isdigit()][0][1:])
            k = int([p for p in parts if p.startswith("k") and p[1:].isdigit()][0][1:])
            n = int([p for p in parts if p.startswith("n") and p[1:].isdigit()][0][1:])
        if m > 128:
            continue
        blob = compile_matvec(m, k, n)
        tasks = decode_anec_tasks(blob)
        assert len(tasks) == 2, f"{path.name}: expected 2 tasks"
        for ti, td in enumerate(tds):
            ohdr = [int(w, 16) for w in td["header_words"]]
            oregs = {
                int(addr, 16): int(val, 16)
                for blk in td["blocks"].values()
                for addr, val in blk["words"].items()
            }
            ghdr, gregs = tasks[ti]
            # Task 0 header[1] (cycles) and header[6] (L2 page mask) are exact;
            # Task 1 header[1] is within +/-1 of Apple's bandwidth hint.
            if ti == 0:
                assert ghdr[1] == ohdr[1], f"{path.name} T0 hdr[1]: {ghdr[1]:#x} != {ohdr[1]:#x}"
                assert ghdr[6] == ohdr[6], f"{path.name} T0 hdr[6]: {ghdr[6]:#x} != {ohdr[6]:#x}"
            else:
                assert abs(ghdr[1] - ohdr[1]) <= 1, f"{path.name} T1 hdr[1]: {ghdr[1]} vs {ohdr[1]}"
            for wi in (2, 3, 4, 5, 7):
                assert ghdr[wi] == ohdr[wi], f"{path.name} T{ti} hdr[{wi}]: {ghdr[wi]:#x} != {ohdr[wi]:#x}"
            for addr in sorted(set(oregs) | set(gregs)):
                if addr in oregs:
                    assert gregs.get(addr) == oregs[addr], (
                        f"{path.name} T{ti} reg {addr:#x}: got {gregs.get(addr)} != oracle {oregs[addr]:#x}"
                    )
                else:
                    assert addr in HW_RESET_DEFAULTS and gregs[addr] == HW_RESET_DEFAULTS[addr], (
                        f"{path.name} T{ti} extra reg {addr:#x}={gregs[addr]:#x} not a reset default"
                    )
        checked += 1
    assert checked >= 30, f"expected >= 30 held-out H14 matvec oracles, checked {checked}"
    print(f"PASS held-out oracle register parity: {checked} Apple H14 oracles match 100%")


def verify_generic_shapes():
    shapes = [
        (1, 128, 256, "matmul_ty1"),
        (1, 256, 32, "matmul_ty1"),
        (1, 256, 64, "matmul_ty1"),
        (1, 256, 128, "matmul_ty1"),
        (3, 192, 256, "matmul_ty1"),
        (7, 384, 512, "matmul_ty1"),
        (12, 768, 768, "matmul_ty1"),
        (16, 1280, 1280, "linear"),
        (24, 1536, 768, "matmul_ty0"),
        (32, 256, 256, "matmul_ty1"),
        (32, 3072, 1024, "matmul_relu"),
        (48, 512, 768, "matmul_ty1"),
        (65, 256, 256, "matmul_ty1"),
        (96, 1024, 512, "matmul_ty1"),
        (128, 4096, 2048, "matmul_ty1"),
        (1, 1536, 768, "matmul_relu"),
    ]
    for m, k, n, kind in shapes:
        blob = compile_matvec(m, k, n, kind=kind)
        src, dst = struct.unpack_from("<II", blob, HEADER_IO_COUNTS_OFFSET)
        assert (src, dst) == (1, 1)
        tiles = struct.unpack_from(f"<{CHANNELS}I", blob, HEADER_TILES_OFFSET)
        n4 = struct.unpack_from("<6Q", blob, HEADER_NCHW_OFFSET + NCHW_BYTES * OUTPUT_CHANNEL)
        n5 = struct.unpack_from("<6Q", blob, HEADER_NCHW_OFFSET + NCHW_BYTES * INPUT_CHANNEL)
        assert n4[:4] == (1, 1, m, n) and n4[5] == n * 2
        assert n5[:4] == (1, 1, m, k) and n5[5] == k * 2
        assert tiles[OUTPUT_CHANNEL] == -(-(m * n * 2) // TILE_BYTES)
        assert tiles[INPUT_CHANNEL] == -(-(m * k * 2) // TILE_BYTES)
        const_bytes = struct.unpack_from("<Q", blob, HEADER_CONST_BYTES_OFFSET)[0]
        task_bytes = struct.unpack_from("<Q", blob, HEADER_TASK_BYTES_OFFSET)[0]
        const_off = HEADER_BYTES + ((task_bytes + 0x3F) & ~0x3F)
        assert const_bytes == k * n * 2 and len(blob) - const_off == k * n * 2
        tasks = decode_anec_tasks(blob)
        assert len(tasks) == 2
        (_, r0), (_, r1) = tasks
        assert r0[0x00000] == (0x10000 | k)
        assert r0[0x0000c] == m and r0[0x00010] == m
        assert r1[0x00000] == (0x10000 | m)
        assert r1[0x0000c] == k and r1[0x00010] == n
        expected_t1_38 = 0x10200001 if (m > 64 or k * n >= 1024 * 1024) else 0x10200005
        assert r1[0x00038] == expected_t1_38, (
            f"({m},{k},{n}) T1 0x00038: got {r1[0x00038]:#x} != {expected_t1_38:#x}"
        )
        plane_bytes = (k * n) // 8
        for p in range(16):
            if p > 0:
                assert r1[0x195C + (p - 1) * 4] == p * plane_bytes
            assert r1[0x1998 + p * 4] == plane_bytes
        if kind == "matmul_relu":
            assert r1[0x00D04] == 0x00111C00, f"expected fused relu 0xd04, got {r1[0x00D04]:#x}"
        else:
            assert r1[0x00D04] == 0x00101C00
    # Verify HWX output on representative generic shapes including fused matmul+relu.
    for m, k, n, kind in ((32, 768, 768, "linear"), (96, 512, 256, "matmul_relu"), (1, 256, 64, "matmul_ty1")):
        hwx = compile_matvec(m, k, n, kind=kind, fmt="hwx")
        parsed = mint_oracles.parse_hwx(hwx, "h14")
        assert len(parsed["task_descriptors"]) == 2
        assert parsed["constant_section"]["size"] == k * n * 2
    print(f"PASS generic matvec shapes + HWX: {len(shapes)} shapes verified")


def verify_refusals():
    bad_h14 = [
        (129, 256, 256),      # M > 128
        (128, 8192, 256),     # l2Bytes = 0x220000 > 0x110000
        (1, 64, 256),         # K < 128
        (4, 248, 256),        # K % 16 != 0
        (4, 256, 16),         # N == 16 needs 0x1524 sentinel
        (4, 256, 48),         # N not in {32, 64, 128} or multiple of 256
        (4, 256, 384),        # N > 256 and N % 256 != 0
        (64, 8192, 256),      # l2Bytes = 0x120000 > 0x110000
        (1, 8208, 256),       # K > 8192
        (1, 256, 8448),       # N > 8192
    ]
    for m, k, n in bad_h14:
        res = compile_matvec(m, k, n, check=False)
        assert res.returncode != 0, f"expected H14 refusal for ({m},{k},{n})"
        assert "h14.outside-parity-envelope" in res.stderr, (
            f"unexpected stderr for ({m},{k},{n}): {res.stderr}"
        )
    # H17 and H18 remain strictly on their decoded tables.
    for target in ("H17", "H18"):
        res = compile_matvec(32, 256, 256, target=target, check=False)
        assert res.returncode != 0, f"expected {target} refusal for (32,256,256)"
        assert f"{target.lower()}.outside-parity-envelope" in res.stderr, res.stderr
    print(f"PASS fail-closed refusals: {len(bad_h14)} H14 + H17/H18 rejected")


def main():
    verify_held_out_oracles()
    verify_generic_shapes()
    verify_refusals()
    return 0


if __name__ == "__main__":
    sys.exit(main())

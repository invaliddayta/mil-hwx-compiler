#!/usr/bin/env python3
"""Verify H14 multi-matvec chain weight packing (0x001c group & split slices) and exp 0xd10 scale."""

import json
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests"))

import test_h14_parity  # noqa: E402

COMPILER = Path(sys.argv[1]).resolve()
LUT_BYTES = 128
LANES = 16


def task_registers(task_bytes):
    words = struct.unpack(f"<{len(task_bytes) // 4}I", task_bytes)
    cursor = 8 + (1 if (words[7] & 3) == 3 else 0)
    regs = {}
    while cursor < len(words):
        header = words[cursor]
        cursor += 1
        base = header & 0x7FFF
        if header & 0x80000000:
            mask = (header >> 15) & 0xFFFF
            regs[base * 4] = words[cursor]
            cursor += 1
            for bit in range(16):
                if (mask >> bit) & 1:
                    regs[(base + 1 + bit) * 4] = words[cursor]
                    cursor += 1
        else:
            count = ((header >> 15) & 0x3F) + 1
            for idx in range(count):
                regs[(base + idx) * 4] = words[cursor]
                cursor += 1
    return regs


def load_program(output_dir, fmt):
    manifest = json.loads((output_dir / "manifest.json").read_text())
    if fmt == "anec":
        tasks, constants = test_h14_parity.anec_contents(
            (output_dir / "program-0.anec").read_bytes()
        )[:2]
        return manifest, tasks, constants
    payload = (output_dir / "program-0.hwx").read_bytes()
    sections = test_h14_parity.unpack_commands(payload)[0]
    text = sections["__TEXT", "__text"]
    const = sections["__TEXT", "__const"]
    tasks = test_h14_parity.split_h14_tasks(
        payload[text["offset"] : text["offset"] + text["size"]]
    )
    constants = payload[const["offset"] : const["offset"] + const["size"]]
    return manifest, tasks, constants


def distinct_weights(rows, cols, tag):
    """Build [rows, cols] fp16 array where each (row, col) encodes a unique pattern."""
    raw = bytearray(rows * cols * 2)
    for r in range(rows):
        for c in range(cols):
            # Distinct finite non-zero fp16 bit pattern encoding (tag, r, c)
            bits = 0x2000 | (((tag << 11) ^ (r * 31 + c * 7 + (r >> 4))) & 0x1FFF)
            struct.pack_into("<H", raw, (r * cols + c) * 2, bits)
    return bytes(raw)


def pack_slice_ref(raw_weights, col_start, task_cout, task_cin, group):
    """Reference H14 unbiased matvec weight permutation for [task_cout, task_cin]."""
    assert task_cout % (group * LANES) == 0
    groups = task_cout // group
    planes_per_lane = groups // LANES
    packed = bytearray(task_cout * task_cin * 2)
    for col in range(task_cout):
        plane = col // group
        dest_plane = (plane % LANES) * planes_per_lane + (plane // LANES)
        dest = (dest_plane * task_cin * group + (col % group)) * 2
        src = ((col_start + col) * task_cin) * 2
        for _ in range(task_cin):
            packed[dest : dest + 2] = raw_weights[src : src + 2]
            dest += group * 2
            src += 2
    return bytes(packed)


def write_two_weight_blob(path, w1_bytes, w2_bytes):
    off1 = 64
    off2 = off1 + 64 + len(w1_bytes)
    buf = bytearray(64)
    buf[0] = 1
    buf[4] = 2
    for off, raw in ((off1, w1_bytes), (off2, w2_bytes)):
        hdr = bytearray(64)
        struct.pack_into("<I", hdr, 0, 0xDEADBEEF)
        hdr[4] = 1
        struct.pack_into("<Q", hdr, 8, len(raw))
        struct.pack_into("<Q", hdr, 16, off + 64)
        assert len(buf) == off
        buf.extend(hdr)
        buf.extend(raw)
    path.write_bytes(bytes(buf))
    return off1, off2


def compile_chain(td, m_rows, k_red, h_mid, n_cols, act, w1_bytes, w2_bytes, fmt):
    off1, off2 = write_two_weight_blob(td / "weights.bin", w1_bytes, w2_bytes)
    if act is None:
        mid = f'    tensor<fp16, [1, {m_rows}, {n_cols}]> y = matmul(transpose_x = f, transpose_y = t, x = h1, y = w2)[name = string("y")];'
    elif act == "gelu":
        mid = (
            f'    tensor<fp16, [1, {m_rows}, {h_mid}]> h2 = gelu(x = h1, mode = string("EXACT"))[name = string("h2")];\n'
            f'    tensor<fp16, [1, {m_rows}, {n_cols}]> y = matmul(transpose_x = f, transpose_y = t, x = h2, y = w2)[name = string("y")];'
        )
    else:
        mid = (
            f'    tensor<fp16, [1, {m_rows}, {h_mid}]> h2 = {act}(x = h1)[name = string("h2")];\n'
            f'    tensor<fp16, [1, {m_rows}, {n_cols}]> y = matmul(transpose_x = f, transpose_y = t, x = h2, y = w2)[name = string("y")];'
        )
    mil = (
        'program(1.3)\n'
        '[buildInfo = dict<string, string>({})]\n'
        '{\n'
        f'  func main<ios18>(tensor<fp16, [1, {m_rows}, {k_red}]> x) {{\n'
        f'    tensor<fp16, [{h_mid}, {k_red}]> w1 = const()[name = string("w1"), val = tensor<fp16, [{h_mid}, {k_red}]>(BLOBFILE(path = string("@model_path/weights.bin"), offset = uint64({off1})))];\n'
        f'    tensor<fp16, [{n_cols}, {h_mid}]> w2 = const()[name = string("w2"), val = tensor<fp16, [{n_cols}, {h_mid}]>(BLOBFILE(path = string("@model_path/weights.bin"), offset = uint64({off2})))];\n'
        '    bool f = const()[name = string("f"), val = bool(false)];\n'
        '    bool t = const()[name = string("t"), val = bool(true)];\n'
        f'    tensor<fp16, [1, {m_rows}, {h_mid}]> h1 = matmul(transpose_x = f, transpose_y = t, x = x, y = w1)[name = string("h1")];\n'
        f'{mid}\n'
        '  } -> (y);\n'
        '}\n'
    )
    mil_path = td / "model.mil"
    mil_path.write_text(mil)
    out_dir = td / f"out_{fmt}_{act or 'none'}"
    out_dir.mkdir(exist_ok=True)
    res = subprocess.run(
        [
            str(COMPILER),
            "--mil",
            str(mil_path),
            "--model-root",
            str(td),
            "--target",
            "H14",
            "--format",
            fmt,
            "--schedule",
            "chain",
            "--output",
            str(out_dir),
        ],
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, f"compile failed ({act}, {fmt}): {res.stderr}"
    return load_program(out_dir, fmt)


def verify_constant_layout(tasks, constants, w1_bytes, w2_bytes, expected_slices):
    """Verify every KDMA task's constant bytes match exact per-task group & slice packing."""
    cursor = 0
    slice_idx = 0
    for task in tasks:
        regs = task_registers(task)
        if 0x1998 not in regs:
            continue
        producer, col_start, task_cout, task_cin, exp_group = expected_slices[slice_idx]
        slice_idx += 1
        assert regs[0x000C] == task_cin, f"cin mismatch: {regs[0x000C]} != {task_cin}"
        assert regs[0x0010] == task_cout, f"cout mismatch: {regs[0x0010]} != {task_cout}"
        assert (1 << regs[0x001C]) == exp_group, (
            f"group mismatch: 1<<{regs[0x001C]} != {exp_group}"
        )
        lut = (regs[0x0D04] & 0x00020000) != 0
        raw = w1_bytes if producer == 0 else w2_bytes
        expected_packed = pack_slice_ref(raw, col_start, task_cout, task_cin, exp_group)
        lane_w = len(expected_packed) // LANES
        for lane in range(LANES):
            lane_total = regs[0x1998 + lane * 4]
            if lut:
                assert lane_total == lane_w + LUT_BYTES
                cursor += LUT_BYTES
            else:
                assert lane_total == lane_w
            got_slice = constants[cursor : cursor + lane_w]
            exp_slice = expected_packed[lane * lane_w : (lane + 1) * lane_w]
            assert got_slice == exp_slice, (
                f"weight packing mismatch on task slice {slice_idx - 1} lane {lane} "
                f"(producer={producer}, col_start={col_start}, group={exp_group})"
            )
            cursor += lane_w
    assert slice_idx == len(expected_slices)
    assert cursor == len(constants)


def main():
    # 1. Verify exp 0xd10=0x3dc5 on all LUT-bearing tasks (and 0x3c00 on 2nd projection),
    #    plus silu/gelu keep 0x3c00, across 3-task c1c=5, 3-task c1c=4, and both 6-task splits.
    exp_shapes = [
        # (label, M, K, H, N, expected_slices)
        (
            "d256_s64 (3-task, c1c=5)",
            64,
            256,
            1024,
            256,
            [(0, 0, 1024, 256, 32), (1, 0, 256, 1024, 16)],
        ),
        (
            "d256_s128 (3-task, c1c=4)",
            128,
            256,
            1024,
            256,
            [(0, 0, 1024, 256, 16), (1, 0, 256, 1024, 16)],
        ),
        (
            "d512_s256 (6-task L2 split)",
            256,
            512,
            2048,
            512,
            [
                (0, 1536, 512, 512, 16),
                (0, 768, 768, 512, 16),
                (0, 0, 768, 512, 16),
                (1, 0, 256, 2048, 16),
                (1, 256, 256, 2048, 16),
            ],
        ),
        (
            "d512_s512 (6-task scratch split)",
            512,
            512,
            2048,
            512,
            [
                (0, 1536, 512, 512, 16),
                (0, 768, 768, 512, 16),
                (0, 0, 768, 512, 16),
                (1, 0, 256, 2048, 16),
                (1, 256, 256, 2048, 16),
            ],
        ),
        (
            "m1_k2048_h2048 (3-task, c1c=5)",
            1,
            2048,
            2048,
            2048,
            [(0, 0, 2048, 2048, 32), (1, 0, 2048, 2048, 16)],
        ),
    ]

    checked = 0
    for label, m_rows, k_red, h_mid, n_cols, slices in exp_shapes:
        w1 = distinct_weights(h_mid, k_red, 0)
        w2 = distinct_weights(n_cols, h_mid, 1)
        with tempfile.TemporaryDirectory() as td_str:
            td = Path(td_str)
            for act in ("exp", "silu", "gelu"):
                for fmt in ("anec", "hwx"):
                    _, tasks, constants = compile_chain(
                        td, m_rows, k_red, h_mid, n_cols, act, w1, w2, fmt
                    )
                    verify_constant_layout(tasks, constants, w1, w2, slices)
                    lut_tasks = 0
                    non_lut_kdma = 0
                    for task in tasks:
                        regs = task_registers(task)
                        if 0x1998 not in regs:
                            continue
                        is_lut = (regs[0x0D04] & 0x00020000) != 0
                        d10 = regs[0x0D10]
                        if is_lut:
                            lut_tasks += 1
                            want = 0x3DC5 if act == "exp" else 0x3C00
                            assert d10 == want, (
                                f"{label} {act} {fmt}: expected 0xd10={want:#x}, got {d10:#x}"
                            )
                        else:
                            non_lut_kdma += 1
                            assert d10 == 0x3C00, (
                                f"{label} {act} {fmt}: 2nd proj expected 0xd10=0x3c00, got {d10:#x}"
                            )
                    assert lut_tasks > 0 and non_lut_kdma > 0
                    checked += 1

    # 2. Verify MatvecReluMatvec (c1c=5) and MatvecMatvec (c1c=4) weight packing too.
    for label, m_rows, k_red, h_mid, n_cols, act, slices in (
        (
            "d256_s64 relu (c1c=5)",
            64,
            256,
            1024,
            256,
            "relu",
            [(0, 0, 1024, 256, 32), (1, 0, 256, 1024, 16)],
        ),
        (
            "d256_s64 mm_mm (c1c=4)",
            64,
            256,
            256,
            256,
            None,
            [(0, 0, 256, 256, 16), (1, 0, 256, 256, 16)],
        ),
    ):
        w1 = distinct_weights(h_mid, k_red, 0)
        w2 = distinct_weights(n_cols, h_mid, 1)
        with tempfile.TemporaryDirectory() as td_str:
            td = Path(td_str)
            for fmt in ("anec", "hwx"):
                _, tasks, constants = compile_chain(
                    td, m_rows, k_red, h_mid, n_cols, act, w1, w2, fmt
                )
                verify_constant_layout(tasks, constants, w1, w2, slices)
                checked += 1

    print(
        f"test_h14_chain_weight_packing_and_exp: {checked} chain compilations "
        "verified byte-exact (0x001c group, split-task slice routing, and exp 0xd10=0x3dc5)"
    )


if __name__ == "__main__":
    main()

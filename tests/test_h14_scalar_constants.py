#!/usr/bin/env python3
"""Verify H14 arbitrary finite fp16 scalar operands for add, mul, and sub."""

import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

AFFINE_CASES = [
    ("add", (64, 1, 1)),
    ("add", (512, 1, 1)),
    ("add", (64, 8, 8)),
    ("add", (64, 16, 16)),
    ("add", (768, 8, 8)),
    ("add", (768, 16, 16)),
    ("mul", (64, 1, 1)),
    ("mul", (512, 1, 1)),
    ("mul", (64, 8, 8)),
    ("mul", (64, 16, 16)),
    ("mul", (768, 8, 8)),
    ("mul", (768, 16, 16)),
    ("sub", (64, 1, 1)),
    ("sub", (512, 1, 1)),
]

# (MIL literal, expected IEEE-754 fp16 bit pattern)
SCALARS = [
    ("0.0", 0x0000),
    ("-0.0", 0x8000),
    ("0.08838834764831845", 0x2DA8),
    ("0.5", 0x3800),
    ("-2.5", 0xC100),
    ("3.25", 0x4280),
    ("100.0", 0x5640),
]

REFUSAL_CASES = [
    ("maximum", (64, 1, 1), "0.25"),
    ("minimum", (64, 1, 1), "-1.0"),
    ("real_div", (64, 1, 1), "2.0"),
    ("add", (64, 1, 1), "100000.0"),
    ("mul", (64, 1, 1), "-100000.0"),
]


def scalar_mil(operation: str, shape: tuple[int, int, int], literal: str) -> str:
    c, h, w = shape
    tensor = f"tensor<fp16, [1, {c}, {h}, {w}]>"
    return (
        "program(1.3)\n"
        '[buildInfo = dict<string, string>({{"coremlc-component-MIL", "3510.2.1"}})]\n'
        "{\n"
        f"    func main<ios18>({tensor} x) {{\n"
        f'        fp16 c = const()[name = string("c"), val = fp16({literal})];\n'
        f'        {tensor} y = {operation}(x = x, y = c)[name = string("y")];\n'
        "    } -> (y);\n"
        "}\n"
    )


def expected_reg_904(operation: str, bits: int) -> int:
    if operation == "add":
        return (0x3C00 << 16) | bits
    if operation == "mul":
        return bits << 16
    if operation == "sub":
        return (0x3C00 << 16) | (bits ^ 0x8000)
    raise ValueError(operation)


def extract_task_stream(data: bytes, fmt: str) -> bytes:
    if fmt == "anec":
        assert len(data) >= 0x1000, "ANEC file shorter than header"
        first_task_bytes, task_count, task_stream_size = struct.unpack_from(
            "<IIQ", data, 8
        )
        assert task_count == 1, f"expected 1 task, got {task_count}"
        assert first_task_bytes <= task_stream_size
        return data[0x1000 : 0x1000 + task_stream_size]
    if fmt == "hwx":
        magic, _, _, _, ncmds = struct.unpack_from("<IIIII", data, 0)
        assert magic == 0xBEEFFACE, f"unexpected HWX magic {magic:#x}"
        cursor = 32
        for _ in range(ncmds):
            cmd, cmdsize = struct.unpack_from("<II", data, cursor)
            if cmd == 0x19:  # LC_SEGMENT_64
                segname = data[cursor + 8 : cursor + 24].split(b"\0", 1)[0]
                nsects = struct.unpack_from("<I", data, cursor + 64)[0]
                if segname == b"__TEXT":
                    sect_off = cursor + 72
                    for _ in range(nsects):
                        sectname = data[sect_off : sect_off + 16].split(b"\0", 1)[0]
                        if sectname == b"__text":
                            size, fileoff = struct.unpack_from("<QI", data, sect_off + 40)
                            return data[fileoff : fileoff + size]
                        sect_off += 80
            cursor += cmdsize
        raise AssertionError("HWX __TEXT/__text section not found")
    raise ValueError(fmt)


def task0_span(stream: bytes) -> tuple[int, int]:
    offset = 0
    while offset < len(stream):
        words = (struct.unpack_from("<I", stream, offset)[0] >> 16) & 0x7FF
        if words == 0:
            offset = min(offset + 16, len(stream))
            continue
        return offset, words * 4
    raise AssertionError("task 0 not found in H14 stream")


def decode_task_registers(stream: bytes) -> dict[int, tuple[int, int]]:
    """Map H14 register byte address -> (byte_offset_in_stream, u32_value)."""
    offset, size = task0_span(stream)
    extra = 4 if (struct.unpack_from("<I", stream, offset + 28)[0] & 3) == 3 else 0
    cursor = offset + 32 + extra
    end = offset + size
    regs: dict[int, tuple[int, int]] = {}
    while cursor + 4 <= end:
        header = struct.unpack_from("<I", stream, cursor)[0]
        base = header & 0x7FFF
        if header & 0x80000000:
            mask = (header >> 15) & 0xFFFF
            addr = base * 4
            regs[addr] = (cursor + 4, struct.unpack_from("<I", stream, cursor + 4)[0])
            payload = 1
            for bit in range(16):
                if (mask >> bit) & 1:
                    val_off = cursor + 4 + payload * 4
                    regs[(base + 1 + bit) * 4] = (
                        val_off,
                        struct.unpack_from("<I", stream, val_off)[0],
                    )
                    payload += 1
            cursor += 4 + payload * 4
        else:
            count = ((header >> 15) & 0x3F) + 1
            for idx in range(count):
                val_off = cursor + 4 + idx * 4
                regs[(base + idx) * 4] = (
                    val_off,
                    struct.unpack_from("<I", stream, val_off)[0],
                )
            cursor += 4 + count * 4
    return regs


def compile_case(compiler: Path, mil: str, root: Path, name: str, fmt: str):
    mil_path = root / f"{name}.mil"
    out_dir = root / f"{name}-{fmt}"
    mil_path.write_text(mil)
    result = subprocess.run(
        [
            str(compiler),
            "--mil",
            str(mil_path),
            "--model-root",
            str(root),
            "--output",
            str(out_dir),
            "--target",
            "H14",
            "--format",
            fmt,
        ],
        capture_output=True,
        text=True,
    )
    return result, out_dir


def main() -> int:
    if len(sys.argv) != 2:
        print(f"usage: {sys.argv[0]} MIL_HWXC", file=sys.stderr)
        return 2
    compiler = Path(sys.argv[1])
    checked = 0
    with tempfile.TemporaryDirectory(prefix="mil-hwx-h14-scalar-") as tmp:
        root = Path(tmp)
        for op, shape in AFFINE_CASES:
            c, h, w = shape
            # Compile 0.5 baseline for both formats.
            baselines: dict[str, bytes] = {}
            for fmt in ("anec", "hwx"):
                res, out_dir = compile_case(
                    compiler, scalar_mil(op, shape, "0.5"), root,
                    f"base-{op}-{c}x{h}x{w}", fmt,
                )
                assert res.returncode == 0, f"baseline failed: {res.stderr}"
                artifact = out_dir / (
                    "program-0.anec" if fmt == "anec" else "program-0.hwx"
                )
                baselines[fmt] = extract_task_stream(artifact.read_bytes(), fmt)

            for literal, bits in SCALARS:
                want = expected_reg_904(op, bits)
                for fmt in ("anec", "hwx"):
                    res, out_dir = compile_case(
                        compiler, scalar_mil(op, shape, literal), root,
                        f"{op}-{c}x{h}x{w}-{bits:04x}", fmt,
                    )
                    assert res.returncode == 0, (
                        f"{op} {shape} {literal} {fmt} failed: {res.stderr}"
                    )
                    manifest = json.loads((out_dir / "manifest.json").read_text())
                    assert len(manifest["programs"]) == 1
                    artifact = out_dir / (
                        "program-0.anec" if fmt == "anec" else "program-0.hwx"
                    )
                    task = extract_task_stream(artifact.read_bytes(), fmt)
                    regs = decode_task_registers(task)
                    assert 0x904 in regs, f"reg 0x904 missing in {op} {shape}"
                    reg_off, reg_val = regs[0x904]
                    assert reg_val == want, (
                        f"{op} {shape} {literal} {fmt}: reg 0x904 = "
                        f"{reg_val:#010x}, expected {want:#010x}"
                    )
                    base = baselines[fmt]
                    assert len(task) == len(base)
                    assert task[:reg_off] == base[:reg_off], (
                        f"{op} {shape} {literal} {fmt}: bytes before 0x904 changed"
                    )
                    assert task[reg_off + 4 :] == base[reg_off + 4 :], (
                        f"{op} {shape} {literal} {fmt}: bytes after 0x904 changed"
                    )
                    checked += 1

        for op, shape, literal in REFUSAL_CASES:
            c, h, w = shape
            res, out_dir = compile_case(
                compiler, scalar_mil(op, shape, literal), root,
                f"refuse-{op}-{c}x{h}x{w}-{literal}", "anec",
            )
            assert res.returncode != 0, f"{op} {literal} unexpectedly compiled"
            assert "[h14.outside-parity-envelope]" in res.stderr, res.stderr
            assert not out_dir.exists()
            checked += 1

    print(f"H14 scalar constants ({checked} checks): PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

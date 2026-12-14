#!/usr/bin/env python3
"""H14 generic {c, 1, 1} binary runtime elementwise envelope tests.

Verifies the closed-form H14 binary runtime encoder covering {c, 1, 1} +
{c, 1, 1} -> {c, 1, 1} (16 <= c <= 16384, c % 4 == 0) for add, mul,
maximum, minimum, and sub.

Checks:
  1. Non-oracle widths across all three L2 bank-padding regimes
     (c % 64 == 0, c % 64 == 32, and c % 32 != 0), plus widths missing
     from maximum/minimum templates (96, 200, 300, 768, 3072, 8192, 16384),
     compile cleanly to valid ANEC and HWX with consistent header, register,
     constant-section, and layout fields. (Note: for non-oracle widths this
     host check verifies encoder self-consistency and register indexing;
     independent validation of the three-regime bank-padding rule comes from
     the 14 decoded Apple oracle widths — including c=96 for c%64==32 and
     c=200/300 for c%32!=0 — and live M2 hardware execution across all seven
     c%32!=0 residues.)
  2. Composed `binary + relu` fusion (`--schedule chain`) works seamlessly
     on generic widths (c % 16 == 0) in both ANEC and HWX, emitting a
     single 1-task fused program.
  3. H17 and H18 targets remain untouched (off-point binary widths still
     refused).
  4. Out-of-envelope widths, alignments, spatial shapes, broadcasts,
     scalar constants, and real_div fail closed.

Usage: test_h14_generic_binary.py [path-to-mil-hwxc]
"""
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

OP_PE_WORD = {
    "add": 0x00080000,
    "mul": 0x00080004,
    "maximum": 0x00080008,
    "minimum": 0x0008000C,
    "sub": 0x000C0000,
}


def binary_mil(op, shape, b_shape=None):
    b_shape = b_shape or shape
    a_dims = ", ".join(str(d) for d in shape)
    b_dims = ", ".join(str(d) for d in b_shape)
    ta = f"tensor<fp16, [{a_dims}]>"
    tb = f"tensor<fp16, [{b_dims}]>"
    return (
        'program(1.3)\n[buildInfo = dict<string, string>({})]\n{\n'
        f'  func main<ios18>({ta} x, {tb} y) {{\n'
        f'    {ta} z = {op}(x = x, y = y)[name = string("z")];\n'
        '  } -> (z);\n}\n'
    )


def binary_relu_mil(op, shape):
    dims = ", ".join(str(d) for d in shape)
    t = f"tensor<fp16, [{dims}]>"
    return (
        'program(1.3)\n[buildInfo = dict<string, string>({})]\n{\n'
        f'  func main<ios18>({t} x, {t} y) {{\n'
        f'    {t} a = {op}(x = x, y = y)[name = string("a")];\n'
        f'    {t} z = relu(x = a)[name = string("z")];\n'
        '  } -> (z);\n}\n'
    )


def scalar_add_mil(shape):
    dims = ", ".join(str(d) for d in shape)
    t = f"tensor<fp16, [{dims}]>"
    return (
        'program(1.3)\n[buildInfo = dict<string, string>({})]\n{\n'
        f'  func main<ios18>({t} x) {{\n'
        '    fp16 half = const()[name = string("half"), val = fp16(0.5)];\n'
        f'    {t} z = add(x = x, y = half)[name = string("z")];\n'
        '  } -> (z);\n}\n'
    )


def compile_mil(root, mil, name, target="H14", fmt="anec", schedule=None):
    model = root / f"{name}.mil"
    model.write_text(mil)
    out = root / f"{name}_{target}_{fmt}"
    cmd = [str(COMPILER), "--mil", str(model), "--model-root", str(root),
           "--target", target, "--format", fmt, "--output", str(out)]
    if schedule is not None:
        cmd.extend(["--schedule", schedule])
    res = subprocess.run(cmd, capture_output=True, text=True,
                         timeout=scaled_timeout(120), check=False)
    return res, out


def decode_anec(blob):
    task_count = struct.unpack_from("<I", blob, 0x00C)[0]
    stream_len = struct.unpack_from("<Q", blob, 0x010)[0]
    const_len = struct.unpack_from("<Q", blob, 0x018)[0]
    num_in = struct.unpack_from("<I", blob, 0x020)[0]
    num_out = struct.unpack_from("<I", blob, 0x024)[0]
    tiles = struct.unpack_from("<32I", blob, 0x028)
    out_layout = struct.unpack_from("<6Q", blob, 0x0A8 + 4 * 48)
    in0_layout = struct.unpack_from("<6Q", blob, 0x0A8 + 5 * 48)
    in1_layout = struct.unpack_from("<6Q", blob, 0x0A8 + 6 * 48)
    stream = blob[0x1000:0x1000 + stream_len]
    tasks = []
    headers = []
    off = 0
    while off < len(stream):
        words = (struct.unpack_from("<I", stream, off)[0] >> 16) & 0x7FF
        if words == 0:
            off = min(off + 16, len(stream))
            continue
        size = words * 4
        headers.append(struct.unpack_from("<8I", stream, off))
        tasks.append(mint_oracles.decode_task(stream[off:off + size], "h14"))
        off = min((off + size + 15) & ~15, len(stream))
    assert len(tasks) == task_count
    const_off = 0x1000 + ((stream_len + 0x3F) & ~0x3F)
    const_bytes = blob[const_off:const_off + const_len]
    return {
        "tasks": tasks,
        "headers": headers,
        "const_bytes": const_bytes,
        "num_in": num_in,
        "num_out": num_out,
        "tiles": tiles,
        "in0_layout": in0_layout,
        "in1_layout": in1_layout,
        "out_layout": out_layout,
    }


def reg_map(td):
    words = {}
    for block in td["blocks"].values():
        for addr, val in block["words"].items():
            words[int(addr, 16)] = int(val, 16)
    return words


def expected_pads(c):
    if c % 64 == 0:
        return 0x20, 0x40, 0x20, 0x60
    if c % 32 == 0:
        return 0x10, 0x10, 0x10, 0x20
    return 0, 0, 0, 0


def verify_binary(op, c, tasks, headers=None, const_bytes=None, fused_relu=False):
    assert len(tasks) == 1, f"{op} c={c}: expected 1 task, got {len(tasks)}"
    udw = (c * 145) // 16384
    if headers is not None:
        assert headers[0][1] == udw, f"{op} c={c}: hdr[1]={headers[0][1]} != {udw}"
        assert headers[0][6] == 0
    regs = reg_map(tasks[0])
    p0, p1, p2, pout = expected_pads(c)
    units = c * 16
    assert regs[0x00C] == c and regs[0x010] == c
    assert regs[0x510] == units + p0
    assert regs[0x514] == units and regs[0x518] == units
    assert regs[0x51C] == units + p1
    assert regs[0x524] == units + p2
    assert regs[0x528] == units and regs[0x52C] == units
    assert regs[0x534] == units * 2 + pout
    expected_pe = OP_PE_WORD[op] | (0x20 if fused_relu else 0)
    assert regs[0x900] == expected_pe, \
        f"{op} (relu={fused_relu}) c={c}: 0x900={hex(regs[0x900])} != {hex(expected_pe)}"
    if isinstance(const_bytes, bytes):
        assert len(const_bytes) == 16384 and const_bytes == bytes(16384)
    elif isinstance(const_bytes, dict):
        assert const_bytes["size"] == 16384 and const_bytes["nonzero_bytes"] == 0


def main():
    generic_widths = (16, 32, 48, 80, 100, 144, 160, 192, 224, 384, 500, 1280, 1536, 6144, 11008, 12288, 14336)
    maxmin_extra = (96, 200, 300, 768, 3072, 8192, 16384)

    checked_standalone = 0
    checked_fused = 0

    with tempfile.TemporaryDirectory(prefix="h14_generic_binary_") as tmp:
        root = Path(tmp)

        # 1. Generic non-oracle widths across all 5 binary ops (ANEC + HWX).
        for op in ("add", "mul", "maximum", "minimum", "sub"):
            widths = generic_widths + (maxmin_extra if op in ("maximum", "minimum") else ())
            for c in widths:
                expected_layout = (1, c, 1, 1, 64, 64)
                expected_tiles = (c * 64 + 16383) // 16384
                for fmt in ("anec", "hwx"):
                    res, out = compile_mil(root, binary_mil(op, (1, c, 1, 1)),
                                           f"{op}_{c}", "H14", fmt)
                    assert res.returncode == 0, f"{op} c={c} {fmt}: {res.stderr}"
                    blob = (out / f"program-0.{fmt}").read_bytes()
                    if fmt == "anec":
                        info = decode_anec(blob)
                        assert info["num_in"] == 2 and info["num_out"] == 1
                        assert info["in0_layout"] == expected_layout
                        assert info["in1_layout"] == expected_layout
                        assert info["out_layout"] == expected_layout
                        assert info["tiles"][4] == expected_tiles
                        assert info["tiles"][5] == expected_tiles
                        assert info["tiles"][6] == expected_tiles
                        verify_binary(op, c, info["tasks"], info["headers"], info["const_bytes"])
                    else:
                        parsed = mint_oracles.parse_hwx(blob, "h14")
                        verify_binary(op, c, parsed["task_descriptors"],
                                      const_bytes=parsed["constant_section"])
                    checked_standalone += 1

        # 2. Composed binary + relu fusion on generic widths (ANEC + HWX).
        fused_cases = (
            ("add", 192), ("mul", 384), ("sub", 1280), ("add", 6144),
            ("maximum", 96), ("minimum", 768), ("add", 32), ("mul", 16),
        )
        for op, c in fused_cases:
            for fmt in ("anec", "hwx"):
                res, out = compile_mil(root, binary_relu_mil(op, (1, c, 1, 1)),
                                       f"fused_{op}_{c}", "H14", fmt, schedule="chain")
                assert res.returncode == 0, f"fused {op}+relu c={c} {fmt}: {res.stderr}"
                assert not (out / f"program-1.{fmt}").exists(), \
                    f"fused {op}+relu c={c} emitted multiple programs"
                blob = (out / f"program-0.{fmt}").read_bytes()
                if fmt == "anec":
                    info = decode_anec(blob)
                    verify_binary(op, c, info["tasks"], info["headers"],
                                  info["const_bytes"], fused_relu=True)
                else:
                    parsed = mint_oracles.parse_hwx(blob, "h14")
                    verify_binary(op, c, parsed["task_descriptors"],
                                  const_bytes=parsed["constant_section"], fused_relu=True)
                checked_fused += 1

        # 3. H17 and H18 stay untouched (off-point width still refused).
        for target in ("H17", "H18"):
            res, _ = compile_mil(root, binary_mil("add", (1, 192, 1, 1)),
                                 f"offpoint_{target}", target, "hwx")
            assert res.returncode != 0, f"{target} add c=192 compiled unexpectedly"

        # 4. H14 fail-closed refusals.
        refusals = (
            ("c8", binary_mil("add", (1, 8, 1, 1))),
            ("c12", binary_mil("mul", (1, 12, 1, 1))),
            ("c18", binary_mil("sub", (1, 18, 1, 1))),
            ("c16388", binary_mil("add", (1, 16388, 1, 1))),
            ("c24576", binary_mil("maximum", (1, 24576, 1, 1))),
            ("spatial_over_cap", binary_mil("add", (1, 192, 100, 1))),
            ("spatial_misaligned", binary_mil("add", (1, 19, 3, 1))),
            ("broadcast", binary_mil("add", (1, 192, 1, 1), (1, 1, 1, 1))),
            ("scalar", scalar_add_mil((1, 192, 1, 1))),
            ("real_div", binary_mil("real_div", (1, 192, 1, 1))),
        )
        for label, mil in refusals:
            res, _ = compile_mil(root, mil, f"refuse_{label}", "H14", "anec")
            assert res.returncode != 0, f"{label} compiled unexpectedly"

    print(
        f"H14 generic binary: PASS ({checked_standalone} standalone, "
        f"{checked_fused} fused binary+relu, 2 H17/H18 guards, {len(refusals)} refusals)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

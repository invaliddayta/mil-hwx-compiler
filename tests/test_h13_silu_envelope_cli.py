#!/usr/bin/env python3
import json
import subprocess
import struct
import sys
import tempfile
from pathlib import Path

from timeouts import scaled_timeout

compiler = str(Path(sys.argv[1] if len(sys.argv) > 1 else "build/mil-hwxc").resolve())


def source(op, shape):
    tensor = f"tensor<fp16, {shape}>"
    args = "x = x" if op != "gelu" else 'x = x, mode = string("EXACT")'
    return f"""program(1.3)
[buildInfo = dict<string, string>({{}})]
{{
  func main<ios18>({tensor} x) {{
    {tensor} y = {op}({args})[name = string("y")];
  }} -> (y);
}}
"""


def compile_source(root, name, text, expected_code=None):
    mil = root / f"{name}.mil"
    out = root / name
    mil.write_text(text)
    run = subprocess.run(
        [compiler, "--mil", str(mil), "--model-root", str(root),
         "--target", "H13", "--output", str(out)],
        capture_output=True, text=True, check=False, timeout=scaled_timeout(30))
    if expected_code is None:
        assert run.returncode == 0, run.stdout + run.stderr
        return json.loads((out / "manifest.json").read_text())
    assert run.returncode == 65, run.stdout + run.stderr
    assert expected_code in run.stderr, run.stderr
    assert "LUT unaries have no 64-lane split" in run.stderr, run.stderr
    return None


with tempfile.TemporaryDirectory(prefix="mil-hwx-h13-silu-envelope-") as directory:
    root = Path(directory)
    for op in ("silu", "sigmoid"):
        for shape in ("[1, 64, 1, 1]", "[1, 512, 1, 1]", "[1, 1024, 375]"):
            manifest = compile_source(root, f"{op}-{shape}", source(op, shape))
            assert len(manifest["programs"]) == 1, manifest["programs"]
            program = manifest["programs"][0]
            assert program["operation"] == op
            assert program["encoder"] == "h13-oracle-parity"
    # Derived gelu rows (OPEN-ane-encgeo): the LUT-unary spell is op-invariant
    # at a surface, so gelu reuses the captured silu/sigmoid task words at the
    # Parakeet encoder geometries.
    for shape in ("[1, 1024, 375]", "[1, 375, 4096]"):
        manifest = compile_source(root, f"gelu-{shape}", source("gelu", shape))
        assert len(manifest["programs"]) == 1, manifest["programs"]
        program = manifest["programs"][0]
        assert program["operation"] == "gelu"
        assert program["encoder"] == "h13-oracle-parity"
    # Derived relu rows: relu at the encoder surfaces rides the same spell as
    # max(x, 0), so the constant section must hold the scalar-maximum clamp
    # (lower bound 0, upper +inf, both slopes 1). An all-zero section, the
    # 504-byte relu spell's constants, would clamp every output to 0.
    for shape in ("[1, 1024, 375]", "[1, 375, 4096]"):
        manifest = compile_source(root, f"relu-{shape}", source("relu", shape))
        assert len(manifest["programs"]) == 1, manifest["programs"]
        program = manifest["programs"][0]
        assert program["operation"] == "relu"
        assert program["encoder"] == "h13-oracle-parity"
        anec = (root / f"relu-{shape}" / program["file"]).read_bytes()
        start = 4096 + program["constantOffset"]
        halves = struct.unpack_from("<43H", anec, start)
        expected = [0] * 43
        expected[1] = expected[3] = 0x7C00
        expected[37] = expected[39] = 0x3C00
        expected[41], expected[42] = 0x0040, 0x0001
        assert list(halves) == expected, [hex(value) for value in halves]
    # Tiled relu: a relu over a whole multiple of an encoder surface runs as
    # that many flat programs on the surface's spell (the larger surface
    # wins). Each tile binds the next contiguous slice; payloads are
    # identical because the offsets live only in the manifest.
    for shape, tiles, surface in (("[1, 256, 1500, 64]", 16, 375 * 4096),
                                  ("[1, 375, 1024]", 1, 1024 * 375),
                                  ("[1, 8, 375, 4096]", 8, 375 * 4096),
                                  ("[1, 1, 1024, 375]", 1, 1024 * 375)):
        name = f"relu-tiled-{shape}"
        manifest = compile_source(root, name, source("relu", shape))
        programs = manifest["programs"]
        assert len(programs) == tiles, len(programs)
        payloads = {(root / name / program["file"]).read_bytes() for program in programs}
        assert len(payloads) == 1, len(payloads)
        for index, program in enumerate(programs):
            assert program["operation"] == "relu"
            assert program["encoder"] == "h13-oracle-parity"
            for binding in program["inputs"] + program["outputs"]:
                window = binding.get("slice", {"elementOffset": 0,
                                               "elementCount": surface,
                                               "physicalElements": surface})
                assert window["elementOffset"] == index * surface, window
                assert window["elementCount"] == surface, window
                assert window["physicalElements"] == surface, window
    # Not a whole multiple of either surface: the 64-lane maximum split stays.
    manifest = compile_source(root, "relu-split", source("relu", "[1, 1, 375, 375]"))
    assert len(manifest["programs"]) == (375 * 375 + 63) // 64
    assert manifest["programs"][0]["operation"] == "maximum"
    compile_source(root, "silu-128", source("silu", "[1, 128, 1, 1]"),
                   expected_code="h13.unary-outside-envelope")
    compile_source(root, "gelu-128", source("gelu", "[1, 128, 1, 1]"),
                   expected_code="h13.unary-outside-envelope")
print("h13 silu envelope cli: PASS")

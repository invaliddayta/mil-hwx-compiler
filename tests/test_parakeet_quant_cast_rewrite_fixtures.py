#!/usr/bin/env python3
"""Q-101, neighbor to the Q-23 dtype-promotion work: input fixtures, expected
rewrites and refusal cases for the Parakeet quant/dequant + cast rewrite
passes, as reusable fixture files.

The fixtures under tests/fixtures/ are the input programs; every expected
rewrite is pinned as the compiled manifest's `operations` list (the rewrite
pass materializes exactly one op per standalone program), and every refusal
case is pinned as the compiler's named legalize/import error.

Run: python3 tests/test_parakeet_quant_cast_rewrite_fixtures.py [mil-hwxc]
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

compiler = str(Path(sys.argv[1] if len(sys.argv) > 1 else "build/mil-hwxc").resolve())
REPO = Path(__file__).resolve().parent.parent
FIXTURES = REPO / "tests" / "fixtures"

# Expected rewrites: the fixture program -> the operations the compiled
# boundary program must name, in order.
EXPECTED_REWRITES = {
    "quantize_standalone": ["quantize"],
    "dequantize_standalone": ["dequantize"],
}

# Refusal cases: the fixture program -> the error text the compiler must
# name (the documented legalize/import refusals).
REFUSALS = {
    "refuse_constexpr_lut": "H16G has no decoded primitive for 'constexpr_lut_to_dense'",
    "refuse_sparse_to_dense": "H16G has no decoded primitive for 'sparse_to_dense'",
    "refuse_blockwise": "H16G has no decoded primitive for 'blockwise_shift_scale'",
    "refuse_quantize_int16": "unsupported MIL type 'int16'",
    "cast_fp16_fp32": "decoded mixed form requires one fp16[1,64,4,192] input",
}


def compile_or_refuse(root, name, mil_text, target="H16G"):
    """Compile one fixture program. Returns (rc, stdout+stderr, manifest-or-None)."""
    mil = root / f"{name}.mil"
    mil.write_text(mil_text)
    out = root / name
    run = subprocess.run(
        [compiler, "--mil", str(mil), "--model-root", str(root),
         "--target", target, "--output", str(out)],
        capture_output=True, text=True, check=False, timeout=30)
    manifest = None
    manifest_path = out / "manifest.json"
    if run.returncode == 0 and manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
    return run.returncode, run.stdout + run.stderr, manifest


def fixture_text(name):
    return (FIXTURES / f"{name}.mil").read_text()


def main():
    with tempfile.TemporaryDirectory(prefix="mil-hwx-quant-cast-") as directory:
        root = Path(directory)

        # Expected rewrites: each standalone fixture compiles to a real
        # boundary program naming exactly its own op.
        for name, operations in EXPECTED_REWRITES.items():
            rc, log, manifest = compile_or_refuse(
                root, name, fixture_text(name))
            assert rc == 0, (name, log)
            assert manifest["artifacts"], (name, "no artifact")
            assert manifest["artifacts"][0]["bytes"] > 0, (name, "empty artifact")
            got = manifest["artifacts"][0].get("operations")
            assert got == operations, (name, got, operations)

        # Refusal cases: each named refusal fires at legalize/import and the
        # compile produces no package.
        for name, error in REFUSALS.items():
            rc, log, manifest = compile_or_refuse(
                root, name, fixture_text(name))
            assert rc != 0, (name, "accepted, expected refusal", log)
            assert error in log, (name, error, log)
            assert manifest is None, (name, "package emitted on refusal")

        # Wrong-scale refusals (the minted standalone scale is 0x1p-3):
        # re-pinned from the class-8 suite as fixture-file refusals so the
        # refuse fixtures carry the full documented set.
        for src in ("quantize_standalone", "dequantize_standalone"):
            text = fixture_text(src).replace("0x1p-3", "0x1p-4")
            rc, log, manifest = compile_or_refuse(root, f"{src}_wrong_scale", text)
            assert rc != 0, (src, "accepted the wrong scale")
            assert "scale" in log, (src, log)

    print("parakeet quant/cast rewrite fixtures: PASS")


if __name__ == "__main__":
    main()

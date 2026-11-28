#!/usr/bin/env python3
"""Regeneration checks for the research/ table emitters.

Each generator reads the committed oracle JSONs and emits a checked-in
plugins/<T>/*.inc template table. The tests rerun them in a scratch tree
(or with a redirected --output) and diff the result against the committed
file, so a template table that drifts from its generator trips here.
"""
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESEARCH = ROOT / "research"


def run(script, *args, cwd=None):
    return subprocess.run(
        [sys.executable, str(RESEARCH / script), *map(str, args)],
        capture_output=True, text=True, cwd=cwd)


def scratch_tree(script):
    """tmp/research/<script> + symlinked oracles + empty plugins/ tree."""
    tmp = Path(tempfile.mkdtemp())
    research = tmp / "research"
    research.mkdir()
    shutil.copy(RESEARCH / script, research / script)
    (research / "oracles").symlink_to(RESEARCH / "oracles",
                                     target_is_directory=True)
    (tmp / "plugins" / "H13").mkdir(parents=True)
    return tmp


class H14TemplatesCheck(unittest.TestCase):
    def test_check_gate(self):
        # --check regenerates every H14/H17/H18 elementwise table plus the
        # H14 matvec and exp-chain tables and refuses stale committed files.
        r = run("generate_h14_templates.py", "--check")
        self.assertEqual(r.returncode, 0, r.stderr + r.stdout)
        self.assertIn("up to date", r.stdout)


class RegeneratesCommitted(unittest.TestCase):
    def check(self, script, inc, plugins_sub="H13"):
        tmp = scratch_tree(script)
        r = subprocess.run(
            [sys.executable, str(tmp / "research" / script)],
            capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr + r.stdout)
        generated = tmp / "plugins" / plugins_sub / inc
        self.assertTrue(generated.exists(), r.stdout)
        committed = ROOT / "plugins" / plugins_sub / inc
        self.assertEqual(generated.read_text(), committed.read_text(), inc)

    def test_tile_tables(self):
        self.check("generate_tile_tables.py", "H13TileTemplates.inc")

    def test_boolean_tables(self):
        self.check("generate_boolean_tables.py", "H13BooleanTemplates.inc")

    def test_batched_matmul_tables(self):
        self.check("generate_batched_matmul_tables.py",
                   "H13BatchedMatmulTemplates.inc")


class AnalyzeMatvecOracles(unittest.TestCase):
    def test_h13_summary(self):
        r = run("analyze_matvec_oracles.py", "--target", "h13")
        self.assertEqual(r.returncode, 0, r.stderr + r.stdout)
        self.assertIn("36 decoded records", r.stdout)
        self.assertIn("task counts: [2, 3]", r.stdout)

    def test_task_filter(self):
        r = run("analyze_matvec_oracles.py", "--target", "h13", "--task", "1")
        self.assertEqual(r.returncode, 0, r.stderr + r.stdout)
        self.assertIn("task 1", r.stdout)
        self.assertNotIn("task 0", r.stdout)


class MatvecEncoderData(unittest.TestCase):
    def test_output_matches_committed(self):
        out = Path(tempfile.mkdtemp()) / "out.inc"
        r = run("generate_matvec_encoder_data.py", "--output", out)
        self.assertEqual(r.returncode, 0, r.stderr + r.stdout)
        committed = ROOT / "plugins/H13/H13MatvecTemplates.inc"
        self.assertEqual(out.read_text(), committed.read_text())

    def test_empty_target_refuses(self):
        out = Path(tempfile.mkdtemp()) / "out.inc"
        r = run("generate_matvec_encoder_data.py", "--target", "h99",
                "--output", out)
        self.assertNotEqual(r.returncode, 0)
        self.assertFalse(out.exists())


if __name__ == "__main__":
    unittest.main()

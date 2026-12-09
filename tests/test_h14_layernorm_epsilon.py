#!/usr/bin/env python3
"""H14 LayerNorm arbitrary finite positive fp16 epsilon encoding.

Every decoded H14 layer_norm template (34 templates across 3-task, 5-task,
and 6-task topologies) carries a unique PE variance-stabilization word at
register 0x908 equal to 0x3c0000a8 ((fp16(1.0) << 16) | fp16(1e-5)).

This test verifies that:
- epsilon = 1e-5 emits byte-identical output to the oracle baseline;
- every decoded LayerNorm template accepts non-default positive finite fp16
  epsilons in both anec and hwx formats, moving exactly one register word
  (0x908: 0x3c0000a8 -> (0x3c00 << 16) | fp16(eps)) across the entire
  multi-task stream;
- non-positive, underflow-to-zero, and overflow-to-inf epsilons fail closed
  with `h14.norm-outside-envelope`.

Usage: test_h14_layernorm_epsilon.py [path-to-mil-hwxc]
"""
import re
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


def fp16_bits(val):
    return struct.unpack("<H", struct.pack("<e", float(val)))[0]


def layernorm_mil(shape, axes, eps_text):
    dims = ", ".join(str(d) for d in shape)
    ax_list = ", ".join(str(a) for a in axes)
    kind = f"tensor<fp16, [{dims}]>"
    return (
        'program(1.3)\n[buildInfo = dict<string, string>({})]\n{\n'
        f'  func main<ios18>({kind} x) {{\n'
        f'    tensor<int32, [{len(axes)}]> axes = const()[name = string("axes"), '
        f'val = tensor<int32, [{len(axes)}]>([{ax_list}])];\n'
        f'    {kind} y = layer_norm(x = x, axes = axes, epsilon = fp32({eps_text}))'
        '[name = string("y")];\n'
        '  } -> (y);\n}\n'
    )


def compile_mil(root, mil, name, fmt="anec"):
    model = root / f"{name}.mil"
    model.write_text(mil)
    out = root / f"{name}_{fmt}"
    res = subprocess.run(
        [str(COMPILER), "--mil", str(model), "--model-root", str(root),
         "--target", "H14", "--format", fmt, "--output", str(out)],
        capture_output=True, text=True, timeout=scaled_timeout(120), check=False)
    return res, out


def decode_anec_tasks(blob):
    # ANEC header: 0x1000 bytes; task_stream_bytes at offset 16 (uint64).
    stream_len = struct.unpack_from("<Q", blob, 16)[0]
    stream = blob[0x1000:0x1000 + stream_len]
    tasks = []
    off = 0
    while off < len(stream):
        words = (struct.unpack_from("<I", stream, off)[0] >> 16) & 0x7FF
        if words == 0:
            off = min(off + 16, len(stream))
            continue
        size = words * 4
        tasks.append(mint_oracles.decode_task(stream[off:off + size], "h14"))
        off = min((off + size + 15) & ~15, len(stream))
    return tasks, blob[0x1000 + ((stream_len + 0x3F) & ~0x3F):]


def task_reg_maps(decoded_tasks):
    maps = []
    for td in decoded_tasks:
        words = {}
        for block in td["blocks"].values():
            for addr, val in block["words"].items():
                words[addr] = val
        maps.append(words)
    return maps


def all_layernorm_templates():
    """Parse all 34 decoded LayerNorm geometries from H14NormTemplates.inc."""
    src = (ROOT / "plugins/H14/H14NormTemplates.inc").read_text()
    items = []
    for m in re.finditer(
        r"\{NormOperation::LayerNorm,\s*\{(\d+),\s*(\d+),\s*(\d+)\},\s*\{[^}]+\},\s*"
        r"(0x[0-9a-fA-F]+),\s*true,\s*NormConstants::\w+,\s*\w+,\s*std::size\(\w+\),\s*(\d+),",
        src,
    ):
        c, h, w = int(m.group(1)), int(m.group(2)), int(m.group(3))
        mask = int(m.group(4), 0)
        tasks = int(m.group(5))
        axes = [ax for ax in range(4) if (mask >> ax) & 1]
        items.append(((1, c, h, w), axes, tasks))
    assert len(items) == 34, f"expected 34 LayerNorm templates, found {len(items)}"
    return items


def check_one_diff(base_maps, new_maps, expected_word):
    assert len(base_maps) == len(new_maps)
    diffs = []
    for ti, (bm, nm) in enumerate(zip(base_maps, new_maps)):
        for addr in sorted(set(bm) | set(nm)):
            if bm.get(addr) != nm.get(addr):
                diffs.append((ti, addr, bm.get(addr), nm.get(addr)))
    assert len(diffs) == 1, f"expected exactly 1 changed register, got {diffs}"
    ti, addr, old, new = diffs[0]
    assert addr == "0x00908" and old == "0x3c0000a8" and new == expected_word, \
        f"unexpected delta: {(ti, addr, old, new)} vs {expected_word}"


def main():
    templates = all_layernorm_templates()
    checked = 0
    with tempfile.TemporaryDirectory(prefix="h14_ln_eps_") as tmp:
        root = Path(tmp)

        # 1. Sweep all 34 LayerNorm templates with 1e-6 and 1e-2 (anec + hwx)
        #    plus byte-exact 1e-5 baseline check.
        for idx, (shape, axes, task_count) in enumerate(templates):
            for fmt in ("anec", "hwx"):
                r_base, o_base = compile_mil(
                    root, layernorm_mil(shape, axes, "0.00001"), f"t{idx}_base", fmt)
                assert r_base.returncode == 0, f"{shape} {axes} base {fmt}: {r_base.stderr}"
                base_bytes = (o_base / f"program-0.{fmt}").read_bytes()
                if fmt == "anec":
                    base_tasks, base_const = decode_anec_tasks(base_bytes)
                else:
                    parsed = mint_oracles.parse_hwx(base_bytes, "h14")
                    base_tasks = parsed["task_descriptors"]
                    base_const = parsed["constant_section"]
                assert len(base_tasks) == task_count
                base_maps = task_reg_maps(base_tasks)

                # Different spelling of 1e-5 (still 0x00a8) must stay byte-identical.
                if idx == 0:
                    r_eq, o_eq = compile_mil(
                        root, layernorm_mil(shape, axes, "1e-5"), f"t{idx}_1e5", fmt)
                    assert r_eq.returncode == 0
                    assert (o_eq / f"program-0.{fmt}").read_bytes() == base_bytes

                eps_list = ("1e-6", "1e-4", "1e-3", "0.01", "0.25", "65504.0") if idx in (0, 8, 12) else ("1e-6", "0.01")
                for ei, eps_text in enumerate(eps_list):
                    bits = fp16_bits(eps_text)
                    expected = f"0x{0x3c000000 | bits:08x}"
                    r_eps, o_eps = compile_mil(
                        root, layernorm_mil(shape, axes, eps_text), f"t{idx}_e{ei}", fmt)
                    assert r_eps.returncode == 0, f"{shape} {axes} eps={eps_text} {fmt}: {r_eps.stderr}"
                    eps_bytes = (o_eps / f"program-0.{fmt}").read_bytes()
                    if fmt == "anec":
                        eps_tasks, eps_const = decode_anec_tasks(eps_bytes)
                        assert eps_const == base_const
                    else:
                        parsed = mint_oracles.parse_hwx(eps_bytes, "h14")
                        eps_tasks = parsed["task_descriptors"]
                        assert parsed["constant_section"] == base_const
                    check_one_diff(base_maps, task_reg_maps(eps_tasks), expected)
                    checked += 1

        # 2. Boundary refusals: non-positive, underflow-to-zero, overflow-to-inf.
        refusal_eps = (
            ("zero", "0.0"),
            ("negative", "-0.00001"),
            ("underflow_zero", "1e-12"),
            ("overflow_65520", "65520.0"),
            ("overflow_1e5", "100000.0"),
        )
        for label, eps_text in refusal_eps:
            res, _ = compile_mil(
                root, layernorm_mil((1, 64, 1, 1), [1], eps_text), f"refuse_{label}", "anec")
            assert res.returncode != 0, f"epsilon={eps_text} compiled unexpectedly"
            assert "h14.norm-outside-envelope" in (res.stdout + res.stderr), \
                f"epsilon={eps_text} wrong error: {res.stdout}{res.stderr}"

    print(f"H14 LayerNorm epsilon: PASS ({len(templates)} templates, {checked} artifact checks, {len(refusal_eps)} refusals)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""Generic {c,1,1} c%16==0 unary envelope across H14, H17, and H18.

Every single-task decoded unary op (abs, elu, exp, gelu, leaky_relu, relu,
rsqrt, sigmoid, silu, sqrt, tanh) carries a matching decoded c64/c512 pair
whose task streams differ only at the seven shape words: two channel counts,
four DMA word counts (c * 16 with low 6 flag bits preserved), and word[5]
(floor(c * 9 / 2048) on H14/H17, floor(c * 7 / 2048) on H18).

This test compiles every covered unary op on H14 (anec + hwx), H17 (hwx),
and H18 (hwx) across non-oracle channel counts up to the 16-bit channel
register cap (65520), verifies the exact seven-word diff and constant/kernel
table preservation against the c512 oracle, and pins the boundary refusals
(non-16-aligned channels, c > 65520, multi-task softplus, single-point gelu
approximations).

Usage: test_generic_unary.py [path-to-mil-hwxc]
"""
import hashlib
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

CHANNEL_WORD = 512
DMA_WORD = 512 * 16
ANEC_HEADER_BYTES = 0x1000
TILE_BYTES = 16384
CHANNEL_BYTES = 64

# All 11 single-task unary ops with matching decoded c64/c512 pairs.
UNARY_OPS = (
    ("abs", 'abs(x = x)'),
    ("elu", 'elu(x = x, alpha = fp32(1.0))'),
    ("exp", 'exp(x = x)'),
    ("gelu", 'gelu(x = x, mode = string("EXACT"))'),
    ("leaky_relu", 'leaky_relu(x = x, alpha = fp32(0.125))'),
    ("relu", 'relu(x = x)'),
    ("rsqrt", 'rsqrt(x = x, epsilon = fp32(1e-6))'),
    ("sigmoid", 'sigmoid(x = x)'),
    ("silu", 'silu(x = x)'),
    ("sqrt", 'sqrt(x = x)'),
    ("tanh", 'tanh(x = x)'),
)

GENERIC_CHANNELS = (16, 128, 384, 1024, 65520)


def descriptor_word(target, channels):
    numerator = 7 if target == "H18" else 9
    return channels * numerator // 2048


def unary_mil(expr, shape):
    dims = ", ".join(str(d) for d in shape)
    kind = f"tensor<fp16, [{dims}]>"
    return (
        'program(1.3)\n'
        '[buildInfo = dict<string, string>({})]\n'
        '{\n'
        f'  func main<ios18>({kind} x) {{\n'
        f'    {kind} y = {expr}[name = string("y")];\n'
        '  } -> (y);\n'
        '}\n'
    )


def compile_mil(root, target, mil, name, extra_args=()):
    path = root / f"{name}.mil"
    path.write_text(mil)
    output = root / name
    result = subprocess.run(
        [str(COMPILER), "--mil", str(path), "--model-root", str(root),
         "--target", target, "--output", str(output), *extra_args],
        capture_output=True, text=True, timeout=scaled_timeout(120), check=False)
    return result, output


def artifact_bytes(output, suffix):
    programs = sorted(output.glob(f"program-*.{suffix}"))
    assert len(programs) == 1, f"expected one .{suffix} program, got {len(programs)}"
    return programs[0].read_bytes()


def check_word_diffs(target, reference, generic, channels):
    problems = []
    if len(reference) != len(generic):
        return [f"stream length {len(generic)} != reference {len(reference)}"]
    desc_ref = descriptor_word(target, CHANNEL_WORD)
    desc_new = descriptor_word(target, channels)
    changed = 0
    for index, (old, new) in enumerate(zip(reference, generic)):
        if old == new:
            continue
        changed += 1
        if old == CHANNEL_WORD and new == channels:
            continue
        if (old & ~0x3F) == DMA_WORD and (new & ~0x3F) == channels * 16 and (old & 0x3F) == (new & 0x3F):
            continue
        if old == desc_ref and new == desc_new:
            continue
        problems.append(
            f"word[{index}]: {old:#010x} -> {new:#010x} is not a shape field")
    if changed == 0:
        problems.append("no shape words changed")
    return problems


def hwx_word_map(parsed):
    words = {}
    for descriptor in parsed["task_descriptors"]:
        for block in descriptor["blocks"].values():
            for offset, word in block["words"].items():
                words[offset] = int(word, 16)
    return words


def check_h14_anec(root):
    problems = []
    checked = 0
    for op_name, expr in UNARY_OPS:
        ref_res, ref_out = compile_mil(
            root, "H14", unary_mil(expr, (1, CHANNEL_WORD, 1, 1)),
            f"h14_{op_name}_c512")
        assert ref_res.returncode == 0, f"H14 {op_name} c512: {ref_res.stderr}"
        ref_blob = artifact_bytes(ref_out, "anec")
        ref_text_words = (len(ref_blob) - ANEC_HEADER_BYTES) // 4
        # Single-task ANEC layout: 16-byte zero prefix + task words, then
        # 64-byte-aligned constant section.
        task_words = (struct.unpack_from("<I", ref_blob, ANEC_HEADER_BYTES + 16)[0] >> 16) & 0x7FF
        task_bytes = 16 + task_words * 4
        stream_words = task_bytes // 4
        const_offset = ANEC_HEADER_BYTES + ((task_bytes + 0x3F) & ~0x3F)
        ref_stream = list(struct.unpack_from(f"<{stream_words}I", ref_blob, ANEC_HEADER_BYTES))
        ref_const = ref_blob[const_offset:]
        assert ref_text_words >= stream_words

        for channels in GENERIC_CHANNELS:
            res, out = compile_mil(
                root, "H14", unary_mil(expr, (1, channels, 1, 1)),
                f"h14_{op_name}_c{channels}")
            if res.returncode != 0:
                problems.append(f"H14 {op_name} c{channels}: refused: {res.stderr.strip()}")
                continue
            blob = artifact_bytes(out, "anec")
            if len(blob) != len(ref_blob):
                problems.append(f"H14 {op_name} c{channels}: size {len(blob)} != {len(ref_blob)}")
                continue
            stream = list(struct.unpack_from(f"<{stream_words}I", blob, ANEC_HEADER_BYTES))
            problems += [f"H14 {op_name} c{channels}: {p}"
                         for p in check_word_diffs("H14", ref_stream, stream, channels)]
            if blob[const_offset:] != ref_const:
                problems.append(f"H14 {op_name} c{channels}: constant section drifted")
            header = struct.unpack_from("<II", blob, 32)
            if header != (1, 1):
                problems.append(f"H14 {op_name} c{channels}: io counts {header}")
            want_tiles = -(-channels * CHANNEL_BYTES // TILE_BYTES)
            for channel in (4, 5):
                nchw = struct.unpack_from("<6Q", blob, 168 + 48 * channel)
                tiles = struct.unpack_from("<I", blob, 40 + 4 * channel)[0]
                if nchw != (1, channels, 1, 1, CHANNEL_BYTES, CHANNEL_BYTES):
                    problems.append(f"H14 {op_name} c{channels}: ch{channel} nchw {nchw}")
                if tiles != want_tiles:
                    problems.append(f"H14 {op_name} c{channels}: ch{channel} tiles {tiles} != {want_tiles}")
            checked += 1
    return problems, checked


def check_hwx_target(target, root):
    problems = []
    checked = 0
    # Sample representative channels across all 11 ops (including LUT ops with __KERN_0).
    sample_channels = (16, 128, 1024, 65520)
    extra = ("--format", "hwx") if target == "H14" else ()
    for op_name, expr in UNARY_OPS:
        ref_res, ref_out = compile_mil(
            root, target, unary_mil(expr, (1, CHANNEL_WORD, 1, 1)),
            f"{target}_{op_name}_c512", extra)
        assert ref_res.returncode == 0, f"{target} {op_name} c512: {ref_res.stderr}"
        ref_parsed = mint_oracles.parse_hwx(artifact_bytes(ref_out, "hwx"), target.lower())
        ref_words = hwx_word_map(ref_parsed)
        ref_const = ref_parsed["constant_section"]
        ref_kern = ref_parsed["kernel_section"]
        for channels in sample_channels:
            res, out = compile_mil(
                root, target, unary_mil(expr, (1, channels, 1, 1)),
                f"{target}_{op_name}_c{channels}", extra)
            if res.returncode != 0:
                problems.append(f"{target} {op_name} c{channels}: refused: {res.stderr.strip()}")
                continue
            parsed = mint_oracles.parse_hwx(artifact_bytes(out, "hwx"), target.lower())
            generic_words = hwx_word_map(parsed)
            offsets = sorted(set(ref_words) | set(generic_words))
            problems += [
                f"{target} {op_name} c{channels}: {p}"
                for p in check_word_diffs(
                    target,
                    [ref_words.get(o, 0) for o in offsets],
                    [generic_words.get(o, 0) for o in offsets],
                    channels)
            ]
            if (parsed["constant_section"] or {}).get("sha256") != (ref_const or {}).get("sha256"):
                problems.append(f"{target} {op_name} c{channels}: constant section sha differed")
            if (parsed["kernel_section"] or {}).get("size") != (ref_kern or {}).get("size") or \
               (parsed["kernel_section"] or {}).get("sha256") != (ref_kern or {}).get("sha256"):
                problems.append(
                    f"{target} {op_name} c{channels}: kernel table drifted "
                    f"({parsed['kernel_section']} vs {ref_kern})")
            tensors = parsed["tensor_descriptors"]
            channels_seen = [t.get("channels") for t in tensors]
            if channels_seen and any(v not in (channels, None) for v in channels_seen):
                problems.append(f"{target} {op_name} c{channels}: tensor channels {channels_seen}")
            checked += 1
    return problems, checked


def check_flattened_spatial(root):
    problems = []
    # [1, 64, 4, 4] flattens to {1024, 1, 1} across all targets.
    for target in ("H14", "H17", "H18"):
        extra = ("--format", "hwx") if target == "H14" else ()
        flat_res, flat_out = compile_mil(
            root, target, unary_mil('silu(x = x)', (1, 1024, 1, 1)),
            f"{target}_silu_flat1024", extra)
        sp_res, sp_out = compile_mil(
            root, target, unary_mil('silu(x = x)', (1, 64, 4, 4)),
            f"{target}_silu_spatial_64x4x4", extra)
        if flat_res.returncode != 0 or sp_res.returncode != 0:
            problems.append(f"{target} flattened spatial silu failed to compile")
            continue
        if hashlib.sha256(artifact_bytes(flat_out, "hwx")).hexdigest() != \
           hashlib.sha256(artifact_bytes(sp_out, "hwx")).hexdigest():
            problems.append(f"{target} silu [1,64,4,4] HWX differed from [1,1024,1,1]")
    return problems


def check_refusals(root):
    problems = []
    cases = [
        ("H14", unary_mil('silu(x = x)', (1, 17, 1, 1)), "silu c17 not divisible by 16"),
        ("H14", unary_mil('gelu(x = x, mode = string("EXACT"))', (1, 100, 1, 1)), "gelu c100 not divisible by 16"),
        ("H14", unary_mil('tanh(x = x)', (1, 37, 2, 1)), "tanh {37,2,1} flattens to 74"),
        ("H14", unary_mil('relu(x = x)', (1, 65536, 1, 1)), "relu c65536 exceeds 16-bit channel register"),
        ("H14", unary_mil('silu(x = x)', (1, 65536, 1, 1)), "silu c65536 exceeds 16-bit channel register"),
        ("H17", unary_mil('silu(x = x)', (1, 65536, 1, 1)), "H17 silu c65536 exceeds 16-bit channel register"),
        ("H18", unary_mil('silu(x = x)', (1, 65536, 1, 1)), "H18 silu c65536 exceeds 16-bit channel register"),
        ("H17", unary_mil('softplus(x = x)', (1, 128, 1, 1)), "H17 multi-task softplus c128"),
        ("H18", unary_mil('softplus(x = x)', (1, 128, 1, 1)), "H18 multi-task softplus c128"),
        ("H14", unary_mil('gelu(x = x, mode = string("SIGMOID_APPROXIMATION"))', (1, 128, 1, 1)),
         "H14 gelu sigmoid approx c128 lacks c64/c512 pair"),
        ("H14", unary_mil('gelu(x = x, mode = string("TANH_APPROXIMATION"))', (1, 128, 1, 1)),
         "H14 gelu tanh approx c128 lacks c64/c512 pair"),
        ("H18", unary_mil('gelu(x = x, mode = string("TANH_APPROXIMATION"))', (1, 128, 1, 1)),
         "H18 gelu tanh approx c128 lacks c64/c512 pair"),
    ]
    for index, (target, mil, label) in enumerate(cases):
        res, _ = compile_mil(root, target, mil, f"refuse_{target}_{index}")
        if res.returncode == 0:
            problems.append(f"{target}: {label} compiled unexpectedly")
        elif "outside-parity-envelope" not in res.stderr:
            problems.append(f"{target}: {label} wrong error: {res.stderr.strip()}")
    return problems, len(cases)


def main():
    bad = 0
    with tempfile.TemporaryDirectory(prefix="generic_unary_") as tmp:
        root = Path(tmp)
        h14_probs, h14_count = check_h14_anec(root)
        checks = [(f"H14 anec ({h14_count} cases)", h14_probs)]
        for target in ("H14", "H17", "H18"):
            probs, count = check_hwx_target(target, root)
            checks.append((f"{target} hwx ({count} cases)", probs))
        checks.append(("flattened spatial silu (3 targets)", check_flattened_spatial(root)))
        ref_probs, ref_count = check_refusals(root)
        checks.append((f"boundary refusals ({ref_count} cases)", ref_probs))
        for label, probs in checks:
            if probs:
                bad += 1
                print(f"FAIL {label}:")
                for p in probs:
                    print(f"  {p}")
            else:
                print(f"PASS {label}")
    print("generic unary: " + ("PASS" if not bad else "FAIL"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())

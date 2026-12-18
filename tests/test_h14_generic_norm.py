#!/usr/bin/env python3
"""H14 generic {c, 1, 1} LayerNorm and Softmax envelope tests.

Verifies the closed-form H14 normalization envelope covering {c, 1, 1} ->
{c, 1, 1} (keepDims=true, 16 <= c <= 16384, c % 16 == 0) for:
  - LayerNorm (axisMask 0x02, axes=[1])
  - LayerNorm (axisMask 0x0e, axes=[1, 2, 3])
  - Softmax   (axisMask 0x02, axis=1)

Checks:
  1. All 21 decoded {c, 1, 1} oracle templates (c in {64..4096}) stay
     register- and header-exact against the closed-form equations.
  2. Generic non-oracle widths (16..16384, including non-power-of-two and
     >4096 widths) compile cleanly to valid ANEC and HWX artifacts with
     exact task headers, registers, constant sections, and ANEC layouts.
  3. Arbitrary positive finite fp16 epsilon patching composes cleanly with
     generic LayerNorm (both axisMask 0x02 and 0x0e).
  4. Out-of-envelope shapes, alignments, axis masks, and epsilons fail
     closed with `h14.norm-outside-envelope`.

Usage: test_h14_generic_norm.py [path-to-mil-hwxc]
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


def l2_mask(units):
    pages = (units + 0x7FFF) // 0x8000
    return (1 << pages) - 1


def ceil_log2(value):
    shift = 0
    while (1 << shift) < value:
        shift += 1
    return shift


def fp32_bits(value):
    return struct.unpack("<I", struct.pack("<f", float(value)))[0]


def fp16_bits(value):
    return struct.unpack("<H", struct.pack("<e", float(value)))[0]


def layernorm_mil(shape, axes, eps_text="0.00001"):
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


def softmax_mil(shape, axis):
    dims = ", ".join(str(d) for d in shape)
    kind = f"tensor<fp16, [{dims}]>"
    return (
        'program(1.3)\n[buildInfo = dict<string, string>({})]\n{\n'
        f'  func main<ios18>({kind} x) {{\n'
        f'    int32 axis = const()[name = string("axis"), val = int32({axis})];\n'
        f'    {kind} y = softmax(x = x, axis = axis)[name = string("y")];\n'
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


def decode_anec(blob):
    task_count = struct.unpack_from("<I", blob, 0x00C)[0]
    stream_len = struct.unpack_from("<Q", blob, 0x010)[0]
    const_len = struct.unpack_from("<Q", blob, 0x018)[0]
    num_in = struct.unpack_from("<I", blob, 0x020)[0]
    num_out = struct.unpack_from("<I", blob, 0x024)[0]
    tiles = struct.unpack_from("<32I", blob, 0x028)
    out_layout = struct.unpack_from("<6Q", blob, 0x0A8 + 4 * 48)
    in_layout = struct.unpack_from("<6Q", blob, 0x0A8 + 5 * 48)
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
        "in_layout": in_layout,
        "out_layout": out_layout,
    }


def reg_map(td):
    words = {}
    for block in td["blocks"].values():
        for addr, val in block["words"].items():
            words[int(addr, 16)] = int(val, 16)
    return words


def verify_family(family, c, tasks, headers=None, const_bytes=None, eps_bits=0x00A8):
    udw = (c * 9) // 2048
    inv_c = fp32_bits(1.0 / float(c))
    r30 = max(4, min(9, ceil_log2(c)))
    maps = [reg_map(td) for td in tasks]

    if family == "ln_ax1":
        assert len(tasks) == 5, f"ln_ax1 c={c}: expected 5 tasks, got {len(tasks)}"
        m = l2_mask(c * 2 + 0x40)
        if headers is not None:
            assert headers[0][1] == udw and headers[0][6] == m
            assert headers[1][6] == m and headers[2][6] == m and headers[3][6] == m
            assert headers[4][1] == (c * 15) // 8192
        assert maps[0][0x00C] == c and maps[0][0x010] == c
        assert maps[0][0x508] == c * 2 + 0x40
        assert maps[0][0x510] == c * 16 + 0x20
        assert maps[0][0x514] == c * 16 and maps[0][0x518] == c * 16
        for ti in (1, 2, 3):
            assert maps[ti][0x000] == (0x10000 | c)
            assert maps[ti][0x014] == (0x10000 | c)
            assert maps[ti][0x030] == r30
        assert maps[1][0x90C] == inv_c and maps[2][0x90C] == inv_c
        assert maps[4][0x00C] == c and maps[4][0x010] == c
        assert maps[4][0x534] == c * 2 + 0x40
        eps_words = [m[0x908] for m in maps if 0x908 in m and (m[0x908] >> 16) == 0x3C00]
        assert eps_words == [0x3C000000 | eps_bits]
        if isinstance(const_bytes, bytes):
            assert len(const_bytes) == 16384 and const_bytes == bytes(16384)
        elif isinstance(const_bytes, dict):
            assert const_bytes["size"] == 16384 and const_bytes["nonzero_bytes"] == 0
    elif family == "ln_ax123":
        assert len(tasks) == 3, f"ln_ax123 c={c}: expected 3 tasks, got {len(tasks)}"
        m = l2_mask(c * 16 + 0x60)
        if headers is not None:
            assert headers[0][1] == (c * 15) // 8192 and headers[0][6] == m
            assert headers[1][6] == m
            assert headers[2][1] == udw
        assert maps[0][0x000] == ((c << 16) | 1) and maps[0][0x014] == ((c << 16) | 1)
        assert maps[0][0x90C] == inv_c
        assert maps[1][0x000] == ((c << 16) | 1) and maps[1][0x014] == ((c << 16) | 1)
        assert maps[1][0x02C] == c and maps[1][0x90C] == inv_c
        assert maps[2][0x00C] == c and maps[2][0x010] == c
        assert maps[2][0x510] == c * 16 + 0x20
        assert maps[2][0x514] == c * 16 and maps[2][0x518] == c * 16
        assert maps[2][0x534] == c * 16 + 0x60
        eps_words = [m[0x908] for m in maps if 0x908 in m and (m[0x908] >> 16) == 0x3C00]
        assert eps_words == [0x3C000000 | eps_bits]
        if isinstance(const_bytes, bytes):
            assert len(const_bytes) == 16384 and const_bytes == bytes(16384)
        elif isinstance(const_bytes, dict):
            assert const_bytes["size"] == 16384 and const_bytes["nonzero_bytes"] == 0
    elif family == "softmax_ax1":
        assert len(tasks) == 5, f"softmax_ax1 c={c}: expected 5 tasks, got {len(tasks)}"
        m_hi = l2_mask(c * 18 + 0x10)
        m_lo = l2_mask(c * 16)
        if headers is not None:
            assert headers[0][1] == udw and headers[0][6] == m_hi
            assert headers[1][1] == c // 2048 and headers[1][6] == m_hi
            assert headers[2][1] == (c * 3) // 4096 and headers[2][6] == m_lo
            assert headers[3][1] == c // 2048 and headers[3][6] == m_lo
            assert headers[4][1] == (c * 15) // 8192
        assert maps[0][0x00C] == c and maps[0][0x028] == ((c << 16) | 0x4001)
        assert maps[0][0x508] == c * 18 + 0x10
        assert maps[0][0x510] == c * 16 and maps[0][0x514] == c * 16 and maps[0][0x518] == c * 16
        assert maps[1][0x00C] == c and maps[1][0x010] == c
        assert maps[1][0x508] == c * 18 + 0x10 and maps[1][0x534] == c * 16 + 0x10
        assert maps[2][0x000] == (0x10000 | c) and maps[2][0x014] == (0x10000 | c)
        assert maps[2][0x508] == c * 16 + 0x10
        assert maps[3][0x00C] == c
        assert maps[4][0x00C] == c and maps[4][0x010] == c
        assert maps[4][0x534] == c * 16 + 0x10
        if isinstance(const_bytes, bytes):
            assert len(const_bytes) == 256 and any(const_bytes[:128]) and any(const_bytes[128:])
        elif isinstance(const_bytes, dict):
            assert const_bytes["size"] == 256
            assert const_bytes["prefix_128_nonzero_bytes"] > 0
            assert const_bytes["tail_after_128_nonzero_bytes"] > 0


def main():
    oracle_widths = (64, 128, 256, 512, 1024, 2048, 4096)
    generic_widths = (16, 32, 48, 96, 192, 384, 768, 1280, 1536, 3072, 6144, 8192, 12288, 16384)
    families = (
        ("ln_ax1", lambda c, eps="0.00001": layernorm_mil((1, c, 1, 1), [1], eps)),
        ("ln_ax123", lambda c, eps="0.00001": layernorm_mil((1, c, 1, 1), [1, 2, 3], eps)),
        ("softmax_ax1", lambda c, _eps="": softmax_mil((1, c, 1, 1), 1)),
    )

    checked_oracle = 0
    checked_generic = 0
    checked_eps = 0

    with tempfile.TemporaryDirectory(prefix="h14_generic_norm_") as tmp:
        root = Path(tmp)

        # 1. Verify all 21 oracle template widths still satisfy exact equations.
        for family, mil_fn in families:
            for c in oracle_widths:
                res, out = compile_mil(root, mil_fn(c), f"ora_{family}_{c}", "anec")
                assert res.returncode == 0, f"oracle {family} c={c}: {res.stderr}"
                info = decode_anec((out / "program-0.anec").read_bytes())
                verify_family(family, c, info["tasks"], info["headers"], info["const_bytes"])
                checked_oracle += 1

        # 2. Verify generic non-oracle widths in both ANEC and HWX.
        for family, mil_fn in families:
            for c in generic_widths:
                expected_layout = (1, c, 1, 1, 64, 64)
                expected_tiles = (c * 64 + 16383) // 16384
                for fmt in ("anec", "hwx"):
                    res, out = compile_mil(root, mil_fn(c), f"gen_{family}_{c}", fmt)
                    assert res.returncode == 0, f"generic {family} c={c} {fmt}: {res.stderr}"
                    blob = (out / f"program-0.{fmt}").read_bytes()
                    if fmt == "anec":
                        info = decode_anec(blob)
                        assert info["num_in"] == 1 and info["num_out"] == 1
                        assert info["in_layout"] == expected_layout
                        assert info["out_layout"] == expected_layout
                        assert info["tiles"][4] == expected_tiles
                        assert info["tiles"][5] == expected_tiles
                        verify_family(family, c, info["tasks"], info["headers"], info["const_bytes"])
                    else:
                        parsed = mint_oracles.parse_hwx(blob, "h14")
                        verify_family(family, c, parsed["task_descriptors"],
                                      const_bytes=parsed["constant_section"])
                    checked_generic += 1

        # 3. Arbitrary fp16 epsilon on generic LayerNorm shapes (both axis masks).
        for family, axes in (("ln_ax1", [1]), ("ln_ax123", [1, 2, 3])):
            for c in (768, 6144):
                for eps_text in ("1e-4", "1e-3", "0.01"):
                    bits = fp16_bits(eps_text)
                    for fmt in ("anec", "hwx"):
                        res, out = compile_mil(
                            root, layernorm_mil((1, c, 1, 1), axes, eps_text),
                            f"eps_{family}_{c}_{bits}", fmt)
                        assert res.returncode == 0, f"eps {family} c={c} {eps_text} {fmt}: {res.stderr}"
                        blob = (out / f"program-0.{fmt}").read_bytes()
                        if fmt == "anec":
                            info = decode_anec(blob)
                            verify_family(family, c, info["tasks"], info["headers"],
                                          info["const_bytes"], eps_bits=bits)
                        else:
                            parsed = mint_oracles.parse_hwx(blob, "h14")
                            verify_family(family, c, parsed["task_descriptors"],
                                          const_bytes=parsed["constant_section"], eps_bits=bits)
                        checked_eps += 1

        # 4. Fail-closed refusals.
        refusals = (
            ("ln_c8", layernorm_mil((1, 8, 1, 1), [1])),
            ("ln_c24", layernorm_mil((1, 24, 1, 1), [1])),
            ("ln_c16400", layernorm_mil((1, 16400, 1, 1), [1])),
            ("ln_c24576", layernorm_mil((1, 24576, 1, 1), [1, 2, 3])),
            ("ln_spatial", layernorm_mil((1, 96, 2, 1), [1])),
            ("ln_ax2", layernorm_mil((1, 96, 1, 1), [2])),
            ("ln_ax3", layernorm_mil((1, 96, 1, 1), [3])),
            ("sm_c8", softmax_mil((1, 8, 1, 1), 1)),
            ("sm_c24", softmax_mil((1, 24, 1, 1), 1)),
            ("sm_c16400", softmax_mil((1, 16400, 1, 1), 1)),
            ("sm_spatial", softmax_mil((1, 96, 2, 1), 1)),
            ("sm_ax2", softmax_mil((1, 96, 1, 1), 2)),
            ("sm_ax3", softmax_mil((1, 96, 1, 1), 3)),
            ("ln_eps_zero", layernorm_mil((1, 768, 1, 1), [1], "0.0")),
            ("ln_eps_neg", layernorm_mil((1, 768, 1, 1), [1, 2, 3], "-0.00001")),
            ("ln_eps_inf", layernorm_mil((1, 768, 1, 1), [1], "100000.0")),
        )
        for label, mil in refusals:
            res, _ = compile_mil(root, mil, f"refuse_{label}", "anec")
            assert res.returncode != 0, f"{label} compiled unexpectedly"
            assert "h14.norm-outside-envelope" in (res.stdout + res.stderr), \
                f"{label} wrong error: {res.stdout}{res.stderr}"

    print(
        f"H14 generic norm: PASS ({checked_oracle} oracle, {checked_generic} generic, "
        f"{checked_eps} epsilon, {len(refusals)} refusals)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

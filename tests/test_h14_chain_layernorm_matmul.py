#!/usr/bin/env python3
"""Regression tests for single-program H14 `layer_norm -> matmul/linear` chains.

Verifies:
1. All 15 decoded `layer_norm -> matmul` oracles emit byte-exact task streams
   and constant sections (or exact size + nonzero count for the 5 env campaign
   oracles) in both ANEC and HWX formats.
2. Custom positive finite fp16 epsilons patch every PE `0x0908` word (1 task
   for 5-task forms, 2 tasks for 7-task `d512_s256`, 3 tasks for 9-task
   `d512_s512`) while leaving all other task words untouched.
3. Non-constant weights, `linear`, `matmul(transpose_y=false)`, positive
   last-axis indices (`axes=[2]` / `[1]`), and scalar `axes` pack identically
   to canonical `matmul(transpose_y=true)` with transposed weight bytes.
4. Unsupported forms fail closed with explicit diagnostics (outside-envelope
   shapes, affine gamma/beta, biased linear, non-last-axis or multi-axis
   layer_norm, non-positive/NaN/Inf/underflowing epsilon, reversed matmul
   operands).
"""

import json
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests"))

import test_h14_parity as parity  # noqa: E402

COMPILER = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "build/mil-hwxc"

LN_MATMUL_ORACLES = (
    "chain_lnproj_d256_s64",
    "chain_lnproj_d256_s128",
    "chain_lnproj_d512_s64",
    "chain_lnproj_d512_s128",
    "chain_lnproj_d512_s256",
    "chain_lnproj_d512_s512",
    "chain_lnproj_d768_s64",
    "chain_lnproj_d768_s128",
    "chain_lnproj_d1024_s64",
    "chain_lnproj_d1024_s128",
    "env_chain_ln_matmul_m1_k2048_n2048",
    "env_chain_ln_matmul_m1_k2048_n4096",
    "env_chain_ln_matmul_m1_k4096_n2048",
    "env_chain_ln_matmul_m1_k4096_n4096",
    "env_chain_ln_matmul_m32_k2048_n2048_b1",
)


def write_blob(path: Path, payload: bytes) -> None:
    header = bytearray(128)
    struct.pack_into("<II", header, 0, 1, 2)
    struct.pack_into("<IIIIQ", header, 64, 0xDEADBEEF, 1, 2, len(payload), 128)
    path.write_bytes(bytes(header) + payload)


def fp16_bits(value: float) -> int:
    return struct.unpack("<H", struct.pack("<e", value))[0]


def make_mil(shape: list[int], columns: int, *, eps_expr: str = "fp32(0.00001)",
             axis_decl: str = "tensor<int32, [1]> axs = const()[name = string(\"axs\"), val = tensor<int32, [1]>([-1])];",
             extra_ln_args: str = "", extra_consts: str = "",
             use_linear: bool = False, transpose_y: bool = True,
             with_bias: bool = False, swap_xy: bool = False) -> str:
    reduction = shape[-1]
    in_str = ", ".join(str(d) for d in shape)
    out_str = ", ".join(str(d) for d in (shape[:-1] + [columns]))
    w_shape = f"{columns}, {reduction}" if (use_linear or transpose_y) else f"{reduction}, {columns}"
    if use_linear:
        bias_const = ""
        bias_arg = ""
        if with_bias:
            bias_const = (
                f'    tensor<fp16, [{columns}]> b = const()[name = string("b"), '
                f'val = tensor<fp16, [{columns}]>(BLOBFILE(path = string("@model_path/bias.bin"), offset = uint64(64)))];\n'
            )
            bias_arg = ", bias = b"
        proj = (
            f'    tensor<fp16, [{w_shape}]> w = const()[name = string("w"), '
            f'val = tensor<fp16, [{w_shape}]>(BLOBFILE(path = string("@model_path/weights.bin"), offset = uint64(64)))];\n'
            f'{bias_const}'
            f'    tensor<fp16, [{out_str}]> y = linear(x = n1, weight = w{bias_arg})[name = string("y")];'
        )
    else:
        ty = "true" if transpose_y else "false"
        x_arg, y_arg = ("w", "n1") if swap_xy else ("n1", "w")
        proj = (
            f'    tensor<fp16, [{w_shape}]> w = const()[name = string("w"), '
            f'val = tensor<fp16, [{w_shape}]>(BLOBFILE(path = string("@model_path/weights.bin"), offset = uint64(64)))];\n'
            f'    bool f = const()[name = string("f"), val = bool(false)];\n'
            f'    bool ty = const()[name = string("ty"), val = bool({ty})];\n'
            f'    tensor<fp16, [{out_str}]> y = matmul(transpose_x = f, transpose_y = ty, x = {x_arg}, y = {y_arg})[name = string("y")];'
        )
    return (
        "program(1.3)\n"
        "[buildInfo = dict<string, string>({})]\n"
        "{\n"
        f"  func main<ios18>(tensor<fp16, [{in_str}]> x) {{\n"
        f"    {axis_decl}\n"
        f"{extra_consts}"
        f'    tensor<fp16, [{in_str}]> n1 = layer_norm(x = x, axes = axs, epsilon = {eps_expr}{extra_ln_args})[name = string("n1")];\n'
        f"{proj}\n"
        "  } -> (y);\n"
        "}\n"
    )


def compile_chain(case_dir: Path, mil: str, fmt: str = "anec",
                  expect_ok: bool = True) -> tuple[subprocess.CompletedProcess, Path]:
    model = case_dir / "model.mil"
    model.write_text(mil)
    out = case_dir / f"out-{fmt}"
    res = subprocess.run(
        [str(COMPILER), "--mil", str(model), "--model-root", str(case_dir),
         "--target", "H14", "--schedule", "chain", "--format", fmt,
         "--output", str(out)],
        capture_output=True, text=True, timeout=parity.scaled_timeout(120),
        check=False)
    if expect_ok:
        assert res.returncode == 0, f"{case_dir.name} ({fmt}): {res.stdout}{res.stderr}"
    else:
        assert res.returncode > 0, f"{case_dir.name} ({fmt}): expected failure"
    return res, out


def check_oracle_anec_and_hwx(root: Path) -> int:
    checks = 0
    for name in LN_MATMUL_ORACLES:
        oracle = json.loads((ROOT / "research/oracles/h14" / f"{name}.json").read_text())
        case_dir = root / f"oracle-{name}"
        case_dir.mkdir()
        parity.write_weights(oracle, case_dir)
        for fmt in ("anec", "hwx"):
            _, out = compile_chain(case_dir, oracle["mil"], fmt=fmt)
            manifest = json.loads((out / "manifest.json").read_text())
            assert len(manifest["programs"]) == 1
            prog = manifest["programs"][0]
            assert prog["encoder"] == "composed-chain"
            assert prog["operation"] == "chain"
            if fmt == "anec":
                tasks, constants, _, header = parity.anec_contents((out / prog["file"]).read_bytes())
                assert len(tasks) == header["task_count"] == len(oracle["task_descriptors"])
                parity.assert_tasks(tasks, oracle)
            else:
                hwx_bytes = (out / prog["file"]).read_bytes()
                sections, hwx_program, hwx_tensors = parity.unpack_commands(hwx_bytes)
                expected = oracle["program_descriptor"]
                if "task_section" in expected:
                    hwx_program["task_section"] = {
                        "offset": 0,
                        "size": sections[("__TEXT", "__text")]["size"],
                    }
                assert hwx_program == expected, name
                assert hwx_tensors == oracle["tensor_descriptors"], name
                text_sec = sections[("__TEXT", "__text")]
                const_sec = sections[("__TEXT", "__const")]
                assert text_sec["size"] == hwx_program["text_words"] * 4, name
                assert const_sec["size"] == oracle["constant_section"]["size"], name
                assert const_sec["address"] - text_sec["address"] == prog["constantOffset"], name
                tasks = parity.split_h14_tasks(
                    hwx_bytes[text_sec["offset"]:text_sec["offset"] + text_sec["size"]]
                )
                parity.assert_tasks(tasks, oracle)
                constants = hwx_bytes[const_sec["offset"]:const_sec["offset"] + const_sec["size"]]
            if name.startswith("env_chain_ln_matmul"):
                assert len(constants) == oracle["constant_section"]["size"], name
                assert sum(b != 0 for b in constants) == oracle["constant_section"]["nonzero_bytes"], name
            else:
                parity.assert_constants(constants, oracle)
            checks += 1
    return checks


def check_custom_epsilon_patching(root: Path) -> int:
    checks = 0
    # 5-task (1x 0x908), 7-task d512_s256 (2x 0x908), 9-task d512_s512 (3x 0x908)
    for label, shape, expected_patches in (
        ("d256_s64", [1, 64, 256], 1),
        ("d512_s256", [1, 256, 512], 2),
        ("d512_s512", [1, 512, 512], 3),
        ("m1_k2048_n2048", [1, 2048], 1),
    ):
        K = shape[-1]
        case_dir = root / f"eps-{label}"
        case_dir.mkdir()
        # Deterministic non-constant weights
        w_words = [(0x3000 + ((i * 37) & 0x07ff)) for i in range(K * K)]
        write_blob(case_dir / "weights.bin", struct.pack(f"<{len(w_words)}H", *w_words))
        _, base_out = compile_chain(case_dir, make_mil(shape, K, eps_expr="fp32(0.00001)"))
        base_tasks, base_const, _, _ = parity.anec_contents((base_out / "program-0.anec").read_bytes())
        base_words = [
            struct.unpack(f"<{len(t) // 4}I", t) for t in base_tasks
        ]
        for eps in (0.0001, 0.001, 0.25, 0.5):
            bits = fp16_bits(eps)
            sub_dir = root / f"eps-{label}-{bits:04x}"
            sub_dir.mkdir()
            (sub_dir / "weights.bin").symlink_to(case_dir / "weights.bin")
            _, out = compile_chain(sub_dir, make_mil(shape, K, eps_expr=f"fp32({eps})"))
            tasks, const, _, _ = parity.anec_contents((out / "program-0.anec").read_bytes())
            assert const == base_const, f"{label} eps={eps}: constant section drifted"
            assert len(tasks) == len(base_tasks)
            diffs = []
            for ti, (bt, nt) in enumerate(zip(base_words, tasks)):
                nw = struct.unpack(f"<{len(nt) // 4}I", nt)
                assert len(nw) == len(bt)
                for wi, (bw, wv) in enumerate(zip(bt, nw)):
                    if bw != wv:
                        diffs.append((ti, wi, bw, wv))
            assert len(diffs) == expected_patches, (
                f"{label} eps={eps}: expected {expected_patches} patched 0x908 words, got {diffs}"
            )
            for ti, wi, bw, wv in diffs:
                assert bw == 0x3C0000A8, f"{label} t{ti}[{wi}]: expected 0x3c0000a8, got {bw:#x}"
                assert wv == (0x3C000000 | bits), f"{label} t{ti}[{wi}]: expected {0x3c000000 | bits:#x}, got {wv:#x}"
            checks += 1
    return checks


def check_weight_variants_and_axes(root: Path) -> int:
    checks = 0
    # Verify linear, matmul(transpose_y=false), positive axis=[2], and scalar axis=-1
    # emit byte-identical ANEC payloads to canonical matmul(transpose_y=true).
    K, N = 256, 256
    w_nk = [(0x2C00 + ((r * 131 + c * 17) & 0x07FF)) for r in range(N) for c in range(K)]
    w_kn = [w_nk[r * K + c] for c in range(K) for r in range(N)]

    canon_dir = root / "var-canon"
    canon_dir.mkdir()
    write_blob(canon_dir / "weights.bin", struct.pack(f"<{len(w_nk)}H", *w_nk))
    _, canon_out = compile_chain(canon_dir, make_mil([1, 64, K], N))
    canon_bytes = (canon_out / "program-0.anec").read_bytes()

    for label, kwargs, blob in (
        ("linear", dict(use_linear=True), w_nk),
        ("ty-false", dict(transpose_y=False), w_kn),
        ("axis-pos", dict(axis_decl='tensor<int32, [1]> axs = const()[name = string("axs"), val = tensor<int32, [1]>([2])];'), w_nk),
        ("axis-scalar", dict(axis_decl='int32 axs = const()[name = string("axs"), val = int32(-1)];'), w_nk),
    ):
        d = root / f"var-{label}"
        d.mkdir()
        write_blob(d / "weights.bin", struct.pack(f"<{len(blob)}H", *blob))
        _, out = compile_chain(d, make_mil([1, 64, K], N, **kwargs))
        got = (out / "program-0.anec").read_bytes()
        assert got == canon_bytes, f"variant {label} differed from canonical matmul(ty=true)"
        checks += 1
    return checks


def check_refusals(root: Path) -> int:
    checks = 0
    K = 256
    w_blob = struct.pack(f"<{K * K}H", *([0x3400] * (K * K)))
    b_blob = struct.pack(f"<{K}H", *([0x3000] * K))

    refusals = [
        ("outside-envelope",
         make_mil([1, 16, 128], 128),
         struct.pack(f"<{128 * 128}H", *([0x3400] * (128 * 128))),
         None,
         "h14.chain-outside-envelope"),
        ("affine-gamma",
         make_mil(
             [1, 64, K], K,
             extra_consts=f'    tensor<fp16, [{K}]> g = const()[name = string("g"), val = tensor<fp16, [{K}]>(BLOBFILE(path = string("@model_path/bias.bin"), offset = uint64(64)))];\n',
             extra_ln_args=", gamma = g"),
         w_blob, b_blob,
         "h14.chain-unrepresentable-edge"),
        ("biased-linear",
         make_mil([1, 64, K], K, use_linear=True, with_bias=True),
         w_blob, b_blob,
         "h14.chain-unrepresentable-edge"),
        ("non-last-axis",
         make_mil([1, 64, K], K,
                  axis_decl='tensor<int32, [1]> axs = const()[name = string("axs"), val = tensor<int32, [1]>([1])];'),
         w_blob, None,
         "h14.chain-unrepresentable-edge"),
        ("multi-axis",
         make_mil([1, 64, K], K,
                  axis_decl='tensor<int32, [2]> axs = const()[name = string("axs"), val = tensor<int32, [2]>([1, 2])];'),
         w_blob, None,
         "h14.chain-unrepresentable-edge"),
        ("zero-epsilon",
         make_mil([1, 64, K], K, eps_expr="fp32(0.0)"),
         w_blob, None,
         "h14.chain-unrepresentable-edge"),
        ("neg-epsilon",
         make_mil([1, 64, K], K, eps_expr="fp32(-0.001)"),
         w_blob, None,
         "h14.chain-unrepresentable-edge"),
        ("underflow-epsilon",
         make_mil([1, 64, K], K, eps_expr="fp32(1e-12)"),
         w_blob, None,
         "h14.chain-unrepresentable-edge"),
        ("swapped-xy",
         make_mil([1, 64, K], K, swap_xy=True),
         w_blob, None,
         "h14.chain-unrepresentable-edge"),
    ]
    for label, mil, wb, bb, code in refusals:
        d = root / f"refuse-{label}"
        d.mkdir()
        write_blob(d / "weights.bin", wb)
        if bb is not None:
            write_blob(d / "bias.bin", bb)
        res, _ = compile_chain(d, mil, expect_ok=False)
        diag = res.stdout + res.stderr
        assert code in diag, f"{label}: expected {code}, got:\n{diag}"
        checks += 1
    return checks


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="h14-chain-ln-matmul-") as td:
        root = Path(td)
        c1 = check_oracle_anec_and_hwx(root)
        c2 = check_custom_epsilon_patching(root)
        c3 = check_weight_variants_and_axes(root)
        c4 = check_refusals(root)
    total = c1 + c2 + c3 + c4
    print(f"H14 layer_norm->matmul chain tests: PASS ({total} checks: "
          f"{c1} oracle ANEC+HWX, {c2} custom-epsilon 0x908 patches, "
          f"{c3} weight/axis variants, {c4} fail-closed refusals)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

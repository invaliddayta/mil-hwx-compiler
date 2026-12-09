#!/usr/bin/env python3
"""H14 single-kernel ReLU fusion (--schedule chain) for conv and PE binary ops.

Verifies that `--schedule chain` folds a trailing `relu` into:
- all five one-task PE binary runtime ops (add, mul, maximum, minimum, sub)
  by setting PE register 0x900 clamp bit 0x20 and changing no other word;
- one-task convolution producers across 1x1, 3x3 same/valid, unbiased/biased,
  depthwise, grouped, and stride-2 forms by setting NE register 0xd04 clamp
  bit 0x00010000 and changing no other word;
and refuses unsupported producers (2-task broadcast binary, scalar binary,
abs, LUT unary, norm) and mismatched trailing relu shapes with
`h14.chain-unrepresentable-edge`.

Usage: test_h14_relu_fusion.py [path-to-mil-hwxc]
"""
import json
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research"))
import mint_conv_probes  # noqa: E402
import mint_oracles  # noqa: E402
from timeouts import scaled_timeout  # noqa: E402

COMPILER = Path(sys.argv[1] if len(sys.argv) > 1 else ROOT / "build/mil-hwxc").resolve()


def aligned_blob(payload):
    data = bytearray(128 + len(payload))
    struct.pack_into("<II", data, 0, 1, 2)
    struct.pack_into("<IIQQ", data, 64, 0xDEADBEEF, 1, len(payload), 128)
    data[128:] = payload
    return bytes(data)


def compile_mil(root, mil, name, schedule="per-op", fmt="anec"):
    model = root / f"{name}.mil"
    model.write_text(mil)
    output = root / f"{name}_{schedule}_{fmt}"
    res = subprocess.run(
        [str(COMPILER), "--mil", str(model), "--model-root", str(root),
         "--target", "H14", "--format", fmt, "--schedule", schedule,
         "--output", str(output)],
        capture_output=True, text=True, timeout=scaled_timeout(120), check=False)
    return res, output


def decode_anec_task0(anec_bytes):
    # ANEC header is 0x1000 bytes; task stream starts with 16-byte zero prefix.
    offset = 0x1000 + 16
    w0 = struct.unpack_from("<I", anec_bytes, offset)[0]
    words = (w0 >> 16) & 0x7FF
    task = anec_bytes[offset:offset + words * 4]
    return mint_oracles.decode_task(task, "h14"), anec_bytes[0x1000 + ((16 + words * 4 + 0x3F) & ~0x3F):]


def reg_map(decoded_task):
    words = {}
    for block in decoded_task["blocks"].values():
        for addr, val in block["words"].items():
            words[addr] = val
    return words


def hwx_reg_map(hwx_bytes):
    parsed = mint_oracles.parse_hwx(hwx_bytes, "h14")
    assert len(parsed["task_descriptors"]) == 1
    return reg_map(parsed["task_descriptors"][0]), parsed["constant_section"]


def binary_mil(op, c, fused):
    kind = f"tensor<fp16, [1, {c}, 1, 1]>"
    body = [f'    {kind} a = {op}(x = x, y = y)[name = string("a")];']
    ret = "a"
    if fused:
        body.append(f'    {kind} y_out = relu(x = a)[name = string("y_out")];')
        ret = "y_out"
    return (
        'program(1.3)\n[buildInfo = dict<string, string>({})]\n{\n'
        f'  func main<ios18>({kind} x, {kind} y) {{\n'
        + "\n".join(body) + f'\n  }} -> ({ret});\n}}\n'
    )


def conv_mil(cin, cout, h, w, kh, stride, groups, pad_type, bias, fused):
    if pad_type == "same":
        oh = (h + stride - 1) // stride
        ow = (w + stride - 1) // stride
    else:
        oh = (h - kh) // stride + 1
        ow = (w - kh) // stride + 1
    in_t = f"tensor<fp16, [1, {cin}, {h}, {w}]>"
    out_t = f"tensor<fp16, [1, {cout}, {oh}, {ow}]>"
    w_t = f"tensor<fp16, [{cout}, {cin // groups}, {kh}, {kh}]>"
    lines = [
        f'    {w_t} weight = const()[name = string("weight"), val = {w_t}(BLOBFILE(path = string("@model_path/w.bin"), offset = uint64(64)))];',
        f'    string pt = const()[name = string("pt"), val = string("{pad_type}")];',
        f'    tensor<int32, [2]> st = const()[name = string("st"), val = tensor<int32, [2]>([{stride}, {stride}])];',
        '    tensor<int32, [2]> dl = const()[name = string("dl"), val = tensor<int32, [2]>([1, 1])];',
        '    tensor<int32, [4]> pd = const()[name = string("pd"), val = tensor<int32, [4]>([0, 0, 0, 0])];',
        f'    int32 gr = const()[name = string("gr"), val = int32({groups})];',
    ]
    args = "x = x, weight = weight, strides = st, pad_type = pt, pad = pd, dilations = dl, groups = gr"
    if bias:
        b_t = f"tensor<fp16, [{cout}]>"
        lines.append(
            f'    {b_t} bias = const()[name = string("bias"), val = {b_t}(BLOBFILE(path = string("@model_path/b.bin"), offset = uint64(64)))];'
        )
        args += ", bias = bias"
    lines.append(f'    {out_t} c = conv({args})[name = string("c")];')
    ret = "c"
    if fused:
        lines.append(f'    {out_t} y = relu(x = c)[name = string("y")];')
        ret = "y"
    return (
        'program(1.3)\n[buildInfo = dict<string, string>({})]\n{\n'
        f'  func main<ios18>({in_t} x) {{\n'
        + "\n".join(lines) + f'\n  }} -> ({ret});\n}}\n'
    )


def check_binary_relu(root):
    cases = (
        ("add", "0x00080000", "0x00080020"),
        ("mul", "0x00080004", "0x00080024"),
        ("maximum", "0x00080008", "0x00080028"),
        ("minimum", "0x0008000c", "0x0008002c"),
        ("sub", "0x000c0000", "0x000c0020"),
    )
    checked = 0
    for op, before_hex, after_hex in cases:
        for fmt in ("anec", "hwx"):
            r0, o0 = compile_mil(root, binary_mil(op, 512, False), f"bin_{op}_base", "per-op", fmt)
            r1, o1 = compile_mil(root, binary_mil(op, 512, True), f"bin_{op}_fused", "chain", fmt)
            assert r0.returncode == 0, f"{op} base {fmt}: {r0.stderr}"
            assert r1.returncode == 0, f"{op} fused {fmt}: {r1.stderr}"
            manifest = json.loads((o1 / "manifest.json").read_text())
            assert manifest["schedule"] == "chain"
            assert manifest["programs"][0]["encoder"] == "composed-chain"
            assert manifest["programs"][0]["fused"] == ["y_out"]
            assert manifest["programs"][0]["taskDescriptors"] == 1
            b0 = (o0 / f"program-0.{fmt}").read_bytes()
            b1 = (o1 / f"program-0.{fmt}").read_bytes()
            if fmt == "anec":
                d0, c0 = decode_anec_task0(b0)
                d1, c1 = decode_anec_task0(b1)
                w0, w1 = reg_map(d0), reg_map(d1)
                assert c0 == c1, f"{op} anec constants changed"
            else:
                w0, c0 = hwx_reg_map(b0)
                w1, c1 = hwx_reg_map(b1)
                assert c0 == c1, f"{op} hwx constants changed"
            diffs = {k: (w0.get(k), w1.get(k)) for k in set(w0) | set(w1) if w0.get(k) != w1.get(k)}
            assert diffs == {"0x00900": (before_hex, after_hex)}, f"{op} {fmt}: {diffs}"
            checked += 1
    return checked


def check_conv_relu(root):
    # Cover 1x1 unbiased/biased, 3x3 same/valid, depthwise, grouped, and stride-2.
    cases = (
        ("k1_unbiased", 64, 64, 16, 16, 1, 1, 1, "same", False, "0x00101c00", "0x00111c00"),
        ("k1_biased", 64, 128, 16, 16, 1, 1, 1, "same", True, "0x00101c10", "0x00111c10"),
        ("k3_same_biased", 64, 64, 16, 16, 3, 1, 1, "same", True, "0x00101c10", "0x00111c10"),
        ("k3_valid_unbiased", 64, 64, 16, 16, 3, 1, 1, "valid", False, "0x00101c00", "0x00111c00"),
        ("k3_dw_biased", 64, 64, 16, 16, 3, 1, 64, "same", True, "0x00101c10", "0x00111c10"),
        ("k1_g4_biased", 64, 64, 16, 16, 1, 1, 4, "same", True, "0x00101c10", "0x00111c10"),
        ("k1_s2_unbiased", 64, 64, 16, 16, 1, 2, 1, "same", False, "0x00101c00", "0x00111c00"),
    )
    checked = 0
    for label, cin, cout, h, w, kh, stride, groups, pt, bias, before_hex, after_hex in cases:
        cdir = root / f"conv_{label}"
        cdir.mkdir()
        w_count = cout * (cin // groups) * kh * kh
        if stride > 1:
            (cdir / "w.bin").write_bytes(
                mint_oracles.oracle_blob(mint_conv_probes.known_weights(w_count)))
        else:
            (cdir / "w.bin").write_bytes(
                aligned_blob(struct.pack("<H", 0x3800) * w_count))
        if bias:
            (cdir / "b.bin").write_bytes(aligned_blob(struct.pack("<H", 0x3400) * cout))
        for fmt in ("anec", "hwx"):
            r0, o0 = compile_mil(cdir, conv_mil(cin, cout, h, w, kh, stride, groups, pt, bias, False),
                                 "base", "per-op", fmt)
            r1, o1 = compile_mil(cdir, conv_mil(cin, cout, h, w, kh, stride, groups, pt, bias, True),
                                 "fused", "chain", fmt)
            assert r0.returncode == 0, f"{label} base {fmt}: {r0.stderr}"
            assert r1.returncode == 0, f"{label} fused {fmt}: {r1.stderr}"
            manifest = json.loads((o1 / "manifest.json").read_text())
            assert manifest["schedule"] == "chain"
            assert manifest["programs"][0]["encoder"] == "composed-chain"
            assert manifest["programs"][0]["fused"] == ["y"]
            assert manifest["programs"][0]["taskDescriptors"] == 1
            b0 = (o0 / f"program-0.{fmt}").read_bytes()
            b1 = (o1 / f"program-0.{fmt}").read_bytes()
            if fmt == "anec":
                d0, c0 = decode_anec_task0(b0)
                d1, c1 = decode_anec_task0(b1)
                w0, w1 = reg_map(d0), reg_map(d1)
                assert c0 == c1, f"{label} anec constants changed"
            else:
                w0, c0 = hwx_reg_map(b0)
                w1, c1 = hwx_reg_map(b1)
                assert c0 == c1, f"{label} hwx constants changed"
            diffs = {k: (w0.get(k), w1.get(k)) for k in set(w0) | set(w1) if w0.get(k) != w1.get(k)}
            assert diffs == {"0x00d04": (before_hex, after_hex)}, f"{label} {fmt}: {diffs}"
            checked += 1
    return checked


def check_refusals(root):
    rdir = root / "refusals"
    rdir.mkdir()
    cases = {
        "broadcast_add_relu": (
            'program(1.3)\n[buildInfo = dict<string, string>({})]\n{\n'
            '  func main<ios18>(tensor<fp16, [1, 64, 16, 16]> x, tensor<fp16, [1, 64, 1, 1]> b) {\n'
            '    tensor<fp16, [1, 64, 16, 16]> a = add(x = x, y = b)[name = string("a")];\n'
            '    tensor<fp16, [1, 64, 16, 16]> y = relu(x = a)[name = string("y")];\n'
            '  } -> (y);\n}\n',
            "h14.chain-unrepresentable-edge",
        ),
        "scalar_add_relu": (
            'program(1.3)\n[buildInfo = dict<string, string>({})]\n{\n'
            '  func main<ios18>(tensor<fp16, [1, 512, 1, 1]> x) {\n'
            '    fp16 half = const()[name = string("half"), val = fp16(0.5)];\n'
            '    tensor<fp16, [1, 512, 1, 1]> a = add(x = x, y = half)[name = string("a")];\n'
            '    tensor<fp16, [1, 512, 1, 1]> y = relu(x = a)[name = string("y")];\n'
            '  } -> (y);\n}\n',
            "h14.chain-unrepresentable-edge",
        ),
        "abs_relu": (
            'program(1.3)\n[buildInfo = dict<string, string>({})]\n{\n'
            '  func main<ios18>(tensor<fp16, [1, 512, 1, 1]> x) {\n'
            '    tensor<fp16, [1, 512, 1, 1]> a = abs(x = x)[name = string("a")];\n'
            '    tensor<fp16, [1, 512, 1, 1]> y = relu(x = a)[name = string("y")];\n'
            '  } -> (y);\n}\n',
            "h14.chain-unrepresentable-edge",
        ),
        "silu_relu": (
            'program(1.3)\n[buildInfo = dict<string, string>({})]\n{\n'
            '  func main<ios18>(tensor<fp16, [1, 512, 1, 1]> x) {\n'
            '    tensor<fp16, [1, 512, 1, 1]> a = silu(x = x)[name = string("a")];\n'
            '    tensor<fp16, [1, 512, 1, 1]> y = relu(x = a)[name = string("y")];\n'
            '  } -> (y);\n}\n',
            "h14.chain-unrepresentable-edge",
        ),
        "softmax_relu": (
            'program(1.3)\n[buildInfo = dict<string, string>({})]\n{\n'
            '  func main<ios18>(tensor<fp16, [1, 512, 1, 1]> x) {\n'
            '    int32 ax = const()[name = string("ax"), val = int32(1)];\n'
            '    tensor<fp16, [1, 512, 1, 1]> a = softmax(x = x, axis = ax)[name = string("a")];\n'
            '    tensor<fp16, [1, 512, 1, 1]> y = relu(x = a)[name = string("y")];\n'
            '  } -> (y);\n}\n',
            "h14.chain-unrepresentable-edge",
        ),
        "wrong_shape_relu": (
            'program(1.3)\n[buildInfo = dict<string, string>({})]\n{\n'
            '  func main<ios18>(tensor<fp16, [1, 512, 1, 1]> x, tensor<fp16, [1, 512, 1, 1]> y) {\n'
            '    tensor<fp16, [1, 512, 1, 1]> a = add(x = x, y = y)[name = string("a")];\n'
            '    tensor<fp16, [1, 256, 1, 1]> z = relu(x = a)[name = string("z")];\n'
            '  } -> (z);\n}\n',
            "ane.verify.relu-type",
        ),
        "binary_silu_consumer": (
            'program(1.3)\n[buildInfo = dict<string, string>({})]\n{\n'
            '  func main<ios18>(tensor<fp16, [1, 512, 1, 1]> x, tensor<fp16, [1, 512, 1, 1]> y) {\n'
            '    tensor<fp16, [1, 512, 1, 1]> a = add(x = x, y = y)[name = string("a")];\n'
            '    tensor<fp16, [1, 512, 1, 1]> z = silu(x = a)[name = string("z")];\n'
            '  } -> (z);\n}\n',
            "h14.chain-unrepresentable-edge",
        ),
    }
    for label, (mil, expected_code) in cases.items():
        res, _ = compile_mil(rdir, mil, label, "chain", "anec")
        assert res.returncode != 0, f"{label} compiled unexpectedly"
        assert expected_code in (res.stdout + res.stderr), \
            f"{label} wrong error: {res.stdout}{res.stderr}"
    return len(cases)


def main():
    with tempfile.TemporaryDirectory(prefix="h14_relu_fusion_") as tmp:
        root = Path(tmp)
        n_bin = check_binary_relu(root)
        n_conv = check_conv_relu(root)
        n_ref = check_refusals(root)
    print(f"H14 ReLU fusion: PASS ({n_bin} binary+relu, {n_conv} conv+relu, {n_ref} refusals)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

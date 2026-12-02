#!/usr/bin/env python3
import json
import math
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import h13_reference
import h13_run_linux
from timeouts import scaled_timeout

COMPILER = Path(sys.argv[1] if len(sys.argv) > 1 else ROOT / "build/mil-hwxc").resolve()


def fp16(values):
    return b"".join(struct.pack("<e", value) for value in values)


def values(data):
    return list(struct.unpack(f"<{len(data) // 2}e", data))


def blob(payload):
    result = bytearray(128 + len(payload))
    struct.pack_into("<IIQQ", result, 64, 0xDEADBEEF, 1, len(payload), 128)
    result[128:] = payload
    return result


def test_fp16_rounding_and_ops():
    mil = """program(1.3)
[buildInfo = dict<string, string>({})]
{
  func main<ios18>(tensor<fp16, [2]> x) {
    tensor<fp16, [2]> c = const()[name = string("c"), val = tensor<fp16, [2]>([fp16(0.00048828125), fp16(-2.0)])];
    tensor<fp16, [2]> a = add(x = x, y = c)[name = string("add")];
    tensor<fp16, [2]> b = relu(x = a)[name = string("relu")];
    tensor<fp16, [2]> y = clip(x = b, alpha = fp32(0.0), beta = fp32(1.0))[name = string("clip")];
  } -> (y);
}
"""
    output = h13_reference.evaluate(mil, Path("."), {"x": fp16([1.0, 1.0])})
    assert output == {"y": fp16([1.0, 0.0])}
    assert h13_reference.fp16(65520.0) == math.inf
    with tempfile.TemporaryDirectory(prefix="h13-reference-cli-") as directory:
        root = Path(directory)
        source, input_path, output_path = root / "model.mil", root / "x.fp16", root / "y.fp16"
        source.write_text(mil)
        input_path.write_bytes(fp16([1.0, 1.0]))
        run = subprocess.run([
            sys.executable, str(ROOT / "tools/h13_reference.py"), str(source),
            "--model-root", str(root), "--input", f"x={input_path}",
            "--output", f"y={output_path}",
        ], capture_output=True, text=True, timeout=scaled_timeout(15), check=False)
        assert run.returncode == 0, run.stdout + run.stderr
        assert output_path.read_bytes() == fp16([1.0, 0.0])


def test_h13_mul_zero_sign():
    mil = """program(1.3)
[buildInfo = dict<string, string>({})]
{
  func main<ios18>(tensor<fp16, [2]> x, tensor<fp16, [2]> z) {
    tensor<fp16, [2]> y = mul(x = x, y = z)[name = string("mul")];
  } -> (y);
}
"""
    output = h13_reference.evaluate(
        mil, Path("."), {"x": fp16([0.0, 2.0]), "z": fp16([-1.0, -1.0])})
    assert output["y"] == fp16([0.0, -2.0])


def test_h13_maximum_minimum_relu_zero_sign():
    # Measured on the 13-inch M1 (receipts/2026-12-02-h13-signed-zero): maximum,
    # minimum and relu never return -0; every zero result is +0, subnormals stay.
    x = [-0.0, 0.0, -0.0, -1.0, 1.0, -2 ** -24, 2 ** -24]
    z = [0.0, -0.0, -0.0, -0.0, -0.0, 0.0, -0.0]
    for op, expected in (("maximum", [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 2 ** -24]),
                         ("minimum", [0.0, 0.0, 0.0, -1.0, 0.0, -2 ** -24, 0.0])):
        mil = f"""program(1.3)
[buildInfo = dict<string, string>({{}})]
{{
  func main<ios18>(tensor<fp16, [7]> x, tensor<fp16, [7]> z) {{
    tensor<fp16, [7]> y = {op}(x = x, y = z)[name = string("op")];
  }} -> (y);
}}
"""
        output = h13_reference.evaluate(mil, Path("."), {"x": fp16(x), "z": fp16(z)})
        assert output["y"] == fp16(expected), (op, values(output["y"]))
    mil = """program(1.3)
[buildInfo = dict<string, string>({})]
{
  func main<ios18>(tensor<fp16, [3]> x) {
    tensor<fp16, [3]> y = relu(x = x)[name = string("relu")];
  } -> (y);
}
"""
    output = h13_reference.evaluate(mil, Path("."), {"x": fp16([-0.0, -1.0, 2.0])})
    assert output["y"] == fp16([0.0, 0.0, 2.0])


def test_blob_matmul_transposes():
    mil = """program(1.3)
[buildInfo = dict<string, string>({})]
{
  func main<ios18>(tensor<fp16, [3, 2]> x) {
    bool f = const()[name = string("f"), val = bool(false)];
    bool t = const()[name = string("t"), val = bool(true)];
    tensor<fp16, [4, 3]> w = const()[name = string("w"), val = tensor<fp16, [4, 3]>(BLOBFILE(path = string("@model_path/w.bin"), offset = uint64(64)))];
    tensor<fp16, [2, 4]> y = matmul(x = x, y = w, transpose_x = t, transpose_y = t)[name = string("mm")];
  } -> (y);
}
"""
    with tempfile.TemporaryDirectory(prefix="h13-reference-matmul-") as directory:
        root = Path(directory)
        root.joinpath("w.bin").write_bytes(blob(fp16([
            1, 0, 0,
            0, 1, 0,
            0, 0, 1,
            1, 1, 1,
        ])))
        output = h13_reference.evaluate(
            mil, root, {"x": fp16([1, 4, 2, 5, 3, 6])})
    assert values(output["y"]) == [1, 2, 3, 6, 4, 5, 6, 15]


def test_shape_ops_linear_and_binary_ops():
    mil = """program(1.3)
[buildInfo = dict<string, string>({})]
{
  func main<ios18>(tensor<fp16, [1, 2]> x) {
    tensor<fp16, [2, 2]> w = const()[name = string("w"), val = tensor<fp16, [2, 2]>([fp16(1), fp16(2), fp16(3), fp16(4)])];
    tensor<fp16, [2]> bias = const()[name = string("bias"), val = tensor<fp16, [2]>([fp16(1), fp16(-1)])];
    tensor<fp16, [1, 2]> a = linear(x = x, weight = w, bias = bias)[name = string("linear")];
    tensor<fp16, [1, 2]> b = sub(x = a, y = bias)[name = string("sub")];
    tensor<fp16, [1, 2]> c = real_div(x = b, y = tensor<fp16, [2]>([fp16(2), fp16(4)]))[name = string("div")];
    tensor<fp16, [1, 2]> d = maximum(x = c, y = tensor<fp16, [2]>([fp16(2), fp16(2)]))[name = string("max")];
    tensor<fp16, [1, 2]> e = minimum(x = d, y = tensor<fp16, [2]>([fp16(4), fp16(4)]))[name = string("min")];
    tensor<fp16, [1, 2]> f = mul(x = e, y = tensor<fp16, [2]>([fp16(2), fp16(2)]))[name = string("mul")];
    tensor<int32, [1]> shape = const()[name = string("shape"), val = tensor<int32, [1]>([2])];
    tensor<fp16, [2]> r = reshape(x = f, shape = shape)[name = string("reshape")];
    tensor<int32, [1]> axes = const()[name = string("axes"), val = tensor<int32, [1]>([0])];
    tensor<fp16, [1, 2]> expanded = expand_dims(x = r, axes = axes)[name = string("expand")];
    tensor<fp16, [2]> y = squeeze(x = expanded)[name = string("squeeze")];
  } -> (y);
}
"""
    output = h13_reference.evaluate(mil, Path("."), {"x": fp16([1, 2])})
    assert values(output["y"]) == [5, 5.5]


def test_chunked_accumulation_difference_bound():
    lhs = [1.0] * 1024
    rhs = [0.001] * 512 + [0.0005] * 512
    single = h13_reference.dot_fp32(lhs, rhs)
    chunked = h13_reference.add_fp16(
        h13_reference.dot_fp32(lhs[:512], rhs[:512]),
        h13_reference.dot_fp32(lhs[512:], rhs[512:]))
    assert single != chunked
    assert h13_run_linux.chunked_close(single, chunked)


def mlp_source():
    return """program(1.3)
[buildInfo = dict<string, string>({})]
{
  func main<ios18>(tensor<fp16, [1, 256]> x) {
    tensor<fp16, [512, 256]> w1 = const()[name = string("w1"), val = tensor<fp16, [512, 256]>(BLOBFILE(path = string("@model_path/mlp-w1.bin"), offset = uint64(64)))];
    tensor<fp16, [512]> b1 = const()[name = string("b1"), val = tensor<fp16, [512]>(BLOBFILE(path = string("@model_path/mlp-b1.bin"), offset = uint64(64)))];
    tensor<fp16, [1, 512]> h0 = linear(x = x, weight = w1, bias = b1)[name = string("layer1")];
    tensor<fp16, [1, 512]> h = relu(x = h0)[name = string("activation")];
    tensor<fp16, [64, 512]> w2 = const()[name = string("w2"), val = tensor<fp16, [64, 512]>(BLOBFILE(path = string("@model_path/mlp-w2.bin"), offset = uint64(64)))];
    tensor<fp16, [64]> b2 = const()[name = string("b2"), val = tensor<fp16, [64]>(BLOBFILE(path = string("@model_path/mlp-b2.bin"), offset = uint64(64)))];
    tensor<fp16, [1, 64]> y = linear(x = h, weight = w2, bias = b2)[name = string("layer2")];
  } -> (y);
}
"""

def test_intermediate_physical_buffer_composition():
    tensors = {"h": {"shape": [512], "logicalBytes": 1024, "role": "intermediate"}}
    binding = {
        "name": "h", "dtype": "float16", "shape": [512],
        "logicalBytes": 1024, "allocationBytes": 32768, "index": 5,
        "nchw": [1, 512, 1, 1, 64, 64],
        "slice": {"tensor": "h", "elementOffset": 0, "elementCount": 512,
                  "physicalElements": 512},
    }
    regions = []
    for chunk in range(8):
        data = bytearray(16384)
        for element in range(64):
            struct.pack_into("<H", data, element * 64, chunk * 64 + element)
        producer = {
            "name": "h", "dtype": "float16", "shape": [64],
            "logicalBytes": 128, "allocationBytes": 16384, "index": 4,
            "nchw": [1, 256, 1, 1, 64, 64],
            "slice": {"tensor": "h", "elementOffset": chunk * 64,
                      "elementCount": 64, "physicalElements": 256},
        }
        regions.append((producer, bytes(data)))
    result = h13_run_linux._intermediate_buffer(binding, tensors, regions)
    assert len(result) == 32768
    assert [struct.unpack_from("<H", result, index * 64)[0] for index in range(512)] == list(range(512))


def test_linux_runner_dry_run():
    with tempfile.TemporaryDirectory(prefix="h13-linux-runner-") as directory:
        root = Path(directory)
        mil = root / "h13-mlp.mil"
        package = root / "package"
        mil.write_text(mlp_source())
        for name, count in (("mlp-w1.bin", 512 * 256),
                            ("mlp-b1.bin", 512),
                            ("mlp-w2.bin", 64 * 512),
                            ("mlp-b2.bin", 64)):
            root.joinpath(name).write_bytes(blob(bytes(count * 2)))
        compiled = subprocess.run([
            str(COMPILER), "--mil", str(mil), "--model-root", str(root),
            "--target", "H13", "--output", str(package),
        ], capture_output=True, text=True, timeout=scaled_timeout(30), check=False)
        assert compiled.returncode == 0, compiled.stdout + compiled.stderr
        input_path = root / "input.fp16"
        output_path = root / "output.fp16"
        input_path.write_bytes(bytes(256 * 2))
        command = [
            sys.executable, str(ROOT / "tools/h13_run_linux.py"), str(package),
            "--mil", str(mil), "--model-root", str(root),
            "--input", f"x={input_path}", "--output", f"y={output_path}",
            "--dry-run",
        ]
        run = subprocess.run(command, capture_output=True, text=True,
                             timeout=scaled_timeout(30), check=False)
        assert run.returncode == 0, run.stdout + run.stderr
        plan = json.loads(run.stdout)
        manifest = json.loads(package.joinpath("manifest.json").read_text())
        assert plan["schema"] == "mil-hwxc.h13-linux-plan.v1"
        assert plan["deviceCalls"] is False
        assert [program["index"] for program in plan["programs"]] == manifest["dispatchPlan"]
        assert plan["referenceOutputs"] == {"y": 128}
        assert not output_path.exists()
        manifest["dispatchPlan"] = [0] * len(manifest["programs"])
        package.joinpath("manifest.json").write_text(json.dumps(manifest))
        rejected = subprocess.run(command, capture_output=True, text=True,
                                  timeout=scaled_timeout(30), check=False)
        assert rejected.returncode == 1
        assert "dispatchPlan must contain every program index exactly once" in rejected.stderr
        assert not output_path.exists()


def test_exact_fp16_values():
    h13_run_linux.compare_fp16(fp16([0.0, -0.0, 1.0]), fp16([-0.0, 0.0, 1.0]))
    for actual, expected in (([2 ** -24], [0.0]), ([1.0009765625], [1.0]),
                             ([float('nan')], [float('nan')])):
        try:
            h13_run_linux.compare_fp16(fp16(actual), fp16(expected))
        except ValueError:
            pass
        else:
            raise AssertionError('nonzero mismatch or NaN passed exact comparison')


def test_scalar_broadcast_and_broadcast_mismatch():
    mil = """program(1.3)
{
  func main<ios18>(tensor<fp16, [2, 2]> x) {
    fp16 c = const()[name = string("c"), val = fp16(2.0)];
    tensor<fp16, [2, 2]> y = mul(x = x, y = c)[name = string("mul")];
  } -> (y);
}
"""
    output = h13_reference.evaluate(mil, Path("."), {"x": fp16([1.0, 2.0, 3.0, 4.0])})
    assert values(output["y"]) == [2.0, 4.0, 6.0, 8.0]
    bad = """program(1.3)
{
  func main<ios18>(tensor<fp16, [2, 2]> x) {
    tensor<fp16, [2, 2]> w = const()[name = string("w"), val = tensor<fp16, [2, 2]>([fp16(1), fp16(2), fp16(3), fp16(4)])];
    tensor<fp16, [3, 3]> y = add(x = x, y = w)[name = string("add")];
  } -> (y);
}
"""
    try:
        h13_reference.evaluate(bad, Path("."), {"x": fp16([1.0, 2.0, 3.0, 4.0])})
    except ValueError:
        pass
    else:
        raise AssertionError("a declared shape that cannot broadcast passed evaluation")


def test_reduce_softmax_and_layer_norm():
    for op, want in (("reduce_sum", 6.0), ("reduce_mean", 1.5), ("reduce_max", 4.0)):
        mil = f"""program(1.3)
{{
  func main<ios18>(tensor<fp16, [1, 4]> x) {{
    tensor<fp16, [1, 1]> y = {op}(x = x, axes = tensor<int32, [1]>([1]), keep_dims = bool(true))[name = string("y")];
  }} -> (y);
}}
"""
        output = h13_reference.evaluate(mil, Path("."), {"x": fp16([1.0, 1.0, 0.0, 4.0])})
        assert values(output["y"]) == [want], op
    mil = """program(1.3)
{
  func main<ios18>(tensor<fp16, [1, 2]> x) {
    tensor<fp16, [1, 2]> s = softmax(x = x, axis = int32(1))[name = string("s")];
    tensor<fp16, [1, 2]> y = layer_norm(x = x, axes = tensor<int32, [1]>([1]))[name = string("y")];
  } -> (s, y);
}
"""
    output = h13_reference.evaluate(mil, Path("."), {"x": fp16([3.0, 3.0])})
    assert values(output["s"]) == [0.5, 0.5]
    output = h13_reference.evaluate(mil, Path("."), {"x": fp16([2.0, 4.0])})
    a, b = values(output["y"])
    assert abs(a + 1.0) < 1e-2 and abs(b - 1.0) < 1e-2, (a, b)


def test_elu():
    mil = """program(1.3)
{
  func main<ios18>(tensor<fp16, [1, 4]> x) {
    tensor<fp16, [1, 4]> y = elu(x = x, alpha = fp32(1.0))[name = string("y")];
  } -> (y);
}
"""
    output = h13_reference.evaluate(mil, Path("."), {"x": fp16([2.0, -1.0, -8.0, 0.5])})
    got = values(output["y"])
    want = [2.0, -0.63212055, -0.99966454, 0.5]
    for actual, expected in zip(got, want):
        assert abs(actual - expected) < 1e-3, (actual, expected)
    mil = mil.replace("alpha = fp32(1.0)", "alpha = fp32(0.25)")
    output = h13_reference.evaluate(mil, Path("."), {"x": fp16([2.0, -4.0, -8.0, 0.5])})
    got = values(output["y"])
    # alpha scales the negative branch only.
    assert abs(got[0] - 2.0) < 1e-6 and got[3] == 0.5
    assert abs(got[1] - (0.25 * (0.01831564 - 1.0))) < 1e-3
    assert abs(got[2] - (0.25 * -0.999665)) < 1e-3


def test_layer_norm_refuses_affine_terms():
    mil = """program(1.3)
{
  func main<ios18>(tensor<fp16, [1, 2]> x) {
    tensor<fp16, [1, 2]> g = const()[name = string("g"), val = tensor<fp16, [1, 2]>([fp16(1), fp16(1)])];
    tensor<fp16, [1, 2]> y = layer_norm(x = x, axes = tensor<int32, [1]>([1]), gamma = g)[name = string("y")];
  } -> (y);
}
"""
    try:
        h13_reference.evaluate(mil, Path("."), {"x": fp16([1.0, 2.0])})
    except ValueError as error:
        assert "no gamma or beta" in str(error)
    else:
        raise AssertionError("layer_norm with gamma passed evaluation")


def test_blobfile_path_escape_and_missing_are_refused():
    def source(path):
        return f"""program(1.3)
{{
  func main<ios18>(tensor<fp16, [1, 2]> x) {{
    tensor<fp16, [1, 2]> w = const()[name = string("w"), val = tensor<fp16, [1, 2]>(BLOBFILE(path = string("{path}"), offset = uint64(0)))];
    tensor<fp16, [1, 2]> y = add(x = x, y = w)[name = string("add")];
  }} -> (y);
}}
"""
    with tempfile.TemporaryDirectory(prefix="h13-reference-blob-") as directory:
        root = Path(directory)
        root.joinpath("w.bin").write_bytes(blob(fp16([1.0, 2.0])))
        for path in ("@model_path/../escape.bin", "@model_path/missing.bin"):
            try:
                h13_reference.evaluate(source(path), root, {"x": fp16([0.0, 0.0])})
            except (ValueError, OSError):
                pass
            else:
                raise AssertionError(f"BLOBFILE {path} resolved outside or beyond the model root")


def test_evaluation_refusals():
    cases = [
        ("unknown MIL value", """program(1.3)
{
  func main<ios18>(tensor<fp16, [1, 1]> x) {
    tensor<fp16, [1, 1]> y = add(x = z, y = x)[name = string("y")];
  } -> (y);
}
""", {"x": fp16([1.0])}),
        ("unsupported H13 MIL operation", """program(1.3)
{
  func main<ios18>(tensor<fp16, [1, 1]> x) {
    tensor<fp16, [1, 1]> y = bogus(x = x)[name = string("y")];
  } -> (y);
}
""", {"x": fp16([1.0])}),
        ("duplicate MIL value", """program(1.3)
{
  func main<ios18>(tensor<fp16, [1, 1]> x) {
    tensor<fp16, [1, 1]> x = add(x = x, y = x)[name = string("x")];
  } -> (y);
}
""", {"x": fp16([1.0])}),
        ("inputs must be exactly", """program(1.3)
{
  func main<ios18>(tensor<fp16, [1, 1]> x) {
    tensor<fp16, [1, 1]> y = add(x = x, y = x)[name = string("y")];
  } -> (y);
}
""", {"x": fp16([1.0]), "extra": fp16([1.0])}),
        ("does not match its MIL shape", """program(1.3)
{
  func main<ios18>(tensor<fp16, [1, 2]> x) {
    tensor<fp16, [1, 2]> y = add(x = x, y = x)[name = string("y")];
  } -> (y);
}
""", {"x": fp16([1.0])}),
    ]
    for want, mil, inputs in cases:
        try:
            h13_reference.evaluate(mil, Path("."), inputs)
        except ValueError as error:
            assert want in str(error), (want, error)
        else:
            raise AssertionError(f"evaluation accepted a program that must refuse: {want}")


def test_cli_error_path_reports_on_stderr():
    with tempfile.TemporaryDirectory(prefix="h13-reference-cli-err-") as directory:
        root = Path(directory)
        bad = root / "bad.mil"
        bad.write_text("program(1.3)\n{}\n")
        run = subprocess.run([
            sys.executable, str(ROOT / "tools/h13_reference.py"), str(bad),
            "--model-root", str(root),
        ], capture_output=True, text=True, timeout=scaled_timeout(15), check=False)
        assert run.returncode == 1
        assert "H13 reference error" in run.stderr

def main():
    tests = [value for name, value in sorted(globals().items())
             if name.startswith("test_") and callable(value)]
    for test in tests:
        test()
        print(f"PASS {test.__name__}")
    print(f"PASS {len(tests)} H13 reference tests")


if __name__ == "__main__":
    main()

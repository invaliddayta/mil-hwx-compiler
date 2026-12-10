#!/usr/bin/env python3
"""Compares emitted H17 or H18 HWX word-for-word with decoded Apple oracles.

Usage: test_h17_parity.py COMPILER H17|H18

Every decoded elementwise, unary and scalar-constant oracle of the target is
compiled from its own MIL and parsed with the parser that recorded the oracle.
Every task word, every nonzero program-descriptor word, the tensor
descriptors and the constant-section hashes must equal the oracle. Shapes,
constants and families off the decoded points must be refused by name.
H18 shares H17's task framing and descriptor layout, so one test serves both.
Byte parity says nothing about execution on an H17 or H18 device.
"""
import contextlib
import hashlib
import io
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research"))
import inspect_hwx  # noqa: E402
import mint_h14_matvec_probes as matvec_probes  # noqa: E402
import mint_oracles  # noqa: E402
from generate_h14_templates import (selected_matvec_oracles,  # noqa: E402
                                    selected_oracles)
from test_h14_parity import aligned_blob  # noqa: E402
from timeouts import scaled_timeout  # noqa: E402

COMPILER = Path(sys.argv[1]).resolve()
TARGET = sys.argv[2]
PREFIX = TARGET.lower()
ISA = {"H17": 19, "H18": 20}[TARGET]
RECORDED = ("program_descriptor", "program_descriptor_words",
            "tensor_descriptors", "constant_section", "kernel_section",
            "task_descriptors")


def compile_mil(mil, root, name, extra=()):
    path = root / f"{name}.mil"
    path.write_text(mil)
    output = root / name
    result = subprocess.run(
        [str(COMPILER), "--mil", str(path), "--model-root", str(root),
         "--target", TARGET, "--output", str(output), *extra],
        capture_output=True, text=True, timeout=scaled_timeout(60), check=False)
    return result, output


def write_weights(oracle, root):
    """Recreates the weights.bin Apple's compiler saw: the campaign's uniform
    fp16 0.5 payload in `mint_oracles.blob`, whose header Apple's harness
    packs into the first 64 weight halfwords."""
    description = oracle["weights"]
    assert description["storage"] == "BLOBFILE", oracle["case"]
    parameters = oracle["parameters"]
    if oracle["family"] == "matvec_probe":
        payload = matvec_probes.payload(parameters["reduction"],
                                        parameters["columns"],
                                        parameters["pattern"])
    else:
        assert description["value"] == "fp16(0x1p-1)", oracle["case"]
        payload = mint_oracles.half_payload(description["payload_bytes"] // 2)
    (root / "weights.bin").write_bytes(mint_oracles.oracle_blob(payload))


def check_oracle(oracle, root):
    matvec = oracle["family"] in ("matmul", "matvec_probe")
    if matvec:
        write_weights(oracle, root)
    else:
        assert oracle["weights"]["storage"] != "BLOBFILE", oracle["case"]
    result, output = compile_mil(oracle["mil"], root, oracle["case"])
    assert result.returncode == 0, \
        f"{oracle['case']}: {result.stdout}{result.stderr}"
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["target"] == TARGET and manifest["artifactFormat"] == "hwx"
    assert len(manifest["programs"]) == 1, oracle["case"]
    record = manifest["programs"][0]
    assert record["encoder"] == ("apple-parity-matvec" if matvec
                                 else f"{PREFIX}-oracle-parity"), oracle["case"]
    path = output / record["file"]
    parsed = mint_oracles.parse_hwx(path.read_bytes(), PREFIX)
    assert parsed["program_count"] == 1, oracle["case"]
    for key in RECORDED:
        assert parsed[key] == oracle[key], f"{oracle['case']}: {key} differs"
    report = io.StringIO()
    with contextlib.redirect_stdout(report):
        inspect_hwx.main(str(path))
    text = report.getvalue()
    assert f"name={TARGET} isa={ISA}" in text, oracle["case"]
    assert f"{PREFIX}_tasks count={len(oracle['task_descriptors'])}" in text, \
        oracle["case"]


def unary(operation, channels):
    kind = f"tensor<fp16, [1, {channels}, 1, 1]>"
    return mint_oracles.program(
        f"{kind} x", [f'{kind} y = {operation}(x = x)[name = string("y")];'], "y")


def scalar(operation, channels, value):
    kind = f"tensor<fp16, [1, {channels}, 1, 1]>"
    return mint_oracles.program(f"{kind} x", [
        f'fp16 z = const()[name = string("z"), val = fp16({value})];',
        f'{kind} y = {operation}(x = x, y = z)[name = string("y")];'], "y")


def check_refusals(root, name_cases):
    """Inputs one step off a decoded point are refused, never interpolated."""
    outside = f"[{PREFIX}.outside-parity-envelope]"
    decoded = {oracle["case"] for oracle in selected_oracles(PREFIX)}
    # The decoded points these neighbours sit next to must exist.
    assert {"binary_add_1x64x1x1", "unary_sigmoid_c64",
            "binary_mul_c64_constant_scalar"} <= decoded
    cases = {
        "binary_add_1x65x1x1": mint_oracles.binary_runtime(
            "add", (1, 65, 1, 1))["mil"],
        "unary_sigmoid_c100": unary("sigmoid", 100),
        "unary_elu_c100": mint_oracles.unary("elu", 100)["mil"],
        "unary_sigmoid_c65536": unary("sigmoid", 65536),
        "unary_softplus_c128": unary("softplus", 128),
        "binary_mul_c64_scalar_quarter": scalar("mul", 64, "0x1p-2"),
        "binary_pow_1x64x1x1": mint_oracles.binary_runtime(
            "pow", (1, 64, 1, 1))["mil"],
        "softmax_1x512x1x1": mint_oracles.normalization(
            "softmax", (1, 512, 1, 1))["mil"],
        "conv_k1_c256_o512": mint_oracles.convolution(
            1, 256, 512, 1, False)["mil"],
        "matmul_m3_k256_n256_ty1": matvec_mil(3, 256, 256, "ty1"),
        "matmul_m64_k2048_n2048_ty1": matvec_mil(64, 2048, 2048, "ty1"),
    }
    cases.update({oracle["case"]: oracle["mil"] for oracle in name_cases})
    for name, mil in cases.items():
        result, output = compile_mil(mil, root, f"refuse-{name}")
        assert result.returncode != 0, f"{name} compiled outside the envelope"
        assert outside in result.stderr, f"{name}: {result.stderr}"
        assert not output.exists(), name
    result, _ = compile_mil(selected_oracles(PREFIX)[0]["mil"], root,
                            "refuse-anec", ("--format", "anec"))
    assert result.returncode != 0 and \
        f"[{PREFIX}.unsupported-format]" in result.stderr, result.stderr
    return len(cases) + 1


def matvec_mil(rows, reduction, columns, form, x="x", result="product",
               bias=False):
    """A constant-weight `form` of x[rows, reduction] times a [columns,
    reduction] weight: matmul with transpose_y true (`ty1`) or false (`ty0`,
    whose weight is stored [reduction, columns]), or a bias-free linear."""
    x_kind = f"tensor<fp16, [{rows}, {reduction}]>"
    y_kind = f"tensor<fp16, [{rows}, {columns}]>"
    shape = (reduction, columns) if form == "ty0" else (columns, reduction)
    w_kind = f"tensor<fp16, [{shape[0]}, {shape[1]}]>"
    body = [f'{w_kind} w = const()[name = string("w"), val = {w_kind}'
            '(BLOBFILE(path = string("@model_path/weights.bin"), '
            'offset = uint64(64)))];']
    if form == "linear":
        arguments = "x = " + x + ", weight = w"
        if bias:
            body.append(f'tensor<fp16, [{columns}]> b = const()[name = '
                        f'string("b"), val = tensor<fp16, [{columns}]>'
                        '(BLOBFILE(path = string("@model_path/weights.bin"), '
                        'offset = uint64(64)))];')
            arguments += ", bias = b"
        body.append(f'{y_kind} {result} = linear({arguments})'
                    f'[name = string("{result}")];')
    else:
        body += ['bool f = const()[name = string("f"), val = bool(false)];',
                 'bool ty = const()[name = string("ty"), val = '
                 f'bool({"true" if form == "ty1" else "false"})];',
                 f'{y_kind} {result} = matmul(transpose_x = f, '
                 f'transpose_y = ty, x = {x}, y = w)[name = string("{result}")];']
    return mint_oracles.program(f"{x_kind} {x}", body, result)


# First register word of the source DMA, destination and kernel records that
# carry a BAR slot, per target register map.
SLOT_REGISTERS = {"H17": (0x1344, 0x1442, 0x1544),
                  "H18": (0x1346, 0x1444, 0x1544)}[TARGET]


def surface_slots(parsed):
    """The (source, destination, kernel) BAR slots of a matvec stream."""
    slots = {}
    for task in parsed["task_descriptors"]:
        for record in task["records"]:
            header = int(record["header"], 16)
            if header & (1 << 29) and header & 0x7FFF in SLOT_REGISTERS:
                slots[header & 0x7FFF] = (header >> 23) & 0x3F
    return tuple(slots[register] for register in SLOT_REGISTERS)


def compile_matvec(root, name, mil, payload):
    model = root / name
    model.mkdir()
    (model / "weights.bin").write_bytes(aligned_blob(payload))
    result, output = compile_mil(mil, model, "out")
    assert result.returncode == 0, f"{name}: {result.stdout}{result.stderr}"
    data = (output / "program-0.hwx").read_bytes()
    return data, mint_oracles.parse_hwx(data, PREFIX)


def check_matvec_forms(root):
    """The uniform campaign weight cannot show the packing, so a nonuniform
    weight must land in __KERN_0 as the permutation the known-weight H14
    probes prove; transpose_y=false and linear must reproduce the
    transpose_y=true object, and other surface names must renumber the
    slots the way Apple numbers them by name order."""
    rows, reduction, columns = 2, 512, 256
    oracle = next(item for item in selected_matvec_oracles(PREFIX)
                  if item["case"] == f"matmul_m{rows}_k{reduction}_n{columns}_ty1")
    weight = matvec_probes.payload(reduction, columns, "mask")
    transposed = bytearray(len(weight))
    for column in range(columns):
        for index in range(reduction):
            source = (column * reduction + index) * 2
            target = (index * columns + column) * 2
            transposed[target:target + 2] = weight[source:source + 2]
    base, parsed = compile_matvec(root, "known", matvec_mil(
        rows, reduction, columns, "ty1"), weight)
    packed = matvec_probes.packed_section(reduction, columns, weight)
    assert parsed["kernel_section"]["sha256"] == \
        hashlib.sha256(packed).hexdigest(), "__KERN_0 is not the packed weight"
    for key in ("task_descriptors", "constant_section", "tensor_descriptors",
                "program_descriptor"):
        assert parsed[key] == oracle[key], f"known weight: {key} differs"
    for form, payload in (("ty0", bytes(transposed)), ("linear", weight)):
        data, _ = compile_matvec(root, form, matvec_mil(
            rows, reduction, columns, form), payload)
        assert data == base, f"{form} differs from transpose_y=true"
    assert surface_slots(parsed) == (7, 6, 8)
    _, renamed = compile_matvec(root, "renamed", matvec_mil(
        rows, reduction, columns, "ty1", x="a", result="z"), weight)
    assert surface_slots(renamed) == (6, 7, 8), \
        "input-first names must put the input on slot 6"
    result, _ = compile_mil(matvec_mil(rows, reduction, columns, "linear",
                                       bias=True), root, "refuse-bias")
    assert result.returncode != 0 and \
        f"[{PREFIX}.linear-bias-unsupported]" in result.stderr, result.stderr
    return 4


def grid_probes(matvec):
    """The known-weight probes whose geometry the encoder covers: compiled
    with Apple's exact weights.bin, every recorded field must match, which
    pins the __KERN_0 permutation against a nonuniform Apple weight."""
    covered = {(item["parameters"]["rows"], item["parameters"]["reduction"],
                item["parameters"]["columns"]) for item in matvec}
    selected = []
    for path in sorted((ROOT / "research/oracles" / PREFIX)
                       .glob(f"{PREFIX}mv_*.json")):
        oracle = json.loads(path.read_text())
        parameters = oracle["parameters"]
        if oracle.get("error") is None and (
                parameters["rows"], parameters["reduction"],
                parameters["columns"]) in covered:
            selected.append(oracle)
    assert len(selected) == 14, f"expected 14 grid probes, found {len(selected)}"
    return selected


NAME_FAMILIES = ("binary_names", "unary_names", "name_edge")
# Apple's objects for these differ in structure from the encoder's templates
# (pow and real_div: two tasks and a slot 9 kernel; add(a, a): one surface),
# so they must be refused, not matched.
REFUSED_NAME_CASES = {"name_edge_pow_xy_z", "name_edge_real_div_xy_z",
                      "name_edge_add_twice_a_b"}


def name_oracles():
    """Operations whose surface names sort in other orders than the decoded
    x, z, y. Apple numbers the task stream's slots by name position, so a
    template stream written for one order must be renumbered for the rest."""
    return [oracle for oracle in
            (json.loads(path.read_text()) for path in
             sorted((ROOT / "research/oracles" / PREFIX).glob("*.json")))
            if oracle["family"] in NAME_FAMILIES]


def main():
    oracles = selected_oracles(PREFIX)
    expected = {"H17": 169, "H18": 169}[TARGET]
    assert len(oracles) == expected, \
        f"expected {expected} decoded {TARGET} elementwise oracles, found {len(oracles)}"
    matvec = selected_matvec_oracles(PREFIX)
    assert len(matvec) == 36, \
        f"expected 36 decoded {TARGET} matvec oracles, found {len(matvec)}"
    matvec_probes.verify(target=PREFIX)
    probes = grid_probes(matvec)
    families = {oracle["family"] for oracle in oracles + matvec}
    with tempfile.TemporaryDirectory(prefix=f"{PREFIX}-parity-") as directory:
        root = Path(directory)
        named = name_oracles()
        names = [oracle for oracle in named if oracle["case"] not in REFUSED_NAME_CASES]
        assert len(names) == 11 and len(named) - len(names) == len(REFUSED_NAME_CASES), \
            f"expected 11 compared and {len(REFUSED_NAME_CASES)} refused {TARGET} name oracles"
        for oracle in oracles + matvec + probes + names:
            check_oracle(oracle, root)
        refused = check_refusals(root, [oracle for oracle in named
                                        if oracle["case"] in REFUSED_NAME_CASES])
        forms = check_matvec_forms(root)
    print(f"{TARGET} oracle parity: PASS ({len(oracles) + len(matvec)} cases over "
          f"{', '.join(sorted(families))} plus {len(names)} name orders; "
          f"{len(probes)} known-weight matvec probes; {refused} off-point inputs refused; {forms} matvec weight, form "
          "and name checks)")


if __name__ == "__main__":
    main()

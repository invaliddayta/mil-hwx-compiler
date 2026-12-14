#!/usr/bin/env python3
"""Emit plugins/H14/H14ChainTemplates.inc from the decoded multi-matvec chain
oracles.

Composed scheduling cannot relink standalone matvec programs (the recorded
task streams wire DMA to fixed boundary channels with no intermediate-surface
addressing), so each recorded (pattern, geometry) carries its own minted task
stream. The constant section is rebuilt at encode time: producer weights are
packed by the same permutation the single-matvec encoder uses, and a decoded
lookup-table unary interleaves its 128-byte table at the head of the first
producer's sixteen KDMA lanes.

``--emit-templates`` writes the include; ``--check`` fails when it is stale.
"""

import argparse
import json
import math
import tempfile
from pathlib import Path

import generate_h14_templates as gen

ROOT = Path(__file__).resolve().parent.parent
TEMPLATE = ROOT / "plugins" / "H14" / "H14ChainTemplates.inc"

# Middle operations with a decoded 128-byte lookup table. gelu/silu are the
# recorded chains; the task stream is activation-independent (only the
# constant-section table differs), so any table-backed unary fits the same
# template once an oracle proves the geometry.
LUT_UNARY = {"gelu", "silu"}

PATTERN = {
    ("matmul", "matmul"): "MatvecMatvec",
    ("matmul", "relu", "matmul"): "MatvecReluMatvec",
    ("matmul", "gelu", "matmul"): "MatvecLutMatvec",
    ("matmul", "silu", "matmul"): "MatvecLutMatvec",
}


def covered(record: dict) -> bool:
    """Only fully decoded accepted oracles with a linear op list we key on."""
    if record.get("error") is not None or not record.get("task_descriptors"):
        return False
    if not record.get("program_descriptor") or not record.get("constant_section"):
        return False
    operations = record["parameters"].get("operations")
    return operations is not None and tuple(operations) in PATTERN


def geometry(record: dict) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    """(rows, K1, N1), (rows, N1, N2) matvec shapes for the two producers."""
    parameters = record["parameters"]
    input_shape = parameters.get("input_shape")
    if input_shape is None:
        input_shape = (1, parameters["sequence"], parameters["width"])
    rows = math.prod(input_shape[:-1])
    reduction = input_shape[-1]
    matrices = parameters.get("constant_matrices") or \
        record.get("weights", {}).get("shapes")
    if not matrices or len(matrices) != 2:
        raise SystemExit(f"{record['case']}: no two-matrix weight record")
    (hidden, inner), (columns, expanded) = [tuple(m) for m in matrices]
    if inner != reduction or expanded != hidden:
        raise SystemExit(
            f"{record['case']}: weights {matrices} do not follow "
            f"[N1, K1] x [N2, N1] for input {input_shape}")
    return (rows, reduction, hidden), (rows, hidden, columns)


def selected() -> dict[tuple, dict]:
    """One record per (pattern, geometry); duplicates must be byte-identical."""
    records: dict[tuple, dict] = {}
    for path in sorted((ROOT / "research" / "oracles" / "h14").glob("*.json")):
        record = json.loads(path.read_text())
        if not covered(record):
            continue
        first, second = geometry(record)
        key = (PATTERN[tuple(record["parameters"]["operations"])],
               first, second)
        previous = records.setdefault(key, record)
        if previous is not record:
            # The constant section differs legitimately between table-backed
            # activations (silu vs gelu tables); the encoder splices the
            # decoded table at encode time. Everything else must agree.
            for field in ("task_descriptors", "tensor_descriptors",
                          "program_descriptor"):
                if previous[field] != record[field]:
                    raise SystemExit(
                        f"{record['case']} and {previous['case']} share a "
                        f"template key but differ in {field}")
    return records


def ln_matvec_covered(record: dict) -> bool:
    """Fully decoded layer_norm -> matmul chain oracles."""
    if record.get("error") is not None or not record.get("task_descriptors"):
        return False
    if not record.get("program_descriptor") or not record.get("constant_section"):
        return False
    operations = record["parameters"].get("operations")
    return operations is not None and tuple(operations) == ("layer_norm", "matmul")


def ln_matvec_geometry(record: dict) -> tuple[int, int, int]:
    """(rows, reduction, columns) matvec shape for a layer_norm -> matmul chain."""
    parameters = record["parameters"]
    input_shape = parameters.get("input_shape")
    if input_shape is None:
        input_shape = (1, parameters["sequence"], parameters["width"])
    rows = math.prod(input_shape[:-1])
    reduction = input_shape[-1]
    matrices = parameters.get("constant_matrices") or \
        record.get("weights", {}).get("shapes")
    if not matrices or len(matrices) != 1:
        raise SystemExit(f"{record['case']}: no single-matrix weight record")
    columns, inner = tuple(matrices[0])
    if inner != reduction:
        raise SystemExit(
            f"{record['case']}: weight {matrices[0]} does not follow "
            f"[N, K] for input {input_shape}")
    return (rows, reduction, columns)


def selected_ln_matvec() -> dict[tuple[int, int, int], dict]:
    """One record per (rows, reduction, columns) layer_norm -> matmul geometry."""
    records: dict[tuple[int, int, int], dict] = {}
    for path in sorted((ROOT / "research" / "oracles" / "h14").glob("*.json")):
        record = json.loads(path.read_text())
        if not ln_matvec_covered(record):
            continue
        key = ln_matvec_geometry(record)
        previous = records.setdefault(key, record)
        if previous is not record:
            for field in ("task_descriptors", "tensor_descriptors",
                          "program_descriptor"):
                if previous[field] != record[field]:
                    raise SystemExit(
                        f"{record['case']} and {previous['case']} share a "
                        f"layer_norm->matmul key but differ in {field}")
    return records


def emit(records: dict[tuple, dict],
         ln_records: dict[tuple[int, int, int], dict], out) -> None:
    print("// Generated from decoded H14 multi-matvec and layer_norm->matmul "
          "chain oracle task words", file=out)
    print("// by research/mint_h14_chain_templates.py --emit-templates. Real "
          "producer weights are", file=out)
    print("// spliced into the constant section at encode time; regenerate "
          "after re-minting the oracles.", file=out)
    symbols: dict[tuple[int, ...], str] = {}
    rows = []
    for key, record in sorted(records.items(),
                              key=lambda item: (item[0][0], item[0][1],
                                                item[0][2])):
        words = tuple(gen.task_stream(record))
        descriptor = record["program_descriptor"]
        trailer = descriptor["trailing_words"]
        unresolved = (0x880 - gen.TRAILER_OFFSET) // 4
        # The two-tensor contract: only the boundary surfaces are declared.
        tensors = record["tensor_descriptors"]
        if len(tensors) != 2 or \
                tensors[0]["shape"] != [1, 1, key[1][0], key[1][1]] or \
                tensors[1]["shape"] != [1, 1, key[1][0], key[2][2]]:
            raise SystemExit(
                f"{record['case']}: tensor descriptors do not match the "
                f"recorded geometry")
        symbol = symbols.get(words)
        if symbol is None:
            symbol = f"kH14ChainText{len(symbols)}"
            symbols[words] = symbol
            print(f"static constexpr std::uint32_t {symbol}[] = {{", file=out)
            print(gen.word_rows(list(words)), file=out)
            print("};", file=out)
        (rows_i, reduction, hidden), (_, _, columns) = key[1], key[2]
        rows.append(
            f"    {{ChainPattern::{key[0]}, "
            f"{{{rows_i}, {reduction}, {hidden}}}, "
            f"{{{key[2][0]}, {key[2][1]}, {columns}}}, "
            f"{symbol}, std::size({symbol}), {descriptor['task_count']}, "
            f"0x{int(trailer[20], 16):08x}, 0x{int(trailer[unresolved], 16):08x}, "
            f"0x{int(trailer[18], 16):08x}}},"
            f"  // {record['case']}")
    print("static constexpr OracleChainTemplate kH14ChainTasks[] = {",
          file=out)
    for row in rows:
        print(row, file=out)
    print("};", file=out)

    ln_rows = []
    for key, record in sorted(ln_records.items()):
        words = tuple(gen.task_stream(record))
        descriptor = record["program_descriptor"]
        trailer = descriptor["trailing_words"]
        unresolved = (0x880 - gen.TRAILER_OFFSET) // 4
        tensors = record["tensor_descriptors"]
        rows_i, reduction, columns = key
        if len(tensors) != 2 or \
                tensors[0]["shape"] != [1, 1, rows_i, reduction] or \
                tensors[1]["shape"] != [1, 1, rows_i, columns]:
            raise SystemExit(
                f"{record['case']}: tensor descriptors do not match the "
                f"recorded layer_norm->matmul geometry")
        symbol = symbols.get(words)
        if symbol is None:
            symbol = f"kH14ChainText{len(symbols)}"
            symbols[words] = symbol
            print(f"static constexpr std::uint32_t {symbol}[] = {{", file=out)
            print(gen.word_rows(list(words)), file=out)
            print("};", file=out)
        ln_rows.append(
            f"    {{{{{rows_i}, {reduction}, {columns}}}, "
            f"{symbol}, std::size({symbol}), {descriptor['task_count']}, "
            f"0x{int(trailer[20], 16):08x}, 0x{int(trailer[unresolved], 16):08x}, "
            f"0x{int(trailer[18], 16):08x}}},"
            f"  // {record['case']}")
    print("static constexpr OracleLnMatvecChainTemplate "
          "kH14LnMatvecChainTasks[] = {", file=out)
    for row in ln_rows:
        print(row, file=out)
    print("};", file=out)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--emit-templates", action="store_true")
    parser.add_argument("--check", action="store_true",
                        help="with --emit-templates, fail when the file is "
                        "stale")
    arguments = parser.parse_args()
    if not arguments.emit_templates:
        parser.error("pass --emit-templates (optionally with --check)")
    records = selected()
    ln_records = selected_ln_matvec()
    if not records or not ln_records:
        raise SystemExit("no decoded chain oracles found")
    if arguments.check:
        buffer = tempfile.TemporaryFile("w+")
        emit(records, ln_records, buffer)
        buffer.seek(0)
        if (TEMPLATE.read_text() if TEMPLATE.exists() else
                "") != buffer.read():
            raise SystemExit(f"{TEMPLATE} is stale; regenerate it")
        print(f"H14 chain templates: up to date ({TEMPLATE}, "
              f"{len(records)} multi-matvec + {len(ln_records)} "
              f"layer_norm->matmul entries)")
        return 0
    with TEMPLATE.open("w") as out:
        emit(records, ln_records, out)
    print(f"{TEMPLATE}: {len(records)} multi-matvec + {len(ln_records)} "
          f"layer_norm->matmul chain templates")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

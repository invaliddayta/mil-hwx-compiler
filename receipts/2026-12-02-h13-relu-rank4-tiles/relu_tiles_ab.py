#!/usr/bin/env python3
"""Run one compact H13 relu plan (make_plan.py) on the device, bit-exact gated.

Every program of the plan runs the same payload on the next contiguous slice
of x. A pass packs each slice into the surface (numpy, outside the clock),
then times send + exec + read; deviceSeconds is the sum of those windows and
wallSeconds the whole pass including packing. warm keeps one prepared handle;
cold pays pyane_init and pyane_free per program, as tools/h13_run_linux.py
run_package does. The assembled output must equal the fp16 relu reference
bit for bit on every pass.
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE / "tools")]

import h13_run_linux as runner
from research import inspect_anec


def make_input(elements, seed):
    values = (numpy.random.default_rng(seed).standard_normal(elements) * 8).astype(numpy.float16)
    edge = numpy.array([0.0, -0.0, 65504.0, -65504.0, 6.0e-8, -6.0e-8,
                        6.1e-5, -6.1e-5, 1.0, -1.0], dtype=numpy.float16)
    values[:edge.size] = edge
    return values


def relu_reference(x):
    # The measured H13 rule: max(x, 0) returns +0 for -0 (device output shas in
    # receipts/2026-12-02-h13-relu-encoder-surface). tools/h13_reference.py keeps -0,
    # and h13_run_linux's float compare (-0.0 == 0.0) hides the difference.
    return numpy.where(x <= 0, numpy.float16(0), x)


def lane_index(binding, count):
    """Halfword offset of each logical element in the surface: the formula of
    research/inspect_anec.convert_tensor."""
    width, row = binding["nchw"][3], binding["nchw"][5]
    element = numpy.arange(count)
    return (element // width) * (row // 2) + element % width


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("plan", type=Path)
    parser.add_argument("--mode", choices=("cold", "warm"), required=True)
    parser.add_argument("--passes", type=int, default=1)
    parser.add_argument("--seed", type=int, default=20261202)
    parser.add_argument("--libane-library", type=Path, default=runner.DEFAULT_LIBANE)
    parser.add_argument("--json", type=Path, required=True)
    args = parser.parse_args()

    plan = json.loads((args.plan / "plan.json").read_text())
    payload = (args.plan / "program.anec").read_bytes()
    assert hashlib.sha256(payload).hexdigest() == plan["payloadSha256"]
    stride, count = plan["stride"], plan["programs"]
    source, sink = plan["input"], plan["output"]
    x = make_input(plan["elements"], args.seed)
    expected = relu_reference(x)
    pack, unpack = lane_index(source, stride), lane_index(sink, stride)

    # Self-check: the numpy packing equals inspect_anec.convert_tensor both ways.
    surface = numpy.zeros(source["allocationBytes"] // 2, numpy.float16)
    surface[pack] = x[:stride]
    probe = dict(source, logicalBytes=stride * 2)
    assert surface.tobytes() == bytes(inspect_anec.convert_tensor(probe, x[:stride].tobytes(), True))
    assert sink["nchw"] == source["nchw"] and sink["allocationBytes"] == source["allocationBytes"]
    back = dict(sink, logicalBytes=stride * 2)
    assert bytes(inspect_anec.convert_tensor(back, surface.tobytes(), False)) == \
        surface[unpack].tobytes()

    adapter = runner.LibANEAdapter(args.libane_library)
    # Constant surfaces (the split's zero splat), packed like h13_run_linux's
    # _constant_buffer. warm sends them once; cold sends them per program.
    constants = [bytes(inspect_anec.convert_tensor(
        binding, bytes.fromhex(binding["hex"])[:binding["logicalBytes"]], True))
        for binding in plan["constants"]]
    placeholders = [bytes(source["allocationBytes"])] + constants
    surface = numpy.zeros(source["allocationBytes"] // 2, numpy.float16)
    address = surface.ctypes.data

    def prepare():
        program = runner.PreparedProgram(adapter, payload, placeholders,
                                         [sink["allocationBytes"]])
        for position, data in enumerate(constants, start=1):
            adapter._send(program.handle, data, position)
        return program

    device, wall, digests = [], [], set()
    warm = prepare() if args.mode == "warm" else None
    try:
        for _ in range(args.passes):
            result = numpy.empty_like(x)
            spent = 0.0
            started = time.perf_counter()
            for index in range(count):
                surface[pack] = x[index * stride:(index + 1) * stride]
                begin = time.perf_counter()
                program = warm or prepare()
                try:
                    adapter._send(program.handle, address, 0)
                    program.submit()
                    data = program.transfer_out()[0]
                finally:
                    if warm is None:
                        program.close()
                spent += time.perf_counter() - begin
                result[index * stride:(index + 1) * stride] = \
                    numpy.frombuffer(data, numpy.float16)[unpack]
            wall.append(time.perf_counter() - started)
            device.append(spent)
            if result.tobytes() != expected.tobytes():
                bad = numpy.flatnonzero(result.view(numpy.uint16) != expected.view(numpy.uint16))
                raise SystemExit(f"NOT EXACT: {bad.size} elements differ, first {bad[:5].tolist()}")
            digests.add(hashlib.sha256(result.tobytes()).hexdigest())
    finally:
        if warm is not None:
            warm.close()
    report = {
        "plan": plan["source"], "mode": args.mode, "programs": count, "stride": stride,
        "elements": plan["elements"], "payloadSha256": plan["payloadSha256"], "seed": args.seed,
        "inputSha256": hashlib.sha256(x.tobytes()).hexdigest(),
        "outputSha256": sorted(digests), "exact": True,
        "deviceSeconds": device, "wallSeconds": wall,
        "medianDeviceSeconds": sorted(device)[len(device) // 2],
        "medianWallSeconds": sorted(wall)[len(wall) // 2],
    }
    args.json.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k not in ("deviceSeconds", "wallSeconds")}))


if __name__ == "__main__":
    main()

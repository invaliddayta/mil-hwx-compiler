#!/usr/bin/env python3
"""Time one H13 relu package on the device and check it bit-exact.

cold: every program pays pyane_init, one submit and pyane_free, which is
      what tools/h13_run_linux.py run_package does.
warm: one prepared handle per distinct payload, input surfaces composed
      before the clock starts; a timed pass is send + exec + read for
      every program in dispatch order. The 64-lane split's slice programs
      are byte-identical, so its warm pass reuses one handle.
Every pass is checked against the fp16 reference before it counts.
"""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

TOOLS = Path(sys.argv[0]).resolve().parent
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(TOOLS / "tools"))

import h13_run_linux as runner
from research import inspect_anec


def make_input(elements, seed):
    import numpy

    values = numpy.random.default_rng(seed).standard_normal(elements) * 8
    values = values.astype(numpy.float16)
    edge = numpy.array([0.0, -0.0, 65504.0, -65504.0, 6.0e-8, -6.0e-8,
                        6.1e-5, -6.1e-5, 1.0, -1.0], dtype=numpy.float16)
    values[:edge.size] = edge
    return values.tobytes()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("package", type=Path)
    parser.add_argument("--mil", required=True, type=Path)
    parser.add_argument("--mode", choices=("cold", "warm"), required=True)
    parser.add_argument("--passes", type=int, default=1)
    parser.add_argument("--seed", type=int, default=20261202)
    parser.add_argument("--deadline-seconds", type=float, required=True)
    parser.add_argument("--libane-library", type=Path, default=runner.DEFAULT_LIBANE)
    parser.add_argument("--json", type=Path, required=True)
    args = parser.parse_args()

    manifest = json.loads((args.package / "manifest.json").read_text())
    elements = manifest["tensors"]["x"]["logicalBytes"] // 2
    dense = make_input(elements, args.seed)
    staged = args.json.with_suffix(".x.fp16")
    staged.write_bytes(dense)
    manifest, tensors, names, inputs, expected = runner._package_contract(
        args.package, args.mil, args.package, {"x": staged}, {"y": None})
    adapter = runner.LibANEAdapter(args.libane_library)
    deadline = time.monotonic() + args.deadline_seconds
    plan = manifest["dispatchPlan"]
    payloads = {}
    for index in plan:
        program = manifest["programs"][index]
        payloads[index] = inspect_anec.local_file(args.package, program["file"],
                                                  program["bytes"])
    distinct = {hashlib.sha256(data).hexdigest() for data in payloads.values()}
    surfaces = {index: runner._program_inputs(manifest, tensors, inputs, {}, index)[1]
                for index in plan}
    sizes = {index: [b["allocationBytes"] for b in manifest["programs"][index]["outputs"]]
             for index in plan}

    def check(regions):
        actual = runner._unpack_outputs(manifest, regions, names)
        runner._check_outputs(manifest, tensors, names, actual, expected)
        return hashlib.sha256(actual["y"]).hexdigest()

    samples, digests, handles = [], set(), {}
    try:
        if args.mode == "warm":
            for index in plan:
                digest = hashlib.sha256(payloads[index]).hexdigest()
                if digest not in handles:
                    handles[digest] = runner.PreparedProgram(
                        adapter, payloads[index], surfaces[index], sizes[index])
        for _ in range(args.passes):
            if time.monotonic() > deadline:
                raise SystemExit("deadline reached between passes")
            regions = {}
            started = time.perf_counter()
            for index in plan:
                if args.mode == "cold":
                    program = runner.PreparedProgram(adapter, payloads[index],
                                                     surfaces[index], sizes[index])
                    try:
                        program.send_surfaces(surfaces[index])
                        program.submit()
                        data = program.transfer_out()
                    finally:
                        program.close()
                else:
                    program = handles[hashlib.sha256(payloads[index]).hexdigest()]
                    program.send_surfaces(surfaces[index])
                    program.submit()
                    data = program.transfer_out()
                runner._collect_outputs(tensors, manifest["programs"][index], data,
                                        {}, regions)
            samples.append(time.perf_counter() - started)
            digests.add(check(regions))
    finally:
        runner._close_all(list(handles.values()), sys.exc_info()[1])
    report = {
        "package": str(args.package.resolve()), "mode": args.mode,
        "programs": len(plan), "distinctPayloads": len(distinct),
        "elements": elements, "seed": args.seed,
        "inputSha256": hashlib.sha256(dense).hexdigest(),
        "outputSha256": sorted(digests), "exact": True,
        "passSeconds": samples,
        "medianSeconds": sorted(samples)[len(samples) // 2],
    }
    args.json.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "passSeconds"}))


if __name__ == "__main__":
    main()

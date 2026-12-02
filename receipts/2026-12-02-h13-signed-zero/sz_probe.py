#!/usr/bin/env python3
"""Measure H13 signed-zero results for maximum, minimum and relu, bit for bit.

tools/h13_run_linux.py compares by value (-0.0 == 0.0), so run_package
returns the device output whenever only zero signs differ. This probe prints
every lane where the device bits differ from tools/h13_reference.py.
"""
import json
import struct
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE / "tools")]

import h13_run_linux as runner

NZ, PZ = 0x8000, 0x0000
ONE, MONE = 0x3C00, 0xBC00
PAIRS = [(NZ, PZ), (PZ, NZ), (NZ, NZ), (PZ, PZ), (MONE, NZ), (NZ, MONE),
         (ONE, NZ), (NZ, ONE), (MONE, PZ), (PZ, MONE), (0x8001, PZ), (0x0001, NZ)]


def lanes(values):
    values = (values * (64 // len(values) + 1))[:64]
    return struct.pack("<64H", *values)


def main():
    adapter = runner.LibANEAdapter(runner.DEFAULT_LIBANE)
    report = {}
    for op in ("maximum", "minimum", "relu"):
        x = lanes([a for a, _ in PAIRS])
        inputs = {"x": HERE / f"{op}.x.fp16"}
        inputs["x"].write_bytes(x)
        if op != "relu":
            inputs["y"] = HERE / f"{op}.y.fp16"
            inputs["y"].write_bytes(lanes([b for _, b in PAIRS]))
        _, expected_all, _ = runner.run_package(HERE / f"pkg-{op}", HERE / f"{op}.mil",
                                                HERE, inputs, {"z": HERE / "z.fp16"}, None)
        _, actual_all, _ = runner.run_package(HERE / f"pkg-{op}", HERE / f"{op}.mil",
                                              HERE, inputs, {"z": HERE / "z.fp16"},
                                              adapter, deadline_seconds=60)
        got = struct.unpack("<64H", actual_all["z"])
        want = struct.unpack("<64H", expected_all["z"])
        rows = []
        for lane, (a, b) in enumerate(PAIRS):
            rows.append({"x": f"{a:04x}", "y": None if op == "relu" else f"{b:04x}",
                         "device": f"{got[lane]:04x}", "reference": f"{want[lane]:04x}"})
        differ = sum(g != w for g, w in zip(got, want))
        report[op] = {"lanesDiffering": differ, "pairs": rows}
        print(op, "lanes differing from reference:", differ)
        for row in rows:
            print("  ", row)
    (HERE / "sz_report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()

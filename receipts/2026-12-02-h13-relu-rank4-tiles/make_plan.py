#!/usr/bin/env python3
"""Reduce a regular single-op H13 package to a compact dispatch plan.

The 64-lane split of a 24.5M-element relu has 384,000 programs and a
~440 MB manifest, too big to ship to a laptop and load there. Every program
of such a package runs the same payload on the next contiguous slice, so the
package is fully described by one payload, one input and one output binding
layout, the slice stride and the program count. This script proves that
regularity on the real manifest (it refuses otherwise) and writes the plan
plus the one payload.
"""
import argparse
import hashlib
import json
import shutil
from pathlib import Path

LAYOUT = ("index", "nchw", "allocationBytes", "dtype")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("package", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    manifest = json.loads((args.package / "manifest.json").read_text())
    programs = manifest["programs"]
    assert manifest["dispatchPlan"] == list(range(len(programs)))
    first = programs[0]
    payload = (args.package / first["file"]).read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    shape = manifest["tensors"]["x"]["shape"]
    elements = manifest["tensors"]["x"]["logicalBytes"] // 2
    stride = elements // len(programs)
    assert stride * len(programs) == elements, (stride, len(programs), elements)
    seen = {}
    for index, program in enumerate(programs):
        assert len(program["outputs"]) == 1 and program["inputs"][0]["name"] == "x"
        # Constant inputs (the 64-lane split's zero splat) must carry the
        # same bytes and layout in every program.
        assert program["constantInputs"] == first["constantInputs"], index
        assert all(b.get("binding") == "constant" for b in program["inputs"][1:])
        assert [{key: b.get(key) for key in LAYOUT + ("name",)} for b in program["inputs"][1:]] == \
            [{key: b.get(key) for key in LAYOUT + ("name",)} for b in first["inputs"][1:]]
        assert program["operation"] == first["operation"]
        assert program["bytes"] == first["bytes"]
        inode = (args.package / program["file"]).stat().st_ino
        if inode not in seen:
            seen[inode] = (args.package / program["file"]).read_bytes() == payload
        assert seen[inode], f"program {index} payload differs"
        for binding, name in ((program["inputs"][0], "x"), (program["outputs"][0], "y")):
            assert binding["name"] == name
            assert {key: binding[key] for key in LAYOUT} == \
                {key: first[("inputs" if name == "x" else "outputs")][0][key] for key in LAYOUT}
            window = binding.get("slice", {"elementOffset": 0, "elementCount": elements})
            assert window["elementOffset"] == index * stride, (index, window)
            assert window["elementCount"] == stride, (index, window)
    args.output.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(args.package / first["file"], args.output / "program.anec")
    plan = {
        "source": str(args.package), "operation": first["operation"],
        "encoder": first["encoder"], "programs": len(programs), "stride": stride,
        "shape": shape, "elements": elements, "payloadSha256": digest,
        "input": {key: first["inputs"][0][key] for key in LAYOUT + ("logicalBytes",)},
        "constants": [{key: binding[key] for key in LAYOUT + ("logicalBytes", "name")} |
                      {"hex": first["constantInputs"][binding["name"]]}
                      for binding in first["inputs"][1:]],
        "output": {key: first["outputs"][0][key] for key in LAYOUT + ("logicalBytes",)},
    }
    (args.output / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    print(json.dumps({key: plan[key] for key in ("programs", "stride", "payloadSha256")}))


if __name__ == "__main__":
    main()

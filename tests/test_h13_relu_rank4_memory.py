#!/usr/bin/env python3
# Compiles probes/relu_rank4_untiled.mil for H13 under a 4 GiB address-space cap.
#
# The 24.5M-element relu divides by neither encoder unary surface, so it
# splits into 382,500 64-lane programs. (probes/relu_rank4.mil now tiles
# onto the {1,375,4096} spell as 16 programs; tests/test_h13_silu_envelope_cli.py
# covers it.) Before the
# streaming writer the compiler retained one manifest record and one .hwx
# payload per slice — about 63 GiB live for this probe (OOM under a 16 GiB
# cap, SIGSEGV under 4 GiB). Records now stream to the manifest as JSON
# fragments and slice payloads share one staged file, so the peak is the
# ~440 MiB manifest text plus a small working set.
import json
import resource
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from timeouts import scaled_timeout

compiler = str(Path(sys.argv[1] if len(sys.argv) > 1 else 'build/mil-hwxc').resolve())
probe = Path(__file__).resolve().parents[1] / 'probes' / 'relu_rank4_untiled.mil'
CAP = 4 << 30


def address_space_cap():
    resource.setrlimit(resource.RLIMIT_AS, (CAP, CAP))


with tempfile.TemporaryDirectory() as work:
    out = Path(work) / 'package'
    run = subprocess.run(
        [compiler, '--mil', str(probe), '--model-root', str(probe.parent),
         '--output', str(out), '--target', 'H13', '--format', 'hwx'],
        capture_output=True, text=True, preexec_fn=address_space_cap,
        timeout=scaled_timeout(600), check=False)
    assert run.returncode == 0, run.stderr[-2000:]

    manifest = json.loads((out / 'manifest.json').read_text())
    programs = manifest['programs']
    assert len(programs) == 382500, len(programs)
    assert manifest['dispatchPlan'] == list(range(len(programs)))
    # Every slice of the split emits the same encoded program; the slice
    # offsets live only in the manifest records.
    first = (out / programs[0]['file']).read_bytes()
    assert (out / programs[-1]['file']).read_bytes() == first
    assert programs[-1]['inputs'][0]['slice']['elementOffset'] == 382499 * 64

print('H13 relu_rank4 split under 4 GiB: PASS')

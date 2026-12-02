#!/usr/bin/env bash
# Device A/B for H13 relu at [1,256,1500,64]: the 384,000-program 64-lane
# maximum split (base) against 16 flat programs on the {1,375,4096} spell
# (new). Same input, same boot, interleaved. Run from the staged directory.
set -euo pipefail
cd "$(dirname "$0")"
out="results-$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$out"
exec > >(tee "$out/run.log") 2>&1
echo "host $(hostname) boot $(cat /proc/sys/kernel/random/boot_id) kernel $(uname -r)"
sha256sum relu_tiles_ab.py tools/*.py research/*.py plans/*/plan.json plans/*/program.anec
faults() { sudo -n dmesg 2>/dev/null | grep -c -E 'tm completion failed|recovering' || true; }
echo "faults-before $(faults)"
run() { # plan mode passes tag
    timeout -s KILL 900 python3 relu_tiles_ab.py "plans/$1" --mode "$2" --passes "$3" \
        --json "$out/$1-$2-$4.json"
}
[ -n "${ANE_LOCK_HELD_FD:-}" ] || { exec 9>>/var/tmp/ane-run.lock; flock -w 600 9; }
run new-rank4 warm 10 a
run base-rank4 warm 2 a
run new-rank4 warm 10 b
run new-rank4 cold 3 a
run base-rank4 cold 1 a
echo "faults-after $(faults)"
echo "DONE $out"

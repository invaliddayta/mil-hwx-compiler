#!/usr/bin/env bash
# Device A/B for H13 relu at the encoder surfaces: the 64-lane maximum split
# (base) against the one-program encoder-surface spell (new), same input,
# same boot, interleaved. Run from the staged directory on an H13 host.
set -euo pipefail
cd "$(dirname "$0")"
out="results-$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$out"
exec > >(tee "$out/run.log") 2>&1
echo "host $(hostname) boot $(cat /proc/sys/kernel/random/boot_id) kernel $(uname -r)"
sha256sum relu_ab.py tools/*.py research/*.py probes/*.mil
faults() { sudo -n dmesg 2>/dev/null | grep -c -E 'tm completion failed|recovering' || true; }
echo "faults-before $(faults)"
run() { # package mode passes tag
    local shape=${1#*-}
    timeout -s KILL 600 python3 relu_ab.py "out/$1" --mil "probes/relu_$shape.mil" \
        --mode "$2" --passes "$3" --deadline-seconds 300 --json "$out/$1-$2-$4.json"
}
[ -n "${ANE_LOCK_HELD_FD:-}" ] || { exec 9>>/var/tmp/ane-run.lock; flock -w 600 9; }
for shape in 1x1024x375 1x375x4096; do
    run "new-$shape" warm 20 a
    run "base-$shape" warm 3 a
    run "new-$shape" warm 20 b
    run "new-$shape" cold 5 a
    run "base-$shape" cold 1 a
done
echo "faults-after $(faults)"
echo "DONE $out"

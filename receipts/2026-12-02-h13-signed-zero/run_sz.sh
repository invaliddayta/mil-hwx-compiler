#!/usr/bin/env bash
# H13 signed-zero probe: maximum, minimum, relu at [1,64,1,1], raw device bits.
set -euo pipefail
cd "$(dirname "$0")"
out="results-$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$out"
exec > >(tee "$out/run.log") 2>&1
echo "host $(hostname) boot $(cat /proc/sys/kernel/random/boot_id) kernel $(uname -r)"
sha256sum sz_probe.py tools/*.py research/*.py ./*.mil pkg-*/program-0.anec
faults() { sudo -n dmesg 2>/dev/null | grep -c -E 'tm completion failed|recovering' || true; }
echo "faults-before $(faults)"
[ -n "${ANE_LOCK_HELD_FD:-}" ] || { exec 9>>/var/tmp/ane-run.lock; flock -w 600 9; }
timeout -s KILL 300 python3 sz_probe.py
cp sz_report.json "$out/"
echo "faults-after $(faults)"
echo "DONE $out"

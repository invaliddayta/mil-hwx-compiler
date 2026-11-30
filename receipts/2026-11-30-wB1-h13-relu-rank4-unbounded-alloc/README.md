# H13 relu rank-4 [1,256,1500,64] compile: unbounded allocation, then crash on alloc failure

Lane wB1, 2026-11-30 ~04:00Z. Found during OPEN-par-1 (Parakeet encoder op census).
Issues are disabled on this repo, so this receipt is the defect report.

## Repro

```
build/mil-hwxc --mil receipts/2026-11-30-wB1-h13-relu-rank4-unbounded-alloc/relu_rank4.mil \
  --model-root receipts/2026-11-30-wB1-h13-relu-rank4-unbounded-alloc \
  --output out --target H13 --format hwx
```

`relu_rank4.mil` (in this dir) is a single rank-4 relu at `[1,256,1500,64]` fp16 —
98.3M elements, the Parakeet encoder's real shape class.

## Observed

- CT 230, bare run (112 GiB cgroup): reached **63 GB RSS** at kill time
  (Main killed it 2026-11-30 03:30Z; one more step would have OOM-killed lanes).
- offload-build (12 GB RAM), `ulimit -v 16777216`: unit **OOM-killed**
  (`systemd: Failed with result 'oom-kill'`).
- offload-build, `ulimit -v 4194304` (4 GB): **rc=139 SIGSEGV**, no diagnostic —
  the alloc-failure path is also unhandled.
- Same probe at rank-3 `[1,375,1024]` compiles fine (`relu_rank3` OK at H13).

## Expected

A single-op relu probe lowers or refuses with an `h13.*` diagnostic. It must
not allocate unboundedly, and allocation failure must produce an error, not a
SIGSEGV.

## Notes for whoever picks it up

The alloc demand scales with the rank-4 element count in a way the rank-3
case does not show — a full-size materialization before tiling/envelope
rejection would explain both the growth and the crash. Check the H13 relu
schedule/encode path before the unary-envelope gate runs.

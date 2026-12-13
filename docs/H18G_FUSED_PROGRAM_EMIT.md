# H18G fused-program emit (design note)

Status: scoping note, no implementation yet. Written after the M6
batch-K forensics (omarchy-ane receipt `l00-gate0-h18g-fixed3`, 2026-12-13) proved a second,
simpler program shape on live silicon. This note records the shape,
why it matters, and what an emit path would change.

## The two shapes

`compileH18G` today emits **one ANEP matvec program per (row,
column-tile) pair** — `rows * tiles` slot-addressed programs (times
two for a biased linear: each pair also gets one companion add-bias
program; bias handling in a fused emit is a non-goal for this note),
each carrying `taskCount = 2` task records in its section-3 task stream
(`plugins/H14/ANEH14Compiler.mm`, `plugins/H18G/H18GProgram.h`). The
driver retains each program independently, binds it to a resident slot
(`slotCount = 16`, per-slot IOVAs via `slotBase`), and concatenates the
N-wide outputs. This is the distribution model: fine-grained
residency, incremental load, natural dual-engine split.

The M6 batch-K work proved a **fused multi-task program** on the same
silicon: one program whose task stream carries N task records covering
the whole row span (the bench pack `l00-gate0-h18g-fixed3` runs a
64-row matvec as a 7-task stream — section-5 word 11 = 7). One
LOAD_PROGRAM, one retain, one PROCEDURE_CALL runs all rows.

Measured on a live T8152 bench (`l00-gate0-h18g-fixed3` pack, omarchy-ane
receipt #771): K=8 row-batched = **13.86x** vs serial (5018.1us vs
362.1us), bit-exact batch-vs-serial outputs, 16384/16384 nonzero.
Row-batching amortizes the ~350us firmware-ack floor through the
single call — it amortizes *execution*, not launch. (The launch-side
variant, callm front-loading, was measured null the same evening:
0.82–0.97x at N=4..16, converging to parity.)

## Why the fused shape matters

The per-tile package pays one PROCEDURE_CALL per program per decode
step. With ~350us of floor per call, one fused call covering K rows
beats the same K rows issued as K serial calls — measured 13.86x at
K=8 (the serial arm's eight calls each paid the ~350us floor plus the
per-call execution; the batched arm paid one floor). The ratio grows
with K up to the row capacity. For MTP/spec verify (K draft
continuations as rows) this is the decode hot path.

The per-tile shape keeps advantages worth preserving: multi-slot
residency granularity, incremental load of changed weight tiles, and a
clean dual-engine split (tiles split across ane0/ane1). The right end
state is likely **two package kinds** — slot-tiled for residency-
constrained layers, fused for decode-throughput layers — not a
replacement.

## What an emit change touches

- Task stream composition (`H18GProgram.h`): `taskCount` becomes
  per-program variable; emit N task records in one section-3 stream
  with per-task io offsets. The existing td0/td1 writers and the
  K/N-dependent task-variant rules (task0 length by K, task1
  ne-descriptor/dim-word variants by N) already encode the per-task
  record content — the change is repetition + offset arithmetic, not
  new record forms.
- Section-5 word 11 carries the task count; on H18G the multi-task
  store word retargets to `0x80049241` when `sec3[44] > 1` (the
  `hwx2anep.py` `H18G_MT_STORE_WORD` rule — the encoder already emits
  `0x80021242` PE-scatter natively for H18G, so no cross-subtype patch
  is needed in-tree).
- io records / section-1 cover the fused input+output span, not a
  per-tile slice; section-4 BAR binds stay `(6,io),(7,io),(8,sec2)` in
  manifest-ref order — unchanged.
- IOVA layout: the fused program needs one contiguous bufs/text/kern
  span sized for the whole matvec (the `slotBufsSpan`/`slotTextOff`/
  `slotKernOff` helpers generalize to the fused extent); the
  slot-residency table degenerates to one slot per fused program.

## Open questions for the e2e

- Task-count ceiling: fixed3 proves 7 tasks; the maximum task-stream
  records the loader/engine accept is unmeasured. A fused emit for a
  64-row layer may exceed it — worst case the emit falls back to a
  small number of fused programs (e.g., 8 tasks each), still ~8x fewer
  calls than per-tile.
- Driver side: does the batch-K bench harness take the
  fused program as-is, or does call_multi need a row-span argument?
  Current evidence: the pack carries the full row span in its stream;
  the call ran K=4/6/8 from the same program, so the row subset is a
  call-time parameter, not a pack-time one.
- Whether fused programs can co-reside with slot-tiled ones in one
  resident table — likely yes (both are just slot-bound programs) but
  untested.

## Non-goals

- Changing the H18 (subtype-10) hwx emit path — it already produces
  the fused stream; `hwx2anep --h18g` wraps it correctly today.
- Touching `callm` / dual-engine scheduling — orthogonal lever,
  measured separately.

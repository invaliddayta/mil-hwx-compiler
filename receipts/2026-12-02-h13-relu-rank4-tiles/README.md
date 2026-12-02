# H13 relu at [1,256,1500,64]: 16 flat programs instead of the 384,000-program split

2026-12-02. 13-inch M1 (T8103), kernel `7.3.0-lab-nightly`, boot `74428319`.
16-inch M1 Max (T6001), kernel `7.3.0-lab-nightly`, boot `2c246ca1`.

## Change

Relu at the Parakeet pre-encode shape `[1,256,1500,64]` (24,576,000 elements) had no
template, so it rewrote to `maximum(x, 0)` and the 64-lane split: 384,000 programs.

`max(x, 0)` is elementwise, so the logical shape does not matter. A contiguous slice
packed row by row is a valid `{1,375,4096}` surface. A relu whose element count is a
whole multiple of an encoder unary surface (`{1,375,4096}` first, then `{1,1024,375}`)
now compiles to that many programs on the surface's spell (the derived relu rows from
`receipts/2026-12-02-h13-relu-encoder-surface`). Program i binds elements
`[i * 1,536,000, (i + 1) * 1,536,000)` of x and y. All 16 payloads are the same bytes
(`590687c2454ab00e...`, the program PR #64 ran at `[1,375,4096]`). Other relu shapes
are unchanged, and so are the LUT unaries: THEORY.MD still keeps them untiled.

## Device result

`run_tiles_ab.sh`, one queue row per host, one boot each, interleaved. The base package (compiler
b859866, 384,000 programs, manifest about 440 MB) is too big to ship, so `make_plan.py`
proves on the build host that every program of each package runs the same payload on the
next contiguous slice with the same layout. It refuses otherwise and writes `plan.json`
plus the one payload. `relu_tiles_ab.py` packs each slice with numpy, checks that the
packing equals `research/inspect_anec.convert_tensor`, and times send + exec + read per
program (`device`). `wall` is the whole pass, including host packing of 24.5M elements.
warm keeps one handle, and the split's zero constant is sent once, which favors the
base. cold pays `pyane_init` + constant send + exec + read + `pyane_free` per program.

Every pass equals the reference bit for bit over all 24,576,000 elements. The reference
is the measured relu rule `x <= 0 -> +0`: see the signed-zero note in the encoder-surface
receipt. Input seed 20261202, normal x8, with +-0, +-65504, +-6e-8, +-6.1e-5 and +-1. The
output sha256 `f628300f23c2136d...` is the same for base and new on both hosts. Fault
lines were 0 before and 0 after on both.

| Host | Mode | Base (384,000 programs) device | New (16 programs) device | Speedup |
|---|---|---|---|---|
| 13-inch M1 | warm | 10,382.730 ms (n=2) | 7.505 / 11.249 ms (n=10, 10) | ~920x to 1380x |
| 13-inch M1 | cold | 60,908.694 ms (n=1) | 36.335 ms (n=3) | ~1680x |
| 16-inch M1 Max | warm | 15,281.444 ms (n=2) | 14.563 / 18.381 ms (n=10, 10) | ~830x to 1050x |
| 16-inch M1 Max | cold | 65,456.041 ms (n=1) | 31.006 ms (n=3) | ~2110x |

Wall per pass, warm: 13-inch 11,022.466 ms base, 62.586 / 75.974 ms new; 16-inch
15,804.678 ms base, 63.797 / 65.585 ms new. The new wall is mostly the host packing
that both arms share per element.

On both hosts the two new warm blocks differ (13-inch 7.505 and 11.249 ms medians,
16-inch 14.563 and 18.381). The base arm ran between them. The cause is not measured.

Raw results: `m1-13in-20261202T161100Z/` and `m1max-16in-20261202T175950Z/` (host
names and the home path rewritten). The 16-inch row ran after that host answered ssh
again; it had been unreachable from 15:56:50Z.

## Reproduce

```sh
make build/mil-hwxc
build/mil-hwxc --mil probes/relu_rank4.mil --model-root probes --target H13 --output out/new
python3 receipts/2026-12-02-h13-relu-rank4-tiles/make_plan.py out/new plans/new-rank4
```

Build the base package the same way with a b859866 compiler, then reduce it with
`make_plan.py` into `plans/base-rank4`. Stage `relu_tiles_ab.py`, `run_tiles_ab.sh`,
`plans/`, `tools/h13_run_linux.py`, `tools/h13_reference.py`,
`research/inspect_anec.py` and `research/h13_td.py` in one directory on an H13 host,
then run `bash run_tiles_ab.sh`.

# H13 relu at the encoder surfaces: one program instead of the 64-lane split

2026-12-02. 13-inch M1 (T8103), kernel `7.3.0-2-20261110.1-lab-ARCH`, boot `26f08840`.
16-inch M1 Max (T6001), kernel `7.1.12-2-20261103.2-lab-ARCH`, boot `4752e7af`.

## Change

Before this change, H13 had no relu template at `[1,1024,375]` or `[1,375,4096]`.
Relu rewrote to `maximum(x, 0)` and the 64-lane split: 6,000 and 24,000 programs.

Scalar `maximum`/`minimum` and `leaky_relu` at `(64,1,1)` and `(512,1,1)` carry the
silu task words byte for byte (`spell_identity.py`: 0 of 157 words differ; add, mul,
sub and real_div differ). The op lives in the constant section. The encoder-surface
silu captures use the same spell, so relu gets derived rows there and is encoded
with the scalar-maximum constants: clamp low 0, high +inf, both slopes 1.

## Packages

Program sha256: new `[1,1024,375]` `a5c59d7f1f09579a...`, new `[1,375,4096]`
`590687c2454ab00e...`, base 64-lane slice (every one of the 6,000 and 24,000)
`3d73787c1fc04842...`. Rank-4 `[1,1,1024,375]` and `[1,1,375,4096]` relu compile to
the same bytes as the rank-3 forms (literal rank-4 key); only the manifest's logical
shape differs.

## Device result

`run_ab.sh` on each host, one queue row per host, one boot, interleaved. Base =
compiler at b859866; new = this branch. Input: seed 20261202, normal x8, plus +-0,
+-65504, +-6e-8 (subnormal), +-6.1e-5 and +-1. Every pass is checked against the fp16
reference by `tools/h13_run_linux.py`'s compare before it counts. That compare is
by value, so -0 and +0 are equal to it: see the signed-zero note below. Raw JSON and `run.log` are in
`m1-13in-20261202T154514Z/` and `m1max-16in-20261202T154853Z/` (host names and the
home path rewritten to model names and `./`).

| Host | Shape | Mode | Base programs | Base median | New median | Speedup |
|---|---|---|---|---|---|---|
| 13-inch M1 | `[1,1024,375]` | warm | 6,000 | 211.802 ms (n=3) | 0.233 / 0.249 ms (n=20, 20) | ~880x |
| 13-inch M1 | `[1,1024,375]` | cold | 6,000 | 934.190 ms (n=1) | 0.657 ms (n=5) | ~1420x |
| 13-inch M1 | `[1,375,4096]` | warm | 24,000 | 768.551 ms (n=3) | 0.621 / 0.612 ms (n=20, 20) | ~1250x |
| 13-inch M1 | `[1,375,4096]` | cold | 24,000 | 3878.872 ms (n=1) | 1.647 ms (n=5) | ~2360x |
| 16-inch M1 Max | `[1,1024,375]` | warm | 6,000 | 295.698 ms (n=3) | 0.373 / 0.380 ms (n=20, 20) | ~790x |
| 16-inch M1 Max | `[1,1024,375]` | cold | 6,000 | 1212.119 ms (n=1) | 0.909 ms (n=5) | ~1330x |
| 16-inch M1 Max | `[1,375,4096]` | warm | 24,000 | 1196.505 ms (n=3) | 1.144 / 1.104 ms (n=20, 20) | ~1060x |
| 16-inch M1 Max | `[1,375,4096]` | cold | 24,000 | 4803.235 ms (n=1) | 2.172 ms (n=5) | ~2210x |

Warm: one prepared handle per distinct payload (the base reuses one handle for every
slice, its most favorable form); a pass is send + exec + read for every program.
Cold: `pyane_init` + exec + `pyane_free` per program, as `tools/h13_run_linux.py`
`run_package` does. Output sha256 is the same for base and new on both hosts:
`85941af003a4dd12...` (`[1,1024,375]`) and `e15d068b8dee8a23...` (`[1,375,4096]`).
Fault lines (`tm completion failed` / `recovering`) did not change: 40 and 40 on the
13-inch, 27 and 27 on the 16-inch.

## Reproduce

```sh
make build/mil-hwxc
build/mil-hwxc --mil receipts/2026-12-02-h13-relu-encoder-surface/relu_1x375x4096.mil \
  --model-root receipts/2026-12-02-h13-relu-encoder-surface --target H13 --output out/new-1x375x4096
```

Stage `relu_ab.py`, `run_ab.sh`, `tools/h13_run_linux.py`, `tools/h13_reference.py`,
`research/inspect_anec.py`, `research/h13_td.py`, the two `.mil` files under `probes/`,
and the base and new packages under `out/` (`base-<shape>`, `new-<shape>`) in one
directory on an H13 host, then run `bash run_ab.sh`.

## Signed zero

The runner compares decoded floats, and `-0.0 == 0.0`. The device output is not the
reference bit for bit at one element: input element 1 is -0, `tools/h13_reference.py`
returns `max(-0, 0) = -0`, and the device returns +0 under both lowerings. Applying
`x <= 0 -> +0` to the reference reproduces both device shas exactly
(`85941af0...`, `e15d068b...`); keeping -0 gives `584cfb31...` and `f755bb43...`.
Every other element is bit-identical. The base split and the new program agree bit for bit.

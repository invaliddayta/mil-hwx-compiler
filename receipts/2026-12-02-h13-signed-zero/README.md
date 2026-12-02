# H13 maximum, minimum and relu return unsigned zeros

2026-12-02, 13-inch M1 (T8103), kernel `7.3.0-2-20261110.1-lab-ARCH`, boot `3fe16d6d`.

## Why

The relu A/B in `receipts/2026-12-02-h13-relu-encoder-surface` produced device output
that differed from `tools/h13_reference.py` at the one -0 input. The device returned +0
and the reference returned -0, because Python's `max` and `min` return the first argument
on a tie. `tools/h13_run_linux.py` compares by value (`-0.0 == 0.0`, pinned by
`test_exact_fp16_values`), so no gate noticed.

## Measurement

`sz_probe.py` runs three [1,64,1,1] programs: the 64-lane runtime `maximum` (program
sha256 `3d73787c...`, the same bytes the relu split uses), `minimum` (`4329bb12...`) and
the native relu (`c7cc9781...`). It records the raw device bits for each lane next to
the reference bits. Lanes cycle through 12 (x, y) pairs: zeros of both signs, +-1
against zeros, and +-subnormal against zeros. Output is in
`m1-13in-20261202T173856Z/sz_report.json`. Fault lines were 6 before and 6 after.

| x | y | max device | max ref | min device | min ref | relu(x) device | relu ref |
|---|---|---|---|---|---|---|---|
| -0 | +0 | +0 | -0 | +0 | -0 | +0 | -0 |
| +0 | -0 | +0 | +0 | +0 | +0 | +0 | +0 |
| -0 | -0 | +0 | -0 | +0 | -0 | +0 | -0 |
| -1 | -0 | +0 | -0 | -1 | -1 | +0 | +0 |
| +1 | -0 | +1 | +1 | +0 | -0 | +1 | +1 |
| -0 | +1 | +1 | +1 | +0 | -0 | +0 | -0 |
| -2^-24 | +0 | +0 | +0 | -2^-24 | -2^-24 | +0 | +0 |
| +2^-24 | -0 | +2^-24 | +2^-24 | +0 | -0 | +2^-24 | +2^-24 |

(Selected rows. All 12 pairs, with hex, are in the report.) The rule that fits every
lane: compute the value, then a zero result is +0. Subnormals are kept, not flushed.
That is the same rule the reference already applied to `mul` ("unsigned zero
products").

## Change

`_binary` in `tools/h13_reference.py` now applies the unsigned-zero rule to `maximum`
and `minimum` as well as `mul`. Relu and clip evaluate through `maximum`/`minimum`, so
they follow. `tests/test_h13_reference.py::test_h13_maximum_minimum_relu_zero_sign`
pins the measured lanes. It failed before the change (`maximum` gave -0 at lanes 0, 2
and 3).

Not measured, left as they were: add, sub, real_div and the LUT unaries.

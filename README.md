# mil-hwx-compiler

## The projects

Part of the Omarchy on Apple Silicon ecosystem:

- [omarchy-mlx](https://github.com/joshuaswarren/omarchy-mlx) — MLX on the Apple GPU under Linux, and Core ML models on the Neural Engine.
- [omarchy-ane](https://github.com/joshuaswarren/omarchy-ane) — Linux driver for the Apple Neural Engine: DRM kernel modules and libane.
- [metal2vk](https://github.com/joshuaswarren/metal2vk) — translates Metal compute kernels to Vulkan SPIR-V with open tools.
- [mesa-1](https://github.com/joshuaswarren/mesa-1) — Mesa fork carrying the Honeykrisp Vulkan driver work for Apple silicon.
- [omarchy-cluster](https://github.com/joshuaswarren/omarchy-cluster) — one local model split across Macs on macOS and Omarchy Linux.
- [omarchy-apple-dev](https://github.com/joshuaswarren/omarchy-apple-dev) — build and ship iOS apps from Omarchy Linux, no Xcode or Mac.
- [omarchy-egpu](https://github.com/joshuaswarren/omarchy-egpu) — eGPU setup, diagnostics and measured local-inference results on Omarchy Linux.
- [ane-linux-experiments](https://github.com/joshuaswarren/ane-linux-experiments) — Neural Engine on Linux: verified primitives, receipt-backed macOS parity.
- [ane-baremetal](https://github.com/joshuaswarren/ane-baremetal) — runs a Neural Engine program on bare metal, loaded over the m1n1 debug USB, no OS.
- [coreglass](https://github.com/joshuaswarren/coreglass) — profiler that shows where local inference loses speed on Apple Silicon Linux.
- [omarchy-inference-fleet](https://github.com/joshuaswarren/omarchy-inference-fleet) — reproducible, pinned single-node MLX inference baselines.
- [remnic](https://github.com/joshuaswarren/remnic) — local-first memory and context for AI agents.
- Platform upstream: [omarchy-mac](https://github.com/omacom/omarchy-mac) — Omarchy on Apple Silicon Macs.

`mil-hwxc` compiles textual MIL into programs for the Apple Neural Engine.
MIL is Core ML's intermediate language.
The compiler writes ANEC packages for H13 and H14, HWX objects for H16G through H18, and ANEP packs for H18G.
It never calls Apple's compiler or any Apple tool.

## What it does and who it is for

macOS compiles models onto the ANE with private tools.
Those tools do not exist on Linux.
This compiler is the Linux side of that pipeline.
It reads the MIL that Core ML tools emit.
It writes packages for [omarchy-ane](https://github.com/joshuaswarren/omarchy-ane), the open ANE driver stack, to load and run.
On an M1 running Omarchy, H13 packages from this compiler run on the ANE.

People who study ANE program formats are the other audience.
The parity tests compare emitted bytes with decoded reference programs.
[docs/ane/README.md](docs/ane/README.md) records what that decoding work found.

Inputs, outputs, and weights are fp16 with static shapes.
The supported operations are add, mul, sub, real_div, relu, clip, conv, matmul, and linear.
Softmax and layer_norm are supported, and so are the three reduce ops.
reshape, squeeze, and expand_dims round out the set.
A shape outside a backend's verified envelope is refused with a named error, such as `h13.conv-outside-envelope`.
The compiler does not guess.

## Supported targets

| Target | Chip | Output | Device runs |
| --- | --- | --- | --- |
| H13 | M1 | ANEC package, or HWX with `--format hwx` | Runs on Linux M1 hardware through omarchy-ane. Eight elementwise programs built by this compiler ran on a 13-inch M1 and an M1 Max through omarchy-ane. Each was bit-exact on 64 of 64 lanes ([receipt](receipts/2026-10-11-h13-elementwise-m1/)). The compiler pins H13 matvec packages for K=N=256, 512 and 1024 (1, 1 and 5 programs); device runs for 256 and 512 through `ane-run --check matvec` failed before numerical comparison ([run record](receipts/2026-10-12-h13-matvec-m1/README.md)). The 512 program then passed on an M1 Max with a gate that reads its channel layout, every lane inside a 2 ulp or 4 condition-unit band ([receipt](receipts/2026-10-13-h13-matvec-k512-m1max/README.md)). The 256 program is refused at load and the 1024 package has five programs; neither has run. |
| H14 | M2 | ANEC package, or HWX with `--format hwx` | Matches decoded Apple output byte for byte. Eight elementwise programs built by this compiler ran on an M2 Max through omarchy-ane. Each was bit-exact on 512 of 512 lanes ([receipt](receipts/2026-10-10-h14-elementwise-m2/README.md)). Matvec programs at K = N of 256, 512 and 1024 also ran on an M2 Max, every lane inside a 2 ulp or 4 condition-unit band ([receipt](receipts/2026-10-11-h14-matvec-m2/README.md)). So did the six non-square matvec shapes of 256, 512 and 1024 ([receipt](receipts/2026-10-13-h14-matvec-nonsquare-m2/README.md)). Matvec programs with 2, 8 and 64 rows ran too: 21 of 27 passed `ane-run`'s check and the six non-square 64-row shapes, which it refused, were compared off the device ([receipt](receipts/2026-10-13-h14-matvec-rows-m2/README.md)). Of 23 unary programs (abs, exp, gelu, leaky_relu, rsqrt, sigmoid, silu, sqrt, tanh), 21 met their preregistered accuracy bound and exp did not ([receipt](receipts/2026-10-13-h14-unary-m2/README.md)). Other larger H14 programs have not run from this backend |
| H16G | M4 | HWX object | Research compiler. Exercised by the macOS hardware tests in `tests/` |
| H17 | A18, A18 Pro and M5 | HWX object, oracle-parity targets | Emits Apple's exact HWX for 165 decoded elementwise, unary and scalar-constant points and for the 36 decoded constant-weight matmul geometries (rows 1, 2, 8 or 64; K and N each 256, 512 or 1024; `transpose_y` either way, or a bias-free `linear`), with the packed weight in `__KERN_0`. Refuses every other shape by name. Byte parity only; not run on a device |
| H18 | A19 and A19 Pro | HWX object, oracle-parity target | Matches 167 decoded points byte for byte, including the two `elu` points at fp16 `alpha` 1.0, and the same 36 constant-weight matmul geometries as H17. The M6 uses the separate H18G target. |
| H18G | M6 (T8152) | ANEP pack for `run_prog` | Supports one fp16 `[1,256] × [256,256]` constant matmul with both transpose flags false. The compiler output ran on the M6 and matched all 256 CPU results bit for bit ([device run](https://github.com/joshuaswarren/mil-hwx-compiler/pull/41)). |

## Install

### Omarchy package

```sh
omarchy pkg add mil-hwx-compiler
```

The package builds from the release tag.
It installs the compiler as `/usr/bin/mil-hwxc`.

### From source on Linux

Install clang, clang++, lld, cmake, ninja, make, pkg-config, git, and python3.
Add the dev headers for libffi, libxml2, ICU, OpenSSL, and zlib.
Then run:

```sh
git clone https://github.com/joshuaswarren/mil-hwx-compiler.git
cd mil-hwx-compiler
scripts/verify-linux-compiler.sh all
```

The first run builds pinned libobjc2 and GNUstep Base into `~/.local/mil-hwx-gnustep`.
That run takes longer.
Nothing needs root.
Set `GNUSTEP_PREFIX` to put the toolchain somewhere else.
The script builds the compiler and runs the software tests.
It also emits sample HWX files for inspection.

### From source on macOS

Install the Xcode Command Line Tools with `xcode-select --install`.
Then run:

```sh
make build/mil-hwxc    # build the compiler
make test              # run the full macOS suite
```

## Quick start

Write a small MIL program, and compile it for the M1:

```sh
cat > /tmp/add.mil <<'MIL'
program(1.3)
[buildInfo = dict<string, string>({})]
{
  func main<ios18>(tensor<fp16, [1,64,1,1]> a, tensor<fp16, [1,64,1,1]> b) {
    tensor<fp16, [1,64,1,1]> y = add(x = a, y = b)[name = string("sum")];
  } -> (y);
}
MIL
mkdir -p build/add
./build/mil-hwxc --target H13 --mil /tmp/add.mil --model-root /tmp --output build/add
```

`build/add` now holds `manifest.json` and one ANEC program, `program-0.anec`.
You can compile the checked-in conv and ReLU fixture the same way.
That path gives you an H16G HWX object:

```sh
./build/mil-hwxc --mil tests/fixtures/conv_relu.mil \
  --model-root tests/models/conv_relu --output build/conv-hwx
```

That writes `build/conv-hwx/program-0.hwx`.
H16G is the default target, so the flag is optional there.

## Usage

```text
usage: mil-hwxc --mil FILE --model-root DIR --output DIR
                [--target H16G|H13|H14|H17|H18|H18G] [--format anec|hwx|anep]
                [--schedule per-op|chain] [--input FILE (H18G only)]
```

`--target` picks the backend.
The default is H16G.
H13 and H14 write ANEC packages unless `--format hwx` says otherwise.
H18G writes `program-0.anep` and a manifest with the `run_prog` load settings.
Pass `--input x.fp16` with 256 little-endian fp16 values. The pack embeds that input.
`--schedule` applies to H13 and H14.
The default, `per-op`, emits one program per operation.
`chain` fuses a supported producer into a following `relu`.
The pair then becomes one program with no intermediate buffer.
`--model-root` is the directory where `BLOBFILE` constants resolve.
For the fixtures, that is their `tests/models` directory.
The output directory must be absent or empty.

For targets other than H18G, each run writes `manifest.json` and one `.anec` or `.hwx` file per program.
That manifest lists each tensor's shape, byte count, and role.
It also lists the dispatch plan and each program's bindings.
A runner can drive the package without parsing programs.

| Operation | Accepted shapes |
| --- | --- |
| add, mul | Two matching fp16 tensors, or a tensor plus a fp16 constant. Rank-4 NCHW pairs also broadcast per channel, by space, by scalar, or by batch |
| sub, real_div | One runtime input and one same-shape constant. The host folds the constant |
| relu, clip | Any positive static shape. Clip takes fp16-exact finite `alpha` and `beta` |
| conv | Rank-4 NCHW. Kernels 1 and 3, and stride 1 or 2. Groups 1, 4, or depthwise. At stride 1: channels 64 to 1024, space 1 to 64 |
| matmul, linear | Constant weight `[K,N]` or `[N,K]`, or two runtime inputs in attention's shape, on the decoded grids |
| softmax | Constant axis over covered flat, sequence, spatial, and attention-score shapes |
| layer_norm | Constant axes, `epsilon` of 1e-5, no `gamma` or `beta` |
| reduce_sum, reduce_max, reduce_mean | Constant axes, `keep_dims` either way, never over the batch axis |
| reshape, squeeze, expand_dims | Constant shapes with equal element counts. Emits no program |

Anything else fails with a named `*-outside-envelope` error.
The decoded grids that define each envelope live in `plugins/H13/` and `plugins/H14/`.
The parity suites in `tests/` pin them.

### Running on an M1 under Linux

omarchy-ane provides the ANE kernel module and the libane library.
`tools/h13_run_linux.py` checks a package against the MIL and dense fp16 inputs.
Then it runs the package:

```sh
python3 tools/h13_run_linux.py build/add --mil /tmp/add.mil --model-root /tmp \
  --input a=a.fp16 --input b=b.fp16 --output y=sum.fp16 --dry-run
```

`--dry-run` runs every check and prints the dispatch plan.
It does not touch the device.
Native runs drop that flag and add `--deadline-seconds`, which bounds the wait per dispatch.
`--benchmark-json PATH` adds a timing report gated on correct outputs.
`tools/h13_reference.py` evaluates the accepted MIL subset on the host.
You can use it to make reference outputs without a device.

### Tests

| Command | What it checks |
| --- | --- |
| `make test-h13` | H13 encoding, serialization, and the CLI, host-only |
| `make test-h13-parity` | H13 output byte-equal to decoded Apple oracles. 891 cases at v0.1.0 |
| `make test-h14-parity` | H14 output byte-equal to decoded Apple oracles. 718 cases at v0.1.0 |
| `make test-h14-exp-model` | A model of the H14 `exp` program against saved M2 Max output. Needs NumPy, so it is not part of `make test` |
| `make test-h17-parity`, `make test-h18-parity` | H17/H18 elementwise, unary, scalar-constant and constant-weight matmul HWX byte-equal to decoded Apple oracles, plus named refusals, a nonuniform-weight `__KERN_0` packing check, and the `transpose_y=false`, `linear` and surface-name forms. 165 + 36 H17 cases, 167 + 36 H18 cases. Not device-run |
| `scripts/verify-linux-compiler.sh all` | Build, software tests, emission, and hygiene on Linux |
| `make test` | The full macOS suite |

## How it works

The compiler parses MIL into a graph.
It then simplifies the graph in a few passes.
A per-target backend packs each op into the ANE's task descriptors and constant sections.
It writes the programs into an ANEC container or an HWX object.

Apple does not document these formats.
The layouts come from decoding programs that Apple's own compiler produced.
The parity suites recompile every decoded oracle in the corpus.
They require task words, tensor descriptors, and constant sections to match byte for byte.
That is the only correctness bar for formats with no spec.
Geometry the corpus does not cover stays unimplemented.

## Troubleshooting

The Linux bootstrap prints a missing build tool or dev package by name.
Install it, then rerun `scripts/verify-linux-compiler.sh`.

On Linux, run the suites through the verify script.
Parts of the default `make` target need Apple frameworks such as CommonCrypto.
Those exist only on macOS.

A refusal like `h13.matmul-outside-envelope` is a scope statement, not a bug.
The shape falls outside the verified envelope for that operation.

## Contributing

Issues and pull requests are welcome.
Before you submit, run `scripts/verify-linux-compiler.sh all` on Linux.
On macOS, run `make test`.
Cover any new envelope with a parity case.
[docs/ane/README.md](docs/ane/README.md) is the project's ANE knowledge base.
[DISCLAIMER.md](DISCLAIMER.md) states the project's scope.

## License

MIT.
See [LICENSE](LICENSE).

## Contributors

Everyone credited so far: [CONTRIBUTORS.md](CONTRIBUTORS.md).

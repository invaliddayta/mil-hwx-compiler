# H18 container gap: the 16 KB tail is a stale-tool artifact; residual diff is the invocation log

Dispatch (Main, G708 follow-up): find what Apple's 16 KB tail extent holds,
emit it, and get whole-file sha256 = `94454332…` for the mul case.

## Verdict on the oracle sha: unreachable by design

- The oracle record's `hwx_sha256` targets a **65536-byte** blob minted by an
  older build of `/tmp/h13-oracle/bin/ane-compile-hwx` (recorded tool sha
  differs from the binary on the Studio now).
- A fresh capture of the same `binary_mul_1x256x1x1` MIL produces **49152
  bytes — identical size to our emit**. There is no 16 KB tail today; it was
  one extra 0x4000 page in the older tool's layout. A zero-page insert at
  every offset never reproduces the recorded sha.
- The recorded sha is doubly unreachable: Apple's cmd8 metadata is an
  **invocation log** — `zin_ane_compiler v9.509.0`, ModuleBundleName
  `com.apple.ANECompilerFramework`, ~50 compiler flags, and the literal argv
  `-i /tmp/g708/cap/model.mil -o /tmp/g708/out/model.hwx`. The oracle record
  redacts those paths, so no emit can reconstruct the bytes the sha covers.

## What the tail is, with evidence

Live capture (`ane-compile-hwx /tmp/g708/cap /tmp/g708/out`, Studio, this
build): 14 load commands, text at 0x4000, zero-filled constant section, EOF
0xC000. Our emit has the same 0xC000 extent. The oracle's extra page sat
between the command region and text in the old build.

## Emit gaps closed (branch `w7W/h18-emit-gaps`, `ffcd339`)

Diff vs the fresh Apple blob, before/after this change:

- buffer_reference names `input0/output0/input1` → MIL names `x/z/y`
  (surface-name sort already correct; names now flow to binding
  symbol+shortName)
- output tensor descriptor symbol `y` → `y@output` (inputs stay bare)
- tensor descriptor record size 0xd50 → 0xd48 (short names shrink the
  tail string block)
- symtab 3 symbols → 29: fixed element-type catalog `void:t1=1` …
  `int4:t23` (n_type 0x80) + one `name:tR=ar1;0;<n>;R+1=s<batch>n:ar1;0;<c>;
  R+2=s<plane>c:ar1;0;<h>;R+3=s<row>h:ar1;0;<w>;R+4=s<elem>w:<code>` record
  per surface (n_type 0x20, R = 24+5·sortedIndex, n_desc = R&0x1f — 34→2
  confirmed against the second capture)
- `__TEXT` segment flags bit 2 now set for h17/h18 (live tool writes 4)
- `__text` reloff = 0 when nreloc = 0 (was pointing past the string table)
- task stream word 0 bit 0 set on h17/h18 (live tool stamps it; decoded
  templates carry 0)

Result: **all bytes 0x20..0x33ef are byte-identical** to the live Apple emit
(every segment, buffer_reference, program descriptor, all three tensor
descriptors), and the symtab string table is byte-equal for both captured
shapes (0x2dd bytes, mul 1x256 and 1x512). H14/H17/H18 oracle parity suites
all pass unchanged (722/165/165).

## Remaining diff, named

1. cmd8 payload (0x33f8..0x3b37): ours is 0x48 B `research_hwx_compiler v1 /
   Target: h18`; Apple's is 0x748 B provenance log (version, bundle name,
   flag set, argv). Invocation-bound — honest emit cannot clone Apple's argv
   or its flag defaults verbatim. Possible follow-up: emit our own
   name+argv in the same textual shape.
2. sizeofcmds / symtab-stroff / downstream file offsets: all derived from
   the metadata record's size. They match byte-for-byte iff the metadata
   cmdsize matches (0x748); padding to a fixed size was rejected as
   case-specific.
3. The oracle's recorded 65536-B extent + sha: stale-tool artifact, above.

## Reproduction

- Captures: `ssh macstudio /tmp/h13-oracle/bin/ane-compile-hwx <capdir>
  <outdir>` (needs model.mil + weights.bin in capdir). Mul capture at
  /tmp/g708/out/model.hwx (49152 B); a [1,512] variant and a 2-op chain also
  captured at /tmp/g708/out3, /tmp/g708/out2 — note out2/out3 carry Apple
  arch code 4 (the tool's default target), not h18 (0xa).
- Emit: `./build/mil-hwxc --mil model.mil --model-root . --output out
  --target H18 --format hwx`.
- Diff harness: byte-range walk in the session log; symtab decode at
  LC_SYMTAB +8 (`symoff/nsyms/stroff/strsize`).

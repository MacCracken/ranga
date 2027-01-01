# ranga — Current State

> Refreshed every release. CLAUDE.md is preferences/process/procedures
> (durable); this file is **state** (volatile).

## Version

**2.5.3**: what salai's port asked for, the second part.
- **Scaling and transforms round to the nearest byte**
  ([ADR 011](../adr/011-sampling-rounds-to-the-nearest-byte.md)): `resize`, `affine_transform` and
  `perspective_transform` with the bilinear and bicubic filters. They dropped the fraction, as Rust
  does. `resize` decides each byte on the exact value, and its bicubic filter takes a quarter of
  the time that it did.
- **`oklab_to_srgba`** is new: the bytes nearest to an Oklab colour.
- Three items move from Parity to Improved. No dependency or pin changed.

**2.5.2**: what salai's port asked for.
- **Oklab is the f32 nearest to the exact result, both ways**
  ([ADR 010](../adr/010-oklab-is-the-nearest-f32.md)). In f32s, as Rust has it, two thirds of the
  results missed that, and every grey had a tint.
- Three items move from Parity to Improved. No API, dependency or pin changed.

**2.5.1**: the two issues that kiran's port filed.
- **Greys stay as they are, and pictures don't get darker.** Nine f32 filters round to the
  nearest byte where they dropped the fraction, as Rust does
  ([ADR 009](../adr/009-the-f32-filters-round-to-the-nearest-byte.md)): `contrast`,
  `saturation`, `vibrance`, `color_balance`, `channel_mixer`, `auto_white_balance`,
  `vignette`, `unsharp_mask` and `noise_gaussian`. Their results move by 0 or +1.
- **A blur takes a twentieth of the time that it did, `contrast` a sixth and `hue_shift`
  three fifths,** with the same bytes, but for contrast's rounding. A blur keeps 2 · radius + 1 lines of f32s instead of the whole
  picture.
- Eight items move from Parity to Improved. No API, dependency or pin changed.

**2.5.0**: opens milestone 2.5.x, "GPU", on cyrius 6.7.24.
- **GPU compute runs on NVIDIA.** mabda compiles ranga's SPIR-V to SM75 since its 4.4.0,
  so native NVIDIA joins native AMD in `gpu_context_supports_compute`
  ([ADR 005](../adr/005-gpu-compute-runs-only-on-native-amd.md), amended). wgpu and every
  other backend are still refused. ranga 2.5.0's own binaries have not been run on an
  NVIDIA card: see [Tests](#tests).
- **`gpu_resize` runs `SF_BILINEAR` and `SF_BICUBIC`,** both on the bilinear kernel, as
  Rust did.
- **Three GPU leaks are closed,** and an allocation that fails while a kernel is being
  built, or while mabda places it, is `RG_GPU_ERR_BUFFER_OP`. It could give a wrong module
  or claim that the backend is unsupported.
- **The transitions, the gradients, `equalize`, `auto_levels`, `vibrance` and `contrast`
  take 2 to 9 times less CPU time.** Part of that is the toolchain and part is inlining
  ranga's per-channel helpers: see [Performance](#performance). No CPU output changed.
- **Both issues in `issues/` are closed** and archived, the colour-name clash with hisab
  included: hisab renamed its four functions in 3.6.0, and `tests/hisab_names.tcyr` holds
  the two apart.
- **The repository has its LICENSE file,** which the README already linked to.
- Dependencies: prakash 2.16.0, ai-hwaccel 2.6.0, mabda 4.5.4. The parity counts do not
  move.

**2.4.0**: milestone 2.4.x, "surface completion". Outside the GPU layer every MISSING
and PARTIAL parity item is ported.
- **serde:** JSON codecs for all 14 types Rust derived serde on
  ([ADR 008](../adr/008-serde-codecs-are-json-in-serde-json-form.md)). They match
  serde_json 1.0.151 byte for byte on encode and decision for decision on decode,
  checked by the oracle against serde_json itself. Decoded numbers are correctly
  rounded, where serde_json's default parser is best effort.
- **`lut3d_from_cube`:** Rust's parser, with its exact grammar and correctly rounded
  f32s. It honours `DOMAIN_MIN`/`DOMAIN_MAX` and reads Resolve's
  `LUT_3D_INPUT_RANGE`, both of which Rust got wrong
  ([ADR 007](../adr/007-cube-domain-is-honoured.md)).
- **The record surface:**
  - Clone and PartialEq wherever Rust derived them;
  - setters for every pub field;
  - ICC profile constructors;
  - `pixel_buffer_into_bv`;
  - the Rust spectral names.
- **Breaking:** `bv_*` is now `rg_bv_*` and `xorshift64_*` is private
  ([ADR 006](../adr/006-bytevec-is-rg-bv-and-xorshift-is-private.md)), and
  `icc_lut_profile_curve_len` takes a channel.
- Parity is now 225 / 21 / 28 / 9 / 14 / 6, and every one of the 14 MISSING items is
  GPU.

**2.3.3**: closes milestone 2.3.x.
- **NVIDIA is guarded:** compute runs only on the native AMD backend
  ([ADR 005](../adr/005-gpu-compute-runs-only-on-native-amd.md)). On NVIDIA or wgpu
  every `gpu_*` operation returns UNSUPPORTED before any SPIR-V or pixel data is
  uploaded. The new `gpu_context_supports_compute` says so up front.
- **`tests/gpu_nvidia.tcyr`:** passes 53 of 53 on `chew` (GTX 1660 SUPER) with a
  clean kernel log, and prints SKIPPED elsewhere.
- **The GPU test helpers fail instead of segfaulting** after a failed dispatch.
- **prakash 2.15.2:** a ranga build has no compiler warnings left, and distlib no
  longer reports `num_fft`.
- cyrius 6.7.18, mabda 4.2.0 and ai-hwaccel 2.5.6 are still the newest releases.

**2.3.2**:
- **`bilateral`:** rounds its weighted mean instead of truncating it
  ([ADR 004](../adr/004-bilateral-rounds-its-weighted-mean.md)). The mean error is
  0.00 (it was −0.47) and the worst 0.50 (it was 1.00). A uniform image now survives
  exactly, where it used to come back a count dark in 1,423 of 3,072 cases. The
  speed is unchanged.
- **NVIDIA, checked on hardware for the first time:** a GTX 1660 SUPER (`chew`,
  nouveau + NVK, SM75).
  - Context and buffers work.
  - Compute doesn't: mabda 4.2.0 takes SASS, not SPIR-V. ranga's SPIR-V runs as
    machine code and nouveau kills the channel.
  - Four mabda issues filed (roadmap 2.3.x).

**2.3.1**: closes two of the three items 2.3.0 left open.
- **Blur:** Rust's blur darkening is fixed in Cyrius, not kept. The separable blurs
  keep an f32 intermediate and round once
  ([ADR 003](../adr/003-blur-keeps-an-f32-intermediate-and-rounds-once.md)). They
  are unbiased (mean error 0.00 against −1.00 before, worst 0.50 against 1.94), a
  uniform image survives exactly, and they are 12% faster.
- **GPU benchmarks:** Rust's 26 are `tests/gpu.bcyr` and run on the dev host's
  Radeon Vega iGPU. Five print `MISSING` because their operations are not ported
  (2.5.x).
- **NVIDIA:** stays open, because the dev host has no NVIDIA card.

**2.3.0**: milestone 2.3.x, "verification parity". The port now carries Rust 1.0.1's
whole verification surface outside the GPU benchmarks: the 8 fuzz targets (`fuzz/`,
run by CI under allocator redzones), the 31 properties, all 123 integration,
edge-case, Photoshop, visual-regression and spectral tests, and the 108 CPU
benchmarks on Rust's workloads. The oracle runs in CI, and `tests/oracle_golden.tcyr`
holds Rust's outputs for its 53 exact groups, so the evidence survives `rust-old/`.
`src/` is unchanged. It found one inherited Rust defect, the blur darkening, which
2.3.1 fixed.

**2.2.0**: milestone 2.2.x, "bit-exact again". `scripts/oracle` checks the port
against the Rust 1.0.1 crate on identical inputs: 2.1 million values, and every
output boundary of the f32 → byte conversions over all of [0, 1]. After this
release every CPU computation the oracle covers matches Rust bit for bit. The
exceptions are three f32 fields that go through libm transcendentals, which differ
by ≤ 2 ULP and are accepted by ADR 002 (glibc's `sinf`/`cosf`/`powf` are not
correctly rounded). The six remaining SUSPECT parity items are all GPU (2.5.x).
`resize_nearest` is about 3× faster.

**2.1.2**: closes out the toolchain bumps with a P(-1) review
([`docs/audit/2026-11-02-audit.md`](../audit/2026-11-02-audit.md)). It fixes:
- two ICC parse regressions caused by cyrius 6.6.7's `fl_alloc(0)` returning 0;
- a trig guard the toolchain had outgrown, which made `affine_rotate(1e20)` NaN;
- the last compiler warnings in ranga's own code.

It also moves prakash to 2.15.1, removes two unused lib files, rewrites the bench
script for Cyrius and collapses the CI lint gate into one strict call. A
cross-toolchain diff shows that the bumps changed no ranga byte output except
one, which they fixed (a 1e25° gradient), plus 1–2 ULP of ICC `pow` churn.

**2.1.1**: toolchain `6.7.9` → `6.7.18`, with the optional deps at their latest
releases: prakash 2.15.0, ai-hwaccel 2.5.6 and mabda 4.2.0. One source change was
required: `src/icc.cyr`'s private `_TC_SIZE` is renamed `_ICC_TC_SIZE`, because the
6.7.18 stdlib `lib/bayan.cyr` declares a const of the same name and 6.7.18 refuses
the clash. No public name changed. The compiler warnings are the same set as 2.1.0.

**2.1.0**: toolchain `6.6.20` → `6.7.9`, the first pin on the 6.7 language minor.
The optional deps moved to the releases that pin that line: prakash 2.11.0 and
mabda 4.2.0. ai-hwaccel stays at 2.4.2 because it has no release between 6.6.20
and 6.7.9. `src/` and `tests/` are untouched, and the compiler warnings are the
same set as 2.0.4.

**2.0.4**: toolchain `6.6.9` → `6.6.20`, and the optional deps moved to the
releases that pin that line: prakash 2.10.1, ai-hwaccel 2.4.2 and mabda 4.1.7 (mabda
has no 6.6.20 release; 4.1.7 pins 6.6.18). `src/` and `tests/` are untouched. One new
compiler warning appears, at `src/blend.cyr:143` (see the CHANGELOG).

**2.0.3** — toolchain `6.6.2` → `6.6.9`, and one test input corrected: the negative
fade factor in `tests/gpu_kernels.tcyr` was written `0 - 1.0`, an INTEGER subtraction
of 1.0's bit pattern that passed -4.0 where the row (and its message) meant -1.0. It is
`-1.0` now (unary minus flips the sign bit of a float literal since cyrius 6.6.8). The
row's expectations are unchanged: every negative factor clamps to zero. `src/` is
untouched. (2.0.2 moved the pin 6.5.33 → 6.6.2 and migrated to the `Result` value form.)

**2.0.1** — a maintenance release on top of the Cyrius port. The Rust line
ended at 1.0.1 and is preserved at `rust-old/` as the parity oracle, following
the AGNOS precedent that a port bumps major without resetting the series.
2.0.1 moves the toolchain pin and the optional-dependency pins; `src/` is
untouched.

## Toolchain

- **Cyrius pin**: `6.7.24` (in `cyrius.cyml [package].cyrius`, since 2.5.0)

The pin is the single source of truth — CI reads it out of the manifest and
hands it to the upstream installer, so bumping it here is what moves CI. Before
2.0.1 the pin said 6.5.31 while the local wrapper was already 6.5.33, and every
build printed a drift warning; the two now agree.

## Source

Rust reference: **13,958 lines** at `rust-old/src` (frozen — the parity oracle,
do not edit), of which `gpu/` is 4,047.

Cyrius port: **15,247 lines** across 24 modules plus `main.cyr`, bundled to
`dist/ranga.cyr` (15,119 at 2.5.1, 14,889 at 2.5.0, 14,803 at 2.4.0, 12,035 across 21 at 2.3.3). 2.4.0 added
`decimal.cyr`, `cube.cyr` and `serde.cyr`.

| Module | Lines | Ported from |
| --- | ---: | --- |
| `error.cyr` | 237 | `error.rs` |
| `bytevec.cyr` | 223 | — (internalized, see plan §3) |
| `simd_u8.cyr` | 631 | — (hand-encoded SSE2 kernels) |
| `pixel.cyr` | 520 | `pixel.rs` |
| `color.cyr` | 1,412 | `color.rs` |
| `composite.cyr` | 728 | `composite.rs` |
| `histogram.cyr` | 520 | `histogram.rs` |
| `transform.cyr` | 1,015 | `transform.rs` |
| `filter_point.cyr` | 675 | `filter.rs` (split) |
| `filter_kernel.cyr` | 1,124 | `filter.rs` (split) |
| `decimal.cyr` | 486 | — (exact decimal↔float: what core::num and ryu/zmij gave Rust) |
| `cube.cyr` | 402 | `filter.rs` (`Lut3d::from_cube`) |
| `blend.cyr` | 351 | `blend.rs` |
| `convert.cyr` | 482 | `convert.rs` |
| `icc.cyr` | 1,347 | `icc.rs` |
| `serde.cyr` | 1,267 | the serde derives on 14 types, as JSON (ADR 008) |
| `spectral.cyr` | 168 | `spectral.rs` (optional) |
| `hwaccel.cyr` | 211 | `hwaccel.rs` (optional) |
| `gpu_spirv.cyr` | 690 | — (SPIR-V emitter; no Rust counterpart) |
| `gpu_kernels.cyr` | 886 | `gpu/shaders.rs` → SPIR-V (12 kernels, for 11 of the 14 ops) |
| `gpu_shaders.cyr` | 877 | `gpu/shaders.rs` → WGSL (all 21; nothing dispatches them, see Parity) |
| `gpu_pipeline.cyr` | 594 | `gpu/pipeline.rs` (14 ops; 11 on native AMD and NVIDIA; no `GpuChain`) |
| `gpu_context.cyr` | 453 | `gpu/context.rs` (optional) |
| `gpu_buffer.cyr` | 137 | `gpu/buffer.rs` (optional) |
| `main.cyr` | 15 | — |

Every `gpu/` file has a Cyrius counterpart, but `pipeline.rs` is not fully ported.
`GpuChain` is missing, and `gpu_blend`, `gpu_noise_gaussian` and `gpu_gaussian_blur`
are stubs. See [Parity](#parity).

### Bundles

Line counts are the ones `cyrius distlib` reports.

| Bundle | Lines | Contents |
| --- | ---: | --- |
| `dist/ranga.cyr` | 11,420 | core, no external deps |
| `dist/ranga-spectral.cyr` | 11,588 | core + `spectral.cyr` (needs prakash) |
| `dist/ranga-hwaccel.cyr` | 11,631 | core + `hwaccel.cyr` (needs ai-hwaccel) |
| `dist/ranga-gpu.cyr` | 15,057 | core + the six `gpu_*` modules (needs mabda 4.4.0 or later and cyrius 6.7.21 or later) |

At 2.4.0 each bundle gained 2,748 lines: the three new modules and the record surface.
The `.deps` sidecars did not change then, nor at 2.5.0, 2.5.1, which adds 230 lines, 2.5.2, which adds 128, or 2.5.3, which adds 204.

A toolchain older than 6.7.23 still builds the core bundle, but ignores 12 of the 26
`#inline` marks added at 2.5.0 and prints a warning for each. The gpu bundle needs 6.7.21,
whose stdlib gave `fl_allocator` and the `vec_*_a` functions the context's caches use.

All four `.deps` sidecars are regenerated by `cyrius distlib`, which (since 6.6.20)
compile-verifies each one and trims it to the leaves that bundle needs: `ranga.deps`
is math, ganita, freelist and string (29 leaves through 2.0.3). The hwaccel and gpu
sidecars are three leaves each as of 6.7.18. The spectral one is `freelist` alone since
2.3.3 (prakash 2.15.2), down from sakshi, ganita and freelist. Each bundle opens with a `# Requires`
block that includes those same leaves. The bundle bodies did not change at 2.0.4,
and at 2.1.0 (6.7.9) only the `# Version:` line moved. At 2.1.1 (6.7.18) the body
changes only by the `_TC_SIZE` → `_ICC_TC_SIZE` rename, and distlib drops `freelist`
from the hwaccel sidecar and `math` from the spectral one.

At 2.3.0 only the `# Version:` line moved: `src/` is unchanged. At 2.3.1 each bundle gains
20 lines, the blur passes' f32 intermediate (ADR 003), and at 2.3.2 another 12, the
bilateral rounding (ADR 004). At 2.3.3 the gpu bundle gains 41, the NVIDIA guard
(ADR 005), and the spectral bundle 1, a rewritten comment.

Up to 2.3.2, `cyrius distlib` warned that `num_fft` was undefined in
`ranga-spectral.cyr`. The name came from prakash's 2D-FFT surface. prakash 2.15.2
moved that surface into its own `prakash-fft` bundle, and the warning is gone.
The sidecars were written empty for profile bundles through 6.5.27, a bug that was
filed upstream and fixed there.

The 2.0.1 bundles differ from the 2.0.0 bundles in exactly one line each: the
`# Version:` header. `cyrius distlib --check` compares bytes, so a version bump
alone makes them stale and they must be regenerated with `cyrius distlib --all`
before the tag.

## Tests

**3,156 assertions across 27 suites, 0 failures, on an AMD host** (3,119 at 2.5.2; 3,101 at 2.5.1; 3,082 at 2.5.0; 2,839
across 26 at 2.4.0; 2,268 across 24 at 2.3.3; 1,971 across 19 at 2.2.0). 208 of them are GPU
assertions that run only when an AMD or NVIDIA context opens: 23 in `gpu.tcyr`, 50 in
`gpu_kernels.tcyr`, 127 in `gpu_pipeline.tcyr` and 8 in `gpu_spirv.tcyr`. A host without
one, such as CI, prints `SKIPPED: N hardware assertions` for each suite and runs the
other 2,911. On a GPU host each count is asserted, so it cannot drift.

**No host skips the compilers.** `gpu_kernels.tcyr` compiles all twelve kernels with
mabda's GFX9 and SM75 back ends, which need no GPU, and checks how many buffers each one
binds. `gpu_goldens.cyr`, run by `gpu_pipeline.tcyr` and `gpu_nvidia.tcyr`, compares every
operation with mabda's stored outputs on a whole 61×67 image.

**On NVIDIA, 2.5.0 is not run yet.** `gpu_nvidia.tcyr` opens
`gpu_context_new_nvidia` and nothing else, so elsewhere it is 1 assertion and a SKIPPED
line. Its 84 hardware assertions cover the context, a buffer round trip, every native
operation with the AMD suites' pixels, and the goldens. The other four GPU suites open
an AMD context first and an NVIDIA one otherwise, so on `chew` (GTX 1660 SUPER) they run
on that card. From a dev host, build each one and copy it over (the binaries are static):

```sh
for t in gpu gpu_spirv gpu_kernels gpu_pipeline gpu_nvidia; do
    cyrius build tests/$t.tcyr build/$t
done
```

On `chew`, each should end in `0 failed` with no SKIPPED line: 78, 75, 135, 183 and 85
assertions, and nothing new from nouveau in the kernel log. What stands in for that run
today: mabda 4.5.4 compiles all twelve modules for SM75 to the same bytes as the copies
of ranga's modules it vendors, and mabda's own changelog records those matching on this
card. Up to 2.4.0 the suite had 53 hardware assertions and pinned the opposite, that every
operation was refused. Those passed on `chew` on 2026-11-13.

The suites now carry Rust 1.0.1's whole test surface: its in-module tests, all 123
integration tests (`integration.tcyr`, `edge_cases.tcyr`, `properties.tcyr`,
`spectral.tcyr`) and, through `oracle_golden.tcyr`, the oracle's Rust outputs for
its 55 exact groups (about 2.1 million values, checked by digest with no `cargo`).
`bilateral` left the exact set at 2.3.2 (ADR 004); the live oracle bounds it at 1.

| Suite | Assertions |
| --- | ---: |
| `color.tcyr` | 312 |
| `icc.tcyr` | 306 |
| `transform.tcyr` | 234 |
| `cube.tcyr` | 212 |
| `gpu_pipeline.tcyr` | 183 |
| `filter_point.tcyr` | 182 |
| `composite.tcyr` | 168 |
| `histogram.tcyr` | 150 |
| `filter_kernel.tcyr` | 150 |
| `gpu_kernels.tcyr` | 135 |
| `pixel.tcyr` | 131 |
| `oracle_golden.tcyr` | 111 |
| `convert.tcyr` | 111 |
| `blend.tcyr` | 107 |
| `gpu.tcyr` | 78 |
| `gpu_spirv.tcyr` | 75 |
| `spectral.tcyr` | 70 |
| `simd_u8.tcyr` | 70 |
| `integration.tcyr` | 62 |
| `gpu_shaders.tcyr` | 59 |
| `ranga.tcyr` | 59 |
| `edge_cases.tcyr` | 55 |
| `serde.tcyr` | 53 |
| `hwaccel.tcyr` | 48 |
| `properties.tcyr` | 24 |
| `hisab_names.tcyr` | 10 |
| `gpu_nvidia.tcyr` | 1 (85 on an NVIDIA host) |

`properties.tcyr` has one assertion per property group, each over an edge grid plus
4,096 seeded random inputs, so its count understates what it checks.

**Fuzzing:** `fuzz/` holds the 8 Rust fuzz targets as invariant-checking harnesses.
`cyrius fuzz --poison` runs them under allocator redzones in about 10 s, in CI too. A
failure prints the seed that replays it.

**Differential oracle:** `scripts/oracle/run.sh` compares 2,116,558 values across 64
groups against the Rust 1.0.1 crate, and CI runs it. It is clean apart from its
accepted groups: ADR 002's three, ADR 004's `bilateral`, ADR 011's three, and ADR 008's
`serde_dec.f64` and `serde_long.f64`.

Since 2.4.0 the `serde` groups also run serde_json 1.0.151, the version rust-old
pins, against `src/serde.cyr`:
- `serde_enc`: 3,525 encodings, byte for byte;
- `serde_dec`: 435 hand-written inputs (`make_serde_inputs.py`), with the same
  accept or reject, error category, u8s, f32s and enum values;
- `serde_long.f32`: 4,000 long decimals.

`tests/oracle_golden.tcyr` holds digests for 55 exact groups. Since 2.3.3 no ranga build
prints a compiler warning about its code. The three that were left came from the vendored
prakash 2.15.1, and 2.15.2 removed them. What 6.7.24 does print is a note on size, "large
static data": 131 to 134 KB for 18 of the 27 test programs and the three bench programs,
and 143 KB for `hisab_names.tcyr`. Those are tables in the stdlib leaves the optional
libraries need, and in hisab itself for that one. `src/main.cyr` and the fuzz programs
print none on x86-64 Linux.

Every module is mutation-tested once it goes green; the discipline and its
findings are in [`port-mechanics.md`](port-mechanics.md). Expected values come
from Python oracles replicating the exact Rust formula, not from reading the
Cyrius back.

### Lint

**0 warnings and 0 untracked deferrals across all 66 files**: 25 in `src/`, 32 in
`tests/` (27 suites, `gpu_hw.cyr`, `gpu_goldens.cyr` and the three bench suites) and 9 in
`fuzz/`. That is the standing bar, and as of 2.0.1 CI actually enforces it.

It did not before. Up to cyrius 6.6.4, `cyrius lint` accepted a single path and
always exited 0, so the old step (`cyrius lint src/*.cyr tests/*.tcyr`) linted
`src/blend.cyr` and passed no matter what it found. From 2.0.1 to 2.1.1 the gate
looped over every file and parsed the printed totals. Since 2.1.2 it is one call,
`cyrius lint --strict --strict-deferrals src/*.cyr tests/*.tcyr tests/*.cyr tests/*.bcyr fuzz/*.fcyr fuzz/*.cyr`
(the last four globs since 2.3.0). At the 6.7.24 pin
that exits 2 on any warning or untracked deferral, while the plain form exits 0.

Two quirks worth knowing before touching that step:

- cyrlint prints `N warnings` on **stdout** but `N untracked deferrals` on
  **stderr**. A capture without `2>&1` loses the deferral count entirely —
  this was caught only because the gate defaults an unparsed count to
  *dirty* rather than *clean*. Keep that default.
- The deferral rule matches a term (`TODO`, `not yet`, `for now`,
  `NOT_IMPLEMENTED`, `deferred`, …) and then looks for a tracking pointer
  **on the same line**: `CHANGELOG`, `roadmap`, `docs/`, `issue`, `See `,
  `v5.`, `v6.`. Note that `cannot yet` contains `not yet`.

Turning the gate on surfaced 10 warnings and 2 untracked deferrals that had
accumulated in `tests/`; all are fixed in 2.0.1 and itemised in the CHANGELOG.
The one that was more than cosmetic: `tests/pixel.tcyr` declared `exact` and
`big` twice each at file scope, and Cyrius binds a name to the **last**
declaration — the values happened to be right because the earlier `var` wrote
the same global before the read, but the shadowing was real. They are now
`view_exact` and `pool_big`.

## Parity

**Review of 2026-11-02 (at 2.1.1), 303 Rust public items, updated through 2.5.3:**

| Status | Count | At 2.3.3 |
| --- | ---: | ---: |
| Parity | 211 | 207 |
| Improved on Rust | 35 | 9 |
| Divergent, documented | 28 | 29 |
| Partial | 9 | 19 |
| Missing | 14 | 33 |
| **Suspect** (computes differently from Rust, no ADR) | **6** | 6 |

2.4.0 ported every non-GPU MISSING and PARTIAL item. The 14 MISSING items left are
`GpuChain` (13) and `GpuContext::new_with_hwaccel`, and the 9 PARTIAL are all GPU.

The six suspect items are all GPU: half-up rounding in `gpu_fade`/`gpu_dissolve`, the
65,535-group ceiling in the flips and crop, and `gpu_error_message`. They are
scheduled in roadmap 2.5.x. 2.2.0 fixed all 18 CPU-side items, 16 to bit-exact parity
and 2 accepted by ADR 002. 2.1.2 had already fixed the zero-tag ICC case.

2.3.3 and 2.5.0 leave the counts unchanged. `gpu_resize` stays PARTIAL at 2.5.0, because
a 0 dimension is still refused where Rust returns an empty image. The counts describe the
two native backends: on any other all fourteen operations are refused (ADR 005), which
no Rust item did.

The WGSL fallback is never dispatched. The full inventory is in
[`parity-rust-v-cyrius.md`](parity-rust-v-cyrius.md), and the fixes are sequenced in
[`roadmap.md`](roadmap.md).

## Performance

All 134 of Rust 1.0.1's benchmarks, under Rust's names and on Rust's workloads:
`tests/ranga.bcyr` (100), `tests/spectral.bcyr` (8) and, since 2.3.1,
`tests/gpu.bcyr` (26). The comparison in
[`benchmarks-rust-v-cyrius.md`](../benchmarks-rust-v-cyrius.md) ran both sides on
one machine: the CPU suites in one session at 2.3.0, and the GPU suite on the dev
host's Radeon Vega iGPU at 2.3.1.

**2.5.0 has not been compared with Rust,** only with 2.4.0, and on a busy host (a load
average of 55 to 85), so what follows is CPU time and there are no 2.5.0 rows in
`bench-history.csv`. The table is
[there](../benchmarks-rust-v-cyrius.md#since-250). In short:
- `fade` 7.9×, `auto_levels` 7.2×, `dissolve` 6.3×, the angled and radial gradients 6.5×
  and 6.0×, `equalize` 5.3×, `vibrance` 3.5× and `contrast` 2.0× less, from the toolchain
  and from inlining;
- the buffer pool 10.5×, `flip_vertical` 5.6× and `crop` 3.6× less, because cyrius 6.7.19
  gave `memcpy` and `memset` 8-byte moves;
- a GPU call at 1080p took 59 ms of wall clock there and takes 8, for the same reason;
- `flip_horizontal` 3.8× less, because it moves a pixel as one word and not with `memcpy`;
- `color_temperature_to_rgb` is slower, 0.2 → 1.3 µs: prakash 2.16.0 rounds it correctly;
- the median of all 100 benchmarks in `tests/ranga.bcyr` takes 0.62 of the CPU time it did,
  and none is slower beyond the noise (`resize_nearest` is 1.03).

**2.5.1** has the separable blurs 22 to 27 times, `contrast` 6 times and `hue_shift` 1.7 times
faster than 2.5.0 ([the table](../benchmarks-rust-v-cyrius.md#since-251)), on a busy host as well.

The figures below are from 2.3.x and 2.4.0, on cyrius 6.7.18.

**Median 7.9× slower than Rust over the 108 CPU benchmarks, from 0.5× to 367×** (8.0×
at 2.3.0, before ADR 003 made the blurs 12% faster). 54 of the 108 are under 8×.
`blend_row` is 0.5×, faster than Rust. Most of the worst ranga-side ratios have one of
two causes. The 6.7.18 stdlib's `memcpy`/`memset` are byte loops: the buffer pool was
127×, crop 53×, `flip_vertical` 32×. And the per-byte f32 helper calls were not
inlined: fade 57×, dissolve 50×, the gradients around 40×. 2.5.0 has neither.
The 367× is prakash's `color_rendering_index`.

**GPU:** 22 of the 26 GPU benchmarks run since 2.5.0; four print `MISSING` (blend, blur,
noise, `GpuChain`). At 2.3.1 every native GPU call took about 30 ms at 1080p, whatever the
kernel: mabda's buffer write and read were each one byte-loop `memcpy`, moving 16 MB per
call. Rust's wgpu path took 2.4–3 ms on the same iGPU.

The 2.2.0 figure (median 8.6× over 35 benchmarks) is not comparable: several of those
benchmarks ran different workloads from Rust's.

Cyrius benchmark history is recorded by `scripts/bench-history.sh` into
`bench-history.csv`, which runs all three suites. Each row carries the version, commit,
cyrius pin and timer-floor regime. Rows from before 2.3.0 measure the old workloads.
The 2.3.3 rows (129: all 134 benchmarks less the five GPU ones that print `MISSING`)
have a median
of 1.02× the 2.3.2 rows, from 0.94× to 1.23×, and 0.99× for the GPU ones. That is no
measurable change. The run had a load average near 4 on 16 cores from other work.
A first 2.3.3 run that overlapped a compile was discarded: its first 22 benchmarks
were about 2× slow.
The 2.4.0 rows have a median of 0.98× the 2.3.3 rows, so nothing moved. The load
average was 2 to 3.6. `lut3d_17cube_1080p` is 0.96×: the domain check that ADR 007
added is a cached flag, and costs nothing per pixel.

## Dependencies

Direct (declared in `cyrius.cyml`):

- **stdlib — 31 leaves.** The last 15 (simd, fnptr, callback, bayan, sakshi,
  fs, process, thread, hashmap, mmap, dynlib, sankoch, thread_local, sync,
  chrono) are used by no core module. They are the leaves the optional libraries
  need, and are declared here because that is where the resolver looks. `sync`
  (ai-hwaccel 2.4.2) and `chrono` (mabda 4.1.7) were added in 2.0.4.
- **prakash 2.16.0**: optional, feature `spectral` (was 2.15.2). Its 2D-FFT surface is
  a separate `prakash-fft` bundle since 2.15.2, which ranga does not use, and hisab is a
  test-scope dependency of prakash.
- **ai-hwaccel 2.6.0**: optional, feature `hwaccel` (was 2.5.6). Its sidecar also lists
  `atomic`, which is not declared here: the ai-hwaccel bundle includes `lib/atomic.cyr`
  itself, and `cyrius deps` asks for nothing more.
- **mabda 4.5.4**: optional, feature `gpu` (was 4.2.0). 4.5.5 and later need cyrius
  6.8.0.
- **hisab 3.6.0**: optional **and test-scope**, feature `hisab`, for one suite,
  `tests/hisab_names.tcyr`. It is not in any ranga bundle, and a project that depends on
  ranga does not fetch it.

All four are pinned by tag with no `path =` override, so the commit pin in
`cyrius.lock` actually verifies. The lock records **62 deps locked, 4 commit-pinned**
(68 and 5 at 2.4.0), and `cyrius deps --locked --features spectral,hwaccel,gpu,hisab`
passes. The four commit pins are the four above. chitra and samvada left the lock with
mabda 4.5.4, and `lib/unicode/` (7 files) with 6.7.24's `lib/bayan.cyr`; `alloc_scope.cyr`
and `cpuid.cyr` are new stdlib leaves of leaves.

> **`lib/hisab.cyr` is back at 2.5.0, for a test.** It was removed in 2.3.3 (3.6 MB), when
> prakash 2.15.2 made hisab test-scope and nothing in ranga used it. Nothing in `src/`
> does now either: ranga's math is the `math` and `ganita` stdlib leaves. But a project
> that includes both libraries once got wrong colours from a clash of names, and only a
> program that includes both can show that it does not come back.

Transitive pins that moved with the direct bumps in 2.1.1: **hisab 3.4.0 → 3.4.1**,
**sakshi 2.5.8 → 2.5.10**. samvada 1.0.1 and chitra 1.0.3 are unchanged. (In 2.1.0:
hisab 3.3.7 → 3.4.0, sakshi 2.5.7 → 2.5.8. In 2.0.4: hisab 2.11.2 → 3.3.7, samvada
0.4.1 → 1.0.1, chitra 0.3.1 → 1.0.3, sakshi 2.4.11 → 2.5.7.)

> In 2.1.1, **`lib/flags.cyr`** and **`lib/hashmap_fast.cyr`** were removed. 6.7.18's
> `cyrius deps` reports both as outside the declared footprint and no longer vendors
> them, and nothing includes either one. `rm <file> && cyrius deps --lock` dropped
> them, and the lock records **69 deps locked** (69 verified, 0 failed).

> ⚠ After a toolchain or tag bump, delete `lib/` and `cyrius.lock` and resolve again with
> `--features spectral,hwaccel,gpu,hisab`. Over the old lock, 6.6.20 kept the old commit
> pins next to the new ones (14 `commit` lines for 7 deps in 2.0.4), and 6.7.24 refuses
> and changes nothing. With only the lock deleted, 6.7.24 locks the leftovers in `lib/` too:
> 71 files where a clean resolve has 62.

> ⚠ The old hisab pin was **unresolvable**. `cyrius.lock` recorded hisab
> `2.11.1`, a tag that has since been retracted upstream and now 404s, so a
> clean `cyrius deps` on a fresh checkout could not have fetched it. It went
> unnoticed because `lib/hisab.cyr` was already vendored and tracked. Worth
> remembering that a green local tree does not prove the lock is fetchable.

## Consumers

- **selah** 1.0.2 blends its highlights with `blend_row` from ranga 2.4.0. Its annotation
  parity suite (3,453 checks) gives the same result with the 2.5.0 bundle in its place,
  at selah's own pin (6.7.18) and at 6.7.24.
- **soorat** 2.0.1 reads a `PixelBuffer` into a texture, behind its optional `ranga`
  feature, on ranga 2.4.0.

Of the other named candidates, aethersafta 0.50.0 is still a Rust crate on the Rust ranga.
So were rasa and tazama when last checked, at 2.3.x.

## Next

**2.5.x, GPU, is open.** 2.5.0 lifted the NVIDIA guard, added the bilinear resize and
closed the leaks. Left in it: a run of the GPU suites on `chew`, the wgpu decision,
`GpuChain`, native blur and blend, and the six SUSPECT items. Then performance (2.6.x) and
docs/audit (2.7.x). See [`roadmap.md`](roadmap.md).

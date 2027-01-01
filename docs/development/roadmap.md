# ranga — Roadmap

> What is left to do and in what order. Live state is in [`state.md`](state.md). The
> per-item parity inventory these milestones are drawn from is in
> [`parity-rust-v-cyrius.md`](parity-rust-v-cyrius.md) (review of 2026-11-02, ranga
> 2.1.1). Shipped work is recorded in the [CHANGELOG](../../CHANGELOG.md) and git
> history. Non-obvious constraints are in [`../architecture/`](../architecture/).

## Where things stand

The port shipped as **2.0.0** and is at **2.5.3** on cyrius 6.7.24. The 2026-11-02 review
of all 303 public Rust items, updated through 2.5.3, finds:

- 211 at parity;
- 35 improved on Rust: the three blurs (2.3.1), `bilateral` (2.3.2), `from_cube` and
  the 11 serde items (2.4.0), eight filters that round to the nearest byte (2.5.1),
  the three conversions to and from Oklab (2.5.2), and `resize` and the two transforms
  (2.5.3) among them;
- 28 that diverge on purpose, with the reason written down;
- 9 partial and 14 missing, all GPU;
- **6 that compute something different from Rust without a documented reason**. All
  six are GPU and are scheduled in 2.5.x.

**2.2.0 closed milestone 2.2.x, "bit-exact again".**
- `scripts/oracle` checks the port against the Rust 1.0.1 crate on identical inputs:
  2.1 million values, and every output boundary of the f32 → byte conversions over
  all of [0, 1].
- Every CPU computation it covers matches Rust bit for bit. The exception is three
  libm-backed f32 fields, accepted within 2 ULP by ADR 002.

The 2.1.2 P(-1) review ([`../audit/2026-11-02-audit.md`](../audit/2026-11-02-audit.md))
had already shown that none of these divergences came from the toolchain bumps.

**2.3.0 closed milestone 2.3.x, "verification parity"**, and 2.3.1 settled what it
left open apart from NVIDIA (below). The port now has Rust's 8 fuzz targets in CI under
allocator redzones, its 31 properties, its integration, edge-case and Photoshop tests,
golden vectors that capture the oracle's Rust outputs in `tests/`, and all 134 of its
benchmarks. Four GPU benchmarks print `MISSING`, because their operations are not
ported yet (2.5.x). The blurs (ADR 003) and `bilateral` (ADR 004) no longer reproduce
Rust's darkening. **2.3.3 closed the milestone:** NVIDIA contexts were guarded
(ADR 005) and tested on real hardware.

**2.5.0 opened milestone 2.5.x, "GPU".** mabda compiles ranga's SPIR-V for NVIDIA since
its 4.4.0, so the guard is lifted there, and `gpu_resize` runs bilinear and bicubic. Two
Cyrius projects depend on ranga now: selah and soorat. Still missing: examples.

Several of the original 2.0.0 criteria were never met, and they are carried below.

## Versioning

- **Patch (`2.N.x`):** toolchain and dependency bumps, and fixes within the current
  milestone.
- **Minor (`2.N.0`):** opens the next milestone below.

Milestones are ordered by what unblocks what, not by size. Correctness came first
(2.2.x, done) because the oracle that defines it (`rust-old/`) is due to be deleted.
Verification is next, because the oracle's evidence must be captured in tests before
that happens.

**Rule for every item:** Cyrius is the product and `rust-old/` is the code being retired.
Rust shows what the port is still **missing**, and the oracle catches porting
mistakes. Neither makes Rust's behaviour correct by default. A MISSING item is ported
or given an ADR. A divergence that is a port mistake is fixed. A Rust defect is fixed in
Cyrius, not reproduced, and recorded in an ADR, as ADR 003 did for the blurs. Sizes are
S (hours), M (a day or two) and L (more).

---

## 2.3.x — Verification parity

2.3.0 closed this milestone's main work: all 8 fuzz targets under `--poison` in CI,
all 31 properties, every Rust integration and edge-case test, golden vectors from the
oracle, the oracle in CI, and Rust's 108 CPU benchmarks on Rust's workloads. 2.3.1
settled two of the three items it left:

- Rust's blur darkening is fixed in Cyrius, not kept: an f32 intermediate and one
  rounding ([ADR 003](../adr/003-blur-keeps-an-f32-intermediate-and-rounds-once.md)).
  `fuzz_blur` now asserts that a uniform image survives exactly.
- Rust's 26 GPU benchmarks are `tests/gpu.bcyr`. They run on the AMD dev host and are
  recorded in `bench-history.csv`. Five printed `MISSING`: blend, blur, noise, bilinear
  resize and `GpuChain` (four since 2.5.0, which ported bilinear resize).

2.3.2 rounded `bilateral` the same way
([ADR 004](../adr/004-bilateral-rounds-its-weighted-mean.md)). It also ran the GPU
suites against `gpu_context_new_nvidia` on `chew`, a GeForce GTX 1660 SUPER (TU116,
SM75) on nouveau and NVK, which is exactly what mabda's NVIDIA backend targets:

- **Working:** context creation and buffer upload/download. 45 of 46 pass in
  `gpu.tcyr`; the 46th is the AMD-only backend-name check.
- **Not working:** every compute dispatch. mabda 4.2.0's NVIDIA backend takes
  precompiled SM75 SASS (its SPIR-V→SASS compiler is mabda phase N9, not shipped)
  and binds one output buffer.
- **Harmful then:** ranga's SPIR-V was uploaded verbatim and executed as machine
  code, and nouveau killed the channel (`Xid:13 … Out Of Range Register`).

2.3.3 closed what was left:

- [x] **(S) Guard NVIDIA contexts.**
      [ADR 005](../adr/005-gpu-compute-runs-only-on-native-amd.md): compute runs only on
      the native AMD backend, an allowlist. `_gp_kernel` checks
      `gpu_context_supports_compute` before it emits SPIR-V or creates a module, so
      on NVIDIA or wgpu every operation returns `RG_GPU_ERR_UNSUPPORTED` with nothing
      uploaded. (2.5.0 added native NVIDIA to the list.)
- [x] **(S) An NVIDIA-gated test.** `tests/gpu_nvidia.tcyr` opens
      `gpu_context_new_nvidia`, round-trips a buffer and checks that all eleven
      native operations are refused. It also checks that the shader cache is still
      empty at the end. It passes 53 of 53 on `chew` with a clean kernel log, and
      prints SKIPPED elsewhere.
- [x] **(S) Fail, don't crash.** `run_kernel` and `run2` in `gpu_kernels.tcyr`, and
      the geometry checks in `gpu_pipeline.tcyr`, now record a failed step as a
      failed assertion and read poison in its place. With every dispatch forced to
      fail, both suites run to their summary, where 2.3.2's segfaulted.
- [x] **Lift the guard for NVIDIA.** It waited for mabda, which has fixed all three
      issues filed there on 2026-11-02: the SPIR-V→SASS compiler, one binding array for
      both backends, and a refusal of source it can't run. **Done in 2.5.0,** which also
      flipped `gpu_nvidia.tcyr`'s refused rows to the AMD suites' values. What is left
      is to run the GPU suites on `chew`; [`state.md`](state.md#tests) has the commands.

**Done when** NVIDIA contexts are guarded and tested on `chew`. **Met in 2.3.3.**

## 2.4.x — Surface completion (CPU)

**Closed by 2.4.0.** Outside the GPU layer, every MISSING item in the parity doc is
ported, and so is every PARTIAL one.

- [x] **(M–L) serde:** JSON codecs for all 14 types
      ([ADR 008](../adr/008-serde-codecs-are-json-in-serde-json-form.md),
      `src/serde.cyr`), in serde-derive's wire form as serde_json 1.0.151 writes and
      reads it. The oracle's serde groups check them against serde_json itself. Encoding
      and every decode decision match exactly. Decoded numbers are correctly rounded,
      where serde_json's default parser is best effort (accepted within 1 to 2 ulp).
- [x] **(S) Clone and equality for heap records:** `_clone` and `_eq` on all 8 colour
      structs, `srgba_hash`, `affine_*`/`perspective_*` clone and eq, and deep clones of
      `Lut3d`, `ToneCurve`, `IccProfile` and `IccLutProfile`.
- [x] **(S) Writable records:**
      - setters for every colour-struct field, with all eight layouts in the header;
      - Affine/Perspective setters;
      - ToneCurve table and gamma accessors;
      - `pixel_buffer_into_bv`.
- [x] **(S–M) ICC constructors:** `icc_profile_new` and `icc_lut_profile_new`, each with
      setters for every field. The LUT profile now keeps a length per input curve.
- [x] **(M) `Lut3d::from_cube`:** `lut3d_from_cube` (`src/cube.cyr`), with Rust's
      grammar and correctly rounded f32s (exact decimal machinery in `src/decimal.cyr`).
      It honours the `.cube` domain, which Rust ignored
      ([ADR 007](../adr/007-cube-domain-is-honoured.md)). `filters.md` and
      `migration-guide.md` give the Cyrius call.
- [x] **(S) Spectral names:** `VISIBLE_MIN_NM`, `VISIBLE_MAX_NM` and `CIE_1931_2DEG()`
      are provided beside prakash's names.
- [x] **(S) Namespace:** `bv_*` → `rg_bv_*`, and `xorshift64_*` is private
      ([ADR 006](../adr/006-bytevec-is-rg-bv-and-xorshift-is-private.md)).

**Done when:** outside the GPU layer, every MISSING item in the parity doc is either
ported or given an ADR. **Met in 2.4.0.**

## 2.5.x — GPU

See [architecture note 001](../architecture/001-mabda-native-gpu-constraints.md) for
what mabda 4.5.4 accepts.

- [ ] **Decide the wgpu story first.** ranga carries all 21 WGSL sources and dispatches
      none of them, so every op is refused on wgpu. mabda no longer stands in the way: its
      context-aware `gpu_compute_dispatch` works on wgpu since 4.3.1, for WGSL and for
      SPIR-V, with the binding array ranga already builds. Either:
      - add wgpu to `gpu_context_supports_compute` and send it the WGSL or the SPIR-V,
        which needs a C-launcher test harness (L); or
      - stop claiming a fallback in the README, CHANGELOG, guides and source comments
        (S).

      The first also has to close two leaks that nothing in ranga reaches today: a pipeline
      that cannot be recorded for lack of memory is lost in `_gc_pipeline_with_layout`, and
      one that cannot be cached is made again on every call (`_gc_get_or_create`).
- [ ] **(S) Round half to even** when packing, to match WGSL `round`. `gpu_fade` and
      `gpu_dissolve` are off by one at exact halves. Use `OpSelect`, whose compares all
      lower since mabda 4.4.0, and add odd-byte test inputs. The bilinear resize packs
      the same way.
- [ ] **(S) Geometry ops:**
      - dispatch in 2D (16×16, guarded by `_gk_guard_open2`), which removes the
        65,535-group ceiling that makes 4096² fail;
      - a degenerate crop should return 0×0, and resize to a 0 dimension should return
        Ok(0×0).
- [ ] **(S) Error hygiene:**
      - `gpu_error_message` for FORMAT and UNSUPPORTED (both say "no error");
      - guards in Rust's order: null, then format, then dimensions;
      - consistent `err_out` on dimension mismatch;
      - stubs that return the same code the native path does.
- [ ] **(M) `GpuChain`, natively,** with ping-pong buffers kept on the GPU (13 items).
      `hwaccel.cyr`'s cost model already assumes it.
- [ ] **(S) `GpuContext::new_with_hwaccel`,** plus a bundle profile that combines gpu
      and hwaccel.
- [ ] **(M) Native `gpu_gaussian_blur`:**
      - mabda 4.1.0 lowers loops and phi, so add loop/phi helpers to `gpu_spirv.cyr`
        and port `build_gaussian_kernel`;
      - until then, radius 0 should return a clone, as Rust did (S).
- [x] **(M) Bilinear `gpu_resize`.** mabda 4.4.0 stopped counting its own values against
      the 256-id cap, so the kernel compiles as written. **Done in 2.5.0,** for
      `SF_BILINEAR` and, as Rust's shader did, for `SF_BICUBIC`.
- [ ] **(M–L) Native `gpu_blend`:** one kernel per mode, so each fits the id cap.
      `OpFDiv` and `OpSelect` are available, and ifs nest up to 8 deep since mabda 4.4.0,
      so nothing needs flattening.
- [ ] **(S) Retire pre-4.1.0 workarounds:** host-side reciprocals, the `count > idx`
      operand swap and the underflow conjunction, and with them the two-condition guard
      written without nesting (`_gk_guard_open2`).
- [ ] **(S–M) Adapter name,** from `wgpu_adapter_get_info` on wgpu, or
      `native_amdgpu_query_dev_info` natively.
- [x] **(S) Leaks,** all closed in 2.5.0:
      - the context's cache vecs were never freed;
      - `gpu_buffer_upload` leaked the handle when a later allocation failed;
      - a context that could not be wrapped for lack of memory stayed open.
- **Blocked upstream in mabda** (checked at 4.5.4):
  - `gpu_noise_gaussian`: no Log, Sin or Cos in the GLSL.std.450 lowering;
  - async readback: no API.

**Done when:**
- all 14 operations run natively;
- `GpuChain` is ported;
- wgpu either works or is not claimed.

## 2.6.x — Performance

The baseline is the same-session comparison of all 108 CPU benchmarks in
[`benchmarks-rust-v-cyrius.md`](../benchmarks-rust-v-cyrius.md) (median 7.9× slower
than Rust; 2.3.0 with the blur rows re-measured at 2.3.1). The ratios to Rust below are
from that run. 2.5.0 is faster than that throughout (its
[section there](../benchmarks-rust-v-cyrius.md#since-250)), but has not been compared with
Rust: that needs both sides on a quiet machine.

- [x] **(S–M) `memcpy` and `memset` were byte loops** in the stdlib through 6.7.18.
      cyrius 6.7.19 moves 8 bytes at a time, so ranga needs no copy of its own. At 2.5.0,
      against 2.4.0: `buffer_pool_acquire_release` takes 10.5× less CPU time,
      `flip_vertical` 5.6× and `crop` 3.6×.
      - **It was also most of the cost of a GPU call,** which copies the frame in and out.
        `gpu_invert` at 1080p took 59 ms and takes 8 ms, on a busy host. Rust's wgpu path
        took 2.4 to 3 ms on the same iGPU when it was quiet. mabda 4.3.0 also has
        `gpu_buffer_map`, which would save one copy each way; a `GpuChain` that keeps
        buffers resident would avoid most of them (2.5.x).
      - `flip_horizontal` called it for the four bytes of every pixel. It moves a word
        now, for 3.8×.
- [ ] **(S) `fill_solid` (18.5×)** stores pixel by pixel, so the new `memset` helps it only
      for a gray. It takes 1.2× less than at 2.4.0.
- [x] **(S–M) Inline the per-byte f32 helper calls.** The helpers carry `#inline` since
      2.5.0. cyrius 6.7.18 takes 14 of the 26, and 6.7.23 and later take all. With the
      toolchain's own gain, against 2.4.0:
      `fade` 7.9× less CPU time, `dissolve` 6.3×, the angled and radial gradients 6.5× and
      6.0×, `vibrance` 3.5×, `channel_mixer` 2.4×, `contrast` 2.0× and `color_balance`
      1.7×.
- [x] **(S) `equalize` and `auto_levels`:** the same, 5.3× and 7.2×.
- [ ] **(M) A vector kernel for the YUV inverses** (37×) and `nv12_to_rgba` (52×). Rust
      has SSE2 at 8 pixels per iteration; these have had a loop hoist only.
- [ ] **(M) f32 SIMD for `saturation`** and `vibrance`. `contrast` looks its 256 answers
      up since 2.5.1.
- [x] **(S–M) `hue_shift`:** its two heap allocations per pixel are gone since 2.5.1
      (1.7× faster).
- [x] **(L) Vectorised separable blur,** since 2.5.1: 22 to 27 times faster than 2.5.0.
      It was about 6× against today's rustc and 19× against the frozen series (whose blur
      was 3.3× faster), and has not been compared with Rust again. Rust auto-vectorises
      the passes.
- [ ] **(L) 256-bit AVX2,** cyrius-port-plan §3 item 4. It comes after all of the
      above.
- Upstream, not ranga: prakash's `color_rendering_index` took 310 µs against Rust's
  0.84 µs (367×). prakash 2.16.0 on cyrius 6.7.24 takes 0.78 of the time it did.

**Done when:** the items above are done and re-measured, both sides, on a quiet machine.
(The old criterion, "the blurs and the histogram ops are no longer the worst ratios",
no longer described the table: on Rust's workloads the worst were the byte-loop and
helper-call items above.)

## 2.7.x — Docs, examples, audit, consumers

- [ ] **(M) Port the 11 Rust examples** to runnable `.cyr` files in `docs/examples/`.
      `gpu_compute` and `spectral_analysis` need their features enabled.
- [ ] **(M) Rewrite the Rust-era docs:**
      - `docs/guides/features/*.md`, `testing.md`, `performance.md` and
        `troubleshooting.md`;
      - `docs/architecture/overview.md`, which still describes wgpu and
        `hwaccel::should_use_gpu`;
      - the README's GPU claims;
      - `threat-model.md`;
      - `CONTRIBUTING.md`, `SECURITY.md` (its table of supported versions still names
        0.20.x) and `migration-guide.md`.
- [ ] **(L) Security audit** (`docs/audit/YYYY-MM-DD-audit.md`): the ICC parser, the
      raw-offset buffer accessors and the size arithmetic. Do it after the fuzz harness
      lands.
- [x] **(L, outside this repo) A first Cyrius consumer.** selah 1.0.2 blends its
      highlights with `blend_row`, and soorat 2.0.1 reads a `PixelBuffer` behind an
      optional feature, both on ranga 2.4.0. aethersafta is still a Rust crate on the
      Rust ranga.

## 2.x — Closing the port: retire `rust-old/`

These criteria replace the unmet 2.0.0 list. `rust-old/` is the parity oracle, so
deleting it deletes the oracle. **Capture what it knows into tests first.**

- [ ] Zero SUSPECT items, and every MISSING item ported or given an ADR (2.2–2.5).
- [ ] Every Rust test case covered or given an ADR, with golden vectors from the oracle
      checked into `tests/` (2.3).
- [ ] All 8 fuzz targets in CI, and the security audit filed (2.3, 2.7).
- [ ] All CPU benchmarks recorded against the frozen Rust series (2.3).
- [x] At least one Cyrius consumer green (2.7): selah's annotation parity suite passes
      with the 2.5.0 bundle.
- [ ] Then delete `rust-old/`, with a CHANGELOG entry naming the
      `git checkout 1.0.1 -- rust-old/` recovery command.

## Ongoing — toolchain and dependency bumps

Each pin move is a patch release. The steps below are what the 2.0.4 → 2.1.1 bumps
needed. A series of bumps closes with a P(-1) review filed under `docs/audit/`; the
first, for 6.6.9 → 6.7.18, is
[`../audit/2026-11-02-audit.md`](../audit/2026-11-02-audit.md).

1. Move `cyrius` in `cyrius.cyml`. Move each dep tag to the newest release that pins
   the same toolchain line or an older one.
2. Delete the lock and the vendored files, and re-resolve:
   `rm -r lib cyrius.lock && cyrius deps --features spectral,hwaccel,gpu,hisab`. Run with
   all features, the way CI does. Over an existing lock, 6.6.20 kept the stale commit pins
   and 6.7.24 refuses. With only the lock deleted, files that no dependency needs any more
   stay in `lib/` and in the new lock.
3. Check that new stdlib and dep top-level names do not collide with `src/`. At 6.7.18,
   `bayan`'s `_TC_SIZE` broke `icc.cyr`. Also look for new
   `cyrius deps` notes about files outside the declared footprint.
4. Run `cyrius build`, `cyrius test` and the lint gate, then
   `scripts/bench-history.sh`, which appends to `bench-history.csv`. Then run
   `scripts/version-bump.sh X.Y.Z` and `cyrius distlib --check`. Compare the warnings
   against the previous pin.
5. Look for workarounds the toolchain has outgrown. At 6.7.18 the 2^63 trig guard
   had become a divergence. A cross-toolchain diff of the same probes, built under
   the old and new pins, shows exactly what a bump changed. Run
   `scripts/oracle/run.sh` too: a bump that moves a computation away from Rust fails
   it.
6. Run `cyrius fuzz --poison`. Since 2.3.0 it runs the eight real harnesses under
   allocator redzones. Before that it ran the scaffold stub, which was not
   verification.

## Out of scope

- WASM / WebGPU: blocked on the Cyrius WASM backend.

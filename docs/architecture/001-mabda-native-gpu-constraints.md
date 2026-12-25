# 001 — What mabda's native GPU path accepts (as of mabda 4.5.4)

ranga's GPU layer (`src/gpu_*.cyr`) runs on mabda. ranga emits SPIR-V itself
(`gpu_spirv.cyr`), and mabda compiles it to GFX9 on the native AMD backend and to SM75 on
the native NVIDIA one. The rules below cannot be derived from ranga's code. Most of them
fail silently or with a bare 0 when broken. Symbols are named rather than given line
numbers, because the vendored `lib/mabda.cyr` moves with every bump. Re-check this note
whenever the mabda pin moves.

## Backends and entry points

- **Both native backends compile ranga's SPIR-V.** AMD has since the port; NVIDIA since
  mabda 4.4.0, whose compiler takes the same modules. `gpu_compute_dispatch` reads the same
  count-prefixed binding array on every backend, and a module that does not compile is
  refused (0, with the reason in `gpu_last_shader_error()`). The NVIDIA backend ran the
  SPIR-V words as machine code up to 4.2.0, and 4.3.0 and 4.3.1 refused them. ranga lets a
  backend compute only when it is on the list in `gpu_context_supports_compute`
  ([ADR 005](../adr/005-gpu-compute-runs-only-on-native-amd.md)).
- **mabda's compilers need no GPU.** They are CPU code (`_native_compile_spirv_isa`,
  `sm75_compile_spirv`), so `tests/gpu_kernels.tcyr` compiles every kernel for both cards
  on any host.
- **ranga does not use the wgpu path.** ranga carries all 21 WGSL sources from the Rust line
  (`gpu_shaders.cyr`), but nothing in `src/` dispatches them, and on a wgpu context every
  `gpu_*` operation returns UNSUPPORTED. This is ranga's gap, not mabda's: its wgpu
  `gpu_compute_dispatch` has worked since 4.3.1, for WGSL and for SPIR-V
  (`MABDA_WGPU_COMPUTE = 1`; up to 4.2.0 it was a stub). It needs a C launcher.
- **Only the context-taking surface is backend-agnostic:**
  - `gpu_buffer_create`, `_write`, `_read`, `_map` and `_release`;
  - `gpu_compute_dispatch`.

  `gpu_ctx_device` / `gpu_ctx_queue` and every helper that takes a `device` are
  wgpu-only. On a native context the same struct slot holds a GEM buffer-object handle.
- **Every context constructor returns a tagged Result.** Dereferencing it as a
  context yields plausible garbage rather than a fault. Call `payload()` only after
  `is_err_result()`.
- **The two error spaces overlap.** `RG_GPU_ERR_FORMAT` and
  `RG_ERR_UNSUPPORTED_CONVERSION` are both -4, and `RG_GPU_ERR_BUFFER_OP` and
  `RG_ERR_BUFFER_TOO_SMALL` are both -3. Anything returned in an `RG_ERR_*` slot goes
  through `gpu_error_to_ranga`.
- **mabda exposes neither async readback nor an adapter name.** Readback is
  synchronous only. `gpu_buffer_map` (4.3.0) gives a native buffer's CPU address, which
  saves the copy but not the wait. `gpu_context_adapter_name` is a pinned stub. The pieces for a
  real adapter name exist but are not wired:
  - `wgpu_adapter_get_info` on wgpu;
  - `native_drm_version` and `native_amdgpu_query_dev_info` natively, which give a
    driver name and device id but no marketing name.

## SPIR-V the native compilers accept

- **A module may use up to 256 SPIR-V ids (`NATIVE_SHADER_CAP_IDS`).** The values the
  compilers add themselves have come out of a separate space of 1,024 since mabda 4.4.0.
  Before that both shared the 256, and bilinear resize, at an id bound of 201, failed with
  -25, "MIR: value id outside cap_ids".
- **The entry point's interface lists Input and Output variables only.** That is SPIR-V's
  own rule up to version 1.3, which ranga's modules declare; from 1.4 it lists every global
  variable. mabda accepts either, `spirv-val` does not. Up to 2.4.0 ranga listed its
  buffers there too, so all of its modules were invalid SPIR-V that happened to run.
- **Ifs and loops nest up to 8 deep** (`GISEL_CF_MAX_DEPTH`) since mabda 4.4.0. Before
  that, any nested selection was refused, which is why `wipe` and the geometry kernels
  still write a two-condition guard without nesting (`_gk_guard_open2`).
- **Branch shape:** the body goes in the THEN block, which ends with `OpBranch` to
  the merge, and the merge block holds the function's only `OpReturn`. An early
  return inside an `if` fails to compile with a named error. Before mabda 4.1.0
  it compiled and silently wrote nothing.
- **`OpSelect` takes a scalar and a condition that is a compare:** an ordered float
  compare, or since mabda 4.4.0 any integer one, wherever it stands. 4.1.0 added the
  integer case, and then refused every such select it met.
- **GLSL.std.450 ext-inst coverage:**
  - lowered: FAbs, Floor, FMA, FClamp, Sqrt, FMin, FMax and Ldexp (Ldexp is f64-only);
  - not lowered: Log, Sin, Cos and Round.

  A kernel that needs Log/Sin/Cos (Gaussian noise) cannot run natively.
  `floor(x + 0.5)` is the rounding idiom, and it rounds half UP, whereas WGSL
  `round()` rounds half to EVEN.
- **Loops, `OpPhi`, correctly rounded f32 `OpFDiv` and `ULessThan` lower since mabda
  4.1.0.** ranga's kernels still carry workarounds written before then: host-side
  reciprocals, the `count > idx` operand swap and the underflow-conjunction trick.
  ranga's emitter has no loop or phi helpers yet.
- **A dispatch is at most 65,535 groups per dimension** (`MABDA_MAX_DISPATCH_DIM`). ranga
  dispatches in one dimension, 256 pixels a group, so an image over 16,776,960 pixels
  fails with BUFFER_OP.
- **f64 is enabled natively** (`MABDA_NATIVE_F64 = 1`). ranga's kernels are f32
  throughout.
- **mabda's parser does not enforce SPIR-V section order.** A module with its
  sections swapped validates, compiles and runs. `tests/gpu_spirv.tcyr` asserts the
  section boundaries itself, because a stricter consumer would reject such a module.
- **Diagnostics:** when a module is refused, `gpu_last_shader_error()` and
  `gpu_shader_error_name(code)` give the reason. Read them before bisecting. Four of the
  codes (`SHMOD_ERR_VA_ALLOC`, `_BO_CREATE`, `_VA_MAP` and `_OOM`) mean that the kernel did
  compile and there was no memory to put it in. ranga reports those as BUFFER_OP and every
  other as UNSUPPORTED.

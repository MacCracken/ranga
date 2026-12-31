# Turning the hue and blurring take long for large pictures

**Status:** 🟢 **CLOSED** in ranga 2.5.1 (2026-12-31), with the same bytes. On a busy host (a load of 22 to 25,
which more than doubles the times below), 2.5.0 beside 2.5.1: `gaussian_blur` with a radius of 16 1249 → 57 ms, with 3
303 → 12.9 ms; `hue_shift` 286 → 166 ms, without asking for memory; `contrast`, whose rounding is new, 49 → 7.6 ms.
`saturation` and `vibrance` are about where they were.
**Placement:** unpinned.
**Discovered:** 2026-12-30, filters for pictures in kiran (phase 8.2).
**Severity:** Low: speed.
**Affects:** ranga 2.5.0 (tag `2.5.0`), `hue_shift` in `src/filter_point.cyr`, `gaussian_blur` in `src/filter_kernel.cyr`.
**Needed by:** nobody waits for it. kiran filters a picture when it is first shown, and a game stands still meanwhile.

## Summary

For 1024 × 1024 pixels, on an x86_64 machine at about 4 GHz:

| | ms |
|---|---|
| `brightness`, `grayscale`, `invert` | 1 to 4 |
| `contrast`, `saturation`, `vibrance`, `vignette` | 22 to 49 |
| `hue_shift` | 140 |
| `gaussian_blur` with a radius of 3 | 130 |
| `gaussian_blur` with a radius of 16 | 480 |

- `hue_shift` allocates and frees two records for each pixel (`srgba_to_hsl`, `hsl_to_srgba`): two million times here. The same steps on local variables would do.
- `gaussian_blur` works out each channel by itself, `2r + 1` products for each. Four channels fit into one vector register, as `simd_u8.cyr` has them for bytes.
- `contrast` depends on one byte alone, so a table of 256 and `curves` give the same bytes in a third of the time.

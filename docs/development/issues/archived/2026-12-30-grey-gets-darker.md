# Grey gets darker when saturation or vibrance changes

**Status:** 🟢 **CLOSED** in ranga 2.5.1 (2026-12-31), by
[ADR 009](../../../adr/009-the-f32-filters-round-to-the-nearest-byte.md), as proposed below: the filters that work in f32
round to the nearest byte. All 256 greys survive any saturation and vibrance, and no filter makes a picture darker by
half a level any more. `brightness` stays as it is: it adds one whole number to each byte, so nothing builds up from pixel
to pixel. The oracle has no group for these filters, so there is no list of differences to keep.
**Placement:** unpinned.
**Discovered:** 2026-12-30, colour grading in kiran (phase 8.2).
**Severity:** Low: one level of 255, but in a direction, and each time anew.
**Affects:** ranga 2.5.0 (tag `2.5.0`), `src/filter_point.cyr`: `saturation` and `vibrance`. ranga 1.x in Rust has the same.
**Needed by:** nobody waits for it.

## Summary

A grey pixel has no colour that could be stronger or weaker, so it should stay as it is. With a saturation of 1.6 or more, 22 of the 256 greys get one level darker, and with 0.4 or less 13 do. Vibrance does the same.

`0.299 r + 0.587 g + 0.114 b` in f32s is a hair below `r` for these greys, and the result is cut off and not rounded: 52.999996 becomes 52. Contrast, vignette and brightness cut off as well, which makes every picture darker by half a level on average each time.

## To see it

```
for each i from 0 to 255: a pixel (i, i, i, 255)
saturation(buf, 1.6f)        # 22 of them are i - 1
```

## What would do

Rounding to the nearest level in `_fp_f32_to_u8` and `_fk_f32_to_u8`, as `hsl_to_srgba` does already. That changes results from Rust's, so it is a decision; ranga's comparison with the Rust crate would need a list of where the two part.

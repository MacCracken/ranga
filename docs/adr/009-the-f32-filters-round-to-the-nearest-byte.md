# 009 — The f32 filters round to the nearest byte

**Status**: Accepted
**Date**: 2026-12-31

## Context

Nine filters work out a channel in f32 and make a byte of it: `contrast`, `saturation`, `vibrance`, `color_balance`,
`channel_mixer`, `auto_white_balance` (`src/filter_point.cyr`), `vignette`, `unsharp_mask` and `noise_gaussian`
(`src/filter_kernel.cyr`). Rust 1.0.1 ends each with `.clamp(0.0, 255.0) as u8`, which drops the fraction, and up to 2.5.0
the port did the same.

- **A grey pixel did not stay as it was.** It has no colour that could be stronger or weaker. But 0.299 r + 0.587 g
  + 0.114 b in f32s is a hair below r for some greys, and dropping the fraction makes a whole level of that hair: 52.999996
  became 52. With a saturation of 1.6 or more 22 of the 256 greys lost a level, with 0.4 or less 13 did, and each further
  filter took more. Vibrance did the same. (kiran's issue 2026-12-30, grey-gets-darker.)
- **Every picture was biased dark**, by up to half a level on average for each filter. Measured on 40,000 random pixels
  against the exact value, clamped to 0..255:

| | mean error, dropped | rounded | worst error, dropped | rounded | off by more than ½, dropped |
|---|---:|---:|---:|---:|---:|
| `contrast` 1.2 | −0.35 | 0.00 | 1.00 | 0.40 | 35 % |
| `saturation` 1.5 | −0.38 | 0.00 | 1.00 | 0.50 | 37 % |
| `saturation` 0.5 | −0.50 | 0.00 | 1.00 | 0.50 | 50 % |
| `vibrance` 0.5 | −0.48 | 0.00 | 1.00 | 0.50 | 48 % |
| `vignette` 0.5 | −0.51 | 0.00 | 1.00 | 0.50 | 51 % |

This is the defect that [ADR 003](003-blur-keeps-an-f32-intermediate-and-rounds-once.md) and
[ADR 004](004-bilateral-rounds-its-weighted-mean.md) repaired in the blurs and `bilateral`.

## Decision

Each of these filters rounds its f32 to the nearest byte, half up, with the same clamp and the same NaN (0). The half is
added in f64, where the sum is exact.

What is not changed:
- **What rounds already**, in Rust or since ADR 003 and 004: `levels`, `apply_lut3d`, `hue_shift`, the blurs and
  `bilateral`. Their bytes stay what they were.
- **`brightness`.** It adds a whole number to each byte, `offset * 255` with its fraction dropped, as Rust does. That
  falls short of the offset by up to a level, but by the same for each pixel, and toward 0 for a negative offset as
  for a positive one: no pixel gets darker than it was asked to, and no error builds up from one pixel to the next.
- **The GPU kernels**, which do their own rounding and have their own goldens.

## Consequences

- **Positive**
  - All 256 greys survive any saturation or vibrance, one after the other (`tests/filter_point.tcyr`).
  - The result is within half a level of the exact one, with no bias.
- **Negative**
  - These filters no longer match Rust 1.0.1 byte for byte. Values move by 0 or +1, never down: about half of them in
    the measurement above.
  - Whoever holds bytes of these filters in a test has to renew them.
- **Neutral**
  - The oracle (`scripts/oracle`) has no group for any of the nine, so nothing is to be added to `ACCEPTED` and the
    golden digests are unaffected. Rust's own tests for them hold as they are. What moved in ranga's tests are expected
    values that were worked out with the fraction dropped (`vibrance`, `auto_white_balance`, `vignette`, the pixel that
    pinned a luminance coefficient), each one level higher now.

## Alternatives considered

- **Leave a pixel alone when r = g = b.** That repairs the greys and leaves the bias, which is the larger error. It would
  also treat a NaN factor differently for greys than for the rest.
- **The luminance in f64.** The hair gets thinner and stays: 0.299 + 0.587 + 0.114 is not 1 in f64s either.
- **Only `saturation` and `vibrance`.** The others drop the same fraction for the same reason, and a picture usually goes
  through several.

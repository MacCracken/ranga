# 011 — Smooth sampling rounds to the nearest byte, and Oklab has a way to bytes

**Status**: Accepted (the maintainer, 2027-01-01, as gap G14 of salai's port)
**Date**: 2027-01-01

## Context

`resize`, `affine_transform` and `perspective_transform` work out a byte in f64s with the bilinear and the bicubic filter, and ended with
`as u8`, as Rust 1.0.1 does, which drops the fraction. [ADR 009](009-the-f32-filters-round-to-the-nearest-byte.md) repaired the same in
nine filters and didn't name these three.

- **A smaller picture was darker**: by 0.44 of a level on average for 17,632 random bytes of bilinear resizes, and 46 % of them were one
  below the nearest.
- **Flat areas lost a level.** The products of the cubic kernel's weights land on 76.99999999999996 for a uniform 77, and that became 76.
  433 of the 17,632 bilinear bytes had an exact value that is whole, and came out one below it.

Besides, Rust has no conversion from Oklab to sRGB but through a `LinRgba`. Its f32s round a first time, and a colour whose light lies at the
border between two bytes can come out on the wrong side: 236 of 14,855 channels of colours that were made to lie there.

## Decision

- **The bilinear and the bicubic filter give the nearest byte, half up**, in all three functions. The nearest-pixel filter copies, as before.
- **`resize` decides it on the exact value.** A sample of it lies at whole numbers over (m - 1), so a bilinear byte is a quotient of whole
  numbers. A bicubic one is worked out in f64s, and where these are within 2^-30 of a border a sum in 128 bits tells. That holds for
  results up to 65,537 pixels wide and high; beyond that the f64s decide.
- **The two transforms round the f64 that they have.** Their places come from a matrix that was inverted in f64s, so there is no exact
  value to go by.
- **`oklab_to_srgba` is new**: each channel is the byte nearest to the exact one. The f32 of the light decides, and at a border the three
  f64s of [ADR 010](010-oklab-is-the-nearest-f32.md), by the fifth power of the light and the twelfth of the border's, without a root.

## Consequences

- **Positive**
  - Of 824,704 bytes of resizes, 62,777 of them exactly between two, each is the nearest one, and so is each of 27,000 channels from Oklab
    (held against fractions).
  - A uniform picture stays what it is, at any size and with either filter.
  - `resize` is faster, bicubic 3.9 times and bilinear 1.3 times, as the weights of the bicubic filter are worked out once for a row and a
    column and the bilinear one is in whole numbers.
- **Negative**
  - `affine_transform` takes about 6 % longer.
  - These bytes no longer match Rust 1.0.1: they are the same or one higher. Whoever holds them in a test has to renew them.
- **Neutral**
  - The oracle has the smooth filters in groups of their own (`resize.smooth`, `affine_transform.smooth`, `perspective.smooth`), accepted up
    to one level. The nearest-pixel filter is still held to Rust byte for byte.
  - `gpu_resize` is unchanged. Its kernel rounds already, in f32s, so that it can differ from `resize` by a level.

## Alternatives considered

- **Add a half and drop the fraction.** 0.49999999999999994 + 0.5 is 1 in f64s, and an exact half that comes out as 76.49999999999999
  goes the wrong way. Every second pixel of a picture that is made twice as large lies at a half or a quarter.
- **Only `resize`.** The transforms drop the same fraction for the same reason.

# 010 — Oklab is the f32 nearest to the exact result

**Status**: Accepted (the maintainer, 2027-01-01, as gap G6 of salai's port)
**Date**: 2027-01-01

## Context

`lin_rgba_to_oklab`, `srgba_to_oklab` and `oklab_to_lin_rgba` worked in f32s with the matrices rounded to f32s, as Rust does. Two thirds
of their results were not one of the two f32s around the exact one: 18,480 of 28,668 values. What one sees of it is that **greys had a
tint**. A grey has next to no `a` and `b`: for (161, 161, 161) `a` is 0.00000000006. It came out as 0.0000002, as large as the last digit
of the numbers that cancel out there.

salai holds every number to 1 ulp of the exact result and takes its colours from here.

## Decision

The three functions give the f32 nearest to the exact result, for the decimals that Ottosson prints.

- **f64s are not enough.** They have no digit of a grey's `a` either, as 0.4122214708 is no f64. Where it matters the sums are kept in
  three f64s, with whole numbers for coefficients, by the steps below ganita's correctly rounded functions, as kiran and badal have
  them.
- **Mostly f64s do**, and they say when they don't: each result has a bound for its error, and only when that holds more than one f32
  the three f64s decide. That is so for every grey and for 1 of 8,000 other colours.
- **`srgba_to_oklab` no longer goes through a `LinRgba`**, whose f32s would round a first time.

## Consequences

- **Positive**
  - Checked against fractions and proven bounds: 28,668 values, none off by more than half an ulp. Of 16,777,216 colours in bytes, and
    24,000,000 others, the f64s said the same as the three f64s, each time that they could tell.
  - The same bits on every target: + - * /, and ganita's `ganita_f64_pow_cr`.
- **Negative**
  - Slower: from linear light 0.25 → 0.60 µs, from bytes 0.72 → 0.94, and back 0.12 → 0.13. A grey takes
    4 µs.
  - Private names of ganita (`_gcr_td_*`, `_gcr_two_prod`, `_gcr_two_sum`) are used, which a release may rename. The build would fail then.
  - `srgba_to_oklab(c)` and `lin_rgba_to_oklab(srgba_to_lin_rgba(c))` can differ in the last digits.
- **Neutral**
  - The oracle compares `oklab_to_oklch` and `oklch_to_oklab` with Rust on Rust's own Oklab, which `scripts/oracle/probe_core.cyr` works
    out as before. Its goldens are unchanged.

## Alternatives considered

- **f64s alone.** Right for most colours, and wrong for every grey.
- **Three f64s for all.** Simpler, and 4 µs for each colour.

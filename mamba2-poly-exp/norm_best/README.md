# RMSNorm under CKKS: the current best approximation, and what "best degree" means

A short handoff note. No new experiments are behind it: every number comes from runs
already committed on `mamba2-ckks-norm` (paths at the end).

## What is being approximated

Mamba-2 130m has 49 RMSNorms: 24 pre-norms (one before each block), 24 gated norms
(inside each block, before `out_proj`) and one final norm (`norm_f`). Each computes, per
token,

    v = mean(x^2) + eps          r = 1 / sqrt(v)          out = x * r * gamma

`v` and `x * r` are one multiplication each. The only non-polynomial part is `1/sqrt(v)`,
a single number per token.

## The current best: the "hybrid"

| norms | replacement | CKKS levels |
|---|---|---|
| 24 pre-norms | a learned constant divisor, `r = 1/c` (folded into `in_proj`) | **0** |
| 24 gated norms + `norm_f` | Chebyshev polynomial for `1/sqrt(v)` on that norm's own interval `[a, b]`, inputs outside it clamped to the edge | **9–13** (polynomial 7–11, plus 2) |

The constant divisors only work because the model was fine-tuned to live with them
(20M tokens, then 5M). The gated norms cannot also be constants: with both families
gone, activations blow up to inf. So they keep a real `1/sqrt`.

Perplexity, wikitext-2 (pretrained model → hybrid):

| split | L = 2048 | L = 8192 |
|---|---|---|
| validation | 21.50 → 22.15 (+0.65) | 23.26 → 24.23 (+0.97) |
| test | 20.51 → 21.12 (+0.61) | 23.01 → 24.36 (+1.36) |

## What "best degree" means

For each of the 25 norms that keep a `1/sqrt`:

1. **Pick the interval.** `[a, b]` covers the values `v` that norm actually sees:
   `a` = the 0.1% quantile, `b` = 30 × the largest value seen in calibration
   (6 × 8192 training tokens), then widened by 5% in log scale.
2. **The degree needed grows like √(b/a).** `1/sqrt` is hardest near 0, so a wide
   range `b/a` needs a high degree. Rule of thumb for 12 bits:
   degree ≈ 4·√(b/a). Our norms span `b/a` from about 350 to 200,000.
3. **Degree sets the depth.** OpenFHE's `EvalChebyshevSeries` (Paterson–Stockmeyer)
   costs:

   | degree up to | 5 | 13 | 27 | 59 | 119 | 247 | 495 | 1007 | 2031 |
   |---|---|---|---|---|---|---|---|---|---|
   | depth (levels) | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 |

   One more level roughly doubles the affordable degree.
4. **"Best" = the lowest depth that reaches the precision target**: worst-case relative
   error of 2⁻¹² (12 bits) everywhere on `[a, b]`. Depth is what decides how often you
   must bootstrap, so it is the cost being minimised.
5. **Newton steps never won.** The search (`fhe/ckks_invsqrt/design.py`) also tried
   polynomial + 1–3 Newton steps, at 3 levels per step. One extra Chebyshev level buys
   more precision than a 3-level Newton step, so every norm came out as a pure polynomial.

Two caveats on the word "best":
- **Only the top degree of each depth was tried** (119, 247, …), since at a fixed depth
  a higher degree is more accurate for free. A lower degree at the same depth would
  often still reach 12 bits with fewer multiplications: most norms land well above 12
  bits (12.4–24.3). That was not searched.
- **Narrowing the interval is the main lever.** With `b` = 10× the max instead of 30×,
  most degrees halve and drop one level (summed over the 25 norms, 206 → 185 levels),
  and perplexity is unchanged. The cost is rare inputs above `b`: a few in 10⁷,
  at most 2.4× over the edge. Those inputs need the clamp.

## Per-norm choices (b = 30× max, as evaluated above)

| norm | b/a | degree | poly depth | norm total | degree at b = 10× |
|---|---|---|---|---|---|
| gated.0 | 104,000 | 2031 | 11 | 13 | 1007 |
| gated.1 | 28,600 | 1007 | 10 | 12 | 495 |
| gated.2 | 5,380 | 495 | 9 | 11 | 247 |
| gated.3 | 2,190 | 247 | 8 | 10 | 119 |
| gated.4 | 353 | 119 | 7 | 9 | 59 |
| gated.5 | 974 | 247 | 8 | 10 | 119 |
| gated.6 | 584 | 119 | 7 | 9 | 59 |
| gated.7 | 1,730 | 247 | 8 | 10 | 119 |
| gated.8 | 4,550 | 495 | 9 | 11 | 247 |
| gated.9 | 844 | 119 | 7 | 9 | 119 |
| gated.10 | 729 | 119 | 7 | 9 | 119 |
| gated.11 | 10,200 | 495 | 9 | 11 | 247 |
| gated.12 | 2,760 | 247 | 8 | 10 | 119 |
| gated.13 | 561 | 119 | 7 | 9 | 59 |
| gated.14 | 2,010 | 247 | 8 | 10 | 119 |
| gated.15 | 1,650 | 247 | 8 | 10 | 119 |
| gated.16 | 381 | 119 | 7 | 9 | 59 |
| gated.17 | 860 | 119 | 7 | 9 | 119 |
| gated.18 | 1,270 | 247 | 8 | 10 | 119 |
| gated.19 | 197,000 | 2031 | 11 | 13 | 1007 |
| gated.20 | 75,600 | 2031 | 11 | 13 | 1007 |
| gated.21 | 4,460 | 495 | 9 | 11 | 247 |
| gated.22 | 2,650 | 247 | 8 | 10 | 119 |
| gated.23 | 905 | 119 | 7 | 9 | 119 |
| norm_f | 603 | 119 | 7 | 9 | 59 |

Each norm's exact `a`, `b` and the precision reached are in `ckks_choices` of the run's
`metrics.json` (below).

## What is and is not established

- **Perplexities come from plaintext simulation** (fp32) of these exact polynomials and
  the clamp. No CKKS noise is simulated.
- **No encrypted run of these 25 polynomials is recorded.**
  `fhe/ckks_invsqrt/bench.cpp` does exactly that in stock OpenFHE.
- **The clamp has no encrypted version yet.** It needs comparisons, so it will add
  levels on top of the 9–13.
- **Inputs below `a` are clamped harmlessly**: up to about 0.2% of a norm's tokens,
  all with tiny activations. With `b` = 30×, none land above `b`.
- **The fine-tuned weights are not in git** (`*.pt`, on the cluster).

## Where things are (`mamba2-poly-exp/`)

- `runs/norm_hybrid/robust_hi30_q1e-3_{validation,test}/`: the runs above.
  `metrics.json` → `ckks_choices` has per-norm `a`, `b`, degree, depth and bits.
  `robust_hi10_*` is the b = 10× variant.
- `fhe/ckks_invsqrt/design.py`: the degree search. `--emit` writes each norm's
  coefficients for `bench.cpp`.
- `fhe/ckks_invsqrt/bench.cpp`: the OpenFHE benchmark. Coefficients are in numpy's
  Chebyshev convention, and OpenFHE's `EvalChebyshevSeries` adds `c_0/2`, so `c_0` is
  doubled on load. Call: `EvalChebyshevSeries(ct_v, coeffs, a, b)`.
- `norm/`: the replacements and the trainer (`native_norm.py`, `distill_norm.py`).
- `cluster/job_norm_hybrid_*.sh`: each job's header records its results.

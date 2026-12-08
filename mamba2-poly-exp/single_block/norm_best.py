"""1/sqrt(v) for RMSNorm: the CKKS-only Chebyshev recipe, as the block scripts use it.

Source: branch `mamba2-norm-best-degree` (commit f9abb95):
  fhe/ckks_invsqrt/design.py        the degree search (copied below)
  real_mamba/ckks_invsqrt.py        ChebInvSqrt with the range guard (the clamp)
  eval/ckks_invsqrt/ckks_t12_m05_g.json   the result this reproduces

Per RMSNorm instance:
  1. [a, b] = the calibrated [min v, max v], widened by 5% in log scale.
  2. p(v) ~ 1/sqrt(v): Chebyshev series on [a, b], weighted least squares minimising
     RELATIVE error (weight sqrt(v)).
  3. degree = the top degree of an OpenFHE depth tier (5, 13, 27, ..., 2031), plus
     0..3 Newton steps at 3 levels each; the LOWEST DEPTH whose worst-case relative
     error on a log-uniform grid over [a, b] reaches 2^-12 wins. Newton never won.
  4. inputs outside [a, b] are CLAMPED to the edge (the "range guard"). The clamp
     needs comparisons, so it has no CKKS version yet; it is counted, not hidden.

On the ORIGINAL mamba2-130m weights (what these scripts load), with all 49 norms
replaced this way: +0.0001 / +0.0001 / +0.0002 / +0.0005 ppl at L = 512 / 2048 / 4096
/ 8192 (paired, wikitext-2 validation), with ~2e-5 of inputs clamped.

norm_best/README.md's "hybrid" (constant pre-norms; b = 30 x max, a = 0.1% quantile,
no log widening) needs that branch's FINE-TUNED weights, which are not in git; its
intervals and degrees do not apply to the original weights.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
from numpy.polynomial import chebyshev as C

from allpoly.ops import clenshaw

# design.py's OpenFHE EvalChebyshevSeries depth by degree upper bound. NOTE: this is
# one level LOWER per tier than allpoly.ops.cheb_depth (which the other operators in
# block_poly.py use); the two tables disagree and both are printed.
PS_DEPTH = [(5, 3), (13, 4), (27, 5), (59, 6), (119, 7), (247, 8), (495, 9), (1007, 10),
            (2031, 11)]
DEGREES = [d for d, _ in PS_DEPTH]
NEWTON_DEPTH = 3


def ps_depth(d: int) -> int:
    for top, depth in PS_DEPTH:
        if d <= top:
            return depth
    raise ValueError(d)


def widen_log(lo: float, hi: float, margin: float):
    llo, lhi = math.log(lo), math.log(hi)
    mid, half = 0.5 * (llo + lhi), 0.5 * (lhi - llo) * (1.0 + margin)
    return math.exp(mid - half), math.exp(mid + half)


def fit(a: float, b: float, d: int, n_pts: int | None = None) -> np.ndarray:
    """Chebyshev coefficients (numpy convention, series in t = (2v-a-b)/(b-a))."""
    n = n_pts or max(8 * (d + 1), 512)
    t = np.cos(np.pi * (np.arange(n) + 0.5) / n)
    v = 0.5 * (b - a) * t + 0.5 * (b + a)
    return C.chebfit(t, 1.0 / np.sqrt(v), d, w=np.sqrt(v))


def _evaluate(coef, a, b, v, newton):
    y = C.chebval((2.0 * v - a - b) / (b - a), coef)
    for _ in range(newton):
        y = y * (3.0 - v * y * y) / 2.0
    return y


def _worst_bits(y, v):
    rel = y * np.sqrt(v) - 1.0
    if not np.all(np.isfinite(rel)):
        return -np.inf
    return float(-np.log2(np.abs(rel).max() + 1e-300))


def choose(a: float, b: float, target_bits: float = 12.0, newton_max: int = 3):
    """design.py's sweep + cheapest: lowest depth (then degree) reaching target_bits."""
    v = np.exp(np.linspace(math.log(a), math.log(b), 4001))
    best = None
    for d in DEGREES:
        if best is not None and ps_depth(d) > best["depth"]:
            break                                   # deeper tiers cannot win
        coef = fit(a, b, d)
        for k in range(newton_max + 1):
            depth = ps_depth(d) + NEWTON_DEPTH * k
            bits = _worst_bits(_evaluate(coef, a, b, v, k), v)
            if bits >= target_bits and (best is None or (depth, d) < (best["depth"], best["degree"])):
                best = dict(degree=d, newton=k, depth=depth, worst_bits=bits, coef=coef)
    if best is None:
        raise ValueError(f"no degree <= {DEGREES[-1]} (+{newton_max} Newton) reaches "
                         f"{target_bits} bits on [{a:g}, {b:g}] (b/a = {b / a:.1e})")
    return best


def interval(v_min: float, v_max: float, log_margin: float = 0.05):
    """[a, b] = [v_min, v_max] widened by `log_margin` in log scale (ckks_t12_m05_g)."""
    return widen_log(float(v_min), float(v_max), log_margin)


class ChebInvSqrt(nn.Module):
    """y = p(clamp(v, a, b)), then `newton` Newton steps (0 in every README case)."""

    def __init__(self, a: float, b: float, target_bits: float = 12.0, newton_max: int = 3,
                 clamp: bool = True, name: str = ""):
        super().__init__()
        best = choose(a, b, target_bits, newton_max)
        self.a, self.b, self.clamp, self.name = float(a), float(b), clamp, name
        self.degree, self.newton = best["degree"], best["newton"]
        self.depth_ps = best["depth"]               # design.py's table
        self.worst_bits = best["worst_bits"]
        self.register_buffer("coeffs", torch.tensor(best["coef"], dtype=torch.float64))
        self.reset_counts()

    @property
    def depth_allpoly(self) -> int:
        from allpoly.ops import cheb_depth
        return cheb_depth(self.degree) + NEWTON_DEPTH * self.newton

    def reset_counts(self):
        self.n_in = self.n_below = self.n_above = 0

    @property
    def frac_below(self):
        return self.n_below / max(self.n_in, 1)

    @property
    def frac_above(self):
        return self.n_above / max(self.n_in, 1)

    def forward(self, v: torch.Tensor) -> torch.Tensor:
        v64 = v.double()
        self.n_in += v64.numel()
        self.n_below += int((v64 < self.a).sum())
        self.n_above += int((v64 > self.b).sum())
        if self.clamp:
            v64 = v64.clamp(self.a, self.b)          # ALLOW-CLAMP: part of the norm_best recipe
        t = (2.0 * v64 - (self.a + self.b)) / (self.b - self.a)
        y = clenshaw(self.coeffs.to(v64.device), t)
        for _ in range(self.newton):
            y = y * (3.0 - v64 * y * y) / 2.0
        return y.to(v.dtype)

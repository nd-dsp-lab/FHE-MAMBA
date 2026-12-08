#!/usr/bin/env python
"""ONE Mamba-2 block of mamba2-130m, plaintext, every non-polynomial operator
replaced by the polynomial an FHE circuit would evaluate.

A copy of block_exact.py with the six replacements below. After each one it prints:
  * the polynomial's output (same format as block_exact.py),
  * its error against the EXACT operator applied to the SAME input -- the
    operator's own approximation error, and
  * with --exact-ref, its error against block_exact.py's saved value -- the error
    accumulated through the block up to that point.

    python single_block/block_exact.py --layer 0 --seq-len 64
    python single_block/block_poly.py  --layer 0 --seq-len 64 \
        --exact-ref single_block/results/exact_layer0.pt

The replacements are the repo's best forms (allpoly/ops.py, allpoly/forward.py
PolyOps), fitted to ranges measured by the EXACT model on wikitext-2 train:

    exp(A*Delta)   degree-4 polynomial per head, P(0)=1 pinned        baby_mamba/polynomial.py
    softplus       Delta = Q(x)^2, Q Chebyshev fit to sqrt(softplus)  per head, never negative
    SiLU (conv)    Chebyshev interpolation, per channel (1792)
    SiLU (norm)    Chebyshev interpolation, per channel (1536)
    1/sqrt(v)      Chebyshev series on [min v, max v] widened 5% (log), lowest depth
                   reaching 12-bit relative error, inputs outside clamped  (norm_pre,
                   norm_gated; single_block/norm_best.py, from branch
                   mamba2-norm-best-degree). --invsqrt newton switches to allpoly's
                   degree-27 guess + Newton instead.

`A = -exp(A_log)` stays exact: it is an exp of a WEIGHT, which the server holds
in plaintext and can compute exactly. The layers before --layer also stay exact,
so the input to this block is the same in both scripts.

CALIBRATION. The fits need every operator's input range. If Phase A's cache
allpoly/results/calib.pt exists (64 x 2048 wikitext-2 train tokens, all layers)
it is used. Otherwise only layers 0..--layer are measured, with a progress line
per block, and cached as single_block/results/calib_upto_layer<L>_<B>x<len>.pt,
so later runs start immediately. --calib-blocks lowers the cost (fewer tokens
means narrower ranges and more inputs outside them: watch "outside the fitted
interval").
"""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F
from einops import rearrange

from common import (ROOT, RESULTS, banner, base_parser, block_input, check_mixer, compare,
                    conv_preact, get_ids, load, report, sequential_scan, split_proj)

from allpoly.forward import PolyOps, load_calibration, save_calibration
from allpoly.ops import cheb_depth
from norm_best import ChebInvSqrt, interval

GATES = ("exp", "softplus", "silu_conv", "silu_norm")
NORMS = ("norm_pre", "norm_gated")


@torch.no_grad()
def calibrate_up_to(model, blocks, layer, device):
    """Measure every operator's input range for layers 0..`layer` only.

    Same recording as allpoly.forward.calibrate (ExactOps, exact operators), but it
    stops after the studied block instead of running all 24 layers: for --layer 0
    that is ~1/24 of the work. PolyOps then fits polynomials for these layers only.
    """
    import time
    from allpoly.forward import ExactOps
    from real_mamba.patch import mamba2_reference_forward
    ops = ExactOps(record=True)
    bb = model.backbone
    t0 = time.time()
    for i in range(blocks.shape[0]):
        hidden = bb.embedding(blocks[i:i + 1].to(device)).float()
        residual = None
        for j in range(layer + 1):
            blk = bb.layers[j]
            residual = hidden if residual is None else residual + hidden
            h = ops.norm(j, "norm_pre", residual, blk.norm.weight, blk.norm.eps)
            hidden = mamba2_reference_forward(
                blk.mixer, h, ops.transition(j),
                gated_norm_override=ops.gated_norm(j, blk.mixer),
                gate_collector=ops.gate_collector, collector=ops.collector).float()
        el = time.time() - t0
        print(f"[calib] block {i + 1}/{blocks.shape[0]}  {el:.0f}s elapsed, "
              f"~{el / (i + 1) * (blocks.shape[0] - i - 1):.0f}s left", flush=True)
    return ops


def get_calibration(model, args):
    """Phase A's full calibration if it is available; otherwise measure layers 0..L
    and cache that under single_block/results/."""
    path = Path(args.calib_cache)
    if path.exists():
        print(f"[calib] loaded {path}")
        return load_calibration(path)
    local = RESULTS / f"calib_upto_layer{args.layer}_{args.calib_blocks}x{args.calib_len}.pt"
    if local.exists():
        print(f"[calib] loaded {local}")
        return load_calibration(local)
    from real_mamba.data import get_blocks
    print(f"[calib] {path} not found: measuring layers 0..{args.layer} on {args.calib_blocks} x "
          f"{args.calib_len} wikitext-2 TRAIN tokens (cached afterwards, so this runs once)")
    blocks = get_blocks("wikitext2", "train", args.calib_len, verbose=False)[0][: args.calib_blocks]
    calib = calibrate_up_to(model, blocks, args.layer, args.device)
    RESULTS.mkdir(parents=True, exist_ok=True)
    save_calibration(calib, local)
    print(f"[calib] saved {local}")
    return calib


@torch.no_grad()
def main():
    ap = base_parser(__doc__.splitlines()[1])
    ap.add_argument("--exact-ref", default=None,
                    help="block_exact.py's saved .pt for the same --layer and input")
    ap.add_argument("--calib-cache", default=str(ROOT / "allpoly" / "results" / "calib.pt"))
    ap.add_argument("--calib-blocks", type=int, default=64)
    ap.add_argument("--calib-len", type=int, default=2048)
    # degrees: defaults are the Phase A / Phase B picks (exp 4, softplus Q13, SiLU conv 7,
    # SiLU norm 13). 1/sqrt: the CKKS Chebyshev recipe (ckks_t12_m05_g) by default
    ap.add_argument("--degree-exp", type=int, default=4)
    ap.add_argument("--degree-softplus-q", type=int, default=13,
                    help="degree of Q in Delta = Q(x)^2. Phase A/B: Q13 (6 levels), indistinguishable from exact")
    ap.add_argument("--degree-silu-conv", type=int, default=7,
                    help="Phase A: d7 is the only stable degree at the conv site (5 levels)")
    ap.add_argument("--degree-silu-norm", type=int, default=13,
                    help="Phase A: d13 is best at the gated-norm site (5 levels)")
    ap.add_argument("--invsqrt", choices=("cheb", "newton"), default="cheb",
                    help="cheb: norm_best.py, the evaluated recipe (default). "
                         "newton: allpoly's degree-27 guess + Newton (never evaluated)")
    ap.add_argument("--norm-target-bits", type=float, default=12.0,
                    help="[cheb] worst-case relative precision the degree must reach")
    ap.add_argument("--norm-log-margin", type=float, default=0.05,
                    help="[cheb] widening of [min v, max v], in log scale")
    ap.add_argument("--norm-newton-max", type=int, default=3,
                    help="[cheb] Newton steps the degree search may add (it never chose any)")
    ap.add_argument("--no-norm-clamp", action="store_true",
                    help="[cheb] do not clamp v to [a, b]: shows what the polynomial alone does")
    ap.add_argument("--degree-invsqrt", type=int, default=27, help="[newton] Chebyshev starting guess")
    ap.add_argument("--newton", type=int, default=None,
                    help="[newton] Newton steps (default: fewest that reach --invsqrt-target)")
    ap.add_argument("--invsqrt-target", type=float, default=2.0 ** -12)
    ap.add_argument("--margin", type=float, default=0.05, help="SiLU/softplus interval widening")
    ap.add_argument("--v-margin", type=float, default=2.0, help="[newton] multiplicative widening of v's range")
    ap.add_argument("--exp-margin", type=float, default=0.25)
    ap.add_argument("--save", default=None, help="default: single_block/results/poly_layer<L>.pt")
    args = ap.parse_args()
    torch.manual_seed(0)
    n, L = args.n_show, args.layer

    model, cfg = load(args.device)
    ids = get_ids(args).to(args.device)
    blk = model.backbone.layers[L]
    mixer = blk.mixer
    check_mixer(mixer)

    ref = None
    if args.exact_ref:
        ref = torch.load(args.exact_ref, weights_only=False)
        if ref["layer"] != L or not torch.equal(ref["ids"], ids.cpu()):
            raise SystemExit(f"--exact-ref {args.exact_ref} was made for a different layer or input")
        print(f"[ref] comparing against {args.exact_ref}")

    # -- fit the polynomials -----------------------------------------------------
    calib = get_calibration(model, args)
    ops = PolyOps(calib, GATES + (NORMS if args.invsqrt == "newton" else ()), degree_exp=args.degree_exp,
                  degree_softplus_q=args.degree_softplus_q,
                  degree_silu_conv=args.degree_silu_conv, degree_silu_norm=args.degree_silu_norm,
                  degree_invsqrt=args.degree_invsqrt, newton=args.newton,
                  invsqrt_target=args.invsqrt_target, margin=args.margin,
                  v_margin=args.v_margin, exp_margin=args.exp_margin).to(args.device)
    P_exp = ops.mods[("exp", L)]
    P_softplus = ops.mods[("softplus", L)]
    P_silu_conv = ops.mods[("silu_conv", L)]
    P_silu_norm = ops.mods[("silu_norm", L)]
    if args.invsqrt == "newton":
        P_inv_pre, P_inv_gated = ops.mods[("norm_pre", L)], ops.mods[("norm_gated", L)]
    else:
        P_inv_pre, P_inv_gated = (
            ChebInvSqrt(*interval(calib.stats[site][L]["min"].min(), calib.stats[site][L]["max"].max(),
                                  args.norm_log_margin),
                        target_bits=args.norm_target_bits, newton_max=args.norm_newton_max,
                        clamp=not args.no_norm_clamp, name=f"{site}:{L}").to(args.device)
            for site in NORMS)
    inv_label = ("Chebyshev guess + Newton" if args.invsqrt == "newton" else
                 "Chebyshev series" + ("" if args.no_norm_clamp else ", clamped to [a, b]"))
    exp_lo, exp_hi = ops.exp_iv[L]

    banner(f"POLYNOMIALS FITTED FOR BLOCK {L}  (levels from OpenFHE's degree->depth table)")
    print(f"  exp        degree {args.degree_exp} per head, P(0)=1 pinned        "
          f"{cheb_depth(args.degree_exp)} levels   ({P_exp.n_degenerate} heads exactly 0)")
    print(f"  softplus   Q(x)^2, Q degree {args.degree_softplus_q} per head         "
          f"{P_softplus.depth} levels")
    print(f"  silu_conv  degree {args.degree_silu_conv} per channel                "
          f"{P_silu_conv.depth} levels")
    print(f"  silu_norm  degree {args.degree_silu_norm} per channel                "
          f"{P_silu_norm.depth} levels")
    for nm, m in (("norm_pre", P_inv_pre), ("norm_gated", P_inv_gated)):
        if args.invsqrt == "newton":
            print(f"  {nm:<10} 1/sqrt on v in [{m.lo:.3e}, {m.hi:.3e}] (ratio {m.hi / m.lo:.1e}): "
                  f"guess degree {m.degree} + {m.newton} Newton  {m.depth} levels  "
                  f"(guess rel err {m.init_rel_err_max:.2e}"
                  + (f", after Newton {m.final_rel_err_on_grid:.2e} on a dense grid)" if args.newton is None else ")"))
        else:
            print(f"  {nm:<10} 1/sqrt on v in [{m.a:.3e}, {m.b:.3e}] (ratio {m.b / m.a:.1e}): "
                  f"degree {m.degree} + {m.newton} Newton, {m.worst_bits:.1f} bits worst case  "
                  f"{m.depth_allpoly} levels (norm_best's table: {m.depth_ps}); "
                  f"+2 for v = mean(x^2) and x*r")

    def against_ref(key, t):
        if ref is not None and key in ref:
            compare("vs block_exact.py (accumulated)", t, ref[key].to(t.device))

    def outside(m):
        if isinstance(m, ChebInvSqrt):
            print(f"      inputs outside [a, b]: below {m.frac_below:.3e}, above {m.frac_above:.3e}"
                  + ("" if m.clamp else "  (NOT clamped: extrapolated)"))
        else:
            print(f"      inputs outside the fitted interval: {m.frac_out:.3e}")

    hidden, residual = block_input(model, ids, L)
    S = {"ids": ids.cpu(), "layer": L}

    banner(f"BLOCK {L} -- POLYNOMIAL")
    # -- residual add --------------------------------------------------------
    residual = hidden if residual is None else residual + hidden
    x = residual.float()
    report("block input (residual stream)", x, n)
    against_ref("block_in", x)
    S["block_in"] = x

    # -- RMSNorm (norm_pre): polynomial 1/sqrt -----------------------------------
    v = x.square().mean(-1, keepdim=True) + blk.norm.eps
    report("RMSNorm norm_pre | v = mean(x^2)+eps (input to 1/sqrt)", v, n)
    inv = P_inv_pre(v)
    report(f"RMSNorm norm_pre | POLY 1/sqrt(v)  ({inv_label})", inv, n)
    compare("vs exact 1/sqrt on same input", inv, torch.rsqrt(v))
    against_ref("norm_pre.inv_rms", inv)
    outside(P_inv_pre)
    h = x * inv * blk.norm.weight.float()
    report("RMSNorm norm_pre | POLY output x*1/sqrt(v)*w", h, n)
    against_ref("norm_pre.out", h)
    S.update({"norm_pre.v": v, "norm_pre.inv_rms": inv, "norm_pre.out": h})

    # -- in_proj, split ----------------------------------------------------------
    gate, xBC, dt_raw = split_proj(mixer, mixer.in_proj(h))

    # -- conv1d + SiLU -------------------------------------------------------------
    xBC_pre = conv_preact(mixer, xBC).float()
    report("SiLU silu_conv | input (conv1d output)", xBC_pre, n)
    against_ref("silu_conv.in", xBC_pre)
    xBC = P_silu_conv(xBC_pre)
    report(f"SiLU silu_conv | POLY SiLU output (degree {args.degree_silu_conv})", xBC, n)
    compare("vs exact SiLU on same input", xBC, F.silu(xBC_pre))
    against_ref("silu_conv.out", xBC)
    outside(P_silu_conv)
    S.update({"silu_conv.in": xBC_pre, "silu_conv.out": xBC})
    d_ssm = getattr(mixer, "d_ssm", mixer.d_inner)
    G, N = mixer.ngroups, mixer.d_state
    xs, Bm, Cm = torch.split(xBC, [d_ssm, G * N, G * N], dim=-1)

    # -- softplus as Q(x)^2 ----------------------------------------------------
    sp_in = dt_raw + mixer.dt_bias.float()
    report("softplus | input dt_raw + dt_bias", sp_in, n)
    against_ref("softplus.in", sp_in)
    dt = P_softplus(sp_in)
    report(f"softplus | POLY Delta = Q(x)^2 (Q degree {args.degree_softplus_q})", dt, n)
    compare("vs exact softplus on same input", dt, F.softplus(sp_in))
    against_ref("softplus.out", dt)
    outside(P_softplus)
    print(f"      frac(Delta<0)={(dt < 0).float().mean():.3e}  (0 by construction)")
    S.update({"softplus.in": sp_in, "softplus.out": dt})

    # -- exponentials --------------------------------------------------------------
    A = -torch.exp(mixer.A_log.float())
    report("exp of weight | A = -exp(A_log)  (plaintext under FHE: kept exact)", A[None], n)
    z = A * dt
    report("exp gate | input z = A*Delta", z, n)
    against_ref("exp.in", z)
    a = P_exp(z)
    report(f"exp gate | POLY a = P(z) (degree {args.degree_exp}, per head)", a, n)
    compare("vs exact exp on same input", a, torch.exp(z))
    against_ref("exp.out", a)
    print(f"      inputs outside the fitted interval: "
          f"{((z < exp_lo) | (z > exp_hi)).float().mean():.3e}")
    print(f"      decay safety: frac(a>1)={(a > 1).float().mean():.3e}  "
          f"frac(a<0)={(a < 0).float().mean():.3e}  max a={a.max():.4f}")
    S.update({"A": A, "exp.in": z, "exp.out": a})

    # -- scan (unchanged: already only + and x) -------------------------------------
    D = mixer.D.float()
    if getattr(mixer, "D_has_hdim", False):
        D = rearrange(D, "(h p) -> h p", p=mixer.headdim)
    y, state = sequential_scan(
        rearrange(xs, "b l (h p) -> b l h p", p=mixer.headdim), dt, a,
        rearrange(Bm, "b l (g n) -> b l g n", g=G), rearrange(Cm, "b l (g n) -> b l g n", g=G), D)
    y = rearrange(y, "b l h p -> b l (h p)")
    report("scan | y (output of the recurrence)", y, n)
    against_ref("scan.y", y)
    S.update({"scan.y": y, "scan.final_state": state})

    # -- gated RMSNorm: SiLU then 1/sqrt ---------------------------------------------
    gate = gate.float()
    report("SiLU silu_norm | input (gate z)", gate, n)
    against_ref("silu_norm.in", gate)
    g = P_silu_norm(gate)
    report(f"SiLU silu_norm | POLY SiLU output (degree {args.degree_silu_norm})", g, n)
    compare("vs exact SiLU on same input", g, F.silu(gate))
    against_ref("silu_norm.out", g)
    outside(P_silu_norm)
    u = y * g
    v2 = u.square().mean(-1, keepdim=True) + mixer.norm.eps
    report("RMSNorm norm_gated | v = mean((y*silu(z))^2)+eps (input to 1/sqrt)", v2, n)
    against_ref("norm_gated.v", v2)
    inv2 = P_inv_gated(v2)
    report(f"RMSNorm norm_gated | POLY 1/sqrt(v)  ({inv_label})", inv2, n)
    compare("vs exact 1/sqrt on same input", inv2, torch.rsqrt(v2))
    against_ref("norm_gated.inv_rms", inv2)
    outside(P_inv_gated)
    o = u * inv2 * mixer.norm.weight.float()
    report("RMSNorm norm_gated | POLY output", o, n)
    against_ref("norm_gated.out", o)
    S.update({"silu_norm.in": gate, "silu_norm.out": g, "norm_gated.v": v2,
              "norm_gated.inv_rms": inv2, "norm_gated.out": o})

    # -- out_proj ----------------------------------------------------------------------
    out = mixer.out_proj(o).float()
    report("BLOCK OUTPUT | mixer output (hidden passed to the next block)", out, n)
    against_ref("block_out", out)
    report("BLOCK OUTPUT | residual + hidden (next block's residual stream)", residual + out, n)
    if ref is not None:
        compare("residual + hidden vs block_exact.py",
                residual + out, (ref["residual_out"] + ref["block_out"]).to(out.device))
    S.update({"block_out": out, "residual_out": residual})

    path = args.save or RESULTS / f"poly_layer{L}.pt"
    RESULTS.mkdir(parents=True, exist_ok=True)
    torch.save({k: (t.detach().cpu() if torch.is_tensor(t) else t) for k, t in S.items()}, path)
    print(f"\n[saved] every intermediate -> {path}")


if __name__ == "__main__":
    main()

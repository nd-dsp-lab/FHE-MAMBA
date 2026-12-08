#!/usr/bin/env python
"""ONE Mamba-2 block of mamba2-130m, plaintext, every operator EXACT.

This is the benchmark that block_poly.py is compared against. It prints the
result after every non-polynomial operator in the block and saves every
intermediate to single_block/results/exact_layer<L>.pt.

    python single_block/block_exact.py --layer 0 --seq-len 64

The block, written out (mamba_ssm Block with fused_add_norm, + Mamba2 mixer):

    residual = hidden + residual                         (block input)
    v        = mean(residual^2) + eps
    h        = residual * 1/sqrt(v) * w_norm             RMSNorm (norm_pre)      <- 1/sqrt
    gate, xBC, dt_raw = split(in_proj(h))
    xBC      = SiLU(conv1d(xBC))                         SiLU (silu_conv)         <- SiLU
    x, B, C  = split(xBC)
    Delta    = softplus(dt_raw + dt_bias)                softplus                 <- softplus
    A        = -exp(A_log)                               exp of a WEIGHT: plaintext under FHE
    a        = exp(A * Delta)                            decay gate (exp)         <- exp
    y_t      = C_t h_t + D x_t,  h_t = a_t h_{t-1} + Delta_t x_t B_t^T          (scan)
    g        = SiLU(gate)                                SiLU (silu_norm)         <- SiLU
    u        = y * g
    out      = u * 1/sqrt(mean(u^2) + eps) * w_gated     RMSNorm (norm_gated)    <- 1/sqrt
    hidden   = out_proj(out)                             (block output, with residual)

The scan is the literal per-timestep recurrence, as a circuit would compute it.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from einops import rearrange

from common import (RESULTS, banner, base_parser, block_input, check_mixer, conv_preact,
                    get_ids, load, report, self_check, sequential_scan, split_proj)


@torch.no_grad()
def main():
    ap = base_parser(__doc__.splitlines()[1])
    ap.add_argument("--save", default=None, help="default: single_block/results/exact_layer<L>.pt")
    args = ap.parse_args()
    torch.manual_seed(0)
    n = args.n_show

    model, cfg = load(args.device)
    ids = get_ids(args).to(args.device)
    blk = model.backbone.layers[args.layer]
    mixer = blk.mixer
    check_mixer(mixer)
    S = {"ids": ids.cpu(), "layer": args.layer}

    hidden, residual = block_input(model, ids, args.layer)

    banner(f"BLOCK {args.layer} -- EXACT")
    # -- residual add ------------------------------------------------------
    residual = hidden if residual is None else residual + hidden
    x = residual.float()
    report("block input (residual stream)", x, n)
    S["block_in"] = x

    # -- RMSNorm (norm_pre) ---------------------------------------------------
    v = x.square().mean(-1, keepdim=True) + blk.norm.eps
    report("RMSNorm norm_pre | v = mean(x^2)+eps (input to 1/sqrt)", v, n)
    inv = torch.rsqrt(v)
    report("RMSNorm norm_pre | EXACT 1/sqrt(v)", inv, n)
    h = x * inv * blk.norm.weight.float()
    report("RMSNorm norm_pre | EXACT output x*1/sqrt(v)*w", h, n)
    S.update({"norm_pre.v": v, "norm_pre.inv_rms": inv, "norm_pre.out": h})

    # -- in_proj, split --------------------------------------------------------
    gate, xBC, dt_raw = split_proj(mixer, mixer.in_proj(h))

    # -- conv1d + SiLU ---------------------------------------------------------
    xBC_pre = conv_preact(mixer, xBC).float()
    report("SiLU silu_conv | input (conv1d output)", xBC_pre, n)
    xBC = F.silu(xBC_pre)
    report("SiLU silu_conv | EXACT SiLU output", xBC, n)
    S.update({"silu_conv.in": xBC_pre, "silu_conv.out": xBC})
    d_ssm = getattr(mixer, "d_ssm", mixer.d_inner)
    G, N = mixer.ngroups, mixer.d_state
    xs, Bm, Cm = torch.split(xBC, [d_ssm, G * N, G * N], dim=-1)

    # -- softplus --------------------------------------------------------------
    sp_in = dt_raw + mixer.dt_bias.float()
    report("softplus | input dt_raw + dt_bias", sp_in, n)
    dt = F.softplus(sp_in)
    report("softplus | EXACT Delta = softplus(.)", dt, n)
    S.update({"softplus.in": sp_in, "softplus.out": dt})

    # -- exponentials ----------------------------------------------------------
    A = -torch.exp(mixer.A_log.float())
    report("exp of weight | A = -exp(A_log)  (plaintext under FHE: not replaced)", A[None], n)
    z = A * dt
    report("exp gate | input z = A*Delta", z, n)
    a = torch.exp(z)
    report("exp gate | EXACT a = exp(z)", a, n)
    print(f"      decay safety: frac(a>1)={(a > 1).float().mean():.3e}  "
          f"frac(a<0)={(a < 0).float().mean():.3e}")
    S.update({"A": A, "exp.in": z, "exp.out": a})

    # -- scan -------------------------------------------------------------------
    D = mixer.D.float()
    if getattr(mixer, "D_has_hdim", False):
        D = rearrange(D, "(h p) -> h p", p=mixer.headdim)
    y, state = sequential_scan(
        rearrange(xs, "b l (h p) -> b l h p", p=mixer.headdim), dt, a,
        rearrange(Bm, "b l (g n) -> b l g n", g=G), rearrange(Cm, "b l (g n) -> b l g n", g=G), D)
    y = rearrange(y, "b l h p -> b l (h p)")
    report("scan | y (output of the recurrence)", y, n)
    S.update({"scan.y": y, "scan.final_state": state})

    # -- gated RMSNorm: SiLU then 1/sqrt ---------------------------------------
    gate = gate.float()
    report("SiLU silu_norm | input (gate z)", gate, n)
    g = F.silu(gate)
    report("SiLU silu_norm | EXACT SiLU output", g, n)
    u = y * g
    v2 = u.square().mean(-1, keepdim=True) + mixer.norm.eps
    report("RMSNorm norm_gated | v = mean((y*silu(z))^2)+eps (input to 1/sqrt)", v2, n)
    inv2 = torch.rsqrt(v2)
    report("RMSNorm norm_gated | EXACT 1/sqrt(v)", inv2, n)
    o = u * inv2 * mixer.norm.weight.float()
    report("RMSNorm norm_gated | EXACT output", o, n)
    S.update({"silu_norm.in": gate, "silu_norm.out": g, "norm_gated.v": v2,
              "norm_gated.inv_rms": inv2, "norm_gated.out": o})

    # -- out_proj ----------------------------------------------------------------
    out = mixer.out_proj(o).float()
    report("BLOCK OUTPUT | mixer output (hidden passed to the next block)", out, n)
    report("BLOCK OUTPUT | residual + hidden (next block's residual stream)", residual + out, n)
    S.update({"block_out": out, "residual_out": residual})

    print()
    self_check(mixer, h, out)

    path = args.save or RESULTS / f"exact_layer{args.layer}.pt"
    RESULTS.mkdir(parents=True, exist_ok=True)
    torch.save({k: (t.detach().cpu() if torch.is_tensor(t) else t) for k, t in S.items()}, path)
    print(f"[saved] every intermediate -> {path}")
    print(f"        pass it to block_poly.py with --exact-ref {path}")


if __name__ == "__main__":
    main()

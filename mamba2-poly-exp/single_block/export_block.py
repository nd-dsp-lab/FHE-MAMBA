#!/usr/bin/env python
"""Export everything block_poly.cpp needs into ONE binary file.

The C++ port (block_poly.cpp) runs the polynomial block; it cannot download the
checkpoint, tokenize, calibrate or fit. This script does those Python-only steps
with the SAME code and the SAME flags as block_poly.py, and writes:

  meta.*     sizes, eps, degrees, and the banner numbers block_poly.py prints
  w.*        block --layer's weights (norm, in_proj, conv1d, dt_bias, A_log, D,
             gated-norm weight, out_proj)
  block_in   the residual stream entering the block (layers before it run exactly)
  p.*        every fitted polynomial: coefficients, intervals, Newton steps
  exact.*    block_exact.py's intermediates   (with --exact-ref)
  pyref.*    block_poly.py's intermediates    (with --poly-ref): lets the C++
             check that it reproduces the Python polynomial block

    python single_block/block_exact.py --layer 0
    python single_block/block_poly.py  --layer 0 --exact-ref single_block/results/exact_layer0.pt
    python single_block/export_block.py --layer 0 \
        --exact-ref single_block/results/exact_layer0.pt \
        --poly-ref  single_block/results/poly_layer0.pt
    ./single_block/block_poly single_block/results/export_layer0.bin
    ./single_block/block_exact single_block/results/export_layer0.bin

For block_exact.cpp alone, --no-polys skips calibration and fitting (no p.* tensors):
    python single_block/export_block.py --layer 0 --no-polys \
        --exact-ref single_block/results/exact_layer0.pt

Polynomial flags (--degree-*, --margin, --invsqrt, ...) must match the block_poly.py
run given as --poly-ref, or the pyref comparison measures a different fit.

FILE FORMAT (little-endian), read by block_poly.cpp's `load`:
  b"SBLK1\\n", uint32 count, then per tensor:
  uint32 name_len, name bytes, uint8 dtype (0 = float32, 1 = float64),
  uint32 ndim, int64 dims[ndim], raw data (row-major)
"""
from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
import torch

from common import RESULTS, ROOT, base_parser, block_input, check_mixer, get_ids, load

from allpoly.forward import PolyOps
from allpoly.ops import ChebPerChannel, PolyInvSqrt, cheb_depth
from block_poly import GATES, NORMS, get_calibration
from norm_best import ChebInvSqrt, interval

MAGIC = b"SBLK1\n"


def write_bin(path, tensors: dict) -> None:
    with open(path, "wb") as f:
        f.write(MAGIC)
        f.write(struct.pack("<I", len(tensors)))
        for name, t in tensors.items():
            a = t.detach().cpu().numpy() if torch.is_tensor(t) else np.asarray(t)
            if a.dtype == np.float64:
                code, a = 1, np.ascontiguousarray(a, dtype="<f8")
            else:
                code, a = 0, np.ascontiguousarray(a, dtype="<f4")
            nb = name.encode()
            f.write(struct.pack("<I", len(nb)) + nb + struct.pack("<BI", code, a.ndim))
            f.write(struct.pack(f"<{a.ndim}q", *a.shape))
            f.write(a.tobytes())


def read_bin(path) -> dict:
    """The same format back into numpy, e.g. to inspect what block_poly.cpp saved."""
    out = {}
    with open(path, "rb") as f:
        assert f.read(len(MAGIC)) == MAGIC, "not an SBLK1 file"
        (n,) = struct.unpack("<I", f.read(4))
        for _ in range(n):
            (ln,) = struct.unpack("<I", f.read(4))
            name = f.read(ln).decode()
            code, nd = struct.unpack("<BI", f.read(5))
            shape = struct.unpack(f"<{nd}q", f.read(8 * nd))
            dt = np.dtype("<f8" if code == 1 else "<f4")
            out[name] = np.frombuffer(f.read(dt.itemsize * int(np.prod(shape))), dtype=dt).reshape(shape)
    return out


def cheb_channel(prefix, m: ChebPerChannel) -> dict:
    return {f"{prefix}.coeffs": m.coeffs, f"{prefix}.mid": m.mid, f"{prefix}.inv_half": m.inv_half,
            f"{prefix}.square": np.float64(1.0 if m.square else 0.0),
            f"{prefix}.degree": np.float64(m.degree), f"{prefix}.depth": np.float64(m.depth)}


def inv_sqrt(prefix, m) -> dict:
    if isinstance(m, ChebInvSqrt):
        return {f"{prefix}.kind": np.float64(0), f"{prefix}.coeffs": m.coeffs.double(),
                f"{prefix}.a": np.float64(m.a), f"{prefix}.b": np.float64(m.b),
                f"{prefix}.newton": np.float64(m.newton), f"{prefix}.clamp": np.float64(m.clamp),
                f"{prefix}.degree": np.float64(m.degree), f"{prefix}.worst_bits": np.float64(m.worst_bits),
                f"{prefix}.depth_allpoly": np.float64(m.depth_allpoly),
                f"{prefix}.depth_ps": np.float64(m.depth_ps)}
    assert isinstance(m, PolyInvSqrt)
    return {f"{prefix}.kind": np.float64(1), f"{prefix}.coeffs": m.coeffs.float(),
            f"{prefix}.a": np.float64(m.lo), f"{prefix}.b": np.float64(m.hi),
            f"{prefix}.newton": np.float64(m.newton), f"{prefix}.degree": np.float64(m.degree),
            f"{prefix}.depth": np.float64(m.depth),
            f"{prefix}.init_rel_err_max": np.float64(m.init_rel_err_max),
            f"{prefix}.final_rel_err": np.float64(m.final_rel_err_on_grid)}


def fitted_polys(model, args, L) -> dict:
    """The same calibration and fit block_poly.py makes, as p.* tensors."""
    calib = get_calibration(model, args)
    ops = PolyOps(calib, GATES + (NORMS if args.invsqrt == "newton" else ()), degree_exp=args.degree_exp,
                  degree_softplus_q=args.degree_softplus_q,
                  degree_silu_conv=args.degree_silu_conv, degree_silu_norm=args.degree_silu_norm,
                  degree_invsqrt=args.degree_invsqrt, newton=args.newton,
                  invsqrt_target=args.invsqrt_target, margin=args.margin,
                  v_margin=args.v_margin, exp_margin=args.exp_margin)
    if args.invsqrt == "newton":
        P_inv_pre, P_inv_gated = ops.mods[("norm_pre", L)], ops.mods[("norm_gated", L)]
    else:
        P_inv_pre, P_inv_gated = (
            ChebInvSqrt(*interval(calib.stats[site][L]["min"].min(), calib.stats[site][L]["max"].max(),
                                  args.norm_log_margin),
                        target_bits=args.norm_target_bits, newton_max=args.norm_newton_max,
                        clamp=not args.no_norm_clamp, name=f"{site}:{L}")
            for site in NORMS)
    P_exp = ops.mods[("exp", L)]
    exp_lo, exp_hi = ops.exp_iv[L]
    T = {
        # exp: per-head power-basis coefficients in t = z / s_h, evaluated by z*inv_scale
        "p.exp.coeffs": P_exp.coeffs.float(), "p.exp.inv_scales": P_exp.inv_scales.float(),
        "p.exp.lo": exp_lo.float(), "p.exp.hi": exp_hi.float(),
        "p.exp.degree": np.float64(P_exp.degree), "p.exp.depth": np.float64(cheb_depth(args.degree_exp)),
        "p.exp.n_degenerate": np.float64(P_exp.n_degenerate),
    }
    T.update(cheb_channel("p.softplus", ops.mods[("softplus", L)]))
    T.update(cheb_channel("p.silu_conv", ops.mods[("silu_conv", L)]))
    T.update(cheb_channel("p.silu_norm", ops.mods[("silu_norm", L)]))
    T.update(inv_sqrt("p.norm_pre", P_inv_pre))
    T.update(inv_sqrt("p.norm_gated", P_inv_gated))
    return T


@torch.no_grad()
def main():
    ap = base_parser(__doc__.splitlines()[0])
    ap.add_argument("--exact-ref", default=None, help="block_exact.py's .pt for the same layer/input")
    ap.add_argument("--poly-ref", default=None, help="block_poly.py's .pt for the same layer/input/flags")
    ap.add_argument("--no-polys", action="store_true",
                    help="skip calibration and fitting: enough for block_exact.cpp, not block_poly.cpp")
    ap.add_argument("--out", default=None, help="default: single_block/results/export_layer<L>.bin")
    # ---- identical to block_poly.py's polynomial flags (keep in sync) ----
    ap.add_argument("--calib-cache", default=str(ROOT / "allpoly" / "results" / "calib.pt"))
    ap.add_argument("--calib-blocks", type=int, default=64)
    ap.add_argument("--calib-len", type=int, default=2048)
    ap.add_argument("--degree-exp", type=int, default=4)
    ap.add_argument("--degree-softplus-q", type=int, default=13)
    ap.add_argument("--degree-silu-conv", type=int, default=7)
    ap.add_argument("--degree-silu-norm", type=int, default=13)
    ap.add_argument("--invsqrt", choices=("cheb", "newton"), default="cheb")
    ap.add_argument("--norm-target-bits", type=float, default=12.0)
    ap.add_argument("--norm-log-margin", type=float, default=0.05)
    ap.add_argument("--norm-newton-max", type=int, default=3)
    ap.add_argument("--no-norm-clamp", action="store_true")
    ap.add_argument("--degree-invsqrt", type=int, default=27)
    ap.add_argument("--newton", type=int, default=None)
    ap.add_argument("--invsqrt-target", type=float, default=2.0 ** -12)
    ap.add_argument("--margin", type=float, default=0.05)
    ap.add_argument("--v-margin", type=float, default=2.0)
    ap.add_argument("--exp-margin", type=float, default=0.25)
    args = ap.parse_args()
    L = args.layer

    model, cfg = load(args.device)
    ids = get_ids(args).to(args.device)
    blk = model.backbone.layers[L]
    mx = blk.mixer
    check_mixer(mx)
    if getattr(mx, "D_has_hdim", False) or mx.in_proj.bias is not None:
        raise NotImplementedError("D_has_hdim / in_proj bias: not in mamba2-130m, not ported")

    hidden, residual = block_input(model, ids, L)
    x = (hidden if residual is None else residual + hidden).float()
    T = {
        "meta.layer": np.float64(L), "meta.seq_len": np.float64(ids.shape[1]),
        "meta.d_model": np.float64(mx.d_model), "meta.d_ssm": np.float64(getattr(mx, "d_ssm", mx.d_inner)),
        "meta.nheads": np.float64(mx.nheads), "meta.headdim": np.float64(mx.headdim),
        "meta.d_state": np.float64(mx.d_state), "meta.ngroups": np.float64(mx.ngroups),
        "meta.d_conv": np.float64(mx.d_conv),
        "meta.eps_pre": np.float64(blk.norm.eps), "meta.eps_gated": np.float64(mx.norm.eps),
        "meta.invsqrt_newton_given": np.float64(args.newton is not None),
        "ids": ids.float(),
        "block_in": x,
        "w.norm_pre": blk.norm.weight.float(),
        "w.in_proj": mx.in_proj.weight.float(),                  # (d_in_proj, d_model)
        "w.conv": mx.conv1d.weight.float()[:, 0, :],               # (conv_dim, d_conv)
        "w.conv_bias": mx.conv1d.bias.float(),
        "w.dt_bias": mx.dt_bias.float(), "w.A_log": mx.A_log.float(), "w.D": mx.D.float(),
        "w.norm_gated": mx.norm.weight.float(),
        "w.out_proj": mx.out_proj.weight.float(),                # (d_model, d_inner)
    }
    if not args.no_polys:
        T.update(fitted_polys(model, args, L))

    for flag, prefix in ((args.exact_ref, "exact."), (args.poly_ref, "pyref.")):
        if not flag:
            continue
        ref = torch.load(flag, weights_only=False)
        if ref["layer"] != L or not torch.equal(ref["ids"], ids.cpu()):
            raise SystemExit(f"{flag} was made for a different layer or input")
        for k, v in ref.items():
            if torch.is_tensor(v) and k != "ids" and v.is_floating_point():
                T[prefix + k] = v.float()

    path = Path(args.out) if args.out else RESULTS / f"export_layer{L}.bin"
    path.parent.mkdir(parents=True, exist_ok=True)
    write_bin(path, T)
    print(f"[export] {len(T)} tensors, {path.stat().st_size / 1e6:.1f} MB -> {path}")
    print(f"         run: ./single_block/block_exact {path}"
          + ("" if args.no_polys else f"\n              ./single_block/block_poly {path}"))


if __name__ == "__main__":
    main()

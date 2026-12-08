"""Shared plumbing for the single-block scripts: loading, the block's input, the
scan, and the print helpers.

Nothing in this file is a non-polynomial operator of the block being studied, so
both block_exact.py and block_poly.py can share it without hiding a replacement.
The two exceptions are clearly marked: `block_input` runs the layers BEFORE the
studied block with exact operators (so both scripts feed the block the same
input), and `self_check` calls the repo's reference forward.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]          # mamba2-poly-exp/
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from baby_mamba.transition import ExactExp                       # noqa: E402
from real_mamba.patch import mamba2_reference_forward             # noqa: E402

RESULTS = ROOT / "single_block" / "results"


# ---------------------------------------------------------------------------
# CLI shared by both scripts
# ---------------------------------------------------------------------------
def base_parser(description: str) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--layer", type=int, default=0,
                    help="which of the 24 blocks to run (layers before it run exactly)")
    ap.add_argument("--seq-len", type=int, default=64, help="tokens in the input sequence")
    ap.add_argument("--block-index", type=int, default=0,
                    help="which seq-len block of wikitext-2 validation to use as input")
    ap.add_argument("--prompt", type=str, default=None,
                    help="use this text as input instead of wikitext-2 (tokenized, truncated to --seq-len)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--n-show", type=int, default=4, help="channels printed per sample token")
    return ap


# ---------------------------------------------------------------------------
# Model and input
# ---------------------------------------------------------------------------
def load(device: str):
    from real_mamba.model import load_model
    model, cfg, backend = load_model(backend="local", device=device, dtype=torch.float32)
    model.eval()
    return model, cfg


def get_ids(args) -> torch.Tensor:
    """(1, L) token ids: wikitext-2 validation block `--block-index`, or `--prompt`."""
    from real_mamba.data import get_blocks, get_tokenizer
    if args.prompt is not None:
        tok = get_tokenizer()
        ids = tok(args.prompt, return_tensors="pt")["input_ids"][:, : args.seq_len]
        print(f"[input] prompt, {ids.shape[1]} tokens")
        return ids
    blocks, _, info = get_blocks("wikitext2", "validation", args.seq_len, verbose=False)
    print(f"[input] wikitext-2 validation, block {args.block_index} of {info['n_blocks']}, "
          f"{args.seq_len} tokens (sha {info['text_sha256_12']})")
    return blocks[args.block_index: args.block_index + 1]


def check_mixer(mixer) -> None:
    """The block code below covers the mamba2-130m configuration only."""
    gs = getattr(mixer.norm, "group_size", None)
    d_ssm = getattr(mixer, "d_ssm", mixer.d_inner)
    if gs not in (None, d_ssm):
        raise NotImplementedError(f"gated norm with group_size={gs}")
    if getattr(mixer, "norm_before_gate", False):
        raise NotImplementedError("norm_before_gate=True")
    if tuple(getattr(mixer, "dt_limit", (0.0, float("inf")))) != (0.0, float("inf")):
        raise NotImplementedError("dt_limit clamp")


@torch.no_grad()
def block_input(model, ids: torch.Tensor, layer: int):
    """(hidden, residual) entering block `layer`, computed with EXACT operators.

    Mamba's block convention: block i receives (hidden_i, residual_i) and first
    forms residual = hidden + residual. For layer 0, hidden = embedding and
    residual = None. The layers before `layer` are deliberately exact in BOTH
    scripts, so the only difference between them is inside the studied block.
    """
    bb = model.backbone
    hidden = bb.embedding(ids).float()
    residual = None
    for i in range(layer):
        blk = bb.layers[i]
        residual = hidden if residual is None else residual + hidden
        x = residual.float()
        h = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + blk.norm.eps) * blk.norm.weight.float()
        hidden = mamba2_reference_forward(blk.mixer, h, ExactExp()).float()
    return hidden, residual


@torch.no_grad()
def self_check(mixer, h_normed: torch.Tensor, mixer_out: torch.Tensor) -> None:
    """Compare our explicit mixer against the repo's reference forward (exact ops)."""
    ref = mamba2_reference_forward(mixer, h_normed, ExactExp()).float()
    rel = (mixer_out - ref).norm() / ref.norm()
    print(f"[self-check] explicit mixer vs real_mamba.patch.mamba2_reference_forward: "
          f"relative L2 diff {rel:.3e}  ({'OK' if rel < 1e-4 else 'MISMATCH'})")


# ---------------------------------------------------------------------------
# The scan: h_t = a_t * h_{t-1} + Delta_t * x_t B_t^T ;  y_t = h_t C_t + D x_t
# ---------------------------------------------------------------------------
@torch.no_grad()
def sequential_scan(x, dt, a, Bm, Cm, D):
    """Literal per-timestep recurrence (no exp inside: `a` is passed in).

    x  (B, L, H, P)   dt, a (B, L, H)   Bm, Cm (B, L, G, N)   D (H,) or (H, P)
    Returns y (B, L, H, P) and the final state (B, H, P, N).
    """
    b, L, H, P = x.shape
    G, N = Bm.shape[2], Bm.shape[3]
    rep = H // G
    Bh = Bm.repeat_interleave(rep, dim=2)                  # (B, L, H, N)
    Ch = Cm.repeat_interleave(rep, dim=2)
    state = x.new_zeros(b, H, P, N)
    ys = []
    for t in range(L):
        dBx = (dt[:, t, :, None, None] * x[:, t, :, :, None]) * Bh[:, t, :, None, :]   # (B, H, P, N)
        state = a[:, t, :, None, None] * state + dBx
        ys.append(torch.einsum("bhpn,bhn->bhp", state, Ch[:, t]))
    y = torch.stack(ys, dim=1)                              # (B, L, H, P)
    Dx = (D[None, None, :, None] if D.dim() == 1 else D[None, None]) * x
    return y + Dx, state


def split_proj(mixer, zxbcdt):
    d_ssm = getattr(mixer, "d_ssm", mixer.d_inner)
    G, N, H = mixer.ngroups, mixer.d_state, mixer.nheads
    d_mlp = (zxbcdt.shape[-1] - 2 * d_ssm - 2 * G * N - H) // 2
    z0, x0, gate, xBC, dt_raw = torch.split(zxbcdt, [d_mlp, d_mlp, d_ssm, d_ssm + 2 * G * N, H], dim=-1)
    if d_mlp:
        raise NotImplementedError("d_mlp > 0 (the MLP branch inside the mixer); mamba2-130m has none")
    return gate, xBC, dt_raw.float()


def conv_preact(mixer, xBC):
    from real_mamba.nn_ref import causal_conv1d_preact_ref
    return causal_conv1d_preact_ref(xBC, mixer.conv1d, mixer.d_conv)


# ---------------------------------------------------------------------------
# Printing
# ---------------------------------------------------------------------------
def report(tag: str, t: torch.Tensor, n_show: int = 4) -> None:
    """Summary stats, plus the first `n_show` channels at tokens 0, L/2 and L-1."""
    t = t.detach().float()
    flat = t.reshape(-1, t.shape[-1]) if t.dim() > 1 else t.reshape(-1, 1)
    print(f"[{tag}] shape={tuple(t.shape)}  min={t.min():+.6e}  max={t.max():+.6e}  "
          f"mean={t.mean():+.6e}  std={t.std():.6e}")
    n = flat.shape[0]
    for r in sorted({0, n // 2, n - 1}):
        vals = " ".join(f"{v:+.6e}" for v in flat[r, :n_show].tolist())
        print(f"      tok {r:>5}  ch[0:{min(n_show, flat.shape[1])}]  {vals}")


def compare(tag: str, approx: torch.Tensor, ref: torch.Tensor) -> dict:
    """Error of `approx` against `ref`: max / mean absolute, and relative L2."""
    a, r = approx.detach().float(), ref.detach().float()
    if a.shape != r.shape:
        print(f"      {tag}: shape mismatch {tuple(a.shape)} vs {tuple(r.shape)} -- skipped")
        return {}
    d = (a - r).abs()
    rel = float((a - r).norm() / r.norm().clamp_min(1e-30))
    out = {"max_abs": float(d.max()), "mean_abs": float(d.mean()), "rel_l2": rel}
    print(f"      {tag}: max|err|={out['max_abs']:.3e}  mean|err|={out['mean_abs']:.3e}  "
          f"rel L2={rel:.3e}")
    return out


def banner(text: str) -> None:
    print()
    print("=" * 88)
    print(text)
    print("=" * 88)

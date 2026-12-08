# single_block — one Mamba-2 block, exact vs. all-polynomial (plaintext)

The first step toward a 1-block encrypted pass: one block of `mamba2-130m` written
out operator by operator, printing the result after every non-polynomial operator.

| script | what it does |
|---|---|
| `block_exact.py` | every operator exact; the benchmark. Saves all intermediates to `results/exact_layer<L>.pt` |
| `block_poly.py` | a copy with exp, softplus, both SiLUs and both 1/√v replaced by the repo's best polynomials (`allpoly/`). After each one it prints its own error (vs the exact operator on the **same** input) and, with `--exact-ref`, the error accumulated so far (vs `block_exact.py`) |
| `common.py` | loading, the block's input, the literal per-timestep scan, print helpers |

Run from `mamba2-poly-exp/` (needs Hugging Face access for the weights, tokenizer and wikitext-2):

```bash
python single_block/block_exact.py --layer 0 --seq-len 64
python single_block/block_poly.py --layer 0 --seq-len 64 --exact-ref single_block/results/exact_layer0.pt
```

`block_poly.py` fits each polynomial to measured input ranges. If Phase A's
`allpoly/results/calib.pt` is present it is used (it is not in git; it lives in the
checkout where Phase A was run). Otherwise the script measures only layers 0..`--layer`
on 64 × 2048 wikitext-2 train tokens, printing progress per block, and caches the result
in `results/calib_upto_layer<L>_64x2048.pt`, so it runs once per layer.
`--calib-blocks 16` is ~4× faster but gives narrower ranges (watch "outside the fitted interval").
Default degrees follow Phase A/B: exp 4, softplus Q 13, SiLU 7 (conv) and 13 (gated norm).
The 1/√ starting guess (degree 27 + Newton) is `allpoly`'s default: no RMSNorm degree has been
evaluated yet.

Not replaced, on purpose: `A = -exp(A_log)` (an exp of a weight, plaintext under FHE) and
the layers before `--layer` (exact in both scripts, so both feed the block the same input).

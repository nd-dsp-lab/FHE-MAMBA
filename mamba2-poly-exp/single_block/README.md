# single_block — one Mamba-2 block, exact vs. all-polynomial (plaintext)

The first step toward a 1-block encrypted pass: one block of `mamba2-130m` written
out operator by operator, printing the result after every non-polynomial operator.

| script | what it does |
|---|---|
| `block_exact.py` | every operator exact; the benchmark. Saves all intermediates to `results/exact_layer<L>.pt` |
| `block_poly.py` | a copy with exp, softplus, both SiLUs and both 1/√v replaced by the repo's best polynomials (`allpoly/`). After each one it prints its own error (vs the exact operator on the **same** input) and, with `--exact-ref`, the error accumulated so far (vs `block_exact.py`) |
| `norm_best.py` | the RMSNorm 1/√v replacement: a Chebyshev series chosen by the degree search from branch `mamba2-norm-best-degree` (`fhe/ckks_invsqrt/design.py`), inputs outside [a, b] clamped |
| `common.py` | loading, the block's input, the literal per-timestep scan, print helpers |
| `export_block.py` | writes one binary file with everything the C++ port needs: the layer's weights, the block's input, the fitted polynomials, and (optionally) both Python scripts' intermediates |
| `block_poly.cpp` | C++17 port of `block_poly.py`, no dependencies. Same steps, same printed lines, plus a "port check" against `block_poly.py` at every step |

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

RMSNorm's 1/√v follows `ckks_t12_m05_g` on branch `mamba2-norm-best-degree`, the one RMSNorm
result measured on the **original** weights: per norm, a Chebyshev series on
[min v, max v] widened 5% in log scale, the lowest-depth degree reaching 12-bit worst-case
relative error (no Newton step ever won), inputs outside clamped. All 49 norms replaced
this way cost +0.0001 to +0.0005 ppl. The degree is chosen per norm from the calibrated
range: layer 0 gives degree 27 for `norm_pre` and **2031** for `norm_gated`
(its v spans 1e5). The clamp needs comparisons and has no CKKS version yet; the script
counts how many inputs it catches. `--invsqrt newton` restores allpoly's untested
guess + Newton.

`norm_best/README.md`'s "hybrid" (constant pre-norms, b = 30 × max) is not used: it needs
that branch's fine-tuned weights, which are not in git.

Two depth tables disagree by one level per tier: `allpoly.ops.cheb_depth` (degree 13 → 5,
used for every number in Phase A) and `design.py`'s (13 → 4). The script prints both for
the norms.

Not replaced, on purpose: `A = -exp(A_log)` (an exp of a weight, plaintext under FHE) and
the layers before `--layer` (exact in both scripts, so both feed the block the same input).

## C++ port

The C++ program runs the polynomial block; Python does what C++ cannot here
(download the checkpoint, tokenize, calibrate, fit). Fitting is offline, as it is for
an FHE circuit, whose coefficients are plaintext constants chosen in advance.

```bash
python single_block/block_exact.py --layer 0
python single_block/block_poly.py  --layer 0 --exact-ref single_block/results/exact_layer0.pt
python single_block/export_block.py --layer 0 --exact-ref single_block/results/exact_layer0.pt \
    --poly-ref single_block/results/poly_layer0.pt
g++ -O2 -std=c++17 -ffp-contract=off -o single_block/block_poly single_block/block_poly.cpp
./single_block/block_poly single_block/results/export_layer0.bin
```

Give `export_block.py` the same polynomial flags as the `block_poly.py` run (`--degree-*`,
`--margin`, `--invsqrt`, ...), or the port check compares two different fits.

Every step prints `vs block_poly.py (port check)`; the last line gives the largest.
Expect ~1e-6 relative or below: the C++ sums in double where PyTorch's float32 BLAS
does not. Checked on a randomly initialised model with mamba2-130m's layer sizes, at
layer 0 and 1 and with `--invsqrt newton`: largest port-check difference 6.7e-7.
`-ffp-contract=off` matters: without it the compiler may fuse `a*b+c`, which PyTorch
does not. The C++ saves its intermediates to `results/cpp_poly_layer<L>.bin`
(`export_block.read_bin` reads them).

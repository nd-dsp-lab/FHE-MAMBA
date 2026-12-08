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
| `block_exact.cpp` | C++17 port of `block_exact.py`. Same steps and printed lines, plus a "port check" against `block_exact.py` at every step |
| `block_poly.cpp` | C++17 port of `block_poly.py`, no dependencies. Same steps, same printed lines, plus a "port check" against `block_poly.py` at every step |
| `block_common.h` | what the C++ programs share: the export file format, the print helpers, linear layers, the conv1d and the scan |
| `block_ckks.cpp` | `block_poly.cpp` **encrypted** with OpenFHE CKKS: the same polynomials, every operation on ciphertexts; it decrypts each intermediate only to print the same lines. Built with `CMakeLists.txt` |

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

## C++ ports

The C++ programs run the block; Python does what C++ cannot here (download the
checkpoint, tokenize, calibrate, fit). Fitting is offline, as it is for an FHE circuit,
whose coefficients are plaintext constants chosen in advance.

```bash
python single_block/block_exact.py --layer 0
python single_block/block_poly.py  --layer 0 --exact-ref single_block/results/exact_layer0.pt
python single_block/export_block.py --layer 0 --exact-ref single_block/results/exact_layer0.pt \
    --poly-ref single_block/results/poly_layer0.pt
g++ -O2 -std=c++17 -ffp-contract=off -o single_block/block_exact single_block/block_exact.cpp
g++ -O2 -std=c++17 -ffp-contract=off -o single_block/block_poly  single_block/block_poly.cpp
./single_block/block_exact single_block/results/export_layer0.bin
./single_block/block_poly  single_block/results/export_layer0.bin
```

For `block_exact.cpp` alone, `export_block.py --no-polys` skips calibration and fitting
(`--poly-ref` is then not needed either).

Give `export_block.py` the same polynomial flags as the `block_poly.py` run (`--degree-*`,
`--margin`, `--invsqrt`, ...), or the port check compares two different fits.

Every step prints a `(port check)` line against the Python script's own saved value;
the last line gives the largest. Expect ~1e-6 relative or below: the C++ sums in double
where PyTorch's float32 BLAS does not. Checked on a randomly initialised model with
mamba2-130m's layer sizes, at layers 0 and 1 (and `--invsqrt newton` for the poly
block): largest port-check difference 6.6e-7 (exact) and 6.7e-7 (poly).
`-ffp-contract=off` matters: without it the compiler may fuse `a*b+c`, which PyTorch
does not. The programs save their intermediates to `results/cpp_{exact,poly}_layer<L>.bin`
(`export_block.read_bin` reads them).

## Encrypted block (OpenFHE CKKS): `block_ckks.cpp`

Reads the same export file as `block_poly.cpp`, encrypts the block's input, and runs the
block on ciphertexts with the export's polynomials. Weights and coefficients are
plaintext constants. The program holds the secret key and decrypts every intermediate,
for the report only, so it prints `block_poly.cpp`'s lines plus
`vs block_poly.py (CKKS error + no clamp)`, the error the encryption adds, and
`[ckks]` lines (level used, time).

```bash
cmake -S single_block -B single_block/build -DCMAKE_BUILD_TYPE=Release   # -DOpenFHE_DIR=<prefix>/lib/OpenFHE if not system-wide
cmake --build single_block/build -j
# check the parameters first (fast, no keys): depth, log2 Q, 128-bit check
./single_block/build/block_ckks single_block/results/export_layer0.bin --params-only
# encrypted block, 128-bit, CKKS bootstrapping (ring 2^17: needs a large-memory node)
./single_block/build/block_ckks single_block/results/export_layer0.bin
# encrypted block, 128-bit, client-aided refresh (ring 2^16)
./single_block/build/block_ckks single_block/results/export_layer0.bin --refresh reencrypt
# quick functional test: INSECURE small ring, 8 tokens (about a minute)
./single_block/build/block_ckks single_block/results/export_layer0.bin --tokens 8 --ring 8192 --security none --refresh reencrypt
```

| flag | default |
|---|---|
| `--tokens L` | 64 (a power of two ≤ the export's `--seq-len`) |
| `--refresh bootstrap\|reencrypt` | bootstrap |
| `--ring` | 2^17 with bootstrap, 2^16 with reencrypt |
| `--scale-bits` | 59 with bootstrap, 50 with reencrypt |
| `--first-mod` | 60 (bootstrapping needs ≤ scale + 9) |
| `--security 128\|192\|256\|none` | 128 (`none` = insecure, small rings, testing only) |
| `--level-budget a,b` | 3,3 (bootstrapping) |
| `--dnum`, `--extra-levels` | OpenFHE's choice, 1 spare level |
| `--params-only` | print the parameters and stop, before the slow key generation |
| `--n-show`, `--save` | as `block_poly` (decrypted intermediates go to `results/ckks_layer<L>.bin`) |

Written against OpenFHE 1.2.4 (built and tested here). Threads: `OMP_NUM_THREADS`.

How each operator is computed:

| operator | under CKKS | levels |
|---|---|---|
| RMSNorm mean of x² | square, add the ciphertexts, rotate-and-add over channel blocks (every block gets the per-token sum) | 1 |
| 1/√v | `EvalChebyshevSeries` on the sum of squares (the interval [a, b] mapped from v = s/C + eps, so no extra multiply). **No clamp**: inputs outside [a, b] are extrapolated, and their fraction is printed | measured at start-up |
| RMSNorm weight, the polynomials' affine maps `(x - mid) * inv_half`, softplus's `+ dt_bias` | folded into in_proj / conv / out_proj weights and biases | 0 |
| in_proj, out_proj | plaintext matrix × ciphertexts, diagonal method over channel blocks, baby-step giant-step rotations (hoisted), zero diagonals skipped | 1 |
| conv1d | rotations by 1..3 slots, plaintext weights per channel | 1 |
| SiLU, √softplus | per-channel Chebyshev series: T_k basis on the ciphertext (T_2k = 2T_k² − 1, ...), then one plaintext coefficient vector per k | ⌈log₂ d⌉ + 1 |
| softplus = Q², exp argument | Δ = Q², and t = A·inv_scale·Δ = −(√\|A·inv_scale\| Q)² from the same T_k basis | 1 |
| exp | per-head power series, binary power schedule (as `block_poly`) | ⌈log₂ d⌉ + 1 |
| scan | quadratic (SSD) form over the L tokens, below | log₂ L + 4 |

Scan: y_t = Σ_{s≤t} (C_t·B_s) · Π_{r=s+1..t} a_r · Δ_s x_s + D x_t, per head.
- The decay products come from a log-depth prefix product along the tokens.
- C_t·B_s uses B_s copied along the slots: mask slot s, then rotate-and-add.
- The sum over s is a sum of ciphertext products, with no rotations, because y keeps the
  channel-major layout.

It is causal by construction: the copies of B_s and Δ_s x_s only reach slots t ≥ s.

Layout: a ciphertext holds `ring/2` slots in blocks of 2L, with one channel per block,
tokens in the first L slots, and zeros in the padding. Inside d_ssm the channels are
reordered as p·Hp + h, with heads padded 24 → 32, so one group of heads repeats across a
ciphertext; in_proj and out_proj are permuted to match.

Refresh: the block needs more levels than one modulus chain gives at 128-bit security,
so it is cut into three segments:
1. Fresh input → the SiLU, softplus and exp outputs.
2. The scan → the gated norm's sum of squares.
3. The gated norm's 1/√v → out_proj.

`--params-only` prints each segment's depth. Between segments the ciphertexts are
refreshed in one of two ways:
- `bootstrap`: CKKS bootstrapping. Its inputs must lie in [-1, 1], so each tensor is
  scaled by a fixed bound taken from its polynomial's fitted range. The scales are folded
  into later plaintext constants, and `[refresh] max|value| / bound` checks them.
  - OpenFHE skips the bootstrap, returning the input unchanged, when the ciphertext still
    has more levels than a bootstrap would give.
  - Precision follows the scaling modulus. Measured max abs error for values in
    [0.03, 0.2] (ring 2^13, level budget 2,2):

    | scale | max abs error |
    |---|---|
    | 2^59 | 4e-5 |
    | 2^55 | 8e-4 |
    | 2^52 | 5e-3 |
    | 2^50 | 2e-2 |
    | 2^45 | 0.6 |

  - So the default is 2^59. With ~34 levels that is log₂ Q ≈ 2070, and 128-bit security
    then needs ring 2^17, as the `he-native-block` probe found.
- `reencrypt`: the key holder decrypts and re-encrypts. This is the client-aided
  protocol, not FHE bootstrapping. It needs only depth ~17, so ring 2^16 at 128-bit.

`[refresh] max |error| added` is measured by decrypting before and after each refresh.

Differences from `block_poly`:
- No clamp in the norms.
- Only the first L tokens are run. Every reference is compared on its first L rows,
  which is exact because the block is causal.
- CKKS noise.

Tested here with OpenFHE 1.2.4 built from source. The inputs were the random-weight
exports at mamba2-130m's layer sizes, used for the port checks above, on an insecure
ring 2^13 (the 2^16/2^17 runs need the cluster). Error is the largest relative L2
difference from `block_poly.py`'s intermediates:

| run | largest error |
|---|---|
| `reencrypt`, 8 tokens, layer 0 | 6.1e-7 |
| `reencrypt`, 16 tokens, layer 0 | 6.0e-7 |
| `reencrypt` with an `--invsqrt newton` export | 6.1e-7 |
| `bootstrap` (scale 2^59, level budget 2,2), 8 tokens, layer 1 | 1.3e-4 |

In the bootstrap run the first refresh was skipped because there were enough levels.
The second refresh bootstrapped the gated norm's sum of squares, adding 4e-5 (in
[-1, 1] units), and that sets the 1.3e-4.

Not yet measured: time and memory at ring 2^16/2^17 with 64 tokens.
- The program prints the key count and estimated size after key generation.
- The largest costs are in_proj (about 11k plaintext-ciphertext products at ring 2^17)
  and the scan's ~2.5k rotations.

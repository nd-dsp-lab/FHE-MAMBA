// block_exact.cpp -- C++ port of single_block/block_exact.py.
//
// ONE Mamba-2 block of mamba2-130m, plaintext, every operator EXACT: the benchmark
// block_poly.cpp is compared against. It prints the same lines as block_exact.py,
// the result after every non-polynomial operator:
//
//   RMSNorm (norm_pre) 1/sqrt  ->  SiLU after conv1d  ->  softplus  ->  exp(A*Delta)
//   ->  scan  ->  SiLU in the gated norm  ->  RMSNorm (norm_gated) 1/sqrt  ->  out_proj
//
// With block_exact.py's intermediates in the file (export_block.py --exact-ref), every
// step also prints "vs block_exact.py (port check)", which should sit at float
// rounding level (~1e-6 relative or below). That replaces block_exact.py's
// self-check against the repo's reference forward.
//
// Input: export_block.py's file (weights + the block's input; --no-polys is enough).
// Build (no dependencies):
//   g++ -O2 -std=c++17 -ffp-contract=off -o single_block/block_exact single_block/block_exact.cpp
// Run:
//   ./single_block/block_exact single_block/results/export_layer0.bin [--n-show 4] [--save out.bin]
//
// The exact operators are the C++ standard library's, in float32 like PyTorch's:
// 1/sqrt(v), x / (1 + exp(-x)) for SiLU, softplus with PyTorch's threshold of 20,
// exp. They may differ from PyTorch's in the last bit.

#include "block_common.h"

static float silu(float x) { return x / (1.0f + std::exp(-x)); }
static float softplus(float x) { return x > 20.0f ? x : std::log1p(std::exp(x)); }   // F.softplus

template <typename F>
static Act map(const Act& x, F f) {
    Act y{x.shape, vector<float>(x.numel())};
    for (size_t i = 0; i < x.numel(); ++i) y.v[i] = f(x.v[i]);
    return y;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s export_layer<L>.bin [--n-show N] [--save out.bin]\n", argv[0]);
        return 2;
    }
    string path = argv[1], save_path;
    int n = 4;
    for (int i = 2; i < argc; ++i) {
        const string a = argv[i];
        if (a == "--n-show" && i + 1 < argc) n = std::atoi(argv[++i]);
        else if (a == "--save" && i + 1 < argc) save_path = argv[++i];
        else { std::fprintf(stderr, "unknown argument %s\n", a.c_str()); return 2; }
    }

    Store S;
    S.t = load(path);
    const int64_t Lyr = S.integer("meta.layer"), L = S.integer("meta.seq_len");
    const int64_t d_model = S.integer("meta.d_model"), d_ssm = S.integer("meta.d_ssm");
    const int64_t H = S.integer("meta.nheads"), P = S.integer("meta.headdim");
    const int64_t N = S.integer("meta.d_state"), G = S.integer("meta.ngroups");
    const int64_t d_conv = S.integer("meta.d_conv");
    const float eps_pre = static_cast<float>(S.scalar("meta.eps_pre"));
    const float eps_gated = static_cast<float>(S.scalar("meta.eps_gated"));
    const int64_t conv_dim = d_ssm + 2 * G * N, d_in_proj = 2 * d_ssm + 2 * G * N + H;
    if (S.at("w.in_proj").shape[0] != d_in_proj)
        throw std::runtime_error("in_proj has an MLP branch (d_mlp > 0): not in mamba2-130m, not ported");
    std::printf("[input] %s: block %lld, %lld tokens\n", path.c_str(), (long long)Lyr, (long long)L);
    const bool have_exact = S.has("exact.block_in");
    if (have_exact) std::printf("[ref] exact.* = block_exact.py's intermediates (port check)\n");

    std::map<string, Act> keep;                        // what --save writes
    double worst = 0.0;
    string worst_key;
    auto check = [&](const string& key, const Act& a) {
        keep[key] = a;
        if (have_exact && S.has("exact." + key)) {
            Err e = compare("vs block_exact.py (port check)", a, S.at("exact." + key));
            if (e.ok && e.rel_l2 > worst) { worst = e.rel_l2; worst_key = key; }
        }
    };

    banner("BLOCK " + std::to_string(Lyr) + " -- EXACT (C++)");
    // -- residual add (done by export_block.py: block_in = hidden + residual) ----
    Act x{S.at("block_in").shape, S.f32("block_in")};
    report("block input (residual stream)", x, n);
    check("block_in", x);

    // -- RMSNorm (norm_pre) -------------------------------------------------------
    Act v = mean_sq(x, eps_pre);
    report("RMSNorm norm_pre | v = mean(x^2)+eps (input to 1/sqrt)", v, n);
    check("norm_pre.v", v);
    Act inv = map(v, [](float q) { return 1.0f / std::sqrt(q); });
    report("RMSNorm norm_pre | EXACT 1/sqrt(v)", inv, n);
    check("norm_pre.inv_rms", inv);
    Act h = scale_rows(x, inv, S.f32("w.norm_pre"));
    report("RMSNorm norm_pre | EXACT output x*1/sqrt(v)*w", h, n);
    check("norm_pre.out", h);

    // -- in_proj, split [gate z | xBC | dt] ----------------------------------------
    Act zxbcdt = linear(h, S.f32("w.in_proj"), d_in_proj);
    Act gate = cols(zxbcdt, 0, d_ssm);
    Act xBC = cols(zxbcdt, d_ssm, conv_dim);
    Act dt_raw = cols(zxbcdt, d_ssm + conv_dim, H);

    // -- conv1d + SiLU --------------------------------------------------------------
    Act xBC_pre = causal_conv(xBC, S.f32("w.conv"), S.f32("w.conv_bias"), d_conv);
    report("SiLU silu_conv | input (conv1d output)", xBC_pre, n);
    check("silu_conv.in", xBC_pre);
    Act xBC_act = map(xBC_pre, silu);
    report("SiLU silu_conv | EXACT SiLU output", xBC_act, n);
    check("silu_conv.out", xBC_act);
    Act xs = cols(xBC_act, 0, d_ssm), Bm = cols(xBC_act, d_ssm, G * N), Cm = cols(xBC_act, d_ssm + G * N, G * N);

    // -- softplus -------------------------------------------------------------------
    const vector<float> dt_bias = S.f32("w.dt_bias");
    Act sp_in{dt_raw.shape, vector<float>(dt_raw.numel())};
    for (size_t i = 0; i < sp_in.numel(); ++i) sp_in.v[i] = dt_raw.v[i] + dt_bias[i % H];
    report("softplus | input dt_raw + dt_bias", sp_in, n);
    check("softplus.in", sp_in);
    Act dt = map(sp_in, softplus);
    report("softplus | EXACT Delta = softplus(.)", dt, n);
    check("softplus.out", dt);

    // -- exponentials ---------------------------------------------------------------
    const vector<float> A_log = S.f32("w.A_log");
    Act A{{1, H}, vector<float>(H)};
    for (int64_t k = 0; k < H; ++k) A.v[k] = -std::exp(A_log[k]);
    report("exp of weight | A = -exp(A_log)  (plaintext under FHE: not replaced)", A, n);
    check("A", A);
    Act z{dt.shape, vector<float>(dt.numel())};
    for (size_t i = 0; i < z.numel(); ++i) z.v[i] = A.v[i % H] * dt.v[i];
    report("exp gate | input z = A*Delta", z, n);
    check("exp.in", z);
    Act a = map(z, [](float q) { return std::exp(q); });
    report("exp gate | EXACT a = exp(z)", a, n);
    {
        size_t gt1 = 0, lt0 = 0;
        for (float q : a.v) { gt1 += q > 1.0f; lt0 += q < 0.0f; }
        std::printf("      decay safety: frac(a>1)=%.3e  frac(a<0)=%.3e\n", (double)gt1 / a.numel(),
                    (double)lt0 / a.numel());
    }
    check("exp.out", a);

    // -- scan -------------------------------------------------------------------------
    Act state;
    Act y = sequential_scan(xs, dt, a, Bm, Cm, S.f32("w.D"), H, P, N, G, &state);
    report("scan | y (output of the recurrence)", y, n);
    check("scan.y", y);
    check("scan.final_state", state);

    // -- gated RMSNorm: SiLU then 1/sqrt -------------------------------------------------
    report("SiLU silu_norm | input (gate z)", gate, n);
    check("silu_norm.in", gate);
    Act g = map(gate, silu);
    report("SiLU silu_norm | EXACT SiLU output", g, n);
    check("silu_norm.out", g);
    Act u{y.shape, vector<float>(y.numel())};
    for (size_t i = 0; i < u.numel(); ++i) u.v[i] = y.v[i] * g.v[i];
    Act v2 = mean_sq(u, eps_gated);
    report("RMSNorm norm_gated | v = mean((y*silu(z))^2)+eps (input to 1/sqrt)", v2, n);
    check("norm_gated.v", v2);
    Act inv2 = map(v2, [](float q) { return 1.0f / std::sqrt(q); });
    report("RMSNorm norm_gated | EXACT 1/sqrt(v)", inv2, n);
    check("norm_gated.inv_rms", inv2);
    Act o = scale_rows(u, inv2, S.f32("w.norm_gated"));
    report("RMSNorm norm_gated | EXACT output", o, n);
    check("norm_gated.out", o);

    // -- out_proj -------------------------------------------------------------------------
    Act out = linear(o, S.f32("w.out_proj"), d_model);
    report("BLOCK OUTPUT | mixer output (hidden passed to the next block)", out, n);
    check("block_out", out);
    Act res_out{out.shape, vector<float>(out.numel())};
    for (size_t i = 0; i < out.numel(); ++i) res_out.v[i] = x.v[i] + out.v[i];
    report("BLOCK OUTPUT | residual + hidden (next block's residual stream)", res_out, n);
    check("residual_out", x);

    if (have_exact)
        std::printf("\n[port check] largest rel L2 vs block_exact.py: %.3e (at %s)\n", worst, worst_key.c_str());
    if (save_path.empty()) {
        const string dir = path.substr(0, path.find_last_of('/') + 1);
        save_path = dir + "cpp_exact_layer" + std::to_string(Lyr) + ".bin";
    }
    save(save_path, keep);
    std::printf("[saved] every intermediate -> %s  (read with export_block.read_bin)\n", save_path.c_str());
    return 0;
}

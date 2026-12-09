// block_ckks.cpp -- block_poly.cpp under OpenFHE CKKS: ONE Mamba-2 block of mamba2-130m,
// ENCRYPTED, with the same polynomials as block_poly.py / block_poly.cpp.
//
// The block's input is encrypted; weights and polynomial coefficients are plaintext
// constants (the server's). Every operation of the block runs on ciphertexts:
//
//   RMSNorm 1/sqrt     EvalChebyshevSeries on the per-token sum of squares
//   in_proj, out_proj  plaintext-matrix x ciphertext, diagonal method with baby-step
//                      giant-step rotations
//   conv1d             rotations by 1..d_conv-1 slots
//   SiLU, softplus     per-channel Chebyshev series: T_k basis on the ciphertext, then a
//                      plaintext coefficient vector per k (one channel per slot block)
//   exp                per-head power series (binary power schedule, as block_poly)
//   scan               quadratic (SSD) form, causal, one chunk of L tokens:
//                      y_t = sum_{s<=t} (C_t.B_s) prod_{r=s+1..t} a_r  Delta_s x_s + D x_t
//                      with the decay products by a log-depth prefix product
//
// To print the same lines as block_poly.cpp, the program (which holds the secret key:
// it is the client and the server in one process) DECRYPTS each intermediate. Those
// decryptions are for the report only; nothing the circuit computes depends on them.
//
// Refresh. The block needs ~44 levels with the real layer-0 polynomials. Modes:
//   --refresh none        (default) leveled: one modulus chain for the whole block
//                         (depth ~45, ring 2^17 at 128-bit). No refresh, no bootstrapping error.
//   --refresh bootstrap   OpenFHE CKKS bootstrapping between three segments. Bootstrapping
//                         needs |values| <= 1, so tensors are scaled by fixed bounds from the
//                         polynomials' fitted intervals (folded into later constants). Its
//                         absolute error (3.4e-3 measured at ring 2^17) exceeds the gated
//                         norm's smallest sums of squares on the real weights (interval ratio
//                         1.5e5), which then breaks the degree-2031 series: see the README.
//   --refresh reencrypt   decrypt + encrypt by the key holder (client-aided; a testing aid
//                         and the standard interactive alternative, NOT bootstrapping).
//
// What is NOT the same as block_poly:
//  * The RMSNorm clamp (inputs clamped to [a, b]) needs comparisons; there is none here.
//    Inputs outside [a, b] are extrapolated; their fraction is printed, as before.
//  * The sequence is the first --tokens L tokens (a power of two, default 64 = the export's
//    default length). The block is causal, so these outputs equal the first L rows of
//    the reference: all comparisons use those rows.
//  * Numerics: CKKS approximate arithmetic (~2^-20 to 2^-30 relative, more after
//    bootstrapping) on top of the polynomial error. "vs block_poly.py" isolates it.
//
// Layout (all tensors): channel-major. A ciphertext has S = ring/2 slots, cut in blocks
// of T = 2L slots; block b of ciphertext j holds channel j*cpc + b (cpc = S/T), token t
// at slot t < L; slots L..2L-1 are padding, kept at 0 (the conv, prefix product and
// spreading rely on it). Inside d_ssm, channels are reordered p*Hp + h (Hp = heads padded
// to a power of two, zero channels for h >= H) so one head-group of Hp blocks repeats
// across a ciphertext; in_proj/out_proj rows/columns are permuted to match (free).
//
// Build (OpenFHE >= 1.2 installed; CMake finds it):
//   cmake -S single_block -B single_block/build -DCMAKE_BUILD_TYPE=Release && cmake --build single_block/build -j
// Run (on the cluster; 128-bit, leveled, ring 2^17 -- large memory):
//   ./single_block/build/block_ckks single_block/results/export_layer0.bin
// Quick functional test (INSECURE small ring, client-aided refresh, 8 tokens):
//   ./single_block/build/block_ckks single_block/results/export_layer0.bin --tokens 8
//       --ring 8192 --security none --refresh reencrypt          (one command line)

#include "openfhe.h"

#include <chrono>
#include <numeric>

#include "block_common.h"

using namespace lbcrypto;
using Ct = Ciphertext<DCRTPoly>;

// ---------------------------------------------------------------------------
// Plaintext helpers shared with block_poly.cpp
// ---------------------------------------------------------------------------
template <typename T>
static T clenshaw(const T* c, int n, T t) {
    T b1 = 0, b2 = 0;
    const T t2 = T(2) * t;
    for (int k = n - 1; k >= 1; --k) {
        const T b0 = t2 * b1 - b2 + c[k];
        b2 = b1;
        b1 = b0;
    }
    return t * b1 - b2 + c[0];
}

// Levels EvalChebyshevSeries consumes, MEASURED (the documented table, norm_best.PS_DEPTH,
// is one short at degree 5): the series is run on x^2 (as in the block: its input is a
// sum of squares) in a tiny insecure context, and the levels counted.
static int ps_depth(const vector<double>& coeffs) {
    static std::map<vector<double>, int> memo;
    auto it = memo.find(coeffs);
    if (it != memo.end()) return it->second;
    CCParams<CryptoContextCKKSRNS> p;
    p.SetRingDim(1 << 10);
    p.SetSecurityLevel(HEStd_NotSet);
    p.SetMultiplicativeDepth(16);
    p.SetScalingModSize(50);
    p.SetFirstModSize(60);
    p.SetScalingTechnique(FLEXIBLEAUTO);
    auto cc = GenCryptoContext(p);
    cc->Enable(PKE);
    cc->Enable(KEYSWITCH);
    cc->Enable(LEVELEDSHE);
    cc->Enable(ADVANCEDSHE);
    auto kp = cc->KeyGen();
    cc->EvalMultKeyGen(kp.secretKey);
    auto x = cc->Encrypt(kp.publicKey, cc->MakeCKKSPackedPlaintext(vector<double>{0.5}));
    auto x2 = cc->EvalSquare(x);
    auto r = cc->EvalChebyshevSeries(x2, coeffs, 0.0, 1.0);
    const int d = (int)r->GetLevel() + (r->GetNoiseScaleDeg() > 1 ? 1 : 0) - 1;
    memo[coeffs] = d;
    return d;
}
static int ceil_log2(int64_t x) {
    int k = 0;
    while ((int64_t(1) << k) < x) ++k;
    return k;
}
static double secs(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

// Chebyshev-per-channel polynomial as exported (p.softplus / p.silu_conv / p.silu_norm)
struct ChebP {
    int C = 0, n = 0, degree = 0;
    vector<float> coeffs, mid, inv_half;
    bool square = false;
    ChebP(const Store& s, const string& p) {
        const Tensor& c = s.at(p + ".coeffs");
        C = (int)c.shape[0];
        n = (int)c.shape[1];
        coeffs = s.f32(p + ".coeffs");
        mid = s.f32(p + ".mid");
        inv_half = s.f32(p + ".inv_half");
        square = s.scalar(p + ".square") != 0.0;
        degree = (int)s.integer(p + ".degree");
    }
    float coef(int c, int k) const { return coeffs[(size_t)c * n + k]; }
    // max |series| over t in [-1-m, 1+m], all channels (the bootstrapping bound)
    double max_abs(double m = 0.1) const {
        double mx = 0;
        for (int c = 0; c < C; ++c)
            for (int i = 0; i <= 400; ++i) {
                const double t = -1 - m + (2 + 2 * m) * i / 400.0;
                vector<double> cd(coeffs.begin() + (size_t)c * n, coeffs.begin() + (size_t)(c + 1) * n);
                mx = std::max(mx, std::fabs(clenshaw<double>(cd.data(), n, t)));
            }
        return mx;
    }
};

// ---------------------------------------------------------------------------
// Encrypted tensors: channel-major slot blocks
// ---------------------------------------------------------------------------
struct Geo {
    int64_t S, L, T, cpc;            // slots, tokens, block size (2L), channels per ciphertext
    int64_t n_ct(int64_t C) const { return (C + cpc - 1) / cpc; }
};

struct ETensor {
    vector<Ct> c;
    int64_t C = 0;                   // internal channels
};

struct Ctx {
    CryptoContext<DCRTPoly> cc;
    KeyPair<DCRTPoly> kp;
    Geo g;
    bool bootstrap = true;
    bool leveled = false;            // --refresh none: one chain, no refresh at all
    int depth = 0, after = 0;        // chain depth; levels a refreshed ciphertext must have left
    int n_refresh = 0, n_skipped = 0;
    double t_refresh = 0;

    // plaintext of slot vector v, at the level/scale `like` needs for EvalMult
    Plaintext pt_mul(const vector<double>& v, const Ct& like) const {
        const uint32_t lvl = like->GetLevel() + (like->GetNoiseScaleDeg() > 1 ? 1 : 0);
        return cc->MakeCKKSPackedPlaintext(v, 1, lvl, nullptr, g.S);
    }
    // ... for EvalAdd
    Plaintext pt_add(const vector<double>& v, const Ct& like) const {
        return cc->MakeCKKSPackedPlaintext(v, like->GetNoiseScaleDeg(), like->GetLevel(), nullptr, g.S);
    }
    Ct mul(const Ct& a, const vector<double>& v) const { return cc->EvalMult(a, pt_mul(v, a)); }
    Ct add(const Ct& a, const vector<double>& v) const { return cc->EvalAdd(a, pt_add(v, a)); }
    Ct rot(const Ct& a, int64_t k) const {
        k %= g.S;
        if (k == 0) return a;
        return cc->EvalRotate(a, (int32_t)k);
    }
    Ct enc(const vector<double>& v) const {
        return cc->Encrypt(kp.publicKey, cc->MakeCKKSPackedPlaintext(v, 1, 0, nullptr, g.S));
    }
    vector<double> dec(const Ct& a) const {
        Plaintext p;
        cc->Decrypt(kp.secretKey, a, &p);
        p->SetLength(g.S);
        return p->GetRealPackedValue();
    }
    // per-channel slot vector for ciphertext j of a C-channel tensor: f(channel) on the
    // L real slots of each block, 0 on padding
    template <typename F>
    vector<double> chan_vec(int64_t j, int64_t C, F f) const {
        vector<double> v(g.S, 0.0);
        for (int64_t b = 0; b < g.cpc; ++b) {
            const int64_t ch = j * g.cpc + b;
            if (ch >= C) break;
            const double x = f(ch);
            if (x != 0.0) std::fill_n(&v[b * g.T], g.L, x);
        }
        return v;
    }
    // refresh (bootstrapping or decrypt/re-encrypt); values must already be in [-1, 1]
    // (OpenFHE returns the input unchanged if it has more levels left than bootstrapping gives.)
    // The error it adds is measured by decrypting before and after (report only).
    double refresh_err = 0;
    Ct refresh(const Ct& a) {
        if (leveled || (bootstrap && depth - level(a) >= after)) {   // nothing to do
            ++n_skipped;
            return a;
        }
        auto t0 = std::chrono::steady_clock::now();
        Ct r = bootstrap ? cc->EvalBootstrap(a) : enc(dec(a));
        ++n_refresh;
        t_refresh += secs(t0);
        const vector<double> x = dec(a), y = dec(r);
        for (int64_t i = 0; i < g.S; ++i) refresh_err = std::max(refresh_err, std::fabs(x[i] - y[i]));
        return r;
    }
    int level(const Ct& a) const { return (int)a->GetLevel() + (a->GetNoiseScaleDeg() > 1 ? 1 : 0); }
};

// sum over all blocks of a ciphertext, cyclically: every block ends up holding the total
static Ct block_sum(const Ctx& X, Ct a) {
    for (int64_t s = 1; s < X.g.cpc; s *= 2) a = X.cc->EvalAdd(a, X.rot(a, s * X.g.T));
    return a;
}
// copy a group of `group` blocks (the rest zero) to every group-position of the ciphertext
static Ct group_repeat(const Ctx& X, Ct a, int64_t group) {
    for (int64_t s = 1; s < X.g.cpc / group; s *= 2) a = X.cc->EvalAdd(a, X.rot(a, -s * group * X.g.T));
    return a;
}
// slot s (alone non-zero in each block) copied to slots s..s+L-1 of the block
static Ct spread_right(const Ctx& X, Ct a) {
    for (int64_t s = 1; s < X.g.L; s *= 2) a = X.cc->EvalAdd(a, X.rot(a, -s));
    return a;
}

// ---------------------------------------------------------------------------
// y = W x + bias: plaintext matrix (internal orders, Cout x Cin, row-major) times an
// encrypted tensor, block-diagonal method with baby-step/giant-step rotations by
// multiples of T. Zero diagonals are skipped. Padding slots of the output are 0.
// ---------------------------------------------------------------------------
static ETensor linear(const Ctx& X, const ETensor& x, const vector<float>& W, int64_t Cout,
                      const vector<double>& bias) {
    const Geo& g = X.g;
    const int64_t Cin = x.C, nin = g.n_ct(Cin), nout = g.n_ct(Cout), cpc = g.cpc;
    int64_t B = 1;
    while (B * B < cpc) B *= 2;
    const int64_t G = (cpc + B - 1) / B;
    // baby steps (hoisted): R[i][b] = rot(x_i, b*T)
    vector<vector<Ct>> R(nin, vector<Ct>(B));
    for (int64_t i = 0; i < nin; ++i) {
        auto pre = X.cc->EvalFastRotationPrecompute(x.c[i]);
        R[i][0] = x.c[i];
        for (int64_t b = 1; b < B; ++b)
            R[i][b] = X.cc->EvalFastRotation(x.c[i], (uint32_t)(b * g.T), X.cc->GetCyclotomicOrder(), pre);
    }
    ETensor y;
    y.C = Cout;
    y.c.resize(nout);
#pragma omp parallel for schedule(dynamic)
    for (int64_t j = 0; j < nout; ++j) {
        Ct acc;
        vector<double> diag(cpc), v(g.S);
        for (int64_t gg = 0; gg < G; ++gg) {
            Ct inner;
            for (int64_t i = 0; i < nin; ++i)
                for (int64_t b = 0; b < B; ++b) {
                    const int64_t d = gg * B + b;
                    if (d >= cpc) break;
                    bool any = false;
                    for (int64_t c = 0; c < cpc; ++c) {
                        const int64_t o = j * cpc + c, in = i * cpc + (c + d) % cpc;
                        diag[c] = (o < Cout && in < Cin) ? W[o * Cin + in] : 0.0;
                        any |= diag[c] != 0.0;
                    }
                    if (!any) continue;
                    // pre-rotated by -gg*B*T so the giant-step rotation lines it up
                    std::fill(v.begin(), v.end(), 0.0);
                    for (int64_t c = 0; c < cpc; ++c)
                        if (diag[c] != 0.0) std::fill_n(&v[((c + gg * B) % cpc) * g.T], g.L, diag[c]);
                    Ct term = X.mul(R[i][b], v);
                    inner = inner ? X.cc->EvalAdd(inner, term) : term;
                }
            if (!inner) continue;
            if (gg) inner = X.rot(inner, gg * B * g.T);
            acc = acc ? X.cc->EvalAdd(acc, inner) : inner;
        }
        if (!acc) acc = X.cc->EvalMult(x.c[0], 0.0);
        if (!bias.empty()) acc = X.add(acc, X.chan_vec(j, Cout, [&](int64_t o) { return bias[o]; }));
        y.c[j] = acc;
    }
    return y;
}

// T_1..T_d of each ciphertext (T_{2k} = 2T_k^2 - 1, T_{2k+1} = 2T_kT_{k+1} - T_1)
static vector<Ct> cheb_basis(const Ctx& X, const Ct& t, int d) {
    vector<Ct> T(d + 1);
    T[1] = t;
    for (int k = 2; k <= d; ++k) {
        const int h = k / 2;
        Ct p = X.cc->EvalMult(T[h], T[k - h]);
        p = X.cc->EvalAdd(p, p);
        T[k] = (k % 2 == 0) ? X.cc->EvalSub(p, 1.0) : X.cc->EvalSub(p, T[1]);
    }
    return T;
}
// sum_k coef(ch, k) T_k for one ciphertext j of a tensor of C channels; coef 0 on padding
template <typename F>
static Ct cheb_combine(const Ctx& X, const vector<Ct>& T, int d, int64_t j, int64_t C, F coef) {
    Ct out;
    for (int k = 1; k <= d; ++k) {
        Ct term = X.mul(T[k], X.chan_vec(j, C, [&](int64_t ch) { return coef(ch, k); }));
        out = out ? X.cc->EvalAdd(out, term) : term;
    }
    return X.add(out, X.chan_vec(j, C, [&](int64_t ch) { return coef(ch, 0); }));
}

// ---------------------------------------------------------------------------
// Decryption for the report: internal layout -> (1, L, C) activation in natural order
// ---------------------------------------------------------------------------
// nat[i] = natural column of internal channel i (-1 = padding channel); value = dec*mul+add
static Act decode(const Ctx& X, const ETensor& e, int64_t Cnat, const vector<int64_t>& nat,
                  std::function<double(int64_t, double)> fix = nullptr) {
    const Geo& g = X.g;
    Act a{{1, g.L, Cnat}, vector<float>((size_t)(g.L * Cnat))};
    for (size_t j = 0; j < e.c.size(); ++j) {
        const vector<double> v = X.dec(e.c[j]);
        for (int64_t b = 0; b < g.cpc; ++b) {
            const int64_t i = (int64_t)j * g.cpc + b;
            if (i >= e.C) break;
            const int64_t n = nat.empty() ? i : nat[i];
            if (n < 0) continue;
            for (int64_t t = 0; t < g.L; ++t)
                a.v[t * Cnat + n] = (float)(fix ? fix(n, v[b * g.T + t]) : v[b * g.T + t]);
        }
    }
    return a;
}
// per-token scalar replicated in every block: read block 0
static Act decode_tok(const Ctx& X, const Ct& c, std::function<double(double)> fix) {
    const vector<double> v = X.dec(c);
    Act a{{1, X.g.L, 1}, vector<float>(X.g.L)};
    for (int64_t t = 0; t < X.g.L; ++t) a.v[t] = (float)fix(v[t]);
    return a;
}
// first L tokens of a (1, seq, C) reference
static Tensor head(const Tensor& r, int64_t L) {
    Tensor h = r;
    const int64_t C = r.shape.back();
    h.shape[1] = L;
    h.data.resize((size_t)(L * C));
    return h;
}

// ---------------------------------------------------------------------------
// main: the block, step for step as block_poly.cpp
// ---------------------------------------------------------------------------
int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);            // keep the log in step with errors on stderr
    if (argc < 2) {
        std::fprintf(stderr,
                     "usage: %s export_layer<L>.bin [--tokens 64] [--refresh none|bootstrap|reencrypt]\n"
                     "       [--ring 131072|65536] [--security 128|192|256|none] [--scale-bits 59|50] [--first-mod 60]\n"
                     "       [--level-budget 3,3] [--dnum 0] [--extra-levels 1] [--params-only] [--n-show 4] [--save out.bin]\n",
                     argv[0]);
        return 2;
    }
    string path = argv[1], save_path, refresh = "none", security = "128";
    bool params_only = false;
    int n = 4, scale_bits = 0, first_mod = 0, dnum = 0, extra = 1;
    int64_t L = 0, ring = 0;
    vector<uint32_t> level_budget{3, 3};
    for (int i = 2; i < argc; ++i) {
        const string a = argv[i];
        auto next = [&]() -> string {
            if (i + 1 >= argc) throw std::runtime_error(a + " needs a value");
            return argv[++i];
        };
        if (a == "--n-show") n = std::stoi(next());
        else if (a == "--save") save_path = next();
        else if (a == "--tokens") L = std::stoll(next());
        else if (a == "--params-only") params_only = true;
        else if (a == "--refresh") refresh = next();
        else if (a == "--ring") ring = std::stoll(next());
        else if (a == "--security") security = next();
        else if (a == "--scale-bits") scale_bits = std::stoi(next());
        else if (a == "--first-mod") first_mod = std::stoi(next());
        else if (a == "--dnum") dnum = std::stoi(next());
        else if (a == "--extra-levels") extra = std::stoi(next());
        else if (a == "--level-budget") {
            const string s = next();
            const size_t c = s.find(',');
            level_budget = {(uint32_t)std::stoul(s.substr(0, c)), (uint32_t)std::stoul(s.substr(c + 1))};
        } else { std::fprintf(stderr, "unknown argument %s\n", a.c_str()); return 2; }
    }
    if (refresh != "none" && refresh != "bootstrap" && refresh != "reencrypt")
        throw std::runtime_error("--refresh none|bootstrap|reencrypt");
    // Defaults by refresh mode. OpenFHE's CKKS bootstrapping (64-bit build) is only as precise
    // as the scaling modulus allows: measured max abs error ~4e-5 at 2^59, 8e-4 at 2^55,
    // 2e-2 at 2^50 (values in [0, 0.2]). With 2^59 and ~34 levels, 128-bit security needs
    // ring 2^17. Bootstrapping also needs first-mod - scale <= 9 bits.
    const bool boot_mode = refresh == "bootstrap";
    if (ring == 0) ring = refresh == "reencrypt" ? (1 << 16) : (1 << 17);
    if (scale_bits == 0) scale_bits = boot_mode ? 59 : 50;
    if (first_mod == 0) first_mod = 60;

    // ---- the export file ------------------------------------------------------
    Store S;
    S.t = load(path);
    const int64_t Lyr = S.integer("meta.layer"), seq = S.integer("meta.seq_len");
    const int64_t d_model = S.integer("meta.d_model"), d_ssm = S.integer("meta.d_ssm");
    const int64_t H = S.integer("meta.nheads"), P = S.integer("meta.headdim");
    const int64_t N = S.integer("meta.d_state"), G = S.integer("meta.ngroups");
    const int64_t d_conv = S.integer("meta.d_conv");
    const double eps_pre = (float)S.scalar("meta.eps_pre"), eps_gated = (float)S.scalar("meta.eps_gated");
    const int64_t conv_dim = d_ssm + 2 * G * N, d_in_proj = 2 * d_ssm + 2 * G * N + H;
    if (S.at("w.in_proj").shape[0] != d_in_proj) throw std::runtime_error("in_proj has an MLP branch: not ported");
    if (G != 1) throw std::runtime_error("ngroups != 1: the encrypted scan assumes one B/C group (mamba2-130m)");
    if (L == 0) L = std::min<int64_t>(64, seq);
    if (L > seq || (L & (L - 1))) throw std::runtime_error("--tokens must be a power of two <= meta.seq_len");
    const int64_t Hp = int64_t(1) << ceil_log2(H);
    const int64_t Ci_ssm = P * Hp;                      // internal d_ssm channels (p*Hp + h)

    std::printf("[input] %s: block %lld, first %lld of %lld tokens (causal: same as the reference's first rows)\n",
                path.c_str(), (long long)Lyr, (long long)L, (long long)seq);
    const bool have_exact = S.has("exact.block_in"), have_py = S.has("pyref.block_in");
    if (have_exact) std::printf("[ref] exact.* = block_exact.py's intermediates\n");
    if (have_py) std::printf("[ref] pyref.* = block_poly.py's intermediates (plaintext polynomial block)\n");

    // ---- polynomials ----------------------------------------------------------
    ChebP Psp(S, "p.softplus"), Pcv(S, "p.silu_conv"), Pnm(S, "p.silu_norm");
    const Tensor& ec = S.at("p.exp.coeffs");
    const int dexp = (int)ec.shape[1] - 1;
    const vector<float> ecoef = S.f32("p.exp.coeffs"), einv = S.f32("p.exp.inv_scales");
    const vector<float> elo = S.f32("p.exp.lo"), ehi = S.f32("p.exp.hi");
    struct Inv {
        int kind, degree, newton;
        double a, b;
        vector<double> c;
        bool clamp;
    };
    auto inv_of = [&](const string& p) {
        Inv m;
        m.kind = (int)S.integer(p + ".kind");
        m.degree = (int)S.integer(p + ".degree");
        m.newton = (int)S.integer(p + ".newton");
        m.a = S.scalar(p + ".a");
        m.b = S.scalar(p + ".b");
        m.c = S.at(p + ".coeffs").data;
        m.clamp = m.kind == 0 && S.scalar(p + ".clamp") != 0.0;
        return m;
    };
    const Inv Ipre = inv_of("p.norm_pre"), Igat = inv_of("p.norm_gated");
    if (Psp.C != H || Pcv.C != conv_dim || Pnm.C != d_ssm || (int64_t)ec.shape[0] != H)
        throw std::runtime_error("polynomial shapes do not match the block");

    // ---- depth of each segment (levels; see the header) ------------------------
    const int lgL = ceil_log2(L);
    auto cb = [](int d) { return ceil_log2(d) + 1; };   // T_k basis + coefficient multiply
    auto series = [](const Inv& m) {                    // OpenFHE's convention: c0 halved
        vector<double> c = m.c;
        c[0] *= 2;
        return c;
    };
    auto inv_depth = [&](const Inv& m) { return ps_depth(series(m)) + 3 * m.newton; };
    const int base = 3 + inv_depth(Ipre);               // x^2, 1/sqrt, x*r, in_proj
    const int seg1 = std::max({base + 1 + cb(Pcv.degree), base + cb(Pnm.degree),
                               base + cb(Psp.degree) + 1 + ceil_log2(dexp) + 1});
    const int u2_lvl = lgL + 5;                         // u2 = y * silu(z), counted from a refresh
    const int seg2 = u2_lvl + 2;                        // + x^2, scale for the refresh
    const int seg3 = std::max(u2_lvl, inv_depth(Igat)) + 2;   // o = u2 * r, out_proj
    const bool boot = refresh == "bootstrap", leveled = refresh == "none";
    const int after = std::max(seg2, seg3) + extra;
    const SecretKeyDist skd = UNIFORM_TERNARY;
    // leveled: the whole block on one chain. The scan's inputs are at most seg1 deep, then
    // u2 (+lgL+5), its square (+1; no scaling multiply), 1/sqrt, o = u2*r, out_proj.
    const int total = seg1 + u2_lvl + 1 + inv_depth(Igat) + 2;
    int depth = leveled ? total + extra
                : boot  ? after + (int)FHECKKSRNS::GetBootstrapDepth(level_budget, skd)
                        : std::max(seg1, after) + extra;
    if (boot && depth < seg1 + extra) depth = seg1 + extra;   // the fresh segment must fit too

    banner("CKKS PLAN");
    if (leveled)
        std::printf("  refresh: none (leveled: one modulus chain for the whole block)\n"
                    "  levels: %d to the exp/SiLU outputs + %d scan and gated sum of squares + %d gated 1/sqrt"
                    " + 2 (x*r, out_proj) = %d, + %d spare\n", seg1, u2_lvl + 1, inv_depth(Igat), total, extra);
    else
        std::printf("  refresh: %s; levels used per segment: fresh->R1 %d, R1->R2 %d, after R2 %d\n",
                    boot ? "CKKS bootstrapping" : "decrypt+re-encrypt (client-aided, NOT bootstrapping)", seg1, seg2,
                    seg3);
    if (boot) {
        // Bootstrapping's error is absolute (in units of the bound), but 1/sqrt needs the
        // smallest v accurately: the gated norm's sum of squares spans b/a of its interval.
        const double rel_min = (Igat.a - eps_gated) / ((Igat.b - eps_gated) * 1.25);
        std::printf("  bootstrapped sum of squares of the gated norm: smallest value %.1e of the bound\n", rel_min);
        if (rel_min < 1e-2)
            std::printf("  ** WARNING: bootstrapping adds ~4e-5 (ring 2^13) to ~3e-3 (ring 2^17) absolute error, more\n"
                        "  ** than the smallest values: v can go below the interval, the degree-%d series then\n"
                        "  ** explodes and decryption fails. Use --refresh none (leveled) for this layer.\n",
                        Igat.degree);
    }
    if (boot)
        std::printf("  levels after bootstrap %d + bootstrapping %u (level budget %u,%u) = depth %d\n", after,
                    FHECKKSRNS::GetBootstrapDepth(level_budget, skd), level_budget[0], level_budget[1], depth);
    else
        std::printf("  depth %d\n", depth);
    std::printf("  1/sqrt series: norm_pre degree %d -> %d levels, norm_gated degree %d -> %d levels (measured)\n",
                Ipre.degree, inv_depth(Ipre), Igat.degree, inv_depth(Igat));
    std::fflush(stdout);

    // ---- CKKS context -----------------------------------------------------------
    auto t_setup = std::chrono::steady_clock::now();
    CCParams<CryptoContextCKKSRNS> par;
    par.SetSecretKeyDist(skd);
    par.SetRingDim((uint32_t)ring);
    par.SetScalingModSize(scale_bits);
    par.SetFirstModSize(first_mod);
    par.SetScalingTechnique(FLEXIBLEAUTO);
    par.SetKeySwitchTechnique(HYBRID);
    par.SetMultiplicativeDepth(depth);
    if (dnum > 0) par.SetNumLargeDigits(dnum);
    par.SetSecurityLevel(security == "none" ? HEStd_NotSet
                         : security == "192" ? HEStd_192_classic
                         : security == "256" ? HEStd_256_classic
                                             : HEStd_128_classic);
    Ctx X;
    X.cc = GenCryptoContext(par);
    X.cc->Enable(PKE);
    X.cc->Enable(KEYSWITCH);
    X.cc->Enable(LEVELEDSHE);
    X.cc->Enable(ADVANCEDSHE);
    if (boot) X.cc->Enable(FHE);
    X.bootstrap = boot;
    X.leveled = leveled;
    X.depth = depth;
    X.after = boot ? after : 0;
    const int64_t Sl = X.cc->GetRingDimension() / 2, T = 2 * L;
    X.g = Geo{Sl, L, T, Sl / T};
    const Geo& g = X.g;
    if (g.cpc < Hp) throw std::runtime_error("ring too small for --tokens: need (ring/2)/(2L) >= padded heads");
    {
        const auto cp = std::dynamic_pointer_cast<CryptoParametersRNS>(X.cc->GetCryptoParameters());
        double logQ = 0, logP = 0;
        for (const auto& q : cp->GetElementParams()->GetParams()) logQ += std::log2(q->GetModulus().ConvertToDouble());
        if (cp->GetParamsP())
            for (const auto& q : cp->GetParamsP()->GetParams()) logP += std::log2(q->GetModulus().ConvertToDouble());
        banner("CKKS PARAMETERS");
        std::printf("  ring %u (%lld slots), log2 Q = %.0f, log2 QP = %.0f, scale 2^%d, first mod 2^%d, depth %d, "
                    "security %s\n", X.cc->GetRingDimension(), (long long)Sl, logQ, logQ + logP, scale_bits, first_mod,
                    depth, security == "none" ? "NOT SET (insecure, testing only)" : (security + "-bit").c_str());
        std::fflush(stdout);
        if (params_only) return 0;
    }
    X.kp = X.cc->KeyGen();
    X.cc->EvalMultKeyGen(X.kp.secretKey);
    std::set<int32_t> rots;
    {
        int64_t B = 1;
        while (B * B < g.cpc) B *= 2;
        for (int64_t b = 1; b < B; ++b) rots.insert((int32_t)(b * T));
        for (int64_t q = B; q < g.cpc; q += B) rots.insert((int32_t)(q * T));
        for (int64_t s = 1; s < g.cpc; s *= 2) rots.insert((int32_t)(s * T));
        for (int64_t k = 1; k < d_conv; ++k) rots.insert((int32_t)-k);
        for (int64_t s = 1; s < L; s *= 2) rots.insert((int32_t)-s);
        for (int64_t s = 1; s < g.cpc / Hp; s *= 2) rots.insert((int32_t)(-s * Hp * T));
    }
    X.cc->EvalRotateKeyGen(X.kp.secretKey, vector<int32_t>(rots.begin(), rots.end()));
    if (boot) {
        X.cc->EvalBootstrapSetup(level_budget, {0, 0}, (uint32_t)Sl);
        X.cc->EvalBootstrapKeyGen(X.kp.secretKey, (uint32_t)Sl);
    }
    {
        const auto cp = std::dynamic_pointer_cast<CryptoParametersRNS>(X.cc->GetCryptoParameters());
        const size_t nq = cp->GetElementParams()->GetParams().size(), np = cp->GetParamsP()->GetParams().size();
        const size_t nkeys = X.cc->GetEvalAutomorphismKeyMap(X.kp.secretKey->GetKeyTag()).size() + 1;
        const double gb = nkeys * 2.0 * cp->GetNumPartQ() * (nq + np) * X.cc->GetRingDimension() * 8 / 1e9;
        std::printf("  layout: %lld tokens in blocks of %lld slots, %lld channels per ciphertext\n"
                    "  keys: %zu key-switching keys (%zu rotations for the block%s), ~%.1f GB; %.1f s\n",
                    (long long)L, (long long)T, (long long)g.cpc, nkeys, rots.size(),
                    boot ? ", the rest bootstrapping" : "", gb, secs(t_setup));
    }

    // ---- channel maps -----------------------------------------------------------
    vector<int64_t> nat_ssm(Ci_ssm, -1), nat_dt(Hp, -1);  // internal -> natural
    for (int64_t p = 0; p < P; ++p)
        for (int64_t h = 0; h < H; ++h) nat_ssm[p * Hp + h] = h * P + p;
    for (int64_t h = 0; h < H; ++h) nat_dt[h] = h;

    // ---- plaintext constants (the server's), with the folds -------------------------
    const vector<float> Win = S.f32("w.in_proj"), Wout = S.f32("w.out_proj");
    const vector<float> wpre = S.f32("w.norm_pre"), wgat = S.f32("w.norm_gated");
    const vector<float> wconv = S.f32("w.conv"), bconv = S.f32("w.conv_bias"), dt_bias = S.f32("w.dt_bias");
    const vector<float> A_log = S.f32("w.A_log"), Dw = S.f32("w.D");
    vector<double> A(H);
    for (int64_t h = 0; h < H; ++h) A[h] = -std::exp((double)(float)A_log[h]);

    // bootstrapping bounds (fixed from the fitted polynomials; 1 = no scaling)
    const double bx = Pcv.max_abs() * 1.1, bg = Pnm.max_abs() * 1.1;
    double bq = 0, bqs = 0;                              // max |Q|, max |Qs| over the fitted range
    vector<double> sqs(H);                               // sqrt|A_h * inv_scale_h|
    for (int64_t h = 0; h < H; ++h) sqs[h] = std::sqrt(std::fabs(A[h] * einv[h]));
    {
        double mq = Psp.max_abs();
        bq = mq;
        for (int64_t h = 0; h < H; ++h) bqs = std::max(bqs, mq * sqs[h]);
    }
    const double bdelta = bq * bq * 1.1;
    double ba = 0;                                       // max |P(t)| for t in [-(bqs)^2, 0]
    for (int64_t h = 0; h < H; ++h)
        for (int i = 0; i <= 400; ++i) {
            const double t = -bqs * bqs * i / 400.0;
            double s = 0, tk = 1;
            for (int k = 0; k <= dexp; ++k, tk *= t) s += ecoef[h * (dexp + 1) + k] * tk;
            ba = std::max(ba, std::fabs(s));
        }
    ba *= 1.1;

    // in_proj split in four maps (internal orders), RMSNorm weight folded into columns,
    // and the next polynomial's affine map t = (x - mid) * inv_half folded into rows
    auto rows_in = [&](int64_t Cout, std::function<int64_t(int64_t)> nat_row, std::function<double(int64_t)> rs) {
        vector<float> W((size_t)(Cout * d_model), 0.0f);
        for (int64_t o = 0; o < Cout; ++o) {
            const int64_t r = nat_row(o);
            if (r < 0) continue;
            const double s = rs(o);
            for (int64_t i = 0; i < d_model; ++i) W[o * d_model + i] = (float)(Win[r * d_model + i] * wpre[i] * s);
        }
        return W;
    };
    // gate z -> silu_norm's t
    const vector<float> W_z = rows_in(Ci_ssm, [&](int64_t o) { return nat_ssm[o]; },
                                      [&](int64_t o) { return Pnm.inv_half[nat_ssm[o]]; });
    vector<double> b_z(Ci_ssm, 0.0);
    for (int64_t o = 0; o < Ci_ssm; ++o)
        if (nat_ssm[o] >= 0) b_z[o] = -Pnm.mid[nat_ssm[o]] * (double)Pnm.inv_half[nat_ssm[o]];
    // xBC: x (internal order), B, C -- conv input, no affine (it goes into the conv)
    const vector<float> W_x = rows_in(Ci_ssm, [&](int64_t o) { return nat_ssm[o] < 0 ? -1 : d_ssm + nat_ssm[o]; },
                                      [](int64_t) { return 1.0; });
    const vector<float> W_B = rows_in(N, [&](int64_t o) { return d_ssm + d_ssm + o; }, [](int64_t) { return 1.0; });
    const vector<float> W_C = rows_in(N, [&](int64_t o) { return d_ssm + d_ssm + N + o; }, [](int64_t) { return 1.0; });
    // dt -> softplus's t
    const vector<float> W_dt = rows_in(Hp, [&](int64_t o) { return o < H ? d_ssm + conv_dim + o : -1; },
                                       [&](int64_t o) { return Psp.inv_half[o]; });
    vector<double> b_dt(Hp, 0.0);
    for (int64_t h = 0; h < H; ++h) b_dt[h] = (dt_bias[h] - (double)Psp.mid[h]) * Psp.inv_half[h];
    // out_proj, columns in internal order, norm_gated weight folded in
    vector<float> W_o((size_t)(d_model * Ci_ssm), 0.0f);
    for (int64_t o = 0; o < d_model; ++o)
        for (int64_t i = 0; i < Ci_ssm; ++i)
            if (nat_ssm[i] >= 0) W_o[o * Ci_ssm + i] = Wout[o * d_ssm + nat_ssm[i]] * wgat[nat_ssm[i]];

    // ---- report plumbing ----------------------------------------------------------
    std::map<string, Act> keep;
    double worst_py = 0;
    string worst_py_key;
    auto against = [&](const string& key, const Act& a) {
        keep[key] = a;
        if (have_exact && S.has("exact." + key)) compare("vs block_exact.py (accumulated)", a, head(S.at("exact." + key), L));
        if (have_py && S.has("pyref." + key)) {
            Err e = compare("vs block_poly.py (CKKS error + no clamp)", a, head(S.at("pyref." + key), L));
            if (e.ok && e.rel_l2 > worst_py) { worst_py = e.rel_l2; worst_py_key = key; }
        }
    };
    auto exact_op = [&](const string& tag, const Act& a, const Act& ref) {
        compare(tag, a, Tensor{ref.shape, vector<double>(ref.v.begin(), ref.v.end()), 0});
    };
    auto lvl = [&](const string& what, const Ct& c, std::chrono::steady_clock::time_point t0) {
        std::printf("      [ckks] %s: level %d of %d, %.1f s\n", what.c_str(), X.level(c), depth, secs(t0));
    };
    auto frac_out = [](const Act& x, std::function<bool(int64_t, float)> out) {
        size_t k = 0;
        const int64_t C = x.last();
        for (size_t i = 0; i < x.numel(); ++i) k += out((int64_t)(i % C), x.v[i]);
        return (double)k / x.numel();
    };
    auto map_act = [](const Act& x, std::function<float(int64_t, float)> f) {
        Act y{x.shape, vector<float>(x.numel())};
        const int64_t C = x.last();
        for (size_t i = 0; i < x.numel(); ++i) y.v[i] = f((int64_t)(i % C), x.v[i]);
        return y;
    };
    auto silu = [](int64_t, float q) { return q / (1.0f + std::exp(-q)); };
    auto headroom = [&](const string& what, const Act& a, double bound) {
        float m = 0;
        for (float q : a.v) m = std::max(m, std::fabs(q));
        std::printf("      [refresh] %s: max|value| / bound = %.3f%s\n", what.c_str(), m / bound,
                    m > bound ? "  ** OVER: bootstrapping input out of [-1, 1] **" : "");
    };

    banner("BLOCK " + std::to_string(Lyr) + " -- POLYNOMIAL, ENCRYPTED (OpenFHE CKKS)");
    auto t_all = std::chrono::steady_clock::now();

    // -- encrypt the block input --------------------------------------------------------
    const vector<float> bin = S.f32("block_in");
    Act xin{{1, L, d_model}, vector<float>(bin.begin(), bin.begin() + L * d_model)};
    report("block input (residual stream)", xin, n);
    against("block_in", xin);
    ETensor x{{}, d_model};
    for (int64_t j = 0; j < g.n_ct(d_model); ++j) {
        vector<double> v(g.S, 0.0);
        for (int64_t b = 0; b < g.cpc && j * g.cpc + b < d_model; ++b)
            for (int64_t t = 0; t < L; ++t) v[b * T + t] = xin.v[t * d_model + j * g.cpc + b];
        x.c.push_back(X.enc(v));
    }
    std::printf("      [ckks] encrypted into %zu ciphertexts\n", x.c.size());

    // RMSNorm: s = sum_c x_c^2 in every block; 1/sqrt by EvalChebyshevSeries on s,
    // its interval mapped from v = s/C + eps. Padding slots set inside [a, b].
    auto rmsnorm_inv = [&](const Ct& s, const Inv& m, double Cn, double eps, double pre_scale) {
        const double a2 = (m.a - eps) * Cn * pre_scale, b2 = (m.b - eps) * Cn * pre_scale;
        Ct r = X.cc->EvalChebyshevSeries(s, series(m), a2, b2);
        if (m.newton) {                                  // r <- r (1.5 - 0.5 v r^2), 3 levels a step
            Ct hv = X.cc->EvalAdd(X.cc->EvalMult(s, -0.5 / (Cn * pre_scale)), -0.5 * eps);   // -v/2
            for (int k = 0; k < m.newton; ++k)
                r = X.cc->EvalMult(r, X.cc->EvalAdd(X.cc->EvalMult(hv, X.cc->EvalSquare(r)), 1.5));
        }
        return r;
    };
    auto pad_fill = [&](double val) {                    // val on padding slots, 0 on real
        vector<double> v(g.S, 0.0);
        for (int64_t b = 0; b < g.cpc; ++b) std::fill_n(&v[b * T + L], L, val);
        return v;
    };
    auto inv_label = [](const Inv& m) {
        return m.kind == 1 ? string("Chebyshev guess + Newton") : string("Chebyshev series, NO clamp under CKKS");
    };
    auto outside = [&](const Act& v, const Inv& m) {
        const double nb = frac_out(v, [&](int64_t, float q) { return q < m.a; });
        const double na = frac_out(v, [&](int64_t, float q) { return q > m.b; });
        std::printf("      inputs outside [a, b]: below %.3e, above %.3e  (extrapolated: no clamp in CKKS)\n", nb, na);
    };

    // -- RMSNorm (norm_pre) ------------------------------------------------------------------
    auto t0 = std::chrono::steady_clock::now();
    Ct s;
    for (const Ct& c : x.c) {
        Ct q = X.cc->EvalSquare(c);
        s = s ? X.cc->EvalAdd(s, q) : q;
    }
    s = block_sum(X, s);
    const double mid_pre = 0.5 * (Ipre.a + Ipre.b);
    s = X.add(s, pad_fill((mid_pre - eps_pre) * d_model));
    Act v = decode_tok(X, s, [&](double q) { return q / d_model + eps_pre; });
    report("RMSNorm norm_pre | v = mean(x^2)+eps (input to 1/sqrt)", v, n);
    against("norm_pre.v", v);
    Ct inv = rmsnorm_inv(s, Ipre, (double)d_model, eps_pre, 1.0);
    Act inv_a = decode_tok(X, inv, [](double q) { return q; });
    report("RMSNorm norm_pre | CKKS 1/sqrt(v)  (" + inv_label(Ipre) + ", degree " + std::to_string(Ipre.degree) + ")",
           inv_a, n);
    exact_op("vs exact 1/sqrt on same input", inv_a, map_act(v, [](int64_t, float q) { return 1.0f / std::sqrt(q); }));
    against("norm_pre.inv_rms", inv_a);
    outside(v, Ipre);
    ETensor hn{{}, d_model};
    for (const Ct& c : x.c) hn.c.push_back(X.cc->EvalMult(c, inv));
    Act h_a = decode(X, hn, d_model, {}, [&](int64_t c, double q) { return q * wpre[c]; });
    report("RMSNorm norm_pre | CKKS output x*1/sqrt(v)*w", h_a, n);
    against("norm_pre.out", h_a);
    lvl("norm_pre", hn.c[0], t0);

    // -- in_proj ----------------------------------------------------------------------------
    t0 = std::chrono::steady_clock::now();
    ETensor tz = linear(X, hn, W_z, Ci_ssm, b_z);
    ETensor xx = linear(X, hn, W_x, Ci_ssm, {});
    ETensor xB = linear(X, hn, W_B, N, {});
    ETensor xC = linear(X, hn, W_C, N, {});
    ETensor tdt = linear(X, hn, W_dt, Hp, b_dt);
    lvl("in_proj (" + std::to_string(tz.c.size() + xx.c.size() + xB.c.size() + xC.c.size() + tdt.c.size()) +
            " output ciphertexts)", tz.c[0], t0);

    // -- conv1d (silu_conv's affine folded in) -> SiLU --------------------------------------------
    t0 = std::chrono::steady_clock::now();
    // natural conv channel of internal channel i of each group
    auto conv_nat_x = [&](int64_t i) { return nat_ssm[i] < 0 ? int64_t(-1) : nat_ssm[i]; };
    auto conv_nat_B = [&](int64_t i) { return d_ssm + i; };
    auto conv_nat_C = [&](int64_t i) { return d_ssm + N + i; };
    auto conv = [&](const ETensor& in, std::function<int64_t(int64_t)> cn) {
        ETensor out{{}, in.C};
        for (int64_t j = 0; j < (int64_t)in.c.size(); ++j) {
            Ct acc;
            for (int64_t k = 0; k < d_conv; ++k) {      // out[t] += w[k] x[t + k - (d_conv-1)]
                const int64_t sh = d_conv - 1 - k;
                Ct r = X.rot(in.c[j], -sh);
                Ct term = X.mul(r, X.chan_vec(j, in.C, [&](int64_t i) {
                    const int64_t c = cn(i);
                    return c < 0 ? 0.0 : (double)wconv[c * d_conv + k] * Pcv.inv_half[c];
                }));
                acc = acc ? X.cc->EvalAdd(acc, term) : term;
            }
            out.c.push_back(X.add(acc, X.chan_vec(j, in.C, [&](int64_t i) {
                const int64_t c = cn(i);
                return c < 0 ? 0.0 : ((double)bconv[c] - Pcv.mid[c]) * Pcv.inv_half[c];
            })));
        }
        return out;
    };
    ETensor cx = conv(xx, conv_nat_x), cB = conv(xB, conv_nat_B), cC = conv(xC, conv_nat_C);
    auto un_affine = [&](const ChebP& p) {
        return [&p](int64_t c, double t) { return t / p.inv_half[c] + p.mid[c]; };
    };
    // the three groups decoded into natural conv_dim order
    auto decode_xbc = [&](const ETensor& ex, const ETensor& eB, const ETensor& eC,
                          std::function<double(int64_t, double)> fix) {
        Act a{{1, L, conv_dim}, vector<float>((size_t)(L * conv_dim))};
        Act px = decode(X, ex, d_ssm, nat_ssm, fix);
        vector<int64_t> nB(N), nC(N);
        std::iota(nB.begin(), nB.end(), d_ssm);
        std::iota(nC.begin(), nC.end(), d_ssm + N);
        Act pB = decode(X, eB, N, {}, [&](int64_t c, double q) { return fix(d_ssm + c, q); });
        Act pC = decode(X, eC, N, {}, [&](int64_t c, double q) { return fix(d_ssm + N + c, q); });
        for (int64_t t = 0; t < L; ++t) {
            std::copy_n(&px.v[t * d_ssm], d_ssm, &a.v[t * conv_dim]);
            std::copy_n(&pB.v[t * N], N, &a.v[t * conv_dim + d_ssm]);
            std::copy_n(&pC.v[t * N], N, &a.v[t * conv_dim + d_ssm + N]);
        }
        return a;
    };
    Act xbc_pre = decode_xbc(cx, cB, cC, un_affine(Pcv));
    report("SiLU silu_conv | input (conv1d output)", xbc_pre, n);
    against("silu_conv.in", xbc_pre);
    // SiLU per channel; the bootstrapping scale 1/bx folded into the coefficients
    auto silu_conv = [&](const ETensor& in, std::function<int64_t(int64_t)> cn) {
        ETensor out{{}, in.C};
        out.c.resize(in.c.size());
#pragma omp parallel for
        for (int64_t j = 0; j < (int64_t)in.c.size(); ++j) {
            auto Tb = cheb_basis(X, in.c[j], Pcv.degree);
            out.c[j] = cheb_combine(X, Tb, Pcv.degree, j, in.C, [&](int64_t i, int k) {
                const int64_t c = cn(i);
                return c < 0 ? 0.0 : Pcv.coef((int)c, k) / bx;
            });
        }
        return out;
    };
    ETensor sx = silu_conv(cx, conv_nat_x), sB = silu_conv(cB, conv_nat_B), sC = silu_conv(cC, conv_nat_C);
    Act xbc_act = decode_xbc(sx, sB, sC, [&](int64_t, double q) { return q * bx; });
    report("SiLU silu_conv | CKKS SiLU output (degree " + std::to_string(Pcv.degree) + ")", xbc_act, n);
    exact_op("vs exact SiLU on same input", xbc_act, map_act(xbc_pre, silu));
    against("silu_conv.out", xbc_act);
    std::printf("      inputs outside the fitted interval: %.3e\n",
                frac_out(xbc_pre, [&](int64_t c, float q) { return std::fabs((q - Pcv.mid[c]) * Pcv.inv_half[c]) > 1; }));
    lvl("conv + silu_conv", sx.c[0], t0);

    // -- softplus as Q(x)^2; and the exp argument t = A*inv_scale*Delta = -(sqrt|.| Q)^2 ---------
    t0 = std::chrono::steady_clock::now();
    Act sp_in = decode(X, tdt, H, nat_dt, un_affine(Psp));
    report("softplus | input dt_raw + dt_bias", sp_in, n);
    against("softplus.in", sp_in);
    auto Tq = cheb_basis(X, tdt.c[0], Psp.degree);
    const double kq = 1.0 / std::sqrt(bdelta);
    Ct Q = cheb_combine(X, Tq, Psp.degree, 0, Hp, [&](int64_t h, int k) { return h < H ? Psp.coef((int)h, k) * kq : 0.0; });
    Ct Qs = cheb_combine(X, Tq, Psp.degree, 0, Hp,
                         [&](int64_t h, int k) { return h < H ? Psp.coef((int)h, k) * sqs[h] : 0.0; });
    Ct dlt = X.cc->EvalSquare(Q);                        // Delta / bdelta
    Ct texp = X.cc->EvalNegate(X.cc->EvalSquare(Qs));    // t = z * inv_scale
    ETensor dlt_e{{dlt}, Hp};
    Act dt_a = decode(X, dlt_e, H, nat_dt, [&](int64_t, double q) { return q * bdelta; });
    report("softplus | CKKS Delta = Q(x)^2 (Q degree " + std::to_string(Psp.degree) + ")", dt_a, n);
    exact_op("vs exact softplus on same input", dt_a,
             map_act(sp_in, [](int64_t, float q) { return q > 20.0f ? q : std::log1p(std::exp(q)); }));
    against("softplus.out", dt_a);
    std::printf("      inputs outside the fitted interval: %.3e\n",
                frac_out(sp_in, [&](int64_t c, float q) { return std::fabs((q - Psp.mid[c]) * Psp.inv_half[c]) > 1; }));

    // -- exp: a = sum_k c_k t^k, powers by the binary schedule; scale 1/ba folded in ---------------
    Act Aa{{1, H}, vector<float>(A.begin(), A.end())};
    report("exp of weight | A = -exp(A_log)  (plaintext constant: kept exact)", Aa, n);
    ETensor te{{texp}, Hp};
    Act z_a = decode(X, te, H, nat_dt, [&](int64_t h, double q) { return q / einv[h]; });
    report("exp gate | input z = A*Delta", z_a, n);
    against("exp.in", z_a);
    vector<Ct> pw(dexp + 1);
    pw[1] = texp;
    {
        std::set<int> done{1};
        std::function<void(int)> build = [&](int k) {
            if (done.count(k)) return;
            build(k / 2);
            build(k - k / 2);
            pw[k] = X.cc->EvalMult(pw[k / 2], pw[k - k / 2]);
            done.insert(k);
        };
        for (int k = 2; k <= dexp; ++k) build(k);
    }
    Ct a_ct = cheb_combine(X, pw, dexp, 0, Hp,           // (power basis: same combine)
                           [&](int64_t h, int k) { return h < H ? ecoef[h * (dexp + 1) + k] / ba : 0.0; });
    ETensor ae{{a_ct}, Hp};
    Act a_a = decode(X, ae, H, nat_dt, [&](int64_t, double q) { return q * ba; });
    report("exp gate | CKKS a = P(z) (degree " + std::to_string(dexp) + ", per head)", a_a, n);
    exact_op("vs exact exp on same input", a_a, map_act(z_a, [](int64_t, float q) { return std::exp(q); }));
    against("exp.out", a_a);
    {
        size_t gt1 = 0, lt0 = 0;
        for (float q : a_a.v) { gt1 += q > 1.0f; lt0 += q < 0.0f; }
        std::printf("      inputs outside the fitted interval: %.3e\n",
                    frac_out(z_a, [&](int64_t h, float q) { return q < elo[h] || q > ehi[h]; }));
        std::printf("      decay safety: frac(a>1)=%.3e  frac(a<0)=%.3e\n", (double)gt1 / a_a.numel(),
                    (double)lt0 / a_a.numel());
    }
    lvl("softplus + exp", a_ct, t0);

    // -- silu_norm on the gate (computed now: it is part of the first segment) ------------------------
    t0 = std::chrono::steady_clock::now();
    Act gate_a = decode(X, tz, d_ssm, nat_ssm, un_affine(Pnm));
    ETensor gz{{}, Ci_ssm};
    gz.c.resize(tz.c.size());
#pragma omp parallel for
    for (int64_t j = 0; j < (int64_t)tz.c.size(); ++j) {
        auto Tb = cheb_basis(X, tz.c[j], Pnm.degree);
        gz.c[j] = cheb_combine(X, Tb, Pnm.degree, j, Ci_ssm, [&](int64_t i, int k) {
            return nat_ssm[i] < 0 ? 0.0 : Pnm.coef((int)nat_ssm[i], k) / bg;
        });
    }
    lvl("silu_norm (gate, printed after the scan)", gz.c[0], t0);

    // -- REFRESH 1 ------------------------------------------------------------------------------------
    t0 = std::chrono::steady_clock::now();
    const string rname = leveled ? "none: leveled" : boot ? "bootstrapping" : "decrypt+re-encrypt";
    banner("REFRESH 1 (" + rname + "): x, B, C, Delta, a, silu(z)");
    headroom("silu_conv out / bx", decode_xbc(sx, sB, sC, [](int64_t, double q) { return q; }), 1.0);
    headroom("Delta / bdelta", decode(X, dlt_e, H, nat_dt), 1.0);
    headroom("a / ba", decode(X, ae, H, nat_dt), 1.0);
    headroom("silu_norm out / bg", decode(X, gz, d_ssm, nat_ssm), 1.0);
    auto refresh_all = [&](ETensor& e) {                 // sequential: bootstrapping is memory-hungry
        for (Ct& c : e.c) c = X.refresh(c);               // and multithreaded inside OpenFHE
    };
    refresh_all(sx);
    refresh_all(sB);
    refresh_all(sC);
    refresh_all(gz);
    dlt = X.refresh(dlt);
    a_ct = X.refresh(a_ct);
    lvl("refreshed " + std::to_string(X.n_refresh) + " ciphertexts (" + std::to_string(X.n_skipped) +
            " skipped: enough levels left)", sx.c[0], t0);
    std::printf("      [refresh] max |error| added (in [-1, 1] units): %.3e\n", X.refresh_err);

    // -- scan, quadratic form -----------------------------------------------------------------------------
    // y_t[h,p] = sum_s M_h[t,s] Delta_s[h] x_s[h,p] + D[h] x_t[h,p],
    // M_h[t,s] = (C_t . B_s) prod_{r=s+1..t} a_r[h] for s <= t.
    // Columns s are grouped m = cpc/Hp per ciphertext: block (s mod m)*Hp + h holds M_h[., s].
    t0 = std::chrono::steady_clock::now();
    const int64_t m = g.cpc / Hp, nM = (L + m - 1) / m;
    // (1) decay: X_s[h,t] = a_t[h] for s < t < L, else 1 (padding too); prefix product along t
    Ct arep = group_repeat(X, a_ct, Hp);                 // a's Hp blocks in every group
    vector<Ct> M(nM);
#pragma omp parallel for
    for (int64_t q = 0; q < nM; ++q) {
        vector<double> mk(g.S, 0.0), one(g.S, 1.0);
        for (int64_t i = 0; i < m; ++i) {
            const int64_t s_ = q * m + i;
            if (s_ >= L) break;
            for (int64_t h = 0; h < Hp; ++h)
                for (int64_t t = s_ + 1; t < L; ++t) {
                    mk[(i * Hp + h) * T + t] = ba;           // undo a's bootstrapping scale
                    one[(i * Hp + h) * T + t] = 0.0;
                }
        }
        Ct Xq = X.add(X.mul(arep, mk), one);
        for (int64_t k = 1; k < L; k *= 2) Xq = X.cc->EvalMult(Xq, X.rot(Xq, -k));
        M[q] = Xq;
    }
    lvl("decay prefix products (" + std::to_string(nM) + " ciphertexts)", M[0], t0);
    // (2) CB_s[t] = C_t . B_s for t >= s (0 for t < s: causal by construction)
    t0 = std::chrono::steady_clock::now();
    vector<Ct> CB(L);
#pragma omp parallel for
    for (int64_t s_ = 0; s_ < L; ++s_) {
        vector<double> mk(g.S, 0.0);
        for (int64_t b = 0; b < g.cpc; ++b) mk[b * T + s_] = bx * bx;   // undo B's and C's scales
        Ct Bs = spread_right(X, X.mul(sB.c[0], mk));
        CB[s_] = block_sum(X, X.cc->EvalMult(sC.c[0], Bs));
    }
    // ... placed in group (s mod m) of M's ciphertext, multiplied in
#pragma omp parallel for
    for (int64_t q = 0; q < nM; ++q) {
        Ct cbq;
        for (int64_t i = 0; i < m && q * m + i < L; ++i) {
            vector<double> sel(g.S, 0.0);
            std::fill_n(&sel[i * Hp * T], Hp * T, 1.0);
            Ct t_ = X.mul(CB[q * m + i], sel);
            cbq = cbq ? X.cc->EvalAdd(cbq, t_) : t_;
        }
        M[q] = X.cc->EvalMult(M[q], cbq);
    }
    CB.clear();
    lvl("C.B and M", M[0], t0);
    // (3) y = sum_s Mrep_s * Urep_s + D x, with u = Delta x;  Mrep_s: column s of every head
    // in every (p, h) block; Urep_s: u_s[h,p] spread over t >= s. bg folded in (y * bg).
    t0 = std::chrono::steady_clock::now();
    Ct drep = group_repeat(X, dlt, Hp);                  // Delta's Hp blocks in every group
    ETensor u{{}, Ci_ssm};
    for (const Ct& c : sx.c) u.c.push_back(X.cc->EvalMult(c, drep));   // (Delta/bdelta)(x/bx)
    ETensor y{{}, Ci_ssm};
    y.c.resize(sx.c.size());
#pragma omp parallel for
    for (int64_t j = 0; j < (int64_t)sx.c.size(); ++j)    // D x, padding 0
        y.c[j] = X.mul(sx.c[j], X.chan_vec(j, Ci_ssm, [&](int64_t i) {
            return nat_ssm[i] < 0 ? 0.0 : (double)Dw[i % Hp] * bx * bg;
        }));
    for (int64_t s_ = 0; s_ < L; ++s_) {
        const int64_t q = s_ / m, i = s_ % m;
        vector<double> sel(g.S, 0.0);
        std::fill_n(&sel[i * Hp * T], Hp * T, 1.0);
        Ct mrep = group_repeat(X, X.mul(M[q], sel), Hp);
#pragma omp parallel for
        for (int64_t j = 0; j < (int64_t)u.c.size(); ++j) {
            vector<double> mk(g.S, 0.0);
            for (int64_t b = 0; b < g.cpc; ++b) mk[b * T + s_] = bdelta * bx * bg;
            Ct ur = spread_right(X, X.mul(u.c[j], mk));
            y.c[j] = X.cc->EvalAdd(y.c[j], X.cc->EvalMult(mrep, ur));
        }
    }
    M.clear();
    Act y_a = decode(X, y, d_ssm, nat_ssm, [&](int64_t, double q) { return q / bg; });
    report("scan | y (output of the recurrence)", y_a, n);
    against("scan.y", y_a);
    lvl("scan", y.c[0], t0);

    // -- gated RMSNorm: SiLU then 1/sqrt ------------------------------------------------------------------
    t0 = std::chrono::steady_clock::now();
    report("SiLU silu_norm | input (gate z)", gate_a, n);
    against("silu_norm.in", gate_a);
    Act g_a = decode(X, gz, d_ssm, nat_ssm, [&](int64_t, double q) { return q * bg; });
    report("SiLU silu_norm | CKKS SiLU output (degree " + std::to_string(Pnm.degree) + ")", g_a, n);
    exact_op("vs exact SiLU on same input", g_a, map_act(gate_a, silu));
    against("silu_norm.out", g_a);
    std::printf("      inputs outside the fitted interval: %.3e\n",
                frac_out(gate_a, [&](int64_t c, float q) { return std::fabs((q - Pnm.mid[c]) * Pnm.inv_half[c]) > 1; }));
    ETensor u2{{}, Ci_ssm};
    for (size_t j = 0; j < y.c.size(); ++j) u2.c.push_back(X.cc->EvalMult(y.c[j], gz.c[j]));   // y * silu(z)
    Ct s2;
    for (const Ct& c : u2.c) {
        Ct q = X.cc->EvalSquare(c);
        s2 = s2 ? X.cc->EvalAdd(s2, q) : q;
    }
    s2 = block_sum(X, s2);
    const double mid_g = 0.5 * (Igat.a + Igat.b);
    s2 = X.add(s2, pad_fill((mid_g - eps_gated) * d_ssm));
    Act v2 = decode_tok(X, s2, [&](double q) { return q / d_ssm + eps_gated; });
    report("RMSNorm norm_gated | v = mean((y*silu(z))^2)+eps (input to 1/sqrt)", v2, n);
    against("norm_gated.v", v2);
    lvl("u2 and sum of squares", s2, t0);
    // -- REFRESH 2: the sum of squares (one ciphertext), scaled into [-1, 1] -----------------------------
    t0 = std::chrono::steady_clock::now();
    const double bs2 = leveled ? 1.0 : (Igat.b - eps_gated) * d_ssm * 1.25;   // leveled: no scaling
    banner("REFRESH 2 (" + rname + "): sum of squares of the gated norm");
    if (!leveled) {
        headroom("s2 / bound", map_act(v2, [&](int64_t, float q) { return (float)((q - eps_gated) * d_ssm); }), bs2);
        s2 = X.cc->EvalMult(s2, 1.0 / bs2);
    }
    X.refresh_err = 0;
    lvl("refreshed", s2 = X.refresh(s2), t0);
    std::printf("      [refresh] max |error| added (in [-1, 1] units): %.3e\n", X.refresh_err);
    t0 = std::chrono::steady_clock::now();
    Ct inv2 = rmsnorm_inv(s2, Igat, (double)d_ssm, eps_gated, 1.0 / bs2);
    Act inv2_a = decode_tok(X, inv2, [](double q) { return q; });
    report("RMSNorm norm_gated | CKKS 1/sqrt(v)  (" + inv_label(Igat) + ", degree " + std::to_string(Igat.degree) + ")",
           inv2_a, n);
    exact_op("vs exact 1/sqrt on same input", inv2_a, map_act(v2, [](int64_t, float q) { return 1.0f / std::sqrt(q); }));
    against("norm_gated.inv_rms", inv2_a);
    outside(v2, Igat);
    ETensor o{{}, Ci_ssm};
    for (const Ct& c : u2.c) o.c.push_back(X.cc->EvalMult(c, inv2));
    Act o_a = decode(X, o, d_ssm, nat_ssm, [&](int64_t c, double q) { return q * wgat[c]; });
    report("RMSNorm norm_gated | CKKS output", o_a, n);
    against("norm_gated.out", o_a);
    lvl("norm_gated", o.c[0], t0);

    // -- out_proj, residual ----------------------------------------------------------------------------
    t0 = std::chrono::steady_clock::now();
    ETensor out = linear(X, o, W_o, d_model, {});
    Act out_a = decode(X, out, d_model, {});
    report("BLOCK OUTPUT | mixer output (hidden passed to the next block)", out_a, n);
    against("block_out", out_a);
    ETensor res{{}, d_model};
    for (size_t j = 0; j < out.c.size(); ++j) res.c.push_back(X.cc->EvalAdd(out.c[j], x.c[j]));
    Act res_a = decode(X, res, d_model, {});
    report("BLOCK OUTPUT | residual + hidden (next block's residual stream)", res_a, n);
    if (have_exact) {
        const Tensor r = head(S.at("exact.residual_out"), L), b = head(S.at("exact.block_out"), L);
        Tensor sum{r.shape, vector<double>(r.numel()), 0};
        for (size_t i = 0; i < r.numel(); ++i) sum.data[i] = (float)((float)r.data[i] + (float)b.data[i]);
        compare("residual + hidden vs block_exact.py", res_a, sum);
    }
    lvl("out_proj", out.c[0], t0);
    keep["residual_out"] = xin;

    banner("SUMMARY");
    if (have_py)
        std::printf("  largest rel L2 vs block_poly.py (CKKS error, no clamp): %.3e (at %s)\n", worst_py,
                    worst_py_key.c_str());
    std::printf("  %d refreshes (%s), %.1f s of them, %d skipped (enough levels left); block %.1f s in total\n",
                X.n_refresh, rname.c_str(), X.t_refresh, X.n_skipped, secs(t_all));
    if (save_path.empty()) {
        const string dir = path.substr(0, path.find_last_of('/') + 1);
        save_path = dir + "ckks_layer" + std::to_string(Lyr) + ".bin";
    }
    save(save_path, keep);
    std::printf("[saved] every decrypted intermediate -> %s  (read with export_block.read_bin)\n", save_path.c_str());
    return 0;
}

// block_poly.cpp -- C++ port of single_block/block_poly.py.
//
// ONE Mamba-2 block of mamba2-130m, plaintext, every non-polynomial operator replaced
// by the polynomial an FHE circuit would evaluate:
//
//   exp(A*Delta)  degree-4 polynomial per head, P(0)=1 pinned (power basis in z/s_h)
//   softplus      Delta = Q(x)^2, Q a Chebyshev series per head
//   SiLU (conv)   Chebyshev series per channel (1792)
//   SiLU (norm)   Chebyshev series per channel (1536)
//   1/sqrt(v)     Chebyshev series on [a, b], inputs clamped (norm_best.py), or
//                 --invsqrt newton's guess + Newton; whichever export_block.py exported
//
// After each one it prints the same lines as block_poly.py: the result, its error
// against the exact operator on the same input, the error accumulated vs
// block_exact.py, and the fraction of inputs outside the fitted interval. It also
// prints "vs block_poly.py (port check)" lines, which should be at float rounding
// level (~1e-6 relative or below): that is the check that this port is faithful.
//
// Everything else comes from export_block.py's file: weights, the block's input,
// the fitted coefficients. Fitting is offline, as it would be for an FHE circuit,
// whose polynomial coefficients are plaintext constants chosen in advance.
//
// Build (no dependencies):
//   g++ -O2 -std=c++17 -ffp-contract=off -o single_block/block_poly single_block/block_poly.cpp
// Run:
//   ./single_block/block_poly single_block/results/export_layer0.bin [--n-show 4] [--save out.bin]
//
// Numerics mirror the Python: activations in float32, the clenshaw recurrences in
// the same order, ChebInvSqrt in float64. Sums (matmuls, means, the scan's
// read-out) accumulate in double, so results differ from PyTorch's float32 BLAS in
// the last bits only. -ffp-contract=off stops the compiler fusing a*b+c into an
// FMA, which PyTorch's elementwise ops do not do.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

using std::size_t;
using std::string;
using std::vector;

// ---------------------------------------------------------------------------
// Tensors and the SBLK1 file format (export_block.py's write_bin / read_bin)
// ---------------------------------------------------------------------------
struct Tensor {
    vector<int64_t> shape;
    vector<double> data;          // float32 files are widened exactly
    int dtype = 0;                // 0 float32, 1 float64 (as stored)
    size_t numel() const { return data.size(); }
};

struct Act {                      // a float32 activation, like the Python tensors
    vector<int64_t> shape;
    vector<float> v;
    size_t numel() const { return v.size(); }
    int64_t last() const { return shape.back(); }
};

static const char MAGIC[] = "SBLK1\n";

static std::map<string, Tensor> load(const string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open " + path);
    char magic[6];
    f.read(magic, 6);
    if (std::memcmp(magic, MAGIC, 6) != 0) throw std::runtime_error(path + ": not an SBLK1 file");
    uint32_t n;
    f.read(reinterpret_cast<char*>(&n), 4);
    std::map<string, Tensor> out;
    for (uint32_t i = 0; i < n; ++i) {
        uint32_t ln;
        f.read(reinterpret_cast<char*>(&ln), 4);
        string name(ln, '\0');
        f.read(&name[0], ln);
        uint8_t code;
        uint32_t nd;
        f.read(reinterpret_cast<char*>(&code), 1);
        f.read(reinterpret_cast<char*>(&nd), 4);
        Tensor t;
        t.dtype = code;
        t.shape.resize(nd);
        size_t count = 1;
        for (uint32_t d = 0; d < nd; ++d) {
            f.read(reinterpret_cast<char*>(&t.shape[d]), 8);
            count *= static_cast<size_t>(t.shape[d]);
        }
        t.data.resize(count);
        if (code == 1) {
            f.read(reinterpret_cast<char*>(t.data.data()), 8 * count);
        } else {
            vector<float> tmp(count);
            f.read(reinterpret_cast<char*>(tmp.data()), 4 * count);
            for (size_t k = 0; k < count; ++k) t.data[k] = tmp[k];
        }
        if (!f) throw std::runtime_error(path + ": truncated at " + name);
        out[name] = std::move(t);
    }
    return out;
}

static void save(const string& path, const std::map<string, Act>& acts) {
    std::ofstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot write " + path);
    f.write(MAGIC, 6);
    uint32_t n = static_cast<uint32_t>(acts.size());
    f.write(reinterpret_cast<const char*>(&n), 4);
    for (const auto& kv : acts) {
        uint32_t ln = static_cast<uint32_t>(kv.first.size());
        f.write(reinterpret_cast<const char*>(&ln), 4);
        f.write(kv.first.data(), ln);
        uint8_t code = 0;
        uint32_t nd = static_cast<uint32_t>(kv.second.shape.size());
        f.write(reinterpret_cast<const char*>(&code), 1);
        f.write(reinterpret_cast<const char*>(&nd), 4);
        for (int64_t d : kv.second.shape) f.write(reinterpret_cast<const char*>(&d), 8);
        f.write(reinterpret_cast<const char*>(kv.second.v.data()), 4 * kv.second.numel());
    }
}

struct Store {
    std::map<string, Tensor> t;
    const Tensor& at(const string& k) const {
        auto it = t.find(k);
        if (it == t.end()) throw std::runtime_error("export file has no tensor '" + k + "'");
        return it->second;
    }
    bool has(const string& k) const { return t.count(k) != 0; }
    double scalar(const string& k) const { return at(k).data.at(0); }
    int64_t integer(const string& k) const { return static_cast<int64_t>(std::llround(scalar(k))); }
    vector<float> f32(const string& k) const {
        const auto& d = at(k).data;
        return vector<float>(d.begin(), d.end());
    }
};

// ---------------------------------------------------------------------------
// Printing: the same lines as common.py's report / compare / banner
// ---------------------------------------------------------------------------
static string shape_str(const vector<int64_t>& s) {
    string out = "(";
    for (size_t i = 0; i < s.size(); ++i) out += (i ? ", " : "") + std::to_string(s[i]);
    return out + (s.size() == 1 ? ",)" : ")");
}

static void report(const string& tag, const Act& a, int n_show) {
    double mn = INFINITY, mx = -INFINITY, sum = 0.0;
    for (float x : a.v) { mn = std::min(mn, (double)x); mx = std::max(mx, (double)x); sum += x; }
    const double n = static_cast<double>(a.numel());
    const double mean = sum / n;
    double ss = 0.0;
    for (float x : a.v) ss += (x - mean) * (x - mean);
    const double sd = n > 1 ? std::sqrt(ss / (n - 1)) : NAN;           // torch.std: unbiased
    std::printf("[%s] shape=%s  min=%+.6e  max=%+.6e  mean=%+.6e  std=%.6e\n", tag.c_str(),
                shape_str(a.shape).c_str(), mn, mx, mean, sd);
    const int64_t C = a.shape.size() > 1 ? a.last() : 1;
    const int64_t rows = static_cast<int64_t>(a.numel()) / C;
    const int64_t show = std::min<int64_t>(n_show, C);
    for (int64_t r : std::set<int64_t>{0, rows / 2, rows - 1}) {
        std::printf("      tok %5lld  ch[0:%lld] ", (long long)r, (long long)show);
        for (int64_t c = 0; c < show; ++c) std::printf(" %+.6e", (double)a.v[r * C + c]);
        std::printf("\n");
    }
}

struct Err { double max_abs = 0, mean_abs = 0, rel_l2 = 0; bool ok = false; };

static Err compare(const string& tag, const Act& a, const Tensor& ref) {
    Err e;
    if (ref.numel() != a.numel()) {
        std::printf("      %s: shape mismatch %s vs %s -- skipped\n", tag.c_str(),
                    shape_str(a.shape).c_str(), shape_str(ref.shape).c_str());
        return e;
    }
    double d2 = 0, r2 = 0, sabs = 0;
    for (size_t i = 0; i < a.numel(); ++i) {
        const double r = static_cast<float>(ref.data[i]);          // refs are float32 tensors
        const double d = static_cast<double>(a.v[i]) - r;
        e.max_abs = std::max(e.max_abs, std::fabs(d));
        sabs += std::fabs(d);
        d2 += d * d;
        r2 += r * r;
    }
    e.mean_abs = sabs / a.numel();
    e.rel_l2 = std::sqrt(d2) / std::max(std::sqrt(r2), 1e-30);
    e.ok = true;
    std::printf("      %s: max|err|=%.3e  mean|err|=%.3e  rel L2=%.3e\n", tag.c_str(), e.max_abs,
                e.mean_abs, e.rel_l2);
    return e;
}

static void banner(const string& text) {
    const string bar(88, '=');
    std::printf("\n%s\n%s\n%s\n", bar.c_str(), text.c_str(), bar.c_str());
}

// ---------------------------------------------------------------------------
// The polynomials (allpoly/ops.py, baby_mamba/polynomial.py, norm_best.py)
// ---------------------------------------------------------------------------
// allpoly.ops.clenshaw: sum_k c[k] T_k(t), same recurrence order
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

// ChebPerChannel: y_c = sum_k coeffs[c,k] T_k((x_c - mid_c) * inv_half_c), squared if `square`
struct ChebChannel {
    string name;
    vector<float> coeffs, mid, inv_half;
    int C = 0, n = 0, degree = 0, depth = 0;
    bool square = false;
    size_t n_in = 0, n_out = 0;

    ChebChannel(const Store& s, const string& p) : name(p) {
        const Tensor& c = s.at(p + ".coeffs");
        C = static_cast<int>(c.shape[0]);
        n = static_cast<int>(c.shape[1]);
        coeffs = s.f32(p + ".coeffs");
        mid = s.f32(p + ".mid");
        inv_half = s.f32(p + ".inv_half");
        square = s.scalar(p + ".square") != 0.0;
        degree = static_cast<int>(s.integer(p + ".degree"));
        depth = static_cast<int>(s.integer(p + ".depth"));
    }
    Act operator()(const Act& x) {
        if (x.last() != C) throw std::runtime_error(name + ": channel mismatch");
        Act y{x.shape, vector<float>(x.numel())};
        for (size_t i = 0; i < x.numel(); ++i) {
            const int c = static_cast<int>(i % C);
            const float t = (x.v[i] - mid[c]) * inv_half[c];
            ++n_in;
            if (std::fabs(t) > 1.0f) ++n_out;
            const float r = clenshaw<float>(&coeffs[static_cast<size_t>(c) * n], n, t);
            y.v[i] = square ? r * r : r;
        }
        return y;
    }
    double frac_out() const { return static_cast<double>(n_out) / std::max<size_t>(n_in, 1); }
};

// PerHeadPolyExp: t = z * inv_scale_h; powers by the binary schedule; sum c_k t^k
struct PerHeadExp {
    vector<float> coeffs, inv_scales, lo, hi;
    int H = 0, degree = 0, depth = 0, n_degenerate = 0;
    vector<std::array<int, 3>> steps;     // (k, lo, hi): t^k = t^lo * t^hi

    explicit PerHeadExp(const Store& s) {
        const Tensor& c = s.at("p.exp.coeffs");
        H = static_cast<int>(c.shape[0]);
        degree = static_cast<int>(c.shape[1]) - 1;
        coeffs = s.f32("p.exp.coeffs");
        inv_scales = s.f32("p.exp.inv_scales");
        lo = s.f32("p.exp.lo");
        hi = s.f32("p.exp.hi");
        depth = static_cast<int>(s.integer("p.exp.depth"));
        n_degenerate = static_cast<int>(s.integer("p.exp.n_degenerate"));
        // PowerSchedule.binary: build k from floor(k/2) and ceil(k/2), sorted by k
        std::set<int> done{1};
        std::function<void(int)> build = [&](int k) {
            if (done.count(k)) return;
            build(k / 2);
            build(k - k / 2);
            steps.push_back({k, k / 2, k - k / 2});
            done.insert(k);
        };
        for (int k = 2; k <= degree; ++k) build(k);
        std::sort(steps.begin(), steps.end());
    }
    Act operator()(const Act& z) const {
        Act a{z.shape, vector<float>(z.numel())};
        vector<float> p(degree + 1);
        for (size_t i = 0; i < z.numel(); ++i) {
            const int h = static_cast<int>(i % H);
            p[1] = z.v[i] * inv_scales[h];
            for (const auto& s : steps) p[s[0]] = p[s[1]] * p[s[2]];
            float out = 0.0f + coeffs[static_cast<size_t>(h) * (degree + 1)];
            for (int k = 1; k <= degree; ++k) out = out + coeffs[static_cast<size_t>(h) * (degree + 1) + k] * p[k];
            a.v[i] = out;
        }
        return a;
    }
};

// 1/sqrt(v): kind 0 = norm_best.ChebInvSqrt (float64, clamp); kind 1 = allpoly PolyInvSqrt
struct InvSqrt {
    string name;
    int kind = 0, degree = 0, newton = 0;
    double a = 0, b = 0;
    bool clamp = true;
    vector<double> c64;
    vector<float> c32;
    size_t n_in = 0, n_below = 0, n_above = 0, n_out = 0;
    // banner numbers
    double worst_bits = 0, init_rel_err = 0, final_rel_err = 0;
    int depth_allpoly = 0, depth_ps = 0, depth = 0;

    InvSqrt(const Store& s, const string& p) : name(p) {
        kind = static_cast<int>(s.integer(p + ".kind"));
        a = s.scalar(p + ".a");
        b = s.scalar(p + ".b");
        newton = static_cast<int>(s.integer(p + ".newton"));
        degree = static_cast<int>(s.integer(p + ".degree"));
        if (kind == 0) {
            c64 = s.at(p + ".coeffs").data;
            clamp = s.scalar(p + ".clamp") != 0.0;
            worst_bits = s.scalar(p + ".worst_bits");
            depth_allpoly = static_cast<int>(s.integer(p + ".depth_allpoly"));
            depth_ps = static_cast<int>(s.integer(p + ".depth_ps"));
        } else {
            c32 = s.f32(p + ".coeffs");
            depth = static_cast<int>(s.integer(p + ".depth"));
            init_rel_err = s.scalar(p + ".init_rel_err_max");
            final_rel_err = s.scalar(p + ".final_rel_err");
        }
    }
    Act operator()(const Act& v) {
        Act y{v.shape, vector<float>(v.numel())};
        for (size_t i = 0; i < v.numel(); ++i) {
            ++n_in;
            if (kind == 0) {
                double vd = v.v[i];
                if (vd < a) ++n_below;
                if (vd > b) ++n_above;
                if (clamp) vd = std::min(std::max(vd, a), b);
                const double t = (2.0 * vd - (a + b)) / (b - a);
                double r = clenshaw<double>(c64.data(), static_cast<int>(c64.size()), t);
                for (int k = 0; k < newton; ++k) r = r * (3.0 - vd * r * r) / 2.0;
                y.v[i] = static_cast<float>(r);
            } else {
                const float vf = v.v[i];
                const float t = (2.0f * vf - static_cast<float>(a + b)) / static_cast<float>(b - a);
                if (std::fabs(t) > 1.0f) ++n_out;
                float r = clenshaw<float>(c32.data(), static_cast<int>(c32.size()), t);
                for (int k = 0; k < newton; ++k) r = r * (1.5f - 0.5f * vf * r * r);
                y.v[i] = r;
            }
        }
        return y;
    }
    string label() const {
        return kind == 1 ? "Chebyshev guess + Newton"
                         : string("Chebyshev series") + (clamp ? ", clamped to [a, b]" : "");
    }
    void print_outside() const {
        const double n = static_cast<double>(std::max<size_t>(n_in, 1));
        if (kind == 0)
            std::printf("      inputs outside [a, b]: below %.3e, above %.3e%s\n", n_below / n,
                        n_above / n, clamp ? "" : "  (NOT clamped: extrapolated)");
        else
            std::printf("      inputs outside the fitted interval: %.3e\n", n_out / n);
    }
};

// ---------------------------------------------------------------------------
// Linear algebra on (L, C) activations
// ---------------------------------------------------------------------------
// y[l, o] = sum_i x[l, i] * W[o, i]   (nn.Linear, no bias), double accumulation
static Act linear(const Act& x, const vector<float>& W, int64_t out_dim) {
    const int64_t in_dim = x.last(), L = static_cast<int64_t>(x.numel()) / in_dim;
    vector<int64_t> shape = x.shape;
    shape.back() = out_dim;
    Act y{shape, vector<float>(static_cast<size_t>(L * out_dim))};
    for (int64_t l = 0; l < L; ++l)
        for (int64_t o = 0; o < out_dim; ++o) {
            double s = 0.0;
            const float* xr = &x.v[l * in_dim];
            const float* wr = &W[o * in_dim];
            for (int64_t i = 0; i < in_dim; ++i) s += static_cast<double>(xr[i]) * wr[i];
            y.v[l * out_dim + o] = static_cast<float>(s);
        }
    return y;
}

// columns [c0, c0 + width) of an (..., C) activation
static Act cols(const Act& x, int64_t c0, int64_t width) {
    const int64_t C = x.last(), rows = static_cast<int64_t>(x.numel()) / C;
    vector<int64_t> shape = x.shape;
    shape.back() = width;
    Act y{shape, vector<float>(static_cast<size_t>(rows * width))};
    for (int64_t r = 0; r < rows; ++r)
        std::copy_n(&x.v[r * C + c0], width, &y.v[r * width]);
    return y;
}

// v = mean(x^2, last dim) + eps, shape (..., 1)
static Act mean_sq(const Act& x, float eps) {
    const int64_t C = x.last(), rows = static_cast<int64_t>(x.numel()) / C;
    vector<int64_t> shape = x.shape;
    shape.back() = 1;
    Act v{shape, vector<float>(static_cast<size_t>(rows))};
    for (int64_t r = 0; r < rows; ++r) {
        double s = 0.0;
        for (int64_t c = 0; c < C; ++c) {
            const float q = x.v[r * C + c] * x.v[r * C + c];
            s += q;
        }
        v.v[r] = static_cast<float>(s / C) + eps;
    }
    return v;
}

// out = x * r * w   (r per row, w per channel)
static Act scale_rows(const Act& x, const Act& r, const vector<float>& w) {
    const int64_t C = x.last();
    Act y{x.shape, vector<float>(x.numel())};
    for (size_t i = 0; i < x.numel(); ++i) y.v[i] = x.v[i] * r.v[i / C] * w[i % C];
    return y;
}

// ---------------------------------------------------------------------------
// main: the block, step for step as block_poly.py
// ---------------------------------------------------------------------------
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
    const bool have_exact = S.has("exact.block_in"), have_py = S.has("pyref.block_in");
    if (have_exact) std::printf("[ref] exact.* = block_exact.py's intermediates\n");
    if (have_py) std::printf("[ref] pyref.* = block_poly.py's intermediates (port check)\n");

    // ---- polynomials --------------------------------------------------------
    PerHeadExp P_exp(S);
    ChebChannel P_softplus(S, "p.softplus"), P_silu_conv(S, "p.silu_conv"), P_silu_norm(S, "p.silu_norm");
    InvSqrt P_inv_pre(S, "p.norm_pre"), P_inv_gated(S, "p.norm_gated");
    const bool newton_given = S.scalar("meta.invsqrt_newton_given") != 0.0;

    banner("POLYNOMIALS FITTED FOR BLOCK " + std::to_string(Lyr) +
           "  (levels from OpenFHE's degree->depth table)");
    std::printf("  exp        degree %d per head, P(0)=1 pinned        %d levels   (%d heads exactly 0)\n",
                P_exp.degree, P_exp.depth, P_exp.n_degenerate);
    std::printf("  softplus   Q(x)^2, Q degree %d per head         %d levels\n", P_softplus.degree, P_softplus.depth);
    std::printf("  silu_conv  degree %d per channel                %d levels\n", P_silu_conv.degree, P_silu_conv.depth);
    std::printf("  silu_norm  degree %d per channel                %d levels\n", P_silu_norm.degree, P_silu_norm.depth);
    for (const InvSqrt* m : {&P_inv_pre, &P_inv_gated}) {
        const string nm = m == &P_inv_pre ? "norm_pre" : "norm_gated";
        if (m->kind == 1) {
            std::printf("  %-10s 1/sqrt on v in [%.3e, %.3e] (ratio %.1e): guess degree %d + %d Newton  "
                        "%d levels  (guess rel err %.2e", nm.c_str(), m->a, m->b, m->b / m->a, m->degree,
                        m->newton, m->depth, m->init_rel_err);
            if (!newton_given) std::printf(", after Newton %.2e on a dense grid)\n", m->final_rel_err);
            else std::printf(")\n");
        } else {
            std::printf("  %-10s 1/sqrt on v in [%.3e, %.3e] (ratio %.1e): degree %d + %d Newton, %.1f bits "
                        "worst case  %d levels (norm_best's table: %d); +2 for v = mean(x^2) and x*r\n",
                        nm.c_str(), m->a, m->b, m->b / m->a, m->degree, m->newton, m->worst_bits,
                        m->depth_allpoly, m->depth_ps);
        }
    }

    std::map<string, Act> keep;                        // what --save writes
    double worst_port = 0.0;
    string worst_port_key;
    auto against = [&](const string& key, const Act& a) {
        keep[key] = a;
        if (have_exact && S.has("exact." + key))
            compare("vs block_exact.py (accumulated)", a, S.at("exact." + key));
        if (have_py && S.has("pyref." + key)) {
            Err e = compare("vs block_poly.py (port check)", a, S.at("pyref." + key));
            if (e.ok && e.rel_l2 > worst_port) { worst_port = e.rel_l2; worst_port_key = key; }
        }
    };
    auto exact_op = [&](const string& tag, const Act& a, const Act& ref) {
        Tensor t{ref.shape, vector<double>(ref.v.begin(), ref.v.end()), 0};
        compare(tag, a, t);
    };

    banner("BLOCK " + std::to_string(Lyr) + " -- POLYNOMIAL (C++)");
    // -- residual add (done by export_block.py: block_in = hidden + residual) ----
    Act x{S.at("block_in").shape, S.f32("block_in")};
    report("block input (residual stream)", x, n);
    against("block_in", x);

    // -- RMSNorm (norm_pre): polynomial 1/sqrt ------------------------------------
    const vector<float> w_norm_pre = S.f32("w.norm_pre");
    Act v = mean_sq(x, eps_pre);
    report("RMSNorm norm_pre | v = mean(x^2)+eps (input to 1/sqrt)", v, n);
    against("norm_pre.v", v);
    Act inv = P_inv_pre(v);
    report("RMSNorm norm_pre | POLY 1/sqrt(v)  (" + P_inv_pre.label() + ")", inv, n);
    {
        Act ex{v.shape, vector<float>(v.numel())};
        for (size_t i = 0; i < v.numel(); ++i) ex.v[i] = 1.0f / std::sqrt(v.v[i]);
        exact_op("vs exact 1/sqrt on same input", inv, ex);
    }
    against("norm_pre.inv_rms", inv);
    P_inv_pre.print_outside();
    Act h = scale_rows(x, inv, w_norm_pre);
    report("RMSNorm norm_pre | POLY output x*1/sqrt(v)*w", h, n);
    against("norm_pre.out", h);

    // -- in_proj, split [gate z | xBC | dt] ----------------------------------------
    Act zxbcdt = linear(h, S.f32("w.in_proj"), d_in_proj);
    Act gate = cols(zxbcdt, 0, d_ssm);
    Act xBC = cols(zxbcdt, d_ssm, conv_dim);
    Act dt_raw = cols(zxbcdt, d_ssm + conv_dim, H);

    // -- depthwise causal conv1d, then SiLU ------------------------------------------
    const vector<float> wc = S.f32("w.conv"), bc = S.f32("w.conv_bias");
    Act xBC_pre{xBC.shape, vector<float>(xBC.numel())};
    for (int64_t t = 0; t < L; ++t)
        for (int64_t c = 0; c < conv_dim; ++c) {
            float s = bc[c];
            for (int64_t k = 0; k < d_conv; ++k) {
                const int64_t src = t + k - (d_conv - 1);
                if (src >= 0) s += wc[c * d_conv + k] * xBC.v[src * conv_dim + c];
            }
            xBC_pre.v[t * conv_dim + c] = s;
        }
    report("SiLU silu_conv | input (conv1d output)", xBC_pre, n);
    against("silu_conv.in", xBC_pre);
    Act xBC_act = P_silu_conv(xBC_pre);
    report("SiLU silu_conv | POLY SiLU output (degree " + std::to_string(P_silu_conv.degree) + ")", xBC_act, n);
    {
        Act ex{xBC_pre.shape, vector<float>(xBC_pre.numel())};
        for (size_t i = 0; i < ex.numel(); ++i) ex.v[i] = xBC_pre.v[i] / (1.0f + std::exp(-xBC_pre.v[i]));
        exact_op("vs exact SiLU on same input", xBC_act, ex);
    }
    against("silu_conv.out", xBC_act);
    std::printf("      inputs outside the fitted interval: %.3e\n", P_silu_conv.frac_out());
    Act xs = cols(xBC_act, 0, d_ssm), Bm = cols(xBC_act, d_ssm, G * N), Cm = cols(xBC_act, d_ssm + G * N, G * N);

    // -- softplus as Q(x)^2 -------------------------------------------------------------
    const vector<float> dt_bias = S.f32("w.dt_bias");
    Act sp_in{dt_raw.shape, vector<float>(dt_raw.numel())};
    for (size_t i = 0; i < sp_in.numel(); ++i) sp_in.v[i] = dt_raw.v[i] + dt_bias[i % H];
    report("softplus | input dt_raw + dt_bias", sp_in, n);
    against("softplus.in", sp_in);
    Act dt = P_softplus(sp_in);
    report("softplus | POLY Delta = Q(x)^2 (Q degree " + std::to_string(P_softplus.degree) + ")", dt, n);
    {
        Act ex{sp_in.shape, vector<float>(sp_in.numel())};
        for (size_t i = 0; i < ex.numel(); ++i) {           // F.softplus, beta 1, threshold 20
            const float s = sp_in.v[i];
            ex.v[i] = s > 20.0f ? s : std::log1p(std::exp(s));
        }
        exact_op("vs exact softplus on same input", dt, ex);
    }
    against("softplus.out", dt);
    std::printf("      inputs outside the fitted interval: %.3e\n", P_softplus.frac_out());
    {
        size_t neg = 0;
        for (float d : dt.v) neg += d < 0.0f;
        std::printf("      frac(Delta<0)=%.3e  (0 by construction)\n", (double)neg / dt.numel());
    }

    // -- exponentials ---------------------------------------------------------------------
    const vector<float> A_log = S.f32("w.A_log");
    Act A{{1, H}, vector<float>(H)};
    for (int64_t k = 0; k < H; ++k) A.v[k] = -std::exp(A_log[k]);
    report("exp of weight | A = -exp(A_log)  (plaintext under FHE: kept exact)", A, n);
    Act z{dt.shape, vector<float>(dt.numel())};
    for (size_t i = 0; i < z.numel(); ++i) z.v[i] = A.v[i % H] * dt.v[i];
    report("exp gate | input z = A*Delta", z, n);
    against("exp.in", z);
    Act a = P_exp(z);
    report("exp gate | POLY a = P(z) (degree " + std::to_string(P_exp.degree) + ", per head)", a, n);
    {
        Act ex{z.shape, vector<float>(z.numel())};
        for (size_t i = 0; i < ex.numel(); ++i) ex.v[i] = std::exp(z.v[i]);
        exact_op("vs exact exp on same input", a, ex);
    }
    against("exp.out", a);
    {
        size_t out = 0, gt1 = 0, lt0 = 0;
        float amax = -INFINITY;
        for (size_t i = 0; i < z.numel(); ++i) {
            const int hh = static_cast<int>(i % H);
            out += (z.v[i] < P_exp.lo[hh]) || (z.v[i] > P_exp.hi[hh]);
            gt1 += a.v[i] > 1.0f;
            lt0 += a.v[i] < 0.0f;
            amax = std::max(amax, a.v[i]);
        }
        const double nz = static_cast<double>(z.numel());
        std::printf("      inputs outside the fitted interval: %.3e\n", out / nz);
        std::printf("      decay safety: frac(a>1)=%.3e  frac(a<0)=%.3e  max a=%.4f\n", gt1 / nz, lt0 / nz, amax);
    }

    // -- scan: h_t = a_t h_{t-1} + Delta_t x_t B_t^T ;  y_t = h_t C_t + D x_t ---------------
    const vector<float> D = S.f32("w.D");
    const int64_t rep = H / G;
    Act y{{1, L, d_ssm}, vector<float>(static_cast<size_t>(L * d_ssm))};
    vector<float> state(static_cast<size_t>(H * P * N), 0.0f);
    for (int64_t t = 0; t < L; ++t)
        for (int64_t hh = 0; hh < H; ++hh) {
            const int64_t g = hh / rep;
            const float at = a.v[t * H + hh], dtt = dt.v[t * H + hh];
            for (int64_t p = 0; p < P; ++p) {
                const float xv = xs.v[t * d_ssm + hh * P + p];
                float* st = &state[(hh * P + p) * N];
                double acc = 0.0;
                for (int64_t k = 0; k < N; ++k) {
                    const float dBx = (dtt * xv) * Bm.v[t * G * N + g * N + k];
                    st[k] = at * st[k] + dBx;
                    acc += static_cast<double>(st[k]) * Cm.v[t * G * N + g * N + k];
                }
                y.v[t * d_ssm + hh * P + p] = static_cast<float>(acc) + D[hh] * xv;
            }
        }
    report("scan | y (output of the recurrence)", y, n);
    against("scan.y", y);

    // -- gated RMSNorm: SiLU then 1/sqrt ----------------------------------------------------
    report("SiLU silu_norm | input (gate z)", gate, n);
    against("silu_norm.in", gate);
    Act g = P_silu_norm(gate);
    report("SiLU silu_norm | POLY SiLU output (degree " + std::to_string(P_silu_norm.degree) + ")", g, n);
    {
        Act ex{gate.shape, vector<float>(gate.numel())};
        for (size_t i = 0; i < ex.numel(); ++i) ex.v[i] = gate.v[i] / (1.0f + std::exp(-gate.v[i]));
        exact_op("vs exact SiLU on same input", g, ex);
    }
    against("silu_norm.out", g);
    std::printf("      inputs outside the fitted interval: %.3e\n", P_silu_norm.frac_out());
    Act u{y.shape, vector<float>(y.numel())};
    for (size_t i = 0; i < u.numel(); ++i) u.v[i] = y.v[i] * g.v[i];
    Act v2 = mean_sq(u, eps_gated);
    report("RMSNorm norm_gated | v = mean((y*silu(z))^2)+eps (input to 1/sqrt)", v2, n);
    against("norm_gated.v", v2);
    Act inv2 = P_inv_gated(v2);
    report("RMSNorm norm_gated | POLY 1/sqrt(v)  (" + P_inv_gated.label() + ")", inv2, n);
    {
        Act ex{v2.shape, vector<float>(v2.numel())};
        for (size_t i = 0; i < v2.numel(); ++i) ex.v[i] = 1.0f / std::sqrt(v2.v[i]);
        exact_op("vs exact 1/sqrt on same input", inv2, ex);
    }
    against("norm_gated.inv_rms", inv2);
    P_inv_gated.print_outside();
    Act o = scale_rows(u, inv2, S.f32("w.norm_gated"));
    report("RMSNorm norm_gated | POLY output", o, n);
    against("norm_gated.out", o);

    // -- out_proj ---------------------------------------------------------------------------
    Act out = linear(o, S.f32("w.out_proj"), d_model);
    report("BLOCK OUTPUT | mixer output (hidden passed to the next block)", out, n);
    against("block_out", out);
    Act res_out{out.shape, vector<float>(out.numel())};
    for (size_t i = 0; i < out.numel(); ++i) res_out.v[i] = x.v[i] + out.v[i];
    report("BLOCK OUTPUT | residual + hidden (next block's residual stream)", res_out, n);
    if (have_exact) {
        const Tensor& r = S.at("exact.residual_out");
        const Tensor& b = S.at("exact.block_out");
        Tensor sum{r.shape, vector<double>(r.numel()), 0};
        for (size_t i = 0; i < r.numel(); ++i)
            sum.data[i] = static_cast<float>(static_cast<float>(r.data[i]) + static_cast<float>(b.data[i]));
        compare("residual + hidden vs block_exact.py", res_out, sum);
    }
    keep["residual_out"] = x;

    if (have_py)
        std::printf("\n[port check] largest rel L2 vs block_poly.py: %.3e (at %s)\n", worst_port,
                    worst_port_key.c_str());
    if (save_path.empty()) {
        const string dir = path.substr(0, path.find_last_of('/') + 1);
        save_path = dir + "cpp_poly_layer" + std::to_string(Lyr) + ".bin";
    }
    save(save_path, keep);
    std::printf("[saved] every intermediate -> %s  (read with export_block.read_bin)\n", save_path.c_str());
    return 0;
}

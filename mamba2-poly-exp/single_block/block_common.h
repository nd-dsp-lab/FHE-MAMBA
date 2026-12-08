// block_common.h -- shared by block_exact.cpp and block_poly.cpp: the SBLK1 file
// format (export_block.py), the print helpers (common.py's report / compare /
// banner), and the block's polynomial-free operations: linear layers, RMSNorm's
// mean of squares, the causal conv1d and the sequential scan.
//
// Numerics: activations float32 like the Python; sums (matmuls, means, the scan's
// read-out) accumulate in double. Build with -ffp-contract=off (see block_poly.cpp).
#pragma once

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

static inline std::map<string, Tensor> load(const string& path) {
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

static inline void save(const string& path, const std::map<string, Act>& acts) {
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
static inline string shape_str(const vector<int64_t>& s) {
    string out = "(";
    for (size_t i = 0; i < s.size(); ++i) out += (i ? ", " : "") + std::to_string(s[i]);
    return out + (s.size() == 1 ? ",)" : ")");
}

static inline void report(const string& tag, const Act& a, int n_show) {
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

static inline Err compare(const string& tag, const Act& a, const Tensor& ref) {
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

static inline void banner(const string& text) {
    const string bar(88, '=');
    std::printf("\n%s\n%s\n%s\n", bar.c_str(), text.c_str(), bar.c_str());
}

// ---------------------------------------------------------------------------
// Linear algebra on (L, C) activations
// ---------------------------------------------------------------------------
// y[l, o] = sum_i x[l, i] * W[o, i]   (nn.Linear, no bias), double accumulation
static inline Act linear(const Act& x, const vector<float>& W, int64_t out_dim) {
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
static inline Act cols(const Act& x, int64_t c0, int64_t width) {
    const int64_t C = x.last(), rows = static_cast<int64_t>(x.numel()) / C;
    vector<int64_t> shape = x.shape;
    shape.back() = width;
    Act y{shape, vector<float>(static_cast<size_t>(rows * width))};
    for (int64_t r = 0; r < rows; ++r)
        std::copy_n(&x.v[r * C + c0], width, &y.v[r * width]);
    return y;
}

// v = mean(x^2, last dim) + eps, shape (..., 1)
static inline Act mean_sq(const Act& x, float eps) {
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
static inline Act scale_rows(const Act& x, const Act& r, const vector<float>& w) {
    const int64_t C = x.last();
    Act y{x.shape, vector<float>(x.numel())};
    for (size_t i = 0; i < x.numel(); ++i) y.v[i] = x.v[i] * r.v[i / C] * w[i % C];
    return y;
}

// ---------------------------------------------------------------------------
// The two block operations both programs share
// ---------------------------------------------------------------------------
// depthwise causal conv1d WITHOUT its activation (nn_ref.causal_conv1d_preact_ref):
// out[t, c] = bias[c] + sum_k w[c, k] * x[t + k - (d_conv - 1), c], zero before t = 0
static inline Act causal_conv(const Act& xBC, const vector<float>& wc, const vector<float>& bc, int64_t d_conv) {
    const int64_t conv_dim = xBC.last(), L = static_cast<int64_t>(xBC.numel()) / conv_dim;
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
    return xBC_pre;
}

// common.sequential_scan: h_t = a_t h_{t-1} + Delta_t x_t B_t^T ;  y_t = h_t C_t + D x_t
// x (1, L, H*P), dt and a (1, L, H), Bm and Cm (1, L, G*N). Returns y (1, L, H*P);
// the final state (1, H, P, N) goes to *final_state if given. No exp inside.
static inline Act sequential_scan(const Act& xs, const Act& dt, const Act& a, const Act& Bm, const Act& Cm,
                           const vector<float>& D, int64_t H, int64_t P, int64_t N, int64_t G,
                           Act* final_state = nullptr) {
    const int64_t d_ssm = H * P, L = static_cast<int64_t>(xs.numel()) / d_ssm, rep = H / G;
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
    if (final_state) *final_state = Act{{1, H, P, N}, state};
    return y;
}

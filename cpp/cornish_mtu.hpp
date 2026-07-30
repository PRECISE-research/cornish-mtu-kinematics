// cornish_mtu.hpp -- musculotendon length + moment arm, one pose at a time.
//
// A header-only evaluator for weights trained by the Python package and written with
// `cornish-mtu-export-cpp`. It exists for real-time use -- biofeedback, wearables, a
// control loop -- where the Python stack's per-call overhead, not its arithmetic, is
// the problem, and where a multi-hundred-megabyte torch runtime is not an option.
//
// Measured on one core, rajagopal2016 (80 muscles, 10 groups, width 128 x depth 2),
// length and moment arm together:
//
//     Python, grouped torch                 2.215 ms
//     Python, fused + torch.compile         0.210 ms
//     this header, no Eigen                 0.124 ms
//     this header, with Eigen               0.089 ms   <-- and p99 0.13 ms
//
// USAGE
//
//     #include "cornish_mtu.hpp"
//     cornish_mtu::Model model("rajagopal2016.cmtu");
//     std::vector<float> q(model.n_coordinates(), 0.0f);
//     model.evaluate(q.data());                    // scales default to 1.0
//     const float* lmt  = model.length();          // n_muscles
//     const float* arms = model.moment_arms();     // n_muscles x n_coordinates, row-major
//
// `evaluate` allocates nothing: every buffer is sized once when the file is loaded.
//
// EIGEN
//
// Eigen is header-only and is used when available -- roughly 1.4x faster than the
// fallback, with a tighter p99, which is what matters in a control loop. Define
// CORNISH_MTU_NO_EIGEN to build with no dependencies at all; the fallback is plain
// loops and produces identical results.
//
//     g++ -O3 -march=native -I/path/to/eigen -I cpp/ main.cpp
//     g++ -O3 -march=native -DCORNISH_MTU_NO_EIGEN -I cpp/ main.cpp
//
// A note for anyone tempted to hand-roll the maths: the first version of the fallback
// here was **13x slower than PyTorch** at width 256, purely because its inner loops
// strided the weight matrix instead of walking it contiguously. C++ is not fast by
// default at these sizes; the layout is the whole game.

#ifndef CORNISH_MTU_HPP
#define CORNISH_MTU_HPP

#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#ifndef CORNISH_MTU_NO_EIGEN
#include <Eigen/Dense>
#endif

namespace cornish_mtu {

enum Activation { SILU = 0, GELU = 1, TANH = 2 };

namespace detail {

inline float activate(float z, int kind) {
    if (kind == SILU) return z / (1.0f + std::exp(-z));
    if (kind == TANH) return std::tanh(z);
    return 0.5f * z * (1.0f + std::erf(z * 0.70710678f));
}

inline float activate_grad(float z, int kind) {
    if (kind == SILU) {
        const float s = 1.0f / (1.0f + std::exp(-z));
        return s * (1.0f + z * (1.0f - s));
    }
    if (kind == TANH) {
        const float t = std::tanh(z);
        return 1.0f - t * t;
    }
    const float cdf = 0.5f * (1.0f + std::erf(z * 0.70710678f));
    return cdf + z * std::exp(-0.5f * z * z) * 0.39894228f;
}

}  // namespace detail

/// One muscle group: its own small network over the coordinates its muscles span.
struct Group {
    std::vector<int32_t> coordinates, muscles;   ///< indices into the global vectors
    std::vector<float> input_mean, input_std, length_mean, length_std;
    std::vector<std::vector<float>> weights, biases;   ///< trunk, row-major (out, in)
    std::vector<float> head_w, head_b;
    int in = 0, m = 0;

    // Scratch, sized once at load: `evaluate` must not allocate.
    mutable std::vector<float> x, z, h, zprev, lmt, jac, jac2, dact;
};

class Model {
  public:
    explicit Model(const std::string& path) { load(path); }

    int n_coordinates() const { return n_coordinates_; }
    int n_muscles() const { return n_muscles_; }
    int n_scales() const { return n_scales_; }
    int width() const { return width_; }
    int depth() const { return depth_; }

    /// Musculotendon length, metres, indexed as the Python `muscle_names` order.
    const float* length() const { return length_.data(); }
    /// Moment arm r = -dl/dq, row-major (n_muscles, n_coordinates). Pairs a muscle does
    /// not span are exactly zero.
    const float* moment_arms() const { return arms_.data(); }

    /// Evaluate one pose. `q` has n_coordinates entries; `scales` has n_scales, or
    /// nullptr for an unscaled model. Allocation-free.
    void evaluate(const float* q, const float* scales = nullptr) {
        std::fill(arms_.begin(), arms_.end(), 0.0f);
        for (const Group& g : groups_) evaluate_group(g, q, scales);
    }

  private:
    int n_coordinates_ = 0, n_muscles_ = 0, n_scales_ = 0, width_ = 0, depth_ = 0;
    int activation_ = SILU;
    std::vector<Group> groups_;
    std::vector<float> length_, arms_;

    // -- loading ---------------------------------------------------------

    struct Reader {
        std::ifstream in;
        explicit Reader(const std::string& p) : in(p, std::ios::binary) {
            if (!in) throw std::runtime_error("cornish_mtu: cannot open " + p);
        }
        int32_t i32() {
            int32_t v = 0;
            in.read(reinterpret_cast<char*>(&v), 4);
            if (!in) throw std::runtime_error("cornish_mtu: file ended early");
            return v;
        }
        std::vector<int32_t> i32s(size_t n) {
            std::vector<int32_t> v(n);
            if (n) in.read(reinterpret_cast<char*>(v.data()),
                           static_cast<std::streamsize>(n * 4));
            if (!in) throw std::runtime_error("cornish_mtu: file ended early");
            return v;
        }
        std::vector<float> f32s(size_t n) {
            std::vector<float> v(n);
            if (n) in.read(reinterpret_cast<char*>(v.data()),
                           static_cast<std::streamsize>(n * 4));
            if (!in) throw std::runtime_error("cornish_mtu: file ended early");
            return v;
        }
    };

    void load(const std::string& path) {
        Reader r(path);
        char magic[8] = {0};
        r.in.read(magic, 8);
        if (std::memcmp(magic, "CMTUW\0\0\0", 8) != 0)
            throw std::runtime_error("cornish_mtu: " + path + " is not a .cmtu file");
        const int32_t version = r.i32();
        if (version != 1)
            throw std::runtime_error("cornish_mtu: unsupported format version "
                                     + std::to_string(version));

        n_coordinates_ = r.i32();
        n_muscles_ = r.i32();
        n_scales_ = r.i32();
        const int32_t n_groups = r.i32();
        activation_ = r.i32();
        width_ = r.i32();
        depth_ = r.i32();

        groups_.resize(static_cast<size_t>(n_groups));
        for (Group& g : groups_) {
            const int32_t k = r.i32();
            g.m = r.i32();
            g.in = k + n_scales_;
            g.coordinates = r.i32s(static_cast<size_t>(k));
            g.muscles = r.i32s(static_cast<size_t>(g.m));
            g.input_mean = r.f32s(static_cast<size_t>(g.in));
            g.input_std = r.f32s(static_cast<size_t>(g.in));
            g.length_mean = r.f32s(static_cast<size_t>(g.m));
            g.length_std = r.f32s(static_cast<size_t>(g.m));

            for (int layer = 0; layer < depth_; ++layer) {
                const size_t cols = layer == 0 ? static_cast<size_t>(g.in)
                                               : static_cast<size_t>(width_);
                g.weights.push_back(r.f32s(static_cast<size_t>(width_) * cols));
                g.biases.push_back(r.f32s(static_cast<size_t>(width_)));
            }
            g.head_w = r.f32s(static_cast<size_t>(g.m) * static_cast<size_t>(width_));
            g.head_b = r.f32s(static_cast<size_t>(g.m));

            g.x.resize(static_cast<size_t>(g.in));
            g.z.resize(static_cast<size_t>(width_));
            g.h.resize(static_cast<size_t>(width_));
            g.zprev.resize(static_cast<size_t>(width_) * static_cast<size_t>(depth_));
            g.lmt.resize(static_cast<size_t>(g.m));
            g.jac.resize(static_cast<size_t>(g.m) * static_cast<size_t>(width_));
            g.jac2.resize(static_cast<size_t>(g.m) * static_cast<size_t>(width_));
            g.dact.resize(static_cast<size_t>(width_));
        }
        // Trailing bytes mean the reader and writer disagree about the layout, which
        // would otherwise show up as plausible numbers from misaligned weights.
        r.in.peek();
        if (!r.in.eof())
            throw std::runtime_error("cornish_mtu: " + path + " has trailing data; "
                                     "writer and reader disagree on the layout");

        length_.assign(static_cast<size_t>(n_muscles_), 0.0f);
        arms_.assign(static_cast<size_t>(n_muscles_) *
                     static_cast<size_t>(n_coordinates_), 0.0f);
    }

    // -- evaluation ------------------------------------------------------

    void evaluate_group(const Group& g, const float* q, const float* scales) {
        const int k = static_cast<int>(g.coordinates.size());
        for (int i = 0; i < k; ++i) g.x[i] = q[g.coordinates[i]];
        for (int i = 0; i < n_scales_; ++i)
            g.x[k + i] = scales ? scales[i] : 1.0f;
        for (int i = 0; i < g.in; ++i)
            g.x[i] = (g.x[i] - g.input_mean[i]) / g.input_std[i];

#ifndef CORNISH_MTU_NO_EIGEN
        using RowMat = Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
        using Vec = Eigen::VectorXf;
        Eigen::Map<const Vec> x(g.x.data(), g.in);
        Eigen::Map<Vec> z(g.z.data(), width_), h(g.h.data(), width_);

        for (int layer = 0; layer < depth_; ++layer) {
            const int cols = layer == 0 ? g.in : width_;
            Eigen::Map<const RowMat> W(g.weights[layer].data(), width_, cols);
            Eigen::Map<const Vec> b(g.biases[layer].data(), width_);
            if (layer == 0) z.noalias() = W * x;
            else            z.noalias() = W * h;
            z += b;
            std::copy(g.z.begin(), g.z.end(),
                      g.zprev.begin() + static_cast<size_t>(layer) * width_);
            for (int j = 0; j < width_; ++j) g.h[j] = detail::activate(g.z[j], activation_);
        }

        Eigen::Map<const RowMat> Wh(g.head_w.data(), g.m, width_);
        Eigen::Map<Vec> lmt(g.lmt.data(), g.m);
        Eigen::Map<const Vec> bh(g.head_b.data(), g.m);
        lmt.noalias() = Wh * h;
        lmt += bh;
        for (int r = 0; r < g.m; ++r)
            g.lmt[r] = g.lmt[r] * g.length_std[r] + g.length_mean[r];

        // Closed-form Jacobian, accumulated backwards: the same chain rule autograd
        // applies, written out. Seed carries the output de-normalisation.
        Eigen::Map<RowMat> J(g.jac.data(), g.m, width_);
        Eigen::Map<RowMat> J2(g.jac2.data(), g.m, width_);
        const float* z_last = g.zprev.data() + static_cast<size_t>(depth_ - 1) * width_;
        for (int c = 0; c < width_; ++c)
            g.dact[c] = detail::activate_grad(z_last[c], activation_);
        for (int r = 0; r < g.m; ++r)
            for (int c = 0; c < width_; ++c)
                g.jac[static_cast<size_t>(r) * width_ + c] =
                    g.length_std[r] * g.head_w[static_cast<size_t>(r) * width_ + c]
                    * g.dact[c];

        for (int layer = depth_ - 1; layer >= 0; --layer) {
            const int cols = layer == 0 ? g.in : width_;
            Eigen::Map<const RowMat> W(g.weights[layer].data(), width_, cols);
            if (layer == 0) {
                Eigen::Map<RowMat> out(g.jac2.data(), g.m, g.in);
                out.noalias() = J * W;
                for (int r = 0; r < g.m; ++r) {
                    const int muscle = g.muscles[r];
                    for (int c = 0; c < k; ++c)
                        arms_[static_cast<size_t>(muscle) * n_coordinates_
                              + g.coordinates[c]] =
                            -g.jac2[static_cast<size_t>(r) * g.in + c] / g.input_std[c];
                }
            } else {
                J2.noalias() = J * W;
                const float* zp = g.zprev.data() + static_cast<size_t>(layer - 1) * width_;
                for (int c = 0; c < width_; ++c)
                    g.dact[c] = detail::activate_grad(zp[c], activation_);
                for (int r = 0; r < g.m; ++r)
                    for (int c = 0; c < width_; ++c)
                        g.jac[static_cast<size_t>(r) * width_ + c] =
                            g.jac2[static_cast<size_t>(r) * width_ + c] * g.dact[c];
            }
        }
#else
        // Dependency-free fallback. Identical results, ~1.4x slower. Every inner loop
        // walks contiguous memory -- see the header comment about layout.
        const float* src = g.x.data();
        for (int layer = 0; layer < depth_; ++layer) {
            const int cols = layer == 0 ? g.in : width_;
            const float* W = g.weights[layer].data();
            // z FIRST, h second. Writing h[j] inside this loop aliases `src`, which
            // points at h for every layer after the first: entries below j would be
            // read back already-activated. Wrong by 81 mm and perfectly smooth.
            for (int j = 0; j < width_; ++j) {
                const float* row = W + static_cast<size_t>(j) * cols;
                float a = g.biases[layer][j];
                for (int i = 0; i < cols; ++i) a += row[i] * src[i];
                g.z[j] = a;
                g.zprev[static_cast<size_t>(layer) * width_ + j] = a;
            }
            for (int j = 0; j < width_; ++j)
                g.h[j] = detail::activate(g.z[j], activation_);
            src = g.h.data();
        }
        for (int r = 0; r < g.m; ++r) {
            const float* row = g.head_w.data() + static_cast<size_t>(r) * width_;
            float a = g.head_b[r];
            for (int i = 0; i < width_; ++i) a += row[i] * g.h[i];
            g.lmt[r] = a * g.length_std[r] + g.length_mean[r];
        }
        const float* z_last = g.zprev.data() + static_cast<size_t>(depth_ - 1) * width_;
        for (int c = 0; c < width_; ++c)
            g.dact[c] = detail::activate_grad(z_last[c], activation_);
        for (int r = 0; r < g.m; ++r)
            for (int c = 0; c < width_; ++c)
                g.jac[static_cast<size_t>(r) * width_ + c] =
                    g.length_std[r] * g.head_w[static_cast<size_t>(r) * width_ + c]
                    * g.dact[c];

        for (int layer = depth_ - 1; layer >= 0; --layer) {
            const int cols = layer == 0 ? g.in : width_;
            const float* W = g.weights[layer].data();
            for (int r = 0; r < g.m; ++r) {
                const float* Jr = g.jac.data() + static_cast<size_t>(r) * width_;
                float* out = g.jac2.data() + static_cast<size_t>(r) * cols;
                for (int c = 0; c < cols; ++c) out[c] = 0.0f;
                // Accumulate along i so BOTH the weight row and the output are walked
                // contiguously. The natural c-then-i order strides the weight matrix by
                // `cols` and is what made an earlier hand-rolled kernel 13x slower than
                // a BLAS call at width 256.
                for (int i = 0; i < width_; ++i) {
                    const float jri = Jr[i];
                    const float* Wi = W + static_cast<size_t>(i) * cols;
                    for (int c = 0; c < cols; ++c) out[c] += jri * Wi[c];
                }
            }
            if (layer == 0) {
                for (int r = 0; r < g.m; ++r) {
                    const int muscle = g.muscles[r];
                    for (int c = 0; c < k; ++c)
                        arms_[static_cast<size_t>(muscle) * n_coordinates_
                              + g.coordinates[c]] =
                            -g.jac2[static_cast<size_t>(r) * g.in + c] / g.input_std[c];
                }
            } else {
                const float* zp = g.zprev.data() + static_cast<size_t>(layer - 1) * width_;
                for (int c = 0; c < width_; ++c)
                    g.dact[c] = detail::activate_grad(zp[c], activation_);
                for (int r = 0; r < g.m; ++r)
                    for (int c = 0; c < width_; ++c)
                        g.jac[static_cast<size_t>(r) * width_ + c] =
                            g.jac2[static_cast<size_t>(r) * width_ + c] * g.dact[c];
            }
        }
#endif
        for (int r = 0; r < g.m; ++r) length_[g.muscles[r]] = g.lmt[r];
    }
};

}  // namespace cornish_mtu

#endif  // CORNISH_MTU_HPP

// cornish_mtu.hpp - musculotendon length and moment arm, one pose at a time.
//
// Header-only evaluator for weights trained by the Python package and written with
// `cornish-mtu-export-cpp`. Intended for closed-loop use (biofeedback, wearables, a
// control thread) where per-call overhead dominates and a torch runtime is not an
// option.
//
// Measured on one core, rajagopal2016 (80 muscles), length and moment arm together,
// MEAN of 20000 frames. Each row is the same network as the column it sits in. These
// figures come from models/rajagopal2016/card.json and are checked against it by
// tests/test_docs_numbers.py, because the numbers here went stale once already: they
// predated the per-axis pelvis retrain, which changed the input width:
//
//     ms per frame                   256x2      128x2       64x2
//     Python, MtuModel.kinematics    2.22        -           -
//     Python, RealtimeEvaluator      0.610       0.322       0.228
//     this header, no Eigen          0.882       0.231       0.079
//     this header, with Eigen        0.316       0.094       0.033
//
// Usage:
//
//     #include "cornish_mtu.hpp"
//
//     cornish_mtu::Model model{"rajagopal2016.cmtu"};
//     std::vector<float> q(model.coordinate_count(), 0.0f);
//
//     model.evaluate(q);                       // scales default to 1.0
//     std::span<const float> lmt  = model.length();
//     std::span<const float> arms = model.moment_arms();  // row-major, muscles x coords
//
// `evaluate` performs no allocation: buffers are sized when the file loads.
//
// The line of action is a separate network in a separate file (`.loa.cmtu`), evaluated
// by `LineOfActionModel`: one 3-vector per (muscle, body) pair, the force per unit
// tension each muscle applies to each body it loads, in that body's frame.
//
//     cornish_mtu::LineOfActionModel loa{"rajagopal2016.loa.cmtu"};
//     loa.evaluate(q);
//     std::span<const float> pull = loa.line_of_action();  // row-major, pairs x 3
//     std::span<const float> across = loa.line_of_action_by_joint();  // crossings x 3
//
// `line_of_action_by_joint` (format 3) gives, for each (muscle, joint) crossing, the net
// force the muscle's path applies to everything below the joint, in the joint's child
// frame: a joint's contact force is minus the sum of each crossing muscle's force times it.
//
// Requires C++20 for std::span. Eigen is used when available and is worth ~2.5x plus a
// tighter p99; define CORNISH_MTU_NO_EIGEN to build with no dependencies:
//
//     g++ -std=c++20 -O3 -march=native -I<eigen> -Icpp/ main.cpp
//     g++ -std=c++20 -O3 -march=native -DCORNISH_MTU_NO_EIGEN -Icpp/ main.cpp
//
// A note for anyone tempted to hand-roll the arithmetic: a prototype of this kernel whose
// inner loops strided the weight matrix, rather than walking it contiguously, measured
// 5.04 ms at width 256 against 0.44 ms for the same arithmetic with the layout fixed:
// 11x, from memory access alone. Layout is the whole game at these sizes.

#ifndef CORNISH_MTU_HPP
#define CORNISH_MTU_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#ifndef CORNISH_MTU_NO_EIGEN
#include <Eigen/Dense>
#endif

namespace cornish_mtu {

enum class Activation : std::int32_t { silu = 0, gelu = 1, tanh = 2 };

namespace detail {

inline constexpr float inv_sqrt2 = 0.7071067811865476f;
inline constexpr float inv_sqrt2pi = 0.3989422804014327f;

[[nodiscard]] inline float activate(float z, Activation kind) noexcept {
    switch (kind) {
        case Activation::silu: return z / (1.0f + std::exp(-z));
        case Activation::tanh: return std::tanh(z);
        case Activation::gelu: return 0.5f * z * (1.0f + std::erf(z * inv_sqrt2));
    }
    return z;
}

[[nodiscard]] inline float activate_grad(float z, Activation kind) noexcept {
    switch (kind) {
        case Activation::silu: {
            const float s = 1.0f / (1.0f + std::exp(-z));
            return s * (1.0f + z * (1.0f - s));
        }
        case Activation::tanh: {
            const float t = std::tanh(z);
            return 1.0f - t * t;
        }
        case Activation::gelu: {
            const float cdf = 0.5f * (1.0f + std::erf(z * inv_sqrt2));
            return cdf + z * std::exp(-0.5f * z * z) * inv_sqrt2pi;
        }
    }
    return 1.0f;
}

/// One muscle group: its own network over the coordinates its muscles span.
struct Group {
    std::vector<std::int32_t> coordinates;  ///< indices into the global coordinate vector
    std::vector<std::int32_t> muscles;      ///< indices into the global muscle vector
    std::vector<float> input_mean, input_std, length_mean, length_std;
    std::vector<std::vector<float>> weights, biases;  ///< trunk, row-major (out, in)
    std::vector<float> head_weight, head_bias;
    std::size_t inputs = 0, muscle_count = 0;

    // Scratch, sized once at load so evaluation allocates nothing. Deliberately not
    // `mutable`: evaluating writes to a group, and hiding that behind a const reference
    // is the misuse `mutable` exists to enable.
    std::vector<float> x, z, h, pre, length, jac, jac_next, dact;
};

/// One line-of-action group. No Jacobian scratch: unlike length, a direction is not
/// differentiated to produce anything else here, it IS the output, so there is nothing
/// for this evaluator to backpropagate through.
struct LoaGroup {
    std::vector<std::int32_t> coordinates;
    /// Output indices: pairs (one per muscle in format 1), and in format 3 learned
    /// crossings at n_pairs + c.
    std::vector<std::int32_t> outputs;
    std::vector<std::uint8_t> unit;     ///< per output: L2-normalise it
    std::vector<float> input_mean, input_std;
    std::vector<std::vector<float>> weights, biases;
    std::vector<float> head_weight, head_bias;  ///< head is (output_count * 3, width)
    std::size_t inputs = 0, output_count = 0;

    std::vector<float> x, z, h, direction;  ///< direction: output_count * 3, pre-normalise
};

/// Shared by `Model` and `LineOfActionModel`: both files are read the same way, just
/// against different layouts after the header.
class Reader {
  public:
    explicit Reader(const std::string& path) : in_{path, std::ios::binary} {
        if (!in_) throw std::runtime_error("cornish_mtu: cannot open " + path);
    }

    [[nodiscard]] std::int32_t i32() {
        std::int32_t value = 0;
        read(&value, sizeof(value));
        return value;
    }

    [[nodiscard]] std::vector<std::int32_t> i32s(std::size_t n) {
        std::vector<std::int32_t> values(n);
        read(values.data(), n * sizeof(std::int32_t));
        return values;
    }

    [[nodiscard]] std::vector<float> f32s(std::size_t n) {
        std::vector<float> values(n);
        read(values.data(), n * sizeof(float));
        return values;
    }

    [[nodiscard]] bool at_end() {
        in_.peek();
        return in_.eof();
    }

    void read_into(std::span<char> into) { read(into.data(), into.size()); }

  private:
    void read(void* into, std::size_t bytes) {
        if (bytes == 0) return;
        in_.read(static_cast<char*>(into), static_cast<std::streamsize>(bytes));
        if (!in_) throw std::runtime_error("cornish_mtu: file ended early");
    }

    std::ifstream in_;
};

}  // namespace detail

/// A loaded surrogate. Evaluates one pose into internal buffers.
class Model {
  public:
    explicit Model(std::string_view path) { load(std::string{path}); }

    [[nodiscard]] std::size_t coordinate_count() const noexcept { return n_coordinates_; }
    [[nodiscard]] std::size_t muscle_count() const noexcept { return n_muscles_; }
    [[nodiscard]] std::size_t scale_count() const noexcept { return n_scales_; }
    [[nodiscard]] std::size_t width() const noexcept { return width_; }
    [[nodiscard]] std::size_t depth() const noexcept { return depth_; }

    /// Musculotendon length in metres, in the Python `muscle_names` order.
    [[nodiscard]] std::span<const float> length() const noexcept { return length_; }

    /// Moment arm r = -dl/dq, row-major (muscles, coordinates). Pairs a muscle does not
    /// span are exactly zero.
    [[nodiscard]] std::span<const float> moment_arms() const noexcept { return arms_; }

    /// Moment arm of one muscle about one coordinate, bounds-checked.
    [[nodiscard]] float moment_arm(std::size_t muscle, std::size_t coordinate) const {
        if (muscle >= n_muscles_ || coordinate >= n_coordinates_)
            throw std::out_of_range("cornish_mtu: moment_arm index out of range");
        return arms_[muscle * n_coordinates_ + coordinate];
    }

    /// Evaluate one pose. `scales` may be empty, meaning an unscaled model.
    /// Allocation-free; throws only when an input is the wrong length.
    void evaluate(std::span<const float> q, std::span<const float> scales = {}) {
        if (q.size() != n_coordinates_)
            throw std::invalid_argument("cornish_mtu: expected " +
                                        std::to_string(n_coordinates_) +
                                        " coordinates, got " + std::to_string(q.size()));
        if (!scales.empty() && scales.size() != n_scales_)
            throw std::invalid_argument("cornish_mtu: expected " +
                                        std::to_string(n_scales_) +
                                        " scale factors, got " +
                                        std::to_string(scales.size()));

        std::fill(arms_.begin(), arms_.end(), 0.0f);
        for (detail::Group& group : groups_) evaluate_group(group, q, scales);
    }

  private:
    std::size_t n_coordinates_ = 0, n_muscles_ = 0, n_scales_ = 0, width_ = 0, depth_ = 0;
    Activation activation_ = Activation::silu;
    std::vector<detail::Group> groups_;
    std::vector<float> length_, arms_;

    // -- loading -----------------------------------------------------------

    void load(const std::string& path) {
        detail::Reader reader{path};
        std::array<char, 8> magic{};
        reader.read_into(magic);
        if (std::memcmp(magic.data(), "CMTUW\0\0\0", magic.size()) != 0)
            throw std::runtime_error("cornish_mtu: " + path + " is not a .cmtu file");
        if (const std::int32_t version = reader.i32(); version != 1)
            throw std::runtime_error("cornish_mtu: unsupported format version " +
                                     std::to_string(version));

        n_coordinates_ = static_cast<std::size_t>(reader.i32());
        n_muscles_ = static_cast<std::size_t>(reader.i32());
        n_scales_ = static_cast<std::size_t>(reader.i32());
        const auto n_groups = static_cast<std::size_t>(reader.i32());
        activation_ = static_cast<Activation>(reader.i32());
        width_ = static_cast<std::size_t>(reader.i32());
        depth_ = static_cast<std::size_t>(reader.i32());

        groups_.resize(n_groups);
        for (detail::Group& group : groups_) {
            const auto k = static_cast<std::size_t>(reader.i32());
            group.muscle_count = static_cast<std::size_t>(reader.i32());
            group.inputs = k + n_scales_;

            group.coordinates = reader.i32s(k);
            group.muscles = reader.i32s(group.muscle_count);
            group.input_mean = reader.f32s(group.inputs);
            group.input_std = reader.f32s(group.inputs);
            group.length_mean = reader.f32s(group.muscle_count);
            group.length_std = reader.f32s(group.muscle_count);

            for (std::size_t layer = 0; layer < depth_; ++layer) {
                const std::size_t cols = layer == 0 ? group.inputs : width_;
                group.weights.push_back(reader.f32s(width_ * cols));
                group.biases.push_back(reader.f32s(width_));
            }
            group.head_weight = reader.f32s(group.muscle_count * width_);
            group.head_bias = reader.f32s(group.muscle_count);

            group.x.resize(group.inputs);
            group.z.resize(width_);
            group.h.resize(width_);
            group.pre.resize(width_ * depth_);
            group.length.resize(group.muscle_count);
            group.jac.resize(group.muscle_count * width_);
            group.jac_next.resize(group.muscle_count * std::max(width_, group.inputs));
            group.dact.resize(width_);
        }

        // Trailing bytes mean writer and reader disagree about the layout, which would
        // otherwise surface as plausible numbers from misaligned weights.
        if (!reader.at_end())
            throw std::runtime_error("cornish_mtu: " + path +
                                     " has trailing data; writer and reader disagree "
                                     "on the layout");

        length_.assign(n_muscles_, 0.0f);
        arms_.assign(n_muscles_ * n_coordinates_, 0.0f);
    }

    // -- evaluation --------------------------------------------------------

    void gather_inputs(detail::Group& g, std::span<const float> q,
                       std::span<const float> scales) const {
        const std::size_t k = g.coordinates.size();
        for (std::size_t i = 0; i < k; ++i)
            g.x[i] = q[static_cast<std::size_t>(g.coordinates[i])];
        for (std::size_t i = 0; i < n_scales_; ++i)
            g.x[k + i] = scales.empty() ? 1.0f : scales[i];
        for (std::size_t i = 0; i < g.inputs; ++i)
            g.x[i] = (g.x[i] - g.input_mean[i]) / g.input_std[i];
    }

    /// Seed the Jacobian with d(length)/dz of the last hidden layer, carrying the output
    /// de-normalisation. The activation derivative depends only on the column, so it is
    /// computed once per layer, not once per (muscle, column): the latter cost 27% of a
    /// frame in exp() calls alone.
    void seed_jacobian(detail::Group& g) const {
        const std::span<const float> z_last{g.pre.data() + (depth_ - 1) * width_, width_};
        for (std::size_t c = 0; c < width_; ++c)
            g.dact[c] = detail::activate_grad(z_last[c], activation_);
        for (std::size_t r = 0; r < g.muscle_count; ++r)
            for (std::size_t c = 0; c < width_; ++c)
                g.jac[r * width_ + c] =
                    g.length_std[r] * g.head_weight[r * width_ + c] * g.dact[c];
    }

    void chain_through_activation(detail::Group& g, std::size_t layer) const {
        const std::span<const float> z_prev{g.pre.data() + (layer - 1) * width_, width_};
        for (std::size_t c = 0; c < width_; ++c)
            g.dact[c] = detail::activate_grad(z_prev[c], activation_);
        for (std::size_t r = 0; r < g.muscle_count; ++r)
            for (std::size_t c = 0; c < width_; ++c)
                g.jac[r * width_ + c] = g.jac_next[r * width_ + c] * g.dact[c];
    }

    void scatter(const detail::Group& g) {
        const std::size_t k = g.coordinates.size();
        for (std::size_t r = 0; r < g.muscle_count; ++r) {
            const auto muscle = static_cast<std::size_t>(g.muscles[r]);
            length_[muscle] = g.length[r];
            for (std::size_t c = 0; c < k; ++c)
                arms_[muscle * n_coordinates_ +
                      static_cast<std::size_t>(g.coordinates[c])] =
                    -g.jac_next[r * g.inputs + c] / g.input_std[c];
        }
    }

    void evaluate_group(detail::Group& g, std::span<const float> q,
                        std::span<const float> scales) {
        gather_inputs(g, q, scales);

#ifndef CORNISH_MTU_NO_EIGEN
        using RowMatrix =
            Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
        using Vector = Eigen::VectorXf;
        const auto rows = static_cast<Eigen::Index>(width_);
        const auto muscles = static_cast<Eigen::Index>(g.muscle_count);

        Eigen::Map<const Vector> x{g.x.data(), static_cast<Eigen::Index>(g.inputs)};
        Eigen::Map<Vector> z{g.z.data(), rows};
        Eigen::Map<Vector> h{g.h.data(), rows};

        for (std::size_t layer = 0; layer < depth_; ++layer) {
            const auto cols = static_cast<Eigen::Index>(layer == 0 ? g.inputs : width_);
            Eigen::Map<const RowMatrix> w{g.weights[layer].data(), rows, cols};
            Eigen::Map<const Vector> b{g.biases[layer].data(), rows};
            if (layer == 0) z.noalias() = w * x;
            else            z.noalias() = w * h;
            z += b;
            std::copy(g.z.begin(), g.z.end(), g.pre.begin() + layer * width_);
            for (std::size_t j = 0; j < width_; ++j)
                g.h[j] = detail::activate(g.z[j], activation_);
        }

        Eigen::Map<const RowMatrix> head{g.head_weight.data(), muscles, rows};
        Eigen::Map<const Vector> head_b{g.head_bias.data(), muscles};
        Eigen::Map<Vector> out{g.length.data(), muscles};
        out.noalias() = head * h;
        out += head_b;
        for (std::size_t r = 0; r < g.muscle_count; ++r)
            g.length[r] = g.length[r] * g.length_std[r] + g.length_mean[r];

        seed_jacobian(g);
        Eigen::Map<const RowMatrix> jac{g.jac.data(), muscles, rows};
        for (std::size_t back = depth_; back-- > 0;) {
            const auto cols = static_cast<Eigen::Index>(back == 0 ? g.inputs : width_);
            Eigen::Map<const RowMatrix> w{g.weights[back].data(), rows, cols};
            Eigen::Map<RowMatrix> next{g.jac_next.data(), muscles, cols};
            next.noalias() = jac * w;
            if (back == 0) break;
            chain_through_activation(g, back);
        }
#else
        // Dependency-free fallback: identical results, ~2.5x slower.
        std::span<const float> source{g.x};
        for (std::size_t layer = 0; layer < depth_; ++layer) {
            const std::size_t cols = layer == 0 ? g.inputs : width_;
            const std::span<const float> w{g.weights[layer]};
            // z first, h second: writing h[j] inside this loop aliases `source`, which
            // points at h for every layer after the first, so entries below j would be
            // read back already activated.
            for (std::size_t j = 0; j < width_; ++j) {
                float acc = g.biases[layer][j];
                for (std::size_t i = 0; i < cols; ++i) acc += w[j * cols + i] * source[i];
                g.z[j] = acc;
                g.pre[layer * width_ + j] = acc;
            }
            for (std::size_t j = 0; j < width_; ++j)
                g.h[j] = detail::activate(g.z[j], activation_);
            source = std::span<const float>{g.h};
        }

        for (std::size_t r = 0; r < g.muscle_count; ++r) {
            float acc = g.head_bias[r];
            for (std::size_t i = 0; i < width_; ++i)
                acc += g.head_weight[r * width_ + i] * g.h[i];
            g.length[r] = acc * g.length_std[r] + g.length_mean[r];
        }

        seed_jacobian(g);
        for (std::size_t back = depth_; back-- > 0;) {
            const std::size_t cols = back == 0 ? g.inputs : width_;
            const std::span<const float> w{g.weights[back]};
            for (std::size_t r = 0; r < g.muscle_count; ++r) {
                const std::span<float> out{g.jac_next.data() + r * cols, cols};
                std::fill(out.begin(), out.end(), 0.0f);
                // Accumulate along i so both the weight row and the output are walked
                // contiguously; the natural c-then-i order strides the weight matrix.
                for (std::size_t i = 0; i < width_; ++i) {
                    const float scale = g.jac[r * width_ + i];
                    for (std::size_t c = 0; c < cols; ++c) out[c] += scale * w[i * cols + c];
                }
            }
            if (back == 0) break;
            chain_through_activation(g, back);
        }
#endif
        scatter(g);
    }
};

/// A loaded line-of-action network (see the Python package's `GroupedLineOfActionNet`).
/// Evaluates one pose into one 3-vector per (muscle, body) pair. Kept as its own class
/// rather than folded into `Model`: it reads a separate file (`.loa.cmtu`, written by
/// `write_loa_weights`) trained by a separate network with no length output at all, the
/// same split the Python package keeps between `GroupedMtuSurrogate` and
/// `GroupedLineOfActionNet` and for the same reason -- training a direction head off the
/// length trunk measurably hurt both outputs, so nothing here shares weights with `Model`.
///
/// Each pair's vector is the force per unit tension its muscle applies to that body, in
/// the body's frame. A pair at one end of its muscle's path is a unit vector
/// (`pair_is_unit`); a pair on a body the path passes through is the resultant of the
/// path entering and leaving it, whose magnitude is generally not 1. A format-1 file is
/// the per-muscle network: one unit pair per muscle, pair i being muscle i.
///
/// A format-3 file adds one 3-vector per (muscle, joint) crossing
/// (`line_of_action_by_joint`): the net force the muscle's path applies to everything
/// below the joint, in the joint's child frame. A crossing whose muscle touches only that
/// child below the joint is that pair (`joint_crossing_pair`) and is copied from it; the
/// rest are evaluated by groups of their own, whose outputs follow the pairs.
///
/// This header carries no naming: which body each pair is on is not a per-pose quantity,
/// so it does not live in the weights file at all. Read it from the bundle's `card.json`
/// -- `line_of_action_pairs`, positional with this class's pair order, or for a format-1
/// file `line_of_action_frame`, positional with `muscle_names`; `joint_crossings`,
/// positional with the crossings, and `topology.joints`, which `joint_crossing_joint`
/// indexes.
class LineOfActionModel {
  public:
    explicit LineOfActionModel(std::string_view path) { load(std::string{path}); }

    [[nodiscard]] std::size_t coordinate_count() const noexcept { return n_coordinates_; }
    [[nodiscard]] std::size_t muscle_count() const noexcept { return n_muscles_; }
    [[nodiscard]] std::size_t scale_count() const noexcept { return n_scales_; }
    [[nodiscard]] std::size_t pair_count() const noexcept { return pair_muscle_.size(); }
    /// The model's joint count (`topology.joints` in the card); 0 before format 3.
    [[nodiscard]] std::size_t joint_count() const noexcept { return n_joints_; }
    /// (muscle, joint) crossings; 0 before format 3.
    [[nodiscard]] std::size_t joint_crossing_count() const noexcept {
        return crossing_muscle_.size();
    }
    [[nodiscard]] std::size_t width() const noexcept { return width_; }
    [[nodiscard]] std::size_t depth() const noexcept { return depth_; }
    [[nodiscard]] int format_version() const noexcept { return version_; }

    /// The muscle (index into `muscle_names`) pair `pair` belongs to, bounds-checked.
    [[nodiscard]] std::size_t pair_muscle(std::size_t pair) const {
        if (pair >= pair_count())
            throw std::out_of_range("cornish_mtu: pair index out of range");
        return static_cast<std::size_t>(pair_muscle_[pair]);
    }

    /// Whether pair `pair` is a unit vector (one end of its muscle's path), bounds-checked.
    [[nodiscard]] bool pair_is_unit(std::size_t pair) const {
        if (pair >= pair_count())
            throw std::out_of_range("cornish_mtu: pair index out of range");
        return pair_unit_[pair] != 0;
    }

    /// The muscle (index into `muscle_names`) crossing `crossing` belongs to.
    [[nodiscard]] std::size_t joint_crossing_muscle(std::size_t crossing) const {
        check_crossing(crossing);
        return static_cast<std::size_t>(crossing_muscle_[crossing]);
    }

    /// The joint crossing `crossing` is across, an index into the card's `topology.joints`.
    [[nodiscard]] std::size_t joint_crossing_joint(std::size_t crossing) const {
        check_crossing(crossing);
        return static_cast<std::size_t>(crossing_joint_[crossing]);
    }

    /// Whether crossing `crossing` is a unit vector: one path segment across the joint.
    [[nodiscard]] bool joint_crossing_is_unit(std::size_t crossing) const {
        check_crossing(crossing);
        return crossing_unit_[crossing] != 0;
    }

    /// The pair whose vector crossing `crossing` is, or -1 when it is learned.
    [[nodiscard]] std::int32_t joint_crossing_pair(std::size_t crossing) const {
        check_crossing(crossing);
        return crossing_pair_[crossing];
    }

    /// One 3-vector per pair, row-major (pair, xyz), in the card's `line_of_action_pairs`
    /// order. A pair no kept group serves is exactly zero -- there is no value to report
    /// for it, the same "no lookalike value" rule `Model::moment_arm` follows for a pair
    /// a muscle does not span.
    [[nodiscard]] std::span<const float> line_of_action() const noexcept {
        return {directions_.data(), pair_count() * 3};
    }

    /// One 3-vector per (muscle, joint) crossing, row-major (crossing, xyz), in the card's
    /// `joint_crossings` order and in the joint's child frame. Empty before format 3.
    [[nodiscard]] std::span<const float> line_of_action_by_joint() const noexcept {
        return {directions_.data() + pair_count() * 3, joint_crossing_count() * 3};
    }

    /// Evaluate one pose. `scales` may be empty, meaning an unscaled model.
    /// Allocation-free; throws only when an input is the wrong length.
    void evaluate(std::span<const float> q, std::span<const float> scales = {}) {
        if (q.size() != n_coordinates_)
            throw std::invalid_argument("cornish_mtu: expected " +
                                        std::to_string(n_coordinates_) +
                                        " coordinates, got " + std::to_string(q.size()));
        if (!scales.empty() && scales.size() != n_scales_)
            throw std::invalid_argument("cornish_mtu: expected " +
                                        std::to_string(n_scales_) +
                                        " scale factors, got " +
                                        std::to_string(scales.size()));

        std::fill(directions_.begin(), directions_.end(), 0.0f);
        for (detail::LoaGroup& group : groups_) evaluate_group(group, q, scales);
        // A crossing a pair serves IS that pair, already normalised if it is unit.
        const std::size_t n_pairs = pair_count();
        for (std::size_t c = 0; c < crossing_pair_.size(); ++c) {
            if (crossing_pair_[c] < 0) continue;
            const auto pair = static_cast<std::size_t>(crossing_pair_[c]);
            for (std::size_t a = 0; a < 3; ++a)
                directions_[(n_pairs + c) * 3 + a] = directions_[pair * 3 + a];
        }
    }

  private:
    std::size_t n_coordinates_ = 0, n_muscles_ = 0, n_scales_ = 0, width_ = 0, depth_ = 0;
    std::size_t n_joints_ = 0;
    int version_ = 0;
    Activation activation_ = Activation::silu;
    std::vector<detail::LoaGroup> groups_;
    std::vector<std::int32_t> pair_muscle_;
    std::vector<std::uint8_t> pair_unit_;
    std::vector<std::int32_t> crossing_muscle_, crossing_joint_, crossing_pair_;
    std::vector<std::uint8_t> crossing_unit_;
    std::vector<float> directions_;  ///< (n_pairs + n_crossings) x 3: pairs, then crossings

    void check_crossing(std::size_t crossing) const {
        if (crossing >= joint_crossing_count())
            throw std::out_of_range("cornish_mtu: joint crossing index out of range");
    }

    void load(const std::string& path) {
        detail::Reader reader{path};
        std::array<char, 8> magic{};
        reader.read_into(magic);
        if (std::memcmp(magic.data(), "CMLOAW\0\0", magic.size()) != 0)
            throw std::runtime_error("cornish_mtu: " + path + " is not a .loa.cmtu file");
        version_ = reader.i32();
        if (version_ != 1 && version_ != 2 && version_ != 3)
            throw std::runtime_error("cornish_mtu: unsupported line-of-action format "
                                     "version " + std::to_string(version_));

        n_coordinates_ = static_cast<std::size_t>(reader.i32());
        n_muscles_ = static_cast<std::size_t>(reader.i32());
        n_scales_ = static_cast<std::size_t>(reader.i32());
        const auto n_pairs =
            version_ >= 2 ? static_cast<std::size_t>(reader.i32()) : n_muscles_;
        std::size_t n_crossings = 0;
        if (version_ == 3) {
            n_joints_ = static_cast<std::size_t>(reader.i32());
            n_crossings = static_cast<std::size_t>(reader.i32());
        }
        const auto n_groups = static_cast<std::size_t>(reader.i32());
        activation_ = static_cast<Activation>(reader.i32());
        width_ = static_cast<std::size_t>(reader.i32());
        depth_ = static_cast<std::size_t>(reader.i32());

        if (version_ >= 2) {
            pair_muscle_ = reader.i32s(n_pairs);
            const std::vector<std::int32_t> unit = reader.i32s(n_pairs);
            pair_unit_.assign(unit.begin(), unit.end());
        } else {
            // Format 1 is the per-muscle network: pair i is muscle i, every one a unit
            // vector.
            pair_muscle_.resize(n_pairs);
            for (std::size_t i = 0; i < n_pairs; ++i)
                pair_muscle_[i] = static_cast<std::int32_t>(i);
            pair_unit_.assign(n_pairs, 1);
        }
        for (const std::int32_t muscle : pair_muscle_)
            if (muscle < 0 || static_cast<std::size_t>(muscle) >= n_muscles_)
                throw std::runtime_error("cornish_mtu: " + path +
                                         " names a muscle outside its own muscle count");
        read_crossings(reader, path, n_crossings, n_pairs);

        groups_.resize(n_groups);
        for (detail::LoaGroup& group : groups_) {
            const auto k = static_cast<std::size_t>(reader.i32());
            group.output_count = static_cast<std::size_t>(reader.i32());
            group.inputs = k + n_scales_;

            group.coordinates = reader.i32s(k);
            group.outputs = reader.i32s(group.output_count);
            group.unit.resize(group.output_count);
            for (std::size_t r = 0; r < group.output_count; ++r) {
                const std::int32_t output = group.outputs[r];
                if (output < 0 || static_cast<std::size_t>(output) >= n_pairs + n_crossings)
                    throw std::runtime_error("cornish_mtu: " + path +
                                             " names an output outside its own pair and "
                                             "crossing count");
                const auto index = static_cast<std::size_t>(output);
                if (index < n_pairs) {
                    group.unit[r] = pair_unit_[index];
                    continue;
                }
                // A group serves only a learned crossing: one a pair serves is copied.
                if (crossing_pair_[index - n_pairs] >= 0)
                    throw std::runtime_error("cornish_mtu: " + path +
                                             " evaluates a crossing its pair already "
                                             "serves");
                group.unit[r] = crossing_unit_[index - n_pairs];
            }
            group.input_mean = reader.f32s(group.inputs);
            group.input_std = reader.f32s(group.inputs);

            for (std::size_t layer = 0; layer < depth_; ++layer) {
                const std::size_t cols = layer == 0 ? group.inputs : width_;
                group.weights.push_back(reader.f32s(width_ * cols));
                group.biases.push_back(reader.f32s(width_));
            }
            group.head_weight = reader.f32s(group.output_count * 3 * width_);
            group.head_bias = reader.f32s(group.output_count * 3);

            group.x.resize(group.inputs);
            group.z.resize(width_);
            group.h.resize(width_);
            group.direction.resize(group.output_count * 3);
        }

        if (!reader.at_end())
            throw std::runtime_error("cornish_mtu: " + path +
                                     " has trailing data; writer and reader disagree "
                                     "on the layout");

        directions_.assign((n_pairs + n_crossings) * 3, 0.0f);
    }

    /// The format-3 crossing table, every index checked: a bad one would otherwise read
    /// another muscle's pair, or past the end of the outputs.
    void read_crossings(detail::Reader& reader, const std::string& path,
                        std::size_t n_crossings, std::size_t n_pairs) {
        crossing_muscle_ = reader.i32s(n_crossings);
        crossing_joint_ = reader.i32s(n_crossings);
        const std::vector<std::int32_t> unit = reader.i32s(n_crossings);
        crossing_unit_.assign(unit.begin(), unit.end());
        crossing_pair_ = reader.i32s(n_crossings);
        for (std::size_t c = 0; c < n_crossings; ++c) {
            const std::int32_t muscle = crossing_muscle_[c];
            if (muscle < 0 || static_cast<std::size_t>(muscle) >= n_muscles_)
                throw std::runtime_error("cornish_mtu: " + path +
                                         " has a crossing outside its own muscle count");
            const std::int32_t joint = crossing_joint_[c];
            if (joint < 0 || static_cast<std::size_t>(joint) >= n_joints_)
                throw std::runtime_error("cornish_mtu: " + path +
                                         " has a crossing outside its own joint count");
            const std::int32_t pair = crossing_pair_[c];
            if (pair < -1 || (pair >= 0 && static_cast<std::size_t>(pair) >= n_pairs))
                throw std::runtime_error("cornish_mtu: " + path +
                                         " has a crossing served by a pair outside its "
                                         "own pair count");
            if (pair >= 0 && pair_muscle_[static_cast<std::size_t>(pair)] != muscle)
                throw std::runtime_error("cornish_mtu: " + path +
                                         " has a crossing served by another muscle's pair");
        }
    }

    void gather_inputs(detail::LoaGroup& g, std::span<const float> q,
                       std::span<const float> scales) const {
        const std::size_t k = g.coordinates.size();
        for (std::size_t i = 0; i < k; ++i)
            g.x[i] = q[static_cast<std::size_t>(g.coordinates[i])];
        for (std::size_t i = 0; i < n_scales_; ++i)
            g.x[k + i] = scales.empty() ? 1.0f : scales[i];
        for (std::size_t i = 0; i < g.inputs; ++i)
            g.x[i] = (g.x[i] - g.input_mean[i]) / g.input_std[i];
    }

    void scatter(const detail::LoaGroup& g) {
        for (std::size_t r = 0; r < g.output_count; ++r) {
            const auto pair = static_cast<std::size_t>(g.outputs[r]);
            for (std::size_t a = 0; a < 3; ++a)
                directions_[pair * 3 + a] = g.direction[r * 3 + a];
        }
    }

    void evaluate_group(detail::LoaGroup& g, std::span<const float> q,
                        std::span<const float> scales) {
        gather_inputs(g, q, scales);

#ifndef CORNISH_MTU_NO_EIGEN
        using RowMatrix =
            Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
        using Vector = Eigen::VectorXf;
        const auto rows = static_cast<Eigen::Index>(width_);
        const auto heads = static_cast<Eigen::Index>(g.output_count * 3);

        Eigen::Map<const Vector> x{g.x.data(), static_cast<Eigen::Index>(g.inputs)};
        Eigen::Map<Vector> z{g.z.data(), rows};
        Eigen::Map<Vector> h{g.h.data(), rows};

        for (std::size_t layer = 0; layer < depth_; ++layer) {
            const auto cols = static_cast<Eigen::Index>(layer == 0 ? g.inputs : width_);
            Eigen::Map<const RowMatrix> w{g.weights[layer].data(), rows, cols};
            Eigen::Map<const Vector> b{g.biases[layer].data(), rows};
            if (layer == 0) z.noalias() = w * x;
            else            z.noalias() = w * h;
            z += b;
            for (std::size_t j = 0; j < width_; ++j)
                g.h[j] = detail::activate(g.z[j], activation_);
        }

        Eigen::Map<const RowMatrix> head{g.head_weight.data(), heads, rows};
        Eigen::Map<const Vector> head_b{g.head_bias.data(), heads};
        Eigen::Map<Vector> out{g.direction.data(), heads};
        out.noalias() = head * h;
        out += head_b;
#else
        // Dependency-free fallback: identical results, ~2.5x slower.
        std::span<const float> source{g.x};
        for (std::size_t layer = 0; layer < depth_; ++layer) {
            const std::size_t cols = layer == 0 ? g.inputs : width_;
            const std::span<const float> w{g.weights[layer]};
            for (std::size_t j = 0; j < width_; ++j) {
                float acc = g.biases[layer][j];
                for (std::size_t i = 0; i < cols; ++i) acc += w[j * cols + i] * source[i];
                g.z[j] = acc;
            }
            for (std::size_t j = 0; j < width_; ++j)
                g.h[j] = detail::activate(g.z[j], activation_);
            source = std::span<const float>{g.h};
        }

        for (std::size_t r = 0; r < g.output_count * 3; ++r) {
            float acc = g.head_bias[r];
            for (std::size_t i = 0; i < width_; ++i)
                acc += g.head_weight[r * width_ + i] * g.h[i];
            g.direction[r] = acc;
        }
#endif
        // A unit output's raw value is not usable as-is: `LineOfActionNet.forward` L2-
        // normalises it after the matmul, and that step is not a trained parameter, so it
        // is not in the file and has to happen here. `clamp_min` matches the Python side's
        // own guard against a zero-norm row. A resultant is left as the head produced it:
        // its magnitude is part of the answer.
        for (std::size_t r = 0; r < g.output_count; ++r) {
            if (!g.unit[r]) continue;
            float norm_sq = 0.0f;
            for (std::size_t a = 0; a < 3; ++a) {
                const float v = g.direction[r * 3 + a];
                norm_sq += v * v;
            }
            const float norm = std::max(std::sqrt(norm_sq), 1e-8f);
            for (std::size_t a = 0; a < 3; ++a) g.direction[r * 3 + a] /= norm;
        }

        scatter(g);
    }
};

}  // namespace cornish_mtu

#endif  // CORNISH_MTU_HPP

// Evaluate a .cmtu model at poses read from stdin and print the results.
//
// Used two ways: as the conformance harness (tests/test_cpp_kernel.py feeds it poses and
// compares the output against MtuModel), and as the latency benchmark (--bench).
//
//   g++ -O3 -march=native -I <eigen> -I cpp cpp/check.cpp -o check
//   ./check model.cmtu           < poses.txt      # one line per pose -> lmt + arms
//   ./check model.cmtu --bench                    # mean/std/p50/p90/p99 per frame

#include <algorithm>
#include <chrono>
#include <cmath>
#include <numeric>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <span>
#include <sstream>
#include <string>
#include <vector>

#include "cornish_mtu.hpp"

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s model.cmtu [--bench]\n", argv[0]);
        return 2;
    }
    cornish_mtu::Model model{argv[1]};
    const std::size_t nq = model.coordinate_count();
    const std::size_t ns = model.scale_count();
    const std::size_t nm = model.muscle_count();

    if (argc > 2 && std::string(argv[2]) == "--bench") {
        const std::vector<float> q(nq, 0.0f), s(ns, 1.0f);
        for (int i = 0; i < 3000; ++i) model.evaluate(q, s);
        const int N = 20000;
        std::vector<double> t;
        t.reserve(N);
        for (int i = 0; i < N; ++i) {
            const auto a = std::chrono::high_resolution_clock::now();
            model.evaluate(q, s);
            const auto b = std::chrono::high_resolution_clock::now();
            t.push_back(std::chrono::duration<double, std::milli>(b - a).count());
        }
        // Mean and standard deviation alongside the percentiles. The distribution is
        // right-skewed -- a preempted frame costs far more than a fast one saves -- so the
        // std is inflated by the tail and the mean sits above the median. Both are
        // reported because the mean+std pair is what a reader expects, and p99 is what a
        // real-time budget must actually accommodate.
        const double mean = std::accumulate(t.begin(), t.end(), 0.0) / t.size();
        double variance = 0.0;
        for (const double sample : t) variance += (sample - mean) * (sample - mean);
        const double stdev = std::sqrt(variance / static_cast<double>(t.size() - 1));

        std::sort(t.begin(), t.end());
        std::printf("mean %.4f ms  std %.4f  p50 %.4f  p90 %.4f  p99 %.4f  "
                    "(%zu muscles, width %zu x depth %zu)\n",
                    mean, stdev, t[N / 2], t[static_cast<std::size_t>(N * 0.90)],
                    t[static_cast<std::size_t>(N * 0.99)],
                    nm, model.width(), model.depth());
        return 0;
    }

    // Conformance mode: each stdin line is nq coordinates then ns scale factors.
    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.empty()) continue;
        std::istringstream is(line);
        std::vector<float> q(nq), s(ns);
        for (float& value : q) is >> value;
        for (float& value : s) is >> value;
        model.evaluate(q, s);

        for (const float value : model.length()) std::printf("%.9g ", value);
        for (const float value : model.moment_arms()) std::printf("%.9g ", value);
        std::printf("\n");
    }
    return 0;
}

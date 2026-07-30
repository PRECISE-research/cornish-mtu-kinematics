// Evaluate a .cmtu model at poses read from stdin and print the results.
//
// Used two ways: as the conformance harness (tests/test_cpp_kernel.py feeds it poses and
// compares the output against MtuModel), and as the latency benchmark (--bench).
//
//   g++ -O3 -march=native -I <eigen> -I cpp cpp/check.cpp -o check
//   ./check model.cmtu           < poses.txt      # one line per pose -> lmt + arms
//   ./check model.cmtu --bench                    # p50/p99 per frame

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "cornish_mtu.hpp"

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s model.cmtu [--bench]\n", argv[0]);
        return 2;
    }
    cornish_mtu::Model model(argv[1]);
    const int nq = model.n_coordinates();
    const int ns = model.n_scales();
    const int nm = model.n_muscles();

    if (argc > 2 && std::string(argv[2]) == "--bench") {
        std::vector<float> q(nq, 0.0f), s(ns, 1.0f);
        for (int i = 0; i < 3000; ++i) model.evaluate(q.data(), s.data());
        const int N = 20000;
        std::vector<double> t;
        t.reserve(N);
        for (int i = 0; i < N; ++i) {
            const auto a = std::chrono::high_resolution_clock::now();
            model.evaluate(q.data(), s.data());
            const auto b = std::chrono::high_resolution_clock::now();
            t.push_back(std::chrono::duration<double, std::milli>(b - a).count());
        }
        std::sort(t.begin(), t.end());
        std::printf("p50 %.4f ms  p90 %.4f  p99 %.4f  (%d muscles, width %d x depth %d)\n",
                    t[N / 2], t[(int)(N * 0.90)], t[(int)(N * 0.99)],
                    nm, model.width(), model.depth());
        return 0;
    }

    // Conformance mode: each stdin line is nq coordinates then ns scale factors.
    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.empty()) continue;
        std::istringstream is(line);
        std::vector<float> q(nq), s(ns);
        for (int i = 0; i < nq; ++i) is >> q[i];
        for (int i = 0; i < ns; ++i) is >> s[i];
        model.evaluate(q.data(), s.data());

        const float* lmt = model.length();
        const float* arms = model.moment_arms();
        for (int i = 0; i < nm; ++i) std::printf("%.9g ", lmt[i]);
        for (int i = 0; i < nm * nq; ++i) std::printf("%.9g ", arms[i]);
        std::printf("\n");
    }
    return 0;
}

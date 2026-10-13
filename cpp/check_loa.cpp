// Evaluate a .loa.cmtu line-of-action model at poses read from stdin and print the
// results.
//
// The sibling harness to check.cpp: tests/test_cpp_kernel_loa.py feeds it poses and
// compares the output against MtuModel.line_of_action_by_pair (and, for a format-3 file,
// MtuModel.line_of_action_by_joint), the same conformance check check.cpp does for length
// and moment arm. Kept as its own binary rather than a mode of
// check.cpp because it reads a different file against a different model class
// (LineOfActionModel, not Model) -- see cornish_mtu.hpp's own comment on why the two
// networks are not one class.
//
//   g++ -O3 -march=native -I <eigen> -I cpp cpp/check_loa.cpp -o check_loa
//   ./check_loa model.loa.cmtu   < poses.txt      # one line per pose -> pairs x 3,
//                                                  #   then crossings x 3 (format 3)

#include <cstdio>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "cornish_mtu.hpp"

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s model.loa.cmtu\n", argv[0]);
        return 2;
    }
    cornish_mtu::LineOfActionModel model{argv[1]};
    const std::size_t nq = model.coordinate_count();
    const std::size_t ns = model.scale_count();

    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.empty()) continue;
        std::istringstream is(line);
        std::vector<float> q(nq), s(ns);
        for (float& value : q) is >> value;
        for (float& value : s) is >> value;
        model.evaluate(q, s);

        for (const float value : model.line_of_action()) std::printf("%.9g ", value);
        for (const float value : model.line_of_action_by_joint()) std::printf("%.9g ", value);
        std::printf("\n");
    }
    return 0;
}

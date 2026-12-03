#pragma once

#include "vv_framework.hpp"
#include <string>
#include <vector>

namespace Blast::VV {

// Independent Milestone 1 & Milestone 2 Verification & Validation suite for static
// cell-aligned nested 3D finite volume submeshes (VV-SUB-00, VV-SUB-01, VV-SUB-02,
// VV-SUB-05, VV-SUB-08, VV-SUB-09).
// Optional filter selects benchmarks whose id contains the filter substring.
BenchmarkResult run_vv_sub_05();
BenchmarkResult run_vv_sub_08();
std::vector<BenchmarkResult> run_nested_submesh_benchmarks(const std::string& filter = "");

} // namespace Blast::VV

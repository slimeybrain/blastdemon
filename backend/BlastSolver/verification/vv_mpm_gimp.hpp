#pragma once

#include "vv_framework.hpp"

namespace Blast::VV {

// 3D GIMP Transfer Scheme Verification Suite (CPU & CUDA GPU):
//   1. VV-L1-MPM-GIMP-WC: Discrete P2G/G2P internal-force work-conjugacy and APIC affine
//      completeness under non-affine quadratic shear (verifying L_new = sum v_i (x) grad S_i
//      while B_new = A_mat * D_p^-1 to <= 1.0e-5 relative tolerance).
//   2. VV-L1-MPM-GIMP-LP: Non-eroded failed-particle GIMP half-width (lp) stability and
//      anisotropic aspect-ratio preservation under sustained tensile expansion (V > V0).
std::vector<BenchmarkResult> run_mpm_gimp_benchmarks();

} // namespace Blast::VV

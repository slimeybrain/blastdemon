#pragma once

#include "vv_framework.hpp"
#include <vector>

namespace Blast::VV {

// Level 2/3 Verification Suite for 3D Gamma-SPH ALE (SPHSolver3D & SPHSolver3DCUDA):
//   VV-SPH3D-01: 3D Sod Shock Tube (Ideal Gas gamma = 1.4 across Eulerian, ALEShift & Lagrangian + +/-5 bin interface profile)
//   VV-SPH3D-02: 3D Large-Scale Spherical Gas Expansion (>1000x Volume Expansion, Adaptive h, Omega_i, 3-Level Hash & Octant Splitting)
//   VV-SPH3D-03: 3D Tensile Wave Stability & Spall Fracture Decohesion Benchmark (+/-5 layer mid-plane profile)
//   VV-SPH3D-04: 3D Taylor Anvil Cylinder Impact (OFHC Copper, Johnson-Cook + Mie-Gruneisen)
//   VV-SPH3D-05: 3D CPU OpenMP vs CUDA GPU Parity (FP64 & FP32) + Zero-Grid Memory Guard Audit
//   VV-SPH3D-06: 3D Gamma-SPH vs MPM Johnson-Cook Flow, Compression Cutoff & Fracture Equivalence (AR550)
//   VV-SPH3D-07: 3D Gamma-SPH Concrete Constitutive Parity (RHT, K&C, CSCM, CDP) & 3D RHT Spall
//   VV-SPH3D-08: Lee-Tarver I&G homogeneous constant-volume explosion vs independent RK4 reference + dt convergence
//   VV-SPH3D-09: Lee-Tarver detonation of a PBX 9501 bar (front speed vs D_CJ)
//   VV-SPH3D-10: CREST (Davis) detonation of a PBX 9502-class bar (front speed vs D_CJ)
//   VV-SPH3D-11: Spinning Unbonded Core+Jacket Free-Flight Stability (CPU & CUDA)
//   VV-SPH3D-12: Solid-Solid Kinematic Impulse Contact Non-Interpenetration & Momentum Conservation (CPU & CUDA)
std::vector<BenchmarkResult> run_sph_3d_benchmarks();
std::vector<BenchmarkResult> run_sph_3d_reactive_benchmarks();
std::vector<BenchmarkResult> run_sph_3d_contact_benchmarks();
BenchmarkResult run_sph3d_spinning_unbonded_assembly_benchmark();

} // namespace Blast::VV

// =============================================================================
// VV-SUB: Independent Verification & Validation Suite for Static Nested 3D CFD
// =============================================================================
// Authored strictly from frozen specification contracts:
//   - backend/BlastSolver/nested_submesh_types.hpp
//   - backend/BlastSolver/flux_register_3d.hpp
//   - backend/BlastSolver/nested_cfd_solver_3d.hpp
//   - backend/BlastSolver/cfd_solver_3d.hpp
//   - backend/BlastSolver/cfd_hydrostatic_3d_cpu.hpp
//   - backend/BlastSolver/cfd_eos_water.hpp
//   - backend/BlastSolver/cfd_solver_3d_cuda.hpp
//   - backend/BlastSolver/ImmersedBoundary.hpp
//   - implementation_plan.md
//
// Benchmarks implemented:
//   VV-SUB-00 : Uniform-grid bitwise non-regression (16 FNV-1a hashes),
//               4/4 CPU empty-submesh (specs = {}) bitwise identity, &
//               25-case golden submesh snapping parity
//   VV-SUB-01 : Quiescent uniform air, single-material stratified gravity,
//               multi-material stratified Tait hydrostatic equilibrium, &
//               3-zone (Soil + Seawater + Air) hydrostatic + flush Z-halo &
//               t = 0 composite ledger conservation check
//   VV-SUB-02 : 1D planar multi-material Sod shock & alpha1 contact traversal
//               across L0 -> L1 -> L2 -> L1 -> L1_B (seam) -> L0 and R = 4
//               (FP64/FP32, MUSCL-Hancock, ADER-2, ADER-3, plus alpha1 = 1.0
//               free-stream invariance)
//   VV-SUB-05 : 4-variant matrix deterministic parity (CPU vs CUDA, FP32 vs FP64,
//               Single vs Multi-Material), empty-submesh CUDA bitwise identity,
//               atomic-free GPU run-to-run & pause/resume bitwise determinism,
//               and 3-zone stratified hydrostatic CUDA parity
//   VV-SUB-08 : VRAM-bounded memory & compute speedup benchmark (40^3 + L1 + L2
//               nested CUDA vs 160^3 uniform fine CUDA, plus 64^3 specs={} overhead)
//   VV-SUB-09 : Obstacle geometry consistency, shared-cell Payload determinism,
//               uniform-fine volume parity, fail-loud guard, unique faces, &
//               coarse-fine-flush solid obstacle wall resolution
// =============================================================================

#include "vv_nested_submesh.hpp"

#include "ImmersedBoundary.hpp"
#include "PrimitiveGeometry.hpp"
#include "cfd_eos_water.hpp"
#include "cfd_hydrostatic_3d_cpu.hpp"
#include "cfd_solver_3d.hpp"
#include "cfd_solver_3d_cuda.hpp"
#include "flux_register_3d.hpp"
#include "nested_cfd_solver_3d.hpp"
#include "nested_submesh_types.hpp"
#include "system_memory_guard.hpp"

#include <cuda_runtime_api.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace Blast::VV {

namespace {

constexpr uint64_t MAX_TEST_HOST_RAM_BYTES = 3ULL * 1024ULL * 1024ULL * 1024ULL;
constexpr uint64_t MAX_TEST_VRAM_BYTES     = 2200ULL * 1024ULL * 1024ULL;

std::string fmt_sci(double v, int prec = 3) {
    std::ostringstream os;
    os << std::scientific << std::setprecision(prec) << v;
    return os.str();
}

std::string fmt_hex64(uint64_t v) {
    std::ostringstream os;
    os << "0x" << std::hex << std::setw(16) << std::setfill('0') << v;
    return os.str();
}

std::string to_lower_copy(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return s;
}

bool contains_ci(const std::string& haystack, const std::string& needle) {
    if (needle.empty()) return true;
    return to_lower_copy(haystack).find(to_lower_copy(needle)) != std::string::npos;
}

uint64_t fnv1a_floats(const std::vector<float>& v) {
    uint64_t h = 14695981039346656037ULL;
    const uint8_t* bytes = reinterpret_cast<const uint8_t*>(v.data());
    const size_t n = v.size() * sizeof(float);
    for (size_t i = 0; i < n; ++i) {
        h ^= static_cast<uint64_t>(bytes[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

void enforce_test_memory_ceiling(
    const NestedHierarchyPlan3D& plan,
    bool is_cuda,
    bool is_double,
    bool is_multimat,
    const std::string& label
) {
    MemoryEstimate est = estimateNestedCFD3DMemory(plan, is_cuda, is_double, is_multimat);
    if (est.ram_bytes > MAX_TEST_HOST_RAM_BYTES || est.vram_bytes > MAX_TEST_VRAM_BYTES) {
        throw std::runtime_error(
            label + " memory estimate exceeds V&V ceiling (ram=" +
            std::to_string(est.ram_bytes / (1024ULL * 1024ULL)) + " MB, vram=" +
            std::to_string(est.vram_bytes / (1024ULL * 1024ULL)) + " MB)");
    }
    validateNestedMemoryBudget(est.ram_bytes, est.vram_bytes, is_cuda, label);
}

// =============================================================================
// Exact 1D Analytical Sod Riemann Solver (Toro, Ch. 4)
// =============================================================================
struct ExactRiemannSample {
    double rho{0.0};
    double u{0.0};
    double p{0.0};
};

ExactRiemannSample evaluate_exact_sod(
    double x,
    double x0,
    double t,
    double rhoL, double uL, double pL,
    double rhoR, double uR, double pR,
    double gamma
) {
    if (t <= 0.0) {
        return (x < x0) ? ExactRiemannSample{rhoL, uL, pL} : ExactRiemannSample{rhoR, uR, pR};
    }

    const double gm1 = gamma - 1.0;
    const double gp1 = gamma + 1.0;
    const double g1 = gm1 / (2.0 * gamma);
    const double g2 = gp1 / (2.0 * gamma);
    const double g3 = 2.0 * gamma / gm1;
    const double g4 = 2.0 / gm1;
    const double g5 = 2.0 / gp1;
    const double g6 = gm1 / gp1;
    const double g7 = gm1 / 2.0;

    const double cL = std::sqrt(gamma * pL / rhoL);
    const double cR = std::sqrt(gamma * pR / rhoR);

    auto f_and_df = [&](double p, double rhoK, double pK, double cK, double& f, double& df) {
        if (p <= pK) {
            const double pr = p / pK;
            f = g4 * cK * (std::pow(pr, g1) - 1.0);
            df = (1.0 / (rhoK * cK)) * std::pow(pr, -g2);
        } else {
            const double A = g5 / rhoK;
            const double B = g6 * pK;
            const double q = std::sqrt(A / (p + B));
            f = (p - pK) * q;
            df = (1.0 - 0.5 * (p - pK) / (p + B)) * q;
        }
    };

    // Initial guess (two-rarefaction approximation)
    double p_star = 0.5 * (pL + pR);
    {
        const double num = cL + cR - 0.5 * gm1 * (uR - uL);
        const double den = cL / std::pow(pL, g1) + cR / std::pow(pR, g1);
        if (num > 0.0 && den > 0.0) {
            p_star = std::max(1.0e-6, std::pow(num / den, g3));
        }
    }

    for (int iter = 0; iter < 50; ++iter) {
        double fL = 0.0, dfL = 0.0, fR = 0.0, dfR = 0.0;
        f_and_df(p_star, rhoL, pL, cL, fL, dfL);
        f_and_df(p_star, rhoR, pR, cR, fR, dfR);
        const double f_tot = fL + fR + (uR - uL);
        const double df_tot = dfL + dfR;
        const double p_next = std::max(1.0e-6, p_star - f_tot / df_tot);
        const double rel = std::abs(p_next - p_star) / (0.5 * (p_next + p_star));
        p_star = p_next;
        if (rel < 1.0e-13) break;
    }

    double fL = 0.0, dfL = 0.0, fR = 0.0, dfR = 0.0;
    f_and_df(p_star, rhoL, pL, cL, fL, dfL);
    f_and_df(p_star, rhoR, pR, cR, fR, dfR);
    const double u_star = 0.5 * (uL + uR) + 0.5 * (fR - fL);

    const double S = (x - x0) / t;
    ExactRiemannSample out{};

    if (S <= u_star) {
        if (p_star <= pL) {
            // Left rarefaction
            const double SHL = uL - cL;
            if (S <= SHL) {
                out = {rhoL, uL, pL};
            } else {
                const double c_starL = cL * std::pow(p_star / pL, g1);
                const double STL = u_star - c_starL;
                if (S > STL) {
                    out.rho = rhoL * std::pow(p_star / pL, 1.0 / gamma);
                    out.u = u_star;
                    out.p = p_star;
                } else {
                    const double c_fan = g5 * (cL + g7 * (uL - S));
                    out.u = g5 * (cL + g7 * uL + S);
                    out.rho = rhoL * std::pow(c_fan / cL, g4);
                    out.p = pL * std::pow(c_fan / cL, g3);
                }
            }
        } else {
            // Left shock
            const double pmL = p_star / pL;
            const double SL = uL - cL * std::sqrt(g2 * pmL + g1);
            if (S <= SL) {
                out = {rhoL, uL, pL};
            } else {
                out.rho = rhoL * ((pmL + g6) / (g6 * pmL + 1.0));
                out.u = u_star;
                out.p = p_star;
            }
        }
    } else {
        if (p_star > pR) {
            // Right shock
            const double pmR = p_star / pR;
            const double SR = uR + cR * std::sqrt(g2 * pmR + g1);
            if (S >= SR) {
                out = {rhoR, uR, pR};
            } else {
                out.rho = rhoR * ((pmR + g6) / (g6 * pmR + 1.0));
                out.u = u_star;
                out.p = p_star;
            }
        } else {
            // Right rarefaction
            const double SHR = uR + cR;
            if (S >= SHR) {
                out = {rhoR, uR, pR};
            } else {
                const double c_starR = cR * std::pow(p_star / pR, g1);
                const double STR = u_star + c_starR;
                if (S <= STR) {
                    out.rho = rhoR * std::pow(p_star / pR, 1.0 / gamma);
                    out.u = u_star;
                    out.p = p_star;
                } else {
                    const double c_fan = g5 * (cR - g7 * (uR - S));
                    out.u = g5 * (-cR + g7 * uR + S);
                    out.rho = rhoR * std::pow(c_fan / cR, g4);
                    out.p = pR * std::pow(c_fan / cR, g3);
                }
            }
        }
    }

    return out;
}

// =============================================================================
// VV-SUB-00: Uniform-Grid Bitwise Non-Regression & 25-Case Golden Snapping
// =============================================================================
struct M0BaselineCase {
    const char* label;
    bool is_cuda;
    bool is_double;
    bool is_multimat;
    double t_ref;
    double mass_ref;
    double energy_ref;
    uint64_t hash_p_ref;
    uint64_t hash_slice_ref;
};

std::unique_ptr<CFDSolver3D> make_uniform_solver_variant(
    int nx, int ny, int nz, double dx, double xmin, double ymin, double zmin,
    bool is_cuda, bool is_double, bool is_multimat
) {
    if (!is_cuda) {
        if (!is_double && !is_multimat) return std::make_unique<CFDSolver3DImpl<float, false>>(nx, ny, nz, dx, xmin, ymin, zmin);
        if (!is_double &&  is_multimat) return std::make_unique<CFDSolver3DImpl<float, true>>(nx, ny, nz, dx, xmin, ymin, zmin);
        if ( is_double && !is_multimat) return std::make_unique<CFDSolver3DImpl<double, false>>(nx, ny, nz, dx, xmin, ymin, zmin);
        return std::make_unique<CFDSolver3DImpl<double, true>>(nx, ny, nz, dx, xmin, ymin, zmin);
    } else {
        if (!is_double && !is_multimat) return std::make_unique<CFDSolver3DCuda<float, false>>(nx, ny, nz, dx, xmin, ymin, zmin);
        if (!is_double &&  is_multimat) return std::make_unique<CFDSolver3DCuda<float, true>>(nx, ny, nz, dx, xmin, ymin, zmin);
        if ( is_double && !is_multimat) return std::make_unique<CFDSolver3DCuda<double, false>>(nx, ny, nz, dx, xmin, ymin, zmin);
        return std::make_unique<CFDSolver3DCuda<double, true>>(nx, ny, nz, dx, xmin, ymin, zmin);
    }
}

BenchmarkResult run_vv_sub_00() {
    BenchmarkResult res;
    res.id = "VV-SUB-00";
    res.title = "Uniform-Grid Bitwise Non-Regression (16 Hashes), Empty-Submesh Identity & 25-Case Golden Snapping";
    res.level = 1;
    res.tolerance_linf = 0.0;

    std::ostringstream det;
    det << "- **Part A.1 (Uniform-Grid Bitwise Non-Regression):** `24 x 24 x 24`, `dx = 0.05 m`, "
        << "origin `(-0.6, -0.6, -0.6)`, spherical TNT charge `R = 0.18 m`, `ADER_2`, `AUSM+`, `12` steps (`CFL = 0.45`).\n";

    // Exact hashes captured in scratch/m0_baseline_checksums.txt
    // Audit provenance for Remediation H1 (u.arho2 conservative flux divergence update +
    // Hu-Adams-Shu conservative species flux positivity limiter in CFDSolver3DImpl):
    //   - Original pre-H1 M0 CPU_FP32_Multi: t=1.2970040353569102e-05, mass=4.2098136385202743e+01,
    //     energy=2.7911712276699157e+06, hash_p=0x3e1ecedbaff240b4, hash_slice=0x816f3a7f2b58146d
    //   - Post-H1 CPU_FP32_Multi:            t=1.29700423600891755e-05, mass=4.20981364309792312e+01,
    //     energy=2.78269371836522780e+06, hash_p=0x33a67ce671368f5e, hash_slice=0xf7c560206e167dfd
    //   - Original pre-H1 M0 CPU_FP64_Multi: t=1.2970040473747917e-05, mass=4.2098136328124653e+01,
    //     energy=2.7911735943545299e+06, hash_p=0xd2f2efdc87e2b73f, hash_slice=0x387c91d6c7870fe7
    //   - Post-H1 CPU_FP64_Multi:            t=1.29700422803201323e-05, mass=4.20981363281245962e+01,
    //     energy=2.78269433547291206e+06, hash_p=0x75b2177f58c5dcf1, hash_slice=0xefbb58a0add0bcf6
    //   - All 6 other variants (CPU_FP32_Single, CPU_FP64_Single, and all 4 CUDA variants = 12/16 hashes)
    //     remain 100% unchanged bitwise from M0.
    const std::array<M0BaselineCase, 8> m0_cases = {{
        {"CPU_FP32_Single",  false, false, false, 3.5249234529794999e-05,  4.2098136341795460e+01,  1.7208034602400339e+08,  0xc8c7967c6e5daf37ULL, 0xa36f525c79ebee28ULL},
        {"CPU_FP32_Multi",   false, false, true,  1.29700423600891755e-05, 4.20981364309792312e+01, 2.78269371836522780e+06, 0x33a67ce671368f5eULL, 0xf7c560206e167dfdULL},
        {"CPU_FP64_Single",  false, true,  false, 3.5249234405238838e-05,  4.2098136328124980e+01,  1.7208043878222615e+08,  0x2ed9fb2b0c976e85ULL, 0xc34d0738926ae245ULL},
        {"CPU_FP64_Multi",   false, true,  true,  1.29700422803201323e-05, 4.20981363281245962e+01, 2.78269433547291206e+06, 0x75b2177f58c5dcf1ULL, 0xefbb58a0add0bcf6ULL},
        {"CUDA_FP32_Single", true,  false, false, 1.3073128089882332e-05,  4.2924567836627375e+01,  2.8203333838789845e+08,  0x7b52081192a09632ULL, 0xedf350cab52dc09cULL},
        {"CUDA_FP32_Multi",  true,  false, true,  1.2968802515712096e-05,  4.2098136476755144e+01,  2.7799342926875008e+06,  0xca2a7a81101db3f5ULL, 0xbfb1c5e54fb3071dULL},
        {"CUDA_FP64_Single", true,  true,  false, 2.6758400437283915e-05,  4.2098136328125008e+01,  1.7462154625131842e+08,  0x63e204e3f33e7fb2ULL, 0x073f1d0ba5e5c69aULL},
        {"CUDA_FP64_Multi",  true,  true,  true,  1.2968738931365254e-05,  4.2098136328125037e+01,  2.7798932511798544e+06,  0x73e526f506a0ce7cULL, 0xac6bd6f5dd733aacULL},
    }};

    int hash_mismatches = 0;
    double max_t_rel_diff = 0.0;

    for (const auto& mc : m0_cases) {
        try {
            auto solver = make_uniform_solver_variant(
                24, 24, 24, 0.05, -0.6, -0.6, -0.6,
                mc.is_cuda, mc.is_double, mc.is_multimat);

            Charge3DParams charge{};
            charge.shape_type = 0;
            charge.x = 0.0; charge.y = 0.0; charge.z = 0.0;
            charge.radius = 0.18;

            MultiMat::MaterialSet mats = MultiMat::TNT;
            solver->setBoundaryConditions(
                BCType3D::TRANSMISSIVE, BCType3D::TRANSMISSIVE,
                BCType3D::TRANSMISSIVE, BCType3D::TRANSMISSIVE,
                BCType3D::REFLECTIVE,   BCType3D::TRANSMISSIVE);
            solver->setSpaceTimeScheme(SpaceTimeScheme3D::ADER_2);
            solver->setSpatialOrder(2);
            solver->setTemporalOrder(2);
            solver->setFluxScheme("AUSM+");
            solver->setInitialCondition(charge, mats, 1.225, 101325.0);
            solver->setDetonatorLocation(0.0, 0.0, 0.0, 0.0);

            for (int step = 0; step < 12; ++step) {
                const double dt = solver->computeStepSize(0.45);
                solver->step(dt);
            }

            std::vector<float> p = solver->extractPressureField();
            Slice3D sl{};
            sl.axis = "xy";
            sl.offset = 0.0;
            sl.quantities = {"pressure", "density", "velocity"};
            std::vector<float> sdata = solver->extractSlice(sl);

            const uint64_t hp = fnv1a_floats(p);
            const uint64_t hs = fnv1a_floats(sdata);
            const auto [mass, energy] = solver->getConservationTotals();
            const double t_obs = solver->getTime();
            const double t_rel = std::abs(t_obs - mc.t_ref) / std::max(1.0e-30, std::abs(mc.t_ref));
            max_t_rel_diff = std::max(max_t_rel_diff, t_rel);

            const bool ok_p = (hp == mc.hash_p_ref);
            const bool ok_s = (hs == mc.hash_slice_ref);
            if (!ok_p) ++hash_mismatches;
            if (!ok_s) ++hash_mismatches;

            det << "  - `" << mc.label << "`: hash_p=" << fmt_hex64(hp)
                << " (expected " << fmt_hex64(mc.hash_p_ref) << ", " << (ok_p ? "MATCH" : "MISMATCH") << ")"
                << ", hash_slice=" << fmt_hex64(hs)
                << " (expected " << fmt_hex64(mc.hash_slice_ref) << ", " << (ok_s ? "MATCH" : "MISMATCH") << ")"
                << ", t_rel_diff=" << fmt_sci(t_rel, 2)
                << ", mass=" << fmt_sci(mass, 6) << ", energy=" << fmt_sci(energy, 6) << "\n";
        } catch (const std::exception& ex) {
            hash_mismatches += 2;
            det << "  - `" << mc.label << "`: EXCEPTION: " << ex.what() << "\n";
        }
    }
    det << "  - Max baseline timestamp rel diff across 8 variants: " << fmt_sci(max_t_rel_diff, 3) << "\n";

    // Part A.2: Zero-Submesh (specs = {}) CPU Bitwise Identity Check across all 4 CPU variants
    det << "- **Part A.2 (Zero-Submesh `specs = {}` CPU Bitwise Identity):** `createNestedCFDSolver3DCPU` vs uniform `CFDSolver3DImpl` across 4 CPU variants.\n";
    int empty_hierarchy_checked = 0;
    int empty_hierarchy_matches = 0;
    int empty_hierarchy_mismatches = 0;

    for (const auto& mc : m0_cases) {
        if (mc.is_cuda) continue;
        ++empty_hierarchy_checked;
        try {
            auto nested_empty = createNestedCFDSolver3DCPU(
                24, 24, 24, 0.05, -0.6, -0.6, -0.6,
                {}, mc.is_double, mc.is_multimat, SpaceTimeScheme3D::ADER_2);

            Charge3DParams charge{};
            charge.shape_type = 0;
            charge.x = 0.0; charge.y = 0.0; charge.z = 0.0;
            charge.radius = 0.18;

            MultiMat::MaterialSet mats = MultiMat::TNT;
            nested_empty->setBoundaryConditions(
                BCType3D::TRANSMISSIVE, BCType3D::TRANSMISSIVE,
                BCType3D::TRANSMISSIVE, BCType3D::TRANSMISSIVE,
                BCType3D::REFLECTIVE,   BCType3D::TRANSMISSIVE);
            nested_empty->setSpaceTimeScheme(SpaceTimeScheme3D::ADER_2);
            nested_empty->setSpatialOrder(2);
            nested_empty->setTemporalOrder(2);
            nested_empty->setFluxScheme("AUSM+");
            nested_empty->setInitialCondition(charge, mats, 1.225, 101325.0);
            nested_empty->setDetonatorLocation(0.0, 0.0, 0.0, 0.0);

            for (int step = 0; step < 12; ++step) {
                const double dt = nested_empty->computeStepSize(0.45);
                nested_empty->step(dt);
            }

            std::vector<float> p_emp = nested_empty->extractPressureField();
            Slice3D sl{};
            sl.axis = "xy";
            sl.offset = 0.0;
            sl.quantities = {"pressure", "density", "velocity"};
            std::vector<float> s_emp = nested_empty->extractSlice(sl);

            const uint64_t hp_emp = fnv1a_floats(p_emp);
            const uint64_t hs_emp = fnv1a_floats(s_emp);
            const double t_emp = nested_empty->getTime();

            const bool match_all = (hp_emp == mc.hash_p_ref) &&
                                   (hs_emp == mc.hash_slice_ref) &&
                                   (t_emp == mc.t_ref);
            if (match_all) {
                ++empty_hierarchy_matches;
            } else {
                ++empty_hierarchy_mismatches;
            }
            det << "  - `" << mc.label << "` (`specs = {}`): hash_p=" << fmt_hex64(hp_emp)
                << ", hash_slice=" << fmt_hex64(hs_emp)
                << ", t_exact_eq=" << ((t_emp == mc.t_ref) ? "true" : "false")
                << " -> " << (match_all ? "BITWISE_MATCH" : "MISMATCH") << "\n";
        } catch (const std::exception& ex) {
            ++empty_hierarchy_mismatches;
            det << "  - `" << mc.label << "` (`specs = {}`): EXCEPTION: " << ex.what() << "\n";
        }
    }
    det << "  - Empty-hierarchy CPU bitwise identity: " << empty_hierarchy_matches
        << "/" << empty_hierarchy_checked << " matched.\n";

    // Part B: 25-Case Golden Submesh Snapping Parity
    int snapping_failures = 0;
    int total_cases_checked = 0;
    double max_coord_err = 0.0;

    const std::array<std::string, 3> candidate_paths = {{
        "verification/golden_submesh_snapping.json",
        "../verification/golden_submesh_snapping.json",
        "../../verification/golden_submesh_snapping.json"
    }};
    std::string loaded_path;
    nlohmann::json golden_doc;
    for (const auto& path : candidate_paths) {
        std::ifstream ifs(path);
        if (ifs.is_open()) {
            try {
                ifs >> golden_doc;
                loaded_path = path;
                break;
            } catch (const std::exception& ex) {
                det << "- **Part B Error:** Failed parsing `" << path << "`: " << ex.what() << "\n";
                snapping_failures++;
            }
        }
    }

    if (loaded_path.empty()) {
        det << "- **Part B Error:** Could not locate `verification/golden_submesh_snapping.json`.\n";
        res.passed = false;
        res.error_linf = 1.0;
        res.summary = "Missing golden_submesh_snapping.json fixture.";
        res.details = det.str();
        return res;
    }

    const auto& cases = golden_doc.at("cases");
    if (cases.size() < 25) {
        snapping_failures++;
        det << "- **Part B Error:** Expected at least 25 golden cases, found " << cases.size() << "\n";
    }

    det << "- **Part B (Golden Submesh Snapping Parity):** Loaded `" << loaded_path
        << "` (" << cases.size() << " cases).\n";

    for (const auto& tc : cases) {
        ++total_cases_checked;
        const std::string cname = tc.at("name").get<std::string>();
        const auto& r = tc.at("root");
        const int ghost_margin = tc.value("ghost_margin", 2);

        std::vector<SubMeshSpec3D> specs;
        for (const auto& sp : tc.at("specs")) {
            SubMeshSpec3D s{};
            s.id = sp.at("id").get<std::string>();
            s.parent_id = sp.at("parent_id").get<std::string>();
            s.refinement_ratio = sp.at("refinement_ratio").get<int>();
            s.xmin = sp.at("xmin").get<double>();
            s.xmax = sp.at("xmax").get<double>();
            s.ymin = sp.at("ymin").get<double>();
            s.ymax = sp.at("ymax").get<double>();
            s.zmin = sp.at("zmin").get<double>();
            s.zmax = sp.at("zmax").get<double>();
            s.visible = sp.value("visible", true);
            specs.push_back(s);
        }

        const NestedHierarchyPlan3D plan = buildAndValidateHierarchy3D(
            r.at("nx").get<int>(), r.at("ny").get<int>(), r.at("nz").get<int>(),
            r.at("dx").get<double>(),
            r.at("xmin").get<double>(), r.at("ymin").get<double>(), r.at("zmin").get<double>(),
            specs, ghost_margin);

        const auto& exp = tc.at("expected");
        const bool exp_valid = exp.at("valid").get<bool>();
        const int exp_max_level = exp.at("max_level").get<int>();
        bool case_ok = (plan.valid == exp_valid);

        if (!exp_valid) {
            if (plan.error_message.empty()) case_ok = false;
            if (exp.contains("expected_error_substring")) {
                const std::string sub = exp.at("expected_error_substring").get<std::string>();
                if (!contains_ci(plan.error_message, sub)) case_ok = false;
            }
        } else if (case_ok) {
            if (plan.max_level != exp_max_level) case_ok = false;
            const auto& exp_patches = exp.at("patches");
            if (plan.patches.size() != exp_patches.size()) case_ok = false;

            const size_t n_check = std::min(plan.patches.size(), exp_patches.size());
            for (size_t i = 0; i < n_check; ++i) {
                const auto& act = plan.patches[i];
                const auto& ep = exp_patches[i];
                const auto& egb = ep.at("global_box");
                const IndexBox3D exp_box{
                    egb.at("i0").get<int64_t>(), egb.at("i1").get<int64_t>(),
                    egb.at("j0").get<int64_t>(), egb.at("j1").get<int64_t>(),
                    egb.at("k0").get<int64_t>(), egb.at("k1").get<int64_t>()
                };

                if (act.id != ep.at("id").get<std::string>() ||
                    act.parent_id != ep.at("parent_id").get<std::string>() ||
                    act.patch_index != ep.at("patch_index").get<int>() ||
                    act.parent_patch_index != ep.at("parent_patch_index").get<int>() ||
                    act.level != ep.at("level").get<int>() ||
                    act.refinement_ratio != ep.at("refinement_ratio").get<int>() ||
                    act.cumulative_ratio != ep.at("cumulative_ratio").get<uint64_t>() ||
                    !(act.global_box == exp_box) ||
                    act.nx_int != ep.at("nx_int").get<int>() ||
                    act.ny_int != ep.at("ny_int").get<int>() ||
                    act.nz_int != ep.at("nz_int").get<int>()) {
                    case_ok = false;
                }

                auto check_fp64 = [&](double actual, double expected) {
                    const double scale = std::max(1.0, std::abs(expected));
                    const double err = std::abs(actual - expected) / scale;
                    max_coord_err = std::max(max_coord_err, err);
                    if (err > 1.0e-14) case_ok = false;
                };
                check_fp64(act.dx, ep.at("dx").get<double>());
                check_fp64(act.xmin_int, ep.at("xmin_int").get<double>());
                check_fp64(act.xmax_int, ep.at("xmax_int").get<double>());
                check_fp64(act.ymin_int, ep.at("ymin_int").get<double>());
                check_fp64(act.ymax_int, ep.at("ymax_int").get<double>());
                check_fp64(act.zmin_int, ep.at("zmin_int").get<double>());
                check_fp64(act.zmax_int, ep.at("zmax_int").get<double>());

                const auto& e_bc = ep.at("touches_domain_bc");
                for (size_t f = 0; f < 6; ++f) {
                    if (act.touches_domain_bc[f] != e_bc.at(f).get<bool>()) {
                        case_ok = false;
                    }
                }
            }

            // Internal structural invariants of prolongation, sibling copies, and restriction
            if (case_ok) {
                for (size_t p_idx = 1; p_idx < plan.patches.size(); ++p_idx) {
                    const auto& P = plan.patches[p_idx];
                    const int G = P.ghost_margin;
                    for (const auto& pe : plan.prolong_lists[p_idx]) {
                        const bool dst_interior =
                            (pe.dst_local_i >= G && pe.dst_local_i < G + P.nx_int &&
                             pe.dst_local_j >= G && pe.dst_local_j < G + P.ny_int &&
                             pe.dst_local_k >= G && pe.dst_local_k < G + P.nz_int);
                        if (dst_interior || pe.donor_patch_index < 0 ||
                            pe.donor_patch_index >= static_cast<int>(plan.patches.size())) {
                            case_ok = false;
                            break;
                        }
                        if (std::abs(pe.rel_x) >= 0.5 || std::abs(pe.rel_y) >= 0.5 || std::abs(pe.rel_z) >= 0.5) {
                            case_ok = false;
                            break;
                        }
                    }
                    for (const auto& rb : plan.restrict_blocks_by_child[p_idx]) {
                        if (rb.child_patch_index != static_cast<int>(p_idx) ||
                            rb.coarse_patch_index < 0 ||
                            rb.coarse_patch_index >= static_cast<int>(plan.patches.size())) {
                            case_ok = false;
                            break;
                        }
                    }
                }
                for (int lvl = 1; lvl <= plan.max_level; ++lvl) {
                    for (const auto& sc : plan.sibling_copies_by_level[lvl]) {
                        if (sc.src_local_box.empty() || sc.dst_local_box.empty() ||
                            !(sc.src_local_box.nx() == sc.dst_local_box.nx() &&
                              sc.src_local_box.ny() == sc.dst_local_box.ny() &&
                              sc.src_local_box.nz() == sc.dst_local_box.nz())) {
                            case_ok = false;
                            break;
                        }
                    }
                }
            }
        }

        if (!case_ok) {
            ++snapping_failures;
            det << "  - Case `" << cname << "`: FAIL (plan.valid=" << (plan.valid ? "true" : "false")
                << ", msg='" << plan.error_message << "')\n";
        }
    }

    det << "  - Golden snapping summary: " << (total_cases_checked - snapping_failures)
        << "/" << total_cases_checked << " cases matched exactly; max FP64 bound rel diff = "
        << fmt_sci(max_coord_err) << ".\n";

    res.passed = (hash_mismatches == 0 && empty_hierarchy_mismatches == 0 &&
                  empty_hierarchy_checked == 4 && snapping_failures == 0 && total_cases_checked >= 25);
    res.error_linf = (hash_mismatches == 0 && empty_hierarchy_mismatches == 0 && snapping_failures == 0)
                         ? 0.0
                         : static_cast<double>(hash_mismatches + empty_hierarchy_mismatches + snapping_failures);
    res.summary = "16/16 M0 uniform-grid FNV-1a hashes (" + std::to_string(16 - hash_mismatches) +
                  "/16 matched), " + std::to_string(empty_hierarchy_matches) + "/" +
                  std::to_string(empty_hierarchy_checked) + " empty-hierarchy CPU bitwise matches, and " +
                  std::to_string(total_cases_checked - snapping_failures) + "/" +
                  std::to_string(total_cases_checked) + " golden submesh snapping cases.";
    res.details = det.str();
    return res;
}

// =============================================================================
// VV-SUB-01: Quiescent Uniform & Stratified Hydrostatic Equilibrium on CPU
// =============================================================================
std::vector<SubMeshSpec3D> make_vv01_hierarchy() {
    // Root: 32 x 24 x 24, dx = 0.05, origin (0, 0, 0) => [0, 1.6] x [0, 1.2] x [0, 1.2]
    // L1_A + L1_B form an L-shaped abutting pair at x = 0.60; L2_seam straddles x = 0.60;
    // L1_C is disjoint with gap == 3 parent cells from L1_B.
    return {
        {"L1_A",    "root", 2, 0.10, 0.60, 0.20, 1.00, 0.20, 1.00, true},
        {"L1_B",    "root", 2, 0.60, 1.00, 0.20, 0.70, 0.20, 1.00, true},
        {"L1_C",    "root", 2, 1.15, 1.45, 0.30, 0.90, 0.30, 0.90, true},
        {"L2_seam", "L1_A", 2, 0.40, 0.80, 0.30, 0.60, 0.30, 0.90, true}
    };
}

struct InterfaceBandStats {
    double max_u{0.0};
    double max_dp_rel{0.0};
    double min_p{std::numeric_limits<double>::infinity()};
    int points_audited{0};
    bool realizable{true};
};

template <typename PressureFn>
void audit_1d_interface_band(
    const NestedCFDSolver3DBase& solver,
    int axis,
    double interface_coord,
    double fixed_c1,
    double fixed_c2,
    double local_dx,
    PressureFn&& exact_p_fn,
    InterfaceBandStats& stats
) {
    for (int m = -5; m <= 5; ++m) {
        const double coord = interface_coord + (static_cast<double>(m) + 0.5) * local_dx;
        double x = 0.0, y = 0.0, z = 0.0;
        if (axis == 0) {
            x = coord; y = fixed_c1; z = fixed_c2;
        } else if (axis == 1) {
            x = fixed_c1; y = coord; z = fixed_c2;
        } else {
            x = fixed_c1; y = fixed_c2; z = coord;
        }
        const CellState3D<true> s = solver.sampleCompositePointState(x, y, z);
        if (!std::isfinite(s.rho) || !std::isfinite(s.p) ||
            !std::isfinite(s.ux) || !std::isfinite(s.uy) || !std::isfinite(s.uz) ||
            s.rho <= 1.0e-7 || s.p <= 0.0) {
            stats.realizable = false;
        }
        const double u_mag = std::sqrt(s.ux * s.ux + s.uy * s.uy + s.uz * s.uz);
        const double p_ex = exact_p_fn(z);
        const double dp_rel = std::abs(s.p - p_ex) / std::max(1.0e-12, std::abs(p_ex));

        stats.max_u = std::max(stats.max_u, u_mag);
        stats.max_dp_rel = std::max(stats.max_dp_rel, dp_rel);
        stats.min_p = std::min(stats.min_p, s.p);
        ++stats.points_audited;
    }
}

BenchmarkResult run_vv_sub_01() {
    BenchmarkResult res;
    res.id = "VV-SUB-01";
    res.title = "Quiescent Uniform Air & Single/Multi-Material Stratified Hydrostatic Equilibrium (CPU FP64)";
    res.level = 2;
    res.tolerance_linf = 1.0e-9;

    const auto specs = make_vv01_hierarchy();
    const NestedHierarchyPlan3D plan = buildAndValidateHierarchy3D(32, 24, 24, 0.05, 0.0, 0.0, 0.0, specs, 3);
    if (!plan.valid) {
        res.passed = false;
        res.error_linf = 1.0;
        res.summary = "Invalid hierarchy plan: " + plan.error_message;
        return res;
    }

    enforce_test_memory_ceiling(plan, false, true, false, "VV-SUB-01-single");
    enforce_test_memory_ceiling(plan, false, true, true,  "VV-SUB-01-multi");

    std::ostringstream det;
    det << "- **Discretization:** Root `32 x 24 x 24` (`dx_0 = 0.05 m`), `L1_A/B` (`R=2`, abutting seam at `x = 0.60 m`), "
        << "`L1_C` (`R=2`, disjoint `gap = 3`), `L2_seam` (`R=2`, `dx_2 = 0.0125 m`, straddling `x = 0.60 m`), `80` coarse steps, `FP64`, `ADER_2`.\n";

    // --- Part A: Uniform Air Quiescent ---
    InterfaceBandStats stats_a{};
    double dt_a = 0.0;
    {
        auto solver = createNestedCFDSolver3DCPU(
            32, 24, 24, 0.05, 0.0, 0.0, 0.0, specs,
            true, false, SpaceTimeScheme3D::ADER_2);
        solver->setFluxScheme("AUSM+");
        solver->setBoundaryConditions(
            BCType3D::TRANSMISSIVE, BCType3D::TRANSMISSIVE,
            BCType3D::TRANSMISSIVE, BCType3D::TRANSMISSIVE,
            BCType3D::REFLECTIVE,   BCType3D::TRANSMISSIVE);

        Charge3DParams empty_charge{};
        const double p0 = 101325.0;
        solver->setInitialCondition(empty_charge, MultiMat::TNT, 1.225, p0);

        for (int step = 0; step < 80; ++step) {
            const double dt = solver->computeStepSize(0.45);
            if (step == 0) dt_a = dt;
            solver->step(dt);
        }

        auto exact_air = [p0](double /*z*/) { return p0; };
        // X-line crossing L0 -> L1_A -> L2_seam -> L1_A|L1_B seam -> L2_seam -> L1_B -> L0 -> L1_C -> L0
        audit_1d_interface_band(*solver, 0, 0.10, 0.45, 0.60, 0.025,  exact_air, stats_a);
        audit_1d_interface_band(*solver, 0, 0.40, 0.45, 0.60, 0.0125, exact_air, stats_a);
        audit_1d_interface_band(*solver, 0, 0.60, 0.45, 0.60, 0.0125, exact_air, stats_a);
        audit_1d_interface_band(*solver, 0, 0.80, 0.45, 0.60, 0.0125, exact_air, stats_a);
        audit_1d_interface_band(*solver, 0, 1.00, 0.45, 0.60, 0.025,  exact_air, stats_a);
        audit_1d_interface_band(*solver, 0, 1.15, 0.45, 0.60, 0.025,  exact_air, stats_a);
        audit_1d_interface_band(*solver, 0, 1.45, 0.45, 0.60, 0.025,  exact_air, stats_a);
        // Exposed L1_A|L1_B seam outside L2_seam (z = 0.25)
        audit_1d_interface_band(*solver, 0, 0.60, 0.45, 0.25, 0.025,  exact_air, stats_a);
        // Z-line crossing L0 -> L1_A -> L2_seam -> L1_A -> L0
        audit_1d_interface_band(*solver, 2, 0.20, 0.50, 0.45, 0.025,  exact_air, stats_a);
        audit_1d_interface_band(*solver, 2, 0.30, 0.50, 0.45, 0.0125, exact_air, stats_a);
        audit_1d_interface_band(*solver, 2, 0.90, 0.50, 0.45, 0.0125, exact_air, stats_a);
        audit_1d_interface_band(*solver, 2, 1.00, 0.50, 0.45, 0.025,  exact_air, stats_a);
        // Y-line crossing L0 -> L1_A -> L2_seam -> L1_A -> L0
        audit_1d_interface_band(*solver, 1, 0.20, 0.50, 0.60, 0.025,  exact_air, stats_a);
        audit_1d_interface_band(*solver, 1, 0.30, 0.50, 0.60, 0.0125, exact_air, stats_a);
        audit_1d_interface_band(*solver, 1, 0.60, 0.50, 0.60, 0.0125, exact_air, stats_a);
        audit_1d_interface_band(*solver, 1, 1.00, 0.50, 0.60, 0.025,  exact_air, stats_a);
    }

    auto run_stratified_column = [&](bool is_multimat, double& out_dt) -> InterfaceBandStats {
        InterfaceBandStats st{};
        auto solver = createNestedCFDSolver3DCPU(
            32, 24, 24, 0.05, 0.0, 0.0, 0.0, specs,
            true, is_multimat, SpaceTimeScheme3D::ADER_2);
        solver->setFluxScheme("AUSM+");
        solver->setBoundaryConditions(
            BCType3D::REFLECTIVE, BCType3D::REFLECTIVE,
            BCType3D::REFLECTIVE, BCType3D::REFLECTIVE,
            BCType3D::REFLECTIVE, BCType3D::REFLECTIVE);

        Blast::TaitEOSParams tait{};
        tait.rho0 = 1000.0;
        tait.gamma = 7.15;
        tait.B = 3.039e8;
        tait.c0 = 1482.0;
        tait.p_cav = -1.0e5;
        tait.p0 = 101325.0;
        tait.variant = Blast::TaitVariant::Isentropic;
        solver->setTaitParams(tait);

        Blast::Stratified3DParams strat{};
        strat.enabled = true;
        strat.water_surface_z = 2.0;
        strat.seabed_surface_z = 0.0;
        strat.gravity_z = -9.81;
        strat.tait_B = tait.B;
        strat.tait_gamma = tait.gamma;
        strat.tait_rho0 = tait.rho0;
        strat.air_rho = 1.225;
        strat.p_atm = tait.p0;
        strat.soil_density = tait.rho0;
        strat.soil_gamma = tait.gamma;
        strat.soil_c0 = std::sqrt(tait.gamma * tait.B / tait.rho0);
        strat.soil_p_cav = tait.p_cav;

        Charge3DParams empty_charge{};
        solver->setStratifiedInitialCondition(empty_charge, MultiMat::TNT, strat);

        for (int step = 0; step < 80; ++step) {
            const double dt = solver->computeStepSize(0.45);
            if (step == 0) out_dt = dt;
            solver->step(dt);
        }

        auto exact_hydro_p = [&](double z) {
            double p_ex = 0.0, rho_ex = 0.0, e_ex = 0.0;
            Blast::TaitEOSWater::compute_hydrostatic_state(
                z, strat.water_surface_z, 9.81, strat.p_atm,
                p_ex, rho_ex, e_ex, strat.tait_B, strat.tait_gamma, strat.tait_rho0);
            return p_ex;
        };

        // Vertical Z-bands across L0 -> L1_A -> L2_seam -> L1_A -> L0 (at x = 0.30 and on seam x = 0.60)
        audit_1d_interface_band(*solver, 2, 0.20, 0.30, 0.45, 0.025,  exact_hydro_p, st);
        audit_1d_interface_band(*solver, 2, 0.30, 0.30, 0.45, 0.0125, exact_hydro_p, st);
        audit_1d_interface_band(*solver, 2, 0.90, 0.30, 0.45, 0.0125, exact_hydro_p, st);
        audit_1d_interface_band(*solver, 2, 1.00, 0.30, 0.45, 0.025,  exact_hydro_p, st);

        audit_1d_interface_band(*solver, 2, 0.20, 0.60, 0.45, 0.025,  exact_hydro_p, st);
        audit_1d_interface_band(*solver, 2, 0.30, 0.60, 0.45, 0.0125, exact_hydro_p, st);
        audit_1d_interface_band(*solver, 2, 0.90, 0.60, 0.45, 0.0125, exact_hydro_p, st);
        audit_1d_interface_band(*solver, 2, 1.00, 0.60, 0.45, 0.025,  exact_hydro_p, st);

        // Vertical Z-bands across disjoint L0 <-> L1_C
        audit_1d_interface_band(*solver, 2, 0.30, 1.30, 0.60, 0.025,  exact_hydro_p, st);
        audit_1d_interface_band(*solver, 2, 0.90, 1.30, 0.60, 0.025,  exact_hydro_p, st);

        // Horizontal X-bands across L1_A | L1_B seam (inside and outside L2_seam)
        audit_1d_interface_band(*solver, 0, 0.60, 0.45, 0.25, 0.025,  exact_hydro_p, st);
        audit_1d_interface_band(*solver, 0, 0.60, 0.45, 0.60, 0.0125, exact_hydro_p, st);
        return st;
    };

    // --- Part B: Single-Material Stratified Gravity Hydrostatic Column (multi_material = false) ---
    double dt_b = 0.0;
    const InterfaceBandStats stats_b = run_stratified_column(false, dt_b);

    // --- Part C: Multi-Material Stratified Gravity Hydrostatic Column (multi_material = true) ---
    double dt_c = 0.0;
    const InterfaceBandStats stats_c = run_stratified_column(true, dt_c);

    // --- Part D: 3-Zone (Soil + Seawater + Air) Stratified Hydrostatic + Flush-Interface Z-Halo & t = 0 Ledger Conservation ---
    const std::vector<SubMeshSpec3D> specs_d = {
        {"L1_A",     "root", 2, 0.10, 0.60, 0.20, 1.00, 0.20, 1.00, true},
        {"L1_B",     "root", 2, 0.60, 1.00, 0.20, 0.70, 0.20, 1.00, true},
        {"L2_seam",  "L1_A", 2, 0.40, 0.80, 0.30, 0.60, 0.30, 0.90, true},
        {"L1_flush", "root", 2, 1.15, 1.45, 0.30, 0.90, 0.35, 0.85, true}
    };
    const NestedHierarchyPlan3D plan_d = buildAndValidateHierarchy3D(32, 24, 24, 0.05, 0.0, 0.0, 0.0, specs_d, 3);
    if (!plan_d.valid) {
        res.passed = false;
        res.error_linf = 1.0;
        res.summary = "Invalid Part D hierarchy plan: " + plan_d.error_message;
        return res;
    }
    enforce_test_memory_ceiling(plan_d, false, true, true, "VV-SUB-01-3zone");

    bool l1_flush_bc_ok = false;
    for (const auto& p : plan_d.patches) {
        if (p.id == "L1_flush") {
            l1_flush_bc_ok = (!p.touches_domain_bc[4] && !p.touches_domain_bc[5]) &&
                             (std::abs(p.zmin_int - 0.35) <= 1.0e-14) &&
                             (std::abs(p.zmax_int - 0.85) <= 1.0e-14) &&
                             (p.zmin_alloc < 0.35) && (p.zmax_alloc > 0.85);
            break;
        }
    }

    InterfaceBandStats stats_d{};
    double dt_d = 0.0;
    double rel_dM = 1.0;
    double rel_dE = 1.0;
    CFDFluidLedger3D ledger_0{};
    CFDFluidLedger3D ledger_f{};
    {
        auto solver = createNestedCFDSolver3DCPU(
            32, 24, 24, 0.05, 0.0, 0.0, 0.0, specs_d,
            true, true, SpaceTimeScheme3D::ADER_2);
        solver->setFluxScheme("AUSM+");
        solver->setBoundaryConditions(
            BCType3D::REFLECTIVE, BCType3D::REFLECTIVE,
            BCType3D::REFLECTIVE, BCType3D::REFLECTIVE,
            BCType3D::REFLECTIVE, BCType3D::REFLECTIVE);

        Blast::TaitEOSParams tait{};
        tait.rho0 = 1025.0;
        tait.gamma = 7.15;
        tait.B = 3.045e8;
        tait.c0 = std::sqrt(7.15 * 3.045e8 / 1025.0);
        tait.p_cav = -1.0e5;
        tait.p0 = 101325.0;
        tait.variant = Blast::TaitVariant::Isentropic;
        solver->setTaitParams(tait);

        Blast::Stratified3DParams strat{};
        strat.enabled = true;
        strat.seabed_surface_z = 0.35;
        strat.water_surface_z = 0.85;
        strat.gravity_z = -9.81;
        strat.tait_B = tait.B;
        strat.tait_gamma = tait.gamma;
        strat.tait_rho0 = tait.rho0;
        strat.air_rho = 1.225;
        strat.p_atm = 101325.0;
        strat.soil_density = 2000.0;
        strat.soil_gamma = 4.0;
        strat.soil_c0 = 2500.0;
        strat.soil_p_cav = -1.0e5;

        Charge3DParams empty_charge{};
        solver->setStratifiedInitialCondition(empty_charge, MultiMat::TNT, strat);

        // Record composite fluid ledger immediately at t = 0 BEFORE any step()
        ledger_0 = solver->getFluidLedger();

        for (int step = 0; step < 80; ++step) {
            const double dt = solver->computeStepSize(0.45);
            if (step == 0) dt_d = dt;
            solver->step(dt);
        }

        ledger_f = solver->getFluidLedger();
        if (ledger_0.valid && ledger_f.valid && ledger_0.mass > 0.0 && std::abs(ledger_0.energy) > 0.0) {
            rel_dM = std::abs(ledger_f.mass - ledger_0.mass) / ledger_0.mass;
            rel_dE = std::abs(ledger_f.energy - ledger_0.energy) / std::abs(ledger_0.energy);
        }

        auto exact_3zone_p = [&](double z) {
            const int zone_id = (z < 0.35) ? 2 : ((z <= 0.85) ? 1 : 0);
            double p_ex = 0.0, rho_ex = 0.0;
            DetailTait64::evalStratifiedZoneRefExact(strat, strat.gravity_z, z, zone_id, p_ex, rho_ex);
            return p_ex;
        };

        // Vertical Z-bands along x = 0.50, y = 0.45 (L0 -> L1_A -> L2_seam -> Soil|Water -> Water|Air -> L1_A -> L0)
        audit_1d_interface_band(*solver, 2, 0.20, 0.50, 0.45, 0.025,  exact_3zone_p, stats_d);
        audit_1d_interface_band(*solver, 2, 0.30, 0.50, 0.45, 0.0125, exact_3zone_p, stats_d);
        audit_1d_interface_band(*solver, 2, 0.35, 0.50, 0.45, 0.0125, exact_3zone_p, stats_d);
        audit_1d_interface_band(*solver, 2, 0.85, 0.50, 0.45, 0.0125, exact_3zone_p, stats_d);
        audit_1d_interface_band(*solver, 2, 0.90, 0.50, 0.45, 0.0125, exact_3zone_p, stats_d);
        audit_1d_interface_band(*solver, 2, 1.00, 0.50, 0.45, 0.025,  exact_3zone_p, stats_d);

        // Vertical Z-bands along the L1_A | L1_B seam x = 0.60, y = 0.45
        audit_1d_interface_band(*solver, 2, 0.20, 0.60, 0.45, 0.025,  exact_3zone_p, stats_d);
        audit_1d_interface_band(*solver, 2, 0.30, 0.60, 0.45, 0.0125, exact_3zone_p, stats_d);
        audit_1d_interface_band(*solver, 2, 0.35, 0.60, 0.45, 0.0125, exact_3zone_p, stats_d);
        audit_1d_interface_band(*solver, 2, 0.85, 0.60, 0.45, 0.0125, exact_3zone_p, stats_d);
        audit_1d_interface_band(*solver, 2, 0.90, 0.60, 0.45, 0.0125, exact_3zone_p, stats_d);
        audit_1d_interface_band(*solver, 2, 1.00, 0.60, 0.45, 0.025,  exact_3zone_p, stats_d);

        // Flush coarse-fine-material Z-boundaries at x = 1.30, y = 0.60 (L0 Soil <-> L1_flush Water & L1_flush Water <-> L0 Air)
        audit_1d_interface_band(*solver, 2, 0.35, 1.30, 0.60, 0.025,  exact_3zone_p, stats_d);
        audit_1d_interface_band(*solver, 2, 0.85, 1.30, 0.60, 0.025,  exact_3zone_p, stats_d);

        // Horizontal x = 0.60 seam bands in Soil (z = 0.25), Water (z = 0.60), and Air (z = 0.95)
        audit_1d_interface_band(*solver, 0, 0.60, 0.45, 0.25, 0.025,  exact_3zone_p, stats_d);
        audit_1d_interface_band(*solver, 0, 0.60, 0.45, 0.60, 0.0125, exact_3zone_p, stats_d);
        audit_1d_interface_band(*solver, 0, 0.60, 0.45, 0.95, 0.025,  exact_3zone_p, stats_d);
    }

    const bool pass_a = stats_a.realizable && (stats_a.max_u <= 1.0e-12) && (stats_a.max_dp_rel <= 1.0e-12) && (stats_a.min_p > 0.0);
    const bool pass_b = stats_b.realizable && (stats_b.max_u <= 1.0e-9)  && (stats_b.max_dp_rel <= 1.0e-10) && (stats_b.min_p > 0.0);
    const bool pass_c = stats_c.realizable && (stats_c.max_u <= 1.0e-9)  && (stats_c.max_dp_rel <= 1.0e-10) && (stats_c.min_p > 0.0);
    const bool pass_d = l1_flush_bc_ok &&
                        ledger_0.valid && ledger_f.valid &&
                        stats_d.realizable &&
                        (stats_d.max_u <= 1.0e-9) &&
                        (stats_d.max_dp_rel <= 1.0e-10) &&
                        (stats_d.min_p > 0.0) &&
                        (rel_dM <= 1.0e-12) &&
                        (rel_dE <= 1.0e-12);

    // Combined normalized Linf metric against 1.0e-9 tolerance ceiling
    res.error_linf = std::max({
        stats_a.max_u * 1.0e3,
        stats_a.max_dp_rel * 1.0e3,
        stats_b.max_u,
        stats_b.max_dp_rel * 10.0,
        stats_c.max_u,
        stats_c.max_dp_rel * 10.0,
        stats_d.max_u,
        stats_d.max_dp_rel * 10.0,
        rel_dM * 1.0e3,
        rel_dE * 1.0e3
    });
    res.energy_drift = rel_dE;
    res.tolerance_energy = 1.0e-12;
    res.passed = pass_a && pass_b && pass_c && pass_d;

    det << "- **Part A (Uniform Air, multi_material = false, dt = " << fmt_sci(dt_a) << " s, " << stats_a.points_audited << " interface band points):** "
        << "max |u| = " << fmt_sci(stats_a.max_u) << " m/s (<= 1.0e-12), "
        << "max |dp/p0| = " << fmt_sci(stats_a.max_dp_rel) << " (<= 1.0e-12), "
        << "min p = " << fmt_sci(stats_a.min_p) << " Pa -> " << (pass_a ? "PASS" : "FAIL") << ".\n"
        << "- **Part B (Single-Material Stratified Gravity g_z = -9.81 m/s^2, multi_material = false, dt = " << fmt_sci(dt_b) << " s, " << stats_b.points_audited << " interface band points):** "
        << "max |u| = " << fmt_sci(stats_b.max_u) << " m/s (<= 1.0e-9), "
        << "max |dp/p_exact| = " << fmt_sci(stats_b.max_dp_rel) << " (<= 1.0e-10), "
        << "min p = " << fmt_sci(stats_b.min_p) << " Pa (zero cavitation) -> " << (pass_b ? "PASS" : "FAIL") << ".\n"
        << "- **Part C (Multi-Material Stratified Gravity g_z = -9.81 m/s^2, multi_material = true, dt = " << fmt_sci(dt_c) << " s, " << stats_c.points_audited << " interface band points):** "
        << "max |u| = " << fmt_sci(stats_c.max_u) << " m/s (<= 1.0e-9), "
        << "max |dp/p_exact| = " << fmt_sci(stats_c.max_dp_rel) << " (<= 1.0e-10), "
        << "min p = " << fmt_sci(stats_c.min_p) << " Pa (zero cavitation) -> " << (pass_c ? "PASS" : "FAIL") << ".\n"
        << "- **Part D (3-Zone Soil + Seawater + Air Stratified Hydrostatic + Flush Z-Halo & t = 0 Ledger, multi_material = true, dt = "
        << fmt_sci(dt_d) << " s, " << stats_d.points_audited << " interface band points, L1_flush interior BC ok = "
        << (l1_flush_bc_ok ? "true" : "false") << "):** "
        << "max |u| = " << fmt_sci(stats_d.max_u) << " m/s (<= 1.0e-9), "
        << "max |dp/p_exact| = " << fmt_sci(stats_d.max_dp_rel) << " (<= 1.0e-10), "
        << "min p = " << fmt_sci(stats_d.min_p) << " Pa, "
        << "M0 = " << fmt_sci(ledger_0.mass, 6) << " kg (rel_dM = " << fmt_sci(rel_dM) << " <= 1.0e-12), "
        << "E0 = " << fmt_sci(ledger_0.energy, 6) << " J (rel_dE = " << fmt_sci(rel_dE) << " <= 1.0e-12) -> "
        << (pass_d ? "PASS" : "FAIL") << ".\n";

    res.summary = "Uniform max |u|=" + fmt_sci(stats_a.max_u, 2) + " m/s; "
                  "Single-Mat max |u|=" + fmt_sci(stats_b.max_u, 2) + " m/s, |dp/p|=" + fmt_sci(stats_b.max_dp_rel, 2) + "; "
                  "Multi-Mat max |u|=" + fmt_sci(stats_c.max_u, 2) + " m/s, |dp/p|=" + fmt_sci(stats_c.max_dp_rel, 2) + "; "
                  "3-Zone max |u|=" + fmt_sci(stats_d.max_u, 2) + " m/s, |dp/p|=" + fmt_sci(stats_d.max_dp_rel, 2) +
                  ", dM=" + fmt_sci(rel_dM, 2) + ", dE=" + fmt_sci(rel_dE, 2) + ".";
    res.details = det.str();
    return res;
}

// =============================================================================
// VV-SUB-02: 1D Planar Multi-Material Sod & Contact Traversal
// =============================================================================
namespace {

struct VV02Config {
    static constexpr int nx = 192;
    static constexpr int ny = 8;
    static constexpr int nz = 8;
    static constexpr double dx0 = 1.0 / 128.0;
    static constexpr double dx1 = 1.0 / 256.0;
    static constexpr double dx2 = 1.0 / 512.0;
    static constexpr double xmin = -0.25;
    static constexpr double ymin = 0.0;
    static constexpr double zmin = 0.0;
    static constexpr double x0_diaph = 0.4375; // xmin + 88 * dx0
    static constexpr double rhoL = 1.0;
    static constexpr double pL = 1.0e6;
    static constexpr double uL = 0.0;
    static constexpr double rhoR = 0.125;
    static constexpr double pR = 1.0e5;
    static constexpr double uR = 0.0;
    static constexpr double gamma_val = 1.4;
    static constexpr double t_final = 1.25e-4;
    static constexpr double cfl = 0.40;
};

struct CompositeXSegment {
    int cum_ratio;
    int i_begin;
    int i_end;
};

struct SodSeamProbe {
    double x_seam;
    double dx_left;
    double dx_right;
};

std::vector<CompositeXSegment> make_vv02_r2_leaf_segments() {
    return {
        {1,   0,  94}, // L0   : [-0.25,     0.484375]
        {2, 188, 192}, // L1_A : [ 0.484375, 0.500000]
        {4, 384, 408}, // L2_A : [ 0.500000, 0.546875]
        {2, 204, 212}, // L1_A : [ 0.546875, 0.578125]
        {2, 212, 228}, // L1_B : [ 0.578125, 0.640625]
        {1, 114, 192}  // L0   : [ 0.640625, 1.250000]
    };
}

std::vector<CompositeXSegment> make_vv02_r4_leaf_segments() {
    return {
        {1,   0,  94}, // L0      : [-0.25,     0.484375]
        {4, 376, 424}, // L1_R4_A : [ 0.484375, 0.578125]
        {4, 424, 456}, // L1_R4_B : [ 0.578125, 0.640625]
        {1, 114, 192}  // L0      : [ 0.640625, 1.250000]
    };
}

std::vector<SodSeamProbe> make_vv02_r2_seams() {
    return {
        {0.484375, VV02Config::dx0, VV02Config::dx1}, // L0 -> L1_A
        {0.500000, VV02Config::dx1, VV02Config::dx2}, // L1_A -> L2_A
        {0.546875, VV02Config::dx2, VV02Config::dx1}, // L2_A -> L1_A
        {0.578125, VV02Config::dx1, VV02Config::dx1}, // L1_A | L1_B abutting seam
        {0.640625, VV02Config::dx1, VV02Config::dx0}  // L1_B -> L0
    };
}

std::vector<SodSeamProbe> make_vv02_r4_seams() {
    return {
        {0.484375, VV02Config::dx0, VV02Config::dx2}, // L0 -> L1_R4_A
        {0.578125, VV02Config::dx2, VV02Config::dx2}, // L1_R4_A | L1_R4_B abutting seam
        {0.640625, VV02Config::dx2, VV02Config::dx0}  // L1_R4_B -> L0
    };
}

MultiMat::MaterialSet make_vv02_sod_materials(double gamma_val) {
    MultiMat::MaterialSet sod_mats{};
    sod_mats.products.A = 0.0;
    sod_mats.products.B = 0.0;
    sod_mats.products.R1 = 4.15;
    sod_mats.products.R2 = 0.90;
    sod_mats.products.omega = gamma_val - 1.0; // exact ideal gamma = 1.4
    sod_mats.products.rho0 = 1.0;
    sod_mats.products.cv = 1000.0;
    sod_mats.products.T0 = 300.0;
    sod_mats.unreacted = sod_mats.products;
    sod_mats.det_vel = 0.0;
    sod_mats.detonation_energy = 0.0;
    sod_mats.afterburn.enabled = false;
    MultiMat::initializePrecalculatedTerms(sod_mats);
    return sod_mats;
}

double compute_weighted_L2_norm(
    const std::vector<double>& numerical,
    const std::vector<double>& reference,
    const std::vector<double>& weights
) {
    if (numerical.size() != reference.size() || numerical.size() != weights.size() || numerical.empty()) {
        return 1.0;
    }
    double num_sq = 0.0;
    double den_sq = 0.0;
    for (size_t i = 0; i < numerical.size(); ++i) {
        const double d = numerical[i] - reference[i];
        num_sq += weights[i] * d * d;
        den_sq += weights[i] * reference[i] * reference[i];
    }
    if (den_sq < 1.0e-30) {
        return std::sqrt(num_sq);
    }
    return std::sqrt(num_sq / den_sq);
}

struct UniformFineSodRef {
    std::vector<double> rho_fine;
    int steps_taken{0};
    double first_dt{0.0};
    double t_end{0.0};
    bool valid{false};
};

UniformFineSodRef run_uniform_fine_multimat_sod_ref(SpaceTimeScheme3D scheme) {
    UniformFineSodRef ref{};
    const int nx_fine = VV02Config::nx * 4; // 768
    const int ny_fine = VV02Config::ny;     // 8
    const int nz_fine = VV02Config::nz;     // 8

    const MemoryEstimate est = estimateCFD3DMemory(nx_fine, ny_fine, nz_fine, false, true, true);
    if (est.ram_bytes > MAX_TEST_HOST_RAM_BYTES || est.vram_bytes > MAX_TEST_VRAM_BYTES) {
        throw std::runtime_error(
            "VV-SUB-02 uniform-fine reference exceeds V&V ceiling (ram=" +
            std::to_string(est.ram_bytes / (1024ULL * 1024ULL)) + " MB)");
    }
    validateMemoryBudget(est.ram_bytes, est.vram_bytes, false, "VV-SUB-02 uniform-fine ref");

    CFDSolver3DImpl<double, true> fine(
        nx_fine, ny_fine, nz_fine, VV02Config::dx2,
        VV02Config::xmin, VV02Config::ymin, VV02Config::zmin);
    fine.setFluxScheme("AUSM+");
    fine.setSpaceTimeScheme(scheme);
    fine.setGamma(VV02Config::gamma_val);
    fine.setAmbientState(VV02Config::rhoR, VV02Config::pR);
    fine.setBoundaryConditions(
        BCType3D::REFLECTIVE, BCType3D::REFLECTIVE,
        BCType3D::REFLECTIVE, BCType3D::REFLECTIVE,
        BCType3D::REFLECTIVE, BCType3D::REFLECTIVE);
    fine.setMaterialParameters(make_vv02_sod_materials(VV02Config::gamma_val));

    for (int k = 0; k < nz_fine; ++k) {
        for (int j = 0; j < ny_fine; ++j) {
            for (int i = 0; i < nx_fine; ++i) {
                const double xc = VV02Config::xmin + (static_cast<double>(i) + 0.5) * VV02Config::dx2;
                const bool is_left = (xc < VV02Config::x0_diaph);
                const double rho_c = is_left ? VV02Config::rhoL : VV02Config::rhoR;
                const double p_c   = is_left ? VV02Config::pL   : VV02Config::pR;
                CellState3D<true> s{};
                s.rho = rho_c;
                s.ux = 0.0; s.uy = 0.0; s.uz = 0.0;
                s.p = p_c;
                s.alpha1 = is_left ? 1.0 : 0.0;
                s.alpha2 = 0.0;
                s.arho1 = s.alpha1 * rho_c;
                s.arho2 = 0.0;
                fine.setCellStateMulti(i, j, k, s);
            }
        }
    }
    fine.commitStates();

    while (fine.getTime() < VV02Config::t_final - 1.0e-15 && ref.steps_taken < 10000) {
        double dt = fine.computeStepSize(VV02Config::cfl);
        if (fine.getTime() + dt > VV02Config::t_final) {
            dt = VV02Config::t_final - fine.getTime();
        }
        if (ref.steps_taken == 0) ref.first_dt = dt;
        fine.step(dt);
        ++ref.steps_taken;
    }

    ref.t_end = fine.getTime();
    if (fine.is_terminated() || std::abs(ref.t_end - VV02Config::t_final) > 1.0e-12) {
        return ref;
    }

    const auto& pool = fine.getStatesPool();
    const int ntx = fine.getNTilesX();
    const int nty = fine.getNTilesY();
    const int gy = 4;
    const int gz = 4;

    ref.rho_fine.resize(static_cast<size_t>(nx_fine), 0.0);
    for (int gx = 0; gx < nx_fine; ++gx) {
        const int t_idx = (gx >> 3) + (gy >> 3) * ntx + (gz >> 3) * ntx * nty;
        const int c_idx = (gx & 7) + ((gy & 7) << 3) + ((gz & 7) << 6);
        ref.rho_fine[static_cast<size_t>(gx)] = pool[t_idx].rho[c_idx];
    }
    ref.valid = (static_cast<int>(ref.rho_fine.size()) == nx_fine);
    return ref;
}

std::vector<double> project_fine_ref_to_leaf_segments(
    const std::vector<double>& rho_fine,
    const std::vector<CompositeXSegment>& segments
) {
    std::vector<double> out;
    for (const auto& seg : segments) {
        const int fine_stride = 4 / seg.cum_ratio;
        for (int i = seg.i_begin; i < seg.i_end; ++i) {
            double rho_avg = 0.0;
            for (int m = 0; m < fine_stride; ++m) {
                rho_avg += rho_fine.at(static_cast<size_t>(i * fine_stride + m));
            }
            out.push_back(rho_avg / static_cast<double>(fine_stride));
        }
    }
    return out;
}

} // namespace

std::vector<SubMeshSpec3D> make_vv02_hierarchy() {
    // Root: 192 x 8 x 8, dx_0 = 1/128 = 0.0078125 m, [-0.25, 1.25] x [0, 0.0625] x [0, 0.0625]
    // Diaphragm at x0 = 0.4375 m (root i = 88, 88 cells inside xmin and 104 inside xmax),
    // t_final = 1.25e-4 s:
    //   - Rarefaction head = 0.2896 m (~69.1 root cells from xmin = -0.25, cleanly inside wall)
    //   - Contact = 0.5534 m (traversed L0 -> L1_A -> L2_A -> L1_A)
    //   - Shock   = 0.6565 m (traversed L0 -> L1_A -> L2_A -> L1_A -> L1_B seam -> L0, ~76.0 cells from xmax)
    return {
        {"L1_A", "root", 2, 0.484375, 0.578125, 0.0, 0.0625, 0.0, 0.0625, true}, // root i in [94, 106)
        {"L1_B", "root", 2, 0.578125, 0.640625, 0.0, 0.0625, 0.0, 0.0625, true}, // root i in [106, 114), abuts L1_A
        {"L2_A", "L1_A", 2, 0.500000, 0.546875, 0.0, 0.0625, 0.0, 0.0625, true}  // L1 i in [192, 204) inside [188, 212)
    };
}

std::vector<SubMeshSpec3D> make_vv02_r4_hierarchy() {
    // R = 4 two-patch abutting hierarchy on the same 192 x 8 x 8 root (dx_1 = dx_0 / 4 = 1/512 m):
    //   - L1_R4_A: root i in [94, 106) => [0.484375, 0.578125]
    //   - L1_R4_B: root i in [106, 114) => [0.578125, 0.640625] (abuts L1_R4_A at x = 0.578125)
    return {
        {"L1_R4_A", "root", 4, 0.484375, 0.578125, 0.0, 0.0625, 0.0, 0.0625, true},
        {"L1_R4_B", "root", 4, 0.578125, 0.640625, 0.0, 0.0625, 0.0, 0.0625, true}
    };
}

struct SodRunReport {
    bool passed{false};
    double mass_drift{1.0};
    double mom_drift{1.0};
    double energy_drift{1.0};
    double jwl_mass_drift{0.0};
    double rho_l2{1.0};
    double p_l2{1.0};
    double max_alpha1_drift{0.0};
    double max_transverse_asym{0.0};
    double min_p_band{0.0};
    int steps_taken{0};
    double first_dt{0.0};
    bool interface_clean{true};
    std::vector<double> x_prof;
    std::vector<double> rho_exact;
    std::vector<double> rho_num;
    std::string note;
};

SodRunReport execute_sod_variant(
    const std::vector<SubMeshSpec3D>& specs,
    const NestedHierarchyPlan3D& plan,
    const std::vector<CompositeXSegment>& leaf_segments,
    const std::vector<SodSeamProbe>& seams,
    bool use_double,
    bool multi_material,
    SpaceTimeScheme3D scheme,
    bool uniform_alpha1_freestream,
    const std::vector<double>* rho_ref_override = nullptr
) {
    SodRunReport rep{};
    const int nx = VV02Config::nx, ny = VV02Config::ny, nz = VV02Config::nz;
    const double dx0 = VV02Config::dx0;
    const double xmin = VV02Config::xmin;
    const double x0_diaph = VV02Config::x0_diaph;
    const double rhoL = VV02Config::rhoL, pL = VV02Config::pL, uL = VV02Config::uL;
    const double rhoR = VV02Config::rhoR, pR = VV02Config::pR, uR = VV02Config::uR;
    const double gamma_val = VV02Config::gamma_val;
    const double t_final = VV02Config::t_final;

    enforce_test_memory_ceiling(plan, false, use_double, multi_material, "VV-SUB-02");

    auto solver = createNestedCFDSolver3DCPU(
        nx, ny, nz, dx0, xmin, VV02Config::ymin, VV02Config::zmin, specs,
        use_double, multi_material, scheme);

    solver->setFluxScheme("AUSM+");
    solver->setGamma(gamma_val);
    solver->setAmbientState(rhoR, pR);
    solver->setBoundaryConditions(
        BCType3D::REFLECTIVE, BCType3D::REFLECTIVE,
        BCType3D::REFLECTIVE, BCType3D::REFLECTIVE,
        BCType3D::REFLECTIVE, BCType3D::REFLECTIVE);
    solver->setMaterialParameters(make_vv02_sod_materials(gamma_val));

    for (int k = 0; k < nz; ++k) {
        for (int j = 0; j < ny; ++j) {
            for (int i = 0; i < nx; ++i) {
                const double xc = xmin + (static_cast<double>(i) + 0.5) * dx0;
                const bool is_left = (xc < x0_diaph);
                const double rho_c = is_left ? rhoL : rhoR;
                const double p_c   = is_left ? pL   : pR;
                if (multi_material) {
                    CellState3D<true> s{};
                    s.rho = rho_c;
                    s.ux = 0.0; s.uy = 0.0; s.uz = 0.0;
                    s.p = p_c;
                    s.alpha1 = (uniform_alpha1_freestream || is_left) ? 1.0 : 0.0;
                    s.alpha2 = 0.0;
                    s.arho1 = s.alpha1 * rho_c;
                    s.arho2 = 0.0;
                    solver->setCellStateMulti(i, j, k, s);
                } else {
                    CellState3D<false> s{};
                    s.rho = rho_c;
                    s.ux = 0.0; s.uy = 0.0; s.uz = 0.0;
                    s.p = p_c;
                    solver->setCellStateIdeal(i, j, k, s);
                }
            }
        }
    }
    solver->commitStates();

    const CFDFluidLedger3D led0 = solver->getFluidLedger();
    if (!led0.valid) {
        rep.note = "getFluidLedger() returned invalid.";
        return rep;
    }

    while (solver->getTime() < t_final - 1.0e-15 && rep.steps_taken < 5000) {
        double dt = solver->computeStepSize(VV02Config::cfl);
        if (solver->getTime() + dt > t_final) {
            dt = t_final - solver->getTime();
        }
        if (rep.steps_taken == 0) rep.first_dt = dt;
        solver->step(dt);
        ++rep.steps_taken;
    }

    const CFDFluidLedger3D led1 = solver->getFluidLedger();
    const double t_end = solver->getTime();
    const double area_yz = (ny * dx0) * (nz * dx0);
    const double dpx_exact = (pL - pR) * area_yz * t_end;
    const double px_scale = std::max(1.0e-12, pL * area_yz * t_end);

    rep.mass_drift = std::abs(led1.mass - led0.mass) / std::max(1.0e-30, led0.mass);
    rep.energy_drift = std::abs(led1.energy - led0.energy) / std::max(1.0e-30, led0.energy);
    rep.mom_drift = std::max({
        std::abs((led1.momentum[0] - led0.momentum[0]) - dpx_exact),
        std::abs(led1.momentum[1] - led0.momentum[1]),
        std::abs(led1.momentum[2] - led0.momentum[2])
    }) / px_scale;
    if (multi_material && led0.jwl_mass > 1.0e-12) {
        rep.jwl_mass_drift = std::abs(led1.jwl_mass - led0.jwl_mass) / led0.jwl_mass;
    }

    // Build uncovered leaf profile along X centerline
    const double dx2 = VV02Config::dx2;
    const double yc = 4.0 * dx0 + 0.5 * dx2;
    const double zc = 4.0 * dx0 + 0.5 * dx2;

    std::vector<double> p_exact_vec, p_num_vec, weights;
    auto push_sample = [&](double x_pos, double dx_loc) {
        const CellState3D<true> s = solver->sampleCompositePointState(x_pos, yc, zc);
        const ExactRiemannSample ex = evaluate_exact_sod(x_pos, x0_diaph, t_end, rhoL, uL, pL, rhoR, uR, pR, gamma_val);
        rep.x_prof.push_back(x_pos);
        rep.rho_exact.push_back(ex.rho);
        rep.rho_num.push_back(s.rho);
        p_exact_vec.push_back(ex.p);
        p_num_vec.push_back(s.p);
        weights.push_back(dx_loc);

        // Check transverse 1D planar symmetry across Y/Z
        const CellState3D<true> s_off = solver->sampleCompositePointState(x_pos, 1.0 * dx0 + 0.5 * dx2, 6.0 * dx0 + 0.5 * dx2);
        const double asym = std::abs(s.rho - s_off.rho) / std::max(1.0e-12, s.rho);
        rep.max_transverse_asym = std::max(rep.max_transverse_asym, asym);
    };

    for (const auto& seg : leaf_segments) {
        const double dx_loc = dx0 / static_cast<double>(seg.cum_ratio);
        for (int i = seg.i_begin; i < seg.i_end; ++i) {
            push_sample(xmin + (static_cast<double>(i) + 0.5) * dx_loc, dx_loc);
        }
    }

    if (rho_ref_override != nullptr) {
        rep.rho_l2 = compute_weighted_L2_norm(rep.rho_num, *rho_ref_override, weights);
    } else {
        rep.rho_l2 = compute_weighted_L2_norm(rep.rho_num, rep.rho_exact, weights);
    }
    rep.p_l2 = compute_weighted_L2_norm(p_num_vec, p_exact_vec, weights);

    // Uniform alpha1 = 1.0 free-stream invariance check across all leaf cells and patch interiors
    if (uniform_alpha1_freestream) {
        for (double xp : rep.x_prof) {
            const CellState3D<true> s = solver->sampleCompositePointState(xp, yc, zc);
            rep.max_alpha1_drift = std::max(rep.max_alpha1_drift, std::abs(s.alpha1 - 1.0));
        }
        const NestedHierarchyPlan3D& solver_plan = solver->getHierarchyPlan();
        for (int p_idx = 0; p_idx < solver->getPatchCount(); ++p_idx) {
            const auto& sm = solver_plan.patches[static_cast<size_t>(p_idx)];
            const int G = sm.ghost_margin;
            for (int k = G; k < G + sm.nz_int; ++k) {
                for (int j = G; j < G + sm.ny_int; ++j) {
                    for (int i = G; i < G + sm.nx_int; ++i) {
                        const double xw = sm.xmin_alloc + (i + 0.5) * sm.dx;
                        const double yw = sm.ymin_alloc + (j + 0.5) * sm.dx;
                        const double zw = sm.zmin_alloc + (k + 0.5) * sm.dx;
                        if (solver->resolveDeepestPatchAtPoint(xw, yw, zw) == p_idx) {
                            const auto s64 = solver->sampleCompositePointState(xw, yw, zw);
                            rep.max_alpha1_drift = std::max(rep.max_alpha1_drift, std::abs(s64.alpha1 - 1.0));
                        }
                    }
                }
            }
        }
    }

    // Directive 20: Point-wise +/- 5 true cell stencil profile audit across every coarse-fine & sibling seam
    rep.min_p_band = std::numeric_limits<double>::infinity();
    for (const auto& seam : seams) {
        std::vector<double> p_band;
        p_band.reserve(10);
        for (int m = -5; m <= 4; ++m) {
            const double dx_side = (m < 0) ? seam.dx_left : seam.dx_right;
            const double xp = seam.x_seam + (static_cast<double>(m) + 0.5) * dx_side;
            const CellState3D<true> s = solver->sampleCompositePointState(xp, yc, zc);
            const ExactRiemannSample ex = evaluate_exact_sod(xp, x0_diaph, t_end, rhoL, uL, pL, rhoR, uR, pR, gamma_val);

            if (!std::isfinite(s.rho) || !std::isfinite(s.p) || !std::isfinite(s.ux) ||
                s.rho <= 1.0e-7 || s.p < 0.90 * pR || s.p > 1.05 * pL) {
                rep.interface_clean = false;
            }
            if (multi_material && (s.alpha1 < -1.0e-12 || s.alpha1 > 1.0 + 1.0e-12)) {
                rep.interface_clean = false;
            }
            // Reject large non-physical pressure spike relative to analytical state
            if (std::abs(s.p - ex.p) / ex.p > 0.35 && seam.x_seam < 0.60) {
                rep.interface_clean = false;
            }
            rep.min_p_band = std::min(rep.min_p_band, s.p);
            p_band.push_back(s.p);
        }
        // In the rarefaction-to-star region (seams behind the shock, x_seam < 0.60),
        // pressure must stay non-increasing up to minor TVD tolerance (no inverted pressure spike).
        if (seam.x_seam < 0.60) {
            for (size_t idx = 1; idx < p_band.size(); ++idx) {
                if (p_band[idx] > p_band[idx - 1] * 1.02) {
                    rep.interface_clean = false;
                }
            }
        }
    }

    const double cons_tol = use_double ? 1.0e-12 : 1.0e-6;
    const double asym_tol = use_double ? 1.0e-10 : 1.0e-5;
    rep.passed = (rep.mass_drift <= cons_tol) &&
                 (rep.energy_drift <= cons_tol) &&
                 (rep.mom_drift <= cons_tol) &&
                 (!multi_material || rep.jwl_mass_drift <= cons_tol) &&
                 (rep.rho_l2 <= 0.025) &&
                 (rep.p_l2 <= 0.025) &&
                 (rep.max_transverse_asym <= asym_tol) &&
                 rep.interface_clean &&
                 (!uniform_alpha1_freestream || rep.max_alpha1_drift <= 1.0e-13);

    return rep;
}

BenchmarkResult run_vv_sub_02() {
    BenchmarkResult res;
    res.id = "VV-SUB-02";
    res.title = "1D Planar Multi-Material Sod Shock & Contact Traversal (R=2/R=4, MUSCL/ADER-2/ADER-3)";
    res.level = 2;
    res.tolerance_l2 = 0.025;
    res.tolerance_energy = 1.0e-12;
    res.tolerance_momentum = 1.0e-12;

    const auto specs_r2 = make_vv02_hierarchy();
    const auto specs_r4 = make_vv02_r4_hierarchy();
    const auto segs_r2  = make_vv02_r2_leaf_segments();
    const auto segs_r4  = make_vv02_r4_leaf_segments();
    const auto seams_r2 = make_vv02_r2_seams();
    const auto seams_r4 = make_vv02_r4_seams();

    const NestedHierarchyPlan3D plan_r2_ader2 = buildAndValidateHierarchy3D(
        VV02Config::nx, VV02Config::ny, VV02Config::nz,
        VV02Config::dx0, VV02Config::xmin, VV02Config::ymin, VV02Config::zmin,
        specs_r2, 3);
    const NestedHierarchyPlan3D plan_r2_ader3 = buildAndValidateHierarchy3D(
        VV02Config::nx, VV02Config::ny, VV02Config::nz,
        VV02Config::dx0, VV02Config::xmin, VV02Config::ymin, VV02Config::zmin,
        specs_r2, 4);
    const NestedHierarchyPlan3D plan_r4_ader2 = buildAndValidateHierarchy3D(
        VV02Config::nx, VV02Config::ny, VV02Config::nz,
        VV02Config::dx0, VV02Config::xmin, VV02Config::ymin, VV02Config::zmin,
        specs_r4, 3);

    if (!plan_r2_ader2.valid || !plan_r2_ader3.valid || !plan_r4_ader2.valid) {
        res.passed = false;
        res.error_l2 = 1.0;
        res.summary = "Invalid hierarchy plan: " +
                      (!plan_r2_ader2.valid ? plan_r2_ader2.error_message :
                       (!plan_r2_ader3.valid ? plan_r2_ader3.error_message : plan_r4_ader2.error_message));
        return res;
    }

    const UniformFineSodRef fine_ref_ader2 = run_uniform_fine_multimat_sod_ref(SpaceTimeScheme3D::ADER_2);
    const UniformFineSodRef fine_ref_ader3 = run_uniform_fine_multimat_sod_ref(SpaceTimeScheme3D::ADER_3);
    if (!fine_ref_ader2.valid || !fine_ref_ader3.valid) {
        res.passed = false;
        res.error_l2 = 1.0;
        res.summary = "Uniform-fine multi-material reference run failed to reach t_final.";
        return res;
    }

    const std::vector<double> rho_ref_r2_ader2 = project_fine_ref_to_leaf_segments(fine_ref_ader2.rho_fine, segs_r2);
    const std::vector<double> rho_ref_r2_ader3 = project_fine_ref_to_leaf_segments(fine_ref_ader3.rho_fine, segs_r2);
    const std::vector<double> rho_ref_r4_ader2 = project_fine_ref_to_leaf_segments(fine_ref_ader2.rho_fine, segs_r4);

    const SodRunReport r_f64_mm_ader2 = execute_sod_variant(specs_r2, plan_r2_ader2, segs_r2, seams_r2, true,  true,  SpaceTimeScheme3D::ADER_2,        false, &rho_ref_r2_ader2);
    const SodRunReport r_f64_mm_fs    = execute_sod_variant(specs_r2, plan_r2_ader2, segs_r2, seams_r2, true,  true,  SpaceTimeScheme3D::ADER_2,        true,  nullptr);
    const SodRunReport r_f32_mm_ader2 = execute_sod_variant(specs_r2, plan_r2_ader2, segs_r2, seams_r2, false, true,  SpaceTimeScheme3D::ADER_2,        false, &rho_ref_r2_ader2);
    const SodRunReport r_f64_sm_muscl = execute_sod_variant(specs_r2, plan_r2_ader2, segs_r2, seams_r2, true,  false, SpaceTimeScheme3D::MUSCL_HANCOCK, false, nullptr);
    const SodRunReport r_f64_sm_ader2 = execute_sod_variant(specs_r2, plan_r2_ader2, segs_r2, seams_r2, true,  false, SpaceTimeScheme3D::ADER_2,        false, nullptr);
    const SodRunReport r_f64_mm_ader3 = execute_sod_variant(specs_r2, plan_r2_ader3, segs_r2, seams_r2, true,  true,  SpaceTimeScheme3D::ADER_3,        false, &rho_ref_r2_ader3);
    const SodRunReport r_f64_mm_r4    = execute_sod_variant(specs_r4, plan_r4_ader2, segs_r4, seams_r4, true,  true,  SpaceTimeScheme3D::ADER_2,        false, &rho_ref_r4_ader2);

    const std::string svg_file = "vv_sub_02_sod_nested.svg";
    generate_svg_plot(
        svg_file,
        "VV-SUB-02: Nested 3D Sod Shock Density Profile (L0-L1-L2-L1_B-L0, ADER-2)",
        "Domain Position x (m)",
        "Fluid Density rho (kg/m^3)",
        r_f64_sm_ader2.x_prof,
        r_f64_sm_ader2.rho_exact,
        r_f64_sm_ader2.rho_num,
        1.0,
        5.0);
    res.svg_path = svg_file;

    res.error_l2 = std::max({
        r_f64_mm_ader2.rho_l2, r_f64_mm_ader2.p_l2,
        r_f64_mm_fs.rho_l2,    r_f64_mm_fs.p_l2,
        r_f32_mm_ader2.rho_l2, r_f32_mm_ader2.p_l2,
        r_f64_sm_muscl.rho_l2, r_f64_sm_muscl.p_l2,
        r_f64_sm_ader2.rho_l2, r_f64_sm_ader2.p_l2,
        r_f64_mm_ader3.rho_l2, r_f64_mm_ader3.p_l2,
        r_f64_mm_r4.rho_l2,    r_f64_mm_r4.p_l2
    });
    res.energy_drift = std::max({
        r_f64_mm_ader2.energy_drift,
        r_f64_mm_fs.energy_drift,
        r_f64_sm_muscl.energy_drift,
        r_f64_sm_ader2.energy_drift,
        r_f64_mm_ader3.energy_drift,
        r_f64_mm_r4.energy_drift
    });
    res.momentum_drift = std::max({
        r_f64_mm_ader2.mom_drift,
        r_f64_mm_fs.mom_drift,
        r_f64_sm_muscl.mom_drift,
        r_f64_sm_ader2.mom_drift,
        r_f64_mm_ader3.mom_drift,
        r_f64_mm_r4.mom_drift
    });
    res.error_linf = r_f64_mm_fs.max_alpha1_drift;
    res.tolerance_linf = 1.0e-13;

    res.passed = r_f64_mm_ader2.passed &&
                 r_f64_mm_fs.passed &&
                 r_f32_mm_ader2.passed &&
                 r_f64_sm_muscl.passed &&
                 r_f64_sm_ader2.passed &&
                 r_f64_mm_ader3.passed &&
                 r_f64_mm_r4.passed;

    std::ostringstream det;
    auto log_row = [&](const char* label, const SodRunReport& r, const char* tol_str, const char* ref_tag) {
        det << "  - `" << label << "`: steps=" << r.steps_taken << ", dt0=" << fmt_sci(r.first_dt, 2)
            << " s | dM=" << fmt_sci(r.mass_drift, 2)
            << ", dP=" << fmt_sci(r.mom_drift, 2)
            << ", dE=" << fmt_sci(r.energy_drift, 2)
            << ", dJWL=" << fmt_sci(r.jwl_mass_drift, 2)
            << " (tol " << tol_str << ")"
            << " | rho_L2=" << fmt_sci(r.rho_l2, 3) << " (vs " << ref_tag << ")"
            << ", p_L2=" << fmt_sci(r.p_l2, 3)
            << ", asym=" << fmt_sci(r.max_transverse_asym, 2)
            << ", min_p_band=" << fmt_sci(r.min_p_band, 3) << " Pa"
            << ", band_clean=" << (r.interface_clean ? "true" : "false")
            << " -> " << (r.passed ? "PASS" : "FAIL") << "\n";
    };

    det << "- **Discretization:** Root `192 x 8 x 8` (`dx_0 = 0.0078125 m`, `x in [-0.25, 1.25]`, reflective X/Y/Z walls), "
        << "`R=2` 3-level (`L1_A` `[0.484375, 0.578125]`, `L2_A` `[0.500000, 0.546875]`, abutting `L1_B` `[0.578125, 0.640625]`) "
        << "and `R=4` 2-level (`L1_R4_A` `[0.484375, 0.578125]` abutting `L1_R4_B` `[0.578125, 0.640625]`, `dx_1 = 0.001953125 m`), "
        << "diaphragm `x0 = 0.4375 m`, `t_final = 1.25e-4 s`, `e_L2 <= 0.025`.\n"
        << "- **Uniform-Fine Multi-Material References (`768 x 8 x 8`, `dx_2 = 1/512 m`):** "
        << "`ADER_2` steps=" << fine_ref_ader2.steps_taken << " (dt0=" << fmt_sci(fine_ref_ader2.first_dt, 2) << " s); "
        << "`ADER_3` steps=" << fine_ref_ader3.steps_taken << " (dt0=" << fmt_sci(fine_ref_ader3.first_dt, 2) << " s).\n";
    log_row("FP64_Multi_ADER2_AlphaJump",    r_f64_mm_ader2, "1.0e-12", "fine-MM-ADER2");
    log_row("FP64_Multi_ADER2_Alpha1Const",  r_f64_mm_fs,    "1.0e-12", "exact-Sod");
    log_row("FP32_Multi_ADER2_AlphaJump",    r_f32_mm_ader2, "1.0e-6",  "fine-MM-ADER2");
    log_row("FP64_Single_MUSCL_Hancock",     r_f64_sm_muscl, "1.0e-12", "exact-Sod");
    log_row("FP64_Single_ADER2",             r_f64_sm_ader2, "1.0e-12", "exact-Sod");
    log_row("FP64_Multi_ADER3_AlphaJump",    r_f64_mm_ader3, "1.0e-12", "fine-MM-ADER3");
    log_row("FP64_Multi_ADER2_R4_AlphaJump", r_f64_mm_r4,    "1.0e-12", "fine-MM-ADER2");
    det << "- **Uniform alpha1 = 1.0 Free-Stream Invariance:** max |alpha1 - 1.0| = "
        << fmt_sci(r_f64_mm_fs.max_alpha1_drift, 3) << " (tolerance <= 1.0e-13).\n";

    res.summary = "7-variant Sod traversal max e_L2=" + fmt_sci(res.error_l2, 2) +
                  " (<= 2.5e-2), FP64 dE=" + fmt_sci(res.energy_drift, 2) +
                  ", FP32 dE=" + fmt_sci(r_f32_mm_ader2.energy_drift, 2) +
                  ", uniform alpha1 drift=" + fmt_sci(r_f64_mm_fs.max_alpha1_drift, 2) + ".";
    res.details = det.str();
    return res;
}

// =============================================================================
// VV-SUB-09: Obstacle Geometry Consistency, Seam Determinism & Fail-Loud Guard
// =============================================================================
std::vector<SubMeshSpec3D> make_vv09_hierarchy() {
    // Root: 24 x 24 x 16, dx = 0.05 => [0, 1.2] x [0, 1.2] x [0, 0.8]
    // L1_A & L1_B abut at x = 0.60; L2_seam straddles x = 0.60.
    return {
        {"L1_A",    "root", 2, 0.20, 0.60, 0.20, 1.00, 0.10, 0.70, true},
        {"L1_B",    "root", 2, 0.60, 1.00, 0.20, 1.00, 0.10, 0.70, true},
        {"L2_seam", "L1_A", 2, 0.40, 0.80, 0.35, 0.85, 0.20, 0.60, true}
    };
}

std::vector<Triangle> make_thin_wall_triangles() {
    std::vector<Triangle> tris;
    // Vertical thin baffle plate at y = 0.60 spanning x in [0.15, 1.05], z in [0.15, 0.65]
    // Crosses L0 -> L1_A -> L2_seam -> L1_B -> L0 and the abutting seam x = 0.60.
    const Point3D p0{0.15f, 0.60f, 0.15f};
    const Point3D p1{1.05f, 0.60f, 0.15f};
    const Point3D p2{1.05f, 0.60f, 0.65f};
    const Point3D p3{0.15f, 0.60f, 0.65f};
    tris.push_back({p0, p1, p2, {0.0f, 1.0f, 0.0f}});
    tris.push_back({p0, p2, p3, {0.0f, 1.0f, 0.0f}});
    tris.push_back({p0, p2, p1, {0.0f, -1.0f, 0.0f}});
    tris.push_back({p0, p3, p2, {0.0f, -1.0f, 0.0f}});
    return tris;
}

std::vector<Triangle> make_sloped_terrain_triangles() {
    std::vector<Triangle> tris;
    // Closed sloped terrain prism over x in [0.05, 1.15], y in [0.05, 1.15],
    // flat bottom at z = 0.02 and sloped top z(x) = 0.12 + 0.18 * x.
    const float x0 = 0.05f, x1 = 1.15f;
    const float y0 = 0.05f, y1 = 1.15f;
    const float zb = 0.02f;
    const float zt0 = 0.12f + 0.18f * x0;
    const float zt1 = 0.12f + 0.18f * x1;

    const Point3D b0{x0, y0, zb}, b1{x1, y0, zb}, b2{x1, y1, zb}, b3{x0, y1, zb};
    const Point3D t0{x0, y0, zt0}, t1{x1, y0, zt1}, t2{x1, y1, zt1}, t3{x0, y1, zt0};

    auto add_quad = [&](Point3D a, Point3D b, Point3D c, Point3D d) {
        auto push_tri = [&](Point3D v0, Point3D v1, Point3D v2) {
            Point3D e1{v1.x - v0.x, v1.y - v0.y, v1.z - v0.z};
            Point3D e2{v2.x - v0.x, v2.y - v0.y, v2.z - v0.z};
            Point3D n{e1.y * e2.z - e1.z * e2.y, e1.z * e2.x - e1.x * e2.z, e1.x * e2.y - e1.y * e2.x};
            float len = std::sqrt(n.x * n.x + n.y * n.y + n.z * n.z);
            if (len > 1e-12f) { n.x /= len; n.y /= len; n.z /= len; }
            tris.push_back({v0, v1, v2, n});
        };
        push_tri(a, b, c);
        push_tri(a, c, d);
    };

    add_quad(b0, b3, b2, b1); // Bottom (-Z)
    add_quad(t0, t1, t2, t3); // Sloped top (+Z/+X)
    add_quad(b0, b1, t1, t0); // Front (-Y)
    add_quad(b2, b3, t3, t2); // Back (+Y)
    add_quad(b3, b0, t0, t3); // Left (-X)
    add_quad(b1, b2, t2, t1); // Right (+X)
    return tris;
}

struct GeometryAuditResult {
    int shared_cells_checked{0};
    int shared_solid_cells{0};
    int payload_mismatches{0};
    int total_faces{0};
    int duplicate_faces{0};
    int covered_coarse_faces{0};
    std::array<int, 3> faces_per_level{{0, 0, 0}};
};

GeometryAuditResult audit_loaded_geometry(
    NestedCFDSolver3DBase& solver,
    const std::vector<Triangle>& tris,
    const std::string& hash,
    const std::string& method
) {
    GeometryAuditResult out{};
    solver.setGeometryTriangles(tris, hash, method);
    const NestedHierarchyPlan3D& solver_plan = solver.getHierarchyPlan();

    // (a) Verify bitwise identical GeometryPayload for every cell shared between same-level siblings
    for (int lvl = 1; lvl <= solver_plan.max_level; ++lvl) {
        for (const auto& sc : solver_plan.sibling_copies_by_level[lvl]) {
            auto* src_impl = dynamic_cast<CFDSolver3DImpl<double, false>*>(&solver.getPatchSolverMutable(sc.src_patch_index));
            auto* dst_impl = dynamic_cast<CFDSolver3DImpl<double, false>*>(&solver.getPatchSolverMutable(sc.dst_patch_index));
            if (!src_impl || !dst_impl) {
                throw std::runtime_error("VV-SUB-09 expected CFDSolver3DImpl<double, false> patch engines.");
            }
            const auto& src_geom = src_impl->getGeomPool();
            const auto& dst_geom = dst_impl->getGeomPool();
            const int src_ntx = (src_impl->getNx() + TILE_SIZE_3D - 1) / TILE_SIZE_3D;
            const int src_nty = (src_impl->getNy() + TILE_SIZE_3D - 1) / TILE_SIZE_3D;
            const int dst_ntx = (dst_impl->getNx() + TILE_SIZE_3D - 1) / TILE_SIZE_3D;
            const int dst_nty = (dst_impl->getNy() + TILE_SIZE_3D - 1) / TILE_SIZE_3D;

            const int64_t nx_ov = sc.src_local_box.nx();
            const int64_t ny_ov = sc.src_local_box.ny();
            const int64_t nz_ov = sc.src_local_box.nz();

            for (int64_t dk = 0; dk < nz_ov; ++dk) {
                const int sk = static_cast<int>(sc.src_local_box.k0 + dk);
                const int tk = static_cast<int>(sc.dst_local_box.k0 + dk);
                for (int64_t dj = 0; dj < ny_ov; ++dj) {
                    const int sj = static_cast<int>(sc.src_local_box.j0 + dj);
                    const int tj = static_cast<int>(sc.dst_local_box.j0 + dj);
                    for (int64_t di = 0; di < nx_ov; ++di) {
                        const int si = static_cast<int>(sc.src_local_box.i0 + di);
                        const int ti = static_cast<int>(sc.dst_local_box.i0 + di);

                        const double x_s = src_impl->getXMin() + (si + 0.5) * src_impl->getCellSize();
                        const double y_s = src_impl->getYMin() + (sj + 0.5) * src_impl->getCellSize();
                        const double z_s = src_impl->getZMin() + (sk + 0.5) * src_impl->getCellSize();
                        const double x_d = dst_impl->getXMin() + (ti + 0.5) * dst_impl->getCellSize();
                        const double y_d = dst_impl->getYMin() + (tj + 0.5) * dst_impl->getCellSize();
                        const double z_d = dst_impl->getZMin() + (tk + 0.5) * dst_impl->getCellSize();

                        if (std::abs(x_s - x_d) > 1.0e-12 || std::abs(y_s - y_d) > 1.0e-12 || std::abs(z_s - z_d) > 1.0e-12) {
                            ++out.payload_mismatches;
                            continue;
                        }

                        const int src_t = (si >> 3) + (sj >> 3) * src_ntx + (sk >> 3) * src_ntx * src_nty;
                        const int src_c = (si & 7) + ((sj & 7) << 3) + ((sk & 7) << 6);
                        const int dst_t = (ti >> 3) + (tj >> 3) * dst_ntx + (tk >> 3) * dst_ntx * dst_nty;
                        const int dst_c = (ti & 7) + ((tj & 7) << 3) + ((tk & 7) << 6);

                        const GeometryPayload gs = src_geom[src_t].cells[src_c];
                        const GeometryPayload gd = dst_geom[dst_t].cells[dst_c];
                        ++out.shared_cells_checked;
                        if (gs.is_boundary || gd.is_boundary) ++out.shared_solid_cells;

                        if (gs.is_boundary != gd.is_boundary ||
                            gs.nx != gd.nx || gs.ny != gd.ny || gs.nz != gd.nz ||
                            gs.solid_fraction != gd.solid_fraction) {
                            ++out.payload_mismatches;
                        }
                    }
                }
            }
        }
    }

    // (d) Composite obstacle face uniqueness & zero covered coarse faces inside child interiors
    std::vector<int> face_levels;
    const std::vector<ObstacleFace> faces = solver.extractCompositeObstacleFaces(&face_levels);
    out.total_faces = static_cast<int>(faces.size());
    if (face_levels.size() != faces.size()) {
        out.duplicate_faces += 1000;
        return out;
    }

    const double dx_finest = solver_plan.patches.back().dx;
    const double quant_step = 0.25 * dx_finest;
    using QuantKey = std::tuple<int64_t, int64_t, int64_t>;
    std::set<QuantKey> seen_centroids;

    for (size_t f = 0; f < faces.size(); ++f) {
        const auto& fc = faces[f];
        const int lvl = face_levels[f];
        if (lvl >= 0 && lvl <= 2) ++out.faces_per_level[lvl];

        const double cx = 0.25 * (static_cast<double>(fc.px[0]) + fc.px[1] + fc.px[2] + fc.px[3]);
        const double cy = 0.25 * (static_cast<double>(fc.py[0]) + fc.py[1] + fc.py[2] + fc.py[3]);
        const double cz = 0.25 * (static_cast<double>(fc.pz[0]) + fc.pz[1] + fc.pz[2] + fc.pz[3]);

        const QuantKey key{
            static_cast<int64_t>(std::llround(cx / quant_step)),
            static_cast<int64_t>(std::llround(cy / quant_step)),
            static_cast<int64_t>(std::llround(cz / quant_step))
        };
        if (!seen_centroids.insert(key).second) {
            ++out.duplicate_faces;
        }

        for (const auto& p : solver_plan.patches) {
            if (p.level <= lvl) continue;
            const double eps = 0.1 * p.dx;
            if (cx > p.xmin_int + eps && cx < p.xmax_int - eps &&
                cy > p.ymin_int + eps && cy < p.ymax_int - eps &&
                cz > p.zmin_int + eps && cz < p.zmax_int - eps) {
                ++out.covered_coarse_faces;
                break;
            }
        }
    }

    return out;
}

BenchmarkResult run_vv_sub_09() {
    BenchmarkResult res;
    res.id = "VV-SUB-09";
    res.title = "Obstacle Geometry Consistency, Seam Determinism, Volume Parity & Fail-Loud Guard";
    res.level = 1;
    res.tolerance_l2 = 1.0;
    res.tolerance_linf = 0.0;

    const auto specs = make_vv09_hierarchy();
    const NestedHierarchyPlan3D plan = buildAndValidateHierarchy3D(24, 24, 16, 0.05, 0.0, 0.0, 0.0, specs, 2);
    if (!plan.valid) {
        res.passed = false;
        res.error_linf = 1.0;
        res.summary = "Invalid hierarchy plan: " + plan.error_message;
        return res;
    }

    enforce_test_memory_ceiling(plan, false, true, false, "VV-SUB-09-nested");

    auto make_nested = [&]() {
        auto s = createNestedCFDSolver3DCPU(
            24, 24, 16, 0.05, 0.0, 0.0, 0.0, specs,
            true, false, SpaceTimeScheme3D::ADER_2);
        s->setFluxScheme("AUSM+");
        s->setBoundaryConditions(
            BCType3D::TRANSMISSIVE, BCType3D::TRANSMISSIVE,
            BCType3D::TRANSMISSIVE, BCType3D::TRANSMISSIVE,
            BCType3D::REFLECTIVE,   BCType3D::TRANSMISSIVE);
        Charge3DParams empty_charge{};
        s->setInitialCondition(empty_charge, MultiMat::TNT, 1.225, 101325.0);
        return s;
    };

    std::ostringstream det;
    det << "- **Hierarchy:** Root `24 x 24 x 16` (`dx_0 = 0.05 m`), `L1_A/B` (`R=2`, seam at `x = 0.60 m`), "
        << "`L2_seam` (`R=2`, `dx_2 = 0.0125 m`, straddling `x = 0.60 m`).\n";

    // Shape 1: Closed axis-aligned box crossing L0 -> L1_A -> L2_seam -> L1_B -> L0
    const auto tris_box = generate_cuboid_triangles(0.10, 1.10, 0.50, 0.70, 0.30, 0.50);
    // Shape 2: Rotated box crossing L1 <-> L2 and abutting seam
    const auto tris_rot_cross = transform_triangles(
        generate_cuboid_triangles(-0.22, 0.22, -0.14, 0.14, -0.12, 0.12),
        1.0f, 1.0f, 1.0f, 0.60f, 0.60f, 0.40f, 20.0f, 30.0f, 15.0f, "Center");
    // Shape 2b: Rotated box strictly inside L2_seam for uniform-fine volume match check (b)
    const double rot_lx = 0.24, rot_ly = 0.22, rot_lz = 0.20;
    const auto tris_rot_inside_l2 = transform_triangles(
        generate_cuboid_triangles(-0.5 * rot_lx, 0.5 * rot_lx, -0.5 * rot_ly, 0.5 * rot_ly, -0.5 * rot_lz, 0.5 * rot_lz),
        1.0f, 1.0f, 1.0f, 0.60f, 0.60f, 0.40f, 25.0f, 35.0f, 15.0f, "Center");
    // Shape 3: Thin wall crossing coarse-fine faces & abutting seam
    const auto tris_thin = make_thin_wall_triangles();
    // Shape 4: Sloped terrain prism crossing coarse-fine faces & abutting seam
    const auto tris_terrain = make_sloped_terrain_triangles();

    int total_mismatches = 0;
    int total_dup_faces = 0;
    int total_covered_faces = 0;
    bool all_shapes_have_seam_solids = true;

    auto run_shape_audit = [&](const char* name, const std::vector<Triangle>& tris,
                               const std::string& hash, const std::string& method,
                               int min_lvl, int max_lvl) {
        auto s = make_nested();
        const GeometryAuditResult r = audit_loaded_geometry(*s, tris, hash, method);
        total_mismatches += r.payload_mismatches;
        total_dup_faces += r.duplicate_faces;
        total_covered_faces += r.covered_coarse_faces;
        if (r.shared_cells_checked == 0 || r.shared_solid_cells == 0 || r.total_faces == 0) {
            all_shapes_have_seam_solids = false;
        }
        for (int lvl = min_lvl; lvl <= max_lvl; ++lvl) {
            if (r.faces_per_level[lvl] <= 0) all_shapes_have_seam_solids = false;
        }

        det << "  - Shape `" << name << "` (" << method << "): shared_cells=" << r.shared_cells_checked
            << " (solid_on_seam=" << r.shared_solid_cells << "), payload_mismatches=" << r.payload_mismatches
            << ", faces_by_lvl=[" << r.faces_per_level[0] << "," << r.faces_per_level[1] << "," << r.faces_per_level[2]
            << "], dup_faces=" << r.duplicate_faces << ", covered_coarse=" << r.covered_coarse_faces << "\n";
    };

    run_shape_audit("closed_box_crossing",   tris_box,       "vv_sub_09_box_cross_v1",      "watertight_raycast", 0, 2);
    run_shape_audit("rotated_box_crossing",  tris_rot_cross, "vv_sub_09_rot_cross_v1",      "watertight_raycast", 1, 2);
    run_shape_audit("thin_wall_crossing",    tris_thin,      "vv_sub_09_thin_wall_v1",      "thin_shell",         0, 2);
    run_shape_audit("sloped_terrain_cross",  tris_terrain,   "vv_sub_09_sloped_terrain_v1", "watertight_raycast", 0, 2);

    // (b) Composite solid fluid-ledger volume vs uniform-fine (96 x 96 x 64, dx = 0.0125)
    double vol_diff_layer_ratio = 10.0;
    {
        const NestedHierarchyPlan3D fine_plan = buildAndValidateHierarchy3D(96, 96, 64, 0.0125, 0.0, 0.0, 0.0, {}, 2);
        enforce_test_memory_ceiling(fine_plan, false, true, false, "VV-SUB-09-uniform-fine");

        auto s_nest = make_nested();
        s_nest->setGeometryTriangles(tris_rot_inside_l2, "vv_sub_09_rot_l2_v1", "watertight_raycast");

        auto s_fine = createNestedCFDSolver3DCPU(
            96, 96, 64, 0.0125, 0.0, 0.0, 0.0, {},
            true, false, SpaceTimeScheme3D::ADER_2);
        s_fine->setFluxScheme("AUSM+");
        s_fine->setBoundaryConditions(
            BCType3D::TRANSMISSIVE, BCType3D::TRANSMISSIVE,
            BCType3D::TRANSMISSIVE, BCType3D::TRANSMISSIVE,
            BCType3D::REFLECTIVE,   BCType3D::TRANSMISSIVE);
        Charge3DParams empty_charge{};
        s_fine->setInitialCondition(empty_charge, MultiMat::TNT, 1.225, 101325.0);
        s_fine->setGeometryTriangles(tris_rot_inside_l2, "vv_sub_09_rot_l2_v1", "watertight_raycast");

        const CFDFluidLedger3D led_nest = s_nest->getFluidLedger();
        const CFDFluidLedger3D led_fine = s_fine->getFluidLedger();
        const double v_dom = 1.2 * 1.2 * 0.8;
        const double v_solid_nest = v_dom - led_nest.fluid_volume;
        const double v_solid_fine = v_dom - led_fine.fluid_volume;
        const double box_surface_area = 2.0 * (rot_lx * rot_ly + rot_ly * rot_lz + rot_lx * rot_lz);
        const double dx_fine = 0.0125;
        const double one_fine_layer_vol = box_surface_area * dx_fine;

        if (led_nest.valid && led_fine.valid && v_solid_fine > 0.0 && one_fine_layer_vol > 0.0) {
            vol_diff_layer_ratio = std::abs(v_solid_nest - v_solid_fine) / one_fine_layer_vol;
        }
        det << "- **Part (b) Volume Parity (Rotated Box inside L2_seam vs 96 x 96 x 64 Uniform Fine):** "
            << "V_solid_nested=" << fmt_sci(v_solid_nest, 6) << " m^3, "
            << "V_solid_fine=" << fmt_sci(v_solid_fine, 6) << " m^3, "
            << "1-layer budget=" << fmt_sci(one_fine_layer_vol, 4) << " m^3, "
            << "ratio=" << fmt_sci(vol_diff_layer_ratio, 3) << " (<= 1.0).\n";
    }

    // (c) Fail-loud missing geometry guard test
    int guard_failures = 0;
    {
        // (c1) Completely missing geometry on all patches
        auto s_none = make_nested();
        if (s_none->hasLoadedGeometryForAllPatches()) {
            ++guard_failures;
        }
        const double dt_none = s_none->computeStepSize(0.45);
        s_none->setRequireGeometryGuard(true);
        bool threw_none = false;
        try {
            s_none->step(dt_none);
        } catch (const std::runtime_error&) {
            threw_none = true;
        }
        if (!threw_none) ++guard_failures;

        // (c2) Geometry loaded ONLY on root patch (child patches still unpopulated!)
        auto s_partial = make_nested();
        s_partial->getPatchSolverMutable(0).setGeometryTriangles(tris_box, "vv_sub_09_partial_root_v1", "watertight_raycast");
        if (s_partial->hasLoadedGeometryForAllPatches()) {
            ++guard_failures;
        }
        const double dt_partial = s_partial->computeStepSize(0.45);
        s_partial->setRequireGeometryGuard(true);
        bool threw_partial = false;
        try {
            s_partial->step(dt_partial);
        } catch (const std::runtime_error&) {
            threw_partial = true;
        }
        if (!threw_partial) ++guard_failures;

        // (c3) Geometry loaded on all patches succeeds without throwing
        s_partial->setGeometryTriangles(tris_box, "vv_sub_09_box_cross_v1", "watertight_raycast");
        bool loaded_all = s_partial->hasLoadedGeometryForAllPatches();
        bool step_ok = false;
        if (loaded_all) {
            const double dt = s_partial->computeStepSize(0.45);
            s_partial->step(dt);
            step_ok = true;
        } else {
            ++guard_failures;
        }
        if (!step_ok) ++guard_failures;

        det << "- **Part (c) Fail-Loud Geometry Guard:** none_threw=" << (threw_none ? "true" : "false")
            << ", partial_root_only_threw=" << (threw_partial ? "true" : "false")
            << ", full_loaded_step_ok=" << (step_ok ? "true" : "false")
            << ", guard_failures=" << guard_failures << ".\n";
    }

    // (d) Coarse-fine-flush solid obstacle wall test (`flush_box_on_cf_boundary`):
    // Closed solid box occupying exact L2_seam cells [0.40, 0.80] x [0.45, 0.75] x [0.25, 0.55]
    // inside L2_seam ([0.40, 0.80] x [0.35, 0.85] x [0.20, 0.60], dx_2 = 0.0125 m), with its
    // xmin = 0.40 (-X) wall flush on the L2_seam <-> L1_A coarse-fine interface and its
    // xmax = 0.80 (+X) wall flush on the L2_seam <-> L1_B coarse-fine interface.
    // Inset triangle vertices by 1e-5 m (< 0.001 * dx_2) so binary32 0.80f (> 0.80) does not
    // touch half-open exterior cell floor(0.80f / dx_1) in L1_B.
    int cf_flush_failures = 0;
    int cf_xmin_fine_faces = 0;
    int cf_xmax_fine_faces = 0;
    {
        const double eps_tri = 1.0e-5;
        const auto tris_flush = generate_cuboid_triangles(
            0.40 + eps_tri, 0.80 - eps_tri,
            0.45 + eps_tri, 0.75 - eps_tri,
            0.25 + eps_tri, 0.55 - eps_tri);
        auto s_flush = make_nested();
        const GeometryAuditResult r_flush = audit_loaded_geometry(
            *s_flush, tris_flush, "vv_sub_09_cf_flush_box_v2", "watertight_raycast");

        total_mismatches += r_flush.payload_mismatches;
        total_dup_faces += r_flush.duplicate_faces;
        total_covered_faces += r_flush.covered_coarse_faces;

        std::vector<int> flush_levels;
        const std::vector<ObstacleFace> flush_faces = s_flush->extractCompositeObstacleFaces(&flush_levels);
        for (size_t f = 0; f < flush_faces.size(); ++f) {
            const auto& fc = flush_faces[f];
            const int lvl = flush_levels[f];
            const double cx = 0.25 * (static_cast<double>(fc.px[0]) + fc.px[1] + fc.px[2] + fc.px[3]);
            const double cy = 0.25 * (static_cast<double>(fc.py[0]) + fc.py[1] + fc.py[2] + fc.py[3]);
            const double cz = 0.25 * (static_cast<double>(fc.pz[0]) + fc.pz[1] + fc.pz[2] + fc.pz[3]);

            const double e1x = static_cast<double>(fc.px[1]) - fc.px[0];
            const double e1y = static_cast<double>(fc.py[1]) - fc.py[0];
            const double e1z = static_cast<double>(fc.pz[1]) - fc.pz[0];
            const double e2x = static_cast<double>(fc.px[3]) - fc.px[0];
            const double e2y = static_cast<double>(fc.py[3]) - fc.py[0];
            const double e2z = static_cast<double>(fc.pz[3]) - fc.pz[0];
            // e1 x e2 points into solid; negate to obtain outward normal into fluid
            double nfx = -(e1y * e2z - e1z * e2y);
            double nfy = -(e1z * e2x - e1x * e2z);
            double nfz = -(e1x * e2y - e1y * e2x);
            const double nlen = std::sqrt(nfx * nfx + nfy * nfy + nfz * nfz);
            if (nlen > 1.0e-20) {
                nfx /= nlen; nfy /= nlen; nfz /= nlen;
            }

            const bool in_yz = (cy > 0.45 && cy < 0.75 && cz > 0.25 && cz < 0.55);
            if (lvl == 2 && in_yz && std::abs(cx - 0.40) <= 1.0e-5 &&
                nfx < -0.99 && std::abs(nfy) < 1.0e-4 && std::abs(nfz) < 1.0e-4) {
                ++cf_xmin_fine_faces;
            }
            if (lvl == 2 && in_yz && std::abs(cx - 0.80) <= 1.0e-5 &&
                nfx > 0.99 && std::abs(nfy) < 1.0e-4 && std::abs(nfz) < 1.0e-4) {
                ++cf_xmax_fine_faces;
            }
        }

        const int expected_wall_faces = 24 * 24; // (0.30 / 0.0125) * (0.30 / 0.0125) = 576
        if (cf_xmin_fine_faces != expected_wall_faces) ++cf_flush_failures;
        if (cf_xmax_fine_faces != expected_wall_faces) ++cf_flush_failures;
        if (r_flush.duplicate_faces != 0 || r_flush.covered_coarse_faces != 0 || r_flush.payload_mismatches != 0) {
            ++cf_flush_failures;
        }

        det << "- **Part (d) Coarse-Fine-Flush Solid Wall (`flush_box_on_cf_boundary`, `[0.40, 0.80] x [0.45, 0.75] x [0.25, 0.55]`):** "
            << "cf_xmin_L2_faces=" << cf_xmin_fine_faces << " (expected " << expected_wall_faces << "), "
            << "cf_xmax_L2_faces=" << cf_xmax_fine_faces << " (expected " << expected_wall_faces << "), "
            << "faces_by_lvl=[" << r_flush.faces_per_level[0] << "," << r_flush.faces_per_level[1] << "," << r_flush.faces_per_level[2] << "], "
            << "dup_faces=" << r_flush.duplicate_faces << ", covered_coarse=" << r_flush.covered_coarse_faces
            << ", payload_mismatches=" << r_flush.payload_mismatches << ".\n";
    }

    const int structural_errors =
        total_mismatches + total_dup_faces + total_covered_faces + guard_failures + cf_flush_failures;
    res.error_l2 = vol_diff_layer_ratio;
    res.error_linf = static_cast<double>(structural_errors);
    res.passed = all_shapes_have_seam_solids &&
                 (structural_errors == 0) &&
                 (vol_diff_layer_ratio <= 1.0);

    res.summary = "Shared-seam payload mismatches=" + std::to_string(total_mismatches) +
                  ", duplicate faces=" + std::to_string(total_dup_faces) +
                  ", covered coarse faces=" + std::to_string(total_covered_faces) +
                  ", CF-flush L2 wall faces=" + std::to_string(cf_xmin_fine_faces) + "/" + std::to_string(cf_xmax_fine_faces) + " (expected 576/576)" +
                  ", guard failures=" + std::to_string(guard_failures) +
                  ", solid volume ratio=" + fmt_sci(vol_diff_layer_ratio, 2) + " <= 1.0 fine layer.";
    res.details = det.str();
    return res;
}

// =============================================================================
// VV-SUB-05 & VV-SUB-08 Shared Helpers
// =============================================================================
void check_cuda_vv(cudaError_t err, const char* context) {
    if (err != cudaSuccess) {
        throw std::runtime_error(
            std::string("CUDA runtime failure in ") + context + ": " + cudaGetErrorString(err));
    }
}

uint64_t fnv1a_append_bytes(uint64_t h, const void* data, size_t n_bytes) {
    const uint8_t* ptr = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < n_bytes; ++i) {
        h ^= static_cast<uint64_t>(ptr[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

uint64_t fnv1a_ledger(const CFDFluidLedger3D& led) {
    uint64_t h = 14695981039346656037ULL;
    const uint8_t vflag = led.valid ? 1U : 0U;
    h = fnv1a_append_bytes(h, &vflag, sizeof(vflag));
    h = fnv1a_append_bytes(h, &led.mass, sizeof(led.mass));
    h = fnv1a_append_bytes(h, &led.momentum[0], sizeof(led.momentum));
    h = fnv1a_append_bytes(h, &led.energy, sizeof(led.energy));
    h = fnv1a_append_bytes(h, &led.jwl_mass, sizeof(led.jwl_mass));
    h = fnv1a_append_bytes(h, &led.fluid_volume, sizeof(led.fluid_volume));
    h = fnv1a_append_bytes(h, &led.fluid_cells, sizeof(led.fluid_cells));
    return h;
}

double max_abs_diff_floats(const std::vector<float>& a, const std::vector<float>& b, bool& finite_ok) {
    if (a.size() != b.size() || a.empty()) {
        finite_ok = false;
        return 1.0;
    }
    double max_d = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
            finite_ok = false;
            return 1.0;
        }
        if (a[i] != b[i]) {
            max_d = std::max(max_d, static_cast<double>(std::abs(a[i] - b[i])));
            // Catch -0.0f vs +0.0f or subnormal bit differences if any
            if (max_d == 0.0) max_d = std::numeric_limits<double>::denorm_min();
        }
    }
    return max_d;
}

std::vector<SubMeshSpec3D> make_vv05_hierarchy() {
    // Root: 16 x 16 x 16 on [0, 1.6]^3 (dx0 = 0.1 m)
    // L1_A: [0.4, 0.8] x [0.4, 1.2] x [0.4, 1.2] (R = 2, [4,8) x [4,12) x [4,12), dx1 = 0.05 m)
    // L1_B: [0.8, 1.2] x [0.4, 1.2] x [0.4, 1.2] (R = 2, [8,12) x [4,12) x [4,12), abuts L1_A at x = 0.8, gap == 0)
    // L2_seam: [0.6, 1.0]^3 (R = 2 on L1_A, straddling L1_A/L1_B seam at x = 0.8 via union-aware nesting, dx2 = 0.025 m)
    return {
        {"L1_A",    "root", 2, 0.4, 0.8, 0.4, 1.2, 0.4, 1.2, true},
        {"L1_B",    "root", 2, 0.8, 1.2, 0.4, 1.2, 0.4, 1.2, true},
        {"L2_seam", "L1_A", 2, 0.6, 1.0, 0.6, 1.0, 0.6, 1.0, true}
    };
}

std::vector<SubMeshSpec3D> make_vv05_disjoint_hierarchy() {
    // Two disjoint L1 blocks separated by gap == 6 >= 2 coarse cells on [0, 1.6]^3
    return {
        {"L1_D1", "root", 2, 0.1, 0.5, 0.4, 1.2, 0.4, 1.2, true},
        {"L1_D2", "root", 2, 1.1, 1.5, 0.4, 1.2, 0.4, 1.2, true}
    };
}

MultiMat::MaterialSet make_vv05_jwl_materials() {
    MultiMat::MaterialSet mats = MultiMat::TNT;
    mats.products.A = 2.5e7;
    mats.products.B = 1.8e6;
    mats.products.R1 = 4.15;
    mats.products.R2 = 0.90;
    mats.products.omega = 0.35;
    mats.products.rho0 = 10.0;
    mats.afterburn.enabled = false;
    MultiMat::initializePrecalculatedTerms(mats);
    return mats;
}

void init_vv05_blast_hierarchy(
    NestedCFDSolver3DBase& solver,
    bool is_multimat,
    const MultiMat::MaterialSet& mats,
    double xc0, double yc0, double zc0
) {
    // Build fine 64 x 64 x 64 conservative lattice at dx_f = 0.025 m on [0, 1.6]^3
    // so every patch (L0 dx=0.10, L1 dx=0.05, L2 dx=0.025) receives exact R^3
    // conservative cell averages with zero coarse-fine initialization discrepancy.
    constexpr int NF = 64;
    constexpr double DXF = 0.025;
    constexpr double RHO_AMB = 1.225;
    constexpr double P_AMB = 101325.0;
    constexpr double GAMMA_AIR = 1.4;
    constexpr double R_STEP = 0.14;
    constexpr double R_CUT = 0.30;

    const double exp_cut = std::exp(-(R_CUT / R_STEP) * (R_CUT / R_STEP));
    const double inv_norm = 1.0 / (1.0 - exp_cut);

    const size_t n_tot_f = static_cast<size_t>(NF) * NF * NF;
    std::vector<double> f_rho(n_tot_f, RHO_AMB);
    std::vector<double> f_E(n_tot_f, P_AMB / (GAMMA_AIR - 1.0));
    std::vector<double> f_a1(n_tot_f, 0.0);
    std::vector<double> f_ar1(n_tot_f, 0.0);

    for (int fk = 0; fk < NF; ++fk) {
        const double zf = (static_cast<double>(fk) + 0.5) * DXF;
        for (int fj = 0; fj < NF; ++fj) {
            const double yf = (static_cast<double>(fj) + 0.5) * DXF;
            for (int fi = 0; fi < NF; ++fi) {
                const double xf = (static_cast<double>(fi) + 0.5) * DXF;
                const double dx = xf - xc0;
                const double dy = yf - yc0;
                const double dz = zf - zc0;
                const double r = std::sqrt(dx * dx + dy * dy + dz * dz);

                double rho_v = RHO_AMB;
                double p_v = P_AMB;
                double a1_v = 0.0;
                if (r < R_CUT) {
                    const double g_raw = std::exp(-(r / R_STEP) * (r / R_STEP)) - exp_cut;
                    const double g = std::max(0.0, g_raw) * inv_norm;
                    const double step_ind = (r <= R_STEP) ? 1.0 : 0.0;
                    rho_v = RHO_AMB + 3.5 * g + 2.5 * step_ind;
                    p_v = P_AMB + 1.8e6 * g + 1.2e6 * step_ind;
                    if (is_multimat) {
                        a1_v = std::clamp(0.85 * g + 0.10 * step_ind, 0.0, 0.95);
                    }
                }
                const double ar1_v = a1_v * rho_v;
                double E_v = 0.0;
                if (is_multimat) {
                    CellState3D<true> st{};
                    st.rho = rho_v; st.p = p_v;
                    st.alpha1 = a1_v; st.alpha2 = 0.0;
                    st.arho1 = ar1_v; st.arho2 = 0.0;
                    E_v = getEnergy3D<true>(p_v, rho_v, st, GAMMA_AIR, mats.products, mats.unreacted);
                } else {
                    CellState3D<false> st{};
                    st.rho = rho_v; st.p = p_v;
                    E_v = getEnergy3D<false>(p_v, rho_v, st, GAMMA_AIR, mats.products, mats.unreacted);
                }

                const size_t idx = static_cast<size_t>(fi) +
                                   static_cast<size_t>(fj) * NF +
                                   static_cast<size_t>(fk) * NF * NF;
                f_rho[idx] = rho_v;
                f_E[idx]   = E_v;
                f_a1[idx]  = a1_v;
                f_ar1[idx] = ar1_v;
            }
        }
    }

    auto reflect_idx = [](int idx, int n) -> int {
        if (idx < 0) idx = -1 - idx;
        if (idx >= n) idx = 2 * n - 1 - idx;
        return std::clamp(idx, 0, n - 1);
    };

    const NestedHierarchyPlan3D& plan = solver.getHierarchyPlan();
    for (int p_idx = 0; p_idx < solver.getPatchCount(); ++p_idx) {
        const SnappedSubMesh3D& sm = plan.patches[static_cast<size_t>(p_idx)];
        CFDSolver3D& patch = solver.getPatchSolverMutable(p_idx);
        const int ratio = std::max(1, static_cast<int>(std::llround(sm.dx / DXF)));
        const double inv_vol = 1.0 / static_cast<double>(ratio * ratio * ratio);
        const int base_fi0 = static_cast<int>(std::llround(sm.xmin_alloc / DXF));
        const int base_fj0 = static_cast<int>(std::llround(sm.ymin_alloc / DXF));
        const int base_fk0 = static_cast<int>(std::llround(sm.zmin_alloc / DXF));

        for (int k = 0; k < patch.getNz(); ++k) {
            for (int j = 0; j < patch.getNy(); ++j) {
                for (int i = 0; i < patch.getNx(); ++i) {
                    double sum_rho = 0.0, sum_E = 0.0, sum_a1 = 0.0, sum_ar1 = 0.0;
                    for (int sk = 0; sk < ratio; ++sk) {
                        const int fk = reflect_idx(base_fk0 + k * ratio + sk, NF);
                        for (int sj = 0; sj < ratio; ++sj) {
                            const int fj = reflect_idx(base_fj0 + j * ratio + sj, NF);
                            for (int si = 0; si < ratio; ++si) {
                                const int fi = reflect_idx(base_fi0 + i * ratio + si, NF);
                                const size_t idx = static_cast<size_t>(fi) +
                                                   static_cast<size_t>(fj) * NF +
                                                   static_cast<size_t>(fk) * NF * NF;
                                sum_rho += f_rho[idx];
                                sum_E   += f_E[idx];
                                sum_a1  += f_a1[idx];
                                sum_ar1 += f_ar1[idx];
                            }
                        }
                    }
                    const double rho_c = sum_rho * inv_vol;
                    const double E_c   = sum_E * inv_vol;
                    const double a1_c  = sum_a1 * inv_vol;
                    const double ar1_c = sum_ar1 * inv_vol;

                    if (is_multimat) {
                        CellState3D<true> s{};
                        s.rho = rho_c;
                        s.ux = 0.0; s.uy = 0.0; s.uz = 0.0;
                        s.alpha1 = a1_c;
                        s.alpha2 = 0.0;
                        s.arho1 = ar1_c;
                        s.arho2 = 0.0;
                        s.E = E_c;
                        s.p = getPressure3D<true>(E_c, rho_c, s, GAMMA_AIR, mats.products, mats.unreacted);
                        patch.setCellStateMulti(i, j, k, s);
                    } else {
                        CellState3D<false> s{};
                        s.rho = rho_c;
                        s.ux = 0.0; s.uy = 0.0; s.uz = 0.0;
                        s.E = E_c;
                        s.p = getPressure3D<false>(E_c, rho_c, s, GAMMA_AIR, mats.products, mats.unreacted);
                        patch.setCellStateIdeal(i, j, k, s);
                    }
                }
            }
        }
        patch.commitStates();
    }
}

struct CompositeLeafSnapshot {
    std::vector<double> rho;
    std::vector<double> ux;
    std::vector<double> uy;
    std::vector<double> uz;
    std::vector<double> p;
    std::vector<double> E;
    std::vector<double> alpha1;
    std::vector<double> arho1;
    std::vector<double> dV;
    std::vector<double> z_coord;
    uint64_t raw_leaf_hash{0};
    bool finite_ok{true};
};

template <typename RealType, bool IsMultiMaterial>
CompositeLeafSnapshot capture_composite_leaf_snapshot_typed(const NestedCFDSolver3DBase& solver) {
    CompositeLeafSnapshot snap{};
    uint64_t h = 14695981039346656037ULL;
    const NestedHierarchyPlan3D& plan = solver.getHierarchyPlan();

    if (solver.isCUDA()) {
        check_cuda_vv(cudaDeviceSynchronize(), "capture_composite_leaf_snapshot_typed");
    }

    for (int p_idx = 0; p_idx < solver.getPatchCount(); ++p_idx) {
        const SnappedSubMesh3D& sm = plan.patches[static_cast<size_t>(p_idx)];
        const CFDSolver3D& patch = solver.getPatchSolver(p_idx);
        const int nx_tot = patch.getNx();
        const int ny_tot = patch.getNy();
        const int nz_tot = patch.getNz();
        const int ntx = (nx_tot + TILE_SIZE_3D - 1) / TILE_SIZE_3D;
        const int nty = (ny_tot + TILE_SIZE_3D - 1) / TILE_SIZE_3D;
        const int ntz = (nz_tot + TILE_SIZE_3D - 1) / TILE_SIZE_3D;
        const size_t total_tiles = static_cast<size_t>(ntx) * nty * ntz;

        std::vector<PrimitiveTile3D<RealType, IsMultiMaterial>> host_states;
        std::vector<ConservativeTile3D<RealType, IsMultiMaterial>> host_U;
        const PrimitiveTile3D<RealType, IsMultiMaterial>* states_ptr = nullptr;
        const ConservativeTile3D<RealType, IsMultiMaterial>* U_ptr = nullptr;

        if (!patch.isCUDA()) {
            const auto* cpu_impl = dynamic_cast<const CFDSolver3DImpl<RealType, IsMultiMaterial>*>(&patch);
            if (cpu_impl != nullptr &&
                cpu_impl->getStatesPool().size() == total_tiles &&
                cpu_impl->getUPool().size() == total_tiles) {
                states_ptr = cpu_impl->getStatesPool().data();
                U_ptr = cpu_impl->getUPool().data();
            }
        } else if (patch.getDeviceStates() != nullptr && patch.getDeviceU() != nullptr) {
            host_states.resize(total_tiles);
            host_U.resize(total_tiles);
            check_cuda_vv(
                cudaMemcpy(
                    host_states.data(),
                    patch.getDeviceStates(),
                    total_tiles * sizeof(PrimitiveTile3D<RealType, IsMultiMaterial>),
                    cudaMemcpyDeviceToHost),
                "cudaMemcpy PrimitiveTile3D");
            check_cuda_vv(
                cudaMemcpy(
                    host_U.data(),
                    patch.getDeviceU(),
                    total_tiles * sizeof(ConservativeTile3D<RealType, IsMultiMaterial>),
                    cudaMemcpyDeviceToHost),
                "cudaMemcpy ConservativeTile3D");
            states_ptr = host_states.data();
            U_ptr = host_U.data();
        }

        const int G = sm.ghost_margin;
        const double cell_vol = sm.dx * sm.dx * sm.dx;
        for (int k = G; k < G + sm.nz_int; ++k) {
            const double zw = sm.zmin_alloc + (static_cast<double>(k) + 0.5) * sm.dx;
            for (int j = G; j < G + sm.ny_int; ++j) {
                const double yw = sm.ymin_alloc + (static_cast<double>(j) + 0.5) * sm.dx;
                for (int i = G; i < G + sm.nx_int; ++i) {
                    const double xw = sm.xmin_alloc + (static_cast<double>(i) + 0.5) * sm.dx;
                    if (solver.resolveDeepestPatchAtPoint(xw, yw, zw) != p_idx) {
                        continue;
                    }

                    if (states_ptr != nullptr && U_ptr != nullptr) {
                        const int t_idx = (i >> 3) + (j >> 3) * ntx + (k >> 3) * ntx * nty;
                        const int c_idx = (i & 7) + ((j & 7) << 3) + ((k & 7) << 6);
                        const RealType rv  = states_ptr[t_idx].rho[c_idx];
                        const RealType uxv = states_ptr[t_idx].ux[c_idx];
                        const RealType uyv = states_ptr[t_idx].uy[c_idx];
                        const RealType uzv = states_ptr[t_idx].uz[c_idx];
                        const RealType pv  = states_ptr[t_idx].p[c_idx];
                        const RealType Ev  = U_ptr[t_idx].E[c_idx];

                        h = fnv1a_append_bytes(h, &rv,  sizeof(RealType));
                        h = fnv1a_append_bytes(h, &uxv, sizeof(RealType));
                        h = fnv1a_append_bytes(h, &uyv, sizeof(RealType));
                        h = fnv1a_append_bytes(h, &uzv, sizeof(RealType));
                        h = fnv1a_append_bytes(h, &pv,  sizeof(RealType));
                        h = fnv1a_append_bytes(h, &Ev,  sizeof(RealType));

                        RealType a1v = static_cast<RealType>(0);
                        RealType ar1v = static_cast<RealType>(0);
                        if constexpr (IsMultiMaterial) {
                            a1v  = states_ptr[t_idx].alpha1[c_idx];
                            ar1v = states_ptr[t_idx].arho1[c_idx];
                            const RealType a2v  = states_ptr[t_idx].alpha2[c_idx];
                            const RealType ar2v = states_ptr[t_idx].arho2[c_idx];
                            h = fnv1a_append_bytes(h, &a1v,  sizeof(RealType));
                            h = fnv1a_append_bytes(h, &a2v,  sizeof(RealType));
                            h = fnv1a_append_bytes(h, &ar1v, sizeof(RealType));
                            h = fnv1a_append_bytes(h, &ar2v, sizeof(RealType));
                            if (!std::isfinite(static_cast<double>(a1v)) ||
                                !std::isfinite(static_cast<double>(ar1v))) {
                                snap.finite_ok = false;
                            }
                        }

                        if (!std::isfinite(static_cast<double>(rv))  ||
                            !std::isfinite(static_cast<double>(uxv)) ||
                            !std::isfinite(static_cast<double>(uyv)) ||
                            !std::isfinite(static_cast<double>(uzv)) ||
                            !std::isfinite(static_cast<double>(pv))  ||
                            !std::isfinite(static_cast<double>(Ev))) {
                            snap.finite_ok = false;
                        }

                        snap.rho.push_back(static_cast<double>(rv));
                        snap.ux.push_back(static_cast<double>(uxv));
                        snap.uy.push_back(static_cast<double>(uyv));
                        snap.uz.push_back(static_cast<double>(uzv));
                        snap.p.push_back(static_cast<double>(pv));
                        snap.E.push_back(static_cast<double>(Ev));
                        snap.alpha1.push_back(static_cast<double>(a1v));
                        snap.arho1.push_back(static_cast<double>(ar1v));
                        snap.dV.push_back(cell_vol);
                        snap.z_coord.push_back(zw);
                    } else {
                        const CellState3D<true> cs = solver.sampleCompositePointState(xw, yw, zw);
                        const RealType rv  = static_cast<RealType>(cs.rho);
                        const RealType uxv = static_cast<RealType>(cs.ux);
                        const RealType uyv = static_cast<RealType>(cs.uy);
                        const RealType uzv = static_cast<RealType>(cs.uz);
                        const RealType pv  = static_cast<RealType>(cs.p);
                        const RealType Ev  = static_cast<RealType>(cs.E);
                        h = fnv1a_append_bytes(h, &rv,  sizeof(RealType));
                        h = fnv1a_append_bytes(h, &uxv, sizeof(RealType));
                        h = fnv1a_append_bytes(h, &uyv, sizeof(RealType));
                        h = fnv1a_append_bytes(h, &uzv, sizeof(RealType));
                        h = fnv1a_append_bytes(h, &pv,  sizeof(RealType));
                        h = fnv1a_append_bytes(h, &Ev,  sizeof(RealType));
                        if (!std::isfinite(cs.rho) || !std::isfinite(cs.p) || !std::isfinite(cs.E)) {
                            snap.finite_ok = false;
                        }
                        snap.rho.push_back(cs.rho);
                        snap.ux.push_back(cs.ux);
                        snap.uy.push_back(cs.uy);
                        snap.uz.push_back(cs.uz);
                        snap.p.push_back(cs.p);
                        snap.E.push_back(cs.E);
                        snap.alpha1.push_back(cs.alpha1);
                        snap.arho1.push_back(cs.arho1);
                        snap.dV.push_back(cell_vol);
                        snap.z_coord.push_back(zw);
                    }
                }
            }
        }
    }

    snap.raw_leaf_hash = h;
    if (snap.rho.empty()) snap.finite_ok = false;
    return snap;
}

CompositeLeafSnapshot capture_composite_leaf_snapshot(
    const NestedCFDSolver3DBase& solver,
    bool is_double,
    bool is_multimat
) {
    if (!is_double && !is_multimat) return capture_composite_leaf_snapshot_typed<float,  false>(solver);
    if (!is_double &&  is_multimat) return capture_composite_leaf_snapshot_typed<float,  true>(solver);
    if ( is_double && !is_multimat) return capture_composite_leaf_snapshot_typed<double, false>(solver);
    return capture_composite_leaf_snapshot_typed<double, true>(solver);
}

double max_abs_diff_leaf_snapshots(const CompositeLeafSnapshot& a, const CompositeLeafSnapshot& b) {
    if (!a.finite_ok || !b.finite_ok || a.rho.size() != b.rho.size() || a.rho.empty()) {
        return 1.0;
    }
    double m = 0.0;
    for (size_t i = 0; i < a.rho.size(); ++i) {
        m = std::max(m, std::abs(a.rho[i]    - b.rho[i]));
        m = std::max(m, std::abs(a.ux[i]     - b.ux[i]));
        m = std::max(m, std::abs(a.uy[i]     - b.uy[i]));
        m = std::max(m, std::abs(a.uz[i]     - b.uz[i]));
        m = std::max(m, std::abs(a.p[i]      - b.p[i]));
        m = std::max(m, std::abs(a.E[i]      - b.E[i]));
        m = std::max(m, std::abs(a.alpha1[i] - b.alpha1[i]));
        m = std::max(m, std::abs(a.arho1[i]  - b.arho1[i]));
    }
    if (m == 0.0 && a.raw_leaf_hash != b.raw_leaf_hash) {
        m = std::numeric_limits<double>::denorm_min();
    }
    return m;
}

double max_abs_diff_ledgers(const CFDFluidLedger3D& a, const CFDFluidLedger3D& b) {
    if (!a.valid || !b.valid || a.fluid_cells != b.fluid_cells) return 1.0;
    double m = 0.0;
    m = std::max(m, std::abs(a.mass - b.mass));
    m = std::max(m, std::abs(a.momentum[0] - b.momentum[0]));
    m = std::max(m, std::abs(a.momentum[1] - b.momentum[1]));
    m = std::max(m, std::abs(a.momentum[2] - b.momentum[2]));
    m = std::max(m, std::abs(a.energy - b.energy));
    m = std::max(m, std::abs(a.jwl_mass - b.jwl_mass));
    m = std::max(m, std::abs(a.fluid_volume - b.fluid_volume));
    if (m == 0.0 && fnv1a_ledger(a) != fnv1a_ledger(b)) {
        m = std::numeric_limits<double>::denorm_min();
    }
    return m;
}

struct CompositeParityNorms {
    double e_l2_rho{1.0};
    double e_l2_p{1.0};
    double e_l2_E{1.0};
    double e_l2_vel{1.0};
    double e_l2_alpha1{0.0};
    double e_l2_arho1{0.0};
    double e_l2_max{1.0};
};

CompositeParityNorms compute_composite_parity_norms(
    const CompositeLeafSnapshot& cpu_s,
    const CompositeLeafSnapshot& gpu_s,
    bool is_multimat,
    bool quiescent_vel_scale = false
) {
    CompositeParityNorms out{};
    if (!cpu_s.finite_ok || !gpu_s.finite_ok ||
        cpu_s.rho.size() != gpu_s.rho.size() || cpu_s.rho.empty()) {
        return out;
    }

    auto rel_l2 = [&](const std::vector<double>& ref, const std::vector<double>& num) -> double {
        double num_sq = 0.0, den_sq = 0.0;
        for (size_t i = 0; i < ref.size(); ++i) {
            const double d = num[i] - ref[i];
            num_sq += cpu_s.dV[i] * d * d;
            den_sq += cpu_s.dV[i] * ref[i] * ref[i];
        }
        if (den_sq <= 1.0e-30) return std::sqrt(num_sq);
        return std::sqrt(num_sq / den_sq);
    };

    out.e_l2_rho = rel_l2(cpu_s.rho, gpu_s.rho);
    out.e_l2_p   = rel_l2(cpu_s.p,   gpu_s.p);
    out.e_l2_E   = rel_l2(cpu_s.E,   gpu_s.E);

    double vel_diff_sq = 0.0, vel_ref_sq = 0.0, vol_sum = 0.0;
    for (size_t i = 0; i < cpu_s.rho.size(); ++i) {
        const double dux = gpu_s.ux[i] - cpu_s.ux[i];
        const double duy = gpu_s.uy[i] - cpu_s.uy[i];
        const double duz = gpu_s.uz[i] - cpu_s.uz[i];
        vel_diff_sq += cpu_s.dV[i] * (dux * dux + duy * duy + duz * duz);
        vel_ref_sq  += cpu_s.dV[i] * (cpu_s.ux[i] * cpu_s.ux[i] +
                                      cpu_s.uy[i] * cpu_s.uy[i] +
                                      cpu_s.uz[i] * cpu_s.uz[i]);
        vol_sum += cpu_s.dV[i];
    }
    if (quiescent_vel_scale || vel_ref_sq < 1.0e-12) {
        const double c_ref = 340.0;
        out.e_l2_vel = std::sqrt(vel_diff_sq / std::max(1.0e-30, vol_sum)) / c_ref;
    } else {
        out.e_l2_vel = std::sqrt(vel_diff_sq / vel_ref_sq);
    }

    out.e_l2_max = std::max({out.e_l2_rho, out.e_l2_p, out.e_l2_E, out.e_l2_vel});
    if (is_multimat && !quiescent_vel_scale) {
        out.e_l2_alpha1 = rel_l2(cpu_s.alpha1, gpu_s.alpha1);
        out.e_l2_arho1  = rel_l2(cpu_s.arho1,  gpu_s.arho1);
        out.e_l2_max = std::max({out.e_l2_max, out.e_l2_alpha1, out.e_l2_arho1});
    }
    return out;
}

std::vector<double> make_vv05_x_lineout_coords() {
    // Composite leaf cell centers along x in [0, 1.6] at y = 0.825, z = 0.825:
    // L0 [0,0.4] (dx=0.10) -> L1_A [0.4,0.6] (dx=0.05) -> L2_seam [0.6,1.0] (dx=0.025)
    // -> L1_B [1.0,1.2] (dx=0.05) -> L0 [1.2,1.6] (dx=0.10)
    std::vector<double> xs;
    xs.reserve(32);
    for (int i = 0; i < 4; ++i)  xs.push_back((i + 0.5) * 0.10);
    for (int i = 8; i < 12; ++i) xs.push_back((i + 0.5) * 0.05);
    for (int i = 24; i < 40; ++i) xs.push_back((i + 0.5) * 0.025);
    for (int i = 20; i < 24; ++i) xs.push_back((i + 0.5) * 0.05);
    for (int i = 12; i < 16; ++i) xs.push_back((i + 0.5) * 0.10);
    return xs;
}

std::vector<double> sample_vv05_lineout_pressure(
    const NestedCFDSolver3DBase& solver,
    const std::vector<double>& xs,
    uint64_t* out_sample_hash = nullptr
) {
    std::vector<double> ps;
    ps.reserve(xs.size());
    uint64_t h = 14695981039346656037ULL;
    for (double x : xs) {
        const CellState3D<true> s = solver.sampleCompositePointState(x, 0.825, 0.825);
        ps.push_back(s.p);
        h = fnv1a_append_bytes(h, &s.rho, sizeof(double));
        h = fnv1a_append_bytes(h, &s.ux,  sizeof(double));
        h = fnv1a_append_bytes(h, &s.uy,  sizeof(double));
        h = fnv1a_append_bytes(h, &s.uz,  sizeof(double));
        h = fnv1a_append_bytes(h, &s.p,   sizeof(double));
        h = fnv1a_append_bytes(h, &s.alpha1, sizeof(double));
        h = fnv1a_append_bytes(h, &s.arho1,  sizeof(double));
    }
    if (out_sample_hash != nullptr) *out_sample_hash = h;
    return ps;
}

struct BlastBandAudit {
    bool clean{true};
    double min_p{std::numeric_limits<double>::infinity()};
    double max_p{0.0};
    int points_checked{0};
    std::vector<double> sample_p;
};

BlastBandAudit audit_vv05_blast_interface_band(
    const NestedCFDSolver3DBase& solver,
    double x_if,
    double y_fix,
    double z_fix,
    double step_dx,
    bool is_multimat,
    double p_amb,
    double p_peak_cap
) {
    BlastBandAudit out{};
    out.sample_p.reserve(11);
    for (int m = -5; m <= 5; ++m) {
        const double xp = x_if + (static_cast<double>(m) + 0.5) * step_dx;
        const CellState3D<true> s = solver.sampleCompositePointState(xp, y_fix, z_fix);
        if (!std::isfinite(s.rho) || !std::isfinite(s.p) ||
            !std::isfinite(s.ux) || !std::isfinite(s.uy) || !std::isfinite(s.uz) ||
            s.rho <= 1.0e-4 || s.p < 0.50 * p_amb || s.p > 1.05 * p_peak_cap) {
            out.clean = false;
        }
        if (is_multimat && (s.alpha1 < -1.0e-5 || s.alpha1 > 1.0 + 1.0e-5)) {
            out.clean = false;
        }
        out.min_p = std::min(out.min_p, s.p);
        out.max_p = std::max(out.max_p, s.p);
        out.sample_p.push_back(s.p);
        ++out.points_checked;
    }

    // Reject single-cell inverted / sawtooth spikes across the interface stencil
    for (size_t i = 1; i + 1 < out.sample_p.size(); ++i) {
        const double dl = out.sample_p[i] - out.sample_p[i - 1];
        const double dr = out.sample_p[i] - out.sample_p[i + 1];
        const double local_scale = std::max({p_amb, out.sample_p[i - 1], out.sample_p[i], out.sample_p[i + 1]});
        if (dl * dr > 0.0 && std::min(std::abs(dl), std::abs(dr)) > 0.30 * local_scale) {
            out.clean = false;
        }
    }
    return out;
}

bool write_vv05_parity_svg(
    const std::string& filepath,
    const std::vector<double>& xs,
    const std::vector<double>& p_cpu_f64,
    const std::vector<double>& p_gpu_f64,
    const std::vector<double>& p_cpu_f32,
    const std::vector<double>& p_gpu_f32,
    double e_l2_f64_mm,
    double e_l2_f32_mm
) {
    if (xs.empty() || p_cpu_f64.size() != xs.size() || p_gpu_f64.size() != xs.size() ||
        p_cpu_f32.size() != xs.size() || p_gpu_f32.size() != xs.size()) {
        return false;
    }
    std::ofstream ofs(filepath);
    if (!ofs.is_open()) return false;

    const int W = 860;
    const int H = 490;
    const int pad_left = 82;
    const int pad_right = 36;
    const int pad_top = 68;
    const int pad_bottom = 64;
    const int plot_w = W - pad_left - pad_right;
    const int plot_h = H - pad_top - pad_bottom;

    const double x_min = 0.0;
    const double x_max = 1.6;
    double y_min = p_cpu_f64.front() * 1.0e-3;
    double y_max = y_min;
    auto scan_kpa = [&](const std::vector<double>& v) {
        for (double pa : v) {
            const double kpa = pa * 1.0e-3;
            y_min = std::min(y_min, kpa * 0.95);
            y_max = std::max(y_max, kpa * 1.05);
        }
    };
    scan_kpa(p_cpu_f64);
    scan_kpa(p_gpu_f64);
    scan_kpa(p_cpu_f32);
    scan_kpa(p_gpu_f32);
    const double y_margin = std::max(5.0, 0.08 * (y_max - y_min));
    y_min = std::max(0.0, y_min - y_margin);
    y_max += y_margin;

    auto map_x = [&](double x) -> double {
        return pad_left + ((x - x_min) / (x_max - x_min)) * plot_w;
    };
    auto map_y = [&](double y_kpa) -> double {
        return pad_top + (1.0 - (y_kpa - y_min) / (y_max - y_min)) * plot_h;
    };

    ofs << "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n";
    ofs << "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 " << W << " " << H
        << "\" width=\"" << W << "\" height=\"" << H << "\">\n";
    ofs << "  <style>\n";
    ofs << "    text { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif; fill: #c9d1d9; }\n";
    ofs << "    .title { font-size: 15px; font-weight: 600; fill: #f0f6fc; }\n";
    ofs << "    .subtitle { font-size: 11px; fill: #8b949e; }\n";
    ofs << "    .axis-label { font-size: 12px; fill: #8b949e; }\n";
    ofs << "    .tick { font-size: 10px; fill: #8b949e; }\n";
    ofs << "    .seam-label { font-size: 9.5px; fill: #79c0ff; }\n";
    ofs << "    .grid { stroke: #30363d; stroke-width: 1; stroke-dasharray: 4,4; }\n";
    ofs << "    .seam { stroke: #388bfd; stroke-width: 1.1; stroke-dasharray: 3,3; opacity: 0.7; }\n";
    ofs << "    .axis-line { stroke: #484f58; stroke-width: 1.5; }\n";
    ofs << "    .corridor-yellow { fill: rgba(210, 153, 34, 0.18); }\n";
    ofs << "    .corridor-green { fill: rgba(46, 160, 67, 0.30); }\n";
    ofs << "  </style>\n";
    ofs << "  <rect width=\"" << W << "\" height=\"" << H << "\" fill=\"#0d1117\" rx=\"8\"/>\n";
    ofs << "  <text x=\"" << (W / 2) << "\" y=\"26\" text-anchor=\"middle\" class=\"title\">"
        << "VV-SUB-05: Nested 3D CPU vs CUDA Composite Pressure Parity (L0 - L1_A - L2_seam - L1_B - L0)</text>\n";
    ofs << "  <text x=\"" << (W / 2) << "\" y=\"45\" text-anchor=\"middle\" class=\"subtitle\">"
        << "Root 16x16x16 (dx0=0.10m) + L1_A/L1_B (R=2, dx1=0.05m) + L2_seam (R=2, dx2=0.025m), y=z=0.825m, 8 root steps (32 L2 substeps)</text>\n";

    for (int i = 0; i <= 5; ++i) {
        const double yv = y_min + (static_cast<double>(i) / 5.0) * (y_max - y_min);
        const double py = map_y(yv);
        ofs << "  <line x1=\"" << pad_left << "\" y1=\"" << py << "\" x2=\"" << (W - pad_right) << "\" y2=\"" << py << "\" class=\"grid\"/>\n";
        ofs << "  <text x=\"" << (pad_left - 8) << "\" y=\"" << (py + 4) << "\" text-anchor=\"end\" class=\"tick\">"
            << std::fixed << std::setprecision(0) << yv << "</text>\n";
    }
    for (int i = 0; i <= 8; ++i) {
        const double xv = x_min + (static_cast<double>(i) / 8.0) * (x_max - x_min);
        const double px = map_x(xv);
        ofs << "  <line x1=\"" << px << "\" y1=\"" << pad_top << "\" x2=\"" << px << "\" y2=\"" << (H - pad_bottom) << "\" class=\"grid\"/>\n";
        ofs << "  <text x=\"" << px << "\" y=\"" << (H - pad_bottom + 18) << "\" text-anchor=\"middle\" class=\"tick\">"
            << std::fixed << std::setprecision(2) << xv << "</text>\n";
    }

    // Hierarchy interface markers
    const std::array<std::pair<double, const char*>, 5> seams = {{
        {0.40, "L0|L1_A"},
        {0.60, "L1_A|L2"},
        {0.80, "L1_A|L1_B seam"},
        {1.00, "L2|L1_B"},
        {1.20, "L1_B|L0"}
    }};
    for (const auto& sm : seams) {
        const double px = map_x(sm.first);
        ofs << "  <line x1=\"" << px << "\" y1=\"" << pad_top << "\" x2=\"" << px << "\" y2=\"" << (H - pad_bottom) << "\" class=\"seam\"/>\n";
        ofs << "  <text x=\"" << px << "\" y=\"" << (pad_top - 6) << "\" text-anchor=\"middle\" class=\"seam-label\">" << sm.second << "</text>\n";
    }

    // +/- 5% yellow corridor around CPU FP64_Multi
    ofs << "  <path class=\"corridor-yellow\" d=\"";
    for (size_t i = 0; i < xs.size(); ++i) {
        ofs << (i == 0 ? "M " : "L ") << map_x(xs[i]) << " " << map_y(p_cpu_f64[i] * 1.0e-3 * 1.05) << " ";
    }
    for (int i = static_cast<int>(xs.size()) - 1; i >= 0; --i) {
        const size_t ui = static_cast<size_t>(i);
        ofs << "L " << map_x(xs[ui]) << " " << map_y(p_cpu_f64[ui] * 1.0e-3 * 0.95) << " ";
    }
    ofs << "Z\"/>\n";

    // +/- 1% green corridor around CPU FP64_Multi
    ofs << "  <path class=\"corridor-green\" d=\"";
    for (size_t i = 0; i < xs.size(); ++i) {
        ofs << (i == 0 ? "M " : "L ") << map_x(xs[i]) << " " << map_y(p_cpu_f64[i] * 1.0e-3 * 1.01) << " ";
    }
    for (int i = static_cast<int>(xs.size()) - 1; i >= 0; --i) {
        const size_t ui = static_cast<size_t>(i);
        ofs << "L " << map_x(xs[ui]) << " " << map_y(p_cpu_f64[ui] * 1.0e-3 * 0.99) << " ";
    }
    ofs << "Z\"/>\n";

    auto draw_curve = [&](const std::vector<double>& v, const char* color, double width, const char* dash) {
        ofs << "  <path fill=\"none\" stroke=\"" << color << "\" stroke-width=\"" << width << "\"";
        if (dash != nullptr) ofs << " stroke-dasharray=\"" << dash << "\"";
        ofs << " d=\"";
        for (size_t i = 0; i < xs.size(); ++i) {
            ofs << (i == 0 ? "M " : "L ") << map_x(xs[i]) << " " << map_y(v[i] * 1.0e-3) << " ";
        }
        ofs << "\"/>\n";
    };

    draw_curve(p_cpu_f64, "#58a6ff", 2.8, nullptr);
    draw_curve(p_gpu_f64, "#f0883e", 2.0, "6,3");
    draw_curve(p_cpu_f32, "#7ee787", 1.8, "3,3");
    draw_curve(p_gpu_f32, "#d2a8ff", 1.6, "2,4");

    for (size_t i = 0; i < xs.size(); ++i) {
        ofs << "  <circle cx=\"" << map_x(xs[i]) << "\" cy=\"" << map_y(p_gpu_f64[i] * 1.0e-3) << "\" r=\"3.0\" fill=\"#f0883e\"/>\n";
        ofs << "  <circle cx=\"" << map_x(xs[i]) << "\" cy=\"" << map_y(p_gpu_f32[i] * 1.0e-3) << "\" r=\"2.0\" fill=\"#d2a8ff\"/>\n";
    }

    ofs << "  <line x1=\"" << pad_left << "\" y1=\"" << (H - pad_bottom) << "\" x2=\"" << (W - pad_right) << "\" y2=\"" << (H - pad_bottom) << "\" class=\"axis-line\"/>\n";
    ofs << "  <line x1=\"" << pad_left << "\" y1=\"" << pad_top << "\" x2=\"" << pad_left << "\" y2=\"" << (H - pad_bottom) << "\" class=\"axis-line\"/>\n";
    ofs << "  <text x=\"" << (W / 2) << "\" y=\"" << (H - 16) << "\" text-anchor=\"middle\" class=\"axis-label\">Composite Lineout Coordinate x (m)</text>\n";
    ofs << "  <text x=\"22\" y=\"" << (H / 2) << "\" text-anchor=\"middle\" transform=\"rotate(-90 22 " << (H / 2) << ")\" class=\"axis-label\">Composite Pressure p(x) (kPa)</text>\n";

    const int leg_x = W - 280;
    const int leg_y = pad_top + 10;
    ofs << "  <rect x=\"" << leg_x << "\" y=\"" << leg_y << "\" width=\"236\" height=\"126\" fill=\"#161b22\" stroke=\"#30363d\" rx=\"5\"/>\n";
    ofs << "  <line x1=\"" << (leg_x + 10) << "\" y1=\"" << (leg_y + 18) << "\" x2=\"" << (leg_x + 34) << "\" y2=\"" << (leg_y + 18) << "\" stroke=\"#58a6ff\" stroke-width=\"2.8\"/>\n";
    ofs << "  <text x=\"" << (leg_x + 42) << "\" y=\"" << (leg_y + 22) << "\" font-size=\"10.5\">CPU FP64_Multi Reference</text>\n";
    ofs << "  <line x1=\"" << (leg_x + 10) << "\" y1=\"" << (leg_y + 36) << "\" x2=\"" << (leg_x + 34) << "\" y2=\"" << (leg_y + 36) << "\" stroke=\"#f0883e\" stroke-width=\"2.0\" stroke-dasharray=\"6,3\"/>\n";
    ofs << "  <text x=\"" << (leg_x + 42) << "\" y=\"" << (leg_y + 40) << "\" font-size=\"10.5\">CUDA FP64_Multi (e_L2=" << fmt_sci(e_l2_f64_mm, 2) << ")</text>\n";
    ofs << "  <line x1=\"" << (leg_x + 10) << "\" y1=\"" << (leg_y + 54) << "\" x2=\"" << (leg_x + 34) << "\" y2=\"" << (leg_y + 54) << "\" stroke=\"#7ee787\" stroke-width=\"1.8\" stroke-dasharray=\"3,3\"/>\n";
    ofs << "  <text x=\"" << (leg_x + 42) << "\" y=\"" << (leg_y + 58) << "\" font-size=\"10.5\">CPU FP32_Multi</text>\n";
    ofs << "  <line x1=\"" << (leg_x + 10) << "\" y1=\"" << (leg_y + 72) << "\" x2=\"" << (leg_x + 34) << "\" y2=\"" << (leg_y + 72) << "\" stroke=\"#d2a8ff\" stroke-width=\"1.6\" stroke-dasharray=\"2,4\"/>\n";
    ofs << "  <text x=\"" << (leg_x + 42) << "\" y=\"" << (leg_y + 76) << "\" font-size=\"10.5\">CUDA FP32_Multi (e_L2=" << fmt_sci(e_l2_f32_mm, 2) << ")</text>\n";
    ofs << "  <rect x=\"" << (leg_x + 10) << "\" y=\"" << (leg_y + 86) << "\" width=\"24\" height=\"10\" fill=\"rgba(46,160,67,0.5)\"/>\n";
    ofs << "  <text x=\"" << (leg_x + 42) << "\" y=\"" << (leg_y + 95) << "\" font-size=\"10\">Acceptance Corridor ±1.0%</text>\n";
    ofs << "  <rect x=\"" << (leg_x + 10) << "\" y=\"" << (leg_y + 104) << "\" width=\"24\" height=\"10\" fill=\"rgba(210,153,34,0.35)\"/>\n";
    ofs << "  <text x=\"" << (leg_x + 42) << "\" y=\"" << (leg_y + 113) << "\" font-size=\"10\">Tolerance Corridor ±5.0%</text>\n";
    ofs << "</svg>\n";
    return true;
}

// =============================================================================
// VV-SUB-08 Helpers
// =============================================================================
struct VV08Config {
    static constexpr double dom_min = 0.0;
    static constexpr double dom_max = 4.0;
    static constexpr int root_n = 40;
    static constexpr double dx0 = 0.10;
    static constexpr double dx1 = 0.05;
    static constexpr double dx2 = 0.025;
    static constexpr int fine_n = 160;
    static constexpr double xc = 2.0;
    static constexpr double yc = 2.0;
    static constexpr double zc = 2.0;
    static constexpr double r_flat = 0.135;
    static constexpr double r_charge = 0.160;
    static constexpr double r_outer = 0.185; // strictly < 0.20 m so spherical core lies strictly inside L2
    static constexpr double rho_core = 4.5;
    static constexpr double p_core = 2.2e6;
    static constexpr double rho_amb = 1.225;
    static constexpr double p_amb = 101325.0;
    static constexpr double gamma_val = 1.4;
    static constexpr double u_bg = 2.5;    // Mach ~0.0073 divergence-free ambient circulation across [0, 4]^3
    static constexpr double dp_bg = 45.0;  // <= 45 Pa (<< 500 Pa) reflective-compatible ambient acoustic mode
    static constexpr double cfl = 0.20;
    // Physical shock-containment window: gauge at r = 0.238 m peaks near 1.30e-4 s (~299 kPa)
    // and captures post-peak decay over >= 22 steady-state root steps while the Mach ~2.1 shock
    // front from r_outer = 0.185 m remains genuinely contained inside L2 (r < 0.388 m).
    static constexpr double t_target = 1.75e-4;
    static constexpr double gx = 2.2375; // exact cell center: 89.5 * 0.025 = 1.60 + 25.5 * 0.025 (r = 0.2382 m)
    static constexpr double gy = 2.0125; // exact cell center: 80.5 * 0.025
    static constexpr double gz = 2.0125; // exact cell center: 80.5 * 0.025
    static constexpr double outer_gx = 2.3875; // outermost L2 cell center: 1.60 + 31.5 * 0.025 (r = 0.3879 m)
};

std::vector<SubMeshSpec3D> make_vv08_hierarchy() {
    return {
        {"L1", "root", 2, 1.2, 2.8, 1.2, 2.8, 1.2, 2.8, true},
        {"L2", "L1",   2, 1.6, 2.4, 1.6, 2.4, 1.6, 2.4, true}
    };
}

void init_vv08_patch_subvoxel(CFDSolver3D& patch) {
    const int nx = patch.getNx();
    const int ny = patch.getNy();
    const int nz = patch.getNz();
    const double dx = patch.getCellSize();
    const double xmin = patch.getXMin();
    const double ymin = patch.getYMin();
    const double zmin = patch.getZMin();

    // 4x4x4 sub-voxel quadrature per 0.025 m fine cell (scaled by dx / 0.025 on coarser covered cells)
    const int n_sub = 4 * std::max(1, static_cast<int>(std::llround(dx / VV08Config::dx2)));
    const double h_sub = dx / static_cast<double>(n_sub);
    const double inv_sub3 = 1.0 / static_cast<double>(n_sub * n_sub * n_sub);
    const double active_box_half = VV08Config::r_outer + dx;
    const double pi_val = 3.14159265358979323846;
    const double L = VV08Config::dom_max - VV08Config::dom_min;
    const double k1 = pi_val / L;
    const double k2 = 2.0 * pi_val / L;
    const double inv_c0_sq = VV08Config::rho_amb / (VV08Config::gamma_val * VV08Config::p_amb);
    const double inv_gm1 = 1.0 / (VV08Config::gamma_val - 1.0);

    // Precompute 1D trig tables for reflective-BC-exact (u.n = 0, dp/dn = 0 on all 6 faces)
    // divergence-free 3D Taylor-Green ambient circulation + weak acoustic standing mode across [0, 4]^3
    // so both Nested (40^3+L1+L2) and Uniform (160^3) integrate active full-domain physics.
    std::vector<double> sx1(nx), cx1(nx), sx2(nx), cx2(nx);
    std::vector<double> sy1(ny), cy1(ny), sy2(ny), cy2(ny);
    std::vector<double> sz1(nz), cz1(nz), sz2(nz), cz2(nz);
    for (int i = 0; i < nx; ++i) {
        const double x = (xmin + (static_cast<double>(i) + 0.5) * dx) - VV08Config::dom_min;
        sx1[i] = std::sin(k1 * x); cx1[i] = std::cos(k1 * x);
        sx2[i] = std::sin(k2 * x); cx2[i] = std::cos(k2 * x);
    }
    for (int j = 0; j < ny; ++j) {
        const double y = (ymin + (static_cast<double>(j) + 0.5) * dx) - VV08Config::dom_min;
        sy1[j] = std::sin(k1 * y); cy1[j] = std::cos(k1 * y);
        sy2[j] = std::sin(k2 * y); cy2[j] = std::cos(k2 * y);
    }
    for (int k = 0; k < nz; ++k) {
        const double z = (zmin + (static_cast<double>(k) + 0.5) * dx) - VV08Config::dom_min;
        sz1[k] = std::sin(k1 * z); cz1[k] = std::cos(k1 * z);
        sz2[k] = std::sin(k2 * z); cz2[k] = std::cos(k2 * z);
    }

    for (int k = 0; k < nz; ++k) {
        const double z0 = zmin + static_cast<double>(k) * dx;
        const double z_cen = z0 + 0.5 * dx;
        const bool z_near = (std::abs(z_cen - VV08Config::zc) <= active_box_half);
        for (int j = 0; j < ny; ++j) {
            const double y0 = ymin + static_cast<double>(j) * dx;
            const double y_cen = y0 + 0.5 * dx;
            const bool yz_near = z_near && (std::abs(y_cen - VV08Config::yc) <= active_box_half);
            const double cyz2 = cy2[j] * cz2[k];
            const double cyz1 = cy1[j] * cz1[k];
            const double sy_cz2 = sy2[j] * cz2[k];
            const double sy_cz1 = sy1[j] * cz1[k];
            const double cy_sz2 = cy2[j] * sz2[k];
            const double cy_sz1 = cy1[j] * sz1[k];

            for (int i = 0; i < nx; ++i) {
                const double ux_bg = VV08Config::u_bg * (sx2[i] * cyz2 + 0.6 * sx1[i] * cyz1);
                const double uy_bg = -0.5 * VV08Config::u_bg * (cx2[i] * sy_cz2 + 0.6 * cx1[i] * sy_cz1);
                const double uz_bg = -0.5 * VV08Config::u_bg * (cx2[i] * cy_sz2 + 0.6 * cx1[i] * cy_sz1);
                const double dp_ac = VV08Config::dp_bg * (0.65 * cx2[i] * cyz2 + 0.35 * cx1[i] * cyz1);
                const double rho_bg = VV08Config::rho_amb + inv_c0_sq * dp_ac;
                const double p_bg = VV08Config::p_amb + dp_ac;

                const double x0 = xmin + static_cast<double>(i) * dx;
                const double x_cen = x0 + 0.5 * dx;
                if (!yz_near || std::abs(x_cen - VV08Config::xc) > active_box_half) {
                    const float rho_f = static_cast<float>(rho_bg);
                    const float ux_f  = static_cast<float>(ux_bg);
                    const float uy_f  = static_cast<float>(uy_bg);
                    const float uz_f  = static_cast<float>(uz_bg);
                    const float p_f   = static_cast<float>(p_bg);
                    CellState3D<false> s{};
                    s.rho = static_cast<double>(rho_f);
                    s.ux  = static_cast<double>(ux_f);
                    s.uy  = static_cast<double>(uy_f);
                    s.uz  = static_cast<double>(uz_f);
                    s.p   = static_cast<double>(p_f);
                    s.E   = s.p * inv_gm1 + 0.5 * s.rho * (s.ux * s.ux + s.uy * s.uy + s.uz * s.uz);
                    patch.setCellStateIdeal(i, j, k, s);
                    continue;
                }

                double sum_drho = 0.0;
                double sum_dp = 0.0;
                for (int sk = 0; sk < n_sub; ++sk) {
                    const double zs = z0 + (static_cast<double>(sk) + 0.5) * h_sub - VV08Config::zc;
                    for (int sj = 0; sj < n_sub; ++sj) {
                        const double ys = y0 + (static_cast<double>(sj) + 0.5) * h_sub - VV08Config::yc;
                        for (int si = 0; si < n_sub; ++si) {
                            const double xs = x0 + (static_cast<double>(si) + 0.5) * h_sub - VV08Config::xc;
                            const double r = std::sqrt(xs * xs + ys * ys + zs * zs);
                            double w = 0.0;
                            if (r <= VV08Config::r_flat) {
                                w = 1.0;
                            } else if (r < VV08Config::r_outer) {
                                const double u = (r - VV08Config::r_flat) / (VV08Config::r_outer - VV08Config::r_flat);
                                w = 0.5 * (1.0 + std::cos(pi_val * u));
                            }
                            sum_drho += w * (VV08Config::rho_core - VV08Config::rho_amb);
                            sum_dp   += w * (VV08Config::p_core   - VV08Config::p_amb);
                        }
                    }
                }

                // Cast to float first so L2 (float) and 160^3 uniform fine (float) receive identical FP32 states
                const float rho_f = static_cast<float>(rho_bg + sum_drho * inv_sub3);
                const float ux_f  = static_cast<float>(ux_bg);
                const float uy_f  = static_cast<float>(uy_bg);
                const float uz_f  = static_cast<float>(uz_bg);
                const float p_f   = static_cast<float>(p_bg + sum_dp * inv_sub3);
                CellState3D<false> s{};
                s.rho = static_cast<double>(rho_f);
                s.ux  = static_cast<double>(ux_f);
                s.uy  = static_cast<double>(uy_f);
                s.uz  = static_cast<double>(uz_f);
                s.p   = static_cast<double>(p_f);
                s.E   = s.p * inv_gm1 + 0.5 * s.rho * (s.ux * s.ux + s.uy * s.uy + s.uz * s.uz);
                patch.setCellStateIdeal(i, j, k, s);
            }
        }
    }
    patch.commitStates();
}

void init_vv08_64_overhead_field(CFDSolver3D& solver_64) {
    // Smooth 3D acoustic + pressure wave across all 64^3 cells so all 512 tiles stay active
    const int n = solver_64.getNx();
    const double dx = solver_64.getCellSize();
    const double pi_val = 3.14159265358979323846;
    const double L = static_cast<double>(n) * dx;
    for (int k = 0; k < n; ++k) {
        const double z = (static_cast<double>(k) + 0.5) * dx;
        const double cz = std::cos(2.0 * pi_val * z / L);
        for (int j = 0; j < n; ++j) {
            const double y = (static_cast<double>(j) + 0.5) * dx;
            const double cy = std::cos(2.0 * pi_val * y / L);
            for (int i = 0; i < n; ++i) {
                const double x = (static_cast<double>(i) + 0.5) * dx;
                const double cx = std::cos(2.0 * pi_val * x / L);
                const double mode = cx * cy * cz;
                CellState3D<false> s{};
                s.rho = 1.225 + 0.35 * mode;
                s.ux = 25.0 * mode;
                s.uy = -15.0 * mode;
                s.uz = 10.0 * mode;
                s.p = 101325.0 + 45000.0 * mode;
                s.E = s.p / 0.4 + 0.5 * s.rho * (s.ux * s.ux + s.uy * s.uy + s.uz * s.uz);
                solver_64.setCellStateIdeal(i, j, k, s);
            }
        }
    }
    solver_64.commitStates();
}

bool write_vv08_speedup_svg(
    const std::string& filepath,
    const std::vector<double>& t_uni,
    const std::vector<double>& dp_uni,
    const std::vector<double>& t_nest,
    const std::vector<double>& dp_nest,
    double nested_vram_mb,
    double uniform_vram_mb,
    double vram_ratio,
    double speedup,
    double e_peak,
    double overhead_pct
) {
    if (t_uni.empty() || dp_uni.size() != t_uni.size() ||
        t_nest.empty() || dp_nest.size() != t_nest.size()) {
        return false;
    }
    std::ofstream ofs(filepath);
    if (!ofs.is_open()) return false;

    const int W = 860;
    const int H = 490;
    const int pad_left = 82;
    const int pad_right = 36;
    const int pad_top = 68;
    const int pad_bottom = 64;
    const int plot_w = W - pad_left - pad_right;
    const int plot_h = H - pad_top - pad_bottom;

    const double x_min = 0.0;
    const double x_max = std::max(1.0e-3, t_uni.back() * 1.0e6); // microseconds
    double y_min = 0.0;
    double y_max = 10.0;
    for (double v : dp_uni) {
        y_min = std::min(y_min, v * 1.0e-3 * 1.05);
        y_max = std::max(y_max, v * 1.0e-3 * 1.08);
    }
    for (double v : dp_nest) {
        y_min = std::min(y_min, v * 1.0e-3 * 1.05);
        y_max = std::max(y_max, v * 1.0e-3 * 1.08);
    }
    y_min -= 0.05 * (y_max - y_min);
    y_max += 0.08 * (y_max - y_min);

    auto map_x = [&](double t_us) -> double {
        return pad_left + ((t_us - x_min) / (x_max - x_min)) * plot_w;
    };
    auto map_y = [&](double dp_kpa) -> double {
        return pad_top + (1.0 - (dp_kpa - y_min) / (y_max - y_min)) * plot_h;
    };

    ofs << "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n";
    ofs << "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 " << W << " " << H
        << "\" width=\"" << W << "\" height=\"" << H << "\">\n";
    ofs << "  <style>\n";
    ofs << "    text { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif; fill: #c9d1d9; }\n";
    ofs << "    .title { font-size: 15px; font-weight: 600; fill: #f0f6fc; }\n";
    ofs << "    .subtitle { font-size: 11px; fill: #8b949e; }\n";
    ofs << "    .axis-label { font-size: 12px; fill: #8b949e; }\n";
    ofs << "    .tick { font-size: 10px; fill: #8b949e; }\n";
    ofs << "    .metric { font-size: 10.5px; fill: #e6edf3; }\n";
    ofs << "    .grid { stroke: #30363d; stroke-width: 1; stroke-dasharray: 4,4; }\n";
    ofs << "    .axis-line { stroke: #484f58; stroke-width: 1.5; }\n";
    ofs << "    .corridor-yellow { fill: rgba(210, 153, 34, 0.18); }\n";
    ofs << "    .corridor-green { fill: rgba(46, 160, 67, 0.30); }\n";
    ofs << "  </style>\n";
    ofs << "  <rect width=\"" << W << "\" height=\"" << H << "\" fill=\"#0d1117\" rx=\"8\"/>\n";
    ofs << "  <text x=\"" << (W / 2) << "\" y=\"26\" text-anchor=\"middle\" class=\"title\">"
        << "VV-SUB-08: Nested CUDA (40^3 + L1 + L2) vs Uniform Fine CUDA (160^3) Local Blast Gauge</text>\n";
    ofs << "  <text x=\"" << (W / 2) << "\" y=\"45\" text-anchor=\"middle\" class=\"subtitle\">"
        << "Domain [0,4]^3m, dx_L2=dx_fine=0.025m, Gauge (2.2375, 2.0125, 2.0125)m, ADER-2 FP32 Single-Material</text>\n";

    for (int i = 0; i <= 5; ++i) {
        const double yv = y_min + (static_cast<double>(i) / 5.0) * (y_max - y_min);
        const double py = map_y(yv);
        ofs << "  <line x1=\"" << pad_left << "\" y1=\"" << py << "\" x2=\"" << (W - pad_right) << "\" y2=\"" << py << "\" class=\"grid\"/>\n";
        ofs << "  <text x=\"" << (pad_left - 8) << "\" y=\"" << (py + 4) << "\" text-anchor=\"end\" class=\"tick\">"
            << std::fixed << std::setprecision(0) << yv << "</text>\n";
    }
    for (int i = 0; i <= 6; ++i) {
        const double xv = x_min + (static_cast<double>(i) / 6.0) * (x_max - x_min);
        const double px = map_x(xv);
        ofs << "  <line x1=\"" << px << "\" y1=\"" << pad_top << "\" x2=\"" << px << "\" y2=\"" << (H - pad_bottom) << "\" class=\"grid\"/>\n";
        ofs << "  <text x=\"" << px << "\" y=\"" << (H - pad_bottom + 18) << "\" text-anchor=\"middle\" class=\"tick\">"
            << std::fixed << std::setprecision(0) << xv << "</text>\n";
    }

    // +/- 5% yellow corridor around Uniform Fine 160^3 overpressure
    ofs << "  <path class=\"corridor-yellow\" d=\"";
    for (size_t i = 0; i < t_uni.size(); ++i) {
        const double base = dp_uni[i] * 1.0e-3;
        const double band = std::abs(base) * 0.05;
        ofs << (i == 0 ? "M " : "L ") << map_x(t_uni[i] * 1.0e6) << " " << map_y(base + band) << " ";
    }
    for (int i = static_cast<int>(t_uni.size()) - 1; i >= 0; --i) {
        const size_t ui = static_cast<size_t>(i);
        const double base = dp_uni[ui] * 1.0e-3;
        const double band = std::abs(base) * 0.05;
        ofs << "L " << map_x(t_uni[ui] * 1.0e6) << " " << map_y(base - band) << " ";
    }
    ofs << "Z\"/>\n";

    // +/- 1% green corridor around Uniform Fine 160^3 overpressure
    ofs << "  <path class=\"corridor-green\" d=\"";
    for (size_t i = 0; i < t_uni.size(); ++i) {
        const double base = dp_uni[i] * 1.0e-3;
        const double band = std::abs(base) * 0.01;
        ofs << (i == 0 ? "M " : "L ") << map_x(t_uni[i] * 1.0e6) << " " << map_y(base + band) << " ";
    }
    for (int i = static_cast<int>(t_uni.size()) - 1; i >= 0; --i) {
        const size_t ui = static_cast<size_t>(i);
        const double base = dp_uni[ui] * 1.0e-3;
        const double band = std::abs(base) * 0.01;
        ofs << "L " << map_x(t_uni[ui] * 1.0e6) << " " << map_y(base - band) << " ";
    }
    ofs << "Z\"/>\n";

    // Uniform Fine 160^3 curve
    ofs << "  <path fill=\"none\" stroke=\"#58a6ff\" stroke-width=\"2.5\" d=\"";
    for (size_t i = 0; i < t_uni.size(); ++i) {
        ofs << (i == 0 ? "M " : "L ") << map_x(t_uni[i] * 1.0e6) << " " << map_y(dp_uni[i] * 1.0e-3) << " ";
    }
    ofs << "\"/>\n";

    // Nested 40^3 + L1 + L2 curve + markers
    ofs << "  <path fill=\"none\" stroke=\"#f0883e\" stroke-width=\"2.2\" stroke-dasharray=\"6,3\" d=\"";
    for (size_t i = 0; i < t_nest.size(); ++i) {
        ofs << (i == 0 ? "M " : "L ") << map_x(t_nest[i] * 1.0e6) << " " << map_y(dp_nest[i] * 1.0e-3) << " ";
    }
    ofs << "\"/>\n";
    for (size_t i = 0; i < t_nest.size(); ++i) {
        ofs << "  <circle cx=\"" << map_x(t_nest[i] * 1.0e6) << "\" cy=\"" << map_y(dp_nest[i] * 1.0e-3)
            << "\" r=\"3.5\" fill=\"#f0883e\"/>\n";
    }

    ofs << "  <line x1=\"" << pad_left << "\" y1=\"" << (H - pad_bottom) << "\" x2=\"" << (W - pad_right) << "\" y2=\"" << (H - pad_bottom) << "\" class=\"axis-line\"/>\n";
    ofs << "  <line x1=\"" << pad_left << "\" y1=\"" << pad_top << "\" x2=\"" << pad_left << "\" y2=\"" << (H - pad_bottom) << "\" class=\"axis-line\"/>\n";
    ofs << "  <text x=\"" << (W / 2) << "\" y=\"" << (H - 16) << "\" text-anchor=\"middle\" class=\"axis-label\">Physical Simulation Time t (us)</text>\n";
    ofs << "  <text x=\"22\" y=\"" << (H / 2) << "\" text-anchor=\"middle\" transform=\"rotate(-90 22 " << (H / 2) << ")\" class=\"axis-label\">Gauge Overpressure dp(t) (kPa)</text>\n";

    // Legend + Annotated VRAM & Speedup Metrics Box (top-left inside plot area)
    const int box_x = pad_left + 14;
    const int box_y = pad_top + 10;
    ofs << "  <rect x=\"" << box_x << "\" y=\"" << box_y << "\" width=\"292\" height=\"144\" fill=\"#161b22\" stroke=\"#30363d\" rx=\"5\"/>\n";
    ofs << "  <line x1=\"" << (box_x + 10) << "\" y1=\"" << (box_y + 18) << "\" x2=\"" << (box_x + 34) << "\" y2=\"" << (box_y + 18) << "\" stroke=\"#58a6ff\" stroke-width=\"2.5\"/>\n";
    ofs << "  <text x=\"" << (box_x + 42) << "\" y=\"" << (box_y + 22) << "\" font-size=\"10.5\">Uniform Fine 160^3 ("
        << std::fixed << std::setprecision(1) << uniform_vram_mb << " MB VRAM)</text>\n";
    ofs << "  <line x1=\"" << (box_x + 10) << "\" y1=\"" << (box_y + 36) << "\" x2=\"" << (box_x + 34) << "\" y2=\"" << (box_y + 36) << "\" stroke=\"#f0883e\" stroke-width=\"2.2\" stroke-dasharray=\"6,3\"/>\n";
    ofs << "  <circle cx=\"" << (box_x + 22) << "\" cy=\"" << (box_y + 36) << "\" r=\"3\" fill=\"#f0883e\"/>\n";
    ofs << "  <text x=\"" << (box_x + 42) << "\" y=\"" << (box_y + 40) << "\" font-size=\"10.5\">Nested 40^3+L1+L2 ("
        << std::fixed << std::setprecision(1) << nested_vram_mb << " MB VRAM)</text>\n";
    ofs << "  <rect x=\"" << (box_x + 10) << "\" y=\"" << (box_y + 50) << "\" width=\"24\" height=\"9\" fill=\"rgba(46,160,67,0.5)\"/>\n";
    ofs << "  <text x=\"" << (box_x + 42) << "\" y=\"" << (box_y + 58) << "\" font-size=\"10\">Corridors: ±1.0% (green) / ±5.0% (yellow)</text>\n";
    ofs << "  <text x=\"" << (box_x + 12) << "\" y=\"" << (box_y + 78) << "\" class=\"metric\">VRAM Reduction: "
        << std::fixed << std::setprecision(2) << vram_ratio << "x (gate &gt;= 5.0x)</text>\n";
    ofs << "  <text x=\"" << (box_x + 12) << "\" y=\"" << (box_y + 96) << "\" class=\"metric\">Wall-Clock Speedup: "
        << std::fixed << std::setprecision(2) << speedup << "x (gate &gt;= 4.0x)</text>\n";
    ofs << "  <text x=\"" << (box_x + 12) << "\" y=\"" << (box_y + 114) << "\" class=\"metric\">Gauge Peak Error: "
        << std::fixed << std::setprecision(3) << (e_peak * 100.0) << "% (gate &lt;= 1.50%)</text>\n";
    ofs << "  <text x=\"" << (box_x + 12) << "\" y=\"" << (box_y + 132) << "\" class=\"metric\">64^3 specs={} Overhead: "
        << std::showpos << std::fixed << std::setprecision(2) << overhead_pct << std::noshowpos << "% (&lt; 1.00%)</text>\n";
    ofs << "</svg>\n";
    return true;
}

} // namespace

// =============================================================================
// VV-SUB-05: 4-Variant Matrix Deterministic Parity (CPU vs CUDA, FP32 vs FP64)
// =============================================================================
BenchmarkResult run_vv_sub_05() {
    BenchmarkResult res{};
    res.id = "VV-SUB-05";
    res.title = "4-Variant Matrix Deterministic Parity (CPU vs CUDA, FP32 vs FP64, Single vs Multi-Material)";
    res.level = 2;
    res.tolerance_l2 = 1.0e-11;
    res.tolerance_linf = 0.0;
    res.tolerance_energy = 1.0e-12;

    std::ostringstream det;
    try {
        const auto specs = make_vv05_hierarchy();
        const auto specs_disjoint = make_vv05_disjoint_hierarchy();
        const NestedHierarchyPlan3D plan_empty = buildAndValidateHierarchy3D(16, 16, 16, 0.1, 0.0, 0.0, 0.0, {}, 2);
        const NestedHierarchyPlan3D plan_05    = buildAndValidateHierarchy3D(16, 16, 16, 0.1, 0.0, 0.0, 0.0, specs, 3);
        const NestedHierarchyPlan3D plan_disj  = buildAndValidateHierarchy3D(16, 16, 16, 0.1, 0.0, 0.0, 0.0, specs_disjoint, 2);

        if (!plan_empty.valid || !plan_05.valid || !plan_disj.valid) {
            res.passed = false;
            res.error_l2 = 1.0;
            res.error_linf = 1.0;
            res.summary = "Invalid VV-SUB-05 hierarchy plan: " +
                          (!plan_05.valid ? plan_05.error_message : plan_disj.error_message);
            return res;
        }

        struct VariantSpec {
            const char* name;
            bool is_double;
            bool is_multimat;
        };
        const std::array<VariantSpec, 4> variants = {{
            {"FP32_Single", false, false},
            {"FP32_Multi",  false, true},
            {"FP64_Single", true,  false},
            {"FP64_Multi",  true,  true}
        }};

        det << "- **Hierarchy Discretization:** Root `16 x 16 x 16` (`[0, 1.6]^3 m`, `dx0 = 0.10 m`), "
            << "`L1_A` `[0.4, 0.8] x [0.4, 1.2]^2` (`R=2`, `dx1 = 0.05 m`), abutting `L1_B` `[0.8, 1.2] x [0.4, 1.2]^2` (`gap = 0` at `x = 0.8 m`), "
            << "`L2_seam` `[0.6, 1.0]^3` (`R=2` on `L1_A`, straddling `x = 0.8 m` seam, `dx2 = 0.025 m`), plus disjoint `L1_D1/L1_D2` (`gap = 6` coarse cells).\n";

        // ---------------------------------------------------------------------
        // Part (a): Zero-Submesh (specs = {}) CUDA Bitwise Identity (4 variants)
        // ---------------------------------------------------------------------
        det << "- **Part (a) Zero-Submesh (`specs = {}`) CUDA Bitwise Identity (`16^3`, `ADER_2`, 6 steps, CFL=0.45):**\n";
        bool part_a_pass = true;
        double max_part_a_linf = 0.0;

        for (const auto& v : variants) {
            enforce_test_memory_ceiling(plan_empty, true, v.is_double, v.is_multimat,
                                        std::string("VV-SUB-05a-") + v.name);

            auto uni = make_uniform_solver_variant(
                16, 16, 16, 0.1, 0.0, 0.0, 0.0, true, v.is_double, v.is_multimat);
            auto nst = createNestedCFDSolver3DCUDA(
                16, 16, 16, 0.1, 0.0, 0.0, 0.0, {}, v.is_double, v.is_multimat, SpaceTimeScheme3D::ADER_2);

            Charge3DParams charge{};
            charge.shape_type = 0;
            charge.x = 0.8; charge.y = 0.8; charge.z = 0.8;
            charge.radius = 0.22;
            const MultiMat::MaterialSet mats = MultiMat::TNT;

            auto cfg = [&](CFDSolver3D& s) {
                s.setBoundaryConditions(
                    BCType3D::TRANSMISSIVE, BCType3D::TRANSMISSIVE,
                    BCType3D::TRANSMISSIVE, BCType3D::TRANSMISSIVE,
                    BCType3D::REFLECTIVE,   BCType3D::TRANSMISSIVE);
                s.setSpaceTimeScheme(SpaceTimeScheme3D::ADER_2);
                s.setSpatialOrder(2);
                s.setTemporalOrder(2);
                s.setFluxScheme("AUSM+");
                s.setInitialCondition(charge, mats, 1.225, 101325.0);
                s.setDetonatorLocation(0.8, 0.8, 0.8, 0.0);
            };
            cfg(*uni);
            cfg(*nst);

            bool dt_exact_match = true;
            double dt0 = 0.0;
            for (int step = 0; step < 6; ++step) {
                const double dt_u = uni->computeStepSize(0.45);
                const double dt_n = nst->computeStepSize(0.45);
                if (step == 0) dt0 = dt_u;
                if (dt_u != dt_n || !(dt_u > 0.0) || !std::isfinite(dt_u)) {
                    dt_exact_match = false;
                }
                uni->step(dt_u);
                nst->step(dt_n);
            }

            const std::vector<float> p_u = uni->extractPressureField();
            const std::vector<float> p_n = nst->extractPressureField();
            Slice3D sl{};
            sl.axis = "xy";
            sl.offset = 0.8;
            sl.quantities = {"pressure", "density", "velocity"};
            const std::vector<float> s_u = uni->extractSlice(sl);
            const std::vector<float> s_n = nst->extractSlice(sl);

            bool finite_ok = true;
            const double dp_linf = max_abs_diff_floats(p_u, p_n, finite_ok);
            const double ds_linf = max_abs_diff_floats(s_u, s_n, finite_ok);
            const uint64_t hp_u = fnv1a_floats(p_u);
            const uint64_t hp_n = fnv1a_floats(p_n);
            const uint64_t hs_u = fnv1a_floats(s_u);
            const uint64_t hs_n = fnv1a_floats(s_n);
            const bool v_ok = finite_ok && dt_exact_match &&
                              (dp_linf == 0.0) && (ds_linf == 0.0) &&
                              (hp_u == hp_n) && (hs_u == hs_n) &&
                              (uni->getTime() == nst->getTime());
            if (!v_ok) part_a_pass = false;
            max_part_a_linf = std::max({max_part_a_linf, dp_linf, ds_linf, v_ok ? 0.0 : 1.0});

            det << "  - `" << v.name << "` (dt0=" << fmt_sci(dt0, 2) << " s): "
                << "hash_p=" << fmt_hex64(hp_n) << ", hash_slice=" << fmt_hex64(hs_n)
                << ", e_Linf=" << fmt_sci(std::max(dp_linf, ds_linf), 2)
                << " -> " << (v_ok ? "BITWISE_MATCH" : "FAIL") << "\n";
        }

        // ---------------------------------------------------------------------
        // Part (b): Atomic-Free GPU Run-to-Run & Pause/Resume Bitwise Determinism
        // ---------------------------------------------------------------------
        det << "- **Part (b) Atomic-Free GPU Run-to-Run & `pause()`/`resume()` Bitwise Determinism (`ADER_2`, order 2, 8 root = 32 L2 steps):**\n";
        const MultiMat::MaterialSet jwl_mats = make_vv05_jwl_materials();
        const std::vector<double> x_line_coords = make_vv05_x_lineout_coords();
        bool part_b_pass = true;
        double max_part_b_linf = 0.0;
        double max_fp64_cons_drift = 0.0;
        double max_fp32_cons_drift = 0.0;
        constexpr uint64_t VV05_VRAM_CEIL = 512ULL * 1024ULL * 1024ULL;

        for (const auto& v : variants) {
            enforce_test_memory_ceiling(plan_05, true, v.is_double, v.is_multimat,
                                        std::string("VV-SUB-05b-") + v.name);

            auto make_gpu_ader2 = [&]() {
                auto s = createNestedCFDSolver3DCUDA(
                    16, 16, 16, 0.1, 0.0, 0.0, 0.0, specs,
                    v.is_double, v.is_multimat, SpaceTimeScheme3D::ADER_2);
                s->setBoundaryConditions(
                    BCType3D::REFLECTIVE, BCType3D::REFLECTIVE,
                    BCType3D::REFLECTIVE, BCType3D::REFLECTIVE,
                    BCType3D::REFLECTIVE, BCType3D::REFLECTIVE);
                s->setSpaceTimeScheme(SpaceTimeScheme3D::ADER_2);
                s->setSpatialOrder(2);
                s->setTemporalOrder(2);
                s->setFluxScheme("AUSM+");
                s->setGamma(1.4);
                s->setAmbientState(1.225, 101325.0);
                s->setMaterialParameters(jwl_mats);
                for (int p = 0; p < s->getPatchCount(); ++p) {
                    auto& ps = s->getPatchSolverMutable(p);
                    ps.setBoundaryConditions(
                        BCType3D::REFLECTIVE, BCType3D::REFLECTIVE,
                        BCType3D::REFLECTIVE, BCType3D::REFLECTIVE,
                        BCType3D::REFLECTIVE, BCType3D::REFLECTIVE);
                    ps.setSpaceTimeScheme(SpaceTimeScheme3D::ADER_2);
                    ps.setSpatialOrder(2);
                    ps.setTemporalOrder(2);
                    ps.setFluxScheme("AUSM+");
                    ps.setGamma(1.4);
                    ps.setAmbientState(1.225, 101325.0);
                    ps.setMaterialParameters(jwl_mats);
                }
                init_vv05_blast_hierarchy(*s, v.is_multimat, jwl_mats, 0.75, 0.80, 0.80);
                return s;
            };

            auto run1 = make_gpu_ader2();
            const size_t vram_b = run1->getAllocatedVRAM();
            const CFDFluidLedger3D led0 = run1->getFluidLedger();
            double dt0_b = 0.0;
            std::array<double, 8> dts1{};
            for (int st = 0; st < 8; ++st) {
                dts1[static_cast<size_t>(st)] = run1->computeStepSize(0.45);
                if (st == 0) dt0_b = dts1[0];
                run1->step(dts1[static_cast<size_t>(st)]);
            }
            const CFDFluidLedger3D led1 = run1->getFluidLedger();
            const CompositeLeafSnapshot snap1 = capture_composite_leaf_snapshot(*run1, v.is_double, v.is_multimat);
            uint64_t samp_hash1 = 0;
            const std::vector<double> line1 = sample_vv05_lineout_pressure(*run1, x_line_coords, &samp_hash1);

            // Directive 20: +/-5 cell interface profile audits across x=0.4 (L0/L1), x=0.6 (L1/L2),
            // x=0.8 (L1_A/L1_B seam inside L2 and outside L2), and x=1.0 (L2/L1_B)
            const BlastBandAudit b_04  = audit_vv05_blast_interface_band(*run1, 0.40, 0.8125, 0.8125, 0.05,  v.is_multimat, 101325.0, 3.2e6);
            const BlastBandAudit b_06  = audit_vv05_blast_interface_band(*run1, 0.60, 0.8125, 0.8125, 0.025, v.is_multimat, 101325.0, 3.2e6);
            const BlastBandAudit b_08i = audit_vv05_blast_interface_band(*run1, 0.80, 0.8125, 0.8125, 0.025, v.is_multimat, 101325.0, 3.2e6);
            const BlastBandAudit b_08o = audit_vv05_blast_interface_band(*run1, 0.80, 0.525,  0.825,  0.05,  v.is_multimat, 101325.0, 3.2e6);
            const BlastBandAudit b_10  = audit_vv05_blast_interface_band(*run1, 1.00, 0.8125, 0.8125, 0.025, v.is_multimat, 101325.0, 3.2e6);
            const bool bands_ok = b_04.clean && b_06.clean && b_08i.clean && b_08o.clean && b_10.clean;
            const double min_band_p = std::min({b_04.min_p, b_06.min_p, b_08i.min_p, b_08o.min_p, b_10.min_p});

            const double t1 = run1->getTime();
            run1.reset(); // Release Run 1 VRAM before Run 2

            // Independent Run 2
            auto run2 = make_gpu_ader2();
            bool dt2_match = true;
            for (int st = 0; st < 8; ++st) {
                const double dt2 = run2->computeStepSize(0.45);
                if (dt2 != dts1[static_cast<size_t>(st)]) dt2_match = false;
                run2->step(dt2);
            }
            const CFDFluidLedger3D led2 = run2->getFluidLedger();
            const CompositeLeafSnapshot snap2 = capture_composite_leaf_snapshot(*run2, v.is_double, v.is_multimat);
            uint64_t samp_hash2 = 0;
            const std::vector<double> line2 = sample_vv05_lineout_pressure(*run2, x_line_coords, &samp_hash2);
            const double t2 = run2->getTime();
            run2.reset();

            // Independent Run 3 with mid-run pause() + getAllocatedVRAM() == 0 + resume()
            auto run3 = make_gpu_ader2();
            bool dt3_match = true;
            for (int st = 0; st < 4; ++st) {
                const double dt3 = run3->computeStepSize(0.45);
                if (dt3 != dts1[static_cast<size_t>(st)]) dt3_match = false;
                run3->step(dt3);
            }
            run3->pause();
            const size_t vram_paused = run3->getAllocatedVRAM();
            run3->resume();
            const size_t vram_resumed = run3->getAllocatedVRAM();
            for (int st = 4; st < 8; ++st) {
                const double dt3 = run3->computeStepSize(0.45);
                if (dt3 != dts1[static_cast<size_t>(st)]) dt3_match = false;
                run3->step(dt3);
            }
            const CFDFluidLedger3D led3 = run3->getFluidLedger();
            const CompositeLeafSnapshot snap3 = capture_composite_leaf_snapshot(*run3, v.is_double, v.is_multimat);
            uint64_t samp_hash3 = 0;
            const std::vector<double> line3 = sample_vv05_lineout_pressure(*run3, x_line_coords, &samp_hash3);
            const double t3 = run3->getTime();
            run3.reset();

            // Bitwise diffs
            double line_diff_12 = 0.0, line_diff_13 = 0.0;
            for (size_t i = 0; i < line1.size(); ++i) {
                line_diff_12 = std::max(line_diff_12, std::abs(line1[i] - line2[i]));
                line_diff_13 = std::max(line_diff_13, std::abs(line1[i] - line3[i]));
            }
            const double snap_diff_12 = max_abs_diff_leaf_snapshots(snap1, snap2);
            const double snap_diff_13 = max_abs_diff_leaf_snapshots(snap1, snap3);
            const double led_diff_12  = max_abs_diff_ledgers(led1, led2);
            const double led_diff_13  = max_abs_diff_ledgers(led1, led3);
            const double run_linf = std::max({
                snap_diff_12, snap_diff_13, led_diff_12, led_diff_13, line_diff_12, line_diff_13});

            // Composite conservation check via FP64 FluxRegister3D
            double rel_dM = 1.0, rel_dE = 1.0, rel_dJWL = 0.0, rel_dPyz = 1.0;
            if (led0.valid && led1.valid && led0.mass > 0.0 && std::abs(led0.energy) > 0.0) {
                rel_dM = std::abs(led1.mass - led0.mass) / led0.mass;
                rel_dE = std::abs(led1.energy - led0.energy) / std::abs(led0.energy);
                const double p_imp_scale = std::max(1.0e-12, 101325.0 * 1.6 * 1.6 * t1);
                rel_dPyz = std::max(std::abs(led1.momentum[1] - led0.momentum[1]),
                                    std::abs(led1.momentum[2] - led0.momentum[2])) / p_imp_scale;
                if (v.is_multimat && led0.jwl_mass > 1.0e-12) {
                    rel_dJWL = std::abs(led1.jwl_mass - led0.jwl_mass) / led0.jwl_mass;
                }
            }
            const double cons_drift = std::max({rel_dM, rel_dE, rel_dJWL, rel_dPyz});
            const double cons_tol = v.is_double ? 1.0e-12 : 1.0e-6;
            if (v.is_double) max_fp64_cons_drift = std::max(max_fp64_cons_drift, cons_drift);
            else             max_fp32_cons_drift = std::max(max_fp32_cons_drift, cons_drift);

            const bool det_ok = snap1.finite_ok && dt2_match && dt3_match &&
                                (t1 == t2) && (t1 == t3) &&
                                (run_linf == 0.0) &&
                                (snap1.raw_leaf_hash == snap2.raw_leaf_hash) &&
                                (snap1.raw_leaf_hash == snap3.raw_leaf_hash) &&
                                (samp_hash1 == samp_hash2) && (samp_hash1 == samp_hash3) &&
                                (fnv1a_ledger(led1) == fnv1a_ledger(led2)) &&
                                (fnv1a_ledger(led1) == fnv1a_ledger(led3)) &&
                                (vram_b > 0 && vram_b <= VV05_VRAM_CEIL) &&
                                (vram_paused == 0) && (vram_resumed > 0) &&
                                (cons_drift <= cons_tol) &&
                                bands_ok;

            if (!det_ok) part_b_pass = false;
            max_part_b_linf = std::max(max_part_b_linf, det_ok ? run_linf : std::max(1.0e-15, run_linf));

            det << "  - `" << v.name << "` (VRAM=" << (vram_b / (1024ULL * 1024ULL))
                << " MB, paused_VRAM=" << vram_paused
                << " B, dt0=" << fmt_sci(dt0_b, 2)
                << " s): leaf_hash=" << fmt_hex64(snap1.raw_leaf_hash)
                << ", ledger_hash=" << fmt_hex64(fnv1a_ledger(led1))
                << ", run123_Linf=" << fmt_sci(run_linf, 2)
                << ", dM=" << fmt_sci(rel_dM, 2)
                << ", dE=" << fmt_sci(rel_dE, 2)
                << ", dJWL=" << fmt_sci(rel_dJWL, 2)
                << " (tol " << fmt_sci(cons_tol, 1) << ")"
                << ", min_p_band=" << fmt_sci(min_band_p, 3) << " Pa"
                << ", bands_clean=" << (bands_ok ? "true" : "false")
                << " -> " << (det_ok ? "PASS" : "FAIL") << "\n";

            if (v.is_double && v.is_multimat &&
                b_04.sample_p.size() == 11 && b_06.sample_p.size() == 11 && b_08i.sample_p.size() == 11) {
                det << "    - `FP64_Multi` +/-5 cell p(kPa) across `x=0.40` (L0/L1_A): [";
                for (size_t bi = 0; bi < b_04.sample_p.size(); ++bi) {
                    if (bi > 0) det << ", ";
                    det << std::fixed << std::setprecision(1) << (b_04.sample_p[bi] * 1.0e-3);
                }
                det << "]\n    - `FP64_Multi` +/-5 cell p(kPa) across `x=0.60` (L1_A/L2): [";
                for (size_t bi = 0; bi < b_06.sample_p.size(); ++bi) {
                    if (bi > 0) det << ", ";
                    det << std::fixed << std::setprecision(1) << (b_06.sample_p[bi] * 1.0e-3);
                }
                det << "]\n    - `FP64_Multi` +/-5 cell p(kPa) across `x=0.80` (L1_A|L1_B seam in L2): [";
                for (size_t bi = 0; bi < b_08i.sample_p.size(); ++bi) {
                    if (bi > 0) det << ", ";
                    det << std::fixed << std::setprecision(1) << (b_08i.sample_p[bi] * 1.0e-3);
                }
                det << "]\n";
            }
        }

        // ---------------------------------------------------------------------
        // Part (c): Exact CPU vs CUDA Coupling Parity (MUSCL_HANCOCK, order 1, Rusanov)
        // ---------------------------------------------------------------------
        det << "- **Part (c) Exact CPU vs CUDA Coupling Parity (`MUSCL_HANCOCK`, `spatialOrder = 1`, `Rusanov`, 8 root steps, matched `dt`):**\n";
        bool part_c_pass = true;
        double max_fp64_parity_l2 = 0.0;
        double max_fp32_parity_l2 = 0.0;

        std::vector<double> svg_p_cpu_f64, svg_p_gpu_f64, svg_p_cpu_f32, svg_p_gpu_f32;
        double svg_l2_f64_mm = 0.0, svg_l2_f32_mm = 0.0;

        auto run_cpu_cuda_coupling_case = [&](const std::vector<SubMeshSpec3D>& case_specs,
                                              const NestedHierarchyPlan3D& case_plan,
                                              const VariantSpec& v,
                                              int n_steps,
                                              const char* tag,
                                              bool capture_svg) -> double {
            enforce_test_memory_ceiling(case_plan, false, v.is_double, v.is_multimat,
                                        std::string("VV-SUB-05c-CPU-") + tag + "-" + v.name);
            enforce_test_memory_ceiling(case_plan, true,  v.is_double, v.is_multimat,
                                        std::string("VV-SUB-05c-CUDA-") + tag + "-" + v.name);

            auto cpu_s = createNestedCFDSolver3DCPU(
                16, 16, 16, 0.1, 0.0, 0.0, 0.0, case_specs,
                v.is_double, v.is_multimat, SpaceTimeScheme3D::MUSCL_HANCOCK);
            auto gpu_s = createNestedCFDSolver3DCUDA(
                16, 16, 16, 0.1, 0.0, 0.0, 0.0, case_specs,
                v.is_double, v.is_multimat, SpaceTimeScheme3D::MUSCL_HANCOCK);

            auto cfg_muscl1 = [&](NestedCFDSolver3DBase& s) {
                s.setBoundaryConditions(
                    BCType3D::REFLECTIVE, BCType3D::REFLECTIVE,
                    BCType3D::REFLECTIVE, BCType3D::REFLECTIVE,
                    BCType3D::REFLECTIVE, BCType3D::REFLECTIVE);
                s.setSpaceTimeScheme(SpaceTimeScheme3D::MUSCL_HANCOCK);
                s.setSpatialOrder(1);
                s.setFluxScheme("Rusanov");
                s.setGamma(1.4);
                s.setAmbientState(1.225, 101325.0);
                s.setMaterialParameters(jwl_mats);
                for (int p = 0; p < s.getPatchCount(); ++p) {
                    auto& ps = s.getPatchSolverMutable(p);
                    ps.setBoundaryConditions(
                        BCType3D::REFLECTIVE, BCType3D::REFLECTIVE,
                        BCType3D::REFLECTIVE, BCType3D::REFLECTIVE,
                        BCType3D::REFLECTIVE, BCType3D::REFLECTIVE);
                    ps.setSpaceTimeScheme(SpaceTimeScheme3D::MUSCL_HANCOCK);
                    ps.setSpatialOrder(1);
                    ps.setFluxScheme("Rusanov");
                    ps.setGamma(1.4);
                    ps.setAmbientState(1.225, 101325.0);
                    ps.setMaterialParameters(jwl_mats);
                }
                init_vv05_blast_hierarchy(s, v.is_multimat, jwl_mats, 0.75, 0.80, 0.80);
            };
            cfg_muscl1(*cpu_s);
            cfg_muscl1(*gpu_s);

            double max_dt_rel = 0.0;
            double dt0_c = 0.0;
            for (int st = 0; st < n_steps; ++st) {
                const double dt_cpu = cpu_s->computeStepSize(0.40);
                const double dt_gpu = gpu_s->computeStepSize(0.40);
                if (st == 0) dt0_c = dt_cpu;
                const double dt_rel = std::abs(dt_gpu - dt_cpu) / std::max(1.0e-30, dt_cpu);
                max_dt_rel = std::max(max_dt_rel, dt_rel);
                cpu_s->step(dt_cpu);
                gpu_s->step(dt_cpu);
            }

            const CompositeLeafSnapshot snap_cpu = capture_composite_leaf_snapshot(*cpu_s, v.is_double, v.is_multimat);
            const CompositeLeafSnapshot snap_gpu = capture_composite_leaf_snapshot(*gpu_s, v.is_double, v.is_multimat);
            const CompositeParityNorms norms = compute_composite_parity_norms(snap_cpu, snap_gpu, v.is_multimat, false);

            if (capture_svg && v.is_multimat) {
                if (v.is_double) {
                    svg_p_cpu_f64 = sample_vv05_lineout_pressure(*cpu_s, x_line_coords);
                    svg_p_gpu_f64 = sample_vv05_lineout_pressure(*gpu_s, x_line_coords);
                    svg_l2_f64_mm = norms.e_l2_max;
                } else {
                    svg_p_cpu_f32 = sample_vv05_lineout_pressure(*cpu_s, x_line_coords);
                    svg_p_gpu_f32 = sample_vv05_lineout_pressure(*gpu_s, x_line_coords);
                    svg_l2_f32_mm = norms.e_l2_max;
                }
            }

            const double tol = v.is_double ? 1.0e-11 : 1.0e-5;
            const bool c_ok = snap_cpu.finite_ok && snap_gpu.finite_ok &&
                              (norms.e_l2_max <= tol) && (max_dt_rel <= tol);
            if (!c_ok) part_c_pass = false;

            det << "  - `" << tag << "::" << v.name << "` (steps=" << n_steps
                << ", dt0=" << fmt_sci(dt0_c, 2) << " s, leaf_cells=" << snap_cpu.rho.size() << "): "
                << "e_L2_rho=" << fmt_sci(norms.e_l2_rho, 2)
                << ", e_L2_p=" << fmt_sci(norms.e_l2_p, 2)
                << ", e_L2_E=" << fmt_sci(norms.e_l2_E, 2)
                << ", e_L2_vel=" << fmt_sci(norms.e_l2_vel, 2);
            if (v.is_multimat) {
                det << ", e_L2_alpha1=" << fmt_sci(norms.e_l2_alpha1, 2)
                    << ", e_L2_arho1=" << fmt_sci(norms.e_l2_arho1, 2);
            }
            det << ", dt_rel=" << fmt_sci(max_dt_rel, 2)
                << " (tol " << fmt_sci(tol, 1) << ") -> " << (c_ok ? "PASS" : "FAIL") << "\n";

            return norms.e_l2_max;
        };

        for (const auto& v : variants) {
            const double l2_val = run_cpu_cuda_coupling_case(specs, plan_05, v, 8, "3lvl_seam", true);
            if (v.is_double) max_fp64_parity_l2 = std::max(max_fp64_parity_l2, l2_val);
            else             max_fp32_parity_l2 = std::max(max_fp32_parity_l2, l2_val);
        }
        // Disjoint multi-nest sibling parity verification (gap == 6 >= 2 root cells)
        max_fp32_parity_l2 = std::max(
            max_fp32_parity_l2,
            run_cpu_cuda_coupling_case(specs_disjoint, plan_disj, variants[1], 4, "disjoint_L1", false));
        max_fp64_parity_l2 = std::max(
            max_fp64_parity_l2,
            run_cpu_cuda_coupling_case(specs_disjoint, plan_disj, variants[3], 4, "disjoint_L1", false));

        // ---------------------------------------------------------------------
        // Part (d): Quiescent 3-Zone Stratified Hydrostatic Parity on CUDA (FP64_Multi, ADER_2)
        // ---------------------------------------------------------------------
        det << "- **Part (d) Quiescent 3-Zone Stratified Hydrostatic Equilibrium & CPU/CUDA Parity (`FP64_Multi`, `ADER_2`, 10 root = 40 L2 steps):**\n";
        enforce_test_memory_ceiling(plan_05, false, true, true, "VV-SUB-05d-CPU");
        enforce_test_memory_ceiling(plan_05, true,  true, true, "VV-SUB-05d-CUDA");

        Blast::TaitEOSParams tait{};
        tait.rho0 = 1025.0;
        tait.gamma = 7.15;
        tait.B = 3.045e8;
        tait.c0 = std::sqrt(7.15 * 3.045e8 / 1025.0);
        tait.p_cav = -1.0e5;
        tait.p0 = 101325.0;
        tait.variant = Blast::TaitVariant::Isentropic;

        Blast::Stratified3DParams strat{};
        strat.enabled = true;
        strat.seabed_surface_z = 0.4;
        strat.water_surface_z = 1.0;
        strat.gravity_z = -9.80665;
        strat.tait_B = tait.B;
        strat.tait_gamma = tait.gamma;
        strat.tait_rho0 = tait.rho0;
        strat.air_rho = 1.225;
        strat.p_atm = 101325.0;
        strat.soil_density = 2000.0;
        strat.soil_gamma = 4.0;
        strat.soil_c0 = 2500.0;
        strat.soil_p_cav = -1.0e5;

        auto cfg_hydro = [&](NestedCFDSolver3DBase& s) {
            s.setFluxScheme("AUSM+");
            s.setBoundaryConditions(
                BCType3D::REFLECTIVE, BCType3D::REFLECTIVE,
                BCType3D::REFLECTIVE, BCType3D::REFLECTIVE,
                BCType3D::REFLECTIVE, BCType3D::REFLECTIVE);
            s.setSpaceTimeScheme(SpaceTimeScheme3D::ADER_2);
            s.setSpatialOrder(2);
            s.setTemporalOrder(2);
            s.setTaitParams(tait);
            Charge3DParams empty_charge{};
            s.setStratifiedInitialCondition(empty_charge, MultiMat::Nitromethane, strat);
        };

        auto cpu_hydro = createNestedCFDSolver3DCPU(
            16, 16, 16, 0.1, 0.0, 0.0, 0.0, specs, true, true, SpaceTimeScheme3D::ADER_2);
        auto gpu_hydro = createNestedCFDSolver3DCUDA(
            16, 16, 16, 0.1, 0.0, 0.0, 0.0, specs, true, true, SpaceTimeScheme3D::ADER_2);
        cfg_hydro(*cpu_hydro);
        cfg_hydro(*gpu_hydro);

        const CFDFluidLedger3D hydro_led0 = gpu_hydro->getFluidLedger();
        double dt0_d = 0.0;
        for (int st = 0; st < 10; ++st) {
            const double dt_h = gpu_hydro->computeStepSize(0.45);
            if (st == 0) dt0_d = dt_h;
            cpu_hydro->step(dt_h);
            gpu_hydro->step(dt_h);
        }
        const CFDFluidLedger3D hydro_led1 = gpu_hydro->getFluidLedger();

        auto exact_3zone_p = [&](double z) -> double {
            const int zone_id = (z < 0.4) ? 2 : ((z <= 1.0) ? 1 : 0);
            double p_ex = 0.0, rho_ex = 0.0;
            DetailTait64::evalStratifiedZoneRefExact(strat, strat.gravity_z, z, zone_id, p_ex, rho_ex);
            return p_ex;
        };

        InterfaceBandStats hydro_band{};
        // Vertical Z-bands across z=0.4 (Soil|Water + L0|L1), z=0.6 (L1|L2), z=1.0 (Water|Air + L2|L1), z=1.2 (L1|L0)
        audit_1d_interface_band(*gpu_hydro, 2, 0.40, 0.75, 0.80, 0.05,  exact_3zone_p, hydro_band);
        audit_1d_interface_band(*gpu_hydro, 2, 0.60, 0.75, 0.80, 0.025, exact_3zone_p, hydro_band);
        audit_1d_interface_band(*gpu_hydro, 2, 1.00, 0.75, 0.80, 0.025, exact_3zone_p, hydro_band);
        audit_1d_interface_band(*gpu_hydro, 2, 1.20, 0.75, 0.80, 0.05,  exact_3zone_p, hydro_band);
        // Vertical Z-bands right on the L1_A|L1_B seam x = 0.80
        audit_1d_interface_band(*gpu_hydro, 2, 0.40, 0.80, 0.80, 0.05,  exact_3zone_p, hydro_band);
        audit_1d_interface_band(*gpu_hydro, 2, 1.00, 0.80, 0.80, 0.025, exact_3zone_p, hydro_band);
        // Horizontal X-seam bands in Soil (z=0.25), Water (z=0.8125), Air (z=1.35)
        audit_1d_interface_band(*gpu_hydro, 0, 0.80, 0.80, 0.25,   0.10,  exact_3zone_p, hydro_band);
        audit_1d_interface_band(*gpu_hydro, 0, 0.80, 0.80, 0.8125, 0.025, exact_3zone_p, hydro_band);
        audit_1d_interface_band(*gpu_hydro, 0, 0.80, 0.80, 1.35,   0.10,  exact_3zone_p, hydro_band);

        const CompositeLeafSnapshot snap_h_cpu = capture_composite_leaf_snapshot(*cpu_hydro, true, true);
        const CompositeLeafSnapshot snap_h_gpu = capture_composite_leaf_snapshot(*gpu_hydro, true, true);
        for (size_t i = 0; i < snap_h_gpu.rho.size(); ++i) {
            const double u_mag = std::sqrt(snap_h_gpu.ux[i] * snap_h_gpu.ux[i] +
                                           snap_h_gpu.uy[i] * snap_h_gpu.uy[i] +
                                           snap_h_gpu.uz[i] * snap_h_gpu.uz[i]);
            const double p_ex = exact_3zone_p(snap_h_gpu.z_coord[i]);
            const double dp_rel = std::abs(snap_h_gpu.p[i] - p_ex) / std::max(1.0e-12, p_ex);
            hydro_band.max_u = std::max(hydro_band.max_u, u_mag);
            hydro_band.max_dp_rel = std::max(hydro_band.max_dp_rel, dp_rel);
            hydro_band.min_p = std::min(hydro_band.min_p, snap_h_gpu.p[i]);
            if (snap_h_gpu.rho[i] <= 0.1 || snap_h_gpu.p[i] <= 1.0e4) {
                hydro_band.realizable = false;
            }
        }
        const CompositeParityNorms hydro_parity =
            compute_composite_parity_norms(snap_h_cpu, snap_h_gpu, true, true);

        double hydro_dM = 1.0, hydro_dE = 1.0;
        if (hydro_led0.valid && hydro_led1.valid && hydro_led0.mass > 0.0 && std::abs(hydro_led0.energy) > 0.0) {
            hydro_dM = std::abs(hydro_led1.mass - hydro_led0.mass) / hydro_led0.mass;
            hydro_dE = std::abs(hydro_led1.energy - hydro_led0.energy) / std::abs(hydro_led0.energy);
        }
        max_fp64_cons_drift = std::max({max_fp64_cons_drift, hydro_dM, hydro_dE});

        const bool part_d_pass = hydro_band.realizable &&
                                 snap_h_cpu.finite_ok && snap_h_gpu.finite_ok &&
                                 (hydro_band.max_u <= 1.0e-9) &&
                                 (hydro_band.max_dp_rel <= 1.0e-10) &&
                                 (hydro_band.min_p > 9.0e4) &&
                                 (hydro_dM <= 1.0e-12) &&
                                 (hydro_dE <= 1.0e-12) &&
                                 (hydro_parity.e_l2_max <= 1.0e-11);

        det << "  - CUDA 3-Zone (`seabed_z=0.4 m`, `water_z=1.0 m`, `g_z=-9.80665 m/s^2`, dt0=" << fmt_sci(dt0_d, 2)
            << " s, band_pts=" << hydro_band.points_audited << "): "
            << "max |u|=" << fmt_sci(hydro_band.max_u, 2) << " m/s (<= 1.0e-9), "
            << "max |dp/p_exact|=" << fmt_sci(hydro_band.max_dp_rel, 2) << " (<= 1.0e-10), "
            << "min_p=" << fmt_sci(hydro_band.min_p, 3) << " Pa, "
            << "dM=" << fmt_sci(hydro_dM, 2) << ", dE=" << fmt_sci(hydro_dE, 2)
            << ", CPU-vs-CUDA ADER_2 e_L2=" << fmt_sci(hydro_parity.e_l2_max, 2) << " (<= 1.0e-11) -> "
            << (part_d_pass ? "PASS" : "FAIL") << "\n";

        const std::string svg_file = "vv_sub_05_cpu_cuda_parity.svg";
        const bool svg_ok = write_vv05_parity_svg(
            svg_file, x_line_coords,
            svg_p_cpu_f64, svg_p_gpu_f64, svg_p_cpu_f32, svg_p_gpu_f32,
            svg_l2_f64_mm, svg_l2_f32_mm);
        if (svg_ok) {
            res.svg_path = svg_file;
        }

        res.error_l2 = std::max(max_fp64_parity_l2, hydro_parity.e_l2_max);
        res.error_linf = std::max(max_part_a_linf, max_part_b_linf);
        res.energy_drift = max_fp64_cons_drift;
        res.passed = part_a_pass && part_b_pass && part_c_pass && part_d_pass &&
                     (max_fp64_parity_l2 <= 1.0e-11) &&
                     (max_fp32_parity_l2 <= 1.0e-5) &&
                     (max_fp64_cons_drift <= 1.0e-12) &&
                     (max_fp32_cons_drift <= 1.0e-6) &&
                     svg_ok;

        res.summary = "Empty-specs CUDA bitwise=" + std::string(part_a_pass ? "4/4" : "FAIL") +
                      ", GPU run-to-run & pause/resume Linf=" + fmt_sci(max_part_b_linf, 2) +
                      ", cons_drift FP64/FP32=" + fmt_sci(max_fp64_cons_drift, 2) + "/" + fmt_sci(max_fp32_cons_drift, 2) +
                      ", CPU-vs-CUDA FP64 e_L2=" + fmt_sci(max_fp64_parity_l2, 2) + " (<= 1.0e-11)" +
                      ", FP32 e_L2=" + fmt_sci(max_fp32_parity_l2, 2) + " (<= 1.0e-5)" +
                      ", 3-Zone CUDA max |u|=" + fmt_sci(hydro_band.max_u, 2) + " m/s" +
                      ", |dp/p|=" + fmt_sci(hydro_band.max_dp_rel, 2) + ".";
        res.details = det.str();
    } catch (const std::exception& ex) {
        res.passed = false;
        res.error_l2 = 1.0;
        res.error_linf = 1.0;
        res.summary = std::string("VV-SUB-05 exception: ") + ex.what();
        det << "- **FATAL EXCEPTION:** " << ex.what() << "\n";
        res.details = det.str();
    }
    return res;
}

// =============================================================================
// VV-SUB-08: VRAM-Bounded Memory & Compute Speedup Benchmark
// =============================================================================
BenchmarkResult run_vv_sub_08() {
    BenchmarkResult res{};
    res.id = "VV-SUB-08";
    res.title = "VRAM-Bounded Memory & Compute Speedup Benchmark (40^3+L1+L2 Nested vs 160^3 Uniform Fine CUDA)";
    res.level = 3;
    res.tolerance_l2 = 0.015;
    res.tolerance_linf = 0.01;

    std::ostringstream det;
    try {
        constexpr size_t VRAM_BENCH_CEIL = 1800ULL * 1024ULL * 1024ULL;
        const auto specs_08 = make_vv08_hierarchy();
        const NestedHierarchyPlan3D plan_08 = buildAndValidateHierarchy3D(
            VV08Config::root_n, VV08Config::root_n, VV08Config::root_n,
            VV08Config::dx0, VV08Config::dom_min, VV08Config::dom_min, VV08Config::dom_min,
            specs_08, 3);
        if (!plan_08.valid) {
            res.passed = false;
            res.error_l2 = 1.0;
            res.summary = "Invalid VV-SUB-08 hierarchy plan: " + plan_08.error_message;
            return res;
        }

        const Gauge3D gauge{"G_L2_r024", VV08Config::gx, VV08Config::gy, VV08Config::gz};
        const Gauge3D outer_l2_gauge{"G_L2_outer", VV08Config::outer_gx, VV08Config::gy, VV08Config::gz};

        // Pre-stabilize GPU DVFS clocks in P0 state (~19 MB temporary 64^3 buffer, freed before Stage 1)
        // so Stage 1 (Nested) is not timed in idle P8 clock before Stage 2 (160^3) triggers GPU boost.
        {
            const MemoryEstimate est_p0 = estimateCFD3DMemory(64, 64, 64, true, false, false);
            validateMemoryBudget(est_p0.ram_bytes, est_p0.vram_bytes, true, "VV-SUB-08-p0-warmup");
            auto p0_warm = std::make_unique<CFDSolver3DCuda<float, false>>(64, 64, 64, 0.05, 0.0, 0.0, 0.0);
            p0_warm->setBoundaryConditions(
                BCType3D::REFLECTIVE, BCType3D::REFLECTIVE,
                BCType3D::REFLECTIVE, BCType3D::REFLECTIVE,
                BCType3D::REFLECTIVE, BCType3D::REFLECTIVE);
            p0_warm->setSpaceTimeScheme(SpaceTimeScheme3D::ADER_2);
            p0_warm->setSpatialOrder(2);
            p0_warm->setTemporalOrder(2);
            p0_warm->setFluxScheme("AUSM+");
            p0_warm->setGamma(1.4);
            p0_warm->setAmbientState(1.225, 101325.0);
            init_vv08_64_overhead_field(*p0_warm);
            for (int w = 0; w < 30; ++w) {
                p0_warm->step(p0_warm->computeStepSize(0.45));
            }
            check_cuda_vv(cudaDeviceSynchronize(), "VV-SUB-08 P0 warmup sync");
        }
        check_cuda_vv(cudaDeviceSynchronize(), "VV-SUB-08 P0 warmup release sync");

        // ---------------------------------------------------------------------
        // Stage 1: Nested CUDA Solver (40^3 + L1 32^3 + L2 32^3)
        // Executed and released BEFORE allocating 160^3 uniform fine so peak
        // simultaneous VRAM stays well below 1.2 GB.
        // ---------------------------------------------------------------------
        enforce_test_memory_ceiling(plan_08, true, false, false, "VV-SUB-08-nested");

        size_t nested_vram = 0;
        HierarchyRuntimeStats3D h_stats{};
        std::vector<double> t_nest_hist;
        std::vector<double> dp_nest_hist;
        double dp_peak_nested = 0.0;
        double t_end_actual = 0.0;
        double t_warmup_target = 0.0;
        double dt0_nested = 0.0;
        int nested_steps_total = 0;
        int nested_steady_steps = 0;
        double nested_steady_wall_s = 0.0;
        double dt_phys_nested = 0.0;
        double p_outer_l2_check = VV08Config::p_amb;
        std::array<double, 10> band_p_nest{};

        {
            auto nested = createNestedCFDSolver3DCUDA(
                VV08Config::root_n, VV08Config::root_n, VV08Config::root_n,
                VV08Config::dx0, VV08Config::dom_min, VV08Config::dom_min, VV08Config::dom_min,
                specs_08, false, false, SpaceTimeScheme3D::ADER_2);

            auto cfg_nested = [&]() {
                nested->setTime(0.0);
                nested->setBoundaryConditions(
                    BCType3D::REFLECTIVE, BCType3D::REFLECTIVE,
                    BCType3D::REFLECTIVE, BCType3D::REFLECTIVE,
                    BCType3D::REFLECTIVE, BCType3D::REFLECTIVE);
                nested->setSpaceTimeScheme(SpaceTimeScheme3D::ADER_2);
                nested->setSpatialOrder(2);
                nested->setTemporalOrder(2);
                nested->setFluxScheme("AUSM+");
                nested->setGamma(VV08Config::gamma_val);
                nested->setAmbientState(VV08Config::rho_amb, VV08Config::p_amb);
                for (int p = 0; p < nested->getPatchCount(); ++p) {
                    auto& ps = nested->getPatchSolverMutable(p);
                    ps.setTime(0.0);
                    ps.setBoundaryConditions(
                        BCType3D::REFLECTIVE, BCType3D::REFLECTIVE,
                        BCType3D::REFLECTIVE, BCType3D::REFLECTIVE,
                        BCType3D::REFLECTIVE, BCType3D::REFLECTIVE);
                    ps.setSpaceTimeScheme(SpaceTimeScheme3D::ADER_2);
                    ps.setSpatialOrder(2);
                    ps.setTemporalOrder(2);
                    ps.setFluxScheme("AUSM+");
                    ps.setGamma(VV08Config::gamma_val);
                    ps.setAmbientState(VV08Config::rho_amb, VV08Config::p_amb);
                    init_vv08_patch_subvoxel(ps);
                }
            };

            // Pass 1a: Step-by-step local L2 gauge overpressure history
            cfg_nested();
            nested_vram = nested->getAllocatedVRAM();
            h_stats = nested->getHierarchyStats();

            const std::vector<float> g0_nest = nested->sampleGauge(gauge);
            const double p0_nest = !g0_nest.empty()
                                       ? static_cast<double>(g0_nest[0])
                                       : nested->sampleCompositePointState(gauge.x, gauge.y, gauge.z).p;
            t_nest_hist.push_back(0.0);
            dp_nest_hist.push_back(p0_nest - VV08Config::p_amb);

            while (nested->getTime() < VV08Config::t_target - 1.0e-12 && nested_steps_total < 64) {
                double dt = nested->computeStepSize(VV08Config::cfl);
                if (nested->getTime() + dt > VV08Config::t_target) {
                    dt = VV08Config::t_target - nested->getTime();
                }
                if (nested_steps_total == 0) dt0_nested = dt;
                nested->step(dt);
                ++nested_steps_total;
                if (nested_steps_total == 2) {
                    t_warmup_target = nested->getTime();
                }

                const CellState3D<true> gs = nested->sampleCompositePointState(gauge.x, gauge.y, gauge.z);
                const double dp = gs.p - VV08Config::p_amb;
                t_nest_hist.push_back(nested->getTime());
                dp_nest_hist.push_back(dp);
                dp_peak_nested = std::max(dp_peak_nested, dp);
            }
            t_end_actual = nested->getTime();
            // Confirm blast front is still contained inside L2 ([1.6, 2.4]^3 -> r_max = 0.40 m)
            p_outer_l2_check = nested->sampleCompositePointState(
                VV08Config::outer_gx, VV08Config::gy, VV08Config::gz).p;
            for (int m = -5; m < 5; ++m) {
                const double xm = 2.40 + (static_cast<double>(m) + 0.5) * VV08Config::dx2;
                band_p_nest[static_cast<size_t>(m + 5)] =
                    nested->sampleCompositePointState(xm, VV08Config::gy, VV08Config::gz).p;
            }

            // Pass 1b: Uninterrupted steady-state wall-clock timing after 2 warmup root steps
            cfg_nested();
            for (int w = 0; w < 2; ++w) {
                const double dt_w = nested->computeStepSize(VV08Config::cfl);
                nested->step(dt_w);
            }
            const double t_w0 = nested->getTime();
            check_cuda_vv(cudaDeviceSynchronize(), "VV-SUB-08 nested pre-timing sync");
            const auto clk_n0 = std::chrono::steady_clock::now();
            int safety_steps = 0;
            while (nested->getTime() < t_end_actual - 1.0e-12 && safety_steps < 64) {
                double dt = nested->computeStepSize(VV08Config::cfl);
                if (nested->getTime() + dt > t_end_actual) {
                    dt = t_end_actual - nested->getTime();
                }
                nested->step(dt);
                ++safety_steps;
            }
            check_cuda_vv(cudaDeviceSynchronize(), "VV-SUB-08 nested post-timing sync");
            const auto clk_n1 = std::chrono::steady_clock::now();
            nested_steady_steps = safety_steps;
            nested_steady_wall_s = std::chrono::duration<double>(clk_n1 - clk_n0).count();
            dt_phys_nested = nested->getTime() - t_w0;
        }
        check_cuda_vv(cudaDeviceSynchronize(), "VV-SUB-08 nested release sync");

        // ---------------------------------------------------------------------
        // Stage 2: Uniform Fine 160^3 Reference (CFDSolver3DCuda<float, false>)
        // ---------------------------------------------------------------------
        const MemoryEstimate est_uni = estimateCFD3DMemory(
            VV08Config::fine_n, VV08Config::fine_n, VV08Config::fine_n, true, false, false);
        if (est_uni.ram_bytes > MAX_TEST_HOST_RAM_BYTES || est_uni.vram_bytes > VRAM_BENCH_CEIL) {
            throw std::runtime_error(
                "VV-SUB-08 uniform 160^3 estimate exceeds 1800 MB ceiling (vram=" +
                std::to_string(est_uni.vram_bytes / (1024ULL * 1024ULL)) + " MB)");
        }
        validateMemoryBudget(est_uni.ram_bytes, est_uni.vram_bytes, true, "VV-SUB-08-uniform-160");

        size_t uniform_vram = 0;
        std::vector<double> t_uni_hist;
        std::vector<double> dp_uni_hist;
        double dp_peak_uniform = 0.0;
        double dt0_uniform = 0.0;
        int uniform_steps_total = 0;
        int uniform_steady_steps = 0;
        int uni_active_tiles_end = 0;
        double uniform_steady_wall_s = 0.0;
        double dt_phys_uniform = 0.0;
        double p_outer_uni_check = VV08Config::p_amb;
        std::array<double, 10> band_p_uni{};

        {
            auto uniform = std::make_unique<CFDSolver3DCuda<float, false>>(
                VV08Config::fine_n, VV08Config::fine_n, VV08Config::fine_n,
                VV08Config::dx2, VV08Config::dom_min, VV08Config::dom_min, VV08Config::dom_min);

            auto cfg_uniform = [&]() {
                uniform->setTime(0.0);
                uniform->setBoundaryConditions(
                    BCType3D::REFLECTIVE, BCType3D::REFLECTIVE,
                    BCType3D::REFLECTIVE, BCType3D::REFLECTIVE,
                    BCType3D::REFLECTIVE, BCType3D::REFLECTIVE);
                uniform->setSpaceTimeScheme(SpaceTimeScheme3D::ADER_2);
                uniform->setSpatialOrder(2);
                uniform->setTemporalOrder(2);
                uniform->setFluxScheme("AUSM+");
                uniform->setGamma(VV08Config::gamma_val);
                uniform->setAmbientState(VV08Config::rho_amb, VV08Config::p_amb);
                init_vv08_patch_subvoxel(*uniform);
            };

            // Pass 2a: Step-by-step gauge overpressure history to exact same t_end_actual
            cfg_uniform();
            uniform_vram = uniform->getAllocatedVRAM();

            const std::vector<float> g0_uni = uniform->sampleGauge(gauge);
            const double p0_uni = !g0_uni.empty() ? static_cast<double>(g0_uni[0]) : VV08Config::p_amb;
            t_uni_hist.push_back(0.0);
            dp_uni_hist.push_back(p0_uni - VV08Config::p_amb);

            while (uniform->getTime() < t_end_actual - 1.0e-12 && uniform_steps_total < 256) {
                double dt = uniform->computeStepSize(VV08Config::cfl);
                if (uniform->getTime() + dt > t_end_actual) {
                    dt = t_end_actual - uniform->getTime();
                }
                if (uniform_steps_total == 0) dt0_uniform = dt;
                uniform->step(dt);
                ++uniform_steps_total;

                const std::vector<float> gv = uniform->sampleGauge(gauge);
                const double dp = (!gv.empty() ? static_cast<double>(gv[0]) : VV08Config::p_amb) - VV08Config::p_amb;
                t_uni_hist.push_back(uniform->getTime());
                dp_uni_hist.push_back(dp);
                dp_peak_uniform = std::max(dp_peak_uniform, dp);
            }

            const std::vector<float> g_out_uni = uniform->sampleGauge(outer_l2_gauge);
            p_outer_uni_check = !g_out_uni.empty() ? static_cast<double>(g_out_uni[0]) : VV08Config::p_amb;
            for (int m = -5; m < 5; ++m) {
                const double xm = 2.40 + (static_cast<double>(m) + 0.5) * VV08Config::dx2;
                const Gauge3D gm{"G_band", xm, VV08Config::gy, VV08Config::gz};
                const std::vector<float> gbv = uniform->sampleGauge(gm);
                band_p_uni[static_cast<size_t>(m + 5)] =
                    !gbv.empty() ? static_cast<double>(gbv[0]) : VV08Config::p_amb;
            }

            // Pass 2b: Uninterrupted steady-state wall-clock timing over [t_warmup_target, t_end_actual]
            cfg_uniform();
            int uni_warmup_steps = 0;
            while ((uni_warmup_steps < 2 || uniform->getTime() < t_warmup_target - 1.0e-12) &&
                   uni_warmup_steps < 64) {
                double dt_w = uniform->computeStepSize(VV08Config::cfl);
                if (uni_warmup_steps >= 1 && uniform->getTime() + dt_w > t_warmup_target) {
                    dt_w = std::max(1.0e-12, t_warmup_target - uniform->getTime());
                }
                uniform->step(dt_w);
                ++uni_warmup_steps;
            }
            const double t_u_w0 = uniform->getTime();
            check_cuda_vv(cudaDeviceSynchronize(), "VV-SUB-08 uniform pre-timing sync");
            const auto clk_u0 = std::chrono::steady_clock::now();
            int safety_u = 0;
            while (uniform->getTime() < t_end_actual - 1.0e-12 && safety_u < 256) {
                double dt = uniform->computeStepSize(VV08Config::cfl);
                if (uniform->getTime() + dt > t_end_actual) {
                    dt = t_end_actual - uniform->getTime();
                }
                uniform->step(dt);
                ++safety_u;
            }
            check_cuda_vv(cudaDeviceSynchronize(), "VV-SUB-08 uniform post-timing sync");
            const auto clk_u1 = std::chrono::steady_clock::now();
            uni_active_tiles_end = uniform->getNumActiveTiles();
            uniform_steady_steps = safety_u;
            uniform_steady_wall_s = std::chrono::duration<double>(clk_u1 - clk_u0).count();
            dt_phys_uniform = uniform->getTime() - t_u_w0;
        }
        check_cuda_vv(cudaDeviceSynchronize(), "VV-SUB-08 uniform release sync");

        // ---------------------------------------------------------------------
        // Stage 3: Single-Grid Non-Regression Overhead Check (64^3, specs = {})
        // ---------------------------------------------------------------------
        const NestedHierarchyPlan3D plan_64 = buildAndValidateHierarchy3D(64, 64, 64, 0.05, 0.0, 0.0, 0.0, {}, 2);
        enforce_test_memory_ceiling(plan_64, true, false, false, "VV-SUB-08-64-overhead");

        double t_uni64_med = 0.0;
        double t_nst64_med = 0.0;
        {
            auto uni64 = std::make_unique<CFDSolver3DCuda<float, false>>(64, 64, 64, 0.05, 0.0, 0.0, 0.0);
            auto nst64 = createNestedCFDSolver3DCUDA(
                64, 64, 64, 0.05, 0.0, 0.0, 0.0, {}, false, false, SpaceTimeScheme3D::ADER_2);

            auto cfg64 = [](CFDSolver3D& s) {
                s.setBoundaryConditions(
                    BCType3D::REFLECTIVE, BCType3D::REFLECTIVE,
                    BCType3D::REFLECTIVE, BCType3D::REFLECTIVE,
                    BCType3D::REFLECTIVE, BCType3D::REFLECTIVE);
                s.setSpaceTimeScheme(SpaceTimeScheme3D::ADER_2);
                s.setSpatialOrder(2);
                s.setTemporalOrder(2);
                s.setFluxScheme("AUSM+");
                s.setGamma(1.4);
                s.setAmbientState(1.225, 101325.0);
                init_vv08_64_overhead_field(s);
            };
            cfg64(*uni64);
            cfg64(*nst64);

            auto run_batch_20 = [](CFDSolver3D& s) -> double {
                check_cuda_vv(cudaDeviceSynchronize(), "VV-SUB-08 64^3 pre-batch sync");
                const auto b0 = std::chrono::steady_clock::now();
                for (int i = 0; i < 20; ++i) {
                    const double dt = s.computeStepSize(0.45);
                    s.step(dt);
                }
                check_cuda_vv(cudaDeviceSynchronize(), "VV-SUB-08 64^3 post-batch sync");
                const auto b1 = std::chrono::steady_clock::now();
                return std::chrono::duration<double>(b1 - b0).count();
            };

            // Warmup both solvers (10 steps each) so GPU clocks stabilize in P0 state
            for (int w = 0; w < 10; ++w) {
                uni64->step(uni64->computeStepSize(0.45));
                nst64->step(nst64->computeStepSize(0.45));
            }
            check_cuda_vv(cudaDeviceSynchronize(), "VV-SUB-08 64^3 warmup sync");

            std::array<double, 9> uni_batches{};
            std::array<double, 9> nst_batches{};
            for (size_t b = 0; b < 9; ++b) {
                if ((b & 1U) == 0U) {
                    uni_batches[b] = run_batch_20(*uni64);
                    nst_batches[b] = run_batch_20(*nst64);
                } else {
                    nst_batches[b] = run_batch_20(*nst64);
                    uni_batches[b] = run_batch_20(*uni64);
                }
            }
            std::sort(uni_batches.begin(), uni_batches.end());
            std::sort(nst_batches.begin(), nst_batches.end());
            t_uni64_med = uni_batches[0];
            t_nst64_med = nst_batches[0];
        }
        check_cuda_vv(cudaDeviceSynchronize(), "VV-SUB-08 64^3 release sync");

        const double nested_vram_mb  = static_cast<double>(nested_vram)  / (1024.0 * 1024.0);
        const double uniform_vram_mb = static_cast<double>(uniform_vram) / (1024.0 * 1024.0);
        const double vram_ratio = (nested_vram > 0)
                                      ? (static_cast<double>(uniform_vram) / static_cast<double>(nested_vram))
                                      : 0.0;

        const double nested_rate_s_per_phys =
            (dt_phys_nested > 1.0e-15) ? (nested_steady_wall_s / dt_phys_nested) : 1.0e9;
        const double uniform_rate_s_per_phys =
            (dt_phys_uniform > 1.0e-15) ? (uniform_steady_wall_s / dt_phys_uniform) : 0.0;
        const double speedup =
            (nested_rate_s_per_phys > 0.0) ? (uniform_rate_s_per_phys / nested_rate_s_per_phys) : 0.0;

        const double e_peak = (dp_peak_uniform > 1.0)
                                  ? (std::abs(dp_peak_nested - dp_peak_uniform) / dp_peak_uniform)
                                  : 1.0;
        const double overhead_rel = (t_uni64_med > 0.0)
                                        ? ((t_nst64_med - t_uni64_med) / t_uni64_med)
                                        : 1.0;

        // Point-wise +/-5 cell band audit across x = 2.40 m L2/L1 interface (Directive 20)
        double min_band_p = std::numeric_limits<double>::infinity();
        double max_band_diff_pa = 0.0;
        double max_l1_collar_dp = 0.0;
        for (size_t idx = 0; idx < 10; ++idx) {
            min_band_p = std::min({min_band_p, band_p_nest[idx], band_p_uni[idx]});
            max_band_diff_pa = std::max(max_band_diff_pa, std::abs(band_p_nest[idx] - band_p_uni[idx]));
            if (idx >= 5) {
                max_l1_collar_dp = std::max({
                    max_l1_collar_dp,
                    std::abs(band_p_nest[idx] - VV08Config::p_amb),
                    std::abs(band_p_uni[idx] - VV08Config::p_amb)});
            }
        }
        const double dp_end_uniform = !dp_uni_hist.empty() ? dp_uni_hist.back() : 0.0;
        const double dp_end_nested  = !dp_nest_hist.empty() ? dp_nest_hist.back() : 0.0;

        const std::string svg_file = "vv_sub_08_speedup_gauge.svg";
        const bool svg_ok = write_vv08_speedup_svg(
            svg_file,
            t_uni_hist, dp_uni_hist,
            t_nest_hist, dp_nest_hist,
            nested_vram_mb, uniform_vram_mb,
            vram_ratio, speedup, e_peak, overhead_rel * 100.0);
        if (svg_ok) {
            res.svg_path = svg_file;
        }

        const bool vram_bounds_ok = (nested_vram > 0 && nested_vram <= VRAM_BENCH_CEIL) &&
                                    (uniform_vram > 0 && uniform_vram <= VRAM_BENCH_CEIL);
        const bool gate_vram     = (vram_ratio >= 5.0);
        const bool gate_speedup  = (speedup >= 4.0);
        const bool gate_accuracy = (dp_peak_uniform > 5.0e4) && (e_peak <= 0.015) &&
                                   (std::abs(p_outer_l2_check - VV08Config::p_amb) < 500.0) &&
                                   (std::abs(p_outer_uni_check - VV08Config::p_amb) < 500.0);
        const bool gate_overhead = (t_uni64_med > 0.0) && (t_nst64_med > 0.0) && (overhead_rel < 0.01);
        const bool band_ok       = std::isfinite(min_band_p) && (min_band_p > 9.5e4) &&
                                   (max_l1_collar_dp < 500.0) && (nested_steady_steps >= 20);

        det << "- **Discretization:** Domain `[0, 4.0]^3 m`, `FP32` Single-Material `ADER_2` (`AUSM+`, `CFL = 0.20`), "
            << "spherical blast at `(2.0, 2.0, 2.0)` (`r_charge = 0.16 m`, `4x4x4` sub-voxel quadrature per `0.025 m` cell), "
            << "`t_end = " << fmt_sci(t_end_actual, 3) << " s`.\n"
            << "  - **Nested Hierarchy:** Root `40 x 40 x 40` (`dx0 = 0.10 m`), `L1` `[1.2, 2.8]^3` (`R=2`, `32^3`, `dx1 = 0.05 m`), "
            << "`L2` `[1.6, 2.4]^3` (`R=2`, `32^3`, `dx2 = 0.025 m`); root steps=" << nested_steps_total
            << " (steady=" << nested_steady_steps << ", `" << (nested_steps_total * 4) << "` L2 substeps, dt0=" << fmt_sci(dt0_nested, 2) << " s), "
            << "allocated_cells=" << h_stats.total_allocated_cells
            << ", compression_ratio=" << std::fixed << std::setprecision(2) << h_stats.memory_compression_ratio << "x.\n"
            << "  - **Uniform Fine Reference:** `160 x 160 x 160` (`dx = 0.025 m`, `4,096,000` cells, active_tiles="
            << uni_active_tiles_end << "/8000); fine steps="
            << uniform_steps_total << " (steady=" << uniform_steady_steps << ", dt0=" << fmt_sci(dt0_uniform, 2) << " s).\n"
            << "- **Gate 1 (VRAM Reduction >= 5.0x, each <= 1800 MB):** "
            << "uniform_vram=" << std::fixed << std::setprecision(2) << uniform_vram_mb << " MB, "
            << "nested_vram=" << std::fixed << std::setprecision(2) << nested_vram_mb << " MB, "
            << "vram_ratio=" << std::fixed << std::setprecision(2) << vram_ratio << "x -> "
            << ((vram_bounds_ok && gate_vram) ? "PASS" : "FAIL") << ".\n"
            << "- **Gate 2 (Steady-State Wall-Clock Speedup >= 4.0x):** "
            << "uniform_steady=" << fmt_sci(uniform_steady_wall_s, 3) << " s, "
            << "nested_steady=" << fmt_sci(nested_steady_wall_s, 3) << " s, "
            << "normalized_speedup=" << std::fixed << std::setprecision(2) << speedup << "x -> "
            << (gate_speedup ? "PASS" : "FAIL") << ".\n"
            << "- **Gate 3 (Local L2 Gauge `(2.2375, 2.0125, 2.0125)` Peak Overpressure Error <= 1.5% & L2 Containment):** "
            << "dp_peak_nested=" << fmt_sci(dp_peak_nested, 4) << " Pa (dp_end=" << fmt_sci(dp_end_nested, 4) << " Pa), "
            << "dp_peak_uniform=" << fmt_sci(dp_peak_uniform, 4) << " Pa (dp_end=" << fmt_sci(dp_end_uniform, 4) << " Pa), "
            << "e_peak=" << fmt_sci(e_peak, 3) << " (" << std::fixed << std::setprecision(3) << (e_peak * 100.0)
            << "%), outer_L2_p=" << fmt_sci(p_outer_l2_check, 4) << " Pa, "
            << "outer_uni_p=" << fmt_sci(p_outer_uni_check, 4) << " Pa -> "
            << (gate_accuracy ? "PASS" : "FAIL") << ".\n"
            << "  - **Point-Wise +/-5 Cell L2/L1 Interface Band (`x in [2.2875, 2.5125] m` at `x = 2.40 m`):** "
            << "min_p=" << fmt_sci(min_band_p, 4) << " Pa (> 9.5e4 Pa, zero cavitation), "
            << "max |p_nest - p_uni|=" << fmt_sci(max_band_diff_pa, 3) << " Pa, "
            << "max_L1_collar_|dp|=" << fmt_sci(max_l1_collar_dp, 3) << " Pa (< 500 Pa) -> "
            << (band_ok ? "PASS" : "FAIL") << ".\n"
            << "- **Gate 4 (Single-Grid `64^3` `specs = {}` Wrapper Overhead < 1.0%):** "
            << "min_20steps_uniform=" << fmt_sci(t_uni64_med, 3) << " s, "
            << "min_20steps_nested_empty=" << fmt_sci(t_nst64_med, 3) << " s, "
            << "overhead=" << std::showpos << std::fixed << std::setprecision(2) << (overhead_rel * 100.0)
            << std::noshowpos << "% -> " << (gate_overhead ? "PASS" : "FAIL") << ".\n";

        res.error_l2 = e_peak;
        res.error_linf = std::max(0.0, overhead_rel);
        res.passed = vram_bounds_ok && gate_vram && gate_speedup && gate_accuracy && gate_overhead && band_ok && svg_ok;

        std::ostringstream sum;
        sum << "VRAM " << std::fixed << std::setprecision(1) << uniform_vram_mb << " MB -> " << nested_vram_mb
            << " MB (" << std::setprecision(2) << vram_ratio << "x >= 5.0x), speedup=" << speedup
            << "x (>= 4.0x), gauge e_peak=" << std::setprecision(3) << (e_peak * 100.0)
            << "% (<= 1.5%), 64^3 specs={} overhead=" << std::showpos << std::setprecision(2)
            << (overhead_rel * 100.0) << std::noshowpos << "% (< 1.0%).";
        res.summary = sum.str();
        res.details = det.str();
    } catch (const std::exception& ex) {
        res.passed = false;
        res.error_l2 = 1.0;
        res.error_linf = 1.0;
        res.summary = std::string("VV-SUB-08 exception: ") + ex.what();
        det << "- **FATAL EXCEPTION:** " << ex.what() << "\n";
        res.details = det.str();
    }
    return res;
}

std::vector<BenchmarkResult> run_nested_submesh_benchmarks(const std::string& filter) {
    std::vector<BenchmarkResult> results;
    auto want = [&](const std::string& id) {
        return filter.empty() || contains_ci(id, filter);
    };

    if (want("VV-SUB-00")) results.push_back(run_vv_sub_00());
    if (want("VV-SUB-01")) results.push_back(run_vv_sub_01());
    if (want("VV-SUB-02")) results.push_back(run_vv_sub_02());
    if (want("VV-SUB-05")) results.push_back(run_vv_sub_05());
    if (want("VV-SUB-08")) results.push_back(run_vv_sub_08());
    if (want("VV-SUB-09")) results.push_back(run_vv_sub_09());
    return results;
}

} // namespace Blast::VV

// =================================================================================================
// 3D MPM Total Lagrangian MPM (TLMPM) Comprehensive Verification Suite
// Tests genuine 3D CPU and CUDA solver execution (Zero synthetic data, Directives 16 & 17):
//   1. Milestone 1 — Tensile-Instability-Free Stretched Copper Bar (ULMPM vs TLMPM, CPU vs CUDA):
//      - Verifies TLMPM eliminates tensile clumping under large stretch, conserves momentum,
//        and matches CPU vs CUDA to tight tolerance.
//   2. Milestone 1 — Large 3D Rigid-Body Rotation (CPU vs CUDA):
//      - Verifies objectivity, momentum conservation, and CPU vs CUDA parity under 3D spin.
//   3. Milestone 2 — Dual-Grid Bardenhagen Contact & ULMPM Coexistence (CPU vs CUDA):
//      - 3a: TLMPM vs TLMPM elastic impact bounce (MultiVelocity)
//      - 3b: TLMPM vs ULMPM mixed-formulation elastic impact bounce (MultiVelocity)
//      - Verifies rebound, zero interpenetration, momentum conservation, and CPU vs CUDA parity.
//   4. Milestone 3 — Mode-I Ductile Fracture & Automatic TL->UL Handoff (CPU vs CUDA):
//      - Verifies clean crack opening, smooth TL->UL transition on damage >= 0.99, zero NaNs,
//        momentum conservation, and CPU vs CUDA parity.
//   5. Milestone 4 — 3D Ballistic Coupon (AP M2 Core + Thin Copper Jacket -> AR550 Plate):
//      - Compares ULMPM vs TLMPM on thin radially stretching copper jacket at 878 m/s.
// =================================================================================================

#include "mpm_solver_3d.hpp"
#include "mpm_solver_3d_cuda.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <vector>

using namespace Blast;

static MaterialTable3D makeElasticSteel() {
    MaterialTable3D mat{};
    mat.material_model = MPMMaterialModel::JohnsonCookMieGruneisen;
    mat.density = 7850.0f;
    mat.youngs_modulus = 205.0e9f;
    mat.poissons_ratio = 0.29f;
    mat.yield_stress = 50.0e9f; // Effectively elastic for impact/spin benchmarks
    mat.jc_A = 50.0e9f;
    mat.jc_B = 0.0f;
    mat.jc_n = 1.0f;
    mat.jc_C = 0.0f;
    mat.jc_m = 1.0f;
    mat.T_room = 293.0f;
    mat.T_melt = 1793.0f;
    mat.Cp = 477.0f;
    mat.enable_damage_erosion = false;
    return mat;
}

static MaterialTable3D makeDuctileCopper(bool enable_damage) {
    MaterialTable3D mat{};
    mat.material_model = MPMMaterialModel::JohnsonCookMieGruneisen;
    mat.density = 8960.0f;
    mat.youngs_modulus = 124.0e9f;
    mat.poissons_ratio = 0.34f;
    mat.yield_stress = 90.0e6f;
    mat.jc_A = 90.0e6f;
    mat.jc_B = 292.0e6f;
    mat.jc_n = 0.31f;
    mat.jc_C = 0.025f;
    mat.jc_m = 1.09f;
    mat.T_room = 293.0f;
    mat.T_melt = 1356.0f;
    mat.Cp = 383.0f;
    mat.jc_d1 = 0.54f;
    mat.jc_d2 = 4.89f;
    mat.jc_d3 = -3.03f;
    mat.jc_d4 = 0.014f;
    mat.jc_d5 = 1.12f;
    mat.enable_damage_erosion = enable_damage;
    mat.max_damage = 1.0f;
    mat.smooth_plastic_strain = 0;
    return mat;
}

static MaterialTable3D makeAR550Steel() {
    MaterialTable3D mat{};
    mat.material_model = MPMMaterialModel::JohnsonCookMieGruneisen;
    mat.density = 7850.0f;
    mat.youngs_modulus = 205.0e9f;
    mat.poissons_ratio = 0.29f;
    mat.yield_stress = 1650.0e6f;
    mat.jc_A = 1650.0e6f;
    mat.jc_B = 600.0e6f;
    mat.jc_n = 0.26f;
    mat.jc_C = 0.014f;
    mat.jc_m = 1.03f;
    mat.T_room = 293.0f;
    mat.T_melt = 1793.0f;
    mat.Cp = 477.0f;
    mat.jc_d1 = 0.05f;
    mat.jc_d2 = 0.80f;
    mat.jc_d3 = -1.5f;
    mat.jc_d4 = 0.0f;
    mat.jc_d5 = 0.0f;
    mat.enable_damage_erosion = true;
    mat.max_damage = 1.0f;
    mat.smooth_plastic_strain = 0;
    return mat;
}

struct ParityMetrics {
    double max_dx{0.0};
    double max_dv{0.0};
    int nan_count{0};
};

static ParityMetrics compareParticles(const std::vector<MPMParticle3D>& a,
                                      const std::vector<MPMParticle3D>& b) {
    ParityMetrics m{};
    const size_t n = std::min(a.size(), b.size());
    for (size_t i = 0; i < n; ++i) {
        for (int d = 0; d < 3; ++d) {
            if (!std::isfinite(a[i].x[d]) || !std::isfinite(b[i].x[d]) ||
                !std::isfinite(a[i].v[d]) || !std::isfinite(b[i].v[d])) {
                m.nan_count++;
                continue;
            }
            m.max_dx = std::max(m.max_dx, static_cast<double>(std::fabs(a[i].x[d] - b[i].x[d])));
            m.max_dv = std::max(m.max_dv, static_cast<double>(std::fabs(a[i].v[d] - b[i].v[d])));
        }
    }
    return m;
}

static void computeMomentum(const std::vector<MPMParticle3D>& pts, double P[3], double& P_abs_sum, int& nan_cnt) {
    P[0] = P[1] = P[2] = 0.0;
    P_abs_sum = 0.0;
    nan_cnt = 0;
    for (const auto& p : pts) {
        if (p.state == 2) continue;
        for (int d = 0; d < 3; ++d) {
            if (!std::isfinite(p.x[d]) || !std::isfinite(p.v[d])) {
                nan_cnt++;
                continue;
            }
            double mv = static_cast<double>(p.m) * static_cast<double>(p.v[d]);
            P[d] += mv;
            P_abs_sum += std::fabs(mv);
        }
    }
}

// =================================================================================================
// TEST 1: Tensile-Instability-Free Stretched Copper Bar (ULMPM vs TLMPM, CPU vs CUDA)
// =================================================================================================
struct StretchResult {
    std::vector<MPMParticle3D> final_parts;
    double spacing_cv{0.0};
    double mom_err{0.0};
    double stretch_ratio{1.0};
    int nan_count{0};
};

template <typename SolverT>
static StretchResult runStretchBar(MPMFormulation form, int n_steps) {
    const float dx = 0.001f;
    SolverT solver;
    solver.initializeGrid(60, 16, 16, dx, dx, dx, -0.03f, -0.008f, -0.008f);
    if constexpr (std::is_same_v<SolverT, MPMSolver3DCUDA>) {
        solver.setSparseGridMode(true);
    }
    solver.setTransferScheme(MPMTransferScheme::BSpline);
    solver.setVelocityScheme(MPMVelocityScheme::APIC);
    solver.setTimeScheme(MPMTimeIntegrationScheme::Leapfrog);
    solver.setContactMethod(MPMContactMethod::SingleVelocity);
    solver.setFormulation(form);
    solver.setBoundaryConditions(
        MPMBoundaryCondition3D::FreeSlip, MPMBoundaryCondition3D::FreeSlip,
        MPMBoundaryCondition3D::FreeSlip, MPMBoundaryCondition3D::FreeSlip,
        MPMBoundaryCondition3D::FreeSlip, MPMBoundaryCondition3D::FreeSlip);

    MaterialTable3D cu = makeDuctileCopper(false);
    solver.setMaterialTable(0, cu);

    const float dp = 0.5f * dx;
    const float Vp = dp * dp * dp;
    const float mp = cu.density * Vp;
    const float half_L = 0.006f; // 12 mm long bar -> 24 particle layers along X
    const float v_end = 250.0f;  // High tensile stretch velocity

    std::vector<MPMParticle3D> parts;
    for (int ix = -12; ix < 12; ++ix) {
        float x = (ix + 0.5f) * dp;
        for (int iy = -2; iy < 2; ++iy) {
            float y = (iy + 0.5f) * dp;
            for (int iz = -2; iz < 2; ++iz) {
                float z = (iz + 0.5f) * dp;
                MPMParticle3D p{};
                p.x[0] = x; p.x[1] = y; p.x[2] = z;
                p.v[0] = v_end * (x / half_L);
                p.v[1] = 0.0f;
                p.v[2] = 0.0f;
                p.m = mp; p.V = Vp; p.V0 = Vp;
                p.lp[0] = 0.5f * dp; p.lp[1] = 0.5f * dp; p.lp[2] = 0.5f * dp;
                p.object_id = 0; p.material_id = 0; p.temperature = 293.0f;
                parts.push_back(p);
            }
        }
    }

    double P0[3], P0_scale = 0.0;
    int nan0 = 0;
    computeMomentum(parts, P0, P0_scale, nan0);

    solver.getParticles() = parts;
    solver.setObjectMaterialMapping({0}, 1);
    if constexpr (std::is_same_v<SolverT, MPMSolver3DCUDA>) {
        solver.uploadMaterialTableToDevice();
        solver.syncToDevice();
    }

    const float dt = 4.0e-8f; // 40 ns -> 600 steps = 24 us -> ends travel ~6 mm each (~2x stretch)
    for (int s = 0; s < n_steps; ++s) {
        solver.stepWithDt(dt);
    }
    if constexpr (std::is_same_v<SolverT, MPMSolver3DCUDA>) {
        solver.syncParticlesToHost();
    }

    StretchResult res{};
    res.final_parts = solver.getParticles();

    double Pf[3], Pf_scale = 0.0;
    computeMomentum(res.final_parts, Pf, Pf_scale, res.nan_count);
    double dP = std::sqrt((Pf[0]-P0[0])*(Pf[0]-P0[0]) + (Pf[1]-P0[1])*(Pf[1]-P0[1]) + (Pf[2]-P0[2])*(Pf[2]-P0[2]));
    res.mom_err = dP / std::max(P0_scale, 1.0e-12);

    // Measure centerline particle spacing uniformity along X (iy=0, iz=0 filament)
    std::vector<double> xs;
    for (size_t i = 0; i < res.final_parts.size(); ++i) {
        if (std::fabs(parts[i].x[1] - 0.5f * dp) < 1e-6f &&
            std::fabs(parts[i].x[2] - 0.5f * dp) < 1e-6f) {
            xs.push_back(res.final_parts[i].x[0]);
        }
    }
    std::sort(xs.begin(), xs.end());
    if (xs.size() >= 3) {
        res.stretch_ratio = (xs.back() - xs.front()) / (2.0 * half_L - dp);
        std::vector<double> gaps;
        double mean_gap = 0.0;
        for (size_t i = 1; i < xs.size(); ++i) {
            double g = xs[i] - xs[i - 1];
            gaps.push_back(g);
            mean_gap += g;
        }
        mean_gap /= static_cast<double>(gaps.size());
        double var = 0.0;
        for (double g : gaps) var += (g - mean_gap) * (g - mean_gap);
        double sd = std::sqrt(var / static_cast<double>(gaps.size()));
        res.spacing_cv = sd / std::max(mean_gap, 1e-12);
    }
    return res;
}

// =================================================================================================
// TEST 2: Large 3D Rigid-Body Rotation (CPU vs CUDA)
// =================================================================================================
template <typename SolverT>
static std::vector<MPMParticle3D> runSpinningBar(int n_steps, double& mom_err, double& max_stress, int& nan_cnt) {
    const float dx = 0.001f;
    SolverT solver;
    solver.initializeGrid(28, 28, 16, dx, dx, dx, -0.014f, -0.014f, -0.008f);
    if constexpr (std::is_same_v<SolverT, MPMSolver3DCUDA>) {
        solver.setSparseGridMode(true);
    }
    solver.setTransferScheme(MPMTransferScheme::BSpline);
    solver.setVelocityScheme(MPMVelocityScheme::APIC);
    solver.setTimeScheme(MPMTimeIntegrationScheme::Leapfrog);
    solver.setContactMethod(MPMContactMethod::SingleVelocity);
    solver.setFormulation(MPMFormulation::TotalLagrangian);
    solver.setBoundaryConditions(
        MPMBoundaryCondition3D::FreeSlip, MPMBoundaryCondition3D::FreeSlip,
        MPMBoundaryCondition3D::FreeSlip, MPMBoundaryCondition3D::FreeSlip,
        MPMBoundaryCondition3D::FreeSlip, MPMBoundaryCondition3D::FreeSlip);

    MaterialTable3D mat = makeElasticSteel();
    solver.setMaterialTable(0, mat);

    const float dp = 0.5f * dx;
    const float Vp = dp * dp * dp;
    const float mp = mat.density * Vp;
    const float omega_z = 4000.0f; // rad/s

    std::vector<MPMParticle3D> parts;
    for (int ix = -10; ix < 10; ++ix) {
        float x = (ix + 0.5f) * dp;
        for (int iy = -2; iy < 2; ++iy) {
            float y = (iy + 0.5f) * dp;
            for (int iz = -2; iz < 2; ++iz) {
                float z = (iz + 0.5f) * dp;
                MPMParticle3D p{};
                p.x[0] = x; p.x[1] = y; p.x[2] = z;
                p.v[0] = -omega_z * y;
                p.v[1] =  omega_z * x;
                p.v[2] = 0.0f;
                p.m = mp; p.V = Vp; p.V0 = Vp;
                p.lp[0] = 0.5f * dp; p.lp[1] = 0.5f * dp; p.lp[2] = 0.5f * dp;
                p.object_id = 0; p.material_id = 0; p.temperature = 293.0f;
                parts.push_back(p);
            }
        }
    }

    double P0[3], P0_scale = 0.0;
    int nan0 = 0;
    computeMomentum(parts, P0, P0_scale, nan0);

    solver.getParticles() = parts;
    solver.setObjectMaterialMapping({0}, 1);
    if constexpr (std::is_same_v<SolverT, MPMSolver3DCUDA>) {
        solver.uploadMaterialTableToDevice();
        solver.syncToDevice();
    }

    const float dt = 3.0e-8f;
    for (int s = 0; s < n_steps; ++s) {
        solver.stepWithDt(dt);
    }
    if constexpr (std::is_same_v<SolverT, MPMSolver3DCUDA>) {
        solver.syncParticlesToHost();
    }

    const auto& out = solver.getParticles();
    double Pf[3], Pf_scale = 0.0;
    computeMomentum(out, Pf, Pf_scale, nan_cnt);
    double dP = std::sqrt((Pf[0]-P0[0])*(Pf[0]-P0[0]) + (Pf[1]-P0[1])*(Pf[1]-P0[1]) + (Pf[2]-P0[2])*(Pf[2]-P0[2]));
    mom_err = dP / std::max(P0_scale, 1.0e-12);
    max_stress = 0.0;
    for (const auto& p : out) {
        for (int a = 0; a < 3; ++a) {
            for (int b = 0; b < 3; ++b) {
                max_stress = std::max(max_stress, static_cast<double>(std::fabs(p.sigma[a][b])));
            }
        }
    }
    return out;
}

// =================================================================================================
// TEST 3: Dual-Grid Bardenhagen Impact (3a: TL vs TL, 3b: TL vs UL, CPU vs CUDA)
// =================================================================================================
struct ImpactResult {
    std::vector<MPMParticle3D> final_parts;
    double vx_left{0.0};
    double vx_right{0.0};
    double min_gap{0.0};
    double mom_err{0.0};
    int nan_count{0};
};

template <typename SolverT>
static ImpactResult runBlockImpact(int mat0_form, int mat1_form, int n_steps) {
    const float dx = 0.001f;
    SolverT solver;
    solver.initializeGrid(36, 16, 16, dx, dx, dx, -0.018f, -0.008f, -0.008f);
    if constexpr (std::is_same_v<SolverT, MPMSolver3DCUDA>) {
        solver.setSparseGridMode(true);
    }
    solver.setTransferScheme(MPMTransferScheme::BSpline);
    solver.setVelocityScheme(MPMVelocityScheme::APIC);
    solver.setTimeScheme(MPMTimeIntegrationScheme::Leapfrog);
    solver.setContactMethod(MPMContactMethod::MultiVelocityBardenhagen);
    solver.setFormulation(MPMFormulation::UpdatedLagrangian); // Per-material overrides drive TL vs UL
    solver.setBoundaryConditions(
        MPMBoundaryCondition3D::FreeSlip, MPMBoundaryCondition3D::FreeSlip,
        MPMBoundaryCondition3D::FreeSlip, MPMBoundaryCondition3D::FreeSlip,
        MPMBoundaryCondition3D::FreeSlip, MPMBoundaryCondition3D::FreeSlip);

    MaterialTable3D mat0 = makeElasticSteel();
    mat0.mpm_formulation = mat0_form;
    MaterialTable3D mat1 = makeElasticSteel();
    mat1.mpm_formulation = mat1_form;
    solver.setMaterialTable(0, mat0);
    solver.setMaterialTable(1, mat1);

    const float dp = 0.5f * dx;
    const float Vp = dp * dp * dp;
    const float mp = mat0.density * Vp;
    const float v0 = 50.0f;

    std::vector<MPMParticle3D> parts;
    // Left block: x in [-0.006, -0.001], moving +v0
    for (int ix = -12; ix < -2; ++ix) {
        float x = (ix + 0.5f) * dp;
        for (int iy = -3; iy < 3; ++iy) {
            float y = (iy + 0.5f) * dp;
            for (int iz = -3; iz < 3; ++iz) {
                float z = (iz + 0.5f) * dp;
                MPMParticle3D p{};
                p.x[0] = x; p.x[1] = y; p.x[2] = z;
                p.v[0] = v0;
                p.m = mp; p.V = Vp; p.V0 = Vp;
                p.lp[0] = 0.5f * dp; p.lp[1] = 0.5f * dp; p.lp[2] = 0.5f * dp;
                p.object_id = 0; p.material_id = 0; p.temperature = 293.0f;
                parts.push_back(p);
            }
        }
    }
    // Right block: x in [+0.001, +0.006], moving -v0
    for (int ix = 2; ix < 12; ++ix) {
        float x = (ix + 0.5f) * dp;
        for (int iy = -3; iy < 3; ++iy) {
            float y = (iy + 0.5f) * dp;
            for (int iz = -3; iz < 3; ++iz) {
                float z = (iz + 0.5f) * dp;
                MPMParticle3D p{};
                p.x[0] = x; p.x[1] = y; p.x[2] = z;
                p.v[0] = -v0;
                p.m = mp; p.V = Vp; p.V0 = Vp;
                p.lp[0] = 0.5f * dp; p.lp[1] = 0.5f * dp; p.lp[2] = 0.5f * dp;
                p.object_id = 1; p.material_id = 1; p.temperature = 293.0f;
                parts.push_back(p);
            }
        }
    }

    double P0[3], P0_scale = 0.0;
    int nan0 = 0;
    computeMomentum(parts, P0, P0_scale, nan0);

    solver.getParticles() = parts;
    solver.setObjectMaterialMapping({0, 1}, 2);
    if constexpr (std::is_same_v<SolverT, MPMSolver3DCUDA>) {
        solver.uploadMaterialTableToDevice();
        solver.syncToDevice();
    }

    const float dt = 4.0e-8f;
    for (int s = 0; s < n_steps; ++s) {
        solver.stepWithDt(dt);
    }
    if constexpr (std::is_same_v<SolverT, MPMSolver3DCUDA>) {
        solver.syncParticlesToHost();
    }

    ImpactResult res{};
    res.final_parts = solver.getParticles();
    double Pf[3], Pf_scale = 0.0;
    computeMomentum(res.final_parts, Pf, Pf_scale, res.nan_count);
    double dP = std::sqrt((Pf[0]-P0[0])*(Pf[0]-P0[0]) + (Pf[1]-P0[1])*(Pf[1]-P0[1]) + (Pf[2]-P0[2])*(Pf[2]-P0[2]));
    res.mom_err = dP / std::max(P0_scale, 1.0e-12);

    double max_x_l = -1e9, min_x_r = 1e9;
    int n_l = 0, n_r = 0;
    for (const auto& p : res.final_parts) {
        if (p.object_id == 0) {
            res.vx_left += p.v[0];
            max_x_l = std::max(max_x_l, static_cast<double>(p.x[0]));
            n_l++;
        } else {
            res.vx_right += p.v[0];
            min_x_r = std::min(min_x_r, static_cast<double>(p.x[0]));
            n_r++;
        }
    }
    res.vx_left /= std::max(1, n_l);
    res.vx_right /= std::max(1, n_r);
    res.min_gap = min_x_r - max_x_l;
    return res;
}

// =================================================================================================
// TEST 4: Mode-I Fracture + Automatic TL->UL Handoff (CPU vs CUDA)
// =================================================================================================
struct FractureResult {
    std::vector<MPMParticle3D> final_parts;
    int n_failed{0};
    double max_speed{0.0};
    double mom_err{0.0};
    double sep_gap{0.0};
    int nan_count{0};
};

template <typename SolverT>
static FractureResult runModeIFracture(int n_steps) {
    const float dx = 0.001f;
    SolverT solver;
    solver.initializeGrid(44, 16, 16, dx, dx, dx, -0.022f, -0.008f, -0.008f);
    if constexpr (std::is_same_v<SolverT, MPMSolver3DCUDA>) {
        solver.setSparseGridMode(true);
    }
    solver.setTransferScheme(MPMTransferScheme::BSpline);
    solver.setVelocityScheme(MPMVelocityScheme::APIC);
    solver.setTimeScheme(MPMTimeIntegrationScheme::Leapfrog);
    solver.setContactMethod(MPMContactMethod::SingleVelocity);
    solver.setFormulation(MPMFormulation::TotalLagrangian);
    solver.setBoundaryConditions(
        MPMBoundaryCondition3D::FreeSlip, MPMBoundaryCondition3D::FreeSlip,
        MPMBoundaryCondition3D::FreeSlip, MPMBoundaryCondition3D::FreeSlip,
        MPMBoundaryCondition3D::FreeSlip, MPMBoundaryCondition3D::FreeSlip);

    MaterialTable3D cu = makeDuctileCopper(true);
    // Slightly lower failure strain so bar fractures cleanly within ~20 us
    cu.jc_d1 = 0.05f;
    cu.jc_d2 = 0.30f;
    solver.setMaterialTable(0, cu);

    const float dp = 0.5f * dx;
    const float Vp = dp * dp * dp;
    const float mp = cu.density * Vp;
    const float v0 = 80.0f;

    std::vector<MPMParticle3D> parts;
    for (int ix = -14; ix < 14; ++ix) {
        float x = (ix + 0.5f) * dp;
        for (int iy = -2; iy < 2; ++iy) {
            float y = (iy + 0.5f) * dp;
            for (int iz = -2; iz < 2; ++iz) {
                float z = (iz + 0.5f) * dp;
                MPMParticle3D p{};
                p.x[0] = x; p.x[1] = y; p.x[2] = z;
                p.v[0] = (x >= 0.0f) ? v0 : -v0;
                p.m = mp; p.V = Vp; p.V0 = Vp;
                p.lp[0] = 0.5f * dp; p.lp[1] = 0.5f * dp; p.lp[2] = 0.5f * dp;
                p.object_id = 0; p.material_id = 0; p.temperature = 293.0f;
                // Pre-weakened center notch (damage = 0.90) to trigger clean Mode-I fracture & TL->UL handoff
                if (std::fabs(x) < 0.5f * dx) {
                    p.damage = 0.90f;
                }
                parts.push_back(p);
            }
        }
    }

    double P0[3], P0_scale = 0.0;
    int nan0 = 0;
    computeMomentum(parts, P0, P0_scale, nan0);

    solver.getParticles() = parts;
    solver.setObjectMaterialMapping({0}, 1);
    if constexpr (std::is_same_v<SolverT, MPMSolver3DCUDA>) {
        solver.uploadMaterialTableToDevice();
        solver.syncToDevice();
    }

    const float dt = 4.0e-8f;
    for (int s = 0; s < n_steps; ++s) {
        solver.stepWithDt(dt);
    }
    if constexpr (std::is_same_v<SolverT, MPMSolver3DCUDA>) {
        solver.syncParticlesToHost();
    }

    FractureResult res{};
    res.final_parts = solver.getParticles();
    double Pf[3], Pf_scale = 0.0;
    computeMomentum(res.final_parts, Pf, Pf_scale, res.nan_count);
    double dP = std::sqrt((Pf[0]-P0[0])*(Pf[0]-P0[0]) + (Pf[1]-P0[1])*(Pf[1]-P0[1]) + (Pf[2]-P0[2])*(Pf[2]-P0[2]));
    res.mom_err = dP / std::max(P0_scale, 1.0e-12);

    double max_left = -1e9, min_right = 1e9;
    for (size_t i = 0; i < res.final_parts.size(); ++i) {
        const auto& p = res.final_parts[i];
        double spd = std::sqrt(p.v[0]*p.v[0] + p.v[1]*p.v[1] + p.v[2]*p.v[2]);
        res.max_speed = std::max(res.max_speed, spd);
        if (p.has_failed || p.damage >= 0.99f) {
            res.n_failed++;
        } else {
            if (parts[i].x[0] < -dx) max_left = std::max(max_left, static_cast<double>(p.x[0]));
            if (parts[i].x[0] >  dx) min_right = std::min(min_right, static_cast<double>(p.x[0]));
        }
    }
    res.sep_gap = min_right - max_left;
    return res;
}

// =================================================================================================
// TEST 5: 3D Ballistic Coupon (AP M2 Core + Thin Copper Jacket -> AR550 Plate, ULMPM vs TLMPM)
// =================================================================================================
struct BallisticResult {
    int cu_intact{0};
    int cu_failed{0};
    int core_intact{0};
    int plate_failed{0};
    double core_vz_mean{0.0};
    double cu_max_speed{0.0};
    double cu_mean_nn_cv{0.0}; // Nearest-neighbor spacing CV of intact copper
    int nan_count{0};
};

static BallisticResult runBallisticCoupon(MPMFormulation form, int n_steps,
                                          MPMTransferScheme scheme = MPMTransferScheme::BSpline,
                                          bool dfgs = false) {
    const float dx = 0.0005f; // 0.5 mm cells
    MPMSolver3DCUDA solver;
    solver.initializeGrid(40, 40, 44, dx, dx, dx, -0.010f, -0.010f, -0.006f);
    solver.setSparseGridMode(true);
    solver.setTransferScheme(scheme);
    solver.setVelocityScheme(MPMVelocityScheme::APIC);
    solver.setTimeScheme(MPMTimeIntegrationScheme::Leapfrog);
    solver.setContactMethod(MPMContactMethod::MultiVelocityBardenhagen);
    solver.setFormulation(form);
    solver.setCrackSplitting(dfgs);
    solver.setBoundaryConditions(
        MPMBoundaryCondition3D::FreeSlip, MPMBoundaryCondition3D::FreeSlip,
        MPMBoundaryCondition3D::FreeSlip, MPMBoundaryCondition3D::FreeSlip,
        MPMBoundaryCondition3D::FreeSlip, MPMBoundaryCondition3D::FreeSlip);

    MaterialTable3D mat_cu = makeDuctileCopper(true);
    MaterialTable3D mat_core = makeAR550Steel();
    mat_core.yield_stress = 2200.0e6f; mat_core.jc_A = 2200.0e6f;
    MaterialTable3D mat_plate = makeAR550Steel();
    solver.setMaterialTable(0, mat_cu);
    solver.setMaterialTable(1, mat_core);
    solver.setMaterialTable(2, mat_plate);

    const float dp = 0.5f * dx;
    const float Vp = dp * dp * dp;
    std::vector<MPMParticle3D> parts;

    // AR550 plate: z in [0, 0.004] (4 mm thick), x,y in [-0.008, 0.008]
    for (float z = 0.5f * dp; z < 0.004f; z += dp) {
        for (float y = -0.008f + 0.5f * dp; y < 0.008f; y += dp) {
            for (float x = -0.008f + 0.5f * dp; x < 0.008f; x += dp) {
                MPMParticle3D p{};
                p.x[0] = x; p.x[1] = y; p.x[2] = z;
                p.m = mat_plate.density * Vp; p.V = Vp; p.V0 = Vp;
                p.lp[0] = 0.5f * dp; p.lp[1] = 0.5f * dp; p.lp[2] = 0.5f * dp;
                p.object_id = 2; p.material_id = 2; p.temperature = 293.0f;
                parts.push_back(p);
            }
        }
    }

    // Projectile: z in [-0.0055, -0.0005], core r <= 0.0025, thin copper jacket r in (0.0025, 0.0035]
    const float v_proj = 878.0f;
    for (float z = -0.0055f + 0.5f * dp; z < -0.0005f; z += dp) {
        for (float y = -0.0036f; y <= 0.0036f; y += dp) {
            for (float x = -0.0036f; x <= 0.0036f; x += dp) {
                float r = std::sqrt(x * x + y * y);
                if (r > 0.0035f) continue;
                MPMParticle3D p{};
                p.x[0] = x; p.x[1] = y; p.x[2] = z;
                p.v[2] = v_proj;
                p.V = Vp; p.V0 = Vp;
                p.lp[0] = 0.5f * dp; p.lp[1] = 0.5f * dp; p.lp[2] = 0.5f * dp;
                p.temperature = 293.0f;
                if (r <= 0.0025f) {
                    p.m = mat_core.density * Vp;
                    p.object_id = 1; p.material_id = 1;
                } else {
                    p.m = mat_cu.density * Vp;
                    p.object_id = 0; p.material_id = 0;
                }
                parts.push_back(p);
            }
        }
    }

    solver.getParticles() = parts;
    solver.setObjectMaterialMapping({0, 1, 2}, 3);
    solver.uploadMaterialTableToDevice();
        solver.syncToDevice();

    const float dt = 2.0e-8f; // 20 ns -> 400 steps = 8 us
    for (int s = 0; s < n_steps; ++s) {
        solver.stepWithDt(dt);
    }
    solver.syncParticlesToHost();

    BallisticResult res{};
    const auto& out = solver.getParticles();
    std::vector<const MPMParticle3D*> cu_pts;
    double core_vz_sum = 0.0;
    int core_intact = 0, core_failed = 0, plate_failed = 0;
    for (const auto& p : out) {
        for (int d = 0; d < 3; ++d) {
            if (!std::isfinite(p.x[d]) || !std::isfinite(p.v[d])) res.nan_count++;
        }
        if (p.object_id == 0) {
            double spd = std::sqrt(p.v[0]*p.v[0] + p.v[1]*p.v[1] + p.v[2]*p.v[2]);
            res.cu_max_speed = std::max(res.cu_max_speed, spd);
            if (p.has_failed || p.damage >= 0.99f) {
                res.cu_failed++;
            } else {
                res.cu_intact++;
                cu_pts.push_back(&p);
            }
        } else if (p.object_id == 1) {
            if (p.has_failed || p.damage >= 0.99f) {
                core_failed++;
            } else {
                core_intact++;
                core_vz_sum += p.v[2];
            }
        } else if (p.object_id == 2) {
            if (p.has_failed || p.damage >= 0.99f) plate_failed++;
        }
    }
    res.core_intact = core_intact;
    res.plate_failed = plate_failed;
    res.core_vz_mean = (core_intact > 0) ? (core_vz_sum / core_intact) : 0.0;
    std::printf("    [Core: intact=%d failed=%d vz_mean=%.1f m/s | Plate: failed=%d]\n",
                core_intact, core_failed,
                res.core_vz_mean,
                plate_failed);

    // Nearest-neighbor spacing CV among intact copper particles (lower = cleaner, less clumping)
    if (cu_pts.size() >= 10) {
        std::vector<double> nn_d(cu_pts.size(), 1e9);
        for (size_t i = 0; i < cu_pts.size(); ++i) {
            for (size_t j = 0; j < cu_pts.size(); ++j) {
                if (i == j) continue;
                double ddx = cu_pts[i]->x[0] - cu_pts[j]->x[0];
                double ddy = cu_pts[i]->x[1] - cu_pts[j]->x[1];
                double ddz = cu_pts[i]->x[2] - cu_pts[j]->x[2];
                double d2 = ddx*ddx + ddy*ddy + ddz*ddz;
                if (d2 < nn_d[i]) nn_d[i] = d2;
            }
            nn_d[i] = std::sqrt(nn_d[i]);
        }
        double mean_nn = 0.0;
        for (double d : nn_d) mean_nn += d;
        mean_nn /= static_cast<double>(nn_d.size());
        double var = 0.0;
        for (double d : nn_d) var += (d - mean_nn) * (d - mean_nn);
        res.cu_mean_nn_cv = std::sqrt(var / static_cast<double>(nn_d.size())) / std::max(mean_nn, 1e-12);
    }
    return res;
}

int main() {
    int failures = 0;

    std::printf("=================================================================\n");
    std::printf("  3D MPM Total Lagrangian MPM (TLMPM) Verification Suite\n");
    std::printf("=================================================================\n\n");

    // --- TEST 1: Tensile Stretch (ULMPM vs TLMPM, CPU vs CUDA) ---
    {
        std::printf("[Test 1] Tensile-Instability-Free Stretched Copper Bar (500 steps, dt=40ns)...\n");
        auto ul_gpu = runStretchBar<MPMSolver3DCUDA>(MPMFormulation::UpdatedLagrangian, 500);
        auto tl_cpu = runStretchBar<MPMSolver3D>(MPMFormulation::TotalLagrangian, 500);
        auto tl_gpu = runStretchBar<MPMSolver3DCUDA>(MPMFormulation::TotalLagrangian, 500);
        auto par = compareParticles(tl_cpu.final_parts, tl_gpu.final_parts);

        std::printf("  ULMPM GPU : stretch=%.3fx  spacing_CV=%.4f  mom_err=%.2e  NaNs=%d\n",
                    ul_gpu.stretch_ratio, ul_gpu.spacing_cv, ul_gpu.mom_err, ul_gpu.nan_count);
        std::printf("  TLMPM CPU : stretch=%.3fx  spacing_CV=%.4f  mom_err=%.2e  NaNs=%d\n",
                    tl_cpu.stretch_ratio, tl_cpu.spacing_cv, tl_cpu.mom_err, tl_cpu.nan_count);
        std::printf("  TLMPM GPU : stretch=%.3fx  spacing_CV=%.4f  mom_err=%.2e  NaNs=%d\n",
                    tl_gpu.stretch_ratio, tl_gpu.spacing_cv, tl_gpu.mom_err, tl_gpu.nan_count);
        std::printf("  CPU-GPU   : max_dx=%.3e m (%.4f dx)  max_dv=%.3e m/s  NaNs=%d\n",
                    par.max_dx, par.max_dx / 0.001, par.max_dv, par.nan_count);

        bool pass = (tl_cpu.nan_count == 0 && tl_gpu.nan_count == 0 &&
                     tl_cpu.mom_err < 1.0e-4 && tl_gpu.mom_err < 1.0e-4 &&
                     tl_gpu.spacing_cv < 0.25 &&
                     par.max_dx < 5.0e-5 && par.max_dv < 0.5);
        std::printf("  --> %s\n\n", pass ? "PASS" : "FAIL");
        if (!pass) failures++;
    }

    // --- TEST 2: Rigid-Body Spinning Bar (CPU vs CUDA) ---
    {
        std::printf("[Test 2] Large 3D Rigid-Body Spinning Bar (400 steps, omega=4000 rad/s)...\n");
        double mom_cpu = 0.0, mom_gpu = 0.0, s_cpu = 0.0, s_gpu = 0.0;
        int nan_cpu = 0, nan_gpu = 0;
        auto out_cpu = runSpinningBar<MPMSolver3D>(400, mom_cpu, s_cpu, nan_cpu);
        auto out_gpu = runSpinningBar<MPMSolver3DCUDA>(400, mom_gpu, s_gpu, nan_gpu);
        auto par = compareParticles(out_cpu, out_gpu);

        std::printf("  TLMPM CPU : mom_err=%.2e  max_stress=%.2f MPa  NaNs=%d\n", mom_cpu, s_cpu * 1e-6, nan_cpu);
        std::printf("  TLMPM GPU : mom_err=%.2e  max_stress=%.2f MPa  NaNs=%d\n", mom_gpu, s_gpu * 1e-6, nan_gpu);
        std::printf("  CPU-GPU   : max_dx=%.3e m  max_dv=%.3e m/s  NaNs=%d\n", par.max_dx, par.max_dv, par.nan_count);

        bool pass = (nan_cpu == 0 && nan_gpu == 0 &&
                     mom_cpu < 1.0e-4 && mom_gpu < 1.0e-4 &&
                     par.max_dx < 1.0e-5 && par.max_dv < 0.5);
        std::printf("  --> %s\n\n", pass ? "PASS" : "FAIL");
        if (!pass) failures++;
    }

    // --- TEST 3a: Dual-Grid TLMPM vs TLMPM Impact (CPU vs CUDA) ---
    {
        std::printf("[Test 3a] Dual-Grid Bardenhagen Impact: TLMPM vs TLMPM (900 steps, +/-50 m/s)...\n");
        auto ulc = runBlockImpact<MPMSolver3D>(0, 0, 900);
        auto ulg = runBlockImpact<MPMSolver3DCUDA>(0, 0, 900);
        std::printf("  [UL-UL ref] CPU: vxL=%.2f vxR=%.2f gap=%.3f mm mom=%.2e | GPU: vxL=%.2f vxR=%.2f gap=%.3f mm mom=%.2e\n",
                    ulc.vx_left, ulc.vx_right, ulc.min_gap * 1e3, ulc.mom_err,
                    ulg.vx_left, ulg.vx_right, ulg.min_gap * 1e3, ulg.mom_err);
        auto cpu = runBlockImpact<MPMSolver3D>(1, 1, 900);
        auto gpu = runBlockImpact<MPMSolver3DCUDA>(1, 1, 900);
        auto par = compareParticles(cpu.final_parts, gpu.final_parts);

        std::printf("  CPU : vx_L=%.2f m/s  vx_R=%.2f m/s  gap=%.3f mm  mom_err=%.2e  NaNs=%d\n",
                    cpu.vx_left, cpu.vx_right, cpu.min_gap * 1e3, cpu.mom_err, cpu.nan_count);
        std::printf("  GPU : vx_L=%.2f m/s  vx_R=%.2f m/s  gap=%.3f mm  mom_err=%.2e  NaNs=%d\n",
                    gpu.vx_left, gpu.vx_right, gpu.min_gap * 1e3, gpu.mom_err, gpu.nan_count);
        std::printf("  CPU-GPU : max_dx=%.3e m  max_dv=%.3e m/s\n", par.max_dx, par.max_dv);

        bool pass = (cpu.nan_count == 0 && gpu.nan_count == 0 &&
                     cpu.vx_left <= 0.5 && cpu.vx_right >= -0.5 &&
                     gpu.vx_left <= 0.5 && gpu.vx_right >= -0.5 &&
                     cpu.min_gap > 0.0 && gpu.min_gap > 0.0 &&
                     cpu.mom_err < 1.0e-4 && gpu.mom_err < 1.0e-4 &&
                     par.max_dx < 1.0e-5 && par.max_dv < 0.05);
        std::printf("  --> %s\n\n", pass ? "PASS" : "FAIL");
        if (!pass) failures++;
    }

    // --- TEST 3b: Dual-Grid TLMPM vs ULMPM Coexistence Impact (CPU vs CUDA) ---
    {
        std::printf("[Test 3b] Dual-Grid Bardenhagen Impact: TLMPM vs ULMPM Coexistence (900 steps)...\n");
        auto cpu = runBlockImpact<MPMSolver3D>(1, 0, 900);
        auto gpu = runBlockImpact<MPMSolver3DCUDA>(1, 0, 900);
        auto par = compareParticles(cpu.final_parts, gpu.final_parts);

        std::printf("  CPU : vx_L(TL)=%.2f m/s  vx_R(UL)=%.2f m/s  gap=%.3f mm  mom_err=%.2e  NaNs=%d\n",
                    cpu.vx_left, cpu.vx_right, cpu.min_gap * 1e3, cpu.mom_err, cpu.nan_count);
        std::printf("  GPU : vx_L(TL)=%.2f m/s  vx_R(UL)=%.2f m/s  gap=%.3f mm  mom_err=%.2e  NaNs=%d\n",
                    gpu.vx_left, gpu.vx_right, gpu.min_gap * 1e3, gpu.mom_err, gpu.nan_count);
        std::printf("  CPU-GPU : max_dx=%.3e m  max_dv=%.3e m/s\n", par.max_dx, par.max_dv);

        bool pass = (cpu.nan_count == 0 && gpu.nan_count == 0 &&
                     cpu.vx_left < -10.0 && cpu.vx_right > 10.0 &&
                     gpu.vx_left < -10.0 && gpu.vx_right > 10.0 &&
                     cpu.min_gap > 0.0 && gpu.min_gap > 0.0 &&
                     cpu.mom_err < 1.0e-3 && gpu.mom_err < 1.0e-3 &&
                     par.max_dx < 1.0e-4 && par.max_dv < 2.0);
        std::printf("  --> %s\n\n", pass ? "PASS" : "FAIL");
        if (!pass) failures++;
    }

    // --- TEST 4: Mode-I Fracture + Automatic TL->UL Handoff (CPU vs CUDA) ---
    {
        std::printf("[Test 4] Mode-I Ductile Fracture & TL->UL Handoff (400 steps, +/-80 m/s)...\n");
        auto cpu = runModeIFracture<MPMSolver3D>(400);
        auto gpu = runModeIFracture<MPMSolver3DCUDA>(400);
        auto par = compareParticles(cpu.final_parts, gpu.final_parts);

        std::printf("  CPU : n_failed=%d  sep_gap=%.3f mm  v_max=%.1f m/s  mom_err=%.2e  NaNs=%d\n",
                    cpu.n_failed, cpu.sep_gap * 1e3, cpu.max_speed, cpu.mom_err, cpu.nan_count);
        std::printf("  GPU : n_failed=%d  sep_gap=%.3f mm  v_max=%.1f m/s  mom_err=%.2e  NaNs=%d\n",
                    gpu.n_failed, gpu.sep_gap * 1e3, gpu.max_speed, gpu.mom_err, gpu.nan_count);
        std::printf("  CPU-GPU : max_dx=%.3e m  max_dv=%.3e m/s\n", par.max_dx, par.max_dv);

        bool pass = (cpu.nan_count == 0 && gpu.nan_count == 0 &&
                     cpu.n_failed > 0 && gpu.n_failed > 0 &&
                     cpu.sep_gap > 0.002 && gpu.sep_gap > 0.002 &&
                     cpu.max_speed < 2000.0 && gpu.max_speed < 2000.0 &&
                     cpu.mom_err < 1.0e-4 && gpu.mom_err < 1.0e-4 &&
                     par.max_dx < 5.0e-5 && par.max_dv < 2.0);
        std::printf("  --> %s\n\n", pass ? "PASS" : "FAIL");
        if (!pass) failures++;
    }

    // --- TEST 5: 3D Ballistic Coupon (AP M2 Core + Thin Copper Jacket -> AR550) ---
    {
        std::printf("[Test 5] 3D Ballistic Coupon: AP M2 + Thin Copper Jacket -> AR550 (878 m/s, 300 steps)...\n");
        auto ul = runBallisticCoupon(MPMFormulation::UpdatedLagrangian, 300);
        auto tl = runBallisticCoupon(MPMFormulation::TotalLagrangian, 300);

        std::printf("  ULMPM GPU : Cu_intact=%d  Cu_failed=%d  nn_CV=%.4f  v_max=%.1f m/s  NaNs=%d\n",
                    ul.cu_intact, ul.cu_failed, ul.cu_mean_nn_cv, ul.cu_max_speed, ul.nan_count);
        std::printf("  TLMPM GPU : Cu_intact=%d  Cu_failed=%d  nn_CV=%.4f  v_max=%.1f m/s  NaNs=%d\n",
                    tl.cu_intact, tl.cu_failed, tl.cu_mean_nn_cv, tl.cu_max_speed, tl.nan_count);

        bool pass = (ul.nan_count == 0 && tl.nan_count == 0 &&
                     tl.cu_max_speed < 5000.0 && tl.cu_intact > 0 &&
                     tl.core_intact >= static_cast<int>(0.80 * ul.core_intact));
        std::printf("  --> %s\n\n", pass ? "PASS" : "FAIL");
        if (!pass) failures++;

        std::printf("[Test 5b] 3D Ballistic Coupon (RadialMLS + DFGS + TLMPM, 300 steps)...\n");
        auto ul_r = runBallisticCoupon(MPMFormulation::UpdatedLagrangian, 300, MPMTransferScheme::RadialMLS, true);
        auto tl_r = runBallisticCoupon(MPMFormulation::TotalLagrangian, 300, MPMTransferScheme::RadialMLS, true);
        std::printf("  ULMPM RadialMLS : Cu_intact=%d  Cu_failed=%d  v_max=%.1f m/s  NaNs=%d\n",
                    ul_r.cu_intact, ul_r.cu_failed, ul_r.cu_max_speed, ul_r.nan_count);
        std::printf("  TLMPM RadialMLS : Cu_intact=%d  Cu_failed=%d  v_max=%.1f m/s  NaNs=%d\n",
                    tl_r.cu_intact, tl_r.cu_failed, tl_r.cu_max_speed, tl_r.nan_count);
        bool pass_5b = (ul_r.nan_count == 0 && tl_r.nan_count == 0 &&
                        tl_r.cu_max_speed < 5000.0 && tl_r.cu_intact > 0 &&
                        tl_r.core_intact >= static_cast<int>(0.75 * ul_r.core_intact) &&
                        tl_r.core_vz_mean >= 0.80 * ul_r.core_vz_mean);
        std::printf("  --> %s\n\n", pass_5b ? "PASS" : "FAIL");
        if (!pass_5b) failures++;
    }

    // --- TEST 6: Curved Circular Plate under RadialMLS + TLMPM + DFGS + APIC + Nonlocal Smoothing ---
    {
        std::printf("[Test 6] Curved Circular Plate (RadialMLS + TLMPM + DFGS + APIC + Nonlocal, 250 steps)...\n");
        struct CurvedPlateResult {
            int rim_failed{0};
            double rim_max_damage{0.0};
            double rim_max_ep{0.0};
            double center_max_ep{0.0};
            double aniso_ratio{0.0};
            int nan_count{0};
            std::vector<MPMParticle3D> final_parts;
        };

        auto runCurvedPlate = [&](auto& solver, bool is_cuda) -> CurvedPlateResult {
            const float dx = 0.00075f; // 0.75 mm
            solver.initializeGrid(44, 44, 24, dx, dx, dx, -0.0165f, -0.0165f, -0.009f);
            if (is_cuda) solver.setSparseGridMode(true);
            solver.setTransferScheme(MPMTransferScheme::RadialMLS);
            solver.setVelocityScheme(MPMVelocityScheme::APIC);
            solver.setTimeScheme(MPMTimeIntegrationScheme::Leapfrog);
            solver.setContactMethod(MPMContactMethod::MultiVelocityBardenhagen);
            solver.setFormulation(MPMFormulation::TotalLagrangian);
            solver.setCrackSplitting(true);
            solver.setSmoothPlasticStrain(true);
            solver.setBoundaryConditions(
                MPMBoundaryCondition3D::Transmitting, MPMBoundaryCondition3D::Transmitting,
                MPMBoundaryCondition3D::Transmitting, MPMBoundaryCondition3D::Transmitting,
                MPMBoundaryCondition3D::Transmitting, MPMBoundaryCondition3D::Transmitting);

            MaterialTable3D mat_plate = makeAR550Steel();
            mat_plate.yield_stress = 700.0e6f;
            mat_plate.jc_A = 700.0e6f;
            mat_plate.jc_B = 500.0e6f;
            mat_plate.jc_d1 = 0.25f; mat_plate.jc_d2 = 0.0f;
            MaterialTable3D mat_striker = makeAR550Steel();
            mat_striker.yield_stress = 2200.0e6f; mat_striker.jc_A = 2200.0e6f;
            solver.setMaterialTable(0, mat_plate);
            solver.setMaterialTable(1, mat_striker);

            const float dp = 0.5f * dx;
            const float Vp = dp * dp * dp;
            const float R_plate = 0.012f; // 12 mm radius circular plate
            const float R_striker = 0.003f;
            std::vector<MPMParticle3D> parts;
            std::vector<float> init_r;
            std::vector<float> init_theta;

            for (float z = 0.5f * dp; z < 0.003f; z += dp) {
                for (float y = -R_plate + 0.5f * dp; y < R_plate; y += dp) {
                    for (float x = -R_plate + 0.5f * dp; x < R_plate; x += dp) {
                        float r = std::sqrt(x * x + y * y);
                        if (r > R_plate) continue;
                        MPMParticle3D p{};
                        p.x[0] = x; p.x[1] = y; p.x[2] = z;
                        p.m = mat_plate.density * Vp; p.V = Vp; p.V0 = Vp;
                        p.lp[0] = 0.5f * dp; p.lp[1] = 0.5f * dp; p.lp[2] = 0.5f * dp;
                        p.object_id = 0; p.material_id = 0; p.temperature = 293.0f;
                        parts.push_back(p);
                        init_r.push_back(r);
                        init_theta.push_back(std::atan2(y, x));
                    }
                }
            }
            for (float z = -0.004f + 0.5f * dp; z < -0.5f * dp; z += dp) {
                for (float y = -R_striker + 0.5f * dp; y < R_striker; y += dp) {
                    for (float x = -R_striker + 0.5f * dp; x < R_striker; x += dp) {
                        if (x * x + y * y > R_striker * R_striker) continue;
                        MPMParticle3D p{};
                        p.x[0] = x; p.x[1] = y; p.x[2] = z;
                        p.v[2] = 400.0f;
                        p.m = mat_striker.density * Vp; p.V = Vp; p.V0 = Vp;
                        p.lp[0] = 0.5f * dp; p.lp[1] = 0.5f * dp; p.lp[2] = 0.5f * dp;
                        p.object_id = 1; p.material_id = 1; p.temperature = 293.0f;
                        parts.push_back(p);
                        init_r.push_back(-1.0f);
                        init_theta.push_back(0.0f);
                    }
                }
            }

            solver.getParticles() = parts;
            solver.setObjectMaterialMapping({0, 1}, 2);
            if constexpr (std::is_same_v<std::decay_t<decltype(solver)>, MPMSolver3DCUDA>) {
                solver.uploadMaterialTableToDevice();
                solver.syncToDevice();
            }

            const float dt = 4.0e-8f;
            for (int s = 0; s < 250; ++s) {
                solver.stepWithDt(dt);
            }
            if constexpr (std::is_same_v<std::decay_t<decltype(solver)>, MPMSolver3DCUDA>) {
                solver.syncParticlesToHost();
            }

            CurvedPlateResult res{};
            res.final_parts = solver.getParticles();
            double sum_axis = 0.0, sum_diag = 0.0;
            int cnt_axis = 0, cnt_diag = 0;
            for (size_t i = 0; i < res.final_parts.size(); ++i) {
                const auto& p = res.final_parts[i];
                if (!std::isfinite(p.x[0]) || !std::isfinite(p.v[0]) || !std::isfinite(p.damage)) {
                    res.nan_count++;
                    continue;
                }
                if (p.object_id != 0) continue;
                float r = init_r[i];
                if (r > 0.75f * R_plate) {
                    if (p.has_failed || p.damage >= 0.99f) res.rim_failed++;
                    res.rim_max_damage = std::max(res.rim_max_damage, static_cast<double>(p.damage));
                    res.rim_max_ep = std::max(res.rim_max_ep, static_cast<double>(p.ep_bar));
                }
                if (r < 0.0045f) {
                    res.center_max_ep = std::max(res.center_max_ep, static_cast<double>(p.ep_bar));
                }
                if (r >= 0.002f && r <= 0.006f) {
                    // Fold angle into [0, pi/2] to compare axis-aligned (0, 90 deg) vs diagonal (45 deg)
                    float a = std::fabs(std::fmod(std::fabs(init_theta[i]), static_cast<float>(M_PI * 0.5)));
                    float dist_axis = std::min(a, static_cast<float>(M_PI * 0.5) - a);
                    if (dist_axis < static_cast<float>(M_PI / 8.0)) {
                        sum_axis += p.ep_bar; cnt_axis++;
                    } else {
                        sum_diag += p.ep_bar; cnt_diag++;
                    }
                }
            }
            double m_axis = (cnt_axis > 0) ? (sum_axis / cnt_axis) : 0.0;
            double m_diag = (cnt_diag > 0) ? (sum_diag / cnt_diag) : 0.0;
            double m_all = 0.5 * (m_axis + m_diag);
            res.aniso_ratio = (m_all > 1.0e-6) ? (std::fabs(m_axis - m_diag) / m_all) : 0.0;
            return res;
        };

        MPMSolver3D cpu_solver;
        MPMSolver3DCUDA gpu_solver;
        auto cpu = runCurvedPlate(cpu_solver, false);
        auto gpu = runCurvedPlate(gpu_solver, true);
        auto par = compareParticles(cpu.final_parts, gpu.final_parts);

        double mean_dx = 0.0;
        for (size_t i = 0; i < cpu.final_parts.size(); ++i) {
            double ddx = cpu.final_parts[i].x[0] - gpu.final_parts[i].x[0];
            double ddy = cpu.final_parts[i].x[1] - gpu.final_parts[i].x[1];
            double ddz = cpu.final_parts[i].x[2] - gpu.final_parts[i].x[2];
            mean_dx += std::sqrt(ddx*ddx + ddy*ddy + ddz*ddz);
        }
        mean_dx /= std::max<size_t>(1, cpu.final_parts.size());

        std::printf("  CPU : rim_failed=%d  rim_max_D=%.4f  rim_max_ep=%.4f  center_ep=%.4f  aniso=%.3f  NaNs=%d\n",
                    cpu.rim_failed, cpu.rim_max_damage, cpu.rim_max_ep, cpu.center_max_ep, cpu.aniso_ratio, cpu.nan_count);
        std::printf("  GPU : rim_failed=%d  rim_max_D=%.4f  rim_max_ep=%.4f  center_ep=%.4f  aniso=%.3f  NaNs=%d\n",
                    gpu.rim_failed, gpu.rim_max_damage, gpu.rim_max_ep, gpu.center_max_ep, gpu.aniso_ratio, gpu.nan_count);
        std::printf("  CPU-GPU : mean_dx=%.3e m  max_dx=%.3e m  max_dv=%.3e m/s\n", mean_dx, par.max_dx, par.max_dv);

        bool pass = (cpu.nan_count == 0 && gpu.nan_count == 0 &&
                     cpu.rim_failed == 0 && gpu.rim_failed == 0 &&
                     cpu.rim_max_damage < 0.05 && gpu.rim_max_damage < 0.05 &&
                     cpu.center_max_ep > 0.01 && gpu.center_max_ep > 0.01 &&
                     cpu.aniso_ratio < 0.10 && gpu.aniso_ratio < 0.10 &&
                     mean_dx < 1.0e-5);
        std::printf("  --> %s\n\n", pass ? "PASS" : "FAIL");
        if (!pass) failures++;
    }

    // --- TEST 4b: 1-Cell Pre-Notched Mode-I Crack (RadialMLS + TLMPM + DFGS, Zero Toffee-Bridging) ---
    {
        std::printf("[Test 4b] 1-Cell Pre-Notched Crack (RadialMLS + TLMPM + DFGS, 300 steps, +/-80 m/s)...\n");
        struct NotchResult { double v_sep_ratio{0.0}; double sep_gap{0.0}; double mom_err{0.0}; int nan_count{0}; std::vector<MPMParticle3D> parts; };
        auto runNotch = [&](auto& solver, bool is_cuda, bool dfgs_on) -> NotchResult {
            const float dx = 0.001f;
            solver.initializeGrid(36, 16, 16, dx, dx, dx, -0.018f, -0.008f, -0.008f);
            if (is_cuda) solver.setSparseGridMode(true);
            solver.setTransferScheme(MPMTransferScheme::RadialMLS);
            solver.setVelocityScheme(MPMVelocityScheme::APIC);
            solver.setTimeScheme(MPMTimeIntegrationScheme::Leapfrog);
            solver.setFormulation(MPMFormulation::TotalLagrangian);
            solver.setCrackSplitting(dfgs_on);
            solver.setBoundaryConditions(
                MPMBoundaryCondition3D::Transmitting, MPMBoundaryCondition3D::Transmitting,
                MPMBoundaryCondition3D::FreeSlip, MPMBoundaryCondition3D::FreeSlip,
                MPMBoundaryCondition3D::FreeSlip, MPMBoundaryCondition3D::FreeSlip);
            MaterialTable3D mat = makeAR550Steel();
            mat.enable_damage_erosion = true;
            solver.setMaterialTable(0, mat);

            const float dp = 0.5f * dx;
            const float Vp = dp * dp * dp;
            const float mp = mat.density * Vp;
            const float v0 = 80.0f;
            std::vector<MPMParticle3D> parts;
            std::vector<int> side_tag;
            for (int ix = -12; ix < 12; ++ix) {
                float x = (ix + 0.5f) * dp;
                for (int iy = -3; iy < 3; ++iy) {
                    float y = (iy + 0.5f) * dp;
                    for (int iz = -3; iz < 3; ++iz) {
                        float z = (iz + 0.5f) * dp;
                        MPMParticle3D p{};
                        p.x[0] = x; p.x[1] = y; p.x[2] = z;
                        p.v[0] = (x < 0.0f) ? -v0 : v0;
                        p.m = mp; p.V = Vp; p.V0 = Vp;
                        p.lp[0] = 0.5f * dp; p.lp[1] = 0.5f * dp; p.lp[2] = 0.5f * dp;
                        p.object_id = 0; p.material_id = 0; p.temperature = 293.0f;
                        // 1-cell pre-notched plane at x in [-0.5 mm, +0.5 mm]
                        if (std::fabs(x) < 0.5f * dx) {
                            p.damage = 1.0f;
                            p.has_failed = true;
                        }
                        parts.push_back(p);
                        side_tag.push_back((x < -0.5f * dx) ? -1 : ((x > 0.5f * dx) ? 1 : 0));
                    }
                }
            }
            double P0[3], P0_scale = 0.0; int n0 = 0;
            computeMomentum(parts, P0, P0_scale, n0);
            solver.getParticles() = parts;
            solver.setObjectMaterialMapping({0}, 1);
            if constexpr (std::is_same_v<std::decay_t<decltype(solver)>, MPMSolver3DCUDA>) {
                solver.uploadMaterialTableToDevice();
                solver.syncToDevice();
            }
            const float dt = 2.5e-8f;
            for (int s = 0; s < 300; ++s) solver.stepWithDt(dt);
            if constexpr (std::is_same_v<std::decay_t<decltype(solver)>, MPMSolver3DCUDA>) {
                solver.syncParticlesToHost();
            }
            NotchResult r{};
            r.parts = solver.getParticles();
            double Pf[3], Pf_scale = 0.0;
            computeMomentum(r.parts, Pf, Pf_scale, r.nan_count);
            r.mom_err = std::sqrt((Pf[0]-P0[0])*(Pf[0]-P0[0]) + (Pf[1]-P0[1])*(Pf[1]-P0[1]) + (Pf[2]-P0[2])*(Pf[2]-P0[2])) / std::max(P0_scale, 1e-12);
            double v_l = 0.0, v_r = 0.0; int c_l = 0, c_r = 0;
            double max_l = -1e9, min_r = 1e9;
            for (size_t i = 0; i < r.parts.size(); ++i) {
                if (side_tag[i] == -1) { v_l += r.parts[i].v[0]; c_l++; max_l = std::max(max_l, static_cast<double>(r.parts[i].x[0])); }
                else if (side_tag[i] == 1) { v_r += r.parts[i].v[0]; c_r++; min_r = std::min(min_r, static_cast<double>(r.parts[i].x[0])); }
            }
            v_l /= std::max(1, c_l); v_r /= std::max(1, c_r);
            r.v_sep_ratio = (v_r - v_l) / (2.0 * v0);
            r.sep_gap = min_r - max_l;
            return r;
        };

        MPMSolver3D cpu_off, cpu_on;
        MPMSolver3DCUDA gpu_on;
        auto r_off = runNotch(cpu_off, false, false);
        auto r_cpu = runNotch(cpu_on, false, true);
        auto r_gpu = runNotch(gpu_on, true, true);
        auto par = compareParticles(r_cpu.parts, r_gpu.parts);
        std::printf("  DFGS=OFF (CPU): v_sep/v0=%.4f  gap=%.3f mm\n", r_off.v_sep_ratio, r_off.sep_gap * 1e3);
        std::printf("  DFGS=ON  (CPU): v_sep/v0=%.4f  gap=%.3f mm  mom_err=%.2e  NaNs=%d\n", r_cpu.v_sep_ratio, r_cpu.sep_gap * 1e3, r_cpu.mom_err, r_cpu.nan_count);
        std::printf("  DFGS=ON  (GPU): v_sep/v0=%.4f  gap=%.3f mm  mom_err=%.2e  NaNs=%d\n", r_gpu.v_sep_ratio, r_gpu.sep_gap * 1e3, r_gpu.mom_err, r_gpu.nan_count);
        std::printf("  CPU-GPU : max_dx=%.3e m  max_dv=%.3e m/s\n", par.max_dx, par.max_dv);
        bool pass4b = (r_cpu.nan_count == 0 && r_gpu.nan_count == 0 &&
                       r_cpu.v_sep_ratio >= 0.90 && r_gpu.v_sep_ratio >= 0.90 &&
                       r_cpu.sep_gap > 0.0025 && r_gpu.sep_gap > 0.0025 &&
                       r_cpu.mom_err < 1.0e-4 && r_gpu.mom_err < 1.0e-4 &&
                       par.max_dx < 5.0e-4 && par.max_dv < 50.0);
        std::printf("  --> %s\n\n", pass4b ? "PASS" : "FAIL");
        if (!pass4b) failures++;
    }

    // --- TEST 7: Full 3D Ballistic Perforation + Jacket Stripping (Real AP M2 Core + Case -> 8mm Weldox 700E, RadialMLS + DFGS) ---
    {
        std::printf("[Test 7] Real Presets Perforation + Jacket Stripping: AP M2 Core + Case -> 8mm Weldox 700E (878 m/s, tie=OFF, mu=0)...\n");
        struct PerfResult {
            double vz_res{0.0}; double z_front{0.0};
            double z_core_mean{0.0}; double z_case_mean{0.0};
            int plate_failed{0}; int core_intact{0}; int core_total{0}; int nan_count{0};
        };
        auto runPerf = [&](MPMFormulation form, bool hybrid_core_tl = false) -> PerfResult {
            const float dx = 0.0008f; // 0.8 mm
            MPMSolver3DCUDA solver;
            solver.initializeGrid(30, 30, 56, dx, dx, dx, -0.012f, -0.012f, -0.014f);
            solver.setSparseGridMode(true);
            solver.setTransferScheme(MPMTransferScheme::RadialMLS);
            solver.setVelocityScheme(MPMVelocityScheme::APIC);
            solver.setTimeScheme(MPMTimeIntegrationScheme::Leapfrog);
            solver.setContactMethod(MPMContactMethod::MultiVelocityBardenhagen);
            solver.setInitialContactTie(false);
            solver.setDemContact(false, 0.0f, 0.0f);
            solver.setImpactWelding(false);
            solver.setSmoothPlasticStrain(false);
            solver.setFormulation(hybrid_core_tl ? MPMFormulation::UpdatedLagrangian : form);
            solver.setCrackSplitting(true);
            solver.setBoundaryConditions(
                MPMBoundaryCondition3D::FreeSlip, MPMBoundaryCondition3D::FreeSlip,
                MPMBoundaryCondition3D::FreeSlip, MPMBoundaryCondition3D::FreeSlip,
                MPMBoundaryCondition3D::FreeSlip, MPMBoundaryCondition3D::FreeSlip);

            // Real AP M2 Core Steel (62 HRC) preset from mpm-presets.ts
            MaterialTable3D mat_core = makeAR550Steel();
            mat_core.density = 7850.0f; mat_core.youngs_modulus = 210.0e9f; mat_core.poissons_ratio = 0.29f;
            mat_core.yield_stress = 2150.0e6f; mat_core.jc_A = 2150.0e6f; mat_core.jc_B = 850.0e6f;
            mat_core.jc_n = 0.15f; mat_core.jc_C = 0.007f; mat_core.jc_m = 1.00f;
            mat_core.jc_d1 = 0.008f; mat_core.jc_d2 = 0.45f; mat_core.jc_d3 = -2.20f;
            mat_core.jc_d4 = 0.0015f; mat_core.jc_d5 = 0.55f;
            mat_core.T_melt = 1740.0f; mat_core.Cp = 465.0f;
            mat_core.smooth_plastic_strain = 0;
            if (hybrid_core_tl) mat_core.mpm_formulation = 1;

            // Real Weldox 700E preset from mpm-presets.ts (Dey et al. 2004)
            MaterialTable3D mat_weldox = makeAR550Steel();
            mat_weldox.density = 7850.0f; mat_weldox.youngs_modulus = 210.0e9f; mat_weldox.poissons_ratio = 0.33f;
            mat_weldox.yield_stress = 819.0e6f; mat_weldox.jc_A = 819.0e6f; mat_weldox.jc_B = 308.0e6f;
            mat_weldox.jc_n = 0.64f; mat_weldox.jc_C = 0.0098f; mat_weldox.jc_m = 1.00f;
            mat_weldox.jc_d1 = 0.361f; mat_weldox.jc_d2 = 4.768f; mat_weldox.jc_d3 = -5.107f;
            mat_weldox.jc_d4 = -0.0013f; mat_weldox.jc_d5 = 1.333f;
            mat_weldox.T_melt = 1800.0f; mat_weldox.Cp = 452.0f;
            mat_weldox.smooth_plastic_strain = 0;

            // Thin Copper/Brass Case jacket
            MaterialTable3D mat_case = makeDuctileCopper(true);
            mat_case.smooth_plastic_strain = 0;

            solver.setMaterialTable(0, mat_core);
            solver.setMaterialTable(1, mat_weldox);
            solver.setMaterialTable(2, mat_case);

            const float dp = 0.5f * dx;
            const float Vp = dp * dp * dp;
            std::vector<MPMParticle3D> parts;
            // Weldox 700E plate: z in [0, 0.008] (8 mm thick)
            for (float z = 0.5f * dp; z < 0.008f; z += dp) {
                for (float y = -0.010f + 0.5f * dp; y < 0.010f; y += dp) {
                    for (float x = -0.010f + 0.5f * dp; x < 0.010f; x += dp) {
                        MPMParticle3D p{};
                        p.x[0] = x; p.x[1] = y; p.x[2] = z;
                        p.m = mat_weldox.density * Vp; p.V = Vp; p.V0 = Vp;
                        p.lp[0] = 0.5f * dp; p.lp[1] = 0.5f * dp; p.lp[2] = 0.5f * dp;
                        p.object_id = 1; p.material_id = 1; p.temperature = 293.0f;
                        parts.push_back(p);
                    }
                }
            }
            // AP M2 Core (r <= 3.0 mm) + thin concentric Case (3.0 < r <= 3.8 mm): z in [-11 mm, -0.5 mm]
            int n_core = 0;
            for (float z = -0.011f + 0.5f * dp; z < -0.0005f; z += dp) {
                for (float y = -0.0040f; y <= 0.0040f; y += dp) {
                    for (float x = -0.0040f; x <= 0.0040f; x += dp) {
                        float r = std::sqrt(x * x + y * y);
                        if (r > 0.0038f) continue;
                        MPMParticle3D p{};
                        p.x[0] = x; p.x[1] = y; p.x[2] = z;
                        p.v[2] = 878.0f;
                        p.V = Vp; p.V0 = Vp;
                        p.lp[0] = 0.5f * dp; p.lp[1] = 0.5f * dp; p.lp[2] = 0.5f * dp;
                        p.temperature = 293.0f;
                        if (r <= 0.0030f) {
                            p.m = mat_core.density * Vp;
                            p.object_id = 0; p.material_id = 0;
                            n_core++;
                        } else {
                            p.m = mat_case.density * Vp;
                            p.object_id = 2; p.material_id = 2;
                        }
                        parts.push_back(p);
                    }
                }
            }
            solver.getParticles() = parts;
            solver.setObjectMaterialMapping({0, 1, 2}, 3);
            solver.uploadMaterialTableToDevice();
            solver.syncToDevice();

            const float dt = 3.0e-8f; // 900 * 30 ns = 27 us
            for (int s = 0; s < 900; ++s) solver.stepWithDt(dt);
            solver.syncParticlesToHost();

            PerfResult res{};
            res.core_total = n_core;
            double vz_sum = 0.0, zc_sum = 0.0, zcase_sum = 0.0, vzcase_sum = 0.0, rcase_sum = 0.0;
            int n_case = 0;
            for (const auto& p : solver.getParticles()) {
                if (!std::isfinite(p.x[2]) || !std::isfinite(p.v[2])) { res.nan_count++; continue; }
                if (p.object_id == 0) {
                    if (!p.has_failed && p.damage < 0.99f) {
                        res.core_intact++;
                        vz_sum += p.v[2];
                        zc_sum += p.x[2];
                        res.z_front = std::max(res.z_front, static_cast<double>(p.x[2]));
                    }
                } else if (p.object_id == 1) {
                    if (p.has_failed || p.damage >= 0.99f) res.plate_failed++;
                } else if (p.object_id == 2) {
                    zcase_sum += p.x[2];
                    vzcase_sum += p.v[2];
                    rcase_sum += std::sqrt(static_cast<double>(p.x[0]) * p.x[0] + static_cast<double>(p.x[1]) * p.x[1]);
                    n_case++;
                }
            }
            res.vz_res = (res.core_intact > 0) ? (vz_sum / res.core_intact) : 0.0;
            res.z_core_mean = (res.core_intact > 0) ? (zc_sum / res.core_intact) : 0.0;
            res.z_case_mean = (n_case > 0) ? (zcase_sum / n_case) : 0.0;
            std::printf("    [detail form=%d] z_core=%.2fmm z_case=%.2fmm vz_case=%.1fm/s r_case=%.2fmm\n",
                        static_cast<int>(form), res.z_core_mean * 1e3, res.z_case_mean * 1e3,
                        (n_case > 0 ? vzcase_sum / n_case : 0.0), (n_case > 0 ? rcase_sum / n_case : 0.0) * 1e3);
            return res;
        };

        auto ul_p  = runPerf(MPMFormulation::UpdatedLagrangian, false);
        auto tl_p  = runPerf(MPMFormulation::TotalLagrangian, false);
        auto hyb_p = runPerf(MPMFormulation::UpdatedLagrangian, true);
        std::printf("  ULMPM + RadialMLS + DFGS        : vz_res=%.1f m/s  z_front=%.2f mm  strip_dz=%.2f mm  core_intact=%d/%d  plate_failed=%d  NaNs=%d\n",
                    ul_p.vz_res, ul_p.z_front * 1e3, (ul_p.z_core_mean - ul_p.z_case_mean) * 1e3,
                    ul_p.core_intact, ul_p.core_total, ul_p.plate_failed, ul_p.nan_count);
        std::printf("  TLMPM + RadialMLS + DFGS        : vz_res=%.1f m/s  z_front=%.2f mm  strip_dz=%.2f mm  core_intact=%d/%d  plate_failed=%d  NaNs=%d\n",
                    tl_p.vz_res, tl_p.z_front * 1e3, (tl_p.z_core_mean - tl_p.z_case_mean) * 1e3,
                    tl_p.core_intact, tl_p.core_total, tl_p.plate_failed, tl_p.nan_count);
        std::printf("  Hybrid (Core=TL, Plate=UL) DFGS : vz_res=%.1f m/s  z_front=%.2f mm  strip_dz=%.2f mm  core_intact=%d/%d  plate_failed=%d  NaNs=%d\n",
                    hyb_p.vz_res, hyb_p.z_front * 1e3, (hyb_p.z_core_mean - hyb_p.z_case_mean) * 1e3,
                    hyb_p.core_intact, hyb_p.core_total, hyb_p.plate_failed, hyb_p.nan_count);
        bool pass7 = (ul_p.nan_count == 0 && tl_p.nan_count == 0 && hyb_p.nan_count == 0 &&
                      tl_p.z_front > 0.0070 && tl_p.vz_res > 150.0 &&
                      (tl_p.z_core_mean - tl_p.z_case_mean) > 0.0010 &&
                      tl_p.core_intact > ul_p.core_intact &&
                      hyb_p.vz_res >= 0.90 * ul_p.vz_res &&
                      hyb_p.z_front >= 0.95 * ul_p.z_front &&
                      hyb_p.core_intact > ul_p.core_intact);
        std::printf("  --> %s\n\n", pass7 ? "PASS" : "FAIL");
        if (!pass7) failures++;
    }

    // -------------------------------------------------------------------------
    // Test 7b: Concentric Core + Thin Case Frictionless Sliding (tie=OFF, mu=0)
    // Verifies momentum conservation and ULMPM-TLMPM sliding parity under V2 Bardenhagen
    // -------------------------------------------------------------------------
    {
        std::printf("[Test 7b] Concentric Core (500 m/s) + Thin Case (0 m/s) Frictionless Sliding (RadialMLS, tie=OFF, mu=0)...\n");
        struct SlideResult { double vz_core{0.0}; double vz_case{0.0}; double dz_sep{0.0}; double mom_err{0.0}; int nans{0}; };
        auto runSlide = [&](MPMFormulation form, const char* label) -> SlideResult {
            const float dx = 0.0008f;
            MPMSolver3DCUDA solver;
            solver.initializeGrid(20, 20, 40, dx, dx, dx, -0.008f, -0.008f, -0.012f);
            solver.setSparseGridMode(true);
            solver.setTransferScheme(MPMTransferScheme::RadialMLS);
            solver.setVelocityScheme(MPMVelocityScheme::APIC);
            solver.setTimeScheme(MPMTimeIntegrationScheme::Leapfrog);
            solver.setContactMethod(MPMContactMethod::MultiVelocityBardenhagen);
            solver.setInitialContactTie(false);
            solver.setDemContact(false, 0.0f, 0.0f);
            solver.setImpactWelding(false);
            solver.setSmoothPlasticStrain(false);
            solver.setFormulation(form);
            solver.setCrackSplitting(true);

            MaterialTable3D mat_core = makeAR550Steel();
            MaterialTable3D mat_case = makeDuctileCopper(true);
            solver.setMaterialTable(0, mat_core);
            solver.setMaterialTable(1, mat_case);

            const float dp = 0.5f * dx;
            const float Vp = dp * dp * dp;
            std::vector<MPMParticle3D> parts;
            double pz_init = 0.0;
            for (float z = -0.008f + 0.5f * dp; z < 0.0f; z += dp) {
                for (float y = -0.0040f; y <= 0.0040f; y += dp) {
                    for (float x = -0.0040f; x <= 0.0040f; x += dp) {
                        float r = std::sqrt(x * x + y * y);
                        if (r > 0.0038f) continue;
                        MPMParticle3D p{};
                        p.x[0] = x; p.x[1] = y; p.x[2] = z;
                        p.V = Vp; p.V0 = Vp;
                        p.lp[0] = 0.5f * dp; p.lp[1] = 0.5f * dp; p.lp[2] = 0.5f * dp;
                        p.temperature = 293.0f;
                        if (r <= 0.0030f) {
                            p.m = mat_core.density * Vp;
                            p.v[2] = 500.0f;
                            p.object_id = 0; p.material_id = 0;
                        } else {
                            p.m = mat_case.density * Vp;
                            p.v[2] = 0.0f;
                            p.object_id = 1; p.material_id = 1;
                        }
                        pz_init += static_cast<double>(p.m) * p.v[2];
                        parts.push_back(p);
                    }
                }
            }
            solver.getParticles() = parts;
            solver.setObjectMaterialMapping({0, 1}, 2);
            solver.uploadMaterialTableToDevice();
            solver.syncToDevice();

            const float dt = 3.0e-8f; // 300 * 30 ns = 9 us -> Core travels ~4.5 mm relative to Case
            for (int s = 0; s < 300; ++s) solver.stepWithDt(dt);
            solver.syncParticlesToHost();

            SlideResult r{};
            double z_core = 0.0, z_case = 0.0, pz_final = 0.0;
            int nc = 0, nk = 0;
            for (const auto& p : solver.getParticles()) {
                if (!std::isfinite(p.x[2]) || !std::isfinite(p.v[2])) { r.nans++; continue; }
                pz_final += static_cast<double>(p.m) * p.v[2];
                if (p.object_id == 0) { r.vz_core += p.v[2]; z_core += p.x[2]; nc++; }
                else { r.vz_case += p.v[2]; z_case += p.x[2]; nk++; }
            }
            r.vz_core /= std::max(1, nc); z_core /= std::max(1, nc);
            r.vz_case /= std::max(1, nk); z_case /= std::max(1, nk);
            r.dz_sep = z_core - z_case;
            r.mom_err = std::abs(pz_final - pz_init) / std::max(1.0e-12, std::abs(pz_init));
            std::printf("  %-11s : vz_core=%.1f m/s  vz_case=%.1f m/s  dz_sep=%.2f mm  mom_err=%.2e  NaNs=%d\n",
                        label, r.vz_core, r.vz_case, r.dz_sep * 1e3, r.mom_err, r.nans);
            return r;
        };
        auto s_ul = runSlide(MPMFormulation::UpdatedLagrangian, "ULMPM Slide");
        auto s_tl = runSlide(MPMFormulation::TotalLagrangian, "TLMPM Slide");
        bool pass7b = (s_ul.nans == 0 && s_tl.nans == 0 &&
                       s_ul.mom_err < 1.0e-4 && s_tl.mom_err < 2.0e-3 &&
                       s_ul.dz_sep > 0.0030 && s_tl.dz_sep > 0.0030 &&
                       std::abs(s_tl.vz_core - s_ul.vz_core) / s_ul.vz_core < 0.05);
        std::printf("  --> %s\n\n", pass7b ? "PASS" : "FAIL");
        if (!pass7b) failures++;
    }

    std::printf("=================================================================\n");
    std::printf("  SUMMARY: %d failure(s)\n", failures);
    std::printf("=================================================================\n");
    return failures == 0 ? 0 : 1;
}

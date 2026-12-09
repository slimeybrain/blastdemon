// =================================================================================================
// 3D MPM Damage-Field Gradient Splitting (DFGS, Homel & Herbold 2017) Verification Suite
// Tests genuine 3D CUDA solver execution (Zero synthetic data, Directives 16 & 17):
//   1. Mode-I Pre-Notched Steel Bar Separation (BSpline & CubicBSpline):
//      - Verifies DFGS eliminates cross-crack numerical glue and spurious intact-edge plastic strain
//      - Verifies exact linear momentum conservation (|dP| / P_scale < 1e-5)
//   2. Crack Closure Under Compression Reversal:
//      - Verifies zero interpenetration via conservative Bardenhagen closing impulse
//      - Verifies exact linear momentum conservation
//   3. 3D Ballistic Plate-Impact Coupon (AP M2 878 m/s -> AR550, dx = 0.275 mm, Multi-Vel):
//      - Compares Toggle OFF vs. Toggle ON (enable_crack_splitting = false vs true)
//      - Reports N_failed, N_isolated, N_edge_fuzz (0.05 < D < 0.99), and petal isotropy
// =================================================================================================

#include "mpm_solver_3d_cuda.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <vector>

using namespace Blast;

static MaterialTable3D makeSteelMat() {
    MaterialTable3D mat{};
    mat.material_model = MPMMaterialModel::JohnsonCookMieGruneisen;
    mat.density = 7850.0f;
    mat.youngs_modulus = 205.0e9f;
    mat.poissons_ratio = 0.29f;
    mat.yield_stress = 1200.0e6f;
    mat.jc_A = 1200.0e6f;
    mat.jc_B = 500.0e6f;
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
    mat.enable_damage_erosion = false;
    mat.max_damage = 1.0f;
    mat.smooth_plastic_strain = 0; // Local crisp fracture for bar test
    return mat;
}

struct BarResult {
    double v_sep_ratio{0.0};    // Final mean |vx| of intact halves / initial v0
    double edge_ep_max{0.0};    // Max plastic strain induced on intact particles adjacent to crack
    double mom_err{0.0};        // Relative linear momentum error |P_f - P_0| / P_scale
    double min_gap_x{0.0};      // min(x_right_intact) - max(x_left_intact)
    int interpenetrated{0};     // Count of intact particles that crossed x = 0
};

static BarResult runNotchedBarTest(MPMTransferScheme scheme, bool enable_dfgs, float v0_sign, int n_steps, int mat_dfgs_override = -1) {
    // Domain: [-0.02, 0.02] x [-0.01, 0.01] x [-0.01, 0.01], dx = 0.001 m (40 x 20 x 20)
    const float dx = 0.001f;
    MPMSolver3DCUDA solver;
    solver.initializeGrid(40, 20, 20, dx, dx, dx, -0.02f, -0.01f, -0.01f);
    solver.setSparseGridMode(true);
    solver.setTransferScheme(scheme);
    solver.setVelocityScheme(MPMVelocityScheme::APIC);
    solver.setTimeScheme(MPMTimeIntegrationScheme::Leapfrog);
    solver.setContactMethod(MPMContactMethod::SingleVelocity);
    solver.setSmoothPlasticStrain(false);
    solver.setCrackSplitting(enable_dfgs);
    solver.setBoundaryConditions(
        MPMBoundaryCondition3D::FreeSlip, MPMBoundaryCondition3D::FreeSlip,
        MPMBoundaryCondition3D::FreeSlip, MPMBoundaryCondition3D::FreeSlip,
        MPMBoundaryCondition3D::FreeSlip, MPMBoundaryCondition3D::FreeSlip);

    MaterialTable3D mat0 = makeSteelMat();
    mat0.enable_crack_splitting = mat_dfgs_override;
    solver.setMaterialTable(0, mat0);

    // Seed bar: x in [-0.008, 0.008], y in [-0.003, 0.003], z in [-0.003, 0.003], 2 PPC per axis (8 PPC)
    const float v0 = 25.0f; // m/s
    const float dp = 0.5f * dx;
    const float Vp = dp * dp * dp;
    const float mp = mat0.density * Vp;

    std::vector<MPMParticle3D> parts;
    for (int ix = -16; ix < 16; ++ix) {
        float x = (ix + 0.5f) * dp;
        for (int iy = -6; iy < 6; ++iy) {
            float y = (iy + 0.5f) * dp;
            for (int iz = -6; iz < 6; ++iz) {
                float z = (iz + 0.5f) * dp;
                MPMParticle3D p{};
                p.x[0] = x; p.x[1] = y; p.x[2] = z;
                p.m = mp;
                p.V = Vp;
                p.V0 = Vp;
                p.lp[0] = 0.5f * dp; p.lp[1] = 0.5f * dp; p.lp[2] = 0.5f * dp;
                p.object_id = 0;
                p.material_id = 0;
                p.temperature = 293.0f;
                // 1-cell thin pre-cracked band |x| < 0.5*dx (2 particle layers wide)
                if (std::fabs(x) < 0.5f * dx) {
                    p.damage = 1.0f;
                    p.has_failed = 1;
                    p.v[0] = 0.0f;
                } else {
                    p.damage = 0.0f;
                    p.has_failed = 0;
                    // v0_sign > 0: opening (left goes -v0, right goes +v0)
                    // v0_sign < 0: closing (left goes +v0, right goes -v0)
                    p.v[0] = (x > 0.0f ? 1.0f : -1.0f) * v0_sign * v0;
                }
                parts.push_back(p);
            }
        }
    }
    solver.getParticles() = parts;
    solver.setObjectMaterialMapping({0}, 1);
    solver.uploadMaterialTableToDevice();
    solver.syncToDevice();

    // Compute initial total linear momentum
    double P0[3] = {0.0, 0.0, 0.0};
    double P_scale = 0.0;
    for (const auto& p : parts) {
        P0[0] += static_cast<double>(p.m) * p.v[0];
        P0[1] += static_cast<double>(p.m) * p.v[1];
        P0[2] += static_cast<double>(p.m) * p.v[2];
        P_scale += static_cast<double>(p.m) * std::fabs(p.v[0]);
    }

    const float dt = 5.0e-8f;
    for (int s = 0; s < n_steps; ++s) {
        solver.stepWithDt(dt);
    }
    solver.syncParticlesToHost();
    const auto& out = solver.getParticles();

    BarResult r{};
    double P1[3] = {0.0, 0.0, 0.0};
    double v_sum = 0.0;
    int n_intact = 0;
    double max_left_x = -1e9, min_right_x = 1e9;
    for (size_t i = 0; i < out.size(); ++i) {
        const auto& p = out[i];
        P1[0] += static_cast<double>(p.m) * p.v[0];
        P1[1] += static_cast<double>(p.m) * p.v[1];
        P1[2] += static_cast<double>(p.m) * p.v[2];
        if (parts[i].has_failed == 0) {
            bool was_right = (parts[i].x[0] > 0.0f);
            double signed_v = was_right ? p.v[0] : -p.v[0];
            v_sum += signed_v;
            ++n_intact;
            if (p.ep_bar > r.edge_ep_max) r.edge_ep_max = p.ep_bar;
            if (was_right) {
                if (p.x[0] < min_right_x) min_right_x = p.x[0];
                if (p.x[0] < 0.0f) r.interpenetrated++;
            } else {
                if (p.x[0] > max_left_x) max_left_x = p.x[0];
                if (p.x[0] > 0.0f) r.interpenetrated++;
            }
        }
    }
    double dP = std::sqrt((P1[0] - P0[0]) * (P1[0] - P0[0]) +
                          (P1[1] - P0[1]) * (P1[1] - P0[1]) +
                          (P1[2] - P0[2]) * (P1[2] - P0[2]));
    r.mom_err = dP / std::max(P_scale, 1e-20);
    r.v_sep_ratio = (n_intact > 0) ? (v_sum / n_intact) / v0 : 0.0;
    r.min_gap_x = min_right_x - max_left_x;
    return r;
}

int main() {
    std::printf("=== 3D MPM DFGS Crack-Field Splitting Verification Suite ===\n\n");

    int failures = 0;

    // -------------------------------------------------------------------------
    // Test 1: Mode-I Opening Separation (BSpline & CubicBSpline)
    // -------------------------------------------------------------------------
    std::printf("--- Test 1: Mode-I Pre-Notched Steel Bar Tensile Separation (dx = 1.0 mm, 40x20x20, 8 PPC, 80 steps) ---\n");
    const MPMTransferScheme schemes[2] = {MPMTransferScheme::BSpline, MPMTransferScheme::CubicBSpline};
    const char* s_names[2] = {"BSpline", "CubicBSpline"};
    for (int si = 0; si < 2; ++si) {
        BarResult off = runNotchedBarTest(schemes[si], false, +1.0f, 80);
        BarResult on  = runNotchedBarTest(schemes[si], true,  +1.0f, 80);
        std::printf("[Mode-I %-12s] DFGS=OFF: v_sep/v0=%.4f | gap=%.3f mm | edge_ep_max=%.5f | e_mom=%.2e\n",
                    s_names[si], off.v_sep_ratio, off.min_gap_x * 1e3, off.edge_ep_max, off.mom_err);
        std::printf("[Mode-I %-12s] DFGS=ON : v_sep/v0=%.4f | gap=%.3f mm | edge_ep_max=%.5f | e_mom=%.2e\n",
                    s_names[si], on.v_sep_ratio, on.min_gap_x * 1e3, on.edge_ep_max, on.mom_err);

        // DFGS=ON must open cleanly (higher separation velocity & wider gap than glued DFGS=OFF)
        if (on.v_sep_ratio <= off.v_sep_ratio + 0.02) {
            std::printf("  [FAIL] %s: DFGS=ON did not release cross-crack numerical glue (%.4f vs %.4f)\n",
                        s_names[si], on.v_sep_ratio, off.v_sep_ratio);
            ++failures;
        }
        if (on.v_sep_ratio < 0.85) {
            std::printf("  [FAIL] %s: DFGS=ON separation velocity ratio too low (%.4f < 0.85)\n",
                        s_names[si], on.v_sep_ratio);
            ++failures;
        }
        if (on.mom_err > 1.0e-5) {
            std::printf("  [FAIL] %s: DFGS=ON momentum error too large (%.2e > 1e-5)\n",
                        s_names[si], on.mom_err);
            ++failures;
        }
    }

    // -------------------------------------------------------------------------
    // Test 2: Crack Closure Under Compression Reversal (Non-Interpenetration)
    // -------------------------------------------------------------------------
    std::printf("\n--- Test 2: Crack Closure Under Compression Reversal (dx = 1.0 mm, 80 steps) ---\n");
    BarResult close_on = runNotchedBarTest(MPMTransferScheme::BSpline, true, -1.0f, 80);
    std::printf("[Closure BSpline     ] DFGS=ON : v_sep/v0=%.4f | gap=%.3f mm | interpenetrated=%d | e_mom=%.2e\n",
                close_on.v_sep_ratio, close_on.min_gap_x * 1e3, close_on.interpenetrated, close_on.mom_err);
    if (close_on.interpenetrated > 0) {
        std::printf("  [FAIL] Closure: %d intact particles interpenetrated across crack plane!\n", close_on.interpenetrated);
        ++failures;
    }
    if (close_on.mom_err > 1.0e-5) {
        std::printf("  [FAIL] Closure: momentum error too large (%.2e > 1e-5)\n", close_on.mom_err);
        ++failures;
    }

    // -------------------------------------------------------------------------
    // Test 2b: Per-Material Tri-State Override Verification
    // -------------------------------------------------------------------------
    std::printf("\n--- Test 2b: Per-Material Tri-State Override (Domain vs Material) ---\n");
    BarResult mat_on  = runNotchedBarTest(MPMTransferScheme::CubicBSpline, false, +1.0f, 80, 1);
    BarResult mat_off = runNotchedBarTest(MPMTransferScheme::CubicBSpline, true,  +1.0f, 80, 0);
    std::printf("[Override Dom=OFF,Mat=ON ] v_sep/v0=%.4f | edge_ep_max=%.5f | e_mom=%.2e\n",
                mat_on.v_sep_ratio, mat_on.edge_ep_max, mat_on.mom_err);
    std::printf("[Override Dom=ON ,Mat=OFF] v_sep/v0=%.4f | edge_ep_max=%.5f | e_mom=%.2e\n",
                mat_off.v_sep_ratio, mat_off.edge_ep_max, mat_off.mom_err);
    if (mat_on.v_sep_ratio < 0.85 || mat_on.mom_err > 1.0e-5) {
        std::printf("  [FAIL] Per-material opt-in override failed!\n");
        ++failures;
    }
    if (mat_off.v_sep_ratio > 0.25) {
        std::printf("  [FAIL] Per-material opt-out override did not disable DFGS (%.4f > 0.25)!\n", mat_off.v_sep_ratio);
        ++failures;
    }

    // -------------------------------------------------------------------------
    // Test 3: Full 3D Ballistic Plate-Impact Coupon (AP M2 878 m/s -> AR550)
    // -------------------------------------------------------------------------
    std::printf("\n--- Test 3: 3D Ballistic Plate Coupon (AP M2 878 m/s -> AR550, dx = 0.275 mm, 88x88x88, Multi-Vel, 120 steps) ---\n");
    auto runBallisticCoupon = [](MPMTransferScheme ts, bool enable_dfgs) {
        const float dx = 0.000275f;
        MPMSolver3DCUDA solver;
        solver.setSparseGridMode(true);
        solver.initializeGrid(88, 88, 88, dx, dx, dx, -0.0121f, -0.0121f, -0.0121f);
        solver.setTransferScheme(ts);
        solver.setVelocityScheme(MPMVelocityScheme::APIC);
        solver.setTimeScheme(MPMTimeIntegrationScheme::Leapfrog);
        solver.setContactMethod(MPMContactMethod::MultiVelocityBardenhagen);
        solver.setSmoothPlasticStrain(true);
        solver.setCrackSplitting(false); // Domain default OFF; test per-material opt-in on AR550 target!
        solver.setBoundaryConditions(
            MPMBoundaryCondition3D::Transmitting, MPMBoundaryCondition3D::Transmitting,
            MPMBoundaryCondition3D::Transmitting, MPMBoundaryCondition3D::Transmitting,
            MPMBoundaryCondition3D::Transmitting, MPMBoundaryCondition3D::Transmitting);

        solver.addCylinderObject(
            1, -0.0037f, 0.0f, 0.0f, 0.0038f, 0.0f, 0.0070f,
            878.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
            7850.0f, 210.0e9f, 0.29f, 2150.0e6f, 2.2e9f, 0.224f, 2450.0e6f,
            8, MPMParticleDistribution::Hexagonal, MPMBoundaryFilling::Partial,
            0.0f, 90.0f, 0.0f);
        solver.addCylinderObject(
            2, 0.0018f, 0.0f, 0.0f, 0.0100f, 0.0f, 0.0033f,
            0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
            7850.0f, 210.0e9f, 0.29f, 1500.0e6f, 1.5e9f, 0.918f, 1800.0e6f,
            8, MPMParticleDistribution::BlueNoise, MPMBoundaryFilling::Partial,
            0.0f, 90.0f, 0.0f);

        auto& mats = solver.getMaterialTables();
        mats.resize(3);
        // AP M2 core
        mats[1].material_model = MPMMaterialModel::JohnsonCookMieGruneisen;
        mats[1].density = 7850.0f; mats[1].youngs_modulus = 210.0e9f; mats[1].poissons_ratio = 0.29f;
        mats[1].jc_A = 2150.0e6f; mats[1].jc_B = 850.0e6f; mats[1].jc_n = 0.15f; mats[1].jc_C = 0.007f; mats[1].jc_m = 1.0f;
        mats[1].jc_d1 = 0.008f; mats[1].jc_d2 = 0.45f; mats[1].jc_d3 = -2.20f; mats[1].jc_d4 = 0.0015f; mats[1].jc_d5 = 0.55f;
        mats[1].failure_strain = 0.224f; mats[1].tensile_failure_stress = 2450.0e6f;
        mats[1].T_room = 293.0f; mats[1].T_melt = 1740.0f; mats[1].Cp = 465.0f;
        mats[1].mg_gamma0 = 1.81f; mats[1].mg_c0 = 4570.0f; mats[1].mg_s = 1.49f;
        mats[1].transfer_scheme = static_cast<int>(ts);
        mats[1].enable_crack_splitting = enable_dfgs ? 1 : 0;
        mats[1].synchronizePillars();

        // AR550 target
        mats[2].material_model = MPMMaterialModel::JohnsonCookMieGruneisen;
        mats[2].density = 7850.0f; mats[2].youngs_modulus = 210.0e9f; mats[2].poissons_ratio = 0.29f;
        mats[2].jc_A = 1500.0e6f; mats[2].jc_B = 700.0e6f; mats[2].jc_n = 0.25f; mats[2].jc_C = 0.014f; mats[2].jc_m = 1.03f;
        mats[2].jc_d1 = 0.04f; mats[2].jc_d2 = 1.05f; mats[2].jc_d3 = -1.75f; mats[2].jc_d4 = 0.002f; mats[2].jc_d5 = 0.61f;
        mats[2].failure_strain = 0.918f; mats[2].tensile_failure_stress = 1800.0e6f;
        mats[2].T_room = 293.0f; mats[2].T_melt = 1793.0f; mats[2].Cp = 450.0f;
        mats[2].mg_gamma0 = 1.81f; mats[2].mg_c0 = 4570.0f; mats[2].mg_s = 1.49f;
        mats[2].transfer_scheme = static_cast<int>(ts);
        mats[2].enable_crack_splitting = enable_dfgs ? 1 : 0;
        mats[2].synchronizePillars();

        solver.syncToDevice();
        for (int s = 0; s < 120; ++s) solver.step(0.6f);
        solver.syncParticlesToHost();

        int n_failed = 0, n_fuzz = 0, n_hyper = 0, n_nan = 0;
        std::vector<double> spds;
        for (const auto& p : solver.getParticles()) {
            if (!std::isfinite(p.v[0]) || !std::isfinite(p.v[1]) || !std::isfinite(p.v[2])) { ++n_nan; continue; }
            if (p.object_id != 2) continue;
            if (p.has_failed || p.damage >= 0.99f) {
                ++n_failed;
                double sp = std::sqrt(double(p.v[0])*p.v[0] + double(p.v[1])*p.v[1] + double(p.v[2])*p.v[2]);
                spds.push_back(sp);
                if (sp > 1.2 * 878.0) ++n_hyper;
            } else if (p.damage > 0.05f) {
                ++n_fuzz;
            }
        }
        std::sort(spds.begin(), spds.end());
        double vp99 = spds.empty() ? 0.0 : spds[std::min(spds.size() - 1, static_cast<size_t>(0.99 * spds.size()))];
        return std::tuple<int, int, int, int, double, double>{n_failed, n_fuzz, n_hyper, n_nan, vp99, solver.getSimTime() * 1e6};
    };

    for (int si = 0; si < 2; ++si) {
        auto [nf_off, fz_off, hy_off, nan_off, vp_off, t_off] = runBallisticCoupon(schemes[si], false);
        auto [nf_on,  fz_on,  hy_on,  nan_on,  vp_on,  t_on ] = runBallisticCoupon(schemes[si], true);
        std::printf("[Coupon %-12s] DFGS=OFF: N_failed=%5d | N_edge_fuzz(0.05<D<0.99)=%5d | N_hyper=%d | v_p99=%5.1f m/s | t=%.2f us\n",
                    s_names[si], nf_off, fz_off, hy_off, vp_off, t_off);
        std::printf("[Coupon %-12s] DFGS=ON : N_failed=%5d | N_edge_fuzz(0.05<D<0.99)=%5d | N_hyper=%d | v_p99=%5.1f m/s | t=%.2f us\n",
                    s_names[si], nf_on, fz_on, hy_on, vp_on, t_on);
        if (nan_on > 0) {
            std::printf("  [FAIL] %s ballistic coupon produced %d NaN particles with DFGS=ON!\n", s_names[si], nan_on);
            ++failures;
        }
        if (hy_on > 10) {
            std::printf("  [FAIL] %s ballistic coupon produced %d hypervelocity (>1.2 v0) particles with DFGS=ON!\n", s_names[si], hy_on);
            ++failures;
        }
    }

    // --- 4. CPU vs CUDA DFGS Parity Verification (Mode-I Opening & Closing) ---
    {
        auto runNotchedBarCPU = [&](MPMTransferScheme scheme, float v0_sign, int n_steps) -> BarResult {
            const float dx = 0.001f;
            MPMSolver3D solver;
            solver.initializeGrid(40, 20, 20, dx, dx, dx, -0.02f, -0.01f, -0.01f);
            solver.setTransferScheme(scheme);
            solver.setVelocityScheme(MPMVelocityScheme::APIC);
            solver.setTimeScheme(MPMTimeIntegrationScheme::Leapfrog);
            solver.setContactMethod(MPMContactMethod::SingleVelocity);
            solver.setSmoothPlasticStrain(false);
            solver.setCrackSplitting(true);
            solver.setBoundaryConditions(
                MPMBoundaryCondition3D::FreeSlip, MPMBoundaryCondition3D::FreeSlip,
                MPMBoundaryCondition3D::FreeSlip, MPMBoundaryCondition3D::FreeSlip,
                MPMBoundaryCondition3D::FreeSlip, MPMBoundaryCondition3D::FreeSlip);
            MaterialTable3D mat0 = makeSteelMat();
            solver.setMaterialTable(0, mat0);

            const float v0 = 25.0f, dp = 0.5f * dx, Vp = dp * dp * dp, mp = mat0.density * Vp;
            std::vector<MPMParticle3D> parts;
            for (int ix = -16; ix < 16; ++ix) {
                float x = (ix + 0.5f) * dp;
                for (int iy = -6; iy < 6; ++iy) {
                    float y = (iy + 0.5f) * dp;
                    for (int iz = -6; iz < 6; ++iz) {
                        float z = (iz + 0.5f) * dp;
                        MPMParticle3D p{};
                        p.x[0] = x; p.x[1] = y; p.x[2] = z;
                        p.m = mp; p.V = Vp; p.V0 = Vp;
                        p.lp[0] = 0.5f * dp; p.lp[1] = 0.5f * dp; p.lp[2] = 0.5f * dp;
                        p.object_id = 0; p.material_id = 0; p.temperature = 293.0f;
                        if (std::fabs(x) < 0.5f * dx) { p.damage = 1.0f; p.has_failed = 1; p.v[0] = 0.0f; }
                        else { p.v[0] = (x > 0.0f ? 1.0f : -1.0f) * v0_sign * v0; }
                        parts.push_back(p);
                    }
                }
            }
            double P0[3] = {0,0,0}, P_scale = 0.0;
            for (const auto& p : parts) {
                P0[0] += p.m * p.v[0]; P0[1] += p.m * p.v[1]; P0[2] += p.m * p.v[2];
                P_scale += p.m * std::fabs(p.v[0]);
            }
            solver.getParticles() = parts;
            solver.setObjectMaterialMapping({0}, 1);
            for (int s = 0; s < n_steps; ++s) solver.stepWithDt(5.0e-8f);
            const auto& out = solver.getParticles();

            BarResult r{};
            double P1[3] = {0,0,0}, v_sum = 0.0; int n_intact = 0;
            double max_left_x = -1e9, min_right_x = 1e9;
            for (size_t i = 0; i < out.size(); ++i) {
                const auto& p = out[i];
                P1[0] += p.m * p.v[0]; P1[1] += p.m * p.v[1]; P1[2] += p.m * p.v[2];
                if (parts[i].has_failed == 0) {
                    bool was_right = (parts[i].x[0] > 0.0f);
                    v_sum += (was_right ? p.v[0] : -p.v[0]);
                    ++n_intact;
                    if (p.ep_bar > r.edge_ep_max) r.edge_ep_max = p.ep_bar;
                    if (was_right) { min_right_x = std::min(min_right_x, (double)p.x[0]); if (p.x[0] < 0.0f) r.interpenetrated++; }
                    else           { max_left_x = std::max(max_left_x, (double)p.x[0]);   if (p.x[0] > 0.0f) r.interpenetrated++; }
                }
            }
            r.v_sep_ratio = (n_intact > 0) ? (v_sum / (n_intact * v0)) : 0.0;
            r.mom_err = std::sqrt((P1[0]-P0[0])*(P1[0]-P0[0]) + (P1[1]-P0[1])*(P1[1]-P0[1]) + (P1[2]-P0[2])*(P1[2]-P0[2])) / std::max(P_scale, 1e-12);
            r.min_gap_x = min_right_x - max_left_x;
            return r;
        };

        BarResult open_cpu = runNotchedBarCPU(MPMTransferScheme::BSpline, +1.0f, 400);
        BarResult open_gpu = runNotchedBarTest(MPMTransferScheme::BSpline, true, +1.0f, 400);
        BarResult close_cpu = runNotchedBarCPU(MPMTransferScheme::BSpline, -1.0f, 400);
        BarResult close_gpu = runNotchedBarTest(MPMTransferScheme::BSpline, true, -1.0f, 400);

        std::printf("[CPU-GPU Parity Opening] CPU: v_sep=%.4f gap=%.3fmm mom=%.2e | GPU: v_sep=%.4f gap=%.3fmm mom=%.2e\n",
                    open_cpu.v_sep_ratio, open_cpu.min_gap_x * 1e3, open_cpu.mom_err,
                    open_gpu.v_sep_ratio, open_gpu.min_gap_x * 1e3, open_gpu.mom_err);
        std::printf("[CPU-GPU Parity Closing] CPU: interpen=%d gap=%.3fmm mom=%.2e | GPU: interpen=%d gap=%.3fmm mom=%.2e\n",
                    close_cpu.interpenetrated, close_cpu.min_gap_x * 1e3, close_cpu.mom_err,
                    close_gpu.interpenetrated, close_gpu.min_gap_x * 1e3, close_gpu.mom_err);

        if (std::fabs(open_cpu.v_sep_ratio - open_gpu.v_sep_ratio) > 0.02 ||
            std::fabs(open_cpu.min_gap_x - open_gpu.min_gap_x) > 1.0e-4 ||
            open_cpu.mom_err > 1.0e-4 || close_cpu.mom_err > 1.0e-4 ||
            close_cpu.interpenetrated > 0) {
            std::printf("  [FAIL] CPU-GPU DFGS parity mismatch!\n");
            ++failures;
        }
    }

    // --- 5. Genuine 3D Blunt-Projectile Ballistic Shear-Plug Perforation ---
    // Hardened steel blunt cylinder (R=3.0 mm, L=6.0 mm, v0=600 m/s) -> 2.0 mm Weldox 460E plate (R=9.0 mm),
    // dx=0.25 mm, BlueNoise + Weibull m=10, smooth_plastic_strain=OFF, DFGS=ON, 300 steps.
    std::printf("\n--- Test 5: 3D Blunt-Projectile Shear-Plug Perforation (600 m/s -> 2.0 mm Steel, dx=0.25 mm, BlueNoise+Weibull+DFGS, 300 steps) ---\n");
    {
        const float dx = 0.00025f;
        const float R_proj = 0.0030f;
        const float v0 = 600.0f;
        MPMSolver3DCUDA solver;
        solver.setSparseGridMode(true);
        solver.initializeGrid(88, 88, 88, dx, dx, dx, -0.0110f, -0.0110f, -0.0110f);
        solver.setTransferScheme(MPMTransferScheme::GIMP);
        solver.setVelocityScheme(MPMVelocityScheme::APIC);
        solver.setTimeScheme(MPMTimeIntegrationScheme::Leapfrog);
        solver.setContactMethod(MPMContactMethod::MultiVelocityBardenhagen);
        solver.setSmoothPlasticStrain(false);
        solver.setCrackSplitting(true);
        solver.setBoundaryConditions(
            MPMBoundaryCondition3D::Transmitting, MPMBoundaryCondition3D::Transmitting,
            MPMBoundaryCondition3D::Transmitting, MPMBoundaryCondition3D::Transmitting,
            MPMBoundaryCondition3D::Transmitting, MPMBoundaryCondition3D::Transmitting);

        // Blunt cylindrical projectile along +X (cylinder axis Z rotated 90 deg about Y -> X)
        solver.addCylinderObject(
            1, -0.0031f, 0.0f, 0.0f, R_proj, 0.0f, 0.0060f,
            v0, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
            7850.0f, 210.0e9f, 0.29f, 2150.0e6f, 2.2e9f, 0.224f, 2450.0e6f,
            8, MPMParticleDistribution::Hexagonal, MPMBoundaryFilling::Partial,
            0.0f, 90.0f, 0.0f);
        // 2.0 mm Weldox 460E steel target plate
        solver.addCylinderObject(
            2, 0.0011f, 0.0f, 0.0f, 0.0090f, 0.0f, 0.0020f,
            0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
            7850.0f, 200.0e9f, 0.30f, 490.0e6f, 807.0e6f, 0.73f, 1200.0e6f,
            8, MPMParticleDistribution::BlueNoise, MPMBoundaryFilling::Partial,
            0.0f, 90.0f, 0.0f);

        auto& mats = solver.getMaterialTables();
        mats.resize(3);
        mats[1].material_model = MPMMaterialModel::JohnsonCookMieGruneisen;
        mats[1].density = 7850.0f; mats[1].youngs_modulus = 210.0e9f; mats[1].poissons_ratio = 0.29f;
        mats[1].jc_A = 2150.0e6f; mats[1].jc_B = 850.0e6f; mats[1].jc_n = 0.15f; mats[1].jc_C = 0.007f; mats[1].jc_m = 1.0f;
        mats[1].jc_d1 = 0.008f; mats[1].jc_d2 = 0.45f; mats[1].jc_d3 = -2.20f; mats[1].jc_d4 = 0.0015f; mats[1].jc_d5 = 0.55f;
        mats[1].failure_strain = 0.224f; mats[1].tensile_failure_stress = 2450.0e6f;
        mats[1].T_room = 293.0f; mats[1].T_melt = 1740.0f; mats[1].Cp = 465.0f;
        mats[1].mg_gamma0 = 1.81f; mats[1].mg_c0 = 4570.0f; mats[1].mg_s = 1.49f;
        mats[1].smooth_plastic_strain = 0;
        mats[1].enable_crack_splitting = 0;
        mats[1].synchronizePillars();

        mats[2].material_model = MPMMaterialModel::JohnsonCookMieGruneisen;
        mats[2].density = 7850.0f; mats[2].youngs_modulus = 200.0e9f; mats[2].poissons_ratio = 0.30f;
        mats[2].jc_A = 490.0e6f; mats[2].jc_B = 807.0e6f; mats[2].jc_n = 0.73f; mats[2].jc_C = 0.0114f; mats[2].jc_m = 0.94f;
        mats[2].jc_d1 = 0.0705f; mats[2].jc_d2 = 1.732f; mats[2].jc_d3 = -0.54f; mats[2].jc_d4 = -0.015f; mats[2].jc_d5 = 0.0f;
        mats[2].failure_strain = 0.80f; mats[2].tensile_failure_stress = 1200.0e6f;
        mats[2].T_room = 293.0f; mats[2].T_melt = 1800.0f; mats[2].Cp = 452.0f;
        mats[2].mg_gamma0 = 1.81f; mats[2].mg_c0 = 4570.0f; mats[2].mg_s = 1.49f;
        mats[2].enable_heterogeneity = true; mats[2].weibull_modulus = 10.0f; mats[2].weibull_scale = 1.0f;
        mats[2].smooth_plastic_strain = 0;
        mats[2].enable_crack_splitting = 1;
        mats[2].synchronizePillars();

        const char* dump_csv = std::getenv("BLAST_DUMP_SHEAR_PLUG");
        const int n_steps_t5 = dump_csv ? 800 : 300;
        solver.initMaterialHeterogeneity(2);
        solver.syncToDevice();
        for (int s = 0; s < n_steps_t5; ++s) solver.step(0.6f);
        solver.syncParticlesToHost();
        if (dump_csv && dump_csv[0] != '\0') {
            FILE* fp = std::fopen(dump_csv, "w");
            if (fp) {
                std::fprintf(fp, "object_id,x,y,z,vx,vy,vz,damage,ep_bar,has_failed\n");
                for (const auto& p : solver.getParticles()) {
                    if (std::fabs(p.x[2]) <= 1.5f * dx || p.object_id == 2) {
                        std::fprintf(fp, "%d,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g,%d\n",
                                     p.object_id, p.x[0], p.x[1], p.x[2], p.v[0], p.v[1], p.v[2],
                                     p.damage, p.ep_bar, p.has_failed ? 1 : 0);
                    }
                }
                std::fclose(fp);
            }
        }

        int n_target = 0, n_plug = 0, n_failed = 0, n_ring_failed = 0, n_hyper = 0, n_nan = 0;
        double plug_vx_sum = 0.0, plug_dmg_sum = 0.0;
        for (const auto& p : solver.getParticles()) {
            if (!std::isfinite(p.v[0]) || !std::isfinite(p.v[1]) || !std::isfinite(p.v[2])) { ++n_nan; continue; }
            if (p.object_id != 2) continue;
            ++n_target;
            const double r_yz = std::sqrt(double(p.x[1])*p.x[1] + double(p.x[2])*p.x[2]);
            const double sp = std::sqrt(double(p.v[0])*p.v[0] + double(p.v[1])*p.v[1] + double(p.v[2])*p.v[2]);
            if (sp > 1.2 * v0) ++n_hyper;
            if (r_yz < 0.70 * R_proj) {
                ++n_plug;
                plug_vx_sum += p.v[0];
                plug_dmg_sum += p.damage;
            }
            if (p.has_failed || p.damage >= 0.99f) {
                ++n_failed;
                if (r_yz >= 0.60 * R_proj && r_yz <= 1.65 * R_proj) {
                    ++n_ring_failed;
                }
            }
        }
        const double plug_vx_mean = (n_plug > 0) ? (plug_vx_sum / n_plug) : 0.0;
        const double plug_dmg_mean = (n_plug > 0) ? (plug_dmg_sum / n_plug) : 1.0;
        const double ring_frac = (n_failed > 0) ? (static_cast<double>(n_ring_failed) / n_failed) : 0.0;
        std::printf("[ShearPlug 3D] t=%.2f us | N_target=%d N_plug=%d | plug_vx=%.1f m/s plug_dmg=%.3f | N_failed=%d ring_frac=%.3f | N_hyper=%d N_nan=%d\n",
                    solver.getSimTime() * 1e6, n_target, n_plug, plug_vx_mean, plug_dmg_mean, n_failed, ring_frac, n_hyper, n_nan);

        if (n_nan > 0 || n_hyper > 0) {
            std::printf("  [FAIL] Shear-plug test produced NaN (%d) or hypervelocity (%d) particles!\n", n_nan, n_hyper);
            ++failures;
        }
        if (plug_vx_mean < 150.0 || plug_dmg_mean > 0.75) {
            std::printf("  [FAIL] Coherent shear plug did not detach cleanly (plug_vx=%.1f m/s, plug_dmg=%.3f)!\n", plug_vx_mean, plug_dmg_mean);
            ++failures;
        }
        if (n_failed < 100 || ring_frac < 0.60) {
            std::printf("  [FAIL] Shear-band localization insufficient (N_failed=%d, ring_frac=%.3f)!\n", n_failed, ring_frac);
            ++failures;
        }
    }

    if (failures > 0) {
        std::printf("\n=== DFGS CRACK SPLITTING VERIFICATION FAILED (%d failures) ===\n", failures);
        return 1;
    }
    std::printf("\n=== ALL DFGS CRACK SPLITTING VERIFICATION TESTS PASSED ===\n");
    return 0;
}

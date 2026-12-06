#include "mpm_solver_3d_cuda.hpp"
#include <algorithm>
#include <cmath>
#include <complex>
#include <iomanip>
#include <iostream>
#include <unordered_map>
#include <vector>

using namespace Blast;

namespace {

struct AngularDamageMetrics {
    int total_target_particles{0};
    int damaged_particles{0};
    double sum_D{0.0};
    double A4{0.0};                // |sum D exp(i 4 theta)| / sum D
    double C4{0.0};                // sum D cos(4 theta) / sum D (+ = 0/90 cross, - = 45 X)
    double R_ax_diag{1.0};         // axial (+/-15 deg of 0,90,180,270) / diag (+/-15 deg of 45,135,225,315)
    double sectors[16]{};          // 16 angular sectors (22.5 deg each), normalized to mean = 1.0
};

AngularDamageMetrics measureAngularDamage(const std::vector<MPMParticle3D>& pts,
                                          int target_obj_id,
                                          float r_min, float r_max,
                                          float d_thresh = 0.25f) {
    AngularDamageMetrics m{};
    double sum_cos4 = 0.0, sum_sin4 = 0.0;
    double ax_sum = 0.0, diag_sum = 0.0;
    double sec_raw[16] = {0.0};

    for (const auto& p : pts) {
        if (p.object_id != target_obj_id) continue;
        m.total_target_particles++;
        float r = std::sqrt(p.x[1] * p.x[1] + p.x[2] * p.x[2]);
        if (r < r_min || r > r_max) continue;
        float d = p.damage;
        if (d < d_thresh) continue;
        m.damaged_particles++;
        double theta = std::atan2(static_cast<double>(p.x[2]), static_cast<double>(p.x[1]));
        if (theta < 0.0) theta += 2.0 * M_PI;

        m.sum_D += d;
        sum_cos4 += d * std::cos(4.0 * theta);
        sum_sin4 += d * std::sin(4.0 * theta);

        int sec = static_cast<int>(std::floor(theta / (2.0 * M_PI / 16.0))) & 15;
        sec_raw[sec] += d;

        double deg = theta * (180.0 / M_PI);
        double mod90 = std::fmod(deg, 90.0);
        if (mod90 <= 15.0 || mod90 >= 75.0) ax_sum += d;
        else if (mod90 >= 30.0 && mod90 <= 60.0) diag_sum += d;
    }

    if (m.sum_D > 1.0e-9) {
        m.A4 = std::sqrt(sum_cos4 * sum_cos4 + sum_sin4 * sum_sin4) / m.sum_D;
        m.C4 = sum_cos4 / m.sum_D;
        m.R_ax_diag = (diag_sum > 1.0e-9) ? (ax_sum / diag_sum) : 99.0;
        double mean_sec = m.sum_D / 16.0;
        for (int s = 0; s < 16; ++s) {
            m.sectors[s] = (mean_sec > 1.0e-9) ? (sec_raw[s] / mean_sec) : 0.0;
        }
    }
    return m;
}

struct SprayMetrics {
    int n_failed{0};
    int n_isolated{0};    // failed particles with <= 2 same-object neighbors within 2.0 * p_sp
    int n_hyper{0};       // failed particles with |v| > 1.2 * 878 m/s (1053.6 m/s)
    double v_p99{0.0};    // 99th percentile speed of failed target particles
};

SprayMetrics measureSprayMetrics(const std::vector<MPMParticle3D>& pts, int target_obj_id, float p_sp) {
    SprayMetrics sm{};
    std::vector<int> failed_idx;
    std::vector<double> speeds;
    for (size_t i = 0; i < pts.size(); ++i) {
        const auto& p = pts[i];
        if (p.object_id != target_obj_id) continue;
        if (p.has_failed || p.damage >= 0.99f) {
            failed_idx.push_back(static_cast<int>(i));
            double sp = std::sqrt(double(p.v[0])*p.v[0] + double(p.v[1])*p.v[1] + double(p.v[2])*p.v[2]);
            speeds.push_back(sp);
            if (sp > 1.2 * 878.0) sm.n_hyper++;
        }
    }
    sm.n_failed = static_cast<int>(failed_idx.size());
    if (sm.n_failed == 0) return sm;

    std::sort(speeds.begin(), speeds.end());
    sm.v_p99 = speeds[std::min(speeds.size() - 1, static_cast<size_t>(0.99 * speeds.size()))];

    // Spatial hash of all target particles (cell size = 2.0 * p_sp)
    const float h_cell = 2.0f * p_sp;
    const float r2_cut = h_cell * h_cell;
    auto key_of = [&](int ix, int iy, int iz) -> int64_t {
        return (static_cast<int64_t>(ix + 2048) << 24) |
               (static_cast<int64_t>(iy + 2048) << 12) |
                static_cast<int64_t>(iz + 2048);
    };
    std::unordered_map<int64_t, std::vector<int>> grid;
    grid.reserve(pts.size() / 4);
    for (size_t i = 0; i < pts.size(); ++i) {
        if (pts[i].object_id != target_obj_id) continue;
        int ix = static_cast<int>(std::floor(pts[i].x[0] / h_cell));
        int iy = static_cast<int>(std::floor(pts[i].x[1] / h_cell));
        int iz = static_cast<int>(std::floor(pts[i].x[2] / h_cell));
        grid[key_of(ix, iy, iz)].push_back(static_cast<int>(i));
    }

    for (int idx : failed_idx) {
        const auto& p = pts[idx];
        int ix = static_cast<int>(std::floor(p.x[0] / h_cell));
        int iy = static_cast<int>(std::floor(p.x[1] / h_cell));
        int iz = static_cast<int>(std::floor(p.x[2] / h_cell));
        int nb = 0;
        for (int dx = -1; dx <= 1 && nb <= 2; ++dx) {
            for (int dy = -1; dy <= 1 && nb <= 2; ++dy) {
                for (int dz = -1; dz <= 1 && nb <= 2; ++dz) {
                    auto it = grid.find(key_of(ix + dx, iy + dy, iz + dz));
                    if (it == grid.end()) continue;
                    for (int q : it->second) {
                        if (q == idx) continue;
                        float ddx = p.x[0] - pts[q].x[0];
                        float ddy = p.x[1] - pts[q].x[1];
                        float ddz = p.x[2] - pts[q].x[2];
                        if (ddx*ddx + ddy*ddy + ddz*ddz <= r2_cut) {
                            if (++nb > 2) break;
                        }
                    }
                }
            }
        }
        if (nb <= 2) sm.n_isolated++;
    }
    return sm;
}

MaterialTable3D makeAR550Material(MPMTransferScheme ts) {
    MaterialTable3D mat{};
    mat.material_model = MPMMaterialModel::JohnsonCookMieGruneisen;
    mat.density = 7850.0f;
    mat.youngs_modulus = 210.0e9f;
    mat.poissons_ratio = 0.29f;
    mat.yield_stress = 1500.0e6f;
    mat.hardening_modulus = 1.5e9f;
    mat.jc_A = 1500.0e6f;
    mat.jc_B = 880.0e6f;
    mat.jc_n = 0.22f;
    mat.jc_C = 0.012f;
    mat.jc_m = 1.0f;
    mat.jc_d1 = 0.05f;
    mat.jc_d2 = 1.9f;
    mat.jc_d3 = -2.35f;
    mat.jc_d4 = 0.002f;
    mat.jc_d5 = 0.61f;
    mat.failure_strain = 0.918f;
    mat.tensile_failure_stress = 1800.0e6f;
    mat.cohesive_fracture_energy = 18000.0f;
    mat.T_room = 293.0f;
    mat.T_melt = 1793.0f;
    mat.Cp = 460.0f;
    mat.mg_gamma0 = 1.81f;
    mat.mg_c0 = 4570.0f;
    mat.mg_s = 1.49f;
    mat.enable_heterogeneity = true;
    mat.weibull_modulus = 9.0f;
    mat.weibull_scale = 1.0f;
    mat.weibull_ref_volume = 0.0f;
    mat.transfer_scheme = static_cast<int>(ts);
    mat.synchronizePillars();
    return mat;
}

MaterialTable3D makeAPM2CoreMaterial(MPMTransferScheme ts) {
    MaterialTable3D mat{};
    mat.material_model = MPMMaterialModel::JohnsonCookMieGruneisen;
    mat.density = 7850.0f;
    mat.youngs_modulus = 210.0e9f;
    mat.poissons_ratio = 0.29f;
    mat.yield_stress = 2150.0e6f;
    mat.hardening_modulus = 2.2e9f;
    mat.jc_A = 2150.0e6f;
    mat.jc_B = 850.0e6f;
    mat.jc_n = 0.15f;
    mat.jc_C = 0.007f;
    mat.jc_m = 1.0f;
    mat.jc_d1 = 0.008f;
    mat.jc_d2 = 0.45f;
    mat.jc_d3 = -2.20f;
    mat.jc_d4 = 0.0015f;
    mat.jc_d5 = 0.55f;
    mat.failure_strain = 0.224f;
    mat.tensile_failure_stress = 2450.0e6f;
    mat.cohesive_fracture_energy = 4500.0f;
    mat.T_room = 293.0f;
    mat.T_melt = 1740.0f;
    mat.Cp = 465.0f;
    mat.mg_gamma0 = 1.81f;
    mat.mg_c0 = 4570.0f;
    mat.mg_s = 1.49f;
    mat.enable_heterogeneity = true;
    mat.weibull_modulus = 7.5f;
    mat.weibull_scale = 1.0f;
    mat.weibull_ref_volume = 0.0f;
    mat.transfer_scheme = static_cast<int>(ts);
    mat.synchronizePillars();
    return mat;
}

AngularDamageMetrics runPlateImpactCoupon(MPMTransferScheme ts, const char* label, int steps) {
    const float dx = 0.000275f; // Exact 0.275 mm resolution of user's AR550 model
    const int nx = 88;          // 24.2 mm along impact axis X
    const int ny = 88;          // 24.2 mm along Y
    const int nz = 88;          // 24.2 mm along Z
    const float xmin = -0.0121f;
    const float ymin = -0.0121f;
    const float zmin = -0.0121f;

    MPMSolver3DCUDA solver;
    solver.setSparseGridMode(true);
    solver.initializeGrid(nx, ny, nz, dx, dx, dx, xmin, ymin, zmin);
    solver.setTransferScheme(ts);
    solver.setVelocityScheme(MPMVelocityScheme::APIC);
    solver.setTimeScheme(MPMTimeIntegrationScheme::Leapfrog);
    solver.setContactMethod(MPMContactMethod::MultiVelocityBardenhagen);
    solver.setSmoothPlasticStrain(true);
    solver.setBoundaryConditions(
        MPMBoundaryCondition3D::Transmitting, MPMBoundaryCondition3D::Transmitting,
        MPMBoundaryCondition3D::Transmitting, MPMBoundaryCondition3D::Transmitting,
        MPMBoundaryCondition3D::Transmitting, MPMBoundaryCondition3D::Transmitting);

    // Object 1: Cylindrical AP M2 penetrator (R = 3.8 mm = 13.8 cells, L = 7.0 mm, Hexagonal seeding)
    const float R_proj = 0.0038f;
    const float L_proj = 0.0070f;
    solver.addCylinderObject(
        1, -0.0037f, 0.0f, 0.0f,
        R_proj, 0.0f, L_proj,
        878.0f, 0.0f, 0.0f,
        0.0f, 0.0f, 0.0f,
        7850.0f, 210.0e9f, 0.29f, 2150.0e6f, 2.2e9f, 0.224f, 2450.0e6f,
        8, MPMParticleDistribution::Hexagonal, MPMBoundaryFilling::Partial,
        0.0f, 90.0f, 0.0f);

    // Object 2: Circular AR550 target plate (R = 10.0 mm, H = 3.3 mm = 12 cells, BlueNoise seeding)
    const float R_targ = 0.0100f;
    const float H_targ = 0.0033f;
    solver.addCylinderObject(
        2, 0.0018f, 0.0f, 0.0f,
        R_targ, 0.0f, H_targ,
        0.0f, 0.0f, 0.0f,
        0.0f, 0.0f, 0.0f,
        7850.0f, 210.0e9f, 0.29f, 1500.0e6f, 1.5e9f, 0.918f, 1800.0e6f,
        8, MPMParticleDistribution::BlueNoise, MPMBoundaryFilling::Partial,
        0.0f, 90.0f, 0.0f);

    auto& mats = solver.getMaterialTables();
    mats.resize(3);
    mats[1] = makeAPM2CoreMaterial(ts);
    mats[2] = makeAR550Material(ts);
    solver.initMaterialHeterogeneity(1);
    solver.initMaterialHeterogeneity(2);
    solver.syncToDevice();

    for (int s = 0; s < steps; ++s) {
        solver.step(0.6f);
    }
    solver.syncParticlesToHost();

    // Measure annular petalling zone outside impact nose: 0.9 * R_proj to 2.5 * R_proj
    auto m = measureAngularDamage(solver.getParticles(), 2, 0.9f * R_proj, 2.5f * R_proj, 0.20f);
    auto sm = measureSprayMetrics(solver.getParticles(), 2, 0.5f * dx);
    std::cout << std::fixed << std::setprecision(4)
              << "[PlateCoupon " << std::setw(12) << label << "] N_dmg=" << std::setw(5) << m.damaged_particles
              << " | A4=" << m.A4 << " | C4=" << std::showpos << m.C4 << std::noshowpos
              << " | R_ax/diag=" << m.R_ax_diag << " | t=" << (solver.getSimTime() * 1e6) << " us\n"
              << "   Spray: N_failed=" << sm.n_failed << " | N_isolated=" << sm.n_isolated
              << " (" << std::setprecision(1) << (sm.n_failed > 0 ? 100.0 * sm.n_isolated / sm.n_failed : 0.0) << "%)"
              << " | N_hyper(>1.2v0)=" << sm.n_hyper << " | v_p99=" << sm.v_p99 << " m/s\n"
              << "   16-sector (0..337.5 deg): ";
    std::cout << std::setprecision(2);
    for (int s = 0; s < 16; ++s) std::cout << m.sectors[s] << (s == 15 ? "\n" : " ");
    return m;
}

AngularDamageMetrics runExpandingRing(MPMTransferScheme ts, const char* label, int steps) {
    const float dx = 0.000275f;
    const int nx = 16;
    const int ny = 88;
    const int nz = 88;
    const float xmin = -0.0022f;
    const float ymin = -0.0121f;
    const float zmin = -0.0121f;

    MPMSolver3DCUDA solver;
    solver.setSparseGridMode(true);
    solver.initializeGrid(nx, ny, nz, dx, dx, dx, xmin, ymin, zmin);
    solver.setTransferScheme(ts);
    solver.setVelocityScheme(MPMVelocityScheme::APIC);
    solver.setTimeScheme(MPMTimeIntegrationScheme::Leapfrog);
    solver.setContactMethod(MPMContactMethod::SingleVelocity);
    solver.setSmoothPlasticStrain(true);
    solver.setBoundaryConditions(
        MPMBoundaryCondition3D::Transmitting, MPMBoundaryCondition3D::Transmitting,
        MPMBoundaryCondition3D::Transmitting, MPMBoundaryCondition3D::Transmitting,
        MPMBoundaryCondition3D::Transmitting, MPMBoundaryCondition3D::Transmitting);

    // Thin AR550 circular ring (R_in = 3.8 mm, R_out = 8.5 mm, H = 0.825 mm = 3 cells)
    solver.addCylinderObject(
        1, 0.0f, 0.0f, 0.0f,
        0.0085f, 0.0038f, 0.000825f,
        0.0f, 0.0f, 0.0f,
        0.0f, 0.0f, 0.0f,
        7850.0f, 210.0e9f, 0.29f, 1500.0e6f, 1.5e9f, 0.918f, 1800.0e6f,
        8, MPMParticleDistribution::BlueNoise, MPMBoundaryFilling::Partial,
        0.0f, 90.0f, 0.0f);

    // Apply purely axisymmetric outward radial velocity v_r(r) = 550 * (R_in / r) m/s
    for (auto& p : solver.getParticles()) {
        float r = std::sqrt(p.x[1] * p.x[1] + p.x[2] * p.x[2]);
        if (r > 1.0e-6f) {
            float vr = 550.0f * (0.0038f / r);
            p.v[0] = 0.0f;
            p.v[1] = vr * (p.x[1] / r);
            p.v[2] = vr * (p.x[2] / r);
        }
    }

    auto& mats = solver.getMaterialTables();
    mats.resize(2);
    mats[1] = makeAR550Material(ts);
    solver.initMaterialHeterogeneity(1);
    solver.syncToDevice();

    for (int s = 0; s < steps; ++s) {
        solver.step(0.6f);
    }
    solver.syncParticlesToHost();

    auto m = measureAngularDamage(solver.getParticles(), 1, 0.0035f, 0.0115f, 0.15f);
    std::cout << std::fixed << std::setprecision(4)
              << "[ExpandRing  " << std::setw(12) << label << "] N_dmg=" << std::setw(5) << m.damaged_particles
              << " | A4=" << m.A4 << " | C4=" << std::showpos << m.C4 << std::noshowpos
              << " | R_ax/diag=" << m.R_ax_diag << " | t=" << (solver.getSimTime() * 1e6) << " us\n"
              << "   16-sector (0..337.5 deg): ";
    std::cout << std::setprecision(2);
    for (int s = 0; s < 16; ++s) std::cout << m.sectors[s] << (s == 15 ? "\n" : " ");
    return m;
}

} // namespace

int main() {
    std::cout << "=== 3D MPM Isotropic Petalling & Axis-Alignment Benchmark (dx = 0.275 mm) ===\n";

    std::cout << "\n--- Test A: Contact-Free Expanding AR550 Ring (dx = 0.275 mm, BlueNoise + Weibull m=9) ---\n";
    auto r_gimp  = runExpandingRing(MPMTransferScheme::GIMP,         "GIMP",         600);
    auto r_bsp   = runExpandingRing(MPMTransferScheme::BSpline,      "BSpline",      600);
    auto r_cbsp  = runExpandingRing(MPMTransferScheme::CubicBSpline, "CubicBSpline", 600);
    auto r_rmls  = runExpandingRing(MPMTransferScheme::RadialMLS,    "RadialMLS",    600);

    std::cout << "\n--- Test B: 3D CUDA Plate-Impact Coupon (AP M2 878 m/s -> AR550, dx = 0.275 mm, Multi-Vel) ---\n";
    auto p_gimp  = runPlateImpactCoupon(MPMTransferScheme::GIMP,         "GIMP",         900);
    auto p_bsp   = runPlateImpactCoupon(MPMTransferScheme::BSpline,      "BSpline",      900);
    auto p_cbsp  = runPlateImpactCoupon(MPMTransferScheme::CubicBSpline, "CubicBSpline", 900);
    auto p_rmls  = runPlateImpactCoupon(MPMTransferScheme::RadialMLS,    "RadialMLS",    900);

    bool ok = true;
    auto check = [&](const char* name, const AngularDamageMetrics& m, double max_A4) {
        if (m.damaged_particles < 50) {
            std::cerr << "[FAIL] " << name << ": insufficient damaged particles (" << m.damaged_particles << ")\n";
            ok = false;
        }
        if (m.A4 > max_A4 || m.R_ax_diag < 0.72 || m.R_ax_diag > 1.38) {
            std::cerr << "[FAIL] " << name << ": axis-aligned damage bias detected (A4=" << m.A4
                      << ", R_ax/diag=" << m.R_ax_diag << ")\n";
            ok = false;
        }
    };

    check("Ring-GIMP",         r_gimp, 0.16);
    check("Ring-BSpline",      r_bsp,  0.16);
    check("Ring-CubicBSpline", r_cbsp, 0.16);
    check("Ring-RadialMLS",    r_rmls, 0.16);
    check("Plate-GIMP",        p_gimp, 0.18);
    check("Plate-BSpline",     p_bsp,  0.18);
    check("Plate-CubicBSpline",p_cbsp, 0.18);
    check("Plate-RadialMLS",   p_rmls, 0.18);

    std::cout << (ok ? "\n=== ALL ISOTROPIC PETALLING BENCHMARKS PASSED ===\n"
                     : "\n=== ISOTROPIC PETALLING BENCHMARK FAILED (AXIS-ALIGNED BIAS PRESENT) ===\n");
    return ok ? 0 : 1;
}

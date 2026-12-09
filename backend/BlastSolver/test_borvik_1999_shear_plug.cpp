#include "mpm_solver_3d_cuda.hpp"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace Blast;

namespace {

struct BorvikMetrics {
    double t_us{0.0};
    double v_proj{0.0};
    double v_plug{0.0};
    double plug_dmg{0.0};
    double ring_failed_frac{0.0};
    int n_proj{0};
    int n_target{0};
};

BorvikMetrics runBorvikCase(float v_i, int n_steps, const char* dump_csv = nullptr) {
    const float dx = 0.00075f;     // 0.75 mm cell size (16 cells through 12 mm plate thickness)
    const float R_proj = 0.0100f;  // 20 mm diameter
    const float L_proj = 0.0800f;  // 80 mm length -> m_p ~ 197 g
    const float h_plate = 0.0120f; // 12 mm Weldox 460 E plate

    MPMSolver3DCUDA solver;
    solver.setSparseGridMode(true);
    solver.initializeGrid(180, 96, 96, dx, dx, dx, -0.090f, -0.036f, -0.036f);
    solver.setTransferScheme(MPMTransferScheme::GIMP);
    solver.setVelocityScheme(MPMVelocityScheme::APIC);
    solver.setTimeScheme(MPMTimeIntegrationScheme::Leapfrog);
    solver.setContactMethod(MPMContactMethod::MultiVelocityBardenhagen);
    solver.setDemContact(false, 0.0f, 0.0f); // Frictionless polished punch-plate contact (Borvik et al. 2001, Sec. 4.1)
    solver.setSmoothPlasticStrain(false);
    solver.setCrackSplitting(true);
    // Clamped outer plate edges on Y and Z domain boundaries; X front/back free (Transmitting)
    solver.setBoundaryConditions(
        MPMBoundaryCondition3D::Transmitting, MPMBoundaryCondition3D::Transmitting,
        MPMBoundaryCondition3D::Sticky, MPMBoundaryCondition3D::Sticky,
        MPMBoundaryCondition3D::Sticky, MPMBoundaryCondition3D::Sticky);

    // Blunt cylindrical Arne tool-steel projectile along +X (nose at x = 0.0)
    solver.addCylinderObject(
        1, -0.5f * L_proj - 0.0005f, 0.0f, 0.0f, R_proj, 0.0f, L_proj,
        v_i, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
        7850.0f, 204.0e9f, 0.30f, 1850.0e6f, 0.0f, 1.0f, 3000.0e6f,
        8, MPMParticleDistribution::Hexagonal, MPMBoundaryFilling::Partial,
        0.0f, 90.0f, 0.0f);

    // 12 mm Weldox 460 E clamped target plate (72 mm x 72 mm x 12 mm)
    solver.addBoxObject(
        2, 0.5f * h_plate, 0.0f, 0.0f, h_plate, 0.0720f, 0.0720f,
        0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
        7850.0f, 200.0e9f, 0.33f, 490.0e6f, 807.0e6f, 0.73f, 1200.0e6f,
        8, MPMParticleDistribution::BlueNoise, MPMBoundaryFilling::Partial);

    auto& mats = solver.getMaterialTables();
    mats.resize(3);
    // Material 1: Hardened Arne tool steel projectile (~53 HRC, 1850 MPa yield, non-fracturing)
    mats[1].material_model = MPMMaterialModel::JohnsonCookMieGruneisen;
    mats[1].density = 7850.0f; mats[1].youngs_modulus = 204.0e9f; mats[1].poissons_ratio = 0.30f;
    mats[1].jc_A = 1850.0e6f; mats[1].jc_B = 100.0e6f; mats[1].jc_n = 0.20f; mats[1].jc_C = 0.005f; mats[1].jc_m = 1.0f;
    mats[1].jc_d1 = 0.0f; mats[1].jc_d2 = 0.0f;
    mats[1].failure_strain = 5.0f; mats[1].tensile_failure_stress = 3000.0e6f;
    mats[1].T_room = 293.0f; mats[1].T_melt = 1740.0f; mats[1].Cp = 465.0f;
    mats[1].mg_gamma0 = 1.81f; mats[1].mg_c0 = 4570.0f; mats[1].mg_s = 1.49f;
    mats[1].enable_strain_erosion = false;
    mats[1].smooth_plastic_strain = 0;
    mats[1].enable_crack_splitting = 0;
    mats[1].cell_dx = dx;
    mats[1].synchronizePillars();

    // Material 2: Weldox 460 E (Borvik et al. 1999, Table 2)
    mats[2].material_model = MPMMaterialModel::JohnsonCookMieGruneisen;
    mats[2].density = 7850.0f; mats[2].youngs_modulus = 200.0e9f; mats[2].poissons_ratio = 0.33f;
    mats[2].jc_A = 490.0e6f; mats[2].jc_B = 807.0e6f; mats[2].jc_n = 0.73f; mats[2].jc_C = 0.0114f; mats[2].jc_m = 0.94f;
    mats[2].jc_eps0_dot = 5.0e-4f;
    mats[2].jc_d1 = 0.0705f; mats[2].jc_d2 = 1.732f; mats[2].jc_d3 = -0.54f; mats[2].jc_d4 = -0.015f; mats[2].jc_d5 = 0.0f;
    mats[2].failure_strain = 1.60f; mats[2].tensile_failure_stress = 1200.0e6f;
    mats[2].cohesive_fracture_energy = 20000.0f;
    mats[2].T_room = 293.0f; mats[2].T_melt = 1800.0f; mats[2].Cp = 452.0f;
    mats[2].mg_gamma0 = 1.81f; mats[2].mg_c0 = 4570.0f; mats[2].mg_s = 1.49f;
    mats[2].enable_heterogeneity = true; mats[2].weibull_modulus = 10.0f; mats[2].weibull_scale = 1.0f;
    mats[2].enable_strain_erosion = false;
    mats[2].smooth_plastic_strain = 0;
    mats[2].enable_crack_splitting = 1;
    mats[2].cell_dx = dx;
    mats[2].synchronizePillars();

    solver.initMaterialHeterogeneity(2);
    solver.syncToDevice();

    for (int s = 0; s < n_steps; ++s) {
        solver.step(0.6f);
    }
    solver.syncParticlesToHost();

    BorvikMetrics out{};
    out.t_us = solver.getSimTime() * 1.0e6;
    double proj_vx_sum = 0.0, plug_vx_sum = 0.0, plug_dmg_sum = 0.0;
    int n_plug = 0, n_ring = 0, n_ring_failed = 0;
    FILE* fp = (dump_csv && dump_csv[0] != '\0') ? std::fopen(dump_csv, "w") : nullptr;
    if (fp) std::fprintf(fp, "object_id,x,y,z,vx,vy,vz,damage,ep_bar,has_failed\n");

    for (const auto& p : solver.getParticles()) {
        if (fp && std::fabs(p.x[2]) <= 1.25f * dx) {
            std::fprintf(fp, "%d,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g,%d\n",
                         p.object_id, p.x[0], p.x[1], p.x[2], p.v[0], p.v[1], p.v[2],
                         p.damage, p.ep_bar, p.has_failed ? 1 : 0);
        }
        if (p.object_id == 1) {
            proj_vx_sum += p.v[0];
            ++out.n_proj;
        } else if (p.object_id == 2) {
            ++out.n_target;
            const double r_yz = std::sqrt(double(p.x[1]) * p.x[1] + double(p.x[2]) * p.x[2]);
            if (r_yz < 0.70 * R_proj) {
                plug_vx_sum += p.v[0];
                plug_dmg_sum += p.damage;
                ++n_plug;
            } else if (r_yz >= 0.85 * R_proj && r_yz <= 1.15 * R_proj) {
                ++n_ring;
                if (p.has_failed || p.damage >= 0.99f) ++n_ring_failed;
            }
        }
    }
    if (fp) std::fclose(fp);

    out.v_proj = (out.n_proj > 0) ? (proj_vx_sum / out.n_proj) : 0.0;
    out.v_plug = (n_plug > 0) ? (plug_vx_sum / n_plug) : 0.0;
    out.plug_dmg = (n_plug > 0) ? (plug_dmg_sum / n_plug) : 0.0;
    out.ring_failed_frac = (n_ring > 0) ? (static_cast<double>(n_ring_failed) / n_ring) : 0.0;
    return out;
}

} // namespace

int main() {
    std::printf("=== Borvik et al. (1999) 12 mm Weldox 460 E Blunt-Projectile Stop & Shear-Plugging Validation ===\n");
    const char* dump_csv = std::getenv("BLAST_DUMP_BORVIK");

    // 1. Sub-ballistic-limit impact: Test C 12-7 (v_i = 173.7 m/s < v_bl,exp = 184.5 m/s -> STOP by t ~ 140 us, Fig. 17b)
    BorvikMetrics sub = runBorvikCase(173.7f, 4400, nullptr);
    std::printf("[Sub-BL  173.7 m/s] t=%.2f us | v_proj=%6.1f m/s (exp: 0.0) | v_plug=%6.1f m/s | ring_fail=%.1f%% | plug_dmg=%.3f\n",
                sub.t_us, sub.v_proj, sub.v_plug, 100.0 * sub.ring_failed_frac, sub.plug_dmg);

    // 2. Super-ballistic-limit impact: Test C 12-1 (v_i = 303.5 m/s > v_bl,exp = 184.5 m/s -> SHEAR PLUG, v_exp = 199.7 m/s)
    BorvikMetrics sup = runBorvikCase(303.5f, 2900, dump_csv);
    std::printf("[Sup-BL  303.5 m/s] t=%.2f us | v_proj=%6.1f m/s (exp: 199.7) | v_plug=%6.1f m/s | ring_fail=%.1f%% | plug_dmg=%.3f\n",
                sup.t_us, sup.v_proj, sup.v_plug, 100.0 * sup.ring_failed_frac, sup.plug_dmg);

    int failures = 0;
    if (sub.v_proj > 25.0 || sub.v_plug > 30.0) {
        std::printf("  [FAIL] Sub-ballistic-limit 173.7 m/s case failed to stop (v_proj=%.1f, v_plug=%.1f m/s)!\n",
                    sub.v_proj, sub.v_plug);
        ++failures;
    }
    if (sup.v_proj < 160.0 || sup.v_proj > 245.0 || sup.v_plug < 160.0) {
        std::printf("  [FAIL] Super-ballistic-limit 303.5 m/s shear-plug velocity outside tolerance (v_proj=%.1f, v_plug=%.1f m/s)!\n",
                    sup.v_proj, sup.v_plug);
        ++failures;
    }

    if (failures == 0) {
        std::printf("[PASS] Borvik (1999) sub-BL arrest and super-BL shear-plugging verified with one Weldox 460 E parameter set.\n");
        return 0;
    }
    return 1;
}

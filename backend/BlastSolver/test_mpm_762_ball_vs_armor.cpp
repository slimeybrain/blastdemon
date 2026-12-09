// =================================================================================================
// 7.62x51 mm NATO M80 Ball (Soft Lead Core + Brass Jacket, 850 m/s) vs. 6.35 mm AR550 & 6.0 mm Weldox 500E
// Genuine 3D CUDA MPM Multi-Velocity Ballistic Discrimination Benchmark (Directives 16 & 17)
// Reference: Borvik, Dey & Clausen (2009), Int. J. Impact Eng. 36, 948-964 (EN1063 BR6, Table 5):
//   - 6.35 mm AR550 (Tempered 300C / 500 HBW, v_bl ~ 886-918 m/s): MUST DEFEAT 7.62x51 Ball at 850 m/s
//     via radial lead/brass splash with intact rear target face and zero shear-plug detachment.
//   - 6.00 mm Weldox 500E (v_bl,exp = 596 m/s): MUST PERFORATE cleanly under identical 850 m/s bullet.
// =================================================================================================

#include "mpm_solver_3d_cuda.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

using namespace Blast;

namespace {

struct BallisticOutcome {
    double t_us{0.0};
    double core_vx_mean{0.0};
    double plate_vx_mean{0.0};
    double center_vx_mean{0.0};
    double plug_sep_dv{0.0};
    double mid_center_dmg{0.0};
    double rear_center_dmg{0.0};
    double rear_bulge_mm{0.0};
    double total_bulge_mm{0.0};
    double target_failed_pct{0.0};
    int target_failed_count{0};
    int target_total_count{0};
};

// Seeds a realistic 7.62x51 M80 compound projectile matching Core.stl (5.984 g) + Jacket.stl (2.595 g):
//   Object 1: Antimony-Lead Core (rho = 10660 kg/m^3, m ~ 5.98 g, r_max = 3.12 mm)
//   Object 3: CuZn Brass Jacket  (rho = 8530 kg/m^3,  m ~ 2.60 g, r_max = 3.78 mm, 3.8 mm boat-tail)
void seed762BallBullet(MPMSolver3DCUDA& solver, float dx, float nose_x, float vx, float omega_x) {
    const float L_total = 0.0283f;   // 28.3 mm total bullet length (Jacket.stl: -11.10 to +17.26 mm)
    const float L_ogive = 0.0172f;   // 17.2 mm secant ogive nose
    const float L_bt    = 0.0038f;   // 3.8 mm rear boat-tail taper
    const float R_outer = 0.00378f;  // 3.78 mm outer radius (Jacket.stl)
    const float R_bt    = 0.00322f;  // 3.22 mm boat-tail base radius
    const float t_jack  = 0.00066f;  // 0.66 mm jacket wall thickness (r_core = 3.12 mm)
    const float tip_cap = 0.0006f;   // 0.6 mm tip offset ahead of lead core (Core.stl: 16.71 vs 17.26 mm)
    const float tail_x  = nose_x - L_total;
    const float bt_end_x = tail_x + L_bt;
    const float ogive_start_x = nose_x - L_ogive;

    // Ogive circle radius passing through (ogive_start_x, R_outer) with tangent parallel to X, and (nose_x, 0.55 mm meplat)
    const float r_meplat = 0.00055f;
    const float dr = R_outer - r_meplat;
    const float R_arc = (L_ogive * L_ogive + dr * dr) / (2.0f * dr);
    const float yc_arc = R_outer - R_arc;

    auto outerRadiusAt = [&](float x) -> float {
        if (x < tail_x || x > nose_x) return -1.0f;
        if (x < bt_end_x) {
            const float s = (x - tail_x) / L_bt;
            return R_bt + s * (R_outer - R_bt);
        }
        if (x <= ogive_start_x) return R_outer;
        const float dx_o = x - ogive_start_x;
        const float inside = std::max(0.0f, R_arc * R_arc - dx_o * dx_o);
        return std::max(0.0f, yc_arc + std::sqrt(inside));
    };

    // Core & Target use PPC = 8 (dp = dx / 2); Jacket uses PPC = 27 (dp = dx / 3) to resolve 0.66 mm wall
    auto seedPart = [&](int obj_id, int mat_id, float rho, int n_sub, bool is_core) {
        const float dp = dx / static_cast<float>(n_sub);
        const float Vp = dp * dp * dp;
        const float mp = rho * Vp;
        const float lp = 0.5f * dp;

        const int ix_min = static_cast<int>(std::floor(tail_x / dp)) - 1;
        const int ix_max = static_cast<int>(std::ceil(nose_x / dp)) + 1;
        const int ir_max = static_cast<int>(std::ceil(R_outer / dp)) + 1;

        auto& parts = solver.getParticles();
        for (int ix = ix_min; ix <= ix_max; ++ix) {
            const float x = (ix + 0.5f) * dp;
            const float r_out = outerRadiusAt(x);
            if (r_out <= 0.0f) continue;
            const float r_core = (x <= nose_x - tip_cap && x >= tail_x + 0.0005f)
                ? std::max(0.0f, r_out - t_jack)
                : 0.0f;

            for (int iy = -ir_max; iy <= ir_max; ++iy) {
                const float y = (iy + 0.5f) * dp;
                for (int iz = -ir_max; iz <= ir_max; ++iz) {
                    const float z = (iz + 0.5f) * dp;
                    const float r = std::sqrt(y * y + z * z);
                    if (r > r_out) continue;
                    const bool in_core = (r_core > 0.0f && r <= r_core);
                    if (is_core != in_core) continue;

                    MPMParticle3D p{};
                    p.x[0] = x; p.x[1] = y; p.x[2] = z;
                    p.v[0] = vx;
                    p.v[1] = -omega_x * z;
                    p.v[2] =  omega_x * y;
                    p.m = mp;
                    p.V = Vp;
                    p.V0 = Vp;
                    p.lp[0] = lp; p.lp[1] = lp; p.lp[2] = lp;
                    p.object_id = obj_id;
                    p.material_id = mat_id;
                    p.temperature = 293.0f;
                    parts.push_back(p);
                }
            }
        }
    };

    seedPart(1, 0, 10660.0f, 2, true);  // Object 1 (Core)   -> Velocity Field 0
    seedPart(3, 2,  8530.0f, 3, false); // Object 3 (Jacket) -> Velocity Field 2
}

BallisticOutcome run762Impact(bool use_ar550) {
    const float dx = 0.0005f; // 0.50 mm cell size (matches live user configuration)
    const float h_plate = use_ar550 ? 0.00635f : 0.00600f;
    const float r_plate = 0.030f; // 60 mm diameter disk (matches live user Target radius = 0.030 m)
    const float x_front = 0.020f;
    const float x_center = x_front + 0.5f * h_plate;

    MPMSolver3DCUDA solver;
    solver.setSparseGridMode(true);
    solver.initializeGrid(160, 144, 144, dx, dx, dx, -0.015f, -0.036f, -0.036f);
    solver.setTransferScheme(MPMTransferScheme::GIMP);
    solver.setVelocityScheme(MPMVelocityScheme::APIC);
    solver.setFlipBlend(0.95f);
    solver.setTimeScheme(MPMTimeIntegrationScheme::Leapfrog);
    solver.setContactMethod(MPMContactMethod::MultiVelocityBardenhagen);
    solver.setDemContact(false, 0.0f, 0.0f); // Matches live model dem_friction=0, dem_restitution=0
    solver.setInitialContactTie(true);
    solver.setSmoothPlasticStrain(false);
    solver.setCrackSplitting(true);
    solver.setBoundaryConditions(
        MPMBoundaryCondition3D::Transmitting, MPMBoundaryCondition3D::Transmitting,
        MPMBoundaryCondition3D::Transmitting, MPMBoundaryCondition3D::Transmitting,
        MPMBoundaryCondition3D::Transmitting, MPMBoundaryCondition3D::Transmitting);

    // Object 2: Target plate -> Velocity Field 1
    solver.addCylinderObject(
        2, x_center, 0.0f, 0.0f, r_plate, 0.0f, h_plate,
        0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
        7850.0f, 210.0e9f, 0.30f,
        use_ar550 ? 1350.0e6f : 605.0e6f,
        use_ar550 ? 1450.0e6f : 409.0e6f,
        1.15f, 1620.0e6f,
        8, MPMParticleDistribution::Hexagonal, MPMBoundaryFilling::Partial,
        0.0f, 90.0f, 0.0f);
    for (auto& p : solver.getParticles()) {
        if (p.object_id == 2) p.material_id = 1;
    }

    // Seed Object 1 (Core, field 0) and Object 3 (Jacket, field 2) with nose 0.5 mm ahead of target front face
    seed762BallBullet(solver, dx, x_front - 0.0005f, 850.0f, 20000.0f);
    solver.setObjectMaterialMapping({0, 0, 1, 2}, 3);

    auto& mats = solver.getMaterialTables();
    mats.resize(4);

    // Object 1: Antimony-Lead Core (exact live model CoreMaterial)
    mats[1].material_model = MPMMaterialModel::JohnsonCookMieGruneisen;
    mats[1].density = 10660.0f; mats[1].youngs_modulus = 16.0e9f; mats[1].poissons_ratio = 0.42f;
    mats[1].yield_stress = 24.0e6f; mats[1].hardening_modulus = 300.0e6f;
    mats[1].jc_A = 24.0e6f; mats[1].jc_B = 300.0e6f; mats[1].jc_n = 1.0f; mats[1].jc_C = 0.1f; mats[1].jc_m = 1.0f;
    mats[1].jc_d1 = 0.25f; mats[1].jc_d2 = 1.5f; mats[1].jc_d3 = -1.5f; mats[1].jc_d4 = 0.0f; mats[1].jc_d5 = 0.0f;
    mats[1].failure_strain = 1.16f; mats[1].tensile_failure_stress = 36.0e6f;
    mats[1].T_room = 293.0f; mats[1].T_melt = 760.0f; mats[1].Cp = 124.0f;
    mats[1].mg_gamma0 = 2.74f; mats[1].mg_c0 = 2050.0f; mats[1].mg_s = 1.46f;
    mats[1].enable_heterogeneity = true; mats[1].weibull_modulus = 3.0f; mats[1].weibull_scale = 1.0f;
    mats[1].enable_strain_erosion = false;
    mats[1].enable_crack_splitting = 1;
    mats[1].cell_dx = dx;
    mats[1].synchronizePillars();

    // Object 2: Target Plate — AR550 (Tempered 300C / 500 HBW) vs Weldox 500E (Borvik et al. 2009 Table 7)
    mats[2].material_model = MPMMaterialModel::JohnsonCookMieGruneisen;
    mats[2].density = 7850.0f; mats[2].youngs_modulus = 210.0e9f; mats[2].poissons_ratio = 0.30f;
    if (use_ar550) {
        mats[2].yield_stress = 1350.0e6f; mats[2].hardening_modulus = 1450.0e6f;
        mats[2].jc_A = 1350.0e6f; mats[2].jc_B = 840.0e6f; mats[2].jc_n = 0.25f;
        mats[2].jc_C = 0.007f; mats[2].jc_m = 1.0f; mats[2].jc_eps0_dot = 1.0f;
        mats[2].jc_d1 = 0.065f; mats[2].jc_d2 = 2.5f; mats[2].jc_d3 = -2.5f;
        mats[2].jc_d4 = 0.002f; mats[2].jc_d5 = 0.61f;
        mats[2].failure_strain = 1.151f; mats[2].tensile_failure_stress = 1620.0e6f;
        mats[2].cohesive_fracture_energy = 18000.0f;
        mats[2].T_room = 293.0f; mats[2].T_melt = 1773.0f; mats[2].Cp = 470.0f;
        mats[2].enable_heterogeneity = true; mats[2].weibull_modulus = 9.5f; mats[2].weibull_scale = 1.0f;
    } else {
        mats[2].yield_stress = 605.0e6f; mats[2].hardening_modulus = 409.0e6f;
        mats[2].jc_A = 605.0e6f; mats[2].jc_B = 409.0e6f; mats[2].jc_n = 0.50f;
        mats[2].jc_C = 0.0166f; mats[2].jc_m = 1.0f; mats[2].jc_eps0_dot = 5.0e-4f;
        mats[2].jc_d1 = 0.07f; mats[2].jc_d2 = 1.50f; mats[2].jc_d3 = -1.20f;
        mats[2].jc_d4 = -0.012f; mats[2].jc_d5 = 0.0f;
        mats[2].failure_strain = 1.46f; mats[2].tensile_failure_stress = 950.0e6f;
        mats[2].cohesive_fracture_energy = 20000.0f;
        mats[2].T_room = 293.0f; mats[2].T_melt = 1800.0f; mats[2].Cp = 452.0f;
        mats[2].enable_heterogeneity = true; mats[2].weibull_modulus = 10.0f; mats[2].weibull_scale = 1.0f;
    }
    mats[2].mg_gamma0 = 1.81f; mats[2].mg_c0 = 4570.0f; mats[2].mg_s = 1.49f;
    mats[2].enable_strain_erosion = false;
    mats[2].enable_crack_splitting = 1;
    mats[2].cell_dx = dx;
    mats[2].synchronizePillars();

    // Object 3: Brass Jacket (exact live model JacketMaterial)
    mats[3].material_model = MPMMaterialModel::JohnsonCookMieGruneisen;
    mats[3].density = 8530.0f; mats[3].youngs_modulus = 110.0e9f; mats[3].poissons_ratio = 0.37f;
    mats[3].yield_stress = 112.0e6f; mats[3].hardening_modulus = 500.0e6f;
    mats[3].jc_A = 112.0e6f; mats[3].jc_B = 505.0e6f; mats[3].jc_n = 0.42f; mats[3].jc_C = 0.009f; mats[3].jc_m = 1.68f;
    mats[3].jc_d1 = 0.54f; mats[3].jc_d2 = 4.89f; mats[3].jc_d3 = -3.03f; mats[3].jc_d4 = 0.014f; mats[3].jc_d5 = 1.12f;
    mats[3].failure_strain = 2.321f; mats[3].tensile_failure_stress = 315.0e6f;
    mats[3].T_room = 293.0f; mats[3].T_melt = 1189.0f; mats[3].Cp = 377.0f;
    mats[3].mg_gamma0 = 2.04f; mats[3].mg_c0 = 3830.0f; mats[3].mg_s = 1.43f;
    mats[3].enable_heterogeneity = true; mats[3].weibull_modulus = 8.0f; mats[3].weibull_scale = 1.0f;
    mats[3].enable_strain_erosion = false;
    mats[3].enable_crack_splitting = 1;
    mats[3].cell_dx = dx;
    mats[3].synchronizePillars();

    solver.initMaterialHeterogeneity(1);
    solver.initMaterialHeterogeneity(2);
    solver.initMaterialHeterogeneity(3);
    solver.syncToDevice();

    const bool diag = (std::getenv("BLAST_DIAG_762") != nullptr);
    if (diag) {
        double mc = 0, mj = 0, mt = 0;
        for (const auto& p : solver.getParticles()) {
            if (p.object_id == 1) mc += p.m;
            else if (p.object_id == 2) mt += p.m;
            else if (p.object_id == 3) mj += p.m;
        }
        std::printf("  [Masses] Core=%.3f g, Jacket=%.3f g (Bullet=%.3f g), Plate=%.1f g\n",
                    mc * 1e3, mj * 1e3, (mc + mj) * 1e3, mt * 1e3);
    }

    const double t_end = 5.5e-5; // 55 us: full bullet crush/splash (~33 us duration) + plug separation
    double next_diag_t = 5.0e-6;
    while (solver.getSimTime() < t_end) {
        solver.step(0.6f);
        if (diag && solver.getSimTime() >= next_diag_t) {
            solver.syncParticlesToHost();
            int nf = 0, nf_low_ep = 0, nf_mid_ep = 0, nf_hi_ep = 0;
            double ep_f_min = 1e9, ep_f_max = 0, T_f_max = 0, J_f_max = 0, J_i_min = 1e9;
            double x_low_min = 1e9, x_low_max = -1e9, r_low_max = 0;
            double x_mid_min = 1e9, x_mid_max = -1e9, r_mid_max = 0;
            double p_i_min = 1e9, p_i_max = -1e9;
            double r_c_max = 0, x_c_max = -1e9, vx_c_sum = 0; int nc = 0;
            double x_t_max = -1e9, ep_intact_max = 0;
            for (const auto& p : solver.getParticles()) {
                double r = std::sqrt(double(p.x[1])*p.x[1] + double(p.x[2])*p.x[2]);
                if (p.object_id == 1) {
                    if (r > r_c_max) r_c_max = r;
                    if (p.x[0] > x_c_max) x_c_max = p.x[0];
                    vx_c_sum += p.v[0]; ++nc;
                } else if (p.object_id == 2) {
                    if (p.x[0] > x_t_max) x_t_max = p.x[0];
                    double J = (p.V0 > 0) ? (p.V / p.V0) : 1.0;
                    double pr = -(double(p.sigma[0][0]) + p.sigma[1][1] + p.sigma[2][2]) / 3.0;
                    if (p.has_failed || p.damage >= 0.99f) {
                        ++nf;
                        if (p.ep_bar < 0.25f) {
                            ++nf_low_ep;
                            x_low_min = std::min<double>(x_low_min, p.x[0]);
                            x_low_max = std::max<double>(x_low_max, p.x[0]);
                            r_low_max = std::max<double>(r_low_max, r);
                        } else if (p.ep_bar < 1.0f) {
                            ++nf_mid_ep;
                            x_mid_min = std::min<double>(x_mid_min, p.x[0]);
                            x_mid_max = std::max<double>(x_mid_max, p.x[0]);
                            r_mid_max = std::max<double>(r_mid_max, r);
                        } else ++nf_hi_ep;
                        if (p.ep_bar < ep_f_min) ep_f_min = p.ep_bar;
                        if (p.ep_bar > ep_f_max) ep_f_max = p.ep_bar;
                        if (p.temperature > T_f_max) T_f_max = p.temperature;
                        if (J > J_f_max) J_f_max = J;
                    } else {
                        if (p.ep_bar > ep_intact_max) ep_intact_max = p.ep_bar;
                        if (J < J_i_min) J_i_min = J;
                        if (pr < p_i_min) p_i_min = pr;
                        if (pr > p_i_max) p_i_max = pr;
                    }
                }
            }
            if (nf == 0) ep_f_min = 0;
            std::printf("  [t=%4.1f us] Core xmax=%.2fmm rmax=%.2fmm vx=%.0f | Targ xmax=%.2fmm ep_intact_max=%.2f Jmin=%.3f P=[%.2f,%.2f]GPa | Failed=%5d (low:%d x=[%.2f,%.2f] r<=%.2f | mid:%d x=[%.2f,%.2f] r<=%.2f | hi:%d) ep_f=[%.2f,%.2f] Tmax=%.0fK\n",
                        solver.getSimTime()*1e6, x_c_max*1e3, r_c_max*1e3, nc?vx_c_sum/nc:0.0,
                        x_t_max*1e3, ep_intact_max, J_i_min, p_i_min*1e-9, p_i_max*1e-9,
                        nf, nf_low_ep, nf_low_ep?x_low_min*1e3:0, nf_low_ep?x_low_max*1e3:0, r_low_max*1e3,
                        nf_mid_ep, nf_mid_ep?x_mid_min*1e3:0, nf_mid_ep?x_mid_max*1e3:0, r_mid_max*1e3,
                        nf_hi_ep, ep_f_min, ep_f_max, T_f_max);
            // Radial bins: [0..2], [2..4], [4..6], [6..9] mm; sorted by x in each radial bin into Front / Mid / Rear thirds
            for (int rb = 0; rb < 4; ++rb) {
                const double r0 = (rb == 0 ? 0.0 : (rb == 1 ? 2.0e-3 : (rb == 2 ? 4.0e-3 : 6.0e-3)));
                const double r1 = (rb == 0 ? 2.0e-3 : (rb == 1 ? 4.0e-3 : (rb == 2 ? 6.0e-3 : 9.0e-3)));
                std::vector<const MPMParticle3D*> bp;
                for (const auto& p : solver.getParticles()) {
                    if (p.object_id != 2) continue;
                    double r = std::sqrt(double(p.x[1])*p.x[1] + double(p.x[2])*p.x[2]);
                    if (r >= r0 && r < r1) bp.push_back(&p);
                }
                std::sort(bp.begin(), bp.end(), [](const MPMParticle3D* a, const MPMParticle3D* b) { return a->x[0] < b->x[0]; });
                std::printf("    r=[%.0f..%.0fmm] (N=%zu):", r0*1e3, r1*1e3, bp.size());
                for (int tb = 0; tb < 3 && !bp.empty(); ++tb) {
                    size_t i0 = (tb * bp.size()) / 3, i1 = ((tb + 1) * bp.size()) / 3;
                    double sx=0, sv=0, sep=0, sd=0, sp=0, st=0; int nfail=0, cnt=0;
                    for (size_t k = i0; k < i1; ++k) {
                        const auto& p = *bp[k];
                        sx += p.x[0]; sv += p.v[0]; sep += p.ep_bar; sd += p.damage;
                        sp += -(double(p.sigma[0][0]) + p.sigma[1][1] + p.sigma[2][2]) / 3.0;
                        st += p.temperature;
                        if (p.has_failed || p.damage >= 0.99f) ++nfail;
                        ++cnt;
                    }
                    if (cnt > 0) {
                        std::printf(" %s{x=%.1f vx=%.0f ep=%.2f P=%.2fG T=%.0fK D=%.2f F=%d%%}",
                                    tb==0?"Frt":(tb==1?"Mid":"Rer"),
                                    (sx/cnt)*1e3, sv/cnt, sep/cnt, (sp/cnt)*1e-9, st/cnt, sd/cnt, (100*nfail)/cnt);
                    }
                }
                std::printf("\n");
            }
            std::fflush(stdout);
            next_diag_t += 5.0e-6;
            if (std::getenv("BLAST_DIAG_EARLY") != nullptr && solver.getSimTime() >= 2.5e-5) break;
        }
    }
    solver.syncParticlesToHost();

    BallisticOutcome res{};
    res.t_us = solver.getSimTime() * 1.0e6;
    double core_vx_s = 0.0; int n_core = 0;
    double rim_vx_s = 0.0, rim_xmax_s = -1.0e9; int n_rim = 0;
    double shld_xmax = -1.0e9; int n_shld = 0;
    double ctr_vx_s = 0.0, ctr_xmax = -1.0e9; int n_ctr = 0;
    double rear_dmg_s = 0.0, rear_vx_s = 0.0, frt_vx_s = 0.0; int n_rear = 0, n_frt = 0;

    // Collect centerline target particles to inspect rear-third damage & through-thickness plug separation
    struct CtrPart { float x; float dmg; float vx; };
    std::vector<CtrPart> ctr_parts;
    for (const auto& p : solver.getParticles()) {
        if (p.object_id == 1) {
            core_vx_s += p.v[0];
            ++n_core;
        } else if (p.object_id == 2) {
            ++res.target_total_count;
            if (p.has_failed || p.damage >= 0.99f) ++res.target_failed_count;
            const double r = std::sqrt(double(p.x[1]) * p.x[1] + double(p.x[2]) * p.x[2]);
            if (r < 0.0025) {
                ctr_vx_s += p.v[0];
                ++n_ctr;
                if (p.x[0] > ctr_xmax) ctr_xmax = p.x[0];
                ctr_parts.push_back({p.x[0], p.damage, p.v[0]});
            } else if (r >= 0.008 && r <= 0.012) {
                ++n_shld;
                if (p.x[0] > shld_xmax) shld_xmax = p.x[0];
            } else if (r > 0.020 && r < 0.028) {
                rim_vx_s += p.v[0];
                ++n_rim;
                if (p.x[0] > rim_xmax_s) rim_xmax_s = p.x[0];
            }
        }
    }

    double mid_dmg_s = 0.0; int n_mid = 0;
    if (!ctr_parts.empty()) {
        std::sort(ctr_parts.begin(), ctr_parts.end(),
                  [](const CtrPart& a, const CtrPart& b) { return a.x < b.x; });
        const size_t end_frt = ctr_parts.size() / 3;
        const size_t start_rear = (2 * ctr_parts.size()) / 3;
        for (size_t i = 0; i < end_frt; ++i) {
            frt_vx_s += ctr_parts[i].vx;
            ++n_frt;
        }
        for (size_t i = end_frt; i < start_rear; ++i) {
            mid_dmg_s += ctr_parts[i].dmg;
            ++n_mid;
        }
        for (size_t i = start_rear; i < ctr_parts.size(); ++i) {
            rear_dmg_s += ctr_parts[i].dmg;
            rear_vx_s += ctr_parts[i].vx;
            ++n_rear;
        }
    }

    res.core_vx_mean = (n_core > 0) ? (core_vx_s / n_core) : 0.0;
    res.plate_vx_mean = (n_rim > 0) ? (rim_vx_s / n_rim) : 0.0;
    res.center_vx_mean = (n_ctr > 0) ? (ctr_vx_s / n_ctr) : 0.0;
    res.plug_sep_dv = (n_rear > 0 && n_frt > 0) ? (rear_vx_s / n_rear - frt_vx_s / n_frt) : 0.0;
    res.mid_center_dmg = (n_mid > 0) ? (mid_dmg_s / n_mid) : 0.0;
    res.rear_center_dmg = (n_rear > 0) ? (rear_dmg_s / n_rear) : 0.0;
    // Local rear-face bulge height above surrounding impact shoulder (r = 8..12 mm), isolating local
    // back-face bulging/plugging from global (0,1) flexural dishing of the unclamped 60 mm free disk
    res.rear_bulge_mm = (n_ctr > 0 && n_shld > 0) ? ((ctr_xmax - shld_xmax) * 1.0e3) : 0.0;
    res.total_bulge_mm = (n_ctr > 0 && n_rim > 0) ? ((ctr_xmax - rim_xmax_s) * 1.0e3) : 0.0;
    res.target_failed_pct = (res.target_total_count > 0)
        ? (100.0 * static_cast<double>(res.target_failed_count) / res.target_total_count)
        : 0.0;
    return res;
}

} // namespace

int main() {
    std::printf("=== 7.62x51 M80 Ball (850 m/s) vs 6.35 mm AR550 (Defeat) & 6.0 mm Weldox 500E (Perforate) ===\n");

    BallisticOutcome ar = run762Impact(true);
    std::printf("[AR550 6.35mm ] t=%.1f us | core_vx=%6.1f | center_vx=%6.1f | rim_vx=%5.1f | sep_dv=%5.1f m/s | mid_dmg=%.3f | rear_dmg=%.3f | local_bulge=%5.2f | tot_bulge=%5.2f mm | failed=%d (%.2f%%)\n",
                ar.t_us, ar.core_vx_mean, ar.center_vx_mean, ar.plate_vx_mean, ar.plug_sep_dv,
                ar.mid_center_dmg, ar.rear_center_dmg, ar.rear_bulge_mm, ar.total_bulge_mm,
                ar.target_failed_count, ar.target_failed_pct);
    if (std::getenv("BLAST_DIAG_762") != nullptr) return 0;

    BallisticOutcome wx = run762Impact(false);
    std::printf("[Weldox 6.00mm] t=%.1f us | core_vx=%6.1f | center_vx=%6.1f | rim_vx=%5.1f | sep_dv=%5.1f m/s | mid_dmg=%.3f | rear_dmg=%.3f | local_bulge=%5.2f | tot_bulge=%5.2f mm | failed=%d (%.2f%%)\n",
                wx.t_us, wx.core_vx_mean, wx.center_vx_mean, wx.plate_vx_mean, wx.plug_sep_dv,
                wx.mid_center_dmg, wx.rear_center_dmg, wx.rear_bulge_mm, wx.total_bulge_mm,
                wx.target_failed_count, wx.target_failed_pct);

    int failures = 0;
    // AR550 6.35 mm (850 m/s ~ 0.95 * v_bl): arrested/rebounded core, intact mid-ligament, sub-critical rear skin damage,
    // zero through-thickness spall/plug separation (sep_dv <= 15 m/s), and small local bulge (<= 4.0 mm)
    if (ar.core_vx_mean > 35.0 || ar.mid_center_dmg > 0.45 || ar.rear_center_dmg > 0.70 ||
        ar.plug_sep_dv > 15.0 || ar.rear_bulge_mm > 4.0 || (ar.center_vx_mean - ar.plate_vx_mean) > 45.0) {
        std::printf("  [FAIL] 6.35 mm AR550 suffered unphysical plug/perforation (core_vx=%.1f, mid_dmg=%.3f, rear_dmg=%.3f, sep_dv=%.1f, local_bulge=%.2f mm, dv_center=%.1f m/s)!\n",
                    ar.core_vx_mean, ar.mid_center_dmg, ar.rear_center_dmg, ar.plug_sep_dv, ar.rear_bulge_mm, ar.center_vx_mean - ar.plate_vx_mean);
        ++failures;
    }
    // Weldox 500E 6.0 mm (v_bl,exp = 596 m/s) MUST experience clean through-thickness perforation at 850 m/s
    if (wx.core_vx_mean < 400.0 || (wx.center_vx_mean - wx.plate_vx_mean) < 120.0 ||
        wx.mid_center_dmg < 0.85 || wx.total_bulge_mm < 12.0) {
        std::printf("  [FAIL] 6.0 mm Weldox 500E over-resisted 850 m/s 7.62 Ball (core_vx=%.1f, dv_center=%.1f m/s, mid_dmg=%.3f, tot_bulge=%.2f mm)!\n",
                    wx.core_vx_mean, wx.center_vx_mean - wx.plate_vx_mean, wx.mid_center_dmg, wx.total_bulge_mm);
        ++failures;
    }

    if (failures == 0) {
        std::printf("[PASS] 7.62x51 M80 Ball defeated cleanly by 6.35 mm AR550 and perforates 6.0 mm Weldox 500E.\n");
    }

    // =============================================================================================
    // Homogeneous Rear-Face Bulge Smoothness Audit (BlueNoise & Jittered Seeding, Directive 16/17)
    // Reproduces the exact user TargetMaterial (jc_A = 1620 MPa, jc_B = 920 MPa, jc_n = 0.19,
    // enable_heterogeneity = false, smooth_plastic_strain = false, GIMP + APIC) under 850 m/s
    // 7.62x51 M80 impact and verifies that Voronoi-weighted BlueNoise and Jittered seeding
    // produce a smooth axisymmetric rear-face plastic strain bulge free of dendritic ep=0 islands.
    // =============================================================================================
    auto auditHomogeneousBulge = [&](MPMParticleDistribution dist, const char* label) {
        const float dx = 0.0005f;
        const float h_plate = 0.00635f;
        const float r_plate = 0.030f;
        const float x_front = 0.020f;
        const float x_center = x_front + 0.5f * h_plate;

        MPMSolver3DCUDA solver;
        solver.setSparseGridMode(true);
        solver.initializeGrid(160, 144, 144, dx, dx, dx, -0.015f, -0.036f, -0.036f);
        solver.setTransferScheme(MPMTransferScheme::GIMP);
        solver.setVelocityScheme(MPMVelocityScheme::APIC);
        solver.setFlipBlend(0.95f);
        solver.setTimeScheme(MPMTimeIntegrationScheme::Leapfrog);
        solver.setContactMethod(MPMContactMethod::MultiVelocityBardenhagen);
        solver.setDemContact(false, 0.0f, 0.0f);
        solver.setInitialContactTie(true);
        solver.setSmoothPlasticStrain(false);
        solver.setCrackSplitting(true);
        solver.setBoundaryConditions(
            MPMBoundaryCondition3D::Transmitting, MPMBoundaryCondition3D::Transmitting,
            MPMBoundaryCondition3D::Transmitting, MPMBoundaryCondition3D::Transmitting,
            MPMBoundaryCondition3D::Transmitting, MPMBoundaryCondition3D::Transmitting);

        solver.addCylinderObject(
            2, x_center, 0.0f, 0.0f, r_plate, 0.0f, h_plate,
            0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
            7850.0f, 210.0e9f, 0.30f, 1620.0e6f, 1750.0e6f, 0.726f, 1950.0e6f,
            8, dist, MPMBoundaryFilling::Partial,
            0.0f, 90.0f, 0.0f);

        std::vector<float> t_x0, t_r0;
        float x0_max = -1.0e30f;
        for (auto& p : solver.getParticles()) {
            if (p.object_id == 2) {
                p.material_id = 1;
                t_x0.push_back(p.x[0]);
                t_r0.push_back(std::hypot(p.x[1], p.x[2]));
                if (p.x[0] > x0_max) x0_max = p.x[0];
            }
        }

        seed762BallBullet(solver, dx, x_front - 0.0005f, 850.0f, 20000.0f);
        solver.setObjectMaterialMapping({0, 0, 1, 2}, 3);

        auto& mats = solver.getMaterialTables();
        mats.resize(4);
        mats[1].material_model = MPMMaterialModel::JohnsonCookMieGruneisen;
        mats[1].density = 10660.0f; mats[1].youngs_modulus = 16.0e9f; mats[1].poissons_ratio = 0.42f;
        mats[1].yield_stress = 24.0e6f; mats[1].hardening_modulus = 300.0e6f;
        mats[1].jc_A = 24.0e6f; mats[1].jc_B = 300.0e6f; mats[1].jc_n = 1.0f; mats[1].jc_C = 0.1f; mats[1].jc_m = 1.0f;
        mats[1].jc_d1 = 0.25f; mats[1].jc_d2 = 1.5f; mats[1].jc_d3 = -1.5f;
        mats[1].failure_strain = 1.16f; mats[1].tensile_failure_stress = 36.0e6f;
        mats[1].T_room = 293.0f; mats[1].T_melt = 760.0f; mats[1].Cp = 124.0f;
        mats[1].mg_gamma0 = 2.74f; mats[1].mg_c0 = 2050.0f; mats[1].mg_s = 1.46f;
        mats[1].enable_heterogeneity = false;
        mats[1].enable_strain_erosion = false;
        mats[1].enable_crack_splitting = 1;
        mats[1].cell_dx = dx;
        mats[1].synchronizePillars();

        mats[2].material_model = MPMMaterialModel::JohnsonCookMieGruneisen;
        mats[2].density = 7850.0f; mats[2].youngs_modulus = 210.0e9f; mats[2].poissons_ratio = 0.30f;
        mats[2].yield_stress = 1620.0e6f; mats[2].hardening_modulus = 1750.0e6f;
        mats[2].jc_A = 1620.0e6f; mats[2].jc_B = 920.0e6f; mats[2].jc_n = 0.19f;
        mats[2].jc_C = 0.005f; mats[2].jc_m = 1.0f; mats[2].jc_eps0_dot = 1.0f;
        mats[2].jc_d1 = 0.03f; mats[2].jc_d2 = 1.45f; mats[2].jc_d3 = -2.2f;
        mats[2].jc_d4 = 0.002f; mats[2].jc_d5 = 0.61f;
        mats[2].failure_strain = 0.726f; mats[2].tensile_failure_stress = 1950.0e6f;
        mats[2].cohesive_fracture_energy = 18000.0f;
        mats[2].T_room = 293.0f; mats[2].T_melt = 1773.0f; mats[2].Cp = 470.0f;
        mats[2].mg_gamma0 = 1.81f; mats[2].mg_c0 = 4570.0f; mats[2].mg_s = 1.49f;
        mats[2].enable_heterogeneity = false;
        mats[2].enable_strain_erosion = false;
        mats[2].enable_crack_splitting = 1;
        mats[2].cell_dx = dx;
        mats[2].synchronizePillars();

        mats[3].material_model = MPMMaterialModel::JohnsonCookMieGruneisen;
        mats[3].density = 8530.0f; mats[3].youngs_modulus = 110.0e9f; mats[3].poissons_ratio = 0.37f;
        mats[3].yield_stress = 112.0e6f; mats[3].hardening_modulus = 500.0e6f;
        mats[3].jc_A = 112.0e6f; mats[3].jc_B = 505.0e6f; mats[3].jc_n = 0.42f; mats[3].jc_C = 0.009f; mats[3].jc_m = 1.68f;
        mats[3].jc_d1 = 0.54f; mats[3].jc_d2 = 4.89f; mats[3].jc_d3 = -3.03f; mats[3].jc_d4 = 0.014f; mats[3].jc_d5 = 1.12f;
        mats[3].failure_strain = 2.321f; mats[3].tensile_failure_stress = 315.0e6f;
        mats[3].T_room = 293.0f; mats[3].T_melt = 1189.0f; mats[3].Cp = 377.0f;
        mats[3].mg_gamma0 = 2.04f; mats[3].mg_c0 = 3830.0f; mats[3].mg_s = 1.43f;
        mats[3].enable_heterogeneity = false;
        mats[3].enable_strain_erosion = false;
        mats[3].enable_crack_splitting = 1;
        mats[3].cell_dx = dx;
        mats[3].synchronizePillars();

        solver.syncToDevice();
        while (solver.getSimTime() < 5.5e-5) {
            solver.step(0.6f);
        }
        solver.syncParticlesToHost();

        const auto& pts = solver.getParticles();
        // Detrend radial decay across 1.0 mm annular sub-rings in r0 in [6, 12] mm on rear 1-cell skin
        // and measure azimuthal CV and p10/median ratio
        double res_sq = 0.0, mean_sq = 0.0;
        int n_ann = 0;
        std::vector<double> ring_p10_med;
        for (int rb = 6; rb < 12; ++rb) {
            const float r_lo = rb * 1.0e-3f;
            const float r_hi = (rb + 1) * 1.0e-3f;
            std::vector<double> vals;
            size_t ti = 0;
            for (const auto& p : pts) {
                if (p.object_id != 2) continue;
                if (ti < t_x0.size() && t_x0[ti] >= x0_max - dx && t_r0[ti] >= r_lo && t_r0[ti] < r_hi) {
                    vals.push_back(p.ep_bar);
                }
                ++ti;
            }
            if (vals.size() < 16) continue;
            double mn = 0.0;
            for (double v : vals) mn += v;
            mn /= vals.size();
            for (double v : vals) {
                res_sq += (v - mn) * (v - mn);
                mean_sq += mn * mn;
                ++n_ann;
            }
            std::sort(vals.begin(), vals.end());
            double p10 = vals[vals.size() / 10];
            double med = vals[vals.size() / 2];
            if (med > 0.015) ring_p10_med.push_back(p10 / med);
        }
        const double cv_theta = (mean_sq > 1.0e-12) ? std::sqrt(res_sq / mean_sq) : 1.0;
        double min_p10_med = 1.0;
        for (double r : ring_p10_med) min_p10_med = std::min(min_p10_med, r);
        std::printf("[RearBulgeSmooth %-9s] n_rear=%d | azimuthal_ep_CV=%.3f | min(p10/med)=%.3f\n",
                    label, n_ann, cv_theta, min_p10_med);
        if (cv_theta > 0.32 || min_p10_med < 0.55) {
            std::printf("  [FAIL] %s rear-face bulge showed excessive dendritic strain localization (CV=%.3f, p10/med=%.3f)!\n",
                        label, cv_theta, min_p10_med);
            ++failures;
        }
    };

    auditHomogeneousBulge(MPMParticleDistribution::BlueNoise, "BlueNoise");
    auditHomogeneousBulge(MPMParticleDistribution::Jittered,  "Jittered");

    return (failures == 0) ? 0 : 1;
}

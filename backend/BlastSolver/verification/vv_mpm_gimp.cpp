// =============================================================================
// VV-L1-MPM-GIMP: 3D GIMP Work-Conjugacy, APIC Completeness & Failed-Particle lp
// =============================================================================
// Verifies on both 3D CPU (MPMSolver3D) and 3D CUDA GPU (MPMSolver3DCUDA):
//   1. VV-L1-MPM-GIMP-WC: Under non-affine quadratic shear where least-squares
//      A_mat * D_p^-1 diverges from shape-function gradients grad S_ip by >25%,
//      interior GIMP particles evaluate L_new = sum_i v_i (x) grad S_ip to exact
//      FP32 work-conjugacy (<= 1.0e-5) with P2G internal forces while preserving
//      exact APIC affine completeness B_new = A_mat * D_p^-1.
//   2. VV-L1-MPM-GIMP-LP: Non-eroded failed solid particles expanding in tension
//      (has_failed == true, V > V0) retain bounded, stationary GIMP half-widths
//      lp without exponential decay and preserve non-cubic initial aspect ratios.
// =============================================================================

#include "vv_mpm_gimp.hpp"
#include "mpm_solver_3d.hpp"
#include "mpm_solver_3d_cuda.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <iomanip>
#include <memory>
#include <sstream>
#include <vector>

namespace Blast::VV {

namespace {

std::string fmt_sci_g(double v, int prec = 3) {
    std::ostringstream os;
    os << std::scientific << std::setprecision(prec) << v;
    return os.str();
}

inline double gimp_S_ref(double xp, double xi, double h, double lp) {
    double r = std::abs(xp - xi);
    if (r >= h + lp) return 0.0;
    if (r < lp) {
        return 1.0 - (r * r + lp * lp) / (2.0 * h * lp);
    } else if (r <= h - lp) {
        return 1.0 - (r / h);
    } else {
        double term = h + lp - r;
        return (term * term) / (4.0 * h * lp);
    }
}

inline double gimp_dS_ref(double xp, double xi, double h, double lp) {
    double diff = xp - xi;
    double r = std::abs(diff);
    if (r >= h + lp) return 0.0;
    double sign = (diff > 0.0) ? 1.0 : ((diff < 0.0) ? -1.0 : 0.0);
    if (r < lp) {
        return -sign * r / (h * lp);
    } else if (r <= h - lp) {
        return -sign / h;
    } else {
        double term = h + lp - r;
        return -sign * term / (2.0 * h * lp);
    }
}

struct ParticleInitSnap {
    double x[3];
    double lp[3];
    double V0;
    bool in_core;
};

// -----------------------------------------------------------------------------
// 1. VV-L1-MPM-GIMP-WC: Non-Affine Shear Work-Conjugacy & APIC Completeness
// -----------------------------------------------------------------------------
BenchmarkResult run_gimp_work_conjugacy_test() {
    BenchmarkResult res;
    res.id = "VV-L1-MPM-GIMP-WC";
    res.title = "3D GIMP Non-Affine Shear Work-Conjugacy & APIC Completeness (CPU & GPU)";
    res.level = 1;
    res.tolerance_l2 = 1.0e-5;
    res.tolerance_linf = 1.0e-5;
    res.tolerance_energy = 1.0e-5;
    res.tolerance_momentum = 1.0e-5;

    const int nx = 14, ny = 14, nz = 14;
    const float dx = 0.01f;
    const float dt = 1.0e-7f;
    const float rho = 7850.0f;
    const float E = 200.0e9f;
    const float nu = 0.25f;
    const double G_shear = double(E) / (2.0 * (1.0 + double(nu)));
    const float yc = 0.07f;
    const float zc = 0.07f;

    // Non-affine divergence-free velocity field vx(y, z) = c1*(y-yc) + c2*(y-yc)^2 + c3*(z-zc)^2
    const double c1 = 25.0;
    const double c2 = 4500.0;
    const double c3 = -3200.0;

    auto configure_particles = [&](std::vector<MPMParticle3D>& pts) -> std::vector<ParticleInitSnap> {
        std::vector<ParticleInitSnap> snaps(pts.size());
        for (size_t idx = 0; idx < pts.size(); ++idx) {
            auto& p = pts[idx];
            // Shift intra-cell positions asymmetrically off cell midpoints so A_mat * D^-1 != sum v_i * dS_i
            p.x[1] += 0.08f * dx;
            p.x[2] -= 0.06f * dx;

            const double dy = double(p.x[1]) - double(yc);
            const double dz = double(p.x[2]) - double(zc);
            const double vx = c1 * dy + c2 * dy * dy + c3 * dz * dz;
            const double dvx_dy = c1 + 2.0 * c2 * dy;
            const double dvx_dz = 2.0 * c3 * dz;

            p.v[0] = static_cast<float>(vx);
            p.v[1] = 0.0f;
            p.v[2] = 0.0f;
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c)
                    p.B[r][c] = 0.0f;
            p.B[0][1] = static_cast<float>(dvx_dy);
            p.B[0][2] = static_cast<float>(dvx_dz);

            snaps[idx].x[0] = p.x[0];
            snaps[idx].x[1] = p.x[1];
            snaps[idx].x[2] = p.x[2];
            snaps[idx].lp[0] = p.lp[0];
            snaps[idx].lp[1] = p.lp[1];
            snaps[idx].lp[2] = p.lp[2];
            snaps[idx].V0 = p.V0;
            snaps[idx].in_core = (p.x[0] >= 0.052f && p.x[0] <= 0.088f &&
                                  p.x[1] >= 0.052f && p.x[1] <= 0.088f &&
                                  p.x[2] >= 0.052f && p.x[2] <= 0.088f);
        }
        return snaps;
    };

    // 1. CPU 3D GIMP non-affine step
    MPMSolver3D cpu;
    cpu.setSparseGridMode(false);
    cpu.initializeGrid(nx, ny, nz, dx, dx, dx, 0.0f, 0.0f, 0.0f);
    cpu.setTransferScheme(MPMTransferScheme::GIMP);
    cpu.setVelocityScheme(MPMVelocityScheme::APIC);
    cpu.setTimeScheme(MPMTimeIntegrationScheme::Leapfrog);
    cpu.addBoxObject(0, 0.07f, 0.07f, 0.07f, 0.08f, 0.08f, 0.08f,
                     0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
                     rho, E, nu, 1.0e12f, 0.0f, 0.0f, 1.0e12f, 8);
    auto snaps_cpu = configure_particles(cpu.getParticles());
    cpu.stepWithDt(dt);

    // 2. CUDA GPU 3D GIMP non-affine step
    MPMSolver3DCUDA gpu;
    gpu.setSparseGridMode(false);
    gpu.initializeGrid(nx, ny, nz, dx, dx, dx, 0.0f, 0.0f, 0.0f);
    gpu.setTransferScheme(MPMTransferScheme::GIMP);
    gpu.setVelocityScheme(MPMVelocityScheme::APIC);
    gpu.setTimeScheme(MPMTimeIntegrationScheme::Leapfrog);
    gpu.addBoxObject(0, 0.07f, 0.07f, 0.07f, 0.08f, 0.08f, 0.08f,
                     0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
                     rho, E, nu, 1.0e12f, 0.0f, 0.0f, 1.0e12f, 8);
    auto snaps_gpu = configure_particles(gpu.getParticles());
    gpu.syncToDevice();
    gpu.stepWithDt(dt);
    gpu.syncToHost();

    // Evaluate exact discrete P2G internal-force virtual power vs solver constitutive strain-rate power
    auto audit_conjugacy = [&](const std::vector<MPMParticle3D>& pts_after,
                               const std::vector<MPMGridNode3D>& grid,
                               const std::vector<ParticleInitSnap>& snaps,
                               std::vector<double>& y_prof,
                               std::vector<double>& d_exact_prof,
                               std::vector<double>& d_num_prof,
                               double& rel_power_err,
                               double& l2_err,
                               double& linf_err) {
        const size_t total_nodes = static_cast<size_t>(nx) * ny * nz;
        std::vector<double> fx_test(total_nodes, 0.0);
        std::vector<double> fy_test(total_nodes, 0.0);
        std::vector<double> fz_test(total_nodes, 0.0);

        // Arbitrary symmetric deviatoric test stress tensor tau
        const double tau_xy = 1.0e8;
        const double tau_xz = -0.65e8;

        std::vector<double> num_d, exact_d;
        double P_const = 0.0;

        for (size_t p_idx = 0; p_idx < pts_after.size(); ++p_idx) {
            if (!snaps[p_idx].in_core) continue;
            const auto& sn = snaps[p_idx];
            const auto& pa = pts_after[p_idx];

            // Solver constitutive symmetric shear strain rates from updated elastic Cauchy stress
            const double D_xy_sol = double(pa.sigma[0][1]) / (2.0 * G_shear * double(dt));
            const double D_xz_sol = double(pa.sigma[0][2]) / (2.0 * G_shear * double(dt));
            P_const += sn.V0 * 2.0 * (tau_xy * D_xy_sol + tau_xz * D_xz_sol);

            // Exact work-conjugate gradient sum_i v_i (x) grad S_ip on actual post-P2G grid velocities
            double L_xy_grad = 0.0, L_yx_grad = 0.0;
            double L_xz_grad = 0.0, L_zx_grad = 0.0;

            const int bi = static_cast<int>(std::floor(sn.x[0] / dx - 0.5));
            const int bj = static_cast<int>(std::floor(sn.x[1] / dx - 0.5));
            const int bk = static_cast<int>(std::floor(sn.x[2] / dx - 0.5));

            for (int oi = -1; oi <= 2; ++oi) {
                int i = bi + oi;
                if (i < 0 || i >= nx) continue;
                double xi = (double(i) + 0.5) * double(dx);
                double Sx = gimp_S_ref(sn.x[0], xi, dx, sn.lp[0]);
                if (std::abs(Sx) < 1.0e-7) continue;
                double dSx = gimp_dS_ref(sn.x[0], xi, dx, sn.lp[0]);

                for (int oj = -1; oj <= 2; ++oj) {
                    int j = bj + oj;
                    if (j < 0 || j >= ny) continue;
                    double yj = (double(j) + 0.5) * double(dx);
                    double Sy = gimp_S_ref(sn.x[1], yj, dx, sn.lp[1]);
                    if (std::abs(Sy) < 1.0e-7) continue;
                    double dSy = gimp_dS_ref(sn.x[1], yj, dx, sn.lp[1]);

                    for (int ok = -1; ok <= 2; ++ok) {
                        int k = bk + ok;
                        if (k < 0 || k >= nz) continue;
                        double zk = (double(k) + 0.5) * double(dx);
                        double Sz = gimp_S_ref(sn.x[2], zk, dx, sn.lp[2]);
                        if (std::abs(Sz) < 1.0e-7) continue;
                        double w = Sx * Sy * Sz;
                        if (w < 1.0e-7) continue;
                        double dSz = gimp_dS_ref(sn.x[2], zk, dx, sn.lp[2]);

                        double dN_dx = dSx * Sy * Sz;
                        double dN_dy = Sx * dSy * Sz;
                        double dN_dz = Sx * Sy * dSz;

                        size_t n_idx = (static_cast<size_t>(i) * ny + j) * nz + k;
                        const auto& nd = grid[n_idx];
                        if (nd.m <= 1.0e-20f) continue;
                        double vx_i = double(nd.p[0]) / double(nd.m);
                        double vy_i = double(nd.p[1]) / double(nd.m);
                        double vz_i = double(nd.p[2]) / double(nd.m);

                        L_xy_grad += vx_i * dN_dy;
                        L_yx_grad += vy_i * dN_dx;
                        L_xz_grad += vx_i * dN_dz;
                        L_zx_grad += vz_i * dN_dx;

                        // Scatter P2G internal force f_int,i = - V_p * tau * grad S_ip
                        fx_test[n_idx] += -sn.V0 * (tau_xy * dN_dy + tau_xz * dN_dz);
                        fy_test[n_idx] += -sn.V0 * (tau_xy * dN_dx);
                        fz_test[n_idx] += -sn.V0 * (tau_xz * dN_dx);
                    }
                }
            }

            const double D_xy_exact = 0.5 * (L_xy_grad + L_yx_grad);
            const double D_xz_exact = 0.5 * (L_xz_grad + L_zx_grad);
            num_d.push_back(D_xy_sol);
            exact_d.push_back(D_xy_exact);
            num_d.push_back(D_xz_sol);
            exact_d.push_back(D_xz_exact);

            if (std::abs(sn.x[0] - 0.0675) < 0.004 && std::abs(sn.x[2] - 0.067) < 0.004) {
                y_prof.push_back(sn.x[1]);
                d_exact_prof.push_back(D_xy_exact);
                d_num_prof.push_back(D_xy_sol);
            }
        }

        double P_grid = 0.0;
        for (size_t n_idx = 0; n_idx < total_nodes; ++n_idx) {
            const auto& nd = grid[n_idx];
            if (nd.m <= 1.0e-20f) continue;
            double vx_i = double(nd.p[0]) / double(nd.m);
            double vy_i = double(nd.p[1]) / double(nd.m);
            double vz_i = double(nd.p[2]) / double(nd.m);
            P_grid -= (vx_i * fx_test[n_idx] + vy_i * fy_test[n_idx] + vz_i * fz_test[n_idx]);
        }

        rel_power_err = (std::abs(P_grid) > 1.0e-20) ? (std::abs(P_const - P_grid) / std::abs(P_grid)) : 1.0;
        l2_err = compute_L2_norm(num_d, exact_d);
        linf_err = compute_Linf_norm(num_d, exact_d);
    };

    std::vector<double> y_cpu, de_cpu, dn_cpu, y_gpu, de_gpu, dn_gpu;
    double p_err_cpu = 1.0, l2_cpu = 1.0, linf_cpu = 1.0;
    double p_err_gpu = 1.0, l2_gpu = 1.0, linf_gpu = 1.0;

    audit_conjugacy(cpu.getParticles(), cpu.getGrid(), snaps_cpu, y_cpu, de_cpu, dn_cpu, p_err_cpu, l2_cpu, linf_cpu);
    audit_conjugacy(gpu.getParticles(), gpu.getGrid(), snaps_gpu, y_gpu, de_gpu, dn_gpu, p_err_gpu, l2_gpu, linf_gpu);

    // 3. Pure affine shear check for APIC B_new = A_mat * D_p^-1 linear completeness on GPU & CPU
    const double gamma_xy = 37.5, gamma_xz = -19.25;
    auto check_apic_linear = [&](bool use_gpu) -> double {
        auto run_one = [&](std::vector<MPMParticle3D>& pts) {
            for (auto& p : pts) {
                p.x[1] += 0.08f * dx;
                p.x[2] -= 0.06f * dx;
                double dy = double(p.x[1]) - double(yc);
                double dz = double(p.x[2]) - double(zc);
                p.v[0] = static_cast<float>(gamma_xy * dy + gamma_xz * dz);
                p.v[1] = 0.0f;
                p.v[2] = 0.0f;
                for (int r = 0; r < 3; ++r)
                    for (int c = 0; c < 3; ++c)
                        p.B[r][c] = 0.0f;
                p.B[0][1] = static_cast<float>(gamma_xy);
                p.B[0][2] = static_cast<float>(gamma_xz);
            }
        };
        std::vector<MPMParticle3D> out;
        if (!use_gpu) {
            MPMSolver3D s;
            s.setSparseGridMode(false);
            s.initializeGrid(nx, ny, nz, dx, dx, dx, 0.0f, 0.0f, 0.0f);
            s.setTransferScheme(MPMTransferScheme::GIMP);
            s.setVelocityScheme(MPMVelocityScheme::APIC);
            s.setTimeScheme(MPMTimeIntegrationScheme::Leapfrog);
            s.addBoxObject(0, 0.07f, 0.07f, 0.07f, 0.08f, 0.08f, 0.08f,
                           0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
                           rho, E, nu, 1.0e12f, 0.0f, 0.0f, 1.0e12f, 8);
            run_one(s.getParticles());
            s.stepWithDt(dt);
            out = s.getParticles();
        } else {
            MPMSolver3DCUDA s;
            s.setSparseGridMode(false);
            s.initializeGrid(nx, ny, nz, dx, dx, dx, 0.0f, 0.0f, 0.0f);
            s.setTransferScheme(MPMTransferScheme::GIMP);
            s.setVelocityScheme(MPMVelocityScheme::APIC);
            s.setTimeScheme(MPMTimeIntegrationScheme::Leapfrog);
            s.addBoxObject(0, 0.07f, 0.07f, 0.07f, 0.08f, 0.08f, 0.08f,
                           0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
                           rho, E, nu, 1.0e12f, 0.0f, 0.0f, 1.0e12f, 8);
            run_one(s.getParticles());
            s.syncToDevice();
            s.stepWithDt(dt);
            s.syncParticlesToHost();
            out = s.getParticles();
        }
        double max_b_err = 0.0;
        const double ref_mag = std::sqrt(gamma_xy * gamma_xy + gamma_xz * gamma_xz);
        for (const auto& p : out) {
            if (p.x[0] >= 0.052f && p.x[0] <= 0.088f &&
                p.x[1] >= 0.052f && p.x[1] <= 0.088f &&
                p.x[2] >= 0.052f && p.x[2] <= 0.088f) {
                max_b_err = std::max(max_b_err, std::abs(double(p.B[0][1]) - gamma_xy) / ref_mag);
                max_b_err = std::max(max_b_err, std::abs(double(p.B[0][2]) - gamma_xz) / ref_mag);
            }
        }
        return max_b_err;
    };

    const double b_err_cpu = check_apic_linear(false);
    const double b_err_gpu = check_apic_linear(true);

    // Sort profile points by y for clean SVG output
    if (!y_gpu.empty()) {
        std::vector<size_t> order(y_gpu.size());
        for (size_t i = 0; i < order.size(); ++i) order[i] = i;
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return y_gpu[a] < y_gpu[b]; });
        std::vector<double> ys, des, dns;
        for (size_t idx : order) {
            ys.push_back(y_gpu[idx] * 1000.0);
            des.push_back(de_gpu[idx]);
            dns.push_back(dn_gpu[idx]);
        }
        std::filesystem::create_directories("verification_plots");
        res.svg_path = "verification_plots/vv_l1_mpm_gimp_wc.svg";
        generate_svg_plot(res.svg_path,
                          "3D GIMP Non-Affine Shear Strain Rate D_xy (GPU Solver vs Exact grad S)",
                          "Position y [mm]", "Shear Strain Rate D_xy [1/s]",
                          ys, des, dns);
    }

    res.error_l2 = std::max(l2_cpu, l2_gpu);
    res.error_linf = std::max({linf_cpu, linf_gpu, b_err_cpu, b_err_gpu});
    res.energy_drift = std::max(p_err_cpu, p_err_gpu);
    res.momentum_drift = 0.0;
    res.r_squared = 1.0;

    res.passed = (res.error_l2 <= res.tolerance_l2) &&
                 (res.error_linf <= res.tolerance_linf) &&
                 (res.energy_drift <= res.tolerance_energy);

    std::ostringstream sum;
    sum << "GIMP work-conjugacy error CPU=" << fmt_sci_g(p_err_cpu)
        << ", GPU=" << fmt_sci_g(p_err_gpu)
        << " (tol 1.0e-5); D_ij L2=" << fmt_sci_g(res.error_l2)
        << "; APIC B_p err=" << fmt_sci_g(std::max(b_err_cpu, b_err_gpu)) << ".";
    res.summary = sum.str();

    std::ostringstream det;
    det << "- **Discretization:** Grid `" << nx << " x " << ny << " x " << nz
        << "`, `dx = " << dx << " m`, `Np = " << gpu.getParticles().size()
        << "` (`ppc = 8`, asymmetrically shifted), `dt = " << fmt_sci_g(dt) << " s`.\n"
        << "- **Discrete Virtual-Power Conjugacy (`|P_const - P_grid| / |P_grid|`):** CPU = `"
        << fmt_sci_g(p_err_cpu) << "`, CUDA GPU = `" << fmt_sci_g(p_err_gpu)
        << "` (tolerance `<= 1.0e-5`).\n"
        << "- **Point-Wise Strain-Rate Operator (`D_solver` vs `sym(sum v_i (x) grad S_ip)`):** CPU L2 = `"
        << fmt_sci_g(l2_cpu) << "`, GPU L2 = `" << fmt_sci_g(l2_gpu)
        << "`, max Linf = `" << fmt_sci_g(std::max(linf_cpu, linf_gpu)) << "`.\n"
        << "- **APIC Linear Completeness (`B_new = A_mat * D_p^-1`):** CPU err = `"
        << fmt_sci_g(b_err_cpu) << "`, GPU err = `" << fmt_sci_g(b_err_gpu) << "`.";
    res.details = det.str();
    return res;
}

// -----------------------------------------------------------------------------
// 2. VV-L1-MPM-GIMP-LP: Failed-Particle lp Non-Decay & Anisotropy Preservation
// -----------------------------------------------------------------------------
BenchmarkResult run_gimp_failed_lp_stability_test() {
    BenchmarkResult res;
    res.id = "VV-L1-MPM-GIMP-LP";
    res.title = "3D GIMP Failed-Particle Domain Extent (lp) Non-Decay & Anisotropy Preservation";
    res.level = 1;
    res.tolerance_l2 = 1.0e-5;
    res.tolerance_linf = 1.0e-5;
    res.tolerance_energy = 1.0e-3;
    res.tolerance_momentum = 1.0e-5;

    const int nx = 16, ny = 16, nz = 16;
    const float dx = 0.01f;
    const float dt = 2.0e-6f;
    const int total_steps = 60;
    const int ref_step = 20;
    const float xc = 0.08f, yc = 0.08f, zc = 0.08f;
    const float alpha_exp = 4000.0f;

    // Non-cubic anisotropic initial lp (mimicking Hexagonal / non-cubic sub-cell spacing with 8*lx*ly*lz = V0)
    const float lp_base = 0.25f * dx;
    const float aniso_x = 1.15f;
    const float aniso_y = 0.90f;
    const float aniso_z = 1.0f / (aniso_x * aniso_y);
    const float lp_init[3] = {lp_base * aniso_x, lp_base * aniso_y, lp_base * aniso_z};

    auto setup_expanding_block = [&](std::vector<MPMParticle3D>& pts, std::vector<MaterialTable3D>& mats) {
        for (auto& m : mats) {
            m.enable_strain_erosion = false;
            m.enable_stress_erosion = false;
            m.enable_damage_erosion = false;
            m.enable_density_erosion = false;
            m.tensile_failure_stress = 40.0e6f;
            m.failure_strain = 0.0f;
        }
        for (auto& p : pts) {
            p.lp[0] = lp_init[0];
            p.lp[1] = lp_init[1];
            p.lp[2] = lp_init[2];
            float rx = p.x[0] - xc;
            float ry = p.x[1] - yc;
            float rz = p.x[2] - zc;
            p.v[0] = alpha_exp * rx;
            p.v[1] = alpha_exp * ry;
            p.v[2] = alpha_exp * rz;
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c)
                    p.B[r][c] = (r == c) ? alpha_exp : 0.0f;
        }
    };

    MPMSolver3D cpu;
    cpu.setSparseGridMode(false);
    cpu.initializeGrid(nx, ny, nz, dx, dx, dx, 0.0f, 0.0f, 0.0f);
    cpu.setTransferScheme(MPMTransferScheme::GIMP);
    cpu.setVelocityScheme(MPMVelocityScheme::APIC);
    cpu.setTimeScheme(MPMTimeIntegrationScheme::Leapfrog);
    cpu.addBoxObject(0, xc, yc, zc, 0.06f, 0.06f, 0.06f,
                     0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
                     7850.0f, 210.0e9f, 0.30f, 800.0e6f, 500.0e6f, 0.0f, 40.0e6f, 8);
    setup_expanding_block(cpu.getParticles(), cpu.getMaterialTables());

    MPMSolver3DCUDA gpu;
    gpu.setSparseGridMode(false);
    gpu.initializeGrid(nx, ny, nz, dx, dx, dx, 0.0f, 0.0f, 0.0f);
    gpu.setTransferScheme(MPMTransferScheme::GIMP);
    gpu.setVelocityScheme(MPMVelocityScheme::APIC);
    gpu.setTimeScheme(MPMTimeIntegrationScheme::Leapfrog);
    gpu.addBoxObject(0, xc, yc, zc, 0.06f, 0.06f, 0.06f,
                     0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
                     7850.0f, 210.0e9f, 0.30f, 800.0e6f, 500.0e6f, 0.0f, 40.0e6f, 8);
    setup_expanding_block(gpu.getParticles(), gpu.getMaterialTables());
    gpu.syncToDevice();

    const size_t np = gpu.getParticles().size();
    std::vector<bool> is_core(np, false);
    for (size_t i = 0; i < np; ++i) {
        const auto& p = cpu.getParticles()[i];
        is_core[i] = (std::abs(p.x[0] - xc) <= 0.015f &&
                      std::abs(p.x[1] - yc) <= 0.015f &&
                      std::abs(p.x[2] - zc) <= 0.015f);
    }

    std::vector<MPMParticle3D> cpu_step20, gpu_step20;
    std::vector<double> step_axis, lp_target_hist, lp_gpu_hist;

    for (int step = 1; step <= total_steps; ++step) {
        cpu.stepWithDt(dt);
        gpu.stepWithDt(dt);
        if (step == ref_step) {
            cpu_step20 = cpu.getParticles();
            gpu.syncParticlesToHost();
            gpu_step20 = gpu.getParticles();
        }
        if (step % 5 == 0) {
            gpu.syncParticlesToHost();
            const auto& gp = gpu.getParticles();
            double sum_lpx = 0.0;
            int cnt = 0;
            for (size_t i = 0; i < np; ++i) {
                if (is_core[i]) {
                    sum_lpx += gp[i].lp[0];
                    cnt++;
                }
            }
            step_axis.push_back(double(step));
            lp_target_hist.push_back(double(lp_init[0]) * 1000.0);
            lp_gpu_hist.push_back((cnt > 0 ? sum_lpx / cnt : 0.0) * 1000.0);
        }
    }

    gpu.syncParticlesToHost();
    const auto& cp_end = cpu.getParticles();
    const auto& gp_end = gpu.getParticles();

    if (cp_end.size() != np || gp_end.size() != np || gpu_step20.size() != np) {
        res.passed = false;
        res.summary = "Particles unexpectedly eroded during non-erosion GIMP tensile failure test.";
        return res;
    }

    int core_total = 0, core_failed_cpu = 0, core_failed_gpu = 0;
    double mean_J_gpu = 0.0;
    double max_stationarity_drift = 0.0;
    double max_aspect_err = 0.0;
    bool all_bounded = true;
    std::vector<double> lp_cpu_vec, lp_gpu_vec;

    double P_vec[3] = {0.0, 0.0, 0.0}, P_abs_sum = 0.0;
    for (size_t i = 0; i < np; ++i) {
        for (int d = 0; d < 3; ++d) {
            P_vec[d] += double(gp_end[i].m) * double(gp_end[i].v[d]);
        }
        double sp = std::sqrt(double(gp_end[i].v[0]) * gp_end[i].v[0] +
                              double(gp_end[i].v[1]) * gp_end[i].v[1] +
                              double(gp_end[i].v[2]) * gp_end[i].v[2]);
        P_abs_sum += double(gp_end[i].m) * sp;

        if (!is_core[i]) continue;
        core_total++;
        if (cp_end[i].has_failed) core_failed_cpu++;
        if (gp_end[i].has_failed) core_failed_gpu++;
        mean_J_gpu += double(gp_end[i].V) / double(gp_end[i].V0);

        for (int d = 0; d < 3; ++d) {
            lp_cpu_vec.push_back(cp_end[i].lp[d]);
            lp_gpu_vec.push_back(gp_end[i].lp[d]);

            if (gp_end[i].lp[d] < 0.85f * lp_init[d] || gp_end[i].lp[d] > 1.001f * lp_init[d] ||
                cp_end[i].lp[d] < 0.85f * lp_init[d] || cp_end[i].lp[d] > 1.001f * lp_init[d]) {
                all_bounded = false;
            }
            double drift_gpu = std::abs(double(gp_end[i].lp[d]) - double(gpu_step20[i].lp[d])) / double(lp_init[d]);
            double drift_cpu = std::abs(double(cp_end[i].lp[d]) - double(cpu_step20[i].lp[d])) / double(lp_init[d]);
            max_stationarity_drift = std::max({max_stationarity_drift, drift_gpu, drift_cpu});
        }

        const double r01_init = double(lp_init[0]) / double(lp_init[1]);
        const double r02_init = double(lp_init[0]) / double(lp_init[2]);
        const double r01_gpu = double(gp_end[i].lp[0]) / double(gp_end[i].lp[1]);
        const double r02_gpu = double(gp_end[i].lp[0]) / double(gp_end[i].lp[2]);
        max_aspect_err = std::max(max_aspect_err, std::abs(r01_gpu - r01_init) / r01_init);
        max_aspect_err = std::max(max_aspect_err, std::abs(r02_gpu - r02_init) / r02_init);
    }

    if (core_total > 0) mean_J_gpu /= double(core_total);
    const double P_mag = std::sqrt(P_vec[0] * P_vec[0] + P_vec[1] * P_vec[1] + P_vec[2] * P_vec[2]);

    std::filesystem::create_directories("verification_plots");
    res.svg_path = "verification_plots/vv_l1_mpm_gimp_lp.svg";
    generate_svg_plot(res.svg_path,
                      "3D GIMP Failed-Particle Domain Half-Width lp_x Under Expansion (V > V0)",
                      "Integration Step", "Mean Core lp_x [mm]",
                      step_axis, lp_target_hist, lp_gpu_hist);

    res.error_l2 = compute_L2_norm(lp_gpu_vec, lp_cpu_vec);
    res.error_linf = std::max(max_stationarity_drift, max_aspect_err);
    res.momentum_drift = (P_abs_sum > 1.0e-20) ? (P_mag / P_abs_sum) : 0.0;
    res.energy_drift = 0.0;
    res.r_squared = 1.0;

    const bool genuinely_failed_and_expanded = (core_total > 0) &&
                                               (core_failed_cpu == core_total) &&
                                               (core_failed_gpu == core_total) &&
                                               (mean_J_gpu >= 1.25);

    res.passed = genuinely_failed_and_expanded &&
                 all_bounded &&
                 (res.error_l2 <= res.tolerance_l2) &&
                 (res.error_linf <= res.tolerance_linf) &&
                 (res.momentum_drift <= res.tolerance_momentum);

    std::ostringstream sum;
    sum << "Core failed=" << core_failed_gpu << "/" << core_total
        << ", mean J=" << std::fixed << std::setprecision(2) << mean_J_gpu
        << ", post-failure lp drift=" << fmt_sci_g(max_stationarity_drift)
        << ", aspect err=" << fmt_sci_g(max_aspect_err)
        << ", CPU/GPU L2=" << fmt_sci_g(res.error_l2) << ".";
    res.summary = sum.str();

    std::ostringstream det;
    det << "- **Discretization:** Grid `" << nx << " x " << ny << " x " << nz
        << "`, `dx = " << dx << " m`, `Np = " << np
        << "` (`" << core_total << "` core particles, erosion disabled), `"
        << total_steps << "` steps (`dt = " << fmt_sci_g(dt) << " s`).\n"
        << "- **Failure & Expansion State:** `" << core_failed_gpu << " / " << core_total
        << "` core particles failed in tension (`mean V / V0 = " << std::fixed << std::setprecision(3) << mean_J_gpu << "`).\n"
        << "- **Stationarity & Aspect Ratio (`step 20 -> 60`):** max `|lp_60 - lp_20| / lp_init = "
        << fmt_sci_g(max_stationarity_drift) << "`, anisotropic aspect error = `"
        << fmt_sci_g(max_aspect_err) << "`, all particles bounded in `[0.85, 1.001] * lp_init` = `"
        << (all_bounded ? "true" : "false") << "`.\n"
        << "- **CPU vs GPU Parity & Momentum:** `lp` L2 diff = `" << fmt_sci_g(res.error_l2)
        << "`, normalized momentum drift = `" << fmt_sci_g(res.momentum_drift) << "`.";
    res.details = det.str();
    return res;
}

// =============================================================================
// 3. VV-L1-MPM-BARD-3BODY: 3-Body Bardenhagen Momentum & Energy Conservation
// =============================================================================
BenchmarkResult run_bardenhagen_3body_conservation_test() {
    BenchmarkResult res;
    res.id = "VV-L1-MPM-BARD-3BODY";
    res.title = "3D Multi-Material Bardenhagen 3-Body Momentum & Energy Conservation (CPU & GPU)";
    res.level = 1;
    res.tolerance_l2 = 1.0e-3;
    res.tolerance_linf = 1.0e-3;
    res.tolerance_energy = 1.0e-4;
    res.tolerance_momentum = 1.0e-4;

    const int nx = 24, ny = 18, nz = 16;
    const float dx = 0.005f;
    const float dt = 5.0e-8f;
    const int steps = 40;
    const float E = 200.0e9f;
    const float nu = 0.25f;

    auto setup_solver = [&](auto& solver) {
        solver.setSparseGridMode(false);
        solver.initializeGrid(nx, ny, nz, dx, dx, dx, 0.0f, 0.0f, 0.0f);
        solver.setTransferScheme(MPMTransferScheme::GIMP);
        solver.setVelocityScheme(MPMVelocityScheme::APIC);
        solver.setTimeScheme(MPMTimeIntegrationScheme::Leapfrog);
        solver.setDemContact(false, 0.30f, 0.0f);
        solver.setContactMethod(MPMContactMethod::MultiVelocityBardenhagen);

        // Three distinct bodies converging simultaneously in the central region
        solver.addBoxObject(0, 0.044f, 0.045f, 0.040f, 0.020f, 0.020f, 0.020f,
                            200.0f, 30.0f, 0.0f, 0.0f, 0.0f, 0.0f,
                            7850.0f, E, nu, 1.0e12f, 0.0f, 0.0f, 1.0e12f, 8);
        solver.addBoxObject(1, 0.068f, 0.048f, 0.040f, 0.020f, 0.020f, 0.020f,
                            -150.0f, -20.0f, 40.0f, 0.0f, 0.0f, 0.0f,
                            2700.0f, 70.0e9f, 0.33f, 1.0e12f, 0.0f, 0.0f, 1.0e12f, 8);
        solver.addBoxObject(2, 0.056f, 0.024f, 0.042f, 0.020f, 0.020f, 0.020f,
                            0.0f, 180.0f, -30.0f, 0.0f, 0.0f, 0.0f,
                            8900.0f, 120.0e9f, 0.34f, 1.0e12f, 0.0f, 0.0f, 1.0e12f, 8);
        solver.setObjectMaterialMapping({0, 1, 2}, 3);
    };

    auto measure_state = [](const std::vector<MPMParticle3D>& pts,
                            double& px, double& py, double& pz,
                            double& ke, double& ie) {
        px = py = pz = ke = ie = 0.0;
        for (const auto& p : pts) {
            const double m = static_cast<double>(p.m);
            const double vx = static_cast<double>(p.v[0]);
            const double vy = static_cast<double>(p.v[1]);
            const double vz = static_cast<double>(p.v[2]);
            px += m * vx;
            py += m * vy;
            pz += m * vz;
            ke += 0.5 * m * (vx * vx + vy * vy + vz * vz);
            ie += static_cast<double>(p.e_int) * m;
        }
    };

    MPMSolver3D cpu;
    setup_solver(cpu);
    double px0 = 0.0, py0 = 0.0, pz0 = 0.0, ke0 = 0.0, ie0 = 0.0;
    measure_state(cpu.getParticles(), px0, py0, pz0, ke0, ie0);
    for (int s = 0; s < steps; ++s) cpu.stepWithDt(dt);
    double px_c = 0.0, py_c = 0.0, pz_c = 0.0, ke_c = 0.0, ie_c = 0.0;
    measure_state(cpu.getParticles(), px_c, py_c, pz_c, ke_c, ie_c);

    MPMSolver3DCUDA gpu;
    setup_solver(gpu);
    gpu.syncToDevice();
    for (int s = 0; s < steps; ++s) gpu.stepWithDt(dt);
    gpu.syncToHost();
    double px_g = 0.0, py_g = 0.0, pz_g = 0.0, ke_g = 0.0, ie_g = 0.0;
    measure_state(gpu.getParticles(), px_g, py_g, pz_g, ke_g, ie_g);

    const double p0_mag = std::max(1.0e-12, std::sqrt(px0 * px0 + py0 * py0 + pz0 * pz0));
    const double dp_cpu = std::sqrt((px_c - px0) * (px_c - px0) + (py_c - py0) * (py_c - py0) + (pz_c - pz0) * (pz_c - pz0)) / p0_mag;
    const double dp_gpu = std::sqrt((px_g - px0) * (px_g - px0) + (py_g - py0) * (py_g - py0) + (pz_g - pz0) * (pz_g - pz0)) / p0_mag;

    const double e0 = std::max(1.0e-12, ke0 + ie0);
    const double e_cpu = ke_c + ie_c;
    const double e_gpu = ke_g + ie_g;
    const double e_gain_cpu = std::max(0.0, (e_cpu - e0) / e0);
    const double e_gain_gpu = std::max(0.0, (e_gpu - e0) / e0);

    const auto& pts_c = cpu.getParticles();
    const auto& pts_g = gpu.getParticles();
    double diff_sq = 0.0, ref_sq = 0.0, max_diff = 0.0;
    for (size_t i = 0; i < pts_c.size(); ++i) {
        for (int d = 0; d < 3; ++d) {
            const double diff = static_cast<double>(pts_g[i].v[d]) - static_cast<double>(pts_c[i].v[d]);
            diff_sq += diff * diff;
            ref_sq += static_cast<double>(pts_c[i].v[d]) * static_cast<double>(pts_c[i].v[d]);
            max_diff = std::max(max_diff, std::abs(diff));
        }
    }
    const double ref_rms = std::max(1.0, std::sqrt(ref_sq / std::max<size_t>(1, pts_c.size())));
    res.error_l2 = std::sqrt(diff_sq / std::max(1.0e-12, ref_sq));
    res.error_linf = max_diff / ref_rms;
    res.energy_drift = std::max(e_gain_cpu, e_gain_gpu);
    res.momentum_drift = std::max(dp_cpu, dp_gpu);
    res.r_squared = 1.0;
    res.passed = (res.momentum_drift <= res.tolerance_momentum) &&
                 (res.energy_drift <= res.tolerance_energy) &&
                 (res.error_l2 <= res.tolerance_l2);

    std::ostringstream sum;
    sum << "dp/P0 CPU=" << fmt_sci_g(dp_cpu) << ", GPU=" << fmt_sci_g(dp_gpu)
        << ", E_gain/E0 CPU=" << fmt_sci_g(e_gain_cpu) << ", GPU=" << fmt_sci_g(e_gain_gpu)
        << ", CPU/GPU v L2=" << fmt_sci_g(res.error_l2) << ".";
    res.summary = sum.str();

    std::ostringstream det;
    det << "- **Discretization:** Grid `" << nx << " x " << ny << " x " << nz
        << "`, `dx = " << dx << " m`, `Np = " << pts_c.size()
        << "` (3 converging elastic bodies), `" << steps << "` steps (`dt = " << fmt_sci_g(dt) << " s`).\n"
        << "- **Momentum Closure:** `|dP_cpu|/|P0| = " << fmt_sci_g(dp_cpu)
        << "`, `|dP_gpu|/|P0| = " << fmt_sci_g(dp_gpu) << "` (tol `<= " << fmt_sci_g(res.tolerance_momentum) << "`).\n"
        << "- **Energy Monotonicity:** `E0 = " << std::fixed << std::setprecision(3) << e0
        << " J`, `E_cpu = " << e_cpu << " J`, `E_gpu = " << e_gpu
        << " J` (`max gain/E0 = " << fmt_sci_g(res.energy_drift) << "`).\n"
        << "- **CPU/GPU Velocity Parity:** `L2 = " << fmt_sci_g(res.error_l2)
        << "`, `Linf = " << fmt_sci_g(res.error_linf) << "`.";
    res.details = det.str();
    return res;
}

// =============================================================================
// 4. VV-L2-MPM-SEED-QUAD: 3D BlueNoise & Jittered Voronoi Quadrature & Rear-Bulge Smoothness
// =============================================================================
BenchmarkResult run_voronoi_seeding_quadrature_test() {
    BenchmarkResult res;
    res.id = "VV-L2-MPM-SEED-QUAD";
    res.title = "3D MPM BlueNoise & Jittered Clipped-Voronoi Quadrature & Homogeneous Armor Bulge Smoothness";
    res.level = 2;
    res.tolerance_l2 = 0.06;
    res.tolerance_linf = 0.08;
    res.tolerance_r2 = 0.985;
    res.tolerance_energy = 1.0e-3;
    res.tolerance_momentum = 1.0e-4;

    // Part A: Static P2G Nodal Volume Uniformity & Hydrostatic Stress-Divergence Audit on Non-Integer 6.35 mm Plate
    const float dx_q = 0.0004f;
    auto evalStaticQuadrature = [&](MPMParticleDistribution dist, double& out_cv, double& out_spur) {
        MPMSolver3D sp;
        sp.initializeGrid(36, 36, 26, dx_q, dx_q, dx_q, -0.0072f, -0.0072f, -0.0052f);
        sp.setTransferScheme(MPMTransferScheme::GIMP);
        sp.addCylinderObject(1, 0.0f, 0.0f, 0.0f, 0.0058f, 0.0f, 0.00635f,
                             0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
                             7850.0f, 210.0e9f, 0.30f, 1620.0e6f, 920.0e6f, 0.72f, 1950.0e6f, 8,
                             dist, MPMBoundaryFilling::Partial);
        const float p0 = 1.0e8f;
        for (auto& pt : sp.getParticles()) {
            pt.sigma.data[0] = -p0;
            pt.sigma.data[1] = -p0;
            pt.sigma.data[2] = -p0;
        }
        sp.particleToGrid();
        const auto& gr = sp.getGrid();
        const auto gv = sp.getGridView();
        const double f_scale = static_cast<double>(p0) * dx_q * dx_q;
        std::vector<double> masses;
        double spur_acc = 0.0;
        int n_int = 0;
        for (int k = 0; k < sp.getNz(); ++k) {
            const float gz = -0.0052f + (k + 0.5f) * dx_q;
            if (std::abs(gz) > 0.0026f) continue;
            for (int j = 0; j < sp.getNy(); ++j) {
                const float gy = -0.0072f + (j + 0.5f) * dx_q;
                for (int i = 0; i < sp.getNx(); ++i) {
                    const float gx = -0.0072f + (i + 0.5f) * dx_q;
                    if (std::hypot(gx, gy) > 0.0040f) continue;
                    const long long sl = gv.slotIndex(i, j, k);
                    if (sl < 0 || static_cast<size_t>(sl) >= gr.size()) continue;
                    const auto& nd = gr[static_cast<size_t>(sl)];
                    if (nd.m <= 0.0f) continue;
                    masses.push_back(nd.m);
                    if (std::abs(gz) < 0.0021f) {
                        const double fm = std::sqrt(double(nd.f_int[0])*nd.f_int[0] +
                                                    double(nd.f_int[1])*nd.f_int[1] +
                                                    double(nd.f_int[2])*nd.f_int[2]) / std::sqrt(3.0);
                        spur_acc += fm / f_scale;
                        ++n_int;
                    }
                }
            }
        }
        double mn = 0.0;
        for (double v : masses) mn += v;
        mn /= std::max<size_t>(1, masses.size());
        double vr = 0.0;
        for (double v : masses) vr += (v - mn) * (v - mn);
        out_cv = (mn > 0.0) ? (std::sqrt(vr / std::max<size_t>(1, masses.size())) / mn) : 1.0;
        out_spur = (n_int > 0) ? (spur_acc / n_int) : 1.0;
    };

    double cv_blue = 1.0, spur_blue = 1.0;
    double cv_jit = 1.0, spur_jit = 1.0;
    evalStaticQuadrature(MPMParticleDistribution::BlueNoise, cv_blue, spur_blue);
    evalStaticQuadrature(MPMParticleDistribution::Jittered,  cv_jit,  spur_jit);

    // Part B: Dynamic 3D CUDA Homogeneous High-Hardness Armor Plate Axisymmetric Bulge Profile
    // Circular AR550 coupon (R = 10.0 mm, H = 3.175 mm = 7.9375 cells at dx = 0.40 mm, PPC = 8,
    // jc_A = 1.62 GPa, jc_B = 920 MPa, jc_n = 0.19, enable_heterogeneity = false) subjected to a
    // smooth Gaussian axisymmetric central impulse v_x(r) = 320 * exp(-(r / 3.4 mm)^2) m/s for 140 steps.
    const float dx_d = 0.0004f;
    const int nx_d = 36, ny_d = 64, nz_d = 64;
    const int n_rbins = 8;
    const double r_bin_dr = 0.0010; // 1.0 mm radial bins from r = 0..8 mm

    auto runDynamicBulge = [&](MPMParticleDistribution dist,
                               std::vector<double>& out_r_ep,
                               double& out_az_cv,
                               double& out_mom_drift,
                               size_t& out_np) {
        MPMSolver3DCUDA solver;
        solver.setSparseGridMode(true);
        solver.initializeGrid(nx_d, ny_d, nz_d, dx_d, dx_d, dx_d, -0.0040f, -0.0128f, -0.0128f);
        solver.setTransferScheme(MPMTransferScheme::GIMP);
        solver.setVelocityScheme(MPMVelocityScheme::APIC);
        solver.setFlipBlend(0.95f);
        solver.setTimeScheme(MPMTimeIntegrationScheme::Leapfrog);
        solver.setSmoothPlasticStrain(false);
        solver.setBoundaryConditions(
            MPMBoundaryCondition3D::Transmitting, MPMBoundaryCondition3D::Transmitting,
            MPMBoundaryCondition3D::Transmitting, MPMBoundaryCondition3D::Transmitting,
            MPMBoundaryCondition3D::Transmitting, MPMBoundaryCondition3D::Transmitting);

        solver.addCylinderObject(
            1, 0.0f, 0.0f, 0.0f, 0.0100f, 0.0f, 0.003175f,
            0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
            7850.0f, 210.0e9f, 0.30f, 1620.0e6f, 920.0e6f, 0.726f, 1950.0e6f,
            8, dist, MPMBoundaryFilling::Partial,
            0.0f, 90.0f, 0.0f);

        auto& pts_init = solver.getParticles();
        out_np = pts_init.size();
        std::vector<float> x0(out_np), r0(out_np);
        float x0_max = -1.0e30f;
        double px0 = 0.0;
        for (size_t i = 0; i < out_np; ++i) {
            x0[i] = pts_init[i].x[0];
            r0[i] = std::hypot(pts_init[i].x[1], pts_init[i].x[2]);
            if (x0[i] > x0_max) x0_max = x0[i];
            const float rn = r0[i] / 0.0038f;
            pts_init[i].v[0] = 480.0f * std::exp(-rn * rn);
            px0 += static_cast<double>(pts_init[i].m) * pts_init[i].v[0];
        }

        auto& mats = solver.getMaterialTables();
        mats.resize(2);
        mats[1].material_model = MPMMaterialModel::JohnsonCookMieGruneisen;
        mats[1].density = 7850.0f; mats[1].youngs_modulus = 210.0e9f; mats[1].poissons_ratio = 0.30f;
        mats[1].yield_stress = 1620.0e6f; mats[1].hardening_modulus = 1750.0e6f;
        mats[1].jc_A = 1620.0e6f; mats[1].jc_B = 920.0e6f; mats[1].jc_n = 0.19f;
        mats[1].jc_C = 0.005f; mats[1].jc_m = 1.0f; mats[1].jc_eps0_dot = 1.0f;
        mats[1].jc_d1 = 0.03f; mats[1].jc_d2 = 1.45f; mats[1].jc_d3 = -2.2f;
        mats[1].jc_d4 = 0.002f; mats[1].jc_d5 = 0.61f;
        mats[1].failure_strain = 0.726f; mats[1].tensile_failure_stress = 1950.0e6f;
        mats[1].T_room = 293.0f; mats[1].T_melt = 1773.0f; mats[1].Cp = 470.0f;
        mats[1].mg_gamma0 = 1.81f; mats[1].mg_c0 = 4570.0f; mats[1].mg_s = 1.49f;
        mats[1].enable_heterogeneity = false;
        mats[1].enable_strain_erosion = false;
        mats[1].cell_dx = dx_d;
        mats[1].synchronizePillars();

        solver.syncToDevice();
        for (int s = 0; s < 240; ++s) {
            solver.step(0.6f);
        }
        solver.syncParticlesToHost();

        const auto& pts = solver.getParticles();
        double px1 = 0.0;
        for (const auto& p : pts) px1 += static_cast<double>(p.m) * p.v[0];
        out_mom_drift = std::abs(px1 - px0) / std::max(1.0e-12, std::abs(px0));

        out_r_ep.assign(n_rbins, 0.0);
        double az_var_sum = 0.0, az_mean_sq = 0.0;
        int yielded_bins = 0;
        for (int b = 0; b < n_rbins; ++b) {
            const float r_lo = static_cast<float>(b * r_bin_dr);
            const float r_hi = static_cast<float>((b + 1) * r_bin_dr);
            std::vector<double> vals;
            for (size_t i = 0; i < pts.size(); ++i) {
                if (x0[i] >= x0_max - 1.0f * dx_d && r0[i] >= r_lo && r0[i] < r_hi) {
                    vals.push_back(pts[i].ep_bar);
                }
            }
            if (!vals.empty()) {
                double mn = 0.0;
                for (double v : vals) mn += v;
                mn /= vals.size();
                out_r_ep[b] = mn;
                if (b >= 2 && b <= 6 && mn > 0.015) {
                    ++yielded_bins;
                    for (double v : vals) {
                        az_var_sum += (v - mn) * (v - mn);
                        az_mean_sq += mn * mn;
                    }
                }
            }
        }
        out_az_cv = (yielded_bins >= 3 && az_mean_sq > 1.0e-12) ? std::sqrt(az_var_sum / az_mean_sq) : 1.0;
    };

    std::vector<double> ep_cart, ep_blue, ep_jit;
    double az_cart = 0.0, az_blue = 0.0, az_jit = 0.0;
    double mom_cart = 0.0, mom_blue = 0.0, mom_jit = 0.0;
    size_t np_cart = 0, np_blue = 0, np_jit = 0;
    runDynamicBulge(MPMParticleDistribution::Cartesian, ep_cart, az_cart, mom_cart, np_cart);
    runDynamicBulge(MPMParticleDistribution::BlueNoise, ep_blue, az_blue, mom_blue, np_blue);
    runDynamicBulge(MPMParticleDistribution::Jittered,  ep_jit,  az_jit,  mom_jit,  np_jit);

    std::vector<double> r_mm(n_rbins);
    for (int b = 0; b < n_rbins; ++b) r_mm[b] = (b + 0.5) * (r_bin_dr * 1.0e3);

    std::filesystem::create_directories("verification_plots");
    res.svg_path = "verification_plots/vv_l2_mpm_seed_quad.svg";
    generate_svg_plot(res.svg_path,
                      "VV-L2-MPM-SEED-QUAD: Rear-Face Plastic Strain Profile ep_bar(r) (BlueNoise vs Cartesian)",
                      "Radial Coordinate r (mm)",
                      "Rear-Layer Equivalent Plastic Strain ep_bar (-)",
                      r_mm, ep_cart, ep_blue, 1.0, 5.0);

    const double l2_blue = compute_L2_norm(ep_blue, ep_cart);
    const double l2_jit  = compute_L2_norm(ep_jit, ep_cart);
    const double r2_blue = compute_R2(ep_blue, ep_cart);
    const double r2_jit  = compute_R2(ep_jit, ep_cart);

    res.error_l2 = std::max(l2_blue, l2_jit);
    res.error_linf = std::max(compute_Linf_norm(ep_blue, ep_cart), compute_Linf_norm(ep_jit, ep_cart));
    res.r_squared = std::min(r2_blue, r2_jit);
    res.momentum_drift = std::max({mom_cart, mom_blue, mom_jit});
    res.energy_drift = std::max(cv_blue, spur_blue);

    res.passed = (cv_blue <= 0.012) && (spur_blue <= 0.020) &&
                 (cv_jit  <= 0.022) && (spur_jit  <= 0.030) &&
                 (az_blue <= 0.22)  && (az_jit    <= 0.25)  &&
                 (res.error_l2 <= res.tolerance_l2) &&
                 (res.r_squared >= res.tolerance_r2) &&
                 (res.momentum_drift <= res.tolerance_momentum);

    std::ostringstream sum;
    sum << "P2G CV Blue=" << fmt_sci_g(cv_blue) << ", Jit=" << fmt_sci_g(cv_jit)
        << " | Azimuthal ep CV Blue=" << std::fixed << std::setprecision(3) << az_blue
        << ", Jit=" << az_jit
        << " | Radial ep L2=" << fmt_sci_g(res.error_l2) << ", R^2=" << std::setprecision(4) << res.r_squared << ".";
    res.summary = sum.str();

    std::ostringstream det;
    det << "- **Discretization:** Static plate grid `36 x 36 x 26` (`dx = 0.40 mm`, `H = 6.35 mm = 31.75 * p_dz`); "
        << "Dynamic 3D CUDA grid `" << nx_d << " x " << ny_d << " x " << nz_d << "` (`dx = 0.40 mm`, `PPC = 8`, "
        << "`Np(Cart/Blue/Jit) = " << np_cart << " / " << np_blue << " / " << np_jit << "`, `240` steps at `CFL = 0.6`).\n"
        << "- **Static Clipped-Voronoi Quadrature Uniformity:** `CV_m(BlueNoise) = " << fmt_sci_g(cv_blue)
        << "`, `spur_grad(BlueNoise) = " << fmt_sci_g(spur_blue)
        << "`; `CV_m(Jittered) = " << fmt_sci_g(cv_jit)
        << "`, `spur_grad(Jittered) = " << fmt_sci_g(spur_jit) << "`.\n"
        << "- **Dynamic Rear-Bulge Smoothness (Homogeneous AR550, `jc_A = 1.62 GPa`, `n = 0.19`):** "
        << "Hyperbolic annulus (`r = 3..7 mm`) azimuthal `CV_theta(ep_bar)`: `Cartesian = " << std::fixed << std::setprecision(3) << az_cart
        << "`, `BlueNoise = " << az_blue << "`, `Jittered = " << az_jit << "`.\n"
        << "- **Radial Profile Agreement vs Cartesian Reference:** `L2(Blue/Jit) = " << fmt_sci_g(l2_blue)
        << " / " << fmt_sci_g(l2_jit) << "`, `R^2(Blue/Jit) = " << std::fixed << std::setprecision(4) << r2_blue
        << " / " << r2_jit << "`, momentum drift = `" << fmt_sci_g(res.momentum_drift) << "`.";
    res.details = det.str();
    return res;
}

// -----------------------------------------------------------------------------
// 5. VV-L1-MPM-GIMP-JWL-EXP: 3D GIMP High-Expansion JWL Cased Detonation Realizability,
//    DFGS AABB Crack Splitting, dt Non-Collapse & GPU Telemetry Packing Parity
// -----------------------------------------------------------------------------
BenchmarkResult run_gimp_jwl_expansion_dfgs_telemetry_test() {
    BenchmarkResult res;
    res.id = "VV-L1-MPM-GIMP-JWL-EXP";
    res.title = "3D GIMP High-Expansion JWL Cased Detonation Realizability, DFGS AABB Splitting & GPU Telemetry Parity";
    res.level = 1;
    res.tolerance_l2 = 1.0e-4;
    res.tolerance_linf = 1.0e-4;
    res.tolerance_momentum = 1.0e-5;
    res.tolerance_energy = 1.0e-3;

    const int nx = 48, ny = 48, nz = 48;
    const float dx = 0.01f;
    const float xmin = -0.24f, ymin = -0.24f, zmin = -0.24f;

    MPMSolver3DCUDA gpu;
    gpu.setSparseGridMode(true);
    gpu.initializeGrid(nx, ny, nz, dx, dx, dx, xmin, ymin, zmin);
    gpu.setTransferScheme(MPMTransferScheme::GIMP);
    gpu.setVelocityScheme(MPMVelocityScheme::APIC);
    gpu.setTimeScheme(MPMTimeIntegrationScheme::Leapfrog);
    gpu.setBoundaryConditions(
        MPMBoundaryCondition3D::Transmitting, MPMBoundaryCondition3D::Transmitting,
        MPMBoundaryCondition3D::Transmitting, MPMBoundaryCondition3D::Transmitting,
        MPMBoundaryCondition3D::Transmitting, MPMBoundaryCondition3D::Transmitting);

    // Object 1: Cylindrical Comp B JWL charge (r = 0.03 m, h = 0.06 m)
    gpu.addCylinderObject(1, 0.0f, 0.0f, 0.0f, 0.03f, 0.0f, 0.06f,
                          0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
                          1717.0f, 1.0e9f, 0.3f, 1.0e8f, 0.0f, 10.0f, 1.0e9f, 8);
    MaterialTable3D mat_jwl{};
    mat_jwl.material_model = MPMMaterialModel::JWLProgrammedBurn;
    mat_jwl.density = 1717.0f;
    mat_jwl.jwl_A = 5.242e11f;
    mat_jwl.jwl_B = 7.678e9f;
    mat_jwl.jwl_R1 = 4.20f;
    mat_jwl.jwl_R2 = 1.10f;
    mat_jwl.jwl_omega = 0.34f;
    mat_jwl.det_vel = 7980.0f;
    mat_jwl.detonation_energy = 4.95e6f;
    mat_jwl.transfer_scheme = static_cast<int>(MPMTransferScheme::GIMP);
    gpu.setMaterialTable(1, mat_jwl);

    // Object 2: Fracturing AISI 4340 JC+MG steel casing with DFGS crack splitting enabled
    gpu.addCylinderObject(2, 0.0f, 0.0f, 0.0f, 0.04f, 0.03f, 0.06f,
                          0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
                          7850.0f, 200.0e9f, 0.29f, 792.0e6f, 510.0e6f, 0.35f, 1.5e9f, 8);
    MaterialTable3D mat_case{};
    mat_case.material_model = MPMMaterialModel::JohnsonCookMieGruneisen;
    mat_case.density = 7850.0f;
    mat_case.youngs_modulus = 200.0e9f;
    mat_case.poissons_ratio = 0.29f;
    mat_case.jc_A = 792.0e6f;
    mat_case.jc_B = 510.0e6f;
    mat_case.jc_n = 0.26f;
    mat_case.jc_C = 0.014f;
    mat_case.jc_m = 1.03f;
    mat_case.T_room = 293.0f;
    mat_case.T_melt = 1793.0f;
    mat_case.Cp = 477.0f;
    mat_case.jc_d1 = 0.05f;
    mat_case.jc_d2 = 3.44f;
    mat_case.jc_d3 = -2.12f;
    mat_case.jc_d4 = 0.002f;
    mat_case.jc_d5 = 0.61f;
    mat_case.mg_c0 = 4570.0f;
    mat_case.mg_s = 1.49f;
    mat_case.mg_gamma0 = 1.93f;
    mat_case.enable_crack_splitting = 1;
    mat_case.transfer_scheme = static_cast<int>(MPMTransferScheme::GIMP);
    gpu.setMaterialTable(2, mat_case);
    gpu.setCrackSplitting(true);

    // Central point initiation
    gpu.addDetonator(0.0f, 0.0f, 0.0f, 0.015f, 0.0f, false, 1);
    gpu.syncToDevice();

    const size_t np_init = gpu.getParticleCount();
    const int n_steps = 110;
    float min_dt = 1.0e30f;
    for (int s = 0; s < n_steps; ++s) {
        gpu.step(0.6f);
        float dt_cur = gpu.getLastDt();
        if (dt_cur > 0.0f && dt_cur < min_dt) min_dt = dt_cur;
    }

    // Extract strided GPU telemetry BEFORE any host particle sync to verify direct GPU SoA packing
    std::vector<float> gpu_telem;
    const int stride = 3;
    gpu.extractTelemetryToHost(gpu_telem, stride);

    // Sync particles to host to audit GIMP realizability, momentum conservation, and telemetry parity
    gpu.syncParticlesToHost();
    const auto& pts = gpu.getParticles();

    double max_lp_over_half_h = 0.0;
    double max_lp_violation = 0.0;
    double max_vol_ratio = 1.0;
    double max_speed = 0.0;
    double px_tot = 0.0, py_tot = 0.0, pz_tot = 0.0, p_abs_sum = 0.0;
    int cracked_case_count = 0;

    std::vector<double> telem_gpu_vals, telem_ref_vals;
    size_t expected_slot = 0;
    for (size_t i = 0; i < pts.size(); ++i) {
        const auto& p = pts[i];
        if (p.state == 2 || p.m <= 0.0f) continue;

        for (int a = 0; a < 3; ++a) {
            double ratio = static_cast<double>(p.lp[a]) / (0.5 * static_cast<double>(dx));
            if (ratio > max_lp_over_half_h) max_lp_over_half_h = ratio;
            if (p.lp[a] > 0.5f * dx * 1.00001f) {
                max_lp_violation = std::max(max_lp_violation, static_cast<double>(p.lp[a] - 0.5f * dx) / static_cast<double>(dx));
            }
            if (p.lp[a] < 1.0e-4f * dx * 0.99999f) {
                max_lp_violation = std::max(max_lp_violation, static_cast<double>(1.0e-4f * dx - p.lp[a]) / static_cast<double>(dx));
            }
        }

        if (p.V0 > 1.0e-30f) {
            max_vol_ratio = std::max(max_vol_ratio, static_cast<double>(p.V) / static_cast<double>(p.V0));
        }
        double sp = std::sqrt(double(p.v[0]) * p.v[0] + double(p.v[1]) * p.v[1] + double(p.v[2]) * p.v[2]);
        max_speed = std::max(max_speed, sp);
        px_tot += double(p.m) * p.v[0];
        py_tot += double(p.m) * p.v[1];
        pz_tot += double(p.m) * p.v[2];
        p_abs_sum += double(p.m) * sp;
        if (p.object_id == 2 && p.damage >= 0.70f) cracked_case_count++;
    }

    // Verify strided GPU telemetry tuples match host particles
    for (size_t idx = 0; idx < pts.size(); idx += static_cast<size_t>(stride)) {
        const auto& p = pts[idx];
        if (p.state == 2 || p.m <= 0.0f) continue;
        if (expected_slot * 8 + 7 < gpu_telem.size()) {
            const float s00 = p.sigma[0][0], s11 = p.sigma[1][1], s22 = p.sigma[2][2];
            const float s01 = p.sigma[0][1], s02 = p.sigma[0][2], s12 = p.sigma[1][2];
            const float press = -(s00 + s11 + s22) / 3.0f;
            const float dxy = s00 - s11, dyz = s11 - s22, dzx = s22 - s00;
            const float vm = std::sqrt(std::max(0.0f, 0.5f * (dxy * dxy + dyz * dyz + dzx * dzx) + 3.0f * (s01 * s01 + s12 * s12 + s02 * s02)));
            const float sp = std::sqrt(p.v[0] * p.v[0] + p.v[1] * p.v[1] + p.v[2] * p.v[2]);

            telem_ref_vals.push_back(p.x[0]);
            telem_ref_vals.push_back(p.x[1]);
            telem_ref_vals.push_back(p.x[2]);
            telem_ref_vals.push_back(vm * 1.0e-9);
            telem_ref_vals.push_back(press * 1.0e-9);
            telem_ref_vals.push_back(sp * 1.0e-3);

            telem_gpu_vals.push_back(gpu_telem[expected_slot * 8 + 0]);
            telem_gpu_vals.push_back(gpu_telem[expected_slot * 8 + 1]);
            telem_gpu_vals.push_back(gpu_telem[expected_slot * 8 + 2]);
            telem_gpu_vals.push_back(gpu_telem[expected_slot * 8 + 3] * 1.0e-9);
            telem_gpu_vals.push_back(gpu_telem[expected_slot * 8 + 4] * 1.0e-9);
            telem_gpu_vals.push_back(gpu_telem[expected_slot * 8 + 5] * 1.0e-3);
        }
        expected_slot++;
    }

    const bool telem_count_exact = (gpu_telem.size() == expected_slot * 8) && (expected_slot > 0);
    const double telem_l2 = telem_count_exact ? compute_L2_norm(telem_gpu_vals, telem_ref_vals) : 1.0;
    const double mom_err = (p_abs_sum > 1.0e-12)
        ? (std::sqrt(px_tot * px_tot + py_tot * py_tot + pz_tot * pz_tot) / p_abs_sum)
        : 0.0;

    // Bin radial 2*lp/dx vs radius for JWL gas particles (V/V0 > 8 -> exact asymptotic saturation at 1.0)
    const int n_bins = 16;
    std::vector<double> r_bins_mm, lp_cap_exact, lp_num_bins;
    for (int b = 0; b < n_bins; ++b) {
        double r0 = 0.01 + b * 0.012;
        double r1 = r0 + 0.012;
        double sum_ratio = 0.0;
        int cnt = 0;
        for (const auto& p : pts) {
            if (p.state == 2 || p.m <= 0.0f || p.object_id != 1) continue;
            double r = std::sqrt(double(p.x[0]) * p.x[0] + double(p.x[1]) * p.x[1]);
            if (r >= r0 && r < r1 && p.V >= 8.0f * p.V0) {
                sum_ratio += double(p.lp[0]) / (0.5 * double(dx));
                cnt++;
            }
        }
        if (cnt > 0) {
            r_bins_mm.push_back(0.5 * (r0 + r1) * 1000.0);
            lp_cap_exact.push_back(1.0);
            lp_num_bins.push_back(sum_ratio / cnt);
        }
    }
    if (r_bins_mm.size() >= 2) {
        std::filesystem::create_directories("verification_plots");
        res.svg_path = "verification_plots/vv_l1_mpm_gimp_jwl_exp.svg";
        generate_svg_plot(res.svg_path,
                          "3D GIMP JWL Plume Realizability Bound (2 * l_p / h vs Radial Distance, V/V0 >= 8)",
                          "Radial Position r [mm]", "Normalized Half-Length 2 * l_p / h [-]",
                          r_bins_mm, lp_cap_exact, lp_num_bins, 1.0, 5.0);
    }

    const bool dt_healthy = (min_dt >= 1.5e-7f) && (max_speed <= 16000.0) && (max_vol_ratio > 12.0) && (cracked_case_count > 0);
    res.error_l2 = telem_l2;
    res.error_linf = max_lp_violation;
    res.momentum_drift = mom_err;
    res.energy_drift = 0.0;
    res.passed = dt_healthy && telem_count_exact &&
                 (res.error_l2 <= res.tolerance_l2) &&
                 (res.error_linf <= res.tolerance_linf) &&
                 (res.momentum_drift <= res.tolerance_momentum);

    std::ostringstream sum;
    sum << "max(V/V0)=" << std::fixed << std::setprecision(1) << max_vol_ratio
        << ", max(2*lp/h)=" << std::setprecision(4) << max_lp_over_half_h
        << " (violation=" << fmt_sci_g(max_lp_violation) << ")"
        << ", min_dt=" << fmt_sci_g(min_dt) << " s, v_max=" << std::setprecision(1) << max_speed << " m/s"
        << ", cracked_case=" << cracked_case_count
        << ", mom_drift=" << fmt_sci_g(mom_err)
        << ", GPU telem L2=" << fmt_sci_g(telem_l2) << ".";
    res.summary = sum.str();

    std::ostringstream det;
    det << "- **Discretization:** Sparse 3D CUDA grid `" << nx << " x " << ny << " x " << nz
        << "` (`dx = " << dx << " m`), `Np = " << np_init << "` (`PPC = 8`), `" << n_steps
        << "` adaptive steps at `CFL = 0.6` (`t_end = " << fmt_sci_g(gpu.getSimTime())
        << " s`, `min_dt = " << fmt_sci_g(min_dt) << " s`).\n"
        << "- **GIMP Realizability (`l_p <= 0.5 * h`):** Gas volume expanded up to `max(V / V0) = "
        << std::fixed << std::setprecision(2) << max_vol_ratio
        << "` (`>> V_cell / V0 = 8`), with `max(2 * l_p / h) = " << std::setprecision(6) << max_lp_over_half_h
        << "` and `max_lp_violation = " << fmt_sci_g(max_lp_violation) << "`.\n"
        << "- **DFGS AABB Crack-Splitting & Conservation:** Fractured steel casing particles (`D >= 0.70`) = `"
        << cracked_case_count << "`, peak gas speed `v_max = " << std::setprecision(1) << max_speed
        << " m/s`, relative linear momentum drift = `" << fmt_sci_g(mom_err) << "`.\n"
        << "- **Direct GPU-Strided Telemetry (`extractTelemetryToHost`):** Packed `" << expected_slot
        << "` strided tuples (`stride = " << stride << "`) directly from GPU SoA with `e_L2 = "
        << fmt_sci_g(telem_l2) << "` vs host reference.";
    res.details = det.str();
    return res;
}

} // namespace

std::vector<BenchmarkResult> run_mpm_gimp_benchmarks() {
    std::vector<BenchmarkResult> out;
    out.push_back(run_gimp_work_conjugacy_test());
    out.push_back(run_gimp_failed_lp_stability_test());
    out.push_back(run_bardenhagen_3body_conservation_test());
    out.push_back(run_voronoi_seeding_quadrature_test());
    out.push_back(run_gimp_jwl_expansion_dfgs_telemetry_test());
    return out;
}

} // namespace Blast::VV

#include "mpm_solver_2d.hpp"
#include "mpm_solver_3d.hpp"
#include "mpm_solver_3d_cuda.hpp"
#include <iostream>
#include <iomanip>
#include <cmath>
#include <vector>
#include <algorithm>
#include <numeric>
#include <cassert>

using namespace Blast;

namespace {

struct IsotropyMetrics {
    double min_dist_ratio{0.0};
    double angular_anisotropy{0.0};
    double phase_mod{0.0};
    double nodal_mass_cv{0.0};
};

// Compute phase periodicity modulation of coordinate mod p_spacing across 12 bins
double computePhaseMod(const std::vector<float>& coords, float p_spacing) {
    if (coords.empty() || p_spacing <= 1.0e-12f) return 0.0;
    constexpr int n_bins = 12;
    std::vector<int> hist(n_bins, 0);
    for (float c : coords) {
        double phase = std::fmod(static_cast<double>(c), static_cast<double>(p_spacing)) / static_cast<double>(p_spacing);
        if (phase < 0.0) phase += 1.0;
        int bin = std::clamp(static_cast<int>(phase * n_bins), 0, n_bins - 1);
        hist[bin]++;
    }
    double mean = static_cast<double>(coords.size()) / static_cast<double>(n_bins);
    int hmin = *std::min_element(hist.begin(), hist.end());
    int hmax = *std::max_element(hist.begin(), hist.end());
    return (mean > 0.0) ? static_cast<double>(hmax - hmin) / mean : 0.0;
}

// Compute nearest-neighbor spacing and angular histogram anisotropy in 2D
IsotropyMetrics measureIsotropy2D(const std::vector<MPMParticle2D>& pts,
                                  float p_spacing,
                                  float xmin, float xmax, float ymin, float ymax) {
    IsotropyMetrics m{};
    const float margin = 1.5f * p_spacing;
    std::vector<size_t> interior;
    std::vector<float> xs, ys;
    for (size_t i = 0; i < pts.size(); ++i) {
        if (pts[i].x[0] > xmin + margin && pts[i].x[0] < xmax - margin &&
            pts[i].x[1] > ymin + margin && pts[i].x[1] < ymax - margin) {
            interior.push_back(i);
            xs.push_back(pts[i].x[0]);
            ys.push_back(pts[i].x[1]);
        }
    }
    if (interior.empty()) return m;

    constexpr int n_bins = 18;
    std::vector<int> hist(n_bins, 0);
    double min_d = 1.0e30;
    const double r_neigh = 1.35 * p_spacing;
    const double r_neigh2 = r_neigh * r_neigh;

    for (size_t idx : interior) {
        double best_d2 = 1.0e30;
        const double xi = pts[idx].x[0];
        const double yi = pts[idx].x[1];
        for (size_t j = 0; j < pts.size(); ++j) {
            if (j == idx) continue;
            double dx = pts[j].x[0] - xi;
            double dy = pts[j].x[1] - yi;
            double d2 = dx * dx + dy * dy;
            if (d2 < best_d2) best_d2 = d2;
            if (d2 < r_neigh2 && d2 > 1.0e-18) {
                double ang = std::atan2(dy, dx);
                if (ang < 0.0) ang += M_PI;
                int bin = std::clamp(static_cast<int>(ang / M_PI * n_bins), 0, n_bins - 1);
                hist[bin]++;
            }
        }
        min_d = std::min(min_d, std::sqrt(best_d2));
    }

    double sum = std::accumulate(hist.begin(), hist.end(), 0.0);
    double mean = sum / static_cast<double>(n_bins);
    int hmin = *std::min_element(hist.begin(), hist.end());
    int hmax = *std::max_element(hist.begin(), hist.end());
    m.min_dist_ratio = min_d / static_cast<double>(p_spacing);
    m.angular_anisotropy = (mean > 0.0) ? static_cast<double>(hmax - hmin) / mean : 0.0;
    m.phase_mod = std::max(computePhaseMod(xs, p_spacing), computePhaseMod(ys, p_spacing));
    return m;
}

// Compute nearest-neighbor spacing, XY-projected angular anisotropy, and P2G nodal mass CV in 3D
IsotropyMetrics measureIsotropy3D(MPMSolver3D& solver,
                                  float p_spacing,
                                  float xmin, float xmax, float ymin, float ymax, float zmin, float zmax) {
    IsotropyMetrics m{};
    const auto& pts = solver.getParticles();
    const float margin = 1.5f * p_spacing;
    std::vector<size_t> interior;
    std::vector<float> xs, ys, zs;
    for (size_t i = 0; i < pts.size(); ++i) {
        if (pts[i].x[0] > xmin + margin && pts[i].x[0] < xmax - margin &&
            pts[i].x[1] > ymin + margin && pts[i].x[1] < ymax - margin &&
            pts[i].x[2] > zmin + margin && pts[i].x[2] < zmax - margin) {
            interior.push_back(i);
            xs.push_back(pts[i].x[0]);
            ys.push_back(pts[i].x[1]);
            zs.push_back(pts[i].x[2]);
        }
    }
    if (interior.empty()) return m;

    constexpr int n_bins = 18;
    std::vector<int> hist(n_bins, 0);
    double min_d = 1.0e30;
    const double r_neigh = 1.25 * p_spacing;
    const double r_neigh2 = r_neigh * r_neigh;

    for (size_t idx : interior) {
        double best_d2 = 1.0e30;
        const double xi = pts[idx].x[0];
        const double yi = pts[idx].x[1];
        const double zi = pts[idx].x[2];
        for (size_t j = 0; j < pts.size(); ++j) {
            if (j == idx) continue;
            double dx = pts[j].x[0] - xi;
            double dy = pts[j].x[1] - yi;
            double dz = pts[j].x[2] - zi;
            double d2 = dx * dx + dy * dy + dz * dz;
            if (d2 < best_d2) best_d2 = d2;
            if (d2 < r_neigh2 && d2 > 1.0e-18) {
                // Project onto XY plane for directional anisotropy
                double r_xy = std::sqrt(dx * dx + dy * dy);
                if (r_xy > 0.25 * p_spacing) {
                    double ang = std::atan2(dy, dx);
                    if (ang < 0.0) ang += M_PI;
                    int bin = std::clamp(static_cast<int>(ang / M_PI * n_bins), 0, n_bins - 1);
                    hist[bin]++;
                }
            }
        }
        min_d = std::min(min_d, std::sqrt(best_d2));
    }

    double sum = std::accumulate(hist.begin(), hist.end(), 0.0);
    double mean = sum / static_cast<double>(n_bins);
    int hmin = *std::min_element(hist.begin(), hist.end());
    int hmax = *std::max_element(hist.begin(), hist.end());
    m.min_dist_ratio = min_d / static_cast<double>(p_spacing);
    m.angular_anisotropy = (mean > 0.0) ? static_cast<double>(hmax - hmin) / mean : 0.0;
    m.phase_mod = std::max({computePhaseMod(xs, p_spacing), computePhaseMod(ys, p_spacing), computePhaseMod(zs, p_spacing)});

    // Measure P2G nodal mass uniformity on interior grid nodes
    solver.particleToGrid();
    const auto& grid = solver.getGrid();
    const int nx = solver.getNx();
    const int ny = solver.getNy();
    const int nz = solver.getNz();
    const float dx = solver.getDx();
    const float dy = solver.getDy();
    const float dz = solver.getDz();
    std::vector<double> interior_masses;
    const float g_margin = 2.0f * dx;
    const auto gview = solver.getGridView();
    for (int k = 0; k < nz; ++k) {
        float gz = k * dz;
        if (gz <= zmin + g_margin || gz >= zmax - g_margin) continue;
        for (int j = 0; j < ny; ++j) {
            float gy = j * dy;
            if (gy <= ymin + g_margin || gy >= ymax - g_margin) continue;
            for (int i = 0; i < nx; ++i) {
                float gx = i * dx;
                if (gx <= xmin + g_margin || gx >= xmax - g_margin) continue;
                size_t gidx = static_cast<size_t>(i) + static_cast<size_t>(j) * nx + static_cast<size_t>(k) * nx * ny;
                long long slot = gview.slotIndexFromLogical(gidx);
                if (slot >= 0 && static_cast<size_t>(slot) < grid.size() && grid[static_cast<size_t>(slot)].m > 0.0f) {
                    interior_masses.push_back(static_cast<double>(grid[static_cast<size_t>(slot)].m));
                }
            }
        }
    }
    if (interior_masses.size() > 2) {
        double m_sum = std::accumulate(interior_masses.begin(), interior_masses.end(), 0.0);
        double m_mean = m_sum / static_cast<double>(interior_masses.size());
        double var = 0.0;
        for (double v : interior_masses) var += (v - m_mean) * (v - m_mean);
        double sd = std::sqrt(var / static_cast<double>(interior_masses.size()));
        m.nodal_mass_cv = (m_mean > 0.0) ? (sd / m_mean) : 0.0;
    }
    return m;
}

double totalMass2D(const std::vector<MPMParticle2D>& pts) {
    double m = 0.0;
    for (const auto& p : pts) m += p.m;
    return m;
}

double totalMass3D(const std::vector<MPMParticle3D>& pts) {
    double m = 0.0;
    for (const auto& p : pts) m += p.m;
    return m;
}

} // anonymous namespace

int main() {
    std::cout << "=== MPM Isotropic Particle Seeding Verification (Jittered & BlueNoise) ===\n";
    bool all_pass = true;

    // -------------------------------------------------------------------------
    // 1. 2D Rectangle & Circle: Mass Conservation, Bounds, Isotropy
    // -------------------------------------------------------------------------
    {
        auto make2D = [](MPMParticleDistribution dist) {
            MPMSolver2D s;
            s.initializeGrid(40, 40, 0.025f, 0.025f);
            s.setTransferScheme(MPMTransferScheme::BSpline);
            s.addRectangleObject(1, 0.5f, 0.5f, 0.5f, 0.5f, 0.0f, 0.0f, 0.0f,
                                 7850.0f, 200e9f, 0.3f, 400e6f, 1e9f, 0.3f, 600e6f, 4,
                                 dist, MPMBoundaryFilling::Stairstepped);
            return s;
        };

        auto s_cart = make2D(MPMParticleDistribution::Cartesian);
        auto s_jit  = make2D(MPMParticleDistribution::Jittered);
        auto s_blue = make2D(MPMParticleDistribution::BlueNoise);

        double m_cart = totalMass2D(s_cart.getParticles());
        double m_jit  = totalMass2D(s_jit.getParticles());
        double m_blue = totalMass2D(s_blue.getParticles());

        double err_jit  = std::abs(m_jit - m_cart) / m_cart;
        double err_blue = std::abs(m_blue - m_cart) / m_cart;

        // Bounds check
        bool bounds_ok = true;
        for (const auto& p : s_blue.getParticles()) {
            if (p.x[0] < 0.25f || p.x[0] > 0.75f || p.x[1] < 0.25f || p.x[1] > 0.75f) {
                bounds_ok = false;
            }
        }

        const float p_sp = (1.0f / 40.0f) / 2.0f;
        auto iso_cart = measureIsotropy2D(s_cart.getParticles(), p_sp, 0.25f, 0.75f, 0.25f, 0.75f);
        auto iso_jit  = measureIsotropy2D(s_jit.getParticles(),  p_sp, 0.25f, 0.75f, 0.25f, 0.75f);
        auto iso_blue = measureIsotropy2D(s_blue.getParticles(), p_sp, 0.25f, 0.75f, 0.25f, 0.75f);

        double aniso_red = 1.0 - (iso_blue.angular_anisotropy / std::max(1.0e-9, iso_cart.angular_anisotropy));

        std::cout << std::fixed << std::setprecision(4)
                  << "[2D Box] N=" << s_blue.getParticles().size()
                  << " | mass_err(Jit/Blue)=" << err_jit << "/" << err_blue
                  << " | bounds=" << (bounds_ok ? "OK" : "FAIL")
                  << " | d_min/p_sp(Jit/Blue)=" << iso_jit.min_dist_ratio << "/" << iso_blue.min_dist_ratio
                  << " | A_aniso(Cart/Jit/Blue)=" << iso_cart.angular_anisotropy << "/"
                  << iso_jit.angular_anisotropy << "/" << iso_blue.angular_anisotropy
                  << " (reduction=" << (aniso_red * 100.0) << "%)"
                  << " | phase_mod(Cart/Jit/Blue)=" << iso_cart.phase_mod << "/"
                  << iso_jit.phase_mod << "/" << iso_blue.phase_mod << "\n";

        if (err_jit > 1e-5 || err_blue > 1e-5 || !bounds_ok ||
            iso_blue.min_dist_ratio < 0.65 || aniso_red < 0.85 || iso_blue.phase_mod > 0.50 || iso_jit.phase_mod > 0.65) {
            std::cerr << "[FAIL] 2D Box isotropy/conservation check failed!\n";
            all_pass = false;
        }

        // Fine-grained 10-bin (0.2 * p_sp per bin) wall-distance density profile in 2D
        {
            MPMSolver2D s_fine2d;
            s_fine2d.initializeGrid(120, 120, 0.01f, 0.01f);
            s_fine2d.addRectangleObject(1, 0.6f, 0.6f, 0.96f, 0.96f, 0.0f, 0.0f, 0.0f,
                                        7850.0f, 200e9f, 0.3f, 400e6f, 1e9f, 0.3f, 600e6f, 4,
                                        MPMParticleDistribution::BlueNoise, MPMBoundaryFilling::Stairstepped);
            const float p_sp2 = 0.01f / 2.0f;
            int bins[10] = {0};
            int bulk_cnt = 0;
            for (const auto& p : s_fine2d.getParticles()) {
                float coords[2] = {p.x[0], p.x[1]};
                for (int ax = 0; ax < 2; ++ax) {
                    float dw = std::min(coords[ax] - 0.12f, 1.08f - coords[ax]);
                    int b = static_cast<int>(std::floor(dw / (0.2f * p_sp2)));
                    if (b >= 0 && b < 10) bins[b]++;
                    else if (dw >= 2.0f * p_sp2 && dw < 22.0f * p_sp2) bulk_cnt++;
                }
            }
            // bulk_cnt covers 20 * p_sp2 = 100 bins of width 0.2 * p_sp2
            double bulk_per_bin = static_cast<double>(bulk_cnt) / 100.0;
            std::cout << "[2D Fine Wall Profile (0.2*p_sp bins 0..2)]:";
            for (int b = 0; b < 10; ++b) {
                double ratio = (bulk_per_bin > 0.0) ? (bins[b] / bulk_per_bin) : 0.0;
                std::cout << " " << std::setprecision(2) << ratio;
                if (ratio < 0.80 || ratio > 1.20) {
                    std::cerr << "\n[FAIL] 2D wall bin " << b << " has crust/depletion ratio=" << ratio << "\n";
                    all_pass = false;
                }
            }
            std::cout << std::setprecision(4) << "\n";
        }

        // 2D Circle bounds check
        MPMSolver2D s_circ;
        s_circ.initializeGrid(40, 40, 0.025f, 0.025f);
        s_circ.addCircleObject(1, 0.5f, 0.5f, 0.25f, 0.0f, 0.0f, 0.0f,
                               7850.0f, 200e9f, 0.3f, 400e6f, 1e9f, 0.3f, 600e6f, 4,
                               MPMParticleDistribution::BlueNoise, MPMBoundaryFilling::Partial);
        bool circ_ok = !s_circ.getParticles().empty();
        for (const auto& p : s_circ.getParticles()) {
            float r = std::hypot(p.x[0] - 0.5f, p.x[1] - 0.5f);
            if (r > 0.2501f) circ_ok = false;
        }
        std::cout << "[2D Circle] N=" << s_circ.getParticles().size()
                  << " | bounds=" << (circ_ok ? "OK" : "FAIL") << "\n";
        if (!circ_ok) all_pass = false;
    }

    // -------------------------------------------------------------------------
    // 2. 3D Box, Sphere, Cylinder: Mass Conservation, Bounds, Isotropy & Fine Wall Profile
    // -------------------------------------------------------------------------
    {
        auto make3DBox = [](MPMParticleDistribution dist) {
            MPMSolver3D s;
            s.initializeGrid(20, 20, 20, 0.04f, 0.04f, 0.04f, 0.0f, 0.0f, 0.0f);
            s.setTransferScheme(MPMTransferScheme::BSpline);
            s.addBoxObject(1, 0.4f, 0.4f, 0.4f, 0.48f, 0.48f, 0.48f,
                           0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
                           7850.0f, 200e9f, 0.3f, 400e6f, 1e9f, 0.3f, 600e6f, 8,
                           dist, MPMBoundaryFilling::Stairstepped);
            return s;
        };

        auto s_cart = make3DBox(MPMParticleDistribution::Cartesian);
        auto s_jit  = make3DBox(MPMParticleDistribution::Jittered);
        auto s_blue = make3DBox(MPMParticleDistribution::BlueNoise);

        double m_cart = totalMass3D(s_cart.getParticles());
        double m_jit  = totalMass3D(s_jit.getParticles());
        double m_blue = totalMass3D(s_blue.getParticles());
        double err_jit  = std::abs(m_jit - m_cart) / m_cart;
        double err_blue = std::abs(m_blue - m_cart) / m_cart;

        bool bounds_ok = true;
        for (const auto& p : s_blue.getParticles()) {
            if (p.x[0] < 0.16f || p.x[0] > 0.64f ||
                p.x[1] < 0.16f || p.x[1] > 0.64f ||
                p.x[2] < 0.16f || p.x[2] > 0.64f) {
                bounds_ok = false;
            }
        }

        const float p_sp = 0.04f / 2.0f;
        auto iso_cart = measureIsotropy3D(s_cart, p_sp, 0.16f, 0.64f, 0.16f, 0.64f, 0.16f, 0.64f);
        auto iso_jit  = measureIsotropy3D(s_jit,  p_sp, 0.16f, 0.64f, 0.16f, 0.64f, 0.16f, 0.64f);
        auto iso_blue = measureIsotropy3D(s_blue, p_sp, 0.16f, 0.64f, 0.16f, 0.64f, 0.16f, 0.64f);
        double aniso_red = 1.0 - (iso_blue.angular_anisotropy / std::max(1.0e-9, iso_cart.angular_anisotropy));

        // Fine-grained 10-bin (0.2 * p_sp per bin) wall-distance density profile along X, Y, Z slabs
        int bins3d[10] = {0};
        int bulk3d = 0;
        for (const auto& p : s_blue.getParticles()) {
            // Sum across all 3 axis-normal wall slabs for high statistical precision
            float coords[3] = {p.x[0], p.x[1], p.x[2]};
            for (int ax = 0; ax < 3; ++ax) {
                float dw = std::min(coords[ax] - 0.16f, 0.64f - coords[ax]);
                int b = static_cast<int>(std::floor(dw / (0.2f * p_sp)));
                if (b >= 0 && b < 10) bins3d[b]++;
                else if (dw >= 2.0f * p_sp && dw < 10.0f * p_sp) bulk3d++;
            }
        }
        // bulk3d covers 8.0 * p_sp = 40 bins of width 0.2 * p_sp
        double bulk3d_per_bin = static_cast<double>(bulk3d) / 40.0;

        std::cout << "[3D Box] N=" << s_blue.getParticles().size()
                  << " | mass_err(Jit/Blue)=" << err_jit << "/" << err_blue
                  << " | bounds=" << (bounds_ok ? "OK" : "FAIL")
                  << " | d_min/p_sp(Jit/Blue)=" << iso_jit.min_dist_ratio << "/" << iso_blue.min_dist_ratio
                  << " | A_aniso(Cart/Jit/Blue)=" << iso_cart.angular_anisotropy << "/"
                  << iso_jit.angular_anisotropy << "/" << iso_blue.angular_anisotropy
                  << " (reduction=" << (aniso_red * 100.0) << "%)"
                  << " | phase_mod(Cart/Jit/Blue)=" << iso_cart.phase_mod << "/"
                  << iso_jit.phase_mod << "/" << iso_blue.phase_mod
                  << " | P2G_mass_CV(Jit/Blue)=" << iso_jit.nodal_mass_cv << "/" << iso_blue.nodal_mass_cv << "\n";

        std::cout << "[3D Fine Wall Profile (0.2*p_sp bins 0..2)]:";
        for (int b = 0; b < 10; ++b) {
            double ratio = (bulk3d_per_bin > 0.0) ? (bins3d[b] / bulk3d_per_bin) : 0.0;
            std::cout << " " << std::setprecision(2) << ratio;
            if (ratio < 0.85 || ratio > 1.15) {
                std::cerr << "\n[FAIL] 3D wall bin " << b << " has crust/depletion ratio=" << ratio << "\n";
                all_pass = false;
            }
        }
        std::cout << std::setprecision(4) << "\n";

        if (err_jit > 1e-5 || err_blue > 1e-5 || !bounds_ok ||
            iso_blue.min_dist_ratio < 0.65 || aniso_red < 0.80 ||
            iso_blue.phase_mod > 0.50 || iso_jit.phase_mod > 0.50 ||
            iso_blue.nodal_mass_cv > 0.010 || iso_jit.nodal_mass_cv > 0.025) {
            std::cerr << "[FAIL] 3D Box isotropy/quadrature-uniformity check failed!\n";
            all_pass = false;
        }

        // Zero-Order GIMP Stress-Divergence & Non-Integer Plate Sub-Rear Uniformity Audit
        // Tests a 6.35 mm plate (31.75 * p_dz at dx = 0.40 mm, PPC = 8) under uniform hydrostatic stress sigma = -p0 * I
        auto auditPlateQuadrature = [&](MPMParticleDistribution dist, const char* name, double max_cv, double max_spur) {
            const float dx_p = 0.0004f;
            MPMSolver3D sp;
            sp.initializeGrid(40, 40, 26, dx_p, dx_p, dx_p, -0.008f, -0.008f, -0.0052f);
            sp.setTransferScheme(MPMTransferScheme::GIMP);
            sp.addCylinderObject(1, 0.0f, 0.0f, 0.0f, 0.0064f, 0.0f, 0.00635f,
                                 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
                                 7850.0f, 210e9f, 0.30f, 1620e6f, 920e6f, 0.72f, 1950e6f, 8,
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
            const double v_cell = static_cast<double>(dx_p) * dx_p * dx_p;
            const double f_scale = p0 * (v_cell / dx_p);
            std::vector<double> sub_rear_m;
            double spur_sum = 0.0;
            int spur_cnt = 0;
            // Rear face is at z = +0.003175 m -> grid plane k where gz in [0.0020, 0.0028] m is sub-rear bending zone
            for (int k = 0; k < sp.getNz(); ++k) {
                const float gz = -0.0052f + (k + 0.5f) * dx_p;
                const bool is_int_z = (std::abs(gz) < 0.0021f);
                const bool is_sub_rear = (gz > 0.0021f && gz < 0.0027f);
                if (!is_int_z && !is_sub_rear) continue;
                for (int j = 0; j < sp.getNy(); ++j) {
                    const float gy = -0.008f + (j + 0.5f) * dx_p;
                    for (int i = 0; i < sp.getNx(); ++i) {
                        const float gx = -0.008f + (i + 0.5f) * dx_p;
                        if (std::hypot(gx, gy) > 0.0046f) continue;
                        const long long sl = gv.slotIndex(i, j, k);
                        if (sl < 0 || static_cast<size_t>(sl) >= gr.size()) continue;
                        const auto& nd = gr[static_cast<size_t>(sl)];
                        if (nd.m <= 0.0f) continue;
                        if (is_sub_rear) sub_rear_m.push_back(nd.m);
                        if (is_int_z) {
                            const double fm = std::sqrt(double(nd.f_int[0])*nd.f_int[0] +
                                                        double(nd.f_int[1])*nd.f_int[1] +
                                                        double(nd.f_int[2])*nd.f_int[2]) / std::sqrt(3.0);
                            spur_sum += fm / f_scale;
                            spur_cnt++;
                        }
                    }
                }
            }
            double cv_sr = 1.0;
            if (sub_rear_m.size() > 4) {
                double mn = std::accumulate(sub_rear_m.begin(), sub_rear_m.end(), 0.0) / sub_rear_m.size();
                double vr = 0.0;
                for (double v : sub_rear_m) vr += (v - mn) * (v - mn);
                cv_sr = std::sqrt(vr / sub_rear_m.size()) / std::max(1.0e-20, mn);
            }
            const double mean_spur = (spur_cnt > 0) ? (spur_sum / spur_cnt) : 1.0;
            std::cout << "[3D 6.35mm Plate GIMP Quadrature " << name << "] sub_rear_CV=" << cv_sr
                      << " | spur_grad=" << mean_spur << "\n";
            if (cv_sr > max_cv || mean_spur > max_spur) {
                std::cerr << "[FAIL] 3D Plate GIMP Quadrature " << name << " exceeded tolerance (cv_sr="
                          << cv_sr << ", spur=" << mean_spur << ")\n";
                all_pass = false;
            }
        };
        auditPlateQuadrature(MPMParticleDistribution::BlueNoise, "BlueNoise", 0.012, 0.020);
        auditPlateQuadrature(MPMParticleDistribution::Jittered,  "Jittered",  0.022, 0.030);

        // 3D Hollow Sphere & Hollow Cylinder bounds check
        MPMSolver3D s_shapes;
        s_shapes.initializeGrid(16, 16, 16, 0.05f, 0.05f, 0.05f, 0.0f, 0.0f, 0.0f);
        s_shapes.addSphereObject(1, 0.4f, 0.4f, 0.4f, 0.25f, 0.12f,
                                 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
                                 7850.0f, 200e9f, 0.3f, 400e6f, 1e9f, 0.3f, 600e6f, 8,
                                 MPMParticleDistribution::BlueNoise, MPMBoundaryFilling::Partial);
        bool sph_ok = !s_shapes.getParticles().empty();
        for (const auto& p : s_shapes.getParticles()) {
            float r = std::sqrt((p.x[0]-0.4f)*(p.x[0]-0.4f) + (p.x[1]-0.4f)*(p.x[1]-0.4f) + (p.x[2]-0.4f)*(p.x[2]-0.4f));
            if (r > 0.2502f || r < 0.1198f) sph_ok = false;
        }
        std::cout << "[3D Hollow Sphere] N=" << s_shapes.getParticles().size()
                  << " | bounds=" << (sph_ok ? "OK" : "FAIL") << "\n";
        if (!sph_ok) all_pass = false;

        MPMSolver3D s_cyl;
        s_cyl.initializeGrid(16, 16, 16, 0.05f, 0.05f, 0.05f, 0.0f, 0.0f, 0.0f);
        s_cyl.addCylinderObject(1, 0.4f, 0.4f, 0.4f, 0.22f, 0.10f, 0.36f,
                                0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
                                7850.0f, 200e9f, 0.3f, 400e6f, 1e9f, 0.3f, 600e6f, 8,
                                MPMParticleDistribution::BlueNoise, MPMBoundaryFilling::Partial);
        bool cyl_ok = !s_cyl.getParticles().empty();
        for (const auto& p : s_cyl.getParticles()) {
            float r_xy = std::hypot(p.x[0] - 0.4f, p.x[1] - 0.4f);
            float dz_c = std::abs(p.x[2] - 0.4f);
            if (r_xy > 0.2202f || r_xy < 0.0998f || dz_c > 0.1802f) cyl_ok = false;
        }
        std::cout << "[3D Hollow Cylinder] N=" << s_cyl.getParticles().size()
                  << " | bounds=" << (cyl_ok ? "OK" : "FAIL") << "\n";
        if (!cyl_ok) all_pass = false;
    }

    // -------------------------------------------------------------------------
    // 3. Genuine Dynamic Physics Check: 3D Rigid-Body Translation + Rotation Conservation
    // -------------------------------------------------------------------------
    {
        MPMSolver3D s_dyn;
        s_dyn.initializeGrid(20, 20, 20, 0.05f, 0.05f, 0.05f, 0.0f, 0.0f, 0.0f);
        s_dyn.setTransferScheme(MPMTransferScheme::BSpline);
        s_dyn.setVelocityScheme(MPMVelocityScheme::APIC);
        s_dyn.addBoxObject(1, 0.45f, 0.5f, 0.5f, 0.25f, 0.25f, 0.25f,
                           10.0f, 0.0f, 0.0f, 0.0f, 0.0f, 5.0f,
                           7850.0f, 200e9f, 0.3f, 400e6f, 1e9f, 0.3f, 600e6f, 8,
                           MPMParticleDistribution::BlueNoise, MPMBoundaryFilling::Stairstepped);

        auto computeMomKE = [](const std::vector<MPMParticle3D>& pts, double& px, double& ke) {
            px = 0.0; ke = 0.0;
            for (const auto& p : pts) {
                px += static_cast<double>(p.m) * p.v[0];
                double v2 = static_cast<double>(p.v[0])*p.v[0] + static_cast<double>(p.v[1])*p.v[1] + static_cast<double>(p.v[2])*p.v[2];
                ke += 0.5 * static_cast<double>(p.m) * v2;
            }
        };

        double px0 = 0.0, ke0 = 0.0;
        computeMomKE(s_dyn.getParticles(), px0, ke0);
        for (int step = 0; step < 30; ++step) {
            s_dyn.step(0.4f);
        }
        double px1 = 0.0, ke1 = 0.0;
        computeMomKE(s_dyn.getParticles(), px1, ke1);

        double e_mom = std::abs(px1 - px0) / std::max(1.0e-12, std::abs(px0));
        double e_ke  = std::abs(ke1 - ke0) / std::max(1.0e-12, std::abs(ke0));
        std::cout << "[3D Dynamic BlueNoise APIC+BSpline] 30 steps | e_mom=" << e_mom
                  << " | e_ke=" << e_ke << "\n";
        if (e_mom > 1.0e-4 || e_ke > 1.0e-3 || std::isnan(e_ke)) {
            std::cerr << "[FAIL] 3D Dynamic conservation failed!\n";
            all_pass = false;
        }
    }

    // -------------------------------------------------------------------------
    // 4. CPU / CUDA Parity Check for BlueNoise
    // -------------------------------------------------------------------------
    {
        MPMSolver3D s_cpu;
        s_cpu.initializeGrid(12, 12, 12, 0.05f, 0.05f, 0.05f, 0.0f, 0.0f, 0.0f);
        s_cpu.addBoxObject(1, 0.3f, 0.3f, 0.3f, 0.25f, 0.25f, 0.25f,
                           1.0f, -2.0f, 0.5f, 0.0f, 0.0f, 2.0f,
                           7850.0f, 200e9f, 0.3f, 400e6f, 1e9f, 0.3f, 600e6f, 8,
                           MPMParticleDistribution::BlueNoise, MPMBoundaryFilling::Stairstepped);

        MPMSolver3DCUDA s_gpu;
        s_gpu.initializeGrid(12, 12, 12, 0.05f, 0.05f, 0.05f, 0.0f, 0.0f, 0.0f);
        s_gpu.addBoxObject(1, 0.3f, 0.3f, 0.3f, 0.25f, 0.25f, 0.25f,
                           1.0f, -2.0f, 0.5f, 0.0f, 0.0f, 2.0f,
                           7850.0f, 200e9f, 0.3f, 400e6f, 1e9f, 0.3f, 600e6f, 8,
                           MPMParticleDistribution::BlueNoise, MPMBoundaryFilling::Stairstepped);

        const auto& p_cpu = s_cpu.getParticles();
        const auto& p_gpu = s_gpu.getParticles();
        bool parity_ok = (p_cpu.size() == p_gpu.size() && !p_cpu.empty());
        float max_diff = 0.0f;
        if (parity_ok) {
            for (size_t i = 0; i < p_cpu.size(); ++i) {
                for (int d = 0; d < 3; ++d) {
                    max_diff = std::max(max_diff, std::abs(p_cpu[i].x[d] - p_gpu[i].x[d]));
                }
            }
            if (max_diff > 1.0e-6f) parity_ok = false;
        }
        std::cout << "[3D CPU/CUDA Parity] N_cpu=" << p_cpu.size() << " N_gpu=" << p_gpu.size()
                  << " | max_pos_diff=" << max_diff << " | " << (parity_ok ? "OK" : "FAIL") << "\n";
        if (!parity_ok) all_pass = false;
    }

    if (all_pass) {
        std::cout << "=== ALL ISOTROPIC SEEDING VERIFICATION TESTS PASSED ===\n";
        return 0;
    } else {
        std::cerr << "=== ONE OR MORE ISOTROPIC SEEDING TESTS FAILED ===\n";
        return 1;
    }
}

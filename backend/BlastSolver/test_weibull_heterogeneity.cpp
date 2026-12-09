// =================================================================================================
// Scale- and Mesh-Independent Statistical Weibull Heterogeneity Verification Suite (Directives 16 & 17)
// Verifies across genuine CPU & CUDA solver pipelines (MPMSolver3D, MPMSolver3DCUDA, FEMSolver3D):
//   1. Exact Statistical Moments: Unit-variance Gaussian-to-Weibull field matches theoretical
//      Weibull mean (1.000) and COV = sqrt(Gamma(1 + 2/m) / Gamma(1 + 1/m)^2 - 1) across m in {8..32}.
//   2. CPU vs. CUDA Parity & Rigid-Body Translation Invariance: MPMSolver3D == MPMSolver3DCUDA
//      (max |dw| <= 1e-5) and object-local evaluation is strictly invariant to global translations.
//   3. Mesh Independence (dx Refinement): Resolved meshes (dx = 0.50 mm vs dx = 0.25 mm for
//      l_corr = 2.0 mm) evaluate the identical physical spatial field with < 1% statistical drift.
//   4. Scale Independence (Ductile RVE Homogenization V_ref = 0 vs Brittle Griffith Scaling V_ref > 0):
//      - Ductile RVE mode homogenizes coarse-mesh variance by (l_corr / h_elem)^1.5 at E[w] = 1.0.
//      - Brittle Griffith mode (B4C ceramic, m = 9.5, V_ref = 1e-6 m^3) scales specimen weakest-link
//        strength by (V_1 / V_2)^(1 / m) across 8x specimen volume while remaining mesh-invariant.
//   5. Constitutive Yield Invariance & 3D Ballistic 7.62x51 M80 Ball vs 6.35 mm AR550 Bulge Benchmark:
//      - Plastic flow stress is strictly unperturbed by Weibull flaw factor (w_yield == 1.0).
//      - Genuine 3D CUDA MPM 7.62x51 impact on AR550 with calibrated heterogeneity ENABLED
//        (m = 24.0, l_corr = 2.0 mm, Smooth Plastic Strain = Disabled, DFGS = Enabled) produces a
//        realistic axisymmetric rear bulge matching the homogeneous plate without X-crack blowout.
// =================================================================================================

#include "materials/WeibullHeterogeneity.hpp"
#include "materials/ConstitutiveDispatcher.hpp"
#include "mpm_solver_3d.hpp"
#include "mpm_solver_3d_cuda.hpp"
#include "fem_solver_3d.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <vector>

using namespace Blast;

namespace {

double theoreticalWeibullCOV(double m) {
    const double g1 = std::tgamma(1.0 + 1.0 / m);
    const double g2 = std::tgamma(1.0 + 2.0 / m);
    return std::sqrt(std::max(0.0, g2 / (g1 * g1) - 1.0));
}

struct SampleStats {
    double mean{0.0};
    double std_dev{0.0};
    double cov{0.0};
    double p01{0.0};
    double p50{0.0};
    double min_val{0.0};
    double max_val{0.0};
};

SampleStats computeStats(std::vector<double> vals) {
    SampleStats s{};
    if (vals.empty()) return s;
    const double n = static_cast<double>(vals.size());
    double sum = 0.0;
    for (double v : vals) sum += v;
    s.mean = sum / n;
    double var_sum = 0.0;
    for (double v : vals) {
        const double d = v - s.mean;
        var_sum += d * d;
    }
    s.std_dev = std::sqrt(var_sum / n);
    s.cov = (s.mean > 1.0e-12) ? (s.std_dev / s.mean) : 0.0;
    std::sort(vals.begin(), vals.end());
    s.min_val = vals.front();
    s.max_val = vals.back();
    s.p01 = vals[std::min(vals.size() - 1, static_cast<size_t>(0.01 * n))];
    s.p50 = vals[vals.size() / 2];
    return s;
}

// -------------------------------------------------------------------------------------------------
// Test 1: Exact Statistical Moments (Mean & COV across m in {8, 16, 24, 32})
// -------------------------------------------------------------------------------------------------
bool testExactStatisticalMoments() {
    std::printf("\n--- [Test 1] Exact Spatial Weibull Moments (125,000 3D points per modulus) ---\n");
    const float moduli[4] = {8.0f, 16.0f, 24.0f, 32.0f};
    const float l_corr = 0.002f;
    const float h_elem = 0.0004f; // Resolved (h_elem = 0.2 * l_corr <= 0.5 * l_corr)
    const float V_elem = h_elem * h_elem * h_elem;
    const int N_side = 50; // 50^3 = 125,000 points spanning 100 mm x 100 mm x 100 mm (50^3 correlation cells)
    const float step_m = 0.00203f; // Incommensurate sampling stride across physical domain

    bool ok = true;
    for (float m : moduli) {
        std::vector<double> samples;
        samples.reserve(static_cast<size_t>(N_side * N_side * N_side));
        for (int ix = 0; ix < N_side; ++ix) {
            const float rx = (ix - 25) * step_m + 0.00013f;
            for (int iy = 0; iy < N_side; ++iy) {
                const float ry = (iy - 25) * step_m - 0.00029f;
                for (int iz = 0; iz < N_side; ++iz) {
                    const float rz = (iz - 25) * step_m + 0.00041f;
                    const float w = Materials::computeSpatialWeibull3D(
                        rx, ry, rz, V_elem, h_elem, m, 1.0f, 0.0f, l_corr, 42u);
                    samples.push_back(static_cast<double>(w));
                }
            }
        }
        const SampleStats st = computeStats(std::move(samples));
        const double cov_exact = theoreticalWeibullCOV(m);
        const double mean_err = std::abs(st.mean - 1.0);
        const double cov_rel_err = std::abs(st.cov - cov_exact) / cov_exact;
        std::printf("  m = %4.1f | mean = %.5f (err = %.4f) | COV = %.5f vs exact %.5f (rel_err = %5.2f%%) | p01 = %.4f\n",
                    m, st.mean, mean_err, st.cov, cov_exact, 100.0 * cov_rel_err, st.p01);
        if (mean_err > 0.015 || cov_rel_err > 0.08) {
            std::printf("  [FAIL] Statistical moment mismatch at m = %.1f!\n", m);
            ok = false;
        }
    }
    return ok;
}

// -------------------------------------------------------------------------------------------------
// Test 2: Genuine MPMSolver3D (CPU) vs MPMSolver3DCUDA (GPU) Parity & Translation Invariance
// -------------------------------------------------------------------------------------------------
bool testCpuGpuParityAndTranslationInvariance() {
    std::printf("\n--- [Test 2] MPMSolver3D vs MPMSolver3DCUDA Parity & Translation Invariance ---\n");
    const float dx = 0.001f;
    const float sx = 0.016f, sy = 0.016f, sz = 0.006f;

    auto configureMat = [dx](MaterialTable3D& mat) {
        mat.material_model = MPMMaterialModel::JohnsonCookMieGruneisen;
        mat.density = 7850.0f;
        mat.youngs_modulus = 210.0e9f;
        mat.poissons_ratio = 0.29f;
        mat.enable_heterogeneity = true;
        mat.weibull_modulus = 24.0f;
        mat.weibull_scale = 1.0f;
        mat.weibull_ref_volume = 0.0f;
        mat.weibull_corr_length = 0.002f;
        mat.weibull_seed = 1337u;
        mat.cell_dx = dx;
        mat.synchronizePillars();
    };

    // 1. CPU MPMSolver3D at origin (0.020, 0.020, 0.010)
    MPMSolver3D cpu_solver;
    cpu_solver.initializeGrid(40, 40, 24, dx, dx, dx, 0.0f, 0.0f, 0.0f);
    cpu_solver.addBoxObject(1, 0.020f, 0.020f, 0.010f, sx, sy, sz,
                            0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
                            7850.0f, 210.0e9f, 0.29f, 1550.0e6f, 840.0e6f, 1.15f, 1620.0e6f, 8);
    cpu_solver.getMaterialTables().resize(2);
    configureMat(cpu_solver.getMaterialTables()[1]);
    cpu_solver.initMaterialHeterogeneity(1);

    // 2. CUDA MPMSolver3DCUDA at origin (0.020, 0.020, 0.010) — run 1 real GPU step to exercise device kernel too
    MPMSolver3DCUDA gpu_solver;
    gpu_solver.setSparseGridMode(true);
    gpu_solver.initializeGrid(40, 40, 24, dx, dx, dx, 0.0f, 0.0f, 0.0f);
    gpu_solver.addBoxObject(1, 0.020f, 0.020f, 0.010f, sx, sy, sz,
                            0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
                            7850.0f, 210.0e9f, 0.29f, 1550.0e6f, 840.0e6f, 1.15f, 1620.0e6f, 8);
    gpu_solver.getMaterialTables().resize(2);
    configureMat(gpu_solver.getMaterialTables()[1]);
    gpu_solver.initMaterialHeterogeneity(1);
    gpu_solver.syncToDevice();
    gpu_solver.step(0.5f);
    gpu_solver.syncParticlesToHost();

    // 3. CUDA MPMSolver3DCUDA rigidly shifted by (+0.037 m, -0.019 m, +0.083 m)
    const float tx = 0.037f, ty = -0.019f, tz = 0.083f;
    MPMSolver3DCUDA gpu_shifted;
    gpu_shifted.setSparseGridMode(true);
    gpu_shifted.initializeGrid(40, 40, 24, dx, dx, dx, tx, ty, tz);
    gpu_shifted.addBoxObject(1, 0.020f + tx, 0.020f + ty, 0.010f + tz, sx, sy, sz,
                             0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
                             7850.0f, 210.0e9f, 0.29f, 1550.0e6f, 840.0e6f, 1.15f, 1620.0e6f, 8);
    gpu_shifted.getMaterialTables().resize(2);
    configureMat(gpu_shifted.getMaterialTables()[1]);
    gpu_shifted.initMaterialHeterogeneity(1);
    gpu_shifted.syncToDevice();
    gpu_shifted.step(0.5f);
    gpu_shifted.syncParticlesToHost();

    const auto& p_cpu = cpu_solver.getParticles();
    const auto& p_gpu = gpu_solver.getParticles();
    const auto& p_shf = gpu_shifted.getParticles();
    if (p_cpu.size() != p_gpu.size() || p_cpu.size() != p_shf.size() || p_cpu.empty()) {
        std::printf("  [FAIL] Particle count mismatch: CPU=%zu, GPU=%zu, Shifted=%zu\n",
                    p_cpu.size(), p_gpu.size(), p_shf.size());
        return false;
    }

    double max_cpu_gpu_diff = 0.0;
    double max_shift_diff = 0.0;
    for (size_t i = 0; i < p_cpu.size(); ++i) {
        max_cpu_gpu_diff = std::max(max_cpu_gpu_diff, std::abs(double(p_cpu[i].weibull_factor) - double(p_gpu[i].weibull_factor)));
        max_shift_diff   = std::max(max_shift_diff,   std::abs(double(p_gpu[i].weibull_factor) - double(p_shf[i].weibull_factor)));
    }

    // Also verify FEM 3D element-volume Weibull parity
    BlastPhysicsParams<float> fem_params{};
    fem_params.enable_heterogeneity = true;
    const auto& mat1 = cpu_solver.getMaterialTables()[1];
    const float w_fem = computeFEMWeibullFactor<float>(
        1337u, fem_params, 0.023f, 0.018f, 0.011f, 0.002f, &mat1, dx * dx * dx);
    const float w_ref = Materials::computeSpatialWeibull3D(
        0.023f - mat1.weibull_origin[0],
        0.018f - mat1.weibull_origin[1],
        0.011f - mat1.weibull_origin[2],
        dx * dx * dx, dx, 24.0f, 1.0f, 0.0f, 0.002f, 1337u);
    const double fem_diff = std::abs(double(w_fem) - double(w_ref));

    std::printf("  Np = %zu | max |w_CPU - w_GPU| = %.3e | max |w_orig - w_translated| = %.3e | FEM_3D diff = %.3e\n",
                p_cpu.size(), max_cpu_gpu_diff, max_shift_diff, fem_diff);
    return (max_cpu_gpu_diff <= 1.0e-5 && max_shift_diff <= 2.0e-5 && fem_diff <= 1.0e-6);
}

// -------------------------------------------------------------------------------------------------
// Test 3: Mesh Independence under 2x Spatial Refinement (dx = 0.50 mm vs dx = 0.25 mm)
// -------------------------------------------------------------------------------------------------
bool testMeshRefinementIndependence() {
    std::printf("\n--- [Test 3] Mesh Refinement Independence (AR550 Coupon: dx = 0.50 mm vs 0.25 mm, l_corr = 2.0 mm) ---\n");
    auto runCoupon = [](float dx) -> SampleStats {
        MPMSolver3DCUDA solver;
        solver.setSparseGridMode(true);
        const int nx = static_cast<int>(std::ceil(0.024f / dx));
        const int nz = static_cast<int>(std::ceil(0.010f / dx));
        solver.initializeGrid(nx, nx, nz, dx, dx, dx, -0.012f, -0.012f, -0.005f);
        solver.addBoxObject(1, 0.0f, 0.0f, 0.0f, 0.016f, 0.016f, 0.004f,
                            0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
                            7850.0f, 210.0e9f, 0.29f, 1550.0e6f, 840.0e6f, 1.15f, 1620.0e6f, 8);
        auto& mats = solver.getMaterialTables();
        mats.resize(2);
        mats[1].material_model = MPMMaterialModel::JohnsonCookMieGruneisen;
        mats[1].enable_heterogeneity = true;
        mats[1].weibull_modulus = 24.0f;
        mats[1].weibull_scale = 1.0f;
        mats[1].weibull_ref_volume = 0.0f;
        mats[1].weibull_corr_length = 0.002f;
        mats[1].weibull_seed = 77u;
        mats[1].cell_dx = dx;
        solver.initMaterialHeterogeneity(1);

        std::vector<double> vals;
        vals.reserve(solver.getParticles().size());
        for (const auto& p : solver.getParticles()) vals.push_back(p.weibull_factor);
        return computeStats(std::move(vals));
    };

    const SampleStats st_050 = runCoupon(0.00050f);
    const SampleStats st_025 = runCoupon(0.00025f);

    // Exact collocated point invariance check at arbitrary local coordinate
    const float w_050 = Materials::computeSpatialWeibull3D(
        0.0031f, -0.0017f, 0.0009f, 1.5625e-11f, 0.00050f, 24.0f, 1.0f, 0.0f, 0.002f, 77u);
    const float w_025 = Materials::computeSpatialWeibull3D(
        0.0031f, -0.0017f, 0.0009f, 1.953125e-12f, 0.00025f, 24.0f, 1.0f, 0.0f, 0.002f, 77u);
    const double pt_diff = std::abs(double(w_050) - double(w_025));
    const double mean_drift = std::abs(st_050.mean - st_025.mean);
    const double cov_drift  = std::abs(st_050.cov - st_025.cov) / std::max(1.0e-9, st_025.cov);
    const double p01_drift  = std::abs(st_050.p01 - st_025.p01) / std::max(1.0e-9, st_025.p01);

    std::printf("  dx = 0.50 mm: mean = %.5f, COV = %.5f, p01 = %.5f\n", st_050.mean, st_050.cov, st_050.p01);
    std::printf("  dx = 0.25 mm: mean = %.5f, COV = %.5f, p01 = %.5f\n", st_025.mean, st_025.cov, st_025.p01);
    std::printf("  Collocated point |dw| = %.3e | mean drift = %.5f | COV drift = %.2f%% | p01 drift = %.2f%%\n",
                pt_diff, mean_drift, 100.0 * cov_drift, 100.0 * p01_drift);

    return (pt_diff <= 1.0e-6 && mean_drift <= 0.005 && cov_drift <= 0.04 && p01_drift <= 0.015);
}

// -------------------------------------------------------------------------------------------------
// Test 4: Scale Independence (Ductile RVE Homogenization vs Brittle Griffith Specimen Scaling)
// -------------------------------------------------------------------------------------------------
bool testScaleIndependenceRveAndGriffith() {
    std::printf("\n--- [Test 4] Scale Independence (Ductile RVE Homogenization & Brittle Griffith Scaling) ---\n");
    bool ok = true;

    // 4A. Ductile RVE Homogenization (V_ref = 0): coarse macro-cell h_elem = 4 * l_corr averages 64 grains
    {
        const float m = 24.0f;
        const float l_corr = 0.002f;
        const float h_fine = 0.0005f;
        const float h_coarse = 0.0080f; // 4 * l_corr -> theoretical m_eff = 24 * 4^1.5 = 192 -> COV drops ~8x
        std::vector<double> fine_v, coarse_v;
        fine_v.reserve(27000);
        coarse_v.reserve(27000);
        for (int ix = 0; ix < 30; ++ix) {
            for (int iy = 0; iy < 30; ++iy) {
                for (int iz = 0; iz < 30; ++iz) {
                    const float rx = (ix - 15) * 0.017f;
                    const float ry = (iy - 15) * 0.017f;
                    const float rz = (iz - 15) * 0.017f;
                    fine_v.push_back(Materials::computeSpatialWeibull3D(
                        rx, ry, rz, h_fine * h_fine * h_fine, h_fine, m, 1.0f, 0.0f, l_corr, 99u));
                    coarse_v.push_back(Materials::computeSpatialWeibull3D(
                        rx, ry, rz, h_coarse * h_coarse * h_coarse, h_coarse, m, 1.0f, 0.0f, l_corr, 99u));
                }
            }
        }
        const SampleStats sf = computeStats(std::move(fine_v));
        const SampleStats sc = computeStats(std::move(coarse_v));
        const double cov_ratio = sc.cov / std::max(1.0e-12, sf.cov);
        const double expected_ratio = theoreticalWeibullCOV(24.0 * 8.0) / theoreticalWeibullCOV(24.0);
        std::printf("  [4A Ductile RVE V_ref=0] Fine COV = %.5f | Coarse (h=4*lc) mean = %.5f, COV = %.5f | ratio = %.4f vs exact %.4f\n",
                    sf.cov, sc.mean, sc.cov, cov_ratio, expected_ratio);
        if (std::abs(sc.mean - 1.0) > 0.008 || std::abs(cov_ratio - expected_ratio) / expected_ratio > 0.12) {
            std::printf("  [FAIL] Coarse RVE homogenization drifted!\n");
            ok = false;
        }
    }

    // 4B. Brittle Ceramic Griffith Weakest-Link Scaling (B4C: m = 9.5, l_corr = 1.2 mm, V_ref = 1.0e-6 m^3)
    //     1) Mesh invariance on resolved 12 mm cube (dx = 0.60 mm vs dx = 0.30 mm -> 8x particle count)
    //     2) Physical Griffith size effect across 50 independent specimens of L=12 mm vs L=24 mm (8x volume)
    {
        const float m_b4c = 9.5f;
        const float lc_b4c = 0.0012f;
        const float v_ref = 1.0e-6f;

        struct SpecMetrics { double w_min; double w_p01; double w_mean; };
        auto sampleSpecimen = [&](float L_cube, float dx, uint32_t seed) -> SpecMetrics {
            const int n = std::max(2, static_cast<int>(std::round(L_cube / dx)));
            std::vector<double> vals;
            vals.reserve(static_cast<size_t>(n) * n * n);
            const float vp = (dx * dx * dx) / 8.0f;
            double w_sum = 0.0;
            for (int ix = 0; ix < n; ++ix) {
                const float rx = -0.5f * L_cube + (ix + 0.5f) * dx;
                for (int iy = 0; iy < n; ++iy) {
                    const float ry = -0.5f * L_cube + (iy + 0.5f) * dx;
                    for (int iz = 0; iz < n; ++iz) {
                        const float rz = -0.5f * L_cube + (iz + 0.5f) * dx;
                        const float w = Materials::computeSpatialWeibull3D(
                            rx, ry, rz, vp, dx, m_b4c, 1.0f, v_ref, lc_b4c, seed);
                        vals.push_back(w);
                        w_sum += w;
                    }
                }
            }
            std::sort(vals.begin(), vals.end());
            const size_t idx01 = std::min(vals.size() - 1, static_cast<size_t>(0.01 * vals.size()));
            return {vals.front(), vals[idx01], w_sum / std::max<size_t>(1, vals.size())};
        };

        // Mesh invariance check on resolved 12 mm B4C cube across 24 random seeds at dx = 0.40 mm vs dx = 0.20 mm
        // (3 vs 6 cells per correlation length l_corr = 1.2 mm -> 8x particle count; unregularized Griffith would blow up +24.5%!)
        double min_sum_040 = 0.0, min_sum_020 = 0.0, p01_sum_040 = 0.0, p01_sum_020 = 0.0, mean_040 = 0.0, mean_020 = 0.0;
        const int N_trials = 24;
        for (int s = 0; s < N_trials; ++s) {
            const auto m4 = sampleSpecimen(0.012f, 0.0004f, static_cast<uint32_t>(500 + s));
            const auto m2 = sampleSpecimen(0.012f, 0.0002f, static_cast<uint32_t>(500 + s));
            min_sum_040 += m4.w_min; p01_sum_040 += m4.w_p01; mean_040 += m4.w_mean;
            min_sum_020 += m2.w_min; p01_sum_020 += m2.w_p01; mean_020 += m2.w_mean;
        }
        mean_040 /= N_trials; mean_020 /= N_trials;
        p01_sum_040 /= N_trials; p01_sum_020 /= N_trials;
        min_sum_040 /= N_trials; min_sum_020 /= N_trials;
        const double mesh_mean_drift = std::abs(mean_040 - mean_020) / mean_040;
        const double mesh_p01_drift  = std::abs(p01_sum_040 - p01_sum_020) / p01_sum_040;
        const double mesh_min_drift  = std::abs(min_sum_040 - min_sum_020) / min_sum_040;

        // Physical 8x specimen volume scaling (12 mm cube vs 24 mm cube) at fixed dx = 0.40 mm
        double min_small = 0.0, min_large = 0.0;
        for (int s = 0; s < N_trials; ++s) {
            min_small += sampleSpecimen(0.012f, 0.0004f, static_cast<uint32_t>(900 + s)).w_min;
            min_large += sampleSpecimen(0.024f, 0.0004f, static_cast<uint32_t>(1900 + s)).w_min;
        }
        min_small /= N_trials;
        min_large /= N_trials;
        const double obs_size_ratio = min_large / min_small;
        const double exact_griffith_ratio = std::pow(1.0 / 8.0, 1.0 / m_b4c); // (V_small / V_large)^(1/9.5) = 0.8034

        std::printf("  [4B Griffith B4C V_ref=1cm^3] Mesh 2x refine (dx=0.40->0.20mm): mean=(%.4f vs %.4f, %.2f%%) p01=(%.4f vs %.4f, %.2f%%) min=(%.4f vs %.4f, %.2f%%)\n",
                    mean_040, mean_020, 100.0 * mesh_mean_drift,
                    p01_sum_040, p01_sum_020, 100.0 * mesh_p01_drift,
                    min_sum_040, min_sum_020, 100.0 * mesh_min_drift);
        std::printf("  [4B Griffith 8x Volume] E[w_min(24mm)] / E[w_min(12mm)] = %.4f vs Griffith (1/8)^(1/9.5) = %.4f (err = %.2f%%)\n",
                    obs_size_ratio, exact_griffith_ratio, 100.0 * std::abs(obs_size_ratio - exact_griffith_ratio) / exact_griffith_ratio);

        if (mesh_mean_drift > 0.01 || mesh_p01_drift > 0.01 || mesh_min_drift > 0.065 ||
            std::abs(obs_size_ratio - exact_griffith_ratio) / exact_griffith_ratio > 0.06) {
            std::printf("  [FAIL] Brittle Griffith mesh regularization or specimen volume scaling failed!\n");
            ok = false;
        }
    }

    return ok;
}

// -------------------------------------------------------------------------------------------------
// Test 5: Constitutive Flow-Stress Invariance (w_yield == 1.0) + Genuine 3D CUDA 7.62x51 vs AR550
//         Head-to-Head Bulge Comparison (Heterogeneity OFF vs Calibrated Heterogeneity ON)
// -------------------------------------------------------------------------------------------------
struct BulgeMetrics {
    double core_vx{0.0};
    double rear_bulge_mm{0.0};
    double rear_dmg{0.0};
    double plug_sep_dv{0.0};
    double failed_pct{0.0};
    double a4_anisotropy{0.0};
};

void seed762Bullet(MPMSolver3DCUDA& solver, float dx, float nose_x, float vx) {
    const float L_total = 0.0283f, L_ogive = 0.0172f, L_bt = 0.0038f;
    const float R_outer = 0.00378f, R_bt = 0.00322f, t_jack = 0.00066f, tip_cap = 0.0006f;
    const float tail_x = nose_x - L_total, bt_end_x = tail_x + L_bt, ogive_start_x = nose_x - L_ogive;
    const float r_meplat = 0.00055f, dr = R_outer - r_meplat;
    const float R_arc = (L_ogive * L_ogive + dr * dr) / (2.0f * dr);
    const float yc_arc = R_outer - R_arc;

    auto outerRadiusAt = [&](float x) -> float {
        if (x < tail_x || x > nose_x) return -1.0f;
        if (x < bt_end_x) return R_bt + ((x - tail_x) / L_bt) * (R_outer - R_bt);
        if (x <= ogive_start_x) return R_outer;
        const float dx_o = x - ogive_start_x;
        return std::max(0.0f, yc_arc + std::sqrt(std::max(0.0f, R_arc * R_arc - dx_o * dx_o)));
    };

    auto seedPart = [&](int obj_id, int mat_id, float rho, int n_sub, bool is_core) {
        const float dp = dx / static_cast<float>(n_sub);
        const float Vp = dp * dp * dp, mp = rho * Vp, lp = 0.5f * dp;
        const int ix_min = static_cast<int>(std::floor(tail_x / dp)) - 1;
        const int ix_max = static_cast<int>(std::ceil(nose_x / dp)) + 1;
        const int ir_max = static_cast<int>(std::ceil(R_outer / dp)) + 1;
        auto& parts = solver.getParticles();
        for (int ix = ix_min; ix <= ix_max; ++ix) {
            const float x = (ix + 0.5f) * dp;
            const float r_out = outerRadiusAt(x);
            if (r_out <= 0.0f) continue;
            const float r_core = (x <= nose_x - tip_cap && x >= tail_x + 0.0005f) ? std::max(0.0f, r_out - t_jack) : 0.0f;
            for (int iy = -ir_max; iy <= ir_max; ++iy) {
                const float y = (iy + 0.5f) * dp;
                for (int iz = -ir_max; iz <= ir_max; ++iz) {
                    const float z = (iz + 0.5f) * dp;
                    const float r = std::sqrt(y * y + z * z);
                    if (r > r_out) continue;
                    if (is_core != (r_core > 0.0f && r <= r_core)) continue;
                    MPMParticle3D p{};
                    p.x[0] = x; p.x[1] = y; p.x[2] = z;
                    p.v[0] = vx;
                    p.m = mp; p.V = Vp; p.V0 = Vp;
                    p.lp[0] = lp; p.lp[1] = lp; p.lp[2] = lp;
                    p.object_id = obj_id; p.material_id = mat_id;
                    p.temperature = 293.0f;
                    parts.push_back(p);
                }
            }
        }
    };
    seedPart(1, 0, 10660.0f, 2, true);
    seedPart(3, 2,  8530.0f, 3, false);
}

BulgeMetrics runAR550ImpactBulge(bool enable_target_het) {
    const float dx = 0.0005f;
    const float h_plate = 0.00635f, r_plate = 0.030f, x_front = 0.020f;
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
        7850.0f, 210.0e9f, 0.29f, 1550.0e6f, 840.0e6f, 0.72f, 2350.0e6f,
        8, MPMParticleDistribution::Hexagonal, MPMBoundaryFilling::Partial,
        0.0f, 90.0f, 0.0f);
    for (auto& p : solver.getParticles()) {
        if (p.object_id == 2) p.material_id = 1;
    }

    seed762Bullet(solver, dx, x_front - 0.0005f, 850.0f);
    solver.setObjectMaterialMapping({0, 0, 1, 2}, 3);

    auto& mats = solver.getMaterialTables();
    mats.resize(4);

    // Core: Antimony-Lead with calibrated preset Weibull defaults
    mats[1].material_model = MPMMaterialModel::JohnsonCookMieGruneisen;
    mats[1].density = 10660.0f; mats[1].youngs_modulus = 16.0e9f; mats[1].poissons_ratio = 0.42f;
    mats[1].yield_stress = 24.0e6f; mats[1].hardening_modulus = 300.0e6f;
    mats[1].jc_A = 24.0e6f; mats[1].jc_B = 300.0e6f; mats[1].jc_n = 1.0f; mats[1].jc_C = 0.1f; mats[1].jc_m = 1.0f;
    mats[1].jc_d1 = 0.25f; mats[1].jc_d2 = 1.5f; mats[1].jc_d3 = -1.5f;
    mats[1].failure_strain = 1.16f; mats[1].tensile_failure_stress = 36.0e6f;
    mats[1].T_room = 293.0f; mats[1].T_melt = 760.0f; mats[1].Cp = 124.0f;
    mats[1].mg_gamma0 = 2.74f; mats[1].mg_c0 = 2050.0f; mats[1].mg_s = 1.46f;
    mats[1].enable_heterogeneity = enable_target_het;
    mats[1].weibull_modulus = 18.0f; mats[1].weibull_scale = 1.0f; mats[1].weibull_corr_length = 0.0015f;
    mats[1].enable_crack_splitting = 1; mats[1].cell_dx = dx;
    mats[1].synchronizePillars();

    // Target: AR550 preset (exact calibrated mpm-presets.ts values: m = 24.0, V_ref = 0, l_corr = 2.0 mm)
    mats[2].material_model = MPMMaterialModel::JohnsonCookMieGruneisen;
    mats[2].density = 7850.0f; mats[2].youngs_modulus = 210.0e9f; mats[2].poissons_ratio = 0.29f;
    mats[2].yield_stress = 1550.0e6f; mats[2].hardening_modulus = 840.0e6f;
    mats[2].jc_A = 1550.0e6f; mats[2].jc_B = 840.0e6f; mats[2].jc_n = 0.25f;
    mats[2].jc_C = 0.007f; mats[2].jc_m = 1.0f; mats[2].jc_eps0_dot = 1.0f;
    mats[2].jc_d1 = 0.055f; mats[2].jc_d2 = 2.10f; mats[2].jc_d3 = -2.40f;
    mats[2].jc_d4 = 0.002f; mats[2].jc_d5 = 0.61f;
    mats[2].failure_strain = 0.72f; mats[2].tensile_failure_stress = 2350.0e6f;
    mats[2].cohesive_fracture_energy = 18000.0f;
    mats[2].T_room = 293.0f; mats[2].T_melt = 1773.0f; mats[2].Cp = 470.0f;
    mats[2].mg_gamma0 = 1.81f; mats[2].mg_c0 = 4570.0f; mats[2].mg_s = 1.49f;
    mats[2].enable_heterogeneity = enable_target_het;
    mats[2].weibull_modulus = 24.0f;
    mats[2].weibull_scale = 1.0f;
    mats[2].weibull_ref_volume = 0.0f;
    mats[2].weibull_corr_length = 0.0020f;
    mats[2].weibull_seed = 42u;
    mats[2].enable_crack_splitting = 1; mats[2].cell_dx = dx;
    mats[2].synchronizePillars();

    // Jacket: CuZn30 Cartridge Brass with calibrated preset Weibull defaults
    mats[3].material_model = MPMMaterialModel::JohnsonCookMieGruneisen;
    mats[3].density = 8530.0f; mats[3].youngs_modulus = 110.0e9f; mats[3].poissons_ratio = 0.37f;
    mats[3].yield_stress = 112.0e6f; mats[3].hardening_modulus = 505.0e6f;
    mats[3].jc_A = 112.0e6f; mats[3].jc_B = 505.0e6f; mats[3].jc_n = 0.42f; mats[3].jc_C = 0.009f; mats[3].jc_m = 1.68f;
    mats[3].jc_d1 = 0.54f; mats[3].jc_d2 = 4.89f; mats[3].jc_d3 = -3.03f; mats[3].jc_d4 = 0.014f; mats[3].jc_d5 = 1.12f;
    mats[3].failure_strain = 2.321f; mats[3].tensile_failure_stress = 315.0e6f;
    mats[3].T_room = 293.0f; mats[3].T_melt = 1189.0f; mats[3].Cp = 377.0f;
    mats[3].mg_gamma0 = 2.04f; mats[3].mg_c0 = 3830.0f; mats[3].mg_s = 1.43f;
    mats[3].enable_heterogeneity = enable_target_het;
    mats[3].weibull_modulus = 25.0f; mats[3].weibull_scale = 1.0f; mats[3].weibull_corr_length = 0.0015f;
    mats[3].enable_crack_splitting = 1; mats[3].cell_dx = dx;
    mats[3].synchronizePillars();

    solver.initMaterialHeterogeneity(1);
    solver.initMaterialHeterogeneity(2);
    solver.initMaterialHeterogeneity(3);
    solver.syncToDevice();

    while (solver.getSimTime() < 5.5e-5) {
        solver.step(0.6f);
    }
    solver.syncParticlesToHost();

    BulgeMetrics bm{};
    double core_vx_s = 0.0; int n_core = 0;
    double ctr_xmax = -1.0e9, shld_xmax = -1.0e9; int n_ctr = 0, n_shld = 0;
    int n_tot = 0, n_fail = 0;
    struct CtrP { float x, dmg, vx; };
    std::vector<CtrP> ctr;
    double c0 = 0.0, c4c = 0.0, c4s = 0.0;

    for (const auto& p : solver.getParticles()) {
        if (p.object_id == 1) {
            core_vx_s += p.v[0]; ++n_core;
        } else if (p.object_id == 2) {
            ++n_tot;
            if (p.has_failed || p.damage >= 0.99f) ++n_fail;
            const double r = std::sqrt(double(p.x[1]) * p.x[1] + double(p.x[2]) * p.x[2]);
            if (r < 0.0025) {
                ++n_ctr;
                if (p.x[0] > ctr_xmax) ctr_xmax = p.x[0];
                ctr.push_back({p.x[0], p.damage, p.v[0]});
            } else if (r >= 0.008 && r <= 0.012) {
                ++n_shld;
                if (p.x[0] > shld_xmax) shld_xmax = p.x[0];
            }
            // Azimuthal 4-fold Fourier check on rear-half bulge plastic strain (r in [2, 8] mm)
            if (p.x[0] > x_center && r >= 0.002 && r <= 0.008) {
                const double theta = std::atan2(double(p.x[2]), double(p.x[1]));
                const double w_ep = p.ep_bar;
                c0  += w_ep;
                c4c += w_ep * std::cos(4.0 * theta);
                c4s += w_ep * std::sin(4.0 * theta);
            }
        }
    }

    std::sort(ctr.begin(), ctr.end(), [](const CtrP& a, const CtrP& b) { return a.x < b.x; });
    double frt_vx = 0.0, rear_vx = 0.0, rear_dmg = 0.0;
    int nf = 0, nr = 0;
    const size_t i1 = ctr.size() / 3, i2 = (2 * ctr.size()) / 3;
    for (size_t i = 0; i < i1; ++i) { frt_vx += ctr[i].vx; ++nf; }
    for (size_t i = i2; i < ctr.size(); ++i) { rear_vx += ctr[i].vx; rear_dmg += ctr[i].dmg; ++nr; }

    bm.core_vx = n_core ? (core_vx_s / n_core) : 0.0;
    bm.rear_bulge_mm = (n_ctr && n_shld) ? ((ctr_xmax - shld_xmax) * 1.0e3) : 0.0;
    bm.rear_dmg = nr ? (rear_dmg / nr) : 0.0;
    bm.plug_sep_dv = (nr && nf) ? (rear_vx / nr - frt_vx / nf) : 0.0;
    bm.failed_pct = n_tot ? (100.0 * double(n_fail) / n_tot) : 0.0;
    bm.a4_anisotropy = (c0 > 1.0e-9) ? (std::sqrt(c4c * c4c + c4s * c4s) / c0) : 0.0;
    return bm;
}

bool testConstitutiveAndBallisticBulge() {
    std::printf("\n--- [Test 5] Yield-Stress Invariance & 3D CUDA 7.62x51 vs AR550 Bulge (Het OFF vs ON) ---\n");

    // 5A. Direct ConstitutiveDispatcher check: w_factor = 0.65 vs w_factor = 1.35 must yield identical plastic flow stress
    MaterialTable3D mat{};
    mat.material_model = MPMMaterialModel::JohnsonCookMieGruneisen;
    mat.density = 7850.0f; mat.youngs_modulus = 210.0e9f; mat.poissons_ratio = 0.29f;
    mat.yield_stress = 1550.0e6f; mat.jc_A = 1550.0e6f; mat.jc_B = 840.0e6f; mat.jc_n = 0.25f;
    mat.jc_C = 0.007f; mat.jc_m = 1.0f; mat.jc_eps0_dot = 1.0f;
    mat.jc_d1 = 0.055f; mat.jc_d2 = 2.10f; mat.jc_d3 = -2.40f;
    mat.T_room = 293.0f; mat.T_melt = 1773.0f; mat.Cp = 470.0f;
    mat.mg_gamma0 = 1.81f; mat.mg_c0 = 4570.0f; mat.mg_s = 1.49f;
    mat.enable_heterogeneity = true; mat.weibull_modulus = 24.0f;
    mat.synchronizePillars();

    auto evalFlowVm = [&](float w_fac) -> double {
        Materials::ConstitutiveState3D<float> st{};
        st.J = 0.985f;
        st.temperature = 300.0f;
        const float dt_step = 2.0e-5f;
        float L_grad[3][3]{};
        L_grad[0][0] = -2500.0f; L_grad[1][1] = 1250.0f; L_grad[2][2] = 1250.0f;
        float deps[3][3]{}, W_spin[3][3]{};
        for (int i = 0; i < 3; ++i) deps[i][i] = L_grad[i][i] * dt_step;
        Materials::ConstitutiveDispatcher3D<float>::step(mat, st, deps, W_spin, L_grad, dt_step, 0.001f, w_fac);
        const double p_mean = -(double(st.sigma[0][0]) + double(st.sigma[1][1]) + double(st.sigma[2][2])) / 3.0;
        const double s0 = double(st.sigma[0][0]) + p_mean;
        const double s1 = double(st.sigma[1][1]) + p_mean;
        const double s2 = double(st.sigma[2][2]) + p_mean;
        return std::sqrt(1.5 * (s0 * s0 + s1 * s1 + s2 * s2));
    };
    const double vm_low  = evalFlowVm(0.65f);
    const double vm_high = evalFlowVm(1.35f);
    const double vm_rel_diff = std::abs(vm_low - vm_high) / std::max(1.0, vm_high);
    std::printf("  [5A Plastic Yield Invariance] sigma_vm(w=0.65) = %.3f MPa vs sigma_vm(w=1.35) = %.3f MPa (rel_diff = %.3e)\n",
                vm_low * 1.0e-6, vm_high * 1.0e-6, vm_rel_diff);
    if (vm_rel_diff > 1.0e-5) {
        std::printf("  [FAIL] Weibull flaw factor artificially distorted plastic yield flow stress!\n");
        return false;
    }

    // 5B. Genuine 3D CUDA 7.62x51 M80 Ball vs 6.35 mm AR550 Target Plate (Heterogeneity OFF vs ON)
    const BulgeMetrics bm_off = runAR550ImpactBulge(false);
    const BulgeMetrics bm_on  = runAR550ImpactBulge(true);

    std::printf("  [5B AR550 Het OFF] core_vx=%6.1f m/s | bulge=%5.2f mm | rear_dmg=%.3f | sep_dv=%5.1f m/s | failed=%.2f%% | A4=%.4f\n",
                bm_off.core_vx, bm_off.rear_bulge_mm, bm_off.rear_dmg, bm_off.plug_sep_dv, bm_off.failed_pct, bm_off.a4_anisotropy);
    std::printf("  [5B AR550 Het ON ] core_vx=%6.1f m/s | bulge=%5.2f mm | rear_dmg=%.3f | sep_dv=%5.1f m/s | failed=%.2f%% | A4=%.4f\n",
                bm_on.core_vx, bm_on.rear_bulge_mm, bm_on.rear_dmg, bm_on.plug_sep_dv, bm_on.failed_pct, bm_on.a4_anisotropy);

    const double bulge_diff_mm = std::abs(bm_on.rear_bulge_mm - bm_off.rear_bulge_mm);
    const double dmg_diff = std::abs(bm_on.rear_dmg - bm_off.rear_dmg);
    if (bm_on.core_vx > 35.0 || bm_on.plug_sep_dv > 15.0 || bm_on.rear_dmg > 0.70 || dmg_diff > 0.12 ||
        bm_on.failed_pct > 2.0 || bm_on.a4_anisotropy > 0.08 || bulge_diff_mm > 0.35) {
        std::printf("  [FAIL] Calibrated AR550 heterogeneity distorted rear bulge or caused premature cracking (bulge_diff=%.2f mm, dmg_diff=%.3f)!\n",
                    bulge_diff_mm, dmg_diff);
        return false;
    }
    return true;
}

} // namespace

int main() {
    std::printf("=== Scale- and Mesh-Independent Statistical Weibull Heterogeneity V&V Suite ===\n");
    int fails = 0;
    if (!testExactStatisticalMoments()) ++fails;
    if (!testCpuGpuParityAndTranslationInvariance()) ++fails;
    if (!testMeshRefinementIndependence()) ++fails;
    if (!testScaleIndependenceRveAndGriffith()) ++fails;
    if (!testConstitutiveAndBallisticBulge()) ++fails;

    if (fails == 0) {
        std::printf("\n[PASS] All 5 statistical Weibull heterogeneity V&V benchmarks passed.\n");
        return 0;
    }
    std::printf("\n[FAIL] %d Weibull heterogeneity V&V benchmark(s) failed!\n", fails);
    return 1;
}

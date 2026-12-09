// Quantitative 3D MPM Host RAM & GPU VRAM Memory Audit Verification Test
// Verifies Phases 1-4 memory optimizations using genuine production MPMSolver3DCUDA
// execution, real /proc/self/status RSS/HWM readings, and live cudaMemGetInfo deltas.

#include "mpm_solver_3d_cuda.hpp"
#include "AsyncVTKWriter.hpp"
#include "system_memory_guard.hpp"

#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

using namespace Blast;

static size_t readLinuxProcKB(const std::string& key) {
    std::ifstream f("/proc/self/status");
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind(key, 0) == 0) {
            std::istringstream iss(line.substr(key.size()));
            size_t kb = 0;
            iss >> kb;
            return kb;
        }
    }
    return 0;
}

static double getHostRSS_MiB() {
    return static_cast<double>(readLinuxProcKB("VmRSS:")) / 1024.0;
}

static double getHostHWM_MiB() {
    return static_cast<double>(readLinuxProcKB("VmHWM:")) / 1024.0;
}

static double getUsedVRAM_MiB() {
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return 0.0;
    return static_cast<double>(total_b - free_b) / (1024.0 * 1024.0);
}

int main() {
    std::printf("=====================================================================\n");
    std::printf("  3D MPM Host RAM & GPU VRAM Memory Optimization Audit (Phases 1-4)\n");
    std::printf("=====================================================================\n\n");

    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        std::printf("[SKIP] No CUDA GPU available.\n");
        return 0;
    }

    int failures = 0;

    // -------------------------------------------------------------------------
    // Test 1: 1,000,000 particles | BSpline + APIC | Sparse 8x8x8 Grid | Mirror Release
    // -------------------------------------------------------------------------
    {
        std::printf("[Test 1] 1,000,000 Particles | BSpline + APIC | Sparse 128x128x128 | Host Mirror Release\n");
        const double rss_before = getHostRSS_MiB();
        const double vram_before = getUsedVRAM_MiB();

        MPMSolver3DCUDA solver;
        const int nx = 128, ny = 128, nz = 128; // 2,097,152 dense grid nodes (~201 MiB if dense!)
        const float dx = 0.01f;
        solver.initializeGrid(nx, ny, nz, dx, dx, dx, 0.0f, 0.0f, 0.0f);
        solver.setSparseGridMode(true);
        solver.setTransferScheme(MPMTransferScheme::BSpline);
        solver.setVelocityScheme(MPMVelocityScheme::APIC);
        solver.setTimeScheme(MPMTimeIntegrationScheme::Leapfrog);
        solver.setContactMethod(MPMContactMethod::SingleVelocity);
        solver.setRetainHostMirror(false);

        // Box of 50x50x50 cells at 8 PPC = 1,000,000 particles
        solver.addBoxObject(
            1, 0.64f, 0.64f, 0.64f, 0.50f, 0.50f, 0.50f,
            10.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
            7850.0f, 200.0e9f, 0.30f, 400.0e6f, 0.0f, 1.0f, 1.0e9f, 8);

        const size_t np_seeded = solver.getParticleCount();
        const double rss_after_seed = getHostRSS_MiB();

        solver.uploadMaterialTableToDevice();
        solver.syncToDevice();

        const double rss_after_upload = getHostRSS_MiB();
        const size_t host_size_after = solver.getParticles().size();
        const size_t host_cap_after = solver.getParticles().capacity();
        const size_t active_after = solver.getParticleCount();

        // Advance 5 genuine Leapfrog steps
        const float dt = 1.0e-6f;
        for (int s = 0; s < 5; ++s) {
            solver.stepWithDt(dt);
        }
        cudaDeviceSynchronize();

        const size_t vram_reported = solver.getAllocatedVRAM();
        const double vram_reported_mib = static_cast<double>(vram_reported) / (1024.0 * 1024.0);
        const double vram_delta_mib = getUsedVRAM_MiB() - vram_before;
        const double rss_saved_mib = rss_after_seed - rss_after_upload;
        const double bytes_per_particle_total = (np_seeded > 0)
            ? static_cast<double>(vram_reported) / static_cast<double>(np_seeded) : 0.0;

        // Re-materialize host particles on demand and verify physics integrity
        solver.syncParticlesToHost();
        const auto& parts = solver.getParticles();
        int nan_count = 0;
        double sum_vx = 0.0;
        for (const auto& p : parts) {
            if (!std::isfinite(p.x[0]) || !std::isfinite(p.v[0])) { nan_count++; continue; }
            sum_vx += p.v[0];
        }
        const double mean_vx = parts.empty() ? 0.0 : (sum_vx / static_cast<double>(parts.size()));
        const double mom_err = std::fabs(mean_vx - 10.0) / 10.0;

        std::printf("  Discretisation  : grid %dx%dx%d (sparse), dx=%.3f m, Np=%zu, 5 Leapfrog steps, dt=%.1e s\n",
                    nx, ny, nz, dx, np_seeded, dt);
        std::printf("  Host RSS        : baseline=%.1f MiB | post-seed=%.1f MiB | post-upload=%.1f MiB (freed %.1f MiB)\n",
                    rss_before, rss_after_seed, rss_after_upload, rss_saved_mib);
        std::printf("  Host Mirror     : size=%zu, capacity=%zu, active_count=%zu\n",
                    host_size_after, host_cap_after, active_after);
        std::printf("  GPU VRAM        : reported=%.1f MiB (%.1f B/p total incl. sparse grid) | cudaMemGetInfo delta=%.1f MiB\n",
                    vram_reported_mib, bytes_per_particle_total, vram_delta_mib);
        std::printf("  Physics Check   : downloaded=%zu, mean_vx=%.6f m/s (err=%.2e), NaNs=%d\n",
                    parts.size(), mean_vx, mom_err, nan_count);

        // Assertions:
        // 1. Exact particle count = 1,000,000
        // 2. Host mirror fully released after upload (size == 0, capacity == 0)
        // 3. Host RSS dropped by >= 150 MiB (1M * 220 B = 209.8 MiB)
        // 4. Total VRAM (116 B/p SoA + sparse grid) < 175 MiB (old dense+172B would be > 380 MiB!)
        // 5. Zero NaNs, momentum error < 1e-4, on-demand download restores all 1M particles
        bool ok = (np_seeded == 1000000) &&
                  (active_after == 1000000) &&
                  (host_size_after == 0 && host_cap_after == 0) &&
                  (rss_saved_mib >= 150.0) &&
                  (vram_reported_mib < 175.0) &&
                  (parts.size() == 1000000) &&
                  (nan_count == 0) &&
                  (mom_err < 1.0e-4);

        std::printf("  --> %s\n\n", ok ? "PASS" : "FAIL");
        if (!ok) failures++;
    }

    // -------------------------------------------------------------------------
    // Test 2: 1,000,000 particles | BSpline + FLIP (No APIC B[3][3]!) | Sparse Grid
    // -------------------------------------------------------------------------
    {
        std::printf("[Test 2] 1,000,000 Particles | BSpline + FLIP (Lazy SoA: No B[3][3] or lp[3])\n");
        MPMSolver3DCUDA solver;
        const int nx = 128, ny = 128, nz = 128;
        const float dx = 0.01f;
        solver.initializeGrid(nx, ny, nz, dx, dx, dx, 0.0f, 0.0f, 0.0f);
        solver.setSparseGridMode(true);
        solver.setTransferScheme(MPMTransferScheme::BSpline);
        solver.setVelocityScheme(MPMVelocityScheme::FLIP);
        solver.setTimeScheme(MPMTimeIntegrationScheme::Leapfrog);
        solver.setContactMethod(MPMContactMethod::SingleVelocity);
        solver.setRetainHostMirror(false);

        solver.addBoxObject(
            1, 0.64f, 0.64f, 0.64f, 0.50f, 0.50f, 0.50f,
            -15.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
            7850.0f, 200.0e9f, 0.30f, 400.0e6f, 0.0f, 1.0f, 1.0e9f, 8);

        solver.uploadMaterialTableToDevice();
        solver.syncToDevice();

        const float dt = 1.0e-6f;
        for (int s = 0; s < 5; ++s) {
            solver.stepWithDt(dt);
        }
        cudaDeviceSynchronize();

        const size_t vram_reported = solver.getAllocatedVRAM();
        const double vram_reported_mib = static_cast<double>(vram_reported) / (1024.0 * 1024.0);
        const double bytes_per_particle_total = static_cast<double>(vram_reported) / 1000000.0;

        solver.syncParticlesToHost();
        const auto& parts = solver.getParticles();
        int nan_count = 0;
        double sum_vx = 0.0;
        for (const auto& p : parts) {
            if (!std::isfinite(p.x[0]) || !std::isfinite(p.v[0])) { nan_count++; continue; }
            sum_vx += p.v[0];
        }
        const double mean_vx = parts.empty() ? 0.0 : (sum_vx / static_cast<double>(parts.size()));
        const double mom_err = std::fabs(mean_vx - (-15.0)) / 15.0;

        std::printf("  GPU VRAM        : reported=%.1f MiB (%.1f B/p total incl. sparse grid)\n",
                    vram_reported_mib, bytes_per_particle_total);
        std::printf("  Physics Check   : downloaded=%zu, mean_vx=%.6f m/s (err=%.2e), NaNs=%d\n",
                    parts.size(), mean_vx, mom_err, nan_count);

        // BSpline+FLIP SoA is 80 B/p = 76.3 MiB + ~28 MiB sparse grid = ~105 MiB (strictly < 135 MiB!)
        bool ok = (vram_reported_mib < 135.0) &&
                  (parts.size() == 1000000) &&
                  (nan_count == 0) &&
                  (mom_err < 1.0e-4);

        std::printf("  --> %s\n\n", ok ? "PASS" : "FAIL");
        if (!ok) failures++;
    }

    // -------------------------------------------------------------------------
    // Test 3: Byte-Budgeted AsyncVTKWriter + SystemMemoryGuard Estimator Check
    // -------------------------------------------------------------------------
    {
        std::printf("[Test 3] Byte-Budgeted AsyncVTKWriter Queue & Memory Estimator Alignment\n");
        auto& writer = AsyncVTKWriter::getInstance();
        const size_t prev_budget = writer.getMaxQueueBytes();
        writer.setMaxQueueBytes(64ULL * 1024ULL * 1024ULL); // 64 MiB cap
        std::atomic<int> completed{0};
        for (int i = 0; i < 6; ++i) {
            writer.enqueue([&completed]() {
                completed.fetch_add(1, std::memory_order_relaxed);
            }, 32ULL * 1024ULL * 1024ULL);
        }
        writer.flush();
        writer.setMaxQueueBytes(prev_budget);

        // Check memory estimator for 50M particles on 320^3 sparse grid
        auto est = estimateMPM3DMemory(320, 320, 320, 50000000ULL, true, true);
        const double est_vram_gb = static_cast<double>(est.vram_bytes) / (1024.0 * 1024.0 * 1024.0);
        const double est_ram_gb  = static_cast<double>(est.ram_bytes)  / (1024.0 * 1024.0 * 1024.0);

        std::printf("  AsyncVTKWriter  : completed=%d/6 | max_queue_bytes_restored=%zu MiB\n",
                    completed.load(), static_cast<size_t>(writer.getMaxQueueBytes() / (1024ULL * 1024ULL)));
        std::printf("  50M-p Estimator : est_vram=%.2f GiB | est_host_ram=%.2f GiB | HWM=%.1f MiB\n",
                    est_vram_gb, est_ram_gb, getHostHWM_MiB());

        // 50M particles should estimate < 10 GiB VRAM (fits 16 GB GPU!) and < 16 GiB Host RAM (fits 32 GB RAM!)
        bool ok = (completed.load() == 6) &&
                  (est_vram_gb > 5.0 && est_vram_gb < 10.0) &&
                  (est_ram_gb > 9.0 && est_ram_gb < 16.0);

        std::printf("  --> %s\n\n", ok ? "PASS" : "FAIL");
        if (!ok) failures++;
    }

    // -------------------------------------------------------------------------
    // Test 4: Compact Sparse DFGS Tile Allocation (Mixed Non-DFGS + DFGS Solid)
    // -------------------------------------------------------------------------
    {
        std::printf("[Test 4] Compact Sparse DFGS Allocation (Mixed Non-DFGS Cloud + DFGS Solid)\n");
        MPMSolver3DCUDA solver;
        const int nx = 256, ny = 256, nz = 256;
        const float dx = 0.01f;
        solver.initializeGrid(nx, ny, nz, dx, dx, dx, 0.0f, 0.0f, 0.0f);
        solver.setSparseGridMode(true);
        solver.setTransferScheme(MPMTransferScheme::BSpline);
        solver.setVelocityScheme(MPMVelocityScheme::APIC);
        solver.setTimeScheme(MPMTimeIntegrationScheme::Leapfrog);
        solver.setContactMethod(MPMContactMethod::SingleVelocity);
        solver.setCrackSplitting(true);
        solver.setRetainHostMirror(false);

        // Object 1: Localized DFGS-enabled steel solid (0.16 x 0.16 x 0.16 m at center)
        // Seed a localized pre-damaged crack band (D = 0.80) across the center plane so DFGS activates only there.
        solver.addBoxObject(
            1, 1.28f, 1.28f, 1.28f, 0.16f, 0.16f, 0.16f,
            0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
            7850.0f, 200.0e9f, 0.30f, 400.0e6f, 0.0f, 1.0f, 1.0e9f, 8);
        for (auto& p : solver.getParticles()) {
            if (std::fabs(p.x[0] - 1.28f) < 0.01f) {
                p.damage = 0.80f;
            }
        }

        // Object 2: Wide non-DFGS fluid/gas cloud (TaitWater) spanning 1.60 x 1.60 x 1.60 m
        // Spread particles across many 4x4x4 tiles (every 4th cell = 40^3 = 64,000 particles)
        MaterialTable3D gas_mat{};
        gas_mat.material_model = MPMMaterialModel::TaitWater;
        gas_mat.enable_crack_splitting = 0;
        solver.setMaterialTable(2, gas_mat);

        std::vector<MPMParticle3D> cloud;
        cloud.reserve(64000);
        for (int ix = 0; ix < 40; ++ix) {
            for (int iy = 0; iy < 40; ++iy) {
                for (int iz = 0; iz < 40; ++iz) {
                    MPMParticle3D p{};
                    p.x[0] = 0.48f + ix * 0.04f;
                    p.x[1] = 0.48f + iy * 0.04f;
                    p.x[2] = 0.48f + iz * 0.04f;
                    p.v[0] = 5.0f;
                    p.m = 1000.0f * (0.04f * 0.04f * 0.04f);
                    p.V0 = 0.04f * 0.04f * 0.04f;
                    p.V = p.V0;
                    p.rho = 1000.0f;
                    p.object_id = 2;
                    p.material_id = 1;
                    cloud.push_back(p);
                }
            }
        }
        solver.addParticlesDirect(cloud);
        solver.uploadMaterialTableToDevice();
        solver.syncToDevice();

        const float dt = 1.0e-6f;
        for (int s = 0; s < 5; ++s) {
            solver.stepWithDt(dt);
        }
        cudaDeviceSynchronize();

        const auto br = solver.getVRAMBreakdown();
        const size_t full_sparse_dfgs_bytes = br.active_tiles * static_cast<size_t>(MPMGridView3D::TILE_NODES) * sizeof(DFGSNode3D);
        const double dfgs_mib = static_cast<double>(br.dfgs_bytes) / (1024.0 * 1024.0);
        const double full_dfgs_mib = static_cast<double>(full_sparse_dfgs_bytes) / (1024.0 * 1024.0);
        const double savings_pct = (full_sparse_dfgs_bytes > 0)
            ? 100.0 * (1.0 - static_cast<double>(br.dfgs_bytes) / static_cast<double>(full_sparse_dfgs_bytes))
            : 0.0;

        solver.syncParticlesToHost();
        int nan_count = 0;
        for (const auto& p : solver.getParticles()) {
            if (!std::isfinite(p.x[0]) || !std::isfinite(p.v[0])) nan_count++;
        }

        std::printf("  Discretisation  : grid %dx%dx%d (sparse 4x4x4), Np=%zu, 5 Leapfrog steps, dt=%.1e s\n",
                    nx, ny, nz, solver.getParticleCount(), dt);
        std::printf("  Sparse Tiles    : active_tiles=%zu | dfgs_tiles=%zu (%.2f%% of active)\n",
                    br.active_tiles, br.dfgs_tiles,
                    br.active_tiles > 0 ? 100.0 * static_cast<double>(br.dfgs_tiles) / static_cast<double>(br.active_tiles) : 0.0);
        std::printf("  DFGS VRAM       : compact=%.2f MiB vs full-sparse=%.2f MiB (saved %.1f%%)\n",
                    dfgs_mib, full_dfgs_mib, savings_pct);
        std::printf("  Physics Check   : NaNs=%d | total_vram=%.2f MiB\n",
                    nan_count, static_cast<double>(br.total_bytes) / (1024.0 * 1024.0));

        bool ok = (br.active_tiles > 1000) &&
                  (br.dfgs_tiles > 0) &&
                  (br.dfgs_tiles < br.active_tiles / 10) &&
                  (savings_pct >= 80.0) &&
                  (nan_count == 0);

        std::printf("  --> %s\n\n", ok ? "PASS" : "FAIL");
        if (!ok) failures++;
    }

    std::printf("=====================================================================\n");
    std::printf("  SUMMARY: %s (%d failure(s))\n", failures == 0 ? "ALL PASSED" : "FAILED", failures);
    std::printf("=====================================================================\n");
    return failures == 0 ? 0 : 1;
}

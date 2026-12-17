#include "system_memory_guard.hpp"
#include "nested_submesh_types.hpp"
#include "cfd_tile.hpp"
#include <iostream>
#include <fstream>
#include <sstream>
#include <iomanip>
#include <cmath>
#include <algorithm>

#if defined(__linux__)
#include <sys/sysinfo.h>
#elif defined(_WIN32)
#include <windows.h>
#endif

#if defined(__CUDACC__) || defined(USE_CUDA) || __has_include(<cuda_runtime.h>)
#include <cuda_runtime.h>
#define HAS_CUDA_RUNTIME 1
#endif

namespace Blast {

size_t getAvailableHostMemoryBytes() {
#if defined(__linux__)
    std::ifstream file("/proc/meminfo");
    std::string line;
    while (std::getline(file, line)) {
        if (line.rfind("MemAvailable:", 0) == 0) {
            size_t kb = 0;
            std::istringstream iss(line.substr(13));
            if (iss >> kb) {
                return kb * 1024ULL;
            }
        }
    }
    struct sysinfo info;
    if (sysinfo(&info) == 0) {
        return static_cast<size_t>(info.freeram) * static_cast<size_t>(info.mem_unit);
    }
#elif defined(_WIN32)
    MEMORYSTATUSEX status;
    status.dwLength = sizeof(status);
    if (GlobalMemoryStatusEx(&status)) {
        return static_cast<size_t>(status.ullAvailPhys);
    }
#endif
    // Fallback: 8 GB default assumption if unknown
    return 8ULL * 1024ULL * 1024ULL * 1024ULL;
}

size_t getTotalHostMemoryBytes() {
#if defined(__linux__)
    struct sysinfo info;
    if (sysinfo(&info) == 0) {
        return static_cast<size_t>(info.totalram) * static_cast<size_t>(info.mem_unit);
    }
#elif defined(_WIN32)
    MEMORYSTATUSEX status;
    status.dwLength = sizeof(status);
    if (GlobalMemoryStatusEx(&status)) {
        return static_cast<size_t>(status.ullTotalPhys);
    }
#endif
    return 16ULL * 1024ULL * 1024ULL * 1024ULL;
}

size_t getAvailableCUDAMemoryBytes() {
#if defined(HAS_CUDA_RUNTIME)
    size_t free_bytes = 0;
    size_t total_bytes = 0;
    cudaError_t err = cudaMemGetInfo(&free_bytes, &total_bytes);
    if (err == cudaSuccess) {
        return free_bytes;
    }
#endif
    return 0;
}

size_t getTotalCUDAMemoryBytes() {
#if defined(HAS_CUDA_RUNTIME)
    size_t free_bytes = 0;
    size_t total_bytes = 0;
    cudaError_t err = cudaMemGetInfo(&free_bytes, &total_bytes);
    if (err == cudaSuccess) {
        return total_bytes;
    }
#endif
    return 0;
}

static std::string formatMBorGB(size_t bytes) {
    double mb = static_cast<double>(bytes) / (1024.0 * 1024.0);
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(2);
    if (mb >= 1024.0) {
        oss << (mb / 1024.0) << " GB";
    } else {
        oss << mb << " MB";
    }
    return oss.str();
}

MemoryEstimate estimateCFD3DMemory(int nx, int ny, int nz, bool is_cuda, bool is_double, bool is_multimat) {
    if (nx <= 0 || ny <= 0 || nz <= 0) return {0, 0};
    int ntx = (nx + 7) / 8;
    int nty = (ny + 7) / 8;
    int ntz = (nz + 7) / 8;
    size_t total_tiles = static_cast<size_t>(ntx) * static_cast<size_t>(nty) * static_cast<size_t>(ntz);
    
    size_t real_size = is_double ? sizeof(double) : sizeof(float);
    size_t prim_vars = is_multimat ? 11 : 7;
    size_t cons_vars = is_multimat ? 9 : 5;
    
    size_t tile_primitive_bytes = 512 * real_size * prim_vars;
    size_t tile_conservative_bytes = 512 * real_size * cons_vars;
    size_t tile_predictor_bytes = 512 * real_size * cons_vars;
    size_t tile_geom_bytes = 512 * 16;
    size_t tile_aux_bytes = 64; // Per-tile flags, indices, reductions
    
    if (is_cuda) {
        size_t gpu_bytes_per_tile = tile_primitive_bytes + tile_conservative_bytes + tile_predictor_bytes + tile_geom_bytes + tile_aux_bytes;
        size_t gpu_bytes = (total_tiles * gpu_bytes_per_tile) + (128ULL * 1024ULL * 1024ULL);
        // CUDA 3D CFD keeps tiles resident on GPU; Host RAM only holds staging/slice buffers and metadata.
        size_t snx = static_cast<size_t>(nx), sny = static_cast<size_t>(ny), snz = static_cast<size_t>(nz);
        size_t max_face_cells = std::max({snx * sny, snx * snz, sny * snz});
        size_t host_bytes = (max_face_cells * 64ULL) + (128ULL * 1024ULL * 1024ULL);
        return {host_bytes, gpu_bytes};
    } else {
        size_t cpu_bytes_per_tile = tile_primitive_bytes + tile_conservative_bytes + tile_geom_bytes + (512 * 4);
        size_t host_bytes = static_cast<size_t>(total_tiles * cpu_bytes_per_tile * 1.2) + (64ULL * 1024ULL * 1024ULL);
        return {host_bytes, 0};
    }
}

MemoryEstimate estimateCFD2DMemory(int nr, int nz, bool is_cuda, bool is_double, bool is_multimat) {
    if (nr <= 0 || nz <= 0) return {0, 0};
    size_t total_cells = static_cast<size_t>(nr) * static_cast<size_t>(nz);
    size_t real_size = is_double ? sizeof(double) : sizeof(float);
    size_t num_vars = is_multimat ? 10 : 5;
    size_t cell_bytes = real_size * num_vars * 4; // States, U, dU, aux
    
    size_t host_bytes = static_cast<size_t>(total_cells * cell_bytes * 1.2);
    size_t gpu_bytes = is_cuda ? static_cast<size_t>(total_cells * cell_bytes * 1.4) : 0;
    return {host_bytes, gpu_bytes};
}

MemoryEstimate estimateMPM3DMemory(int nx, int ny, int nz, size_t particle_count, bool is_cuda, bool is_sparse) {
    if (nx <= 0 || ny <= 0 || nz <= 0) return {0, 0};
    size_t grid_nodes = static_cast<size_t>(nx) * static_cast<size_t>(ny) * static_cast<size_t>(nz);
    size_t directory_bytes = 0;
    if (is_sparse) {
        size_t ntx = static_cast<size_t>((nx + 7) / 8);
        size_t nty = static_cast<size_t>((ny + 7) / 8);
        size_t ntz = static_cast<size_t>((nz + 7) / 8);
        size_t total_tiles = ntx * nty * ntz;
        size_t est_active_tiles = std::min<size_t>(total_tiles, std::max<size_t>(512ULL, ((particle_count + 255ULL) / 256ULL) * 3ULL + 256ULL));
        if (total_tiles <= 4194304ULL) {
            directory_bytes = total_tiles * sizeof(int) * 2ULL;
        } else {
            size_t hash_cap = 1024ULL;
            while (hash_cap < est_active_tiles * 4ULL) {
                hash_cap <<= 1;
            }
            directory_bytes = hash_cap * (sizeof(uint64_t) + sizeof(int)) * 2ULL;
        }
        grid_nodes = est_active_tiles * 512ULL;
    }
    
    if (is_cuda) {
        // CUDA MPM Solver accurate VRAM breakdown (post-optimization):
        //   d_grid           = sizeof(MPMGridNode3D)  = 64B (core) + optional lazy side-planes (~4-8B typical)
        //   d_active_nodes   = sizeof(uint32_t)       = 4B
        //   d_mat_tag        = sizeof(int)            = 4B (when Bardenhagen active)
        //                    Total per grid node      ~ 76B
        //   d_soa_buffer     = ~124B (BSpline+APIC) / ~88B (PIC/FLIP) / ~140B (GIMP+APIC)
        //   d_compaction_indices = 0B steady-state (transient on-demand)
        //   Base buffers & scratch overhead = 64 MB
        size_t gpu_bytes = directory_bytes + (grid_nodes * 76ULL) + (particle_count * 136ULL) + (64ULL * 1024ULL * 1024ULL);
        // Host RAM: temporary 1x seeding vector during init (released right after syncToDevice),
        // bounded at 220B/p peak during seeding, ~64 MB steady-state during GPU stepping.
        // We estimate seeding peak conservatively using actual sizeof(MPMParticle3D) (~220B)
        // without the old 2x duplicate copy or permanent mirror overhead.
        size_t host_bytes = directory_bytes + (particle_count * 220ULL) + (64ULL * 1024ULL * 1024ULL);
        return {host_bytes, gpu_bytes};
    } else {
        // CPU MPM Solver:
        // Host RAM: grid nodes (64-96B) + particle list (220B) with modest reserve headroom
        size_t host_bytes = directory_bytes + (grid_nodes * 96ULL) + (particle_count * 240ULL);
        return {host_bytes, 0};
    }
}

MemoryEstimate estimateFEM3DMemory(size_t element_count, size_t node_count, bool is_cuda) {
    size_t node_bytes = 128;
    size_t elem_bytes = 256;
    if (is_cuda) {
        size_t gpu_bytes = (node_count * node_bytes) + (element_count * elem_bytes) + (64ULL * 1024ULL * 1024ULL);
        size_t host_bytes = (node_count * node_bytes) + (element_count * elem_bytes) + (64ULL * 1024ULL * 1024ULL);
        return {host_bytes, gpu_bytes};
    } else {
        size_t host_bytes = (node_count * node_bytes) + (element_count * elem_bytes * 2);
        return {host_bytes, 0};
    }
}

MemoryEstimate estimateSPH3DMemory(size_t particle_count, bool is_cuda, bool is_double, float split_capacity_factor) {
    const float cap_mult = (split_capacity_factor > 1.0f) ? split_capacity_factor : 1.0f;
    const size_t cap_particles = static_cast<size_t>(static_cast<double>(particle_count) * static_cast<double>(cap_mult));
    // Unified open-addressed 3-level hash pool: m_hash_size = next_pow2(1.5 * cap), 16 B/slot (head + end + 64-bit key)
    const size_t min_hash = std::max<size_t>(1024ULL, cap_particles + (cap_particles >> 1));
    size_t hash_cap = 1024ULL;
    while (hash_cap < min_hash) {
        hash_cap <<= 1;
    }
    const size_t base_overhead = 24ULL * 1024ULL * 1024ULL;
    if (is_cuda) {
        // Lean GPU SoA + aliased 128-bit neighbor/MUSCL/radix bundles: ~346 B/p (FP32) or ~670 B/p (FP64). Zero grid nodes.
        const size_t gpu_per_particle = is_double ? 670ULL : 346ULL;
        const size_t gpu_hash_bytes   = hash_cap * 16ULL;
        const size_t gpu_bytes        = (cap_particles * gpu_per_particle) + gpu_hash_bytes + base_overhead;
        // Slim host staging SoA (~144 B/p FP32, ~276 B/p FP64; no CPU sort/hash/derivative scratch) bounded by seeding peak (~220 B/p)
        const size_t host_staging     = (cap_particles * (is_double ? 276ULL : 144ULL)) + base_overhead;
        const size_t seeding_peak     = (particle_count * 220ULL) + base_overhead;
        return {std::max<size_t>(host_staging, seeding_peak), gpu_bytes};
    } else {
        // CPU SoA + ping-pong Morton sort scratch + 3-level linked hash
        const size_t cpu_per_particle = is_double ? 660ULL : 340ULL;
        const size_t cpu_hash_bytes   = (hash_cap * 3ULL * sizeof(int32_t)) + (cap_particles * 24ULL);
        return {(cap_particles * cpu_per_particle) + cpu_hash_bytes + base_overhead, 0};
    }
}

void validateMemoryBudget(size_t required_ram_bytes, size_t required_vram_bytes, bool is_cuda, const std::string& solver_name) {
    size_t free_ram = getAvailableHostMemoryBytes();
    size_t total_ram = getTotalHostMemoryBytes();
    
    // Safety headroom for OS & system stability (leave at least 2.0 GB host RAM)
    size_t ram_safety_headroom = 2048ULL * 1024ULL * 1024ULL;
    size_t max_safe_total_ram = (total_ram > ram_safety_headroom) ? (total_ram - ram_safety_headroom) : (total_ram * 3 / 4);
    
    if (required_ram_bytes > max_safe_total_ram) {
        std::string err = "[MEMORY BUDGET EXCEEDED] " + solver_name + " requires " + formatMBorGB(required_ram_bytes) +
                          " Host RAM, exceeding safe physical system memory capacity (" + formatMBorGB(total_ram) +
                          " total, " + formatMBorGB(max_safe_total_ram) + " safe allocatable limit). " +
                          "Allocation aborted to prevent Linux kernel swapping and system lockup.";
        std::cerr << err << std::endl;
        throw std::runtime_error(err);
    }
    
    if (required_ram_bytes > free_ram) {
        std::cout << "[MEMORY NOTICE] " << solver_name << " requires " << formatMBorGB(required_ram_bytes) <<
                     " Host RAM, which temporarily exceeds currently available unbuffered RAM (" << formatMBorGB(free_ram) <<
                     "). Proceeding against physical capacity (" << formatMBorGB(total_ram) << ")." << std::endl;
    }
    
    if (is_cuda) {
#if defined(HAS_CUDA_RUNTIME)
        size_t free_vram = 0;
        size_t total_vram = 0;
        cudaError_t err = cudaMemGetInfo(&free_vram, &total_vram);
        if (err == cudaSuccess && total_vram > 0) {
            // Hard-reject only if the pre-flight estimate clearly exceeds physical capacity by a
            // significant margin (>150% total VRAM). Memory estimates are inherently conservative;
            // the actual cudaMalloc already throws a clean CUDA_CHECK_ALLOC exception if truly OOM.
            size_t hard_reject_threshold = total_vram + (total_vram / 2); // 1.5x total VRAM
            if (required_vram_bytes > hard_reject_threshold) {
                std::string err_msg = "[MEMORY BUDGET EXCEEDED] " + solver_name + " estimated " + formatMBorGB(required_vram_bytes) +
                                  " GPU VRAM, which is clearly impossible on this device (" + formatMBorGB(total_vram) +
                                  " total). Allocation aborted to prevent GPU driver crash.";
                std::cerr << err_msg << std::endl;
                throw std::runtime_error(err_msg);
            }

            // Soft-warn when estimate exceeds the conservative safe-headroom limit but is
            // within the hard-reject threshold. The actual allocator will catch a true OOM.
            size_t vram_safety_headroom = 1536ULL * 1024ULL * 1024ULL;
            size_t max_vram_allocatable = (total_vram > vram_safety_headroom) ? (total_vram - vram_safety_headroom) : (total_vram * 3 / 4);
            if (required_vram_bytes > max_vram_allocatable) {
                std::cout << "[MEMORY WARNING] " << solver_name << " estimated " << formatMBorGB(required_vram_bytes) <<
                             " GPU VRAM, exceeding the conservative safe limit (" << formatMBorGB(max_vram_allocatable) <<
                             ") on a " << formatMBorGB(total_vram) << " device. Proceeding — actual allocation will"
                             " throw a clean error if the device is truly OOM." << std::endl;
            } else if (required_vram_bytes > free_vram) {
                std::cout << "[MEMORY NOTICE] " << solver_name << " requires " << formatMBorGB(required_vram_bytes) <<
                             " GPU VRAM. Device currently has " << formatMBorGB(free_vram) << " free / " <<
                             formatMBorGB(total_vram) << " total VRAM. Proceeding with allocation." << std::endl;
            }
        } else if (required_vram_bytes > (96ULL * 1024ULL * 1024ULL * 1024ULL)) {
            std::string err_msg = "[MEMORY BUDGET EXCEEDED] " + solver_name + " requires " + formatMBorGB(required_vram_bytes) +
                              " GPU VRAM, exceeding maximum physical enterprise GPU capacity (96 GB). Allocation aborted.";
            std::cerr << err_msg << std::endl;
            throw std::runtime_error(err_msg);
        }
#else
        if (required_vram_bytes > (96ULL * 1024ULL * 1024ULL * 1024ULL)) {
            std::string err_msg = "[MEMORY BUDGET EXCEEDED] " + solver_name + " requires " + formatMBorGB(required_vram_bytes) +
                              " GPU VRAM, exceeding maximum physical enterprise GPU capacity (96 GB). Allocation aborted.";
            std::cerr << err_msg << std::endl;
            throw std::runtime_error(err_msg);
        }
#endif
    }
}

MemoryEstimate estimateNestedCFD3DMemory(const NestedHierarchyPlan3D& plan, bool is_cuda, bool is_double, bool is_multimat) {
    MemoryEstimate total{0, 0};
    const size_t num_comp = is_multimat ? 10ULL : 5ULL;

    for (size_t idx = 0; idx < plan.patches.size(); ++idx) {
        const auto& p = plan.patches[idx];
        int ntx = (p.nx_tot + 7) / 8;
        int nty = (p.ny_tot + 7) / 8;
        int ntz = (p.nz_tot + 7) / 8;
        size_t tiles = static_cast<size_t>(ntx) * static_cast<size_t>(nty) * static_cast<size_t>(ntz);

        size_t real_size = is_double ? sizeof(double) : sizeof(float);
        size_t prim_vars = is_multimat ? 12ULL : 8ULL;
        size_t cons_vars = is_multimat ? 9ULL : 5ULL;

        size_t gpu_tile_bytes = 512ULL * real_size * (prim_vars + cons_vars * 2ULL) + (512ULL * sizeof(GeometryPayload)) + 64ULL;
        // CPU CFDSolver3DImpl allocates states_pool + states_pred (2 * prim_vars) + U_pool + states_int + dW_dt_pool (3 * cons_vars)
        // plus NestedCFDSolver3D flat_to_slot (4 B/cell) and covered_cells_mask (2 B/cell)
        size_t cpu_cell_vol = static_cast<size_t>(p.nx_tot) * static_cast<size_t>(p.ny_tot) * static_cast<size_t>(p.nz_tot);
        size_t cpu_tile_bytes = 512ULL * real_size * (2ULL * prim_vars + 3ULL * cons_vars) +
                                512ULL * (sizeof(GeometryPayload) + 4ULL) + 64ULL;
        size_t cpu_meta_bytes = cpu_cell_vol * sizeof(int32_t);

        // Collar snapshot + FP64 FluxRegister3D surface overhead for child patches
        size_t coupling_bytes = 0;
        if (idx > 0) {
            size_t face_xy = static_cast<size_t>(p.nx_int) * static_cast<size_t>(p.ny_int);
            size_t face_xz = static_cast<size_t>(p.nx_int) * static_cast<size_t>(p.nz_int);
            size_t face_yz = static_cast<size_t>(p.ny_int) * static_cast<size_t>(p.nz_int);
            size_t fine_surface_cells = 2ULL * (face_xy + face_xz + face_yz);
            coupling_bytes = fine_surface_cells * num_comp * sizeof(double) * 3ULL;
            if (idx < plan.prolong_lists.size()) {
                coupling_bytes += plan.prolong_lists[idx].size() * sizeof(ProlongGhostCell3D);
            }
            if (idx < plan.restrict_blocks_by_child.size()) {
                coupling_bytes += plan.restrict_blocks_by_child[idx].size() * sizeof(RestrictBlock3D);
            }
        }

        if (is_cuda) {
            total.vram_bytes += tiles * gpu_tile_bytes + coupling_bytes;
            total.ram_bytes  += coupling_bytes + (tiles * 64ULL);
        } else {
            total.ram_bytes  += static_cast<size_t>((tiles * cpu_tile_bytes + cpu_meta_bytes) * 1.05) + coupling_bytes;
        }
    }

    if (is_cuda) {
        total.vram_bytes += 96ULL * 1024ULL * 1024ULL;
        total.ram_bytes  += 64ULL * 1024ULL * 1024ULL;
    } else {
        total.ram_bytes  += 32ULL * 1024ULL * 1024ULL;
    }
    return total;
}

void validateNestedMemoryBudget(size_t required_ram_bytes, size_t required_vram_bytes, bool is_cuda, const std::string& solver_name) {
    validateMemoryBudget(required_ram_bytes, required_vram_bytes, is_cuda, solver_name);

    // Enforce hard workstation responsiveness floor: keep >= 6.00 GiB MemAvailable after allocation and >= 3.50 GiB VRAM free
    const size_t min_free_ram_floor = 6ULL * 1024ULL * 1024ULL * 1024ULL;
    size_t avail_ram = getAvailableHostMemoryBytes();
    if (avail_ram <= min_free_ram_floor || required_ram_bytes > (avail_ram - min_free_ram_floor)) {
        std::string err = "[NESTED MEMORY GUARD] " + solver_name + " estimated " + formatMBorGB(required_ram_bytes) +
                          " Host RAM would breach the 6.00 GB workstation responsiveness floor (MemAvailable=" +
                          formatMBorGB(avail_ram) + "). Reduce submesh bounds or refinement depth.";
        std::cerr << err << std::endl;
        throw std::runtime_error(err);
    }

    if (is_cuda) {
        size_t free_vram = getAvailableCUDAMemoryBytes();
        const size_t min_free_vram_floor = 3584ULL * 1024ULL * 1024ULL; // 3.5 GiB free floor on 16 GB GPU
        if (free_vram > 0 && (free_vram <= min_free_vram_floor || required_vram_bytes > (free_vram - min_free_vram_floor))) {
            std::string err = "[NESTED VRAM GUARD] " + solver_name + " estimated " + formatMBorGB(required_vram_bytes) +
                              " GPU VRAM would breach the 3.50 GB workstation VRAM floor (FreeVRAM=" +
                              formatMBorGB(free_vram) + "). Reduce submesh bounds or refinement depth.";
            std::cerr << err << std::endl;
            throw std::runtime_error(err);
        }
    }
}

} // namespace Blast

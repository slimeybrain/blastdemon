#include "mpm_solver_3d_cuda.hpp"
#include "mpm_tlmpm_math.hpp"
#include "initial_contact_tie.hpp"
#include "constitutive_concrete_models.hpp"
#include "constitutive_crest_davis.hpp"
#include "constitutive_jwl.hpp"
#include "constitutive_lee_tarver.hpp"
#include "constitutive_mixture.hpp"
#include "materials/ConstitutiveSolids.hpp"
#include "materials/ConstitutiveGeomaterials.hpp"
#include "materials/ConstitutiveDispatcher.hpp"
#include "materials/WeibullHeterogeneity.hpp"
#include <iomanip>
#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#ifdef __linux__
#include <malloc.h>
#endif

#ifndef CUDA_CHECK_ALLOC
#define CUDA_CHECK_ALLOC(call, msg) do { \
    cudaError_t err = (call); \
    if (err != cudaSuccess) { \
        std::string err_str = std::string("[CUDA ALLOC FAILED] ") + (msg) + ": " + cudaGetErrorString(err); \
        std::cerr << err_str << std::endl; \
        throw std::runtime_error(err_str); \
    } \
} while (0)
#endif

namespace Blast {

__constant__ float d_current_sim_time;

__device__ inline float defaultMaterialWeibullCorrLength_dev(MPMMaterialModel model) {
    if (isConcreteModel(model)) return 0.030f;
    if (isGeomaterialModel(model)) return 0.025f;
    if (isBrittleCeramicModel(model)) return 0.0015f;
    if (isFoamModel(model)) return 0.005f;
    return 0.002f;
}

__device__ inline float computeWeibullFactor_dev(
    float rx, float ry, float rz,
    float V0,
    float weibull_modulus,
    float weibull_scale,
    float weibull_ref_volume = 0.0f,
    float weibull_corr_length = 0.0f,
    float h_elem = 0.0f,
    uint32_t seed = 42u
) {
    if (weibull_modulus <= 0.001f) return 1.0f;
    const float l_corr = Blast::Materials::resolvePhysicalWeibullCorrLength(weibull_corr_length, 0.0f, 0.002f, 0.0f);
    return Blast::Materials::computeSpatialWeibull3D(
        rx, ry, rz, V0, h_elem, weibull_modulus, weibull_scale, weibull_ref_volume, l_corr, seed);
}

// CUDA Device Helper Functions
__device__ inline float evalLinear_S_dev(float x_p, float x_i, float h) {
    float r = fabsf(x_p - x_i);
    if (r >= h) return 0.0f;
    return 1.0f - (r / h);
}

__device__ inline float evalLinear_dS_dev(float x_p, float x_i, float h) {
    float diff = x_p - x_i;
    float r = fabsf(diff);
    if (r >= h || r < 1.0e-12f) return 0.0f;
    return (diff > 0.0f) ? (-1.0f / h) : (1.0f / h);
}

__device__ inline float evalGIMP_S_dev(float x_p, float x_i, float h, float l_p_in) {
    const float l_p = fminf(fmaxf(l_p_in, 1.0e-4f * h), 0.5f * h);
    float r = fabsf(x_p - x_i);
    if (r >= h + l_p) return 0.0f;
    if (r < l_p) {
        return 1.0f - (r * r + l_p * l_p) / (2.0f * h * l_p);
    } else if (r <= h - l_p) {
        return 1.0f - (r / h);
    } else {
        float term = h + l_p - r;
        return (term * term) / (4.0f * h * l_p);
    }
}

__device__ inline float evalGIMP_dS_dev(float x_p, float x_i, float h, float l_p_in) {
    const float l_p = fminf(fmaxf(l_p_in, 1.0e-4f * h), 0.5f * h);
    float diff = x_p - x_i;
    float r = fabsf(diff);
    if (r >= h + l_p) return 0.0f;
    float sign = (diff > 0.0f) ? 1.0f : ((diff < 0.0f) ? -1.0f : 0.0f);
    if (r < l_p) {
        return -sign * r / (h * l_p);
    } else if (r <= h - l_p) {
        return -sign / h;
    } else {
        float term = h + l_p - r;
        return -sign * term / (2.0f * h * l_p);
    }
}

__device__ inline float evalBSpline_S_dev(float x_p, float x_i, float h) {
    float q = fabsf(x_p - x_i) / h;
    if (q < 0.5f) {
        return 0.75f - q * q;
    } else if (q < 1.5f) {
        return 0.5f * (1.5f - q) * (1.5f - q);
    }
    return 0.0f;
}

__device__ inline float evalBSpline_dS_dev(float x_p, float x_i, float h) {
    float diff = x_p - x_i;
    float q = fabsf(diff) / h;
    float sign = (diff > 0.0f) ? 1.0f : ((diff < 0.0f) ? -1.0f : 0.0f);
    if (q < 0.5f) {
        return -2.0f * diff / (h * h);
    } else if (q < 1.5f) {
        return -sign * (1.5f - q) / h;
    }
    return 0.0f;
}

__device__ inline float evalCubicBSpline_S_dev(float x_p, float x_i, float h) {
    float q = fabsf(x_p - x_i) / h;
    if (q < 1.0f) {
        return (2.0f / 3.0f) - q * q + 0.5f * q * q * q;
    } else if (q < 2.0f) {
        float term = 2.0f - q;
        return (1.0f / 6.0f) * term * term * term;
    }
    return 0.0f;
}

__device__ inline float evalCubicBSpline_dS_dev(float x_p, float x_i, float h) {
    float diff = x_p - x_i;
    float q = fabsf(diff) / h;
    float sign = (diff > 0.0f) ? 1.0f : ((diff < 0.0f) ? -1.0f : 0.0f);
    if (q < 1.0f) {
        return (-2.0f * q + 1.5f * q * q) * sign / h;
    } else if (q < 2.0f) {
        float term = 2.0f - q;
        return -3.0f * term * term * sign / (6.0f * h);
    }
    return 0.0f;
}

__device__ inline float evalWendland_C2_dev(float r, float R_supp) {
    if (r >= R_supp) return 0.0f;
    float q = r / R_supp;
    float term = 1.0f - q;
    return (term * term * term * term) * (1.0f + 4.0f * q);
}

// Cell-centered grid ghost node resolution for Method of Images (Symmetry / Reflecting / FreeSlip / Sticky)
__device__ __forceinline__ bool resolve_ghost_node_3d(
    int& i, float& sign_v,
    int nx, int bc_min, int bc_max)
{
    sign_v = 1.0f;
    if (i < 0) {
        if (bc_min == 1 || bc_min == 2 || bc_min == 0) { // FreeSlip (1), Reflecting (2), Sticky (0)
            i = -1 - i;
            sign_v = -1.0f;
            return (i >= 0 && i < nx);
        }
        return false; // Outflow / Terminate / Lysmer
    } else if (i >= nx) {
        if (bc_max == 1 || bc_max == 2 || bc_max == 0) { // FreeSlip (1), Reflecting (2), Sticky (0)
            i = 2 * nx - 1 - i;
            sign_v = -1.0f;
            return (i >= 0 && i < nx);
        }
        return false;
    }
    return true;
}

// Direct 6-component Voigt stress memory accessors (xx, yy, zz, xy, yz, zx)
__device__ __forceinline__ void load_particle_stress_matrix(const MPMParticle3DSoA& soa, int p_idx, float sigma[3][3]) {
    float s0 = soa.sigma_voigt[0][p_idx]; // xx
    float s1 = soa.sigma_voigt[1][p_idx]; // yy
    float s2 = soa.sigma_voigt[2][p_idx]; // zz
    float s3 = soa.sigma_voigt[3][p_idx]; // xy
    float s4 = soa.sigma_voigt[4][p_idx]; // yz
    float s5 = soa.sigma_voigt[5][p_idx]; // zx
    sigma[0][0] = s0; sigma[0][1] = s3; sigma[0][2] = s5;
    sigma[1][0] = s3; sigma[1][1] = s1; sigma[1][2] = s4;
    sigma[2][0] = s5; sigma[2][1] = s4; sigma[2][2] = s2;
}

__device__ __forceinline__ void store_particle_stress_matrix(MPMParticle3DSoA& soa, int p_idx, const float sigma[3][3]) {
    soa.sigma_voigt[0][p_idx] = sigma[0][0];
    soa.sigma_voigt[1][p_idx] = sigma[1][1];
    soa.sigma_voigt[2][p_idx] = sigma[2][2];
    soa.sigma_voigt[3][p_idx] = 0.5f * (sigma[0][1] + sigma[1][0]);
    soa.sigma_voigt[4][p_idx] = 0.5f * (sigma[1][2] + sigma[2][1]);
    soa.sigma_voigt[5][p_idx] = 0.5f * (sigma[2][0] + sigma[0][2]);
}

__device__ __forceinline__ void store_particle_stress_isotropic(MPMParticle3DSoA& soa, int p_idx, float p_hydro) {
    soa.sigma_voigt[0][p_idx] = -p_hydro;
    soa.sigma_voigt[1][p_idx] = -p_hydro;
    soa.sigma_voigt[2][p_idx] = -p_hydro;
    soa.sigma_voigt[3][p_idx] = 0.0f;
    soa.sigma_voigt[4][p_idx] = 0.0f;
    soa.sigma_voigt[5][p_idx] = 0.0f;
}

// Clear previously active grid nodes kernel
__global__ void kernel_clear_active_nodes_3d(MPMGridNode3D* grid, const uint64_t* active_nodes, int num_active, MPMGridView3D gv = {}) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_active) return;
    size_t logical_idx = static_cast<size_t>(active_nodes[idx]);
    const long long s = (gv.nx > 0) ? gv.slotIndexFromLogical(logical_idx) : static_cast<long long>(logical_idx);
    if (s < 0) return;
    MPMGridNode3D& node = grid[s];
    node.m = 0.0f;
    node.p[0] = 0.0f; node.p[1] = 0.0f; node.p[2] = 0.0f;
    node.f_ext[0] = 0.0f; node.f_ext[1] = 0.0f; node.f_ext[2] = 0.0f;
    node.f_int[0] = 0.0f; node.f_int[1] = 0.0f; node.f_int[2] = 0.0f;
    node.plastic_strain = 0.0f;
    node.pressure = 0.0f;
    node.m_solid = 0.0f;
    node.v_solid = 0.0f;
    node.m_energetic = 0.0f;
    node.m_reacted = 0.0f;
    node.v_energetic = 0.0f;
    node.v_reacted = 0.0f;
    node.temperature = 0.0f;
    node.dT_cond = 0.0f;
    node.t_star = 0.0f;
    node.q_fric = 0.0f;
    node.w_sum = 0.0f;
    node.ke_p2g_raw = 0.0f;
}

// Sparse multi-material active node clearing kernel (Bardenhagen contact)
__global__ void kernel_clear_active_mat_nodes_3d(
    float* d_mat_m, float* d_mat_p, float* d_mat_f,
    float* d_mat_dv,
    const uint64_t* active_nodes, int num_active,
    size_t num_nodes, int num_materials,
    MPMGridView3D gv = {})
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_active) return;
    size_t logical_idx = static_cast<size_t>(active_nodes[idx]);
    const long long s = (gv.nx > 0) ? gv.slotIndexFromLogical(logical_idx) : static_cast<long long>(logical_idx);
    if (s < 0) return;
    size_t node_idx = static_cast<size_t>(s);

    for (int m = 0; m < num_materials; ++m) {
        size_t mn_idx = static_cast<size_t>(m) * num_nodes + node_idx;
        d_mat_m[mn_idx] = 0.0f;
        d_mat_p[mn_idx * 3 + 0] = 0.0f;
        d_mat_p[mn_idx * 3 + 1] = 0.0f;
        d_mat_p[mn_idx * 3 + 2] = 0.0f;
        d_mat_f[mn_idx * 3 + 0] = 0.0f;
        d_mat_f[mn_idx * 3 + 1] = 0.0f;
        d_mat_f[mn_idx * 3 + 2] = 0.0f;
        if (d_mat_dv) {
            d_mat_dv[mn_idx * 3 + 0] = 0.0f;
            d_mat_dv[mn_idx * 3 + 1] = 0.0f;
            d_mat_dv[mn_idx * 3 + 2] = 0.0f;
        }
    }
}

// Block-Sparse Tile Table Reset & Activation Kernels (8x8x8 = 512-node tiles)
__global__ void kernel_reset_active_tiles_3d(int* d_tile_table, const int* d_active_tiles, int num_active_tiles) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_active_tiles) return;
    int t_idx = d_active_tiles[idx];
    if (t_idx >= 0) {
        d_tile_table[t_idx] = -1;
    }
}

__global__ void kernel_activate_sparse_tiles_3d(
    MPMParticle3DSoA soa, int num_particles,
    int nx, int ny, int nz,
    float dx, float dy, float dz,
    float xmin, float ymin, float zmin,
    int stencil_pad, int* d_tile_table, int ntx, int nty, int ntz,
    int* d_active_tiles, int* d_num_active_tiles, int tile_capacity)
{
    (void)nx; (void)ny; (void)nz;
    int p_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (p_idx >= num_particles || (soa.state && soa.state[p_idx] == 2) || soa.m[p_idx] <= 0.0f) return;

    float px = soa.x[0][p_idx] - xmin;
    float py = soa.x[1][p_idx] - ymin;
    float pz = soa.x[2][p_idx] - zmin;
    int base_i = static_cast<int>(floorf(px / dx));
    int base_j = static_cast<int>(floorf(py / dy));
    int base_k = static_cast<int>(floorf(pz / dz));

    int tx0 = max(0, (base_i - stencil_pad) >> MPMGridView3D::TILE_SHIFT);
    int tx1 = min(ntx - 1, (base_i + stencil_pad) >> MPMGridView3D::TILE_SHIFT);
    int ty0 = max(0, (base_j - stencil_pad) >> MPMGridView3D::TILE_SHIFT);
    int ty1 = min(nty - 1, (base_j + stencil_pad) >> MPMGridView3D::TILE_SHIFT);
    int tz0 = max(0, (base_k - stencil_pad) >> MPMGridView3D::TILE_SHIFT);
    int tz1 = min(ntz - 1, (base_k + stencil_pad) >> MPMGridView3D::TILE_SHIFT);

    for (int tx = tx0; tx <= tx1; ++tx) {
        for (int ty = ty0; ty <= ty1; ++ty) {
            for (int tz = tz0; tz <= tz1; ++tz) {
                size_t t_idx = (static_cast<size_t>(tx) * static_cast<size_t>(nty) + static_cast<size_t>(ty)) * static_cast<size_t>(ntz) + static_cast<size_t>(tz);
                if (d_tile_table[t_idx] == -1) {
                    int old = atomicCAS(&d_tile_table[t_idx], -1, -2);
                    if (old == -1) {
                        int slot = atomicAdd(d_num_active_tiles, 1);
                        if (slot < tile_capacity) {
                            d_tile_table[t_idx] = slot;
                            d_active_tiles[slot] = static_cast<int>(t_idx);
                        }
                        // If slot >= tile_capacity, keep d_tile_table[t_idx] == -2 so this tile
                        // is counted once; host will grow pool, memset d_tile_table to -1, and retry.
                    }
                }
            }
        }
    }
}

__global__ void kernel_activate_sparse_tiles_hash_mark_3d(
    MPMParticle3DSoA soa, int num_particles,
    float dx, float dy, float dz,
    float xmin, float ymin, float zmin,
    int stencil_pad, int ntx, int nty, int ntz,
    uint64_t* d_hash_keys, uint32_t hash_mask)
{
    int p_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (p_idx >= num_particles || (soa.state && soa.state[p_idx] == 2) || soa.m[p_idx] <= 0.0f) return;

    float px = soa.x[0][p_idx] - xmin;
    float py = soa.x[1][p_idx] - ymin;
    float pz = soa.x[2][p_idx] - zmin;
    int base_i = static_cast<int>(floorf(px / dx));
    int base_j = static_cast<int>(floorf(py / dy));
    int base_k = static_cast<int>(floorf(pz / dz));

    int tx0 = max(0, (base_i - stencil_pad) >> MPMGridView3D::TILE_SHIFT);
    int tx1 = min(ntx - 1, (base_i + stencil_pad) >> MPMGridView3D::TILE_SHIFT);
    int ty0 = max(0, (base_j - stencil_pad) >> MPMGridView3D::TILE_SHIFT);
    int ty1 = min(nty - 1, (base_j + stencil_pad) >> MPMGridView3D::TILE_SHIFT);
    int tz0 = max(0, (base_k - stencil_pad) >> MPMGridView3D::TILE_SHIFT);
    int tz1 = min(ntz - 1, (base_k + stencil_pad) >> MPMGridView3D::TILE_SHIFT);

    for (int tx = tx0; tx <= tx1; ++tx) {
        for (int ty = ty0; ty <= ty1; ++ty) {
            for (int tz = tz0; tz <= tz1; ++tz) {
                const uint64_t key = MPMGridView3D::packTileKey(tx, ty, tz);
                uint32_t h = MPMGridView3D::hashTileKey(key) & hash_mask;
                for (uint32_t probe = 0; probe <= hash_mask; ++probe) {
                    const uint64_t cur = d_hash_keys[h];
                    if (cur == key) break;
                    if (cur == MPMGridView3D::EMPTY_TILE_KEY) {
                        unsigned long long prev = atomicCAS(
                            reinterpret_cast<unsigned long long*>(&d_hash_keys[h]),
                            static_cast<unsigned long long>(MPMGridView3D::EMPTY_TILE_KEY),
                            static_cast<unsigned long long>(key));
                        if (prev == static_cast<unsigned long long>(MPMGridView3D::EMPTY_TILE_KEY) ||
                            prev == static_cast<unsigned long long>(key)) {
                            break;
                        }
                    }
                    h = (h + 1u) & hash_mask;
                }
            }
        }
    }
}

__global__ void kernel_activate_sparse_tiles_hash_assign_3d(
    const uint64_t* d_hash_keys, int* d_hash_vals, uint32_t hash_cap,
    int* d_active_tiles, int* d_num_active_tiles, int tile_capacity)
{
    uint32_t h = static_cast<uint32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (h >= hash_cap) return;
    if (d_hash_keys[h] == MPMGridView3D::EMPTY_TILE_KEY) return;
    if (d_hash_vals[h] >= 0) return;
    int slot = atomicAdd(d_num_active_tiles, 1);
    if (slot < tile_capacity) {
        d_hash_vals[h] = slot;
        if (d_active_tiles) d_active_tiles[slot] = static_cast<int>(h);
    }
}

// ---------------------------------------------------------------------------
// Compact multi-material (Bardenhagen) storage
// ---------------------------------------------------------------------------
// Dense layout: every material owns a full-grid field, row = mat * N + node.
// Compact layout: one int tag per node.
//   tag == MPM_MAT_TAG_EMPTY (-1): node untouched this step
//   tag == MPM_MAT_TAG_MULTI (-2): >= 2 materials, slot not yet assigned (transient)
//   0 <= tag < M               : exactly one material contributes; its fields are
//                                 identical to the global node (m, p, f_int), so no
//                                 separate storage is required
//   tag >= M                   : multi-material node, slot s = tag - M, row = s * M + mat
// Only true contact-interface nodes consume material-field memory.
constexpr int MPM_MAT_TAG_EMPTY = -1;
constexpr int MPM_MAT_TAG_MULTI = -2;
constexpr int MPM_P2G_SCATTER = 0;
constexpr int MPM_P2G_TAG = 1;
constexpr int MPM_P2G_DFGS_SPLIT = 2;

// Stencil weight thresholds for compact multi-material P2G:
// SCATTER ignores contributions below 1.0e-7f.
// TAG uses a conservative inclusion threshold (1.0e-8f) so that any particle contribution
// that could pass the scatter threshold (despite minor compiler FMA/rounding differences)
// is guaranteed to have its node tagged and material storage allocated.
constexpr float MPM_P2G_SCATTER_CUTOFF = 1.0e-7f;
constexpr float MPM_P2G_TAG_CUTOFF = 1.0e-8f;

// Records that material `mat` touches `node_idx`. Returns true exactly once per node
// (first touch), which is used to build the active-node list without duplicates.
__device__ __forceinline__ bool mpm_tag_node_material(int* d_mat_tag, size_t node_idx, int mat) {
    int old = atomicCAS(&d_mat_tag[node_idx], MPM_MAT_TAG_EMPTY, mat);
    if (old == MPM_MAT_TAG_EMPTY) return true;
    if (old != mat && old != MPM_MAT_TAG_MULTI) {
        atomicExch(&d_mat_tag[node_idx], MPM_MAT_TAG_MULTI);
    }
    return false;
}

// Row of (mat, node) in the material field buffers, or -1 when the material has no
// separate storage at this node (compact single-material node or absent material).
__device__ __forceinline__ long long mpm_mat_row(const int* d_mat_tag, int num_materials,
                                                 size_t num_nodes, int mat, size_t node_idx) {
    if (!d_mat_tag) return static_cast<long long>(static_cast<size_t>(mat) * num_nodes + node_idx);
    int t = d_mat_tag[node_idx];
    if (t >= num_materials) {
        return static_cast<long long>(t - num_materials) * num_materials + mat;
    }
    return -1;
}

// Mass of material `mat` at `node_idx` for either layout.
__device__ __forceinline__ float mpm_mat_mass_at(const MPMGridNode3D* grid, const int* d_mat_tag,
                                                 const float* d_mat_m, int num_materials,
                                                 size_t num_nodes, int mat, size_t node_idx) {
    if (!d_mat_tag) return d_mat_m[static_cast<size_t>(mat) * num_nodes + node_idx];
    int t = d_mat_tag[node_idx];
    if (t == mat) return grid[node_idx].m;
    if (t >= num_materials) return d_mat_m[static_cast<size_t>(t - num_materials) * num_materials + mat];
    return 0.0f;
}

// Post-update kinematics of material `mat` at `node_idx` for either layout.
// Returns the material mass; v / dv are only written when mass > 1e-20.
// Compact single-material nodes store v = p / m in the global node and the
// velocity increment dv in node.f_int (written by the Bardenhagen grid update).
__device__ __forceinline__ float mpm_mat_node_kinematics(
    const MPMGridNode3D* grid, const int* d_mat_tag,
    const float* d_mat_m, const float* d_mat_v, const float* d_mat_dv,
    int num_materials, size_t num_nodes, int mat, size_t node_idx,
    float v_prev_x, float v_prev_y, float v_prev_z,
    float& vx, float& vy, float& vz, float& dvx, float& dvy, float& dvz)
{
    size_t mn_idx;
    if (d_mat_tag) {
        int t = d_mat_tag[node_idx];
        if (t == mat) {
            const MPMGridNode3D& g = grid[node_idx];
            if (g.m > 1.0e-20f) {
                float inv_m = 1.0f / g.m;
                vx = g.p[0] * inv_m; vy = g.p[1] * inv_m; vz = g.p[2] * inv_m;
                dvx = g.f_int[0]; dvy = g.f_int[1]; dvz = g.f_int[2];
            }
            return g.m;
        }
        if (t < num_materials) return 0.0f;
        mn_idx = static_cast<size_t>(t - num_materials) * num_materials + mat;
    } else {
        mn_idx = static_cast<size_t>(mat) * num_nodes + node_idx;
    }
    float m = d_mat_m[mn_idx];
    if (m > 1.0e-20f) {
        vx = d_mat_v[mn_idx * 3 + 0];
        vy = d_mat_v[mn_idx * 3 + 1];
        vz = d_mat_v[mn_idx * 3 + 2];
        dvx = d_mat_dv ? d_mat_dv[mn_idx * 3 + 0] : (vx - v_prev_x);
        dvy = d_mat_dv ? d_mat_dv[mn_idx * 3 + 1] : (vy - v_prev_y);
        dvz = d_mat_dv ? d_mat_dv[mn_idx * 3 + 2] : (vz - v_prev_z);
    }
    return m;
}

// Assigns a compact slot to every multi-material node in the active list.
// counters[0] = slots handed out; on overflow the tag stays MULTI and the host regrows.
__global__ void kernel_assign_mat_slots_3d(int* d_mat_tag, const uint64_t* active_nodes, int num_active,
                                           int num_materials, int* counters, int slot_capacity,
                                           MPMGridView3D gv = {}) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_active) return;
    size_t logical_idx = static_cast<size_t>(active_nodes[idx]);
    const long long s_slot = (gv.nx > 0) ? gv.slotIndexFromLogical(logical_idx) : static_cast<long long>(logical_idx);
    if (s_slot < 0) return;
    int node_idx = static_cast<int>(s_slot);
    int t = d_mat_tag[node_idx];
    if (t == MPM_MAT_TAG_MULTI || t >= num_materials) {
        int s = atomicAdd(&counters[0], 1);
        d_mat_tag[node_idx] = (s < slot_capacity) ? (num_materials + s) : MPM_MAT_TAG_MULTI;
    }
}

// Resets tags of previously active nodes to EMPTY.
__global__ void kernel_reset_mat_tags_3d(int* d_mat_tag, const uint64_t* active_nodes, int num_active,
                                         MPMGridView3D gv = {}) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_active) return;
    size_t logical_idx = static_cast<size_t>(active_nodes[idx]);
    const long long s_slot = (gv.nx > 0) ? gv.slotIndexFromLogical(logical_idx) : static_cast<long long>(logical_idx);
    if (s_slot < 0) return;
    d_mat_tag[s_slot] = MPM_MAT_TAG_EMPTY;
}

// =================================================================================================
// Damage-Field Gradient Splitting (DFGS, Homel & Herbold 2017) — CUDA Kernels & Helpers
// Splits cracked single-material grid nodes into two local velocity fields (side 0 = +, side 1 = -)
// along the local crack plane (x_D_I, n_I) extracted from the 3x3 damage-gradient structure tensor.
// Conserves linear momentum identically (m_+ v_+ + m_- v_- == m_tot v_cm) in both opening & closing.
// =================================================================================================
// d_dfgs_box layout (14 ints):
//   [0..5]  = damaged-node AABB [dmg_imin, dmg_imax, dmg_jmin, dmg_jmax, dmg_kmin, dmg_kmax]
//   [6]     = any_split flag (0 or 1)
//   [7..12] = split-node AABB   [split_imin, split_imax, split_jmin, split_jmax, split_kmin, split_kmax]
//   [13]    = reserved padding
__device__ __forceinline__ void dfgs_scatter_damage(
    DFGSNode3D* d_dfgs, long long dfgs_slot, float w_m, float p_damage,
    float px, float py, float pz, int p_mat_id = 0,
    int node_i = 0, int node_j = 0, int node_k = 0, int* d_dfgs_box = nullptr)
{
    if (!d_dfgs || dfgs_slot < 0 || p_damage <= 0.05f) return;
    DFGSNode3D& dn = d_dfgs[dfgs_slot];
    const float wd = w_m * p_damage;
    const float wd2 = wd * p_damage;
    atomicAdd(&dn.d_weighted, wd);
    atomicAdd(&dn.d_w, wd2);
    atomicAdd(&dn.x_d[0], wd2 * px);
    atomicAdd(&dn.x_d[1], wd2 * py);
    atomicAdd(&dn.x_d[2], wd2 * pz);
    // Non-negative IEEE-754 floats preserve order under signed 32-bit int comparison.
    int old_dmax = atomicMax(reinterpret_cast<int*>(&dn.d_max), __float_as_int(p_damage));
    if (old_dmax == 0 && d_dfgs_box != nullptr) {
        atomicMin(&d_dfgs_box[0], node_i);
        atomicMax(&d_dfgs_box[1], node_i);
        atomicMin(&d_dfgs_box[2], node_j);
        atomicMax(&d_dfgs_box[3], node_j);
        atomicMin(&d_dfgs_box[4], node_k);
        atomicMax(&d_dfgs_box[5], node_k);
    }
    if (p_damage >= 0.70f && p_mat_id >= 0) {
        atomicCAS(&dn.split_mat_id, -1, p_mat_id);
    }
}

__device__ __forceinline__ void dfgs_scatter_split_node(
    DFGSNode3D* d_dfgs, long long dfgs_slot, size_t node_idx, float px, float py, float pz,
    float w_m, float mom_x, float mom_y, float mom_z,
    float f_x, float f_y, float f_z,
    int p_mat_id = 0, const int* d_mat_tag = nullptr, int num_materials = 0)
{
    if (!d_dfgs || dfgs_slot < 0) return;
    DFGSNode3D& dn = d_dfgs[dfgs_slot];
    if (dn.alpha_sep <= 0.0f) return;
    if (d_mat_tag && d_mat_tag[node_idx] >= num_materials && dn.split_mat_id >= 0 && p_mat_id != dn.split_mat_id) {
        return;
    }
    const float dot_n = (px - dn.x_d[0]) * dn.n[0]
                      + (py - dn.x_d[1]) * dn.n[1]
                      + (pz - dn.x_d[2]) * dn.n[2];
    const int side = (dot_n >= 0.0f) ? 0 : 1;
    atomicAdd(&dn.m_side[side], w_m);
    atomicAdd(&dn.p_side[side][0], mom_x);
    atomicAdd(&dn.p_side[side][1], mom_y);
    atomicAdd(&dn.p_side[side][2], mom_z);
    atomicAdd(&dn.f_side[side][0], f_x);
    atomicAdd(&dn.f_side[side][1], f_y);
    atomicAdd(&dn.f_side[side][2], f_z);
}

__device__ __forceinline__ bool dfgs_override_kinematics(
    const DFGSNode3D* d_dfgs, long long dfgs_slot, size_t node_idx, float px, float py, float pz,
    float& n_vx, float& n_vy, float& n_vz,
    float& delta_vx, float& delta_vy, float& delta_vz,
    int p_mat_id = 0, const int* d_mat_tag = nullptr, int num_materials = 0)
{
    if (!d_dfgs || dfgs_slot < 0) return false;
    const DFGSNode3D& dn = d_dfgs[dfgs_slot];
    if (dn.alpha_sep <= 0.0f) return false;
    if (d_mat_tag && d_mat_tag[node_idx] >= num_materials && dn.split_mat_id >= 0 && p_mat_id != dn.split_mat_id) {
        return false;
    }
    const float dot_n = (px - dn.x_d[0]) * dn.n[0]
                      + (py - dn.x_d[1]) * dn.n[1]
                      + (pz - dn.x_d[2]) * dn.n[2];
    const int side = (dot_n >= 0.0f) ? 0 : 1;
    if (dn.m_side[side] <= 1.0e-20f) return false;
    n_vx = dn.v_side[side][0];
    n_vy = dn.v_side[side][1];
    n_vz = dn.v_side[side][2];
    delta_vx = dn.dv_side[side][0];
    delta_vy = dn.dv_side[side][1];
    delta_vz = dn.dv_side[side][2];
    return true;
}

__global__ void kernel_clear_dfgs_3d(DFGSNode3D* d_dfgs, const uint64_t* active_nodes, int num_active,
                                     MPMGridView3D gv = {}) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_active) return;
    size_t logical_idx = static_cast<size_t>(active_nodes[idx]);
    const long long s_slot = (gv.nx > 0) ? gv.slotIndexFromLogical(logical_idx) : static_cast<long long>(logical_idx);
    const long long d_slot = gv.dfgsSlotFromGridSlot(s_slot);
    if (d_slot < 0) return;
    d_dfgs[d_slot] = DFGSNode3D{};
}

// Pass 1: Normalize nodal damage D_I = d_weighted / m_I and compute 26-point isotropic Sobel gradient g_I.
__global__ void kernel_dfgs_damage_grad_3d(const MPMGridNode3D* grid, DFGSNode3D* d_dfgs,
                                           int nx, int ny, int nz, float dx, float dy, float dz,
                                           const uint64_t* active_nodes, int num_active,
                                           MPMGridView3D gv = {},
                                           const int* d_dfgs_box = nullptr) {
    int aidx = blockIdx.x * blockDim.x + threadIdx.x;
    if (aidx >= num_active) return;
    size_t logical_idx = static_cast<size_t>(active_nodes[aidx]);
    const long long s_slot = (gv.nx > 0) ? gv.slotIndexFromLogical(logical_idx) : static_cast<long long>(logical_idx);
    const long long d_slot = gv.dfgsSlotFromGridSlot(s_slot);
    if (d_slot < 0) return;
    const size_t didx = static_cast<size_t>(d_slot);

    const size_t nyz = static_cast<size_t>(ny) * static_cast<size_t>(nz);
    const int i = static_cast<int>(logical_idx / nyz);
    const size_t rem = logical_idx - static_cast<size_t>(i) * nyz;
    const int j = static_cast<int>(rem / static_cast<size_t>(nz));
    const int k = static_cast<int>(rem - static_cast<size_t>(j) * static_cast<size_t>(nz));

    if (d_dfgs_box != nullptr) {
        if (d_dfgs_box[1] < 0 ||
            i < d_dfgs_box[0] - 1 || i > d_dfgs_box[1] + 1 ||
            j < d_dfgs_box[2] - 1 || j > d_dfgs_box[3] + 1 ||
            k < d_dfgs_box[4] - 1 || k > d_dfgs_box[5] + 1) {
            d_dfgs[didx].g[0] = 0.0f;
            d_dfgs[didx].g[1] = 0.0f;
            d_dfgs[didx].g[2] = 0.0f;
            return;
        }
    }

    auto resolve_nb = [&](int ni, int nj, int nk) -> long long {
        if (ni < 0 || ni >= nx || nj < 0 || nj >= ny || nk < 0 || nk >= nz) return -1;
        if (gv.nx > 0) return gv.slotIndex(ni, nj, nk);
        return static_cast<long long>((static_cast<size_t>(ni) * ny + nj) * nz + nk);
    };

    auto damage_at = [&](long long sl) -> float {
        if (sl < 0) return 0.0f;
        const long long dsl = gv.dfgsSlotFromGridSlot(sl);
        if (dsl < 0) return 0.0f;
        const float m = grid[sl].m;
        if (m <= 1.0e-20f) return 0.0f;
        return fminf(fmaxf(d_dfgs[dsl].d_weighted / m, 0.0f), 1.0f);
    };

    constexpr float w_iso[4] = {0.0f, 16.0f, 4.0f, 1.0f};
    float sx = 0.0f, sy = 0.0f, sz = 0.0f;
    for (int di = -1; di <= 1; ++di) {
        for (int dj = -1; dj <= 1; ++dj) {
            for (int dk = -1; dk <= 1; ++dk) {
                const int L1 = abs(di) + abs(dj) + abs(dk);
                if (L1 == 0) continue;
                const float d_nb = damage_at(resolve_nb(i + di, j + dj, k + dk));
                if (d_nb <= 0.0f) continue;
                const float w = w_iso[L1] * d_nb;
                sx += static_cast<float>(di) * w;
                sy += static_cast<float>(dj) * w;
                sz += static_cast<float>(dk) * w;
            }
        }
    }
    d_dfgs[didx].g[0] = sx / (72.0f * dx);
    d_dfgs[didx].g[1] = sy / (72.0f * dy);
    d_dfgs[didx].g[2] = sz / (72.0f * dz);
}

// Pass 2: Build 3x3 damage-gradient structure tensor S_I = sum_J w_J (g_J (x) g_J) on cracked nodes,
// extract unit crack plane normal n_I (dominant eigenvector), normalize crack center x_D_I, and set alpha_sep.
__global__ void kernel_dfgs_compute_planes_3d(const MPMGridNode3D* grid, DFGSNode3D* d_dfgs,
                                              int nx, int ny, int nz,
                                              const uint64_t* active_nodes, int num_active,
                                              const int* d_mat_tag, int num_materials,
                                              int* d_dfgs_box,
                                              MPMGridView3D gv = {}) {
    int aidx = blockIdx.x * blockDim.x + threadIdx.x;
    if (aidx >= num_active) return;
    size_t logical_idx = static_cast<size_t>(active_nodes[aidx]);
    const long long s_slot = (gv.nx > 0) ? gv.slotIndexFromLogical(logical_idx) : static_cast<long long>(logical_idx);
    const long long d_slot = gv.dfgsSlotFromGridSlot(s_slot);
    if (d_slot < 0) return;
    const size_t idx = static_cast<size_t>(s_slot);

    DFGSNode3D& dn = d_dfgs[d_slot];
    dn.alpha_sep = 0.0f;

    // Split single-material solid nodes OR multi-material contact nodes where a fracturing material (split_mat_id >= 0) reached D_max >= 0.70.
    if (dn.d_max < 0.70f || dn.d_w <= 1.0e-20f || grid[idx].m_solid <= 0.5f * grid[idx].m) return;
    if (d_mat_tag && d_mat_tag[idx] >= num_materials && dn.split_mat_id < 0) return;

    const size_t nyz = static_cast<size_t>(ny) * static_cast<size_t>(nz);
    const int i = static_cast<int>(logical_idx / nyz);
    const size_t rem = logical_idx - static_cast<size_t>(i) * nyz;
    const int j = static_cast<int>(rem / static_cast<size_t>(nz));
    const int k = static_cast<int>(rem - static_cast<size_t>(j) * static_cast<size_t>(nz));

    auto record_split_box = [&]() {
        if (dn.alpha_sep > 0.0f && d_dfgs_box) {
            atomicExch(&d_dfgs_box[6], 1);
            atomicMin(&d_dfgs_box[7], i);
            atomicMax(&d_dfgs_box[8], i);
            atomicMin(&d_dfgs_box[9], j);
            atomicMax(&d_dfgs_box[10], j);
            atomicMin(&d_dfgs_box[11], k);
            atomicMax(&d_dfgs_box[12], k);
        }
    };

    auto resolve_nb = [&](int ni, int nj, int nk) -> long long {
        if (ni < 0 || ni >= nx || nj < 0 || nj >= ny || nk < 0 || nk >= nz) return -1;
        if (gv.nx > 0) return gv.slotIndex(ni, nj, nk);
        return static_cast<long long>((static_cast<size_t>(ni) * ny + nj) * nz + nk);
    };

    // Symmetric 3x3 structure tensor S = sum w_J (g_J outer g_J) over 3x3x3 neighborhood
    constexpr float w_st[4] = {8.0f, 4.0f, 2.0f, 1.0f};
    float s00 = 0.0f, s01 = 0.0f, s02 = 0.0f;
    float s11 = 0.0f, s12 = 0.0f, s22 = 0.0f;
    float best_gx = 0.0f, best_gy = 0.0f, best_gz = 0.0f, best_gn2 = 0.0f;
    for (int di = -1; di <= 1; ++di) {
        for (int dj = -1; dj <= 1; ++dj) {
            for (int dk = -1; dk <= 1; ++dk) {
                const long long nb = (di == 0 && dj == 0 && dk == 0) ? s_slot : resolve_nb(i + di, j + dj, k + dk);
                const long long d_nb = gv.dfgsSlotFromGridSlot(nb);
                if (d_nb < 0) continue;
                const float gx = d_dfgs[d_nb].g[0];
                const float gy = d_dfgs[d_nb].g[1];
                const float gz = d_dfgs[d_nb].g[2];
                const float gn2 = gx * gx + gy * gy + gz * gz;
                if (gn2 > best_gn2) { best_gn2 = gn2; best_gx = gx; best_gy = gy; best_gz = gz; }
                const float w = w_st[abs(di) + abs(dj) + abs(dk)];
                s00 += w * gx * gx;
                s01 += w * gx * gy;
                s02 += w * gx * gz;
                s11 += w * gy * gy;
                s12 += w * gy * gz;
                s22 += w * gz * gz;
            }
        }
    }

    const float tr = s00 + s11 + s22;
    if (tr <= 1.0e-12f) {
        if (best_gn2 <= 1.0e-12f) return;
        const float inv_gn = rsqrtf(best_gn2);
        dn.n[0] = best_gx * inv_gn;
        dn.n[1] = best_gy * inv_gn;
        dn.n[2] = best_gz * inv_gn;
        const float inv_dw = 1.0f / dn.d_w;
        dn.x_d[0] *= inv_dw;
        dn.x_d[1] *= inv_dw;
        dn.x_d[2] *= inv_dw;
        dn.alpha_sep = fminf(1.0f, fmaxf(0.0f, (dn.d_max - 0.70f) / 0.29f));
        record_split_box();
        return;
    }

    // Pick the column of S with largest L2 norm as power-iteration seed (guaranteed non-orthogonal to e1)
    const float c0 = s00 * s00 + s01 * s01 + s02 * s02;
    const float c1 = s01 * s01 + s11 * s11 + s12 * s12;
    const float c2 = s02 * s02 + s12 * s12 + s22 * s22;
    float vx, vy, vz;
    if (c0 >= c1 && c0 >= c2) { vx = s00; vy = s01; vz = s02; }
    else if (c1 >= c2)        { vx = s01; vy = s11; vz = s12; }
    else                      { vx = s02; vy = s12; vz = s22; }

    float vlen = sqrtf(vx * vx + vy * vy + vz * vz);
    if (vlen <= 1.0e-20f) return;
    vx /= vlen; vy /= vlen; vz /= vlen;

    for (int it = 0; it < 10; ++it) {
        float nx_v = s00 * vx + s01 * vy + s02 * vz;
        float ny_v = s01 * vx + s11 * vy + s12 * vz;
        float nz_v = s02 * vx + s12 * vy + s22 * vz;
        float nl = sqrtf(nx_v * nx_v + ny_v * ny_v + nz_v * nz_v);
        if (nl <= 1.0e-20f) return;
        vx = nx_v / nl; vy = ny_v / nl; vz = nz_v / nl;
    }

    // Normalize crack ridge centroid x_D_I
    const float inv_dw = 1.0f / dn.d_w;
    dn.x_d[0] *= inv_dw;
    dn.x_d[1] *= inv_dw;
    dn.x_d[2] *= inv_dw;
    dn.n[0] = vx;
    dn.n[1] = vy;
    dn.n[2] = vz;

    // Smooth separation ramp matching Lemaitre softening window [0.70, 0.99] -> [0, 1]
    dn.alpha_sep = fminf(fmaxf((dn.d_max - 0.70f) / 0.29f, 0.0f), 1.0f);
    record_split_box();
}

// Pass 4: Conservative two-field velocity update on split nodes (opening cohesive ramp + closing Bardenhagen contact).
__global__ void kernel_dfgs_grid_update_3d(const MPMGridNode3D* grid, DFGSNode3D* d_dfgs,
                                           int nx, int ny, int nz, float dt, float avg_p_mass,
                                           bool has_gravity, float gx, float gy, float gz,
                                           float friction,
                                           int bc_x_min, int bc_x_max,
                                           int bc_y_min, int bc_y_max,
                                           int bc_z_min, int bc_z_max,
                                           const uint64_t* active_nodes, int num_active,
                                           MPMGridView3D gv = {},
                                           const int* d_mat_tag = nullptr,
                                           const float* d_mat_grid_m = nullptr,
                                           const float* d_mat_grid_dv = nullptr,
                                           int num_materials = 0,
                                           size_t num_nodes_total = 0) {
    int aidx = blockIdx.x * blockDim.x + threadIdx.x;
    if (aidx >= num_active) return;
    size_t logical_idx = static_cast<size_t>(active_nodes[aidx]);
    const long long s_slot = (gv.nx > 0) ? gv.slotIndexFromLogical(logical_idx) : static_cast<long long>(logical_idx);
    const long long d_slot = gv.dfgsSlotFromGridSlot(s_slot);
    if (d_slot < 0) return;
    const size_t idx = static_cast<size_t>(s_slot);

    DFGSNode3D& dn = d_dfgs[d_slot];
    if (dn.alpha_sep <= 0.0f) return;

    const float m0 = dn.m_side[0];
    const float m1 = dn.m_side[1];
    if (m0 <= 1.0e-20f || m1 <= 1.0e-20f) {
        // Only one side populated at this node -> no active split needed
        dn.alpha_sep = 0.0f;
        return;
    }

    const MPMGridNode3D& node = grid[idx];
    const float m_tot = m0 + m1;
    const float inv_mtot = 1.0f / m_tot;
    const float inv_m0 = 1.0f / m0;
    const float inv_m1 = 1.0f / m1;

    // Small-mass nodal regularization (identical to standard grid update)
    const float m_tol = 1.0e-8f * fmaxf(avg_p_mass, 1.0e-12f);
    const float reg0 = (m0 * m0) / (m0 * m0 + m_tol * m_tol);
    const float reg1 = (m1 * m1) / (m1 * m1 + m_tol * m_tol);

    // Split external + inter-material Bardenhagen contact force mass-proportionally
    float f_ext_tot[3] = { node.f_ext[0], node.f_ext[1], node.f_ext[2] };
    if (d_mat_tag && d_mat_grid_m && d_mat_grid_dv && d_mat_tag[idx] >= num_materials && dn.split_mat_id >= 0 && dt > 1.0e-12f) {
        const long long mn_row = mpm_mat_row(d_mat_tag, num_materials, num_nodes_total, dn.split_mat_id, idx);
        if (mn_row >= 0) {
            const size_t mn_idx = static_cast<size_t>(mn_row);
            const float mat_m = d_mat_grid_m[mn_idx];
            if (mat_m > 1.0e-20f) {
                const float inv_dt = 1.0f / dt;
                f_ext_tot[0] = mat_m * d_mat_grid_dv[mn_idx * 3 + 0] * inv_dt - (dn.f_side[0][0] + dn.f_side[1][0]);
                f_ext_tot[1] = mat_m * d_mat_grid_dv[mn_idx * 3 + 1] * inv_dt - (dn.f_side[0][1] + dn.f_side[1][1]);
                f_ext_tot[2] = mat_m * d_mat_grid_dv[mn_idx * 3 + 2] * inv_dt - (dn.f_side[0][2] + dn.f_side[1][2]);
            }
        }
    }
    const float w0 = m0 * inv_mtot;
    const float w1 = m1 * inv_mtot;
    const float fext0[3] = { w0 * f_ext_tot[0], w0 * f_ext_tot[1], w0 * f_ext_tot[2] };
    const float fext1[3] = { w1 * f_ext_tot[0], w1 * f_ext_tot[1], w1 * f_ext_tot[2] };
    (void)has_gravity; (void)gx; (void)gy; (void)gz;

    float v0_old[3] = { dn.p_side[0][0] * inv_m0, dn.p_side[0][1] * inv_m0, dn.p_side[0][2] * inv_m0 };
    float v1_old[3] = { dn.p_side[1][0] * inv_m1, dn.p_side[1][1] * inv_m1, dn.p_side[1][2] * inv_m1 };

    float v0[3] = {
        v0_old[0] + dt * (fext0[0] + reg0 * dn.f_side[0][0]) * inv_m0,
        v0_old[1] + dt * (fext0[1] + reg0 * dn.f_side[0][1]) * inv_m0,
        v0_old[2] + dt * (fext0[2] + reg0 * dn.f_side[0][2]) * inv_m0
    };
    float v1[3] = {
        v1_old[0] + dt * (fext1[0] + reg1 * dn.f_side[1][0]) * inv_m1,
        v1_old[1] + dt * (fext1[1] + reg1 * dn.f_side[1][1]) * inv_m1,
        v1_old[2] + dt * (fext1[2] + reg1 * dn.f_side[1][2]) * inv_m1
    };

    // Center-of-mass velocity (exact momentum invariant)
    const float vcm[3] = {
        (m0 * v0[0] + m1 * v1[0]) * inv_mtot,
        (m0 * v0[1] + m1 * v1[1]) * inv_mtot,
        (m0 * v0[2] + m1 * v1[2]) * inv_mtot
    };

    // Scale-isolated mass-balance factor: smoothly ramps out grazing shape-function tails (< 5% mass)
    const float min_frac = fminf(w0, w1);
    const float beta_mass = fminf(fmaxf((min_frac - 0.01f) / 0.04f, 0.0f), 1.0f);
    const float a_eff = dn.alpha_sep * beta_mass;

    const float nx_c = dn.n[0], ny_c = dn.n[1], nz_c = dn.n[2];
    const float dvx = v0[0] - v1[0];
    const float dvy = v0[1] - v1[1];
    const float dvz = v0[2] - v1[2];
    const float vn = dvx * nx_c + dvy * ny_c + dvz * nz_c; // > 0 opening, < 0 closing

    if (vn < 0.0f) {
        // Closing mode: exact conservative Bardenhagen non-penetration + Coulomb friction
        const float m_red = (m0 * m1) * inv_mtot;
        const float j_n = -m_red * vn; // > 0
        const float vtx = dvx - vn * nx_c;
        const float vty = dvy - vn * ny_c;
        const float vtz = dvz - vn * nz_c;
        const float vt_mag = sqrtf(vtx * vtx + vty * vty + vtz * vtz);
        float jx = j_n * nx_c;
        float jy = j_n * ny_c;
        float jz = j_n * nz_c;
        const float mu = fmaxf(friction, 0.0f);
        if (vt_mag > 1.0e-12f && mu > 0.0f) {
            const float j_t = fminf(m_red * vt_mag, mu * j_n);
            const float inv_vt = j_t / vt_mag;
            jx -= inv_vt * vtx;
            jy -= inv_vt * vty;
            jz -= inv_vt * vtz;
        }
        v0[0] += jx * inv_m0; v0[1] += jy * inv_m0; v0[2] += jz * inv_m0;
        v1[0] -= jx * inv_m1; v1[1] -= jy * inv_m1; v1[2] -= jz * inv_m1;
    }

    // Cohesive bonding blend toward v_cm (exact momentum conservation: m0*v0 + m1*v1 == m_tot*vcm)
    if (a_eff < 1.0f) {
        const float b = 1.0f - a_eff;
        for (int c = 0; c < 3; ++c) {
            v0[c] = a_eff * v0[c] + b * vcm[c];
            v1[c] = a_eff * v1[c] + b * vcm[c];
        }
    }

    // Apply domain boundary conditions independently to both split fields
    const size_t nyz = static_cast<size_t>(ny) * static_cast<size_t>(nz);
    const int i = static_cast<int>(logical_idx / nyz);
    const size_t rem = logical_idx - static_cast<size_t>(i) * nyz;
    const int j = static_cast<int>(rem / static_cast<size_t>(nz));
    const int k = static_cast<int>(rem - static_cast<size_t>(j) * static_cast<size_t>(nz));

    auto apply_bc_vec = [&](float v[3]) {
        if (i == 0) {
            if (bc_x_min == 0) { v[0] = v[1] = v[2] = 0.0f; }
            else if (bc_x_min == 1 || bc_x_min == 2) { if (v[0] < 0.0f) v[0] = 0.0f; }
        } else if (i == nx - 1) {
            if (bc_x_max == 0) { v[0] = v[1] = v[2] = 0.0f; }
            else if (bc_x_max == 1 || bc_x_max == 2) { if (v[0] > 0.0f) v[0] = 0.0f; }
        }
        if (j == 0) {
            if (bc_y_min == 0) { v[0] = v[1] = v[2] = 0.0f; }
            else if (bc_y_min == 1 || bc_y_min == 2) { if (v[1] < 0.0f) v[1] = 0.0f; }
        } else if (j == ny - 1) {
            if (bc_y_max == 0) { v[0] = v[1] = v[2] = 0.0f; }
            else if (bc_y_max == 1 || bc_y_max == 2) { if (v[1] > 0.0f) v[1] = 0.0f; }
        }
        if (k == 0) {
            if (bc_z_min == 0) { v[0] = v[1] = v[2] = 0.0f; }
            else if (bc_z_min == 1 || bc_z_min == 2) { if (v[2] < 0.0f) v[2] = 0.0f; }
        } else if (k == nz - 1) {
            if (bc_z_max == 0) { v[0] = v[1] = v[2] = 0.0f; }
            else if (bc_z_max == 1 || bc_z_max == 2) { if (v[2] > 0.0f) v[2] = 0.0f; }
        }
    };
    apply_bc_vec(v0);
    apply_bc_vec(v1);

    for (int c = 0; c < 3; ++c) {
        dn.v_side[0][c] = v0[c];
        dn.v_side[1][c] = v1[c];
        dn.dv_side[0][c] = v0[c] - v0_old[c];
        dn.dv_side[1][c] = v1[c] - v1_old[c];
    }
}

// SoA Pack/Unpack Kernels
__global__ void kernel_pack_aos_to_soa(const MPMParticle3D* aos, MPMParticle3DSoA soa, int chunk_size, int offset = 0, const MPMParticleAux3D* d_aux = nullptr, int aux_count = 0) {
    int local_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (local_idx >= chunk_size) return;
    int idx = offset + local_idx;
    const MPMParticle3D& p = aos[local_idx];

    soa.x[0][idx] = p.x[0]; soa.x[1][idx] = p.x[1]; soa.x[2][idx] = p.x[2];
    soa.v[0][idx] = p.v[0]; soa.v[1][idx] = p.v[1]; soa.v[2][idx] = p.v[2];

    if (soa.sigma_voigt[0]) {
        #pragma unroll
        for (int k = 0; k < 6; ++k) {
            soa.sigma_voigt[k][idx] = p.sigma.data[k];
        }
    } else {
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) {
                soa.sigma[r][c][idx] = p.sigma[r][c];
            }
        }
    }

    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            if (soa.B[r][c]) soa.B[r][c][idx] = p.B[r][c];
            if (soa.L_grad[r][c] && soa.L_grad[r][c] != soa.B[r][c]) {
                soa.L_grad[r][c][idx] = p.L_grad[r][c];
            }
        }
    }

    if (soa.lp[0]) soa.lp[0][idx] = p.lp[0];
    if (soa.lp[1]) soa.lp[1][idx] = p.lp[1];
    if (soa.lp[2]) soa.lp[2][idx] = p.lp[2];
    soa.m[idx] = p.m;
    soa.V0[idx] = p.V0;
    soa.V[idx] = p.V;
    soa.e_int[idx] = p.e_int;
    soa.temperature[idx] = p.temperature;
    soa.ep_bar[idx] = p.ep_bar;
    if (soa.ep_nl_prev) soa.ep_nl_prev[idx] = p.ep_nl_prev;
    soa.damage[idx] = p.damage;
    if (soa.lambda) soa.lambda[idx] = p.lambda;
    if (soa.t_arrival) soa.t_arrival[idx] = p.t_arrival;
    if (soa.v_min) soa.v_min[idx] = p.v_min;
    if (soa.s_shock) soa.s_shock[idx] = p.s_shock;
    if (soa.weibull_factor) soa.weibull_factor[idx] = p.weibull_factor;
    if (soa.contact_radius) soa.contact_radius[idx] = p.contact_radius;
    soa.has_failed[idx] = p.has_failed ? 1u : 0u;
    soa.object_id[idx] = static_cast<uint8_t>(p.object_id);
    if (soa.state) soa.state[idx] = static_cast<uint8_t>(p.state);
    if (soa.cluster_id) soa.cluster_id[idx] = p.cluster_id;
    if (soa.material_id) soa.material_id[idx] = static_cast<uint8_t>(p.material_id);

    int aux_i = (d_aux && p.aux_state_idx >= 0 && p.aux_state_idx < aux_count) ? p.aux_state_idx : -1;
    if (soa.F_total[0]) {
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) {
                int k = r * 3 + c;
                if (soa.F_total[k]) {
                    soa.F_total[k][idx] = (aux_i >= 0) ? d_aux[aux_i].F[r][c] : ((r == c) ? 1.0f : 0.0f);
                }
            }
        }
    }
    if (soa.hill_axes[0]) {
        if (aux_i >= 0) {
            for (int d = 0; d < 3; ++d) {
                if (soa.hill_axes[d]) soa.hill_axes[d][idx] = d_aux[aux_i].hill_a1[d];
                if (soa.hill_axes[3 + d]) soa.hill_axes[3 + d][idx] = d_aux[aux_i].hill_a2[d];
            }
        } else {
            if (soa.hill_axes[0]) soa.hill_axes[0][idx] = 1.0f;
            if (soa.hill_axes[1]) soa.hill_axes[1][idx] = 0.0f;
            if (soa.hill_axes[2]) soa.hill_axes[2][idx] = 0.0f;
            if (soa.hill_axes[3]) soa.hill_axes[3][idx] = 0.0f;
            if (soa.hill_axes[4]) soa.hill_axes[4][idx] = 1.0f;
            if (soa.hill_axes[5]) soa.hill_axes[5][idx] = 0.0f;
        }
    }
}

__global__ void kernel_unpack_soa_to_aos(MPMParticle3D* aos, MPMParticle3DSoA soa, int chunk_size, int offset = 0, MPMParticleAux3D* d_aux = nullptr, int aux_count = 0) {
    int local_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (local_idx >= chunk_size) return;
    int idx = offset + local_idx;
    MPMParticle3D& p = aos[local_idx];

    p.x[0] = soa.x[0][idx]; p.x[1] = soa.x[1][idx]; p.x[2] = soa.x[2][idx];
    p.v[0] = soa.v[0][idx]; p.v[1] = soa.v[1][idx]; p.v[2] = soa.v[2][idx];

    if (soa.sigma_voigt[0]) {
        #pragma unroll
        for (int k = 0; k < 6; ++k) {
            p.sigma.data[k] = soa.sigma_voigt[k][idx];
        }
    } else {
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) {
                p.sigma[r][c] = soa.sigma[r][c][idx];
            }
        }
    }

    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            const float b_val = soa.B[r][c] ? soa.B[r][c][idx] : 0.0f;
            p.B[r][c] = b_val;
            p.L_grad[r][c] = (soa.L_grad[r][c] && soa.L_grad[r][c] != soa.B[r][c]) ? soa.L_grad[r][c][idx] : b_val;
        }
    }

    const float lp_def = 0.5f * cbrtf(fmaxf(1.0e-18f, soa.V[idx]));
    p.lp[0] = soa.lp[0] ? soa.lp[0][idx] : lp_def;
    p.lp[1] = soa.lp[1] ? soa.lp[1][idx] : lp_def;
    p.lp[2] = soa.lp[2] ? soa.lp[2][idx] : lp_def;
    p.m = soa.m[idx];
    p.V0 = soa.V0[idx];
    p.V = soa.V[idx];
    p.J = (p.V0 > 1.0e-20f) ? (p.V / p.V0) : 1.0f;
    p.e_int = soa.e_int[idx];
    p.temperature = soa.temperature[idx];
    p.ep_bar = soa.ep_bar[idx];
    if (soa.ep_nl_prev) p.ep_nl_prev = soa.ep_nl_prev[idx];
    p.damage = soa.damage[idx];
    if (soa.lambda) p.lambda = soa.lambda[idx];
    if (soa.t_arrival) p.t_arrival = soa.t_arrival[idx];
    if (soa.v_min) p.v_min = soa.v_min[idx];
    if (soa.s_shock) p.s_shock = soa.s_shock[idx];
    if (soa.weibull_factor) p.weibull_factor = soa.weibull_factor[idx];
    if (soa.contact_radius) p.contact_radius = soa.contact_radius[idx];
    p.has_failed = (soa.has_failed[idx] != 0);
    p.object_id = static_cast<int>(soa.object_id[idx]);
    if (soa.state) p.state = static_cast<uint8_t>(soa.state[idx]);
    if (soa.cluster_id) p.cluster_id = soa.cluster_id[idx];
    if (soa.material_id) p.material_id = static_cast<int>(soa.material_id[idx]);

    if (d_aux && idx < aux_count && (soa.F_total[0] || soa.hill_axes[0])) {
        MPMParticleAux3D aux{};
        if (soa.F_total[0]) {
            for (int r = 0; r < 3; ++r) {
                for (int c = 0; c < 3; ++c) {
                    int k = r * 3 + c;
                    aux.F[r][c] = soa.F_total[k] ? soa.F_total[k][idx] : ((r == c) ? 1.0f : 0.0f);
                }
            }
        }
        if (soa.hill_axes[0]) {
            for (int d = 0; d < 3; ++d) {
                aux.hill_a1[d] = soa.hill_axes[d] ? soa.hill_axes[d][idx] : (d == 0 ? 1.0f : 0.0f);
                aux.hill_a2[d] = soa.hill_axes[3 + d] ? soa.hill_axes[3 + d][idx] : (d == 1 ? 1.0f : 0.0f);
            }
        }
        d_aux[idx] = aux;
        p.aux_state_idx = idx;
    } else {
        p.aux_state_idx = -1;
    }
}

__host__ __device__ inline int* mpm_cell_slot_ptr(MPMGridNode3D& node, int slot) {
    switch (slot) {
        case 0: return reinterpret_cast<int*>(&node.dT_cond);
        case 1: return reinterpret_cast<int*>(&node.q_fric);
        case 2: return reinterpret_cast<int*>(&node.t_star);
        case 3: return reinterpret_cast<int*>(&node.v_energetic);
        case 4: return reinterpret_cast<int*>(&node.v_reacted);
        case 5: return reinterpret_cast<int*>(&node.f_int[0]);
        case 6: return reinterpret_cast<int*>(&node.f_int[1]);
        default: return reinterpret_cast<int*>(&node.f_int[2]);
    }
}

__host__ __device__ inline int mpm_cell_slot_read(const MPMGridNode3D& node, int slot) {
    switch (slot) {
        case 0: return *reinterpret_cast<const int*>(&node.dT_cond);
        case 1: return *reinterpret_cast<const int*>(&node.q_fric);
        case 2: return *reinterpret_cast<const int*>(&node.t_star);
        case 3: return *reinterpret_cast<const int*>(&node.v_energetic);
        case 4: return *reinterpret_cast<const int*>(&node.v_reacted);
        case 5: return *reinterpret_cast<const int*>(&node.f_int[0]);
        case 6: return *reinterpret_cast<const int*>(&node.f_int[1]);
        default: return *reinterpret_cast<const int*>(&node.f_int[2]);
    }
}

__global__ void kernel_clear_grid_cell_counts_3d(MPMGridNode3D* grid, int num_nodes, int init_val) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_nodes) return;
    MPMGridNode3D& g = grid[idx];
    if (init_val == 0) {
        g.dT_cond = 0.0f;
        g.q_fric = 0.0f;
        g.t_star = 0.0f;
        g.v_energetic = 0.0f;
        g.v_reacted = 0.0f;
        g.f_int[0] = 0.0f;
        g.f_int[1] = 0.0f;
        g.f_int[2] = 0.0f;
    } else {
        for (int s = 0; s < 8; ++s) {
            *mpm_cell_slot_ptr(g, s) = init_val;
        }
    }
}

__global__ void kernel_count_particles_per_cell_3d(
    MPMParticle3DSoA soa, int num_particles,
    MPMGridNode3D* grid, int nx, int ny, int nz,
    float inv_dx, float inv_dy, float inv_dz,
    float xmin, float ymin, float zmin,
    MPMGridView3D gv = {})
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_particles) return;

    int cx = static_cast<int>(floorf((soa.x[0][idx] - xmin) * inv_dx));
    int cy = static_cast<int>(floorf((soa.x[1][idx] - ymin) * inv_dy));
    int cz = static_cast<int>(floorf((soa.x[2][idx] - zmin) * inv_dz));
    cx = cx < 0 ? 0 : (cx >= nx ? nx - 1 : cx);
    cy = cy < 0 ? 0 : (cy >= ny ? ny - 1 : cy);
    cz = cz < 0 ? 0 : (cz >= nz ? nz - 1 : cz);

    const long long c_idx = (gv.nx > 0) ? gv.slotIndex(cx, cy, cz) : static_cast<long long>((static_cast<size_t>(cx) * ny + cy) * nz + cz);
    if (c_idx < 0) return;
    MPMGridNode3D& cell = grid[c_idx];
    for (int s = 0; s < 8; ++s) {
        int* slot_ptr = mpm_cell_slot_ptr(cell, s);
        if (*slot_ptr == -1) {
            if (atomicCAS(slot_ptr, -1, idx) == -1) {
                break;
            }
        }
    }
}

__global__ void kernel_extract_mpm_vtk_snapshot_3d(
    MPMParticle3DSoA soa, int particle_offset, int chunk_particles,
    float* d_points, float* d_vel,
    float* d_von_mises, float* d_pressure,
    float* d_ep_bar, float* d_damage,
    float* d_temp, uint8_t* d_obj_id, uint8_t* d_mat_id,
    uint8_t* d_particle_density,
    const MPMGridNode3D* grid, int nx, int ny, int nz,
    float inv_dx, float inv_dy, float inv_dz,
    float xmin, float ymin, float zmin,
    bool has_vel, bool has_stress, bool has_strain, bool has_damage, bool has_temp,
    bool has_pressure, bool has_material_id, bool has_object_id, bool has_particle_density,
    uint8_t* d_failed, uint8_t* d_melted, float* d_jacobian,
    const MaterialTable3D* d_mat_tables, int num_mat_tables,
    MPMGridView3D gv = {})
{
    int local_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (local_idx >= chunk_particles) return;
    int idx = particle_offset + local_idx;

    if (d_failed) {
        d_failed[local_idx] = ((soa.has_failed && soa.has_failed[idx] != 0) ||
                               (soa.damage && soa.damage[idx] >= 0.99f)) ? 1 : 0;
    }
    if (d_melted) {
        const int moid = soa.object_id ? soa.object_id[idx] : 0;
        bool melted = false;
        if (d_mat_tables && moid >= 0 && moid < num_mat_tables && soa.temperature) {
            const MaterialTable3D& mm = d_mat_tables[moid];
            melted = (mm.T_melt > mm.T_room) && (soa.temperature[idx] >= mm.T_melt);
        }
        d_melted[local_idx] = melted ? 1 : 0;
    }
    if (d_jacobian) {
        const float v0j = soa.V0 ? soa.V0[idx] : 0.0f;
        d_jacobian[local_idx] = (v0j > 1.0e-20f && soa.V) ? (soa.V[idx] / v0j) : 1.0f;
    }

    float px = soa.x[0][idx];
    float py = soa.x[1][idx];
    float pz = soa.x[2][idx];

    if (d_points) {
        d_points[local_idx * 3 + 0] = px;
        d_points[local_idx * 3 + 1] = py;
        d_points[local_idx * 3 + 2] = pz;
    }
    if (has_vel && d_vel) {
        d_vel[local_idx * 3 + 0] = soa.v[0][idx];
        d_vel[local_idx * 3 + 1] = soa.v[1][idx];
        d_vel[local_idx * 3 + 2] = soa.v[2][idx];
    }
    if (has_stress || has_pressure) {
        float s00 = soa.sigma_voigt[0] ? soa.sigma_voigt[0][idx] : soa.sigma[0][0][idx];
        float s11 = soa.sigma_voigt[1] ? soa.sigma_voigt[1][idx] : soa.sigma[1][1][idx];
        float s22 = soa.sigma_voigt[2] ? soa.sigma_voigt[2][idx] : soa.sigma[2][2][idx];
        float mean_s = (s00 + s11 + s22) * (1.0f / 3.0f);
        if (has_stress && d_von_mises) {
            float s01 = soa.sigma_voigt[3] ? soa.sigma_voigt[3][idx] : soa.sigma[0][1][idx];
            float s12 = soa.sigma_voigt[4] ? soa.sigma_voigt[4][idx] : soa.sigma[1][2][idx];
            float s20 = soa.sigma_voigt[5] ? soa.sigma_voigt[5][idx] : soa.sigma[2][0][idx];
            float dev00 = s00 - mean_s;
            float dev11 = s11 - mean_s;
            float dev22 = s22 - mean_s;
            d_von_mises[local_idx] = sqrtf(1.5f * (dev00*dev00 + dev11*dev11 + dev22*dev22 + 2.0f*(s01*s01 + s12*s12 + s20*s20)));
        }
        if (has_pressure && d_pressure) d_pressure[local_idx] = -mean_s;
    }
    if (has_strain && d_ep_bar) d_ep_bar[local_idx] = soa.ep_bar[idx];
    if (has_damage && d_damage) d_damage[local_idx] = soa.damage[idx];
    if (has_temp && d_temp) d_temp[local_idx] = soa.temperature[idx];
    if (has_object_id && d_obj_id) {
        int oid = soa.object_id[idx];
        d_obj_id[local_idx] = static_cast<uint8_t>(oid < 0 ? 0 : (oid > 255 ? 255 : oid));
    }
    if (has_material_id && d_mat_id) {
        int mid = soa.material_id ? soa.material_id[idx] : 0;
        d_mat_id[local_idx] = static_cast<uint8_t>(mid < 0 ? 0 : (mid > 255 ? 255 : mid));
    }
    if (has_particle_density && d_particle_density) {
        if (grid && nx > 0 && ny > 0 && nz > 0) {
            int cx = static_cast<int>(floorf((px - xmin) * inv_dx));
            int cy = static_cast<int>(floorf((py - ymin) * inv_dy));
            int cz = static_cast<int>(floorf((pz - zmin) * inv_dz));
            cx = cx < 0 ? 0 : (cx >= nx ? nx - 1 : cx);
            cy = cy < 0 ? 0 : (cy >= ny ? ny - 1 : cy);
            cz = cz < 0 ? 0 : (cz >= nz ? nz - 1 : cz);

            int ix_lo = (cx > 0) ? (cx - 1) : 0;
            int ix_hi = (cx + 1 < nx) ? (cx + 1) : (nx - 1);
            int iy_lo = (cy > 0) ? (cy - 1) : 0;
            int iy_hi = (cy + 1 < ny) ? (cy + 1) : (ny - 1);
            int iz_lo = (cz > 0) ? (cz - 1) : 0;
            int iz_hi = (cz + 1 < nz) ? (cz + 1) : (nz - 1);

            const int my_obj = soa.object_id ? soa.object_id[idx] : 0;
            const bool my_failed = (soa.has_failed && soa.has_failed[idx] != 0) ||
                                   (soa.damage && soa.damage[idx] >= 0.99f);

            const float cell_min_dx = 1.0f / fmaxf(inv_dx, fmaxf(inv_dy, inv_dz));
            float dp_i = (soa.lp[0] && soa.lp[0][idx] > 1.0e-9f) ? (2.0f * soa.lp[0][idx]) : (0.5f * cell_min_dx);

            int neighbor_count = 1; // Always count self
            for (int ix = ix_lo; ix <= ix_hi; ++ix) {
                for (int iy = iy_lo; iy <= iy_hi; ++iy) {
                    for (int iz = iz_lo; iz <= iz_hi; ++iz) {
                        const long long c_idx = (gv.nx > 0) ? gv.slotIndex(ix, iy, iz) : static_cast<long long>((static_cast<size_t>(ix) * ny + iy) * nz + iz);
                        if (c_idx < 0) continue;
                        const MPMGridNode3D& cell = grid[c_idx];
                        for (int s = 0; s < 8; ++s) {
                            int q = mpm_cell_slot_read(cell, s);
                            if (q < 0) break;
                            if (q == idx) continue;

                            // 1. Same-object filter: prevents particles smeared onto a foreign solid surface
                            // from inheriting the solid body's bulk particle density.
                            int q_obj = soa.object_id ? soa.object_id[q] : 0;
                            if (q_obj != my_obj) continue;

                            // 2. Failure-state isolation: failed/eroded spall particles smeared across an intact
                            // surface of the same object do not count intact core particles (and vice versa).
                            bool q_failed = (soa.has_failed && soa.has_failed[q] != 0) ||
                                            (soa.damage && soa.damage[q] >= 0.99f);
                            if (my_failed != q_failed) continue;

                            // 3. Exact Euclidean sub-cell cutoff radius r_cut = 1.80 * d_p:
                            // Includes 1st-shell face/edge/corner neighbors (up to sqrt(3)*d_p = 1.732*d_p)
                            // while excluding deeper 2nd-shell layers (2.0*d_p).
                            float dp_q = (soa.lp[0] && soa.lp[0][q] > 1.0e-9f) ? (2.0f * soa.lp[0][q]) : dp_i;
                            float r_cut = 1.80f * 0.5f * (dp_i + dp_q);
                            float dx_pq = px - soa.x[0][q];
                            float dy_pq = py - soa.x[1][q];
                            float dz_pq = pz - soa.x[2][q];
                            if (dx_pq * dx_pq + dy_pq * dy_pq + dz_pq * dz_pq <= r_cut * r_cut) {
                                ++neighbor_count;
                            }
                        }
                    }
                }
            }
            d_particle_density[local_idx] = static_cast<uint8_t>(neighbor_count > 255 ? 255 : neighbor_count);
        } else {
            d_particle_density[local_idx] = 1;
        }
    }
}

// 1. P2G Scatter Kernel (Coalesced SoA)
// P2G_MODE == MPM_P2G_SCATTER: normal scatter. Material fields go to the dense rows when
//   d_mat_tag == nullptr, or to compact slots (multi-material nodes only) when d_mat_tag is set.
// P2G_MODE == MPM_P2G_TAG: compact-storage pre-pass. Visits exactly the same stencil nodes
//   with the same filters as the scatter pass, but only records per-node material tags and
//   builds the active-node list. No mass/momentum/force is written.
template <int P2G_MODE>
__global__ void kernel_p2g_3d(MPMParticle3DSoA soa, int num_particles,
                              MPMGridNode3D* grid, int nx, int ny, int nz,
                              float dx, float dy, float dz, int transfer_scheme,
                              float xmin, float ymin, float zmin,
                              uint64_t* d_active_nodes, int* d_num_active_nodes,
                              const MaterialTable3D* d_mat_tables,
                              float* d_mat_m = nullptr, float* d_mat_p = nullptr,
                              float* d_mat_f = nullptr,
                              int num_materials = 1,
                              int bc_x_min = 1, int bc_x_max = 1,
                              int bc_y_min = 1, int bc_y_max = 1,
                              int bc_z_min = 1, int bc_z_max = 1,
                              int* d_mat_tag = nullptr, int* d_mat_counters = nullptr,
                              MPMGridView3D gv = {}, size_t num_pool_nodes = 0,
                              DFGSNode3D* d_dfgs = nullptr,
                              bool global_dfgs_enable = false,
                              const TLMPMParticleState3D* d_tl_particles = nullptr,
                              float* d_tl_spatial_mp = nullptr,
                              float* d_mat_tl_mp = nullptr,
                              int* d_dfgs_box = nullptr,
                              int dfgs_imin = -1000000, int dfgs_imax = 100000000,
                              int dfgs_jmin = -1000000, int dfgs_jmax = 100000000,
                              int dfgs_kmin = -1000000, int dfgs_kmax = 100000000) {
    int p_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (p_idx >= num_particles) return;
    if constexpr (P2G_MODE == MPM_P2G_DFGS_SPLIT) {
        int bi = static_cast<int>(floorf((soa.x[0][p_idx] - xmin) / dx));
        int bj = static_cast<int>(floorf((soa.x[1][p_idx] - ymin) / dy));
        int bk = static_cast<int>(floorf((soa.x[2][p_idx] - zmin) / dz));
        if (bi < dfgs_imin || bi > dfgs_imax ||
            bj < dfgs_jmin || bj > dfgs_jmax ||
            bk < dfgs_kmin || bk > dfgs_kmax) {
            return;
        }
    }
    if ((soa.state && soa.state[p_idx] == 2) || soa.m[p_idx] <= 0.0f) return;

    const bool is_tl_p = (d_tl_particles != nullptr && d_tl_particles[p_idx].tl_active != 0);

    int p_mat_id = (soa.material_id ? soa.material_id[p_idx] : 0);
    if (p_mat_id < 0 || p_mat_id >= num_materials) p_mat_id = 0;
    size_t num_nodes_total = (num_pool_nodes > 0) ? num_pool_nodes : (static_cast<size_t>(nx) * ny * nz);
    constexpr float s_cutoff = (P2G_MODE == MPM_P2G_TAG) ? MPM_P2G_TAG_CUTOFF : MPM_P2G_SCATTER_CUTOFF;

    int obj_id = soa.object_id[p_idx];
    const MaterialTable3D& mat = d_mat_tables[obj_id];
    int eff_transfer_scheme = (mat.transfer_scheme >= 0) ? mat.transfer_scheme : transfer_scheme;
    const bool is_fluid_water = (mat.material_model == MPMMaterialModel::TaitWater);
    const bool is_energetic = (mat.material_model == MPMMaterialModel::JWLProgrammedBurn ||
                               mat.material_model == MPMMaterialModel::CRESTReactiveBurn ||
                               mat.material_model == MPMMaterialModel::LeeTarverIgnitionGrowth);
    const bool is_solid_mat = !is_fluid_water && !is_energetic && (mat.material_model != MPMMaterialModel::DruckerPragerSoil);
    const bool p_dfgs_enabled = (d_dfgs != nullptr) && is_solid_mat &&
        ((mat.enable_crack_splitting >= 0) ? (mat.enable_crack_splitting != 0) : global_dfgs_enable);

    float px = soa.x[0][p_idx] - xmin;
    float py = soa.x[1][p_idx] - ymin;
    float pz = soa.x[2][p_idx] - zmin;

    float p_m = soa.m[p_idx];
    float p_V = soa.V[p_idx];
    float p_damage = soa.damage[p_idx];
    const bool p_failed_p2g = (soa.has_failed && soa.has_failed[p_idx] != 0) || (p_damage >= 0.99f);
    // Exclude already-failed particles from grid plastic_strain accumulation so loose dust halos
    // never bleed high ep_bar back into adjacent intact fragment edges.
    float p_ep_bar = p_failed_p2g ? 0.0f : soa.ep_bar[p_idx];
    float p_temp = soa.temperature ? soa.temperature[p_idx] : mat.T_room;
    float t_star_p = (is_solid_mat && mat.T_melt > mat.T_room)
        ? fminf(fmaxf((p_temp - mat.T_room) / (mat.T_melt - mat.T_room), 0.0f), 1.5f)
        : 0.0f;
    float lp_x = soa.lp[0] ? soa.lp[0][p_idx] : (0.25f * dx);
    float lp_y = soa.lp[1] ? soa.lp[1][p_idx] : (0.25f * dy);
    float lp_z = soa.lp[2] ? soa.lp[2][p_idx] : (0.25f * dz);
    float v_x = soa.v[0][p_idx], v_y = soa.v[1][p_idx], v_z = soa.v[2][p_idx];
    float p_lambda = (soa.lambda ? soa.lambda[p_idx] : 0.0f);
    float p_V_eff = (p_V > 1.0e-30f) ? p_V : (p_m / fmaxf(mat.density, 1000.0f));
    float p_v_solid = (is_solid_mat || is_energetic) ? p_V_eff : 0.0f;

    float s_xx = soa.sigma_voigt[0][p_idx]; float s_yy = soa.sigma_voigt[1][p_idx]; float s_zz = soa.sigma_voigt[2][p_idx];
    float s_xy = soa.sigma_voigt[3][p_idx]; float s_yz = soa.sigma_voigt[4][p_idx]; float s_zx = soa.sigma_voigt[5][p_idx];

    const bool has_B = (soa.B[0][0] != nullptr);
    float B_00 = has_B ? soa.B[0][0][p_idx] : 0.0f, B_01 = has_B ? soa.B[0][1][p_idx] : 0.0f, B_02 = has_B ? soa.B[0][2][p_idx] : 0.0f;
    float B_10 = has_B ? soa.B[1][0][p_idx] : 0.0f, B_11 = has_B ? soa.B[1][1][p_idx] : 0.0f, B_12 = has_B ? soa.B[1][2][p_idx] : 0.0f;
    float B_20 = has_B ? soa.B[2][0][p_idx] : 0.0f, B_21 = has_B ? soa.B[2][1][p_idx] : 0.0f, B_22 = has_B ? soa.B[2][2][p_idx] : 0.0f;

    int base_i = static_cast<int>(floorf(px / dx));
    int base_j = static_cast<int>(floorf(py / dy));
    int base_k = static_cast<int>(floorf(pz / dz));

    float press = - (s_xx + s_yy + s_zz) / 3.0f;
    float diff_xy = s_xx - s_yy;
    float diff_yz = s_yy - s_zz;
    float diff_zx = s_zz - s_xx;
    float vm_stress = sqrtf(0.5f * (diff_xy * diff_xy + diff_yz * diff_yz + diff_zx * diff_zx) +
                            3.0f * (s_xy * s_xy + s_yz * s_yz + s_zx * s_zx));

    if (eff_transfer_scheme == 3) {
        // Radial Moving Least Squares MPM (Wendland C2 ellipsoidal per-axis normalized kernel with Centroid-Centered Linear Completeness)
        float inv_dx = 1.0f / dx;
        float inv_dy = 1.0f / dy;
        float inv_dz = 1.0f / dz;

        // Pass 1: Local partition of unity sum, centroid displacement, and 2nd-moment tensor via Parallel-Axis Theorem
        float local_w_sum = 0.0f;
        float sum_wx = 0.0f, sum_wy = 0.0f, sum_wz = 0.0f;
        float sum_wxx = 0.0f, sum_wxy = 0.0f, sum_wxz = 0.0f;
        float sum_wyy = 0.0f, sum_wyz = 0.0f, sum_wzz = 0.0f;

        for (int offset_i = -2; offset_i <= 2; ++offset_i) {
            int raw_i = base_i + offset_i;
            int i = raw_i;
            float sign_x = 1.0f;
            if (!resolve_ghost_node_3d(i, sign_x, nx, bc_x_min, bc_x_max)) continue;
            float node_x = (static_cast<float>(raw_i) + 0.5f) * dx;

            for (int offset_j = -2; offset_j <= 2; ++offset_j) {
                int raw_j = base_j + offset_j;
                int j = raw_j;
                float sign_y = 1.0f;
                if (!resolve_ghost_node_3d(j, sign_y, ny, bc_y_min, bc_y_max)) continue;
                float node_y = (static_cast<float>(raw_j) + 0.5f) * dy;

                for (int offset_k = -2; offset_k <= 2; ++offset_k) {
                    int raw_k = base_k + offset_k;
                    int k = raw_k;
                    float sign_z = 1.0f;
                    if (!resolve_ghost_node_3d(k, sign_z, nz, bc_z_min, bc_z_max)) continue;
                    float node_z = (static_cast<float>(raw_k) + 0.5f) * dz;

                    float dist_x = node_x - px;
                    float dist_y = node_y - py;
                    float dist_z = node_z - pz;
                    float rxn = dist_x * inv_dx;
                    float ryn = dist_y * inv_dy;
                    float rzn = dist_z * inv_dz;
                    float r_norm = sqrtf(rxn * rxn + ryn * ryn + rzn * rzn);
                    if (r_norm >= 2.0f) continue;

                    float w = evalWendland_C2_dev(r_norm, 2.0f);
                    if (w < 1.0e-7f) continue;

                    local_w_sum += w;
                    sum_wx += w * dist_x;
                    sum_wy += w * dist_y;
                    sum_wz += w * dist_z;

                    sum_wxx += w * dist_x * dist_x;
                    sum_wxy += w * dist_x * dist_y;
                    sum_wxz += w * dist_x * dist_z;
                    sum_wyy += w * dist_y * dist_y;
                    sum_wyz += w * dist_y * dist_z;
                    sum_wzz += w * dist_z * dist_z;
                }
            }
        }

        if (local_w_sum > 1.0e-7f) {
            float inv_w_sum = 1.0f / local_w_sum;
            float delta_x = sum_wx * inv_w_sum;
            float delta_y = sum_wy * inv_w_sum;
            float delta_z = sum_wz * inv_w_sum;
            float xc = px + delta_x;
            float yc = py + delta_y;
            float zc = pz + delta_z;

            // Parallel-Axis Moment Tensor: D = sum(w * (x - xc)(x - xc)^T) / w_sum
            //                                = sum(w * (x - p)(x - p)^T) / w_sum - delta * delta^T
            float D[3][3];
            D[0][0] = sum_wxx * inv_w_sum - delta_x * delta_x;
            D[0][1] = sum_wxy * inv_w_sum - delta_x * delta_y;
            D[0][2] = sum_wxz * inv_w_sum - delta_x * delta_z;
            D[1][0] = D[0][1];
            D[1][1] = sum_wyy * inv_w_sum - delta_y * delta_y;
            D[1][2] = sum_wyz * inv_w_sum - delta_y * delta_z;
            D[2][0] = D[0][2];
            D[2][1] = D[1][2];
            D[2][2] = sum_wzz * inv_w_sum - delta_z * delta_z;

            float D00 = D[0][0] * inv_dx * inv_dx;
            float D01 = D[0][1] * inv_dx * inv_dy;
            float D02 = D[0][2] * inv_dx * inv_dz;
            float D11 = D[1][1] * inv_dy * inv_dy;
            float D12 = D[1][2] * inv_dy * inv_dz;
            float D22 = D[2][2] * inv_dz * inv_dz;

            float D_inv[3][3];
            float det_norm = D00 * (D11 * D22 - D12 * D12) -
                             D01 * (D01 * D22 - D12 * D02) +
                             D02 * (D01 * D12 - D11 * D02);

            if (det_norm > 1.0e-5f) {
                float inv_det = 1.0f / det_norm;
                D_inv[0][0] =  (D11 * D22 - D12 * D12) * inv_det * inv_dx * inv_dx;
                D_inv[0][1] = -(D01 * D22 - D12 * D02) * inv_det * inv_dx * inv_dy;
                D_inv[0][2] =  (D01 * D12 - D11 * D02) * inv_det * inv_dx * inv_dz;
                D_inv[1][0] = D_inv[0][1];
                D_inv[1][1] =  (D00 * D22 - D02 * D02) * inv_det * inv_dy * inv_dy;
                D_inv[1][2] = -(D00 * D12 - D01 * D02) * inv_det * inv_dy * inv_dz;
                D_inv[2][0] = D_inv[0][2];
                D_inv[2][1] = D_inv[1][2];
                D_inv[2][2] =  (D00 * D11 - D01 * D01) * inv_det * inv_dz * inv_dz;
            } else {
                D_inv[0][0] = 5.5f * inv_dx * inv_dx; D_inv[0][1] = 0.0f;                 D_inv[0][2] = 0.0f;
                D_inv[1][0] = 0.0f;                 D_inv[1][1] = 5.5f * inv_dy * inv_dy; D_inv[1][2] = 0.0f;
                D_inv[2][0] = 0.0f;                 D_inv[2][1] = 0.0f;                 D_inv[2][2] = 5.5f * inv_dz * inv_dz;
            }

            float s_Dinv[3][3];
            s_Dinv[0][0] = s_xx * D_inv[0][0] + s_xy * D_inv[1][0] + s_zx * D_inv[2][0];
            s_Dinv[0][1] = s_xx * D_inv[0][1] + s_xy * D_inv[1][1] + s_zx * D_inv[2][1];
            s_Dinv[0][2] = s_xx * D_inv[0][2] + s_xy * D_inv[1][2] + s_zx * D_inv[2][2];

            s_Dinv[1][0] = s_xy * D_inv[0][0] + s_yy * D_inv[1][0] + s_yz * D_inv[2][0];
            s_Dinv[1][1] = s_xy * D_inv[0][1] + s_yy * D_inv[1][1] + s_yz * D_inv[2][1];
            s_Dinv[1][2] = s_xy * D_inv[0][2] + s_yy * D_inv[1][2] + s_yz * D_inv[2][2];

            s_Dinv[2][0] = s_zx * D_inv[0][0] + s_yz * D_inv[1][0] + s_zz * D_inv[2][0];
            s_Dinv[2][1] = s_zx * D_inv[0][1] + s_yz * D_inv[1][1] + s_zz * D_inv[2][1];
            s_Dinv[2][2] = s_zx * D_inv[0][2] + s_yz * D_inv[1][2] + s_zz * D_inv[2][2];

            for (int offset_i = -2; offset_i <= 2; ++offset_i) {
                int raw_i = base_i + offset_i;
                int i = raw_i;
                float sign_x = 1.0f;
                if (!resolve_ghost_node_3d(i, sign_x, nx, bc_x_min, bc_x_max)) continue;
                float node_x = (static_cast<float>(raw_i) + 0.5f) * dx;

                for (int offset_j = -2; offset_j <= 2; ++offset_j) {
                    int raw_j = base_j + offset_j;
                    int j = raw_j;
                    float sign_y = 1.0f;
                    if (!resolve_ghost_node_3d(j, sign_y, ny, bc_y_min, bc_y_max)) continue;
                    float node_y = (static_cast<float>(raw_j) + 0.5f) * dy;

                    for (int offset_k = -2; offset_k <= 2; ++offset_k) {
                        int raw_k = base_k + offset_k;
                        int k = raw_k;
                        float sign_z = 1.0f;
                        if (!resolve_ghost_node_3d(k, sign_z, nz, bc_z_min, bc_z_max)) continue;
                        float node_z = (static_cast<float>(raw_k) + 0.5f) * dz;

                        float dist_x = node_x - px;
                        float dist_y = node_y - py;
                        float dist_z = node_z - pz;
                        float rxn = dist_x * inv_dx;
                        float ryn = dist_y * inv_dy;
                        float rzn = dist_z * inv_dz;
                        float r_norm = sqrtf(rxn * rxn + ryn * ryn + rzn * rzn);
                        if (r_norm >= 2.0f) continue;

                        float w = evalWendland_C2_dev(r_norm, 2.0f);
                        if (w < s_cutoff) continue;

                        float weight = w * inv_w_sum;

                        size_t logical_idx = (static_cast<size_t>(i) * ny + j) * nz + k;
                        const long long slot_ll = (gv.nx > 0) ? gv.slotIndex(i, j, k) : static_cast<long long>(logical_idx);
                        if (slot_ll < 0) continue;
                        size_t node_idx = static_cast<size_t>(slot_ll);
                        if constexpr (P2G_MODE == MPM_P2G_TAG) {
                            if (mpm_tag_node_material(d_mat_tag, node_idx, p_mat_id) && d_active_nodes && d_num_active_nodes) {
                                int pos = atomicAdd(d_num_active_nodes, 1);
                                d_active_nodes[pos] = static_cast<uint64_t>(logical_idx);
                            }
                            continue;
                        }
                        if constexpr (P2G_MODE == MPM_P2G_DFGS_SPLIT) {
                            const long long dfgs_sl = d_dfgs ? gv.dfgsSlotFromGridSlot(static_cast<long long>(node_idx)) : -1;
                        if (dfgs_sl < 0 || d_dfgs[dfgs_sl].alpha_sep <= 0.0f) continue;
                            float dc_x = node_x - xc;
                            float dc_y = node_y - yc;
                            float dc_z = node_z - zc;
                            float v_apic_x = v_x + (B_00 * dc_x + B_01 * dc_y + B_02 * dc_z);
                            float v_apic_y = v_y + (B_10 * dc_x + B_11 * dc_y + B_12 * dc_z);
                            float v_apic_z = v_z + (B_20 * dc_x + B_21 * dc_y + B_22 * dc_z);
                            float f_stress_x = -p_V * weight * (s_Dinv[0][0] * dc_x + s_Dinv[0][1] * dc_y + s_Dinv[0][2] * dc_z);
                            float f_stress_y = -p_V * weight * (s_Dinv[1][0] * dc_x + s_Dinv[1][1] * dc_y + s_Dinv[1][2] * dc_z);
                            float f_stress_z = -p_V * weight * (s_Dinv[2][0] * dc_x + s_Dinv[2][1] * dc_y + s_Dinv[2][2] * dc_z);
                            dfgs_scatter_split_node(d_dfgs, dfgs_sl, node_idx, px, py, pz,
                                p_m * weight,
                                sign_x * p_m * weight * v_apic_x, sign_y * p_m * weight * v_apic_y, sign_z * p_m * weight * v_apic_z,
                                sign_x * f_stress_x, sign_y * f_stress_y, sign_z * f_stress_z,
                                p_mat_id, d_mat_tag, num_materials);
                            continue;
                        }
                        MPMGridNode3D* node = &grid[node_idx];

                        float old_m = atomicAdd(&node->m, p_m * weight);
                        atomicAdd(&node->w_sum, weight);
                        if (is_solid_mat) atomicAdd(&node->m_solid, p_m * weight);
                        if (p_v_solid > 0.0f) atomicAdd(&node->v_solid, p_v_solid * weight);
                        if (is_energetic) {
                            atomicAdd(&node->m_energetic, p_m * weight);
                            atomicAdd(&node->m_reacted, p_m * weight * p_lambda);
                            atomicAdd(&node->v_energetic, p_V * weight);
                            atomicAdd(&node->v_reacted, p_V * weight * p_lambda);
                        }
                        if (old_m == 0.0f && d_active_nodes && d_num_active_nodes) {
                            int pos = atomicAdd(d_num_active_nodes, 1);
                            d_active_nodes[pos] = static_cast<uint64_t>(logical_idx);
                        }

                        float dc_x = node_x - xc;
                        float dc_y = node_y - yc;
                        float dc_z = node_z - zc;

                        float v_apic_x = v_x + (B_00 * dc_x + B_01 * dc_y + B_02 * dc_z);
                        float v_apic_y = v_y + (B_10 * dc_x + B_11 * dc_y + B_12 * dc_z);
                        float v_apic_z = v_z + (B_20 * dc_x + B_21 * dc_y + B_22 * dc_z);

                        atomicAdd(&node->p[0], sign_x * p_m * weight * v_apic_x);
                        atomicAdd(&node->p[1], sign_y * p_m * weight * v_apic_y);
                        atomicAdd(&node->p[2], sign_z * p_m * weight * v_apic_z);
                        atomicAdd(&node->ke_p2g_raw, 0.5f * p_m * weight * (v_apic_x * v_apic_x + v_apic_y * v_apic_y + v_apic_z * v_apic_z));

                        float f_stress_x = -p_V * weight * (s_Dinv[0][0] * dc_x + s_Dinv[0][1] * dc_y + s_Dinv[0][2] * dc_z);
                        float f_stress_y = -p_V * weight * (s_Dinv[1][0] * dc_x + s_Dinv[1][1] * dc_y + s_Dinv[1][2] * dc_z);
                        float f_stress_z = -p_V * weight * (s_Dinv[2][0] * dc_x + s_Dinv[2][1] * dc_y + s_Dinv[2][2] * dc_z);

                        atomicAdd(&node->f_int[0], sign_x * f_stress_x);
                        atomicAdd(&node->f_int[1], sign_y * f_stress_y);
                        atomicAdd(&node->f_int[2], sign_z * f_stress_z);

                        if (is_tl_p && d_tl_spatial_mp) {
                            const size_t tbase = node_idx * 8;
                            atomicAdd(&d_tl_spatial_mp[tbase + 0], p_m * weight);
                            atomicAdd(&d_tl_spatial_mp[tbase + 1], sign_x * p_m * weight * v_apic_x);
                            atomicAdd(&d_tl_spatial_mp[tbase + 2], sign_y * p_m * weight * v_apic_y);
                            atomicAdd(&d_tl_spatial_mp[tbase + 3], sign_z * p_m * weight * v_apic_z);
                            atomicAdd(&d_tl_spatial_mp[tbase + 4], sign_x * f_stress_x);
                            atomicAdd(&d_tl_spatial_mp[tbase + 5], sign_y * f_stress_y);
                            atomicAdd(&d_tl_spatial_mp[tbase + 6], sign_z * f_stress_z);
                        }

                        atomicAdd(&node->pressure, p_m * weight * press);
                        atomicAdd(&node->temperature, p_m * weight * p_temp);
                        if (is_solid_mat && p_ep_bar > 0.0f) {
                            atomicAdd(&node->plastic_strain, p_m * weight * p_ep_bar);
                        }
                        if (p_dfgs_enabled && p_damage > 0.05f) {
                            dfgs_scatter_damage(d_dfgs, gv.dfgsSlotFromGridSlot(static_cast<long long>(node_idx)), p_m * weight, p_damage, px, py, pz, p_mat_id, i, j, k, d_dfgs_box);
                        }
                        if (is_solid_mat && t_star_p > 0.0f) {
                            atomicAdd(&node->t_star, p_m * weight * t_star_p);
                        }

                        long long mn_row = d_mat_m ? mpm_mat_row(d_mat_tag, num_materials, num_nodes_total, p_mat_id, node_idx) : -1;
                        if (d_mat_m && mn_row < 0 && d_mat_tag[node_idx] != p_mat_id) {
                            // Tag pass and scatter pass disagree: fail loudly on the host (never silently drop mass)
                            if (d_mat_counters) atomicAdd(&d_mat_counters[1], 1);
                        }
                        if (mn_row >= 0) {
                            size_t mn_idx = static_cast<size_t>(mn_row);
                            atomicAdd(&d_mat_m[mn_idx], p_m * weight);
                            atomicAdd(&d_mat_p[mn_idx * 3 + 0], sign_x * p_m * weight * v_apic_x);
                            atomicAdd(&d_mat_p[mn_idx * 3 + 1], sign_y * p_m * weight * v_apic_y);
                            atomicAdd(&d_mat_p[mn_idx * 3 + 2], sign_z * p_m * weight * v_apic_z);
                            atomicAdd(&d_mat_f[mn_idx * 3 + 0], sign_x * f_stress_x);
                            atomicAdd(&d_mat_f[mn_idx * 3 + 1], sign_y * f_stress_y);
                            atomicAdd(&d_mat_f[mn_idx * 3 + 2], sign_z * f_stress_z);
                            if (is_tl_p && d_mat_tl_mp) {
                                const size_t mbase = mn_idx * 8;
                                atomicAdd(&d_mat_tl_mp[mbase + 0], p_m * weight);
                                atomicAdd(&d_mat_tl_mp[mbase + 1], sign_x * p_m * weight * v_apic_x);
                                atomicAdd(&d_mat_tl_mp[mbase + 2], sign_y * p_m * weight * v_apic_y);
                                atomicAdd(&d_mat_tl_mp[mbase + 3], sign_z * p_m * weight * v_apic_z);
                                atomicAdd(&d_mat_tl_mp[mbase + 4], sign_x * f_stress_x);
                                atomicAdd(&d_mat_tl_mp[mbase + 5], sign_y * f_stress_y);
                                atomicAdd(&d_mat_tl_mp[mbase + 6], sign_z * f_stress_z);
                            }
                        }
                    }
                }
            }
        }
    } else if (eff_transfer_scheme == 4) {
        // Cubic B-Spline (5-node stencil [-2, 2] per axis / 125 nodes in 3D, C2 continuous)
        float D_inv_x_c = 3.0f / (dx * dx);
        float D_inv_y_c = 3.0f / (dy * dy);
        float D_inv_z_c = 3.0f / (dz * dz);
        float Sx_arr[5], dSx_arr[5], Sy_arr[5], dSy_arr[5], Sz_arr[5], dSz_arr[5];
        for (int offset = -2; offset <= 2; ++offset) {
            int idx = offset + 2;
            float nx_val = (static_cast<float>(base_i + offset) + 0.5f) * dx;
            Sx_arr[idx] = evalCubicBSpline_S_dev(px, nx_val, dx);
            dSx_arr[idx] = Sx_arr[idx] * D_inv_x_c * (nx_val - px);

            float ny_val = (static_cast<float>(base_j + offset) + 0.5f) * dy;
            Sy_arr[idx] = evalCubicBSpline_S_dev(py, ny_val, dy);
            dSy_arr[idx] = Sy_arr[idx] * D_inv_y_c * (ny_val - py);

            float nz_val = (static_cast<float>(base_k + offset) + 0.5f) * dz;
            Sz_arr[idx] = evalCubicBSpline_S_dev(pz, nz_val, dz);
            dSz_arr[idx] = Sz_arr[idx] * D_inv_z_c * (nz_val - pz);
        }

        for (int offset_i = -2; offset_i <= 2; ++offset_i) {
            int raw_i = base_i + offset_i;
            int i = raw_i;
            float sign_x = 1.0f;
            if (!resolve_ghost_node_3d(i, sign_x, nx, bc_x_min, bc_x_max)) continue;
            int i_idx = offset_i + 2;
            float Sx = Sx_arr[i_idx];
            if (fabsf(Sx) < s_cutoff) continue;
            float dSx = dSx_arr[i_idx];
            float node_x = (static_cast<float>(raw_i) + 0.5f) * dx;

            for (int offset_j = -2; offset_j <= 2; ++offset_j) {
                int raw_j = base_j + offset_j;
                int j = raw_j;
                float sign_y = 1.0f;
                if (!resolve_ghost_node_3d(j, sign_y, ny, bc_y_min, bc_y_max)) continue;
                int j_idx = offset_j + 2;
                float Sy = Sy_arr[j_idx];
                if (fabsf(Sy) < s_cutoff) continue;
                float dSy = dSy_arr[j_idx];
                float node_y = (static_cast<float>(raw_j) + 0.5f) * dy;

                for (int offset_k = -2; offset_k <= 2; ++offset_k) {
                    int raw_k = base_k + offset_k;
                    int k = raw_k;
                    float sign_z = 1.0f;
                    if (!resolve_ghost_node_3d(k, sign_z, nz, bc_z_min, bc_z_max)) continue;
                    int k_idx = offset_k + 2;
                    float Sz = Sz_arr[k_idx];
                    if (fabsf(Sz) < s_cutoff) continue;
                    float dSz = dSz_arr[k_idx];
                    float node_z = (static_cast<float>(raw_k) + 0.5f) * dz;

                    float weight = Sx * Sy * Sz;
                    if (weight < s_cutoff) continue;
                    float dN_dx = dSx * Sy * Sz;
                    float dN_dy = Sx * dSy * Sz;
                    float dN_dz = Sx * Sy * dSz;

                    size_t logical_idx = (static_cast<size_t>(i) * ny + j) * nz + k;
                    const long long slot_ll = (gv.nx > 0) ? gv.slotIndex(i, j, k) : static_cast<long long>(logical_idx);
                    if (slot_ll < 0) continue;
                    size_t node_idx = static_cast<size_t>(slot_ll);
                    if constexpr (P2G_MODE == MPM_P2G_TAG) {
                        if (mpm_tag_node_material(d_mat_tag, node_idx, p_mat_id) && d_active_nodes && d_num_active_nodes) {
                            int pos = atomicAdd(d_num_active_nodes, 1);
                            d_active_nodes[pos] = static_cast<uint64_t>(logical_idx);
                        }
                        continue;
                    }
                    if constexpr (P2G_MODE == MPM_P2G_DFGS_SPLIT) {
                        const long long dfgs_sl = d_dfgs ? gv.dfgsSlotFromGridSlot(static_cast<long long>(node_idx)) : -1;
                        if (dfgs_sl < 0 || d_dfgs[dfgs_sl].alpha_sep <= 0.0f) continue;
                        float dist_x = node_x - px;
                        float dist_y = node_y - py;
                        float dist_z = node_z - pz;
                        float v_apic_x = v_x + (B_00 * dist_x + B_01 * dist_y + B_02 * dist_z);
                        float v_apic_y = v_y + (B_10 * dist_x + B_11 * dist_y + B_12 * dist_z);
                        float v_apic_z = v_z + (B_20 * dist_x + B_21 * dist_y + B_22 * dist_z);
                        float f_stress_x = -p_V * (s_xx * dN_dx + s_xy * dN_dy + s_zx * dN_dz);
                        float f_stress_y = -p_V * (s_xy * dN_dx + s_yy * dN_dy + s_yz * dN_dz);
                        float f_stress_z = -p_V * (s_zx * dN_dx + s_yz * dN_dy + s_zz * dN_dz);
                        dfgs_scatter_split_node(d_dfgs, dfgs_sl, node_idx, px, py, pz,
                            p_m * weight,
                            sign_x * p_m * weight * v_apic_x, sign_y * p_m * weight * v_apic_y, sign_z * p_m * weight * v_apic_z,
                            sign_x * f_stress_x, sign_y * f_stress_y, sign_z * f_stress_z,
                            p_mat_id, d_mat_tag, num_materials);
                        continue;
                    }
                    long long mn_row = d_mat_m ? mpm_mat_row(d_mat_tag, num_materials, num_nodes_total, p_mat_id, node_idx) : -1;
                    if (d_mat_m && d_mat_tag) {
                        int tag = d_mat_tag[node_idx];
                        if (tag == MPM_MAT_TAG_EMPTY || (mn_row < 0 && tag != p_mat_id)) {
                            if (weight < 1.0e-5f) continue;
                            if (d_mat_counters) atomicAdd(&d_mat_counters[1], 1);
                            continue;
                        }
                    }

                    MPMGridNode3D* node = &grid[node_idx];

                    float old_m = atomicAdd(&node->m, p_m * weight);
                    atomicAdd(&node->w_sum, weight);
                    if (is_solid_mat) atomicAdd(&node->m_solid, p_m * weight);
                    if (p_v_solid > 0.0f) atomicAdd(&node->v_solid, p_v_solid * weight);
                    if (is_energetic) {
                        atomicAdd(&node->m_energetic, p_m * weight);
                        atomicAdd(&node->m_reacted, p_m * weight * p_lambda);
                        atomicAdd(&node->v_energetic, p_V * weight);
                        atomicAdd(&node->v_reacted, p_V * weight * p_lambda);
                    }
                    if (old_m == 0.0f && d_active_nodes && d_num_active_nodes) {
                        int pos = atomicAdd(d_num_active_nodes, 1);
                        d_active_nodes[pos] = static_cast<uint64_t>(logical_idx);
                    }

                    float dist_x = node_x - px;
                    float dist_y = node_y - py;
                    float dist_z = node_z - pz;

                    float w_apic = 1.0f;
                    float v_apic_x = v_x + w_apic * (B_00 * dist_x + B_01 * dist_y + B_02 * dist_z);
                    float v_apic_y = v_y + w_apic * (B_10 * dist_x + B_11 * dist_y + B_12 * dist_z);
                    float v_apic_z = v_z + w_apic * (B_20 * dist_x + B_21 * dist_y + B_22 * dist_z);

                    atomicAdd(&node->p[0], sign_x * p_m * weight * v_apic_x);
                    atomicAdd(&node->p[1], sign_y * p_m * weight * v_apic_y);
                    atomicAdd(&node->p[2], sign_z * p_m * weight * v_apic_z);
                    atomicAdd(&node->ke_p2g_raw, 0.5f * p_m * weight * (v_apic_x * v_apic_x + v_apic_y * v_apic_y + v_apic_z * v_apic_z));

                    float f_stress_x = -p_V * (s_xx * dN_dx + s_xy * dN_dy + s_zx * dN_dz);
                    float f_stress_y = -p_V * (s_xy * dN_dx + s_yy * dN_dy + s_yz * dN_dz);
                    float f_stress_z = -p_V * (s_zx * dN_dx + s_yz * dN_dy + s_zz * dN_dz);

                    atomicAdd(&node->f_int[0], sign_x * f_stress_x);
                    atomicAdd(&node->f_int[1], sign_y * f_stress_y);
                    atomicAdd(&node->f_int[2], sign_z * f_stress_z);

                    if (is_tl_p && d_tl_spatial_mp) {
                        const size_t tbase = node_idx * 8;
                        atomicAdd(&d_tl_spatial_mp[tbase + 0], p_m * weight);
                        atomicAdd(&d_tl_spatial_mp[tbase + 1], sign_x * p_m * weight * v_apic_x);
                        atomicAdd(&d_tl_spatial_mp[tbase + 2], sign_y * p_m * weight * v_apic_y);
                        atomicAdd(&d_tl_spatial_mp[tbase + 3], sign_z * p_m * weight * v_apic_z);
                        atomicAdd(&d_tl_spatial_mp[tbase + 4], sign_x * f_stress_x);
                        atomicAdd(&d_tl_spatial_mp[tbase + 5], sign_y * f_stress_y);
                        atomicAdd(&d_tl_spatial_mp[tbase + 6], sign_z * f_stress_z);
                    }

                    atomicAdd(&node->pressure, p_m * weight * press);
                    atomicAdd(&node->temperature, p_m * weight * p_temp);
                    if (is_solid_mat && p_ep_bar > 0.0f) {
                        atomicAdd(&node->plastic_strain, p_m * weight * p_ep_bar);
                    }
                    if (p_dfgs_enabled && p_damage > 0.05f) {
                        dfgs_scatter_damage(d_dfgs, gv.dfgsSlotFromGridSlot(static_cast<long long>(node_idx)), p_m * weight, p_damage, px, py, pz, p_mat_id, i, j, k, d_dfgs_box);
                    }
                    if (is_solid_mat && t_star_p > 0.0f) {
                        atomicAdd(&node->t_star, p_m * weight * t_star_p);
                    }

                    if (mn_row >= 0) {
                        size_t mn_idx = static_cast<size_t>(mn_row);
                        atomicAdd(&d_mat_m[mn_idx], p_m * weight);
                        atomicAdd(&d_mat_p[mn_idx * 3 + 0], sign_x * p_m * weight * v_apic_x);
                        atomicAdd(&d_mat_p[mn_idx * 3 + 1], sign_y * p_m * weight * v_apic_y);
                        atomicAdd(&d_mat_p[mn_idx * 3 + 2], sign_z * p_m * weight * v_apic_z);
                        atomicAdd(&d_mat_f[mn_idx * 3 + 0], sign_x * f_stress_x);
                        atomicAdd(&d_mat_f[mn_idx * 3 + 1], sign_y * f_stress_y);
                        atomicAdd(&d_mat_f[mn_idx * 3 + 2], sign_z * f_stress_z);
                        if (is_tl_p && d_mat_tl_mp) {
                            const size_t mbase = mn_idx * 8;
                            atomicAdd(&d_mat_tl_mp[mbase + 0], p_m * weight);
                            atomicAdd(&d_mat_tl_mp[mbase + 1], sign_x * p_m * weight * v_apic_x);
                            atomicAdd(&d_mat_tl_mp[mbase + 2], sign_y * p_m * weight * v_apic_y);
                            atomicAdd(&d_mat_tl_mp[mbase + 3], sign_z * p_m * weight * v_apic_z);
                            atomicAdd(&d_mat_tl_mp[mbase + 4], sign_x * f_stress_x);
                            atomicAdd(&d_mat_tl_mp[mbase + 5], sign_y * f_stress_y);
                            atomicAdd(&d_mat_tl_mp[mbase + 6], sign_z * f_stress_z);
                        }
                    }
                }
            }
        }
    } else {
        float Sx_arr[4], dSx_arr[4], Sy_arr[4], dSy_arr[4], Sz_arr[4], dSz_arr[4];
        if (eff_transfer_scheme == 1) {
            #pragma unroll
            for (int offset = -1; offset <= 2; ++offset) {
                int idx = offset + 1;
                float nx_val = (static_cast<float>(base_i + offset) + 0.5f) * dx;
                Sx_arr[idx] = evalGIMP_S_dev(px, nx_val, dx, lp_x);
                dSx_arr[idx] = evalGIMP_dS_dev(px, nx_val, dx, lp_x);

                float ny_val = (static_cast<float>(base_j + offset) + 0.5f) * dy;
                Sy_arr[idx] = evalGIMP_S_dev(py, ny_val, dy, lp_y);
                dSy_arr[idx] = evalGIMP_dS_dev(py, ny_val, dy, lp_y);

                float nz_val = (static_cast<float>(base_k + offset) + 0.5f) * dz;
                Sz_arr[idx] = evalGIMP_S_dev(pz, nz_val, dz, lp_z);
                dSz_arr[idx] = evalGIMP_dS_dev(pz, nz_val, dz, lp_z);
            }
        } else if (eff_transfer_scheme == 2) {
            float D_inv_x_b = 4.0f / (dx * dx);
            float D_inv_y_b = 4.0f / (dy * dy);
            float D_inv_z_b = 4.0f / (dz * dz);
            #pragma unroll
            for (int offset = -1; offset <= 2; ++offset) {
                int idx = offset + 1;
                float nx_val = (static_cast<float>(base_i + offset) + 0.5f) * dx;
                Sx_arr[idx] = evalBSpline_S_dev(px, nx_val, dx);
                dSx_arr[idx] = Sx_arr[idx] * D_inv_x_b * (nx_val - px);

                float ny_val = (static_cast<float>(base_j + offset) + 0.5f) * dy;
                Sy_arr[idx] = evalBSpline_S_dev(py, ny_val, dy);
                dSy_arr[idx] = Sy_arr[idx] * D_inv_y_b * (ny_val - py);

                float nz_val = (static_cast<float>(base_k + offset) + 0.5f) * dz;
                Sz_arr[idx] = evalBSpline_S_dev(pz, nz_val, dz);
                dSz_arr[idx] = Sz_arr[idx] * D_inv_z_b * (nz_val - pz);
            }
        } else {
            #pragma unroll
            for (int offset = -1; offset <= 2; ++offset) {
                int idx = offset + 1;
                float nx_val = (static_cast<float>(base_i + offset) + 0.5f) * dx;
                Sx_arr[idx] = evalLinear_S_dev(px, nx_val, dx);
                dSx_arr[idx] = evalLinear_dS_dev(px, nx_val, dx);

                float ny_val = (static_cast<float>(base_j + offset) + 0.5f) * dy;
                Sy_arr[idx] = evalLinear_S_dev(py, ny_val, dy);
                dSy_arr[idx] = evalLinear_dS_dev(py, ny_val, dy);

                float nz_val = (static_cast<float>(base_k + offset) + 0.5f) * dz;
                Sz_arr[idx] = evalLinear_S_dev(pz, nz_val, dz);
                dSz_arr[idx] = evalLinear_dS_dev(pz, nz_val, dz);
            }
        }

        const bool is_standard_p2g = (eff_transfer_scheme == 0);
        for (int offset_i = -1; offset_i <= 2; ++offset_i) {
            int raw_i = base_i + offset_i;
            int i = raw_i;
            float sign_x = 1.0f;
            if (!resolve_ghost_node_3d(i, sign_x, nx, bc_x_min, bc_x_max)) continue;
            int i_idx = offset_i + 1;
            float Sx = Sx_arr[i_idx];
            if (fabsf(Sx) < s_cutoff) continue;
            float dSx = dSx_arr[i_idx];
            float node_x = (static_cast<float>(raw_i) + 0.5f) * dx;

            for (int offset_j = -1; offset_j <= 2; ++offset_j) {
                int raw_j = base_j + offset_j;
                int j = raw_j;
                float sign_y = 1.0f;
                if (!resolve_ghost_node_3d(j, sign_y, ny, bc_y_min, bc_y_max)) continue;
                int j_idx = offset_j + 1;
                float Sy = Sy_arr[j_idx];
                if (fabsf(Sy) < s_cutoff) continue;
                float dSy = dSy_arr[j_idx];
                float node_y = (static_cast<float>(raw_j) + 0.5f) * dy;

                for (int offset_k = -1; offset_k <= 2; ++offset_k) {
                    int raw_k = base_k + offset_k;
                    int k = raw_k;
                    float sign_z = 1.0f;
                    if (!resolve_ghost_node_3d(k, sign_z, nz, bc_z_min, bc_z_max)) continue;
                    int k_idx = offset_k + 1;
                    float Sz = Sz_arr[k_idx];
                    if (fabsf(Sz) < s_cutoff) continue;
                    float dSz = dSz_arr[k_idx];
                    float node_z = (static_cast<float>(raw_k) + 0.5f) * dz;

                    float weight = Sx * Sy * Sz;
                    if (!is_standard_p2g && weight < s_cutoff) continue;
                    if (is_standard_p2g && weight <= 0.0f) continue;
                    size_t logical_idx = (static_cast<size_t>(i) * ny + j) * nz + k;
                    const long long slot_ll = (gv.nx > 0) ? gv.slotIndex(i, j, k) : static_cast<long long>(logical_idx);
                    if (slot_ll < 0) continue;
                    size_t node_idx = static_cast<size_t>(slot_ll);
                    float dN_dx = dSx * Sy * Sz;
                    float dN_dy = Sx * dSy * Sz;
                    float dN_dz = Sx * Sy * dSz;
                    if constexpr (P2G_MODE == MPM_P2G_TAG) {
                        if (mpm_tag_node_material(d_mat_tag, node_idx, p_mat_id) && d_active_nodes && d_num_active_nodes) {
                            int pos = atomicAdd(d_num_active_nodes, 1);
                            d_active_nodes[pos] = static_cast<uint64_t>(logical_idx);
                        }
                        continue;
                    }
                    if constexpr (P2G_MODE == MPM_P2G_DFGS_SPLIT) {
                        const long long dfgs_sl = d_dfgs ? gv.dfgsSlotFromGridSlot(static_cast<long long>(node_idx)) : -1;
                        if (dfgs_sl < 0 || d_dfgs[dfgs_sl].alpha_sep <= 0.0f) continue;
                        float dist_x = node_x - px;
                        float dist_y = node_y - py;
                        float dist_z = node_z - pz;
                        float v_apic_x = v_x + (B_00 * dist_x + B_01 * dist_y + B_02 * dist_z);
                        float v_apic_y = v_y + (B_10 * dist_x + B_11 * dist_y + B_12 * dist_z);
                        float v_apic_z = v_z + (B_20 * dist_x + B_21 * dist_y + B_22 * dist_z);
                        float f_stress_x = -p_V * (s_xx * dN_dx + s_xy * dN_dy + s_zx * dN_dz);
                        float f_stress_y = -p_V * (s_xy * dN_dx + s_yy * dN_dy + s_yz * dN_dz);
                        float f_stress_z = -p_V * (s_zx * dN_dx + s_yz * dN_dy + s_zz * dN_dz);
                        dfgs_scatter_split_node(d_dfgs, dfgs_sl, node_idx, px, py, pz,
                            p_m * weight,
                            sign_x * p_m * weight * v_apic_x, sign_y * p_m * weight * v_apic_y, sign_z * p_m * weight * v_apic_z,
                            sign_x * f_stress_x, sign_y * f_stress_y, sign_z * f_stress_z,
                            p_mat_id, d_mat_tag, num_materials);
                        continue;
                    }

                    long long mn_row = d_mat_m ? mpm_mat_row(d_mat_tag, num_materials, num_nodes_total, p_mat_id, node_idx) : -1;
                    if (d_mat_m && d_mat_tag) {
                        int tag = d_mat_tag[node_idx];
                        if (tag == MPM_MAT_TAG_EMPTY || (mn_row < 0 && tag != p_mat_id)) {
                            if (!is_standard_p2g && weight < 1.0e-5f) continue;
                            if (d_mat_counters) atomicAdd(&d_mat_counters[1], 1);
                            continue;
                        }
                    }

                    MPMGridNode3D* node = &grid[node_idx];

                    float old_m = atomicAdd(&node->m, p_m * weight);
                    atomicAdd(&node->w_sum, weight);
                    if (is_solid_mat) atomicAdd(&node->m_solid, p_m * weight);
                    if (p_v_solid > 0.0f) atomicAdd(&node->v_solid, p_v_solid * weight);
                    if (is_energetic) {
                        atomicAdd(&node->m_energetic, p_m * weight);
                        atomicAdd(&node->m_reacted, p_m * weight * p_lambda);
                        atomicAdd(&node->v_energetic, p_V * weight);
                        atomicAdd(&node->v_reacted, p_V * weight * p_lambda);
                    }
                    if (old_m == 0.0f && d_active_nodes && d_num_active_nodes) {
                        int pos = atomicAdd(d_num_active_nodes, 1);
                        d_active_nodes[pos] = static_cast<uint64_t>(logical_idx);
                    }

                    float dist_x = node_x - px;
                    float dist_y = node_y - py;
                    float dist_z = node_z - pz;

                    float w_apic = 1.0f;
                    float v_apic_x = v_x + w_apic * (B_00 * dist_x + B_01 * dist_y + B_02 * dist_z);
                    float v_apic_y = v_y + w_apic * (B_10 * dist_x + B_11 * dist_y + B_12 * dist_z);
                    float v_apic_z = v_z + w_apic * (B_20 * dist_x + B_21 * dist_y + B_22 * dist_z);

                    atomicAdd(&node->p[0], sign_x * p_m * weight * v_apic_x);
                    atomicAdd(&node->p[1], sign_y * p_m * weight * v_apic_y);
                    atomicAdd(&node->p[2], sign_z * p_m * weight * v_apic_z);
                    atomicAdd(&node->ke_p2g_raw, 0.5f * p_m * weight * (v_apic_x * v_apic_x + v_apic_y * v_apic_y + v_apic_z * v_apic_z));

                    float f_stress_x = -p_V * (s_xx * dN_dx + s_xy * dN_dy + s_zx * dN_dz);
                    float f_stress_y = -p_V * (s_xy * dN_dx + s_yy * dN_dy + s_yz * dN_dz);
                    float f_stress_z = -p_V * (s_zx * dN_dx + s_yz * dN_dy + s_zz * dN_dz);

                    atomicAdd(&node->f_int[0], sign_x * f_stress_x);
                    atomicAdd(&node->f_int[1], sign_y * f_stress_y);
                    atomicAdd(&node->f_int[2], sign_z * f_stress_z);

                    if (is_tl_p && d_tl_spatial_mp) {
                        const size_t tbase = node_idx * 8;
                        atomicAdd(&d_tl_spatial_mp[tbase + 0], p_m * weight);
                        atomicAdd(&d_tl_spatial_mp[tbase + 1], sign_x * p_m * weight * v_apic_x);
                        atomicAdd(&d_tl_spatial_mp[tbase + 2], sign_y * p_m * weight * v_apic_y);
                        atomicAdd(&d_tl_spatial_mp[tbase + 3], sign_z * p_m * weight * v_apic_z);
                        atomicAdd(&d_tl_spatial_mp[tbase + 4], sign_x * f_stress_x);
                        atomicAdd(&d_tl_spatial_mp[tbase + 5], sign_y * f_stress_y);
                        atomicAdd(&d_tl_spatial_mp[tbase + 6], sign_z * f_stress_z);
                    }

                    atomicAdd(&node->pressure, p_m * weight * press);
                    atomicAdd(&node->temperature, p_m * weight * p_temp);
                    if (is_solid_mat && p_ep_bar > 0.0f) {
                        atomicAdd(&node->plastic_strain, p_m * weight * p_ep_bar);
                    }
                    if (p_dfgs_enabled && p_damage > 0.05f) {
                        dfgs_scatter_damage(d_dfgs, gv.dfgsSlotFromGridSlot(static_cast<long long>(node_idx)), p_m * weight, p_damage, px, py, pz, p_mat_id, i, j, k, d_dfgs_box);
                    }
                    if (is_solid_mat && t_star_p > 0.0f) {
                        atomicAdd(&node->t_star, p_m * weight * t_star_p);
                    }

                    if (mn_row >= 0) {
                        size_t mn_idx = static_cast<size_t>(mn_row);
                        atomicAdd(&d_mat_m[mn_idx], p_m * weight);
                        atomicAdd(&d_mat_p[mn_idx * 3 + 0], sign_x * p_m * weight * v_apic_x);
                        atomicAdd(&d_mat_p[mn_idx * 3 + 1], sign_y * p_m * weight * v_apic_y);
                        atomicAdd(&d_mat_p[mn_idx * 3 + 2], sign_z * p_m * weight * v_apic_z);
                        atomicAdd(&d_mat_f[mn_idx * 3 + 0], sign_x * f_stress_x);
                        atomicAdd(&d_mat_f[mn_idx * 3 + 1], sign_y * f_stress_y);
                        atomicAdd(&d_mat_f[mn_idx * 3 + 2], sign_z * f_stress_z);
                        if (is_tl_p && d_mat_tl_mp) {
                            const size_t mbase = mn_idx * 8;
                            atomicAdd(&d_mat_tl_mp[mbase + 0], p_m * weight);
                            atomicAdd(&d_mat_tl_mp[mbase + 1], sign_x * p_m * weight * v_apic_x);
                            atomicAdd(&d_mat_tl_mp[mbase + 2], sign_y * p_m * weight * v_apic_y);
                            atomicAdd(&d_mat_tl_mp[mbase + 3], sign_z * p_m * weight * v_apic_z);
                            atomicAdd(&d_mat_tl_mp[mbase + 4], sign_x * f_stress_x);
                            atomicAdd(&d_mat_tl_mp[mbase + 5], sign_y * f_stress_y);
                            atomicAdd(&d_mat_tl_mp[mbase + 6], sign_z * f_stress_z);
                        }
                    }
                }
            }
        }
    }
}

// 2. Grid Kinematics Kernel
__global__ void kernel_grid_update_3d(MPMGridNode3D* grid, int num_nodes, int nx, int ny, int nz,
                                     float dt, float avg_p_mass,
                                     int bc_x_min, int bc_x_max,
                                     int bc_y_min, int bc_y_max,
                                     int bc_z_min, int bc_z_max,
                                     const uint64_t* active_nodes, int num_active,
                                     float dx = 0.0f, float dy = 0.0f, float dz = 0.0f,
                                     float lysmer_rho = 2000.0f, float lysmer_cp = 2000.0f, float lysmer_cs = 1000.0f,
                                     float lysmer_n_rel = 1.0f, float lysmer_s_rel = 1.0f,
                                     MPMGridView3D gv = {}) {
    size_t logical_idx;
    if (active_nodes && num_active > 0) {
        int t_idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (t_idx >= num_active) return;
        logical_idx = static_cast<size_t>(active_nodes[t_idx]);
    } else {
        logical_idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        size_t total_logical = (gv.nx > 0) ? (static_cast<size_t>(gv.nx) * gv.ny * gv.nz) : static_cast<size_t>(num_nodes);
        if (logical_idx >= total_logical) return;
    }

    const long long slot_ll = (gv.nx > 0) ? gv.slotIndexFromLogical(logical_idx) : static_cast<long long>(logical_idx);
    if (slot_ll < 0) return;

    MPMGridNode3D& node = grid[slot_ll];
    if (node.m <= 1.0e-20f) return;

    float ke_res = 0.5f * (node.p[0] * node.p[0] + node.p[1] * node.p[1] + node.p[2] * node.p[2]) / node.m;
    node.ke_p2g_raw = fmaxf(0.0f, node.ke_p2g_raw - ke_res) / node.m;

    node.plastic_strain = (node.m_solid > 1.0e-20f) ? (node.plastic_strain / node.m_solid) : 0.0f;
    node.t_star = (node.m_solid > 1.0e-20f) ? (node.t_star / node.m_solid) : 0.0f;
    node.pressure /= node.m;
    node.temperature /= node.m;
    node.dT_cond = 0.0f;
    node.q_fric = 0.0f;

    // Dimensionless, scale-invariant asymptotic regularization (Directive 19):
    // Evaluates local particle reference mass m_p_local = node.m / node.w_sum so that
    // node.m / (1e-8 * m_p_local) = node.w_sum / 1e-8 is 100% invariant to particle mass and model scale.
    float m_ref = (node.w_sum > 1.0e-20f) ? (node.m / node.w_sum) : fmaxf(avg_p_mass, 1.0e-12f);
    float m_tol = 1.0e-8f * m_ref;
    float reg = (node.m * node.m) / (node.m * node.m + m_tol * m_tol);

    node.p[0] += dt * (node.f_ext[0] + reg * node.f_int[0]);
    node.p[1] += dt * (node.f_ext[1] + reg * node.f_int[1]);
    node.p[2] += dt * (node.f_ext[2] + reg * node.f_int[2]);

    // Unpack 3D indices from logical index (64-bit safe for >4B-cell domains)
    const size_t nyz = static_cast<size_t>(ny) * static_cast<size_t>(nz);
    int i = static_cast<int>(logical_idx / nyz);
    size_t rem = logical_idx - static_cast<size_t>(i) * nyz;
    int j = static_cast<int>(rem / static_cast<size_t>(nz));
    int k = static_cast<int>(rem - static_cast<size_t>(j) * static_cast<size_t>(nz));

    if ((i == 0 && bc_x_min == 0) || (i == nx - 1 && bc_x_max == 0)) { node.p[0] = 0.0f; node.p[1] = 0.0f; node.p[2] = 0.0f; }
    else if ((i == 0 && bc_x_min == 4) || (i == nx - 1 && bc_x_max == 4)) {
        float A_trib = dy * dz;
        float C_n = A_trib * lysmer_rho * lysmer_cp * lysmer_n_rel;
        float C_s = A_trib * lysmer_rho * lysmer_cs * lysmer_s_rel;
        node.p[0] *= expf(- (C_n / node.m) * dt);
        node.p[1] *= expf(- (C_s / node.m) * dt);
        node.p[2] *= expf(- (C_s / node.m) * dt);
    }

    if ((j == 0 && bc_y_min == 0) || (j == ny - 1 && bc_y_max == 0)) { node.p[0] = 0.0f; node.p[1] = 0.0f; node.p[2] = 0.0f; }
    else if ((j == 0 && bc_y_min == 4) || (j == ny - 1 && bc_y_max == 4)) {
        float A_trib = dx * dz;
        float C_n = A_trib * lysmer_rho * lysmer_cp * lysmer_n_rel;
        float C_s = A_trib * lysmer_rho * lysmer_cs * lysmer_s_rel;
        node.p[1] *= expf(- (C_n / node.m) * dt);
        node.p[0] *= expf(- (C_s / node.m) * dt);
        node.p[2] *= expf(- (C_s / node.m) * dt);
    }

    if ((k == 0 && bc_z_min == 0) || (k == nz - 1 && bc_z_max == 0)) { node.p[0] = 0.0f; node.p[1] = 0.0f; node.p[2] = 0.0f; }
    else if ((k == 0 && bc_z_min == 4) || (k == nz - 1 && bc_z_max == 4)) {
        float A_trib = dx * dy;
        float C_n = A_trib * lysmer_rho * lysmer_cp * lysmer_n_rel;
        float C_s = A_trib * lysmer_rho * lysmer_cs * lysmer_s_rel;
        node.p[2] *= expf(- (C_n / node.m) * dt);
        node.p[0] *= expf(- (C_s / node.m) * dt);
        node.p[1] *= expf(- (C_s / node.m) * dt);
    }
}

// ===========================================================================
// Opt-in MPM Stencil, Fallback & Energy Ledger Diagnostics (BLAST_MPM_DIAG=1)
// Zero-allocation / zero-overhead when BLAST_MPM_DIAG is unset.
// ===========================================================================
constexpr int MPM_DIAG_MAX_OBJS = 8;
constexpr int MPM_DIAG_CUM_STRIDE = 10;
constexpr int MPM_DIAG_CUM_TOTAL = MPM_DIAG_MAX_OBJS * MPM_DIAG_CUM_STRIDE; // 80
constexpr int MPM_DIAG_STEP_STRIDE = 18;
constexpr int MPM_DIAG_CONTACT_OFFSET = MPM_DIAG_MAX_OBJS * MPM_DIAG_STEP_STRIDE; // 144
constexpr int MPM_DIAG_CONTACT_SLOTS = 16;
constexpr int MPM_DIAG_STEP_TOTAL = MPM_DIAG_CONTACT_OFFSET + MPM_DIAG_CONTACT_SLOTS; // 160
constexpr int MPM_DIAG_OBJ_ECUM_BASE = 24;
constexpr int MPM_DIAG_OBJ_ECUM_STRIDE = 10;
constexpr int MPM_DIAG_CORE_PARTNER_BASE = MPM_DIAG_OBJ_ECUM_BASE + MPM_DIAG_MAX_OBJS * MPM_DIAG_OBJ_ECUM_STRIDE; // 104
constexpr int MPM_DIAG_WBARD_BASE = MPM_DIAG_CORE_PARTNER_BASE + 16; // 120: [120]=W_mid_bard, [121..128]=obj W_mid_bard, [129]=-dt*f*(v_corr-v_star), [130]=-0.5*dt*f*(v_star-v_0)
constexpr int MPM_DIAG_ENERGY_CUM_TOTAL = MPM_DIAG_WBARD_BASE + 11; // 131
constexpr int MPM_DIAG_KIN_STRIDE = 9;
constexpr int MPM_DIAG_KIN_TOTAL = MPM_DIAG_MAX_OBJS * MPM_DIAG_KIN_STRIDE; // 72

__device__ __forceinline__ void mpm_diag_warp_add_double(double* buf, int slot, double val) {
    unsigned int active = __activemask();
    if (active == 0xffffffffu) {
        val += __shfl_down_sync(0xffffffffu, val, 16);
        val += __shfl_down_sync(0xffffffffu, val, 8);
        val += __shfl_down_sync(0xffffffffu, val, 4);
        val += __shfl_down_sync(0xffffffffu, val, 2);
        val += __shfl_down_sync(0xffffffffu, val, 1);
        if ((threadIdx.x & 31) == 0 && val != 0.0) {
            atomicAdd(&buf[slot], val);
        }
    } else if (val != 0.0) {
        atomicAdd(&buf[slot], val);
    }
}

__device__ __forceinline__ void mpm_diag_warp_add_double_obj(double* buf, int oid, int subslot, double val) {
    if (val == 0.0) return;
    unsigned int active = __activemask();
    if (active == 0xffffffffu) {
        int first_oid = __shfl_sync(0xffffffffu, oid, 0);
        if (__ballot_sync(0xffffffffu, oid == first_oid) == 0xffffffffu) {
            val += __shfl_down_sync(0xffffffffu, val, 16);
            val += __shfl_down_sync(0xffffffffu, val, 8);
            val += __shfl_down_sync(0xffffffffu, val, 4);
            val += __shfl_down_sync(0xffffffffu, val, 2);
            val += __shfl_down_sync(0xffffffffu, val, 1);
            if ((threadIdx.x & 31) == 0 && val != 0.0) {
                atomicAdd(&buf[MPM_DIAG_OBJ_ECUM_BASE + first_oid * MPM_DIAG_OBJ_ECUM_STRIDE + subslot], val);
            }
            return;
        }
    }
    atomicAdd(&buf[MPM_DIAG_OBJ_ECUM_BASE + oid * MPM_DIAG_OBJ_ECUM_STRIDE + subslot], val);
}

__device__ __noinline__ void mpm_diag_warp_add_global(unsigned long long* buf, int slot, bool pred) {
    unsigned int active = __activemask();
    unsigned int m = __ballot_sync(active, pred);
    if (m == 0u) return;
    int leader = __ffs(m) - 1;
    if ((threadIdx.x & 31) == leader) {
        atomicAdd(&buf[slot], static_cast<unsigned long long>(__popc(m)));
    }
}

__device__ __noinline__ void mpm_diag_warp_add_obj(unsigned long long* buf, int stride, int oid, int slot, bool pred) {
    unsigned int active = __activemask();
    unsigned int m = __ballot_sync(active, pred);
    if (m == 0u) return;
    int first_lane = __ffs(active) - 1;
    int first_oid = __shfl_sync(active, oid, first_lane);
    unsigned int same_oid = __ballot_sync(active, oid == first_oid);
    if (same_oid == active) {
        int leader = __ffs(m) - 1;
        if ((threadIdx.x & 31) == leader) {
            atomicAdd(&buf[first_oid * stride + slot], static_cast<unsigned long long>(__popc(m)));
        }
    } else if (pred) {
        atomicAdd(&buf[oid * stride + slot], 1ULL);
    }
}

__device__ __noinline__ void mpm_diag_record_g2p(
    unsigned long long* d_cum, unsigned long long* d_step,
    int raw_obj_id, uint32_t mask)
{
    int oid = (raw_obj_id >= 0 && raw_obj_id < MPM_DIAG_MAX_OBJS) ? raw_obj_id : 0;
    if (d_cum != nullptr) {
        // Cumulative step-integrated fallback counters (bits 4..5, 8..14, 17)
        if ((mask & 0x00027F30u) != 0u) {
            mpm_diag_warp_add_obj(d_cum, MPM_DIAG_CUM_STRIDE, oid, 0, (mask & (1u << 4)) != 0u);  // any_missing_node
            mpm_diag_warp_add_obj(d_cum, MPM_DIAG_CUM_STRIDE, oid, 1, (mask & (1u << 5)) != 0u);  // truncated_open_bc
            mpm_diag_warp_add_obj(d_cum, MPM_DIAG_CUM_STRIDE, oid, 2, (mask & (1u << 8)) != 0u);  // bdy_fit_well_cond
            mpm_diag_warp_add_obj(d_cum, MPM_DIAG_CUM_STRIDE, oid, 3, (mask & (1u << 9)) != 0u);  // bdy_fit_well_cond_contact
            mpm_diag_warp_add_obj(d_cum, MPM_DIAG_CUM_STRIDE, oid, 4, (mask & (1u << 10)) != 0u); // bdy_fit_ill_cond_all
            mpm_diag_warp_add_obj(d_cum, MPM_DIAG_CUM_STRIDE, oid, 5, (mask & (1u << 11)) != 0u); // bdy_fit_ill_cond_intact
            mpm_diag_warp_add_obj(d_cum, MPM_DIAG_CUM_STRIDE, oid, 6, (mask & (1u << 12)) != 0u); // bdy_fit_ill_cond_contact
            mpm_diag_warp_add_obj(d_cum, MPM_DIAG_CUM_STRIDE, oid, 7, (mask & (1u << 13)) != 0u); // interior_gimp_ill_cond
            mpm_diag_warp_add_obj(d_cum, MPM_DIAG_CUM_STRIDE, oid, 8, (mask & (1u << 14)) != 0u); // bspline_mass_override
            mpm_diag_warp_add_obj(d_cum, MPM_DIAG_CUM_STRIDE, oid, 9, (mask & (1u << 17)) != 0u); // clamp_hit
        }
    }
    if (d_step != nullptr) {
        for (int b = 0; b < MPM_DIAG_STEP_STRIDE; ++b) {
            mpm_diag_warp_add_obj(d_step, MPM_DIAG_STEP_STRIDE, oid, b, (mask & (1u << b)) != 0u);
        }
    }
}

__global__ void kernel_mpm_diag_kinematics_3d(
    MPMParticle3DSoA soa, int num_particles, double* d_kin,
    float xmin, float ymin, float zmin, float dx, float dy, float dz,
    int default_scheme, int velocity_scheme, const MaterialTable3D* d_mat_tables)
{
    __shared__ double s_kin[MPM_DIAG_KIN_TOTAL];
    for (int i = threadIdx.x; i < MPM_DIAG_KIN_TOTAL; i += blockDim.x) {
        s_kin[i] = 0.0;
    }
    __syncthreads();

    int p_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (p_idx < num_particles && (!soa.state || soa.state[p_idx] != 2) && soa.m[p_idx] > 0.0f) {
        int raw_oid = soa.object_id ? soa.object_id[p_idx] : 0;
        int oid = (raw_oid >= 0 && raw_oid < MPM_DIAG_MAX_OBJS) ? raw_oid : 0;
        double m = static_cast<double>(soa.m[p_idx]);
        double vx = static_cast<double>(soa.v[0][p_idx]);
        double vy = static_cast<double>(soa.v[1][p_idx]);
        double vz = static_cast<double>(soa.v[2][p_idx]);
        double ke_x = 0.5 * m * vx * vx;
        double ke = ke_x + 0.5 * m * (vy * vy + vz * vz);
        double ie = soa.e_int ? (m * static_cast<double>(soa.e_int[p_idx])) : 0.0;
        double ep = soa.ep_bar ? static_cast<double>(soa.ep_bar[p_idx]) : 0.0;
        bool failed = (soa.has_failed && soa.has_failed[p_idx] != 0) || (soa.damage && soa.damage[p_idx] >= 0.99f);

        double kea = 0.0;
        if (velocity_scheme == 0 && soa.B[0][0] != nullptr && dx > 0.0f && dy > 0.0f && dz > 0.0f) {
            int eff_scheme = (d_mat_tables && d_mat_tables[raw_oid].transfer_scheme >= 0)
                           ? d_mat_tables[raw_oid].transfer_scheme : default_scheme;
            float px = soa.x[0][p_idx] - xmin;
            float py = soa.x[1][p_idx] - ymin;
            float pz = soa.x[2][p_idx] - zmin;
            int bi = static_cast<int>(floorf(px / dx));
            int bj = static_cast<int>(floorf(py / dy));
            int bk = static_cast<int>(floorf(pz / dz));
            double mxx = 0.0, myy = 0.0, mzz = 0.0;
            if (eff_scheme == 0 || eff_scheme == 1 || eff_scheme == 2) {
                float lpx = soa.lp[0] ? soa.lp[0][p_idx] : (0.25f * dx);
                float lpy = soa.lp[1] ? soa.lp[1][p_idx] : (0.25f * dy);
                float lpz = soa.lp[2] ? soa.lp[2][p_idx] : (0.25f * dz);
                for (int off = -1; off <= 2; ++off) {
                    float nx_v = (static_cast<float>(bi + off) + 0.5f) * dx;
                    float ny_v = (static_cast<float>(bj + off) + 0.5f) * dy;
                    float nz_v = (static_cast<float>(bk + off) + 0.5f) * dz;
                    float sx = (eff_scheme == 1) ? evalGIMP_S_dev(px, nx_v, dx, lpx)
                             : ((eff_scheme == 2) ? evalBSpline_S_dev(px, nx_v, dx) : evalLinear_S_dev(px, nx_v, dx));
                    float sy = (eff_scheme == 1) ? evalGIMP_S_dev(py, ny_v, dy, lpy)
                             : ((eff_scheme == 2) ? evalBSpline_S_dev(py, ny_v, dy) : evalLinear_S_dev(py, ny_v, dy));
                    float sz = (eff_scheme == 1) ? evalGIMP_S_dev(pz, nz_v, dz, lpz)
                             : ((eff_scheme == 2) ? evalBSpline_S_dev(pz, nz_v, dz) : evalLinear_S_dev(pz, nz_v, dz));
                    double dxp = static_cast<double>(nx_v - px);
                    double dyp = static_cast<double>(ny_v - py);
                    double dzp = static_cast<double>(nz_v - pz);
                    mxx += static_cast<double>(sx) * dxp * dxp;
                    myy += static_cast<double>(sy) * dyp * dyp;
                    mzz += static_cast<double>(sz) * dzp * dzp;
                }
            } else if (eff_scheme == 4) {
                mxx = static_cast<double>(dx * dx) / 3.0;
                myy = static_cast<double>(dy * dy) / 3.0;
                mzz = static_cast<double>(dz * dz) / 3.0;
            } else {
                mxx = static_cast<double>(dx * dx) / 5.5;
                myy = static_cast<double>(dy * dy) / 5.5;
                mzz = static_cast<double>(dz * dz) / 5.5;
            }
            double c0 = 0.0, c1 = 0.0, c2 = 0.0;
            for (int r = 0; r < 3; ++r) {
                double b0 = static_cast<double>(soa.B[r][0][p_idx]);
                double b1 = static_cast<double>(soa.B[r][1][p_idx]);
                double b2 = static_cast<double>(soa.B[r][2][p_idx]);
                c0 += b0 * b0; c1 += b1 * b1; c2 += b2 * b2;
            }
            kea = 0.5 * m * (c0 * mxx + c1 * myy + c2 * mzz);
        }

        int base = oid * MPM_DIAG_KIN_STRIDE;
        atomicAdd(&s_kin[base + 0], m);
        atomicAdd(&s_kin[base + 1], m * vx);
        atomicAdd(&s_kin[base + 2], ke);
        atomicAdd(&s_kin[base + 3], ie);
        atomicAdd(&s_kin[base + 4], ep);
        atomicAdd(&s_kin[base + 5], ke_x);
        if (failed) {
            atomicAdd(&s_kin[base + 6], m);
            atomicAdd(&s_kin[base + 7], m * vx);
        }
        atomicAdd(&s_kin[base + 8], kea);
    }
    __syncthreads();

    for (int i = threadIdx.x; i < MPM_DIAG_KIN_TOTAL; i += blockDim.x) {
        if (s_kin[i] != 0.0) {
            atomicAdd(&d_kin[i], s_kin[i]);
        }
    }
}

namespace {
struct MPMDiagDeviceBuffers {
    const MPMSolver3DCUDA* owner{nullptr};
    unsigned long long* d_cum{nullptr};
    unsigned long long* d_step{nullptr};
    double* d_energy_cum{nullptr};
    double* d_kin{nullptr};

    static bool isEnvEnabled() {
        static const bool enabled = []() {
            const char* v = std::getenv("BLAST_MPM_DIAG");
            return v != nullptr && std::string(v) == "1";
        }();
        return enabled;
    }

    bool ensureAllocated(const MPMSolver3DCUDA* solver) {
        if (!isEnvEnabled()) return false;
        if (owner == solver && d_cum && d_step && d_energy_cum && d_kin) return true;
        releaseAll();
        cudaError_t e1 = cudaMalloc(&d_cum, MPM_DIAG_CUM_TOTAL * sizeof(unsigned long long));
        cudaError_t e2 = cudaMalloc(&d_step, MPM_DIAG_STEP_TOTAL * sizeof(unsigned long long));
        cudaError_t e3 = cudaMalloc(&d_energy_cum, MPM_DIAG_ENERGY_CUM_TOTAL * sizeof(double));
        cudaError_t e4 = cudaMalloc(&d_kin, MPM_DIAG_KIN_TOTAL * sizeof(double));
        if (e1 != cudaSuccess || e2 != cudaSuccess || e3 != cudaSuccess || e4 != cudaSuccess) {
            releaseAll();
            throw std::runtime_error("[MPMSolver3DCUDA] Failed to allocate BLAST_MPM_DIAG buffers");
        }
        cudaMemset(d_cum, 0, MPM_DIAG_CUM_TOTAL * sizeof(unsigned long long));
        cudaMemset(d_step, 0, MPM_DIAG_STEP_TOTAL * sizeof(unsigned long long));
        cudaMemset(d_energy_cum, 0, MPM_DIAG_ENERGY_CUM_TOTAL * sizeof(double));
        cudaMemset(d_kin, 0, MPM_DIAG_KIN_TOTAL * sizeof(double));
        owner = solver;
        return true;
    }

    void releaseIfOwner(const MPMSolver3DCUDA* solver) {
        if (owner == solver) releaseAll();
    }

    void releaseAll() {
        if (d_cum) { cudaFree(d_cum); d_cum = nullptr; }
        if (d_step) { cudaFree(d_step); d_step = nullptr; }
        if (d_energy_cum) { cudaFree(d_energy_cum); d_energy_cum = nullptr; }
        if (d_kin) { cudaFree(d_kin); d_kin = nullptr; }
        owner = nullptr;
    }
};

MPMDiagDeviceBuffers g_mpm_diag_buffers;
} // namespace

// 2b. Bardenhagen Multi-Velocity Field Contact Grid Kinematics Kernel
// d_mat_tag == nullptr: dense material layout (row = mat * N + node).
// d_mat_tag != nullptr: compact material layout (see "Compact multi-material storage").
//   Single-material nodes (0 <= tag < M) carry their material fields in the global node.
//   They are advanced in place: afterwards node.p holds the BC-applied momentum
//   (so v = node.p / node.m) and node.f_int holds the velocity increment dv used by G2P.
//   This is algebraically identical to the dense sig_count == 1 branch.
__global__ void kernel_bardenhagen_grid_update_3d(
    MPMGridNode3D* grid, int num_nodes, int nx, int ny, int nz,
    float dt, float avg_p_mass,
    int bc_x_min, int bc_x_max,
    int bc_y_min, int bc_y_max,
    int bc_z_min, int bc_z_max,
    const uint64_t* active_nodes, int num_active,
    int num_materials,
    float* d_mat_m, float* d_mat_p, float* d_mat_f,
    float* d_mat_v, float* d_mat_dv,
    float friction, float restitution,
    float dx,
    const MaterialTable3D* d_mat_tables = nullptr,
    const int* d_mat_to_obj = nullptr,
    float dy = 0.0f, float dz = 0.0f,
    float lysmer_rho = 2000.0f, float lysmer_cp = 2000.0f, float lysmer_cs = 1000.0f,
    float lysmer_n_rel = 1.0f, float lysmer_s_rel = 1.0f,
    const int* d_mat_tag = nullptr,
    bool enable_impact_welding = false,
    bool enable_frictional_heating = false,
    const unsigned int* d_tie_mask = nullptr,
    MPMGridView3D gv = {},
    int default_transfer_scheme = 0,
    double* d_diag_energy_cum = nullptr,
    unsigned long long* d_diag_contact_step = nullptr)
{
    size_t logical_idx;
    if (active_nodes && num_active > 0) {
        int t_idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (t_idx >= num_active) return;
        logical_idx = static_cast<size_t>(active_nodes[t_idx]);
    } else {
        logical_idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        size_t total_logical = (gv.nx > 0) ? (static_cast<size_t>(gv.nx) * gv.ny * gv.nz) : static_cast<size_t>(num_nodes);
        if (logical_idx >= total_logical) return;
    }

    const long long slot_ll = (gv.nx > 0) ? gv.slotIndexFromLogical(logical_idx) : static_cast<long long>(logical_idx);
    if (slot_ll < 0) return;
    const size_t idx = static_cast<size_t>(slot_ll);

    MPMGridNode3D& node = grid[idx];
    if (node.m <= 1.0e-20f) return;

    node.plastic_strain = (node.m_solid > 1.0e-20f) ? (node.plastic_strain / node.m_solid) : 0.0f;
    node.t_star = (node.m_solid > 1.0e-20f) ? (node.t_star / node.m_solid) : 0.0f;
    node.pressure /= node.m;
    node.temperature /= node.m;
    node.dT_cond = 0.0f;
    node.q_fric = 0.0f;

    const size_t nyz = static_cast<size_t>(ny) * static_cast<size_t>(nz);
    int i = static_cast<int>(logical_idx / nyz);
    size_t rem = logical_idx - static_cast<size_t>(i) * nyz;
    int j = static_cast<int>(rem / static_cast<size_t>(nz));
    int k = static_cast<int>(rem - static_cast<size_t>(j) * static_cast<size_t>(nz));

    float m_cm = 0.0f;
    float p_cm[3] = {0.0f, 0.0f, 0.0f};

    auto applyBC = [&](float& vx, float& vy, float& vz, float mass = 0.0f) {
        if (mass <= 1.0e-20f) mass = (m_cm > 1.0e-20f ? m_cm : 1.0f);
        if ((i == 0 && bc_x_min == 0) || (i == nx - 1 && bc_x_max == 0)) { vx = 0.0f; vy = 0.0f; vz = 0.0f; }
        else if ((i == 0 && bc_x_min == 4) || (i == nx - 1 && bc_x_max == 4)) {
            float A_trib = dy * dz;
            float C_n = A_trib * lysmer_rho * lysmer_cp * lysmer_n_rel;
            float C_s = A_trib * lysmer_rho * lysmer_cs * lysmer_s_rel;
            vx *= expf(- (C_n / mass) * dt);
            vy *= expf(- (C_s / mass) * dt);
            vz *= expf(- (C_s / mass) * dt);
        }

        if ((j == 0 && bc_y_min == 0) || (j == ny - 1 && bc_y_max == 0)) { vx = 0.0f; vy = 0.0f; vz = 0.0f; }
        else if ((j == 0 && bc_y_min == 4) || (j == ny - 1 && bc_y_max == 4)) {
            float A_trib = dx * dz;
            float C_n = A_trib * lysmer_rho * lysmer_cp * lysmer_n_rel;
            float C_s = A_trib * lysmer_rho * lysmer_cs * lysmer_s_rel;
            vy *= expf(- (C_n / mass) * dt);
            vx *= expf(- (C_s / mass) * dt);
            vz *= expf(- (C_s / mass) * dt);
        }

        if ((k == 0 && bc_z_min == 0) || (k == nz - 1 && bc_z_max == 0)) { vx = 0.0f; vy = 0.0f; vz = 0.0f; }
        else if ((k == 0 && bc_z_min == 4) || (k == nz - 1 && bc_z_max == 4)) {
            float A_trib = dx * dy;
            float C_n = A_trib * lysmer_rho * lysmer_cp * lysmer_n_rel;
            float C_s = A_trib * lysmer_rho * lysmer_cs * lysmer_s_rel;
            vz *= expf(- (C_n / mass) * dt);
            vx *= expf(- (C_s / mass) * dt);
            vy *= expf(- (C_s / mass) * dt);
        }
    };

    const size_t N = static_cast<size_t>(num_nodes);
    long long slot_base = -1;  // compact layout: first row of this node's slot

    if (d_mat_tag) {
        const int tag = d_mat_tag[idx];
        if (tag < 0) return;  // unreachable: host verifies tag/scatter consistency after P2G

        if (tag < num_materials) {
            // Compact single-material node: material fields == global node fields.
            const float mat_mass = node.m;
            const float inv_m = 1.0f / mat_mass;
            const float v_old[3] = {node.p[0] * inv_m, node.p[1] * inv_m, node.p[2] * inv_m};
            const float ke_raw_orig = node.ke_p2g_raw;
            float ke_res = 0.5f * mat_mass * (v_old[0] * v_old[0] + v_old[1] * v_old[1] + v_old[2] * v_old[2]);
            node.ke_p2g_raw = fmaxf(0.0f, node.ke_p2g_raw - ke_res) * inv_m;

            float m_ref = (node.w_sum > 1.0e-20f) ? (node.m / node.w_sum) : fmaxf(avg_p_mass, 1.0e-12f);
            float m_tol = 1.0e-3f * m_ref;
            float reg = (mat_mass * mat_mass) / (mat_mass * mat_mass + m_tol * m_tol);

            const float fint_x_orig = node.f_int[0];
            float p0 = node.p[0] + dt * (reg * node.f_int[0] + node.f_ext[0]);
            float p1 = node.p[1] + dt * (reg * node.f_int[1] + node.f_ext[1]);
            float p2 = node.p[2] + dt * (reg * node.f_int[2] + node.f_ext[2]);
            const float p0_pre_bc = p0;

            m_cm = mat_mass;
            float vx = p0 * inv_m, vy = p1 * inv_m, vz = p2 * inv_m;
            const float vx_star = vx, vy_star = vy, vz_star = vz;
            applyBC(vx, vy, vz);
            applyBC(p0, p1, p2);

            node.p[0] = p0; node.p[1] = p1; node.p[2] = p2;
            // f_int is consumed above; reuse it to carry dv to G2P (no extra storage)
            node.f_int[0] = vx - v_old[0];
            node.f_int[1] = vy - v_old[1];
            node.f_int[2] = vz - v_old[2];
            if (d_diag_energy_cum != nullptr && mat_mass > 1.0e-20f) {
                double m_d = static_cast<double>(mat_mass);
                double ke_0_d = 0.5 * m_d * (static_cast<double>(v_old[0]) * v_old[0] + static_cast<double>(v_old[1]) * v_old[1] + static_cast<double>(v_old[2]) * v_old[2]);
                double ke_star_d = 0.5 * m_d * (static_cast<double>(vx_star) * vx_star + static_cast<double>(vy_star) * vy_star + static_cast<double>(vz_star) * vz_star);
                double ke_bc_d = 0.5 * m_d * (static_cast<double>(vx) * vx + static_cast<double>(vy) * vy + static_cast<double>(vz) * vz);
                double de_f = ke_0_d - ke_star_d;
                double dp_f_raw = static_cast<double>(dt) * static_cast<double>(fint_x_orig);
                double dp_f_reg = static_cast<double>(dt) * static_cast<double>(reg - 1.0f) * static_cast<double>(fint_x_orig);
                double dp_bc = static_cast<double>(p0) - static_cast<double>(p0_pre_bc);
                double dv0x_s = static_cast<double>(vx_star) - static_cast<double>(v_old[0]);
                double dv0y_s = static_cast<double>(vy_star) - static_cast<double>(v_old[1]);
                double dv0z_s = static_cast<double>(vz_star) - static_cast<double>(v_old[2]);
                double de_stag_1 = -0.5 * m_d * (dv0x_s * dv0x_s + dv0y_s * dv0y_s + dv0z_s * dv0z_s);
                mpm_diag_warp_add_double(d_diag_energy_cum, 4, static_cast<double>(ke_raw_orig) - ke_0_d);
                mpm_diag_warp_add_double(d_diag_energy_cum, 5, de_f);
                mpm_diag_warp_add_double(d_diag_energy_cum, 7, ke_star_d - ke_bc_d);
                mpm_diag_warp_add_double(d_diag_energy_cum, 14, dp_f_raw);
                mpm_diag_warp_add_double(d_diag_energy_cum, 15, dp_f_reg);
                mpm_diag_warp_add_double(d_diag_energy_cum, 18, dp_bc);
                mpm_diag_warp_add_double(d_diag_energy_cum, MPM_DIAG_WBARD_BASE + 10, de_stag_1);
                int raw_oid = d_mat_to_obj ? d_mat_to_obj[tag] : (tag + 1);
                int oid = (raw_oid >= 0 && raw_oid < MPM_DIAG_MAX_OBJS) ? raw_oid : 0;
                mpm_diag_warp_add_double_obj(d_diag_energy_cum, oid, 0, de_f);
                mpm_diag_warp_add_double_obj(d_diag_energy_cum, oid, 2, dp_f_raw);
                mpm_diag_warp_add_double_obj(d_diag_energy_cum, oid, 3, dp_f_reg);
                mpm_diag_warp_add_double_obj(d_diag_energy_cum, oid, 6, dp_bc);
            }
            if (d_diag_contact_step != nullptr && mat_mass > 1.0e-20f) {
                mpm_diag_warp_add_global(d_diag_contact_step, 0, true);
            }
            return;
        }
        slot_base = static_cast<long long>(tag - num_materials) * num_materials;
    }

    auto row = [&](int m) -> size_t {
        return (slot_base >= 0) ? (static_cast<size_t>(slot_base) + m)
                                : (static_cast<size_t>(m) * N + idx);
    };

    int multi_mat_count = 0;
    for (int m = 0; m < num_materials; ++m) {
        if (d_mat_m[row(m)] > 1.0e-20f) multi_mat_count++;
    }
    const float eff_dy_f = (dy > 0.0f) ? dy : dx;
    const float eff_dz_f = (dz > 0.0f) ? dz : dx;
    const float cell_vol_f = fmaxf(dx * eff_dy_f * eff_dz_f, 1.0e-20f);

    float ke_res_mat = 0.0f;
    double ke_0_mm_d = 0.0, ke_star_mm_d = 0.0, px_star_mm_d = 0.0, dp_fint_raw_d = 0.0, dp_fint_reg_d = 0.0, de_stag_mm_d = 0.0;
    for (int m = 0; m < num_materials; ++m) {
        size_t mn_idx = row(m);
        float mat_mass = d_mat_m[mn_idx];
        if (mat_mass > 1.0e-20f) {
            m_cm += mat_mass;

            // Cache pre-update velocity v_old in d_mat_dv
            float inv_m = 1.0f / mat_mass;
            float vx_old_m = d_mat_p[mn_idx * 3 + 0] * inv_m;
            float vy_old_m = d_mat_p[mn_idx * 3 + 1] * inv_m;
            float vz_old_m = d_mat_p[mn_idx * 3 + 2] * inv_m;
            ke_res_mat += 0.5f * mat_mass * (vx_old_m * vx_old_m + vy_old_m * vy_old_m + vz_old_m * vz_old_m);
            if (d_mat_dv) {
                d_mat_dv[mn_idx * 3 + 0] = vx_old_m;
                d_mat_dv[mn_idx * 3 + 1] = vy_old_m;
                d_mat_dv[mn_idx * 3 + 2] = vz_old_m;
            }

            float m_ref = (node.w_sum > 1.0e-20f) ? (node.m / node.w_sum) : fmaxf(avg_p_mass, 1.0e-12f);
            float m_tol = 1.0e-3f * m_ref;
            if (multi_mat_count >= 2) {
                int obj_id = d_mat_to_obj ? d_mat_to_obj[m] : (m + 1);
                int eff_mat_scheme = (d_mat_tables && d_mat_tables[obj_id].transfer_scheme >= 0)
                    ? d_mat_tables[obj_id].transfer_scheme : default_transfer_scheme;
                if (eff_mat_scheme == 0) {
                    float rho_m = (d_mat_tables && d_mat_tables[obj_id].density > 1.0e-6f)
                        ? d_mat_tables[obj_id].density : 7850.0f;
                    float m_p_mat = fmaxf(0.125f * rho_m * cell_vol_f, 1.0e-20f);
                    m_tol = fmaxf(m_tol, 0.05f * m_p_mat);
                }
            }
            float reg = (mat_mass * mat_mass) / (mat_mass * mat_mass + m_tol * m_tol);

            float f_ext_x = node.f_ext[0] * (mat_mass / node.m);
            float f_ext_y = node.f_ext[1] * (mat_mass / node.m);
            float f_ext_z = node.f_ext[2] * (mat_mass / node.m);

            const float f_int_mx = d_mat_f[mn_idx * 3 + 0];
            d_mat_p[mn_idx * 3 + 0] += dt * (reg * f_int_mx + f_ext_x);
            d_mat_p[mn_idx * 3 + 1] += dt * (reg * d_mat_f[mn_idx * 3 + 1] + f_ext_y);
            d_mat_p[mn_idx * 3 + 2] += dt * (reg * d_mat_f[mn_idx * 3 + 2] + f_ext_z);

            p_cm[0] += d_mat_p[mn_idx * 3 + 0];
            p_cm[1] += d_mat_p[mn_idx * 3 + 1];
            p_cm[2] += d_mat_p[mn_idx * 3 + 2];

            if (d_diag_energy_cum != nullptr) {
                double m_d = static_cast<double>(mat_mass);
                double ke0_m = 0.5 * m_d * (static_cast<double>(vx_old_m) * vx_old_m + static_cast<double>(vy_old_m) * vy_old_m + static_cast<double>(vz_old_m) * vz_old_m);
                double vxs = static_cast<double>(d_mat_p[mn_idx * 3 + 0]) * static_cast<double>(inv_m);
                double vys = static_cast<double>(d_mat_p[mn_idx * 3 + 1]) * static_cast<double>(inv_m);
                double vzs = static_cast<double>(d_mat_p[mn_idx * 3 + 2]) * static_cast<double>(inv_m);
                double kes_m = 0.5 * m_d * (vxs * vxs + vys * vys + vzs * vzs);
                double dv0x = vxs - static_cast<double>(vx_old_m);
                double dv0y = vys - static_cast<double>(vy_old_m);
                double dv0z = vzs - static_cast<double>(vz_old_m);
                de_stag_mm_d += -0.5 * m_d * (dv0x * dv0x + dv0y * dv0y + dv0z * dv0z);
                double dp_r = static_cast<double>(dt) * static_cast<double>(f_int_mx);
                double dp_g = static_cast<double>(dt) * static_cast<double>(reg - 1.0f) * static_cast<double>(f_int_mx);
                ke_0_mm_d += ke0_m;
                ke_star_mm_d += kes_m;
                px_star_mm_d += m_d * vxs;
                dp_fint_raw_d += dp_r;
                dp_fint_reg_d += dp_g;
                int raw_oid = d_mat_to_obj ? d_mat_to_obj[m] : (m + 1);
                int oid = (raw_oid >= 0 && raw_oid < MPM_DIAG_MAX_OBJS) ? raw_oid : 0;
                if (ke0_m != kes_m) atomicAdd(&d_diag_energy_cum[MPM_DIAG_OBJ_ECUM_BASE + oid * MPM_DIAG_OBJ_ECUM_STRIDE + 0], ke0_m - kes_m);
                if (dp_r != 0.0) atomicAdd(&d_diag_energy_cum[MPM_DIAG_OBJ_ECUM_BASE + oid * MPM_DIAG_OBJ_ECUM_STRIDE + 2], dp_r);
                if (dp_g != 0.0) atomicAdd(&d_diag_energy_cum[MPM_DIAG_OBJ_ECUM_BASE + oid * MPM_DIAG_OBJ_ECUM_STRIDE + 3], dp_g);
            }
        } else if (d_mat_dv) {
            d_mat_dv[mn_idx * 3 + 0] = 0.0f;
            d_mat_dv[mn_idx * 3 + 1] = 0.0f;
            d_mat_dv[mn_idx * 3 + 2] = 0.0f;
        }
    }

    if (d_diag_energy_cum != nullptr && m_cm > 1.0e-20f) {
        double de_p2g_s = static_cast<double>(node.ke_p2g_raw) - ke_0_mm_d;
        if (multi_mat_count >= 2) {
            if (de_p2g_s != 0.0) atomicAdd(&d_diag_energy_cum[0], de_p2g_s);
        } else {
            if (de_p2g_s != 0.0) atomicAdd(&d_diag_energy_cum[4], de_p2g_s);
        }
        double de_f = ke_0_mm_d - ke_star_mm_d;
        if (de_f != 0.0) atomicAdd(&d_diag_energy_cum[5], de_f);
        if (dp_fint_raw_d != 0.0) atomicAdd(&d_diag_energy_cum[14], dp_fint_raw_d);
        if (dp_fint_reg_d != 0.0) atomicAdd(&d_diag_energy_cum[15], dp_fint_reg_d);
        if (de_stag_mm_d != 0.0) atomicAdd(&d_diag_energy_cum[MPM_DIAG_WBARD_BASE + 10], de_stag_mm_d);
    }

    node.ke_p2g_raw = (multi_mat_count == 1 && m_cm > 1.0e-20f)
        ? (fmaxf(0.0f, node.ke_p2g_raw - ke_res_mat) / m_cm)
        : 0.0f;

    if (m_cm <= 1.0e-20f) {
        node.p[0] = 0.0f; node.p[1] = 0.0f; node.p[2] = 0.0f;
        return;
    }
    if (d_diag_contact_step != nullptr) {
        atomicAdd(&d_diag_contact_step[0], 1ULL);
    }

    float inv_m_cm = 1.0f / m_cm;
    float v_cm[3] = {p_cm[0] * inv_m_cm, p_cm[1] * inv_m_cm, p_cm[2] * inv_m_cm};

    // Identify materials with physical mass presence on this node
    int sig_count = 0;
    bool any_fluid = false;
    const float eff_dy = (dy > 0.0f) ? dy : dx;
    const float eff_dz = (dz > 0.0f) ? dz : dx;
    const float cell_vol = fmaxf(dx * eff_dy * eff_dz, 1.0e-20f);
    float phi_max1 = 0.0f;
    float phi_max2 = 0.0f;

    for (int m = 0; m < num_materials; ++m) {
        float mat_mass = d_mat_m[row(m)];
        if (mat_mass > 1.0e-20f) {
            sig_count++;

            int obj_id = d_mat_to_obj ? d_mat_to_obj[m] : (m + 1);
            float rho_m = 7850.0f;
            if (d_mat_tables) {
                if (d_mat_tables[obj_id].density > 1.0e-6f) {
                    rho_m = d_mat_tables[obj_id].density;
                }
                auto m_model = d_mat_tables[obj_id].material_model;
                if (m_model == MPMMaterialModel::CRESTReactiveBurn ||
                    m_model == MPMMaterialModel::JWLProgrammedBurn ||
                    m_model == MPMMaterialModel::LeeTarverIgnitionGrowth) {
                    any_fluid = true;
                }
            }
            float phi_m = mat_mass / fmaxf(rho_m * cell_vol, 1.0e-20f);
            if (phi_m > phi_max1) {
                phi_max2 = phi_max1;
                phi_max1 = phi_m;
            } else if (phi_m > phi_max2) {
                phi_max2 = phi_m;
            }
        }
    }

    // Scale-isolated Bardenhagen vacuum-gap contact engagement factor:
    // Suppresses premature contact across empty vacuum gaps where NEITHER material occupies the cell core
    // (both materials only touch the node via outer B-spline fringe tails: phi_max1 + phi_max2 < 0.25 and phi_max2 < 0.05).
    // When at least one material occupies the cell core (phi_total >= 0.25), any minority spline tail of a
    // second body reaching into that occupied cell receives full Bardenhagen contact velocity (beta_contact = 1),
    // preserving a monotonic contact velocity profile across the stencil and full impact strain rate L_new in G2P.
    const float phi_total = phi_max1 + phi_max2;
    const float beta_fringe = fminf(fmaxf((phi_max2 - 0.05f) / 0.05f, 0.0f), 1.0f);
    const float beta_core   = fminf(fmaxf((phi_total - 0.40f) / 0.15f, 0.0f), 1.0f) *
                              fminf(fmaxf((phi_max2 - 0.01f) / 0.02f, 0.0f), 1.0f);
    const float beta_contact = fmaxf(beta_fringe, beta_core);

    // A node carrying two or more tied (initially touching, co-moving) velocity fields must take the
    // cluster path below even when the Bardenhagen blend is inactive, so that tied bodies share one velocity.
    bool tie_node = false;
    if (d_tie_mask != nullptr && num_materials <= 16) {
        unsigned int present_t = 0u;
        for (int m = 0; m < num_materials; ++m) if (d_mat_m[row(m)] > 1.0e-20f) present_t |= (1u << m);
        for (int m = 0; m < num_materials && !tie_node; ++m)
            if ((present_t >> m) & 1u) tie_node = ((d_tie_mask[m] & present_t & ~(1u << m)) != 0u);
    }
    if (d_diag_contact_step != nullptr && sig_count >= 2) {
        atomicAdd(&d_diag_contact_step[1], 1ULL);
        if (beta_contact <= 0.0f && !tie_node) {
            atomicAdd(&d_diag_contact_step[2], 1ULL);
        } else {
            if (beta_contact > 0.0f && beta_fringe <= 0.0f) {
                atomicAdd(&d_diag_contact_step[3], 1ULL);
            } else if (beta_fringe > 0.0f) {
                atomicAdd(&d_diag_contact_step[4], 1ULL);
            }
            if (sig_count == 2) {
                atomicAdd(&d_diag_contact_step[11], 1ULL);
            } else {
                atomicAdd(&d_diag_contact_step[12], 1ULL);
            }
        }
    }
    if ((sig_count <= 1 || beta_contact <= 0.0f) && !tie_node) {
        double ke_bc_mm_d = 0.0, px_bc_mm_d = 0.0;
        for (int m = 0; m < num_materials; ++m) {
            size_t mn_idx = row(m);
            float mat_mass = d_mat_m[mn_idx];
            if (mat_mass > 1.0e-20f) {
                float inv_m = 1.0f / mat_mass;
                float vx = d_mat_p[mn_idx * 3 + 0] * inv_m;
                float vy = d_mat_p[mn_idx * 3 + 1] * inv_m;
                float vz = d_mat_p[mn_idx * 3 + 2] * inv_m;
                const float vx_pre = vx;
                applyBC(vx, vy, vz);
                if (d_diag_energy_cum != nullptr) {
                    double m_d = static_cast<double>(mat_mass);
                    ke_bc_mm_d += 0.5 * m_d * (static_cast<double>(vx) * vx + static_cast<double>(vy) * vy + static_cast<double>(vz) * vz);
                    px_bc_mm_d += m_d * static_cast<double>(vx);
                    double dp_bc_m = m_d * (static_cast<double>(vx) - static_cast<double>(vx_pre));
                    if (dp_bc_m != 0.0) {
                        int raw_oid = d_mat_to_obj ? d_mat_to_obj[m] : (m + 1);
                        int oid = (raw_oid >= 0 && raw_oid < MPM_DIAG_MAX_OBJS) ? raw_oid : 0;
                        atomicAdd(&d_diag_energy_cum[MPM_DIAG_OBJ_ECUM_BASE + oid * MPM_DIAG_OBJ_ECUM_STRIDE + 6], dp_bc_m);
                    }
                }
                d_mat_v[mn_idx * 3 + 0] = vx;
                d_mat_v[mn_idx * 3 + 1] = vy;
                d_mat_v[mn_idx * 3 + 2] = vz;
                if (d_mat_dv) {
                    d_mat_dv[mn_idx * 3 + 0] = vx - d_mat_dv[mn_idx * 3 + 0];
                    d_mat_dv[mn_idx * 3 + 1] = vy - d_mat_dv[mn_idx * 3 + 1];
                    d_mat_dv[mn_idx * 3 + 2] = vz - d_mat_dv[mn_idx * 3 + 2];
                }
            } else {
                d_mat_v[mn_idx * 3 + 0] = 0.0f;
                d_mat_v[mn_idx * 3 + 1] = 0.0f;
                d_mat_v[mn_idx * 3 + 2] = 0.0f;
                if (d_mat_dv) {
                    d_mat_dv[mn_idx * 3 + 0] = 0.0f;
                    d_mat_dv[mn_idx * 3 + 1] = 0.0f;
                    d_mat_dv[mn_idx * 3 + 2] = 0.0f;
                }
            }
        }
        if (d_diag_energy_cum != nullptr) {
            double de_bc = ke_star_mm_d - ke_bc_mm_d;
            double dp_bc = px_bc_mm_d - px_star_mm_d;
            if (de_bc != 0.0) atomicAdd(&d_diag_energy_cum[7], de_bc);
            if (dp_bc != 0.0) atomicAdd(&d_diag_energy_cum[18], dp_bc);
        }
        float p0 = p_cm[0], p1 = p_cm[1], p2 = p_cm[2];
        applyBC(p0, p1, p2);
        node.p[0] = p0; node.p[1] = p1; node.p[2] = p2;
        return;
    }

    // 26-point (3x3x3) neighbor physical slots for isotropic 4th-order gradient normals
    // (clamped to self at domain boundaries; -1 if unallocated interior tile)
    auto resolve_nb = [&](int ni, int nj, int nk) -> long long {
        if (ni < 0 || ni >= nx || nj < 0 || nj >= ny || nk < 0 || nk >= nz) {
            return static_cast<long long>(idx);
        }
        return (gv.nx > 0) ? gv.slotIndex(ni, nj, nk)
                           : static_cast<long long>((static_cast<size_t>(ni) * ny + nj) * nz + nk);
    };
    long long nb_slot[3][3][3];
    for (int di = -1; di <= 1; ++di) {
        for (int dj = -1; dj <= 1; ++dj) {
            for (int dk = -1; dk <= 1; ++dk) {
                nb_slot[di + 1][dj + 1][dk + 1] = (di == 0 && dj == 0 && dk == 0)
                    ? static_cast<long long>(idx)
                    : resolve_nb(i + di, j + dj, k + dk);
            }
        }
    }

    auto mat_mass_nb = [&](int m, long long s_ll) -> float {
        return (s_ll >= 0) ? mpm_mat_mass_at(grid, d_mat_tag, d_mat_m, num_materials, N, m, static_cast<size_t>(s_ll))
                           : 0.0f;
    };

    // 26-point isotropic 3D Sobel/Kumar gradient (face=16, edge=4, corner=1; axial sum=72):
    // Eliminates the 4-fold cos(4*theta) axial normal bias of 6-point central differences on curved surfaces.
    const float inv_72dx = 1.0f / (72.0f * dx);
    const float inv_72dy = 1.0f / (72.0f * dy);
    const float inv_72dz = 1.0f / (72.0f * dz);
    auto compute_iso_grad = [&](int m, float& gx, float& gy, float& gz) {
        constexpr float w_iso[4] = {0.0f, 16.0f, 4.0f, 1.0f};
        float sx = 0.0f, sy = 0.0f, sz = 0.0f;
        for (int di = -1; di <= 1; ++di) {
            for (int dj = -1; dj <= 1; ++dj) {
                for (int dk = -1; dk <= 1; ++dk) {
                    const int L1 = abs(di) + abs(dj) + abs(dk);
                    if (L1 == 0) continue;
                    const float wm = w_iso[L1] * mat_mass_nb(m, nb_slot[di + 1][dj + 1][dk + 1]);
                    sx -= static_cast<float>(di) * wm;
                    sy -= static_cast<float>(dj) * wm;
                    sz -= static_cast<float>(dk) * wm;
                }
            }
        }
        gx = sx * inv_72dx;
        gy = sy * inv_72dy;
        gz = sz * inv_72dz;
    };

    // Shear-stiffness-weighted unnormalized outward volume-fraction gradient S_m = (mu_m / rho_m) * gm_m
    // = -mu_m * V_cell * grad(phi_m) (Nairn 2013). Preserves exact antisymmetry (G_A = -G_B) while preventing
    // thin 1-cell splashing films on flat walls from unit-normalizing to identical (-1,0,0) vectors (which
    // previously triggered degenerate v_cm no-slip welding) or tilting flat armor normals to 45 deg at splash rims.
    auto mat_stiff_over_rho = [&](int m) -> float {
        int obj_id = d_mat_to_obj ? d_mat_to_obj[m] : (m + 1);
        float rho_m = 7850.0f;
        float mu_m  = 80.76923e9f;
        if (d_mat_tables) {
            const auto& mt = d_mat_tables[obj_id];
            if (mt.density > 1.0e-6f) rho_m = mt.density;
            const auto mm = mt.material_model;
            const bool is_fl = (mm == MPMMaterialModel::CRESTReactiveBurn ||
                                mm == MPMMaterialModel::JWLProgrammedBurn ||
                                mm == MPMMaterialModel::LeeTarverIgnitionGrowth);
            if (is_fl) {
                mu_m = 1.0e5f;
            } else if (mt.youngs_modulus > 1.0e3f) {
                const float nu_c = fminf(0.495f, fmaxf(0.0f, mt.poissons_ratio));
                mu_m = fmaxf(1.0e5f, mt.youngs_modulus / (2.0f * (1.0f + nu_c)));
            } else {
                mu_m = 1.0e5f;
            }
        }
        return mu_m / rho_m;
    };

    float G_weighted_total[3] = {0.0f, 0.0f, 0.0f};
    float G_unit_sum[3] = {0.0f, 0.0f, 0.0f};
    float S_mag_max = 0.0f;
    for (int m = 0; m < num_materials; ++m) {
        float mat_mass = d_mat_m[row(m)];
        if (mat_mass > 1.0e-20f) {
            float gm_x, gm_y, gm_z;
            compute_iso_grad(m, gm_x, gm_y, gm_z);
            const float s_fac = mat_stiff_over_rho(m);
            const float sx = s_fac * gm_x;
            const float sy = s_fac * gm_y;
            const float sz = s_fac * gm_z;
            const float s_len = sqrtf(sx * sx + sy * sy + sz * sz);
            if (s_len > S_mag_max) S_mag_max = s_len;
            G_weighted_total[0] += mat_mass * sx;
            G_weighted_total[1] += mat_mass * sy;
            G_weighted_total[2] += mat_mass * sz;
            G_unit_sum[0] += sx;
            G_unit_sum[1] += sy;
            G_unit_sum[2] += sz;
        }
    }
    const float grad_thresh_s = 1.0e-4f * fmaxf(S_mag_max, 1.0e-20f);

    float rest = fminf(fmaxf(restitution, 0.0f), 1.0f);

    // Thermo-mechanical impact welding bond strength (0 = unbonded Bardenhagen, 1 = fully fused v_cm):
    // Requires simultaneous genuine thermal activation (alpha_temp from homologous temperature node.t_star),
    // plastic surface film disruption (alpha_ep), and intimate multi-material nodal volume fill (weld_fill)
    // under positive compressive pressure. Cold ballistic impactors (node.t_star < 0.25) do not artificially
    // flash-weld on initial contact before genuine plastic/frictional heating raises interface temperature.
    float alpha_weld = 0.0f;
    if (enable_impact_welding && !any_fluid && node.m_solid > 0.5f * node.m &&
        (node.pressure > 0.0f || (node.t_star > 0.35f && node.plastic_strain > 0.15f))) {
        float E_rel_avail = 0.0f;
        for (int m = 0; m < num_materials; ++m) {
            size_t mn_idx = row(m);
            float mat_mass = d_mat_m[mn_idx];
            if (mat_mass > 1.0e-20f) {
                float inv_m = 1.0f / mat_mass;
                float dvx = d_mat_p[mn_idx * 3 + 0] * inv_m - v_cm[0];
                float dvy = d_mat_p[mn_idx * 3 + 1] * inv_m - v_cm[1];
                float dvz = d_mat_p[mn_idx * 3 + 2] * inv_m - v_cm[2];
                E_rel_avail += 0.5f * mat_mass * (dvx * dvx + dvy * dvy + dvz * dvz);
            }
        }
        // Only count flash kinetic energy when there is pre-existing thermal/plastic activation or oblique jetting
        float t_star_flash = (m_cm > 1.0e-20f && (node.t_star > 0.02f || node.plastic_strain > 0.01f))
            ? ((E_rel_avail / m_cm) / (400.0f * 1000.0f))
            : 0.0f;
        float t_star_eff = node.t_star + t_star_flash;
        const float alpha_temp = fminf(fmaxf((t_star_eff - 0.05f) / 0.35f, 0.0f), 1.0f);
        const float alpha_ep = fminf(fmaxf((node.plastic_strain - 0.005f) / 0.05f, 0.0f), 1.0f);
        const float weld_fill = fminf(fmaxf((phi_max1 - 0.05f) / 0.10f, 0.0f), 1.0f);
        alpha_weld = beta_contact * alpha_temp * alpha_ep * weld_fill;
    }

    float E_fric_node = 0.0f;

    // ---------------------------------------------------------------------------------------------
    // Initial-contact tie (Bardenhagen contact initialisation).
    // d_tie_mask[m] is a bit set of velocity fields that were geometrically touching field m AND
    // rigid-body co-moving at t = 0 (computed once on the host, see computeInitialContactTies()).
    // At a node, a tied pair (a, b) is merged into one contact body for as long as it is not
    // separating along the interface normal n_ab = unit(g_a - g_b) (outward normal of a, pointing
    // into b). Separation is declared only when (v_a - v_b) . n_ab < -tol with tol a pure
    // floating-point round-off bound; a degenerate normal keeps the pair merged (this is identical to
    // the existing "co-located materials" branch). Merging replaces every member velocity by the
    // cluster momentum / mass, so total nodal momentum is conserved exactly. Standard Bardenhagen
    // contact then acts between clusters. Nodes with no tied pair never enter this path.
    // ---------------------------------------------------------------------------------------------
    if (d_tie_mask != nullptr && num_materials <= 16) {
        unsigned int present = 0u;
        for (int m = 0; m < num_materials; ++m) {
            if (d_mat_m[row(m)] > 1.0e-20f) present |= (1u << m);
        }
        bool any_tie = false;
        for (int m = 0; m < num_materials && !any_tie; ++m) {
            if ((present >> m) & 1u) any_tie = ((d_tie_mask[m] & present & ~(1u << m)) != 0u);
        }
        if (any_tie) {
            float f_mass[16], f_v[16][3], f_gm[16][3], f_gh[16][3];
            for (int m = 0; m < num_materials; ++m) {
                f_mass[m] = 0.0f;
                f_v[m][0] = f_v[m][1] = f_v[m][2] = 0.0f;
                f_gm[m][0] = f_gm[m][1] = f_gm[m][2] = 0.0f;
                f_gh[m][0] = f_gh[m][1] = f_gh[m][2] = 0.0f;
                if (!((present >> m) & 1u)) continue;
                const size_t mn = row(m);
                f_mass[m] = d_mat_m[mn];
                const float inv_mm = 1.0f / f_mass[m];
                f_v[m][0] = d_mat_p[mn * 3 + 0] * inv_mm;
                f_v[m][1] = d_mat_p[mn * 3 + 1] * inv_mm;
                f_v[m][2] = d_mat_p[mn * 3 + 2] * inv_mm;
                compute_iso_grad(m, f_gm[m][0], f_gm[m][1], f_gm[m][2]);
                const float gl = sqrtf(f_gm[m][0] * f_gm[m][0] + f_gm[m][1] * f_gm[m][1] + f_gm[m][2] * f_gm[m][2]);
                if (gl > 1.0e-20f) {
                    f_gh[m][0] = f_gm[m][0] / gl; f_gh[m][1] = f_gm[m][1] / gl; f_gh[m][2] = f_gm[m][2] / gl;
                }
            }

            // Union-find over tied, non-separating pairs
            int parent[16];
            for (int m = 0; m < 16; ++m) parent[m] = m;
            auto find_root = [&](int a) { while (parent[a] != a) { parent[a] = parent[parent[a]]; a = parent[a]; } return a; };
            for (int a = 0; a < num_materials; ++a) {
                if (!((present >> a) & 1u)) continue;
                for (int b = a + 1; b < num_materials; ++b) {
                    if (!((present >> b) & 1u)) continue;
                    if (!((d_tie_mask[a] >> b) & 1u) && !((d_tie_mask[b] >> a) & 1u)) continue;
                    float nx_ = f_gh[a][0] - f_gh[b][0];
                    float ny_ = f_gh[a][1] - f_gh[b][1];
                    float nz_ = f_gh[a][2] - f_gh[b][2];
                    const float nl = sqrtf(nx_ * nx_ + ny_ * ny_ + nz_ * nz_);
                    bool active = true;
                    if (nl > 1.0e-4f) {
                        const float dvx = f_v[a][0] - f_v[b][0];
                        const float dvy = f_v[a][1] - f_v[b][1];
                        const float dvz = f_v[a][2] - f_v[b][2];
                        const float sep_rate = (dvx * nx_ + dvy * ny_ + dvz * nz_) / nl;
                        const float va_mag = sqrtf(f_v[a][0] * f_v[a][0] + f_v[a][1] * f_v[a][1] + f_v[a][2] * f_v[a][2]);
                        const float vb_mag = sqrtf(f_v[b][0] * f_v[b][0] + f_v[b][1] * f_v[b][1] + f_v[b][2] * f_v[b][2]);
                        const float tol = __uint_as_float(d_tie_mask[16]) * 1.1920929e-7f * fmaxf(va_mag, vb_mag);
                        active = (sep_rate >= -tol);
                    }
                    if (active) {
                        const int ra = find_root(a), rb = find_root(b);
                        if (ra != rb) { if (ra < rb) parent[rb] = ra; else parent[ra] = rb; }
                    }
                }
            }

            // Cluster aggregates (stiffness-weighted unnormalized volume-fraction gradients c_S)
            float c_mass[16], c_p[16][3], c_S[16][3], c_v[16][3];
            for (int r = 0; r < 16; ++r) {
                c_mass[r] = 0.0f;
                c_p[r][0] = c_p[r][1] = c_p[r][2] = 0.0f;
                c_S[r][0] = c_S[r][1] = c_S[r][2] = 0.0f;
                c_v[r][0] = c_v[r][1] = c_v[r][2] = 0.0f;
            }
            for (int m = 0; m < num_materials; ++m) {
                if (!((present >> m) & 1u)) continue;
                const int r = find_root(m);
                const float s_fac = mat_stiff_over_rho(m);
                c_mass[r] += f_mass[m];
                c_p[r][0] += f_mass[m] * f_v[m][0];
                c_p[r][1] += f_mass[m] * f_v[m][1];
                c_p[r][2] += f_mass[m] * f_v[m][2];
                c_S[r][0] += s_fac * f_gm[m][0];
                c_S[r][1] += s_fac * f_gm[m][1];
                c_S[r][2] += s_fac * f_gm[m][2];
            }
            int n_cl = 0;
            float Gw_tot[3] = {0.0f, 0.0f, 0.0f}, G_unit[3] = {0.0f, 0.0f, 0.0f};
            float c_S_max = 0.0f;
            for (int r = 0; r < num_materials; ++r) {
                if (c_mass[r] <= 1.0e-20f) continue;
                n_cl++;
                const float inv_c = 1.0f / c_mass[r];
                c_v[r][0] = c_p[r][0] * inv_c; c_v[r][1] = c_p[r][1] * inv_c; c_v[r][2] = c_p[r][2] * inv_c;
                const float sl = sqrtf(c_S[r][0] * c_S[r][0] + c_S[r][1] * c_S[r][1] + c_S[r][2] * c_S[r][2]);
                if (sl > c_S_max) c_S_max = sl;
                for (int d = 0; d < 3; ++d) { Gw_tot[d] += c_mass[r] * c_S[r][d]; G_unit[d] += c_S[r][d]; }
            }
            const float c_grad_thresh = 1.0e-4f * fmaxf(c_S_max, 1.0e-20f);

            // Bardenhagen contact between clusters (identical algebra to the per-field path below)
            float c_corr[16][3];
            float rest_c = fminf(fmaxf(restitution, 0.0f), 1.0f);
            for (int r = 0; r < num_materials; ++r) {
                c_corr[r][0] = c_v[r][0]; c_corr[r][1] = c_v[r][1]; c_corr[r][2] = c_v[r][2];
                if (c_mass[r] <= 1.0e-20f || n_cl <= 1) continue;
                const float eff_friction_c = any_fluid ? 0.0f : friction;
                const float m_other = m_cm - c_mass[r];
                float G_c[3];
                if (m_other > 1.0e-20f) {
                    const float inv_o = 1.0f / m_other;
                    for (int d = 0; d < 3; ++d)
                        G_c[d] = c_S[r][d] - (Gw_tot[d] - c_mass[r] * c_S[r][d]) * inv_o;
                } else {
                    const float inv_other = 1.0f / static_cast<float>(n_cl - 1);
                    const float factor_self = static_cast<float>(n_cl) * inv_other;
                    for (int d = 0; d < 3; ++d) G_c[d] = factor_self * c_S[r][d] - inv_other * G_unit[d];
                }
                const float glen = sqrtf(G_c[0] * G_c[0] + G_c[1] * G_c[1] + G_c[2] * G_c[2]);
                if (glen > c_grad_thresh) {
                    const float inv_g = 1.0f / glen;
                    const float n[3] = {G_c[0] * inv_g, G_c[1] * inv_g, G_c[2] * inv_g};
                    const float v_rel[3] = {c_v[r][0] - v_cm[0], c_v[r][1] - v_cm[1], c_v[r][2] - v_cm[2]};
                    const float v_approach = v_rel[0] * n[0] + v_rel[1] * n[1] + v_rel[2] * n[2];
                    if (v_approach > 0.0f && beta_contact > 0.0f) {
                        const float v_cm_n = v_cm[0] * n[0] + v_cm[1] * n[1] + v_cm[2] * n[2];
                        const float eff_rest = rest_c * (1.0f - alpha_weld);
                        const float v_norm = v_cm_n - eff_rest * v_approach;
                        const float v_star_n = c_v[r][0] * n[0] + c_v[r][1] * n[1] + c_v[r][2] * n[2];
                        float v_tang[3], v_cm_tang[3], v_slip[3];
                        for (int d = 0; d < 3; ++d) {
                            v_tang[d] = c_v[r][d] - v_star_n * n[d];
                            v_cm_tang[d] = v_cm[d] - v_cm_n * n[d];
                            v_slip[d] = v_tang[d] - v_cm_tang[d];
                        }
                        const float slip_speed = sqrtf(v_slip[0] * v_slip[0] + v_slip[1] * v_slip[1] + v_slip[2] * v_slip[2]);
                        const float max_friction_dv = eff_friction_c * v_approach;
                        float v_tang_corr[3];
                        if (slip_speed <= max_friction_dv || slip_speed < 1.0e-7f) {
                            for (int d = 0; d < 3; ++d) v_tang_corr[d] = v_cm_tang[d];
                        } else {
                            const float factor = (eff_friction_c > 0.0f) ? (1.0f - max_friction_dv / slip_speed) : 1.0f;
                            for (int d = 0; d < 3; ++d) v_tang_corr[d] = v_cm_tang[d] + factor * v_slip[d];
                        }
                        if (alpha_weld > 0.0f) {
                            for (int d = 0; d < 3; ++d) v_tang_corr[d] = (1.0f - alpha_weld) * v_tang_corr[d] + alpha_weld * v_cm_tang[d];
                        }
                        for (int d = 0; d < 3; ++d) {
                            const float v_bard = v_norm * n[d] + v_tang_corr[d];
                            c_corr[r][d] = c_v[r][d] + beta_contact * (v_bard - c_v[r][d]);
                        }
                    }
                    if (alpha_weld > 0.0f) {
                        for (int d = 0; d < 3; ++d) c_corr[r][d] += alpha_weld * (v_cm[d] - c_corr[r][d]);
                    }
                } else if (beta_contact > 0.0f) {
                    for (int d = 0; d < 3; ++d) c_corr[r][d] = c_v[r][d] + beta_contact * (v_cm[d] - c_v[r][d]);
                    if (alpha_weld > 0.0f) {
                        for (int d = 0; d < 3; ++d) c_corr[r][d] += alpha_weld * (v_cm[d] - c_corr[r][d]);
                    }
                }
            }
            if (n_cl >= 2) {
                double R_cl[3] = {0.0, 0.0, 0.0};
                double m_cl_d = 0.0;
                for (int r = 0; r < num_materials; ++r) {
                    if (c_mass[r] <= 1.0e-20f) continue;
                    const double md = static_cast<double>(c_mass[r]);
                    m_cl_d += md;
                    for (int d = 0; d < 3; ++d)
                        R_cl[d] += md * (static_cast<double>(c_corr[r][d]) - static_cast<double>(c_v[r][d]));
                }
                if (m_cl_d > 1.0e-20 && (R_cl[0] != 0.0 || R_cl[1] != 0.0 || R_cl[2] != 0.0)) {
                    const float dv_shift[3] = {
                        static_cast<float>(R_cl[0] / m_cl_d),
                        static_cast<float>(R_cl[1] / m_cl_d),
                        static_cast<float>(R_cl[2] / m_cl_d)
                    };
                    for (int r = 0; r < num_materials; ++r) {
                        if (c_mass[r] <= 1.0e-20f) continue;
                        for (int d = 0; d < 3; ++d) c_corr[r][d] -= dv_shift[d];
                    }
                }
            }

            // Write back: every member of a cluster receives the cluster's corrected velocity
            double ke_tie_bard_d = 0.0, ke_tie_bc_d = 0.0, px_tie_bard_d = 0.0, px_tie_bc_d = 0.0;
            for (int m = 0; m < num_materials; ++m) {
                const size_t mn = row(m);
                if (!((present >> m) & 1u)) {
                    d_mat_v[mn * 3 + 0] = 0.0f; d_mat_v[mn * 3 + 1] = 0.0f; d_mat_v[mn * 3 + 2] = 0.0f;
                    if (d_mat_dv) { d_mat_dv[mn * 3 + 0] = 0.0f; d_mat_dv[mn * 3 + 1] = 0.0f; d_mat_dv[mn * 3 + 2] = 0.0f; }
                    continue;
                }
                const int r = find_root(m);
                float vc[3] = {c_corr[r][0], c_corr[r][1], c_corr[r][2]};
                if (d_diag_energy_cum != nullptr) {
                    double m_d = static_cast<double>(f_mass[m]);
                    ke_tie_bard_d += 0.5 * m_d * (static_cast<double>(vc[0]) * vc[0] + static_cast<double>(vc[1]) * vc[1] + static_cast<double>(vc[2]) * vc[2]);
                    px_tie_bard_d += m_d * static_cast<double>(vc[0]);
                }
                if (enable_frictional_heating && n_cl > 1) {
                    float b = 0.0f, a_ = 0.0f;
                    for (int d = 0; d < 3; ++d) {
                        b += (f_v[m][d] - v_cm[d]) * (f_v[m][d] - v_cm[d]);
                        a_ += (vc[d] - v_cm[d]) * (vc[d] - v_cm[d]);
                    }
                    if (b > a_) E_fric_node += 0.5f * f_mass[m] * (b - a_);
                }
                applyBC(vc[0], vc[1], vc[2]);
                if (d_diag_energy_cum != nullptr) {
                    double m_d = static_cast<double>(f_mass[m]);
                    ke_tie_bc_d += 0.5 * m_d * (static_cast<double>(vc[0]) * vc[0] + static_cast<double>(vc[1]) * vc[1] + static_cast<double>(vc[2]) * vc[2]);
                    px_tie_bc_d += m_d * static_cast<double>(vc[0]);
                }
                d_mat_v[mn * 3 + 0] = vc[0]; d_mat_v[mn * 3 + 1] = vc[1]; d_mat_v[mn * 3 + 2] = vc[2];
                if (d_mat_dv) {
                    d_mat_dv[mn * 3 + 0] = vc[0] - d_mat_dv[mn * 3 + 0];
                    d_mat_dv[mn * 3 + 1] = vc[1] - d_mat_dv[mn * 3 + 1];
                    d_mat_dv[mn * 3 + 2] = vc[2] - d_mat_dv[mn * 3 + 2];
                }
            }
            if (d_diag_energy_cum != nullptr) {
                double de_bt = ke_star_mm_d - ke_tie_bard_d;
                double de_bc = ke_tie_bard_d - ke_tie_bc_d;
                double dp_bt = px_tie_bard_d - px_star_mm_d;
                double dp_bc = px_tie_bc_d - px_tie_bard_d;
                if (de_bt != 0.0) atomicAdd(&d_diag_energy_cum[6], de_bt);
                if (de_bc != 0.0) atomicAdd(&d_diag_energy_cum[7], de_bc);
                if (dp_bt != 0.0) atomicAdd(&d_diag_energy_cum[(n_cl <= 2) ? 16 : 17], dp_bt);
                if (dp_bc != 0.0) atomicAdd(&d_diag_energy_cum[18], dp_bc);
            }
            if (enable_frictional_heating && E_fric_node > 0.0f && node.m > 1.0e-20f) node.q_fric = E_fric_node / node.m;
            float tp0 = p_cm[0], tp1 = p_cm[1], tp2 = p_cm[2];
            applyBC(tp0, tp1, tp2);
            node.p[0] = tp0; node.p[1] = tp1; node.p[2] = tp2;
            return;
        }
    }

    double dE_norm_node = 0.0, dE_fric_diag_node = 0.0, dE_degen_node = 0.0, dw_fbard_node = 0.0;
    double ke_post_bard_d = 0.0, ke_post_bc_d = 0.0, px_post_bard_d = 0.0, px_post_bc_d = 0.0;
    unsigned int obj_present_mask = 0u;
    double core_dp_bard_node = 0.0, core_de_bard_node = 0.0;
    unsigned int c_app = 0, c_sep = 0, c_degen = 0, c_stick = 0, c_slip = 0, c_weld = 0;

    for (int m = 0; m < num_materials; ++m) {
        size_t mn_idx = row(m);
        float mat_mass = d_mat_m[mn_idx];
        if (mat_mass <= 1.0e-20f) {
            d_mat_v[mn_idx * 3 + 0] = 0.0f;
            d_mat_v[mn_idx * 3 + 1] = 0.0f;
            d_mat_v[mn_idx * 3 + 2] = 0.0f;
            if (d_mat_dv) {
                d_mat_dv[mn_idx * 3 + 0] = 0.0f;
                d_mat_dv[mn_idx * 3 + 1] = 0.0f;
                d_mat_dv[mn_idx * 3 + 2] = 0.0f;
            }
            continue;
        }

        // Fluid/gas interfaces experience zero Coulomb friction along boundaries
        float eff_friction = any_fluid ? 0.0f : friction;

        float inv_m = 1.0f / mat_mass;
        float v_star[3] = {d_mat_p[mn_idx * 3 + 0] * inv_m,
                           d_mat_p[mn_idx * 3 + 1] * inv_m,
                           d_mat_p[mn_idx * 3 + 2] * inv_m};

        float v_corr[3] = {v_star[0], v_star[1], v_star[2]};

        float gm_x, gm_y, gm_z;
        compute_iso_grad(m, gm_x, gm_y, gm_z);
        const float s_fac = mat_stiff_over_rho(m);
        const float S_m[3] = {
            s_fac * gm_x,
            s_fac * gm_y,
            s_fac * gm_z
        };
        float m_other = m_cm - mat_mass;
        float G_m[3];
        if (m_other > 1.0e-20f) {
            float inv_m_other = 1.0f / m_other;
            G_m[0] = S_m[0] - (G_weighted_total[0] - mat_mass * S_m[0]) * inv_m_other;
            G_m[1] = S_m[1] - (G_weighted_total[1] - mat_mass * S_m[1]) * inv_m_other;
            G_m[2] = S_m[2] - (G_weighted_total[2] - mat_mass * S_m[2]) * inv_m_other;
        } else {
            float inv_other = 1.0f / static_cast<float>(sig_count - 1);
            float factor_self = static_cast<float>(sig_count) * inv_other;
            G_m[0] = factor_self * S_m[0] - inv_other * G_unit_sum[0];
            G_m[1] = factor_self * S_m[1] - inv_other * G_unit_sum[1];
            G_m[2] = factor_self * S_m[2] - inv_other * G_unit_sum[2];
        }
        float glen = sqrtf(G_m[0] * G_m[0] + G_m[1] * G_m[1] + G_m[2] * G_m[2]);

        if (glen > grad_thresh_s) {
            float inv_g = 1.0f / glen;
            float n[3] = {G_m[0] * inv_g, G_m[1] * inv_g, G_m[2] * inv_g};

            float v_rel[3] = {v_star[0] - v_cm[0], v_star[1] - v_cm[1], v_star[2] - v_cm[2]};
            float v_approach = v_rel[0] * n[0] + v_rel[1] * n[1] + v_rel[2] * n[2];

            if (v_approach > 0.0f && beta_contact > 0.0f) {
                c_app++;
                float v_cm_n = v_cm[0] * n[0] + v_cm[1] * n[1] + v_cm[2] * n[2];
                float eff_rest = rest * (1.0f - alpha_weld);
                float v_norm = v_cm_n - eff_rest * v_approach;

                float v_star_n = v_star[0] * n[0] + v_star[1] * n[1] + v_star[2] * n[2];
                float v_tang[3] = {v_star[0] - v_star_n * n[0],
                                   v_star[1] - v_star_n * n[1],
                                   v_star[2] - v_star_n * n[2]};
                float v_cm_tang[3] = {v_cm[0] - v_cm_n * n[0],
                                      v_cm[1] - v_cm_n * n[1],
                                      v_cm[2] - v_cm_n * n[2]};

                float v_slip[3] = {v_tang[0] - v_cm_tang[0],
                                   v_tang[1] - v_cm_tang[1],
                                   v_tang[2] - v_cm_tang[2]};
                float slip_speed = sqrtf(v_slip[0] * v_slip[0] + v_slip[1] * v_slip[1] + v_slip[2] * v_slip[2]);

                float max_friction_dv = eff_friction * v_approach;
                float v_tang_corr[3];
                if (slip_speed <= max_friction_dv || slip_speed < 1.0e-7f) {
                    c_stick++;
                    v_tang_corr[0] = v_cm_tang[0];
                    v_tang_corr[1] = v_cm_tang[1];
                    v_tang_corr[2] = v_cm_tang[2];
                } else {
                    c_slip++;
                    float factor = (eff_friction > 0.0f) ? (1.0f - max_friction_dv / slip_speed) : 1.0f;
                    v_tang_corr[0] = v_cm_tang[0] + factor * v_slip[0];
                    v_tang_corr[1] = v_cm_tang[1] + factor * v_slip[1];
                    v_tang_corr[2] = v_cm_tang[2] + factor * v_slip[2];
                }

                if (alpha_weld > 0.0f) {
                    c_weld++;
                    v_tang_corr[0] = (1.0f - alpha_weld) * v_tang_corr[0] + alpha_weld * v_cm_tang[0];
                    v_tang_corr[1] = (1.0f - alpha_weld) * v_tang_corr[1] + alpha_weld * v_cm_tang[1];
                    v_tang_corr[2] = (1.0f - alpha_weld) * v_tang_corr[2] + alpha_weld * v_cm_tang[2];
                }

                float v_bard[3] = {v_norm * n[0] + v_tang_corr[0],
                                   v_norm * n[1] + v_tang_corr[1],
                                   v_norm * n[2] + v_tang_corr[2]};
                v_corr[0] = v_star[0] + beta_contact * (v_bard[0] - v_star[0]);
                v_corr[1] = v_star[1] + beta_contact * (v_bard[1] - v_star[1]);
                v_corr[2] = v_star[2] + beta_contact * (v_bard[2] - v_star[2]);

                if (d_diag_energy_cum != nullptr) {
                    float vn_after = v_corr[0] * n[0] + v_corr[1] * n[1] + v_corr[2] * n[2];
                    float dvn0 = v_star_n - v_cm_n;
                    float dvn1 = vn_after - v_cm_n;
                    dE_norm_node += 0.5 * static_cast<double>(mat_mass) * static_cast<double>(dvn0 * dvn0 - dvn1 * dvn1);
                    float vt_after[3] = {v_corr[0] - vn_after * n[0] - v_cm_tang[0],
                                         v_corr[1] - vn_after * n[1] - v_cm_tang[1],
                                         v_corr[2] - vn_after * n[2] - v_cm_tang[2]};
                    float dvt0_sq = v_slip[0] * v_slip[0] + v_slip[1] * v_slip[1] + v_slip[2] * v_slip[2];
                    float dvt1_sq = vt_after[0] * vt_after[0] + vt_after[1] * vt_after[1] + vt_after[2] * vt_after[2];
                    dE_fric_diag_node += 0.5 * static_cast<double>(mat_mass) * static_cast<double>(dvt0_sq - dvt1_sq);
                }
            } else if (beta_contact > 0.0f) {
                c_sep++;
            }
            if (alpha_weld > 0.0f) {
                v_corr[0] += alpha_weld * (v_cm[0] - v_corr[0]);
                v_corr[1] += alpha_weld * (v_cm[1] - v_corr[1]);
                v_corr[2] += alpha_weld * (v_cm[2] - v_corr[2]);
            }
        } else {
            if (beta_contact > 0.0f) {
                c_degen++;
                // Degenerate surface normal: materials are co-located in cell.
                // Move together at center of mass velocity to conserve total momentum
                v_corr[0] = v_star[0] + beta_contact * (v_cm[0] - v_star[0]);
                v_corr[1] = v_star[1] + beta_contact * (v_cm[1] - v_star[1]);
                v_corr[2] = v_star[2] + beta_contact * (v_cm[2] - v_star[2]);
                if (d_diag_energy_cum != nullptr) {
                    float dv0_sq = (v_star[0] - v_cm[0]) * (v_star[0] - v_cm[0]) +
                                   (v_star[1] - v_cm[1]) * (v_star[1] - v_cm[1]) +
                                   (v_star[2] - v_cm[2]) * (v_star[2] - v_cm[2]);
                    float dv1_sq = (v_corr[0] - v_cm[0]) * (v_corr[0] - v_cm[0]) +
                                   (v_corr[1] - v_cm[1]) * (v_corr[1] - v_cm[1]) +
                                   (v_corr[2] - v_cm[2]) * (v_corr[2] - v_cm[2]);
                    dE_degen_node += 0.5 * static_cast<double>(mat_mass) * static_cast<double>(dv0_sq - dv1_sq);
                }
            }
            if (alpha_weld > 0.0f) {
                v_corr[0] += alpha_weld * (v_cm[0] - v_corr[0]);
                v_corr[1] += alpha_weld * (v_cm[1] - v_corr[1]);
                v_corr[2] += alpha_weld * (v_cm[2] - v_corr[2]);
            }
        }
        if (sig_count >= 3) {
            d_mat_v[mn_idx * 3 + 0] = v_corr[0];
            d_mat_v[mn_idx * 3 + 1] = v_corr[1];
            d_mat_v[mn_idx * 3 + 2] = v_corr[2];
            continue;
        }

        if (d_diag_energy_cum != nullptr) {
            double m_d = static_cast<double>(mat_mass);
            double ke_star_m = 0.5 * m_d * (static_cast<double>(v_star[0]) * v_star[0] + static_cast<double>(v_star[1]) * v_star[1] + static_cast<double>(v_star[2]) * v_star[2]);
            double ke_bard_m = 0.5 * m_d * (static_cast<double>(v_corr[0]) * v_corr[0] + static_cast<double>(v_corr[1]) * v_corr[1] + static_cast<double>(v_corr[2]) * v_corr[2]);
            double px_star_m = m_d * static_cast<double>(v_star[0]);
            double px_bard_m = m_d * static_cast<double>(v_corr[0]);
            double de_b_m = ke_star_m - ke_bard_m;
            double dp_b_m = px_bard_m - px_star_m;
            ke_post_bard_d += ke_bard_m;
            px_post_bard_d += px_bard_m;
            int raw_oid = d_mat_to_obj ? d_mat_to_obj[m] : (m + 1);
            int oid = (raw_oid >= 0 && raw_oid < MPM_DIAG_MAX_OBJS) ? raw_oid : 0;
            obj_present_mask |= (1u << oid);
            if (oid == 1) {
                core_dp_bard_node += dp_b_m;
                core_de_bard_node += de_b_m;
            }
            if (de_b_m != 0.0) atomicAdd(&d_diag_energy_cum[MPM_DIAG_OBJ_ECUM_BASE + oid * MPM_DIAG_OBJ_ECUM_STRIDE + 1], de_b_m);
            if (dp_b_m != 0.0) {
                atomicAdd(&d_diag_energy_cum[MPM_DIAG_OBJ_ECUM_BASE + oid * MPM_DIAG_OBJ_ECUM_STRIDE + ((sig_count <= 2) ? 4 : 5)], dp_b_m);
                if (sig_count >= 3) {
                    if (oid == 2) atomicAdd(&d_diag_energy_cum[MPM_DIAG_CORE_PARTNER_BASE + 13], dp_b_m);
                    else if (oid == 5) atomicAdd(&d_diag_energy_cum[MPM_DIAG_CORE_PARTNER_BASE + 14], dp_b_m);
                    else if (oid == 3 || oid == 4) atomicAdd(&d_diag_energy_cum[MPM_DIAG_CORE_PARTNER_BASE + 15], dp_b_m);
                }
            }
        }

        if (enable_frictional_heating) {
            float v_rel_before_sq = (v_star[0] - v_cm[0]) * (v_star[0] - v_cm[0]) +
                                    (v_star[1] - v_cm[1]) * (v_star[1] - v_cm[1]) +
                                    (v_star[2] - v_cm[2]) * (v_star[2] - v_cm[2]);
            float v_rel_after_sq = (v_corr[0] - v_cm[0]) * (v_corr[0] - v_cm[0]) +
                                   (v_corr[1] - v_cm[1]) * (v_corr[1] - v_cm[1]) +
                                   (v_corr[2] - v_cm[2]) * (v_corr[2] - v_cm[2]);
            if (v_rel_before_sq > v_rel_after_sq) {
                E_fric_node += 0.5f * mat_mass * (v_rel_before_sq - v_rel_after_sq);
            }
        }

        const float vx_pre_bc = v_corr[0];
        applyBC(v_corr[0], v_corr[1], v_corr[2]);

        if (d_diag_energy_cum != nullptr) {
            double m_d = static_cast<double>(mat_mass);
            ke_post_bc_d += 0.5 * m_d * (static_cast<double>(v_corr[0]) * v_corr[0] + static_cast<double>(v_corr[1]) * v_corr[1] + static_cast<double>(v_corr[2]) * v_corr[2]);
            px_post_bc_d += m_d * static_cast<double>(v_corr[0]);
            if (d_mat_dv) {
                double df0 = m_d * (static_cast<double>(v_star[0]) - static_cast<double>(d_mat_dv[mn_idx * 3 + 0]));
                double df1 = m_d * (static_cast<double>(v_star[1]) - static_cast<double>(d_mat_dv[mn_idx * 3 + 1]));
                double df2 = m_d * (static_cast<double>(v_star[2]) - static_cast<double>(d_mat_dv[mn_idx * 3 + 2]));
                dw_fbard_node += -(df0 * (static_cast<double>(v_corr[0]) - static_cast<double>(v_star[0])) +
                                   df1 * (static_cast<double>(v_corr[1]) - static_cast<double>(v_star[1])) +
                                   df2 * (static_cast<double>(v_corr[2]) - static_cast<double>(v_star[2])));
            }
            double dp_bc_m = m_d * (static_cast<double>(v_corr[0]) - static_cast<double>(vx_pre_bc));
            if (dp_bc_m != 0.0) {
                int raw_oid = d_mat_to_obj ? d_mat_to_obj[m] : (m + 1);
                int oid = (raw_oid >= 0 && raw_oid < MPM_DIAG_MAX_OBJS) ? raw_oid : 0;
                atomicAdd(&d_diag_energy_cum[MPM_DIAG_OBJ_ECUM_BASE + oid * MPM_DIAG_OBJ_ECUM_STRIDE + 6], dp_bc_m);
            }
        }

        d_mat_v[mn_idx * 3 + 0] = v_corr[0];
        d_mat_v[mn_idx * 3 + 1] = v_corr[1];
        d_mat_v[mn_idx * 3 + 2] = v_corr[2];
        if (d_mat_dv) {
            d_mat_dv[mn_idx * 3 + 0] = v_corr[0] - d_mat_dv[mn_idx * 3 + 0];
            d_mat_dv[mn_idx * 3 + 1] = v_corr[1] - d_mat_dv[mn_idx * 3 + 1];
            d_mat_dv[mn_idx * 3 + 2] = v_corr[2] - d_mat_dv[mn_idx * 3 + 2];
        }
    }

    if (sig_count >= 3) {
        double R_pf[3] = {0.0, 0.0, 0.0};
        double m_pf_d = 0.0;
        for (int m = 0; m < num_materials; ++m) {
            const size_t mn_idx = row(m);
            const float mat_mass = d_mat_m[mn_idx];
            if (mat_mass <= 1.0e-20f) continue;
            const double md = static_cast<double>(mat_mass);
            m_pf_d += md;
            for (int d = 0; d < 3; ++d)
                R_pf[d] += md * static_cast<double>(d_mat_v[mn_idx * 3 + d]) - static_cast<double>(d_mat_p[mn_idx * 3 + d]);
        }
        const float dv_shift[3] = {
            (m_pf_d > 1.0e-20) ? static_cast<float>(R_pf[0] / m_pf_d) : 0.0f,
            (m_pf_d > 1.0e-20) ? static_cast<float>(R_pf[1] / m_pf_d) : 0.0f,
            (m_pf_d > 1.0e-20) ? static_cast<float>(R_pf[2] / m_pf_d) : 0.0f
        };
        for (int m = 0; m < num_materials; ++m) {
            const size_t mn_idx = row(m);
            const float mat_mass = d_mat_m[mn_idx];
            if (mat_mass <= 1.0e-20f) continue;
            const float inv_m = 1.0f / mat_mass;
            const float v_star[3] = {d_mat_p[mn_idx * 3 + 0] * inv_m, d_mat_p[mn_idx * 3 + 1] * inv_m, d_mat_p[mn_idx * 3 + 2] * inv_m};
            float v_corr[3] = {d_mat_v[mn_idx * 3 + 0] - dv_shift[0], d_mat_v[mn_idx * 3 + 1] - dv_shift[1], d_mat_v[mn_idx * 3 + 2] - dv_shift[2]};
            if (d_diag_energy_cum != nullptr) {
                double m_d = static_cast<double>(mat_mass);
                double ke_star_m = 0.5 * m_d * (static_cast<double>(v_star[0]) * v_star[0] + static_cast<double>(v_star[1]) * v_star[1] + static_cast<double>(v_star[2]) * v_star[2]);
                double ke_bard_m = 0.5 * m_d * (static_cast<double>(v_corr[0]) * v_corr[0] + static_cast<double>(v_corr[1]) * v_corr[1] + static_cast<double>(v_corr[2]) * v_corr[2]);
                double px_star_m = m_d * static_cast<double>(v_star[0]);
                double px_bard_m = m_d * static_cast<double>(v_corr[0]);
                double de_b_m = ke_star_m - ke_bard_m;
                double dp_b_m = px_bard_m - px_star_m;
                ke_post_bard_d += ke_bard_m;
                px_post_bard_d += px_bard_m;
                int raw_oid = d_mat_to_obj ? d_mat_to_obj[m] : (m + 1);
                int oid = (raw_oid >= 0 && raw_oid < MPM_DIAG_MAX_OBJS) ? raw_oid : 0;
                obj_present_mask |= (1u << oid);
                if (oid == 1) { core_dp_bard_node += dp_b_m; core_de_bard_node += de_b_m; }
                if (de_b_m != 0.0) atomicAdd(&d_diag_energy_cum[MPM_DIAG_OBJ_ECUM_BASE + oid * MPM_DIAG_OBJ_ECUM_STRIDE + 1], de_b_m);
                if (dp_b_m != 0.0) {
                    atomicAdd(&d_diag_energy_cum[MPM_DIAG_OBJ_ECUM_BASE + oid * MPM_DIAG_OBJ_ECUM_STRIDE + 5], dp_b_m);
                    if (oid == 2) atomicAdd(&d_diag_energy_cum[MPM_DIAG_CORE_PARTNER_BASE + 13], dp_b_m);
                    else if (oid == 5) atomicAdd(&d_diag_energy_cum[MPM_DIAG_CORE_PARTNER_BASE + 14], dp_b_m);
                    else if (oid == 3 || oid == 4) atomicAdd(&d_diag_energy_cum[MPM_DIAG_CORE_PARTNER_BASE + 15], dp_b_m);
                }
            }
            if (enable_frictional_heating) {
                float v_rel_before_sq = (v_star[0] - v_cm[0]) * (v_star[0] - v_cm[0]) + (v_star[1] - v_cm[1]) * (v_star[1] - v_cm[1]) + (v_star[2] - v_cm[2]) * (v_star[2] - v_cm[2]);
                float v_rel_after_sq = (v_corr[0] - v_cm[0]) * (v_corr[0] - v_cm[0]) + (v_corr[1] - v_cm[1]) * (v_corr[1] - v_cm[1]) + (v_corr[2] - v_cm[2]) * (v_corr[2] - v_cm[2]);
                if (v_rel_before_sq > v_rel_after_sq) E_fric_node += 0.5f * mat_mass * (v_rel_before_sq - v_rel_after_sq);
            }
            const float vx_pre_bc = v_corr[0];
            applyBC(v_corr[0], v_corr[1], v_corr[2]);
            if (d_diag_energy_cum != nullptr) {
                double m_d = static_cast<double>(mat_mass);
                ke_post_bc_d += 0.5 * m_d * (static_cast<double>(v_corr[0]) * v_corr[0] + static_cast<double>(v_corr[1]) * v_corr[1] + static_cast<double>(v_corr[2]) * v_corr[2]);
                px_post_bc_d += m_d * static_cast<double>(v_corr[0]);
                if (d_mat_dv) {
                    double df0 = m_d * (static_cast<double>(v_star[0]) - static_cast<double>(d_mat_dv[mn_idx * 3 + 0]));
                    double df1 = m_d * (static_cast<double>(v_star[1]) - static_cast<double>(d_mat_dv[mn_idx * 3 + 1]));
                    double df2 = m_d * (static_cast<double>(v_star[2]) - static_cast<double>(d_mat_dv[mn_idx * 3 + 2]));
                    dw_fbard_node += -(df0 * (static_cast<double>(v_corr[0]) - static_cast<double>(v_star[0])) +
                                       df1 * (static_cast<double>(v_corr[1]) - static_cast<double>(v_star[1])) +
                                       df2 * (static_cast<double>(v_corr[2]) - static_cast<double>(v_star[2])));
                }
                double dp_bc_m = m_d * (static_cast<double>(v_corr[0]) - static_cast<double>(vx_pre_bc));
                if (dp_bc_m != 0.0) {
                    int raw_oid = d_mat_to_obj ? d_mat_to_obj[m] : (m + 1);
                    int oid = (raw_oid >= 0 && raw_oid < MPM_DIAG_MAX_OBJS) ? raw_oid : 0;
                    atomicAdd(&d_diag_energy_cum[MPM_DIAG_OBJ_ECUM_BASE + oid * MPM_DIAG_OBJ_ECUM_STRIDE + 6], dp_bc_m);
                }
            }
            d_mat_v[mn_idx * 3 + 0] = v_corr[0];
            d_mat_v[mn_idx * 3 + 1] = v_corr[1];
            d_mat_v[mn_idx * 3 + 2] = v_corr[2];
            if (d_mat_dv) {
                d_mat_dv[mn_idx * 3 + 0] = v_corr[0] - d_mat_dv[mn_idx * 3 + 0];
                d_mat_dv[mn_idx * 3 + 1] = v_corr[1] - d_mat_dv[mn_idx * 3 + 1];
                d_mat_dv[mn_idx * 3 + 2] = v_corr[2] - d_mat_dv[mn_idx * 3 + 2];
            }
        }
    }

    if (d_diag_energy_cum != nullptr) {
        if (dE_norm_node != 0.0) atomicAdd(&d_diag_energy_cum[1], dE_norm_node);
        if (dE_fric_diag_node != 0.0) atomicAdd(&d_diag_energy_cum[2], dE_fric_diag_node);
        if (dE_degen_node != 0.0) atomicAdd(&d_diag_energy_cum[3], dE_degen_node);
        double de_bt = ke_star_mm_d - ke_post_bard_d;
        double de_bc = ke_post_bard_d - ke_post_bc_d;
        double dp_bt = px_post_bard_d - px_star_mm_d;
        double dp_bc = px_post_bc_d - px_post_bard_d;
        if (de_bt != 0.0) atomicAdd(&d_diag_energy_cum[6], de_bt);
        if (de_bc != 0.0) atomicAdd(&d_diag_energy_cum[7], de_bc);
        if (dp_bt != 0.0) atomicAdd(&d_diag_energy_cum[(sig_count <= 2) ? 16 : 17], dp_bt);
        if (dp_bc != 0.0) atomicAdd(&d_diag_energy_cum[18], dp_bc);
        if (dw_fbard_node != 0.0) atomicAdd(&d_diag_energy_cum[MPM_DIAG_WBARD_BASE + 9], dw_fbard_node);
        if ((obj_present_mask & (1u << 1)) != 0u) {
            if (sig_count == 2) {
                unsigned int others = obj_present_mask & ~(1u << 1);
                int poid = (others != 0u) ? (__ffs(static_cast<int>(others)) - 1) : 1;
                if (core_dp_bard_node != 0.0) atomicAdd(&d_diag_energy_cum[MPM_DIAG_CORE_PARTNER_BASE + poid], core_dp_bard_node);
                if (core_de_bard_node != 0.0) atomicAdd(&d_diag_energy_cum[MPM_DIAG_CORE_PARTNER_BASE + 11], core_de_bard_node);
            } else if (sig_count >= 3) {
                int cslot = 10;
                if ((obj_present_mask & ((1u << 2) | (1u << 5))) == ((1u << 2) | (1u << 5)) && (obj_present_mask & (1u << 4)) == 0u) cslot = 8;
                else if ((obj_present_mask & ((1u << 2) | (1u << 4))) == ((1u << 2) | (1u << 4))) cslot = 9;
                if (core_dp_bard_node != 0.0) atomicAdd(&d_diag_energy_cum[MPM_DIAG_CORE_PARTNER_BASE + cslot], core_dp_bard_node);
                if (core_de_bard_node != 0.0) atomicAdd(&d_diag_energy_cum[MPM_DIAG_CORE_PARTNER_BASE + 12], core_de_bard_node);
            }
        }
    }
    if (d_diag_contact_step != nullptr) {
        if (c_app) atomicAdd(&d_diag_contact_step[5], static_cast<unsigned long long>(c_app));
        if (c_sep) atomicAdd(&d_diag_contact_step[6], static_cast<unsigned long long>(c_sep));
        if (c_degen) atomicAdd(&d_diag_contact_step[7], static_cast<unsigned long long>(c_degen));
        if (c_stick) atomicAdd(&d_diag_contact_step[8], static_cast<unsigned long long>(c_stick));
        if (c_slip) atomicAdd(&d_diag_contact_step[9], static_cast<unsigned long long>(c_slip));
        if (c_weld) atomicAdd(&d_diag_contact_step[10], static_cast<unsigned long long>(c_weld));
    }

    if (enable_frictional_heating && E_fric_node > 0.0f && node.m > 1.0e-20f) {
        node.q_fric = E_fric_node / node.m;
    }

    float p0 = p_cm[0], p1 = p_cm[1], p2 = p_cm[2];
    applyBC(p0, p1, p2);
    node.p[0] = p0;
    node.p[1] = p1;
    node.p[2] = p2;
}

__global__ void kernel_smooth_plastic_strain_3d(
    const MPMGridNode3D* grid_in, float* plastic_strain_out,
    int nx, int ny, int nz,
    float dx, float dy, float dz, float R_nl,
    const uint64_t* active_nodes, int num_active,
    MPMGridView3D gv = {},
    const int* d_mat_tag = nullptr)
{
    size_t logical_idx;
    if (active_nodes && num_active > 0) {
        int t_idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (t_idx >= num_active) return;
        logical_idx = static_cast<size_t>(active_nodes[t_idx]);
    } else {
        logical_idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (logical_idx >= static_cast<size_t>(nx) * ny * nz) return;
    }

    const long long slot_ll = (gv.nx > 0) ? gv.slotIndexFromLogical(logical_idx) : static_cast<long long>(logical_idx);
    if (slot_ll < 0) return;

    const float ep_center = grid_in[slot_ll].plastic_strain;
    plastic_strain_out[slot_ll] = ep_center;
    if (grid_in[slot_ll].m_solid <= 1.0e-20f) return;

    // Strict multi-material isolation: do not smear plastic strain across contact boundaries
    const int my_tag = d_mat_tag ? d_mat_tag[slot_ll] : 0;
    if (d_mat_tag && my_tag < 0) return;

    const float min_h = fminf(dx, fminf(dy, dz));
    const float R_eff = fmaxf(R_nl, 1.25f * min_h);
    const float R_eff2 = R_eff * R_eff;
    const float inv_2sigma2 = 2.0f / R_eff2; // sigma = 0.5 * R_eff
    const int rad = (R_eff > 1.65f * min_h) ? 2 : 1;

    const size_t nyz = static_cast<size_t>(ny) * static_cast<size_t>(nz);
    int i = static_cast<int>(logical_idx / nyz);
    size_t rem = logical_idx - static_cast<size_t>(i) * nyz;
    int j = static_cast<int>(rem / static_cast<size_t>(nz));
    int k = static_cast<int>(rem - static_cast<size_t>(j) * static_cast<size_t>(nz));

    const float m_center = grid_in[slot_ll].m_solid;
    float sum_ep = m_center * ep_center;
    float weight_sum = m_center;

    for (int di = -rad; di <= rad; ++di) {
        const int ni = i + di;
        if (ni < 0 || ni >= nx) continue;
        const float rx2 = (static_cast<float>(di) * dx) * (static_cast<float>(di) * dx);
        if (rx2 > R_eff2) continue;
        for (int dj = -rad; dj <= rad; ++dj) {
            const int nj = j + dj;
            if (nj < 0 || nj >= ny) continue;
            const float rxy2 = rx2 + (static_cast<float>(dj) * dy) * (static_cast<float>(dj) * dy);
            if (rxy2 > R_eff2) continue;
            for (int dk = -rad; dk <= rad; ++dk) {
                if (di == 0 && dj == 0 && dk == 0) continue;
                const int nk = k + dk;
                if (nk < 0 || nk >= nz) continue;
                const float r2 = rxy2 + (static_cast<float>(dk) * dz) * (static_cast<float>(dk) * dz);
                if (r2 > R_eff2) continue;

                const long long n_slot = (gv.nx > 0) ? gv.slotIndex(ni, nj, nk)
                                                     : static_cast<long long>((static_cast<size_t>(ni) * ny + nj) * nz + nk);
                if (n_slot < 0) continue;
                const float m_nb = grid_in[n_slot].m_solid;
                if (m_nb <= 1.0e-20f) continue;
                if (d_mat_tag && d_mat_tag[n_slot] != my_tag) continue;

                const float wm = m_nb * expf(-r2 * inv_2sigma2);
                sum_ep += wm * grid_in[n_slot].plastic_strain;
                weight_sum += wm;
            }
        }
    }
    plastic_strain_out[slot_ll] = (weight_sum > 1.0e-20f) ? (sum_ep / weight_sum) : ep_center;
}

__global__ void kernel_copy_smoothed_plastic_strain_3d(MPMGridNode3D* grid_in, const float* plastic_strain_out, int num_nodes, const uint64_t* active_nodes, int num_active, MPMGridView3D gv = {}) {
    size_t logical_idx;
    if (active_nodes && num_active > 0) {
        int t_idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (t_idx >= num_active) return;
        logical_idx = static_cast<size_t>(active_nodes[t_idx]);
    } else {
        logical_idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        size_t total_logical = (gv.nx > 0) ? (static_cast<size_t>(gv.nx) * gv.ny * gv.nz) : static_cast<size_t>(num_nodes);
        if (logical_idx >= total_logical) return;
    }
    const long long slot_ll = (gv.nx > 0) ? gv.slotIndexFromLogical(logical_idx) : static_cast<long long>(logical_idx);
    if (slot_ll < 0) return;
    if (grid_in[slot_ll].m_solid > 1.0e-20f) {
        grid_in[slot_ll].plastic_strain = plastic_strain_out[slot_ll];
    }
}

__global__ void kernel_thermal_conduction_3d(MPMGridNode3D* grid, int nx, int ny, int nz, float dx, float dy, float dz, float dt, const uint64_t* active_nodes, int num_active, MPMGridView3D gv = {}) {
    (void)dx; (void)dy; (void)dz; (void)dt;
    size_t logical_idx;
    if (active_nodes && num_active > 0) {
        int t_idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (t_idx >= num_active) return;
        logical_idx = static_cast<size_t>(active_nodes[t_idx]);
    } else {
        logical_idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (logical_idx >= static_cast<size_t>(nx) * ny * nz) return;
    }

    const long long slot_ll = (gv.nx > 0) ? gv.slotIndexFromLogical(logical_idx) : static_cast<long long>(logical_idx);
    if (slot_ll < 0) return;

    MPMGridNode3D& node = grid[slot_ll];
    node.dT_cond = 0.0f;
    if (node.m <= 1.0e-20f) return;

    const size_t nyz = static_cast<size_t>(ny) * static_cast<size_t>(nz);
    int i = static_cast<int>(logical_idx / nyz);
    size_t rem = logical_idx - static_cast<size_t>(i) * nyz;
    int j = static_cast<int>(rem / static_cast<size_t>(nz));
    int k = static_cast<int>(rem - static_cast<size_t>(j) * static_cast<size_t>(nz));

    constexpr float Fo_step = 0.05f;
    const float T_i = node.temperature;
    const float m_i = node.m;
    float flux_sum = 0.0f;
    const int di[6] = {-1, 1, 0, 0, 0, 0};
    const int dj[6] = {0, 0, -1, 1, 0, 0};
    const int dk[6] = {0, 0, 0, 0, -1, 1};
    for (int d = 0; d < 6; ++d) {
        int ni = i + di[d];
        int nj = j + dj[d];
        int nk = k + dk[d];
        if (ni >= 0 && ni < nx && nj >= 0 && nj < ny && nk >= 0 && nk < nz) {
            const long long n_slot = (gv.nx > 0) ? gv.slotIndex(ni, nj, nk)
                                                 : static_cast<long long>((static_cast<size_t>(ni) * ny + nj) * nz + nk);
            if (n_slot >= 0) {
                const MPMGridNode3D& nb = grid[n_slot];
                if (nb.m > 1.0e-20f) {
                    float m_harm = (2.0f * m_i * nb.m) / (m_i + nb.m);
                    flux_sum += m_harm * (nb.temperature - T_i);
                }
            }
        }
    }
    node.dT_cond = (Fo_step / m_i) * flux_sum;
}

// Forward declaration of constitutive stress update
__device__ inline void update_particle_stress_constitutive(int p_idx, float dt, const float L[3][3], MPMParticle3DSoA soa, const MaterialTable3D& mat, float ep_smoothed = 0.0f, bool enable_impact_welding = false, float dx_elem = 0.0f, bool is_gimp = false, const float (*L_work)[3] = nullptr, float ke_diss_spec = 0.0f, float p_proj_sup = 0.0f, float p_proj_val = 0.0f, float cell_dx = 0.0f, float cell_dy = 0.0f, float cell_dz = 0.0f);

// Device helper: integrate particle position and enforce domain boundary conditions
__device__ inline void integrate_particle_position_and_bc(
    int p_idx, float dt, float final_vx, float final_vy, float final_vz,
    MPMParticle3DSoA soa, int nx, int ny, int nz,
    float dx, float dy, float dz, float xmin, float ymin, float zmin,
    int bc_x_min, int bc_x_max, int bc_y_min, int bc_y_max, int bc_z_min, int bc_z_max,
    bool is_fluid = false,
    bool is_energetic = false,
    const Blast::ZonalHandoff3DParams& zonal_params = {},
    int* d_boundary_flags = nullptr) {

    float new_x = soa.x[0][p_idx] + dt * final_vx;
    float new_y = soa.x[1][p_idx] + dt * final_vy;
    float new_z = soa.x[2][p_idx] + dt * final_vz;

    if (zonal_params.enabled && (is_fluid || is_energetic)) {
        float dx_rel = new_x - static_cast<float>(zonal_params.center_x);
        float dy_rel = new_y - static_cast<float>(zonal_params.center_y);
        float dz_rel = new_z - static_cast<float>(zonal_params.center_z);
        float r = zonal_params.is_cylinder ? sqrtf(dx_rel * dx_rel + dy_rel * dy_rel)
                                           : sqrtf(dx_rel * dx_rel + dy_rel * dy_rel + dz_rel * dz_rel);
        float R_sleeve = static_cast<float>(zonal_params.sleeve_radius);
        float eff_clip_z_min = fmaxf(static_cast<float>(zonal_params.clip_z_min), zmin);
        float eff_clip_z_max = fminf(static_cast<float>(zonal_params.clip_z_max), zmin + static_cast<float>(nz) * dz);
        bool out_of_z = (new_z <= eff_clip_z_min || new_z >= eff_clip_z_max);
        if (r >= R_sleeve || out_of_z) {
            if (d_boundary_flags) d_boundary_flags[1] = 1;
            if (soa.state) soa.state[p_idx] = 2; // STATE_TERMINATED / Clean absorption into Eulerian domain
            soa.m[p_idx] = 0.0f;
            soa.v[0][p_idx] = 0.0f; soa.v[1][p_idx] = 0.0f; soa.v[2][p_idx] = 0.0f;
            if (soa.B[0][0]) {
                for (int r_i = 0; r_i < 3; ++r_i) {
                    for (int c_i = 0; c_i < 3; ++c_i) {
                        soa.B[r_i][c_i][p_idx] = 0.0f;
                    }
                }
            }
            for (int k_i = 0; k_i < 6; ++k_i) {
                soa.sigma_voigt[k_i][p_idx] = 0.0f;
            }
            return;
        }
    }

    float min_x = xmin;
    float max_x = xmin + static_cast<float>(nx) * dx;
    float min_y = ymin;
    float max_y = ymin + static_cast<float>(ny) * dy;
    float min_z = zmin;
    float max_z = zmin + static_cast<float>(nz) * dz;

    // Detect if particle hits a Terminate boundary (bc == 3), which terminates the entire simulation
    bool hit_terminate_bc = ((new_x < min_x && bc_x_min == 3) || (new_x > max_x && bc_x_max == 3) ||
                             (new_y < min_y && bc_y_min == 3) || (new_y > max_y && bc_y_max == 3) ||
                             (new_z < min_z && bc_z_min == 3) || (new_z > max_z && bc_z_max == 3));
    if (hit_terminate_bc && d_boundary_flags) {
        d_boundary_flags[0] = 1;
    }

    // Detect if particle passes out of the domain under Terminate (3), LysmerDashpot (4), or Transmitting (5) boundary,
    // or escapes far beyond the grid envelope
    bool passed_out = hit_terminate_bc ||
                      ((new_x < min_x && (bc_x_min == 4 || bc_x_min == 5)) || (new_x > max_x && (bc_x_max == 4 || bc_x_max == 5)) ||
                       (new_y < min_y && (bc_y_min == 4 || bc_y_min == 5)) || (new_y > max_y && (bc_y_max == 4 || bc_y_max == 5)) ||
                       (new_z < min_z && (bc_z_min == 4 || bc_z_min == 5)) || (new_z > max_z && (bc_z_max == 4 || bc_z_max == 5))) ||
                      (new_x < min_x - 2.0f * dx || new_x > max_x + 2.0f * dx ||
                       new_y < min_y - 2.0f * dy || new_y > max_y + 2.0f * dy ||
                       new_z < min_z - 2.0f * dz || new_z > max_z + 2.0f * dz);

    if (passed_out) {
        if (d_boundary_flags) d_boundary_flags[1] = 1;
        if (soa.state) soa.state[p_idx] = 2; // STATE_TERMINATED / Passed out of domain
        soa.m[p_idx] = 0.0f;
        soa.v[0][p_idx] = 0.0f; soa.v[1][p_idx] = 0.0f; soa.v[2][p_idx] = 0.0f;
        if (soa.B[0][0]) {
            for (int r = 0; r < 3; ++r) {
                for (int c = 0; c < 3; ++c) {
                    soa.B[r][c][p_idx] = 0.0f;
                }
            }
        }
        for (int k = 0; k < 6; ++k) {
            soa.sigma_voigt[k][p_idx] = 0.0f;
        }
        return;
    }

    if (new_x < min_x) {
        if (bc_x_min == 2) {
            new_x = 2.0f * min_x - new_x;
            if (new_x < min_x) new_x = min_x;
            final_vx = fabsf(final_vx);
            soa.v[0][p_idx] = final_vx;
        } else {
            new_x = min_x;
            if (final_vx < 0.0f) final_vx = 0.0f;
            soa.v[0][p_idx] = 0.0f;
        }
    } else if (new_x > max_x) {
        if (bc_x_max == 2) {
            new_x = 2.0f * max_x - new_x;
            if (new_x > max_x) new_x = max_x;
            final_vx = -fabsf(final_vx);
            soa.v[0][p_idx] = final_vx;
        } else {
            new_x = max_x;
            if (final_vx > 0.0f) final_vx = 0.0f;
            soa.v[0][p_idx] = 0.0f;
        }
    }

    if (new_y < min_y) {
        if (bc_y_min == 2) {
            new_y = 2.0f * min_y - new_y;
            if (new_y < min_y) new_y = min_y;
            final_vy = fabsf(final_vy);
            soa.v[1][p_idx] = final_vy;
        } else {
            new_y = min_y;
            if (final_vy < 0.0f) final_vy = 0.0f;
            soa.v[1][p_idx] = 0.0f;
        }
    } else if (new_y > max_y) {
        if (bc_y_max == 2) {
            new_y = 2.0f * max_y - new_y;
            if (new_y > max_y) new_y = max_y;
            final_vy = -fabsf(final_vy);
            soa.v[1][p_idx] = final_vy;
        } else {
            new_y = max_y;
            if (final_vy > 0.0f) final_vy = 0.0f;
            soa.v[1][p_idx] = 0.0f;
        }
    }

    if (new_z < min_z) {
        if (bc_z_min == 2) {
            new_z = 2.0f * min_z - new_z;
            if (new_z < min_z) new_z = min_z;
            final_vz = fabsf(final_vz);
            soa.v[2][p_idx] = final_vz;
        } else {
            new_z = min_z;
            if (final_vz < 0.0f) final_vz = 0.0f;
            soa.v[2][p_idx] = 0.0f;
        }
    } else if (new_z > max_z) {
        if (bc_z_max == 2) {
            new_z = 2.0f * max_z - new_z;
            if (new_z > max_z) new_z = max_z;
            final_vz = -fabsf(final_vz);
            soa.v[2][p_idx] = final_vz;
        } else {
            new_z = max_z;
            if (final_vz > 0.0f) final_vz = 0.0f;
            soa.v[2][p_idx] = 0.0f;
        }
    }

    soa.x[0][p_idx] = new_x;
    soa.x[1][p_idx] = new_y;
    soa.x[2][p_idx] = new_z;
}

// Unified G2P Device Implementation (FUSE_STRESS = true: eliminates L_grad global memory round-trip)
template <bool FUSE_STRESS>
__device__ inline void g2p_device_impl(MPMParticle3DSoA soa, int num_particles,
                                       MPMGridNode3D* grid, int nx, int ny, int nz,
                                       float dx, float dy, float dz, float dt, int transfer_scheme,
                                       int velocity_scheme, float flip_blend,
                                       float xmin, float ymin, float zmin,
                                       int bc_x_min, int bc_x_max,
                                       int bc_y_min, int bc_y_max,
                                       int bc_z_min, int bc_z_max,
                                       const MaterialTable3D* d_mat_tables,
                                       const float* d_mat_grid_m = nullptr,
                                       const float* d_mat_grid_v = nullptr,
                                       const float* d_mat_grid_dv = nullptr,
                                       int num_materials = 1,
                                       Blast::ZonalHandoff3DParams zonal_params = {},
                                       int* d_boundary_flags = nullptr,
                                       const int* d_mat_tag = nullptr,
                                       bool enable_frictional_heating = false,
                                       bool enable_thermal_conduction = false,
                                       bool enable_impact_welding = false,
                                       MPMGridView3D gv = {},
                                       size_t num_pool_nodes = 0,
                                       bool defer_fv_erosion_to_coupler = false,
                                       unsigned long long* d_diag_cum = nullptr,
                                       unsigned long long* d_diag_step = nullptr,
                                       double* d_diag_energy_cum = nullptr,
                                       const float* d_mat_grid_p = nullptr,
                                       const DFGSNode3D* d_dfgs = nullptr,
                                       const TLMPMParticleState3D* d_tl_particles = nullptr) {
    int p_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (p_idx >= num_particles) return;

    if ((soa.state && soa.state[p_idx] == 2) || soa.m[p_idx] <= 0.0f) return;
    if (d_tl_particles && d_tl_particles[p_idx].tl_active != 0) return;

    const float m_p_diag = soa.m[p_idx];
    size_t num_nodes_total = (num_pool_nodes > 0) ? num_pool_nodes : (static_cast<size_t>(nx) * ny * nz);
    int p_mat = (soa.material_id && num_materials > 0) ? min(max(soa.material_id[p_idx], 0), num_materials - 1) : 0;
    bool is_multi_mat = (d_mat_grid_m != nullptr && d_mat_grid_v != nullptr);

    int obj_id = soa.object_id[p_idx];
    const MaterialTable3D& mat = d_mat_tables[obj_id];
    bool has_failed_p = (soa.has_failed[p_idx] != 0);
    bool is_melted = (mat.T_melt > mat.T_room && soa.temperature && soa.temperature[p_idx] >= mat.T_melt);
    bool is_energetic_p = (mat.material_model == MPMMaterialModel::CRESTReactiveBurn) ||
                          (mat.material_model == MPMMaterialModel::JWLProgrammedBurn) ||
                          (mat.material_model == MPMMaterialModel::LeeTarverIgnitionGrowth);
    bool is_fluid_water = (mat.material_model == MPMMaterialModel::TaitWater);
    bool is_fluid_p = is_melted || (soa.lambda && soa.lambda[p_idx] >= 0.1f) ||
                      is_energetic_p || is_fluid_water;

    int eff_transfer_scheme = (mat.transfer_scheme >= 0) ? mat.transfer_scheme : transfer_scheme;

    float px = soa.x[0][p_idx] - xmin;
    float py = soa.x[1][p_idx] - ymin;
    float pz = soa.x[2][p_idx] - zmin;

    float lp_0 = soa.lp[0] ? soa.lp[0][p_idx] : (0.25f * dx);
    float lp_1 = soa.lp[1] ? soa.lp[1][p_idx] : (0.25f * dy);
    float lp_2 = soa.lp[2] ? soa.lp[2][p_idx] : (0.25f * dz);

    int base_i = static_cast<int>(floorf(px / dx));
    int base_j = static_cast<int>(floorf(py / dy));
    int base_k = static_cast<int>(floorf(pz / dz));

    float v_prev_x = soa.v[0][p_idx];
    float v_prev_y = soa.v[1][p_idx];
    float v_prev_z = soa.v[2][p_idx];

    float v_pic_x = 0.0f; float v_pic_y = 0.0f; float v_pic_z = 0.0f;
    float v_pic_raw_x = 0.0f;
    float v_b_mean_x = 0.0f; float v_b_mean_y = 0.0f; float v_b_mean_z = 0.0f;
    float dv_b_mean_x = 0.0f; float dv_b_mean_y = 0.0f; float dv_b_mean_z = 0.0f;
    float v_grad_x = 0.0f; float v_grad_y = 0.0f; float v_grad_z = 0.0f;
    float delta_v_grid_x = 0.0f; float delta_v_grid_y = 0.0f; float delta_v_grid_z = 0.0f;
    float weight_sum = 0.0f;
    float weight_grad_sum = 0.0f;
    float contact_weight_sum = 0.0f;
    float ep_grid = 0.0f;
    float q_fric_grid = 0.0f;
    float t_interp_grid = 0.0f;
    float dt_cond_grid = 0.0f;
    float sum_w_v2 = 0.0f;
    float sum_w_v2_raw = 0.0f;
    float ke_p2g_diss_p = 0.0f;
    bool b_fit_valid = true;

    // APIC B_p & L_grad computation setup (bounded by physical asymptotic velocity limit 25000 m/s)
    float max_B = 25000.0f / fminf(fminf(dx, dy), dz);
    float B_new[3][3] = {{0,0,0},{0,0,0},{0,0,0}};
    float L_new[3][3] = {{0,0,0},{0,0,0},{0,0,0}};
    float L_dv[3][3] = {{0,0,0},{0,0,0},{0,0,0}};
    float L_work[3][3] = {{0,0,0},{0,0,0},{0,0,0}};
    float A_mat[3][3] = {{0,0,0},{0,0,0},{0,0,0}};
    float A_dv[3][3] = {{0,0,0},{0,0,0},{0,0,0}};
    float v_bard_pic[3] = {0.0f, 0.0f, 0.0f};
    float L_bard[3][3] = {{0,0,0},{0,0,0},{0,0,0}};
    float A_bard[3][3] = {{0,0,0},{0,0,0},{0,0,0}};
    float sum_wd_x = 0.0f, sum_wd_y = 0.0f, sum_wd_z = 0.0f;
    float sum_wxx = 0.0f, sum_wxy = 0.0f, sum_wxz = 0.0f;
    float sum_wyy = 0.0f, sum_wyz = 0.0f, sum_wzz = 0.0f;
    float sum_b_grad_x = 0.0f, sum_b_grad_y = 0.0f, sum_b_grad_z = 0.0f;
    float sum_l_grad_x = 0.0f, sum_l_grad_y = 0.0f, sum_l_grad_z = 0.0f;
    float geom_delta_x = 0.0f, geom_delta_y = 0.0f, geom_delta_z = 0.0f;
    bool truncated_open_bc = false;
    bool any_missing_node = false;
    float sum_wgd_x = 0.0f, sum_wgd_y = 0.0f, sum_wgd_z = 0.0f;
    float sum_wgxx = 0.0f, sum_wgxy = 0.0f, sum_wgxz = 0.0f;
    float sum_wgyy = 0.0f, sum_wgyz = 0.0f, sum_wgzz = 0.0f;
    float A_grad[3][3] = {{0,0,0},{0,0,0},{0,0,0}};
    float w_min_stencil = 1.0f;
    float face_sup_x[2] = {0.0f, 0.0f};
    float face_sup_y[2] = {0.0f, 0.0f};
    float face_sup_z[2] = {0.0f, 0.0f};
    const float v_full_ref = fmaxf(0.85f * dx * dy * dz, 1.0e-30f);
    float vac_mean = 0.0f;
    float vac_gx = 0.0f, vac_gy = 0.0f, vac_gz = 0.0f;
    float p_proj_grid = 0.0f;
    float p_proj_w = 0.0f;
    float max_dfgs_d_stencil = 0.0f;
    float p_proj_sup = 0.0f;
    float p_proj_val = 0.0f;

    if (eff_transfer_scheme == 3) {
        // Radial Moving Least Squares MPM (Wendland C2 ellipsoidal per-axis normalized kernel with Centroid-Centered Linear Completeness)
        float inv_dx = 1.0f / dx;
        float inv_dy = 1.0f / dy;
        float inv_dz = 1.0f / dz;

        // Pass 1: Local partition of unity sum, centroid displacement, and 2nd-moment tensor via Parallel-Axis Theorem
        float local_w_sum = 0.0f;
        float sum_wx = 0.0f, sum_wy = 0.0f, sum_wz = 0.0f;
        float r_wxx = 0.0f, r_wxy = 0.0f, r_wxz = 0.0f;
        float r_wyy = 0.0f, r_wyz = 0.0f, r_wzz = 0.0f;

        for (int offset_i = -2; offset_i <= 2; ++offset_i) {
            int raw_i = base_i + offset_i;
            int i = raw_i;
            float sign_x = 1.0f;
            if (!resolve_ghost_node_3d(i, sign_x, nx, bc_x_min, bc_x_max)) { truncated_open_bc = true; continue; }
            float node_x = (static_cast<float>(raw_i) + 0.5f) * dx;

            for (int offset_j = -2; offset_j <= 2; ++offset_j) {
                int raw_j = base_j + offset_j;
                int j = raw_j;
                float sign_y = 1.0f;
                if (!resolve_ghost_node_3d(j, sign_y, ny, bc_y_min, bc_y_max)) { truncated_open_bc = true; continue; }
                float node_y = (static_cast<float>(raw_j) + 0.5f) * dy;

                for (int offset_k = -2; offset_k <= 2; ++offset_k) {
                    int raw_k = base_k + offset_k;
                    int k = raw_k;
                    float sign_z = 1.0f;
                    if (!resolve_ghost_node_3d(k, sign_z, nz, bc_z_min, bc_z_max)) { truncated_open_bc = true; continue; }
                    float node_z = (static_cast<float>(raw_k) + 0.5f) * dz;

                    float dist_x = node_x - px;
                    float dist_y = node_y - py;
                    float dist_z = node_z - pz;
                    float rxn = dist_x * inv_dx;
                    float ryn = dist_y * inv_dy;
                    float rzn = dist_z * inv_dz;
                    float r_norm = sqrtf(rxn * rxn + ryn * ryn + rzn * rzn);
                    if (r_norm >= 2.0f) continue;

                    float w = evalWendland_C2_dev(r_norm, 2.0f);
                    if (w < 1.0e-7f) continue;

                    local_w_sum += w;
                    sum_wx += w * dist_x;
                    sum_wy += w * dist_y;
                    sum_wz += w * dist_z;

                    r_wxx += w * dist_x * dist_x;
                    r_wxy += w * dist_x * dist_y;
                    r_wxz += w * dist_x * dist_z;
                    r_wyy += w * dist_y * dist_y;
                    r_wyz += w * dist_y * dist_z;
                    r_wzz += w * dist_z * dist_z;
                }
            }
        }

        if (local_w_sum > 1.0e-7f) {
            float inv_w_sum = 1.0f / local_w_sum;
            float delta_x = sum_wx * inv_w_sum;
            float delta_y = sum_wy * inv_w_sum;
            float delta_z = sum_wz * inv_w_sum;
            geom_delta_x = delta_x;
            geom_delta_y = delta_y;
            geom_delta_z = delta_z;
            float xc = px + delta_x;
            float yc = py + delta_y;
            float zc = pz + delta_z;

            // Parallel-Axis Moment Tensor: D = sum(w * (x - xc)(x - xc)^T) / w_sum
            //                                = sum(w * (x - p)(x - p)^T) / w_sum - delta * delta^T
            float D[3][3];
            D[0][0] = r_wxx * inv_w_sum - delta_x * delta_x;
            D[0][1] = r_wxy * inv_w_sum - delta_x * delta_y;
            D[0][2] = r_wxz * inv_w_sum - delta_x * delta_z;
            D[1][0] = D[0][1];
            D[1][1] = r_wyy * inv_w_sum - delta_y * delta_y;
            D[1][2] = r_wyz * inv_w_sum - delta_y * delta_z;
            D[2][0] = D[0][2];
            D[2][1] = D[1][2];
            D[2][2] = r_wzz * inv_w_sum - delta_z * delta_z;

            float D00 = D[0][0] * inv_dx * inv_dx;
            float D01 = D[0][1] * inv_dx * inv_dy;
            float D02 = D[0][2] * inv_dx * inv_dz;
            float D11 = D[1][1] * inv_dy * inv_dy;
            float D12 = D[1][2] * inv_dy * inv_dz;
            float D22 = D[2][2] * inv_dz * inv_dz;

            float D_inv[3][3];
            float det_norm = D00 * (D11 * D22 - D12 * D12) -
                             D01 * (D01 * D22 - D12 * D02) +
                             D02 * (D01 * D12 - D11 * D02);

            if (det_norm > 1.0e-5f) {
                float inv_det = 1.0f / det_norm;
                D_inv[0][0] =  (D11 * D22 - D12 * D12) * inv_det * inv_dx * inv_dx;
                D_inv[0][1] = -(D01 * D22 - D12 * D02) * inv_det * inv_dx * inv_dy;
                D_inv[0][2] =  (D01 * D12 - D11 * D02) * inv_det * inv_dx * inv_dz;
                D_inv[1][0] = D_inv[0][1];
                D_inv[1][1] =  (D00 * D22 - D02 * D02) * inv_det * inv_dy * inv_dy;
                D_inv[1][2] = -(D00 * D12 - D01 * D02) * inv_det * inv_dy * inv_dz;
                D_inv[2][0] = D_inv[0][2];
                D_inv[2][1] = D_inv[1][2];
                D_inv[2][2] =  (D00 * D11 - D01 * D01) * inv_det * inv_dz * inv_dz;
            } else {
                D_inv[0][0] = 5.5f * inv_dx * inv_dx; D_inv[0][1] = 0.0f;                 D_inv[0][2] = 0.0f;
                D_inv[1][0] = 0.0f;                 D_inv[1][1] = 5.5f * inv_dy * inv_dy; D_inv[1][2] = 0.0f;
                D_inv[2][0] = 0.0f;                 D_inv[2][1] = 0.0f;                 D_inv[2][2] = 5.5f * inv_dz * inv_dz;
            }

            for (int offset_i = -2; offset_i <= 2; ++offset_i) {
                int raw_i = base_i + offset_i;
                int i = raw_i;
                float sign_x = 1.0f;
                if (!resolve_ghost_node_3d(i, sign_x, nx, bc_x_min, bc_x_max)) continue;
                float node_x = (static_cast<float>(raw_i) + 0.5f) * dx;

                for (int offset_j = -2; offset_j <= 2; ++offset_j) {
                    int raw_j = base_j + offset_j;
                    int j = raw_j;
                    float sign_y = 1.0f;
                    if (!resolve_ghost_node_3d(j, sign_y, ny, bc_y_min, bc_y_max)) continue;
                    float node_y = (static_cast<float>(raw_j) + 0.5f) * dy;

                    for (int offset_k = -2; offset_k <= 2; ++offset_k) {
                        int raw_k = base_k + offset_k;
                        int k = raw_k;
                        float sign_z = 1.0f;
                        if (!resolve_ghost_node_3d(k, sign_z, nz, bc_z_min, bc_z_max)) continue;
                        float node_z = (static_cast<float>(raw_k) + 0.5f) * dz;

                        float dist_x = node_x - px;
                        float dist_y = node_y - py;
                        float dist_z = node_z - pz;
                        float rxn = dist_x * inv_dx;
                        float ryn = dist_y * inv_dy;
                        float rzn = dist_z * inv_dz;
                        float r_norm = sqrtf(rxn * rxn + ryn * ryn + rzn * rzn);
                        if (r_norm >= 2.0f) continue;

                        float w = evalWendland_C2_dev(r_norm, 2.0f);
                        if (w < 1.0e-7f) continue;

                        float weight = w * inv_w_sum;

                        const long long slot_ll = (gv.nx > 0) ? gv.slotIndex(i, j, k)
                                                              : static_cast<long long>((static_cast<size_t>(i) * ny + j) * nz + k);
                        if (slot_ll < 0) continue;
                        size_t node_idx = static_cast<size_t>(slot_ll);
                        const MPMGridNode3D& node = grid[node_idx];

                        if (is_multi_mat) {
                            float n_vx = 0.0f, n_vy = 0.0f, n_vz = 0.0f;
                            float delta_vx = 0.0f, delta_vy = 0.0f, delta_vz = 0.0f;
                            float mat_m = mpm_mat_node_kinematics(grid, d_mat_tag, d_mat_grid_m, d_mat_grid_v, d_mat_grid_dv, num_materials, num_nodes_total, p_mat, node_idx, v_prev_x, v_prev_y, v_prev_z, n_vx, n_vy, n_vz, delta_vx, delta_vy, delta_vz);
                            if (mat_m > 1.0e-20f) {
                                dfgs_override_kinematics(d_dfgs, d_dfgs ? gv.dfgsSlotFromGridSlot(static_cast<long long>(node_idx)) : -1, node_idx, px, py, pz, n_vx, n_vy, n_vz, delta_vx, delta_vy, delta_vz, p_mat, d_mat_tag, num_materials);
                                float eff_vx = sign_x * n_vx;
                                float eff_vy = sign_y * n_vy;
                                float eff_vz = sign_z * n_vz;
                                float eff_dvx = sign_x * delta_vx;
                                float eff_dvy = sign_y * delta_vy;
                                float eff_dvz = sign_z * delta_vz;

                                bool is_contact_node = ((node.m - mat_m) > 1.0e-5f * node.m);
                                float w_sym = 1.0f;
                                float w_grad = 1.0f;
                                float grad_vx = eff_vx, grad_vy = eff_vy, grad_vz = eff_vz;
                                float grad_dvx = eff_dvx, grad_dvy = eff_dvy, grad_dvz = eff_dvz;
                                if (is_contact_node) {
                                    float f_self = fminf(1.0f, fmaxf(0.0f, mat_m / fmaxf(node.m, 1.0e-20f)));
                                    grad_dvx = f_self * eff_dvx;
                                    grad_dvy = f_self * eff_dvy;
                                    grad_dvz = f_self * eff_dvz;
                                    grad_vx = (eff_vx - eff_dvx) + grad_dvx;
                                    grad_vy = (eff_vy - eff_dvy) + grad_dvy;
                                    grad_vz = (eff_vz - eff_dvz) + grad_dvz;
                                }

                                v_pic_x += weight * eff_vx;
                                v_pic_y += weight * eff_vy;
                                v_pic_z += weight * eff_vz;

                                v_b_mean_x += weight * grad_vx;
                                v_b_mean_y += weight * grad_vy;
                                v_b_mean_z += weight * grad_vz;
                                dv_b_mean_x += weight * grad_dvx;
                                dv_b_mean_y += weight * grad_dvy;
                                dv_b_mean_z += weight * grad_dvz;

                                v_grad_x += (weight * w_grad) * grad_vx;
                                v_grad_y += (weight * w_grad) * grad_vy;
                                v_grad_z += (weight * w_grad) * grad_vz;

                                delta_v_grid_x += weight * eff_dvx;
                                delta_v_grid_y += weight * eff_dvy;
                                delta_v_grid_z += weight * eff_dvz;

                                weight_sum += weight;
                                weight_grad_sum += weight * w_grad;
                                sum_w_v2 += weight * (eff_vx * eff_vx + eff_vy * eff_vy + eff_vz * eff_vz);
                                if (!is_contact_node) ke_p2g_diss_p += weight * node.ke_p2g_raw;
                                if (!is_contact_node && node.m_solid > 1.0e-20f) {
                                    ep_grid += weight * node.plastic_strain;
                                } else if (is_contact_node && soa.ep_bar) {
                                    ep_grid += weight * soa.ep_bar[p_idx];
                                }
                                q_fric_grid += (weight * w_sym) * node.q_fric;
                                t_interp_grid += weight * node.temperature;
                                dt_cond_grid += weight * node.dT_cond;

                                float dc_x = node_x - xc;
                                float dc_y = node_y - yc;
                                float dc_z = node_z - zc;

                                float d_dinv_x = D_inv[0][0] * dc_x + D_inv[0][1] * dc_y + D_inv[0][2] * dc_z;
                                float d_dinv_y = D_inv[1][0] * dc_x + D_inv[1][1] * dc_y + D_inv[1][2] * dc_z;
                                float d_dinv_z = D_inv[2][0] * dc_x + D_inv[2][1] * dc_y + D_inv[2][2] * dc_z;

                                sum_wd_x += weight * dist_x;
                                sum_wd_y += weight * dist_y;
                                sum_wd_z += weight * dist_z;
                                sum_wxx += weight * dist_x * dist_x;
                                sum_wxy += weight * dist_x * dist_y;
                                sum_wxz += weight * dist_x * dist_z;
                                sum_wyy += weight * dist_y * dist_y;
                                sum_wyz += weight * dist_y * dist_z;
                                sum_wzz += weight * dist_z * dist_z;
                                sum_b_grad_x += w_grad * weight * d_dinv_x;
                                sum_b_grad_y += w_grad * weight * d_dinv_y;
                                sum_b_grad_z += w_grad * weight * d_dinv_z;
                                sum_l_grad_x += w_grad * weight * d_dinv_x;
                                sum_l_grad_y += w_grad * weight * d_dinv_y;
                                sum_l_grad_z += w_grad * weight * d_dinv_z;
                                float v_fluid_est = fmaxf(0.0f, node.m - node.m_solid - node.m_energetic) * 1.0e-3f;
                                float vac_node = 1.0f - fminf(1.0f, (node.v_solid + v_fluid_est) / v_full_ref);
                                vac_mean += weight * vac_node;
                                vac_gx += vac_node * (w_grad * weight * d_dinv_x);
                                vac_gy += vac_node * (w_grad * weight * d_dinv_y);
                                vac_gz += vac_node * (w_grad * weight * d_dinv_z);
                                if (!is_contact_node && vac_node < 0.65f) {
                                    float w_jb = weight * fmaxf(0.0f, 1.0f - 1.5f * vac_node);
                                    p_proj_grid += w_jb * node.pressure;
                                    p_proj_w += w_jb;
                                }
                                if (d_dfgs) { const long long dsl_m = gv.dfgsSlotFromGridSlot(static_cast<long long>(node_idx)); if (dsl_m >= 0) max_dfgs_d_stencil = fmaxf(max_dfgs_d_stencil, d_dfgs[dsl_m].d_max); }

                                float rel_vx = w_grad * (grad_vx - v_prev_x);
                                float rel_vy = w_grad * (grad_vy - v_prev_y);
                                float rel_vz = w_grad * (grad_vz - v_prev_z);

                                A_mat[0][0] += weight * rel_vx * dist_x;
                                A_mat[0][1] += weight * rel_vx * dist_y;
                                A_mat[0][2] += weight * rel_vx * dist_z;

                                A_mat[1][0] += weight * rel_vy * dist_x;
                                A_mat[1][1] += weight * rel_vy * dist_y;
                                A_mat[1][2] += weight * rel_vy * dist_z;

                                A_mat[2][0] += weight * rel_vz * dist_x;
                                A_mat[2][1] += weight * rel_vz * dist_y;
                                A_mat[2][2] += weight * rel_vz * dist_z;

                                A_dv[0][0] += weight * grad_dvx * dist_x;
                                A_dv[0][1] += weight * grad_dvx * dist_y;
                                A_dv[0][2] += weight * grad_dvx * dist_z;
                                A_dv[1][0] += weight * grad_dvy * dist_x;
                                A_dv[1][1] += weight * grad_dvy * dist_y;
                                A_dv[1][2] += weight * grad_dvy * dist_z;
                                A_dv[2][0] += weight * grad_dvz * dist_x;
                                A_dv[2][1] += weight * grad_dvz * dist_y;
                                A_dv[2][2] += weight * grad_dvz * dist_z;

                                B_new[0][0] += weight * rel_vx * d_dinv_x;
                                B_new[0][1] += weight * rel_vx * d_dinv_y;
                                B_new[0][2] += weight * rel_vx * d_dinv_z;

                                B_new[1][0] += weight * rel_vy * d_dinv_x;
                                B_new[1][1] += weight * rel_vy * d_dinv_y;
                                B_new[1][2] += weight * rel_vy * d_dinv_z;

                                B_new[2][0] += weight * rel_vz * d_dinv_x;
                                B_new[2][1] += weight * rel_vz * d_dinv_y;
                                B_new[2][2] += weight * rel_vz * d_dinv_z;

                                L_new[0][0] += rel_vx * weight * d_dinv_x;
                                L_new[0][1] += rel_vx * weight * d_dinv_y;
                                L_new[0][2] += rel_vx * weight * d_dinv_z;

                                L_new[1][0] += rel_vy * weight * d_dinv_x;
                                L_new[1][1] += rel_vy * weight * d_dinv_y;
                                L_new[1][2] += rel_vy * weight * d_dinv_z;

                                L_new[2][0] += rel_vz * weight * d_dinv_x;
                                L_new[2][1] += rel_vz * weight * d_dinv_y;
                                L_new[2][2] += rel_vz * weight * d_dinv_z;

                                L_dv[0][0] += grad_dvx * weight * d_dinv_x;
                                L_dv[0][1] += grad_dvx * weight * d_dinv_y;
                                L_dv[0][2] += grad_dvx * weight * d_dinv_z;
                                L_dv[1][0] += grad_dvy * weight * d_dinv_x;
                                L_dv[1][1] += grad_dvy * weight * d_dinv_y;
                                L_dv[1][2] += grad_dvy * weight * d_dinv_z;
                                L_dv[2][0] += grad_dvz * weight * d_dinv_x;
                                L_dv[2][1] += grad_dvz * weight * d_dinv_y;
                                L_dv[2][2] += grad_dvz * weight * d_dinv_z;
                            }
                            if ((node.m - mat_m) > 1.0e-5f * node.m) {
                                contact_weight_sum += weight;
                            }
                        } else if (node.m > 1.0e-20f) {
                            float m_tol = 1.0e-8f * fmaxf(soa.m[p_idx], 1.0e-12f);
                            float inv_m = 1.0f / node.m;
                            float reg = (node.m * node.m) / (node.m * node.m + m_tol * m_tol);
                            float n_vx = node.p[0] * inv_m;
                            float n_vy = node.p[1] * inv_m;
                            float n_vz = node.p[2] * inv_m;
                            float delta_vx = dt * (node.f_ext[0] + reg * node.f_int[0]) * inv_m;
                            float delta_vy = dt * (node.f_ext[1] + reg * node.f_int[1]) * inv_m;
                            float delta_vz = dt * (node.f_ext[2] + reg * node.f_int[2]) * inv_m;
                            dfgs_override_kinematics(d_dfgs, d_dfgs ? gv.dfgsSlotFromGridSlot(static_cast<long long>(node_idx)) : -1, node_idx, px, py, pz, n_vx, n_vy, n_vz, delta_vx, delta_vy, delta_vz, p_mat, d_mat_tag, num_materials);
                            float eff_vx = sign_x * n_vx;
                            float eff_vy = sign_y * n_vy;
                            float eff_vz = sign_z * n_vz;

                            float eff_dvx = sign_x * delta_vx;
                            float eff_dvy = sign_y * delta_vy;
                            float eff_dvz = sign_z * delta_vz;

                            v_pic_x += weight * eff_vx;
                            v_pic_y += weight * eff_vy;
                            v_pic_z += weight * eff_vz;

                            v_b_mean_x += weight * eff_vx;
                            v_b_mean_y += weight * eff_vy;
                            v_b_mean_z += weight * eff_vz;
                            dv_b_mean_x += weight * eff_dvx;
                            dv_b_mean_y += weight * eff_dvy;
                            dv_b_mean_z += weight * eff_dvz;

                            v_grad_x += weight * eff_vx;
                            v_grad_y += weight * eff_vy;
                            v_grad_z += weight * eff_vz;

                            delta_v_grid_x += weight * eff_dvx;
                            delta_v_grid_y += weight * eff_dvy;
                            delta_v_grid_z += weight * eff_dvz;

                            weight_sum += weight;
                            weight_grad_sum += weight;
                            sum_w_v2 += weight * (eff_vx * eff_vx + eff_vy * eff_vy + eff_vz * eff_vz);
                            ke_p2g_diss_p += weight * node.ke_p2g_raw;
                            if (node.m_solid > 1.0e-20f) {
                                ep_grid += weight * node.plastic_strain;
                            }
                            q_fric_grid += weight * node.q_fric;
                            t_interp_grid += weight * node.temperature;
                            dt_cond_grid += weight * node.dT_cond;

                            float dc_x = node_x - xc;
                            float dc_y = node_y - yc;
                            float dc_z = node_z - zc;

                            float d_dinv_x = D_inv[0][0] * dc_x + D_inv[0][1] * dc_y + D_inv[0][2] * dc_z;
                            float d_dinv_y = D_inv[1][0] * dc_x + D_inv[1][1] * dc_y + D_inv[1][2] * dc_z;
                            float d_dinv_z = D_inv[2][0] * dc_x + D_inv[2][1] * dc_y + D_inv[2][2] * dc_z;

                            sum_wd_x += weight * dist_x;
                            sum_wd_y += weight * dist_y;
                            sum_wd_z += weight * dist_z;
                            sum_wxx += weight * dist_x * dist_x;
                            sum_wxy += weight * dist_x * dist_y;
                            sum_wxz += weight * dist_x * dist_z;
                            sum_wyy += weight * dist_y * dist_y;
                            sum_wyz += weight * dist_y * dist_z;
                            sum_wzz += weight * dist_z * dist_z;
                            sum_b_grad_x += weight * d_dinv_x;
                            sum_b_grad_y += weight * d_dinv_y;
                            sum_b_grad_z += weight * d_dinv_z;
                            sum_l_grad_x += weight * d_dinv_x;
                            sum_l_grad_y += weight * d_dinv_y;
                            sum_l_grad_z += weight * d_dinv_z;
                            float v_fluid_est = fmaxf(0.0f, node.m - node.m_solid - node.m_energetic) * 1.0e-3f;
                            float vac_node = 1.0f - fminf(1.0f, (node.v_solid + v_fluid_est) / v_full_ref);
                            vac_mean += weight * vac_node;
                            vac_gx += vac_node * (weight * d_dinv_x);
                            vac_gy += vac_node * (weight * d_dinv_y);
                            vac_gz += vac_node * (weight * d_dinv_z);
                            if (vac_node < 0.65f) {
                                float w_jb = weight * fmaxf(0.0f, 1.0f - 1.5f * vac_node);
                                p_proj_grid += w_jb * node.pressure;
                                p_proj_w += w_jb;
                            }
                            if (d_dfgs) { const long long dsl_m = gv.dfgsSlotFromGridSlot(static_cast<long long>(node_idx)); if (dsl_m >= 0) max_dfgs_d_stencil = fmaxf(max_dfgs_d_stencil, d_dfgs[dsl_m].d_max); }

                            float rel_vx = eff_vx - v_prev_x;
                            float rel_vy = eff_vy - v_prev_y;
                            float rel_vz = eff_vz - v_prev_z;

                            A_mat[0][0] += weight * rel_vx * dist_x;
                            A_mat[0][1] += weight * rel_vx * dist_y;
                            A_mat[0][2] += weight * rel_vx * dist_z;

                            A_mat[1][0] += weight * rel_vy * dist_x;
                            A_mat[1][1] += weight * rel_vy * dist_y;
                            A_mat[1][2] += weight * rel_vy * dist_z;

                            A_mat[2][0] += weight * rel_vz * dist_x;
                            A_mat[2][1] += weight * rel_vz * dist_y;
                            A_mat[2][2] += weight * rel_vz * dist_z;

                            A_dv[0][0] += weight * eff_dvx * dist_x;
                            A_dv[0][1] += weight * eff_dvx * dist_y;
                            A_dv[0][2] += weight * eff_dvx * dist_z;
                            A_dv[1][0] += weight * eff_dvy * dist_x;
                            A_dv[1][1] += weight * eff_dvy * dist_y;
                            A_dv[1][2] += weight * eff_dvy * dist_z;
                            A_dv[2][0] += weight * eff_dvz * dist_x;
                            A_dv[2][1] += weight * eff_dvz * dist_y;
                            A_dv[2][2] += weight * eff_dvz * dist_z;

                            B_new[0][0] += weight * rel_vx * d_dinv_x;
                            B_new[0][1] += weight * rel_vx * d_dinv_y;
                            B_new[0][2] += weight * rel_vx * d_dinv_z;

                            B_new[1][0] += weight * rel_vy * d_dinv_x;
                            B_new[1][1] += weight * rel_vy * d_dinv_y;
                            B_new[1][2] += weight * rel_vy * d_dinv_z;

                            B_new[2][0] += weight * rel_vz * d_dinv_x;
                            B_new[2][1] += weight * rel_vz * d_dinv_y;
                            B_new[2][2] += weight * rel_vz * d_dinv_z;

                            L_new[0][0] += rel_vx * weight * d_dinv_x;
                            L_new[0][1] += rel_vx * weight * d_dinv_y;
                            L_new[0][2] += rel_vx * weight * d_dinv_z;

                            L_new[1][0] += rel_vy * weight * d_dinv_x;
                            L_new[1][1] += rel_vy * weight * d_dinv_y;
                            L_new[1][2] += rel_vy * weight * d_dinv_z;

                            L_new[2][0] += rel_vz * weight * d_dinv_x;
                            L_new[2][1] += rel_vz * weight * d_dinv_y;
                            L_new[2][2] += rel_vz * weight * d_dinv_z;

                            L_dv[0][0] += eff_dvx * weight * d_dinv_x;
                            L_dv[0][1] += eff_dvx * weight * d_dinv_y;
                            L_dv[0][2] += eff_dvx * weight * d_dinv_z;
                            L_dv[1][0] += eff_dvy * weight * d_dinv_x;
                            L_dv[1][1] += eff_dvy * weight * d_dinv_y;
                            L_dv[1][2] += eff_dvy * weight * d_dinv_z;
                            L_dv[2][0] += eff_dvz * weight * d_dinv_x;
                            L_dv[2][1] += eff_dvz * weight * d_dinv_y;
                            L_dv[2][2] += eff_dvz * weight * d_dinv_z;
                        }
                    }
                }
            }
        }
    } else if (eff_transfer_scheme == 4) {
        // Cubic B-Spline (5-node stencil [-2, 2] per axis / 125 nodes in 3D, C2 continuous, d_scale = 3.0)
        // Single-pass exact B-spline gather matching kernel_p2g_3d for strict linear & angular momentum conservation.
        float d_scale = 3.0f;
        float D_inv_x = d_scale / (dx * dx);
        float D_inv_y = d_scale / (dy * dy);
        float D_inv_z = d_scale / (dz * dz);

        float Sx_arr[5], dSx_arr[5], Sy_arr[5], dSy_arr[5], Sz_arr[5], dSz_arr[5];
        for (int offset = -2; offset <= 2; ++offset) {
            int idx = offset + 2;
            float nx_val = (static_cast<float>(base_i + offset) + 0.5f) * dx;
            Sx_arr[idx] = evalCubicBSpline_S_dev(px, nx_val, dx);
            dSx_arr[idx] = Sx_arr[idx] * D_inv_x * (nx_val - px);

            float ny_val = (static_cast<float>(base_j + offset) + 0.5f) * dy;
            Sy_arr[idx] = evalCubicBSpline_S_dev(py, ny_val, dy);
            dSy_arr[idx] = Sy_arr[idx] * D_inv_y * (ny_val - py);

            float nz_val = (static_cast<float>(base_k + offset) + 0.5f) * dz;
            Sz_arr[idx] = evalCubicBSpline_S_dev(pz, nz_val, dz);
            dSz_arr[idx] = Sz_arr[idx] * D_inv_z * (nz_val - pz);
        }

        for (int offset_i = -2; offset_i <= 2; ++offset_i) {
            int i_idx = offset_i + 2;
            float Sx = Sx_arr[i_idx];
            if (fabsf(Sx) < 1.0e-7f) continue;
            int raw_i = base_i + offset_i;
            int i = raw_i;
            float sign_x = 1.0f;
            if (!resolve_ghost_node_3d(i, sign_x, nx, bc_x_min, bc_x_max)) { truncated_open_bc = true; continue; }
            float dSx = dSx_arr[i_idx];
            float node_x = (static_cast<float>(raw_i) + 0.5f) * dx;

            for (int offset_j = -2; offset_j <= 2; ++offset_j) {
                int j_idx = offset_j + 2;
                float Sy = Sy_arr[j_idx];
                if (fabsf(Sy) < 1.0e-7f) continue;
                int raw_j = base_j + offset_j;
                int j = raw_j;
                float sign_y = 1.0f;
                if (!resolve_ghost_node_3d(j, sign_y, ny, bc_y_min, bc_y_max)) { truncated_open_bc = true; continue; }
                float dSy = dSy_arr[j_idx];
                float node_y = (static_cast<float>(raw_j) + 0.5f) * dy;

                for (int offset_k = -2; offset_k <= 2; ++offset_k) {
                    int k_idx = offset_k + 2;
                    float Sz = Sz_arr[k_idx];
                    if (fabsf(Sz) < 1.0e-7f) continue;
                    int raw_k = base_k + offset_k;
                    int k = raw_k;
                    float sign_z = 1.0f;
                    if (!resolve_ghost_node_3d(k, sign_z, nz, bc_z_min, bc_z_max)) { truncated_open_bc = true; continue; }
                    float dSz = dSz_arr[k_idx];
                    float node_z = (static_cast<float>(raw_k) + 0.5f) * dz;

                    float weight = Sx * Sy * Sz;
                    if (weight < 1.0e-7f) continue;
                    float dN_dx = dSx * Sy * Sz;
                    float dN_dy = Sx * dSy * Sz;
                    float dN_dz = Sx * Sy * dSz;

                    const long long slot_ll = (gv.nx > 0) ? gv.slotIndex(i, j, k)
                                                          : static_cast<long long>((static_cast<size_t>(i) * ny + j) * nz + k);
                    if (slot_ll < 0) continue;
                    size_t node_idx = static_cast<size_t>(slot_ll);
                    const MPMGridNode3D& node = grid[node_idx];

                    float n_vx = 0.0f, n_vy = 0.0f, n_vz = 0.0f;
                    float delta_vx = 0.0f, delta_vy = 0.0f, delta_vz = 0.0f;
                    float m_val = 0.0f;
                    bool node_valid = false;

                    if (is_multi_mat) {
                        m_val = mpm_mat_node_kinematics(grid, d_mat_tag, d_mat_grid_m, d_mat_grid_v, d_mat_grid_dv, num_materials, num_nodes_total, p_mat, node_idx, v_prev_x, v_prev_y, v_prev_z, n_vx, n_vy, n_vz, delta_vx, delta_vy, delta_vz);
                        if (m_val > 1.0e-20f) {
                            node_valid = true;
                        }
                        if ((node.m - m_val) > 1.0e-5f * node.m) {
                            contact_weight_sum += weight;
                        }
                    } else if (node.m > 1.0e-20f) {
                        m_val = node.m;
                        float m_tol = 1.0e-8f * fmaxf(soa.m[p_idx], 1.0e-12f);
                        float inv_m = 1.0f / node.m;
                        float reg = (node.m * node.m) / (node.m * node.m + m_tol * m_tol);
                        n_vx = node.p[0] * inv_m;
                        n_vy = node.p[1] * inv_m;
                        n_vz = node.p[2] * inv_m;
                        delta_vx = dt * (node.f_ext[0] + reg * node.f_int[0]) * inv_m;
                        delta_vy = dt * (node.f_ext[1] + reg * node.f_int[1]) * inv_m;
                        delta_vz = dt * (node.f_ext[2] + reg * node.f_int[2]) * inv_m;
                        node_valid = true;
                    }

                    if (node_valid) {
                        dfgs_override_kinematics(d_dfgs, d_dfgs ? gv.dfgsSlotFromGridSlot(static_cast<long long>(node_idx)) : -1, node_idx, px, py, pz, n_vx, n_vy, n_vz, delta_vx, delta_vy, delta_vz, p_mat, d_mat_tag, num_materials);
                        float eff_vx = sign_x * n_vx;
                        float eff_vy = sign_y * n_vy;
                        float eff_vz = sign_z * n_vz;
                        float eff_dvx = sign_x * delta_vx;
                        float eff_dvy = sign_y * delta_vy;
                        float eff_dvz = sign_z * delta_vz;

                        float dist_x = node_x - px;
                        float dist_y = node_y - py;
                        float dist_z = node_z - pz;

                        bool is_contact_node = is_multi_mat && ((node.m - m_val) > 1.0e-5f * node.m);
                        float w_sym = 1.0f;
                        float grad_vx = eff_vx, grad_vy = eff_vy, grad_vz = eff_vz;
                        float grad_dvx = eff_dvx, grad_dvy = eff_dvy, grad_dvz = eff_dvz;
                        if (is_contact_node) {
                            float rx_n = fabsf(dist_x) / dx;
                            float ry_n = fabsf(dist_y) / dy;
                            float rz_n = fabsf(dist_z) / dz;
                            float r_eucl = sqrtf(rx_n * rx_n + ry_n * ry_n + rz_n * rz_n);
                            w_sym = fminf(fmaxf(1.0f - r_eucl, 0.0f) * 2.0f, 1.0f);
                            float f_self = fminf(1.0f, fmaxf(0.0f, m_val / fmaxf(node.m, 1.0e-20f)));
                            grad_dvx = f_self * eff_dvx;
                            grad_dvy = f_self * eff_dvy;
                            grad_dvz = f_self * eff_dvz;
                            grad_vx = (eff_vx - eff_dvx) + grad_dvx;
                            grad_vy = (eff_vy - eff_dvy) + grad_dvy;
                            grad_vz = (eff_vz - eff_dvz) + grad_dvz;
                        } else {
                            float m_fs_ref = fmaxf(0.15f * soa.m[p_idx], 1.0e-20f);
                            if (m_val < m_fs_ref) {
                                float reg_fs = fminf(1.0f, fmaxf(0.0f, m_val / m_fs_ref));
                                grad_dvx = reg_fs * eff_dvx;
                                grad_dvy = reg_fs * eff_dvy;
                                grad_dvz = reg_fs * eff_dvz;
                                grad_vx = (eff_vx - eff_dvx) + grad_dvx;
                                grad_vy = (eff_vy - eff_dvy) + grad_dvy;
                                grad_vz = (eff_vz - eff_dvz) + grad_dvz;
                            }
                        }

                        v_pic_x += weight * eff_vx;
                        v_pic_y += weight * eff_vy;
                        v_pic_z += weight * eff_vz;

                        v_b_mean_x += weight * grad_vx;
                        v_b_mean_y += weight * grad_vy;
                        v_b_mean_z += weight * grad_vz;
                        dv_b_mean_x += weight * grad_dvx;
                        dv_b_mean_y += weight * grad_dvy;
                        dv_b_mean_z += weight * grad_dvz;

                        delta_v_grid_x += weight * eff_dvx;
                        delta_v_grid_y += weight * eff_dvy;
                        delta_v_grid_z += weight * eff_dvz;

                        weight_sum += weight;
                        sum_w_v2 += weight * (eff_vx * eff_vx + eff_vy * eff_vy + eff_vz * eff_vz);
                        if (!is_contact_node) ke_p2g_diss_p += weight * node.ke_p2g_raw;
                        if (!is_contact_node && node.m_solid > 1.0e-20f) {
                            ep_grid += weight * node.plastic_strain;
                        } else if (is_contact_node && soa.ep_bar) {
                            ep_grid += weight * soa.ep_bar[p_idx];
                        }
                        q_fric_grid += (weight * w_sym) * node.q_fric;
                        t_interp_grid += weight * node.temperature;
                        dt_cond_grid += weight * node.dT_cond;

                        sum_wd_x += weight * dist_x;
                        sum_wd_y += weight * dist_y;
                        sum_wd_z += weight * dist_z;

                        sum_wxx += weight * dist_x * dist_x;
                        sum_wxy += weight * dist_x * dist_y;
                        sum_wxz += weight * dist_x * dist_z;
                        sum_wyy += weight * dist_y * dist_y;
                        sum_wyz += weight * dist_y * dist_z;
                        sum_wzz += weight * dist_z * dist_z;

                        sum_b_grad_x += weight * dist_x * D_inv_x;
                        sum_b_grad_y += weight * dist_y * D_inv_y;
                        sum_b_grad_z += weight * dist_z * D_inv_z;
                        sum_l_grad_x += dN_dx;
                        sum_l_grad_y += dN_dy;
                        sum_l_grad_z += dN_dz;
                        float v_fluid_est = fmaxf(0.0f, node.m - node.m_solid - node.m_energetic) * 1.0e-3f;
                        float vac_node = 1.0f - fminf(1.0f, (node.v_solid + v_fluid_est) / v_full_ref);
                        vac_mean += weight * vac_node;
                        vac_gx += vac_node * dN_dx;
                        vac_gy += vac_node * dN_dy;
                        vac_gz += vac_node * dN_dz;
                        if (!is_contact_node && vac_node < 0.65f) {
                            float w_jb = weight * fmaxf(0.0f, 1.0f - 1.5f * vac_node);
                            p_proj_grid += w_jb * node.pressure;
                            p_proj_w += w_jb;
                        }
                        if (d_dfgs) { const long long dsl_m = gv.dfgsSlotFromGridSlot(static_cast<long long>(node_idx)); if (dsl_m >= 0) max_dfgs_d_stencil = fmaxf(max_dfgs_d_stencil, d_dfgs[dsl_m].d_max); }

                        float rel_vx = grad_vx - v_prev_x;
                        float rel_vy = grad_vy - v_prev_y;
                        float rel_vz = grad_vz - v_prev_z;

                        A_mat[0][0] += weight * rel_vx * dist_x;
                        A_mat[0][1] += weight * rel_vx * dist_y;
                        A_mat[0][2] += weight * rel_vx * dist_z;

                        A_mat[1][0] += weight * rel_vy * dist_x;
                        A_mat[1][1] += weight * rel_vy * dist_y;
                        A_mat[1][2] += weight * rel_vy * dist_z;

                        A_mat[2][0] += weight * rel_vz * dist_x;
                        A_mat[2][1] += weight * rel_vz * dist_y;
                        A_mat[2][2] += weight * rel_vz * dist_z;

                        A_dv[0][0] += weight * grad_dvx * dist_x;
                        A_dv[0][1] += weight * grad_dvx * dist_y;
                        A_dv[0][2] += weight * grad_dvx * dist_z;
                        A_dv[1][0] += weight * grad_dvy * dist_x;
                        A_dv[1][1] += weight * grad_dvy * dist_y;
                        A_dv[1][2] += weight * grad_dvy * dist_z;
                        A_dv[2][0] += weight * grad_dvz * dist_x;
                        A_dv[2][1] += weight * grad_dvz * dist_y;
                        A_dv[2][2] += weight * grad_dvz * dist_z;

                        float m_ref_p = fmaxf(0.15f * soa.m[p_idx], 1.0e-12f);
                        float w_grad = is_contact_node ? 1.0f : fminf(1.0f, m_val / m_ref_p);
                        float wg = weight * w_grad;
                        v_grad_x += wg * grad_vx;
                        v_grad_y += wg * grad_vy;
                        v_grad_z += wg * grad_vz;
                        weight_grad_sum += wg;
                        sum_wgd_x += wg * dist_x;
                        sum_wgd_y += wg * dist_y;
                        sum_wgd_z += wg * dist_z;
                        sum_wgxx += wg * dist_x * dist_x;
                        sum_wgxy += wg * dist_x * dist_y;
                        sum_wgxz += wg * dist_x * dist_z;
                        sum_wgyy += wg * dist_y * dist_y;
                        sum_wgyz += wg * dist_y * dist_z;
                        sum_wgzz += wg * dist_z * dist_z;
                        A_grad[0][0] += wg * rel_vx * dist_x;
                        A_grad[0][1] += wg * rel_vx * dist_y;
                        A_grad[0][2] += wg * rel_vx * dist_z;
                        A_grad[1][0] += wg * rel_vy * dist_x;
                        A_grad[1][1] += wg * rel_vy * dist_y;
                        A_grad[1][2] += wg * rel_vy * dist_z;
                        A_grad[2][0] += wg * rel_vz * dist_x;
                        A_grad[2][1] += wg * rel_vz * dist_y;
                        A_grad[2][2] += wg * rel_vz * dist_z;

                        B_new[0][0] += weight * rel_vx * dist_x * D_inv_x;
                        B_new[0][1] += weight * rel_vx * dist_y * D_inv_y;
                        B_new[0][2] += weight * rel_vx * dist_z * D_inv_z;

                        B_new[1][0] += weight * rel_vy * dist_x * D_inv_x;
                        B_new[1][1] += weight * rel_vy * dist_y * D_inv_y;
                        B_new[1][2] += weight * rel_vy * dist_z * D_inv_z;

                        B_new[2][0] += weight * rel_vz * dist_x * D_inv_x;
                        B_new[2][1] += weight * rel_vz * dist_y * D_inv_y;
                        B_new[2][2] += weight * rel_vz * dist_z * D_inv_z;

                        L_new[0][0] += rel_vx * dN_dx;
                        L_new[0][1] += rel_vx * dN_dy;
                        L_new[0][2] += rel_vx * dN_dz;

                        L_new[1][0] += rel_vy * dN_dx;
                        L_new[1][1] += rel_vy * dN_dy;
                        L_new[1][2] += rel_vy * dN_dz;

                        L_new[2][0] += rel_vz * dN_dx;
                        L_new[2][1] += rel_vz * dN_dy;
                        L_new[2][2] += rel_vz * dN_dz;

                        L_dv[0][0] += grad_dvx * dN_dx;
                        L_dv[0][1] += grad_dvx * dN_dy;
                        L_dv[0][2] += grad_dvx * dN_dz;
                        L_dv[1][0] += grad_dvy * dN_dx;
                        L_dv[1][1] += grad_dvy * dN_dy;
                        L_dv[1][2] += grad_dvy * dN_dz;
                        L_dv[2][0] += grad_dvz * dN_dx;
                        L_dv[2][1] += grad_dvz * dN_dy;
                        L_dv[2][2] += grad_dvz * dN_dz;
                        if (d_diag_energy_cum != nullptr && is_multi_mat && d_mat_grid_p != nullptr && m_val > 1.0e-20f) {
                            long long mrow = mpm_mat_row(d_mat_tag, num_materials, num_nodes_total, p_mat, node_idx);
                            if (mrow >= 0) {
                                float inv_mv = 1.0f / m_val;
                                float dvb[3] = {
                                    eff_vx - sign_x * (d_mat_grid_p[mrow * 3 + 0] * inv_mv),
                                    eff_vy - sign_y * (d_mat_grid_p[mrow * 3 + 1] * inv_mv),
                                    eff_vz - sign_z * (d_mat_grid_p[mrow * 3 + 2] * inv_mv)
                                };
                                for (int r = 0; r < 3; ++r) {
                                    v_bard_pic[r] += weight * dvb[r];
                                    L_bard[r][0] += dvb[r] * dN_dx; L_bard[r][1] += dvb[r] * dN_dy; L_bard[r][2] += dvb[r] * dN_dz;
                                    A_bard[r][0] += weight * dvb[r] * dist_x; A_bard[r][1] += weight * dvb[r] * dist_y; A_bard[r][2] += weight * dvb[r] * dist_z;
                                }
                            }
                        }
                    }
                }
            }
        }
    } else {
        const bool is_standard = (eff_transfer_scheme == 0);
        float d_scale = (eff_transfer_scheme == 2) ? 4.0f : 3.0f;
        float D_inv_x = d_scale / (dx * dx);
        float D_inv_y = d_scale / (dy * dy);
        float D_inv_z = d_scale / (dz * dz);

        float Sx_arr[4], dSx_arr[4], Sy_arr[4], dSy_arr[4], Sz_arr[4], dSz_arr[4];
        if (eff_transfer_scheme == 1) {
            #pragma unroll
            for (int offset = -1; offset <= 2; ++offset) {
                int idx = offset + 1;
                float nx_val = (static_cast<float>(base_i + offset) + 0.5f) * dx;
                Sx_arr[idx] = evalGIMP_S_dev(px, nx_val, dx, lp_0);
                dSx_arr[idx] = evalGIMP_dS_dev(px, nx_val, dx, lp_0);

                float ny_val = (static_cast<float>(base_j + offset) + 0.5f) * dy;
                Sy_arr[idx] = evalGIMP_S_dev(py, ny_val, dy, lp_1);
                dSy_arr[idx] = evalGIMP_dS_dev(py, ny_val, dy, lp_1);

                float nz_val = (static_cast<float>(base_k + offset) + 0.5f) * dz;
                Sz_arr[idx] = evalGIMP_S_dev(pz, nz_val, dz, lp_2);
                dSz_arr[idx] = evalGIMP_dS_dev(pz, nz_val, dz, lp_2);
            }
        } else if (eff_transfer_scheme == 2) {
            #pragma unroll
            for (int offset = -1; offset <= 2; ++offset) {
                int idx = offset + 1;
                float nx_val = (static_cast<float>(base_i + offset) + 0.5f) * dx;
                Sx_arr[idx] = evalBSpline_S_dev(px, nx_val, dx);
                dSx_arr[idx] = Sx_arr[idx] * D_inv_x * (nx_val - px);

                float ny_val = (static_cast<float>(base_j + offset) + 0.5f) * dy;
                Sy_arr[idx] = evalBSpline_S_dev(py, ny_val, dy);
                dSy_arr[idx] = Sy_arr[idx] * D_inv_y * (ny_val - py);

                float nz_val = (static_cast<float>(base_k + offset) + 0.5f) * dz;
                Sz_arr[idx] = evalBSpline_S_dev(pz, nz_val, dz);
                dSz_arr[idx] = Sz_arr[idx] * D_inv_z * (nz_val - pz);
            }
        } else {
            #pragma unroll
            for (int offset = -1; offset <= 2; ++offset) {
                int idx = offset + 1;
                float nx_val = (static_cast<float>(base_i + offset) + 0.5f) * dx;
                Sx_arr[idx] = evalLinear_S_dev(px, nx_val, dx);
                dSx_arr[idx] = evalLinear_dS_dev(px, nx_val, dx);

                float ny_val = (static_cast<float>(base_j + offset) + 0.5f) * dy;
                Sy_arr[idx] = evalLinear_S_dev(py, ny_val, dy);
                dSy_arr[idx] = evalLinear_dS_dev(py, ny_val, dy);

                float nz_val = (static_cast<float>(base_k + offset) + 0.5f) * dz;
                Sz_arr[idx] = evalLinear_S_dev(pz, nz_val, dz);
                dSz_arr[idx] = evalLinear_dS_dev(pz, nz_val, dz);
            }
        }

        any_missing_node = false;
        for (int offset_i = -1; offset_i <= 2; ++offset_i) {
            int i_idx = offset_i + 1;
            float Sx = Sx_arr[i_idx];
            if (fabsf(Sx) < 1.0e-7f) continue;
            int raw_i = base_i + offset_i;
            int i = raw_i;
            float sign_x = 1.0f;
            if (!resolve_ghost_node_3d(i, sign_x, nx, bc_x_min, bc_x_max)) { truncated_open_bc = true; continue; }
            float dSx = dSx_arr[i_idx];
            float node_x = (static_cast<float>(raw_i) + 0.5f) * dx;

            for (int offset_j = -1; offset_j <= 2; ++offset_j) {
                int j_idx = offset_j + 1;
                float Sy = Sy_arr[j_idx];
                if (fabsf(Sy) < 1.0e-7f) continue;
                int raw_j = base_j + offset_j;
                int j = raw_j;
                float sign_y = 1.0f;
                if (!resolve_ghost_node_3d(j, sign_y, ny, bc_y_min, bc_y_max)) { truncated_open_bc = true; continue; }
                float dSy = dSy_arr[j_idx];
                float node_y = (static_cast<float>(raw_j) + 0.5f) * dy;

                for (int offset_k = -1; offset_k <= 2; ++offset_k) {
                    int k_idx = offset_k + 1;
                    float Sz = Sz_arr[k_idx];
                    if (fabsf(Sz) < 1.0e-7f) continue;
                    int raw_k = base_k + offset_k;
                    int k = raw_k;
                    float sign_z = 1.0f;
                    if (!resolve_ghost_node_3d(k, sign_z, nz, bc_z_min, bc_z_max)) { truncated_open_bc = true; continue; }
                    float dSz = dSz_arr[k_idx];
                    float node_z = (static_cast<float>(raw_k) + 0.5f) * dz;

                    float weight = Sx * Sy * Sz;
                    if (!is_standard && weight < 1.0e-7f) continue;
                    if (is_standard && weight <= 0.0f) continue;
                    float dN_dx = dSx * Sy * Sz;
                    float dN_dy = Sx * dSy * Sz;
                    float dN_dz = Sx * Sy * dSz;

                    const long long slot_ll = (gv.nx > 0) ? gv.slotIndex(i, j, k)
                                                          : static_cast<long long>((static_cast<size_t>(i) * ny + j) * nz + k);
                    if (slot_ll < 0) {
                        any_missing_node = true;
                        continue;
                    }
                    size_t node_idx = static_cast<size_t>(slot_ll);
                    const MPMGridNode3D& node = grid[node_idx];

                    float n_vx = 0.0f, n_vy = 0.0f, n_vz = 0.0f;
                    float delta_vx = 0.0f, delta_vy = 0.0f, delta_vz = 0.0f;
                    float m_val = 0.0f;
                    bool node_valid = false;

                    if (is_multi_mat) {
                        m_val = mpm_mat_node_kinematics(grid, d_mat_tag, d_mat_grid_m, d_mat_grid_v, d_mat_grid_dv, num_materials, num_nodes_total, p_mat, node_idx, v_prev_x, v_prev_y, v_prev_z, n_vx, n_vy, n_vz, delta_vx, delta_vy, delta_vz);
                        if (m_val > 1.0e-20f) {
                            node_valid = true;
                        }
                        if ((node.m - m_val) > 1.0e-5f * node.m) {
                            contact_weight_sum += weight;
                        }
                    } else if (node.m > 1.0e-20f) {
                        m_val = node.m;
                        float m_ref = (node.w_sum > 1.0e-20f) ? (node.m / node.w_sum) : fmaxf(soa.m[p_idx], 1.0e-12f);
                        float m_tol = 1.0e-8f * m_ref;
                        float inv_m = 1.0f / node.m;
                        float reg = (node.m * node.m) / (node.m * node.m + m_tol * m_tol);
                        n_vx = node.p[0] * inv_m;
                        n_vy = node.p[1] * inv_m;
                        n_vz = node.p[2] * inv_m;
                        delta_vx = dt * (node.f_ext[0] + reg * node.f_int[0]) * inv_m;
                        delta_vy = dt * (node.f_ext[1] + reg * node.f_int[1]) * inv_m;
                        delta_vz = dt * (node.f_ext[2] + reg * node.f_int[2]) * inv_m;
                        node_valid = true;
                    }

                    if (!node_valid) {
                        any_missing_node = true;
                    } else {
                        dfgs_override_kinematics(d_dfgs, d_dfgs ? gv.dfgsSlotFromGridSlot(static_cast<long long>(node_idx)) : -1, node_idx, px, py, pz, n_vx, n_vy, n_vz, delta_vx, delta_vy, delta_vz, p_mat, d_mat_tag, num_materials);
                        float eff_vx = sign_x * n_vx;
                        float eff_vy = sign_y * n_vy;
                        float eff_vz = sign_z * n_vz;
                        float eff_dvx = sign_x * delta_vx;
                        float eff_dvy = sign_y * delta_vy;
                        float eff_dvz = sign_z * delta_vz;

                        float dist_x = node_x - px;
                        float dist_y = node_y - py;
                        float dist_z = node_z - pz;

                        float p_m_ref = fmaxf(soa.m[p_idx], 1.0e-20f);
                        bool is_contact_node = is_multi_mat && ((node.m - m_val) > 1.0e-5f * node.m);
                        bool is_engaged_contact = is_contact_node &&
                                                  (m_val > 0.05f * p_m_ref) &&
                                                  ((node.m - m_val) > 0.01f * p_m_ref);
                        float w_sym = 1.0f;
                        float reg_dv_node = 1.0f;
                        if (is_contact_node) {
                            float rx_n = fabsf(dist_x) / dx;
                            float ry_n = fabsf(dist_y) / dy;
                            float rz_n = fabsf(dist_z) / dz;
                            float r_eucl = sqrtf(rx_n * rx_n + ry_n * ry_n + rz_n * rz_n);
                            w_sym = fminf(fmaxf(1.0f - r_eucl, 0.0f) * 2.0f, 1.0f);
                        }
                        float raw_vx = eff_vx, raw_vy = eff_vy, raw_vz = eff_vz;
                        if (!is_engaged_contact && is_standard) {
                            // On non-contact or trace-fringe Standard (linear-tent) nodes, dN_dx = +/-1/dx is O(1) even as
                            // the nodal weight Sx -> 0, so a fringe node with m_val = eps * m_p experiences an unphysical 1/eps
                            // force-acceleration blowup delta_v = dt * f_int / (eps * m_p).
                            // Moreover, because APIC scatters B_p into v_old on the next step, any unregularized
                            // outer-node acceleration feeds back into B_p -> v_old across steps.
                            float w_node_support = (!is_contact_node && node.w_sum > 1.0e-20f) ? node.w_sum : (m_val / p_m_ref);
                            float reg_dv = fminf(1.0f, fminf(w_node_support, m_val / p_m_ref));
                            reg_dv_node = reg_dv;
                            w_min_stencil = fminf(w_min_stencil, reg_dv);
                            float v_old_x = eff_vx - eff_dvx;
                            float v_old_y = eff_vy - eff_dvy;
                            float v_old_z = eff_vz - eff_dvz;
                            eff_dvx *= reg_dv;
                            eff_dvy *= reg_dv;
                            eff_dvz *= reg_dv;
                            eff_vx = v_old_x + eff_dvx;
                            eff_vy = v_old_y + eff_dvy;
                            eff_vz = v_old_z + eff_dvz;
                        }
                        if (is_standard) {
                            face_sup_x[(dist_x > 0.0f) ? 1 : 0] += (Sy * Sz) * reg_dv_node;
                            face_sup_y[(dist_y > 0.0f) ? 1 : 0] += (Sx * Sz) * reg_dv_node;
                            face_sup_z[(dist_z > 0.0f) ? 1 : 0] += (Sx * Sy) * reg_dv_node;
                        }

                        float grad_vx = eff_vx, grad_vy = eff_vy, grad_vz = eff_vz;
                        float grad_dvx = eff_dvx, grad_dvy = eff_dvy, grad_dvz = eff_dvz;
                        if (is_contact_node && !is_standard) {
                            // Scale-isolated multi-material contact gradient weighting (Directive 19):
                            // Keeps v_pic and delta_v_grid 100% unweighted for exact nodal momentum conservation,
                            // while weighting the inter-body contact velocity jump eff_dv by Material m's nodal
                            // mass share f_self = m_val / node.m when evaluating intra-body L_new and APIC B_new.
                            // Eliminates the 1/f_self minority-tail strain-rate singularity and APIC stagnation dipole.
                            float f_self = fminf(1.0f, fmaxf(0.0f, m_val / fmaxf(node.m, 1.0e-20f)));
                            grad_dvx = f_self * eff_dvx;
                            grad_dvy = f_self * eff_dvy;
                            grad_dvz = f_self * eff_dvz;
                            grad_vx = (eff_vx - eff_dvx) + grad_dvx;
                            grad_vy = (eff_vy - eff_dvy) + grad_dvy;
                            grad_vz = (eff_vz - eff_dvz) + grad_dvz;
                        } else if (!is_standard) {
                            float m_fs_ref = fmaxf(0.15f * p_m_ref, 1.0e-20f);
                            if (m_val < m_fs_ref) {
                                float reg_fs = fminf(1.0f, fmaxf(0.0f, m_val / m_fs_ref));
                                grad_dvx = reg_fs * eff_dvx;
                                grad_dvy = reg_fs * eff_dvy;
                                grad_dvz = reg_fs * eff_dvz;
                                grad_vx = (eff_vx - eff_dvx) + grad_dvx;
                                grad_vy = (eff_vy - eff_dvy) + grad_dvy;
                                grad_vz = (eff_vz - eff_dvz) + grad_dvz;
                            }
                        }

                        v_pic_x += weight * eff_vx;
                        v_pic_y += weight * eff_vy;
                        v_pic_z += weight * eff_vz;
                        if (d_diag_energy_cum != nullptr) {
                            v_pic_raw_x += weight * raw_vx;
                            sum_w_v2_raw += weight * (raw_vx * raw_vx + raw_vy * raw_vy + raw_vz * raw_vz);
                        }

                        v_b_mean_x += weight * grad_vx;
                        v_b_mean_y += weight * grad_vy;
                        v_b_mean_z += weight * grad_vz;
                        dv_b_mean_x += weight * grad_dvx;
                        dv_b_mean_y += weight * grad_dvy;
                        dv_b_mean_z += weight * grad_dvz;

                        delta_v_grid_x += weight * eff_dvx;
                        delta_v_grid_y += weight * eff_dvy;
                        delta_v_grid_z += weight * eff_dvz;

                        weight_sum += weight;
                        sum_w_v2 += weight * (eff_vx * eff_vx + eff_vy * eff_vy + eff_vz * eff_vz);
                        if (!is_contact_node) ke_p2g_diss_p += weight * node.ke_p2g_raw;
                        if (!is_contact_node && node.m_solid > 1.0e-20f) {
                            ep_grid += weight * node.plastic_strain;
                        } else if (is_contact_node && soa.ep_bar) {
                            ep_grid += weight * soa.ep_bar[p_idx];
                        }
                        q_fric_grid += (weight * w_sym) * node.q_fric;
                        t_interp_grid += weight * node.temperature;
                        dt_cond_grid += weight * node.dT_cond;

                        sum_wd_x += weight * dist_x;
                        sum_wd_y += weight * dist_y;
                        sum_wd_z += weight * dist_z;

                        sum_wxx += weight * dist_x * dist_x;
                        sum_wxy += weight * dist_x * dist_y;
                        sum_wxz += weight * dist_x * dist_z;
                        sum_wyy += weight * dist_y * dist_y;
                        sum_wyz += weight * dist_y * dist_z;
                        sum_wzz += weight * dist_z * dist_z;

                        // For Standard (linear tent), D_xx = xi*(1-xi)*dx^2 cancels identically in
                        // B_p * D_p^{-1} = sum v_i * dN_i on interior 2x2x2 stencils, avoiding 0/0 near nodes.
                        float b_grad_x = is_standard ? dN_dx : (weight * dist_x * D_inv_x);
                        float b_grad_y = is_standard ? dN_dy : (weight * dist_y * D_inv_y);
                        float b_grad_z = is_standard ? dN_dz : (weight * dist_z * D_inv_z);

                        sum_b_grad_x += b_grad_x;
                        sum_b_grad_y += b_grad_y;
                        sum_b_grad_z += b_grad_z;
                        sum_l_grad_x += dN_dx;
                        sum_l_grad_y += dN_dy;
                        sum_l_grad_z += dN_dz;
                        if (!is_standard) {
                            float v_fluid_est = fmaxf(0.0f, node.m - node.m_solid - node.m_energetic) * 1.0e-3f;
                            float vac_node = 1.0f - fminf(1.0f, (node.v_solid + v_fluid_est) / v_full_ref);
                            vac_mean += weight * vac_node;
                            vac_gx += vac_node * dN_dx;
                            vac_gy += vac_node * dN_dy;
                            vac_gz += vac_node * dN_dz;
                            if (!is_contact_node && vac_node < 0.65f) {
                                float w_jb = weight * fmaxf(0.0f, 1.0f - 1.5f * vac_node);
                                p_proj_grid += w_jb * node.pressure;
                                p_proj_w += w_jb;
                            }
                            if (d_dfgs) { const long long dsl_m = gv.dfgsSlotFromGridSlot(static_cast<long long>(node_idx)); if (dsl_m >= 0) max_dfgs_d_stencil = fmaxf(max_dfgs_d_stencil, d_dfgs[dsl_m].d_max); }
                        }

                        float rel_vx = grad_vx - v_prev_x;
                        float rel_vy = grad_vy - v_prev_y;
                        float rel_vz = grad_vz - v_prev_z;

                        A_mat[0][0] += weight * rel_vx * dist_x;
                        A_mat[0][1] += weight * rel_vx * dist_y;
                        A_mat[0][2] += weight * rel_vx * dist_z;

                        A_mat[1][0] += weight * rel_vy * dist_x;
                        A_mat[1][1] += weight * rel_vy * dist_y;
                        A_mat[1][2] += weight * rel_vy * dist_z;

                        A_mat[2][0] += weight * rel_vz * dist_x;
                        A_mat[2][1] += weight * rel_vz * dist_y;
                        A_mat[2][2] += weight * rel_vz * dist_z;

                        A_dv[0][0] += weight * grad_dvx * dist_x;
                        A_dv[0][1] += weight * grad_dvx * dist_y;
                        A_dv[0][2] += weight * grad_dvx * dist_z;
                        A_dv[1][0] += weight * grad_dvy * dist_x;
                        A_dv[1][1] += weight * grad_dvy * dist_y;
                        A_dv[1][2] += weight * grad_dvy * dist_z;
                        A_dv[2][0] += weight * grad_dvz * dist_x;
                        A_dv[2][1] += weight * grad_dvz * dist_y;
                        A_dv[2][2] += weight * grad_dvz * dist_z;

                        // Smooth nodal mass confidence weight strictly for strain-rate velocity gradient L_new:
                        // Keeps v_pic on exact unweighted partition-of-unity (exact linear & angular momentum conservation),
                        // while down-weighting noisy low-mass outer GIMP/B-spline/Standard fringe nodes when evaluating L_new at free surfaces.
                        float m_ref_p = fmaxf(0.15f * soa.m[p_idx], 1.0e-20f);
                        float w_grad = is_engaged_contact ? 1.0f : (is_standard ? (reg_dv_node * reg_dv_node) : fminf(1.0f, m_val / m_ref_p));
                        float wg = weight * w_grad;
                        v_grad_x += wg * grad_vx;
                        v_grad_y += wg * grad_vy;
                        v_grad_z += wg * grad_vz;
                        weight_grad_sum += wg;
                        sum_wgd_x += wg * dist_x;
                        sum_wgd_y += wg * dist_y;
                        sum_wgd_z += wg * dist_z;
                        sum_wgxx += wg * dist_x * dist_x;
                        sum_wgxy += wg * dist_x * dist_y;
                        sum_wgxz += wg * dist_x * dist_z;
                        sum_wgyy += wg * dist_y * dist_y;
                        sum_wgyz += wg * dist_y * dist_z;
                        sum_wgzz += wg * dist_z * dist_z;
                        A_grad[0][0] += wg * rel_vx * dist_x;
                        A_grad[0][1] += wg * rel_vx * dist_y;
                        A_grad[0][2] += wg * rel_vx * dist_z;
                        A_grad[1][0] += wg * rel_vy * dist_x;
                        A_grad[1][1] += wg * rel_vy * dist_y;
                        A_grad[1][2] += wg * rel_vy * dist_z;
                        A_grad[2][0] += wg * rel_vz * dist_x;
                        A_grad[2][1] += wg * rel_vz * dist_y;
                        A_grad[2][2] += wg * rel_vz * dist_z;

                        B_new[0][0] += rel_vx * b_grad_x;
                        B_new[0][1] += rel_vx * b_grad_y;
                        B_new[0][2] += rel_vx * b_grad_z;

                        B_new[1][0] += rel_vy * b_grad_x;
                        B_new[1][1] += rel_vy * b_grad_y;
                        B_new[1][2] += rel_vy * b_grad_z;

                        B_new[2][0] += rel_vz * b_grad_x;
                        B_new[2][1] += rel_vz * b_grad_y;
                        B_new[2][2] += rel_vz * b_grad_z;

                        L_new[0][0] += rel_vx * dN_dx;
                        L_new[0][1] += rel_vx * dN_dy;
                        L_new[0][2] += rel_vx * dN_dz;

                        L_new[1][0] += rel_vy * dN_dx;
                        L_new[1][1] += rel_vy * dN_dy;
                        L_new[1][2] += rel_vy * dN_dz;

                        L_new[2][0] += rel_vz * dN_dx;
                        L_new[2][1] += rel_vz * dN_dy;
                        L_new[2][2] += rel_vz * dN_dz;

                        L_dv[0][0] += grad_dvx * dN_dx;
                        L_dv[0][1] += grad_dvx * dN_dy;
                        L_dv[0][2] += grad_dvx * dN_dz;
                        L_dv[1][0] += grad_dvy * dN_dx;
                        L_dv[1][1] += grad_dvy * dN_dy;
                        L_dv[1][2] += grad_dvy * dN_dz;
                        L_dv[2][0] += grad_dvz * dN_dx;
                        L_dv[2][1] += grad_dvz * dN_dy;
                        L_dv[2][2] += grad_dvz * dN_dz;
                        if (d_diag_energy_cum != nullptr && is_multi_mat && d_mat_grid_p != nullptr && m_val > 1.0e-20f) {
                            long long mrow = mpm_mat_row(d_mat_tag, num_materials, num_nodes_total, p_mat, node_idx);
                            if (mrow >= 0) {
                                float inv_mv = 1.0f / m_val;
                                float dvb[3] = {
                                    grad_vx - sign_x * (d_mat_grid_p[mrow * 3 + 0] * inv_mv),
                                    grad_vy - sign_y * (d_mat_grid_p[mrow * 3 + 1] * inv_mv),
                                    grad_vz - sign_z * (d_mat_grid_p[mrow * 3 + 2] * inv_mv)
                                };
                                for (int r = 0; r < 3; ++r) {
                                    v_bard_pic[r] += weight * dvb[r];
                                    L_bard[r][0] += dvb[r] * dN_dx; L_bard[r][1] += dvb[r] * dN_dy; L_bard[r][2] += dvb[r] * dN_dz;
                                    A_bard[r][0] += weight * dvb[r] * dist_x; A_bard[r][1] += weight * dvb[r] * dist_y; A_bard[r][2] += weight * dvb[r] * dist_z;
                                }
                            }
                        }
                    }
                }
            }
        }
        if (any_missing_node) {
            weight_sum = fminf(weight_sum, 0.998f);
        }
    }

    float ep_smoothed = (weight_sum > 1.0e-7f) ? (ep_grid / weight_sum) : 0.0f;
    float q_fric_p = (weight_sum > 1.0e-7f) ? (q_fric_grid / weight_sum) : 0.0f;
    float t_interp_p = (weight_sum > 1.0e-7f) ? (t_interp_grid / weight_sum) : (soa.temperature ? soa.temperature[p_idx] : mat.T_room);
    float dt_cond_p = (weight_sum > 1.0e-7f) ? (dt_cond_grid / weight_sum) : 0.0f;
    float ke_diss_total = 0.0f;

    const bool diag_is_failed = has_failed_p || (soa.damage && soa.damage[p_idx] >= 0.99f);
    const bool diag_contact_any = (contact_weight_sum > 0.0f);
    uint32_t diag_mask = (1u << 0) |
                         (diag_is_failed ? (1u << 1) : 0u) |
                         (diag_contact_any ? (1u << 2) : 0u) |
                         ((weight_sum > 1.0e-7f && contact_weight_sum > 0.10f * weight_sum) ? (1u << 3) : 0u) |
                         (any_missing_node ? (1u << 4) : 0u);

    if (eff_transfer_scheme == 3 || eff_transfer_scheme == 4) {
        v_pic_raw_x = v_pic_x;
        sum_w_v2_raw = sum_w_v2;
    }
    float inv_w_diag = 0.0f;
    float v_pic_eff_x_diag = v_prev_x;
    float delta_x_diag = 0.0f, delta_y_diag = 0.0f, delta_z_diag = 0.0f;

    if (weight_sum <= 1.0e-7f) {
        v_pic_x = v_prev_x; v_pic_y = v_prev_y; v_pic_z = v_prev_z;
        v_pic_raw_x = v_prev_x;
        delta_v_grid_x = 0.0f; delta_v_grid_y = 0.0f; delta_v_grid_z = 0.0f;
    } else {
        float inv_w = 1.0f / weight_sum;
        inv_w_diag = inv_w;
        v_pic_x *= inv_w;
        v_pic_y *= inv_w;
        v_pic_z *= inv_w;
        v_pic_raw_x *= inv_w;
        v_pic_eff_x_diag = v_pic_x;
        v_b_mean_x *= inv_w;
        v_b_mean_y *= inv_w;
        v_b_mean_z *= inv_w;
        dv_b_mean_x *= inv_w;
        dv_b_mean_y *= inv_w;
        dv_b_mean_z *= inv_w;
        delta_v_grid_x *= inv_w;
        delta_v_grid_y *= inv_w;
        delta_v_grid_z *= inv_w;

        float delta_x = sum_wd_x * inv_w;
        float delta_y = sum_wd_y * inv_w;
        float delta_z = sum_wd_z * inv_w;
        delta_x_diag = delta_x; delta_y_diag = delta_y; delta_z_diag = delta_z;
        float shift_x = delta_x - geom_delta_x;
        float shift_y = delta_y - geom_delta_y;
        float shift_z = delta_z - geom_delta_z;

        if (truncated_open_bc) {
            diag_mask |= (1u << 5);
            // Stencil overhangs an open (Transmitting / Lysmer / Terminate) boundary:
            // shift v_pic back from the active centroid to the P2G scatter center (x_p + geom_delta)
            // using the particle's affine gradient B_p, and preserve B_p with zero artificial boundary strain.
            const bool has_B_p = (soa.B[0][0] != nullptr);
            if (velocity_scheme == 0 && has_B_p) {
                v_pic_x -= soa.B[0][0][p_idx] * shift_x + soa.B[0][1][p_idx] * shift_y + soa.B[0][2][p_idx] * shift_z;
                v_pic_y -= soa.B[1][0][p_idx] * shift_x + soa.B[1][1][p_idx] * shift_y + soa.B[1][2][p_idx] * shift_z;
                v_pic_z -= soa.B[2][0][p_idx] * shift_x + soa.B[2][1][p_idx] * shift_y + soa.B[2][2][p_idx] * shift_z;
            }
            for (int r = 0; r < 3; ++r) {
                for (int c = 0; c < 3; ++c) {
                    const float b_rc = has_B_p ? soa.B[r][c][p_idx] : 0.0f;
                    const float b_cr = has_B_p ? soa.B[c][r][p_idx] : 0.0f;
                    B_new[r][c] = b_rc;
                    L_new[r][c] = 0.5f * (b_rc - b_cr);
                    L_work[r][c] = 0.0f;
                    L_bard[r][c] = 0.0f;
                }
            }
        } else {
            // Remove single-pass (v_b_mean - v_prev) offset so B_new and L_new are strictly centered around v_b_mean
            float dv_p[3] = {v_b_mean_x - v_prev_x, v_b_mean_y - v_prev_y, v_b_mean_z - v_prev_z};
            float dv_g[3] = {dv_b_mean_x, dv_b_mean_y, dv_b_mean_z};
            float bg[3] = {sum_b_grad_x, sum_b_grad_y, sum_b_grad_z};
            float lg[3] = {sum_l_grad_x, sum_l_grad_y, sum_l_grad_z};
            float sum_wd[3] = {sum_wd_x, sum_wd_y, sum_wd_z};
            for (int r = 0; r < 3; ++r) {
                for (int c = 0; c < 3; ++c) {
                    B_new[r][c] -= dv_p[r] * bg[c];
                    L_new[r][c] -= dv_p[r] * lg[c];
                    A_mat[r][c] -= dv_p[r] * sum_wd[c];
                    L_dv[r][c]  -= dv_g[r] * lg[c];
                    A_dv[r][c]  -= dv_g[r] * sum_wd[c];
                }
            }
            if (d_diag_energy_cum != nullptr) {
                float vbp[3] = {v_bard_pic[0] * inv_w, v_bard_pic[1] * inv_w, v_bard_pic[2] * inv_w};
                for (int r = 0; r < 3; ++r) {
                    for (int c = 0; c < 3; ++c) {
                        L_bard[r][c] -= vbp[r] * lg[c];
                        A_bard[r][c] -= vbp[r] * sum_wd[c];
                    }
                }
            }

            // Detect boundary stencil truncation where centroid is offset from particle position,
            // or GIMP transfer scheme where D is non-constant across cell (requiring D^{-1} for APIC B_new).
            // Note: Interior GIMP and Standard stencils already evaluate exact work-conjugate L_new = sum v_i * dN_i.
            const bool bdy_w_lt = (weight_sum < 0.999f);
            const bool bdy_shift = (fabsf(shift_x) > 1.0e-4f * dx ||
                                    fabsf(shift_y) > 1.0e-4f * dy ||
                                    fabsf(shift_z) > 1.0e-4f * dz);
            bool is_boundary_stencil = (bdy_w_lt || bdy_shift);
            if (bdy_w_lt) diag_mask |= (1u << 6);
            if (bdy_shift) diag_mask |= (1u << 7);
            if (!is_boundary_stencil && weight_grad_sum < 0.999f * weight_sum) diag_mask |= (1u << 15);
            if (diag_contact_any && weight_grad_sum < 0.999f * weight_sum) diag_mask |= (1u << 16);

            if (is_boundary_stencil || eff_transfer_scheme == 1) {
                float D00 = sum_wxx - weight_sum * delta_x * delta_x;
                float D01 = sum_wxy - weight_sum * delta_x * delta_y;
                float D02 = sum_wxz - weight_sum * delta_x * delta_z;
                float D11 = sum_wyy - weight_sum * delta_y * delta_y;
                float D12 = sum_wyz - weight_sum * delta_y * delta_z;
                float D22 = sum_wzz - weight_sum * delta_z * delta_z;

                float det_D = D00 * (D11 * D22 - D12 * D12) - D01 * (D01 * D22 - D12 * D02) + D02 * (D01 * D12 - D11 * D02);
                float det_ref_abs = (1.0f / 64.0f) * (dx * dx) * (dy * dy) * (dz * dz);
                float Dn00 = D00 / (dx * dx);
                float Dn11 = D11 / (dy * dy);
                float Dn22 = D22 / (dz * dz);
                float Dn_min_diag = fminf(Dn00, fminf(Dn11, Dn22));
                float Dn_max_diag = fmaxf(Dn00, fmaxf(Dn11, Dn22));
                bool is_well_conditioned = (weight_sum > 0.25f) &&
                                           (det_D > 1.0e-3f * det_ref_abs) &&
                                           (Dn_min_diag > 0.05f * 0.25f) &&
                                           (Dn_min_diag > 0.12f * Dn_max_diag);

                if (is_well_conditioned) {
                    if (is_boundary_stencil) {
                        diag_mask |= (1u << 8);
                        if (diag_contact_any) diag_mask |= (1u << 9);
                    }
                    float inv_det = 1.0f / det_D;
                    float D_inv_mat[3][3];
                    D_inv_mat[0][0] =  (D11 * D22 - D12 * D12) * inv_det;
                    D_inv_mat[0][1] = -(D01 * D22 - D12 * D02) * inv_det;
                    D_inv_mat[0][2] =  (D01 * D12 - D11 * D02) * inv_det;
                    D_inv_mat[1][0] = D_inv_mat[0][1];
                    D_inv_mat[1][1] =  (D00 * D22 - D02 * D02) * inv_det;
                    D_inv_mat[1][2] = -(D00 * D12 - D01 * D02) * inv_det;
                    D_inv_mat[2][0] = D_inv_mat[0][2];
                    D_inv_mat[2][1] = D_inv_mat[1][2];
                    D_inv_mat[2][2] =  (D00 * D11 - D01 * D01) * inv_det;

                    for (int r = 0; r < 3; ++r) {
                        for (int c = 0; c < 3; ++c) {
                            float val = A_mat[r][0] * D_inv_mat[0][c] + A_mat[r][1] * D_inv_mat[1][c] + A_mat[r][2] * D_inv_mat[2][c];
                            B_new[r][c] = val;
                            if (is_boundary_stencil) {
                                L_new[r][c] = val;
                                L_dv[r][c] = A_dv[r][0] * D_inv_mat[0][c] + A_dv[r][1] * D_inv_mat[1][c] + A_dv[r][2] * D_inv_mat[2][c];
                                if (d_diag_energy_cum != nullptr) {
                                    L_bard[r][c] = A_bard[r][0] * D_inv_mat[0][c] + A_bard[r][1] * D_inv_mat[1][c] + A_bard[r][2] * D_inv_mat[2][c];
                                }
                            }
                        }
                    }
                } else {
                    b_fit_valid = false;
                    if (is_boundary_stencil) {
                        diag_mask |= (1u << 10);
                        if (!diag_is_failed) diag_mask |= (1u << 11);
                        if (diag_contact_any) diag_mask |= (1u << 12);
                        const bool has_B_fb = (soa.B[0][0] != nullptr);
                        for (int r = 0; r < 3; ++r) {
                            for (int c = 0; c < 3; ++c) {
                                const float b_rc = has_B_fb ? soa.B[r][c][p_idx] : 0.0f;
                                const float b_cr = has_B_fb ? soa.B[c][r][p_idx] : 0.0f;
                                B_new[r][c] = b_rc;
                                L_new[r][c] = 0.5f * (b_rc - b_cr);
                                L_dv[r][c] = 0.0f;
                                L_bard[r][c] = 0.0f;
                            }
                        }
                    } else {
                        diag_mask |= (1u << 13);
                        for (int r = 0; r < 3; ++r) {
                            for (int c = 0; c < 3; ++c) {
                                B_new[r][c] = L_new[r][c];
                            }
                        }
                    }
                }
            }
            if (eff_transfer_scheme != 0 && b_fit_valid && weight_grad_sum > 0.25f && weight_grad_sum < 0.999f * weight_sum) {
                // Free-surface nodal mass asymmetry (GIMP / B-Spline / Cubic B-Spline):
                // v_pic remains unweighted for exact linear and angular momentum conservation,
                // while L_new is evaluated via mass-confidence-weighted 3x3 covariance inversion to eliminate
                // low-mass outer GIMP/B-spline vacuum-fringe velocity noise from corrupting the plastic strain rate.
                float inv_wg = 1.0f / weight_grad_sum;
                float dgx = sum_wgd_x * inv_wg;
                float dgy = sum_wgd_y * inv_wg;
                float dgz = sum_wgd_z * inv_wg;
                float v_ref_g[3] = {v_grad_x * inv_wg - v_prev_x, v_grad_y * inv_wg - v_prev_y, v_grad_z * inv_wg - v_prev_z};
                float sum_wgd[3] = {sum_wgd_x, sum_wgd_y, sum_wgd_z};
                for (int r = 0; r < 3; ++r) {
                    for (int c = 0; c < 3; ++c) {
                        A_grad[r][c] -= v_ref_g[r] * sum_wgd[c];
                    }
                }
                float D00 = sum_wgxx - weight_grad_sum * dgx * dgx;
                float D01 = sum_wgxy - weight_grad_sum * dgx * dgy;
                float D02 = sum_wgxz - weight_grad_sum * dgx * dgz;
                float D11 = sum_wgyy - weight_grad_sum * dgy * dgy;
                float D12 = sum_wgyz - weight_grad_sum * dgy * dgz;
                float D22 = sum_wgzz - weight_grad_sum * dgz * dgz;
                float det_D = D00 * (D11 * D22 - D12 * D12) - D01 * (D01 * D22 - D12 * D02) + D02 * (D01 * D12 - D11 * D02);
                float det_ref_abs = (1.0f / 64.0f) * (dx * dx) * (dy * dy) * (dz * dz);
                float Dn00 = D00 / (dx * dx);
                float Dn11 = D11 / (dy * dy);
                float Dn22 = D22 / (dz * dz);
                float Dn_min_diag = fminf(Dn00, fminf(Dn11, Dn22));
                float Dn_max_diag = fmaxf(Dn00, fmaxf(Dn11, Dn22));
                if (det_D > 1.0e-3f * det_ref_abs && Dn_min_diag > 0.05f * 0.25f && Dn_min_diag > 0.12f * Dn_max_diag) {
                    diag_mask |= (1u << 14);
                    float inv_det = 1.0f / det_D;
                    float D_inv_mat[3][3];
                    D_inv_mat[0][0] =  (D11 * D22 - D12 * D12) * inv_det;
                    D_inv_mat[0][1] = -(D01 * D22 - D12 * D02) * inv_det;
                    D_inv_mat[0][2] =  (D01 * D12 - D11 * D02) * inv_det;
                    D_inv_mat[1][0] = D_inv_mat[0][1];
                    D_inv_mat[1][1] =  (D00 * D22 - D02 * D02) * inv_det;
                    D_inv_mat[1][2] = -(D00 * D12 - D01 * D02) * inv_det;
                    D_inv_mat[2][0] = D_inv_mat[0][2];
                    D_inv_mat[2][1] = D_inv_mat[1][2];
                    D_inv_mat[2][2] =  (D00 * D11 - D01 * D01) * inv_det;
                    for (int r = 0; r < 3; ++r) {
                        for (int c = 0; c < 3; ++c) {
                            L_new[r][c] = A_grad[r][0] * D_inv_mat[0][c] + A_grad[r][1] * D_inv_mat[1][c] + A_grad[r][2] * D_inv_mat[2][c];
                        }
                    }
                }
            }
            if (eff_transfer_scheme != 0 && b_fit_valid && !is_fluid_water && !is_energetic_p && !has_failed_p &&
                p_proj_w > 0.25f * weight_sum && (!d_dfgs || max_dfgs_d_stencil < 0.25f)) {
                p_proj_sup = fminf(1.0f, fmaxf(0.0f, (p_proj_w * inv_w - 0.25f) * 2.0f));
                p_proj_val = p_proj_grid / p_proj_w;
            }
            float fs_delta_D_nn = 0.0f;
            float fs_nf[3] = {0.0f, 0.0f, 0.0f};
            if (eff_transfer_scheme != 0 && b_fit_valid && !is_fluid_water && !is_energetic_p && !has_failed_p && dt > 1.0e-12f) {
                // 3D orientation-invariant free-surface traction-free (sigma_nn = 0) normal-strain reconstruction (Directive 19):
                // Detects true solid-vacuum boundaries via total nodal volume occupancy (vac_node == 0 identically across all
                // bulk interiors and multi-material contact interfaces). Reconstructs the unresolved sub-particle normal
                // thinning rate D_nn along nf = grad(vac) / |grad(vac)| whenever trial normal traction sig_nn_uncorr > 0,
                // eliminating fake multi-GPa hydrostatic tension locking on 1-particle-thick bulging free surfaces.
                float vgx = vac_gx - (vac_mean * inv_w) * lg[0];
                float vgy = vac_gy - (vac_mean * inv_w) * lg[1];
                float vgz = vac_gz - (vac_mean * inv_w) * lg[2];
                float vg_mag = sqrtf(vgx * vgx + vgy * vgy + vgz * vgz);
                float vg_norm = vg_mag * fminf(dx, fminf(dy, dz));
                if (vg_norm > 0.15f) {
                    float s_fs = fminf(1.0f, (vg_norm - 0.15f) / 0.20f);
                    float inv_vg = 1.0f / vg_mag;
                    fs_nf[0] = vgx * inv_vg;
                    fs_nf[1] = vgy * inv_vg;
                    fs_nf[2] = vgz * inv_vg;

                    float D00_fs = L_new[0][0], D11_fs = L_new[1][1], D22_fs = L_new[2][2];
                    float D01_fs = 0.5f * (L_new[0][1] + L_new[1][0]);
                    float D12_fs = 0.5f * (L_new[1][2] + L_new[2][1]);
                    float D20_fs = 0.5f * (L_new[2][0] + L_new[0][2]);
                    float tr_D_fs = D00_fs + D11_fs + D22_fs;
                    float D_nn_fs = fs_nf[0] * (D00_fs * fs_nf[0] + D01_fs * fs_nf[1] + D20_fs * fs_nf[2]) +
                                    fs_nf[1] * (D01_fs * fs_nf[0] + D11_fs * fs_nf[1] + D12_fs * fs_nf[2]) +
                                    fs_nf[2] * (D20_fs * fs_nf[0] + D12_fs * fs_nf[1] + D22_fs * fs_nf[2]);
                    float D_tan_fs = tr_D_fs - D_nn_fs;

                    float s0 = soa.sigma_voigt[0][p_idx], s1 = soa.sigma_voigt[1][p_idx], s2 = soa.sigma_voigt[2][p_idx];
                    float s3 = soa.sigma_voigt[3][p_idx], s4 = soa.sigma_voigt[4][p_idx], s5 = soa.sigma_voigt[5][p_idx];
                    float sig_nn_fs = fs_nf[0] * (s0 * fs_nf[0] + s3 * fs_nf[1] + s5 * fs_nf[2]) +
                                      fs_nf[1] * (s3 * fs_nf[0] + s1 * fs_nf[1] + s4 * fs_nf[2]) +
                                      fs_nf[2] * (s5 * fs_nf[0] + s4 * fs_nf[1] + s2 * fs_nf[2]);

                    float E_fs = fmaxf(mat.youngs_modulus, 1.0e6f);
                    float nu_fs = fminf(0.49f, fmaxf(0.0f, mat.poissons_ratio));
                    float G_fs = E_fs / (2.0f * (1.0f + nu_fs));
                    float K_fs = E_fs / (3.0f * (1.0f - 2.0f * nu_fs));
                    float M_fs = K_fs + (4.0f / 3.0f) * G_fs;
                    float lam_fs = K_fs - (2.0f / 3.0f) * G_fs;

                    float sig_nn_uncorr = sig_nn_fs + (M_fs * D_nn_fs + lam_fs * D_tan_fs) * dt;
                    if (sig_nn_uncorr > 0.0f) {
                        float J_cur_fs = (soa.V0[p_idx] > 1.0e-30f) ? (soa.V[p_idx] / soa.V0[p_idx]) : 1.0f;
                        float max_contract_deps = fminf(0.10f, fmaxf(0.0f, logf(fmaxf(J_cur_fs, 1.0f)) + tr_D_fs * dt));
                        float corr_deps = -fminf(sig_nn_uncorr / M_fs, max_contract_deps);
                        fs_delta_D_nn = s_fs * (corr_deps / dt);
                        for (int r = 0; r < 3; ++r) {
                            for (int c = 0; c < 3; ++c) {
                                L_new[r][c] += fs_delta_D_nn * fs_nf[r] * fs_nf[c];
                            }
                        }
                    }
                }
            }
            for (int r = 0; r < 3; ++r) {
                for (int c = 0; c < 3; ++c) {
                    L_work[r][c] = fminf(fmaxf(L_new[r][c] - 0.5f * L_dv[r][c], -max_B), max_B);
                }
            }
            if (eff_transfer_scheme == 0 && !is_boundary_stencil) {
                // On complete 2x2x2 linear-tent stencils, evaluate directional stencil-plane support
                // s_axis[a] = min(face_sup[a][0], face_sup[a][1])^2 along each spatial derivative axis a.
                // This damps noisy normal derivatives across under-supported outer free-surface nodes while
                // preserving well-supported in-plane tangential derivatives and reconstructing the zero-normal-stress
                // free-surface Poisson contraction on the normal diagonal.
                float rx = (px / dx) - static_cast<float>(base_i) - 0.5f;
                float ry = (py / dy) - static_cast<float>(base_j) - 0.5f;
                float rz = (pz / dz) - static_cast<float>(base_k) - 0.5f;
                float sx_min = fminf(1.0f - fabsf(rx), fabsf(rx));
                float sy_min = fminf(1.0f - fabsf(ry), fabsf(ry));
                float sz_min = fminf(1.0f - fabsf(rz), fabsf(rz));
                float reg_x = (sx_min * sx_min) / (sx_min * sx_min + 1.0e-4f);
                float reg_y = (sy_min * sy_min) / (sy_min * sy_min + 1.0e-4f);
                float reg_z = (sz_min * sz_min) / (sz_min * sz_min + 1.0e-4f);
                float reg_grad[3] = {reg_x, reg_y, reg_z};
                float wx_sup = fminf(1.0f, fminf(face_sup_x[0], face_sup_x[1]));
                float wy_sup = fminf(1.0f, fminf(face_sup_y[0], face_sup_y[1]));
                float wz_sup = fminf(1.0f, fminf(face_sup_z[0], face_sup_z[1]));
                float s_axis[3] = {wx_sup * wx_sup, wy_sup * wy_sup, wz_sup * wz_sup};
                float L_rel[3][3];
                for (int r = 0; r < 3; ++r) {
                    for (int c = 0; c < 3; ++c) {
                        float w_rc = 0.5f * (B_new[r][c] - B_new[c][r]);
                        L_rel[r][c] = s_axis[c] * (L_new[r][c] - w_rc);
                    }
                }
                float D_rel[3][3];
                for (int r = 0; r < 3; ++r) {
                    for (int c = 0; c < 3; ++c) {
                        D_rel[r][c] = 0.5f * (L_rel[r][c] + L_rel[c][r]) * reg_grad[r] * reg_grad[c];
                    }
                }
                float nu_fs = fminf(0.49f, fmaxf(0.0f, mat.poissons_ratio));
                float c_fs = -nu_fs / (1.0f - nu_fs);
                float d_diag[3] = {D_rel[0][0], D_rel[1][1], D_rel[2][2]};
                for (int a = 0; a < 3; ++a) {
                    int b = (a + 1) % 3;
                    int c = (a + 2) % 3;
                    float s_tan = fminf(s_axis[b], s_axis[c]) * (1.0f - s_axis[a]);
                    D_rel[a][a] = d_diag[a] + s_tan * c_fs * (d_diag[b] + d_diag[c]);
                }
                for (int r = 0; r < 3; ++r) {
                    for (int c = 0; c < 3; ++c) {
                        float w_rc = 0.5f * (B_new[r][c] - B_new[c][r]);
                        L_new[r][c] = w_rc + D_rel[r][c];
                    }
                }
            }

            float ke_g2p_diss_p = 0.0f;
            if (b_fit_valid && (velocity_scheme == 0 || velocity_scheme == 1)) {
                float vp2_u = v_pic_x * v_pic_x + v_pic_y * v_pic_y + v_pic_z * v_pic_z;
                float tr_AB = 0.0f;
                if (velocity_scheme == 0) {
                    for (int r = 0; r < 3; ++r) {
                        for (int c = 0; c < 3; ++c) {
                            tr_AB += A_mat[r][c] * B_new[r][c];
                        }
                    }
                }
                ke_g2p_diss_p = 0.5f * fmaxf(0.0f, sum_w_v2 * inv_w - vp2_u - tr_AB * inv_w);
            }
            if (velocity_scheme == 0 || velocity_scheme == 1) {
                ke_diss_total = ke_p2g_diss_p + ke_g2p_diss_p;
            }

            // Shift v_pic from active stencil centroid back to P2G scatter center (x_p + geom_delta) to eliminate boundary centroid velocity error
            if (velocity_scheme == 0) {
                v_pic_x -= (B_new[0][0] * shift_x + B_new[0][1] * shift_y + B_new[0][2] * shift_z);
                v_pic_y -= (B_new[1][0] * shift_x + B_new[1][1] * shift_y + B_new[1][2] * shift_z);
                v_pic_z -= (B_new[2][0] * shift_x + B_new[2][1] * shift_y + B_new[2][2] * shift_z);
            }
            if (fs_delta_D_nn != 0.0f) {
                for (int r = 0; r < 3; ++r) {
                    for (int c = 0; c < 3; ++c) {
                        B_new[r][c] += fs_delta_D_nn * fs_nf[r] * fs_nf[c];
                    }
                }
            }
        }
    }

    float target_vx = v_pic_x;
    float target_vy = v_pic_y;
    float target_vz = v_pic_z;

    float contact_fraction = (is_multi_mat && weight_sum > 1.0e-7f) ? (contact_weight_sum / weight_sum) : 0.0f;
    (void)contact_fraction;

    // True APIC (Jiang et al. 2015): target_v = v_pic and B_p = B_new uniformly across both intact and
    // failed/damaged particles when velocity_scheme == 0. Uniform velocity transfer across intact/failed
    // interfaces strictly conserves linear and angular momentum and eliminates hybrid APIC/FLIP ratcheting.
    if (velocity_scheme == 0) {
        target_vx = v_pic_x;
        target_vy = v_pic_y;
        target_vz = v_pic_z;
    } else if (velocity_scheme == 2) {
        float alpha = fminf(fmaxf(flip_blend, 0.0f), 1.0f);
        float v_flip_x = v_prev_x + delta_v_grid_x;
        float v_flip_y = v_prev_y + delta_v_grid_y;
        float v_flip_z = v_prev_z + delta_v_grid_z;
        target_vx = alpha * v_flip_x + (1.0f - alpha) * v_pic_x;
        target_vy = alpha * v_flip_y + (1.0f - alpha) * v_pic_y;
        target_vz = alpha * v_flip_z + (1.0f - alpha) * v_pic_z;
    }

    float v_max_limit = 25000.0f;
    float final_vx = fminf(fmaxf(target_vx, -v_max_limit), v_max_limit);
    float final_vy = fminf(fmaxf(target_vy, -v_max_limit), v_max_limit);
    float final_vz = fminf(fmaxf(target_vz, -v_max_limit), v_max_limit);

    soa.v[0][p_idx] = final_vx;
    soa.v[1][p_idx] = final_vy;
    soa.v[2][p_idx] = final_vz;

    // Store particle velocity gradient B_p for APIC P2G transfer, and use true velocity gradient L_new for constitutive stress update
    float L_eff[3][3];
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            if (fabsf(B_new[r][c]) > max_B || fabsf(L_new[r][c]) > max_B) diag_mask |= (1u << 17);
            float b_val = fminf(fmaxf(B_new[r][c], -max_B), max_B);
            if (soa.B[r][c]) soa.B[r][c][p_idx] = (velocity_scheme == 0) ? b_val : 0.0f;
            float l_val = fminf(fmaxf(L_new[r][c], -max_B), max_B);
            if constexpr (!FUSE_STRESS) {
                if (soa.L_grad[r][c] && soa.L_grad[r][c] != soa.B[r][c]) {
                    soa.L_grad[r][c][p_idx] = l_val;
                }
            } else {
                L_eff[r][c] = l_val;
            }
        }
    }

    if (d_diag_cum != nullptr || d_diag_step != nullptr) {
        mpm_diag_record_g2p(d_diag_cum, d_diag_step, obj_id, diag_mask);
    }

    double ke_aff_g2p_diag = 0.0;
    if (d_diag_energy_cum != nullptr && velocity_scheme == 0 && soa.B[0][0] != nullptr && weight_sum > 1.0e-7f) {
        double Dc00 = static_cast<double>(sum_wxx * inv_w_diag) - static_cast<double>(delta_x_diag) * static_cast<double>(delta_x_diag);
        double Dc01 = static_cast<double>(sum_wxy * inv_w_diag) - static_cast<double>(delta_x_diag) * static_cast<double>(delta_y_diag);
        double Dc02 = static_cast<double>(sum_wxz * inv_w_diag) - static_cast<double>(delta_x_diag) * static_cast<double>(delta_z_diag);
        double Dc11 = static_cast<double>(sum_wyy * inv_w_diag) - static_cast<double>(delta_y_diag) * static_cast<double>(delta_y_diag);
        double Dc12 = static_cast<double>(sum_wyz * inv_w_diag) - static_cast<double>(delta_y_diag) * static_cast<double>(delta_z_diag);
        double Dc22 = static_cast<double>(sum_wzz * inv_w_diag) - static_cast<double>(delta_z_diag) * static_cast<double>(delta_z_diag);
        double tr_bdb = 0.0;
        for (int r = 0; r < 3; ++r) {
            double b0 = static_cast<double>(soa.B[r][0][p_idx]);
            double b1 = static_cast<double>(soa.B[r][1][p_idx]);
            double b2 = static_cast<double>(soa.B[r][2][p_idx]);
            tr_bdb += b0 * (Dc00 * b0 + Dc01 * b1 + Dc02 * b2)
                    + b1 * (Dc01 * b0 + Dc11 * b1 + Dc12 * b2)
                    + b2 * (Dc02 * b0 + Dc12 * b1 + Dc22 * b2);
        }
        ke_aff_g2p_diag = 0.5 * static_cast<double>(m_p_diag) * tr_bdb;
    }
    const float pre_bc_vx = final_vx, pre_bc_vy = final_vy, pre_bc_vz = final_vz;

    integrate_particle_position_and_bc(p_idx, dt, final_vx, final_vy, final_vz,
                                       soa, nx, ny, nz, dx, dy, dz, xmin, ymin, zmin,
                                       bc_x_min, bc_x_max, bc_y_min, bc_y_max, bc_z_min, bc_z_max,
                                       is_fluid_water, is_energetic_p, zonal_params, d_boundary_flags);

    // Apply interfacial frictional heating and grid-mediated thermal conduction before stress update
    if ((enable_frictional_heating || enable_thermal_conduction) && !is_fluid_water && !is_energetic_p && mat.Cp > 0.0f && soa.e_int && soa.temperature) {
        bool thermal_updated = false;
        float e_int_cur = soa.e_int[p_idx];
        float temp_cur = soa.temperature[p_idx];
        if (enable_frictional_heating && q_fric_p > 0.0f) {
            e_int_cur += q_fric_p;
            temp_cur = mat.T_room + e_int_cur / mat.Cp;
            thermal_updated = true;
        }
        if (enable_thermal_conduction) {
            float dT_total = dt_cond_p;
            if (fabsf(dT_total) > 1.0e-6f) {
                e_int_cur = fmaxf(0.0f, e_int_cur + mat.Cp * dT_total);
                temp_cur = mat.T_room + e_int_cur / mat.Cp;
                thermal_updated = true;
            }
        }
        if (thermal_updated) {
            soa.e_int[p_idx] = e_int_cur;
            soa.temperature[p_idx] = temp_cur;
        }
    }

    double w_mid_diag = 0.0, w_old_diag = 0.0, w_vol_diag = 0.0, w_mid_bard_diag = 0.0;
    if constexpr (FUSE_STRESS) {
        float V_prev_diag = 0.0f;
        float sig_old_diag[3][3] = {{0,0,0},{0,0,0},{0,0,0}};
        const bool alive_pre_stress = (d_diag_energy_cum != nullptr) && (!soa.state || soa.state[p_idx] != 2) && (soa.m[p_idx] > 0.0f);
        if (alive_pre_stress) {
            V_prev_diag = soa.V[p_idx];
            load_particle_stress_matrix(soa, p_idx, sig_old_diag);
        }
        update_particle_stress_constitutive(p_idx, dt, L_eff, soa, mat, ep_smoothed, enable_impact_welding, fminf(dx, fminf(dy, dz)), (eff_transfer_scheme == 1), L_work, ke_diss_total, p_proj_sup, p_proj_val, dx, dy, dz);
        if (alive_pre_stress) {
            float V_new_diag = soa.V[p_idx];
            float sig_new_diag[3][3];
            load_particle_stress_matrix(soa, p_idx, sig_new_diag);
            double V_mid = 0.5 * (static_cast<double>(V_prev_diag) + static_cast<double>(V_new_diag));
            double tr_deps_d = 0.0;
            for (int r = 0; r < 3; ++r) {
                for (int c = 0; c < 3; ++c) {
                    double de = 0.5 * (static_cast<double>(L_eff[r][c]) + static_cast<double>(L_eff[c][r])) * static_cast<double>(dt);
                    double de_b = 0.5 * (static_cast<double>(L_bard[r][c]) + static_cast<double>(L_bard[c][r])) * static_cast<double>(dt);
                    if (r == c) tr_deps_d += de;
                    double so = static_cast<double>(sig_old_diag[r][c]);
                    double sn = static_cast<double>(sig_new_diag[r][c]);
                    w_old_diag += static_cast<double>(V_prev_diag) * so * de;
                    w_mid_diag += V_mid * 0.5 * (so + sn) * de;
                    w_mid_bard_diag += V_mid * 0.5 * (so + sn) * de_b;
                }
            }
            double tr_sig_mid = 0.5 * (static_cast<double>(sig_old_diag[0][0] + sig_old_diag[1][1] + sig_old_diag[2][2]) +
                                       static_cast<double>(sig_new_diag[0][0] + sig_new_diag[1][1] + sig_new_diag[2][2]));
            w_vol_diag = V_mid * (tr_sig_mid / 3.0) * tr_deps_d;
        }
    } else if (is_energetic_p && soa.e_int && ke_diss_total > 0.0f) {
        soa.e_int[p_idx] = fmaxf(0.0f, soa.e_int[p_idx] + ke_diss_total);
    }

    // Density-Based Particle Erosion (Standalone MPM or when not deferred to FV Coupler)
    if (mat.enable_density_erosion && (!soa.state || soa.state[p_idx] != 2) && soa.m[p_idx] > 0.0f) {
        const bool is_fluid_or_energetic = is_fluid_water || is_energetic_p;
        const bool defer_to_fv = defer_fv_erosion_to_coupler && mat.erode_to_fv_grid && is_fluid_or_energetic;
        if (!defer_to_fv) {
            const float m_p = soa.m[p_idx];
            const float V_p = fmaxf(soa.V[p_idx], 1.0e-30f);
            const float V0_p = fmaxf(soa.V0[p_idx], 1.0e-30f);
            const float rho_p = m_p / V_p;
            const float rho0 = (is_fluid_water && mat.tait_rho0 > 0.0f) ? mat.tait_rho0 : mat.density;
            const float rho_thresh = fmaxf(mat.erosion_min_density, mat.erosion_min_density_ratio * rho0);
            const float lam_p = soa.lambda ? soa.lambda[p_idx] : 0.0f;
            const bool burn_ready = !is_energetic_p || (lam_p >= 0.5f || V_p > 1.05f * V0_p);
            if (rho_thresh > 0.0f && burn_ready && rho_p < rho_thresh) {
                if (soa.state) soa.state[p_idx] = 2;
                soa.m[p_idx] = 0.0f;
                soa.v[0][p_idx] = 0.0f; soa.v[1][p_idx] = 0.0f; soa.v[2][p_idx] = 0.0f;
                if (soa.B[0][0]) {
                    for (int r = 0; r < 3; ++r) {
                        for (int c = 0; c < 3; ++c) {
                            soa.B[r][c][p_idx] = 0.0f;
                        }
                    }
                }
                store_particle_stress_isotropic(soa, p_idx, 0.0f);
                if (d_boundary_flags) {
                    d_boundary_flags[1] = 1;
                }
            }
        }
    }

    // Damage-Based Particle Erosion (deactivates particle when cumulative damage >= max_damage)
    if (mat.enable_damage_erosion && (!soa.state || soa.state[p_idx] != 2) && soa.m[p_idx] > 0.0f) {
        const float dmg_thresh = (mat.max_damage > 0.0f) ? mat.max_damage : 1.0f;
        const float dmg_p = soa.damage ? soa.damage[p_idx] : 0.0f;
        if (dmg_p >= dmg_thresh) {
            if (soa.state) soa.state[p_idx] = 2;
            soa.m[p_idx] = 0.0f;
            soa.v[0][p_idx] = 0.0f; soa.v[1][p_idx] = 0.0f; soa.v[2][p_idx] = 0.0f;
            if (soa.B[0][0]) {
                for (int r = 0; r < 3; ++r) {
                    for (int c = 0; c < 3; ++c) {
                        soa.B[r][c][p_idx] = 0.0f;
                    }
                }
            }
            store_particle_stress_isotropic(soa, p_idx, 0.0f);
            if (d_boundary_flags) {
                d_boundary_flags[1] = 1;
            }
        }
    }

    if (d_diag_energy_cum != nullptr) {
        const double m_d = static_cast<double>(m_p_diag);
        const double v_pre_sq = static_cast<double>(pre_bc_vx) * pre_bc_vx +
                                static_cast<double>(pre_bc_vy) * pre_bc_vy +
                                static_cast<double>(pre_bc_vz) * pre_bc_vz;
        double de_regdv = 0.0, de_proj = 0.0, dp_regdv = 0.0;
        if (weight_sum > 1.0e-7f) {
            de_regdv = 0.5 * m_d * (static_cast<double>(sum_w_v2_raw) - static_cast<double>(sum_w_v2)) * static_cast<double>(inv_w_diag);
            de_proj = 0.5 * m_d * static_cast<double>(sum_w_v2) * static_cast<double>(inv_w_diag) - (0.5 * m_d * v_pre_sq + ke_aff_g2p_diag);
            dp_regdv = m_d * static_cast<double>(v_pic_eff_x_diag - v_pic_raw_x);
        }
        const bool exited_now = ((soa.state && soa.state[p_idx] == 2) || soa.m[p_idx] <= 0.0f);
        double de_pbc = 0.0, dp_pbc = 0.0, m_exit = 0.0, px_exit = 0.0, e_exit = 0.0;
        if (exited_now) {
            m_exit = m_d;
            px_exit = m_d * static_cast<double>(pre_bc_vx);
            double ie_exit = soa.e_int ? (m_d * static_cast<double>(soa.e_int[p_idx])) : 0.0;
            e_exit = 0.5 * m_d * v_pre_sq + ke_aff_g2p_diag + ie_exit;
        } else {
            double vx_post = static_cast<double>(soa.v[0][p_idx]);
            double vy_post = static_cast<double>(soa.v[1][p_idx]);
            double vz_post = static_cast<double>(soa.v[2][p_idx]);
            de_pbc = 0.5 * m_d * (v_pre_sq - (vx_post * vx_post + vy_post * vy_post + vz_post * vz_post));
            dp_pbc = m_d * (vx_post - static_cast<double>(pre_bc_vx));
        }
        mpm_diag_warp_add_double(d_diag_energy_cum, 8, de_regdv);
        mpm_diag_warp_add_double(d_diag_energy_cum, 9, de_proj);
        mpm_diag_warp_add_double(d_diag_energy_cum, 10, w_mid_diag);
        mpm_diag_warp_add_double(d_diag_energy_cum, 11, w_old_diag);
        mpm_diag_warp_add_double(d_diag_energy_cum, 12, w_vol_diag);
        mpm_diag_warp_add_double(d_diag_energy_cum, 13, de_pbc);
        mpm_diag_warp_add_double(d_diag_energy_cum, 19, dp_regdv);
        mpm_diag_warp_add_double(d_diag_energy_cum, 20, dp_pbc);
        mpm_diag_warp_add_double(d_diag_energy_cum, 21, m_exit);
        mpm_diag_warp_add_double(d_diag_energy_cum, 22, px_exit);
        mpm_diag_warp_add_double(d_diag_energy_cum, 23, e_exit);
        mpm_diag_warp_add_double(d_diag_energy_cum, MPM_DIAG_WBARD_BASE, w_mid_bard_diag);
        const int oid_d = (obj_id >= 0 && obj_id < MPM_DIAG_MAX_OBJS) ? obj_id : 0;
        mpm_diag_warp_add_double_obj(d_diag_energy_cum, oid_d, 7, dp_regdv);
        mpm_diag_warp_add_double_obj(d_diag_energy_cum, oid_d, 8, w_mid_diag);
        mpm_diag_warp_add_double_obj(d_diag_energy_cum, oid_d, 9, de_proj);
        if (w_mid_bard_diag != 0.0) {
            atomicAdd(&d_diag_energy_cum[MPM_DIAG_WBARD_BASE + 1 + oid_d], w_mid_bard_diag);
        }
    }
}

// 3a. Standalone G2P Kernel
__global__ void kernel_g2p_3d(MPMParticle3DSoA soa, int num_particles,
                              MPMGridNode3D* grid, int nx, int ny, int nz,
                              float dx, float dy, float dz, float dt, int transfer_scheme,
                              int velocity_scheme, float flip_blend,
                              float xmin, float ymin, float zmin,
                              int bc_x_min, int bc_x_max,
                              int bc_y_min, int bc_y_max,
                              int bc_z_min, int bc_z_max,
                              const MaterialTable3D* d_mat_tables,
                              const float* d_mat_grid_m = nullptr,
                              const float* d_mat_grid_v = nullptr,
                              const float* d_mat_grid_dv = nullptr,
                              int num_materials = 1,
                              Blast::ZonalHandoff3DParams zonal_params = {},
                              int* d_boundary_flags = nullptr,
                              const int* d_mat_tag = nullptr,
                              bool enable_frictional_heating = false,
                              bool enable_thermal_conduction = false,
                              bool enable_impact_welding = false,
                              MPMGridView3D gv = {},
                              size_t num_pool_nodes = 0,
                              bool defer_fv_erosion_to_coupler = false,
                              const DFGSNode3D* d_dfgs = nullptr) {
    g2p_device_impl<false>(soa, num_particles, grid, nx, ny, nz, dx, dy, dz, dt, transfer_scheme,
                           velocity_scheme, flip_blend, xmin, ymin, zmin,
                           bc_x_min, bc_x_max, bc_y_min, bc_y_max, bc_z_min, bc_z_max, d_mat_tables,
                           d_mat_grid_m, d_mat_grid_v, d_mat_grid_dv, num_materials, zonal_params, d_boundary_flags, d_mat_tag,
                           enable_frictional_heating, enable_thermal_conduction, enable_impact_welding,
                           gv, num_pool_nodes, defer_fv_erosion_to_coupler,
                           nullptr, nullptr, nullptr, nullptr, d_dfgs, nullptr);
}

// 3b. Fused G2P + Constitutive Stress Update Kernel (Single-Pass Leapfrog / Zero L_grad VRAM Traffic)
__global__ void kernel_g2p_stress_update_3d(MPMParticle3DSoA soa, int num_particles,
                                            MPMGridNode3D* grid, int nx, int ny, int nz,
                                            float dx, float dy, float dz, float dt, int transfer_scheme,
                                            int velocity_scheme, float flip_blend,
                                            float xmin, float ymin, float zmin,
                                            int bc_x_min, int bc_x_max,
                                            int bc_y_min, int bc_y_max,
                                            int bc_z_min, int bc_z_max,
                                            const MaterialTable3D* d_mat_tables,
                                            const float* d_mat_grid_m = nullptr,
                                            const float* d_mat_grid_v = nullptr,
                                            const float* d_mat_grid_dv = nullptr,
                                            int num_materials = 1,
                                            Blast::ZonalHandoff3DParams zonal_params = {},
                                            int* d_boundary_flags = nullptr,
                                            const int* d_mat_tag = nullptr,
                                            bool enable_frictional_heating = false,
                                            bool enable_thermal_conduction = false,
                                            bool enable_impact_welding = false,
                                            MPMGridView3D gv = {},
                                            size_t num_pool_nodes = 0,
                                            bool defer_fv_erosion_to_coupler = false,
                                            unsigned long long* d_diag_cum = nullptr,
                                            unsigned long long* d_diag_step = nullptr,
                                            double* d_diag_energy_cum = nullptr,
                                            const float* d_mat_grid_p = nullptr,
                                            const DFGSNode3D* d_dfgs = nullptr,
                                            const TLMPMParticleState3D* d_tl_particles = nullptr) {
    g2p_device_impl<true>(soa, num_particles, grid, nx, ny, nz, dx, dy, dz, dt, transfer_scheme,
                          velocity_scheme, flip_blend, xmin, ymin, zmin,
                          bc_x_min, bc_x_max, bc_y_min, bc_y_max, bc_z_min, bc_z_max, d_mat_tables,
                          d_mat_grid_m, d_mat_grid_v, d_mat_grid_dv, num_materials, zonal_params, d_boundary_flags, d_mat_tag,
                          enable_frictional_heating, enable_thermal_conduction, enable_impact_welding,
                          gv, num_pool_nodes, defer_fv_erosion_to_coupler, d_diag_cum, d_diag_step, d_diag_energy_cum, d_mat_grid_p, d_dfgs, d_tl_particles);
}

// 4. Stress Update Constitutive Routine (Shared by Fused G2P-Stress and Standalone Stress Update)
__device__ inline void update_particle_stress_constitutive(int p_idx, float dt, const float L[3][3], MPMParticle3DSoA soa, const MaterialTable3D& mat, float ep_smoothed, bool enable_impact_welding, float dx_elem, bool is_gimp, const float (*L_work)[3], float ke_diss_spec, float p_proj_sup, float p_proj_val, float cell_dx, float cell_dy, float cell_dz) {
    if ((soa.state && soa.state[p_idx] == 2) || soa.m[p_idx] <= 0.0f) return;

    float deps[3][3], deps_work[3][3], W[3][3];
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            deps[r][c] = 0.5f * (L[r][c] + L[c][r]) * dt;
            deps_work[r][c] = L_work ? (0.5f * (L_work[r][c] + L_work[c][r]) * dt) : deps[r][c];
            W[r][c]    = 0.5f * (L[r][c] - L[c][r]);
        }
    }

    float V0_p = soa.V0[p_idx];
    float V_p = soa.V[p_idx];
    const float V_prev_step = V_p;
    // Physical logarithmic strain volume evolution with scale-isolated realizability bounds (Directive 19)
    const bool is_fluid_water = (mat.material_model == MPMMaterialModel::TaitWater);
    const bool is_energetic_p = (mat.material_model == MPMMaterialModel::JWLProgrammedBurn ||
                                 mat.material_model == MPMMaterialModel::CRESTReactiveBurn ||
                                 mat.material_model == MPMMaterialModel::LeeTarverIgnitionGrowth);
    const bool is_solid_mat = (!is_fluid_water && !is_energetic_p);
    bool has_failed_p = (soa.has_failed[p_idx] != 0);

    // Self-adjoint J-bar sub-cell null-space volumetric anti-locking projection (Mast et al. 2012, IJNME):
    // Strictly inactive in pure elasticity (ep_bar <= 0.01) and isolated from contact/crack/vacuum boundaries.
    // Relaxes unresolvable sub-cell checkerboard volume modes (I - G2P * P2G) during isochoric plastic flow
    // while identically conserving cell-integrated mass*pressure and leaving deviatoric strain untouched.
    if (p_proj_sup > 0.0f && is_solid_mat && !has_failed_p && soa.damage[p_idx] < 0.25f && soa.ep_bar[p_idx] > 0.01f) {
        float w_lock = p_proj_sup * fminf(1.0f, (soa.ep_bar[p_idx] - 0.01f) / 0.05f);
        float p_cur = -(soa.sigma_voigt[0][p_idx] + soa.sigma_voigt[1][p_idx] + soa.sigma_voigt[2][p_idx]) * (1.0f / 3.0f);
        float K_bar = (mat.mg_c0 > 0.0f && mat.density > 0.0f)
            ? (mat.density * mat.mg_c0 * mat.mg_c0)
            : (fmaxf(mat.youngs_modulus, 1.0e6f) / (3.0f * fmaxf(0.02f, 1.0f - 2.0f * mat.poissons_ratio)));
        float d_lnJ_null = 0.25f * w_lock * ((p_cur - p_proj_val) / fmaxf(K_bar, 1.0e6f));
        d_lnJ_null = fminf(fmaxf(d_lnJ_null, -0.02f), 0.02f);
        float d_iso = d_lnJ_null * (1.0f / 3.0f);
        deps[0][0] += d_iso; deps[1][1] += d_iso; deps[2][2] += d_iso;
        deps_work[0][0] += d_iso; deps_work[1][1] += d_iso; deps_work[2][2] += d_iso;
    }
    const float tr_deps = deps[0][0] + deps[1][1] + deps[2][2];

    // Physical minimum volume: solids 0.25 (P ~ 100 GPa), water 0.45 (P ~ 60 GPa), gas 0.02 (P ~ 50 GPa)
    const float V_min_limit = is_solid_mat ? (0.25f * V0_p) : (is_fluid_water ? (0.45f * V0_p) : (0.02f * V0_p));
    const float V_max_limit = is_solid_mat ? (3.0f * V0_p)  : (1.0e4f * V0_p);
    if (fabsf(tr_deps) > 1.0e-12f) {
        V_p = fminf(fmaxf(V_p * expf(fmaxf(fminf(tr_deps, 0.5f), -0.5f)), V_min_limit), V_max_limit);
        soa.V[p_idx] = V_p;
    }
    const float fallback_h = (dx_elem > 0.0f) ? dx_elem : ((mat.cell_dx > 0.0f) ? mat.cell_dx : 2.0f * cbrtf(fmaxf(1.0e-18f, V0_p)));
    const float hx_lp = (cell_dx > 0.0f) ? cell_dx : fallback_h;
    const float hy_lp = (cell_dy > 0.0f) ? cell_dy : fallback_h;
    const float hz_lp = (cell_dz > 0.0f) ? cell_dz : fallback_h;
    const float V_cell_lp = fmaxf(V0_p, hx_lp * hy_lp * hz_lp);
    const bool cap_failed_lp_prev = has_failed_p && is_solid_mat && !isConcreteModel(mat.material_model);
    const float V_lp_cap_pre = cap_failed_lp_prev ? V0_p : V_cell_lp;
    const float V_lp_prev = fminf(V_prev_step, V_lp_cap_pre);
    const float V_lp_cur_pre = fminf(V_p, V_lp_cap_pre);

    if (is_gimp && soa.lp[0] && fabsf(tr_deps) > 1.0e-12f && V_lp_cur_pre != V_lp_prev) {
        if (soa.lp[0][p_idx] > 0.0f && soa.lp[1][p_idx] > 0.0f && soa.lp[2][p_idx] > 0.0f && V_lp_prev > 1.0e-30f) {
            float lp_scale = cbrtf(V_lp_cur_pre / V_lp_prev);
            soa.lp[0][p_idx] *= lp_scale; soa.lp[1][p_idx] *= lp_scale; soa.lp[2][p_idx] *= lp_scale;
        } else {
            float lp_val = 0.5f * cbrtf(V_lp_cur_pre);
            soa.lp[0][p_idx] = lp_val; soa.lp[1][p_idx] = lp_val; soa.lp[2][p_idx] = lp_val;
        }
        soa.lp[0][p_idx] = fminf(fmaxf(soa.lp[0][p_idx], 1.0e-4f * hx_lp), 0.5f * hx_lp);
        soa.lp[1][p_idx] = fminf(fmaxf(soa.lp[1][p_idx], 1.0e-4f * hy_lp), 0.5f * hy_lp);
        soa.lp[2][p_idx] = fminf(fmaxf(soa.lp[2][p_idx], 1.0e-4f * hz_lp), 0.5f * hz_lp);
    }

    float sigma_p[3][3];
    load_particle_stress_matrix(soa, p_idx, sigma_p);
    float damage_p = soa.damage[p_idx];
    float ep_bar_p = soa.ep_bar[p_idx];
    float temperature_p = soa.temperature[p_idx];
    float e_int_p = soa.e_int[p_idx];

    // Thermal sintering / solid-state forge healing when impact welding is enabled:
    // Only heals under volumetric compression (V_p < V0_p and tr_deps <= 0) at elevated homologous temperature
    // (0.75 * T_melt <= T < T_melt) when local deviatoric tearing per step is moderate (deps_eq_step < 0.025).
    // Prevents infinite self-healing of actively perforating ballistic shear bands.
    if (enable_impact_welding && is_solid_mat && mat.T_melt > mat.T_room &&
        temperature_p >= 0.75f * mat.T_melt && temperature_p < mat.T_melt &&
        V_p < V0_p && tr_deps <= 1.0e-4f) {
        float d_dev00 = deps[0][0] - tr_deps / 3.0f;
        float d_dev11 = deps[1][1] - tr_deps / 3.0f;
        float d_dev22 = deps[2][2] - tr_deps / 3.0f;
        float deps_eq_sinter = sqrtf(fmaxf(0.0f, (2.0f / 3.0f) * (
            d_dev00 * d_dev00 + d_dev11 * d_dev11 + d_dev22 * d_dev22 +
            2.0f * (deps[0][1] * deps[0][1] + deps[0][2] * deps[0][2] + deps[1][2] * deps[1][2]))));
        if (deps_eq_sinter < 0.025f) {
            damage_p = fmaxf(0.0f, damage_p - 0.15f);
            if (damage_p < 0.50f) {
                has_failed_p = false;
                soa.has_failed[p_idx] = 0;
            }
            soa.damage[p_idx] = damage_p;
        }
    }

    const bool dispatch_energetic = is_energetic_p && !has_failed_p && (damage_p < 1.0f);
    if (!dispatch_energetic) {
        float w_factor = 1.0f;
        if (mat.enable_heterogeneity) {
            if (soa.weibull_factor && soa.weibull_factor[p_idx] > 0.001f) {
                w_factor = soa.weibull_factor[p_idx];
            } else if (mat.weibull_modulus > 0.001f) {
                const float v0_val = soa.V0 ? soa.V0[p_idx] : mat.weibull_ref_volume;
                const float h_eff_w = (mat.cell_dx > 0.0f) ? mat.cell_dx : ((dx_elem > 0.0f) ? dx_elem : 0.0f);
                const float l_corr_w = Blast::Materials::resolvePhysicalWeibullCorrLength(
                    mat.weibull_corr_length, mat.nonlocal_radius, defaultMaterialWeibullCorrLength_dev(mat.material_model), 0.0f);
                const int p_obj_id = soa.object_id ? soa.object_id[p_idx] : 1;
                const uint32_t eff_seed_w = mat.weibull_seed ^ (static_cast<uint32_t>(p_obj_id) * 0x9E3779B1u);
                w_factor = Blast::Materials::computeSpatialWeibull3D(
                    soa.x[0][p_idx] - mat.weibull_origin[0],
                    soa.x[1][p_idx] - mat.weibull_origin[1],
                    soa.x[2][p_idx] - mat.weibull_origin[2],
                    v0_val, h_eff_w, mat.weibull_modulus, mat.weibull_scale, mat.weibull_ref_volume,
                    l_corr_w, eff_seed_w);
                if (soa.weibull_factor) soa.weibull_factor[p_idx] = w_factor;
            }
        }

        Blast::Materials::ConstitutiveState3D<float> st{};
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c)
                st.sigma[r][c] = sigma_p[r][c];
        st.ep_bar = ep_bar_p;
        st.ep_nl_prev = soa.ep_nl_prev ? soa.ep_nl_prev[p_idx] : ep_bar_p;
        st.damage = damage_p;
        st.lambda = soa.lambda ? soa.lambda[p_idx] : 0.0f;
        st.e_internal = e_int_p;
        st.temperature = temperature_p;
        st.has_failed = has_failed_p;
        st.J = (V_p == V0_p) ? 1.0f : (V_p / (V0_p > 1.0e-20f ? V0_p : 1.0e-20f));

        if (soa.F_total[0]) {
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c)
                    st.F_total[r][c] = soa.F_total[r * 3 + c][p_idx];
        }
        if (soa.hill_axes[0]) {
            st.hill_a[0] = soa.hill_axes[0][p_idx];
            st.hill_a[1] = soa.hill_axes[1][p_idx];
            st.hill_a[2] = soa.hill_axes[2][p_idx];
            st.hill_b[0] = soa.hill_axes[3][p_idx];
            st.hill_b[1] = soa.hill_axes[4][p_idx];
            st.hill_b[2] = soa.hill_axes[5][p_idx];
        } else if (mat.material_model == MPMMaterialModel::Hill48Orthotropic) {
            float ax = mat.anisotropy_dir[0], ay = mat.anisotropy_dir[1], az = mat.anisotropy_dir[2];
            float an = sqrtf(ax * ax + ay * ay + az * az);
            if (an > 1.0e-6f) {
                st.hill_a[0] = ax / an;
                st.hill_a[1] = ay / an;
                st.hill_a[2] = az / an;
                if (fabsf(st.hill_a[0]) < 0.9f) {
                    st.hill_b[0] = 0.0f; st.hill_b[1] = -st.hill_a[2]; st.hill_b[2] = st.hill_a[1];
                } else {
                    st.hill_b[0] = st.hill_a[2]; st.hill_b[1] = 0.0f; st.hill_b[2] = -st.hill_a[0];
                }
                float bn = sqrtf(st.hill_b[0]*st.hill_b[0] + st.hill_b[1]*st.hill_b[1] + st.hill_b[2]*st.hill_b[2]);
                if (bn > 1.0e-6f) { st.hill_b[0] /= bn; st.hill_b[1] /= bn; st.hill_b[2] /= bn; }
            }
        }

        const float h_elem = (mat.cell_dx > 0.0f) ? mat.cell_dx : ((dx_elem > 0.0f) ? dx_elem : cbrtf(fmaxf(1.0e-18f, V0_p)));
        const bool use_nl_mat = (mat.smooth_plastic_strain > 0);
        Blast::Materials::ConstitutiveDispatcher3D<float>::step(
            mat, st, deps, W, L, dt, h_elem, w_factor, true, use_nl_mat ? ep_smoothed : -1.0f
        );

        store_particle_stress_matrix(soa, p_idx, st.sigma);
        soa.ep_bar[p_idx] = st.ep_bar;
        if (soa.ep_nl_prev) soa.ep_nl_prev[p_idx] = st.ep_nl_prev;
        soa.damage[p_idx] = st.damage;
        if (soa.lambda) soa.lambda[p_idx] = st.lambda;
        soa.e_int[p_idx] = st.e_internal;
        soa.temperature[p_idx] = st.temperature;
        soa.has_failed[p_idx] = st.has_failed ? 1 : 0;

        const bool cap_failed_lp_now = st.has_failed && is_solid_mat && !isConcreteModel(mat.material_model);
        const float V_lp_cap_now = cap_failed_lp_now ? V0_p : V_cell_lp;
        if (isHyperelasticModel(mat.material_model)) {
            float V_hyper = fminf(fmaxf(st.J * V0_p, V_min_limit), V_max_limit);
            soa.V[p_idx] = V_hyper;
            float V_lp_hyper = fminf(V_hyper, V_lp_cap_now);
            if (is_gimp && soa.lp[0] && V_lp_hyper != V_lp_cur_pre) {
                if (soa.lp[0][p_idx] > 0.0f && soa.lp[1][p_idx] > 0.0f && soa.lp[2][p_idx] > 0.0f && V_lp_cur_pre > 1.0e-30f) {
                    float lp_scale = cbrtf(V_lp_hyper / V_lp_cur_pre);
                    soa.lp[0][p_idx] *= lp_scale; soa.lp[1][p_idx] *= lp_scale; soa.lp[2][p_idx] *= lp_scale;
                } else {
                    float lp_h = 0.5f * cbrtf(V_lp_hyper);
                    soa.lp[0][p_idx] = lp_h; soa.lp[1][p_idx] = lp_h; soa.lp[2][p_idx] = lp_h;
                }
                soa.lp[0][p_idx] = fminf(fmaxf(soa.lp[0][p_idx], 1.0e-4f * hx_lp), 0.5f * hx_lp);
                soa.lp[1][p_idx] = fminf(fmaxf(soa.lp[1][p_idx], 1.0e-4f * hy_lp), 0.5f * hy_lp);
                soa.lp[2][p_idx] = fminf(fmaxf(soa.lp[2][p_idx], 1.0e-4f * hz_lp), 0.5f * hz_lp);
            }
        } else if (is_gimp && soa.lp[0]) {
            const float V_lp_final = fminf(V_p, V_lp_cap_now);
            if (V_lp_final != V_lp_cur_pre) {
                if (soa.lp[0][p_idx] > 0.0f && soa.lp[1][p_idx] > 0.0f && soa.lp[2][p_idx] > 0.0f && V_lp_cur_pre > 1.0e-30f) {
                    float lp_scale = cbrtf(V_lp_final / V_lp_cur_pre);
                    soa.lp[0][p_idx] *= lp_scale; soa.lp[1][p_idx] *= lp_scale; soa.lp[2][p_idx] *= lp_scale;
                } else {
                    float lp_f = 0.5f * cbrtf(V_lp_final);
                    soa.lp[0][p_idx] = lp_f; soa.lp[1][p_idx] = lp_f; soa.lp[2][p_idx] = lp_f;
                }
                soa.lp[0][p_idx] = fminf(fmaxf(soa.lp[0][p_idx], 1.0e-4f * hx_lp), 0.5f * hx_lp);
                soa.lp[1][p_idx] = fminf(fmaxf(soa.lp[1][p_idx], 1.0e-4f * hy_lp), 0.5f * hy_lp);
                soa.lp[2][p_idx] = fminf(fmaxf(soa.lp[2][p_idx], 1.0e-4f * hz_lp), 0.5f * hz_lp);
            }
        }

        if (soa.F_total[0]) {
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c)
                    soa.F_total[r * 3 + c][p_idx] = st.F_total[r][c];
        }
        if (soa.hill_axes[0]) {
            soa.hill_axes[0][p_idx] = st.hill_a[0];
            soa.hill_axes[1][p_idx] = st.hill_a[1];
            soa.hill_axes[2][p_idx] = st.hill_a[2];
            soa.hill_axes[3][p_idx] = st.hill_b[0];
            soa.hill_axes[4][p_idx] = st.hill_b[1];
            soa.hill_axes[5][p_idx] = st.hill_b[2];
        }
        return;
    }

    // --- Three-Pillar Energetic Material Architecture ---
    // Pillar 1: Solid Reactant EOS (Mie-Grüneisen / Davis Solid)
    // Pillar 2: Reaction Kinetics (Programmed Wavefront / Lee-Tarver 3-Stage ODE / CREST Entropy)
    // Pillar 3: Detonation Products EOS (JWL Product Gas / Davis Detonation Product)
    if (mat.material_model == MPMMaterialModel::CRESTReactiveBurn ||
        mat.material_model == MPMMaterialModel::JWLProgrammedBurn ||
        mat.material_model == MPMMaterialModel::LeeTarverIgnitionGrowth) {

        const float v_rel = (V_p == V0_p) ? 1.0f : fmaxf(V_p / (V0_p > 1.0e-20f ? V0_p : 1.0e-20f), 0.02f);
        float lam_curr = soa.lambda ? soa.lambda[p_idx] : 0.0f;
        float lam_new = lam_curr;

        // Pillar 2: Reaction Kinetics Rate Law
        bool is_crest_kinetics = (mat.burn_model == ReactionKinetics::CRESTEntropy) ||
                                 (mat.material_model == MPMMaterialModel::CRESTReactiveBurn && mat.burn_model != ReactionKinetics::LeeTarverODE);
        bool is_lt_kinetics = (mat.burn_model == ReactionKinetics::LeeTarverODE) ||
                              (mat.material_model == MPMMaterialModel::LeeTarverIgnitionGrowth && mat.burn_model != ReactionKinetics::CRESTEntropy);

        bool use_davis_solid = (mat.solid_model == SolidReactantEOS::DavisSolid) ||
                               (mat.material_model == MPMMaterialModel::CRESTReactiveBurn);
        const bool awe = is_crest_kinetics && mat.crest_awe_c0 > 0.0f;
        CrestDavis::CRESTSolidParams awe_q{};
        float awe_vtmd = 1.0f;
        if (awe) {
            const float rho0s = (mat.davis_rho0 > 0.0f) ? mat.davis_rho0 : mat.density;
            awe_q = {mat.density, rho0s, mat.crest_awe_K0s, mat.detonation_energy,
                     mat.crest_awe_A1, mat.crest_awe_A2, mat.crest_awe_A3,
                     mat.crest_awe_B1, mat.crest_awe_B2, mat.crest_awe_B3,
                     mat.crest_awe_fc, mat.crest_awe_delta,
                     mat.crest_awe_Gamma1, mat.crest_awe_Gamma2, mat.crest_awe_gamma00, mat.crest_awe_m};
            awe_vtmd = rho0s / mat.density;
        }
        bool use_davis_prod = !awe && ((mat.product_model == DetonationProductEOS::DavisProduct) ||
                              (mat.material_model == MPMMaterialModel::CRESTReactiveBurn));

        if (awe) {
            float v_min_val = soa.v_min ? soa.v_min[p_idx] : 1.0f;
            v_min_val = fminf(v_min_val, v_rel);
            if (soa.v_min) soa.v_min[p_idx] = v_min_val;
            float s_shock_val = soa.s_shock ? soa.s_shock[p_idx] : 0.0f;
            s_shock_val = fmaxf(s_shock_val, static_cast<float>(CrestDavis::computeCRESTShockEntropy(v_min_val, awe_q)));
            float e_th_trial = fmaxf(0.0f, e_int_p - lam_curr * mat.detonation_energy);
            float p_curr_comp = -(sigma_p[0][0] + sigma_p[1][1] + sigma_p[2][2]) / 3.0f;
            float p_react_trial = static_cast<float>(CrestDavis::computeCRESTSolidPressure(v_rel, e_th_trial, awe_q));
            float p_eff_comp = (lam_curr <= 1.0e-5f) ? fmaxf(p_curr_comp, p_react_trial) : p_react_trial;
            if (p_eff_comp > 1.0e6f)
                s_shock_val = fmaxf(s_shock_val, static_cast<float>(CrestDavis::computeCRESTShockEntropyFromPressure(p_eff_comp, awe_q)));
            if (soa.s_shock) soa.s_shock[p_idx] = s_shock_val;
            lam_new = static_cast<float>(CrestDavis::advanceAWECRESTProgress(dt, s_shock_val, lam_curr,
                    mat.crest_awe_c0, mat.crest_awe_c1, mat.crest_awe_c2, mat.crest_awe_c3, mat.crest_awe_c6,
                    mat.crest_awe_c8, mat.crest_awe_c9, mat.crest_awe_c10, mat.crest_awe_c11, mat.crest_awe_c12, mat.crest_awe_c13));
        } else if (is_crest_kinetics) {
            float v_min_val = soa.v_min ? soa.v_min[p_idx] : 1.0f;
            v_min_val = fminf(v_min_val, v_rel);
            if (soa.v_min) soa.v_min[p_idx] = v_min_val;

            float s_calc = CrestDavis::computeDavisShockEntropy(v_min_val, mat.davis_c0, mat.davis_s1, mat.davis_gamma0, mat.davis_cv, mat.davis_t0, mat.davis_rho0);
            float s_shock_val = soa.s_shock ? soa.s_shock[p_idx] : 0.0f;
            s_shock_val = fmaxf(s_shock_val, s_calc);

            float q_heat_trial = use_davis_prod ? mat.davis_q_det : mat.detonation_energy;
            float e_th_trial = fmaxf(0.0f, e_int_p - lam_curr * q_heat_trial);
            float p_curr_comp = -(sigma_p[0][0] + sigma_p[1][1] + sigma_p[2][2]) / 3.0f;
            float p_react_trial = use_davis_solid
                ? CrestDavis::computeDavisReactantPressure(v_rel, e_th_trial, mat.davis_c0, mat.davis_s1, mat.davis_gamma0, mat.davis_cv, mat.davis_t0, mat.davis_rho0)
                : JWL::computeSolidReactantPressure(v_rel, e_th_trial, mat.mg_c0, mat.mg_s, mat.mg_gamma0, mat.density);
            float p_eff_comp = (lam_curr <= 1.0e-5f) ? fmaxf(p_curr_comp, p_react_trial) : p_react_trial;
            if (p_eff_comp > 1.0e6f) {
                float s_p = CrestDavis::computeDavisShockEntropyFromPressure(p_eff_comp, mat.davis_c0, mat.davis_s1, mat.davis_cv, mat.davis_t0, mat.davis_rho0);
                s_shock_val = fmaxf(s_shock_val, s_p);
            }

            if (soa.s_shock) soa.s_shock[p_idx] = s_shock_val;

            lam_new = CrestDavis::advanceCRESTProgress(dt, s_shock_val, lam_curr, mat.crest_b1, mat.crest_c1, mat.crest_m1, mat.crest_b2, mat.crest_c2, mat.crest_c3, mat.crest_m2, mat.crest_s0, mat.crest_s_threshold);
        } else if (is_lt_kinetics) {
            float p_curr = -(sigma_p[0][0] + sigma_p[1][1] + sigma_p[2][2]) / 3.0f;
            if (p_curr < 0.0f) p_curr = 0.0f;

            lam_new = LeeTarver::advanceLeeTarver(dt, lam_curr, v_rel, p_curr,
                mat.lt_I, mat.lt_a, mat.lt_b, mat.lt_x, mat.lt_ig_max,
                mat.lt_G1, mat.lt_c, mat.lt_d, mat.lt_y, mat.lt_growth_max,
                mat.lt_G2, mat.lt_e, mat.lt_g, mat.lt_z, mat.lt_comp_min);
        } else {
            // Programmed Wavefront Burn
            float t_arr = soa.t_arrival ? soa.t_arrival[p_idx] : 1.0e10f;
            float eff_dx = (mat.cell_dx > 0.0f) ? mat.cell_dx : fmaxf(2.0f * cbrtf(V0_p), 0.01f);
            float tau_burn = fmaxf(static_cast<float>(mat.burn_zone_cells) * eff_dx / fmaxf(mat.det_vel, 100.0f), mat.tau_burn_min);
            float lam_prog = JWL::computeProgrammedProgress(d_current_sim_time, t_arr, tau_burn);
            lam_new = fmaxf(lam_curr, lam_prog);
        }

        if (soa.lambda) soa.lambda[p_idx] = lam_new;
        float d_lam = fmaxf(0.0f, lam_new - lam_curr);

        // Work-conjugate internal energy update matching P2G internal force (-V_prev_step * sigma_p^n : grad N):
        // Evaluating p dV work from the start-of-step stress sigma_p^n prevents unphysical energy subtraction
        // across sudden reaction fronts where p^{n+1} jumps before the grid accelerates.
        float q_heat = use_davis_prod ? mat.davis_q_det : mat.detonation_energy;
        float p_m_safe = fmaxf(soa.m[p_idx], 1.0e-30f);
        float stress_power = 0.0f;
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c)
                stress_power += sigma_p[r][c] * deps_work[r][c];
        float de_comp = (V_prev_step / p_m_safe) * stress_power;
        float de_chem = d_lam * q_heat;
        e_int_p += de_comp + de_chem + ke_diss_spec;
        // Realizability limiter (Directive 19): total specific internal energy cannot be negative.
        if (e_int_p < 0.0f) e_int_p = 0.0f;
        if (soa.e_int) soa.e_int[p_idx] = e_int_p;

        float cv_eff = use_davis_solid ? (mat.davis_cv > 1.0f ? mat.davis_cv : 1000.0f) : (mat.Cp > 1.0f ? mat.Cp : 1000.0f);
        float t0_eff = use_davis_solid ? mat.davis_t0 : mat.T_room;
        temperature_p = t0_eff + e_int_p / cv_eff;
        if (soa.temperature) soa.temperature[p_idx] = temperature_p;

        // Energy bookkeeping: e_int holds the TOTAL specific internal energy, e_int = e_th + lambda * q.
        // Each phase EOS sees:
        //   solid reactant:      e_th          = e_int - lambda * q
        //   detonation products: e_th + q      = e_int + (1 - lambda) * q
        float e_th = e_int_p - lam_new * q_heat;
        float e_prod = fmaxf(0.0f, e_th + q_heat);

        // Pillar 1: Solid Reactant EOS (Mie-Grüneisen / Davis). The ambient confining pressure is
        // carried by the reference compression set at initialisation (v_rel < 1), so the EOS is
        // evaluated directly from (v_rel, e_th) without any stress-history offset.
        const bool use_jwl_reactant = (mat.solid_model == SolidReactantEOS::JWLReactant);
        auto solid_pressure_at = [&](float v) -> float {
            return awe
                ? static_cast<float>(CrestDavis::computeCRESTSolidPressure(v, fmaxf(0.0f, e_th), awe_q))
                : use_jwl_reactant
                ? JWL::computeJWLReactantPressure(v, fmaxf(0.0f, e_th), mat.jwlr_A, mat.jwlr_B, mat.jwlr_R1, mat.jwlr_R2, mat.jwlr_omega, mat.jwlr_Cv, mat.jwlr_T0, mat.density)
                : use_davis_solid
                ? CrestDavis::computeDavisReactantPressure(v, fmaxf(0.0f, e_th), mat.davis_c0, mat.davis_s1, mat.davis_gamma0, mat.davis_cv, mat.davis_t0, mat.davis_rho0)
                : JWL::computeSolidReactantPressure(v, fmaxf(0.0f, e_th), mat.mg_c0, mat.mg_s, mat.mg_gamma0, mat.density);
        };

        // Pillar 3: Detonation Products EOS
        auto product_pressure_at = [&](float v) -> float {
            return awe
                ? JWL::computeJWLProductPressure(v * awe_vtmd, e_prod, mat.jwl_A, mat.jwl_B, mat.jwl_R1, mat.jwl_R2, mat.jwl_omega, static_cast<float>(awe_q.rho0s))
                : use_davis_prod
                ? CrestDavis::computeDavisProductPressure(v, e_prod, mat.davis_a, mat.davis_b, mat.davis_k, mat.davis_vc, mat.davis_pc, mat.davis_q_det, mat.davis_rho0)
                : JWL::computeJWLProductPressure(v, e_prod, mat.jwl_A, mat.jwl_B, mat.jwl_R1, mat.jwl_R2, mat.jwl_omega, mat.density);
        };

        // Two-phase mixture. Lee-Tarver kinetics use the selectable mixture rule (default: pressure
        // equilibrium with volume additivity); all other reactive models keep the linear blend.
        const Mixture::Rule mix_rule = is_lt_kinetics
            ? static_cast<Mixture::Rule>(mat.mixture_rule) : Mixture::Rule::LinearBlend;
        const Mixture::Result mix = Mixture::mixturePressure(mix_rule, static_cast<double>(v_rel), static_cast<double>(lam_new),
            [&](double v) { return static_cast<double>(solid_pressure_at(static_cast<float>(v))); },
            [&](double v) { return static_cast<double>(product_pressure_at(static_cast<float>(v))); });
        float p_mix = static_cast<float>(mix.p);
        if (!isfinite(p_mix)) p_mix = 0.0f;   // numerical guard only; tension is physical and is not clipped
        // Phase pressures at the phase volumes chosen by the mixture rule (used by sound-speed/CFL closures)
        [[maybe_unused]] const float p_solid = solid_pressure_at(static_cast<float>(mix.v_s));
        [[maybe_unused]] const float p_prod = product_pressure_at(static_cast<float>(mix.v_p));

        float rho_ref = (mat.density > 10.0f) ? mat.density : (use_davis_solid ? mat.davis_rho0 : 1630.0f);
        float rho_cur = rho_ref / v_rel;

        // Artificial bulk viscosity (von Neumann-Richtmyer + Landshoff linear term), identical in form
        // and coefficients to the Tait water branch, active only under compression:
        //   q = rho * ( b1 * c * h * |tr D| + b2 * h^2 * (tr D)^2 ),  h = V_p^(1/3)
        // Without it, shocks reflecting inside the products bubble ring at the particle scale.
        float q_visc = 0.0f;
        {
            float tr_D = tr_deps / fmaxf(1.0e-12f, dt);
            if (tr_D < 0.0f) {
                float h_elem = cbrtf(V_p);
                float c_solid = (mat.solid_model == SolidReactantEOS::JWLReactant)
                    ? JWL::computeJWLReactantSoundSpeed(v_rel, fmaxf(0.0f, e_th), mat.jwlr_A, mat.jwlr_B, mat.jwlr_R1, mat.jwlr_R2, mat.jwlr_omega, mat.jwlr_Cv, mat.jwlr_T0, mat.density)
                    : (use_davis_solid ? mat.davis_c0 : mat.mg_c0);
                float c_prod = JWL::computeJWLSoundSpeed(v_rel, fmaxf(p_prod, 1.0f), mat.jwl_A, mat.jwl_B, mat.jwl_R1, mat.jwl_R2, mat.jwl_omega, rho_ref);
                float c_mix = (1.0f - lam_new) * fmaxf(c_solid, 0.0f) + lam_new * c_prod;
                float b1 = mat.bulk_viscosity_b1 > 0.0f ? mat.bulk_viscosity_b1 : 0.06f;
                float b2 = mat.bulk_viscosity_b2 > 0.0f ? mat.bulk_viscosity_b2 : 1.20f;
                float M_comp = h_elem * fabsf(tr_D) / fmaxf(1.0f, c_mix);
                float b1_eff = (M_comp > 0.02f) ? b1 : (b1 * 50.0f * M_comp);
                float b2_eff = (M_comp > 0.05f) ? b2 : (b2 * 20.0f * M_comp);
                q_visc = rho_cur * (b1_eff * c_mix * h_elem * fabsf(tr_D) + b2_eff * h_elem * h_elem * tr_D * tr_D);
                float q_max = 1.5f * rho_cur * c_mix * fminf(2500.0f, h_elem * fabsf(tr_D));
                q_visc = fminf(q_max, q_visc);
            }
        }
        const float p_total = p_mix + q_visc;


        // Solid shear stress relaxation with radial return plasticity
        float sig_base[3][3];
        rotate_stress_cayley_3d(sigma_p, W, dt, sig_base);

        const float E_mod    = mat.youngs_modulus;
        const float nu_val   = mat.poissons_ratio;
        const float mu_shear = E_mod / (2.0f * (1.0f + nu_val));   // solid-phase shear modulus (unscaled)
        const float solid_ratio = (1.0f - lam_new) / fmaxf(1.0f - lam_curr, 1.0e-6f);

        float deps_dev[3][3];
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c) {
                deps_dev[r][c] = deps[r][c];
                if (r == c) deps_dev[r][c] -= tr_deps / 3.0f;
            }

        float s_trial[3][3];
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c)
                s_trial[r][c] = solid_ratio * sig_base[r][c] + (1.0f - lam_new) * 2.0f * mu_shear * deps_dev[r][c];

        float p_s = -(s_trial[0][0] + s_trial[1][1] + s_trial[2][2]) / 3.0f;
        for (int r = 0; r < 3; ++r)
            s_trial[r][r] += p_s;

        // Radial return plasticity for solid phase
        float s_mag_sq = 0.0f;
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c)
                s_mag_sq += s_trial[r][c] * s_trial[r][c];
        float q_trial = sqrtf(1.5f * s_mag_sq);
        float q_yield = (1.0f - lam_new) * (mat.yield_stress > 1.0e5f ? mat.yield_stress : 100.0e6f);
        if (q_trial > q_yield && q_trial > 1.0e-6f) {
            float scale = q_yield / q_trial;
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c)
                    s_trial[r][c] *= scale;
        }

        for (int r = 0; r < 3; ++r)
            s_trial[r][r] -= p_total;
        store_particle_stress_matrix(soa, p_idx, s_trial);
        return;
    }
}

// =================================================================================================
// Total Lagrangian MPM (TLMPM, de Vaucorbeil et al. 2020) — CUDA Kernels (1:1 CPU Parity)
// =================================================================================================

__device__ __forceinline__ int tl_dfgs_node_side(
    const TLMPMDFGSNode3D* d_tl_dfgs, int nidx, float x0, float y0, float z0) {
    if (!d_tl_dfgs) return -1;
    const TLMPMDFGSNode3D& dn = d_tl_dfgs[nidx];
    if (dn.alpha_sep <= 0.0f) return -1;
    const float dot_n = (x0 - dn.x_d[0]) * dn.n[0]
                      + (y0 - dn.x_d[1]) * dn.n[1]
                      + (z0 - dn.x_d[2]) * dn.n[2];
    return (dot_n >= 0.0f) ? 0 : 1;
}

__global__ void kernel_tl_dfgs_scatter_damage_3d(
    MPMParticle3DSoA soa, int num_particles,
    const TLMPMBodyInfo3D* d_bodies,
    const TLMPMParticleState3D* d_tl_particles,
    TLMPMDFGSNode3D* d_tl_dfgs,
    float dx, float dy, float dz,
    int global_transfer_scheme,
    bool global_dfgs_enable,
    const MaterialTable3D* d_mat_tables) {
    int p_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (p_idx >= num_particles || (soa.state && soa.state[p_idx] == 2) || soa.m[p_idx] <= 0.0f) return;

    const TLMPMParticleState3D& ts = d_tl_particles[p_idx];
    if (ts.body_idx < 0) return;
    const TLMPMBodyInfo3D& body = d_bodies[ts.body_idx];
    const MaterialTable3D& mat = d_mat_tables[soa.object_id[p_idx]];
    const int eff_scheme = (mat.transfer_scheme >= 0) ? mat.transfer_scheme : global_transfer_scheme;

    const bool is_solid_mat = (mat.material_model != MPMMaterialModel::TaitWater &&
                               mat.material_model != MPMMaterialModel::JWLProgrammedBurn &&
                               mat.material_model != MPMMaterialModel::CRESTReactiveBurn &&
                               mat.material_model != MPMMaterialModel::LeeTarverIgnitionGrowth &&
                               mat.material_model != MPMMaterialModel::DruckerPragerSoil);
    const bool p_dfgs_enabled = is_solid_mat &&
        ((mat.enable_crack_splitting >= 0) ? (mat.enable_crack_splitting != 0) : global_dfgs_enable);

    const float pm = soa.m[p_idx];
    const float p_damage = soa.damage ? soa.damage[p_idx] : 0.0f;
    const bool scatter_dmg = p_dfgs_enabled && (p_damage > 0.05f);

    const float inv_dx = 1.0f / dx, inv_dy = 1.0f / dy, inv_dz = 1.0f / dz;
    const float px = ts.X0[0] - body.ox;
    const float py = ts.X0[1] - body.oy;
    const float pz = ts.X0[2] - body.oz;
    const int base_i = static_cast<int>(floorf(px * inv_dx));
    const int base_j = static_cast<int>(floorf(py * inv_dy));
    const int base_k = static_cast<int>(floorf(pz * inv_dz));

    auto scatter_node = [&](int nidx, float w) {
        TLMPMDFGSNode3D& dn = d_tl_dfgs[nidx];
        const float wm = pm * w;
        atomicAdd(&dn.m_dmg_denom, wm);
        if (scatter_dmg) {
            const float wd = wm * p_damage;
            const float wd2 = wd * p_damage;
            atomicAdd(&dn.d_weighted, wd);
            atomicAdd(&dn.d_w, wd2);
            atomicAdd(&dn.x_d[0], wd2 * ts.X0[0]);
            atomicAdd(&dn.x_d[1], wd2 * ts.X0[1]);
            atomicAdd(&dn.x_d[2], wd2 * ts.X0[2]);
            atomicMax(reinterpret_cast<int*>(&dn.d_max), __float_as_int(p_damage));
        }
    };

    if (eff_scheme == 3) {
        float inv_w_sum = 0.0f;
        float delta[3] = {0.0f, 0.0f, 0.0f};
        float D_inv[9];
        if (!tlmpm_radial_mls_moments(px, py, pz, base_i, base_j, base_k,
                                      body.nx, body.ny, body.nz, dx, dy, dz,
                                      inv_w_sum, delta, D_inv)) return;
        for (int oi = -2; oi <= 2; ++oi) {
            int i = base_i + oi; if (i < 0 || i >= body.nx) continue;
            float rx = ((static_cast<float>(i) + 0.5f) * dx - px) * inv_dx;
            float rx2 = rx * rx; if (rx2 >= 4.0f) continue;
            for (int oj = -2; oj <= 2; ++oj) {
                int j = base_j + oj; if (j < 0 || j >= body.ny) continue;
                float ry = ((static_cast<float>(j) + 0.5f) * dy - py) * inv_dy;
                float rxy2 = rx2 + ry * ry; if (rxy2 >= 4.0f) continue;
                for (int ok = -2; ok <= 2; ++ok) {
                    int k = base_k + ok; if (k < 0 || k >= body.nz) continue;
                    float rz = ((static_cast<float>(k) + 0.5f) * dz - pz) * inv_dz;
                    float r2 = rxy2 + rz * rz; if (r2 >= 4.0f) continue;
                    float q = 0.5f * sqrtf(r2); float omq = 1.0f - q; float omq2 = omq * omq;
                    float w_raw = omq2 * omq2 * (4.0f * q + 1.0f);
                    if (w_raw < 1.0e-7f) continue;
                    const int nidx = body.node_offset + (i * body.ny + j) * body.nz + k;
                    scatter_node(nidx, w_raw * inv_w_sum);
                }
            }
        }
        return;
    }

    const int min_off = (eff_scheme == 1 || eff_scheme == 4) ? -2 : -1;
    const int max_off = (eff_scheme == 1 || eff_scheme == 4) ? 2 : 1;
    float Sx[5], dSx[5], Sy[5], dSy[5], Sz[5], dSz[5];
    tlmpm_eval_1d_stencil(eff_scheme, px, base_i, dx, ts.lp0[0], min_off, max_off, Sx, dSx);
    tlmpm_eval_1d_stencil(eff_scheme, py, base_j, dy, ts.lp0[1], min_off, max_off, Sy, dSy);
    tlmpm_eval_1d_stencil(eff_scheme, pz, base_k, dz, ts.lp0[2], min_off, max_off, Sz, dSz);

    for (int oi = min_off; oi <= max_off; ++oi) {
        int i = base_i + oi; if (i < 0 || i >= body.nx) continue;
        float sx = Sx[oi - min_off]; if (sx < 1.0e-7f) continue;
        for (int oj = min_off; oj <= max_off; ++oj) {
            int j = base_j + oj; if (j < 0 || j >= body.ny) continue;
            float sy = Sy[oj - min_off]; if (sy < 1.0e-7f) continue;
            for (int ok = min_off; ok <= max_off; ++ok) {
                int k = base_k + ok; if (k < 0 || k >= body.nz) continue;
                const float w = sx * sy * Sz[ok - min_off];
                if (w < 1.0e-7f) continue;
                const int nidx = body.node_offset + (i * body.ny + j) * body.nz + k;
                scatter_node(nidx, w);
            }
        }
    }
}

__global__ void kernel_tl_dfgs_damage_grad_3d(
    const TLMPMBodyInfo3D* d_bodies, int num_bodies,
    TLMPMDFGSNode3D* d_tl_dfgs, int total_ref_nodes,
    float dx, float dy, float dz) {
    int nidx = blockIdx.x * blockDim.x + threadIdx.x;
    if (nidx >= total_ref_nodes) return;
    if (d_tl_dfgs[nidx].m_dmg_denom <= 1.0e-20f) return;

    int bidx = -1;
    for (int b = 0; b < num_bodies; ++b) {
        int off = d_bodies[b].node_offset;
        int cnt = d_bodies[b].nx * d_bodies[b].ny * d_bodies[b].nz;
        if (nidx >= off && nidx < off + cnt) { bidx = b; break; }
    }
    if (bidx < 0) return;
    const TLMPMBodyInfo3D& body = d_bodies[bidx];
    const int local = nidx - body.node_offset;
    const int i = local / (body.ny * body.nz);
    const int rem = local - i * (body.ny * body.nz);
    const int j = rem / body.nz;
    const int k = rem - j * body.nz;

    auto D_at = [&](int ni, int nj, int nk) -> float {
        if (ni < 0 || ni >= body.nx || nj < 0 || nj >= body.ny || nk < 0 || nk >= body.nz) return 0.0f;
        const TLMPMDFGSNode3D& nb = d_tl_dfgs[body.node_offset + (ni * body.ny + nj) * body.nz + nk];
        if (nb.m_dmg_denom <= 1.0e-20f) return 0.0f;
        return fminf(fmaxf(nb.d_weighted / nb.m_dmg_denom, 0.0f), 1.0f);
    };

    float sx = 0.0f, sy = 0.0f, sz = 0.0f;
    for (int di = -1; di <= 1; ++di) {
        for (int dj = -1; dj <= 1; ++dj) {
            for (int dk = -1; dk <= 1; ++dk) {
                if (di == 0 && dj == 0 && dk == 0) continue;
                const int l1 = abs(di) + abs(dj) + abs(dk);
                const float w_s = (l1 == 1) ? 8.0f : ((l1 == 2) ? 4.0f : 2.0f);
                const float d_nb = D_at(i + di, j + dj, k + dk);
                sx += static_cast<float>(di) * w_s * d_nb;
                sy += static_cast<float>(dj) * w_s * d_nb;
                sz += static_cast<float>(dk) * w_s * d_nb;
            }
        }
    }
    d_tl_dfgs[nidx].g[0] = sx / (72.0f * dx);
    d_tl_dfgs[nidx].g[1] = sy / (72.0f * dy);
    d_tl_dfgs[nidx].g[2] = sz / (72.0f * dz);
}

__global__ void kernel_tl_dfgs_compute_planes_3d(
    const TLMPMBodyInfo3D* d_bodies, int num_bodies,
    TLMPMDFGSNode3D* d_tl_dfgs, int total_ref_nodes) {
    int nidx = blockIdx.x * blockDim.x + threadIdx.x;
    if (nidx >= total_ref_nodes) return;
    TLMPMDFGSNode3D& dn = d_tl_dfgs[nidx];
    dn.alpha_sep = 0.0f;
    if (dn.d_max < 0.70f || dn.d_w <= 1.0e-20f || dn.m_dmg_denom <= 1.0e-20f) return;

    int bidx = -1;
    for (int b = 0; b < num_bodies; ++b) {
        int off = d_bodies[b].node_offset;
        int cnt = d_bodies[b].nx * d_bodies[b].ny * d_bodies[b].nz;
        if (nidx >= off && nidx < off + cnt) { bidx = b; break; }
    }
    if (bidx < 0) return;
    const TLMPMBodyInfo3D& body = d_bodies[bidx];
    const int local = nidx - body.node_offset;
    const int i = local / (body.ny * body.nz);
    const int rem = local - i * (body.ny * body.nz);
    const int j = rem / body.nz;
    const int k = rem - j * body.nz;

    constexpr float w_st[4] = {8.0f, 4.0f, 2.0f, 1.0f};
    float s00 = 0.0f, s01 = 0.0f, s02 = 0.0f;
    float s11 = 0.0f, s12 = 0.0f, s22 = 0.0f;
    for (int di = -1; di <= 1; ++di) {
        int ni = i + di; if (ni < 0 || ni >= body.nx) continue;
        for (int dj = -1; dj <= 1; ++dj) {
            int nj = j + dj; if (nj < 0 || nj >= body.ny) continue;
            for (int dk = -1; dk <= 1; ++dk) {
                int nk = k + dk; if (nk < 0 || nk >= body.nz) continue;
                const int nb = body.node_offset + (ni * body.ny + nj) * body.nz + nk;
                const float gx = d_tl_dfgs[nb].g[0];
                const float gy = d_tl_dfgs[nb].g[1];
                const float gz = d_tl_dfgs[nb].g[2];
                const float w = w_st[abs(di) + abs(dj) + abs(dk)];
                s00 += w * gx * gx; s01 += w * gx * gy; s02 += w * gx * gz;
                s11 += w * gy * gy; s12 += w * gy * gz; s22 += w * gz * gz;
            }
        }
    }
    const float tr = s00 + s11 + s22;
    if (tr <= 1.0e-12f) return;

    const float c0 = s00 * s00 + s01 * s01 + s02 * s02;
    const float c1 = s01 * s01 + s11 * s11 + s12 * s12;
    const float c2 = s02 * s02 + s12 * s12 + s22 * s22;
    float vx, vy, vz;
    if (c0 >= c1 && c0 >= c2) { vx = s00; vy = s01; vz = s02; }
    else if (c1 >= c2)        { vx = s01; vy = s11; vz = s12; }
    else                      { vx = s02; vy = s12; vz = s22; }
    float vlen = sqrtf(vx * vx + vy * vy + vz * vz);
    if (vlen <= 1.0e-20f) return;
    vx /= vlen; vy /= vlen; vz /= vlen;

    for (int it = 0; it < 10; ++it) {
        float nx_v = s00 * vx + s01 * vy + s02 * vz;
        float ny_v = s01 * vx + s11 * vy + s12 * vz;
        float nz_v = s02 * vx + s12 * vy + s22 * vz;
        float nl = sqrtf(nx_v * nx_v + ny_v * ny_v + nz_v * nz_v);
        if (nl <= 1.0e-20f) return;
        vx = nx_v / nl; vy = ny_v / nl; vz = nz_v / nl;
    }

    const float inv_dw = 1.0f / dn.d_w;
    dn.x_d[0] *= inv_dw;
    dn.x_d[1] *= inv_dw;
    dn.x_d[2] *= inv_dw;
    dn.n[0] = vx;
    dn.n[1] = vy;
    dn.n[2] = vz;
    dn.alpha_sep = fminf(fmaxf((dn.d_max - 0.70f) / 0.29f, 0.0f), 1.0f);
}

__global__ void kernel_tl_p2g_ref_3d(
    MPMParticle3DSoA soa, int num_particles,
    const TLMPMBodyInfo3D* d_bodies,
    const TLMPMParticleState3D* d_tl_particles,
    TLMPMRefNode3D* d_ref_grid,
    TLMPMDFGSNode3D* d_tl_dfgs,
    float dx, float dy, float dz,
    int global_transfer_scheme, int velocity_scheme,
    const MaterialTable3D* d_mat_tables) {
    int p_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (p_idx >= num_particles || (soa.state && soa.state[p_idx] == 2) || soa.m[p_idx] <= 0.0f) return;

    const TLMPMParticleState3D& ts = d_tl_particles[p_idx];
    if (ts.tl_active == 0 || ts.body_idx < 0) return;
    const TLMPMBodyInfo3D& body = d_bodies[ts.body_idx];
    const MaterialTable3D& mat = d_mat_tables[soa.object_id[p_idx]];
    const int eff_scheme = (mat.transfer_scheme >= 0) ? mat.transfer_scheme : global_transfer_scheme;

    const float inv_dx = 1.0f / dx, inv_dy = 1.0f / dy, inv_dz = 1.0f / dz;
    const float px = ts.X0[0] - body.ox;
    const float py = ts.X0[1] - body.oy;
    const float pz = ts.X0[2] - body.oz;
    const int base_i = static_cast<int>(floorf(px * inv_dx));
    const int base_j = static_cast<int>(floorf(py * inv_dy));
    const int base_k = static_cast<int>(floorf(pz * inv_dz));

    float P[9];
    tlmpm_cauchy_to_pk1(
        soa.sigma_voigt[0][p_idx], soa.sigma_voigt[1][p_idx], soa.sigma_voigt[2][p_idx],
        soa.sigma_voigt[3][p_idx], soa.sigma_voigt[4][p_idx], soa.sigma_voigt[5][p_idx],
        ts.F, P);

    const float pm = soa.m[p_idx];
    const float pV0 = soa.V0[p_idx];
    const float vx = soa.v[0][p_idx], vy = soa.v[1][p_idx], vz = soa.v[2][p_idx];
    const bool use_apic = (velocity_scheme == 0);

    auto scatter_ref_node = [&](int nidx, float w, float va_x, float va_y, float va_z, float fx_i, float fy_i, float fz_i) {
        const float mw = pm * w;
        const int side = tl_dfgs_node_side(d_tl_dfgs, nidx, ts.X0[0], ts.X0[1], ts.X0[2]);
        if (side >= 0) {
            TLMPMDFGSNode3D& dn = d_tl_dfgs[nidx];
            atomicAdd(&dn.m_side[side], mw);
            atomicAdd(&dn.w_sum_side[side], w);
            atomicAdd(&dn.p_side[side][0], mw * va_x);
            atomicAdd(&dn.p_side[side][1], mw * va_y);
            atomicAdd(&dn.p_side[side][2], mw * va_z);
            atomicAdd(&dn.f_int_side[side][0], fx_i);
            atomicAdd(&dn.f_int_side[side][1], fy_i);
            atomicAdd(&dn.f_int_side[side][2], fz_i);
        } else {
            TLMPMRefNode3D& node = d_ref_grid[nidx];
            atomicAdd(&node.m0, mw);
            atomicAdd(&node.w_sum, w);
            atomicAdd(&node.p[0], mw * va_x);
            atomicAdd(&node.p[1], mw * va_y);
            atomicAdd(&node.p[2], mw * va_z);
            atomicAdd(&node.f_int[0], fx_i);
            atomicAdd(&node.f_int[1], fy_i);
            atomicAdd(&node.f_int[2], fz_i);
        }
    };

    if (eff_scheme == 3) {
        // RadialMLS: isotropic Wendland C2 spherical kernel (R = 2.0 cells) with exact MLS moment inversion
        float inv_w_sum = 0.0f;
        float delta[3] = {0.0f, 0.0f, 0.0f};
        float D_inv[9];
        if (!tlmpm_radial_mls_moments(px, py, pz, base_i, base_j, base_k,
                                      body.nx, body.ny, body.nz, dx, dy, dz,
                                      inv_w_sum, delta, D_inv)) return;
        float P_Dinv[9];
        tlmpm_mat3_mul(P, D_inv, P_Dinv);

        for (int oi = -2; oi <= 2; ++oi) {
            int i = base_i + oi;
            if (i < 0 || i >= body.nx) continue;
            float dist_x = (static_cast<float>(i) + 0.5f) * dx - px;
            float rx = dist_x * inv_dx;
            float rx2 = rx * rx;
            if (rx2 >= 4.0f) continue;
            float dcx = dist_x - delta[0];
            for (int oj = -2; oj <= 2; ++oj) {
                int j = base_j + oj;
                if (j < 0 || j >= body.ny) continue;
                float dist_y = (static_cast<float>(j) + 0.5f) * dy - py;
                float ry = dist_y * inv_dy;
                float rxy2 = rx2 + ry * ry;
                if (rxy2 >= 4.0f) continue;
                float dcy = dist_y - delta[1];
                for (int ok = -2; ok <= 2; ++ok) {
                    int k = base_k + ok;
                    if (k < 0 || k >= body.nz) continue;
                    float dist_z = (static_cast<float>(k) + 0.5f) * dz - pz;
                    float rz = dist_z * inv_dz;
                    float r2 = rxy2 + rz * rz;
                    if (r2 >= 4.0f) continue;
                    float q = 0.5f * sqrtf(r2);
                    float omq = 1.0f - q;
                    float omq2 = omq * omq;
                    float w_raw = omq2 * omq2 * (4.0f * q + 1.0f);
                    if (w_raw < 1.0e-7f) continue;
                    const float w = w_raw * inv_w_sum;
                    const float dcz = dist_z - delta[2];

                    float va_x = vx, va_y = vy, va_z = vz;
                    if (use_apic) {
                        va_x += ts.B_ref[0] * dcx + ts.B_ref[1] * dcy + ts.B_ref[2] * dcz;
                        va_y += ts.B_ref[3] * dcx + ts.B_ref[4] * dcy + ts.B_ref[5] * dcz;
                        va_z += ts.B_ref[6] * dcx + ts.B_ref[7] * dcy + ts.B_ref[8] * dcz;
                    }
                    const float fx_i = -pV0 * w * (P_Dinv[0] * dcx + P_Dinv[1] * dcy + P_Dinv[2] * dcz);
                    const float fy_i = -pV0 * w * (P_Dinv[3] * dcx + P_Dinv[4] * dcy + P_Dinv[5] * dcz);
                    const float fz_i = -pV0 * w * (P_Dinv[6] * dcx + P_Dinv[7] * dcy + P_Dinv[8] * dcz);

                    const int nidx = body.node_offset + (i * body.ny + j) * body.nz + k;
                    scatter_ref_node(nidx, w, va_x, va_y, va_z, fx_i, fy_i, fz_i);
                }
            }
        }
        return;
    }

    // Separable schemes: 0=Standard(Linear), 1=GIMP, 2=BSpline, 4=CubicBSpline
    const int min_off = (eff_scheme == 1 || eff_scheme == 4) ? -2 : -1;
    const int max_off = (eff_scheme == 1 || eff_scheme == 4) ? 2 : 1;
    float Sx[5], dSx[5], Sy[5], dSy[5], Sz[5], dSz[5];
    tlmpm_eval_1d_stencil(eff_scheme, px, base_i, dx, ts.lp0[0], min_off, max_off, Sx, dSx);
    tlmpm_eval_1d_stencil(eff_scheme, py, base_j, dy, ts.lp0[1], min_off, max_off, Sy, dSy);
    tlmpm_eval_1d_stencil(eff_scheme, pz, base_k, dz, ts.lp0[2], min_off, max_off, Sz, dSz);

    for (int oi = min_off; oi <= max_off; ++oi) {
        int i = base_i + oi;
        if (i < 0 || i >= body.nx) continue;
        float sx = Sx[oi - min_off], dsx = dSx[oi - min_off];
        if (sx < 1.0e-7f && fabsf(dsx) < 1.0e-7f) continue;
        float dist_x = (static_cast<float>(i) + 0.5f) * dx - px;
        for (int oj = min_off; oj <= max_off; ++oj) {
            int j = base_j + oj;
            if (j < 0 || j >= body.ny) continue;
            float sy = Sy[oj - min_off], dsy = dSy[oj - min_off];
            if (sy < 1.0e-7f && fabsf(dsy) < 1.0e-7f) continue;
            float dist_y = (static_cast<float>(j) + 0.5f) * dy - py;
            for (int ok = min_off; ok <= max_off; ++ok) {
                int k = base_k + ok;
                if (k < 0 || k >= body.nz) continue;
                float sz = Sz[ok - min_off], dsz = dSz[ok - min_off];
                const float w = sx * sy * sz;
                if (w < 1.0e-7f) continue;
                const float gx = dsx * sy * sz;
                const float gy = sx * dsy * sz;
                const float gz = sx * sy * dsz;
                float dist_z = (static_cast<float>(k) + 0.5f) * dz - pz;

                float va_x = vx, va_y = vy, va_z = vz;
                if (use_apic) {
                    va_x += ts.B_ref[0] * dist_x + ts.B_ref[1] * dist_y + ts.B_ref[2] * dist_z;
                    va_y += ts.B_ref[3] * dist_x + ts.B_ref[4] * dist_y + ts.B_ref[5] * dist_z;
                    va_z += ts.B_ref[6] * dist_x + ts.B_ref[7] * dist_y + ts.B_ref[8] * dist_z;
                }

                const int nidx = body.node_offset + (i * body.ny + j) * body.nz + k;
                scatter_ref_node(nidx, w, va_x, va_y, va_z,
                    -pV0 * (P[0] * gx + P[1] * gy + P[2] * gz),
                    -pV0 * (P[3] * gx + P[4] * gy + P[5] * gz),
                    -pV0 * (P[6] * gx + P[7] * gy + P[8] * gz));
            }
        }
    }
}

__global__ void kernel_tl_compute_ref_accel_3d(
    TLMPMRefNode3D* d_ref_grid, int num_ref_nodes, float avg_p_mass) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_ref_nodes) return;
    const float m_floor = fmaxf(1.0e-12f * avg_p_mass, 1.0e-20f);
    TLMPMRefNode3D& node = d_ref_grid[idx];
    if (node.m0 <= m_floor) return;
    const float inv_m = 1.0f / node.m0;
    const float m_ref = (node.w_sum > 1.0e-20f) ? (node.m0 / node.w_sum) : fmaxf(avg_p_mass, 1.0e-12f);
    const float m_tol = 1.0e-3f * m_ref;
    const float reg = (node.m0 * node.m0) / (node.m0 * node.m0 + m_tol * m_tol);
    node.v[0] = node.p[0] * inv_m;
    node.v[1] = node.p[1] * inv_m;
    node.v[2] = node.p[2] * inv_m;
    node.a_int[0] = (reg * node.f_int[0]) * inv_m;
    node.a_int[1] = (reg * node.f_int[1]) * inv_m;
    node.a_int[2] = (reg * node.f_int[2]) * inv_m;
}

__global__ void kernel_tl_extract_spatial_contact_3d(
    MPMParticle3DSoA soa, int num_particles,
    const MPMGridNode3D* grid, int nx, int ny, int nz,
    float dx, float dy, float dz, float dt,
    float xmin, float ymin, float zmin,
    const float* d_mat_grid_m, const float* d_mat_grid_p, const float* d_mat_grid_v,
    const int* d_mat_tag, int num_materials,
    MPMGridView3D gv, size_t num_pool_nodes,
    TLMPMParticleState3D* d_tl_particles,
    int global_transfer_scheme,
    const MaterialTable3D* d_mat_tables,
    const float* d_tl_spatial_mp = nullptr,
    const float* d_mat_tl_mp = nullptr,
    const DFGSNode3D* d_dfgs = nullptr) {
    int p_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (p_idx >= num_particles || (soa.state && soa.state[p_idx] == 2) || soa.m[p_idx] <= 0.0f) return;

    TLMPMParticleState3D& ts = d_tl_particles[p_idx];
    if (ts.tl_active == 0 || ts.body_idx < 0 || dt <= 1.0e-12f) return;

    const size_t num_nodes_total = (num_pool_nodes > 0) ? num_pool_nodes : (static_cast<size_t>(nx) * ny * nz);
    const int p_mat = (soa.material_id && num_materials > 0) ? min(max(soa.material_id[p_idx], 0), num_materials - 1) : 0;
    const bool is_multi_mat = (d_mat_grid_m != nullptr && d_mat_grid_p != nullptr && d_mat_grid_v != nullptr);
    const MaterialTable3D& mat = d_mat_tables[soa.object_id[p_idx]];
    const int eff_scheme = (mat.transfer_scheme >= 0) ? mat.transfer_scheme : global_transfer_scheme;

    const float inv_dx = 1.0f / dx, inv_dy = 1.0f / dy, inv_dz = 1.0f / dz;
    const float px = soa.x[0][p_idx] - xmin;
    const float py = soa.x[1][p_idx] - ymin;
    const float pz = soa.x[2][p_idx] - zmin;
    const int base_i = static_cast<int>(floorf(px * inv_dx));
    const int base_j = static_cast<int>(floorf(py * inv_dy));
    const int base_k = static_cast<int>(floorf(pz * inv_dz));

    float dvx = 0.0f, dvy = 0.0f, dvz = 0.0f, wsum = 0.0f;
    float sum_wx = 0.0f, sum_wy = 0.0f, sum_wz = 0.0f;
    float sum_wxx = 0.0f, sum_wxy = 0.0f, sum_wxz = 0.0f;
    float sum_wyy = 0.0f, sum_wyz = 0.0f, sum_wzz = 0.0f;
    float A_dv[9] = {0,0,0, 0,0,0, 0,0,0};
    float ep_nl_acc = 0.0f, q_fric_acc = 0.0f, dt_cond_acc = 0.0f, wsum_all = 0.0f;

    auto accum_node = [&](int i, int j, int k, float w, float dist_x, float dist_y, float dist_z) {
        const size_t logical_idx = (static_cast<size_t>(i) * ny + j) * nz + k;
        const long long nidx_ll = (gv.nx > 0) ? gv.slotIndex(i, j, k) : static_cast<long long>(logical_idx);
        if (nidx_ll < 0) return;
        const size_t nidx = static_cast<size_t>(nidx_ll);
        const MPMGridNode3D& node = grid[nidx];
        if (node.m <= MPMGridNode3D::MIN_MASS) return;

        ep_nl_acc += w * node.plastic_strain;
        q_fric_acc += w * node.q_fric;
        dt_cond_acc += w * node.dT_cond;
        wsum_all += w;

        const long long dfgs_nidx = d_dfgs ? gv.dfgsSlotFromGridSlot(static_cast<long long>(nidx)) : -1;
        const bool dfgs_split_node = (dfgs_nidx >= 0 && d_dfgs[dfgs_nidx].alpha_sep > 0.0f);
        float ndvx = 0.0f, ndvy = 0.0f, ndvz = 0.0f;
        const float inv_m = 1.0f / node.m;
        if (is_multi_mat) {
            long long mn_row = mpm_mat_row(d_mat_tag, num_materials, num_nodes_total, p_mat, nidx);
            if (mn_row >= 0 && d_mat_grid_m[mn_row] > MPMGridNode3D::MIN_MASS) {
                const size_t mn = static_cast<size_t>(mn_row);
                const float m_tot = d_mat_grid_m[mn];
                const float m_tl = d_mat_tl_mp ? d_mat_tl_mp[mn * 8 + 0] : m_tot;
                if (!dfgs_split_node && d_mat_tl_mp && m_tl > 0.05f * m_tot && (m_tot - m_tl) > 1.0e-5f * m_tot) {
                    const float inv_mtl = 1.0f / m_tl;
                    const size_t mbase = mn * 8;
                    ndvx = d_mat_grid_v[mn * 3 + 0] - (d_mat_tl_mp[mbase + 1] + dt * d_mat_tl_mp[mbase + 4]) * inv_mtl;
                    ndvy = d_mat_grid_v[mn * 3 + 1] - (d_mat_tl_mp[mbase + 2] + dt * d_mat_tl_mp[mbase + 5]) * inv_mtl;
                    ndvz = d_mat_grid_v[mn * 3 + 2] - (d_mat_tl_mp[mbase + 3] + dt * d_mat_tl_mp[mbase + 6]) * inv_mtl;
                } else {
                    const float inv_mm = 1.0f / m_tot;
                    ndvx = d_mat_grid_v[mn * 3 + 0] - d_mat_grid_p[mn * 3 + 0] * inv_mm;
                    ndvy = d_mat_grid_v[mn * 3 + 1] - d_mat_grid_p[mn * 3 + 1] * inv_mm;
                    ndvz = d_mat_grid_v[mn * 3 + 2] - d_mat_grid_p[mn * 3 + 2] * inv_mm;
                }
            } else if (d_mat_tag && d_mat_tag[nidx] == p_mat) {
                const float m_tl = d_tl_spatial_mp ? d_tl_spatial_mp[nidx * 8 + 0] : node.m;
                if (!dfgs_split_node && d_tl_spatial_mp && m_tl > 0.05f * node.m && (node.m - m_tl) > 1.0e-5f * node.m) {
                    const float inv_mtl = 1.0f / m_tl;
                    const size_t tbase = nidx * 8;
                    ndvx = node.p[0] * inv_m - (d_tl_spatial_mp[tbase + 1] + dt * d_tl_spatial_mp[tbase + 4]) * inv_mtl;
                    ndvy = node.p[1] * inv_m - (d_tl_spatial_mp[tbase + 2] + dt * d_tl_spatial_mp[tbase + 5]) * inv_mtl;
                    ndvz = node.p[2] * inv_m - (d_tl_spatial_mp[tbase + 3] + dt * d_tl_spatial_mp[tbase + 6]) * inv_mtl;
                } else {
                    ndvx = dt * node.f_ext[0] * inv_m;
                    ndvy = dt * node.f_ext[1] * inv_m;
                    ndvz = dt * node.f_ext[2] * inv_m;
                }
            } else {
                return;
            }
        } else {
            const float m_tl = d_tl_spatial_mp ? d_tl_spatial_mp[nidx * 8 + 0] : node.m;
            if (!dfgs_split_node && d_tl_spatial_mp && m_tl > 0.05f * node.m && (node.m - m_tl) > 1.0e-5f * node.m) {
                const float inv_mtl = 1.0f / m_tl;
                const size_t tbase = nidx * 8;
                ndvx = node.p[0] * inv_m - (d_tl_spatial_mp[tbase + 1] + dt * d_tl_spatial_mp[tbase + 4]) * inv_mtl;
                ndvy = node.p[1] * inv_m - (d_tl_spatial_mp[tbase + 2] + dt * d_tl_spatial_mp[tbase + 5]) * inv_mtl;
                ndvz = node.p[2] * inv_m - (d_tl_spatial_mp[tbase + 3] + dt * d_tl_spatial_mp[tbase + 6]) * inv_mtl;
            } else {
                ndvx = dt * node.f_ext[0] * inv_m;
                ndvy = dt * node.f_ext[1] * inv_m;
                ndvz = dt * node.f_ext[2] * inv_m;
            }
        }
        dvx += w * ndvx; dvy += w * ndvy; dvz += w * ndvz;
        sum_wx += w * dist_x; sum_wy += w * dist_y; sum_wz += w * dist_z;
        sum_wxx += w * dist_x * dist_x; sum_wxy += w * dist_x * dist_y; sum_wxz += w * dist_x * dist_z;
        sum_wyy += w * dist_y * dist_y; sum_wyz += w * dist_y * dist_z; sum_wzz += w * dist_z * dist_z;
        A_dv[0] += w * ndvx * dist_x; A_dv[1] += w * ndvx * dist_y; A_dv[2] += w * ndvx * dist_z;
        A_dv[3] += w * ndvy * dist_x; A_dv[4] += w * ndvy * dist_y; A_dv[5] += w * ndvy * dist_z;
        A_dv[6] += w * ndvz * dist_x; A_dv[7] += w * ndvz * dist_y; A_dv[8] += w * ndvz * dist_z;
        wsum += w;
    };

    if (eff_scheme == 3) {
        for (int oi = -2; oi <= 2; ++oi) {
            int i = base_i + oi; if (i < 0 || i >= nx) continue;
            float dist_x = (static_cast<float>(i) + 0.5f) * dx - px;
            float rx = dist_x * inv_dx; float rx2 = rx * rx; if (rx2 >= 4.0f) continue;
            for (int oj = -2; oj <= 2; ++oj) {
                int j = base_j + oj; if (j < 0 || j >= ny) continue;
                float dist_y = (static_cast<float>(j) + 0.5f) * dy - py;
                float ry = dist_y * inv_dy; float rxy2 = rx2 + ry * ry; if (rxy2 >= 4.0f) continue;
                for (int ok = -2; ok <= 2; ++ok) {
                    int k = base_k + ok; if (k < 0 || k >= nz) continue;
                    float dist_z = (static_cast<float>(k) + 0.5f) * dz - pz;
                    float rz = dist_z * inv_dz; float r2 = rxy2 + rz * rz; if (r2 >= 4.0f) continue;
                    float q = 0.5f * sqrtf(r2); float omq = 1.0f - q; float omq2 = omq * omq;
                    float w = omq2 * omq2 * (4.0f * q + 1.0f);
                    if (w <= 1.0e-7f) continue;
                    accum_node(i, j, k, w, dist_x, dist_y, dist_z);
                }
            }
        }
    } else {
        const int min_off = (eff_scheme == 1 || eff_scheme == 4) ? -2 : -1;
        const int max_off = (eff_scheme == 1 || eff_scheme == 4) ? 2 : 1;
        float Sx[5], dSx[5], Sy[5], dSy[5], Sz[5], dSz[5];
        const float lpx_tl = soa.lp[0] ? soa.lp[0][p_idx] : (0.25f * dx);
        const float lpy_tl = soa.lp[1] ? soa.lp[1][p_idx] : (0.25f * dy);
        const float lpz_tl = soa.lp[2] ? soa.lp[2][p_idx] : (0.25f * dz);
        tlmpm_eval_1d_stencil(eff_scheme, px, base_i, dx, lpx_tl, min_off, max_off, Sx, dSx);
        tlmpm_eval_1d_stencil(eff_scheme, py, base_j, dy, lpy_tl, min_off, max_off, Sy, dSy);
        tlmpm_eval_1d_stencil(eff_scheme, pz, base_k, dz, lpz_tl, min_off, max_off, Sz, dSz);
        for (int oi = min_off; oi <= max_off; ++oi) {
            int i = base_i + oi; if (i < 0 || i >= nx) continue;
            float sx = Sx[oi - min_off]; if (sx <= 1.0e-7f) continue;
            float dist_x = (static_cast<float>(i) + 0.5f) * dx - px;
            for (int oj = min_off; oj <= max_off; ++oj) {
                int j = base_j + oj; if (j < 0 || j >= ny) continue;
                float sy = Sy[oj - min_off]; if (sy <= 1.0e-7f) continue;
                float dist_y = (static_cast<float>(j) + 0.5f) * dy - py;
                for (int ok = min_off; ok <= max_off; ++ok) {
                    int k = base_k + ok; if (k < 0 || k >= nz) continue;
                    float w = sx * sy * Sz[ok - min_off]; if (w <= 1.0e-7f) continue;
                    float dist_z = (static_cast<float>(k) + 0.5f) * dz - pz;
                    accum_node(i, j, k, w, dist_x, dist_y, dist_z);
                }
            }
        }
    }
    if (wsum_all > 1.0e-7f) {
        const float inv_wa = 1.0f / wsum_all;
        ts.ep_nl = ep_nl_acc * inv_wa;
        ts.q_fric = q_fric_acc * inv_wa;
        ts.dT_cond = dt_cond_acc * inv_wa;
    } else {
        ts.ep_nl = soa.ep_bar ? soa.ep_bar[p_idx] : 0.0f;
        ts.q_fric = 0.0f;
        ts.dT_cond = 0.0f;
    }
    for (int m = 0; m < 9; ++m) ts.grad_dv_contact[m] = 0.0f;
    if (wsum > 1.0e-7f) {
        const float inv_w = 1.0f / wsum;
        const float dv0 = dvx * inv_w, dv1 = dvy * inv_w, dv2 = dvz * inv_w;
        ts.dv_contact[0] = dv0;
        ts.dv_contact[1] = dv1;
        ts.dv_contact[2] = dv2;

        // Well-conditioned isotropic APIC/MLS moment inverse matching ULMPM (cond = 1.0 on curved free surfaces,
        // preventing 8-15x normal-gradient amplification on projectile ogive noses and thin shells)
        const float d_scale = (eff_scheme == 3) ? 5.5f : ((eff_scheme == 4) ? 3.0f : 4.0f);
        const float Dinv_x = d_scale * inv_dx * inv_dx * inv_w;
        const float Dinv_y = d_scale * inv_dy * inv_dy * inv_w;
        const float Dinv_z = d_scale * inv_dz * inv_dz * inv_w;
        ts.grad_dv_contact[0] = (A_dv[0] - dv0 * sum_wx) * Dinv_x;
        ts.grad_dv_contact[1] = (A_dv[1] - dv0 * sum_wy) * Dinv_y;
        ts.grad_dv_contact[2] = (A_dv[2] - dv0 * sum_wz) * Dinv_z;
        ts.grad_dv_contact[3] = (A_dv[3] - dv1 * sum_wx) * Dinv_x;
        ts.grad_dv_contact[4] = (A_dv[4] - dv1 * sum_wy) * Dinv_y;
        ts.grad_dv_contact[5] = (A_dv[5] - dv1 * sum_wz) * Dinv_z;
        ts.grad_dv_contact[6] = (A_dv[6] - dv2 * sum_wx) * Dinv_x;
        ts.grad_dv_contact[7] = (A_dv[7] - dv2 * sum_wy) * Dinv_y;
        ts.grad_dv_contact[8] = (A_dv[8] - dv2 * sum_wz) * Dinv_z;
    } else {
        ts.dv_contact[0] = ts.dv_contact[1] = ts.dv_contact[2] = 0.0f;
    }
}

__global__ void kernel_tl_scatter_contact_ref_3d(
    MPMParticle3DSoA soa, int num_particles,
    const TLMPMBodyInfo3D* d_bodies,
    const TLMPMParticleState3D* d_tl_particles,
    TLMPMRefNode3D* d_ref_grid,
    TLMPMDFGSNode3D* d_tl_dfgs,
    float dx, float dy, float dz, float dt,
    int global_transfer_scheme,
    const MaterialTable3D* d_mat_tables) {
    int p_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (p_idx >= num_particles || (soa.state && soa.state[p_idx] == 2) || soa.m[p_idx] <= 0.0f || dt <= 1.0e-12f) return;

    const TLMPMParticleState3D& ts = d_tl_particles[p_idx];
    if (ts.tl_active == 0 || ts.body_idx < 0) return;

    const float inv_dt = 1.0f / dt;
    const float pm = soa.m[p_idx];
    const float fx_c = pm * ts.dv_contact[0] * inv_dt;
    const float fy_c = pm * ts.dv_contact[1] * inv_dt;
    const float fz_c = pm * ts.dv_contact[2] * inv_dt;
    if (fx_c == 0.0f && fy_c == 0.0f && fz_c == 0.0f) return;

    const TLMPMBodyInfo3D& body = d_bodies[ts.body_idx];
    const MaterialTable3D& mat = d_mat_tables[soa.object_id[p_idx]];
    const int eff_scheme = (mat.transfer_scheme >= 0) ? mat.transfer_scheme : global_transfer_scheme;

    const float inv_dx = 1.0f / dx, inv_dy = 1.0f / dy, inv_dz = 1.0f / dz;
    const float px = ts.X0[0] - body.ox;
    const float py = ts.X0[1] - body.oy;
    const float pz = ts.X0[2] - body.oz;
    const int base_i = static_cast<int>(floorf(px * inv_dx));
    const int base_j = static_cast<int>(floorf(py * inv_dy));
    const int base_k = static_cast<int>(floorf(pz * inv_dz));

    auto add_fext = [&](int nidx, float w) {
        const int side = tl_dfgs_node_side(d_tl_dfgs, nidx, ts.X0[0], ts.X0[1], ts.X0[2]);
        if (side >= 0) {
            atomicAdd(&d_tl_dfgs[nidx].f_ext_side[side][0], w * fx_c);
            atomicAdd(&d_tl_dfgs[nidx].f_ext_side[side][1], w * fy_c);
            atomicAdd(&d_tl_dfgs[nidx].f_ext_side[side][2], w * fz_c);
        } else {
            atomicAdd(&d_ref_grid[nidx].f_ext[0], w * fx_c);
            atomicAdd(&d_ref_grid[nidx].f_ext[1], w * fy_c);
            atomicAdd(&d_ref_grid[nidx].f_ext[2], w * fz_c);
        }
    };

    if (eff_scheme == 3) {
        float w_sum = 0.0f;
        for (int oi = -2; oi <= 2; ++oi) {
            int i = base_i + oi; if (i < 0 || i >= body.nx) continue;
            float rx = ((static_cast<float>(i) + 0.5f) * dx - px) * inv_dx;
            float rx2 = rx * rx; if (rx2 >= 4.0f) continue;
            for (int oj = -2; oj <= 2; ++oj) {
                int j = base_j + oj; if (j < 0 || j >= body.ny) continue;
                float ry = ((static_cast<float>(j) + 0.5f) * dy - py) * inv_dy;
                float rxy2 = rx2 + ry * ry; if (rxy2 >= 4.0f) continue;
                for (int ok = -2; ok <= 2; ++ok) {
                    int k = base_k + ok; if (k < 0 || k >= body.nz) continue;
                    float rz = ((static_cast<float>(k) + 0.5f) * dz - pz) * inv_dz;
                    float r2 = rxy2 + rz * rz; if (r2 >= 4.0f) continue;
                    float q = 0.5f * sqrtf(r2); float omq = 1.0f - q; float omq2 = omq * omq;
                    w_sum += omq2 * omq2 * (4.0f * q + 1.0f);
                }
            }
        }
        if (w_sum <= 1.0e-7f) return;
        const float inv_w = 1.0f / w_sum;
        for (int oi = -2; oi <= 2; ++oi) {
            int i = base_i + oi; if (i < 0 || i >= body.nx) continue;
            float rx = ((static_cast<float>(i) + 0.5f) * dx - px) * inv_dx;
            float rx2 = rx * rx; if (rx2 >= 4.0f) continue;
            for (int oj = -2; oj <= 2; ++oj) {
                int j = base_j + oj; if (j < 0 || j >= body.ny) continue;
                float ry = ((static_cast<float>(j) + 0.5f) * dy - py) * inv_dy;
                float rxy2 = rx2 + ry * ry; if (rxy2 >= 4.0f) continue;
                for (int ok = -2; ok <= 2; ++ok) {
                    int k = base_k + ok; if (k < 0 || k >= body.nz) continue;
                    float rz = ((static_cast<float>(k) + 0.5f) * dz - pz) * inv_dz;
                    float r2 = rxy2 + rz * rz; if (r2 >= 4.0f) continue;
                    float q = 0.5f * sqrtf(r2); float omq = 1.0f - q; float omq2 = omq * omq;
                    const float w = omq2 * omq2 * (4.0f * q + 1.0f) * inv_w;
                    if (w < 1.0e-7f) continue;
                    const int nidx = body.node_offset + (i * body.ny + j) * body.nz + k;
                    add_fext(nidx, w);
                }
            }
        }
        return;
    }

    const int min_off = (eff_scheme == 1 || eff_scheme == 4) ? -2 : -1;
    const int max_off = (eff_scheme == 1 || eff_scheme == 4) ? 2 : 1;
    float Sx[5], dSx[5], Sy[5], dSy[5], Sz[5], dSz[5];
    tlmpm_eval_1d_stencil(eff_scheme, px, base_i, dx, ts.lp0[0], min_off, max_off, Sx, dSx);
    tlmpm_eval_1d_stencil(eff_scheme, py, base_j, dy, ts.lp0[1], min_off, max_off, Sy, dSy);
    tlmpm_eval_1d_stencil(eff_scheme, pz, base_k, dz, ts.lp0[2], min_off, max_off, Sz, dSz);

    for (int oi = min_off; oi <= max_off; ++oi) {
        int i = base_i + oi; if (i < 0 || i >= body.nx) continue;
        float sx = Sx[oi - min_off]; if (sx < 1.0e-7f) continue;
        for (int oj = min_off; oj <= max_off; ++oj) {
            int j = base_j + oj; if (j < 0 || j >= body.ny) continue;
            float sy = Sy[oj - min_off]; if (sy < 1.0e-7f) continue;
            for (int ok = min_off; ok <= max_off; ++ok) {
                int k = base_k + ok; if (k < 0 || k >= body.nz) continue;
                const float w = sx * sy * Sz[ok - min_off];
                if (w < 1.0e-7f) continue;
                const int nidx = body.node_offset + (i * body.ny + j) * body.nz + k;
                add_fext(nidx, w);
            }
        }
    }
}

__global__ void kernel_tl_update_ref_grid_3d(
    TLMPMRefNode3D* d_ref_grid, TLMPMDFGSNode3D* d_tl_dfgs,
    int num_ref_nodes, float dt, float avg_p_mass) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_ref_nodes) return;
    const float m_floor = fmaxf(1.0e-12f * avg_p_mass, 1.0e-20f);

    if (d_tl_dfgs != nullptr && d_tl_dfgs[idx].alpha_sep > 0.0f) {
        TLMPMDFGSNode3D& dn = d_tl_dfgs[idx];
        for (int s = 0; s < 2; ++s) {
            const float ms = dn.m_side[s];
            if (ms <= m_floor) continue;
            const float inv_ms = 1.0f / ms;
            const float m_ref_s = (dn.w_sum_side[s] > 1.0e-20f) ? (ms / dn.w_sum_side[s]) : fmaxf(avg_p_mass, 1.0e-12f);
            const float m_tol_s = 1.0e-3f * m_ref_s;
            const float reg_s = (ms * ms) / (ms * ms + m_tol_s * m_tol_s);
            dn.v_side[s][0] = dn.p_side[s][0] * inv_ms;
            dn.v_side[s][1] = dn.p_side[s][1] * inv_ms;
            dn.v_side[s][2] = dn.p_side[s][2] * inv_ms;
            dn.v_new_side[s][0] = dn.v_side[s][0] + dt * (reg_s * dn.f_int_side[s][0] + dn.f_ext_side[s][0]) * inv_ms;
            dn.v_new_side[s][1] = dn.v_side[s][1] + dt * (reg_s * dn.f_int_side[s][1] + dn.f_ext_side[s][1]) * inv_ms;
            dn.v_new_side[s][2] = dn.v_side[s][2] + dt * (reg_s * dn.f_int_side[s][2] + dn.f_ext_side[s][2]) * inv_ms;
        }
        const float m0 = dn.m_side[0], m1 = dn.m_side[1];
        if (m0 > m_floor && m1 > m_floor) {
            const float m_tot = m0 + m1;
            const float inv_mtot = 1.0f / m_tot;
            const float vcm0 = (m0 * dn.v_new_side[0][0] + m1 * dn.v_new_side[1][0]) * inv_mtot;
            const float vcm1 = (m0 * dn.v_new_side[0][1] + m1 * dn.v_new_side[1][1]) * inv_mtot;
            const float vcm2 = (m0 * dn.v_new_side[0][2] + m1 * dn.v_new_side[1][2]) * inv_mtot;
            const float dvx = dn.v_new_side[0][0] - dn.v_new_side[1][0];
            const float dvy = dn.v_new_side[0][1] - dn.v_new_side[1][1];
            const float dvz = dn.v_new_side[0][2] - dn.v_new_side[1][2];
            const float vn = dvx * dn.n[0] + dvy * dn.n[1] + dvz * dn.n[2];
            if (vn < 0.0f) {
                const float w0 = m1 * inv_mtot, w1 = m0 * inv_mtot;
                const float vtx = dvx - vn * dn.n[0];
                const float vty = dvy - vn * dn.n[1];
                const float vtz = dvz - vn * dn.n[2];
                const float vt_mag = sqrtf(vtx * vtx + vty * vty + vtz * vtz);
                constexpr float mu_fric = 0.25f;
                const float vt_scale = (vt_mag > 1.0e-12f) ? fminf(1.0f, (mu_fric * (-vn)) / vt_mag) : 0.0f;
                dn.v_new_side[0][0] -= w0 * (vn * dn.n[0] + vt_scale * vtx);
                dn.v_new_side[0][1] -= w0 * (vn * dn.n[1] + vt_scale * vty);
                dn.v_new_side[0][2] -= w0 * (vn * dn.n[2] + vt_scale * vtz);
                dn.v_new_side[1][0] += w1 * (vn * dn.n[0] + vt_scale * vtx);
                dn.v_new_side[1][1] += w1 * (vn * dn.n[1] + vt_scale * vty);
                dn.v_new_side[1][2] += w1 * (vn * dn.n[2] + vt_scale * vtz);
            } else {
                const float c_coh = 1.0f - dn.alpha_sep;
                if (c_coh > 0.0f) {
                    const float c_sep = dn.alpha_sep;
                    dn.v_new_side[0][0] = c_sep * dn.v_new_side[0][0] + c_coh * vcm0;
                    dn.v_new_side[0][1] = c_sep * dn.v_new_side[0][1] + c_coh * vcm1;
                    dn.v_new_side[0][2] = c_sep * dn.v_new_side[0][2] + c_coh * vcm2;
                    dn.v_new_side[1][0] = c_sep * dn.v_new_side[1][0] + c_coh * vcm0;
                    dn.v_new_side[1][1] = c_sep * dn.v_new_side[1][1] + c_coh * vcm1;
                    dn.v_new_side[1][2] = c_sep * dn.v_new_side[1][2] + c_coh * vcm2;
                }
            }
        }
        return;
    }

    TLMPMRefNode3D& node = d_ref_grid[idx];
    if (node.m0 <= m_floor) return;
    const float inv_m = 1.0f / node.m0;
    const float m_ref = (node.w_sum > 1.0e-20f) ? (node.m0 / node.w_sum) : fmaxf(avg_p_mass, 1.0e-12f);
    const float m_tol = 1.0e-3f * m_ref;
    const float reg = (node.m0 * node.m0) / (node.m0 * node.m0 + m_tol * m_tol);
    node.v_new[0] = node.v[0] + dt * (reg * node.f_int[0] + node.f_ext[0]) * inv_m;
    node.v_new[1] = node.v[1] + dt * (reg * node.f_int[1] + node.f_ext[1]) * inv_m;
    node.v_new[2] = node.v[2] + dt * (reg * node.f_int[2] + node.f_ext[2]) * inv_m;
}

__global__ void kernel_tl_g2p_stress_3d(
    MPMParticle3DSoA soa, int num_particles,
    const TLMPMBodyInfo3D* d_bodies,
    TLMPMParticleState3D* d_tl_particles,
    const TLMPMRefNode3D* d_ref_grid,
    const TLMPMDFGSNode3D* d_tl_dfgs,
    int nx, int ny, int nz,
    float dx, float dy, float dz, float dt,
    float xmin, float ymin, float zmin,
    int global_transfer_scheme,
    int velocity_scheme, float flip_blend,
    bool global_smooth_plastic_strain,
    bool enable_frictional_heating, bool enable_thermal_conduction,
    int bc_x_min, int bc_x_max,
    int bc_y_min, int bc_y_max,
    int bc_z_min, int bc_z_max,
    const MaterialTable3D* d_mat_tables,
    bool enable_impact_welding,
    int* d_boundary_flags) {
    int p_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (p_idx >= num_particles || (soa.state && soa.state[p_idx] == 2) || soa.m[p_idx] <= 0.0f) return;

    TLMPMParticleState3D& ts = d_tl_particles[p_idx];
    if (ts.tl_active == 0 || ts.body_idx < 0) return;
    const TLMPMBodyInfo3D& body = d_bodies[ts.body_idx];
    const int obj_id = soa.object_id[p_idx];
    const MaterialTable3D& mat = d_mat_tables[obj_id];
    const int eff_scheme = (mat.transfer_scheme >= 0) ? mat.transfer_scheme : global_transfer_scheme;

    const float inv_dx = 1.0f / dx, inv_dy = 1.0f / dy, inv_dz = 1.0f / dz;
    const float px0 = ts.X0[0] - body.ox;
    const float py0 = ts.X0[1] - body.oy;
    const float pz0 = ts.X0[2] - body.oz;
    const int base_i = static_cast<int>(floorf(px0 * inv_dx));
    const int base_j = static_cast<int>(floorf(py0 * inv_dy));
    const int base_k = static_cast<int>(floorf(pz0 * inv_dz));

    auto load_node_vel = [&](int nidx, float& vox, float& voy, float& voz, float& vnx, float& vny, float& vnz) {
        const int side = tl_dfgs_node_side(d_tl_dfgs, nidx, ts.X0[0], ts.X0[1], ts.X0[2]);
        if (side >= 0 && d_tl_dfgs[nidx].m_side[side] > 1.0e-20f) {
            const TLMPMDFGSNode3D& dn = d_tl_dfgs[nidx];
            vox = dn.v_side[side][0]; voy = dn.v_side[side][1]; voz = dn.v_side[side][2];
            vnx = dn.v_new_side[side][0]; vny = dn.v_new_side[side][1]; vnz = dn.v_new_side[side][2];
        } else {
            const TLMPMRefNode3D& node = d_ref_grid[nidx];
            vox = node.v[0]; voy = node.v[1]; voz = node.v[2];
            vnx = node.v_new[0]; vny = node.v_new[1]; vnz = node.v_new[2];
        }
    };

    float v_pic[3] = {0.0f, 0.0f, 0.0f};
    float dv_flip[3] = {0.0f, 0.0f, 0.0f};
    float F_dot[9] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float B_new[9] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    if (eff_scheme == 3) {
        float inv_w_sum = 0.0f;
        float delta[3] = {0.0f, 0.0f, 0.0f};
        float D_inv[9];
        if (tlmpm_radial_mls_moments(px0, py0, pz0, base_i, base_j, base_k,
                                     body.nx, body.ny, body.nz, dx, dy, dz,
                                     inv_w_sum, delta, D_inv)) {
            float A_mat[9] = {0,0,0, 0,0,0, 0,0,0};
            for (int oi = -2; oi <= 2; ++oi) {
                int i = base_i + oi; if (i < 0 || i >= body.nx) continue;
                float dist_x = (static_cast<float>(i) + 0.5f) * dx - px0;
                float rx = dist_x * inv_dx; float rx2 = rx * rx; if (rx2 >= 4.0f) continue;
                float dcx = dist_x - delta[0];
                for (int oj = -2; oj <= 2; ++oj) {
                    int j = base_j + oj; if (j < 0 || j >= body.ny) continue;
                    float dist_y = (static_cast<float>(j) + 0.5f) * dy - py0;
                    float ry = dist_y * inv_dy; float rxy2 = rx2 + ry * ry; if (rxy2 >= 4.0f) continue;
                    float dcy = dist_y - delta[1];
                    for (int ok = -2; ok <= 2; ++ok) {
                        int k = base_k + ok; if (k < 0 || k >= body.nz) continue;
                        float dist_z = (static_cast<float>(k) + 0.5f) * dz - pz0;
                        float rz = dist_z * inv_dz; float r2 = rxy2 + rz * rz; if (r2 >= 4.0f) continue;
                        float q = 0.5f * sqrtf(r2); float omq = 1.0f - q; float omq2 = omq * omq;
                        const float w = omq2 * omq2 * (4.0f * q + 1.0f) * inv_w_sum;
                        if (w < 1.0e-7f) continue;
                        float dcz = dist_z - delta[2];
                        const int nidx = body.node_offset + (i * body.ny + j) * body.nz + k;
                        float vox, voy, voz, vix, viy, viz;
                        load_node_vel(nidx, vox, voy, voz, vix, viy, viz);
                        v_pic[0] += w * vix;
                        v_pic[1] += w * viy;
                        v_pic[2] += w * viz;
                        dv_flip[0] += w * (vix - vox);
                        dv_flip[1] += w * (viy - voy);
                        dv_flip[2] += w * (viz - voz);

                        A_mat[0] += w * vix * dcx; A_mat[1] += w * vix * dcy; A_mat[2] += w * vix * dcz;
                        A_mat[3] += w * viy * dcx; A_mat[4] += w * viy * dcy; A_mat[5] += w * viy * dcz;
                        A_mat[6] += w * viz * dcx; A_mat[7] += w * viz * dcy; A_mat[8] += w * viz * dcz;
                    }
                }
            }
            tlmpm_mat3_mul(A_mat, D_inv, B_new);
            for (int m = 0; m < 9; ++m) F_dot[m] = B_new[m];
        }
    } else {
        const int min_off = (eff_scheme == 1 || eff_scheme == 4) ? -2 : -1;
        const int max_off = (eff_scheme == 1 || eff_scheme == 4) ? 2 : 1;
        float Sx[5], dSx[5], Sy[5], dSy[5], Sz[5], dSz[5];
        tlmpm_eval_1d_stencil(eff_scheme, px0, base_i, dx, ts.lp0[0], min_off, max_off, Sx, dSx);
        tlmpm_eval_1d_stencil(eff_scheme, py0, base_j, dy, ts.lp0[1], min_off, max_off, Sy, dSy);
        tlmpm_eval_1d_stencil(eff_scheme, pz0, base_k, dz, ts.lp0[2], min_off, max_off, Sz, dSz);

        const float d_scale = (eff_scheme == 4) ? 3.0f : 4.0f;
        const float Dinv_x = d_scale * inv_dx * inv_dx;
        const float Dinv_y = d_scale * inv_dy * inv_dy;
        const float Dinv_z = d_scale * inv_dz * inv_dz;

        for (int oi = min_off; oi <= max_off; ++oi) {
            int i = base_i + oi; if (i < 0 || i >= body.nx) continue;
            float sx = Sx[oi - min_off], dsx = dSx[oi - min_off];
            if (sx < 1.0e-7f && fabsf(dsx) < 1.0e-7f) continue;
            float dist_x = (static_cast<float>(i) + 0.5f) * dx - px0;
            for (int oj = min_off; oj <= max_off; ++oj) {
                int j = base_j + oj; if (j < 0 || j >= body.ny) continue;
                float sy = Sy[oj - min_off], dsy = dSy[oj - min_off];
                if (sy < 1.0e-7f && fabsf(dsy) < 1.0e-7f) continue;
                float dist_y = (static_cast<float>(j) + 0.5f) * dy - py0;
                for (int ok = min_off; ok <= max_off; ++ok) {
                    int k = base_k + ok; if (k < 0 || k >= body.nz) continue;
                    float sz = Sz[ok - min_off], dsz = dSz[ok - min_off];
                    const float w = sx * sy * sz;
                    if (w < 1.0e-7f) continue;
                    const float gx = dsx * sy * sz;
                    const float gy = sx * dsy * sz;
                    const float gz = sx * sy * dsz;
                    float dist_z = (static_cast<float>(k) + 0.5f) * dz - pz0;

                    const int nidx = body.node_offset + (i * body.ny + j) * body.nz + k;
                    float vox, voy, voz, vix, viy, viz;
                    load_node_vel(nidx, vox, voy, voz, vix, viy, viz);
                    v_pic[0] += w * vix;
                    v_pic[1] += w * viy;
                    v_pic[2] += w * viz;
                    dv_flip[0] += w * (vix - vox);
                    dv_flip[1] += w * (viy - voy);
                    dv_flip[2] += w * (viz - voz);

                    F_dot[0] += vix * gx; F_dot[1] += vix * gy; F_dot[2] += vix * gz;
                    F_dot[3] += viy * gx; F_dot[4] += viy * gy; F_dot[5] += viy * gz;
                    F_dot[6] += viz * gx; F_dot[7] += viz * gy; F_dot[8] += viz * gz;

                    if (velocity_scheme == 0) {
                        B_new[0] += w * vix * dist_x * Dinv_x;
                        B_new[1] += w * vix * dist_y * Dinv_y;
                        B_new[2] += w * vix * dist_z * Dinv_z;
                        B_new[3] += w * viy * dist_x * Dinv_x;
                        B_new[4] += w * viy * dist_y * Dinv_y;
                        B_new[5] += w * viy * dist_z * Dinv_z;
                        B_new[6] += w * viz * dist_x * Dinv_x;
                        B_new[7] += w * viz * dist_y * Dinv_y;
                        B_new[8] += w * viz * dist_z * Dinv_z;
                    }
                }
            }
        }
    }

    // Apply extracted spatial contact & mixed TL+UL impulse directly to particle velocity (1x stencil radius,
    // no 3x ref-grid smearing, and no discontinuous grad_dv_contact surface spike; F_dot stays smooth on ref grid).
    v_pic[0] += ts.dv_contact[0];
    v_pic[1] += ts.dv_contact[1];
    v_pic[2] += ts.dv_contact[2];
    dv_flip[0] += ts.dv_contact[0];
    dv_flip[1] += ts.dv_contact[1];
    dv_flip[2] += ts.dv_contact[2];

    // True APIC (velocity_scheme == 0), PIC (1), or FLIP (2) matching ULMPM
    float vx, vy, vz;
    if (velocity_scheme == 2) {
        const float alpha = fminf(fmaxf(flip_blend, 0.0f), 1.0f);
        vx = (1.0f - alpha) * v_pic[0] + alpha * (soa.v[0][p_idx] + dv_flip[0]);
        vy = (1.0f - alpha) * v_pic[1] + alpha * (soa.v[1][p_idx] + dv_flip[1]);
        vz = (1.0f - alpha) * v_pic[2] + alpha * (soa.v[2][p_idx] + dv_flip[2]);
    } else {
        vx = v_pic[0];
        vy = v_pic[1];
        vz = v_pic[2];
    }
    vx = fminf(fmaxf(vx, -25000.0f), 25000.0f);
    vy = fminf(fmaxf(vy, -25000.0f), 25000.0f);
    vz = fminf(fmaxf(vz, -25000.0f), 25000.0f);

    float px = soa.x[0][p_idx] + dt * v_pic[0];
    float py = soa.x[1][p_idx] + dt * v_pic[1];
    float pz = soa.x[2][p_idx] + dt * v_pic[2];

    const float phys_min_x = xmin, phys_max_x = xmin + static_cast<float>(nx) * dx;
    const float phys_min_y = ymin, phys_max_y = ymin + static_cast<float>(ny) * dy;
    const float phys_min_z = zmin, phys_max_z = zmin + static_cast<float>(nz) * dz;

    bool passed_out = false;
    auto clampAxis = [&](float& pos, float& vel, float lo, float hi, int bc_lo, int bc_hi) {
        if (pos < lo) {
            if (bc_lo == 2) { pos = fmaxf(lo, 2.0f * lo - pos); vel = fabsf(vel); }
            else if (bc_lo == 3) { if (d_boundary_flags) atomicExch(&d_boundary_flags[0], 1); passed_out = true; }
            else if (bc_lo == 4 || bc_lo == 5) { passed_out = true; }
            else { pos = lo; if (vel < 0.0f) vel = 0.0f; }
        } else if (pos > hi) {
            if (bc_hi == 2) { pos = fminf(hi, 2.0f * hi - pos); vel = -fabsf(vel); }
            else if (bc_hi == 3) { if (d_boundary_flags) atomicExch(&d_boundary_flags[0], 1); passed_out = true; }
            else if (bc_hi == 4 || bc_hi == 5) { passed_out = true; }
            else { pos = hi; if (vel > 0.0f) vel = 0.0f; }
        }
    };
    clampAxis(px, vx, phys_min_x, phys_max_x, bc_x_min, bc_x_max);
    clampAxis(py, vy, phys_min_y, phys_max_y, bc_y_min, bc_y_max);
    clampAxis(pz, vz, phys_min_z, phys_max_z, bc_z_min, bc_z_max);

    soa.x[0][p_idx] = px; soa.x[1][p_idx] = py; soa.x[2][p_idx] = pz;
    soa.v[0][p_idx] = vx; soa.v[1][p_idx] = vy; soa.v[2][p_idx] = vz;

    if (passed_out) {
        if (soa.state) soa.state[p_idx] = 2;
        soa.m[p_idx] = 0.0f;
        soa.v[0][p_idx] = soa.v[1][p_idx] = soa.v[2][p_idx] = 0.0f;
        ts.tl_active = 0;
        if (d_boundary_flags) atomicExch(&d_boundary_flags[1], 1);
        return;
    }

    const float max_B = 2.0f / fmaxf(dt, 1.0e-12f);
    for (int m = 0; m < 9; ++m) {
        ts.B_ref[m] = (velocity_scheme == 0) ? fminf(fmaxf(B_new[m], -max_B), max_B) : 0.0f;
        ts.F[m] += dt * F_dot[m];
    }

    float Finv[9];
    const float J_new = tlmpm_inv3x3(ts.F, Finv);
    float L_flat[9];
    tlmpm_mat3_mul(F_dot, Finv, L_flat);
    float L_mat[3][3] = {
        {fminf(fmaxf(L_flat[0], -max_B), max_B), fminf(fmaxf(L_flat[1], -max_B), max_B), fminf(fmaxf(L_flat[2], -max_B), max_B)},
        {fminf(fmaxf(L_flat[3], -max_B), max_B), fminf(fmaxf(L_flat[4], -max_B), max_B), fminf(fmaxf(L_flat[5], -max_B), max_B)},
        {fminf(fmaxf(L_flat[6], -max_B), max_B), fminf(fmaxf(L_flat[7], -max_B), max_B), fminf(fmaxf(L_flat[8], -max_B), max_B)}
    };
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            if (soa.B[r][c]) soa.B[r][c][p_idx] = (velocity_scheme == 0) ? L_mat[r][c] : 0.0f;
            if (soa.L_grad[r][c] && soa.L_grad[r][c] != soa.B[r][c]) soa.L_grad[r][c][p_idx] = L_mat[r][c];
        }
    }

    // Apply interfacial frictional heating & thermal conduction gathered from spatial grid (matches ULMPM)
    if ((enable_frictional_heating || enable_thermal_conduction) && mat.Cp > 0.0f && soa.e_int && soa.temperature) {
        bool thermal_updated = false;
        float e_int_cur = soa.e_int[p_idx];
        float temp_cur = soa.temperature[p_idx];
        if (enable_frictional_heating && ts.q_fric > 0.0f) {
            e_int_cur += ts.q_fric;
            temp_cur = mat.T_room + e_int_cur / mat.Cp;
            thermal_updated = true;
        }
        if (enable_thermal_conduction && fabsf(ts.dT_cond) > 1.0e-6f) {
            e_int_cur = fmaxf(0.0f, e_int_cur + mat.Cp * ts.dT_cond);
            temp_cur = mat.T_room + e_int_cur / mat.Cp;
            thermal_updated = true;
        }
        if (thermal_updated) {
            soa.e_int[p_idx] = e_int_cur;
            soa.temperature[p_idx] = temp_cur;
        }
    }

    const float ep_cur = soa.ep_bar ? soa.ep_bar[p_idx] : 0.0f;
    const bool use_nonlocal = (mat.smooth_plastic_strain >= 0) ? (mat.smooth_plastic_strain != 0) : global_smooth_plastic_strain;
    const float ep_smoothed = use_nonlocal ? ts.ep_nl : ep_cur;
    update_particle_stress_constitutive(p_idx, dt, L_mat, soa, mat, ep_smoothed, enable_impact_welding, fminf(dx, fminf(dy, dz)), (eff_scheme == 1), nullptr, 0.0f, 0.0f, 0.0f, dx, dy, dz);

    float F_frob2 = 0.0f;
    for (int m = 0; m < 9; ++m) F_frob2 += ts.F[m] * ts.F[m];
    const float I1_bar = (J_new > 1.0e-6f) ? (F_frob2 / cbrtf(J_new * J_new)) : 1.0e6f;
    const bool failed_now = (soa.has_failed && soa.has_failed[p_idx] != 0) || (soa.damage && soa.damage[p_idx] >= 0.99f);
    if (failed_now || J_new < 0.25f || J_new > 4.0f || I1_bar > 6.0f || !isfinite(J_new) || !isfinite(I1_bar)) {
        ts.tl_active = 0;
    }
}

// Standalone stress update kernel (loads L_grad from SoA and invokes constitutive math)
__global__ void kernel_stress_update_3d(MPMParticle3DSoA soa, int num_particles, float dt, const MaterialTable3D* d_mat_tables) {
    int p_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (p_idx >= num_particles || (soa.state && soa.state[p_idx] == 2) || soa.m[p_idx] <= 0.0f) return;

    int obj_id = soa.object_id[p_idx];
    const MaterialTable3D& mat = d_mat_tables[obj_id];

    float L[3][3];
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            L[r][c] = soa.L_grad[r][c] ? soa.L_grad[r][c][p_idx] : 0.0f;
        }
    }

    bool is_gimp = (mat.transfer_scheme < 0 || mat.transfer_scheme == 1);
    update_particle_stress_constitutive(p_idx, dt, L, soa, mat, 0.0f, false, 0.01f, is_gimp);
}

__global__ void kernel_compute_max_speed(MPMParticle3DSoA soa, int num_particles, float* d_max_speed, const MaterialTable3D* d_mat_tables) {
    extern __shared__ float s_max[];
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    float local_max = 100.0f;
    if (idx < num_particles && (!soa.state || soa.state[idx] != 2) && soa.m[idx] > 0.0f) {
        int obj_id = soa.object_id[idx];
        const MaterialTable3D& mat = d_mat_tables[obj_id];
        float c_s = 0.0f;
        if (mat.material_model == MPMMaterialModel::CRESTReactiveBurn ||
            mat.material_model == MPMMaterialModel::JWLProgrammedBurn ||
            mat.material_model == MPMMaterialModel::LeeTarverIgnitionGrowth) {
            float C0 = (mat.solid_model == SolidReactantEOS::DavisSolid) ? mat.davis_c0 : (mat.mg_c0 > 100.0f ? mat.mg_c0 : 2500.0f);
            float c_det = (mat.product_model == DetonationProductEOS::DavisProduct) ? ((mat.davis_pc > 1.0e6f) ? 7500.0f : 6000.0f) : (mat.det_vel > 1000.0f ? mat.det_vel : 6930.0f);
            float lam = soa.lambda ? soa.lambda[idx] : 0.0f;
            if (lam >= 1.0f) {
                float v_rel = fmaxf(soa.V[idx] / (soa.V0[idx] > 1.0e-20f ? soa.V0[idx] : 1.0e-20f), 0.02f);
                float p_p = soa.sigma_voigt[0]
                    ? -0.33333334f * (soa.sigma_voigt[0][idx] + soa.sigma_voigt[1][idx] + soa.sigma_voigt[2][idx])
                    : (soa.sigma[0][0] ? -0.33333334f * (soa.sigma[0][0][idx] + soa.sigma[1][1][idx] + soa.sigma[2][2][idx]) : 0.0f);
                p_p = fmaxf(1.0f, p_p);
                bool use_davis_solid = (mat.solid_model == SolidReactantEOS::DavisSolid) || (mat.material_model == MPMMaterialModel::CRESTReactiveBurn);
                bool use_davis_prod = (mat.product_model == DetonationProductEOS::DavisProduct) || (mat.material_model == MPMMaterialModel::CRESTReactiveBurn);
                float rho_ref = (mat.density > 10.0f) ? mat.density : (use_davis_solid ? mat.davis_rho0 : 1630.0f);
                if (use_davis_prod) {
                    float gamma_eff = mat.davis_k + 1.0f;
                    float rho_cur = rho_ref / v_rel;
                    c_s = sqrtf(fmaxf(100.0f, gamma_eff * p_p / rho_cur));
                } else {
                    c_s = JWL::computeJWLSoundSpeed(v_rel, p_p, mat.jwl_A, mat.jwl_B, mat.jwl_R1, mat.jwl_R2, mat.jwl_omega, rho_ref);
                }
            } else if (lam > 0.0f) {
                c_s = c_det;
            } else {
                c_s = C0;
            }
        } else {
            float V0_val = (soa.V0 && soa.V0[idx] > 1.0e-20f) ? soa.V0[idx] : 1.0e-20f;
            float J_val = soa.V ? (soa.V[idx] / V0_val) : 1.0f;
            float p_p = soa.sigma_voigt[0]
                ? -0.33333334f * (soa.sigma_voigt[0][idx] + soa.sigma_voigt[1][idx] + soa.sigma_voigt[2][idx])
                : (soa.sigma[0][0] ? -0.33333334f * (soa.sigma[0][0][idx] + soa.sigma[1][1][idx] + soa.sigma[2][2][idx]) : 0.0f);
            float e_val = soa.e_int ? soa.e_int[idx] : 0.0f;
            c_s = Blast::Materials::computeInstantaneousSoundSpeed<float>(mat, J_val, p_p, e_val);
        }
        if (isnan(c_s) || isinf(c_s)) c_s = 5000.0f;
        float vx = soa.v[0][idx], vy = soa.v[1][idx], vz = soa.v[2][idx];
        float v_mag = sqrtf(vx * vx + vy * vy + vz * vz);
        v_mag = fminf(25000.0f, v_mag);
        local_max = fmaxf(local_max, c_s + v_mag);
    }
    s_max[tid] = local_max;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            s_max[tid] = fmaxf(s_max[tid], s_max[tid + s]);
        }
        __syncthreads();
    }

    if (tid == 0) {
        atomicMax((int*)d_max_speed, __float_as_int(s_max[0]));
    }
}

// Helper to copy a particle's full state within SoA
__device__ inline void copy_particle_soa(MPMParticle3DSoA soa, int dst, int src) {
    if (dst == src) return;
    for (int d = 0; d < 3; ++d) {
        if (soa.x[d]) soa.x[d][dst] = soa.x[d][src];
        if (soa.v[d]) soa.v[d][dst] = soa.v[d][src];
        if (soa.lp[d]) soa.lp[d][dst] = soa.lp[d][src];
    }
    if (soa.sigma_voigt[0]) {
        #pragma unroll
        for (int k = 0; k < 6; ++k) {
            soa.sigma_voigt[k][dst] = soa.sigma_voigt[k][src];
        }
    } else {
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) {
                if (soa.sigma[r][c]) soa.sigma[r][c][dst] = soa.sigma[r][c][src];
            }
        }
    }
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            if (soa.B[r][c]) soa.B[r][c][dst] = soa.B[r][c][src];
            if (soa.L_grad[r][c] && soa.L_grad[r][c] != soa.B[r][c]) {
                soa.L_grad[r][c][dst] = soa.L_grad[r][c][src];
            }
        }
    }
    if (soa.lp[0]) soa.lp[0][dst] = soa.lp[0][src];
    if (soa.lp[1]) soa.lp[1][dst] = soa.lp[1][src];
    if (soa.lp[2]) soa.lp[2][dst] = soa.lp[2][src];
    if (soa.m) soa.m[dst] = soa.m[src];
    if (soa.V0) soa.V0[dst] = soa.V0[src];
    if (soa.V) soa.V[dst] = soa.V[src];
    if (soa.e_int) soa.e_int[dst] = soa.e_int[src];
    if (soa.temperature) soa.temperature[dst] = soa.temperature[src];
    if (soa.ep_bar) soa.ep_bar[dst] = soa.ep_bar[src];
    if (soa.ep_nl_prev) soa.ep_nl_prev[dst] = soa.ep_nl_prev[src];
    if (soa.damage) soa.damage[dst] = soa.damage[src];
    if (soa.lambda) soa.lambda[dst] = soa.lambda[src];
    if (soa.t_arrival) soa.t_arrival[dst] = soa.t_arrival[src];
    if (soa.v_min) soa.v_min[dst] = soa.v_min[src];
    if (soa.s_shock) soa.s_shock[dst] = soa.s_shock[src];
    if (soa.weibull_factor) soa.weibull_factor[dst] = soa.weibull_factor[src];
    if (soa.contact_radius) soa.contact_radius[dst] = soa.contact_radius[src];
    if (soa.has_failed) soa.has_failed[dst] = soa.has_failed[src];
    if (soa.object_id) soa.object_id[dst] = soa.object_id[src];
    if (soa.state) soa.state[dst] = soa.state[src];
    if (soa.cluster_id) soa.cluster_id[dst] = soa.cluster_id[src];
    if (soa.material_id) soa.material_id[dst] = soa.material_id[src];
    for (int k = 0; k < 9; ++k) {
        if (soa.F_total[k]) soa.F_total[k][dst] = soa.F_total[k][src];
    }
    for (int k = 0; k < 6; ++k) {
        if (soa.hill_axes[k]) soa.hill_axes[k][dst] = soa.hill_axes[k][src];
    }
}

__global__ void kernel_count_active_particles(MPMParticle3DSoA soa, int num_particles, int* d_active_count) {
    extern __shared__ int s_count[];
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    int local_active = 0;
    if (idx < num_particles) {
        bool active = ((!soa.state || soa.state[idx] != 2) && soa.m[idx] > 0.0f);
        local_active = active ? 1 : 0;
    }
    s_count[tid] = local_active;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            s_count[tid] += s_count[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0 && s_count[0] > 0) {
        atomicAdd(d_active_count, s_count[0]);
    }
}

__global__ void kernel_gather_holes_and_sources(
    MPMParticle3DSoA soa, int num_particles, int active_target,
    int* d_holes, int* d_sources, int* d_counters)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_particles) return;

    bool is_active = (!soa.state || soa.state[idx] != 2) && (soa.m[idx] > 0.0f);

    if (idx < active_target) {
        if (!is_active) {
            int slot = atomicAdd(&d_counters[0], 1);
            d_holes[slot] = idx;
        }
    } else {
        if (is_active) {
            int slot = atomicAdd(&d_counters[1], 1);
            d_sources[slot] = idx;
        }
    }
}

// Compaction kernel: relocates remaining active particles to fill holes
__global__ void kernel_compact_particles(
    MPMParticle3DSoA soa, const int* d_holes, const int* d_sources, int num_moves)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_moves) return;

    int dst = d_holes[idx];
    int src = d_sources[idx];
    copy_particle_soa(soa, dst, src);
}

// Sample continuum velocity at a single point (x, y, z) using the configured transfer scheme and material-specific grid fields
__global__ void kernel_sample_grid_velocity_single(
    const MPMGridNode3D* grid,
    int nx, int ny, int nz,
    float dx, float dy, float dz,
    float xmin, float ymin, float zmin,
    int bc_x_min, int bc_x_max,
    int bc_y_min, int bc_y_max,
    int bc_z_min, int bc_z_max,
    float x, float y, float z,
    int transfer_scheme,
    int target_mat,
    const int* d_mat_tag,
    const float* d_mat_grid_m,
    const float* d_mat_grid_v,
    const float* d_mat_grid_dv,
    int num_materials,
    size_t num_nodes_total,
    float* out_vel_and_flag, // float4: vx, vy, vz, flag (1.0 = success, 0.0 = out of bounds / empty)
    MPMGridView3D gv = {}
) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    out_vel_and_flag[0] = 0.0f;
    out_vel_and_flag[1] = 0.0f;
    out_vel_and_flag[2] = 0.0f;
    out_vel_and_flag[3] = 0.0f;

    float px = x - xmin;
    float py = y - ymin;
    float pz = z - zmin;

    if (px < 0.0f || px >= static_cast<float>(nx) * dx ||
        py < 0.0f || py >= static_cast<float>(ny) * dy ||
        pz < 0.0f || pz >= static_cast<float>(nz) * dz) {
        return;
    }

    int base_i = static_cast<int>(floorf(px / dx));
    int base_j = static_cast<int>(floorf(py / dy));
    int base_k = static_cast<int>(floorf(pz / dz));

    float sum_vx = 0.0f, sum_vy = 0.0f, sum_vz = 0.0f;
    float weight_sum = 0.0f;

    if (transfer_scheme == 3) {
        // RadialMLS (Wendland C2 kernel with per-axis cell-metric normalization, 5-point stencil per axis)
        float inv_dx = 1.0f / dx, inv_dy = 1.0f / dy, inv_dz = 1.0f / dz;
        for (int offset_i = -2; offset_i <= 2; ++offset_i) {
            int i = base_i + offset_i;
            float sign_x = 1.0f;
            if (!resolve_ghost_node_3d(i, sign_x, nx, bc_x_min, bc_x_max)) continue;
            float node_x = (static_cast<float>(base_i + offset_i) + 0.5f) * dx;

            for (int offset_j = -2; offset_j <= 2; ++offset_j) {
                int j = base_j + offset_j;
                float sign_y = 1.0f;
                if (!resolve_ghost_node_3d(j, sign_y, ny, bc_y_min, bc_y_max)) continue;
                float node_y = (static_cast<float>(base_j + offset_j) + 0.5f) * dy;

                for (int offset_k = -2; offset_k <= 2; ++offset_k) {
                    int k = base_k + offset_k;
                    float sign_z = 1.0f;
                    if (!resolve_ghost_node_3d(k, sign_z, nz, bc_z_min, bc_z_max)) continue;
                    float node_z = (static_cast<float>(base_k + offset_k) + 0.5f) * dz;

                    float dist_x = (node_x - px) * inv_dx;
                    float dist_y = (node_y - py) * inv_dy;
                    float dist_z = (node_z - pz) * inv_dz;
                    float r_norm = sqrtf(dist_x * dist_x + dist_y * dist_y + dist_z * dist_z);
                    if (r_norm >= 2.0f) continue;

                    float weight = evalWendland_C2_dev(r_norm, 2.0f);
                    if (weight < 1.0e-7f) continue;

                    const long long slot_ll = (gv.nx > 0) ? gv.slotIndex(i, j, k)
                                                          : static_cast<long long>((static_cast<size_t>(i) * ny + j) * nz + k);
                    if (slot_ll < 0) continue;
                    size_t node_idx = static_cast<size_t>(slot_ll);
                    float n_vx = 0.0f, n_vy = 0.0f, n_vz = 0.0f;
                    bool node_valid = false;

                    if (target_mat >= 0 && d_mat_grid_m != nullptr) {
                        float dvx = 0.0f, dvy = 0.0f, dvz = 0.0f;
                        float m_val = mpm_mat_node_kinematics(grid, d_mat_tag, d_mat_grid_m, d_mat_grid_v, d_mat_grid_dv,
                                                              num_materials, num_nodes_total, target_mat, node_idx,
                                                              0.0f, 0.0f, 0.0f, n_vx, n_vy, n_vz, dvx, dvy, dvz);
                        if (m_val > 1.0e-20f) {
                            node_valid = true;
                        }
                    }
                    if (!node_valid) {
                        const MPMGridNode3D& node = grid[node_idx];
                        if (node.m > MPMGridNode3D::MIN_MASS) {
                            float inv_m = 1.0f / node.m;
                            n_vx = node.p[0] * inv_m;
                            n_vy = node.p[1] * inv_m;
                            n_vz = node.p[2] * inv_m;
                            node_valid = true;
                        }
                    }

                    if (node_valid) {
                        sum_vx += weight * sign_x * n_vx;
                        sum_vy += weight * sign_y * n_vy;
                        sum_vz += weight * sign_z * n_vz;
                        weight_sum += weight;
                    }
                }
            }
        }
    } else {
        int min_offset = -1;
        int max_offset = 2;
        if (transfer_scheme == 4) { // CubicBSpline
            min_offset = -2;
            max_offset = 2;
        }

        float Sx_arr[5], Sy_arr[5], Sz_arr[5];
        float lp_x = 0.5f * dx, lp_y = 0.5f * dy, lp_z = 0.5f * dz;

        #pragma unroll
        for (int offset = min_offset; offset <= max_offset; ++offset) {
            int idx = offset - min_offset;
            float nx_val = (static_cast<float>(base_i + offset) + 0.5f) * dx;
            if (transfer_scheme == 1) { // GIMP
                Sx_arr[idx] = evalGIMP_S_dev(px, nx_val, dx, lp_x);
            } else if (transfer_scheme == 2) { // BSpline
                Sx_arr[idx] = evalBSpline_S_dev(px, nx_val, dx);
            } else if (transfer_scheme == 4) { // CubicBSpline
                Sx_arr[idx] = evalCubicBSpline_S_dev(px, nx_val, dx);
            } else { // Standard (Linear)
                Sx_arr[idx] = evalLinear_S_dev(px, nx_val, dx);
            }

            float ny_val = (static_cast<float>(base_j + offset) + 0.5f) * dy;
            if (transfer_scheme == 1) {
                Sy_arr[idx] = evalGIMP_S_dev(py, ny_val, dy, lp_y);
            } else if (transfer_scheme == 2) {
                Sy_arr[idx] = evalBSpline_S_dev(py, ny_val, dy);
            } else if (transfer_scheme == 4) {
                Sy_arr[idx] = evalCubicBSpline_S_dev(py, ny_val, dy);
            } else {
                Sy_arr[idx] = evalLinear_S_dev(py, ny_val, dy);
            }

            float nz_val = (static_cast<float>(base_k + offset) + 0.5f) * dz;
            if (transfer_scheme == 1) {
                Sz_arr[idx] = evalGIMP_S_dev(pz, nz_val, dz, lp_z);
            } else if (transfer_scheme == 2) {
                Sz_arr[idx] = evalBSpline_S_dev(pz, nz_val, dz);
            } else if (transfer_scheme == 4) {
                Sz_arr[idx] = evalCubicBSpline_S_dev(pz, nz_val, dz);
            } else {
                Sz_arr[idx] = evalLinear_S_dev(pz, nz_val, dz);
            }
        }

        for (int offset_i = min_offset; offset_i <= max_offset; ++offset_i) {
            int i = base_i + offset_i;
            float sign_x = 1.0f;
            if (!resolve_ghost_node_3d(i, sign_x, nx, bc_x_min, bc_x_max)) continue;
            int i_idx = offset_i - min_offset;
            float Sx = Sx_arr[i_idx];
            if (fabsf(Sx) < 1.0e-7f) continue;

            for (int offset_j = min_offset; offset_j <= max_offset; ++offset_j) {
                int j = base_j + offset_j;
                float sign_y = 1.0f;
                if (!resolve_ghost_node_3d(j, sign_y, ny, bc_y_min, bc_y_max)) continue;
                int j_idx = offset_j - min_offset;
                float Sy = Sy_arr[j_idx];
                if (fabsf(Sy) < 1.0e-7f) continue;

                for (int offset_k = min_offset; offset_k <= max_offset; ++offset_k) {
                    int k = base_k + offset_k;
                    float sign_z = 1.0f;
                    if (!resolve_ghost_node_3d(k, sign_z, nz, bc_z_min, bc_z_max)) continue;
                    int k_idx = offset_k - min_offset;
                    float Sz = Sz_arr[k_idx];
                    if (fabsf(Sz) < 1.0e-7f) continue;

                    float weight = Sx * Sy * Sz;
                    if (weight < 1.0e-7f) continue;
                    const long long slot_ll = (gv.nx > 0) ? gv.slotIndex(i, j, k)
                                                          : static_cast<long long>((static_cast<size_t>(i) * ny + j) * nz + k);
                    if (slot_ll < 0) continue;
                    size_t node_idx = static_cast<size_t>(slot_ll);
                    float n_vx = 0.0f, n_vy = 0.0f, n_vz = 0.0f;
                    bool node_valid = false;

                    if (target_mat >= 0 && d_mat_grid_m != nullptr) {
                        float dvx = 0.0f, dvy = 0.0f, dvz = 0.0f;
                        float m_val = mpm_mat_node_kinematics(grid, d_mat_tag, d_mat_grid_m, d_mat_grid_v, d_mat_grid_dv,
                                                              num_materials, num_nodes_total, target_mat, node_idx,
                                                              0.0f, 0.0f, 0.0f, n_vx, n_vy, n_vz, dvx, dvy, dvz);
                        if (m_val > 1.0e-20f) {
                            node_valid = true;
                        }
                    }
                    if (!node_valid) {
                        const MPMGridNode3D& node = grid[node_idx];
                        if (node.m > MPMGridNode3D::MIN_MASS) {
                            float inv_m = 1.0f / node.m;
                            n_vx = node.p[0] * inv_m;
                            n_vy = node.p[1] * inv_m;
                            n_vz = node.p[2] * inv_m;
                            node_valid = true;
                        }
                    }

                    if (node_valid) {
                        sum_vx += weight * sign_x * n_vx;
                        sum_vy += weight * sign_y * n_vy;
                        sum_vz += weight * sign_z * n_vz;
                        weight_sum += weight;
                    }
                }
            }
        }
    }

    if (weight_sum > 1.0e-6f) {
        out_vel_and_flag[0] = sum_vx / weight_sum;
        out_vel_and_flag[1] = sum_vy / weight_sum;
        out_vel_and_flag[2] = sum_vz / weight_sum;
        out_vel_and_flag[3] = 1.0f;
    }
}

// Runtime detonator ignition kernel directly updating SoA on device
__global__ void kernel_fire_detonator_3d(
    MPMParticle3DSoA soa,
    int num_particles,
    float det_x, float det_y, float det_z, float det_radius,
    float current_sim_time,
    const MaterialTable3D* d_mat_tables, int num_materials,
    int target_object_id,
    float cell_dx
) {
    int p_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (p_idx >= num_particles || (soa.state && soa.state[p_idx] == 2) || soa.m[p_idx] <= 0.0f) return;
    if (target_object_id >= 0 && soa.object_id[p_idx] != target_object_id) return;

    int obj_id = soa.object_id[p_idx];
    if (obj_id < 0 || obj_id >= num_materials) return;
    const MaterialTable3D& mat = d_mat_tables[obj_id];

    bool is_energetic = (mat.material_model == MPMMaterialModel::JWLProgrammedBurn ||
                         mat.material_model == MPMMaterialModel::CRESTReactiveBurn ||
                         mat.material_model == MPMMaterialModel::LeeTarverIgnitionGrowth);
    if (!is_energetic) return;

    float px = soa.x[0][p_idx];
    float py = soa.x[1][p_idx];
    float pz = soa.x[2][p_idx];

    float dx = px - det_x;
    float dy = py - det_y;
    float dz = pz - det_z;
    float dist = sqrtf(dx * dx + dy * dy + dz * dz);
    float eff_dist = (det_radius > 0.0f) ? fmaxf(0.0f, dist - det_radius) : dist;

    if (mat.material_model == MPMMaterialModel::JWLProgrammedBurn) {
        float det_v = fmaxf(mat.det_vel, 100.0f);
        float t_arr = current_sim_time + eff_dist / det_v;
        if (soa.t_arrival) {
            soa.t_arrival[p_idx] = fminf(soa.t_arrival[p_idx], t_arr);
        }
        float core_radius = fmaxf(det_radius, 1.5f * cell_dx);
        if (dist <= core_radius) {
            if (soa.lambda) soa.lambda[p_idx] = 1.0f;
            soa.e_int[p_idx] = mat.detonation_energy;
            float V_p = soa.V[p_idx];
            float V0_p = soa.V0[p_idx];
            float v_ratio = (V0_p > 1.0e-20f) ? (V_p / V0_p) : 1.0f;
            float p_init = Blast::JWL::computeJWLProductPressure(
                v_ratio, mat.detonation_energy,
                mat.jwl_A, mat.jwl_B, mat.jwl_R1, mat.jwl_R2,
                mat.jwl_omega, mat.density
            );
            if (soa.sigma_voigt[0]) {
                soa.sigma_voigt[0][p_idx] = -p_init;
                soa.sigma_voigt[1][p_idx] = -p_init;
                soa.sigma_voigt[2][p_idx] = -p_init;
                soa.sigma_voigt[3][p_idx] = 0.0f;
                soa.sigma_voigt[4][p_idx] = 0.0f;
                soa.sigma_voigt[5][p_idx] = 0.0f;
            }
        }
    } else if (mat.material_model == MPMMaterialModel::CRESTReactiveBurn) {
        float trigger_radius = fmaxf(det_radius, 2.5f * cell_dx);
        if (dist <= trigger_radius) {
            if (soa.s_shock) soa.s_shock[p_idx] = (mat.crest_awe_c0 > 0.0f) ? fmaxf(0.02f, 2.0f * mat.crest_awe_c13) : 1.5f * mat.crest_s_threshold;
            if (soa.lambda) soa.lambda[p_idx] = 1.0f;
            soa.e_int[p_idx] = fmaxf(mat.davis_q_det, mat.detonation_energy);
            float vc = (mat.davis_vc > 0.1f) ? mat.davis_vc : 0.70f;
            if (soa.v_min) soa.v_min[p_idx] = vc;
            soa.V[p_idx] = vc * soa.V0[p_idx];
            float p_init = ((mat.davis_pc > 1.0e6f) ? mat.davis_pc : 15.0e9f);
            if (soa.sigma_voigt[0]) {
                soa.sigma_voigt[0][p_idx] = -p_init;
                soa.sigma_voigt[1][p_idx] = -p_init;
                soa.sigma_voigt[2][p_idx] = -p_init;
                soa.sigma_voigt[3][p_idx] = 0.0f;
                soa.sigma_voigt[4][p_idx] = 0.0f;
                soa.sigma_voigt[5][p_idx] = 0.0f;
            }
        }
    } else if (mat.material_model == MPMMaterialModel::LeeTarverIgnitionGrowth) {
        float trigger_radius = fmaxf(det_radius, 2.5f * cell_dx);
        if (dist <= trigger_radius) {
            if (soa.lambda) soa.lambda[p_idx] = 1.0f;
            soa.e_int[p_idx] = mat.detonation_energy;
            float p_init = 20.0e9f;
            if (soa.sigma_voigt[0]) {
                soa.sigma_voigt[0][p_idx] = -p_init;
                soa.sigma_voigt[1][p_idx] = -p_init;
                soa.sigma_voigt[2][p_idx] = -p_init;
                soa.sigma_voigt[3][p_idx] = 0.0f;
                soa.sigma_voigt[4][p_idx] = 0.0f;
                soa.sigma_voigt[5][p_idx] = 0.0f;
            }
        }
    }
}

// MPMSolver3DCUDA Implementation
MPMSolver3DCUDA::MPMSolver3DCUDA() {}

MPMSolver3DCUDA::~MPMSolver3DCUDA() {
    freeDeviceMemory();
}

void MPMSolver3DCUDA::setSparseGridMode(bool sparse) {
    if (m_sparse_grid_mode != sparse) {
        m_sparse_grid_mode = sparse;
        if (d_grid) {
            freeDeviceMemory();
            m_device_dirty = true;
        } else if (d_mat_tag || d_mat_grid_buffer) {
            freeMatGridBuffers();
        }
    }
}

void MPMSolver3DCUDA::allocateSoABuffer(size_t count) {
    const uint32_t mask = computeSoAChannelMask();
    m_soa_channel_mask = mask;
    m_soa_has_F_total = ((mask & SOA_CH_F_TOTAL) != 0u);
    m_soa_has_hill_axes = ((mask & SOA_CH_HILL_AXES) != 0u);

    // Core float channels: 3(x) + 3(v) + 6(sigma_voigt) + 7(m, V0, V, e_int, temperature, ep_bar, damage) = 19 floats (76 B)
    // Optional float channels allocated ONLY when required by active scheme/materials:
    size_t num_floats = 19ULL;
    if (mask & SOA_CH_B)              num_floats += 9ULL;
    if (mask & SOA_CH_LP)             num_floats += 3ULL;
    if (mask & SOA_CH_EP_NL_PREV)     num_floats += 1ULL;
    if (mask & SOA_CH_WEIBULL)        num_floats += 1ULL;
    if (mask & SOA_CH_CONTACT_RADIUS) num_floats += 1ULL;
    if (mask & SOA_CH_T_ARRIVAL)      num_floats += 1ULL;
    if (mask & SOA_CH_S_SHOCK)        num_floats += 1ULL;
    if (mask & SOA_CH_V_MIN)          num_floats += 1ULL;
    if (mask & SOA_CH_LAMBDA)         num_floats += 1ULL;
    if (mask & SOA_CH_F_TOTAL)        num_floats += 9ULL;
    if (mask & SOA_CH_HILL_AXES)      num_floats += 6ULL;

    // 4 compact uint8_t metadata channels at end: has_failed, object_id, state, material_id (4 B/particle)
    size_t required_bytes = count * (num_floats * sizeof(float) + 4ULL * sizeof(uint8_t));
    if (required_bytes > m_allocated_soa_bytes) {
        if (d_soa_buffer) {
            cudaFree(d_soa_buffer);
            d_soa_buffer = nullptr;
            m_allocated_soa_bytes = 0;
        }
        CUDA_CHECK_ALLOC(cudaMalloc(&d_soa_buffer, required_bytes), "Allocating d_soa_buffer (" + std::to_string(required_bytes) + " bytes)");
        m_allocated_soa_bytes = required_bytes;
    }

    d_soa = MPMParticle3DSoA{};
    float* fptr = static_cast<float*>(d_soa_buffer);
    d_soa.x[0] = fptr; fptr += count;
    d_soa.x[1] = fptr; fptr += count;
    d_soa.x[2] = fptr; fptr += count;

    d_soa.v[0] = fptr; fptr += count;
    d_soa.v[1] = fptr; fptr += count;
    d_soa.v[2] = fptr; fptr += count;

    // 6 Voigt stress components: xx, yy, zz, xy, yz, zx
    d_soa.sigma_voigt[0] = fptr; fptr += count; // xx
    d_soa.sigma_voigt[1] = fptr; fptr += count; // yy
    d_soa.sigma_voigt[2] = fptr; fptr += count; // zz
    d_soa.sigma_voigt[3] = fptr; fptr += count; // xy
    d_soa.sigma_voigt[4] = fptr; fptr += count; // yz
    d_soa.sigma_voigt[5] = fptr; fptr += count; // zx

    // Alias 3x3 sigma tensor directly to Voigt components for seamless backwards compatibility
    d_soa.sigma[0][0] = d_soa.sigma_voigt[0];
    d_soa.sigma[1][1] = d_soa.sigma_voigt[1];
    d_soa.sigma[2][2] = d_soa.sigma_voigt[2];
    d_soa.sigma[0][1] = d_soa.sigma[1][0] = d_soa.sigma_voigt[3];
    d_soa.sigma[1][2] = d_soa.sigma[2][1] = d_soa.sigma_voigt[4];
    d_soa.sigma[2][0] = d_soa.sigma[0][2] = d_soa.sigma_voigt[5];

    d_soa.m = fptr; fptr += count;
    d_soa.V0 = fptr; fptr += count;
    d_soa.V = fptr; fptr += count;
    d_soa.e_int = fptr; fptr += count;
    d_soa.temperature = fptr; fptr += count;
    d_soa.ep_bar = fptr; fptr += count;
    d_soa.damage = fptr; fptr += count;

    if (mask & SOA_CH_B) {
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) {
                d_soa.B[r][c] = fptr; fptr += count;
                d_soa.L_grad[r][c] = d_soa.B[r][c];
            }
        }
    }
    if (mask & SOA_CH_LP) {
        d_soa.lp[0] = fptr; fptr += count;
        d_soa.lp[1] = fptr; fptr += count;
        d_soa.lp[2] = fptr; fptr += count;
    }
    if (mask & SOA_CH_EP_NL_PREV)     { d_soa.ep_nl_prev = fptr; fptr += count; }
    if (mask & SOA_CH_WEIBULL)        { d_soa.weibull_factor = fptr; fptr += count; }
    if (mask & SOA_CH_CONTACT_RADIUS) { d_soa.contact_radius = fptr; fptr += count; }
    if (mask & SOA_CH_T_ARRIVAL)      { d_soa.t_arrival = fptr; fptr += count; }
    if (mask & SOA_CH_S_SHOCK)        { d_soa.s_shock = fptr; fptr += count; }
    if (mask & SOA_CH_V_MIN)          { d_soa.v_min = fptr; fptr += count; }
    if (mask & SOA_CH_LAMBDA)         { d_soa.lambda = fptr; fptr += count; }
    if (mask & SOA_CH_F_TOTAL) {
        for (int k = 0; k < 9; ++k) { d_soa.F_total[k] = fptr; fptr += count; }
    }
    if (mask & SOA_CH_HILL_AXES) {
        for (int k = 0; k < 6; ++k) { d_soa.hill_axes[k] = fptr; fptr += count; }
    }

    // Compact 1-byte metadata arrays placed after all float arrays (preserves 4-byte alignment of all floats)
    uint8_t* u8ptr = reinterpret_cast<uint8_t*>(fptr);
    d_soa.has_failed  = u8ptr; u8ptr += count;
    d_soa.object_id   = u8ptr; u8ptr += count;
    d_soa.state       = u8ptr; u8ptr += count;
    d_soa.material_id = u8ptr; u8ptr += count;
    d_soa.cluster_id  = nullptr;
}

void MPMSolver3DCUDA::freeSoABuffer() {
    if (d_soa_buffer) {
        cudaFree(d_soa_buffer);
        d_soa_buffer = nullptr;
    }
    d_soa = MPMParticle3DSoA{};
    m_allocated_soa_bytes = 0;
    m_soa_channel_mask = 0;
    m_soa_has_F_total = false;
    m_soa_has_hill_axes = false;
}

void MPMSolver3DCUDA::uploadAoS2SoA() {
    size_t count = m_host_particles.size();
    if (count == 0) return;
    allocateDeviceMemory();

    MPMParticleAux3D* d_aux_staging = nullptr;
    int aux_count = 0;
    if (m_soa_has_F_total || m_soa_has_hill_axes) {
        for (auto& p : m_host_particles) {
            const MaterialTable3D& mat = (p.object_id >= 0 && p.object_id < static_cast<int>(m_material_tables.size()))
                ? m_material_tables[p.object_id]
                : (m_material_tables.empty() ? MaterialTable3D{} : m_material_tables[0]);
            if ((isHyperelasticModel(mat.material_model) ||
                 mat.material_model == MPMMaterialModel::Hill48Orthotropic) &&
                p.aux_state_idx < 0) {
                MPMParticleAux3D aux{};
                float ax = mat.anisotropy_dir[0], ay = mat.anisotropy_dir[1], az = mat.anisotropy_dir[2];
                float an = std::sqrt(ax * ax + ay * ay + az * az);
                if (an > 1.0e-6f) {
                    aux.hill_a1[0] = ax / an;
                    aux.hill_a1[1] = ay / an;
                    aux.hill_a1[2] = az / an;
                    if (std::abs(aux.hill_a1[0]) < 0.9f) {
                        aux.hill_a2[0] = 0.0f;
                        aux.hill_a2[1] = -aux.hill_a1[2];
                        aux.hill_a2[2] = aux.hill_a1[1];
                    } else {
                        aux.hill_a2[0] = aux.hill_a1[2];
                        aux.hill_a2[1] = 0.0f;
                        aux.hill_a2[2] = -aux.hill_a1[0];
                    }
                    float bn = std::sqrt(aux.hill_a2[0] * aux.hill_a2[0] +
                                         aux.hill_a2[1] * aux.hill_a2[1] +
                                         aux.hill_a2[2] * aux.hill_a2[2]);
                    if (bn > 1.0e-6f) {
                        aux.hill_a2[0] /= bn;
                        aux.hill_a2[1] /= bn;
                        aux.hill_a2[2] /= bn;
                    }
                }
                p.aux_state_idx = static_cast<int>(m_host_aux_states.size());
                m_host_aux_states.push_back(aux);
            }
        }
        if (!m_host_aux_states.empty()) {
            aux_count = static_cast<int>(m_host_aux_states.size());
            CUDA_CHECK_ALLOC(cudaMalloc(&d_aux_staging, m_host_aux_states.size() * sizeof(MPMParticleAux3D)),
                             "Allocating d_aux_staging for upload");
            cudaMemcpy(d_aux_staging, m_host_aux_states.data(),
                       m_host_aux_states.size() * sizeof(MPMParticleAux3D), cudaMemcpyHostToDevice);
        }
    }

    // Bound staging buffer to 65536 particles (~14 MB max) to prevent unbounded GPU memory allocations
    constexpr size_t MAX_AOS_CHUNK_SIZE = 65536;
    size_t chunk_capacity = std::min(count, MAX_AOS_CHUNK_SIZE);

    if (!d_temp_aos_particles || m_allocated_temp_aos_particles < chunk_capacity) {
        if (d_temp_aos_particles) cudaFree(d_temp_aos_particles);
        CUDA_CHECK_ALLOC(cudaMalloc(&d_temp_aos_particles, chunk_capacity * sizeof(MPMParticle3D)), "Allocating d_temp_aos_particles for upload");
        m_allocated_temp_aos_particles = chunk_capacity;
    }

    // Cache representative particle masses before host mirror can be released
    {
        float min_m = 1.0e30f;
        const size_t scan_n = std::min(count, static_cast<size_t>(10000));
        for (size_t pi = 0; pi < scan_n; ++pi) {
            if (m_host_particles[pi].m > 0.0f && m_host_particles[pi].m < min_m) {
                min_m = m_host_particles[pi].m;
            }
        }
        m_cached_min_particle_mass = (min_m < 1.0e29f) ? min_m : 0.001f;
        m_cached_first_particle_mass = (m_host_particles[0].m > 0.0f) ? m_host_particles[0].m : m_cached_min_particle_mass;
    }

    int threads = 256;
    for (size_t offset = 0; offset < count; offset += chunk_capacity) {
        size_t cur_chunk = std::min(chunk_capacity, count - offset);
        cudaMemcpy(d_temp_aos_particles, m_host_particles.data() + offset, cur_chunk * sizeof(MPMParticle3D), cudaMemcpyHostToDevice);
        int blocks = (static_cast<int>(cur_chunk) + threads - 1) / threads;
        kernel_pack_aos_to_soa<<<blocks, threads>>>(d_temp_aos_particles, d_soa, static_cast<int>(cur_chunk), static_cast<int>(offset), d_aux_staging, aux_count);
    }
    cudaDeviceSynchronize();
    if (d_aux_staging) cudaFree(d_aux_staging);
    if (d_temp_aos_particles) {
        cudaFree(d_temp_aos_particles);
        d_temp_aos_particles = nullptr;
        m_allocated_temp_aos_particles = 0;
    }
    m_num_active_particles = count;
}

int MPMSolver3DCUDA::compactTerminatedParticlesDevice() {
    size_t current_count = (m_num_active_particles > 0) ? m_num_active_particles : m_host_particles.size();
    if (current_count == 0 || !d_soa_buffer) {
        m_num_active_particles = 0;
        return 0;
    }

    allocateDeviceMemory();

    cudaMemsetAsync(d_active_count, 0, sizeof(int));
    int threads = 256;
    int blocks = (static_cast<int>(current_count) + threads - 1) / threads;
    kernel_count_active_particles<<<blocks, threads, threads * sizeof(int)>>>(
        d_soa, static_cast<int>(current_count), d_active_count);

    int active_target = 0;
    cudaMemcpy(&active_target, d_active_count, sizeof(int), cudaMemcpyDeviceToHost);

    if (active_target >= static_cast<int>(current_count)) {
        m_num_active_particles = active_target;
        return active_target;
    }

    if (active_target == 0) {
        m_num_active_particles = 0;
        m_host_particles.clear();
        m_host_aux_states.clear();
        return 0;
    }

    int* d_comp_tmp = nullptr;
    CUDA_CHECK_ALLOC(cudaMalloc(&d_comp_tmp, current_count * 2ULL * sizeof(int)),
                     "Allocating transient d_compaction_indices");

    cudaMemsetAsync(d_compaction_counters, 0, 2 * sizeof(int));
    int* d_holes = d_comp_tmp;
    int* d_sources = d_comp_tmp + current_count;

    kernel_gather_holes_and_sources<<<blocks, threads>>>(
        d_soa, static_cast<int>(current_count), active_target,
        d_holes, d_sources, d_compaction_counters);

    int counters[2] = {0, 0};
    cudaMemcpy(counters, d_compaction_counters, 2 * sizeof(int), cudaMemcpyDeviceToHost);

    int num_moves = std::min(counters[0], counters[1]);
    if (num_moves > 0) {
        int move_blocks = (num_moves + threads - 1) / threads;
        kernel_compact_particles<<<move_blocks, threads>>>(d_soa, d_holes, d_sources, num_moves);
        cudaDeviceSynchronize();
    }
    cudaFree(d_comp_tmp);

    m_num_active_particles = active_target;
    return active_target;
}

void MPMSolver3DCUDA::downloadSoA2AoS() {
    if (m_device_dirty) syncToDevice();
    size_t count = (m_num_active_particles > 0) ? m_num_active_particles : m_host_particles.size();
    if (count == 0 || !d_soa_buffer) return;

    if (!d_tl_particles) {
        compactTerminatedParticlesDevice();
    }
    count = (m_num_active_particles > 0) ? m_num_active_particles : m_host_particles.size();
    if (count == 0) {
        m_host_particles.clear();
        m_host_aux_states.clear();
        return;
    }

    MPMParticleAux3D* d_aux_staging = nullptr;
    int aux_count = 0;
    if (m_soa_has_F_total || m_soa_has_hill_axes) {
        aux_count = static_cast<int>(count);
        CUDA_CHECK_ALLOC(cudaMalloc(&d_aux_staging, count * sizeof(MPMParticleAux3D)),
                         "Allocating d_aux_staging for download");
        m_host_aux_states.resize(count);
    } else {
        m_host_aux_states.clear();
    }

    // Resize host buffer BEFORE chunked download so released host mirrors materialize cleanly
    m_host_particles.resize(count);

    // Bound staging buffer to 65536 particles (~14 MB max) to prevent unbounded GPU memory allocations
    constexpr size_t MAX_AOS_CHUNK_SIZE = 65536;
    size_t chunk_capacity = std::min(count, MAX_AOS_CHUNK_SIZE);

    if (!d_temp_aos_particles || m_allocated_temp_aos_particles < chunk_capacity) {
        if (d_temp_aos_particles) cudaFree(d_temp_aos_particles);
        CUDA_CHECK_ALLOC(cudaMalloc(&d_temp_aos_particles, chunk_capacity * sizeof(MPMParticle3D)), "Allocating d_temp_aos_particles for download");
        m_allocated_temp_aos_particles = chunk_capacity;
    }

    int threads = 256;
    for (size_t offset = 0; offset < count; offset += chunk_capacity) {
        size_t cur_chunk = std::min(chunk_capacity, count - offset);
        int blocks = (static_cast<int>(cur_chunk) + threads - 1) / threads;
        kernel_unpack_soa_to_aos<<<blocks, threads>>>(d_temp_aos_particles, d_soa, static_cast<int>(cur_chunk), static_cast<int>(offset), d_aux_staging, aux_count);
        cudaDeviceSynchronize();
        cudaMemcpy(m_host_particles.data() + offset, d_temp_aos_particles, cur_chunk * sizeof(MPMParticle3D), cudaMemcpyDeviceToHost);
    }
    if (d_aux_staging) {
        cudaMemcpy(m_host_aux_states.data(), d_aux_staging, count * sizeof(MPMParticleAux3D), cudaMemcpyDeviceToHost);
        cudaFree(d_aux_staging);
    }
    if (d_temp_aos_particles) {
        cudaFree(d_temp_aos_particles);
        d_temp_aos_particles = nullptr;
        m_allocated_temp_aos_particles = 0;
    }
}

void MPMSolver3DCUDA::releaseHostParticleMirror() {
    if (m_host_particles.capacity() > 0) {
        std::vector<MPMParticle3D>().swap(m_host_particles);
    }
    if (m_host_aux_states.capacity() > 0) {
        std::vector<MPMParticleAux3D>().swap(m_host_aux_states);
    }
#ifdef __linux__
    malloc_trim(0);
#endif
}

void MPMSolver3DCUDA::allocateDeviceMemory() {
    size_t num_particles = std::max(m_host_particles.size(), m_num_active_particles);
    size_t num_materials = m_material_tables.size();

    size_t num_grid_nodes = 0;
    if (m_sparse_grid_mode && m_nx > 0 && m_ny > 0 && m_nz > 0) {
        m_ntx = (m_nx + MPMGridView3D::TILE_DIM - 1) >> MPMGridView3D::TILE_SHIFT;
        m_nty = (m_ny + MPMGridView3D::TILE_DIM - 1) >> MPMGridView3D::TILE_SHIFT;
        m_ntz = (m_nz + MPMGridView3D::TILE_DIM - 1) >> MPMGridView3D::TILE_SHIFT;
        size_t total_tiles = static_cast<size_t>(m_ntx) * m_nty * m_ntz;
        if (!d_num_active_tiles) {
            CUDA_CHECK_ALLOC(cudaMalloc(&d_num_active_tiles, sizeof(int)), "Allocating d_num_active_tiles");
            cudaMemset(d_num_active_tiles, 0, sizeof(int));
        }
        if (m_tile_capacity == 0 || m_num_active_tiles == 0) {
            size_t est_tiles = std::max<size_t>(64, (num_particles / (static_cast<size_t>(MPMGridView3D::TILE_NODES) * 4ULL)) + 64);
            m_tile_capacity = std::max(m_tile_capacity, std::min(total_tiles, est_tiles));
        }
        if (total_tiles <= MPMGridView3D::DIRECT_TILE_LIMIT) {
            if (d_tile_hash_keys) { cudaFree(d_tile_hash_keys); d_tile_hash_keys = nullptr; }
            if (d_tile_hash_vals) { cudaFree(d_tile_hash_vals); d_tile_hash_vals = nullptr; }
            m_allocated_tile_hash_cap = 0;
            m_tile_hash_mask = 0u;
            m_host_tile_hash_keys.clear();
            m_host_tile_hash_vals.clear();
            if (total_tiles > m_allocated_tile_table || !d_tile_table) {
                if (d_tile_table) { cudaFree(d_tile_table); d_tile_table = nullptr; }
                CUDA_CHECK_ALLOC(cudaMalloc(&d_tile_table, total_tiles * sizeof(int)),
                                 "Allocating d_tile_table (" + std::to_string(total_tiles) + " ints)");
                cudaMemset(d_tile_table, 0xFF, total_tiles * sizeof(int));
                m_allocated_tile_table = total_tiles;
                m_host_tile_table.assign(total_tiles, -1);
                m_num_active_tiles = 0;
            }
        } else {
            if (d_tile_table) { cudaFree(d_tile_table); d_tile_table = nullptr; }
            m_allocated_tile_table = 0;
            m_host_tile_table.clear();
            m_host_tile_table.shrink_to_fit();
            size_t want_hash_cap = 1024ULL;
            size_t target_entries = std::max<size_t>(256ULL, m_tile_capacity * 4ULL);
            while (want_hash_cap < target_entries) want_hash_cap <<= 1ULL;
            if (want_hash_cap > m_allocated_tile_hash_cap || !d_tile_hash_keys || !d_tile_hash_vals) {
                if (d_tile_hash_keys) { cudaFree(d_tile_hash_keys); d_tile_hash_keys = nullptr; }
                if (d_tile_hash_vals) { cudaFree(d_tile_hash_vals); d_tile_hash_vals = nullptr; }
                CUDA_CHECK_ALLOC(cudaMalloc(&d_tile_hash_keys, want_hash_cap * sizeof(uint64_t)),
                                 "Allocating d_tile_hash_keys (" + std::to_string(want_hash_cap) + " entries)");
                CUDA_CHECK_ALLOC(cudaMalloc(&d_tile_hash_vals, want_hash_cap * sizeof(int)),
                                 "Allocating d_tile_hash_vals (" + std::to_string(want_hash_cap) + " entries)");
                cudaMemset(d_tile_hash_keys, 0xFF, want_hash_cap * sizeof(uint64_t));
                cudaMemset(d_tile_hash_vals, 0xFF, want_hash_cap * sizeof(int));
                m_allocated_tile_hash_cap = want_hash_cap;
                m_tile_hash_mask = static_cast<uint32_t>(want_hash_cap - 1ULL);
                m_num_active_tiles = 0;
            }
        }
        if (m_tile_capacity > m_allocated_active_tiles || !d_active_tiles) {
            if (d_active_tiles) { cudaFree(d_active_tiles); d_active_tiles = nullptr; }
            CUDA_CHECK_ALLOC(cudaMalloc(&d_active_tiles, m_tile_capacity * sizeof(int)),
                             "Allocating d_active_tiles (" + std::to_string(m_tile_capacity) + " ints)");
            m_allocated_active_tiles = m_tile_capacity;
        }
        num_grid_nodes = m_tile_capacity * static_cast<size_t>(MPMGridView3D::TILE_NODES);
    } else {
        num_grid_nodes = static_cast<size_t>(m_nx) * m_ny * m_nz;
    }

    if (num_grid_nodes > m_allocated_grid_nodes) {
        // Free-Before-Reallocate to avoid double-allocation VRAM spike
        if (d_grid) { cudaFree(d_grid); d_grid = nullptr; }
        m_allocated_grid_nodes = 0;

        size_t req_bytes = num_grid_nodes * sizeof(MPMGridNode3D);
        size_t free_vram = 0, total_vram = 0;
        if (cudaMemGetInfo(&free_vram, &total_vram) == cudaSuccess) {
            constexpr size_t kHeadroomBytes = 512ULL * 1024ULL * 1024ULL;
            if (req_bytes + kHeadroomBytes > free_vram) {
                throw std::runtime_error(
                    "[MPMSolver3DCUDA] VRAM budget guard: allocating " +
                    std::to_string(req_bytes / (1024 * 1024)) + " MiB for MPM grid pool (" +
                    std::to_string(num_grid_nodes) + " nodes) would exceed safe VRAM limit (" +
                    std::to_string(free_vram / (1024 * 1024)) + " MiB free of " +
                    std::to_string(total_vram / (1024 * 1024)) + " MiB total, 512 MiB headroom required).");
            }
        }
        CUDA_CHECK_ALLOC(cudaMalloc(&d_grid, num_grid_nodes * sizeof(MPMGridNode3D)), "Allocating d_grid (" + std::to_string(num_grid_nodes) + " nodes)");
        cudaMemset(d_grid, 0, num_grid_nodes * sizeof(MPMGridNode3D));
        m_allocated_grid_nodes = num_grid_nodes;
    }

    const uint32_t want_soa_mask = computeSoAChannelMask();
    if (num_particles > m_allocated_particles ||
        (num_particles > 0 && want_soa_mask != m_soa_channel_mask)) {
        const size_t target_cap = std::max(num_particles, m_allocated_particles);
        allocateSoABuffer(target_cap);
        m_allocated_particles = target_cap;
    }

    if (!d_compaction_counters) {
        CUDA_CHECK_ALLOC(cudaMalloc(&d_compaction_counters, 2 * sizeof(int)), "Allocating d_compaction_counters");
    }
    if (!d_active_count) {
        CUDA_CHECK_ALLOC(cudaMalloc(&d_active_count, sizeof(int)), "Allocating d_active_count");
    }
    if (!d_boundary_flags) {
        CUDA_CHECK_ALLOC(cudaMalloc(&d_boundary_flags, 2 * sizeof(int)), "Allocating d_boundary_flags");
        cudaMemset(d_boundary_flags, 0, 2 * sizeof(int));
    }

    if (num_materials > m_allocated_material_tables) {
        if (d_material_tables) cudaFree(d_material_tables);
        CUDA_CHECK_ALLOC(cudaMalloc(&d_material_tables, num_materials * sizeof(MaterialTable3D)), "Allocating d_material_tables");
        m_allocated_material_tables = num_materials;
    }

    if (m_contact_method == MPMContactMethod::MultiVelocityBardenhagen) {
        allocateMatGridBuffers(m_allocated_grid_nodes, m_num_materials);
    }

    if (!d_max_v_buf) {
        CUDA_CHECK_ALLOC(cudaMalloc(&d_max_v_buf, sizeof(float)), "Allocating d_max_v_buf");
    }
    if (!d_max_v_pinned) {
        CUDA_CHECK_ALLOC(cudaHostAlloc(&d_max_v_pinned, 2 * sizeof(int), cudaHostAllocPortable), "Allocating d_max_v_pinned");
        d_max_v_pinned[0] = 0;
        d_max_v_pinned[1] = 0;
    }
    if (!d_det_vel_buffer) {
        CUDA_CHECK_ALLOC(cudaMalloc(&d_det_vel_buffer, 4 * sizeof(float)), "Allocating d_det_vel_buffer");
    }
}

void MPMSolver3DCUDA::activateSparseTilesDevice(int num_particles, bool preserve_existing_tiles) {
    if (!m_sparse_grid_mode || num_particles <= 0 || m_nx <= 0 || m_ny <= 0 || m_nz <= 0) return;
    const size_t total_tiles = static_cast<size_t>(m_ntx) * m_nty * m_ntz;
    const bool use_hash = (total_tiles > MPMGridView3D::DIRECT_TILE_LIMIT);
    if ((!use_hash && !d_tile_table) || (use_hash && (!d_tile_hash_keys || !d_tile_hash_vals)) ||
        !d_active_tiles || !d_num_active_tiles) {
        allocateDeviceMemory();
    }

    const int threads = 256;
    const int blocks_p = (num_particles + threads - 1) / threads;
    bool needs_extended_stencil = (m_transfer_scheme == MPMTransferScheme::RadialMLS ||
                                   m_transfer_scheme == MPMTransferScheme::CubicBSpline);
    if (!needs_extended_stencil) {
        for (const auto& mt : m_material_tables) {
            if (mt.transfer_scheme == static_cast<int>(MPMTransferScheme::RadialMLS) ||
                mt.transfer_scheme == static_cast<int>(MPMTransferScheme::CubicBSpline)) {
                needs_extended_stencil = true;
                break;
            }
        }
    }
    const int stencil_pad = needs_extended_stencil ? 3 : 2;

    if (!preserve_existing_tiles) {
        if (!use_hash) {
            if (m_num_active_tiles > 0 && static_cast<size_t>(m_num_active_tiles) <= m_tile_capacity) {
                int blocks_t = (m_num_active_tiles + threads - 1) / threads;
                kernel_reset_active_tiles_3d<<<blocks_t, threads>>>(d_tile_table, d_active_tiles, m_num_active_tiles);
            } else {
                cudaMemsetAsync(d_tile_table, 0xFF, total_tiles * sizeof(int));
            }
        } else {
            cudaMemsetAsync(d_tile_hash_keys, 0xFF, m_allocated_tile_hash_cap * sizeof(uint64_t));
            cudaMemsetAsync(d_tile_hash_vals, 0xFF, m_allocated_tile_hash_cap * sizeof(int));
        }
        cudaMemsetAsync(d_num_active_tiles, 0, sizeof(int));
        m_num_active_tiles = 0;
    }

    for (;;) {
        if (!use_hash) {
            kernel_activate_sparse_tiles_3d<<<blocks_p, threads>>>(
                d_soa, num_particles, m_nx, m_ny, m_nz,
                m_dx, m_dy, m_dz, m_xmin, m_ymin, m_zmin,
                stencil_pad, d_tile_table, m_ntx, m_nty, m_ntz,
                d_active_tiles, d_num_active_tiles, static_cast<int>(m_tile_capacity));
        } else {
            kernel_activate_sparse_tiles_hash_mark_3d<<<blocks_p, threads>>>(
                d_soa, num_particles,
                m_dx, m_dy, m_dz, m_xmin, m_ymin, m_zmin,
                stencil_pad, m_ntx, m_nty, m_ntz,
                d_tile_hash_keys, m_tile_hash_mask);
            const uint32_t hash_cap_u32 = static_cast<uint32_t>(m_allocated_tile_hash_cap);
            const int blocks_h = static_cast<int>((hash_cap_u32 + threads - 1) / threads);
            kernel_activate_sparse_tiles_hash_assign_3d<<<blocks_h, threads>>>(
                d_tile_hash_keys, d_tile_hash_vals, hash_cap_u32,
                d_active_tiles, d_num_active_tiles, static_cast<int>(m_tile_capacity));
        }

        int needed_tiles = 0;
        cudaMemcpy(&needed_tiles, d_num_active_tiles, sizeof(int), cudaMemcpyDeviceToHost);
        if (needed_tiles < 0) {
            throw std::runtime_error("[MPMSolver3DCUDA] Sparse tile counter overflow");
        }
        if (static_cast<size_t>(needed_tiles) <= m_tile_capacity &&
            (!use_hash || static_cast<size_t>(needed_tiles) * 2ULL <= m_allocated_tile_hash_cap)) {
            m_num_active_tiles = needed_tiles;
            break;
        }

        // Grow sparse tile pool (and hash directory if needed) using Free-Before-Reallocate + live cudaMemGetInfo
        size_t needed_sz = static_cast<size_t>(needed_tiles);
        size_t new_cap = std::max(needed_sz + std::max<size_t>(64, needed_sz / 5), m_tile_capacity + std::max<size_t>(64, m_tile_capacity / 5));
        new_cap = std::max(std::min(new_cap, total_tiles), needed_sz);

        const size_t prev_dfgs_bytes = hasAnyCrackSplittingEnabled()
            ? (m_allocated_dfgs_nodes * sizeof(DFGSNode3D) + m_allocated_dfgs_tile_map * sizeof(int))
            : 0ULL;
        const size_t reserved_dfgs_bytes = prev_dfgs_bytes + (prev_dfgs_bytes / 10ULL);

        if (d_grid) { cudaFree(d_grid); d_grid = nullptr; }
        if (d_active_nodes) { cudaFree(d_active_nodes); d_active_nodes = nullptr; m_allocated_active_nodes = 0; }
        if (d_active_tiles) { cudaFree(d_active_tiles); d_active_tiles = nullptr; m_allocated_active_tiles = 0; }
        if (d_plastic_strain_tmp) { cudaFree(d_plastic_strain_tmp); d_plastic_strain_tmp = nullptr; m_allocated_ep_tmp = 0; }
        if (d_dfgs_tile_map) { cudaFree(d_dfgs_tile_map); d_dfgs_tile_map = nullptr; m_allocated_dfgs_tile_map = 0; }
        if (d_dfgs_grid) { cudaFree(d_dfgs_grid); d_dfgs_grid = nullptr; m_allocated_dfgs_nodes = 0; m_dfgs_tile_capacity = 0; m_num_dfgs_tiles = 0; }
        if (d_f_ext_fsi) { cudaFree(d_f_ext_fsi); d_f_ext_fsi = nullptr; m_allocated_f_ext_fsi = 0; m_fsi_forces_active = false; }
        if (m_contact_method == MPMContactMethod::MultiVelocityBardenhagen) {
            if (d_mat_tag) { cudaFree(d_mat_tag); d_mat_tag = nullptr; m_allocated_mat_tag_bytes = 0; }
            if (!m_mat_grid_compact_layout && d_mat_grid_buffer) {
                cudaFree(d_mat_grid_buffer);
                d_mat_grid_buffer = nullptr;
                m_allocated_mat_grid_bytes = 0;
            }
        }

        bool needs_ep_tmp = m_smooth_plastic_strain;
        if (!needs_ep_tmp) {
            for (const auto& mt : m_material_tables) {
                if (mt.smooth_plastic_strain > 0) { needs_ep_tmp = true; break; }
            }
        }
        const size_t bytes_per_node = sizeof(MPMGridNode3D) + sizeof(uint64_t) +
            (needs_ep_tmp ? sizeof(float) : 0) +
            ((m_contact_method == MPMContactMethod::MultiVelocityBardenhagen) ? sizeof(int) : 0);
        const size_t bytes_per_tile = static_cast<size_t>(MPMGridView3D::TILE_NODES) * bytes_per_node + sizeof(int);
        size_t free_vram = 0, total_vram = 0;
        if (cudaMemGetInfo(&free_vram, &total_vram) == cudaSuccess) {
            constexpr size_t kPreferredHeadroomBytes = 256ULL * 1024ULL * 1024ULL;
            constexpr size_t kMinHeadroomBytes = 96ULL * 1024ULL * 1024ULL;
            const size_t avail_after_dfgs = (free_vram > reserved_dfgs_bytes) ? (free_vram - reserved_dfgs_bytes) : 0ULL;
            size_t req_bytes = new_cap * bytes_per_tile;
            if (req_bytes + kPreferredHeadroomBytes > avail_after_dfgs) {
                size_t usable_vram = (avail_after_dfgs > kPreferredHeadroomBytes)
                    ? (avail_after_dfgs - kPreferredHeadroomBytes)
                    : ((avail_after_dfgs > kMinHeadroomBytes) ? (avail_after_dfgs - kMinHeadroomBytes) : 0);
                size_t max_affordable_tiles = usable_vram / bytes_per_tile;
                size_t min_viable_tiles = std::min(total_tiles, needed_sz + std::max<size_t>(256, needed_sz / 20));
                if (max_affordable_tiles >= needed_sz) {
                    new_cap = std::max(min_viable_tiles, std::min(new_cap, max_affordable_tiles));
                    new_cap = std::min(new_cap, max_affordable_tiles);
                } else {
                    throw std::runtime_error(
                        "[MPMSolver3DCUDA] VRAM budget guard: growing sparse 4x4x4 tile pool to " +
                        std::to_string(needed_sz) + " required tiles (" +
                        std::to_string((needed_sz * bytes_per_tile) / (1024 * 1024)) +
                        " MiB, reserving " + std::to_string(reserved_dfgs_bytes / (1024 * 1024)) +
                        " MiB DFGS) exceeds available VRAM (" + std::to_string(free_vram / (1024 * 1024)) +
                        " MiB free of " + std::to_string(total_vram / (1024 * 1024)) + " MiB total).");
                }
            }
        }

        size_t new_nodes = new_cap * static_cast<size_t>(MPMGridView3D::TILE_NODES);
        std::cerr << "[MPM3D-CUDA] Growing sparse 4x4x4 tile pool: "
                  << m_tile_capacity << " -> " << new_cap << " tiles ("
                  << needed_tiles << " active tiles, "
                  << (new_nodes * sizeof(MPMGridNode3D)) / (1024.0 * 1024.0)
                  << " MiB d_grid)" << std::endl;

        m_tile_capacity = new_cap;
        m_allocated_grid_nodes = new_nodes;
        CUDA_CHECK_ALLOC(cudaMalloc(&d_grid, new_nodes * sizeof(MPMGridNode3D)), "Reallocating sparse d_grid");
        CUDA_CHECK_ALLOC(cudaMalloc(&d_active_tiles, new_cap * sizeof(int)), "Reallocating d_active_tiles");
        m_allocated_active_tiles = new_cap;
        cudaMemset(d_grid, 0, new_nodes * sizeof(MPMGridNode3D));
        allocateActiveNodeBuffers();
        if (m_contact_method == MPMContactMethod::MultiVelocityBardenhagen) {
            allocateMatGridBuffers(m_allocated_grid_nodes, m_num_materials);
        }

        if (!use_hash) {
            cudaMemset(d_tile_table, 0xFF, total_tiles * sizeof(int));
        } else {
            size_t want_hash_cap = m_allocated_tile_hash_cap;
            const size_t target_entries = std::max<size_t>(1024ULL, new_cap * 4ULL);
            while (want_hash_cap < target_entries) want_hash_cap <<= 1ULL;
            if (want_hash_cap > m_allocated_tile_hash_cap) {
                if (d_tile_hash_keys) { cudaFree(d_tile_hash_keys); d_tile_hash_keys = nullptr; }
                if (d_tile_hash_vals) { cudaFree(d_tile_hash_vals); d_tile_hash_vals = nullptr; }
                CUDA_CHECK_ALLOC(cudaMalloc(&d_tile_hash_keys, want_hash_cap * sizeof(uint64_t)), "Growing d_tile_hash_keys");
                CUDA_CHECK_ALLOC(cudaMalloc(&d_tile_hash_vals, want_hash_cap * sizeof(int)), "Growing d_tile_hash_vals");
                m_allocated_tile_hash_cap = want_hash_cap;
                m_tile_hash_mask = static_cast<uint32_t>(want_hash_cap - 1ULL);
            }
            cudaMemset(d_tile_hash_keys, 0xFF, m_allocated_tile_hash_cap * sizeof(uint64_t));
            cudaMemset(d_tile_hash_vals, 0xFF, m_allocated_tile_hash_cap * sizeof(int));
        }
        cudaMemset(d_num_active_tiles, 0, sizeof(int));
        m_num_active_tiles = 0;
    }
}

void MPMSolver3DCUDA::uploadMaterialTableToDevice() {
    if (m_material_tables.empty()) return;
    for (auto& mat : m_material_tables) {
        if (mat.smooth_plastic_strain < 0) {
            mat.smooth_plastic_strain = m_smooth_plastic_strain ? 1 : 0;
        }
        mat.synchronizePillars();
    }
    allocateDeviceMemory();
    cudaMemcpy(d_material_tables, m_material_tables.data(), m_material_tables.size() * sizeof(MaterialTable3D), cudaMemcpyHostToDevice);
}

MPMSolver3DCUDA::MPMVRAMBreakdown MPMSolver3DCUDA::getVRAMBreakdown() const {
    MPMVRAMBreakdown b{};
    b.active_particles = getParticleCount();
    b.soa_bytes = m_allocated_soa_bytes;
    b.grid_bytes = m_allocated_grid_nodes * sizeof(MPMGridNode3D)
                 + m_allocated_tile_table * sizeof(int)
                 + m_allocated_tile_hash_cap * (sizeof(uint64_t) + sizeof(int))
                 + m_allocated_active_tiles * sizeof(int)
                 + m_allocated_ep_tmp * sizeof(float);
    b.dfgs_bytes = m_allocated_dfgs_nodes * sizeof(DFGSNode3D)
                 + m_allocated_dfgs_tile_map * sizeof(int)
                 + (d_dfgs_any_split ? 14ULL * sizeof(int) : 0ULL)
                 + (d_num_dfgs_tiles ? sizeof(int) : 0ULL);
    b.mat_grid_bytes = m_allocated_mat_grid_bytes + m_allocated_mat_tag_bytes;
    b.active_nodes_bytes = m_allocated_active_nodes * sizeof(uint64_t);
    b.tl_bytes = m_allocated_tl_bodies * sizeof(TLMPMBodyInfo3D)
               + m_allocated_tl_ref_nodes * sizeof(TLMPMRefNode3D)
               + (d_tl_dfgs ? m_allocated_tl_ref_nodes * sizeof(TLMPMDFGSNode3D) : 0ULL)
               + m_allocated_tl_particles * sizeof(TLMPMParticleState3D)
               + m_allocated_tl_spatial_nodes * 8ULL * sizeof(float)
               + m_allocated_mat_tl_entries * 8ULL * sizeof(float);
    b.other_bytes = m_allocated_material_tables * sizeof(MaterialTable3D)
                  + m_allocated_compaction_indices * sizeof(int)
                  + m_allocated_f_ext_fsi * sizeof(float)
                  + m_allocated_zonal_ghost_p * sizeof(float)
                  + m_allocated_temp_aos_particles * sizeof(MPMParticle3D)
                  + m_allocated_slice_buf
                  + m_allocated_telemetry_particle_bytes
                  + (d_dem_cell_head ? DEM_HASH_TABLE_SIZE * sizeof(int) : 0ULL)
                  + m_allocated_dem_particles * sizeof(int)
                  + (d_telemetry_particle_count ? sizeof(int) : 0ULL)
                  + (d_num_active_tiles ? sizeof(int) : 0ULL)
                  + (d_mat_slot_counters ? 2ULL * sizeof(int) : 0ULL)
                  + (d_compaction_counters ? 2ULL * sizeof(int) : 0ULL)
                  + (d_active_count ? sizeof(int) : 0ULL)
                  + (d_boundary_flags ? 2ULL * sizeof(int) : 0ULL)
                  + (d_max_v_buf ? sizeof(float) : 0ULL)
                  + (d_num_active_nodes ? sizeof(int) : 0ULL);
    b.total_bytes = b.soa_bytes + b.grid_bytes + b.dfgs_bytes + b.mat_grid_bytes
                  + b.active_nodes_bytes + b.tl_bytes + b.other_bytes;
    b.active_tiles = static_cast<size_t>(std::max(0, m_num_active_tiles));
    b.dfgs_tiles = static_cast<size_t>(std::max(0, m_num_dfgs_tiles));
    return b;
}

size_t MPMSolver3DCUDA::getAllocatedVRAM() const {
    return getVRAMBreakdown().total_bytes;
}

void MPMSolver3DCUDA::allocateActiveNodeBuffers() {
    size_t num_grid_nodes = (m_allocated_grid_nodes > 0)
        ? m_allocated_grid_nodes
        : (m_sparse_grid_mode ? std::max<size_t>(64, m_tile_capacity) * static_cast<size_t>(MPMGridView3D::TILE_NODES) : static_cast<size_t>(m_nx) * m_ny * m_nz);

    if (num_grid_nodes > m_allocated_active_nodes) {
        if (d_active_nodes) cudaFree(d_active_nodes);
        if (d_num_active_nodes) cudaFree(d_num_active_nodes);
        CUDA_CHECK_ALLOC(cudaMalloc(&d_active_nodes, num_grid_nodes * sizeof(uint64_t)), "Allocating d_active_nodes");
        CUDA_CHECK_ALLOC(cudaMalloc(&d_num_active_nodes, sizeof(int)), "Allocating d_num_active_nodes");
        cudaMemset(d_num_active_nodes, 0, sizeof(int));
        m_allocated_active_nodes = num_grid_nodes;
        m_num_active_nodes = 0;
    }
}

void MPMSolver3DCUDA::freeActiveNodeBuffers() {
    if (d_active_nodes) { cudaFree(d_active_nodes); d_active_nodes = nullptr; }
    if (d_num_active_nodes) { cudaFree(d_num_active_nodes); d_num_active_nodes = nullptr; }
    if (d_plastic_strain_tmp) { cudaFree(d_plastic_strain_tmp); d_plastic_strain_tmp = nullptr; }
    m_allocated_active_nodes = 0;
    m_allocated_ep_tmp = 0;
    m_num_active_nodes = 0;
    freeDFGSBuffers();
    freeTLMPMBuffers();
}

static constexpr int kDfgsBoxInit[14] = {
    0x7fffffff, -1, 0x7fffffff, -1, 0x7fffffff, -1,
    0,
    0x7fffffff, -1, 0x7fffffff, -1, 0x7fffffff, -1,
    0
};

__global__ void kernel_mark_dfgs_tiles_3d(
    MPMParticle3DSoA soa, int num_particles,
    float dx, float dy, float dz,
    float xmin, float ymin, float zmin,
    int stencil_pad, int ntx, int nty, int ntz,
    const MaterialTable3D* d_mat_tables,
    bool global_dfgs_enable,
    MPMGridView3D gv,
    int* d_dfgs_tile_map, int* d_num_dfgs_tiles, int num_active_tiles)
{
    int p_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (p_idx >= num_particles || (soa.state && soa.state[p_idx] == 2) || soa.m[p_idx] <= 0.0f) return;

    // Exact match to dfgs_scatter_damage(): particles with damage <= 0.05 never scatter damage
    // and cannot trigger or influence crack-plane splitting. Skipping undamaged tiles saves
    // 100% of DFGS VRAM prior to fracture and keeps expanded fragment DFGS strictly localized.
    if (!soa.damage || soa.damage[p_idx] <= 0.05f) return;

    int obj_id = soa.object_id[p_idx];
    const MaterialTable3D& mat = d_mat_tables[obj_id];
    const bool is_fluid_water = (mat.material_model == MPMMaterialModel::TaitWater);
    const bool is_energetic = (mat.material_model == MPMMaterialModel::JWLProgrammedBurn ||
                               mat.material_model == MPMMaterialModel::CRESTReactiveBurn ||
                               mat.material_model == MPMMaterialModel::LeeTarverIgnitionGrowth);
    const bool is_solid_mat = !is_fluid_water && !is_energetic && (mat.material_model != MPMMaterialModel::DruckerPragerSoil);
    const bool p_dfgs_enabled = is_solid_mat &&
        ((mat.enable_crack_splitting >= 0) ? (mat.enable_crack_splitting != 0) : global_dfgs_enable);
    if (!p_dfgs_enabled) return;

    float px = soa.x[0][p_idx] - xmin;
    float py = soa.x[1][p_idx] - ymin;
    float pz = soa.x[2][p_idx] - zmin;
    int base_i = static_cast<int>(floorf(px / dx));
    int base_j = static_cast<int>(floorf(py / dy));
    int base_k = static_cast<int>(floorf(pz / dz));

    // Include +1 cell halo around the P2G stencil so the 26-neighbor Sobel damage gradient
    // and 3x3 structure tensor have full 1-ring neighbor coverage across tile boundaries.
    const int pad = stencil_pad + 1;
    int tx0 = max(0, (base_i - pad) >> MPMGridView3D::TILE_SHIFT);
    int tx1 = min(ntx - 1, (base_i + pad) >> MPMGridView3D::TILE_SHIFT);
    int ty0 = max(0, (base_j - pad) >> MPMGridView3D::TILE_SHIFT);
    int ty1 = min(nty - 1, (base_j + pad) >> MPMGridView3D::TILE_SHIFT);
    int tz0 = max(0, (base_k - pad) >> MPMGridView3D::TILE_SHIFT);
    int tz1 = min(ntz - 1, (base_k + pad) >> MPMGridView3D::TILE_SHIFT);

    for (int tx = tx0; tx <= tx1; ++tx) {
        for (int ty = ty0; ty <= ty1; ++ty) {
            for (int tz = tz0; tz <= tz1; ++tz) {
                long long gslot = gv.slotIndex(tx << MPMGridView3D::TILE_SHIFT,
                                               ty << MPMGridView3D::TILE_SHIFT,
                                               tz << MPMGridView3D::TILE_SHIFT);
                if (gslot < 0) continue;
                int tile_id = static_cast<int>(gslot >> MPMGridView3D::TILE_NODE_SHIFT);
                if (tile_id < 0 || tile_id >= num_active_tiles) continue;
                if (d_dfgs_tile_map[tile_id] == -1) {
                    if (atomicCAS(&d_dfgs_tile_map[tile_id], -1, -2) == -1) {
                        int dfgs_slot = atomicAdd(d_num_dfgs_tiles, 1);
                        d_dfgs_tile_map[tile_id] = dfgs_slot;
                    }
                }
            }
        }
    }
}

void MPMSolver3DCUDA::activateDFGSTilesDevice(int num_particles) {
    if (!m_sparse_grid_mode || !hasAnyCrackSplittingEnabled() || num_particles <= 0 || m_num_active_tiles <= 0) {
        m_num_dfgs_tiles = 0;
        return;
    }
    if (!d_dfgs_any_split) {
        CUDA_CHECK_ALLOC(cudaMalloc(&d_dfgs_any_split, 14 * sizeof(int)), "Allocating d_dfgs_any_split");
        cudaMemcpyAsync(d_dfgs_any_split, kDfgsBoxInit, 14 * sizeof(int), cudaMemcpyHostToDevice);
    }
    if (!d_num_dfgs_tiles) {
        CUDA_CHECK_ALLOC(cudaMalloc(&d_num_dfgs_tiles, sizeof(int)), "Allocating d_num_dfgs_tiles");
    }
    if (!d_dfgs_tile_map || m_allocated_dfgs_tile_map < m_tile_capacity) {
        if (d_dfgs_tile_map) { cudaFree(d_dfgs_tile_map); d_dfgs_tile_map = nullptr; m_allocated_dfgs_tile_map = 0; }
        CUDA_CHECK_ALLOC(cudaMalloc(&d_dfgs_tile_map, m_tile_capacity * sizeof(int)), "Allocating d_dfgs_tile_map");
        m_allocated_dfgs_tile_map = m_tile_capacity;
    }

    cudaMemsetAsync(d_dfgs_tile_map, 0xFF, static_cast<size_t>(m_num_active_tiles) * sizeof(int));
    cudaMemsetAsync(d_num_dfgs_tiles, 0, sizeof(int));

    bool needs_extended_stencil = (m_transfer_scheme == MPMTransferScheme::RadialMLS ||
                                   m_transfer_scheme == MPMTransferScheme::CubicBSpline);
    if (!needs_extended_stencil) {
        for (const auto& mt : m_material_tables) {
            if (mt.transfer_scheme == static_cast<int>(MPMTransferScheme::RadialMLS) ||
                mt.transfer_scheme == static_cast<int>(MPMTransferScheme::CubicBSpline)) {
                needs_extended_stencil = true;
                break;
            }
        }
    }
    const int stencil_pad = needs_extended_stencil ? 3 : 2;
    const int threads = 256;
    const int blocks_p = (num_particles + threads - 1) / threads;
    const MPMGridView3D gv = getDeviceGridView();

    kernel_mark_dfgs_tiles_3d<<<blocks_p, threads>>>(
        d_soa, num_particles,
        m_dx, m_dy, m_dz, m_xmin, m_ymin, m_zmin,
        stencil_pad, m_ntx, m_nty, m_ntz,
        d_material_tables, m_enable_crack_splitting,
        gv, d_dfgs_tile_map, d_num_dfgs_tiles, m_num_active_tiles);

    int needed_dfgs_tiles = 0;
    cudaMemcpy(&needed_dfgs_tiles, d_num_dfgs_tiles, sizeof(int), cudaMemcpyDeviceToHost);
    if (needed_dfgs_tiles < 0) {
        throw std::runtime_error("[MPMSolver3DCUDA] DFGS tile counter overflow");
    }
    m_num_dfgs_tiles = needed_dfgs_tiles;
    if (needed_dfgs_tiles == 0) return;

    const size_t needed_sz = static_cast<size_t>(needed_dfgs_tiles);
    const size_t tile_nodes = static_cast<size_t>(MPMGridView3D::TILE_NODES);
    if (needed_sz > m_dfgs_tile_capacity || !d_dfgs_grid) {
        size_t new_cap = std::max(
            needed_sz + std::max<size_t>(64, needed_sz / 5),
            m_dfgs_tile_capacity + std::max<size_t>(64, m_dfgs_tile_capacity / 5));
        new_cap = std::max(std::min(new_cap, m_tile_capacity), needed_sz);
        if (d_dfgs_grid) {
            cudaFree(d_dfgs_grid);
            d_dfgs_grid = nullptr;
            m_allocated_dfgs_nodes = 0;
            m_dfgs_tile_capacity = 0;
        }
        const size_t bytes_per_dfgs_tile = tile_nodes * sizeof(DFGSNode3D);
        size_t free_vram = 0, total_vram = 0;
        if (cudaMemGetInfo(&free_vram, &total_vram) == cudaSuccess) {
            constexpr size_t kPreferredHeadroom = 256ULL * 1024ULL * 1024ULL;
            constexpr size_t kMinHeadroom = 96ULL * 1024ULL * 1024ULL;
            size_t usable = (free_vram > kPreferredHeadroom)
                ? (free_vram - kPreferredHeadroom)
                : ((free_vram > kMinHeadroom) ? (free_vram - kMinHeadroom) : 0ULL);
            size_t max_affordable = usable / bytes_per_dfgs_tile;
            if (max_affordable < needed_sz) {
                throw std::runtime_error(
                    "[MPMSolver3DCUDA] VRAM budget guard: compact DFGS pool requires " +
                    std::to_string(needed_sz) + " 4x4x4 tiles (" +
                    std::to_string((needed_sz * bytes_per_dfgs_tile) / (1024 * 1024)) +
                    " MiB), exceeding available VRAM (" + std::to_string(free_vram / (1024 * 1024)) +
                    " MiB free of " + std::to_string(total_vram / (1024 * 1024)) + " MiB total).");
            }
            new_cap = std::min(new_cap, max_affordable);
        }
        const size_t new_nodes = new_cap * tile_nodes;
        CUDA_CHECK_ALLOC(cudaMalloc(&d_dfgs_grid, new_nodes * sizeof(DFGSNode3D)), "Allocating compact sparse d_dfgs_grid");
        m_dfgs_tile_capacity = new_cap;
        m_allocated_dfgs_nodes = new_nodes;
    }

    cudaMemsetAsync(d_dfgs_grid, 0, needed_sz * tile_nodes * sizeof(DFGSNode3D));
}

void MPMSolver3DCUDA::ensureDFGSAllocated(size_t num_nodes) {
    if (!hasAnyCrackSplittingEnabled() || num_nodes == 0) return;
    if (!d_dfgs_any_split) {
        CUDA_CHECK_ALLOC(cudaMalloc(&d_dfgs_any_split, 14 * sizeof(int)), "Allocating d_dfgs_any_split");
        cudaMemcpyAsync(d_dfgs_any_split, kDfgsBoxInit, 14 * sizeof(int), cudaMemcpyHostToDevice);
    }
    if (m_allocated_dfgs_nodes < num_nodes || !d_dfgs_grid) {
        if (d_dfgs_grid) { cudaFree(d_dfgs_grid); d_dfgs_grid = nullptr; }
        CUDA_CHECK_ALLOC(cudaMalloc(&d_dfgs_grid, num_nodes * sizeof(DFGSNode3D)), "Allocating d_dfgs_grid");
        cudaMemsetAsync(d_dfgs_grid, 0, num_nodes * sizeof(DFGSNode3D));
        m_allocated_dfgs_nodes = num_nodes;
    }
}

void MPMSolver3DCUDA::freeDFGSBuffers() {
    if (d_dfgs_grid) { cudaFree(d_dfgs_grid); d_dfgs_grid = nullptr; }
    if (d_dfgs_any_split) { cudaFree(d_dfgs_any_split); d_dfgs_any_split = nullptr; }
    if (d_dfgs_tile_map) { cudaFree(d_dfgs_tile_map); d_dfgs_tile_map = nullptr; }
    if (d_num_dfgs_tiles) { cudaFree(d_num_dfgs_tiles); d_num_dfgs_tiles = nullptr; }
    m_allocated_dfgs_nodes = 0;
    m_allocated_dfgs_tile_map = 0;
    m_dfgs_tile_capacity = 0;
    m_num_dfgs_tiles = 0;
}

bool MPMSolver3DCUDA::runDFGSSplitPass(int num_particles, float dt, float avg_p_mass, bool use_bardenhagen) {
    if (!hasAnyCrackSplittingEnabled() || !d_dfgs_grid || !d_dfgs_any_split || m_num_active_nodes <= 0 || num_particles <= 0) {
        return false;
    }
    if (m_sparse_grid_mode && m_num_dfgs_tiles <= 0) {
        return false;
    }
    const int threads = 256;
    const int blocks_active = (m_num_active_nodes + threads - 1) / threads;
    const int blocks_particles = (num_particles + threads - 1) / threads;
    const MPMGridView3D gv = getDeviceGridView();
    const size_t num_nodes = m_allocated_grid_nodes;
    int* mat_tag_ptr = (use_bardenhagen && m_mat_grid_compact_layout) ? d_mat_tag : nullptr;

    // Pass 1: 26-point isotropic damage gradient g_I on active nodes within 1-ring of damaged-node AABB
    kernel_dfgs_damage_grad_3d<<<blocks_active, threads>>>(
        d_grid, d_dfgs_grid, m_nx, m_ny, m_nz, m_dx, m_dy, m_dz,
        d_active_nodes, m_num_active_nodes, gv, d_dfgs_any_split);

    // Pass 2: 3x3 structure tensor -> unit crack plane normal n_I, crack center x_D_I, alpha_sep, and split-node AABB
    cudaMemcpyAsync(d_dfgs_any_split + 6, kDfgsBoxInit + 6, 8 * sizeof(int), cudaMemcpyHostToDevice);
    kernel_dfgs_compute_planes_3d<<<blocks_active, threads>>>(
        d_grid, d_dfgs_grid, m_nx, m_ny, m_nz,
        d_active_nodes, m_num_active_nodes,
        mat_tag_ptr, m_num_materials, d_dfgs_any_split, gv);

    int h_dfgs_box[14] = {};
    cudaMemcpy(h_dfgs_box, d_dfgs_any_split, 14 * sizeof(int), cudaMemcpyDeviceToHost);
    if (h_dfgs_box[6] == 0) {
        return false; // Zero cracked nodes in this step -> skip split P2G & grid update
    }

    // Pass 3: Split-field P2G scatter (pruned to exact 3D split-node AABB + stencil overhang pad = 3)
    constexpr int kStencilPad = 3;
    const int bxl = static_cast<int>(m_bc_x_min), bxh = static_cast<int>(m_bc_x_max);
    const int byl = static_cast<int>(m_bc_y_min), byh = static_cast<int>(m_bc_y_max);
    const int bzl = static_cast<int>(m_bc_z_min), bzh = static_cast<int>(m_bc_z_max);
    kernel_p2g_3d<MPM_P2G_DFGS_SPLIT><<<blocks_particles, threads>>>(
        d_soa, num_particles,
        d_grid, m_nx, m_ny, m_nz,
        m_dx, m_dy, m_dz, static_cast<int>(m_transfer_scheme),
        m_xmin, m_ymin, m_zmin,
        nullptr, nullptr,
        d_material_tables,
        nullptr, nullptr, nullptr, m_num_materials,
        bxl, bxh, byl, byh, bzl, bzh,
        mat_tag_ptr, nullptr,
        gv, num_nodes, d_dfgs_grid, m_enable_crack_splitting,
        nullptr, nullptr, nullptr,
        nullptr,
        h_dfgs_box[7] - kStencilPad, h_dfgs_box[8] + kStencilPad,
        h_dfgs_box[9] - kStencilPad, h_dfgs_box[10] + kStencilPad,
        h_dfgs_box[11] - kStencilPad, h_dfgs_box[12] + kStencilPad);

    // Pass 4: Conservative two-field grid velocity update (cohesive opening + Bardenhagen closing)
    kernel_dfgs_grid_update_3d<<<blocks_active, threads>>>(
        d_grid, d_dfgs_grid, m_nx, m_ny, m_nz, dt, avg_p_mass,
        m_has_gravity, m_gravity[0], m_gravity[1], m_gravity[2],
        m_dem_friction,
        bxl, bxh, byl, byh, bzl, bzh,
        d_active_nodes, m_num_active_nodes, gv,
        mat_tag_ptr,
        use_bardenhagen ? d_mat_grid_m : nullptr,
        use_bardenhagen ? d_mat_grid_dv : nullptr,
        m_num_materials, num_nodes);

    return true;
}

void MPMSolver3DCUDA::ensureTLMPMInitializedDevice() {
    const size_t num_p = (m_num_active_particles > 0) ? m_num_active_particles : m_host_particles.size();
    if (m_tl_initialized && m_allocated_tl_particles == num_p && d_tl_particles) return;

    freeTLMPMBuffers();
    m_tl_bodies_host.clear();
    if (num_p == 0 || !hasAnyTLMPM()) {
        m_tl_initialized = true;
        return;
    }

    // Ensure host particles reflect initial positions (t = 0)
    if (m_host_particles.size() != num_p && d_soa_buffer) {
        syncParticlesToHost();
    }

    int max_obj_id = 0;
    for (size_t i = 0; i < num_p; ++i) {
        if (m_host_particles[i].object_id > max_obj_id) max_obj_id = m_host_particles[i].object_id;
    }
    std::vector<int> obj_to_body(static_cast<size_t>(max_obj_id) + 1, -1);
    std::vector<std::array<float, 6>> obj_aabb(static_cast<size_t>(max_obj_id) + 1,
        {1.0e30f, -1.0e30f, 1.0e30f, -1.0e30f, 1.0e30f, -1.0e30f});
    std::vector<int> obj_counts(static_cast<size_t>(max_obj_id) + 1, 0);

    for (size_t i = 0; i < num_p; ++i) {
        const auto& p = m_host_particles[i];
        if (p.state == 2 || p.m <= 0.0f || p.object_id < 0) continue;
        const auto& mat = getMaterialTable(p.object_id);
        if (!tlmpm_material_enabled(mat, m_formulation)) continue;
        auto& bb = obj_aabb[p.object_id];
        bb[0] = std::min(bb[0], p.x[0]); bb[1] = std::max(bb[1], p.x[0]);
        bb[2] = std::min(bb[2], p.x[1]); bb[3] = std::max(bb[3], p.x[1]);
        bb[4] = std::min(bb[4], p.x[2]); bb[5] = std::max(bb[5], p.x[2]);
        obj_counts[p.object_id]++;
    }

    int total_ref_nodes = 0;
    constexpr int kPad = 3;
    for (int oid = 0; oid <= max_obj_id; ++oid) {
        if (obj_counts[oid] <= 0) continue;
        const auto& bb = obj_aabb[oid];
        TLMPMBodyInfo3D body{};
        body.obj_id = oid;
        body.ox = bb[0] - (static_cast<float>(kPad) + 0.25f) * m_dx;
        body.oy = bb[2] - (static_cast<float>(kPad) + 0.25f) * m_dy;
        body.oz = bb[4] - (static_cast<float>(kPad) + 0.25f) * m_dz;
        body.nx = std::max(4, static_cast<int>(std::ceil((bb[1] - bb[0]) / m_dx)) + 2 * kPad + 3);
        body.ny = std::max(4, static_cast<int>(std::ceil((bb[3] - bb[2]) / m_dy)) + 2 * kPad + 3);
        body.nz = std::max(4, static_cast<int>(std::ceil((bb[5] - bb[4]) / m_dz)) + 2 * kPad + 3);
        body.node_offset = total_ref_nodes;
        body.num_nodes = body.nx * body.ny * body.nz;
        body.is_tl = 1;
        total_ref_nodes += body.num_nodes;
        obj_to_body[oid] = static_cast<int>(m_tl_bodies_host.size());
        m_tl_bodies_host.push_back(body);
    }

    if (m_tl_bodies_host.empty() || total_ref_nodes <= 0) {
        m_tl_initialized = true;
        return;
    }

    std::vector<TLMPMParticleState3D> h_tl_p(num_p, TLMPMParticleState3D{});
    for (size_t i = 0; i < num_p; ++i) {
        const auto& p = m_host_particles[i];
        auto& ts = h_tl_p[i];
        ts.X0[0] = p.x[0]; ts.X0[1] = p.x[1]; ts.X0[2] = p.x[2];
        ts.lp0[0] = p.lp[0]; ts.lp0[1] = p.lp[1]; ts.lp0[2] = p.lp[2];
        ts.F[0] = 1.0f; ts.F[1] = 0.0f; ts.F[2] = 0.0f;
        ts.F[3] = 0.0f; ts.F[4] = 1.0f; ts.F[5] = 0.0f;
        ts.F[6] = 0.0f; ts.F[7] = 0.0f; ts.F[8] = 1.0f;
        int bidx = (p.object_id >= 0 && p.object_id <= max_obj_id) ? obj_to_body[p.object_id] : -1;
        ts.body_idx = bidx;
        ts.tl_active = (bidx >= 0 && p.state != 2 && p.m > 0.0f && !p.has_failed && p.damage < 0.99f) ? 1 : 0;
    }

    CUDA_CHECK_ALLOC(cudaMalloc(&d_tl_bodies, m_tl_bodies_host.size() * sizeof(TLMPMBodyInfo3D)), "Allocating d_tl_bodies");
    cudaMemcpy(d_tl_bodies, m_tl_bodies_host.data(), m_tl_bodies_host.size() * sizeof(TLMPMBodyInfo3D), cudaMemcpyHostToDevice);
    m_allocated_tl_bodies = m_tl_bodies_host.size();

    CUDA_CHECK_ALLOC(cudaMalloc(&d_tl_ref_grid, static_cast<size_t>(total_ref_nodes) * sizeof(TLMPMRefNode3D)), "Allocating d_tl_ref_grid");
    cudaMemsetAsync(d_tl_ref_grid, 0, static_cast<size_t>(total_ref_nodes) * sizeof(TLMPMRefNode3D));
    m_allocated_tl_ref_nodes = static_cast<size_t>(total_ref_nodes);

    CUDA_CHECK_ALLOC(cudaMalloc(&d_tl_particles, num_p * sizeof(TLMPMParticleState3D)), "Allocating d_tl_particles");
    cudaMemcpy(d_tl_particles, h_tl_p.data(), num_p * sizeof(TLMPMParticleState3D), cudaMemcpyHostToDevice);
    m_allocated_tl_particles = num_p;
    m_tl_initialized = true;
}

void MPMSolver3DCUDA::freeTLMPMBuffers() {
    if (d_tl_bodies) { cudaFree(d_tl_bodies); d_tl_bodies = nullptr; }
    if (d_tl_ref_grid) { cudaFree(d_tl_ref_grid); d_tl_ref_grid = nullptr; }
    if (d_tl_dfgs) { cudaFree(d_tl_dfgs); d_tl_dfgs = nullptr; }
    if (d_tl_particles) { cudaFree(d_tl_particles); d_tl_particles = nullptr; }
    if (d_tl_spatial_mp) { cudaFree(d_tl_spatial_mp); d_tl_spatial_mp = nullptr; }
    if (d_mat_tl_mp) { cudaFree(d_mat_tl_mp); d_mat_tl_mp = nullptr; }
    m_allocated_tl_bodies = 0;
    m_allocated_tl_ref_nodes = 0;
    m_allocated_tl_particles = 0;
    m_allocated_tl_spatial_nodes = 0;
    m_allocated_mat_tl_entries = 0;
    m_tl_initialized = false;
}

void MPMSolver3DCUDA::tlStepSingleOrDualDevice(int num_particles, float dt, float avg_p_mass, bool use_bardenhagen) {
    if (!d_tl_particles || !d_tl_ref_grid || !d_tl_bodies || m_allocated_tl_ref_nodes == 0 || num_particles <= 0) return;

    const int threads = 256;
    const int blocks_p = (num_particles + threads - 1) / threads;
    const int blocks_ref = (static_cast<int>(m_allocated_tl_ref_nodes) + threads - 1) / threads;
    const size_t num_nodes = m_allocated_grid_nodes;
    const MPMGridView3D gv = getDeviceGridView();
    const int* mat_tag_ptr = (use_bardenhagen && m_mat_grid_compact_layout) ? d_mat_tag : nullptr;
    TLMPMDFGSNode3D* tl_dfgs_ptr = hasAnyCrackSplittingEnabled() ? d_tl_dfgs : nullptr;

    // 1. Extract exact external + Bardenhagen contact impulse (with exact mixed TL+UL conservation), nonlocal ep_nl, and thermal fields
    kernel_tl_extract_spatial_contact_3d<<<blocks_p, threads>>>(
        d_soa, num_particles,
        d_grid, m_nx, m_ny, m_nz,
        m_dx, m_dy, m_dz, dt,
        m_xmin, m_ymin, m_zmin,
        use_bardenhagen ? d_mat_grid_m : nullptr,
        use_bardenhagen ? d_mat_grid_p : nullptr,
        use_bardenhagen ? d_mat_grid_v : nullptr,
        mat_tag_ptr, m_num_materials,
        gv, num_nodes, d_tl_particles,
        static_cast<int>(m_transfer_scheme), d_material_tables,
        d_tl_spatial_mp, use_bardenhagen ? d_mat_tl_mp : nullptr,
        hasAnyCrackSplittingEnabled() ? d_dfgs_grid : nullptr);

    // 2. Update reference grid velocities from internal forces (Symplectic Leapfrog with TL-DFGS)
    kernel_tl_update_ref_grid_3d<<<blocks_ref, threads>>>(
        d_tl_ref_grid, tl_dfgs_ptr, static_cast<int>(m_allocated_tl_ref_nodes), dt, avg_p_mass);

    // 4. Reference-space G2P (full transfer scheme + APIC/PIC/FLIP + nonlocal smoothing + thermal), F update & TL->UL handoff
    kernel_tl_g2p_stress_3d<<<blocks_p, threads>>>(
        d_soa, num_particles, d_tl_bodies, d_tl_particles, d_tl_ref_grid, tl_dfgs_ptr,
        m_nx, m_ny, m_nz, m_dx, m_dy, m_dz, dt,
        m_xmin, m_ymin, m_zmin,
        static_cast<int>(m_transfer_scheme),
        static_cast<int>(m_velocity_scheme), m_flip_blend,
        m_smooth_plastic_strain,
        m_enable_frictional_heating, m_enable_thermal_conduction,
        static_cast<int>(m_bc_x_min), static_cast<int>(m_bc_x_max),
        static_cast<int>(m_bc_y_min), static_cast<int>(m_bc_y_max),
        static_cast<int>(m_bc_z_min), static_cast<int>(m_bc_z_max),
        d_material_tables, m_enable_impact_welding, d_boundary_flags);
}

void MPMSolver3DCUDA::freeDeviceMemory() {
    if (d_grid) { cudaFree(d_grid); d_grid = nullptr; }
    if (d_tile_table) { cudaFree(d_tile_table); d_tile_table = nullptr; }
    if (d_tile_hash_keys) { cudaFree(d_tile_hash_keys); d_tile_hash_keys = nullptr; }
    if (d_tile_hash_vals) { cudaFree(d_tile_hash_vals); d_tile_hash_vals = nullptr; }
    if (d_active_tiles) { cudaFree(d_active_tiles); d_active_tiles = nullptr; }
    if (d_num_active_tiles) { cudaFree(d_num_active_tiles); d_num_active_tiles = nullptr; }
    m_allocated_tile_table = 0;
    m_allocated_tile_hash_cap = 0;
    m_tile_hash_mask = 0;
    m_allocated_active_tiles = 0;
    m_tile_capacity = 0;
    m_num_active_tiles = 0;
    m_host_tile_table.clear();
    m_host_tile_hash_keys.clear();
    m_host_tile_hash_vals.clear();
    m_host_active_tiles.clear();
    if (d_particles) { cudaFree(d_particles); d_particles = nullptr; }
    if (d_temp_aos_particles) { cudaFree(d_temp_aos_particles); d_temp_aos_particles = nullptr; }
    m_allocated_temp_aos_particles = 0;
    freeSoABuffer();
    if (d_compaction_indices) { cudaFree(d_compaction_indices); d_compaction_indices = nullptr; }
    if (d_compaction_counters) { cudaFree(d_compaction_counters); d_compaction_counters = nullptr; }
    if (d_active_count) { cudaFree(d_active_count); d_active_count = nullptr; }
    if (d_boundary_flags) { cudaFree(d_boundary_flags); d_boundary_flags = nullptr; }
    m_allocated_compaction_indices = 0;
    if (d_material_tables) { cudaFree(d_material_tables); d_material_tables = nullptr; }
    if (d_max_v_buf) { cudaFree(d_max_v_buf); d_max_v_buf = nullptr; }
    if (d_max_v_pinned) { cudaFreeHost(d_max_v_pinned); d_max_v_pinned = nullptr; }
    if (d_telemetry_slice_buf) { cudaFree(d_telemetry_slice_buf); d_telemetry_slice_buf = nullptr; m_allocated_slice_buf = 0; }
    if (d_telemetry_particle_buf) { cudaFree(d_telemetry_particle_buf); d_telemetry_particle_buf = nullptr; m_allocated_telemetry_particle_bytes = 0; }
    if (d_telemetry_particle_count) { cudaFree(d_telemetry_particle_count); d_telemetry_particle_count = nullptr; }
    if (d_f_ext_fsi) { cudaFree(d_f_ext_fsi); d_f_ext_fsi = nullptr; m_allocated_f_ext_fsi = 0; m_fsi_forces_active = false; }
    if (d_zonal_ghost_p) { cudaFree(d_zonal_ghost_p); d_zonal_ghost_p = nullptr; m_allocated_zonal_ghost_p = 0; }
    if (d_dem_cell_head) { cudaFree(d_dem_cell_head); d_dem_cell_head = nullptr; }
    if (d_dem_particle_next) { cudaFree(d_dem_particle_next); d_dem_particle_next = nullptr; }
    if (d_det_vel_buffer) { cudaFree(d_det_vel_buffer); d_det_vel_buffer = nullptr; }
    m_allocated_dem_particles = 0;
    freeActiveNodeBuffers();
    freeMatGridBuffers();
    if (d_mat_to_obj) { cudaFree(d_mat_to_obj); d_mat_to_obj = nullptr; }
    if (d_tie_mask) { cudaFree(d_tie_mask); d_tie_mask = nullptr; }
    g_mpm_diag_buffers.releaseIfOwner(this);
    m_allocated_grid_nodes = 0;
    m_allocated_particles = 0;
    m_allocated_material_tables = 0;
}

void MPMSolver3DCUDA::initializeGrid(int nx, int ny, int nz, float dx, float dy, float dz, float xmin, float ymin, float zmin) {
    m_nx = nx; m_ny = ny; m_nz = nz;
    m_dx = dx; m_dy = dy; m_dz = dz;
    m_xmin = xmin; m_ymin = ymin; m_zmin = zmin;
    m_ntx = (nx + MPMGridView3D::TILE_DIM - 1) >> MPMGridView3D::TILE_SHIFT;
    m_nty = (ny + MPMGridView3D::TILE_DIM - 1) >> MPMGridView3D::TILE_SHIFT;
    m_ntz = (nz + MPMGridView3D::TILE_DIM - 1) >> MPMGridView3D::TILE_SHIFT;

    m_host_grid.clear(); // Lazy host grid allocation: only allocate when syncGridToHost or CPU FSI is called
    m_host_particles.clear();
    m_host_aux_states.clear();
    m_num_active_particles = 0;
    m_num_active_tiles = 0;
    m_terminated = false;
    allocateDeviceMemory();
    if (d_boundary_flags) {
        cudaMemset(d_boundary_flags, 0, 2 * sizeof(int));
    }
}

bool MPMSolver3DCUDA::isCompactMultiMaterialStorageActive() const {
    // Zonal ghost scatter adds mass/momentum to the global node only, so the global node is
    // no longer identical to the single material field: use the dense layout in that case.
    return m_compact_mat_storage && !m_zonal_params.enabled;
}

void MPMSolver3DCUDA::setCompactMultiMaterialStorage(bool enable) {
    m_compact_mat_storage = enable;
    if (m_contact_method == MPMContactMethod::MultiVelocityBardenhagen && d_mat_grid_buffer &&
        m_mat_grid_compact_layout != isCompactMultiMaterialStorageActive()) {
        size_t num_nodes = (m_allocated_grid_nodes > 0) ? m_allocated_grid_nodes : (static_cast<size_t>(m_nx) * m_ny * m_nz);
        allocateMatGridBuffers(num_nodes, m_num_materials);
    }
}

void MPMSolver3DCUDA::setInitialMultiMaterialSlotCapacity(size_t slots) {
    m_initial_mat_slot_capacity = std::max<size_t>(1, slots);
    if (m_mat_grid_compact_layout && m_mat_slot_capacity > m_initial_mat_slot_capacity) {
        m_mat_slot_capacity = 0; // allow the shrink; allocateMatGridBuffers resets tags and slots
    }
    if (m_contact_method == MPMContactMethod::MultiVelocityBardenhagen && d_mat_grid_buffer) {
        size_t num_nodes = (m_allocated_grid_nodes > 0) ? m_allocated_grid_nodes : (static_cast<size_t>(m_nx) * m_ny * m_nz);
        allocateMatGridBuffers(num_nodes, m_num_materials);
    }
}

bool MPMSolver3DCUDA::allocateMatSlotBuffer(size_t slot_capacity, int num_materials) {
    int mats = std::max(1, num_materials);
    slot_capacity = std::max<size_t>(1, slot_capacity);
    size_t mat_nodes = slot_capacity * static_cast<size_t>(mats);
    size_t num_floats = 10 * mat_nodes;
    size_t bytes = num_floats * sizeof(float);

    bool replaced = false;
    if (!d_mat_grid_buffer || !m_mat_grid_compact_layout || bytes > m_allocated_mat_grid_bytes) {
        if (d_mat_grid_buffer) cudaFree(d_mat_grid_buffer);
        d_mat_grid_buffer = nullptr;
        m_allocated_mat_grid_bytes = 0;
        CUDA_CHECK_ALLOC(cudaMalloc(&d_mat_grid_buffer, bytes),
                         "Allocating compact d_mat_grid_buffer (" + std::to_string(slot_capacity) +
                         " slots x " + std::to_string(mats) + " materials)");
        m_allocated_mat_grid_bytes = bytes;
        replaced = true;
    }
    if (replaced || mats != m_mat_slot_materials || slot_capacity != m_mat_slot_capacity) {
        // Keep the "unused slot rows are zero" invariant required by the P2G atomics
        cudaMemset(d_mat_grid_buffer, 0, m_allocated_mat_grid_bytes);
        replaced = true;
    }
    m_mat_grid_compact_layout = true;
    m_mat_slot_capacity = slot_capacity;
    m_mat_slot_materials = mats;

    float* base = reinterpret_cast<float*>(d_mat_grid_buffer);
    d_mat_grid_m  = base;
    d_mat_grid_p  = base + mat_nodes;
    d_mat_grid_f  = base + 4 * mat_nodes;
    d_mat_grid_v  = base + 4 * mat_nodes; // In-place alias with d_mat_grid_f
    d_mat_grid_dv = base + 7 * mat_nodes;
    return replaced;
}

void MPMSolver3DCUDA::allocateMatGridBuffers(size_t num_nodes, int num_materials) {
    if (num_nodes == 0) return; // grid not initialised yet; allocateDeviceMemory() calls back later
    int mats = std::max(1, num_materials);

    if (isCompactMultiMaterialStorageActive()) {
        // --- Compact layout: per-node tag + multi-material slot buffer ---
        size_t tag_bytes = num_nodes * sizeof(int);
        bool fresh_tags = false;
        if (!d_mat_tag || tag_bytes > m_allocated_mat_tag_bytes) {
            if (d_mat_tag) cudaFree(d_mat_tag);
            d_mat_tag = nullptr;
            m_allocated_mat_tag_bytes = 0;
            CUDA_CHECK_ALLOC(cudaMalloc(&d_mat_tag, tag_bytes),
                             "Allocating d_mat_tag (" + std::to_string(num_nodes) + " ints)");
            m_allocated_mat_tag_bytes = tag_bytes;
            fresh_tags = true;
        }
        if (!d_mat_slot_counters) {
            CUDA_CHECK_ALLOC(cudaMalloc(&d_mat_slot_counters, 2 * sizeof(int)), "Allocating d_mat_slot_counters");
            cudaMemset(d_mat_slot_counters, 0, 2 * sizeof(int));
        }

        size_t cap = std::max(m_mat_slot_capacity, std::max<size_t>(1, m_initial_mat_slot_capacity));
        cap = std::min(cap, num_nodes);
        bool fresh_slots = allocateMatSlotBuffer(cap, mats);

        if (fresh_tags || fresh_slots) {
            // Existing tags would reference a discarded slot buffer: reset to EMPTY
            cudaMemset(d_mat_tag, 0xFF, m_allocated_mat_tag_bytes);
            m_num_mat_slots = 0;
        }
        return;
    }

    // --- Dense layout: one full-grid field per material ---
    if (d_mat_tag) { cudaFree(d_mat_tag); d_mat_tag = nullptr; }
    if (d_mat_slot_counters) { cudaFree(d_mat_slot_counters); d_mat_slot_counters = nullptr; }
    m_allocated_mat_tag_bytes = 0;
    m_mat_slot_capacity = 0;
    m_mat_slot_materials = 0;
    m_num_mat_slots = 0;

    size_t mat_nodes = static_cast<size_t>(mats) * num_nodes;
    size_t num_floats = 10 * mat_nodes;
    size_t bytes = num_floats * sizeof(float);

    if (bytes > m_allocated_mat_grid_bytes || !d_mat_grid_buffer || m_mat_grid_compact_layout) {
        if (d_mat_grid_buffer) cudaFree(d_mat_grid_buffer);
        d_mat_grid_buffer = nullptr;
        m_allocated_mat_grid_bytes = 0;
        CUDA_CHECK_ALLOC(cudaMalloc(&d_mat_grid_buffer, bytes),
                         "Allocating d_mat_grid_buffer (" + std::to_string(num_floats) + " floats)");
        m_allocated_mat_grid_bytes = bytes;
    }
    m_mat_grid_compact_layout = false;

    float* base = reinterpret_cast<float*>(d_mat_grid_buffer);
    d_mat_grid_m      = base;
    d_mat_grid_p      = base + mat_nodes;
    d_mat_grid_f      = base + 4 * mat_nodes;
    d_mat_grid_v      = base + 4 * mat_nodes; // In-place alias with d_mat_grid_f
    d_mat_grid_dv     = base + 7 * mat_nodes;
    cudaMemsetAsync(d_mat_grid_buffer, 0, bytes);
}

void MPMSolver3DCUDA::freeMatGridBuffers() {
    if (d_mat_grid_buffer) {
        cudaFree(d_mat_grid_buffer);
        d_mat_grid_buffer = nullptr;
    }
    d_mat_grid_m = nullptr;
    d_mat_grid_p = nullptr;
    d_mat_grid_f = nullptr;
    d_mat_grid_v = nullptr;
    d_mat_grid_dv = nullptr;
    // NOTE: d_mat_to_obj is owned by setObjectMaterialMapping() and released in freeDeviceMemory().
    // It must survive a material-buffer regrow (previously it was freed here, which silently
    // nulled the material->object table whenever the buffer grew after the mapping was set).
    if (d_mat_tag) { cudaFree(d_mat_tag); d_mat_tag = nullptr; }
    if (d_mat_slot_counters) { cudaFree(d_mat_slot_counters); d_mat_slot_counters = nullptr; }
    m_allocated_mat_grid_bytes = 0;
    m_allocated_mat_tag_bytes = 0;
    m_mat_grid_compact_layout = false;
    m_mat_slot_capacity = 0;
    m_mat_slot_materials = 0;
    m_num_mat_slots = 0;
}

void MPMSolver3DCUDA::setContactMethod(MPMContactMethod method) {
    m_contact_method = method;
    if (m_contact_method == MPMContactMethod::MultiVelocityBardenhagen) {
        allocateMatGridBuffers(m_allocated_grid_nodes, m_num_materials);
    } else {
        freeMatGridBuffers();
    }
}

void MPMSolver3DCUDA::setObjectMaterialMapping(const std::vector<int>& obj_to_mat, int num_materials) {
    m_object_to_mat = obj_to_mat;
    m_num_materials = std::max(1, num_materials);
    if (m_host_particles.empty() && m_num_active_particles > 0 && d_soa_buffer && !m_device_dirty) {
        downloadSoA2AoS();
    }
    for (auto& p : m_host_particles) {
        if (p.object_id >= 0 && p.object_id < static_cast<int>(m_object_to_mat.size())) {
            p.material_id = m_object_to_mat[p.object_id];
        } else if (p.object_id > 0 && (p.object_id - 1) < static_cast<int>(m_object_to_mat.size())) {
            p.material_id = m_object_to_mat[p.object_id - 1];
        } else {
            p.material_id = 0;
        }
    }
    m_device_dirty = true;

    // Build mat_to_obj lookup table on host and upload to device
    std::vector<int> mat_to_obj(m_num_materials, 0);
    for (int m = 0; m < m_num_materials; ++m) {
        mat_to_obj[m] = std::max(1, m + 1);
    }
    for (size_t oi = 1; oi < m_object_to_mat.size(); ++oi) {
        int m = m_object_to_mat[oi];
        if (m >= 0 && m < m_num_materials) {
            mat_to_obj[m] = static_cast<int>(oi);
        }
    }
    if (d_mat_to_obj) {
        cudaFree(d_mat_to_obj);
        d_mat_to_obj = nullptr;
    }
    CUDA_CHECK_ALLOC(cudaMalloc(&d_mat_to_obj, m_num_materials * sizeof(int)), "Allocating d_mat_to_obj");
    cudaMemcpy(d_mat_to_obj, mat_to_obj.data(), m_num_materials * sizeof(int), cudaMemcpyHostToDevice);

    computeInitialContactTies();

    if (m_contact_method == MPMContactMethod::MultiVelocityBardenhagen) {
        allocateMatGridBuffers(m_allocated_grid_nodes, m_num_materials);
    } else {
        freeMatGridBuffers();
    }
}

// Initial-contact tie detection (one-time, host side); see initial_contact_tie.hpp.
void MPMSolver3DCUDA::computeInitialContactTies() {
    m_tie_mask_host.assign(std::max(1, m_num_materials), 0u);
    m_num_tied_pairs = 0;
    if (m_initial_contact_tie && m_contact_method == MPMContactMethod::MultiVelocityBardenhagen) {
        m_tie_mask_host = compute_initial_contact_tie_mask(m_host_particles, m_num_materials, m_num_tied_pairs);
    }
    if (d_tie_mask) { cudaFree(d_tie_mask); d_tie_mask = nullptr; }
    if (m_num_tied_pairs > 0) {
        unsigned int staged[17] = {0};
        for (int m = 0; m < m_num_materials && m < 16; ++m) staged[m] = m_tie_mask_host[m];
        float eps_scale = 1.0e5f;
        std::memcpy(&staged[16], &eps_scale, sizeof(float));
        CUDA_CHECK_ALLOC(cudaMalloc(&d_tie_mask, 17 * sizeof(unsigned int)), "Allocating d_tie_mask");
        cudaMemcpy(d_tie_mask, staged, 17 * sizeof(unsigned int), cudaMemcpyHostToDevice);
    }
}

void MPMSolver3DCUDA::setBoundaryConditions(MPMBoundaryCondition3D x_min, MPMBoundaryCondition3D x_max,
                                             MPMBoundaryCondition3D y_min, MPMBoundaryCondition3D y_max,
                                             MPMBoundaryCondition3D z_min, MPMBoundaryCondition3D z_max) {
    m_bc_x_min = x_min; m_bc_x_max = x_max;
    m_bc_y_min = y_min; m_bc_y_max = y_max;
    m_bc_z_min = z_min; m_bc_z_max = z_max;
}

void MPMSolver3DCUDA::addBoxObject(int obj_id, float pos_x, float pos_y, float pos_z,
                                    float size_x, float size_y, float size_z,
                                    float vel_x, float vel_y, float vel_z,
                                    float angular_vel_x, float angular_vel_y, float angular_vel_z,
                                    float density, float E, float nu,
                                    float yield_stress, float hardening, float failure_strain,
                                    float tensile_failure_stress, int ppc,
                                    MPMParticleDistribution particle_dist, MPMBoundaryFilling boundary_fill,
                                    float rot_x, float rot_y, float rot_z,
                                    float clip_z_min, float clip_z_max) {
    if (d_soa_buffer && (m_num_active_particles > 0 || !m_host_particles.empty()) && !m_device_dirty && (m_step_count > 0 || m_host_particles.empty())) {
        downloadSoA2AoS();
    }
    MPMSolver3D cpu_solver;
    cpu_solver.setDomainGeometry(m_dx, m_dy, m_dz, m_xmin, m_ymin, m_zmin, m_nx, m_ny, m_nz);
    cpu_solver.getParticles().swap(m_host_particles);
    cpu_solver.addBoxObject(obj_id, pos_x, pos_y, pos_z, size_x, size_y, size_z,
                            vel_x, vel_y, vel_z, angular_vel_x, angular_vel_y, angular_vel_z,
                            density, E, nu, yield_stress, hardening, failure_strain, tensile_failure_stress, ppc, particle_dist, boundary_fill,
                            rot_x, rot_y, rot_z, clip_z_min, clip_z_max);
    cpu_solver.getParticles().swap(m_host_particles);
    if (obj_id >= static_cast<int>(m_material_tables.size())) {
        m_material_tables.resize(obj_id + 1);
    }
    m_material_tables[obj_id] = cpu_solver.getMaterialTable(obj_id);
    m_device_dirty = true;
}

void MPMSolver3DCUDA::addSphereObject(int obj_id, float pos_x, float pos_y, float pos_z, float radius, float inner_radius,
                                       float vel_x, float vel_y, float vel_z,
                                       float angular_vel_x, float angular_vel_y, float angular_vel_z,
                                       float density, float E, float nu,
                                       float yield_stress, float hardening, float failure_strain,
                                       float tensile_failure_stress, int ppc,
                                       MPMParticleDistribution particle_dist, MPMBoundaryFilling boundary_fill,
                                       float rot_x, float rot_y, float rot_z,
                                       float clip_z_min, float clip_z_max) {
    if (d_soa_buffer && (m_num_active_particles > 0 || !m_host_particles.empty()) && !m_device_dirty && (m_step_count > 0 || m_host_particles.empty())) {
        downloadSoA2AoS();
    }
    MPMSolver3D cpu_solver;
    cpu_solver.setDomainGeometry(m_dx, m_dy, m_dz, m_xmin, m_ymin, m_zmin, m_nx, m_ny, m_nz);
    cpu_solver.getParticles().swap(m_host_particles);
    cpu_solver.addSphereObject(obj_id, pos_x, pos_y, pos_z, radius, inner_radius,
                               vel_x, vel_y, vel_z, angular_vel_x, angular_vel_y, angular_vel_z,
                               density, E, nu, yield_stress, hardening, failure_strain, tensile_failure_stress, ppc, particle_dist, boundary_fill,
                               rot_x, rot_y, rot_z, clip_z_min, clip_z_max);
    cpu_solver.getParticles().swap(m_host_particles);
    if (obj_id >= static_cast<int>(m_material_tables.size())) {
        m_material_tables.resize(obj_id + 1);
    }
    m_material_tables[obj_id] = cpu_solver.getMaterialTable(obj_id);
    m_device_dirty = true;
}

void MPMSolver3DCUDA::addCylinderObject(int obj_id, float pos_x, float pos_y, float pos_z,
                                          float radius, float inner_radius, float height,
                                          float vel_x, float vel_y, float vel_z,
                                          float angular_vel_x, float angular_vel_y, float angular_vel_z,
                                          float density, float E, float nu,
                                          float yield_stress, float hardening, float failure_strain,
                                          float tensile_failure_stress, int ppc,
                                          MPMParticleDistribution particle_dist, MPMBoundaryFilling boundary_fill,
                                          float rot_x, float rot_y, float rot_z,
                                          float clip_z_min, float clip_z_max) {
    if (d_soa_buffer && (m_num_active_particles > 0 || !m_host_particles.empty()) && !m_device_dirty && (m_step_count > 0 || m_host_particles.empty())) {
        downloadSoA2AoS();
    }
    MPMSolver3D cpu_solver;
    cpu_solver.setDomainGeometry(m_dx, m_dy, m_dz, m_xmin, m_ymin, m_zmin, m_nx, m_ny, m_nz);
    cpu_solver.getParticles().swap(m_host_particles);
    cpu_solver.addCylinderObject(obj_id, pos_x, pos_y, pos_z, radius, inner_radius, height,
                                vel_x, vel_y, vel_z, angular_vel_x, angular_vel_y, angular_vel_z,
                                density, E, nu, yield_stress, hardening, failure_strain, tensile_failure_stress, ppc, particle_dist, boundary_fill,
                                rot_x, rot_y, rot_z, clip_z_min, clip_z_max);
    cpu_solver.getParticles().swap(m_host_particles);
    if (obj_id >= static_cast<int>(m_material_tables.size())) {
        m_material_tables.resize(obj_id + 1);
    }
    m_material_tables[obj_id] = cpu_solver.getMaterialTable(obj_id);
    m_device_dirty = true;
}

void MPMSolver3DCUDA::addSTLObject(int obj_id, const std::string& stl_filepath,
                                    float pos_x, float pos_y, float pos_z,
                                    float scale_x, float scale_y, float scale_z,
                                    float vel_x, float vel_y, float vel_z,
                                    float angular_vel_x, float angular_vel_y, float angular_vel_z,
                                    float density, float E, float nu,
                                    float yield_stress, float hardening, float failure_strain,
                                    float tensile_failure_stress, int ppc,
                                    MPMParticleDistribution particle_dist, MPMBoundaryFilling boundary_fill,
                                    const std::string& voxelization_method,
                                    float rot_x, float rot_y, float rot_z,
                                    const std::string& origin_mode) {
    if (d_soa_buffer && (m_num_active_particles > 0 || !m_host_particles.empty()) && !m_device_dirty && (m_step_count > 0 || m_host_particles.empty())) {
        downloadSoA2AoS();
    }
    MPMSolver3D cpu_solver;
    cpu_solver.setDomainGeometry(m_dx, m_dy, m_dz, m_xmin, m_ymin, m_zmin, m_nx, m_ny, m_nz);
    cpu_solver.getParticles().swap(m_host_particles);
    cpu_solver.addSTLObject(obj_id, stl_filepath, pos_x, pos_y, pos_z, scale_x, scale_y, scale_z,
                            vel_x, vel_y, vel_z, angular_vel_x, angular_vel_y, angular_vel_z,
                            density, E, nu, yield_stress, hardening, failure_strain, tensile_failure_stress, ppc, particle_dist, boundary_fill, voxelization_method,
                            rot_x, rot_y, rot_z, origin_mode);
    cpu_solver.getParticles().swap(m_host_particles);
    if (obj_id >= static_cast<int>(m_material_tables.size())) {
        m_material_tables.resize(obj_id + 1);
    }
    m_material_tables[obj_id] = cpu_solver.getMaterialTable(obj_id);
    m_device_dirty = true;
}

void MPMSolver3DCUDA::syncToDevice() {
    allocateDeviceMemory();
    uploadMaterialTableToDevice();
    if (!m_host_particles.empty()) {
        uploadAoS2SoA();
    }
    if (m_sparse_grid_mode && m_num_active_particles > 0) {
        activateSparseTilesDevice(static_cast<int>(m_num_active_particles), false);
    }
    if (d_grid && m_allocated_grid_nodes > 0) {
        cudaMemset(d_grid, 0, m_allocated_grid_nodes * sizeof(MPMGridNode3D));
    }
    m_device_dirty = false;
    if (!m_retain_host_mirror && d_soa_buffer && m_num_active_particles > 0) {
        releaseHostParticleMirror();
    }
}

void MPMSolver3DCUDA::syncToHost() {
    if (m_num_active_particles > 0 || !m_host_particles.empty()) {
        downloadSoA2AoS();
    }
    syncGridToHost();
}

void MPMSolver3DCUDA::syncParticlesToHost() {
    if (m_num_active_particles > 0 || !m_host_particles.empty()) {
        downloadSoA2AoS();
    }
}

MPMVTKSnapshot3D MPMSolver3DCUDA::extractVTKSnapshot(bool has_vel, bool has_stress, bool has_strain, bool has_damage, bool has_temp, bool has_pressure, bool has_material_id, bool has_object_id, bool has_particle_density, const MPMVTKDiagFlags& diag) {
    MPMVTKSnapshot3D snap;
    if (d_soa_buffer && m_step_count > 0) {
        compactTerminatedParticlesDevice();
    }
    size_t count = (m_num_active_particles > 0) ? m_num_active_particles : m_host_particles.size();
    snap.num_particles = static_cast<int>(count);
    snap.has_vel = has_vel;
    snap.has_stress = has_stress;
    snap.has_strain = has_strain;
    snap.has_damage = has_damage;
    snap.has_temp = has_temp;
    snap.has_pressure = has_pressure;
    snap.has_material_id = has_material_id;
    snap.has_object_id = has_object_id;
    snap.has_particle_density = has_particle_density;
    snap.has_failed = diag.failed;
    snap.has_melted = diag.melted;
    snap.has_jacobian = diag.jacobian;

    if (count == 0) return snap;

    snap.points.resize(count * 3);
    if (diag.failed) snap.failed_flag.resize(count);
    if (diag.melted) snap.melted_flag.resize(count);
    if (diag.jacobian) snap.jacobian.resize(count);
    if (has_vel) snap.vel.resize(count * 3);
    if (has_stress) snap.von_mises.resize(count);
    if (has_pressure) snap.pressure.resize(count);
    if (has_strain) snap.ep_bar.resize(count);
    if (has_damage) snap.damage.resize(count);
    if (has_temp) snap.temp.resize(count);
    if (has_object_id) snap.obj_id.resize(count);
    if (has_material_id) snap.material_id.resize(count);
    if (has_particle_density) snap.particle_density.resize(count);

    const float inv_dx = (m_dx > 0.0f) ? (1.0f / m_dx) : 0.0f;
    const float inv_dy = (m_dy > 0.0f) ? (1.0f / m_dy) : 0.0f;
    const float inv_dz = (m_dz > 0.0f) ? (1.0f / m_dz) : 0.0f;

    if (d_soa_buffer) {
        if (m_sparse_grid_mode && has_particle_density) {
            activateSparseTilesDevice(static_cast<int>(count), true);
        }
        constexpr size_t MAX_VTK_CHUNK_SIZE = 262144;
        size_t chunk_cap = std::min(count, MAX_VTK_CHUNK_SIZE);

        float *d_pts = nullptr, *d_v = nullptr, *d_vm = nullptr, *d_p = nullptr;
        float *d_ep = nullptr, *d_dmg = nullptr, *d_tmp = nullptr;
        uint8_t *d_obj = nullptr, *d_mat = nullptr, *d_pd = nullptr;
        uint8_t *d_failed_b = nullptr, *d_melted_b = nullptr;
        float *d_jac_b = nullptr;

        CUDA_CHECK_ALLOC(cudaMalloc(&d_pts, chunk_cap * 3 * sizeof(float)), "Allocating d_pts for VTK snapshot");
        if (has_vel) CUDA_CHECK_ALLOC(cudaMalloc(&d_v, chunk_cap * 3 * sizeof(float)), "Allocating d_v for VTK snapshot");
        if (has_stress) CUDA_CHECK_ALLOC(cudaMalloc(&d_vm, chunk_cap * sizeof(float)), "Allocating d_vm for VTK snapshot");
        if (has_pressure) CUDA_CHECK_ALLOC(cudaMalloc(&d_p, chunk_cap * sizeof(float)), "Allocating d_p for VTK snapshot");
        if (has_strain) CUDA_CHECK_ALLOC(cudaMalloc(&d_ep, chunk_cap * sizeof(float)), "Allocating d_ep for VTK snapshot");
        if (has_damage) CUDA_CHECK_ALLOC(cudaMalloc(&d_dmg, chunk_cap * sizeof(float)), "Allocating d_dmg for VTK snapshot");
        if (has_temp) CUDA_CHECK_ALLOC(cudaMalloc(&d_tmp, chunk_cap * sizeof(float)), "Allocating d_tmp for VTK snapshot");
        if (has_object_id) CUDA_CHECK_ALLOC(cudaMalloc(&d_obj, chunk_cap * sizeof(uint8_t)), "Allocating d_obj for VTK snapshot");
        if (has_material_id) CUDA_CHECK_ALLOC(cudaMalloc(&d_mat, chunk_cap * sizeof(uint8_t)), "Allocating d_mat for VTK snapshot");
        if (has_particle_density) CUDA_CHECK_ALLOC(cudaMalloc(&d_pd, chunk_cap * sizeof(uint8_t)), "Allocating d_pd for VTK snapshot");
        if (diag.failed) CUDA_CHECK_ALLOC(cudaMalloc(&d_failed_b, chunk_cap * sizeof(uint8_t)), "Allocating d_failed for VTK snapshot");
        if (diag.melted) CUDA_CHECK_ALLOC(cudaMalloc(&d_melted_b, chunk_cap * sizeof(uint8_t)), "Allocating d_melted for VTK snapshot");
        if (diag.jacobian) CUDA_CHECK_ALLOC(cudaMalloc(&d_jac_b, chunk_cap * sizeof(float)), "Allocating d_jacobian for VTK snapshot");

        int threads = 256;
        const size_t num_grid_nodes = m_allocated_grid_nodes;
        const MPMGridView3D gv = getDeviceGridView();
        const bool can_count_grid = has_particle_density && d_grid && num_grid_nodes > 0 &&
                                    m_dx > 0.0f && m_dy > 0.0f && m_dz > 0.0f;

        if (can_count_grid) {
            int grid_blocks = (static_cast<int>(num_grid_nodes) + threads - 1) / threads;
            kernel_clear_grid_cell_counts_3d<<<grid_blocks, threads>>>(d_grid, static_cast<int>(num_grid_nodes), -1);
            int p_blocks = (static_cast<int>(count) + threads - 1) / threads;
            kernel_count_particles_per_cell_3d<<<p_blocks, threads>>>(
                d_soa, static_cast<int>(count),
                d_grid, m_nx, m_ny, m_nz,
                inv_dx, inv_dy, inv_dz,
                m_xmin, m_ymin, m_zmin,
                gv
            );
        }

        for (size_t offset = 0; offset < count; offset += chunk_cap) {
            size_t cur_chunk = std::min(chunk_cap, count - offset);
            int blocks = (static_cast<int>(cur_chunk) + threads - 1) / threads;
            kernel_extract_mpm_vtk_snapshot_3d<<<blocks, threads>>>(
                d_soa, static_cast<int>(offset), static_cast<int>(cur_chunk),
                d_pts, d_v, d_vm, d_p, d_ep, d_dmg, d_tmp, d_obj, d_mat, d_pd,
                can_count_grid ? d_grid : nullptr, m_nx, m_ny, m_nz,
                inv_dx, inv_dy, inv_dz,
                m_xmin, m_ymin, m_zmin,
                has_vel, has_stress, has_strain, has_damage, has_temp,
                has_pressure, has_material_id, has_object_id, has_particle_density,
                d_failed_b, d_melted_b, d_jac_b,
                d_material_tables, static_cast<int>(m_material_tables.size()),
                gv
            );
            cudaDeviceSynchronize();

            cudaMemcpy(snap.points.data() + offset * 3, d_pts, cur_chunk * 3 * sizeof(float), cudaMemcpyDeviceToHost);
            if (has_vel && d_v) cudaMemcpy(snap.vel.data() + offset * 3, d_v, cur_chunk * 3 * sizeof(float), cudaMemcpyDeviceToHost);
            if (has_stress && d_vm) cudaMemcpy(snap.von_mises.data() + offset, d_vm, cur_chunk * sizeof(float), cudaMemcpyDeviceToHost);
            if (has_pressure && d_p) cudaMemcpy(snap.pressure.data() + offset, d_p, cur_chunk * sizeof(float), cudaMemcpyDeviceToHost);
            if (has_strain && d_ep) cudaMemcpy(snap.ep_bar.data() + offset, d_ep, cur_chunk * sizeof(float), cudaMemcpyDeviceToHost);
            if (has_damage && d_dmg) cudaMemcpy(snap.damage.data() + offset, d_dmg, cur_chunk * sizeof(float), cudaMemcpyDeviceToHost);
            if (has_temp && d_tmp) cudaMemcpy(snap.temp.data() + offset, d_tmp, cur_chunk * sizeof(float), cudaMemcpyDeviceToHost);
            if (has_object_id && d_obj) cudaMemcpy(snap.obj_id.data() + offset, d_obj, cur_chunk * sizeof(uint8_t), cudaMemcpyDeviceToHost);
            if (has_material_id && d_mat) cudaMemcpy(snap.material_id.data() + offset, d_mat, cur_chunk * sizeof(uint8_t), cudaMemcpyDeviceToHost);
            if (has_particle_density && d_pd) cudaMemcpy(snap.particle_density.data() + offset, d_pd, cur_chunk * sizeof(uint8_t), cudaMemcpyDeviceToHost);
            if (d_failed_b) cudaMemcpy(snap.failed_flag.data() + offset, d_failed_b, cur_chunk * sizeof(uint8_t), cudaMemcpyDeviceToHost);
            if (d_melted_b) cudaMemcpy(snap.melted_flag.data() + offset, d_melted_b, cur_chunk * sizeof(uint8_t), cudaMemcpyDeviceToHost);
            if (d_jac_b) cudaMemcpy(snap.jacobian.data() + offset, d_jac_b, cur_chunk * sizeof(float), cudaMemcpyDeviceToHost);
        }

        if (can_count_grid) {
            int grid_blocks = (static_cast<int>(num_grid_nodes) + threads - 1) / threads;
            kernel_clear_grid_cell_counts_3d<<<grid_blocks, threads>>>(d_grid, static_cast<int>(num_grid_nodes), 0);
        }

        cudaFree(d_pts);
        if (d_v) cudaFree(d_v);
        if (d_vm) cudaFree(d_vm);
        if (d_p) cudaFree(d_p);
        if (d_ep) cudaFree(d_ep);
        if (d_dmg) cudaFree(d_dmg);
        if (d_tmp) cudaFree(d_tmp);
        if (d_obj) cudaFree(d_obj);
        if (d_mat) cudaFree(d_mat);
        if (d_pd) cudaFree(d_pd);
        if (d_failed_b) cudaFree(d_failed_b);
        if (d_melted_b) cudaFree(d_melted_b);
        if (d_jac_b) cudaFree(d_jac_b);
    } else {
        const size_t num_grid_nodes = m_sparse_grid_mode ? m_host_grid.size() : (static_cast<size_t>(m_nx) * m_ny * m_nz);
        const bool can_count_host = has_particle_density && !m_sparse_grid_mode && m_nx > 0 && m_ny > 0 && m_nz > 0 &&
                                    m_dx > 0.0f && m_dy > 0.0f && m_dz > 0.0f;
        if (can_count_host) {
            if (m_host_grid.size() < num_grid_nodes) {
                m_host_grid.resize(num_grid_nodes);
            }
            #pragma omp parallel for schedule(static)
            for (size_t n = 0; n < num_grid_nodes; ++n) {
                for (int s = 0; s < 8; ++s) {
                    *mpm_cell_slot_ptr(m_host_grid[n], s) = -1;
                }
            }
            #pragma omp parallel for schedule(static)
            for (size_t i = 0; i < count; ++i) {
                const auto& p = m_host_particles[i];
                int cx = std::clamp(static_cast<int>(std::floor((p.x[0] - m_xmin) * inv_dx)), 0, m_nx - 1);
                int cy = std::clamp(static_cast<int>(std::floor((p.x[1] - m_ymin) * inv_dy)), 0, m_ny - 1);
                int cz = std::clamp(static_cast<int>(std::floor((p.x[2] - m_zmin) * inv_dz)), 0, m_nz - 1);
                size_t c_idx = (static_cast<size_t>(cx) * m_ny + cy) * m_nz + cz;
                MPMGridNode3D& cell = m_host_grid[c_idx];
                for (int s = 0; s < 8; ++s) {
                    int* slot_ptr = mpm_cell_slot_ptr(cell, s);
                    int expected = -1;
                    if (__atomic_compare_exchange_n(slot_ptr, &expected, static_cast<int>(i), false, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {
                        break;
                    }
                }
            }
        }

        const float cell_min_dx = std::min({m_dx, m_dy, m_dz});

        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < count; ++i) {
            const auto& p = m_host_particles[i];
            snap.points[i * 3 + 0] = static_cast<float>(p.x[0]);
            snap.points[i * 3 + 1] = static_cast<float>(p.x[1]);
            snap.points[i * 3 + 2] = static_cast<float>(p.x[2]);

            if (has_vel) {
                snap.vel[i * 3 + 0] = static_cast<float>(p.v[0]);
                snap.vel[i * 3 + 1] = static_cast<float>(p.v[1]);
                snap.vel[i * 3 + 2] = static_cast<float>(p.v[2]);
            }
            if (has_stress || has_pressure) {
                double mean_s = (p.sigma[0][0] + p.sigma[1][1] + p.sigma[2][2]) / 3.0;
                if (has_stress) {
                    double s00 = p.sigma[0][0] - mean_s;
                    double s11 = p.sigma[1][1] - mean_s;
                    double s22 = p.sigma[2][2] - mean_s;
                    double s01 = p.sigma[0][1];
                    double s12 = p.sigma[1][2];
                    double s20 = p.sigma[2][0];
                    snap.von_mises[i] = static_cast<float>(std::sqrt(1.5 * (s00*s00 + s11*s11 + s22*s22 + 2.0*(s01*s01 + s12*s12 + s20*s20))));
                }
                if (has_pressure) {
                    snap.pressure[i] = static_cast<float>(-mean_s);
                }
            }
            if (has_strain) snap.ep_bar[i] = static_cast<float>(p.ep_bar);
            if (has_damage) snap.damage[i] = static_cast<float>(p.damage);
            if (has_temp) snap.temp[i] = static_cast<float>(p.temperature);
            if (diag.failed) snap.failed_flag[i] = (p.has_failed || p.damage >= 0.99f) ? 1 : 0;
            if (diag.melted) {
                const MaterialTable3D* mt = (p.object_id >= 0 && p.object_id < static_cast<int>(m_material_tables.size()))
                    ? &m_material_tables[p.object_id] : nullptr;
                snap.melted_flag[i] = (mt && mt->T_melt > mt->T_room && p.temperature >= mt->T_melt) ? 1 : 0;
            }
            if (diag.jacobian) snap.jacobian[i] = (p.V0 > 1.0e-20f) ? static_cast<float>(p.V / p.V0) : 1.0f;
            if (has_object_id) snap.obj_id[i] = static_cast<uint8_t>(std::clamp(p.object_id, 0, 255));
            if (has_material_id) snap.material_id[i] = static_cast<uint8_t>(std::clamp(p.material_id, 0, 255));
            if (has_particle_density) {
                if (can_count_host) {
                    int cx = std::clamp(static_cast<int>(std::floor((p.x[0] - m_xmin) * inv_dx)), 0, m_nx - 1);
                    int cy = std::clamp(static_cast<int>(std::floor((p.x[1] - m_ymin) * inv_dy)), 0, m_ny - 1);
                    int cz = std::clamp(static_cast<int>(std::floor((p.x[2] - m_zmin) * inv_dz)), 0, m_nz - 1);
                    int ix_lo = std::max(0, cx - 1), ix_hi = std::min(m_nx - 1, cx + 1);
                    int iy_lo = std::max(0, cy - 1), iy_hi = std::min(m_ny - 1, cy + 1);
                    int iz_lo = std::max(0, cz - 1), iz_hi = std::min(m_nz - 1, cz + 1);

                    const int my_obj = p.object_id;
                    const bool my_failed = p.has_failed || (p.damage >= 0.99f);
                    const float dp_i = (p.lp[0] > 1.0e-9f) ? (2.0f * p.lp[0]) : (0.5f * cell_min_dx);

                    int neighbor_count = 1;
                    for (int ix = ix_lo; ix <= ix_hi; ++ix) {
                        for (int iy = iy_lo; iy <= iy_hi; ++iy) {
                            size_t row_base = (static_cast<size_t>(ix) * m_ny + iy) * m_nz;
                            for (int iz = iz_lo; iz <= iz_hi; ++iz) {
                                const MPMGridNode3D& cell = m_host_grid[row_base + iz];
                                for (int s = 0; s < 8; ++s) {
                                    int q = mpm_cell_slot_read(cell, s);
                                    if (q < 0) break;
                                    if (static_cast<size_t>(q) == i) continue;
                                    const auto& pq = m_host_particles[q];
                                    if (pq.object_id != my_obj) continue;
                                    const bool q_failed = pq.has_failed || (pq.damage >= 0.99f);
                                    if (my_failed != q_failed) continue;

                                    const float dp_q = (pq.lp[0] > 1.0e-9f) ? (2.0f * pq.lp[0]) : dp_i;
                                    const float r_cut = 1.80f * 0.5f * (dp_i + dp_q);
                                    const float dx_pq = p.x[0] - pq.x[0];
                                    const float dy_pq = p.x[1] - pq.x[1];
                                    const float dz_pq = p.x[2] - pq.x[2];
                                    if (dx_pq * dx_pq + dy_pq * dy_pq + dz_pq * dz_pq <= r_cut * r_cut) {
                                        ++neighbor_count;
                                    }
                                }
                            }
                        }
                    }
                    snap.particle_density[i] = static_cast<uint8_t>(std::clamp(neighbor_count, 1, 255));
                } else {
                    snap.particle_density[i] = 1;
                }
            }
        }

        if (can_count_host) {
            #pragma omp parallel for schedule(static)
            for (size_t n = 0; n < num_grid_nodes; ++n) {
                MPMGridNode3D& g = m_host_grid[n];
                g.dT_cond = 0.0f;
                g.q_fric = 0.0f;
                g.t_star = 0.0f;
                g.v_energetic = 0.0f;
                g.v_reacted = 0.0f;
                g.f_int[0] = 0.0f;
                g.f_int[1] = 0.0f;
                g.f_int[2] = 0.0f;
            }
        }
    }
    return snap;
}

void MPMSolver3DCUDA::syncGridToHost() {
    if (d_grid && m_allocated_grid_nodes > 0) {
        m_host_grid.resize(m_allocated_grid_nodes);
        cudaMemcpy(m_host_grid.data(), d_grid, m_allocated_grid_nodes * sizeof(MPMGridNode3D), cudaMemcpyDeviceToHost);
        if (m_sparse_grid_mode) {
            if (m_tile_hash_mask == 0u && d_tile_table) {
                size_t total_tiles = static_cast<size_t>(m_ntx) * m_nty * m_ntz;
                m_host_tile_table.resize(total_tiles);
                cudaMemcpy(m_host_tile_table.data(), d_tile_table, total_tiles * sizeof(int), cudaMemcpyDeviceToHost);
            } else if (m_tile_hash_mask != 0u && d_tile_hash_keys && d_tile_hash_vals && m_allocated_tile_hash_cap > 0) {
                m_host_tile_hash_keys.resize(m_allocated_tile_hash_cap);
                m_host_tile_hash_vals.resize(m_allocated_tile_hash_cap);
                cudaMemcpy(m_host_tile_hash_keys.data(), d_tile_hash_keys, m_allocated_tile_hash_cap * sizeof(uint64_t), cudaMemcpyDeviceToHost);
                cudaMemcpy(m_host_tile_hash_vals.data(), d_tile_hash_vals, m_allocated_tile_hash_cap * sizeof(int), cudaMemcpyDeviceToHost);
            }
            if (m_num_active_tiles > 0 && d_active_tiles) {
                m_host_active_tiles.resize(m_num_active_tiles);
                cudaMemcpy(m_host_active_tiles.data(), d_active_tiles, m_num_active_tiles * sizeof(int), cudaMemcpyDeviceToHost);
            } else {
                m_host_active_tiles.clear();
            }
        }
    }
}

void MPMSolver3DCUDA::uploadGridToDevice() {
    if (d_grid && !m_host_grid.empty()) {
        size_t num_grid_nodes = std::min(m_allocated_grid_nodes, m_host_grid.size());
        cudaMemcpy(d_grid, m_host_grid.data(), num_grid_nodes * sizeof(MPMGridNode3D), cudaMemcpyHostToDevice);
        storeFSIForces();
    }
}

void MPMSolver3DCUDA::clearGridDevice() {
    if (!d_grid) return;
    allocateActiveNodeBuffers();

    const bool bardenhagen = (m_contact_method == MPMContactMethod::MultiVelocityBardenhagen && d_mat_grid_buffer);
    const bool compact = bardenhagen && m_mat_grid_compact_layout;
    const MPMGridView3D gv = getDeviceGridView();
    const size_t num_nodes = m_allocated_grid_nodes;

        if (m_num_active_nodes > 0 && d_active_nodes) {
        int threads = 256;
        int blocks = (m_num_active_nodes + threads - 1) / threads;
        kernel_clear_active_nodes_3d<<<blocks, threads>>>(d_grid, d_active_nodes, m_num_active_nodes, gv);
        if (!m_sparse_grid_mode && d_dfgs_grid && m_allocated_dfgs_nodes >= num_nodes) {
            kernel_clear_dfgs_3d<<<blocks, threads>>>(d_dfgs_grid, d_active_nodes, m_num_active_nodes, gv);
        }
        if (compact) {
            // Every tagged node was appended to the active list on first touch, so resetting the
            // list restores all tags to EMPTY. Only the used slot prefix needs zeroing.
            if (d_mat_tag) {
                kernel_reset_mat_tags_3d<<<blocks, threads>>>(d_mat_tag, d_active_nodes, m_num_active_nodes, gv);
            }
            if (m_num_mat_slots > 0) {
                const size_t mat_nodes = m_mat_slot_capacity * static_cast<size_t>(m_mat_slot_materials);
                const size_t used_rows = static_cast<size_t>(m_num_mat_slots) * m_mat_slot_materials;
                float* base = reinterpret_cast<float*>(d_mat_grid_buffer);
                cudaMemsetAsync(base,                 0, used_rows * sizeof(float));     // m
                cudaMemsetAsync(base + mat_nodes,     0, used_rows * 3 * sizeof(float)); // p
                cudaMemsetAsync(base + 4 * mat_nodes, 0, used_rows * 3 * sizeof(float)); // f / v
                cudaMemsetAsync(base + 7 * mat_nodes, 0, used_rows * 3 * sizeof(float)); // dv
            }
        } else if (bardenhagen) {
            kernel_clear_active_mat_nodes_3d<<<blocks, threads>>>(
                d_mat_grid_m, d_mat_grid_p, d_mat_grid_f,
                d_mat_grid_dv,
                d_active_nodes, m_num_active_nodes,
                num_nodes, m_num_materials, gv);
        }
    } else {
        cudaMemsetAsync(d_grid, 0, num_nodes * sizeof(MPMGridNode3D));
        if (!m_sparse_grid_mode && d_dfgs_grid && m_allocated_dfgs_nodes > 0) {
            cudaMemsetAsync(d_dfgs_grid, 0, m_allocated_dfgs_nodes * sizeof(DFGSNode3D));
        }
        if (bardenhagen) {
            cudaMemsetAsync(d_mat_grid_buffer, 0, m_allocated_mat_grid_bytes);
        }
        if (compact && d_mat_tag) {
            cudaMemsetAsync(d_mat_tag, 0xFF, m_allocated_mat_tag_bytes);
        }
    }
    if (d_dfgs_any_split) {
        cudaMemcpyAsync(d_dfgs_any_split, kDfgsBoxInit, 14 * sizeof(int), cudaMemcpyHostToDevice);
    }
    if (d_num_active_nodes) {
        cudaMemsetAsync(d_num_active_nodes, 0, sizeof(int));
    }
    m_num_active_nodes = 0;
    m_num_mat_slots = 0;
}

void MPMSolver3DCUDA::launchParticleToGrid(int num_particles, bool use_bardenhagen) {
    if (num_particles <= 0) return;

    if (m_sparse_grid_mode) {
        activateSparseTilesDevice(num_particles, m_fsi_forces_active);
    }

    const int threads_per_block = 256;
    const int blocks_particles = (num_particles + threads_per_block - 1) / threads_per_block;
    const int bxl = static_cast<int>(m_bc_x_min), bxh = static_cast<int>(m_bc_x_max);
    const int byl = static_cast<int>(m_bc_y_min), byh = static_cast<int>(m_bc_y_max);
    const int bzl = static_cast<int>(m_bc_z_min), bzh = static_cast<int>(m_bc_z_max);
    const size_t num_nodes = m_allocated_grid_nodes;

    const bool dfgs_any = hasAnyCrackSplittingEnabled();
    if (dfgs_any) {
        if (m_sparse_grid_mode) {
            activateDFGSTilesDevice(num_particles);
        } else {
            ensureDFGSAllocated(num_nodes);
        }
    }
    const MPMGridView3D gv = getDeviceGridView();
    DFGSNode3D* dfgs_ptr = (dfgs_any && (!m_sparse_grid_mode || m_num_dfgs_tiles > 0)) ? d_dfgs_grid : nullptr;
    int* dfgs_box_ptr = (dfgs_ptr != nullptr) ? d_dfgs_any_split : nullptr;

    const TLMPMParticleState3D* tl_ptr = nullptr;
    if (hasAnyTLMPM()) {
        ensureTLMPMInitializedDevice();
        if (d_tl_particles && d_tl_ref_grid && d_tl_bodies && m_allocated_tl_ref_nodes > 0) {
            const int blocks_ref = (static_cast<int>(m_allocated_tl_ref_nodes) + threads_per_block - 1) / threads_per_block;
            const float avg_m_tl = (m_host_particles.empty()
                ? std::max(1.0e-12f, m_cached_first_particle_mass)
                : std::max(1.0e-12f, m_host_particles[0].m));
            cudaMemsetAsync(d_tl_ref_grid, 0, m_allocated_tl_ref_nodes * sizeof(TLMPMRefNode3D));
            TLMPMDFGSNode3D* tl_dfgs_ptr = nullptr;
            if (dfgs_any) {
                if (!d_tl_dfgs) {
                    CUDA_CHECK_ALLOC(cudaMalloc(&d_tl_dfgs, m_allocated_tl_ref_nodes * sizeof(TLMPMDFGSNode3D)), "Allocating d_tl_dfgs");
                }
                cudaMemsetAsync(d_tl_dfgs, 0, m_allocated_tl_ref_nodes * sizeof(TLMPMDFGSNode3D));
                kernel_tl_dfgs_scatter_damage_3d<<<blocks_particles, threads_per_block>>>(
                    d_soa, num_particles, d_tl_bodies, d_tl_particles, d_tl_dfgs,
                    m_dx, m_dy, m_dz, static_cast<int>(m_transfer_scheme),
                    m_enable_crack_splitting, d_material_tables);
                kernel_tl_dfgs_damage_grad_3d<<<blocks_ref, threads_per_block>>>(
                    d_tl_bodies, static_cast<int>(m_allocated_tl_bodies), d_tl_dfgs,
                    static_cast<int>(m_allocated_tl_ref_nodes), m_dx, m_dy, m_dz);
                kernel_tl_dfgs_compute_planes_3d<<<blocks_ref, threads_per_block>>>(
                    d_tl_bodies, static_cast<int>(m_allocated_tl_bodies), d_tl_dfgs,
                    static_cast<int>(m_allocated_tl_ref_nodes));
                tl_dfgs_ptr = d_tl_dfgs;
            }
            kernel_tl_p2g_ref_3d<<<blocks_particles, threads_per_block>>>(
                d_soa, num_particles, d_tl_bodies, d_tl_particles, d_tl_ref_grid, tl_dfgs_ptr,
                m_dx, m_dy, m_dz, static_cast<int>(m_transfer_scheme),
                static_cast<int>(m_velocity_scheme), d_material_tables);
            kernel_tl_compute_ref_accel_3d<<<blocks_ref, threads_per_block>>>(
                d_tl_ref_grid, static_cast<int>(m_allocated_tl_ref_nodes), avg_m_tl);
            tl_ptr = d_tl_particles;
            if (!d_tl_spatial_mp || m_allocated_tl_spatial_nodes < num_nodes) {
                if (d_tl_spatial_mp) cudaFree(d_tl_spatial_mp);
                d_tl_spatial_mp = nullptr;
                m_allocated_tl_spatial_nodes = 0;
                CUDA_CHECK_ALLOC(cudaMalloc(&d_tl_spatial_mp, num_nodes * 8 * sizeof(float)), "Allocating d_tl_spatial_mp");
                m_allocated_tl_spatial_nodes = num_nodes;
            }
            cudaMemsetAsync(d_tl_spatial_mp, 0, num_nodes * 8 * sizeof(float));
        }
    }

    // Layout safety net: the setters keep the layout in sync, but never scatter with a stale one.
    if (use_bardenhagen && m_mat_grid_compact_layout != isCompactMultiMaterialStorageActive()) {
        allocateMatGridBuffers(num_nodes, m_num_materials);
    }
    const bool compact = use_bardenhagen && m_mat_grid_compact_layout && d_mat_tag && d_mat_slot_counters;

    auto ensure_mat_tl_mp = [&](size_t needed_entries, size_t zero_entries) -> float* {
        if (!tl_ptr || !use_bardenhagen || needed_entries == 0) return nullptr;
        if (!d_mat_tl_mp || m_allocated_mat_tl_entries < needed_entries) {
            if (d_mat_tl_mp) cudaFree(d_mat_tl_mp);
            d_mat_tl_mp = nullptr;
            m_allocated_mat_tl_entries = 0;
            CUDA_CHECK_ALLOC(cudaMalloc(&d_mat_tl_mp, needed_entries * 8 * sizeof(float)), "Allocating d_mat_tl_mp");
            m_allocated_mat_tl_entries = needed_entries;
        }
        if (zero_entries > 0) {
            cudaMemsetAsync(d_mat_tl_mp, 0, zero_entries * 8 * sizeof(float));
        }
        return d_mat_tl_mp;
    };

    if (!compact) {
        const size_t dense_entries = use_bardenhagen ? (static_cast<size_t>(std::max(1, m_num_materials)) * num_nodes) : 0;
        float* mat_tl_ptr = ensure_mat_tl_mp(dense_entries, dense_entries);
        kernel_p2g_3d<MPM_P2G_SCATTER><<<blocks_particles, threads_per_block>>>(
            d_soa, num_particles,
            d_grid, m_nx, m_ny, m_nz,
            m_dx, m_dy, m_dz, static_cast<int>(m_transfer_scheme),
            m_xmin, m_ymin, m_zmin,
            d_active_nodes, d_num_active_nodes,
            d_material_tables,
            use_bardenhagen ? d_mat_grid_m : nullptr,
            use_bardenhagen ? d_mat_grid_p : nullptr,
            use_bardenhagen ? d_mat_grid_f : nullptr,
            m_num_materials,
            bxl, bxh, byl, byh, bzl, bzh,
            nullptr, nullptr,
            gv, num_nodes, dfgs_ptr, m_enable_crack_splitting, tl_ptr,
            tl_ptr ? d_tl_spatial_mp : nullptr, mat_tl_ptr,
            dfgs_box_ptr);
        if (d_num_active_nodes) {
            cudaMemcpy(&m_num_active_nodes, d_num_active_nodes, sizeof(int), cudaMemcpyDeviceToHost);
        }
        return;
    }

    // Pass 1: tag nodes with their contributing material(s) and build the active-node list.
    kernel_p2g_3d<MPM_P2G_TAG><<<blocks_particles, threads_per_block>>>(
        d_soa, num_particles,
        d_grid, m_nx, m_ny, m_nz,
        m_dx, m_dy, m_dz, static_cast<int>(m_transfer_scheme),
        m_xmin, m_ymin, m_zmin,
        d_active_nodes, d_num_active_nodes,
        d_material_tables,
        d_mat_grid_m, d_mat_grid_p, d_mat_grid_f,
        m_num_materials,
        bxl, bxh, byl, byh, bzl, bzh,
        d_mat_tag, d_mat_slot_counters,
        gv, num_nodes);
    if (d_num_active_nodes) {
        cudaMemcpy(&m_num_active_nodes, d_num_active_nodes, sizeof(int), cudaMemcpyDeviceToHost);
    }

    // Pass 2: hand out compact slots to multi-material nodes (grow geometrically on overflow).
    int h_counters[2] = {0, 0};
    for (;;) {
        cudaMemset(d_mat_slot_counters, 0, 2 * sizeof(int));
        if (m_num_active_nodes > 0) {
            int blocks_active = (m_num_active_nodes + threads_per_block - 1) / threads_per_block;
            kernel_assign_mat_slots_3d<<<blocks_active, threads_per_block>>>(
                d_mat_tag, d_active_nodes, m_num_active_nodes, m_num_materials,
                d_mat_slot_counters, static_cast<int>(m_mat_slot_capacity), gv);
        }
        cudaMemcpy(h_counters, d_mat_slot_counters, 2 * sizeof(int), cudaMemcpyDeviceToHost);
        if (h_counters[0] < 0) {
            throw std::runtime_error("[MPM3D-CUDA] Compact multi-material slot counter overflow");
        }
        const size_t needed = static_cast<size_t>(h_counters[0]);
        if (needed <= m_mat_slot_capacity) break;

        size_t new_cap = std::max(needed + needed / 2, m_mat_slot_capacity + m_mat_slot_capacity / 2);
        new_cap = std::max(std::min(new_cap, num_nodes), needed);
        const size_t bytes_per_slot = static_cast<size_t>(std::max(1, m_num_materials)) * 10ULL * sizeof(float);
        if (d_mat_grid_buffer) {
            cudaFree(d_mat_grid_buffer);
            d_mat_grid_buffer = nullptr;
            m_allocated_mat_grid_bytes = 0;
        }
        size_t free_vram = 0, total_vram = 0;
        if (cudaMemGetInfo(&free_vram, &total_vram) == cudaSuccess) {
            constexpr size_t kPreferredHeadroomBytes = 256ULL * 1024ULL * 1024ULL;
            constexpr size_t kMinHeadroomBytes = 96ULL * 1024ULL * 1024ULL;
            if (new_cap * bytes_per_slot + kPreferredHeadroomBytes > free_vram) {
                size_t usable_vram = (free_vram > kPreferredHeadroomBytes)
                    ? (free_vram - kPreferredHeadroomBytes)
                    : ((free_vram > kMinHeadroomBytes) ? (free_vram - kMinHeadroomBytes) : 0);
                size_t max_affordable_slots = usable_vram / bytes_per_slot;
                if (max_affordable_slots >= needed) {
                    size_t min_viable = std::min(num_nodes, needed + std::max<size_t>(1024, needed / 20));
                    new_cap = std::min(max_affordable_slots, std::max(min_viable, std::min(new_cap, max_affordable_slots)));
                }
            }
        }
        std::cerr << "[MPM3D-CUDA] Growing compact multi-material slot buffer: "
                  << m_mat_slot_capacity << " -> " << new_cap << " slots ("
                  << needed << " multi-material nodes, "
                  << (new_cap * bytes_per_slot) / (1024.0 * 1024.0)
                  << " MiB)" << std::endl;
        // Tags of this step are kept: the assignment pass re-labels every multi-material node.
        allocateMatSlotBuffer(new_cap, m_num_materials);
    }
    m_num_mat_slots = h_counters[0];

    const size_t compact_cap_entries = m_mat_slot_capacity * static_cast<size_t>(std::max(1, m_num_materials));
    const size_t compact_used_entries = static_cast<size_t>(std::max(0, m_num_mat_slots)) * static_cast<size_t>(std::max(1, m_num_materials));
    float* mat_tl_ptr = ensure_mat_tl_mp(compact_cap_entries, compact_used_entries);

    // Pass 3: scatter. Single-material nodes use the global node; multi-material nodes use slots.
    kernel_p2g_3d<MPM_P2G_SCATTER><<<blocks_particles, threads_per_block>>>(
        d_soa, num_particles,
        d_grid, m_nx, m_ny, m_nz,
        m_dx, m_dy, m_dz, static_cast<int>(m_transfer_scheme),
        m_xmin, m_ymin, m_zmin,
        nullptr, nullptr,   // active list already built by the tag pass
        d_material_tables,
        d_mat_grid_m, d_mat_grid_p, d_mat_grid_f,
        m_num_materials,
        bxl, bxh, byl, byh, bzl, bzh,
        d_mat_tag, d_mat_slot_counters,
        gv, num_nodes, dfgs_ptr, m_enable_crack_splitting, tl_ptr,
        tl_ptr ? d_tl_spatial_mp : nullptr, mat_tl_ptr,
        dfgs_box_ptr);

    // Fail loudly if the tag and scatter passes disagreed (would otherwise lose material mass).
    cudaMemcpy(h_counters, d_mat_slot_counters, 2 * sizeof(int), cudaMemcpyDeviceToHost);
    if (h_counters[1] != 0) {
        std::string msg = "[MPM3D-CUDA] Compact multi-material P2G consistency failure: " +
                          std::to_string(h_counters[1]) +
                          " particle-node contributions had no material storage. Aborting step.";
        std::cerr << msg << std::endl;
        throw std::runtime_error(msg);
    }
}

void MPMSolver3DCUDA::particleToGridOnly() {
    if (m_host_particles.empty() && m_num_active_particles == 0) return;
    if (m_device_dirty) syncToDevice();

    size_t num_particles = (m_num_active_particles > 0) ? m_num_active_particles : m_host_particles.size();
    if (num_particles == 0) return;

    // New FSI step: allow inactive sparse tiles from the previous step to be reclaimed
    m_fsi_forces_active = false;

    // Zero the active grid neighborhoods
    clearGridDevice();

    bool use_bardenhagen = (m_contact_method == MPMContactMethod::MultiVelocityBardenhagen && d_mat_grid_buffer != nullptr);

    // Run P2G only (also refreshes m_num_active_nodes and active sparse tiles)
    launchParticleToGrid(static_cast<int>(num_particles), use_bardenhagen);

    // Download grid to host so FSI forces can be injected into m_host_grid
    syncGridToHost();
}

void MPMSolver3DCUDA::particleToGridDeviceOnly() {
    if (m_host_particles.empty() && m_num_active_particles == 0) return;
    if (m_device_dirty) syncToDevice();

    size_t num_particles = (m_num_active_particles > 0) ? m_num_active_particles : m_host_particles.size();
    if (num_particles == 0) return;

    // New FSI step: allow inactive sparse tiles from the previous step to be reclaimed
    m_fsi_forces_active = false;

    // Zero the active grid neighborhoods
    clearGridDevice();

    bool use_bardenhagen = (m_contact_method == MPMContactMethod::MultiVelocityBardenhagen && d_mat_grid_buffer != nullptr);

    // Run P2G entirely on GPU (only the small active-count / slot-count readbacks)
    launchParticleToGrid(static_cast<int>(num_particles), use_bardenhagen);
}

float MPMSolver3DCUDA::computeStepSize(float cfl) {
    size_t num_particles = (m_num_active_particles > 0) ? m_num_active_particles : m_host_particles.size();
    if (num_particles == 0) return 1.0e-4f;

    if (m_device_dirty) syncToDevice();
    allocateDeviceMemory();
    if (!d_soa_buffer || !d_max_v_buf) return 1.0e-4f;

    float init_max_speed = 100.0f;
    union { float f; int i; } u_init, u_res;
    u_init.f = init_max_speed;
    int init_int = u_init.i;

    cudaMemcpyAsync(d_max_v_buf, &init_int, sizeof(int), cudaMemcpyHostToDevice, 0);

    int threads = 256;
    int blocks = (static_cast<int>(num_particles) + threads - 1) / threads;
    kernel_compute_max_speed<<<blocks, threads, threads * sizeof(float)>>>(d_soa, static_cast<int>(num_particles), d_max_v_buf, d_material_tables);

    if (m_step_count == 0 || !d_max_v_pinned) {
        int result_int = 0;
        cudaMemcpy(&result_int, d_max_v_buf, sizeof(int), cudaMemcpyDeviceToHost);
        u_res.i = result_int;
        if (d_max_v_pinned) {
            d_max_v_pinned[0] = result_int;
            d_max_v_pinned[1] = result_int;
        }
    } else {
        int buf_idx = m_step_count % 2;
        cudaMemcpyAsync(&d_max_v_pinned[buf_idx], d_max_v_buf, sizeof(int), cudaMemcpyDeviceToHost, 0);

        int prev_idx = (m_step_count - 1) % 2;
        int result_int = d_max_v_pinned[prev_idx];
        if (result_int == 0) result_int = init_int;
        u_res.i = result_int;
    }

    float max_speed = u_res.f;
    if (std::isnan(max_speed) || std::isinf(max_speed) || max_speed < 1.0f) max_speed = 100.0f;

    float min_h = std::min({m_dx, m_dy, m_dz});
    float dt_crit = min_h / max_speed;
    float stability_factor = 1.0f / std::sqrt(3.0f); // 3D Courant stability factor (~0.577)
    m_cached_dt = std::max(1.0e-8f, cfl * stability_factor * dt_crit);
    m_last_v_max = max_speed;
    m_last_cfl = cfl;
    m_dt_calc_counter++;
    return m_cached_dt;
}

__global__ void kernel_restore_grid_mass_momentum(MPMGridNode3D* grid, const MPMGridNode3D* grid_n, int num_nodes) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_nodes) return;
    grid[idx].m = grid_n[idx].m;
    grid[idx].p[0] = grid_n[idx].p[0];
    grid[idx].p[1] = grid_n[idx].p[1];
    grid[idx].p[2] = grid_n[idx].p[2];
}

// Kernel: Restore per-node f_ext from a flat FSI force buffer after P2G resets the grid
__global__ void kernel_restore_fsi_forces(MPMGridNode3D* grid, const float* d_f_ext_fsi, int num_nodes) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_nodes) return;
    grid[idx].f_ext[0] = d_f_ext_fsi[idx * 3 + 0];
    grid[idx].f_ext[1] = d_f_ext_fsi[idx * 3 + 1];
    grid[idx].f_ext[2] = d_f_ext_fsi[idx * 3 + 2];
}

// Kernel: Apply external gravity body force to grid nodes (f_ext += m * g)
__global__ void kernel_apply_gravity_to_grid(MPMGridNode3D* grid, int num_nodes, float gx, float gy, float gz) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_nodes) return;
    MPMGridNode3D& node = grid[idx];
    if (node.m > MPMGridNode3D::MIN_MASS) {
        node.f_ext[0] += node.m * gx;
        node.f_ext[1] += node.m * gy;
        node.f_ext[2] += node.m * gz;
    }
}

// Kernel: Write per-node f_ext into the FSI force buffer (stores from grid → buffer)
__global__ void kernel_store_fsi_forces(const MPMGridNode3D* grid, float* d_f_ext_fsi, int num_nodes) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_nodes) return;
    d_f_ext_fsi[idx * 3 + 0] = grid[idx].f_ext[0];
    d_f_ext_fsi[idx * 3 + 1] = grid[idx].f_ext[1];
    d_f_ext_fsi[idx * 3 + 2] = grid[idx].f_ext[2];
}

void MPMSolver3DCUDA::storeFSIForces() {
    if (!d_grid) return;
    size_t num_nodes = (m_allocated_grid_nodes > 0) ? m_allocated_grid_nodes : (static_cast<size_t>(m_nx) * m_ny * m_nz);
    size_t buf_size = num_nodes * 3;
    if (!d_f_ext_fsi || m_allocated_f_ext_fsi < buf_size) {
        if (d_f_ext_fsi) cudaFree(d_f_ext_fsi);
        CUDA_CHECK_ALLOC(cudaMalloc(&d_f_ext_fsi, buf_size * sizeof(float)), "Allocating d_f_ext_fsi");
        m_allocated_f_ext_fsi = buf_size;
    }
    int threads = 256;
    int blocks = (static_cast<int>(num_nodes) + threads - 1) / threads;
    kernel_store_fsi_forces<<<blocks, threads>>>(d_grid, d_f_ext_fsi, static_cast<int>(num_nodes));
    m_fsi_forces_active = true;
}

void MPMSolver3DCUDA::clearFSIForces() {
    if (d_f_ext_fsi && m_allocated_f_ext_fsi > 0) {
        cudaMemset(d_f_ext_fsi, 0, m_allocated_f_ext_fsi * sizeof(float));
    }
    m_fsi_forces_active = false;
}

__global__ void kernel_scatter_particle_forces_to_grid_3d(
    MPMGridNode3D* grid,
    const float* d_part_forces_xyz,
    MPMParticle3DSoA soa,
    int num_particles,
    const MaterialTable3D* d_mat_tables,
    int nx, int ny, int nz,
    float dx, float dy, float dz,
    float xmin, float ymin, float zmin,
    int transfer_scheme,
    int bc_x_min, int bc_x_max,
    int bc_y_min, int bc_y_max,
    int bc_z_min, int bc_z_max,
    MPMGridView3D gv
) {
    int p_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (p_idx >= num_particles || !d_part_forces_xyz) return;
    if ((soa.state && soa.state[p_idx] == 2) || soa.m[p_idx] <= 0.0f) return;

    float Fx = d_part_forces_xyz[p_idx * 3 + 0];
    float Fy = d_part_forces_xyz[p_idx * 3 + 1];
    float Fz = d_part_forces_xyz[p_idx * 3 + 2];
    if (fabsf(Fx) + fabsf(Fy) + fabsf(Fz) <= 1.0e-18f) return;

    int obj_id = soa.object_id[p_idx];
    const MaterialTable3D& mat = d_mat_tables[obj_id];
    int eff_transfer_scheme = (mat.transfer_scheme >= 0) ? mat.transfer_scheme : transfer_scheme;

    float px = soa.x[0][p_idx] - xmin;
    float py = soa.x[1][p_idx] - ymin;
    float pz = soa.x[2][p_idx] - zmin;
    int base_i = static_cast<int>(floorf(px / dx));
    int base_j = static_cast<int>(floorf(py / dy));
    int base_k = static_cast<int>(floorf(pz / dz));

    if (eff_transfer_scheme == 3) {
        float inv_dx = 1.0f / dx, inv_dy = 1.0f / dy, inv_dz = 1.0f / dz;
        float local_w_sum = 0.0f;
        for (int oi = -2; oi <= 2; ++oi) {
            int raw_i = base_i + oi, i = raw_i; float sx = 1.0f;
            if (!resolve_ghost_node_3d(i, sx, nx, bc_x_min, bc_x_max)) continue;
            float rxn = ((static_cast<float>(raw_i) + 0.5f) * dx - px) * inv_dx;
            for (int oj = -2; oj <= 2; ++oj) {
                int raw_j = base_j + oj, j = raw_j; float sy = 1.0f;
                if (!resolve_ghost_node_3d(j, sy, ny, bc_y_min, bc_y_max)) continue;
                float ryn = ((static_cast<float>(raw_j) + 0.5f) * dy - py) * inv_dy;
                for (int ok = -2; ok <= 2; ++ok) {
                    int raw_k = base_k + ok, k = raw_k; float sz = 1.0f;
                    if (!resolve_ghost_node_3d(k, sz, nz, bc_z_min, bc_z_max)) continue;
                    float rzn = ((static_cast<float>(raw_k) + 0.5f) * dz - pz) * inv_dz;
                    float r_norm = sqrtf(rxn * rxn + ryn * ryn + rzn * rzn);
                    if (r_norm >= 2.0f) continue;
                    float w = evalWendland_C2_dev(r_norm, 2.0f);
                    if (w >= 1.0e-7f) local_w_sum += w;
                }
            }
        }
        if (local_w_sum <= 1.0e-7f) return;
        float inv_w_sum = 1.0f / local_w_sum;
        for (int oi = -2; oi <= 2; ++oi) {
            int raw_i = base_i + oi, i = raw_i; float sx = 1.0f;
            if (!resolve_ghost_node_3d(i, sx, nx, bc_x_min, bc_x_max)) continue;
            float rxn = ((static_cast<float>(raw_i) + 0.5f) * dx - px) * inv_dx;
            for (int oj = -2; oj <= 2; ++oj) {
                int raw_j = base_j + oj, j = raw_j; float sy = 1.0f;
                if (!resolve_ghost_node_3d(j, sy, ny, bc_y_min, bc_y_max)) continue;
                float ryn = ((static_cast<float>(raw_j) + 0.5f) * dy - py) * inv_dy;
                for (int ok = -2; ok <= 2; ++ok) {
                    int raw_k = base_k + ok, k = raw_k; float sz = 1.0f;
                    if (!resolve_ghost_node_3d(k, sz, nz, bc_z_min, bc_z_max)) continue;
                    float rzn = ((static_cast<float>(raw_k) + 0.5f) * dz - pz) * inv_dz;
                    float r_norm = sqrtf(rxn * rxn + ryn * ryn + rzn * rzn);
                    if (r_norm >= 2.0f) continue;
                    float w = evalWendland_C2_dev(r_norm, 2.0f);
                    if (w < 1.0e-7f) continue;
                    float weight = w * inv_w_sum;
                    const long long slot_ll = (gv.nx > 0) ? gv.slotIndex(i, j, k) : static_cast<long long>((static_cast<size_t>(i) * ny + j) * nz + k);
                    if (slot_ll < 0) continue;
                    atomicAdd(&grid[slot_ll].f_ext[0], sx * weight * Fx);
                    atomicAdd(&grid[slot_ll].f_ext[1], sy * weight * Fy);
                    atomicAdd(&grid[slot_ll].f_ext[2], sz * weight * Fz);
                }
            }
        }
    } else if (eff_transfer_scheme == 4) {
        float Sx_arr[5], Sy_arr[5], Sz_arr[5];
        for (int o = -2; o <= 2; ++o) {
            Sx_arr[o + 2] = evalCubicBSpline_S_dev(px, (static_cast<float>(base_i + o) + 0.5f) * dx, dx);
            Sy_arr[o + 2] = evalCubicBSpline_S_dev(py, (static_cast<float>(base_j + o) + 0.5f) * dy, dy);
            Sz_arr[o + 2] = evalCubicBSpline_S_dev(pz, (static_cast<float>(base_k + o) + 0.5f) * dz, dz);
        }
        for (int oi = -2; oi <= 2; ++oi) {
            int i = base_i + oi; float sx = 1.0f;
            if (!resolve_ghost_node_3d(i, sx, nx, bc_x_min, bc_x_max)) continue;
            float Sx = Sx_arr[oi + 2]; if (fabsf(Sx) < 1.0e-9f) continue;
            for (int oj = -2; oj <= 2; ++oj) {
                int j = base_j + oj; float sy = 1.0f;
                if (!resolve_ghost_node_3d(j, sy, ny, bc_y_min, bc_y_max)) continue;
                float Sy = Sy_arr[oj + 2]; if (fabsf(Sy) < 1.0e-9f) continue;
                for (int ok = -2; ok <= 2; ++ok) {
                    int k = base_k + ok; float sz = 1.0f;
                    if (!resolve_ghost_node_3d(k, sz, nz, bc_z_min, bc_z_max)) continue;
                    float Sz = Sz_arr[ok + 2]; if (fabsf(Sz) < 1.0e-9f) continue;
                    float weight = Sx * Sy * Sz;
                    if (weight < 1.0e-9f) continue;
                    const long long slot_ll = (gv.nx > 0) ? gv.slotIndex(i, j, k) : static_cast<long long>((static_cast<size_t>(i) * ny + j) * nz + k);
                    if (slot_ll < 0) continue;
                    atomicAdd(&grid[slot_ll].f_ext[0], sx * weight * Fx);
                    atomicAdd(&grid[slot_ll].f_ext[1], sy * weight * Fy);
                    atomicAdd(&grid[slot_ll].f_ext[2], sz * weight * Fz);
                }
            }
        }
    } else {
        float lp_x = soa.lp[0] ? soa.lp[0][p_idx] : (0.25f * dx);
        float lp_y = soa.lp[1] ? soa.lp[1][p_idx] : (0.25f * dy);
        float lp_z = soa.lp[2] ? soa.lp[2][p_idx] : (0.25f * dz);
        float Sx_arr[4], Sy_arr[4], Sz_arr[4];
        #pragma unroll
        for (int o = -1; o <= 2; ++o) {
            float nx_v = (static_cast<float>(base_i + o) + 0.5f) * dx;
            float ny_v = (static_cast<float>(base_j + o) + 0.5f) * dy;
            float nz_v = (static_cast<float>(base_k + o) + 0.5f) * dz;
            if (eff_transfer_scheme == 1) {
                Sx_arr[o + 1] = evalGIMP_S_dev(px, nx_v, dx, lp_x);
                Sy_arr[o + 1] = evalGIMP_S_dev(py, ny_v, dy, lp_y);
                Sz_arr[o + 1] = evalGIMP_S_dev(pz, nz_v, dz, lp_z);
            } else if (eff_transfer_scheme == 2) {
                Sx_arr[o + 1] = evalBSpline_S_dev(px, nx_v, dx);
                Sy_arr[o + 1] = evalBSpline_S_dev(py, ny_v, dy);
                Sz_arr[o + 1] = evalBSpline_S_dev(pz, nz_v, dz);
            } else {
                Sx_arr[o + 1] = evalLinear_S_dev(px, nx_v, dx);
                Sy_arr[o + 1] = evalLinear_S_dev(py, ny_v, dy);
                Sz_arr[o + 1] = evalLinear_S_dev(pz, nz_v, dz);
            }
        }
        const bool is_std = (eff_transfer_scheme == 0);
        for (int oi = -1; oi <= 2; ++oi) {
            int i = base_i + oi; float sx = 1.0f;
            if (!resolve_ghost_node_3d(i, sx, nx, bc_x_min, bc_x_max)) continue;
            float Sx = Sx_arr[oi + 1]; if (fabsf(Sx) < 1.0e-9f) continue;
            for (int oj = -1; oj <= 2; ++oj) {
                int j = base_j + oj; float sy = 1.0f;
                if (!resolve_ghost_node_3d(j, sy, ny, bc_y_min, bc_y_max)) continue;
                float Sy = Sy_arr[oj + 1]; if (fabsf(Sy) < 1.0e-9f) continue;
                for (int ok = -1; ok <= 2; ++ok) {
                    int k = base_k + ok; float sz = 1.0f;
                    if (!resolve_ghost_node_3d(k, sz, nz, bc_z_min, bc_z_max)) continue;
                    float Sz = Sz_arr[ok + 1]; if (fabsf(Sz) < 1.0e-9f) continue;
                    float weight = Sx * Sy * Sz;
                    if (is_std ? (weight <= 0.0f) : (weight < 1.0e-9f)) continue;
                    const long long slot_ll = (gv.nx > 0) ? gv.slotIndex(i, j, k) : static_cast<long long>((static_cast<size_t>(i) * ny + j) * nz + k);
                    if (slot_ll < 0) continue;
                    atomicAdd(&grid[slot_ll].f_ext[0], sx * weight * Fx);
                    atomicAdd(&grid[slot_ll].f_ext[1], sy * weight * Fy);
                    atomicAdd(&grid[slot_ll].f_ext[2], sz * weight * Fz);
                }
            }
        }
    }
}

void MPMSolver3DCUDA::scatterParticleForcesToGridGPU(const float* d_part_forces_xyz, size_t num_particles) {
    if (!d_grid || !d_part_forces_xyz || num_particles == 0) return;
    int np = static_cast<int>(std::min(num_particles, getParticleCount()));
    if (np <= 0) return;
    int threads = 256;
    int blocks = (np + threads - 1) / threads;
    kernel_scatter_particle_forces_to_grid_3d<<<blocks, threads>>>(
        d_grid,
        d_part_forces_xyz,
        d_soa,
        np,
        d_material_tables,
        m_nx, m_ny, m_nz,
        m_dx, m_dy, m_dz,
        m_xmin, m_ymin, m_zmin,
        static_cast<int>(m_transfer_scheme),
        static_cast<int>(m_bc_x_min), static_cast<int>(m_bc_x_max),
        static_cast<int>(m_bc_y_min), static_cast<int>(m_bc_y_max),
        static_cast<int>(m_bc_z_min), static_cast<int>(m_bc_z_max),
        getDeviceGridView()
    );
    CUDA_CHECK_ALLOC(cudaGetLastError(), "kernel_scatter_particle_forces_to_grid_3d launch");
}

// =============================================================================
// Zonal FV -> MPM exterior traction (overlapping Schwarz coupling)
// -----------------------------------------------------------------------------
// The MPM sleeve occupies r < R_outer. Without an exterior contribution, the stress
// divergence at its boundary nodes is unbalanced and the outer face behaves as a
// traction-free (vacuum) surface: incoming compression reflects as tension.
//
// Here the region just outside the sleeve is represented by ghost material points
// carrying the FV pressure, sigma_g = -p_FV * I. Their internal-force contribution
//
//     f_i += - V_g * sigma_g . grad N_i(x_g) = V_g * p_FV * grad N_i(x_g)
//
// is computed with exactly the same shape functions as kernel_p2g_3d. Hence, for a
// uniform pressure field, sum over (particles + ghosts) of V * grad N_i = 0 at every
// node, and the boundary node force vanishes identically (no artificial free surface).
// Ghost points carry the FV density and velocity, so they also add mass, momentum and
// mass-weighted pressure to boundary nodes: the boundary nodes then hold their full mass
// and the interface presents the impedance rho * c of the continuing water (a pressure-only
// ghost leaves boundary nodes at partial mass, which over-accelerates them and makes the
// interface acoustically soft). Contributions go only to nodes that already carry particle
// mass (node.m > MIN_MASS), so the active-node list is unchanged and nothing accumulates on
// inactive nodes. Sub-points are placed on a 2 x 2 x 2 lattice per cell (spacing dx/2,
// matching the ppc = 8 Cartesian particle lattice) and are kept only where the sleeve
// has no material, i.e. r >= R_outer or z > clip_z_max, and z >= clip_z_min (below the
// seabed clip the soil MPM / FEM own the region).
// =============================================================================
__device__ inline void zonal_ghost_scatter_force(
    MPMGridNode3D* grid, int nx, int ny, int nz, float dx, float dy, float dz,
    int scheme, float px, float py, float pz,
    float Vg, float pg, float rhog, float ugx, float ugy, float ugz,
    MPMGridView3D gv = {})
{
    // Ghost material point: volume Vg, pressure pg, density rhog, velocity ug (from FV)
    const float Vp_times_p = Vg * pg;
    const float mg = rhog * Vg;
    int base_i = static_cast<int>(floorf(px / dx));
    int base_j = static_cast<int>(floorf(py / dy));
    int base_k = static_cast<int>(floorf(pz / dz));

    if (scheme == 3) {
        // Radial MLS (Wendland C2 with ellipsoidal cell-metric normalization), matching kernel_p2g_3d scheme 3
        float inv_dx = 1.0f / dx, inv_dy = 1.0f / dy, inv_dz = 1.0f / dz;
        float w_sum = 0.0f, sx = 0.0f, sy = 0.0f, sz = 0.0f;
        float sxx = 0.0f, sxy = 0.0f, sxz = 0.0f, syy = 0.0f, syz = 0.0f, szz = 0.0f;
        for (int oi = -2; oi <= 2; ++oi) {
            int i = base_i + oi; if (i < 0 || i >= nx) continue;
            float ddx = (static_cast<float>(i) + 0.5f) * dx - px;
            for (int oj = -2; oj <= 2; ++oj) {
                int j = base_j + oj; if (j < 0 || j >= ny) continue;
                float ddy = (static_cast<float>(j) + 0.5f) * dy - py;
                for (int ok = -2; ok <= 2; ++ok) {
                    int k = base_k + ok; if (k < 0 || k >= nz) continue;
                    float ddz = (static_cast<float>(k) + 0.5f) * dz - pz;
                    float rxn = ddx * inv_dx, ryn = ddy * inv_dy, rzn = ddz * inv_dz;
                    float r_norm = sqrtf(rxn * rxn + ryn * ryn + rzn * rzn);
                    if (r_norm >= 2.0f) continue;
                    float w = evalWendland_C2_dev(r_norm, 2.0f);
                    if (w < 1.0e-7f) continue;
                    w_sum += w; sx += w * ddx; sy += w * ddy; sz += w * ddz;
                    sxx += w * ddx * ddx; sxy += w * ddx * ddy; sxz += w * ddx * ddz;
                    syy += w * ddy * ddy; syz += w * ddy * ddz; szz += w * ddz * ddz;
                }
            }
        }
        if (w_sum <= 1.0e-7f) return;
        float iw = 1.0f / w_sum;
        float ddxc = sx * iw, ddyc = sy * iw, ddzc = sz * iw;
        float D00_raw = sxx * iw - ddxc * ddxc, D01_raw = sxy * iw - ddxc * ddyc, D02_raw = sxz * iw - ddxc * ddzc;
        float D11_raw = syy * iw - ddyc * ddyc, D12_raw = syz * iw - ddyc * ddzc, D22_raw = szz * iw - ddzc * ddzc;
        float D00 = D00_raw * inv_dx * inv_dx, D01 = D01_raw * inv_dx * inv_dy, D02 = D02_raw * inv_dx * inv_dz;
        float D11 = D11_raw * inv_dy * inv_dy, D12 = D12_raw * inv_dy * inv_dz, D22 = D22_raw * inv_dz * inv_dz;
        float Di[3][3];
        float det_norm = D00 * (D11 * D22 - D12 * D12) - D01 * (D01 * D22 - D12 * D02) + D02 * (D01 * D12 - D11 * D02);
        if (det_norm > 1.0e-5f) {
            float id = 1.0f / det_norm;
            Di[0][0] =  (D11 * D22 - D12 * D12) * id * inv_dx * inv_dx;
            Di[0][1] = -(D01 * D22 - D12 * D02) * id * inv_dx * inv_dy;
            Di[0][2] =  (D01 * D12 - D11 * D02) * id * inv_dx * inv_dz;
            Di[1][0] = Di[0][1];
            Di[1][1] =  (D00 * D22 - D02 * D02) * id * inv_dy * inv_dy;
            Di[1][2] = -(D00 * D12 - D01 * D02) * id * inv_dy * inv_dz;
            Di[2][0] = Di[0][2];
            Di[2][1] = Di[1][2];
            Di[2][2] =  (D00 * D11 - D01 * D01) * id * inv_dz * inv_dz;
        } else {
            Di[0][0] = 5.5f * inv_dx * inv_dx; Di[0][1] = 0.0f;                  Di[0][2] = 0.0f;
            Di[1][0] = 0.0f;                    Di[1][1] = 5.5f * inv_dy * inv_dy; Di[1][2] = 0.0f;
            Di[2][0] = 0.0f;                    Di[2][1] = 0.0f;                  Di[2][2] = 5.5f * inv_dz * inv_dz;
        }
        float xc = px + ddxc, yc = py + ddyc, zc = pz + ddzc;
        for (int oi = -2; oi <= 2; ++oi) {
            int i = base_i + oi; if (i < 0 || i >= nx) continue;
            float nxp = (static_cast<float>(i) + 0.5f) * dx;
            for (int oj = -2; oj <= 2; ++oj) {
                int j = base_j + oj; if (j < 0 || j >= ny) continue;
                float nyp = (static_cast<float>(j) + 0.5f) * dy;
                for (int ok = -2; ok <= 2; ++ok) {
                    int k = base_k + ok; if (k < 0 || k >= nz) continue;
                    float nzp = (static_cast<float>(k) + 0.5f) * dz;
                    float ddx = nxp - px, ddy = nyp - py, ddz = nzp - pz;
                    float rxn = ddx * inv_dx, ryn = ddy * inv_dy, rzn = ddz * inv_dz;
                    float r_norm = sqrtf(rxn * rxn + ryn * ryn + rzn * rzn);
                    if (r_norm >= 2.0f) continue;
                    float w = evalWendland_C2_dev(r_norm, 2.0f);
                    if (w < 1.0e-7f) continue;
                    const long long slot_ll = (gv.nx > 0)
                        ? gv.slotIndex(i, j, k)
                        : static_cast<long long>((static_cast<size_t>(i) * ny + j) * nz + k);
                    if (slot_ll < 0) continue;
                    size_t n_idx = static_cast<size_t>(slot_ll);
                    MPMGridNode3D* node = &grid[n_idx];
                    if (node->m <= MPMGridNode3D::MIN_MASS) continue;
                    const float m_ref = rhog * dx * dy * dz;
                    float weight = w * iw;
                    float m_cap = fmaxf(0.0f, 1.05f * m_ref - node->m);
                    float dm = fminf(mg * weight, m_cap);
                    if (dm > 0.0f) {
                        atomicAdd(&node->m, dm);
                        atomicAdd(&node->p[0], dm * ugx);
                        atomicAdd(&node->p[1], dm * ugy);
                        atomicAdd(&node->p[2], dm * ugz);
                    }
                    float cx = nxp - xc, cy = nyp - yc, cz = nzp - zc;
                    atomicAdd(&node->f_ext[0], Vp_times_p * weight * (Di[0][0] * cx + Di[0][1] * cy + Di[0][2] * cz));
                    atomicAdd(&node->f_ext[1], Vp_times_p * weight * (Di[1][0] * cx + Di[1][1] * cy + Di[1][2] * cz));
                    atomicAdd(&node->f_ext[2], Vp_times_p * weight * (Di[2][0] * cx + Di[2][1] * cy + Di[2][2] * cz));
                }
            }
        }
        return;
    }

    // Tensor-product schemes, identical stencils & gradient operators to kernel_p2g_3d
    const bool cubic = (scheme == 4);
    const int o_lo = cubic ? -2 : -1;
    const int o_hi = 2;
    const float lpx = 0.25f * dx, lpy = 0.25f * dy, lpz = 0.25f * dz; // GIMP half-length of a sub-point
    const float D_inv_x_b = 4.0f / (dx * dx), D_inv_y_b = 4.0f / (dy * dy), D_inv_z_b = 4.0f / (dz * dz);
    const float D_inv_x_c = 3.0f / (dx * dx), D_inv_y_c = 3.0f / (dy * dy), D_inv_z_c = 3.0f / (dz * dz);
    float Sx[5], dSx[5], Sy[5], dSy[5], Sz[5], dSz[5];
    for (int o = o_lo; o <= o_hi; ++o) {
        int a = o - o_lo;
        float xi = (static_cast<float>(base_i + o) + 0.5f) * dx;
        float yi = (static_cast<float>(base_j + o) + 0.5f) * dy;
        float zi = (static_cast<float>(base_k + o) + 0.5f) * dz;
        if (cubic) {
            Sx[a] = evalCubicBSpline_S_dev(px, xi, dx); dSx[a] = Sx[a] * D_inv_x_c * (xi - px);
            Sy[a] = evalCubicBSpline_S_dev(py, yi, dy); dSy[a] = Sy[a] * D_inv_y_c * (yi - py);
            Sz[a] = evalCubicBSpline_S_dev(pz, zi, dz); dSz[a] = Sz[a] * D_inv_z_c * (zi - pz);
        } else if (scheme == 2) {
            Sx[a] = evalBSpline_S_dev(px, xi, dx); dSx[a] = Sx[a] * D_inv_x_b * (xi - px);
            Sy[a] = evalBSpline_S_dev(py, yi, dy); dSy[a] = Sy[a] * D_inv_y_b * (yi - py);
            Sz[a] = evalBSpline_S_dev(pz, zi, dz); dSz[a] = Sz[a] * D_inv_z_b * (zi - pz);
        } else if (scheme == 1) {
            Sx[a] = evalGIMP_S_dev(px, xi, dx, lpx); dSx[a] = evalGIMP_dS_dev(px, xi, dx, lpx);
            Sy[a] = evalGIMP_S_dev(py, yi, dy, lpy); dSy[a] = evalGIMP_dS_dev(py, yi, dy, lpy);
            Sz[a] = evalGIMP_S_dev(pz, zi, dz, lpz); dSz[a] = evalGIMP_dS_dev(pz, zi, dz, lpz);
        } else {
            Sx[a] = evalLinear_S_dev(px, xi, dx); dSx[a] = evalLinear_dS_dev(px, xi, dx);
            Sy[a] = evalLinear_S_dev(py, yi, dy); dSy[a] = evalLinear_dS_dev(py, yi, dy);
            Sz[a] = evalLinear_S_dev(pz, zi, dz); dSz[a] = evalLinear_dS_dev(pz, zi, dz);
        }
    }
    for (int oi = o_lo; oi <= o_hi; ++oi) {
        int i = base_i + oi; if (i < 0 || i >= nx) continue;
        int ai = oi - o_lo; if (fabsf(Sx[ai]) < 1.0e-7f) continue;
        for (int oj = o_lo; oj <= o_hi; ++oj) {
            int j = base_j + oj; if (j < 0 || j >= ny) continue;
            int aj = oj - o_lo; if (fabsf(Sy[aj]) < 1.0e-7f) continue;
            for (int ok = o_lo; ok <= o_hi; ++ok) {
                int k = base_k + ok; if (k < 0 || k >= nz) continue;
                int ak = ok - o_lo; if (fabsf(Sz[ak]) < 1.0e-7f) continue;
                const long long slot_ll = (gv.nx > 0)
                    ? gv.slotIndex(i, j, k)
                    : static_cast<long long>((static_cast<size_t>(i) * ny + j) * nz + k);
                if (slot_ll < 0) continue;
                size_t n_idx = static_cast<size_t>(slot_ll);
                MPMGridNode3D* node = &grid[n_idx];
                if (node->m <= MPMGridNode3D::MIN_MASS) continue;
                const float m_ref = rhog * dx * dy * dz;
                float wN = Sx[ai] * Sy[aj] * Sz[ak];
                float m_cap = fmaxf(0.0f, 1.05f * m_ref - node->m);
                float dm = fminf(mg * wN, m_cap);
                if (dm > 0.0f) {
                    atomicAdd(&node->m, dm);
                    atomicAdd(&node->p[0], dm * ugx);
                    atomicAdd(&node->p[1], dm * ugy);
                    atomicAdd(&node->p[2], dm * ugz);
                }
                float gNx = dSx[ai] * Sy[aj] * Sz[ak];
                float gNy = Sx[ai] * dSy[aj] * Sz[ak];
                float gNz = Sx[ai] * Sy[aj] * dSz[ak];
                atomicAdd(&node->f_ext[0], Vp_times_p * gNx);
                atomicAdd(&node->f_ext[1], Vp_times_p * gNy);
                atomicAdd(&node->f_ext[2], Vp_times_p * gNz);
            }
        }
    }
}

__global__ void kernel_zonal_ghost_pressure_traction_3d(
    MPMGridNode3D* grid, const float* ghost_p, int nx, int ny, int nz,
    float dx, float dy, float dz, float xmin, float ymin, float zmin,
    int scheme, Blast::ZonalHandoff3DParams zp, MPMGridView3D gv = {})
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int num_nodes = nx * ny * nz;
    if (idx >= num_nodes) return;
    float pg = ghost_p[idx];
    if (!(pg > -1.0e29f)) return; // sentinel kZonalGhostNone: not an exterior band cell
    float rhog = ghost_p[idx + 1 * num_nodes];
    float ugx  = ghost_p[idx + 2 * num_nodes];
    float ugy  = ghost_p[idx + 3 * num_nodes];
    float ugz  = ghost_p[idx + 4 * num_nodes];

    int gi = idx / (ny * nz);
    int gj = (idx / nz) % ny;
    int gk = idx % nz;
    const float V_sub = 0.125f * dx * dy * dz;
    const float R_outer = static_cast<float>(zp.sleeve_radius);
    const float czmin = static_cast<float>(zp.clip_z_min);
    const float czmax = static_cast<float>(zp.clip_z_max);

    for (int a = 0; a < 2; ++a) {
        float px = (static_cast<float>(gi) + 0.25f + 0.5f * a) * dx;
        for (int b = 0; b < 2; ++b) {
            float py = (static_cast<float>(gj) + 0.25f + 0.5f * b) * dy;
            for (int c = 0; c < 2; ++c) {
                float pz = (static_cast<float>(gk) + 0.25f + 0.5f * c) * dz;
                float zabs = zmin + pz;
                if (zabs < czmin) continue;
                float rx = xmin + px - static_cast<float>(zp.center_x);
                float ry = ymin + py - static_cast<float>(zp.center_y);
                float rz = zabs - static_cast<float>(zp.center_z);
                float r = zp.is_cylinder ? sqrtf(rx * rx + ry * ry) : sqrtf(rx * rx + ry * ry + rz * rz);
                bool outside_sleeve = (r >= R_outer) || (zabs > czmax);
                if (!outside_sleeve) continue;
                zonal_ghost_scatter_force(grid, nx, ny, nz, dx, dy, dz, scheme, px, py, pz, V_sub, pg, rhog, ugx, ugy, ugz, gv);
            }
        }
    }
}

void MPMSolver3DCUDA::setZonalHandoffParams(const Blast::ZonalHandoff3DParams& params) {
    m_zonal_params = params;
    if (params.enabled) {
        (void)getZonalGhostPressureBuffer(); // one-time set-up allocation (Directive 13)
    }
    // Zonal ghosts add mass to the global node only, so compact Bardenhagen storage is
    // unavailable while zonal coupling is on: switch the material-field layout if required.
    if (m_contact_method == MPMContactMethod::MultiVelocityBardenhagen && d_mat_grid_buffer &&
        m_mat_grid_compact_layout != isCompactMultiMaterialStorageActive()) {
        size_t num_pool_nodes = (m_allocated_grid_nodes > 0) ? m_allocated_grid_nodes : (static_cast<size_t>(m_nx) * m_ny * m_nz);
        allocateMatGridBuffers(num_pool_nodes, m_num_materials);
    }
}

float* MPMSolver3DCUDA::getZonalGhostPressureBuffer() {
    size_t num_floats = static_cast<size_t>(m_nx) * m_ny * m_nz * kZonalGhostPlanes;
    if (!d_zonal_ghost_p || m_allocated_zonal_ghost_p < num_floats) {
        if (d_zonal_ghost_p) cudaFree(d_zonal_ghost_p);
        d_zonal_ghost_p = nullptr;
        CUDA_CHECK_ALLOC(cudaMalloc(&d_zonal_ghost_p, num_floats * sizeof(float)), "Allocating d_zonal_ghost_p");
        m_allocated_zonal_ghost_p = num_floats;
    }
    return d_zonal_ghost_p;
}

void MPMSolver3DCUDA::applyZonalGhostPressureTraction() {
    if (!d_grid || !d_zonal_ghost_p || !m_zonal_params.enabled) return;
    // Use the transfer scheme of the fluid sleeve material (per-material override if set)
    int scheme = static_cast<int>(m_transfer_scheme);
    for (const auto& mt : m_material_tables) {
        if (mt.material_model == MPMMaterialModel::TaitWater && mt.transfer_scheme >= 0) {
            scheme = mt.transfer_scheme;
            break;
        }
    }
    int num_nodes = m_nx * m_ny * m_nz;
    int threads = 256;
    int blocks = (num_nodes + threads - 1) / threads;
    kernel_zonal_ghost_pressure_traction_3d<<<blocks, threads>>>(
        d_grid, d_zonal_ghost_p, m_nx, m_ny, m_nz, m_dx, m_dy, m_dz,
        m_xmin, m_ymin, m_zmin, scheme, m_zonal_params, getDeviceGridView());
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("[MPMSolver3DCUDA] kernel_zonal_ghost_pressure_traction_3d launch failed: ") + cudaGetErrorString(err));
    }
}

void MPMSolver3DCUDA::stepWithDt(float dt, bool run_p2g) {
    if (m_host_particles.empty() && m_num_active_particles == 0) return;
    if (m_device_dirty) syncToDevice();

    m_last_dt = dt;
    m_sim_time += static_cast<double>(dt);
    float sim_t = static_cast<float>(m_sim_time);
    cudaMemcpyToSymbol(d_current_sim_time, &sim_t, sizeof(float));
    m_step_count++;

    size_t num_particles = (m_num_active_particles > 0) ? m_num_active_particles : m_host_particles.size();
    if (num_particles == 0) return;
    size_t num_nodes = (m_allocated_grid_nodes > 0) ? m_allocated_grid_nodes : (static_cast<size_t>(m_nx) * m_ny * m_nz);

    int threads_per_block = 256;
    int blocks_particles = (static_cast<int>(num_particles) + threads_per_block - 1) / threads_per_block;
    int blocks_nodes = (static_cast<int>(num_nodes) + threads_per_block - 1) / threads_per_block;
    int blocks_active = (m_num_active_nodes > 0 && d_active_nodes)
                      ? (m_num_active_nodes + threads_per_block - 1) / threads_per_block
                      : blocks_nodes;
    float avg_p_mass = m_cached_min_particle_mass;
    if (!m_host_particles.empty()) {
        float min_m = 1.0e30f;
        for (size_t pi = 0; pi < std::min(m_host_particles.size(), (size_t)10000); ++pi) {
            if (m_host_particles[pi].m > 0.0f && m_host_particles[pi].m < min_m) {
                min_m = m_host_particles[pi].m;
            }
        }
        if (min_m < 1.0e29f) avg_p_mass = min_m;
    }

    bool use_bardenhagen = (m_contact_method == MPMContactMethod::MultiVelocityBardenhagen && d_mat_grid_buffer != nullptr);
    // Material-field pointers and grid view are resolved at launch time: the compact slot buffer
    // or sparse tile pool may be regrown inside launchParticleToGrid().
    auto matM   = [&]() -> const float* { return use_bardenhagen ? d_mat_grid_m : nullptr; };
    auto matV   = [&]() -> const float* { return use_bardenhagen ? d_mat_grid_v : nullptr; };
    auto matDV  = [&]() -> const float* { return use_bardenhagen ? d_mat_grid_dv : nullptr; };
    auto matTag = [&]() -> const int*   { return (use_bardenhagen && m_mat_grid_compact_layout) ? d_mat_tag : nullptr; };

    auto refreshPoolCounts = [&]() {
        num_nodes = (m_allocated_grid_nodes > 0) ? m_allocated_grid_nodes : (static_cast<size_t>(m_nx) * m_ny * m_nz);
        blocks_nodes = (static_cast<int>(num_nodes) + threads_per_block - 1) / threads_per_block;
        blocks_active = (m_num_active_nodes > 0 && d_active_nodes)
                      ? (m_num_active_nodes + threads_per_block - 1) / threads_per_block
                      : blocks_nodes;
    };

    const bool diag_active = g_mpm_diag_buffers.ensureAllocated(this);
    auto matDiagP = [&]() -> const float* { return (diag_active && use_bardenhagen) ? d_mat_grid_p : nullptr; };
    const bool diag_sample = diag_active && (m_step_count == 1 || (m_step_count % 50 == 0));
    if (diag_sample) {
        cudaMemsetAsync(g_mpm_diag_buffers.d_step, 0, MPM_DIAG_STEP_TOTAL * sizeof(unsigned long long));
        cudaMemsetAsync(g_mpm_diag_buffers.d_kin, 0, MPM_DIAG_KIN_TOTAL * sizeof(double));
    }
    double* d_ecum_ptr = diag_active ? g_mpm_diag_buffers.d_energy_cum : nullptr;
    unsigned long long* d_cstep_ptr = diag_sample ? (g_mpm_diag_buffers.d_step + MPM_DIAG_CONTACT_OFFSET) : nullptr;
    unsigned long long* d_gcum_ptr = diag_active ? g_mpm_diag_buffers.d_cum : nullptr;
    unsigned long long* d_gstep_ptr = diag_sample ? g_mpm_diag_buffers.d_step : nullptr;

    float max_nl_radius = m_nonlocal_radius;
    bool any_mat_smooth = false;
    for (const auto& mt : m_material_tables) {
        if (mt.nonlocal_radius > max_nl_radius) max_nl_radius = mt.nonlocal_radius;
        if (mt.smooth_plastic_strain > 0 || (mt.smooth_plastic_strain < 0 && m_smooth_plastic_strain)) {
            any_mat_smooth = true;
        }
    }
    const bool run_nonlocal_smooth = any_mat_smooth || (m_material_tables.empty() && m_smooth_plastic_strain);
    auto launchNonlocalSmooth = [&]() {
        if (!run_nonlocal_smooth || num_nodes == 0) return;
        if (m_allocated_ep_tmp < num_nodes || !d_plastic_strain_tmp) {
            if (d_plastic_strain_tmp) { cudaFree(d_plastic_strain_tmp); d_plastic_strain_tmp = nullptr; }
            CUDA_CHECK_ALLOC(cudaMalloc(&d_plastic_strain_tmp, num_nodes * sizeof(float)), "Allocating d_plastic_strain_tmp");
            m_allocated_ep_tmp = num_nodes;
        }
        kernel_smooth_plastic_strain_3d<<<blocks_active, threads_per_block>>>(
            d_grid, d_plastic_strain_tmp, m_nx, m_ny, m_nz,
            m_dx, m_dy, m_dz, max_nl_radius,
            d_active_nodes, m_num_active_nodes,
            getDeviceGridView(), matTag());
        kernel_copy_smoothed_plastic_strain_3d<<<blocks_active, threads_per_block>>>(
            d_grid, d_plastic_strain_tmp, static_cast<int>(num_nodes),
            d_active_nodes, m_num_active_nodes,
            getDeviceGridView());
    };

    if (m_time_scheme == MPMTimeIntegrationScheme::RK2) {
        // --- 2nd-Order Midpoint RK2 ---
        // 1. Predictor Stage (Half-step dt/2)
        if (run_p2g) {
            clearGridDevice();
            launchParticleToGrid(static_cast<int>(num_particles), use_bardenhagen);
            refreshPoolCounts();
            if (d_f_ext_fsi && m_allocated_f_ext_fsi > 0) {
                size_t fsi_nodes = std::min(num_nodes, m_allocated_f_ext_fsi / 3);
                int blocks_fsi = (static_cast<int>(fsi_nodes) + threads_per_block - 1) / threads_per_block;
                if (blocks_fsi > 0) {
                    kernel_restore_fsi_forces<<<blocks_fsi, threads_per_block>>>(d_grid, d_f_ext_fsi, static_cast<int>(fsi_nodes));
                }
            } else if (m_zonal_params.enabled && d_zonal_ghost_p) {
                applyZonalGhostPressureTraction();
            }
        }
        if (m_has_gravity) {
            kernel_apply_gravity_to_grid<<<blocks_nodes, threads_per_block>>>(d_grid, static_cast<int>(num_nodes), m_gravity[0], m_gravity[1], m_gravity[2]);
        }

        if (use_bardenhagen) {
            kernel_bardenhagen_grid_update_3d<<<blocks_active, threads_per_block>>>(
                d_grid, static_cast<int>(num_nodes), m_nx, m_ny, m_nz,
                0.5f * dt, avg_p_mass,
                static_cast<int>(m_bc_x_min), static_cast<int>(m_bc_x_max),
                static_cast<int>(m_bc_y_min), static_cast<int>(m_bc_y_max),
                static_cast<int>(m_bc_z_min), static_cast<int>(m_bc_z_max),
                d_active_nodes, m_num_active_nodes,
                m_num_materials,
                d_mat_grid_m, d_mat_grid_p, d_mat_grid_f,
                d_mat_grid_v, d_mat_grid_dv,
                m_dem_friction, m_dem_restitution, m_dx,
                d_material_tables, d_mat_to_obj,
                m_dy, m_dz,
                m_lysmer_params.rho, m_lysmer_params.c_p, m_lysmer_params.c_s,
                m_lysmer_params.normal_relaxation, m_lysmer_params.shear_relaxation,
                matTag(),
                m_enable_impact_welding, m_enable_frictional_heating,
                d_tie_mask, getDeviceGridView(), static_cast<int>(m_transfer_scheme));
        } else {
            kernel_grid_update_3d<<<blocks_active, threads_per_block>>>(d_grid, static_cast<int>(num_nodes), m_nx, m_ny, m_nz,
                                                                       0.5f * dt, avg_p_mass,
                                                                       static_cast<int>(m_bc_x_min), static_cast<int>(m_bc_x_max),
                                                                       static_cast<int>(m_bc_y_min), static_cast<int>(m_bc_y_max),
                                                                       static_cast<int>(m_bc_z_min), static_cast<int>(m_bc_z_max),
                                                                       d_active_nodes, m_num_active_nodes,
                                                                       m_dx, m_dy, m_dz,
                                                                       m_lysmer_params.rho, m_lysmer_params.c_p, m_lysmer_params.c_s,
                                                                       m_lysmer_params.normal_relaxation, m_lysmer_params.shear_relaxation,
                                                                       getDeviceGridView());
        }

        if (m_enable_thermal_conduction) {
            kernel_thermal_conduction_3d<<<blocks_active, threads_per_block>>>(d_grid, m_nx, m_ny, m_nz, m_dx, m_dy, m_dz, 0.5f * dt, d_active_nodes, m_num_active_nodes, getDeviceGridView());
        }

        launchNonlocalSmooth();
        updateDetonators(0.5f * dt);
        const bool dfgs_pred = runDFGSSplitPass(static_cast<int>(num_particles), 0.5f * dt, avg_p_mass, use_bardenhagen);

        kernel_g2p_stress_update_3d<<<blocks_particles, threads_per_block>>>(d_soa, static_cast<int>(num_particles),
                                                                             d_grid, m_nx, m_ny, m_nz,
                                                                             m_dx, m_dy, m_dz, 0.5f * dt, static_cast<int>(m_transfer_scheme),
                                                                             static_cast<int>(m_velocity_scheme), m_flip_blend,
                                                                             m_xmin, m_ymin, m_zmin,
                                                                             static_cast<int>(m_bc_x_min), static_cast<int>(m_bc_x_max),
                                                                             static_cast<int>(m_bc_y_min), static_cast<int>(m_bc_y_max),
                                                                             static_cast<int>(m_bc_z_min), static_cast<int>(m_bc_z_max),
                                                                             d_material_tables,
                                                                             matM(), matV(), matDV(), m_num_materials,
                                                                             m_zonal_params, d_boundary_flags, matTag(),
                                                                             m_enable_frictional_heating, m_enable_thermal_conduction, m_enable_impact_welding,
                                                                             getDeviceGridView(), num_nodes, m_defer_fv_erosion_to_coupler,
                                                                             nullptr, nullptr, nullptr, nullptr,
                                                                             dfgs_pred ? d_dfgs_grid : nullptr,
                                                                             d_tl_particles);
        if (d_tl_particles) {
            tlStepSingleOrDualDevice(static_cast<int>(num_particles), 0.5f * dt, avg_p_mass, use_bardenhagen);
        }

        // 2. Corrector Stage — P2G from predictor midpoint state
        clearGridDevice();
        launchParticleToGrid(static_cast<int>(num_particles), use_bardenhagen);
        refreshPoolCounts();
        if (d_f_ext_fsi && m_allocated_f_ext_fsi > 0) {
            size_t fsi_nodes = std::min(num_nodes, m_allocated_f_ext_fsi / 3);
            int blocks_fsi = (static_cast<int>(fsi_nodes) + threads_per_block - 1) / threads_per_block;
            if (blocks_fsi > 0) {
                kernel_restore_fsi_forces<<<blocks_fsi, threads_per_block>>>(d_grid, d_f_ext_fsi, static_cast<int>(fsi_nodes));
            }
        } else if (m_zonal_params.enabled && d_zonal_ghost_p) {
            applyZonalGhostPressureTraction();
        }
        if (m_has_gravity) {
            kernel_apply_gravity_to_grid<<<blocks_nodes, threads_per_block>>>(d_grid, static_cast<int>(num_nodes), m_gravity[0], m_gravity[1], m_gravity[2]);
        }

        if (use_bardenhagen) {
            kernel_bardenhagen_grid_update_3d<<<blocks_active, threads_per_block>>>(
                d_grid, static_cast<int>(num_nodes), m_nx, m_ny, m_nz,
                dt, avg_p_mass,
                static_cast<int>(m_bc_x_min), static_cast<int>(m_bc_x_max),
                static_cast<int>(m_bc_y_min), static_cast<int>(m_bc_y_max),
                static_cast<int>(m_bc_z_min), static_cast<int>(m_bc_z_max),
                d_active_nodes, m_num_active_nodes,
                m_num_materials,
                d_mat_grid_m, d_mat_grid_p, d_mat_grid_f,
                d_mat_grid_v, d_mat_grid_dv,
                m_dem_friction, m_dem_restitution, m_dx,
                d_material_tables, d_mat_to_obj,
                m_dy, m_dz,
                m_lysmer_params.rho, m_lysmer_params.c_p, m_lysmer_params.c_s,
                m_lysmer_params.normal_relaxation, m_lysmer_params.shear_relaxation,
                matTag(),
                m_enable_impact_welding, m_enable_frictional_heating,
                d_tie_mask, getDeviceGridView(), static_cast<int>(m_transfer_scheme),
                d_ecum_ptr, d_cstep_ptr);
        } else {
            kernel_grid_update_3d<<<blocks_active, threads_per_block>>>(d_grid, static_cast<int>(num_nodes), m_nx, m_ny, m_nz,
                                                                       dt, avg_p_mass,
                                                                       static_cast<int>(m_bc_x_min), static_cast<int>(m_bc_x_max),
                                                                       static_cast<int>(m_bc_y_min), static_cast<int>(m_bc_y_max),
                                                                       static_cast<int>(m_bc_z_min), static_cast<int>(m_bc_z_max),
                                                                       d_active_nodes, m_num_active_nodes,
                                                                       m_dx, m_dy, m_dz,
                                                                       m_lysmer_params.rho, m_lysmer_params.c_p, m_lysmer_params.c_s,
                                                                       m_lysmer_params.normal_relaxation, m_lysmer_params.shear_relaxation,
                                                                       getDeviceGridView());
        }

        if (m_enable_thermal_conduction) {
            kernel_thermal_conduction_3d<<<blocks_active, threads_per_block>>>(d_grid, m_nx, m_ny, m_nz, m_dx, m_dy, m_dz, 0.5f * dt, d_active_nodes, m_num_active_nodes, getDeviceGridView());
        }

        launchNonlocalSmooth();
        updateDetonators(0.5f * dt);
        const bool dfgs_corr = runDFGSSplitPass(static_cast<int>(num_particles), dt, avg_p_mass, use_bardenhagen);

        kernel_g2p_stress_update_3d<<<blocks_particles, threads_per_block>>>(d_soa, static_cast<int>(num_particles),
                                                                             d_grid, m_nx, m_ny, m_nz,
                                                                             m_dx, m_dy, m_dz, 0.5f * dt, static_cast<int>(m_transfer_scheme),
                                                                             static_cast<int>(m_velocity_scheme), m_flip_blend,
                                                                             m_xmin, m_ymin, m_zmin,
                                                                             static_cast<int>(m_bc_x_min), static_cast<int>(m_bc_x_max),
                                                                             static_cast<int>(m_bc_y_min), static_cast<int>(m_bc_y_max),
                                                                             static_cast<int>(m_bc_z_min), static_cast<int>(m_bc_z_max),
                                                                             d_material_tables,
                                                                             matM(), matV(), matDV(), m_num_materials,
                                                                             m_zonal_params, d_boundary_flags, matTag(),
                                                                             m_enable_frictional_heating, m_enable_thermal_conduction, m_enable_impact_welding,
                                                                             getDeviceGridView(), num_nodes, m_defer_fv_erosion_to_coupler,
                                                                             d_gcum_ptr, d_gstep_ptr, d_ecum_ptr, matDiagP(),
                                                                             dfgs_corr ? d_dfgs_grid : nullptr,
                                                                             d_tl_particles);
        if (d_tl_particles) {
            tlStepSingleOrDualDevice(static_cast<int>(num_particles), 0.5f * dt, avg_p_mass, use_bardenhagen);
        }
    } else {
        // --- 1st-Order USL / USF ---
        if (run_p2g) {
            clearGridDevice();
            launchParticleToGrid(static_cast<int>(num_particles), use_bardenhagen);
            refreshPoolCounts();
            if (d_f_ext_fsi && m_allocated_f_ext_fsi > 0) {
                size_t fsi_nodes = std::min(num_nodes, m_allocated_f_ext_fsi / 3);
                int blocks_fsi = (static_cast<int>(fsi_nodes) + threads_per_block - 1) / threads_per_block;
                if (blocks_fsi > 0) {
                    kernel_restore_fsi_forces<<<blocks_fsi, threads_per_block>>>(d_grid, d_f_ext_fsi, static_cast<int>(fsi_nodes));
                }
            } else if (m_zonal_params.enabled && d_zonal_ghost_p) {
                applyZonalGhostPressureTraction();
            }
        }
        if (m_has_gravity) {
            kernel_apply_gravity_to_grid<<<blocks_nodes, threads_per_block>>>(d_grid, static_cast<int>(num_nodes), m_gravity[0], m_gravity[1], m_gravity[2]);
        }

        if (use_bardenhagen) {
            kernel_bardenhagen_grid_update_3d<<<blocks_active, threads_per_block>>>(
                d_grid, static_cast<int>(num_nodes), m_nx, m_ny, m_nz,
                dt, avg_p_mass,
                static_cast<int>(m_bc_x_min), static_cast<int>(m_bc_x_max),
                static_cast<int>(m_bc_y_min), static_cast<int>(m_bc_y_max),
                static_cast<int>(m_bc_z_min), static_cast<int>(m_bc_z_max),
                d_active_nodes, m_num_active_nodes,
                m_num_materials,
                d_mat_grid_m, d_mat_grid_p, d_mat_grid_f,
                d_mat_grid_v, d_mat_grid_dv,
                m_dem_friction, m_dem_restitution, m_dx,
                d_material_tables, d_mat_to_obj,
                m_dy, m_dz,
                m_lysmer_params.rho, m_lysmer_params.c_p, m_lysmer_params.c_s,
                m_lysmer_params.normal_relaxation, m_lysmer_params.shear_relaxation,
                matTag(),
                m_enable_impact_welding, m_enable_frictional_heating,
                d_tie_mask, getDeviceGridView(), static_cast<int>(m_transfer_scheme),
                d_ecum_ptr, d_cstep_ptr);
        } else {
            kernel_grid_update_3d<<<blocks_active, threads_per_block>>>(d_grid, static_cast<int>(num_nodes), m_nx, m_ny, m_nz,
                                                                       dt, avg_p_mass,
                                                                       static_cast<int>(m_bc_x_min), static_cast<int>(m_bc_x_max),
                                                                       static_cast<int>(m_bc_y_min), static_cast<int>(m_bc_y_max),
                                                                       static_cast<int>(m_bc_z_min), static_cast<int>(m_bc_z_max),
                                                                       d_active_nodes, m_num_active_nodes,
                                                                       m_dx, m_dy, m_dz,
                                                                       m_lysmer_params.rho, m_lysmer_params.c_p, m_lysmer_params.c_s,
                                                                       m_lysmer_params.normal_relaxation, m_lysmer_params.shear_relaxation,
                                                                       getDeviceGridView());
        }

        if (m_enable_thermal_conduction) {
            kernel_thermal_conduction_3d<<<blocks_active, threads_per_block>>>(d_grid, m_nx, m_ny, m_nz, m_dx, m_dy, m_dz, dt, d_active_nodes, m_num_active_nodes, getDeviceGridView());
        }

        launchNonlocalSmooth();
        updateDetonators(dt);
        const bool dfgs_sym = runDFGSSplitPass(static_cast<int>(num_particles), dt, avg_p_mass, use_bardenhagen);

        kernel_g2p_stress_update_3d<<<blocks_particles, threads_per_block>>>(d_soa, static_cast<int>(num_particles),
                                                                             d_grid, m_nx, m_ny, m_nz,
                                                                             m_dx, m_dy, m_dz, dt, static_cast<int>(m_transfer_scheme),
                                                                             static_cast<int>(m_velocity_scheme), m_flip_blend,
                                                                             m_xmin, m_ymin, m_zmin,
                                                                             static_cast<int>(m_bc_x_min), static_cast<int>(m_bc_x_max),
                                                                             static_cast<int>(m_bc_y_min), static_cast<int>(m_bc_y_max),
                                                                             static_cast<int>(m_bc_z_min), static_cast<int>(m_bc_z_max),
                                                                             d_material_tables,
                                                                             matM(), matV(), matDV(), m_num_materials,
                                                                             m_zonal_params, d_boundary_flags, matTag(),
                                                                             m_enable_frictional_heating, m_enable_thermal_conduction, m_enable_impact_welding,
                                                                             getDeviceGridView(), num_nodes, m_defer_fv_erosion_to_coupler,
                                                                             d_gcum_ptr, d_gstep_ptr, d_ecum_ptr, matDiagP(),
                                                                             dfgs_sym ? d_dfgs_grid : nullptr,
                                                                             d_tl_particles);
        if (d_tl_particles) {
            tlStepSingleOrDualDevice(static_cast<int>(num_particles), dt, avg_p_mass, use_bardenhagen);
        }
    }

    // Resolve Discrete Element (DEM) Contact & Collisions on GPU
    if (m_contact_method == MPMContactMethod::SubGridDEM || m_enable_dem_contact) {
        evaluateDEMContactDevice(dt);
    }

    // Check boundary flags for simulation termination (Terminate BC) and immediate compaction of exited particles
    if (d_boundary_flags) {
        int h_flags[2] = {0, 0};
        cudaMemcpy(h_flags, d_boundary_flags, 2 * sizeof(int), cudaMemcpyDeviceToHost);
        if (h_flags[0] != 0) {
            m_terminated = true;
        }
        if ((h_flags[1] != 0 || (m_step_count % 50 == 0)) && !d_tl_particles) {
            int zero = 0;
            cudaMemcpyAsync(&d_boundary_flags[1], &zero, sizeof(int), cudaMemcpyHostToDevice);
            compactTerminatedParticlesDevice();
        }
    } else if ((m_step_count % 50 == 0) && !d_tl_particles) {
        compactTerminatedParticlesDevice();
    }

    if (diag_sample) {
        size_t p_now = (m_num_active_particles > 0) ? m_num_active_particles : m_host_particles.size();
        int b_p_now = (static_cast<int>(p_now) + threads_per_block - 1) / threads_per_block;
        if (b_p_now > 0) {
            kernel_mpm_diag_kinematics_3d<<<b_p_now, threads_per_block>>>(
                d_soa, static_cast<int>(p_now), g_mpm_diag_buffers.d_kin,
                m_xmin, m_ymin, m_zmin, m_dx, m_dy, (m_dz > 0.0f ? m_dz : m_dx),
                static_cast<int>(m_transfer_scheme), static_cast<int>(m_velocity_scheme), d_material_tables);
        }
        unsigned long long h_cum[MPM_DIAG_CUM_TOTAL]{};
        unsigned long long h_step[MPM_DIAG_STEP_TOTAL]{};
        double h_ecum[MPM_DIAG_ENERGY_CUM_TOTAL]{};
        double h_kin[MPM_DIAG_KIN_TOTAL]{};
        cudaMemcpy(h_cum, g_mpm_diag_buffers.d_cum, sizeof(h_cum), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_step, g_mpm_diag_buffers.d_step, sizeof(h_step), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_ecum, g_mpm_diag_buffers.d_energy_cum, sizeof(h_ecum), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_kin, g_mpm_diag_buffers.d_kin, sizeof(h_kin), cudaMemcpyDeviceToHost);

        const auto prev_prec = std::cerr.precision(10);
        std::cerr << "[MPM_DIAG] {\"step\":" << m_step_count
                  << ",\"t\":" << m_sim_time
                  << ",\"dt\":" << dt
                  << ",\"scheme\":" << static_cast<int>(m_transfer_scheme)
                  << ",\"ecum\":[";
        for (int e = 0; e < MPM_DIAG_ENERGY_CUM_TOTAL; ++e) {
            if (e > 0) std::cerr << ",";
            std::cerr << h_ecum[e];
        }
        std::cerr << "],\"cnode\":[";
        for (int c = 0; c <= 12; ++c) {
            if (c > 0) std::cerr << ",";
            std::cerr << h_step[MPM_DIAG_CONTACT_OFFSET + c];
        }
        std::cerr << "],\"objs\":{";
        bool first_obj = true;
        for (int oid = 0; oid < MPM_DIAG_MAX_OBJS; ++oid) {
            unsigned long long act = h_step[oid * MPM_DIAG_STEP_STRIDE + 0];
            double mass = h_kin[oid * MPM_DIAG_KIN_STRIDE + 0];
            if (act == 0 && mass <= 0.0) continue;
            if (!first_obj) std::cerr << ",";
            first_obj = false;
            const double px_s = h_kin[oid * MPM_DIAG_KIN_STRIDE + 1];
            const double ke_s = h_kin[oid * MPM_DIAG_KIN_STRIDE + 2];
            const double ie_s = h_kin[oid * MPM_DIAG_KIN_STRIDE + 3];
            const double ep_s = h_kin[oid * MPM_DIAG_KIN_STRIDE + 4];
            const double kex_s = h_kin[oid * MPM_DIAG_KIN_STRIDE + 5];
            const double fm_s = h_kin[oid * MPM_DIAG_KIN_STRIDE + 6];
            const double fpx_s = h_kin[oid * MPM_DIAG_KIN_STRIDE + 7];
            const double kea_s = h_kin[oid * MPM_DIAG_KIN_STRIDE + 8];
            const double vx_mean = (mass > 0.0) ? (px_s / mass) : 0.0;
            std::cerr << "\"" << oid << "\":{\"vx\":" << vx_mean
                      << ",\"m\":" << mass << ",\"px\":" << px_s
                      << ",\"ke\":" << ke_s << ",\"kea\":" << kea_s << ",\"kex\":" << kex_s
                      << ",\"ie\":" << ie_s << ",\"ep\":" << ep_s
                      << ",\"fm\":" << fm_s << ",\"fpx\":" << fpx_s
                      << ",\"s\":[";
            for (int s = 0; s < MPM_DIAG_STEP_STRIDE; ++s) {
                if (s > 0) std::cerr << ",";
                std::cerr << h_step[oid * MPM_DIAG_STEP_STRIDE + s];
            }
            std::cerr << "],\"c\":[";
            for (int c = 0; c < MPM_DIAG_CUM_STRIDE; ++c) {
                if (c > 0) std::cerr << ",";
                std::cerr << h_cum[oid * MPM_DIAG_CUM_STRIDE + c];
            }
            std::cerr << "]}";
        }
        std::cerr << "}}" << std::endl;
        std::cerr.precision(prev_prec);
    }
}

__device__ inline uint32_t hashCoordsDEM3D(int cx, int cy, int cz, uint32_t table_size) {
    return ((static_cast<uint32_t>(cx) * 73856093u) ^
            (static_cast<uint32_t>(cy) * 19349663u) ^
            (static_cast<uint32_t>(cz) * 83492791u)) & (table_size - 1u);
}

__global__ void kernel_dem_clear_hash_table_3d(int* cell_head, uint32_t table_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < table_size) {
        cell_head[idx] = -1;
    }
}

__global__ void kernel_dem_insert_particles_3d(
    MPMParticle3DSoA soa, int num_particles,
    int* cell_head, int* particle_next, uint32_t table_size,
    float inv_h_bin, float xmin, float ymin, float zmin) {
    
    int p_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (p_idx >= num_particles) return;

    if ((soa.state && soa.state[p_idx] == 2) || soa.m[p_idx] <= 0.0f) {
        particle_next[p_idx] = -1;
        return;
    }

    int cx = static_cast<int>(floorf((soa.x[0][p_idx] - xmin) * inv_h_bin));
    int cy = static_cast<int>(floorf((soa.x[1][p_idx] - ymin) * inv_h_bin));
    int cz = static_cast<int>(floorf((soa.x[2][p_idx] - zmin) * inv_h_bin));

    uint32_t bucket = hashCoordsDEM3D(cx, cy, cz, table_size);
    int old_head = atomicExch(&cell_head[bucket], p_idx);
    particle_next[p_idx] = old_head;
}

__device__ inline bool isDeviceGasParticle(int p_idx, const MPMParticle3DSoA& soa, const MaterialTable3D* d_mat_tables, int num_mat_tables) {
    if (soa.state && soa.state[p_idx] == 1) return true;
    if (d_mat_tables && num_mat_tables > 0) {
        int obj_id = soa.object_id[p_idx];
        if (obj_id >= 0 && obj_id < num_mat_tables) {
            const auto& mat = d_mat_tables[obj_id];
            bool is_energetic = (mat.material_model == MPMMaterialModel::CRESTReactiveBurn ||
                                 mat.material_model == MPMMaterialModel::JWLProgrammedBurn ||
                                 mat.material_model == MPMMaterialModel::LeeTarverIgnitionGrowth);
            if (is_energetic) {
                return (soa.lambda && soa.lambda[p_idx] > 0.5f);
            }
        }
    }
    return false;
}

__device__ inline bool isDeviceFluidParticle(int p_idx, const MPMParticle3DSoA& soa, const MaterialTable3D* d_mat_tables, int num_mat_tables) {
    if (d_mat_tables && num_mat_tables > 0) {
        int obj_id = soa.object_id[p_idx];
        if (obj_id >= 0 && obj_id < num_mat_tables) {
            return d_mat_tables[obj_id].material_model == MPMMaterialModel::TaitWater;
        }
    }
    return false;
}

__global__ void kernel_dem_resolve_contact_3d(
    MPMParticle3DSoA soa, int num_particles,
    const int* cell_head, const int* particle_next, uint32_t table_size,
    float inv_h_bin, float xmin, float ymin, float zmin,
    float contact_scale, float restitution, float friction_coef,
    int contact_mode, float velocity_threshold,
    const MaterialTable3D* d_mat_tables, int num_mat_tables,
    float cell_dx = 0.004f, float dt = 1.0e-6f) {

    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= num_particles) return;

    if ((soa.state && soa.state[p] == 2) || soa.m[p] <= 0.0f) return;
    if (isDeviceFluidParticle(p, soa, d_mat_tables, num_mat_tables)) return;

    float px = soa.x[0][p];
    float py = soa.x[1][p];
    float pz = soa.x[2][p];

    int cx = static_cast<int>(floorf((px - xmin) * inv_h_bin));
    int cy = static_cast<int>(floorf((py - ymin) * inv_h_bin));
    int cz = static_cast<int>(floorf((pz - zmin) * inv_h_bin));

    float r_p = (soa.contact_radius && soa.contact_radius[p] > 1.0e-6f) ? soa.contact_radius[p] : (0.5f * cbrtf(fmaxf(1.0e-18f, soa.V0[p])));
    int obj_p = soa.object_id[p];
    float m_p = soa.m[p];

    float p_vx = soa.v[0][p];
    float p_vy = soa.v[1][p];
    float p_vz = soa.v[2][p];
    float total_dv_p = 0.0f;

    bool p_is_gas = isDeviceGasParticle(p, soa, d_mat_tables, num_mat_tables);
    bool p_is_solid = !p_is_gas;

    for (int dz_idx = -1; dz_idx <= 1; ++dz_idx) {
        for (int dy_idx = -1; dy_idx <= 1; ++dy_idx) {
            for (int dx_idx = -1; dx_idx <= 1; ++dx_idx) {
                uint32_t bucket = hashCoordsDEM3D(cx + dx_idx, cy + dy_idx, cz + dz_idx, table_size);
                int q = cell_head[bucket];

                while (q != -1) {
                    if (q > p) {
                        if ((!soa.state || soa.state[q] != 2) && soa.m[q] > 0.0f) {
                            int obj_q = soa.object_id[q];
                            // Intra-object contact is strictly excluded to prevent continuum popcorn fragmentation
                            if (obj_p != obj_q) {
                                if (isDeviceFluidParticle(q, soa, d_mat_tables, num_mat_tables)) {
                                    q = particle_next[q];
                                    continue;
                                }
                                bool q_is_gas = isDeviceGasParticle(q, soa, d_mat_tables, num_mat_tables);
                                bool q_is_solid = !q_is_gas;

                                bool eligible = false;
                                if (contact_mode == 0) { // GasSolidOnly
                                    eligible = (p_is_gas && q_is_solid) || (p_is_solid && q_is_gas);
                                } else if (contact_mode == 1) { // BallisticAndGas
                                    bool is_gas_solid = (p_is_gas && q_is_solid) || (p_is_solid && q_is_gas);
                                    bool is_solid_solid = p_is_solid && q_is_solid;
                                    eligible = is_gas_solid || is_solid_solid;
                                } else { // AllDynamic
                                    eligible = true;
                                }

                                if (eligible) {
                                    float r_q = (soa.contact_radius && soa.contact_radius[q] > 1.0e-6f) ? soa.contact_radius[q] : (0.5f * cbrtf(fmaxf(1.0e-18f, soa.V0[q])));
                                    float R_sum = contact_scale * (r_p + r_q);
                                    float R_sum_sq = R_sum * R_sum;

                                    float rx = px - soa.x[0][q];
                                    float ry = py - soa.x[1][q];
                                    float rz = pz - soa.x[2][q];
                                    float dist_sq = rx * rx + ry * ry + rz * rz;

                                    if (dist_sq < R_sum_sq && dist_sq > 1.0e-14f) {
                                        float dist = sqrtf(dist_sq);
                                        float inv_dist = 1.0f / dist;
                                        float nx = rx * inv_dist;
                                        float ny = ry * inv_dist;
                                        float nz = rz * inv_dist;

                                        float vx_rel = p_vx - soa.v[0][q];
                                        float vy_rel = p_vy - soa.v[1][q];
                                        float vz_rel = p_vz - soa.v[2][q];

                                        float v_n = vx_rel * nx + vy_rel * ny + vz_rel * nz;

                                        // Strict Approach Velocity Gate:
                                        // Static proximity at rest (v_n >= 0 or |v_n| <= v_thresh) generates zero force!
                                        if (v_n < -velocity_threshold) {
                                            float m_q = soa.m[q];
                                            float m_eff = (m_p * m_q) / (m_p + m_q);

                                            float target_vn = - restitution * v_n;
                                            float dv_n = target_vn - v_n;
                                            float max_dvn = (1.0f + restitution) * (-v_n);
                                            dv_n = fminf(fmaxf(dv_n, 0.0f), max_dvn);
                                            float J_n = m_eff * dv_n;

                                            if (J_n > 0.0f) {
                                                float v_tx = vx_rel - v_n * nx;
                                                float v_ty = vy_rel - v_n * ny;
                                                float v_tz = vz_rel - v_n * nz;
                                                float v_t_mag = sqrtf(v_tx * v_tx + v_ty * v_ty + v_tz * v_tz);

                                                float J_tx = 0.0f, J_ty = 0.0f, J_tz = 0.0f;
                                                if (v_t_mag > 1.0e-5f && friction_coef > 0.0f) {
                                                    float J_t_limit = fminf(friction_coef * J_n, m_eff * v_t_mag);
                                                    float inv_vt = J_t_limit / v_t_mag;
                                                    J_tx = v_tx * inv_vt;
                                                    J_ty = v_ty * inv_vt;
                                                    J_tz = v_tz * inv_vt;
                                                }

                                                float Jx = J_n * nx - J_tx;
                                                float Jy = J_n * ny - J_ty;
                                                float Jz = J_n * nz - J_tz;

                                                float inv_mp = 1.0f / m_p;
                                                float inv_mq = 1.0f / m_q;

                                                float dv_p_x = Jx * inv_mp;
                                                float dv_p_y = Jy * inv_mp;
                                                float dv_p_z = Jz * inv_mp;

                                                float dv_mag_p = sqrtf(dv_p_x * dv_p_x + dv_p_y * dv_p_y + dv_p_z * dv_p_z);
                                                float dv_limit = fminf(fabsf(v_n), 0.5f * (cell_dx / fmaxf(dt, 1.0e-12f)));
                                                if (dv_mag_p > dv_limit && dv_mag_p > 1.0e-7f) {
                                                    float scale = dv_limit / dv_mag_p;
                                                    dv_p_x *= scale;
                                                    dv_p_y *= scale;
                                                    dv_p_z *= scale;
                                                    Jx *= scale;
                                                    Jy *= scale;
                                                    Jz *= scale;
                                                }

                                                atomicAdd(&soa.v[0][p], dv_p_x);
                                                atomicAdd(&soa.v[1][p], dv_p_y);
                                                atomicAdd(&soa.v[2][p], dv_p_z);

                                                atomicAdd(&soa.v[0][q], -Jx * inv_mq);
                                                atomicAdd(&soa.v[1][q], -Jy * inv_mq);
                                                atomicAdd(&soa.v[2][q], -Jz * inv_mq);

                                                p_vx += dv_p_x;
                                                p_vy += dv_p_y;
                                                p_vz += dv_p_z;
                                                total_dv_p += sqrtf(dv_p_x * dv_p_x + dv_p_y * dv_p_y + dv_p_z * dv_p_z);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    q = particle_next[q];
                }
            }
        }
    }

    if (total_dv_p > 25.0f && soa.B[0][0]) {
        float relax = fmaxf(0.2f, 1.0f - (total_dv_p - 25.0f) * 0.005f);
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) {
                soa.B[r][c][p] *= relax;
            }
        }
    }
}

void MPMSolver3DCUDA::evaluateDEMContactDevice(float dt) {
    if ((!m_enable_dem_contact && m_contact_method != MPMContactMethod::SubGridDEM) || m_num_active_particles == 0 || dt <= 1.0e-12f) return;

    if (!d_dem_cell_head) {
        CUDA_CHECK_ALLOC(cudaMalloc(&d_dem_cell_head, DEM_HASH_TABLE_SIZE * sizeof(int)), "Allocating d_dem_cell_head");
    }
    if (m_allocated_particles > m_allocated_dem_particles || !d_dem_particle_next) {
        if (d_dem_particle_next) cudaFree(d_dem_particle_next);
        CUDA_CHECK_ALLOC(cudaMalloc(&d_dem_particle_next, m_allocated_particles * sizeof(int)), "Allocating d_dem_particle_next");
        m_allocated_dem_particles = m_allocated_particles;
    }

    int block_size = 256;
    int grid_clear = (static_cast<int>(DEM_HASH_TABLE_SIZE) + block_size - 1) / block_size;
    kernel_dem_clear_hash_table_3d<<<grid_clear, block_size>>>(d_dem_cell_head, static_cast<uint32_t>(DEM_HASH_TABLE_SIZE));

    float max_cell_size = fmaxf(fmaxf(m_dx, m_dy), m_dz);
    if (max_cell_size < 1.0e-4f) max_cell_size = 0.02f;
    float h_bin = fmaxf(max_cell_size, 1.25f * m_dem_contact_scale * max_cell_size);
    float inv_h_bin = 1.0f / h_bin;

    int grid_p = (static_cast<int>(m_num_active_particles) + block_size - 1) / block_size;
    kernel_dem_insert_particles_3d<<<grid_p, block_size>>>(
        d_soa, static_cast<int>(m_num_active_particles),
        d_dem_cell_head, d_dem_particle_next, static_cast<uint32_t>(DEM_HASH_TABLE_SIZE),
        inv_h_bin, m_xmin, m_ymin, m_zmin);

    float contact_scale = fmaxf(0.1f, m_dem_contact_scale);
    float restitution = fminf(fmaxf(m_dem_restitution, 0.0f), 1.0f);
    float friction_coef = fmaxf(m_dem_friction, 0.0f);

    float cell_dx = fminf(fminf(m_dx, m_dy), m_dz);
    if (cell_dx < 1.0e-4f) cell_dx = 0.004f;

    kernel_dem_resolve_contact_3d<<<grid_p, block_size>>>(
        d_soa, static_cast<int>(m_num_active_particles),
        d_dem_cell_head, d_dem_particle_next, static_cast<uint32_t>(DEM_HASH_TABLE_SIZE),
        inv_h_bin, m_xmin, m_ymin, m_zmin,
        contact_scale, restitution, friction_coef,
        static_cast<int>(m_dem_contact_mode), m_dem_velocity_threshold,
        d_material_tables, static_cast<int>(m_material_tables.size()),
        cell_dx, dt);
}

__global__ void kernel_extract_slice_3d(const MPMGridNode3D* grid, float* slice_out, int nx, int ny, int nz, int axis_code, int offset_idx, int req_qty_code, MPMGridView3D gv = {}) {
    int t_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (axis_code == 0) { // xy slice (w=nx, h=ny, at k=offset_idx)
        if (t_idx >= nx * ny) return;
        int i = t_idx % nx;
        int j = t_idx / nx;
        int k = offset_idx;
        const long long slot_ll = (gv.nx > 0) ? gv.slotIndex(i, j, k) : static_cast<long long>((static_cast<size_t>(i) * ny + j) * nz + k);
        float val = 0.0f;
        if (slot_ll >= 0) {
            size_t idx = static_cast<size_t>(slot_ll);
            if (grid[idx].m > 1.0e-11f) {
                if (req_qty_code == 1) { // velocity
                    float inv_m = 1.0f / grid[idx].m;
                    float vx = grid[idx].p[0] * inv_m;
                    float vy = grid[idx].p[1] * inv_m;
                    float vz = grid[idx].p[2] * inv_m;
                    val = sqrtf(vx*vx + vy*vy + vz*vz);
                } else if (req_qty_code == 2) { // pressure
                    val = grid[idx].pressure;
                } else { // plastic_strain
                    val = grid[idx].plastic_strain;
                }
            }
        }
        slice_out[t_idx] = val;
    } else if (axis_code == 1) { // xz slice (w=nx, h=nz, at j=offset_idx)
        if (t_idx >= nx * nz) return;
        int i = t_idx % nx;
        int k = t_idx / nx;
        int j = offset_idx;
        const long long slot_ll = (gv.nx > 0) ? gv.slotIndex(i, j, k) : static_cast<long long>((static_cast<size_t>(i) * ny + j) * nz + k);
        float val = 0.0f;
        if (slot_ll >= 0) {
            size_t idx = static_cast<size_t>(slot_ll);
            if (grid[idx].m > 1.0e-11f) {
                if (req_qty_code == 1) {
                    float inv_m = 1.0f / grid[idx].m;
                    float vx = grid[idx].p[0] * inv_m;
                    float vy = grid[idx].p[1] * inv_m;
                    float vz = grid[idx].p[2] * inv_m;
                    val = sqrtf(vx*vx + vy*vy + vz*vz);
                } else if (req_qty_code == 2) {
                    val = grid[idx].pressure;
                } else {
                    val = grid[idx].plastic_strain;
                }
            }
        }
        slice_out[t_idx] = val;
    } else { // yz slice (w=ny, h=nz, at i=offset_idx)
        if (t_idx >= ny * nz) return;
        int j = t_idx % ny;
        int k = t_idx / ny;
        int i = offset_idx;
        const long long slot_ll = (gv.nx > 0) ? gv.slotIndex(i, j, k) : static_cast<long long>((static_cast<size_t>(i) * ny + j) * nz + k);
        float val = 0.0f;
        if (slot_ll >= 0) {
            size_t idx = static_cast<size_t>(slot_ll);
            if (grid[idx].m > 1.0e-11f) {
                if (req_qty_code == 1) {
                    float inv_m = 1.0f / grid[idx].m;
                    float vx = grid[idx].p[0] * inv_m;
                    float vy = grid[idx].p[1] * inv_m;
                    float vz = grid[idx].p[2] * inv_m;
                    val = sqrtf(vx*vx + vy*vy + vz*vz);
                } else if (req_qty_code == 2) {
                    val = grid[idx].pressure;
                } else {
                    val = grid[idx].plastic_strain;
                }
            }
        }
        slice_out[t_idx] = val;
    }
}

void MPMSolver3DCUDA::extractSliceToHost(std::vector<float>& out_slice, const std::string& axis, float offset, const std::string& req_qty) {
    if (!d_grid) return;
    int axis_code = (axis == "xy") ? 0 : ((axis == "xz") ? 1 : 2);
    int req_qty_code = (req_qty == "velocity") ? 1 : ((req_qty == "pressure") ? 2 : 0);
    size_t slice_elements = 0;
    int offset_idx = 0;

    if (axis_code == 0) {
        slice_elements = static_cast<size_t>(m_nx) * m_ny;
        offset_idx = std::clamp(static_cast<int>(offset / m_dz), 0, m_nz - 1);
    } else if (axis_code == 1) {
        slice_elements = static_cast<size_t>(m_nx) * m_nz;
        offset_idx = std::clamp(static_cast<int>(offset / m_dy), 0, m_ny - 1);
    } else {
        slice_elements = static_cast<size_t>(m_ny) * m_nz;
        offset_idx = std::clamp(static_cast<int>(offset / m_dx), 0, m_nx - 1);
    }

    if (slice_elements == 0) return;

    if (slice_elements * sizeof(float) > m_allocated_slice_buf) {
        if (d_telemetry_slice_buf) cudaFree(d_telemetry_slice_buf);
        CUDA_CHECK_ALLOC(cudaMalloc(&d_telemetry_slice_buf, slice_elements * sizeof(float)), "Allocating d_telemetry_slice_buf");
        m_allocated_slice_buf = slice_elements * sizeof(float);
    }

    int threads = 256;
    int blocks = (static_cast<int>(slice_elements) + threads - 1) / threads;
    kernel_extract_slice_3d<<<blocks, threads>>>(d_grid, d_telemetry_slice_buf, m_nx, m_ny, m_nz, axis_code, offset_idx, req_qty_code, getDeviceGridView());

    out_slice.resize(slice_elements);
    cudaMemcpy(out_slice.data(), d_telemetry_slice_buf, slice_elements * sizeof(float), cudaMemcpyDeviceToHost);
}

void MPMSolver3DCUDA::initMaterialHeterogeneity(int obj_id) {
    if ((m_num_active_particles > 0 || !m_host_particles.empty()) && d_soa_buffer && !m_device_dirty && (m_step_count > 0 || m_host_particles.empty())) {
        syncParticlesToHost();
    }
    if (obj_id >= 0 && obj_id < static_cast<int>(m_material_tables.size())) {
        if (m_material_tables[obj_id].cell_dx <= 0.0f && m_dx > 0.0f) {
            m_material_tables[obj_id].cell_dx = m_dx;
        }
    }
    Blast::MPMSolver3D cpu_temp;
    cpu_temp.setTransferScheme(m_transfer_scheme);
    cpu_temp.getMaterialTables() = m_material_tables;
    cpu_temp.getParticles() = std::move(m_host_particles);
    cpu_temp.initMaterialHeterogeneity(obj_id);
    m_material_tables = cpu_temp.getMaterialTables();
    m_host_particles = std::move(cpu_temp.getParticles());
    m_device_dirty = true;
    if (d_soa_buffer != nullptr && m_step_count > 0) {
        syncToDevice();
    }
}

void MPMSolver3DCUDA::seedMottGradyFragments(int obj_id) {
    if ((m_num_active_particles > 0 || !m_host_particles.empty()) && d_soa_buffer && !m_device_dirty && (m_step_count > 0 || m_host_particles.empty())) {
        syncParticlesToHost();
    }
    Blast::MPMSolver3D cpu_temp;
    cpu_temp.getMaterialTables() = m_material_tables;
    cpu_temp.getParticles() = std::move(m_host_particles);
    cpu_temp.seedMottGradyFragments(obj_id);
    m_host_particles = std::move(cpu_temp.getParticles());
    m_device_dirty = true;
    if (d_soa_buffer != nullptr && m_step_count > 0) {
        syncToDevice();
    }
}

void MPMSolver3DCUDA::step(float cfl) {
    if (m_host_particles.empty() && m_num_active_particles == 0) return;
    float dt = computeStepSize(cfl);
    if (m_step_count == 0) {
        dt = 0.5f * dt;
    } else {
        dt = std::min(dt, 1.5f * (m_last_dt > 0.0f ? m_last_dt : dt));
    }
    m_last_cfl = cfl;
    stepWithDt(dt);
}

void MPMSolver3DCUDA::applyStratifiedInitialCondition(const Blast::Stratified3DParams& strat) {
    if (m_host_particles.empty() && m_num_active_particles > 0 && d_soa_buffer && !m_device_dirty) {
        downloadSoA2AoS();
    }
    if (strat.gravity_z != 0.0) {
        setGravity(0.0f, 0.0f, static_cast<float>(strat.gravity_z));
    }
    float g_mag = std::abs(static_cast<float>(strat.gravity_z));
    if (g_mag < 1.0e-6f) g_mag = 9.81f;

    for (auto& mat : m_material_tables) {
        if (mat.material_model == MPMMaterialModel::TaitWater) {
            mat.tait_p0 = static_cast<float>(strat.p_atm);
        }
    }

    float p_atm = static_cast<float>(strat.p_atm);
    float z_surf = static_cast<float>(strat.water_surface_z);
    float z_bed = static_cast<float>(strat.seabed_surface_z);

    for (auto& p : m_host_particles) {
        float z_c = p.x[2];
        const MaterialTable3D* mat_ptr = nullptr;
        if (p.object_id >= 0 && static_cast<size_t>(p.object_id) < m_material_tables.size()) {
            mat_ptr = &m_material_tables[p.object_id];
        } else if (p.material_id >= 0 && static_cast<size_t>(p.material_id) < m_material_tables.size()) {
            mat_ptr = &m_material_tables[p.material_id];
        } else if (!m_material_tables.empty()) {
            mat_ptr = &m_material_tables[0];
        }

        float rho_water = (mat_ptr && mat_ptr->tait_rho0 > 0.0f) ? mat_ptr->tait_rho0 : static_cast<float>(strat.tait_rho0);
        float tait_B = (mat_ptr && mat_ptr->tait_B > 0.0f) ? mat_ptr->tait_B : static_cast<float>(strat.tait_B);
        float tait_gamma = (mat_ptr && mat_ptr->tait_gamma > 0.0f) ? mat_ptr->tait_gamma : static_cast<float>(strat.tait_gamma);

        bool is_water = (mat_ptr && mat_ptr->material_model == MPMMaterialModel::TaitWater);
        bool is_soil = (mat_ptr && mat_ptr->material_model == MPMMaterialModel::DruckerPragerSoil);
        bool is_energetic = (mat_ptr && (
            mat_ptr->material_model == MPMMaterialModel::CRESTReactiveBurn ||
            mat_ptr->material_model == MPMMaterialModel::JWLProgrammedBurn ||
            mat_ptr->material_model == MPMMaterialModel::LeeTarverIgnitionGrowth
        ));

        if (is_water) {
            if (z_c > z_surf) {
                p.sigma.setIsotropic(p_atm);
                p.rho = rho_water;
                p.J = 1.0f;
                p.V = p.V0;
            } else {
                float p_h = 0.0f, rho_h = 0.0f, e_h = 0.0f;
                Blast::TaitEOSWater::compute_hydrostatic_state(
                    z_c, z_surf, g_mag, p_atm,
                    p_h, rho_h, e_h, tait_B, tait_gamma, rho_water
                );
                p.rho = rho_h;
                p.J = rho_water / rho_h;
                p.V = p.V0 * p.J;
                p.sigma.setIsotropic(p_h);
                p.e_int = e_h;
            }
        } else if (is_soil) {
            double p_bed = static_cast<double>(p_atm + rho_water * g_mag * std::max(0.0f, z_surf - z_bed));
            double sig_v = 0.0, u_p = 0.0, sig_h = 0.0;
            Blast::TaitEOSWater::compute_geostatic_stress(
                static_cast<double>(z_c), static_cast<double>(z_bed), p_bed, strat.soil_density, static_cast<double>(rho_water),
                static_cast<double>(g_mag), strat.k0_earth_pressure,
                sig_v, u_p, sig_h
            );
            p.sigma[0][0] = -static_cast<float>(sig_h);
            p.sigma[1][1] = -static_cast<float>(sig_h);
            p.sigma[2][2] = -static_cast<float>(sig_v);
            p.sigma[0][1] = 0.0f;
            p.sigma[1][2] = 0.0f;
            p.sigma[2][0] = 0.0f;
            p.rho = static_cast<float>(strat.soil_density);
            p.J = 1.0f;
            p.V = p.V0;
        } else if (is_energetic) {
            // Energetic materials: protect detonation state and reference density.
            // If particle was already ignited at t=0, keep its detonation energy and stress intact.
            // If unreacted, it must carry the ambient hydrostatic pressure p_h through its own EOS:
            // solve p_solid(v_ref, e = 0) = p_h for the reference compression v_ref = V / V0 by
            // bisection on [0.5, 1] (p_solid is monotone in v), then set V = V0 * v_ref.
            // The reactive kernel evaluates the EOS from (V / V0, e_th) every step, so this state is
            // an exact equilibrium of the discrete update (no stress-history offset is needed).
            if (p.lambda <= 0.0f && p.e_int < 1.0e4f) {
                float p_h = p_atm;
                if (z_c <= z_surf) {
                    p_h += rho_water * g_mag * std::max(0.0f, z_surf - z_c);
                }
                const MaterialTable3D& m = *mat_ptr;
                const bool davis = (m.solid_model == SolidReactantEOS::DavisSolid);
                auto p_of_v = [&](float v) {
                    return davis
                        ? CrestDavis::computeDavisReactantPressure(v, 0.0f, m.davis_c0, m.davis_s1, m.davis_gamma0, m.davis_cv, m.davis_t0, m.davis_rho0)
                        : JWL::computeSolidReactantPressure(v, 0.0f, m.mg_c0, m.mg_s, m.mg_gamma0, m.density);
                };
                float v_lo = 0.5f, v_hi = 1.0f;
                for (int it = 0; it < 60; ++it) {
                    float v_mid = 0.5f * (v_lo + v_hi);
                    if (p_of_v(v_mid) > p_h) v_lo = v_mid; else v_hi = v_mid;
                }
                float v_ref = 0.5f * (v_lo + v_hi);
                p.V = p.V0 * v_ref;
                p.J = v_ref;
                p.e_int = 0.0f;
                p.sigma.setIsotropic(p_of_v(v_ref));
            }
        } else {
            // Structural solid: maintain material reference density, apply ambient confining pressure if submerged.
            if (z_c <= z_surf) {
                float p_h = p_atm + rho_water * g_mag * std::max(0.0f, z_surf - z_c);
                p.sigma.setIsotropic(p_h);
            }
        }
    }
    m_device_dirty = true;
    if (d_soa_buffer != nullptr) {
        syncToDevice();
    }
}

void MPMSolver3DCUDA::addDetonator(float x, float y, float z, float radius, float time_delay, bool track_velocity, int target_object_id) {
    MPMDetonator3D det;
    det.x = x;
    det.y = y;
    det.z = z;
    det.radius = radius;
    det.time_delay = time_delay;
    det.track_mpm_velocity = track_velocity;
    det.fired = false;
    det.target_object_id = target_object_id;
    m_detonators.push_back(det);
}

bool MPMSolver3DCUDA::interpolateGridVelocityDevice(float x, float y, float z, float& vx, float& vy, float& vz, int target_object_id) const {
    vx = 0.0f; vy = 0.0f; vz = 0.0f;
    if (!d_grid || !d_det_vel_buffer) return false;

    int eff_mat = -1;
    bool use_bardenhagen = (m_contact_method == MPMContactMethod::MultiVelocityBardenhagen && d_mat_grid_buffer != nullptr);
    if (use_bardenhagen) {
        if (target_object_id >= 0 && target_object_id < static_cast<int>(m_object_to_mat.size())) {
            eff_mat = m_object_to_mat[target_object_id];
        } else if (target_object_id > 0 && (target_object_id - 1) < static_cast<int>(m_object_to_mat.size())) {
            eff_mat = m_object_to_mat[target_object_id - 1];
        }
        if (eff_mat < 0 || eff_mat >= m_num_materials) {
            eff_mat = -1;
        }
    }

    size_t num_nodes_total = (m_allocated_grid_nodes > 0) ? m_allocated_grid_nodes : (static_cast<size_t>(m_nx) * m_ny * m_nz);
    const int* eff_mat_tag = (use_bardenhagen && m_mat_grid_compact_layout) ? d_mat_tag : nullptr;
    const float* eff_mat_m = use_bardenhagen ? d_mat_grid_m : nullptr;
    const float* eff_mat_v = use_bardenhagen ? d_mat_grid_v : nullptr;
    const float* eff_mat_dv = use_bardenhagen ? d_mat_grid_dv : nullptr;

    kernel_sample_grid_velocity_single<<<1, 1>>>(
        d_grid, m_nx, m_ny, m_nz, m_dx, m_dy, m_dz,
        m_xmin, m_ymin, m_zmin,
        static_cast<int>(m_bc_x_min), static_cast<int>(m_bc_x_max),
        static_cast<int>(m_bc_y_min), static_cast<int>(m_bc_y_max),
        static_cast<int>(m_bc_z_min), static_cast<int>(m_bc_z_max),
        x, y, z,
        static_cast<int>(m_transfer_scheme),
        eff_mat,
        eff_mat_tag,
        eff_mat_m,
        eff_mat_v,
        eff_mat_dv,
        m_num_materials,
        num_nodes_total,
        d_det_vel_buffer,
        getDeviceGridView()
    );

    float h_res[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    cudaMemcpy(h_res, d_det_vel_buffer, 4 * sizeof(float), cudaMemcpyDeviceToHost);
    if (h_res[3] > 0.5f) {
        vx = h_res[0]; vy = h_res[1]; vz = h_res[2];
        return true;
    }
    return false;
}

void MPMSolver3DCUDA::updateDetonators(float dt) {
    if (m_detonators.empty()) return;

    for (auto& det : m_detonators) {
        if (det.track_mpm_velocity && !det.fired) {
            float vx = 0.0f, vy = 0.0f, vz = 0.0f;
            if (interpolateGridVelocityDevice(det.x, det.y, det.z, vx, vy, vz, det.target_object_id)) {
                det.x += vx * dt;
                det.y += vy * dt;
                det.z += vz * dt;
            }
        }

        if (!det.fired && static_cast<float>(m_sim_time) >= det.time_delay) {
            fireDetonator(det);
            det.fired = true;
        }
    }
}

void MPMSolver3DCUDA::fireDetonator(MPMDetonator3D& det) {
    size_t count = (m_num_active_particles > 0) ? m_num_active_particles : m_host_particles.size();
    if (count == 0 || !d_soa_buffer) return;

    int threads = 256;
    int blocks = (static_cast<int>(count) + threads - 1) / threads;
    kernel_fire_detonator_3d<<<blocks, threads>>>(
        d_soa, static_cast<int>(count),
        det.x, det.y, det.z, det.radius,
        static_cast<float>(m_sim_time),
        d_material_tables, static_cast<int>(m_material_tables.size()),
        det.target_object_id,
        m_dx
    );
    cudaDeviceSynchronize();
}

__global__ void kernel_bin_particles_density_grid_3d(
    MPMParticle3DSoA soa, int num_particles,
    float* d_counts, float* d_mass,
    int nx_sub, int ny_sub, int nz_sub,
    int is, int ie, int js, int je, int ks, int ke,
    int stride, float inv_dx, float inv_dy, float inv_dz,
    float xmin, float ymin, float zmin)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_particles) return;

    int cx = static_cast<int>(floorf((soa.x[0][idx] - xmin) * inv_dx));
    int cy = static_cast<int>(floorf((soa.x[1][idx] - ymin) * inv_dy));
    int cz = static_cast<int>(floorf((soa.x[2][idx] - zmin) * inv_dz));

    if (cx < is || cx >= ie || cy < js || cy >= je || cz < ks || cz >= ke) return;

    int sx = (cx - is) / stride;
    int sy = (cy - js) / stride;
    int sz = (cz - ks) / stride;
    if (sx < 0 || sx >= nx_sub || sy < 0 || sy >= ny_sub || sz < 0 || sz >= nz_sub) return;

    size_t c_idx = (static_cast<size_t>(sx) * ny_sub + sy) * nz_sub + sz;
    atomicAdd(&d_counts[c_idx], 1.0f);
    atomicAdd(&d_mass[c_idx], soa.m[idx]);
}

void MPMSolver3DCUDA::extractDensityGridToHost(std::vector<float>& out_counts, std::vector<float>& out_density,
                                              int i_start, int i_end,
                                              int j_start, int j_end,
                                              int k_start, int k_end,
                                              int stride) {
    if (m_nx <= 0 || m_ny <= 0 || m_nz <= 0 || m_dx <= 0.0f || m_dy <= 0.0f || m_dz <= 0.0f) return;

    int is = (i_end > i_start) ? i_start : 0;
    int ie = (i_end > i_start) ? i_end : m_nx;
    int js = (j_end > j_start) ? j_start : 0;
    int je = (j_end > j_start) ? j_end : m_ny;
    int ks = (k_end > k_start) ? k_start : 0;
    int ke = (k_end > k_start) ? k_end : m_nz;

    int s = std::max(1, stride);
    int nx_sub = (ie - is + s - 1) / s;
    int ny_sub = (je - js + s - 1) / s;
    int nz_sub = (ke - ks + s - 1) / s;

    size_t num_cells_sub = static_cast<size_t>(nx_sub) * ny_sub * nz_sub;
    if (num_cells_sub == 0) return;

    out_counts.assign(num_cells_sub, 0.0f);
    out_density.assign(num_cells_sub, 0.0f);

    size_t count = (m_num_active_particles > 0) ? m_num_active_particles : m_host_particles.size();
    if (count == 0) return;

    const float inv_dx = 1.0f / m_dx;
    const float inv_dy = 1.0f / m_dy;
    const float inv_dz = 1.0f / m_dz;
    const double cell_volume = static_cast<double>(m_dx) * m_dy * m_dz * s * s * s;
    const float inv_cell_vol = (cell_volume > 1.0e-30) ? static_cast<float>(1.0 / cell_volume) : 0.0f;

    if (d_soa_buffer) {
        // Reuse or allocate persistent telemetry slice buffer for density grid (2 * num_cells_sub floats: counts + mass)
        size_t required_bytes = 2 * num_cells_sub * sizeof(float);
        if (required_bytes > m_allocated_slice_buf) {
            if (d_telemetry_slice_buf) cudaFree(d_telemetry_slice_buf);
            CUDA_CHECK_ALLOC(cudaMalloc(&d_telemetry_slice_buf, required_bytes), "Allocating d_telemetry_slice_buf for density grid");
            m_allocated_slice_buf = required_bytes;
        }

        float* d_counts = d_telemetry_slice_buf;
        float* d_mass = d_telemetry_slice_buf + num_cells_sub;
        cudaMemset(d_counts, 0, num_cells_sub * sizeof(float));
        cudaMemset(d_mass, 0, num_cells_sub * sizeof(float));

        int threads = 256;
        int blocks = (static_cast<int>(count) + threads - 1) / threads;
        kernel_bin_particles_density_grid_3d<<<blocks, threads>>>(
            d_soa, static_cast<int>(count),
            d_counts, d_mass,
            nx_sub, ny_sub, nz_sub,
            is, ie, js, je, ks, ke,
            s, inv_dx, inv_dy, inv_dz,
            m_xmin, m_ymin, m_zmin
        );
        cudaDeviceSynchronize();

        cudaMemcpy(out_counts.data(), d_counts, num_cells_sub * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(out_density.data(), d_mass, num_cells_sub * sizeof(float), cudaMemcpyDeviceToHost);

        #pragma omp parallel for schedule(static)
        for (size_t c = 0; c < num_cells_sub; ++c) {
            out_density[c] *= inv_cell_vol;
        }
    } else {
        // CPU fallback if particles are on host
        for (const auto& p : m_host_particles) {
            int cx = static_cast<int>(std::floor((p.x[0] - m_xmin) * inv_dx));
            int cy = static_cast<int>(std::floor((p.x[1] - m_ymin) * inv_dy));
            int cz = static_cast<int>(std::floor((p.x[2] - m_zmin) * inv_dz));

            if (cx < is || cx >= ie || cy < js || cy >= je || cz < ks || cz >= ke) continue;

            int sx = (cx - is) / s;
            int sy = (cy - js) / s;
            int sz = (cz - ks) / s;
            if (sx < 0 || sx >= nx_sub || sy < 0 || sy >= ny_sub || sz < 0 || sz >= nz_sub) continue;

            size_t c_idx = (static_cast<size_t>(sx) * ny_sub + sy) * nz_sub + sz;
            out_counts[c_idx] += 1.0f;
            out_density[c_idx] += static_cast<float>(p.m);
        }

        #pragma omp parallel for schedule(static)
        for (size_t c = 0; c < num_cells_sub; ++c) {
            out_density[c] *= inv_cell_vol;
        }
    }
}

__host__ __device__ __forceinline__ uint16_t packHalf_host_dev(float val) {
    uint32_t fbits = 0;
#ifdef __CUDA_ARCH__
    fbits = __float_as_uint(val);
#else
    std::memcpy(&fbits, &val, sizeof(float));
#endif
    uint32_t sign = (fbits >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((fbits >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = fbits & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant = (mant | 0x00800000u) >> (1 - exp);
        return static_cast<uint16_t>(sign | (mant >> 13));
    } else if (exp == 0xFF - 127 + 15) {
        return static_cast<uint16_t>(sign | 0x7C00u | (mant ? 0x0200u : 0u));
    } else if (exp > 30) {
        return static_cast<uint16_t>(sign | 0x7BFFu);
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13));
}

__host__ __device__ __forceinline__ float bitsToFloat_host_dev(uint32_t u) {
#ifdef __CUDA_ARCH__
    return __uint_as_float(u);
#else
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
#endif
}

__global__ void kernel_pack_mpm_telemetry_3d(
    MPMParticle3DSoA soa,
    size_t total_particles,
    size_t stride,
    size_t num_samples,
    const MaterialTable3D* d_mat_tables,
    int num_mat_tables,
    float* d_out,
    int* d_has_dead)
{
    size_t sample_idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (sample_idx >= num_samples) return;

    const size_t out_base = sample_idx * 8ULL;
    const size_t idx = sample_idx * stride;
    bool valid = false;
    if (idx < total_particles) {
        float pm = soa.m[idx];
        int pstate = soa.state ? soa.state[idx] : 0;
        valid = (pm > 0.0f && pstate != 2);
    }

    if (!valid) {
        d_out[out_base + 0] = __int_as_float(0x7fffffff); // quiet NaN sentinel
        *d_has_dead = 1;
        return;
    }

    const float x = soa.x[0][idx];
    const float y = soa.x[1][idx];
    const float z = soa.x[2][idx];
    const float vx = soa.v[0][idx];
    const float vy = soa.v[1][idx];
    const float vz = soa.v[2][idx];
    const float speed = sqrtf(vx * vx + vy * vy + vz * vz);

    const float s00 = soa.sigma_voigt[0][idx];
    const float s11 = soa.sigma_voigt[1][idx];
    const float s22 = soa.sigma_voigt[2][idx];
    const float s01 = soa.sigma_voigt[3][idx];
    const float s12 = soa.sigma_voigt[4][idx];
    const float s02 = soa.sigma_voigt[5][idx];
    const float press = -(s00 + s11 + s22) * (1.0f / 3.0f);
    const float diff_xy = s00 - s11;
    const float diff_yz = s11 - s22;
    const float diff_zx = s22 - s00;
    const float von_mises = sqrtf(fmaxf(0.0f,
        0.5f * (diff_xy * diff_xy + diff_yz * diff_yz + diff_zx * diff_zx) +
        3.0f * (s01 * s01 + s12 * s12 + s02 * s02)));

    const int obj_id = soa.object_id ? soa.object_id[idx] : 0;
    float den = 2400.0f;
    float ep_or_lambda = soa.ep_bar ? soa.ep_bar[idx] : 0.0f;
    if (d_mat_tables && obj_id >= 0 && obj_id < num_mat_tables) {
        const MaterialTable3D& mat_tbl = d_mat_tables[obj_id];
        den = mat_tbl.density;
        if (mat_tbl.material_model == MPMMaterialModel::JWLProgrammedBurn ||
            mat_tbl.material_model == MPMMaterialModel::CRESTReactiveBurn ||
            mat_tbl.material_model == MPMMaterialModel::LeeTarverIgnitionGrowth) {
            ep_or_lambda = soa.lambda ? soa.lambda[idx] : 0.0f;
        }
    }

    const float damage = soa.damage ? soa.damage[idx] : 0.0f;
    const bool has_failed = (soa.has_failed && soa.has_failed[idx] != 0);
    const int cluster_id = soa.cluster_id ? soa.cluster_id[idx] : 0;

    const float dmg_clamped = fminf(fmaxf(damage, 0.0f), 1.0f);
    uint32_t dmg_u8 = static_cast<uint32_t>(dmg_clamped * 255.0f + 0.5f);
    if (dmg_u8 > 255u) dmg_u8 = 255u;
    const uint32_t obj_u7 = static_cast<uint32_t>(obj_id > 0 ? obj_id : 0) & 0x7Fu;
    const uint32_t fail_u1 = has_failed ? 0x80u : 0x00u;
    const uint32_t clus_u16 = static_cast<uint32_t>(cluster_id > 0 ? cluster_id : 0) & 0xFFFFu;
    const uint32_t word6 = static_cast<uint32_t>(packHalf_host_dev(ep_or_lambda)) |
                           (static_cast<uint32_t>(packHalf_host_dev(den)) << 16);
    const uint32_t word7 = dmg_u8 | ((obj_u7 | fail_u1) << 8) | (clus_u16 << 16);

    d_out[out_base + 0] = x;
    d_out[out_base + 1] = y;
    d_out[out_base + 2] = z;
    d_out[out_base + 3] = von_mises;
    d_out[out_base + 4] = press;
    d_out[out_base + 5] = speed;
    d_out[out_base + 6] = bitsToFloat_host_dev(word6);
    d_out[out_base + 7] = bitsToFloat_host_dev(word7);
}

void MPMSolver3DCUDA::extractTelemetryToHost(std::vector<float>& out_particles, int requested_stride) {
    out_particles.clear();

    const bool device_authoritative = (d_soa_buffer != nullptr && !m_device_dirty && m_num_active_particles > 0);
    const size_t total_particles = device_authoritative ? m_num_active_particles : m_host_particles.size();
    if (total_particles == 0) return;

    constexpr size_t kMaxDefaultVisualParticles = 500000;
    size_t stride = 1;
    if (requested_stride > 1) {
        stride = static_cast<size_t>(requested_stride);
    } else if (total_particles > kMaxDefaultVisualParticles) {
        stride = (total_particles + kMaxDefaultVisualParticles - 1) / kMaxDefaultVisualParticles;
    }
    const size_t num_samples = (total_particles + stride - 1) / stride;

    if (device_authoritative) {
        if (!d_material_tables && !m_material_tables.empty()) {
            uploadMaterialTableToDevice();
        }
        const size_t required_bytes = num_samples * 8ULL * sizeof(float);
        if (required_bytes > m_allocated_telemetry_particle_bytes || !d_telemetry_particle_buf) {
            if (d_telemetry_particle_buf) {
                cudaFree(d_telemetry_particle_buf);
                d_telemetry_particle_buf = nullptr;
            }
            CUDA_CHECK_ALLOC(cudaMalloc(&d_telemetry_particle_buf, required_bytes), "Allocating d_telemetry_particle_buf");
            m_allocated_telemetry_particle_bytes = required_bytes;
        }
        if (!d_telemetry_particle_count) {
            CUDA_CHECK_ALLOC(cudaMalloc(&d_telemetry_particle_count, sizeof(int)), "Allocating d_telemetry_particle_count");
        }

        cudaMemsetAsync(d_telemetry_particle_count, 0, sizeof(int));
        const int threads = 256;
        const int blocks = static_cast<int>((num_samples + threads - 1) / threads);
        kernel_pack_mpm_telemetry_3d<<<blocks, threads>>>(
            d_soa, total_particles, stride, num_samples,
            d_material_tables, static_cast<int>(m_material_tables.size()),
            d_telemetry_particle_buf, d_telemetry_particle_count);

        int has_dead = 0;
        cudaMemcpy(&has_dead, d_telemetry_particle_count, sizeof(int), cudaMemcpyDeviceToHost);
        out_particles.resize(num_samples * 8ULL);
        cudaMemcpy(out_particles.data(), d_telemetry_particle_buf,
                   num_samples * 8ULL * sizeof(float), cudaMemcpyDeviceToHost);
        if (has_dead != 0) {
            size_t dst = 0;
            for (size_t s = 0; s < num_samples; ++s) {
                const size_t src = s * 8ULL;
                if (std::isnan(out_particles[src])) continue;
                if (dst != src) {
                    std::memcpy(&out_particles[dst], &out_particles[src], 8ULL * sizeof(float));
                }
                dst += 8ULL;
            }
            out_particles.resize(dst);
        }
        return;
    }

    // Host fallback (e.g. Step 0 prior to first syncToDevice(), avoiding redundant host->device upload)
    out_particles.reserve(num_samples * 8ULL);
    for (size_t idx = 0; idx < total_particles; idx += stride) {
        const auto& p = m_host_particles[idx];
        if (p.m <= 0.0f || p.state == 2) continue;

        const float s00 = p.sigma[0][0], s11 = p.sigma[1][1], s22 = p.sigma[2][2];
        const float s01 = p.sigma[0][1], s02 = p.sigma[0][2], s12 = p.sigma[1][2];
        const float press = -(s00 + s11 + s22) / 3.0f;
        const float diff_xy = s00 - s11, diff_yz = s11 - s22, diff_zx = s22 - s00;
        const float von_mises = std::sqrt(std::max(0.0f,
            0.5f * (diff_xy * diff_xy + diff_yz * diff_yz + diff_zx * diff_zx) +
            3.0f * (s01 * s01 + s12 * s12 + s02 * s02)));
        const float speed = std::sqrt(p.v[0] * p.v[0] + p.v[1] * p.v[1] + p.v[2] * p.v[2]);

        float den = 2400.0f;
        float ep_or_lambda = p.ep_bar;
        if (p.object_id >= 0 && p.object_id < static_cast<int>(m_material_tables.size())) {
            const auto& mat_tbl = m_material_tables[p.object_id];
            den = mat_tbl.density;
            if (mat_tbl.material_model == MPMMaterialModel::JWLProgrammedBurn ||
                mat_tbl.material_model == MPMMaterialModel::CRESTReactiveBurn ||
                mat_tbl.material_model == MPMMaterialModel::LeeTarverIgnitionGrowth) {
                ep_or_lambda = p.lambda;
            }
        }

        const float dmg_clamped = std::clamp(p.damage, 0.0f, 1.0f);
        uint32_t dmg_u8 = static_cast<uint32_t>(dmg_clamped * 255.0f + 0.5f);
        if (dmg_u8 > 255u) dmg_u8 = 255u;
        const uint32_t obj_u7 = static_cast<uint32_t>(std::max(0, p.object_id)) & 0x7Fu;
        const uint32_t fail_u1 = p.has_failed ? 0x80u : 0x00u;
        const uint32_t clus_u16 = static_cast<uint32_t>(std::max(0, p.cluster_id)) & 0xFFFFu;
        const uint32_t word6 = static_cast<uint32_t>(packHalf_host_dev(ep_or_lambda)) |
                               (static_cast<uint32_t>(packHalf_host_dev(den)) << 16);
        const uint32_t word7 = dmg_u8 | ((obj_u7 | fail_u1) << 8) | (clus_u16 << 16);

        out_particles.push_back(p.x[0]);
        out_particles.push_back(p.x[1]);
        out_particles.push_back(p.x[2]);
        out_particles.push_back(von_mises);
        out_particles.push_back(press);
        out_particles.push_back(speed);
        out_particles.push_back(bitsToFloat_host_dev(word6));
        out_particles.push_back(bitsToFloat_host_dev(word7));
    }
}

} // namespace Blast

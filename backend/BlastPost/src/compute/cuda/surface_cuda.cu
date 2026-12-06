#include "compute/surface_backend.hpp"

#include <cuda_runtime.h>
#include <thrust/binary_search.h>
#include <thrust/copy.h>
#include <thrust/device_ptr.h>
#include <thrust/device_vector.h>
#include <thrust/execution_policy.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/reduce.h>
#include <thrust/scan.h>
#include <thrust/sort.h>
#include <thrust/unique.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <vector>

#include "blastpost/core/timer.hpp"
#include "compute/cuda/cuda_utils.cuh"
#include "compute/spatial_hash.hpp"
#include "mesh/mc_tables.hpp"

namespace blastpost {

namespace {

__constant__ uint16_t d_MC_EDGE_TABLE[256];
__constant__ int8_t d_MC_TRI_TABLE[256][16];
__constant__ int8_t d_MC_EDGE_CORNERS[12][2];
__constant__ int8_t d_MC_EDGE_CANONICAL[12][4];
__constant__ int8_t d_MC_CORNER_OFFSET[8][3];

void ensure_mc_tables_uploaded() {
  static bool uploaded = false;
  if (!uploaded) {
    BLASTPOST_CUDA_CHECK(cudaMemcpyToSymbol(d_MC_EDGE_TABLE, MC_EDGE_TABLE, sizeof(MC_EDGE_TABLE)));
    BLASTPOST_CUDA_CHECK(cudaMemcpyToSymbol(d_MC_TRI_TABLE, MC_TRI_TABLE, sizeof(MC_TRI_TABLE)));
    BLASTPOST_CUDA_CHECK(cudaMemcpyToSymbol(d_MC_EDGE_CORNERS, MC_EDGE_CORNERS, sizeof(MC_EDGE_CORNERS)));
    BLASTPOST_CUDA_CHECK(cudaMemcpyToSymbol(d_MC_EDGE_CANONICAL, MC_EDGE_CANONICAL, sizeof(MC_EDGE_CANONICAL)));
    BLASTPOST_CUDA_CHECK(cudaMemcpyToSymbol(d_MC_CORNER_OFFSET, MC_CORNER_OFFSET, sizeof(MC_CORNER_OFFSET)));
    uploaded = true;
  }
}

__host__ __device__ inline uint64_t gpu_hash64(uint64_t x) {
  x ^= x >> 30;
  x *= 0xbf58476d1ce4e5b9ULL;
  x ^= x >> 27;
  x *= 0x94d049bb133111ebULL;
  x ^= x >> 31;
  return x;
}

struct DeviceHashView {
  const uint64_t* keys = nullptr;
  const uint32_t* vals = nullptr;
  uint64_t mask = 0;

  __device__ inline int32_t find(uint64_t k) const {
    if (!keys) return -1;
    uint64_t slot = gpu_hash64(k) & mask;
    int32_t found = -1;
    for (uint64_t step = 0; step <= mask; ++step) {
      uint64_t cur = keys[slot];
      if (cur == k) {
        found = static_cast<int32_t>(vals[slot]);
        break;
      }
      if (cur == 0xFFFFFFFFFFFFFFFFULL) {
        break;
      }
      slot = (slot + 1) & mask;
    }
    return found;
  }
};

__global__ void insert_hash_kernel(const uint64_t* unique_keys,
                                   uint32_t n,
                                   uint64_t* table_keys,
                                   uint32_t* table_vals,
                                   uint64_t mask) {
  uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  uint64_t k = unique_keys[i];
  if (k == 0xFFFFFFFFFFFFFFFFULL) return;
  uint64_t slot = gpu_hash64(k) & mask;
  for (uint64_t step = 0; step <= mask; ++step) {
    unsigned long long prev = atomicCAS(
        reinterpret_cast<unsigned long long*>(&table_keys[slot]),
        0xFFFFFFFFFFFFFFFFULL,
        static_cast<unsigned long long>(k));
    if (prev == 0xFFFFFFFFFFFFFFFFULL || prev == static_cast<unsigned long long>(k)) {
      table_vals[slot] = i;
      break;
    }
    slot = (slot + 1) & mask;
  }
}

struct GpuFlatMap {
  thrust::device_vector<uint64_t> keys;
  thrust::device_vector<uint32_t> vals;
  uint64_t mask = 0;

  void build(const thrust::device_vector<uint64_t>& sorted_unique) {
    size_t n = sorted_unique.size();
    size_t cap = 16;
    while (cap < n * 2 + 8) cap <<= 1;
    mask = static_cast<uint64_t>(cap - 1);
    keys.assign(cap, 0xFFFFFFFFFFFFFFFFULL);
    vals.assign(cap, 0U);
    if (n == 0) return;
    uint32_t blocks = static_cast<uint32_t>((n + 255) / 256);
    insert_hash_kernel<<<blocks, 256>>>(
        thrust::raw_pointer_cast(sorted_unique.data()),
        static_cast<uint32_t>(n),
        thrust::raw_pointer_cast(keys.data()),
        thrust::raw_pointer_cast(vals.data()),
        mask);
    BLASTPOST_CUDA_CHECK(cudaGetLastError());
  }

  DeviceHashView view() const {
    return DeviceHashView{
        keys.empty() ? nullptr : thrust::raw_pointer_cast(keys.data()),
        vals.empty() ? nullptr : thrust::raw_pointer_cast(vals.data()),
        mask};
  }
};

__global__ void compute_cell_keys_kernel(const Vec3f* pos,
                                         uint32_t n,
                                         Vec3f origin,
                                         float inv_cell_size,
                                         uint64_t* out_keys,
                                         uint32_t* out_idx) {
  uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  Vec3f p = pos[i];
  int32_t cx = static_cast<int32_t>(floorf((p.x - origin.x) * inv_cell_size));
  int32_t cy = static_cast<int32_t>(floorf((p.y - origin.y) * inv_cell_size));
  int32_t cz = static_cast<int32_t>(floorf((p.z - origin.z) * inv_cell_size));
  out_keys[i] = pack_coord3(cx, cy, cz);
  out_idx[i] = i;
}

__global__ void find_cell_boundaries_kernel(const uint64_t* sorted_keys,
                                            uint32_t n,
                                            DeviceHashView cell_map,
                                            uint32_t* cell_starts,
                                            uint32_t* cell_ends) {
  uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  uint64_t k = sorted_keys[i];
  if (i == 0 || k != sorted_keys[i - 1]) {
    int32_t cid = cell_map.find(k);
    if (cid >= 0) cell_starts[cid] = i;
  }
  if (i + 1 == n || k != sorted_keys[i + 1]) {
    int32_t cid = cell_map.find(k);
    if (cid >= 0) cell_ends[cid] = i + 1;
  }
}

struct GpuSpatialHash {
  Vec3f origin{0.0f, 0.0f, 0.0f};
  float cell_size = 1.0f;
  float inv_cell_size = 1.0f;
  thrust::device_vector<uint32_t> sorted_pos_idx;
  thrust::device_vector<uint64_t> unique_cells;
  thrust::device_vector<uint32_t> cell_starts;
  thrust::device_vector<uint32_t> cell_ends;
  GpuFlatMap cell_map;

  void build(const thrust::device_vector<Vec3f>& pos, Vec3f orig, float csize) {
    origin = orig;
    cell_size = csize;
    inv_cell_size = 1.0f / csize;
    const uint32_t n = static_cast<uint32_t>(pos.size());
    if (n == 0) return;

    thrust::device_vector<uint64_t> keys(n);
    sorted_pos_idx.resize(n);
    uint32_t blocks = (n + 255) / 256;
    compute_cell_keys_kernel<<<blocks, 256>>>(
        thrust::raw_pointer_cast(pos.data()), n, origin, inv_cell_size,
        thrust::raw_pointer_cast(keys.data()),
        thrust::raw_pointer_cast(sorted_pos_idx.data()));
    BLASTPOST_CUDA_CHECK(cudaGetLastError());

    thrust::sort_by_key(keys.begin(), keys.end(), sorted_pos_idx.begin());

    unique_cells = keys;
    auto end_it = thrust::unique(unique_cells.begin(), unique_cells.end());
    unique_cells.resize(static_cast<size_t>(end_it - unique_cells.begin()));

    cell_map.build(unique_cells);
    cell_starts.assign(unique_cells.size(), 0U);
    cell_ends.assign(unique_cells.size(), 0U);

    find_cell_boundaries_kernel<<<blocks, 256>>>(
        thrust::raw_pointer_cast(keys.data()), n, cell_map.view(),
        thrust::raw_pointer_cast(cell_starts.data()),
        thrust::raw_pointer_cast(cell_ends.data()));
    BLASTPOST_CUDA_CHECK(cudaGetLastError());
  }
};

__global__ void min_neighbors_kernel(const Vec3f* pos,
                                     uint32_t n,
                                     Vec3f origin,
                                     float inv_cell_size,
                                     float R2,
                                     int min_nbrs,
                                     DeviceHashView cell_map,
                                     const uint32_t* cell_starts,
                                     const uint32_t* cell_ends,
                                     const uint32_t* sorted_pos_idx,
                                     uint8_t* keep_mask) {
  uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  Vec3f p = pos[i];
  int32_t cx = static_cast<int32_t>(floorf((p.x - origin.x) * inv_cell_size));
  int32_t cy = static_cast<int32_t>(floorf((p.y - origin.y) * inv_cell_size));
  int32_t cz = static_cast<int32_t>(floorf((p.z - origin.z) * inv_cell_size));

  int cnt = 0;
#pragma unroll 1
  for (int dz = -1; dz <= 1 && cnt <= min_nbrs; ++dz) {
#pragma unroll 1
    for (int dy = -1; dy <= 1 && cnt <= min_nbrs; ++dy) {
#pragma unroll 1
      for (int dx = -1; dx <= 1 && cnt <= min_nbrs; ++dx) {
        int32_t cid = cell_map.find(pack_coord3(cx + dx, cy + dy, cz + dz));
        if (cid >= 0) {
          uint32_t cs = cell_starts[cid], ce = cell_ends[cid];
          for (uint32_t k = cs; k < ce; ++k) {
            Vec3f pj = pos[sorted_pos_idx[k]];
            float dxp = p.x - pj.x, dyp = p.y - pj.y, dzp = p.z - pj.z;
            if (dxp * dxp + dyp * dyp + dzp * dzp <= R2) {
              if (++cnt > min_nbrs) break;
            }
          }
        }
      }
    }
  }
  keep_mask[i] = (cnt > min_nbrs) ? 1 : 0;
}

__global__ void compute_anisotropy_kernel(const Vec3f* active_pos,
                                          uint32_t n,
                                          Vec3f origin,
                                          float inv_cell_size,
                                          float Rs,
                                          float R,
                                          float kr,
                                          int min_nbrs,
                                          float lambda,
                                          DeviceHashView cell_map,
                                          const uint32_t* cell_starts,
                                          const uint32_t* cell_ends,
                                          const uint32_t* sorted_pos_idx,
                                          Vec3f* eval_pos,
                                          SymMat3* out_G) {
  uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;

  const Vec3f pi = active_pos[i];
  const float inv_Rs = 1.0f / Rs;
  const float inv_Rs3 = inv_Rs * inv_Rs * inv_Rs;
  const float Rs2 = Rs * Rs;

  int32_t cx = static_cast<int32_t>(floorf((pi.x - origin.x) * inv_cell_size));
  int32_t cy = static_cast<int32_t>(floorf((pi.y - origin.y) * inv_cell_size));
  int32_t cz = static_cast<int32_t>(floorf((pi.z - origin.z) * inv_cell_size));

  float w_sum = 0.0f;
  Vec3f d_mean{0.0f, 0.0f, 0.0f};
  float m00 = 0.0f, m01 = 0.0f, m02 = 0.0f, m11 = 0.0f, m12 = 0.0f, m22 = 0.0f;
  int n_cnt = 0;

#pragma unroll 1
  for (int dz = -1; dz <= 1; ++dz) {
#pragma unroll 1
    for (int dy = -1; dy <= 1; ++dy) {
#pragma unroll 1
      for (int dx = -1; dx <= 1; ++dx) {
        int32_t cid = cell_map.find(pack_coord3(cx + dx, cy + dy, cz + dz));
        if (cid >= 0) {
          uint32_t cs = cell_starts[cid], ce = cell_ends[cid];
          for (uint32_t k = cs; k < ce; ++k) {
            Vec3f pj = active_pos[sorted_pos_idx[k]];
            float dxp = pj.x - pi.x, dyp = pj.y - pi.y, dzp = pj.z - pi.z;
            float r2 = dxp * dxp + dyp * dyp + dzp * dzp;
            if (r2 < Rs2) {
              float w = wendland_c2_unit(sqrtf(r2) * inv_Rs, inv_Rs3);
              w_sum += w;
              d_mean.x += dxp * w;
              d_mean.y += dyp * w;
              d_mean.z += dzp * w;
              m00 += w * dxp * dxp;
              m01 += w * dxp * dyp;
              m02 += w * dxp * dzp;
              m11 += w * dyp * dyp;
              m12 += w * dyp * dzp;
              m22 += w * dzp * dzp;
              n_cnt++;
            }
          }
        }
      }
    }
  }

  if (n_cnt < min_nbrs || w_sum <= 1e-20f) {
    float inv_R = 1.0f / R;
    eval_pos[i] = pi;
    out_G[i] = SymMat3{inv_R, 0.0f, 0.0f, inv_R, 0.0f, inv_R, inv_R * inv_R * inv_R};
    return;
  }

  float inv_w = 1.0f / w_sum;
  d_mean.x *= inv_w;
  d_mean.y *= inv_w;
  d_mean.z *= inv_w;

  eval_pos[i] = Vec3f{
      pi.x + d_mean.x * lambda,
      pi.y + d_mean.y * lambda,
      pi.z + d_mean.z * lambda,
  };

  float c00 = fmaxf(0.0f, m00 * inv_w - d_mean.x * d_mean.x);
  float c01 = m01 * inv_w - d_mean.x * d_mean.y;
  float c02 = m02 * inv_w - d_mean.x * d_mean.z;
  float c11 = fmaxf(0.0f, m11 * inv_w - d_mean.y * d_mean.y);
  float c12 = m12 * inv_w - d_mean.y * d_mean.z;
  float c22 = fmaxf(0.0f, m22 * inv_w - d_mean.z * d_mean.z);

  out_G[i] = compute_anisotropic_metric(c00, c01, c02, c11, c12, c22, R, kr);
}

__global__ void count_cell_bricks_kernel(const uint64_t* unique_cells,
                                         uint32_t num_cells,
                                         Vec3f grid_origin,
                                         float cell_size,
                                         float pad,
                                         float h,
                                         bool check_clip,
                                         const DeviceClipPlane* planes, int num_planes, bool union_planes,
                                         bool has_keep_box, DeviceClipBox keep_box,
                                         const DeviceClipBox* excl_boxes, int num_excl_boxes,
                                         uint32_t* out_counts) {
  uint32_t ci = blockIdx.x * blockDim.x + threadIdx.x;
  if (ci >= num_cells) return;
  int32_t cx = 0, cy = 0, cz = 0;
  unpack_coord3(unique_cells[ci], cx, cy, cz);
  float inv_brick = 1.0f / (8.0f * h);
  int32_t bx0 = static_cast<int32_t>(floorf((static_cast<float>(cx) * cell_size - pad) * inv_brick));
  int32_t by0 = static_cast<int32_t>(floorf((static_cast<float>(cy) * cell_size - pad) * inv_brick));
  int32_t bz0 = static_cast<int32_t>(floorf((static_cast<float>(cz) * cell_size - pad) * inv_brick));
  int32_t bx1 = static_cast<int32_t>(floorf((static_cast<float>(cx + 1) * cell_size + pad) * inv_brick));
  int32_t by1 = static_cast<int32_t>(floorf((static_cast<float>(cy + 1) * cell_size + pad) * inv_brick));
  int32_t bz1 = static_cast<int32_t>(floorf((static_cast<float>(cz + 1) * cell_size + pad) * inv_brick));

  uint32_t cnt = 0;
  for (int32_t bz = bz0; bz <= bz1; ++bz) {
    for (int32_t by = by0; by <= by1; ++by) {
      for (int32_t bx = bx0; bx <= bx1; ++bx) {
        if (check_clip) {
          float bcx = grid_origin.x + (static_cast<float>(bx) * 8.0f + 4.0f) * h;
          float bcy = grid_origin.y + (static_cast<float>(by) * 8.0f + 4.0f) * h;
          float bcz = grid_origin.z + (static_cast<float>(bz) * 8.0f + 4.0f) * h;
          float bsdf = eval_clip_sdf(bcx, bcy, bcz, planes, num_planes, union_planes,
                                     has_keep_box, keep_box, excl_boxes, num_excl_boxes);
          if (bsdf < -9.5f * h) continue;
        }
        cnt++;
      }
    }
  }
  out_counts[ci] = cnt;
}

__global__ void emit_cell_bricks_kernel(const uint64_t* unique_cells,
                                        uint32_t num_cells,
                                        Vec3f grid_origin,
                                        float cell_size,
                                        float pad,
                                        float h,
                                        bool check_clip,
                                        const DeviceClipPlane* planes, int num_planes, bool union_planes,
                                        bool has_keep_box, DeviceClipBox keep_box,
                                        const DeviceClipBox* excl_boxes, int num_excl_boxes,
                                        const uint32_t* offsets,
                                        uint64_t* out_keys) {
  uint32_t ci = blockIdx.x * blockDim.x + threadIdx.x;
  if (ci >= num_cells) return;
  int32_t cx = 0, cy = 0, cz = 0;
  unpack_coord3(unique_cells[ci], cx, cy, cz);
  float inv_brick = 1.0f / (8.0f * h);
  int32_t bx0 = static_cast<int32_t>(floorf((static_cast<float>(cx) * cell_size - pad) * inv_brick));
  int32_t by0 = static_cast<int32_t>(floorf((static_cast<float>(cy) * cell_size - pad) * inv_brick));
  int32_t bz0 = static_cast<int32_t>(floorf((static_cast<float>(cz) * cell_size - pad) * inv_brick));
  int32_t bx1 = static_cast<int32_t>(floorf((static_cast<float>(cx + 1) * cell_size + pad) * inv_brick));
  int32_t by1 = static_cast<int32_t>(floorf((static_cast<float>(cy + 1) * cell_size + pad) * inv_brick));
  int32_t bz1 = static_cast<int32_t>(floorf((static_cast<float>(cz + 1) * cell_size + pad) * inv_brick));

  uint32_t dst = offsets[ci];
  for (int32_t bz = bz0; bz <= bz1; ++bz) {
    for (int32_t by = by0; by <= by1; ++by) {
      for (int32_t bx = bx0; bx <= bx1; ++bx) {
        if (check_clip) {
          float bcx = grid_origin.x + (static_cast<float>(bx) * 8.0f + 4.0f) * h;
          float bcy = grid_origin.y + (static_cast<float>(by) * 8.0f + 4.0f) * h;
          float bcz = grid_origin.z + (static_cast<float>(bz) * 8.0f + 4.0f) * h;
          float bsdf = eval_clip_sdf(bcx, bcy, bcz, planes, num_planes, union_planes,
                                     has_keep_box, keep_box, excl_boxes, num_excl_boxes);
          if (bsdf < -9.5f * h) continue;
        }
        out_keys[dst++] = pack_coord3(bx, by, bz);
      }
    }
  }
}

__global__ void build_brick_neighbors_kernel(const uint64_t* brick_keys,
                                             uint32_t num_bricks,
                                             DeviceHashView bmap,
                                             int32_t* out_neighbors) {
  uint32_t bi = blockIdx.x * blockDim.x + threadIdx.x;
  if (bi >= num_bricks) return;
  int32_t bx = 0, by = 0, bz = 0;
  unpack_coord3(brick_keys[bi], bx, by, bz);
  out_neighbors[bi * 8 + 0] = static_cast<int32_t>(bi);
  for (int oct = 1; oct < 8; ++oct) {
    int ox = oct & 1;
    int oy = (oct >> 1) & 1;
    int oz = (oct >> 2) & 1;
    out_neighbors[bi * 8 + oct] = bmap.find(pack_coord3(bx + ox, by + oy, bz + oz));
  }
}

// One CUDA block (256 threads -> 2 voxels/thread) evaluates one 8x8x8 brick using shared-memory tiling!
__global__ void evaluate_bricks_kernel(const uint64_t* brick_keys,
                                       uint32_t num_bricks,
                                       Vec3f grid_origin,
                                       float h,
                                       float R,
                                       float R_eff,
                                       float V_p,
                                       float iso_level,
                                       uint32_t sat_thresh,
                                       bool use_aniso,
                                       const Vec3f* eval_pos,
                                       const SymMat3* aniso_G,
                                       float inv_cell_size,
                                       DeviceHashView cell_map,
                                       const uint32_t* cell_starts,
                                       const uint32_t* cell_ends,
                                       const uint32_t* sorted_pos_idx,
                                       bool apply_capped_clip,
                                       const DeviceClipPlane* planes, int num_planes, bool union_planes,
                                       bool has_keep_box, DeviceClipBox keep_box,
                                       const DeviceClipBox* excl_boxes, int num_excl_boxes,
                                       float* out_values,
                                       uint32_t* out_is_surface_brick) {
  const uint32_t bi = blockIdx.x;
  if (bi >= num_bricks) return;

  __shared__ int32_t sh_bx, sh_by, sh_bz;
  __shared__ int32_t sh_c0x, sh_c0y, sh_c0z, sh_c1x, sh_c1y, sh_c1z;
  __shared__ int sh_saturated;
  __shared__ Vec3f sh_pts[128];
  __shared__ SymMat3 sh_G[128];

  if (threadIdx.x == 0) {
    int32_t bx = 0, by = 0, bz = 0;
    unpack_coord3(brick_keys[bi], bx, by, bz);
    sh_bx = bx;
    sh_by = by;
    sh_bz = bz;

    float bxmin = static_cast<float>(bx * 8) * h;
    float bymin = static_cast<float>(by * 8) * h;
    float bzmin = static_cast<float>(bz * 8) * h;
    float bxmax = bxmin + 7.0f * h;
    float bymax = bymin + 7.0f * h;
    float bzmax = bzmin + 7.0f * h;

    // Extra 2*h margin on saturation check guarantees smooth transition across brick borders
    sh_c0x = static_cast<int32_t>(floorf((bxmin - R_eff - 2.0f * h) * inv_cell_size));
    sh_c0y = static_cast<int32_t>(floorf((bymin - R_eff - 2.0f * h) * inv_cell_size));
    sh_c0z = static_cast<int32_t>(floorf((bzmin - R_eff - 2.0f * h) * inv_cell_size));
    sh_c1x = static_cast<int32_t>(floorf((bxmax + R_eff + 2.0f * h) * inv_cell_size));
    sh_c1y = static_cast<int32_t>(floorf((bymax + R_eff + 2.0f * h) * inv_cell_size));
    sh_c1z = static_cast<int32_t>(floorf((bzmax + R_eff + 2.0f * h) * inv_cell_size));

    bool sat = (iso_level <= 0.65f);
    if (sat && apply_capped_clip) {
      float bcx = grid_origin.x + bxmin + 3.5f * h;
      float bcy = grid_origin.y + bymin + 3.5f * h;
      float bcz = grid_origin.z + bzmin + 3.5f * h;
      float bsdf = eval_clip_sdf(bcx, bcy, bcz, planes, num_planes, union_planes,
                                 has_keep_box, keep_box, excl_boxes, num_excl_boxes);
      if (bsdf < 10.0f * h) sat = false;
    }

    if (sat) {
      for (int32_t cz = sh_c0z; cz <= sh_c1z && sat; ++cz) {
        for (int32_t cy = sh_c0y; cy <= sh_c1y && sat; ++cy) {
          for (int32_t cx = sh_c0x; cx <= sh_c1x && sat; ++cx) {
            int32_t cid = cell_map.find(pack_coord3(cx, cy, cz));
            if (cid < 0 || (cell_ends[cid] - cell_starts[cid]) < sat_thresh) {
              sat = false;
            }
          }
        }
      }
    }

    // Tighten cell loop back to exact [bxmin - R_eff, bxmax + R_eff] for particle gathering
    sh_c0x = static_cast<int32_t>(floorf((bxmin - R_eff) * inv_cell_size));
    sh_c0y = static_cast<int32_t>(floorf((bymin - R_eff) * inv_cell_size));
    sh_c0z = static_cast<int32_t>(floorf((bzmin - R_eff) * inv_cell_size));
    sh_c1x = static_cast<int32_t>(floorf((bxmax + R_eff) * inv_cell_size));
    sh_c1y = static_cast<int32_t>(floorf((bymax + R_eff) * inv_cell_size));
    sh_c1z = static_cast<int32_t>(floorf((bzmax + R_eff) * inv_cell_size));

    sh_saturated = sat ? 1 : 0;
    out_is_surface_brick[bi] = sat ? 0U : 1U;
  }
  __syncthreads();

  float* b_out = out_values + static_cast<size_t>(bi) * 512;
  if (sh_saturated) {
    b_out[threadIdx.x] = 1.0f;
    b_out[threadIdx.x + 256] = 1.0f;
    return;
  }

  // Two voxels per thread: v0 = threadIdx.x, v1 = threadIdx.x + 256
  int v_idx[2] = {static_cast<int>(threadIdx.x), static_cast<int>(threadIdx.x + 256)};
  Vec3f wpos[2];
  float clip_cap[2] = {1e30f, 1e30f};
  bool skip_vox[2] = {false, false};

  for (int m = 0; m < 2; ++m) {
    int lx = v_idx[m] & 7;
    int ly = (v_idx[m] >> 3) & 7;
    int lz = v_idx[m] >> 6;
    wpos[m] = Vec3f{
        grid_origin.x + static_cast<float>(sh_bx * 8 + lx) * h,
        grid_origin.y + static_cast<float>(sh_by * 8 + ly) * h,
        grid_origin.z + static_cast<float>(sh_bz * 8 + lz) * h,
    };
    if (apply_capped_clip) {
      float sdf = eval_clip_sdf(wpos[m].x, wpos[m].y, wpos[m].z,
                                planes, num_planes, union_planes,
                                has_keep_box, keep_box, excl_boxes, num_excl_boxes);
      clip_cap[m] = iso_level + sdf / (2.0f * h);
      if (clip_cap[m] <= 0.0f) skip_vox[m] = true;
    }
  }

  float sum_w[2] = {0.0f, 0.0f};
  const float inv_R = 1.0f / R;
  const float inv_R3 = inv_R * inv_R * inv_R;
  const float R2 = R * R;
  const float Reff2 = R_eff * R_eff;

  for (int32_t cz = sh_c0z; cz <= sh_c1z; ++cz) {
    for (int32_t cy = sh_c0y; cy <= sh_c1y; ++cy) {
      for (int32_t cx = sh_c0x; cx <= sh_c1x; ++cx) {
        int32_t cid = cell_map.find(pack_coord3(cx, cy, cz));
        if (cid < 0) continue;
        uint32_t cs = cell_starts[cid];
        uint32_t ce = cell_ends[cid];

        for (uint32_t base = cs; base < ce; base += 128) {
          uint32_t tile_n = min(128U, ce - base);
          if (threadIdx.x < tile_n) {
            uint32_t pid = sorted_pos_idx[base + threadIdx.x];
            sh_pts[threadIdx.x] = eval_pos[pid];
            if (use_aniso) sh_G[threadIdx.x] = aniso_G[pid];
          }
          __syncthreads();

          if (!use_aniso) {
            for (int m = 0; m < 2; ++m) {
              if (skip_vox[m]) continue;
              Vec3f wp = wpos[m];
              for (uint32_t k = 0; k < tile_n; ++k) {
                Vec3f p = sh_pts[k];
                float dx = wp.x - p.x, dy = wp.y - p.y, dz = wp.z - p.z;
                float d2 = dx * dx + dy * dy + dz * dz;
                if (d2 < R2) {
                  sum_w[m] += wendland_c2_unit(sqrtf(d2) * inv_R, inv_R3);
                }
              }
            }
          } else {
            for (int m = 0; m < 2; ++m) {
              if (skip_vox[m]) continue;
              Vec3f wp = wpos[m];
              for (uint32_t k = 0; k < tile_n; ++k) {
                Vec3f p = sh_pts[k];
                float dx = wp.x - p.x, dy = wp.y - p.y, dz = wp.z - p.z;
                if (dx * dx + dy * dy + dz * dz < Reff2) {
                  float q = sh_G[k].transform_norm(dx, dy, dz);
                  if (q < 1.0f) {
                    sum_w[m] += wendland_c2_unit(q, sh_G[k].det);
                  }
                }
              }
            }
          }
          __syncthreads();
        }
      }
    }
  }

  for (int m = 0; m < 2; ++m) {
    b_out[v_idx[m]] = skip_vox[m] ? clip_cap[m] : fminf(V_p * sum_w[m], clip_cap[m]);
  }
}

__device__ inline float sample_gpu_brick_corner(const float* values,
                                                const int32_t* neighbors,
                                                uint32_t brick_idx,
                                                int vx, int vy, int vz) {
  int ox = (vx >= 8) ? 1 : 0;
  int oy = (vy >= 8) ? 1 : 0;
  int oz = (vz >= 8) ? 1 : 0;
  int oct = ox | (oy << 1) | (oz << 2);
  int32_t nb = neighbors[brick_idx * 8 + oct];
  if (nb < 0) return 0.0f;
  int lx = vx & 7;
  int ly = vy & 7;
  int lz = vz & 7;
  return values[static_cast<size_t>(nb) * 512 + static_cast<size_t>(lx + 8 * (ly + 8 * lz))];
}

__global__ void mc_count_voxels_kernel(uint32_t num_bricks,
                                       const float* values,
                                       const int32_t* neighbors,
                                       float iso_level,
                                       uint32_t* out_edge_counts,
                                       uint32_t* out_tri_counts) {
  uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
  if (gid >= num_bricks * 512) return;
  uint32_t bi = gid >> 9;
  int v = gid & 511;
  int lx = v & 7;
  int ly = (v >> 3) & 7;
  int lz = v >> 6;

  int cube_idx = 0;
  for (int c = 0; c < 8; ++c) {
    float val = sample_gpu_brick_corner(
        values, neighbors, bi,
        lx + d_MC_CORNER_OFFSET[c][0],
        ly + d_MC_CORNER_OFFSET[c][1],
        lz + d_MC_CORNER_OFFSET[c][2]);
    if (val >= iso_level) cube_idx |= (1 << c);
  }

  uint16_t emask = d_MC_EDGE_TABLE[cube_idx];
  if (emask == 0) {
    out_edge_counts[gid] = 0;
    out_tri_counts[gid] = 0;
    return;
  }

  out_edge_counts[gid] = static_cast<uint32_t>(__popc(static_cast<unsigned int>(emask)));
  uint32_t ntris = 0;
  for (int i = 0; d_MC_TRI_TABLE[cube_idx][i] != -1; i += 3) ntris++;
  out_tri_counts[gid] = ntris;
}

struct GpuRawTri {
  uint64_t e0, e1, e2;
};

__global__ void mc_emit_voxels_kernel(const uint64_t* brick_keys,
                                      uint32_t num_bricks,
                                      const float* values,
                                      const int32_t* neighbors,
                                      Vec3f orig,
                                      float h,
                                      float iso_level,
                                      const uint32_t* edge_offsets,
                                      const uint32_t* tri_offsets,
                                      uint64_t* out_edge_ids,
                                      Vec3f* out_edge_pos,
                                      GpuRawTri* out_tris) {
  uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
  if (gid >= num_bricks * 512) return;
  uint32_t bi = gid >> 9;
  int v = gid & 511;
  int lx = v & 7;
  int ly = (v >> 3) & 7;
  int lz = v >> 6;

  float val[8];
  int cube_idx = 0;
  for (int c = 0; c < 8; ++c) {
    val[c] = sample_gpu_brick_corner(
        values, neighbors, bi,
        lx + d_MC_CORNER_OFFSET[c][0],
        ly + d_MC_CORNER_OFFSET[c][1],
        lz + d_MC_CORNER_OFFSET[c][2]);
    if (val[c] >= iso_level) cube_idx |= (1 << c);
  }

  uint16_t emask = d_MC_EDGE_TABLE[cube_idx];
  if (emask == 0) return;

  int32_t bx = 0, by = 0, bz = 0;
  unpack_coord3(brick_keys[bi], bx, by, bz);
  int32_t ix = bx * 8 + lx;
  int32_t iy = by * 8 + ly;
  int32_t iz = bz * 8 + lz;

  uint32_t e_dst = edge_offsets[gid];
  uint64_t cell_eids[12];

  for (int e = 0; e < 12; ++e) {
    if ((emask & (1 << e)) == 0) continue;
    int32_t ex = ix + d_MC_EDGE_CANONICAL[e][0];
    int32_t ey = iy + d_MC_EDGE_CANONICAL[e][1];
    int32_t ez = iz + d_MC_EDGE_CANONICAL[e][2];
    int axis = d_MC_EDGE_CANONICAL[e][3];
    uint64_t eid = pack_edge_id(ex, ey, ez, axis);
    cell_eids[e] = eid;

    int c0 = d_MC_EDGE_CORNERS[e][0];
    int c1 = d_MC_EDGE_CORNERS[e][1];
    float v0 = val[c0], v1 = val[c1];
    float denom = v1 - v0;
    float t = (fabsf(denom) > 1e-12f) ? ((iso_level - v0) / denom) : 0.5f;
    t = fminf(fmaxf(t, 0.0f), 1.0f);

    Vec3f p0{
        orig.x + static_cast<float>(ix + d_MC_CORNER_OFFSET[c0][0]) * h,
        orig.y + static_cast<float>(iy + d_MC_CORNER_OFFSET[c0][1]) * h,
        orig.z + static_cast<float>(iz + d_MC_CORNER_OFFSET[c0][2]) * h,
    };
    Vec3f p1{
        orig.x + static_cast<float>(ix + d_MC_CORNER_OFFSET[c1][0]) * h,
        orig.y + static_cast<float>(iy + d_MC_CORNER_OFFSET[c1][1]) * h,
        orig.z + static_cast<float>(iz + d_MC_CORNER_OFFSET[c1][2]) * h,
    };

    out_edge_ids[e_dst] = eid;
    out_edge_pos[e_dst] = Vec3f{
        p0.x + (p1.x - p0.x) * t,
        p0.y + (p1.y - p0.y) * t,
        p0.z + (p1.z - p0.z) * t,
    };
    e_dst++;
  }

  uint32_t t_dst = tri_offsets[gid];
  for (int i = 0; d_MC_TRI_TABLE[cube_idx][i] != -1; i += 3) {
    uint64_t id0 = cell_eids[static_cast<int>(d_MC_TRI_TABLE[cube_idx][i])];
    uint64_t id1 = cell_eids[static_cast<int>(d_MC_TRI_TABLE[cube_idx][i + 2])];
    uint64_t id2 = cell_eids[static_cast<int>(d_MC_TRI_TABLE[cube_idx][i + 1])];
    out_tris[t_dst++] = GpuRawTri{id0, id1, id2};
  }
}

__global__ void resolve_tri_indices_kernel(const GpuRawTri* raw_tris,
                                           uint32_t num_tris,
                                           DeviceHashView edge_vert_map,
                                           uint32_t* out_indices,
                                           uint8_t* out_valid) {
  uint32_t t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= num_tris) return;
  int32_t i0 = edge_vert_map.find(raw_tris[t].e0);
  int32_t i1 = edge_vert_map.find(raw_tris[t].e1);
  int32_t i2 = edge_vert_map.find(raw_tris[t].e2);
  if (i0 >= 0 && i1 >= 0 && i2 >= 0 && i0 != i1 && i1 != i2 && i2 != i0) {
    out_indices[3 * t + 0] = static_cast<uint32_t>(i0);
    out_indices[3 * t + 1] = static_cast<uint32_t>(i1);
    out_indices[3 * t + 2] = static_cast<uint32_t>(i2);
    out_valid[t] = 1;
  } else {
    out_indices[3 * t + 0] = 0;
    out_indices[3 * t + 1] = 0;
    out_indices[3 * t + 2] = 0;
    out_valid[t] = 0;
  }
}

__global__ void vertex_neighbor_gather_kernel(const Vec3f* verts,
                                              uint32_t nv,
                                              const Vec3f* active_pos,
                                              const uint32_t* active_cloud_idx,
                                              Vec3f origin,
                                              float inv_cell_size,
                                              float R_tf,
                                              DeviceHashView cell_map,
                                              const uint32_t* cell_starts,
                                              const uint32_t* cell_ends,
                                              const uint32_t* sorted_pos_idx,
                                              uint32_t* out_nearest_cid,
                                              uint32_t* out_nbr_cids,
                                              float* out_nbr_weights,
                                              uint8_t* out_nbr_counts) {
  uint32_t vi = blockIdx.x * blockDim.x + threadIdx.x;
  if (vi >= nv) return;

  Vec3f v = verts[vi];
  int32_t cx = static_cast<int32_t>(floorf((v.x - origin.x) * inv_cell_size));
  int32_t cy = static_cast<int32_t>(floorf((v.y - origin.y) * inv_cell_size));
  int32_t cz = static_cast<int32_t>(floorf((v.z - origin.z) * inv_cell_size));

  const float inv_Rtf = 1.0f / R_tf;
  const float inv_Rtf3 = inv_Rtf * inv_Rtf * inv_Rtf;
  const float Rtf2 = R_tf * R_tf;

  float best_d2 = 1e30f;
  uint32_t nearest = active_cloud_idx[0];
  constexpr int MAX_NBR = 32;
  uint8_t count = 0;
  float w_sum = 0.0f;

  uint32_t* my_cids = out_nbr_cids + static_cast<size_t>(vi) * MAX_NBR;
  float* my_ws = out_nbr_weights + static_cast<size_t>(vi) * MAX_NBR;

#pragma unroll 1
  for (int dz = -1; dz <= 1; ++dz) {
#pragma unroll 1
    for (int dy = -1; dy <= 1; ++dy) {
#pragma unroll 1
      for (int dx = -1; dx <= 1; ++dx) {
        int32_t cid = cell_map.find(pack_coord3(cx + dx, cy + dy, cz + dz));
        if (cid >= 0) {
          uint32_t cs = cell_starts[cid], ce = cell_ends[cid];
          for (uint32_t k = cs; k < ce; ++k) {
            uint32_t ap_idx = sorted_pos_idx[k];
            uint32_t orig_idx = active_cloud_idx[ap_idx];
            Vec3f p = active_pos[ap_idx];
            float dxp = v.x - p.x, dyp = v.y - p.y, dzp = v.z - p.z;
            float d2 = dxp * dxp + dyp * dyp + dzp * dzp;
            if (d2 < best_d2) {
              best_d2 = d2;
              nearest = orig_idx;
            }
            if (d2 < Rtf2 && count < MAX_NBR) {
              float w = wendland_c2_unit(sqrtf(d2) * inv_Rtf, inv_Rtf3);
              if (w > 0.0f) {
                my_cids[count] = orig_idx;
                my_ws[count] = w;
                w_sum += w;
                count++;
              }
            }
          }
        }
      }
    }
  }

  if (w_sum > 1e-20f) {
    float inv_w = 1.0f / w_sum;
    for (uint8_t k = 0; k < count; ++k) my_ws[k] *= inv_w;
  } else {
    count = 0;
  }
  out_nearest_cid[vi] = nearest;
  out_nbr_counts[vi] = count;
}

}  // namespace

SurfaceMesh reconstruct_group_cuda(const PointCloud& cloud,
                                   const std::vector<uint32_t>& group_indices,
                                   const std::vector<const FieldArray*>& transfer_fields,
                                   float dp,
                                   float voxel_size,
                                   const SurfaceOptions& opts,
                                   ReconStats* stats_out) {
  SurfaceMesh empty_mesh;
  if (group_indices.empty()) return empty_mesh;

  try {
    ensure_mc_tables_uploaded();

    const float h = voxel_size;
    const float R = std::max(opts.radius_scale * dp, 1.8f * h);
    const float R_eff = (opts.method == ReconMethod::Anisotropic) ? (1.5f * R) : R;
    const float V_p = dp * dp * dp;

    std::vector<DeviceClipPlane> h_planes;
    for (const auto& cp : opts.clip_planes) {
      Vec3f n = normalize(cp.normal);
      h_planes.push_back({cp.point.x, cp.point.y, cp.point.z, n.x, n.y, n.z});
    }
    DeviceClipBox h_kbox{};
    if (opts.keep_box.has_value()) {
      h_kbox = {opts.keep_box->min_pt.x, opts.keep_box->min_pt.y, opts.keep_box->min_pt.z,
                opts.keep_box->max_pt.x, opts.keep_box->max_pt.y, opts.keep_box->max_pt.z};
    }
    std::vector<DeviceClipBox> h_eboxes;
    for (const auto& eb : opts.exclude_boxes) {
      h_eboxes.push_back({eb.min_pt.x, eb.min_pt.y, eb.min_pt.z,
                          eb.max_pt.x, eb.max_pt.y, eb.max_pt.z});
    }
    const bool has_clips = (!h_planes.empty() || opts.keep_box.has_value() || !h_eboxes.empty());
    const bool union_planes = (opts.clip_combine == ClipCombine::Union);

    // 1. Fast host pre-filter (density & clip halo) before PCIe upload
    const FieldArray* dens_arr = opts.min_density.has_value()
                                     ? cloud.find_field(opts.density_field)
                                     : nullptr;
    const float min_dens_val = opts.min_density.value_or(0.0f);
    const float clip_margin = (opts.clip_mode == ClipMode::Particles)
                                  ? 0.0f
                                  : (opts.clip_mode == ClipMode::Capped ? -(R_eff + 2.5f * h) : -1e30f);

    std::vector<uint32_t> active_cloud_idx;
    active_cloud_idx.reserve(group_indices.size());
    AABB active_box;

    for (uint32_t cid : group_indices) {
      if (dens_arr && dens_arr->values[cid] < min_dens_val) continue;
      const Vec3f& p = cloud.points[cid];
      if (has_clips && opts.clip_mode != ClipMode::Mesh) {
        float sdf = eval_clip_sdf(p.x, p.y, p.z,
                                  h_planes.data(), static_cast<int>(h_planes.size()), union_planes,
                                  opts.keep_box.has_value(), h_kbox,
                                  h_eboxes.data(), static_cast<int>(h_eboxes.size()));
        if (sdf < clip_margin) continue;
      }
      active_cloud_idx.push_back(cid);
      active_box.expand(p);
    }

    if (stats_out) {
      stats_out->input_particles = group_indices.size();
      stats_out->active_particles = active_cloud_idx.size();
      stats_out->particle_spacing = dp;
      stats_out->voxel_size = h;
      stats_out->support_radius = R;
      stats_out->used_cuda = true;
    }
    if (active_cloud_idx.empty()) return empty_mesh;

    std::vector<Vec3f> h_active_pos(active_cloud_idx.size());
#pragma omp parallel for
    for (int64_t i = 0; i < static_cast<int64_t>(active_cloud_idx.size()); ++i) {
      h_active_pos[static_cast<size_t>(i)] = cloud.points[active_cloud_idx[static_cast<size_t>(i)]];
    }

    Vec3f center = (active_box.min_pt + active_box.max_pt) * 0.5f;
    const float brick_world = 8.0f * h;
    Vec3f grid_origin{
        std::floor(center.x / brick_world) * brick_world,
        std::floor(center.y / brick_world) * brick_world,
        std::floor(center.z / brick_world) * brick_world,
    };

    thrust::device_vector<Vec3f> d_active_pos = h_active_pos;
    thrust::device_vector<DeviceClipPlane> d_planes = h_planes;
    thrust::device_vector<DeviceClipBox> d_eboxes = h_eboxes;

    // 2. GPU Sparse Spatial Hash
    GpuSpatialHash sh;
    {
      ScopedTimer t("cuda:spatial_hash", opts.verbose);
      sh.build(d_active_pos, grid_origin, R_eff);
      BLASTPOST_CUDA_CHECK(cudaDeviceSynchronize());
    }

    if (opts.min_neighbors > 0) {
      uint32_t np = static_cast<uint32_t>(d_active_pos.size());
      thrust::device_vector<uint8_t> d_keep(np, 0);
      min_neighbors_kernel<<<(np + 255) / 256, 256>>>(
          thrust::raw_pointer_cast(d_active_pos.data()), np,
          sh.origin, sh.inv_cell_size, R * R, opts.min_neighbors,
          sh.cell_map.view(),
          thrust::raw_pointer_cast(sh.cell_starts.data()),
          thrust::raw_pointer_cast(sh.cell_ends.data()),
          thrust::raw_pointer_cast(sh.sorted_pos_idx.data()),
          thrust::raw_pointer_cast(d_keep.data()));
      BLASTPOST_CUDA_CHECK(cudaGetLastError());

      std::vector<uint8_t> h_keep(np);
      thrust::copy(d_keep.begin(), d_keep.end(), h_keep.begin());
      std::vector<uint32_t> f_cidx;
      std::vector<Vec3f> f_pos;
      for (size_t i = 0; i < np; ++i) {
        if (h_keep[i]) {
          f_cidx.push_back(active_cloud_idx[i]);
          f_pos.push_back(h_active_pos[i]);
        }
      }
      active_cloud_idx = std::move(f_cidx);
      h_active_pos = std::move(f_pos);
      if (stats_out) stats_out->active_particles = h_active_pos.size();
      if (h_active_pos.empty()) return empty_mesh;
      d_active_pos = h_active_pos;
      sh.build(d_active_pos, grid_origin, R_eff);
    }

    if (stats_out) stats_out->unique_cells = sh.unique_cells.size();

    // 3. Optional GPU Anisotropic Covariance Pass
    thrust::device_vector<Vec3f> d_eval_pos;
    thrust::device_vector<SymMat3> d_aniso_G;
    const Vec3f* eval_pos_ptr = thrust::raw_pointer_cast(d_active_pos.data());
    const SymMat3* aniso_G_ptr = nullptr;

    if (opts.method == ReconMethod::Anisotropic) {
      ScopedTimer t("cuda:anisotropy", opts.verbose);
      uint32_t np = static_cast<uint32_t>(d_active_pos.size());
      d_eval_pos.resize(np);
      d_aniso_G.resize(np);
      compute_anisotropy_kernel<<<(np + 255) / 256, 256>>>(
          thrust::raw_pointer_cast(d_active_pos.data()), np,
          sh.origin, sh.inv_cell_size, R_eff, R, opts.aniso_kr,
          opts.aniso_min_neighbors, opts.aniso_lambda,
          sh.cell_map.view(),
          thrust::raw_pointer_cast(sh.cell_starts.data()),
          thrust::raw_pointer_cast(sh.cell_ends.data()),
          thrust::raw_pointer_cast(sh.sorted_pos_idx.data()),
          thrust::raw_pointer_cast(d_eval_pos.data()),
          thrust::raw_pointer_cast(d_aniso_G.data()));
      BLASTPOST_CUDA_CHECK(cudaGetLastError());

      sh.build(d_eval_pos, grid_origin, R_eff);
      eval_pos_ptr = thrust::raw_pointer_cast(d_eval_pos.data());
      aniso_G_ptr = thrust::raw_pointer_cast(d_aniso_G.data());
      if (opts.verbose) BLASTPOST_CUDA_CHECK(cudaDeviceSynchronize());
    }

    // 4. GPU Sparse 8x8x8 Active-Brick Discovery
    thrust::device_vector<uint64_t> d_brick_keys;
    thrust::device_vector<int32_t> d_brick_neighbors;
    {
      ScopedTimer t("cuda:brick_alloc", opts.verbose);
      uint32_t nc = static_cast<uint32_t>(sh.unique_cells.size());
      const float pad = R_eff + h;
      const bool check_clip = (has_clips && opts.clip_mode == ClipMode::Capped);
      thrust::device_vector<uint32_t> d_counts(nc, 0);

      count_cell_bricks_kernel<<<(nc + 255) / 256, 256>>>(
          thrust::raw_pointer_cast(sh.unique_cells.data()), nc,
          grid_origin, sh.cell_size, pad, h, check_clip,
          d_planes.empty() ? nullptr : thrust::raw_pointer_cast(d_planes.data()),
          static_cast<int>(d_planes.size()), union_planes,
          opts.keep_box.has_value(), h_kbox,
          d_eboxes.empty() ? nullptr : thrust::raw_pointer_cast(d_eboxes.data()),
          static_cast<int>(d_eboxes.size()),
          thrust::raw_pointer_cast(d_counts.data()));
      BLASTPOST_CUDA_CHECK(cudaGetLastError());

      thrust::device_vector<uint32_t> d_offsets(nc + 1, 0);
      thrust::exclusive_scan(d_counts.begin(), d_counts.end(), d_offsets.begin());
      uint32_t last_cnt = d_counts[nc - 1];
      uint32_t last_off = d_offsets[nc - 1];
      uint32_t total_emitted = last_off + last_cnt;
      if (total_emitted == 0) return empty_mesh;

      d_brick_keys.resize(total_emitted);
      emit_cell_bricks_kernel<<<(nc + 255) / 256, 256>>>(
          thrust::raw_pointer_cast(sh.unique_cells.data()), nc,
          grid_origin, sh.cell_size, pad, h, check_clip,
          d_planes.empty() ? nullptr : thrust::raw_pointer_cast(d_planes.data()),
          static_cast<int>(d_planes.size()), union_planes,
          opts.keep_box.has_value(), h_kbox,
          d_eboxes.empty() ? nullptr : thrust::raw_pointer_cast(d_eboxes.data()),
          static_cast<int>(d_eboxes.size()),
          thrust::raw_pointer_cast(d_offsets.data()),
          thrust::raw_pointer_cast(d_brick_keys.data()));
      BLASTPOST_CUDA_CHECK(cudaGetLastError());

      thrust::sort(d_brick_keys.begin(), d_brick_keys.end());
      auto bend = thrust::unique(d_brick_keys.begin(), d_brick_keys.end());
      d_brick_keys.resize(static_cast<size_t>(bend - d_brick_keys.begin()));

      uint32_t nb = static_cast<uint32_t>(d_brick_keys.size());
      GpuFlatMap bmap;
      bmap.build(d_brick_keys);
      d_brick_neighbors.resize(static_cast<size_t>(nb) * 8);
      build_brick_neighbors_kernel<<<(nb + 255) / 256, 256>>>(
          thrust::raw_pointer_cast(d_brick_keys.data()), nb,
          bmap.view(), thrust::raw_pointer_cast(d_brick_neighbors.data()));
      BLASTPOST_CUDA_CHECK(cudaGetLastError());
      if (opts.verbose) BLASTPOST_CUDA_CHECK(cudaDeviceSynchronize());
    }

    const uint32_t num_bricks = static_cast<uint32_t>(d_brick_keys.size());
    if (stats_out) stats_out->active_bricks = num_bricks;
    if (num_bricks == 0) return empty_mesh;

    // VRAM safety check before allocating brick scalar pool + MC buffers
    size_t free_vram = 0, total_vram = 0;
    if (cudaMemGetInfo(&free_vram, &total_vram) == cudaSuccess) {
      size_t needed_bytes = static_cast<size_t>(num_bricks) * 512 * sizeof(float) * 3;
      if (needed_bytes > static_cast<size_t>(free_vram * 0.85)) {
        std::cerr << "[blastpost] Warning: Sparse brick pool (" << (needed_bytes >> 20)
                  << " MiB) exceeds safe free GPU VRAM (" << (free_vram >> 20)
                  << " MiB); falling back to CPU OpenMP for this group.\n";
        return reconstruct_group_cpu(cloud, group_indices, transfer_fields,
                                     dp, voxel_size, opts, stats_out);
      }
    }

    // 5. Shared-memory tiled Sparse Brick Evaluation
    thrust::device_vector<float> d_values(static_cast<size_t>(num_bricks) * 512, 0.0f);
    {
      ScopedTimer t("cuda:density_eval", opts.verbose);
      const uint32_t sat_thresh = std::max<uint32_t>(
          4U, static_cast<uint32_t>(std::floor(0.68f * std::pow(R_eff / dp, 3.0f))));
      thrust::device_vector<uint32_t> d_surf_flag(num_bricks, 0U);

      evaluate_bricks_kernel<<<num_bricks, 256>>>(
          thrust::raw_pointer_cast(d_brick_keys.data()),
          num_bricks, grid_origin, h, R, R_eff, V_p, opts.iso_level,
          sat_thresh, opts.method == ReconMethod::Anisotropic,
          eval_pos_ptr, aniso_G_ptr, sh.inv_cell_size,
          sh.cell_map.view(),
          thrust::raw_pointer_cast(sh.cell_starts.data()),
          thrust::raw_pointer_cast(sh.cell_ends.data()),
          thrust::raw_pointer_cast(sh.sorted_pos_idx.data()),
          has_clips && opts.clip_mode == ClipMode::Capped,
          d_planes.empty() ? nullptr : thrust::raw_pointer_cast(d_planes.data()),
          static_cast<int>(d_planes.size()), union_planes,
          opts.keep_box.has_value(), h_kbox,
          d_eboxes.empty() ? nullptr : thrust::raw_pointer_cast(d_eboxes.data()),
          static_cast<int>(d_eboxes.size()),
          thrust::raw_pointer_cast(d_values.data()),
          thrust::raw_pointer_cast(d_surf_flag.data()));
      BLASTPOST_CUDA_CHECK(cudaGetLastError());

      if (stats_out) {
        stats_out->surface_bricks = thrust::reduce(d_surf_flag.begin(), d_surf_flag.end(), 0U);
      }
      if (opts.verbose) BLASTPOST_CUDA_CHECK(cudaDeviceSynchronize());
    }

    // 6. GPU Edge-Indexed Marching Cubes
    SurfaceMesh mesh;
    thrust::device_vector<Vec3f> d_unique_verts;
    {
      ScopedTimer t("cuda:marching_cubes", opts.verbose);
      const uint32_t total_vox = num_bricks * 512;
      thrust::device_vector<uint32_t> d_ecounts(total_vox, 0);
      thrust::device_vector<uint32_t> d_tcounts(total_vox, 0);

      mc_count_voxels_kernel<<<(total_vox + 255) / 256, 256>>>(
          num_bricks,
          thrust::raw_pointer_cast(d_values.data()),
          thrust::raw_pointer_cast(d_brick_neighbors.data()),
          opts.iso_level,
          thrust::raw_pointer_cast(d_ecounts.data()),
          thrust::raw_pointer_cast(d_tcounts.data()));
      BLASTPOST_CUDA_CHECK(cudaGetLastError());

      thrust::device_vector<uint32_t> d_eoffs(total_vox, 0);
      thrust::device_vector<uint32_t> d_toffs(total_vox, 0);
      thrust::exclusive_scan(d_ecounts.begin(), d_ecounts.end(), d_eoffs.begin());
      thrust::exclusive_scan(d_tcounts.begin(), d_tcounts.end(), d_toffs.begin());

      uint32_t total_edges = d_eoffs[total_vox - 1] + d_ecounts[total_vox - 1];
      uint32_t total_tris = d_toffs[total_vox - 1] + d_tcounts[total_vox - 1];
      if (total_tris == 0 || total_edges == 0) return empty_mesh;

      thrust::device_vector<uint64_t> d_edge_ids(total_edges);
      thrust::device_vector<Vec3f> d_edge_pos(total_edges);
      thrust::device_vector<GpuRawTri> d_raw_tris(total_tris);

      mc_emit_voxels_kernel<<<(total_vox + 255) / 256, 256>>>(
          thrust::raw_pointer_cast(d_brick_keys.data()),
          num_bricks,
          thrust::raw_pointer_cast(d_values.data()),
          thrust::raw_pointer_cast(d_brick_neighbors.data()),
          grid_origin, h, opts.iso_level,
          thrust::raw_pointer_cast(d_eoffs.data()),
          thrust::raw_pointer_cast(d_toffs.data()),
          thrust::raw_pointer_cast(d_edge_ids.data()),
          thrust::raw_pointer_cast(d_edge_pos.data()),
          thrust::raw_pointer_cast(d_raw_tris.data()));
      BLASTPOST_CUDA_CHECK(cudaGetLastError());

      // Free brick scalar buffer immediately to reclaim VRAM before deduplication
      d_values.clear();
      d_values.shrink_to_fit();

      thrust::sort_by_key(d_edge_ids.begin(), d_edge_ids.end(), d_edge_pos.begin());
      auto new_end = thrust::unique_by_key(d_edge_ids.begin(), d_edge_ids.end(), d_edge_pos.begin());
      size_t nv = static_cast<size_t>(new_end.first - d_edge_ids.begin());
      d_edge_ids.resize(nv);
      d_edge_pos.resize(nv);
      d_unique_verts = std::move(d_edge_pos);

      GpuFlatMap edge_map;
      edge_map.build(d_edge_ids);

      thrust::device_vector<uint32_t> d_indices(static_cast<size_t>(total_tris) * 3);
      thrust::device_vector<uint8_t> d_tri_valid(total_tris, 0);
      resolve_tri_indices_kernel<<<(total_tris + 255) / 256, 256>>>(
          thrust::raw_pointer_cast(d_raw_tris.data()), total_tris,
          edge_map.view(),
          thrust::raw_pointer_cast(d_indices.data()),
          thrust::raw_pointer_cast(d_tri_valid.data()));
      BLASTPOST_CUDA_CHECK(cudaGetLastError());

      mesh.vertices.resize(nv);
      thrust::copy(d_unique_verts.begin(), d_unique_verts.end(), mesh.vertices.begin());

      std::vector<uint32_t> h_indices(d_indices.size());
      std::vector<uint8_t> h_valid(total_tris);
      thrust::copy(d_indices.begin(), d_indices.end(), h_indices.begin());
      thrust::copy(d_tri_valid.begin(), d_tri_valid.end(), h_valid.begin());

      mesh.indices.reserve(h_indices.size());
      for (uint32_t t_idx = 0; t_idx < total_tris; ++t_idx) {
        if (h_valid[t_idx]) {
          mesh.indices.push_back(h_indices[3 * t_idx + 0]);
          mesh.indices.push_back(h_indices[3 * t_idx + 1]);
          mesh.indices.push_back(h_indices[3 * t_idx + 2]);
        }
      }
      if (opts.verbose) BLASTPOST_CUDA_CHECK(cudaDeviceSynchronize());
    }

    if (mesh.empty()) return mesh;

    // 7. GPU Spatial-Hash Neighbor Gather + Multi-Field Host Evaluation
    // Gathering the <=32 neighbor particle IDs & normalized weights per vertex on GPU avoids
    // uploading gigabytes of 26M-particle field arrays over PCIe!
    if (!transfer_fields.empty()) {
      ScopedTimer t("cuda:field_transfer", opts.verbose);
      if (opts.method == ReconMethod::Anisotropic) {
        sh.build(d_active_pos, grid_origin, R_eff);
      }

      const uint32_t nv = static_cast<uint32_t>(mesh.vertices.size());
      constexpr int MAX_NBR = 32;
      const float R_tf = std::max(R, 2.2f * dp);

      thrust::device_vector<uint32_t> d_active_cidx = active_cloud_idx;
      thrust::device_vector<uint32_t> d_nearest(nv);
      thrust::device_vector<uint32_t> d_nbr_cids(static_cast<size_t>(nv) * MAX_NBR);
      thrust::device_vector<float> d_nbr_ws(static_cast<size_t>(nv) * MAX_NBR);
      thrust::device_vector<uint8_t> d_nbr_cnts(nv);

      vertex_neighbor_gather_kernel<<<(nv + 255) / 256, 256>>>(
          thrust::raw_pointer_cast(d_unique_verts.data()), nv,
          thrust::raw_pointer_cast(d_active_pos.data()),
          thrust::raw_pointer_cast(d_active_cidx.data()),
          sh.origin, sh.inv_cell_size, R_tf,
          sh.cell_map.view(),
          thrust::raw_pointer_cast(sh.cell_starts.data()),
          thrust::raw_pointer_cast(sh.cell_ends.data()),
          thrust::raw_pointer_cast(sh.sorted_pos_idx.data()),
          thrust::raw_pointer_cast(d_nearest.data()),
          thrust::raw_pointer_cast(d_nbr_cids.data()),
          thrust::raw_pointer_cast(d_nbr_ws.data()),
          thrust::raw_pointer_cast(d_nbr_cnts.data()));
      BLASTPOST_CUDA_CHECK(cudaGetLastError());

      std::vector<uint32_t> h_nearest(nv);
      std::vector<uint32_t> h_nbr_cids(static_cast<size_t>(nv) * MAX_NBR);
      std::vector<float> h_nbr_ws(static_cast<size_t>(nv) * MAX_NBR);
      std::vector<uint8_t> h_nbr_cnts(nv);
      thrust::copy(d_nearest.begin(), d_nearest.end(), h_nearest.begin());
      thrust::copy(d_nbr_cids.begin(), d_nbr_cids.end(), h_nbr_cids.begin());
      thrust::copy(d_nbr_ws.begin(), d_nbr_ws.end(), h_nbr_ws.begin());
      thrust::copy(d_nbr_cnts.begin(), d_nbr_cnts.end(), h_nbr_cnts.begin());

      for (const FieldArray* fa : transfer_fields) {
        int nc = fa->num_components;
        MeshAttribute ma;
        ma.name = fa->name;
        ma.num_components = nc;
        ma.values.assign(static_cast<size_t>(nv) * static_cast<size_t>(nc), 0.0f);

        bool is_disc = (fa->original_type == ScalarType::UInt8 ||
                        fa->original_type == ScalarType::Int32 ||
                        fa->name == "Material_ID" || fa->name == "ObjectID");

#pragma omp parallel for
        for (int64_t vi = 0; vi < static_cast<int64_t>(nv); ++vi) {
          size_t v = static_cast<size_t>(vi);
          uint8_t cnt = h_nbr_cnts[v];
          if (is_disc || cnt == 0) {
            uint32_t cidx = h_nearest[v];
            for (int c = 0; c < nc; ++c) {
              ma.values[v * static_cast<size_t>(nc) + static_cast<size_t>(c)] =
                  fa->values[static_cast<size_t>(cidx) * static_cast<size_t>(nc) + static_cast<size_t>(c)];
            }
          } else {
            const uint32_t* cids = h_nbr_cids.data() + v * MAX_NBR;
            const float* ws = h_nbr_ws.data() + v * MAX_NBR;
            for (int c = 0; c < nc; ++c) {
              float acc = 0.0f;
              for (uint8_t k = 0; k < cnt; ++k) {
                acc += ws[k] * fa->values[static_cast<size_t>(cids[k]) * static_cast<size_t>(nc) + static_cast<size_t>(c)];
              }
              ma.values[v * static_cast<size_t>(nc) + static_cast<size_t>(c)] = acc;
            }
          }
        }
        mesh.attributes.push_back(std::move(ma));

        if (nc == 3) {
          const auto& vec_vals = mesh.attributes.back().values;
          MeshAttribute mag_a;
          mag_a.name = fa->name + "_mag";
          mag_a.num_components = 1;
          mag_a.values.resize(nv);
#pragma omp parallel for
          for (int64_t vi = 0; vi < static_cast<int64_t>(nv); ++vi) {
            size_t v = static_cast<size_t>(vi);
            float vx = vec_vals[v * 3 + 0];
            float vy = vec_vals[v * 3 + 1];
            float vz = vec_vals[v * 3 + 2];
            mag_a.values[v] = std::sqrt(vx * vx + vy * vy + vz * vz);
          }
          mesh.attributes.push_back(std::move(mag_a));
        }
      }
    }

    return mesh;
  } catch (const std::exception& e) {
    std::cerr << "[blastpost] CUDA backend exception (" << e.what()
              << "), falling back to OpenMP CPU backend.\n";
    cudaGetLastError();
    return reconstruct_group_cpu(cloud, group_indices, transfer_fields,
                                 dp, voxel_size, opts, stats_out);
  }
}

}  // namespace blastpost

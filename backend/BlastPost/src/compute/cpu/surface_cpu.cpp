#include "compute/surface_backend.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#ifdef _OPENMP
#include <omp.h>
#endif
#include "blastpost/core/timer.hpp"
#include "blastpost/mesh/marching_cubes.hpp"
#include "compute/spatial_hash.hpp"

namespace blastpost {

namespace {

// Open-addressing flat hash map: uint64_t key -> uint32_t value (UINT64_MAX = empty)
struct FlatKeyMap {
  uint64_t mask = 0;
  std::vector<uint64_t> keys;
  std::vector<uint32_t> vals;

  static inline uint64_t hash64(uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
  }

  void build(const std::vector<uint64_t>& sorted_unique_keys) {
    size_t n = sorted_unique_keys.size();
    size_t cap = 16;
    while (cap < n * 2 + 8) cap <<= 1;
    mask = static_cast<uint64_t>(cap - 1);
    keys.assign(cap, std::numeric_limits<uint64_t>::max());
    vals.assign(cap, 0U);

    for (size_t i = 0; i < n; ++i) {
      uint64_t k = sorted_unique_keys[i];
      uint64_t slot = hash64(k) & mask;
      while (keys[slot] != std::numeric_limits<uint64_t>::max()) {
        slot = (slot + 1) & mask;
      }
      keys[slot] = k;
      vals[slot] = static_cast<uint32_t>(i);
    }
  }

  inline int32_t find(uint64_t k) const {
    if (keys.empty()) return -1;
    uint64_t slot = hash64(k) & mask;
    while (true) {
      uint64_t cur = keys[slot];
      if (cur == k) return static_cast<int32_t>(vals[slot]);
      if (cur == std::numeric_limits<uint64_t>::max()) return -1;
      slot = (slot + 1) & mask;
    }
  }
};

struct CpuSpatialHash {
  Vec3f origin{0.0f, 0.0f, 0.0f};
  float cell_size = 1.0f;
  float inv_cell_size = 1.0f;
  std::vector<uint32_t> sorted_pos_idx;  // indices into active_pos (0 .. N_active-1)
  std::vector<uint64_t> unique_cells;
  std::vector<uint32_t> cell_starts;
  std::vector<uint32_t> cell_ends;
  FlatKeyMap cell_map;

  void build(const std::vector<Vec3f>& active_pos, Vec3f orig, float csize) {
    origin = orig;
    cell_size = csize;
    inv_cell_size = 1.0f / csize;
    const size_t n = active_pos.size();
    if (n == 0) return;

    struct KeyIdx {
      uint64_t key;
      uint32_t idx;
    };
    std::vector<KeyIdx> pairs(n);
#pragma omp parallel for
    for (int64_t i = 0; i < static_cast<int64_t>(n); ++i) {
      const Vec3f& p = active_pos[static_cast<size_t>(i)];
      int32_t cx = static_cast<int32_t>(std::floor((p.x - origin.x) * inv_cell_size));
      int32_t cy = static_cast<int32_t>(std::floor((p.y - origin.y) * inv_cell_size));
      int32_t cz = static_cast<int32_t>(std::floor((p.z - origin.z) * inv_cell_size));
      pairs[static_cast<size_t>(i)] = {pack_coord3(cx, cy, cz), static_cast<uint32_t>(i)};
    }

    std::sort(pairs.begin(), pairs.end(),
              [](const KeyIdx& a, const KeyIdx& b) { return a.key < b.key; });

    sorted_pos_idx.resize(n);
    unique_cells.clear();
    cell_starts.clear();
    cell_ends.clear();
    unique_cells.reserve(n / 4 + 16);
    cell_starts.reserve(n / 4 + 16);
    cell_ends.reserve(n / 4 + 16);

    for (size_t i = 0; i < n; ++i) {
      sorted_pos_idx[i] = pairs[i].idx;
      if (i == 0 || pairs[i].key != pairs[i - 1].key) {
        if (i > 0) cell_ends.push_back(static_cast<uint32_t>(i));
        unique_cells.push_back(pairs[i].key);
        cell_starts.push_back(static_cast<uint32_t>(i));
      }
    }
    cell_ends.push_back(static_cast<uint32_t>(n));
    cell_map.build(unique_cells);
  }
};

}  // namespace

float estimate_particle_spacing_cpu(const std::vector<Vec3f>& points,
                                    const std::vector<uint32_t>& indices) {
  const size_t n = indices.size();
  if (n < 2) return 1e-3f;

  // Subsample up to 65,536 particles for spatial bounds, and build local spatial hash around up to 200k points
  const size_t ref_limit = std::min<size_t>(n, 250000);
  const size_t stride = std::max<size_t>(1, n / ref_limit);
  std::vector<Vec3f> ref_pts;
  ref_pts.reserve(ref_limit);
  AABB box;
  // Take a contiguous slice + strided coverage so dense local neighborhoods remain intact!
  const size_t contig = std::min<size_t>(n, 150000);
  for (size_t i = 0; i < contig; ++i) {
    const Vec3f& p = points[indices[i]];
    ref_pts.push_back(p);
    box.expand(p);
  }
  for (size_t i = contig; i < n; i += stride) {
    const Vec3f& p = points[indices[i]];
    box.expand(p);
  }

  Vec3f ext = box.extent();
  float vol_est = std::max(ext.x, 1e-9f) * std::max(ext.y, 1e-9f) * std::max(ext.z, 1e-9f);
  float rough_dp = std::cbrt(vol_est / static_cast<float>(n));
  if (!(rough_dp > 1e-9f)) rough_dp = 1e-3f;

  // Two-stage spatial hash refinement so even very sparse domains get exact nearest-neighbor dp
  for (int pass = 0; pass < 2; ++pass) {
    float csize = rough_dp * 2.5f;
    CpuSpatialHash sh;
    sh.build(ref_pts, box.min_pt, csize);

    const size_t query_n = std::min<size_t>(ref_pts.size(), 4096);
    const size_t q_stride = std::max<size_t>(1, ref_pts.size() / query_n);
    std::vector<float> nn_dists;
    nn_dists.reserve(query_n);

    for (size_t qi = 0; qi < ref_pts.size(); qi += q_stride) {
      const Vec3f& q = ref_pts[qi];
      int32_t cx = static_cast<int32_t>(std::floor((q.x - sh.origin.x) * sh.inv_cell_size));
      int32_t cy = static_cast<int32_t>(std::floor((q.y - sh.origin.y) * sh.inv_cell_size));
      int32_t cz = static_cast<int32_t>(std::floor((q.z - sh.origin.z) * sh.inv_cell_size));
      float best_d2 = std::numeric_limits<float>::max();

      for (int dz = -1; dz <= 1; ++dz) {
        for (int dy = -1; dy <= 1; ++dy) {
          for (int dx = -1; dx <= 1; ++dx) {
            int32_t cid = sh.cell_map.find(pack_coord3(cx + dx, cy + dy, cz + dz));
            if (cid < 0) continue;
            for (uint32_t k = sh.cell_starts[cid]; k < sh.cell_ends[cid]; ++k) {
              uint32_t pj = sh.sorted_pos_idx[k];
              if (pj == qi) continue;
              Vec3f diff = q - ref_pts[pj];
              float d2 = dot(diff, diff);
              if (d2 > 1e-24f && d2 < best_d2) best_d2 = d2;
            }
          }
        }
      }
      if (best_d2 < std::numeric_limits<float>::max() * 0.5f) {
        nn_dists.push_back(std::sqrt(best_d2));
      }
    }

    if (nn_dists.size() >= 8) {
      size_t mid = nn_dists.size() / 2;
      std::nth_element(nn_dists.begin(), nn_dists.begin() + static_cast<ptrdiff_t>(mid), nn_dists.end());
      rough_dp = nn_dists[mid];
      break;
    } else {
      rough_dp *= 0.25f;
    }
  }

  return rough_dp;
}

SurfaceMesh reconstruct_group_cpu(const PointCloud& cloud,
                                  const std::vector<uint32_t>& group_indices,
                                  const std::vector<const FieldArray*>& transfer_fields,
                                  float dp,
                                  float voxel_size,
                                  const SurfaceOptions& opts,
                                  ReconStats* stats_out) {
  SurfaceMesh empty_mesh;
  if (group_indices.empty()) return empty_mesh;

  const float h = voxel_size;
  const float R = std::max(opts.radius_scale * dp, 1.8f * h);
  const float R_eff = (opts.method == ReconMethod::Anisotropic) ? (1.5f * R) : R;
  const float V_p = dp * dp * dp;

  // Build clip structures
  std::vector<DeviceClipPlane> dplanes;
  for (const auto& cp : opts.clip_planes) {
    Vec3f n = normalize(cp.normal);
    dplanes.push_back({cp.point.x, cp.point.y, cp.point.z, n.x, n.y, n.z});
  }
  DeviceClipBox dkbox{};
  if (opts.keep_box.has_value()) {
    dkbox = {opts.keep_box->min_pt.x, opts.keep_box->min_pt.y, opts.keep_box->min_pt.z,
             opts.keep_box->max_pt.x, opts.keep_box->max_pt.y, opts.keep_box->max_pt.z};
  }
  std::vector<DeviceClipBox> deboxes;
  for (const auto& eb : opts.exclude_boxes) {
    deboxes.push_back({eb.min_pt.x, eb.min_pt.y, eb.min_pt.z,
                       eb.max_pt.x, eb.max_pt.y, eb.max_pt.z});
  }
  const bool has_clips = (!dplanes.empty() || opts.keep_box.has_value() || !deboxes.empty());
  const bool union_planes = (opts.clip_combine == ClipCombine::Union);

  // 1. Pre-filter particles by Particle_Density and clip halo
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
                                dplanes.data(), static_cast<int>(dplanes.size()), union_planes,
                                opts.keep_box.has_value(), dkbox,
                                deboxes.data(), static_cast<int>(deboxes.size()));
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
    stats_out->used_cuda = false;
  }
  if (active_cloud_idx.empty()) return empty_mesh;

  std::vector<Vec3f> active_pos(active_cloud_idx.size());
#pragma omp parallel for
  for (int64_t i = 0; i < static_cast<int64_t>(active_cloud_idx.size()); ++i) {
    active_pos[static_cast<size_t>(i)] = cloud.points[active_cloud_idx[static_cast<size_t>(i)]];
  }

  // Align grid origin to global world origin (0,0,0) quantized to voxel_size so multi-frame animations
  // and multi-material boundaries never jitter!
  // Shift by a fixed large reference near active_box center quantized to 8*h so edge IDs stay well inside 20-bit range.
  Vec3f center = (active_box.min_pt + active_box.max_pt) * 0.5f;
  const float brick_world = 8.0f * h;
  Vec3f grid_origin{
      std::floor(center.x / brick_world) * brick_world,
      std::floor(center.y / brick_world) * brick_world,
      std::floor(center.z / brick_world) * brick_world,
  };

  // 2. Build sparse spatial hash
  CpuSpatialHash sh;
  {
    ScopedTimer t("cpu:spatial_hash", opts.verbose);
    sh.build(active_pos, grid_origin, R_eff);
  }

  // Optional geometric min_neighbors filter
  if (opts.min_neighbors > 0) {
    const float R2 = R * R;
    std::vector<uint8_t> keep_mask(active_pos.size(), 0);
#pragma omp parallel for schedule(dynamic, 256)
    for (int64_t idx = 0; idx < static_cast<int64_t>(active_pos.size()); ++idx) {
      const Vec3f& p = active_pos[static_cast<size_t>(idx)];
      int32_t cx = static_cast<int32_t>(std::floor((p.x - sh.origin.x) * sh.inv_cell_size));
      int32_t cy = static_cast<int32_t>(std::floor((p.y - sh.origin.y) * sh.inv_cell_size));
      int32_t cz = static_cast<int32_t>(std::floor((p.z - sh.origin.z) * sh.inv_cell_size));
      int cnt = 0;
      for (int dz = -1; dz <= 1 && cnt <= opts.min_neighbors; ++dz) {
        for (int dy = -1; dy <= 1 && cnt <= opts.min_neighbors; ++dy) {
          for (int dx = -1; dx <= 1 && cnt <= opts.min_neighbors; ++dx) {
            int32_t cid = sh.cell_map.find(pack_coord3(cx + dx, cy + dy, cz + dz));
            if (cid < 0) continue;
            for (uint32_t k = sh.cell_starts[cid]; k < sh.cell_ends[cid]; ++k) {
              Vec3f diff = p - active_pos[sh.sorted_pos_idx[k]];
              if (dot(diff, diff) <= R2) {
                if (++cnt > opts.min_neighbors) break;
              }
            }
          }
        }
      }
      if (cnt > opts.min_neighbors) keep_mask[static_cast<size_t>(idx)] = 1;
    }

    std::vector<uint32_t> filtered_cidx;
    std::vector<Vec3f> filtered_pos;
    filtered_cidx.reserve(active_pos.size());
    filtered_pos.reserve(active_pos.size());
    for (size_t i = 0; i < active_pos.size(); ++i) {
      if (keep_mask[i]) {
        filtered_cidx.push_back(active_cloud_idx[i]);
        filtered_pos.push_back(active_pos[i]);
      }
    }
    active_cloud_idx = std::move(filtered_cidx);
    active_pos = std::move(filtered_pos);
    if (stats_out) stats_out->active_particles = active_pos.size();
    if (active_pos.empty()) return empty_mesh;
    sh.build(active_pos, grid_origin, R_eff);
  }

  if (stats_out) stats_out->unique_cells = sh.unique_cells.size();

  // 3. Optional Yu-Turk Anisotropic Covariance & Laplacian Position Smoothing
  std::vector<Vec3f> eval_pos = active_pos;
  std::vector<SymMat3> aniso_G;
  if (opts.method == ReconMethod::Anisotropic) {
    ScopedTimer t("cpu:anisotropy", opts.verbose);
    const size_t np = active_pos.size();
    aniso_G.resize(np);
    const float Rs = R_eff;
    const float inv_Rs = 1.0f / Rs;
    const float inv_Rs3 = inv_Rs * inv_Rs * inv_Rs;
    const float inv_R = 1.0f / R;
    const SymMat3 iso_fallback{inv_R, 0.0f, 0.0f, inv_R, 0.0f, inv_R, inv_R * inv_R * inv_R};

#pragma omp parallel for schedule(dynamic, 256)
    for (int64_t idx = 0; idx < static_cast<int64_t>(np); ++idx) {
      size_t i = static_cast<size_t>(idx);
      const Vec3f pi = active_pos[i];
      int32_t cx = static_cast<int32_t>(std::floor((pi.x - sh.origin.x) * sh.inv_cell_size));
      int32_t cy = static_cast<int32_t>(std::floor((pi.y - sh.origin.y) * sh.inv_cell_size));
      int32_t cz = static_cast<int32_t>(std::floor((pi.z - sh.origin.z) * sh.inv_cell_size));

      float w_sum = 0.0f;
      Vec3f d_mean{0.0f, 0.0f, 0.0f};
      float m00 = 0.0f, m01 = 0.0f, m02 = 0.0f, m11 = 0.0f, m12 = 0.0f, m22 = 0.0f;
      int n_cnt = 0;

      for (int dz = -1; dz <= 1; ++dz) {
        for (int dy = -1; dy <= 1; ++dy) {
          for (int dx = -1; dx <= 1; ++dx) {
            int32_t cid = sh.cell_map.find(pack_coord3(cx + dx, cy + dy, cz + dz));
            if (cid < 0) continue;
            for (uint32_t k = sh.cell_starts[cid]; k < sh.cell_ends[cid]; ++k) {
              const Vec3f& pj = active_pos[sh.sorted_pos_idx[k]];
              Vec3f d = pj - pi;
              float r2 = dot(d, d);
              if (r2 >= Rs * Rs) continue;
              float w = wendland_c2_unit(std::sqrt(r2) * inv_Rs, inv_Rs3);
              w_sum += w;
              d_mean += d * w;
              m00 += w * d.x * d.x;
              m01 += w * d.x * d.y;
              m02 += w * d.x * d.z;
              m11 += w * d.y * d.y;
              m12 += w * d.y * d.z;
              m22 += w * d.z * d.z;
              n_cnt++;
            }
          }
        }
      }

      if (n_cnt < opts.aniso_min_neighbors || w_sum <= 1e-20f) {
        aniso_G[i] = iso_fallback;
        continue;
      }
      float inv_w = 1.0f / w_sum;
      d_mean = d_mean * inv_w;
      eval_pos[i] = pi + d_mean * opts.aniso_lambda;

      float c00 = std::max(0.0f, m00 * inv_w - d_mean.x * d_mean.x);
      float c01 = m01 * inv_w - d_mean.x * d_mean.y;
      float c02 = m02 * inv_w - d_mean.x * d_mean.z;
      float c11 = std::max(0.0f, m11 * inv_w - d_mean.y * d_mean.y);
      float c12 = m12 * inv_w - d_mean.y * d_mean.z;
      float c22 = std::max(0.0f, m22 * inv_w - d_mean.z * d_mean.z);

      aniso_G[i] = compute_anisotropic_metric(c00, c01, c02, c11, c12, c22, R, opts.aniso_kr);
    }
    // Rebuild spatial hash if positions shifted
    sh.build(eval_pos, grid_origin, R_eff);
  }

  // 4. Allocate Sparse 8x8x8 Active Bricks from unique occupied spatial hash cells
  SparseBrickGrid brick_grid;
  brick_grid.origin = grid_origin;
  brick_grid.voxel_size = h;
  {
    ScopedTimer t("cpu:brick_alloc", opts.verbose);
    const float pad = R_eff + h;
    const float inv_brick = 1.0f / (8.0f * h);

    std::vector<std::vector<uint64_t>> thread_bkeys;
#pragma omp parallel
    {
      int tid = 0, nthreads = 1;
#ifdef _OPENMP
      tid = omp_get_thread_num();
      nthreads = omp_get_num_threads();
#endif
#pragma omp single
      thread_bkeys.resize(static_cast<size_t>(nthreads));

      auto& local = thread_bkeys[static_cast<size_t>(tid)];
#pragma omp for schedule(static)
      for (int64_t ci = 0; ci < static_cast<int64_t>(sh.unique_cells.size()); ++ci) {
        int32_t cx = 0, cy = 0, cz = 0;
        unpack_coord3(sh.unique_cells[static_cast<size_t>(ci)], cx, cy, cz);
        float xmin = static_cast<float>(cx) * sh.cell_size - pad;
        float ymin = static_cast<float>(cy) * sh.cell_size - pad;
        float zmin = static_cast<float>(cz) * sh.cell_size - pad;
        float xmax = static_cast<float>(cx + 1) * sh.cell_size + pad;
        float ymax = static_cast<float>(cy + 1) * sh.cell_size + pad;
        float zmax = static_cast<float>(cz + 1) * sh.cell_size + pad;

        int32_t bx0 = static_cast<int32_t>(std::floor(xmin * inv_brick));
        int32_t by0 = static_cast<int32_t>(std::floor(ymin * inv_brick));
        int32_t bz0 = static_cast<int32_t>(std::floor(zmin * inv_brick));
        int32_t bx1 = static_cast<int32_t>(std::floor(xmax * inv_brick));
        int32_t by1 = static_cast<int32_t>(std::floor(ymax * inv_brick));
        int32_t bz1 = static_cast<int32_t>(std::floor(zmax * inv_brick));

        for (int32_t bz = bz0; bz <= bz1; ++bz) {
          for (int32_t by = by0; by <= by1; ++by) {
            for (int32_t bx = bx0; bx <= bx1; ++bx) {
              if (has_clips && opts.clip_mode == ClipMode::Capped) {
                // Check brick center against conservative diagonal radius sqrt(3)*4*h + 2*h
                float bcx = grid_origin.x + (static_cast<float>(bx) * 8.0f + 4.0f) * h;
                float bcy = grid_origin.y + (static_cast<float>(by) * 8.0f + 4.0f) * h;
                float bcz = grid_origin.z + (static_cast<float>(bz) * 8.0f + 4.0f) * h;
                float bsdf = eval_clip_sdf(bcx, bcy, bcz,
                                           dplanes.data(), static_cast<int>(dplanes.size()), union_planes,
                                           opts.keep_box.has_value(), dkbox,
                                           deboxes.data(), static_cast<int>(deboxes.size()));
                if (bsdf < -9.5f * h) continue;
              }
              local.push_back(pack_coord3(bx, by, bz));
            }
          }
        }
      }
    }

    size_t total_raw = 0;
    for (const auto& v : thread_bkeys) total_raw += v.size();
    brick_grid.brick_keys.resize(total_raw);
    size_t off = 0;
    for (const auto& v : thread_bkeys) {
      std::copy(v.begin(), v.end(), brick_grid.brick_keys.begin() + static_cast<ptrdiff_t>(off));
      off += v.size();
    }
    std::sort(brick_grid.brick_keys.begin(), brick_grid.brick_keys.end());
    brick_grid.brick_keys.erase(
        std::unique(brick_grid.brick_keys.begin(), brick_grid.brick_keys.end()),
        brick_grid.brick_keys.end());

    const size_t nb = brick_grid.brick_keys.size();
    FlatKeyMap bmap;
    bmap.build(brick_grid.brick_keys);
    brick_grid.neighbors.resize(nb);

#pragma omp parallel for
    for (int64_t bi = 0; bi < static_cast<int64_t>(nb); ++bi) {
      int32_t bx = 0, by = 0, bz = 0;
      unpack_coord3(brick_grid.brick_keys[static_cast<size_t>(bi)], bx, by, bz);
      for (int oct = 0; oct < 8; ++oct) {
        int ox = oct & 1;
        int oy = (oct >> 1) & 1;
        int oz = (oct >> 2) & 1;
        brick_grid.neighbors[static_cast<size_t>(bi)][oct] =
            (oct == 0) ? static_cast<int32_t>(bi)
                       : bmap.find(pack_coord3(bx + ox, by + oy, bz + oz));
      }
    }
    brick_grid.values.assign(nb * 512, 0.0f);
  }

  const size_t num_bricks = brick_grid.brick_keys.size();
  if (stats_out) stats_out->active_bricks = num_bricks;
  if (num_bricks == 0) return empty_mesh;

  // 5. Evaluate Sparse Bricks (with deep-interior saturation fast-path!)
  {
    ScopedTimer t("cpu:density_eval", opts.verbose);
    const float inv_R = 1.0f / R;
    const float inv_R3 = inv_R * inv_R * inv_R;
    const float R2 = R * R;
    const float Reff2 = R_eff * R_eff;
    const bool use_aniso = (opts.method == ReconMethod::Anisotropic);
    // Expected particle count per cell of volume R_eff^3 inside saturated solid is (R_eff / dp)^3.
    // If all 27 cells around a brick exceed 0.65 * (R_eff / dp)^3 and brick is far from clip planes,
    // phi(x) is guaranteed >= 0.75 > iso everywhere inside the brick!
    const uint32_t sat_thresh = std::max<uint32_t>(
        4U, static_cast<uint32_t>(std::floor(0.68f * std::pow(R_eff / dp, 3.0f))));
    size_t surf_bricks_cnt = 0;

#pragma omp parallel for schedule(dynamic, 16) reduction(+ : surf_bricks_cnt)
    for (int64_t bi = 0; bi < static_cast<int64_t>(num_bricks); ++bi) {
      int32_t bx = 0, by = 0, bz = 0;
      unpack_coord3(brick_grid.brick_keys[static_cast<size_t>(bi)], bx, by, bz);
      float* bvals = brick_grid.values.data() + static_cast<size_t>(bi) * 512;

      const float bxmin = static_cast<float>(bx * 8) * h;
      const float bymin = static_cast<float>(by * 8) * h;
      const float bzmin = static_cast<float>(bz * 8) * h;
      const float bxmax = bxmin + 7.0f * h;
      const float bymax = bymin + 7.0f * h;
      const float bzmax = bzmin + 7.0f * h;

      int32_t c0x = static_cast<int32_t>(std::floor((bxmin - R_eff - 2.0f * h) * sh.inv_cell_size));
      int32_t c0y = static_cast<int32_t>(std::floor((bymin - R_eff - 2.0f * h) * sh.inv_cell_size));
      int32_t c0z = static_cast<int32_t>(std::floor((bzmin - R_eff - 2.0f * h) * sh.inv_cell_size));
      int32_t c1x = static_cast<int32_t>(std::floor((bxmax + R_eff + 2.0f * h) * sh.inv_cell_size));
      int32_t c1y = static_cast<int32_t>(std::floor((bymax + R_eff + 2.0f * h) * sh.inv_cell_size));
      int32_t c1z = static_cast<int32_t>(std::floor((bzmax + R_eff + 2.0f * h) * sh.inv_cell_size));

      // Check deep-interior saturation
      bool all_saturated = (opts.iso_level <= 0.65f);
      if (all_saturated && has_clips && opts.clip_mode == ClipMode::Capped) {
        float bcx = grid_origin.x + bxmin + 3.5f * h;
        float bcy = grid_origin.y + bymin + 3.5f * h;
        float bcz = grid_origin.z + bzmin + 3.5f * h;
        float bsdf = eval_clip_sdf(bcx, bcy, bcz,
                                   dplanes.data(), static_cast<int>(dplanes.size()), union_planes,
                                   opts.keep_box.has_value(), dkbox,
                                   deboxes.data(), static_cast<int>(deboxes.size()));
        if (bsdf < 10.0f * h) all_saturated = false;
      }

      // Collect candidate particles overlapping this brick's expanded AABB once per brick!
      // Brick + support is tiny (~16^3 voxels -> ~50-250 particles), making per-voxel evaluation
      // completely free of hash lookups!
      std::vector<uint32_t> brick_particles;
      brick_particles.reserve(256);

      for (int32_t cz = c0z; cz <= c1z; ++cz) {
        for (int32_t cy = c0y; cy <= c1y; ++cy) {
          for (int32_t cx = c0x; cx <= c1x; ++cx) {
            int32_t cid = sh.cell_map.find(pack_coord3(cx, cy, cz));
            if (cid < 0) {
              all_saturated = false;
              continue;
            }
            uint32_t cs = sh.cell_starts[cid];
            uint32_t ce = sh.cell_ends[cid];
            if ((ce - cs) < sat_thresh) all_saturated = false;
            for (uint32_t k = cs; k < ce; ++k) {
              uint32_t pid = sh.sorted_pos_idx[k];
              const Vec3f& p = eval_pos[pid];
              float lx = p.x - grid_origin.x;
              float ly = p.y - grid_origin.y;
              float lz = p.z - grid_origin.z;
              if (lx >= bxmin - R_eff && lx <= bxmax + R_eff &&
                  ly >= bymin - R_eff && ly <= bymax + R_eff &&
                  lz >= bzmin - R_eff && lz <= bzmax + R_eff) {
                brick_particles.push_back(pid);
              }
            }
          }
        }
      }

      if (brick_particles.empty()) {
        continue;
      }
      if (all_saturated) {
        std::fill(bvals, bvals + 512, 1.0f);
        continue;
      }
      surf_bricks_cnt++;

      for (int lz = 0; lz < 8; ++lz) {
        float wz = grid_origin.z + static_cast<float>(bz * 8 + lz) * h;
        for (int ly = 0; ly < 8; ++ly) {
          float wy = grid_origin.y + static_cast<float>(by * 8 + ly) * h;
          for (int lx = 0; lx < 8; ++lx) {
            float wx = grid_origin.x + static_cast<float>(bx * 8 + lx) * h;

            float clip_cap = 1e30f;
            if (has_clips && opts.clip_mode == ClipMode::Capped) {
              float sdf = eval_clip_sdf(wx, wy, wz,
                                        dplanes.data(), static_cast<int>(dplanes.size()), union_planes,
                                        opts.keep_box.has_value(), dkbox,
                                        deboxes.data(), static_cast<int>(deboxes.size()));
              clip_cap = opts.iso_level + sdf / (2.0f * h);
              if (clip_cap <= 0.0f) {
                bvals[lx + 8 * (ly + 8 * lz)] = clip_cap;
                continue;
              }
            }

            float sum_w = 0.0f;
            if (!use_aniso) {
              for (uint32_t pid : brick_particles) {
                const Vec3f& p = eval_pos[pid];
                float dx = wx - p.x, dy = wy - p.y, dz = wz - p.z;
                float d2 = dx * dx + dy * dy + dz * dz;
                if (d2 < R2) {
                  sum_w += wendland_c2_unit(std::sqrt(d2) * inv_R, inv_R3);
                }
              }
            } else {
              for (uint32_t pid : brick_particles) {
                const Vec3f& p = eval_pos[pid];
                float dx = wx - p.x, dy = wy - p.y, dz = wz - p.z;
                if (dx * dx + dy * dy + dz * dz < Reff2) {
                  const SymMat3& G = aniso_G[pid];
                  float q = G.transform_norm(dx, dy, dz);
                  if (q < 1.0f) {
                    sum_w += wendland_c2_unit(q, G.det);
                  }
                }
              }
            }
            float phi = V_p * sum_w;
            bvals[lx + 8 * (ly + 8 * lz)] = std::min(phi, clip_cap);
          }
        }
      }
    }
    if (stats_out) stats_out->surface_bricks = surf_bricks_cnt;
  }

  // 6. Sparse Marching Cubes
  SurfaceMesh mesh;
  {
    ScopedTimer t("cpu:marching_cubes", opts.verbose);
    mesh = extract_marching_cubes_cpu(brick_grid, opts.iso_level);
  }
  if (mesh.empty()) return mesh;

  // 7. Transfer requested fields onto surface vertices via Spatial Hash
  if (!transfer_fields.empty()) {
    ScopedTimer t("cpu:field_transfer", opts.verbose);
    // Rebuild hash on unshifted active_pos if anisotropic shifted eval_pos
    if (opts.method == ReconMethod::Anisotropic) {
      sh.build(active_pos, grid_origin, R_eff);
    }
    const size_t nv = mesh.num_vertices();
    const float R_tf = std::max(R, 2.2f * dp);
    const float inv_Rtf = 1.0f / R_tf;
    const float inv_Rtf3 = inv_Rtf * inv_Rtf * inv_Rtf;
    const float Rtf2 = R_tf * R_tf;

    // Prepare output attributes (plus <name>_mag for 3-component vectors)
    struct OutAttrMap {
      const FieldArray* src;
      size_t attr_idx;
      int mag_attr_idx;  // >= 0 if 3-component vector
      bool discrete_id;
    };
    std::vector<OutAttrMap> attr_maps;
    for (const FieldArray* fa : transfer_fields) {
      MeshAttribute ma;
      ma.name = fa->name;
      ma.num_components = fa->num_components;
      ma.values.assign(nv * static_cast<size_t>(fa->num_components), 0.0f);
      size_t idx = mesh.attributes.size();
      mesh.attributes.push_back(std::move(ma));

      int mag_idx = -1;
      if (fa->num_components == 3) {
        MeshAttribute mag_a;
        mag_a.name = fa->name + "_mag";
        mag_a.num_components = 1;
        mag_a.values.assign(nv, 0.0f);
        mag_idx = static_cast<int>(mesh.attributes.size());
        mesh.attributes.push_back(std::move(mag_a));
      }
      bool is_disc = (fa->original_type == ScalarType::UInt8 ||
                      fa->original_type == ScalarType::Int32 ||
                      fa->name == "Material_ID" || fa->name == "ObjectID");
      attr_maps.push_back({fa, idx, mag_idx, is_disc});
    }

#pragma omp parallel for schedule(dynamic, 256)
    for (int64_t vi = 0; vi < static_cast<int64_t>(nv); ++vi) {
      size_t v_idx = static_cast<size_t>(vi);
      const Vec3f& v = mesh.vertices[v_idx];
      int32_t cx = static_cast<int32_t>(std::floor((v.x - sh.origin.x) * sh.inv_cell_size));
      int32_t cy = static_cast<int32_t>(std::floor((v.y - sh.origin.y) * sh.inv_cell_size));
      int32_t cz = static_cast<int32_t>(std::floor((v.z - sh.origin.z) * sh.inv_cell_size));

      float w_sum = 0.0f;
      float best_d2 = std::numeric_limits<float>::max();
      uint32_t nearest_cid = active_cloud_idx[0];

      // Small stack accumulator for all requested fields (typically <= 16 floats)
      std::vector<float> accum(mesh.attributes.size() * 3, 0.0f);

      for (int dz = -1; dz <= 1; ++dz) {
        for (int dy = -1; dy <= 1; ++dy) {
          for (int dx = -1; dx <= 1; ++dx) {
            int32_t cid = sh.cell_map.find(pack_coord3(cx + dx, cy + dy, cz + dz));
            if (cid < 0) continue;
            for (uint32_t k = sh.cell_starts[cid]; k < sh.cell_ends[cid]; ++k) {
              uint32_t ap_idx = sh.sorted_pos_idx[k];
              uint32_t orig_idx = active_cloud_idx[ap_idx];
              Vec3f diff = v - active_pos[ap_idx];
              float d2 = dot(diff, diff);
              if (d2 < best_d2) {
                best_d2 = d2;
                nearest_cid = orig_idx;
              }
              if (d2 < Rtf2) {
                float w = wendland_c2_unit(std::sqrt(d2) * inv_Rtf, inv_Rtf3);
                w_sum += w;
                for (size_t m = 0; m < attr_maps.size(); ++m) {
                  if (attr_maps[m].discrete_id) continue;
                  const FieldArray* src = attr_maps[m].src;
                  int nc = src->num_components;
                  for (int c = 0; c < nc; ++c) {
                    accum[m * 3 + static_cast<size_t>(c)] +=
                        w * src->values[static_cast<size_t>(orig_idx) * static_cast<size_t>(nc) + static_cast<size_t>(c)];
                  }
                }
              }
            }
          }
        }
      }

      for (size_t m = 0; m < attr_maps.size(); ++m) {
        const auto& am = attr_maps[m];
        int nc = am.src->num_components;
        auto& out_vec = mesh.attributes[am.attr_idx].values;
        if (am.discrete_id || w_sum <= 1e-20f) {
          for (int c = 0; c < nc; ++c) {
            out_vec[v_idx * static_cast<size_t>(nc) + static_cast<size_t>(c)] =
                am.src->values[static_cast<size_t>(nearest_cid) * static_cast<size_t>(nc) + static_cast<size_t>(c)];
          }
        } else {
          float inv_w = 1.0f / w_sum;
          for (int c = 0; c < nc; ++c) {
            out_vec[v_idx * static_cast<size_t>(nc) + static_cast<size_t>(c)] =
                accum[m * 3 + static_cast<size_t>(c)] * inv_w;
          }
        }
        if (am.mag_attr_idx >= 0) {
          float vx = out_vec[v_idx * 3 + 0];
          float vy = out_vec[v_idx * 3 + 1];
          float vz = out_vec[v_idx * 3 + 2];
          mesh.attributes[static_cast<size_t>(am.mag_attr_idx)].values[v_idx] =
              std::sqrt(vx * vx + vy * vy + vz * vz);
        }
      }
    }
  }

  return mesh;
}

}  // namespace blastpost

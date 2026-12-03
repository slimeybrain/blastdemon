#include "blastpost/mesh/marching_cubes.hpp"

#include <algorithm>
#include <cmath>
#ifdef _OPENMP
#include <omp.h>
#endif
#include "compute/spatial_hash.hpp"
#include "mesh/mc_tables.hpp"

namespace blastpost {

namespace {

inline float sample_brick_corner(const SparseBrickGrid& grid,
                                 size_t brick_idx,
                                 int vx, int vy, int vz) {
  int ox = (vx >= 8) ? 1 : 0;
  int oy = (vy >= 8) ? 1 : 0;
  int oz = (vz >= 8) ? 1 : 0;
  int oct = ox | (oy << 1) | (oz << 2);
  int32_t nb = grid.neighbors[brick_idx][oct];
  if (nb < 0) return 0.0f;
  int lx = vx & 7;
  int ly = vy & 7;
  int lz = vz & 7;
  return grid.values[static_cast<size_t>(nb) * 512 + static_cast<size_t>(lx + 8 * (ly + 8 * lz))];
}

struct EmittedEdgeVert {
  uint64_t edge_id;
  Vec3f pos;
};

struct RawTri {
  uint64_t e0, e1, e2;
};

}  // namespace

SurfaceMesh extract_marching_cubes_cpu(const SparseBrickGrid& grid, float iso_level) {
  SurfaceMesh mesh;
  const size_t num_bricks = grid.brick_keys.size();
  if (num_bricks == 0) return mesh;

  const float h = grid.voxel_size;
  const Vec3f orig = grid.origin;

  std::vector<std::vector<EmittedEdgeVert>> thread_edges;
  std::vector<std::vector<RawTri>> thread_tris;

#pragma omp parallel
  {
    int tid = 0;
    int nthreads = 1;
#ifdef _OPENMP
    tid = omp_get_thread_num();
    nthreads = omp_get_num_threads();
#endif
#pragma omp single
    {
      thread_edges.resize(static_cast<size_t>(nthreads));
      thread_tris.resize(static_cast<size_t>(nthreads));
    }

    auto& local_edges = thread_edges[static_cast<size_t>(tid)];
    auto& local_tris = thread_tris[static_cast<size_t>(tid)];

#pragma omp for schedule(dynamic, 32)
    for (int64_t b = 0; b < static_cast<int64_t>(num_bricks); ++b) {
      int32_t bx = 0, by = 0, bz = 0;
      unpack_coord3(grid.brick_keys[static_cast<size_t>(b)], bx, by, bz);
      const int32_t base_ix = bx * 8;
      const int32_t base_iy = by * 8;
      const int32_t base_iz = bz * 8;

      for (int lz = 0; lz < 8; ++lz) {
        for (int ly = 0; ly < 8; ++ly) {
          for (int lx = 0; lx < 8; ++lx) {
            float val[8];
            int cube_idx = 0;
            for (int c = 0; c < 8; ++c) {
              val[c] = sample_brick_corner(
                  grid, static_cast<size_t>(b),
                  lx + MC_CORNER_OFFSET[c][0],
                  ly + MC_CORNER_OFFSET[c][1],
                  lz + MC_CORNER_OFFSET[c][2]);
              if (val[c] >= iso_level) {
                cube_idx |= (1 << c);
              }
            }

            uint16_t edge_mask = MC_EDGE_TABLE[cube_idx];
            if (edge_mask == 0) continue;

            const int32_t ix = base_ix + lx;
            const int32_t iy = base_iy + ly;
            const int32_t iz = base_iz + lz;

            uint64_t cell_edge_ids[12];
            for (int e = 0; e < 12; ++e) {
              if ((edge_mask & (1 << e)) == 0) continue;
              int32_t ex = ix + MC_EDGE_CANONICAL[e][0];
              int32_t ey = iy + MC_EDGE_CANONICAL[e][1];
              int32_t ez = iz + MC_EDGE_CANONICAL[e][2];
              int axis = MC_EDGE_CANONICAL[e][3];
              uint64_t eid = pack_edge_id(ex, ey, ez, axis);
              cell_edge_ids[e] = eid;

              // Only compute vertex position if this edge belongs canonically to avoid redundant math,
              // or emit and deduplicate cleanly by edge_id.
              int c0 = MC_EDGE_CORNERS[e][0];
              int c1 = MC_EDGE_CORNERS[e][1];
              float v0 = val[c0];
              float v1 = val[c1];
              float denom = v1 - v0;
              float t = (std::fabs(denom) > 1e-12f) ? ((iso_level - v0) / denom) : 0.5f;
              t = std::clamp(t, 0.0f, 1.0f);

              Vec3f p0{
                  orig.x + static_cast<float>(ix + MC_CORNER_OFFSET[c0][0]) * h,
                  orig.y + static_cast<float>(iy + MC_CORNER_OFFSET[c0][1]) * h,
                  orig.z + static_cast<float>(iz + MC_CORNER_OFFSET[c0][2]) * h,
              };
              Vec3f p1{
                  orig.x + static_cast<float>(ix + MC_CORNER_OFFSET[c1][0]) * h,
                  orig.y + static_cast<float>(iy + MC_CORNER_OFFSET[c1][1]) * h,
                  orig.z + static_cast<float>(iz + MC_CORNER_OFFSET[c1][2]) * h,
              };
              local_edges.push_back({eid, p0 + (p1 - p0) * t});
            }

            const int8_t* tri_row = MC_TRI_TABLE[cube_idx];
            for (int i = 0; tri_row[i] != -1; i += 3) {
              // Outward CCW winding for val >= iso inside
              uint64_t id0 = cell_edge_ids[static_cast<int>(tri_row[i])];
              uint64_t id1 = cell_edge_ids[static_cast<int>(tri_row[i + 2])];
              uint64_t id2 = cell_edge_ids[static_cast<int>(tri_row[i + 1])];
              if (id0 != id1 && id1 != id2 && id2 != id0) {
                local_tris.push_back({id0, id1, id2});
              }
            }
          }
        }
      }
    }
  }

  // Merge and deduplicate edge vertices via sorted edge_id array (much faster & more compact than std::unordered_map!)
  size_t total_edge_emits = 0;
  size_t total_tris = 0;
  for (const auto& v : thread_edges) total_edge_emits += v.size();
  for (const auto& t : thread_tris) total_tris += t.size();
  if (total_tris == 0) return mesh;

  std::vector<EmittedEdgeVert> all_edges(total_edge_emits);
  size_t e_off = 0;
  for (const auto& v : thread_edges) {
    if (!v.empty()) {
      std::copy(v.begin(), v.end(), all_edges.begin() + static_cast<ptrdiff_t>(e_off));
      e_off += v.size();
    }
  }
  std::sort(all_edges.begin(), all_edges.end(),
            [](const EmittedEdgeVert& a, const EmittedEdgeVert& b) {
              return a.edge_id < b.edge_id;
            });

  std::vector<uint64_t> unique_ids;
  unique_ids.reserve(total_edge_emits / 3 + 16);
  mesh.vertices.reserve(total_edge_emits / 3 + 16);
  for (size_t i = 0; i < all_edges.size(); ++i) {
    if (i == 0 || all_edges[i].edge_id != all_edges[i - 1].edge_id) {
      unique_ids.push_back(all_edges[i].edge_id);
      mesh.vertices.push_back(all_edges[i].pos);
    }
  }

  mesh.indices.resize(total_tris * 3);
  std::vector<size_t> tri_offsets(thread_tris.size() + 1, 0);
  for (size_t i = 0; i < thread_tris.size(); ++i) {
    tri_offsets[i + 1] = tri_offsets[i] + thread_tris[i].size();
  }

#pragma omp parallel for schedule(static)
  for (int64_t tid = 0; tid < static_cast<int64_t>(thread_tris.size()); ++tid) {
    const auto& ltris = thread_tris[static_cast<size_t>(tid)];
    size_t base = tri_offsets[static_cast<size_t>(tid)];
    for (size_t k = 0; k < ltris.size(); ++k) {
      auto lookup = [&](uint64_t eid) -> uint32_t {
        auto it = std::lower_bound(unique_ids.begin(), unique_ids.end(), eid);
        return static_cast<uint32_t>(it - unique_ids.begin());
      };
      mesh.indices[3 * (base + k) + 0] = lookup(ltris[k].e0);
      mesh.indices[3 * (base + k) + 1] = lookup(ltris[k].e1);
      mesh.indices[3 * (base + k) + 2] = lookup(ltris[k].e2);
    }
  }

  return mesh;
}

}  // namespace blastpost

#pragma once

#include <array>
#include <cstdint>
#include <vector>
#include "blastpost/core/types.hpp"

namespace blastpost {

struct SparseBrickGrid {
  Vec3f origin{0.0f, 0.0f, 0.0f};
  float voxel_size = 1.0f;
  std::vector<uint64_t> brick_keys;                  // Sorted unique packed (bx, by, bz)
  std::vector<std::array<int32_t, 8>> neighbors;     // [brick_idx][octant 0..7] -> brick_idx or -1
  std::vector<float> values;                         // size = num_bricks * 512 (lx + 8*(ly + 8*lz))
};

SurfaceMesh extract_marching_cubes_cpu(const SparseBrickGrid& grid, float iso_level);

}  // namespace blastpost

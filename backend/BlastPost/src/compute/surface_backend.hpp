#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>
#include "blastpost/core/types.hpp"

namespace blastpost {

struct ReconStats {
  size_t input_particles = 0;
  size_t active_particles = 0;
  size_t unique_cells = 0;
  size_t active_bricks = 0;
  size_t surface_bricks = 0;
  float particle_spacing = 0.0f;
  float voxel_size = 0.0f;
  float support_radius = 0.0f;
  bool used_cuda = false;
};

// Estimates median nearest-neighbor particle spacing dp using a fast subsampled spatial hash.
float estimate_particle_spacing_cpu(const std::vector<Vec3f>& points,
                                    const std::vector<uint32_t>& indices);

// Reconstructs a single material/object group's surface mesh on CPU (OpenMP)
// and transfers requested fields from cloud onto mesh.attributes.
SurfaceMesh reconstruct_group_cpu(const PointCloud& cloud,
                                  const std::vector<uint32_t>& group_indices,
                                  const std::vector<const FieldArray*>& transfer_fields,
                                  float dp,
                                  float voxel_size,
                                  const SurfaceOptions& opts,
                                  ReconStats* stats_out = nullptr);

#ifdef BLASTPOST_USE_CUDA
SurfaceMesh reconstruct_group_cuda(const PointCloud& cloud,
                                   const std::vector<uint32_t>& group_indices,
                                   const std::vector<const FieldArray*>& transfer_fields,
                                   float dp,
                                   float voxel_size,
                                   const SurfaceOptions& opts,
                                   ReconStats* stats_out = nullptr);
#endif

}  // namespace blastpost

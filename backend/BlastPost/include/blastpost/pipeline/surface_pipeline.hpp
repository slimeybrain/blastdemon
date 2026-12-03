#pragma once

#include <string>
#include <vector>
#include "blastpost/core/types.hpp"
#include "compute/surface_backend.hpp"

namespace blastpost {

struct GroupSurfaceResult {
  int group_id = 0;
  std::string group_prefix;  // e.g. "mat" or "obj" or ""
  SurfaceMesh mesh;
  ReconStats stats;
};

// Reconstructs independent surface meshes per group (e.g. Material_ID) from an in-memory PointCloud.
// Updates io_dp and io_voxel_size if <= 0 on entry so callers can lock them across animation frames.
std::vector<GroupSurfaceResult> reconstruct_point_cloud_surfaces(
    const PointCloud& cloud,
    const SurfaceOptions& opts,
    float& io_dp,
    float& io_voxel_size);

// Runs single-file or batch VTU -> surface mesh pipeline.
void run_surface_pipeline(const std::vector<std::string>& input_files,
                          const std::string& output_arg,
                          const std::string& out_dir,
                          const SurfaceOptions& opts);

// Runs single-file or batch VTU -> filtered/strided point-cloud PLY export.
void run_points_pipeline(const std::vector<std::string>& input_files,
                         const std::string& output_arg,
                         const std::string& out_dir,
                         const PointsOptions& opts);

// Prints detailed metadata & summary statistics for a VTU file.
void run_info_command(const std::string& input_file);

}  // namespace blastpost

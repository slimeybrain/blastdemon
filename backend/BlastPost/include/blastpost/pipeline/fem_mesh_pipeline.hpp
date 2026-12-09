#pragma once

#include <string>
#include <vector>
#include "blastpost/core/types.hpp"

namespace blastpost {

struct FemMeshOptions {
  std::string group_by = "Part_ID";  // "Part_ID", "Material_ID", or "none"
  bool merge_groups = false;
  bool flat_normals = false;
  float crease_angle_deg = 35.0f;
  float scale = 1.0f;
  char up_axis = 'z';  // 'z' or 'y'
  std::string color_by;
  std::string colormap = "turbo";
  bool has_color_range = false;
  float color_min = 0.0f;
  float color_max = 1.0f;
  std::vector<MeshFormat> formats = {MeshFormat::Ply};
  bool ascii = false;
  std::string output_path;
  std::string out_dir;
  bool export_pinballs = true;
  bool verbose = false;
};

struct FemMeshResult {
  size_t solid_cells = 0;
  size_t boundary_faces = 0;
  size_t output_triangles = 0;
  size_t free_pinballs = 0;
  std::vector<std::string> written_files;
};

FemMeshResult run_fem_mesh_pipeline(const std::string& vtu_path, const FemMeshOptions& opts);

}  // namespace blastpost

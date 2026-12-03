#pragma once

#include <cstdint>
#include <string>
#include <vector>
#include "blastpost/core/types.hpp"

namespace blastpost {

struct VtuArrayInfo {
  std::string name;
  ScalarType type = ScalarType::Float32;
  int num_components = 1;
  std::string format;  // "appended", "binary", "ascii"
  uint64_t offset = 0;
};

struct VtuMetadata {
  std::string file_path;
  size_t num_points = 0;
  size_t num_cells = 0;
  bool little_endian = true;
  bool header_uint64 = false;
  bool zlib_compressed = false;
  std::string appended_encoding;  // "raw" or "base64"
  uint64_t appended_data_file_offset = 0;
  VtuArrayInfo points_array;
  std::vector<VtuArrayInfo> point_data_arrays;
};

// Fast header-only inspection without decompressing point/cell buffers.
VtuMetadata inspect_vtu(const std::string& path);

// Selective VTU point cloud reader.
// If requested_fields contains "all", loads all PointData arrays.
// Otherwise loads only Points + any PointData array whose name appears in requested_fields.
PointCloud read_vtu_points(const std::string& path,
                           const std::vector<std::string>& requested_fields = {"all"},
                           bool verbose = false);

std::string scalar_type_name(ScalarType t);

}  // namespace blastpost

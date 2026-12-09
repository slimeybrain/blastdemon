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

struct VtuUnstructuredGrid {
  std::vector<Vec3f> points;
  std::vector<int32_t> connectivity;
  std::vector<int32_t> offsets;
  std::vector<uint8_t> types;
  std::vector<FieldArray> point_fields;
  std::vector<FieldArray> cell_fields;
};

// Full VTU UnstructuredGrid reader (Points + Cells connectivity/offsets/types + PointData + CellData).
VtuUnstructuredGrid read_vtu_unstructured_grid(const std::string& path, bool verbose = false);

std::string scalar_type_name(ScalarType t);

}  // namespace blastpost

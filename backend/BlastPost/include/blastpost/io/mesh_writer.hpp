#pragma once

#include <string>
#include <vector>
#include "blastpost/core/types.hpp"

namespace blastpost {

void write_mesh(const std::string& path,
                const SurfaceMesh& mesh,
                MeshFormat format = MeshFormat::Ply,
                bool ascii = false);

void write_point_cloud_ply(const std::string& path,
                           const std::vector<Vec3f>& points,
                           const std::vector<RGBColor>& colors,
                           const std::vector<MeshAttribute>& attributes,
                           bool ascii = false);

MeshFormat parse_mesh_format(const std::string& fmt_or_ext);
std::string mesh_format_extension(MeshFormat fmt);

}  // namespace blastpost

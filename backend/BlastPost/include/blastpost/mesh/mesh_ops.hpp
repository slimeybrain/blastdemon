#pragma once

#include <cstddef>
#include <optional>
#include <string>
#include <utility>
#include <vector>
#include "blastpost/core/types.hpp"

namespace blastpost {

void compute_vertex_normals(SurfaceMesh& mesh);

// Volume-preserving Taubin (lambda/mu) smoothing.
// Vertices on active clip planes (within plane_eps) or open boundaries are pinned/constrained.
void taubin_smooth(SurfaceMesh& mesh,
                   int iterations,
                   const std::vector<ClipPlane>& clip_planes = {},
                   float plane_eps = 1e-5f,
                   float lambda = 0.50f,
                   float mu = -0.53f);

// Removes disconnected triangle components smaller than min_tris and compacts vertices/attributes.
void filter_small_components(SurfaceMesh& mesh, size_t min_tris);

// Garland-Heckbert Quadric Error Metric (QEM) mesh simplification with normal-flip prevention,
// clip-plane crease preservation, and linear vertex attribute interpolation.
void decimate_mesh_qem(SurfaceMesh& mesh,
                       size_t target_tris,
                       const std::vector<ClipPlane>& clip_planes = {},
                       float plane_eps = 1e-5f);

// Open-shell triangle clipping for ClipMode::Mesh.
void clip_mesh_uncapped(SurfaceMesh& mesh,
                        const std::vector<ClipPlane>& clip_planes,
                        ClipCombine clip_combine,
                        const std::optional<ClipBox>& keep_box,
                        const std::vector<ClipBox>& exclude_boxes);

// Bakes RGB vertex colors from a scalar mesh attribute (or 3-vector magnitude).
bool bake_vertex_colors(SurfaceMesh& mesh,
                        const std::string& field_name,
                        const std::string& colormap,
                        const std::optional<std::pair<float, float>>& range = std::nullopt);

RGBColor sample_colormap(float t, const std::string& colormap);

// Applies coordinate scaling and optional right-handed Y-up -> Z-up rotation.
void transform_mesh(SurfaceMesh& mesh, float scale, UpAxis up_axis);
void transform_points(std::vector<Vec3f>& points, float scale, UpAxis up_axis);

// Computes signed enclosed volume (assumes closed outward-oriented mesh).
double compute_signed_volume(const SurfaceMesh& mesh);

// Appends src into dst (merging vertices, indices, colors, and matching attributes).
void append_mesh(SurfaceMesh& dst, const SurfaceMesh& src);

}  // namespace blastpost

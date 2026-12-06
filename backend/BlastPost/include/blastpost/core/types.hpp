#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <vector>

namespace blastpost {

struct Vec3f {
  float x = 0.0f;
  float y = 0.0f;
  float z = 0.0f;

  constexpr Vec3f() = default;
  constexpr Vec3f(float x_, float y_, float z_) : x(x_), y(y_), z(z_) {}

  constexpr Vec3f operator+(const Vec3f& o) const { return {x + o.x, y + o.y, z + o.z}; }
  constexpr Vec3f operator-(const Vec3f& o) const { return {x - o.x, y - o.y, z - o.z}; }
  constexpr Vec3f operator*(float s) const { return {x * s, y * s, z * s}; }
  constexpr Vec3f operator/(float s) const { return {x / s, y / s, z / s}; }
  Vec3f& operator+=(const Vec3f& o) {
    x += o.x;
    y += o.y;
    z += o.z;
    return *this;
  }
  Vec3f& operator*=(float s) {
    x *= s;
    y *= s;
    z *= s;
    return *this;
  }
};

inline constexpr float dot(const Vec3f& a, const Vec3f& b) {
  return a.x * b.x + a.y * b.y + a.z * b.z;
}

inline constexpr Vec3f cross(const Vec3f& a, const Vec3f& b) {
  return {
      a.y * b.z - a.z * b.y,
      a.z * b.x - a.x * b.z,
      a.x * b.y - a.y * b.x,
  };
}

inline float length(const Vec3f& v) { return std::sqrt(dot(v, v)); }

inline Vec3f normalize(const Vec3f& v) {
  float len = length(v);
  return (len > 1e-20f) ? (v / len) : Vec3f{0.0f, 0.0f, 1.0f};
}

struct AABB {
  Vec3f min_pt{std::numeric_limits<float>::max(),
               std::numeric_limits<float>::max(),
               std::numeric_limits<float>::max()};
  Vec3f max_pt{std::numeric_limits<float>::lowest(),
               std::numeric_limits<float>::lowest(),
               std::numeric_limits<float>::lowest()};

  void expand(const Vec3f& p) {
    min_pt.x = std::min(min_pt.x, p.x);
    min_pt.y = std::min(min_pt.y, p.y);
    min_pt.z = std::min(min_pt.z, p.z);
    max_pt.x = std::max(max_pt.x, p.x);
    max_pt.y = std::max(max_pt.y, p.y);
    max_pt.z = std::max(max_pt.z, p.z);
  }

  bool valid() const { return min_pt.x <= max_pt.x; }
  Vec3f extent() const { return max_pt - min_pt; }
};

enum class ScalarType {
  Float32,
  Float64,
  Int32,
  Int64,
  UInt8,
  Int8,
  UInt16,
  Int16,
  UInt32,
  UInt64
};

struct FieldArray {
  std::string name;
  int num_components = 1;
  ScalarType original_type = ScalarType::Float32;
  // Stored normalized as float32 on host for fast uniform GPU/CPU transfer (size = num_points * num_components)
  std::vector<float> values;
};

struct PointCloud {
  std::vector<Vec3f> points;
  std::vector<FieldArray> fields;

  size_t size() const { return points.size(); }

  const FieldArray* find_field(const std::string& name) const {
    for (const auto& f : fields) {
      if (f.name == name) return &f;
    }
    return nullptr;
  }

  AABB compute_bounds() const {
    AABB box;
    for (const auto& p : points) box.expand(p);
    return box;
  }
};

struct MeshAttribute {
  std::string name;
  int num_components = 1;  // 1 = float scalar; 3 = expanded to _x/_y/_z on PLY write
  std::vector<float> values;
};

struct RGBColor {
  uint8_t r = 255;
  uint8_t g = 255;
  uint8_t b = 255;
};

struct SurfaceMesh {
  std::vector<Vec3f> vertices;
  std::vector<Vec3f> normals;
  std::vector<uint32_t> indices;  // flat triangle indices (3 * num_tris)
  std::vector<RGBColor> colors;   // optional (empty or size == vertices.size())
  std::vector<MeshAttribute> attributes;

  size_t num_vertices() const { return vertices.size(); }
  size_t num_triangles() const { return indices.size() / 3; }
  bool empty() const { return vertices.empty() || indices.empty(); }
};

enum class Backend {
  Auto,
  Cuda,
  Cpu
};

enum class ReconMethod {
  Isotropic,
  Anisotropic
};

enum class QualityPreset {
  Draft,
  Medium,
  High,
  Ultra
};

enum class ClipCombine {
  Intersect,  // Keep region satisfying ALL clip planes (AND)
  Union       // Keep region satisfying ANY clip plane (OR, e.g. carving out convex wedges)
};

enum class ClipMode {
  Capped,     // Sharp planar CSG cap on the implicit field (default)
  Particles,  // Pre-filter particles before splatting
  Mesh        // Slice triangles post-extraction (open shell, no cap)
};

enum class MeshFormat {
  Ply,
  Vtp,
  Stl,
  Obj
};

enum class UpAxis {
  Z,  // Keep native (X, Y, Z)
  Y   // Swap Y/Z -> (X, Z, -Y) or (X, -Z, Y) so simulation Y becomes Z-up in Blender
};

struct ClipPlane {
  Vec3f point{0.0f, 0.0f, 0.0f};
  Vec3f normal{0.0f, 0.0f, 1.0f};  // Unit normal; keeps dot(x - point, normal) >= 0
};

struct ClipBox {
  Vec3f min_pt{0.0f, 0.0f, 0.0f};
  Vec3f max_pt{0.0f, 0.0f, 0.0f};
};

struct SurfaceOptions {
  Backend backend = Backend::Auto;
  QualityPreset quality = QualityPreset::Medium;
  ReconMethod method = ReconMethod::Isotropic;

  // Voxel & kernel sizing
  std::optional<float> voxel_size;        // Fixed voxel size in simulation units (meters)
  std::optional<float> particle_spacing;  // Optional override for intrinsic MPM particle spacing dp
  float voxel_scale = 1.0f;               // Used if voxel_size is not explicitly set: h = voxel_scale * dp
  float radius_scale = 2.0f;              // Kernel support radius R = max(radius_scale * dp, 1.8 * h)
  float iso_level = 0.5f;                 // Volume-calibrated SPH color field threshold

  // Anisotropic parameters (Yu & Turk 2013)
  float aniso_kr = 4.0f;     // Maximum singular value ratio
  int aniso_min_neighbors = 8;
  float aniso_lambda = 0.5f; // Mild Laplacian particle center smoothing near surfaces

  // Low-density particle filtering
  std::optional<float> min_density;  // Filters on density_field (default "Particle_Density") >= min_density
  std::string density_field = "Particle_Density";
  int min_neighbors = 0;             // Geometric neighbor count filter within support radius

  // Clipping & ROI exclusion
  std::vector<ClipPlane> clip_planes;
  ClipCombine clip_combine = ClipCombine::Intersect;
  ClipMode clip_mode = ClipMode::Capped;
  std::optional<ClipBox> keep_box;
  std::vector<ClipBox> exclude_boxes;

  // Material / Object grouping
  std::string group_by = "Material_ID";  // "Material_ID", "ObjectID", or "none"
  std::vector<int> material_filter;      // If non-empty, only process these group IDs
  bool merge_groups = false;             // Default false: split PLY/STL/OBJ per material; VTP merges unless --split-objects
  bool split_groups_explicit = false;    // True when --split-objects is explicitly passed

  // Field interpolation & coloring
  std::vector<std::string> fields = {"all"};  // {"all"} = all PointData (default), {"none"}, or explicit names
  std::string color_by;                       // Optional field name to bake RGB vertex colors
  std::string colormap = "turbo";             // turbo, viridis, plasma, rainbow
  std::optional<std::pair<float, float>> color_range;

  // Mesh post-processing & compactness
  int smooth_iters = 4;              // Taubin volume-preserving smoothing iterations
  float decimate_ratio = 1.0f;       // 1.0 = no decimation; e.g. 0.35 = keep 35% of triangles
  std::optional<size_t> target_tris; // Explicit triangle target (overrides decimate_ratio if set)
  size_t min_component_tris = 0;     // Cull isolated mesh islands smaller than this triangle count

  // Transform & Output
  float scale = 1.0f;  // Coordinate multiplier (e.g. 1000.0 for meters -> mm in Blender)
  UpAxis up_axis = UpAxis::Z;
  MeshFormat format = MeshFormat::Ply;
  std::vector<MeshFormat> formats;  // Optional multi-format list; falls back to {format} if empty
  bool ascii = false;
  int threads = 0;  // 0 = OpenMP default (all cores)
  bool verbose = false;
};

struct PointsOptions {
  std::optional<float> min_density;
  std::string density_field = "Particle_Density";
  std::vector<ClipPlane> clip_planes;
  ClipCombine clip_combine = ClipCombine::Intersect;
  std::optional<ClipBox> keep_box;
  std::vector<ClipBox> exclude_boxes;
  std::string group_by = "Material_ID";
  std::vector<int> material_filter;
  bool merge_groups = false;
  size_t stride = 1;  // Subsampling stride (1 = keep all filtered points)
  std::vector<std::string> fields = {"all"};
  std::string color_by;
  std::string colormap = "turbo";
  std::optional<std::pair<float, float>> color_range;
  float scale = 1.0f;
  UpAxis up_axis = UpAxis::Z;
  bool ascii = false;
  int threads = 0;
  bool verbose = false;
};

inline void apply_quality_preset(SurfaceOptions& opts, QualityPreset preset,
                                 bool method_overridden,
                                 bool voxel_scale_overridden,
                                 bool smooth_overridden,
                                 bool decimate_overridden) {
  opts.quality = preset;
  switch (preset) {
    case QualityPreset::Draft:
      if (!voxel_scale_overridden) opts.voxel_scale = 1.5f;
      if (!method_overridden) opts.method = ReconMethod::Isotropic;
      if (!smooth_overridden) opts.smooth_iters = 2;
      if (!decimate_overridden) opts.decimate_ratio = 0.25f;
      break;
    case QualityPreset::Medium:
      if (!voxel_scale_overridden) opts.voxel_scale = 1.0f;
      if (!method_overridden) opts.method = ReconMethod::Isotropic;
      if (!smooth_overridden) opts.smooth_iters = 4;
      if (!decimate_overridden) opts.decimate_ratio = 0.50f;
      break;
    case QualityPreset::High:
      if (!voxel_scale_overridden) opts.voxel_scale = 0.75f;
      if (!method_overridden) opts.method = ReconMethod::Anisotropic;
      if (!smooth_overridden) opts.smooth_iters = 4;
      if (!decimate_overridden) opts.decimate_ratio = 0.80f;
      break;
    case QualityPreset::Ultra:
      if (!voxel_scale_overridden) opts.voxel_scale = 0.50f;
      if (!method_overridden) opts.method = ReconMethod::Anisotropic;
      if (!smooth_overridden) opts.smooth_iters = 5;
      if (!decimate_overridden) opts.decimate_ratio = 1.0f;
      break;
  }
}

}  // namespace blastpost

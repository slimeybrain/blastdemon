#include "blastpost/pipeline/fem_mesh_pipeline.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <map>
#include <unordered_map>

#include "blastpost/io/mesh_writer.hpp"
#include "blastpost/io/vtu_reader.hpp"

namespace fs = std::filesystem;

namespace blastpost {

namespace {

// Standard VTK_HEXAHEDRON (12) outward-oriented 6 quad faces
constexpr int HEX8_FACES[6][4] = {
    {0, 3, 2, 1},  // -z
    {4, 5, 6, 7},  // +z
    {0, 1, 5, 4},  // -y
    {2, 3, 7, 6},  // +y
    {0, 4, 7, 3},  // -x
    {1, 2, 6, 5},  // +x
};

// Standard VTK_TETRA (10) outward-oriented 4 triangular faces
constexpr int TET4_FACES[4][3] = {
    {0, 2, 1},
    {0, 1, 3},
    {1, 2, 3},
    {2, 0, 3},
};

struct FaceKey {
  std::array<int32_t, 4> sorted_nodes;
  bool operator==(const FaceKey& o) const { return sorted_nodes == o.sorted_nodes; }
};

struct FaceKeyHash {
  size_t operator()(const FaceKey& k) const {
    uint64_t h = 14695981039346656037ULL;
    for (int i = 0; i < 4; ++i) {
      h ^= static_cast<uint64_t>(static_cast<uint32_t>(k.sorted_nodes[i]));
      h *= 1099511628211ULL;
    }
    return static_cast<size_t>(h);
  }
};

struct FaceEntry {
  std::array<int32_t, 4> nodes;
  int num_nodes = 4;  // 4 for quad, 3 for tri
  int32_t cell_idx = -1;
  int count = 0;
};

inline Vec3f transform_point(const Vec3f& p, float scale, char up_axis) {
  Vec3f q{p.x * scale, p.y * scale, p.z * scale};
  if (up_axis == 'y' || up_axis == 'Y') {
    return Vec3f{q.x, q.z, -q.y};
  }
  return q;
}

inline RGBColor eval_colormap(float t, const std::string& cmap) {
  t = std::clamp(t, 0.0f, 1.0f);
  float r = 0.0f, g = 0.0f, b = 0.0f;
  if (cmap == "viridis") {
    r = std::clamp(0.267f + t * (0.005f + t * (1.42f - 0.70f * t)), 0.0f, 1.0f);
    g = std::clamp(0.005f + t * (0.87f + t * (0.28f - 0.25f * t)), 0.0f, 1.0f);
    b = std::clamp(0.329f + t * (1.12f - t * (1.85f - 0.54f * t)), 0.0f, 1.0f);
  } else if (cmap == "plasma") {
    r = std::clamp(0.050f + t * (1.95f - t * 1.06f), 0.0f, 1.0f);
    g = std::clamp(0.030f + t * t * 0.94f, 0.0f, 1.0f);
    b = std::clamp(0.527f + t * (0.55f - t * 0.94f), 0.0f, 1.0f);
  } else {
    // Turbo-like perceptual rainbow
    r = std::clamp(std::sin(3.14159265f * (t - 0.25f)) * 1.1f + 0.15f * t, 0.0f, 1.0f);
    g = std::clamp(std::sin(3.14159265f * t), 0.0f, 1.0f);
    b = std::clamp(std::cos(1.57079632f * t * 1.25f), 0.0f, 1.0f);
  }
  return RGBColor{
      static_cast<uint8_t>(std::round(r * 255.0f)),
      static_cast<uint8_t>(std::round(g * 255.0f)),
      static_cast<uint8_t>(std::round(b * 255.0f)),
  };
}

const FieldArray* find_field(const std::vector<FieldArray>& fields, const std::string& name) {
  for (const auto& f : fields) {
    if (f.name == name) return &f;
  }
  return nullptr;
}

}  // namespace

FemMeshResult run_fem_mesh_pipeline(const std::string& vtu_path, const FemMeshOptions& opts) {
  FemMeshResult res;
  VtuUnstructuredGrid grid = read_vtu_unstructured_grid(vtu_path, opts.verbose);
  if (grid.points.empty() || grid.types.empty()) return res;

  const FieldArray* part_field = find_field(grid.cell_fields, "Part_ID");
  const FieldArray* mat_field = find_field(grid.cell_fields, "Material_ID");
  const FieldArray* radius_field = find_field(grid.cell_fields, "Radius");
  const FieldArray* group_field =
      (opts.group_by == "Material_ID") ? mat_field :
      (opts.group_by == "none" ? nullptr : part_field);

  // Separate solid cells per group and free eroded pinball vertices (VTK_VERTEX = 1)
  std::map<int32_t, std::vector<int32_t>> grouped_solids;
  std::vector<int32_t> pinball_cells;

  const size_t num_cells = grid.types.size();
  for (size_t c = 0; c < num_cells; ++c) {
    uint8_t ctype = grid.types[c];
    if (ctype == 12 || ctype == 10) {
      res.solid_cells++;
      int32_t gid = 0;
      if (!opts.merge_groups && group_field && c < group_field->values.size()) {
        gid = static_cast<int32_t>(std::llround(group_field->values[c]));
      }
      grouped_solids[gid].push_back(static_cast<int32_t>(c));
    } else if (ctype == 1) {
      pinball_cells.push_back(static_cast<int32_t>(c));
    }
  }
  res.free_pinballs = pinball_cells.size();

  // Compute global color range across all cells if --color-by is set and no explicit range provided
  const FieldArray* color_cell_field = opts.color_by.empty() ? nullptr : find_field(grid.cell_fields, opts.color_by);
  float cmin = opts.color_min;
  float cmax = opts.color_max;
  if (color_cell_field && !opts.has_color_range && !color_cell_field->values.empty()) {
    cmin = 1.0e30f;
    cmax = -1.0e30f;
    for (float v : color_cell_field->values) {
      if (v < cmin) cmin = v;
      if (v > cmax) cmax = v;
    }
    if (cmax <= cmin) cmax = cmin + 1.0f;
  }

  // Output path prefix
  fs::path in_p(vtu_path);
  std::string stem = in_p.stem().string();
  fs::path out_dir = opts.out_dir.empty() ? in_p.parent_path() : fs::path(opts.out_dir);
  if (!out_dir.empty()) fs::create_directories(out_dir);

  auto make_output_base = [&](const std::string& suffix) -> std::string {
    if (!opts.output_path.empty()) {
      fs::path op(opts.output_path);
      if (suffix.empty()) return (op.parent_path() / op.stem()).string();
      return (op.parent_path() / (op.stem().string() + suffix)).string();
    }
    return (out_dir / (stem + suffix)).string();
  };

  // Scalar cell fields to export as vertex attributes
  std::vector<const FieldArray*> export_cell_fields;
  for (const auto& f : grid.cell_fields) {
    if (f.num_components == 1 && f.name != "Radius" && f.name != "Element_Type") {
      export_cell_fields.push_back(&f);
    }
  }

  const bool use_flat = opts.flat_normals || (opts.crease_angle_deg <= 0.01f);
  const float cos_crease = std::cos(opts.crease_angle_deg * 3.14159265358979323846f / 180.0f);

  // Extract boundary surface mesh per group
  for (const auto& [gid, cells] : grouped_solids) {
    std::unordered_map<FaceKey, FaceEntry, FaceKeyHash> face_map;
    face_map.reserve(cells.size() * 3);

    for (int32_t c : cells) {
      int32_t start = (c == 0) ? 0 : grid.offsets[c - 1];
      int32_t end = grid.offsets[c];
      uint8_t ctype = grid.types[c];
      if (ctype == 12 && (end - start) >= 8) {
        for (int f = 0; f < 6; ++f) {
          std::array<int32_t, 4> fn = {
              grid.connectivity[start + HEX8_FACES[f][0]],
              grid.connectivity[start + HEX8_FACES[f][1]],
              grid.connectivity[start + HEX8_FACES[f][2]],
              grid.connectivity[start + HEX8_FACES[f][3]],
          };
          FaceKey key{fn};
          std::sort(key.sorted_nodes.begin(), key.sorted_nodes.end());
          auto& entry = face_map[key];
          if (entry.count == 0) {
            entry.nodes = fn;
            entry.num_nodes = 4;
            entry.cell_idx = c;
          }
          entry.count++;
        }
      } else if (ctype == 10 && (end - start) >= 4) {
        for (int f = 0; f < 4; ++f) {
          std::array<int32_t, 4> fn = {
              grid.connectivity[start + TET4_FACES[f][0]],
              grid.connectivity[start + TET4_FACES[f][1]],
              grid.connectivity[start + TET4_FACES[f][2]],
              -1,
          };
          FaceKey key{fn};
          std::sort(key.sorted_nodes.begin(), key.sorted_nodes.begin() + 3);
          auto& entry = face_map[key];
          if (entry.count == 0) {
            entry.nodes = fn;
            entry.num_nodes = 3;
            entry.cell_idx = c;
          }
          entry.count++;
        }
      }
    }

    // Collect boundary triangles (count == 1)
    struct TriRef {
      int32_t n[3];
      int32_t cell_idx;
      Vec3f face_normal;
    };
    std::vector<TriRef> tris;
    tris.reserve(face_map.size() * 2);

    auto emit_tri = [&](int32_t a, int32_t b, int32_t c, int32_t cell_idx) {
      Vec3f pa = transform_point(grid.points[a], opts.scale, opts.up_axis);
      Vec3f pb = transform_point(grid.points[b], opts.scale, opts.up_axis);
      Vec3f pc = transform_point(grid.points[c], opts.scale, opts.up_axis);
      Vec3f fn = normalize(cross(pb - pa, pc - pa));
      tris.push_back(TriRef{{a, b, c}, cell_idx, fn});
    };

    for (const auto& [k, e] : face_map) {
      if (e.count != 1) continue;
      res.boundary_faces++;
      if (e.num_nodes == 4) {
        emit_tri(e.nodes[0], e.nodes[1], e.nodes[2], e.cell_idx);
        emit_tri(e.nodes[0], e.nodes[2], e.nodes[3], e.cell_idx);
      } else {
        emit_tri(e.nodes[0], e.nodes[1], e.nodes[2], e.cell_idx);
      }
    }
    if (tris.empty()) continue;

    SurfaceMesh mesh;
    mesh.attributes.resize(export_cell_fields.size());
    for (size_t fi = 0; fi < export_cell_fields.size(); ++fi) {
      mesh.attributes[fi].name = export_cell_fields[fi]->name;
      mesh.attributes[fi].num_components = 1;
    }

    if (use_flat) {
      // Flat faceted normals: 3 unique vertices per triangle (crisp voxel / fracture edges)
      const size_t nv = tris.size() * 3;
      mesh.vertices.resize(nv);
      mesh.normals.resize(nv);
      mesh.indices.resize(nv);
      if (color_cell_field) mesh.colors.resize(nv);
      for (auto& attr : mesh.attributes) attr.values.resize(nv, 0.0f);

      for (size_t ti = 0; ti < tris.size(); ++ti) {
        const auto& t = tris[ti];
        for (int k = 0; k < 3; ++k) {
          size_t vi = ti * 3 + k;
          mesh.vertices[vi] = transform_point(grid.points[t.n[k]], opts.scale, opts.up_axis);
          mesh.normals[vi] = t.face_normal;
          mesh.indices[vi] = static_cast<uint32_t>(vi);
          for (size_t fi = 0; fi < export_cell_fields.size(); ++fi) {
            if (static_cast<size_t>(t.cell_idx) < export_cell_fields[fi]->values.size()) {
              mesh.attributes[fi].values[vi] = export_cell_fields[fi]->values[t.cell_idx];
            }
          }
          if (color_cell_field && static_cast<size_t>(t.cell_idx) < color_cell_field->values.size()) {
            float val = color_cell_field->values[t.cell_idx];
            float u = (val - cmin) / std::max(cmax - cmin, 1.0e-12f);
            mesh.colors[vi] = eval_colormap(u, opts.colormap);
          }
        }
      }
    } else {
      // Crease-angle split smoothing: share vertices across incident triangles within crease_angle_deg
      std::unordered_map<int32_t, std::vector<size_t>> node_tris;
      for (size_t ti = 0; ti < tris.size(); ++ti) {
        for (int k = 0; k < 3; ++k) node_tris[tris[ti].n[k]].push_back(ti);
      }

      mesh.indices.resize(tris.size() * 3);
      for (size_t ti = 0; ti < tris.size(); ++ti) {
        const auto& t = tris[ti];
        for (int k = 0; k < 3; ++k) {
          Vec3f n_acc = t.face_normal;
          const auto& incident = node_tris[t.n[k]];
          for (size_t oti : incident) {
            if (oti == ti) continue;
            if (dot(t.face_normal, tris[oti].face_normal) >= cos_crease) {
              n_acc = n_acc + tris[oti].face_normal;
            }
          }
          uint32_t vi = static_cast<uint32_t>(mesh.vertices.size());
          mesh.vertices.push_back(transform_point(grid.points[t.n[k]], opts.scale, opts.up_axis));
          mesh.normals.push_back(normalize(n_acc));
          mesh.indices[ti * 3 + k] = vi;
          for (size_t fi = 0; fi < export_cell_fields.size(); ++fi) {
            float v = (static_cast<size_t>(t.cell_idx) < export_cell_fields[fi]->values.size())
                          ? export_cell_fields[fi]->values[t.cell_idx]
                          : 0.0f;
            mesh.attributes[fi].values.push_back(v);
          }
          if (color_cell_field) {
            float val = (static_cast<size_t>(t.cell_idx) < color_cell_field->values.size())
                            ? color_cell_field->values[t.cell_idx]
                            : 0.0f;
            float u = (val - cmin) / std::max(cmax - cmin, 1.0e-12f);
            mesh.colors.push_back(eval_colormap(u, opts.colormap));
          }
        }
      }
    }

    res.output_triangles += mesh.num_triangles();
    std::string suffix = (opts.merge_groups || grouped_solids.size() <= 1)
                             ? ""
                             : (std::string("_") + (opts.group_by == "Material_ID" ? "mat" : "part") + std::to_string(gid));
    std::string base = make_output_base(suffix);
    for (MeshFormat fmt : opts.formats) {
      std::string out_file = base + mesh_format_extension(fmt);
      write_mesh(out_file, mesh, fmt, opts.ascii);
      res.written_files.push_back(out_file);
    }
  }

  // Export companion free eroded pinball debris PLY if present
  if (opts.export_pinballs && !pinball_cells.empty()) {
    std::vector<Vec3f> pb_pts;
    std::vector<RGBColor> pb_cols;
    pb_pts.reserve(pinball_cells.size());
    if (color_cell_field) pb_cols.reserve(pinball_cells.size());

    std::vector<MeshAttribute> pb_attrs;
    auto add_pb_attr = [&](const std::string& name, const FieldArray* src) {
      if (!src) return;
      MeshAttribute a;
      a.name = name;
      a.num_components = 1;
      a.values.reserve(pinball_cells.size());
      for (int32_t c : pinball_cells) {
        a.values.push_back(static_cast<size_t>(c) < src->values.size() ? src->values[c] : 0.0f);
      }
      pb_attrs.push_back(std::move(a));
    };

    for (int32_t c : pinball_cells) {
      int32_t start = (c == 0) ? 0 : grid.offsets[c - 1];
      int32_t pid = grid.connectivity[start];
      pb_pts.push_back(transform_point(grid.points[pid], opts.scale, opts.up_axis));
      if (color_cell_field && static_cast<size_t>(c) < color_cell_field->values.size()) {
        float u = (color_cell_field->values[c] - cmin) / std::max(cmax - cmin, 1.0e-12f);
        pb_cols.push_back(eval_colormap(u, opts.colormap));
      }
    }
    add_pb_attr("Radius", radius_field);
    add_pb_attr("Part_ID", part_field);
    add_pb_attr("Material_ID", mat_field);
    add_pb_attr("Temperature", find_field(grid.cell_fields, "Temperature"));
    add_pb_attr("Plastic_Strain", find_field(grid.cell_fields, "Plastic_Strain"));

    // Scale Radius attribute if --scale != 1.0
    if (opts.scale != 1.0f && !pb_attrs.empty() && pb_attrs[0].name == "Radius") {
      for (float& r : pb_attrs[0].values) r *= opts.scale;
    }

    std::string pb_file = make_output_base("_pinballs") + ".ply";
    write_point_cloud_ply(pb_file, pb_pts, pb_cols, pb_attrs, opts.ascii);
    res.written_files.push_back(pb_file);
  }

  return res;
}

}  // namespace blastpost

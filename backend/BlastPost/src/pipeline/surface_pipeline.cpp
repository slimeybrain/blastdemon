#include "blastpost/pipeline/surface_pipeline.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <map>
#include <numeric>
#include <set>
#include <stdexcept>
#include <unordered_set>

#include "blastpost/core/backend.hpp"
#include "blastpost/core/timer.hpp"
#include "blastpost/io/mesh_writer.hpp"
#include "blastpost/io/vtu_reader.hpp"
#include "blastpost/mesh/mesh_ops.hpp"
#include "compute/spatial_hash.hpp"

namespace fs = std::filesystem;

namespace blastpost {

namespace {

std::vector<std::string> build_required_vtu_fields(
    const std::string& group_by,
    const std::optional<float>& min_density,
    const std::string& density_field,
    const std::vector<std::string>& user_fields,
    const std::string& color_by) {
  for (const auto& f : user_fields) {
    if (f == "all" || f == "*") return {"all"};
  }
  std::vector<std::string> req;
  auto add_unique = [&](const std::string& s) {
    if (s.empty() || s == "none") return;
    if (std::find(req.begin(), req.end(), s) == req.end()) req.push_back(s);
  };
  if (group_by != "none") {
    add_unique(group_by);
    if (group_by == "Material_ID") add_unique("ObjectID");  // fallback if Material_ID missing
  }
  if (min_density.has_value()) add_unique(density_field);
  for (const auto& f : user_fields) add_unique(f);
  if (!color_by.empty()) {
    add_unique(color_by);
    if (color_by.size() > 4 && color_by.substr(color_by.size() - 4) == "_mag") {
      add_unique(color_by.substr(0, color_by.size() - 4));
    }
  }
  return req;
}

std::vector<const FieldArray*> select_transfer_fields(const PointCloud& cloud,
                                                      const std::vector<std::string>& user_fields,
                                                      const std::string& color_by) {
  bool want_all = false;
  std::unordered_set<std::string> wanted;
  for (const auto& f : user_fields) {
    if (f == "all" || f == "*") want_all = true;
    else if (f != "none" && !f.empty()) wanted.insert(f);
  }
  if (!color_by.empty()) {
    wanted.insert(color_by);
    if (color_by.size() > 4 && color_by.substr(color_by.size() - 4) == "_mag") {
      wanted.insert(color_by.substr(0, color_by.size() - 4));
    }
  }

  std::vector<const FieldArray*> out;
  for (const auto& fa : cloud.fields) {
    if (want_all || wanted.count(fa.name) > 0) {
      out.push_back(&fa);
    }
  }
  return out;
}

std::pair<std::string, std::string> split_trailing_frame(const std::string& stem) {
  size_t i = stem.size();
  while (i > 0 && std::isdigit(static_cast<unsigned char>(stem[i - 1]))) {
    --i;
  }
  if (i == stem.size() || i == 0) {
    return {stem, ""};
  }
  std::string digits = stem.substr(i);
  char sep = stem[i - 1];
  if (sep == '_' || sep == '-' || sep == '.') {
    if (i - 1 == 0) return {stem, ""};
    return {stem.substr(0, i - 1), std::string(1, sep) + digits};
  }
  return {stem.substr(0, i), "_" + digits};
}

std::string make_output_path(const std::string& input_path,
                             const std::string& output_arg,
                             const std::string& out_dir,
                             bool is_batch,
                             bool split_file,
                             const std::string& group_prefix,
                             int group_id,
                             const std::string& ext) {
  fs::path in_p(input_path);
  std::string stem = in_p.stem().string();
  auto [in_base, in_frame] = split_trailing_frame(stem);

  if (!is_batch && !output_arg.empty()) {
    fs::path out_p(output_arg);
    if (!split_file) {
      fs::path target = out_p;
      if (target.has_extension()) {
        target.replace_extension(ext);
      } else {
        target += ext;
      }
      if (!out_dir.empty() && !target.is_absolute()) {
        return (fs::path(out_dir) / target).string();
      }
      return target.string();
    }
    // Split per-material: use output_arg stem & parent directory, keeping any trailing frame at the end
    fs::path parent = out_p.parent_path();
    if (!out_dir.empty() && parent.empty()) parent = fs::path(out_dir);
    std::string out_stem = out_p.stem().string();
    auto [out_base, out_frame] = split_trailing_frame(out_stem);
    std::string fname = out_base + "_" + group_prefix + "_" + std::to_string(group_id) + out_frame + ext;
    return parent.empty() ? fname : (parent / fname).string();
  }

  fs::path dir = out_dir.empty() ? in_p.parent_path() : fs::path(out_dir);
  if (dir.empty()) dir = ".";
  std::string fname;
  if (split_file) {
    fname = in_base + "_" + group_prefix + "_" + std::to_string(group_id) + in_frame + ext;
  } else {
    fname = stem + ext;
  }
  return (dir / fname).string();
}

}  // namespace

std::vector<GroupSurfaceResult> reconstruct_point_cloud_surfaces(
    const PointCloud& cloud,
    const SurfaceOptions& opts,
    float& io_dp,
    float& io_voxel_size) {
  std::vector<GroupSurfaceResult> results;
  if (cloud.points.empty()) return results;

  DeviceInfo dev_info = query_device_info(opts.threads);
  Backend active_backend = resolve_backend(opts.backend, dev_info);

  // Determine grouping array
  const FieldArray* group_arr = nullptr;
  std::string group_prefix;
  if (opts.group_by != "none" && !opts.group_by.empty()) {
    group_arr = cloud.find_field(opts.group_by);
    if (!group_arr && opts.group_by == "Material_ID") {
      group_arr = cloud.find_field("ObjectID");
    }
    if (group_arr) {
      group_prefix = (group_arr->name == "Material_ID") ? "mat" : "obj";
    }
  }

  std::map<int, std::vector<uint32_t>> groups;
  if (group_arr && group_arr->num_components == 1) {
    for (size_t i = 0; i < cloud.size(); ++i) {
      int gid = static_cast<int>(std::lround(group_arr->values[i]));
      groups[gid].push_back(static_cast<uint32_t>(i));
    }
  } else {
    auto& all = groups[0];
    all.resize(cloud.size());
    std::iota(all.begin(), all.end(), 0U);
  }

  if (!opts.material_filter.empty()) {
    std::unordered_set<int> allowed(opts.material_filter.begin(), opts.material_filter.end());
    for (auto it = groups.begin(); it != groups.end();) {
      if (allowed.count(it->first) == 0) it = groups.erase(it);
      else ++it;
    }
  }
  if (groups.empty()) return results;

  // Estimate or lock intrinsic particle spacing dp and voxel_size
  if (io_dp <= 0.0f) {
    if (opts.particle_spacing.has_value() && *opts.particle_spacing > 0.0f) {
      io_dp = *opts.particle_spacing;
    } else {
      // Estimate from the largest group so we get reliable bulk MPM spacing
      const std::vector<uint32_t>* largest = &groups.begin()->second;
      for (const auto& [gid, vec] : groups) {
        if (vec.size() > largest->size()) largest = &vec;
      }
      ScopedTimer t("estimate_spacing", opts.verbose);
      io_dp = estimate_particle_spacing_cpu(cloud.points, *largest);
    }
  }

  if (io_voxel_size <= 0.0f) {
    if (opts.voxel_size.has_value() && *opts.voxel_size > 0.0f) {
      io_voxel_size = *opts.voxel_size;
    } else {
      io_voxel_size = io_dp * opts.voxel_scale;
    }
  }

  auto transfer_fields = select_transfer_fields(cloud, opts.fields, opts.color_by);

  // Normalize clip planes once for post-ops pinning
  std::vector<ClipPlane> norm_planes = opts.clip_planes;
  for (auto& cp : norm_planes) cp.normal = normalize(cp.normal);
  const std::vector<ClipPlane> pinned_planes =
      (opts.clip_mode == ClipMode::Capped) ? norm_planes : std::vector<ClipPlane>{};
  const float plane_eps = std::max(1e-6f, 0.05f * io_voxel_size);

  // Process each material/object group sequentially to bound GPU VRAM & CPU memory
  for (const auto& [gid, g_indices] : groups) {
    ReconStats stats;
    SurfaceMesh mesh;
    if (active_backend == Backend::Cuda) {
#ifdef BLASTPOST_USE_CUDA
      mesh = reconstruct_group_cuda(cloud, g_indices, transfer_fields,
                                    io_dp, io_voxel_size, opts, &stats);
#else
      mesh = reconstruct_group_cpu(cloud, g_indices, transfer_fields,
                                   io_dp, io_voxel_size, opts, &stats);
#endif
    } else {
      mesh = reconstruct_group_cpu(cloud, g_indices, transfer_fields,
                                   io_dp, io_voxel_size, opts, &stats);
    }

    if (mesh.empty()) continue;

    {
      ScopedTimer t("mesh_post_ops", opts.verbose);
      if (opts.clip_mode == ClipMode::Mesh) {
        clip_mesh_uncapped(mesh, norm_planes, opts.clip_combine, opts.keep_box, opts.exclude_boxes);
      }
      if (opts.min_component_tris > 1) {
        filter_small_components(mesh, opts.min_component_tris);
      }
      if (opts.smooth_iters > 0 && !mesh.empty()) {
        taubin_smooth(mesh, opts.smooth_iters, pinned_planes, plane_eps);
      }
      if (!mesh.empty()) {
        size_t cur_tris = mesh.num_triangles();
        size_t tgt_tris = cur_tris;
        if (opts.target_tris.has_value()) {
          tgt_tris = *opts.target_tris;
        } else if (opts.decimate_ratio > 0.0f && opts.decimate_ratio < 0.999f) {
          tgt_tris = std::max<size_t>(4, static_cast<size_t>(std::llround(cur_tris * opts.decimate_ratio)));
        }
        if (tgt_tris < cur_tris) {
          decimate_mesh_qem(mesh, tgt_tris, pinned_planes, plane_eps * 2.0f);
        }
      }
      compute_vertex_normals(mesh);

      // Attach group ID scalar attribute when merging multiple materials into a single mesh
      if (opts.merge_groups && !group_prefix.empty()) {
        std::string attr_name = (group_prefix == "mat") ? "Material_ID" : "ObjectID";
        bool exists = false;
        for (const auto& a : mesh.attributes) {
          if (a.name == attr_name) exists = true;
        }
        if (!exists) {
          MeshAttribute ga;
          ga.name = attr_name;
          ga.num_components = 1;
          ga.values.assign(mesh.num_vertices(), static_cast<float>(gid));
          mesh.attributes.push_back(std::move(ga));
        }
      }

      if (!opts.color_by.empty()) {
        bake_vertex_colors(mesh, opts.color_by, opts.colormap, opts.color_range);
      }
      transform_mesh(mesh, opts.scale, opts.up_axis);
    }

    if (!mesh.empty()) {
      results.push_back({gid, group_prefix, std::move(mesh), stats});
    }
  }

  return results;
}

void run_surface_pipeline(const std::vector<std::string>& input_files,
                          const std::string& output_arg,
                          const std::string& out_dir,
                          const SurfaceOptions& opts) {
  if (input_files.empty()) {
    throw std::runtime_error("No input .vtu files specified.");
  }
  if (!out_dir.empty()) {
    fs::create_directories(out_dir);
  }

  DeviceInfo dev_info = query_device_info(opts.threads);
  Backend resolved = resolve_backend(opts.backend, dev_info);
  if (opts.verbose) {
    std::cerr << "[blastpost] Backend: "
              << (resolved == Backend::Cuda ? ("CUDA (" + dev_info.gpu_name + ")") : "CPU (OpenMP)")
              << ", CPU threads: " << dev_info.cpu_threads << "\n";
  }

  auto req_fields = build_required_vtu_fields(
      opts.group_by, opts.min_density, opts.density_field, opts.fields, opts.color_by);

  // Lock dp and voxel_size across batch frames for temporally flicker-free animations!
  float locked_dp = 0.0f;
  float locked_voxel_size = 0.0f;
  const bool is_batch = (input_files.size() > 1);
  const std::vector<MeshFormat> out_formats =
      opts.formats.empty() ? std::vector<MeshFormat>{opts.format} : opts.formats;

  for (size_t fi = 0; fi < input_files.size(); ++fi) {
    const std::string& in_file = input_files[fi];
    ScopedTimer frame_timer("total_frame", opts.verbose);

    PointCloud cloud;
    {
      ScopedTimer t("vtu_read", opts.verbose);
      cloud = read_vtu_points(in_file, req_fields, opts.verbose);
    }

    if (opts.verbose) {
      std::cerr << "[blastpost] Frame [" << (fi + 1) << "/" << input_files.size() << "] "
                << in_file << " (" << cloud.size() << " points)\n";
    }

    auto group_results = reconstruct_point_cloud_surfaces(
        cloud, opts, locked_dp, locked_voxel_size);

    if (group_results.empty()) {
      std::cerr << "[blastpost] Warning: No surface geometry produced for " << in_file << "\n";
      continue;
    }

    const bool has_multiple_groups = (!group_results[0].group_prefix.empty());

    // Build merged mesh lazily if any requested format needs merged output
    bool need_merged = false;
    bool need_split = false;
    for (MeshFormat fmt : out_formats) {
      bool merge_fmt = opts.merge_groups || !has_multiple_groups ||
                       (fmt == MeshFormat::Vtp && !opts.split_groups_explicit);
      if (merge_fmt) need_merged = true;
      else need_split = true;
    }

    SurfaceMesh merged;
    if (need_merged) {
      for (const auto& gr : group_results) {
        SurfaceMesh part = gr.mesh;
        if (!gr.group_prefix.empty()) {
          std::string attr_name = (gr.group_prefix == "mat") ? "Material_ID" : "ObjectID";
          bool exists = false;
          for (const auto& a : part.attributes) {
            if (a.name == attr_name) {
              exists = true;
              break;
            }
          }
          if (!exists) {
            MeshAttribute ga;
            ga.name = attr_name;
            ga.num_components = 1;
            ga.values.assign(part.num_vertices(), static_cast<float>(gr.group_id));
            part.attributes.push_back(std::move(ga));
          }
        }
        append_mesh(merged, part);
      }
      if (!opts.color_by.empty() && !opts.color_range.has_value() && group_results.size() > 1) {
        // Re-bake across global merged min/max so colors share a unified scale
        bake_vertex_colors(merged, opts.color_by, opts.colormap, opts.color_range);
      }
    }

    for (MeshFormat fmt : out_formats) {
      const std::string ext = mesh_format_extension(fmt);
      const bool merge_fmt = opts.merge_groups || !has_multiple_groups ||
                             (fmt == MeshFormat::Vtp && !opts.split_groups_explicit);
      if (merge_fmt) {
        std::string out_path = make_output_path(
            in_file, output_arg, out_dir, is_batch, false, "", 0, ext);
        if (fs::path(out_path).has_parent_path()) {
          fs::create_directories(fs::path(out_path).parent_path());
        }
        {
          ScopedTimer t("write_mesh", opts.verbose);
          write_mesh(out_path, merged, fmt, opts.ascii);
        }
        std::cout << out_path << "  (verts=" << merged.num_vertices()
                  << ", tris=" << merged.num_triangles()
                  << ", h=" << locked_voxel_size << ")\n";
      } else if (need_split) {
        for (const auto& gr : group_results) {
          std::string out_path = make_output_path(
              in_file, output_arg, out_dir, is_batch, true,
              gr.group_prefix, gr.group_id, ext);
          if (fs::path(out_path).has_parent_path()) {
            fs::create_directories(fs::path(out_path).parent_path());
          }
          {
            ScopedTimer t("write_mesh", opts.verbose);
            write_mesh(out_path, gr.mesh, fmt, opts.ascii);
          }
          std::cout << out_path << "  [" << gr.group_prefix << "=" << gr.group_id
                    << ", particles=" << gr.stats.active_particles
                    << ", bricks=" << gr.stats.active_bricks
                    << ", verts=" << gr.mesh.num_vertices()
                    << ", tris=" << gr.mesh.num_triangles() << "]\n";
        }
      }
    }
  }
}

void run_points_pipeline(const std::vector<std::string>& input_files,
                         const std::string& output_arg,
                         const std::string& out_dir,
                         const PointsOptions& opts) {
  if (input_files.empty()) {
    throw std::runtime_error("No input .vtu files specified.");
  }
  if (!out_dir.empty()) fs::create_directories(out_dir);
  query_device_info(opts.threads);

  auto req_fields = build_required_vtu_fields(
      opts.group_by, opts.min_density, opts.density_field, opts.fields, opts.color_by);

  std::vector<DeviceClipPlane> dplanes;
  for (const auto& cp : opts.clip_planes) {
    Vec3f n = normalize(cp.normal);
    dplanes.push_back({cp.point.x, cp.point.y, cp.point.z, n.x, n.y, n.z});
  }
  DeviceClipBox dkbox{};
  if (opts.keep_box.has_value()) {
    dkbox = {opts.keep_box->min_pt.x, opts.keep_box->min_pt.y, opts.keep_box->min_pt.z,
             opts.keep_box->max_pt.x, opts.keep_box->max_pt.y, opts.keep_box->max_pt.z};
  }
  std::vector<DeviceClipBox> deboxes;
  for (const auto& eb : opts.exclude_boxes) {
    deboxes.push_back({eb.min_pt.x, eb.min_pt.y, eb.min_pt.z,
                       eb.max_pt.x, eb.max_pt.y, eb.max_pt.z});
  }
  const bool has_clips = (!dplanes.empty() || opts.keep_box.has_value() || !deboxes.empty());
  const bool union_planes = (opts.clip_combine == ClipCombine::Union);
  const bool is_batch = (input_files.size() > 1);
  const size_t step = std::max<size_t>(1, opts.stride);

  for (const std::string& in_file : input_files) {
    PointCloud cloud = read_vtu_points(in_file, req_fields, opts.verbose);
    const FieldArray* dens_arr = opts.min_density.has_value()
                                     ? cloud.find_field(opts.density_field)
                                     : nullptr;
    const float min_d = opts.min_density.value_or(0.0f);

    const FieldArray* group_arr = nullptr;
    std::string group_prefix;
    if (opts.group_by != "none" && !opts.group_by.empty() && !opts.merge_groups) {
      group_arr = cloud.find_field(opts.group_by);
      if (!group_arr && opts.group_by == "Material_ID") group_arr = cloud.find_field("ObjectID");
      if (group_arr) group_prefix = (group_arr->name == "Material_ID") ? "mat" : "obj";
    }

    std::unordered_set<int> allowed(opts.material_filter.begin(), opts.material_filter.end());
    std::map<int, std::vector<uint32_t>> groups;
    size_t seen = 0;
    for (size_t i = 0; i < cloud.size(); ++i) {
      if (dens_arr && dens_arr->values[i] < min_d) continue;
      int gid = (group_arr && group_arr->num_components == 1)
                    ? static_cast<int>(std::lround(group_arr->values[i]))
                    : 0;
      if (!allowed.empty() && allowed.count(gid) == 0) continue;
      if (has_clips) {
        const Vec3f& p = cloud.points[i];
        float sdf = eval_clip_sdf(p.x, p.y, p.z,
                                  dplanes.data(), static_cast<int>(dplanes.size()), union_planes,
                                  opts.keep_box.has_value(), dkbox,
                                  deboxes.data(), static_cast<int>(deboxes.size()));
        if (sdf < 0.0f) continue;
      }
      if ((seen++ % step) != 0) continue;
      groups[gid].push_back(static_cast<uint32_t>(i));
    }

    auto tf_fields = select_transfer_fields(cloud, opts.fields, opts.color_by);
    const bool split_files = (!opts.merge_groups && !group_prefix.empty());

    for (const auto& [gid, idxs] : groups) {
      if (idxs.empty()) continue;
      SurfaceMesh pts_holder;
      pts_holder.vertices.resize(idxs.size());
      for (size_t k = 0; k < idxs.size(); ++k) pts_holder.vertices[k] = cloud.points[idxs[k]];

      for (const FieldArray* fa : tf_fields) {
        int nc = fa->num_components;
        MeshAttribute ma;
        ma.name = fa->name;
        ma.num_components = nc;
        ma.values.resize(idxs.size() * static_cast<size_t>(nc));
        for (size_t k = 0; k < idxs.size(); ++k) {
          for (int c = 0; c < nc; ++c) {
            ma.values[k * static_cast<size_t>(nc) + static_cast<size_t>(c)] =
                fa->values[static_cast<size_t>(idxs[k]) * static_cast<size_t>(nc) + static_cast<size_t>(c)];
          }
        }
        pts_holder.attributes.push_back(std::move(ma));

        if (nc == 3) {
          const auto& vec_vals = pts_holder.attributes.back().values;
          MeshAttribute mag_a;
          mag_a.name = fa->name + "_mag";
          mag_a.num_components = 1;
          mag_a.values.resize(idxs.size());
          for (size_t k = 0; k < idxs.size(); ++k) {
            float vx = vec_vals[k * 3 + 0];
            float vy = vec_vals[k * 3 + 1];
            float vz = vec_vals[k * 3 + 2];
            mag_a.values[k] = std::sqrt(vx * vx + vy * vy + vz * vz);
          }
          pts_holder.attributes.push_back(std::move(mag_a));
        }
      }

      if (!opts.color_by.empty()) {
        bake_vertex_colors(pts_holder, opts.color_by, opts.colormap, opts.color_range);
      }
      transform_points(pts_holder.vertices, opts.scale, opts.up_axis);

      std::string out_path = make_output_path(
          in_file, output_arg, out_dir, is_batch, split_files, group_prefix, gid, ".ply");
      if (fs::path(out_path).has_parent_path()) {
        fs::create_directories(fs::path(out_path).parent_path());
      }
      write_point_cloud_ply(out_path, pts_holder.vertices, pts_holder.colors,
                            pts_holder.attributes, opts.ascii);
      std::cout << out_path << "  (points=" << pts_holder.vertices.size() << ")\n";
    }
  }
}

void run_info_command(const std::string& input_file) {
  VtuMetadata meta = inspect_vtu(input_file);
  std::cout << "File:             " << meta.file_path << "\n"
            << "NumberOfPoints:   " << meta.num_points << "\n"
            << "NumberOfCells:    " << meta.num_cells << "\n"
            << "Encoding:         " << (meta.appended_encoding.empty() ? "inline" : meta.appended_encoding)
            << (meta.zlib_compressed ? " (vtkZLibDataCompressor)" : " (uncompressed)")
            << ", header=" << (meta.header_uint64 ? "UInt64" : "UInt32") << "\n";

  PointCloud cloud = read_vtu_points(
      input_file, {"Material_ID", "ObjectID", "Particle_Density"}, false);
  AABB bounds = cloud.compute_bounds();
  if (bounds.valid()) {
    Vec3f ext = bounds.extent();
    std::cout << std::setprecision(6)
              << "Bounds X:         [" << bounds.min_pt.x << ", " << bounds.max_pt.x << "]  (span=" << ext.x << ")\n"
              << "Bounds Y:         [" << bounds.min_pt.y << ", " << bounds.max_pt.y << "]  (span=" << ext.y << ")\n"
              << "Bounds Z:         [" << bounds.min_pt.z << ", " << bounds.max_pt.z << "]  (span=" << ext.z << ")\n";
  }

  if (!cloud.points.empty()) {
    std::vector<uint32_t> all_idx(cloud.size());
    std::iota(all_idx.begin(), all_idx.end(), 0U);
    float dp = estimate_particle_spacing_cpu(cloud.points, all_idx);
    std::cout << "Est. Spacing dp:  " << dp << "  (suggested --voxel-size " << dp << ")\n";
  }

  std::cout << "\nPointData Arrays (" << meta.point_data_arrays.size() << "):\n";
  for (const auto& a : meta.point_data_arrays) {
    std::cout << "  - " << std::left << std::setw(22) << a.name
              << " type=" << std::setw(8) << scalar_type_name(a.type)
              << " components=" << a.num_components << "\n";
  }

  for (const char* gname : {"Material_ID", "ObjectID"}) {
    const FieldArray* gf = cloud.find_field(gname);
    if (gf && gf->num_components == 1) {
      std::map<int, size_t> counts;
      for (float v : gf->values) counts[static_cast<int>(std::lround(v))]++;
      std::cout << "\n" << gname << " Breakdown:\n";
      for (const auto& [id, cnt] : counts) {
        std::cout << "  " << id << ": " << cnt << " particles\n";
      }
    }
  }
}

}  // namespace blastpost

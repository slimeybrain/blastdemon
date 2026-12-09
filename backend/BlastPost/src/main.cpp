#include <glob.h>
#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "blastpost/core/types.hpp"
#include "blastpost/io/mesh_writer.hpp"
#include "blastpost/pipeline/fem_mesh_pipeline.hpp"
#include "blastpost/pipeline/surface_pipeline.hpp"

namespace fs = std::filesystem;
using namespace blastpost;

namespace {

void print_usage() {
  std::cout << R"(blastpost - Standalone Blast Demon VTU Post-Processing Utility (CUDA / OpenMP)

Usage:
  blastpost info     <input.vtu>
  blastpost surface  <input.vtu | dir | glob...> [options]
  blastpost points   <input.vtu | dir | glob...> [options]
  blastpost fem-mesh <input.vtu | dir | glob...> [options]

Subcommands:
  info      Inspect VTU point count, bounds, estimated particle spacing, arrays, and Material_IDs.
  surface   Reconstruct compact, Blender-ready surface meshes from MPM point clouds.
  points    Export filtered/strided MPM point clouds as compact binary PLY for Geometry Nodes.
  fem-mesh  Extract crisp exterior/fracture boundary meshes from FEM Hex8/Tet4 VTUs (+ free pinballs PLY).

Key Options (surface):
  --voxel-size <float>         Fixed voxel size in simulation units (meters). Recommended for animations.
  --quality <preset>           draft | medium | high | ultra (default: medium)
  --backend <mode>             auto | cuda | cpu (default: auto)
  --method <mode>              isotropic | anisotropic (overrides quality preset)
  --voxel-scale <float>        Voxel size multiplier on estimated dp when --voxel-size is omitted
  --radius-scale <float>       Kernel support radius multiplier on dp (default: 2.0)
  --iso <float>                SPH volume-fraction isosurface threshold (default: 0.5)

Filtering & Clipping (surface & points):
  --min-density <float>        Exclude particles with Particle_Density < threshold
  --density-field <name>       Field used by --min-density (default: Particle_Density)
  --min-neighbors <int>        Exclude particles with fewer geometric neighbors within support radius
  --clip <px,py,pz:nx,ny,nz>   Clip half-space keeping dot(x - p, n) >= 0 (repeatable!)
  --clip-combine <mode>        intersect (default, AND for half/quarter models) | union (OR for cutouts)
  --clip-mode <mode>           capped (default, flat capped cross-section) | particles | mesh
  --keep-box <x0,y0,z0,x1,y1,z1>     Crop to axis-aligned bounding box
  --exclude-box <x0,y0,z0,x1,y1,z1>  Carve out axis-aligned box region (repeatable!)

Grouping & Attributes (surface & points):
  --group-by <field>           Material_ID (default) | ObjectID | none
  --materials <id,id,...>      Process only specified Material_ID / ObjectID values
  --merge                      Merge all material groups into one output file (default: separate files)
  --fields <name|all|none>     Interpolate VTU PointData fields onto vertices (default: all)
  --color-by <field>           Bake RGB vertex colors ('Col') from field (or <vec>_mag)
  --colormap <name>            turbo (default) | viridis | plasma | rainbow | rainbow-blended-white
  --color-range <min,max>      Explicit min,max range for --color-by

Mesh Compactness, Scale & Output:
  --smooth-iters <int>         Taubin volume-preserving smoothing iterations
  --decimate <ratio>           QEM triangle retention ratio in (0, 1] (e.g. 0.35 keeps 35% tris)
  --target-tris <int>          Explicit QEM triangle target count per surface
  --min-component-tris <int>   Remove isolated mesh islands smaller than N triangles
  --stride <int>               Subsampling stride for 'points' subcommand (default: 1)
  --scale <float>              Coordinate scale factor (e.g. 1000 for meters -> mm in Blender)
  --up-axis <z|y>              Output up-axis orientation (default: z)
  -o, --output <path>          Output file path (or prefix when splitting materials)
  --out-dir <dir>              Output directory for generated files
  --format <fmt[,fmt...]>      ply (default) | vtp | stl | obj (comma-separated for multiple)
  --ascii                      Write ASCII instead of compact binary little-endian
  --threads <int>              OpenMP CPU thread count (default: all cores)
  -v, --verbose                Print per-stage execution timings and brick stats
  -h, --help                   Show this help message
)";
}

std::vector<std::string> split_csv(const std::string& s, char delim = ',') {
  std::vector<std::string> out;
  std::stringstream ss(s);
  std::string item;
  while (std::getline(ss, item, delim)) {
    if (!item.empty()) out.push_back(item);
  }
  return out;
}

std::vector<float> parse_floats(const std::string& s, size_t expected) {
  auto parts = split_csv(s, ',');
  if (parts.size() != expected) {
    throw std::runtime_error("Expected " + std::to_string(expected) +
                             " comma-separated numbers in '" + s + "'");
  }
  std::vector<float> vals(expected);
  for (size_t i = 0; i < expected; ++i) vals[i] = std::stof(parts[i]);
  return vals;
}

ClipPlane parse_clip_plane(const std::string& spec) {
  size_t colon = spec.find(':');
  if (colon == std::string::npos) {
    throw std::runtime_error("Invalid --clip '" + spec + "' (expected px,py,pz:nx,ny,nz)");
  }
  auto p = parse_floats(spec.substr(0, colon), 3);
  auto n = parse_floats(spec.substr(colon + 1), 3);
  Vec3f nv = normalize(Vec3f{n[0], n[1], n[2]});
  return ClipPlane{Vec3f{p[0], p[1], p[2]}, nv};
}

ClipBox parse_clip_box(const std::string& spec) {
  auto b = parse_floats(spec, 6);
  return ClipBox{
      Vec3f{std::min(b[0], b[3]), std::min(b[1], b[4]), std::min(b[2], b[5])},
      Vec3f{std::max(b[0], b[3]), std::max(b[1], b[4]), std::max(b[2], b[5])},
  };
}

std::vector<std::string> expand_inputs(const std::vector<std::string>& raw_inputs) {
  std::vector<std::string> files;
  for (const auto& pat : raw_inputs) {
    if (fs::exists(pat) && fs::is_directory(pat)) {
      std::vector<std::string> dir_vtu;
      for (const auto& entry : fs::directory_iterator(pat)) {
        if (entry.is_regular_file() && entry.path().extension() == ".vtu") {
          dir_vtu.push_back(entry.path().string());
        }
      }
      std::sort(dir_vtu.begin(), dir_vtu.end());
      files.insert(files.end(), dir_vtu.begin(), dir_vtu.end());
    } else if (pat.find('*') != std::string::npos || pat.find('?') != std::string::npos) {
      glob_t g{};
      if (glob(pat.c_str(), GLOB_TILDE, nullptr, &g) == 0) {
        std::vector<std::string> matched;
        for (size_t i = 0; i < g.gl_pathc; ++i) matched.emplace_back(g.gl_pathv[i]);
        std::sort(matched.begin(), matched.end());
        files.insert(files.end(), matched.begin(), matched.end());
      }
      globfree(&g);
    } else {
      files.push_back(pat);
    }
  }
  return files;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc < 2) {
      print_usage();
      return 1;
    }

    std::string subcmd = argv[1];
    if (subcmd == "-h" || subcmd == "--help" || subcmd == "help") {
      print_usage();
      return 0;
    }

    if (subcmd == "info") {
      if (argc < 3) {
        throw std::runtime_error("Usage: blastpost info <input.vtu>");
      }
      run_info_command(argv[2]);
      return 0;
    }

    if (subcmd != "surface" && subcmd != "points" && subcmd != "fem-mesh") {
      throw std::runtime_error("Unknown subcommand '" + subcmd +
                               "'. Expected 'info', 'surface', 'points', or 'fem-mesh'.");
    }

    SurfaceOptions sopts;
    PointsOptions popts;
    FemMeshOptions fopts;
    QualityPreset preset = QualityPreset::Medium;
    bool method_set = false;
    bool vscale_set = false;
    bool smooth_set = false;
    bool decimate_set = false;
    bool format_set = false;
    bool fields_set = false;

    std::vector<std::string> raw_inputs;
    std::string output_arg;
    std::string out_dir;

    auto require_next = [&](int& i, const std::string& flag) -> std::string {
      if (i + 1 >= argc) throw std::runtime_error("Missing argument for " + flag);
      return argv[++i];
    };

    for (int i = 2; i < argc; ++i) {
      std::string arg = argv[i];
      if (arg == "-h" || arg == "--help") {
        print_usage();
        return 0;
      } else if (arg == "-v" || arg == "--verbose") {
        sopts.verbose = popts.verbose = true;
      } else if (arg == "-o" || arg == "--output") {
        output_arg = require_next(i, arg);
      } else if (arg == "--out-dir") {
        out_dir = require_next(i, arg);
      } else if (arg == "--quality") {
        std::string q = require_next(i, arg);
        if (q == "draft") preset = QualityPreset::Draft;
        else if (q == "medium") preset = QualityPreset::Medium;
        else if (q == "high") preset = QualityPreset::High;
        else if (q == "ultra") preset = QualityPreset::Ultra;
        else throw std::runtime_error("Unknown --quality '" + q + "' (draft|medium|high|ultra)");
      } else if (arg == "--backend") {
        std::string b = require_next(i, arg);
        if (b == "auto") sopts.backend = Backend::Auto;
        else if (b == "cuda" || b == "gpu") sopts.backend = Backend::Cuda;
        else if (b == "cpu") sopts.backend = Backend::Cpu;
        else throw std::runtime_error("Unknown --backend '" + b + "' (auto|cuda|cpu)");
      } else if (arg == "--method") {
        std::string m = require_next(i, arg);
        if (m == "isotropic" || m == "iso") sopts.method = ReconMethod::Isotropic;
        else if (m == "anisotropic" || m == "aniso") sopts.method = ReconMethod::Anisotropic;
        else throw std::runtime_error("Unknown --method '" + m + "' (isotropic|anisotropic)");
        method_set = true;
      } else if (arg == "--voxel-size") {
        float v = std::stof(require_next(i, arg));
        if (v <= 0.0f) throw std::runtime_error("--voxel-size must be > 0");
        sopts.voxel_size = v;
      } else if (arg == "--particle-spacing") {
        float v = std::stof(require_next(i, arg));
        if (v <= 0.0f) throw std::runtime_error("--particle-spacing must be > 0");
        sopts.particle_spacing = v;
      } else if (arg == "--voxel-scale") {
        sopts.voxel_scale = std::stof(require_next(i, arg));
        vscale_set = true;
      } else if (arg == "--radius-scale") {
        sopts.radius_scale = std::stof(require_next(i, arg));
      } else if (arg == "--iso") {
        sopts.iso_level = std::stof(require_next(i, arg));
      } else if (arg == "--aniso-kr") {
        sopts.aniso_kr = std::stof(require_next(i, arg));
      } else if (arg == "--min-density") {
        float md = std::stof(require_next(i, arg));
        sopts.min_density = popts.min_density = md;
      } else if (arg == "--density-field") {
        sopts.density_field = popts.density_field = require_next(i, arg);
      } else if (arg == "--min-neighbors") {
        sopts.min_neighbors = std::stoi(require_next(i, arg));
      } else if (arg == "--clip") {
        ClipPlane cp = parse_clip_plane(require_next(i, arg));
        sopts.clip_planes.push_back(cp);
        popts.clip_planes.push_back(cp);
      } else if (arg == "--clip-combine") {
        std::string cc = require_next(i, arg);
        if (cc == "intersect" || cc == "and") {
          sopts.clip_combine = popts.clip_combine = ClipCombine::Intersect;
        } else if (cc == "union" || cc == "or") {
          sopts.clip_combine = popts.clip_combine = ClipCombine::Union;
        } else {
          throw std::runtime_error("Unknown --clip-combine '" + cc + "' (intersect|union)");
        }
      } else if (arg == "--clip-mode") {
        std::string cm = require_next(i, arg);
        if (cm == "capped") sopts.clip_mode = ClipMode::Capped;
        else if (cm == "particles") sopts.clip_mode = ClipMode::Particles;
        else if (cm == "mesh") sopts.clip_mode = ClipMode::Mesh;
        else throw std::runtime_error("Unknown --clip-mode '" + cm + "' (capped|particles|mesh)");
      } else if (arg == "--keep-box") {
        ClipBox kb = parse_clip_box(require_next(i, arg));
        sopts.keep_box = popts.keep_box = kb;
      } else if (arg == "--exclude-box") {
        ClipBox eb = parse_clip_box(require_next(i, arg));
        sopts.exclude_boxes.push_back(eb);
        popts.exclude_boxes.push_back(eb);
      } else if (arg == "--group-by") {
        sopts.group_by = popts.group_by = require_next(i, arg);
      } else if (arg == "--materials") {
        for (const auto& s : split_csv(require_next(i, arg))) {
          int id = std::stoi(s);
          sopts.material_filter.push_back(id);
          popts.material_filter.push_back(id);
        }
      } else if (arg == "--merge") {
        sopts.merge_groups = popts.merge_groups = true;
        sopts.split_groups_explicit = false;
      } else if (arg == "--split-objects") {
        sopts.merge_groups = popts.merge_groups = false;
        sopts.split_groups_explicit = true;
      } else if (arg == "--fields") {
        if (!fields_set) {
          sopts.fields.clear();
          popts.fields.clear();
          fields_set = true;
        }
        auto fs_list = split_csv(require_next(i, arg));
        sopts.fields.insert(sopts.fields.end(), fs_list.begin(), fs_list.end());
        popts.fields.insert(popts.fields.end(), fs_list.begin(), fs_list.end());
      } else if (arg == "--color-by") {
        sopts.color_by = popts.color_by = require_next(i, arg);
      } else if (arg == "--colormap") {
        sopts.colormap = popts.colormap = require_next(i, arg);
      } else if (arg == "--color-range") {
        auto r = parse_floats(require_next(i, arg), 2);
        sopts.color_range = popts.color_range = std::make_pair(r[0], r[1]);
      } else if (arg == "--smooth-iters") {
        sopts.smooth_iters = std::stoi(require_next(i, arg));
        smooth_set = true;
      } else if (arg == "--decimate") {
        sopts.decimate_ratio = std::stof(require_next(i, arg));
        decimate_set = true;
      } else if (arg == "--target-tris") {
        sopts.target_tris = static_cast<size_t>(std::stoull(require_next(i, arg)));
        decimate_set = true;
      } else if (arg == "--min-component-tris") {
        sopts.min_component_tris = static_cast<size_t>(std::stoull(require_next(i, arg)));
      } else if (arg == "--stride") {
        popts.stride = static_cast<size_t>(std::stoull(require_next(i, arg)));
      } else if (arg == "--scale") {
        float sc = std::stof(require_next(i, arg));
        if (sc <= 0.0f) throw std::runtime_error("--scale must be > 0");
        sopts.scale = popts.scale = sc;
      } else if (arg == "--up-axis") {
        std::string ua = require_next(i, arg);
        if (ua == "z" || ua == "Z") sopts.up_axis = popts.up_axis = UpAxis::Z;
        else if (ua == "y" || ua == "Y") sopts.up_axis = popts.up_axis = UpAxis::Y;
        else throw std::runtime_error("Unknown --up-axis '" + ua + "' (z|y)");
      } else if (arg == "--format") {
        sopts.formats.clear();
        for (const auto& tok : split_csv(require_next(i, arg))) {
          MeshFormat mf = parse_mesh_format(tok);
          if (std::find(sopts.formats.begin(), sopts.formats.end(), mf) == sopts.formats.end()) {
            sopts.formats.push_back(mf);
          }
        }
        if (sopts.formats.empty()) {
          throw std::runtime_error("Empty --format specification.");
        }
        sopts.format = sopts.formats[0];
        format_set = true;
      } else if (arg == "--ascii") {
        sopts.ascii = popts.ascii = true;
      } else if (arg == "--flat") {
        fopts.flat_normals = true;
      } else if (arg == "--crease-angle") {
        fopts.crease_angle_deg = std::stof(require_next(i, arg));
      } else if (arg == "--no-pinballs") {
        fopts.export_pinballs = false;
      } else if (arg == "--threads") {
        sopts.threads = popts.threads = std::stoi(require_next(i, arg));
      } else if (!arg.empty() && arg[0] == '-') {
        throw std::runtime_error("Unknown option: " + arg);
      } else {
        raw_inputs.push_back(arg);
      }
    }

    apply_quality_preset(sopts, preset, method_set, vscale_set, smooth_set, decimate_set);

    // Infer output format from -o extension if --format was not explicitly set
    if (!format_set && !output_arg.empty()) {
      std::string ext = fs::path(output_arg).extension().string();
      if (!ext.empty()) {
        sopts.format = parse_mesh_format(ext);
        sopts.formats = {sopts.format};
      }
    }

    auto inputs = expand_inputs(raw_inputs);
    if (inputs.empty()) {
      throw std::runtime_error("No matching input .vtu files found.");
    }

    if (subcmd == "surface") {
      run_surface_pipeline(inputs, output_arg, out_dir, sopts);
    } else if (subcmd == "fem-mesh") {
      fopts.group_by = (sopts.group_by == "Material_ID" && !sopts.merge_groups) ? "Part_ID" : sopts.group_by;
      fopts.merge_groups = sopts.merge_groups;
      fopts.scale = sopts.scale;
      fopts.up_axis = (sopts.up_axis == UpAxis::Y) ? 'y' : 'z';
      fopts.color_by = sopts.color_by;
      fopts.colormap = sopts.colormap;
      if (sopts.color_range.has_value()) {
        fopts.has_color_range = true;
        fopts.color_min = sopts.color_range->first;
        fopts.color_max = sopts.color_range->second;
      }
      fopts.formats = sopts.formats.empty() ? std::vector<MeshFormat>{sopts.format} : sopts.formats;
      fopts.ascii = sopts.ascii;
      fopts.output_path = output_arg;
      fopts.out_dir = out_dir;
      fopts.verbose = sopts.verbose;
      for (const auto& vtu : inputs) {
        FemMeshResult r = run_fem_mesh_pipeline(vtu, fopts);
        std::cout << "[blastpost] fem-mesh " << vtu << ": " << r.solid_cells << " solid cells -> "
                  << r.boundary_faces << " boundary faces (" << r.output_triangles << " tris), "
                  << r.free_pinballs << " free pinballs -> " << r.written_files.size() << " file(s)\n";
      }
    } else {
      run_points_pipeline(inputs, output_arg, out_dir, popts);
    }
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "[blastpost] Error: " << e.what() << "\n";
    return 1;
  }
}

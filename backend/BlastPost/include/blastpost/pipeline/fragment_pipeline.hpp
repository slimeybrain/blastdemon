#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>
#include "blastpost/core/types.hpp"

namespace blastpost {

enum class FragmentBinScale {
  Linear,
  Log,
  Quantile
};

struct FragmentOptions {
  // Filtering
  std::vector<int> object_ids;
  std::vector<int> material_ids;
  float max_damage = 0.99f;
  std::string damage_field = "Damage";
  std::optional<float> min_density;
  std::string density_field = "Particle_Density";

  // Clustering
  std::optional<float> particle_spacing;  // Optional override for dp
  float link_scale = 1.6f;                // r_link = link_scale * dp
  std::optional<float> link_radius;       // Explicit linking radius override (meters)
  int min_particles = 8;                  // Minimum particles to be a valid fragment

  // Mass & Material
  float density = 7850.0f;                // kg/m^3 (used if Mass array not in VTU)
  std::optional<float> particle_mass;     // Explicit per-particle mass override (kg)
  float min_mass_g = 0.0f;                // Minimum fragment mass in grams (0 = disabled)

  // Histogram & Flat-sheet Layout
  int bins = 6;
  FragmentBinScale bin_scale = FragmentBinScale::Linear;
  std::string color_by = "black";         // black | mass | velocity | plastic_strain | bin
  std::string colormap = "turbo";
  float sheet_gap_scale = 6.0f;           // Minimum gap between fragments in units of dp
  float scale = 1.0f;                     // 3D output scale factor (e.g. 1000 for mm)
  UpAxis up_axis = UpAxis::Z;

  // Output
  std::string out_dir;
  std::string output_prefix;              // Optional prefix (defaults to "fragments")
  std::vector<MeshFormat> formats = {MeshFormat::Ply};
  bool ascii = false;
  int threads = 0;
  bool verbose = false;
};

struct FragmentInfo {
  int id = 0;                 // 1-based fragment ID (sorted by descending mass)
  int bin_index = 0;          // 0-based histogram bin index
  int object_id = -1;
  int material_id = -1;
  size_t particle_count = 0;

  double mass_kg = 0.0;
  double volume_m3 = 0.0;
  double equiv_diameter_m = 0.0;

  Vec3f centroid{0.0f, 0.0f, 0.0f};
  Vec3f mean_velocity{0.0f, 0.0f, 0.0f};
  float speed_m_s = 0.0f;
  float mean_plastic_strain = 0.0f;
  float mean_damage = 0.0f;

  // Principal axes (sorted L >= W >= T) in meters
  Vec3f pca_extents{0.0f, 0.0f, 0.0f};
  // Local PCA basis rows (e1, e2, e3)
  Vec3f pca_axis_0{1.0f, 0.0f, 0.0f};
  Vec3f pca_axis_1{0.0f, 1.0f, 0.0f};
  Vec3f pca_axis_2{0.0f, 0.0f, 1.0f};
  // Bounding-box midpoint in sheet-aligned PCA coordinates (width along X, length along Y)
  float pca_mid_x = 0.0f;
  float pca_mid_y = 0.0f;

  // Placement on the flat sheet (in meters, XY plane, resting at z >= 0)
  Vec3f sheet_center{0.0f, 0.0f, 0.0f};
  // Solid 2D scanline-merged silhouette rectangles (x0, y0, x1, y1 in meters relative to sheet_center)
  std::vector<float> svg_rects;
};

struct FragmentBinInfo {
  int bin_index = 0;
  double mass_min_kg = 0.0;
  double mass_max_kg = 0.0;
  size_t fragment_count = 0;
  double total_mass_kg = 0.0;
  float col_x_min = 0.0f;
  float col_x_max = 0.0f;
  float badge_x = 0.0f;
  float badge_y = 0.0f;
};

struct FragmentResult {
  std::string input_file;
  size_t total_input_particles = 0;
  size_t target_particles = 0;
  size_t filtered_particles = 0;
  size_t failed_particles = 0;
  size_t fragment_particles = 0;
  size_t noise_particles = 0;
  float dp = 0.0f;
  float link_radius = 0.0f;

  double total_fragment_mass_kg = 0.0;
  double failed_mass_kg = 0.0;
  double noise_mass_kg = 0.0;
  double unaccounted_mass_kg = 0.0;
  double total_target_mass_kg = 0.0;
  double min_mass_kg = 0.0;
  double max_mass_kg = 0.0;
  double mean_mass_kg = 0.0;
  double n50_mass_kg = 0.0;  // Mass at 50% cumulative fragment mass

  std::vector<FragmentInfo> fragments;
  std::vector<FragmentBinInfo> bins;

  // 3D flat-sheet point cloud (PCA-flattened fragments arranged in histogram columns)
  PointCloud sheet_cloud;
  std::vector<RGBColor> sheet_colors;

  float sheet_width_m = 0.0f;
  float sheet_height_m = 0.0f;
  float unaccounted_center_x = 0.0f;
  float unaccounted_center_y = 0.0f;
  float unaccounted_width_m = 0.0f;
  float unaccounted_height_m = 0.0f;
};

// Resolves a .vtu, .pvd, or directory path to the final .vtu file path.
std::string resolve_final_vtu_path(const std::string& input_path);

// Runs the complete fragment extraction, clustering, PCA flattening, and histogram layout pipeline.
FragmentResult run_fragment_analysis(const std::string& input_path, const FragmentOptions& opts);

// High-level CLI driver: runs analysis and writes CSV, JSON, SVG sheet, SVG distribution, and PLY/VTP.
void run_fragments_pipeline(const std::vector<std::string>& raw_inputs,
                            const std::string& output_arg,
                            const std::string& out_dir,
                            const FragmentOptions& opts);

}  // namespace blastpost

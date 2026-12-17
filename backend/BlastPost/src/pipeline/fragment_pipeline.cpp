#include "blastpost/pipeline/fragment_pipeline.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <regex>
#include <stdexcept>
#include <unordered_map>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "blastpost/core/timer.hpp"
#include "blastpost/io/fragment_writer.hpp"
#include "blastpost/io/mesh_writer.hpp"
#include "blastpost/io/vtu_reader.hpp"
#include "blastpost/mesh/mesh_ops.hpp"
#include "compute/spatial_hash.hpp"
#include "compute/surface_backend.hpp"

namespace fs = std::filesystem;

namespace blastpost {
namespace {

bool contains_int(const std::vector<int>& vec, int val) {
  return std::find(vec.begin(), vec.end(), val) != vec.end();
}

void jacobi_eigen_3x3(float c00, float c01, float c02,
                      float c11, float c12, float c22,
                      Vec3f& out_e0, Vec3f& out_e1, Vec3f& out_e2) {
  float a00 = c00, a01 = c01, a02 = c02, a11 = c11, a12 = c12, a22 = c22;
  float v00 = 1.0f, v01 = 0.0f, v02 = 0.0f;
  float v10 = 0.0f, v11 = 1.0f, v12 = 0.0f;
  float v20 = 0.0f, v21 = 0.0f, v22 = 1.0f;

  auto jacobi_step = [](float& app, float& aqq, float& apq, float& apr, float& aqr,
                        float& vp0, float& vq0, float& vp1, float& vq1, float& vp2, float& vq2) {
    if (std::fabs(apq) <= 1e-24f) return;
    float tau = (aqq - app) / (2.0f * apq);
    float root = std::sqrt(1.0f + tau * tau);
    float t = (tau >= 0.0f) ? (1.0f / (tau + root)) : (-1.0f / (-tau + root));
    float c = 1.0f / std::sqrt(1.0f + t * t);
    float s = t * c;

    app -= t * apq;
    aqq += t * apq;
    apq = 0.0f;

    float n_apr = c * apr - s * aqr;
    float n_aqr = s * apr + c * aqr;
    apr = n_apr;
    aqr = n_aqr;

    float n_vp0 = c * vp0 - s * vq0, n_vq0 = s * vp0 + c * vq0;
    vp0 = n_vp0; vq0 = n_vq0;
    float n_vp1 = c * vp1 - s * vq1, n_vq1 = s * vp1 + c * vq1;
    vp1 = n_vp1; vq1 = n_vq1;
    float n_vp2 = c * vp2 - s * vq2, n_vq2 = s * vp2 + c * vq2;
    vp2 = n_vp2; vq2 = n_vq2;
  };

  for (int iter = 0; iter < 12; ++iter) {
    jacobi_step(a00, a11, a01, a02, a12, v00, v01, v10, v11, v20, v21);
    jacobi_step(a00, a22, a02, a01, a12, v00, v02, v10, v12, v20, v22);
    jacobi_step(a11, a22, a12, a01, a02, v01, v02, v11, v12, v21, v22);
  }

  struct EigPair {
    float val;
    Vec3f vec;
  };
  EigPair pairs[3] = {
      {a00, normalize(Vec3f{v00, v10, v20})},
      {a11, normalize(Vec3f{v01, v11, v21})},
      {a22, normalize(Vec3f{v02, v12, v22})},
  };
  std::sort(pairs, pairs + 3, [](const EigPair& a, const EigPair& b) {
    return a.val > b.val;
  });

  out_e0 = pairs[0].vec;
  out_e1 = pairs[1].vec;
  // Ensure right-handed orthonormal basis
  out_e2 = normalize(cross(out_e0, out_e1));
  out_e1 = normalize(cross(out_e2, out_e0));
}

struct DisjointSet {
  std::vector<uint32_t> parent;

  explicit DisjointSet(size_t n) : parent(n) {
    std::iota(parent.begin(), parent.end(), 0U);
  }

  uint32_t find(uint32_t x) {
    while (parent[x] != x) {
      parent[x] = parent[parent[x]];
      x = parent[x];
    }
    return x;
  }

  void unite(uint32_t a, uint32_t b) {
    uint32_t ra = find(a);
    uint32_t rb = find(b);
    if (ra != rb) {
      if (ra < rb) parent[rb] = ra;
      else parent[ra] = rb;
    }
  }
};

}  // namespace

std::string resolve_final_vtu_path(const std::string& input_path) {
  fs::path p(input_path);
  if (!fs::exists(p)) {
    throw std::runtime_error("Input path does not exist: " + input_path);
  }

  if (fs::is_directory(p)) {
    std::vector<std::string> vtus;
    for (const auto& entry : fs::directory_iterator(p)) {
      if (entry.is_regular_file() && entry.path().extension() == ".vtu") {
        vtus.push_back(entry.path().string());
      }
    }
    if (vtus.empty()) {
      throw std::runtime_error("No .vtu files found in directory: " + input_path);
    }
    std::sort(vtus.begin(), vtus.end());
    return vtus.back();
  }

  if (p.extension() == ".pvd") {
    std::ifstream in(p);
    if (!in) throw std::runtime_error("Failed to open .pvd file: " + input_path);
    std::string content((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    std::regex re("file\\s*=\\s*\"([^\"]+\\.vtu)\"");
    std::sregex_iterator it(content.begin(), content.end(), re);
    std::sregex_iterator end;
    std::string last_file;
    for (; it != end; ++it) {
      last_file = (*it)[1].str();
    }
    if (last_file.empty()) {
      throw std::runtime_error("No .vtu DataSet entries found in PVD: " + input_path);
    }
    fs::path resolved = p.parent_path() / last_file;
    return resolved.string();
  }

  return input_path;
}

FragmentResult run_fragment_analysis(const std::string& input_path, const FragmentOptions& opts) {
#ifdef _OPENMP
  if (opts.threads > 0) omp_set_num_threads(opts.threads);
#endif

  ScopedTimer total_timer("fragments_total", opts.verbose);
  std::string vtu_path = resolve_final_vtu_path(input_path);

  if (opts.verbose) {
    std::cout << "[blastpost] fragments: reading " << vtu_path << "\n";
  }

  // Selective read of only the fields needed for fragmentation analysis
  std::vector<std::string> req_fields = {
      "ObjectID", "Material_ID", opts.damage_field, "Velocity", "Plastic_Strain", "Mass"};
  if (opts.min_density.has_value() && opts.density_field != "Mass") {
    req_fields.push_back(opts.density_field);
  }
  PointCloud cloud = read_vtu_points(vtu_path, req_fields, opts.verbose);

  FragmentResult res;
  res.input_file = vtu_path;
  res.total_input_particles = cloud.size();

  const FieldArray* f_obj = cloud.find_field("ObjectID");
  const FieldArray* f_mat = cloud.find_field("Material_ID");
  const FieldArray* f_dmg = cloud.find_field(opts.damage_field);
  const FieldArray* f_vel = cloud.find_field("Velocity");
  const FieldArray* f_eps = cloud.find_field("Plastic_Strain");
  const FieldArray* f_mass = cloud.find_field("Mass");
  const FieldArray* f_dens = opts.min_density.has_value() ? cloud.find_field(opts.density_field) : nullptr;

  if (!opts.object_ids.empty() && !f_obj) {
    throw std::runtime_error("--object-id specified, but VTU has no 'ObjectID' PointData array.");
  }
  if (!opts.material_ids.empty() && !f_mat) {
    throw std::runtime_error("--material-id specified, but VTU has no 'Material_ID' PointData array.");
  }

  // 1. Filter particles
  std::vector<uint32_t> filt_idx;
  filt_idx.reserve(cloud.size());
  double failed_mass_vtu = 0.0;
  for (size_t i = 0; i < cloud.size(); ++i) {
    if (!opts.object_ids.empty() && f_obj) {
      int oid = static_cast<int>(std::lround(f_obj->values[i]));
      if (!contains_int(opts.object_ids, oid)) continue;
    }
    if (!opts.material_ids.empty() && f_mat) {
      int mid = static_cast<int>(std::lround(f_mat->values[i]));
      if (!contains_int(opts.material_ids, mid)) continue;
    }
    res.target_particles++;
    bool failed = false;
    if (f_dmg && f_dmg->values[i] > opts.max_damage) {
      failed = true;
    }
    if (!failed && opts.min_density.has_value() && f_dens && f_dens->values[i] < *opts.min_density) {
      failed = true;
    }
    if (failed) {
      res.failed_particles++;
      if (f_mass) failed_mass_vtu += static_cast<double>(f_mass->values[i]);
      continue;
    }
    filt_idx.push_back(static_cast<uint32_t>(i));
  }

  res.filtered_particles = filt_idx.size();
  if (filt_idx.empty()) {
    if (opts.verbose) {
      std::cout << "[blastpost] fragments: 0 particles remained after filtering.\n";
    }
    return res;
  }

  // 2. Estimate dp & linking radius
  float dp = opts.particle_spacing.has_value()
                 ? *opts.particle_spacing
                 : estimate_particle_spacing_cpu(cloud.points, filt_idx);
  if (dp <= 0.0f) dp = 1e-3f;
  float r_link = opts.link_radius.has_value() ? *opts.link_radius : (opts.link_scale * dp);
  res.dp = dp;
  res.link_radius = r_link;

  if (opts.verbose) {
    std::cout << "[blastpost] fragments: filtered=" << filt_idx.size() << " / " << cloud.size()
              << ", dp=" << dp << " m, r_link=" << r_link << " m\n";
  }

  // 3. Spatial-hash connected components on filtered particles
  AABB bounds;
  for (uint32_t idx : filt_idx) bounds.expand(cloud.points[idx]);
  Vec3f origin = bounds.min_pt;
  float inv_cell = 1.0f / r_link;
  float r_link2 = r_link * r_link;

  const size_t nf = filt_idx.size();
  struct CellEntry {
    uint64_t key;
    uint32_t local_idx;
  };
  std::vector<CellEntry> entries(nf);

#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for (size_t k = 0; k < nf; ++k) {
    const Vec3f& p = cloud.points[filt_idx[k]];
    int32_t ix = static_cast<int32_t>(std::floor((p.x - origin.x) * inv_cell));
    int32_t iy = static_cast<int32_t>(std::floor((p.y - origin.y) * inv_cell));
    int32_t iz = static_cast<int32_t>(std::floor((p.z - origin.z) * inv_cell));
    entries[k] = {pack_coord3(ix, iy, iz), static_cast<uint32_t>(k)};
  }

  std::sort(entries.begin(), entries.end(), [](const CellEntry& a, const CellEntry& b) {
    return a.key < b.key;
  });

  struct CellSpan {
    uint64_t key;
    uint32_t start;
    uint32_t end;
  };
  std::vector<CellSpan> cells;
  cells.reserve(nf / 4 + 1);
  for (uint32_t i = 0; i < static_cast<uint32_t>(nf);) {
    uint32_t j = i + 1;
    while (j < nf && entries[j].key == entries[i].key) ++j;
    cells.push_back({entries[i].key, i, j});
    i = j;
  }

  auto find_cell = [&](uint64_t key) -> const CellSpan* {
    auto it = std::lower_bound(cells.begin(), cells.end(), key,
                               [](const CellSpan& c, uint64_t k) { return c.key < k; });
    if (it != cells.end() && it->key == key) return &(*it);
    return nullptr;
  };

  DisjointSet dsu(nf);

  // Check self cell + 13 forward neighbor cells (covers all 26 neighbors symmetrically)
  constexpr int kForwardOffsets[14][3] = {
      {0, 0, 0},
      {1, 0, 0},
      {0, 1, 0},
      {0, 0, 1},
      {1, 1, 0},
      {1, -1, 0},
      {1, 0, 1},
      {1, 0, -1},
      {0, 1, 1},
      {0, 1, -1},
      {1, 1, 1},
      {1, 1, -1},
      {1, -1, 1},
      {1, -1, -1},
  };

  for (const auto& cell : cells) {
    int32_t cx, cy, cz;
    unpack_coord3(cell.key, cx, cy, cz);

    // Self-cell pairs
    for (uint32_t ia = cell.start; ia < cell.end; ++ia) {
      uint32_t la = entries[ia].local_idx;
      const Vec3f& pa = cloud.points[filt_idx[la]];
      for (uint32_t ib = ia + 1; ib < cell.end; ++ib) {
        uint32_t lb = entries[ib].local_idx;
        if (dsu.find(la) == dsu.find(lb)) continue;
        const Vec3f& pb = cloud.points[filt_idx[lb]];
        Vec3f d = pa - pb;
        if (dot(d, d) <= r_link2) {
          dsu.unite(la, lb);
        }
      }
    }

    // Forward neighbor cells
    for (int ni = 1; ni < 14; ++ni) {
      uint64_t nkey = pack_coord3(cx + kForwardOffsets[ni][0],
                                  cy + kForwardOffsets[ni][1],
                                  cz + kForwardOffsets[ni][2]);
      const CellSpan* ncell = find_cell(nkey);
      if (!ncell) continue;

      for (uint32_t ia = cell.start; ia < cell.end; ++ia) {
        uint32_t la = entries[ia].local_idx;
        const Vec3f& pa = cloud.points[filt_idx[la]];
        for (uint32_t ib = ncell->start; ib < ncell->end; ++ib) {
          uint32_t lb = entries[ib].local_idx;
          if (dsu.find(la) == dsu.find(lb)) continue;
          const Vec3f& pb = cloud.points[filt_idx[lb]];
          Vec3f d = pa - pb;
          if (dot(d, d) <= r_link2) {
            dsu.unite(la, lb);
          }
        }
      }
    }
  }

  // 4. Group particles by connected component root
  std::unordered_map<uint32_t, std::vector<uint32_t>> raw_clusters;
  raw_clusters.reserve(1024);
  for (uint32_t k = 0; k < static_cast<uint32_t>(nf); ++k) {
    uint32_t root = dsu.find(k);
    raw_clusters[root].push_back(filt_idx[k]);
  }

  std::vector<std::vector<uint32_t>> frag_particle_lists;
  for (auto& kv : raw_clusters) {
    if (static_cast<int>(kv.second.size()) >= opts.min_particles) {
      res.fragment_particles += kv.second.size();
      frag_particle_lists.push_back(std::move(kv.second));
    } else {
      res.noise_particles += kv.second.size();
    }
  }

  if (frag_particle_lists.empty()) {
    if (opts.verbose) {
      std::cout << "[blastpost] fragments: 0 fragments met --min-particles=" << opts.min_particles << "\n";
    }
    return res;
  }

  // 5. Compute per-fragment physical metrics & 3D PCA
  const double default_mp = opts.particle_mass.has_value()
                                ? static_cast<double>(*opts.particle_mass)
                                : (static_cast<double>(opts.density) *
                                   static_cast<double>(dp) * static_cast<double>(dp) * static_cast<double>(dp));
  const double pi = 3.14159265358979323846;

  struct FragWithParticles {
    FragmentInfo info;
    std::vector<uint32_t> particles;
  };
  std::vector<FragWithParticles> frags(frag_particle_lists.size());

#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1)
#endif
  for (size_t fi = 0; fi < frag_particle_lists.size(); ++fi) {
    const auto& plist = frag_particle_lists[fi];
    FragmentInfo& info = frags[fi].info;
    info.particle_count = plist.size();

    double sum_m = 0.0;
    double cx = 0.0, cy = 0.0, cz = 0.0;
    double vx = 0.0, vy = 0.0, vz = 0.0;
    double sum_ep = 0.0, sum_dmg = 0.0;

    for (uint32_t idx : plist) {
      double mp = f_mass ? static_cast<double>(f_mass->values[idx]) : default_mp;
      const Vec3f& p = cloud.points[idx];
      sum_m += mp;
      cx += mp * p.x;
      cy += mp * p.y;
      cz += mp * p.z;
      if (f_vel) {
        vx += mp * f_vel->values[3 * idx + 0];
        vy += mp * f_vel->values[3 * idx + 1];
        vz += mp * f_vel->values[3 * idx + 2];
      }
      if (f_eps) sum_ep += f_eps->values[idx];
      if (f_dmg) sum_dmg += f_dmg->values[idx];
    }

    double inv_m = (sum_m > 0.0) ? (1.0 / sum_m) : (1.0 / static_cast<double>(plist.size()));
    info.mass_kg = sum_m;
    info.volume_m3 = sum_m / static_cast<double>(opts.density);
    info.equiv_diameter_m = std::cbrt(6.0 * info.volume_m3 / pi);
    info.centroid = Vec3f{static_cast<float>(cx * inv_m),
                          static_cast<float>(cy * inv_m),
                          static_cast<float>(cz * inv_m)};
    if (f_vel) {
      info.mean_velocity = Vec3f{static_cast<float>(vx * inv_m),
                                 static_cast<float>(vy * inv_m),
                                 static_cast<float>(vz * inv_m)};
      info.speed_m_s = length(info.mean_velocity);
    }
    if (f_eps) info.mean_plastic_strain = static_cast<float>(sum_ep / plist.size());
    if (f_dmg) info.mean_damage = static_cast<float>(sum_dmg / plist.size());
    if (f_obj) info.object_id = static_cast<int>(std::lround(f_obj->values[plist[0]]));
    if (f_mat) info.material_id = static_cast<int>(std::lround(f_mat->values[plist[0]]));

    // 3x3 covariance matrix for PCA flattening
    double c00 = 0, c01 = 0, c02 = 0, c11 = 0, c12 = 0, c22 = 0;
    for (uint32_t idx : plist) {
      Vec3f d = cloud.points[idx] - info.centroid;
      c00 += d.x * d.x;
      c01 += d.x * d.y;
      c02 += d.x * d.z;
      c11 += d.y * d.y;
      c12 += d.y * d.z;
      c22 += d.z * d.z;
    }
    double inv_n = 1.0 / static_cast<double>(plist.size());
    jacobi_eigen_3x3(static_cast<float>(c00 * inv_n), static_cast<float>(c01 * inv_n),
                     static_cast<float>(c02 * inv_n), static_cast<float>(c11 * inv_n),
                     static_cast<float>(c12 * inv_n), static_cast<float>(c22 * inv_n),
                     info.pca_axis_0, info.pca_axis_1, info.pca_axis_2);

    // Compute oriented bounding extents along PCA axes
    Vec3f min_l{1e30f, 1e30f, 1e30f}, max_l{-1e30f, -1e30f, -1e30f};
    for (uint32_t idx : plist) {
      Vec3f d = cloud.points[idx] - info.centroid;
      float lx = dot(d, info.pca_axis_0);
      float ly = dot(d, info.pca_axis_1);
      float lz = dot(d, info.pca_axis_2);
      min_l.x = std::min(min_l.x, lx); max_l.x = std::max(max_l.x, lx);
      min_l.y = std::min(min_l.y, ly); max_l.y = std::max(max_l.y, ly);
      min_l.z = std::min(min_l.z, lz); max_l.z = std::max(max_l.z, lz);
    }
    info.pca_extents = (max_l - min_l) + Vec3f{dp, dp, dp};
    frags[fi].particles = std::move(frag_particle_lists[fi]);
  }

  // Filter by minimum mass if requested
  if (opts.min_mass_g > 0.0f) {
    double min_mass_kg = static_cast<double>(opts.min_mass_g) * 0.001;
    std::vector<FragWithParticles> kept;
    kept.reserve(frags.size());
    for (auto& f : frags) {
      if (f.info.mass_kg >= min_mass_kg) {
        kept.push_back(std::move(f));
      } else {
        res.fragment_particles -= f.info.particle_count;
        res.noise_particles += f.info.particle_count;
      }
    }
    frags = std::move(kept);
    if (frags.empty()) return res;
  }

  // Sort fragments by descending mass
  std::sort(frags.begin(), frags.end(), [](const FragWithParticles& a, const FragWithParticles& b) {
    return a.info.mass_kg > b.info.mass_kg;
  });

  // Global mass statistics & N50
  res.total_fragment_mass_kg = 0.0;
  res.min_mass_kg = frags.back().info.mass_kg;
  res.max_mass_kg = frags.front().info.mass_kg;
  for (size_t i = 0; i < frags.size(); ++i) {
    frags[i].info.id = static_cast<int>(i + 1);
    res.total_fragment_mass_kg += frags[i].info.mass_kg;
  }
  res.mean_mass_kg = res.total_fragment_mass_kg / static_cast<double>(frags.size());

  res.failed_mass_kg = f_mass ? failed_mass_vtu : (static_cast<double>(res.failed_particles) * default_mp);
  if (f_mass) {
    // When VTU Mass array exists, noise_mass_kg is total filtered mass minus fragment mass
    double filt_mass = 0.0;
    for (uint32_t idx : filt_idx) filt_mass += static_cast<double>(f_mass->values[idx]);
    res.noise_mass_kg = std::max(0.0, filt_mass - res.total_fragment_mass_kg);
  } else {
    res.noise_mass_kg = static_cast<double>(res.noise_particles) * default_mp;
  }
  res.unaccounted_mass_kg = res.failed_mass_kg + res.noise_mass_kg;
  res.total_target_mass_kg = res.total_fragment_mass_kg + res.unaccounted_mass_kg;

  double cum_mass = 0.0;
  res.n50_mass_kg = res.mean_mass_kg;
  for (const auto& f : frags) {
    cum_mass += f.info.mass_kg;
    if (cum_mass >= 0.5 * res.total_fragment_mass_kg) {
      res.n50_mass_kg = f.info.mass_kg;
      break;
    }
  }

  // 6. Histogram binning
  int nb = std::max(1, opts.bins);
  res.bins.resize(nb);
  double m_min = res.min_mass_kg;
  double m_max = std::max(m_min * 1.0001, res.max_mass_kg);

  for (int b = 0; b < nb; ++b) {
    res.bins[b].bin_index = b;
    if (opts.bin_scale == FragmentBinScale::Log) {
      double l0 = std::log10(std::max(1e-12, m_min));
      double l1 = std::log10(std::max(1e-12, m_max));
      res.bins[b].mass_min_kg = std::pow(10.0, l0 + (l1 - l0) * b / nb);
      res.bins[b].mass_max_kg = std::pow(10.0, l0 + (l1 - l0) * (b + 1) / nb);
    } else if (opts.bin_scale == FragmentBinScale::Quantile) {
      size_t i0 = (frags.size() * b) / nb;
      size_t i1 = (frags.size() * (b + 1)) / nb;
      i1 = std::min(frags.size() - 1, std::max(i0, i1 - 1));
      // frags is sorted descending, so min is at i1, max is at i0
      res.bins[b].mass_min_kg = frags[i1].info.mass_kg;
      res.bins[b].mass_max_kg = frags[i0].info.mass_kg;
    } else {
      // Linear (default)
      res.bins[b].mass_min_kg = m_min + (m_max - m_min) * b / nb;
      res.bins[b].mass_max_kg = m_min + (m_max - m_min) * (b + 1) / nb;
    }
  }

  // Assign each fragment to a bin
  std::vector<std::vector<size_t>> bin_frags(nb);
  for (size_t fi = 0; fi < frags.size(); ++fi) {
    double m = frags[fi].info.mass_kg;
    int bi = 0;
    if (opts.bin_scale == FragmentBinScale::Log) {
      double l0 = std::log10(std::max(1e-12, m_min));
      double l1 = std::log10(std::max(1e-12, m_max));
      double t = (l1 > l0) ? ((std::log10(std::max(1e-12, m)) - l0) / (l1 - l0)) : 0.0;
      bi = std::clamp(static_cast<int>(std::floor(t * nb)), 0, nb - 1);
    } else if (opts.bin_scale == FragmentBinScale::Quantile) {
      // Reverse index since frags is sorted descending (lightest -> bin 0)
      size_t asc_idx = frags.size() - 1 - fi;
      bi = std::clamp(static_cast<int>((asc_idx * nb) / frags.size()), 0, nb - 1);
    } else {
      double t = (m_max > m_min) ? ((m - m_min) / (m_max - m_min)) : 0.0;
      bi = std::clamp(static_cast<int>(std::floor(t * nb)), 0, nb - 1);
    }
    frags[fi].info.bin_index = bi;
    res.bins[bi].fragment_count++;
    res.bins[bi].total_mass_kg += m;
    bin_frags[bi].push_back(fi);
  }

  // 7. Continuous A4 portrait shelf packing (left-to-right, top-to-bottom, zero empty columns)
  float gap = std::max(opts.sheet_gap_scale * dp, 0.004f);
  float pad = gap * 2.0f;

  double total_area = 0.0;
  float max_frag_w = 0.02f;
  for (const auto& f : frags) {
    // Long axis (pca_extents.x) is oriented vertically, width (pca_extents.y) horizontally
    total_area += static_cast<double>(f.info.pca_extents.y + gap) *
                  static_cast<double>(f.info.pca_extents.x + gap);
    max_frag_w = std::max(max_frag_w, f.info.pca_extents.y);
  }

  // Sort fragments within each bin descending by mass once
  for (int b = nb - 1; b >= 0; --b) {
    auto& bvec = bin_frags[b];
    std::sort(bvec.begin(), bvec.end(), [&](size_t a, size_t c) {
      return frags[a].info.mass_kg > frags[c].info.mass_kg;
    });
  }

  auto pack_for_width = [&](float w_try, bool commit) -> float {
    float sx = pad;
    float sy_down = pad;
    float rh = 0.0f;
    for (int b = nb - 1; b >= 0; --b) {
      for (size_t fi : bin_frags[b]) {
        FragmentInfo& info = frags[fi].info;
        float fw = info.pca_extents.y;
        float fh = info.pca_extents.x;
        float ft = info.pca_extents.z;
        if (sx > pad && (sx + fw + pad) > w_try) {
          sx = pad;
          sy_down += rh + gap;
          rh = 0.0f;
        }
        if (commit) {
          info.sheet_center = Vec3f{sx + 0.5f * fw, sy_down + 0.5f * fh, 0.5f * ft};
        }
        sx += fw + gap;
        rh = std::max(rh, fh);
      }
    }
    float h_out = std::max(0.05f, sy_down + rh + pad);
    if (res.unaccounted_mass_kg > 0.0) {
      float splodge_y_down = sy_down + rh + gap * 2.0f;
      double frac = (res.total_fragment_mass_kg > 0.0)
                        ? std::sqrt(res.unaccounted_mass_kg / res.total_fragment_mass_kg)
                        : 0.5;
      float sw_splodge = std::clamp(static_cast<float>(0.38 * w_try * std::clamp(frac, 0.35, 1.4)),
                                    0.08f, std::max(0.08f, w_try - 2.0f * pad));
      float sh_splodge = std::clamp(0.42f * sw_splodge, 0.04f, 0.24f * w_try);
      float label_reserve = std::max(0.03f, 0.035f * w_try);
      h_out = std::max(h_out, splodge_y_down + sh_splodge + label_reserve + pad);
      if (commit) {
        res.unaccounted_width_m = sw_splodge;
        res.unaccounted_height_m = sh_splodge;
        res.unaccounted_center_x = 0.5f * w_try;
        res.unaccounted_center_y = splodge_y_down + 0.5f * sh_splodge;
      }
    }
    return h_out;
  };

  // A4 outer SVG is 1400x1980; drawable area inside header+margins is ~1336x1804 (aspect ~1.35)
  constexpr float kTargetAspect = 1.33f;
  float lo = max_frag_w + 2.0f * pad;
  float hi = std::max(lo * 1.2f, static_cast<float>(std::sqrt(std::max(1e-4, total_area))) * 3.0f);
  for (int iter = 0; iter < 18; ++iter) {
    float mid = 0.5f * (lo + hi);
    float h_mid = pack_for_width(mid, false);
    if (h_mid / mid > kTargetAspect) lo = mid;
    else hi = mid;
  }
  float sheet_w = hi;
  float sheet_h = pack_for_width(sheet_w, true);

  // Flip Y so top row is at y = sheet_h (top of SVG & top of 3D sheet) and bottom row is near 0
  for (auto& fp : frags) {
    fp.info.sheet_center.y = sheet_h - fp.info.sheet_center.y;
  }
  if (res.unaccounted_mass_kg > 0.0) {
    res.unaccounted_center_y = sheet_h - res.unaccounted_center_y;
  }
  for (int b = 0; b < nb; ++b) {
    if (res.bins[b].fragment_count > 0) {
      res.bins[b].badge_y = sheet_h - res.bins[b].badge_y;
    }
  }

  res.sheet_width_m = sheet_w;
  res.sheet_height_m = sheet_h;

  // 8. Build 3D flat-sheet PointCloud & downsampled SVG projections
  res.sheet_cloud.points.reserve(res.fragment_particles);
  res.sheet_colors.reserve(res.fragment_particles);

  FieldArray fa_frag_id{"Fragment_ID", 1, ScalarType::Int32, {}};
  FieldArray fa_frag_mass{"Fragment_Mass_kg", 1, ScalarType::Float32, {}};
  FieldArray fa_bin_id{"Bin_Index", 1, ScalarType::Int32, {}};
  FieldArray fa_speed{"Speed_m_s", 1, ScalarType::Float32, {}};
  FieldArray fa_ep{"Plastic_Strain", 1, ScalarType::Float32, {}};

  fa_frag_id.values.reserve(res.fragment_particles);
  fa_frag_mass.values.reserve(res.fragment_particles);
  fa_bin_id.values.reserve(res.fragment_particles);
  fa_speed.values.reserve(res.fragment_particles);
  fa_ep.values.reserve(res.fragment_particles);

  res.fragments.reserve(frags.size());

  // Color range helpers for 3D sheet
  float max_v = 1.0f, max_ep = 0.1f;
  for (const auto& f : frags) {
    max_v = std::max(max_v, f.info.speed_m_s);
    max_ep = std::max(max_ep, f.info.mean_plastic_strain);
  }
  double log_m_min = std::log10(std::max(1e-12, res.min_mass_kg));
  double log_m_max = std::log10(std::max(res.min_mass_kg * 1.0001, res.max_mass_kg));

  for (auto& fp : frags) {
    FragmentInfo& info = fp.info;
    const auto& plist = fp.particles;

    // Color for this fragment
    RGBColor col{17, 24, 39};
    if (!opts.color_by.empty() && opts.color_by != "black") {
      float ct = 0.0f;
      if (opts.color_by == "velocity") ct = info.speed_m_s / max_v;
      else if (opts.color_by == "plastic_strain") ct = info.mean_plastic_strain / max_ep;
      else if (opts.color_by == "bin") ct = static_cast<float>(info.bin_index) / std::max(1, nb - 1);
      else if (log_m_max > log_m_min) {
        ct = static_cast<float>((std::log10(std::max(1e-12, info.mass_kg)) - log_m_min) /
                                (log_m_max - log_m_min));
      }
      col = sample_colormap(std::clamp(ct, 0.0f, 1.0f), opts.colormap);
    }

    // Compute local min/max x, y, z to rest cleanly at z >= 0 and build 2D silhouette grid
    float min_lz = 1e30f;
    float min_lx = 1e30f, max_lx = -1e30f;
    float min_ly = 1e30f, max_ly = -1e30f;
    for (uint32_t idx : plist) {
      Vec3f d = cloud.points[idx] - info.centroid;
      float lx = dot(d, info.pca_axis_1);  // width along horizontal X
      float ly = dot(d, info.pca_axis_0);  // long axis along vertical Y
      float lz = dot(d, info.pca_axis_2);
      min_lx = std::min(min_lx, lx); max_lx = std::max(max_lx, lx);
      min_ly = std::min(min_ly, ly); max_ly = std::max(max_ly, ly);
      min_lz = std::min(min_lz, lz);
    }

    float mid_lx = 0.5f * (min_lx + max_lx);
    float mid_ly = 0.5f * (min_ly + max_ly);
    info.pca_mid_x = mid_lx;
    info.pca_mid_y = mid_ly;

    float span_x = std::max(dp, max_lx - min_lx + dp);
    float span_y = std::max(dp, max_ly - min_ly + dp);
    float cell = std::max(1.5f * dp, std::max(span_x, span_y) / 44.0f);
    int nx = std::clamp(static_cast<int>(std::ceil(span_x / cell)), 1, 64);
    int ny = std::clamp(static_cast<int>(std::ceil(span_y / cell)), 1, 64);
    float half_w = 0.5f * span_x;
    float half_h = 0.5f * span_y;
    std::vector<uint8_t> occ(static_cast<size_t>(nx) * static_cast<size_t>(ny), 0);

    for (size_t k = 0; k < plist.size(); ++k) {
      uint32_t idx = plist[k];
      Vec3f d = cloud.points[idx] - info.centroid;
      float lx = dot(d, info.pca_axis_1) - mid_lx;
      float ly = dot(d, info.pca_axis_0) - mid_ly;
      float lz = dot(d, info.pca_axis_2) - min_lz;

      Vec3f sp{info.sheet_center.x + lx, info.sheet_center.y + ly, lz};
      res.sheet_cloud.points.push_back(sp);
      res.sheet_colors.push_back(col);

      fa_frag_id.values.push_back(static_cast<float>(info.id));
      fa_frag_mass.values.push_back(static_cast<float>(info.mass_kg));
      fa_bin_id.values.push_back(static_cast<float>(info.bin_index));
      fa_speed.values.push_back(info.speed_m_s);
      fa_ep.values.push_back(f_eps ? f_eps->values[idx] : 0.0f);

      int ix = std::clamp(static_cast<int>((lx + half_w) / span_x * nx), 0, nx - 1);
      int iy = std::clamp(static_cast<int>((ly + half_h) / span_y * ny), 0, ny - 1);
      occ[static_cast<size_t>(iy) * nx + ix] = 1;
    }

    // Merge contiguous horizontal runs in each row into solid silhouette rectangles
    // strictly bounded within [-half_w, +half_w] x [-half_h, +half_h]
    float dx_cell = span_x / static_cast<float>(nx);
    float dy_cell = span_y / static_cast<float>(ny);
    for (int iy = 0; iy < ny; ++iy) {
      int ix = 0;
      while (ix < nx) {
        if (!occ[static_cast<size_t>(iy) * nx + ix]) {
          ++ix;
          continue;
        }
        int jx = ix + 1;
        while (jx < nx && occ[static_cast<size_t>(iy) * nx + jx]) ++jx;
        info.svg_rects.push_back(-half_w + ix * dx_cell);
        info.svg_rects.push_back(-half_h + iy * dy_cell);
        info.svg_rects.push_back(-half_w + jx * dx_cell);
        info.svg_rects.push_back(-half_h + (iy + 1) * dy_cell);
        ix = jx;
      }
    }

    res.fragments.push_back(std::move(info));
  }

  res.sheet_cloud.fields.push_back(std::move(fa_frag_id));
  res.sheet_cloud.fields.push_back(std::move(fa_frag_mass));
  res.sheet_cloud.fields.push_back(std::move(fa_bin_id));
  res.sheet_cloud.fields.push_back(std::move(fa_speed));
  res.sheet_cloud.fields.push_back(std::move(fa_ep));

  if (opts.scale != 1.0f || opts.up_axis != UpAxis::Z) {
    transform_points(res.sheet_cloud.points, opts.scale, opts.up_axis);
  }

  if (opts.verbose) {
    std::cout << "[blastpost] fragments: isolated " << res.fragments.size()
              << " fragments (" << res.fragment_particles << " particles, "
              << res.noise_particles << " noise discarded) in "
              << std::fixed << std::setprecision(2) << total_timer.elapsed_ms() << " ms\n";
  }

  return res;
}

void run_fragments_pipeline(const std::vector<std::string>& raw_inputs,
                            const std::string& output_arg,
                            const std::string& out_dir,
                            const FragmentOptions& opts) {
  if (raw_inputs.empty()) {
    throw std::runtime_error("No input .vtu, .pvd, or directory provided for 'fragments'.");
  }

  // Resolve final frame across inputs
  std::string target_input = raw_inputs.back();
  FragmentResult res = run_fragment_analysis(target_input, opts);

  fs::path base_dir = out_dir.empty()
                          ? (output_arg.empty() ? fs::current_path() : fs::path(output_arg).parent_path())
                          : fs::path(out_dir);
  if (base_dir.empty()) base_dir = fs::current_path();
  fs::create_directories(base_dir);

  std::string prefix = opts.output_prefix.empty() ? "fragments" : opts.output_prefix;
  if (!output_arg.empty()) {
    prefix = fs::path(output_arg).stem().string();
  }

  std::string csv_path = (base_dir / (prefix + ".csv")).string();
  std::string json_path = (base_dir / (prefix + "_summary.json")).string();
  std::string sheet_svg_path = (base_dir / (prefix + "_sheet.svg")).string();
  std::string dist_svg_path = (base_dir / (prefix + "_distribution.svg")).string();

  write_fragments_csv(csv_path, res);
  write_fragments_summary_json(json_path, res);
  write_fragments_sheet_svg(sheet_svg_path, res, opts);
  write_fragments_distribution_svg(dist_svg_path, res);

  std::vector<MeshAttribute> attrs;
  for (const auto& fa : res.sheet_cloud.fields) {
    attrs.push_back(MeshAttribute{fa.name, fa.num_components, fa.values});
  }

  bool wrote_ply = false;
  for (MeshFormat fmt : opts.formats) {
    if (fmt == MeshFormat::Ply) {
      std::string ply_path = (base_dir / (prefix + "_sheet.ply")).string();
      write_point_cloud_ply(ply_path, res.sheet_cloud.points, res.sheet_colors, attrs, opts.ascii);
      wrote_ply = true;
    } else if (fmt == MeshFormat::Vtp) {
      std::string vtp_path = (base_dir / (prefix + "_sheet.vtp")).string();
      write_point_cloud_vtp(vtp_path, res.sheet_cloud, res.sheet_colors, opts.ascii);
    }
  }
  if (!wrote_ply && opts.formats.empty()) {
    std::string ply_path = (base_dir / (prefix + "_sheet.ply")).string();
    write_point_cloud_ply(ply_path, res.sheet_cloud.points, res.sheet_colors, attrs, opts.ascii);
  }

  std::cout << "[blastpost] fragments: " << res.fragments.size() << " fragments isolated, "
            << "total mass = " << std::fixed << std::setprecision(3)
            << (res.total_fragment_mass_kg * 1000.0) << " g, "
            << "N50 = " << (res.n50_mass_kg * 1000.0) << " g -> " << base_dir.string() << "\n";
}

}  // namespace blastpost

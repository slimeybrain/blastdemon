#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>

#include "blastpost/io/mesh_writer.hpp"
#include "blastpost/mesh/marching_cubes.hpp"
#include "blastpost/mesh/mesh_ops.hpp"
#include "compute/spatial_hash.hpp"

#define REQUIRE(cond)                                                               \
  do {                                                                              \
    if (!(cond)) {                                                                  \
      throw std::runtime_error(std::string("Test check failed at ") + __FILE__ +    \
                               ":" + std::to_string(__LINE__) + ": " #cond);        \
    }                                                                               \
  } while (0)

using namespace blastpost;
namespace fs = std::filesystem;

namespace {

SurfaceMesh make_analytic_sphere_mesh(float radius, float h) {
  SparseBrickGrid grid;
  grid.origin = {-radius - 4.0f * h, -radius - 4.0f * h, -radius - 4.0f * h};
  grid.voxel_size = h;
  int n_vox = static_cast<int>(std::ceil((2.0f * radius + 8.0f * h) / h));
  int nb = (n_vox + 7) / 8;

  for (int bz = 0; bz <= nb; ++bz) {
    for (int by = 0; by <= nb; ++by) {
      for (int bx = 0; bx <= nb; ++bx) {
        grid.brick_keys.push_back(pack_coord3(bx, by, bz));
      }
    }
  }
  std::sort(grid.brick_keys.begin(), grid.brick_keys.end());
  const size_t total_b = grid.brick_keys.size();
  grid.neighbors.resize(total_b);
  for (size_t i = 0; i < total_b; ++i) {
    int32_t bx = 0, by = 0, bz = 0;
    unpack_coord3(grid.brick_keys[i], bx, by, bz);
    for (int oct = 0; oct < 8; ++oct) {
      uint64_t nk = pack_coord3(bx + (oct & 1), by + ((oct >> 1) & 1), bz + ((oct >> 2) & 1));
      auto it = std::lower_bound(grid.brick_keys.begin(), grid.brick_keys.end(), nk);
      grid.neighbors[i][oct] =
          (it != grid.brick_keys.end() && *it == nk)
              ? static_cast<int32_t>(it - grid.brick_keys.begin())
              : -1;
    }
  }

  grid.values.assign(total_b * 512, 0.0f);
  for (size_t bi = 0; bi < total_b; ++bi) {
    int32_t bx = 0, by = 0, bz = 0;
    unpack_coord3(grid.brick_keys[bi], bx, by, bz);
    for (int lz = 0; lz < 8; ++lz) {
      for (int ly = 0; ly < 8; ++ly) {
        for (int lx = 0; lx < 8; ++lx) {
          float x = grid.origin.x + static_cast<float>(bx * 8 + lx) * h;
          float y = grid.origin.y + static_cast<float>(by * 8 + ly) * h;
          float z = grid.origin.z + static_cast<float>(bz * 8 + lz) * h;
          float r = std::sqrt(x * x + y * y + z * z);
          grid.values[bi * 512 + static_cast<size_t>(lx + 8 * (ly + 8 * lz))] =
              std::clamp(0.5f + (radius - r) / (2.0f * h), 0.0f, 1.0f);
        }
      }
    }
  }
  return extract_marching_cubes_cpu(grid, 0.5f);
}

}  // namespace

int main() {
  const float R = 1.0f;
  SurfaceMesh sphere = make_analytic_sphere_mesh(R, 0.1f);
  REQUIRE(!sphere.empty());

  const double exact_vol = (4.0 / 3.0) * 3.14159265358979323846 * R * R * R;
  double v0 = compute_signed_volume(sphere);
  REQUIRE(v0 > 0.0);  // Outward CCW winding check!
  REQUIRE(std::fabs(v0 - exact_vol) / exact_vol < 0.02);

  // Attach synthetic attribute + bake colors
  MeshAttribute attr;
  attr.name = "Pressure";
  attr.num_components = 1;
  attr.values.resize(sphere.num_vertices());
  for (size_t i = 0; i < sphere.num_vertices(); ++i) {
    attr.values[i] = sphere.vertices[i].z * 100.0f + 500.0f;
  }
  sphere.attributes.push_back(attr);
  REQUIRE(bake_vertex_colors(sphere, "Pressure", "turbo"));
  REQUIRE(sphere.colors.size() == sphere.num_vertices());

  // Taubin smoothing preserves volume within 1.5%
  taubin_smooth(sphere, 5);
  double v_smooth = compute_signed_volume(sphere);
  REQUIRE(std::fabs(v_smooth - v0) / v0 < 0.015);

  // Add a tiny 1-triangle noise island and verify filter_small_components removes it
  SurfaceMesh with_noise = sphere;
  uint32_t base_v = static_cast<uint32_t>(with_noise.vertices.size());
  with_noise.vertices.push_back({10.0f, 0.0f, 0.0f});
  with_noise.vertices.push_back({10.1f, 0.0f, 0.0f});
  with_noise.vertices.push_back({10.0f, 0.1f, 0.0f});
  with_noise.colors.resize(with_noise.vertices.size());
  with_noise.attributes[0].values.resize(with_noise.vertices.size(), 0.0f);
  with_noise.indices.push_back(base_v);
  with_noise.indices.push_back(base_v + 1);
  with_noise.indices.push_back(base_v + 2);
  filter_small_components(with_noise, 10);
  REQUIRE(with_noise.num_triangles() == sphere.num_triangles());

  // QEM Decimation to 35% triangles preserves enclosed volume & attribute count
  size_t orig_tris = sphere.num_triangles();
  size_t target = orig_tris * 35 / 100;
  decimate_mesh_qem(sphere, target);
  REQUIRE(sphere.num_triangles() <= target + 2);
  REQUIRE(sphere.attributes[0].values.size() == sphere.num_vertices());
  double v_dec = compute_signed_volume(sphere);
  REQUIRE(std::fabs(v_dec - exact_vol) / exact_vol < 0.04);

  // Binary PLY writer test
  std::string ply_path = (fs::temp_directory_path() / "bp_test_sphere.ply").string();
  write_mesh(ply_path, sphere, MeshFormat::Ply, false);
  REQUIRE(fs::exists(ply_path));
  REQUIRE(fs::file_size(ply_path) > 200);
  fs::remove(ply_path);

  std::cout << "test_mesh_ops PASSED (vol0=" << v0 << ", vol_smooth=" << v_smooth
            << ", vol_dec=" << v_dec << ")\n";
  return 0;
}

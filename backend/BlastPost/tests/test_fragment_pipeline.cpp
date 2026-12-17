#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "blastpost/io/fragment_writer.hpp"
#include "blastpost/pipeline/fragment_pipeline.hpp"

#define REQUIRE(cond)                                                               \
  do {                                                                              \
    if (!(cond)) {                                                                  \
      throw std::runtime_error(std::string("Test check failed at ") + __FILE__ +    \
                               ":" + std::to_string(__LINE__) + ": " #cond);        \
    }                                                                               \
  } while (0)

namespace fs = std::filesystem;
using namespace blastpost;

namespace {

struct TestParticle {
  float x, y, z;
  float vx, vy, vz;
  float damage;
  int obj_id;
};

void write_test_vtu(const std::string& path, const std::vector<TestParticle>& pts) {
  std::ofstream ofs(path);
  ofs << "<?xml version=\"1.0\"?>\n"
      << "<VTKFile type=\"UnstructuredGrid\" version=\"0.1\" byte_order=\"LittleEndian\">\n"
      << "  <UnstructuredGrid>\n"
      << "    <Piece NumberOfPoints=\"" << pts.size() << "\" NumberOfCells=\"0\">\n"
      << "      <Points>\n"
      << "        <DataArray type=\"Float32\" Name=\"Points\" NumberOfComponents=\"3\" format=\"ascii\">\n";
  for (const auto& p : pts) ofs << p.x << " " << p.y << " " << p.z << "\n";
  ofs << "        </DataArray>\n"
      << "      </Points>\n"
      << "      <PointData>\n"
      << "        <DataArray type=\"Float32\" Name=\"Velocity\" NumberOfComponents=\"3\" format=\"ascii\">\n";
  for (const auto& p : pts) ofs << p.vx << " " << p.vy << " " << p.vz << "\n";
  ofs << "        </DataArray>\n"
      << "        <DataArray type=\"Float32\" Name=\"Damage\" NumberOfComponents=\"1\" format=\"ascii\">\n";
  for (const auto& p : pts) ofs << p.damage << "\n";
  ofs << "        </DataArray>\n"
      << "        <DataArray type=\"UInt8\" Name=\"ObjectID\" NumberOfComponents=\"1\" format=\"ascii\">\n";
  for (const auto& p : pts) ofs << p.obj_id << "\n";
  ofs << "        </DataArray>\n"
      << "      </PointData>\n"
      << "      <Cells>\n"
      << "        <DataArray type=\"Int32\" Name=\"connectivity\" format=\"ascii\"></DataArray>\n"
      << "        <DataArray type=\"Int32\" Name=\"offsets\" format=\"ascii\"></DataArray>\n"
      << "        <DataArray type=\"UInt8\" Name=\"types\" format=\"ascii\"></DataArray>\n"
      << "      </Cells>\n"
      << "    </Piece>\n"
      << "  </UnstructuredGrid>\n"
      << "</VTKFile>\n";
}

void test_fragment_isolation_and_outputs() {
  std::vector<TestParticle> pts;
  const float dp = 0.001f;  // 1 mm spacing

  // Fragment 1 (ObjectID=2, large tilted plate: 6x4x2 = 48 particles)
  // Tilted 45 deg in XZ to verify PCA flattening
  const float c = std::cos(0.785398f);
  const float s = std::sin(0.785398f);
  for (int ix = 0; ix < 6; ++ix) {
    for (int iy = 0; iy < 4; ++iy) {
      for (int iz = 0; iz < 2; ++iz) {
        float lx = ix * dp;
        float ly = iy * dp;
        float lz = iz * dp;
        pts.push_back({lx * c - lz * s, ly, lx * s + lz * c, 120.0f, 0.0f, 0.0f, 0.2f, 2});
      }
    }
  }

  // Damaged bridge (Damage = 1.0) between Fragment 1 and Fragment 2 -> must be removed!
  for (int ix = 6; ix < 10; ++ix) {
    float lx = ix * dp;
    pts.push_back({lx * c, 0.0f, lx * s, 100.0f, 0.0f, 0.0f, 1.0f, 2});
  }

  // Fragment 2 (ObjectID=2, medium block: 3x3x2 = 18 particles)
  for (int ix = 10; ix < 13; ++ix) {
    for (int iy = 0; iy < 3; ++iy) {
      for (int iz = 0; iz < 2; ++iz) {
        pts.push_back({ix * dp + 0.02f, iy * dp, iz * dp, 200.0f, 10.0f, 0.0f, 0.5f, 2});
      }
    }
  }

  // Fragment 3 (ObjectID=2, small block: 2x2x2 = 8 particles)
  for (int ix = 0; ix < 2; ++ix) {
    for (int iy = 0; iy < 2; ++iy) {
      for (int iz = 0; iz < 2; ++iz) {
        pts.push_back({ix * dp + 0.08f, iy * dp + 0.05f, iz * dp, 300.0f, 0.0f, 0.0f, 0.1f, 2});
      }
    }
  }

  // Noise cluster (ObjectID=2, only 2 particles -> below min_particles=4)
  pts.push_back({0.20f, 0.20f, 0.20f, 50.0f, 0.0f, 0.0f, 0.0f, 2});
  pts.push_back({0.20f + dp, 0.20f, 0.20f, 50.0f, 0.0f, 0.0f, 0.0f, 2});

  // Other ObjectID=1 particles (e.g. explosive charge -> must be excluded by --object-id 2)
  for (int i = 0; i < 12; ++i) {
    pts.push_back({0.50f + i * dp, 0.0f, 0.0f, 1000.0f, 0.0f, 0.0f, 0.0f, 1});
  }

  fs::path tmp_dir = fs::temp_directory_path() / "bp_test_fragments";
  fs::create_directories(tmp_dir);
  std::string vtu_path = (tmp_dir / "test_frame_0001.vtu").string();
  write_test_vtu(vtu_path, pts);

  FragmentOptions opts;
  opts.object_ids = {2};
  opts.max_damage = 0.99f;
  opts.particle_spacing = dp;
  opts.link_scale = 1.6f;
  opts.min_particles = 4;
  opts.density = 7850.0f;
  opts.bins = 3;
  opts.bin_scale = FragmentBinScale::Linear;
  opts.formats = {MeshFormat::Ply, MeshFormat::Vtp};

  FragmentResult res = run_fragment_analysis(vtu_path, opts);

  REQUIRE(res.total_input_particles == pts.size());
  REQUIRE(res.failed_particles == 4);
  REQUIRE(res.filtered_particles == 48 + 18 + 8 + 2);
  REQUIRE(res.fragments.size() == 3);
  REQUIRE(res.noise_particles == 2);
  REQUIRE(std::fabs(res.total_target_mass_kg - (res.total_fragment_mass_kg + res.unaccounted_mass_kg)) < 1e-12);
  REQUIRE(res.fragments[0].particle_count == 48);
  REQUIRE(res.fragments[1].particle_count == 18);
  REQUIRE(res.fragments[2].particle_count == 8);

  // Verify PCA flattening: thickness (pca_extents.z) of Fragment 1 should be ~2*dp (0.002 m)
  REQUIRE(res.fragments[0].pca_extents.x > res.fragments[0].pca_extents.y);
  REQUIRE(res.fragments[0].pca_extents.y > res.fragments[0].pca_extents.z);
  REQUIRE(std::fabs(res.fragments[0].pca_extents.z - 2.0f * dp) < 0.0005f);

  // Verify flat sheet points rest at z >= 0 and no two fragments overlap
  for (const auto& sp : res.sheet_cloud.points) {
    REQUIRE(sp.z >= -1e-6f);
  }
  for (size_t i = 0; i < res.fragments.size(); ++i) {
    const auto& a = res.fragments[i];
    float aw = a.pca_extents.y, ah = a.pca_extents.x;
    for (size_t j = i + 1; j < res.fragments.size(); ++j) {
      const auto& b = res.fragments[j];
      float bw = b.pca_extents.y, bh = b.pca_extents.x;
      bool sep_x = std::fabs(a.sheet_center.x - b.sheet_center.x) >= 0.5f * (aw + bw) - 1e-6f;
      bool sep_y = std::fabs(a.sheet_center.y - b.sheet_center.y) >= 0.5f * (ah + bh) - 1e-6f;
      REQUIRE(sep_x || sep_y);
    }
  }

  // Verify writers
  run_fragments_pipeline({vtu_path}, "", tmp_dir.string(), opts);
  REQUIRE(fs::exists(tmp_dir / "fragments.csv"));
  REQUIRE(fs::exists(tmp_dir / "fragments_summary.json"));
  REQUIRE(fs::exists(tmp_dir / "fragments_sheet.svg"));
  REQUIRE(fs::exists(tmp_dir / "fragments_distribution.svg"));
  REQUIRE(fs::exists(tmp_dir / "fragments_sheet.ply"));
  REQUIRE(fs::exists(tmp_dir / "fragments_sheet.vtp"));
  REQUIRE(fs::file_size(tmp_dir / "fragments_sheet.svg") > 500);
  REQUIRE(fs::file_size(tmp_dir / "fragments_distribution.svg") > 500);

  fs::remove_all(tmp_dir);
}

}  // namespace

int main() {
  try {
    test_fragment_isolation_and_outputs();
    std::cout << "[test_fragment_pipeline] ALL PASSED\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "[test_fragment_pipeline] FAILED: " << e.what() << "\n";
    return 1;
  }
}

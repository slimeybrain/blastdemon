#include <zlib.h>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>

#include "blastpost/io/vtu_reader.hpp"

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

void test_ascii_vtu() {
  std::string path = (fs::temp_directory_path() / "bp_test_ascii.vtu").string();
  {
    std::ofstream ofs(path);
    ofs << R"(<?xml version="1.0"?>
<VTKFile type="UnstructuredGrid" version="0.1" byte_order="LittleEndian">
  <UnstructuredGrid>
    <Piece NumberOfPoints="3" NumberOfCells="0">
      <Points>
        <DataArray type="Float32" Name="Points" NumberOfComponents="3" format="ascii">
          1.0 2.0 3.0
          4.0 5.0 6.0
          -1.5 0.25 9.0
        </DataArray>
      </Points>
      <PointData>
        <DataArray type="Float32" Name="Pressure" NumberOfComponents="1" format="ascii">
          100.5 200.25 300.75
        </DataArray>
        <DataArray type="UInt8" Name="Material_ID" NumberOfComponents="1" format="ascii">
          0 1 1
        </DataArray>
      </PointData>
      <Cells/>
    </Piece>
  </UnstructuredGrid>
</VTKFile>
)";
  }

  auto meta = inspect_vtu(path);
  REQUIRE(meta.num_points == 3);
  REQUIRE(meta.point_data_arrays.size() == 2);

  auto cloud = read_vtu_points(path, {"Material_ID"});
  REQUIRE(cloud.size() == 3);
  REQUIRE(std::fabs(cloud.points[2].x - (-1.5f)) < 1e-6f);
  REQUIRE(cloud.fields.size() == 1);
  REQUIRE(cloud.fields[0].name == "Material_ID");
  REQUIRE(std::fabs(cloud.fields[0].values[0] - 0.0f) < 1e-6f);
  REQUIRE(std::fabs(cloud.fields[0].values[2] - 1.0f) < 1e-6f);

  fs::remove(path);
}

void test_zlib_raw_appended_vtu() {
  std::string path = (fs::temp_directory_path() / "bp_test_zlib.vtu").string();

  const size_t N = 256;
  std::vector<float> pts(N * 3);
  std::vector<float> stress(N);
  std::vector<uint8_t> mat_id(N);
  for (size_t i = 0; i < N; ++i) {
    pts[3 * i + 0] = static_cast<float>(i) * 0.1f;
    pts[3 * i + 1] = -static_cast<float>(i) * 0.2f;
    pts[3 * i + 2] = static_cast<float>(i % 7);
    stress[i] = static_cast<float>(i) * 1e6f;
    mat_id[i] = static_cast<uint8_t>(i % 3);
  }

  auto make_zlib_block = [](const void* src, size_t bytes) {
    uLongf cbound = compressBound(static_cast<uLong>(bytes));
    std::vector<uint8_t> comp(cbound);
    int rc = compress2(comp.data(), &cbound,
                       reinterpret_cast<const Bytef*>(src),
                       static_cast<uLong>(bytes), 6);
    REQUIRE(rc == Z_OK);
    comp.resize(cbound);

    // UInt32 header: [num_blocks=1, block_size=bytes, last_size=bytes, csize]
    uint32_t hdr[4] = {1U, static_cast<uint32_t>(bytes),
                       static_cast<uint32_t>(bytes),
                       static_cast<uint32_t>(cbound)};
    std::vector<uint8_t> out(16 + cbound);
    std::memcpy(out.data(), hdr, 16);
    std::memcpy(out.data() + 16, comp.data(), cbound);
    return out;
  };

  auto b_pts = make_zlib_block(pts.data(), pts.size() * sizeof(float));
  auto b_stress = make_zlib_block(stress.data(), stress.size() * sizeof(float));
  auto b_mat = make_zlib_block(mat_id.data(), mat_id.size());

  uint64_t off_pts = 0;
  uint64_t off_stress = b_pts.size();
  uint64_t off_mat = off_stress + b_stress.size();

  {
    std::ofstream ofs(path, std::ios::binary);
    ofs << "<?xml version=\"1.0\"?>\n"
        << "<VTKFile type=\"UnstructuredGrid\" version=\"0.1\" byte_order=\"LittleEndian\" header_type=\"UInt32\" compressor=\"vtkZLibDataCompressor\">\n"
        << "  <UnstructuredGrid>\n"
        << "    <Piece NumberOfPoints=\"" << N << "\" NumberOfCells=\"0\">\n"
        << "      <Points>\n"
        << "        <DataArray type=\"Float32\" Name=\"Points\" NumberOfComponents=\"3\" format=\"appended\" offset=\"" << off_pts << "\"/>\n"
        << "      </Points>\n"
        << "      <PointData>\n"
        << "        <DataArray type=\"Float32\" Name=\"von_Mises_Stress\" NumberOfComponents=\"1\" format=\"appended\" offset=\"" << off_stress << "\"/>\n"
        << "        <DataArray type=\"UInt8\" Name=\"Material_ID\" NumberOfComponents=\"1\" format=\"appended\" offset=\"" << off_mat << "\"/>\n"
        << "      </PointData>\n"
        << "    </Piece>\n"
        << "  </UnstructuredGrid>\n"
        << "  <AppendedData encoding=\"raw\">\n_";
    ofs.write(reinterpret_cast<const char*>(b_pts.data()), static_cast<std::streamsize>(b_pts.size()));
    ofs.write(reinterpret_cast<const char*>(b_stress.data()), static_cast<std::streamsize>(b_stress.size()));
    ofs.write(reinterpret_cast<const char*>(b_mat.data()), static_cast<std::streamsize>(b_mat.size()));
    ofs << "\n  </AppendedData>\n</VTKFile>\n";
  }

  auto cloud = read_vtu_points(path, {"all"});
  REQUIRE(cloud.size() == N);
  for (size_t i = 0; i < N; ++i) {
    REQUIRE(std::fabs(cloud.points[i].x - pts[3 * i + 0]) < 1e-6f);
    REQUIRE(std::fabs(cloud.points[i].y - pts[3 * i + 1]) < 1e-6f);
    REQUIRE(std::fabs(cloud.points[i].z - pts[3 * i + 2]) < 1e-6f);
  }
  const auto* s_arr = cloud.find_field("von_Mises_Stress");
  const auto* m_arr = cloud.find_field("Material_ID");
  REQUIRE(s_arr && m_arr);
  REQUIRE(std::fabs(s_arr->values[100] - 100.0f * 1e6f) < 1.0f);
  REQUIRE(std::fabs(m_arr->values[7] - static_cast<float>(7 % 3)) < 1e-6f);

  fs::remove(path);
}

}  // namespace

int main() {
  test_ascii_vtu();
  test_zlib_raw_appended_vtu();
  std::cout << "test_vtu_reader PASSED\n";
  return 0;
}

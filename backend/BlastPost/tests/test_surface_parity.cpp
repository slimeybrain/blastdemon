#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

#include "blastpost/core/backend.hpp"
#include "blastpost/mesh/mesh_ops.hpp"
#include "blastpost/pipeline/surface_pipeline.hpp"

#define REQUIRE(cond)                                                               \
  do {                                                                              \
    if (!(cond)) {                                                                  \
      throw std::runtime_error(std::string("Test check failed at ") + __FILE__ +    \
                               ":" + std::to_string(__LINE__) + ": " #cond);        \
    }                                                                               \
  } while (0)

using namespace blastpost;

namespace {

PointCloud make_sparse_multimat_cloud(float dp) {
  PointCloud cloud;
  FieldArray mat_id{"Material_ID", 1, ScalarType::UInt8, {}};
  FieldArray pdens{"Particle_Density", 1, ScalarType::UInt8, {}};
  FieldArray press{"Pressure", 1, ScalarType::Float32, {}};

  const float R_sphere = 0.5f;
  int n_steps = static_cast<int>(std::ceil(R_sphere / dp));
  for (int iz = -n_steps; iz <= n_steps; ++iz) {
    for (int iy = -n_steps; iy <= n_steps; ++iy) {
      for (int ix = -n_steps; ix <= n_steps; ++ix) {
        Vec3f p{(ix + 0.5f) * dp, (iy + 0.5f) * dp, (iz + 0.5f) * dp};
        if (length(p) <= R_sphere) {
          cloud.points.push_back(p);
          mat_id.values.push_back(0.0f);
          pdens.values.push_back(23.0f);
          press.values.push_back(1000.0f + 500.0f * p.x);
        }
      }
    }
  }

  for (int k = 0; k < 20; ++k) {
    cloud.points.push_back({-2.0f, 0.01f * k, 0.0f});
    mat_id.values.push_back(0.0f);
    pdens.values.push_back(1.0f);
    press.values.push_back(0.0f);
  }

  int b_steps = static_cast<int>(std::round(0.4f / dp));
  for (int iz = -b_steps; iz < b_steps; ++iz) {
    for (int iy = -b_steps; iy < b_steps; ++iy) {
      for (int ix = -b_steps; ix < b_steps; ++ix) {
        Vec3f p{100.0f + (ix + 0.5f) * dp, (iy + 0.5f) * dp, (iz + 0.5f) * dp};
        cloud.points.push_back(p);
        mat_id.values.push_back(1.0f);
        pdens.values.push_back(23.0f);
        press.values.push_back(2500.0f);
      }
    }
  }

  cloud.fields.push_back(std::move(mat_id));
  cloud.fields.push_back(std::move(pdens));
  cloud.fields.push_back(std::move(press));
  return cloud;
}

}  // namespace

int main() {
  const float dp = 0.05f;
  PointCloud cloud = make_sparse_multimat_cloud(dp);

  SurfaceOptions opts;
  opts.voxel_size = dp;
  opts.particle_spacing = dp;
  opts.min_density = 3.0f;
  opts.fields = {"Pressure"};
  opts.smooth_iters = 2;
  opts.decimate_ratio = 1.0f;
  opts.clip_planes.push_back(ClipPlane{{0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 1.0f}});
  opts.clip_mode = ClipMode::Capped;

  opts.backend = Backend::Cpu;
  float cpu_dp = dp, cpu_h = dp;
  auto cpu_res = reconstruct_point_cloud_surfaces(cloud, opts, cpu_dp, cpu_h);
  REQUIRE(cpu_res.size() == 2);
  REQUIRE(cpu_res[0].group_id == 0 && cpu_res[1].group_id == 1);

  REQUIRE(cpu_res[0].stats.active_bricks < 500);
  REQUIRE(cpu_res[1].stats.active_bricks < 500);

  for (const auto& v : cpu_res[0].mesh.vertices) {
    REQUIRE(v.x > -0.7f);
    REQUIRE(v.z >= -1e-4f);
  }

  double v_half_sphere_cpu = compute_signed_volume(cpu_res[0].mesh);
  double v_half_box_cpu = compute_signed_volume(cpu_res[1].mesh);
  REQUIRE(std::fabs(v_half_sphere_cpu - 0.2618) / 0.2618 < 0.05);
  REQUIRE(std::fabs(v_half_box_cpu - 0.2560) / 0.2560 < 0.05);

  DeviceInfo dev = query_device_info();
  if (dev.cuda_available) {
    for (ReconMethod m : {ReconMethod::Isotropic, ReconMethod::Anisotropic}) {
      opts.method = m;
      opts.backend = Backend::Cpu;
      float d1 = dp, h1 = dp;
      auto r_cpu = reconstruct_point_cloud_surfaces(cloud, opts, d1, h1);

      opts.backend = Backend::Cuda;
      float d2 = dp, h2 = dp;
      auto r_gpu = reconstruct_point_cloud_surfaces(cloud, opts, d2, h2);

      REQUIRE(r_cpu.size() == r_gpu.size());
      for (size_t g = 0; g < r_cpu.size(); ++g) {
        REQUIRE(r_gpu[g].stats.used_cuda);
        double vc = compute_signed_volume(r_cpu[g].mesh);
        double vg = compute_signed_volume(r_gpu[g].mesh);
        double rel_diff = std::fabs(vc - vg) / std::max(1e-9, std::fabs(vc));
        std::cout << "Method=" << (m == ReconMethod::Isotropic ? "iso" : "aniso")
                  << " group=" << g << " cpu_tris=" << r_cpu[g].mesh.num_triangles()
                  << " gpu_tris=" << r_gpu[g].mesh.num_triangles()
                  << " rel_vol_diff=" << rel_diff << "\n";
        REQUIRE(rel_diff < 1e-3);
      }
    }
  }

  std::cout << "test_surface_parity PASSED\n";
  return 0;
}

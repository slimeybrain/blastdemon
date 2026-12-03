#pragma once

#include <cmath>
#include <cstdint>

#ifdef __CUDACC__
#define BP_HOST_DEVICE __host__ __device__
#else
#define BP_HOST_DEVICE
#endif

namespace blastpost {

// Packs signed 21-bit integer coordinates [-1048576, 1048575] into a sortable 64-bit key.
// For 8x8x8 bricks, this spans +/- 8.38 million voxels per axis with zero dense allocation.
BP_HOST_DEVICE inline uint64_t pack_coord3(int32_t x, int32_t y, int32_t z) {
  constexpr int32_t BIAS = 1 << 20;
  uint64_t ux = static_cast<uint64_t>(x + BIAS) & 0x1FFFFFULL;
  uint64_t uy = static_cast<uint64_t>(y + BIAS) & 0x1FFFFFULL;
  uint64_t uz = static_cast<uint64_t>(z + BIAS) & 0x1FFFFFULL;
  return (uz << 42) | (uy << 21) | ux;
}

BP_HOST_DEVICE inline void unpack_coord3(uint64_t key, int32_t& x, int32_t& y, int32_t& z) {
  constexpr int32_t BIAS = 1 << 20;
  x = static_cast<int32_t>(key & 0x1FFFFFULL) - BIAS;
  y = static_cast<int32_t>((key >> 21) & 0x1FFFFFULL) - BIAS;
  z = static_cast<int32_t>((key >> 42) & 0x1FFFFFULL) - BIAS;
}

// Packs a global grid edge (voxel ix, iy, iz + axis 0,1,2) into a unique 64-bit edge ID.
// Uses 20 bits signed per axis (+/- 524,288 voxels per axis around shifted origin) + 2 bits axis.
BP_HOST_DEVICE inline uint64_t pack_edge_id(int32_t ix, int32_t iy, int32_t iz, int axis) {
  constexpr int32_t BIAS = 1 << 19;
  uint64_t ux = static_cast<uint64_t>(ix + BIAS) & 0xFFFFFULL;
  uint64_t uy = static_cast<uint64_t>(iy + BIAS) & 0xFFFFFULL;
  uint64_t uz = static_cast<uint64_t>(iz + BIAS) & 0xFFFFFULL;
  return (static_cast<uint64_t>(axis & 3) << 60) | (uz << 40) | (uy << 20) | ux;
}

// Normalized 3D Wendland-C2 kernel with unit integral over R^3:
// W(r, R) = (21 / (2 * pi * R^3)) * (1 - q)^4 * (4*q + 1) for q = r/R in [0, 1].
BP_HOST_DEVICE inline float wendland_c2_unit(float q, float inv_R3) {
  if (q >= 1.0f) return 0.0f;
  float omq = 1.0f - q;
  float omq2 = omq * omq;
  constexpr float NORM_3D = 21.0f / (2.0f * 3.14159265358979323846f);  // 3.3422538f
  return (NORM_3D * inv_R3) * (omq2 * omq2) * (4.0f * q + 1.0f);
}

// Compact symmetric 3x3 matrix for anisotropic G_i = U * diag(inv_a) * U^T
struct SymMat3 {
  float m00 = 1.0f, m01 = 0.0f, m02 = 0.0f;
  float m11 = 1.0f, m12 = 0.0f, m22 = 1.0f;
  float det = 1.0f;

  BP_HOST_DEVICE inline float transform_norm(float dx, float dy, float dz) const {
    float ux = m00 * dx + m01 * dy + m02 * dz;
    float uy = m01 * dx + m11 * dy + m12 * dz;
    float uz = m02 * dx + m12 * dy + m22 * dz;
    return sqrtf(ux * ux + uy * uy + uz * uz);
  }
};

// Closed-form / Jacobi 3x3 symmetric eigensolver to build volume-preserving Yu-Turk matrix G_i.
// Input: covariance C (c00, c01, c02, c11, c12, c22), base radius R, max stretch ratio kr.
BP_HOST_DEVICE inline SymMat3 compute_anisotropic_metric(
    float c00, float c01, float c02, float c11, float c12, float c22,
    float R, float kr) {
  float inv_R = 1.0f / R;
  SymMat3 iso{inv_R, 0.0f, 0.0f, inv_R, 0.0f, inv_R, inv_R * inv_R * inv_R};

  // Branchless scalar-register cyclic Jacobi diagonalization (avoids local-memory stack spills
  // and sm_120 intra-warp continue reconvergence stalls on axis-aligned lattices!)
  float a00 = c00, a01 = c01, a02 = c02, a11 = c11, a12 = c12, a22 = c22;
  float v00 = 1.0f, v01 = 0.0f, v02 = 0.0f;
  float v10 = 0.0f, v11 = 1.0f, v12 = 0.0f;
  float v20 = 0.0f, v21 = 0.0f, v22 = 1.0f;

  auto jacobi_step = [](float& app, float& aqq, float& apq, float& apr, float& aqr,
                        float& vp0, float& vq0, float& vp1, float& vq1, float& vp2, float& vq2) {
    bool active = (fabsf(apq) > 1e-24f);
    float safe_apq = active ? apq : 1.0f;
    float tau = (aqq - app) / (2.0f * safe_apq);
    float t = 0.0f;
    if (active) {
      float root = sqrtf(1.0f + tau * tau);
      t = (tau >= 0.0f) ? (1.0f / (tau + root)) : (-1.0f / (-tau + root));
    }
    float c = 1.0f / sqrtf(1.0f + t * t);
    float s = t * c;

    app -= t * (active ? apq : 0.0f);
    aqq += t * (active ? apq : 0.0f);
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

  for (int iter = 0; iter < 6; ++iter) {
    jacobi_step(a00, a11, a01, a02, a12, v00, v01, v10, v11, v20, v21);
    jacobi_step(a00, a22, a02, a01, a12, v00, v02, v10, v12, v20, v22);
    jacobi_step(a11, a22, a12, a01, a02, v01, v02, v11, v12, v21, v22);
  }

  float e0 = fmaxf(a00, 0.0f);
  float e1 = fmaxf(a11, 0.0f);
  float e2 = fmaxf(a22, 0.0f);
  float s0 = sqrtf(e0), s1 = sqrtf(e1), s2 = sqrtf(e2);
  float smax = fmaxf(s0, fmaxf(s1, s2));
  if (smax < 1e-12f) return iso;

  float floor_s = smax / fmaxf(kr, 1.0f);
  s0 = fmaxf(s0, floor_s);
  s1 = fmaxf(s1, floor_s);
  s2 = fmaxf(s2, floor_s);

  // Preserve volume: geometric mean g_mean = cbrt(s0 * s1 * s2)
  float g_mean = cbrtf(s0 * s1 * s2);
  if (g_mean < 1e-12f) return iso;

  // Semi-axes clamped to [0.5 * R, 1.45 * R] so max support stays strictly inside 1.5 * R stencil
  auto clamp_axis = [&](float s) {
    float ratio = fminf(fmaxf(s / g_mean, 0.5f), 1.45f);
    return R * ratio;
  };
  float a0 = clamp_axis(s0);
  float a1 = clamp_axis(s1);
  float a2 = clamp_axis(s2);
  // Re-normalize product so det(G) == 1/R^3 (exact volume conservation)
  float vol_corr = R / cbrtf(a0 * a1 * a2);
  a0 *= vol_corr;
  a1 *= vol_corr;
  a2 *= vol_corr;

  float ia0 = 1.0f / a0, ia1 = 1.0f / a1, ia2 = 1.0f / a2;
  SymMat3 G;
  G.m00 = v00 * v00 * ia0 + v01 * v01 * ia1 + v02 * v02 * ia2;
  G.m01 = v00 * v10 * ia0 + v01 * v11 * ia1 + v02 * v12 * ia2;
  G.m02 = v00 * v20 * ia0 + v01 * v21 * ia1 + v02 * v22 * ia2;
  G.m11 = v10 * v10 * ia0 + v11 * v11 * ia1 + v12 * v12 * ia2;
  G.m12 = v10 * v20 * ia0 + v11 * v21 * ia1 + v12 * v22 * ia2;
  G.m22 = v20 * v20 * ia0 + v21 * v21 * ia1 + v22 * v22 * ia2;
  G.det = ia0 * ia1 * ia2;
  return G;
}

struct DeviceClipPlane {
  float px, py, pz;
  float nx, ny, nz;
};

struct DeviceClipBox {
  float xmin, ymin, zmin;
  float xmax, ymax, zmax;
};

// Evaluates signed distance to kept region (> 0 kept, == 0 on clip boundary, < 0 clipped away).
BP_HOST_DEVICE inline float eval_clip_sdf(
    float x, float y, float z,
    const DeviceClipPlane* planes, int num_planes, bool union_planes,
    bool has_keep_box, DeviceClipBox keep_box,
    const DeviceClipBox* excl_boxes, int num_excl_boxes) {
  float sdf = 1e30f;

  if (num_planes > 0) {
    float plane_sdf = union_planes ? -1e30f : 1e30f;
    for (int i = 0; i < num_planes; ++i) {
      float d = (x - planes[i].px) * planes[i].nx +
                (y - planes[i].py) * planes[i].ny +
                (z - planes[i].pz) * planes[i].nz;
      plane_sdf = union_planes ? fmaxf(plane_sdf, d) : fminf(plane_sdf, d);
    }
    sdf = fminf(sdf, plane_sdf);
  }

  if (has_keep_box) {
    float dx = fminf(x - keep_box.xmin, keep_box.xmax - x);
    float dy = fminf(y - keep_box.ymin, keep_box.ymax - y);
    float dz = fminf(z - keep_box.zmin, keep_box.zmax - z);
    sdf = fminf(sdf, fminf(dx, fminf(dy, dz)));
  }

  for (int i = 0; i < num_excl_boxes; ++i) {
    // Outside excluded box => positive; inside => negative
    float dx = fmaxf(excl_boxes[i].xmin - x, x - excl_boxes[i].xmax);
    float dy = fmaxf(excl_boxes[i].ymin - y, y - excl_boxes[i].ymax);
    float dz = fmaxf(excl_boxes[i].zmin - z, z - excl_boxes[i].zmax);
    float d_out = fmaxf(dx, fmaxf(dy, dz));
    sdf = fminf(sdf, d_out);
  }

  return sdf;
}

}  // namespace blastpost

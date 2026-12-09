#ifndef MPM_TLMPM_MATH_HPP
#define MPM_TLMPM_MATH_HPP

#include "mpm_solver_3d.hpp"
#include <cmath>

namespace Blast {

// Returns true if the material is a continuum solid eligible for Total Lagrangian MPM (TLMPM).
// Fluids, detonation products, and granular soils undergo arbitrary flow and always remain ULMPM.
HD_MPM_FUNC inline bool tlmpm_is_solid_material(const MaterialTable3D& mat) {
    const auto m = mat.material_model;
    if (m == MPMMaterialModel::TaitWater ||
        m == MPMMaterialModel::JWLProgrammedBurn ||
        m == MPMMaterialModel::CRESTReactiveBurn ||
        m == MPMMaterialModel::LeeTarverIgnitionGrowth ||
        m == MPMMaterialModel::DruckerPragerSoil) {
        return false;
    }
    return true;
}

// Resolves per-material tri-state mpm_formulation (-1 = inherit, 0 = ULMPM, 1 = TLMPM)
// against the domain default formulation. Non-solid materials always return false.
HD_MPM_FUNC inline bool tlmpm_material_enabled(const MaterialTable3D& mat, MPMFormulation global_form) {
    if (!tlmpm_is_solid_material(mat)) return false;
    if (mat.mpm_formulation >= 0) {
        return mat.mpm_formulation == static_cast<int>(MPMFormulation::TotalLagrangian);
    }
    return global_form == MPMFormulation::TotalLagrangian;
}

// Determinant of row-major 3x3 matrix F
HD_MPM_FUNC inline float tlmpm_det3x3(const float F[9]) {
    return F[0] * (F[4] * F[8] - F[5] * F[7])
         - F[1] * (F[3] * F[8] - F[5] * F[6])
         + F[2] * (F[3] * F[7] - F[4] * F[6]);
}

// Cofactor matrix cof(F) = J * F^(-T) (row-major 3x3).
// Exact with zero division by J, avoiding singularity as J -> 0.
HD_MPM_FUNC inline void tlmpm_cofactor3x3(const float F[9], float cof[9]) {
    cof[0] =  (F[4] * F[8] - F[5] * F[7]);
    cof[1] = -(F[3] * F[8] - F[5] * F[6]);
    cof[2] =  (F[3] * F[7] - F[4] * F[6]);

    cof[3] = -(F[1] * F[8] - F[2] * F[7]);
    cof[4] =  (F[0] * F[8] - F[2] * F[6]);
    cof[5] = -(F[0] * F[7] - F[1] * F[6]);

    cof[6] =  (F[1] * F[5] - F[2] * F[4]);
    cof[7] = -(F[0] * F[5] - F[2] * F[3]);
    cof[8] =  (F[0] * F[4] - F[1] * F[3]);
}

// Inverse of row-major 3x3 matrix F. Returns det(F).
// If |det| <= 1e-12, writes identity and returns det.
HD_MPM_FUNC inline float tlmpm_inv3x3(const float F[9], float Finv[9]) {
    float cof[9];
    tlmpm_cofactor3x3(F, cof);
    float det = F[0] * cof[0] + F[1] * cof[1] + F[2] * cof[2];
    if (fabsf(det) <= 1.0e-12f) {
        Finv[0] = 1.0f; Finv[1] = 0.0f; Finv[2] = 0.0f;
        Finv[3] = 0.0f; Finv[4] = 1.0f; Finv[5] = 0.0f;
        Finv[6] = 0.0f; Finv[7] = 0.0f; Finv[8] = 1.0f;
        return det;
    }
    float inv_det = 1.0f / det;
    // F^(-1) = (1 / det) * cof(F)^T
    Finv[0] = cof[0] * inv_det; Finv[1] = cof[3] * inv_det; Finv[2] = cof[6] * inv_det;
    Finv[3] = cof[1] * inv_det; Finv[4] = cof[4] * inv_det; Finv[5] = cof[7] * inv_det;
    Finv[6] = cof[2] * inv_det; Finv[7] = cof[5] * inv_det; Finv[8] = cof[8] * inv_det;
    return det;
}

// Convert symmetric Cauchy stress (Voigt: xx, yy, zz, xy, yz, zx) to
// First Piola-Kirchhoff stress P = J * sigma * F^(-T) = sigma * cof(F) (row-major 3x3).
HD_MPM_FUNC inline void tlmpm_cauchy_to_pk1(const float s_xx, const float s_yy, const float s_zz,
                                            const float s_xy, const float s_yz, const float s_zx,
                                            const float F[9], float P[9]) {
    float cof[9];
    tlmpm_cofactor3x3(F, cof);
    // Row 0 of sigma: (s_xx, s_xy, s_zx)
    P[0] = s_xx * cof[0] + s_xy * cof[3] + s_zx * cof[6];
    P[1] = s_xx * cof[1] + s_xy * cof[4] + s_zx * cof[7];
    P[2] = s_xx * cof[2] + s_xy * cof[5] + s_zx * cof[8];
    // Row 1 of sigma: (s_xy, s_yy, s_yz)
    P[3] = s_xy * cof[0] + s_yy * cof[3] + s_yz * cof[6];
    P[4] = s_xy * cof[1] + s_yy * cof[4] + s_yz * cof[7];
    P[5] = s_xy * cof[2] + s_yy * cof[5] + s_yz * cof[8];
    // Row 2 of sigma: (s_zx, s_yz, s_zz)
    P[6] = s_zx * cof[0] + s_yz * cof[3] + s_zz * cof[6];
    P[7] = s_zx * cof[1] + s_yz * cof[4] + s_zz * cof[7];
    P[8] = s_zx * cof[2] + s_yz * cof[5] + s_zz * cof[8];
}

// 1D trilinear reference-grid basis function on [0, 1].
// Exact partition of unity (w0 + w1 == 1, dw0 + dw1 == 0) with zero cell-crossing noise in TLMPM.
HD_MPM_FUNC inline void tlmpm_linear_1d(float u, float inv_dx, float w[2], float dw[2]) {
    w[0]  = 1.0f - u;
    w[1]  = u;
    dw[0] = -inv_dx;
    dw[1] =  inv_dx;
}

// 3x3 matrix multiply C = A * B (row-major)
HD_MPM_FUNC inline void tlmpm_mat3_mul(const float A[9], const float B[9], float C[9]) {
    C[0] = A[0]*B[0] + A[1]*B[3] + A[2]*B[6];
    C[1] = A[0]*B[1] + A[1]*B[4] + A[2]*B[7];
    C[2] = A[0]*B[2] + A[1]*B[5] + A[2]*B[8];
    C[3] = A[3]*B[0] + A[4]*B[3] + A[5]*B[6];
    C[4] = A[3]*B[1] + A[4]*B[4] + A[5]*B[7];
    C[5] = A[3]*B[2] + A[4]*B[5] + A[5]*B[8];
    C[6] = A[6]*B[0] + A[7]*B[3] + A[8]*B[6];
    C[7] = A[6]*B[1] + A[7]*B[4] + A[8]*B[7];
    C[8] = A[6]*B[2] + A[7]*B[5] + A[8]*B[8];
}

// 1D quadratic B-spline weight for normalized offset r = (x_p - x_i) / dx.
HD_MPM_FUNC inline float tlmpm_quad_bspline_1d(float r) {
    float q = (r < 0.0f) ? -r : r;
    if (q < 0.5f) {
        return 0.75f - q * q;
    } else if (q < 1.5f) {
        float t = 1.5f - q;
        return 0.5f * t * t;
    }
    return 0.0f;
}

// 1D Linear shape function S(x_p - x_i) and derivative dS/dx_p
HD_MPM_FUNC inline float tlmpm_linear_S(float x_p, float x_i, float h) {
    float r = fabsf(x_p - x_i) / h;
    return (r < 1.0f) ? (1.0f - r) : 0.0f;
}
HD_MPM_FUNC inline float tlmpm_linear_dS(float x_p, float x_i, float h) {
    float d = x_p - x_i;
    float r = fabsf(d) / h;
    if (r >= 1.0f || r < 1.0e-12f) return 0.0f;
    return (d > 0.0f ? -1.0f : 1.0f) / h;
}

// 1D GIMP shape function S(x_p - x_i) and derivative dS/dx_p (matches ULMPM evalGIMP_S/dS)
HD_MPM_FUNC inline float tlmpm_gimp_S(float x_p, float x_i, float h, float l_p) {
    float d = x_p - x_i;
    float ad = fabsf(d);
    if (l_p <= 1.0e-9f) return tlmpm_linear_S(x_p, x_i, h);
    if (ad < l_p) {
        return 1.0f - (d * d + l_p * l_p) / (2.0f * h * l_p);
    } else if (ad < h - l_p) {
        return 1.0f - ad / h;
    } else if (ad < h + l_p) {
        float t = h + l_p - ad;
        return (t * t) / (4.0f * h * l_p);
    }
    return 0.0f;
}
HD_MPM_FUNC inline float tlmpm_gimp_dS(float x_p, float x_i, float h, float l_p) {
    float d = x_p - x_i;
    float ad = fabsf(d);
    if (l_p <= 1.0e-9f) return tlmpm_linear_dS(x_p, x_i, h);
    if (ad < l_p) {
        return -d / (h * l_p);
    } else if (ad < h - l_p) {
        return (d >= 0.0f ? -1.0f : 1.0f) / h;
    } else if (ad < h + l_p) {
        float sgn = (d >= 0.0f ? 1.0f : -1.0f);
        return -sgn * (h + l_p - ad) / (2.0f * h * l_p);
    }
    return 0.0f;
}

// 1D Quadratic B-spline S and dS/dx_p (matches ULMPM evalBSpline_S/dS)
HD_MPM_FUNC inline float tlmpm_bspline_S(float x_p, float x_i, float h) {
    return tlmpm_quad_bspline_1d((x_p - x_i) / h);
}
HD_MPM_FUNC inline float tlmpm_bspline_dS(float x_p, float x_i, float h) {
    float d = (x_p - x_i) / h;
    float q = fabsf(d);
    if (q < 0.5f) {
        return (-2.0f * d) / h;
    } else if (q < 1.5f) {
        return (d >= 0.0f ? -(1.5f - q) : (1.5f - q)) / h;
    }
    return 0.0f;
}

// 1D Cubic B-spline S and dS/dx_p (matches ULMPM evalCubicBSpline_S/dS)
HD_MPM_FUNC inline float tlmpm_cubic_S(float x_p, float x_i, float h) {
    float q = fabsf(x_p - x_i) / h;
    if (q < 1.0f) {
        return (0.5f * q * q * q) - (q * q) + (2.0f / 3.0f);
    } else if (q < 2.0f) {
        float t = 2.0f - q;
        return (1.0f / 6.0f) * t * t * t;
    }
    return 0.0f;
}
HD_MPM_FUNC inline float tlmpm_cubic_dS(float x_p, float x_i, float h) {
    float d = (x_p - x_i) / h;
    float q = fabsf(d);
    float sgn = (d >= 0.0f) ? 1.0f : -1.0f;
    if (q < 1.0f) {
        return sgn * (1.5f * q * q - 2.0f * q) / h;
    } else if (q < 2.0f) {
        float t = 2.0f - q;
        return sgn * (-0.5f * t * t) / h;
    }
    return 0.0f;
}

// Isotropic 3D Wendland C2 radial weight for RadialMLS (support radius R = 2.0 cells)
HD_MPM_FUNC inline float tlmpm_wendland_c2(float rx, float ry, float rz) {
    float r2 = rx * rx + ry * ry + rz * rz;
    if (r2 >= 4.0f) return 0.0f;
    float q = 0.5f * sqrtf(r2);
    float omq = 1.0f - q;
    float omq2 = omq * omq;
    return omq2 * omq2 * (4.0f * q + 1.0f);
}

// Compute 1D separable basis arrays for a given effective transfer scheme (0=Linear, 1=GIMP, 2=BSpline, 4=CubicBSpline)
// Node coordinate is cell-centered: x_i = (base + off + 0.5f) * h, matching ULMPM.
HD_MPM_FUNC inline void tlmpm_eval_1d_stencil(
    int eff_scheme, float px, int base_i, float h, float lp,
    int min_off, int max_off, float S[5], float dS[5]) {
    for (int off = min_off; off <= max_off; ++off) {
        int idx = off - min_off;
        float x_i = (static_cast<float>(base_i + off) + 0.5f) * h;
        if (eff_scheme == 1) {
            S[idx] = tlmpm_gimp_S(px, x_i, h, lp);
            dS[idx] = tlmpm_gimp_dS(px, x_i, h, lp);
        } else if (eff_scheme == 2) {
            S[idx] = tlmpm_bspline_S(px, x_i, h);
            dS[idx] = tlmpm_bspline_dS(px, x_i, h);
        } else if (eff_scheme == 4) {
            S[idx] = tlmpm_cubic_S(px, x_i, h);
            dS[idx] = tlmpm_cubic_dS(px, x_i, h);
        } else {
            S[idx] = tlmpm_linear_S(px, x_i, h);
            dS[idx] = tlmpm_linear_dS(px, x_i, h);
        }
    }
}

// Compute RadialMLS (Wendland C2, R = 2.0 cells) normalization, centroid shift, and inverse moment matrix
// on a reference grid of size (nx, ny, nz) with cell-centered nodes at (i + 0.5) * dx.
HD_MPM_FUNC inline bool tlmpm_radial_mls_moments(
    float px, float py, float pz,
    int base_i, int base_j, int base_k,
    int nx, int ny, int nz,
    float dx, float dy, float dz,
    float& inv_w_sum_out, float delta_out[3], float D_inv_out[9]) {
    const float inv_dx = 1.0f / dx, inv_dy = 1.0f / dy, inv_dz = 1.0f / dz;
    float w_sum = 0.0f;
    float sum_wx = 0.0f, sum_wy = 0.0f, sum_wz = 0.0f;
    float sum_wxx = 0.0f, sum_wxy = 0.0f, sum_wxz = 0.0f;
    float sum_wyy = 0.0f, sum_wyz = 0.0f, sum_wzz = 0.0f;

    for (int oi = -2; oi <= 2; ++oi) {
        int i = base_i + oi;
        if (i < 0 || i >= nx) continue;
        float dist_x = (static_cast<float>(i) + 0.5f) * dx - px;
        float rx = dist_x * inv_dx;
        float rx2 = rx * rx;
        if (rx2 >= 4.0f) continue;
        for (int oj = -2; oj <= 2; ++oj) {
            int j = base_j + oj;
            if (j < 0 || j >= ny) continue;
            float dist_y = (static_cast<float>(j) + 0.5f) * dy - py;
            float ry = dist_y * inv_dy;
            float rxy2 = rx2 + ry * ry;
            if (rxy2 >= 4.0f) continue;
            for (int ok = -2; ok <= 2; ++ok) {
                int k = base_k + ok;
                if (k < 0 || k >= nz) continue;
                float dist_z = (static_cast<float>(k) + 0.5f) * dz - pz;
                float rz = dist_z * inv_dz;
                float r2 = rxy2 + rz * rz;
                if (r2 >= 4.0f) continue;
                float q = 0.5f * sqrtf(r2);
                float omq = 1.0f - q;
                float omq2 = omq * omq;
                float w = omq2 * omq2 * (4.0f * q + 1.0f);
                if (w < 1.0e-7f) continue;
                w_sum += w;
                sum_wx += w * dist_x; sum_wy += w * dist_y; sum_wz += w * dist_z;
                sum_wxx += w * dist_x * dist_x; sum_wxy += w * dist_x * dist_y; sum_wxz += w * dist_x * dist_z;
                sum_wyy += w * dist_y * dist_y; sum_wyz += w * dist_y * dist_z; sum_wzz += w * dist_z * dist_z;
            }
        }
    }
    if (w_sum <= 1.0e-7f) {
        inv_w_sum_out = 0.0f;
        delta_out[0] = delta_out[1] = delta_out[2] = 0.0f;
        for (int m = 0; m < 9; ++m) D_inv_out[m] = 0.0f;
        return false;
    }
    const float inv_w = 1.0f / w_sum;
    inv_w_sum_out = inv_w;
    const float dx_c = sum_wx * inv_w;
    const float dy_c = sum_wy * inv_w;
    const float dz_c = sum_wz * inv_w;
    delta_out[0] = dx_c; delta_out[1] = dy_c; delta_out[2] = dz_c;

    const float D00 = (sum_wxx * inv_w - dx_c * dx_c) * inv_dx * inv_dx;
    const float D01 = (sum_wxy * inv_w - dx_c * dy_c) * inv_dx * inv_dy;
    const float D02 = (sum_wxz * inv_w - dx_c * dz_c) * inv_dx * inv_dz;
    const float D11 = (sum_wyy * inv_w - dy_c * dy_c) * inv_dy * inv_dy;
    const float D12 = (sum_wyz * inv_w - dy_c * dz_c) * inv_dy * inv_dz;
    const float D22 = (sum_wzz * inv_w - dz_c * dz_c) * inv_dz * inv_dz;

    const float det = D00 * (D11 * D22 - D12 * D12)
                    - D01 * (D01 * D22 - D12 * D02)
                    + D02 * (D01 * D12 - D11 * D02);
    if (det > 1.0e-5f) {
        const float inv_det = 1.0f / det;
        D_inv_out[0] =  (D11 * D22 - D12 * D12) * inv_det * inv_dx * inv_dx;
        D_inv_out[1] = -(D01 * D22 - D12 * D02) * inv_det * inv_dx * inv_dy;
        D_inv_out[2] =  (D01 * D12 - D11 * D02) * inv_det * inv_dx * inv_dz;
        D_inv_out[3] = D_inv_out[1];
        D_inv_out[4] =  (D00 * D22 - D02 * D02) * inv_det * inv_dy * inv_dy;
        D_inv_out[5] = -(D00 * D12 - D01 * D02) * inv_det * inv_dy * inv_dz;
        D_inv_out[6] = D_inv_out[2];
        D_inv_out[7] = D_inv_out[5];
        D_inv_out[8] =  (D00 * D11 - D01 * D01) * inv_det * inv_dz * inv_dz;
    } else {
        D_inv_out[0] = 5.5f * inv_dx * inv_dx; D_inv_out[1] = 0.0f;                 D_inv_out[2] = 0.0f;
        D_inv_out[3] = 0.0f;                   D_inv_out[4] = 5.5f * inv_dy * inv_dy; D_inv_out[5] = 0.0f;
        D_inv_out[6] = 0.0f;                   D_inv_out[7] = 0.0f;                 D_inv_out[8] = 5.5f * inv_dz * inv_dz;
    }
    return true;
}

} // namespace Blast

#endif // MPM_TLMPM_MATH_HPP

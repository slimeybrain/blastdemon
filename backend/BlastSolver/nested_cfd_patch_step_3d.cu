#include "nested_cfd_patch_kernels_3d.cuh"

namespace Blast {
namespace NestedGPU {

namespace {

template <typename RealType, bool IsMultiMaterial>
__device__ inline void computeNestedTimeDerivStepGPU(
    const GPUNestedPatchParams3D& P,
    const NestedCellStateGPU<RealType, IsMultiMaterial>& sC,
    const NestedCellStateGPU<RealType, IsMultiMaterial>& d_x,
    const NestedCellStateGPU<RealType, IsMultiMaterial>& d_y,
    const NestedCellStateGPU<RealType, IsMultiMaterial>& d_z,
    double z_c,
    NestedCellStateGPU<RealType, IsMultiMaterial>& dW_dt
) {
    RealType gx = (RealType)P.gravity_x;
    RealType gy = (RealType)P.gravity_y;
    RealType gz = (RealType)(P.strat.enabled ? P.strat.gravity_z : P.gravity_z);

    dW_dt.rho = -(sC.ux * d_x.rho + sC.rho * d_x.ux +
                  sC.uy * d_y.rho + sC.rho * d_y.uy +
                  sC.uz * d_z.rho + sC.rho * d_z.uz);
    dW_dt.ux = -(sC.ux * d_x.ux + sC.uy * d_y.ux + sC.uz * d_z.ux + ((RealType)1.0 / sC.rho) * d_x.p) + gx;
    dW_dt.uy = -(sC.ux * d_x.uy + sC.uy * d_y.uy + sC.uz * d_z.uy + ((RealType)1.0 / sC.rho) * d_y.p) + gy;
    dW_dt.uz = -(sC.ux * d_x.uz + sC.uy * d_y.uz + sC.uz * d_z.uz + ((RealType)1.0 / sC.rho) * d_z.p) + gz;

    RealType c_snd = evalSoundSpeedGPU<RealType, IsMultiMaterial>(P, sC, z_c);
    RealType bulk_k = P.strat.enabled ? ((RealType)P.gamma * sC.p) : (sC.rho * c_snd * c_snd);
    dW_dt.p = -(sC.ux * d_x.p + sC.uy * d_y.p + sC.uz * d_z.p + bulk_k * (d_x.ux + d_y.uy + d_z.uz));

    if constexpr (IsMultiMaterial) {
        dW_dt.alpha1 = -(sC.ux * d_x.alpha1 + sC.uy * d_y.alpha1 + sC.uz * d_z.alpha1);
        dW_dt.alpha2 = -(sC.ux * d_x.alpha2 + sC.uy * d_y.alpha2 + sC.uz * d_z.alpha2);
        dW_dt.arho1  = -(sC.ux * d_x.arho1  + sC.arho1 * d_x.ux +
                         sC.uy * d_y.arho1  + sC.arho1 * d_y.uy +
                         sC.uz * d_z.arho1  + sC.arho1 * d_z.uz);
        dW_dt.arho2  = -(sC.ux * d_x.arho2  + sC.arho2 * d_x.ux +
                         sC.uy * d_y.arho2  + sC.arho2 * d_y.uy +
                         sC.uz * d_z.arho2  + sC.arho2 * d_z.uz);
    }
}

template <typename RealType, bool IsMultiMaterial>
__device__ inline bool hasActiveMooreNeighborGPU(
    const uint8_t* __restrict__ d_active_tiles,
    int ntx, int nty, int ntz, int tx, int ty, int tz
) {
    const int z0 = max(0, tz - 1), z1 = min(ntz - 1, tz + 1);
    const int y0 = max(0, ty - 1), y1 = min(nty - 1, ty + 1);
    const int x0 = max(0, tx - 1), x1 = min(ntx - 1, tx + 1);
    for (int nz = z0; nz <= z1; ++nz)
        for (int ny = y0; ny <= y1; ++ny)
            for (int nx = x0; nx <= x1; ++nx)
                if (d_active_tiles[nx + ny * ntx + nz * ntx * nty]) return true;
    return false;
}

template <typename RealType, bool IsMultiMaterial, typename SrcTileT>
__device__ inline void copyPredCellRawGPU(
    const SrcTileT& s,
    PrimitivePredictorTile3D<RealType, IsMultiMaterial>& p,
    int c
) {
    p.rho[c] = s.rho[c]; p.ux[c] = s.ux[c]; p.uy[c] = s.uy[c]; p.uz[c] = s.uz[c]; p.p[c] = s.p[c];
    if constexpr (IsMultiMaterial) {
        p.alpha1[c] = s.alpha1[c]; p.alpha2[c] = s.alpha2[c];
        p.arho1[c]  = s.arho1[c];  p.arho2[c]  = s.arho2[c];
    }
}

template <typename RealType, bool IsMultiMaterial>
__global__ void __launch_bounds__(512) copy_states_to_pred_kernel_3d(
    int total_tiles, int ntx, int nty, int ntz,
    const PrimitiveTile3D<RealType, IsMultiMaterial>* __restrict__ d_states,
    PrimitivePredictorTile3D<RealType, IsMultiMaterial>* __restrict__ d_pred,
    const uint8_t* __restrict__ d_active_tiles
) {
    int t = blockIdx.x;
    if (t >= total_tiles) return;
    if (!d_active_tiles[t]) {
        int tx = t % ntx, ty = (t / ntx) % nty, tz = t / (ntx * nty);
        if (!hasActiveMooreNeighborGPU<RealType, IsMultiMaterial>(d_active_tiles, ntx, nty, ntz, tx, ty, tz)) return;
    }
    copyPredCellRawGPU<RealType, IsMultiMaterial>(d_states[t], d_pred[t], threadIdx.x);
}

__device__ inline void sampleIdealFP32BCGPU(
    const PrimitiveTile3D<float, false>* __restrict__ states,
    int nx, int ny, int nz, int ntx, int nty,
    int bc0, int bc1, int bc2, int bc3, int bc4, int bc5,
    int x, int y, int z,
    float& rho, float& ux, float& uy, float& uz, float& p
) {
    float sx = 1.0f, sy = 1.0f, sz = 1.0f;
    if (x < 0)       { x = (bc0 == 0) ? min(nx - 1, -1 - x) : 0;        if (bc0 == 0) sx = -1.0f; }
    else if (x >= nx){ x = (bc1 == 0) ? max(0, 2 * nx - 1 - x) : nx - 1; if (bc1 == 0) sx = -1.0f; }
    if (y < 0)       { y = (bc2 == 0) ? min(ny - 1, -1 - y) : 0;        if (bc2 == 0) sy = -1.0f; }
    else if (y >= ny){ y = (bc3 == 0) ? max(0, 2 * ny - 1 - y) : ny - 1; if (bc3 == 0) sy = -1.0f; }
    if (z < 0)       { z = (bc4 == 0) ? min(nz - 1, -1 - z) : 0;        if (bc4 == 0) sz = -1.0f; }
    else if (z >= nz){ z = (bc5 == 0) ? max(0, 2 * nz - 1 - z) : nz - 1; if (bc5 == 0) sz = -1.0f; }
    int t = (x >> 3) + (y >> 3) * ntx + (z >> 3) * ntx * nty;
    int c = (x & 7) + ((y & 7) << 3) + ((z & 7) << 6);
    rho = __ldg(&states[t].rho[c]);
    ux  = sx * __ldg(&states[t].ux[c]);
    uy  = sy * __ldg(&states[t].uy[c]);
    uz  = sz * __ldg(&states[t].uz[c]);
    p   = __ldg(&states[t].p[c]);
}

template <int Dir>
__device__ inline void charSlopePairIdealFP32GPU(
    const PrimitiveTile3D<float, false>* __restrict__ states,
    int nx, int ny, int nz, int ntx, int nty,
    int bc0, int bc1, int bc2, int bc3, int bc4, int bc5,
    int gx, int gy, int gz, float gamma_f, float invDx,
    float& d_rho, float& d_ux, float& d_uy, float& d_uz, float& d_p
) {
    constexpr int dx = (Dir == 0 ? 1 : 0);
    constexpr int dy = (Dir == 1 ? 1 : 0);
    constexpr int dz = (Dir == 2 ? 1 : 0);
    float r[5], ux[5], uy[5], uz[5], p[5];
    #pragma unroll
    for (int k = 0; k < 5; ++k) {
        int s = k - 2;
        sampleIdealFP32BCGPU(states, nx, ny, nz, ntx, nty, bc0, bc1, bc2, bc3, bc4, bc5,
                             gx + s*dx, gy + s*dy, gz + s*dz, r[k], ux[k], uy[k], uz[k], p[k]);
    }
    auto get_un  = [&](int k) { return (Dir == 0) ? ux[k] : (Dir == 1 ? uy[k] : uz[k]); };
    auto get_ut1 = [&](int k) { return (Dir == 0) ? uy[k] : ux[k]; };
    auto get_ut2 = [&](int k) { return (Dir == 2) ? uy[k] : uz[k]; };

    // Right state at left face (gx) -> cell M=2; Left state at right face (gx+1) -> cell M=2!
    float rhoC = fmaxf(1e-7f, r[2]), pC = fmaxf(1e-7f, p[2]);
    float cC = sqrtf(gamma_f * pC / rhoC), rcC = rhoC * cC, ic2 = 1.0f / (cC * cC);

    // Face gx (R-side of gx-1|gx uses stencil [0,1,2,3], is_left=false)
    float dr0 = r[1]-r[0], dr1 = r[2]-r[1], dr2 = r[3]-r[2];
    float du0 = get_un(1)-get_un(0), du1 = get_un(2)-get_un(1), du2 = get_un(3)-get_un(2);
    float dp0 = p[1]-p[0], dp1 = p[2]-p[1], dp2 = p[3]-p[2];
    float dw1R = bvd_thinc_pick_n(0.5f*(dp0 - rcC*du0), 0.5f*(dp1 - rcC*du1), 0.5f*(dp2 - rcC*du2), false);
    float dw2R = bvd_thinc_pick_n(dr0 - dp0*ic2, dr1 - dp1*ic2, dr2 - dp2*ic2, false);
    float dw3R = bvd_thinc_pick_n(0.5f*(dp0 + rcC*du0), 0.5f*(dp1 + rcC*du1), 0.5f*(dp2 + rcC*du2), false);
    float dppR = dw1R + dw3R, dunR = (dw3R - dw1R) / rcC, drhR = dw2R + dppR * ic2;
    float pR_f   = fmaxf(1e-7f, p[2] - 0.5f * dppR);
    float rhoR_f = fmaxf(1e-7f, r[2] - 0.5f * drhR);
    float unR_f  = get_un(2)  - 0.5f * dunR;
    float ut1_sl = vanleer_n(get_ut1(2) - get_ut1(1), get_ut1(3) - get_ut1(2));
    float ut2_sl = vanleer_n(get_ut2(2) - get_ut2(1), get_ut2(3) - get_ut2(2));
    float ut1R_f = get_ut1(2) - 0.5f * ut1_sl;
    float ut2R_f = get_ut2(2) - 0.5f * ut2_sl;

    // Face gx+1 (L-side of gx|gx+1 uses stencil [1,2,3,4], is_left=true)
    float dr3 = r[4]-r[3], du3 = get_un(4)-get_un(3), dp3 = p[4]-p[3];
    float dw1L = bvd_thinc_pick_n(0.5f*(dp1 - rcC*du1), 0.5f*(dp2 - rcC*du2), 0.5f*(dp3 - rcC*du3), true);
    float dw2L = bvd_thinc_pick_n(dr1 - dp1*ic2, dr2 - dp2*ic2, dr3 - dp3*ic2, true);
    float dw3L = bvd_thinc_pick_n(0.5f*(dp1 + rcC*du1), 0.5f*(dp2 + rcC*du2), 0.5f*(dp3 + rcC*du3), true);
    float dppL = dw1L + dw3L, dunL = (dw3L - dw1L) / rcC, drhL = dw2L + dppL * ic2;
    float pL_f   = fmaxf(1e-7f, p[2] + 0.5f * dppL);
    float rhoL_f = fmaxf(1e-7f, r[2] + 0.5f * drhL);
    float unL_f  = get_un(2)  + 0.5f * dunL;
    float ut1L_f = get_ut1(2) + 0.5f * ut1_sl;
    float ut2L_f = get_ut2(2) + 0.5f * ut2_sl;

    d_rho = (rhoL_f - rhoR_f) * invDx;
    d_p   = (pL_f   - pR_f)   * invDx;
    float d_un  = (unL_f  - unR_f)  * invDx;
    float d_ut1 = (ut1L_f - ut1R_f) * invDx;
    float d_ut2 = (ut2L_f - ut2R_f) * invDx;
    if constexpr (Dir == 0)      { d_ux = d_un;  d_uy = d_ut1; d_uz = d_ut2; }
    else if constexpr (Dir == 1) { d_ux = d_ut1; d_uy = d_un;  d_uz = d_ut2; }
    else                         { d_ux = d_ut1; d_uy = d_ut2; d_uz = d_un;  }
}

__global__ void __launch_bounds__(512, 2) predict_mh_fp32_ideal_kernel_3d(
    int nx, int ny, int nz, int ntx, int nty, int ntz, int total_tiles,
    int bc0, int bc1, int bc2, int bc3, int bc4, int bc5,
    float invDx, float gamma_f, float gx_f, float gy_f, float gz_f,
    const PrimitiveTile3D<float, false>* __restrict__ d_states,
    PrimitivePredictorTile3D<float, false>* __restrict__ d_out,
    const uint8_t* __restrict__ d_active_tiles,
    const GPURootStepArgs3D* __restrict__ d_step_args,
    float dt_scale_f
) {
    int t = blockIdx.x;
    if (t >= total_tiles) return;
    int tx = t % ntx, ty = (t / ntx) % nty, tz = t / (ntx * nty);
    int c = threadIdx.x;
    if (!d_active_tiles[t]) {
        if (!hasActiveMooreNeighborGPU<float, false>(d_active_tiles, ntx, nty, ntz, tx, ty, tz)) return;
        copyPredCellRawGPU<float, false>(d_states[t], d_out[t], c);
        return;
    }
    int gx = tx * 8 + (c & 7), gy = ty * 8 + ((c >> 3) & 7), gz = tz * 8 + (c >> 6);
    if (gx >= nx || gy >= ny || gz >= nz) {
        copyPredCellRawGPU<float, false>(d_states[t], d_out[t], c);
        return;
    }

    const float rhoC = fmaxf(1e-7f, __ldg(&d_states[t].rho[c]));
    const float uxC  = __ldg(&d_states[t].ux[c]);
    const float uyC  = __ldg(&d_states[t].uy[c]);
    const float uzC  = __ldg(&d_states[t].uz[c]);
    const float pC   = fmaxf(1e-7f, __ldg(&d_states[t].p[c]));

    float dx_r, dx_u, dx_v, dx_w, dx_p;
    float dy_r, dy_u, dy_v, dy_w, dy_p;
    float dz_r, dz_u, dz_v, dz_w, dz_p;
    charSlopePairIdealFP32GPU<0>(d_states, nx, ny, nz, ntx, nty, bc0, bc1, bc2, bc3, bc4, bc5, gx, gy, gz, gamma_f, invDx, dx_r, dx_u, dx_v, dx_w, dx_p);
    charSlopePairIdealFP32GPU<1>(d_states, nx, ny, nz, ntx, nty, bc0, bc1, bc2, bc3, bc4, bc5, gx, gy, gz, gamma_f, invDx, dy_r, dy_u, dy_v, dy_w, dy_p);
    charSlopePairIdealFP32GPU<2>(d_states, nx, ny, nz, ntx, nty, bc0, bc1, bc2, bc3, bc4, bc5, gx, gy, gz, gamma_f, invDx, dz_r, dz_u, dz_v, dz_w, dz_p);

    const float inv_r = 1.0f / rhoC;
    const float div_u = dx_u + dy_v + dz_w;
    const float dW_r = -(uxC * dx_r + uyC * dy_r + uzC * dz_r + rhoC * div_u);
    const float dW_u = -(uxC * dx_u + uyC * dy_u + uzC * dz_u + inv_r * dx_p) + gx_f;
    const float dW_v = -(uxC * dx_v + uyC * dy_v + uzC * dz_v + inv_r * dy_p) + gy_f;
    const float dW_w = -(uxC * dx_w + uyC * dy_w + uzC * dz_w + inv_r * dz_p) + gz_f;
    const float dW_p = -(uxC * dx_p + uyC * dy_p + uzC * dz_p + gamma_f * pC * div_u);

    const float hdt = 0.5f * ((float)d_step_args->dt_root * dt_scale_f);
    auto& out = d_out[t];
    out.rho[c] = fmaxf(1e-7f, rhoC + hdt * dW_r);
    out.ux[c]  = uxC + hdt * dW_u;
    out.uy[c]  = uyC + hdt * dW_v;
    out.uz[c]  = uzC + hdt * dW_w;
    out.p[c]   = fmaxf(1e-7f, pC   + hdt * dW_p);
}

template <typename RealType, bool IsMultiMaterial, typename SrcTileT>
__global__ void __launch_bounds__(512) predict_ader_pass_kernel_3d(
    GPUNestedPatchParams3D P,
    const PrimitiveTile3D<RealType, IsMultiMaterial>* __restrict__ d_states_orig,
    const SrcTileT* __restrict__ d_states_src,
    PrimitivePredictorTile3D<RealType, IsMultiMaterial>* __restrict__ d_out,
    PrimitivePredictorTile3D<RealType, IsMultiMaterial>* d_dW_dt,
    const GeometryTile3D* __restrict__ d_geom,
    const uint8_t* __restrict__ d_tile_near_bnd,
    const uint8_t* __restrict__ d_active_tiles,
    const GPURootStepArgs3D* __restrict__ d_step_args,
    double dt_scale,
    bool is_ader3_pass2
) {
    int t = blockIdx.x;
    if (t >= P.total_tiles) return;
    int tx = t % P.ntx, ty = (t / P.ntx) % P.nty, tz = t / (P.ntx * P.nty);
    int c = threadIdx.x;
    if (!d_active_tiles[t]) {
        if (!hasActiveMooreNeighborGPU<RealType, IsMultiMaterial>(d_active_tiles, P.ntx, P.nty, P.ntz, tx, ty, tz)) return;
        copyPredCellRawGPU<RealType, IsMultiMaterial>(d_states_orig[t], d_out[t], c);
        return;
    }
    int gx = tx * 8 + (c & 7), gy = ty * 8 + ((c >> 3) & 7), gz = tz * 8 + (c >> 6);
    if (gx >= P.nx || gy >= P.ny || gz >= P.nz || (d_geom && P.has_loaded_geom && d_geom[t].cells[c].is_boundary)) {
        copyPredCellRawGPU<RealType, IsMultiMaterial>(d_states_orig[t], d_out[t], c);
        return;
    }

    const RealType dt = (RealType)(d_step_args->dt_root * dt_scale);
    const RealType invDx = (RealType)(1.0 / P.dx);
    const bool near_bnd = d_tile_near_bnd && (d_tile_near_bnd[t] != 0);

    auto sC = sampleRawNestedGPU<RealType, IsMultiMaterial, SrcTileT>(P, d_states_src, gx, gy, gz);
    auto samp = [&](int x, int y, int z, int dir) {
        return near_bnd ? sampleNestedIDWGPU<RealType, IsMultiMaterial, SrcTileT>(P, d_states_src, d_geom, x, y, z, gx, gy, gz, dir)
                        : sampleRawNestedGPU<RealType, IsMultiMaterial, SrcTileT>(P, d_states_src, x, y, z);
    };
    auto sXL = samp(gx - 1, gy, gz, 0), sXR = samp(gx + 1, gy, gz, 0);
    auto sYB = samp(gx, gy - 1, gz, 1), sYT = samp(gx, gy + 1, gz, 1);
    auto sZD = samp(gx, gy, gz - 1, 2), sZU = samp(gx, gy, gz + 1, 2);

    const RealType gx_eff = (RealType)P.gravity_x, gy_eff = (RealType)P.gravity_y;
    const RealType gz_eff = (RealType)(P.strat.enabled ? P.strat.gravity_z : P.gravity_z);
    const bool use_mm = P.strat.enabled || is_ader3_pass2 || (P.scheme_id == 2);
    auto slp = [&](RealType L, RealType C, RealType R) -> RealType {
        if (P.spatial_order == 1) return (RealType)0.0;
        return (use_mm ? minmod_n(C - L, R - C) : vanleer_n(C - L, R - C)) * invDx;
    };

    const double z_c = P.zmin + (gz + 0.5) * P.dx;

    if (P.scheme_id == 0) { // MUSCL-Hancock half-step predictor
        if constexpr (!IsMultiMaterial && sizeof(RealType) == 4) {
            if (!P.strat.enabled && !P.is_water && P.spatial_order >= 2) {
                const bool sol_x0 = near_bnd && (isSolidCellNestedGPU(P, d_geom, gx - 1, gy, gz) || isSolidCellNestedGPU(P, d_geom, gx + 1, gy, gz));
                const bool sol_y0 = near_bnd && (isSolidCellNestedGPU(P, d_geom, gx, gy - 1, gz) || isSolidCellNestedGPU(P, d_geom, gx, gy + 1, gz));
                const bool sol_z0 = near_bnd && (isSolidCellNestedGPU(P, d_geom, gx, gy, gz - 1) || isSolidCellNestedGPU(P, d_geom, gx, gy, gz + 1));

                NestedCellStateGPU<RealType, false> sL_x{}, sR_x{}, sL_xP1{}, sR_xP1{};
                NestedCellStateGPU<RealType, false> sL_y{}, sR_y{}, sL_yP1{}, sR_yP1{};
                NestedCellStateGPU<RealType, false> sL_z{}, sR_z{}, sL_zP1{}, sR_zP1{};
                reconstructNestedFaceGPU<RealType, false, SrcTileT>(P, d_states_src, d_geom, gx,     gy, gz, 0, gx, gy, gz, sol_x0, sL_x,   sR_x,   true);
                reconstructNestedFaceGPU<RealType, false, SrcTileT>(P, d_states_src, d_geom, gx + 1, gy, gz, 0, gx, gy, gz, sol_x0, sL_xP1, sR_xP1, true);
                reconstructNestedFaceGPU<RealType, false, SrcTileT>(P, d_states_src, d_geom, gx, gy,     gz, 1, gx, gy, gz, sol_y0, sL_y,   sR_y,   true);
                reconstructNestedFaceGPU<RealType, false, SrcTileT>(P, d_states_src, d_geom, gx, gy + 1, gz, 1, gx, gy, gz, sol_y0, sL_yP1, sR_yP1, true);
                reconstructNestedFaceGPU<RealType, false, SrcTileT>(P, d_states_src, d_geom, gx, gy, gz,     2, gx, gy, gz, sol_z0, sL_z,   sR_z,   true);
                reconstructNestedFaceGPU<RealType, false, SrcTileT>(P, d_states_src, d_geom, gx, gy, gz + 1, 2, gx, gy, gz, sol_z0, sL_zP1, sR_zP1, true);

                NestedCellStateGPU<RealType, false> dx0{}, dy0{}, dz0{}, dW0{};
                if (sol_x0) { dx0.p = sC.rho * gx_eff; }
                else {
                    dx0.rho = (sL_xP1.rho - sR_x.rho) * invDx; dx0.ux = (sL_xP1.ux - sR_x.ux) * invDx;
                    dx0.uy  = (sL_xP1.uy  - sR_x.uy)  * invDx; dx0.uz = (sL_xP1.uz - sR_x.uz) * invDx;
                    dx0.p   = (sL_xP1.p   - sR_x.p)   * invDx;
                }
                if (sol_y0) { dy0.p = sC.rho * gy_eff; }
                else {
                    dy0.rho = (sL_yP1.rho - sR_y.rho) * invDx; dy0.ux = (sL_yP1.ux - sR_y.ux) * invDx;
                    dy0.uy  = (sL_yP1.uy  - sR_y.uy)  * invDx; dy0.uz = (sL_yP1.uz - sR_y.uz) * invDx;
                    dy0.p   = (sL_yP1.p   - sR_y.p)   * invDx;
                }
                if (sol_z0) { dz0.p = sC.rho * gz_eff; }
                else {
                    dz0.rho = (sL_zP1.rho - sR_z.rho) * invDx; dz0.ux = (sL_zP1.ux - sR_z.ux) * invDx;
                    dz0.uy  = (sL_zP1.uy  - sR_z.uy)  * invDx; dz0.uz = (sL_zP1.uz - sR_z.uz) * invDx;
                    dz0.p   = (sL_zP1.p   - sR_z.p)   * invDx;
                }
                computeNestedTimeDerivStepGPU<RealType, false>(P, sC, dx0, dy0, dz0, z_c, dW0);
                auto& out = d_out[t];
                out.rho[c] = fmax((RealType)1e-7, sC.rho + (RealType)0.5 * dt * dW0.rho);
                out.ux[c]  = sC.ux + (RealType)0.5 * dt * dW0.ux;
                out.uy[c]  = sC.uy + (RealType)0.5 * dt * dW0.uy;
                out.uz[c]  = sC.uz + (RealType)0.5 * dt * dW0.uz;
                out.p[c]   = fmax((RealType)1e-7, sC.p + (RealType)0.5 * dt * dW0.p);
                return;
            }
        }
        auto rec_mh = [&](const auto& sL, const auto& sM, const auto& sR, RealType side) {
            NestedCellStateGPU<RealType, IsMultiMaterial> w = sM;
            if (P.spatial_order >= 2) {
                auto lim = [&](RealType a, RealType b, RealType d) { return side * minmod_n(b - a, d - b); };
                w.ux = sM.ux + lim(sL.ux, sM.ux, sR.ux);
                w.uy = sM.uy + lim(sL.uy, sM.uy, sR.uy);
                w.uz = sM.uz + lim(sL.uz, sM.uz, sR.uz);
                w.p  = P.strat.enabled ? (sM.p + lim(sL.p, sM.p, sR.p)) : fmax((RealType)1e-7, sM.p + lim(sL.p, sM.p, sR.p));
                if constexpr (IsMultiMaterial) {
                    w.alpha1 = fmax((RealType)0.0, fmin((RealType)1.0, sM.alpha1 + lim(sL.alpha1, sM.alpha1, sR.alpha1)));
                    w.alpha2 = fmax((RealType)0.0, fmin((RealType)1.0 - w.alpha1, sM.alpha2 + lim(sL.alpha2, sM.alpha2, sR.alpha2)));
                    auto pd = [&](const auto& q, RealType& r1, RealType& r2, RealType& r0) {
                        r1 = (q.alpha1 > (RealType)1e-5) ? (q.arho1 / q.alpha1) : (RealType)P.products.rho0;
                        r2 = (q.alpha2 > (RealType)1e-5) ? (q.arho2 / q.alpha2) : (RealType)P.unreacted.rho0;
                        RealType a0 = (RealType)1.0 - q.alpha1 - q.alpha2;
                        r0 = (a0 > (RealType)1e-5) ? fmax((RealType)1e-7, (q.rho - q.arho1 - q.arho2) / a0) : (RealType)P.ambient_rho;
                    };
                    RealType r1L, r2L, r0L, r1M, r2M, r0M, r1R, r2R, r0R;
                    pd(sL, r1L, r2L, r0L); pd(sM, r1M, r2M, r0M); pd(sR, r1R, r2R, r0R);
                    RealType r1f = fmax((RealType)1e-7, r1M + lim(r1L, r1M, r1R));
                    RealType r2f = fmax((RealType)1e-7, r2M + lim(r2L, r2M, r2R));
                    RealType r0f = fmax((RealType)1e-7, r0M + lim(r0L, r0M, r0R));
                    w.arho1 = w.alpha1 * r1f; w.arho2 = w.alpha2 * r2f;
                    w.rho = fmax((RealType)1e-7, w.arho1 + w.arho2 + fmax((RealType)0.0, (RealType)1.0 - w.alpha1 - w.alpha2) * r0f);
                } else {
                    w.rho = fmax((RealType)1e-7, sM.rho + lim(sL.rho, sM.rho, sR.rho));
                }
            }
            w.E = (RealType)evalTotalEnergyDoubleGPU<IsMultiMaterial>(P, w.rho, w.ux, w.uy, w.uz, w.p, w.alpha1, w.alpha2, w.arho1, w.arho2, z_c);
            return w;
        };
        auto WxL = rec_mh(sXL, sC, sXR, (RealType)-0.5), WxR = rec_mh(sXL, sC, sXR, (RealType)0.5);
        auto WyB = rec_mh(sYB, sC, sYT, (RealType)-0.5), WyT = rec_mh(sYB, sC, sYT, (RealType)0.5);
        auto WzD = rec_mh(sZD, sC, sZU, (RealType)-0.5), WzU = rec_mh(sZD, sC, sZU, (RealType)0.5);
        if (P.strat.enabled) {
            const double z_dom_lo = P.root_zmin + 0.5 * (P.dx * static_cast<double>(P.cumulative_ratio));
            const double z_dom_hi = P.root_zmax - 0.5 * (P.dx * static_cast<double>(P.cumulative_ratio));
            double aD = 0.0, aC = 0.0, aU = 0.0;
            if constexpr (IsMultiMaterial) { aD = sZD.alpha1 + sZD.alpha2; aC = sC.alpha1 + sC.alpha2; aU = sZU.alpha1 + sZU.alpha2; }
            int zD = classifyStratifiedZoneExactGPU(P.strat, z_c - P.dx, z_dom_lo, z_dom_hi, aD, sZD.rho);
            int zM = classifyStratifiedZoneExactGPU(P.strat, z_c,        z_dom_lo, z_dom_hi, aC, sC.rho);
            int zU = classifyStratifiedZoneExactGPU(P.strat, z_c + P.dx, z_dom_lo, z_dom_hi, aU, sZU.rho);
            if (zM >= 0 && zD >= 0 && zU >= 0) {
                double p0D, r0D, p0C, r0C, p0U, r0U, p0fD, r0fD, p0fU, r0fU;
                evalStratifiedZoneRefExactGPU(P.strat, P.gravity_z, z_c - P.dx, zD, p0D, r0D);
                evalStratifiedZoneRefExactGPU(P.strat, P.gravity_z, z_c,        zM, p0C, r0C);
                evalStratifiedZoneRefExactGPU(P.strat, P.gravity_z, z_c + P.dx, zU, p0U, r0U);
                evalStratifiedZoneRefExactGPU(P.strat, P.gravity_z, z_c - 0.5*P.dx, zM, p0fD, r0fD);
                evalStratifiedZoneRefExactGPU(P.strat, P.gravity_z, z_c + 0.5*P.dx, zM, p0fU, r0fU);
                double dpC = (double)sC.p - p0C;
                double sp_p = (P.spatial_order >= 2) ? minmod_n<double>(dpC - ((double)sZD.p - p0D), ((double)sZU.p - p0U) - dpC) : 0.0;
                double sp_r = (P.spatial_order >= 2 && zD == zM && zU == zM)
                    ? minmod_n<double>((double)sC.rho - r0C - ((double)sZD.rho - r0D), ((double)sZU.rho - r0U) - ((double)sC.rho - r0C)) : 0.0;
                double pfl = (zM == 0) ? 1.0e-7 : (zM == 1 ? P.tait.p_cav : P.strat.soil_p_cav);
                WzD.p = (RealType)fmax(pfl, p0fD + (dpC - 0.5 * sp_p));
                WzU.p = (RealType)fmax(pfl, p0fU + (dpC + 0.5 * sp_p));
                if (aC < 1.0e-6) {
                    WzD.rho = (RealType)fmax(1.0e-7, r0fD + ((double)sC.rho - r0C - 0.5 * sp_r));
                    WzU.rho = (RealType)fmax(1.0e-7, r0fU + ((double)sC.rho - r0C + 0.5 * sp_r));
                }
                WzD.E = (RealType)evalTotalEnergyDoubleGPU<IsMultiMaterial>(P, WzD.rho, WzD.ux, WzD.uy, WzD.uz, WzD.p, WzD.alpha1, WzD.alpha2, WzD.arho1, WzD.arho2, z_c);
                WzU.E = (RealType)evalTotalEnergyDoubleGPU<IsMultiMaterial>(P, WzU.rho, WzU.ux, WzU.uy, WzU.uz, WzU.p, WzU.alpha1, WzU.alpha2, WzU.arho1, WzU.arho2, z_c);
            }
        }
        RealType hdt_dx = (RealType)0.5 * dt * invDx;
        RealType u_rho = sC.rho - hdt_dx * ((WxR.rho*WxR.ux - WxL.rho*WxL.ux) + (WyT.rho*WyT.uy - WyB.rho*WyB.uy) + (WzU.rho*WzU.uz - WzD.rho*WzD.uz));
        RealType u_rx  = sC.rho*sC.ux - hdt_dx * ((WxR.rho*WxR.ux*WxR.ux + WxR.p - WxL.rho*WxL.ux*WxL.ux - WxL.p) + (WyT.rho*WyT.uy*WyT.ux - WyB.rho*WyB.uy*WyB.ux) + (WzU.rho*WzU.uz*WzU.ux - WzD.rho*WzD.uz*WzD.ux)) + (RealType)0.5 * dt * sC.rho * gx_eff;
        RealType u_ry  = sC.rho*sC.uy - hdt_dx * ((WxR.rho*WxR.ux*WxR.uy - WxL.rho*WxL.ux*WxL.uy) + (WyT.rho*WyT.uy*WyT.uy + WyT.p - WyB.rho*WyB.uy*WyB.uy - WyB.p) + (WzU.rho*WzU.uz*WzU.uy - WzD.rho*WzD.uz*WzD.uy)) + (RealType)0.5 * dt * sC.rho * gy_eff;
        RealType u_rz  = sC.rho*sC.uz - hdt_dx * ((WxR.rho*WxR.ux*WxR.uz - WxL.rho*WxL.ux*WxL.uz) + (WyT.rho*WyT.uy*WyT.uz - WyB.rho*WyB.uy*WyB.uz) + (WzU.rho*WzU.uz*WzU.uz + WzU.p - WzD.rho*WzD.uz*WzD.uz - WzD.p)) + (RealType)0.5 * dt * sC.rho * gz_eff;
        RealType E0 = (RealType)evalTotalEnergyDoubleGPU<IsMultiMaterial>(P, sC.rho, sC.ux, sC.uy, sC.uz, sC.p, sC.alpha1, sC.alpha2, sC.arho1, sC.arho2, z_c);
        RealType u_E = E0 - hdt_dx * ((WxR.ux*(WxR.E + WxR.p) - WxL.ux*(WxL.E + WxL.p)) + (WyT.uy*(WyT.E + WyT.p) - WyB.uy*(WyB.E + WyB.p)) + (WzU.uz*(WzU.E + WzU.p) - WzD.uz*(WzD.E + WzD.p)))
                       + (RealType)0.5 * dt * sC.rho * (sC.ux * gx_eff + sC.uy * gy_eff + sC.uz * gz_eff);
        u_rho = fmax((RealType)1e-8, u_rho);
        auto& out = d_out[t];
        out.rho[c] = u_rho; out.ux[c] = u_rx / u_rho; out.uy[c] = u_ry / u_rho; out.uz[c] = u_rz / u_rho;
        double a1 = 0.0, a2 = 0.0, ar1 = 0.0, ar2 = 0.0;
        if constexpr (IsMultiMaterial) {
            RealType div_u = (WxR.ux - WxL.ux) + (WyT.uy - WyB.uy) + (WzU.uz - WzD.uz);
            RealType ua1 = sC.alpha1 - hdt_dx * ((WxR.alpha1*WxR.ux - WxL.alpha1*WxL.ux) + (WyT.alpha1*WyT.uy - WyB.alpha1*WyB.uy) + (WzU.alpha1*WzU.uz - WzD.alpha1*WzD.uz)) + hdt_dx * sC.alpha1 * div_u;
            RealType ua2 = sC.alpha2 - hdt_dx * ((WxR.alpha2*WxR.ux - WxL.alpha2*WxL.ux) + (WyT.alpha2*WyT.uy - WyB.alpha2*WyB.uy) + (WzU.alpha2*WzU.uz - WzD.alpha2*WzD.uz)) + hdt_dx * sC.alpha2 * div_u;
            RealType uar1 = sC.arho1 - hdt_dx * ((WxR.arho1*WxR.ux - WxL.arho1*WxL.ux) + (WyT.arho1*WyT.uy - WyB.arho1*WyB.uy) + (WzU.arho1*WzU.uz - WzD.arho1*WzD.uz));
            RealType uar2 = sC.arho2 - hdt_dx * ((WxR.arho2*WxR.ux - WxL.arho2*WxL.ux) + (WyT.arho2*WyT.uy - WyB.arho2*WyB.uy) + (WzU.arho2*WzU.uz - WzD.arho2*WzD.uz));
            a1 = fmax(0.0, fmin(1.0, (double)ua1)); a2 = fmax(0.0, fmin(1.0 - a1, (double)ua2));
            ar1 = fmax(0.0, fmin((double)u_rho, (double)uar1)); ar2 = fmax(0.0, fmin((double)u_rho - ar1, (double)uar2));
            out.alpha1[c] = (RealType)a1; out.alpha2[c] = (RealType)a2;
            out.arho1[c]  = (RealType)ar1; out.arho2[c] = (RealType)ar2;
        }
        double p_pr = evalPressureDoubleGPU<IsMultiMaterial>(P, u_rho, u_rx, u_ry, u_rz, u_E, a1, a2, ar1, ar2, z_c);
        out.p[c] = P.strat.enabled ? (RealType)p_pr : fmax((RealType)1e-7, (RealType)p_pr);
        return;
    }

    const bool sol_x = near_bnd && (isSolidCellNestedGPU(P, d_geom, gx - 1, gy, gz) || isSolidCellNestedGPU(P, d_geom, gx + 1, gy, gz));
    const bool sol_y = near_bnd && (isSolidCellNestedGPU(P, d_geom, gx, gy - 1, gz) || isSolidCellNestedGPU(P, d_geom, gx, gy + 1, gz));
    const bool sol_z = near_bnd && (isSolidCellNestedGPU(P, d_geom, gx, gy, gz - 1) || isSolidCellNestedGPU(P, d_geom, gx, gy, gz + 1));

    NestedCellStateGPU<RealType, IsMultiMaterial> dx{}, dy{}, dz{};
    if (sol_x) { dx.p = sC.rho * gx_eff; }
    else {
        dx.rho = slp(sXL.rho, sC.rho, sXR.rho); dx.ux = slp(sXL.ux, sC.ux, sXR.ux);
        dx.uy  = slp(sXL.uy,  sC.uy,  sXR.uy);  dx.uz = slp(sXL.uz, sC.uz, sXR.uz);
        dx.p   = slp(sXL.p,   sC.p,   sXR.p);
        if constexpr (IsMultiMaterial) {
            dx.alpha1 = slp(sXL.alpha1, sC.alpha1, sXR.alpha1); dx.alpha2 = slp(sXL.alpha2, sC.alpha2, sXR.alpha2);
            dx.arho1  = slp(sXL.arho1,  sC.arho1,  sXR.arho1);  dx.arho2  = slp(sXL.arho2,  sC.arho2,  sXR.arho2);
        }
    }
    if (sol_y) { dy.p = sC.rho * gy_eff; }
    else {
        dy.rho = slp(sYB.rho, sC.rho, sYT.rho); dy.ux = slp(sYB.ux, sC.ux, sYT.ux);
        dy.uy  = slp(sYB.uy,  sC.uy,  sYT.uy);  dy.uz = slp(sYB.uz, sC.uz, sYT.uz);
        dy.p   = slp(sYB.p,   sC.p,   sYT.p);
        if constexpr (IsMultiMaterial) {
            dy.alpha1 = slp(sYB.alpha1, sC.alpha1, sYT.alpha1); dy.alpha2 = slp(sYB.alpha2, sC.alpha2, sYT.alpha2);
            dy.arho1  = slp(sYB.arho1,  sC.arho1,  sYT.arho1);  dy.arho2  = slp(sYB.arho2,  sC.arho2,  sYT.arho2);
        }
    }
    if (sol_z) { dz.p = sC.rho * gz_eff; }
    else {
        dz.rho = slp(sZD.rho, sC.rho, sZU.rho); dz.ux = slp(sZD.ux, sC.ux, sZU.ux);
        dz.uy  = slp(sZD.uy,  sC.uy,  sZU.uy);  dz.uz = slp(sZD.uz, sC.uz, sZU.uz);
        if (P.strat.enabled) {
            const double z_dom_lo = P.root_zmin + 0.5 * (P.dx * static_cast<double>(P.cumulative_ratio));
            const double z_dom_hi = P.root_zmax - 0.5 * (P.dx * static_cast<double>(P.cumulative_ratio));
            double aD = 0.0, aC = 0.0, aU = 0.0;
            if constexpr (IsMultiMaterial) { aD = sZD.alpha1 + sZD.alpha2; aC = sC.alpha1 + sC.alpha2; aU = sZU.alpha1 + sZU.alpha2; }
            int zD = classifyStratifiedZoneExactGPU(P.strat, z_c - P.dx, z_dom_lo, z_dom_hi, aD, sZD.rho);
            int zM = classifyStratifiedZoneExactGPU(P.strat, z_c,        z_dom_lo, z_dom_hi, aC, sC.rho);
            int zU = classifyStratifiedZoneExactGPU(P.strat, z_c + P.dx, z_dom_lo, z_dom_hi, aU, sZU.rho);
            if (zM >= 0 && zD >= 0 && zU >= 0) {
                double p0D, r0D, p0C, r0C, p0U, r0U;
                evalStratifiedZoneRefExactGPU(P.strat, P.gravity_z, z_c - P.dx, zD, p0D, r0D);
                evalStratifiedZoneRefExactGPU(P.strat, P.gravity_z, z_c,        zM, p0C, r0C);
                evalStratifiedZoneRefExactGPU(P.strat, P.gravity_z, z_c + P.dx, zU, p0U, r0U);
                if (zM == zD && zM == zU) {
                    dz.rho = slp((RealType)((double)sZD.rho - r0D), (RealType)((double)sC.rho - r0C), (RealType)((double)sZU.rho - r0U))
                             + (RealType)((r0U - r0D) * 0.5 * (double)invDx);
                } else {
                    double pCm, rCm, pCp, rCp;
                    evalStratifiedZoneRefExactGPU(P.strat, P.gravity_z, z_c - 0.5 * P.dx, zM, pCm, rCm);
                    evalStratifiedZoneRefExactGPU(P.strat, P.gravity_z, z_c + 0.5 * P.dx, zM, pCp, rCp);
                    dz.rho = (RealType)((rCp - rCm) * (double)invDx);
                }
                dz.p = slp((RealType)((double)sZD.p - p0D), (RealType)((double)sC.p - p0C), (RealType)((double)sZU.p - p0U)) + sC.rho * gz_eff;
            } else {
                dz.p = slp(sZD.p, sC.p, sZU.p);
            }
        } else if (P.has_gravity) {
            RealType dph = sC.rho * gz_eff;
            RealType dpL = (sC.p - sZD.p) * invDx - dph, dpR = (sZU.p - sC.p) * invDx - dph;
            dz.p = dph + (use_mm ? minmod_n(dpL, dpR) : vanleer_n(dpL, dpR));
        } else {
            dz.p = slp(sZD.p, sC.p, sZU.p);
        }
        if constexpr (IsMultiMaterial) {
            dz.alpha1 = slp(sZD.alpha1, sC.alpha1, sZU.alpha1); dz.alpha2 = slp(sZD.alpha2, sC.alpha2, sZU.alpha2);
            dz.arho1  = slp(sZD.arho1,  sC.arho1,  sZU.arho1);  dz.arho2  = slp(sZD.arho2,  sC.arho2,  sZU.arho2);
        }
    }

    NestedCellStateGPU<RealType, IsMultiMaterial> dW{};
    computeNestedTimeDerivStepGPU<RealType, IsMultiMaterial>(P, sC, dx, dy, dz, z_c, dW);

    auto& out = d_out[t];
    if (!is_ader3_pass2) {
        if (d_dW_dt) {
            d_dW_dt[t].rho[c] = dW.rho; d_dW_dt[t].ux[c] = dW.ux; d_dW_dt[t].uy[c] = dW.uy; d_dW_dt[t].uz[c] = dW.uz; d_dW_dt[t].p[c] = dW.p;
            if constexpr (IsMultiMaterial) {
                d_dW_dt[t].alpha1[c] = dW.alpha1; d_dW_dt[t].alpha2[c] = dW.alpha2;
                d_dW_dt[t].arho1[c]  = dW.arho1;  d_dW_dt[t].arho2[c]  = dW.arho2;
            }
        }
        out.rho[c] = fmax((RealType)1e-7, sC.rho + (RealType)0.5 * dt * dW.rho);
        out.ux[c]  = sC.ux + (RealType)0.5 * dt * dW.ux;
        out.uy[c]  = sC.uy + (RealType)0.5 * dt * dW.uy;
        out.uz[c]  = sC.uz + (RealType)0.5 * dt * dW.uz;
        RealType p_pr = sC.p + (RealType)0.5 * dt * dW.p;
        out.p[c]   = P.strat.enabled ? p_pr : fmax((RealType)1e-7, p_pr);
        if constexpr (IsMultiMaterial) {
            out.alpha1[c] = fmax((RealType)0.0, fmin((RealType)1.0, sC.alpha1 + (RealType)0.5 * dt * dW.alpha1));
            out.alpha2[c] = fmax((RealType)0.0, fmin((RealType)1.0 - out.alpha1[c], sC.alpha2 + (RealType)0.5 * dt * dW.alpha2));
            out.arho1[c]  = fmax((RealType)0.0, fmin(out.rho[c], sC.arho1 + (RealType)0.5 * dt * dW.arho1));
            out.arho2[c]  = fmax((RealType)0.0, fmin(out.rho[c] - out.arho1[c], sC.arho2 + (RealType)0.5 * dt * dW.arho2));
        }
    } else {
        const auto& so = d_states_orig[t];
        const auto& dw0 = d_dW_dt[t];
        const RealType c0 = (RealType)(1.0 / 6.0), c1 = (RealType)(1.0 / 3.0);
        out.rho[c] = fmax((RealType)1e-7, so.rho[c] + dt * (c0 * dw0.rho[c] + c1 * dW.rho));
        out.ux[c]  = so.ux[c] + dt * (c0 * dw0.ux[c] + c1 * dW.ux);
        out.uy[c]  = so.uy[c] + dt * (c0 * dw0.uy[c] + c1 * dW.uy);
        out.uz[c]  = so.uz[c] + dt * (c0 * dw0.uz[c] + c1 * dW.uz);
        RealType p_pr = so.p[c] + dt * (c0 * dw0.p[c] + c1 * dW.p);
        out.p[c]   = P.strat.enabled ? p_pr : fmax((RealType)1e-7, p_pr);
        if constexpr (IsMultiMaterial) {
            out.alpha1[c] = fmax((RealType)0.0, fmin((RealType)1.0, so.alpha1[c] + dt * (c0 * dw0.alpha1[c] + c1 * dW.alpha1)));
            out.alpha2[c] = fmax((RealType)0.0, fmin((RealType)1.0 - out.alpha1[c], so.alpha2[c] + dt * (c0 * dw0.alpha2[c] + c1 * dW.alpha2)));
            out.arho1[c]  = fmax((RealType)0.0, fmin(out.rho[c], so.arho1[c] + dt * (c0 * dw0.arho1[c] + c1 * dW.arho1)));
            out.arho2[c]  = fmax((RealType)0.0, fmin(out.rho[c] - out.arho1[c], so.arho2[c] + dt * (c0 * dw0.arho2[c] + c1 * dW.arho2)));
        }
    }
}

template <typename RealType, bool IsMultiMaterial>
__global__ void gather_coarse_reg_faces_kernel_3d(
    GPUNestedPatchParams3D P,
    const PrimitivePredictorTile3D<RealType, IsMultiMaterial>* __restrict__ d_pred,
    const PrimitiveTile3D<RealType, IsMultiMaterial>* __restrict__ d_orig,
    const GeometryTile3D* __restrict__ d_geom,
    const uint8_t* __restrict__ d_active_tiles,
    const GPURootStepArgs3D* __restrict__ d_step_args,
    double dt_scale,
    const GPUCoarseRegFaceDesc3D* __restrict__ d_descs,
    int num_descs
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_descs) return;
    const auto d = d_descs[idx];
    int pt = (d.qx >> 3) + (d.qy >> 3) * P.ntx + (d.qz >> 3) * P.ntx * P.nty;
    int pc = (d.qx & 7) + ((d.qy & 7) << 3) + ((d.qz & 7) << 6);
    if (!d_active_tiles[pt]) return;
    if (d_geom && P.has_loaded_geom && d_geom[pt].cells[pc].is_boundary) return;

    const double dt_d = d_step_args->dt_root * dt_scale;
    const RealType dt_dx = (RealType)(dt_d / P.dx);
    constexpr int NC = IsMultiMaterial ? 10 : 5;
    RealType flx[NC];
    evalNestedFaceFluxGPU<RealType, IsMultiMaterial>(
        P, d_pred, d_orig, d_geom, d.gx_L, d.gy_L, d.gz_L, d.gx_R, d.gy_R, d.gz_R, d.dir, d.qx, d.qy, d.qz, dt_dx, flx);

    const double scale = d.signed_area_scale * dt_d;
    #pragma unroll
    for (int v = 0; v < NC; ++v) d.d_delta_F_slot[v] += scale * (double)flx[v];
    *d.d_recorded_slot = 1;
}

template <typename RealType, bool IsMultiMaterial>
__global__ void gather_fine_reg_faces_kernel_3d(
    GPUNestedPatchParams3D P,
    const PrimitivePredictorTile3D<RealType, IsMultiMaterial>* __restrict__ d_pred,
    const PrimitiveTile3D<RealType, IsMultiMaterial>* __restrict__ d_orig,
    const GeometryTile3D* __restrict__ d_geom,
    const uint8_t* __restrict__ d_active_tiles,
    const GPURootStepArgs3D* __restrict__ d_step_args,
    double dt_scale,
    const GPUFineRegFaceDesc3D* __restrict__ d_descs,
    int num_descs
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_descs) return;
    const auto d = d_descs[idx];
    int ct = (d.qx >> 3) + (d.qy >> 3) * P.ntx + (d.qz >> 3) * P.ntx * P.nty;
    constexpr int NC = IsMultiMaterial ? 10 : 5;
    if (!d_active_tiles[ct]) {
        #pragma unroll
        for (int v = 0; v < NC; ++v) d.d_fine_slot[v] = 0.0;
        return;
    }

    const double dt_d = d_step_args->dt_root * dt_scale;
    const RealType dt_dx = (RealType)(dt_d / P.dx);
    RealType flx[NC];
    evalNestedFaceFluxGPU<RealType, IsMultiMaterial>(
        P, d_pred, d_orig, d_geom, d.gx_L, d.gy_L, d.gz_L, d.gx_R, d.gy_R, d.gz_R, d.dir, d.qx, d.qy, d.qz, dt_dx, flx);

    #pragma unroll
    for (int v = 0; v < NC; ++v) d.d_fine_slot[v] = (double)flx[v];
}

template <typename RealType, int Dir>
__device__ inline void evalSharedFusedDirNestedGPU(
    const GPUNestedPatchParams3D& P,
    const RealType sh_rho[12][12][13],
    const RealType sh_ux[12][12][13],
    const RealType sh_uy[12][12][13],
    const RealType sh_uz[12][12][13],
    const RealType sh_p[12][12][13],
    int lx, int ly, int lz,
    RealType* flxL, RealType* flxR
) {
    constexpr int d0 = (Dir == 0 ? 1 : 0);
    constexpr int d1 = (Dir == 1 ? 1 : 0);
    constexpr int d2 = (Dir == 2 ? 1 : 0);
    const int bx = lx + 2, by = ly + 2, bz = lz + 2;

    auto rec_pair = [&](const RealType s[12][12][13], RealType& vLL, RealType& vRL, RealType& vLR, RealType& vRR) {
        RealType v0 = s[bz - 2*d2][by - 2*d1][bx - 2*d0];
        RealType v1 = s[bz -   d2][by -   d1][bx -   d0];
        RealType v2 = s[bz       ][by       ][bx       ];
        RealType v3 = s[bz +   d2][by +   d1][bx +   d0];
        RealType v4 = s[bz + 2*d2][by + 2*d1][bx + 2*d0];
        if (P.spatial_order == 1) {
            vLL = v1; vRL = v2; vLR = v2; vRR = v3;
        } else if (P.spatial_order == 3) {
            vLL = weno3_n(v0, v1, v2); vRL = weno3_n(v3, v2, v1);
            vLR = weno3_n(v1, v2, v3); vRR = weno3_n(v4, v3, v2);
        } else {
            RealType m1 = minmod_n(v1 - v0, v2 - v1);
            RealType m2 = minmod_n(v2 - v1, v3 - v2);
            RealType m3 = minmod_n(v3 - v2, v4 - v3);
            vLL = v1 + (RealType)0.5 * m1; vRL = v2 - (RealType)0.5 * m2;
            vLR = v2 + (RealType)0.5 * m2; vRR = v3 - (RealType)0.5 * m3;
        }
    };

    NestedCellStateGPU<RealType, false> sLL{}, sRL{}, sLR{}, sRR{};
    rec_pair(sh_rho, sLL.rho, sRL.rho, sLR.rho, sRR.rho);
    sLL.rho = fmax((RealType)1e-7, sLL.rho); sRL.rho = fmax((RealType)1e-7, sRL.rho);
    sLR.rho = fmax((RealType)1e-7, sLR.rho); sRR.rho = fmax((RealType)1e-7, sRR.rho);
    rec_pair(sh_ux, sLL.ux, sRL.ux, sLR.ux, sRR.ux);
    rec_pair(sh_uy, sLL.uy, sRL.uy, sLR.uy, sRR.uy);
    rec_pair(sh_uz, sLL.uz, sRL.uz, sLR.uz, sRR.uz);
    rec_pair(sh_p,  sLL.p,  sRL.p,  sLR.p,  sRR.p);
    sLL.p = fmax((RealType)1e-7, sLL.p); sRL.p = fmax((RealType)1e-7, sRL.p);
    sLR.p = fmax((RealType)1e-7, sLR.p); sRR.p = fmax((RealType)1e-7, sRR.p);

    const RealType gamma_r = (RealType)P.gamma;
    const RealType inv_gm1 = (RealType)1.0 / (gamma_r - (RealType)1.0);
    auto set_E = [&](NestedCellStateGPU<RealType, false>& s) {
        s.E = s.p * inv_gm1 + (RealType)0.5 * s.rho * (s.ux*s.ux + s.uy*s.uy + s.uz*s.uz);
    };
    set_E(sLL); set_E(sRL); set_E(sLR); set_E(sRR);

    auto rie = [&](const NestedCellStateGPU<RealType, false>& sL,
                   const NestedCellStateGPU<RealType, false>& sR,
                   RealType* flx) {
        RealType aL = sqrt(gamma_r * fmax((RealType)1e-7, sL.p) / fmax((RealType)1e-7, sL.rho));
        RealType aR = sqrt(gamma_r * fmax((RealType)1e-7, sR.p) / fmax((RealType)1e-7, sR.rho));
        RealType uL = (Dir == 0) ? sL.ux : (Dir == 1 ? sL.uy : sL.uz);
        RealType uR = (Dir == 0) ? sR.ux : (Dir == 1 ? sR.uy : sR.uz);
        if (P.flux_scheme_id == 1) {
            RealType a_half = (RealType)0.5 * (aL + aR);
            RealType ML = uL / a_half, MR = uR / a_half;
            const RealType alpha = (RealType)(3.0 / 16.0), beta = (RealType)(1.0 / 8.0);
            RealType MpL = (fabs(ML) <= (RealType)1.0)
                ? ((RealType)0.25 * (ML + (RealType)1.0) * (ML + (RealType)1.0) + beta * (ML*ML - (RealType)1.0) * (ML*ML - (RealType)1.0))
                : ((RealType)0.5 * (ML + fabs(ML)));
            RealType MmR = (fabs(MR) <= (RealType)1.0)
                ? ((RealType)-0.25 * (MR - (RealType)1.0) * (MR - (RealType)1.0) - beta * (MR*MR - (RealType)1.0) * (MR*MR - (RealType)1.0))
                : ((RealType)0.5 * (MR - fabs(MR)));
            RealType PpL = (fabs(ML) <= (RealType)1.0)
                ? ((RealType)0.25 * (ML + (RealType)1.0) * (ML + (RealType)1.0) * ((RealType)2.0 - ML) + alpha * ML * (ML*ML - (RealType)1.0) * (ML*ML - (RealType)1.0))
                : ((ML >= (RealType)0.0) ? (RealType)1.0 : (RealType)0.0);
            RealType PmR = (fabs(MR) <= (RealType)1.0)
                ? ((RealType)0.25 * (MR - (RealType)1.0) * (MR - (RealType)1.0) * ((RealType)2.0 + MR) - alpha * MR * (MR*MR - (RealType)1.0) * (MR*MR - (RealType)1.0))
                : ((MR < (RealType)0.0) ? (RealType)1.0 : (RealType)0.0);
            RealType M_half_unmod = MpL + MmR;
            RealType p_half_unmod = PpL * sL.p + PmR * sR.p;
            RealType M_bar_sq = (sL.ux*sL.ux + sL.uy*sL.uy + sL.uz*sL.uz + sR.ux*sR.ux + sR.uy*sR.uy + sR.uz*sR.uz) / ((RealType)2.0 * a_half * a_half);
            RealType Mo = sqrt(fmin((RealType)1.0, fmax(M_bar_sq, (RealType)1.0e-6)));
            RealType fa_Mo = Mo * ((RealType)2.0 - Mo);
            RealType fa = (M_bar_sq < (RealType)1.0) ? ((RealType)1.0 - M_bar_sq) : (RealType)0.0;
            RealType rho_half = (RealType)0.5 * (sL.rho + sR.rho);
            RealType dp_wave = sR.p - sL.p;
            RealType p_scale = fmin(sL.p, sR.p);
            RealType dp_rel = (p_scale > (RealType)1e-6) ? (fabs(dp_wave) / p_scale) : (RealType)0.0;
            RealType shock_sense = (dp_rel > (RealType)0.2) ? ((RealType)1.0 / ((RealType)1.0 + dp_rel * dp_rel)) : (RealType)1.0;
            RealType Kp = (RealType)0.25 * fa * shock_sense;
            RealType Ku = (RealType)0.75 * fa_Mo * shock_sense;
            if (Dir == 2 && P.has_gravity && fabs(uL) < (RealType)1e-3 && fabs(uR) < (RealType)1e-3) Kp = (RealType)0.0;
            RealType M_half = M_half_unmod - Kp * dp_wave / fmax((RealType)1e-6, rho_half * a_half * a_half);
            RealType p_half = fmax((RealType)0.0, p_half_unmod - Ku * PpL * PmR * rho_half * a_half * (uR - uL));
            RealType vn_f = M_half * a_half;
            const auto& upw = (M_half >= (RealType)0.0) ? sL : sR;
            flx[0] = vn_f * upw.rho;
            flx[1] = vn_f * upw.rho * upw.ux + (Dir == 0 ? p_half : (RealType)0.0);
            flx[2] = vn_f * upw.rho * upw.uy + (Dir == 1 ? p_half : (RealType)0.0);
            flx[3] = vn_f * upw.rho * upw.uz + (Dir == 2 ? p_half : (RealType)0.0);
            flx[4] = vn_f * (upw.E + upw.p);
        } else {
            RealType s_max = fmax(fabs(uL) + aL, fabs(uR) + aR);
            flx[0] = (RealType)0.5 * (sL.rho * uL + sR.rho * uR - s_max * (sR.rho - sL.rho));
            flx[1] = (RealType)0.5 * ((sL.rho * uL * sL.ux + (Dir == 0 ? sL.p : (RealType)0.0)) +
                                      (sR.rho * uR * sR.ux + (Dir == 0 ? sR.p : (RealType)0.0)) -
                                      s_max * (sR.rho * sR.ux - sL.rho * sL.ux));
            flx[2] = (RealType)0.5 * ((sL.rho * uL * sL.uy + (Dir == 1 ? sL.p : (RealType)0.0)) +
                                      (sR.rho * uR * sR.uy + (Dir == 1 ? sR.p : (RealType)0.0)) -
                                      s_max * (sR.rho * sR.uy - sL.rho * sL.uy));
            flx[3] = (RealType)0.5 * ((sL.rho * uL * sL.uz + (Dir == 2 ? sL.p : (RealType)0.0)) +
                                      (sR.rho * uR * sR.uz + (Dir == 2 ? sR.p : (RealType)0.0)) -
                                      s_max * (sR.rho * sR.uz - sL.rho * sL.uz));
            flx[4] = (RealType)0.5 * (uL * (sL.E + sL.p) + uR * (sR.E + sR.p) - s_max * (sR.E - sL.E));
        }
    };
    rie(sLL, sRL, flxL);
    rie(sLR, sRR, flxR);
}

__global__ void __launch_bounds__(512) advance_interior_shared_fp32_ideal_kernel_3d(
    int nx, int ny, int nz, int ntx, int nty, int total_tiles, int G,
    int bc0, int bc1, int bc2, int bc3, int bc4, int bc5,
    int spatial_order, int flux_scheme_id, int has_gravity,
    float inv_dx, float gamma_f, float gxv, float gyv, float gzv,
    const PrimitivePredictorTile3D<float, false>* __restrict__ d_pred,
    ConservativeTile3D<float, false>* __restrict__ d_U,
    const uint8_t* __restrict__ d_active_tiles,
    const GPURootStepArgs3D* __restrict__ d_step_args,
    float dt_scale_f
) {
    int t = blockIdx.x;
    if (t >= total_tiles || !d_active_tiles[t]) return;
    int tx = t % ntx, ty = (t / ntx) % nty, tz = t / (ntx * nty);
    int c = threadIdx.x;
    int lx = c & 7, ly = (c >> 3) & 7, lz = c >> 6;
    int gx = tx * 8 + lx, gy = ty * 8 + ly, gz = tz * 8 + lz;

    __shared__ float sh_rho[12][12][13];
    __shared__ float sh_ux[12][12][13];
    __shared__ float sh_uy[12][12][13];
    __shared__ float sh_uz[12][12][13];
    __shared__ float sh_p[12][12][13];

    sh_rho[lz + 2][ly + 2][lx + 2] = __ldg(&d_pred[t].rho[c]);
    sh_ux[lz + 2][ly + 2][lx + 2]  = __ldg(&d_pred[t].ux[c]);
    sh_uy[lz + 2][ly + 2][lx + 2]  = __ldg(&d_pred[t].uy[c]);
    sh_uz[lz + 2][ly + 2][lx + 2]  = __ldg(&d_pred[t].uz[c]);
    sh_p[lz + 2][ly + 2][lx + 2]   = __ldg(&d_pred[t].p[c]);

    #pragma unroll 4
    for (int idx = c; idx < 1728; idx += 512) {
        int lz_sh = idx / 144;
        int ly_sh = (idx % 144) / 12;
        int lx_sh = idx % 12;
        if (lz_sh >= 2 && lz_sh < 10 && ly_sh >= 2 && ly_sh < 10 && lx_sh >= 2 && lx_sh < 10) continue;
        int x = tx * 8 - 2 + lx_sh, y = ty * 8 - 2 + ly_sh, z = tz * 8 - 2 + lz_sh;
        float sx = 1.0f, sy = 1.0f, sz = 1.0f;
        if (x < 0)       { x = (bc0 == 0) ? min(nx - 1, -1 - x) : 0;        if (bc0 == 0) sx = -1.0f; }
        else if (x >= nx){ x = (bc1 == 0) ? max(0, 2 * nx - 1 - x) : nx - 1; if (bc1 == 0) sx = -1.0f; }
        if (y < 0)       { y = (bc2 == 0) ? min(ny - 1, -1 - y) : 0;        if (bc2 == 0) sy = -1.0f; }
        else if (y >= ny){ y = (bc3 == 0) ? max(0, 2 * ny - 1 - y) : ny - 1; if (bc3 == 0) sy = -1.0f; }
        if (z < 0)       { z = (bc4 == 0) ? min(nz - 1, -1 - z) : 0;        if (bc4 == 0) sz = -1.0f; }
        else if (z >= nz){ z = (bc5 == 0) ? max(0, 2 * nz - 1 - z) : nz - 1; if (bc5 == 0) sz = -1.0f; }
        int st_i = (x >> 3) + (y >> 3) * ntx + (z >> 3) * ntx * nty;
        int sc_i = (x & 7) + ((y & 7) << 3) + ((z & 7) << 6);
        sh_rho[lz_sh][ly_sh][lx_sh] = __ldg(&d_pred[st_i].rho[sc_i]);
        sh_ux[lz_sh][ly_sh][lx_sh]  = sx * __ldg(&d_pred[st_i].ux[sc_i]);
        sh_uy[lz_sh][ly_sh][lx_sh]  = sy * __ldg(&d_pred[st_i].uy[sc_i]);
        sh_uz[lz_sh][ly_sh][lx_sh]  = sz * __ldg(&d_pred[st_i].uz[sc_i]);
        sh_p[lz_sh][ly_sh][lx_sh]   = __ldg(&d_pred[st_i].p[sc_i]);
    }
    __syncthreads();

    if (gx < G || gx >= nx - G || gy < G || gy >= ny - G || gz < G || gz >= nz - G) return;

    GPUNestedPatchParams3D P_min{};
    P_min.spatial_order = spatial_order;
    P_min.flux_scheme_id = flux_scheme_id;
    P_min.has_gravity = (uint8_t)has_gravity;
    P_min.gamma = (double)gamma_f;

    const float dt = (float)d_step_args->dt_root * dt_scale_f;
    const float dt_dx = dt * inv_dx;
    float du0 = 0.0f, du1 = 0.0f, du2 = 0.0f, du3 = 0.0f, du4 = 0.0f;
    {
        float fL[5], fR[5];
        evalSharedFusedDirNestedGPU<float, 0>(P_min, sh_rho, sh_ux, sh_uy, sh_uz, sh_p, lx, ly, lz, fL, fR);
        du0 += fR[0] - fL[0]; du1 += fR[1] - fL[1]; du2 += fR[2] - fL[2]; du3 += fR[3] - fL[3]; du4 += fR[4] - fL[4];
    }
    {
        float fL[5], fR[5];
        evalSharedFusedDirNestedGPU<float, 1>(P_min, sh_rho, sh_ux, sh_uy, sh_uz, sh_p, lx, ly, lz, fL, fR);
        du0 += fR[0] - fL[0]; du1 += fR[1] - fL[1]; du2 += fR[2] - fL[2]; du3 += fR[3] - fL[3]; du4 += fR[4] - fL[4];
    }
    {
        float fL[5], fR[5];
        evalSharedFusedDirNestedGPU<float, 2>(P_min, sh_rho, sh_ux, sh_uy, sh_uz, sh_p, lx, ly, lz, fL, fR);
        du0 += fR[0] - fL[0]; du1 += fR[1] - fL[1]; du2 += fR[2] - fL[2]; du3 += fR[3] - fL[3]; du4 += fR[4] - fL[4];
    }

    auto& u = d_U[t];
    u.rho[c]   -= dt_dx * du0;
    u.rhoux[c] -= dt_dx * du1;
    u.rhouy[c] -= dt_dx * du2;
    u.rhouz[c] -= dt_dx * du3;
    u.E[c]     -= dt_dx * du4;
    if (has_gravity) {
        u.rhoux[c] += dt * u.rho[c] * gxv;
        u.rhouy[c] += dt * u.rho[c] * gyv;
        u.rhouz[c] += dt * u.rho[c] * gzv;
        u.E[c]     += dt * (u.rhoux[c] * gxv + u.rhouy[c] * gyv + u.rhouz[c] * gzv);
    }
}

template <typename RealType, bool IsMultiMaterial>
__global__ void __launch_bounds__(512) advance_interior_flux_grav_kernel_3d(
    GPUNestedPatchParams3D P,
    const PrimitivePredictorTile3D<RealType, IsMultiMaterial>* __restrict__ d_pred,
    const PrimitiveTile3D<RealType, IsMultiMaterial>* __restrict__ d_orig,
    ConservativeTile3D<RealType, IsMultiMaterial>* __restrict__ d_U,
    const GeometryTile3D* __restrict__ d_geom,
    const uint8_t* __restrict__ d_active_tiles,
    const GPURootStepArgs3D* __restrict__ d_step_args,
    double dt_scale
) {
    int t = blockIdx.x;
    if (t >= P.total_tiles || !d_active_tiles[t]) return;
    int tx = t % P.ntx, ty = (t / P.ntx) % P.nty, tz = t / (P.ntx * P.nty);
    int c = threadIdx.x;
    int lx = c & 7, ly = (c >> 3) & 7, lz = c >> 6;
    int gx = tx * 8 + lx, gy = ty * 8 + ly, gz = tz * 8 + lz;
    const int G = P.ghost_margin;

    if (gx < G || gx >= P.nx - G || gy < G || gy >= P.ny - G || gz < G || gz >= P.nz - G) return;
    if (d_geom && P.has_loaded_geom && d_geom[t].cells[c].is_boundary) return;

    const RealType dt = (RealType)(d_step_args->dt_root * dt_scale);
    const RealType dt_dx = dt / (RealType)P.dx;
    constexpr int NC = IsMultiMaterial ? 10 : 5;
    RealType fxL[NC], fxR[NC], fyB[NC], fyT[NC], fzD[NC], fzU[NC];

    evalNestedFaceFluxGPU<RealType, IsMultiMaterial>(P, d_pred, d_orig, d_geom, gx - 1, gy, gz, gx,     gy, gz, 0, gx, gy, gz, dt_dx, fxL);
    evalNestedFaceFluxGPU<RealType, IsMultiMaterial>(P, d_pred, d_orig, d_geom, gx,     gy, gz, gx + 1, gy, gz, 0, gx, gy, gz, dt_dx, fxR);
    evalNestedFaceFluxGPU<RealType, IsMultiMaterial>(P, d_pred, d_orig, d_geom, gx, gy - 1, gz, gx, gy,     gz, 1, gx, gy, gz, dt_dx, fyB);
    evalNestedFaceFluxGPU<RealType, IsMultiMaterial>(P, d_pred, d_orig, d_geom, gx, gy,     gz, gx, gy + 1, gz, 1, gx, gy, gz, dt_dx, fyT);
    evalNestedFaceFluxGPU<RealType, IsMultiMaterial>(P, d_pred, d_orig, d_geom, gx, gy, gz - 1, gx, gy, gz,     2, gx, gy, gz, dt_dx, fzD);
    evalNestedFaceFluxGPU<RealType, IsMultiMaterial>(P, d_pred, d_orig, d_geom, gx, gy, gz,     gx, gy, gz + 1, 2, gx, gy, gz, dt_dx, fzU);

    auto& u = d_U[t];
    u.rho[c]   -= dt_dx * (fxR[0] - fxL[0] + fyT[0] - fyB[0] + fzU[0] - fzD[0]);
    u.rhoux[c] -= dt_dx * (fxR[1] - fxL[1] + fyT[1] - fyB[1] + fzU[1] - fzD[1]);
    u.rhouy[c] -= dt_dx * (fxR[2] - fxL[2] + fyT[2] - fyB[2] + fzU[2] - fzD[2]);
    u.rhouz[c] -= dt_dx * (fxR[3] - fxL[3] + fyT[3] - fyB[3] + fzU[3] - fzD[3]);
    u.E[c]     -= dt_dx * (fxR[4] - fxL[4] + fyT[4] - fyB[4] + fzU[4] - fzD[4]);

    if constexpr (IsMultiMaterial) {
        RealType a1_p = d_pred[t].alpha1[c], a2_p = d_pred[t].alpha2[c];
        RealType div_u = (fxR[9] - fxL[9]) + (fyT[9] - fyB[9]) + (fzU[9] - fzD[9]);
        u.alpha1[c] += -dt_dx * (fxR[5] - fxL[5] + fyT[5] - fyB[5] + fzU[5] - fzD[5]) + dt_dx * a1_p * div_u;
        u.alpha2[c] += -dt_dx * (fxR[6] - fxL[6] + fyT[6] - fyB[6] + fzU[6] - fzD[6]) + dt_dx * a2_p * div_u;
        u.arho1[c]  -=  dt_dx * (fxR[7] - fxL[7] + fyT[7] - fyB[7] + fzU[7] - fzD[7]);
        u.arho2[c]  -=  dt_dx * (fxR[8] - fxL[8] + fyT[8] - fyB[8] + fzU[8] - fzD[8]);
    }

    const RealType gxv = (RealType)P.gravity_x, gyv = (RealType)P.gravity_y;
    const RealType gzv = (RealType)(P.strat.enabled ? P.strat.gravity_z : P.gravity_z);
    if (gxv != (RealType)0.0 || gyv != (RealType)0.0 || gzv != (RealType)0.0) {
        u.rhoux[c] += dt * u.rho[c] * gxv;
        u.rhouy[c] += dt * u.rho[c] * gyv;
        u.rhouz[c] += dt * u.rho[c] * gzv;
        u.E[c]     += dt * (u.rhoux[c] * gxv + u.rhouy[c] * gyv + u.rhouz[c] * gzv);
    }
}

template <typename RealType, bool IsMultiMaterial>
__global__ void __launch_bounds__(512) programmed_burn_nested_kernel_3d(
    GPUNestedPatchParams3D P,
    ConservativeTile3D<RealType, IsMultiMaterial>* __restrict__ d_U,
    const uint8_t* __restrict__ d_active_tiles,
    const uint8_t* __restrict__ d_covered_cells,
    const GPURootStepArgs3D* __restrict__ d_step_args,
    double dt_scale,
    double t_offset_scale
) {
    if constexpr (IsMultiMaterial) {
        int t = blockIdx.x;
        if (t >= P.total_tiles || !d_active_tiles[t]) return;
        int tx = t % P.ntx, ty = (t / P.ntx) % P.nty, tz = t / (P.ntx * P.nty);
        int c = threadIdx.x;
        int lx = c & 7, ly = (c >> 3) & 7, lz = c >> 6;
        int gx = tx * 8 + lx, gy = ty * 8 + ly, gz = tz * 8 + lz;
        const int G = P.ghost_margin;
        if (gx < G || gx >= P.nx - G || gy < G || gy >= P.ny - G || gz < G || gz >= P.nz - G) return;
        if (d_covered_cells && d_covered_cells[(size_t)t * 512 + c]) return;

        const RealType dt = (RealType)(d_step_args->dt_root * dt_scale);
        const RealType t_cur = (RealType)(d_step_args->t_root + d_step_args->dt_root * t_offset_scale);
        const RealType xc = (RealType)(P.xmin + (gx + 0.5) * P.dx);
        const RealType yc = (RealType)(P.ymin + (gy + 0.5) * P.dx);
        const RealType zc = (RealType)(P.zmin + (gz + 0.5) * P.dx);

        auto& u = d_U[t];
        RealType a1 = u.alpha1[c], a2 = u.alpha2[c], ar1 = u.arho1[c], ar2 = u.arho2[c];
        RealType dF = MultiMat::computeProgrammedBurn(
            t_cur, dt, xc, yc, zc,
            (RealType)P.det_vel, (RealType)P.det_start_time, (RealType)P.det_x, (RealType)P.det_y, (RealType)P.det_z,
            (RealType)P.dx, (RealType)P.products.rho0, a1, a2, ar1, ar2);
        u.alpha1[c] = a1; u.alpha2[c] = a2; u.arho1[c] = ar1; u.arho2[c] = ar2;
        if (P.det_energy > 0.0 && dF > (RealType)0.0) {
            u.E[c] += dF * (ar1 + ar2) * (RealType)P.det_energy;
        }
        if (P.afterburn.enabled) {
            RealType ar0 = (RealType)0.0;
            if (P.strat.enabled) {
                if ((double)zc > P.strat.water_surface_z && u.rho[c] < (RealType)300.0)
                    ar0 = fmax((RealType)0.0, u.rho[c] - ar1 - ar2);
            } else if (!P.is_water) {
                ar0 = fmax((RealType)0.0, u.rho[c] - ar1 - ar2);
            }
            RealType ke = (RealType)0.5 * (u.rhoux[c]*u.rhoux[c] + u.rhouy[c]*u.rhouy[c] + u.rhouz[c]*u.rhouz[c]) / fmax((RealType)1e-8, u.rho[c]);
            RealType vort = (RealType)0.0;
            if (lx > 0 && lx < 7 && ly > 0 && ly < 7 && lz > 0 && lz < 7) {
                auto ux_at = [&](int q) { return u.rhoux[q] / fmax((RealType)1e-8, u.rho[q]); };
                auto uy_at = [&](int q) { return u.rhouy[q] / fmax((RealType)1e-8, u.rho[q]); };
                auto uz_at = [&](int q) { return u.rhouz[q] / fmax((RealType)1e-8, u.rho[q]); };
                RealType i2dx = (RealType)(0.5 / P.dx);
                RealType wx = (uz_at(c + 8) - uz_at(c - 8) - (uy_at(c + 64) - uy_at(c - 64))) * i2dx;
                RealType wy = (ux_at(c + 64) - ux_at(c - 64) - (uz_at(c + 1) - uz_at(c - 1))) * i2dx;
                RealType wz = (uy_at(c + 1) - uy_at(c - 1) - (ux_at(c + 8) - ux_at(c - 8))) * i2dx;
                vort = sqrt(wx * wx + wy * wy + wz * wz);
            }
            RealType a1_ab = u.alpha1[c], ar1_ab = u.arho1[c];
            MultiMat::computeAfterburn(dt, t_cur, (RealType)P.charge_radius, (RealType)P.det_vel,
                                       P.afterburn, u.rho[c], a1_ab, ar1_ab, ar0, u.E[c], ke, vort);
            u.alpha1[c] = a1_ab; u.arho1[c] = ar1_ab;
        }
    }
}

template <typename RealType, bool IsMultiMaterial>
__device__ inline void recoverSingleCellEOSGPU(
    const GPUNestedPatchParams3D& P,
    PrimitiveTile3D<RealType, IsMultiMaterial>& s,
    ConservativeTile3D<RealType, IsMultiMaterial>& u,
    int c, double zc, bool clamp_mode_only
) {
    if constexpr (!IsMultiMaterial && sizeof(RealType) == 4) {
        if (!P.strat.enabled && !P.is_water) {
            float ur = u.rho[c], urx = u.rhoux[c], ury = u.rhouy[c], urz = u.rhouz[c], uE = u.E[c];
            const float gm1 = (float)P.gamma - 1.0f;
            if (isfinite(ur) && ur >= 1.0e-8f && isfinite(urx) && isfinite(ury) && isfinite(urz) && isfinite(uE)) {
                float inv_r = 1.0f / ur;
                float ux = urx * inv_r, uy = ury * inv_r, uz = urz * inv_r;
                float ke = 0.5f * ur * (ux * ux + uy * uy + uz * uz);
                float pv = gm1 * (uE - ke);
                if (isfinite(pv) && pv >= 1.0e-8f) {
                    s.rho[c] = ur; s.ux[c] = ux; s.uy[c] = uy; s.uz[c] = uz; s.p[c] = pv;
                    s.floor_status[c] = 0;
                    return;
                }
                if (clamp_mode_only && isfinite(pv)) {
                    pv = 1.0e-8f;
                    u.E[c] = pv / gm1 + ke;
                    s.rho[c] = ur; s.ux[c] = ux; s.uy[c] = uy; s.uz[c] = uz; s.p[c] = pv;
                    s.floor_status[c] = 1;
                    return;
                }
            }
            float fbr = (float)P.ambient_rho, fbp = (float)P.ambient_p;
            s.rho[c] = fbr; s.ux[c] = 0.0f; s.uy[c] = 0.0f; s.uz[c] = 0.0f; s.p[c] = fbp;
            s.floor_status[c] = 3;
            u.rho[c] = fbr; u.rhoux[c] = 0.0f; u.rhouy[c] = 0.0f; u.rhouz[c] = 0.0f; u.E[c] = fbp / gm1;
            return;
        }
    }

    double ur = (double)u.rho[c], urx = (double)u.rhoux[c], ury = (double)u.rhouy[c], urz = (double)u.rhouz[c], uE = (double)u.E[c];
    bool bad = !isfinite(ur) || ur < 1.0e-8 || !isfinite(urx) || !isfinite(ury) || !isfinite(urz) || !isfinite(uE);
    double a1 = 0.0, a2 = 0.0, ar1 = 0.0, ar2 = 0.0;
    if constexpr (IsMultiMaterial) {
        double raw_a1 = (double)u.alpha1[c], raw_a2 = (double)u.alpha2[c];
        double raw_r1 = (double)u.arho1[c],  raw_r2 = (double)u.arho2[c];
        bad = bad || !isfinite(raw_a1) || !isfinite(raw_a2) || !isfinite(raw_r1) || !isfinite(raw_r2);
    }

    const double z_dom_lo = P.root_zmin + 0.5 * (P.dx * static_cast<double>(P.cumulative_ratio));
    const double z_dom_hi = P.root_zmax - 0.5 * (P.dx * static_cast<double>(P.cumulative_ratio));
    const double z_cls = fmin(fmax(zc, z_dom_lo), fmax(z_dom_lo, z_dom_hi));

    auto p_floor_for = [&](double rho_v) -> double {
        if (P.strat.enabled) {
            if (rho_v > 1600.0 || (z_cls < P.strat.seabed_surface_z && rho_v > 500.0))
                return (P.strat.soil_p_cav != 0.0) ? P.strat.soil_p_cav : -1.0e5;
            if (z_cls <= P.strat.water_surface_z || rho_v >= 300.0)
                return P.tait.p_cav;
            return 1.0e-8;
        }
        return P.is_water ? P.tait.p_cav : 1.0e-8;
    };

    if (!bad) {
        double rho = fmax(1.0e-8, ur);
        bool clamped = (ur < 1.0e-8);
        if constexpr (IsMultiMaterial) {
            a1 = fmax(0.0, fmin(1.0, (double)u.alpha1[c]));
            a2 = fmax(0.0, fmin(1.0, (double)u.alpha2[c]));
            if (a1 + a2 > 1.0) { double sm = a1 + a2; a1 /= sm; a2 /= sm; }
            ar1 = fmax(0.0, fmin(rho, (double)u.arho1[c]));
            ar2 = fmax(0.0, fmin(rho, (double)u.arho2[c]));
            if (ar1 + ar2 > rho) { double sm = ar1 + ar2; ar1 = (ar1 / sm) * rho; ar2 = (ar2 / sm) * rho; }
            u.alpha1[c] = (RealType)a1; u.alpha2[c] = (RealType)a2;
            u.arho1[c]  = (RealType)ar1; u.arho2[c] = (RealType)ar2;
            s.alpha1[c] = (RealType)a1; s.alpha2[c] = (RealType)a2;
            s.arho1[c]  = (RealType)ar1; s.arho2[c] = (RealType)ar2;
        }
        double p_val = evalPressureDoubleGPU<IsMultiMaterial>(P, rho, urx, ury, urz, uE, a1, a2, ar1, ar2, zc);
        double p_min = p_floor_for(rho);
        if (!isfinite(p_val) || p_val < p_min) {
            if (clamp_mode_only) {
                p_val = p_min;
                clamped = true;
            } else {
                bad = true;
            }
        }
        if (!bad) {
            double ux = urx / rho, uy = ury / rho, uz = urz / rho;
            if (clamped) {
                u.rho[c] = (RealType)rho;
                u.E[c]   = (RealType)evalTotalEnergyDoubleGPU<IsMultiMaterial>(P, rho, ux, uy, uz, p_val, a1, a2, ar1, ar2, zc);
            }
            s.rho[c] = (RealType)rho;
            s.ux[c]  = (RealType)ux; s.uy[c] = (RealType)uy; s.uz[c] = (RealType)uz;
            s.p[c]   = (RealType)p_val;
            s.floor_status[c] = clamped ? 1 : 0;
            return;
        }
    }

    double fb_rho = P.ambient_rho, fb_p = P.ambient_p;
    int zId_fb = 0;
    evalDomainHydrostaticRefGPU(P, zc, fb_rho, fb_p, zId_fb);
    double fb_E = evalTotalEnergyDoubleGPU<IsMultiMaterial>(P, fb_rho, 0.0, 0.0, 0.0, fb_p, 0.0, 0.0, 0.0, 0.0, zc);
    s.rho[c] = (RealType)fb_rho; s.ux[c] = s.uy[c] = s.uz[c] = (RealType)0.0; s.p[c] = (RealType)fb_p;
    s.floor_status[c] = 3;
    u.rho[c] = (RealType)fb_rho; u.rhoux[c] = u.rhouy[c] = u.rhouz[c] = (RealType)0.0; u.E[c] = (RealType)fb_E;
    if constexpr (IsMultiMaterial) {
        s.alpha1[c] = s.alpha2[c] = s.arho1[c] = s.arho2[c] = (RealType)0.0;
        u.alpha1[c] = u.alpha2[c] = u.arho1[c] = u.arho2[c] = (RealType)0.0;
    }
}

template <typename RealType, bool IsMultiMaterial>
__global__ void __launch_bounds__(512) recover_prim_peaks_cfl_kernel_3d(
    GPUNestedPatchParams3D P,
    PrimitiveTile3D<RealType, IsMultiMaterial>* __restrict__ d_states,
    ConservativeTile3D<RealType, IsMultiMaterial>* __restrict__ d_U,
    const GeometryTile3D* __restrict__ d_geom,
    const uint8_t* __restrict__ d_active_tiles,
    const uint8_t* __restrict__ d_perm_covered_tiles,
    const uint8_t* __restrict__ d_covered_cells,
    uint8_t* __restrict__ d_temp_active,
    const GPURootStepArgs3D* __restrict__ d_step_args,
    GPURootStepArgs3D* d_step_args_mut,
    double dt_scale
) {
    int t = blockIdx.x;
    if (t >= P.total_tiles) return;
    if (!d_active_tiles[t] || (d_perm_covered_tiles && d_perm_covered_tiles[t])) {
        if (d_temp_active && threadIdx.x == 0) d_temp_active[t] = 0;
        return;
    }

    __shared__ RealType s_cfl[512];
    __shared__ int s_act;
    int c = threadIdx.x;
    if (c == 0) s_act = P.strat.enabled ? 1 : 0;
    __syncthreads();

    int tx = t % P.ntx, ty = (t / P.ntx) % P.nty, tz = t / (P.ntx * P.nty);
    int gx = tx * 8 + (c & 7), gy = ty * 8 + ((c >> 3) & 7), gz = tz * 8 + (c >> 6);
    const int G = P.ghost_margin;
    const RealType dt_r = (RealType)(d_step_args->dt_root * dt_scale);
    const RealType dt_dx_r = dt_r / (RealType)P.dx;
    const RealType p_amb_r = (RealType)P.ambient_p;

    RealType my_cfl = (RealType)0.0;
    bool in_alloc = (gx < P.nx && gy < P.ny && gz < P.nz);
    bool in_int = (gx >= G && gx < P.nx - G && gy >= G && gy < P.ny - G && gz >= G && gz < P.nz - G);
    bool is_sol = (d_geom && P.has_loaded_geom && d_geom[t].cells[c].is_boundary);

    if (in_int && !is_sol) {
        const double zc = P.strat.enabled ? (P.zmin + (gz + 0.5) * P.dx) : 0.0;
        auto& st = d_states[t];
        auto& ut = d_U[t];
        recoverSingleCellEOSGPU<RealType, IsMultiMaterial>(P, st, ut, c, zc, false);

        RealType op = st.p[c] - p_amb_r;
        if (op < (RealType)0.0) op = (RealType)0.0;
        if (op > st.peak_overpressure[c]) st.peak_overpressure[c] = op;
        st.peak_impulse[c] += op * dt_r;

        RealType u2 = st.ux[c]*st.ux[c] + st.uy[c]*st.uy[c] + st.uz[c]*st.uz[c];
        RealType dp = fabs(st.p[c] - p_amb_r);
        if (dp > (RealType)0.05 * p_amb_r || u2 > (RealType)1.0) {
            if ((P.touches_domain_bc[0] && gx == G && P.bc[0] == 3) ||
                (P.touches_domain_bc[1] && gx == P.nx - G - 1 && P.bc[1] == 3) ||
                (P.touches_domain_bc[2] && gy == G && P.bc[2] == 3) ||
                (P.touches_domain_bc[3] && gy == P.ny - G - 1 && P.bc[3] == 3) ||
                (P.touches_domain_bc[4] && gz == G && P.bc[4] == 3) ||
                (P.touches_domain_bc[5] && gz == P.nz - G - 1 && P.bc[5] == 3)) {
                d_step_args_mut->terminated_flag = 1;
            }
        }

        if (!(d_covered_cells && d_covered_cells[(size_t)t * 512 + c])) {
            NestedCellStateGPU<RealType, IsMultiMaterial> s_loc{};
            s_loc.rho = st.rho[c]; s_loc.ux = st.ux[c]; s_loc.uy = st.uy[c]; s_loc.uz = st.uz[c]; s_loc.p = st.p[c];
            if constexpr (IsMultiMaterial) {
                s_loc.alpha1 = st.alpha1[c]; s_loc.alpha2 = st.alpha2[c];
                s_loc.arho1  = st.arho1[c];  s_loc.arho2  = st.arho2[c];
            }
            RealType cs = evalSoundSpeedGPU<RealType, IsMultiMaterial>(P, s_loc, zc);
            RealType sp = fabs(s_loc.ux) + fabs(s_loc.uy) + fabs(s_loc.uz) + (RealType)3.0 * cs;
            my_cfl = sp * dt_dx_r;
        }
    }

    if (d_temp_active && !P.strat.enabled && in_alloc && !is_sol) {
        const auto& st = d_states[t];
        RealType u2 = st.ux[c]*st.ux[c] + st.uy[c]*st.uy[c] + st.uz[c]*st.uz[c];
        RealType dp = fabs(st.p[c] - p_amb_r);
        RealType a1 = (RealType)0.0, a2 = (RealType)0.0;
        if constexpr (IsMultiMaterial) { a1 = st.alpha1[c]; a2 = st.alpha2[c]; }
        constexpr bool fp32_tol = (sizeof(RealType) == 4);
        const RealType dp_tol = (fp32_tol ? (RealType)1.0e-5 : (RealType)1.0e-12) * p_amb_r;
        const RealType u2_tol = fp32_tol ? (RealType)1.0e-12 : (RealType)1.0e-26;
        const RealType a_tol  = fp32_tol ? (RealType)1.0e-6  : (RealType)1.0e-12;
        if (a1 > a_tol || a2 > a_tol || dp > dp_tol || u2 > u2_tol) {
            atomicExch(&s_act, 1);
        }
    }

    s_cfl[c] = my_cfl;
    __syncthreads();
    for (int s = 256; s > 0; s >>= 1) {
        if (c < s && s_cfl[c + s] > s_cfl[c]) s_cfl[c] = s_cfl[c + s];
        __syncthreads();
    }
    if (c == 0) {
        if (s_cfl[0] > (RealType)0.0) atomicMaxDoublePosGPU(&d_step_args_mut->max_cfl_bits, (double)s_cfl[0]);
        if (d_temp_active) d_temp_active[t] = (uint8_t)s_act;
    }
}

template <typename RealType, bool IsMultiMaterial>
__global__ void __launch_bounds__(512) recover_dirty_tiles_kernel_3d(
    GPUNestedPatchParams3D P,
    PrimitiveTile3D<RealType, IsMultiMaterial>* __restrict__ d_states,
    ConservativeTile3D<RealType, IsMultiMaterial>* __restrict__ d_U,
    const GeometryTile3D* __restrict__ d_geom,
    const uint8_t* __restrict__ d_dirty_tiles,
    uint8_t* __restrict__ d_wake_temp
) {
    int t = blockIdx.x;
    if (t >= P.total_tiles) return;
    if (!d_dirty_tiles[t]) {
        if (d_wake_temp && threadIdx.x == 0) d_wake_temp[t] = 0;
        return;
    }
    __shared__ int s_woke;
    if (threadIdx.x == 0) s_woke = 0;
    __syncthreads();

    int tx = t % P.ntx, ty = (t / P.ntx) % P.nty, tz = t / (P.ntx * P.nty);
    int c = threadIdx.x;
    int gx = tx * 8 + (c & 7), gy = ty * 8 + ((c >> 3) & 7), gz = tz * 8 + (c >> 6);
    const int G = P.ghost_margin;
    if (gx >= G && gx < P.nx - G && gy >= G && gy < P.ny - G && gz >= G && gz < P.nz - G) {
        bool is_sol = (d_geom && P.has_loaded_geom && d_geom[t].cells[c].is_boundary);
        if (!is_sol) {
            const double zc = P.zmin + (gz + 0.5) * P.dx;
            auto& st = d_states[t];
            auto& ut = d_U[t];
            recoverSingleCellEOSGPU<RealType, IsMultiMaterial>(P, st, ut, c, zc, true);
            if (!P.strat.enabled && d_wake_temp) {
                double u2 = (double)(st.ux[c]*st.ux[c] + st.uy[c]*st.uy[c] + st.uz[c]*st.uz[c]);
                double dp = fabs((double)st.p[c] - P.ambient_p);
                double a1 = 0.0, a2 = 0.0;
                if constexpr (IsMultiMaterial) { a1 = (double)st.alpha1[c]; a2 = (double)st.alpha2[c]; }
                const bool fp32_tol = (sizeof(RealType) == 4);
                const double dp_tol = (fp32_tol ? 1.0e-5 : 1.0e-12) * P.ambient_p;
                const double u2_tol = fp32_tol ? 1.0e-12 : 1.0e-26;
                const double a_tol  = fp32_tol ? 1.0e-6  : 1.0e-12;
                if (a1 > a_tol || a2 > a_tol || dp > dp_tol || u2 > u2_tol) {
                    atomicExch(&s_woke, 1);
                }
            }
        }
    }
    __syncthreads();
    if (d_wake_temp && threadIdx.x == 0) d_wake_temp[t] = (uint8_t)s_woke;
}

__global__ void dilate_dirty_woke_tiles_r2_kernel_3d(
    int ntx, int nty, int ntz, int total_tiles,
    const uint8_t* __restrict__ d_wake_temp,
    uint8_t* __restrict__ d_active_tiles,
    const uint8_t* __restrict__ d_perm_covered_tiles,
    bool additive_or,
    int radius
) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= total_tiles) return;
    if (d_perm_covered_tiles && d_perm_covered_tiles[t]) { d_active_tiles[t] = 0; return; }
    uint8_t act = additive_or ? d_active_tiles[t] : 0;
    if (!act) {
        int tx = t % ntx, ty = (t / ntx) % nty, tz = t / (ntx * nty);
        for (int dz = -radius; dz <= radius && !act; ++dz) {
            int nz = tz + dz; if (nz < 0 || nz >= ntz) continue;
            for (int dy = -radius; dy <= radius && !act; ++dy) {
                int ny = ty + dy; if (ny < 0 || ny >= nty) continue;
                for (int dx = -radius; dx <= radius; ++dx) {
                    int nx = tx + dx; if (nx < 0 || nx >= ntx) continue;
                    if (d_wake_temp[nx + ny * ntx + nz * ntx * nty]) { act = 1; break; }
                }
            }
        }
    }
    d_active_tiles[t] = act;
}

template <typename RealType, bool IsMultiMaterial>
__global__ void __launch_bounds__(512) reduce_patch_ledger_kernel_3d(
    GPUNestedPatchParams3D P,
    const ConservativeTile3D<RealType, IsMultiMaterial>* __restrict__ d_U,
    const GeometryTile3D* __restrict__ d_geom,
    const uint8_t* __restrict__ d_covered_cells,
    double* __restrict__ d_tile_out7
) {
    int t = blockIdx.x;
    if (t >= P.total_tiles) return;
    __shared__ double s_acc[7][512];
    int c = threadIdx.x;
    int tx = t % P.ntx, ty = (t / P.ntx) % P.nty, tz = t / (P.ntx * P.nty);
    int gx = tx * 8 + (c & 7), gy = ty * 8 + ((c >> 3) & 7), gz = tz * 8 + (c >> 6);
    const int G = P.ghost_margin;

    double v[7] = {0, 0, 0, 0, 0, 0, 0};
    bool ok = (gx >= G && gx < P.nx - G && gy >= G && gy < P.ny - G && gz >= G && gz < P.nz - G);
    if (ok && d_covered_cells && d_covered_cells[(size_t)t * 512 + c]) ok = false;
    if (ok && d_geom && P.has_loaded_geom && d_geom[t].cells[c].is_boundary) ok = false;

    if (ok) {
        const double dV = P.dx * P.dx * P.dx;
        const auto& u = d_U[t];
        v[0] = (double)u.rho[c] * dV;
        v[1] = (double)u.E[c] * dV;
        v[2] = (double)u.rhoux[c] * dV;
        v[3] = (double)u.rhouy[c] * dV;
        v[4] = (double)u.rhouz[c] * dV;
        if constexpr (IsMultiMaterial) {
            v[5] = (double)u.arho1[c] * dV;
            v[6] = (double)u.arho2[c] * dV;
        }
    }
    #pragma unroll
    for (int m = 0; m < 7; ++m) s_acc[m][c] = v[m];
    __syncthreads();
    for (int s = 256; s > 0; s >>= 1) {
        if (c < s) {
            #pragma unroll
            for (int m = 0; m < 7; ++m) s_acc[m][c] += s_acc[m][c + s];
        }
        __syncthreads();
    }
    if (c == 0) {
        double* dst = d_tile_out7 + (size_t)t * 7;
        #pragma unroll
        for (int m = 0; m < 7; ++m) dst[m] = s_acc[m][0];
    }
}

} // namespace

template <typename RealType, bool IsMultiMaterial>
void launch_advance_patch_substep_3d(
    const GPUNestedPatchParams3D& P,
    PrimitiveTile3D<RealType, IsMultiMaterial>* d_states,
    ConservativeTile3D<RealType, IsMultiMaterial>* d_U,
    PrimitivePredictorTile3D<RealType, IsMultiMaterial>* d_states_pred,
    PrimitivePredictorTile3D<RealType, IsMultiMaterial>* d_states_int,
    PrimitivePredictorTile3D<RealType, IsMultiMaterial>* d_dW_dt,
    const GeometryTile3D* d_geom,
    const uint8_t* d_tile_near_bnd,
    uint8_t* d_active_tiles,
    uint8_t* d_temp_active,
    const uint8_t* d_perm_covered_tiles,
    const uint8_t* d_covered_cells,
    const GPURootStepArgs3D* d_step_args,
    GPURootStepArgs3D* d_step_args_mut,
    double dt_scale_from_root,
    double time_offset_scale_from_root,
    const GPUCoarseRegFaceDesc3D* d_coarse_reg_descs,
    int num_coarse_reg_descs,
    const GPUFineRegFaceDesc3D* d_fine_reg_descs,
    int num_fine_reg_descs,
    cudaStream_t stream
) {
    if (P.total_tiles <= 0) return;

    const PrimitivePredictorTile3D<RealType, IsMultiMaterial>* d_pred_used = d_states_pred;
    const bool bcs_simple = (P.bc[0] <= 1 && P.bc[1] <= 1 && P.bc[2] <= 1 && P.bc[3] <= 1 && P.bc[4] <= 1 && P.bc[5] <= 1);
    const bool fp32_ideal_fast = (!IsMultiMaterial && sizeof(RealType) == 4 && !P.strat.enabled && !P.is_water && !P.has_loaded_geom && bcs_simple);
    const bool skip_mh_o1 = (P.scheme_id == 0 && P.spatial_order == 1 && !P.strat.enabled && !P.has_gravity);
    if (skip_mh_o1) {
        copy_states_to_pred_kernel_3d<RealType, IsMultiMaterial><<<P.total_tiles, 512, 0, stream>>>(
            P.total_tiles, P.ntx, P.nty, P.ntz, d_states, d_states_pred, d_active_tiles);
    } else if constexpr (!IsMultiMaterial && sizeof(RealType) == 4) {
        if (fp32_ideal_fast && P.scheme_id == 0 && P.spatial_order == 2) {
            predict_mh_fp32_ideal_kernel_3d<<<P.total_tiles, 512, 0, stream>>>(
                P.nx, P.ny, P.nz, P.ntx, P.nty, P.ntz, P.total_tiles,
                P.bc[0], P.bc[1], P.bc[2], P.bc[3], P.bc[4], P.bc[5],
                (float)(1.0 / P.dx), (float)P.gamma, (float)P.gravity_x, (float)P.gravity_y, (float)P.gravity_z,
                d_states, d_states_pred, d_active_tiles, d_step_args, (float)dt_scale_from_root);
        } else {
            predict_ader_pass_kernel_3d<RealType, IsMultiMaterial, PrimitiveTile3D<RealType, IsMultiMaterial>>
                <<<P.total_tiles, 512, 0, stream>>>(
                    P, d_states, d_states, d_states_pred, (P.scheme_id == 2) ? d_dW_dt : nullptr,
                    d_geom, d_tile_near_bnd, d_active_tiles, d_step_args, dt_scale_from_root, false);
            if (P.scheme_id == 2 && d_states_int && d_dW_dt) {
                predict_ader_pass_kernel_3d<RealType, IsMultiMaterial, PrimitivePredictorTile3D<RealType, IsMultiMaterial>>
                    <<<P.total_tiles, 512, 0, stream>>>(
                        P, d_states, d_states_pred, d_states_int, d_dW_dt,
                        d_geom, d_tile_near_bnd, d_active_tiles, d_step_args, dt_scale_from_root, true);
                d_pred_used = d_states_int;
            }
        }
    } else {
        predict_ader_pass_kernel_3d<RealType, IsMultiMaterial, PrimitiveTile3D<RealType, IsMultiMaterial>>
            <<<P.total_tiles, 512, 0, stream>>>(
                P, d_states, d_states, d_states_pred, (P.scheme_id == 2) ? d_dW_dt : nullptr,
                d_geom, d_tile_near_bnd, d_active_tiles, d_step_args, dt_scale_from_root, false);
        if (P.scheme_id == 2 && d_states_int && d_dW_dt) {
            predict_ader_pass_kernel_3d<RealType, IsMultiMaterial, PrimitivePredictorTile3D<RealType, IsMultiMaterial>>
                <<<P.total_tiles, 512, 0, stream>>>(
                    P, d_states, d_states_pred, d_states_int, d_dW_dt,
                    d_geom, d_tile_near_bnd, d_active_tiles, d_step_args, dt_scale_from_root, true);
            d_pred_used = d_states_int;
        }
    }

    if (num_coarse_reg_descs > 0 && d_coarse_reg_descs) {
        int blocks = (num_coarse_reg_descs + 255) / 256;
        gather_coarse_reg_faces_kernel_3d<RealType, IsMultiMaterial><<<blocks, 256, 0, stream>>>(
            P, d_pred_used, d_states, d_geom, d_active_tiles, d_step_args, dt_scale_from_root, d_coarse_reg_descs, num_coarse_reg_descs);
    }
    if (num_fine_reg_descs > 0 && d_fine_reg_descs) {
        int blocks = (num_fine_reg_descs + 255) / 256;
        gather_fine_reg_faces_kernel_3d<RealType, IsMultiMaterial><<<blocks, 256, 0, stream>>>(
            P, d_pred_used, d_states, d_geom, d_active_tiles, d_step_args, dt_scale_from_root, d_fine_reg_descs, num_fine_reg_descs);
    }

    if constexpr (!IsMultiMaterial && sizeof(RealType) == 4) {
        if (fp32_ideal_fast && (P.flux_scheme_id == 0 || P.flux_scheme_id == 1)) {
            advance_interior_shared_fp32_ideal_kernel_3d<<<P.total_tiles, 512, 0, stream>>>(
                P.nx, P.ny, P.nz, P.ntx, P.nty, P.total_tiles, P.ghost_margin,
                P.bc[0], P.bc[1], P.bc[2], P.bc[3], P.bc[4], P.bc[5],
                P.spatial_order, P.flux_scheme_id, P.has_gravity,
                (float)(1.0 / P.dx), (float)P.gamma, (float)P.gravity_x, (float)P.gravity_y, (float)P.gravity_z,
                d_pred_used, d_U, d_active_tiles, d_step_args, (float)dt_scale_from_root);
        } else {
            advance_interior_flux_grav_kernel_3d<RealType, IsMultiMaterial><<<P.total_tiles, 512, 0, stream>>>(
                P, d_pred_used, d_states, d_U, d_geom, d_active_tiles, d_step_args, dt_scale_from_root);
        }
    } else {
        advance_interior_flux_grav_kernel_3d<RealType, IsMultiMaterial><<<P.total_tiles, 512, 0, stream>>>(
            P, d_pred_used, d_states, d_U, d_geom, d_active_tiles, d_step_args, dt_scale_from_root);
    }

    if constexpr (IsMultiMaterial) {
        programmed_burn_nested_kernel_3d<RealType, IsMultiMaterial><<<P.total_tiles, 512, 0, stream>>>(
            P, d_U, d_active_tiles, d_covered_cells, d_step_args, dt_scale_from_root, time_offset_scale_from_root);
    }

    recover_prim_peaks_cfl_kernel_3d<RealType, IsMultiMaterial><<<P.total_tiles, 512, 0, stream>>>(
        P, d_states, d_U, d_geom, d_active_tiles, d_perm_covered_tiles, d_covered_cells, d_temp_active, d_step_args, d_step_args_mut, dt_scale_from_root);

    const int dil_blocks = (P.total_tiles + 255) / 256;
    const int radius = (sizeof(RealType) == 4 && P.spatial_order >= 2 && !P.strat.enabled) ? 1 : 2;
    dilate_dirty_woke_tiles_r2_kernel_3d<<<dil_blocks, 256, 0, stream>>>(
        P.ntx, P.nty, P.ntz, P.total_tiles, d_temp_active, d_active_tiles, d_perm_covered_tiles, false, radius);
    CHECK_NESTED_CUDA(cudaGetLastError());
}

template <typename RealType, bool IsMultiMaterial>
void launch_recover_dirty_tiles_3d(
    const GPUNestedPatchParams3D& P,
    PrimitiveTile3D<RealType, IsMultiMaterial>* d_states,
    ConservativeTile3D<RealType, IsMultiMaterial>* d_U,
    const GeometryTile3D* d_geom,
    const uint8_t* d_dirty_tiles,
    uint8_t* d_active_tiles,
    uint8_t* d_temp_active,
    const uint8_t* d_perm_covered_tiles,
    cudaStream_t stream
) {
    if (P.total_tiles <= 0) return;
    recover_dirty_tiles_kernel_3d<RealType, IsMultiMaterial><<<P.total_tiles, 512, 0, stream>>>(
        P, d_states, d_U, d_geom, d_dirty_tiles, P.strat.enabled ? nullptr : d_temp_active);
    if (!P.strat.enabled && d_temp_active && d_active_tiles) {
        int blocks = (P.total_tiles + 255) / 256;
        const int radius = (sizeof(RealType) == 4 && P.spatial_order >= 2) ? 1 : 2;
        dilate_dirty_woke_tiles_r2_kernel_3d<<<blocks, 256, 0, stream>>>(
            P.ntx, P.nty, P.ntz, P.total_tiles, d_temp_active, d_active_tiles, d_perm_covered_tiles, true, radius);
    }
    CHECK_NESTED_CUDA(cudaGetLastError());
}

template <typename RealType, bool IsMultiMaterial>
void launch_reduce_patch_ledger_3d(
    const GPUNestedPatchParams3D& P,
    const ConservativeTile3D<RealType, IsMultiMaterial>* d_U,
    const GeometryTile3D* d_geom,
    const uint8_t* d_covered_cells,
    double* d_tile_out7,
    cudaStream_t stream
) {
    if (P.total_tiles <= 0) return;
    reduce_patch_ledger_kernel_3d<RealType, IsMultiMaterial><<<P.total_tiles, 512, 0, stream>>>(
        P, d_U, d_geom, d_covered_cells, d_tile_out7);
    CHECK_NESTED_CUDA(cudaGetLastError());
}

#define INSTANTIATE_NESTED_PATCH_PART2(T, M) \
    template void launch_advance_patch_substep_3d<T, M>(const GPUNestedPatchParams3D&, PrimitiveTile3D<T, M>*, ConservativeTile3D<T, M>*, PrimitivePredictorTile3D<T, M>*, PrimitivePredictorTile3D<T, M>*, PrimitivePredictorTile3D<T, M>*, const GeometryTile3D*, const uint8_t*, uint8_t*, uint8_t*, const uint8_t*, const uint8_t*, const GPURootStepArgs3D*, GPURootStepArgs3D*, double, double, const GPUCoarseRegFaceDesc3D*, int, const GPUFineRegFaceDesc3D*, int, cudaStream_t); \
    template void launch_recover_dirty_tiles_3d<T, M>(const GPUNestedPatchParams3D&, PrimitiveTile3D<T, M>*, ConservativeTile3D<T, M>*, const GeometryTile3D*, const uint8_t*, uint8_t*, uint8_t*, const uint8_t*, cudaStream_t); \
    template void launch_reduce_patch_ledger_3d<T, M>(const GPUNestedPatchParams3D&, const ConservativeTile3D<T, M>*, const GeometryTile3D*, const uint8_t*, double*, cudaStream_t);

INSTANTIATE_NESTED_PATCH_PART2(float, false)
INSTANTIATE_NESTED_PATCH_PART2(float, true)
INSTANTIATE_NESTED_PATCH_PART2(double, false)
INSTANTIATE_NESTED_PATCH_PART2(double, true)

} // namespace NestedGPU
} // namespace Blast

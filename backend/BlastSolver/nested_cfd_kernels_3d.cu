#include "nested_cfd_patch_kernels_3d.cuh"

namespace Blast {
namespace NestedGPU {

namespace {

__device__ inline void dilateTileR2Device(
    uint8_t* d_act, const uint8_t* d_perm_cov,
    int ntx, int nty, int ntz, int tx, int ty, int tz, int* d_changed_flag, int radius
) {
    for (int dz = -radius; dz <= radius; ++dz) {
        int nz = tz + dz; if (nz < 0 || nz >= ntz) continue;
        for (int dy = -radius; dy <= radius; ++dy) {
            int ny = ty + dy; if (ny < 0 || ny >= nty) continue;
            for (int dx = -radius; dx <= radius; ++dx) {
                int nx = tx + dx; if (nx < 0 || nx >= ntx) continue;
                int nt = nx + ny * ntx + nz * ntx * nty;
                if (d_perm_cov && d_perm_cov[nt]) continue;
                if (!d_act[nt]) {
                    d_act[nt] = 1;
                    if (d_changed_flag) *d_changed_flag = 1;
                }
            }
        }
    }
}

__global__ void sync_sibling_active_tiles_kernel_3d(
    const GPUSiblingCopyDesc3D* __restrict__ d_descs,
    int num_descs,
    int* d_changed_flag,
    int radius
) {
    int idx = blockIdx.x;
    if (idx >= num_descs) return;
    const auto d = d_descs[idx];
    int total = d.nx * d.ny * d.nz;
    for (int m = threadIdx.x; m < total; m += blockDim.x) {
        int di = m % d.nx;
        int dj = (m / d.nx) % d.ny;
        int dk = m / (d.nx * d.ny);
        int si = d.src_i0 + di, sj = d.src_j0 + dj, sk = d.src_k0 + dk;
        int st = (si >> 3) + (sj >> 3) * d.s_ntx + (sk >> 3) * d.s_ntx * d.s_nty;
        if (d.src_act[st]) {
            int ti = d.dst_i0 + di, tj = d.dst_j0 + dj, tk = d.dst_k0 + dk;
            int dt_i = (ti >> 3) + (tj >> 3) * d.d_ntx + (tk >> 3) * d.d_ntx * d.d_nty;
            if (!(d.dst_perm_cov && d.dst_perm_cov[dt_i]) && !d.dst_act[dt_i]) {
                dilateTileR2Device(d.dst_act, d.dst_perm_cov, d.d_ntx, d.d_nty, d.d_ntz, ti >> 3, tj >> 3, tk >> 3, d_changed_flag, radius);
            }
        }
    }
}

__device__ inline void fineBndLocalCellGPU(int G, int nx_i, int ny_i, int nz_i, int f, int fu, int fv, int& li, int& lj, int& lk) {
    switch (f) {
        case 0: li = G;            lj = G + fu; lk = G + fv; break;
        case 1: li = G + nx_i - 1; lj = G + fu; lk = G + fv; break;
        case 2: li = G + fu; lj = G;            lk = G + fv; break;
        case 3: li = G + fu; lj = G + ny_i - 1; lk = G + fv; break;
        case 4: li = G + fu; lj = G + fv; lk = G;            break;
        default: li = G + fu; lj = G + fv; lk = G + nz_i - 1; break;
    }
}

__global__ void sync_collar_active_tiles_kernel_3d(
    const GPUCollarSyncFaceDesc3D* __restrict__ d_descs,
    int num_descs,
    bool recorded_only_mode,
    int* d_changed_flag,
    int radius
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_descs) return;
    const auto d = d_descs[idx];

    if (recorded_only_mode) {
        if (!d.d_recorded_slot || !(*d.d_recorded_slot)) return;
        for (int rv = 0; rv < d.R; ++rv) {
            for (int ru = 0; ru < d.R; ++ru) {
                int fli, flj, flk;
                fineBndLocalCellGPU(d.Gc, d.c_nx_int, d.c_ny_int, d.c_nz_int, d.face_f, d.cu * d.R + ru, d.cv * d.R + rv, fli, flj, flk);
                int ct = (fli >> 3) + (flj >> 3) * d.c_ntx + (flk >> 3) * d.c_ntx * d.c_nty;
                if (!d.d_child_act[ct]) {
                    dilateTileR2Device(d.d_child_act, d.d_child_perm_cov, d.c_ntx, d.c_nty, d.c_ntz, fli >> 3, flj >> 3, flk >> 3, d_changed_flag, radius);
                }
            }
        }
        return;
    }

    int pt = (d.pli >> 3) + (d.plj >> 3) * d.p_ntx + (d.plk >> 3) * d.p_ntx * d.p_nty;
    bool p_active = (d.d_parent_act[pt] != 0);
    bool c_any_active = false;
    for (int rv = 0; rv < d.R; ++rv) {
        for (int ru = 0; ru < d.R; ++ru) {
            int fli, flj, flk;
            fineBndLocalCellGPU(d.Gc, d.c_nx_int, d.c_ny_int, d.c_nz_int, d.face_f, d.cu * d.R + ru, d.cv * d.R + rv, fli, flj, flk);
            int ct = (fli >> 3) + (flj >> 3) * d.c_ntx + (flk >> 3) * d.c_ntx * d.c_nty;
            if (d.d_child_act[ct]) c_any_active = true;
        }
    }
    if (c_any_active && !p_active) {
        dilateTileR2Device(d.d_parent_act, d.d_parent_perm_cov, d.p_ntx, d.p_nty, d.p_ntz, d.pli >> 3, d.plj >> 3, d.plk >> 3, d_changed_flag, radius);
        p_active = true;
    }
    if (p_active) {
        for (int rv = 0; rv < d.R; ++rv) {
            for (int ru = 0; ru < d.R; ++ru) {
                int fli, flj, flk;
                fineBndLocalCellGPU(d.Gc, d.c_nx_int, d.c_ny_int, d.c_nz_int, d.face_f, d.cu * d.R + ru, d.cv * d.R + rv, fli, flj, flk);
                int ct = (fli >> 3) + (flj >> 3) * d.c_ntx + (flk >> 3) * d.c_ntx * d.c_nty;
                if (!d.d_child_act[ct]) {
                    dilateTileR2Device(d.d_child_act, d.d_child_perm_cov, d.c_ntx, d.c_nty, d.c_ntz, fli >> 3, flj >> 3, flk >> 3, d_changed_flag, radius);
                }
            }
        }
    }
}

template <typename RealType, bool IsMultiMaterial>
__global__ void snapshot_collar_kernel_3d(
    int ntx, int nty,
    const PrimitiveTile3D<RealType, IsMultiMaterial>* __restrict__ d_states,
    const ConservativeTile3D<RealType, IsMultiMaterial>* __restrict__ d_U,
    const GPUCollarCoord3D* __restrict__ d_coords,
    int num_coords,
    GPUCollarSample3D* __restrict__ d_dst_snap
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_coords) return;
    const auto cd = d_coords[idx];
    int t = (cd.li >> 3) + (cd.lj >> 3) * ntx + (cd.lk >> 3) * ntx * nty;
    int c = (cd.li & 7) + ((cd.lj & 7) << 3) + ((cd.lk & 7) << 6);
    const auto& st = d_states[t];
    const auto& ut = d_U[t];
    GPUCollarSample3D s{};
    s.rho   = (double)ut.rho[c];
    s.rhoux = (double)ut.rhoux[c];
    s.rhouy = (double)ut.rhouy[c];
    s.rhouz = (double)ut.rhouz[c];
    s.E     = (double)ut.E[c];
    s.ux    = (double)st.ux[c];
    s.uy    = (double)st.uy[c];
    s.uz    = (double)st.uz[c];
    s.p     = (double)st.p[c];
    if constexpr (IsMultiMaterial) {
        s.alpha1 = (double)ut.alpha1[c];
        s.alpha2 = (double)ut.alpha2[c];
        s.arho1  = (double)ut.arho1[c];
        s.arho2  = (double)ut.arho2[c];
    }
    d_dst_snap[idx] = s;
}

__device__ inline GPUCollarSample3D interpCollarSampleGPU(const GPUDonorPatchView3D& dv, int slot, double theta) {
    const auto a = dv.d_snap_old[slot];
    const auto b = dv.d_snap_new[slot];
    const double w0 = 1.0 - theta, w1 = theta;
    GPUCollarSample3D r{};
    r.rho    = w0 * a.rho    + w1 * b.rho;
    r.rhoux  = w0 * a.rhoux  + w1 * b.rhoux;
    r.rhouy  = w0 * a.rhouy  + w1 * b.rhouy;
    r.rhouz  = w0 * a.rhouz  + w1 * b.rhouz;
    r.E      = w0 * a.E      + w1 * b.E;
    r.alpha1 = w0 * a.alpha1 + w1 * b.alpha1;
    r.alpha2 = w0 * a.alpha2 + w1 * b.alpha2;
    r.arho1  = w0 * a.arho1  + w1 * b.arho1;
    r.arho2  = w0 * a.arho2  + w1 * b.arho2;
    r.ux     = w0 * a.ux     + w1 * b.ux;
    r.uy     = w0 * a.uy     + w1 * b.uy;
    r.uz     = w0 * a.uz     + w1 * b.uz;
    r.p      = w0 * a.p      + w1 * b.p;
    return r;
}

template <typename RealType, bool IsMultiMaterial>
__device__ inline void writePatchPrimConsGPU(
    PrimitiveTile3D<RealType, IsMultiMaterial>* d_states,
    ConservativeTile3D<RealType, IsMultiMaterial>* d_U,
    int ntx, int nty, int li, int lj, int lk,
    double rho, double ux, double uy, double uz, double p, double E,
    double a1, double a2, double ar1, double ar2
) {
    int t = (li >> 3) + (lj >> 3) * ntx + (lk >> 3) * ntx * nty;
    int c = (li & 7) + ((lj & 7) << 3) + ((lk & 7) << 6);
    auto& st = d_states[t];
    auto& ut = d_U[t];
    st.rho[c] = (RealType)rho; st.ux[c] = (RealType)ux; st.uy[c] = (RealType)uy; st.uz[c] = (RealType)uz; st.p[c] = (RealType)p;
    st.floor_status[c] = 0;
    ut.rho[c] = (RealType)rho; ut.rhoux[c] = (RealType)(rho * ux); ut.rhouy[c] = (RealType)(rho * uy); ut.rhouz[c] = (RealType)(rho * uz); ut.E[c] = (RealType)E;
    if constexpr (IsMultiMaterial) {
        st.alpha1[c] = (RealType)a1; st.alpha2[c] = (RealType)a2;
        st.arho1[c]  = (RealType)ar1; st.arho2[c] = (RealType)ar2;
        ut.alpha1[c] = (RealType)a1; ut.alpha2[c] = (RealType)a2;
        ut.arho1[c]  = (RealType)ar1; ut.arho2[c] = (RealType)ar2;
    }
}

template <typename RealType, bool IsMultiMaterial>
__global__ void prolongate_halos_kernel_3d(
    GPUNestedPatchParams3D child_P,
    PrimitiveTile3D<RealType, IsMultiMaterial>* __restrict__ d_child_states,
    ConservativeTile3D<RealType, IsMultiMaterial>* __restrict__ d_child_U,
    const GeometryTile3D* __restrict__ d_child_geom,
    const GPUDonorPatchView3D* __restrict__ d_donor_views,
    const GPUProlongEntry3D* __restrict__ d_entries,
    int num_entries,
    double theta,
    const uint8_t* __restrict__ d_child_active_tiles
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_entries) return;
    const auto pe = d_entries[idx];
    int ct = (pe.dst_li >> 3) + (pe.dst_lj >> 3) * child_P.ntx + (pe.dst_lk >> 3) * child_P.ntx * child_P.nty;
    const auto dv = d_donor_views[pe.donor_patch];
    if (d_child_active_tiles && dv.d_act) {
        bool donor_act = false;
        const int d_ntz = (dv.nz_tot + 7) >> 3;
        const int dtx0 = max(0, (pe.donor_li - 1) >> 3), dtx1 = min(dv.ntx - 1, (pe.donor_li + 1) >> 3);
        const int dty0 = max(0, (pe.donor_lj - 1) >> 3), dty1 = min(dv.nty - 1, (pe.donor_lj + 1) >> 3);
        const int dtz0 = max(0, (pe.donor_lk - 1) >> 3), dtz1 = min(d_ntz - 1,  (pe.donor_lk + 1) >> 3);
        for (int kz = dtz0; kz <= dtz1 && !donor_act; ++kz)
            for (int ky = dty0; ky <= dty1 && !donor_act; ++ky)
                for (int kx = dtx0; kx <= dtx1; ++kx)
                    if (dv.d_act[kx + ky * dv.ntx + kz * dv.ntx * dv.nty]) { donor_act = true; break; }
        if (!donor_act) return;
    }

    int cc = (pe.dst_li & 7) + ((pe.dst_lj & 7) << 3) + ((pe.dst_lk & 7) << 6);
    const double z_fine = child_P.zmin + (pe.dst_lk + 0.5) * child_P.dx;

    if (d_child_geom && child_P.has_loaded_geom && d_child_geom[ct].cells[cc].is_boundary) {
        double E_amb = evalTotalEnergyDoubleGPU<IsMultiMaterial>(child_P, child_P.ambient_rho, 0, 0, 0, child_P.ambient_p, 0, 0, 0, 0, z_fine);
        writePatchPrimConsGPU<RealType, IsMultiMaterial>(d_child_states, d_child_U, child_P.ntx, child_P.nty,
            pe.dst_li, pe.dst_lj, pe.dst_lk, child_P.ambient_rho, 0, 0, 0, child_P.ambient_p, E_amb, 0, 0, 0, 0);
        return;
    }

    auto is_donor_solid = [&](int li, int lj, int lk) -> bool {
        if (li < 0 || li >= dv.nx_tot || lj < 0 || lj >= dv.ny_tot || lk < 0 || lk >= dv.nz_tot) return true;
        if (!dv.d_geom) return false;
        int dt_i = (li >> 3) + (lj >> 3) * dv.ntx + (lk >> 3) * dv.ntx * dv.nty;
        int dc_i = (li & 7) + ((lj & 7) << 3) + ((lk & 7) << 6);
        return dv.d_geom[dt_i].cells[dc_i].is_boundary != 0;
    };
    auto lookup_slot = [&](int li, int lj, int lk) -> int32_t {
        if (li < 0 || li >= dv.nx_tot || lj < 0 || lj >= dv.ny_tot || lk < 0 || lk >= dv.nz_tot) return -1;
        size_t f = (size_t)li + (size_t)dv.nx_tot * ((size_t)lj + (size_t)dv.ny_tot * (size_t)lk);
        return dv.d_flat_to_slot[f];
    };

    int d_li = pe.donor_li, d_lj = pe.donor_lj, d_lk = pe.donor_lk;
    bool allow_slopes = true;
    if (is_donor_solid(d_li, d_lj, d_lk)) {
        allow_slopes = false;
        double best_d2 = 1.0e30;
        int bi = d_li, bj = d_lj, bk = d_lk;
        bool found = false;
        const double xf = child_P.xmin + (pe.dst_li + 0.5) * child_P.dx;
        const double yf = child_P.ymin + (pe.dst_lj + 0.5) * child_P.dx;
        for (int dk = -1; dk <= 1; ++dk) {
            for (int dj = -1; dj <= 1; ++dj) {
                for (int di = -1; di <= 1; ++di) {
                    int ci = d_li + di, cj = d_lj + dj, ck = d_lk + dk;
                    if (is_donor_solid(ci, cj, ck) || lookup_slot(ci, cj, ck) < 0) continue;
                    double xc = dv.xmin_alloc + (ci + 0.5) * dv.dx;
                    double yc = dv.ymin_alloc + (cj + 0.5) * dv.dx;
                    double zc = dv.zmin_alloc + (ck + 0.5) * dv.dx;
                    double d2 = (xf - xc)*(xf - xc) + (yf - yc)*(yf - yc) + (z_fine - zc)*(z_fine - zc);
                    if (d2 < best_d2) { best_d2 = d2; bi = ci; bj = cj; bk = ck; found = true; }
                }
            }
        }
        if (!found) {
            double E_amb = evalTotalEnergyDoubleGPU<IsMultiMaterial>(child_P, child_P.ambient_rho, 0, 0, 0, child_P.ambient_p, 0, 0, 0, 0, z_fine);
            writePatchPrimConsGPU<RealType, IsMultiMaterial>(d_child_states, d_child_U, child_P.ntx, child_P.nty,
                pe.dst_li, pe.dst_lj, pe.dst_lk, child_P.ambient_rho, 0, 0, 0, child_P.ambient_p, E_amb, 0, 0, 0, 0);
            return;
        }
        d_li = bi; d_lj = bj; d_lk = bk;
    }

    int32_t slotC = lookup_slot(d_li, d_lj, d_lk);
    const GPUCollarSample3D sC = interpCollarSampleGPU(dv, slotC, theta);
    auto samp_nb = [&](int ni, int nj, int nk, bool& ok) -> GPUCollarSample3D {
        if (!allow_slopes || is_donor_solid(ni, nj, nk)) { ok = false; return sC; }
        int32_t sl = lookup_slot(ni, nj, nk);
        if (sl < 0) { ok = false; return sC; }
        ok = true;
        return interpCollarSampleGPU(dv, sl, theta);
    };

    bool ok_xm, ok_xp, ok_ym, ok_yp, ok_zm, ok_zp;
    auto sXM = samp_nb(d_li - 1, d_lj, d_lk, ok_xm), sXP = samp_nb(d_li + 1, d_lj, d_lk, ok_xp);
    auto sYM = samp_nb(d_li, d_lj - 1, d_lk, ok_ym), sYP = samp_nb(d_li, d_lj + 1, d_lk, ok_yp);
    auto sZM = samp_nb(d_li, d_lj, d_lk - 1, ok_zm), sZP = samp_nb(d_li, d_lj, d_lk + 1, ok_zp);
    const bool gx_ok = ok_xm && ok_xp, gy_ok = ok_ym && ok_yp, gz_ok = ok_zm && ok_zp;
    auto ax_slp = [](bool ok, double vM, double vC, double vP) { return ok ? minmod_n<double>(vC - vM, vP - vC) : 0.0; };

    const bool strat_active = child_P.strat.enabled || (child_P.has_gravity && fabs(child_P.gravity_z) > 1.0e-12);
    if (strat_active) {
        const double zC = dv.zmin_alloc + (d_lk + 0.5) * dv.dx;
        const double zM = dv.zmin_alloc + (d_lk - 0.5) * dv.dx;
        const double zP = dv.zmin_alloc + (d_lk + 1.5) * dv.dx;
        double r0C, p0C, r0M, p0M, r0P, p0P, r0F, p0F;
        int zIdC, zIdM, zIdP, zIdF;
        evalDomainHydrostaticRefGPU(child_P, zC, r0C, p0C, zIdC);
        evalDomainHydrostaticRefGPU(child_P, zM, r0M, p0M, zIdM);
        evalDomainHydrostaticRefGPU(child_P, zP, r0P, p0P, zIdP);
        evalDomainHydrostaticRefGPU(child_P, z_fine, r0F, p0F, zIdF);
        const bool same_z = gz_ok && (zIdC == zIdM) && (zIdC == zIdP) && (zIdC == zIdF);
        const double drC = sC.rho - r0C, dpC = sC.p - p0C;
        double dr_f = drC + pe.rel_x * ax_slp(gx_ok, sXM.rho - r0C, drC, sXP.rho - r0C)
                          + pe.rel_y * ax_slp(gy_ok, sYM.rho - r0C, drC, sYP.rho - r0C)
                          + pe.rel_z * ax_slp(same_z, sZM.rho - r0M, drC, sZP.rho - r0P);
        double dp_f = dpC + pe.rel_x * ax_slp(gx_ok, sXM.p - p0C, dpC, sXP.p - p0C)
                          + pe.rel_y * ax_slp(gy_ok, sYM.p - p0C, dpC, sYP.p - p0C)
                          + pe.rel_z * ax_slp(same_z, sZM.p - p0M, dpC, sZP.p - p0P);
        double ux_f = sC.ux + pe.rel_x * ax_slp(gx_ok, sXM.ux, sC.ux, sXP.ux) + pe.rel_y * ax_slp(gy_ok, sYM.ux, sC.ux, sYP.ux) + pe.rel_z * ax_slp(same_z, sZM.ux, sC.ux, sZP.ux);
        double uy_f = sC.uy + pe.rel_x * ax_slp(gx_ok, sXM.uy, sC.uy, sXP.uy) + pe.rel_y * ax_slp(gy_ok, sYM.uy, sC.uy, sYP.uy) + pe.rel_z * ax_slp(same_z, sZM.uy, sC.uy, sZP.uy);
        double uz_f = sC.uz + pe.rel_x * ax_slp(gx_ok, sXM.uz, sC.uz, sXP.uz) + pe.rel_y * ax_slp(gy_ok, sYM.uz, sC.uz, sYP.uz) + pe.rel_z * ax_slp(same_z, sZM.uz, sC.uz, sZP.uz);

        double rho_f = fmax(1.0e-7, r0F + ((zIdF == zIdC) ? dr_f : 0.0));
        double pfl = (zIdF == 0) ? 1.0e-7 : (zIdF == 1 ? child_P.tait.p_cav : ((child_P.strat.soil_p_cav != 0.0) ? child_P.strat.soil_p_cav : -1.0e5));
        double p_f = fmax(pfl, p0F + dp_f);
        double a1_f = 0, a2_f = 0, ar1_f = 0, ar2_f = 0;
        if constexpr (IsMultiMaterial) {
            a1_f = fmax(0.0, fmin(1.0, sC.alpha1 + pe.rel_x * ax_slp(gx_ok, sXM.alpha1, sC.alpha1, sXP.alpha1) + pe.rel_y * ax_slp(gy_ok, sYM.alpha1, sC.alpha1, sYP.alpha1) + pe.rel_z * ax_slp(same_z, sZM.alpha1, sC.alpha1, sZP.alpha1)));
            a2_f = fmax(0.0, fmin(1.0 - a1_f, sC.alpha2 + pe.rel_x * ax_slp(gx_ok, sXM.alpha2, sC.alpha2, sXP.alpha2) + pe.rel_y * ax_slp(gy_ok, sYM.alpha2, sC.alpha2, sYP.alpha2) + pe.rel_z * ax_slp(same_z, sZM.alpha2, sC.alpha2, sZP.alpha2)));
            ar1_f = fmax(0.0, fmin(rho_f, sC.arho1 + pe.rel_x * ax_slp(gx_ok, sXM.arho1, sC.arho1, sXP.arho1) + pe.rel_y * ax_slp(gy_ok, sYM.arho1, sC.arho1, sYP.arho1) + pe.rel_z * ax_slp(same_z, sZM.arho1, sC.arho1, sZP.arho1)));
            ar2_f = fmax(0.0, fmin(rho_f - ar1_f, sC.arho2 + pe.rel_x * ax_slp(gx_ok, sXM.arho2, sC.arho2, sXP.arho2) + pe.rel_y * ax_slp(gy_ok, sYM.arho2, sC.arho2, sYP.arho2) + pe.rel_z * ax_slp(same_z, sZM.arho2, sC.arho2, sZP.arho2)));
        }
        double E_f = evalTotalEnergyDoubleGPU<IsMultiMaterial>(child_P, rho_f, ux_f, uy_f, uz_f, p_f, a1_f, a2_f, ar1_f, ar2_f, z_fine);
        writePatchPrimConsGPU<RealType, IsMultiMaterial>(d_child_states, d_child_U, child_P.ntx, child_P.nty,
            pe.dst_li, pe.dst_lj, pe.dst_lk, rho_f, ux_f, uy_f, uz_f, p_f, E_f, a1_f, a2_f, ar1_f, ar2_f);
    } else {
        double d_rho = pe.rel_x * ax_slp(gx_ok, sXM.rho, sC.rho, sXP.rho) + pe.rel_y * ax_slp(gy_ok, sYM.rho, sC.rho, sYP.rho) + pe.rel_z * ax_slp(gz_ok, sZM.rho, sC.rho, sZP.rho);
        double d_rx  = pe.rel_x * ax_slp(gx_ok, sXM.rhoux, sC.rhoux, sXP.rhoux) + pe.rel_y * ax_slp(gy_ok, sYM.rhoux, sC.rhoux, sYP.rhoux) + pe.rel_z * ax_slp(gz_ok, sZM.rhoux, sC.rhoux, sZP.rhoux);
        double d_ry  = pe.rel_x * ax_slp(gx_ok, sXM.rhouy, sC.rhouy, sXP.rhouy) + pe.rel_y * ax_slp(gy_ok, sYM.rhouy, sC.rhouy, sYP.rhouy) + pe.rel_z * ax_slp(gz_ok, sZM.rhouy, sC.rhouy, sZP.rhouy);
        double d_rz  = pe.rel_x * ax_slp(gx_ok, sXM.rhouz, sC.rhouz, sXP.rhouz) + pe.rel_y * ax_slp(gy_ok, sYM.rhouz, sC.rhouz, sYP.rhouz) + pe.rel_z * ax_slp(gz_ok, sZM.rhouz, sC.rhouz, sZP.rhouz);
        double d_E   = pe.rel_x * ax_slp(gx_ok, sXM.E, sC.E, sXP.E) + pe.rel_y * ax_slp(gy_ok, sYM.E, sC.E, sYP.E) + pe.rel_z * ax_slp(gz_ok, sZM.E, sC.E, sZP.E);
        double d_a1 = 0, d_a2 = 0, d_ar1 = 0, d_ar2 = 0;
        if constexpr (IsMultiMaterial) {
            d_a1  = pe.rel_x * ax_slp(gx_ok, sXM.alpha1, sC.alpha1, sXP.alpha1) + pe.rel_y * ax_slp(gy_ok, sYM.alpha1, sC.alpha1, sYP.alpha1) + pe.rel_z * ax_slp(gz_ok, sZM.alpha1, sC.alpha1, sZP.alpha1);
            d_a2  = pe.rel_x * ax_slp(gx_ok, sXM.alpha2, sC.alpha2, sXP.alpha2) + pe.rel_y * ax_slp(gy_ok, sYM.alpha2, sC.alpha2, sYP.alpha2) + pe.rel_z * ax_slp(gz_ok, sZM.alpha2, sC.alpha2, sZP.alpha2);
            d_ar1 = pe.rel_x * ax_slp(gx_ok, sXM.arho1, sC.arho1, sXP.arho1) + pe.rel_y * ax_slp(gy_ok, sYM.arho1, sC.arho1, sYP.arho1) + pe.rel_z * ax_slp(gz_ok, sZM.arho1, sC.arho1, sZP.arho1);
            d_ar2 = pe.rel_x * ax_slp(gx_ok, sXM.arho2, sC.arho2, sXP.arho2) + pe.rel_y * ax_slp(gy_ok, sYM.arho2, sC.arho2, sYP.arho2) + pe.rel_z * ax_slp(gz_ok, sZM.arho2, sC.arho2, sZP.arho2);
        }
        double th_pos = 1.0;
        const double rho_min = 1.0e-7, p_min = child_P.is_water ? child_P.tait.p_cav : 1.0e-7;
        if (sC.rho + d_rho < rho_min && d_rho < 0.0) th_pos = fmax(0.0, (sC.rho - rho_min) / (-d_rho));
        if constexpr (IsMultiMaterial) {
            double ar0_c = fmax(0.0, sC.rho - sC.arho1 - sC.arho2), d_ar0 = d_rho - d_ar1 - d_ar2;
            if (sC.arho1 + th_pos * d_ar1 < 0.0 && d_ar1 < 0.0) th_pos = fmin(th_pos, fmax(0.0, sC.arho1 / (-d_ar1)));
            if (sC.arho2 + th_pos * d_ar2 < 0.0 && d_ar2 < 0.0) th_pos = fmin(th_pos, fmax(0.0, sC.arho2 / (-d_ar2)));
            if (ar0_c    + th_pos * d_ar0 < 0.0 && d_ar0 < 0.0) th_pos = fmin(th_pos, fmax(0.0, ar0_c / (-d_ar0)));
        }
        auto chk = [&](double th, double& out_p) -> bool {
            double rt = sC.rho + th * d_rho;
            if (rt < rho_min) return false;
            double a1t = fmax(0.0, fmin(1.0, sC.alpha1 + th * d_a1));
            double a2t = fmax(0.0, fmin(1.0 - a1t, sC.alpha2 + th * d_a2));
            double ar1t = fmax(0.0, fmin(rt, sC.arho1 + th * d_ar1));
            double ar2t = fmax(0.0, fmin(rt - ar1t, sC.arho2 + th * d_ar2));
            out_p = evalPressureDoubleGPU<IsMultiMaterial>(child_P, rt, sC.rhoux + th*d_rx, sC.rhouy + th*d_ry, sC.rhouz + th*d_rz, sC.E + th*d_E, a1t, a2t, ar1t, ar2t, z_fine);
            return isfinite(out_p) && (out_p >= p_min);
        };
        double p_f = 0.0;
        if (!chk(th_pos, p_f)) {
            double lo = 0.0, hi = th_pos;
            for (int it = 0; it < 6; ++it) {
                double mid = 0.5 * (lo + hi), pt = 0.0;
                if (chk(mid, pt)) lo = mid; else hi = mid;
            }
            th_pos = lo;
            chk(th_pos, p_f);
        }
        double rho_f = fmax(rho_min, sC.rho + th_pos * d_rho);
        double rx_f = sC.rhoux + th_pos * d_rx, ry_f = sC.rhouy + th_pos * d_ry, rz_f = sC.rhouz + th_pos * d_rz;
        double E_f = sC.E + th_pos * d_E;
        double a1_f = 0, a2_f = 0, ar1_f = 0, ar2_f = 0;
        if constexpr (IsMultiMaterial) {
            a1_f = fmax(0.0, fmin(1.0, sC.alpha1 + th_pos * d_a1));
            a2_f = fmax(0.0, fmin(1.0 - a1_f, sC.alpha2 + th_pos * d_a2));
            ar1_f = fmax(0.0, fmin(rho_f, sC.arho1 + th_pos * d_ar1));
            ar2_f = fmax(0.0, fmin(rho_f - ar1_f, sC.arho2 + th_pos * d_ar2));
        }
        writePatchPrimConsGPU<RealType, IsMultiMaterial>(d_child_states, d_child_U, child_P.ntx, child_P.nty,
            pe.dst_li, pe.dst_lj, pe.dst_lk, rho_f, rx_f / rho_f, ry_f / rho_f, rz_f / rho_f, p_f, E_f, a1_f, a2_f, ar1_f, ar2_f);
    }
}

template <typename RealType, bool IsMultiMaterial>
__global__ void sibling_copy_one_kernel_3d(GPUSiblingCopyDesc3D d) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = d.nx * d.ny * d.nz;
    if (idx >= total) return;
    int di = idx % d.nx, dj = (idx / d.nx) % d.ny, dk = idx / (d.nx * d.ny);
    int si = d.src_i0 + di, sj = d.src_j0 + dj, sk = d.src_k0 + dk;
    int ti = d.dst_i0 + di, tj = d.dst_j0 + dj, tk = d.dst_k0 + dk;
    int st = (si >> 3) + (sj >> 3) * d.s_ntx + (sk >> 3) * d.s_ntx * d.s_nty;
    int sc = (si & 7) + ((sj & 7) << 3) + ((sk & 7) << 6);
    int dt_i = (ti >> 3) + (tj >> 3) * d.d_ntx + (tk >> 3) * d.d_ntx * d.d_nty;
    int dc_i = (ti & 7) + ((tj & 7) << 3) + ((tk & 7) << 6);

    const auto* s_sp = static_cast<const PrimitiveTile3D<RealType, IsMultiMaterial>*>(d.src_states);
    const auto* s_up = static_cast<const ConservativeTile3D<RealType, IsMultiMaterial>*>(d.src_U);
    auto* d_sp = static_cast<PrimitiveTile3D<RealType, IsMultiMaterial>*>(d.dst_states);
    auto* d_up = static_cast<ConservativeTile3D<RealType, IsMultiMaterial>*>(d.dst_U);

    d_sp[dt_i].rho[dc_i] = s_sp[st].rho[sc];
    d_sp[dt_i].ux[dc_i]  = s_sp[st].ux[sc];
    d_sp[dt_i].uy[dc_i]  = s_sp[st].uy[sc];
    d_sp[dt_i].uz[dc_i]  = s_sp[st].uz[sc];
    d_sp[dt_i].p[dc_i]   = s_sp[st].p[sc];
    d_sp[dt_i].floor_status[dc_i]      = s_sp[st].floor_status[sc];
    d_sp[dt_i].peak_overpressure[dc_i] = s_sp[st].peak_overpressure[sc];
    d_sp[dt_i].peak_impulse[dc_i]      = s_sp[st].peak_impulse[sc];

    d_up[dt_i].rho[dc_i]   = s_up[st].rho[sc];
    d_up[dt_i].rhoux[dc_i] = s_up[st].rhoux[sc];
    d_up[dt_i].rhouy[dc_i] = s_up[st].rhouy[sc];
    d_up[dt_i].rhouz[dc_i] = s_up[st].rhouz[sc];
    d_up[dt_i].E[dc_i]     = s_up[st].E[sc];
    if constexpr (IsMultiMaterial) {
        d_sp[dt_i].alpha1[dc_i] = s_sp[st].alpha1[sc];
        d_sp[dt_i].alpha2[dc_i] = s_sp[st].alpha2[sc];
        d_sp[dt_i].arho1[dc_i]  = s_sp[st].arho1[sc];
        d_sp[dt_i].arho2[dc_i]  = s_sp[st].arho2[sc];
        d_up[dt_i].alpha1[dc_i] = s_up[st].alpha1[sc];
        d_up[dt_i].alpha2[dc_i] = s_up[st].alpha2[sc];
        d_up[dt_i].arho1[dc_i]  = s_up[st].arho1[sc];
        d_up[dt_i].arho2[dc_i]  = s_up[st].arho2[sc];
    }
}

template <typename RealType, bool IsMultiMaterial>
__global__ void fill_domain_bc_slab_kernel_3d(
    GPUNestedPatchParams3D P,
    PrimitiveTile3D<RealType, IsMultiMaterial>* d_states,
    ConservativeTile3D<RealType, IsMultiMaterial>* d_U,
    int i0, int ni, int j0, int nj, int k0, int nk,
    int axis, int out_sign, int bc_val, int l_dom, int h_lim
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = ni * nj * nk;
    if (idx >= total) return;
    int dst_i = i0 + (idx % ni);
    int dst_j = j0 + ((idx / ni) % nj);
    int dst_k = k0 + (idx / (ni * nj));

    int src_i = dst_i, src_j = dst_j, src_k = dst_k;
    auto pick_src = [&](int dst_v) -> int {
        if (out_sign < 0) {
            return (bc_val == 0) ? max(l_dom, min(h_lim - 1, 2 * l_dom - 1 - dst_v)) : max(0, min(h_lim - 1, l_dom));
        }
        return (bc_val == 0) ? max(0, min(l_dom - 1, 2 * l_dom - 1 - dst_v)) : max(0, min(h_lim - 1, l_dom - 1));
    };
    if (axis == 0) src_i = pick_src(dst_i);
    else if (axis == 1) src_j = pick_src(dst_j);
    else src_k = pick_src(dst_k);

    int st = (src_i >> 3) + (src_j >> 3) * P.ntx + (src_k >> 3) * P.ntx * P.nty;
    int sc = (src_i & 7) + ((src_j & 7) << 3) + ((src_k & 7) << 6);

    if (!(axis == 2 && P.strat.enabled) && (bc_val == 0 || bc_val == 1)) {
        int dt_i = (dst_i >> 3) + (dst_j >> 3) * P.ntx + (dst_k >> 3) * P.ntx * P.nty;
        int dc_i = (dst_i & 7) + ((dst_j & 7) << 3) + ((dst_k & 7) << 6);
        RealType sgn = (bc_val == 0) ? (RealType)(-1.0) : (RealType)1.0;
        d_states[dt_i].rho[dc_i] = d_states[st].rho[sc];
        d_states[dt_i].ux[dc_i]  = (axis == 0) ? (sgn * d_states[st].ux[sc]) : d_states[st].ux[sc];
        d_states[dt_i].uy[dc_i]  = (axis == 1) ? (sgn * d_states[st].uy[sc]) : d_states[st].uy[sc];
        d_states[dt_i].uz[dc_i]  = (axis == 2) ? (sgn * d_states[st].uz[sc]) : d_states[st].uz[sc];
        d_states[dt_i].p[dc_i]   = d_states[st].p[sc];
        d_states[dt_i].floor_status[dc_i] = d_states[st].floor_status[sc];
        d_U[dt_i].rho[dc_i]   = d_U[st].rho[sc];
        d_U[dt_i].rhoux[dc_i] = (axis == 0) ? (sgn * d_U[st].rhoux[sc]) : d_U[st].rhoux[sc];
        d_U[dt_i].rhouy[dc_i] = (axis == 1) ? (sgn * d_U[st].rhouy[sc]) : d_U[st].rhouy[sc];
        d_U[dt_i].rhouz[dc_i] = (axis == 2) ? (sgn * d_U[st].rhouz[sc]) : d_U[st].rhouz[sc];
        d_U[dt_i].E[dc_i]     = d_U[st].E[sc];
        if constexpr (IsMultiMaterial) {
            d_states[dt_i].alpha1[dc_i] = d_states[st].alpha1[sc];
            d_states[dt_i].alpha2[dc_i] = d_states[st].alpha2[sc];
            d_states[dt_i].arho1[dc_i]  = d_states[st].arho1[sc];
            d_states[dt_i].arho2[dc_i]  = d_states[st].arho2[sc];
            d_U[dt_i].alpha1[dc_i] = d_U[st].alpha1[sc];
            d_U[dt_i].alpha2[dc_i] = d_U[st].alpha2[sc];
            d_U[dt_i].arho1[dc_i]  = d_U[st].arho1[sc];
            d_U[dt_i].arho2[dc_i]  = d_U[st].arho2[sc];
        }
        return;
    }

    double rho = (double)d_states[st].rho[sc], ux = (double)d_states[st].ux[sc];
    double uy  = (double)d_states[st].uy[sc],  uz = (double)d_states[st].uz[sc], p = (double)d_states[st].p[sc];
    double a1 = 0, a2 = 0, ar1 = 0, ar2 = 0;
    if constexpr (IsMultiMaterial) {
        a1 = (double)d_states[st].alpha1[sc]; a2 = (double)d_states[st].alpha2[sc];
        ar1 = (double)d_states[st].arho1[sc]; ar2 = (double)d_states[st].arho2[sc];
    }
    if (bc_val == 0) {
        if (axis == 0) ux = -ux; else if (axis == 1) uy = -uy; else uz = -uz;
    }
    const double z_dst = P.zmin + (dst_k + 0.5) * P.dx;
    if (axis == 2 && P.strat.enabled) {
        const double z_src = P.zmin + (src_k + 0.5) * P.dx;
        double r_sh, p_sh, r_dh, p_dh; int zs_id, zd_id;
        evalDomainHydrostaticRefGPU(P, z_src, r_sh, p_sh, zs_id);
        evalDomainHydrostaticRefGPU(P, z_dst, r_dh, p_dh, zd_id);
        double pfl = (zd_id == 0) ? 1.0e-7 : (zd_id == 1 ? P.tait.p_cav : ((P.strat.soil_p_cav != 0.0) ? P.strat.soil_p_cav : -1.0e5));
        p = fmax(pfl, p_dh + (p - p_sh));
        rho = fmax(1.0e-7, r_dh + ((zd_id == zs_id) ? (rho - r_sh) : 0.0));
    } else if (bc_val == 2 || bc_val == 3) {
        double nx_o = (axis == 0) ? (double)out_sign : 0.0;
        double ny_o = (axis == 1) ? (double)out_sign : 0.0;
        double nz_o = (axis == 2) ? (double)out_sign : 0.0;
        double un_int = ux * nx_o + uy * ny_o + uz * nz_o;
        double c_loc = sqrt(fmax(1.0e-6, P.gamma * p / fmax(1.0e-6, rho)));
        double Z = fmax(1.0e-4, rho * c_loc);
        if (un_int < c_loc) {
            double un_g = un_int, p_g = p;
            if (un_int > 0.0) { un_g = un_int + (p - P.ambient_p) / Z; p_g = P.ambient_p; }
            else { double dp = p - P.ambient_p; un_g = 0.5 * (un_int + dp / Z); p_g = fmax(1.0e-7, P.ambient_p + 0.5 * (dp + Z * un_int)); }
            rho = (un_int > 0.0) ? fmax(1.0e-7, rho + (p_g - p) / (c_loc * c_loc)) : P.ambient_rho;
            ux += (un_g - un_int) * nx_o; uy += (un_g - un_int) * ny_o; uz += (un_g - un_int) * nz_o;
            p = p_g;
        }
    }
    double E = evalTotalEnergyDoubleGPU<IsMultiMaterial>(P, rho, ux, uy, uz, p, a1, a2, ar1, ar2, z_dst);
    writePatchPrimConsGPU<RealType, IsMultiMaterial>(d_states, d_U, P.ntx, P.nty, dst_i, dst_j, dst_k, rho, ux, uy, uz, p, E, a1, a2, ar1, ar2);
}

template <bool IsMultiMaterial>
__global__ void commit_fine_register_substep_kernel_3d(
    const GPUFineCommitDesc3D* __restrict__ d_descs,
    int num_descs,
    const GPURootStepArgs3D* __restrict__ d_step_args,
    double dt_fine_scale
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_descs) return;
    const auto d = d_descs[idx];
    constexpr int NC = IsMultiMaterial ? 10 : 5;
    if (!(*d.d_recorded_slot)) {
        #pragma unroll
        for (int c = 0; c < NC; ++c) d.d_delta_F_slot[c] = 0.0;
        return;
    }
    const double coeff = d.signed_fine_area * (d_step_args->dt_root * dt_fine_scale);
    for (int rv = 0; rv < d.R; ++rv) {
        int fv = d.cv * d.R + rv;
        for (int ru = 0; ru < d.R; ++ru) {
            int fu = d.cu * d.R + ru;
            const double* f_slot = d.d_fine_sheet_base + ((size_t)fu + (size_t)fv * (size_t)d.nu_fine) * NC;
            #pragma unroll
            for (int c = 0; c < NC; ++c) d.d_delta_F_slot[c] += coeff * f_slot[c];
        }
    }
}

template <typename RealType, bool IsMultiMaterial>
__global__ void apply_group_reflux_kernel_3d(
    const GPURefluxTargetCell3D* __restrict__ d_targets,
    int num_targets,
    const GPURefluxContrib3D* __restrict__ d_contribs,
    const GPURefluxLeafSlot3D* __restrict__ d_leaf_slots
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_targets) return;
    const auto tgt = d_targets[idx];
    if (tgt.d_owner_geom && tgt.d_owner_geom[tgt.tile_idx].cells[tgt.cell_idx].is_boundary) return;

    auto* ut = static_cast<ConservativeTile3D<RealType, IsMultiMaterial>*>(tgt.d_owner_U);
    const int t = tgt.tile_idx, c = tgt.cell_idx;
    const double inv_Vc = 1.0 / tgt.V_c;
    constexpr int NC = IsMultiMaterial ? 10 : 5;

    bool any_touched = false;
    for (int ci = tgt.contrib_begin; ci < tgt.contrib_end; ++ci) {
        const auto cb = d_contribs[ci];
        const double* dF = cb.d_delta_F_slot;
        bool nz_cb = false;
        #pragma unroll
        for (int v = 0; v < NC; ++v) {
            if (dF[v] != 0.0) nz_cb = true;
        }
        if (!nz_cb) continue;
        any_touched = true;

        ut[t].rho[c]   = (RealType)((double)ut[t].rho[c]   + dF[0] * inv_Vc);
        ut[t].rhoux[c] = (RealType)((double)ut[t].rhoux[c] + dF[1] * inv_Vc);
        ut[t].rhouy[c] = (RealType)((double)ut[t].rhouy[c] + dF[2] * inv_Vc);
        ut[t].rhouz[c] = (RealType)((double)ut[t].rhouz[c] + dF[3] * inv_Vc);
        ut[t].E[c]     = (RealType)((double)ut[t].E[c]     + dF[4] * inv_Vc);

        if constexpr (IsMultiMaterial) {
            double a1_old = (double)ut[t].alpha1[c], a2_old = (double)ut[t].alpha2[c];
            if (tgt.d_owner_snap_old && tgt.collar_slot >= 0) {
                a1_old = tgt.d_owner_snap_old[tgt.collar_slot].alpha1;
                a2_old = tgt.d_owner_snap_old[tgt.collar_slot].alpha2;
            }
            ut[t].alpha1[c] = (RealType)((double)ut[t].alpha1[c] + (dF[5] - a1_old * dF[9]) * inv_Vc);
            ut[t].alpha2[c] = (RealType)((double)ut[t].alpha2[c] + (dF[6] - a2_old * dF[9]) * inv_Vc);

            double rho_cap = fmax(0.0, (double)ut[t].rho[c]);
            double m1_raw = (double)ut[t].arho1[c] + dF[7] * inv_Vc;
            double m2_raw = (double)ut[t].arho2[c] + dF[8] * inv_Vc;
            if (m1_raw < 0.0 || m2_raw < 0.0 || (m1_raw + m2_raw) > rho_cap) {
                double m1_cl = fmax(0.0, fmin(rho_cap, m1_raw));
                double m2_cl = fmax(0.0, fmin(fmax(0.0, rho_cap - m1_cl), m2_raw));
                if (m1_raw > 0.0 && m2_raw > 0.0 && (m1_raw + m2_raw) > rho_cap) {
                    double sm = m1_raw + m2_raw;
                    m1_cl = (m1_raw / sm) * rho_cap;
                    m2_cl = fmax(0.0, rho_cap - m1_cl);
                }
                RealType r_lim = fmax((RealType)0.0, ut[t].rho[c]);
                RealType ar1_st = fmax((RealType)0.0, fmin(r_lim, (RealType)m1_cl));
                RealType ar2_st = fmax((RealType)0.0, fmin(fmax((RealType)0.0, r_lim - ar1_st), (RealType)m2_cl));
                ut[t].arho1[c] = ar1_st;
                ut[t].arho2[c] = ar2_st;
                double rem1 = (m1_raw - (double)ar1_st) * tgt.V_c;
                double rem2 = (m2_raw - (double)ar2_st) * tgt.V_c;

                for (int dep = 0; dep < cb.max_depth && (fabs(rem1) > 1.0e-30 || fabs(rem2) > 1.0e-30); ++dep) {
                    auto dist_sp = [&](int sp_id, double& rem_M) {
                        if (fabs(rem_M) <= 1.0e-30) return;
                        double cap_tot = 0.0;
                        for (int ls = cb.leaf_begin; ls < cb.leaf_end; ++ls) {
                            if (d_leaf_slots[ls].depth_layer != dep) continue;
                            const auto& lf = d_leaf_slots[ls];
                            const auto* lfu = static_cast<const ConservativeTile3D<RealType, true>*>(lf.d_U);
                            double rf = fmax(0.0, (double)lfu[lf.tile_idx].rho[lf.cell_idx]);
                            double m1f = fmax(0.0, fmin(rf, (double)lfu[lf.tile_idx].arho1[lf.cell_idx]));
                            double m2f = fmax(0.0, fmin(fmax(0.0, rf - m1f), (double)lfu[lf.tile_idx].arho2[lf.cell_idx]));
                            double av = (rem_M > 0.0) ? fmax(0.0, rf - m1f - m2f) : ((sp_id == 1) ? m1f : m2f);
                            cap_tot += av * lf.vol;
                        }
                        if (cap_tot <= 1.0e-30) return;
                        double frac = fmin(1.0, fabs(rem_M) / cap_tot);
                        double sgn = (rem_M >= 0.0) ? 1.0 : -1.0;
                        for (int ls = cb.leaf_begin; ls < cb.leaf_end; ++ls) {
                            if (d_leaf_slots[ls].depth_layer != dep) continue;
                            const auto& lf = d_leaf_slots[ls];
                            auto* lfu = static_cast<ConservativeTile3D<RealType, true>*>(lf.d_U);
                            double rf = fmax(0.0, (double)lfu[lf.tile_idx].rho[lf.cell_idx]);
                            double m1f = fmax(0.0, fmin(rf, (double)lfu[lf.tile_idx].arho1[lf.cell_idx]));
                            double m2f = fmax(0.0, fmin(fmax(0.0, rf - m1f), (double)lfu[lf.tile_idx].arho2[lf.cell_idx]));
                            double av = (rem_M > 0.0) ? fmax(0.0, rf - m1f - m2f) : ((sp_id == 1) ? m1f : m2f);
                            double cap = av * lf.vol;
                            if (cap <= 0.0) continue;
                            double dm = (sgn * frac * cap) / lf.vol;
                            RealType rr = fmax((RealType)0.0, lfu[lf.tile_idx].rho[lf.cell_idx]);
                            if (sp_id == 1) {
                                double ov = (double)lfu[lf.tile_idx].arho1[lf.cell_idx];
                                RealType mv = fmax((RealType)0.0, rr - fmax((RealType)0.0, lfu[lf.tile_idx].arho2[lf.cell_idx]));
                                RealType nv = fmax((RealType)0.0, fmin(mv, (RealType)(ov + dm)));
                                lfu[lf.tile_idx].arho1[lf.cell_idx] = nv;
                                rem_M -= ((double)nv - ov) * lf.vol;
                            } else {
                                double ov = (double)lfu[lf.tile_idx].arho2[lf.cell_idx];
                                RealType mv = fmax((RealType)0.0, rr - fmax((RealType)0.0, lfu[lf.tile_idx].arho1[lf.cell_idx]));
                                RealType nv = fmax((RealType)0.0, fmin(mv, (RealType)(ov + dm)));
                                lfu[lf.tile_idx].arho2[lf.cell_idx] = nv;
                                rem_M -= ((double)nv - ov) * lf.vol;
                            }
                            lf.d_dirty_tiles[lf.tile_idx] = 1;
                        }
                    };
                    if (rem1 < 0.0) dist_sp(1, rem1);
                    if (rem2 < 0.0) dist_sp(2, rem2);
                    if (rem1 > 0.0) dist_sp(1, rem1);
                    if (rem2 > 0.0) dist_sp(2, rem2);
                }
            } else {
                ut[t].arho1[c] = (RealType)m1_raw;
                ut[t].arho2[c] = (RealType)m2_raw;
            }
        }
    }
    if (any_touched) tgt.d_owner_dirty_tiles[t] = 1;
}

template <typename RealType, bool IsMultiMaterial>
__global__ void restrict_child_to_coarse_kernel_3d(
    GPUNestedPatchParams3D root_P,
    const GPURestrictEntry3D* __restrict__ d_entries,
    int num_entries,
    bool skip_inactive_tiles
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_entries) return;
    const auto rb = d_entries[idx];
    int pt = (rb.p_li >> 3) + (rb.p_lj >> 3) * rb.p_ntx + (rb.p_lk >> 3) * rb.p_ntx * rb.p_nty;
    int pc = (rb.p_li & 7) + ((rb.p_lj & 7) << 3) + ((rb.p_lk & 7) << 6);
    if (rb.d_coarse_geom && rb.d_coarse_geom[pt].cells[pc].is_boundary) return;

    if (skip_inactive_tiles && rb.d_child_act && rb.d_coarse_act && !rb.d_coarse_act[pt]) {
        bool child_any = false;
        const int ctx0 = rb.c_i0 >> 3, ctx1 = (rb.c_i0 + rb.R - 1) >> 3;
        const int cty0 = rb.c_j0 >> 3, cty1 = (rb.c_j0 + rb.R - 1) >> 3;
        const int ctz0 = rb.c_k0 >> 3, ctz1 = (rb.c_k0 + rb.R - 1) >> 3;
        for (int kz = ctz0; kz <= ctz1 && !child_any; ++kz)
            for (int ky = cty0; ky <= cty1 && !child_any; ++ky)
                for (int kx = ctx0; kx <= ctx1; ++kx)
                    if (rb.d_child_act[kx + ky * rb.c_ntx + kz * rb.c_ntx * rb.c_nty]) { child_any = true; break; }
        if (!child_any) return;
    }

    const auto* c_up = static_cast<const ConservativeTile3D<RealType, IsMultiMaterial>*>(rb.d_child_U);
    const auto* c_sp = static_cast<const PrimitiveTile3D<RealType, IsMultiMaterial>*>(rb.d_child_states);
    auto* p_up = static_cast<ConservativeTile3D<RealType, IsMultiMaterial>*>(rb.d_coarse_U);
    auto* p_sp = static_cast<PrimitiveTile3D<RealType, IsMultiMaterial>*>(rb.d_coarse_states);

    double s_rho = 0, s_rx = 0, s_ry = 0, s_rz = 0, s_E = 0, s_a1 = 0, s_a2 = 0, s_ar1 = 0, s_ar2 = 0;
    double s_r0f = 0, s_E0f = 0, r0c = 0, p0c = 0;
    int zId_c = -1;
    bool same_hz = root_P.strat.enabled != 0;
    const double z_coarse = rb.coarse_zmin + (rb.p_lk + 0.5) * rb.coarse_dx;
    if (same_hz) evalDomainHydrostaticRefGPU(root_P, z_coarse, r0c, p0c, zId_c);

    double max_op = 0, max_imp = 0;
    int f_cnt = 0;
    for (int rk = 0; rk < rb.R; ++rk) {
        int fk = rb.c_k0 + rk;
        double r0_fk = 0, p0_fk = 0, E0_fk = 0;
        if (same_hz) {
            double z_fk = rb.child_zmin + (fk + 0.5) * rb.child_dx;
            int zId_fk = -1;
            evalDomainHydrostaticRefGPU(root_P, z_fk, r0_fk, p0_fk, zId_fk);
            if (zId_fk != zId_c) same_hz = false;
            else E0_fk = evalTotalEnergyDoubleGPU<IsMultiMaterial>(root_P, r0_fk, 0, 0, 0, p0_fk, 0, 0, 0, 0, z_fk);
        }
        for (int rj = 0; rj < rb.R; ++rj) {
            int fj = rb.c_j0 + rj;
            for (int ri = 0; ri < rb.R; ++ri) {
                int fi = rb.c_i0 + ri;
                int ct = (fi >> 3) + (fj >> 3) * rb.c_ntx + (fk >> 3) * rb.c_ntx * rb.c_nty;
                int cc = (fi & 7) + ((fj & 7) << 3) + ((fk & 7) << 6);
                if (rb.d_child_geom && rb.d_child_geom[ct].cells[cc].is_boundary) continue;
                s_rho += (double)c_up[ct].rho[cc]; s_rx += (double)c_up[ct].rhoux[cc];
                s_ry  += (double)c_up[ct].rhouy[cc]; s_rz += (double)c_up[ct].rhouz[cc];
                s_E   += (double)c_up[ct].E[cc];
                s_r0f += r0_fk; s_E0f += E0_fk;
                max_op  = fmax(max_op,  (double)c_sp[ct].peak_overpressure[cc]);
                max_imp = fmax(max_imp, (double)c_sp[ct].peak_impulse[cc]);
                if constexpr (IsMultiMaterial) {
                    s_a1  += (double)c_up[ct].alpha1[cc]; s_a2  += (double)c_up[ct].alpha2[cc];
                    s_ar1 += (double)c_up[ct].arho1[cc];  s_ar2 += (double)c_up[ct].arho2[cc];
                }
                ++f_cnt;
            }
        }
    }
    if (f_cnt > 0) {
        double inv = 1.0 / (double)f_cnt;
        double rho_out = s_rho * inv, E_out = s_E * inv;
        if (same_hz && ((s_a1 + s_a2) * inv < 1.0e-4)) {
            double E0_c = evalTotalEnergyDoubleGPU<IsMultiMaterial>(root_P, r0c, 0, 0, 0, p0c, 0, 0, 0, 0, z_coarse);
            rho_out = fmax(1.0e-8, r0c + (s_rho - s_r0f) * inv);
            E_out   = E0_c + (s_E - s_E0f) * inv;
        }
        p_up[pt].rho[pc]   = (RealType)rho_out;
        p_up[pt].rhoux[pc] = (RealType)(s_rx * inv);
        p_up[pt].rhouy[pc] = (RealType)(s_ry * inv);
        p_up[pt].rhouz[pc] = (RealType)(s_rz * inv);
        p_up[pt].E[pc]     = (RealType)E_out;
        p_sp[pt].peak_overpressure[pc] = fmax(p_sp[pt].peak_overpressure[pc], (RealType)max_op);
        p_sp[pt].peak_impulse[pc]      = fmax(p_sp[pt].peak_impulse[pc],      (RealType)max_imp);
        if constexpr (IsMultiMaterial) {
            p_up[pt].alpha1[pc] = (RealType)(s_a1 * inv); p_up[pt].alpha2[pc] = (RealType)(s_a2 * inv);
            p_up[pt].arho1[pc]  = (RealType)(s_ar1 * inv); p_up[pt].arho2[pc] = (RealType)(s_ar2 * inv);
        }
        rb.d_coarse_dirty_tiles[pt] = 1;
    }
}

} // namespace

void launch_sync_sibling_active_tiles_3d(
    const GPUSiblingCopyDesc3D* d_descs, int num_descs, int* d_changed_flag, cudaStream_t stream, int radius
) {
    if (num_descs <= 0 || !d_descs) return;
    sync_sibling_active_tiles_kernel_3d<<<num_descs, 256, 0, stream>>>(d_descs, num_descs, d_changed_flag, radius);
    CHECK_NESTED_CUDA(cudaGetLastError());
}

void launch_sync_collar_active_tiles_3d(
    const GPUCollarSyncFaceDesc3D* d_descs, int num_descs, bool recorded_only_mode, int* d_changed_flag, cudaStream_t stream, int radius
) {
    if (num_descs <= 0 || !d_descs) return;
    int blocks = (num_descs + 255) / 256;
    sync_collar_active_tiles_kernel_3d<<<blocks, 256, 0, stream>>>(d_descs, num_descs, recorded_only_mode, d_changed_flag, radius);
    CHECK_NESTED_CUDA(cudaGetLastError());
}

template <typename RealType, bool IsMultiMaterial>
void launch_snapshot_collar_3d(
    const GPUNestedPatchParams3D& P,
    const PrimitiveTile3D<RealType, IsMultiMaterial>* d_states,
    const ConservativeTile3D<RealType, IsMultiMaterial>* d_U,
    const GPUCollarCoord3D* d_coords,
    int num_coords,
    GPUCollarSample3D* d_dst_snap,
    cudaStream_t stream
) {
    if (num_coords <= 0 || !d_coords || !d_dst_snap) return;
    int blocks = (num_coords + 255) / 256;
    snapshot_collar_kernel_3d<RealType, IsMultiMaterial><<<blocks, 256, 0, stream>>>(
        P.ntx, P.nty, d_states, d_U, d_coords, num_coords, d_dst_snap);
    CHECK_NESTED_CUDA(cudaGetLastError());
}

template <typename RealType, bool IsMultiMaterial>
void launch_prolongate_halos_3d(
    const GPUNestedPatchParams3D& child_P,
    PrimitiveTile3D<RealType, IsMultiMaterial>* d_child_states,
    ConservativeTile3D<RealType, IsMultiMaterial>* d_child_U,
    const GeometryTile3D* d_child_geom,
    const GPUDonorPatchView3D* d_donor_views,
    const GPUProlongEntry3D* d_entries,
    int num_entries,
    double theta,
    cudaStream_t stream,
    const uint8_t* d_child_active_tiles
) {
    if (num_entries <= 0 || !d_entries) return;
    int blocks = (num_entries + 255) / 256;
    prolongate_halos_kernel_3d<RealType, IsMultiMaterial><<<blocks, 256, 0, stream>>>(
        child_P, d_child_states, d_child_U, d_child_geom, d_donor_views, d_entries, num_entries, theta, d_child_active_tiles);
    CHECK_NESTED_CUDA(cudaGetLastError());
}

template <typename RealType, bool IsMultiMaterial>
void launch_sibling_copy_one_3d(const GPUSiblingCopyDesc3D& desc, cudaStream_t stream) {
    int total = desc.nx * desc.ny * desc.nz;
    if (total <= 0) return;
    int blocks = (total + 255) / 256;
    sibling_copy_one_kernel_3d<RealType, IsMultiMaterial><<<blocks, 256, 0, stream>>>(desc);
    CHECK_NESTED_CUDA(cudaGetLastError());
}

template <typename RealType, bool IsMultiMaterial>
void launch_fill_domain_bc_halos_3d(
    const GPUNestedPatchParams3D& P,
    PrimitiveTile3D<RealType, IsMultiMaterial>* d_states,
    ConservativeTile3D<RealType, IsMultiMaterial>* d_U,
    int64_t alloc_i0, int64_t alloc_j0, int64_t alloc_k0,
    int h_nx, int h_ny, int h_nz,
    int64_t dom_nx_lvl, int64_t dom_ny_lvl, int64_t dom_nz_lvl,
    cudaStream_t stream
) {
    const int64_t alloc_i1 = alloc_i0 + h_nx, alloc_j1 = alloc_j0 + h_ny, alloc_k1 = alloc_k0 + h_nz;
    if (alloc_i0 >= 0 && alloc_i1 <= dom_nx_lvl && alloc_j0 >= 0 && alloc_j1 <= dom_ny_lvl && alloc_k0 >= 0 && alloc_k1 <= dom_nz_lvl) return;

    auto launch_slab = [&](int i0, int ni, int j0, int nj, int k0, int nk, int ax, int sgn, int bc, int l_dom, int h_lim) {
        int tot = ni * nj * nk;
        if (tot <= 0) return;
        fill_domain_bc_slab_kernel_3d<RealType, IsMultiMaterial><<<(tot + 255) / 256, 256, 0, stream>>>(
            P, d_states, d_U, i0, ni, j0, nj, k0, nk, ax, sgn, bc, l_dom, h_lim);
    };

    int j_in0 = (int)std::max<int64_t>(0, -alloc_j0), j_in1 = (int)std::min<int64_t>(h_ny, dom_ny_lvl - alloc_j0);
    int k_in0 = (int)std::max<int64_t>(0, -alloc_k0), k_in1 = (int)std::min<int64_t>(h_nz, dom_nz_lvl - alloc_k0);
    if (alloc_i0 < 0) {
        int li0 = (int)(-alloc_i0);
        launch_slab(0, li0, j_in0, j_in1 - j_in0, k_in0, k_in1 - k_in0, 0, -1, P.bc[0], li0, h_nx);
    }
    if (alloc_i1 > dom_nx_lvl) {
        int li1 = (int)(dom_nx_lvl - alloc_i0);
        launch_slab(li1, P.nx - li1, j_in0, j_in1 - j_in0, k_in0, k_in1 - k_in0, 0, +1, P.bc[1], li1, h_nx);
    }
    int x_span = (alloc_i1 > dom_nx_lvl) ? P.nx : h_nx;
    if (alloc_j0 < 0) {
        int lj0 = (int)(-alloc_j0);
        launch_slab(0, x_span, 0, lj0, k_in0, k_in1 - k_in0, 1, -1, P.bc[2], lj0, h_ny);
    }
    if (alloc_j1 > dom_ny_lvl) {
        int lj1 = (int)(dom_ny_lvl - alloc_j0);
        launch_slab(0, x_span, lj1, P.ny - lj1, k_in0, k_in1 - k_in0, 1, +1, P.bc[3], lj1, h_ny);
    }
    int y_span = (alloc_j1 > dom_ny_lvl) ? P.ny : h_ny;
    if (alloc_k0 < 0) {
        int lk0 = (int)(-alloc_k0);
        launch_slab(0, x_span, 0, y_span, 0, lk0, 2, -1, P.bc[4], lk0, h_nz);
    }
    if (alloc_k1 > dom_nz_lvl) {
        int lk1 = (int)(dom_nz_lvl - alloc_k0);
        launch_slab(0, x_span, 0, y_span, lk1, P.nz - lk1, 2, +1, P.bc[5], lk1, h_nz);
    }
    CHECK_NESTED_CUDA(cudaGetLastError());
}

template <bool IsMultiMaterial>
void launch_commit_fine_register_substep_3d(
    const GPUFineCommitDesc3D* d_descs, int num_descs,
    const GPURootStepArgs3D* d_step_args, double dt_fine_scale_from_root, cudaStream_t stream
) {
    if (num_descs <= 0 || !d_descs) return;
    commit_fine_register_substep_kernel_3d<IsMultiMaterial><<<(num_descs + 255) / 256, 256, 0, stream>>>(
        d_descs, num_descs, d_step_args, dt_fine_scale_from_root);
    CHECK_NESTED_CUDA(cudaGetLastError());
}

template <typename RealType, bool IsMultiMaterial>
void launch_apply_group_reflux_3d(
    const GPURefluxTargetCell3D* d_targets, int num_targets,
    const GPURefluxContrib3D* d_contribs, const GPURefluxLeafSlot3D* d_leaf_slots, cudaStream_t stream
) {
    if (num_targets <= 0 || !d_targets) return;
    apply_group_reflux_kernel_3d<RealType, IsMultiMaterial><<<(num_targets + 255) / 256, 256, 0, stream>>>(
        d_targets, num_targets, d_contribs, d_leaf_slots);
    CHECK_NESTED_CUDA(cudaGetLastError());
}

template <typename RealType, bool IsMultiMaterial>
void launch_restrict_child_to_coarse_3d(
    const GPUNestedPatchParams3D& root_P,
    const GPURestrictEntry3D* d_entries, int num_entries, cudaStream_t stream, bool skip_inactive_tiles
) {
    if (num_entries <= 0 || !d_entries) return;
    restrict_child_to_coarse_kernel_3d<RealType, IsMultiMaterial><<<(num_entries + 255) / 256, 256, 0, stream>>>(
        root_P, d_entries, num_entries, skip_inactive_tiles);
    CHECK_NESTED_CUDA(cudaGetLastError());
}

template void launch_commit_fine_register_substep_3d<false>(const GPUFineCommitDesc3D*, int, const GPURootStepArgs3D*, double, cudaStream_t);
template void launch_commit_fine_register_substep_3d<true>(const GPUFineCommitDesc3D*, int, const GPURootStepArgs3D*, double, cudaStream_t);

#define INSTANTIATE_NESTED_COUPLING(T, M) \
    template void launch_snapshot_collar_3d<T, M>(const GPUNestedPatchParams3D&, const PrimitiveTile3D<T, M>*, const ConservativeTile3D<T, M>*, const GPUCollarCoord3D*, int, GPUCollarSample3D*, cudaStream_t); \
    template void launch_prolongate_halos_3d<T, M>(const GPUNestedPatchParams3D&, PrimitiveTile3D<T, M>*, ConservativeTile3D<T, M>*, const GeometryTile3D*, const GPUDonorPatchView3D*, const GPUProlongEntry3D*, int, double, cudaStream_t, const uint8_t*); \
    template void launch_sibling_copy_one_3d<T, M>(const GPUSiblingCopyDesc3D&, cudaStream_t); \
    template void launch_fill_domain_bc_halos_3d<T, M>(const GPUNestedPatchParams3D&, PrimitiveTile3D<T, M>*, ConservativeTile3D<T, M>*, int64_t, int64_t, int64_t, int, int, int, int64_t, int64_t, int64_t, cudaStream_t); \
    template void launch_apply_group_reflux_3d<T, M>(const GPURefluxTargetCell3D*, int, const GPURefluxContrib3D*, const GPURefluxLeafSlot3D*, cudaStream_t); \
    template void launch_restrict_child_to_coarse_3d<T, M>(const GPUNestedPatchParams3D&, const GPURestrictEntry3D*, int, cudaStream_t, bool);

INSTANTIATE_NESTED_COUPLING(float, false)
INSTANTIATE_NESTED_COUPLING(float, true)
INSTANTIATE_NESTED_COUPLING(double, false)
INSTANTIATE_NESTED_COUPLING(double, true)

} // namespace NestedGPU
} // namespace Blast

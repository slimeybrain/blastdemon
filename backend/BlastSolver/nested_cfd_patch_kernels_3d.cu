#include "nested_cfd_patch_kernels_3d.cuh"

namespace Blast {
namespace NestedGPU {

namespace {

__device__ inline bool pointInChargeGPU(const ::Charge3DParams& c, double px, double py, double pz) {
    double dx = px - c.x, dy = py - c.y, dz = pz - c.z;
    double x_loc = dx, y_loc = dy, z_loc = dz;
    if (c.rot_x != 0.0 || c.rot_y != 0.0 || c.rot_z != 0.0) {
        const double deg2rad = 3.14159265358979323846 / 180.0;
        double ax = c.rot_x * deg2rad, ay = c.rot_y * deg2rad, az = c.rot_z * deg2rad;
        double cx = cos(ax), sx = sin(ax), cy = cos(ay), sy = sin(ay), cz = cos(az), sz = sin(az);
        double x1 = cz * dx + sz * dy, y1 = -sz * dx + cz * dy, z1 = dz;
        double x2 = cy * x1 - sy * z1, y2 = y1, z2 = sy * x1 + cy * z1;
        x_loc = x2; y_loc = cx * y2 + sx * z2; z_loc = -sx * y2 + cx * z2;
    }
    if (c.shape_type == 0) return (dx * dx + dy * dy + dz * dz) <= c.radius * c.radius;
    if (c.shape_type == 1) return fabs(x_loc) <= 0.5 * c.lx && fabs(y_loc) <= 0.5 * c.ly && fabs(z_loc) <= 0.5 * c.lz;
    if (c.shape_type == 2) return (x_loc * x_loc + y_loc * y_loc) <= c.radius * c.radius && fabs(z_loc) <= 0.5 * c.height;
    return false;
}

template <typename RealType, bool IsMultiMaterial>
__device__ inline void computeNestedTimeDerivGPU(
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
__global__ void __launch_bounds__(512) init_stratified_patch_kernel_3d(
    GPUNestedPatchParams3D P,
    PrimitiveTile3D<RealType, IsMultiMaterial>* d_states,
    ConservativeTile3D<RealType, IsMultiMaterial>* d_U,
    uint8_t* d_active_tiles,
    const uint8_t* d_perm_covered_tiles,
    ::Charge3DParams charge
) {
    int t = blockIdx.x;
    if (t >= P.total_tiles) return;
    int tx = t % P.ntx, ty = (t / P.ntx) % P.nty, tz = t / (P.ntx * P.nty);
    int lx = threadIdx.x & 7, ly = (threadIdx.x >> 3) & 7, lz = threadIdx.x >> 6;
    int c = threadIdx.x;
    int gx = tx * 8 + lx, gy = ty * 8 + ly, gz = tz * 8 + lz;

    if (c == 0) {
        bool perm_cov = d_perm_covered_tiles && d_perm_covered_tiles[t];
        d_active_tiles[t] = perm_cov ? 0 : 1;
    }

    auto& st = d_states[t];
    auto& ut = d_U[t];
    st.floor_status[c] = 0;
    st.peak_overpressure[c] = (RealType)0.0;
    st.peak_impulse[c] = (RealType)0.0;

    if (gx >= P.nx || gy >= P.ny || gz >= P.nz) {
        st.rho[c] = (RealType)P.ambient_rho;
        st.ux[c] = st.uy[c] = st.uz[c] = (RealType)0.0;
        st.p[c] = (RealType)P.ambient_p;
        ut.rho[c] = (RealType)P.ambient_rho;
        ut.rhoux[c] = ut.rhouy[c] = ut.rhouz[c] = (RealType)0.0;
        ut.E[c] = (RealType)(P.ambient_p / (P.gamma - 1.0));
        if constexpr (IsMultiMaterial) {
            st.alpha1[c] = st.alpha2[c] = st.arho1[c] = st.arho2[c] = (RealType)0.0;
            ut.alpha1[c] = ut.alpha2[c] = ut.arho1[c] = ut.arho2[c] = (RealType)0.0;
        }
        return;
    }

    const double xc = P.xmin + (gx + 0.5) * P.dx;
    const double yc = P.ymin + (gy + 0.5) * P.dx;
    const double zc = P.zmin + (gz + 0.5) * P.dx;

    double bg_rho = P.ambient_rho, bg_p = P.ambient_p;
    int zId = 0;
    evalDomainHydrostaticRefGPU(P, zc, bg_rho, bg_p, zId);

    double frac = 0.0;
    if (charge.radius > 0.0 || charge.lx > 0.0) {
        const double sub = P.dx * 0.25;
        int inside = 0;
        for (int sk = 0; sk < 4; ++sk) {
            double sz = zc - 0.5 * P.dx + (sk + 0.5) * sub;
            for (int sj = 0; sj < 4; ++sj) {
                double sy = yc - 0.5 * P.dx + (sj + 0.5) * sub;
                for (int si = 0; si < 4; ++si) {
                    double sx = xc - 0.5 * P.dx + (si + 0.5) * sub;
                    if (pointInChargeGPU(charge, sx, sy, sz)) ++inside;
                }
            }
        }
        frac = static_cast<double>(inside) / 64.0;
    }

    double rho = bg_rho, p = bg_p, a1 = 0.0, a2 = 0.0, ar1 = 0.0, ar2 = 0.0;
    if (frac > 0.0) {
        if constexpr (IsMultiMaterial) {
            a2 = frac;
            ar2 = frac * P.unreacted.rho0;
            rho = (1.0 - frac) * bg_rho + ar2;
            double p_solid = (double)MultiMat::getReferencePressure_Unreacted<RealType>(P.unreacted);
            p = (1.0 - frac) * bg_p + frac * fmax(bg_p, p_solid);
        } else {
            rho = frac * P.unreacted.rho0 + (1.0 - frac) * bg_rho;
            double p_high = (P.gamma - 1.0) * P.unreacted.rho0 * P.det_energy;
            p = frac * p_high + (1.0 - frac) * bg_p;
        }
    }

    const double E_tot = evalTotalEnergyDoubleGPU<IsMultiMaterial>(P, rho, 0.0, 0.0, 0.0, p, a1, a2, ar1, ar2, zc);
    st.rho[c] = (RealType)rho;
    st.ux[c] = st.uy[c] = st.uz[c] = (RealType)0.0;
    st.p[c] = (RealType)p;
    ut.rho[c] = (RealType)rho;
    ut.rhoux[c] = ut.rhouy[c] = ut.rhouz[c] = (RealType)0.0;
    ut.E[c] = (RealType)E_tot;
    if constexpr (IsMultiMaterial) {
        st.alpha1[c] = (RealType)a1; st.alpha2[c] = (RealType)a2;
        st.arho1[c]  = (RealType)ar1; st.arho2[c] = (RealType)ar2;
        ut.alpha1[c] = (RealType)a1; ut.alpha2[c] = (RealType)a2;
        ut.arho1[c]  = (RealType)ar1; ut.arho2[c] = (RealType)ar2;
    }
}

template <typename RealType, bool IsMultiMaterial>
__global__ void __launch_bounds__(512) sync_cons_from_prim_kernel_3d(
    GPUNestedPatchParams3D P,
    const PrimitiveTile3D<RealType, IsMultiMaterial>* __restrict__ d_states,
    ConservativeTile3D<RealType, IsMultiMaterial>* __restrict__ d_U
) {
    int t = blockIdx.x;
    if (t >= P.total_tiles) return;
    int tz = t / (P.ntx * P.nty);
    int c = threadIdx.x;
    int gz = tz * 8 + (c >> 6);
    const double zc = P.zmin + (gz + 0.5) * P.dx;

    const auto& s = d_states[t];
    auto& u = d_U[t];
    const double rho = (double)s.rho[c];
    const double ux  = (double)s.ux[c];
    const double uy  = (double)s.uy[c];
    const double uz  = (double)s.uz[c];
    const double p   = (double)s.p[c];
    double a1 = 0.0, a2 = 0.0, ar1 = 0.0, ar2 = 0.0;
    if constexpr (IsMultiMaterial) {
        a1 = (double)s.alpha1[c]; a2 = (double)s.alpha2[c];
        ar1 = (double)s.arho1[c]; ar2 = (double)s.arho2[c];
        u.alpha1[c] = s.alpha1[c]; u.alpha2[c] = s.alpha2[c];
        u.arho1[c]  = s.arho1[c];  u.arho2[c]  = s.arho2[c];
    }
    u.rho[c]   = s.rho[c];
    u.rhoux[c] = s.rho[c] * s.ux[c];
    u.rhouy[c] = s.rho[c] * s.uy[c];
    u.rhouz[c] = s.rho[c] * s.uz[c];
    u.E[c]     = (RealType)evalTotalEnergyDoubleGPU<IsMultiMaterial>(P, rho, ux, uy, uz, p, a1, a2, ar1, ar2, zc);
}

template <typename RealType, bool IsMultiMaterial>
__global__ void __launch_bounds__(512) mark_active_tiles_kernel_3d(
    GPUNestedPatchParams3D P,
    const PrimitiveTile3D<RealType, IsMultiMaterial>* __restrict__ d_states,
    uint8_t* __restrict__ d_temp_active,
    const uint8_t* __restrict__ d_perm_covered_tiles,
    bool halo_only_mode
) {
    int t = blockIdx.x;
    if (t >= P.total_tiles) return;
    if (d_perm_covered_tiles && d_perm_covered_tiles[t]) {
        if (threadIdx.x == 0) d_temp_active[t] = 0;
        return;
    }
    if (P.strat.enabled) {
        if (threadIdx.x == 0) d_temp_active[t] = 1;
        return;
    }
    __shared__ int s_act;
    if (threadIdx.x == 0) s_act = 0;
    __syncthreads();

    int tx = t % P.ntx, ty = (t / P.ntx) % P.nty, tz = t / (P.ntx * P.nty);
    int c = threadIdx.x;
    int gx = tx * 8 + (c & 7), gy = ty * 8 + ((c >> 3) & 7), gz = tz * 8 + (c >> 6);
    const int G = P.ghost_margin;

    bool check_cell = false;
    if (gx < P.nx && gy < P.ny && gz < P.nz) {
        if (halo_only_mode) {
            if (G > 0) {
                bool in_w = (gx >= G - 1 && gx <= P.nx - G && gy >= G - 1 && gy <= P.ny - G && gz >= G - 1 && gz <= P.nz - G);
                bool in_i = (gx >= G && gx < P.nx - G && gy >= G && gy < P.ny - G && gz >= G && gz < P.nz - G);
                check_cell = in_w && !in_i;
            }
        } else if (G > 0) {
            check_cell = (gx >= G - 1 && gx <= P.nx - G && gy >= G - 1 && gy <= P.ny - G && gz >= G - 1 && gz <= P.nz - G);
        } else {
            check_cell = true;
        }
    }

    if (check_cell) {
        const auto& st = d_states[t];
        double u2 = (double)(st.ux[c] * st.ux[c] + st.uy[c] * st.uy[c] + st.uz[c] * st.uz[c]);
        double dp = fabs((double)st.p[c] - P.ambient_p);
        double a1 = 0.0, a2 = 0.0;
        if constexpr (IsMultiMaterial) { a1 = (double)st.alpha1[c]; a2 = (double)st.alpha2[c]; }
        const bool fp32_tol = (sizeof(RealType) == 4) && !P.strat.enabled;
        const double dp_tol = (fp32_tol ? 1.0e-5 : 1.0e-12) * P.ambient_p;
        const double u2_tol = fp32_tol ? 1.0e-12 : 1.0e-26;
        const double a_tol  = fp32_tol ? 1.0e-6  : 1.0e-12;
        if (a1 > a_tol || a2 > a_tol || dp > dp_tol || u2 > u2_tol) {
            atomicExch(&s_act, 1);
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) d_temp_active[t] = (uint8_t)s_act;
}

__global__ void dilate_active_tiles_r2_kernel_3d(
    int ntx, int nty, int ntz, int total_tiles,
    const uint8_t* __restrict__ d_temp_active,
    uint8_t* __restrict__ d_active_tiles,
    const uint8_t* __restrict__ d_perm_covered_tiles,
    bool additive_or,
    int radius
) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= total_tiles) return;
    if (d_perm_covered_tiles && d_perm_covered_tiles[t]) {
        d_active_tiles[t] = 0;
        return;
    }
    int tx = t % ntx, ty = (t / ntx) % nty, tz = t / (ntx * nty);
    uint8_t act = additive_or ? d_active_tiles[t] : 0;
    if (!act) {
        for (int dz = -radius; dz <= radius && !act; ++dz) {
            int nz = tz + dz; if (nz < 0 || nz >= ntz) continue;
            for (int dy = -radius; dy <= radius && !act; ++dy) {
                int ny = ty + dy; if (ny < 0 || ny >= nty) continue;
                for (int dx = -radius; dx <= radius; ++dx) {
                    int nx = tx + dx; if (nx < 0 || nx >= ntx) continue;
                    if (d_temp_active[nx + ny * ntx + nz * ntx * nty]) { act = 1; break; }
                }
            }
        }
    }
    d_active_tiles[t] = act;
}

__global__ void or_min_active_tiles_kernel_3d(
    uint8_t* d_active_tiles,
    uint8_t* d_min_active_tiles,
    const uint8_t* d_perm_covered_tiles,
    int total_tiles,
    bool update_min_from_act
) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= total_tiles) return;
    if (d_perm_covered_tiles && d_perm_covered_tiles[t]) {
        d_active_tiles[t] = 0;
        if (update_min_from_act) d_min_active_tiles[t] = 0;
        return;
    }
    if (update_min_from_act) {
        if (d_active_tiles[t]) d_min_active_tiles[t] = 1;
    } else {
        if (d_min_active_tiles[t]) d_active_tiles[t] = 1;
    }
}

template <typename RealType, bool IsMultiMaterial>
__global__ void __launch_bounds__(512) compute_patch_max_rate_kernel_3d(
    GPUNestedPatchParams3D P,
    const PrimitiveTile3D<RealType, IsMultiMaterial>* __restrict__ d_states,
    const GeometryTile3D* __restrict__ d_geom,
    const uint8_t* __restrict__ d_active_tiles,
    const uint8_t* __restrict__ d_covered_cells,
    unsigned long long* d_max_rate_bits
) {
    int t = blockIdx.x;
    if (t >= P.total_tiles || !d_active_tiles[t]) return;

    __shared__ double s_max[512];
    int c = threadIdx.x;
    int tx = t % P.ntx, ty = (t / P.ntx) % P.nty, tz = t / (P.ntx * P.nty);
    int gx = tx * 8 + (c & 7), gy = ty * 8 + ((c >> 3) & 7), gz = tz * 8 + (c >> 6);
    const int G = P.ghost_margin;

    double my_s = 0.0;
    bool valid = (gx >= G && gx < P.nx - G && gy >= G && gy < P.ny - G && gz >= G && gz < P.nz - G);
    if (valid && d_covered_cells && d_covered_cells[(size_t)t * 512 + c]) valid = false;
    if (valid && d_geom && P.has_loaded_geom && d_geom[t].cells[c].is_boundary) valid = false;

    if (valid) {
        const auto& st = d_states[t];
        NestedCellStateGPU<RealType, IsMultiMaterial> s{};
        s.rho = st.rho[c]; s.ux = st.ux[c]; s.uy = st.uy[c]; s.uz = st.uz[c]; s.p = st.p[c];
        if constexpr (IsMultiMaterial) {
            s.alpha1 = st.alpha1[c]; s.alpha2 = st.alpha2[c];
            s.arho1  = st.arho1[c];  s.arho2  = st.arho2[c];
        }
        const double zc = P.zmin + (gz + 0.5) * P.dx;
        RealType cs = evalSoundSpeedGPU<RealType, IsMultiMaterial>(P, s, zc);
        if constexpr (IsMultiMaterial) {
            if (s.alpha2 > (RealType)1e-4 && s.arho2 > (RealType)10.0 && P.det_vel > 0.0) {
                cs = fmax(cs, (RealType)P.det_vel);
            }
        }
        RealType sp = fabs(s.ux) + fabs(s.uy) + fabs(s.uz) + (RealType)3.0 * cs;
        my_s = (double)sp;
    }

    s_max[c] = my_s;
    __syncthreads();
    for (int s = 256; s > 0; s >>= 1) {
        if (c < s && s_max[c + s] > s_max[c]) s_max[c] = s_max[c + s];
        __syncthreads();
    }
    if (c == 0 && s_max[0] > 0.0) {
        double rate = s_max[0] / (P.dx * static_cast<double>(P.cumulative_ratio));
        atomicMaxDoublePosGPU(d_max_rate_bits, rate);
    }
}

} // namespace

template <typename RealType, bool IsMultiMaterial>
void launch_init_stratified_patch_3d(
    const GPUNestedPatchParams3D& P,
    PrimitiveTile3D<RealType, IsMultiMaterial>* d_states,
    ConservativeTile3D<RealType, IsMultiMaterial>* d_U,
    uint8_t* d_active_tiles,
    const uint8_t* d_perm_covered_tiles,
    const Charge3DParams& charge,
    cudaStream_t stream
) {
    if (P.total_tiles <= 0) return;
    init_stratified_patch_kernel_3d<RealType, IsMultiMaterial><<<P.total_tiles, 512, 0, stream>>>(
        P, d_states, d_U, d_active_tiles, d_perm_covered_tiles, charge);
    CHECK_NESTED_CUDA(cudaGetLastError());
}

template <typename RealType, bool IsMultiMaterial>
void launch_sync_cons_from_prim_3d(
    const GPUNestedPatchParams3D& P,
    const PrimitiveTile3D<RealType, IsMultiMaterial>* d_states,
    ConservativeTile3D<RealType, IsMultiMaterial>* d_U,
    cudaStream_t stream
) {
    if (P.total_tiles <= 0) return;
    sync_cons_from_prim_kernel_3d<RealType, IsMultiMaterial><<<P.total_tiles, 512, 0, stream>>>(P, d_states, d_U);
    CHECK_NESTED_CUDA(cudaGetLastError());
}

template <typename RealType, bool IsMultiMaterial>
void launch_check_and_dilate_active_tiles_3d(
    const GPUNestedPatchParams3D& P,
    const PrimitiveTile3D<RealType, IsMultiMaterial>* d_states,
    uint8_t* d_active_tiles,
    uint8_t* d_temp_active,
    const uint8_t* d_perm_covered_tiles,
    cudaStream_t stream
) {
    if (P.total_tiles <= 0) return;
    mark_active_tiles_kernel_3d<RealType, IsMultiMaterial><<<P.total_tiles, 512, 0, stream>>>(
        P, d_states, d_temp_active, d_perm_covered_tiles, false);
    int blocks = (P.total_tiles + 255) / 256;
    const int radius = (sizeof(RealType) == 4 && P.spatial_order >= 2 && !P.strat.enabled) ? 1 : 2;
    dilate_active_tiles_r2_kernel_3d<<<blocks, 256, 0, stream>>>(
        P.ntx, P.nty, P.ntz, P.total_tiles, d_temp_active, d_active_tiles, d_perm_covered_tiles, false, radius);
    CHECK_NESTED_CUDA(cudaGetLastError());
}

template <typename RealType, bool IsMultiMaterial>
void launch_wake_halo_tiles_3d(
    const GPUNestedPatchParams3D& P,
    const PrimitiveTile3D<RealType, IsMultiMaterial>* d_states,
    uint8_t* d_active_tiles,
    uint8_t* d_temp_active,
    const uint8_t* d_perm_covered_tiles,
    cudaStream_t stream
) {
    if (P.total_tiles <= 0 || P.ghost_margin <= 0) return;
    mark_active_tiles_kernel_3d<RealType, IsMultiMaterial><<<P.total_tiles, 512, 0, stream>>>(
        P, d_states, d_temp_active, d_perm_covered_tiles, true);
    int blocks = (P.total_tiles + 255) / 256;
    const int radius = (sizeof(RealType) == 4 && P.spatial_order >= 2 && !P.strat.enabled) ? 1 : 2;
    dilate_active_tiles_r2_kernel_3d<<<blocks, 256, 0, stream>>>(
        P.ntx, P.nty, P.ntz, P.total_tiles, d_temp_active, d_active_tiles, d_perm_covered_tiles, true, radius);
    CHECK_NESTED_CUDA(cudaGetLastError());
}

void launch_or_min_active_tiles_3d(
    uint8_t* d_active_tiles,
    uint8_t* d_min_active_tiles,
    const uint8_t* d_perm_covered_tiles,
    int total_tiles,
    bool update_min_from_act,
    cudaStream_t stream
) {
    if (total_tiles <= 0) return;
    int blocks = (total_tiles + 255) / 256;
    or_min_active_tiles_kernel_3d<<<blocks, 256, 0, stream>>>(
        d_active_tiles, d_min_active_tiles, d_perm_covered_tiles, total_tiles, update_min_from_act);
    CHECK_NESTED_CUDA(cudaGetLastError());
}

template <typename RealType, bool IsMultiMaterial>
void launch_compute_patch_max_rate_3d(
    const GPUNestedPatchParams3D& P,
    const PrimitiveTile3D<RealType, IsMultiMaterial>* d_states,
    const GeometryTile3D* d_geom,
    const uint8_t* d_active_tiles,
    const uint8_t* d_covered_cells,
    unsigned long long* d_max_rate_bits,
    cudaStream_t stream
) {
    if (P.total_tiles <= 0) return;
    compute_patch_max_rate_kernel_3d<RealType, IsMultiMaterial><<<P.total_tiles, 512, 0, stream>>>(
        P, d_states, d_geom, d_active_tiles, d_covered_cells, d_max_rate_bits);
    CHECK_NESTED_CUDA(cudaGetLastError());
}

#define INSTANTIATE_NESTED_PATCH_PART1(T, M) \
    template void launch_init_stratified_patch_3d<T, M>(const GPUNestedPatchParams3D&, PrimitiveTile3D<T, M>*, ConservativeTile3D<T, M>*, uint8_t*, const uint8_t*, const Charge3DParams&, cudaStream_t); \
    template void launch_sync_cons_from_prim_3d<T, M>(const GPUNestedPatchParams3D&, const PrimitiveTile3D<T, M>*, ConservativeTile3D<T, M>*, cudaStream_t); \
    template void launch_check_and_dilate_active_tiles_3d<T, M>(const GPUNestedPatchParams3D&, const PrimitiveTile3D<T, M>*, uint8_t*, uint8_t*, const uint8_t*, cudaStream_t); \
    template void launch_wake_halo_tiles_3d<T, M>(const GPUNestedPatchParams3D&, const PrimitiveTile3D<T, M>*, uint8_t*, uint8_t*, const uint8_t*, cudaStream_t); \
    template void launch_compute_patch_max_rate_3d<T, M>(const GPUNestedPatchParams3D&, const PrimitiveTile3D<T, M>*, const GeometryTile3D*, const uint8_t*, const uint8_t*, unsigned long long*, cudaStream_t);

INSTANTIATE_NESTED_PATCH_PART1(float, false)
INSTANTIATE_NESTED_PATCH_PART1(float, true)
INSTANTIATE_NESTED_PATCH_PART1(double, false)
INSTANTIATE_NESTED_PATCH_PART1(double, true)

} // namespace NestedGPU
} // namespace Blast

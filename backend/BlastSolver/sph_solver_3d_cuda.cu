#include "sph_solver_3d_cuda.hpp"
#include <cuda_runtime.h>
#include <cmath>
#include <algorithm>
#include <cstring>

namespace Blast {

namespace {

constexpr int SPH_CUDA_BLOCK = 256;
constexpr int SPH_RED_BLOCK  = 256;
constexpr int SPH_MAX_RED_BLOCKS = 1024;

template <typename T>
__device__ __forceinline__ T devMin(T a, T b) {
    return (a < b) ? a : b;
}

template <typename T>
__device__ __forceinline__ T devMax(T a, T b) {
    return (a > b) ? a : b;
}

template <typename T>
__device__ __forceinline__ T devClamp(T v, T lo, T hi) {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

// Pod Device View passed by value via CUDA constant parameter bank
template <typename RealType>
struct SPHDeviceView3D {
    size_t count;
    size_t capacity;
    uint32_t hash_size;
    uint32_t hash_mask;
    RealType h_base;
    RealType h_max_cur;
    RealType level_h_max[3];
    uint32_t level_count[3];

    RealType *x, *y, *z;
    RealType *vx, *vy, *vz;
    RealType *v0x, *v0y, *v0z;
    RealType *ax, *ay, *az;

    RealType *mass, *vol, *vol0, *rho;
    RealType *p, *e, *dm_dt, *de_dt;
    RealType *h, *h0, *c_sound, *omega_h;

    RealType *sxx, *syy, *szz, *sxy, *syz, *szx;
    RealType *eps_p, *damage, *temperature;
    RealType *lambda, *t_arrival, *s_shock, *weibull_factor;

    RealType *B_inv, *grad_p, *grad_rho, *L_vel;
    RealType *div_v0, *nbr_count;
    RealType *F_def, *X0;

    uint32_t *uid;
    int32_t *object_id, *contact_group;
    int8_t  *ale_mode;
    uint8_t *h_level, *flags;

    const MaterialTable3D* materials;
    int num_materials;
    const SPHRigidBoxObstacle3D* rigid_boxes;
    int num_rigid_boxes;

    RealType *rk_x0, *rk_y0, *rk_z0;
    RealType *rk_px0, *rk_py0, *rk_pz0;
    RealType *rk_m0, *rk_vol0_stage, *rk_Etot0;

    int32_t *cell_head_pool;
    int32_t *cell_end_pool;
    uint64_t *cell_key_pool;
    RealType *sorted_xyzh;
    SPHVec4<RealType> *pack_p1_vel_vol;
    SPHVec4<RealType> *pack_p1_prho_dmg;
    SPHVec4<RealType> *pack_f_hydro0;
    SPHVec4<RealType> *pack_f_hydro1;
    SPHVec4<RealType> *pack_f_stress0;
    SPHVec4<RealType> *pack_f_stress1;
    SPHVec4<RealType> *pack_muscl;
    SPHVec4<RealType> *surf_normal;
    uint32_t *pack_f_flags;

    RealType wall_pos[6];
    MPMBoundaryCondition3D bcs[6];
    LysmerDashpotParams lysmer;
    RealType gravity[3];
    bool has_gravity;
    SPHSolverConfig3D cfg;
};

// ============================================================================
// Warp-Shuffle Reduction Primitives (FP32 & FP64)
// ============================================================================

template <typename T>
__device__ __forceinline__ T warpReduceMin(T val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        T other = __shfl_down_sync(0xFFFFFFFFu, val, offset);
        if (other < val) val = other;
    }
    return val;
}

template <typename T>
__device__ __forceinline__ T warpReduceMax(T val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        T other = __shfl_down_sync(0xFFFFFFFFu, val, offset);
        if (other > val) val = other;
    }
    return val;
}

template <typename T>
__device__ __forceinline__ T warpReduceSum(T val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xFFFFFFFFu, val, offset);
    }
    return val;
}

__device__ __forceinline__ uint64_t warpReduceSumU64(uint64_t val) {
    unsigned long long v = static_cast<unsigned long long>(val);
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, offset);
    }
    return static_cast<uint64_t>(v);
}

// ============================================================================
// Two-Stage Block Reductions: h_max, CFL (dt_min, v_max), and Diagnostics
// ============================================================================

template <typename RealType>
__global__ void reduceHMaxStage1Kernel(
    size_t N, RealType h_base, const RealType* __restrict__ h, const uint8_t* __restrict__ flags,
    RealType* __restrict__ block_max
) {
    RealType local_max = h_base;
    const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < N; i += stride) {
        if (flags[i] & SPHParticleFlags::Active) {
            const RealType hi = h[i];
            if (hi > local_max) local_max = hi;
        }
    }

    local_max = warpReduceMax(local_max);
    __shared__ RealType s_max[SPH_RED_BLOCK / 32];
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
    if (lane == 0) s_max[wid] = local_max;
    __syncthreads();

    if (wid == 0) {
        RealType v = (lane < (SPH_RED_BLOCK / 32)) ? s_max[lane] : h_base;
        v = warpReduceMax(v);
        if (lane == 0) block_max[blockIdx.x] = v;
    }
}

template <typename RealType>
__global__ void reduceHMaxStage2Kernel(
    int num_blocks, RealType h_base, const RealType* __restrict__ block_max, RealType* __restrict__ out_max
) {
    RealType local_max = h_base;
    for (int i = threadIdx.x; i < num_blocks; i += blockDim.x) {
        const RealType v = block_max[i];
        if (v > local_max) local_max = v;
    }
    local_max = warpReduceMax(local_max);
    __shared__ RealType s_max[SPH_RED_BLOCK / 32];
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
    if (lane == 0) s_max[wid] = local_max;
    __syncthreads();

    if (wid == 0) {
        RealType v = (lane < (SPH_RED_BLOCK / 32)) ? s_max[lane] : h_base;
        v = warpReduceMax(v);
        if (lane == 0) out_max[0] = v;
    }
}

template <typename RealType>
__global__ void reduceCFLStage1Kernel(
    size_t N,
    const RealType* __restrict__ vx,
    const RealType* __restrict__ vy,
    const RealType* __restrict__ vz,
    const RealType* __restrict__ ax,
    const RealType* __restrict__ ay,
    const RealType* __restrict__ az,
    const RealType* __restrict__ mass,
    const RealType* __restrict__ h,
    const RealType* __restrict__ c_sound,
    uint8_t* __restrict__ flags,
    bool enable_ts_erosion,
    float ts_erosion_factor,
    float initial_dt,
    float cfl,
    RealType* __restrict__ block_dt_min,
    RealType* __restrict__ block_v_max
) {
    RealType dt_min = static_cast<RealType>(1.0e10);
    RealType v_max  = static_cast<RealType>(0.0);
    const RealType cfl_safe = devMax(static_cast<RealType>(0.05), static_cast<RealType>(cfl));

    const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < N; i += stride) {
        const uint8_t fl = flags[i];
        if (!(fl & SPHParticleFlags::Active)) continue;
        if (fl & SPHParticleFlags::IsFixed) continue;

        const RealType u = vx[i], v = vy[i], w = vz[i];
        const RealType vm = std::sqrt(u * u + v * v + w * w);
        if (vm > v_max) v_max = vm;
        if (fl & SPHParticleFlags::IsRigid) continue;

        const RealType sig_vel = devMax(static_cast<RealType>(1.0), c_sound[i] + vm);
        RealType dt_i = h[i] / sig_vel;
        if (ax && ay && az && mass) {
            const RealType m_safe = devMax(static_cast<RealType>(1.0e-24), mass[i]);
            const RealType am = std::sqrt(ax[i] * ax[i] + ay[i] * ay[i] + az[i] * az[i]) / m_safe;
            if (am > static_cast<RealType>(1.0e-6)) {
                const RealType dt_acc = (static_cast<RealType>(0.25) * std::sqrt(h[i] / am)) / cfl_safe;
                if (dt_acc < dt_i) dt_i = dt_acc;
            }
        }
        if (enable_ts_erosion && initial_dt > 0.0f &&
            static_cast<float>(dt_i) * cfl < ts_erosion_factor * initial_dt) {
            flags[i] = static_cast<uint8_t>(fl & static_cast<uint8_t>(~SPHParticleFlags::Active));
            continue;
        }
        if (dt_i < dt_min) dt_min = dt_i;
    }

    dt_min = warpReduceMin(dt_min);
    v_max  = warpReduceMax(v_max);

    __shared__ RealType s_dt[SPH_RED_BLOCK / 32];
    __shared__ RealType s_vm[SPH_RED_BLOCK / 32];
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
    if (lane == 0) {
        s_dt[wid] = dt_min;
        s_vm[wid] = v_max;
    }
    __syncthreads();

    if (wid == 0) {
        RealType d = (lane < (SPH_RED_BLOCK / 32)) ? s_dt[lane] : static_cast<RealType>(1.0e10);
        RealType m = (lane < (SPH_RED_BLOCK / 32)) ? s_vm[lane] : static_cast<RealType>(0.0);
        d = warpReduceMin(d);
        m = warpReduceMax(m);
        if (lane == 0) {
            block_dt_min[blockIdx.x] = d;
            block_v_max[blockIdx.x]  = m;
        }
    }
}

template <typename RealType>
__global__ void reduceCFLStage2Kernel(
    int num_blocks,
    const RealType* __restrict__ block_dt_min,
    const RealType* __restrict__ block_v_max,
    RealType* __restrict__ out_pair
) {
    RealType dt_min = static_cast<RealType>(1.0e10);
    RealType v_max  = static_cast<RealType>(0.0);
    for (int i = threadIdx.x; i < num_blocks; i += blockDim.x) {
        const RealType d = block_dt_min[i];
        const RealType m = block_v_max[i];
        if (d < dt_min) dt_min = d;
        if (m > v_max)  v_max  = m;
    }

    dt_min = warpReduceMin(dt_min);
    v_max  = warpReduceMax(v_max);

    __shared__ RealType s_dt[SPH_RED_BLOCK / 32];
    __shared__ RealType s_vm[SPH_RED_BLOCK / 32];
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
    if (lane == 0) {
        s_dt[wid] = dt_min;
        s_vm[wid] = v_max;
    }
    __syncthreads();

    if (wid == 0) {
        RealType d = (lane < (SPH_RED_BLOCK / 32)) ? s_dt[lane] : static_cast<RealType>(1.0e10);
        RealType m = (lane < (SPH_RED_BLOCK / 32)) ? s_vm[lane] : static_cast<RealType>(0.0);
        d = warpReduceMin(d);
        m = warpReduceMax(m);
        if (lane == 0) {
            out_pair[0] = d;
            out_pair[1] = m;
        }
    }
}

template <typename RealType>
__global__ void reduceDiagnosticsStage1Kernel(
    size_t N,
    const uint8_t* __restrict__ flags,
    const RealType* __restrict__ nbr_count,
    const RealType* __restrict__ h,
    const RealType* __restrict__ h0,
    SPHDiagAccum3D* __restrict__ partials
) {
    uint64_t act = 0;
    uint64_t ero = 0;
    double nbr_sum = 0.0;
    double max_hr  = 1.0;

    const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < N; i += stride) {
        if (flags[i] & SPHParticleFlags::Active) {
            act += 1ULL;
            nbr_sum += static_cast<double>(nbr_count[i]);
            const double denom = devMax(static_cast<double>(1.0e-12), static_cast<double>(h0[i]));
            const double hr = static_cast<double>(h[i]) / denom;
            if (hr > max_hr) max_hr = hr;
        } else {
            ero += 1ULL;
        }
    }

    act     = warpReduceSumU64(act);
    ero     = warpReduceSumU64(ero);
    nbr_sum = warpReduceSum(nbr_sum);
    max_hr  = warpReduceMax(max_hr);

    __shared__ uint64_t s_act[SPH_RED_BLOCK / 32];
    __shared__ uint64_t s_ero[SPH_RED_BLOCK / 32];
    __shared__ double   s_nbr[SPH_RED_BLOCK / 32];
    __shared__ double   s_hr[SPH_RED_BLOCK / 32];

    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
    if (lane == 0) {
        s_act[wid] = act;
        s_ero[wid] = ero;
        s_nbr[wid] = nbr_sum;
        s_hr[wid]  = max_hr;
    }
    __syncthreads();

    if (wid == 0) {
        uint64_t a = (lane < (SPH_RED_BLOCK / 32)) ? s_act[lane] : 0ULL;
        uint64_t e = (lane < (SPH_RED_BLOCK / 32)) ? s_ero[lane] : 0ULL;
        double   n = (lane < (SPH_RED_BLOCK / 32)) ? s_nbr[lane] : 0.0;
        double   r = (lane < (SPH_RED_BLOCK / 32)) ? s_hr[lane]  : 1.0;
        a = warpReduceSumU64(a);
        e = warpReduceSumU64(e);
        n = warpReduceSum(n);
        r = warpReduceMax(r);
        if (lane == 0) {
            SPHDiagAccum3D out;
            out.act = a;
            out.ero = e;
            out.nbr_sum = n;
            out.max_hr = r;
            partials[blockIdx.x] = out;
        }
    }
}

__global__ void reduceDiagnosticsStage2Kernel(
    int num_blocks,
    const SPHDiagAccum3D* __restrict__ partials,
    SPHDiagAccum3D* __restrict__ out_diag
) {
    uint64_t act = 0;
    uint64_t ero = 0;
    double nbr_sum = 0.0;
    double max_hr  = 1.0;

    for (int i = threadIdx.x; i < num_blocks; i += blockDim.x) {
        const SPHDiagAccum3D p = partials[i];
        act += p.act;
        ero += p.ero;
        nbr_sum += p.nbr_sum;
        if (p.max_hr > max_hr) max_hr = p.max_hr;
    }

    act     = warpReduceSumU64(act);
    ero     = warpReduceSumU64(ero);
    nbr_sum = warpReduceSum(nbr_sum);
    max_hr  = warpReduceMax(max_hr);

    __shared__ uint64_t s_act[SPH_RED_BLOCK / 32];
    __shared__ uint64_t s_ero[SPH_RED_BLOCK / 32];
    __shared__ double   s_nbr[SPH_RED_BLOCK / 32];
    __shared__ double   s_hr[SPH_RED_BLOCK / 32];

    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
    if (lane == 0) {
        s_act[wid] = act;
        s_ero[wid] = ero;
        s_nbr[wid] = nbr_sum;
        s_hr[wid]  = max_hr;
    }
    __syncthreads();

    if (wid == 0) {
        uint64_t a = (lane < (SPH_RED_BLOCK / 32)) ? s_act[lane] : 0ULL;
        uint64_t e = (lane < (SPH_RED_BLOCK / 32)) ? s_ero[lane] : 0ULL;
        double   n = (lane < (SPH_RED_BLOCK / 32)) ? s_nbr[lane] : 0.0;
        double   r = (lane < (SPH_RED_BLOCK / 32)) ? s_hr[lane]  : 1.0;
        a = warpReduceSumU64(a);
        e = warpReduceSumU64(e);
        n = warpReduceSum(n);
        r = warpReduceMax(r);
        if (lane == 0) {
            SPHDiagAccum3D res;
            res.act = a;
            res.ero = e;
            res.nbr_sum = n;
            res.max_hr = r;
            out_diag[0] = res;
        }
    }
}

template <typename RealType, typename PodType>
__global__ void reduceLevelStatsStage1Kernel(
    size_t N,
    RealType h_base,
    const RealType* __restrict__ x,
    const RealType* __restrict__ y,
    const RealType* __restrict__ z,
    const RealType* __restrict__ h,
    const uint8_t* __restrict__ flags,
    PodType* __restrict__ partials
) {
    double hm0 = 0.0, hm1 = 0.0, hm2 = 0.0;
    uint32_t c0 = 0u, c1 = 0u, c2 = 0u;
    int32_t max_ac = 0;

    const RealType inv_c0 = static_cast<RealType>(1.0) /
        SPH3DMath::levelCellSize(0u, h_base, static_cast<RealType>(2.0) * h_base);

    const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < N; i += stride) {
        if (flags[i] & SPHParticleFlags::Active) {
            const RealType hi = h[i];
            const uint8_t lv = SPH3DMath::classifyHLevel(hi, h_base);
            const double hd = static_cast<double>(hi);
            if (lv == 0u)      { if (hd > hm0) hm0 = hd; c0 += 1u; }
            else if (lv == 1u) { if (hd > hm1) hm1 = hd; c1 += 1u; }
            else               { if (hd > hm2) hm2 = hd; c2 += 1u; }

            const int32_t ix = static_cast<int32_t>(std::floor(x[i] * inv_c0));
            const int32_t iy = static_cast<int32_t>(std::floor(y[i] * inv_c0));
            const int32_t iz = static_cast<int32_t>(std::floor(z[i] * inv_c0));
            const int32_t ax = (ix < 0) ? -ix : ix;
            const int32_t ay = (iy < 0) ? -iy : iy;
            const int32_t az = (iz < 0) ? -iz : iz;
            if (ax > max_ac) max_ac = ax;
            if (ay > max_ac) max_ac = ay;
            if (az > max_ac) max_ac = az;
        }
    }

    hm0    = warpReduceMax(hm0); hm1 = warpReduceMax(hm1); hm2 = warpReduceMax(hm2);
    c0     = warpReduceSum(c0);  c1  = warpReduceSum(c1);  c2  = warpReduceSum(c2);
    max_ac = warpReduceMax(max_ac);

    __shared__ double   s_hm[3][SPH_RED_BLOCK / 32];
    __shared__ uint32_t s_c[3][SPH_RED_BLOCK / 32];
    __shared__ int32_t  s_ac[SPH_RED_BLOCK / 32];
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
    if (lane == 0) {
        s_hm[0][wid] = hm0; s_hm[1][wid] = hm1; s_hm[2][wid] = hm2;
        s_c[0][wid]  = c0;  s_c[1][wid]  = c1;  s_c[2][wid]  = c2;
        s_ac[wid]    = max_ac;
    }
    __syncthreads();

    if (wid == 0) {
        const int nwarps = SPH_RED_BLOCK / 32;
        double a0   = (lane < nwarps) ? s_hm[0][lane] : 0.0;
        double a1   = (lane < nwarps) ? s_hm[1][lane] : 0.0;
        double a2   = (lane < nwarps) ? s_hm[2][lane] : 0.0;
        uint32_t b0 = (lane < nwarps) ? s_c[0][lane]  : 0u;
        uint32_t b1 = (lane < nwarps) ? s_c[1][lane]  : 0u;
        uint32_t b2 = (lane < nwarps) ? s_c[2][lane]  : 0u;
        int32_t  mc = (lane < nwarps) ? s_ac[lane]    : 0;
        a0 = warpReduceMax(a0); a1 = warpReduceMax(a1); a2 = warpReduceMax(a2);
        b0 = warpReduceSum(b0); b1 = warpReduceSum(b1); b2 = warpReduceSum(b2);
        mc = warpReduceMax(mc);
        if (lane == 0) {
            PodType res{};
            res.h_max[0] = a0; res.h_max[1] = a1; res.h_max[2] = a2;
            res.count[0] = b0; res.count[1] = b1; res.count[2] = b2;
            res.max_abs_cell = mc;
            partials[blockIdx.x] = res;
        }
    }
}

template <typename PodType>
__global__ void reduceLevelStatsStage2Kernel(
    int num_blocks,
    const PodType* __restrict__ partials,
    PodType* __restrict__ out_stats
) {
    double hm0 = 0.0, hm1 = 0.0, hm2 = 0.0;
    uint32_t c0 = 0u, c1 = 0u, c2 = 0u;
    int32_t max_ac = 0;
    for (int i = threadIdx.x; i < num_blocks; i += blockDim.x) {
        const PodType p = partials[i];
        if (p.h_max[0] > hm0) hm0 = p.h_max[0];
        if (p.h_max[1] > hm1) hm1 = p.h_max[1];
        if (p.h_max[2] > hm2) hm2 = p.h_max[2];
        c0 += p.count[0];
        c1 += p.count[1];
        c2 += p.count[2];
        if (p.max_abs_cell > max_ac) max_ac = p.max_abs_cell;
    }

    hm0    = warpReduceMax(hm0); hm1 = warpReduceMax(hm1); hm2 = warpReduceMax(hm2);
    c0     = warpReduceSum(c0);  c1  = warpReduceSum(c1);  c2  = warpReduceSum(c2);
    max_ac = warpReduceMax(max_ac);

    __shared__ double   s_hm[3][SPH_RED_BLOCK / 32];
    __shared__ uint32_t s_c[3][SPH_RED_BLOCK / 32];
    __shared__ int32_t  s_ac[SPH_RED_BLOCK / 32];
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
    if (lane == 0) {
        s_hm[0][wid] = hm0; s_hm[1][wid] = hm1; s_hm[2][wid] = hm2;
        s_c[0][wid]  = c0;  s_c[1][wid]  = c1;  s_c[2][wid]  = c2;
        s_ac[wid]    = max_ac;
    }
    __syncthreads();

    if (wid == 0) {
        const int nwarps = SPH_RED_BLOCK / 32;
        double a0   = (lane < nwarps) ? s_hm[0][lane] : 0.0;
        double a1   = (lane < nwarps) ? s_hm[1][lane] : 0.0;
        double a2   = (lane < nwarps) ? s_hm[2][lane] : 0.0;
        uint32_t b0 = (lane < nwarps) ? s_c[0][lane]  : 0u;
        uint32_t b1 = (lane < nwarps) ? s_c[1][lane]  : 0u;
        uint32_t b2 = (lane < nwarps) ? s_c[2][lane]  : 0u;
        int32_t  mc = (lane < nwarps) ? s_ac[lane]    : 0;
        a0 = warpReduceMax(a0); a1 = warpReduceMax(a1); a2 = warpReduceMax(a2);
        b0 = warpReduceSum(b0); b1 = warpReduceSum(b1); b2 = warpReduceSum(b2);
        mc = warpReduceMax(mc);
        if (lane == 0) {
            PodType res{};
            res.h_max[0] = a0; res.h_max[1] = a1; res.h_max[2] = a2;
            res.count[0] = b0; res.count[1] = b1; res.count[2] = b2;
            res.max_abs_cell = mc;
            out_stats[0] = res;
        }
    }
}

// ============================================================================
// Pure Device 64-Bit Morton Z-Order 4-Bit Stable Radix Sort (Zero Dependencies)
// ============================================================================

template <typename RealType>
__global__ void computeMortonKeysKernel(
    size_t N, RealType inv_cell,
    const RealType* __restrict__ x,
    const RealType* __restrict__ y,
    const RealType* __restrict__ z,
    const uint8_t* __restrict__ flags,
    uint64_t* __restrict__ keys_out,
    uint32_t* __restrict__ perm_out
) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= N) return;

    if (!(flags[i] & SPHParticleFlags::Active)) {
        keys_out[i] = 0xFFFFFFFFFFFFFFFFULL;
    } else {
        const int32_t ix = static_cast<int32_t>(std::floor(x[i] * inv_cell));
        const int32_t iy = static_cast<int32_t>(std::floor(y[i] * inv_cell));
        const int32_t iz = static_cast<int32_t>(std::floor(z[i] * inv_cell));
        keys_out[i] = SPH3DMath::mortonKey3D(ix, iy, iz);
    }
    perm_out[i] = static_cast<uint32_t>(i);
}

__global__ void radix4BlockHistKernel(
    size_t N, uint32_t num_blocks, int shift,
    const uint64_t* __restrict__ keys_src,
    uint32_t* __restrict__ block_hist // [16 * num_blocks]
) {
    __shared__ uint32_t s_warp_cnt[8][16];
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int wid  = tid >> 5;

    if (tid < 128) {
        s_warp_cnt[tid >> 4][tid & 15] = 0u;
    }
    __syncthreads();

    const size_t gid = static_cast<size_t>(blockIdx.x) * 256ULL + static_cast<size_t>(tid);
    const bool valid = (gid < N);
    const uint32_t d = valid ? static_cast<uint32_t>((keys_src[gid] >> shift) & 0xFULL) : 0u;

    const uint32_t valid_mask = __ballot_sync(0xFFFFFFFFu, valid);
    const uint32_t b0 = __ballot_sync(0xFFFFFFFFu, (d & 1u) != 0u);
    const uint32_t b1 = __ballot_sync(0xFFFFFFFFu, (d & 2u) != 0u);
    const uint32_t b2 = __ballot_sync(0xFFFFFFFFu, (d & 4u) != 0u);
    const uint32_t b3 = __ballot_sync(0xFFFFFFFFu, (d & 8u) != 0u);

    if (valid) {
        const uint32_t match_mask = valid_mask
            & ((d & 1u) ? b0 : ~b0)
            & ((d & 2u) ? b1 : ~b1)
            & ((d & 4u) ? b2 : ~b2)
            & ((d & 8u) ? b3 : ~b3);
        const uint32_t lane_lt_mask = (1u << lane) - 1u;
        const uint32_t warp_rank = static_cast<uint32_t>(__popc(match_mask & lane_lt_mask));
        if (warp_rank == 0u) {
            s_warp_cnt[wid][d] = static_cast<uint32_t>(__popc(match_mask));
        }
    }
    __syncthreads();

    if (tid < 16) {
        uint32_t sum = 0u;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            sum += s_warp_cnt[w][tid];
        }
        block_hist[static_cast<uint32_t>(tid) * num_blocks + blockIdx.x] = sum;
    }
}

__global__ void radix4ExclusiveScanKernel(uint32_t* __restrict__ data, uint32_t total_len) {
    // 1-block 1024-thread exact tiled exclusive prefix sum over arbitrary total_len
    const uint32_t tid = threadIdx.x;
    const uint32_t chunk = (total_len + 1023u) / 1024u;
    const uint32_t start = tid * chunk;
    const uint32_t end = (start < total_len) ? ((start + chunk < total_len) ? (start + chunk) : total_len) : total_len;

    uint32_t local_sum = 0u;
    for (uint32_t idx = start; idx < end; ++idx) {
        local_sum += data[idx];
    }

    const int lane = static_cast<int>(tid & 31u);
    const int wid  = static_cast<int>(tid >> 5u);

    uint32_t w_inc = local_sum;
    #pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
        const uint32_t n = __shfl_up_sync(0xFFFFFFFFu, w_inc, offset);
        if (lane >= offset) w_inc += n;
    }
    const uint32_t w_exc = w_inc - local_sum;

    __shared__ uint32_t s_warp_sums[32];
    if (lane == 31) {
        s_warp_sums[wid] = w_inc;
    }
    __syncthreads();

    if (wid == 0) {
        const uint32_t ws = s_warp_sums[lane];
        uint32_t ws_inc = ws;
        #pragma unroll
        for (int offset = 1; offset < 32; offset <<= 1) {
            const uint32_t n = __shfl_up_sync(0xFFFFFFFFu, ws_inc, offset);
            if (lane >= offset) ws_inc += n;
        }
        s_warp_sums[lane] = ws_inc - ws;
    }
    __syncthreads();

    uint32_t running = s_warp_sums[wid] + w_exc;
    for (uint32_t idx = start; idx < end; ++idx) {
        const uint32_t v = data[idx];
        data[idx] = running;
        running += v;
    }
}

__global__ void radix4ScatterKernel(
    size_t N, uint32_t num_blocks, int shift,
    const uint64_t* __restrict__ keys_src,
    const uint32_t* __restrict__ perm_src,
    const uint32_t* __restrict__ block_offsets,
    uint64_t* __restrict__ keys_dst,
    uint32_t* __restrict__ perm_dst
) {
    __shared__ uint32_t s_warp_cnt[8][16];
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int wid  = tid >> 5;

    if (tid < 128) {
        s_warp_cnt[tid >> 4][tid & 15] = 0u;
    }
    __syncthreads();

    const size_t gid = static_cast<size_t>(blockIdx.x) * 256ULL + static_cast<size_t>(tid);
    const bool valid = (gid < N);
    const uint64_t key  = valid ? keys_src[gid] : 0ULL;
    const uint32_t perm = valid ? perm_src[gid] : 0u;
    const uint32_t d    = valid ? static_cast<uint32_t>((key >> shift) & 0xFULL) : 0u;

    const uint32_t valid_mask = __ballot_sync(0xFFFFFFFFu, valid);
    const uint32_t b0 = __ballot_sync(0xFFFFFFFFu, (d & 1u) != 0u);
    const uint32_t b1 = __ballot_sync(0xFFFFFFFFu, (d & 2u) != 0u);
    const uint32_t b2 = __ballot_sync(0xFFFFFFFFu, (d & 4u) != 0u);
    const uint32_t b3 = __ballot_sync(0xFFFFFFFFu, (d & 8u) != 0u);

    uint32_t warp_rank = 0u;
    if (valid) {
        const uint32_t match_mask = valid_mask
            & ((d & 1u) ? b0 : ~b0)
            & ((d & 2u) ? b1 : ~b1)
            & ((d & 4u) ? b2 : ~b2)
            & ((d & 8u) ? b3 : ~b3);
        const uint32_t lane_lt_mask = (1u << lane) - 1u;
        warp_rank = static_cast<uint32_t>(__popc(match_mask & lane_lt_mask));
        if (warp_rank == 0u) {
            s_warp_cnt[wid][d] = static_cast<uint32_t>(__popc(match_mask));
        }
    }
    __syncthreads();

    if (valid) {
        uint32_t prev_warps = 0u;
        for (int w = 0; w < wid; ++w) {
            prev_warps += s_warp_cnt[w][d];
        }
        const uint32_t base_off = block_offsets[d * num_blocks + blockIdx.x];
        const uint32_t dst = base_off + prev_warps + warp_rank;
        keys_dst[dst] = key;
        perm_dst[dst] = perm;
    }
}

template <typename T>
__global__ void permuteScalarArrayKernel(
    size_t N, const uint32_t* __restrict__ perm, const T* __restrict__ src, T* __restrict__ dst
) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= N) return;
    dst[i] = src[perm[i]];
}

template <typename T, int K>
__global__ void permuteTupleArrayKernel(
    size_t N, const uint32_t* __restrict__ perm, const T* __restrict__ src, T* __restrict__ dst
) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const size_t s = static_cast<size_t>(perm[i]);
    #pragma unroll
    for (int c = 0; c < K; ++c) {
        dst[i * K + c] = src[s * K + c];
    }
}

// ============================================================================
// Device 3-Level Spatial Hash Build (Contiguous Cell-Sorted Ranges + xyzh Pack)
// Eliminates pointer chasing & coalesces candidate (x, y, z, h) loads in L1!
// ============================================================================

__device__ __forceinline__ uint64_t packCellKey3D(uint8_t lv, int32_t ix, int32_t iy, int32_t iz) {
    const uint64_t ux = static_cast<uint64_t>(static_cast<uint32_t>(ix + (1 << 19))) & 0xFFFFFULL;
    const uint64_t uy = static_cast<uint64_t>(static_cast<uint32_t>(iy + (1 << 19))) & 0xFFFFFULL;
    const uint64_t uz = static_cast<uint64_t>(static_cast<uint32_t>(iz + (1 << 19))) & 0xFFFFFULL;
    return (static_cast<uint64_t>(lv & 3u) << 60) | (ux << 40) | (uy << 20) | uz;
}

__device__ __forceinline__ uint32_t hashCellLevel3D(uint8_t lv, int32_t cx, int32_t cy, int32_t cz, uint32_t hash_mask) {
    return SPH3DMath::hashCell3D(cx ^ (static_cast<int32_t>(lv) * 0x1f123bb5), cy, cz ^ (static_cast<int32_t>(lv) * 0x05491333), hash_mask);
}

__device__ __forceinline__ bool lookupCellRange3D(
    const uint64_t* __restrict__ key_pool,
    const int32_t*  __restrict__ head_pool,
    const int32_t*  __restrict__ end_pool,
    uint32_t hash_mask,
    uint8_t lv, int32_t cx, int32_t cy, int32_t cz,
    int32_t& k_beg_out, int32_t& k_end_out
) {
    const uint64_t target_key = packCellKey3D(lv, cx, cy, cz);
    uint32_t probe = hashCellLevel3D(lv, cx, cy, cz, hash_mask);
    while (true) {
        const uint64_t sk = key_pool[probe];
        if (sk == target_key) {
            k_beg_out = head_pool[probe];
            k_end_out = end_pool[probe];
            return (k_beg_out < k_end_out);
        }
        if (sk == 0xFFFFFFFFFFFFFFFFULL) {
            return false;
        }
        probe = (probe + 1u) & hash_mask;
    }
}

template <typename RealType>
__global__ void computeHashSortKeysKernel(
    SPHDeviceView3D<RealType> view,
    int coord_bits,
    uint64_t* __restrict__ out_keys,
    uint32_t* __restrict__ out_perm
) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= view.count) return;

    const int morton_bits = 3 * coord_bits;
    out_perm[i] = static_cast<uint32_t>(i);
    if (!(view.flags[i] & SPHParticleFlags::Active)) {
        out_keys[i] = (3ULL << morton_bits);
        return;
    }

    const uint8_t lv = SPH3DMath::classifyHLevel(view.h[i], view.h_base);
    view.h_level[i] = lv;
    const RealType csize = SPH3DMath::levelCellSize(lv, view.h_base, view.h_max_cur);
    const RealType inv_c = static_cast<RealType>(1.0) / csize;

    const int32_t ix = static_cast<int32_t>(std::floor(view.x[i] * inv_c));
    const int32_t iy = static_cast<int32_t>(std::floor(view.y[i] * inv_c));
    const int32_t iz = static_cast<int32_t>(std::floor(view.z[i] * inv_c));

    const int32_t half_span = (1 << (coord_bits - 1));
    const uint32_t mask = (1u << coord_bits) - 1u;
    const uint32_t bx = static_cast<uint32_t>(ix + half_span) & mask;
    const uint32_t by = static_cast<uint32_t>(iy + half_span) & mask;
    const uint32_t bz = static_cast<uint32_t>(iz + half_span) & mask;
    const uint64_t mkey = (SPH3DMath::expandBits21(bx) << 2)
                        | (SPH3DMath::expandBits21(by) << 1)
                        |  SPH3DMath::expandBits21(bz);
    out_keys[i] = (static_cast<uint64_t>(lv) << morton_bits) | mkey;
}

template <typename RealType>
__global__ void findCellRangesAndPackKernel(
    SPHDeviceView3D<RealType> view,
    int coord_bits,
    const uint64_t* __restrict__ sorted_keys
) {
    const size_t k = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (k >= view.count) return;

    const int morton_bits = 3 * coord_bits;
    const uint64_t sentinel = (3ULL << morton_bits);
    const uint64_t key = sorted_keys[k];
    if (key >= sentinel) {
        return;
    }

    const RealType xk = view.x[k], yk = view.y[k], zk = view.z[k], hk = view.h[k];

    const bool is_beg = (k == 0 || key != sorted_keys[k - 1]);
    const bool is_end = (k + 1 == view.count || key != sorted_keys[k + 1]);
    if (is_beg || is_end) {
        const uint8_t lv = static_cast<uint8_t>(key >> morton_bits);
        const RealType inv_c = static_cast<RealType>(1.0) / SPH3DMath::levelCellSize(lv, view.h_base, view.h_max_cur);
        const int32_t ix = static_cast<int32_t>(std::floor(xk * inv_c));
        const int32_t iy = static_cast<int32_t>(std::floor(yk * inv_c));
        const int32_t iz = static_cast<int32_t>(std::floor(zk * inv_c));
        const uint64_t ckey = packCellKey3D(lv, ix, iy, iz);

        uint32_t probe = hashCellLevel3D(lv, ix, iy, iz, view.hash_mask);
        for (uint32_t step = 0; step < view.hash_size; ++step) {
            const unsigned long long prev = atomicCAS(
                reinterpret_cast<unsigned long long*>(&view.cell_key_pool[probe]),
                0xFFFFFFFFFFFFFFFFULL,
                static_cast<unsigned long long>(ckey)
            );
            if (prev == 0xFFFFFFFFFFFFFFFFULL || prev == static_cast<unsigned long long>(ckey)) {
                if (is_beg) view.cell_head_pool[probe] = static_cast<int32_t>(k);
                if (is_end) view.cell_end_pool[probe]  = static_cast<int32_t>(k + 1);
                break;
            }
            probe = (probe + 1u) & view.hash_mask;
        }
    }

    reinterpret_cast<SPHVec4<RealType>*>(view.sorted_xyzh)[k] = SPHVec4<RealType>{xk, yk, zk, hk};
    view.pack_p1_vel_vol[k]  = SPHVec4<RealType>{view.vx[k], view.vy[k], view.vz[k], view.vol[k]};
    view.pack_p1_prho_dmg[k] = SPHVec4<RealType>{
        view.p[k], view.rho[k], view.damage[k], static_cast<RealType>(view.contact_group[k])
    };
}

// ============================================================================
// Pass 1: Gather-Only Randles-Libersky B_i, Grad-h Omega_i & MUSCL Gradients
// Includes exact on-the-fly virtual mirror ghost reflection at domain walls
// ============================================================================

template <typename RealType>
__global__ __launch_bounds__(SPH_CUDA_BLOCK, 3)
void computeRenormalizationAndGradientsKernel(SPHDeviceView3D<RealType> view) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= view.count) return;
    if (!(view.flags[i] & SPHParticleFlags::Active)) return;

    const RealType ZERO = static_cast<RealType>(0.0);
    const RealType ONE  = static_cast<RealType>(1.0);
    const RealType TWO  = static_cast<RealType>(2.0);
    const bool do_renorm = (view.cfg.gradient_correction == SPHGradientCorrection::RandlesLibersky);

    const SPHVec4<RealType> qi  = reinterpret_cast<const SPHVec4<RealType>*>(view.sorted_xyzh)[i];
    const SPHVec4<RealType> vvi = view.pack_p1_vel_vol[i];
    const SPHVec4<RealType> pmi = view.pack_p1_prho_dmg[i];

    const RealType xi = qi.x, yi = qi.y, zi = qi.z, hi = qi.w;
    const RealType vxi = vvi.x, vyi = vvi.y, vzi = vvi.z;
    const RealType R_i = TWO * hi;
    const RealType pi = pmi.x, rhoi = pmi.y;
    const bool i_intact = (pmi.z < static_cast<RealType>(0.999));
    const RealType cgrp_f = pmi.w;

    int mx_min = 0, mx_max = 0, my_min = 0, my_max = 0, mz_min = 0, mz_max = 0;
    if (SPH3DMath::isReflectingWallBC(view.bcs[0]) && (xi - view.wall_pos[0]) < R_i && (xi >= view.wall_pos[0])) mx_min = -1;
    if (SPH3DMath::isReflectingWallBC(view.bcs[1]) && (view.wall_pos[1] - xi) < R_i && (xi <= view.wall_pos[1])) mx_max = +1;
    if (SPH3DMath::isReflectingWallBC(view.bcs[2]) && (yi - view.wall_pos[2]) < R_i && (yi >= view.wall_pos[2])) my_min = -1;
    if (SPH3DMath::isReflectingWallBC(view.bcs[3]) && (view.wall_pos[3] - yi) < R_i && (yi <= view.wall_pos[3])) my_max = +1;
    if (SPH3DMath::isReflectingWallBC(view.bcs[4]) && (zi - view.wall_pos[4]) < R_i && (zi >= view.wall_pos[4])) mz_min = -1;
    if (SPH3DMath::isReflectingWallBC(view.bcs[5]) && (view.wall_pos[5] - zi) < R_i && (zi <= view.wall_pos[5])) mz_max = +1;
    const bool near_wall = (mx_min != 0 || mx_max != 0 || my_min != 0 || my_max != 0 || mz_min != 0 || mz_max != 0);

    RealType M[6] = {ZERO, ZERO, ZERO, ZERO, ZERO, ZERO};
    RealType gp_raw[3] = {ZERO, ZERO, ZERO};
    RealType grho_raw[3] = {ZERO, ZERO, ZERO};
    RealType Lv_raw[9] = {ZERO, ZERO, ZERO, ZERO, ZERO, ZERO, ZERO, ZERO, ZERO};
    RealType gradC_x = ZERO, gradC_y = ZERO, gradC_z = ZERO;
    RealType dWdh_sum = ZERO;
    RealType nbr_cnt = ZERO;

    const RealType R_i2 = R_i * R_i;

    auto accumulate_neighbor = [&](RealType xj, RealType yj, RealType zj,
                                   RealType vxj, RealType vyj, RealType vzj,
                                   RealType Vj, RealType pj, RealType rhoj) {
        const RealType dx = xj - xi;
        const RealType dy = yj - yi;
        const RealType dz = zj - zi;
        const RealType r2 = dx * dx + dy * dy + dz * dz;
        if (r2 >= R_i2) return;
        const RealType r = std::sqrt(r2);

        RealType Wi, dWdri, inv_r_abs_dWi, dWdhi;
        SPH3DMath::evalKernel3D(r, hi, view.cfg.kernel_type, Wi, dWdri, inv_r_abs_dWi, dWdhi);
        dWdh_sum += Vj * dWdhi;

        if (r <= static_cast<RealType>(1.0e-14) || inv_r_abs_dWi <= ZERO) return;
        nbr_cnt += ONE;

        const RealType VgWx = Vj * inv_r_abs_dWi * dx;
        const RealType VgWy = Vj * inv_r_abs_dWi * dy;
        const RealType VgWz = Vj * inv_r_abs_dWi * dz;

        gradC_x += VgWx;
        gradC_y += VgWy;
        gradC_z += VgWz;

        M[0] += dx * VgWx;
        M[1] += dy * VgWy;
        M[2] += dz * VgWz;
        M[3] += dx * VgWy;
        M[4] += dy * VgWz;
        M[5] += dz * VgWx;

        const RealType dp = pj - pi;
        gp_raw[0] += dp * VgWx;
        gp_raw[1] += dp * VgWy;
        gp_raw[2] += dp * VgWz;

        const RealType drho = rhoj - rhoi;
        grho_raw[0] += drho * VgWx;
        grho_raw[1] += drho * VgWy;
        grho_raw[2] += drho * VgWz;

        const RealType dvx = vxj - vxi;
        const RealType dvy = vyj - vyi;
        const RealType dvz = vzj - vzi;
        Lv_raw[0] += dvx * VgWx; Lv_raw[1] += dvx * VgWy; Lv_raw[2] += dvx * VgWz;
        Lv_raw[3] += dvy * VgWx; Lv_raw[4] += dvy * VgWy; Lv_raw[5] += dvy * VgWz;
        Lv_raw[6] += dvz * VgWx; Lv_raw[7] += dvz * VgWy; Lv_raw[8] += dvz * VgWz;
    };

    // Self-contribution to dW/dh at r = 0
    {
        RealType W0, dW0, inv0, dWdh0;
        SPH3DMath::evalKernel3D(ZERO, hi, view.cfg.kernel_type, W0, dW0, inv0, dWdh0);
        dWdh_sum += vvi.w * dWdh0;
    }

    for (uint8_t lv = 0; lv < 3; ++lv) {
        if (view.level_count[lv] == 0u) continue;
        const RealType csize = SPH3DMath::levelCellSize(lv, view.h_base, view.h_max_cur);
        const RealType inv_c = ONE / csize;
        const RealType R_query = R_i;

        const int32_t base_x  = static_cast<int32_t>(std::floor(xi * inv_c));
        const int32_t base_y  = static_cast<int32_t>(std::floor(yi * inv_c));
        const int32_t base_z  = static_cast<int32_t>(std::floor(zi * inv_c));
        const int32_t rad     = static_cast<int32_t>(std::ceil(R_query * inv_c));
        const int32_t c_min_x = static_cast<int32_t>(std::floor((xi - R_query) * inv_c));
        const int32_t c_max_x = static_cast<int32_t>(std::floor((xi + R_query) * inv_c));
        const int32_t c_min_y = static_cast<int32_t>(std::floor((yi - R_query) * inv_c));
        const int32_t c_max_y = static_cast<int32_t>(std::floor((yi + R_query) * inv_c));
        const int32_t c_min_z = static_cast<int32_t>(std::floor((zi - R_query) * inv_c));
        const int32_t c_max_z = static_cast<int32_t>(std::floor((zi + R_query) * inv_c));

        const size_t base_off = 0ULL;
        const uint64_t* key_lv = view.cell_key_pool  + base_off;
        const int32_t* head_lv = view.cell_head_pool + base_off;
        const int32_t* end_lv  = view.cell_end_pool  + base_off;

        for (int32_t dz = -rad; dz <= rad; ++dz) {
            const int32_t cz = base_z + dz;
            if (cz < c_min_z || cz > c_max_z) continue;
            for (int32_t dy = -rad; dy <= rad; ++dy) {
                const int32_t cy = base_y + dy;
                if (cy < c_min_y || cy > c_max_y) continue;
                for (int32_t dx = -rad; dx <= rad; ++dx) {
                    const int32_t cx = base_x + dx;
                    if (cx < c_min_x || cx > c_max_x) continue;

                    int32_t k_beg = 0, k_end = 0;
                    if (!lookupCellRange3D(key_lv, head_lv, end_lv, view.hash_mask, lv, cx, cy, cz, k_beg, k_end)) continue;

                    for (int32_t k = k_beg; k < k_end; ++k) {
                        const SPHVec4<RealType> q = reinterpret_cast<const SPHVec4<RealType>*>(view.sorted_xyzh)[k];
                        const RealType xj = q.x, yj = q.y, zj = q.z;
                        if (!near_wall) {
                            if (static_cast<size_t>(k) == i) continue;
                            const RealType dx0 = xj - xi, dy0 = yj - yi, dz0 = zj - zi;
                            if (dx0 * dx0 + dy0 * dy0 + dz0 * dz0 >= R_i2) continue;
                        }

                        const SPHVec4<RealType> pm = view.pack_p1_prho_dmg[k];
                        if (pm.w != cgrp_f) continue;
                        if (i_intact && pm.z >= static_cast<RealType>(0.999)) continue;
                        const SPHVec4<RealType> vv = view.pack_p1_vel_vol[k];

                        if (static_cast<size_t>(k) != i) {
                            accumulate_neighbor(xj, yj, zj, vv.x, vv.y, vv.z, vv.w, pm.x, pm.y);
                        }

                        if (near_wall) {
                            for (int mx = mx_min; mx <= mx_max; ++mx) {
                                for (int my = my_min; my <= my_max; ++my) {
                                    for (int mz = mz_min; mz <= mz_max; ++mz) {
                                        if (mx == 0 && my == 0 && mz == 0) continue;
                                        RealType x_m = xj, y_m = yj, z_m = zj;
                                        RealType vx_m = vv.x, vy_m = vv.y, vz_m = vv.z;

                                        if (mx != 0) {
                                            const int f = (mx < 0) ? 0 : 1;
                                            x_m = TWO * view.wall_pos[f] - x_m;
                                            vx_m = -vx_m;
                                            if (view.bcs[f] == MPMBoundaryCondition3D::Sticky) {
                                                vy_m = -vy_m; vz_m = -vz_m;
                                            }
                                        }
                                        if (my != 0) {
                                            const int f = (my < 0) ? 2 : 3;
                                            y_m = TWO * view.wall_pos[f] - y_m;
                                            vy_m = -vy_m;
                                            if (view.bcs[f] == MPMBoundaryCondition3D::Sticky) {
                                                vx_m = -vx_m; vz_m = -vz_m;
                                            }
                                        }
                                        if (mz != 0) {
                                            const int f = (mz < 0) ? 4 : 5;
                                            z_m = TWO * view.wall_pos[f] - z_m;
                                            vz_m = -vz_m;
                                            if (view.bcs[f] == MPMBoundaryCondition3D::Sticky) {
                                                vx_m = -vx_m; vy_m = -vy_m;
                                            }
                                        }
                                        accumulate_neighbor(x_m, y_m, z_m, vx_m, vy_m, vz_m, vv.w, pm.x, pm.y);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    view.nbr_count[i] = nbr_cnt;
    view.omega_h[i] = devClamp(ONE + (hi / static_cast<RealType>(3.0)) * dWdh_sum,
                               static_cast<RealType>(0.35), static_cast<RealType>(2.5));

    RealType B[6];
    SPH3DMath::invertSymmetric3x3Regularized(M, nbr_cnt, do_renorm, B);
    #pragma unroll
    for (int k = 0; k < 6; ++k) view.B_inv[i * 6 + k] = B[k];

    RealType gp_loc[3], gr_loc[3], L_loc[9];
    SPH3DMath::mulSym3x3Vec(B, gp_raw[0], gp_raw[1], gp_raw[2], gp_loc[0], gp_loc[1], gp_loc[2]);
    SPH3DMath::mulSym3x3Vec(B, grho_raw[0], grho_raw[1], grho_raw[2], gr_loc[0], gr_loc[1], gr_loc[2]);

    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        SPH3DMath::mulSym3x3Vec(B, Lv_raw[r * 3 + 0], Lv_raw[r * 3 + 1], Lv_raw[r * 3 + 2],
                                L_loc[r * 3 + 0], L_loc[r * 3 + 1], L_loc[r * 3 + 2]);
    }

    view.pack_muscl[i * 4 + 0] = SPHVec4<RealType>{gp_loc[0], gp_loc[1], gp_loc[2], gr_loc[0]};
    view.pack_muscl[i * 4 + 1] = SPHVec4<RealType>{gr_loc[1], gr_loc[2], L_loc[0],  L_loc[1]};
    view.pack_muscl[i * 4 + 2] = SPHVec4<RealType>{L_loc[2],  L_loc[3],  L_loc[4],  L_loc[5]};
    view.pack_muscl[i * 4 + 3] = SPHVec4<RealType>{L_loc[6],  L_loc[7],  L_loc[8],  ZERO};

    RealType sn_x = ZERO, sn_y = ZERO, sn_z = ZERO, sn_w = ZERO;
    if (i_intact) {
        const RealType g_mag = std::sqrt(gradC_x * gradC_x + gradC_y * gradC_y + gradC_z * gradC_z);
        const RealType g_norm = hi * g_mag;
        if (g_norm > static_cast<RealType>(0.02) && g_mag > static_cast<RealType>(1.0e-12)) {
            const RealType inv_g = -ONE / g_mag;
            sn_x = gradC_x * inv_g;
            sn_y = gradC_y * inv_g;
            sn_z = gradC_z * inv_g;
            sn_w = devClamp((g_norm - static_cast<RealType>(0.02)) / static_cast<RealType>(0.10), ZERO, ONE);
        }
    }
    view.surf_normal[i] = SPHVec4<RealType>{sn_x, sn_y, sn_z, sn_w};

    if (view.cfg.time_integrator != SPHTimeIntegrator::SymplecticLeapfrog && view.grad_p != nullptr) {
        view.grad_p[i * 3 + 0] = gp_loc[0]; view.grad_p[i * 3 + 1] = gp_loc[1]; view.grad_p[i * 3 + 2] = gp_loc[2];
        view.grad_rho[i * 3 + 0] = gr_loc[0]; view.grad_rho[i * 3 + 1] = gr_loc[1]; view.grad_rho[i * 3 + 2] = gr_loc[2];
        #pragma unroll
        for (int k = 0; k < 9; ++k) view.L_vel[i * 9 + k] = L_loc[k];

        const SPHALEMode eff_ale = (view.ale_mode[i] != static_cast<int8_t>(SPHALEMode::Inherit))
                                 ? static_cast<SPHALEMode>(view.ale_mode[i]) : view.cfg.ale_mode;
        view.div_v0[i] = (eff_ale == SPHALEMode::Eulerian) ? ZERO : (Lv_raw[0] + Lv_raw[4] + Lv_raw[8]);
    }
}

// ============================================================================
// ALE Particle Transport Velocity Kernel (Lagrangian, Eulerian, or ALE_SHIFT)
// ============================================================================

template <typename RealType>
__global__ void computeTransportVelocityALEKernel(SPHDeviceView3D<RealType> view) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= view.count) return;

    const uint8_t fl = view.flags[i];
    if (!(fl & SPHParticleFlags::Active)) return;

    const RealType ZERO = static_cast<RealType>(0.0);
    const RealType ONE  = static_cast<RealType>(1.0);
    const RealType TWO  = static_cast<RealType>(2.0);

    if (fl & (SPHParticleFlags::IsFixed | SPHParticleFlags::IsRigid)) {
        const bool fixed = (fl & SPHParticleFlags::IsFixed) != 0;
        view.v0x[i] = fixed ? ZERO : view.vx[i];
        view.v0y[i] = fixed ? ZERO : view.vy[i];
        view.v0z[i] = fixed ? ZERO : view.vz[i];
        return;
    }

    SPHALEMode eff_ale = (view.ale_mode[i] != static_cast<int8_t>(SPHALEMode::Inherit))
                       ? static_cast<SPHALEMode>(view.ale_mode[i]) : view.cfg.ale_mode;

    const int oid_i = (view.object_id[i] >= 0 && view.object_id[i] < view.num_materials) ? view.object_id[i] : 0;
    const MaterialTable3D& mat_i = view.materials[oid_i];
    const bool is_solid_i = (mat_i.material_model != MPMMaterialModel::IdealGas &&
                             mat_i.material_model != MPMMaterialModel::TaitWater &&
                             !(isEnergeticModel(mat_i.material_model) && view.lambda[i] > static_cast<RealType>(0.5)));

    if (eff_ale == SPHALEMode::Eulerian) {
        view.v0x[i] = ZERO;
        view.v0y[i] = ZERO;
        view.v0z[i] = ZERO;
        return;
    }
    if (is_solid_i || eff_ale == SPHALEMode::Lagrangian || eff_ale == SPHALEMode::TotalLagrangianSolid || view.cfg.ale_shift_coeff <= 0.0f) {
        view.v0x[i] = view.vx[i];
        view.v0y[i] = view.vy[i];
        view.v0z[i] = view.vz[i];
        return;
    }

    if (view.nbr_count[i] < static_cast<RealType>(24.0)) {
        view.v0x[i] = view.vx[i];
        view.v0y[i] = view.vy[i];
        view.v0z[i] = view.vz[i];
        return;
    }

    const RealType xi = view.x[i], yi = view.y[i], zi = view.z[i];
    const RealType hi = view.h[i];
    const RealType R_q = TWO * hi;
    const int32_t cgrp_i = view.contact_group[i];
    RealType gradCx = ZERO, gradCy = ZERO, gradCz = ZERO;

    int mx_min = 0, mx_max = 0, my_min = 0, my_max = 0, mz_min = 0, mz_max = 0;
    if (SPH3DMath::isReflectingWallBC(view.bcs[0]) && (xi - view.wall_pos[0]) < R_q && (xi >= view.wall_pos[0])) mx_min = -1;
    if (SPH3DMath::isReflectingWallBC(view.bcs[1]) && (view.wall_pos[1] - xi) < R_q && (xi <= view.wall_pos[1])) mx_max = +1;
    if (SPH3DMath::isReflectingWallBC(view.bcs[2]) && (yi - view.wall_pos[2]) < R_q && (yi >= view.wall_pos[2])) my_min = -1;
    if (SPH3DMath::isReflectingWallBC(view.bcs[3]) && (view.wall_pos[3] - yi) < R_q && (yi <= view.wall_pos[3])) my_max = +1;
    if (SPH3DMath::isReflectingWallBC(view.bcs[4]) && (zi - view.wall_pos[4]) < R_q && (zi >= view.wall_pos[4])) mz_min = -1;
    if (SPH3DMath::isReflectingWallBC(view.bcs[5]) && (view.wall_pos[5] - zi) < R_q && (zi <= view.wall_pos[5])) mz_max = +1;
    const bool near_wall = (mx_min != 0 || mx_max != 0 || my_min != 0 || my_max != 0 || mz_min != 0 || mz_max != 0);

    auto accum_gradC = [&](RealType xj, RealType yj, RealType zj, RealType Vj) {
        const RealType dx = xj - xi;
        const RealType dy = yj - yi;
        const RealType dz_p = zj - zi;
        const RealType r2 = dx * dx + dy * dy + dz_p * dz_p;
        if (r2 >= R_q * R_q || r2 <= static_cast<RealType>(1.0e-24)) return;
        const RealType r = std::sqrt(r2);
        RealType Wi, dWdr, inv_r_abs_dW, dWdh;
        SPH3DMath::evalKernel3D(r, hi, view.cfg.kernel_type, Wi, dWdr, inv_r_abs_dW, dWdh);
        gradCx += Vj * inv_r_abs_dW * dx;
        gradCy += Vj * inv_r_abs_dW * dy;
        gradCz += Vj * inv_r_abs_dW * dz_p;
    };

    for (uint8_t lv = 0; lv < 3; ++lv) {
        if (view.level_count[lv] == 0u) continue;
        const RealType csize = SPH3DMath::levelCellSize(lv, view.h_base, view.h_max_cur);
        const RealType inv_c = ONE / csize;
        const int32_t base_x = static_cast<int32_t>(std::floor(xi * inv_c));
        const int32_t base_y = static_cast<int32_t>(std::floor(yi * inv_c));
        const int32_t base_z = static_cast<int32_t>(std::floor(zi * inv_c));
        const int32_t rad    = static_cast<int32_t>(std::ceil(R_q * inv_c));
        const int32_t x0 = static_cast<int32_t>(std::floor((xi - R_q) * inv_c));
        const int32_t x1 = static_cast<int32_t>(std::floor((xi + R_q) * inv_c));
        const int32_t y0 = static_cast<int32_t>(std::floor((yi - R_q) * inv_c));
        const int32_t y1 = static_cast<int32_t>(std::floor((yi + R_q) * inv_c));
        const int32_t z0 = static_cast<int32_t>(std::floor((zi - R_q) * inv_c));
        const int32_t z1 = static_cast<int32_t>(std::floor((zi + R_q) * inv_c));

        const size_t base_off = 0ULL;
        const uint64_t* key_lv = view.cell_key_pool  + base_off;
        const int32_t* head_lv = view.cell_head_pool + base_off;
        const int32_t* end_lv  = view.cell_end_pool  + base_off;

        for (int32_t dz = -rad; dz <= rad; ++dz) {
            const int32_t cz = base_z + dz;
            if (cz < z0 || cz > z1) continue;
            for (int32_t dy = -rad; dy <= rad; ++dy) {
                const int32_t cy = base_y + dy;
                if (cy < y0 || cy > y1) continue;
                for (int32_t dx_c = -rad; dx_c <= rad; ++dx_c) {
                    const int32_t cx = base_x + dx_c;
                    if (cx < x0 || cx > x1) continue;

                    int32_t k_beg = 0, k_end = 0;
                    if (!lookupCellRange3D(key_lv, head_lv, end_lv, view.hash_mask, lv, cx, cy, cz, k_beg, k_end)) continue;

                    for (int32_t k = k_beg; k < k_end; ++k) {
                        if (view.contact_group[k] != cgrp_i) continue;
                        const SPHVec4<RealType> qj = reinterpret_cast<const SPHVec4<RealType>*>(view.sorted_xyzh)[k];
                        const RealType Vj = view.vol[k];
                        if (static_cast<size_t>(k) != i) {
                            accum_gradC(qj.x, qj.y, qj.z, Vj);
                        }
                        if (near_wall) {
                            for (int mx = mx_min; mx <= mx_max; ++mx) {
                                for (int my = my_min; my <= my_max; ++my) {
                                    for (int mz = mz_min; mz <= mz_max; ++mz) {
                                        if (mx == 0 && my == 0 && mz == 0) continue;
                                        RealType xm = qj.x, ym = qj.y, zm = qj.z;
                                        if (mx != 0) xm = TWO * view.wall_pos[(mx < 0) ? 0 : 1] - xm;
                                        if (my != 0) ym = TWO * view.wall_pos[(my < 0) ? 2 : 3] - ym;
                                        if (mz != 0) zm = TWO * view.wall_pos[(mz < 0) ? 4 : 5] - zm;
                                        accum_gradC(xm, ym, zm, Vj);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    const RealType vxi = view.vx[i], vyi = view.vy[i], vzi = view.vz[i];
    const RealType v_mag = std::sqrt(vxi * vxi + vyi * vyi + vzi * vzi);
    const RealType v_ref = devMax(v_mag, static_cast<RealType>(0.1) * view.c_sound[i]);
    const RealType scale = static_cast<RealType>(view.cfg.ale_shift_coeff) * hi * v_ref;
    RealType dvx = -scale * gradCx;
    RealType dvy = -scale * gradCy;
    RealType dvz = -scale * gradCz;

    // Prevent ALE shifting from driving particles into reflecting walls
    if (near_wall) {
        const RealType wall_guard = static_cast<RealType>(0.6) * std::cbrt(view.vol[i]);
        if (mx_min < 0 && (xi - view.wall_pos[0]) < wall_guard && dvx < ZERO) dvx = ZERO;
        if (mx_max > 0 && (view.wall_pos[1] - xi) < wall_guard && dvx > ZERO) dvx = ZERO;
        if (my_min < 0 && (yi - view.wall_pos[2]) < wall_guard && dvy < ZERO) dvy = ZERO;
        if (my_max > 0 && (view.wall_pos[3] - yi) < wall_guard && dvy > ZERO) dvy = ZERO;
        if (mz_min < 0 && (zi - view.wall_pos[4]) < wall_guard && dvz < ZERO) dvz = ZERO;
        if (mz_max > 0 && (view.wall_pos[5] - zi) < wall_guard && dvz > ZERO) dvz = ZERO;
    }

    const RealType dv_mag = std::sqrt(dvx * dvx + dvy * dvy + dvz * dvz);
    const RealType max_shift = static_cast<RealType>(0.20) * devMax(v_mag, static_cast<RealType>(0.05) * view.c_sound[i]);
    if (dv_mag > max_shift && dv_mag > static_cast<RealType>(1.0e-12)) {
        const RealType clamp_s = max_shift / dv_mag;
        dvx *= clamp_s; dvy *= clamp_s; dvz *= clamp_s;
    }

    view.v0x[i] = vxi + dvx;
    view.v0y[i] = vyi + dvy;
    view.v0z[i] = vzi + dvz;
}

// ============================================================================
// Pass 2: Gather-Only Pairwise Gamma-SPH ALE Riemann & Convective Fluxes
// Zero atomicAdd contention, exact mirror ghost tractions & Brookshaw conduction
// ============================================================================

template <typename RealType>
__global__ void packForceStateKernel(SPHDeviceView3D<RealType> view) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= view.count) return;
    if (!(view.flags[i] & SPHParticleFlags::Active)) {
        view.pack_f_flags[i] = 0u;
        return;
    }

    const int oid = (view.object_id[i] >= 0 && view.object_id[i] < view.num_materials) ? view.object_id[i] : 0;
    const MaterialTable3D& mat = view.materials[oid];
    const bool is_solid = (mat.material_model != MPMMaterialModel::IdealGas &&
                           mat.material_model != MPMMaterialModel::TaitWater &&
                           !(isEnergeticModel(mat.material_model) && view.lambda[i] > static_cast<RealType>(0.95)));
    const SPHALEMode ale = (view.ale_mode[i] != static_cast<int8_t>(SPHALEMode::Inherit))
                         ? static_cast<SPHALEMode>(view.ale_mode[i]) : view.cfg.ale_mode;
    const bool ale_active = (ale == SPHALEMode::Eulerian) || (!is_solid && ale == SPHALEMode::ALEShift);
    const uint32_t cgrp_enc = static_cast<uint32_t>(view.contact_group[i] + 1024);
    const bool dmg_failed = (view.damage[i] >= static_cast<RealType>(0.999));

    view.pack_f_flags[i]   = (cgrp_enc << 3) | (dmg_failed ? 4u : 0u) | (ale_active ? 2u : 0u) | (is_solid ? 1u : 0u);
    view.pack_f_hydro0[i]  = SPHVec4<RealType>{view.vx[i], view.vy[i], view.vz[i], view.p[i]};
    view.pack_f_hydro1[i]  = SPHVec4<RealType>{view.rho[i], view.e[i], view.c_sound[i], view.omega_h[i]};
    view.pack_f_stress0[i] = SPHVec4<RealType>{view.sxx[i], view.syy[i], view.szz[i], view.damage[i]};
    view.pack_f_stress1[i] = SPHVec4<RealType>{view.sxy[i], view.syz[i], view.szx[i], view.vol[i]};
}

template <typename RealType>
__global__ __launch_bounds__(SPH_CUDA_BLOCK, 3)
void computePairwiseForcesAndRatesKernel(SPHDeviceView3D<RealType> view) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= view.count) return;

    const RealType ZERO = static_cast<RealType>(0.0);
    const RealType HALF = static_cast<RealType>(0.5);
    const RealType ONE  = static_cast<RealType>(1.0);
    const RealType TWO  = static_cast<RealType>(2.0);

    if (!(view.flags[i] & SPHParticleFlags::Active)) {
        view.ax[i] = ZERO; view.ay[i] = ZERO; view.az[i] = ZERO;
        view.dm_dt[i] = ZERO; view.de_dt[i] = ZERO;
        return;
    }

    const bool use_muscl = (view.cfg.muscl_Order >= 1.5f);
    const bool do_cond   = view.cfg.enable_thermal_conduction;

    // Cache particle i's full hydrodynamic, stress, and MUSCL state in registers via 128-bit loads
    const SPHVec4<RealType> qi  = reinterpret_cast<const SPHVec4<RealType>*>(view.sorted_xyzh)[i];
    const SPHVec4<RealType> hi0 = view.pack_f_hydro0[i];
    const SPHVec4<RealType> hi1 = view.pack_f_hydro1[i];
    const SPHVec4<RealType> si0 = view.pack_f_stress0[i];
    const SPHVec4<RealType> si1 = view.pack_f_stress1[i];
    const uint32_t meta_i       = view.pack_f_flags[i];

    const RealType xi = qi.x, yi = qi.y, zi = qi.z, hi = qi.w;
    const RealType R_i = TWO * hi;
    const RealType vxi = hi0.x, vyi = hi0.y, vzi = hi0.z, pi_base = hi0.w;
    const RealType rhoi_base = hi1.x, ei = hi1.y, ci = hi1.z, om_i = hi1.w;
    const RealType sxxi = si0.x, syyi = si0.y, szzi = si0.z, dmgi = si0.w;
    const RealType sxyi = si1.x, syzi = si1.y, szxi = si1.z, Vi = si1.w;
    const bool is_solid_i   = (meta_i & 1u) != 0u;
    const bool ale_active_i = (meta_i & 2u) != 0u;
    const uint32_t cgrp_enc_i = (meta_i >> 3);
    const SPHVec4<RealType> sni = is_solid_i ? view.surf_normal[i] : SPHVec4<RealType>{ZERO, ZERO, ZERO, ZERO};

    const RealType v0xi = ale_active_i ? view.v0x[i] : vxi;
    const RealType v0yi = ale_active_i ? view.v0y[i] : vyi;
    const RealType v0zi = ale_active_i ? view.v0z[i] : vzi;
    const RealType Ti   = do_cond ? view.temperature[i] : ZERO;

    const bool muscl_ok_i = use_muscl && (dmgi < static_cast<RealType>(0.5)) && (view.nbr_count[i] >= static_cast<RealType>(12.0));
    SPHVec4<RealType> mi0{ZERO, ZERO, ZERO, ZERO}, mi1{ZERO, ZERO, ZERO, ZERO};
    SPHVec4<RealType> mi2{ZERO, ZERO, ZERO, ZERO}, mi3{ZERO, ZERO, ZERO, ZERO};
    if (muscl_ok_i) {
        mi0 = view.pack_muscl[i * 4 + 0];
        mi1 = view.pack_muscl[i * 4 + 1];
        mi2 = view.pack_muscl[i * 4 + 2];
        mi3 = view.pack_muscl[i * 4 + 3];
    }

    const int oid_i = (view.object_id[i] >= 0 && view.object_id[i] < view.num_materials) ? view.object_id[i] : 0;
    const MaterialTable3D& mat_i = view.materials[oid_i];

    int mx_min = 0, mx_max = 0, my_min = 0, my_max = 0, mz_min = 0, mz_max = 0;
    if (SPH3DMath::isReflectingWallBC(view.bcs[0]) && (xi - view.wall_pos[0]) < R_i && (xi >= view.wall_pos[0])) mx_min = -1;
    if (SPH3DMath::isReflectingWallBC(view.bcs[1]) && (view.wall_pos[1] - xi) < R_i && (xi <= view.wall_pos[1])) mx_max = +1;
    if (SPH3DMath::isReflectingWallBC(view.bcs[2]) && (yi - view.wall_pos[2]) < R_i && (yi >= view.wall_pos[2])) my_min = -1;
    if (SPH3DMath::isReflectingWallBC(view.bcs[3]) && (view.wall_pos[3] - yi) < R_i && (yi <= view.wall_pos[3])) my_max = +1;
    if (SPH3DMath::isReflectingWallBC(view.bcs[4]) && (zi - view.wall_pos[4]) < R_i && (zi >= view.wall_pos[4])) mz_min = -1;
    if (SPH3DMath::isReflectingWallBC(view.bcs[5]) && (view.wall_pos[5] - zi) < R_i && (zi <= view.wall_pos[5])) mz_max = +1;
    const bool near_wall = (mx_min != 0 || mx_max != 0 || my_min != 0 || my_max != 0 || mz_min != 0 || mz_max != 0);

    RealType sum_dm = ZERO;
    RealType sum_dpx = ZERO, sum_dpy = ZERO, sum_dpz = ZERO;
    RealType sum_dEtot = ZERO;
    RealType sum_qfric = ZERO;
    RealType sum_dT_cond = ZERO;

    auto eval_flux_pair = [&](size_t j_idx, bool is_ghost,
                              RealType dx, RealType dy, RealType dz, RealType r, RealType hj,
                              uint32_t meta_j,
                              RealType vxj, RealType vyj, RealType vzj, RealType pj,
                              RealType rhoj, RealType ej, RealType cj, RealType om_j,
                              RealType sxxj, RealType syyj, RealType szzj, RealType dmgj,
                              RealType sxyj, RealType syzj, RealType szxj, RealType Vj,
                              RealType v0xj, RealType v0yj, RealType v0zj) {
        const bool is_solid_j   = (meta_j & 1u) != 0u;
        const bool ale_active_j = (meta_j & 2u) != 0u;
        const bool same_grp     = ((meta_j >> 3) == cgrp_enc_i);

        // Unbonded solid-solid contact is resolved in the dedicated post-step
        // Jacobi Kinematic Impulse Contact pass (resolveKinematicSolidContactDevice),
        // keeping continuum Riemann fluxes strictly for bonded solids and fluid/gas interfaces.
        if (!same_grp && is_solid_i && is_solid_j && !is_ghost) return;

        RealType g_coeff = ZERO;
        RealType Wi = ZERO, dWdri = ZERO, inv_r_abs_dWi = ZERO, dWdhi = ZERO;
        RealType Wj = ZERO, dWdrj = ZERO, inv_r_abs_dWj = ZERO, dWdhj = ZERO;
        {
            SPH3DMath::evalKernel3D(r, hi, view.cfg.kernel_type, Wi, dWdri, inv_r_abs_dWi, dWdhi);
            if (hi == hj) {
                Wj = Wi; dWdrj = dWdri; inv_r_abs_dWj = inv_r_abs_dWi; dWdhj = dWdhi;
            } else {
                SPH3DMath::evalKernel3D(r, hj, view.cfg.kernel_type, Wj, dWdrj, inv_r_abs_dWj, dWdhj);
            }
            g_coeff = (Vi * Vi * (inv_r_abs_dWi / om_i)) + (Vj * Vj * (inv_r_abs_dWj / om_j));
        }
        if (g_coeff <= static_cast<RealType>(1.0e-30)) return;
        RealType Ax = g_coeff * dx;
        RealType Ay = g_coeff * dy;
        RealType Az = g_coeff * dz;
        RealType gamma_stab_eff = static_cast<RealType>(view.cfg.gamma_stab);

        RealType rhoL = rhoi_base, rhoR = rhoj;
        RealType pL   = pi_base,   pR   = pj;
        RealType uL   = vxi,       uR   = vxj;
        RealType vL   = vyi,       vR   = vyj;
        RealType wL   = vzi,       wR   = vzj;

        if (muscl_ok_i && same_grp && !is_ghost && dmgj < static_cast<RealType>(0.5) && view.nbr_count[j_idx] >= static_cast<RealType>(12.0)) {
            const SPHVec4<RealType> mj0 = view.pack_muscl[j_idx * 4 + 0];
            const SPHVec4<RealType> mj1 = view.pack_muscl[j_idx * 4 + 1];
            const SPHVec4<RealType> mj2 = view.pack_muscl[j_idx * 4 + 2];
            const SPHVec4<RealType> mj3 = view.pack_muscl[j_idx * 4 + 3];

            const RealType dp_ij = pR - pL;
            const RealType dp_L = mi0.x * dx + mi0.y * dy + mi0.z * dz;
            const RealType dp_R = mj0.x * dx + mj0.y * dy + mj0.z * dz;
            pL += HALF * SPH3DMath::minmodLimiter(dp_L, dp_ij);
            pR -= HALF * SPH3DMath::minmodLimiter(dp_R, dp_ij);

            const RealType drho_ij = rhoR - rhoL;
            const RealType drho_L = mi0.w * dx + mi1.x * dy + mi1.y * dz;
            const RealType drho_R = mj0.w * dx + mj1.x * dy + mj1.y * dz;
            rhoL = devMax(static_cast<RealType>(1.0e-7), rhoL + HALF * SPH3DMath::minmodLimiter(drho_L, drho_ij));
            rhoR = devMax(static_cast<RealType>(1.0e-7), rhoR - HALF * SPH3DMath::minmodLimiter(drho_R, drho_ij));

            const RealType du_ij = uR - uL, dv_ij = vR - vL, dw_ij = wR - wL;
            const RealType du_L = mi1.z * dx + mi1.w * dy + mi2.x * dz;
            const RealType dv_L = mi2.y * dx + mi2.z * dy + mi2.w * dz;
            const RealType dw_L = mi3.x * dx + mi3.y * dy + mi3.z * dz;
            const RealType du_R = mj1.z * dx + mj1.w * dy + mj2.x * dz;
            const RealType dv_R = mj2.y * dx + mj2.z * dy + mj2.w * dz;
            const RealType dw_R = mj3.x * dx + mj3.y * dy + mj3.z * dz;
            uL += HALF * SPH3DMath::minmodLimiter(du_L, du_ij);
            uR -= HALF * SPH3DMath::minmodLimiter(du_R, du_ij);
            vL += HALF * SPH3DMath::minmodLimiter(dv_L, dv_ij);
            vR -= HALF * SPH3DMath::minmodLimiter(dv_R, dv_ij);
            wL += HALF * SPH3DMath::minmodLimiter(dw_L, dw_ij);
            wR -= HALF * SPH3DMath::minmodLimiter(dw_R, dw_ij);
        }

        const bool has_ale = (!is_ghost) && same_grp && (ale_active_i || ale_active_j);

        RealType dm_ij, dpx_ij, dpy_ij, dpz_ij, dEtot_ij, qfric_ij;
        SPH3DMath::computePairwiseGammaALEFlux3D<RealType>(
            view.cfg.flux_scheme,
            gamma_stab_eff,
            static_cast<RealType>(view.cfg.av_alpha),
            static_cast<RealType>(view.cfg.av_beta),
            same_grp,
            static_cast<RealType>(view.cfg.contact_friction),
            static_cast<RealType>(view.cfg.contact_stiffness),
            Ax, Ay, Az,
            rhoL, uL, vL, wL, pL, ei, ci,
            sxxi, syyi, szzi, sxyi, syzi, szxi,
            dmgi, is_solid_i,
            rhoR, uR, vR, wR, pR, ej, cj,
            sxxj, syyj, szzj, sxyj, syzj, szxj,
            dmgj, is_solid_j,
            HALF * (v0xi + v0xj), HALF * (v0yi + v0yj), HALF * (v0zi + v0zj),
            has_ale,
            dm_ij, dpx_ij, dpy_ij, dpz_ij, dEtot_ij, qfric_ij
        );

        sum_dm    += dm_ij;
        sum_dpx   += dpx_ij;
        sum_dpy   += dpy_ij;
        sum_dpz   += dpz_ij;
        sum_dEtot += dEtot_ij;
        sum_qfric += qfric_ij;

        if (do_cond && !is_ghost) {
            const RealType dT = view.temperature[j_idx] - Ti;
            sum_dT_cond += TWO * static_cast<RealType>(view.cfg.thermal_diffusivity) * Vj
                         * HALF * (inv_r_abs_dWi + inv_r_abs_dWj) * dT;
        }
    };

    for (uint8_t lv = 0; lv < 3; ++lv) {
        if (view.level_count[lv] == 0u) continue;
        const RealType csize = SPH3DMath::levelCellSize(lv, view.h_base, view.h_max_cur);
        const RealType inv_c = ONE / csize;
        const RealType R_query = TWO * devMax(hi, view.level_h_max[lv]);
        const int32_t base_x  = static_cast<int32_t>(std::floor(xi * inv_c));
        const int32_t base_y  = static_cast<int32_t>(std::floor(yi * inv_c));
        const int32_t base_z  = static_cast<int32_t>(std::floor(zi * inv_c));
        const int32_t rad     = static_cast<int32_t>(std::ceil(R_query * inv_c));
        const int32_t c_min_x = static_cast<int32_t>(std::floor((xi - R_query) * inv_c));
        const int32_t c_max_x = static_cast<int32_t>(std::floor((xi + R_query) * inv_c));
        const int32_t c_min_y = static_cast<int32_t>(std::floor((yi - R_query) * inv_c));
        const int32_t c_max_y = static_cast<int32_t>(std::floor((yi + R_query) * inv_c));
        const int32_t c_min_z = static_cast<int32_t>(std::floor((zi - R_query) * inv_c));
        const int32_t c_max_z = static_cast<int32_t>(std::floor((zi + R_query) * inv_c));

        const size_t base_off = 0ULL;
        const uint64_t* key_lv = view.cell_key_pool  + base_off;
        const int32_t* head_lv = view.cell_head_pool + base_off;
        const int32_t* end_lv  = view.cell_end_pool  + base_off;

        for (int32_t dz = -rad; dz <= rad; ++dz) {
            const int32_t cz = base_z + dz;
            if (cz < c_min_z || cz > c_max_z) continue;
            for (int32_t dy = -rad; dy <= rad; ++dy) {
                const int32_t cy = base_y + dy;
                if (cy < c_min_y || cy > c_max_y) continue;
                for (int32_t dx = -rad; dx <= rad; ++dx) {
                    const int32_t cx = base_x + dx;
                    if (cx < c_min_x || cx > c_max_x) continue;

                    int32_t k_beg = 0, k_end = 0;
                    if (!lookupCellRange3D(key_lv, head_lv, end_lv, view.hash_mask, lv, cx, cy, cz, k_beg, k_end)) continue;

                    for (int32_t k = k_beg; k < k_end; ++k) {

                        const SPHVec4<RealType> qj = reinterpret_cast<const SPHVec4<RealType>*>(view.sorted_xyzh)[k];
                        const RealType xj = qj.x, yj = qj.y, zj = qj.z, hj0 = qj.w;
                        const RealType dx0 = xj - xi, dy0 = yj - yi, dz0 = zj - zi;
                        const RealType r2_0 = dx0 * dx0 + dy0 * dy0 + dz0 * dz0;
                        const RealType R_max0 = TWO * devMax(hi, hj0);
                        const bool in_range = (r2_0 < R_max0 * R_max0 && r2_0 > static_cast<RealType>(1.0e-28));
                        if (!in_range && !near_wall) continue;

                        const size_t ju = static_cast<size_t>(k);
                        const uint32_t meta_j = view.pack_f_flags[ju];

                        // Early contact-proximity reject before loading hydro/stress bundles!
                        if (!near_wall) {
                            if (ju == i) continue;
                            const RealType r0 = std::sqrt(r2_0);
                            if (((meta_j >> 3) != cgrp_enc_i) && is_solid_i && ((meta_j & 1u) != 0u)) {
                                if (r0 >= static_cast<RealType>(1.15) * devMax(hi, hj0)) continue;
                            }
                            const SPHVec4<RealType> hj_0 = view.pack_f_hydro0[ju];
                            const SPHVec4<RealType> hj_1 = view.pack_f_hydro1[ju];
                            const SPHVec4<RealType> sj_0 = view.pack_f_stress0[ju];
                            const SPHVec4<RealType> sj_1 = view.pack_f_stress1[ju];
                            const bool need_v0j = ((meta_j >> 3) == cgrp_enc_i) && (ale_active_i || ((meta_j & 2u) != 0u));
                            const RealType v0xj = need_v0j ? view.v0x[ju] : hj_0.x;
                            const RealType v0yj = need_v0j ? view.v0y[ju] : hj_0.y;
                            const RealType v0zj = need_v0j ? view.v0z[ju] : hj_0.z;

                            eval_flux_pair(
                                ju, false,
                                dx0, dy0, dz0, r0, hj0, meta_j,
                                hj_0.x, hj_0.y, hj_0.z, hj_0.w,
                                hj_1.x, hj_1.y, hj_1.z, hj_1.w,
                                sj_0.x, sj_0.y, sj_0.z, sj_0.w,
                                sj_1.x, sj_1.y, sj_1.z, sj_1.w,
                                v0xj, v0yj, v0zj
                            );
                            continue;
                        }

                        // Near-wall path (handles both real neighbor ju and virtual mirror ghosts)
                        const SPHVec4<RealType> hj_0 = view.pack_f_hydro0[ju];
                        const SPHVec4<RealType> hj_1 = view.pack_f_hydro1[ju];
                        const SPHVec4<RealType> sj_0 = view.pack_f_stress0[ju];
                        const SPHVec4<RealType> sj_1 = view.pack_f_stress1[ju];
                        const bool need_v0j = (ale_active_i || ((meta_j & 2u) != 0u));
                        const RealType v0xj = need_v0j ? view.v0x[ju] : hj_0.x;
                        const RealType v0yj = need_v0j ? view.v0y[ju] : hj_0.y;
                        const RealType v0zj = need_v0j ? view.v0z[ju] : hj_0.z;

                        if (in_range && ju != i) {
                            eval_flux_pair(
                                ju, false,
                                dx0, dy0, dz0, std::sqrt(r2_0), hj0, meta_j,
                                hj_0.x, hj_0.y, hj_0.z, hj_0.w,
                                hj_1.x, hj_1.y, hj_1.z, hj_1.w,
                                sj_0.x, sj_0.y, sj_0.z, sj_0.w,
                                sj_1.x, sj_1.y, sj_1.z, sj_1.w,
                                v0xj, v0yj, v0zj
                            );
                        }

                        for (int mx = mx_min; mx <= mx_max; ++mx) {
                            for (int my = my_min; my <= my_max; ++my) {
                                for (int mz = mz_min; mz <= mz_max; ++mz) {
                                    if (mx == 0 && my == 0 && mz == 0) continue;
                                    RealType x_m = xj, y_m = yj, z_m = zj;
                                    RealType vx_m = hj_0.x, vy_m = hj_0.y, vz_m = hj_0.z;
                                    RealType v0x_m = v0xj, v0y_m = v0yj, v0z_m = v0zj;
                                    RealType sxy_m = sj_1.x, syz_m = sj_1.y, szx_m = sj_1.z;

                                    if (mx != 0) {
                                        const int f = (mx < 0) ? 0 : 1;
                                        const bool sticky = (view.bcs[f] == MPMBoundaryCondition3D::Sticky);
                                        x_m = TWO * view.wall_pos[f] - x_m;
                                        vx_m = -vx_m; v0x_m = -v0x_m;
                                        if (sticky) { vy_m = -vy_m; vz_m = -vz_m; v0y_m = -v0y_m; v0z_m = -v0z_m; }
                                        SPH3DMath::reflectDeviatoricAxis(0, sticky, sxy_m, syz_m, szx_m);
                                    }
                                    if (my != 0) {
                                        const int f = (my < 0) ? 2 : 3;
                                        const bool sticky = (view.bcs[f] == MPMBoundaryCondition3D::Sticky);
                                        y_m = TWO * view.wall_pos[f] - y_m;
                                        vy_m = -vy_m; v0y_m = -v0y_m;
                                        if (sticky) { vx_m = -vx_m; vz_m = -vz_m; v0x_m = -v0x_m; v0z_m = -v0z_m; }
                                        SPH3DMath::reflectDeviatoricAxis(1, sticky, sxy_m, syz_m, szx_m);
                                    }
                                    if (mz != 0) {
                                        const int f = (mz < 0) ? 4 : 5;
                                        const bool sticky = (view.bcs[f] == MPMBoundaryCondition3D::Sticky);
                                        z_m = TWO * view.wall_pos[f] - z_m;
                                        vz_m = -vz_m; v0z_m = -v0z_m;
                                        if (sticky) { vx_m = -vx_m; vy_m = -vy_m; v0x_m = -v0x_m; v0y_m = -v0y_m; }
                                        SPH3DMath::reflectDeviatoricAxis(2, sticky, sxy_m, syz_m, szx_m);
                                    }
                                    const RealType dxm = x_m - xi, dym = y_m - yi, dzm = z_m - zi;
                                    const RealType r2m = dxm * dxm + dym * dym + dzm * dzm;
                                    if (r2m < R_max0 * R_max0 && r2m > static_cast<RealType>(1.0e-28)) {
                                        eval_flux_pair(
                                            ju, true,
                                            dxm, dym, dzm, std::sqrt(r2m), hj0, meta_j,
                                            vx_m, vy_m, vz_m, hj_0.w,
                                            hj_1.x, hj_1.y, hj_1.z, hj_1.w,
                                            sj_0.x, sj_0.y, sj_0.z, sj_0.w,
                                            sxy_m, syz_m, szx_m, sj_1.w,
                                            v0x_m, v0y_m, v0z_m
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    if (view.has_gravity) {
        const RealType mi = view.mass[i];
        sum_dpx += mi * view.gravity[0];
        sum_dpy += mi * view.gravity[1];
        sum_dpz += mi * view.gravity[2];
        sum_dEtot += mi * (view.gravity[0] * vxi + view.gravity[1] * vyi + view.gravity[2] * vzi);
    }

    if (view.cfg.enable_frictional_heating && sum_qfric > ZERO) {
        sum_dEtot += sum_qfric;
    }
    if (view.cfg.enable_thermal_conduction && mat_i.Cp > 1.0f) {
        sum_dEtot += view.mass[i] * static_cast<RealType>(mat_i.Cp) * sum_dT_cond;
    }

    view.dm_dt[i] = sum_dm;
    view.ax[i]    = sum_dpx;
    view.ay[i]    = sum_dpy;
    view.az[i]    = sum_dpz;
    view.de_dt[i] = sum_dEtot;
}

// ============================================================================
// Symplectic Leapfrog, SSP-RK2 & SSP-RK3 Conservative Time Integration Kernels
// ============================================================================

template <typename RealType>
__global__ void saveRKBaseKernel(SPHDeviceView3D<RealType> view) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= view.count) return;

    const RealType HALF = static_cast<RealType>(0.5);
    const RealType mi = view.mass[i];
    const RealType u  = view.vx[i];
    const RealType v  = view.vy[i];
    const RealType w  = view.vz[i];

    view.rk_x0[i] = view.x[i];
    view.rk_y0[i] = view.y[i];
    view.rk_z0[i] = view.z[i];
    view.rk_m0[i] = mi;
    view.rk_vol0_stage[i] = view.vol[i];
    view.rk_px0[i] = mi * u;
    view.rk_py0[i] = mi * v;
    view.rk_pz0[i] = mi * w;
    view.rk_Etot0[i] = mi * (view.e[i] + HALF * (u * u + v * v + w * w));
}

template <typename RealType>
__global__ void advanceConservativeStageKernel(
    SPHDeviceView3D<RealType> view,
    RealType w_old, RealType w_cur, RealType dt_stage, RealType sim_time, bool use_rk_base
) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= view.count) return;

    const RealType ZERO = static_cast<RealType>(0.0);
    const RealType HALF = static_cast<RealType>(0.5);
    const RealType ONE  = static_cast<RealType>(1.0);

    uint8_t fl = view.flags[i];
    if (!(fl & SPHParticleFlags::Active)) return;

    if (fl & SPHParticleFlags::IsFixed) {
        view.vx[i] = ZERO; view.vy[i] = ZERO; view.vz[i] = ZERO;
        return;
    }
    if (fl & SPHParticleFlags::IsRigid) {
        const RealType bx = use_rk_base ? view.rk_x0[i] : view.x[i];
        const RealType by = use_rk_base ? view.rk_y0[i] : view.y[i];
        const RealType bz = use_rk_base ? view.rk_z0[i] : view.z[i];
        view.x[i] = w_old * bx + w_cur * (view.x[i] + view.vx[i] * dt_stage);
        view.y[i] = w_old * by + w_cur * (view.y[i] + view.vy[i] * dt_stage);
        view.z[i] = w_old * bz + w_cur * (view.z[i] + view.vz[i] * dt_stage);
        return;
    }

    const RealType m_cur = view.mass[i];
    const RealType u_cur = view.vx[i], v_cur = view.vy[i], w_cur_v = view.vz[i];
    const RealType px_cur = m_cur * u_cur;
    const RealType py_cur = m_cur * v_cur;
    const RealType pz_cur = m_cur * w_cur_v;
    const RealType Etot_cur = m_cur * (view.e[i] + HALF * (u_cur * u_cur + v_cur * v_cur + w_cur_v * w_cur_v));

    RealType dm = view.dm_dt[i] * dt_stage;
    RealType flux_scale = ONE;
    const RealType m_floor = static_cast<RealType>(1.0e-7) * view.vol[i];
    if (m_cur + dm < m_floor) {
        const RealType dm_cap = (m_cur > m_floor) ? HALF * (m_floor - m_cur) : ZERO;
        flux_scale = (dm < static_cast<RealType>(-1.0e-30)) ? devClamp(dm_cap / dm, ZERO, ONE) : ZERO;
        dm = dm_cap;
    }

    const RealType m_cand    = m_cur + dm;
    const RealType px_cand   = px_cur + view.ax[i] * dt_stage * flux_scale;
    const RealType py_cand   = py_cur + view.ay[i] * dt_stage * flux_scale;
    const RealType pz_cand   = pz_cur + view.az[i] * dt_stage * flux_scale;
    const RealType Etot_cand = Etot_cur + view.de_dt[i] * dt_stage * flux_scale;

    const RealType div0 = devClamp(view.div_v0[i] * dt_stage, static_cast<RealType>(-0.45), static_cast<RealType>(0.45));
    const RealType vol_cand = view.vol[i] * std::exp(div0);

    const RealType m_new   = use_rk_base ? (w_old * view.rk_m0[i]         + w_cur * m_cand)    : m_cand;
    const RealType vol_new = use_rk_base ? (w_old * view.rk_vol0_stage[i] + w_cur * vol_cand)  : vol_cand;
    const RealType px_new  = use_rk_base ? (w_old * view.rk_px0[i]        + w_cur * px_cand)   : px_cand;
    const RealType py_new  = use_rk_base ? (w_old * view.rk_py0[i]        + w_cur * py_cand)   : py_cand;
    const RealType pz_new  = use_rk_base ? (w_old * view.rk_pz0[i]        + w_cur * pz_cand)   : pz_cand;
    const RealType Et_new  = use_rk_base ? (w_old * view.rk_Etot0[i]      + w_cur * Etot_cand) : Etot_cand;

    view.x[i] = use_rk_base ? (w_old * view.rk_x0[i] + w_cur * (view.x[i] + view.v0x[i] * dt_stage))
                            : (view.x[i] + view.v0x[i] * dt_stage);
    view.y[i] = use_rk_base ? (w_old * view.rk_y0[i] + w_cur * (view.y[i] + view.v0y[i] * dt_stage))
                            : (view.y[i] + view.v0y[i] * dt_stage);
    view.z[i] = use_rk_base ? (w_old * view.rk_z0[i] + w_cur * (view.z[i] + view.v0z[i] * dt_stage))
                            : (view.z[i] + view.v0z[i] * dt_stage);

    const RealType inv_m = ONE / devMax(static_cast<RealType>(1.0e-24), m_new);
    const RealType vx_new = px_new * inv_m;
    const RealType vy_new = py_new * inv_m;
    const RealType vz_new = pz_new * inv_m;
    const RealType e_kin_spec = HALF * (vx_new * vx_new + vy_new * vy_new + vz_new * vz_new);
    const RealType e_int_new  = devMax(ZERO, Et_new * inv_m - e_kin_spec);
    RealType vol_clamped = devMax(static_cast<RealType>(1.0e-24), vol_new);

    const int oid = (view.object_id[i] >= 0 && view.object_id[i] < view.num_materials) ? view.object_id[i] : 0;
    const MaterialTable3D& mat_i = view.materials[oid];
    const bool is_solid_i = (mat_i.material_model != MPMMaterialModel::IdealGas &&
                             mat_i.material_model != MPMMaterialModel::TaitWater &&
                             !(isEnergeticModel(mat_i.material_model) && view.lambda[i] > static_cast<RealType>(0.5)));
    const RealType h_min_eff = is_solid_i
        ? devMax(static_cast<RealType>(view.cfg.h_min_ratio), static_cast<RealType>(0.50))
        : static_cast<RealType>(view.cfg.h_min_ratio);
    const RealType h_max_eff = is_solid_i
        ? devMin(static_cast<RealType>(view.cfg.h_max_ratio), static_cast<RealType>(1.35))
        : static_cast<RealType>(view.cfg.h_max_ratio);
    const RealType vol_min_h = devMax(static_cast<RealType>(1.0e-24), h_min_eff * h_min_eff * h_min_eff * view.vol0[i]);
    const RealType vol_max_h = devMax(vol_min_h, h_max_eff * h_max_eff * h_max_eff * view.vol0[i]);
    vol_clamped = devClamp(vol_clamped, vol_min_h, vol_max_h);
    if (is_solid_i && view.damage[i] >= static_cast<RealType>(0.999)) {
        const RealType vol_floor = static_cast<RealType>(0.85) * view.vol0[i];
        if (vol_clamped > view.vol0[i]) vol_clamped = view.vol0[i];
        if (vol_clamped < vol_floor)    vol_clamped = vol_floor;
    }

    view.mass[i] = m_new;
    view.vol[i]  = vol_clamped;
    view.rho[i]  = devMax(static_cast<RealType>(1.0e-7), m_new / vol_clamped);
    view.vx[i]   = vx_new;
    view.vy[i]   = vy_new;
    view.vz[i]   = vz_new;
    view.e[i]    = e_int_new;

    const RealType h_raw = view.h0[i] * std::cbrt(vol_clamped / devMax(static_cast<RealType>(1.0e-24), view.vol0[i]));
    view.h[i] = devClamp(h_raw,
                         h_min_eff * view.h0[i],
                         h_max_eff * view.h0[i]);

    RealType L_loc[9];
    #pragma unroll
    for (int k = 0; k < 9; ++k) L_loc[k] = view.L_vel[i * 9 + k];

    SPH3DMath::updateConstitutivePoint3D<RealType>(
        view.materials[oid],
        w_cur * dt_stage,
        sim_time,
        L_loc,
        view.rho[i], view.vol[i], view.vol0[i], view.weibull_factor[i],
        view.p[i], view.e[i], view.temperature[i], view.c_sound[i],
        view.sxx[i], view.syy[i], view.szz[i], view.sxy[i], view.syz[i], view.szx[i],
        view.eps_p[i], view.damage[i], view.lambda[i], view.t_arrival[i], view.s_shock[i],
        fl
    );
    view.flags[i] = fl;
}

template <typename RealType>
__global__ void symplecticUSLKickPackKernel(
    SPHDeviceView3D<RealType> view, RealType dt
) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= view.count) return;

    const RealType ZERO = static_cast<RealType>(0.0);
    const RealType HALF = static_cast<RealType>(0.5);
    const RealType ONE  = static_cast<RealType>(1.0);

    const uint8_t fl = view.flags[i];
    if (!(fl & SPHParticleFlags::Active)) return;
    const RealType voli = view.vol[i];

    if (fl & SPHParticleFlags::IsFixed) {
        view.vx[i] = ZERO; view.vy[i] = ZERO; view.vz[i] = ZERO;
        view.v0x[i] = ZERO; view.v0y[i] = ZERO; view.v0z[i] = ZERO;
        view.pack_p1_vel_vol[i] = SPHVec4<RealType>{ZERO, ZERO, ZERO, voli};
        return;
    }
    if (fl & SPHParticleFlags::IsRigid) {
        view.pack_p1_vel_vol[i] = SPHVec4<RealType>{view.vx[i], view.vy[i], view.vz[i], voli};
        return;
    }

    const RealType m_cur = view.mass[i];
    const RealType u_old = view.vx[i], v_old = view.vy[i], w_old = view.vz[i];
    const RealType shift_x = view.v0x[i] - u_old;
    const RealType shift_y = view.v0y[i] - v_old;
    const RealType shift_z = view.v0z[i] - w_old;

    const RealType px_cur = m_cur * u_old;
    const RealType py_cur = m_cur * v_old;
    const RealType pz_cur = m_cur * w_old;
    const RealType Etot_cur = m_cur * (view.e[i] + HALF * (u_old * u_old + v_old * v_old + w_old * w_old));

    RealType dm = view.dm_dt[i] * dt;
    RealType flux_scale = ONE;
    const RealType m_floor = static_cast<RealType>(1.0e-7) * voli;
    if (m_cur + dm < m_floor) {
        const RealType dm_cap = (m_cur > m_floor) ? HALF * (m_floor - m_cur) : ZERO;
        flux_scale = (dm < static_cast<RealType>(-1.0e-30)) ? devClamp(dm_cap / dm, ZERO, ONE) : ZERO;
        dm = dm_cap;
    }

    const RealType m_new   = m_cur + dm;
    const RealType px_new  = px_cur + view.ax[i] * dt * flux_scale;
    const RealType py_new  = py_cur + view.ay[i] * dt * flux_scale;
    const RealType pz_new  = pz_cur + view.az[i] * dt * flux_scale;
    const RealType Et_new  = Etot_cur + view.de_dt[i] * dt * flux_scale;

    const RealType inv_m  = ONE / devMax(static_cast<RealType>(1.0e-24), m_new);
    const RealType vx_new = px_new * inv_m;
    const RealType vy_new = py_new * inv_m;
    const RealType vz_new = pz_new * inv_m;
    const RealType e_kin  = HALF * (vx_new * vx_new + vy_new * vy_new + vz_new * vz_new);
    const RealType e_new  = devMax(ZERO, Et_new * inv_m - e_kin);

    view.mass[i] = m_new;
    view.rho[i]  = devMax(static_cast<RealType>(1.0e-7), m_new / voli);
    view.vx[i]   = vx_new;
    view.vy[i]   = vy_new;
    view.vz[i]   = vz_new;
    view.e[i]    = e_new;

    const SPHALEMode eff_ale = (view.ale_mode[i] != static_cast<int8_t>(SPHALEMode::Inherit))
                             ? static_cast<SPHALEMode>(view.ale_mode[i]) : view.cfg.ale_mode;
    if (eff_ale == SPHALEMode::Eulerian) {
        view.v0x[i] = ZERO; view.v0y[i] = ZERO; view.v0z[i] = ZERO;
    } else {
        view.v0x[i] = vx_new + shift_x;
        view.v0y[i] = vy_new + shift_y;
        view.v0z[i] = vz_new + shift_z;
    }

    // Repack 128-bit {vx_new, vy_new, vz_new, vol_i} for fused Pass 3 staggered strain-rate + constitutive + drift!
    view.pack_p1_vel_vol[i] = SPHVec4<RealType>{vx_new, vy_new, vz_new, voli};
}

template <typename RealType>
__global__ __launch_bounds__(SPH_CUDA_BLOCK, 3)
void symplecticUSLFusedVelGradConstitutiveDriftKernel(
    SPHDeviceView3D<RealType> view, RealType dt, RealType sim_time_half
) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= view.count) return;

    uint8_t fl = view.flags[i];
    if (!(fl & SPHParticleFlags::Active) || (fl & SPHParticleFlags::IsFixed)) return;
    if (fl & SPHParticleFlags::IsRigid) {
        view.x[i] += view.vx[i] * dt;
        view.y[i] += view.vy[i] * dt;
        view.z[i] += view.vz[i] * dt;
        return;
    }

    const RealType ZERO = static_cast<RealType>(0.0);
    const RealType ONE  = static_cast<RealType>(1.0);
    const RealType TWO  = static_cast<RealType>(2.0);

    // Read immutable pre-drift sorted_xyzh and freshly kicked pack_p1_vel_vol (100% disjoint from output buffers!)
    const SPHVec4<RealType> qi  = reinterpret_cast<const SPHVec4<RealType>*>(view.sorted_xyzh)[i];
    const SPHVec4<RealType> vvi = view.pack_p1_vel_vol[i];
    const uint32_t meta_i       = view.pack_f_flags[i];

    const RealType xi = qi.x, yi = qi.y, zi = qi.z, hi = qi.w;
    const RealType vxi = vvi.x, vyi = vvi.y, vzi = vvi.z, voli = vvi.w;
    const RealType R_i = TWO * hi;
    const RealType R_i2 = R_i * R_i;
    const bool i_intact = ((meta_i & 4u) == 0u);
    const uint32_t cgrp_enc_i = (meta_i >> 3);

    int mx_min = 0, mx_max = 0, my_min = 0, my_max = 0, mz_min = 0, mz_max = 0;
    if (SPH3DMath::isReflectingWallBC(view.bcs[0]) && (xi - view.wall_pos[0]) < R_i && (xi >= view.wall_pos[0])) mx_min = -1;
    if (SPH3DMath::isReflectingWallBC(view.bcs[1]) && (view.wall_pos[1] - xi) < R_i && (xi <= view.wall_pos[1])) mx_max = +1;
    if (SPH3DMath::isReflectingWallBC(view.bcs[2]) && (yi - view.wall_pos[2]) < R_i && (yi >= view.wall_pos[2])) my_min = -1;
    if (SPH3DMath::isReflectingWallBC(view.bcs[3]) && (view.wall_pos[3] - yi) < R_i && (yi <= view.wall_pos[3])) my_max = +1;
    if (SPH3DMath::isReflectingWallBC(view.bcs[4]) && (zi - view.wall_pos[4]) < R_i && (zi >= view.wall_pos[4])) mz_min = -1;
    if (SPH3DMath::isReflectingWallBC(view.bcs[5]) && (view.wall_pos[5] - zi) < R_i && (zi <= view.wall_pos[5])) mz_max = +1;
    const bool near_wall = (mx_min != 0 || mx_max != 0 || my_min != 0 || my_max != 0 || mz_min != 0 || mz_max != 0);

    RealType Lv_raw[9] = {ZERO, ZERO, ZERO, ZERO, ZERO, ZERO, ZERO, ZERO, ZERO};

    auto accum_vel = [&](RealType xj, RealType yj, RealType zj,
                         RealType vxj, RealType vyj, RealType vzj, RealType Vj) {
        const RealType dx = xj - xi;
        const RealType dy = yj - yi;
        const RealType dz = zj - zi;
        const RealType r2 = dx * dx + dy * dy + dz * dz;
        if (r2 >= R_i2 || r2 <= static_cast<RealType>(1.0e-30)) return;
        const RealType r = std::sqrt(r2);
        RealType Wi, dWdri, inv_r_abs_dWi, dWdhi;
        SPH3DMath::evalKernel3D(r, hi, view.cfg.kernel_type, Wi, dWdri, inv_r_abs_dWi, dWdhi);
        const RealType VgWx = Vj * inv_r_abs_dWi * dx;
        const RealType VgWy = Vj * inv_r_abs_dWi * dy;
        const RealType VgWz = Vj * inv_r_abs_dWi * dz;
        const RealType dvx = vxj - vxi;
        const RealType dvy = vyj - vyi;
        const RealType dvz = vzj - vzi;
        Lv_raw[0] += dvx * VgWx; Lv_raw[1] += dvx * VgWy; Lv_raw[2] += dvx * VgWz;
        Lv_raw[3] += dvy * VgWx; Lv_raw[4] += dvy * VgWy; Lv_raw[5] += dvy * VgWz;
        Lv_raw[6] += dvz * VgWx; Lv_raw[7] += dvz * VgWy; Lv_raw[8] += dvz * VgWz;
    };

    for (uint8_t lv = 0; lv < 3; ++lv) {
        if (view.level_count[lv] == 0u) continue;
        const RealType csize = SPH3DMath::levelCellSize(lv, view.h_base, view.h_max_cur);
        const RealType inv_c = ONE / csize;
        const int32_t base_x  = static_cast<int32_t>(std::floor(xi * inv_c));
        const int32_t base_y  = static_cast<int32_t>(std::floor(yi * inv_c));
        const int32_t base_z  = static_cast<int32_t>(std::floor(zi * inv_c));
        const int32_t rad     = static_cast<int32_t>(std::ceil(R_i * inv_c));
        const int32_t c_min_x = static_cast<int32_t>(std::floor((xi - R_i) * inv_c));
        const int32_t c_max_x = static_cast<int32_t>(std::floor((xi + R_i) * inv_c));
        const int32_t c_min_y = static_cast<int32_t>(std::floor((yi - R_i) * inv_c));
        const int32_t c_max_y = static_cast<int32_t>(std::floor((yi + R_i) * inv_c));
        const int32_t c_min_z = static_cast<int32_t>(std::floor((zi - R_i) * inv_c));
        const int32_t c_max_z = static_cast<int32_t>(std::floor((zi + R_i) * inv_c));

        const size_t base_off = 0ULL;
        const uint64_t* key_lv = view.cell_key_pool  + base_off;
        const int32_t* head_lv = view.cell_head_pool + base_off;
        const int32_t* end_lv  = view.cell_end_pool  + base_off;

        for (int32_t dz = -rad; dz <= rad; ++dz) {
            const int32_t cz = base_z + dz;
            if (cz < c_min_z || cz > c_max_z) continue;
            for (int32_t dy = -rad; dy <= rad; ++dy) {
                const int32_t cy = base_y + dy;
                if (cy < c_min_y || cy > c_max_y) continue;
                for (int32_t dx = -rad; dx <= rad; ++dx) {
                    const int32_t cx = base_x + dx;
                    if (cx < c_min_x || cx > c_max_x) continue;

                    int32_t k_beg = 0, k_end = 0;
                    if (!lookupCellRange3D(key_lv, head_lv, end_lv, view.hash_mask, lv, cx, cy, cz, k_beg, k_end)) continue;

                    for (int32_t k = k_beg; k < k_end; ++k) {

                        const SPHVec4<RealType> qj = reinterpret_cast<const SPHVec4<RealType>*>(view.sorted_xyzh)[k];
                        const RealType xj = qj.x, yj = qj.y, zj = qj.z;
                        if (!near_wall) {
                            if (static_cast<size_t>(k) == i) continue;
                            const RealType dx0 = xj - xi, dy0 = yj - yi, dz0 = zj - zi;
                            if (dx0 * dx0 + dy0 * dy0 + dz0 * dz0 >= R_i2) continue;
                        }

                        const uint32_t meta_j = view.pack_f_flags[k];
                        if ((meta_j >> 3) != cgrp_enc_i) continue;
                        if (i_intact && ((meta_j & 4u) != 0u)) continue;

                        const SPHVec4<RealType> vvj = view.pack_p1_vel_vol[k];
                        if (static_cast<size_t>(k) != i) {
                            accum_vel(xj, yj, zj, vvj.x, vvj.y, vvj.z, vvj.w);
                        }

                        if (near_wall) {
                            for (int mx = mx_min; mx <= mx_max; ++mx) {
                                for (int my = my_min; my <= my_max; ++my) {
                                    for (int mz = mz_min; mz <= mz_max; ++mz) {
                                        if (mx == 0 && my == 0 && mz == 0) continue;
                                        RealType x_m = xj, y_m = yj, z_m = zj;
                                        RealType vx_m = vvj.x, vy_m = vvj.y, vz_m = vvj.z;
                                        if (mx != 0) {
                                            const int f = (mx < 0) ? 0 : 1;
                                            x_m = TWO * view.wall_pos[f] - x_m; vx_m = -vx_m;
                                            if (view.bcs[f] == MPMBoundaryCondition3D::Sticky) { vy_m = -vy_m; vz_m = -vz_m; }
                                        }
                                        if (my != 0) {
                                            const int f = (my < 0) ? 2 : 3;
                                            y_m = TWO * view.wall_pos[f] - y_m; vy_m = -vy_m;
                                            if (view.bcs[f] == MPMBoundaryCondition3D::Sticky) { vx_m = -vx_m; vz_m = -vz_m; }
                                        }
                                        if (mz != 0) {
                                            const int f = (mz < 0) ? 4 : 5;
                                            z_m = TWO * view.wall_pos[f] - z_m; vz_m = -vz_m;
                                            if (view.bcs[f] == MPMBoundaryCondition3D::Sticky) { vx_m = -vx_m; vy_m = -vy_m; }
                                        }
                                        accum_vel(x_m, y_m, z_m, vx_m, vy_m, vz_m, vvj.w);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    RealType B[6];
    #pragma unroll
    for (int k = 0; k < 6; ++k) B[k] = view.B_inv[i * 6 + k];

    RealType L_loc[9];
    if (view.nbr_count[i] < static_cast<RealType>(6.0)) {
        #pragma unroll
        for (int k = 0; k < 9; ++k) L_loc[k] = ZERO;
    } else {
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            SPH3DMath::mulSym3x3Vec(B, Lv_raw[r * 3 + 0], Lv_raw[r * 3 + 1], Lv_raw[r * 3 + 2],
                                    L_loc[r * 3 + 0], L_loc[r * 3 + 1], L_loc[r * 3 + 2]);
        }
    }
    if (view.pack_muscl != nullptr) {
        view.pack_muscl[i * 4ULL + 1ULL].z = L_loc[0];
        view.pack_muscl[i * 4ULL + 1ULL].w = L_loc[1];
        view.pack_muscl[i * 4ULL + 2ULL] = SPHVec4<RealType>{L_loc[2], L_loc[3], L_loc[4], L_loc[5]};
        view.pack_muscl[i * 4ULL + 3ULL] = SPHVec4<RealType>{L_loc[6], L_loc[7], L_loc[8], ZERO};
    }

    const int oid = (view.object_id[i] >= 0 && view.object_id[i] < view.num_materials) ? view.object_id[i] : 0;
    const MaterialTable3D& mat_i = view.materials[oid];
    const bool is_solid_i = (mat_i.material_model != MPMMaterialModel::IdealGas &&
                             mat_i.material_model != MPMMaterialModel::TaitWater &&
                             !(isEnergeticModel(mat_i.material_model) && view.lambda[i] > static_cast<RealType>(0.5)));

    const SPHALEMode eff_ale = (view.ale_mode[i] != static_cast<int8_t>(SPHALEMode::Inherit))
                             ? static_cast<SPHALEMode>(view.ale_mode[i]) : view.cfg.ale_mode;
    const RealType div_v_raw = Lv_raw[0] + Lv_raw[4] + Lv_raw[8];
    const RealType div_v_loc = L_loc[0] + L_loc[4] + L_loc[8];
    const RealType div_v0_i = (eff_ale == SPHALEMode::Eulerian) ? ZERO : (is_solid_i ? div_v_loc : div_v_raw);
    const RealType div0     = devClamp(div_v0_i * dt, static_cast<RealType>(-0.45), static_cast<RealType>(0.45));
    RealType vol_new        = devMax(static_cast<RealType>(1.0e-24), voli * std::exp(div0));
    const RealType h_min_eff = is_solid_i
        ? devMax(static_cast<RealType>(view.cfg.h_min_ratio), static_cast<RealType>(0.50))
        : static_cast<RealType>(view.cfg.h_min_ratio);
    const RealType h_max_eff = is_solid_i
        ? devMin(static_cast<RealType>(view.cfg.h_max_ratio), static_cast<RealType>(1.35))
        : static_cast<RealType>(view.cfg.h_max_ratio);
    const RealType vol_min_h = devMax(static_cast<RealType>(1.0e-24), h_min_eff * h_min_eff * h_min_eff * view.vol0[i]);
    const RealType vol_max_h = devMax(vol_min_h, h_max_eff * h_max_eff * h_max_eff * view.vol0[i]);
    vol_new = devClamp(vol_new, vol_min_h, vol_max_h);
    const bool is_failed_solid = is_solid_i && (view.damage[i] >= static_cast<RealType>(0.999));
    if (is_failed_solid) {
        const RealType vol_floor = static_cast<RealType>(0.85) * view.vol0[i];
        const RealType vol_ceil  = static_cast<RealType>(1.50) * view.vol0[i];
        if (vol_new > vol_ceil)  vol_new = vol_ceil;
        if (vol_new < vol_floor) vol_new = vol_floor;
    }
    if (is_solid_i && view.nbr_count[i] < static_cast<RealType>(6.0)) {
        const RealType relax = devMin(ONE, (view.c_sound[i] * dt) / devMax(static_cast<RealType>(1.0e-12), hi));
        vol_new += relax * (view.vol0[i] - vol_new);
    }

    view.vol[i] = vol_new;
    view.rho[i] = devMax(static_cast<RealType>(1.0e-7), view.mass[i] / vol_new);

    SPH3DMath::updateConstitutivePoint3D<RealType>(
        view.materials[oid],
        dt,
        sim_time_half,
        L_loc,
        view.rho[i], view.vol[i], view.vol0[i], view.weibull_factor[i],
        view.p[i], view.e[i], view.temperature[i], view.c_sound[i],
        view.sxx[i], view.syy[i], view.szz[i], view.sxy[i], view.syz[i], view.szx[i],
        view.eps_p[i], view.damage[i], view.lambda[i], view.t_arrival[i], view.s_shock[i],
        fl
    );
    view.flags[i] = fl;

    const RealType h_raw = view.h0[i] * std::cbrt(vol_new / devMax(static_cast<RealType>(1.0e-24), view.vol0[i]));
    const RealType h_max_cur_eff = is_failed_solid ? view.h0[i] : (h_max_eff * view.h0[i]);
    view.h[i] = devClamp(h_raw,
                         h_min_eff * view.h0[i],
                         h_max_cur_eff);

    if (eff_ale != SPHALEMode::Eulerian) {
        view.x[i] = xi + view.v0x[i] * dt;
        view.y[i] = yi + view.v0y[i] * dt;
        view.z[i] = zi + view.v0z[i] * dt;
    }
}

// ============================================================================
// Domain Boundary Tractions (Lysmer Dashpot, Transmitting, Terminate, Rigid AABB)
// ============================================================================

template <typename RealType>
__global__ void applyBoundaryTractionsAndObstaclesKernel(
    SPHDeviceView3D<RealType> view, RealType dt, int32_t* __restrict__ terminated_flag
) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= view.count) return;

    uint8_t fl = view.flags[i];
    if (!(fl & SPHParticleFlags::Active)) return;
    if (fl & (SPHParticleFlags::IsFixed | SPHParticleFlags::IsRigid)) return;

    const RealType ZERO = static_cast<RealType>(0.0);
    RealType xi  = view.x[i];
    RealType yi  = view.y[i];
    RealType zi  = view.z[i];
    RealType vxi = view.vx[i];
    RealType vyi = view.vy[i];
    RealType vzi = view.vz[i];
    const RealType hi = view.h[i];

    const RealType zp_lys = static_cast<RealType>(view.lysmer.rho * view.lysmer.c_p * view.lysmer.normal_relaxation);
    const RealType zs_lys = static_cast<RealType>(view.lysmer.rho * view.lysmer.c_s * view.lysmer.shear_relaxation);
    const RealType dp_i = std::cbrt(view.vol[i]);
    const RealType dp_area = dp_i * dp_i;
    const RealType inv_m = static_cast<RealType>(1.0) / devMax(static_cast<RealType>(1.0e-18), view.mass[i]);

    auto check_face = [&](int f, RealType& coord, RealType wall, RealType sign_out, RealType& vn, RealType& vt1, RealType& vt2) {
        const MPMBoundaryCondition3D bc = view.bcs[f];
        const RealType dist_out = (coord - wall) * sign_out;
        if (bc == MPMBoundaryCondition3D::LysmerDashpot && dist_out > -hi) {
            const RealType damp_n = std::exp(-zp_lys * dp_area * inv_m * dt);
            const RealType damp_s = std::exp(-zs_lys * dp_area * inv_m * dt);
            vn  *= damp_n;
            vt1 *= damp_s;
            vt2 *= damp_s;
        } else if (dist_out > ZERO) {
            if (bc == MPMBoundaryCondition3D::Transmitting) {
                fl &= static_cast<uint8_t>(~SPHParticleFlags::Active);
            } else if (bc == MPMBoundaryCondition3D::Terminate) {
                *terminated_flag = 1;
            } else if (SPH3DMath::isReflectingWallBC(bc)) {
                coord = wall - sign_out * static_cast<RealType>(0.25) * dp_i;
                if (vn * sign_out > ZERO) vn = ZERO;
                if (bc == MPMBoundaryCondition3D::Sticky) { vt1 = ZERO; vt2 = ZERO; }
            }
        }
    };

    check_face(0, xi, view.wall_pos[0], static_cast<RealType>(-1.0), vxi, vyi, vzi);
    check_face(1, xi, view.wall_pos[1], static_cast<RealType>(+1.0), vxi, vyi, vzi);
    check_face(2, yi, view.wall_pos[2], static_cast<RealType>(-1.0), vyi, vxi, vzi);
    check_face(3, yi, view.wall_pos[3], static_cast<RealType>(+1.0), vyi, vxi, vzi);
    check_face(4, zi, view.wall_pos[4], static_cast<RealType>(-1.0), vzi, vxi, vyi);
    check_face(5, zi, view.wall_pos[5], static_cast<RealType>(+1.0), vzi, vxi, vyi);

    for (int b = 0; b < view.num_rigid_boxes; ++b) {
        const SPHRigidBoxObstacle3D box = view.rigid_boxes[b];
        const RealType bx0 = static_cast<RealType>(box.xmin), bx1 = static_cast<RealType>(box.xmax);
        const RealType by0 = static_cast<RealType>(box.ymin), by1 = static_cast<RealType>(box.ymax);
        const RealType bz0 = static_cast<RealType>(box.zmin), bz1 = static_cast<RealType>(box.zmax);
        if (xi > bx0 && xi < bx1 && yi > by0 && yi < by1 && zi > bz0 && zi < bz1) {
            const RealType dx0 = xi - bx0, dx1 = bx1 - xi;
            const RealType dy0 = yi - by0, dy1 = by1 - yi;
            const RealType dz0 = zi - bz0, dz1 = bz1 - zi;
            const RealType dmin = devMin(devMin(dx0, dx1), devMin(devMin(dy0, dy1), devMin(dz0, dz1)));
            if (dmin == dx0)      { xi = bx0; if (vxi > ZERO) vxi = ZERO; }
            else if (dmin == dx1) { xi = bx1; if (vxi < ZERO) vxi = ZERO; }
            else if (dmin == dy0) { yi = by0; if (vyi > ZERO) vyi = ZERO; }
            else if (dmin == dy1) { yi = by1; if (vyi < ZERO) vyi = ZERO; }
            else if (dmin == dz0) { zi = bz0; if (vzi > ZERO) vzi = ZERO; }
            else                  { zi = bz1; if (vzi < ZERO) vzi = ZERO; }
        }
    }

    view.x[i]   = xi;
    view.y[i]   = yi;
    view.z[i]   = zi;
    view.vx[i]  = vxi;
    view.vy[i]  = vyi;
    view.vz[i]  = vzi;
    view.flags[i] = fl;
}

// ============================================================================
// Multi-Resolution Sparse Nodal Bardenhagen Continuum Solid-Solid Contact
// ============================================================================
// Completely decoupled from continuum Riemann fluxes and zero position teleportation:
//  - Pass 1 (tag): Marks active interface solid particles (unbonded solid neighbor within 1.5*max(dp_i, dp_j))
//    and assigns symmetric multi-resolution level lv_c so mixed particle sizes meet on a pore-free grid.
//  - Pass 2 (P2G): Scatters mass, momentum, and exact mass-gradient normals onto sparse open-addressed
//    group-node (ng) and total-node (nt) hash tables (0 B volumetric grid).
//  - Pass 3 (Solve): Computes exact antisymmetric outward normal n = 2*g_g - g_tot (Nairn 2013)
//    and applies inelastic normal + Coulomb friction velocity corrections at shared nodes.
//  - Pass 4 (G2P): Gathers smooth continuum dv back to interface particles (v += dv, x += dv*dt).

template <typename RealType>
__device__ __forceinline__ void devAtomicAddReal(RealType* addr, RealType val) {
    atomicAdd(addr, val);
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 600)
template <>
__device__ __forceinline__ void devAtomicAddReal<double>(double* addr, double val) {
    unsigned long long* addr_ull = reinterpret_cast<unsigned long long*>(addr);
    unsigned long long old = *addr_ull, assumed;
    do {
        assumed = old;
        old = atomicCAS(addr_ull, assumed, __double_as_longlong(val + __longlong_as_double(assumed)));
    } while (assumed != old);
}
#endif

__device__ __forceinline__ int32_t bardenDeviceFindOrInsert(uint64_t* keys, uint32_t mask, uint64_t key, bool& is_new) {
    is_new = false;
    uint32_t slot = SPH3DMath::bardenHashSlot(key, mask);
    unsigned long long* keys_ull = reinterpret_cast<unsigned long long*>(keys);
    const unsigned long long key_ull = static_cast<unsigned long long>(key);
    const unsigned long long empty_ull = static_cast<unsigned long long>(SPH3DMath::kBardenEmptyKey);
    for (uint32_t p = 0; p < 64u; ++p) {
        const unsigned long long cur = keys_ull[slot];
        if (cur == key_ull) return static_cast<int32_t>(slot);
        if (cur == empty_ull) {
            const unsigned long long prev = atomicCAS(&keys_ull[slot], empty_ull, key_ull);
            if (prev == empty_ull) {
                is_new = true;
                return static_cast<int32_t>(slot);
            }
            if (prev == key_ull) return static_cast<int32_t>(slot);
        }
        slot = (slot + 1u) & mask;
    }
    return -1;
}

__device__ __forceinline__ int32_t bardenDeviceLookup(const uint64_t* keys, uint32_t mask, uint64_t key) {
    uint32_t slot = SPH3DMath::bardenHashSlot(key, mask);
    for (uint32_t p = 0; p < 64u; ++p) {
        const uint64_t cur = keys[slot];
        if (cur == key) return static_cast<int32_t>(slot);
        if (cur == SPH3DMath::kBardenEmptyKey) return -1;
        slot = (slot + 1u) & mask;
    }
    return -1;
}

template <typename RealType>
__global__ void tagBardenhagenInterfaceKernel(
    SPHDeviceView3D<RealType> view,
    RealType dp_base,
    RealType dp_max,
    uint32_t* iface_cnt_out
) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= view.count) return;

    const RealType ZERO = static_cast<RealType>(0.0);
    const RealType ONE  = static_cast<RealType>(1.0);

    const uint8_t fl_i = view.flags[i];
    if (!(fl_i & SPHParticleFlags::Active)) {
        view.dm_dt[i] = ZERO;
        return;
    }
    const uint32_t meta_i = view.pack_f_flags[i];
    if ((meta_i & 1u) == 0u) {
        view.dm_dt[i] = ZERO;
        return;
    }

    const uint32_t cgrp_i = (meta_i >> 3);
    const RealType xi = view.x[i], yi = view.y[i], zi = view.z[i];
    const RealType dpi = std::cbrt(devMax(static_cast<RealType>(1.0e-24), view.vol0[i]));
    const RealType nbr_i = view.nbr_count[i];
    const bool i_failed = ((fl_i & SPHParticleFlags::Failed) != 0u);
    const bool i_plast_debris = i_failed || (view.eps_p[i] > static_cast<RealType>(0.15));
    const uint32_t coord_cap = i_plast_debris ? 4u : 3u;
    const bool i_under_sing = (i_plast_debris && nbr_i < static_cast<RealType>(6.0)) || (nbr_i < static_cast<RealType>(4.0));
    const RealType R_coord = static_cast<RealType>(1.45) * dpi;
    const RealType R_coord2 = R_coord * R_coord;
    uint32_t same_close_cnt = 0u;
    RealType dp_local = dpi;
    bool has_contact = false;
    bool has_geom = false;

    for (uint8_t lv = 0; lv < 3; ++lv) {
        if (view.level_count[lv] == 0u) continue;
        const RealType csize = SPH3DMath::levelCellSize(lv, view.h_base, view.h_max_cur);
        const RealType inv_c = ONE / csize;
        const RealType R_query = static_cast<RealType>(3.00) * devMax(dpi, dp_max);
        const int32_t c_min_x = static_cast<int32_t>(std::floor((xi - R_query) * inv_c));
        const int32_t c_max_x = static_cast<int32_t>(std::floor((xi + R_query) * inv_c));
        const int32_t c_min_y = static_cast<int32_t>(std::floor((yi - R_query) * inv_c));
        const int32_t c_max_y = static_cast<int32_t>(std::floor((yi + R_query) * inv_c));
        const int32_t c_min_z = static_cast<int32_t>(std::floor((zi - R_query) * inv_c));
        const int32_t c_max_z = static_cast<int32_t>(std::floor((zi + R_query) * inv_c));

        const uint64_t* key_lv = view.cell_key_pool;
        const int32_t* head_lv = view.cell_head_pool;
        const int32_t* end_lv  = view.cell_end_pool;

        for (int32_t cz = c_min_z; cz <= c_max_z; ++cz) {
            for (int32_t cy = c_min_y; cy <= c_max_y; ++cy) {
                for (int32_t cx = c_min_x; cx <= c_max_x; ++cx) {
                    int32_t k_beg = 0, k_end = 0;
                    if (!lookupCellRange3D(key_lv, head_lv, end_lv, view.hash_mask, lv, cx, cy, cz, k_beg, k_end)) continue;
                    for (int32_t k = k_beg; k < k_end; ++k) {
                        const size_t j = static_cast<size_t>(k);
                        if (j == i) continue;
                        const uint32_t meta_j = view.pack_f_flags[j];
                        if ((meta_j & 1u) == 0u) continue;
                        if ((meta_j >> 3) == cgrp_i) {
                            if (same_close_cnt < coord_cap) {
                                const uint8_t fl_j_same = view.flags[j];
                                if (fl_j_same & SPHParticleFlags::Active) {
                                    const RealType dxs = view.x[j] - xi;
                                    const RealType dys = view.y[j] - yi;
                                    const RealType dzs = view.z[j] - zi;
                                    const RealType r2s = dxs * dxs + dys * dys + dzs * dzs;
                                    if (r2s < R_coord2 && r2s > static_cast<RealType>(1.0e-28)) {
                                        same_close_cnt++;
                                    }
                                }
                            }
                            continue;
                        }
                        const uint8_t fl_j = view.flags[j];
                        if (!(fl_j & SPHParticleFlags::Active)) continue;

                        const RealType dx = view.x[j] - xi;
                        const RealType dy = view.y[j] - yi;
                        const RealType dz = view.z[j] - zi;
                        const RealType r2 = dx * dx + dy * dy + dz * dz;
                        const RealType dpj = std::cbrt(devMax(static_cast<RealType>(1.0e-24), view.vol0[j]));
                        const RealType dp_pair = devMax(dpi, dpj);
                        const RealType R_geom = static_cast<RealType>(2.60) * dp_pair;
                        if (r2 < R_geom * R_geom && r2 > static_cast<RealType>(1.0e-28)) {
                            has_geom = true;
                            if (dpj > dp_local) dp_local = dpj;
                            const RealType nbr_j = view.nbr_count[j];
                            const bool j_failed = ((fl_j & SPHParticleFlags::Failed) != 0u);
                            const bool j_plast_debris = j_failed || (view.eps_p[j] > static_cast<RealType>(0.15));
                            const bool j_under_sing = (j_plast_debris && nbr_j < static_cast<RealType>(6.0))
                                                   || (nbr_j < static_cast<RealType>(4.0));
                            const bool pair_undercoord = (i_under_sing || j_under_sing);
                            const bool pair_any_debris = (i_plast_debris || j_plast_debris);
                            const RealType R_touch = (pair_undercoord ? static_cast<RealType>(1.42) : static_cast<RealType>(1.28)) * dp_pair;
                            if (r2 < R_touch * R_touch) {
                                const RealType dvx = view.vx[i] - view.vx[j];
                                const RealType dvy = view.vy[i] - view.vy[j];
                                const RealType dvz = view.vz[i] - view.vz[j];
                                const RealType vr_r = dvx * dx + dvy * dy + dvz * dz;
                                if (vr_r > ZERO) {
                                    const RealType close_fac = pair_undercoord
                                        ? static_cast<RealType>(1.25)
                                        : (pair_any_debris ? static_cast<RealType>(1.18) : static_cast<RealType>(0.96));
                                    const RealType R_close = close_fac * dp_pair;
                                    const RealType dv2 = dvx * dvx + dvy * dvy + dvz * dvz;
                                    const RealType cone_c2 = pair_undercoord ? static_cast<RealType>(1.0e-4) : static_cast<RealType>(0.04);
                                    if (r2 < R_close * R_close || (vr_r * vr_r > cone_c2 * dv2 * r2)) {
                                        has_contact = true;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    const uint32_t deficit = (same_close_cnt < coord_cap) ? (coord_cap - same_close_cnt) : 0u;
    if (has_contact) {
        const uint32_t lv_c = SPH3DMath::bardenLevelForSpacing(dp_local, dp_base);
        const uint32_t code = (lv_c + 1u) + (deficit << 3u);
        view.dm_dt[i] = static_cast<RealType>(code);
        atomicAdd(iface_cnt_out, 1u);
    } else if (has_geom) {
        const uint32_t lv_c = SPH3DMath::bardenLevelForSpacing(dp_local, dp_base);
        const uint32_t code = (lv_c + 1u) + (deficit << 3u);
        view.dm_dt[i] = -static_cast<RealType>(code);
    } else {
        view.dm_dt[i] = ZERO;
    }
}

template <typename RealType>
__global__ void scatterBardenhagenP2GKernel(
    SPHDeviceView3D<RealType> view,
    RealType dp_base,
    uint64_t* bng_keys,
    RealType* bng_data,
    uint64_t* bnt_keys,
    int32_t* bnt_slots,
    uint32_t barden_mask
) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= view.count) return;

    const RealType ZERO   = static_cast<RealType>(0.0);
    const RealType HALF   = static_cast<RealType>(0.5);
    const RealType Q_075  = static_cast<RealType>(0.75);
    const RealType ONE    = static_cast<RealType>(1.0);
    const RealType DX_FAC = ONE;
    const RealType TWO    = static_cast<RealType>(2.0);
    const RealType tag    = view.dm_dt[i];
    const RealType abs_tag = (tag >= ZERO) ? tag : -tag;
    if (abs_tag < HALF) return;
    const bool is_active_p = (tag > ZERO);

    const uint32_t raw_code = static_cast<uint32_t>(static_cast<int>(abs_tag + static_cast<RealType>(0.1)));
    const uint32_t lv_c = (raw_code - 1u) & 7u;
    const uint32_t deficit = (raw_code - 1u) >> 3u;
    const RealType dx_g = (DX_FAC * dp_base) * static_cast<RealType>(1u << lv_c);
    const RealType inv_dx = ONE / dx_g;
    const RealType inv_Vcell = inv_dx * inv_dx * inv_dx;

    const RealType fx = (view.x[i] - view.wall_pos[0]) * inv_dx;
    const RealType fy = (view.y[i] - view.wall_pos[2]) * inv_dx;
    const RealType fz = (view.z[i] - view.wall_pos[4]) * inv_dx;
    const int32_t ixc = static_cast<int32_t>(std::floor(fx + HALF));
    const int32_t iyc = static_cast<int32_t>(std::floor(fy + HALF));
    const int32_t izc = static_cast<int32_t>(std::floor(fz + HALF));
    const RealType dx_loc = fx - static_cast<RealType>(ixc);
    const RealType dy_loc = fy - static_cast<RealType>(iyc);
    const RealType dz_loc = fz - static_cast<RealType>(izc);

    const RealType wx_arr[3] = {
        HALF * (HALF - dx_loc) * (HALF - dx_loc),
        Q_075 - dx_loc * dx_loc,
        HALF * (HALF + dx_loc) * (HALF + dx_loc)
    };
    const RealType wy_arr[3] = {
        HALF * (HALF - dy_loc) * (HALF - dy_loc),
        Q_075 - dy_loc * dy_loc,
        HALF * (HALF + dy_loc) * (HALF + dy_loc)
    };
    const RealType wz_arr[3] = {
        HALF * (HALF - dz_loc) * (HALF - dz_loc),
        Q_075 - dz_loc * dz_loc,
        HALF * (HALF + dz_loc) * (HALF + dz_loc)
    };
    const RealType dwx_arr[3] = {
        -(HALF - dx_loc) * inv_dx,
        -TWO * dx_loc * inv_dx,
         (HALF + dx_loc) * inv_dx
    };
    const RealType dwy_arr[3] = {
        -(HALF - dy_loc) * inv_dx,
        -TWO * dy_loc * inv_dx,
         (HALF + dy_loc) * inv_dx
    };
    const RealType dwz_arr[3] = {
        -(HALF - dz_loc) * inv_dx,
        -TWO * dz_loc * inv_dx,
         (HALF + dz_loc) * inv_dx
    };

    const uint8_t fl_i = view.flags[i];
    const bool i_immov = ((fl_i & SPHParticleFlags::IsFixed) != 0u) || ((fl_i & SPHParticleFlags::IsRigid) != 0u);
    const RealType m_c = devMax(static_cast<RealType>(1.0e-24), view.mass[i]) *
                         (i_immov ? static_cast<RealType>(1.0e4) : ONE);
    const RealType V_p = devMax(static_cast<RealType>(1.0e-24), view.vol0[i]);
    const RealType vfrac_p = V_p * inv_Vcell;
    const RealType scale_occ = (deficit > 0u)
        ? (ONE + static_cast<RealType>(0.90) * static_cast<RealType>(deficit))
        : ONE;
    const RealType vfrac_occ = vfrac_p * scale_occ;
    const RealType vxi = view.vx[i], vyi = view.vy[i], vzi = view.vz[i];
    const bool use_rpic_spin = ((fl_i & SPHParticleFlags::Failed) == 0u)
                            && !(deficit > 0u && view.eps_p[i] > static_cast<RealType>(0.15));
    RealType w01 = ZERO, w02 = ZERO, w12 = ZERO;
    if (use_rpic_spin && view.pack_muscl != nullptr) {
        const SPHVec4<RealType> pm1 = view.pack_muscl[i * 4ULL + 1ULL];
        const SPHVec4<RealType> pm2 = view.pack_muscl[i * 4ULL + 2ULL];
        const SPHVec4<RealType> pm3 = view.pack_muscl[i * 4ULL + 3ULL];
        w01 = HALF * (pm1.w - pm2.y);
        w02 = HALF * (pm2.x - pm3.x);
        w12 = HALF * (pm2.w - pm3.y);
    }
    const uint32_t grp_id = static_cast<uint32_t>(view.contact_group[i]) % 1022u;

    for (int kz = 0; kz < 3; ++kz) {
        const RealType wz  = wz_arr[kz];
        const RealType dwz = dwz_arr[kz];
        const RealType rz  = (static_cast<RealType>(kz - 1) - dz_loc) * dx_g;
        for (int ky = 0; ky < 3; ++ky) {
            const RealType wy  = wy_arr[ky];
            const RealType dwy = dwy_arr[ky];
            const RealType ry  = (static_cast<RealType>(ky - 1) - dy_loc) * dx_g;
            for (int kx = 0; kx < 3; ++kx) {
                const RealType wx  = wx_arr[kx];
                const RealType dwx = dwx_arr[kx];
                const RealType w   = wx * wy * wz;
                const RealType vgx = V_p * (dwx * wy * wz);
                const RealType vgy = V_p * (wx * dwy * wz);
                const RealType vgz = V_p * (wx * wy * dwz);

                const uint64_t ng_key = SPH3DMath::bardenNodeKey(lv_c, ixc + kx - 1, iyc + ky - 1, izc + kz - 1, grp_id);
                bool is_new_ng = false;
                const int32_t s_ng = bardenDeviceFindOrInsert(bng_keys, barden_mask, ng_key, is_new_ng);
                if (s_ng < 0) continue;

                if (is_new_ng) {
                    const uint64_t nt_key = ng_key | static_cast<uint64_t>(SPH3DMath::kBardenTotalGrp);
                    bool dummy_new = false;
                    const int32_t s_nt = bardenDeviceFindOrInsert(bnt_keys, barden_mask, nt_key, dummy_new);
                    if (s_nt >= 0) {
                        int32_t* sl = &bnt_slots[static_cast<size_t>(s_nt) * 6ULL];
                        for (int c = 0; c < 6; ++c) {
                            if (atomicCAS(&sl[c], -1, s_ng) == -1) break;
                        }
                    }
                }

                RealType* d = &bng_data[static_cast<size_t>(s_ng) * 8ULL];
                if (is_active_p) {
                    const RealType rx = (static_cast<RealType>(kx - 1) - dx_loc) * dx_g;
                    const RealType wm = w * m_c;
                    devAtomicAddReal(&d[0], wm);
                    devAtomicAddReal(&d[1], wm * (vxi + (w01 * ry + w02 * rz)));
                    devAtomicAddReal(&d[2], wm * (vyi + (-w01 * rx + w12 * rz)));
                    devAtomicAddReal(&d[3], wm * (vzi + (-w02 * rx - w12 * ry)));
                }
                devAtomicAddReal(&d[4], vgx);
                devAtomicAddReal(&d[5], vgy);
                devAtomicAddReal(&d[6], vgz);
                devAtomicAddReal(&d[7], vfrac_occ * w);
            }
        }
    }
}

template <typename RealType>
__global__ void solveBardenhagenNodesKernel(
    const uint64_t* bng_keys,
    RealType* bng_data,
    const uint64_t* bnt_keys,
    const int32_t* bnt_slots,
    uint32_t barden_cap,
    uint32_t barden_mask,
    [[maybe_unused]] RealType dp_base,
    RealType stiff_fac,
    RealType mu_f,
    bool enable_fric_heat
) {
    const uint32_t s_nt = blockIdx.x * blockDim.x + threadIdx.x;
    if (s_nt >= barden_cap) return;
    const uint64_t nt_key = bnt_keys[s_nt];
    if (nt_key == SPH3DMath::kBardenEmptyKey) return;

    const RealType ZERO = static_cast<RealType>(0.0);
    const RealType ONE  = static_cast<RealType>(1.0);
    const RealType TWO  = static_cast<RealType>(2.0);

    const int32_t* raw_sl = &bnt_slots[static_cast<size_t>(s_nt) * 6ULL];
    int32_t sl[6];
    int K = 0;
    for (int c = 0; c < 6; ++c) {
        if (raw_sl[c] >= 0) {
            const RealType mk = bng_data[static_cast<size_t>(raw_sl[c]) * 8ULL];
            if (mk > static_cast<RealType>(1.0e-24)) sl[K++] = raw_sl[c];
        }
    }
    if (K <= 1) return; // < 2 active contact groups -> leave dg[0] >= 0 (unsolved sentinel -> dv = 0 in G2P)

    // Sort slot indices by bng_keys for 100% deterministic CPU/GPU floating-point parity
    for (int a = 1; a < K; ++a) {
        const int32_t cur_s = sl[a];
        const uint64_t cur_k = bng_keys[cur_s];
        int b = a - 1;
        while (b >= 0 && bng_keys[sl[b]] > cur_k) {
            sl[b + 1] = sl[b];
            --b;
        }
        sl[b + 1] = cur_s;
    }

    uint32_t lv_n = 0u, dummy_g = 0u;
    int32_t ix_n = 0, iy_n = 0, iz_n = 0;
    SPH3DMath::bardenUnpackKey(nt_key, lv_n, ix_n, iy_n, iz_n, dummy_g);

    RealType m_loc[6], vth_loc[6], vx_loc[6], vy_loc[6], vz_loc[6];
    RealType gx_loc[6], gy_loc[6], gz_loc[6];
    RealType dvx_loc[6], dvy_loc[6], dvz_loc[6], de_loc[6];
    for (int k = 0; k < K; ++k) {
        const RealType* dg = &bng_data[static_cast<size_t>(sl[k]) * 8ULL];
        m_loc[k]   = dg[0];
        vth_loc[k] = dg[7];
        const RealType inv_m = ONE / dg[0];
        vx_loc[k] = dg[1] * inv_m;
        vy_loc[k] = dg[2] * inv_m;
        vz_loc[k] = dg[3] * inv_m;

        const uint32_t grp_k = static_cast<uint32_t>(bng_keys[sl[k]] & 0x3FFULL);
        const RealType g0x = dg[4], g0y = dg[5], g0z = dg[6];
        const RealType g0_n2 = g0x * g0x + g0y * g0y + g0z * g0z;
        RealType sx = ZERO, sy = ZERO, sz = ZERO;
        for (int dz = -1; dz <= 1; ++dz) {
            const RealType wz = (dz == 0) ? TWO : ONE;
            for (int dy = -1; dy <= 1; ++dy) {
                const RealType wyz = wz * ((dy == 0) ? TWO : ONE);
                for (int dx = -1; dx <= 1; ++dx) {
                    const RealType wb = wyz * ((dx == 0) ? TWO : ONE);
                    if (dx == 0 && dy == 0 && dz == 0) {
                        sx += wb * g0x;
                        sy += wb * g0y;
                        sz += wb * g0z;
                    } else {
                        const uint64_t nb_key = SPH3DMath::bardenNodeKey(lv_n, ix_n + dx, iy_n + dy, iz_n + dz, grp_k);
                        const int32_t s_nb = bardenDeviceLookup(bng_keys, barden_mask, nb_key);
                        if (s_nb >= 0) {
                            const RealType* dnb = &bng_data[static_cast<size_t>(s_nb) * 8ULL];
                            const RealType gnx = dnb[4], gny = dnb[5], gnz = dnb[6];
                            if (g0_n2 > static_cast<RealType>(1.0e-36)) {
                                const RealType gn_n2 = gnx * gnx + gny * gny + gnz * gnz;
                                const RealType dot = g0x * gnx + g0y * gny + g0z * gnz;
                                if (dot > ZERO && gn_n2 > static_cast<RealType>(1.0e-36)) {
                                    const RealType w_bi = wb * ((dot * dot) / (g0_n2 * gn_n2));
                                    sx += w_bi * gnx;
                                    sy += w_bi * gny;
                                    sz += w_bi * gnz;
                                }
                            } else {
                                sx += wb * gnx;
                                sy += wb * gny;
                                sz += wb * gnz;
                            }
                        }
                    }
                }
            }
        }
        gx_loc[k] = sx;
        gy_loc[k] = sy;
        gz_loc[k] = sz;
    }

    for (int k = 0; k < K; ++k) { dvx_loc[k] = dvy_loc[k] = dvz_loc[k] = de_loc[k] = ZERO; }
    {
        RealType deg_w[6]; int deg[6];
        for (int k = 0; k < K; ++k) { deg_w[k] = ZERO; deg[k] = 0; }
        for (int a = 0; a < K; ++a) {
            for (int b = a + 1; b < K; ++b) {
                const RealType vth_min = devMin(vth_loc[a], vth_loc[b]);
                const RealType vth_sum = vth_loc[a] + vth_loc[b];
                if (vth_min <= static_cast<RealType>(0.035) || vth_sum <= static_cast<RealType>(0.52)) continue;
                const RealType nx = gx_loc[a] - gx_loc[b], ny = gy_loc[a] - gy_loc[b], nz = gz_loc[a] - gz_loc[b];
                if (nx * nx + ny * ny + nz * nz <= static_cast<RealType>(1.0e-36)) continue;
                const RealType vn_raw = (vx_loc[a] - vx_loc[b]) * nx + (vy_loc[a] - vy_loc[b]) * ny + (vz_loc[a] - vz_loc[b]) * nz;
                if (vn_raw > ZERO) {
                    const RealType inv_mab = ONE / (m_loc[a] + m_loc[b]);
                    deg[a]++; deg[b]++;
                    deg_w[a] += (TWO * m_loc[b]) * inv_mab;
                    deg_w[b] += (TWO * m_loc[a]) * inv_mab;
                }
            }
        }
        for (int a = 0; a < K; ++a) {
            if (deg[a] == 0) continue;
            for (int b = a + 1; b < K; ++b) {
                if (deg[b] == 0) continue;
                const RealType vth_min = devMin(vth_loc[a], vth_loc[b]);
                const RealType vth_sum = vth_loc[a] + vth_loc[b];
                if (vth_min <= static_cast<RealType>(0.035) || vth_sum <= static_cast<RealType>(0.52)) continue;
                const RealType phi_ov = (vth_sum >= static_cast<RealType>(0.72)) ? ONE : ((vth_sum - static_cast<RealType>(0.52)) / static_cast<RealType>(0.20));
                RealType nx = gx_loc[a] - gx_loc[b], ny = gy_loc[a] - gy_loc[b], nz = gz_loc[a] - gz_loc[b];
                const RealType n2 = nx * nx + ny * ny + nz * nz;
                if (n2 <= static_cast<RealType>(1.0e-36)) continue;
                const RealType inv_n = ONE / std::sqrt(n2);
                nx *= inv_n; ny *= inv_n; nz *= inv_n;
                const RealType rvx = vx_loc[a] - vx_loc[b], rvy = vy_loc[a] - vy_loc[b], rvz = vz_loc[a] - vz_loc[b];
                const RealType vn = rvx * nx + rvy * ny + rvz * nz;
                if (vn <= ZERO) continue;
                const RealType eff_da = (deg[a] <= 1) ? ONE : devClamp(deg_w[a], ONE, static_cast<RealType>(deg[a]));
                const RealType eff_db = (deg[b] <= 1) ? ONE : devClamp(deg_w[b], ONE, static_cast<RealType>(deg[b]));
                const RealType w_pair = phi_ov / devMax(eff_da, eff_db);
                const RealType m_eff = (m_loc[a] * m_loc[b]) / (m_loc[a] + m_loc[b]);
                const RealType inv_ma = ONE / m_loc[a], inv_mb = ONE / m_loc[b];
                const RealType Jn = (w_pair * stiff_fac) * m_eff * vn;
                dvx_loc[a] -= (Jn * inv_ma) * nx; dvy_loc[a] -= (Jn * inv_ma) * ny; dvz_loc[a] -= (Jn * inv_ma) * nz;
                dvx_loc[b] += (Jn * inv_mb) * nx; dvy_loc[b] += (Jn * inv_mb) * ny; dvz_loc[b] += (Jn * inv_mb) * nz;
                if (mu_f > ZERO) {
                    const RealType vtx = rvx - vn * nx, vty = rvy - vn * ny, vtz = rvz - vn * nz;
                    const RealType vt = std::sqrt(vtx * vtx + vty * vty + vtz * vtz);
                    if (vt > static_cast<RealType>(1.0e-9)) {
                        const RealType Jt = devMin(w_pair * m_eff * vt, mu_f * Jn);
                        const RealType inv_vt = ONE / vt;
                        const RealType jta = (Jt * inv_ma) * inv_vt, jtb = (Jt * inv_mb) * inv_vt;
                        dvx_loc[a] -= jta * vtx; dvy_loc[a] -= jta * vty; dvz_loc[a] -= jta * vtz;
                        dvx_loc[b] += jtb * vtx; dvy_loc[b] += jtb * vty; dvz_loc[b] += jtb * vtz;
                        if (enable_fric_heat) {
                            const RealType q_f = static_cast<RealType>(0.5) * Jt * vt;
                            de_loc[a] += q_f * inv_ma; de_loc[b] += q_f * inv_mb;
                        }
                    }
                }
            }
        }
    }

    for (int k = 0; k < K; ++k) {
        RealType* dg = &bng_data[static_cast<size_t>(sl[k]) * 8ULL];
        dg[0] = -(ONE + de_loc[k]); // Negative solved sentinel + frictional heating (dg[4..7] 100% immutable!)
        dg[1] = dvx_loc[k];
        dg[2] = dvy_loc[k];
        dg[3] = dvz_loc[k];
    }
}

template <typename RealType>
__global__ void gatherBardenhagenG2PKernel(
    SPHDeviceView3D<RealType> view,
    RealType dt,
    RealType dp_base,
    const uint64_t* bng_keys,
    const RealType* bng_data,
    uint32_t barden_mask
) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= view.count) return;

    const RealType ZERO   = static_cast<RealType>(0.0);
    const RealType HALF   = static_cast<RealType>(0.5);
    const RealType Q_075  = static_cast<RealType>(0.75);
    const RealType ONE    = static_cast<RealType>(1.0);
    const RealType DX_FAC = ONE;

    const RealType tag = view.dm_dt[i];
    if (tag < HALF) return;
    const uint8_t fl = view.flags[i];
    if (!(fl & SPHParticleFlags::Active) || (fl & SPHParticleFlags::IsFixed) || (fl & SPHParticleFlags::IsRigid)) return;

    const uint32_t raw_code = static_cast<uint32_t>(static_cast<int>(tag + static_cast<RealType>(0.1)));
    const uint32_t lv_c = (raw_code - 1u) & 7u;
    const RealType dx_g = (DX_FAC * dp_base) * static_cast<RealType>(1u << lv_c);
    const RealType inv_dx = ONE / dx_g;

    const RealType fx = (view.x[i] - view.wall_pos[0]) * inv_dx;
    const RealType fy = (view.y[i] - view.wall_pos[2]) * inv_dx;
    const RealType fz = (view.z[i] - view.wall_pos[4]) * inv_dx;
    const int32_t ixc = static_cast<int32_t>(std::floor(fx + HALF));
    const int32_t iyc = static_cast<int32_t>(std::floor(fy + HALF));
    const int32_t izc = static_cast<int32_t>(std::floor(fz + HALF));
    const RealType dx_loc = fx - static_cast<RealType>(ixc);
    const RealType dy_loc = fy - static_cast<RealType>(iyc);
    const RealType dz_loc = fz - static_cast<RealType>(izc);

    const RealType wx_arr[3] = {
        HALF * (HALF - dx_loc) * (HALF - dx_loc),
        Q_075 - dx_loc * dx_loc,
        HALF * (HALF + dx_loc) * (HALF + dx_loc)
    };
    const RealType wy_arr[3] = {
        HALF * (HALF - dy_loc) * (HALF - dy_loc),
        Q_075 - dy_loc * dy_loc,
        HALF * (HALF + dy_loc) * (HALF + dy_loc)
    };
    const RealType wz_arr[3] = {
        HALF * (HALF - dz_loc) * (HALF - dz_loc),
        Q_075 - dz_loc * dz_loc,
        HALF * (HALF + dz_loc) * (HALF + dz_loc)
    };
    const uint32_t grp_id = static_cast<uint32_t>(view.contact_group[i]) % 1022u;

    RealType dvx = ZERO, dvy = ZERO, dvz = ZERO, de = ZERO;
    RealType w_s = ZERO, rx_s = ZERO, ry_s = ZERO, rz_s = ZERO, dot_vr = ZERO;
    int n_s = 0;
    for (int kz = 0; kz < 3; ++kz) {
        const RealType wz = wz_arr[kz];
        const RealType rz = static_cast<RealType>(kz - 1) - dz_loc;
        for (int ky = 0; ky < 3; ++ky) {
            const RealType wy = wy_arr[ky];
            const RealType ry = static_cast<RealType>(ky - 1) - dy_loc;
            for (int kx = 0; kx < 3; ++kx) {
                const RealType w = wx_arr[kx] * wy * wz;
                const uint64_t ng_key = SPH3DMath::bardenNodeKey(lv_c, ixc + kx - 1, iyc + ky - 1, izc + kz - 1, grp_id);
                const int32_t s_ng = bardenDeviceLookup(bng_keys, barden_mask, ng_key);
                if (s_ng >= 0) {
                    const RealType* dg = &bng_data[static_cast<size_t>(s_ng) * 8ULL];
                    if (dg[0] < ZERO) {
                        const RealType rx = static_cast<RealType>(kx - 1) - dx_loc;
                        dvx += w * dg[1];
                        dvy += w * dg[2];
                        dvz += w * dg[3];
                        de  += w * ((-dg[0]) - ONE);
                        w_s += w;
                        rx_s += w * rx;
                        ry_s += w * ry;
                        rz_s += w * rz;
                        dot_vr += w * (dg[1] * rx + dg[2] * ry + dg[3] * rz);
                        n_s++;
                    }
                }
            }
        }
    }
    if (dt > ZERO && n_s >= 2 && w_s > static_cast<RealType>(0.05) && view.nbr_count[i] < static_cast<RealType>(10.0)) {
        const RealType cov_vr = dot_vr - (dvx * rx_s + dvy * ry_s + dvz * rz_s) / w_s;
        const RealType div_dt = (cov_vr * inv_dx) * dt;
        if (div_dt < static_cast<RealType>(-1.0e-5)) {
            const RealType eps_v = devMax(static_cast<RealType>(-0.18), div_dt);
            const RealType v_min = static_cast<RealType>(0.20) * view.vol0[i];
            const RealType vol_cur = view.vol[i];
            const RealType vol_n = devMax(v_min, vol_cur * std::exp(eps_v));
            const RealType d_eps = (vol_cur - vol_n) / devMax(static_cast<RealType>(1.0e-24), vol_cur);
            view.vol[i] = vol_n;
            const RealType rho_n = devMax(static_cast<RealType>(1.0e-7), view.mass[i] / vol_n);
            view.rho[i] = rho_n;
            const RealType p_cur = view.p[i];
            if (p_cur > ZERO && d_eps > ZERO) {
                de += (p_cur / rho_n) * d_eps;
            }
        }
    }

    const RealType vx_new = view.vx[i] + dvx;
    const RealType vy_new = view.vy[i] + dvy;
    const RealType vz_new = view.vz[i] + dvz;
    view.vx[i] = vx_new;
    view.vy[i] = vy_new;
    view.vz[i] = vz_new;
    if (view.pack_p1_vel_vol != nullptr) {
        SPHVec4<RealType> vv = view.pack_p1_vel_vol[i];
        vv.x = vx_new;
        vv.y = vy_new;
        vv.z = vz_new;
        vv.w = view.vol[i];
        view.pack_p1_vel_vol[i] = vv;
    }
    const SPHALEMode eff_ale = (view.ale_mode[i] != static_cast<int8_t>(SPHALEMode::Inherit))
                             ? static_cast<SPHALEMode>(view.ale_mode[i]) : view.cfg.ale_mode;
    if (eff_ale != SPHALEMode::Eulerian) {
        view.v0x[i] += dvx;
        view.v0y[i] += dvy;
        view.v0z[i] += dvz;
    }
    if (dt > ZERO) {
        view.x[i] += dvx * dt;
        view.y[i] += dvy * dt;
        view.z[i] += dvz * dt;
    }
    if (de > ZERO) {
        view.e[i] += de;
    }
}

// ============================================================================
// Delayed Detonator Velocity Tracking & Trigger Kernels + Gas Splitting Kernel
// ============================================================================

template <typename RealType>
__global__ void samplePointVelocityDeviceKernel(
    SPHDeviceView3D<RealType> view, RealType px, RealType py, RealType pz, RealType* __restrict__ out_vel4
) {
    // Single-thread or single-warp spatial hash query around (px, py, pz)
    if (threadIdx.x != 0 || blockIdx.x != 0) return;

    const RealType TWO = static_cast<RealType>(2.0);
    const RealType ONE = static_cast<RealType>(1.0);
    double w_sum = 0.0, vx_s = 0.0, vy_s = 0.0, vz_s = 0.0;

    for (uint8_t lv = 0; lv < 3; ++lv) {
        if (view.level_count[lv] == 0u) continue;
        const RealType csize = SPH3DMath::levelCellSize(lv, view.h_base, view.h_max_cur);
        const RealType inv_c = ONE / csize;
        const RealType R_q = TWO * view.level_h_max[lv];
        const int32_t x0 = static_cast<int32_t>(std::floor((px - R_q) * inv_c));
        const int32_t x1 = static_cast<int32_t>(std::floor((px + R_q) * inv_c));
        const int32_t y0 = static_cast<int32_t>(std::floor((py - R_q) * inv_c));
        const int32_t y1 = static_cast<int32_t>(std::floor((py + R_q) * inv_c));
        const int32_t z0 = static_cast<int32_t>(std::floor((pz - R_q) * inv_c));
        const int32_t z1 = static_cast<int32_t>(std::floor((pz + R_q) * inv_c));
        const size_t base_off = 0ULL;
        const uint64_t* key_lv = view.cell_key_pool  + base_off;
        const int32_t* head_lv = view.cell_head_pool + base_off;
        const int32_t* end_lv  = view.cell_end_pool  + base_off;

        for (int32_t cz = z0; cz <= z1; ++cz) {
            for (int32_t cy = y0; cy <= y1; ++cy) {
                for (int32_t cx = x0; cx <= x1; ++cx) {
                    int32_t k_beg = 0, k_end = 0;
                    if (!lookupCellRange3D(key_lv, head_lv, end_lv, view.hash_mask, lv, cx, cy, cz, k_beg, k_end)) continue;
                    for (int32_t k = k_beg; k < k_end; ++k) {
                        const RealType dx = px - view.sorted_xyzh[k * 4 + 0];
                        const RealType dy = py - view.sorted_xyzh[k * 4 + 1];
                        const RealType dz = pz - view.sorted_xyzh[k * 4 + 2];
                        const RealType hj = view.sorted_xyzh[k * 4 + 3];
                        const RealType r2 = dx * dx + dy * dy + dz * dz;
                        if (r2 >= (TWO * hj) * (TWO * hj)) continue;
                        const int32_t j = k;
                        const RealType r = std::sqrt(r2);
                        RealType Wj, dWdr, inv_r, dWdh;
                        SPH3DMath::evalKernel3D(r, hj, view.cfg.kernel_type, Wj, dWdr, inv_r, dWdh);
                        const double vw = static_cast<double>(view.vol[j] * Wj);
                        if (vw <= 0.0) continue;
                        w_sum += vw;
                        vx_s  += vw * static_cast<double>(view.vx[j]);
                        vy_s  += vw * static_cast<double>(view.vy[j]);
                        vz_s  += vw * static_cast<double>(view.vz[j]);
                    }
                }
            }
        }
    }

    if (w_sum > 1.0e-12) {
        const double inv_w = 1.0 / w_sum;
        out_vel4[0] = static_cast<RealType>(vx_s * inv_w);
        out_vel4[1] = static_cast<RealType>(vy_s * inv_w);
        out_vel4[2] = static_cast<RealType>(vz_s * inv_w);
        out_vel4[3] = static_cast<RealType>(1.0);
    } else {
        out_vel4[0] = static_cast<RealType>(0.0);
        out_vel4[1] = static_cast<RealType>(0.0);
        out_vel4[2] = static_cast<RealType>(0.0);
        out_vel4[3] = static_cast<RealType>(0.0);
    }
}

template <typename RealType>
__global__ void triggerDetonatorKernel(
    SPHDeviceView3D<RealType> view, MPMDetonator3D det, RealType sim_time
) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= view.count) return;
    if (!(view.flags[i] & SPHParticleFlags::Active)) return;

    const int oid = view.object_id[i];
    if (det.target_object_id >= 0 && oid != det.target_object_id) return;
    if (oid < 0 || oid >= view.num_materials) return;

    const MaterialTable3D& mat = view.materials[oid];
    if (!isEnergeticModel(mat.material_model)) return;

    const RealType dx = view.x[i] - static_cast<RealType>(det.x);
    const RealType dy = view.y[i] - static_cast<RealType>(det.y);
    const RealType dz = view.z[i] - static_cast<RealType>(det.z);
    const RealType dist = std::sqrt(dx * dx + dy * dy + dz * dz);

    if (mat.material_model == MPMMaterialModel::JWLProgrammedBurn) {
        const RealType eff_d = devMax(static_cast<RealType>(0.0), dist - static_cast<RealType>(det.radius));
        const RealType d_cj  = static_cast<RealType>(mat.det_vel > 100.0f ? mat.det_vel : 6930.0f);
        view.t_arrival[i] = devMin(view.t_arrival[i], sim_time + eff_d / d_cj);
    } else {
        // CREST / Lee-Tarver: energy-consistent fully-reacted trigger core (identical to CPU path and MPM)
        const RealType trig_r = devMax(static_cast<RealType>(det.radius),
                                       static_cast<RealType>(2.5) * cbrt(view.vol0[i]));
        if (dist <= trig_r) {
            SPH3DMath::igniteReactiveParticle3D<RealType>(mat, view.lambda[i], view.e[i], view.s_shock[i]);
        }
    }
}

template <typename RealType>
__global__ void gasParticleSplittingKernel(
    SPHDeviceView3D<RealType> view,
    size_t n_cur,
    RealType ratio_thresh,
    uint8_t max_gen,
    uint32_t* __restrict__ split_counter // [0] = cursor, [1] = added_count
) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n_cur || max_gen == 0u) return;

    const uint8_t fl = view.flags[i];
    if (!(fl & SPHParticleFlags::Active)) return;

    const uint8_t gen = (fl & SPHParticleFlags::SplitGenMask) >> SPHParticleFlags::SplitGenShift;
    if (gen >= max_gen) return;

    const int oid = (view.object_id[i] >= 0 && view.object_id[i] < view.num_materials) ? view.object_id[i] : 0;
    const MaterialTable3D& mat = view.materials[oid];
    const bool is_gas = (mat.material_model == MPMMaterialModel::IdealGas) ||
                        (isEnergeticModel(mat.material_model) && view.lambda[i] > static_cast<RealType>(0.99));
    const bool is_liquid = (mat.material_model == MPMMaterialModel::TaitWater);
    if (mat.enable_gas_splitting == 0) return;
    if (mat.enable_gas_splitting < 0 && !is_gas) return;
    if (mat.enable_gas_splitting > 0 && !is_gas && !is_liquid) return;

    if (view.h[i] <= ratio_thresh * view.h0[i]) return;
    if (view.nbr_count[i] > 96) return;

    const RealType px = view.x[i], py = view.y[i], pz = view.z[i];
    const RealType hi = view.h[i];
    const int32_t cgrpi = view.contact_group[i];
    const RealType R_q = static_cast<RealType>(1.25) * hi;
    const RealType clear_r2 = R_q * R_q;
    bool near_other_body = false;

    for (uint8_t lv = 0; lv < 3 && !near_other_body; ++lv) {
        if (view.level_count[lv] == 0u) continue;
        const RealType csize = SPH3DMath::levelCellSize(lv, view.h_base, view.h_max_cur);
        const RealType inv_c = static_cast<RealType>(1.0) / csize;
        const int32_t c_min_x = static_cast<int32_t>(std::floor((px - R_q) * inv_c));
        const int32_t c_max_x = static_cast<int32_t>(std::floor((px + R_q) * inv_c));
        const int32_t c_min_y = static_cast<int32_t>(std::floor((py - R_q) * inv_c));
        const int32_t c_max_y = static_cast<int32_t>(std::floor((py + R_q) * inv_c));
        const int32_t c_min_z = static_cast<int32_t>(std::floor((pz - R_q) * inv_c));
        const int32_t c_max_z = static_cast<int32_t>(std::floor((pz + R_q) * inv_c));

        for (int32_t cz = c_min_z; cz <= c_max_z && !near_other_body; ++cz) {
            for (int32_t cy = c_min_y; cy <= c_max_y && !near_other_body; ++cy) {
                for (int32_t cx = c_min_x; cx <= c_max_x && !near_other_body; ++cx) {
                    int32_t k_beg = 0, k_end = 0;
                    if (!lookupCellRange3D(view.cell_key_pool, view.cell_head_pool, view.cell_end_pool,
                                           view.hash_mask, lv, cx, cy, cz, k_beg, k_end)) continue;
                    for (int32_t k = k_beg; k < k_end; ++k) {
                        if (view.contact_group[k] == cgrpi) continue;
                        const SPHVec4<RealType> qj = reinterpret_cast<const SPHVec4<RealType>*>(view.sorted_xyzh)[k];
                        const RealType dx = qj.x - px, dy = qj.y - py, dz = qj.z - pz;
                        if (dx * dx + dy * dy + dz * dz < clear_r2) {
                            near_other_body = true;
                            break;
                        }
                    }
                }
            }
        }
    }
    if (near_other_body) return;

    const uint32_t base_dst = atomicAdd(&split_counter[0], 7u);
    if (static_cast<size_t>(base_dst) + 7ULL >= view.capacity) {
        return; // Pool capacity exhausted; preserve parent particle intact without overflow
    }
    atomicAdd(&split_counter[1], 7u);

    const RealType ZERO    = static_cast<RealType>(0.0);
    const RealType ONE     = static_cast<RealType>(1.0);
    const RealType sub_m   = view.mass[i] * static_cast<RealType>(0.125);
    const RealType sub_vol = view.vol[i]  * static_cast<RealType>(0.125);
    const RealType sub_v0  = view.vol0[i] * static_cast<RealType>(0.125);
    const RealType sub_h   = hi           * static_cast<RealType>(0.5);
    const RealType off     = static_cast<RealType>(0.25) * std::cbrt(view.vol[i]);

    const RealType vxi = view.vx[i], vyi = view.vy[i], vzi = view.vz[i];
    const RealType v0xi = view.v0x[i], v0yi = view.v0y[i], v0zi = view.v0z[i];
    const RealType rhoi = view.rho[i], pi = view.p[i], ei = view.e[i];
    const RealType ci = view.c_sound[i], omi = view.omega_h[i];
    const RealType tempi = view.temperature[i], lami = view.lambda[i], tarri = view.t_arrival[i];
    const int32_t oidi = view.object_id[i];
    const int8_t alei = view.ale_mode[i];
    const RealType dv_cap = static_cast<RealType>(0.25) * (std::sqrt(vxi * vxi + vyi * vyi + vzi * vzi) + ci);
    RealType L[9];
    if (view.L_vel != nullptr) {
        #pragma unroll
        for (int k = 0; k < 9; ++k) L[k] = view.L_vel[i * 9 + k];
    } else if (view.pack_muscl != nullptr) {
        const SPHVec4<RealType> m1 = view.pack_muscl[i * 4 + 1];
        const SPHVec4<RealType> m2 = view.pack_muscl[i * 4 + 2];
        const SPHVec4<RealType> m3 = view.pack_muscl[i * 4 + 3];
        L[0] = m1.z; L[1] = m1.w;
        L[2] = m2.x; L[3] = m2.y; L[4] = m2.z; L[5] = m2.w;
        L[6] = m3.x; L[7] = m3.y; L[8] = m3.z;
    } else {
        #pragma unroll
        for (int k = 0; k < 9; ++k) L[k] = ZERO;
    }
    const uint8_t new_flags = static_cast<uint8_t>(
        (fl & ~SPHParticleFlags::SplitGenMask) | SPHParticleFlags::SplitChild | (((gen + 1u) & 3u) << SPHParticleFlags::SplitGenShift)
    );

    for (int oct = 0; oct < 8; ++oct) {
        const size_t dst = (oct == 0) ? i : (static_cast<size_t>(base_dst) + static_cast<size_t>(oct - 1));
        const RealType sx = (oct & 1) ? off : -off;
        const RealType sy = (oct & 2) ? off : -off;
        const RealType sz = (oct & 4) ? off : -off;

        RealType dvx = L[0] * sx + L[1] * sy + L[2] * sz;
        RealType dvy = L[3] * sx + L[4] * sy + L[5] * sz;
        RealType dvz = L[6] * sx + L[7] * sy + L[8] * sz;
        const RealType dvm = std::sqrt(dvx * dvx + dvy * dvy + dvz * dvz);
        if (dvm > dv_cap && dvm > static_cast<RealType>(1.0e-12)) {
            const RealType s = dv_cap / dvm;
            dvx *= s; dvy *= s; dvz *= s;
        }

        view.x[dst] = px + sx;
        view.y[dst] = py + sy;
        view.z[dst] = pz + sz;
        view.mass[dst] = sub_m;
        view.vol[dst]  = sub_vol;
        view.vol0[dst] = sub_v0;
        view.h[dst]    = sub_h;
        view.h0[dst]   = sub_h;
        view.vx[dst]   = vxi + dvx;
        view.vy[dst]   = vyi + dvy;
        view.vz[dst]   = vzi + dvz;
        view.ax[dst]   = ZERO;
        view.ay[dst]   = ZERO;
        view.az[dst]   = ZERO;
        view.flags[dst] = new_flags;

        if (oct > 0) {
            view.v0x[dst] = v0xi + dvx; view.v0y[dst] = v0yi + dvy; view.v0z[dst] = v0zi + dvz;
            view.rho[dst] = rhoi; view.p[dst] = pi; view.e[dst] = ei;
            view.dm_dt[dst] = ZERO; view.de_dt[dst] = ZERO;
            view.c_sound[dst] = ci; view.omega_h[dst] = omi;
            view.sxx[dst] = ZERO; view.syy[dst] = ZERO; view.szz[dst] = ZERO;
            view.sxy[dst] = ZERO; view.syz[dst] = ZERO; view.szx[dst] = ZERO;
            view.eps_p[dst] = ZERO; view.damage[dst] = ZERO;
            view.temperature[dst] = tempi;
            view.lambda[dst] = lami; view.t_arrival[dst] = tarri;
            view.s_shock[dst] = ZERO; view.weibull_factor[dst] = ONE;
            view.nbr_count[dst] = view.nbr_count[i];
            if (view.div_v0 != nullptr) view.div_v0[dst] = ZERO;
            if (view.uid != nullptr) view.uid[dst] = static_cast<uint32_t>(dst);
            view.object_id[dst] = oidi;
            view.contact_group[dst] = cgrpi;
            view.ale_mode[dst] = alei;
            view.h_level[dst] = view.h_level[i];
            if (view.F_def != nullptr) {
                for (int k = 0; k < 9; ++k) view.F_def[dst * 9 + k] = (k % 4 == 0) ? ONE : ZERO;
            }
            if (view.X0 != nullptr) {
                view.X0[dst * 3 + 0] = view.x[dst];
                view.X0[dst * 3 + 1] = view.y[dst];
                view.X0[dst * 3 + 2] = view.z[dst];
            }
        }
    }
}

} // anonymous namespace

// ============================================================================
// SPHSolver3DCUDA<RealType> Host Lifecycle & Orchestration Implementation
// ============================================================================

template <typename RealType>
SPHSolver3DCUDA<RealType>::SPHSolver3DCUDA()
    : SPHSolver3D<RealType>() {}

template <typename RealType>
SPHSolver3DCUDA<RealType>::~SPHSolver3DCUDA() {
    freeDeviceMemoryNoThrow();
}

template <typename RealType>
void SPHSolver3DCUDA<RealType>::setMaterialTable(int object_id, const MaterialTable3D& mat) {
    SPHSolver3D<RealType>::setMaterialTable(object_id, mat);
    m_meta_dirty = true;
}

template <typename RealType>
void SPHSolver3DCUDA<RealType>::addRigidBoxObstacle(const SPHRigidBoxObstacle3D& box) {
    SPHSolver3D<RealType>::addRigidBoxObstacle(box);
    m_meta_dirty = true;
}

template <typename RealType>
void SPHSolver3DCUDA<RealType>::clearRigidObstacles() {
    SPHSolver3D<RealType>::clearRigidObstacles();
    m_meta_dirty = true;
}

template <typename RealType>
void SPHSolver3DCUDA<RealType>::freeDeviceMemoryNoThrow() noexcept {
    if (d_arena != nullptr)         { cudaFree(d_arena);         d_arena = nullptr; }
    if (d_rk_arena != nullptr)      { cudaFree(d_rk_arena);      d_rk_arena = nullptr; }
    if (d_barden_arena != nullptr)  { cudaFree(d_barden_arena);  d_barden_arena = nullptr; }
    if (d_materials != nullptr)     { cudaFree(d_materials);     d_materials = nullptr; }
    if (d_rigid_boxes != nullptr)   { cudaFree(d_rigid_boxes);   d_rigid_boxes = nullptr; }
    if (d_telemetry_buf != nullptr) { cudaFree(d_telemetry_buf); d_telemetry_buf = nullptr; m_telemetry_buf_floats = 0; }

    d_x = d_y = d_z = nullptr;
    d_vx = d_vy = d_vz = nullptr;
    d_v0x = d_v0y = d_v0z = nullptr;
    d_ax = d_ay = d_az = nullptr;

    d_mass = d_vol = d_vol0 = d_rho = nullptr;
    d_p = d_e = d_dm_dt = d_de_dt = nullptr;
    d_h = d_h0 = d_c_sound = d_omega_h = nullptr;

    d_sxx = d_syy = d_szz = nullptr;
    d_sxy = d_syz = d_szx = nullptr;

    d_eps_p = d_damage = d_temperature = nullptr;
    d_lambda = d_t_arrival = d_s_shock = d_weibull_factor = nullptr;

    d_B_inv = d_grad_p = d_grad_rho = d_L_vel = d_div_v0 = d_nbr_count = nullptr;
    d_F_def = d_X0 = nullptr;

    d_uid = nullptr;
    d_object_id = d_contact_group = nullptr;
    d_ale_mode = nullptr;
    d_h_level = d_flags = nullptr;

    d_rk_x0 = d_rk_y0 = d_rk_z0 = nullptr;
    d_rk_px0 = d_rk_py0 = d_rk_pz0 = nullptr;
    d_rk_m0 = d_rk_vol0_stage = d_rk_Etot0 = nullptr;

    d_cell_head_pool = d_cell_end_pool = nullptr;
    d_cell_key_pool = nullptr;
    d_sorted_xyzh = nullptr;
    d_pack_p1_vel_vol = d_pack_p1_prho_dmg = nullptr;
    d_pack_f_hydro0 = d_pack_f_hydro1 = d_pack_f_stress0 = d_pack_f_stress1 = nullptr;
    d_pack_muscl = nullptr;
    d_surf_normal = nullptr;
    d_pack_f_flags = nullptr;

    d_morton_keys = d_morton_keys_tmp = nullptr;
    d_sort_perm = d_sort_perm_tmp = nullptr;
    d_radix_hist = nullptr;
    d_scratch_real = d_scratch_F = d_scratch_X0 = nullptr;
    d_scratch_i32 = nullptr;
    d_scratch_i8 = nullptr;
    d_scratch_u8 = nullptr;

    d_red_a = d_red_b = d_red_out = nullptr;
    d_diag_partials = d_diag_out = nullptr;
    d_level_partials = d_level_out = nullptr;
    d_terminated_flag = nullptr;
    d_split_counter = nullptr;

    d_bng_keys = d_bnt_keys = nullptr;
    d_bng_data = nullptr;
    d_bnt_slots = nullptr;
    d_barden_iface_cnt = nullptr;
    m_barden_arena_bytes = 0;
    m_dev_barden_cap = 0u;

    m_device_allocated = false;
    m_device_capacity = 0;
    m_mat_capacity = 0;
    m_box_capacity = 0;
    m_arena_bytes = 0;
    m_rk_arena_bytes = 0;
    m_max_radix_blocks = 0;
}

template <typename RealType>
void SPHSolver3DCUDA<RealType>::ensureBardenhagenDeviceBuffers() {
    if (!this->m_has_multi_solid_groups || this->m_barden_cap == 0u) return;
    if (d_barden_arena != nullptr && m_dev_barden_cap == this->m_barden_cap) return;
    if (d_barden_arena != nullptr) {
        cudaFree(d_barden_arena);
        d_barden_arena = nullptr;
        m_barden_arena_bytes = 0;
    }

    const uint32_t cap = this->m_barden_cap;
    auto layout_barden = [&](uint8_t* base) -> size_t {
        size_t off = 0;
        auto carve = [&](auto*& ptr, size_t elems) {
            off = (off + 255ULL) & ~255ULL;
            if (base != nullptr) ptr = reinterpret_cast<std::remove_reference_t<decltype(ptr)>>(base + off);
            off += elems * sizeof(std::remove_pointer_t<std::remove_reference_t<decltype(ptr)>>);
        };
        carve(d_bng_keys, static_cast<size_t>(cap));
        carve(d_bnt_keys, static_cast<size_t>(cap));
        carve(d_bng_data, static_cast<size_t>(cap) * 8ULL);
        carve(d_bnt_slots, static_cast<size_t>(cap) * 6ULL);
        carve(d_barden_iface_cnt, 1ULL);
        return (off + 255ULL) & ~255ULL;
    };

    const size_t bytes = layout_barden(nullptr);
    SPH_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_barden_arena), bytes));
    m_barden_arena_bytes = bytes;
    m_dev_barden_cap = cap;
    layout_barden(d_barden_arena);
}

template <typename RealType>
void SPHSolver3DCUDA<RealType>::ensureRKDeviceBuffers() {
    if (d_rk_arena != nullptr && d_rk_x0 != nullptr && d_L_vel != nullptr) return;
    const size_t cap = m_device_capacity;
    if (cap == 0) return;

    auto layout_rk = [&](uint8_t* base) -> size_t {
        size_t off = 0;
        auto carve = [&](auto*& ptr, size_t count) {
            using ElemT = std::remove_pointer_t<std::remove_reference_t<decltype(ptr)>>;
            const size_t bytes = std::max<size_t>(1ULL, count * sizeof(ElemT));
            off = (off + 255ULL) & ~255ULL;
            if (base != nullptr) ptr = reinterpret_cast<ElemT*>(base + off);
            off += bytes;
        };
        carve(d_grad_p, cap * 3ULL);
        carve(d_grad_rho, cap * 3ULL);
        carve(d_L_vel, cap * 9ULL);
        carve(d_div_v0, cap);
        carve(d_rk_x0, cap); carve(d_rk_y0, cap); carve(d_rk_z0, cap);
        carve(d_rk_px0, cap); carve(d_rk_py0, cap); carve(d_rk_pz0, cap);
        carve(d_rk_m0, cap); carve(d_rk_vol0_stage, cap); carve(d_rk_Etot0, cap);
        return (off + 255ULL) & ~255ULL;
    };

    const size_t rk_bytes = layout_rk(nullptr);
    SPH_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_rk_arena), rk_bytes));
    m_rk_arena_bytes = rk_bytes;
    layout_rk(d_rk_arena);
}

template <typename RealType>
void SPHSolver3DCUDA<RealType>::ensureHostSpatialHash() {
    if (m_host_hash_built) return;
    const size_t cap = this->m_soa.capacity;
    if (this->m_cell_head[0].size() != this->m_hash_size) {
        for (int lv = 0; lv < 3; ++lv) {
            this->m_cell_head[lv].assign(this->m_hash_size, -1);
        }
    }
    if (this->m_particle_next.size() < cap) {
        this->m_particle_next.assign(cap, -1);
        this->m_cell_ix.assign(cap, 0);
        this->m_cell_iy.assign(cap, 0);
        this->m_cell_iz.assign(cap, 0);
    }
    SPHSolver3D<RealType>::buildSpatialHash3Level();
    m_host_hash_built = true;
}

template <typename RealType>
void SPHSolver3DCUDA<RealType>::allocateDeviceMemory(size_t cap, bool need_F, bool need_TL) {
    freeDeviceMemoryNoThrow();

    int dev_count = 0;
    SPH_CUDA_CHECK(cudaGetDeviceCount(&dev_count));
    if (dev_count <= 0) {
        throw std::runtime_error("[SPHSolver3DCUDA] No CUDA-capable GPU devices detected.");
    }

    try {
        m_max_radix_blocks = static_cast<uint32_t>((cap + 255ULL) / 256ULL);
        if (m_max_radix_blocks == 0u) m_max_radix_blocks = 1u;

        // Single 256B-aligned contiguous CUDA arena eliminates 50+ cudaMalloc buddy-allocator roundups (~60 MiB saved at 680k particles!)
        auto layout_arena = [&](uint8_t* base) -> size_t {
            size_t off = 0;
            auto carve = [&](auto*& ptr, size_t count) {
                using ElemT = std::remove_pointer_t<std::remove_reference_t<decltype(ptr)>>;
                const size_t bytes = std::max<size_t>(1ULL, count * sizeof(ElemT));
                off = (off + 255ULL) & ~255ULL;
                if (base != nullptr) ptr = reinterpret_cast<ElemT*>(base + off);
                off += bytes;
            };

            carve(d_x, cap); carve(d_y, cap); carve(d_z, cap);
            carve(d_vx, cap); carve(d_vy, cap); carve(d_vz, cap);
            carve(d_v0x, cap); carve(d_v0y, cap); carve(d_v0z, cap);
            carve(d_ax, cap); carve(d_ay, cap); carve(d_az, cap);

            carve(d_mass, cap); carve(d_vol, cap); carve(d_vol0, cap); carve(d_rho, cap);
            carve(d_p, cap); carve(d_e, cap); carve(d_dm_dt, cap); carve(d_de_dt, cap);
            carve(d_h, cap); carve(d_h0, cap); carve(d_c_sound, cap); carve(d_omega_h, cap);

            carve(d_sxx, cap); carve(d_syy, cap); carve(d_szz, cap);
            carve(d_sxy, cap); carve(d_syz, cap); carve(d_szx, cap);

            carve(d_eps_p, cap); carve(d_damage, cap); carve(d_temperature, cap);
            carve(d_lambda, cap); carve(d_t_arrival, cap); carve(d_s_shock, cap); carve(d_weibull_factor, cap);

            carve(d_B_inv, cap * 6ULL);
            carve(d_nbr_count, cap);

            if (need_F) {
                carve(d_F_def, cap * 9ULL);
                carve(d_scratch_F, cap * 9ULL);
            }
            if (need_TL) {
                carve(d_X0, cap * 3ULL);
                carve(d_scratch_X0, cap * 3ULL);
            }

            carve(d_uid, cap);
            carve(d_object_id, cap);
            carve(d_contact_group, cap);
            carve(d_ale_mode, cap);
            carve(d_h_level, cap);
            carve(d_flags, cap);

            // Unified 3-Level Open-Addressed Morton Cell-Range Table ([m_hash_size] across all levels)
            carve(d_cell_head_pool, static_cast<size_t>(this->m_hash_size));
            carve(d_cell_end_pool,  static_cast<size_t>(this->m_hash_size));
            carve(d_cell_key_pool,  static_cast<size_t>(this->m_hash_size));

            // 128-Bit Packed Neighbor Bundles with Strict Non-Overlapping Scratch Aliasing
            carve(d_sorted_xyzh,    cap * 4ULL);
            carve(d_pack_f_hydro0,  cap);
            carve(d_pack_f_hydro1,  cap);
            carve(d_pack_f_stress0, cap);
            carve(d_pack_f_stress1, cap);
            carve(d_pack_muscl,     cap * 4ULL);
            carve(d_surf_normal,    cap);
            carve(d_pack_f_flags,   cap);

            // Pure Device 64-Bit Morton Radix Histogram & Pointer-Swap SoA Permutation Scratch
            carve(d_radix_hist, 16ULL * static_cast<size_t>(m_max_radix_blocks));
            carve(d_scratch_real, cap);
            carve(d_scratch_i32, cap);
            carve(d_scratch_i8, cap);
            carve(d_scratch_u8, cap);

            // Reduction, Termination & Gas Splitting Buffers
            carve(d_red_a, SPH_MAX_RED_BLOCKS);
            carve(d_red_b, SPH_MAX_RED_BLOCKS);
            carve(d_red_out, 8ULL);
            carve(d_diag_partials, SPH_MAX_RED_BLOCKS);
            carve(d_diag_out, 1ULL);
            carve(d_level_partials, SPH_MAX_RED_BLOCKS);
            carve(d_level_out, 1ULL);
            carve(d_terminated_flag, 1ULL);
            carve(d_split_counter, 2ULL);
            return (off + 255ULL) & ~255ULL;
        };

        const size_t arena_bytes = layout_arena(nullptr);
        SPH_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_arena), arena_bytes));
        m_arena_bytes = arena_bytes;
        layout_arena(d_arena);

        d_pack_p1_vel_vol  = d_pack_f_hydro0;
        d_pack_p1_prho_dmg = d_pack_f_hydro1;
        d_morton_keys      = reinterpret_cast<uint64_t*>(d_pack_f_stress0);
        d_sort_perm        = reinterpret_cast<uint32_t*>(d_morton_keys + cap);
        d_morton_keys_tmp  = reinterpret_cast<uint64_t*>(d_pack_f_stress1);
        d_sort_perm_tmp    = reinterpret_cast<uint32_t*>(d_morton_keys_tmp + cap);

        m_mat_capacity = std::max<size_t>(64ULL, this->m_material_tables.size() * 2ULL);
        m_box_capacity = std::max<size_t>(64ULL, this->m_rigid_boxes.size() * 2ULL);
        SPH_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_materials), m_mat_capacity * sizeof(MaterialTable3D)));
        SPH_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_rigid_boxes), m_box_capacity * sizeof(SPHRigidBoxObstacle3D)));

        SPH_CUDA_CHECK(cudaMemset(d_terminated_flag, 0, sizeof(int32_t)));

        m_device_capacity = cap;
        if (this->m_cfg.time_integrator != SPHTimeIntegrator::SymplecticLeapfrog) {
            ensureRKDeviceBuffers();
        }
        ensureBardenhagenDeviceBuffers();
        m_device_allocated = true;
    } catch (...) {
        freeDeviceMemoryNoThrow();
        throw;
    }
}

template <typename RealType>
void SPHSolver3DCUDA<RealType>::uploadMetadataIfDirty() {
    if (!m_device_allocated || !m_meta_dirty) return;

    const size_t n_mat = this->m_material_tables.size();
    if (n_mat > m_mat_capacity) {
        throw std::runtime_error("[SPHSolver3DCUDA] Material table count exceeds pre-allocated GPU capacity; re-initialize solver.");
    }
    if (n_mat > 0) {
        SPH_CUDA_CHECK(cudaMemcpy(d_materials, this->m_material_tables.data(),
                                  n_mat * sizeof(MaterialTable3D), cudaMemcpyHostToDevice));
    }

    const size_t n_box = this->m_rigid_boxes.size();
    if (n_box > m_box_capacity) {
        throw std::runtime_error("[SPHSolver3DCUDA] Rigid box obstacle count exceeds pre-allocated GPU capacity; re-initialize solver.");
    }
    if (n_box > 0) {
        SPH_CUDA_CHECK(cudaMemcpy(d_rigid_boxes, this->m_rigid_boxes.data(),
                                  n_box * sizeof(SPHRigidBoxObstacle3D), cudaMemcpyHostToDevice));
    }

    m_meta_dirty = false;
}

template <typename RealType>
void SPHSolver3DCUDA<RealType>::finalizeInitialization() {
    // 1. Run base seeder, hydrostatic setup, t=0 detonators & slim host staging allocation (skips CPU-only scratch!)
    SPHSolver3D<RealType>::finalizeInitialization();

    const size_t cap = this->m_soa.capacity;
    const bool need_F = !this->m_soa.F_def.empty();
    const bool need_TL = !this->m_soa.X0.empty();

    // 2. Pre-allocate lean CUDA device SoA, unified hash pool, aliased neighbor/radix bundles & reduction buffers
    allocateDeviceMemory(cap, need_F, need_TL);

    // 3. Upload initial SoA state, MaterialTable3D array, and rigid obstacles to GPU
    syncToDevice();

    // 4. Build initial 3D Morton hash, compute renormalization, gradients, diagnostics, and initial CFL dt on GPU
    computeRenormalizationAndGradientsDevice();
    refreshDiagnosticsDevice();
    this->m_initial_dt = this->computeStepSize(this->m_cfg.cfl);
    m_host_synced = false;
    m_host_hash_built = false;
}

template <typename RealType>
void SPHSolver3DCUDA<RealType>::syncToDevice() {
    if (!m_device_allocated) {
        throw std::runtime_error("[SPHSolver3DCUDA] syncToDevice() called before finalizeInitialization().");
    }
    const size_t N = this->m_soa.count;
    if (N > m_device_capacity) {
        throw std::runtime_error("[SPHSolver3DCUDA] Host particle count exceeds pre-allocated GPU capacity.");
    }

    auto h2d = [](auto* dst, const auto& src_vec, size_t elems) {
        if (elems == 0 || dst == nullptr || src_vec.size() < elems) return;
        using ElemT = typename std::remove_reference_t<decltype(src_vec)>::value_type;
        SPH_CUDA_CHECK(cudaMemcpy(dst, src_vec.data(), elems * sizeof(ElemT), cudaMemcpyHostToDevice));
    };

    h2d(d_x, this->m_soa.x, N); h2d(d_y, this->m_soa.y, N); h2d(d_z, this->m_soa.z, N);
    h2d(d_vx, this->m_soa.vx, N); h2d(d_vy, this->m_soa.vy, N); h2d(d_vz, this->m_soa.vz, N);
    h2d(d_v0x, this->m_soa.v0x, N); h2d(d_v0y, this->m_soa.v0y, N); h2d(d_v0z, this->m_soa.v0z, N);
    h2d(d_ax, this->m_soa.ax, N); h2d(d_ay, this->m_soa.ay, N); h2d(d_az, this->m_soa.az, N);

    h2d(d_mass, this->m_soa.mass, N); h2d(d_vol, this->m_soa.vol, N);
    h2d(d_vol0, this->m_soa.vol0, N); h2d(d_rho, this->m_soa.rho, N);
    h2d(d_p, this->m_soa.p, N); h2d(d_e, this->m_soa.e, N);
    h2d(d_dm_dt, this->m_soa.dm_dt, N); h2d(d_de_dt, this->m_soa.de_dt, N);
    h2d(d_h, this->m_soa.h, N); h2d(d_h0, this->m_soa.h0, N);
    h2d(d_c_sound, this->m_soa.c_sound, N); h2d(d_omega_h, this->m_soa.omega_h, N);

    h2d(d_sxx, this->m_soa.sxx, N); h2d(d_syy, this->m_soa.syy, N); h2d(d_szz, this->m_soa.szz, N);
    h2d(d_sxy, this->m_soa.sxy, N); h2d(d_syz, this->m_soa.syz, N); h2d(d_szx, this->m_soa.szx, N);

    h2d(d_eps_p, this->m_soa.eps_p, N); h2d(d_damage, this->m_soa.damage, N);
    h2d(d_temperature, this->m_soa.temperature, N);
    h2d(d_lambda, this->m_soa.lambda, N); h2d(d_t_arrival, this->m_soa.t_arrival, N);
    h2d(d_s_shock, this->m_soa.s_shock, N); h2d(d_weibull_factor, this->m_soa.weibull_factor, N);

    h2d(d_B_inv, this->m_soa.B_inv, N * 6ULL);
    h2d(d_grad_p, this->m_soa.grad_p, N * 3ULL);
    h2d(d_grad_rho, this->m_soa.grad_rho, N * 3ULL);
    h2d(d_L_vel, this->m_soa.L_vel, N * 9ULL);
    h2d(d_div_v0, this->m_soa.div_v0, N);
    h2d(d_nbr_count, this->m_soa.nbr_count, N);

    if (d_F_def != nullptr && !this->m_soa.F_def.empty()) {
        h2d(d_F_def, this->m_soa.F_def, N * 9ULL);
    }
    if (d_X0 != nullptr && !this->m_soa.X0.empty()) {
        h2d(d_X0, this->m_soa.X0, N * 3ULL);
    }

    h2d(d_uid, this->m_soa.uid, N);
    h2d(d_object_id, this->m_soa.object_id, N);
    h2d(d_contact_group, this->m_soa.contact_group, N);
    h2d(d_ale_mode, this->m_soa.ale_mode, N);
    h2d(d_h_level, this->m_soa.h_level, N);
    h2d(d_flags, this->m_soa.flags, N);

    if (this->m_material_tables.size() > m_mat_capacity) {
        if (d_materials != nullptr) SPH_CUDA_CHECK(cudaFree(d_materials));
        m_mat_capacity = this->m_material_tables.size() * 2ULL;
        SPH_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_materials), m_mat_capacity * sizeof(MaterialTable3D)));
    }
    if (!this->m_material_tables.empty()) {
        SPH_CUDA_CHECK(cudaMemcpy(d_materials, this->m_material_tables.data(),
                                  this->m_material_tables.size() * sizeof(MaterialTable3D), cudaMemcpyHostToDevice));
    }

    if (this->m_rigid_boxes.size() > m_box_capacity) {
        if (d_rigid_boxes != nullptr) SPH_CUDA_CHECK(cudaFree(d_rigid_boxes));
        m_box_capacity = this->m_rigid_boxes.size() * 2ULL;
        SPH_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_rigid_boxes), m_box_capacity * sizeof(SPHRigidBoxObstacle3D)));
    }
    if (!this->m_rigid_boxes.empty()) {
        SPH_CUDA_CHECK(cudaMemcpy(d_rigid_boxes, this->m_rigid_boxes.data(),
                                  this->m_rigid_boxes.size() * sizeof(SPHRigidBoxObstacle3D), cudaMemcpyHostToDevice));
    }
    m_meta_dirty = false;

    const int32_t term_init = this->m_terminated ? 1 : 0;
    SPH_CUDA_CHECK(cudaMemcpy(d_terminated_flag, &term_init, sizeof(int32_t), cudaMemcpyHostToDevice));

    buildSpatialHash3LevelDevice();
    m_host_synced = false;
    m_host_hash_built = false;
}

template <typename RealType>
void SPHSolver3DCUDA<RealType>::syncToHost() {
    if (!m_device_allocated || this->m_soa.count == 0) {
        m_host_synced = true;
        return;
    }

    SPH_CUDA_CHECK(cudaDeviceSynchronize());
    const size_t N = this->m_soa.count;

    auto d2h = [](auto& dst_vec, const auto* src, size_t elems) {
        if (elems == 0 || src == nullptr || dst_vec.size() < elems) return;
        using ElemT = typename std::remove_reference_t<decltype(dst_vec)>::value_type;
        SPH_CUDA_CHECK(cudaMemcpy(dst_vec.data(), src, elems * sizeof(ElemT), cudaMemcpyDeviceToHost));
    };

    d2h(this->m_soa.x, d_x, N); d2h(this->m_soa.y, d_y, N); d2h(this->m_soa.z, d_z, N);
    d2h(this->m_soa.vx, d_vx, N); d2h(this->m_soa.vy, d_vy, N); d2h(this->m_soa.vz, d_vz, N);
    d2h(this->m_soa.v0x, d_v0x, N); d2h(this->m_soa.v0y, d_v0y, N); d2h(this->m_soa.v0z, d_v0z, N);

    d2h(this->m_soa.mass, d_mass, N); d2h(this->m_soa.vol, d_vol, N);
    d2h(this->m_soa.vol0, d_vol0, N); d2h(this->m_soa.rho, d_rho, N);
    d2h(this->m_soa.p, d_p, N); d2h(this->m_soa.e, d_e, N);
    d2h(this->m_soa.h, d_h, N); d2h(this->m_soa.h0, d_h0, N);
    d2h(this->m_soa.c_sound, d_c_sound, N); d2h(this->m_soa.omega_h, d_omega_h, N);

    d2h(this->m_soa.sxx, d_sxx, N); d2h(this->m_soa.syy, d_syy, N); d2h(this->m_soa.szz, d_szz, N);
    d2h(this->m_soa.sxy, d_sxy, N); d2h(this->m_soa.syz, d_syz, N); d2h(this->m_soa.szx, d_szx, N);

    d2h(this->m_soa.eps_p, d_eps_p, N); d2h(this->m_soa.damage, d_damage, N);
    d2h(this->m_soa.temperature, d_temperature, N);
    d2h(this->m_soa.lambda, d_lambda, N); d2h(this->m_soa.t_arrival, d_t_arrival, N);
    d2h(this->m_soa.s_shock, d_s_shock, N); d2h(this->m_soa.weibull_factor, d_weibull_factor, N);
    d2h(this->m_soa.nbr_count, d_nbr_count, N);

    if (d_F_def != nullptr && !this->m_soa.F_def.empty()) {
        d2h(this->m_soa.F_def, d_F_def, N * 9ULL);
    }
    if (d_X0 != nullptr && !this->m_soa.X0.empty()) {
        d2h(this->m_soa.X0, d_X0, N * 3ULL);
    }

    d2h(this->m_soa.uid, d_uid, N);
    d2h(this->m_soa.object_id, d_object_id, N);
    d2h(this->m_soa.contact_group, d_contact_group, N);
    d2h(this->m_soa.ale_mode, d_ale_mode, N);
    d2h(this->m_soa.h_level, d_h_level, N);
    d2h(this->m_soa.flags, d_flags, N);

    SPHSolver3D<RealType>::refreshDiagnostics();
    m_host_synced = true;
    m_host_hash_built = false;
}

// Helper to construct SPHDeviceView3D<RealType> from current member pointers
namespace {
template <typename RealType, typename SolverT>
SPHDeviceView3D<RealType> buildViewFromSolver(const SolverT& s,
    RealType *x, RealType *y, RealType *z,
    RealType *vx, RealType *vy, RealType *vz,
    RealType *v0x, RealType *v0y, RealType *v0z,
    RealType *ax, RealType *ay, RealType *az,
    RealType *mass, RealType *vol, RealType *vol0, RealType *rho,
    RealType *p, RealType *e, RealType *dm_dt, RealType *de_dt,
    RealType *h, RealType *h0, RealType *c_sound, RealType *omega_h,
    RealType *sxx, RealType *syy, RealType *szz, RealType *sxy, RealType *syz, RealType *szx,
    RealType *eps_p, RealType *damage, RealType *temperature,
    RealType *lambda, RealType *t_arrival, RealType *s_shock, RealType *weibull_factor,
    RealType *B_inv, RealType *grad_p, RealType *grad_rho, RealType *L_vel,
    RealType *div_v0, RealType *nbr_count, RealType *F_def, RealType *X0,
    uint32_t *uid, int32_t *object_id, int32_t *contact_group, int8_t *ale_mode, uint8_t *h_level, uint8_t *flags,
    const MaterialTable3D *materials, int num_materials,
    const SPHRigidBoxObstacle3D *rigid_boxes, int num_rigid_boxes,
    RealType *rk_x0, RealType *rk_y0, RealType *rk_z0,
    RealType *rk_px0, RealType *rk_py0, RealType *rk_pz0,
    RealType *rk_m0, RealType *rk_vol0_stage, RealType *rk_Etot0,
    int32_t *cell_head_pool, int32_t *cell_end_pool, uint64_t *cell_key_pool,
    RealType *sorted_xyzh,
    SPHVec4<RealType> *pack_p1_vel_vol, SPHVec4<RealType> *pack_p1_prho_dmg,
    SPHVec4<RealType> *pack_f_hydro0, SPHVec4<RealType> *pack_f_hydro1,
    SPHVec4<RealType> *pack_f_stress0, SPHVec4<RealType> *pack_f_stress1,
    SPHVec4<RealType> *pack_muscl, SPHVec4<RealType> *surf_normal, uint32_t *pack_f_flags,
    uint32_t hash_size, uint32_t hash_mask, RealType h_base, RealType h_max_cur,
    const RealType* level_h_max, const uint32_t* level_count
) {
    SPHDeviceView3D<RealType> v{};
    v.count = s.getParticleCount();
    v.capacity = s.getSoA().capacity;
    v.hash_size = hash_size;
    v.hash_mask = hash_mask;
    v.h_base = h_base;
    v.h_max_cur = h_max_cur;
    for (int lv = 0; lv < 3; ++lv) {
        v.level_h_max[lv] = level_h_max[lv];
        v.level_count[lv] = level_count[lv];
    }

    v.x = x; v.y = y; v.z = z;
    v.vx = vx; v.vy = vy; v.vz = vz;
    v.v0x = v0x; v.v0y = v0y; v.v0z = v0z;
    v.ax = ax; v.ay = ay; v.az = az;

    v.mass = mass; v.vol = vol; v.vol0 = vol0; v.rho = rho;
    v.p = p; v.e = e; v.dm_dt = dm_dt; v.de_dt = de_dt;
    v.h = h; v.h0 = h0; v.c_sound = c_sound; v.omega_h = omega_h;

    v.sxx = sxx; v.syy = syy; v.szz = szz; v.sxy = sxy; v.syz = syz; v.szx = szx;
    v.eps_p = eps_p; v.damage = damage; v.temperature = temperature;
    v.lambda = lambda; v.t_arrival = t_arrival; v.s_shock = s_shock; v.weibull_factor = weibull_factor;

    v.B_inv = B_inv; v.grad_p = grad_p; v.grad_rho = grad_rho; v.L_vel = L_vel;
    v.div_v0 = div_v0; v.nbr_count = nbr_count; v.F_def = F_def; v.X0 = X0;

    v.uid = uid; v.object_id = object_id; v.contact_group = contact_group;
    v.ale_mode = ale_mode; v.h_level = h_level; v.flags = flags;

    v.materials = materials; v.num_materials = num_materials;
    v.rigid_boxes = rigid_boxes; v.num_rigid_boxes = num_rigid_boxes;

    v.rk_x0 = rk_x0; v.rk_y0 = rk_y0; v.rk_z0 = rk_z0;
    v.rk_px0 = rk_px0; v.rk_py0 = rk_py0; v.rk_pz0 = rk_pz0;
    v.rk_m0 = rk_m0; v.rk_vol0_stage = rk_vol0_stage; v.rk_Etot0 = rk_Etot0;

    v.cell_head_pool = cell_head_pool;
    v.cell_end_pool = cell_end_pool;
    v.cell_key_pool = cell_key_pool;
    v.sorted_xyzh = sorted_xyzh;
    v.pack_p1_vel_vol = pack_p1_vel_vol;
    v.pack_p1_prho_dmg = pack_p1_prho_dmg;
    v.pack_f_hydro0 = pack_f_hydro0;
    v.pack_f_hydro1 = pack_f_hydro1;
    v.pack_f_stress0 = pack_f_stress0;
    v.pack_f_stress1 = pack_f_stress1;
    v.pack_muscl = pack_muscl;
    v.surf_normal = surf_normal;
    v.pack_f_flags = pack_f_flags;

    v.wall_pos[0] = static_cast<RealType>(s.getXMin());
    v.wall_pos[1] = static_cast<RealType>(s.getXMax());
    v.wall_pos[2] = static_cast<RealType>(s.getYMin());
    v.wall_pos[3] = static_cast<RealType>(s.getYMax());
    v.wall_pos[4] = static_cast<RealType>(s.getZMin());
    v.wall_pos[5] = static_cast<RealType>(s.getZMax());
    for (int f = 0; f < 6; ++f) v.bcs[f] = s.getBC(f);
    v.lysmer = s.getLysmerParams();
    const RealType* g = s.getGravityVec();
    v.gravity[0] = g[0]; v.gravity[1] = g[1]; v.gravity[2] = g[2];
    v.has_gravity = s.hasGravity();
    v.cfg = s.getConfig();
    return v;
}
} // anonymous namespace

#define SPH_MAKE_DEVICE_VIEW()                                                              \
    buildViewFromSolver<RealType>(                                                          \
        *this,                                                                              \
        d_x, d_y, d_z, d_vx, d_vy, d_vz, d_v0x, d_v0y, d_v0z, d_ax, d_ay, d_az,             \
        d_mass, d_vol, d_vol0, d_rho, d_p, d_e, d_dm_dt, d_de_dt,                           \
        d_h, d_h0, d_c_sound, d_omega_h,                                                    \
        d_sxx, d_syy, d_szz, d_sxy, d_syz, d_szx,                                           \
        d_eps_p, d_damage, d_temperature, d_lambda, d_t_arrival, d_s_shock, d_weibull_factor,\
        d_B_inv, d_grad_p, d_grad_rho, d_L_vel, d_div_v0, d_nbr_count, d_F_def, d_X0,       \
        d_uid, d_object_id, d_contact_group, d_ale_mode, d_h_level, d_flags,                \
        d_materials, static_cast<int>(this->m_material_tables.size()),                      \
        d_rigid_boxes, static_cast<int>(this->m_rigid_boxes.size()),                        \
        d_rk_x0, d_rk_y0, d_rk_z0, d_rk_px0, d_rk_py0, d_rk_pz0,                            \
        d_rk_m0, d_rk_vol0_stage, d_rk_Etot0,                                               \
        d_cell_head_pool, d_cell_end_pool, d_cell_key_pool,                                 \
        d_sorted_xyzh,                                                                      \
        d_pack_p1_vel_vol, d_pack_p1_prho_dmg,                                              \
        d_pack_f_hydro0, d_pack_f_hydro1, d_pack_f_stress0, d_pack_f_stress1,               \
        d_pack_muscl, d_surf_normal, d_pack_f_flags,                                        \
        this->m_hash_size, this->m_hash_mask, this->m_h_base, this->m_h_max_cur,            \
        this->m_level_h_max, this->m_level_count)

template <typename RealType>
void SPHSolver3DCUDA<RealType>::sortParticlesMortonZOrderDevice() {
    const size_t N = this->m_soa.count;
    if (N <= 1) return;

    const uint32_t num_blocks = static_cast<uint32_t>((N + 255ULL) / 256ULL);
    const RealType inv_cell = static_cast<RealType>(1.0) /
        std::max(static_cast<RealType>(1.0e-9), static_cast<RealType>(2.0) * this->m_h_base);

    computeMortonKeysKernel<RealType><<<num_blocks, 256>>>(
        N, inv_cell, d_x, d_y, d_z, d_flags, d_morton_keys, d_sort_perm
    );
    SPH_CUDA_CHECK(cudaGetLastError());

    uint64_t* keys_src = d_morton_keys;
    uint64_t* keys_dst = d_morton_keys_tmp;
    uint32_t* perm_src = d_sort_perm;
    uint32_t* perm_dst = d_sort_perm_tmp;

    const uint32_t hist_len = 16u * num_blocks;
    for (int pass = 0; pass < 16; ++pass) {
        const int shift = pass * 4;
        radix4BlockHistKernel<<<num_blocks, 256>>>(N, num_blocks, shift, keys_src, d_radix_hist);
        SPH_CUDA_CHECK(cudaGetLastError());

        radix4ExclusiveScanKernel<<<1, 1024>>>(d_radix_hist, hist_len);
        SPH_CUDA_CHECK(cudaGetLastError());

        radix4ScatterKernel<<<num_blocks, 256>>>(
            N, num_blocks, shift, keys_src, perm_src, d_radix_hist, keys_dst, perm_dst
        );
        SPH_CUDA_CHECK(cudaGetLastError());

        std::swap(keys_src, keys_dst);
        std::swap(perm_src, perm_dst);
    }

    // 16 passes -> perm_src == d_sort_perm. Gather-permute SoA arrays via single-buffer pointer swap!
    auto permute_real = [&](RealType*& arr) {
        permuteScalarArrayKernel<RealType><<<num_blocks, 256>>>(N, perm_src, arr, d_scratch_real);
        SPH_CUDA_CHECK(cudaGetLastError());
        std::swap(arr, d_scratch_real);
    };

    permute_real(d_x); permute_real(d_y); permute_real(d_z);
    permute_real(d_vx); permute_real(d_vy); permute_real(d_vz);
    permute_real(d_v0x); permute_real(d_v0y); permute_real(d_v0z);
    permute_real(d_mass); permute_real(d_vol); permute_real(d_vol0); permute_real(d_rho);
    permute_real(d_p); permute_real(d_e); permute_real(d_h); permute_real(d_h0);
    permute_real(d_c_sound); permute_real(d_omega_h);
    permute_real(d_sxx); permute_real(d_syy); permute_real(d_szz);
    permute_real(d_sxy); permute_real(d_syz); permute_real(d_szx);
    permute_real(d_eps_p); permute_real(d_damage); permute_real(d_temperature);
    permute_real(d_lambda); permute_real(d_t_arrival); permute_real(d_s_shock);
    permute_real(d_weibull_factor);

    permuteScalarArrayKernel<uint32_t><<<num_blocks, 256>>>(
        N, perm_src, d_uid, reinterpret_cast<uint32_t*>(d_scratch_i32));
    SPH_CUDA_CHECK(cudaGetLastError());
    std::swap(d_uid, reinterpret_cast<uint32_t*&>(d_scratch_i32));

    permuteScalarArrayKernel<int32_t><<<num_blocks, 256>>>(N, perm_src, d_object_id, d_scratch_i32);
    SPH_CUDA_CHECK(cudaGetLastError());
    std::swap(d_object_id, d_scratch_i32);

    permuteScalarArrayKernel<int32_t><<<num_blocks, 256>>>(N, perm_src, d_contact_group, d_scratch_i32);
    SPH_CUDA_CHECK(cudaGetLastError());
    std::swap(d_contact_group, d_scratch_i32);

    permuteScalarArrayKernel<int8_t><<<num_blocks, 256>>>(N, perm_src, d_ale_mode, d_scratch_i8);
    SPH_CUDA_CHECK(cudaGetLastError());
    std::swap(d_ale_mode, d_scratch_i8);

    permuteScalarArrayKernel<uint8_t><<<num_blocks, 256>>>(N, perm_src, d_flags, d_scratch_u8);
    SPH_CUDA_CHECK(cudaGetLastError());
    std::swap(d_flags, d_scratch_u8);

    if (d_F_def != nullptr && d_scratch_F != nullptr) {
        permuteTupleArrayKernel<RealType, 9><<<num_blocks, 256>>>(N, perm_src, d_F_def, d_scratch_F);
        SPH_CUDA_CHECK(cudaGetLastError());
        std::swap(d_F_def, d_scratch_F);
    }
    if (d_X0 != nullptr && d_scratch_X0 != nullptr) {
        permuteTupleArrayKernel<RealType, 3><<<num_blocks, 256>>>(N, perm_src, d_X0, d_scratch_X0);
        SPH_CUDA_CHECK(cudaGetLastError());
        std::swap(d_X0, d_scratch_X0);
    }
}

template <typename RealType>
void SPHSolver3DCUDA<RealType>::buildSpatialHash3LevelDevice() {
    const size_t N = this->m_soa.count;
    if (N == 0) return;

    const int red_blocks = static_cast<int>(std::min<size_t>(
        SPH_MAX_RED_BLOCKS, (N + SPH_RED_BLOCK - 1) / SPH_RED_BLOCK));

    reduceLevelStatsStage1Kernel<RealType, SPHLevelStats3D><<<red_blocks, SPH_RED_BLOCK>>>(
        N, this->m_h_base, d_x, d_y, d_z, d_h, d_flags, d_level_partials
    );
    SPH_CUDA_CHECK(cudaGetLastError());

    reduceLevelStatsStage2Kernel<SPHLevelStats3D><<<1, SPH_RED_BLOCK>>>(
        red_blocks, d_level_partials, d_level_out
    );
    SPH_CUDA_CHECK(cudaGetLastError());

    SPHLevelStats3D h_stats{};
    SPH_CUDA_CHECK(cudaMemcpy(&h_stats, d_level_out, sizeof(SPHLevelStats3D), cudaMemcpyDeviceToHost));
    RealType h_max_all = this->m_h_base;
    bool any_active = false;
    for (int lv = 0; lv < 3; ++lv) {
        this->m_level_h_max[lv] = static_cast<RealType>(h_stats.h_max[lv]);
        this->m_level_count[lv] = h_stats.count[lv];
        if (this->m_level_h_max[lv] > h_max_all) h_max_all = this->m_level_h_max[lv];
        if (this->m_level_count[lv] > 0u) any_active = true;
    }
    if (any_active) {
        SPH_CUDA_CHECK(cudaMemset(d_cell_key_pool, 0xFF, static_cast<size_t>(this->m_hash_size) * sizeof(uint64_t)));
    }
    this->m_h_max_cur = h_max_all;

    // Minimal signed coordinate bit-width [4..20] so [-2^(coord_bits-1), 2^(coord_bits-1)-1] covers all active cells
    int coord_bits = 4;
    while (coord_bits < 20 && (1 << (coord_bits - 1)) <= (h_stats.max_abs_cell + 2)) {
        ++coord_bits;
    }
    const int num_passes = (3 * coord_bits + 2 + 3) / 4;

    const uint32_t num_blocks = static_cast<uint32_t>((N + 255ULL) / 256ULL);
    auto view = SPH_MAKE_DEVICE_VIEW();
    computeHashSortKeysKernel<RealType><<<num_blocks, 256>>>(view, coord_bits, d_morton_keys, d_sort_perm);
    SPH_CUDA_CHECK(cudaGetLastError());

    uint64_t* keys_src = d_morton_keys;
    uint64_t* keys_dst = d_morton_keys_tmp;
    uint32_t* perm_src = d_sort_perm;
    uint32_t* perm_dst = d_sort_perm_tmp;
    const uint32_t hist_len = 16u * num_blocks;

    for (int pass = 0; pass < num_passes; ++pass) {
        const int shift = pass * 4;
        radix4BlockHistKernel<<<num_blocks, 256>>>(N, num_blocks, shift, keys_src, d_radix_hist);
        SPH_CUDA_CHECK(cudaGetLastError());

        radix4ExclusiveScanKernel<<<1, 1024>>>(d_radix_hist, hist_len);
        SPH_CUDA_CHECK(cudaGetLastError());

        radix4ScatterKernel<<<num_blocks, 256>>>(
            N, num_blocks, shift, keys_src, perm_src, d_radix_hist, keys_dst, perm_dst
        );
        SPH_CUDA_CHECK(cudaGetLastError());

        std::swap(keys_src, keys_dst);
        std::swap(perm_src, perm_dst);
    }

    // Permute all SoA arrays directly into 3D Morton cell order so j == k (100% contiguous within each cell
    // AND adjacent warps/cells in memory are physically adjacent in 3D space!)
    auto permute_real = [&](RealType*& arr) {
        permuteScalarArrayKernel<RealType><<<num_blocks, 256>>>(N, perm_src, arr, d_scratch_real);
        SPH_CUDA_CHECK(cudaGetLastError());
        std::swap(arr, d_scratch_real);
    };
    auto permute_i32 = [&](int32_t*& arr) {
        permuteScalarArrayKernel<int32_t><<<num_blocks, 256>>>(N, perm_src, arr, d_scratch_i32);
        SPH_CUDA_CHECK(cudaGetLastError());
        std::swap(arr, d_scratch_i32);
    };

    permute_real(d_x); permute_real(d_y); permute_real(d_z);
    permute_real(d_vx); permute_real(d_vy); permute_real(d_vz);
    permute_real(d_v0x); permute_real(d_v0y); permute_real(d_v0z);
    permute_real(d_ax); permute_real(d_ay); permute_real(d_az);
    permute_real(d_mass); permute_real(d_vol); permute_real(d_vol0); permute_real(d_rho);
    permute_real(d_p); permute_real(d_e); permute_real(d_h); permute_real(d_h0);
    permute_real(d_c_sound); permute_real(d_omega_h);
    permute_real(d_sxx); permute_real(d_syy); permute_real(d_szz);
    permute_real(d_sxy); permute_real(d_syz); permute_real(d_szx);
    permute_real(d_eps_p); permute_real(d_damage); permute_real(d_temperature);
    permute_real(d_lambda); permute_real(d_t_arrival); permute_real(d_s_shock);
    permute_real(d_weibull_factor);

    permuteScalarArrayKernel<uint32_t><<<num_blocks, 256>>>(
        N, perm_src, d_uid, reinterpret_cast<uint32_t*>(d_scratch_i32));
    SPH_CUDA_CHECK(cudaGetLastError());
    std::swap(d_uid, reinterpret_cast<uint32_t*&>(d_scratch_i32));

    permute_i32(d_object_id);
    permute_i32(d_contact_group);

    permuteScalarArrayKernel<int8_t><<<num_blocks, 256>>>(N, perm_src, d_ale_mode, d_scratch_i8);
    SPH_CUDA_CHECK(cudaGetLastError());
    std::swap(d_ale_mode, d_scratch_i8);

    permuteScalarArrayKernel<uint8_t><<<num_blocks, 256>>>(N, perm_src, d_h_level, d_scratch_u8);
    SPH_CUDA_CHECK(cudaGetLastError());
    std::swap(d_h_level, d_scratch_u8);

    permuteScalarArrayKernel<uint8_t><<<num_blocks, 256>>>(N, perm_src, d_flags, d_scratch_u8);
    SPH_CUDA_CHECK(cudaGetLastError());
    std::swap(d_flags, d_scratch_u8);

    if (this->m_cfg.time_integrator != SPHTimeIntegrator::SymplecticLeapfrog && d_rk_x0 != nullptr) {
        permute_real(d_rk_x0); permute_real(d_rk_y0); permute_real(d_rk_z0);
        permute_real(d_rk_px0); permute_real(d_rk_py0); permute_real(d_rk_pz0);
        permute_real(d_rk_m0); permute_real(d_rk_vol0_stage); permute_real(d_rk_Etot0);
    }

    if (d_F_def != nullptr && d_scratch_F != nullptr) {
        permuteTupleArrayKernel<RealType, 9><<<num_blocks, 256>>>(N, perm_src, d_F_def, d_scratch_F);
        SPH_CUDA_CHECK(cudaGetLastError());
        std::swap(d_F_def, d_scratch_F);
    }
    if (d_X0 != nullptr && d_scratch_X0 != nullptr) {
        permuteTupleArrayKernel<RealType, 3><<<num_blocks, 256>>>(N, perm_src, d_X0, d_scratch_X0);
        SPH_CUDA_CHECK(cudaGetLastError());
        std::swap(d_X0, d_scratch_X0);
    }

    view = SPH_MAKE_DEVICE_VIEW();
    findCellRangesAndPackKernel<RealType><<<num_blocks, 256>>>(view, coord_bits, keys_src);
    SPH_CUDA_CHECK(cudaGetLastError());
}

template <typename RealType>
void SPHSolver3DCUDA<RealType>::computeRenormalizationAndGradientsDevice() {
    const size_t N = this->m_soa.count;
    if (N == 0) return;
    uploadMetadataIfDirty();

    const uint32_t grid = static_cast<uint32_t>((N + SPH_CUDA_BLOCK - 1) / SPH_CUDA_BLOCK);
    auto view = SPH_MAKE_DEVICE_VIEW();
    computeRenormalizationAndGradientsKernel<RealType><<<grid, SPH_CUDA_BLOCK>>>(view);
    SPH_CUDA_CHECK(cudaGetLastError());
}

template <typename RealType>
void SPHSolver3DCUDA<RealType>::computeTransportVelocityALEDevice([[maybe_unused]] RealType dt) {
    const size_t N = this->m_soa.count;
    if (N == 0) return;

    const uint32_t grid = static_cast<uint32_t>((N + SPH_CUDA_BLOCK - 1) / SPH_CUDA_BLOCK);
    auto view = SPH_MAKE_DEVICE_VIEW();
    computeTransportVelocityALEKernel<RealType><<<grid, SPH_CUDA_BLOCK>>>(view);
    SPH_CUDA_CHECK(cudaGetLastError());
}

template <typename RealType>
void SPHSolver3DCUDA<RealType>::computePairwiseForcesAndRatesDevice([[maybe_unused]] RealType dt) {
    const size_t N = this->m_soa.count;
    if (N == 0) return;
    uploadMetadataIfDirty();

    const uint32_t grid = static_cast<uint32_t>((N + SPH_CUDA_BLOCK - 1) / SPH_CUDA_BLOCK);
    auto view = SPH_MAKE_DEVICE_VIEW();
    packForceStateKernel<RealType><<<grid, SPH_CUDA_BLOCK>>>(view);
    SPH_CUDA_CHECK(cudaGetLastError());
    computePairwiseForcesAndRatesKernel<RealType><<<grid, SPH_CUDA_BLOCK>>>(view);
    SPH_CUDA_CHECK(cudaGetLastError());
}

template <typename RealType>
void SPHSolver3DCUDA<RealType>::applyBoundaryTractionsAndObstaclesDevice(RealType dt) {
    const size_t N = this->m_soa.count;
    if (N == 0) return;
    uploadMetadataIfDirty();

    const uint32_t grid = static_cast<uint32_t>((N + SPH_CUDA_BLOCK - 1) / SPH_CUDA_BLOCK);
    auto view = SPH_MAKE_DEVICE_VIEW();
    applyBoundaryTractionsAndObstaclesKernel<RealType><<<grid, SPH_CUDA_BLOCK>>>(view, dt, d_terminated_flag);
    SPH_CUDA_CHECK(cudaGetLastError());

    bool has_terminate_bc = false;
    for (int f = 0; f < 6; ++f) {
        if (this->m_bcs[f] == MPMBoundaryCondition3D::Terminate) {
            has_terminate_bc = true;
            break;
        }
    }
    if (has_terminate_bc) {
        int32_t term_host = 0;
        SPH_CUDA_CHECK(cudaMemcpy(&term_host, d_terminated_flag, sizeof(int32_t), cudaMemcpyDeviceToHost));
        if (term_host != 0) this->m_terminated = true;
    }
}

template <typename RealType>
void SPHSolver3DCUDA<RealType>::resolveKinematicSolidContactDevice(RealType dt) {
    const size_t N = this->m_soa.count;
    if (N == 0 || !this->m_has_multi_solid_groups || m_dev_barden_cap == 0u || d_barden_arena == nullptr) return;

    const uint32_t grid_p = static_cast<uint32_t>((N + SPH_CUDA_BLOCK - 1) / SPH_CUDA_BLOCK);
    const uint32_t cap = m_dev_barden_cap;
    const uint32_t mask = cap - 1u;
    const uint32_t grid_n = (cap + SPH_CUDA_BLOCK - 1u) / SPH_CUDA_BLOCK;
    const RealType dp_base = this->m_dp_contact_base;
    const RealType dp_max  = this->m_dp_contact_max;
    auto view = SPH_MAKE_DEVICE_VIEW();

    // Pass 1: Tag active interface particles & multi-resolution contact level
    SPH_CUDA_CHECK(cudaMemset(d_barden_iface_cnt, 0, sizeof(uint32_t)));
    tagBardenhagenInterfaceKernel<RealType><<<grid_p, SPH_CUDA_BLOCK>>>(view, dp_base, dp_max, d_barden_iface_cnt);
    SPH_CUDA_CHECK(cudaGetLastError());

    uint32_t h_iface_cnt = 0u;
    SPH_CUDA_CHECK(cudaMemcpy(&h_iface_cnt, d_barden_iface_cnt, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    if (h_iface_cnt == 0u) return;

    const RealType stiff_fac = std::clamp(static_cast<RealType>(this->m_cfg.contact_stiffness),
                                          static_cast<RealType>(0.1), static_cast<RealType>(1.0));
    const RealType mu_f = static_cast<RealType>(this->m_cfg.contact_friction);

    for (int b_iter = 0; b_iter < 2; ++b_iter) {
        // Clear sparse contact hash tables (keys = 0xFF..FF, data = 0, slots = -1)
        SPH_CUDA_CHECK(cudaMemset(d_bng_keys, 0xFF, static_cast<size_t>(cap) * sizeof(uint64_t)));
        SPH_CUDA_CHECK(cudaMemset(d_bnt_keys, 0xFF, static_cast<size_t>(cap) * sizeof(uint64_t)));
        SPH_CUDA_CHECK(cudaMemset(d_bng_data, 0, static_cast<size_t>(cap) * 8ULL * sizeof(RealType)));
        SPH_CUDA_CHECK(cudaMemset(d_bnt_slots, 0xFF, static_cast<size_t>(cap) * 6ULL * sizeof(int32_t)));

        // Pass 2: P2G Scatter (interface particles only, C1 3x3x3 Quadratic B-Spline)
        scatterBardenhagenP2GKernel<RealType><<<grid_p, SPH_CUDA_BLOCK>>>(
            view, dp_base, d_bng_keys, d_bng_data, d_bnt_keys, d_bnt_slots, mask
        );
        SPH_CUDA_CHECK(cudaGetLastError());

        // Pass 3: Exact Pairwise Multi-Group Nodal Bardenhagen Contact Solve with Bilateral [1,2,1]^3 Normal Filter
        solveBardenhagenNodesKernel<RealType><<<grid_n, SPH_CUDA_BLOCK>>>(
            d_bng_keys, d_bng_data, d_bnt_keys, d_bnt_slots, cap, mask, dp_base,
            stiff_fac, mu_f, this->m_cfg.enable_frictional_heating
        );
        SPH_CUDA_CHECK(cudaGetLastError());

        // Pass 4: G2P Velocity & Consistent Drift Gather (C1 3x3x3 Quadratic B-Spline)
        gatherBardenhagenG2PKernel<RealType><<<grid_p, SPH_CUDA_BLOCK>>>(
            view, dt, dp_base, d_bng_keys, d_bng_data, mask
        );
        SPH_CUDA_CHECK(cudaGetLastError());
    }
}

template <typename RealType>
void SPHSolver3DCUDA<RealType>::updateDetonatorsDevice(RealType dt) {
    if (this->m_detonators.empty()) return;
    const size_t N = this->m_soa.count;
    if (N == 0) return;

    bool any_unfired = false;
    for (const auto& det : this->m_detonators) {
        if (!det.fired) { any_unfired = true; break; }
    }
    if (!any_unfired) return;

    uploadMetadataIfDirty();
    const uint32_t grid = static_cast<uint32_t>((N + SPH_CUDA_BLOCK - 1) / SPH_CUDA_BLOCK);

    for (auto& det : this->m_detonators) {
        if (det.fired) continue;
        if (det.track_mpm_velocity && this->m_sim_time < static_cast<double>(det.time_delay)) {
            auto view = SPH_MAKE_DEVICE_VIEW();
            samplePointVelocityDeviceKernel<RealType><<<1, 32>>>(
                view, static_cast<RealType>(det.x), static_cast<RealType>(det.y), static_cast<RealType>(det.z), d_red_out
            );
            SPH_CUDA_CHECK(cudaGetLastError());
            RealType vel4[4] = {0, 0, 0, 0};
            SPH_CUDA_CHECK(cudaMemcpy(vel4, d_red_out, 4 * sizeof(RealType), cudaMemcpyDeviceToHost));
            if (vel4[3] > static_cast<RealType>(0.5)) {
                det.x += static_cast<float>(vel4[0] * dt);
                det.y += static_cast<float>(vel4[1] * dt);
                det.z += static_cast<float>(vel4[2] * dt);
            }
        }
        if (this->m_sim_time >= static_cast<double>(det.time_delay)) {
            auto view = SPH_MAKE_DEVICE_VIEW();
            triggerDetonatorKernel<RealType><<<grid, SPH_CUDA_BLOCK>>>(
                view, det, static_cast<RealType>(this->m_sim_time)
            );
            SPH_CUDA_CHECK(cudaGetLastError());
            det.fired = true;
        }
    }
}

template <typename RealType>
void SPHSolver3DCUDA<RealType>::performGasParticleSplittingDevice() {
    if (!this->m_cfg.enable_gas_splitting || this->m_soa.count + 7ULL >= this->m_soa.capacity) return;

    const size_t n_cur = this->m_soa.count;
    if (n_cur == 0) return;
    uploadMetadataIfDirty();

    const uint32_t h_cnt_init[2] = { static_cast<uint32_t>(n_cur), 0u };
    SPH_CUDA_CHECK(cudaMemcpy(d_split_counter, h_cnt_init, 2 * sizeof(uint32_t), cudaMemcpyHostToDevice));

    const RealType ratio_thresh = static_cast<RealType>(std::max(1.8f, this->m_cfg.split_ratio));
    const uint8_t max_gen = static_cast<uint8_t>(std::clamp(this->m_cfg.max_split_level, 0, 3));
    if (max_gen == 0u) return;
    const uint32_t grid = static_cast<uint32_t>((n_cur + SPH_CUDA_BLOCK - 1) / SPH_CUDA_BLOCK);
    auto view = SPH_MAKE_DEVICE_VIEW();
    gasParticleSplittingKernel<RealType><<<grid, SPH_CUDA_BLOCK>>>(
        view, n_cur, ratio_thresh, max_gen, d_split_counter
    );
    SPH_CUDA_CHECK(cudaGetLastError());

    uint32_t h_cnt_out[2] = { static_cast<uint32_t>(n_cur), 0u };
    SPH_CUDA_CHECK(cudaMemcpy(h_cnt_out, d_split_counter, 2 * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    if (h_cnt_out[1] > 0u) {
        this->m_soa.count = std::min<size_t>(this->m_soa.capacity, n_cur + static_cast<size_t>(h_cnt_out[1]));
        this->m_split_count += static_cast<size_t>(h_cnt_out[1]);
    }
}

template <typename RealType>
void SPHSolver3DCUDA<RealType>::refreshDiagnosticsDevice() {
    const size_t N = this->m_soa.count;
    if (N == 0) {
        this->m_active_count = 0;
        this->m_eroded_count = 0;
        this->m_avg_neighbors = 0.0f;
        this->m_max_h_ratio = 1.0f;
        return;
    }

    const int red_blocks = static_cast<int>(std::min<size_t>(
        SPH_MAX_RED_BLOCKS, (N + SPH_RED_BLOCK - 1) / SPH_RED_BLOCK));

    reduceDiagnosticsStage1Kernel<RealType><<<red_blocks, SPH_RED_BLOCK>>>(
        N, d_flags, d_nbr_count, d_h, d_h0, d_diag_partials
    );
    SPH_CUDA_CHECK(cudaGetLastError());

    reduceDiagnosticsStage2Kernel<<<1, SPH_RED_BLOCK>>>(
        red_blocks, d_diag_partials, d_diag_out
    );
    SPH_CUDA_CHECK(cudaGetLastError());

    SPHDiagAccum3D h_diag{};
    SPH_CUDA_CHECK(cudaMemcpy(&h_diag, d_diag_out, sizeof(SPHDiagAccum3D), cudaMemcpyDeviceToHost));

    this->m_active_count = static_cast<size_t>(h_diag.act);
    this->m_eroded_count = static_cast<size_t>(h_diag.ero);
    this->m_avg_neighbors = (h_diag.act > 0ULL)
        ? static_cast<float>(h_diag.nbr_sum / static_cast<double>(h_diag.act))
        : 0.0f;
    this->m_max_h_ratio = static_cast<float>(h_diag.max_hr);
}

template <typename RealType>
float SPHSolver3DCUDA<RealType>::computeStepSize(float cfl) {
    if (!this->m_initialized || !m_device_allocated) {
        this->finalizeInitialization();
    }
    const size_t N = this->m_soa.count;
    if (N == 0) return 1.0e-5f;

    const int red_blocks = static_cast<int>(std::min<size_t>(
        SPH_MAX_RED_BLOCKS, (N + SPH_RED_BLOCK - 1) / SPH_RED_BLOCK));

    reduceCFLStage1Kernel<RealType><<<red_blocks, SPH_RED_BLOCK>>>(
        N, d_vx, d_vy, d_vz, d_ax, d_ay, d_az, d_mass, d_h, d_c_sound, d_flags,
        this->m_cfg.enable_timestep_erosion,
        this->m_cfg.timestep_erosion_factor,
        this->m_initial_dt,
        cfl,
        d_red_a, d_red_b
    );
    SPH_CUDA_CHECK(cudaGetLastError());

    reduceCFLStage2Kernel<RealType><<<1, SPH_RED_BLOCK>>>(
        red_blocks, d_red_a, d_red_b, d_red_out
    );
    SPH_CUDA_CHECK(cudaGetLastError());

    RealType h_pair[2] = { static_cast<RealType>(1.0e10), static_cast<RealType>(0.0) };
    SPH_CUDA_CHECK(cudaMemcpy(h_pair, d_red_out, 2 * sizeof(RealType), cudaMemcpyDeviceToHost));

    if (this->m_cfg.enable_timestep_erosion && this->m_initial_dt > 0.0f) {
        m_host_synced = false;
    }

    this->m_last_v_max = static_cast<float>(h_pair[1]);
    this->m_last_cfl = cfl;
    if (h_pair[0] >= static_cast<RealType>(1.0e9)) return 1.0e-5f;
    return std::max(1.0e-11f, static_cast<float>(h_pair[0]) * cfl);
}

template <typename RealType>
void SPHSolver3DCUDA<RealType>::step(float cfl) {
    if (!this->m_initialized || !m_device_allocated) {
        this->finalizeInitialization();
    }
    const float dt = this->computeStepSize(cfl > 0.0f ? cfl : this->m_cfg.cfl);
    this->stepWithDt(dt);
}

template <typename RealType>
void SPHSolver3DCUDA<RealType>::stepWithDt(float dt_f) {
    if (!this->m_initialized || !m_device_allocated) {
        this->finalizeInitialization();
    }
    if (this->m_terminated || dt_f <= 0.0f || this->m_soa.count == 0) return;

    uploadMetadataIfDirty();
    m_host_synced = false;
    m_host_hash_built = false;

    const RealType dt   = static_cast<RealType>(dt_f);
    const RealType ZERO = static_cast<RealType>(0.0);
    const RealType HALF = static_cast<RealType>(0.5);
    const RealType ONE  = static_cast<RealType>(1.0);
    this->m_last_dt = dt_f;

    // Note: buildSpatialHash3LevelDevice() permutes all SoA arrays into exact hash-cell order every step,
    // providing strict warp-aligned spatial locality without a separate periodic Morton sort pass.

    updateDetonatorsDevice(dt);

    const size_t N = this->m_soa.count;
    const uint32_t grid = static_cast<uint32_t>((N + SPH_CUDA_BLOCK - 1) / SPH_CUDA_BLOCK);

    if (this->m_cfg.time_integrator == SPHTimeIntegrator::SymplecticLeapfrog) {
        // 2nd-Order Symplectic Staggered Leapfrog (Vectorized Fused USL-SPH, O(dt^2)):
        // 1. Spatial hash, Pass 1 renormalization & MUSCL gradients, ALE transport, and Pass 2 Riemann forces
        buildSpatialHash3LevelDevice();
        computeRenormalizationAndGradientsDevice();
        computeTransportVelocityALEDevice(dt);
        computePairwiseForcesAndRatesDevice(dt);

        // 2. Conservative Kick + 128-bit {v_new, vol} repack, followed by Fused Staggered VelGrad + Constitutive + Drift
        {
            auto view = SPH_MAKE_DEVICE_VIEW();
            symplecticUSLKickPackKernel<RealType><<<grid, SPH_CUDA_BLOCK>>>(view, dt);
            SPH_CUDA_CHECK(cudaGetLastError());

            symplecticUSLFusedVelGradConstitutiveDriftKernel<RealType><<<grid, SPH_CUDA_BLOCK>>>(
                view, dt, static_cast<RealType>(this->m_sim_time + 0.5 * static_cast<double>(dt_f))
            );
            SPH_CUDA_CHECK(cudaGetLastError());
        }
        applyBoundaryTractionsAndObstaclesDevice(dt);
    } else {
        // 2nd-Order SSP-RK2 or 3rd-Order Shu-Osher SSP-RK3 (lazy-allocates RK buffers only if used)
        ensureRKDeviceBuffers();
        {
            auto view = SPH_MAKE_DEVICE_VIEW();
            saveRKBaseKernel<RealType><<<grid, SPH_CUDA_BLOCK>>>(view);
            SPH_CUDA_CHECK(cudaGetLastError());
        }

        // Stage 1
        buildSpatialHash3LevelDevice();
        computeRenormalizationAndGradientsDevice();
        computeTransportVelocityALEDevice(dt);
        computePairwiseForcesAndRatesDevice(dt);
        {
            auto view = SPH_MAKE_DEVICE_VIEW();
            advanceConservativeStageKernel<RealType><<<grid, SPH_CUDA_BLOCK>>>(
                view, ZERO, ONE, dt, static_cast<RealType>(this->m_sim_time), false
            );
            SPH_CUDA_CHECK(cudaGetLastError());
        }
        applyBoundaryTractionsAndObstaclesDevice(dt);

        if (this->m_cfg.time_integrator == SPHTimeIntegrator::SSPRK2) {
            // Stage 2: U^(n+1) = 1/2 U^n + 1/2 (U^(1) + dt L(U^(1)))
            buildSpatialHash3LevelDevice();
            computeRenormalizationAndGradientsDevice();
            computeTransportVelocityALEDevice(dt);
            computePairwiseForcesAndRatesDevice(dt);
            {
                auto view = SPH_MAKE_DEVICE_VIEW();
                advanceConservativeStageKernel<RealType><<<grid, SPH_CUDA_BLOCK>>>(
                    view, HALF, HALF, dt, static_cast<RealType>(this->m_sim_time), true
                );
                SPH_CUDA_CHECK(cudaGetLastError());
            }
            applyBoundaryTractionsAndObstaclesDevice(HALF * dt);
        } else {
            // SSP-RK3 Stage 2: U^(2) = 3/4 U^n + 1/4 (U^(1) + dt L(U^(1)))
            buildSpatialHash3LevelDevice();
            computeRenormalizationAndGradientsDevice();
            computeTransportVelocityALEDevice(dt);
            computePairwiseForcesAndRatesDevice(dt);
            {
                auto view = SPH_MAKE_DEVICE_VIEW();
                advanceConservativeStageKernel<RealType><<<grid, SPH_CUDA_BLOCK>>>(
                    view, static_cast<RealType>(0.75), static_cast<RealType>(0.25),
                    dt, static_cast<RealType>(this->m_sim_time), true
                );
                SPH_CUDA_CHECK(cudaGetLastError());
            }
            applyBoundaryTractionsAndObstaclesDevice(static_cast<RealType>(0.25) * dt);

            // SSP-RK3 Stage 3: U^(n+1) = 1/3 U^n + 2/3 (U^(2) + dt L(U^(2)))
            buildSpatialHash3LevelDevice();
            computeRenormalizationAndGradientsDevice();
            computeTransportVelocityALEDevice(dt);
            computePairwiseForcesAndRatesDevice(dt);
            {
                auto view = SPH_MAKE_DEVICE_VIEW();
                advanceConservativeStageKernel<RealType><<<grid, SPH_CUDA_BLOCK>>>(
                    view, static_cast<RealType>(1.0 / 3.0), static_cast<RealType>(2.0 / 3.0),
                    dt, static_cast<RealType>(this->m_sim_time), true
                );
                SPH_CUDA_CHECK(cudaGetLastError());
            }
            applyBoundaryTractionsAndObstaclesDevice(static_cast<RealType>(2.0 / 3.0) * dt);
        }
    }

    resolveKinematicSolidContactDevice(dt);

    if (this->m_cfg.enable_gas_splitting) {
        performGasParticleSplittingDevice();
    }

    this->m_sim_time += static_cast<double>(dt_f);
    this->m_step_count++;
    refreshDiagnosticsDevice();
}

// ============================================================================
// Auto-Synchronizing Const Host Queries (Seamless Host Inspection Parity)
// ============================================================================

template <typename RealType>
SPHGaugeSample3D SPHSolver3DCUDA<RealType>::sampleGauge3D(double gx, double gy, double gz) const {
    auto* self = const_cast<SPHSolver3DCUDA<RealType>*>(this);
    if (!m_host_synced) {
        self->syncToHost();
    }
    self->ensureHostSpatialHash();
    return SPHSolver3D<RealType>::sampleGauge3D(gx, gy, gz);
}

template <typename RealType>
void SPHSolver3DCUDA<RealType>::extractSlice3D(
    const std::string& axis, double offset, int res_u, int res_v,
    std::vector<float>& out_p, std::vector<float>& out_rho,
    std::vector<float>& out_vel, std::vector<float>& out_vm,
    std::vector<float>& out_dmg
) const {
    auto* self = const_cast<SPHSolver3DCUDA<RealType>*>(this);
    if (!m_host_synced) {
        self->syncToHost();
    }
    self->ensureHostSpatialHash();
    SPHSolver3D<RealType>::extractSlice3D(axis, offset, res_u, res_v, out_p, out_rho, out_vel, out_vm, out_dmg);
}

template <typename RealType>
MPMVTKSnapshot3D SPHSolver3DCUDA<RealType>::extractVTKSnapshot(
    bool has_vel, bool has_stress, bool has_strain,
    bool has_damage, bool has_temp, bool has_pressure,
    bool has_material_id, bool has_object_id,
    bool has_particle_density,
    const MPMVTKDiagFlags& diag
) const {
    if (!m_host_synced) {
        const_cast<SPHSolver3DCUDA<RealType>*>(this)->syncToHost();
    }
    return SPHSolver3D<RealType>::extractVTKSnapshot(
        has_vel, has_stress, has_strain, has_damage, has_temp, has_pressure,
        has_material_id, has_object_id, has_particle_density, diag
    );
}

template <typename RealType>
__global__ void packSPHTelemetry3DKernel(
    SPHDeviceView3D<RealType> view,
    uint32_t stride,
    uint32_t max_out_particles,
    uint32_t* __restrict__ out_count,
    float* __restrict__ out_buf
) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= view.count) return;
    const uint8_t fl = view.flags[i];
    if (!(fl & SPHParticleFlags::Active)) return;

    if (stride > 1u) {
        uint32_t h = view.uid[i] * 0x9E3779B1u;
        h ^= (h >> 16);
        if ((h % stride) != 0u) return;
    }

    const uint32_t slot = atomicAdd(out_count, 1u);
    if (slot >= max_out_particles) return;

    const float pr  = static_cast<float>(view.p[i]);
    const float s00 = static_cast<float>(view.sxx[i]) - pr;
    const float s11 = static_cast<float>(view.syy[i]) - pr;
    const float s22 = static_cast<float>(view.szz[i]) - pr;
    const float s01 = static_cast<float>(view.sxy[i]);
    const float s12 = static_cast<float>(view.syz[i]);
    const float s02 = static_cast<float>(view.szx[i]);
    const float dxy = s00 - s11, dyz = s11 - s22, dzx = s22 - s00;
    const float vm = sqrtf(fmaxf(0.0f, 0.5f * (dxy * dxy + dyz * dyz + dzx * dzx) + 3.0f * (s01 * s01 + s12 * s12 + s02 * s02)));

    const float vx = static_cast<float>(view.vx[i]);
    const float vy = static_cast<float>(view.vy[i]);
    const float vz = static_cast<float>(view.vz[i]);
    const float speed = sqrtf(vx * vx + vy * vy + vz * vz);

    const int oid = view.object_id[i];
    float den = 7850.0f;
    float ep_or_lam = static_cast<float>(view.eps_p[i]);
    if (oid >= 0 && oid < view.num_materials) {
        const MaterialTable3D& mt = view.materials[oid];
        den = mt.density;
        if (isEnergeticModel(mt.material_model)) ep_or_lam = static_cast<float>(view.lambda[i]);
    }

    auto packHalfDev = [](float val) -> uint16_t {
        const uint32_t x = __float_as_uint(val);
        const uint32_t sign = (x >> 16) & 0x8000u;
        const int exp = static_cast<int>((x >> 23) & 0xFFu) - 127 + 15;
        const uint32_t mant = x & 0x007FFFFFu;
        if (exp <= 0) return static_cast<uint16_t>(sign);
        if (exp == 0xFF - 127 + 15) return static_cast<uint16_t>(sign | 0x7C00u | (mant ? 0x0200u : 0u));
        if (exp > 30) return static_cast<uint16_t>(sign | 0x7BFFu);
        return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13));
    };

    const uint32_t word6 = static_cast<uint32_t>(packHalfDev(ep_or_lam)) | (static_cast<uint32_t>(packHalfDev(den)) << 16);
    const float dmg = fminf(fmaxf(static_cast<float>(view.damage[i]), 0.0f), 1.0f);
    const uint32_t dmg_u8 = static_cast<uint32_t>(dmg * 255.0f + 0.5f) & 0xFFu;
    const uint32_t obj_u7 = static_cast<uint32_t>(oid > 0 ? oid : 0) & 0x7Fu;
    const uint32_t fail_u1 = (fl & SPHParticleFlags::Failed) ? 0x80u : 0x00u;
    const uint32_t clus_u16 = static_cast<uint32_t>(view.contact_group[i] > 0 ? view.contact_group[i] : 0) & 0xFFFFu;
    const uint32_t word7 = dmg_u8 | ((obj_u7 | fail_u1) << 8) | (clus_u16 << 16);

    const size_t base = static_cast<size_t>(slot) * 8ULL;
    out_buf[base + 0] = static_cast<float>(view.x[i]);
    out_buf[base + 1] = static_cast<float>(view.y[i]);
    out_buf[base + 2] = static_cast<float>(view.z[i]);
    out_buf[base + 3] = vm;
    out_buf[base + 4] = pr;
    out_buf[base + 5] = speed;
    out_buf[base + 6] = __uint_as_float(word6);
    out_buf[base + 7] = __uint_as_float(word7);
}

template <typename RealType>
void SPHSolver3DCUDA<RealType>::extractTelemetryToHost(std::vector<float>& out_particles, int stride) const {
    out_particles.clear();
    const size_t N = this->m_soa.count;
    if (N == 0) return;
    if (!m_device_allocated) {
        SPHSolver3D<RealType>::extractTelemetryToHost(out_particles, stride);
        return;
    }

    constexpr size_t kMaxDefaultVisualParticles = 500000;
    uint32_t st = static_cast<uint32_t>(std::max(1, stride));
    if (st == 1u && N > kMaxDefaultVisualParticles) {
        st = static_cast<uint32_t>((N + kMaxDefaultVisualParticles - 1ULL) / kMaxDefaultVisualParticles);
    }
    const size_t max_out = std::min<size_t>(N, (N / st) + 65536ULL);
    const size_t req_floats = max_out * 8ULL;

    if (req_floats > m_telemetry_buf_floats || d_telemetry_buf == nullptr) {
        if (d_telemetry_buf != nullptr) {
            cudaFree(d_telemetry_buf);
            d_telemetry_buf = nullptr;
            m_telemetry_buf_floats = 0;
        }
        SPH_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_telemetry_buf), req_floats * sizeof(float)));
        m_telemetry_buf_floats = req_floats;
    }

    const_cast<SPHSolver3DCUDA<RealType>*>(this)->uploadMetadataIfDirty();
    SPH_CUDA_CHECK(cudaMemset(d_split_counter, 0, sizeof(uint32_t)));
    const uint32_t grid = static_cast<uint32_t>((N + SPH_CUDA_BLOCK - 1) / SPH_CUDA_BLOCK);
    auto view = SPH_MAKE_DEVICE_VIEW();
    packSPHTelemetry3DKernel<RealType><<<grid, SPH_CUDA_BLOCK>>>(
        view, st, static_cast<uint32_t>(max_out), d_split_counter, d_telemetry_buf
    );
    SPH_CUDA_CHECK(cudaGetLastError());

    uint32_t out_cnt = 0;
    SPH_CUDA_CHECK(cudaMemcpy(&out_cnt, d_split_counter, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    const size_t final_cnt = std::min<size_t>(static_cast<size_t>(out_cnt), max_out);
    if (final_cnt == 0) return;

    out_particles.resize(final_cnt * 8ULL);
    SPH_CUDA_CHECK(cudaMemcpy(out_particles.data(), d_telemetry_buf,
                              final_cnt * 8ULL * sizeof(float), cudaMemcpyDeviceToHost));
}

template <typename RealType>
void SPHSolver3DCUDA<RealType>::exportViewportParticles(
    std::vector<MPMParticle3D>& out_particles, int stride
) const {
    if (!m_host_synced) {
        const_cast<SPHSolver3DCUDA<RealType>*>(this)->syncToHost();
    }
    SPHSolver3D<RealType>::exportViewportParticles(out_particles, stride);
}

template <typename RealType>
void SPHSolver3DCUDA<RealType>::computeConservationTotals(
    double& total_mass, double mom[3], double& e_kin, double& e_int
) const {
    if (!m_host_synced) {
        const_cast<SPHSolver3DCUDA<RealType>*>(this)->syncToHost();
    }
    SPHSolver3D<RealType>::computeConservationTotals(total_mass, mom, e_kin, e_int);
}

template <typename RealType>
size_t SPHSolver3DCUDA<RealType>::getAllocatedVRAM() const {
    if (!m_device_allocated) return 0;
    return m_arena_bytes + m_rk_arena_bytes + m_barden_arena_bytes
         + m_mat_capacity * sizeof(MaterialTable3D)
         + m_box_capacity * sizeof(SPHRigidBoxObstacle3D)
         + m_telemetry_buf_floats * sizeof(float);
}

// Explicit template instantiations for FP32 and FP64
template class SPHSolver3DCUDA<float>;
template class SPHSolver3DCUDA<double>;

} // namespace Blast

#ifndef NESTED_CFD_PATCH_KERNELS_3D_CUH
#define NESTED_CFD_PATCH_KERNELS_3D_CUH

#include "nested_cfd_kernels_3d.cuh"
#include "cfd_solver_3d.hpp"
#include <stdexcept>
#include <string>

#define CHECK_NESTED_CUDA(call)                                                                      \
    do {                                                                                             \
        cudaError_t err__ = (call);                                                                  \
        if (err__ != cudaSuccess) {                                                                  \
            throw std::runtime_error(std::string("[NestedCUDA] ") + __FILE__ + ":" +                 \
                                     std::to_string(__LINE__) + " " + cudaGetErrorString(err__));    \
        }                                                                                            \
    } while (0)

namespace Blast {
namespace NestedGPU {

template <typename RealType, bool IsMultiMaterial>
struct NestedCellStateGPU {
    RealType rho{0}, ux{0}, uy{0}, uz{0}, p{0}, E{0};
    RealType alpha1{0}, alpha2{0}, arho1{0}, arho2{0};
};

__device__ inline void atomicMaxDoublePosGPU(unsigned long long* addr, double val) {
    if (!(val > 0.0)) return;
    unsigned long long val_bits = __double_as_longlong(val);
    unsigned long long old_bits = *addr, assumed;
    while (old_bits < val_bits) {
        assumed = old_bits;
        old_bits = atomicCAS(addr, assumed, val_bits);
    }
}

template <typename T>
__device__ inline T minmod_n(T a, T b) {
    if (a * b <= static_cast<T>(0)) return static_cast<T>(0);
    return (fabs(a) < fabs(b)) ? a : b;
}

template <typename T>
__device__ inline T vanleer_n(T a, T b) {
    if (a * b <= static_cast<T>(0)) return static_cast<T>(0);
    T aa = fabs(a), ab = fabs(b);
    T m = fmin(static_cast<T>(0.5) * (aa + ab), static_cast<T>(2.0) * fmin(aa, ab));
    return (a > static_cast<T>(0)) ? m : -m;
}

template <typename T>
__device__ inline T weno3_n(T vM1, T v0, T vP1) {
    T d0 = v0 - vM1, d1 = vP1 - v0;
    T b0 = d0 * d0, b1 = d1 * d1;
    T bs = fmax(b0, b1);
    if (bs > static_cast<T>(1e-12)) { b0 /= bs; b1 /= bs; }
    T eps = static_cast<T>(1e-6);
    T a0 = (static_cast<T>(1.0) / static_cast<T>(3.0)) / ((eps + b0) * (eps + b0));
    T a1 = (static_cast<T>(2.0) / static_cast<T>(3.0)) / ((eps + b1) * (eps + b1));
    T sa = a0 + a1;
    T w0 = (sa > static_cast<T>(1e-20)) ? (a0 / sa) : static_cast<T>(0.5);
    T w1 = static_cast<T>(1.0) - w0;
    return w0 * (v0 + static_cast<T>(0.5) * d0) + w1 * (v0 + static_cast<T>(0.5) * d1);
}

template <typename RealType>
__device__ inline bool thinc_reconstruct_n(
    RealType vM, RealType vC, RealType vP, RealType& vFaceL, RealType& vFaceR, RealType beta = (RealType)1.6
) {
    if (vC <= (RealType)1e-5) { vFaceL = (RealType)0.0; vFaceR = (RealType)0.0; return true; }
    if (vC >= (RealType)(1.0 - 1e-5)) { vFaceL = (RealType)1.0; vFaceR = (RealType)1.0; return true; }
    RealType dL = vC - vM, dR = vP - vC;
    if (dL * dR <= (RealType)0.0) return false;
    RealType theta = (dR > (RealType)0.0) ? (RealType)1.0 : (RealType)-1.0;
    RealType q = fmax((RealType)1e-5, fmin((RealType)(1.0 - 1e-5), (theta > (RealType)0.0) ? vC : ((RealType)1.0 - vC)));
    RealType exp_t = exp(beta * ((RealType)2.0 * q - (RealType)1.0));
    RealType cb = cosh(beta), sb = sinh(beta), tb = tanh(beta);
    RealType y = fmax((RealType)-0.999999, fmin((RealType)0.999999, (cb - exp_t) / sb));
    RealType a0 = fmax((RealType)0.0, fmin((RealType)1.0, (RealType)0.5 * ((RealType)1.0 - y)));
    RealType denom = (RealType)1.0 - y * tb;
    RealType t1mx = (fabs(denom) > (RealType)1e-7) ? ((tb - y) / denom) : (RealType)1.0;
    RealType a1 = fmax((RealType)0.0, fmin((RealType)1.0, (RealType)0.5 * ((RealType)1.0 + t1mx)));
    if (theta > (RealType)0.0) { vFaceL = a0; vFaceR = a1; }
    else { vFaceL = (RealType)1.0 - a0; vFaceR = (RealType)1.0 - a1; }
    return true;
}

template <typename RealType>
__device__ inline RealType bvd_thinc_pick_n(RealType dm1, RealType d0, RealType dp1, bool pick_left) {
    RealType dL_mc = vanleer_n(dm1, d0);
    RealType dR_mc = vanleer_n(d0, dp1);
    if (d0 == (RealType)0.0 || dm1 * d0 <= (RealType)0.0 || d0 * dp1 <= (RealType)0.0) {
        return pick_left ? dL_mc : dR_mc;
    }
    auto eval_b = [&](RealType b, RealType cb, RealType tb, RealType itb, RealType& dL_th, RealType& dR_th) -> bool {
        RealType cL = fmin(fmax(dm1 / (dm1 + d0), (RealType)1e-4), (RealType)1.0 - (RealType)1e-4);
        RealType AL = (exp(b * ((RealType)2.0 * cL - (RealType)1.0)) / cb - (RealType)1.0) * itb;
        RealType phi1 = (RealType)0.5 * ((RealType)1.0 + (tb + AL) / ((RealType)1.0 + tb * AL));
        RealType cR = fmin(fmax(d0 / (d0 + dp1), (RealType)1e-4), (RealType)1.0 - (RealType)1e-4);
        RealType AR = (exp(b * ((RealType)2.0 * cR - (RealType)1.0)) / cb - (RealType)1.0) * itb;
        RealType phi0 = (RealType)0.5 * ((RealType)1.0 + AR);
        RealType wL_th = -dm1 + (dm1 + d0) * phi1;
        RealType wR_th = (d0 + dp1) * phi0;
        RealType jump_th = wR_th - wL_th;
        RealType jump_mc = (d0 - (RealType)0.5 * dR_mc) - ((RealType)0.5 * dL_mc);
        if (jump_th * d0 >= (RealType)0.0 && fabs(jump_th) < fabs(jump_mc)) {
            dL_th = (RealType)2.0 * wL_th;
            dR_th = (RealType)2.0 * (d0 - wR_th);
            return true;
        }
        return false;
    };
    RealType dL_th = dL_mc, dR_th = dR_mc;
    if (eval_b((RealType)2.0, (RealType)3.7621956910836314, (RealType)0.9640275800758169, (RealType)1.0373147207275482, dL_th, dR_th))
        return pick_left ? dL_th : dR_th;
    if (eval_b((RealType)1.4, (RealType)2.1508984653931445, (RealType)0.8853516482022625, (RealType)1.1294947078279120, dL_th, dR_th))
        return pick_left ? dL_th : dR_th;
    return pick_left ? dL_mc : dR_mc;
}

// -----------------------------------------------------------------------------
// Exact Consistent EOS Evaluators (Single, Multi, Tait Water, 3-Zone Stratified)
// -----------------------------------------------------------------------------
template <bool IsMultiMaterial>
__device__ inline double evalTotalEnergyDoubleGPU(
    const GPUNestedPatchParams3D& P,
    double rho, double ux, double uy, double uz, double p,
    double a1, double a2, double ar1, double ar2, double z_eval
) {
    const double ke = 0.5 * rho * (ux * ux + uy * uy + uz * uz);
    const double z_dom_lo = P.root_zmin + 0.5 * (P.dx * static_cast<double>(P.cumulative_ratio));
    const double z_dom_hi = P.root_zmax - 0.5 * (P.dx * static_cast<double>(P.cumulative_ratio));
    const double a_he = IsMultiMaterial ? (a1 + a2) : 0.0;

    if (P.strat.enabled && a_he < 0.5) {
        const int zId = classifyStratifiedZoneExactGPU(P.strat, z_eval, z_dom_lo, z_dom_hi, a_he, rho);
        if (zId == 2) {
            const double gs = P.strat.soil_gamma > 0.0 ? P.strat.soil_gamma : 4.0;
            const double r0s = P.strat.soil_density > 0.0 ? P.strat.soil_density : 2000.0;
            const double c0s = P.strat.soil_c0 > 0.0 ? P.strat.soil_c0 : 2500.0;
            const double Bs = (r0s * c0s * c0s) / gs;
            return rho * energyIsentropicExactGPU(rho, Bs, gs, r0s, P.strat.p_atm) + ke;
        }
        if (zId == 1) {
            if (!IsMultiMaterial || (a_he < 1.0e-8 && P.tait.variant == TaitVariant::Isentropic)) {
                return rho * energyIsentropicExactGPU(rho, P.tait.B, P.tait.gamma, P.tait.rho0, P.tait.p0) + ke;
            }
            return MultiMat::getMixtureEnergyTait<double>(p, rho, a1, a2, ar1, ar2, P.tait, P.products, P.unreacted) + ke;
        }
    } else if (P.is_water && a_he < 0.5) {
        if constexpr (IsMultiMaterial) {
            return MultiMat::getMixtureEnergyTait<double>(p, rho, a1, a2, ar1, ar2, P.tait, P.products, P.unreacted) + ke;
        } else {
            return rho * TaitEOSWater::compute_energy_dispatcher(rho, p, P.tait) + ke;
        }
    }

    if constexpr (IsMultiMaterial) {
        return MultiMat::getMixtureEnergy<double>(p, rho, a1, a2, ar1, ar2, P.gamma, P.products, P.unreacted) + ke;
    } else {
        return p / (P.gamma - 1.0) + ke;
    }
}

template <bool IsMultiMaterial>
__device__ inline double evalPressureDoubleGPU(
    const GPUNestedPatchParams3D& P,
    double rho, double rhoux, double rhouy, double rhouz, double E,
    double a1, double a2, double ar1, double ar2, double z_eval
) {
    const double inv_rho = 1.0 / fmax(1.0e-12, rho);
    const double ke = 0.5 * (rhoux * rhoux + rhouy * rhouy + rhouz * rhouz) * inv_rho;
    const double e_int = E - ke;
    const double z_dom_lo = P.root_zmin + 0.5 * (P.dx * static_cast<double>(P.cumulative_ratio));
    const double z_dom_hi = P.root_zmax - 0.5 * (P.dx * static_cast<double>(P.cumulative_ratio));
    const double a_he = IsMultiMaterial ? (a1 + a2) : 0.0;

    if (P.strat.enabled && a_he < 0.5) {
        const int zId = classifyStratifiedZoneExactGPU(P.strat, z_eval, z_dom_lo, z_dom_hi, a_he, rho);
        if (zId == 2) {
            const double gs = P.strat.soil_gamma > 0.0 ? P.strat.soil_gamma : 4.0;
            const double r0s = P.strat.soil_density > 0.0 ? P.strat.soil_density : 2000.0;
            const double c0s = P.strat.soil_c0 > 0.0 ? P.strat.soil_c0 : 2500.0;
            const double Bs = (r0s * c0s * c0s) / gs;
            const double pcav = (P.strat.soil_p_cav != 0.0) ? P.strat.soil_p_cav : -1.0e5;
            return pressureIsentropicExactGPU(rho, Bs, gs, r0s, pcav, P.strat.p_atm);
        }
        if (zId == 1) {
            if (!IsMultiMaterial || (a_he < 1.0e-8 && P.tait.variant == TaitVariant::Isentropic)) {
                return pressureIsentropicExactGPU(rho, P.tait.B, P.tait.gamma, P.tait.rho0, P.tait.p_cav, P.tait.p0);
            }
            return MultiMat::getMixturePressureTait<double>(e_int, rho, a1, a2, ar1, ar2, P.tait, P.products, P.unreacted);
        }
    } else if (P.is_water && a_he < 0.5) {
        if constexpr (IsMultiMaterial) {
            return MultiMat::getMixturePressureTait<double>(e_int, rho, a1, a2, ar1, ar2, P.tait, P.products, P.unreacted);
        } else {
            return TaitEOSWater::compute_pressure_dispatcher(rho, e_int * inv_rho, P.tait);
        }
    }

    if constexpr (IsMultiMaterial) {
        return MultiMat::getMixturePressure<double>(e_int, rho, a1, a2, ar1, ar2, P.gamma, P.products, P.unreacted);
    } else {
        return e_int * (P.gamma - 1.0);
    }
}

template <typename RealType, bool IsMultiMaterial>
__device__ inline RealType evalSoundSpeedGPU(
    const GPUNestedPatchParams3D& P, const NestedCellStateGPU<RealType, IsMultiMaterial>& s, double z_eval
) {
    const double rho_d = fmax(1.0e-7, (double)s.rho);
    const double p_d = (double)s.p;
    const double a_he = IsMultiMaterial ? ((double)s.alpha1 + (double)s.alpha2) : 0.0;
    const double z_dom_lo = P.root_zmin + 0.5 * (P.dx * static_cast<double>(P.cumulative_ratio));
    const double z_dom_hi = P.root_zmax - 0.5 * (P.dx * static_cast<double>(P.cumulative_ratio));

    if (P.strat.enabled && a_he < 0.5) {
        const int zId = classifyStratifiedZoneExactGPU(P.strat, z_eval, z_dom_lo, z_dom_hi, a_he, rho_d);
        if (zId == 2) {
            const double gs = P.strat.soil_gamma > 0.0 ? P.strat.soil_gamma : 4.0;
            const double r0s = P.strat.soil_density > 0.0 ? P.strat.soil_density : 2000.0;
            const double c0s = P.strat.soil_c0 > 0.0 ? P.strat.soil_c0 : 2500.0;
            const double Bs = (r0s * c0s * c0s) / gs;
            return (RealType)TaitEOSWater::compute_sound_speed_isentropic(rho_d, Bs, gs, r0s);
        }
        if (zId == 1) {
            if (!IsMultiMaterial || a_he < 1.0e-8) {
                return (RealType)TaitEOSWater::compute_sound_speed_dispatcher(rho_d, p_d, P.tait, 0.0);
            }
            return MultiMat::getMixtureSoundSpeedTait<RealType>(
                s.p, (RealType)rho_d, s.alpha1, s.alpha2, s.arho1, s.arho2, P.tait, P.products, P.unreacted);
        }
    } else if (P.is_water) {
        if constexpr (IsMultiMaterial) {
            return MultiMat::getMixtureSoundSpeedTait<RealType>(
                s.p, (RealType)rho_d, s.alpha1, s.alpha2, s.arho1, s.arho2, P.tait, P.products, P.unreacted);
        } else {
            return (RealType)TaitEOSWater::compute_sound_speed_dispatcher(rho_d, p_d, P.tait, 0.0);
        }
    }

    if constexpr (IsMultiMaterial) {
        return MultiMat::getMixtureSoundSpeed<RealType>(
            s.p, (RealType)rho_d, s.alpha1, s.alpha2, s.arho1, s.arho2, (RealType)P.gamma, P.products, P.unreacted);
    } else {
        return sqrt((RealType)P.gamma * fmax((RealType)1e-7, s.p) / fmax((RealType)1e-6, s.rho));
    }
}

__device__ inline bool isSolidCellNestedGPU(
    const GPUNestedPatchParams3D& P, const GeometryTile3D* geom, int gx, int gy, int gz
) {
    if (!geom || !P.has_loaded_geom) return false;
    const int G = P.ghost_margin;
    if (G > 0) {
        if (P.touches_domain_bc[0] && gx < G) return P.bc[0] == 0;
        if (P.touches_domain_bc[1] && gx >= P.nx - G) return P.bc[1] == 0;
        if (P.touches_domain_bc[2] && gy < G) return P.bc[2] == 0;
        if (P.touches_domain_bc[3] && gy >= P.ny - G) return P.bc[3] == 0;
        if (P.touches_domain_bc[4] && gz < G) return P.bc[4] == 0;
        if (P.touches_domain_bc[5] && gz >= P.nz - G) return P.bc[5] == 0;
        if (gx < 0 || gx >= P.nx || gy < 0 || gy >= P.ny || gz < 0 || gz >= P.nz) return false;
    } else {
        if (gx < 0) return P.bc[0] == 0;
        if (gx >= P.nx) return P.bc[1] == 0;
        if (gy < 0) return P.bc[2] == 0;
        if (gy >= P.ny) return P.bc[3] == 0;
        if (gz < 0) return P.bc[4] == 0;
        if (gz >= P.nz) return P.bc[5] == 0;
    }
    int t = (gx >> 3) + (gy >> 3) * P.ntx + (gz >> 3) * P.ntx * P.nty;
    int c = (gx & 7) + ((gy & 7) << 3) + ((gz & 7) << 6);
    return geom[t].cells[c].is_boundary != 0;
}

template <typename RealType, bool IsMultiMaterial, typename TileType>
__device__ inline NestedCellStateGPU<RealType, IsMultiMaterial> sampleRawNestedGPU(
    const GPUNestedPatchParams3D& P, const TileType* states, int gx, int gy, int gz
) {
    bool rx = false, ry = false, rz = false;
    int orig_gz = gz;
    if (gx < 0) { if (P.bc[0] == 0) { gx = -gx - 1; rx = true; } else gx = 0; }
    else if (gx >= P.nx) { if (P.bc[1] == 0) { gx = 2 * P.nx - 1 - gx; rx = true; } else gx = P.nx - 1; }
    if (gy < 0) { if (P.bc[2] == 0) { gy = -gy - 1; ry = true; } else gy = 0; }
    else if (gy >= P.ny) { if (P.bc[3] == 0) { gy = 2 * P.ny - 1 - gy; ry = true; } else gy = P.ny - 1; }
    if (gz < 0) { if (P.bc[4] == 0) { gz = -gz - 1; rz = true; } else gz = 0; }
    else if (gz >= P.nz) { if (P.bc[5] == 0) { gz = 2 * P.nz - 1 - gz; rz = true; } else gz = P.nz - 1; }

    gx = max(0, min(P.nx - 1, gx));
    gy = max(0, min(P.ny - 1, gy));
    gz = max(0, min(P.nz - 1, gz));

    int t = (gx >> 3) + (gy >> 3) * P.ntx + (gz >> 3) * P.ntx * P.nty;
    int c = (gx & 7) + ((gy & 7) << 3) + ((gz & 7) << 6);
    const auto& tile = states[t];

    NestedCellStateGPU<RealType, IsMultiMaterial> s{};
    s.rho = tile.rho[c];
    s.ux  = rx ? -tile.ux[c] : tile.ux[c];
    s.uy  = ry ? -tile.uy[c] : tile.uy[c];
    s.uz  = rz ? -tile.uz[c] : tile.uz[c];
    s.p   = tile.p[c];
    if constexpr (IsMultiMaterial) {
        s.alpha1 = tile.alpha1[c];
        s.alpha2 = tile.alpha2[c];
        s.arho1  = tile.arho1[c];
        s.arho2  = tile.arho2[c];
    }

    if (P.strat.enabled && (orig_gz < 0 || orig_gz >= P.nz)) {
        const double z_src = P.zmin + (gz + 0.5) * P.dx;
        const double z_dst = P.zmin + (orig_gz + 0.5) * P.dx;
        double r0_s = 0.0, p0_s = 0.0, r0_d = 0.0, p0_d = 0.0;
        int zId_s = 0, zId_d = 0;
        evalDomainHydrostaticRefGPU(P, z_src, r0_s, p0_s, zId_s);
        evalDomainHydrostaticRefGPU(P, z_dst, r0_d, p0_d, zId_d);
        const double p_fl = (zId_d == 0) ? 1.0e-7 : (zId_d == 1 ? P.tait.p_cav : P.strat.soil_p_cav);
        s.p   = (RealType)fmax(p_fl, p0_d + ((double)s.p - p0_s));
        s.rho = (RealType)fmax(1.0e-7, r0_d + ((zId_d == zId_s) ? ((double)s.rho - r0_s) : 0.0));
    }
    return s;
}

template <typename RealType, bool IsMultiMaterial, typename TileType>
__device__ inline NestedCellStateGPU<RealType, IsMultiMaterial> sampleNestedIDWGPU(
    const GPUNestedPatchParams3D& P, const TileType* states, const GeometryTile3D* geom,
    int tx_v, int ty_v, int tz_v, int qx, int qy, int qz, int dir
) {
    if (!geom || !P.has_loaded_geom || !isSolidCellNestedGPU(P, geom, tx_v, ty_v, tz_v)) {
        return sampleRawNestedGPU<RealType, IsMultiMaterial, TileType>(P, states, tx_v, ty_v, tz_v);
    }
    NestedCellStateGPU<RealType, IsMultiMaterial> sg =
        sampleRawNestedGPU<RealType, IsMultiMaterial, TileType>(P, states, qx, qy, qz);
    if (dir == 0) sg.ux = -sg.ux;
    else if (dir == 1) sg.uy = -sg.uy;
    else sg.uz = -sg.uz;
    return sg;
}

// -----------------------------------------------------------------------------
// Face Reconstruction & Exact Riemann Fluxes + Hu-Adams-Shu Species Limiter
// -----------------------------------------------------------------------------
template <typename RealType, bool IsMultiMaterial, typename TileType>
__device__ inline void reconstructNestedFaceGPU(
    const GPUNestedPatchParams3D& P,
    const TileType* states,
    const GeometryTile3D* geom,
    int gx_R, int gy_R, int gz_R,
    int dir, int qx, int qy, int qz,
    bool force_first,
    NestedCellStateGPU<RealType, IsMultiMaterial>& sL,
    NestedCellStateGPU<RealType, IsMultiMaterial>& sR,
    bool force_char_bvd = false
) {
    const int dx_i = (dir == 0 ? 1 : 0), dy_i = (dir == 1 ? 1 : 0), dz_i = (dir == 2 ? 1 : 0);
    const int gx_L = gx_R - dx_i, gy_L = gy_R - dy_i, gz_L = gz_R - dz_i;

    auto sM2 = sampleNestedIDWGPU<RealType, IsMultiMaterial, TileType>(P, states, geom, gx_R - 2*dx_i, gy_R - 2*dy_i, gz_R - 2*dz_i, qx, qy, qz, dir);
    auto sM1 = sampleNestedIDWGPU<RealType, IsMultiMaterial, TileType>(P, states, geom, gx_L, gy_L, gz_L, qx, qy, qz, dir);
    auto sP0 = sampleNestedIDWGPU<RealType, IsMultiMaterial, TileType>(P, states, geom, gx_R, gy_R, gz_R, qx, qy, qz, dir);
    auto sP1 = sampleNestedIDWGPU<RealType, IsMultiMaterial, TileType>(P, states, geom, gx_R + dx_i, gy_R + dy_i, gz_R + dz_i, qx, qy, qz, dir);

    const double z_cL = P.zmin + (gz_L + 0.5) * P.dx;
    const double z_cR = P.zmin + (gz_R + 0.5) * P.dx;
    const int eff_order = force_first ? 1 : P.spatial_order;

    if (eff_order == 1) {
        sL = sM1;
        sR = sP0;
    } else if (!force_char_bvd && !IsMultiMaterial && sizeof(RealType) == 4 && !P.strat.enabled && !P.is_water && eff_order == 2) {
        auto rec_mm = [&](RealType vM2, RealType vM1, RealType vP0, RealType vP1, RealType& oL, RealType& oR) {
            oL = vM1 + (RealType)0.5 * minmod_n(vM1 - vM2, vP0 - vM1);
            oR = vP0 - (RealType)0.5 * minmod_n(vP0 - vM1, vP1 - vP0);
        };
        rec_mm(sM2.rho, sM1.rho, sP0.rho, sP1.rho, sL.rho, sR.rho);
        sL.rho = fmax((RealType)1e-7, sL.rho);
        sR.rho = fmax((RealType)1e-7, sR.rho);
        rec_mm(sM2.ux, sM1.ux, sP0.ux, sP1.ux, sL.ux, sR.ux);
        rec_mm(sM2.uy, sM1.uy, sP0.uy, sP1.uy, sL.uy, sR.uy);
        rec_mm(sM2.uz, sM1.uz, sP0.uz, sP1.uz, sL.uz, sR.uz);
        rec_mm(sM2.p,  sM1.p,  sP0.p,  sP1.p,  sL.p,  sR.p);
        sL.p = fmax((RealType)1e-7, sL.p);
        sR.p = fmax((RealType)1e-7, sR.p);
    } else if (!IsMultiMaterial && !P.strat.enabled && !P.is_water && eff_order == 2) {
        // Production CFDSolver3DCuda characteristic THINC-BVD reconstruction
        RealType unM2 = (dir == 0) ? sM2.ux : (dir == 1 ? sM2.uy : sM2.uz);
        RealType unM1 = (dir == 0) ? sM1.ux : (dir == 1 ? sM1.uy : sM1.uz);
        RealType unP0 = (dir == 0) ? sP0.ux : (dir == 1 ? sP0.uy : sP0.uz);
        RealType unP1 = (dir == 0) ? sP1.ux : (dir == 1 ? sP1.uy : sP1.uz);
        RealType ut1M2 = (dir == 0) ? sM2.uy : sM2.ux, ut1M1 = (dir == 0) ? sM1.uy : sM1.ux;
        RealType ut1P0 = (dir == 0) ? sP0.uy : sP0.ux, ut1P1 = (dir == 0) ? sP1.uy : sP1.ux;
        RealType ut2M2 = (dir == 2) ? sM2.uy : sM2.uz, ut2M1 = (dir == 2) ? sM1.uy : sM1.uz;
        RealType ut2P0 = (dir == 2) ? sP0.uy : sP0.uz, ut2P1 = (dir == 2) ? sP1.uy : sP1.uz;

        RealType gamma_r = (RealType)P.gamma;
        {
            RealType rhoL = fmax((RealType)1e-7, sM1.rho), pLc = fmax((RealType)1e-7, sM1.p);
            RealType cL = sqrt(gamma_r * pLc / rhoL), rcL = rhoL * cL, ic2 = (RealType)1.0 / (cL * cL);
            RealType dr1 = sM1.rho - sM2.rho, dr2 = sP0.rho - sM1.rho, dr3 = sP1.rho - sP0.rho;
            RealType du1 = unM1 - unM2, du2 = unP0 - unM1, du3 = unP1 - unP0;
            RealType dp1 = sM1.p - sM2.p, dp2 = sP0.p - sM1.p, dp3 = sP1.p - sP0.p;
            RealType dw1 = bvd_thinc_pick_n((RealType)0.5*(dp1 - rcL*du1), (RealType)0.5*(dp2 - rcL*du2), (RealType)0.5*(dp3 - rcL*du3), true);
            RealType dw2 = bvd_thinc_pick_n(dr1 - dp1*ic2, dr2 - dp2*ic2, dr3 - dp3*ic2, true);
            RealType dw3 = bvd_thinc_pick_n((RealType)0.5*(dp1 + rcL*du1), (RealType)0.5*(dp2 + rcL*du2), (RealType)0.5*(dp3 + rcL*du3), true);
            RealType dpp = dw1 + dw3, dun = (dw3 - dw1) / rcL, drh = dw2 + dpp * ic2;
            sL.p = fmax((RealType)1e-7, sM1.p + (RealType)0.5 * dpp);
            sL.rho = fmax((RealType)1e-7, sM1.rho + (RealType)0.5 * drh);
            RealType unL = unM1 + (RealType)0.5 * dun;
            RealType ut1L = ut1M1 + (RealType)0.5 * vanleer_n(ut1M1 - ut1M2, ut1P0 - ut1M1);
            RealType ut2L = ut2M1 + (RealType)0.5 * vanleer_n(ut2M1 - ut2M2, ut2P0 - ut2M1);
            if (dir == 0) { sL.ux = unL; sL.uy = ut1L; sL.uz = ut2L; }
            else if (dir == 1) { sL.ux = ut1L; sL.uy = unL; sL.uz = ut2L; }
            else { sL.ux = ut1L; sL.uy = ut2L; sL.uz = unL; }
        }
        {
            RealType rhoR = fmax((RealType)1e-7, sP0.rho), pRc = fmax((RealType)1e-7, sP0.p);
            RealType cR = sqrt(gamma_r * pRc / rhoR), rcR = rhoR * cR, ic2 = (RealType)1.0 / (cR * cR);
            RealType dr0 = sM1.rho - sM2.rho, dr1 = sP0.rho - sM1.rho, dr2 = sP1.rho - sP0.rho;
            RealType du0 = unM1 - unM2, du1 = unP0 - unM1, du2 = unP1 - unP0;
            RealType dp0 = sM1.p - sM2.p, dp1 = sP0.p - sM1.p, dp2 = sP1.p - sP0.p;
            RealType dw1 = bvd_thinc_pick_n((RealType)0.5*(dp0 - rcR*du0), (RealType)0.5*(dp1 - rcR*du1), (RealType)0.5*(dp2 - rcR*du2), false);
            RealType dw2 = bvd_thinc_pick_n(dr0 - dp0*ic2, dr1 - dp1*ic2, dr2 - dp2*ic2, false);
            RealType dw3 = bvd_thinc_pick_n((RealType)0.5*(dp0 + rcR*du0), (RealType)0.5*(dp1 + rcR*du1), (RealType)0.5*(dp2 + rcR*du2), false);
            RealType dpp = dw1 + dw3, dun = (dw3 - dw1) / rcR, drh = dw2 + dpp * ic2;
            sR.p = fmax((RealType)1e-7, sP0.p - (RealType)0.5 * dpp);
            sR.rho = fmax((RealType)1e-7, sP0.rho - (RealType)0.5 * drh);
            RealType unR = unP0 - (RealType)0.5 * dun;
            RealType ut1R = ut1P0 - (RealType)0.5 * vanleer_n(ut1P0 - ut1M1, ut1P1 - ut1P0);
            RealType ut2R = ut2P0 - (RealType)0.5 * vanleer_n(ut2P0 - ut2M1, ut2P1 - ut2P0);
            if (dir == 0) { sR.ux = unR; sR.uy = ut1R; sR.uz = ut2R; }
            else if (dir == 1) { sR.ux = ut1R; sR.uy = unR; sR.uz = ut2R; }
            else { sR.ux = ut1R; sR.uy = ut2R; sR.uz = unR; }
        }
    } else {
        auto rec_ch = [&](RealType vM2, RealType vM1, RealType vP0, RealType vP1, RealType& oL, RealType& oR) {
            if (eff_order == 3) {
                oL = weno3_n(vM2, vM1, vP0);
                oR = weno3_n(vP1, vP0, vM1);
            } else if (P.strat.enabled) {
                oL = vM1 + (RealType)0.5 * minmod_n(vM1 - vM2, vP0 - vM1);
                oR = vP0 - (RealType)0.5 * minmod_n(vP0 - vM1, vP1 - vP0);
            } else {
                oL = vM1 + (RealType)0.5 * vanleer_n(vM1 - vM2, vP0 - vM1);
                oR = vP0 - (RealType)0.5 * vanleer_n(vP0 - vM1, vP1 - vP0);
            }
        };
        rec_ch(sM2.ux, sM1.ux, sP0.ux, sP1.ux, sL.ux, sR.ux);
        rec_ch(sM2.uy, sM1.uy, sP0.uy, sP1.uy, sL.uy, sR.uy);
        rec_ch(sM2.uz, sM1.uz, sP0.uz, sP1.uz, sL.uz, sR.uz);
        rec_ch(sM2.p,  sM1.p,  sP0.p,  sP1.p,  sL.p,  sR.p);
        if (!P.strat.enabled) {
            sL.p = fmax((RealType)1e-7, sL.p);
            sR.p = fmax((RealType)1e-7, sR.p);
        }
        if constexpr (IsMultiMaterial) {
            auto rec_alpha = [&](RealType aM2, RealType aM1, RealType aP0, RealType aP1, RealType& aL, RealType& aR) {
                RealType pL = fmax((RealType)0.0, fmin((RealType)1.0, aM1 + (RealType)0.5 * minmod_n(aM1 - aM2, aP0 - aM1)));
                RealType pR = fmax((RealType)0.0, fmin((RealType)1.0, aP0 - (RealType)0.5 * minmod_n(aP0 - aM1, aP1 - aP0)));
                RealType tM_L, tM_R, tP_L, tP_R;
                bool okM = thinc_reconstruct_n(aM2, aM1, aP0, tM_L, tM_R, (RealType)1.6);
                bool okP = thinc_reconstruct_n(aM1, aP0, aP1, tP_L, tP_R, (RealType)1.6);
                RealType jp = fabs(pR - pL);
                RealType jt = fabs((okP ? tP_L : pR) - (okM ? tM_R : pL));
                aL = (okM && jt < jp) ? tM_R : pL;
                aR = (okP && jt < jp) ? tP_L : pR;
            };
            rec_alpha(sM2.alpha1, sM1.alpha1, sP0.alpha1, sP1.alpha1, sL.alpha1, sR.alpha1);
            rec_alpha(sM2.alpha2, sM1.alpha2, sP0.alpha2, sP1.alpha2, sL.alpha2, sR.alpha2);
            sL.alpha1 = fmax((RealType)0.0, fmin((RealType)1.0, sL.alpha1));
            sL.alpha2 = fmax((RealType)0.0, fmin((RealType)1.0 - sL.alpha1, sL.alpha2));
            sR.alpha1 = fmax((RealType)0.0, fmin((RealType)1.0, sR.alpha1));
            sR.alpha2 = fmax((RealType)0.0, fmin((RealType)1.0 - sR.alpha1, sR.alpha2));

            auto get_pd = [&](const NestedCellStateGPU<RealType, true>& c, RealType& r1, RealType& r2, RealType& r0) {
                r1 = (c.alpha1 > (RealType)1e-5) ? (c.arho1 / c.alpha1) : (RealType)P.products.rho0;
                r2 = (c.alpha2 > (RealType)1e-5) ? (c.arho2 / c.alpha2) : (RealType)P.unreacted.rho0;
                RealType a0 = (RealType)1.0 - c.alpha1 - c.alpha2;
                r0 = (a0 > (RealType)1e-5) ? fmax((RealType)1e-7, (c.rho - c.arho1 - c.arho2) / a0) : (RealType)P.ambient_rho;
            };
            RealType r1M2, r2M2, r0M2, r1M1, r2M1, r0M1, r1P0, r2P0, r0P0, r1P1, r2P1, r0P1;
            get_pd(sM2, r1M2, r2M2, r0M2); get_pd(sM1, r1M1, r2M1, r0M1);
            get_pd(sP0, r1P0, r2P0, r0P0); get_pd(sP1, r1P1, r2P1, r0P1);
            RealType r0L, r0R, r1L, r1R, r2L, r2R;
            rec_ch(r0M2, r0M1, r0P0, r0P1, r0L, r0R);
            rec_ch(r1M2, r1M1, r1P0, r1P1, r1L, r1R);
            rec_ch(r2M2, r2M1, r2P0, r2P1, r2L, r2R);
            r0L = fmax((RealType)1e-7, r0L); r0R = fmax((RealType)1e-7, r0R);
            r1L = fmax((RealType)1e-7, r1L); r1R = fmax((RealType)1e-7, r1R);
            r2L = fmax((RealType)1e-7, r2L); r2R = fmax((RealType)1e-7, r2R);
            sL.arho1 = sL.alpha1 * r1L; sL.arho2 = sL.alpha2 * r2L;
            sL.rho = fmax((RealType)1e-7, sL.arho1 + sL.arho2 + ((RealType)1.0 - sL.alpha1 - sL.alpha2) * r0L);
            sR.arho1 = sR.alpha1 * r1R; sR.arho2 = sR.alpha2 * r2R;
            sR.rho = fmax((RealType)1e-7, sR.arho1 + sR.arho2 + ((RealType)1.0 - sR.alpha1 - sR.alpha2) * r0R);
        } else {
            rec_ch(sM2.rho, sM1.rho, sP0.rho, sP1.rho, sL.rho, sR.rho);
            sL.rho = fmax((RealType)1e-7, sL.rho);
            sR.rho = fmax((RealType)1e-7, sR.rho);
        }
    }

    // Exact 3-Zone Well-Balanced Hydrostatic Z-Reconstruction (matches cfd_solver_3d.cpp:1472)
    if (P.strat.enabled && dir == 2) {
        const double z_dom_lo = P.root_zmin + 0.5 * (P.dx * static_cast<double>(P.cumulative_ratio));
        const double z_dom_hi = P.root_zmax - 0.5 * (P.dx * static_cast<double>(P.cumulative_ratio));
        const double z_LL = P.zmin + (gz_R - 2 + 0.5) * P.dx;
        const double z_RR = P.zmin + (gz_R + 1 + 0.5) * P.dx;
        const double z_fc = P.zmin + (double)gz_R * P.dx;
        double aLL = 0.0, aL = 0.0, aR = 0.0, aRR = 0.0;
        if constexpr (IsMultiMaterial) {
            aLL = (double)(sM2.alpha1 + sM2.alpha2); aL = (double)(sM1.alpha1 + sM1.alpha2);
            aR  = (double)(sP0.alpha1 + sP0.alpha2); aRR = (double)(sP1.alpha1 + sP1.alpha2);
        }
        const int zId_LL = classifyStratifiedZoneExactGPU(P.strat, z_LL, z_dom_lo, z_dom_hi, aLL, (double)sM2.rho);
        const int zId_L  = classifyStratifiedZoneExactGPU(P.strat, z_cL, z_dom_lo, z_dom_hi, aL,  (double)sM1.rho);
        const int zId_R  = classifyStratifiedZoneExactGPU(P.strat, z_cR, z_dom_lo, z_dom_hi, aR,  (double)sP0.rho);
        const int zId_RR = classifyStratifiedZoneExactGPU(P.strat, z_RR, z_dom_lo, z_dom_hi, aRR, (double)sP1.rho);
        if (zId_L != zId_R && (zId_L == 2 || zId_R == 2)) {
            sL.ux = sM1.ux; sL.uy = sM1.uy; sL.uz = sM1.uz;
            sR.ux = sP0.ux; sR.uy = sP0.uy; sR.uz = sP0.uz;
        }
        if (zId_L >= 0 && zId_L <= 2 && zId_R >= 0 && zId_R <= 2) {
            double p0_L = 0.0, r0_L = 0.0, p0_fL = 0.0, r0_fL = 0.0;
            evalStratifiedZoneRefExactGPU(P.strat, P.gravity_z, z_cL, zId_L, p0_L, r0_L);
            evalStratifiedZoneRefExactGPU(P.strat, P.gravity_z, z_fc, zId_L, p0_fL, r0_fL);
            double dp_wL = (double)sM1.p - p0_L, dr_wL = (double)sM1.rho - r0_L;
            if (eff_order >= 2 && zId_LL == zId_L && zId_R == zId_L) {
                double p0_LL = 0.0, r0_LL = 0.0, p0_RinL = 0.0, r0_RinL = 0.0;
                evalStratifiedZoneRefExactGPU(P.strat, P.gravity_z, z_LL, zId_L, p0_LL, r0_LL);
                evalStratifiedZoneRefExactGPU(P.strat, P.gravity_z, z_cR, zId_L, p0_RinL, r0_RinL);
                dp_wL += 0.5 * minmod_n<double>(dp_wL - ((double)sM2.p - p0_LL), ((double)sP0.p - p0_RinL) - dp_wL);
                dr_wL += 0.5 * minmod_n<double>(dr_wL - ((double)sM2.rho - r0_LL), ((double)sP0.rho - r0_RinL) - dr_wL);
            }
            double p0_R = 0.0, r0_R = 0.0, p0_fR = 0.0, r0_fR = 0.0;
            evalStratifiedZoneRefExactGPU(P.strat, P.gravity_z, z_cR, zId_R, p0_R, r0_R);
            evalStratifiedZoneRefExactGPU(P.strat, P.gravity_z, z_fc, zId_R, p0_fR, r0_fR);
            double dp_wR = (double)sP0.p - p0_R, dr_wR = (double)sP0.rho - r0_R;
            if (eff_order >= 2 && zId_L == zId_R && zId_RR == zId_R) {
                double p0_LinR = 0.0, r0_LinR = 0.0, p0_RR = 0.0, r0_RR = 0.0;
                evalStratifiedZoneRefExactGPU(P.strat, P.gravity_z, z_cL, zId_R, p0_LinR, r0_LinR);
                evalStratifiedZoneRefExactGPU(P.strat, P.gravity_z, z_RR, zId_R, p0_RR, r0_RR);
                dp_wR -= 0.5 * minmod_n<double>(dp_wR - ((double)sM1.p - p0_LinR), ((double)sP1.p - p0_RR) - dp_wR);
                dr_wR -= 0.5 * minmod_n<double>(dr_wR - ((double)sM1.rho - r0_LinR), ((double)sP1.rho - r0_RR) - dr_wR);
            }
            auto zp_fl = [&](int zId) { return zId == 0 ? 1.0e-7 : (zId == 1 ? P.tait.p_cav : P.strat.soil_p_cav); };
            sL.p = (RealType)fmax(zp_fl(zId_L), p0_fL + dp_wL);
            sR.p = (RealType)fmax(zp_fl(zId_R), p0_fR + dp_wR);
            if (aL < 1.0e-6) sL.rho = (RealType)fmax(1.0e-7, r0_fL + dr_wL);
            if (aR < 1.0e-6) sR.rho = (RealType)fmax(1.0e-7, r0_fR + dr_wR);
        }
    }

    if constexpr (IsMultiMaterial) {
        sL.E = (RealType)evalTotalEnergyDoubleGPU<true>(P, sL.rho, sL.ux, sL.uy, sL.uz, sL.p, sL.alpha1, sL.alpha2, sL.arho1, sL.arho2, z_cL);
        sR.E = (RealType)evalTotalEnergyDoubleGPU<true>(P, sR.rho, sR.ux, sR.uy, sR.uz, sR.p, sR.alpha1, sR.alpha2, sR.arho1, sR.arho2, z_cR);
    } else {
        sL.E = (RealType)evalTotalEnergyDoubleGPU<false>(P, sL.rho, sL.ux, sL.uy, sL.uz, sL.p, 0.0, 0.0, 0.0, 0.0, z_cL);
        sR.E = (RealType)evalTotalEnergyDoubleGPU<false>(P, sR.rho, sR.ux, sR.uy, sR.uz, sR.p, 0.0, 0.0, 0.0, 0.0, z_cR);
    }
}

template <typename RealType, bool IsMultiMaterial, typename PredTileT, typename OrigTileT>
__device__ inline void evalNestedFaceFluxGPU(
    const GPUNestedPatchParams3D& P,
    const PredTileT* states_pred,
    const OrigTileT* states_orig_n,
    const GeometryTile3D* geom,
    int gx_L, int gy_L, int gz_L,
    int gx_R, int gy_R, int gz_R,
    int dir, int qx, int qy, int qz,
    RealType dt_dx,
    RealType* flx
) {
    constexpr int NF = IsMultiMaterial ? 10 : 5;
    #pragma unroll
    for (int v = 0; v < NF; ++v) flx[v] = (RealType)0.0;

    const bool solid_L = isSolidCellNestedGPU(P, geom, gx_L, gy_L, gz_L);
    const bool solid_R = isSolidCellNestedGPU(P, geom, gx_R, gy_R, gz_R);
    if (solid_L && solid_R) return;

    if (solid_L || solid_R) {
        int fx = solid_L ? gx_R : gx_L, fy = solid_L ? gy_R : gy_L, fz = solid_L ? gz_R : gz_L;
        auto sf = sampleRawNestedGPU<RealType, IsMultiMaterial, PredTileT>(P, states_pred, fx, fy, fz);
        RealType vn_f = (dir == 0) ? sf.ux : (dir == 1 ? sf.uy : sf.uz);
        RealType n_out = solid_R ? (RealType)1.0 : (RealType)(-1.0);
        RealType v_rel = n_out * vn_f;
        RealType p_wall = sf.p;
        if (P.strat.enabled && dir == 2) {
            const double z_f = P.zmin + (fz + 0.5) * P.dx;
            const double z_w = P.zmin + (double)gz_R * P.dx;
            const double z_dom_lo = P.root_zmin + 0.5 * (P.dx * static_cast<double>(P.cumulative_ratio));
            const double z_dom_hi = P.root_zmax - 0.5 * (P.dx * static_cast<double>(P.cumulative_ratio));
            double a_f = 0.0;
            if constexpr (IsMultiMaterial) a_f = (double)(sf.alpha1 + sf.alpha2);
            int zId_f = classifyStratifiedZoneExactGPU(P.strat, z_f, z_dom_lo, z_dom_hi, a_f, (double)sf.rho);
            if (zId_f >= 0 && zId_f <= 2) {
                double p0_f = 0.0, r0_f = 0.0, p0_w = 0.0, r0_w = 0.0;
                evalStratifiedZoneRefExactGPU(P.strat, P.gravity_z, z_f, zId_f, p0_f, r0_f);
                evalStratifiedZoneRefExactGPU(P.strat, P.gravity_z, z_w, zId_f, p0_w, r0_w);
                p_wall += (RealType)(p0_w - p0_f);
            }
        } else if (P.has_gravity) {
            RealType g_dir = (dir == 0) ? (RealType)P.gravity_x : (dir == 1 ? (RealType)P.gravity_y : (RealType)P.gravity_z);
            p_wall += (RealType)0.5 * n_out * sf.rho * g_dir * (RealType)P.dx;
        }
        if (v_rel > (RealType)0.0) {
            RealType rho_f = fmax((RealType)1e-6, sf.rho);
            RealType c_f = evalSoundSpeedGPU<RealType, IsMultiMaterial>(P, sf, P.zmin + (fz + 0.5) * P.dx);
            RealType b_sh = (RealType)0.25 * ((RealType)P.gamma + (RealType)1.0) * v_rel;
            RealType w_s = b_sh + sqrt(b_sh * b_sh + c_f * c_f);
            p_wall += rho_f * w_s * v_rel;
        }
        flx[1 + dir] = p_wall;
        return;
    }

    int dx_i = (dir == 0 ? 1 : 0), dy_i = (dir == 1 ? 1 : 0), dz_i = (dir == 2 ? 1 : 0);
    bool force_first = isSolidCellNestedGPU(P, geom, gx_L - dx_i, gy_L - dy_i, gz_L - dz_i) ||
                       isSolidCellNestedGPU(P, geom, gx_R + dx_i, gy_R + dy_i, gz_R + dz_i);

    NestedCellStateGPU<RealType, IsMultiMaterial> sL{}, sR{};
    reconstructNestedFaceGPU<RealType, IsMultiMaterial, PredTileT>(
        P, states_pred, geom, gx_R, gy_R, gz_R, dir, qx, qy, qz, force_first, sL, sR);

    const double z_cL = P.zmin + (gz_L + 0.5) * P.dx;
    const double z_cR = P.zmin + (gz_R + 0.5) * P.dx;
    const RealType aL = evalSoundSpeedGPU<RealType, IsMultiMaterial>(P, sL, z_cL);
    const RealType aR = evalSoundSpeedGPU<RealType, IsMultiMaterial>(P, sR, z_cR);
    const RealType uL = (dir == 0) ? sL.ux : (dir == 1 ? sL.uy : sL.uz);
    const RealType uR = (dir == 0) ? sR.ux : (dir == 1 ? sR.uy : sR.uz);

    if (P.flux_scheme_id == 1) { // AUSM+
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
        bool is_large_density_jump = (P.strat.enabled || P.is_water) &&
                                     (sL.rho > (RealType)1.5 * sR.rho || sR.rho > (RealType)1.5 * sL.rho);
        if (is_large_density_jump) {
            RealType zL_ausm = fmax((RealType)1e-3, sL.rho * aL);
            RealType zR_ausm = fmax((RealType)1e-3, sR.rho * aR);
            rho_half = (RealType)2.0 * sL.rho * sR.rho / (sL.rho + sR.rho);
            p_half_unmod = (zR_ausm * sL.p + zL_ausm * sR.p) / (zL_ausm + zR_ausm);
        }
        RealType dp_wave = sR.p - sL.p;
        RealType p_scale = P.is_water ? (RealType)P.tait.B : fmin(sL.p, sR.p);
        RealType dp_rel = (p_scale > (RealType)1e-6) ? (fabs(dp_wave) / p_scale) : (RealType)0.0;
        RealType shock_sense = (dp_rel > (RealType)0.2) ? ((RealType)1.0 / ((RealType)1.0 + dp_rel * dp_rel)) : (RealType)1.0;
        RealType Kp = (RealType)0.25 * fa * shock_sense;
        RealType Ku = (RealType)0.75 * fa_Mo * shock_sense;
        if (is_large_density_jump || (dir == 2 && P.has_gravity && fabs(uL) < (RealType)1e-3 && fabs(uR) < (RealType)1e-3)) {
            Kp = (RealType)0.0;
            if (is_large_density_jump) Ku = (RealType)0.0;
        }
        RealType M_half = M_half_unmod - Kp * dp_wave / fmax((RealType)1e-6, rho_half * a_half * a_half);
        RealType p_half = P.strat.enabled
            ? (p_half_unmod - Ku * PpL * PmR * rho_half * a_half * (uR - uL))
            : fmax((RealType)0.0, p_half_unmod - Ku * PpL * PmR * rho_half * a_half * (uR - uL));
        RealType vn_f = M_half * a_half;
        const auto& upw = (M_half >= (RealType)0.0) ? sL : sR;
        flx[0] = vn_f * upw.rho;
        flx[1] = vn_f * upw.rho * upw.ux + (dir == 0 ? p_half : (RealType)0.0);
        flx[2] = vn_f * upw.rho * upw.uy + (dir == 1 ? p_half : (RealType)0.0);
        flx[3] = vn_f * upw.rho * upw.uz + (dir == 2 ? p_half : (RealType)0.0);
        flx[4] = vn_f * (upw.E + upw.p);
        if constexpr (IsMultiMaterial) {
            flx[5] = vn_f * upw.alpha1; flx[6] = vn_f * upw.alpha2;
            flx[7] = vn_f * upw.arho1;  flx[8] = vn_f * upw.arho2;
            flx[9] = vn_f;
        }
    } else { // Rusanov (and fallback)
        RealType s_max = fmax(fabs(uL) + aL, fabs(uR) + aR);
        flx[0] = (RealType)0.5 * (sL.rho * uL + sR.rho * uR - s_max * (sR.rho - sL.rho));
        flx[1] = (RealType)0.5 * ((sL.rho * uL * sL.ux + (dir == 0 ? sL.p : (RealType)0.0)) +
                                  (sR.rho * uR * sR.ux + (dir == 0 ? sR.p : (RealType)0.0)) -
                                  s_max * (sR.rho * sR.ux - sL.rho * sL.ux));
        flx[2] = (RealType)0.5 * ((sL.rho * uL * sL.uy + (dir == 1 ? sL.p : (RealType)0.0)) +
                                  (sR.rho * uR * sR.uy + (dir == 1 ? sR.p : (RealType)0.0)) -
                                  s_max * (sR.rho * sR.uy - sL.rho * sL.uy));
        flx[3] = (RealType)0.5 * ((sL.rho * uL * sL.uz + (dir == 2 ? sL.p : (RealType)0.0)) +
                                  (sR.rho * uR * sR.uz + (dir == 2 ? sR.p : (RealType)0.0)) -
                                  s_max * (sR.rho * sR.uz - sL.rho * sL.uz));
        flx[4] = (RealType)0.5 * (uL * (sL.E + sL.p) + uR * (sR.E + sR.p) - s_max * (sR.E - sL.E));
        if constexpr (IsMultiMaterial) {
            flx[5] = (RealType)0.5 * (sL.alpha1 * uL + sR.alpha1 * uR - s_max * (sR.alpha1 - sL.alpha1));
            flx[6] = (RealType)0.5 * (sL.alpha2 * uL + sR.alpha2 * uR - s_max * (sR.alpha2 - sL.alpha2));
            flx[7] = (RealType)0.5 * (sL.arho1  * uL + sR.arho1  * uR - s_max * (sR.arho1  - sL.arho1));
            flx[8] = (RealType)0.5 * (sL.arho2  * uL + sR.arho2  * uR - s_max * (sR.arho2  - sL.arho2));
            flx[9] = (RealType)0.5 * (uL + uR);
        }
    }

    // Scale-isolated Hu-Adams-Shu conservative species flux positivity limiter (matches cfd_solver_3d.cpp:1550)
    if constexpr (IsMultiMaterial) {
        auto sample_n = [&](int cx_i, int cy_i, int cz_i, double& rn, double& m0, double& m1, double& m2) {
            int cx = max(0, min(P.nx - 1, cx_i));
            int cy = max(0, min(P.ny - 1, cy_i));
            int cz = max(0, min(P.nz - 1, cz_i));
            int tn = (cx >> 3) + (cy >> 3) * P.ntx + (cz >> 3) * P.ntx * P.nty;
            int cn = (cx & 7) + ((cy & 7) << 3) + ((cz & 7) << 6);
            rn = fmax(1.0e-15, (double)states_orig_n[tn].rho[cn]);
            m1 = fmin(rn, fmax(0.0, (double)states_orig_n[tn].arho1[cn]));
            m2 = fmin(rn - m1, fmax(0.0, (double)states_orig_n[tn].arho2[cn]));
            m0 = fmax(0.0, rn - m1 - m2);
        };
        double rLn, m0L, m1L, m2L, rRn, m0R, m1R, m2R;
        sample_n(gx_L, gy_L, gz_L, rLn, m0L, m1L, m2L);
        sample_n(gx_R, gy_R, gz_R, rRn, m0R, m1R, m2R);

        const double dtdx_d = fmax(1.0e-30, (double)dt_dx);
        const double f_rho = (double)flx[0];
        const double f1_ho = (double)flx[7], f2_ho = (double)flx[8], f0_ho = f_rho - f1_ho - f2_ho;
        const double f1_up = (f_rho >= 0.0) ? (f_rho * (m1L / rLn)) : (f_rho * (m1R / rRn));
        const double f2_up = (f_rho >= 0.0) ? (f_rho * (m2L / rLn)) : (f_rho * (m2R / rRn));
        const double f0_up = f_rho - f1_up - f2_up;
        const double rate_L = fmax(0.16, fmax(0.0,  dtdx_d * f_rho / rLn)) / dtdx_d;
        const double rate_R = fmax(0.16, fmax(0.0, -dtdx_d * f_rho / rRn)) / dtdx_d;

        double th = 1.0;
        auto bnd = [&](double fh, double fu, double mL, double mR) {
            double fmax_v = rate_L * mL, fmin_v = -rate_R * mR;
            if (fh > fmax_v && fh > fu) th = fmin(th, fmax(0.0, (fmax_v - fu) / (fh - fu)));
            if (fh < fmin_v && fh < fu) th = fmin(th, fmax(0.0, (fmin_v - fu) / (fh - fu)));
        };
        bnd(f0_ho, f0_up, m0L, m0R);
        bnd(f1_ho, f1_up, m1L, m1R);
        bnd(f2_ho, f2_up, m2L, m2R);
        if (th < 1.0) {
            flx[7] = (RealType)(f1_up + th * (f1_ho - f1_up));
            flx[8] = (RealType)(f2_up + th * (f2_ho - f2_up));
        }
    }
}

} // namespace NestedGPU
} // namespace Blast

#endif // NESTED_CFD_PATCH_KERNELS_3D_CUH

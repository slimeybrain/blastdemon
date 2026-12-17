#ifndef SPH_SOLVER_3D_HPP
#define SPH_SOLVER_3D_HPP

#include "mpm_solver_3d.hpp"
#include "constitutive_concrete_models.hpp"
#include "materials/ConstitutiveSolids.hpp"
#include "constitutive_crest_davis.hpp"
#include "constitutive_jwl.hpp"
#include "constitutive_lee_tarver.hpp"
#include "constitutive_mixture.hpp"
#include "cfd_eos_water.hpp"
#include "VTKWriter.hpp"
#include "ImmersedBoundary.hpp"

#include <vector>
#include <string>
#include <cmath>
#include <cstdint>
#include <algorithm>
#include <memory>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define HD_SPH_FUNC __host__ __device__ inline
#else
#define HD_SPH_FUNC inline
#endif

namespace Blast {

// ============================================================================
// 3D Gamma-SPH ALE Enumerations & Configuration
// ============================================================================

enum class SPHKernelType : int {
    WendlandC2 = 0,   // Default: positive Fourier transform, zero pairing instability
    CubicSpline = 1,  // Classical Monaghan M4 cubic B-spline
    WendlandC4 = 2    // Higher-order C4 smooth Wendland kernel
};

enum class SPHFluxScheme : int {
    GammaRiemannHLLC = 0, // Default: 2nd-order MUSCL-HLLC + elastic/solid impedance Riemann + gamma stabilization
    AcousticRiemann  = 1, // Linearized impedance-weighted acoustic/elastic Riemann star state
    MonaghanAV       = 2  // Classical Monaghan alpha-beta artificial viscosity + artificial stress
};

enum class SPHGradientCorrection : int {
    RandlesLibersky = 0, // Default: O(h^2) renormalized 3x3 tensor B_i with singular-surface regularization
    None            = 1  // Uncorrected symmetric kernel gradient
};

enum class SPHTimeIntegrator : int {
    SymplecticLeapfrog = 0, // Default: 2nd-order Symplectic Kick-Drift-Kick Leapfrog (Directive 14)
    SSPRK2             = 1, // 2nd-order Strong-Stability-Preserving Heun / TVD-RK2
    RK3                = 2  // 3rd-order Strong-Stability-Preserving Shu-Osher TVD-RK3
};

enum class SPHALEMode : int {
    Inherit    = -1, // Per-object: inherit solver default
    ALEShift   = 0,  // Default: v0 = v + dv_shift (Fickian/Oger particle regularization + ALE convective fluxes)
    Lagrangian = 1,  // Pure Lagrangian: v0 = v (zero mass flux across moving particle control volumes)
    Eulerian   = 2,  // Pure Eulerian: v0 = 0 (stationary particle meshless finite volume HLLC)
    TotalLagrangianSolid = 3 // Reference-space TL-SPH for intact solids, auto-handoff to ALEShift when damage >= 1
};

struct SPHSolverConfig3D {
    SPHKernelType kernel_type{SPHKernelType::WendlandC2};
    SPHFluxScheme flux_scheme{SPHFluxScheme::GammaRiemannHLLC};
    SPHGradientCorrection gradient_correction{SPHGradientCorrection::RandlesLibersky};
    SPHTimeIntegrator time_integrator{SPHTimeIntegrator::SymplecticLeapfrog};
    SPHALEMode ale_mode{SPHALEMode::ALEShift};

    float h_factor{1.30f};              // h_0 = h_factor * dp (support radius R = 2 * h)
    float h_min_ratio{0.25f};           // Minimum h / h_0 clamp under extreme compression
    float h_max_ratio{16.0f};           // Maximum h / h_0 clamp (16x -> 4,096x volumetric gas expansion)
    float ale_shift_coeff{0.05f};       // Dimensionless Fickian shifting coefficient C_shift
    float gamma_stab{1.0f};             // Gamma-SPH nonlinear tensile & elastic shear wave stabilization weight
    float av_alpha{1.0f};               // Monaghan linear artificial viscosity alpha (used in MonaghanAV mode)
    float av_beta{2.0f};                // Monaghan quadratic artificial viscosity beta
    float muscl_Order{2.0f};            // 1.0 = 1st-order Godunov, 2.0 = 2nd-order Barth-Jespersen/Van Leer MUSCL

    // Multi-body contact & thermomechanics
    float contact_friction{0.20f};      // Coulomb friction coefficient mu between distinct contact groups
    float contact_stiffness{1.0f};      // Normal penalty / Riemann contact impedance multiplier
    bool enable_frictional_heating{false};
    bool enable_thermal_conduction{false};
    bool enable_impact_welding{false};
    float thermal_diffusivity{1.0e-5f}; // Default thermal diffusivity alpha_th = k / (rho * Cp) (m^2/s)

    // Non-local damage & failure/erosion safeguards
    bool smooth_plastic_strain{false};
    float nonlocal_radius{0.0f};
    bool enable_timestep_erosion{false};
    float timestep_erosion_factor{0.05f};

    // Large-scale gas expansion particle splitting
    bool enable_gas_splitting{false};
    float split_ratio{2.5f};            // Split expanding gas particle when h_i > split_ratio * h_0
    float split_capacity_factor{1.0f};  // Pre-allocated pool capacity multiplier (>= 1.0)
    int max_split_level{2};             // Max recursive octant split generations (0..3)

    // Hydrostatic / Geostatic initialization
    bool enable_hydrostatic_init{false};
    float ambient_pressure{0.0f};       // Ambient reference pressure p_0 (Pa)
    float hydrostatic_surface_z{0.0f};  // Free-surface elevation z_surf (m)

    // Spatial hash & Morton Z-order maintenance
    int morton_sort_interval{10};       // Resort particles in Z-order every K steps
    float cfl{0.40f};
};

struct SPHGaugeSample3D {
    double pressure{0.0};
    double density{0.0};
    double vx{0.0}, vy{0.0}, vz{0.0};
    double von_mises{0.0};
    double plastic_strain{0.0};
    double damage{0.0};
    double temperature{293.0};
    double internal_energy{0.0};
    bool valid{false};
};

struct SPHRigidBoxObstacle3D {
    float xmin{0.0f}, xmax{0.0f};
    float ymin{0.0f}, ymax{0.0f};
    float zmin{0.0f}, zmax{0.0f};
    float friction{0.0f};
};

// Particle bitflags packed into uint8_t flags
namespace SPHParticleFlags {
    constexpr uint8_t Active   = 1u << 0;
    constexpr uint8_t IsRigid  = 1u << 1;
    constexpr uint8_t IsFixed  = 1u << 2;
    constexpr uint8_t Failed   = 1u << 3;
    constexpr uint8_t SplitChild = 1u << 4;
    constexpr uint8_t SplitGenShift = 5u;
    constexpr uint8_t SplitGenMask  = 3u << SplitGenShift;
}

// ============================================================================
// Structure-of-Arrays (SoA) 3D Particle Container (CPU SIMD & GPU Coalesced)
// ============================================================================

template <typename RealType>
struct SPHParticleSoA3D {
    size_t count{0};
    size_t capacity{0};

    // Core Kinematics (12 reals)
    std::vector<RealType> x, y, z;
    std::vector<RealType> vx, vy, vz;
    std::vector<RealType> v0x, v0y, v0z; // ALE transport velocity
    std::vector<RealType> ax, ay, az;    // Acceleration (dv/dt) or momentum rate

    // Core Mass, Volume & Thermodynamics (10 reals)
    std::vector<RealType> mass;
    std::vector<RealType> vol;           // Current control volume V_i
    std::vector<RealType> vol0;          // Initial reference control volume V0_i
    std::vector<RealType> rho;           // Physical mass density m_i / V_i
    std::vector<RealType> p;             // Hydrostatic pressure (positive in compression)
    std::vector<RealType> e;             // Specific internal energy (J/kg)
    std::vector<RealType> dm_dt;         // ALE convective mass flux rate
    std::vector<RealType> de_dt;         // Specific internal / total energy rate
    std::vector<RealType> h;             // Adaptive smoothing length h_i
    std::vector<RealType> h0;            // Initial smoothing length h0_i
    std::vector<RealType> c_sound;       // Local bulk / longitudinal wave speed
    std::vector<RealType> omega_h;       // Springel-Hernquist grad-h correction factor

    // Cauchy Deviatoric Stress Tensor (6 reals: xx, yy, zz, xy, yz, zx)
    std::vector<RealType> sxx, syy, szz, sxy, syz, szx;

    // Damage, Plasticity, Thermal & Reactive Burn State (8 reals)
    std::vector<RealType> eps_p;         // Equivalent plastic strain
    std::vector<RealType> damage;        // Scalar damage D in [0, 1]
    std::vector<RealType> temperature;   // Temperature T (K)
    std::vector<RealType> lambda;        // Reactive burn fraction / cap parameter [0, 1]
    std::vector<RealType> t_arrival;     // Programmed detonation arrival time (s)
    std::vector<RealType> s_shock;       // Latched CREST shock entropy
    std::vector<RealType> weibull_factor;// Spatial microstructural Weibull flaw factor

    // Scratch / Per-Step Renormalization & MUSCL Gradients (pre-allocated, zero hot-path alloc)
    std::vector<RealType> B_inv;         // Symmetric 6-component Randles-Libersky B_i = M_i^(-1): xx, yy, zz, xy, yz, zx (6 * cap)
    std::vector<RealType> grad_p;        // 3 * cap (dp/dx, dp/dy, dp/dz)
    std::vector<RealType> grad_rho;      // 3 * cap
    std::vector<RealType> L_vel;         // 9 * cap continuum velocity gradient dv_a / dx_b
    std::vector<RealType> div_v0;        // cap: transport velocity divergence Tr(L_v0)
    std::vector<RealType> surf_normal;   // 4 * cap: outward unit surface normal {nx, ny, nz, confidence}
    std::vector<RealType> nbr_count;     // cap: neighbor diagnostic count / free-surface indicator

    // Lazy Optional Buffers (allocated ONLY if hyperelastic / TL-SPH / RK2-3 active)
    std::vector<RealType> F_def;         // 9 * cap total deformation gradient (only if hyperelastic / TL-SPH)
    std::vector<RealType> X0;            // 3 * cap reference coordinates (only if TL-SPH active)

    // Packed Metadata
    std::vector<uint32_t> uid;           // Persistent creation ID (invariant under Morton sort for zero-flicker decimation)
    std::vector<int32_t> object_id;
    std::vector<int32_t> contact_group;
    std::vector<int8_t>  ale_mode;
    std::vector<uint8_t> h_level;        // 0, 1, or 2 in 3-level spatial hash
    std::vector<uint8_t> flags;

    void allocate(size_t cap, bool need_F = false, bool need_TL = false, bool host_staging_only = false) {
        capacity = cap;
        auto res = [cap](auto& v, auto init_val) { v.assign(cap, init_val); };
        auto drop = [](auto& v) { v.clear(); v.shrink_to_fit(); };
        const RealType Z = static_cast<RealType>(0);
        const RealType ONE = static_cast<RealType>(1);

        res(x, Z); res(y, Z); res(z, Z);
        res(vx, Z); res(vy, Z); res(vz, Z);
        res(v0x, Z); res(v0y, Z); res(v0z, Z);

        res(mass, Z); res(vol, ONE); res(vol0, ONE); res(rho, ONE);
        res(p, Z); res(e, Z);
        res(h, ONE); res(h0, ONE); res(c_sound, ONE); res(omega_h, ONE);

        res(sxx, Z); res(syy, Z); res(szz, Z);
        res(sxy, Z); res(syz, Z); res(szx, Z);

        res(eps_p, Z); res(damage, Z); res(temperature, static_cast<RealType>(293.0));
        res(lambda, Z); res(t_arrival, static_cast<RealType>(1.0e10));
        res(s_shock, Z); res(weibull_factor, ONE);
        res(nbr_count, Z);

        if (host_staging_only) {
            drop(ax); drop(ay); drop(az);
            drop(dm_dt); drop(de_dt);
            drop(B_inv); drop(grad_p); drop(grad_rho); drop(L_vel); drop(div_v0); drop(surf_normal);
        } else {
            res(ax, Z); res(ay, Z); res(az, Z);
            res(dm_dt, Z); res(de_dt, Z);
            B_inv.assign(cap * 6ULL, Z);
            grad_p.assign(cap * 3ULL, Z);
            grad_rho.assign(cap * 3ULL, Z);
            L_vel.assign(cap * 9ULL, Z);
            div_v0.assign(cap, Z);
            surf_normal.assign(cap * 4ULL, Z);
        }

        if (need_F) {
            F_def.assign(cap * 9ULL, Z);
            for (size_t i = 0; i < cap; ++i) {
                F_def[i * 9 + 0] = ONE;
                F_def[i * 9 + 4] = ONE;
                F_def[i * 9 + 8] = ONE;
            }
        } else {
            drop(F_def);
        }
        if (need_TL) {
            X0.assign(cap * 3ULL, Z);
        } else {
            drop(X0);
        }

        uid.assign(cap, 0u);
        object_id.assign(cap, 0);
        contact_group.assign(cap, 0);
        ale_mode.assign(cap, static_cast<int8_t>(SPHALEMode::Inherit));
        h_level.assign(cap, 0);
        flags.assign(cap, 0);
    }
};

// ============================================================================
// Shared Host/Device (__host__ __device__) 3D Gamma-SPH ALE Math Kernels
// ============================================================================

namespace SPH3DMath {

constexpr double PI_D = 3.14159265358979323846;

HD_SPH_FUNC bool isReflectingWallBC(MPMBoundaryCondition3D bc) {
    return bc == MPMBoundaryCondition3D::Reflecting ||
           bc == MPMBoundaryCondition3D::FreeSlip ||
           bc == MPMBoundaryCondition3D::Sticky;
}

template <typename T>
HD_SPH_FUNC void reflectDeviatoricAxis(int axis, bool sticky_noslip, T& sxy, T& syz, T& szx) {
    if (sticky_noslip) return;
    if (axis == 0) {
        sxy = -sxy;
        szx = -szx;
    } else if (axis == 1) {
        sxy = -sxy;
        syz = -syz;
    } else {
        syz = -syz;
        szx = -szx;
    }
}

// Fast 64-bit spatial cell hash into power-of-two table [0, hash_mask]
HD_SPH_FUNC uint32_t hashCell3D(int32_t ix, int32_t iy, int32_t iz, uint32_t hash_mask) {
    const uint64_t ux = static_cast<uint64_t>(static_cast<uint32_t>(ix));
    const uint64_t uy = static_cast<uint64_t>(static_cast<uint32_t>(iy));
    const uint64_t uz = static_cast<uint64_t>(static_cast<uint32_t>(iz));
    uint64_t h = (ux * 73856093ULL) ^ (uy * 19349663ULL) ^ (uz * 83492791ULL);
    h ^= (h >> 30);
    h *= 0xbf58476d1ce4e5b9ULL;
    h ^= (h >> 27);
    return static_cast<uint32_t>(h) & hash_mask;
}

// Multi-Resolution Sparse Nodal Bardenhagen Contact Key & Hash Helpers
// Key layout (64 bits): [63:61] level (0..5), [60:44] ix+65536 (17b),
// [43:27] iy+65536 (17b), [26:10] iz+65536 (17b), [9:0] group (0..1022; 1023 = total node)
constexpr uint64_t kBardenEmptyKey = 0xFFFFFFFFFFFFFFFFULL;
constexpr uint32_t kBardenTotalGrp = 0x3FFu;

HD_SPH_FUNC uint64_t bardenNodeKey(uint32_t lv, int32_t ix, int32_t iy, int32_t iz, uint32_t grp) {
    const uint64_t u_lv = static_cast<uint64_t>(lv & 7u);
    const uint64_t u_x  = static_cast<uint64_t>(static_cast<uint32_t>(ix + 65536) & 0x1FFFFu);
    const uint64_t u_y  = static_cast<uint64_t>(static_cast<uint32_t>(iy + 65536) & 0x1FFFFu);
    const uint64_t u_z  = static_cast<uint64_t>(static_cast<uint32_t>(iz + 65536) & 0x1FFFFu);
    const uint64_t u_g  = static_cast<uint64_t>(grp & 0x3FFu);
    return (u_lv << 61) | (u_x << 44) | (u_y << 27) | (u_z << 10) | u_g;
}

HD_SPH_FUNC void bardenUnpackKey(uint64_t key, uint32_t& lv, int32_t& ix, int32_t& iy, int32_t& iz, uint32_t& grp) {
    lv  = static_cast<uint32_t>((key >> 61) & 7ULL);
    ix  = static_cast<int32_t>((key >> 44) & 0x1FFFFULL) - 65536;
    iy  = static_cast<int32_t>((key >> 27) & 0x1FFFFULL) - 65536;
    iz  = static_cast<int32_t>((key >> 10) & 0x1FFFFULL) - 65536;
    grp = static_cast<uint32_t>(key & 0x3FFULL);
}

HD_SPH_FUNC uint32_t bardenHashSlot(uint64_t key, uint32_t mask) {
    uint64_t h = key ^ (key >> 30);
    h *= 0xbf58476d1ce4e5b9ULL;
    h ^= (h >> 27);
    h *= 0x94d049bb133111ebULL;
    h ^= (h >> 31);
    return static_cast<uint32_t>(h) & mask;
}

template <typename T>
HD_SPH_FUNC uint32_t bardenLevelForSpacing(T dp_local, T dp_base) {
    if (dp_base <= static_cast<T>(1.0e-12)) return 0u;
    T dx_lv = dp_base;
    for (uint32_t lv = 0u; lv < 5u; ++lv) {
        if (dx_lv >= static_cast<T>(0.99) * dp_local) return lv;
        dx_lv *= static_cast<T>(2.0);
    }
    return 5u;
}

// Antisymmetric Continuum-Dominant Bardenhagen Pairwise Normal Regularization:
//   - Preserves classic normalize(g_a - g_b) on opposing continuum faces (g_a . g_b < 0, |g_a| ~ |g_b|).
//   - Suppresses spurious tangential normal tilt at 3-material triple junctions where a thin wedge apex
//     terminates tangentially along a continuous solid wall (g_sub orthogonal or parallel to g_dom),
//     preventing high tangential sliding speed from flipping (v_a - v_b) . n negative.
template <typename T>
HD_SPH_FUNC bool computeBardenPairNormal3D(
    T gax, T gay, T gaz,
    T gbx, T gby, T gbz,
    T& nx_out, T& ny_out, T& nz_out
) {
    const T ZERO = static_cast<T>(0.0);
    const T ONE  = static_cast<T>(1.0);
    const T TINY = static_cast<T>(1.0e-36);

    const T ga2 = gax * gax + gay * gay + gaz * gaz;
    const T gb2 = gbx * gbx + gby * gby + gbz * gbz;
    const bool a_dom = (ga2 >= gb2);
    const T sgn = a_dom ? ONE : -ONE;
    const T gdx = a_dom ? gax : gbx;
    const T gdy = a_dom ? gay : gby;
    const T gdz = a_dom ? gaz : gbz;
    const T gsx = a_dom ? gbx : gax;
    const T gsy = a_dom ? gby : gay;
    const T gsz = a_dom ? gbz : gaz;
    const T gd2 = a_dom ? ga2 : gb2;
    const T gs2 = a_dom ? gb2 : ga2;

    if (gd2 <= TINY) return false;
    const T gd = std::sqrt(gd2);
    const T inv_gd = ONE / gd;
    const T edx = gdx * inv_gd;
    const T edy = gdy * inv_gd;
    const T edz = gdz * inv_gd;

    if (gs2 <= TINY) {
        nx_out = sgn * edx;
        ny_out = sgn * edy;
        nz_out = sgn * edz;
        return true;
    }

    const T gs = std::sqrt(gs2);
    const T sub_opp = -(gsx * edx + gsy * edy + gsz * edz);
    const T sub_px  = -gsx - sub_opp * edx;
    const T sub_py  = -gsy - sub_opp * edy;
    const T sub_pz  = -gsz - sub_opp * edz;

    const T cos_opp = (sub_opp > ZERO) ? (sub_opp / gs) : ZERO;
    const T w_perp  = cos_opp * (gs2 / gd2);
    const T n_par   = gd + ((sub_opp > ZERO) ? sub_opp : ZERO);

    const T rx = n_par * edx + w_perp * sub_px;
    const T ry = n_par * edy + w_perp * sub_py;
    const T rz = n_par * edz + w_perp * sub_pz;
    const T r2 = rx * rx + ry * ry + rz * rz;
    if (r2 <= TINY) return false;
    const T inv_r = sgn / std::sqrt(r2);
    nx_out = rx * inv_r;
    ny_out = ry * inv_r;
    nz_out = rz * inv_r;
    return true;
}

// Multi-Group Nodal Bardenhagen Contact Projection (100% shared CPU & CUDA):
//   - K == 2 (n_pairs == 1): exact single-pass pairwise impulse.
//   - K >= 3 (3..6 materials meeting at a triple/quadruple junction): 4 sequential in-register Gauss-Seidel
//     half-space projections ordered heaviest-pair-first (m_eff descending), converging onto the simultaneous
//     non-penetration wedge extrusion velocity with exact linear momentum conservation and dKE <= 0.
template <typename T>
HD_SPH_FUNC void solveBardenNodeGroups3D(
    int K,
    const T* m_loc,
    const T* vth_loc,
    const T* vx_loc,
    const T* vy_loc,
    const T* vz_loc,
    const T* gx_loc,
    const T* gy_loc,
    const T* gz_loc,
    T stiff_fac,
    T mu_f,
    bool enable_fric_heat,
    T* dvx_out,
    T* dvy_out,
    T* dvz_out,
    T* de_out
) {
    const T ZERO = static_cast<T>(0.0);
    const T HALF = static_cast<T>(0.5);
    const T ONE  = static_cast<T>(1.0);

    for (int k = 0; k < K; ++k) {
        dvx_out[k] = ZERO;
        dvy_out[k] = ZERO;
        dvz_out[k] = ZERO;
        de_out[k]  = ZERO;
    }

    {
        // Original stable mass-weighted-degree pairwise Jacobi (identical to CUDA kernel inline solve).
        T deg_w[6]; int deg[6];
        for (int k = 0; k < K; ++k) { deg_w[k] = ZERO; deg[k] = 0; }
        for (int a = 0; a < K; ++a) {
            for (int b = a + 1; b < K; ++b) {
                const T vmin = (vth_loc[a] < vth_loc[b]) ? vth_loc[a] : vth_loc[b];
                const T vsum = vth_loc[a] + vth_loc[b];
                if (vmin <= static_cast<T>(0.035) || vsum <= static_cast<T>(0.52)) continue;
                const T nx = gx_loc[a] - gx_loc[b], ny = gy_loc[a] - gy_loc[b], nz = gz_loc[a] - gz_loc[b];
                if (nx * nx + ny * ny + nz * nz <= static_cast<T>(1.0e-36)) continue;
                const T vnr = (vx_loc[a] - vx_loc[b]) * nx + (vy_loc[a] - vy_loc[b]) * ny + (vz_loc[a] - vz_loc[b]) * nz;
                if (vnr > ZERO) {
                    const T inv_mab = ONE / (m_loc[a] + m_loc[b]);
                    deg[a]++; deg[b]++;
                    deg_w[a] += (static_cast<T>(2.0) * m_loc[b]) * inv_mab;
                    deg_w[b] += (static_cast<T>(2.0) * m_loc[a]) * inv_mab;
                }
            }
        }
        for (int a = 0; a < K; ++a) {
            if (deg[a] == 0) continue;
            for (int b = a + 1; b < K; ++b) {
                if (deg[b] == 0) continue;
                const T vmin = (vth_loc[a] < vth_loc[b]) ? vth_loc[a] : vth_loc[b];
                const T vsum = vth_loc[a] + vth_loc[b];
                if (vmin <= static_cast<T>(0.035) || vsum <= static_cast<T>(0.52)) continue;
                const T phi = (vsum >= static_cast<T>(0.72)) ? ONE : ((vsum - static_cast<T>(0.52)) / static_cast<T>(0.20));
                T nx = gx_loc[a] - gx_loc[b], ny = gy_loc[a] - gy_loc[b], nz = gz_loc[a] - gz_loc[b];
                const T n2 = nx * nx + ny * ny + nz * nz;
                if (n2 <= static_cast<T>(1.0e-36)) continue;
                const T inv_n = ONE / std::sqrt(n2);
                nx *= inv_n; ny *= inv_n; nz *= inv_n;
                const T rvx = vx_loc[a] - vx_loc[b], rvy = vy_loc[a] - vy_loc[b], rvz = vz_loc[a] - vz_loc[b];
                const T vn = rvx * nx + rvy * ny + rvz * nz;
                if (vn <= ZERO) continue;
                T ea = (deg[a] <= 1) ? ONE : deg_w[a]; if (deg[a] > 1) { if (ea < ONE) ea = ONE; if (ea > static_cast<T>(deg[a])) ea = static_cast<T>(deg[a]); }
                T eb = (deg[b] <= 1) ? ONE : deg_w[b]; if (deg[b] > 1) { if (eb < ONE) eb = ONE; if (eb > static_cast<T>(deg[b])) eb = static_cast<T>(deg[b]); }
                const T w_pair = phi / ((ea > eb) ? ea : eb);
                const T m_eff = (m_loc[a] * m_loc[b]) / (m_loc[a] + m_loc[b]);
                const T inv_ma = ONE / m_loc[a], inv_mb = ONE / m_loc[b];
                const T Jn = (w_pair * stiff_fac) * m_eff * vn;
                dvx_out[a] -= (Jn * inv_ma) * nx; dvy_out[a] -= (Jn * inv_ma) * ny; dvz_out[a] -= (Jn * inv_ma) * nz;
                dvx_out[b] += (Jn * inv_mb) * nx; dvy_out[b] += (Jn * inv_mb) * ny; dvz_out[b] += (Jn * inv_mb) * nz;
                if (mu_f > ZERO) {
                    const T vtx = rvx - vn * nx, vty = rvy - vn * ny, vtz = rvz - vn * nz;
                    const T vt = std::sqrt(vtx * vtx + vty * vty + vtz * vtz);
                    if (vt > static_cast<T>(1.0e-9)) {
                        const T ms = w_pair * m_eff * vt, cl = mu_f * Jn;
                        const T Jt = (ms < cl) ? ms : cl;
                        const T inv_vt = ONE / vt;
                        const T jta = (Jt * inv_ma) * inv_vt, jtb = (Jt * inv_mb) * inv_vt;
                        dvx_out[a] -= jta * vtx; dvy_out[a] -= jta * vty; dvz_out[a] -= jta * vtz;
                        dvx_out[b] += jtb * vtx; dvy_out[b] += jtb * vty; dvz_out[b] += jtb * vtz;
                        if (enable_fric_heat) {
                            const T q_f = HALF * Jt * vt;
                            de_out[a] += q_f * inv_ma; de_out[b] += q_f * inv_mb;
                        }
                    }
                }
            }
        }
        return;
    }

    int pair_a[15], pair_b[15];
    T pair_nx[15], pair_ny[15], pair_nz[15], pair_phi[15], pair_meff[15];
    int n_pairs = 0;

    for (int a = 0; a < K; ++a) {
        for (int b = a + 1; b < K; ++b) {
            const T vth_min = (vth_loc[a] < vth_loc[b]) ? vth_loc[a] : vth_loc[b];
            const T vth_sum = vth_loc[a] + vth_loc[b];
            if (vth_min <= static_cast<T>(0.035) || vth_sum <= static_cast<T>(0.52)) continue;
            T nx = gx_loc[a] - gx_loc[b];
            T ny = gy_loc[a] - gy_loc[b];
            T nz = gz_loc[a] - gz_loc[b];
            const T n2c = nx * nx + ny * ny + nz * nz;
            if (n2c <= static_cast<T>(1.0e-36)) continue;
            const T inv_nc = ONE / std::sqrt(n2c);
            nx *= inv_nc; ny *= inv_nc; nz *= inv_nc;
            const T phi_ov = (vth_sum >= static_cast<T>(0.72))
                ? ONE
                : ((vth_sum - static_cast<T>(0.52)) / static_cast<T>(0.20));
            const T m_eff = (m_loc[a] * m_loc[b]) / (m_loc[a] + m_loc[b]);

            int ins = n_pairs;
            while (ins > 0 && pair_meff[ins - 1] < m_eff) {
                pair_a[ins]    = pair_a[ins - 1];
                pair_b[ins]    = pair_b[ins - 1];
                pair_nx[ins]   = pair_nx[ins - 1];
                pair_ny[ins]   = pair_ny[ins - 1];
                pair_nz[ins]   = pair_nz[ins - 1];
                pair_phi[ins]  = pair_phi[ins - 1];
                pair_meff[ins] = pair_meff[ins - 1];
                --ins;
            }
            pair_a[ins]    = a;
            pair_b[ins]    = b;
            pair_nx[ins]   = nx;
            pair_ny[ins]   = ny;
            pair_nz[ins]   = nz;
            pair_phi[ins]  = phi_ov;
            pair_meff[ins] = m_eff;
            ++n_pairs;
        }
    }

    if (n_pairs == 0) return;

    T vx_cur[6], vy_cur[6], vz_cur[6], inv_m[6];
    for (int k = 0; k < K; ++k) {
        vx_cur[k] = vx_loc[k];
        vy_cur[k] = vy_loc[k];
        vz_cur[k] = vz_loc[k];
        inv_m[k]  = ONE / m_loc[k];
    }

    const int n_sweeps = (n_pairs > 1) ? 4 : 1;
    for (int sw = 0; sw < n_sweeps; ++sw) {
        bool any_active = false;
        for (int p = 0; p < n_pairs; ++p) {
            const int a = pair_a[p];
            const int b = pair_b[p];
            const T nx = pair_nx[p], ny = pair_ny[p], nz = pair_nz[p];
            const T rvx = vx_cur[a] - vx_cur[b];
            const T rvy = vy_cur[a] - vy_cur[b];
            const T rvz = vz_cur[a] - vz_cur[b];
            const T vn  = rvx * nx + rvy * ny + rvz * nz;
            if (vn <= ZERO) continue;
            any_active = true;

            const T phi_ov = pair_phi[p];
            T gain = phi_ov * stiff_fac;
            if (sw > 0 && gain > ONE) gain = ONE;
            const T m_eff = pair_meff[p];
            const T Jn = gain * m_eff * vn;
            const T inv_ma = inv_m[a];
            const T inv_mb = inv_m[b];

            vx_cur[a] -= (Jn * inv_ma) * nx;
            vy_cur[a] -= (Jn * inv_ma) * ny;
            vz_cur[a] -= (Jn * inv_ma) * nz;
            vx_cur[b] += (Jn * inv_mb) * nx;
            vy_cur[b] += (Jn * inv_mb) * ny;
            vz_cur[b] += (Jn * inv_mb) * nz;

            if (mu_f > ZERO) {
                const T vtx = rvx - vn * nx;
                const T vty = rvy - vn * ny;
                const T vtz = rvz - vn * nz;
                const T vt = std::sqrt(vtx * vtx + vty * vty + vtz * vtz);
                if (vt > static_cast<T>(1.0e-9)) {
                    const T max_stick = phi_ov * m_eff * vt;
                    const T coulomb   = mu_f * Jn;
                    const T Jt = (max_stick < coulomb) ? max_stick : coulomb;
                    const T inv_vt = ONE / vt;
                    const T jta = (Jt * inv_ma) * inv_vt;
                    const T jtb = (Jt * inv_mb) * inv_vt;
                    vx_cur[a] -= jta * vtx; vy_cur[a] -= jta * vty; vz_cur[a] -= jta * vtz;
                    vx_cur[b] += jtb * vtx; vy_cur[b] += jtb * vty; vz_cur[b] += jtb * vtz;
                    if (enable_fric_heat) {
                        const T vt_mid = vt - HALF * (Jt / m_eff);
                        const T q_f = HALF * Jt * ((vt_mid > ZERO) ? vt_mid : ZERO);
                        de_out[a] += q_f * inv_ma;
                        de_out[b] += q_f * inv_mb;
                    }
                }
            }
        }
        if (!any_active) break;
    }

    for (int k = 0; k < K; ++k) {
        dvx_out[k] = vx_cur[k] - vx_loc[k];
        dvy_out[k] = vy_cur[k] - vy_loc[k];
        dvz_out[k] = vz_cur[k] - vz_loc[k];
    }
}

// 63-bit Morton Z-order key (21 bits per axis, biased to positive coordinates)
HD_SPH_FUNC uint64_t expandBits21(uint32_t v) {
    uint64_t x = static_cast<uint64_t>(v & 0x1FFFFFu);
    x = (x | (x << 32)) & 0x1f00000000ffffULL;
    x = (x | (x << 16)) & 0x1f0000ff0000ffULL;
    x = (x | (x << 8))  & 0x100f00f00f00f00fULL;
    x = (x | (x << 4))  & 0x10c30c30c30c30c3ULL;
    x = (x | (x << 2))  & 0x1249249249249249ULL;
    return x;
}

HD_SPH_FUNC uint64_t mortonKey3D(int32_t ix, int32_t iy, int32_t iz) {
    const uint32_t bx = static_cast<uint32_t>(ix + 1048576) & 0x1FFFFFu;
    const uint32_t by = static_cast<uint32_t>(iy + 1048576) & 0x1FFFFFu;
    const uint32_t bz = static_cast<uint32_t>(iz + 1048576) & 0x1FFFFFu;
    return (expandBits21(bx) << 2) | (expandBits21(by) << 1) | expandBits21(bz);
}

// Determine hash level (0, 1, 2) from h_i relative to base h_base:
// L0: h <= 1.25 * h_base (cell size = 2 * h_base -> ~17.6 particles/cell, 8x fewer candidates than 4*h_base!)
// L1: 1.25 * h_base < h <= 5.0 * h_base (cell size = 8 * h_base)
// L2: h > 5.0 * h_base (cell size = max(16 * h_base, 2 * h_max))
template <typename T>
HD_SPH_FUNC uint8_t classifyHLevel(T h_i, T h_base) {
    if (h_i <= static_cast<T>(1.25) * h_base) return 0u;
    if (h_i <= static_cast<T>(5.0) * h_base) return 1u;
    return 2u;
}

template <typename T>
HD_SPH_FUNC T levelCellSize(uint8_t level, T h_base, T h_max_global) {
    if (level == 0u) return static_cast<T>(2.5) * h_base;
    if (level == 1u) return static_cast<T>(10.0) * h_base;
    const T c2 = static_cast<T>(2.0) * h_max_global;
    const T min_c2 = static_cast<T>(20.0) * h_base;
    return (c2 > min_c2) ? c2 : min_c2;
}

// Evaluate 3D SPH smoothing kernel W(r, h), radial derivative dW/dr, and (1/r)*(-dW/dr) >= 0.
// Support radius is strictly R_supp = 2 * h for all three kernels.
template <typename T>
HD_SPH_FUNC void evalKernel3D(T r, T h, SPHKernelType ktype, T& W_out, T& dWdr_out, T& inv_r_abs_dW_out, T& dWdh_out) {
    const T TWO = static_cast<T>(2.0);
    const T ZERO = static_cast<T>(0.0);
    const T R_supp = TWO * h;
    if (r >= R_supp || h <= static_cast<T>(1.0e-18)) {
        W_out = ZERO;
        dWdr_out = ZERO;
        inv_r_abs_dW_out = ZERO;
        dWdh_out = ZERO;
        return;
    }

    const T inv_h = static_cast<T>(1.0) / h;
    const T inv_h2 = inv_h * inv_h;
    const T inv_h3 = inv_h2 * inv_h;

    if (ktype == SPHKernelType::CubicSpline) {
        const T q = r * inv_h; // [0, 2)
        const T alpha = static_cast<T>(1.0 / PI_D) * inv_h3;
        if (q < static_cast<T>(1.0)) {
            W_out = alpha * (static_cast<T>(1.0) - static_cast<T>(1.5) * q * q + static_cast<T>(0.75) * q * q * q);
            const T coeff = alpha * inv_h2 * (static_cast<T>(3.0) - static_cast<T>(2.25) * q);
            inv_r_abs_dW_out = (coeff > ZERO) ? coeff : ZERO;
            dWdr_out = -inv_r_abs_dW_out * r;
        } else {
            const T t = TWO - q;
            W_out = alpha * static_cast<T>(0.25) * t * t * t;
            const T abs_dW = alpha * inv_h * static_cast<T>(0.75) * t * t;
            dWdr_out = -abs_dW;
            inv_r_abs_dW_out = (r > static_cast<T>(1.0e-12) * h) ? (abs_dW / r) : ZERO;
        }
    } else if (ktype == SPHKernelType::WendlandC4) {
        const T u = static_cast<T>(0.5) * r * inv_h; // [0, 1)
        const T alpha = static_cast<T>(495.0 / (256.0 * PI_D)) * inv_h3;
        const T omt = static_cast<T>(1.0) - u;
        const T omt2 = omt * omt;
        const T omt5 = omt2 * omt2 * omt;
        const T omt6 = omt5 * omt;
        W_out = alpha * omt6 * (static_cast<T>(1.0) + static_cast<T>(6.0) * u + static_cast<T>(35.0 / 3.0) * u * u);
        // -(1/r) dW/dr = alpha * (14 / (3 * h^2)) * (1 + 5*u) * (1 - u)^5
        inv_r_abs_dW_out = alpha * static_cast<T>(14.0 / 3.0) * inv_h2 * (static_cast<T>(1.0) + static_cast<T>(5.0) * u) * omt5;
        dWdr_out = -inv_r_abs_dW_out * r;
    } else {
        // Default: Wendland C2
        const T u = static_cast<T>(0.5) * r * inv_h; // [0, 1)
        const T alpha = static_cast<T>(21.0 / (16.0 * PI_D)) * inv_h3;
        const T omt = static_cast<T>(1.0) - u;
        const T omt3 = omt * omt * omt;
        const T omt4 = omt3 * omt;
        W_out = alpha * omt4 * (static_cast<T>(1.0) + static_cast<T>(4.0) * u);
        // -(1/r) dW/dr = alpha * (5 / h^2) * (1 - u)^3
        inv_r_abs_dW_out = alpha * static_cast<T>(5.0) * inv_h2 * omt3;
        dWdr_out = -inv_r_abs_dW_out * r;
    }

    // Exact dimensional scaling identity in 3D: dW/dh = -(3 * W + r * dW/dr) / h
    dWdh_out = -(static_cast<T>(3.0) * W_out + r * dWdr_out) * inv_h;
}

// Invert symmetric 3x3 Randles-Libersky moment matrix M = [m00, m11, m22, m01, m12, m20]
// with isotropic Tikhonov/free-surface fallback so thin sheets, jets, and isolated debris never blow up.
template <typename T>
HD_SPH_FUNC void invertSymmetric3x3Regularized(
    const T M[6], T nbr_sum, bool enable_correction, T B_out[6]
) {
    const T ZERO = static_cast<T>(0.0);
    const T ONE  = static_cast<T>(1.0);
    if (!enable_correction || nbr_sum < static_cast<T>(4.0)) {
        B_out[0] = ONE; B_out[1] = ONE; B_out[2] = ONE;
        B_out[3] = ZERO; B_out[4] = ZERO; B_out[5] = ZERO;
        return;
    }

    const T a00 = M[0], a11 = M[1], a22 = M[2];
    const T a01 = M[3], a12 = M[4], a02 = M[5];
    const T tr = a00 + a11 + a22;
    if (tr <= static_cast<T>(1.0e-12)) {
        B_out[0] = ONE; B_out[1] = ONE; B_out[2] = ONE;
        B_out[3] = ZERO; B_out[4] = ZERO; B_out[5] = ZERO;
        return;
    }

    // Smooth condition-number & neighbor-deficit Tikhonov regularization (zero effect on well-conditioned interior stencils)
    const T scale = tr / static_cast<T>(3.0);
    const T ref_scale3 = scale * scale * scale;
    const T det_raw = a00 * (a11 * a22 - a12 * a12)
                    - a01 * (a01 * a22 - a02 * a12)
                    + a02 * (a01 * a12 - a02 * a11);
    const T q_cond = (ref_scale3 > static_cast<T>(1.0e-36) && det_raw > ZERO)
                   ? (det_raw / ref_scale3) : ZERO;
    const T w_nbr  = (nbr_sum < static_cast<T>(8.0))
                   ? (static_cast<T>(8.0) - nbr_sum) / static_cast<T>(8.0) : ZERO;
    const T q_thr  = static_cast<T>(1.0e-5) + static_cast<T>(0.005) * w_nbr;
    const T w_cond = (q_cond < q_thr) ? (q_thr - q_cond) / q_thr : ZERO;
    const T eps_reg = scale * (static_cast<T>(1.0e-8) + static_cast<T>(0.01) * w_nbr + static_cast<T>(0.10) * w_cond);

    const T m00 = a00 + eps_reg;
    const T m11 = a11 + eps_reg;
    const T m22 = a22 + eps_reg;

    const T c00 = m11 * m22 - a12 * a12;
    const T c11 = m00 * m22 - a02 * a02;
    const T c22 = m00 * m11 - a01 * a01;
    const T c01 = a02 * a12 - a01 * m22;
    const T c12 = a01 * a02 - m00 * a12;
    const T c02 = a01 * a12 - m11 * a02;

    const T det = m00 * c00 + a01 * c01 + a02 * c02;
    if (det <= static_cast<T>(1.0e-6) * ref_scale3 || !(det == det)) {
        B_out[0] = ONE; B_out[1] = ONE; B_out[2] = ONE;
        B_out[3] = ZERO; B_out[4] = ZERO; B_out[5] = ZERO;
        return;
    }

    const T inv_det = ONE / det;
    B_out[0] = c00 * inv_det;
    B_out[1] = c11 * inv_det;
    B_out[2] = c22 * inv_det;
    B_out[3] = c01 * inv_det;
    B_out[4] = c12 * inv_det;
    B_out[5] = c02 * inv_det;

    // Retain 1st-order completeness on intact surfaces & thin conical shells (tr(B) <= 64)
    // so rigid-body spin produces zero spurious strain rate D, while capping >100x singular blowups.
    const T w_well = std::clamp(q_cond / q_thr, ZERO, ONE);
    const T b_tr = B_out[0] + B_out[1] + B_out[2];
    const T b_tr_cap = (nbr_sum >= static_cast<T>(8.0)) ? static_cast<T>(64.0) : static_cast<T>(32.0);
    const bool valid_diag = (B_out[0] > ZERO && B_out[1] > ZERO && B_out[2] > ZERO);
    const T w_tr = (valid_diag)
                 ? ((b_tr > b_tr_cap) ? (b_tr_cap / b_tr) : ONE)
                 : ZERO;
    const T blend = w_well * w_tr;
    if (blend < ONE) {
        B_out[0] = ONE + blend * (B_out[0] - ONE);
        B_out[1] = ONE + blend * (B_out[1] - ONE);
        B_out[2] = ONE + blend * (B_out[2] - ONE);
        B_out[3] *= blend;
        B_out[4] *= blend;
        B_out[5] *= blend;
    }
}

template <typename T>
HD_SPH_FUNC void mulSym3x3Vec(const T B[6], T vx, T vy, T vz, T& ox, T& oy, T& oz) {
    ox = B[0] * vx + B[3] * vy + B[5] * vz;
    oy = B[3] * vx + B[1] * vy + B[4] * vz;
    oz = B[5] * vx + B[4] * vy + B[2] * vz;
}

// Van Leer / Minmod smooth slope limiter for 2nd-order MUSCL reconstruction
template <typename T>
HD_SPH_FUNC T minmodLimiter(T a, T b) {
    if (a * b <= static_cast<T>(0.0)) return static_cast<T>(0.0);
    return (std::abs(a) < std::abs(b)) ? a : b;
}

// ============================================================================
// Reactive burn (CREST / Lee-Tarver): three-pillar model shared with the MPM solver
//   Pillar 1: unreacted solid EOS  (Mie-Gruneisen / Davis solid / unreacted JWL / AWE finite-strain)
//   Pillar 2: kinetics             (CREST entropy [Davis or AWE 2-stage] / Lee-Tarver I&G, Heun substeps)
//   Pillar 3: product EOS          (JWL / Davis products) + mixture closure (linear / p-equilibrium / p-T)
// Energy convention (identical to MPM): e_int is total specific energy from the initial state,
// e_th = e_int - lambda*q is the unreacted-phase thermal energy, e_prod = e_th + q the product-phase energy.
// All thermodynamics are evaluated in double (stiff p^y, p^z rates and exponentials).
// ============================================================================
struct ReactiveSel3D {
    bool crest{false}, lt{false}, awe{false};
    bool davis_solid{false}, davis_prod{false}, jwl_react{false}, thermal{false};
};

HD_SPH_FUNC ReactiveSel3D selectReactiveModel(const MaterialTable3D& mat) {
    ReactiveSel3D s;
    s.crest = (mat.burn_model == ReactionKinetics::CRESTEntropy) ||
              (mat.material_model == MPMMaterialModel::CRESTReactiveBurn && mat.burn_model != ReactionKinetics::LeeTarverODE);
    s.lt = (mat.burn_model == ReactionKinetics::LeeTarverODE) ||
           (mat.material_model == MPMMaterialModel::LeeTarverIgnitionGrowth && mat.burn_model != ReactionKinetics::CRESTEntropy);
    if (s.crest && s.lt) s.lt = false; // an explicit CREST selection wins (same precedence as MPM)
    s.awe = s.crest && mat.crest_awe_c0 > 0.0f;
    s.davis_solid = (mat.solid_model == SolidReactantEOS::DavisSolid) ||
                    (mat.material_model == MPMMaterialModel::CRESTReactiveBurn);
    s.davis_prod = !s.awe && ((mat.product_model == DetonationProductEOS::DavisProduct) ||
                              (mat.material_model == MPMMaterialModel::CRESTReactiveBurn));
    s.jwl_react = (mat.solid_model == SolidReactantEOS::JWLReactant);
    s.thermal = s.lt && s.jwl_react && !s.awe && !s.davis_prod &&
                mat.mixture_rule == static_cast<int>(Mixture::Rule::PressureEquilibrium) && mat.jwlp_Cv > 0.0f;
    return s;
}

HD_SPH_FUNC double reactiveHeat(const MaterialTable3D& mat, const ReactiveSel3D& s) {
    return static_cast<double>(s.davis_prod ? mat.davis_q_det : mat.detonation_energy);
}

HD_SPH_FUNC double reactiveRhoRef(const MaterialTable3D& mat, const ReactiveSel3D& s) {
    return static_cast<double>((mat.density > 10.0f) ? mat.density : (s.davis_solid ? mat.davis_rho0 : 1630.0f));
}

HD_SPH_FUNC CrestDavis::CRESTSolidParams makeAWESolidParams(const MaterialTable3D& mat) {
    const double rho0s = static_cast<double>((mat.davis_rho0 > 0.0f) ? mat.davis_rho0 : mat.density);
    CrestDavis::CRESTSolidParams q{};
    q.rho0 = mat.density; q.rho0s = rho0s; q.K0s = mat.crest_awe_K0s; q.Ed = mat.detonation_energy;
    q.A1 = mat.crest_awe_A1; q.A2 = mat.crest_awe_A2; q.A3 = mat.crest_awe_A3;
    q.B1 = mat.crest_awe_B1; q.B2 = mat.crest_awe_B2; q.B3 = mat.crest_awe_B3;
    q.fc = mat.crest_awe_fc; q.delta = mat.crest_awe_delta;
    q.Gamma1 = mat.crest_awe_Gamma1; q.Gamma2 = mat.crest_awe_Gamma2;
    q.gamma00 = mat.crest_awe_gamma00; q.m = mat.crest_awe_m;
    return q;
}

// Unreacted-phase pressure at relative volume v and thermal energy e_th.
HD_SPH_FUNC double reactiveSolidPressure(const MaterialTable3D& mat, const ReactiveSel3D& s,
                                         const CrestDavis::CRESTSolidParams& awe_q, double v, double e_th) {
    if (s.awe) return CrestDavis::computeCRESTSolidPressure(v, (e_th > 0.0 ? e_th : 0.0), awe_q);
    if (s.jwl_react)
        return JWL::computeJWLReactantPressure<double>(v, e_th, mat.jwlr_A, mat.jwlr_B, mat.jwlr_R1, mat.jwlr_R2,
                                                       mat.jwlr_omega, mat.jwlr_Cv, mat.jwlr_T0, mat.density);
    if (s.davis_solid)
        return CrestDavis::computeDavisReactantPressure<double>(v, e_th, mat.davis_c0, mat.davis_s1, mat.davis_gamma0,
                                                                mat.davis_cv, mat.davis_t0, mat.davis_rho0);
    return JWL::computeSolidReactantPressure<double>(v, e_th, mat.mg_c0, mat.mg_s, mat.mg_gamma0, mat.density);
}

// Detonation-product pressure at relative volume v and product-phase energy e_prod.
HD_SPH_FUNC double reactiveProductPressure(const MaterialTable3D& mat, const ReactiveSel3D& s,
                                           const CrestDavis::CRESTSolidParams& awe_q, double v, double e_prod) {
    if (s.awe) {
        const double vtmd = awe_q.rho0s / static_cast<double>(mat.density);
        return JWL::computeJWLProductPressure<double>(v * vtmd, e_prod, mat.jwl_A, mat.jwl_B, mat.jwl_R1, mat.jwl_R2,
                                                      mat.jwl_omega, awe_q.rho0s);
    }
    if (s.davis_prod)
        return CrestDavis::computeDavisProductPressure<double>(v, e_prod, mat.davis_a, mat.davis_b, mat.davis_k,
                                                               mat.davis_vc, mat.davis_pc, mat.davis_q_det, mat.davis_rho0);
    return JWL::computeJWLProductPressure<double>(v, e_prod, mat.jwl_A, mat.jwl_B, mat.jwl_R1, mat.jwl_R2,
                                                  mat.jwl_omega, mat.density);
}

struct ReactiveEval3D { double p, c, T; };

// Mixture pressure, sound speed and temperature for relative volume v_rel (= rho_ref / rho).
HD_SPH_FUNC ReactiveEval3D evalReactiveMixture3D(const MaterialTable3D& mat, const ReactiveSel3D& s,
                                                 double v_rel, double e_int, double lam) {
    const double q_heat = reactiveHeat(mat, s);
    const double rho_ref = reactiveRhoRef(mat, s);
    const double V = (v_rel > 0.02) ? v_rel : 0.02;
    const double e_th = e_int - lam * q_heat;
    const double e_prod = e_th + q_heat;
    const CrestDavis::CRESTSolidParams awe_q = s.awe ? makeAWESolidParams(mat) : CrestDavis::CRESTSolidParams{};

    const Mixture::Rule rule = s.lt ? static_cast<Mixture::Rule>(mat.mixture_rule) : Mixture::Rule::LinearBlend;
    Mixture::Result mix{};
    if (s.thermal) {
        const Mixture::ThermalParams tp{mat.jwlr_A, mat.jwlr_B, mat.jwlr_R1, mat.jwlr_R2, mat.jwlr_omega, mat.jwlr_Cv, mat.jwlr_T0,
                                        mat.jwl_A, mat.jwl_B, mat.jwl_R1, mat.jwl_R2, mat.jwl_omega, mat.jwlp_Cv,
                                        static_cast<double>(mat.detonation_energy) * mat.density, mat.density};
        mix = Mixture::thermalMixture(V, lam, e_th, tp);
    } else {
        mix = Mixture::mixturePressure(rule, V, lam,
            [&](double v) { return reactiveSolidPressure(mat, s, awe_q, v, e_th); },
            [&](double v) { return reactiveProductPressure(mat, s, awe_q, v, e_prod); });
    }

    ReactiveEval3D out{};
    out.p = (mix.p == mix.p) ? mix.p : 0.0; // NaN guard only; tension is physical and is not clipped
    const double p_prod = reactiveProductPressure(mat, s, awe_q, mix.v_p, e_prod);

    double c_solid;
    if (s.jwl_react)
        c_solid = JWL::computeJWLReactantSoundSpeed<double>(V, e_th, mat.jwlr_A, mat.jwlr_B, mat.jwlr_R1, mat.jwlr_R2,
                                                            mat.jwlr_omega, mat.jwlr_Cv, mat.jwlr_T0, mat.density);
    else if (s.awe) c_solid = std::sqrt(std::max(1.0e6, awe_q.K0s / std::max(1.0, awe_q.rho0s)));
    else if (s.davis_solid) c_solid = (mat.davis_c0 > 100.0f) ? mat.davis_c0 : 2500.0;
    else c_solid = (mat.mg_c0 > 100.0f) ? mat.mg_c0 : 2500.0;

    double c_prod;
    if (s.davis_prod) {
        const double gam = static_cast<double>(mat.davis_k) + 1.0;
        c_prod = std::sqrt(std::max(1.0e4, gam * std::max(p_prod, 1.0e4) * V / rho_ref));
    } else {
        c_prod = JWL::computeJWLSoundSpeed<double>(mix.v_p, std::max(p_prod, 1.0), mat.jwl_A, mat.jwl_B, mat.jwl_R1,
                                                   mat.jwl_R2, mat.jwl_omega, rho_ref);
    }
    out.c = (1.0 - lam) * c_solid + lam * c_prod;
    if (!(out.c > 100.0)) out.c = 100.0;

    if (s.thermal) out.T = mix.T;
    else if (s.jwl_react && !s.awe)
        out.T = JWL::computeJWLReactantTemperature<double>(V, e_th, mat.jwlr_A, mat.jwlr_B, mat.jwlr_R1, mat.jwlr_R2,
                                                           mat.jwlr_Cv, mat.jwlr_T0, mat.density);
    else {
        const double cv = s.davis_solid ? ((mat.davis_cv > 1.0f) ? mat.davis_cv : 1000.0) : ((mat.Cp > 1.0f) ? mat.Cp : 1000.0);
        const double t0 = s.davis_solid ? mat.davis_t0 : mat.T_room;
        out.T = t0 + e_int / cv;
    }
    return out;
}

// Advance the reaction progress variable over dt. Updates the latched CREST shock entropy s_shock_io.
// The shock entropy is the running maximum of the Hugoniot entropy S(v); S is monotone in compression, so
// latching max_t S(v(t)) is identical to S(v_min) and needs no extra per-particle state.
template <typename T>
HD_SPH_FUNC double advanceReactiveKinetics3D(const MaterialTable3D& mat, const ReactiveSel3D& s, double dt,
                                             double v_rel, double e_int, double p_prev, double lam, T& s_shock_io) {
    if (lam >= 0.9999) return 1.0;
    const double q_heat = reactiveHeat(mat, s);
    const double V = (v_rel > 0.02) ? v_rel : 0.02;
    double s_lat = static_cast<double>(s_shock_io);

    if (s.awe) {
        const CrestDavis::CRESTSolidParams q = makeAWESolidParams(mat);
        s_lat = std::max(s_lat, CrestDavis::computeCRESTShockEntropy(V, q));
        const double e_th_trial = std::max(0.0, e_int - lam * static_cast<double>(mat.detonation_energy));
        const double p_trial = CrestDavis::computeCRESTSolidPressure(V, e_th_trial, q);
        const double p_eff = (lam <= 1.0e-5) ? std::max(p_prev, p_trial) : p_trial;
        if (p_eff > 1.0e6) s_lat = std::max(s_lat, CrestDavis::computeCRESTShockEntropyFromPressure(p_eff, q));
        s_shock_io = static_cast<T>(s_lat);
        return CrestDavis::advanceAWECRESTProgress(dt, s_lat, lam,
            mat.crest_awe_c0, mat.crest_awe_c1, mat.crest_awe_c2, mat.crest_awe_c3, mat.crest_awe_c6,
            mat.crest_awe_c8, mat.crest_awe_c9, mat.crest_awe_c10, mat.crest_awe_c11, mat.crest_awe_c12, mat.crest_awe_c13);
    }
    if (s.crest) {
        s_lat = std::max(s_lat, CrestDavis::computeDavisShockEntropy<double>(V, mat.davis_c0, mat.davis_s1, mat.davis_gamma0,
                                                                             mat.davis_cv, mat.davis_t0, mat.davis_rho0));
        const double e_th_trial = std::max(0.0, e_int - lam * q_heat);
        const double p_trial = s.davis_solid
            ? CrestDavis::computeDavisReactantPressure<double>(V, e_th_trial, mat.davis_c0, mat.davis_s1, mat.davis_gamma0,
                                                               mat.davis_cv, mat.davis_t0, mat.davis_rho0)
            : JWL::computeSolidReactantPressure<double>(V, e_th_trial, mat.mg_c0, mat.mg_s, mat.mg_gamma0, mat.density);
        const double p_eff = (lam <= 1.0e-5) ? std::max(p_prev, p_trial) : p_trial;
        if (p_eff > 1.0e6)
            s_lat = std::max(s_lat, CrestDavis::computeDavisShockEntropyFromPressure<double>(p_eff, mat.davis_c0, mat.davis_s1,
                                                                                             mat.davis_cv, mat.davis_t0, mat.davis_rho0));
        s_shock_io = static_cast<T>(s_lat);
        return CrestDavis::advanceCRESTProgress<double>(dt, s_lat, lam, mat.crest_b1, mat.crest_c1, mat.crest_m1,
                                                        mat.crest_b2, mat.crest_c2, mat.crest_c3, mat.crest_m2,
                                                        mat.crest_s0, mat.crest_s_threshold);
    }
    // Lee-Tarver I&G. e_int already contains this step's PdV work (SPH advances total energy conservatively
    // before the constitutive update), so the rate pressure is evaluated at the NEW state: no predictor lag.
    const ReactiveEval3D st = evalReactiveMixture3D(mat, s, V, e_int, lam);
    const double p_rate = (st.p > 0.0) ? st.p : 0.0;
    auto advance_at = [&](double p_used) {
        return LeeTarver::advanceLeeTarver<double>(dt, lam, V, p_used,
            mat.lt_I, mat.lt_a, mat.lt_b, mat.lt_x, mat.lt_ig_max,
            mat.lt_G1, mat.lt_c, mat.lt_d, mat.lt_y, mat.lt_growth_max,
            mat.lt_G2, mat.lt_e, mat.lt_g, mat.lt_z, mat.lt_comp_min);
    };
    const double lam1 = advance_at(p_rate);
    if (!(lam1 > lam) || lam1 >= 1.0) return lam1;
    // Heun corrector on the rate pressure: pressure of the predicted state (same V, same e_th = e_int - lam*q,
    // reacted fraction lam1). Averaging the two increments makes the lambda-p coupling 2nd order in dt
    // (advanceLeeTarver itself holds p fixed over the step), as required by Directive 14.
    const ReactiveEval3D st1 = evalReactiveMixture3D(mat, s, V, e_int + (lam1 - lam) * q_heat, lam1);
    const double lam2 = advance_at((st1.p > 0.0) ? st1.p : 0.0);
    const double lam_out = lam + 0.5 * ((lam1 - lam) + (lam2 - lam));
    return (lam_out > lam) ? ((lam_out < 1.0) ? lam_out : 1.0) : lam;
}

// Detonator initiation of a CREST / Lee-Tarver particle: fully reacted core with the matching chemical energy
// released (energy-consistent, same as the MPM trigger core). Returns false for non CREST/LT materials.
template <typename T>
HD_SPH_FUNC bool igniteReactiveParticle3D(const MaterialTable3D& mat, T& lambda_io, T& e_io, T& s_shock_io) {
    const ReactiveSel3D s = selectReactiveModel(mat);
    if (!s.crest && !s.lt) return false;
    const double q_heat = s.crest ? std::max(static_cast<double>(mat.davis_q_det), static_cast<double>(mat.detonation_energy))
                                  : static_cast<double>(mat.detonation_energy);
    const double e_target = std::max(static_cast<double>(e_io), q_heat);
    e_io = static_cast<T>(e_target);
    lambda_io = static_cast<T>(1.0);
    if (s.crest) {
        const double s_ign = s.awe ? std::max(0.02, 2.0 * static_cast<double>(mat.crest_awe_c13))
                                   : 1.5 * static_cast<double>(mat.crest_s_threshold);
        s_shock_io = static_cast<T>(std::max(static_cast<double>(s_shock_io), s_ign));
    }
    return true;
}

// Evaluate sound speed and baseline EOS pressure for fluids/gases/solids
template <typename T>
HD_SPH_FUNC void evalFluidOrGasEOS(
    const MaterialTable3D& mat, T rho, T e_int, T vol_rel, T lambda_burn,
    T& p_out, T& c_out
) {
    const T rho_safe = (rho > static_cast<T>(1.0e-7)) ? rho : static_cast<T>(1.0e-7);
    const T e_safe = (e_int > static_cast<T>(0.0)) ? e_int : static_cast<T>(0.0);

    if (mat.material_model == MPMMaterialModel::IdealGas) {
        const T gam = (mat.ideal_gamma > 1.001f) ? static_cast<T>(mat.ideal_gamma) : static_cast<T>(1.4);
        p_out = (gam - static_cast<T>(1.0)) * rho_safe * e_safe;
        if (p_out < static_cast<T>(1.0e-9)) p_out = static_cast<T>(1.0e-9);
        c_out = std::sqrt(gam * p_out / rho_safe);
        if (c_out < static_cast<T>(1.0e-3)) c_out = static_cast<T>(1.0e-3);
        return;
    }

    if (mat.material_model == MPMMaterialModel::TaitWater) {
        const T B = static_cast<T>(mat.tait_B > 0.0f ? mat.tait_B : 3.039e8f);
        const T gam = static_cast<T>(mat.tait_gamma > 1.0f ? mat.tait_gamma : 7.15f);
        const T rho0 = static_cast<T>(mat.tait_rho0 > 0.0f ? mat.tait_rho0 : (mat.density > 0.0f ? mat.density : 1000.0f));
        const T p_cav = static_cast<T>(mat.tait_p_cav);
        const T p0 = static_cast<T>(mat.tait_p0);
        p_out = TaitEOSWater::compute_pressure_isentropic<T>(rho_safe, B, gam, rho0, p_cav, p0);
        if (mat.tait_variant >= 1 && mat.tait_gruneisen > 0.0f) {
            const T e_isen = TaitEOSWater::compute_energy_isentropic<T>(rho_safe, B, gam, rho0);
            p_out += static_cast<T>(mat.tait_gruneisen) * rho_safe * (e_safe - e_isen);
            if (p_out < p_cav) p_out = p_cav;
        }
        c_out = TaitEOSWater::compute_sound_speed_isentropic<T>(rho_safe, B, gam, rho0);
        if (c_out < static_cast<T>(10.0)) c_out = static_cast<T>(10.0);
        return;
    }

    if (isEnergeticModel(mat.material_model)) {
        {
            const ReactiveSel3D rsel = selectReactiveModel(mat);
            if (rsel.crest || rsel.lt) {
                const double v_rel_d = reactiveRhoRef(mat, rsel) / static_cast<double>(rho_safe);
                const double lam_d = std::clamp(static_cast<double>(lambda_burn), 0.0, 1.0);
                const ReactiveEval3D ev = evalReactiveMixture3D(mat, rsel, v_rel_d, static_cast<double>(e_int), lam_d);
                p_out = static_cast<T>(ev.p);
                c_out = static_cast<T>(ev.c);
                return;
            }
        }
        const T rho0 = static_cast<T>(mat.density > 1.0f ? mat.density : 1630.0f);
        const T v_rel = rho0 / rho_safe;
        const T p_prod = JWL::computeJWLProductPressure<T>(
            v_rel, e_safe,
            static_cast<T>(mat.jwl_A), static_cast<T>(mat.jwl_B),
            static_cast<T>(mat.jwl_R1), static_cast<T>(mat.jwl_R2),
            static_cast<T>(mat.jwl_omega), rho0
        );
        const T c0_s = static_cast<T>(mat.mg_c0 > 10.0f ? mat.mg_c0 : 2500.0f);
        const T s1_s = static_cast<T>(mat.mg_s > 0.0f ? mat.mg_s : 1.8f);
        const T gam_s = static_cast<T>(mat.mg_gamma0 > 0.0f ? mat.mg_gamma0 : 0.8f);
        const T p_sol = JWL::computeSolidReactantPressure<T>(v_rel, e_safe, c0_s, s1_s, gam_s, rho0);
        const T lam = (lambda_burn < static_cast<T>(0.0)) ? static_cast<T>(0.0)
                    : ((lambda_burn > static_cast<T>(1.0)) ? static_cast<T>(1.0) : lambda_burn);
        p_out = (static_cast<T>(1.0) - lam) * p_sol + lam * p_prod;
        if (lam > static_cast<T>(0.99) && p_out < static_cast<T>(0.0)) p_out = static_cast<T>(0.0);
        const T gam_eff = static_cast<T>(1.0) + static_cast<T>(mat.jwl_omega > 0.05f ? mat.jwl_omega : 0.30f);
        const T c_gas = std::sqrt(std::max(static_cast<T>(100.0), gam_eff * std::max(p_out, static_cast<T>(1.0e4)) / rho_safe));
        c_out = (static_cast<T>(1.0) - lam) * c0_s + lam * c_gas;
        return;
    }

    // Solid bulk modulus / Mie-Gruneisen pressure
    const T rho0 = static_cast<T>(mat.density > 1.0f ? mat.density : 7850.0f);
    const T E_mod = static_cast<T>(mat.youngs_modulus > 1.0e5f ? mat.youngs_modulus : 210.0e9f);
    const T nu = static_cast<T>(std::clamp(mat.poissons_ratio, 0.0f, 0.495f));
    const T K_el = E_mod / (static_cast<T>(3.0) * (static_cast<T>(1.0) - static_cast<T>(2.0) * nu));
    const T G_el = E_mod / (static_cast<T>(2.0) * (static_cast<T>(1.0) + nu));
    if (mat.mg_c0 > 10.0f) {
        const T v_rel = rho0 / rho_safe;
        const T c0_mg = static_cast<T>(mat.mg_c0);
        const T s_mg  = static_cast<T>(mat.mg_s > 0.0f ? mat.mg_s : 1.49f);
        const T gam0  = static_cast<T>(mat.mg_gamma0);
        p_out = JWL::computeSolidReactantPressure<T>(v_rel, e_safe, c0_mg, s_mg, gam0, rho0);
        // Exact Mie-Gruneisen adiabatic bulk stiffening: dP_H/drho = c0^2 * v_rel^2 * (1 + s*eta) / (1 - s*eta)^3
        const T eta = std::max(static_cast<T>(0.0), static_cast<T>(1.0) - v_rel);
        const T denom = std::max(static_cast<T>(0.15), static_cast<T>(1.0) - s_mg * eta);
        const T dp_drho_H = (c0_mg * c0_mg) * (v_rel * v_rel)
                          * (static_cast<T>(1.0) + s_mg * eta) / (denom * denom * denom);
        const T K_tan = std::max(K_el, rho_safe * dp_drho_H + gam0 * std::max(static_cast<T>(0.0), p_out));
        c_out = std::sqrt(std::max(c0_mg * c0_mg, (K_tan + static_cast<T>(4.0 / 3.0) * G_el) / rho_safe));
    } else {
        const T mu = (rho_safe / rho0) - static_cast<T>(1.0);
        p_out = K_el * mu;
        c_out = std::sqrt(std::max(static_cast<T>(100.0), (K_el + static_cast<T>(4.0 / 3.0) * G_el) / rho_safe));
    }
}

// Unified __host__ __device__ Constitutive, EOS, Reactive-Burn & Damage Update for 3D Gamma-SPH ALE
// Supports all MaterialTable3D presets across metals, concrete, ceramics, geomaterials, foams, fluids & explosives.
template <typename T>
HD_SPH_FUNC void updateConstitutivePoint3D(
    const MaterialTable3D& mat,
    T dt,
    T sim_time,
    const T L[9],          // 3x3 velocity gradient [row * 3 + col]
    T rho_cur,
    T vol_cur,
    T vol0,
    T weibull_fac,
    T& p_io,
    T& e_io,
    T& temp_io,
    T& c_sound_out,
    T& sxx_io, T& syy_io, T& szz_io, T& sxy_io, T& syz_io, T& szx_io,
    T& eps_p_io,
    T& damage_io,
    T& lambda_io,
    T t_arrival,
    T& s_shock_io,
    uint8_t& flags_io,
    T ep_nonlocal = static_cast<T>(-1.0)
) {
    const T ZERO = static_cast<T>(0.0);
    const T ONE  = static_cast<T>(1.0);
    const T HALF = static_cast<T>(0.5);

    const bool is_fluid_or_gas = (mat.material_model == MPMMaterialModel::IdealGas ||
                                  mat.material_model == MPMMaterialModel::TaitWater);
    const bool is_energetic = isEnergeticModel(mat.material_model);

    // 1. Energetic reaction kinetics (Programmed Burn / CREST / Lee-Tarver)
    if (is_energetic) {
        const ReactiveSel3D rsel = selectReactiveModel(mat);
        if (rsel.crest || rsel.lt) {
            if (lambda_io < ONE) {
                const double rho_safe_d = std::max(1.0e-7, static_cast<double>(rho_cur));
                const double v_rel_d = reactiveRhoRef(mat, rsel) / rho_safe_d;
                const double lam_old = static_cast<double>(lambda_io);
                const double lam_new = advanceReactiveKinetics3D<T>(mat, rsel, static_cast<double>(dt), v_rel_d,
                                                                    static_cast<double>(e_io), static_cast<double>(p_io),
                                                                    lam_old, s_shock_io);
                const double dlam = std::max(0.0, lam_new - lam_old);
                lambda_io = static_cast<T>(lam_old + dlam);
                e_io += static_cast<T>(dlam * reactiveHeat(mat, rsel));
            }
        } else if (mat.material_model == MPMMaterialModel::JWLProgrammedBurn) {
            if (sim_time >= t_arrival && lambda_io < ONE) {
                const T dx_burn = static_cast<T>(mat.cell_dx > 0.0f ? mat.cell_dx : 0.005f);
                const T d_cj = static_cast<T>(mat.det_vel > 100.0f ? mat.det_vel : 6930.0f);
                const T tau = std::max(static_cast<T>(mat.tau_burn_min), static_cast<T>(std::max(1, mat.burn_zone_cells)) * dx_burn / d_cj);
                const T dlam = std::min(ONE - lambda_io, dt / tau);
                lambda_io += dlam;
                e_io += dlam * static_cast<T>(mat.detonation_energy);
            }
        }

        const T v_rel = (vol0 > static_cast<T>(1.0e-24)) ? (vol_cur / vol0) : ONE;
        if (rsel.crest || rsel.lt) {
            const double v_rel_d = reactiveRhoRef(mat, rsel) / std::max(1.0e-7, static_cast<double>(rho_cur));
            const double lam_d = std::clamp(static_cast<double>(lambda_io), 0.0, 1.0);
            const ReactiveEval3D ev = evalReactiveMixture3D(mat, rsel, v_rel_d, static_cast<double>(e_io), lam_d);
            p_io = static_cast<T>(ev.p);
            c_sound_out = static_cast<T>(ev.c);
            if (ev.T == ev.T && ev.T > 0.0) temp_io = static_cast<T>(ev.T);
        } else {
            evalFluidOrGasEOS(mat, rho_cur, e_io, v_rel, lambda_io, p_io, c_sound_out);
        }
        const T unreact_shear = std::max(ZERO, ONE - lambda_io);
        sxx_io *= unreact_shear; syy_io *= unreact_shear; szz_io *= unreact_shear;
        sxy_io *= unreact_shear; syz_io *= unreact_shear; szx_io *= unreact_shear;
        if (mat.enable_density_erosion &&
            ((mat.erosion_min_density > 0.0f && rho_cur < static_cast<T>(mat.erosion_min_density)) ||
             (mat.erosion_min_density_ratio > 0.0f && rho_cur < static_cast<T>(mat.erosion_min_density_ratio * mat.density)))) {
            flags_io &= static_cast<uint8_t>(~SPHParticleFlags::Active);
        }
        return;
    }

    // 2. Pure Fluid / Gas (IdealGas & TaitWater)
    if (is_fluid_or_gas) {
        const T v_rel = (vol0 > static_cast<T>(1.0e-24)) ? (vol_cur / vol0) : ONE;
        evalFluidOrGasEOS(mat, rho_cur, e_io, v_rel, ZERO, p_io, c_sound_out);
        if (mat.material_model == MPMMaterialModel::TaitWater && mat.tait_viscosity > 0.0f) {
            const T mu_visc = static_cast<T>(mat.tait_viscosity);
            const T d00 = L[0], d11 = L[4], d22 = L[8];
            const T tr_d = (d00 + d11 + d22) / static_cast<T>(3.0);
            sxx_io = static_cast<T>(2.0) * mu_visc * (d00 - tr_d);
            syy_io = static_cast<T>(2.0) * mu_visc * (d11 - tr_d);
            szz_io = static_cast<T>(2.0) * mu_visc * (d22 - tr_d);
            sxy_io = mu_visc * (L[1] + L[3]);
            syz_io = mu_visc * (L[5] + L[7]);
            szx_io = mu_visc * (L[2] + L[6]);
        } else {
            sxx_io = ZERO; syy_io = ZERO; szz_io = ZERO;
            sxy_io = ZERO; syz_io = ZERO; szx_io = ZERO;
        }
        if (mat.material_model == MPMMaterialModel::IdealGas && mat.ideal_R > 1.0f) {
            temp_io = p_io / (std::max(static_cast<T>(1.0e-7), rho_cur) * static_cast<T>(mat.ideal_R));
        }
        return;
    }

    // 3. Solid Continuum Mechanics (Metals, Concrete, Ceramics, Geomaterials, Foams, Polymers)
    const T E_mod = static_cast<T>(mat.youngs_modulus > 1.0e5f ? mat.youngs_modulus : 210.0e9f);
    const T nu = static_cast<T>(std::clamp(mat.poissons_ratio, 0.0f, 0.495f));
    T G_shear = E_mod / (static_cast<T>(2.0) * (ONE + nu));

    // Strain rate D and spin W
    const T D00 = L[0], D11 = L[4], D22 = L[8];
    const T D01 = HALF * (L[1] + L[3]);
    const T D12 = HALF * (L[5] + L[7]);
    const T D20 = HALF * (L[2] + L[6]);

    float W_f[3][3] = {
        {0.0f, static_cast<float>(HALF * (L[1] - L[3])), static_cast<float>(HALF * (L[2] - L[6]))},
        {static_cast<float>(HALF * (L[3] - L[1])), 0.0f, static_cast<float>(HALF * (L[5] - L[7]))},
        {static_cast<float>(HALF * (L[6] - L[2])), static_cast<float>(HALF * (L[7] - L[5])), 0.0f}
    };
    float s_in_f[3][3] = {
        {static_cast<float>(sxx_io), static_cast<float>(sxy_io), static_cast<float>(szx_io)},
        {static_cast<float>(sxy_io), static_cast<float>(syy_io), static_cast<float>(syz_io)},
        {static_cast<float>(szx_io), static_cast<float>(syz_io), static_cast<float>(szz_io)}
    };
    float s_rot_f[3][3];
    rotate_stress_cayley_3d(s_in_f, W_f, static_cast<float>(dt), s_rot_f);

    // Enforce trace-free deviatoric tensor after rotation
    const T tr_rot = static_cast<T>(s_rot_f[0][0] + s_rot_f[1][1] + s_rot_f[2][2]) / static_cast<T>(3.0);
    T s00 = static_cast<T>(s_rot_f[0][0]) - tr_rot;
    T s11 = static_cast<T>(s_rot_f[1][1]) - tr_rot;
    T s22 = static_cast<T>(s_rot_f[2][2]) - tr_rot;
    T s01 = static_cast<T>(s_rot_f[0][1]);
    T s12 = static_cast<T>(s_rot_f[1][2]);
    T s20 = static_cast<T>(s_rot_f[2][0]);

    // Equation of state pressure update
    const T p_prev = p_io;
    evalFluidOrGasEOS(mat, rho_cur, e_io, (vol0 > static_cast<T>(1.0e-24)) ? (vol_cur / vol0) : ONE, ZERO, p_io, c_sound_out);

    // Already-failed solid debris retains compressive bulk EOS stiffness only:
    // never accumulate continuum plastic strain or Taylor-Quinney heating on fractured debris!
    if (damage_io >= static_cast<T>(0.999)) {
        damage_io = ONE;
        flags_io |= SPHParticleFlags::Failed;
        sxx_io = ZERO; syy_io = ZERO; szz_io = ZERO;
        sxy_io = ZERO; syz_io = ZERO; szx_io = ZERO;
        if (p_io < ZERO) p_io = ZERO;
        if ((mat.enable_damage_erosion && damage_io >= static_cast<T>(mat.max_damage)) ||
            (mat.enable_density_erosion && ((mat.erosion_min_density > 0.0f && rho_cur < static_cast<T>(mat.erosion_min_density)) ||
                                            (mat.erosion_min_density_ratio > 0.0f && rho_cur < static_cast<T>(mat.erosion_min_density_ratio * mat.density))))) {
            flags_io &= static_cast<uint8_t>(~SPHParticleFlags::Active);
        }
        return;
    }

    // Full 3D Concrete Constitutive Models (RHT, K&C, CSCM, CDP)
    if (mat.material_model == MPMMaterialModel::RHTConcrete ||
        mat.material_model == MPMMaterialModel::KCConcrete ||
        mat.material_model == MPMMaterialModel::CSCMConcrete ||
        mat.material_model == MPMMaterialModel::ConcreteDamagePlasticity) {
        const T w_flaw_c = (weibull_fac > static_cast<T>(0.05)) ? weibull_fac : ONE;
        const T h_c = std::max(static_cast<T>(1.0e-5),
            (mat.cell_dx > 0.0f) ? static_cast<T>(mat.cell_dx) : std::cbrt(std::max(static_cast<T>(1.0e-24), vol0)));
        const T K_bulk = E_mod / (static_cast<T>(3.0) * (ONE - static_cast<T>(2.0) * nu));
        const T tr_D_c = (D00 + D11 + D22) / static_cast<T>(3.0);
        const T tr_deps_c = (D00 + D11 + D22) * dt;
        const T d_dev_sq_c = (D00 - tr_D_c)*(D00 - tr_D_c) + (D11 - tr_D_c)*(D11 - tr_D_c) + (D22 - tr_D_c)*(D22 - tr_D_c)
                           + static_cast<T>(2.0) * (D01*D01 + D12*D12 + D20*D20);
        const T eps_dot_c = std::sqrt(static_cast<T>(2.0 / 3.0) * std::max(ZERO, d_dev_sq_c));
        T K_tan = K_bulk;

        if (mat.material_model == MPMMaterialModel::ConcreteDamagePlasticity) {
            const T f_t0 = std::max(static_cast<T>(1.0e3), static_cast<T>(mat.cdp_f_t0) * w_flaw_c);
            const T f_c0 = std::max(static_cast<T>(1.0e4), static_cast<T>(mat.cdp_f_c0) * w_flaw_c);
            const T G_f_cdp = std::max(static_cast<T>(1.0e-3), static_cast<T>(mat.cdp_g_f) * w_flaw_c);
            const T l_ch_cdp = (mat.cdp_l_ch > 0.0f) ? static_cast<T>(mat.cdp_l_ch) : h_c;

            const T deps_c[3][3] = {
                {D00 * dt, D01 * dt, D20 * dt},
                {D01 * dt, D11 * dt, D12 * dt},
                {D20 * dt, D12 * dt, D22 * dt}
            };
            T sig_base[3][3] = {
                {s00 - p_prev, s01,          s20},
                {s01,          s11 - p_prev, s12},
                {s20,          s12,          s22 - p_prev}
            };

            T ep_t = std::max(ZERO, lambda_io);
            T ep_c = std::max(ZERO, eps_p_io - ep_t);
            const T eps_t_init = f_t0 / (E_mod + static_cast<T>(1.0e-12));
            const T eps_t_u = (static_cast<T>(2.0) * G_f_cdp) / (f_t0 * std::max(static_cast<T>(1.0e-5), l_ch_cdp) + static_cast<T>(1.0e-12));
            const T eps_t_span = std::max(static_cast<T>(0.2) * eps_t_init, eps_t_u - eps_t_init);
            T d_t = (ep_t > eps_t_init)
                ? std::min(static_cast<T>(0.99), (ep_t - eps_t_init) / (eps_t_span + static_cast<T>(1.0e-12)))
                : ZERO;
            const T eps_c_peak = f_c0 / (E_mod + static_cast<T>(1.0e-12));
            T d_c = (ep_c > eps_c_peak)
                ? std::min(static_cast<T>(0.95), (ep_c - eps_c_peak) / (static_cast<T>(4.0) * eps_c_peak + static_cast<T>(1.0e-12)))
                : ZERO;

            Materials::update_constitutive_cdp<T>(
                E_mod, nu, f_t0, f_c0, G_f_cdp, l_ch_cdp,
                deps_c, sig_base, d_t, d_c, ep_t, ep_c
            );

            lambda_io = ep_t;
            eps_p_io = ep_t + ep_c;
            damage_io = std::max(d_t, d_c);
            p_io = -(sig_base[0][0] + sig_base[1][1] + sig_base[2][2]) / static_cast<T>(3.0);
            s00 = sig_base[0][0] + p_io;
            s11 = sig_base[1][1] + p_io;
            s22 = sig_base[2][2] + p_io;
            s01 = sig_base[0][1];
            s12 = sig_base[1][2];
            s20 = sig_base[2][0];
            K_tan = (p_io < ZERO) ? (ONE - static_cast<T>(0.9) * d_t) * K_bulk : (ONE - static_cast<T>(0.5) * d_c) * K_bulk;
        } else {
            const T twoG_dt_c = static_cast<T>(2.0) * G_shear * dt;
            T s_trial[3][3] = {
                {s00 + twoG_dt_c * (D00 - tr_D_c), s01 + twoG_dt_c * D01,            s20 + twoG_dt_c * D20},
                {s01 + twoG_dt_c * D01,            s11 + twoG_dt_c * (D11 - tr_D_c), s12 + twoG_dt_c * D12},
                {s20 + twoG_dt_c * D20,            s12 + twoG_dt_c * D12,            s22 + twoG_dt_c * (D22 - tr_D_c)}
            };
            T p_trial_c = (mat.mg_c0 > 10.0f && p_io > ZERO && p_prev >= ZERO && damage_io <= ZERO)
                ? p_io
                : (p_prev - K_bulk * tr_deps_c);

            if (mat.material_model == MPMMaterialModel::RHTConcrete) {
                ConcreteModels::RHTStateVariables<T> rht_state;
                rht_state.damage = damage_io;
                rht_state.ep_bar = eps_p_io;
                rht_state.p_hydro = p_trial_c;
                rht_state.K_tangent = K_bulk;
                ConcreteModels::updateRHTStress<T>(
                    s_trial, p_trial_c, tr_deps_c, dt, h_c, eps_dot_c,
                    static_cast<T>(mat.fc) * w_flaw_c, static_cast<T>(mat.ft) * w_flaw_c, G_shear, K_bulk,
                    static_cast<T>(mat.G_f) * w_flaw_c, static_cast<T>(mat.moisture_content),
                    static_cast<T>(mat.rht_A), static_cast<T>(mat.rht_N),
                    static_cast<T>(mat.rht_B), static_cast<T>(mat.rht_M),
                    static_cast<T>(mat.rht_Q0), static_cast<T>(mat.rht_BQ),
                    static_cast<T>(mat.rht_D1), static_cast<T>(mat.rht_D2),
                    static_cast<T>(mat.rht_p_crush), static_cast<T>(mat.rht_p_lock),
                    static_cast<T>(mat.rht_alpha0), static_cast<T>(mat.rht_n_comp),
                    static_cast<T>(mat.rht_betac), static_cast<T>(mat.rht_deltat),
                    static_cast<T>(mat.dif_cap_compression), static_cast<T>(mat.dif_cap_tension),
                    rht_state,
                    static_cast<T>(mat.rht_f_el_c)
                );
                damage_io = rht_state.damage;
                eps_p_io = rht_state.ep_bar;
                p_io = rht_state.p_hydro;
                K_tan = rht_state.K_tangent;
            } else if (mat.material_model == MPMMaterialModel::KCConcrete) {
                ConcreteModels::KCStateVariables<T> kc_state;
                kc_state.damage = damage_io;
                kc_state.lambda = lambda_io;
                kc_state.ep_bar = eps_p_io;
                kc_state.p_hydro = p_trial_c;
                kc_state.K_tangent = K_bulk;
                ConcreteModels::updateKCStress<T>(
                    s_trial, p_trial_c, tr_deps_c, dt, h_c, eps_dot_c,
                    static_cast<T>(mat.fc) * w_flaw_c, static_cast<T>(mat.ft) * w_flaw_c, G_shear, K_bulk,
                    static_cast<T>(mat.G_f) * w_flaw_c, static_cast<T>(mat.moisture_content),
                    mat.kc_auto_generate,
                    static_cast<T>(mat.kc_a0), static_cast<T>(mat.kc_a1), static_cast<T>(mat.kc_a2),
                    static_cast<T>(mat.kc_a0y), static_cast<T>(mat.kc_a1y), static_cast<T>(mat.kc_a2y),
                    static_cast<T>(mat.kc_a1r), static_cast<T>(mat.kc_a2r),
                    static_cast<T>(mat.kc_b1), static_cast<T>(mat.kc_omega),
                    static_cast<T>(mat.dif_cap_compression), static_cast<T>(mat.dif_cap_tension),
                    kc_state
                );
                damage_io = kc_state.damage;
                lambda_io = kc_state.lambda;
                eps_p_io = kc_state.ep_bar;
                p_io = kc_state.p_hydro;
                K_tan = kc_state.K_tangent;
            } else { // MPMMaterialModel::CSCMConcrete
                ConcreteModels::CSCMStateVariables<T> cscm_state;
                cscm_state.damage = damage_io;
                cscm_state.damage_brittle = damage_io;
                cscm_state.damage_ductile = damage_io;
                cscm_state.kappa = lambda_io;
                cscm_state.ep_bar = eps_p_io;
                cscm_state.p_hydro = p_trial_c;
                cscm_state.K_tangent = K_bulk;
                ConcreteModels::updateCSCMStress<T>(
                    s_trial, p_trial_c, tr_deps_c, dt, h_c, eps_dot_c,
                    static_cast<T>(mat.fc) * w_flaw_c, static_cast<T>(mat.ft) * w_flaw_c, G_shear, K_bulk,
                    static_cast<T>(mat.G_f) * w_flaw_c,
                    static_cast<T>(mat.cscm_alpha) * w_flaw_c, static_cast<T>(mat.cscm_theta),
                    static_cast<T>(mat.cscm_lambda) * w_flaw_c, static_cast<T>(mat.cscm_beta),
                    static_cast<T>(mat.cscm_R), static_cast<T>(mat.cscm_X0),
                    static_cast<T>(mat.cscm_W), static_cast<T>(mat.cscm_D1),
                    static_cast<T>(mat.cscm_D2),
                    static_cast<T>(mat.dif_cap_compression), static_cast<T>(mat.dif_cap_tension),
                    cscm_state
                );
                damage_io = cscm_state.damage;
                lambda_io = cscm_state.kappa;
                eps_p_io = cscm_state.ep_bar;
                p_io = cscm_state.p_hydro;
                K_tan = (p_io < ZERO) ? (ONE - static_cast<T>(0.9) * damage_io) * K_bulk : K_bulk;
            }

            s00 = s_trial[0][0]; s11 = s_trial[1][1]; s22 = s_trial[2][2];
            s01 = s_trial[0][1]; s12 = s_trial[1][2]; s20 = s_trial[2][0];
        }

        const T G_tan = G_shear * std::max(static_cast<T>(0.05), ONE - damage_io);
        c_sound_out = std::sqrt(std::max(static_cast<T>(100.0),
            (std::max(static_cast<T>(1.0e6), K_tan) + static_cast<T>(4.0 / 3.0) * G_tan) / std::max(rho_cur, static_cast<T>(1.0))));

        if (damage_io >= static_cast<T>(0.999)) {
            damage_io = ONE;
            flags_io |= SPHParticleFlags::Failed;
            s00 = ZERO; s11 = ZERO; s22 = ZERO;
            s01 = ZERO; s12 = ZERO; s20 = ZERO;
            if (p_io < ZERO) p_io = ZERO;
        }

        if ((mat.enable_strain_erosion && eps_p_io >= static_cast<T>(mat.erosion_strain)) ||
            (mat.enable_damage_erosion && damage_io >= static_cast<T>(mat.max_damage)) ||
            (mat.enable_stress_erosion && -p_io >= static_cast<T>(mat.erosion_stress)) ||
            (mat.enable_density_erosion && ((mat.erosion_min_density > 0.0f && rho_cur < static_cast<T>(mat.erosion_min_density)) ||
                                            (mat.erosion_min_density_ratio > 0.0f && rho_cur < static_cast<T>(mat.erosion_min_density_ratio * mat.density))))) {
            flags_io &= static_cast<uint8_t>(~SPHParticleFlags::Active);
        }

        sxx_io = s00; syy_io = s11; szz_io = s22;
        sxy_io = s01; syz_io = s12; szx_io = s20;
        return;
    }

    // Steinberg-Guinan pressure & temperature shear modulus scaling
    if (mat.material_model == MPMMaterialModel::SteinbergGuinan) {
        const T p_pos = std::max(ZERO, p_io);
        const T g_scale = std::max(static_cast<T>(0.05), ONE + static_cast<T>(mat.sg_bp) * p_pos - static_cast<T>(mat.sg_bT) * (temp_io - static_cast<T>(mat.T_room)));
        G_shear *= g_scale;
        if (temp_io >= static_cast<T>(mat.T_melt) && mat.T_melt > mat.T_room) G_shear = ZERO;
    }

    // Trial elastic deviatoric stress increment
    const T tr_D = (D00 + D11 + D22) / static_cast<T>(3.0);
    const T twoG_dt = static_cast<T>(2.0) * G_shear * dt;
    s00 += twoG_dt * (D00 - tr_D);
    s11 += twoG_dt * (D11 - tr_D);
    s22 += twoG_dt * (D22 - tr_D);
    s01 += twoG_dt * D01;
    s12 += twoG_dt * D12;
    s20 += twoG_dt * D20;

    // Effective strain rate for rate-dependent plasticity
    const T d_dev_sq = (D00 - tr_D)*(D00 - tr_D) + (D11 - tr_D)*(D11 - tr_D) + (D22 - tr_D)*(D22 - tr_D)
                     + static_cast<T>(2.0) * (D01*D01 + D12*D12 + D20*D20);
    const T eps_dot = std::sqrt(static_cast<T>(2.0 / 3.0) * std::max(ZERO, d_dev_sq));

    // Trial von Mises equivalent stress
    const T J2_trial = HALF * (s00*s00 + s11*s11 + s22*s22 + static_cast<T>(2.0) * (s01*s01 + s12*s12 + s20*s20));
    const T q_trial = std::sqrt(static_cast<T>(3.0) * std::max(ZERO, J2_trial));

    // Weibull flaw strength modifier (applied to tensile/brittle strength & fracture strain)
    const T w_flaw = (weibull_fac > static_cast<T>(0.05)) ? weibull_fac : ONE;
    const bool is_jc_model = (mat.material_model == MPMMaterialModel::JohnsonCookMieGruneisen);

    // Molten metal cutoff for Johnson-Cook
    T jc_T_star = ZERO;
    if (is_jc_model && mat.T_melt > mat.T_room + 1.0f) {
        jc_T_star = std::clamp((temp_io - static_cast<T>(mat.T_room)) / (static_cast<T>(mat.T_melt) - static_cast<T>(mat.T_room)), ZERO, ONE);
        if (jc_T_star >= ONE) {
            damage_io = ONE;
            flags_io |= SPHParticleFlags::Failed;
            sxx_io = ZERO; syy_io = ZERO; szz_io = ZERO;
            sxy_io = ZERO; syz_io = ZERO; szx_io = ZERO;
            if (p_io < ZERO) p_io = ZERO;
            return;
        }
    }

    // Determine yield strength sigma_y across all BlastDaemon solid constitutive models
    T sigma_y = static_cast<T>(1.0e30); // Purely elastic if LinearElastic / Hyperelastic
    T H_tan = static_cast<T>(mat.hardening_modulus);

    // Cached Johnson-Cook state for unified ductile + sub-grid ASB fracture
    T jc_A_val = ZERO, jc_B_val = ZERO, jc_n_val = ZERO, jc_m_val = ZERO;
    T jc_eps_dot_star = ONE, jc_strain_term = ZERO, jc_rate_term = ONE, jc_temp_term = ONE;
    T jc_aniso_factor = ONE, jc_yield_undam = ZERO, jc_dmg_scale = ONE;

    switch (mat.material_model) {
        case MPMMaterialModel::LinearElastic:
        case MPMMaterialModel::HyperelasticYeoh:
        case MPMMaterialModel::HyperelasticMooneyRivlin:
            sigma_y = static_cast<T>(1.0e30);
            break;

        case MPMMaterialModel::JohnsonCookMieGruneisen: {
            jc_A_val = static_cast<T>(mat.jc_A > 0.0f ? mat.jc_A : mat.yield_stress);
            jc_B_val = static_cast<T>(mat.jc_B);
            jc_n_val = static_cast<T>(mat.jc_n);
            jc_m_val = static_cast<T>(mat.jc_m);
            const T C = static_cast<T>(mat.jc_C);
            const T eps0 = std::max(static_cast<T>(1.0e-12), static_cast<T>(mat.jc_eps0_dot > 0.0f ? mat.jc_eps0_dot : 1.0f));
            jc_eps_dot_star = std::max(static_cast<T>(1.0e-5), eps_dot / eps0);
            const T ep_pos = std::max(ZERO, eps_p_io);
            const T hard_term = (jc_B_val > ZERO && ep_pos > ZERO)
                ? (jc_B_val * (jc_n_val > ZERO ? std::pow(ep_pos, jc_n_val) : ONE))
                : ZERO;
            jc_strain_term = jc_A_val + hard_term;
            jc_rate_term = (jc_eps_dot_star > ONE) ? (ONE + C * std::log(jc_eps_dot_star)) : ONE;
            jc_temp_term = (jc_m_val > ZERO && jc_T_star > ZERO)
                ? (ONE - std::pow(jc_T_star, jc_m_val))
                : ONE;

            if (mat.enable_anisotropy && std::abs(mat.anisotropy_ratio - 1.0f) > 1.0e-3f) {
                const T ax = static_cast<T>(mat.anisotropy_dir[0]);
                const T ay = static_cast<T>(mat.anisotropy_dir[1]);
                const T az = static_cast<T>(mat.anisotropy_dir[2]);
                const T sigma_a = ax * (s00*ax + s01*ay + s20*az) +
                                  ay * (s01*ax + s11*ay + s12*az) +
                                  az * (s20*ax + s12*ay + s22*az);
                const T q_norm = (q_trial > static_cast<T>(1.0e-12)) ? q_trial : ONE;
                const T xi_an = std::clamp(std::abs(sigma_a) / q_norm, ZERO, ONE);
                jc_aniso_factor = ONE + (static_cast<T>(mat.anisotropy_ratio) - ONE) * (ONE - xi_an * xi_an);
            }

            jc_yield_undam = jc_strain_term * jc_rate_term * std::max(ZERO, jc_temp_term) * jc_aniso_factor;

            // Smooth Lemaitre continuum damage softening for D in (0.70, 1.0)
            const T d_soft_jc = (damage_io > static_cast<T>(0.70))
                ? std::min(ONE, (damage_io - static_cast<T>(0.70)) / static_cast<T>(0.30))
                : ZERO;
            jc_dmg_scale = std::max(static_cast<T>(0.05), ONE - d_soft_jc * std::sqrt(d_soft_jc));
            sigma_y = jc_yield_undam * jc_dmg_scale;
            G_shear *= jc_dmg_scale;

            const T ep_eval = std::max(static_cast<T>(1.0e-4), eps_p_io);
            H_tan = (jc_B_val > ZERO && jc_n_val > ZERO)
                ? std::min(static_cast<T>(10.0) * G_shear,
                           jc_B_val * jc_n_val * std::pow(ep_eval, jc_n_val - ONE) * jc_rate_term * std::max(ZERO, jc_temp_term) * jc_aniso_factor * jc_dmg_scale)
                : ZERO;
            break;
        }

        case MPMMaterialModel::SteinbergGuinan: {
            const T Y0 = static_cast<T>(mat.sg_Y0 > 0.0f ? mat.sg_Y0 : mat.yield_stress);
            const T Ymax = static_cast<T>(mat.sg_Ymax > Y0 ? mat.sg_Ymax : 10.0f * Y0);
            const T work = std::min(Ymax, Y0 * std::pow(ONE + static_cast<T>(mat.sg_beta) * std::max(ZERO, eps_p_io), static_cast<T>(mat.sg_n)));
            const T g_scale = std::max(ZERO, ONE + static_cast<T>(mat.sg_bp) * std::max(ZERO, p_io) - static_cast<T>(mat.sg_bT) * (temp_io - static_cast<T>(mat.T_room)));
            sigma_y = (temp_io >= static_cast<T>(mat.T_melt) && mat.T_melt > mat.T_room) ? ZERO : (work * g_scale);
            H_tan = ZERO;
            break;
        }

        case MPMMaterialModel::JohnsonHolmquistJH2: {
            const T p_hel = static_cast<T>(mat.jh2_p_hel > 1.0e5f ? mat.jh2_p_hel : 2.9e9f);
            const T s_hel = static_cast<T>(mat.jh2_sigma_hel > 1.0e5f ? mat.jh2_sigma_hel : 4.5e9f);
            const T t_max = static_cast<T>(mat.jh2_t_max > 0.0f ? mat.jh2_t_max : 0.2e9f) * w_flaw;
            const T p_star = p_io / p_hel;
            const T t_star = t_max / p_hel;
            if (p_star <= -t_star) {
                sigma_y = ZERO;
            } else {
                const T s_i = s_hel * static_cast<T>(mat.jh2_A > 0.0f ? mat.jh2_A : 0.93f) * std::pow(std::max(ZERO, p_star + t_star), static_cast<T>(mat.jh2_N));
                const T s_f = s_hel * static_cast<T>(mat.jh2_B > 0.0f ? mat.jh2_B : 0.31f) * std::pow(std::max(ZERO, p_star), static_cast<T>(mat.jh2_M));
                sigma_y = (ONE - damage_io) * s_i + damage_io * s_f;
            }
            H_tan = ZERO;
            break;
        }

        case MPMMaterialModel::DruckerPragerSoil:
        case MPMMaterialModel::MohrCoulomb:
        case MPMMaterialModel::GeologicalCap:
        case MPMMaterialModel::HoekBrownRock: {
            if (mat.material_model == MPMMaterialModel::HoekBrownRock && mat.hb_sigma_ci > 0.0f) {
                const T sci = static_cast<T>(mat.hb_sigma_ci);
                const T mb = static_cast<T>(mat.hb_mi) * std::exp((static_cast<T>(mat.hb_gsi) - static_cast<T>(100.0)) / (static_cast<T>(28.0) - static_cast<T>(14.0 * mat.hb_D)));
                const T s_hb = std::exp((static_cast<T>(mat.hb_gsi) - static_cast<T>(100.0)) / (static_cast<T>(9.0) - static_cast<T>(3.0 * mat.hb_D))) * w_flaw;
                sigma_y = sci * std::sqrt(std::max(ZERO, mb * std::max(ZERO, p_io / sci) + s_hb));
            } else {
                const T phi_rad = static_cast<T>(mat.dp_friction_angle) * static_cast<T>(PI_D / 180.0);
                const T sin_phi = std::sin(phi_rad);
                const T cos_phi = std::cos(phi_rad);
                const T alpha_dp = static_cast<T>(6.0) * sin_phi / std::max(static_cast<T>(0.5), static_cast<T>(3.0) - sin_phi);
                const T k_dp = static_cast<T>(6.0) * static_cast<T>(mat.dp_cohesion) * w_flaw * cos_phi / std::max(static_cast<T>(0.5), static_cast<T>(3.0) - sin_phi);
                if (p_io < -static_cast<T>(mat.dp_tensile_cutoff) * w_flaw) {
                    sigma_y = ZERO;
                    p_io = -static_cast<T>(mat.dp_tensile_cutoff) * w_flaw;
                } else {
                    sigma_y = std::max(ZERO, k_dp + alpha_dp * p_io + static_cast<T>(mat.dp_hardening_modulus) * eps_p_io);
                }
            }
            H_tan = ZERO;
            break;
        }

        case MPMMaterialModel::CrushableFoam: {
            const T sp = static_cast<T>(mat.foam_plateau_stress > 0.0f ? mat.foam_plateau_stress : mat.yield_stress);
            sigma_y = std::max(ZERO, sp + static_cast<T>(mat.foam_hardening) * eps_p_io);
            H_tan = ZERO;
            break;
        }

        case MPMMaterialModel::Hill48Orthotropic:
        case MPMMaterialModel::Hypoelastic:
        default: {
            const T y0 = static_cast<T>(mat.material_model == MPMMaterialModel::Hill48Orthotropic && mat.hill_sigma_y0 > 0.0f
                                        ? mat.hill_sigma_y0 : mat.yield_stress);
            T rate_fac = ONE;
            if (mat.cs_C > 0.0f && mat.cs_P > 0.0f && eps_dot > ZERO) {
                rate_fac = ONE + std::pow(eps_dot / static_cast<T>(mat.cs_C), ONE / static_cast<T>(mat.cs_P));
            }
            sigma_y = (y0 + H_tan * eps_p_io) * rate_fac;
            break;
        }
    }

    // Apply existing damage softening to deviatoric yield envelope for non-JC ductile solids
    const bool damage_already_in_yield = (mat.material_model == MPMMaterialModel::RHTConcrete ||
                                          mat.material_model == MPMMaterialModel::KCConcrete ||
                                          mat.material_model == MPMMaterialModel::CSCMConcrete ||
                                          mat.material_model == MPMMaterialModel::ConcreteDamagePlasticity ||
                                          mat.material_model == MPMMaterialModel::JohnsonHolmquistJH2);
    if (!damage_already_in_yield && !is_jc_model && damage_io > ZERO) {
        sigma_y *= std::max(ZERO, ONE - damage_io);
    }

    // Closed-form radial return mapping
    T dep = ZERO;
    if (q_trial > sigma_y && q_trial > static_cast<T>(1.0e-6)) {
        const T denom = static_cast<T>(3.0) * G_shear + std::max(ZERO, H_tan);
        dep = (denom > static_cast<T>(1.0)) ? ((q_trial - sigma_y) / denom) : ZERO;
        const T q_new = std::max(ZERO, q_trial - static_cast<T>(3.0) * G_shear * dep);
        const T scale = q_new / q_trial;
        s00 *= scale; s11 *= scale; s22 *= scale;
        s01 *= scale; s12 *= scale; s20 *= scale;
        eps_p_io += dep;

        // Taylor-Quinney adiabatic plastic heating (beta_TQ = 0.9)
        if (mat.Cp > 1.0f && rho_cur > static_cast<T>(1.0)) {
            const T plastic_work_spec = static_cast<T>(0.9) * HALF * (sigma_y + q_new) * dep / rho_cur;
            temp_io += plastic_work_spec / static_cast<T>(mat.Cp);
        }
    }

    // Damage & Spall Evolution
    const T ep_for_dmg = (ep_nonlocal >= ZERO) ? ep_nonlocal : eps_p_io;
    const bool has_jc_dmg = (std::abs(mat.jc_d1) > 1.0e-9f || std::abs(mat.jc_d2) > 1.0e-9f);
    if (is_jc_model) {
        // Unified 3D Johnson-Cook Ductile + Sub-Grid Adiabatic Shear-Band (ASB) Fracture (matches MPM ConstitutiveDispatcher)
        if (dep > ZERO) {
            const T w_aniso = w_flaw * jc_aniso_factor;
            const T jc_flow_undam = std::max(jc_yield_undam, static_cast<T>(1.0e6));
            const T sigma_star = std::clamp(-p_io / jc_flow_undam, static_cast<T>(-2.5), static_cast<T>(2.5));
            const T jc_rate_f = std::max(static_cast<T>(0.1), ONE + static_cast<T>(mat.jc_d4) * std::log(std::max(ONE, jc_eps_dot_star)));
            const T jc_temp_f = std::max(static_cast<T>(0.1), ONE + static_cast<T>(mat.jc_d5) * jc_T_star);

            const T s_post_sq = s00*s00 + s11*s11 + s22*s22 + static_cast<T>(2.0) * (s01*s01 + s12*s12 + s20*s20);
            const T q_post = std::sqrt(std::max(ZERO, static_cast<T>(1.5) * s_post_sq));
            const T det_s = s00 * (s11 * s22 - s12 * s12)
                          - s01 * (s01 * s22 - s12 * s20)
                          + s20 * (s01 * s12 - s11 * s20);
            const T q3 = q_post * q_post * q_post;
            const T xi_lode = (q3 > static_cast<T>(1.0e-12))
                ? std::clamp((static_cast<T>(13.5) * det_s) / q3, -ONE, ONE)
                : ONE;
            const T theta_lode = static_cast<T>(1.0 / 3.0) * std::acos(xi_lode);
            const T shear_w = std::max(ZERO, ONE - xi_lode * xi_lode);
            const T s1_ref = static_cast<T>(2.0 / 3.0) * std::cos(theta_lode);
            const T s1_star = sigma_star + s1_ref;
            const T phi_tens = (sigma_star >= ZERO)
                ? ONE
                : std::sqrt(std::clamp(s1_star / std::max(static_cast<T>(1.0e-6), s1_ref), ZERO, ONE));

            T eps_f_ductile = ZERO;
            if (has_jc_dmg) {
                const T exp_arg = std::clamp(static_cast<T>(mat.jc_d3) * sigma_star, static_cast<T>(-30.0), static_cast<T>(30.0));
                const T jc_axisym = std::max(static_cast<T>(0.02), static_cast<T>(mat.jc_d1) + static_cast<T>(mat.jc_d2) * std::exp(exp_arg));
                T eps_base = jc_axisym;
                T gamma_lode = ONE;
                if (mat.jc_d2 > 0.0f && mat.jc_d3 < 0.0f) {
                    const T mu_lode = std::clamp(static_cast<T>(0.65) + static_cast<T>(0.35) * std::max(ZERO, jc_n_val),
                                                   static_cast<T>(0.70), static_cast<T>(0.92));
                    gamma_lode = mu_lode + (ONE - mu_lode) * xi_lode * xi_lode;

                    const T exp_ut = std::clamp(static_cast<T>(mat.jc_d3) * static_cast<T>(1.0 / 3.0), static_cast<T>(-30.0), static_cast<T>(30.0));
                    const T eps_ut = std::max(static_cast<T>(0.02), static_cast<T>(mat.jc_d1) + static_cast<T>(mat.jc_d2) * std::exp(exp_ut));
                    const T sqrt3 = static_cast<T>(1.7320508075688772);
                    if (sigma_star < ZERO) {
                        const T jc_0 = std::max(static_cast<T>(0.02), static_cast<T>(mat.jc_d1) + static_cast<T>(mat.jc_d2));
                        eps_base = std::min(jc_0, eps_ut * sqrt3);
                    } else if (sigma_star < static_cast<T>(1.0 / 3.0)) {
                        const T eps_cap = eps_ut * std::pow(sqrt3, ONE - static_cast<T>(3.0) * sigma_star);
                        eps_base = std::min(jc_axisym, eps_cap);
                    }
                }
                eps_f_ductile = std::max(static_cast<T>(1.0e-4), gamma_lode * eps_base * jc_rate_f * jc_temp_f * w_aniso);
            } else if (mat.failure_strain > 0.0f) {
                const T sigma_eff = std::max(ZERO, sigma_star);
                const T rt_arg = std::clamp(static_cast<T>(-1.5) * (sigma_eff - static_cast<T>(1.0 / 3.0)), static_cast<T>(-10.0), static_cast<T>(10.0));
                const T triax_mult = std::clamp(std::exp(rt_arg), static_cast<T>(0.15), static_cast<T>(4.0));
                eps_f_ductile = std::max(static_cast<T>(1.0e-4), static_cast<T>(mat.failure_strain) * w_aniso * triax_mult * jc_rate_f * jc_temp_f);
            }

            const T dD_ductile = (eps_f_ductile > ZERO) ? ((phi_tens * dep) / eps_f_ductile) : ZERO;

            T dD_asb = ZERO;
            if (has_jc_dmg &&
                shear_w > static_cast<T>(1.0e-4) &&
                mat.T_melt > mat.T_room && mat.Cp > 0.0f && mat.density > 0.0f &&
                jc_m_val > ZERO && eps_dot > ZERO) {
                const T dT_melt = static_cast<T>(mat.T_melt) - static_cast<T>(mat.T_room);
                const T rho_cp = static_cast<T>(mat.density) * static_cast<T>(mat.Cp);
                const T alpha_th = static_cast<T>(1.2e-5);
                const T w_asb = static_cast<T>(2.0) * std::sqrt(
                    (alpha_th * rho_cp * HALF * dT_melt) /
                    std::max(ONE, static_cast<T>(0.90) * jc_flow_undam * eps_dot));
                const T w_diff = static_cast<T>(2.0) * std::sqrt(
                    alpha_th * std::max(ZERO, eps_p_io) / eps_dot);
                const T w_band = std::max(std::max(w_asb, w_diff), static_cast<T>(1.0e-5));
                const T h_elem = (mat.cell_dx > 0.0f)
                    ? static_cast<T>(mat.cell_dx)
                    : std::cbrt(std::max(static_cast<T>(1.0e-24), vol0));
                const T h_char = std::max(static_cast<T>(1.0e-5), h_elem);
                const T R_sub = h_char / w_band;
                if (R_sub > ONE) {
                    const T g_rate = std::min(ONE, (R_sub - ONE) / static_cast<T>(2.0));
                    const T g_conf = std::clamp((sigma_star + static_cast<T>(1.50)) / static_cast<T>(0.50), ZERO, ONE);
                    const T T_star_post = std::clamp((temp_io - static_cast<T>(mat.T_room)) / dT_melt, ZERO, ONE);
                    const T T_star_s1 = std::min(T_star_post, static_cast<T>(0.05));
                    const T f_loc_th = std::min(static_cast<T>(2.8), std::sqrt(R_sub));
                    const T T_star_band = std::clamp(T_star_s1 + f_loc_th * std::max(ZERO, T_star_post - T_star_s1), ZERO, ONE);
                    const T temp_term_post = ONE - std::pow(T_star_post, jc_m_val);
                    const T loss_th = std::pow(T_star_band, jc_m_val);
                    const T w_asb_nuc = std::clamp(w_flaw, static_cast<T>(0.75), static_cast<T>(1.25));
                    const T g_therm = std::clamp((loss_th - static_cast<T>(0.21) * w_asb_nuc) / static_cast<T>(0.12), ZERO, ONE);
                    if (g_conf > ZERO && g_therm > ZERO) {
                        const T jc_cold = jc_strain_term * jc_rate_term * jc_aniso_factor;
                        const T ep_eval_asb = std::max(static_cast<T>(1.0e-4),
                            eps_p_io * std::min(static_cast<T>(4.0), std::sqrt(R_sub)));
                        const T lig = std::max(static_cast<T>(0.05), ONE - damage_io);
                        const T H_hard = (jc_B_val > ZERO && jc_n_val > ZERO)
                            ? (lig * jc_B_val * jc_n_val * std::pow(ep_eval_asb, jc_n_val - ONE) * std::exp(-ep_eval_asb) * jc_rate_term * temp_term_post * jc_aniso_factor)
                            : ZERO;
                        const T dTs_dep = (static_cast<T>(0.90) * jc_cold * std::max(ZERO, temp_term_post)) / (rho_cp * dT_melt);
                        const T H_soft_th = lig * jc_cold * jc_m_val * std::pow(std::max(static_cast<T>(1.0e-6), T_star_post), jc_m_val - ONE) * dTs_dep;
                        const T dD_dep_duct = (dep > static_cast<T>(1.0e-12)) ? (dD_ductile / dep) : ZERO;
                        const T H_soft = H_soft_th + jc_flow_undam * dD_dep_duct * damage_io;
                        if (H_soft > H_hard) {
                            const T g_instab = std::min(ONE,
                                (H_soft - H_hard) / std::max(static_cast<T>(1.0e6), static_cast<T>(0.25) * H_soft));
                            const T w_asb_active = shear_w * g_rate * g_conf * g_instab * g_therm;
                            const T dT_rem = std::max(static_cast<T>(10.0), static_cast<T>(0.90) * static_cast<T>(mat.T_melt) - temp_io);
                            const T G_asb = static_cast<T>(1.0 / 3.0) * w_asb * rho_cp * dT_rem / static_cast<T>(0.90);
                            const T eps_asb_cell = std::max(static_cast<T>(0.05),
                                G_asb / std::max(ONE, h_char * jc_flow_undam)) * w_aniso;
                            dD_asb = w_asb_active * (dep / std::max(static_cast<T>(1.0e-4), eps_asb_cell));
                        }
                    }
                }
            }

            const T dD_step = std::max(dD_ductile, dD_asb);
            if (dD_step > ZERO) {
                damage_io = std::min(ONE, damage_io + dD_step);
            }
        }
    } else if (dep > ZERO) {
        T eps_f = static_cast<T>(1.0e30);
        if (has_jc_dmg) {
            const T q_eff = std::max(static_cast<T>(1.0e5), std::min(q_trial, std::max(sigma_y, static_cast<T>(1.0e5))));
            const T triax = std::clamp(-p_io / q_eff, static_cast<T>(-2.0), static_cast<T>(3.0));
            T ef = static_cast<T>(mat.jc_d1) + static_cast<T>(mat.jc_d2) * std::exp(static_cast<T>(mat.jc_d3) * triax);
            if (mat.jc_d4 != 0.0f && eps_dot > static_cast<T>(std::max(1.0e-6f, mat.jc_eps0_dot))) {
                ef *= (ONE + static_cast<T>(mat.jc_d4) * std::log(eps_dot / static_cast<T>(std::max(1.0e-6f, mat.jc_eps0_dot))));
            }
            if (mat.jc_d5 != 0.0f && mat.T_melt > mat.T_room + 1.0f) {
                const T T_star = std::clamp((temp_io - static_cast<T>(mat.T_room)) / static_cast<T>(mat.T_melt - mat.T_room), ZERO, ONE);
                ef *= (ONE + static_cast<T>(mat.jc_d5) * T_star);
            }
            eps_f = std::max(static_cast<T>(1.0e-4), ef * w_flaw);
        } else if (damage_already_in_yield) {
            const T d1 = static_cast<T>(mat.material_model == MPMMaterialModel::JohnsonHolmquistJH2
                                        ? (mat.jh2_D1 > 0.0f ? mat.jh2_D1 : 0.04f)
                                        : (mat.rht_D1 > 0.0f ? mat.rht_D1 : 0.04f));
            const T d2 = static_cast<T>(mat.material_model == MPMMaterialModel::JohnsonHolmquistJH2 ? mat.jh2_D2 : mat.rht_D2);
            const T p_ref = static_cast<T>(mat.material_model == MPMMaterialModel::JohnsonHolmquistJH2
                                           ? (mat.jh2_p_hel > 1.0e5f ? mat.jh2_p_hel : 2.9e9f)
                                           : (mat.fc > 1.0e5f ? mat.fc : 35.0e6f));
            const T t_cut = static_cast<T>(mat.ft > 0.0f ? mat.ft : 3.5e6f) / p_ref;
            eps_f = std::max(static_cast<T>(1.0e-3), d1 * std::pow(std::max(static_cast<T>(0.01), (p_io / p_ref) + t_cut), d2) * w_flaw);
        } else if (mat.failure_strain > 0.0f) {
            eps_f = static_cast<T>(mat.failure_strain) * w_flaw;
        }
        if (eps_f < static_cast<T>(1.0e20)) {
            damage_io = std::min(ONE, damage_io + dep / eps_f);
            if (!has_jc_dmg && !damage_already_in_yield && mat.failure_strain > 0.0f && ep_for_dmg >= eps_f) {
                damage_io = ONE;
            }
        }
    }

    // Physical hydrostatic cavitation spall limit & mesh-objective Hillerborg/Grady fracture-energy spall
    // (matches MPM ConstitutiveDispatcher::computeCavitationSpallLimit + advanceSpallFractureEnergyDamage)
    T p_spall = static_cast<T>(mat.tensile_failure_stress > 0.0f ? mat.tensile_failure_stress : 0.0f) * w_flaw;
    if (damage_already_in_yield && mat.ft > 0.0f) {
        p_spall = static_cast<T>(mat.ft) * w_flaw;
    } else if ((is_jc_model || mat.material_model == MPMMaterialModel::SteinbergGuinan) && !mat.enable_stress_erosion) {
        const T Y0_ref = is_jc_model
            ? static_cast<T>(mat.jc_A > 0.0f ? mat.jc_A : mat.yield_stress)
            : static_cast<T>(mat.sg_Y0 > 0.0f ? mat.sg_Y0 : mat.yield_stress);
        if (!(p_spall > ZERO && p_spall < static_cast<T>(0.95) * Y0_ref * w_flaw)) {
            const T Y_pos = std::max(static_cast<T>(1.0e5), Y0_ref);
            const T G_el = E_mod / (static_cast<T>(2.0) * (ONE + nu));
            const T ratio = std::max(ONE, (static_cast<T>(2.0) * G_el) / Y_pos);
            const T p_cav_hill = (static_cast<T>(2.0 / 3.0)) * Y_pos * (ONE + std::log(ratio)) * jc_aniso_factor;
            p_spall = std::max(p_spall, p_cav_hill);
        }
    }
    const T tr_deps = (D00 + D11 + D22) * dt;
    if (p_spall > ZERO && (-p_io) > p_spall) {
        if (mat.enable_stress_erosion) {
            damage_io = std::max(damage_io, std::min((-p_io) / p_spall, ONE));
        } else if (tr_deps > ZERO) {
            const T G_c = std::max(static_cast<T>(100.0), static_cast<T>(mat.cohesive_fracture_energy));
            const T h_char = std::max(static_cast<T>(1.0e-5),
                (mat.cell_dx > 0.0f) ? static_cast<T>(mat.cell_dx) : std::cbrt(std::max(static_cast<T>(1.0e-24), vol0)));
            const T eps_v_spall = std::max(static_cast<T>(0.02),
                (static_cast<T>(2.0) * G_c) / std::max(ONE, p_spall * h_char));
            const T K_tens = (mat.mg_c0 > 0.0f)
                ? (static_cast<T>(mat.density) * static_cast<T>(mat.mg_c0) * static_cast<T>(mat.mg_c0))
                : (E_mod / (static_cast<T>(3.0) * (ONE - static_cast<T>(2.0) * nu)));
            const T J_cur = std::max(static_cast<T>(0.25), (vol0 > static_cast<T>(1.0e-24)) ? (vol_cur / vol0) : ONE);
            const T dp_step = std::max(ONE, (K_tens * tr_deps) / J_cur);
            const T f_above = std::min(ONE, std::max(ZERO, ((-p_io) - p_spall) / dp_step));
            damage_io = std::min(ONE, damage_io + (f_above * tr_deps) / eps_v_spall);
        }
    }

    // Enforce tensile cutoff & total decohesion for failed debris (retains full compressive bulk stiffness)
    if (p_spall > ZERO) {
        const T min_p = -p_spall * std::max(ZERO, ONE - damage_io);
        if (p_io < min_p) p_io = min_p;
    }
    if (damage_io >= static_cast<T>(0.999)) {
        damage_io = ONE;
        flags_io |= SPHParticleFlags::Failed;
        s00 = ZERO; s11 = ZERO; s22 = ZERO;
        s01 = ZERO; s12 = ZERO; s20 = ZERO;
        if (p_io < ZERO) p_io = ZERO;
    }

    // Material removal / erosion criteria (if explicitly enabled on MaterialTable3D)
    if ((mat.enable_strain_erosion && eps_p_io >= static_cast<T>(mat.erosion_strain)) ||
        (mat.enable_damage_erosion && damage_io >= static_cast<T>(mat.max_damage)) ||
        (mat.enable_stress_erosion && -p_io >= static_cast<T>(mat.erosion_stress)) ||
        (mat.enable_density_erosion && ((mat.erosion_min_density > 0.0f && rho_cur < static_cast<T>(mat.erosion_min_density)) ||
                                        (mat.erosion_min_density_ratio > 0.0f && rho_cur < static_cast<T>(mat.erosion_min_density_ratio * mat.density))))) {
        flags_io &= static_cast<uint8_t>(~SPHParticleFlags::Active);
    }

    sxx_io = s00; syy_io = s11; szz_io = s22;
    sxy_io = s01; syz_io = s12; szx_io = s20;
}

// Compute Pairwise 3D Gamma-SPH ALE Fluxes between particle i and neighbor j
// Strictly antisymmetric (Flux_ij = -Flux_ji) across oriented geometric/volume area vector A_ij = |A_ij| * n_ij
// (n_ij points from i toward j).
template <typename T>
HD_SPH_FUNC void computePairwiseGammaALEFlux3D(
    SPHFluxScheme scheme,
    T gamma_stab_weight,
    T av_alpha, T av_beta,
    bool same_contact_group,
    T friction_mu,
    T contact_stiff,
    // Geometric oriented area vector A_ij pointing from i to j
    T Ax, T Ay, T Az,
    // States at i (L) and j (R) already MUSCL-reconstructed to midpoint if 2nd-order
    T rhoL, T uL, T vL, T wL, T pL, T eL, T cL,
    T sxxL, T syyL, T szzL, T sxyL, T syzL, T szxL, T dmgL, bool is_solid_L,
    T rhoR, T uR, T vR, T wR, T pR, T eR, T cR,
    T sxxR, T syyR, T szzR, T sxyR, T syzR, T szxR, T dmgR, bool is_solid_R,
    // Midpoint ALE frame velocity v0_ij
    T v0x_mid, T v0y_mid, T v0z_mid,
    bool has_ale_convection,
    // Outputs accumulated onto particle i (antithetic to j):
    // dm_i/dt += out_dm, d(m_i v_i)/dt += out_dp_{x,y,z}, dE_tot_i/dt += out_dEtot
    T& out_dm,
    T& out_dpx, T& out_dpy, T& out_dpz,
    T& out_dEtot,
    T& out_q_fric_i
) {
    const T ZERO = static_cast<T>(0.0);
    const T HALF = static_cast<T>(0.5);
    const T ONE  = static_cast<T>(1.0);

    out_dm = ZERO;
    out_dpx = ZERO; out_dpy = ZERO; out_dpz = ZERO;
    out_dEtot = ZERO;
    out_q_fric_i = ZERO;

    const T area2 = Ax * Ax + Ay * Ay + Az * Az;
    if (area2 <= static_cast<T>(1.0e-36)) return;
    const T area = std::sqrt(area2);
    const T inv_area = ONE / area;
    const T nx = Ax * inv_area;
    const T ny = Ay * inv_area;
    const T nz = Az * inv_area;

    const bool pair_failed = (dmgL >= static_cast<T>(0.999) || dmgR >= static_cast<T>(0.999));
    const bool bonded_continuum = same_contact_group && !pair_failed;

    // Normal velocities & normal total stresses sigma_nn = -p + n^T s_dev n
    const T unL = uL * nx + vL * ny + wL * nz;
    const T unR = uR * nx + vR * ny + wR * nz;
    const T wn  = v0x_mid * nx + v0y_mid * ny + v0z_mid * nz;

    // Deviatoric traction vectors t_dev = s_dev * n
    T tdxL = sxxL * nx + sxyL * ny + szxL * nz;
    T tdyL = sxyL * nx + syyL * ny + syzL * nz;
    T tdzL = szxL * nx + syzL * ny + szzL * nz;

    T tdxR = sxxR * nx + sxyR * ny + szxR * nz;
    T tdyR = sxyR * nx + syyR * ny + syzR * nz;
    T tdzR = szxR * nx + syzR * ny + szzR * nz;

    const T snn_devL = tdxL * nx + tdyL * ny + tdzL * nz;
    const T snn_devR = tdxR * nx + tdyR * ny + tdzR * nz;

    // Tangential deviatoric tractions & tangential velocities
    const T txL = tdxL - snn_devL * nx, tyL = tdyL - snn_devL * ny, tzL = tdzL - snn_devL * nz;
    const T txR = tdxR - snn_devR * nx, tyR = tdyR - snn_devR * ny, tzR = tdzR - snn_devR * nz;

    const T utxL = uL - unL * nx, utyL = vL - unL * ny, utzL = wL - unL * nz;
    const T utxR = uR - unR * nx, utyR = vR - unR * ny, utzR = wR - unR * nz;

    // Effective normal pressures P_eff = p - s_nn_dev (positive in compression)
    T PeffL = pL - (bonded_continuum ? snn_devL : ZERO);
    T PeffR = pR - (bonded_continuum ? snn_devR : ZERO);
    if (!bonded_continuum) {
        if (PeffL < ZERO) PeffL = ZERO;
        if (PeffR < ZERO) PeffR = ZERO;
    }

    const T rhoL_s = std::max(static_cast<T>(1.0e-7), rhoL);
    const T rhoR_s = std::max(static_cast<T>(1.0e-7), rhoR);
    T cL_s         = std::max(static_cast<T>(1.0e-3), cL);
    T cR_s         = std::max(static_cast<T>(1.0e-3), cR);
    if (is_solid_L && dmgL >= static_cast<T>(0.999)) cL_s *= static_cast<T>(0.10);
    if (is_solid_R && dmgR >= static_cast<T>(0.999)) cR_s *= static_cast<T>(0.10);

    // Acoustic / shock longitudinal impedances Z_p = rho * c_eff (handles 6500:1 steel/air jumps!)
    const T du_comp = std::max(ZERO, unL - unR);
    const T cL_shock = cL_s + ((scheme == SPHFluxScheme::GammaRiemannHLLC) ? static_cast<T>(1.2) * du_comp : ZERO);
    const T cR_shock = cR_s + ((scheme == SPHFluxScheme::GammaRiemannHLLC) ? static_cast<T>(1.2) * du_comp : ZERO);

    const T ZL = rhoL_s * cL_shock;
    const T ZR = rhoR_s * cR_shock;
    const T inv_Zsum = ONE / std::max(static_cast<T>(1.0e-12), ZL + ZR);

    // Gamma-SPH Nonlinear Stabilization Weight:
    // Full Riemann dissipation under compression/shock; smooth low-Mach & elastic wave damping under expansion/tension
    // to completely suppress tensile instability & elastic ringing without overdamping free expansion.
    T stab = gamma_stab_weight;
    if (bonded_continuum && scheme == SPHFluxScheme::GammaRiemannHLLC && (unL - unR) < ZERO) {
        // Rarefaction / tension in bonded continuum: retain nonlinear gamma stabilization floor (0.35 * gamma_stab)
        const T mach_rel = std::abs(unL - unR) / std::max(static_cast<T>(1.0e-3), HALF * (cL_s + cR_s));
        stab = gamma_stab_weight * std::min(ONE, static_cast<T>(0.35) + static_cast<T>(0.65) * mach_rel);
    }

    T P_star = ZERO;
    T un_star = HALF * (unL + unR);

    if (scheme == SPHFluxScheme::MonaghanAV) {
        const T c_bar = HALF * (cL_s + cR_s);
        const T rho_bar = HALF * (rhoL_s + rhoR_s);
        T pi_av = ZERO;
        if (unL - unR > ZERO) {
            const T dv_n = unL - unR;
            pi_av = rho_bar * (av_alpha * c_bar * dv_n + av_beta * dv_n * dv_n) * HALF;
        }
        P_star = HALF * (PeffL + PeffR) + pi_av;
        un_star = HALF * (unL + unR);
    } else {
        if (!same_contact_group) {
            // Unbonded cross-group contact: static contact traction cannot exceed what both sides
            // mutually sustain (min(PeffL, PeffR)); use moderate contact damping (0.35*stab) for
            // solid-solid interfaces so steady sliding penetration reflects true cavity-expansion
            // stress rather than artificial particle-by-particle acoustic shock drag.
            const T p_mutual = (PeffL < PeffR) ? PeffL : PeffR;
            const T stab_c = (is_solid_L && is_solid_R) ? (static_cast<T>(0.35) * stab) : stab;
            P_star  = p_mutual + (stab_c * ZL * ZR * (unL - unR)) * inv_Zsum;
            un_star = (ZL * unL + ZR * unR + (PeffL - PeffR)) * inv_Zsum;
        } else {
            // Impedance-weighted Riemann star state (exact across 6500:1 density jumps!)
            P_star  = (ZR * PeffL + ZL * PeffR + stab * ZL * ZR * (unL - unR)) * inv_Zsum;
            un_star = (ZL * unL + ZR * unR + (PeffL - PeffR)) * inv_Zsum;
        }
    }

    // Decohesion / unbonded contact check: no tensile pull across cracked or unbonded interfaces!
    if (!bonded_continuum) {
        if (P_star <= ZERO) {
            // Completely separated / opening gap -> zero contact traction
            P_star = ZERO;
        } else {
            P_star *= contact_stiff;
        }
    }

    // Shear / Tangential Riemann Star Traction & Velocity
    T tx_star = ZERO, ty_star = ZERO, tz_star = ZERO;
    T utx_star = HALF * (utxL + utxR);
    T uty_star = HALF * (utyL + utyR);
    T utz_star = HALF * (utzL + utzR);

    if (bonded_continuum && (is_solid_L || is_solid_R)) {
        // Elastic shear wave impedance Z_s ~ rho * c_s (c_s ~ 0.58 * c_L) -> Gamma-SPH shear wave stabilization!
        const T ZsL = static_cast<T>(0.58) * ZL;
        const T ZsR = static_cast<T>(0.58) * ZR;
        const T inv_Zs = ONE / std::max(static_cast<T>(1.0e-12), ZsL + ZsR);
        const T s_stab = static_cast<T>(0.05) * gamma_stab_weight;

        tx_star = (ZsR * txL + ZsL * txR + s_stab * ZsL * ZsR * (utxR - utxL)) * inv_Zs;
        ty_star = (ZsR * tyL + ZsL * tyR + s_stab * ZsL * ZsR * (utyR - utyL)) * inv_Zs;
        tz_star = (ZsR * tzL + ZsL * tzR + s_stab * ZsL * ZsR * (utzR - utzL)) * inv_Zs;

        utx_star = (ZsL * utxL + ZsR * utxR + (txR - txL)) * inv_Zs;
        uty_star = (ZsL * utyL + ZsR * utyR + (tyR - tyL)) * inv_Zs;
        utz_star = (ZsL * utzL + ZsR * utzR + (tzR - tzL)) * inv_Zs;
    } else if (!bonded_continuum && P_star > ZERO && friction_mu > ZERO) {
        // Unbonded / fractured Coulomb frictional contact traction opposing relative tangential slip
        const T dv_tx = utxR - utxL;
        const T dv_ty = utyR - utyL;
        const T dv_tz = utzR - utzL;
        const T dv_t_mag = std::sqrt(dv_tx * dv_tx + dv_ty * dv_ty + dv_tz * dv_tz);
        if (dv_t_mag > static_cast<T>(1.0e-9)) {
            const T Zs_eff = static_cast<T>(0.58) * (ZL * ZR) * inv_Zsum;
            const T tau_stick = Zs_eff * dv_t_mag;
            const T tau_max = friction_mu * P_star;
            const T tau_mag = (tau_stick < tau_max) ? tau_stick : tau_max;
            const T inv_dvt = tau_mag / dv_t_mag;
            tx_star = dv_tx * inv_dvt;
            ty_star = dv_ty * inv_dvt;
            tz_star = dv_tz * inv_dvt;
            out_q_fric_i = HALF * area * tau_mag * dv_t_mag;
        }
    }

    // Total Cauchy contact/Riemann traction vector acting on control volume i across face +A_ij:
    // t_star = -P_star * n + t_shear_star
    const T trac_x = -P_star * nx + tx_star;
    const T trac_y = -P_star * ny + ty_star;
    const T trac_z = -P_star * nz + tz_star;

    const T vx_star = un_star * nx + utx_star;
    const T vy_star = un_star * ny + uty_star;
    const T vz_star = un_star * nz + utz_star;

    // 1. Mechanical Lagrangian / Contact Flux across face A_ij (strictly antisymmetric!)
    out_dpx   = area * trac_x;
    out_dpy   = area * trac_y;
    out_dpz   = area * trac_z;
    out_dEtot = area * (trac_x * vx_star + trac_y * vy_star + trac_z * vz_star);

    // 2. Arbitrary Lagrangian-Eulerian (ALE) Convective Flux when interface moves at wn != un_star
    // Only convect mass between same-object / fluid-gas continuums (never mix steel mass into air!)
    if (has_ale_convection && same_contact_group && !pair_failed) {
        const T u_rel = un_star - wn; // Fluid velocity relative to moving ALE control-volume face
        // Upwinded HLLC state across the moving face (S_* - wn = u_rel)
        if (u_rel > ZERO) {
            // Mass flows from i (L) into j (R)
            const T m_flux = area * rhoL_s * u_rel;
            const T Etot_spec_L = eL + HALF * (uL * uL + vL * vL + wL * wL);
            out_dm    -= m_flux;
            out_dpx   -= m_flux * uL;
            out_dpy   -= m_flux * vL;
            out_dpz   -= m_flux * wL;
            out_dEtot -= m_flux * Etot_spec_L;
        } else if (u_rel < ZERO) {
            // Mass flows from j (R) into i (L): u_rel < 0 so -m_flux > 0 adds to i!
            const T m_flux = area * rhoR_s * u_rel; // negative
            const T Etot_spec_R = eR + HALF * (uR * uR + vR * vR + wR * wR);
            out_dm    -= m_flux;
            out_dpx   -= m_flux * uR;
            out_dpy   -= m_flux * vR;
            out_dpz   -= m_flux * wR;
            out_dEtot -= m_flux * Etot_spec_R;
        }
    }
}

} // namespace SPH3DMath

// ============================================================================
// Polymorphic Base Interface for 3D Gamma-SPH ALE (CPU/CUDA & FP32/FP64)
// ============================================================================

class ISPHSolver3DBase {
public:
    virtual ~ISPHSolver3DBase() = default;

    // Configuration & Domain Setup (Zero volumetric grid allocation)
    virtual void setDomainGeometry(float dx, float dy, float dz,
                                   float xmin = 0.0f, float ymin = 0.0f, float zmin = 0.0f,
                                   int nx = 32, int ny = 32, int nz = 32) = 0;
    virtual void setConfig(const SPHSolverConfig3D& cfg) = 0;
    virtual const SPHSolverConfig3D& getConfig() const = 0;

    virtual void setBoundaryConditions(MPMBoundaryCondition3D x_min, MPMBoundaryCondition3D x_max,
                                       MPMBoundaryCondition3D y_min, MPMBoundaryCondition3D y_max,
                                       MPMBoundaryCondition3D z_min, MPMBoundaryCondition3D z_max) = 0;
    virtual void setLysmerParams(const LysmerDashpotParams& params) = 0;
    virtual void setGravity(float gx, float gy, float gz) = 0;

    // Per-object overrides (ALE mode, contact group, rigid/fixed constraints)
    virtual void setObjectALEMode(int obj_id, SPHALEMode mode) = 0;
    virtual void setObjectContactGroup(int obj_id, int group_id) = 0;
    virtual void setObjectKinematicFlags(int obj_id, bool is_rigid, bool is_fixed) = 0;
    virtual void addRigidBoxObstacle(const SPHRigidBoxObstacle3D& box) = 0;
    virtual void clearRigidObstacles() = 0;

    // Drop-in MPM-identical Geometry Seeders (Zero background grid allocation)
    virtual void addBoxObject(int obj_id, float pos_x, float pos_y, float pos_z,
                              float size_x, float size_y, float size_z,
                              float vel_x, float vel_y, float vel_z,
                              float angular_vel_x, float angular_vel_y, float angular_vel_z,
                              float density, float E, float nu,
                              float yield_stress, float hardening, float failure_strain = 0.25f,
                              float tensile_failure_stress = 600.0e6f, int ppc = 8,
                              MPMParticleDistribution particle_dist = MPMParticleDistribution::Cartesian,
                              MPMBoundaryFilling boundary_fill = MPMBoundaryFilling::Stairstepped,
                              float rot_x = 0.0f, float rot_y = 0.0f, float rot_z = 0.0f,
                              float clip_z_min = -1.0e30f, float clip_z_max = 1.0e30f) = 0;

    virtual void addSphereObject(int obj_id, float pos_x, float pos_y, float pos_z,
                                 float radius, float inner_radius,
                                 float vel_x, float vel_y, float vel_z,
                                 float angular_vel_x, float angular_vel_y, float angular_vel_z,
                                 float density, float E, float nu,
                                 float yield_stress, float hardening, float failure_strain = 0.25f,
                                 float tensile_failure_stress = 600.0e6f, int ppc = 8,
                                 MPMParticleDistribution particle_dist = MPMParticleDistribution::Cartesian,
                                 MPMBoundaryFilling boundary_fill = MPMBoundaryFilling::Stairstepped,
                                 float rot_x = 0.0f, float rot_y = 0.0f, float rot_z = 0.0f,
                                 float clip_z_min = -1.0e30f, float clip_z_max = 1.0e30f) = 0;

    virtual void addCylinderObject(int obj_id, float pos_x, float pos_y, float pos_z,
                                   float radius, float inner_radius, float height,
                                   float vel_x, float vel_y, float vel_z,
                                   float angular_vel_x, float angular_vel_y, float angular_vel_z,
                                   float density, float E, float nu,
                                   float yield_stress, float hardening, float failure_strain = 0.25f,
                                   float tensile_failure_stress = 600.0e6f, int ppc = 8,
                                   MPMParticleDistribution particle_dist = MPMParticleDistribution::Cartesian,
                                   MPMBoundaryFilling boundary_fill = MPMBoundaryFilling::Stairstepped,
                                   float rot_x = 0.0f, float rot_y = 0.0f, float rot_z = 0.0f,
                                   float clip_z_min = -1.0e30f, float clip_z_max = 1.0e30f) = 0;

    virtual void addSTLObject(int obj_id, const std::string& stl_filepath,
                              float pos_x, float pos_y, float pos_z,
                              float scale_x, float scale_y, float scale_z,
                              float vel_x, float vel_y, float vel_z,
                              float angular_vel_x, float angular_vel_y, float angular_vel_z,
                              float density, float E, float nu,
                              float yield_stress, float hardening, float failure_strain = 0.25f,
                              float tensile_failure_stress = 600.0e6f, int ppc = 8,
                              MPMParticleDistribution particle_dist = MPMParticleDistribution::Cartesian,
                              MPMBoundaryFilling boundary_fill = MPMBoundaryFilling::Stairstepped,
                              const std::string& voxelization_method = "watertight_raycast",
                              float rot_x = 0.0f, float rot_y = 0.0f, float rot_z = 0.0f,
                              const std::string& origin_mode = "Center") = 0;

    virtual void addRawParticle(int obj_id, double x, double y, double z,
                                double vx, double vy, double vz,
                                double mass, double vol, double rho, double p, double e_int,
                                double h_init = 0.0, double temp = 293.0) = 0;

    // Material Tables & Detonators
    virtual std::vector<MaterialTable3D>& getMaterialTables() = 0;
    virtual const std::vector<MaterialTable3D>& getMaterialTables() const = 0;
    virtual void setMaterialTable(int object_id, const MaterialTable3D& mat) = 0;
    virtual void initMaterialHeterogeneity(int obj_id) = 0;
    virtual void clearDetonators() = 0;
    virtual void addDetonator(const MPMDetonator3D& det) = 0;
    virtual void setObjectInitialTemperature(int obj_id, float temp_k, bool predetonated = false) = 0;

    // Finalize SoA & Pre-Allocate Spatial Hash / Device Buffers
    virtual void finalizeInitialization() = 0;

    // Time Integration
    virtual void step(float cfl = 0.40f) = 0;
    virtual void stepWithDt(float dt) = 0;
    virtual float computeStepSize(float cfl = 0.40f) = 0;

    // Sync & Telemetry Getters
    virtual void syncToHost() = 0;
    virtual bool isCUDA() const = 0;
    virtual bool isDoublePrecision() const = 0;
    virtual double getSimTime() const = 0;
    virtual int getStepCount() const = 0;
    virtual float getLastDt() const = 0;
    virtual float getLastCFL() const = 0;
    virtual float getMaxVelocity() const = 0;
    virtual bool is_terminated() const = 0;

    virtual size_t getParticleCount() const = 0;
    virtual size_t getActiveParticleCount() const = 0;
    virtual size_t getErodedParticleCount() const = 0;
    virtual size_t getSplitParticleCount() const = 0;
    virtual float getAvgNeighbors() const = 0;
    virtual float getMaxHRatio() const = 0;

    virtual float getXMin() const = 0;
    virtual float getXMax() const = 0;
    virtual float getYMin() const = 0;
    virtual float getYMax() const = 0;
    virtual float getZMin() const = 0;
    virtual float getZMax() const = 0;
    virtual float getDx() const = 0;
    virtual float getDy() const = 0;
    virtual float getDz() const = 0;
    virtual int getNx() const = 0;
    virtual int getNy() const = 0;
    virtual int getNz() const = 0;

    // Probes, Slices, VTK & 3D Viewport Particle Export
    virtual SPHGaugeSample3D sampleGauge3D(double gx, double gy, double gz) const = 0;
    virtual void extractSlice3D(const std::string& axis, double offset, int res_u, int res_v,
                                std::vector<float>& out_p, std::vector<float>& out_rho,
                                std::vector<float>& out_vel, std::vector<float>& out_vm,
                                std::vector<float>& out_dmg) const = 0;
    virtual MPMVTKSnapshot3D extractVTKSnapshot(
        bool has_vel = true, bool has_stress = true, bool has_strain = true,
        bool has_damage = true, bool has_temp = true, bool has_pressure = true,
        bool has_material_id = true, bool has_object_id = true,
        bool has_particle_density = true,
        const MPMVTKDiagFlags& diag = MPMVTKDiagFlags{}) const = 0;
    virtual void exportViewportParticles(std::vector<MPMParticle3D>& out_particles, int stride = 1) const = 0;
    virtual void extractTelemetryToHost(std::vector<float>& out_particles, int stride = 1) const = 0;

    // Conservation Audit Diagnostics (Total Mass, Momentum Vector, Kinetic + Internal Total Energy)
    virtual void computeConservationTotals(double& total_mass, double mom[3], double& e_kin, double& e_int) const = 0;

    virtual size_t getAllocatedVRAM() const { return 0; }
};

// ============================================================================
// CPU OpenMP 3D Gamma-SPH ALE Solver (Templated FP32 float / FP64 double)
// ============================================================================

template <typename RealType = float>
class SPHSolver3D : public ISPHSolver3DBase {
public:
    SPHSolver3D();
    ~SPHSolver3D() override = default;

    void setDomainGeometry(float dx, float dy, float dz,
                           float xmin = 0.0f, float ymin = 0.0f, float zmin = 0.0f,
                           int nx = 32, int ny = 32, int nz = 32) override;
    void setConfig(const SPHSolverConfig3D& cfg) override { m_cfg = cfg; }
    const SPHSolverConfig3D& getConfig() const override { return m_cfg; }

    void setBoundaryConditions(MPMBoundaryCondition3D x_min, MPMBoundaryCondition3D x_max,
                               MPMBoundaryCondition3D y_min, MPMBoundaryCondition3D y_max,
                               MPMBoundaryCondition3D z_min, MPMBoundaryCondition3D z_max) override;
    void setLysmerParams(const LysmerDashpotParams& params) override { m_lysmer = params; }
    void setGravity(float gx, float gy, float gz) override {
        m_gravity[0] = static_cast<RealType>(gx);
        m_gravity[1] = static_cast<RealType>(gy);
        m_gravity[2] = static_cast<RealType>(gz);
        m_has_gravity = (gx != 0.0f || gy != 0.0f || gz != 0.0f);
    }

    void setObjectALEMode(int obj_id, SPHALEMode mode) override;
    void setObjectContactGroup(int obj_id, int group_id) override;
    void setObjectKinematicFlags(int obj_id, bool is_rigid, bool is_fixed) override;
    void addRigidBoxObstacle(const SPHRigidBoxObstacle3D& box) override { m_rigid_boxes.push_back(box); }
    void clearRigidObstacles() override { m_rigid_boxes.clear(); }

    void addBoxObject(int obj_id, float pos_x, float pos_y, float pos_z,
                      float size_x, float size_y, float size_z,
                      float vel_x, float vel_y, float vel_z,
                      float angular_vel_x, float angular_vel_y, float angular_vel_z,
                      float density, float E, float nu,
                      float yield_stress, float hardening, float failure_strain = 0.25f,
                      float tensile_failure_stress = 600.0e6f, int ppc = 8,
                      MPMParticleDistribution particle_dist = MPMParticleDistribution::Cartesian,
                      MPMBoundaryFilling boundary_fill = MPMBoundaryFilling::Stairstepped,
                      float rot_x = 0.0f, float rot_y = 0.0f, float rot_z = 0.0f,
                      float clip_z_min = -1.0e30f, float clip_z_max = 1.0e30f) override;

    void addSphereObject(int obj_id, float pos_x, float pos_y, float pos_z,
                         float radius, float inner_radius,
                         float vel_x, float vel_y, float vel_z,
                         float angular_vel_x, float angular_vel_y, float angular_vel_z,
                         float density, float E, float nu,
                         float yield_stress, float hardening, float failure_strain = 0.25f,
                         float tensile_failure_stress = 600.0e6f, int ppc = 8,
                         MPMParticleDistribution particle_dist = MPMParticleDistribution::Cartesian,
                         MPMBoundaryFilling boundary_fill = MPMBoundaryFilling::Stairstepped,
                         float rot_x = 0.0f, float rot_y = 0.0f, float rot_z = 0.0f,
                         float clip_z_min = -1.0e30f, float clip_z_max = 1.0e30f) override;

    void addCylinderObject(int obj_id, float pos_x, float pos_y, float pos_z,
                           float radius, float inner_radius, float height,
                           float vel_x, float vel_y, float vel_z,
                           float angular_vel_x, float angular_vel_y, float angular_vel_z,
                           float density, float E, float nu,
                           float yield_stress, float hardening, float failure_strain = 0.25f,
                           float tensile_failure_stress = 600.0e6f, int ppc = 8,
                           MPMParticleDistribution particle_dist = MPMParticleDistribution::Cartesian,
                           MPMBoundaryFilling boundary_fill = MPMBoundaryFilling::Stairstepped,
                           float rot_x = 0.0f, float rot_y = 0.0f, float rot_z = 0.0f,
                           float clip_z_min = -1.0e30f, float clip_z_max = 1.0e30f) override;

    void addSTLObject(int obj_id, const std::string& stl_filepath,
                      float pos_x, float pos_y, float pos_z,
                      float scale_x, float scale_y, float scale_z,
                      float vel_x, float vel_y, float vel_z,
                      float angular_vel_x, float angular_vel_y, float angular_vel_z,
                      float density, float E, float nu,
                      float yield_stress, float hardening, float failure_strain = 0.25f,
                      float tensile_failure_stress = 600.0e6f, int ppc = 8,
                      MPMParticleDistribution particle_dist = MPMParticleDistribution::Cartesian,
                      MPMBoundaryFilling boundary_fill = MPMBoundaryFilling::Stairstepped,
                      const std::string& voxelization_method = "watertight_raycast",
                      float rot_x = 0.0f, float rot_y = 0.0f, float rot_z = 0.0f,
                      const std::string& origin_mode = "Center") override;

    void addRawParticle(int obj_id, double x, double y, double z,
                        double vx, double vy, double vz,
                        double mass, double vol, double rho, double p, double e_int,
                        double h_init = 0.0, double temp = 293.0) override;

    std::vector<MaterialTable3D>& getMaterialTables() override { return m_material_tables; }
    const std::vector<MaterialTable3D>& getMaterialTables() const override { return m_material_tables; }
    void setMaterialTable(int object_id, const MaterialTable3D& mat) override;
    void initMaterialHeterogeneity(int obj_id) override;
    void clearDetonators() override { m_detonators.clear(); }
    void addDetonator(const MPMDetonator3D& det) override { m_detonators.push_back(det); }
    void setObjectInitialTemperature(int obj_id, float temp_k, bool predetonated = false) override;

    void finalizeInitialization() override;

    void step(float cfl = 0.40f) override;
    void stepWithDt(float dt) override;
    float computeStepSize(float cfl = 0.40f) override;

    void syncToHost() override {}
    bool isCUDA() const override { return false; }
    bool isDoublePrecision() const override { return sizeof(RealType) == sizeof(double); }
    double getSimTime() const override { return m_sim_time; }
    int getStepCount() const override { return m_step_count; }
    float getLastDt() const override { return m_last_dt; }
    float getLastCFL() const override { return m_last_cfl; }
    float getMaxVelocity() const override { return m_last_v_max; }
    bool is_terminated() const override { return m_terminated; }

    size_t getParticleCount() const override { return m_soa.count; }
    size_t getActiveParticleCount() const override { return m_active_count; }
    size_t getErodedParticleCount() const override { return m_eroded_count; }
    size_t getSplitParticleCount() const override { return m_split_count; }
    float getAvgNeighbors() const override { return m_avg_neighbors; }
    float getMaxHRatio() const override { return m_max_h_ratio; }

    float getXMin() const override { return m_xmin; }
    float getXMax() const override { return m_xmin + m_nx * m_dx; }
    float getYMin() const override { return m_ymin; }
    float getYMax() const override { return m_ymin + m_ny * m_dy; }
    float getZMin() const override { return m_zmin; }
    float getZMax() const override { return m_zmin + m_nz * m_dz; }
    float getDx() const override { return m_dx; }
    float getDy() const override { return m_dy; }
    float getDz() const override { return m_dz; }
    int getNx() const override { return m_nx; }
    int getNy() const override { return m_ny; }
    int getNz() const override { return m_nz; }

    SPHGaugeSample3D sampleGauge3D(double gx, double gy, double gz) const override;
    void extractSlice3D(const std::string& axis, double offset, int res_u, int res_v,
                        std::vector<float>& out_p, std::vector<float>& out_rho,
                        std::vector<float>& out_vel, std::vector<float>& out_vm,
                        std::vector<float>& out_dmg) const override;
    MPMVTKSnapshot3D extractVTKSnapshot(
        bool has_vel = true, bool has_stress = true, bool has_strain = true,
        bool has_damage = true, bool has_temp = true, bool has_pressure = true,
        bool has_material_id = true, bool has_object_id = true,
        bool has_particle_density = true,
        const MPMVTKDiagFlags& diag = MPMVTKDiagFlags{}) const override;
    void exportViewportParticles(std::vector<MPMParticle3D>& out_particles, int stride = 1) const override;
    void extractTelemetryToHost(std::vector<float>& out_particles, int stride = 1) const override;
    void computeConservationTotals(double& total_mass, double mom[3], double& e_kin, double& e_int) const override;

    // Direct SoA access for V&V benchmarks & CUDA host staging
    SPHParticleSoA3D<RealType>& getSoA() { return m_soa; }
    const SPHParticleSoA3D<RealType>& getSoA() const { return m_soa; }
    const std::vector<MPMDetonator3D>& getDetonators() const { return m_detonators; }
    const std::vector<SPHRigidBoxObstacle3D>& getRigidBoxes() const { return m_rigid_boxes; }
    MPMBoundaryCondition3D getBC(int face) const { return m_bcs[face]; }
    const LysmerDashpotParams& getLysmerParams() const { return m_lysmer; }
    const RealType* getGravityVec() const { return m_gravity; }
    bool hasGravity() const { return m_has_gravity; }
    RealType getBaseH() const { return m_h_base; }
    RealType getContactBaseDp() const { return m_dp_contact_base; }
    bool hasMultiSolidGroups() const { return m_has_multi_solid_groups; }
    uint32_t getBardenCap() const { return m_barden_cap; }

protected:
    // Internal hot-path stages (zero dynamic memory allocation inside stepWithDt!)
    void buildSpatialHash3Level();
    void sortParticlesMortonZOrder();
    void computeRenormalizationAndGradients();
    void computeTransportVelocityALE(RealType dt);
    void computePairwiseForcesAndRates(RealType dt);
    void applyBoundaryTractionsAndObstacles(RealType dt);
    void resolveKinematicSolidContact(RealType dt);
    void updateDetonators(RealType dt);
    void performGasParticleSplitting();
    void refreshDiagnostics();

    SPHSolverConfig3D m_cfg{};
    SPHParticleSoA3D<RealType> m_soa{};
    SPHParticleSoA3D<RealType> m_sort_scratch{}; // Pre-allocated ping-pong buffer for Morton sort & RK2/3

    // RK2 / RK3 pre-allocated stage backup buffers (zero allocation when SymplecticLeapfrog active)
    std::vector<RealType> m_rk_x0, m_rk_y0, m_rk_z0;
    std::vector<RealType> m_rk_px0, m_rk_py0, m_rk_pz0;
    std::vector<RealType> m_rk_m0, m_rk_vol0_stage, m_rk_Etot0;

    // 3-Level Compact Unbounded Spatial Hash Tables (O(N_particles) memory, zero volumetric grid)
    uint32_t m_hash_size{1024};
    uint32_t m_hash_mask{1023};
    std::vector<int32_t> m_cell_head[3];      // [level][hash_slot] -> first particle index or -1
    std::vector<int32_t> m_particle_next;     // [p_idx] -> next particle index in same (level, slot) chain
    std::vector<int32_t> m_cell_ix, m_cell_iy, m_cell_iz;
    RealType m_level_h_max[3]{static_cast<RealType>(0.0), static_cast<RealType>(0.0), static_cast<RealType>(0.0)};
    uint32_t m_level_count[3]{0u, 0u, 0u};

    // Multi-Resolution Sparse Nodal Bardenhagen Contact Hash (0 B when < 2 solid groups)
    RealType m_dp_contact_base{static_cast<RealType>(0.001)};
    RealType m_dp_contact_max{static_cast<RealType>(0.001)};
    bool m_has_multi_solid_groups{false};
    uint32_t m_barden_cap{0u};
    uint32_t m_barden_mask{0u};
    std::vector<uint64_t> m_bng_keys, m_bnt_keys;
    std::vector<RealType> m_bng_data;  // [7 * m_barden_cap]: m, px/dvx, py/dvy, pz/dvz, gx/de, gy, gz
    std::vector<int32_t>  m_bnt_slots; // [6 * m_barden_cap]: up to 6 bng slot indices per shared node

    // Morton Z-Order Radix Sort Scratch (zero allocation in step)
    std::vector<uint64_t> m_morton_keys, m_morton_keys_tmp;
    std::vector<uint32_t> m_sort_perm, m_sort_perm_tmp;

    // Temporary Seeder (cleared & shrunk to 0 bytes in finalizeInitialization!)
    std::unique_ptr<MPMSolver3D> m_seeder;
    struct RawSeedParticle {
        int obj_id;
        double x, y, z, vx, vy, vz, mass, vol, rho, p, e_int, h_init, temp;
    };
    std::vector<RawSeedParticle> m_raw_seeds;

    std::vector<MaterialTable3D> m_material_tables;
    std::vector<SPHALEMode> m_obj_ale_mode;
    std::vector<int> m_obj_contact_group;
    std::vector<uint8_t> m_obj_kinematic_flags;
    std::vector<MPMDetonator3D> m_detonators;
    std::vector<SPHRigidBoxObstacle3D> m_rigid_boxes;

    // Domain bounds (for optional seeding reference & boundary planes; no volumetric grid allocated)
    int m_nx{32}, m_ny{32}, m_nz{32};
    float m_dx{0.01f}, m_dy{0.01f}, m_dz{0.01f};
    float m_xmin{0.0f}, m_ymin{0.0f}, m_zmin{0.0f};
    MPMBoundaryCondition3D m_bcs[6]{
        MPMBoundaryCondition3D::Transmitting, MPMBoundaryCondition3D::Transmitting,
        MPMBoundaryCondition3D::Transmitting, MPMBoundaryCondition3D::Transmitting,
        MPMBoundaryCondition3D::Transmitting, MPMBoundaryCondition3D::Transmitting
    };
    LysmerDashpotParams m_lysmer{};
    RealType m_gravity[3]{static_cast<RealType>(0), static_cast<RealType>(0), static_cast<RealType>(0)};
    bool m_has_gravity{false};

    RealType m_h_base{static_cast<RealType>(0.01)};
    RealType m_h_max_cur{static_cast<RealType>(0.02)};
    double m_sim_time{0.0};
    int m_step_count{0};
    float m_last_dt{0.0f};
    float m_last_cfl{0.40f};
    float m_last_v_max{0.0f};
    float m_initial_dt{0.0f};
    bool m_terminated{false};
    bool m_initialized{false};

    size_t m_active_count{0};
    size_t m_eroded_count{0};
    size_t m_split_count{0};
    float m_avg_neighbors{0.0f};
    float m_max_h_ratio{1.0f};
};

} // namespace Blast

#endif // SPH_SOLVER_3D_HPP

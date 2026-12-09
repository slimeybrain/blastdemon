#ifndef FEM_SOLVER_3D_HPP
#define FEM_SOLVER_3D_HPP

#include "mpm_solver_3d.hpp"
#include "cfd_eos_water.hpp"
#include "materials/ConstitutiveDispatcher.hpp"
#include "materials/WeibullHeterogeneity.hpp"
#include <vector>
#include <array>
#include <memory>
#include <string>
#include <cmath>
#include <algorithm>
#include <unordered_map>
#include <cstdint>

#ifdef __CUDACC__
#include <cuda_runtime.h>
#define HD_FEM_FUNC __host__ __device__
#else
#define HD_FEM_FUNC
#endif

namespace Blast {

enum class FEMIntegrationScheme {
    OnePointFB,       // 1-Point Reduced Integration with Flanagan-Belytschko Hourglass Control
    OnePointKF,       // 1-Point Reduced Integration with Kosloff-Frazier Stabilization
    FullGauss8,       // 8-Point (2x2x2) Gauss Quadrature Integration
    SelectiveReduced  // Selective Reduced Integration (SRI / B-bar volumetric anti-locking)
};

enum class FEMHourglassModel {
    FlanaganBelytschkoStiffness,
    FlanaganBelytschkoViscous,
    KosloffFrazier
};

enum class FEMContactSearchMethod {
    HierarchicalOctaveGrid, // Multi-Level Octave Spatial Hash Grid
    LinearBVH,              // GPU Linear Bounding Volume Hierarchy with 30-Bit Morton Codes
    ElementPinball          // Belytschko-Neal (1991) 4-Octave Surface-Only Element-Center Pinball Eroding Self-Contact
};

enum class FEMDomainBoundaryCondition : int {
    Infinite = 0,     // Unbounded space (infinite spatial hash)
    Transmitting = 1, // Outflow / terminate free eroded pinballs exiting domain box
    Reflecting = 2,   // Frictionless reflecting / symmetry wall (zero normal penetration, tangential free)
    RigidWall = 3     // Frictional rigid wall (bounce/stop + Coulomb friction)
};

enum class FEMElementFormulation : int8_t {
    Auto = -1,
    Hex8_OnePoint = 0,
    Hex8_SRI = 1,
    Hex8_FullGauss8 = 2,
    Tet4_Standard = 3,
    Tet4_ANP = 4
};

template <typename T>
struct BlastPhysicsParams {
    T bulk_viscosity_b1{0.06f};   // Linear artificial bulk viscosity coefficient
    T bulk_viscosity_b2{1.20f};   // Quadratic (Von Neumann-Richtmyer) bulk viscosity coefficient
    T cowper_symonds_C{40.0f};     // Cowper-Symonds strain rate constant C (1/s)
    T cowper_symonds_P{5.0f};      // Cowper-Symonds strain rate exponent P
    T taylor_quinney_factor{0.9f}; // Fraction of plastic work converted to heat (0.9)
    bool convert_failed_elements_to_mpm{false}; // Global conversion of failed FEM elements to MPM debris
    int mpm_particles_per_failed_element{8};    // Particles generated per failed element (1, 8, or 27)
    bool enable_heterogeneity{false};           // Global toggle for spatial Weibull flaw scatter (false = homogeneous)
    T material_heterogeneity{0.08f};            // Spatial Weibull material strength variance (0.0 to 0.30)
    T weibull_modulus{0.0f};                    // Weibull shape modulus m_w (0.0 = use material_heterogeneity)
    T weibull_scale{1.0f};                      // Weibull scale parameter eta_w
    T weibull_ref_volume{0.0f};                 // Reference flaw volume V_ref (m^3); <= 0 = scale-free RVE scatter
    T weibull_corr_length{0.0f};                // Physical microstructural correlation length l_corr (m)
    bool enable_anisotropy{false};               // Global toggle for directional material anisotropy
    T anisotropy_ratio{1.0f};                   // Transverse-to-longitudinal strength ratio (1.0 = isotropic)
    T anisotropy_dir[3]{1.0f, 0.0f, 0.0f};       // Directional orientation unit vector
    T debris_velocity_smoothing{0.25f};         // Inter-element debris birth velocity smoothing factor (0.0 to 1.0)
    T debris_clumping{0.40f};                   // Multi-element aggregate clumping cohesion (0.0 for soil/water, 0.4 concrete, 0.8+ steel)
    int debris_max_clump_size{8};               // Maximum adjacent elements fused into a single fragment boulder/shred (1 to 64)
    int random_seed{42};                        // Persistent random seed for exact deterministic repeatability
    bool enable_directional_crack_band{true};   // Global toggle for Bažant directional crack band angle normalization
    bool enable_nonlocal_damage{true};          // Global toggle for spatial non-local damage regularization
    bool enable_cohesive_splitting{false};      // Option C: Topological cohesive facet node-splitting into independent Lagrangian fragments
    T cohesive_fracture_energy{1000.0f};        // Mode-I/II cohesive fracture energy G_c (J/m^2) for inter-element softening
};

template <typename T>
struct FEMErosionCriteria {
    T timestep_erosion_factor{0.10f};  // Erode when dt_e <= eta * dt_e,0 (default 0.10)
    T failure_strain{0.50f};           // Equivalent plastic strain threshold
    T tensile_failure_stress{600.0e6f};// Tensile failure stress threshold (Pa)
    T min_volume_ratio{0.02f};         // V / V0 minimum compression ratio limit
    T max_volume_ratio{5.00f};         // V / V0 maximum expansion ratio limit (HE auto-exempted up to 50.0)
    T max_damage{1.0f};                // Johnson-Cook cumulative damage threshold D >= 1.0
    T crack_open_erosion_ratio{0.0f};  // When > 1.0 (e.g. 1.30), damage erosion requires V/V0 >= ratio (compression-safe brittle fracture)
    bool enable_timestep_erosion{false};
    bool enable_strain_erosion{false};
    bool enable_stress_erosion{false};
    bool enable_damage_erosion{false};
    bool erode_to_pinballs{false};     // Convert eroded elements into free momentum-conserving DEM pinballs
};

template <typename T>
struct alignas(32) FEMNode3D {
    T x[3];         // Current nodal position (x, y, z)
    T x0[3];        // Initial reference nodal position (x0, y0, z0)
    T v[3];         // Nodal velocity (vx, vy, vz)
    T a[3];         // Nodal acceleration (ax, ay, az)
    T f_ext[3];     // External forces (FSI, pressure, gravity)
    T f_int[3];     // Internal stress forces
    T f_contact[3]; // Frictional penalty contact forces
    T m{0.0f};      // Lumped mass
    bool is_fixed[3]{false, false, false}; // Constrained degrees of freedom (SPC)
    bool is_prescribed[3]{false, false, false}; // Prescribed nonzero velocity degrees of freedom
    bool is_eroded{false};
    int64_t lsdyna_id{-1}; // Original LS-DYNA node ID
};

template <typename T>
struct alignas(32) FEMGaussPointHistory3D {
    T F_gp[8][3][3];
    T s_dev_gp[8][3][3];
    T ep_bar_gp[8];
    T temp_gp[8];
    T damage_gp[8];
    T lambda_gp[8];
    T p_gp[8];
    T e_int_gp[8];
};

template <typename T>
struct alignas(32) FEMElement3D {
    int node_ids[8];     // 8 node indices forming Hex8 element (or {n0,n1,n2,n3,n3,n3,n3,n3} for Tet4)
    T V0{0.0f};          // Initial reference element volume
    T V{0.0f};           // Current element volume
    T dt0{1.0e30f};      // Baseline initial acoustic timestep at t=0
    T F[3][3];           // Deformation gradient tensor (3x3)
    T s_dev[3][3];       // Deviatoric Cauchy stress tensor (3x3 symmetric)
    T sigma[3][3];       // Cauchy stress tensor (3x3 symmetric)
    T ep_bar{0.0f};      // Equivalent plastic strain
    T temperature{293.0f}; // Local temperature (K)
    T damage{0.0f};      // Scalar damage D in [0, 1]
    T lambda{0.0f};      // Reaction progress [0, 1] or modified damage scaling parameter (K&C / CSCM cap)
    T q_visc{0.0f};      // Artificial bulk viscosity pressure
    T e_int{0.0f};       // Specific internal energy (J/kg) for JWL / Davis / Mie-Grüneisen
    T t_arrival{1.0e30f};// Programmed burn detonation wavefront arrival time (s)
    T s_shock{0.0f};     // Latched CREST shock entropy (J/(kg*K))
    T v_min{1.0f};       // Minimum relative volume V/V0 reached during shock compression
    bool is_eroded{false};
    bool mpm_converted{false}; // Converted to MPM debris particles
    bool is_detached{false};   // True once Option C cohesive node-splitting has detached this element
    int8_t element_formulation{-1}; // FEMElementFormulation override (-1 = solver default)
    int8_t hourglass_model{-1};     // FEMHourglassModel override (-1 = solver default)
    float hourglass_coeff{-1.0f};   // Hourglass coeff override (< 0 = solver default)
    int decay_step{0};   // Multi-step cohesive traction decay counter for soft stress release
    int mat_id{0};       // Material Table ID
    int part_id{0};      // LS-DYNA Part ID
    int64_t lsdyna_id{-1}; // Original LS-DYNA element ID
};

enum class FEMBeamFormulation {
    AxialTruss1D,     // Fast 1D axial tension/compression (3 DOFs/node, 0 rotational memory)
    TimoshenkoBeam3D  // Full 3D Timoshenko structural beam (6 DOFs/node: axial, biaxial bending, shear, torsion, plastic hinges)
};

template <typename T>
struct alignas(32) FEMTrussElement3D {
    int node_ids[2];        // 8 bytes (2 node indices)
    T A{0.0f};              // 4 bytes (Cross-sectional area)
    T L0{0.0f};             // 4 bytes (Reference length at t=0)
    T eps_p{0.0f};          // 4 bytes (Signed axial plastic strain)
    T ep_bar{0.0f};         // 4 bytes (Accumulated equivalent plastic strain)
    T sigma{0.0f};          // 4 bytes (Current axial Cauchy stress)
    T failure_strain{0.20f};// 4 bytes (Plastic failure strain)
    int mat_id{0};          // 2 bytes (Material table index)
    int part_id{0};         // 2 bytes (Part ID)
    bool is_eroded{false};  // 1 byte
    int64_t lsdyna_id{-1};  // Original LS-DYNA element ID
};

template <typename T>
struct alignas(64) FEMBeam3DElement {
    int node_ids[2];            // 2 global translational node indices
    int rot_node_ids[2];        // 2 indices into m_rot_nodes sparse table
    T A{0.0f};                  // Cross-sectional area
    T d{0.012f};                // Cross-section diameter (for circular rebar)
    T I2{0.0f}, I3{0.0f};       // Area moments of inertia
    T J{0.0f};                  // Torsional polar constant
    T Zp{0.0f};                 // Plastic section modulus
    T L0{0.0f};                 // Reference length at t=0
    T e2[3]{0, 1, 0};           // Co-rotational cross-section triad axis 2
    T e3[3]{0, 0, 1};           // Co-rotational cross-section triad axis 3
    T kappa2{0.0f}, kappa3{0.0f};// Bending curvatures about e2 and e3
    T gamma12{0.0f}, gamma13{0.0f}; // Transverse shear strains
    T kappa_tor{0.0f};          // Torsional twist angle per unit length
    T eps_p{0.0f};              // Signed axial plastic strain
    T ep_bar{0.0f};             // Accumulated equivalent plastic strain
    T N{0.0f};                  // Current axial force resultant (N)
    T V2{0.0f}, V3{0.0f};       // Current transverse shear force resultants (N)
    T M2{0.0f}, M3{0.0f};       // Current bending moment resultants (N*m)
    T T_tor{0.0f};              // Current torsional moment resultant (N*m)
    T failure_strain{0.20f};    // Plastic failure strain
    bool is_eroded{false};      // Erosion flag
    int mat_id{0};              // Material table index
    int part_id{0};             // Part ID
    int64_t lsdyna_id{-1};      // Original LS-DYNA element ID
};

template <typename T>
struct alignas(32) FEMNodeRotationalState3D {
    int global_node_id{-1};                // Index pointing back to global m_nodes array
    T omega[3]{0.0f, 0.0f, 0.0f};          // Nodal angular velocity (rad/s)
    T alpha[3]{0.0f, 0.0f, 0.0f};          // Nodal angular acceleration (rad/s^2)
    T m_int[3]{0.0f, 0.0f, 0.0f};          // Internal bending/torsional moment (N*m)
    T m_ext[3]{0.0f, 0.0f, 0.0f};          // External applied moment (N*m)
    T I_rot{0.0f};                         // Lumped scalar rotational inertia
    bool is_fixed[3]{false, false, false}; // Rotational SPC constraints (Rx, Ry, Rz)
};

template <typename T>
struct FEMFacet3D {
    int node_ids[4];   // 4 nodes forming a quadrilateral boundary facet
    T normal[3];       // Outward unit normal vector (nx, ny, nz)
    T area{0.0f};      // Facet surface area
    T bbox_min[3]{0.0f, 0.0f, 0.0f}; // Precomputed AABB minimum bounds (with margin)
    T bbox_max[3]{0.0f, 0.0f, 0.0f}; // Precomputed AABB maximum bounds (with margin)
    int element_id{-1};
    int part_id{-1};
    bool is_eroded{false};
};

// Bit flags for FEMPinball3D::flags (strict 1:1 CPU/GPU parity)
constexpr uint32_t FEM_PINBALL_ACTIVE      = 1u << 0; // Active intact surface element OR active free eroded debris
constexpr uint32_t FEM_PINBALL_FREE_DEBRIS = 1u << 1; // Eroded element living as a free ballistic DEM pinball
constexpr uint32_t FEM_PINBALL_TET4        = 1u << 2; // Source element is Tet4 (else Hex8)
constexpr uint32_t FEM_PINBALL_EXPOSED     = 1u << 3; // Intact element has >= 1 exposed boundary/eroded face

template <typename T>
struct alignas(16) FEMPinball3D {
    T x[3]{0, 0, 0};       // Inscribed sphere center (Hex8 centroid or Tet4 exact incenter)
    T v[3]{0, 0, 0};       // Mass-weighted velocity
    T m{0};                // Element mass (rho_0 * V0)
    T R{0};                // Contact radius = pinball_radius_scale * r_inscribed
    T temperature{293};    // Element/debris temperature (K) for thermal telemetry & Blender sparks
    int elem_id{-1};       // Source element index
    int part_id{-1};       // Part ID
    int mat_id{0};         // Material ID
    uint32_t flags{0};     // Bitmask: FEM_PINBALL_*
    T tet_w[4]{static_cast<T>(0.25f), static_cast<T>(0.25f), static_cast<T>(0.25f), static_cast<T>(0.25f)}; // Exact Tet4 incenter weights
};

// Shared infinite signed-integer 3D spatial hash for 4-Octave Element Pinball Contact
HD_FEM_FUNC inline uint32_t femPinballHashCell3D(int cx, int cy, int cz, uint32_t table_size) {
    const uint32_t h = (static_cast<uint32_t>(cx) * 73856093u) ^
                       (static_cast<uint32_t>(cy) * 19349663u) ^
                       (static_cast<uint32_t>(cz) * 83492791u);
    return h & (table_size - 1u);
}

// Compute exact inscribed sphere center, velocity, radius, and barycentric weights for Hex8 or Tet4
template <typename T>
HD_FEM_FUNC inline void computeElementPinballGeometry(
    const FEMElement3D<T>& elem,
    const FEMNode3D<T>* nodes,
    T radius_scale,
    bool is_tet4,
    T x_out[3],
    T v_out[3],
    T& r_out,
    T tet_w_out[4])
{
    if (!is_tet4) {
        x_out[0] = x_out[1] = x_out[2] = static_cast<T>(0);
        v_out[0] = v_out[1] = v_out[2] = static_cast<T>(0);
        for (int k = 0; k < 8; ++k) {
            const int nid = elem.node_ids[k];
            x_out[0] += nodes[nid].x[0]; x_out[1] += nodes[nid].x[1]; x_out[2] += nodes[nid].x[2];
            v_out[0] += nodes[nid].v[0]; v_out[1] += nodes[nid].v[1]; v_out[2] += nodes[nid].v[2];
        }
        const T inv8 = static_cast<T>(0.125f);
        x_out[0] *= inv8; x_out[1] *= inv8; x_out[2] *= inv8;
        v_out[0] *= inv8; v_out[1] *= inv8; v_out[2] *= inv8;
        const T V_ref = (elem.V0 > static_cast<T>(1.0e-30f)) ? elem.V0 : static_cast<T>(1.0e-12f);
        // Exact inscribed half-thickness for general Hex8 (exact 0.5*h for cubes, exact 0.5*t for thin plates):
        // For brick a x b x c, max face area A_max = max(ab, bc, ac), so 0.5 * V0 / A_max = 0.5 * min(a, b, c).
        auto quadArea0 = [&](int a, int b, int c, int d) -> T {
            const T d1x = nodes[c].x0[0] - nodes[a].x0[0];
            const T d1y = nodes[c].x0[1] - nodes[a].x0[1];
            const T d1z = nodes[c].x0[2] - nodes[a].x0[2];
            const T d2x = nodes[d].x0[0] - nodes[b].x0[0];
            const T d2y = nodes[d].x0[1] - nodes[b].x0[1];
            const T d2z = nodes[d].x0[2] - nodes[b].x0[2];
            const T cx = d1y * d2z - d1z * d2y;
            const T cy = d1z * d2x - d1x * d2z;
            const T cz = d1x * d2y - d1y * d2x;
            return static_cast<T>(0.5f) * sqrt(cx * cx + cy * cy + cz * cz);
        };
        const int n0 = elem.node_ids[0], n1 = elem.node_ids[1], n2 = elem.node_ids[2], n3 = elem.node_ids[3];
        const int n4 = elem.node_ids[4], n5 = elem.node_ids[5], n6 = elem.node_ids[6], n7 = elem.node_ids[7];
        T A_max = quadArea0(n0, n1, n2, n3);
        const T Af1 = quadArea0(n4, n5, n6, n7); if (Af1 > A_max) A_max = Af1;
        const T Af2 = quadArea0(n0, n1, n5, n4); if (Af2 > A_max) A_max = Af2;
        const T Af3 = quadArea0(n2, n3, n7, n6); if (Af3 > A_max) A_max = Af3;
        const T Af4 = quadArea0(n1, n2, n6, n5); if (Af4 > A_max) A_max = Af4;
        const T Af5 = quadArea0(n0, n3, n7, n4); if (Af5 > A_max) A_max = Af5;
        const T r_cube = static_cast<T>(0.5f) * cbrt(V_ref);
        const T r_in = (A_max > static_cast<T>(1.0e-24f))
            ? ((static_cast<T>(0.5f) * V_ref / A_max < r_cube) ? (static_cast<T>(0.5f) * V_ref / A_max) : r_cube)
            : r_cube;
        r_out = radius_scale * r_in;
        tet_w_out[0] = tet_w_out[1] = tet_w_out[2] = tet_w_out[3] = static_cast<T>(0.25f);
        return;
    }

    // Tet4: exact inscribed sphere from reference vertices x0 -> r_in = 3*V0 / (A0+A1+A2+A3), w_k = A_k / A_total
    const int n0 = elem.node_ids[0], n1 = elem.node_ids[1], n2 = elem.node_ids[2], n3 = elem.node_ids[3];
    auto triArea = [&](int a, int b, int c) -> T {
        const T ux = nodes[b].x0[0] - nodes[a].x0[0];
        const T uy = nodes[b].x0[1] - nodes[a].x0[1];
        const T uz = nodes[b].x0[2] - nodes[a].x0[2];
        const T vx = nodes[c].x0[0] - nodes[a].x0[0];
        const T vy = nodes[c].x0[1] - nodes[a].x0[1];
        const T vz = nodes[c].x0[2] - nodes[a].x0[2];
        const T cx = uy * vz - uz * vy;
        const T cy = uz * vx - ux * vz;
        const T cz = ux * vy - uy * vx;
        return static_cast<T>(0.5f) * sqrt(cx * cx + cy * cy + cz * cz);
    };
    const T A0 = triArea(n1, n2, n3);
    const T A1 = triArea(n0, n2, n3);
    const T A2 = triArea(n0, n1, n3);
    const T A3 = triArea(n0, n1, n2);
    const T A_tot = A0 + A1 + A2 + A3;
    if (A_tot > static_cast<T>(1.0e-24f)) {
        const T invA = static_cast<T>(1.0f) / A_tot;
        tet_w_out[0] = A0 * invA;
        tet_w_out[1] = A1 * invA;
        tet_w_out[2] = A2 * invA;
        tet_w_out[3] = A3 * invA;
        const T V_ref = (elem.V0 > static_cast<T>(1.0e-30f)) ? elem.V0 : static_cast<T>(1.0e-12f);
        const T r_in = (static_cast<T>(3.0f) * V_ref) * invA;
        r_out = radius_scale * r_in;
    } else {
        tet_w_out[0] = tet_w_out[1] = tet_w_out[2] = tet_w_out[3] = static_cast<T>(0.25f);
        const T V_ref = (elem.V0 > static_cast<T>(1.0e-30f)) ? elem.V0 : static_cast<T>(1.0e-12f);
        r_out = radius_scale * static_cast<T>(0.416f) * cbrt(V_ref);
    }
    x_out[0] = tet_w_out[0] * nodes[n0].x[0] + tet_w_out[1] * nodes[n1].x[0] + tet_w_out[2] * nodes[n2].x[0] + tet_w_out[3] * nodes[n3].x[0];
    x_out[1] = tet_w_out[0] * nodes[n0].x[1] + tet_w_out[1] * nodes[n1].x[1] + tet_w_out[2] * nodes[n2].x[1] + tet_w_out[3] * nodes[n3].x[1];
    x_out[2] = tet_w_out[0] * nodes[n0].x[2] + tet_w_out[1] * nodes[n1].x[2] + tet_w_out[2] * nodes[n2].x[2] + tet_w_out[3] * nodes[n3].x[2];
    v_out[0] = tet_w_out[0] * nodes[n0].v[0] + tet_w_out[1] * nodes[n1].v[0] + tet_w_out[2] * nodes[n2].v[0] + tet_w_out[3] * nodes[n3].v[0];
    v_out[1] = tet_w_out[0] * nodes[n0].v[1] + tet_w_out[1] * nodes[n1].v[1] + tet_w_out[2] * nodes[n2].v[1] + tet_w_out[3] * nodes[n3].v[1];
    v_out[2] = tet_w_out[0] * nodes[n0].v[2] + tet_w_out[1] * nodes[n1].v[2] + tet_w_out[2] * nodes[n2].v[2] + tet_w_out[3] * nodes[n3].v[2];
}

// Per-pair contact overrides (e.g. from fem_contacts[] cards with master_part_id / slave_part_id).
// part_a <= 0 or part_b <= 0 acts as a wildcard matching any part.
template <typename T>
struct FEMContactPairParam {
    int part_a{-1};
    int part_b{-1};
    T mu_static{static_cast<T>(0.3f)};
    T mu_kinetic{static_cast<T>(0.2f)};
    T penalty_scale{static_cast<T>(1.0f)};
    T damping{static_cast<T>(0.20f)};
};

template <typename T>
HD_FEM_FUNC inline void resolveFEMContactPair(
    int part_i, int part_j,
    const FEMContactPairParam<T>* pairs, int num_pairs,
    T default_mu_s, T default_mu_k, T default_penalty, T default_damping,
    T& out_mu_s, T& out_mu_k, T& out_penalty, T& out_damping)
{
    out_mu_s = default_mu_s;
    out_mu_k = default_mu_k;
    out_penalty = default_penalty;
    out_damping = default_damping;
    if (!pairs || num_pairs <= 0) return;
    for (int k = 0; k < num_pairs; ++k) {
        const int a = pairs[k].part_a;
        const int b = pairs[k].part_b;
        const bool match_fwd = (a <= 0 || a == part_i) && (b <= 0 || b == part_j);
        const bool match_rev = (a <= 0 || a == part_j) && (b <= 0 || b == part_i);
        if (match_fwd || match_rev) {
            out_mu_s = pairs[k].mu_static;
            out_mu_k = pairs[k].mu_kinetic;
            out_penalty = pairs[k].penalty_scale;
            out_damping = pairs[k].damping;
        }
    }
}

// Fast register-only check: do two intact FEM elements share any corner node ID?
template <typename T>
HD_FEM_FUNC inline bool femElementsShareNode(const FEMElement3D<T>& a, bool a_tet, const FEMElement3D<T>& b, bool b_tet) {
    const int na = a_tet ? 4 : 8;
    const int nb = b_tet ? 4 : 8;
    for (int i = 0; i < na; ++i) {
        const int ni = a.node_ids[i];
        for (int j = 0; j < nb; ++j) {
            if (ni == b.node_ids[j]) return true;
        }
    }
    return false;
}

// Belytschko-Neal (1991) single-step non-penetration velocity impulse + stick-slip Coulomb friction on pair (A, B).
// Returns true if overlapping; writes impulse J_on_A[3] applied to A (equal & opposite -J_on_A on B).
template <typename T>
HD_FEM_FUNC inline bool computePinballPairImpulse(
    const T xA[3], const T vA[3], T mA, T rA,
    const T xB[3], const T vB[3], T mB, T rB,
    T dt, T mu_kinetic, T jacobi_omega,
    T J_on_A[3],
    T mu_static_in = static_cast<T>(-1.0f))
{
    const T dx = xB[0] - xA[0];
    const T dy = xB[1] - xA[1];
    const T dz = xB[2] - xA[2];
    const T r_sum = rA + rB;
    const T d2 = dx * dx + dy * dy + dz * dz;
    if (d2 >= r_sum * r_sum) return false;

    T d, nx, ny, nz;
    if (d2 > static_cast<T>(1.0e-24f)) {
        d = sqrt(d2);
        const T inv_d = static_cast<T>(1.0f) / d;
        nx = dx * inv_d; ny = dy * inv_d; nz = dz * inv_d; // A -> B
    } else {
        // Coincident pinball centers: deterministic separation normal along +Z
        d = static_cast<T>(0.0f);
        nx = static_cast<T>(0.0f); ny = static_cast<T>(0.0f); nz = static_cast<T>(1.0f);
    }
    const T pen = r_sum - d;
    if (pen <= static_cast<T>(1.0e-6f) * r_sum) return false;

    const T rvx = vB[0] - vA[0];
    const T rvy = vB[1] - vA[1];
    const T rvz = vB[2] - vA[2];
    const T vn = rvx * nx + rvy * ny + rvz * nz; // < 0 when approaching

    const T dt_safe = (dt > static_cast<T>(1.0e-12f)) ? dt : static_cast<T>(1.0e-12f);
    // Energy-passive normal velocity arrest + gentle, strictly bounded Baumgarte overlap recovery.
    // Never adds extra kick when pairs are already separating faster than v_push.
    const T slop = static_cast<T>(0.01f) * r_sum;
    const T pen_excess = (pen > slop) ? (pen - slop) : static_cast<T>(0.0f);
    const T pen_cap = static_cast<T>(0.10f) * r_sum;
    const T pen_eff = (pen_excess < pen_cap) ? pen_excess : pen_cap;
    const T beta = static_cast<T>(0.02f);
    const T v_push = beta * (pen_eff / dt_safe);
    const T v_corr = (vn < v_push) ? (v_push - vn) : static_cast<T>(0.0f);
    if (v_corr <= static_cast<T>(0.0f)) return false;

    const T inv_mA = (mA > static_cast<T>(1.0e-20f)) ? (static_cast<T>(1.0f) / mA) : static_cast<T>(0.0f);
    const T inv_mB = (mB > static_cast<T>(1.0e-20f)) ? (static_cast<T>(1.0f) / mB) : static_cast<T>(0.0f);
    const T inv_m_sum = inv_mA + inv_mB;
    if (inv_m_sum <= static_cast<T>(1.0e-30f)) return false;
    const T m_eff = static_cast<T>(1.0f) / inv_m_sum;

    // Normal impulse magnitude (pushes A along -n and B along +n)
    T Jn = jacobi_omega * m_eff * v_corr;

    // Tangential stick-slip Coulomb friction impulse
    const T mu_s = (mu_static_in >= static_cast<T>(0.0f)) ? mu_static_in : mu_kinetic;
    const T vtx = rvx - vn * nx;
    const T vty = rvy - vn * ny;
    const T vtz = rvz - vn * nz;
    const T vt_mag = sqrt(vtx * vtx + vty * vty + vtz * vtz);
    T Jtx = static_cast<T>(0), Jty = static_cast<T>(0), Jtz = static_cast<T>(0);
    if (vt_mag > static_cast<T>(1.0e-9f) && (mu_kinetic > static_cast<T>(0.0f) || mu_s > static_cast<T>(0.0f))) {
        const T Jt_trial = jacobi_omega * m_eff * vt_mag;
        const T Jt_static = mu_s * Jn;
        const T Jt = (Jt_trial <= Jt_static) ? Jt_trial : (mu_kinetic * Jn);
        const T inv_vt = static_cast<T>(1.0f) / vt_mag;
        // Pulls A along +v_t (matching B's tangential velocity)
        Jtx = Jt * vtx * inv_vt;
        Jty = Jt * vty * inv_vt;
        Jtz = Jt * vtz * inv_vt;
    }

    T Jx = -Jn * nx + Jtx;
    T Jy = -Jn * ny + Jty;
    T Jz = -Jn * nz + Jtz;

    // CFL-bounded pairwise impulse realizability guard (Directive 19)
    const T h_min = static_cast<T>(2.0f) * ((rA < rB) ? rA : rB);
    const T dv_cap = static_cast<T>(0.5f) * h_min / dt_safe;
    const T J_mag = sqrt(Jx * Jx + Jy * Jy + Jz * Jz);
    const T max_inv_m = (inv_mA > inv_mB) ? inv_mA : inv_mB;
    if (J_mag * max_inv_m > dv_cap && J_mag > static_cast<T>(1.0e-20f)) {
        const T sc = dv_cap / (J_mag * max_inv_m);
        Jx *= sc; Jy *= sc; Jz *= sc;
    }

    J_on_A[0] = Jx;
    J_on_A[1] = Jy;
    J_on_A[2] = Jz;
    return true;
}

// Apply 6-face domain boundary conditions to a free eroded pinball (identical on CPU and GPU)
template <typename T>
HD_FEM_FUNC inline void applyPinballDomainBC(
    T x[3], T v[3], T R, uint32_t& flags,
    T xmin, T xmax, T ymin, T ymax, T zmin, T zmax,
    const int bc[6], T mu_kinetic, T restitution)
{
    const T bmin[3] = {xmin, ymin, zmin};
    const T bmax[3] = {xmax, ymax, zmax};
    for (int axis = 0; axis < 3; ++axis) {
        const int bc_lo = bc[axis * 2 + 0];
        const int bc_hi = bc[axis * 2 + 1];
        if (bc_lo != 0 && x[axis] - R < bmin[axis]) {
            if (bc_lo == 1) { // Transmitting -> deactivate exited debris
                flags &= ~FEM_PINBALL_ACTIVE;
                return;
            }
            x[axis] = bmin[axis] + R;
            if (v[axis] < static_cast<T>(0.0f)) {
                const T vn_old = -v[axis];
                v[axis] = restitution * vn_old;
                if (bc_lo == 3 && mu_kinetic > static_cast<T>(0.0f)) { // RigidWall friction
                    const int a1 = (axis + 1) % 3, a2 = (axis + 2) % 3;
                    const T vt = sqrt(v[a1] * v[a1] + v[a2] * v[a2]);
                    if (vt > static_cast<T>(1.0e-9f)) {
                        const T dv_f = mu_kinetic * (static_cast<T>(1.0f) + restitution) * vn_old;
                        const T sc = (dv_f >= vt) ? static_cast<T>(0.0f) : ((vt - dv_f) / vt);
                        v[a1] *= sc; v[a2] *= sc;
                    }
                }
            }
        }
        if (bc_hi != 0 && x[axis] + R > bmax[axis]) {
            if (bc_hi == 1) { // Transmitting
                flags &= ~FEM_PINBALL_ACTIVE;
                return;
            }
            x[axis] = bmax[axis] - R;
            if (v[axis] > static_cast<T>(0.0f)) {
                const T vn_old = v[axis];
                v[axis] = -restitution * vn_old;
                if (bc_hi == 3 && mu_kinetic > static_cast<T>(0.0f)) { // RigidWall friction
                    const int a1 = (axis + 1) % 3, a2 = (axis + 2) % 3;
                    const T vt = sqrt(v[a1] * v[a1] + v[a2] * v[a2]);
                    if (vt > static_cast<T>(1.0e-9f)) {
                        const T dv_f = mu_kinetic * (static_cast<T>(1.0f) + restitution) * vn_old;
                        const T sc = (dv_f >= vt) ? static_cast<T>(0.0f) : ((vt - dv_f) / vt);
                        v[a1] *= sc; v[a2] *= sc;
                    }
                }
            }
        }
    }
}

template <typename T>
struct FEMEnergyTracker {
    T E_kin{0.0f};     // Total kinetic energy
    T E_int{0.0f};     // Total internal strain energy
    T E_visc{0.0f};    // Artificial bulk viscosity energy
    T E_hg{0.0f};      // Hourglass dissipation energy
    T E_contact{0.0f}; // Contact penalty energy
    T E_total{0.0f};   // Sum of all energy components
    T E_0{0.0f};       // Reference initial energy at t=0
    
    T getEnergyRatio() const {
        return (E_0 > static_cast<T>(1.0e-12)) ? (E_total / E_0) : static_cast<T>(1.0);
    }
};

struct LysmerBoundaryParams {
    bool enabled{false};
    float rho{2000.0f};           // Soil/rock bulk density (kg/m^3)
    float c_p{2000.0f};           // Compressional P-wave velocity (m/s)
    float c_s{1000.0f};           // Shear S-wave velocity (m/s)
    float normal_relaxation{1.0f}; // Dimensionless dashpot efficiency factor
    float shear_relaxation{1.0f};
    bool filter_box{false};       // If true, apply only on outer boundaries within box tolerance
    float x_min{-1e9f}, x_max{1e9f};
    float y_min{-1e9f}, y_max{1e9f};
    float z_min{-1e9f}, z_max{1e9f};
    float tol{1.0e-3f};
};

template <typename T>
struct SpatialHashBucket3D {
    int start_index{0};
    int count{0};
};

template <typename T>
HD_FEM_FUNC inline bool isTet4Element(const FEMElement3D<T>& elem) {
    return (elem.node_ids[4] == elem.node_ids[3] &&
            elem.node_ids[5] == elem.node_ids[3] &&
            elem.node_ids[6] == elem.node_ids[3] &&
            elem.node_ids[7] == elem.node_ids[3]);
}

template <typename T>
HD_FEM_FUNC inline bool isTet4ANPElement(const FEMElement3D<T>& elem) {
    return isTet4Element(elem) && (elem.element_formulation != static_cast<int8_t>(FEMElementFormulation::Tet4_Standard));
}

template <typename T>
HD_FEM_FUNC inline FEMIntegrationScheme resolveElementIntegrationScheme(const FEMElement3D<T>& elem, FEMIntegrationScheme fallback_scheme) {
    switch (static_cast<FEMElementFormulation>(elem.element_formulation)) {
        case FEMElementFormulation::Hex8_OnePoint:
            return (elem.hourglass_model == static_cast<int8_t>(FEMHourglassModel::KosloffFrazier))
                ? FEMIntegrationScheme::OnePointKF
                : FEMIntegrationScheme::OnePointFB;
        case FEMElementFormulation::Hex8_SRI:
            return FEMIntegrationScheme::SelectiveReduced;
        case FEMElementFormulation::Hex8_FullGauss8:
            return FEMIntegrationScheme::FullGauss8;
        case FEMElementFormulation::Tet4_Standard:
        case FEMElementFormulation::Tet4_ANP:
        case FEMElementFormulation::Auto:
        default:
            return fallback_scheme;
    }
}

template <typename T>
HD_FEM_FUNC inline FEMHourglassModel resolveElementHourglassModel(const FEMElement3D<T>& elem, FEMHourglassModel fallback_model) {
    if (elem.hourglass_model >= 0 && elem.hourglass_model <= static_cast<int8_t>(FEMHourglassModel::KosloffFrazier)) {
        return static_cast<FEMHourglassModel>(elem.hourglass_model);
    }
    return fallback_model;
}

template <typename T>
HD_FEM_FUNC inline T resolveElementHourglassCoeff(const FEMElement3D<T>& elem, T fallback_coeff) {
    return (elem.hourglass_coeff >= 0.0f) ? static_cast<T>(elem.hourglass_coeff) : fallback_coeff;
}

template <typename T>
HD_FEM_FUNC inline T computeTet4SignedVolume(const T x_nodes[4][3]) {
    const T e10x = x_nodes[1][0] - x_nodes[0][0], e10y = x_nodes[1][1] - x_nodes[0][1], e10z = x_nodes[1][2] - x_nodes[0][2];
    const T e20x = x_nodes[2][0] - x_nodes[0][0], e20y = x_nodes[2][1] - x_nodes[0][1], e20z = x_nodes[2][2] - x_nodes[0][2];
    const T e30x = x_nodes[3][0] - x_nodes[0][0], e30y = x_nodes[3][1] - x_nodes[0][1], e30z = x_nodes[3][2] - x_nodes[0][2];
    const T det6 = e10x * (e20y * e30z - e20z * e30y) -
                   e10y * (e20x * e30z - e20z * e30x) +
                   e10z * (e20x * e30y - e20y * e30x);
    return det6 / static_cast<T>(6.0f);
}

template <typename T>
HD_FEM_FUNC inline void computeTet4ShapeGradients(const T x_nodes[4][3], T dN_dx[4][3], T& V_out) {
    const T e10x = x_nodes[1][0] - x_nodes[0][0], e10y = x_nodes[1][1] - x_nodes[0][1], e10z = x_nodes[1][2] - x_nodes[0][2];
    const T e20x = x_nodes[2][0] - x_nodes[0][0], e20y = x_nodes[2][1] - x_nodes[0][1], e20z = x_nodes[2][2] - x_nodes[0][2];
    const T e30x = x_nodes[3][0] - x_nodes[0][0], e30y = x_nodes[3][1] - x_nodes[0][1], e30z = x_nodes[3][2] - x_nodes[0][2];
    const T det = e10x * (e20y * e30z - e20z * e30y) -
                  e10y * (e20x * e30z - e20z * e30x) +
                  e10z * (e20x * e30y - e20y * e30x);
    // Preserve signed Tet4 volume so element inversion (det <= 0) is strictly detected rather than masked by |det|
    V_out = det / static_cast<T>(6.0f);
    if (det <= static_cast<T>(1.0e-18f)) {
        for (int a = 0; a < 4; ++a) {
            dN_dx[a][0] = static_cast<T>(0.0f);
            dN_dx[a][1] = static_cast<T>(0.0f);
            dN_dx[a][2] = static_cast<T>(0.0f);
        }
        return;
    }
    const T inv_det = static_cast<T>(1.0f) / det;
    dN_dx[1][0] = (e20y * e30z - e20z * e30y) * inv_det;
    dN_dx[1][1] = (e20z * e30x - e20x * e30z) * inv_det;
    dN_dx[1][2] = (e20x * e30y - e20y * e30x) * inv_det;
    dN_dx[2][0] = (e30y * e10z - e30z * e10y) * inv_det;
    dN_dx[2][1] = (e30z * e10x - e30x * e10z) * inv_det;
    dN_dx[2][2] = (e30x * e10y - e30y * e10x) * inv_det;
    dN_dx[3][0] = (e10y * e20z - e10z * e20y) * inv_det;
    dN_dx[3][1] = (e10z * e20x - e10x * e20z) * inv_det;
    dN_dx[3][2] = (e10x * e20y - e10y * e20x) * inv_det;
    dN_dx[0][0] = -(dN_dx[1][0] + dN_dx[2][0] + dN_dx[3][0]);
    dN_dx[0][1] = -(dN_dx[1][1] + dN_dx[2][1] + dN_dx[3][1]);
    dN_dx[0][2] = -(dN_dx[1][2] + dN_dx[2][2] + dN_dx[3][2]);
}

template <typename T>
HD_FEM_FUNC inline T computeTet4CharacteristicLength(const T x_nodes[4][3], T V_elem) {
    static const int TET4_FACES[4][3] = {
        {0, 2, 1},
        {0, 1, 3},
        {1, 2, 3},
        {2, 0, 3}
    };
    T max_area = static_cast<T>(0.0f);
#if defined(__CUDA_ARCH__) || defined(__NVCC__)
    #pragma unroll
#endif
    for (int f = 0; f < 4; ++f) {
        int i0 = TET4_FACES[f][0], i1 = TET4_FACES[f][1], i2 = TET4_FACES[f][2];
        T e1x = x_nodes[i1][0] - x_nodes[i0][0];
        T e1y = x_nodes[i1][1] - x_nodes[i0][1];
        T e1z = x_nodes[i1][2] - x_nodes[i0][2];
        T e2x = x_nodes[i2][0] - x_nodes[i0][0];
        T e2y = x_nodes[i2][1] - x_nodes[i0][1];
        T e2z = x_nodes[i2][2] - x_nodes[i0][2];
        T cx = e1y * e2z - e1z * e2y;
        T cy = e1z * e2x - e1x * e2z;
        T cz = e1x * e2y - e1y * e2x;
        T area = static_cast<T>(0.5f) * sqrt(cx * cx + cy * cy + cz * cz);
        if (area > max_area) max_area = area;
    }
    if (max_area > static_cast<T>(1.0e-12f) && V_elem > static_cast<T>(1.0e-18f)) {
        return static_cast<T>(3.0f) * V_elem / max_area;
    }
    static const int TET4_EDGES[6][2] = {{0,1},{1,2},{2,0},{0,3},{1,3},{2,3}};
    T h_min_sq = static_cast<T>(1.0e30f);
#if defined(__CUDA_ARCH__) || defined(__NVCC__)
    #pragma unroll
#endif
    for (int e = 0; e < 6; ++e) {
        int n1 = TET4_EDGES[e][0], n2 = TET4_EDGES[e][1];
        T dx = x_nodes[n1][0] - x_nodes[n2][0];
        T dy = x_nodes[n1][1] - x_nodes[n2][1];
        T dz = x_nodes[n1][2] - x_nodes[n2][2];
        T len_sq = dx * dx + dy * dy + dz * dz;
        if (len_sq < h_min_sq) h_min_sq = len_sq;
    }
    return sqrt(h_min_sq);
}

template <typename T>
HD_FEM_FUNC inline T computeDilatationalWaveSpeed(const MaterialTable3D& mat, T v_rel = static_cast<T>(1.0f), T lambda = static_cast<T>(0.0f), T p_val = static_cast<T>(0.0f), T e_int = static_cast<T>(0.0f)) {
    if (mat.material_model == MPMMaterialModel::CRESTReactiveBurn ||
        mat.material_model == MPMMaterialModel::JWLProgrammedBurn ||
        mat.material_model == MPMMaterialModel::LeeTarverIgnitionGrowth) {
        bool use_davis_solid = (mat.solid_model == SolidReactantEOS::DavisSolid) || (mat.material_model == MPMMaterialModel::CRESTReactiveBurn);
        bool use_davis_prod = (mat.product_model == DetonationProductEOS::DavisProduct) || (mat.material_model == MPMMaterialModel::CRESTReactiveBurn);
        float C0 = use_davis_solid ? (mat.davis_c0 > 100.0f ? mat.davis_c0 : 2400.0f) : (mat.mg_c0 > 100.0f ? mat.mg_c0 : 2500.0f);
        float c_det = use_davis_prod ? ((mat.davis_pc > 1.0e6f) ? 7500.0f : 6000.0f) : (mat.det_vel > 1000.0f ? mat.det_vel : 6930.0f);
        if (lambda >= static_cast<T>(0.99f)) {
            float vr = static_cast<float>(v_rel > static_cast<T>(0.05f) ? v_rel : static_cast<T>(0.05f));
            float pp = static_cast<float>(p_val > static_cast<T>(1.0e5f) ? p_val : static_cast<T>(1.0e5f));
            float rho_ref = (mat.density > 10.0f) ? mat.density : (use_davis_solid ? mat.davis_rho0 : 1630.0f);
            float c_gas = c_det;
            if (use_davis_prod) {
                float gamma_eff = mat.davis_k + 1.0f;
                float rho_cur = rho_ref / vr;
                c_gas = sqrtf(fmaxf(C0 * C0, gamma_eff * pp / fmaxf(rho_cur, 1.0e-3f)));
            } else {
                c_gas = JWL::computeJWLSoundSpeed(vr, pp, mat.jwl_A, mat.jwl_B, mat.jwl_R1, mat.jwl_R2, mat.jwl_omega, rho_ref);
            }
            return static_cast<T>(fmaxf(c_gas, C0));
        } else if (lambda > static_cast<T>(0.0f)) {
            return static_cast<T>(fmaxf(c_det, C0));
        }
        return static_cast<T>(fmaxf(C0, 2000.0f));
    }
    return Blast::Materials::computeInstantaneousSoundSpeed<T>(mat, v_rel, p_val, e_int);
}

HD_FEM_FUNC inline float hashFEMLatticeUniform(int ix, int iy, int iz, uint32_t user_seed) {
    uint32_t h = user_seed
               ^ (static_cast<uint32_t>(ix) * 73856093u)
               ^ (static_cast<uint32_t>(iy) * 19349663u)
               ^ (static_cast<uint32_t>(iz) * 83492791u);
    h = (h ^ 61u) ^ (h >> 16);
    h *= 9u;
    h = h ^ (h >> 4);
    h *= 0x27d4eb2du;
    h = h ^ (h >> 15);
    return static_cast<float>(h & 0xFFFFu) / 65535.0f;
}

template <typename T>
HD_FEM_FUNC inline T computeFEMWeibullFactor(
    uint32_t seed_base,
    const BlastPhysicsParams<T>& params,
    T cx = static_cast<T>(0.0f),
    T cy = static_cast<T>(0.0f),
    T cz = static_cast<T>(0.0f),
    T corr_len = static_cast<T>(0.0f),
    const MaterialTable3D* mat_ptr = nullptr,
    T elem_vol = static_cast<T>(0.0f)
) {
    const bool mat_het = (mat_ptr != nullptr) ? mat_ptr->enable_heterogeneity : false;
    if (!mat_het && !params.enable_heterogeneity) return static_cast<T>(1.0f);

    float default_m = 24.0f;
    float default_lc = 0.002f;
    if (mat_ptr != nullptr) {
        const auto mdl = mat_ptr->material_model;
        if (isConcreteModel(mdl)) { default_m = 8.0f; default_lc = 0.030f; }
        else if (isGeomaterialModel(mdl)) { default_m = 10.0f; default_lc = 0.025f; }
        else if (isBrittleCeramicModel(mdl)) { default_m = 10.0f; default_lc = 0.0015f; }
        else if (isFoamModel(mdl)) { default_m = 15.0f; default_lc = 0.005f; }
    }

    const float m_w = (mat_het && mat_ptr->weibull_modulus > 0.001f)
        ? mat_ptr->weibull_modulus
        : ((params.weibull_modulus > static_cast<T>(0.001f))
            ? static_cast<float>(params.weibull_modulus)
            : ((params.material_heterogeneity > static_cast<T>(1.0e-4f))
                ? (1.0f / static_cast<float>(params.material_heterogeneity))
                : default_m));
    const float eta_w = (mat_het && mat_ptr->weibull_scale > 0.001f)
        ? mat_ptr->weibull_scale
        : ((params.weibull_scale > static_cast<T>(0.001f)) ? static_cast<float>(params.weibull_scale) : 1.0f);
    const float v_ref = (mat_ptr != nullptr && mat_ptr->weibull_ref_volume > 1.0e-18f)
        ? mat_ptr->weibull_ref_volume
        : static_cast<float>(params.weibull_ref_volume);

    const float v_el = static_cast<float>(elem_vol);
    if (corr_len <= static_cast<T>(1.0e-7f) && v_el <= 1.0e-21f &&
        cx == static_cast<T>(0.0f) && cy == static_cast<T>(0.0f) && cz == static_cast<T>(0.0f)) {
        // Legacy zero-coordinate seed-only unit test fallback
        uint32_t seed = seed_base;
        seed = (seed ^ 61u) ^ (seed >> 16);
        seed *= 9u;
        seed = seed ^ (seed >> 4);
        seed *= 0x27d4eb2du;
        seed = seed ^ (seed >> 15);
        const float u = fminf(0.9999f, fmaxf(1.0e-4f, static_cast<float>(seed & 0xFFFFu) / 65535.0f));
        const float w = (powf(-logf(1.0f - u), 1.0f / m_w) / tgammaf(1.0f + 1.0f / m_w)) * eta_w;
        return static_cast<T>(fminf(3.0f, fmaxf(0.15f, w)));
    }

    const float mat_lc = (mat_ptr != nullptr && mat_ptr->weibull_corr_length > 1.0e-7f)
        ? mat_ptr->weibull_corr_length
        : static_cast<float>(params.weibull_corr_length);
    const float mat_nl = (mat_ptr != nullptr) ? mat_ptr->nonlocal_radius : 0.0f;
    const float l_corr = Blast::Materials::resolvePhysicalWeibullCorrLength(mat_lc, mat_nl, default_lc, 0.0f);
    const float h_eff = (v_el > 1.0e-21f)
        ? cbrtf(v_el)
        : ((corr_len > static_cast<T>(1.0e-7f)) ? (static_cast<float>(corr_len) / 3.0f) : 0.0f);
    const float rx = static_cast<float>(cx) - ((mat_ptr != nullptr) ? mat_ptr->weibull_origin[0] : 0.0f);
    const float ry = static_cast<float>(cy) - ((mat_ptr != nullptr) ? mat_ptr->weibull_origin[1] : 0.0f);
    const float rz = static_cast<float>(cz) - ((mat_ptr != nullptr) ? mat_ptr->weibull_origin[2] : 0.0f);
    const uint32_t eff_seed = mat_het
        ? mat_ptr->weibull_seed
        : static_cast<uint32_t>(params.random_seed);

    return static_cast<T>(Blast::Materials::computeSpatialWeibull3D(
        rx, ry, rz, v_el, h_eff, m_w, eta_w, v_ref, l_corr, eff_seed));
}

template <typename T>
HD_FEM_FUNC inline void extractPolarRotation3x3(const T F[3][3], T R[3][3]) {
    const T detF = F[0][0] * (F[1][1] * F[2][2] - F[1][2] * F[2][1])
                 - F[0][1] * (F[1][0] * F[2][2] - F[1][2] * F[2][0])
                 + F[0][2] * (F[1][0] * F[2][1] - F[1][1] * F[2][0]);
    if (!(detF > static_cast<T>(1.0e-8))) {
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c)
                R[r][c] = (r == c) ? static_cast<T>(1.0) : static_cast<T>(0.0);
        return;
    }
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c)
            R[r][c] = F[r][c];
    for (int iter = 0; iter < 5; ++iter) {
        const T d = R[0][0] * (R[1][1] * R[2][2] - R[1][2] * R[2][1])
                  - R[0][1] * (R[1][0] * R[2][2] - R[1][2] * R[2][0])
                  + R[0][2] * (R[1][0] * R[2][1] - R[1][1] * R[2][0]);
        if (d < static_cast<T>(1.0e-12) && d > static_cast<T>(-1.0e-12)) break;
        const T inv_d = static_cast<T>(1.0) / d;
        T R_invT[3][3];
        R_invT[0][0] = (R[1][1] * R[2][2] - R[1][2] * R[2][1]) * inv_d;
        R_invT[0][1] = (R[1][2] * R[2][0] - R[1][0] * R[2][2]) * inv_d;
        R_invT[0][2] = (R[1][0] * R[2][1] - R[1][1] * R[2][0]) * inv_d;
        R_invT[1][0] = (R[0][2] * R[2][1] - R[0][1] * R[2][2]) * inv_d;
        R_invT[1][1] = (R[0][0] * R[2][2] - R[0][2] * R[2][0]) * inv_d;
        R_invT[1][2] = (R[0][1] * R[2][0] - R[0][0] * R[2][1]) * inv_d;
        R_invT[2][0] = (R[0][1] * R[1][2] - R[0][2] * R[1][1]) * inv_d;
        R_invT[2][1] = (R[0][2] * R[1][0] - R[0][0] * R[1][2]) * inv_d;
        R_invT[2][2] = (R[0][0] * R[1][1] - R[0][1] * R[1][0]) * inv_d;
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c)
                R[r][c] = static_cast<T>(0.5) * (R[r][c] + R_invT[r][c]);
    }
}

template <typename T>
HD_FEM_FUNC inline void runFEMConstitutivePoint(
    const MaterialTable3D& mat,
    const BlastPhysicsParams<T>& physics_params,
    const T F_cur[3][3],
    const T d_dev[3][3],
    T active_div_v,
    T J_vol,
    T dt,
    T h_e,
    T q_visc_in,
    T weibull_factor,
    bool is_detached,
    T s_dev[3][3],
    T& p_constit,
    T& p_hydro_total,
    T& ep_bar,
    T& damage,
    T& lambda,
    T& temperature,
    T& e_internal
) {
    const MaterialTable3D* mat_ptr = &mat;
    MaterialTable3D mat_local;
    const bool need_bridge =
        (mat.cs_C <= 0.0f && physics_params.cowper_symonds_C > static_cast<T>(0.0f) && physics_params.cowper_symonds_P > static_cast<T>(0.0f)) ||
        (!mat.enable_heterogeneity && physics_params.enable_heterogeneity) ||
        (!mat.enable_anisotropy && physics_params.enable_anisotropy) ||
        (!mat.directional_crack_band && physics_params.enable_directional_crack_band) ||
        (mat.enable_cohesive_splitting && mat.cohesive_fracture_energy > 0.0f) ||
        (physics_params.enable_cohesive_splitting && physics_params.cohesive_fracture_energy > static_cast<T>(0.0f));
    if (need_bridge) {
        mat_local = mat;
        if (mat_local.cs_C <= 0.0f && physics_params.cowper_symonds_C > static_cast<T>(0.0f) && physics_params.cowper_symonds_P > static_cast<T>(0.0f)) {
            mat_local.cs_C = static_cast<float>(physics_params.cowper_symonds_C);
            mat_local.cs_P = static_cast<float>(physics_params.cowper_symonds_P);
        }
        if (!mat_local.enable_heterogeneity && physics_params.enable_heterogeneity) {
            mat_local.enable_heterogeneity = true;
        }
        if (!mat_local.enable_anisotropy && physics_params.enable_anisotropy) {
            mat_local.enable_anisotropy = true;
            mat_local.anisotropy_ratio = static_cast<float>(physics_params.anisotropy_ratio);
            mat_local.anisotropy_dir[0] = static_cast<float>(physics_params.anisotropy_dir[0]);
            mat_local.anisotropy_dir[1] = static_cast<float>(physics_params.anisotropy_dir[1]);
            mat_local.anisotropy_dir[2] = static_cast<float>(physics_params.anisotropy_dir[2]);
        }
        if (!mat_local.directional_crack_band && physics_params.enable_directional_crack_band) {
            mat_local.directional_crack_band = true;
        }
        if (mat_local.enable_cohesive_splitting && mat_local.cohesive_fracture_energy > 0.0f) {
            mat_local.G_f = mat_local.cohesive_fracture_energy;
            mat_local.cdp_g_f = mat_local.cohesive_fracture_energy;
        } else if (physics_params.enable_cohesive_splitting && physics_params.cohesive_fracture_energy > static_cast<T>(0.0f)) {
            mat_local.G_f = static_cast<float>(physics_params.cohesive_fracture_energy);
            mat_local.cdp_g_f = static_cast<float>(physics_params.cohesive_fracture_energy);
        }
        mat_ptr = &mat_local;
    }

    Blast::Materials::ConstitutiveState3D<T> st;
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            st.sigma[r][c] = s_dev[r][c] - ((r == c) ? p_constit : static_cast<T>(0.0));
            st.F_total[r][c] = F_cur[r][c];
        }
    }
    if (mat_ptr->material_model == MPMMaterialModel::Hill48Orthotropic) {
        T R_pol[3][3];
        extractPolarRotation3x3<T>(F_cur, R_pol);
        T a0[3] = {
            static_cast<T>(mat_ptr->anisotropy_dir[0]),
            static_cast<T>(mat_ptr->anisotropy_dir[1]),
            static_cast<T>(mat_ptr->anisotropy_dir[2])
        };
        const T na0 = std::sqrt(a0[0] * a0[0] + a0[1] * a0[1] + a0[2] * a0[2]);
        if (na0 < static_cast<T>(1.0e-8)) {
            a0[0] = static_cast<T>(1.0); a0[1] = static_cast<T>(0.0); a0[2] = static_cast<T>(0.0);
        } else {
            const T inv_a0 = static_cast<T>(1.0) / na0;
            a0[0] *= inv_a0; a0[1] *= inv_a0; a0[2] *= inv_a0;
        }
        T b0[3] = {static_cast<T>(0.0), static_cast<T>(1.0), static_cast<T>(0.0)};
        if (std::abs(a0[1]) > static_cast<T>(0.9)) {
            b0[0] = static_cast<T>(1.0); b0[1] = static_cast<T>(0.0); b0[2] = static_cast<T>(0.0);
        }
        const T dot_ab0 = a0[0] * b0[0] + a0[1] * b0[1] + a0[2] * b0[2];
        b0[0] -= dot_ab0 * a0[0]; b0[1] -= dot_ab0 * a0[1]; b0[2] -= dot_ab0 * a0[2];
        const T nb0 = std::sqrt(b0[0] * b0[0] + b0[1] * b0[1] + b0[2] * b0[2]);
        if (nb0 > static_cast<T>(1.0e-12)) {
            const T inv_b0 = static_cast<T>(1.0) / nb0;
            b0[0] *= inv_b0; b0[1] *= inv_b0; b0[2] *= inv_b0;
        }
        for (int k = 0; k < 3; ++k) {
            st.hill_a[k] = R_pol[k][0] * a0[0] + R_pol[k][1] * a0[1] + R_pol[k][2] * a0[2];
            st.hill_b[k] = R_pol[k][0] * b0[0] + R_pol[k][1] * b0[1] + R_pol[k][2] * b0[2];
        }
    }
    st.ep_bar = ep_bar;
    st.damage = is_detached ? static_cast<T>(0.0) : damage;
    st.lambda = lambda;
    st.temperature = temperature;
    st.e_internal = e_internal;
    st.J = (J_vol > static_cast<T>(0.01)) ? J_vol : static_cast<T>(0.01);
    st.has_failed = false;

    T deps[3][3];
    const T iso_de = (static_cast<T>(1.0) / static_cast<T>(3.0)) * active_div_v * dt;
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            deps[r][c] = d_dev[r][c] * dt + ((r == c) ? iso_de : static_cast<T>(0.0));
        }
    }
    const T zero_m[3][3]{};
    Blast::Materials::ConstitutiveDispatcher3D<T>::step(
        *mat_ptr, st, deps, zero_m, zero_m, dt, h_e, weibull_factor, false
    );

    p_constit = -(st.sigma[0][0] + st.sigma[1][1] + st.sigma[2][2]) / static_cast<T>(3.0);
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            s_dev[r][c] = st.sigma[r][c] + ((r == c) ? p_constit : static_cast<T>(0.0));
        }
    }
    ep_bar = st.ep_bar;
    damage = is_detached ? static_cast<T>(1.0) : st.damage;
    lambda = st.lambda;
    temperature = st.temperature;
    e_internal = st.e_internal;

    const bool model_handles_qvisc =
        (mat_ptr->material_model == MPMMaterialModel::TaitWater ||
         mat_ptr->material_model == MPMMaterialModel::IdealGas);
    p_hydro_total = p_constit + (model_handles_qvisc ? static_cast<T>(0.0) : q_visc_in);
    if (is_detached) {
        if (p_constit < static_cast<T>(0.0)) p_constit = static_cast<T>(0.0);
        if (p_hydro_total < static_cast<T>(0.0)) p_hydro_total = static_cast<T>(0.0);
    }
}

template <typename T>
HD_FEM_FUNC inline void evaluateFEMAxialPlasticity(
    const MaterialTable3D& mat,
    T eps_total,
    T axial_strain_rate,
    T temperature,
    T& eps_p,
    T& ep_bar,
    T& sigma_out,
    T& current_yield_out,
    T fallback_fail_strain,
    bool& eroded_out
) {
    const T E = static_cast<T>(mat.youngs_modulus > 0.0f ? mat.youngs_modulus : 200.0e9f);
    const T trial_stress = E * (eps_total - eps_p);

    if (mat.material_model == MPMMaterialModel::LinearElastic) {
        sigma_out = trial_stress;
        current_yield_out = static_cast<T>(1.0e30);
        if (mat.enable_strain_erosion && mat.erosion_strain > 0.0f && std::abs(eps_total) >= static_cast<T>(mat.erosion_strain)) {
            eroded_out = true;
        }
        return;
    }

    T sigma_y0 = static_cast<T>(mat.yield_stress > 0.0f ? mat.yield_stress : 500.0e6f);
    if (mat.material_model == MPMMaterialModel::Hill48Orthotropic && mat.hill_sigma_y0 > 0.0f) {
        sigma_y0 = static_cast<T>(mat.hill_sigma_y0);
    }
    T Etan = static_cast<T>(mat.hardening_modulus >= 0.0f ? mat.hardening_modulus : 0.0f);
    T current_yield = sigma_y0 + Etan * ep_bar;

    bool is_jc = false;
    T jc_A_val = static_cast<T>(0.0), jc_B_val = static_cast<T>(0.0), jc_n_val = static_cast<T>(1.0), jc_rt_fac = static_cast<T>(1.0);
    if (mat.material_model == MPMMaterialModel::JohnsonCookMieGruneisen && mat.jc_A > 0.0f) {
        is_jc = true;
        jc_A_val = static_cast<T>(mat.jc_A);
        jc_B_val = static_cast<T>(mat.jc_B);
        jc_n_val = static_cast<T>(mat.jc_n > 0.0f ? mat.jc_n : 1.0f);
        const T C_jc = static_cast<T>(mat.jc_C);
        const T m_jc = static_cast<T>(mat.jc_m);
        const T sig_hard = jc_A_val + ((jc_B_val > static_cast<T>(0.0) && ep_bar > static_cast<T>(0.0))
            ? jc_B_val * std::pow(ep_bar, jc_n_val)
            : static_cast<T>(0.0));
        T rate_fac = static_cast<T>(1.0);
        const T abs_edot = std::abs(axial_strain_rate);
        if (C_jc > static_cast<T>(0.0) && abs_edot > static_cast<T>(1.0)) {
            rate_fac += C_jc * std::log(abs_edot);
        }
        T therm_fac = static_cast<T>(1.0);
        if (m_jc > static_cast<T>(0.0) && mat.T_melt > mat.T_room) {
            T t_star = (temperature - static_cast<T>(mat.T_room)) / static_cast<T>(mat.T_melt - mat.T_room);
            if (t_star < static_cast<T>(0.0)) t_star = static_cast<T>(0.0);
            if (t_star > static_cast<T>(1.0)) t_star = static_cast<T>(1.0);
            if (t_star > static_cast<T>(0.0)) {
                therm_fac = static_cast<T>(1.0) - std::pow(t_star, m_jc);
                if (therm_fac < static_cast<T>(0.01)) therm_fac = static_cast<T>(0.01);
            }
        }
        jc_rt_fac = rate_fac * therm_fac;
        current_yield = sig_hard * jc_rt_fac;
    } else if (mat.cs_C > 0.0f && mat.cs_P > 0.0f && std::abs(axial_strain_rate) > static_cast<T>(0.0)) {
        const T rate_fac = static_cast<T>(1.0) + std::pow(std::abs(axial_strain_rate) / static_cast<T>(mat.cs_C), static_cast<T>(1.0) / static_cast<T>(mat.cs_P));
        current_yield *= rate_fac;
        Etan *= rate_fac;
    }

    const T abs_trial = std::abs(trial_stress);
    T sigma = trial_stress;
    if (abs_trial > current_yield) {
        const T sign_trial = (trial_stress > static_cast<T>(0.0)) ? static_cast<T>(1.0) : static_cast<T>(-1.0);
        T dep = static_cast<T>(0.0);
        if (is_jc) {
            if (jc_B_val <= static_cast<T>(0.0)) {
                dep = (abs_trial - current_yield) / E;
                current_yield = jc_A_val * jc_rt_fac;
            } else {
                T lo = static_cast<T>(0.0);
                T hi = (abs_trial - current_yield) / E;
                dep = static_cast<T>(0.5) * hi;
                for (int it = 0; it < 8; ++it) {
                    const T ep_try = ep_bar + dep;
                    const T ep_safe = (ep_try > static_cast<T>(1.0e-15)) ? ep_try : static_cast<T>(1.0e-15);
                    const T sig_y_try = (jc_A_val + jc_B_val * std::pow(ep_try, jc_n_val)) * jc_rt_fac;
                    const T g = E * dep + sig_y_try - abs_trial;
                    if (std::abs(g) <= static_cast<T>(1.0e-7) * abs_trial) break;
                    if (g < static_cast<T>(0.0)) lo = dep; else hi = dep;
                    const T dg = E + jc_B_val * jc_n_val * std::pow(ep_safe, jc_n_val - static_cast<T>(1.0)) * jc_rt_fac;
                    const T dep_new = dep - g / dg;
                    dep = (dep_new > lo && dep_new < hi) ? dep_new : static_cast<T>(0.5) * (lo + hi);
                }
                const T ep_next = ep_bar + dep;
                current_yield = (jc_A_val + jc_B_val * std::pow(ep_next, jc_n_val)) * jc_rt_fac;
            }
            eps_p += sign_trial * dep;
            ep_bar += dep;
            sigma = sign_trial * (abs_trial - E * dep);
        } else {
            dep = (abs_trial - current_yield) / (E + Etan);
            eps_p += sign_trial * dep;
            ep_bar += dep;
            sigma = sign_trial * (current_yield + Etan * dep);
            current_yield += Etan * dep;
        }
    }
    sigma_out = sigma;
    current_yield_out = current_yield;

    const T fail_lim = (mat.enable_strain_erosion && mat.erosion_strain > 0.0f)
        ? static_cast<T>(mat.erosion_strain)
        : (mat.failure_strain > 0.0f ? static_cast<T>(mat.failure_strain) : fallback_fail_strain);
    if (fail_lim > static_cast<T>(0.0) && ep_bar >= fail_lim) {
        eroded_out = true;
    }
}

// Characteristic element length for Hex8 3D solid elements: L_e = V_e / max(A_1 ... A_6)
// Follows standard LS-DYNA / FEA formulation for Courant acoustic timestep and geometric distortion erosion.
template <typename T>
HD_FEM_FUNC inline T computeHex8CharacteristicLength(const T x_nodes[8][3], T V_elem) {
    // 6 quadrilateral faces of Hex8: (diagonal vertex pairs)
    // Face 0 (-Z): (2-0) x (3-1)
    // Face 1 (+Z): (6-4) x (7-5)
    // Face 2 (-Y): (5-0) x (4-1)
    // Face 3 (+Y): (6-3) x (7-2)
    // Face 4 (-X): (7-0) x (4-3)
    // Face 5 (+X): (6-1) x (5-2)
    static const int HEX8_FACE_DIAGS[6][4] = {
        {2, 0, 3, 1},
        {6, 4, 7, 5},
        {5, 0, 4, 1},
        {6, 3, 7, 2},
        {7, 0, 4, 3},
        {6, 1, 5, 2}
    };

    T max_area = static_cast<T>(0.0f);
#if defined(__CUDA_ARCH__) || defined(__NVCC__)
    #pragma unroll
#endif
    for (int f = 0; f < 6; ++f) {
        int a1 = HEX8_FACE_DIAGS[f][0];
        int a2 = HEX8_FACE_DIAGS[f][1];
        int b1 = HEX8_FACE_DIAGS[f][2];
        int b2 = HEX8_FACE_DIAGS[f][3];

        T d1x = x_nodes[a1][0] - x_nodes[a2][0];
        T d1y = x_nodes[a1][1] - x_nodes[a2][1];
        T d1z = x_nodes[a1][2] - x_nodes[a2][2];

        T d2x = x_nodes[b1][0] - x_nodes[b2][0];
        T d2y = x_nodes[b1][1] - x_nodes[b2][1];
        T d2z = x_nodes[b1][2] - x_nodes[b2][2];

        T cx = d1y * d2z - d1z * d2y;
        T cy = d1z * d2x - d1x * d2z;
        T cz = d1x * d2y - d1y * d2x;

        T area = static_cast<T>(0.5f) * sqrt(cx*cx + cy*cy + cz*cz);
        if (area > max_area) max_area = area;
    }

    if (max_area > static_cast<T>(1.0e-12f) && V_elem > static_cast<T>(1.0e-18f)) {
        return V_elem / max_area;
    }

    // Fallback: minimum of 12 edges if degenerate or volume <= 0
    static const int HEX8_EDGES_LOCAL[12][2] = {
        {0,1}, {1,2}, {2,3}, {3,0},
        {4,5}, {5,6}, {6,7}, {7,4},
        {0,4}, {1,5}, {2,6}, {3,7}
    };
    T h_min_sq = static_cast<T>(1.0e30f);
#if defined(__CUDA_ARCH__) || defined(__NVCC__)
    #pragma unroll
#endif
    for (int e_edge = 0; e_edge < 12; ++e_edge) {
        int n1 = HEX8_EDGES_LOCAL[e_edge][0];
        int n2 = HEX8_EDGES_LOCAL[e_edge][1];
        T edx = x_nodes[n1][0] - x_nodes[n2][0];
        T edy = x_nodes[n1][1] - x_nodes[n2][1];
        T edz = x_nodes[n1][2] - x_nodes[n2][2];
        T len_sq = edx*edx + edy*edy + edz*edz;
        if (len_sq < h_min_sq) h_min_sq = len_sq;
    }
    return sqrt(h_min_sq);
}

struct FEMDetonator3D {
    float x{0.0f};
    float y{0.0f};
    float z{0.0f};
    float radius{0.02f};
    float time_delay{0.0f};
    int target_part_id{-1};
    bool fired{false};
};

} // namespace Blast

#include "fem_contact_3d.hpp"

namespace Blast {

template <typename T>
class FEMSolver3D {
public:
    FEMSolver3D();
    ~FEMSolver3D();

    // Setup & Configuration
    void initializeDomain(T xmin, T xmax, T ymin, T ymax, T zmin, T zmax);
    void setIntegrationScheme(FEMIntegrationScheme scheme) {
        m_integration_scheme = scheme;
        ensureGaussPointHistory();
    }
    void setHourglassModel(FEMHourglassModel model) { m_hourglass_model = model; }
    void setHourglassCoeff(T q_hg) { m_hourglass_coeff = q_hg; }
    void setPhysicsParams(const BlastPhysicsParams<T>& params) { m_physics_params = params; }
    void setErosionCriteria(const FEMErosionCriteria<T>& criteria) {
        m_erosion_criteria = criteria;
    }
    void setContactPenaltyScale(T scale) { m_contact_penalty_scale = scale; }
    void setFrictionCoefficients(T mu_static, T mu_kinetic) { m_friction_static = mu_static; m_friction_kinetic = mu_kinetic; }
    void addContactPair(const FEMContactPairParam<T>& pair) { m_contact_pairs.push_back(pair); }
    void clearContactPairs() { m_contact_pairs.clear(); }
    const std::vector<FEMContactPairParam<T>>& getContactPairs() const { return m_contact_pairs; }
    void setContactDamping(T damping) { m_contact_damping = std::max(static_cast<T>(0.0f), std::min(static_cast<T>(1.0f), damping)); }
    void setContactSearchMethod(FEMContactSearchMethod method) { m_contact_search_method = method; }
    void setPinballRadiusScale(T scale) { m_pinball_radius_scale = std::max(static_cast<T>(0.25f), std::min(static_cast<T>(1.50f), scale)); }
    void setDomainBoundaryConditions(FEMDomainBoundaryCondition x_min, FEMDomainBoundaryCondition x_max,
                                     FEMDomainBoundaryCondition y_min, FEMDomainBoundaryCondition y_max,
                                     FEMDomainBoundaryCondition z_min, FEMDomainBoundaryCondition z_max) {
        m_domain_bc[0] = static_cast<int>(x_min);
        m_domain_bc[1] = static_cast<int>(x_max);
        m_domain_bc[2] = static_cast<int>(y_min);
        m_domain_bc[3] = static_cast<int>(y_max);
        m_domain_bc[4] = static_cast<int>(z_min);
        m_domain_bc[5] = static_cast<int>(z_max);
    }
    
    FEMIntegrationScheme getIntegrationScheme() const { return m_integration_scheme; }
    FEMHourglassModel getHourglassModel() const { return m_hourglass_model; }
    FEMContactSearchMethod getContactSearchMethod() const { return m_contact_search_method; }
    T getPinballRadiusScale() const { return m_pinball_radius_scale; }
    const int* getDomainBoundaryConditions() const { return m_domain_bc; }
    T getDomainXMin() const { return m_xmin; }
    T getDomainXMax() const { return m_xmax; }
    T getDomainYMin() const { return m_ymin; }
    T getDomainYMax() const { return m_ymax; }
    T getDomainZMin() const { return m_zmin; }
    T getDomainZMax() const { return m_zmax; }
    std::vector<FEMPinball3D<T>>& getPinballs() { return m_pinballs; }
    const std::vector<FEMPinball3D<T>>& getPinballs() const { return m_pinballs; }
    void clearSharedVoxelOccupancy() { std::unordered_map<uint64_t, uint8_t>().swap(m_shared_voxel_occupied); }
    T getHourglassCoeff() const { return m_hourglass_coeff; }
    T getContactPenaltyScale() const { return m_contact_penalty_scale; }
    T getFrictionStatic() const { return m_friction_static; }
    T getFrictionKinetic() const { return m_friction_kinetic; }
    T getContactDamping() const { return m_contact_damping; }
    const BlastPhysicsParams<T>& getPhysicsParams() const { return m_physics_params; }
    BlastPhysicsParams<T>& getPhysicsParams() { return m_physics_params; }
    const FEMErosionCriteria<T>& getErosionCriteria() const { return m_erosion_criteria; }
    FEMErosionCriteria<T>& getErosionCriteria() { return m_erosion_criteria; }

    // Mesh Builders (Structured Box, Graded Box, Cylinder, Sphere, Tet4-ANP, and Shared-Grid STL Voxelizer)
    void createStructuredBoxMesh(int nx, int ny, int nz, T lx, T ly, T lz, T pos_x, T pos_y, T pos_z, const MaterialTable3D& material, const std::string& boundary_condition = "Free");
    void addStructuredBoxMesh(int nx, int ny, int nz, T lx, T ly, T lz, T pos_x, T pos_y, T pos_z, const MaterialTable3D& material, T vel_x = static_cast<T>(0), T vel_y = static_cast<T>(0), T vel_z = static_cast<T>(0), const std::string& boundary_condition = "Free", T rot_x = static_cast<T>(0), T rot_y = static_cast<T>(0), T rot_z = static_cast<T>(0));
    void addGradedBoxMesh(int nx, int ny, int nz, T lx, T ly, T lz, T pos_x, T pos_y, T pos_z, T fine_dx, T impact_radius, const MaterialTable3D& material, T vel_x = static_cast<T>(0), T vel_y = static_cast<T>(0), T vel_z = static_cast<T>(0), const std::string& boundary_condition = "Free", T rot_x = static_cast<T>(0), T rot_y = static_cast<T>(0), T rot_z = static_cast<T>(0));
    void createStructuredTetBoxMesh(int nx, int ny, int nz, T lx, T ly, T lz, T pos_x, T pos_y, T pos_z, const MaterialTable3D& material, const std::string& boundary_condition = "Free");
    void addStructuredTetBoxMesh(int nx, int ny, int nz, T lx, T ly, T lz, T pos_x, T pos_y, T pos_z, const MaterialTable3D& material, T vel_x = static_cast<T>(0), T vel_y = static_cast<T>(0), T vel_z = static_cast<T>(0), const std::string& boundary_condition = "Free", T rot_x = static_cast<T>(0), T rot_y = static_cast<T>(0), T rot_z = static_cast<T>(0));
    void createStructuredCylinderMesh(int nr, int nz, T radius, T height, T pos_x, T pos_y, T pos_z, const MaterialTable3D& material, T inner_radius = static_cast<T>(0), const std::string& boundary_condition = "Free");
    void addStructuredCylinderMesh(int nr, int nz, T radius, T height, T pos_x, T pos_y, T pos_z, const MaterialTable3D& material, T vel_x = static_cast<T>(0), T vel_y = static_cast<T>(0), T vel_z = static_cast<T>(0), T inner_radius = static_cast<T>(0), const std::string& boundary_condition = "Free", T rot_x = static_cast<T>(0), T rot_y = static_cast<T>(0), T rot_z = static_cast<T>(0));
    void addStructuredTetCylinderMesh(int nr, int nz, T radius, T height, T pos_x, T pos_y, T pos_z, const MaterialTable3D& material, T vel_x = static_cast<T>(0), T vel_y = static_cast<T>(0), T vel_z = static_cast<T>(0), T inner_radius = static_cast<T>(0), const std::string& boundary_condition = "Free", T rot_x = static_cast<T>(0), T rot_y = static_cast<T>(0), T rot_z = static_cast<T>(0));
    void addVoxelizedSphereMesh(T pos_x, T pos_y, T pos_z, T radius, T inner_radius, T voxel_size, T voxel_origin_x, T voxel_origin_y, T voxel_origin_z, const MaterialTable3D& material, T vel_x = static_cast<T>(0), T vel_y = static_cast<T>(0), T vel_z = static_cast<T>(0), bool use_tet4 = false, const std::string& boundary_condition = "Free", int shared_grid_id = 0);
    void addVoxelizedCylinderMesh(T pos_x, T pos_y, T pos_z, T radius, T inner_radius, T height, T rot_x, T rot_y, T rot_z, T voxel_size, T voxel_origin_x, T voxel_origin_y, T voxel_origin_z, const MaterialTable3D& material, T vel_x = static_cast<T>(0), T vel_y = static_cast<T>(0), T vel_z = static_cast<T>(0), bool use_tet4 = false, const std::string& boundary_condition = "Free", int shared_grid_id = 0);
    void addSTLMesh(const std::string& stl_filepath, int nx, int ny, int nz, T pos_x, T pos_y, T pos_z, T scale_x, T scale_y, T scale_z, T rot_x, T rot_y, T rot_z, const std::string& origin_mode, const MaterialTable3D& material, T vel_x = static_cast<T>(0), T vel_y = static_cast<T>(0), T vel_z = static_cast<T>(0), bool use_tet4 = true, const std::string& boundary_condition = "Free", T voxel_size = static_cast<T>(0), T voxel_origin_x = static_cast<T>(0), T voxel_origin_y = static_cast<T>(0), T voxel_origin_z = static_cast<T>(0), int shared_grid_id = 0);
    void applyAngularVelocityToNodeRange(size_t start_node, size_t end_node, T omega_x, T omega_y, T omega_z);
    void syncElementPinballsCPU(T dt);

    // Energetic Detonator & Trigger Initiation
    void clearDetonators() { m_detonators.clear(); }
    void addDetonator(const FEMDetonator3D& det);
    void addDetonator(T x, T y, T z, T radius, T delay = static_cast<T>(0), int target_part_id = -1) {
        FEMDetonator3D det{};
        det.x = static_cast<float>(x);
        det.y = static_cast<float>(y);
        det.z = static_cast<float>(z);
        det.radius = static_cast<float>(radius);
        det.time_delay = static_cast<float>(delay);
        det.target_part_id = target_part_id;
        det.fired = false; // delay 0 = ignite on first step
        addDetonator(det);
    }
    void igniteDetonator(T det_x, T det_y, T det_z, T det_r, int target_part_id = -1, T time_delay = static_cast<T>(0));
    const std::vector<FEMDetonator3D>& getDetonators() const { return m_detonators; }
    std::vector<FEMDetonator3D>& getDetonators() { return m_detonators; }
    
    // Mesh Direct Loaders
    int addNode(T x, T y, T z, T mass = static_cast<T>(1.0f)) {
        FEMNode3D<T> n{};
        n.x[0] = x; n.x[1] = y; n.x[2] = z;
        n.m = mass;
        n.lsdyna_id = static_cast<int64_t>(m_nodes.size() + 1);
        m_nodes.push_back(n);
        return static_cast<int>(m_nodes.size() - 1);
    }

    void setNodesAndElements(const std::vector<FEMNode3D<T>>& nodes, const std::vector<FEMElement3D<T>>& elements, const MaterialTable3D& mat);
    void setNodesAndElements(const std::vector<FEMNode3D<T>>& nodes, const std::vector<FEMElement3D<T>>& elements, const std::vector<MaterialTable3D>& materials);
    void appendNodesAndElements(const std::vector<FEMNode3D<T>>& nodes, const std::vector<FEMElement3D<T>>& elements, const MaterialTable3D& mat);
    void appendNodesAndElements(const std::vector<FEMNode3D<T>>& nodes, const std::vector<FEMElement3D<T>>& elements, const std::vector<MaterialTable3D>& materials);
    int mergeCoincidentNodes(T tolerance = static_cast<T>(1.0e-4f));

    // Rebar Truss & 3D Beam Mesh Direct Loaders
    void addTruss(int n1, int n2, T area, const MaterialTable3D& mat, T failure_strain = static_cast<T>(0.20f), int64_t lsdyna_id = -1);
    void addBeam3D(int n1, int n2, T diameter, const MaterialTable3D& mat, T failure_strain = static_cast<T>(0.20f), int64_t lsdyna_id = -1);

    // Explicit Solver Phases & Modular Evaluation
    void computeTrussForces1D(T dt);
    void computeBeamForces3D(T dt);
    void updateNodeErosionStatus();
    void computeLumpedMasses();
    void evaluateErosionCriteria();
    void processErodedElementsToMPM();
    void splitFracturedElementNodes();

    // Dynamic Execution Control
    void step(T cfl = 0.6f);
    void stepWithDt(T dt);
    void applyMPMContact(T dt);
    T computeStepSize(T cfl = 0.6f) const;

    // Boundary Conditions & Rigid Bodies
    void setNodeFixed(int node_idx, bool fix_x, bool fix_y, bool fix_z);
    void setNodePrescribed(int node_idx, bool presc_x, bool presc_y, bool presc_z);
    void setNodalVelocity(int node_idx, T vx, T vy, T vz);

    // Accessors & Telemetry
    std::vector<FEMNode3D<T>>& getNodes() { return m_nodes; }
    const std::vector<FEMNode3D<T>>& getNodes() const { return m_nodes; }

    std::vector<FEMElement3D<T>>& getElements() { return m_elements; }
    const std::vector<FEMElement3D<T>>& getElements() const { return m_elements; }

    std::vector<FEMTrussElement3D<T>>& getTrusses() { return m_trusses; }
    const std::vector<FEMTrussElement3D<T>>& getTrusses() const { return m_trusses; }

    std::vector<FEMBeam3DElement<T>>& getBeams() { return m_beams; }
    const std::vector<FEMBeam3DElement<T>>& getBeams() const { return m_beams; }

    std::vector<FEMNodeRotationalState3D<T>>& getRotationalNodes() { return m_rot_nodes; }
    const std::vector<FEMNodeRotationalState3D<T>>& getRotationalNodes() const { return m_rot_nodes; }

    std::vector<FEMGaussPointHistory3D<T>>& getGaussPointHistory() { return m_gp_history; }
    const std::vector<FEMGaussPointHistory3D<T>>& getGaussPointHistory() const { return m_gp_history; }
    void ensureGaussPointHistory();

    std::vector<FEMFacet3D<T>>& getSurfaceFacets() { if (m_surface_facets_dirty) extractBoundaryFacets(); return m_surface_facets; }
    const std::vector<FEMFacet3D<T>>& getSurfaceFacets() const { if (m_surface_facets_dirty) const_cast<FEMSolver3D<T>*>(this)->extractBoundaryFacets(); return m_surface_facets; }
    void invalidateSurfaceFacets() { m_surface_facets_dirty = true; }
    const std::vector<int>& getFaceNeighbors() {
        if (m_face_neighbors.size() != m_elements.size() * 6) buildFaceConnectivity();
        return m_face_neighbors;
    }

    const std::vector<MaterialTable3D>& getMaterialTables() const { return m_material_tables; }
    std::vector<MaterialTable3D>& getMaterialTables() { return m_material_tables; }

    const FEMEnergyTracker<T>& getEnergyTracker() const { return m_energy_tracker; }

    T getSimTime() const { return m_sim_time; }
    void setSimTime(T sim_time) { m_sim_time = sim_time; }
    int getStepCount() const { return m_step_count; }
    T getLastDt() const { return m_last_dt; }
    T getLastCFL() const { return m_last_cfl; }
    T getMaxVelocity() const;
    T getMaxPlasticStrain() const;
    T getMaxVonMisesStress() const;

    // Multi-Physics Coupling & MPM Particle Conversion
    void setMPMSolver(MPMSolver3D* mpm_solver) { m_mpm_solver = mpm_solver; m_mpm_material_offset = 0; m_mpm_synced_fem_mat_count = 0; }
    void setMPMSolver(std::shared_ptr<MPMSolver3D> mpm_solver) { m_mpm_solver_ref = mpm_solver; m_mpm_solver = mpm_solver.get(); m_mpm_material_offset = 0; m_mpm_synced_fem_mat_count = 0; }
    MPMSolver3D* getMPMSolver() const { return m_mpm_solver; }
    void syncMaterialTablesToMPM();
    int getMPMMaterialOffset() const { return m_mpm_material_offset; }
    void convertElementToMPMParticles(const FEMElement3D<T>& elem, std::vector<MPMParticle3D>& out_particles, const float* v_cluster_com = nullptr) const;

    // Lysmer-Kuhlemeyer Absorbing Boundary Condition
    void setLysmerParams(const LysmerBoundaryParams& params) { m_lysmer_params = params; }
    const LysmerBoundaryParams& getLysmerParams() const { return m_lysmer_params; }
    void applyLysmerDashpots(T dt);

    // CUDA Stream Accessor
    void* getCudaStream() const { return m_cuda_stream; }

    void computeGlobalEnergy();

    void getMeshBoundingBox(T& min_x, T& max_x, T& min_y, T& max_y, T& min_z, T& max_z) const {
        if (m_nodes.empty()) {
            min_x = min_y = min_z = static_cast<T>(0);
            max_x = max_y = max_z = static_cast<T>(0);
            return;
        }
        min_x = max_x = m_nodes[0].x[0];
        min_y = max_y = m_nodes[0].x[1];
        min_z = max_z = m_nodes[0].x[2];
        for (size_t i = 1; i < m_nodes.size(); ++i) {
            const auto& n = m_nodes[i];
            if (n.x[0] < min_x) min_x = n.x[0];
            if (n.x[0] > max_x) max_x = n.x[0];
            if (n.x[1] < min_y) min_y = n.x[1];
            if (n.x[1] > max_y) max_y = n.x[1];
            if (n.x[2] < min_z) min_z = n.x[2];
            if (n.x[2] > max_z) max_z = n.x[2];
        }
    }

private:
    void computeElementForces(T dt);
    void computeHourglassForcesFB(FEMElement3D<T>& elem, T dt, const T x_nodes[8][3], const T v_nodes[8][3], const T B[6][24], const T dN_dx[8][3], T detJ, T cd, T char_len);
    void updateKinematicsCentralDifference(T dt);
    void updateRotationalKinematicsCentralDifference(T dt);
    void extractBoundaryFacets();
    void buildFaceConnectivity();

    std::vector<int> m_face_neighbors; // Size: m_elements.size() * 6. Stores neighbor element ID for each face (-1 if boundary).

    // Pre-allocated buffers for Tet4-ANP (Average Nodal Pressure), Option C Cohesive Node-Splitting, and step/erosion loops
    std::vector<T> m_nodal_vol_cur;
    std::vector<T> m_nodal_vol_ref;
    std::vector<T> m_nodal_dvol_dt;
    std::vector<int> m_node_elem_ref_count;
    std::vector<std::array<T, 3>> m_v_half_list;
    std::vector<T> m_mpm_impulse_accum;
    bool m_has_pending_mpm_impulse{false};
    std::vector<T> m_ep_bar_effective;
    std::vector<int> m_active_elem_count;
    FEMContact3D<T> m_contact_solver;
    size_t m_max_nodes_capacity{0};
    std::vector<FEMDetonator3D> m_detonators;

    // Geometric Shape Function Derivatives for Hex8
    void computeHex8BMatrix(const T x_nodes[8][3], T B[6][24], T& detJ) const;

    // Domain Bounds
    T m_xmin{0.0f}, m_xmax{1.0f};
    T m_ymin{0.0f}, m_ymax{1.0f};
    T m_zmin{0.0f}, m_zmax{1.0f};

    // Scheme Parameters
    FEMIntegrationScheme m_integration_scheme{FEMIntegrationScheme::OnePointFB};
    FEMHourglassModel m_hourglass_model{FEMHourglassModel::FlanaganBelytschkoViscous};
    T m_hourglass_coeff{0.10f};

    BlastPhysicsParams<T> m_physics_params;
    FEMErosionCriteria<T> m_erosion_criteria;
    FEMEnergyTracker<T> m_energy_tracker;
    T m_contact_penalty_scale{1.0f};
    T m_friction_static{0.3f};
    T m_friction_kinetic{0.2f};
    T m_contact_damping{0.20f};
    std::vector<FEMContactPairParam<T>> m_contact_pairs;
    T m_pinball_radius_scale{1.0f};
    int m_domain_bc[6]{0, 0, 0, 0, 0, 0}; // 0=Infinite, 1=Transmitting, 2=Reflecting, 3=RigidWall
    FEMContactSearchMethod m_contact_search_method{FEMContactSearchMethod::HierarchicalOctaveGrid};
    int m_next_part_id{1};

    // Core Data Containers
    std::vector<FEMNode3D<T>> m_nodes;
    std::vector<FEMElement3D<T>> m_elements;
    std::vector<FEMPinball3D<T>> m_pinballs;
    std::unordered_map<uint64_t, uint8_t> m_shared_voxel_occupied;
    std::vector<FEMTrussElement3D<T>> m_trusses;
    std::vector<FEMBeam3DElement<T>> m_beams;
    std::vector<FEMNodeRotationalState3D<T>> m_rot_nodes;
    std::vector<int> m_global_to_rot_node;
    std::vector<FEMGaussPointHistory3D<T>> m_gp_history;
    std::vector<FEMFacet3D<T>> m_surface_facets;
    std::vector<MaterialTable3D> m_material_tables;
    bool m_surface_facets_dirty{true};

    // Time Integration State
    T m_sim_time{0.0f};
    T m_last_dt{1.0e-6f};
    T m_last_cfl{0.3f};
    int m_step_count{0};

    // Multi-Physics Solver References
    MPMSolver3D* m_mpm_solver{nullptr};
    std::shared_ptr<MPMSolver3D> m_mpm_solver_ref{nullptr};
    int m_mpm_material_offset{0};
    size_t m_mpm_synced_fem_mat_count{0};
    LysmerBoundaryParams m_lysmer_params;
    void* m_cuda_stream{nullptr};
};

} // namespace Blast

#endif // FEM_SOLVER_3D_HPP

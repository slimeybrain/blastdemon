#ifndef NESTED_CFD_KERNELS_3D_CUH
#define NESTED_CFD_KERNELS_3D_CUH

#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>
#include <algorithm>
#include "cfd_tile.hpp"
#include "cfd_eos_water.hpp"
#include "materials.hpp"
#include "nested_submesh_types.hpp"

struct Charge3DParams;

namespace Blast {
namespace NestedGPU {

struct GPURootStepArgs3D {
    double dt_root{0.0};
    double t_root{0.0};
    unsigned long long max_cfl_bits{0ULL};
    unsigned long long next_max_rate_bits{0ULL};
    int terminated_flag{0};
    int pad_{0};
};

struct GPUNestedPatchParams3D {
    int nx{0}, ny{0}, nz{0};
    int ntx{0}, nty{0}, ntz{0};
    int total_tiles{0};
    int ghost_margin{0};

    double dx{1.0};
    double xmin{0.0}, ymin{0.0}, zmin{0.0};
    double root_zmin{0.0}, root_zmax{1.0};

    double gamma{1.4};
    double ambient_rho{1.225};
    double ambient_p{101325.0};

    int bc[6]{0, 0, 0, 0, 0, 0};
    uint8_t touches_domain_bc[6]{1, 1, 1, 1, 1, 1};
    uint8_t is_water{0};
    uint8_t has_gravity{0};
    uint8_t has_loaded_geom{0};
    uint8_t pad0_[3]{0, 0, 0};

    int spatial_order{2};
    int scheme_id{1};      // 0 = MUSCL_HANCOCK, 1 = ADER_2, 2 = ADER_3
    int flux_scheme_id{0}; // 0 = Rusanov, 1 = AUSM+, 2 = HLLC
    int cumulative_ratio{1};

    double gravity_x{0.0}, gravity_y{0.0}, gravity_z{0.0};
    double charge_radius{0.0};
    double det_x{0.0}, det_y{0.0}, det_z{0.0}, det_start_time{0.0};
    double det_vel{0.0}, det_energy{0.0};

    TaitEOSParams tait{};
    Stratified3DParams strat{};
    MultiMat::JWLParams products{};
    MultiMat::JWLParams unreacted{};
    MultiMat::AfterburnParams afterburn{};
};

struct GPUCollarCoord3D {
    int li{0}, lj{0}, lk{0}, pad{0};
};

struct GPUCollarSample3D {
    double rho{0.0};
    double rhoux{0.0};
    double rhouy{0.0};
    double rhouz{0.0};
    double E{0.0};
    double alpha1{0.0};
    double alpha2{0.0};
    double arho1{0.0};
    double arho2{0.0};
    double ux{0.0};
    double uy{0.0};
    double uz{0.0};
    double p{0.0};
};

struct GPUProlongEntry3D {
    int dst_li{0}, dst_lj{0}, dst_lk{0};
    int donor_patch{0};
    int donor_li{0}, donor_lj{0}, donor_lk{0};
    int pad_{0};
    double rel_x{0.0}, rel_y{0.0}, rel_z{0.0};
};

struct GPUDonorPatchView3D {
    const GeometryTile3D* d_geom{nullptr};
    const int32_t* d_flat_to_slot{nullptr};
    const GPUCollarSample3D* d_snap_old{nullptr};
    const GPUCollarSample3D* d_snap_new{nullptr};
    const uint8_t* d_act{nullptr};
    int nx_tot{0}, ny_tot{0}, nz_tot{0};
    int ntx{0}, nty{0}, pad_{0};
    double dx{1.0}, xmin_alloc{0.0}, ymin_alloc{0.0}, zmin_alloc{0.0};
};

struct GPUSiblingCopyDesc3D {
    void* src_states{nullptr};
    void* src_U{nullptr};
    void* dst_states{nullptr};
    void* dst_U{nullptr};
    uint8_t* src_act{nullptr};
    uint8_t* dst_act{nullptr};
    const uint8_t* src_perm_cov{nullptr};
    const uint8_t* dst_perm_cov{nullptr};
    int src_i0{0}, src_j0{0}, src_k0{0};
    int dst_i0{0}, dst_j0{0}, dst_k0{0};
    int nx{0}, ny{0}, nz{0};
    int s_ntx{0}, s_nty{0}, s_ntz{0};
    int d_ntx{0}, d_nty{0}, d_ntz{0};
    int pad_{0};
};

// 1-to-1 coarse register face evaluation descriptor on an exterior coarse/sibling patch
struct GPUCoarseRegFaceDesc3D {
    double* d_delta_F_slot{nullptr};   // Points directly to child reg sheet delta_F[s_i * NC]
    uint8_t* d_recorded_slot{nullptr}; // Points directly to child reg sheet coarse_was_recorded[s_i]
    int gx_L{0}, gy_L{0}, gz_L{0};
    int gx_R{0}, gy_R{0}, gz_R{0};
    int qx{0}, qy{0}, qz{0};           // Exterior coarse cell local coords (pli, plj, plk)
    int dir{0};                        // 0=X, 1=Y, 2=Z
    double signed_area_scale{0.0};     // -sign * dx_coarse^2 ( gets multiplied by dt_patch )
};

// 1-to-1 fine boundary face evaluation descriptor on a child patch
struct GPUFineRegFaceDesc3D {
    double* d_fine_slot{nullptr};      // Points directly to fine_step_F[(fu + fv * nu_fine) * NC]
    int gx_L{0}, gy_L{0}, gz_L{0};
    int gx_R{0}, gy_R{0}, gz_R{0};
    int qx{0}, qy{0}, qz{0};           // Interior fine boundary cell local coords
    int dir{0};
};

// 1-to-1 lexical R x R substep reduction descriptor for an exposed coarse face
struct GPUFineCommitDesc3D {
    double* d_delta_F_slot{nullptr};
    const uint8_t* d_recorded_slot{nullptr};
    const double* d_fine_sheet_base{nullptr};
    int nu_fine{0};
    int cu{0}, cv{0};
    int R{2};
    double signed_fine_area{0.0};      // +sign * dx_fine^2 ( gets multiplied by dt_fine )
};

struct GPURefluxLeafSlot3D {
    void* d_U{nullptr};
    uint8_t* d_dirty_tiles{nullptr};
    int tile_idx{0};
    int cell_idx{0};
    int depth_layer{0};
    int pad_{0};
    double vol{0.0};
};

struct GPURefluxContrib3D {
    const double* d_delta_F_slot{nullptr};
    int leaf_begin{0};
    int leaf_end{0};
    int max_depth{4};
    int pad_{0};
};

// 1-to-1 unique exterior coarse collar cell target (concave-corner atomic-free!)
struct GPURefluxTargetCell3D {
    void* d_owner_U{nullptr};
    const GeometryTile3D* d_owner_geom{nullptr};
    const GPUCollarSample3D* d_owner_snap_old{nullptr};
    uint8_t* d_owner_dirty_tiles{nullptr};
    int tile_idx{0};
    int cell_idx{0};
    int collar_slot{-1};
    int contrib_begin{0};
    int contrib_end{0};
    int pad_{0};
    double V_c{1.0};
};

struct GPURestrictEntry3D {
    const void* d_child_U{nullptr};
    const void* d_child_states{nullptr};
    const GeometryTile3D* d_child_geom{nullptr};
    const uint8_t* d_child_act{nullptr};
    void* d_coarse_U{nullptr};
    void* d_coarse_states{nullptr};
    const GeometryTile3D* d_coarse_geom{nullptr};
    const uint8_t* d_coarse_act{nullptr};
    uint8_t* d_coarse_dirty_tiles{nullptr};
    int c_i0{0}, c_j0{0}, c_k0{0};
    int c_ntx{0}, c_nty{0}, R{2};
    int p_li{0}, p_lj{0}, p_lk{0};
    int p_ntx{0}, p_nty{0}, pad_{0};
    double child_dx{1.0}, child_zmin{0.0};
    double coarse_dx{1.0}, coarse_zmin{0.0};
};

struct GPUCollarSyncFaceDesc3D {
    uint8_t* d_parent_act{nullptr};
    const uint8_t* d_parent_perm_cov{nullptr};
    uint8_t* d_child_act{nullptr};
    const uint8_t* d_child_perm_cov{nullptr};
    const uint8_t* d_recorded_slot{nullptr};
    int pli{0}, plj{0}, plk{0};
    int p_ntx{0}, p_nty{0}, p_ntz{0};
    int c_ntx{0}, c_nty{0}, c_ntz{0};
    int c_nx_int{0}, c_ny_int{0}, c_nz_int{0};
    int Gc{3}, R{2}, face_f{0}, cu{0}, cv{0};
};

// -----------------------------------------------------------------------------
// Exact FP64 3-Zone Stratified Hydrostatic Device Evaluator (matches DetailTait64)
// -----------------------------------------------------------------------------
__host__ __device__ inline double pressureIsentropicExactGPU(
    double rho, double B, double gamma_t, double rho0, double p_cav, double p0
) {
    const double rho_safe = fmax(1.0, rho);
    const double r0 = fmax(1.0, rho0);
    const double mu = fmin(fmax((rho_safe - r0) / r0, -0.95), 9.0);
    const double p = B * expm1(gamma_t * log1p(mu)) + p0;
    return fmax(p_cav, p);
}

__host__ __device__ inline double densityIsentropicExactGPU(
    double p, double B, double gamma_t, double rho0, double p0
) {
    const double r0 = fmax(1.0, rho0);
    const double rel_p = fmax(-0.999999, (p - p0) / B);
    return r0 + r0 * expm1(log1p(rel_p) / gamma_t);
}

__host__ __device__ inline double energyIsentropicExactGPU(
    double rho, double B, double gamma_t, double rho0, double /*p0*/ = 101325.0
) {
    return TaitEOSWater::compute_energy_isentropic<double>(rho, B, gamma_t, rho0);
}

__host__ __device__ inline void hydrostaticStateExactGPU(
    double z, double z_surf, double g_mag, double p_atm,
    double& out_p, double& out_rho,
    double B, double gamma_t, double rho0
) {
    const double depth = fmax(0.0, z_surf - z);
    const double gm1 = gamma_t - 1.0;
    const double arg = fmax(-0.999999, (gm1 / gamma_t) * (rho0 * g_mag * depth) / B);
    out_rho = rho0 + rho0 * expm1(log1p(arg) / gm1);
    out_p = pressureIsentropicExactGPU(out_rho, B, gamma_t, rho0, TaitEOSWater::P_CAV, p_atm);
}

__host__ __device__ inline void soilHydrostaticStateExactGPU(
    double z, double seabed_z, double p_bed,
    double rho0_soil, double B_soil, double gamma_soil, double p0_soil, double g_mag, double p_cav_soil,
    double& out_p, double& out_rho
) {
    const double depth = fmax(0.0, seabed_z - z);
    const double gm1 = gamma_soil - 1.0;
    const double rho_top = densityIsentropicExactGPU(p_bed, B_soil, gamma_soil, rho0_soil, p0_soil);
    const double mu_top = fmin(fmax((rho_top - rho0_soil) / rho0_soil, -0.95), 9.0);
    const double base_m1 = expm1(gm1 * log1p(mu_top));
    const double arg_m1 = fmax(-0.999999, base_m1 + (gm1 / gamma_soil) * (rho0_soil * g_mag * depth) / B_soil);
    out_rho = rho0_soil + rho0_soil * expm1(log1p(arg_m1) / gm1);
    out_p = pressureIsentropicExactGPU(out_rho, B_soil, gamma_soil, rho0_soil, p_cav_soil, p0_soil);
}

__host__ __device__ inline int classifyStratifiedZoneExactGPU(
    const Stratified3DParams& strat,
    double z_eval, double z_dom_lo, double z_dom_hi,
    double alpha_he, double rho_val
) {
    if (!strat.enabled || alpha_he >= 0.5) return -1;
    const double hi_b = fmax(z_dom_lo, z_dom_hi);
    const double z_cls = fmin(fmax(z_eval, z_dom_lo), hi_b);
    if (rho_val > 1600.0 || (z_cls < strat.seabed_surface_z && (rho_val < 0.0 || rho_val > 500.0))) return 2;
    if (z_cls > strat.water_surface_z) return (rho_val >= 300.0) ? 1 : 0;
    if (z_cls >= strat.seabed_surface_z) {
        if (alpha_he > 0.02 && rho_val > 0.0 && rho_val < 100.0) return -1;
        return 1;
    }
    return 2;
}

__host__ __device__ inline void evalStratifiedZoneRefExactGPU(
    const Stratified3DParams& strat, double grav_z, double z_eval, int zone_id,
    double& p0_out, double& rho0_out
) {
    double g_mag = fabs(strat.gravity_z);
    if (g_mag < 1.0e-6) g_mag = fabs(grav_z);
    if (g_mag < 1.0e-6) g_mag = 9.81;
    if (zone_id == 0) {
        const double z_air = z_eval - strat.water_surface_z;
        p0_out = fmax(1.0, strat.p_atm - strat.air_rho * g_mag * z_air);
        rho0_out = strat.air_rho;
    } else if (zone_id == 1) {
        hydrostaticStateExactGPU(
            z_eval, strat.water_surface_z, g_mag, strat.p_atm,
            p0_out, rho0_out, strat.tait_B, strat.tait_gamma, strat.tait_rho0);
    } else {
        double p_bed = 0.0, rho_bed = 0.0;
        hydrostaticStateExactGPU(
            strat.seabed_surface_z, strat.water_surface_z, g_mag, strat.p_atm,
            p_bed, rho_bed, strat.tait_B, strat.tait_gamma, strat.tait_rho0);
        const double gs = strat.soil_gamma > 0.0 ? strat.soil_gamma : 4.0;
        const double r0s = strat.soil_density > 0.0 ? strat.soil_density : 2000.0;
        const double c0s = strat.soil_c0 > 0.0 ? strat.soil_c0 : 2500.0;
        const double Bs = (r0s * c0s * c0s) / gs;
        const double pcav_s = strat.soil_p_cav != 0.0 ? strat.soil_p_cav : -1.0e5;
        soilHydrostaticStateExactGPU(
            z_eval, strat.seabed_surface_z, p_bed, r0s, Bs, gs, strat.p_atm, g_mag, pcav_s, p0_out, rho0_out);
    }
}

__host__ __device__ inline void evalDomainHydrostaticRefGPU(
    const GPUNestedPatchParams3D& P, double z, double& rho_ref, double& p_ref, int& zone_id
) {
    if (P.strat.enabled) {
        const double z_dom_lo = P.root_zmin + 0.5 * (P.dx * static_cast<double>(P.cumulative_ratio));
        const double z_dom_hi = P.root_zmax - 0.5 * (P.dx * static_cast<double>(P.cumulative_ratio));
        const double hi_b = fmax(z_dom_lo, z_dom_hi);
        const double z_cls = fmin(fmax(z, z_dom_lo), hi_b);
        if (z_cls > P.strat.water_surface_z) zone_id = 0;
        else if (z_cls >= P.strat.seabed_surface_z) zone_id = 1;
        else zone_id = 2;
        evalStratifiedZoneRefExactGPU(P.strat, P.gravity_z, z, zone_id, p_ref, rho_ref);
    } else if (P.has_gravity && fabs(P.gravity_z) > 1.0e-12) {
        zone_id = 0;
        rho_ref = P.ambient_rho;
        p_ref = fmax(1.0, P.ambient_p + P.ambient_rho * P.gravity_z * (z - P.root_zmin));
    } else {
        zone_id = 0;
        rho_ref = P.ambient_rho;
        p_ref = P.ambient_p;
    }
}

// -----------------------------------------------------------------------------
// Typed CUDA Kernel Launchers (instantiated in nested_cfd_kernels_3d.cu)
// -----------------------------------------------------------------------------
template <typename RealType, bool IsMultiMaterial>
void launch_init_stratified_patch_3d(
    const GPUNestedPatchParams3D& P,
    PrimitiveTile3D<RealType, IsMultiMaterial>* d_states,
    ConservativeTile3D<RealType, IsMultiMaterial>* d_U,
    uint8_t* d_active_tiles,
    const uint8_t* d_perm_covered_tiles,
    const Charge3DParams& charge,
    cudaStream_t stream
);

template <typename RealType, bool IsMultiMaterial>
void launch_sync_cons_from_prim_3d(
    const GPUNestedPatchParams3D& P,
    const PrimitiveTile3D<RealType, IsMultiMaterial>* d_states,
    ConservativeTile3D<RealType, IsMultiMaterial>* d_U,
    cudaStream_t stream
);

template <typename RealType, bool IsMultiMaterial>
void launch_check_and_dilate_active_tiles_3d(
    const GPUNestedPatchParams3D& P,
    const PrimitiveTile3D<RealType, IsMultiMaterial>* d_states,
    uint8_t* d_active_tiles,
    uint8_t* d_temp_active,
    const uint8_t* d_perm_covered_tiles,
    cudaStream_t stream
);

template <typename RealType, bool IsMultiMaterial>
void launch_wake_halo_tiles_3d(
    const GPUNestedPatchParams3D& P,
    const PrimitiveTile3D<RealType, IsMultiMaterial>* d_states,
    uint8_t* d_active_tiles,
    uint8_t* d_temp_active,
    const uint8_t* d_perm_covered_tiles,
    cudaStream_t stream
);

void launch_or_min_active_tiles_3d(
    uint8_t* d_active_tiles,
    uint8_t* d_min_active_tiles,
    const uint8_t* d_perm_covered_tiles,
    int total_tiles,
    bool update_min_from_act,
    cudaStream_t stream
);

void launch_sync_sibling_active_tiles_3d(
    const GPUSiblingCopyDesc3D* d_descs,
    int num_descs,
    int* d_changed_flag,
    cudaStream_t stream,
    int radius = 2
);

void launch_sync_collar_active_tiles_3d(
    const GPUCollarSyncFaceDesc3D* d_descs,
    int num_descs,
    bool recorded_only_mode,
    int* d_changed_flag,
    cudaStream_t stream,
    int radius = 2
);

template <typename RealType, bool IsMultiMaterial>
void launch_compute_patch_max_rate_3d(
    const GPUNestedPatchParams3D& P,
    const PrimitiveTile3D<RealType, IsMultiMaterial>* d_states,
    const GeometryTile3D* d_geom,
    const uint8_t* d_active_tiles,
    const uint8_t* d_covered_cells,
    unsigned long long* d_max_rate_bits,
    cudaStream_t stream
);

template <typename RealType, bool IsMultiMaterial>
void launch_snapshot_collar_3d(
    const GPUNestedPatchParams3D& P,
    const PrimitiveTile3D<RealType, IsMultiMaterial>* d_states,
    const ConservativeTile3D<RealType, IsMultiMaterial>* d_U,
    const GPUCollarCoord3D* d_coords,
    int num_coords,
    GPUCollarSample3D* d_dst_snap,
    cudaStream_t stream
);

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
    const uint8_t* d_child_active_tiles = nullptr
);

template <typename RealType, bool IsMultiMaterial>
void launch_sibling_copy_one_3d(
    const GPUSiblingCopyDesc3D& desc,
    cudaStream_t stream
);

template <typename RealType, bool IsMultiMaterial>
void launch_fill_domain_bc_halos_3d(
    const GPUNestedPatchParams3D& P,
    PrimitiveTile3D<RealType, IsMultiMaterial>* d_states,
    ConservativeTile3D<RealType, IsMultiMaterial>* d_U,
    int64_t alloc_i0, int64_t alloc_j0, int64_t alloc_k0,
    int h_nx, int h_ny, int h_nz,
    int64_t dom_nx_lvl, int64_t dom_ny_lvl, int64_t dom_nz_lvl,
    cudaStream_t stream
);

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
);

template <bool IsMultiMaterial>
void launch_commit_fine_register_substep_3d(
    const GPUFineCommitDesc3D* d_descs,
    int num_descs,
    const GPURootStepArgs3D* d_step_args,
    double dt_fine_scale_from_root,
    cudaStream_t stream
);

template <typename RealType, bool IsMultiMaterial>
void launch_apply_group_reflux_3d(
    const GPURefluxTargetCell3D* d_targets,
    int num_targets,
    const GPURefluxContrib3D* d_contribs,
    const GPURefluxLeafSlot3D* d_leaf_slots,
    cudaStream_t stream
);

template <typename RealType, bool IsMultiMaterial>
void launch_restrict_child_to_coarse_3d(
    const GPUNestedPatchParams3D& root_P,
    const GPURestrictEntry3D* d_entries,
    int num_entries,
    cudaStream_t stream,
    bool skip_inactive_tiles = false
);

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
);

template <typename RealType, bool IsMultiMaterial>
void launch_reduce_patch_ledger_3d(
    const GPUNestedPatchParams3D& P,
    const ConservativeTile3D<RealType, IsMultiMaterial>* d_U,
    const GeometryTile3D* d_geom,
    const uint8_t* d_covered_cells,
    double* d_tile_out7,
    cudaStream_t stream
);

} // namespace NestedGPU
} // namespace Blast

#endif // NESTED_CFD_KERNELS_3D_CUH

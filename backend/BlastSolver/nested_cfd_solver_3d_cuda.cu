#include "nested_cfd_solver_3d.hpp"
#include "cfd_solver_3d_cuda.hpp"
#include "nested_cfd_patch_kernels_3d.cuh"
#include "ImmersedBoundary.hpp"
#include "system_memory_guard.hpp"
#include <array>
#include <chrono>
#include <cmath>
#include <map>
#include <tuple>
#include <algorithm>
#include <stdexcept>

namespace Blast {

using namespace NestedGPU;

template <typename RealType, bool IsMultiMaterial>
class NestedCFDSolver3DCuda final : public NestedCFDSolver3DBase {
public:
    using PatchCuda = CFDSolver3DCuda<RealType, IsMultiMaterial>;

private:
    struct SubcycleGroupGPU {
        int level{0};
        int ratio{1};
        std::vector<int> patches;
        std::vector<int> child_group_ids;
        std::vector<int> all_direct_children;
        std::vector<SiblingCopyBox3D> sibling_copies;

        GPUSiblingCopyDesc3D* d_sib_descs{nullptr};
        int num_sib_descs{0};
        std::vector<GPUSiblingCopyDesc3D> h_sib_descs;

        GPURefluxTargetCell3D* d_reflux_targets{nullptr};
        int num_reflux_targets{0};
        GPURefluxContrib3D* d_reflux_contribs{nullptr};
        int num_reflux_contribs{0};
        GPURefluxLeafSlot3D* d_reflux_leaves{nullptr};
        int num_reflux_leaves{0};
    };

    struct PatchGPUBuffers {
        PrimitivePredictorTile3D<RealType, IsMultiMaterial>* d_states_pred{nullptr};
        PrimitivePredictorTile3D<RealType, IsMultiMaterial>* d_states_int{nullptr};
        PrimitivePredictorTile3D<RealType, IsMultiMaterial>* d_dW_dt{nullptr};
        GeometryTile3D* d_geom{nullptr};
        uint8_t* d_tile_near_bnd{nullptr};
        uint8_t* d_temp_active{nullptr};
        uint8_t* d_min_active{nullptr};
        uint8_t* d_perm_covered_tiles{nullptr};
        uint8_t* d_covered_cells{nullptr};
        uint8_t* d_dirty_tiles{nullptr};
        double* d_ledger_tiles7{nullptr};

        PrimitiveTile3D<RealType, IsMultiMaterial>* d_ckpt_states{nullptr};
        ConservativeTile3D<RealType, IsMultiMaterial>* d_ckpt_U{nullptr};
        uint8_t* d_ckpt_active{nullptr};

        GPUCollarCoord3D* d_collar_coords{nullptr};
        int32_t* d_flat_to_slot{nullptr};
        GPUCollarSample3D* d_snap_old{nullptr};
        GPUCollarSample3D* d_snap_new{nullptr};
        int num_collar_coords{0};

        GPUProlongEntry3D* d_prolong_entries{nullptr};
        int num_prolong_entries{0};

        GPUCoarseRegFaceDesc3D* d_coarse_reg_descs{nullptr};
        int num_coarse_reg_descs{0};
        GPUFineRegFaceDesc3D* d_fine_reg_descs{nullptr};
        int num_fine_reg_descs{0};
        GPUFineCommitDesc3D* d_fine_commit_descs{nullptr};
        int num_fine_commit_descs{0};
        GPUCollarSyncFaceDesc3D* d_recorded_sync_descs{nullptr};
        int num_recorded_sync_descs{0};

        GPURestrictEntry3D* d_restrict_entries{nullptr};
        int num_restrict_entries{0};

        double* d_reg_delta_F{nullptr};
        size_t reg_delta_F_doubles{0};
        uint8_t* d_reg_recorded{nullptr};
        size_t reg_recorded_bytes{0};
        double* d_reg_fine_step{nullptr};
        size_t reg_fine_step_doubles{0};
        size_t sheet_coarse_offsets[6]{0,0,0,0,0,0};
        size_t sheet_fine_offsets[6]{0,0,0,0,0,0};
    };

    struct HostCollarLayout {
        std::vector<GPUCollarCoord3D> coords;
        std::vector<int32_t> flat_to_slot;
        int nx_tot{0}, ny_tot{0}, nz_tot{0};
        int32_t lookup(int li, int lj, int lk) const {
            if (li < 0 || li >= nx_tot || lj < 0 || lj >= ny_tot || lk < 0 || lk >= nz_tot) return -1;
            size_t f = (size_t)li + (size_t)nx_tot * ((size_t)lj + (size_t)ny_tot * (size_t)lk);
            return f < flat_to_slot.size() ? flat_to_slot[f] : -1;
        }
    };

    int root_nx_{0}, root_ny_{0}, root_nz_{0};
    double root_dx_{1.0};
    double root_xmin_{0.0}, root_ymin_{0.0}, root_zmin_{0.0};
    std::vector<SubMeshSpec3D> specs_;
    SpaceTimeScheme3D scheme_{SpaceTimeScheme3D::ADER_2};
    int spatial_order_{2};
    int flux_scheme_id_{0}; // 0=Rusanov, 1=AUSM+, 2=HLLC
    double det_x_{0.0}, det_y_{0.0}, det_z_{0.0}, det_start_time_{0.0};
    std::array<BCType3D, 6> root_bcs_{
        BCType3D::REFLECTIVE, BCType3D::TRANSMISSIVE,
        BCType3D::REFLECTIVE, BCType3D::TRANSMISSIVE,
        BCType3D::REFLECTIVE, BCType3D::TRANSMISSIVE
    };
    Stratified3DParams strat_world_{};

    NestedHierarchyPlan3D plan_;
    std::vector<std::unique_ptr<PatchCuda>> patches_;
    std::vector<std::vector<int>> patches_by_level_;
    std::vector<SubcycleGroupGPU> subcycle_groups_;
    std::vector<FluxRegister3D<IsMultiMaterial>> host_flux_regs_;
    std::vector<HostCollarLayout> host_collars_;

    std::vector<std::vector<uint8_t>> host_covered_cells_;
    std::vector<std::vector<uint8_t>> host_perm_covered_tiles_;
    std::vector<std::vector<GeometryTile3D>> host_geom_by_patch_;
    std::vector<std::vector<uint8_t>> host_near_bnd_by_patch_;
    std::vector<uint8_t> has_geom_patch_;

    mutable std::vector<GPUNestedPatchParams3D> h_patch_params_;
    mutable std::vector<PatchGPUBuffers> gpu_patches_;
    GPUDonorPatchView3D* d_donor_views_{nullptr};
    GPUCollarSyncFaceDesc3D* d_all_collar_sync_descs_{nullptr};
    int num_all_collar_sync_descs_{0};
    GPUSiblingCopyDesc3D* d_all_sibling_descs_{nullptr};
    int num_all_sibling_descs_{0};

    GPURootStepArgs3D* d_step_args_{nullptr};
    GPURootStepArgs3D* h_pinned_step_args_{nullptr};
    unsigned long long* d_max_rate_bits_{nullptr};
    unsigned long long* h_pinned_max_rate_bits_{nullptr};
    mutable unsigned long long cached_max_rate_bits_{0ULL};
    mutable bool max_rate_cached_valid_{false};

    cudaStream_t stream_main_{nullptr};
    std::array<cudaStream_t, 4> sibling_streams_{nullptr, nullptr, nullptr, nullptr};
    std::vector<cudaEvent_t> fork_events_;
    std::array<cudaEvent_t, 4> join_events_{nullptr, nullptr, nullptr, nullptr};
    cudaGraph_t cuda_graph_{nullptr};
    cudaGraphExec_t graph_exec_{nullptr};
    mutable bool graph_dirty_{true};

    size_t nested_vram_bytes_{0};
    bool is_paused_{false};
    mutable bool external_patch_mutation_pending_{false};
    bool require_geometry_guard_{false};
    bool terminated_{false};
    std::atomic<bool>* cancel_flag_{nullptr};
    double current_time_{0.0};
    std::vector<double> per_level_compute_ms_;
    std::vector<ObstacleFace> composite_obstacle_faces_;
    std::vector<Gauge3D> gauges_;
    std::vector<double> gauge_times_;
    std::vector<float> gauge_values_;

    template <typename T>
    T* allocDev(size_t count) {
        if (count == 0) return nullptr;
        T* ptr = nullptr;
        size_t bytes = count * sizeof(T);
        CHECK_NESTED_CUDA(cudaMalloc(reinterpret_cast<void**>(&ptr), bytes));
        nested_vram_bytes_ += bytes;
        return ptr;
    }

    PrimitiveTile3D<RealType, IsMultiMaterial>* devStates(int p) const {
        return static_cast<PrimitiveTile3D<RealType, IsMultiMaterial>*>(patches_[p]->getDeviceStatesMutable());
    }
    ConservativeTile3D<RealType, IsMultiMaterial>* devU(int p) const {
        return static_cast<ConservativeTile3D<RealType, IsMultiMaterial>*>(patches_[p]->getDeviceUMutable());
    }
    uint8_t* devActive(int p) const {
        return const_cast<uint8_t*>(static_cast<const uint8_t*>(patches_[p]->getDeviceActiveTiles()));
    }

    void refreshPatchParamsHost() const {
        const double root_zmax = root_zmin_ + static_cast<double>(root_nz_) * root_dx_;
        h_patch_params_.resize(patches_.size());
        for (size_t p_idx = 0; p_idx < patches_.size(); ++p_idx) {
            const auto& sm = plan_.patches[p_idx];
            const auto& eng = *patches_[p_idx];
            GPUNestedPatchParams3D P{};
            P.nx = sm.nx_tot; P.ny = sm.ny_tot; P.nz = sm.nz_tot;
            P.ntx = (sm.nx_tot + 7) / 8; P.nty = (sm.ny_tot + 7) / 8; P.ntz = (sm.nz_tot + 7) / 8;
            P.total_tiles = P.ntx * P.nty * P.ntz;
            P.ghost_margin = sm.ghost_margin;
            P.dx = sm.dx;
            P.xmin = sm.xmin_alloc; P.ymin = sm.ymin_alloc; P.zmin = sm.zmin_alloc;
            P.root_zmin = root_zmin_; P.root_zmax = root_zmax;
            P.gamma = eng.getGamma();
            P.ambient_rho = eng.getAmbientRho();
            P.ambient_p = eng.getAmbientP();
            for (int f = 0; f < 6; ++f) {
                P.touches_domain_bc[f] = sm.touches_domain_bc[f];
                P.bc[f] = sm.touches_domain_bc[f] ? static_cast<int>(root_bcs_[f]) : static_cast<int>(BCType3D::TRANSMISSIVE);
            }
            P.is_water = (patches_[0]->isWaterTait() || strat_world_.enabled) ? 1 : 0;
            P.gravity_x = patches_[0]->getGravityX();
            P.gravity_y = patches_[0]->getGravityY();
            P.gravity_z = strat_world_.enabled ? strat_world_.gravity_z : patches_[0]->getGravityZ();
            P.has_gravity = (std::abs(P.gravity_x) > 1e-15 || std::abs(P.gravity_y) > 1e-15 || std::abs(P.gravity_z) > 1e-15) ? 1 : 0;
            P.has_loaded_geom = (p_idx < has_geom_patch_.size() && has_geom_patch_[p_idx]) ? 1 : 0;
            P.spatial_order = spatial_order_;
            P.scheme_id = strat_world_.enabled ? static_cast<int>(scheme_) : static_cast<int>(eng.getSpaceTimeScheme());
            P.flux_scheme_id = flux_scheme_id_;
            P.cumulative_ratio = sm.cumulative_ratio;
            P.charge_radius = charge_radius;
            P.det_x = det_x_; P.det_y = det_y_; P.det_z = det_z_; P.det_start_time = det_start_time_;
            const auto& mats = patches_[0]->getMaterialParameters();
            P.det_vel = mats.det_vel;
            P.det_energy = mats.detonation_energy;
            P.tait = patches_[0]->getTaitParams();
            P.strat = strat_world_;
            P.products = mats.products;
            P.unreacted = mats.unreacted;
            P.afterburn = mats.afterburn;
            h_patch_params_[p_idx] = P;
        }
    }

    void destroyGraph() const {
        if (graph_exec_) { cudaGraphExecDestroy(graph_exec_); const_cast<NestedCFDSolver3DCuda*>(this)->graph_exec_ = nullptr; }
        if (cuda_graph_) { cudaGraphDestroy(cuda_graph_); const_cast<NestedCFDSolver3DCuda*>(this)->cuda_graph_ = nullptr; }
        graph_dirty_ = true;
        max_rate_cached_valid_ = false;
    }

    void freeNestedDeviceBuffers() {
        destroyGraph();
        auto zfree = [](auto*& ptr) { if (ptr) { cudaFree(ptr); ptr = nullptr; } };
        for (auto& gp : gpu_patches_) {
            zfree(gp.d_states_pred); zfree(gp.d_states_int); zfree(gp.d_dW_dt);
            zfree(gp.d_geom); zfree(gp.d_tile_near_bnd);
            zfree(gp.d_temp_active); zfree(gp.d_min_active);
            zfree(gp.d_perm_covered_tiles); zfree(gp.d_covered_cells);
            zfree(gp.d_dirty_tiles); zfree(gp.d_ledger_tiles7);
            zfree(gp.d_ckpt_states); zfree(gp.d_ckpt_U); zfree(gp.d_ckpt_active);
            zfree(gp.d_collar_coords); zfree(gp.d_flat_to_slot);
            zfree(gp.d_snap_old); zfree(gp.d_snap_new);
            zfree(gp.d_prolong_entries);
            zfree(gp.d_coarse_reg_descs); zfree(gp.d_fine_reg_descs);
            zfree(gp.d_fine_commit_descs); zfree(gp.d_recorded_sync_descs);
            zfree(gp.d_restrict_entries);
            zfree(gp.d_reg_delta_F); zfree(gp.d_reg_recorded); zfree(gp.d_reg_fine_step);
        }
        for (auto& g : subcycle_groups_) {
            zfree(g.d_sib_descs);
            zfree(g.d_reflux_targets); zfree(g.d_reflux_contribs); zfree(g.d_reflux_leaves);
        }
        zfree(d_donor_views_);
        zfree(d_all_collar_sync_descs_);
        zfree(d_all_sibling_descs_);
        zfree(d_step_args_);
        zfree(d_max_rate_bits_);
        nested_vram_bytes_ = 0;
    }

    void collectLeafSlotsHost(int p_id, int li, int lj, int lk, int depth_layer, std::vector<GPURefluxLeafSlot3D>& out) const {
        const auto& sm = plan_.patches[p_id];
        const int G = sm.ghost_margin;
        if (li < G || li >= G + sm.nx_int || lj < G || lj >= G + sm.ny_int || lk < G || lk >= G + sm.nz_int) return;
        int ntx = (sm.nx_tot + 7) / 8, nty = (sm.ny_tot + 7) / 8;
        int t = (li >> 3) + (lj >> 3) * ntx + (lk >> 3) * ntx * nty;
        int c = (li & 7) + ((lj & 7) << 3) + ((lk & 7) << 6);
        if (has_geom_patch_[p_id] && !host_geom_by_patch_[p_id].empty() && host_geom_by_patch_[p_id][t].cells[c].is_boundary) return;
        if (!host_covered_cells_[p_id][(size_t)t * 512 + c]) {
            GPURefluxLeafSlot3D sl{};
            sl.d_U = devU(p_id);
            sl.d_dirty_tiles = gpu_patches_[p_id].d_dirty_tiles;
            sl.tile_idx = t; sl.cell_idx = c; sl.depth_layer = depth_layer;
            sl.vol = sm.dx * sm.dx * sm.dx;
            out.push_back(sl);
            return;
        }
        if (sm.level >= plan_.max_level) return;
        int64_t gi = sm.global_box.i0 + (li - G), gj = sm.global_box.j0 + (lj - G), gk = sm.global_box.k0 + (lk - G);
        for (int gc_id : patches_by_level_[sm.level + 1]) {
            const auto& gc = plan_.patches[gc_id];
            if (plan_.patches[gc.parent_patch_index].cumulative_ratio != sm.cumulative_ratio) continue;
            if (gi >= gc.parent_global_box.i0 && gi < gc.parent_global_box.i1 &&
                gj >= gc.parent_global_box.j0 && gj < gc.parent_global_box.j1 &&
                gk >= gc.parent_global_box.k0 && gk < gc.parent_global_box.k1) {
                int Rg = gc.refinement_ratio, Gg = gc.ghost_margin;
                int bi = (int)(gi * Rg - gc.global_box.i0) + Gg;
                int bj = (int)(gj * Rg - gc.global_box.j0) + Gg;
                int bk = (int)(gk * Rg - gc.global_box.k0) + Gg;
                for (int rk = 0; rk < Rg; ++rk)
                    for (int rj = 0; rj < Rg; ++rj)
                        for (int ri = 0; ri < Rg; ++ri)
                            collectLeafSlotsHost(gc_id, bi + ri, bj + rj, bk + rk, depth_layer, out);
                return;
            }
        }
    }

    static void fineBndCellHost(const SnappedSubMesh3D& child, int f, int fu, int fv, int& li, int& lj, int& lk) {
        const int G = child.ghost_margin;
        switch (f) {
            case 0: li = G;                    lj = G + fu; lk = G + fv; break;
            case 1: li = G + child.nx_int - 1; lj = G + fu; lk = G + fv; break;
            case 2: li = G + fu; lj = G;                    lk = G + fv; break;
            case 3: li = G + fu; lj = G + child.ny_int - 1; lk = G + fv; break;
            case 4: li = G + fu; lj = G + fv; lk = G;                    break;
            default: li = G + fu; lj = G + fv; lk = G + child.nz_int - 1; break;
        }
    }

    void allocateNestedDeviceBuffers() {
        if (plan_.max_level == 0 || is_paused_) return;
        freeNestedDeviceBuffers();
        const size_t nP = patches_.size();
        gpu_patches_.assign(nP, PatchGPUBuffers{});
        constexpr int NC = IsMultiMaterial ? 10 : 5;

        for (size_t p = 0; p < nP; ++p) {
            const auto& sm = plan_.patches[p];
            auto& gp = gpu_patches_[p];
            int ntx = (sm.nx_tot + 7) / 8, nty = (sm.ny_tot + 7) / 8, ntz = (sm.nz_tot + 7) / 8;
            size_t tt = (size_t)(ntx * nty * ntz);

            gp.d_states_pred = allocDev<PrimitivePredictorTile3D<RealType, IsMultiMaterial>>(tt);
            CHECK_NESTED_CUDA(cudaMemset(gp.d_states_pred, 0, tt * sizeof(PrimitivePredictorTile3D<RealType, IsMultiMaterial>)));
            if (scheme_ == SpaceTimeScheme3D::ADER_3) {
                gp.d_states_int = allocDev<PrimitivePredictorTile3D<RealType, IsMultiMaterial>>(tt);
                gp.d_dW_dt      = allocDev<PrimitivePredictorTile3D<RealType, IsMultiMaterial>>(tt);
                CHECK_NESTED_CUDA(cudaMemset(gp.d_states_int, 0, tt * sizeof(PrimitivePredictorTile3D<RealType, IsMultiMaterial>)));
                CHECK_NESTED_CUDA(cudaMemset(gp.d_dW_dt, 0, tt * sizeof(PrimitivePredictorTile3D<RealType, IsMultiMaterial>)));
            }
            if (has_geom_patch_[p] && host_geom_by_patch_[p].size() == tt) {
                gp.d_geom = allocDev<GeometryTile3D>(tt);
                gp.d_tile_near_bnd = allocDev<uint8_t>(tt);
                CHECK_NESTED_CUDA(cudaMemcpy(gp.d_geom, host_geom_by_patch_[p].data(), tt * sizeof(GeometryTile3D), cudaMemcpyHostToDevice));
                CHECK_NESTED_CUDA(cudaMemcpy(gp.d_tile_near_bnd, host_near_bnd_by_patch_[p].data(), tt, cudaMemcpyHostToDevice));
            }
            gp.d_temp_active = allocDev<uint8_t>(tt);
            gp.d_min_active  = allocDev<uint8_t>(tt);
            gp.d_dirty_tiles = allocDev<uint8_t>(tt);
            gp.d_ledger_tiles7 = allocDev<double>(tt * 7);
            gp.d_ckpt_states = allocDev<PrimitiveTile3D<RealType, IsMultiMaterial>>(tt);
            gp.d_ckpt_U      = allocDev<ConservativeTile3D<RealType, IsMultiMaterial>>(tt);
            gp.d_ckpt_active = allocDev<uint8_t>(tt);
            CHECK_NESTED_CUDA(cudaMemset(gp.d_temp_active, 0, tt));
            CHECK_NESTED_CUDA(cudaMemset(gp.d_min_active, 0, tt));
            CHECK_NESTED_CUDA(cudaMemset(gp.d_dirty_tiles, 0, tt));

            gp.d_perm_covered_tiles = allocDev<uint8_t>(tt);
            gp.d_covered_cells      = allocDev<uint8_t>(tt * 512);
            CHECK_NESTED_CUDA(cudaMemcpy(gp.d_perm_covered_tiles, host_perm_covered_tiles_[p].data(), tt, cudaMemcpyHostToDevice));
            CHECK_NESTED_CUDA(cudaMemcpy(gp.d_covered_cells, host_covered_cells_[p].data(), tt * 512, cudaMemcpyHostToDevice));

            const auto& hc = host_collars_[p];
            gp.num_collar_coords = (int)hc.coords.size();
            if (gp.num_collar_coords > 0) {
                gp.d_collar_coords = allocDev<GPUCollarCoord3D>(hc.coords.size());
                gp.d_flat_to_slot  = allocDev<int32_t>(hc.flat_to_slot.size());
                gp.d_snap_old      = allocDev<GPUCollarSample3D>(hc.coords.size());
                gp.d_snap_new      = allocDev<GPUCollarSample3D>(hc.coords.size());
                CHECK_NESTED_CUDA(cudaMemcpy(gp.d_collar_coords, hc.coords.data(), hc.coords.size() * sizeof(GPUCollarCoord3D), cudaMemcpyHostToDevice));
                CHECK_NESTED_CUDA(cudaMemcpy(gp.d_flat_to_slot, hc.flat_to_slot.data(), hc.flat_to_slot.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
                CHECK_NESTED_CUDA(cudaMemset(gp.d_snap_old, 0, hc.coords.size() * sizeof(GPUCollarSample3D)));
                CHECK_NESTED_CUDA(cudaMemset(gp.d_snap_new, 0, hc.coords.size() * sizeof(GPUCollarSample3D)));
            }

            if (p >= 1) {
                const auto& pl = plan_.prolong_lists[p];
                gp.num_prolong_entries = (int)pl.size();
                if (!pl.empty()) {
                    std::vector<GPUProlongEntry3D> hpe(pl.size());
                    for (size_t i = 0; i < pl.size(); ++i) {
                        hpe[i].dst_li = pl[i].dst_local_i; hpe[i].dst_lj = pl[i].dst_local_j; hpe[i].dst_lk = pl[i].dst_local_k;
                        hpe[i].donor_patch = pl[i].donor_patch_index;
                        hpe[i].donor_li = pl[i].donor_local_i; hpe[i].donor_lj = pl[i].donor_local_j; hpe[i].donor_lk = pl[i].donor_local_k;
                        hpe[i].rel_x = pl[i].rel_x; hpe[i].rel_y = pl[i].rel_y; hpe[i].rel_z = pl[i].rel_z;
                    }
                    gp.d_prolong_entries = allocDev<GPUProlongEntry3D>(hpe.size());
                    CHECK_NESTED_CUDA(cudaMemcpy(gp.d_prolong_entries, hpe.data(), hpe.size() * sizeof(GPUProlongEntry3D), cudaMemcpyHostToDevice));
                }

                const auto& reg = host_flux_regs_[p];
                size_t c_tot = 0, f_tot = 0;
                for (int f = 0; f < 6; ++f) {
                    gp.sheet_coarse_offsets[f] = c_tot;
                    gp.sheet_fine_offsets[f]   = f_tot;
                    c_tot += (size_t)reg.sheets[f].nu_coarse * (size_t)reg.sheets[f].nv_coarse;
                    f_tot += (size_t)reg.sheets[f].nu_fine   * (size_t)reg.sheets[f].nv_fine;
                }
                gp.reg_delta_F_doubles = c_tot * NC;
                gp.reg_recorded_bytes  = c_tot;
                gp.reg_fine_step_doubles = f_tot * NC;
                gp.d_reg_delta_F   = allocDev<double>(gp.reg_delta_F_doubles);
                gp.d_reg_recorded  = allocDev<uint8_t>(gp.reg_recorded_bytes);
                gp.d_reg_fine_step = allocDev<double>(gp.reg_fine_step_doubles);
                CHECK_NESTED_CUDA(cudaMemset(gp.d_reg_delta_F, 0, gp.reg_delta_F_doubles * sizeof(double)));
                CHECK_NESTED_CUDA(cudaMemset(gp.d_reg_recorded, 0, gp.reg_recorded_bytes));
                CHECK_NESTED_CUDA(cudaMemset(gp.d_reg_fine_step, 0, gp.reg_fine_step_doubles * sizeof(double)));
            }
        }

        // Donor views
        std::vector<GPUDonorPatchView3D> hdviews(nP);
        for (size_t p = 0; p < nP; ++p) {
            const auto& sm = plan_.patches[p];
            hdviews[p].d_geom = gpu_patches_[p].d_geom;
            hdviews[p].d_flat_to_slot = gpu_patches_[p].d_flat_to_slot;
            hdviews[p].d_snap_old = gpu_patches_[p].d_snap_old;
            hdviews[p].d_snap_new = gpu_patches_[p].d_snap_new;
            hdviews[p].d_act = devActive((int)p);
            hdviews[p].nx_tot = sm.nx_tot; hdviews[p].ny_tot = sm.ny_tot; hdviews[p].nz_tot = sm.nz_tot;
            hdviews[p].ntx = (sm.nx_tot + 7) / 8; hdviews[p].nty = (sm.ny_tot + 7) / 8;
            hdviews[p].dx = sm.dx;
            hdviews[p].xmin_alloc = sm.xmin_alloc; hdviews[p].ymin_alloc = sm.ymin_alloc; hdviews[p].zmin_alloc = sm.zmin_alloc;
        }
        d_donor_views_ = allocDev<GPUDonorPatchView3D>(nP);
        CHECK_NESTED_CUDA(cudaMemcpy(d_donor_views_, hdviews.data(), nP * sizeof(GPUDonorPatchView3D), cudaMemcpyHostToDevice));

        // Coarse/Fine flux register descriptors, collar sync descriptors, and restriction entries
        std::vector<std::vector<GPUCoarseRegFaceDesc3D>> h_coarse_by_patch(nP);
        std::vector<GPUCollarSyncFaceDesc3D> h_all_collar_sync;

        for (size_t c_idx = 1; c_idx < nP; ++c_idx) {
            const auto& child = plan_.patches[c_idx];
            const auto& reg = host_flux_regs_[c_idx];
            auto& cgp = gpu_patches_[c_idx];
            const int Gc = child.ghost_margin, R = child.refinement_ratio;
            int c_ntx = (child.nx_tot + 7) / 8, c_nty = (child.ny_tot + 7) / 8, c_ntz = (child.nz_tot + 7) / 8;

            std::vector<GPUFineRegFaceDesc3D> h_fine;
            std::vector<GPUFineCommitDesc3D> h_commit;
            std::vector<GPUCollarSyncFaceDesc3D> h_rec_sync;

            for (int f = 0; f < 6; ++f) {
                const auto& sh = reg.sheets[f];
                int dir = f >> 1;
                double sign_out = (f == 0 || f == 2 || f == 4) ? -1.0 : +1.0;

                for (int fv = 0; fv < sh.nv_fine; ++fv) {
                    for (int fu = 0; fu < sh.nu_fine; ++fu) {
                        int fli, flj, flk;
                        fineBndCellHost(child, f, fu, fv, fli, flj, flk);
                        GPUFineRegFaceDesc3D fd{};
                        fd.d_fine_slot = cgp.d_reg_fine_step + (cgp.sheet_fine_offsets[f] + (size_t)fu + (size_t)fv * sh.nu_fine) * NC;
                        fd.qx = fli; fd.qy = flj; fd.qz = flk; fd.dir = dir;
                        fd.gx_L = fli - (f == 0 ? 1 : 0); fd.gy_L = flj - (f == 2 ? 1 : 0); fd.gz_L = flk - (f == 4 ? 1 : 0);
                        fd.gx_R = fli + (f == 1 ? 1 : 0); fd.gy_R = flj + (f == 3 ? 1 : 0); fd.gz_R = flk + (f == 5 ? 1 : 0);
                        h_fine.push_back(fd);
                    }
                }

                for (int cv = 0; cv < sh.nv_coarse; ++cv) {
                    for (int cu = 0; cu < sh.nu_coarse; ++cu) {
                        size_t s_i = (size_t)cu + (size_t)cv * sh.nu_coarse;
                        if (!sh.is_exposed[s_i]) continue;
                        int owner_p = sh.exterior_patch_idx[s_i];
                        if (owner_p < 0) continue;
                        const auto& ow_sm = plan_.patches[owner_p];
                        int pli = sh.exterior_local_i[s_i], plj = sh.exterior_local_j[s_i], plk = sh.exterior_local_k[s_i];
                        int flux_side = (f ^ 1);

                        GPUCoarseRegFaceDesc3D cd{};
                        cd.d_delta_F_slot  = cgp.d_reg_delta_F + (cgp.sheet_coarse_offsets[f] + s_i) * NC;
                        cd.d_recorded_slot = cgp.d_reg_recorded + (cgp.sheet_coarse_offsets[f] + s_i);
                        cd.qx = pli; cd.qy = plj; cd.qz = plk; cd.dir = dir;
                        cd.gx_L = pli - (flux_side == 0 ? 1 : 0); cd.gy_L = plj - (flux_side == 2 ? 1 : 0); cd.gz_L = plk - (flux_side == 4 ? 1 : 0);
                        cd.gx_R = pli + (flux_side == 1 ? 1 : 0); cd.gy_R = plj + (flux_side == 3 ? 1 : 0); cd.gz_R = plk + (flux_side == 5 ? 1 : 0);
                        cd.signed_area_scale = -sign_out * ow_sm.dx * ow_sm.dx;
                        h_coarse_by_patch[owner_p].push_back(cd);

                        GPUFineCommitDesc3D cm{};
                        cm.d_delta_F_slot    = cd.d_delta_F_slot;
                        cm.d_recorded_slot   = cd.d_recorded_slot;
                        cm.d_fine_sheet_base = cgp.d_reg_fine_step + cgp.sheet_fine_offsets[f] * NC;
                        cm.nu_fine = sh.nu_fine; cm.cu = cu; cm.cv = cv; cm.R = R;
                        cm.signed_fine_area  = sign_out * child.dx * child.dx;
                        h_commit.push_back(cm);

                        GPUCollarSyncFaceDesc3D cs{};
                        cs.d_parent_act = devActive(owner_p);
                        cs.d_parent_perm_cov = gpu_patches_[owner_p].d_perm_covered_tiles;
                        cs.d_child_act = devActive((int)c_idx);
                        cs.d_child_perm_cov = cgp.d_perm_covered_tiles;
                        cs.d_recorded_slot = cd.d_recorded_slot;
                        cs.pli = pli; cs.plj = plj; cs.plk = plk;
                        cs.p_ntx = (ow_sm.nx_tot + 7) / 8; cs.p_nty = (ow_sm.ny_tot + 7) / 8; cs.p_ntz = (ow_sm.nz_tot + 7) / 8;
                        cs.c_ntx = c_ntx; cs.c_nty = c_nty; cs.c_ntz = c_ntz;
                        cs.c_nx_int = child.nx_int; cs.c_ny_int = child.ny_int; cs.c_nz_int = child.nz_int;
                        cs.Gc = Gc; cs.R = R; cs.face_f = f; cs.cu = cu; cs.cv = cv;
                        h_rec_sync.push_back(cs);
                        h_all_collar_sync.push_back(cs);
                    }
                }
            }

            cgp.num_fine_reg_descs = (int)h_fine.size();
            if (!h_fine.empty()) {
                cgp.d_fine_reg_descs = allocDev<GPUFineRegFaceDesc3D>(h_fine.size());
                CHECK_NESTED_CUDA(cudaMemcpy(cgp.d_fine_reg_descs, h_fine.data(), h_fine.size() * sizeof(GPUFineRegFaceDesc3D), cudaMemcpyHostToDevice));
            }
            cgp.num_fine_commit_descs = (int)h_commit.size();
            if (!h_commit.empty()) {
                cgp.d_fine_commit_descs = allocDev<GPUFineCommitDesc3D>(h_commit.size());
                CHECK_NESTED_CUDA(cudaMemcpy(cgp.d_fine_commit_descs, h_commit.data(), h_commit.size() * sizeof(GPUFineCommitDesc3D), cudaMemcpyHostToDevice));
            }
            cgp.num_recorded_sync_descs = (int)h_rec_sync.size();
            if (!h_rec_sync.empty()) {
                cgp.d_recorded_sync_descs = allocDev<GPUCollarSyncFaceDesc3D>(h_rec_sync.size());
                CHECK_NESTED_CUDA(cudaMemcpy(cgp.d_recorded_sync_descs, h_rec_sync.data(), h_rec_sync.size() * sizeof(GPUCollarSyncFaceDesc3D), cudaMemcpyHostToDevice));
            }

            const auto& rlist = plan_.restrict_blocks_by_child[c_idx];
            cgp.num_restrict_entries = (int)rlist.size();
            if (!rlist.empty()) {
                std::vector<GPURestrictEntry3D> hre(rlist.size());
                for (size_t b = 0; b < rlist.size(); ++b) {
                    const auto& rb = rlist[b];
                    const auto& p_sm = plan_.patches[rb.coarse_patch_index];
                    hre[b].d_child_U = devU((int)c_idx);
                    hre[b].d_child_states = devStates((int)c_idx);
                    hre[b].d_child_geom = cgp.d_geom;
                    hre[b].d_child_act = devActive((int)c_idx);
                    hre[b].d_coarse_U = devU(rb.coarse_patch_index);
                    hre[b].d_coarse_states = devStates(rb.coarse_patch_index);
                    hre[b].d_coarse_geom = gpu_patches_[rb.coarse_patch_index].d_geom;
                    hre[b].d_coarse_act = devActive(rb.coarse_patch_index);
                    hre[b].d_coarse_dirty_tiles = gpu_patches_[rb.coarse_patch_index].d_dirty_tiles;
                    hre[b].c_i0 = rb.child_local_i0; hre[b].c_j0 = rb.child_local_j0; hre[b].c_k0 = rb.child_local_k0;
                    hre[b].c_ntx = c_ntx; hre[b].c_nty = c_nty; hre[b].R = R;
                    hre[b].p_li = rb.coarse_local_i; hre[b].p_lj = rb.coarse_local_j; hre[b].p_lk = rb.coarse_local_k;
                    hre[b].p_ntx = (p_sm.nx_tot + 7) / 8; hre[b].p_nty = (p_sm.ny_tot + 7) / 8;
                    hre[b].child_dx = child.dx; hre[b].child_zmin = child.zmin_alloc;
                    hre[b].coarse_dx = p_sm.dx; hre[b].coarse_zmin = p_sm.zmin_alloc;
                }
                cgp.d_restrict_entries = allocDev<GPURestrictEntry3D>(hre.size());
                CHECK_NESTED_CUDA(cudaMemcpy(cgp.d_restrict_entries, hre.data(), hre.size() * sizeof(GPURestrictEntry3D), cudaMemcpyHostToDevice));
            }
        }

        for (size_t p = 0; p < nP; ++p) {
            gpu_patches_[p].num_coarse_reg_descs = (int)h_coarse_by_patch[p].size();
            if (!h_coarse_by_patch[p].empty()) {
                gpu_patches_[p].d_coarse_reg_descs = allocDev<GPUCoarseRegFaceDesc3D>(h_coarse_by_patch[p].size());
                CHECK_NESTED_CUDA(cudaMemcpy(gpu_patches_[p].d_coarse_reg_descs, h_coarse_by_patch[p].data(),
                    h_coarse_by_patch[p].size() * sizeof(GPUCoarseRegFaceDesc3D), cudaMemcpyHostToDevice));
            }
        }

        num_all_collar_sync_descs_ = (int)h_all_collar_sync.size();
        if (!h_all_collar_sync.empty()) {
            d_all_collar_sync_descs_ = allocDev<GPUCollarSyncFaceDesc3D>(h_all_collar_sync.size());
            CHECK_NESTED_CUDA(cudaMemcpy(d_all_collar_sync_descs_, h_all_collar_sync.data(),
                h_all_collar_sync.size() * sizeof(GPUCollarSyncFaceDesc3D), cudaMemcpyHostToDevice));
        }

        auto make_sib_desc = [&](const SiblingCopyBox3D& sc) -> GPUSiblingCopyDesc3D {
            const auto& s_sm = plan_.patches[sc.src_patch_index];
            const auto& d_sm = plan_.patches[sc.dst_patch_index];
            GPUSiblingCopyDesc3D sd{};
            sd.src_states = devStates(sc.src_patch_index); sd.src_U = devU(sc.src_patch_index);
            sd.dst_states = devStates(sc.dst_patch_index); sd.dst_U = devU(sc.dst_patch_index);
            sd.src_act = devActive(sc.src_patch_index);    sd.dst_act = devActive(sc.dst_patch_index);
            sd.src_perm_cov = gpu_patches_[sc.src_patch_index].d_perm_covered_tiles;
            sd.dst_perm_cov = gpu_patches_[sc.dst_patch_index].d_perm_covered_tiles;
            sd.src_i0 = (int)sc.src_local_box.i0; sd.src_j0 = (int)sc.src_local_box.j0; sd.src_k0 = (int)sc.src_local_box.k0;
            sd.dst_i0 = (int)sc.dst_local_box.i0; sd.dst_j0 = (int)sc.dst_local_box.j0; sd.dst_k0 = (int)sc.dst_local_box.k0;
            sd.nx = (int)sc.src_local_box.nx(); sd.ny = (int)sc.src_local_box.ny(); sd.nz = (int)sc.src_local_box.nz();
            sd.s_ntx = (s_sm.nx_tot + 7) / 8; sd.s_nty = (s_sm.ny_tot + 7) / 8; sd.s_ntz = (s_sm.nz_tot + 7) / 8;
            sd.d_ntx = (d_sm.nx_tot + 7) / 8; sd.d_nty = (d_sm.ny_tot + 7) / 8; sd.d_ntz = (d_sm.nz_tot + 7) / 8;
            return sd;
        };

        std::vector<GPUSiblingCopyDesc3D> h_all_sibs;
        for (int lvl = 1; lvl <= plan_.max_level; ++lvl) {
            for (const auto& sc : plan_.sibling_copies_by_level[lvl]) h_all_sibs.push_back(make_sib_desc(sc));
        }
        num_all_sibling_descs_ = (int)h_all_sibs.size();
        if (!h_all_sibs.empty()) {
            d_all_sibling_descs_ = allocDev<GPUSiblingCopyDesc3D>(h_all_sibs.size());
            CHECK_NESTED_CUDA(cudaMemcpy(d_all_sibling_descs_, h_all_sibs.data(), h_all_sibs.size() * sizeof(GPUSiblingCopyDesc3D), cudaMemcpyHostToDevice));
        }

        // Per-group sibling descriptors & atomic-free CSR reflux targets
        const int in_di[6] = {+1, -1, 0, 0, 0, 0}, in_dj[6] = {0, 0, +1, -1, 0, 0}, in_dk[6] = {0, 0, 0, 0, +1, -1};
        for (auto& grp : subcycle_groups_) {
            grp.h_sib_descs.clear();
            for (const auto& sc : grp.sibling_copies) grp.h_sib_descs.push_back(make_sib_desc(sc));
            grp.num_sib_descs = (int)grp.h_sib_descs.size();
            if (!grp.h_sib_descs.empty()) {
                grp.d_sib_descs = allocDev<GPUSiblingCopyDesc3D>(grp.h_sib_descs.size());
                CHECK_NESTED_CUDA(cudaMemcpy(grp.d_sib_descs, grp.h_sib_descs.data(), grp.h_sib_descs.size() * sizeof(GPUSiblingCopyDesc3D), cudaMemcpyHostToDevice));
            }

            if (grp.all_direct_children.empty()) continue;
            struct RawContrib { const double* d_slot; int leaf_b; int leaf_e; int max_d; };
            std::map<std::tuple<int,int,int,int>, std::vector<RawContrib>> by_target;
            std::vector<GPURefluxLeafSlot3D> h_leaves;

            for (int c_idx : grp.all_direct_children) {
                const auto& child = plan_.patches[c_idx];
                const auto& reg = host_flux_regs_[c_idx];
                const auto& cgp = gpu_patches_[c_idx];
                const int R = child.refinement_ratio;
                const int max_d = std::min(8, std::max(R, 4));
                for (int f = 0; f < 6; ++f) {
                    const auto& sh = reg.sheets[f];
                    const int nu_c = std::max(1, sh.nu_coarse);
                    for (size_t s_i = 0; s_i < sh.is_exposed.size(); ++s_i) {
                        if (!sh.is_exposed[s_i]) continue;
                        int ow_p = sh.exterior_patch_idx[s_i];
                        if (ow_p < 0) continue;
                        int li = sh.exterior_local_i[s_i], lj = sh.exterior_local_j[s_i], lk = sh.exterior_local_k[s_i];
                        int lb = (int)h_leaves.size();
                        if constexpr (IsMultiMaterial) {
                            int cu = (int)(s_i % nu_c), cv = (int)(s_i / nu_c);
                            for (int dep = 0; dep < max_d; ++dep) {
                                for (int rv = 0; rv < R; ++rv) {
                                    for (int ru = 0; ru < R; ++ru) {
                                        int fli, flj, flk;
                                        fineBndCellHost(child, f, cu * R + ru, cv * R + rv, fli, flj, flk);
                                        collectLeafSlotsHost(c_idx, fli + dep * in_di[f], flj + dep * in_dj[f], flk + dep * in_dk[f], dep, h_leaves);
                                    }
                                }
                            }
                        }
                        int le = (int)h_leaves.size();
                        const double* d_slot = cgp.d_reg_delta_F + (cgp.sheet_coarse_offsets[f] + s_i) * NC;
                        by_target[{ow_p, li, lj, lk}].push_back({d_slot, lb, le, max_d});
                    }
                }
            }

            std::vector<GPURefluxTargetCell3D> h_targets;
            std::vector<GPURefluxContrib3D> h_contribs;
            for (const auto& kv : by_target) {
                int ow_p = std::get<0>(kv.first), li = std::get<1>(kv.first), lj = std::get<2>(kv.first), lk = std::get<3>(kv.first);
                const auto& ow_sm = plan_.patches[ow_p];
                int ntx = (ow_sm.nx_tot + 7) / 8, nty = (ow_sm.ny_tot + 7) / 8;
                GPURefluxTargetCell3D tgt{};
                tgt.d_owner_U = devU(ow_p);
                tgt.d_owner_geom = gpu_patches_[ow_p].d_geom;
                tgt.d_owner_snap_old = gpu_patches_[ow_p].d_snap_old;
                tgt.d_owner_dirty_tiles = gpu_patches_[ow_p].d_dirty_tiles;
                tgt.tile_idx = (li >> 3) + (lj >> 3) * ntx + (lk >> 3) * ntx * nty;
                tgt.cell_idx = (li & 7) + ((lj & 7) << 3) + ((lk & 7) << 6);
                tgt.collar_slot = host_collars_[ow_p].lookup(li, lj, lk);
                tgt.contrib_begin = (int)h_contribs.size();
                for (const auto& rc : kv.second) {
                    GPURefluxContrib3D cc{};
                    cc.d_delta_F_slot = rc.d_slot;
                    cc.leaf_begin = rc.leaf_b; cc.leaf_end = rc.leaf_e; cc.max_depth = rc.max_d;
                    h_contribs.push_back(cc);
                }
                tgt.contrib_end = (int)h_contribs.size();
                tgt.V_c = ow_sm.dx * ow_sm.dx * ow_sm.dx;
                h_targets.push_back(tgt);
            }
            grp.num_reflux_targets = (int)h_targets.size();
            grp.num_reflux_contribs = (int)h_contribs.size();
            grp.num_reflux_leaves = (int)h_leaves.size();
            if (!h_targets.empty()) {
                grp.d_reflux_targets = allocDev<GPURefluxTargetCell3D>(h_targets.size());
                CHECK_NESTED_CUDA(cudaMemcpy(grp.d_reflux_targets, h_targets.data(), h_targets.size() * sizeof(GPURefluxTargetCell3D), cudaMemcpyHostToDevice));
            }
            if (!h_contribs.empty()) {
                grp.d_reflux_contribs = allocDev<GPURefluxContrib3D>(h_contribs.size());
                CHECK_NESTED_CUDA(cudaMemcpy(grp.d_reflux_contribs, h_contribs.data(), h_contribs.size() * sizeof(GPURefluxContrib3D), cudaMemcpyHostToDevice));
            }
            if (!h_leaves.empty()) {
                grp.d_reflux_leaves = allocDev<GPURefluxLeafSlot3D>(h_leaves.size());
                CHECK_NESTED_CUDA(cudaMemcpy(grp.d_reflux_leaves, h_leaves.data(), h_leaves.size() * sizeof(GPURefluxLeafSlot3D), cudaMemcpyHostToDevice));
            }
        }

        d_step_args_ = allocDev<GPURootStepArgs3D>(1);
        d_max_rate_bits_ = allocDev<unsigned long long>(1);
        CHECK_NESTED_CUDA(cudaMemset(d_step_args_, 0, sizeof(GPURootStepArgs3D)));
        CHECK_NESTED_CUDA(cudaMemset(d_max_rate_bits_, 0, sizeof(unsigned long long)));
        graph_dirty_ = true;
    }

    int collarDilateRadius() const {
        return (sizeof(RealType) == 4 && spatial_order_ >= 2 && !strat_world_.enabled) ? 1 : 2;
    }

    void emitSynchronizeActiveCollarTilesGPU(cudaStream_t s) const {
        if (plan_.max_level == 0) return;
        const int max_passes = std::max(1, plan_.max_level);
        const int rad = collarDilateRadius();
        for (int it = 0; it < max_passes; ++it) {
            if (num_all_sibling_descs_ > 0) {
                launch_sync_sibling_active_tiles_3d(d_all_sibling_descs_, num_all_sibling_descs_, nullptr, s, rad);
            }
            if (num_all_collar_sync_descs_ > 0) {
                launch_sync_collar_active_tiles_3d(d_all_collar_sync_descs_, num_all_collar_sync_descs_, false, nullptr, s, rad);
            }
        }
    }

    void emitFillDomainHalosGPU(int p_idx, cudaStream_t s) const {
        if (p_idx <= 0) return;
        const auto& sm = plan_.patches[p_idx];
        const int G = sm.ghost_margin;
        int h_nx = std::min(sm.nx_tot, sm.nx_int + 2 * G);
        int h_ny = std::min(sm.ny_tot, sm.ny_int + 2 * G);
        int h_nz = std::min(sm.nz_tot, sm.nz_int + 2 * G);
        int64_t dom_nx = (int64_t)root_nx_ * sm.cumulative_ratio;
        int64_t dom_ny = (int64_t)root_ny_ * sm.cumulative_ratio;
        int64_t dom_nz = (int64_t)root_nz_ * sm.cumulative_ratio;
        launch_fill_domain_bc_halos_3d<RealType, IsMultiMaterial>(
            h_patch_params_[p_idx], devStates(p_idx), devU(p_idx),
            sm.global_box.i0 - G, sm.global_box.j0 - G, sm.global_box.k0 - G,
            h_nx, h_ny, h_nz, dom_nx, dom_ny, dom_nz, s);
    }

    void emitGroupStepGPU(int group_id, double dt_scale, double t_offset_scale, double parent_theta_end) const {
        const auto& grp = subcycle_groups_[group_id];
        const int lvl = grp.level;
        const int rad = collarDilateRadius();

        if (!grp.all_direct_children.empty()) {
            emitSynchronizeActiveCollarTilesGPU(stream_main_);
            for (int p_idx : grp.patches) {
                const auto& gp = gpu_patches_[p_idx];
                launch_snapshot_collar_3d<RealType, IsMultiMaterial>(
                    h_patch_params_[p_idx], devStates(p_idx), devU(p_idx),
                    gp.d_collar_coords, gp.num_collar_coords, gp.d_snap_old, stream_main_);
            }
            for (int c_idx : grp.all_direct_children) {
                const auto& cgp = gpu_patches_[c_idx];
                if (cgp.reg_delta_F_doubles > 0) CHECK_NESTED_CUDA(cudaMemsetAsync(cgp.d_reg_delta_F, 0, cgp.reg_delta_F_doubles * sizeof(double), stream_main_));
                if (cgp.reg_recorded_bytes > 0)  CHECK_NESTED_CUDA(cudaMemsetAsync(cgp.d_reg_recorded, 0, cgp.reg_recorded_bytes, stream_main_));
            }
        }

        // Fork-join across sibling streams when multiple sibling patches advance at this group
        if (grp.patches.size() == 1) {
            int p_idx = grp.patches[0];
            const auto& gp = gpu_patches_[p_idx];
            launch_advance_patch_substep_3d<RealType, IsMultiMaterial>(
                h_patch_params_[p_idx], devStates(p_idx), devU(p_idx),
                gp.d_states_pred, gp.d_states_int, gp.d_dW_dt, gp.d_geom, gp.d_tile_near_bnd,
                devActive(p_idx), gp.d_temp_active, gp.d_perm_covered_tiles, gp.d_covered_cells,
                d_step_args_, d_step_args_, dt_scale, t_offset_scale,
                gp.d_coarse_reg_descs, gp.num_coarse_reg_descs,
                gp.d_fine_reg_descs, gp.num_fine_reg_descs, stream_main_);
        } else {
            CHECK_NESTED_CUDA(cudaEventRecord(fork_events_[group_id], stream_main_));
            int n_used = std::min(4, (int)grp.patches.size());
            for (int b = 0; b < n_used; ++b) {
                CHECK_NESTED_CUDA(cudaStreamWaitEvent(sibling_streams_[b], fork_events_[group_id], 0));
            }
            for (size_t s_i = 0; s_i < grp.patches.size(); ++s_i) {
                int p_idx = grp.patches[s_i];
                cudaStream_t st = sibling_streams_[s_i % 4];
                const auto& gp = gpu_patches_[p_idx];
                launch_advance_patch_substep_3d<RealType, IsMultiMaterial>(
                    h_patch_params_[p_idx], devStates(p_idx), devU(p_idx),
                    gp.d_states_pred, gp.d_states_int, gp.d_dW_dt, gp.d_geom, gp.d_tile_near_bnd,
                    devActive(p_idx), gp.d_temp_active, gp.d_perm_covered_tiles, gp.d_covered_cells,
                    d_step_args_, d_step_args_, dt_scale, t_offset_scale,
                    gp.d_coarse_reg_descs, gp.num_coarse_reg_descs,
                    gp.d_fine_reg_descs, gp.num_fine_reg_descs, st);
            }
            for (int b = 0; b < n_used; ++b) {
                CHECK_NESTED_CUDA(cudaEventRecord(join_events_[b], sibling_streams_[b]));
                CHECK_NESTED_CUDA(cudaStreamWaitEvent(stream_main_, join_events_[b], 0));
            }
        }

        if (grp.all_direct_children.empty()) return;

        if (lvl >= 1) {
            for (int p_idx : grp.patches) {
                const auto& gp = gpu_patches_[p_idx];
                launch_prolongate_halos_3d<RealType, IsMultiMaterial>(
                    h_patch_params_[p_idx], devStates(p_idx), devU(p_idx), gp.d_geom,
                    d_donor_views_, gp.d_prolong_entries, gp.num_prolong_entries, parent_theta_end, stream_main_, devActive(p_idx));
            }
            for (const auto& sd : grp.h_sib_descs) launch_sibling_copy_one_3d<RealType, IsMultiMaterial>(sd, stream_main_);
            for (int p_idx : grp.patches) emitFillDomainHalosGPU(p_idx, stream_main_);
        }

        for (int p_idx : grp.patches) {
            const auto& gp = gpu_patches_[p_idx];
            launch_snapshot_collar_3d<RealType, IsMultiMaterial>(
                h_patch_params_[p_idx], devStates(p_idx), devU(p_idx),
                gp.d_collar_coords, gp.num_collar_coords, gp.d_snap_new, stream_main_);
        }

        for (int cgid : grp.child_group_ids) {
            const auto& cgrp = subcycle_groups_[cgid];
            const int R = cgrp.ratio;
            const double dt_c_scale = dt_scale / (double)R;

            for (int c_idx : cgrp.patches) {
                const auto& cgp = gpu_patches_[c_idx];
                launch_sync_collar_active_tiles_3d(cgp.d_recorded_sync_descs, cgp.num_recorded_sync_descs, true, nullptr, stream_main_, rad);
                CHECK_NESTED_CUDA(cudaMemcpyAsync(cgp.d_min_active, devActive(c_idx), h_patch_params_[c_idx].total_tiles, cudaMemcpyDeviceToDevice, stream_main_));
            }

            for (int m = 0; m < R; ++m) {
                double theta = (double)m / (double)R;
                double theta_next = (double)(m + 1) / (double)R;
                double child_t_off = t_offset_scale + m * dt_c_scale;

                for (int c_idx : cgrp.patches) {
                    const auto& cgp = gpu_patches_[c_idx];
                    launch_prolongate_halos_3d<RealType, IsMultiMaterial>(
                        h_patch_params_[c_idx], devStates(c_idx), devU(c_idx), cgp.d_geom,
                        d_donor_views_, cgp.d_prolong_entries, cgp.num_prolong_entries, theta, stream_main_, devActive(c_idx));
                }
                for (const auto& sd : cgrp.h_sib_descs) launch_sibling_copy_one_3d<RealType, IsMultiMaterial>(sd, stream_main_);
                for (int c_idx : cgrp.patches) {
                    const auto& cgp = gpu_patches_[c_idx];
                    emitFillDomainHalosGPU(c_idx, stream_main_);
                    launch_or_min_active_tiles_3d(devActive(c_idx), cgp.d_min_active, cgp.d_perm_covered_tiles, h_patch_params_[c_idx].total_tiles, false, stream_main_);
                    launch_sync_collar_active_tiles_3d(cgp.d_recorded_sync_descs, cgp.num_recorded_sync_descs, true, nullptr, stream_main_, rad);
                    launch_wake_halo_tiles_3d<RealType, IsMultiMaterial>(
                        h_patch_params_[c_idx], devStates(c_idx), devActive(c_idx), cgp.d_temp_active, cgp.d_perm_covered_tiles, stream_main_);
                }
                if (cgrp.num_sib_descs > 0) {
                    int sib_iters = std::max(1, (int)cgrp.patches.size() - 1);
                    for (int si = 0; si < sib_iters; ++si) {
                        launch_sync_sibling_active_tiles_3d(cgrp.d_sib_descs, cgrp.num_sib_descs, nullptr, stream_main_, rad);
                    }
                }
                for (int c_idx : cgrp.patches) {
                    const auto& cgp = gpu_patches_[c_idx];
                    launch_or_min_active_tiles_3d(devActive(c_idx), cgp.d_min_active, cgp.d_perm_covered_tiles, h_patch_params_[c_idx].total_tiles, true, stream_main_);
                }

                emitGroupStepGPU(cgid, dt_c_scale, child_t_off, theta_next);

                for (int c_idx : cgrp.patches) {
                    const auto& cgp = gpu_patches_[c_idx];
                    launch_commit_fine_register_substep_3d<IsMultiMaterial>(
                        cgp.d_fine_commit_descs, cgp.num_fine_commit_descs, d_step_args_, dt_c_scale, stream_main_);
                }
            }
        }

        for (size_t q = 0; q < patches_.size(); ++q) {
            if (plan_.patches[q].level >= lvl) {
                CHECK_NESTED_CUDA(cudaMemsetAsync(gpu_patches_[q].d_dirty_tiles, 0, h_patch_params_[q].total_tiles, stream_main_));
            }
        }

        if (grp.num_reflux_targets > 0) {
            launch_apply_group_reflux_3d<RealType, IsMultiMaterial>(
                grp.d_reflux_targets, grp.num_reflux_targets, grp.d_reflux_contribs, grp.d_reflux_leaves, stream_main_);
        }

        if constexpr (IsMultiMaterial) {
            for (int fl = plan_.max_level; fl >= lvl + 1; --fl) {
                for (int q : patches_by_level_[fl]) {
                    const auto& qgp = gpu_patches_[q];
                    launch_recover_dirty_tiles_3d<RealType, IsMultiMaterial>(
                        h_patch_params_[q], devStates(q), devU(q), qgp.d_geom, qgp.d_dirty_tiles,
                        devActive(q), qgp.d_temp_active, qgp.d_perm_covered_tiles, stream_main_);
                }
                if (fl >= lvl + 2) {
                    for (int q : patches_by_level_[fl]) {
                        launch_restrict_child_to_coarse_3d<RealType, IsMultiMaterial>(
                            h_patch_params_[0], gpu_patches_[q].d_restrict_entries, gpu_patches_[q].num_restrict_entries, stream_main_, true);
                    }
                }
            }
        }

        for (int c_idx : grp.all_direct_children) {
            launch_restrict_child_to_coarse_3d<RealType, IsMultiMaterial>(
                h_patch_params_[0], gpu_patches_[c_idx].d_restrict_entries, gpu_patches_[c_idx].num_restrict_entries, stream_main_, true);
        }
        for (int p_idx : grp.patches) {
            const auto& pgp = gpu_patches_[p_idx];
            launch_recover_dirty_tiles_3d<RealType, IsMultiMaterial>(
                h_patch_params_[p_idx], devStates(p_idx), devU(p_idx), pgp.d_geom, pgp.d_dirty_tiles,
                devActive(p_idx), pgp.d_temp_active, pgp.d_perm_covered_tiles, stream_main_);
        }
    }

    int buildSubcycleGroupRec(int lvl, int ratio, const std::vector<int>& grp_patches) {
        int gid = (int)subcycle_groups_.size();
        subcycle_groups_.push_back({});
        subcycle_groups_[gid].level = lvl;
        subcycle_groups_[gid].ratio = ratio;
        subcycle_groups_[gid].patches = grp_patches;

        std::vector<uint8_t> in_grp(plan_.patches.size(), 0);
        for (int p_idx : grp_patches) in_grp[p_idx] = 1;

        if (lvl >= 1 && lvl <= plan_.max_level) {
            for (const auto& sc : plan_.sibling_copies_by_level[lvl]) {
                if (in_grp[sc.dst_patch_index] && in_grp[sc.src_patch_index]) {
                    subcycle_groups_[gid].sibling_copies.push_back(sc);
                }
            }
        }
        if (lvl < plan_.max_level) {
            std::vector<int> all_ch, r2, r4;
            for (int c_idx : patches_by_level_[lvl + 1]) {
                const auto& child = plan_.patches[c_idx];
                if (!in_grp[child.parent_patch_index]) continue;
                all_ch.push_back(c_idx);
                if (child.refinement_ratio == 4) r4.push_back(c_idx);
                else r2.push_back(c_idx);
            }
            subcycle_groups_[gid].all_direct_children = std::move(all_ch);
            if (!r2.empty()) { int cg2 = buildSubcycleGroupRec(lvl + 1, 2, r2); subcycle_groups_[gid].child_group_ids.push_back(cg2); }
            if (!r4.empty()) { int cg4 = buildSubcycleGroupRec(lvl + 1, 4, r4); subcycle_groups_[gid].child_group_ids.push_back(cg4); }
        }
        return gid;
    }

    void applyPatchBoundaryConditions() {
        for (size_t p = 0; p < patches_.size(); ++p) {
            const auto& sm = plan_.patches[p];
            if (p == 0) {
                patches_[0]->setBoundaryConditions(root_bcs_[0], root_bcs_[1], root_bcs_[2], root_bcs_[3], root_bcs_[4], root_bcs_[5]);
            } else {
                patches_[p]->setBoundaryConditions(
                    sm.touches_domain_bc[0] ? root_bcs_[0] : BCType3D::TRANSMISSIVE,
                    sm.touches_domain_bc[1] ? root_bcs_[1] : BCType3D::TRANSMISSIVE,
                    sm.touches_domain_bc[2] ? root_bcs_[2] : BCType3D::TRANSMISSIVE,
                    sm.touches_domain_bc[3] ? root_bcs_[3] : BCType3D::TRANSMISSIVE,
                    sm.touches_domain_bc[4] ? root_bcs_[4] : BCType3D::TRANSMISSIVE,
                    sm.touches_domain_bc[5] ? root_bcs_[5] : BCType3D::TRANSMISSIVE);
            }
        }
        graph_dirty_ = true;
    }

    void refreshSolidFluxRegisterMasks() {
        for (size_t c_idx = 1; c_idx < patches_.size(); ++c_idx) {
            host_flux_regs_[c_idx].allocate(plan_.patches[c_idx], plan_);
            for (int f = 0; f < 6; ++f) {
                auto& sh = host_flux_regs_[c_idx].sheets[f];
                for (size_t s_i = 0; s_i < sh.is_exposed.size(); ++s_i) {
                    if (!sh.is_exposed[s_i]) continue;
                    int ow = sh.exterior_patch_idx[s_i];
                    if (ow < 0) { sh.is_exposed[s_i] = 0; continue; }
                    if (has_geom_patch_[ow] && !host_geom_by_patch_[ow].empty()) {
                        int ntx = (plan_.patches[ow].nx_tot + 7) / 8, nty = (plan_.patches[ow].ny_tot + 7) / 8;
                        int li = sh.exterior_local_i[s_i], lj = sh.exterior_local_j[s_i], lk = sh.exterior_local_k[s_i];
                        int t = (li >> 3) + (lj >> 3) * ntx + (lk >> 3) * ntx * nty;
                        int c = (li & 7) + ((lj & 7) << 3) + ((lk & 7) << 6);
                        if (host_geom_by_patch_[ow][t].cells[c].is_boundary) sh.is_exposed[s_i] = 0;
                    }
                }
            }
        }
    }

    void buildAndAllocateAll(int ghost_margin) {
        freeNestedDeviceBuffers();
        patches_.clear();
        plan_ = buildAndValidateHierarchy3D(
            root_nx_, root_ny_, root_nz_, root_dx_, root_xmin_, root_ymin_, root_zmin_, specs_, ghost_margin);
        if (!plan_.valid) {
            throw std::runtime_error("Invalid Nested 3D Submesh Hierarchy: " + plan_.error_message);
        }

        const MemoryEstimate mem_est = estimateNestedCFD3DMemory(
            plan_, true, std::is_same<RealType, double>::value, IsMultiMaterial);
        validateNestedMemoryBudget(mem_est.ram_bytes, mem_est.vram_bytes, true, "NestedCFDSolver3DCUDA");

        const size_t nP = plan_.patches.size();
        patches_.resize(nP);
        patches_by_level_.assign((size_t)(plan_.max_level + 1), {});
        per_level_compute_ms_.assign((size_t)(plan_.max_level + 1), 0.0);
        host_covered_cells_.resize(nP);
        host_perm_covered_tiles_.resize(nP);
        host_geom_by_patch_.assign(nP, {});
        host_near_bnd_by_patch_.assign(nP, {});
        has_geom_patch_.assign(nP, 0);
        host_flux_regs_.assign(nP, FluxRegister3D<IsMultiMaterial>{});
        host_collars_.assign(nP, HostCollarLayout{});

        for (size_t p = 0; p < nP; ++p) {
            const auto& sm = plan_.patches[p];
            if (p == 0) {
                patches_[0] = std::make_unique<PatchCuda>(root_nx_, root_ny_, root_nz_, root_dx_, root_xmin_, root_ymin_, root_zmin_);
            } else {
                patches_[p] = std::make_unique<PatchCuda>(sm.nx_tot, sm.ny_tot, sm.nz_tot, sm.dx, sm.xmin_alloc, sm.ymin_alloc, sm.zmin_alloc);
            }
            patches_[p]->setSpaceTimeScheme(scheme_);
            patches_[p]->setSpatialOrder(spatial_order_);
            patches_by_level_[sm.level].push_back((int)p);
        }

        applyPatchBoundaryConditions();
        if (plan_.max_level == 0) return;

        for (size_t p = 0; p < nP; ++p) {
            const auto& sm = plan_.patches[p];
            int ntx = (sm.nx_tot + 7) / 8, nty = (sm.ny_tot + 7) / 8, ntz = (sm.nz_tot + 7) / 8;
            int tt = ntx * nty * ntz;
            std::vector<uint8_t> cov((size_t)tt * 512, 0);
            std::vector<uint8_t> perm((size_t)tt, 0);
            if (sm.level < plan_.max_level) {
                const int G = sm.ghost_margin;
                for (int c_id : patches_by_level_[sm.level + 1]) {
                    const auto& child = plan_.patches[c_id];
                    if (plan_.patches[child.parent_patch_index].cumulative_ratio != sm.cumulative_ratio) continue;
                    IndexBox3D ov = sm.global_box.intersect(child.parent_global_box);
                    if (ov.empty()) continue;
                    for (int64_t pk = ov.k0; pk < ov.k1; ++pk) {
                        int lk = (int)(pk - sm.global_box.k0) + G;
                        for (int64_t pj = ov.j0; pj < ov.j1; ++pj) {
                            int lj = (int)(pj - sm.global_box.j0) + G;
                            for (int64_t pi = ov.i0; pi < ov.i1; ++pi) {
                                int li = (int)(pi - sm.global_box.i0) + G;
                                int t = (li >> 3) + (lj >> 3) * ntx + (lk >> 3) * ntx * nty;
                                int c = (li & 7) + ((lj & 7) << 3) + ((lk & 7) << 6);
                                cov[(size_t)t * 512 + c] = 1;
                            }
                        }
                    }
                }
                for (int tz = 0; tz < ntz; ++tz) {
                    for (int ty = 0; ty < nty; ++ty) {
                        for (int tx = 0; tx < ntx; ++tx) {
                            int t_idx = tx + ty * ntx + tz * ntx * nty;
                            bool deep = true;
                            for (int lk = tz * 8 - 4; lk < tz * 8 + 12 && deep; ++lk) {
                                if (lk < G || lk >= G + sm.nz_int) { deep = false; break; }
                                for (int lj = ty * 8 - 4; lj < ty * 8 + 12 && deep; ++lj) {
                                    if (lj < G || lj >= G + sm.ny_int) { deep = false; break; }
                                    for (int li = tx * 8 - 4; li < tx * 8 + 12 && deep; ++li) {
                                        if (li < G || li >= G + sm.nx_int) { deep = false; break; }
                                        int nt = (li >> 3) + (lj >> 3) * ntx + (lk >> 3) * ntx * nty;
                                        int nc = (li & 7) + ((lj & 7) << 3) + ((lk & 7) << 6);
                                        if (!cov[(size_t)nt * 512 + nc]) { deep = false; break; }
                                    }
                                }
                            }
                            perm[t_idx] = deep ? 1 : 0;
                        }
                    }
                }
            }
            host_covered_cells_[p] = std::move(cov);
            host_perm_covered_tiles_[p] = std::move(perm);
        }

        for (size_t c_idx = 1; c_idx < nP; ++c_idx) {
            host_flux_regs_[c_idx].allocate(plan_.patches[c_idx], plan_);
        }

        for (size_t p = 0; p < nP; ++p) {
            const auto& sm = plan_.patches[p];
            auto& hc = host_collars_[p];
            hc.nx_tot = sm.nx_tot; hc.ny_tot = sm.ny_tot; hc.nz_tot = sm.nz_tot;
            hc.flat_to_slot.assign((size_t)sm.nx_tot * sm.ny_tot * sm.nz_tot, -1);
            auto mark = [&](int li, int lj, int lk) {
                if (li < 0 || li >= sm.nx_tot || lj < 0 || lj >= sm.ny_tot || lk < 0 || lk >= sm.nz_tot) return;
                size_t fl = (size_t)li + (size_t)sm.nx_tot * ((size_t)lj + (size_t)sm.ny_tot * (size_t)lk);
                if (hc.flat_to_slot[fl] < 0) {
                    hc.flat_to_slot[fl] = (int32_t)hc.coords.size();
                    hc.coords.push_back(GPUCollarCoord3D{li, lj, lk, 0});
                }
            };
            for (size_t c_idx = 1; c_idx < nP; ++c_idx) {
                for (const auto& pe : plan_.prolong_lists[c_idx]) {
                    if (pe.donor_patch_index != (int)p) continue;
                    for (int dk = -1; dk <= 1; ++dk)
                        for (int dj = -1; dj <= 1; ++dj)
                            for (int di = -1; di <= 1; ++di)
                                mark(pe.donor_local_i + di, pe.donor_local_j + dj, pe.donor_local_k + dk);
                }
                for (int f = 0; f < 6; ++f) {
                    const auto& sh = host_flux_regs_[c_idx].sheets[f];
                    for (size_t s_i = 0; s_i < sh.is_exposed.size(); ++s_i) {
                        if (sh.is_exposed[s_i] && sh.exterior_patch_idx[s_i] == (int)p) {
                            mark(sh.exterior_local_i[s_i], sh.exterior_local_j[s_i], sh.exterior_local_k[s_i]);
                        }
                    }
                }
            }
        }

        subcycle_groups_.clear();
        buildSubcycleGroupRec(0, 1, {0});

        if (!stream_main_) CHECK_NESTED_CUDA(cudaStreamCreateWithFlags(&stream_main_, cudaStreamNonBlocking));
        for (int b = 0; b < 4; ++b) {
            if (!sibling_streams_[b]) CHECK_NESTED_CUDA(cudaStreamCreateWithFlags(&sibling_streams_[b], cudaStreamNonBlocking));
            if (!join_events_[b]) CHECK_NESTED_CUDA(cudaEventCreateWithFlags(&join_events_[b], cudaEventDisableTiming));
        }
        while (fork_events_.size() < subcycle_groups_.size()) {
            cudaEvent_t ev = nullptr;
            CHECK_NESTED_CUDA(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming));
            fork_events_.push_back(ev);
        }
        if (!h_pinned_step_args_) CHECK_NESTED_CUDA(cudaHostAlloc(reinterpret_cast<void**>(&h_pinned_step_args_), sizeof(GPURootStepArgs3D), cudaHostAllocDefault));
        if (!h_pinned_max_rate_bits_) CHECK_NESTED_CUDA(cudaHostAlloc(reinterpret_cast<void**>(&h_pinned_max_rate_bits_), sizeof(unsigned long long), cudaHostAllocDefault));

        refreshPatchParamsHost();
        allocateNestedDeviceBuffers();
    }

    void syncExternalPatchCommitGPU() const {
        if (!external_patch_mutation_pending_ || plan_.max_level == 0 || is_paused_) return;
        external_patch_mutation_pending_ = false;
        refreshPatchParamsHost();
        for (size_t p = 0; p < patches_.size(); ++p) {
            const auto& gp = gpu_patches_[p];
            launch_sync_cons_from_prim_3d<RealType, IsMultiMaterial>(h_patch_params_[p], devStates((int)p), devU((int)p), stream_main_);
            launch_check_and_dilate_active_tiles_3d<RealType, IsMultiMaterial>(
                h_patch_params_[p], devStates((int)p), devActive((int)p), gp.d_temp_active, gp.d_perm_covered_tiles, stream_main_);
        }
        emitSynchronizeActiveCollarTilesGPU(stream_main_);
        CHECK_NESTED_CUDA(cudaStreamSynchronize(stream_main_));
        destroyGraph();
    }

    void finalizeCompositeInitializationGPU(bool restrict_fine_to_coarse) {
        if (plan_.max_level == 0 || is_paused_) return;
        external_patch_mutation_pending_ = false;
        refreshPatchParamsHost();

        for (size_t p = 0; p < patches_.size(); ++p) {
            launch_sync_cons_from_prim_3d<RealType, IsMultiMaterial>(h_patch_params_[p], devStates((int)p), devU((int)p), stream_main_);
        }

        if (restrict_fine_to_coarse) {
            for (int lvl = plan_.max_level; lvl >= 1; --lvl) {
                for (size_t p = 0; p < patches_.size(); ++p) {
                    CHECK_NESTED_CUDA(cudaMemsetAsync(gpu_patches_[p].d_dirty_tiles, 0, h_patch_params_[p].total_tiles, stream_main_));
                }
                for (int c_idx : patches_by_level_[lvl]) {
                    launch_restrict_child_to_coarse_3d<RealType, IsMultiMaterial>(
                        h_patch_params_[0], gpu_patches_[c_idx].d_restrict_entries, gpu_patches_[c_idx].num_restrict_entries, stream_main_);
                }
                for (int p_idx : patches_by_level_[lvl - 1]) {
                    const auto& pgp = gpu_patches_[p_idx];
                    launch_recover_dirty_tiles_3d<RealType, IsMultiMaterial>(
                        h_patch_params_[p_idx], devStates(p_idx), devU(p_idx), pgp.d_geom, pgp.d_dirty_tiles,
                        devActive(p_idx), pgp.d_temp_active, pgp.d_perm_covered_tiles, stream_main_);
                }
            }
        }

        for (int lvl = 1; lvl <= plan_.max_level; ++lvl) {
            for (int p_idx : patches_by_level_[lvl - 1]) {
                const auto& gp = gpu_patches_[p_idx];
                launch_snapshot_collar_3d<RealType, IsMultiMaterial>(
                    h_patch_params_[p_idx], devStates(p_idx), devU(p_idx), gp.d_collar_coords, gp.num_collar_coords, gp.d_snap_old, stream_main_);
                launch_snapshot_collar_3d<RealType, IsMultiMaterial>(
                    h_patch_params_[p_idx], devStates(p_idx), devU(p_idx), gp.d_collar_coords, gp.num_collar_coords, gp.d_snap_new, stream_main_);
            }
            for (int c_idx : patches_by_level_[lvl]) {
                const auto& cgp = gpu_patches_[c_idx];
                launch_prolongate_halos_3d<RealType, IsMultiMaterial>(
                    h_patch_params_[c_idx], devStates(c_idx), devU(c_idx), cgp.d_geom,
                    d_donor_views_, cgp.d_prolong_entries, cgp.num_prolong_entries, 0.0, stream_main_);
            }
            for (const auto& sc : plan_.sibling_copies_by_level[lvl]) {
                const auto& s_sm = plan_.patches[sc.src_patch_index];
                const auto& d_sm = plan_.patches[sc.dst_patch_index];
                GPUSiblingCopyDesc3D sd{};
                sd.src_states = devStates(sc.src_patch_index); sd.src_U = devU(sc.src_patch_index);
                sd.dst_states = devStates(sc.dst_patch_index); sd.dst_U = devU(sc.dst_patch_index);
                sd.src_i0 = (int)sc.src_local_box.i0; sd.src_j0 = (int)sc.src_local_box.j0; sd.src_k0 = (int)sc.src_local_box.k0;
                sd.dst_i0 = (int)sc.dst_local_box.i0; sd.dst_j0 = (int)sc.dst_local_box.j0; sd.dst_k0 = (int)sc.dst_local_box.k0;
                sd.nx = (int)sc.src_local_box.nx(); sd.ny = (int)sc.src_local_box.ny(); sd.nz = (int)sc.src_local_box.nz();
                sd.s_ntx = (s_sm.nx_tot + 7) / 8; sd.s_nty = (s_sm.ny_tot + 7) / 8; sd.s_ntz = (s_sm.nz_tot + 7) / 8;
                sd.d_ntx = (d_sm.nx_tot + 7) / 8; sd.d_nty = (d_sm.ny_tot + 7) / 8; sd.d_ntz = (d_sm.nz_tot + 7) / 8;
                launch_sibling_copy_one_3d<RealType, IsMultiMaterial>(sd, stream_main_);
            }
            for (int c_idx : patches_by_level_[lvl]) {
                emitFillDomainHalosGPU(c_idx, stream_main_);
            }
        }

        for (size_t p = 0; p < patches_.size(); ++p) {
            const auto& gp = gpu_patches_[p];
            launch_check_and_dilate_active_tiles_3d<RealType, IsMultiMaterial>(
                h_patch_params_[p], devStates((int)p), devActive((int)p), gp.d_temp_active, gp.d_perm_covered_tiles, stream_main_);
        }
        emitSynchronizeActiveCollarTilesGPU(stream_main_);
        CHECK_NESTED_CUDA(cudaStreamSynchronize(stream_main_));
        destroyGraph();
    }

public:
    NestedCFDSolver3DCuda(
        int root_nx, int root_ny, int root_nz,
        double root_dx,
        double root_xmin, double root_ymin, double root_zmin,
        const std::vector<SubMeshSpec3D>& submesh_specs,
        SpaceTimeScheme3D scheme = SpaceTimeScheme3D::ADER_2
    )
        : root_nx_(root_nx), root_ny_(root_ny), root_nz_(root_nz),
          root_dx_(root_dx), root_xmin_(root_xmin), root_ymin_(root_ymin), root_zmin_(root_zmin),
          specs_(submesh_specs), scheme_(scheme),
          spatial_order_(scheme == SpaceTimeScheme3D::ADER_3 ? 3 : 2)
    {
        int dev_count = 0;
        cudaError_t ce = cudaGetDeviceCount(&dev_count);
        if (ce != cudaSuccess || dev_count <= 0) {
            throw std::runtime_error("[NestedCFDSolver3DCuda] No CUDA-capable GPU device available.");
        }
        const int gm = (scheme == SpaceTimeScheme3D::ADER_3) ? 4 : 3;
        buildAndAllocateAll(gm);
    }

    ~NestedCFDSolver3DCuda() override {
        freeNestedDeviceBuffers();
        for (auto ev : fork_events_) if (ev) cudaEventDestroy(ev);
        for (auto ev : join_events_) if (ev) cudaEventDestroy(ev);
        for (auto st : sibling_streams_) if (st) cudaStreamDestroy(st);
        if (stream_main_) cudaStreamDestroy(stream_main_);
        if (h_pinned_step_args_) cudaFreeHost(h_pinned_step_args_);
        if (h_pinned_max_rate_bits_) cudaFreeHost(h_pinned_max_rate_bits_);
    }

    const NestedHierarchyPlan3D& getHierarchyPlan() const override { return plan_; }
    int getPatchCount() const override { return (int)patches_.size(); }
    const CFDSolver3D& getPatchSolver(int patch_index) const override {
        syncExternalPatchCommitGPU();
        return *patches_.at((size_t)patch_index);
    }
    CFDSolver3D& getPatchSolverMutable(int patch_index) override {
        if (plan_.max_level > 0) {
            external_patch_mutation_pending_ = true;
            max_rate_cached_valid_ = false;
        }
        return *patches_.at((size_t)patch_index);
    }

    int resolveDeepestPatchAtPoint(double x, double y, double z) const override {
        for (int p = (int)plan_.patches.size() - 1; p >= 1; --p) {
            const auto& sm = plan_.patches[p];
            bool in_x = (x >= sm.xmin_int) && (x < sm.xmax_int || (sm.touches_domain_bc[1] && x <= sm.xmax_int));
            bool in_y = (y >= sm.ymin_int) && (y < sm.ymax_int || (sm.touches_domain_bc[3] && y <= sm.ymax_int));
            bool in_z = (z >= sm.zmin_int) && (z < sm.zmax_int || (sm.touches_domain_bc[5] && z <= sm.zmax_int));
            if (in_x && in_y && in_z) return p;
        }
        return 0;
    }

    CellState3D<true> sampleCompositePointState(double x, double y, double z) const override {
        syncExternalPatchCommitGPU();
        if (is_paused_) const_cast<NestedCFDSolver3DCuda*>(this)->resume();
        const int p_idx = resolveDeepestPatchAtPoint(x, y, z);
        const auto& sm = plan_.patches[p_idx];
        const int G = sm.ghost_margin;
        const int ntx = (sm.nx_tot + 7) / 8, nty = (sm.ny_tot + 7) / 8;

        int li = std::clamp((int)std::floor((x - sm.xmin_int) / sm.dx) + G, G, G + sm.nx_int - 1);
        int lj = std::clamp((int)std::floor((y - sm.ymin_int) / sm.dx) + G, G, G + sm.ny_int - 1);
        int lk = std::clamp((int)std::floor((z - sm.zmin_int) / sm.dx) + G, G, G + sm.nz_int - 1);

        int t_idx = (li >> 3) + (lj >> 3) * ntx + (lk >> 3) * ntx * nty;
        int c_idx = (li & 7) + ((lj & 7) << 3) + ((lk & 7) << 6);

        std::map<int, PrimitiveTile3D<RealType, IsMultiMaterial>> tile_cache;
        auto get_prim_tile = [&](int qt) -> const PrimitiveTile3D<RealType, IsMultiMaterial>& {
            auto it = tile_cache.find(qt);
            if (it != tile_cache.end()) return it->second;
            auto& dst = tile_cache[qt];
            CHECK_NESTED_CUDA(cudaMemcpy(&dst, devStates(p_idx) + qt, sizeof(PrimitiveTile3D<RealType, IsMultiMaterial>), cudaMemcpyDeviceToHost));
            return dst;
        };

        const auto& sp = get_prim_tile(t_idx);
        ConservativeTile3D<RealType, IsMultiMaterial> up{};
        CHECK_NESTED_CUDA(cudaMemcpy(&up, devU(p_idx) + t_idx, sizeof(ConservativeTile3D<RealType, IsMultiMaterial>), cudaMemcpyDeviceToHost));

        CellState3D<true> out{};
        out.rho = (double)sp.rho[c_idx];
        out.ux  = (double)sp.ux[c_idx];
        out.uy  = (double)sp.uy[c_idx];
        out.uz  = (double)sp.uz[c_idx];
        out.p   = (double)sp.p[c_idx];
        out.E   = (double)up.E[c_idx];
        out.peak_overpressure = (double)sp.peak_overpressure[c_idx];
        out.peak_impulse      = (double)sp.peak_impulse[c_idx];
        if constexpr (IsMultiMaterial) {
            out.alpha1 = (double)sp.alpha1[c_idx]; out.alpha2 = (double)sp.alpha2[c_idx];
            out.arho1  = (double)sp.arho1[c_idx];  out.arho2  = (double)sp.arho2[c_idx];
        }

        const double xc = sm.xmin_alloc + (li + 0.5) * sm.dx;
        const double yc = sm.ymin_alloc + (lj + 0.5) * sm.dx;
        const double zc = sm.zmin_alloc + (lk + 0.5) * sm.dx;
        const double rx = std::clamp((x - xc) / sm.dx, -0.5, 0.5);
        const double ry = std::clamp((y - yc) / sm.dx, -0.5, 0.5);
        const double rz = std::clamp((z - zc) / sm.dx, -0.5, 0.5);

        const bool has_g = (p_idx < (int)has_geom_patch_.size() && has_geom_patch_[p_idx] && !host_geom_by_patch_[p_idx].empty());
        if ((std::abs(rx) <= 1.0e-12 && std::abs(ry) <= 1.0e-12 && std::abs(rz) <= 1.0e-12) ||
            (has_g && host_geom_by_patch_[p_idx][t_idx].cells[c_idx].is_boundary)) {
            return out;
        }

        auto is_valid_fluid = [&](int qi, int qj, int qk) -> bool {
            if (qi < 0 || qi >= sm.nx_tot || qj < 0 || qj >= sm.ny_tot || qk < 0 || qk >= sm.nz_tot) return false;
            if (has_g) {
                int qt = (qi >> 3) + (qj >> 3) * ntx + (qk >> 3) * ntx * nty;
                int qc = (qi & 7) + ((qj & 7) << 3) + ((qk & 7) << 6);
                if (host_geom_by_patch_[p_idx][qt].cells[qc].is_boundary) return false;
            }
            return true;
        };
        auto mc_slope = [](bool ok, double vM, double vC, double vP) -> double {
            if (!ok) return 0.0;
            double dL = vC - vM, dR = vP - vC;
            if (dL * dR <= 0.0) return 0.0;
            double m = std::min({2.0 * std::abs(dL), 2.0 * std::abs(dR), std::abs(0.5 * (dL + dR))});
            return (dL > 0.0) ? m : -m;
        };
        auto fetch_prim = [&](int qi, int qj, int qk) {
            int qt = (qi >> 3) + (qj >> 3) * ntx + (qk >> 3) * ntx * nty;
            int qc = (qi & 7) + ((qj & 7) << 3) + ((qk & 7) << 6);
            const auto& st = get_prim_tile(qt);
            CellState3D<true> s{};
            s.rho = (double)st.rho[qc]; s.ux = (double)st.ux[qc]; s.uy = (double)st.uy[qc]; s.uz = (double)st.uz[qc]; s.p = (double)st.p[qc];
            if constexpr (IsMultiMaterial) {
                s.alpha1 = (double)st.alpha1[qc]; s.alpha2 = (double)st.alpha2[qc];
                s.arho1  = (double)st.arho1[qc];  s.arho2  = (double)st.arho2[qc];
            }
            return s;
        };

        bool ok_x = (std::abs(rx) > 1.0e-12) && is_valid_fluid(li - 1, lj, lk) && is_valid_fluid(li + 1, lj, lk);
        bool ok_y = (std::abs(ry) > 1.0e-12) && is_valid_fluid(li, lj - 1, lk) && is_valid_fluid(li, lj + 1, lk);
        bool ok_z = (std::abs(rz) > 1.0e-12) && is_valid_fluid(li, lj, lk - 1) && is_valid_fluid(li, lj, lk + 1);
        const auto sXM = ok_x ? fetch_prim(li - 1, lj, lk) : out, sXP = ok_x ? fetch_prim(li + 1, lj, lk) : out;
        const auto sYM = ok_y ? fetch_prim(li, lj - 1, lk) : out, sYP = ok_y ? fetch_prim(li, lj + 1, lk) : out;
        const auto sZM = ok_z ? fetch_prim(li, lj, lk - 1) : out, sZP = ok_z ? fetch_prim(li, lj, lk + 1) : out;

        refreshPatchParamsHost();
        const auto& P = h_patch_params_[p_idx];
        const double p_floor = P.is_water ? P.tait.p_cav : 1.0e-7;
        bool used_hydro = false;
        if (P.strat.enabled) {
            double r0C, p0C, r0M, p0M, r0P, p0P, r0Q, p0Q;
            int zIdC, zIdM, zIdP, zIdQ;
            evalDomainHydrostaticRefGPU(P, zc, r0C, p0C, zIdC);
            evalDomainHydrostaticRefGPU(P, zc - sm.dx, r0M, p0M, zIdM);
            evalDomainHydrostaticRefGPU(P, zc + sm.dx, r0P, p0P, zIdP);
            evalDomainHydrostaticRefGPU(P, z, r0Q, p0Q, zIdQ);
            if (zIdQ == zIdC && (out.alpha1 + out.alpha2) < 1.0e-4) {
                bool same_z = ok_z && (zIdM == zIdC) && (zIdP == zIdC);
                double drC = out.rho - r0C, dpC = out.p - p0C;
                double dr_q = drC + rx * mc_slope(ok_x, sXM.rho - r0C, drC, sXP.rho - r0C)
                                  + ry * mc_slope(ok_y, sYM.rho - r0C, drC, sYP.rho - r0C)
                                  + rz * mc_slope(same_z, sZM.rho - r0M, drC, sZP.rho - r0P);
                double dp_q = dpC + rx * mc_slope(ok_x, sXM.p - p0C, dpC, sXP.p - p0C)
                                  + ry * mc_slope(ok_y, sYM.p - p0C, dpC, sYP.p - p0C)
                                  + rz * mc_slope(same_z, sZM.p - p0M, dpC, sZP.p - p0P);
                double pfl_z = (zIdQ == 0) ? 1.0e-7 : (zIdQ == 1 ? P.tait.p_cav : ((P.strat.soil_p_cav != 0.0) ? P.strat.soil_p_cav : -1.0e5));
                out.rho = std::max(1.0e-7, r0Q + dr_q);
                out.p   = std::max(pfl_z, p0Q + dp_q);
                used_hydro = true;
            }
        }
        if (!used_hydro) {
            out.rho = std::max(1.0e-7, out.rho + rx * mc_slope(ok_x, sXM.rho, out.rho, sXP.rho) + ry * mc_slope(ok_y, sYM.rho, out.rho, sYP.rho) + rz * mc_slope(ok_z, sZM.rho, out.rho, sZP.rho));
            out.p   = std::max(p_floor, out.p + rx * mc_slope(ok_x, sXM.p, out.p, sXP.p) + ry * mc_slope(ok_y, sYM.p, out.p, sYP.p) + rz * mc_slope(ok_z, sZM.p, out.p, sZP.p));
        }
        out.ux += rx * mc_slope(ok_x, sXM.ux, out.ux, sXP.ux) + ry * mc_slope(ok_y, sYM.ux, out.ux, sYP.ux) + rz * mc_slope(ok_z, sZM.ux, out.ux, sZP.ux);
        out.uy += rx * mc_slope(ok_x, sXM.uy, out.uy, sXP.uy) + ry * mc_slope(ok_y, sYM.uy, out.uy, sYP.uy) + rz * mc_slope(ok_z, sZM.uy, out.uy, sZP.uy);
        out.uz += rx * mc_slope(ok_x, sXM.uz, out.uz, sXP.uz) + ry * mc_slope(ok_y, sYM.uz, out.uz, sYP.uz) + rz * mc_slope(ok_z, sZM.uz, out.uz, sZP.uz);
        if constexpr (IsMultiMaterial) {
            out.alpha1 = std::clamp(out.alpha1 + rx * mc_slope(ok_x, sXM.alpha1, out.alpha1, sXP.alpha1) + ry * mc_slope(ok_y, sYM.alpha1, out.alpha1, sYP.alpha1) + rz * mc_slope(ok_z, sZM.alpha1, out.alpha1, sZP.alpha1), 0.0, 1.0);
            out.alpha2 = std::clamp(out.alpha2 + rx * mc_slope(ok_x, sXM.alpha2, out.alpha2, sXP.alpha2) + ry * mc_slope(ok_y, sYM.alpha2, out.alpha2, sYP.alpha2) + rz * mc_slope(ok_z, sZM.alpha2, out.alpha2, sZP.alpha2), 0.0, 1.0 - out.alpha1);
            out.arho1  = std::clamp(out.arho1  + rx * mc_slope(ok_x, sXM.arho1,  out.arho1,  sXP.arho1)  + ry * mc_slope(ok_y, sYM.arho1,  out.arho1,  sYP.arho1)  + rz * mc_slope(ok_z, sZM.arho1,  out.arho1,  sZP.arho1),  0.0, out.rho);
            out.arho2  = std::clamp(out.arho2  + rx * mc_slope(ok_x, sXM.arho2,  out.arho2,  sXP.arho2)  + ry * mc_slope(ok_y, sYM.arho2,  out.arho2,  sYP.arho2)  + rz * mc_slope(ok_z, sZM.arho2,  out.arho2,  sZP.arho2),  0.0, out.rho - out.arho1);
        }
        return out;
    }

    HierarchyRuntimeStats3D getHierarchyStats() const override {
        HierarchyRuntimeStats3D st{};
        st.num_patches = (int)plan_.patches.size();
        st.max_level = plan_.max_level;
        uint64_t alloc_c = 0ULL, leaf_c = 0ULL, max_r = 1ULL;
        for (const auto& p : plan_.patches) {
            alloc_c += (uint64_t)p.nx_tot * (uint64_t)p.ny_tot * (uint64_t)p.nz_tot;
            leaf_c  += p.global_box.volume();
            if (p.parent_patch_index >= 0) {
                uint64_t cov_p = p.parent_global_box.volume();
                if (leaf_c >= cov_p) leaf_c -= cov_p;
            }
            max_r = std::max(max_r, p.cumulative_ratio);
        }
        uint64_t eq_c = (uint64_t)root_nx_ * root_ny_ * root_nz_ * max_r * max_r * max_r;
        st.total_allocated_cells = alloc_c;
        st.total_uncovered_leaf_cells = leaf_c;
        st.equivalent_uniform_cells = eq_c;
        st.memory_compression_ratio = alloc_c > 0 ? ((double)eq_c / (double)alloc_c) : 1.0;
        st.per_level_compute_ms = per_level_compute_ms_;
        return st;
    }

    bool hasLoadedGeometryForAllPatches() const override {
        if (patches_.empty()) return false;
        for (uint8_t hg : has_geom_patch_) if (!hg) return false;
        return true;
    }
    void setRequireGeometryGuard(bool req) override { require_geometry_guard_ = req; }

    void setInitialCondition(const Charge3DParams& charge, const MultiMat::MaterialSet& materials, double ambient_rho, double ambient_p) override {
        charge_radius = charge.radius;
        strat_world_ = Stratified3DParams{};
        if (plan_.max_level == 0) {
            patches_[0]->setChargeRadius(charge.radius);
            patches_[0]->setInitialCondition(charge, materials, ambient_rho, ambient_p);
            return;
        }
        MultiMat::MaterialSet m = materials;
        MultiMat::initializePrecalculatedTerms(m);
        if (det_x_ == 0.0 && det_y_ == 0.0 && det_z_ == 0.0) {
            det_x_ = charge.x; det_y_ = charge.y; det_z_ = charge.z;
        }
        for (auto& p : patches_) {
            p->setChargeRadius(charge.radius);
            p->setInitialCondition(charge, m, ambient_rho, ambient_p);
        }
        finalizeCompositeInitializationGPU(charge.radius > 0.0 || charge.lx > 0.0);
    }

    void setStratifiedInitialCondition(const Charge3DParams& charge, const MultiMat::MaterialSet& materials, const Stratified3DParams& strat) override {
        charge_radius = charge.radius;
        if (plan_.max_level == 0) {
            patches_[0]->setChargeRadius(charge.radius);
            patches_[0]->setStratifiedInitialCondition(charge, materials, strat);
            strat_world_ = patches_[0]->getStratifiedParams();
            return;
        }
        MultiMat::MaterialSet m = materials;
        MultiMat::initializePrecalculatedTerms(m);
        strat_world_ = strat;
        strat_world_.enabled = true;
        if (strat.seabed_surface_z > root_zmin_ + 1.0e-12) {
            int gz_sb = std::max(1, (int)std::round((strat.seabed_surface_z - root_zmin_) / root_dx_));
            strat_world_.seabed_surface_z = root_zmin_ + (double)gz_sb * root_dx_;
        }
        TaitEOSParams tp{};
        tp.B = strat_world_.tait_B; tp.gamma = strat_world_.tait_gamma; tp.rho0 = strat_world_.tait_rho0;
        tp.p0 = strat_world_.p_atm; tp.gruneisen = 0.28; tp.variant = TaitVariant::Isentropic;
        for (auto& p : patches_) {
            p->setChargeRadius(charge.radius);
            p->setMaterialParameters(m);
            p->setTaitParams(tp);
            p->setWaterTait(true);
            p->setAmbientState(strat_world_.air_rho, strat_world_.p_atm);
            if (strat_world_.gravity_z != 0.0) p->setGravity(0.0, 0.0, strat_world_.gravity_z);
        }
        refreshPatchParamsHost();
        for (size_t p_idx = 0; p_idx < patches_.size(); ++p_idx) {
            launch_init_stratified_patch_3d<RealType, IsMultiMaterial>(
                h_patch_params_[p_idx], devStates((int)p_idx), devU((int)p_idx),
                devActive((int)p_idx), gpu_patches_[p_idx].d_perm_covered_tiles, charge, stream_main_);
        }
        CHECK_NESTED_CUDA(cudaStreamSynchronize(stream_main_));
        finalizeCompositeInitializationGPU(true);
    }

    void setGravity(double gx, double gy, double gz) override {
        for (auto& p : patches_) p->setGravity(gx, gy, gz);
        destroyGraph();
    }
    void setDetonatorLocation(double x, double y, double z, double start_time = 0.0) override {
        det_x_ = x; det_y_ = y; det_z_ = z; det_start_time_ = start_time;
        for (auto& p : patches_) p->setDetonatorLocation(x, y, z, start_time);
        destroyGraph();
    }
    void setBoundaryConditions(BCType3D xmin, BCType3D xmax, BCType3D ymin, BCType3D ymax, BCType3D zmin, BCType3D zmax) override {
        root_bcs_ = {xmin, xmax, ymin, ymax, zmin, zmax};
        applyPatchBoundaryConditions();
        destroyGraph();
    }
    void setFluxScheme(const std::string& scheme_name) override {
        flux_scheme_id_ = (scheme_name == "AUSM+") ? 1 : ((scheme_name == "HLLC") ? 2 : 0);
        for (auto& p : patches_) p->setFluxScheme(scheme_name);
        destroyGraph();
    }
    void setSpaceTimeScheme(SpaceTimeScheme3D scheme) override {
        scheme_ = scheme;
        if (scheme == SpaceTimeScheme3D::ADER_3 && plan_.ghost_margin < 4 && current_time_ == 0.0 && plan_.max_level > 0) {
            spatial_order_ = 3;
            buildAndAllocateAll(4);
            return;
        }
        for (auto& p : patches_) p->setSpaceTimeScheme(scheme);
        destroyGraph();
    }
    SpaceTimeScheme3D getSpaceTimeScheme() const override { return scheme_; }
    void setSpatialOrder(int order) override {
        spatial_order_ = order;
        for (auto& p : patches_) p->setSpatialOrder(order);
        destroyGraph();
    }
    void setTemporalOrder(int order) override {
        for (auto& p : patches_) p->setTemporalOrder(order);
        destroyGraph();
    }
    void setCancelFlag(std::atomic<bool>* flag) override {
        cancel_flag_ = flag;
        for (auto& p : patches_) p->setCancelFlag(flag);
    }
    void setProgressRef(std::atomic<int>* ref) override {
        for (auto& p : patches_) p->setProgressRef(ref);
    }
    void setGamma(double g) override {
        for (auto& p : patches_) p->setGamma(g);
        destroyGraph();
    }
    void setIdealGas(bool val) override { for (auto& p : patches_) p->setIdealGas(val); }
    bool isWaterTait() const override { return patches_[0]->isWaterTait(); }
    void setWaterTait(bool val) override { for (auto& p : patches_) p->setWaterTait(val); destroyGraph(); }
    const TaitEOSParams& getTaitParams() const override { return patches_[0]->getTaitParams(); }
    void setTaitParams(const TaitEOSParams& tp) override { for (auto& p : patches_) p->setTaitParams(tp); destroyGraph(); }
    void setMaterialParameters(const MultiMat::MaterialSet& materials) override {
        if (plan_.max_level == 0) {
            patches_[0]->setMaterialParameters(materials);
            return;
        }
        MultiMat::MaterialSet m = materials;
        MultiMat::initializePrecalculatedTerms(m);
        for (auto& p : patches_) p->setMaterialParameters(m);
        destroyGraph();
    }
    const MultiMat::MaterialSet& getMaterialParameters() const override { return patches_[0]->getMaterialParameters(); }
    double getAmbientP() const override { return patches_[0]->getAmbientP(); }
    double getAmbientRho() const override { return patches_[0]->getAmbientRho(); }
    void setAmbientState(double rho, double p) override { for (auto& patch : patches_) patch->setAmbientState(rho, p); destroyGraph(); }
    void setTime(double t) override {
        current_time_ = t;
        for (auto& p : patches_) p->setTime(t);
    }
    double getTime() const override { return (plan_.max_level == 0) ? patches_[0]->getTime() : current_time_; }
    int getNx() const override { return root_nx_; }
    int getNy() const override { return root_ny_; }
    int getNz() const override { return root_nz_; }
    double getXMin() const override { return root_xmin_; }
    double getYMin() const override { return root_ymin_; }
    double getZMin() const override { return root_zmin_; }
    double getCellSize() const override { return root_dx_; }
    bool is_terminated() const override { return (plan_.max_level == 0) ? patches_[0]->is_terminated() : terminated_; }
    double getGamma() const override { return patches_[0]->getGamma(); }
    bool isIdealGas() const override { return patches_[0]->isIdealGas(); }
    bool isMultiMaterial() const override { return IsMultiMaterial; }
    bool isDoublePrecision() const override { return std::is_same<RealType, double>::value; }
    bool isCUDA() const override { return true; }

    void pause() override {
        if (is_paused_) return;
        max_rate_cached_valid_ = false;
        if (plan_.max_level > 0) {
            syncExternalPatchCommitGPU();
            if (stream_main_) CHECK_NESTED_CUDA(cudaStreamSynchronize(stream_main_));
            freeNestedDeviceBuffers();
        }
        for (auto& p : patches_) p->pause();
        is_paused_ = true;
    }

    void resume() override {
        if (!is_paused_) return;
        for (auto& p : patches_) p->resume();
        is_paused_ = false;
        max_rate_cached_valid_ = false;
        if (plan_.max_level > 0) {
            refreshPatchParamsHost();
            allocateNestedDeviceBuffers();
        }
    }

    size_t getAllocatedVRAM() const override {
        if (is_paused_) return 0;
        size_t tot = nested_vram_bytes_;
        for (const auto& p : patches_) tot += p->getAllocatedVRAM();
        return tot;
    }

    double computeStepSize(double cfl = 0.6) const override {
        if (plan_.max_level == 0) {
            return patches_[0]->CFDSolver3DCuda<RealType, IsMultiMaterial>::computeStepSize(cfl);
        }
        if (max_rate_cached_valid_ && !external_patch_mutation_pending_ && !is_paused_) {
            union { unsigned long long u; double d; } conv;
            conv.u = cached_max_rate_bits_;
            double max_rate = (std::isfinite(conv.d) && conv.d > 1.0e-9) ? conv.d : 1.0e-6;
            return std::max(1.0e-11, cfl / max_rate);
        }
        if (is_paused_) const_cast<NestedCFDSolver3DCuda*>(this)->resume();
        syncExternalPatchCommitGPU();
        refreshPatchParamsHost();

        emitSynchronizeActiveCollarTilesGPU(stream_main_);
        CHECK_NESTED_CUDA(cudaMemsetAsync(d_max_rate_bits_, 0, sizeof(unsigned long long), stream_main_));
        for (size_t p = 0; p < patches_.size(); ++p) {
            const auto& gp = gpu_patches_[p];
            launch_compute_patch_max_rate_3d<RealType, IsMultiMaterial>(
                h_patch_params_[p], devStates((int)p), gp.d_geom, devActive((int)p),
                gp.d_covered_cells, d_max_rate_bits_, stream_main_);
        }
        CHECK_NESTED_CUDA(cudaMemcpyAsync(h_pinned_max_rate_bits_, d_max_rate_bits_, sizeof(unsigned long long), cudaMemcpyDeviceToHost, stream_main_));
        CHECK_NESTED_CUDA(cudaStreamSynchronize(stream_main_));

        cached_max_rate_bits_ = *h_pinned_max_rate_bits_;
        max_rate_cached_valid_ = true;
        union { unsigned long long u; double d; } conv;
        conv.u = cached_max_rate_bits_;
        double max_rate = (std::isfinite(conv.d) && conv.d > 1.0e-9) ? conv.d : 1.0e-6;
        return std::max(1.0e-11, cfl / max_rate);
    }

    void step(double dt) override {
        if (require_geometry_guard_ && !hasLoadedGeometryForAllPatches()) {
            throw std::runtime_error(
                "NestedCFDSolver3DCuda fail-loud geometry guard: obstacle geometry is required but one or more patches lack voxelized GeometryTile3D data.");
        }
        if (plan_.max_level == 0) {
            patches_[0]->CFDSolver3DCuda<RealType, IsMultiMaterial>::step(dt);
            return;
        }
        if (terminated_ || (cancel_flag_ && cancel_flag_->load(std::memory_order_relaxed))) return;

        if (is_paused_) resume();
        syncExternalPatchCommitGPU();
        max_rate_cached_valid_ = false;
        if (graph_dirty_) {
            refreshPatchParamsHost();
            CHECK_NESTED_CUDA(cudaStreamBeginCapture(stream_main_, cudaStreamCaptureModeGlobal));
            emitGroupStepGPU(0, 1.0, 0.0, 1.0);
            emitSynchronizeActiveCollarTilesGPU(stream_main_);
            for (size_t p = 0; p < patches_.size(); ++p) {
                const auto& gp = gpu_patches_[p];
                launch_compute_patch_max_rate_3d<RealType, IsMultiMaterial>(
                    h_patch_params_[p], devStates((int)p), gp.d_geom, devActive((int)p),
                    gp.d_covered_cells, &d_step_args_->next_max_rate_bits, stream_main_);
            }
            CHECK_NESTED_CUDA(cudaStreamEndCapture(stream_main_, &cuda_graph_));
            CHECK_NESTED_CUDA(cudaGraphInstantiate(&graph_exec_, cuda_graph_, nullptr, nullptr, 0));
            graph_dirty_ = false;
        }

        const auto t_wall0 = std::chrono::steady_clock::now();
        // Save root-step checkpoint in case intra-step shock acceleration triggers CFL > 0.95 halving
        for (size_t p = 0; p < patches_.size(); ++p) {
            size_t tt = (size_t)h_patch_params_[p].total_tiles;
            const auto& gp = gpu_patches_[p];
            CHECK_NESTED_CUDA(cudaMemcpyAsync(gp.d_ckpt_states, devStates((int)p), tt * sizeof(PrimitiveTile3D<RealType, IsMultiMaterial>), cudaMemcpyDeviceToDevice, stream_main_));
            CHECK_NESTED_CUDA(cudaMemcpyAsync(gp.d_ckpt_U,      devU((int)p),      tt * sizeof(ConservativeTile3D<RealType, IsMultiMaterial>), cudaMemcpyDeviceToDevice, stream_main_));
            CHECK_NESTED_CUDA(cudaMemcpyAsync(gp.d_ckpt_active, devActive((int)p), tt, cudaMemcpyDeviceToDevice, stream_main_));
        }

        int n_sub_root = 1;
        bool accepted = false;
        for (int halving = 0; halving <= 3; ++halving) {
            if (halving > 0) {
                for (size_t p = 0; p < patches_.size(); ++p) {
                    size_t tt = (size_t)h_patch_params_[p].total_tiles;
                    const auto& gp = gpu_patches_[p];
                    CHECK_NESTED_CUDA(cudaMemcpyAsync(devStates((int)p), gp.d_ckpt_states, tt * sizeof(PrimitiveTile3D<RealType, IsMultiMaterial>), cudaMemcpyDeviceToDevice, stream_main_));
                    CHECK_NESTED_CUDA(cudaMemcpyAsync(devU((int)p),      gp.d_ckpt_U,      tt * sizeof(ConservativeTile3D<RealType, IsMultiMaterial>), cudaMemcpyDeviceToDevice, stream_main_));
                    CHECK_NESTED_CUDA(cudaMemcpyAsync(devActive((int)p), gp.d_ckpt_active, tt, cudaMemcpyDeviceToDevice, stream_main_));
                }
            }
            double dt_sub = dt / (double)n_sub_root;
            bool sub_ok = true;
            for (int sr = 0; sr < n_sub_root; ++sr) {
                h_pinned_step_args_->dt_root = dt_sub;
                h_pinned_step_args_->t_root  = current_time_ + sr * dt_sub;
                h_pinned_step_args_->max_cfl_bits = 0ULL;
                h_pinned_step_args_->next_max_rate_bits = 0ULL;
                h_pinned_step_args_->terminated_flag = terminated_ ? 1 : 0;
                CHECK_NESTED_CUDA(cudaMemcpyAsync(d_step_args_, h_pinned_step_args_, sizeof(GPURootStepArgs3D), cudaMemcpyHostToDevice, stream_main_));
                CHECK_NESTED_CUDA(cudaGraphLaunch(graph_exec_, stream_main_));
                CHECK_NESTED_CUDA(cudaMemcpyAsync(h_pinned_step_args_, d_step_args_, sizeof(GPURootStepArgs3D), cudaMemcpyDeviceToHost, stream_main_));
                CHECK_NESTED_CUDA(cudaStreamSynchronize(stream_main_));

                union { unsigned long long u; double d; } cfl_conv;
                cfl_conv.u = h_pinned_step_args_->max_cfl_bits;
                if (!std::isfinite(cfl_conv.d) || (cfl_conv.d > 0.95 && halving < 3)) {
                    sub_ok = false;
                    break;
                }
                if (h_pinned_step_args_->terminated_flag) terminated_ = true;
            }
            if (sub_ok) { accepted = true; break; }
            n_sub_root *= 2;
        }
        if (!accepted) {
            throw std::runtime_error("[NestedCFDSolver3DCuda] Intra-step CFL exceeded 0.95 after 3 recursive root-step halvings.");
        }

        cached_max_rate_bits_ = h_pinned_step_args_->next_max_rate_bits;
        max_rate_cached_valid_ = true;
        current_time_ += dt;
        for (auto& p : patches_) p->setTime(current_time_);
        const auto t_wall1 = std::chrono::steady_clock::now();
        if (!per_level_compute_ms_.empty()) {
            per_level_compute_ms_[0] = std::chrono::duration<double, std::milli>(t_wall1 - t_wall0).count();
        }
    }

    void updateNearBndFromHostGeom(size_t p_idx) {
        const auto& sm = plan_.patches[p_idx];
        int ntx = (sm.nx_tot + 7) / 8, nty = (sm.ny_tot + 7) / 8, ntz = (sm.nz_tot + 7) / 8;
        int tt = ntx * nty * ntz;
        std::vector<uint8_t> has_b(tt, 0), near_b(tt, 0);
        const auto& gm = host_geom_by_patch_[p_idx];
        for (int t = 0; t < tt; ++t) {
            for (int c = 0; c < 512; ++c) {
                if (gm[t].cells[c].is_boundary) { has_b[t] = 1; break; }
            }
        }
        for (int tz = 0; tz < ntz; ++tz) {
            for (int ty = 0; ty < nty; ++ty) {
                for (int tx = 0; tx < ntx; ++tx) {
                    int t = tx + ty * ntx + tz * ntx * nty;
                    uint8_t nb = 0;
                    for (int dz = -1; dz <= 1 && !nb; ++dz) {
                        int nz = tz + dz; if (nz < 0 || nz >= ntz) continue;
                        for (int dy = -1; dy <= 1 && !nb; ++dy) {
                            int ny = ty + dy; if (ny < 0 || ny >= nty) continue;
                            for (int dx = -1; dx <= 1; ++dx) {
                                int nx = tx + dx; if (nx < 0 || nx >= ntx) continue;
                                if (has_b[nx + ny * ntx + nz * ntx * nty]) { nb = 1; break; }
                            }
                        }
                    }
                    near_b[t] = nb;
                }
            }
        }
        host_near_bnd_by_patch_[p_idx] = std::move(near_b);
    }

    void setGeometry(
        const std::string& stl_filepath, const std::string& geometry_hash, const std::string& voxelization_method,
        const std::atomic<bool>* terminate_flag = nullptr, std::function<void(double)> progress_callback = nullptr
    ) override {
        if (plan_.max_level == 0) {
            patches_[0]->setGeometry(stl_filepath, geometry_hash, voxelization_method, terminate_flag, progress_callback);
            has_geom_patch_[0] = 1;
            return;
        }
        for (size_t p = 0; p < patches_.size(); ++p) {
            if (terminate_flag && terminate_flag->load()) return;
            const auto& sm = plan_.patches[p];
            int ntx = (sm.nx_tot + 7) / 8, nty = (sm.ny_tot + 7) / 8, ntz = (sm.nz_tot + 7) / 8;
            voxelize_patch_stl(stl_filepath, geometry_hash, voxelization_method, host_geom_by_patch_[p],
                sm.nx_tot, sm.ny_tot, sm.nz_tot,
                sm.global_box.i0 - sm.ghost_margin, sm.global_box.j0 - sm.ghost_margin, sm.global_box.k0 - sm.ghost_margin,
                sm.dx, root_xmin_, root_ymin_, root_zmin_, ntx, nty, ntz, terminate_flag);
            has_geom_patch_[p] = 1;
            updateNearBndFromHostGeom(p);
            if (progress_callback) progress_callback((double)(p + 1) / (double)patches_.size());
        }
        refreshSolidFluxRegisterMasks();
        refreshPatchParamsHost();
        if (!is_paused_) allocateNestedDeviceBuffers();
        composite_obstacle_faces_ = extractCompositeObstacleFaces(nullptr);
    }

    void setGeometryTriangles(
        const std::vector<Triangle>& triangles, const std::string& geometry_hash, const std::string& voxelization_method,
        const std::atomic<bool>* terminate_flag = nullptr, std::function<void(double)> progress_callback = nullptr
    ) override {
        if (plan_.max_level == 0) {
            patches_[0]->setGeometryTriangles(triangles, geometry_hash, voxelization_method, terminate_flag, progress_callback);
            has_geom_patch_[0] = 1;
            return;
        }
        for (size_t p = 0; p < patches_.size(); ++p) {
            if (terminate_flag && terminate_flag->load()) return;
            const auto& sm = plan_.patches[p];
            int ntx = (sm.nx_tot + 7) / 8, nty = (sm.ny_tot + 7) / 8, ntz = (sm.nz_tot + 7) / 8;
            voxelize_patch_geometry(triangles, geometry_hash, voxelization_method, host_geom_by_patch_[p],
                sm.nx_tot, sm.ny_tot, sm.nz_tot,
                sm.global_box.i0 - sm.ghost_margin, sm.global_box.j0 - sm.ghost_margin, sm.global_box.k0 - sm.ghost_margin,
                sm.dx, root_xmin_, root_ymin_, root_zmin_, ntx, nty, ntz, terminate_flag);
            has_geom_patch_[p] = 1;
            updateNearBndFromHostGeom(p);
            if (progress_callback) progress_callback((double)(p + 1) / (double)patches_.size());
        }
        refreshSolidFluxRegisterMasks();
        refreshPatchParamsHost();
        if (!is_paused_) allocateNestedDeviceBuffers();
        composite_obstacle_faces_ = extractCompositeObstacleFaces(nullptr);
    }

    std::vector<ObstacleFace> extractCompositeObstacleFaces(std::vector<int>* out_face_levels) const override {
        std::vector<ObstacleFace> composite;
        if (out_face_levels) out_face_levels->clear();
        if (patches_.empty() || plan_.max_level == 0) return composite;

        const double dx_finest = plan_.patches.back().dx;
        const double quant_step = 0.25 * dx_finest;
        std::map<std::tuple<int64_t,int64_t,int64_t>, bool> seen;

        for (int p_idx = (int)patches_.size() - 1; p_idx >= 0; --p_idx) {
            if (!has_geom_patch_[p_idx] || host_geom_by_patch_[p_idx].empty()) continue;
            const auto& sm = plan_.patches[p_idx];
            const auto& geom = host_geom_by_patch_[p_idx];
            const int G = sm.ghost_margin;
            const int ntx = (sm.nx_tot + 7) / 8, nty = (sm.ny_tot + 7) / 8;
            const auto& cov = host_covered_cells_[p_idx];

            auto is_sol = [&](int li, int lj, int lk) -> bool {
                if (li < 0 || li >= sm.nx_tot || lj < 0 || lj >= sm.ny_tot || lk < 0 || lk >= sm.nz_tot) return false;
                int t = (li >> 3) + (lj >> 3) * ntx + (lk >> 3) * ntx * nty;
                int c = (li & 7) + ((lj & 7) << 3) + ((lk & 7) << 6);
                return geom[t].cells[c].is_boundary != 0;
            };
            auto is_cov_or_out = [&](int li, int lj, int lk) -> bool {
                if (li < G || li >= G + sm.nx_int || lj < G || lj >= G + sm.ny_int || lk < G || lk >= G + sm.nz_int) return true;
                int t = (li >> 3) + (lj >> 3) * ntx + (lk >> 3) * ntx * nty;
                int c = (li & 7) + ((lj & 7) << 3) + ((lk & 7) << 6);
                return cov[(size_t)t * 512 + c] != 0;
            };
            auto push_f = [&](const ObstacleFace& fc) {
                double cx = 0.25 * ((double)fc.px[0] + fc.px[1] + fc.px[2] + fc.px[3]);
                double cy = 0.25 * ((double)fc.py[0] + fc.py[1] + fc.py[2] + fc.py[3]);
                double cz = 0.25 * ((double)fc.pz[0] + fc.pz[1] + fc.pz[2] + fc.pz[3]);
                auto key = std::make_tuple((int64_t)std::llround((cx - root_xmin_) / quant_step),
                                           (int64_t)std::llround((cy - root_ymin_) / quant_step),
                                           (int64_t)std::llround((cz - root_zmin_) / quant_step));
                if (seen.find(key) == seen.end()) {
                    seen[key] = true;
                    composite.push_back(fc);
                    if (out_face_levels) out_face_levels->push_back(sm.level);
                }
            };
            auto make_quad = [&](int li, int lj, int lk, float x0, float x1, float y0, float y1, float z0, float z1, int side) {
                ObstacleFace fc{}; fc.gx_fluid = li; fc.gy_fluid = lj; fc.gz_fluid = lk;
                if (side == 0) { fc.px[0]=x0;fc.px[1]=x0;fc.px[2]=x0;fc.px[3]=x0; fc.py[0]=y0;fc.py[1]=y0;fc.py[2]=y1;fc.py[3]=y1; fc.pz[0]=z0;fc.pz[1]=z1;fc.pz[2]=z1;fc.pz[3]=z0; }
                if (side == 1) { fc.px[0]=x1;fc.px[1]=x1;fc.px[2]=x1;fc.px[3]=x1; fc.py[0]=y0;fc.py[1]=y1;fc.py[2]=y1;fc.py[3]=y0; fc.pz[0]=z0;fc.pz[1]=z0;fc.pz[2]=z1;fc.pz[3]=z1; }
                if (side == 2) { fc.px[0]=x0;fc.px[1]=x1;fc.px[2]=x1;fc.px[3]=x0; fc.py[0]=y0;fc.py[1]=y0;fc.py[2]=y0;fc.py[3]=y0; fc.pz[0]=z0;fc.pz[1]=z0;fc.pz[2]=z1;fc.pz[3]=z1; }
                if (side == 3) { fc.px[0]=x0;fc.px[1]=x0;fc.px[2]=x1;fc.px[3]=x1; fc.py[0]=y1;fc.py[1]=y1;fc.py[2]=y1;fc.py[3]=y1; fc.pz[0]=z0;fc.pz[1]=z1;fc.pz[2]=z1;fc.pz[3]=z0; }
                if (side == 4) { fc.px[0]=x0;fc.px[1]=x0;fc.px[2]=x1;fc.px[3]=x1; fc.py[0]=y0;fc.py[1]=y1;fc.py[2]=y1;fc.py[3]=y0; fc.pz[0]=z0;fc.pz[1]=z0;fc.pz[2]=z0;fc.pz[3]=z0; }
                if (side == 5) { fc.px[0]=x0;fc.px[1]=x1;fc.px[2]=x1;fc.px[3]=x0; fc.py[0]=y0;fc.py[1]=y0;fc.py[2]=y1;fc.py[3]=y1; fc.pz[0]=z1;fc.pz[1]=z1;fc.pz[2]=z1;fc.pz[3]=z1; }
                push_f(fc);
            };

            for (int lk = G; lk < G + sm.nz_int; ++lk) {
                float z0 = (float)(sm.zmin_alloc + lk * sm.dx), z1 = (float)(z0 + sm.dx);
                for (int lj = G; lj < G + sm.ny_int; ++lj) {
                    float y0 = (float)(sm.ymin_alloc + lj * sm.dx), y1 = (float)(y0 + sm.dx);
                    for (int li = G; li < G + sm.nx_int; ++li) {
                        if (is_cov_or_out(li, lj, lk) || is_sol(li, lj, lk)) continue;
                        float x0 = (float)(sm.xmin_alloc + li * sm.dx), x1 = (float)(x0 + sm.dx);
                        if (!is_cov_or_out(li - 1, lj, lk) && is_sol(li - 1, lj, lk)) make_quad(li, lj, lk, x0, x1, y0, y1, z0, z1, 0);
                        if (!is_cov_or_out(li + 1, lj, lk) && is_sol(li + 1, lj, lk)) make_quad(li, lj, lk, x0, x1, y0, y1, z0, z1, 1);
                        if (!is_cov_or_out(li, lj - 1, lk) && is_sol(li, lj - 1, lk)) make_quad(li, lj, lk, x0, x1, y0, y1, z0, z1, 2);
                        if (!is_cov_or_out(li, lj + 1, lk) && is_sol(li, lj + 1, lk)) make_quad(li, lj, lk, x0, x1, y0, y1, z0, z1, 3);
                        if (!is_cov_or_out(li, lj, lk - 1) && is_sol(li, lj, lk - 1)) make_quad(li, lj, lk, x0, x1, y0, y1, z0, z1, 4);
                        if (!is_cov_or_out(li, lj, lk + 1) && is_sol(li, lj, lk + 1)) make_quad(li, lj, lk, x0, x1, y0, y1, z0, z1, 5);
                    }
                }
            }
        }
        return composite;
    }

    void uploadObstacleFaces(const std::vector<ObstacleFace>& faces) override {
        composite_obstacle_faces_ = faces;
        patches_[0]->uploadObstacleFaces(faces);
    }

    void setCellStateMulti(int i, int j, int k, const CellState3D<true>& s) override {
        max_rate_cached_valid_ = false;
        patches_[0]->setCellStateMulti(i, j, k, s);
        for (size_t p = 1; p < patches_.size(); ++p) {
            const auto& sm = plan_.patches[p];
            int64_t R = (int64_t)sm.cumulative_ratio;
            IndexBox3D ov = sm.global_box.intersect({i * R, (i + 1) * R, j * R, (j + 1) * R, k * R, (k + 1) * R});
            if (ov.empty()) continue;
            int G = sm.ghost_margin;
            for (int64_t fk = ov.k0; fk < ov.k1; ++fk)
                for (int64_t fj = ov.j0; fj < ov.j1; ++fj)
                    for (int64_t fi = ov.i0; fi < ov.i1; ++fi)
                        patches_[p]->setCellStateMulti((int)(fi - sm.global_box.i0) + G, (int)(fj - sm.global_box.j0) + G, (int)(fk - sm.global_box.k0) + G, s);
        }
    }

    void setCellStateIdeal(int i, int j, int k, const CellState3D<false>& s) override {
        max_rate_cached_valid_ = false;
        patches_[0]->setCellStateIdeal(i, j, k, s);
        for (size_t p = 1; p < patches_.size(); ++p) {
            const auto& sm = plan_.patches[p];
            int64_t R = (int64_t)sm.cumulative_ratio;
            IndexBox3D ov = sm.global_box.intersect({i * R, (i + 1) * R, j * R, (j + 1) * R, k * R, (k + 1) * R});
            if (ov.empty()) continue;
            int G = sm.ghost_margin;
            for (int64_t fk = ov.k0; fk < ov.k1; ++fk)
                for (int64_t fj = ov.j0; fj < ov.j1; ++fj)
                    for (int64_t fi = ov.i0; fi < ov.i1; ++fi)
                        patches_[p]->setCellStateIdeal((int)(fi - sm.global_box.i0) + G, (int)(fj - sm.global_box.j0) + G, (int)(fk - sm.global_box.k0) + G, s);
        }
    }

    void commitStates() override {
        for (auto& p : patches_) p->commitStates();
        if (plan_.max_level > 0) finalizeCompositeInitializationGPU(true);
    }

    void initializeFrom1D(const std::vector<double>& r_1d, const std::vector<MultiMaterialState>& states_1d,
                          double x_expl, double y_expl, double z_expl, double R_remap) override {
        for (auto& p : patches_) p->initializeFrom1D(r_1d, states_1d, x_expl, y_expl, z_expl, R_remap);
        current_time_ = 0.0;
        if (plan_.max_level > 0) finalizeCompositeInitializationGPU(true);
    }

    void initializeFrom2D(int nr, int nz_2d, double dr, double dz_2d, const std::vector<State2D>& states_2d,
                          double x_expl, double y_expl, double z_expl, double R_remap, double source_explosive_z = 0.0) override {
        for (auto& p : patches_) p->initializeFrom2D(nr, nz_2d, dr, dz_2d, states_2d, x_expl, y_expl, z_expl, R_remap, source_explosive_z);
        current_time_ = 0.0;
        if (plan_.max_level > 0) finalizeCompositeInitializationGPU(true);
    }

    void initializeFrom3D(const CFDBulkSnapshot3D& src, double x_expl, double y_expl, double z_expl,
                          double R_remap, double src_x_expl, double src_y_expl, double src_z_expl) override {
        for (auto& p : patches_) p->initializeFrom3D(src, x_expl, y_expl, z_expl, R_remap, src_x_expl, src_y_expl, src_z_expl);
        current_time_ = 0.0;
        if (plan_.max_level > 0) finalizeCompositeInitializationGPU(true);
    }

    CFDFluidLedger3D getFluidLedger() const override {
        if (plan_.max_level == 0) return patches_[0]->getFluidLedger();
        if (is_paused_) const_cast<NestedCFDSolver3DCuda*>(this)->resume();
        syncExternalPatchCommitGPU();
        refreshPatchParamsHost();

        CFDFluidLedger3D tot{};
        tot.valid = true;
        for (size_t p = 0; p < patches_.size(); ++p) {
            const auto& P = h_patch_params_[p];
            const auto& sm = plan_.patches[p];
            const auto& gp = gpu_patches_[p];
            launch_reduce_patch_ledger_3d<RealType, IsMultiMaterial>(
                P, devU((int)p), gp.d_geom, gp.d_covered_cells, gp.d_ledger_tiles7, stream_main_);
            std::vector<double> h7((size_t)P.total_tiles * 7, 0.0);
            CHECK_NESTED_CUDA(cudaMemcpyAsync(h7.data(), gp.d_ledger_tiles7, h7.size() * sizeof(double), cudaMemcpyDeviceToHost, stream_main_));
            CHECK_NESTED_CUDA(cudaStreamSynchronize(stream_main_));
            for (int t = 0; t < P.total_tiles; ++t) {
                const double* v = &h7[(size_t)t * 7];
                tot.mass += v[0]; tot.energy += v[1];
                tot.momentum[0] += v[2]; tot.momentum[1] += v[3]; tot.momentum[2] += v[4];
                tot.jwl_mass += v[5] + v[6];
            }
            const int G = sm.ghost_margin, ntx = P.ntx, nty = P.nty;
            const double dV = sm.dx * sm.dx * sm.dx;
            uint64_t f_cells = 0;
            const bool hg = has_geom_patch_[p] && !host_geom_by_patch_[p].empty();
            for (int k = G; k < G + sm.nz_int; ++k) {
                for (int j = G; j < G + sm.ny_int; ++j) {
                    for (int i = G; i < G + sm.nx_int; ++i) {
                        int t = (i >> 3) + (j >> 3) * ntx + (k >> 3) * ntx * nty;
                        int c = (i & 7) + ((j & 7) << 3) + ((k & 7) << 6);
                        if (host_covered_cells_[p][(size_t)t * 512 + c]) continue;
                        if (hg && host_geom_by_patch_[p][t].cells[c].is_boundary) continue;
                        ++f_cells;
                    }
                }
            }
            tot.fluid_cells += f_cells;
            tot.fluid_volume += (double)f_cells * dV;
        }
        return tot;
    }

    std::pair<double, double> getConservationTotals() const override {
        if (plan_.max_level == 0) return patches_[0]->getConservationTotals();
        const auto led = getFluidLedger();
        return {led.mass, led.energy};
    }

    std::vector<float> sampleGauge(const Gauge3D& gauge) const override {
        if (plan_.max_level == 0) return patches_[0]->sampleGauge(gauge);
        syncExternalPatchCommitGPU();
        const int p_idx = resolveDeepestPatchAtPoint(gauge.x, gauge.y, gauge.z);
        return patches_[p_idx]->sampleGauge(gauge);
    }

    void setGauges(const std::vector<Gauge3D>& gauges) override {
        gauges_ = gauges; gauge_times_.clear(); gauge_values_.clear();
    }
    void recordGaugesAsync(double t) override {
        if (gauges_.empty()) return;
        gauge_times_.push_back(t);
        for (const auto& g : gauges_) {
            auto vals = sampleGauge(g);
            gauge_values_.insert(gauge_values_.end(), vals.begin(), vals.end());
        }
    }
    void retrieveNewGaugeSamples(std::vector<double>& times, std::vector<float>& values) override {
        times = std::move(gauge_times_); values = std::move(gauge_values_);
        gauge_times_.clear(); gauge_values_.clear();
    }

    std::vector<float> getCellValues(int i, int j, int k) const override {
        if (plan_.max_level == 0) return patches_[0]->getCellValues(i, j, k);
        syncExternalPatchCommitGPU();
        double xc = root_xmin_ + (i + 0.5) * root_dx_;
        double yc = root_ymin_ + (j + 0.5) * root_dx_;
        double zc = root_zmin_ + (k + 0.5) * root_dx_;
        int p = resolveDeepestPatchAtPoint(xc, yc, zc);
        const auto& sm = plan_.patches[p];
        int G = sm.ghost_margin;
        int li = std::clamp((int)std::floor((xc - sm.xmin_int) / sm.dx) + G, G, G + sm.nx_int - 1);
        int lj = std::clamp((int)std::floor((yc - sm.ymin_int) / sm.dx) + G, G, G + sm.ny_int - 1);
        int lk = std::clamp((int)std::floor((zc - sm.zmin_int) / sm.dx) + G, G, G + sm.nz_int - 1);
        return patches_[p]->getCellValues(li, lj, lk);
    }

    bool getFluidVelocity(int i, int j, int k, float& u, float& v, float& w, float& rho, float& p_out) const override {
        if (plan_.max_level == 0) return patches_[0]->getFluidVelocity(i, j, k, u, v, w, rho, p_out);
        syncExternalPatchCommitGPU();
        double xc = root_xmin_ + (i + 0.5) * root_dx_;
        double yc = root_ymin_ + (j + 0.5) * root_dx_;
        double zc = root_zmin_ + (k + 0.5) * root_dx_;
        int p = resolveDeepestPatchAtPoint(xc, yc, zc);
        const auto& sm = plan_.patches[p];
        int G = sm.ghost_margin;
        int li = std::clamp((int)std::floor((xc - sm.xmin_int) / sm.dx) + G, G, G + sm.nx_int - 1);
        int lj = std::clamp((int)std::floor((yc - sm.ymin_int) / sm.dx) + G, G, G + sm.ny_int - 1);
        int lk = std::clamp((int)std::floor((zc - sm.zmin_int) / sm.dx) + G, G, G + sm.nz_int - 1);
        return patches_[p]->getFluidVelocity(li, lj, lk, u, v, w, rho, p_out);
    }

    std::vector<float> extractPressureField() const override {
        syncExternalPatchCommitGPU();
        return patches_[0]->extractPressureField();
    }

    std::vector<float> extractSlice(const Slice3D& slice) const override {
        syncExternalPatchCommitGPU();
        return patches_[0]->extractSlice(slice);
    }

    std::vector<SlicePayload3D> extractAllSlices(const Slice3D& slice) const override {
        syncExternalPatchCommitGPU();
        std::vector<SlicePayload3D> payloads = patches_[0]->extractAllSlices(slice);
        if (plan_.max_level == 0 || slice.axis == "obstacles" || slice.axis == "volume") return payloads;

        const int stride = std::max(1, slice.stride);
        for (size_t p_idx = 1; p_idx < patches_.size(); ++p_idx) {
            const auto& sm = plan_.patches[p_idx];
            if (!sm.visible) continue;
            bool hit = false;
            if (slice.axis == "xy") hit = (slice.offset >= sm.zmin_int && slice.offset <= sm.zmax_int);
            else if (slice.axis == "xz") hit = (slice.offset >= sm.ymin_int && slice.offset <= sm.ymax_int);
            else if (slice.axis == "yz") hit = (slice.offset >= sm.xmin_int && slice.offset <= sm.xmax_int);
            if (!hit) continue;

            Slice3D full_s = slice; full_s.stride = 1;
            const std::vector<float> raw = patches_[p_idx]->extractSlice(full_s);
            const int G = sm.ghost_margin;
            int raw_w = 0, u_int = 0, v_int = 0;
            if (slice.axis == "xy") { raw_w = sm.nx_tot; u_int = sm.nx_int; v_int = sm.ny_int; }
            else if (slice.axis == "xz") { raw_w = sm.nx_tot; u_int = sm.nx_int; v_int = sm.nz_int; }
            else { raw_w = sm.ny_tot; u_int = sm.ny_int; v_int = sm.nz_int; }

            SlicePayload3D sp{};
            sp.axis = slice.axis; sp.offset = slice.offset; sp.stride = stride; sp.level = sm.level;
            sp.xmin = sm.xmin_int; sp.xmax = sm.xmax_int;
            sp.ymin = sm.ymin_int; sp.ymax = sm.ymax_int;
            sp.zmin = sm.zmin_int; sp.zmax = sm.zmax_int;
            sp.w = (u_int + stride - 1) / stride;
            sp.h = (v_int + stride - 1) / stride;
            sp.data.resize((size_t)sp.w * sp.h, 0.0f);
            for (int vj = 0; vj < sp.h; ++vj) {
                int sv = G + std::min(vj * stride, v_int - 1);
                for (int ui = 0; ui < sp.w; ++ui) {
                    int su = G + std::min(ui * stride, u_int - 1);
                    sp.data[(size_t)ui + (size_t)vj * sp.w] = raw[(size_t)su + (size_t)sv * raw_w];
                }
            }
            payloads.push_back(std::move(sp));
        }
        return payloads;
    }

    void sampleSurfacePoints(
        const std::vector<Point3D>& points, const std::vector<std::string>& quantities,
        double dom_xmin, double dom_xmax, double dom_ymin, double dom_ymax, double dom_zmin, double dom_zmax,
        float outside_val, std::vector<std::vector<float>>& out_quantities
    ) const override {
        syncExternalPatchCommitGPU();
        patches_[0]->sampleSurfacePoints(points, quantities, dom_xmin, dom_xmax, dom_ymin, dom_ymax, dom_zmin, dom_zmax, outside_val, out_quantities);
    }

    void captureBulkSnapshot(CFDBulkSnapshot3D& out_snap, bool need_vel = false, bool need_E = false, bool need_species = false) const override {
        syncExternalPatchCommitGPU();
        patches_[0]->captureBulkSnapshot(out_snap, need_vel, need_E, need_species);
    }

    void getSliceDimensions(const Slice3D& slice, int& w, int& h, int& depth) const override {
        patches_[0]->getSliceDimensions(slice, w, h, depth);
    }
    using CFDSolver3D::getSliceDimensions;

    void coupleFSIWithMPMGPU(void* mpm_solver_cuda) override {
        if (plan_.max_level > 0) {
            throw std::runtime_error("Nested 3D SubMesh3D is supported strictly for pure 3D CFD; MPM-FSI coupling with SubMesh3D is out of scope.");
        }
        patches_[0]->coupleFSIWithMPMGPU(mpm_solver_cuda);
    }

    void coupleFSIWithFEMGPU(void* fem_solver_cuda, bool erosion_venting = true) override {
        if (plan_.max_level > 0) {
            throw std::runtime_error("Nested 3D SubMesh3D is supported strictly for pure 3D CFD; FEM-FSI coupling with SubMesh3D is out of scope.");
        }
        patches_[0]->coupleFSIWithFEMGPU(fem_solver_cuda, erosion_venting);
    }
};

std::unique_ptr<NestedCFDSolver3DBase> createNestedCFDSolver3DCUDA(
    int root_nx, int root_ny, int root_nz,
    double root_dx,
    double root_xmin, double root_ymin, double root_zmin,
    const std::vector<SubMeshSpec3D>& submesh_specs,
    bool use_double_precision,
    bool multi_material,
    SpaceTimeScheme3D scheme
) {
    if (use_double_precision) {
        if (multi_material) {
            return std::make_unique<NestedCFDSolver3DCuda<double, true>>(
                root_nx, root_ny, root_nz, root_dx, root_xmin, root_ymin, root_zmin, submesh_specs, scheme);
        }
        return std::make_unique<NestedCFDSolver3DCuda<double, false>>(
            root_nx, root_ny, root_nz, root_dx, root_xmin, root_ymin, root_zmin, submesh_specs, scheme);
    }
    if (multi_material) {
        return std::make_unique<NestedCFDSolver3DCuda<float, true>>(
            root_nx, root_ny, root_nz, root_dx, root_xmin, root_ymin, root_zmin, submesh_specs, scheme);
    }
    return std::make_unique<NestedCFDSolver3DCuda<float, false>>(
        root_nx, root_ny, root_nz, root_dx, root_xmin, root_ymin, root_zmin, submesh_specs, scheme);
}

} // namespace Blast





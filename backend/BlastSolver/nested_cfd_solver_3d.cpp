#include "nested_cfd_solver_3d.hpp"
#include "cfd_hydrostatic_3d_cpu.hpp"
#include "system_memory_guard.hpp"
#include "ImmersedBoundary.hpp"
#include <chrono>
#include <cmath>
#include <algorithm>
#include <stdexcept>
#include <tuple>
#include <set>
#include <omp.h>

namespace Blast {

namespace {

template <typename T>
inline T minmod_tvd(T a, T b) {
    if (a * b <= static_cast<T>(0)) return static_cast<T>(0);
    return (std::abs(a) < std::abs(b)) ? a : b;
}

struct CollarCellCoord {
    int li{0}, lj{0}, lk{0};
};

struct CollarStateSample {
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

struct PatchCollarBuffer {
    int nx_tot{0}, ny_tot{0}, nz_tot{0};
    std::vector<CollarCellCoord> coords;
    std::vector<int32_t> flat_to_slot;
    std::vector<CollarStateSample> snap_old;
    std::vector<CollarStateSample> snap_new;

    inline int32_t lookupSlot(int li, int lj, int lk) const {
        if (li < 0 || li >= nx_tot || lj < 0 || lj >= ny_tot || lk < 0 || lk >= nz_tot) return -1;
        size_t flat = static_cast<size_t>(li) +
                      static_cast<size_t>(lj) * static_cast<size_t>(nx_tot) +
                      static_cast<size_t>(lk) * static_cast<size_t>(nx_tot) * static_cast<size_t>(ny_tot);
        return flat_to_slot[flat];
    }
};

} // namespace

template <typename RealType, bool IsMultiMaterial>
class NestedCFDSolver3D final : public NestedCFDSolver3DBase {
public:
    using PatchEngine = CFDSolver3DImpl<RealType, IsMultiMaterial>;

    NestedCFDSolver3D(
        int root_nx, int root_ny, int root_nz,
        double root_dx,
        double root_xmin, double root_ymin, double root_zmin,
        const std::vector<SubMeshSpec3D>& submesh_specs,
        SpaceTimeScheme3D scheme
    )
        : root_nx_(root_nx), root_ny_(root_ny), root_nz_(root_nz),
          root_dx_(root_dx),
          root_xmin_(root_xmin), root_ymin_(root_ymin), root_zmin_(root_zmin),
          submesh_specs_(submesh_specs),
          scheme_(scheme)
    {
        const int req_ghost = (scheme == SpaceTimeScheme3D::ADER_3) ? 4 : 3;
        buildAndAllocateAll(req_ghost);
    }

    ~NestedCFDSolver3D() override = default;

    // -------------------------------------------------------------------------
    // NestedCFDSolver3DBase overrides
    // -------------------------------------------------------------------------
    const NestedHierarchyPlan3D& getHierarchyPlan() const override { return plan_; }
    int getPatchCount() const override { return static_cast<int>(patches_.size()); }

    const CFDSolver3D& getPatchSolver(int patch_index) const override {
        if (patch_index < 0 || patch_index >= static_cast<int>(patches_.size())) {
            throw std::out_of_range("NestedCFDSolver3D::getPatchSolver index out of range.");
        }
        return *patches_[static_cast<size_t>(patch_index)];
    }

    CFDSolver3D& getPatchSolverMutable(int patch_index) override {
        if (patch_index < 0 || patch_index >= static_cast<int>(patches_.size())) {
            throw std::out_of_range("NestedCFDSolver3D::getPatchSolverMutable index out of range.");
        }
        return *patches_[static_cast<size_t>(patch_index)];
    }

    int resolveDeepestPatchAtPoint(double x, double y, double z) const override {
        for (int p = static_cast<int>(plan_.patches.size()) - 1; p >= 1; --p) {
            const auto& sm = plan_.patches[static_cast<size_t>(p)];
            const bool in_x = (x >= sm.xmin_int) && (x < sm.xmax_int || (sm.touches_domain_bc[1] && x <= sm.xmax_int));
            const bool in_y = (y >= sm.ymin_int) && (y < sm.ymax_int || (sm.touches_domain_bc[3] && y <= sm.ymax_int));
            const bool in_z = (z >= sm.zmin_int) && (z < sm.zmax_int || (sm.touches_domain_bc[5] && z <= sm.zmax_int));
            if (in_x && in_y && in_z) {
                return p;
            }
        }
        return 0;
    }

    CellState3D<true> sampleCompositePointState(double x, double y, double z) const override {
        const int p_idx = resolveDeepestPatchAtPoint(x, y, z);
        const auto& sm = plan_.patches[static_cast<size_t>(p_idx)];
        const auto& eng = *patches_[static_cast<size_t>(p_idx)];
        const int G = sm.ghost_margin;
        const int ntx = eng.getNTilesX();
        const int nty = eng.getNTilesY();

        int li = static_cast<int>(std::floor((x - sm.xmin_int) / sm.dx)) + G;
        int lj = static_cast<int>(std::floor((y - sm.ymin_int) / sm.dx)) + G;
        int lk = static_cast<int>(std::floor((z - sm.zmin_int) / sm.dx)) + G;
        li = std::clamp(li, G, G + sm.nx_int - 1);
        lj = std::clamp(lj, G, G + sm.ny_int - 1);
        lk = std::clamp(lk, G, G + sm.nz_int - 1);

        const int t_idx = (li >> 3) + (lj >> 3) * ntx + (lk >> 3) * ntx * nty;
        const int c_idx = (li & 7) + ((lj & 7) << 3) + ((lk & 7) << 6);
        const auto& sp_pool = eng.getStatesPool();
        const auto& up_pool = eng.getUPool();
        const auto& geom_pool = eng.getGeomPool();
        const auto& sp = sp_pool[static_cast<size_t>(t_idx)];
        const auto& up = up_pool[static_cast<size_t>(t_idx)];

        CellState3D<true> out{};
        out.rho = static_cast<Real>(sp.rho[c_idx]);
        out.ux  = static_cast<Real>(sp.ux[c_idx]);
        out.uy  = static_cast<Real>(sp.uy[c_idx]);
        out.uz  = static_cast<Real>(sp.uz[c_idx]);
        out.p   = static_cast<Real>(sp.p[c_idx]);
        out.E   = static_cast<Real>(up.E[c_idx]);
        out.peak_overpressure = static_cast<Real>(sp.peak_overpressure[c_idx]);
        out.peak_impulse      = static_cast<Real>(sp.peak_impulse[c_idx]);
        if constexpr (IsMultiMaterial) {
            out.alpha1 = static_cast<Real>(sp.alpha1[c_idx]);
            out.alpha2 = static_cast<Real>(sp.alpha2[c_idx]);
            out.arho1  = static_cast<Real>(sp.arho1[c_idx]);
            out.arho2  = static_cast<Real>(sp.arho2[c_idx]);
        } else {
            out.alpha1 = 0.0;
            out.alpha2 = 0.0;
            out.arho1  = 0.0;
            out.arho2  = 0.0;
        }

        const double xc = sm.xmin_alloc + (static_cast<double>(li) + 0.5) * sm.dx;
        const double yc = sm.ymin_alloc + (static_cast<double>(lj) + 0.5) * sm.dx;
        const double zc = sm.zmin_alloc + (static_cast<double>(lk) + 0.5) * sm.dx;
        const double rx = std::clamp((x - xc) / sm.dx, -0.5, 0.5);
        const double ry = std::clamp((y - yc) / sm.dx, -0.5, 0.5);
        const double rz = std::clamp((z - zc) / sm.dx, -0.5, 0.5);

        if ((std::abs(rx) <= 1.0e-12 && std::abs(ry) <= 1.0e-12 && std::abs(rz) <= 1.0e-12) ||
            (!geom_pool.empty() && geom_pool[static_cast<size_t>(t_idx)].cells[c_idx].is_boundary)) {
            return out;
        }

        auto is_valid_fluid = [&](int qi, int qj, int qk) -> bool {
            if (qi < 0 || qi >= sm.nx_tot || qj < 0 || qj >= sm.ny_tot || qk < 0 || qk >= sm.nz_tot) return false;
            if (!geom_pool.empty()) {
                int qt = (qi >> 3) + (qj >> 3) * ntx + (qk >> 3) * ntx * nty;
                int qc = (qi & 7) + ((qj & 7) << 3) + ((qk & 7) << 6);
                if (geom_pool[static_cast<size_t>(qt)].cells[qc].is_boundary) return false;
            }
            return true;
        };

        auto mc_slope = [](bool ok, double vM, double vC, double vP) -> double {
            if (!ok) return 0.0;
            const double dL = vC - vM;
            const double dR = vP - vC;
            if (dL * dR <= 0.0) return 0.0;
            const double c = 0.5 * (dL + dR);
            const double m = std::min({2.0 * std::abs(dL), 2.0 * std::abs(dR), std::abs(c)});
            return (dL > 0.0) ? m : -m;
        };

        const bool ok_x = (std::abs(rx) > 1.0e-12) && is_valid_fluid(li - 1, lj, lk) && is_valid_fluid(li + 1, lj, lk);
        const bool ok_y = (std::abs(ry) > 1.0e-12) && is_valid_fluid(li, lj - 1, lk) && is_valid_fluid(li, lj + 1, lk);
        const bool ok_z = (std::abs(rz) > 1.0e-12) && is_valid_fluid(li, lj, lk - 1) && is_valid_fluid(li, lj, lk + 1);

        auto fetch_prim = [&](int qi, int qj, int qk) {
            int qt = (qi >> 3) + (qj >> 3) * ntx + (qk >> 3) * ntx * nty;
            int qc = (qi & 7) + ((qj & 7) << 3) + ((qk & 7) << 6);
            const auto& st = sp_pool[static_cast<size_t>(qt)];
            CellState3D<true> s{};
            s.rho = static_cast<Real>(st.rho[qc]);
            s.ux  = static_cast<Real>(st.ux[qc]);
            s.uy  = static_cast<Real>(st.uy[qc]);
            s.uz  = static_cast<Real>(st.uz[qc]);
            s.p   = static_cast<Real>(st.p[qc]);
            if constexpr (IsMultiMaterial) {
                s.alpha1 = static_cast<Real>(st.alpha1[qc]);
                s.alpha2 = static_cast<Real>(st.alpha2[qc]);
                s.arho1  = static_cast<Real>(st.arho1[qc]);
                s.arho2  = static_cast<Real>(st.arho2[qc]);
            }
            return s;
        };

        const CellState3D<true> sXM = ok_x ? fetch_prim(li - 1, lj, lk) : out;
        const CellState3D<true> sXP = ok_x ? fetch_prim(li + 1, lj, lk) : out;
        const CellState3D<true> sYM = ok_y ? fetch_prim(li, lj - 1, lk) : out;
        const CellState3D<true> sYP = ok_y ? fetch_prim(li, lj + 1, lk) : out;
        const CellState3D<true> sZM = ok_z ? fetch_prim(li, lj, lk - 1) : out;
        const CellState3D<true> sZP = ok_z ? fetch_prim(li, lj, lk + 1) : out;

        const double p_floor = patches_[0]->isWaterTait() ? patches_[0]->getTaitParams().p_cav : 1.0e-7;
        bool used_hydro_subcell = false;
        if (patches_[0]->getStratifiedParams().enabled) {
            double rho0_C = 0.0, p0_C = 0.0, rho0_M = 0.0, p0_M = 0.0, rho0_P = 0.0, p0_P = 0.0, rho0_Q = 0.0, p0_Q = 0.0;
            int zId_C = 0, zId_M = 0, zId_P = 0, zId_Q = 0;
            evalHydrostaticRef(zc,          rho0_C, p0_C, zId_C);
            evalHydrostaticRef(zc - sm.dx,  rho0_M, p0_M, zId_M);
            evalHydrostaticRef(zc + sm.dx,  rho0_P, p0_P, zId_P);
            evalHydrostaticRef(z,           rho0_Q, p0_Q, zId_Q);
            if (zId_Q == zId_C && (out.alpha1 + out.alpha2) < 1.0e-4) {
                const bool same_z = ok_z && (zId_M == zId_C) && (zId_P == zId_C);
                const double drho_C = out.rho - rho0_C;
                const double dp_C   = out.p   - p0_C;
                const double drho_q = drho_C +
                    rx * mc_slope(ok_x, sXM.rho - rho0_C, drho_C, sXP.rho - rho0_C) +
                    ry * mc_slope(ok_y, sYM.rho - rho0_C, drho_C, sYP.rho - rho0_C) +
                    rz * mc_slope(same_z, sZM.rho - rho0_M, drho_C, sZP.rho - rho0_P);
                const double dp_q = dp_C +
                    rx * mc_slope(ok_x, sXM.p - p0_C, dp_C, sXP.p - p0_C) +
                    ry * mc_slope(ok_y, sYM.p - p0_C, dp_C, sYP.p - p0_C) +
                    rz * mc_slope(same_z, sZM.p - p0_M, dp_C, sZP.p - p0_P);
                out.rho = std::max(1.0e-7, rho0_Q + drho_q);
                out.p   = std::max(p_floor, p0_Q + dp_q);
                used_hydro_subcell = true;
            }
        }
        if (!used_hydro_subcell) {
            out.rho = std::max(1.0e-7, out.rho +
                rx * mc_slope(ok_x, sXM.rho, out.rho, sXP.rho) +
                ry * mc_slope(ok_y, sYM.rho, out.rho, sYP.rho) +
                rz * mc_slope(ok_z, sZM.rho, out.rho, sZP.rho));
            out.p = std::max(p_floor, out.p +
                rx * mc_slope(ok_x, sXM.p, out.p, sXP.p) +
                ry * mc_slope(ok_y, sYM.p, out.p, sYP.p) +
                rz * mc_slope(ok_z, sZM.p, out.p, sZP.p));
        }
        out.ux = out.ux +
            rx * mc_slope(ok_x, sXM.ux, out.ux, sXP.ux) +
            ry * mc_slope(ok_y, sYM.ux, out.ux, sYP.ux) +
            rz * mc_slope(ok_z, sZM.ux, out.ux, sZP.ux);
        out.uy = out.uy +
            rx * mc_slope(ok_x, sXM.uy, out.uy, sXP.uy) +
            ry * mc_slope(ok_y, sYM.uy, out.uy, sYP.uy) +
            rz * mc_slope(ok_z, sZM.uy, out.uy, sZP.uy);
        out.uz = out.uz +
            rx * mc_slope(ok_x, sXM.uz, out.uz, sXP.uz) +
            ry * mc_slope(ok_y, sYM.uz, out.uz, sYP.uz) +
            rz * mc_slope(ok_z, sZM.uz, out.uz, sZP.uz);

        if constexpr (IsMultiMaterial) {
            out.alpha1 = std::clamp(out.alpha1 +
                rx * mc_slope(ok_x, sXM.alpha1, out.alpha1, sXP.alpha1) +
                ry * mc_slope(ok_y, sYM.alpha1, out.alpha1, sYP.alpha1) +
                rz * mc_slope(ok_z, sZM.alpha1, out.alpha1, sZP.alpha1), 0.0, 1.0);
            out.alpha2 = std::clamp(out.alpha2 +
                rx * mc_slope(ok_x, sXM.alpha2, out.alpha2, sXP.alpha2) +
                ry * mc_slope(ok_y, sYM.alpha2, out.alpha2, sYP.alpha2) +
                rz * mc_slope(ok_z, sZM.alpha2, out.alpha2, sZP.alpha2), 0.0, 1.0 - out.alpha1);
            out.arho1 = std::clamp(out.arho1 +
                rx * mc_slope(ok_x, sXM.arho1, out.arho1, sXP.arho1) +
                ry * mc_slope(ok_y, sYM.arho1, out.arho1, sYP.arho1) +
                rz * mc_slope(ok_z, sZM.arho1, out.arho1, sZP.arho1), 0.0, out.rho);
            out.arho2 = std::clamp(out.arho2 +
                rx * mc_slope(ok_x, sXM.arho2, out.arho2, sXP.arho2) +
                ry * mc_slope(ok_y, sYM.arho2, out.arho2, sYP.arho2) +
                rz * mc_slope(ok_z, sZM.arho2, out.arho2, sZP.arho2), 0.0, out.rho - out.arho1);
        }
        out.E = evalTotalEnergyFromPrim(out.rho, out.ux, out.uy, out.uz, out.p,
                                        out.alpha1, out.alpha2, out.arho1, out.arho2, z);
        return out;
    }

    HierarchyRuntimeStats3D getHierarchyStats() const override {
        HierarchyRuntimeStats3D st{};
        st.num_patches = static_cast<int>(plan_.patches.size());
        st.max_level = plan_.max_level;
        uint64_t alloc_cells = 0ULL;
        uint64_t leaf_cells = 0ULL;
        uint64_t max_cum_r = 1ULL;
        for (const auto& p : plan_.patches) {
            alloc_cells += static_cast<uint64_t>(p.nx_tot) * static_cast<uint64_t>(p.ny_tot) * static_cast<uint64_t>(p.nz_tot);
            leaf_cells  += p.global_box.volume();
            if (p.parent_patch_index >= 0) {
                uint64_t covered_parent = p.parent_global_box.volume();
                if (leaf_cells >= covered_parent) leaf_cells -= covered_parent;
            }
            max_cum_r = std::max(max_cum_r, p.cumulative_ratio);
        }
        const uint64_t root_vol = static_cast<uint64_t>(root_nx_) * static_cast<uint64_t>(root_ny_) * static_cast<uint64_t>(root_nz_);
        const uint64_t equiv_cells = root_vol * max_cum_r * max_cum_r * max_cum_r;
        st.total_allocated_cells = alloc_cells;
        st.total_uncovered_leaf_cells = leaf_cells;
        st.equivalent_uniform_cells = equiv_cells;
        st.memory_compression_ratio = (alloc_cells > 0ULL)
            ? (static_cast<double>(equiv_cells) / static_cast<double>(alloc_cells))
            : 1.0;
        st.per_level_compute_ms = per_level_compute_ms_;
        return st;
    }

    bool hasLoadedGeometryForAllPatches() const override {
        for (const auto& p : patches_) {
            if (!p->hasLoadedGeometry()) return false;
        }
        return !patches_.empty();
    }

    void setRequireGeometryGuard(bool require_geom) override {
        require_geometry_guard_ = require_geom;
    }

    std::vector<ObstacleFace> extractCompositeObstacleFaces(std::vector<int>* out_face_levels) const override {
        std::vector<ObstacleFace> composite;
        if (out_face_levels) out_face_levels->clear();
        if (patches_.empty()) return composite;

        const double dx_finest = plan_.patches.back().dx;
        const double quant_step = 0.25 * dx_finest;
        using QuantKey = std::tuple<int64_t, int64_t, int64_t>;
        std::set<QuantKey> seen_centroids;

        // Traverse finest level to coarsest so fine boundary faces take precedence on coarse-fine seams
        for (int p_idx = static_cast<int>(patches_.size()) - 1; p_idx >= 0; --p_idx) {
            const auto& sm = plan_.patches[static_cast<size_t>(p_idx)];
            const auto& eng = *patches_[static_cast<size_t>(p_idx)];
            const auto& geom = eng.getGeomPool();
            if (geom.empty()) continue;

            const int G = sm.ghost_margin;
            const int ntx = eng.getNTilesX();
            const int nty = eng.getNTilesY();
            const auto& cov = patch_covered_cells_[static_cast<size_t>(p_idx)];

            auto is_solid_local = [&](int li, int lj, int lk) -> bool {
                if (li < 0 || li >= sm.nx_tot || lj < 0 || lj >= sm.ny_tot || lk < 0 || lk >= sm.nz_tot) return false;
                int t = (li >> 3) + (lj >> 3) * ntx + (lk >> 3) * ntx * nty;
                int c = (li & 7) + ((lj & 7) << 3) + ((lk & 7) << 6);
                return geom[static_cast<size_t>(t)].cells[c].is_boundary != 0;
            };

            auto is_neighbor_covered_or_outside = [&](int nli, int nlj, int nlk) -> bool {
                int64_t fgi = sm.global_box.i0 + static_cast<int64_t>(nli - G);
                int64_t fgj = sm.global_box.j0 + static_cast<int64_t>(nlj - G);
                int64_t fgk = sm.global_box.k0 + static_cast<int64_t>(nlk - G);
                int64_t dom_nx = static_cast<int64_t>(root_nx_) * static_cast<int64_t>(sm.cumulative_ratio);
                int64_t dom_ny = static_cast<int64_t>(root_ny_) * static_cast<int64_t>(sm.cumulative_ratio);
                int64_t dom_nz = static_cast<int64_t>(root_nz_) * static_cast<int64_t>(sm.cumulative_ratio);
                if (fgi < 0 || fgi >= dom_nx || fgj < 0 || fgj >= dom_ny || fgk < 0 || fgk >= dom_nz) {
                    return true; // Do not emit obstacle faces on outer domain bounds
                }
                if (nli >= G && nli < G + sm.nx_int &&
                    nlj >= G && nlj < G + sm.ny_int &&
                    nlk >= G && nlk < G + sm.nz_int) {
                    int nt = (nli >> 3) + (nlj >> 3) * ntx + (nlk >> 3) * ntx * nty;
                    int nc = (nli & 7) + ((nlj & 7) << 3) + ((nlk & 7) << 6);
                    if (!cov.empty() && cov[static_cast<size_t>(nt) * TILE_CELLS_3D + nc]) {
                        return true; // Finer patch owns the fluid-solid boundary inside its interior
                    }
                }
                return false;
            };

            auto try_push_face = [&](const ObstacleFace& fc) {
                const double cx = 0.25 * (static_cast<double>(fc.px[0]) + fc.px[1] + fc.px[2] + fc.px[3]);
                const double cy = 0.25 * (static_cast<double>(fc.py[0]) + fc.py[1] + fc.py[2] + fc.py[3]);
                const double cz = 0.25 * (static_cast<double>(fc.pz[0]) + fc.pz[1] + fc.pz[2] + fc.pz[3]);
                const QuantKey key{
                    static_cast<int64_t>(std::llround(cx / quant_step)),
                    static_cast<int64_t>(std::llround(cy / quant_step)),
                    static_cast<int64_t>(std::llround(cz / quant_step))
                };
                if (seen_centroids.insert(key).second) {
                    composite.push_back(fc);
                    if (out_face_levels) out_face_levels->push_back(sm.level);
                }
            };

            for (int lk = G; lk < G + sm.nz_int; ++lk) {
                for (int lj = G; lj < G + sm.ny_int; ++lj) {
                    for (int li = G; li < G + sm.nx_int; ++li) {
                        int t = (li >> 3) + (lj >> 3) * ntx + (lk >> 3) * ntx * nty;
                        int c = (li & 7) + ((lj & 7) << 3) + ((lk & 7) << 6);
                        if (!cov.empty() && cov[static_cast<size_t>(t) * TILE_CELLS_3D + c]) continue;
                        if (geom[static_cast<size_t>(t)].cells[c].is_boundary) continue;

                        const float x0 = static_cast<float>(sm.xmin_alloc + li * sm.dx);
                        const float x1 = static_cast<float>(sm.xmin_alloc + (li + 1) * sm.dx);
                        const float y0 = static_cast<float>(sm.ymin_alloc + lj * sm.dx);
                        const float y1 = static_cast<float>(sm.ymin_alloc + (lj + 1) * sm.dx);
                        const float z0 = static_cast<float>(sm.zmin_alloc + lk * sm.dx);
                        const float z1 = static_cast<float>(sm.zmin_alloc + (lk + 1) * sm.dx);

                        if (!is_neighbor_covered_or_outside(li - 1, lj, lk) && is_solid_local(li - 1, lj, lk)) {
                            ObstacleFace face{};
                            face.gx_fluid = li; face.gy_fluid = lj; face.gz_fluid = lk;
                            face.px[0] = x0; face.px[1] = x0; face.px[2] = x0; face.px[3] = x0;
                            face.py[0] = y0; face.py[1] = y0; face.py[2] = y1; face.py[3] = y1;
                            face.pz[0] = z0; face.pz[1] = z1; face.pz[2] = z1; face.pz[3] = z0;
                            try_push_face(face);
                        }
                        if (!is_neighbor_covered_or_outside(li + 1, lj, lk) && is_solid_local(li + 1, lj, lk)) {
                            ObstacleFace face{};
                            face.gx_fluid = li; face.gy_fluid = lj; face.gz_fluid = lk;
                            face.px[0] = x1; face.px[1] = x1; face.px[2] = x1; face.px[3] = x1;
                            face.py[0] = y0; face.py[1] = y1; face.py[2] = y1; face.py[3] = y0;
                            face.pz[0] = z0; face.pz[1] = z0; face.pz[2] = z1; face.pz[3] = z1;
                            try_push_face(face);
                        }
                        if (!is_neighbor_covered_or_outside(li, lj - 1, lk) && is_solid_local(li, lj - 1, lk)) {
                            ObstacleFace face{};
                            face.gx_fluid = li; face.gy_fluid = lj; face.gz_fluid = lk;
                            face.px[0] = x0; face.px[1] = x1; face.px[2] = x1; face.px[3] = x0;
                            face.py[0] = y0; face.py[1] = y0; face.py[2] = y0; face.py[3] = y0;
                            face.pz[0] = z0; face.pz[1] = z0; face.pz[2] = z1; face.pz[3] = z1;
                            try_push_face(face);
                        }
                        if (!is_neighbor_covered_or_outside(li, lj + 1, lk) && is_solid_local(li, lj + 1, lk)) {
                            ObstacleFace face{};
                            face.gx_fluid = li; face.gy_fluid = lj; face.gz_fluid = lk;
                            face.px[0] = x0; face.px[1] = x0; face.px[2] = x1; face.px[3] = x1;
                            face.py[0] = y1; face.py[1] = y1; face.py[2] = y1; face.py[3] = y1;
                            face.pz[0] = z0; face.pz[1] = z1; face.pz[2] = z1; face.pz[3] = z0;
                            try_push_face(face);
                        }
                        if (!is_neighbor_covered_or_outside(li, lj, lk - 1) && is_solid_local(li, lj, lk - 1)) {
                            ObstacleFace face{};
                            face.gx_fluid = li; face.gy_fluid = lj; face.gz_fluid = lk;
                            face.px[0] = x0; face.px[1] = x0; face.px[2] = x1; face.px[3] = x1;
                            face.py[0] = y0; face.py[1] = y1; face.py[2] = y1; face.py[3] = y0;
                            face.pz[0] = z0; face.pz[1] = z0; face.pz[2] = z0; face.pz[3] = z0;
                            try_push_face(face);
                        }
                        if (!is_neighbor_covered_or_outside(li, lj, lk + 1) && is_solid_local(li, lj, lk + 1)) {
                            ObstacleFace face{};
                            face.gx_fluid = li; face.gy_fluid = lj; face.gz_fluid = lk;
                            face.px[0] = x0; face.px[1] = x1; face.px[2] = x1; face.px[3] = x0;
                            face.py[0] = y0; face.py[1] = y0; face.py[2] = y1; face.py[3] = y1;
                            face.pz[0] = z1; face.pz[1] = z1; face.pz[2] = z1; face.pz[3] = z1;
                            try_push_face(face);
                        }
                    }
                }
            }

            // Coarse-fine flush solid walls: when an uncovered solid cell on a child patch boundary
            // faces an uncovered coarser fluid cell outside this patch, emit the fine-scale ObstacleFace.
            if (sm.level > 0) {
                const double dom_xmax = root_xmin_ + static_cast<double>(root_nx_) * root_dx_;
                const double dom_ymax = root_ymin_ + static_cast<double>(root_ny_) * root_dx_;
                const double dom_zmax = root_zmin_ + static_cast<double>(root_nz_) * root_dx_;

                auto is_exterior_coarser_fluid = [&](int nli, int nlj, int nlk) -> bool {
                    const double xw = sm.xmin_alloc + (static_cast<double>(nli) + 0.5) * sm.dx;
                    const double yw = sm.ymin_alloc + (static_cast<double>(nlj) + 0.5) * sm.dx;
                    const double zw = sm.zmin_alloc + (static_cast<double>(nlk) + 0.5) * sm.dx;
                    if (xw <= root_xmin_ || xw >= dom_xmax ||
                        yw <= root_ymin_ || yw >= dom_ymax ||
                        zw <= root_zmin_ || zw >= dom_zmax) {
                        return false;
                    }
                    const int owner_out = resolveDeepestPatchAtPoint(xw, yw, zw);
                    if (owner_out < 0 || plan_.patches[static_cast<size_t>(owner_out)].level >= sm.level) {
                        return false;
                    }
                    const auto& o_sm = plan_.patches[static_cast<size_t>(owner_out)];
                    const auto& o_eng = *patches_[static_cast<size_t>(owner_out)];
                    const auto& o_geom = o_eng.getGeomPool();
                    if (o_geom.empty()) return true;
                    const int Go = o_sm.ghost_margin;
                    const int oli = std::clamp(static_cast<int>(std::floor((xw - o_sm.xmin_int) / o_sm.dx)) + Go, Go, Go + o_sm.nx_int - 1);
                    const int olj = std::clamp(static_cast<int>(std::floor((yw - o_sm.ymin_int) / o_sm.dx)) + Go, Go, Go + o_sm.ny_int - 1);
                    const int olk = std::clamp(static_cast<int>(std::floor((zw - o_sm.zmin_int) / o_sm.dx)) + Go, Go, Go + o_sm.nz_int - 1);
                    const int ot = (oli >> 3) + (olj >> 3) * o_eng.getNTilesX() + (olk >> 3) * o_eng.getNTilesX() * o_eng.getNTilesY();
                    const int oc = (oli & 7) + ((olj & 7) << 3) + ((olk & 7) << 6);
                    return o_geom[static_cast<size_t>(ot)].cells[oc].is_boundary == 0;
                };

                for (int lk = G; lk < G + sm.nz_int; ++lk) {
                    for (int lj = G; lj < G + sm.ny_int; ++lj) {
                        for (int li = G; li < G + sm.nx_int; ++li) {
                            const bool on_bdy =
                                (li == G) || (li == G + sm.nx_int - 1) ||
                                (lj == G) || (lj == G + sm.ny_int - 1) ||
                                (lk == G) || (lk == G + sm.nz_int - 1);
                            if (!on_bdy) continue;
                            const int t = (li >> 3) + (lj >> 3) * ntx + (lk >> 3) * ntx * nty;
                            const int c = (li & 7) + ((lj & 7) << 3) + ((lk & 7) << 6);
                            if (!cov.empty() && cov[static_cast<size_t>(t) * TILE_CELLS_3D + c]) continue;
                            if (!geom[static_cast<size_t>(t)].cells[c].is_boundary) continue;

                            const float x0 = static_cast<float>(sm.xmin_alloc + li * sm.dx);
                            const float x1 = static_cast<float>(sm.xmin_alloc + (li + 1) * sm.dx);
                            const float y0 = static_cast<float>(sm.ymin_alloc + lj * sm.dx);
                            const float y1 = static_cast<float>(sm.ymin_alloc + (lj + 1) * sm.dx);
                            const float z0 = static_cast<float>(sm.zmin_alloc + lk * sm.dx);
                            const float z1 = static_cast<float>(sm.zmin_alloc + (lk + 1) * sm.dx);

                            if (li == G && is_exterior_coarser_fluid(li - 1, lj, lk)) {
                                ObstacleFace face{};
                                face.gx_fluid = li - 1; face.gy_fluid = lj; face.gz_fluid = lk;
                                face.px[0] = x0; face.px[1] = x0; face.px[2] = x0; face.px[3] = x0;
                                face.py[0] = y0; face.py[1] = y1; face.py[2] = y1; face.py[3] = y0;
                                face.pz[0] = z0; face.pz[1] = z0; face.pz[2] = z1; face.pz[3] = z1;
                                try_push_face(face);
                            }
                            if (li == G + sm.nx_int - 1 && is_exterior_coarser_fluid(li + 1, lj, lk)) {
                                ObstacleFace face{};
                                face.gx_fluid = li + 1; face.gy_fluid = lj; face.gz_fluid = lk;
                                face.px[0] = x1; face.px[1] = x1; face.px[2] = x1; face.px[3] = x1;
                                face.py[0] = y0; face.py[1] = y0; face.py[2] = y1; face.py[3] = y1;
                                face.pz[0] = z0; face.pz[1] = z1; face.pz[2] = z1; face.pz[3] = z0;
                                try_push_face(face);
                            }
                            if (lj == G && is_exterior_coarser_fluid(li, lj - 1, lk)) {
                                ObstacleFace face{};
                                face.gx_fluid = li; face.gy_fluid = lj - 1; face.gz_fluid = lk;
                                face.px[0] = x0; face.px[1] = x0; face.px[2] = x1; face.px[3] = x1;
                                face.py[0] = y0; face.py[1] = y0; face.py[2] = y0; face.py[3] = y0;
                                face.pz[0] = z0; face.pz[1] = z1; face.pz[2] = z1; face.pz[3] = z0;
                                try_push_face(face);
                            }
                            if (lj == G + sm.ny_int - 1 && is_exterior_coarser_fluid(li, lj + 1, lk)) {
                                ObstacleFace face{};
                                face.gx_fluid = li; face.gy_fluid = lj + 1; face.gz_fluid = lk;
                                face.px[0] = x0; face.px[1] = x1; face.px[2] = x1; face.px[3] = x0;
                                face.py[0] = y1; face.py[1] = y1; face.py[2] = y1; face.py[3] = y1;
                                face.pz[0] = z0; face.pz[1] = z0; face.pz[2] = z1; face.pz[3] = z1;
                                try_push_face(face);
                            }
                            if (lk == G && is_exterior_coarser_fluid(li, lj, lk - 1)) {
                                ObstacleFace face{};
                                face.gx_fluid = li; face.gy_fluid = lj; face.gz_fluid = lk - 1;
                                face.px[0] = x0; face.px[1] = x1; face.px[2] = x1; face.px[3] = x0;
                                face.py[0] = y0; face.py[1] = y0; face.py[2] = y1; face.py[3] = y1;
                                face.pz[0] = z0; face.pz[1] = z0; face.pz[2] = z0; face.pz[3] = z0;
                                try_push_face(face);
                            }
                            if (lk == G + sm.nz_int - 1 && is_exterior_coarser_fluid(li, lj, lk + 1)) {
                                ObstacleFace face{};
                                face.gx_fluid = li; face.gy_fluid = lj; face.gz_fluid = lk + 1;
                                face.px[0] = x0; face.px[1] = x0; face.px[2] = x1; face.px[3] = x1;
                                face.py[0] = y0; face.py[1] = y1; face.py[2] = y1; face.py[3] = y0;
                                face.pz[0] = z1; face.pz[1] = z1; face.pz[2] = z1; face.pz[3] = z1;
                                try_push_face(face);
                            }
                        }
                    }
                }
            }
        }
        return composite;
    }

    // -------------------------------------------------------------------------
    // CFDSolver3D configuration & initialization overrides
    // -------------------------------------------------------------------------
    void setInitialCondition(const Charge3DParams& charge, const MultiMat::MaterialSet& materials, double ambient_rho, double ambient_p) override {
        charge_radius = charge.radius;
        for (auto& p : patches_) {
            p->setChargeRadius(charge.radius);
            p->setInitialCondition(charge, materials, ambient_rho, ambient_p);
        }
        if (plan_.max_level > 0) {
            finalizeCompositeInitialization(charge.radius > 0.0 || charge.lx > 0.0);
        }
    }

    void setStratifiedInitialCondition(const Charge3DParams& charge, const MultiMat::MaterialSet& materials, const Stratified3DParams& strat) override {
        charge_radius = charge.radius;
        Stratified3DParams strat_world = strat;
        strat_world.enabled = true;
        if (strat.seabed_surface_z > root_zmin_ + 1.0e-12) {
            int gz_seabed = std::max(1, static_cast<int>(std::round((strat.seabed_surface_z - root_zmin_) / root_dx_)));
            strat_world.seabed_surface_z = root_zmin_ + static_cast<double>(gz_seabed) * root_dx_;
        }
        // Temporarily mark root patch with ghost_margin=0 already; strat_world.seabed_surface_z is already world-snapped
        for (auto& p : patches_) {
            p->setChargeRadius(charge.radius);
            p->setStratifiedInitialCondition(charge, materials, strat_world);
        }
        if (plan_.max_level > 0) {
            finalizeCompositeInitialization(true);
        }
    }

    void setAcousticWavePacket(double x0, double sigma, double delta_p, double ambient_rho, double ambient_p) override {
        charge_radius = sigma;
        for (auto& p : patches_) {
            p->setAcousticWavePacket(x0, sigma, delta_p, ambient_rho, ambient_p);
        }
        if (plan_.max_level > 0) {
            finalizeCompositeInitialization(true);
        }
    }

    void setGravity(double gx, double gy, double gz) override {
        for (auto& p : patches_) p->setGravity(gx, gy, gz);
    }

    void setDetonatorLocation(double x, double y, double z, double start_time = 0.0) override {
        for (auto& p : patches_) p->setDetonatorLocation(x, y, z, start_time);
    }

    void setBoundaryConditions(BCType3D xmin, BCType3D xmax, BCType3D ymin, BCType3D ymax, BCType3D zmin, BCType3D zmax) override {
        root_bcs_ = {xmin, xmax, ymin, ymax, zmin, zmax};
        applyPatchBoundaryConditions();
    }

    void setFluxScheme(const std::string& scheme_name) override {
        for (auto& p : patches_) p->setFluxScheme(scheme_name);
    }

    void setSpaceTimeScheme(SpaceTimeScheme3D scheme) override {
        scheme_ = scheme;
        if (scheme == SpaceTimeScheme3D::ADER_3 && plan_.ghost_margin < 4 && current_time_ == 0.0) {
            buildAndAllocateAll(4);
            return;
        }
        for (auto& p : patches_) p->setSpaceTimeScheme(scheme);
    }

    SpaceTimeScheme3D getSpaceTimeScheme() const override { return scheme_; }

    void setSpatialOrder(int order) override {
        for (auto& p : patches_) p->setSpatialOrder(order);
    }

    void setTemporalOrder(int order) override {
        for (auto& p : patches_) p->setTemporalOrder(order);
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
    }

    void setIdealGas(bool val) override {
        for (auto& p : patches_) p->setIdealGas(val);
    }

    bool isWaterTait() const override { return patches_[0]->isWaterTait(); }
    void setWaterTait(bool val) override {
        for (auto& p : patches_) p->setWaterTait(val);
    }

    const TaitEOSParams& getTaitParams() const override { return patches_[0]->getTaitParams(); }
    void setTaitParams(const TaitEOSParams& tp) override {
        for (auto& p : patches_) p->setTaitParams(tp);
    }

    void setMaterialParameters(const MultiMat::MaterialSet& materials) override {
        MultiMat::MaterialSet m = materials;
        MultiMat::initializePrecalculatedTerms(m);
        for (auto& p : patches_) p->setMaterialParameters(m);
    }

    const MultiMat::MaterialSet& getMaterialParameters() const override {
        return patches_[0]->getMaterialParameters();
    }

    double getAmbientP() const override { return patches_[0]->getAmbientP(); }
    double getAmbientRho() const override { return patches_[0]->getAmbientRho(); }
    void setAmbientState(double rho, double p) override {
        for (auto& patch : patches_) patch->setAmbientState(rho, p);
    }

    void setTime(double t) override {
        current_time_ = t;
        for (auto& p : patches_) p->setTime(t);
    }

    double getTime() const override { return current_time_; }
    int getNx() const override { return root_nx_; }
    int getNy() const override { return root_ny_; }
    int getNz() const override { return root_nz_; }
    double getXMin() const override { return root_xmin_; }
    double getYMin() const override { return root_ymin_; }
    double getZMin() const override { return root_zmin_; }
    double getCellSize() const override { return root_dx_; }
    bool is_terminated() const override { return terminated_; }
    double getGamma() const override { return patches_[0]->getGamma(); }
    bool isIdealGas() const override { return patches_[0]->isIdealGas(); }
    bool isMultiMaterial() const override { return IsMultiMaterial; }
    bool isDoublePrecision() const override { return std::is_same<RealType, double>::value; }

    // -------------------------------------------------------------------------
    // Time step & CFL computation
    // -------------------------------------------------------------------------
    double computeStepSize(double cfl = 0.6) const override {
        if (plan_.max_level == 0) {
            return patches_[0]->computeStepSize(cfl);
        }
        synchronizeActiveCollarTilesConstSafe();
        double dt_root_min = 1.0e30;
        for (size_t p_idx = 0; p_idx < patches_.size(); ++p_idx) {
            const auto& sm = plan_.patches[p_idx];
            const double dt_patch = patches_[p_idx]->computeStepSize(cfl);
            const double dt_equiv_root = dt_patch * static_cast<double>(sm.cumulative_ratio);
            if (dt_equiv_root < dt_root_min) {
                dt_root_min = dt_equiv_root;
            }
        }
        return std::max(1.0e-11, dt_root_min);
    }

    void step(double dt) override {
        if (require_geometry_guard_ && !hasLoadedGeometryForAllPatches()) {
            throw std::runtime_error(
                "NestedCFDSolver3D fail-loud geometry guard: obstacle geometry is required but one or more patches lack voxelized GeometryTile3D data.");
        }
        if (terminated_ || (cancel_flag_ && cancel_flag_->load(std::memory_order_relaxed))) {
            return;
        }

        std::fill(per_level_compute_ms_.begin(), per_level_compute_ms_.end(), 0.0);
        if (plan_.max_level == 0) {
            const auto t0 = std::chrono::steady_clock::now();
            patches_[0]->step(dt);
            const auto t1 = std::chrono::steady_clock::now();
            per_level_compute_ms_[0] += std::chrono::duration<double, std::milli>(t1 - t0).count();
            current_time_ = patches_[0]->getTime();
            if (patches_[0]->is_terminated()) {
                terminated_ = true;
            }
            return;
        }
        synchronizeActiveCollarTiles();

        advanceSubcycleGroup(0, dt, 1.0);

        current_time_ += dt;
        for (auto& p : patches_) {
            p->setTime(current_time_);
            if (p->is_terminated()) {
                terminated_ = true;
            }
        }
    }

    // -------------------------------------------------------------------------
    // Geometry & Immersed Boundary voxelization across all patches
    // -------------------------------------------------------------------------
    void setGeometry(
        const std::string& stl_filepath,
        const std::string& geometry_hash,
        const std::string& voxelization_method,
        const std::atomic<bool>* terminate_flag = nullptr,
        std::function<void(double)> progress_callback = nullptr
    ) override {
        for (size_t p_idx = 0; p_idx < patches_.size(); ++p_idx) {
            if (terminate_flag && terminate_flag->load()) return;
            const auto& sm = plan_.patches[p_idx];
            auto& eng = *patches_[p_idx];
            voxelize_patch_stl(
                stl_filepath, geometry_hash, voxelization_method,
                eng.getGeomPool(),
                sm.nx_tot, sm.ny_tot, sm.nz_tot,
                sm.global_box.i0 - static_cast<int64_t>(sm.ghost_margin),
                sm.global_box.j0 - static_cast<int64_t>(sm.ghost_margin),
                sm.global_box.k0 - static_cast<int64_t>(sm.ghost_margin),
                sm.dx,
                root_xmin_, root_ymin_, root_zmin_,
                eng.getNTilesX(), eng.getNTilesY(), eng.getNTilesZ(),
                terminate_flag
            );
            eng.setHasLoadedGeometry(true);
            eng.rebuildActiveTileIndexFromFlags();
            if (progress_callback) {
                progress_callback(static_cast<double>(p_idx + 1) / static_cast<double>(patches_.size()));
            }
        }
        refreshSolidFluxRegisterMasks();
        composite_obstacle_faces_ = extractCompositeObstacleFaces(nullptr);
    }

    void setGeometryTriangles(
        const std::vector<Triangle>& triangles,
        const std::string& geometry_hash,
        const std::string& voxelization_method,
        const std::atomic<bool>* terminate_flag = nullptr,
        std::function<void(double)> progress_callback = nullptr
    ) override {
        for (size_t p_idx = 0; p_idx < patches_.size(); ++p_idx) {
            if (terminate_flag && terminate_flag->load()) return;
            const auto& sm = plan_.patches[p_idx];
            auto& eng = *patches_[p_idx];
            voxelize_patch_geometry(
                triangles, geometry_hash, voxelization_method,
                eng.getGeomPool(),
                sm.nx_tot, sm.ny_tot, sm.nz_tot,
                sm.global_box.i0 - static_cast<int64_t>(sm.ghost_margin),
                sm.global_box.j0 - static_cast<int64_t>(sm.ghost_margin),
                sm.global_box.k0 - static_cast<int64_t>(sm.ghost_margin),
                sm.dx,
                root_xmin_, root_ymin_, root_zmin_,
                eng.getNTilesX(), eng.getNTilesY(), eng.getNTilesZ(),
                terminate_flag
            );
            eng.setHasLoadedGeometry(true);
            eng.rebuildActiveTileIndexFromFlags();
            if (progress_callback) {
                progress_callback(static_cast<double>(p_idx + 1) / static_cast<double>(patches_.size()));
            }
        }
        refreshSolidFluxRegisterMasks();
        composite_obstacle_faces_ = extractCompositeObstacleFaces(nullptr);
    }

    void uploadObstacleFaces(const std::vector<ObstacleFace>& faces) override {
        composite_obstacle_faces_ = faces;
        patches_[0]->uploadObstacleFaces(faces);
    }

    // -------------------------------------------------------------------------
    // Cell-by-cell initialization & Remapping
    // -------------------------------------------------------------------------
    void setCellStateMulti(int i, int j, int k, const CellState3D<true>& s) override {
        patches_[0]->setCellStateMulti(i, j, k, s);
        propagateRootCellToDescendantsMulti(i, j, k, s);
    }

    void setCellStateIdeal(int i, int j, int k, const CellState3D<false>& s) override {
        patches_[0]->setCellStateIdeal(i, j, k, s);
        propagateRootCellToDescendantsIdeal(i, j, k, s);
    }

    void commitStates() override {
        for (auto& p : patches_) {
            p->commitStates();
            p->syncConservativeFromPrimitiveAll();
        }
        finalizeCompositeInitialization(true);
    }

    void initializeFrom1D(const std::vector<double>& r_1d, const std::vector<MultiMaterialState>& states_1d,
                          double x_expl, double y_expl, double z_expl, double R_remap) override {
        for (auto& p : patches_) {
            p->initializeFrom1D(r_1d, states_1d, x_expl, y_expl, z_expl, R_remap);
        }
        current_time_ = 0.0;
        finalizeCompositeInitialization(true);
    }

    void initializeFrom2D(int nr, int nz_2d, double dr, double dz_2d, const std::vector<State2D>& states_2d,
                          double x_expl, double y_expl, double z_expl, double R_remap, double source_explosive_z = 0.0) override {
        for (auto& p : patches_) {
            p->initializeFrom2D(nr, nz_2d, dr, dz_2d, states_2d, x_expl, y_expl, z_expl, R_remap, source_explosive_z);
        }
        current_time_ = 0.0;
        finalizeCompositeInitialization(true);
    }

    void initializeFrom3D(const CFDBulkSnapshot3D& src, double x_expl, double y_expl, double z_expl,
                          double R_remap, double src_x_expl, double src_y_expl, double src_z_expl) override {
        for (auto& p : patches_) {
            p->initializeFrom3D(src, x_expl, y_expl, z_expl, R_remap, src_x_expl, src_y_expl, src_z_expl);
        }
        current_time_ = 0.0;
        finalizeCompositeInitialization(true);
    }

    // -------------------------------------------------------------------------
    // Conservation Ledgers, Gauges, Slices & Surface Sampling
    // -------------------------------------------------------------------------
    CFDFluidLedger3D getFluidLedger() const override {
        CFDFluidLedger3D total{};
        total.valid = true;
        for (const auto& p : patches_) {
            const CFDFluidLedger3D sub = p->getFluidLedger();
            if (!sub.valid) {
                total.valid = false;
                return total;
            }
            total.mass += sub.mass;
            total.momentum[0] += sub.momentum[0];
            total.momentum[1] += sub.momentum[1];
            total.momentum[2] += sub.momentum[2];
            total.energy += sub.energy;
            total.jwl_mass += sub.jwl_mass;
            total.fluid_volume += sub.fluid_volume;
            total.fluid_cells += sub.fluid_cells;
        }
        return total;
    }

    std::pair<double, double> getConservationTotals() const override {
        const CFDFluidLedger3D led = getFluidLedger();
        return {led.mass, led.energy};
    }

    std::vector<float> sampleGauge(const Gauge3D& gauge) const override {
        const int p_idx = resolveDeepestPatchAtPoint(gauge.x, gauge.y, gauge.z);
        return patches_[static_cast<size_t>(p_idx)]->sampleGauge(gauge);
    }

    void setGauges(const std::vector<Gauge3D>& gauges) override {
        gauges_ = gauges;
        gauge_times_.clear();
        gauge_values_.clear();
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
        times = std::move(gauge_times_);
        values = std::move(gauge_values_);
        gauge_times_.clear();
        gauge_values_.clear();
    }

    std::vector<float> getCellValues(int i, int j, int k) const override {
        const double xc = root_xmin_ + (i + 0.5) * root_dx_;
        const double yc = root_ymin_ + (j + 0.5) * root_dx_;
        const double zc = root_zmin_ + (k + 0.5) * root_dx_;
        const int p_idx = resolveDeepestPatchAtPoint(xc, yc, zc);
        const auto& sm = plan_.patches[static_cast<size_t>(p_idx)];
        const int G = sm.ghost_margin;
        int li = std::clamp(static_cast<int>(std::floor((xc - sm.xmin_int) / sm.dx)) + G, G, G + sm.nx_int - 1);
        int lj = std::clamp(static_cast<int>(std::floor((yc - sm.ymin_int) / sm.dx)) + G, G, G + sm.ny_int - 1);
        int lk = std::clamp(static_cast<int>(std::floor((zc - sm.zmin_int) / sm.dx)) + G, G, G + sm.nz_int - 1);
        return patches_[static_cast<size_t>(p_idx)]->getCellValues(li, lj, lk);
    }

    bool getFluidVelocity(int i, int j, int k, float& u, float& v, float& w, float& rho, float& p) const override {
        const double xc = root_xmin_ + (i + 0.5) * root_dx_;
        const double yc = root_ymin_ + (j + 0.5) * root_dx_;
        const double zc = root_zmin_ + (k + 0.5) * root_dx_;
        const int p_idx = resolveDeepestPatchAtPoint(xc, yc, zc);
        const auto& sm = plan_.patches[static_cast<size_t>(p_idx)];
        const int G = sm.ghost_margin;
        int li = std::clamp(static_cast<int>(std::floor((xc - sm.xmin_int) / sm.dx)) + G, G, G + sm.nx_int - 1);
        int lj = std::clamp(static_cast<int>(std::floor((yc - sm.ymin_int) / sm.dx)) + G, G, G + sm.ny_int - 1);
        int lk = std::clamp(static_cast<int>(std::floor((zc - sm.zmin_int) / sm.dx)) + G, G, G + sm.nz_int - 1);
        return patches_[static_cast<size_t>(p_idx)]->getFluidVelocity(li, lj, lk, u, v, w, rho, p);
    }

    std::vector<float> extractPressureField() const override {
        return patches_[0]->extractPressureField();
    }

    std::vector<float> extractSlice(const Slice3D& slice) const override {
        if (slice.axis == "obstacles") {
            const auto& faces = composite_obstacle_faces_.empty() ? extractCompositeObstacleFaces(nullptr) : composite_obstacle_faces_;
            const double dx_finest = plan_.patches.back().dx;
            std::vector<float> out(faces.size(), 0.0f);
            for (size_t f = 0; f < faces.size(); ++f) {
                const auto& fc = faces[f];
                const double cx = 0.25 * (static_cast<double>(fc.px[0]) + fc.px[1] + fc.px[2] + fc.px[3]);
                const double cy = 0.25 * (static_cast<double>(fc.py[0]) + fc.py[1] + fc.py[2] + fc.py[3]);
                const double cz = 0.25 * (static_cast<double>(fc.pz[0]) + fc.pz[1] + fc.pz[2] + fc.pz[3]);
                const double e1x = static_cast<double>(fc.px[1]) - fc.px[0];
                const double e1y = static_cast<double>(fc.py[1]) - fc.py[0];
                const double e1z = static_cast<double>(fc.pz[1]) - fc.pz[0];
                const double e2x = static_cast<double>(fc.px[3]) - fc.px[0];
                const double e2y = static_cast<double>(fc.py[3]) - fc.py[0];
                const double e2z = static_cast<double>(fc.pz[3]) - fc.pz[0];
                double nx_s = e1y * e2z - e1z * e2y;
                double ny_s = e1z * e2x - e1x * e2z;
                double nz_s = e1x * e2y - e1y * e2x;
                const double n_len = std::sqrt(nx_s * nx_s + ny_s * ny_s + nz_s * nz_s);
                if (n_len > 1.0e-20) {
                    nx_s /= n_len; ny_s /= n_len; nz_s /= n_len;
                }
                const auto s = sampleCompositePointState(
                    cx - 0.25 * dx_finest * nx_s,
                    cy - 0.25 * dx_finest * ny_s,
                    cz - 0.25 * dx_finest * nz_s);
                out[f] = static_cast<float>(s.p);
            }
            return out;
        }
        return patches_[0]->extractSlice(slice);
    }

    std::vector<SlicePayload3D> extractAllSlices(const Slice3D& slice) const override {
        std::vector<SlicePayload3D> payloads = patches_[0]->extractAllSlices(slice);
        if (slice.axis == "obstacles" || slice.axis == "volume") {
            return payloads;
        }

        const int stride = std::max(1, slice.stride);
        for (size_t p_idx = 1; p_idx < patches_.size(); ++p_idx) {
            const auto& sm = plan_.patches[p_idx];
            if (!sm.visible) continue;

            bool intersects = false;
            if (slice.axis == "xy") intersects = (slice.offset >= sm.zmin_int && slice.offset <= sm.zmax_int);
            else if (slice.axis == "xz") intersects = (slice.offset >= sm.ymin_int && slice.offset <= sm.ymax_int);
            else if (slice.axis == "yz") intersects = (slice.offset >= sm.xmin_int && slice.offset <= sm.xmax_int);
            if (!intersects) continue;

            // Extract full allocated patch slice and crop to interior [G, G + n_int)
            Slice3D full_s = slice;
            full_s.stride = 1;
            const std::vector<float> raw = patches_[p_idx]->extractSlice(full_s);
            const int G = sm.ghost_margin;

            int raw_w = 0, u_int = 0, v_int = 0;
            if (slice.axis == "xy") { raw_w = sm.nx_tot; u_int = sm.nx_int; v_int = sm.ny_int; }
            else if (slice.axis == "xz") { raw_w = sm.nx_tot; u_int = sm.nx_int; v_int = sm.nz_int; }
            else { raw_w = sm.ny_tot; u_int = sm.ny_int; v_int = sm.nz_int; }

            SlicePayload3D sp{};
            sp.axis = slice.axis;
            sp.offset = slice.offset;
            sp.stride = stride;
            sp.level = sm.level;
            sp.xmin = sm.xmin_int; sp.xmax = sm.xmax_int;
            sp.ymin = sm.ymin_int; sp.ymax = sm.ymax_int;
            sp.zmin = sm.zmin_int; sp.zmax = sm.zmax_int;
            sp.w = (u_int + stride - 1) / stride;
            sp.h = (v_int + stride - 1) / stride;
            sp.data.resize(static_cast<size_t>(sp.w) * static_cast<size_t>(sp.h), 0.0f);

            for (int vj = 0; vj < sp.h; ++vj) {
                int src_v = G + std::min(vj * stride, v_int - 1);
                for (int ui = 0; ui < sp.w; ++ui) {
                    int src_u = G + std::min(ui * stride, u_int - 1);
                    sp.data[static_cast<size_t>(ui) + static_cast<size_t>(vj) * static_cast<size_t>(sp.w)] =
                        raw[static_cast<size_t>(src_u) + static_cast<size_t>(src_v) * static_cast<size_t>(raw_w)];
                }
            }
            payloads.push_back(std::move(sp));
        }
        return payloads;
    }

    void sampleSurfacePoints(
        const std::vector<Point3D>& points,
        const std::vector<std::string>& quantities,
        double dom_xmin, double dom_xmax,
        double dom_ymin, double dom_ymax,
        double dom_zmin, double dom_zmax,
        float outside_val,
        std::vector<std::vector<float>>& out_quantities
    ) const override {
        const size_t n_pts = points.size();
        const size_t n_qtys = quantities.size();
        out_quantities.assign(n_qtys, std::vector<float>(n_pts, outside_val));
        if (n_pts == 0 || n_qtys == 0) return;

        // Bucket surface points by deepest covering patch so obstacle loads use finest resolution
        std::vector<std::vector<size_t>> patch_pt_indices(patches_.size());
        std::vector<std::vector<Point3D>> patch_pts(patches_.size());
        const double tol = 1.0e-4 * root_dx_;
        for (size_t i = 0; i < n_pts; ++i) {
            const auto& pt = points[i];
            if (pt.x < dom_xmin - tol || pt.x > dom_xmax + tol ||
                pt.y < dom_ymin - tol || pt.y > dom_ymax + tol ||
                pt.z < dom_zmin - tol || pt.z > dom_zmax + tol) {
                continue;
            }
            int p_idx = resolveDeepestPatchAtPoint(pt.x, pt.y, pt.z);
            patch_pt_indices[static_cast<size_t>(p_idx)].push_back(i);
            patch_pts[static_cast<size_t>(p_idx)].push_back(pt);
        }

        for (size_t p_idx = 0; p_idx < patches_.size(); ++p_idx) {
            if (patch_pts[p_idx].empty()) continue;
            std::vector<std::vector<float>> sub_out;
            patches_[p_idx]->sampleSurfacePoints(
                patch_pts[p_idx], quantities,
                dom_xmin, dom_xmax, dom_ymin, dom_ymax, dom_zmin, dom_zmax,
                outside_val, sub_out
            );
            for (size_t q = 0; q < n_qtys; ++q) {
                for (size_t k = 0; k < patch_pt_indices[p_idx].size(); ++k) {
                    out_quantities[q][patch_pt_indices[p_idx][k]] = sub_out[q][k];
                }
            }
        }
    }

    void captureBulkSnapshot(CFDBulkSnapshot3D& out_snap, bool need_vel = false, bool need_E = false, bool need_species = false) const override {
        patches_[0]->captureBulkSnapshot(out_snap, need_vel, need_E, need_species);
    }

private:
    int root_nx_{0}, root_ny_{0}, root_nz_{0};
    double root_dx_{0.0};
    double root_xmin_{0.0}, root_ymin_{0.0}, root_zmin_{0.0};
    std::vector<SubMeshSpec3D> submesh_specs_;
    SpaceTimeScheme3D scheme_{SpaceTimeScheme3D::ADER_2};

    struct SubcycleGroupNode {
        int level{0};
        int ratio{1};
        std::vector<int> patches;
        std::vector<int> all_direct_children;
        std::vector<int> child_group_ids;
        std::vector<SiblingCopyBox3D> sibling_copies;
    };

    NestedHierarchyPlan3D plan_;
    std::vector<std::unique_ptr<PatchEngine>> patches_;
    std::vector<std::vector<int>> patches_by_level_;
    std::vector<SubcycleGroupNode> subcycle_groups_;
    std::vector<FluxRegister3D<IsMultiMaterial>> flux_registers_;
    std::vector<std::vector<uint8_t>> patch_covered_cells_;
    std::vector<std::vector<uint8_t>> patch_perm_covered_tiles_;
    std::vector<PatchCollarBuffer> collar_buffers_;
    std::vector<std::vector<uint8_t>> dirty_tiles_scratch_;
    std::vector<std::vector<uint8_t>> subcycle_min_active_tiles_;
    std::vector<double> per_level_compute_ms_;

    std::array<BCType3D, 6> root_bcs_{
        BCType3D::REFLECTIVE, BCType3D::TRANSMISSIVE,
        BCType3D::REFLECTIVE, BCType3D::TRANSMISSIVE,
        BCType3D::REFLECTIVE, BCType3D::TRANSMISSIVE
    };
    std::atomic<bool>* cancel_flag_{nullptr};
    bool require_geometry_guard_{false};
    bool terminated_{false};
    double current_time_{0.0};

    std::vector<ObstacleFace> composite_obstacle_faces_;
    std::vector<Gauge3D> gauges_;
    std::vector<double> gauge_times_;
    std::vector<float> gauge_values_;

    // -------------------------------------------------------------------------
    // Allocation & Precomputation (All Memory Allocated Upfront)
    // -------------------------------------------------------------------------
    void buildAndAllocateAll(int ghost_margin) {
        plan_ = buildAndValidateHierarchy3D(
            root_nx_, root_ny_, root_nz_, root_dx_,
            root_xmin_, root_ymin_, root_zmin_,
            submesh_specs_, ghost_margin
        );
        if (!plan_.valid) {
            throw std::runtime_error("Invalid Nested 3D Submesh Hierarchy: " + plan_.error_message);
        }

        const MemoryEstimate mem_est = estimateNestedCFD3DMemory(
            plan_, false, std::is_same<RealType, double>::value, IsMultiMaterial);
        validateNestedMemoryBudget(mem_est.ram_bytes, mem_est.vram_bytes, false, "NestedCFDSolver3DCPU");

        const size_t num_patches = plan_.patches.size();
        patches_.clear();
        patches_.resize(num_patches);
        patches_by_level_.assign(static_cast<size_t>(plan_.max_level + 1), {});
        flux_registers_.clear();
        flux_registers_.resize(num_patches);
        patch_covered_cells_.assign(num_patches, {});
        patch_perm_covered_tiles_.assign(num_patches, {});
        collar_buffers_.assign(num_patches, {});
        dirty_tiles_scratch_.assign(num_patches, {});
        subcycle_min_active_tiles_.assign(num_patches, {});
        per_level_compute_ms_.assign(static_cast<size_t>(plan_.max_level + 1), 0.0);

        for (size_t p_idx = 0; p_idx < num_patches; ++p_idx) {
            const auto& sm = plan_.patches[p_idx];
            patches_by_level_[static_cast<size_t>(sm.level)].push_back(static_cast<int>(p_idx));
            patches_[p_idx] = std::make_unique<PatchEngine>(
                sm.nx_tot, sm.ny_tot, sm.nz_tot, sm.dx,
                sm.xmin_alloc, sm.ymin_alloc, sm.zmin_alloc
            );
            patches_[p_idx]->setSpaceTimeScheme(scheme_);
        }

        // Precompute covered_cells_mask & permanently_covered_tiles (tiles >= 4 cells deep inside covered region)
        for (size_t p_idx = 0; p_idx < num_patches; ++p_idx) {
            const auto& sm = plan_.patches[p_idx];
            auto& eng = *patches_[p_idx];
            const int ntx = eng.getNTilesX();
            const int nty = eng.getNTilesY();
            const int ntz = eng.getNTilesZ();
            const int total_tiles = ntx * nty * ntz;
            dirty_tiles_scratch_[p_idx].assign(static_cast<size_t>(total_tiles), 0);
            subcycle_min_active_tiles_[p_idx].assign(static_cast<size_t>(total_tiles), 0);

            std::vector<uint8_t> cov(static_cast<size_t>(total_tiles) * TILE_CELLS_3D, 0);
            std::vector<uint8_t> perm_tiles(static_cast<size_t>(total_tiles), 0);

            if (sm.level < plan_.max_level) {
                const auto& next_lvl_ids = patches_by_level_[static_cast<size_t>(sm.level + 1)];
                const int G = sm.ghost_margin;

                for (int c_id : next_lvl_ids) {
                    const auto& child = plan_.patches[static_cast<size_t>(c_id)];
                    if (plan_.patches[static_cast<size_t>(child.parent_patch_index)].cumulative_ratio != sm.cumulative_ratio) {
                        continue;
                    }
                    IndexBox3D ov = sm.global_box.intersect(child.parent_global_box);
                    if (ov.empty()) continue;

                    for (int64_t pk = ov.k0; pk < ov.k1; ++pk) {
                        int lk = static_cast<int>(pk - sm.global_box.k0) + G;
                        for (int64_t pj = ov.j0; pj < ov.j1; ++pj) {
                            int lj = static_cast<int>(pj - sm.global_box.j0) + G;
                            for (int64_t pi = ov.i0; pi < ov.i1; ++pi) {
                                int li = static_cast<int>(pi - sm.global_box.i0) + G;
                                int t = (li >> 3) + (lj >> 3) * ntx + (lk >> 3) * ntx * nty;
                                int c = (li & 7) + ((lj & 7) << 3) + ((lk & 7) << 6);
                                cov[static_cast<size_t>(t) * TILE_CELLS_3D + c] = 1;
                            }
                        }
                    }
                }

                // Mark a tile permanently covered ONLY if every cell within a 4-cell stencil pad around the tile is covered
                for (int tz = 0; tz < ntz; ++tz) {
                    for (int ty = 0; ty < nty; ++ty) {
                        for (int tx = 0; tx < ntx; ++tx) {
                            int t_idx = tx + ty * ntx + tz * ntx * nty;
                            bool deep_covered = true;
                            for (int lk = tz * 8 - 4; lk < tz * 8 + 12 && deep_covered; ++lk) {
                                if (lk < G || lk >= G + sm.nz_int) { deep_covered = false; break; }
                                for (int lj = ty * 8 - 4; lj < ty * 8 + 12 && deep_covered; ++lj) {
                                    if (lj < G || lj >= G + sm.ny_int) { deep_covered = false; break; }
                                    for (int li = tx * 8 - 4; li < tx * 8 + 12 && deep_covered; ++li) {
                                        if (li < G || li >= G + sm.nx_int) { deep_covered = false; break; }
                                        int nt = (li >> 3) + (lj >> 3) * ntx + (lk >> 3) * ntx * nty;
                                        int nc = (li & 7) + ((lj & 7) << 3) + ((lk & 7) << 6);
                                        if (!cov[static_cast<size_t>(nt) * TILE_CELLS_3D + nc]) {
                                            deep_covered = false;
                                            break;
                                        }
                                    }
                                }
                            }
                            perm_tiles[static_cast<size_t>(t_idx)] = deep_covered ? 1 : 0;
                        }
                    }
                }
            }

            patch_covered_cells_[p_idx] = cov;
            patch_perm_covered_tiles_[p_idx] = perm_tiles;
            if (plan_.max_level > 0) {
                eng.configureNestedPatchRole(sm.ghost_margin, sm.touches_domain_bc, perm_tiles, cov);
            }
        }

        // Allocate FluxRegister3D instances & wire coarse exterior face captures
        std::vector<std::vector<typename PatchEngine::CoarseFaceCaptureEntry>> coarse_captures(num_patches);
        for (size_t c_idx = 1; c_idx < num_patches; ++c_idx) {
            const auto& child = plan_.patches[c_idx];
            flux_registers_[c_idx].allocate(child, plan_);
            patches_[c_idx]->setChildFluxRegister(&flux_registers_[c_idx]);

            // Exterior coarse cell face side mapping:
            // Child XMin (0) -> exterior at i0-1 -> its +X right face (flux_side = 1 = fxR)
            // Child XMax (1) -> exterior at i1   -> its -X left face  (flux_side = 0 = fxL)
            // Child YMin (2) -> exterior at j0-1 -> its +Y top face   (flux_side = 3 = fyT)
            // Child YMax (3) -> exterior at j1   -> its -Y bot face   (flux_side = 2 = fyB)
            // Child ZMin (4) -> exterior at k0-1 -> its +Z up face    (flux_side = 5 = fzU)
            // Child ZMax (5) -> exterior at k1   -> its -Z down face  (flux_side = 4 = fzD)
            const int ext_flux_side[6] = {1, 0, 3, 2, 5, 4};

            for (int f = 0; f < 6; ++f) {
                const auto& sh = flux_registers_[c_idx].sheets[static_cast<size_t>(f)];
                for (int cv = 0; cv < sh.nv_coarse; ++cv) {
                    for (int cu = 0; cu < sh.nu_coarse; ++cu) {
                        size_t s_idx = static_cast<size_t>(cu) + static_cast<size_t>(cv) * static_cast<size_t>(sh.nu_coarse);
                        if (!sh.is_exposed[s_idx]) continue;
                        int owner_p = sh.exterior_patch_idx[s_idx];
                        if (owner_p < 0) continue;

                        typename PatchEngine::CoarseFaceCaptureEntry ce{};
                        ce.gx = sh.exterior_local_i[s_idx];
                        ce.gy = sh.exterior_local_j[s_idx];
                        ce.gz = sh.exterior_local_k[s_idx];
                        ce.flux_side = ext_flux_side[f];
                        ce.reg = &flux_registers_[c_idx];
                        ce.face_idx = f;
                        ce.cu = cu;
                        ce.cv = cv;
                        coarse_captures[static_cast<size_t>(owner_p)].push_back(ce);
                    }
                }
            }
        }
        for (size_t p_idx = 0; p_idx < num_patches; ++p_idx) {
            patches_[p_idx]->setCoarseFluxCaptures(coarse_captures[p_idx]);
        }

        // Pre-allocate compact ParentCollarBuffers (donor +/-1 neighborhoods + reflux exterior cells)
        for (size_t p_idx = 0; p_idx < num_patches; ++p_idx) {
            const auto& sm = plan_.patches[p_idx];
            auto& cb = collar_buffers_[p_idx];
            cb.nx_tot = sm.nx_tot;
            cb.ny_tot = sm.ny_tot;
            cb.nz_tot = sm.nz_tot;
            const size_t vol = static_cast<size_t>(sm.nx_tot) * static_cast<size_t>(sm.ny_tot) * static_cast<size_t>(sm.nz_tot);
            cb.flat_to_slot.assign(vol, -1);

            auto mark_cell = [&](int li, int lj, int lk) {
                if (li < 0 || li >= sm.nx_tot || lj < 0 || lj >= sm.ny_tot || lk < 0 || lk >= sm.nz_tot) return;
                size_t flat = static_cast<size_t>(li) +
                              static_cast<size_t>(lj) * static_cast<size_t>(sm.nx_tot) +
                              static_cast<size_t>(lk) * static_cast<size_t>(sm.nx_tot) * static_cast<size_t>(sm.ny_tot);
                if (cb.flat_to_slot[flat] < 0) {
                    cb.flat_to_slot[flat] = static_cast<int32_t>(cb.coords.size());
                    cb.coords.push_back(CollarCellCoord{li, lj, lk});
                }
            };

            for (size_t c_idx = 1; c_idx < num_patches; ++c_idx) {
                for (const auto& pe : plan_.prolong_lists[c_idx]) {
                    if (pe.donor_patch_index != static_cast<int>(p_idx)) continue;
                    for (int dk = -1; dk <= 1; ++dk) {
                        for (int dj = -1; dj <= 1; ++dj) {
                            for (int di = -1; di <= 1; ++di) {
                                mark_cell(pe.donor_local_i + di, pe.donor_local_j + dj, pe.donor_local_k + dk);
                            }
                        }
                    }
                }
                for (int f = 0; f < 6; ++f) {
                    const auto& sh = flux_registers_[c_idx].sheets[static_cast<size_t>(f)];
                    const size_t n_c = sh.is_exposed.size();
                    for (size_t s_i = 0; s_i < n_c; ++s_i) {
                        if (sh.is_exposed[s_i] && sh.exterior_patch_idx[s_i] == static_cast<int>(p_idx)) {
                            mark_cell(sh.exterior_local_i[s_i], sh.exterior_local_j[s_i], sh.exterior_local_k[s_i]);
                        }
                    }
                }
            }

            cb.snap_old.resize(cb.coords.size());
            cb.snap_new.resize(cb.coords.size());
        }

        buildSubcycleScheduleTree();
        applyPatchBoundaryConditions();
    }

    int buildSubcycleGroupRecursive(int lvl, int ratio, const std::vector<int>& grp_patches) {
        const int gid = static_cast<int>(subcycle_groups_.size());
        subcycle_groups_.push_back({});
        subcycle_groups_[static_cast<size_t>(gid)].level = lvl;
        subcycle_groups_[static_cast<size_t>(gid)].ratio = ratio;
        subcycle_groups_[static_cast<size_t>(gid)].patches = grp_patches;

        std::vector<uint8_t> in_grp(plan_.patches.size(), 0);
        for (int p_idx : grp_patches) in_grp[static_cast<size_t>(p_idx)] = 1;

        if (lvl >= 1 && lvl <= plan_.max_level) {
            for (const auto& sc : plan_.sibling_copies_by_level[static_cast<size_t>(lvl)]) {
                if (in_grp[static_cast<size_t>(sc.dst_patch_index)] && in_grp[static_cast<size_t>(sc.src_patch_index)]) {
                    subcycle_groups_[static_cast<size_t>(gid)].sibling_copies.push_back(sc);
                }
            }
        }

        if (lvl < plan_.max_level) {
            std::vector<int> all_children;
            std::vector<int> children_r2;
            std::vector<int> children_r4;
            for (int c_idx : patches_by_level_[static_cast<size_t>(lvl + 1)]) {
                const auto& child = plan_.patches[static_cast<size_t>(c_idx)];
                if (!in_grp[static_cast<size_t>(child.parent_patch_index)]) continue;
                all_children.push_back(c_idx);
                if (child.refinement_ratio == 4) children_r4.push_back(c_idx);
                else children_r2.push_back(c_idx);
            }
            subcycle_groups_[static_cast<size_t>(gid)].all_direct_children = std::move(all_children);
            if (!children_r2.empty()) {
                const int cg2 = buildSubcycleGroupRecursive(lvl + 1, 2, children_r2);
                subcycle_groups_[static_cast<size_t>(gid)].child_group_ids.push_back(cg2);
            }
            if (!children_r4.empty()) {
                const int cg4 = buildSubcycleGroupRecursive(lvl + 1, 4, children_r4);
                subcycle_groups_[static_cast<size_t>(gid)].child_group_ids.push_back(cg4);
            }
        }
        return gid;
    }

    void buildSubcycleScheduleTree() {
        subcycle_groups_.clear();
        buildSubcycleGroupRecursive(0, 1, {0});
    }

    void applyPatchBoundaryConditions() {
        for (size_t p_idx = 0; p_idx < patches_.size(); ++p_idx) {
            const auto& sm = plan_.patches[p_idx];
            if (p_idx == 0) {
                patches_[0]->setBoundaryConditions(
                    root_bcs_[0], root_bcs_[1], root_bcs_[2], root_bcs_[3], root_bcs_[4], root_bcs_[5]);
            } else {
                // On child patches, faces touching physical domain walls retain root BCs;
                // interior coarse-fine / sibling faces use TRANSMISSIVE so outermost halo predictor clamps cleanly without reflecting.
                patches_[p_idx]->setBoundaryConditions(
                    sm.touches_domain_bc[0] ? root_bcs_[0] : BCType3D::TRANSMISSIVE,
                    sm.touches_domain_bc[1] ? root_bcs_[1] : BCType3D::TRANSMISSIVE,
                    sm.touches_domain_bc[2] ? root_bcs_[2] : BCType3D::TRANSMISSIVE,
                    sm.touches_domain_bc[3] ? root_bcs_[3] : BCType3D::TRANSMISSIVE,
                    sm.touches_domain_bc[4] ? root_bcs_[4] : BCType3D::TRANSMISSIVE,
                    sm.touches_domain_bc[5] ? root_bcs_[5] : BCType3D::TRANSMISSIVE
                );
            }
        }
    }

    void refreshSolidFluxRegisterMasks() {
        for (size_t c_idx = 1; c_idx < patches_.size(); ++c_idx) {
            flux_registers_[c_idx].allocate(plan_.patches[c_idx], plan_);
            for (int f = 0; f < 6; ++f) {
                auto& sh = flux_registers_[c_idx].sheets[static_cast<size_t>(f)];
                for (size_t s_i = 0; s_i < sh.is_exposed.size(); ++s_i) {
                    if (!sh.is_exposed[s_i]) continue;
                    int owner_p = sh.exterior_patch_idx[s_i];
                    if (owner_p < 0) { sh.is_exposed[s_i] = 0; continue; }
                    const auto& owner_eng = *patches_[static_cast<size_t>(owner_p)];
                    const auto& geom = owner_eng.getGeomPool();
                    if (!geom.empty()) {
                        int li = sh.exterior_local_i[s_i];
                        int lj = sh.exterior_local_j[s_i];
                        int lk = sh.exterior_local_k[s_i];
                        int t = (li >> 3) + (lj >> 3) * owner_eng.getNTilesX() + (lk >> 3) * owner_eng.getNTilesX() * owner_eng.getNTilesY();
                        int c = (li & 7) + ((lj & 7) << 3) + ((lk & 7) << 6);
                        if (geom[static_cast<size_t>(t)].cells[c].is_boundary) {
                            sh.is_exposed[s_i] = 0; // Solid coarse cell: suppress reflux into solid
                        }
                    }
                }
            }
        }
    }

    // -------------------------------------------------------------------------
    // Root cell -> Descendant propagation & Composite Initialization Sync
    // -------------------------------------------------------------------------
    void propagateRootCellToDescendantsMulti(int root_i, int root_j, int root_k, const CellState3D<true>& s) {
        for (size_t p_idx = 1; p_idx < patches_.size(); ++p_idx) {
            const auto& sm = plan_.patches[p_idx];
            const int64_t R = static_cast<int64_t>(sm.cumulative_ratio);
            IndexBox3D cell_fine{
                static_cast<int64_t>(root_i) * R, static_cast<int64_t>(root_i + 1) * R,
                static_cast<int64_t>(root_j) * R, static_cast<int64_t>(root_j + 1) * R,
                static_cast<int64_t>(root_k) * R, static_cast<int64_t>(root_k + 1) * R
            };
            IndexBox3D ov = sm.global_box.intersect(cell_fine);
            if (ov.empty()) continue;

            const int G = sm.ghost_margin;
            auto& eng = *patches_[p_idx];
            for (int64_t fk = ov.k0; fk < ov.k1; ++fk) {
                int lk = static_cast<int>(fk - sm.global_box.k0) + G;
                for (int64_t fj = ov.j0; fj < ov.j1; ++fj) {
                    int lj = static_cast<int>(fj - sm.global_box.j0) + G;
                    for (int64_t fi = ov.i0; fi < ov.i1; ++fi) {
                        int li = static_cast<int>(fi - sm.global_box.i0) + G;
                        eng.setCellStateMulti(li, lj, lk, s);
                    }
                }
            }
        }
    }

    void propagateRootCellToDescendantsIdeal(int root_i, int root_j, int root_k, const CellState3D<false>& s) {
        for (size_t p_idx = 1; p_idx < patches_.size(); ++p_idx) {
            const auto& sm = plan_.patches[p_idx];
            const int64_t R = static_cast<int64_t>(sm.cumulative_ratio);
            IndexBox3D cell_fine{
                static_cast<int64_t>(root_i) * R, static_cast<int64_t>(root_i + 1) * R,
                static_cast<int64_t>(root_j) * R, static_cast<int64_t>(root_j + 1) * R,
                static_cast<int64_t>(root_k) * R, static_cast<int64_t>(root_k + 1) * R
            };
            IndexBox3D ov = sm.global_box.intersect(cell_fine);
            if (ov.empty()) continue;

            const int G = sm.ghost_margin;
            auto& eng = *patches_[p_idx];
            for (int64_t fk = ov.k0; fk < ov.k1; ++fk) {
                int lk = static_cast<int>(fk - sm.global_box.k0) + G;
                for (int64_t fj = ov.j0; fj < ov.j1; ++fj) {
                    int lj = static_cast<int>(fj - sm.global_box.j0) + G;
                    for (int64_t fi = ov.i0; fi < ov.i1; ++fi) {
                        int li = static_cast<int>(fi - sm.global_box.i0) + G;
                        eng.setCellStateIdeal(li, lj, lk, s);
                    }
                }
            }
        }
    }

    void finalizeCompositeInitialization(bool restrict_fine_to_coarse) {
        // 1. Bottom-up restriction so covered parent cells hold exact fine conservative volume averages
        if (restrict_fine_to_coarse) {
            for (int lvl = plan_.max_level; lvl >= 1; --lvl) {
                for (size_t p_idx = 0; p_idx < patches_.size(); ++p_idx) {
                    std::fill(dirty_tiles_scratch_[p_idx].begin(), dirty_tiles_scratch_[p_idx].end(), 0);
                }
                for (int c_idx : patches_by_level_[static_cast<size_t>(lvl)]) {
                    restrictChildToCoarse(c_idx);
                }
                recoverDirtyTilesAtLevel(lvl - 1);
            }
        }

        // 2. Top-down halo population (Pass-1 prolongation at theta=0 + Pass-2 sibling copies + physical domain BCs)
        for (int lvl = 1; lvl <= plan_.max_level; ++lvl) {
            for (int p_idx : patches_by_level_[static_cast<size_t>(lvl - 1)]) {
                snapshotCollarBuffer(p_idx, true);
                snapshotCollarBuffer(p_idx, false);
            }
            for (int c_idx : patches_by_level_[static_cast<size_t>(lvl)]) {
                prolongateChildHalos(c_idx, 0.0);
            }
            exchangeSiblingHalos(lvl);
            for (int c_idx : patches_by_level_[static_cast<size_t>(lvl)]) {
                fillPhysicalDomainHalos(c_idx);
            }
        }

        // 3. Recompute active tiles & synchronize collar activity (preserve exact restricted/prolongated U_pool)
        for (auto& p : patches_) {
            p->configureNestedPatchRole(-1, {}, {}, {});
        }
        synchronizeActiveCollarTiles();
    }

    // -------------------------------------------------------------------------
    // Collar Snapshot & Active-Tile Collar Synchronization
    // -------------------------------------------------------------------------
    void snapshotCollarBuffer(int patch_idx, bool into_old) {
        auto& cb = collar_buffers_[static_cast<size_t>(patch_idx)];
        if (cb.coords.empty()) return;
        const auto& eng = *patches_[static_cast<size_t>(patch_idx)];
        const auto& sp = eng.getStatesPool();
        const auto& up = eng.getUPool();
        const int ntx = eng.getNTilesX();
        const int nty = eng.getNTilesY();
        auto& dst = into_old ? cb.snap_old : cb.snap_new;
        const int n_slots = static_cast<int>(cb.coords.size());

        #pragma omp parallel for schedule(static)
        for (int s = 0; s < n_slots; ++s) {
            const auto cc = cb.coords[static_cast<size_t>(s)];
            const int t = (cc.li >> 3) + (cc.lj >> 3) * ntx + (cc.lk >> 3) * ntx * nty;
            const int c = (cc.li & 7) + ((cc.lj & 7) << 3) + ((cc.lk & 7) << 6);
            CollarStateSample out{};
            out.rho   = static_cast<double>(up[static_cast<size_t>(t)].rho[c]);
            out.rhoux = static_cast<double>(up[static_cast<size_t>(t)].rhoux[c]);
            out.rhouy = static_cast<double>(up[static_cast<size_t>(t)].rhouy[c]);
            out.rhouz = static_cast<double>(up[static_cast<size_t>(t)].rhouz[c]);
            out.E     = static_cast<double>(up[static_cast<size_t>(t)].E[c]);
            out.ux    = static_cast<double>(sp[static_cast<size_t>(t)].ux[c]);
            out.uy    = static_cast<double>(sp[static_cast<size_t>(t)].uy[c]);
            out.uz    = static_cast<double>(sp[static_cast<size_t>(t)].uz[c]);
            out.p     = static_cast<double>(sp[static_cast<size_t>(t)].p[c]);
            if constexpr (IsMultiMaterial) {
                out.alpha1 = static_cast<double>(up[static_cast<size_t>(t)].alpha1[c]);
                out.alpha2 = static_cast<double>(up[static_cast<size_t>(t)].alpha2[c]);
                out.arho1  = static_cast<double>(up[static_cast<size_t>(t)].arho1[c]);
                out.arho2  = static_cast<double>(up[static_cast<size_t>(t)].arho2[c]);
            }
            dst[static_cast<size_t>(s)] = out;
        }
    }

    void dilateTileAndNeighbors(PatchEngine& eng, int tx, int ty, int tz) const {
        auto& act = eng.getActiveTilesMutable();
        const int ntx = eng.getNTilesX();
        const int nty = eng.getNTilesY();
        const int ntz = eng.getNTilesZ();
        for (int dz = -2; dz <= 2; ++dz) {
            int nz_t = tz + dz;
            if (nz_t < 0 || nz_t >= ntz) continue;
            for (int dy = -2; dy <= 2; ++dy) {
                int ny_t = ty + dy;
                if (ny_t < 0 || ny_t >= nty) continue;
                for (int dx = -2; dx <= 2; ++dx) {
                    int nx_t = tx + dx;
                    if (nx_t < 0 || nx_t >= ntx) continue;
                    act[static_cast<size_t>(nx_t + ny_t * ntx + nz_t * ntx * nty)] = 1;
                }
            }
        }
    }

    void synchronizeActiveCollarTilesConstSafe() const {
        const_cast<NestedCFDSolver3D*>(this)->synchronizeActiveCollarTiles();
    }

    bool synchronizeSiblingActiveTilesAtLevel(int lvl) {
        if (lvl < 1 || lvl > plan_.max_level) return false;
        return synchronizeSiblingActiveTilesList(plan_.sibling_copies_by_level[static_cast<size_t>(lvl)]);
    }

    bool synchronizeSiblingActiveTilesList(const std::vector<SiblingCopyBox3D>& copies) {
        bool changed = false;
        for (const auto& sc : copies) {
            auto& src_eng = *patches_[static_cast<size_t>(sc.src_patch_index)];
            auto& dst_eng = *patches_[static_cast<size_t>(sc.dst_patch_index)];
            auto& src_act = src_eng.getActiveTilesMutable();
            auto& dst_act = dst_eng.getActiveTilesMutable();
            const int s_ntx = src_eng.getNTilesX(), s_nty = src_eng.getNTilesY();
            const int d_ntx = dst_eng.getNTilesX(), d_nty = dst_eng.getNTilesY();

            for (int64_t dk = 0; dk < sc.src_local_box.nz(); ++dk) {
                int sk = static_cast<int>(sc.src_local_box.k0 + dk);
                int tk = static_cast<int>(sc.dst_local_box.k0 + dk);
                for (int64_t dj = 0; dj < sc.src_local_box.ny(); ++dj) {
                    int sj = static_cast<int>(sc.src_local_box.j0 + dj);
                    int tj = static_cast<int>(sc.dst_local_box.j0 + dj);
                    for (int64_t di = 0; di < sc.src_local_box.nx(); ++di) {
                        int si = static_cast<int>(sc.src_local_box.i0 + di);
                        int ti = static_cast<int>(sc.dst_local_box.i0 + di);
                        int st = (si >> 3) + (sj >> 3) * s_ntx + (sk >> 3) * s_ntx * s_nty;
                        int dt_i = (ti >> 3) + (tj >> 3) * d_ntx + (tk >> 3) * d_ntx * d_nty;
                        const bool s_on = (src_act[static_cast<size_t>(st)] != 0);
                        const bool d_on = (dst_act[static_cast<size_t>(dt_i)] != 0);
                        if (s_on || d_on) {
                            if (!d_on) {
                                dilateTileAndNeighbors(dst_eng, ti >> 3, tj >> 3, tk >> 3);
                                changed = true;
                            }
                            if (!s_on) {
                                dilateTileAndNeighbors(src_eng, si >> 3, sj >> 3, sk >> 3);
                                changed = true;
                            }
                        }
                    }
                }
            }
        }
        return changed;
    }

    void wakePatchTilesFromHalos(int patch_idx) {
        if (patch_idx <= 0) return;
        const auto& sm = plan_.patches[static_cast<size_t>(patch_idx)];
        auto& eng = *patches_[static_cast<size_t>(patch_idx)];
        if (patches_[0]->getStratifiedParams().enabled) return;

        const int G = sm.ghost_margin;
        const int ntx = eng.getNTilesX(), nty = eng.getNTilesY(), ntz = eng.getNTilesZ();
        const auto& sp = eng.getStatesPool();
        auto& act = eng.getActiveTilesMutable();
        const double amb_p = eng.getAmbientP();

        for (int tz = 0; tz < ntz; ++tz) {
            for (int ty = 0; ty < nty; ++ty) {
                for (int tx = 0; tx < ntx; ++tx) {
                    int t_idx = tx + ty * ntx + tz * ntx * nty;
                    if (act[static_cast<size_t>(t_idx)]) continue;
                    const auto& tile = sp[static_cast<size_t>(t_idx)];
                    bool wake = false;
                    for (int c = 0; c < TILE_CELLS_3D; ++c) {
                        int gx = tx * 8 + (c & 7);
                        int gy = ty * 8 + ((c >> 3) & 7);
                        int gz = tz * 8 + (c >> 6);
                        if (gx < G - 1 || gx > sm.nx_tot - G ||
                            gy < G - 1 || gy > sm.ny_tot - G ||
                            gz < G - 1 || gz > sm.nz_tot - G) {
                            continue;
                        }
                        double u2 = static_cast<double>(tile.ux[c] * tile.ux[c] + tile.uy[c] * tile.uy[c] + tile.uz[c] * tile.uz[c]);
                        double dp = std::abs(static_cast<double>(tile.p[c]) - amb_p);
                        double a1 = 0.0, a2 = 0.0;
                        if constexpr (IsMultiMaterial) {
                            a1 = static_cast<double>(tile.alpha1[c]);
                            a2 = static_cast<double>(tile.alpha2[c]);
                        }
                        if (a1 > 1.0e-12 || a2 > 1.0e-12 || dp > 1.0e-12 * amb_p || u2 > 1.0e-26) {
                            wake = true;
                            break;
                        }
                    }
                    if (wake) {
                        dilateTileAndNeighbors(eng, tx, ty, tz);
                    }
                }
            }
        }
    }

    // Ensures bidirectional active-tile symmetry across every exposed coarse-fine & sibling seam
    // so FluxRegister3D never records one-sided stationary pressure fluxes (p != 0 at u = 0).
    void synchronizeActiveCollarTiles() {
        if (plan_.max_level == 0) return;

        const int in_dx[6] = {+8, -8,  0,  0,  0,  0};
        const int in_dy[6] = { 0,  0, +8, -8,  0,  0};
        const int in_dz[6] = { 0,  0,  0,  0, +8, -8};

        for (int iter = 0; iter < 2 * plan_.max_level + 2; ++iter) {
            bool changed = false;

            for (int lvl = 1; lvl <= plan_.max_level; ++lvl) {
                if (synchronizeSiblingActiveTilesAtLevel(lvl)) {
                    changed = true;
                }
            }

            // Coarse-fine FluxRegister3D face sync with 1-tile inward lookahead on child
            for (size_t c_idx = 1; c_idx < patches_.size(); ++c_idx) {
                const auto& child = plan_.patches[c_idx];
                auto& c_eng = *patches_[c_idx];
                auto& c_act = c_eng.getActiveTilesMutable();
                const int c_ntx = c_eng.getNTilesX(), c_nty = c_eng.getNTilesY();
                const int Gc = child.ghost_margin;
                const int R = child.refinement_ratio;

                for (int f = 0; f < 6; ++f) {
                    const auto& sh = flux_registers_[c_idx].sheets[static_cast<size_t>(f)];
                    for (int cv = 0; cv < sh.nv_coarse; ++cv) {
                        for (int cu = 0; cu < sh.nu_coarse; ++cu) {
                            size_t s_i = static_cast<size_t>(cu) + static_cast<size_t>(cv) * static_cast<size_t>(sh.nu_coarse);
                            if (!sh.is_exposed[s_i]) continue;
                            int owner_p = sh.exterior_patch_idx[s_i];
                            if (owner_p < 0) continue;

                            auto& p_eng = *patches_[static_cast<size_t>(owner_p)];
                            auto& p_act = p_eng.getActiveTilesMutable();
                            const int p_ntx = p_eng.getNTilesX(), p_nty = p_eng.getNTilesY();
                            int pli = sh.exterior_local_i[s_i];
                            int plj = sh.exterior_local_j[s_i];
                            int plk = sh.exterior_local_k[s_i];
                            int pt_idx = (pli >> 3) + (plj >> 3) * p_ntx + (plk >> 3) * p_ntx * p_nty;

                            bool any_active = (p_act[static_cast<size_t>(pt_idx)] != 0);
                            for (int rv = 0; rv < R && !any_active; ++rv) {
                                for (int ru = 0; ru < R && !any_active; ++ru) {
                                    int fli = Gc, flj = Gc, flk = Gc;
                                    fineBoundaryLocalCell(child, f, cu * R + ru, cv * R + rv, fli, flj, flk);
                                    int ct_idx = (fli >> 3) + (flj >> 3) * c_ntx + (flk >> 3) * c_ntx * c_nty;
                                    if (c_act[static_cast<size_t>(ct_idx)]) { any_active = true; break; }

                                    int in_i = std::clamp(fli + in_dx[f], Gc, Gc + child.nx_int - 1);
                                    int in_j = std::clamp(flj + in_dy[f], Gc, Gc + child.ny_int - 1);
                                    int in_k = std::clamp(flk + in_dz[f], Gc, Gc + child.nz_int - 1);
                                    int in_t = (in_i >> 3) + (in_j >> 3) * c_ntx + (in_k >> 3) * c_ntx * c_nty;
                                    if (c_act[static_cast<size_t>(in_t)]) { any_active = true; break; }
                                }
                            }

                            if (any_active) {
                                if (!p_act[static_cast<size_t>(pt_idx)]) {
                                    dilateTileAndNeighbors(p_eng, pli >> 3, plj >> 3, plk >> 3);
                                    changed = true;
                                }
                                for (int rv = 0; rv < R; ++rv) {
                                    for (int ru = 0; ru < R; ++ru) {
                                        int fli = Gc, flj = Gc, flk = Gc;
                                        fineBoundaryLocalCell(child, f, cu * R + ru, cv * R + rv, fli, flj, flk);
                                        int ct_idx = (fli >> 3) + (flj >> 3) * c_ntx + (flk >> 3) * c_ntx * c_nty;
                                        if (!c_act[static_cast<size_t>(ct_idx)]) {
                                            dilateTileAndNeighbors(c_eng, fli >> 3, flj >> 3, flk >> 3);
                                            changed = true;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }

            if (!changed) break;
        }

        for (auto& p : patches_) {
            p->rebuildActiveTileIndexFromFlags();
        }
    }

    static inline void fineBoundaryLocalCell(const SnappedSubMesh3D& child, int face_idx, int fu, int fv, int& fli, int& flj, int& flk) {
        const int G = child.ghost_margin;
        switch (face_idx) {
            case 0: fli = G;                     flj = G + fu; flk = G + fv; break;
            case 1: fli = G + child.nx_int - 1;  flj = G + fu; flk = G + fv; break;
            case 2: fli = G + fu; flj = G;                     flk = G + fv; break;
            case 3: fli = G + fu; flj = G + child.ny_int - 1;  flk = G + fv; break;
            case 4: fli = G + fu; flj = G + fv; flk = G;                     break;
            default: fli = G + fu; flj = G + fv; flk = G + child.nz_int - 1; break;
        }
    }

    // -------------------------------------------------------------------------
    // Recursive Berger-Colella Subcycling Engine (Precomputed Zero-Allocation Tree)
    // -------------------------------------------------------------------------
    void advanceSubcycleGroup(int group_id, double dt_grp, double parent_theta_end) {
        const auto& grp = subcycle_groups_[static_cast<size_t>(group_id)];
        const int lvl = grp.level;
        if (!grp.all_direct_children.empty()) {
            synchronizeActiveCollarTilesAtLevel(lvl);
            for (int p_idx : grp.patches) {
                snapshotCollarBuffer(p_idx, true);
            }
            for (int c_idx : grp.all_direct_children) {
                flux_registers_[static_cast<size_t>(c_idx)].reset();
            }
        }

        // Step all patches in this synchronized ratio group
        const auto t0 = std::chrono::steady_clock::now();
        for (int p_idx : grp.patches) {
            patches_[static_cast<size_t>(p_idx)]->step(dt_grp);
            if (patches_[static_cast<size_t>(p_idx)]->is_terminated()) {
                terminated_ = true;
            }
        }
        const auto t1 = std::chrono::steady_clock::now();
        per_level_compute_ms_[static_cast<size_t>(lvl)] +=
            std::chrono::duration<double, std::milli>(t1 - t0).count();

        if (grp.all_direct_children.empty()) {
            return;
        }

        // Refresh lvl >= 1 halos at parent_theta_end (t_grp + dt_grp) BEFORE snap_new
        // so deeper children (margin_P = 2) compute end-of-step TVD slopes from synchronized t^{n+1} ghosts!
        if (lvl >= 1) {
            for (int p_idx : grp.patches) {
                prolongateChildHalos(p_idx, parent_theta_end);
            }
            exchangeSiblingHalosList(grp.sibling_copies);
            for (int p_idx : grp.patches) {
                fillPhysicalDomainHalos(p_idx);
            }
        }

        // Snapshot updated t^{n+1} parent collar states for O(dt^2) space-time halo prolongation
        for (int p_idx : grp.patches) {
            snapshotCollarBuffer(p_idx, false);
        }

        // Advance each disjoint ratio child group (R = 2 and/or R = 4) across its R subcycles
        for (int cgid : grp.child_group_ids) {
            const auto& cgrp = subcycle_groups_[static_cast<size_t>(cgid)];
            const int R = cgrp.ratio;
            const double dt_c = dt_grp / static_cast<double>(R);

            for (int c_idx : cgrp.patches) {
                enforceRecordedCoarseFaceChildActivity(c_idx);
                const auto& act = patches_[static_cast<size_t>(c_idx)]->getActiveTilesMutable();
                std::copy(act.begin(), act.end(), subcycle_min_active_tiles_[static_cast<size_t>(c_idx)].begin());
            }

            for (int m = 0; m < R; ++m) {
                const double theta = static_cast<double>(m) / static_cast<double>(R);
                const double theta_next = static_cast<double>(m + 1) / static_cast<double>(R);

                for (int c_idx : cgrp.patches) {
                    flux_registers_[static_cast<size_t>(c_idx)].clearFineStepSlots();
                    prolongateChildHalos(c_idx, theta);
                }

                // Pass-2 fine-to-fine sibling halo copy across abutting same-resolution siblings/cousins
                exchangeSiblingHalosList(cgrp.sibling_copies);

                // Enforce outer physical domain BCs & monotonic active-tile set across all substeps
                for (int c_idx : cgrp.patches) {
                    fillPhysicalDomainHalos(c_idx);
                    auto& act = patches_[static_cast<size_t>(c_idx)]->getActiveTilesMutable();
                    const auto& min_act = subcycle_min_active_tiles_[static_cast<size_t>(c_idx)];
                    for (size_t ti = 0; ti < act.size(); ++ti) {
                        if (min_act[ti]) act[ti] = 1;
                    }
                    enforceRecordedCoarseFaceChildActivity(c_idx);
                    wakePatchTilesFromHalos(c_idx);
                }
                synchronizeSiblingActiveTilesList(cgrp.sibling_copies);
                for (int c_idx : cgrp.patches) {
                    auto& act = patches_[static_cast<size_t>(c_idx)]->getActiveTilesMutable();
                    auto& min_act = subcycle_min_active_tiles_[static_cast<size_t>(c_idx)];
                    for (size_t ti = 0; ti < act.size(); ++ti) {
                        if (act[ti]) min_act[ti] = 1;
                    }
                    patches_[static_cast<size_t>(c_idx)]->rebuildActiveTileIndexFromFlags();
                }

                advanceSubcycleGroup(cgid, dt_c, theta_next);

                for (int c_idx : cgrp.patches) {
                    const auto& child = plan_.patches[static_cast<size_t>(c_idx)];
                    flux_registers_[static_cast<size_t>(c_idx)].commitFineSubstepSlots(child.dx * child.dx * dt_c);
                }
            }
        }

        // Additive multi-child Berger-Colella reflux + conservative fluid-weighted restriction + single EOS recovery
        for (size_t q_idx = 0; q_idx < patches_.size(); ++q_idx) {
            if (plan_.patches[q_idx].level >= grp.level) {
                std::fill(dirty_tiles_scratch_[q_idx].begin(), dirty_tiles_scratch_[q_idx].end(), 0);
            }
        }

        bool any_fine_dirty = false;
        for (int c_idx : grp.all_direct_children) {
            if (applyChildRefluxToCoarseU(c_idx)) {
                any_fine_dirty = true;
            }
        }
        if (any_fine_dirty) {
            for (int fine_lvl = plan_.max_level; fine_lvl >= grp.level + 1; --fine_lvl) {
                for (int q_idx : patches_by_level_[static_cast<size_t>(fine_lvl)]) {
                    recoverDirtyTilesOnPatch(q_idx);
                }
                if (fine_lvl >= grp.level + 2) {
                    for (int q_idx : patches_by_level_[static_cast<size_t>(fine_lvl)]) {
                        restrictChildToCoarse(q_idx);
                    }
                }
            }
        }
        for (int c_idx : grp.all_direct_children) {
            restrictChildToCoarse(c_idx);
        }
        for (int p_idx : grp.patches) {
            recoverDirtyTilesOnPatch(p_idx);
        }
    }

    void enforceRecordedCoarseFaceChildActivity(int child_idx) {
        if (child_idx <= 0) return;
        const auto& child = plan_.patches[static_cast<size_t>(child_idx)];
        auto& c_eng = *patches_[static_cast<size_t>(child_idx)];
        auto& c_act = c_eng.getActiveTilesMutable();
        const int c_ntx = c_eng.getNTilesX(), c_nty = c_eng.getNTilesY();
        const int Gc = child.ghost_margin;
        const int R = child.refinement_ratio;
        const auto& reg = flux_registers_[static_cast<size_t>(child_idx)];

        for (int f = 0; f < 6; ++f) {
            const auto& sh = reg.sheets[static_cast<size_t>(f)];
            for (int cv = 0; cv < sh.nv_coarse; ++cv) {
                for (int cu = 0; cu < sh.nu_coarse; ++cu) {
                    const size_t s_i = static_cast<size_t>(cu) + static_cast<size_t>(cv) * static_cast<size_t>(sh.nu_coarse);
                    if (!sh.is_exposed[s_i] || !sh.coarse_was_recorded[s_i]) continue;
                    for (int rv = 0; rv < R; ++rv) {
                        for (int ru = 0; ru < R; ++ru) {
                            int fli = Gc, flj = Gc, flk = Gc;
                            fineBoundaryLocalCell(child, f, cu * R + ru, cv * R + rv, fli, flj, flk);
                            const int ct_idx = (fli >> 3) + (flj >> 3) * c_ntx + (flk >> 3) * c_ntx * c_nty;
                            if (!c_act[static_cast<size_t>(ct_idx)]) {
                                dilateTileAndNeighbors(c_eng, fli >> 3, flj >> 3, flk >> 3);
                            }
                        }
                    }
                }
            }
        }
    }

    void synchronizeActiveCollarTilesAtLevel(int lvl) {
        if (lvl >= plan_.max_level) return;
        synchronizeActiveCollarTiles();
    }

    // -------------------------------------------------------------------------
    // Pass 1: O(dt^2) Space-Time Conservative & Hydrostatic Halo Prolongation
    // -------------------------------------------------------------------------
    bool evalHydrostaticRef(double z, double& rho_ref, double& p_ref, int& zone_id) const {
        const auto& root_eng = *patches_[0];
        const auto& strat = root_eng.getStratifiedParams();
        if (strat.enabled) {
            double g_mag = std::abs(strat.gravity_z);
            if (g_mag < 1.0e-6) g_mag = 9.81;
            const double z_dom_lo = root_zmin_ + 0.5 * root_dx_;
            const double z_dom_hi = root_zmin_ + (static_cast<double>(root_nz_) - 0.5) * root_dx_;
            const double z_cls = std::clamp(z, z_dom_lo, std::max(z_dom_lo, z_dom_hi));
            if (z_cls > strat.water_surface_z) {
                double z_air = z - strat.water_surface_z;
                p_ref = std::max(1.0, strat.p_atm - strat.air_rho * g_mag * z_air);
                rho_ref = strat.air_rho;
                zone_id = 0;
            } else if (z_cls >= strat.seabed_surface_z) {
                DetailTait64::hydrostaticStateExact(
                    z, strat.water_surface_z, g_mag, strat.p_atm,
                    p_ref, rho_ref, strat.tait_B, strat.tait_gamma, strat.tait_rho0
                );
                zone_id = 1;
            } else {
                double p_bed = 0.0, rho_bed = 0.0;
                DetailTait64::hydrostaticStateExact(
                    strat.seabed_surface_z, strat.water_surface_z, g_mag, strat.p_atm,
                    p_bed, rho_bed, strat.tait_B, strat.tait_gamma, strat.tait_rho0
                );
                double gamma_soil = strat.soil_gamma > 0.0 ? strat.soil_gamma : 4.0;
                double rho0_soil  = strat.soil_density > 0.0 ? strat.soil_density : 2000.0;
                double c0_soil    = strat.soil_c0 > 0.0 ? strat.soil_c0 : 2500.0;
                double B_soil     = (rho0_soil * c0_soil * c0_soil) / gamma_soil;
                double p_cav_soil = strat.soil_p_cav != 0.0 ? strat.soil_p_cav : -1.0e5;
                DetailTait64::soilHydrostaticStateExact(
                    z, strat.seabed_surface_z, p_bed, g_mag, strat.p_atm,
                    p_ref, rho_ref, B_soil, gamma_soil, rho0_soil, p_cav_soil
                );
                zone_id = 2;
            }
            return true;
        }
        return false;
    }

    static inline CollarStateSample interpCollarTime(const PatchCollarBuffer& cb, int32_t slot, double theta) {
        const auto& a = cb.snap_old[static_cast<size_t>(slot)];
        const auto& b = cb.snap_new[static_cast<size_t>(slot)];
        const double w0 = 1.0 - theta;
        const double w1 = theta;
        CollarStateSample r{};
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

    double evalPressureFromCons(double rho, double rhoux, double rhouy, double rhouz, double E,
                                double alpha1, double alpha2, double arho1, double arho2, double z_c) const {
        const auto& root_eng = *patches_[0];
        const double ke = 0.5 * (rhoux * rhoux + rhouy * rhouy + rhouz * rhouz) / std::max(1.0e-8, rho);
        const double e_int = E - ke;
        const double gamma = root_eng.getGamma();
        const auto& mats = root_eng.getMaterialParameters();
        const auto& strat = root_eng.getStratifiedParams();

        if constexpr (IsMultiMaterial) {
            const double a_he = alpha1 + alpha2;
            bool is_water = false;
            bool is_soil = false;
            if (a_he < 0.5) {
                if (strat.enabled) {
                    const double z_dom_lo = root_zmin_ + 0.5 * root_dx_;
                    const double z_dom_hi = root_zmin_ + (static_cast<double>(root_nz_) - 0.5) * root_dx_;
                    const double z_cls = std::clamp(z_c, z_dom_lo, std::max(z_dom_lo, z_dom_hi));
                    if (rho > 1600.0 || (z_cls < strat.seabed_surface_z && rho > 500.0)) is_soil = true;
                    else if (z_cls <= strat.water_surface_z && !(a_he > 0.02 && rho < 100.0)) is_water = true;
                    else if (rho >= 300.0) is_water = true;
                } else if (root_eng.isWaterTait() && !(a_he > 0.02 && rho < 100.0)) {
                    is_water = true;
                }
            }
            if (is_water) {
                const auto& tp = root_eng.getTaitParams();
                if (a_he < 1.0e-8 && tp.variant == TaitVariant::Isentropic) {
                    return DetailTait64::pressureIsentropicExact(rho, tp.B, tp.gamma, tp.rho0, tp.p_cav, tp.p0);
                }
                return MultiMat::getMixturePressureTait<double>(
                    e_int, rho, alpha1, alpha2, arho1, arho2, tp, mats.products, mats.unreacted);
            }
            if (is_soil) {
                double gamma_soil = strat.soil_gamma > 0.0 ? strat.soil_gamma : 4.0;
                double rho0_soil  = strat.soil_density > 0.0 ? strat.soil_density : 2000.0;
                double c0_soil    = strat.soil_c0 > 0.0 ? strat.soil_c0 : 2500.0;
                double B_soil     = (rho0_soil * c0_soil * c0_soil) / gamma_soil;
                double p_cav_soil = strat.soil_p_cav != 0.0 ? strat.soil_p_cav : -1.0e5;
                return DetailTait64::pressureIsentropicExact(rho, B_soil, gamma_soil, rho0_soil, p_cav_soil, strat.p_atm);
            }
            return MultiMat::getMixturePressure<double>(
                e_int, rho, alpha1, alpha2, arho1, arho2, gamma, mats.products, mats.unreacted);
        } else {
            if (strat.enabled) {
                const double z_dom_lo = root_zmin_ + 0.5 * root_dx_;
                const double z_dom_hi = root_zmin_ + (static_cast<double>(root_nz_) - 0.5) * root_dx_;
                const double z_cls = std::clamp(z_c, z_dom_lo, std::max(z_dom_lo, z_dom_hi));
                if (rho > 1600.0 || (z_cls < strat.seabed_surface_z && rho > 500.0)) {
                    double gamma_soil = strat.soil_gamma > 0.0 ? strat.soil_gamma : 4.0;
                    double rho0_soil  = strat.soil_density > 0.0 ? strat.soil_density : 2000.0;
                    double c0_soil    = strat.soil_c0 > 0.0 ? strat.soil_c0 : 2500.0;
                    double B_soil     = (rho0_soil * c0_soil * c0_soil) / gamma_soil;
                    double p_cav_soil = strat.soil_p_cav != 0.0 ? strat.soil_p_cav : -1.0e5;
                    return DetailTait64::pressureIsentropicExact(rho, B_soil, gamma_soil, rho0_soil, p_cav_soil, strat.p_atm);
                }
                if (z_cls <= strat.water_surface_z || rho >= 300.0) {
                    const auto& tp = root_eng.getTaitParams();
                    if (tp.variant == TaitVariant::Isentropic) {
                        return DetailTait64::pressureIsentropicExact(rho, tp.B, tp.gamma, tp.rho0, tp.p_cav, tp.p0);
                    }
                    CellState3D<false> s_tmp{};
                    s_tmp.rho = rho;
                    return getPressure3D<false>(e_int, rho, s_tmp, gamma, mats.products, mats.unreacted, true, &tp);
                }
                return e_int * (gamma - 1.0);
            }
            if (root_eng.isWaterTait()) {
                CellState3D<false> s_tmp{};
                s_tmp.rho = rho;
                return getPressure3D<false>(e_int, rho, s_tmp, gamma, mats.products, mats.unreacted, true, &root_eng.getTaitParams());
            }
            return e_int * (gamma - 1.0);
        }
    }

    double evalTotalEnergyFromPrim(double rho, double ux, double uy, double uz, double p,
                                   double alpha1, double alpha2, double arho1, double arho2, double z_c) const {
        const auto& root_eng = *patches_[0];
        const double ke = 0.5 * rho * (ux * ux + uy * uy + uz * uz);
        const double gamma = root_eng.getGamma();
        const auto& mats = root_eng.getMaterialParameters();
        const auto& strat = root_eng.getStratifiedParams();

        if constexpr (IsMultiMaterial) {
            const double a_he = alpha1 + alpha2;
            bool is_water = false;
            bool is_soil = false;
            if (a_he < 0.5) {
                if (strat.enabled) {
                    const double z_dom_lo = root_zmin_ + 0.5 * root_dx_;
                    const double z_dom_hi = root_zmin_ + (static_cast<double>(root_nz_) - 0.5) * root_dx_;
                    const double z_cls = std::clamp(z_c, z_dom_lo, std::max(z_dom_lo, z_dom_hi));
                    if (rho > 1600.0 || (z_cls < strat.seabed_surface_z && rho > 500.0)) is_soil = true;
                    else if (z_cls <= strat.water_surface_z && !(a_he > 0.02 && rho < 100.0)) is_water = true;
                    else if (rho >= 300.0) is_water = true;
                } else if (root_eng.isWaterTait() && !(a_he > 0.02 && rho < 100.0)) {
                    is_water = true;
                }
            }
            if (is_water) {
                const auto& tp = root_eng.getTaitParams();
                if (a_he < 1.0e-8 && tp.variant == TaitVariant::Isentropic) {
                    return rho * Blast::TaitEOSWater::compute_energy_isentropic(rho, tp.B, tp.gamma, tp.rho0) + ke;
                }
                return MultiMat::getMixtureEnergyTait<double>(
                    p, rho, alpha1, alpha2, arho1, arho2, tp, mats.products, mats.unreacted) + ke;
            }
            if (is_soil) {
                double gamma_soil = strat.soil_gamma > 0.0 ? strat.soil_gamma : 4.0;
                double rho0_soil  = strat.soil_density > 0.0 ? strat.soil_density : 2000.0;
                double c0_soil    = strat.soil_c0 > 0.0 ? strat.soil_c0 : 2500.0;
                double B_soil     = (rho0_soil * c0_soil * c0_soil) / gamma_soil;
                return rho * Blast::TaitEOSWater::compute_energy_isentropic(rho, B_soil, gamma_soil, rho0_soil) + ke;
            }
            return MultiMat::getMixtureEnergy<double>(
                p, rho, alpha1, alpha2, arho1, arho2, gamma, mats.products, mats.unreacted) + ke;
        } else {
            if (strat.enabled) {
                const double z_dom_lo = root_zmin_ + 0.5 * root_dx_;
                const double z_dom_hi = root_zmin_ + (static_cast<double>(root_nz_) - 0.5) * root_dx_;
                const double z_cls = std::clamp(z_c, z_dom_lo, std::max(z_dom_lo, z_dom_hi));
                if (rho > 1600.0 || (z_cls < strat.seabed_surface_z && rho > 500.0)) {
                    double gamma_soil = strat.soil_gamma > 0.0 ? strat.soil_gamma : 4.0;
                    double rho0_soil  = strat.soil_density > 0.0 ? strat.soil_density : 2000.0;
                    double c0_soil    = strat.soil_c0 > 0.0 ? strat.soil_c0 : 2500.0;
                    double B_soil     = (rho0_soil * c0_soil * c0_soil) / gamma_soil;
                    return rho * Blast::TaitEOSWater::compute_energy_isentropic(rho, B_soil, gamma_soil, rho0_soil) + ke;
                }
                if (z_cls <= strat.water_surface_z || rho >= 300.0) {
                    const auto& tp = root_eng.getTaitParams();
                    if (tp.variant == TaitVariant::Isentropic) {
                        return rho * Blast::TaitEOSWater::compute_energy_isentropic(rho, tp.B, tp.gamma, tp.rho0) + ke;
                    }
                    CellState3D<false> s_tmp{};
                    s_tmp.rho = rho;
                    return getEnergy3D<false>(p, rho, s_tmp, gamma, mats.products, mats.unreacted, true, &tp) + ke;
                }
                return p / (gamma - 1.0) + ke;
            }
            if (root_eng.isWaterTait()) {
                CellState3D<false> s_tmp{};
                s_tmp.rho = rho;
                return getEnergy3D<false>(p, rho, s_tmp, gamma, mats.products, mats.unreacted, true, &root_eng.getTaitParams()) + ke;
            }
            return p / (gamma - 1.0) + ke;
        }
    }

    void writeCellPrimitiveAndCons(
        PatchEngine& eng, int li, int lj, int lk,
        double rho, double ux, double uy, double uz, double p, double E,
        double alpha1, double alpha2, double arho1, double arho2
    ) {
        const int ntx = eng.getNTilesX();
        const int nty = eng.getNTilesY();
        const int t = (li >> 3) + (lj >> 3) * ntx + (lk >> 3) * ntx * nty;
        const int c = (li & 7) + ((lj & 7) << 3) + ((lk & 7) << 6);

        auto& st = eng.getStatesPoolMutable()[static_cast<size_t>(t)];
        auto& ut = eng.getUPoolMutable()[static_cast<size_t>(t)];

        st.rho[c] = static_cast<RealType>(rho);
        st.ux[c]  = static_cast<RealType>(ux);
        st.uy[c]  = static_cast<RealType>(uy);
        st.uz[c]  = static_cast<RealType>(uz);
        st.p[c]   = static_cast<RealType>(p);
        st.floor_status[c] = 0;

        ut.rho[c]   = static_cast<RealType>(rho);
        ut.rhoux[c] = static_cast<RealType>(rho * ux);
        ut.rhouy[c] = static_cast<RealType>(rho * uy);
        ut.rhouz[c] = static_cast<RealType>(rho * uz);
        ut.E[c]     = static_cast<RealType>(E);

        if constexpr (IsMultiMaterial) {
            st.alpha1[c] = static_cast<RealType>(alpha1);
            st.alpha2[c] = static_cast<RealType>(alpha2);
            st.arho1[c]  = static_cast<RealType>(arho1);
            st.arho2[c]  = static_cast<RealType>(arho2);

            ut.alpha1[c] = static_cast<RealType>(alpha1);
            ut.alpha2[c] = static_cast<RealType>(alpha2);
            ut.arho1[c]  = static_cast<RealType>(arho1);
            ut.arho2[c]  = static_cast<RealType>(arho2);
        }
    }

    void prolongateChildHalos(int child_idx, double theta) {
        const auto& plist = plan_.prolong_lists[static_cast<size_t>(child_idx)];
        if (plist.empty()) return;

        const auto& child_sm = plan_.patches[static_cast<size_t>(child_idx)];
        auto& child_eng = *patches_[static_cast<size_t>(child_idx)];
        const auto& child_geom = child_eng.getGeomPool();
        const int c_ntx = child_eng.getNTilesX();
        const int c_nty = child_eng.getNTilesY();

        const bool strat_active = patches_[0]->getStratifiedParams().enabled;
        const double amb_rho = patches_[0]->getAmbientRho();
        const double amb_p   = patches_[0]->getAmbientP();
        const int n_entries = static_cast<int>(plist.size());

        #pragma omp parallel for schedule(static)
        for (int idx = 0; idx < n_entries; ++idx) {
            const auto& pe = plist[static_cast<size_t>(idx)];
            const int ct = (pe.dst_local_i >> 3) + (pe.dst_local_j >> 3) * c_ntx + (pe.dst_local_k >> 3) * c_ntx * c_nty;
            const int cc = (pe.dst_local_i & 7) + ((pe.dst_local_j & 7) << 3) + ((pe.dst_local_k & 7) << 6);

            const double z_fine = child_sm.zmin_alloc + (pe.dst_local_k + 0.5) * child_sm.dx;

            // Solid fine ghost cell: write clean solid placeholder (IDW mirror handles fluid reflection)
            if (!child_geom.empty() && child_geom[static_cast<size_t>(ct)].cells[cc].is_boundary) {
                double E_amb = evalTotalEnergyFromPrim(amb_rho, 0.0, 0.0, 0.0, amb_p, 0.0, 0.0, 0.0, 0.0, z_fine);
                writeCellPrimitiveAndCons(child_eng, pe.dst_local_i, pe.dst_local_j, pe.dst_local_k,
                                          amb_rho, 0.0, 0.0, 0.0, amb_p, E_amb, 0.0, 0.0, 0.0, 0.0);
                continue;
            }

            const int d_pidx = pe.donor_patch_index;
            const auto& donor_sm = plan_.patches[static_cast<size_t>(d_pidx)];
            const auto& donor_eng = *patches_[static_cast<size_t>(d_pidx)];
            const auto& donor_geom = donor_eng.getGeomPool();
            const auto& cb = collar_buffers_[static_cast<size_t>(d_pidx)];
            const int d_ntx = donor_eng.getNTilesX();
            const int d_nty = donor_eng.getNTilesY();

            auto is_donor_solid = [&](int li, int lj, int lk) -> bool {
                if (li < 0 || li >= donor_sm.nx_tot || lj < 0 || lj >= donor_sm.ny_tot || lk < 0 || lk >= donor_sm.nz_tot) return true;
                if (donor_geom.empty()) return false;
                int dt_i = (li >> 3) + (lj >> 3) * d_ntx + (lk >> 3) * d_ntx * d_nty;
                int dc_i = (li & 7) + ((lj & 7) << 3) + ((lk & 7) << 6);
                return donor_geom[static_cast<size_t>(dt_i)].cells[dc_i].is_boundary != 0;
            };

            int d_li = pe.donor_local_i;
            int d_lj = pe.donor_local_j;
            int d_lk = pe.donor_local_k;
            bool allow_slopes = true;

            // Staircase mismatch fallback: if coarse donor center is inside obstacle while fine ghost cell is fluid,
            // pick nearest fluid coarse cell in 3x3x3 neighborhood with piecewise-constant fallback.
            if (is_donor_solid(d_li, d_lj, d_lk)) {
                allow_slopes = false;
                double best_d2 = 1.0e30;
                int best_i = d_li, best_j = d_lj, best_k = d_lk;
                bool found_fluid = false;
                const double x_f = child_sm.xmin_alloc + (pe.dst_local_i + 0.5) * child_sm.dx;
                const double y_f = child_sm.ymin_alloc + (pe.dst_local_j + 0.5) * child_sm.dx;
                for (int dk = -1; dk <= 1; ++dk) {
                    for (int dj = -1; dj <= 1; ++dj) {
                        for (int di = -1; di <= 1; ++di) {
                            int ci = d_li + di, cj = d_lj + dj, ck = d_lk + dk;
                            if (is_donor_solid(ci, cj, ck)) continue;
                            if (cb.lookupSlot(ci, cj, ck) < 0) continue;
                            double xc = donor_sm.xmin_alloc + (ci + 0.5) * donor_sm.dx;
                            double yc = donor_sm.ymin_alloc + (cj + 0.5) * donor_sm.dx;
                            double zc = donor_sm.zmin_alloc + (ck + 0.5) * donor_sm.dx;
                            double d2 = (x_f - xc)*(x_f - xc) + (y_f - yc)*(y_f - yc) + (z_fine - zc)*(z_fine - zc);
                            if (d2 < best_d2) {
                                best_d2 = d2;
                                best_i = ci; best_j = cj; best_k = ck;
                                found_fluid = true;
                            }
                        }
                    }
                }
                if (!found_fluid) {
                    double E_amb = evalTotalEnergyFromPrim(amb_rho, 0.0, 0.0, 0.0, amb_p, 0.0, 0.0, 0.0, 0.0, z_fine);
                    writeCellPrimitiveAndCons(child_eng, pe.dst_local_i, pe.dst_local_j, pe.dst_local_k,
                                              amb_rho, 0.0, 0.0, 0.0, amb_p, E_amb, 0.0, 0.0, 0.0, 0.0);
                    continue;
                }
                d_li = best_i; d_lj = best_j; d_lk = best_k;
            }

            const int32_t slot_C = cb.lookupSlot(d_li, d_lj, d_lk);
            const CollarStateSample sC = interpCollarTime(cb, slot_C, theta);

            auto sample_neighbor = [&](int ni, int nj, int nk, bool& valid_fluid) -> CollarStateSample {
                if (!allow_slopes || is_donor_solid(ni, nj, nk)) {
                    valid_fluid = false;
                    return sC;
                }
                int32_t sl = cb.lookupSlot(ni, nj, nk);
                if (sl < 0) {
                    valid_fluid = false;
                    return sC;
                }
                valid_fluid = true;
                return interpCollarTime(cb, sl, theta);
            };

            bool ok_xm = false, ok_xp = false, ok_ym = false, ok_yp = false, ok_zm = false, ok_zp = false;
            const CollarStateSample sXM = sample_neighbor(d_li - 1, d_lj, d_lk, ok_xm);
            const CollarStateSample sXP = sample_neighbor(d_li + 1, d_lj, d_lk, ok_xp);
            const CollarStateSample sYM = sample_neighbor(d_li, d_lj - 1, d_lk, ok_ym);
            const CollarStateSample sYP = sample_neighbor(d_li, d_lj + 1, d_lk, ok_yp);
            const CollarStateSample sZM = sample_neighbor(d_li, d_lj, d_lk - 1, ok_zm);
            const CollarStateSample sZP = sample_neighbor(d_li, d_lj, d_lk + 1, ok_zp);

            const bool gx_ok = ok_xm && ok_xp;
            const bool gy_ok = ok_ym && ok_yp;
            const bool gz_ok = ok_zm && ok_zp;

            if (strat_active) {
                // Well-balanced hydrostatic perturbation prolongation:
                // Prolongate (drho, ux, uy, uz, dp) perturbations and reconstruct on exact hydrostatic reference at z_fine.
                const double z_C  = donor_sm.zmin_alloc + (d_lk + 0.5) * donor_sm.dx;
                const double z_ZM = donor_sm.zmin_alloc + (d_lk - 0.5) * donor_sm.dx;
                const double z_ZP = donor_sm.zmin_alloc + (d_lk + 1.5) * donor_sm.dx;

                double rho0_C = 0.0, p0_C = 0.0, rho0_M = 0.0, p0_M = 0.0, rho0_P = 0.0, p0_P = 0.0, rho0_F = 0.0, p0_F = 0.0;
                int zId_C = 0, zId_M = 0, zId_P = 0, zId_F = 0;
                evalHydrostaticRef(z_C,  rho0_C, p0_C, zId_C);
                evalHydrostaticRef(z_ZM, rho0_M, p0_M, zId_M);
                evalHydrostaticRef(z_ZP, rho0_P, p0_P, zId_P);
                evalHydrostaticRef(z_fine, rho0_F, p0_F, zId_F);

                const bool same_z_zone = gz_ok && (zId_C == zId_M) && (zId_C == zId_P) && (zId_C == zId_F);

                const double drho_C = sC.rho - rho0_C;
                const double dp_C   = sC.p   - p0_C;

                auto ax_slope = [](bool ok, double vM, double vC, double vP) {
                    return ok ? minmod_tvd(vC - vM, vP - vC) : 0.0;
                };

                double drho_f = drho_C +
                    pe.rel_x * ax_slope(gx_ok, sXM.rho - rho0_C, drho_C, sXP.rho - rho0_C) +
                    pe.rel_y * ax_slope(gy_ok, sYM.rho - rho0_C, drho_C, sYP.rho - rho0_C) +
                    pe.rel_z * ax_slope(same_z_zone, sZM.rho - rho0_M, drho_C, sZP.rho - rho0_P);

                double dp_f = dp_C +
                    pe.rel_x * ax_slope(gx_ok, sXM.p - p0_C, dp_C, sXP.p - p0_C) +
                    pe.rel_y * ax_slope(gy_ok, sYM.p - p0_C, dp_C, sYP.p - p0_C) +
                    pe.rel_z * ax_slope(same_z_zone, sZM.p - p0_M, dp_C, sZP.p - p0_P);

                double ux_f = sC.ux +
                    pe.rel_x * ax_slope(gx_ok, sXM.ux, sC.ux, sXP.ux) +
                    pe.rel_y * ax_slope(gy_ok, sYM.ux, sC.ux, sYP.ux) +
                    pe.rel_z * ax_slope(same_z_zone, sZM.ux, sC.ux, sZP.ux);
                double uy_f = sC.uy +
                    pe.rel_x * ax_slope(gx_ok, sXM.uy, sC.uy, sXP.uy) +
                    pe.rel_y * ax_slope(gy_ok, sYM.uy, sC.uy, sYP.uy) +
                    pe.rel_z * ax_slope(same_z_zone, sZM.uy, sC.uy, sZP.uy);
                double uz_f = sC.uz +
                    pe.rel_x * ax_slope(gx_ok, sXM.uz, sC.uz, sXP.uz) +
                    pe.rel_y * ax_slope(gy_ok, sYM.uz, sC.uz, sYP.uz) +
                    pe.rel_z * ax_slope(same_z_zone, sZM.uz, sC.uz, sZP.uz);

                // If fine subcell crosses a material interface (air/water or water/soil), use local hydrostatic + dp_f
                double rho_f = std::max(1.0e-7, rho0_F + ((zId_F == zId_C) ? drho_f : 0.0));
                const double p_fl = (zId_F == 0) ? 1.0e-7
                    : (zId_F == 1 ? (patches_[0]->isWaterTait() ? patches_[0]->getTaitParams().p_cav : Blast::TaitEOSWater::P_CAV)
                                  : (patches_[0]->getStratifiedParams().soil_p_cav != 0.0 ? patches_[0]->getStratifiedParams().soil_p_cav : -1.0e5));
                double p_f   = std::max(p_fl, p0_F + dp_f);

                double a1_f = 0.0, a2_f = 0.0, ar1_f = 0.0, ar2_f = 0.0;
                if constexpr (IsMultiMaterial) {
                    a1_f = std::clamp(sC.alpha1 +
                        pe.rel_x * ax_slope(gx_ok, sXM.alpha1, sC.alpha1, sXP.alpha1) +
                        pe.rel_y * ax_slope(gy_ok, sYM.alpha1, sC.alpha1, sYP.alpha1) +
                        pe.rel_z * ax_slope(same_z_zone, sZM.alpha1, sC.alpha1, sZP.alpha1), 0.0, 1.0);
                    a2_f = std::clamp(sC.alpha2 +
                        pe.rel_x * ax_slope(gx_ok, sXM.alpha2, sC.alpha2, sXP.alpha2) +
                        pe.rel_y * ax_slope(gy_ok, sYM.alpha2, sC.alpha2, sYP.alpha2) +
                        pe.rel_z * ax_slope(same_z_zone, sZM.alpha2, sC.alpha2, sZP.alpha2), 0.0, 1.0 - a1_f);
                    ar1_f = std::clamp(sC.arho1 +
                        pe.rel_x * ax_slope(gx_ok, sXM.arho1, sC.arho1, sXP.arho1) +
                        pe.rel_y * ax_slope(gy_ok, sYM.arho1, sC.arho1, sYP.arho1) +
                        pe.rel_z * ax_slope(same_z_zone, sZM.arho1, sC.arho1, sZP.arho1), 0.0, rho_f);
                    ar2_f = std::clamp(sC.arho2 +
                        pe.rel_x * ax_slope(gx_ok, sXM.arho2, sC.arho2, sXP.arho2) +
                        pe.rel_y * ax_slope(gy_ok, sYM.arho2, sC.arho2, sYP.arho2) +
                        pe.rel_z * ax_slope(same_z_zone, sZM.arho2, sC.arho2, sZP.arho2), 0.0, rho_f - ar1_f);
                }

                const double E_f = evalTotalEnergyFromPrim(rho_f, ux_f, uy_f, uz_f, p_f, a1_f, a2_f, ar1_f, ar2_f, z_fine);
                writeCellPrimitiveAndCons(child_eng, pe.dst_local_i, pe.dst_local_j, pe.dst_local_k,
                                          rho_f, ux_f, uy_f, uz_f, p_f, E_f, a1_f, a2_f, ar1_f, ar2_f);
            } else {
                // Standard Conservative TVD Minmod Prolongation + Zhang-Shu Positivity Scaling
                auto ax_slope = [](bool ok, double vM, double vC, double vP) {
                    return ok ? minmod_tvd(vC - vM, vP - vC) : 0.0;
                };

                const double d_rho =
                    pe.rel_x * ax_slope(gx_ok, sXM.rho, sC.rho, sXP.rho) +
                    pe.rel_y * ax_slope(gy_ok, sYM.rho, sC.rho, sYP.rho) +
                    pe.rel_z * ax_slope(gz_ok, sZM.rho, sC.rho, sZP.rho);
                const double d_rhoux =
                    pe.rel_x * ax_slope(gx_ok, sXM.rhoux, sC.rhoux, sXP.rhoux) +
                    pe.rel_y * ax_slope(gy_ok, sYM.rhoux, sC.rhoux, sYP.rhoux) +
                    pe.rel_z * ax_slope(gz_ok, sZM.rhoux, sC.rhoux, sZP.rhoux);
                const double d_rhouy =
                    pe.rel_x * ax_slope(gx_ok, sXM.rhouy, sC.rhouy, sXP.rhouy) +
                    pe.rel_y * ax_slope(gy_ok, sYM.rhouy, sC.rhouy, sYP.rhouy) +
                    pe.rel_z * ax_slope(gz_ok, sZM.rhouy, sC.rhouy, sZP.rhouy);
                const double d_rhouz =
                    pe.rel_x * ax_slope(gx_ok, sXM.rhouz, sC.rhouz, sXP.rhouz) +
                    pe.rel_y * ax_slope(gy_ok, sYM.rhouz, sC.rhouz, sYP.rhouz) +
                    pe.rel_z * ax_slope(gz_ok, sZM.rhouz, sC.rhouz, sZP.rhouz);
                const double d_E =
                    pe.rel_x * ax_slope(gx_ok, sXM.E, sC.E, sXP.E) +
                    pe.rel_y * ax_slope(gy_ok, sYM.E, sC.E, sYP.E) +
                    pe.rel_z * ax_slope(gz_ok, sZM.E, sC.E, sZP.E);

                double d_a1 = 0.0, d_a2 = 0.0, d_ar1 = 0.0, d_ar2 = 0.0;
                if constexpr (IsMultiMaterial) {
                    d_a1 = pe.rel_x * ax_slope(gx_ok, sXM.alpha1, sC.alpha1, sXP.alpha1) +
                           pe.rel_y * ax_slope(gy_ok, sYM.alpha1, sC.alpha1, sYP.alpha1) +
                           pe.rel_z * ax_slope(gz_ok, sZM.alpha1, sC.alpha1, sZP.alpha1);
                    d_a2 = pe.rel_x * ax_slope(gx_ok, sXM.alpha2, sC.alpha2, sXP.alpha2) +
                           pe.rel_y * ax_slope(gy_ok, sYM.alpha2, sC.alpha2, sYP.alpha2) +
                           pe.rel_z * ax_slope(gz_ok, sZM.alpha2, sC.alpha2, sZP.alpha2);
                    d_ar1 = pe.rel_x * ax_slope(gx_ok, sXM.arho1, sC.arho1, sXP.arho1) +
                            pe.rel_y * ax_slope(gy_ok, sYM.arho1, sC.arho1, sYP.arho1) +
                            pe.rel_z * ax_slope(gz_ok, sZM.arho1, sC.arho1, sZP.arho1);
                    d_ar2 = pe.rel_x * ax_slope(gx_ok, sXM.arho2, sC.arho2, sXP.arho2) +
                            pe.rel_y * ax_slope(gy_ok, sYM.arho2, sC.arho2, sYP.arho2) +
                            pe.rel_z * ax_slope(gz_ok, sZM.arho2, sC.arho2, sZP.arho2);
                }

                // Scale-isolated Zhang-Shu positivity limiter (activates ONLY near vacuum/cavitation/phase-zero limits)
                double theta_pos = 1.0;
                const double rho_min = 1.0e-7;
                const double p_min   = patches_[0]->isWaterTait() ? patches_[0]->getTaitParams().p_cav : 1.0e-7;
                if (sC.rho + d_rho < rho_min && d_rho < 0.0) {
                    theta_pos = std::max(0.0, (sC.rho - rho_min) / (-d_rho));
                }
                if constexpr (IsMultiMaterial) {
                    const double ar0_c = std::max(0.0, sC.rho - sC.arho1 - sC.arho2);
                    const double d_ar0 = d_rho - d_ar1 - d_ar2;
                    if (sC.arho1 + theta_pos * d_ar1 < 0.0 && d_ar1 < 0.0) {
                        theta_pos = std::min(theta_pos, std::max(0.0, sC.arho1 / (-d_ar1)));
                    }
                    if (sC.arho2 + theta_pos * d_ar2 < 0.0 && d_ar2 < 0.0) {
                        theta_pos = std::min(theta_pos, std::max(0.0, sC.arho2 / (-d_ar2)));
                    }
                    if (ar0_c + theta_pos * d_ar0 < 0.0 && d_ar0 < 0.0) {
                        theta_pos = std::min(theta_pos, std::max(0.0, ar0_c / (-d_ar0)));
                    }
                }

                auto check_state_valid = [&](double th, double& out_p) -> bool {
                    double rho_t = sC.rho + th * d_rho;
                    if (rho_t < rho_min) return false;
                    double rx_t = sC.rhoux + th * d_rhoux;
                    double ry_t = sC.rhouy + th * d_rhouy;
                    double rz_t = sC.rhouz + th * d_rhouz;
                    double E_t  = sC.E     + th * d_E;
                    double a1_t = std::clamp(sC.alpha1 + th * d_a1, 0.0, 1.0);
                    double a2_t = std::clamp(sC.alpha2 + th * d_a2, 0.0, 1.0 - a1_t);
                    double ar1_t = std::clamp(sC.arho1 + th * d_ar1, 0.0, rho_t);
                    double ar2_t = std::clamp(sC.arho2 + th * d_ar2, 0.0, rho_t - ar1_t);
                    out_p = evalPressureFromCons(rho_t, rx_t, ry_t, rz_t, E_t, a1_t, a2_t, ar1_t, ar2_t, z_fine);
                    return std::isfinite(out_p) && (out_p >= p_min);
                };

                double p_f = 0.0;
                if (!check_state_valid(theta_pos, p_f)) {
                    double lo = 0.0, hi = theta_pos;
                    for (int iter = 0; iter < 6; ++iter) {
                        double mid = 0.5 * (lo + hi);
                        double p_try = 0.0;
                        if (check_state_valid(mid, p_try)) lo = mid;
                        else hi = mid;
                    }
                    theta_pos = lo;
                    check_state_valid(theta_pos, p_f);
                }

                const double rho_f   = std::max(rho_min, sC.rho + theta_pos * d_rho);
                const double rhoux_f = sC.rhoux + theta_pos * d_rhoux;
                const double rhouy_f = sC.rhouy + theta_pos * d_rhouy;
                const double rhouz_f = sC.rhouz + theta_pos * d_rhouz;
                const double E_f     = sC.E     + theta_pos * d_E;
                const double ux_f    = rhoux_f / rho_f;
                const double uy_f    = rhouy_f / rho_f;
                const double uz_f    = rhouz_f / rho_f;

                double a1_f = 0.0, a2_f = 0.0, ar1_f = 0.0, ar2_f = 0.0;
                if constexpr (IsMultiMaterial) {
                    a1_f  = std::clamp(sC.alpha1 + theta_pos * d_a1, 0.0, 1.0);
                    a2_f  = std::clamp(sC.alpha2 + theta_pos * d_a2, 0.0, 1.0 - a1_f);
                    ar1_f = std::clamp(sC.arho1  + theta_pos * d_ar1, 0.0, rho_f);
                    ar2_f = std::clamp(sC.arho2  + theta_pos * d_ar2, 0.0, rho_f - ar1_f);
                }

                writeCellPrimitiveAndCons(child_eng, pe.dst_local_i, pe.dst_local_j, pe.dst_local_k,
                                          rho_f, ux_f, uy_f, uz_f, p_f, E_f, a1_f, a2_f, ar1_f, ar2_f);
            }
        }
    }

    // -------------------------------------------------------------------------
    // Pass 2: Fine-to-Fine Sibling Halo Exchange (Faces, 12 Edges, 8 Corners)
    // -------------------------------------------------------------------------
    void exchangeSiblingHalos(int lvl) {
        if (lvl < 1 || lvl > plan_.max_level) return;
        exchangeSiblingHalosList(plan_.sibling_copies_by_level[static_cast<size_t>(lvl)]);
    }

    void exchangeSiblingHalosList(const std::vector<SiblingCopyBox3D>& copies) {
        for (const auto& sc : copies) {
            const auto& src_eng = *patches_[static_cast<size_t>(sc.src_patch_index)];
            auto& dst_eng = *patches_[static_cast<size_t>(sc.dst_patch_index)];
            const auto& src_sp = src_eng.getStatesPool();
            const auto& src_up = src_eng.getUPool();
            auto& dst_sp = dst_eng.getStatesPoolMutable();
            auto& dst_up = dst_eng.getUPoolMutable();

            const int s_ntx = src_eng.getNTilesX(), s_nty = src_eng.getNTilesY();
            const int d_ntx = dst_eng.getNTilesX(), d_nty = dst_eng.getNTilesY();
            const int nx_box = static_cast<int>(sc.src_local_box.nx());
            const int ny_box = static_cast<int>(sc.src_local_box.ny());
            const int nz_box = static_cast<int>(sc.src_local_box.nz());

            #pragma omp parallel for collapse(3) schedule(static)
            for (int dk = 0; dk < nz_box; ++dk) {
                for (int dj = 0; dj < ny_box; ++dj) {
                    for (int di = 0; di < nx_box; ++di) {
                        const int si = static_cast<int>(sc.src_local_box.i0) + di;
                        const int sj = static_cast<int>(sc.src_local_box.j0) + dj;
                        const int sk = static_cast<int>(sc.src_local_box.k0) + dk;

                        const int ti = static_cast<int>(sc.dst_local_box.i0) + di;
                        const int tj = static_cast<int>(sc.dst_local_box.j0) + dj;
                        const int tk = static_cast<int>(sc.dst_local_box.k0) + dk;

                        const int st = (si >> 3) + (sj >> 3) * s_ntx + (sk >> 3) * s_ntx * s_nty;
                        const int sc_i = (si & 7) + ((sj & 7) << 3) + ((sk & 7) << 6);
                        const int dt_i = (ti >> 3) + (tj >> 3) * d_ntx + (tk >> 3) * d_ntx * d_nty;
                        const int dc_i = (ti & 7) + ((tj & 7) << 3) + ((tk & 7) << 6);

                        dst_sp[static_cast<size_t>(dt_i)].rho[dc_i] = src_sp[static_cast<size_t>(st)].rho[sc_i];
                        dst_sp[static_cast<size_t>(dt_i)].ux[dc_i]  = src_sp[static_cast<size_t>(st)].ux[sc_i];
                        dst_sp[static_cast<size_t>(dt_i)].uy[dc_i]  = src_sp[static_cast<size_t>(st)].uy[sc_i];
                        dst_sp[static_cast<size_t>(dt_i)].uz[dc_i]  = src_sp[static_cast<size_t>(st)].uz[sc_i];
                        dst_sp[static_cast<size_t>(dt_i)].p[dc_i]   = src_sp[static_cast<size_t>(st)].p[sc_i];
                        dst_sp[static_cast<size_t>(dt_i)].floor_status[dc_i] = src_sp[static_cast<size_t>(st)].floor_status[sc_i];
                        dst_sp[static_cast<size_t>(dt_i)].peak_overpressure[dc_i] = src_sp[static_cast<size_t>(st)].peak_overpressure[sc_i];
                        dst_sp[static_cast<size_t>(dt_i)].peak_impulse[dc_i] = src_sp[static_cast<size_t>(st)].peak_impulse[sc_i];

                        dst_up[static_cast<size_t>(dt_i)].rho[dc_i]   = src_up[static_cast<size_t>(st)].rho[sc_i];
                        dst_up[static_cast<size_t>(dt_i)].rhoux[dc_i] = src_up[static_cast<size_t>(st)].rhoux[sc_i];
                        dst_up[static_cast<size_t>(dt_i)].rhouy[dc_i] = src_up[static_cast<size_t>(st)].rhouy[sc_i];
                        dst_up[static_cast<size_t>(dt_i)].rhouz[dc_i] = src_up[static_cast<size_t>(st)].rhouz[sc_i];
                        dst_up[static_cast<size_t>(dt_i)].E[dc_i]     = src_up[static_cast<size_t>(st)].E[sc_i];

                        if constexpr (IsMultiMaterial) {
                            dst_sp[static_cast<size_t>(dt_i)].alpha1[dc_i] = src_sp[static_cast<size_t>(st)].alpha1[sc_i];
                            dst_sp[static_cast<size_t>(dt_i)].alpha2[dc_i] = src_sp[static_cast<size_t>(st)].alpha2[sc_i];
                            dst_sp[static_cast<size_t>(dt_i)].arho1[dc_i]  = src_sp[static_cast<size_t>(st)].arho1[sc_i];
                            dst_sp[static_cast<size_t>(dt_i)].arho2[dc_i]  = src_sp[static_cast<size_t>(st)].arho2[sc_i];

                            dst_up[static_cast<size_t>(dt_i)].alpha1[dc_i] = src_up[static_cast<size_t>(st)].alpha1[sc_i];
                            dst_up[static_cast<size_t>(dt_i)].alpha2[dc_i] = src_up[static_cast<size_t>(st)].alpha2[sc_i];
                            dst_up[static_cast<size_t>(dt_i)].arho1[dc_i]  = src_up[static_cast<size_t>(st)].arho1[sc_i];
                            dst_up[static_cast<size_t>(dt_i)].arho2[dc_i]  = src_up[static_cast<size_t>(st)].arho2[sc_i];
                        }
                    }
                }
            }
        }
    }

    // -------------------------------------------------------------------------
    // Physical Outer Domain BC Halo Fill (Domain-Flush Faces, Edges, 8 Corners & 1-Cell-Offset Halos)
    // -------------------------------------------------------------------------
    void fillPhysicalDomainHalos(int patch_idx) {
        if (patch_idx <= 0) return;
        const auto& sm = plan_.patches[static_cast<size_t>(patch_idx)];
        const int G = sm.ghost_margin;
        const int h_nx = std::min(sm.nx_tot, sm.nx_int + 2 * G);
        const int h_ny = std::min(sm.ny_tot, sm.ny_int + 2 * G);
        const int h_nz = std::min(sm.nz_tot, sm.nz_int + 2 * G);

        const int64_t dom_nx_lvl = static_cast<int64_t>(root_nx_) * static_cast<int64_t>(sm.cumulative_ratio);
        const int64_t dom_ny_lvl = static_cast<int64_t>(root_ny_) * static_cast<int64_t>(sm.cumulative_ratio);
        const int64_t dom_nz_lvl = static_cast<int64_t>(root_nz_) * static_cast<int64_t>(sm.cumulative_ratio);

        const int64_t alloc_i0 = sm.global_box.i0 - static_cast<int64_t>(G);
        const int64_t alloc_i1 = alloc_i0 + static_cast<int64_t>(h_nx);
        const int64_t alloc_j0 = sm.global_box.j0 - static_cast<int64_t>(G);
        const int64_t alloc_j1 = alloc_j0 + static_cast<int64_t>(h_ny);
        const int64_t alloc_k0 = sm.global_box.k0 - static_cast<int64_t>(G);
        const int64_t alloc_k1 = alloc_k0 + static_cast<int64_t>(h_nz);

        if (alloc_i0 >= 0 && alloc_i1 <= dom_nx_lvl &&
            alloc_j0 >= 0 && alloc_j1 <= dom_ny_lvl &&
            alloc_k0 >= 0 && alloc_k1 <= dom_nz_lvl) {
            return;
        }

        auto& eng = *patches_[static_cast<size_t>(patch_idx)];
        const int ntx = eng.getNTilesX(), nty = eng.getNTilesY();
        const auto& strat = patches_[0]->getStratifiedParams();

        auto copy_with_bc = [&](int dst_i, int dst_j, int dst_k, int src_i, int src_j, int src_k,
                                int axis, int out_sign, BCType3D bc) {
            const int st = (src_i >> 3) + (src_j >> 3) * ntx + (src_k >> 3) * ntx * nty;
            const int sc = (src_i & 7) + ((src_j & 7) << 3) + ((src_k & 7) << 6);

            if (!(axis == 2 && strat.enabled) &&
                (bc == BCType3D::REFLECTIVE || bc == BCType3D::TRANSMISSIVE)) {
                const int dt_i = (dst_i >> 3) + (dst_j >> 3) * ntx + (dst_k >> 3) * ntx * nty;
                const int dc_i = (dst_i & 7) + ((dst_j & 7) << 3) + ((dst_k & 7) << 6);
                const auto& src_sp = eng.getStatesPool()[static_cast<size_t>(st)];
                const auto& src_up = eng.getUPool()[static_cast<size_t>(st)];
                auto& dst_sp = eng.getStatesPoolMutable()[static_cast<size_t>(dt_i)];
                auto& dst_up = eng.getUPoolMutable()[static_cast<size_t>(dt_i)];

                const RealType sgn = (bc == BCType3D::REFLECTIVE) ? static_cast<RealType>(-1.0) : static_cast<RealType>(1.0);
                dst_sp.rho[dc_i] = src_sp.rho[sc];
                dst_sp.ux[dc_i]  = (axis == 0) ? (sgn * src_sp.ux[sc]) : src_sp.ux[sc];
                dst_sp.uy[dc_i]  = (axis == 1) ? (sgn * src_sp.uy[sc]) : src_sp.uy[sc];
                dst_sp.uz[dc_i]  = (axis == 2) ? (sgn * src_sp.uz[sc]) : src_sp.uz[sc];
                dst_sp.p[dc_i]   = src_sp.p[sc];
                dst_sp.floor_status[dc_i] = src_sp.floor_status[sc];

                dst_up.rho[dc_i]   = src_up.rho[sc];
                dst_up.rhoux[dc_i] = (axis == 0) ? (sgn * src_up.rhoux[sc]) : src_up.rhoux[sc];
                dst_up.rhouy[dc_i] = (axis == 1) ? (sgn * src_up.rhouy[sc]) : src_up.rhouy[sc];
                dst_up.rhouz[dc_i] = (axis == 2) ? (sgn * src_up.rhouz[sc]) : src_up.rhouz[sc];
                dst_up.E[dc_i]     = src_up.E[sc];

                if constexpr (IsMultiMaterial) {
                    dst_sp.alpha1[dc_i] = src_sp.alpha1[sc];
                    dst_sp.alpha2[dc_i] = src_sp.alpha2[sc];
                    dst_sp.arho1[dc_i]  = src_sp.arho1[sc];
                    dst_sp.arho2[dc_i]  = src_sp.arho2[sc];

                    dst_up.alpha1[dc_i] = src_up.alpha1[sc];
                    dst_up.alpha2[dc_i] = src_up.alpha2[sc];
                    dst_up.arho1[dc_i]  = src_up.arho1[sc];
                    dst_up.arho2[dc_i]  = src_up.arho2[sc];
                }
                return;
            }

            const auto& sp = eng.getStatesPool()[static_cast<size_t>(st)];

            double rho = static_cast<double>(sp.rho[sc]);
            double ux  = static_cast<double>(sp.ux[sc]);
            double uy  = static_cast<double>(sp.uy[sc]);
            double uz  = static_cast<double>(sp.uz[sc]);
            double p   = static_cast<double>(sp.p[sc]);
            double a1 = 0.0, a2 = 0.0, ar1 = 0.0, ar2 = 0.0;
            if constexpr (IsMultiMaterial) {
                a1  = static_cast<double>(sp.alpha1[sc]);
                a2  = static_cast<double>(sp.alpha2[sc]);
                ar1 = static_cast<double>(sp.arho1[sc]);
                ar2 = static_cast<double>(sp.arho2[sc]);
            }

            if (bc == BCType3D::REFLECTIVE) {
                if (axis == 0) ux = -ux;
                else if (axis == 1) uy = -uy;
                else uz = -uz;
            }

            const double z_dst = sm.zmin_alloc + (dst_k + 0.5) * sm.dx;
            if (axis == 2 && strat.enabled) {
                double rho_h = rho, p_h = p;
                int z_id = 0;
                const double z_src = sm.zmin_alloc + (src_k + 0.5) * sm.dx;
                double rho_src_h = rho, p_src_h = p;
                int z_src_id = 0;
                evalHydrostaticRef(z_src, rho_src_h, p_src_h, z_src_id);
                evalHydrostaticRef(z_dst, rho_h, p_h, z_id);
                const double p_fl = (z_id == 0) ? 1.0e-7
                    : (z_id == 1 ? (patches_[0]->isWaterTait() ? patches_[0]->getTaitParams().p_cav : Blast::TaitEOSWater::P_CAV)
                                 : (strat.soil_p_cav != 0.0 ? strat.soil_p_cav : -1.0e5));
                p = std::max(p_fl, p_h + (p - p_src_h));
                rho = std::max(1.0e-7, rho_h + ((z_id == z_src_id) ? (rho - rho_src_h) : 0.0));
            } else if (bc == BCType3D::OUTFLOW_RIEMANN || bc == BCType3D::TERMINATE) {
                const double nx_o = (axis == 0) ? static_cast<double>(out_sign) : 0.0;
                const double ny_o = (axis == 1) ? static_cast<double>(out_sign) : 0.0;
                const double nz_o = (axis == 2) ? static_cast<double>(out_sign) : 0.0;
                const double un_int = ux * nx_o + uy * ny_o + uz * nz_o;
                const double p_amb = eng.getAmbientP();
                const double rho_amb = eng.getAmbientRho();
                const double gamma = eng.getGamma();
                const double c_loc = std::sqrt(std::max(1.0e-6, gamma * p / std::max(1.0e-6, rho)));
                const double Z = std::max(1.0e-4, rho * c_loc);
                double un_g = un_int;
                double p_g = p;
                if (un_int < c_loc) {
                    if (un_int > 0.0) {
                        un_g = un_int + (p - p_amb) / Z;
                        p_g = p_amb;
                    } else {
                        const double dp_p = p - p_amb;
                        un_g = 0.5 * (un_int + dp_p / Z);
                        p_g = std::max(1.0e-7, p_amb + 0.5 * (dp_p + Z * un_int));
                    }
                    rho = (un_int > 0.0) ? std::max(1.0e-7, rho + (p_g - p) / (c_loc * c_loc)) : rho_amb;
                    ux += (un_g - un_int) * nx_o;
                    uy += (un_g - un_int) * ny_o;
                    uz += (un_g - un_int) * nz_o;
                    p = p_g;
                }
            }

            const double E = evalTotalEnergyFromPrim(rho, ux, uy, uz, p, a1, a2, ar1, ar2, z_dst);
            writeCellPrimitiveAndCons(eng, dst_i, dst_j, dst_k, rho, ux, uy, uz, p, E, a1, a2, ar1, ar2);
        };

        const int j_in0 = static_cast<int>(std::max<int64_t>(0, -alloc_j0));
        const int j_in1 = static_cast<int>(std::min<int64_t>(h_ny, dom_ny_lvl - alloc_j0));
        const int k_in0 = static_cast<int>(std::max<int64_t>(0, -alloc_k0));
        const int k_in1 = static_cast<int>(std::min<int64_t>(h_nz, dom_nz_lvl - alloc_k0));

        // 1. Pass X: fill out-of-domain gi < 0 and gi >= dom_nx_lvl across all in-domain (lj, lk) (including Y/Z halos)
        if (alloc_i0 < 0) {
            const BCType3D bc = root_bcs_[0];
            const int li_dom0 = static_cast<int>(-alloc_i0); // local index of gi == 0
            for (int lk = k_in0; lk < k_in1; ++lk) {
                for (int lj = j_in0; lj < j_in1; ++lj) {
                    for (int li = li_dom0 - 1; li >= 0; --li) {
                        const int src_i = (bc == BCType3D::REFLECTIVE)
                            ? std::clamp(2 * li_dom0 - 1 - li, li_dom0, h_nx - 1)
                            : std::clamp(li_dom0, 0, h_nx - 1);
                        copy_with_bc(li, lj, lk, src_i, lj, lk, 0, -1, bc);
                    }
                }
            }
        }
        if (alloc_i1 > dom_nx_lvl) {
            const BCType3D bc = root_bcs_[1];
            const int li_dom1 = static_cast<int>(dom_nx_lvl - alloc_i0); // local index of gi == dom_nx_lvl
            for (int lk = k_in0; lk < k_in1; ++lk) {
                for (int lj = j_in0; lj < j_in1; ++lj) {
                    for (int li = li_dom1; li < sm.nx_tot; ++li) {
                        const int src_i = (bc == BCType3D::REFLECTIVE)
                            ? std::clamp(2 * li_dom1 - 1 - li, 0, li_dom1 - 1)
                            : std::clamp(li_dom1 - 1, 0, h_nx - 1);
                        copy_with_bc(li, lj, lk, src_i, lj, lk, 0, +1, bc);
                    }
                }
            }
        }

        // 2. Pass Y: fill out-of-domain gj < 0 and gj >= dom_ny_lvl across all li in [0, x_span) (covering X-Y edges)
        const int x_span = (alloc_i1 > dom_nx_lvl) ? sm.nx_tot : h_nx;
        if (alloc_j0 < 0) {
            const BCType3D bc = root_bcs_[2];
            const int lj_dom0 = static_cast<int>(-alloc_j0);
            for (int lk = k_in0; lk < k_in1; ++lk) {
                for (int lj = lj_dom0 - 1; lj >= 0; --lj) {
                    const int src_j = (bc == BCType3D::REFLECTIVE)
                        ? std::clamp(2 * lj_dom0 - 1 - lj, lj_dom0, h_ny - 1)
                        : std::clamp(lj_dom0, 0, h_ny - 1);
                    for (int li = 0; li < x_span; ++li) {
                        copy_with_bc(li, lj, lk, li, src_j, lk, 1, -1, bc);
                    }
                }
            }
        }
        if (alloc_j1 > dom_ny_lvl) {
            const BCType3D bc = root_bcs_[3];
            const int lj_dom1 = static_cast<int>(dom_ny_lvl - alloc_j0);
            for (int lk = k_in0; lk < k_in1; ++lk) {
                for (int lj = lj_dom1; lj < sm.ny_tot; ++lj) {
                    const int src_j = (bc == BCType3D::REFLECTIVE)
                        ? std::clamp(2 * lj_dom1 - 1 - lj, 0, lj_dom1 - 1)
                        : std::clamp(lj_dom1 - 1, 0, h_ny - 1);
                    for (int li = 0; li < x_span; ++li) {
                        copy_with_bc(li, lj, lk, li, src_j, lk, 1, +1, bc);
                    }
                }
            }
        }

        // 3. Pass Z: fill out-of-domain gk < 0 and gk >= dom_nz_lvl across all (li, lj) (covering X-Z, Y-Z edges & 8 corners)
        const int y_span = (alloc_j1 > dom_ny_lvl) ? sm.ny_tot : h_ny;
        if (alloc_k0 < 0) {
            const BCType3D bc = root_bcs_[4];
            const int lk_dom0 = static_cast<int>(-alloc_k0);
            for (int lk = lk_dom0 - 1; lk >= 0; --lk) {
                const int src_k = (bc == BCType3D::REFLECTIVE)
                    ? std::clamp(2 * lk_dom0 - 1 - lk, lk_dom0, h_nz - 1)
                    : std::clamp(lk_dom0, 0, h_nz - 1);
                for (int lj = 0; lj < y_span; ++lj) {
                    for (int li = 0; li < x_span; ++li) {
                        copy_with_bc(li, lj, lk, li, lj, src_k, 2, -1, bc);
                    }
                }
            }
        }
        if (alloc_k1 > dom_nz_lvl) {
            const BCType3D bc = root_bcs_[5];
            const int lk_dom1 = static_cast<int>(dom_nz_lvl - alloc_k0);
            for (int lk = lk_dom1; lk < sm.nz_tot; ++lk) {
                const int src_k = (bc == BCType3D::REFLECTIVE)
                    ? std::clamp(2 * lk_dom1 - 1 - lk, 0, lk_dom1 - 1)
                    : std::clamp(lk_dom1 - 1, 0, h_nz - 1);
                for (int lj = 0; lj < y_span; ++lj) {
                    for (int li = 0; li < x_span; ++li) {
                        copy_with_bc(li, lj, lk, li, lj, src_k, 2, +1, bc);
                    }
                }
            }
        }
    }

    // -------------------------------------------------------------------------
    // Berger-Colella 10-Component Additive Reflux & Conservative Restriction
    // -------------------------------------------------------------------------
    struct RefluxLeafCellSlot {
        int patch_id;
        int tile_idx;
        int cell_idx;
        double vol;
    };

    void collectUncoveredFluidLeafSlots(
        int p_id, int li, int lj, int lk,
        RefluxLeafCellSlot* slots, int max_slots, int& n_slots
    ) const {
        if (n_slots >= max_slots) return;
        const auto& sm = plan_.patches[static_cast<size_t>(p_id)];
        const int G = sm.ghost_margin;
        if (li < G || li >= G + sm.nx_int ||
            lj < G || lj >= G + sm.ny_int ||
            lk < G || lk >= G + sm.nz_int) {
            return;
        }
        const auto& eng = *patches_[static_cast<size_t>(p_id)];
        const auto& geom = eng.getGeomPool();
        const int ntx = eng.getNTilesX();
        const int nty = eng.getNTilesY();
        const int t = (li >> 3) + (lj >> 3) * ntx + (lk >> 3) * ntx * nty;
        const int c = (li & 7) + ((lj & 7) << 3) + ((lk & 7) << 6);
        if (!geom.empty() && geom[static_cast<size_t>(t)].cells[c].is_boundary) {
            return;
        }
        if (!patch_covered_cells_[static_cast<size_t>(p_id)][static_cast<size_t>(t) * TILE_CELLS_3D + static_cast<size_t>(c)]) {
            slots[n_slots++] = {p_id, t, c, sm.dx * sm.dx * sm.dx};
            return;
        }
        if (sm.level >= plan_.max_level) return;

        const int64_t gi = sm.global_box.i0 + static_cast<int64_t>(li - G);
        const int64_t gj = sm.global_box.j0 + static_cast<int64_t>(lj - G);
        const int64_t gk = sm.global_box.k0 + static_cast<int64_t>(lk - G);
        for (int gc_id : patches_by_level_[static_cast<size_t>(sm.level + 1)]) {
            const auto& gc_sm = plan_.patches[static_cast<size_t>(gc_id)];
            if (plan_.patches[static_cast<size_t>(gc_sm.parent_patch_index)].cumulative_ratio != sm.cumulative_ratio) {
                continue;
            }
            if (gi >= gc_sm.parent_global_box.i0 && gi < gc_sm.parent_global_box.i1 &&
                gj >= gc_sm.parent_global_box.j0 && gj < gc_sm.parent_global_box.j1 &&
                gk >= gc_sm.parent_global_box.k0 && gk < gc_sm.parent_global_box.k1) {
                const int Rg = gc_sm.refinement_ratio;
                const int Gg = gc_sm.ghost_margin;
                const int base_i = static_cast<int>(gi * Rg - gc_sm.global_box.i0) + Gg;
                const int base_j = static_cast<int>(gj * Rg - gc_sm.global_box.j0) + Gg;
                const int base_k = static_cast<int>(gk * Rg - gc_sm.global_box.k0) + Gg;
                for (int rk = 0; rk < Rg; ++rk) {
                    for (int rj = 0; rj < Rg; ++rj) {
                        for (int ri = 0; ri < Rg; ++ri) {
                            collectUncoveredFluidLeafSlots(
                                gc_id, base_i + ri, base_j + rj, base_k + rk,
                                slots, max_slots, n_slots);
                        }
                    }
                }
                return;
            }
        }
    }

    void absorbRefluxSpeciesDiscrepancyOnChildFace(
        int child_idx, int f, int cu, int cv,
        double& rem_M1, double& rem_M2, bool& any_fine_dirty
    ) {
        if constexpr (!IsMultiMaterial) {
            (void)child_idx; (void)f; (void)cu; (void)cv;
            (void)rem_M1; (void)rem_M2; (void)any_fine_dirty;
            return;
        } else {
            const auto& child_sm = plan_.patches[static_cast<size_t>(child_idx)];
            const int R = child_sm.refinement_ratio;
            const int in_di[6] = {+1, -1,  0,  0,  0,  0};
            const int in_dj[6] = { 0,  0, +1, -1,  0,  0};
            const int in_dk[6] = { 0,  0,  0,  0, +1, -1};
            constexpr int MAX_SLOTS = 256;
            RefluxLeafCellSlot slots[MAX_SLOTS];

            const int max_depth = std::min(8, std::max(R, 4));
            for (int depth = 0; depth < max_depth && (std::abs(rem_M1) > 1.0e-30 || std::abs(rem_M2) > 1.0e-30); ++depth) {
                int n_slots = 0;
                for (int rv = 0; rv < R; ++rv) {
                    for (int ru = 0; ru < R; ++ru) {
                        int fli = 0, flj = 0, flk = 0;
                        fineBoundaryLocalCell(child_sm, f, cu * R + ru, cv * R + rv, fli, flj, flk);
                        collectUncoveredFluidLeafSlots(
                            child_idx,
                            fli + depth * in_di[f],
                            flj + depth * in_dj[f],
                            flk + depth * in_dk[f],
                            slots, MAX_SLOTS, n_slots);
                    }
                }
                if (n_slots == 0) continue;

                auto distribute_species = [&](int sp_idx, double& rem_M) {
                    if (std::abs(rem_M) <= 1.0e-30) return;
                    double cap_total = 0.0;
                    double caps[MAX_SLOTS];
                    for (int s = 0; s < n_slots; ++s) {
                        const auto& ut_f = patches_[static_cast<size_t>(slots[s].patch_id)]->getUPool()[static_cast<size_t>(slots[s].tile_idx)];
                        const int c_f = slots[s].cell_idx;
                        const double rho_f = std::max(0.0, static_cast<double>(ut_f.rho[c_f]));
                        const double m1_f  = std::clamp(static_cast<double>(ut_f.arho1[c_f]), 0.0, rho_f);
                        const double m2_f  = std::clamp(static_cast<double>(ut_f.arho2[c_f]), 0.0, std::max(0.0, rho_f - m1_f));
                        const double avail = (rem_M > 0.0)
                            ? std::max(0.0, rho_f - m1_f - m2_f)
                            : ((sp_idx == 1) ? m1_f : m2_f);
                        caps[s] = avail * slots[s].vol;
                        cap_total += caps[s];
                    }
                    if (cap_total <= 1.0e-30) return;

                    const double frac = std::min(1.0, std::abs(rem_M) / cap_total);
                    const double sign = (rem_M >= 0.0) ? 1.0 : -1.0;
                    for (int s = 0; s < n_slots; ++s) {
                        if (caps[s] <= 0.0) continue;
                        auto& ut_f = patches_[static_cast<size_t>(slots[s].patch_id)]->getUPoolMutable()[static_cast<size_t>(slots[s].tile_idx)];
                        const int c_f = slots[s].cell_idx;
                        const RealType rho_r = std::max(static_cast<RealType>(0.0), ut_f.rho[c_f]);
                        const double dm_dens = (sign * frac * caps[s]) / slots[s].vol;
                        if (sp_idx == 1) {
                            const double old_v = static_cast<double>(ut_f.arho1[c_f]);
                            const RealType max_v = std::max(static_cast<RealType>(0.0), rho_r - std::max(static_cast<RealType>(0.0), ut_f.arho2[c_f]));
                            const RealType new_v = std::clamp(static_cast<RealType>(old_v + dm_dens), static_cast<RealType>(0.0), max_v);
                            ut_f.arho1[c_f] = new_v;
                            rem_M -= (static_cast<double>(new_v) - old_v) * slots[s].vol;
                        } else {
                            const double old_v = static_cast<double>(ut_f.arho2[c_f]);
                            const RealType max_v = std::max(static_cast<RealType>(0.0), rho_r - std::max(static_cast<RealType>(0.0), ut_f.arho1[c_f]));
                            const RealType new_v = std::clamp(static_cast<RealType>(old_v + dm_dens), static_cast<RealType>(0.0), max_v);
                            ut_f.arho2[c_f] = new_v;
                            rem_M -= (static_cast<double>(new_v) - old_v) * slots[s].vol;
                        }
                        dirty_tiles_scratch_[static_cast<size_t>(slots[s].patch_id)][static_cast<size_t>(slots[s].tile_idx)] = 1;
                        any_fine_dirty = true;
                    }
                };

                if (rem_M1 < 0.0) distribute_species(1, rem_M1);
                if (rem_M2 < 0.0) distribute_species(2, rem_M2);
                if (rem_M1 > 0.0) distribute_species(1, rem_M1);
                if (rem_M2 > 0.0) distribute_species(2, rem_M2);
            }
        }
    }

    bool applyChildRefluxToCoarseU(int child_idx) {
        const auto& reg = flux_registers_[static_cast<size_t>(child_idx)];
        constexpr int NC = FluxRegister3D<IsMultiMaterial>::NUM_COMP;
        bool any_fine_dirty = false;

        for (int f = 0; f < 6; ++f) {
            const auto& sh = reg.sheets[static_cast<size_t>(f)];
            const size_t n_coarse = sh.is_exposed.size();
            const int nu_c = std::max(1, sh.nu_coarse);
            for (size_t s_i = 0; s_i < n_coarse; ++s_i) {
                if (!sh.is_exposed[s_i]) continue;
                const int owner_p = sh.exterior_patch_idx[s_i];
                if (owner_p < 0) continue;

                const auto& owner_sm = plan_.patches[static_cast<size_t>(owner_p)];
                auto& owner_eng = *patches_[static_cast<size_t>(owner_p)];
                const auto& geom = owner_eng.getGeomPool();
                const int ntx = owner_eng.getNTilesX();
                const int nty = owner_eng.getNTilesY();

                const int li = sh.exterior_local_i[s_i];
                const int lj = sh.exterior_local_j[s_i];
                const int lk = sh.exterior_local_k[s_i];
                const int t = (li >> 3) + (lj >> 3) * ntx + (lk >> 3) * ntx * nty;
                const int c = (li & 7) + ((lj & 7) << 3) + ((lk & 7) << 6);

                if (!geom.empty() && geom[static_cast<size_t>(t)].cells[c].is_boundary) continue;

                const double V_c = owner_sm.dx * owner_sm.dx * owner_sm.dx;
                const double inv_Vc = 1.0 / V_c;
                const double* dF = &sh.delta_F[s_i * NC];
                auto& ut = owner_eng.getUPoolMutable()[static_cast<size_t>(t)];

                ut.rho[c]   = static_cast<RealType>(static_cast<double>(ut.rho[c])   + dF[0] * inv_Vc);
                ut.rhoux[c] = static_cast<RealType>(static_cast<double>(ut.rhoux[c]) + dF[1] * inv_Vc);
                ut.rhouy[c] = static_cast<RealType>(static_cast<double>(ut.rhouy[c]) + dF[2] * inv_Vc);
                ut.rhouz[c] = static_cast<RealType>(static_cast<double>(ut.rhouz[c]) + dF[3] * inv_Vc);
                ut.E[c]     = static_cast<RealType>(static_cast<double>(ut.E[c])     + dF[4] * inv_Vc);

                if constexpr (IsMultiMaterial) {
                    // Retrieve t^n pre-step alpha_old for exact -alpha * div(u) free-stream cancellation
                    double a1_old = static_cast<double>(ut.alpha1[c]);
                    double a2_old = static_cast<double>(ut.alpha2[c]);
                    const auto& cb = collar_buffers_[static_cast<size_t>(owner_p)];
                    const int32_t slot = cb.lookupSlot(li, lj, lk);
                    if (slot >= 0) {
                        a1_old = cb.snap_old[static_cast<size_t>(slot)].alpha1;
                        a2_old = cb.snap_old[static_cast<size_t>(slot)].alpha2;
                    }
                    ut.alpha1[c] = static_cast<RealType>(static_cast<double>(ut.alpha1[c]) + (dF[5] - a1_old * dF[9]) * inv_Vc);
                    ut.alpha2[c] = static_cast<RealType>(static_cast<double>(ut.alpha2[c]) + (dF[6] - a2_old * dF[9]) * inv_Vc);

                    const double rho_cap = std::max(0.0, static_cast<double>(ut.rho[c]));
                    const double m1_raw = static_cast<double>(ut.arho1[c]) + dF[7] * inv_Vc;
                    const double m2_raw = static_cast<double>(ut.arho2[c]) + dF[8] * inv_Vc;
                    if (m1_raw < 0.0 || m2_raw < 0.0 || (m1_raw + m2_raw) > rho_cap) {
                        double m1_cl = std::clamp(m1_raw, 0.0, rho_cap);
                        double m2_cl = std::clamp(m2_raw, 0.0, std::max(0.0, rho_cap - m1_cl));
                        if (m1_raw > 0.0 && m2_raw > 0.0 && (m1_raw + m2_raw) > rho_cap) {
                            const double s_m = m1_raw + m2_raw;
                            m1_cl = (m1_raw / s_m) * rho_cap;
                            m2_cl = std::max(0.0, rho_cap - m1_cl);
                        }
                        const RealType ar1_st = std::clamp(static_cast<RealType>(m1_cl), static_cast<RealType>(0.0), std::max(static_cast<RealType>(0.0), ut.rho[c]));
                        const RealType ar2_st = std::clamp(static_cast<RealType>(m2_cl), static_cast<RealType>(0.0), std::max(static_cast<RealType>(0.0), ut.rho[c] - ar1_st));
                        ut.arho1[c] = ar1_st;
                        ut.arho2[c] = ar2_st;
                        double rem_M1 = (m1_raw - static_cast<double>(ar1_st)) * V_c;
                        double rem_M2 = (m2_raw - static_cast<double>(ar2_st)) * V_c;
                        const int cu = static_cast<int>(s_i % static_cast<size_t>(nu_c));
                        const int cv = static_cast<int>(s_i / static_cast<size_t>(nu_c));
                        absorbRefluxSpeciesDiscrepancyOnChildFace(child_idx, f, cu, cv, rem_M1, rem_M2, any_fine_dirty);
                    } else {
                        ut.arho1[c] = static_cast<RealType>(m1_raw);
                        ut.arho2[c] = static_cast<RealType>(m2_raw);
                    }
                }

                dirty_tiles_scratch_[static_cast<size_t>(owner_p)][static_cast<size_t>(t)] = 1;
            }
        }
        return any_fine_dirty;
    }

    void restrictChildToCoarse(int child_idx) {
        const auto& rlist = plan_.restrict_blocks_by_child[static_cast<size_t>(child_idx)];
        if (rlist.empty()) return;

        const auto& child_sm = plan_.patches[static_cast<size_t>(child_idx)];
        const auto& child_eng = *patches_[static_cast<size_t>(child_idx)];
        const auto& c_up = child_eng.getUPool();
        const auto& c_sp = child_eng.getStatesPool();
        const auto& c_geom = child_eng.getGeomPool();
        const int c_ntx = child_eng.getNTilesX();
        const int c_nty = child_eng.getNTilesY();
        const int R = child_sm.refinement_ratio;

        const bool strat_active = patches_[0]->getStratifiedParams().enabled;
        const int n_blocks = static_cast<int>(rlist.size());
        #pragma omp parallel for schedule(static)
        for (int b = 0; b < n_blocks; ++b) {
            const auto& rb = rlist[static_cast<size_t>(b)];
            const auto& coarse_sm = plan_.patches[static_cast<size_t>(rb.coarse_patch_index)];
            auto& p_eng = *patches_[static_cast<size_t>(rb.coarse_patch_index)];
            const auto& p_geom = p_eng.getGeomPool();
            const int p_ntx = p_eng.getNTilesX();
            const int p_nty = p_eng.getNTilesY();

            const int pt = (rb.coarse_local_i >> 3) + (rb.coarse_local_j >> 3) * p_ntx + (rb.coarse_local_k >> 3) * p_ntx * p_nty;
            const int pc = (rb.coarse_local_i & 7) + ((rb.coarse_local_j & 7) << 3) + ((rb.coarse_local_k & 7) << 6);
            if (!p_geom.empty() && p_geom[static_cast<size_t>(pt)].cells[pc].is_boundary) {
                continue;
            }

            double sum_rho = 0.0, sum_rx = 0.0, sum_ry = 0.0, sum_rz = 0.0, sum_E = 0.0;
            double sum_a1 = 0.0, sum_a2 = 0.0, sum_ar1 = 0.0, sum_ar2 = 0.0;
            double sum_rho0_f = 0.0, sum_E0_f = 0.0;
            double rho0_c = 0.0, p0_c = 0.0;
            int zId_c = -1;
            bool same_hydro_zone = strat_active;
            const double z_coarse = coarse_sm.zmin_alloc + (static_cast<double>(rb.coarse_local_k) + 0.5) * coarse_sm.dx;
            if (strat_active) {
                evalHydrostaticRef(z_coarse, rho0_c, p0_c, zId_c);
            }

            double max_op = 0.0, max_imp = 0.0;
            int fluid_cnt = 0;

            for (int rk = 0; rk < R; ++rk) {
                int fk = rb.child_local_k0 + rk;
                double rho0_fk = 0.0, p0_fk = 0.0, E0_fk = 0.0;
                if (same_hydro_zone) {
                    const double z_fk = child_sm.zmin_alloc + (static_cast<double>(fk) + 0.5) * child_sm.dx;
                    int zId_fk = -1;
                    evalHydrostaticRef(z_fk, rho0_fk, p0_fk, zId_fk);
                    if (zId_fk != zId_c) {
                        same_hydro_zone = false;
                    } else {
                        E0_fk = evalTotalEnergyFromPrim(rho0_fk, 0.0, 0.0, 0.0, p0_fk, 0.0, 0.0, 0.0, 0.0, z_fk);
                    }
                }
                for (int rj = 0; rj < R; ++rj) {
                    int fj = rb.child_local_j0 + rj;
                    for (int ri = 0; ri < R; ++ri) {
                        int fi = rb.child_local_i0 + ri;
                        int ct = (fi >> 3) + (fj >> 3) * c_ntx + (fk >> 3) * c_ntx * c_nty;
                        int cc = (fi & 7) + ((fj & 7) << 3) + ((fk & 7) << 6);
                        if (!c_geom.empty() && c_geom[static_cast<size_t>(ct)].cells[cc].is_boundary) continue;

                        sum_rho += static_cast<double>(c_up[static_cast<size_t>(ct)].rho[cc]);
                        sum_rx  += static_cast<double>(c_up[static_cast<size_t>(ct)].rhoux[cc]);
                        sum_ry  += static_cast<double>(c_up[static_cast<size_t>(ct)].rhouy[cc]);
                        sum_rz  += static_cast<double>(c_up[static_cast<size_t>(ct)].rhouz[cc]);
                        sum_E   += static_cast<double>(c_up[static_cast<size_t>(ct)].E[cc]);
                        sum_rho0_f += rho0_fk;
                        sum_E0_f   += E0_fk;
                        max_op  = std::max(max_op,  static_cast<double>(c_sp[static_cast<size_t>(ct)].peak_overpressure[cc]));
                        max_imp = std::max(max_imp, static_cast<double>(c_sp[static_cast<size_t>(ct)].peak_impulse[cc]));
                        if constexpr (IsMultiMaterial) {
                            sum_a1  += static_cast<double>(c_up[static_cast<size_t>(ct)].alpha1[cc]);
                            sum_a2  += static_cast<double>(c_up[static_cast<size_t>(ct)].alpha2[cc]);
                            sum_ar1 += static_cast<double>(c_up[static_cast<size_t>(ct)].arho1[cc]);
                            sum_ar2 += static_cast<double>(c_up[static_cast<size_t>(ct)].arho2[cc]);
                        }
                        ++fluid_cnt;
                    }
                }
            }

            if (fluid_cnt > 0) {
                const double inv_cnt = 1.0 / static_cast<double>(fluid_cnt);
                auto& put = p_eng.getUPoolMutable()[static_cast<size_t>(pt)];
                auto& pst = p_eng.getStatesPoolMutable()[static_cast<size_t>(pt)];

                double rho_out = sum_rho * inv_cnt;
                double E_out   = sum_E   * inv_cnt;
                if (same_hydro_zone && ((sum_a1 + sum_a2) * inv_cnt < 1.0e-4)) {
                    const double E0_c = evalTotalEnergyFromPrim(rho0_c, 0.0, 0.0, 0.0, p0_c, 0.0, 0.0, 0.0, 0.0, z_coarse);
                    rho_out = std::max(1.0e-8, rho0_c + (sum_rho - sum_rho0_f) * inv_cnt);
                    E_out   = E0_c   + (sum_E   - sum_E0_f)   * inv_cnt;
                }

                put.rho[pc]   = static_cast<RealType>(rho_out);
                put.rhoux[pc] = static_cast<RealType>(sum_rx  * inv_cnt);
                put.rhouy[pc] = static_cast<RealType>(sum_ry  * inv_cnt);
                put.rhouz[pc] = static_cast<RealType>(sum_rz  * inv_cnt);
                put.E[pc]     = static_cast<RealType>(E_out);
                pst.peak_overpressure[pc] = std::max(pst.peak_overpressure[pc], static_cast<RealType>(max_op));
                pst.peak_impulse[pc]      = std::max(pst.peak_impulse[pc],      static_cast<RealType>(max_imp));

                if constexpr (IsMultiMaterial) {
                    put.alpha1[pc] = static_cast<RealType>(sum_a1  * inv_cnt);
                    put.alpha2[pc] = static_cast<RealType>(sum_a2  * inv_cnt);
                    put.arho1[pc]  = static_cast<RealType>(sum_ar1 * inv_cnt);
                    put.arho2[pc]  = static_cast<RealType>(sum_ar2 * inv_cnt);
                }

                #pragma omp atomic write
                dirty_tiles_scratch_[static_cast<size_t>(rb.coarse_patch_index)][static_cast<size_t>(pt)] = 1;
            }
        }
    }

    void recoverDirtyTilesAtLevel(int lvl) {
        for (int p_idx : patches_by_level_[static_cast<size_t>(lvl)]) {
            recoverDirtyTilesOnPatch(p_idx);
        }
    }

    void recoverDirtyTilesOnPatch(int p_idx) {
        auto& eng = *patches_[static_cast<size_t>(p_idx)];
        const auto& sm = plan_.patches[static_cast<size_t>(p_idx)];
        const auto& dirty = dirty_tiles_scratch_[static_cast<size_t>(p_idx)];
        const int ntx = eng.getNTilesX();
        const int nty = eng.getNTilesY();
        const int G = sm.ghost_margin;
        const int total_tiles = static_cast<int>(dirty.size());

        bool any_dirty = false;
        for (uint8_t d : dirty) if (d) { any_dirty = true; break; }
        if (!any_dirty) return;

        auto& up = eng.getUPoolMutable();
        auto& sp = eng.getStatesPoolMutable();
        const auto& geom = eng.getGeomPool();

        #pragma omp parallel for schedule(guided)
        for (int t = 0; t < total_tiles; ++t) {
            if (!dirty[static_cast<size_t>(t)]) continue;
            int tx = t % ntx;
            int ty = (t / ntx) % nty;
            int tz = t / (ntx * nty);

            for (int c = 0; c < TILE_CELLS_3D; ++c) {
                int li = tx * 8 + (c & 7);
                int lj = ty * 8 + ((c >> 3) & 7);
                int lk = tz * 8 + (c >> 6);
                if (li < G || li >= G + sm.nx_int ||
                    lj < G || lj >= G + sm.ny_int ||
                    lk < G || lk >= G + sm.nz_int) {
                    continue;
                }
                if (!geom.empty() && geom[static_cast<size_t>(t)].cells[c].is_boundary) {
                    continue;
                }

                const double raw_rho = static_cast<double>(up[static_cast<size_t>(t)].rho[c]);
                bool clamped_floor = (raw_rho < 1.0e-8);
                double rho = std::max(1.0e-8, raw_rho);
                double rx  = static_cast<double>(up[static_cast<size_t>(t)].rhoux[c]);
                double ry  = static_cast<double>(up[static_cast<size_t>(t)].rhouy[c]);
                double rz  = static_cast<double>(up[static_cast<size_t>(t)].rhouz[c]);
                double E   = static_cast<double>(up[static_cast<size_t>(t)].E[c]);

                double a1 = 0.0, a2 = 0.0, ar1 = 0.0, ar2 = 0.0;
                if constexpr (IsMultiMaterial) {
                    a1 = std::clamp(static_cast<double>(up[static_cast<size_t>(t)].alpha1[c]), 0.0, 1.0);
                    a2 = std::clamp(static_cast<double>(up[static_cast<size_t>(t)].alpha2[c]), 0.0, 1.0);
                    if (a1 + a2 > 1.0) {
                        double s_a = a1 + a2;
                        a1 /= s_a;
                        a2 /= s_a;
                    }
                    ar1 = std::clamp(static_cast<double>(up[static_cast<size_t>(t)].arho1[c]), 0.0, rho);
                    ar2 = std::clamp(static_cast<double>(up[static_cast<size_t>(t)].arho2[c]), 0.0, rho);
                    if (ar1 + ar2 > rho) {
                        double s_r = ar1 + ar2;
                        ar1 = (ar1 / s_r) * rho;
                        ar2 = (ar2 / s_r) * rho;
                    }
                    up[static_cast<size_t>(t)].alpha1[c] = static_cast<RealType>(a1);
                    up[static_cast<size_t>(t)].alpha2[c] = static_cast<RealType>(a2);
                    up[static_cast<size_t>(t)].arho1[c]  = static_cast<RealType>(ar1);
                    up[static_cast<size_t>(t)].arho2[c]  = static_cast<RealType>(ar2);
                    sp[static_cast<size_t>(t)].alpha1[c] = static_cast<RealType>(a1);
                    sp[static_cast<size_t>(t)].alpha2[c] = static_cast<RealType>(a2);
                    sp[static_cast<size_t>(t)].arho1[c]  = static_cast<RealType>(ar1);
                    sp[static_cast<size_t>(t)].arho2[c]  = static_cast<RealType>(ar2);
                }

                const double z_c = sm.zmin_alloc + (lk + 0.5) * sm.dx;
                double p_val = evalPressureFromCons(rho, rx, ry, rz, E, a1, a2, ar1, ar2, z_c);
                double p_min = 1.0e-8;
                const auto& strat = patches_[0]->getStratifiedParams();
                if (strat.enabled) {
                    const double z_dom_lo = root_zmin_ + 0.5 * root_dx_;
                    const double z_dom_hi = root_zmin_ + (static_cast<double>(root_nz_) - 0.5) * root_dx_;
                    const double z_cls = std::clamp(z_c, z_dom_lo, std::max(z_dom_lo, z_dom_hi));
                    if (rho > 1600.0 || (z_cls < strat.seabed_surface_z && rho > 500.0)) {
                        p_min = (strat.soil_p_cav != 0.0) ? strat.soil_p_cav : -1.0e5;
                    } else if (z_cls <= strat.water_surface_z || rho >= 300.0) {
                        p_min = patches_[0]->isWaterTait() ? patches_[0]->getTaitParams().p_cav : Blast::TaitEOSWater::P_CAV;
                    }
                } else if (patches_[0]->isWaterTait()) {
                    p_min = patches_[0]->getTaitParams().p_cav;
                }
                if (!std::isfinite(p_val) || p_val < p_min) {
                    p_val = p_min;
                    clamped_floor = true;
                }
                const double ux = rx / rho;
                const double uy = ry / rho;
                const double uz = rz / rho;
                if (clamped_floor) {
                    up[static_cast<size_t>(t)].rho[c] = static_cast<RealType>(rho);
                    up[static_cast<size_t>(t)].E[c]   = static_cast<RealType>(
                        evalTotalEnergyFromPrim(rho, ux, uy, uz, p_val, a1, a2, ar1, ar2, z_c));
                }

                sp[static_cast<size_t>(t)].rho[c] = static_cast<RealType>(rho);
                sp[static_cast<size_t>(t)].ux[c]  = static_cast<RealType>(ux);
                sp[static_cast<size_t>(t)].uy[c]  = static_cast<RealType>(uy);
                sp[static_cast<size_t>(t)].uz[c]  = static_cast<RealType>(uz);
                sp[static_cast<size_t>(t)].p[c]   = static_cast<RealType>(p_val);
            }
        }

        if (!patches_[0]->getStratifiedParams().enabled) {
            const double amb_p = eng.getAmbientP();
            bool woke_any = false;
            for (int t = 0; t < total_tiles; ++t) {
                if (!dirty[static_cast<size_t>(t)]) continue;
                int tx = t % ntx;
                int ty = (t / ntx) % nty;
                int tz = t / (ntx * nty);
                const auto& tile = sp[static_cast<size_t>(t)];
                for (int c = 0; c < TILE_CELLS_3D; ++c) {
                    int li = tx * 8 + (c & 7);
                    int lj = ty * 8 + ((c >> 3) & 7);
                    int lk = tz * 8 + (c >> 6);
                    if (li < G || li >= G + sm.nx_int ||
                        lj < G || lj >= G + sm.ny_int ||
                        lk < G || lk >= G + sm.nz_int) continue;
                    double u2 = static_cast<double>(tile.ux[c] * tile.ux[c] + tile.uy[c] * tile.uy[c] + tile.uz[c] * tile.uz[c]);
                    double dp = std::abs(static_cast<double>(tile.p[c]) - amb_p);
                    double a1 = 0.0, a2 = 0.0;
                    if constexpr (IsMultiMaterial) {
                        a1 = static_cast<double>(tile.alpha1[c]);
                        a2 = static_cast<double>(tile.alpha2[c]);
                    }
                    if (a1 > 1.0e-12 || a2 > 1.0e-12 || dp > 1.0e-12 * amb_p || u2 > 1.0e-26) {
                        dilateTileAndNeighbors(eng, tx, ty, tz);
                        woke_any = true;
                        break;
                    }
                }
            }
            if (woke_any) {
                eng.rebuildActiveTileIndexFromFlags();
            }
        }
    }
};

std::unique_ptr<NestedCFDSolver3DBase> createNestedCFDSolver3DCPU(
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
            return std::make_unique<NestedCFDSolver3D<double, true>>(
                root_nx, root_ny, root_nz, root_dx, root_xmin, root_ymin, root_zmin, submesh_specs, scheme);
        }
        return std::make_unique<NestedCFDSolver3D<double, false>>(
            root_nx, root_ny, root_nz, root_dx, root_xmin, root_ymin, root_zmin, submesh_specs, scheme);
    } else {
        if (multi_material) {
            return std::make_unique<NestedCFDSolver3D<float, true>>(
                root_nx, root_ny, root_nz, root_dx, root_xmin, root_ymin, root_zmin, submesh_specs, scheme);
        }
        return std::make_unique<NestedCFDSolver3D<float, false>>(
            root_nx, root_ny, root_nz, root_dx, root_xmin, root_ymin, root_zmin, submesh_specs, scheme);
    }
}

} // namespace Blast

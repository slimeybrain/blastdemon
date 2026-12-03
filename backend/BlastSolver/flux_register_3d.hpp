#ifndef FLUX_REGISTER_3D_HPP
#define FLUX_REGISTER_3D_HPP

#include <cstdint>
#include <vector>
#include <array>
#include <algorithm>
#include "nested_submesh_types.hpp"

namespace Blast {

// 6 face orientations of a rectangular submesh patch:
// 0 = XMin, 1 = XMax, 2 = YMin, 3 = YMax, 4 = ZMin, 5 = ZMax
enum class PatchFace3D : int {
    XMin = 0,
    XMax = 1,
    YMin = 2,
    YMax = 3,
    ZMin = 4,
    ZMax = 5
};

// Pre-allocated, atomic-free, deterministic 10-component FP64 Berger-Colella Flux Register.
// Always accumulates in IEEE-754 FP64 even when solver field storage is FP32, preventing
// precision loss across R^3 fine subface-substep summations.
//
// Component mapping:
//   [0] = F_rho       (mass flux: rho * u_n)
//   [1] = F_rhoux     (x-momentum flux)
//   [2] = F_rhouy     (y-momentum flux)
//   [3] = F_rhouz     (z-momentum flux)
//   [4] = F_E         (total energy flux: u_n * (E + p))
// Multi-material (IsMultiMaterial == true) adds 5 components:
//   [5] = F_alpha1_u  (alpha1 * u_face)
//   [6] = F_alpha2_u  (alpha2 * u_face)
//   [7] = F_arho1     (arho1 * u_n)
//   [8] = F_arho2     (arho2 * u_n)
//   [9] = F_u_normal  (u_face normal velocity for exact -alpha * div(u) free-stream preservation)
template <bool IsMultiMaterial>
class FluxRegister3D {
public:
    static constexpr int NUM_COMP = IsMultiMaterial ? 10 : 5;

    struct FaceSheet {
        PatchFace3D face{PatchFace3D::XMin};
        int refinement_ratio{2};
        int nu_coarse{0}; // Transverse coarse count along axis u (Y for X-faces, X for Y/Z-faces)
        int nv_coarse{0}; // Transverse coarse count along axis v (Z for X/Y-faces, Y for Z-faces)
        int nu_fine{0};   // nu_coarse * R
        int nv_fine{0};   // nv_coarse * R

        // Per-coarse-face target cell (patch_index, local_i, local_j, local_k) immediately OUTSIDE
        // the child patch on this face, plus exposed mask (1 = active coarse-fine fluid face,
        // 0 = covered by abutting sibling, domain boundary, or solid obstacle cell).
        std::vector<int> exterior_patch_idx;
        std::vector<int> exterior_local_i;
        std::vector<int> exterior_local_j;
        std::vector<int> exterior_local_k;
        std::vector<uint8_t> is_exposed;
        std::vector<uint8_t> coarse_was_recorded;

        // Accumulated net flux impulse discrepancy in SI*area*time units:
        //   delta_F = sum_{substeps, R^2 subfaces} (sgn_into_coarse * F_fine * dA_fine * dt_fine)
        //           - (sgn_into_coarse * F_coarse * dA_coarse * dt_coarse)
        // Dividing delta_F by V_coarse (= dx_coarse^3) yields exact conservative delta_U on the exterior coarse cell!
        // Here sgn_into_coarse = -1 on Min faces (flux in +axis enters child, so -F enters exterior coarse cell at i0-1)
        // and sgn_into_coarse = +1 on Max faces (flux in +axis leaves child into exterior coarse cell at i1).
        std::vector<double> delta_F; // size = nu_coarse * nv_coarse * NUM_COMP

        // Per-fine-face slot buffer for atomic-free 1-to-1 parallel write during fine substep,
        // followed by deterministic lexical R x R reduction into delta_F.
        std::vector<double> fine_step_slots; // size = nu_fine * nv_fine * NUM_COMP

        inline double sgnIntoExteriorCoarse() const {
            return (face == PatchFace3D::XMin || face == PatchFace3D::YMin || face == PatchFace3D::ZMin) ? -1.0 : 1.0;
        }
    };

    int child_patch_index{0};
    std::array<FaceSheet, 6> sheets;

    FluxRegister3D() = default;

    void allocate(const SnappedSubMesh3D& child, const NestedHierarchyPlan3D& plan) {
        child_patch_index = child.patch_index;
        const int R = child.refinement_ratio;
        const int ncx = static_cast<int>(child.parent_global_box.nx());
        const int ncy = static_cast<int>(child.parent_global_box.ny());
        const int ncz = static_cast<int>(child.parent_global_box.nz());

        const int dims_u[6] = {ncy, ncy, ncx, ncx, ncx, ncx};
        const int dims_v[6] = {ncz, ncz, ncz, ncz, ncy, ncy};

        // Helper to locate level-(level-1) patch owning coarse global cell (pgi, pgj, pgk)
        // and confirm it is NOT covered by any level-(level) patch!
        const int child_lvl = child.level;
        const uint64_t parent_cum_R = plan.patches[child.parent_patch_index].cumulative_ratio;

        auto is_covered_at_child_level = [&](int64_t pgi, int64_t pgj, int64_t pgk) -> bool {
            IndexBox3D probe = IndexBox3D{pgi, pgi + 1, pgj, pgj + 1, pgk, pgk + 1}.refine(R);
            for (const auto& p : plan.patches) {
                if (p.level == child_lvl && p.cumulative_ratio == child.cumulative_ratio) {
                    if (!p.global_box.intersect(probe).empty()) return true;
                }
            }
            return false;
        };

        auto find_coarse_owner = [&](int64_t pgi, int64_t pgj, int64_t pgk) -> int {
            for (const auto& p : plan.patches) {
                if (p.level == child_lvl - 1 && p.cumulative_ratio == parent_cum_R) {
                    if (p.global_box.containsCell(pgi, pgj, pgk)) return p.patch_index;
                }
            }
            return -1;
        };

        for (int f = 0; f < 6; ++f) {
            auto& sh = sheets[f];
            sh.face = static_cast<PatchFace3D>(f);
            sh.refinement_ratio = R;
            sh.nu_coarse = dims_u[f];
            sh.nv_coarse = dims_v[f];
            sh.nu_fine = sh.nu_coarse * R;
            sh.nv_fine = sh.nv_coarse * R;

            size_t n_coarse = static_cast<size_t>(sh.nu_coarse) * static_cast<size_t>(sh.nv_coarse);
            size_t n_fine = static_cast<size_t>(sh.nu_fine) * static_cast<size_t>(sh.nv_fine);

            sh.exterior_patch_idx.assign(n_coarse, -1);
            sh.exterior_local_i.assign(n_coarse, 0);
            sh.exterior_local_j.assign(n_coarse, 0);
            sh.exterior_local_k.assign(n_coarse, 0);
            sh.is_exposed.assign(n_coarse, 0);
            sh.coarse_was_recorded.assign(n_coarse, 0);
            sh.delta_F.assign(n_coarse * NUM_COMP, 0.0);
            sh.fine_step_slots.assign(n_fine * NUM_COMP, 0.0);

            if (child.touches_domain_bc[f]) {
                continue; // Outer physical boundary: no exterior coarse cell
            }

            for (int cv = 0; cv < sh.nv_coarse; ++cv) {
                for (int cu = 0; cu < sh.nu_coarse; ++cu) {
                    size_t idx = static_cast<size_t>(cu) + static_cast<size_t>(cv) * static_cast<size_t>(sh.nu_coarse);
                    int64_t pgi = 0, pgj = 0, pgk = 0;
                    switch (sh.face) {
                        case PatchFace3D::XMin:
                            pgi = child.parent_global_box.i0 - 1;
                            pgj = child.parent_global_box.j0 + cu;
                            pgk = child.parent_global_box.k0 + cv;
                            break;
                        case PatchFace3D::XMax:
                            pgi = child.parent_global_box.i1;
                            pgj = child.parent_global_box.j0 + cu;
                            pgk = child.parent_global_box.k0 + cv;
                            break;
                        case PatchFace3D::YMin:
                            pgi = child.parent_global_box.i0 + cu;
                            pgj = child.parent_global_box.j0 - 1;
                            pgk = child.parent_global_box.k0 + cv;
                            break;
                        case PatchFace3D::YMax:
                            pgi = child.parent_global_box.i0 + cu;
                            pgj = child.parent_global_box.j1;
                            pgk = child.parent_global_box.k0 + cv;
                            break;
                        case PatchFace3D::ZMin:
                            pgi = child.parent_global_box.i0 + cu;
                            pgj = child.parent_global_box.j0 + cv;
                            pgk = child.parent_global_box.k0 - 1;
                            break;
                        case PatchFace3D::ZMax:
                            pgi = child.parent_global_box.i0 + cu;
                            pgj = child.parent_global_box.j0 + cv;
                            pgk = child.parent_global_box.k1;
                            break;
                    }

                    if (is_covered_at_child_level(pgi, pgj, pgk)) {
                        continue; // Shared fine-to-fine face with an abutting sibling: suppress reflux!
                    }
                    int owner_idx = find_coarse_owner(pgi, pgj, pgk);
                    if (owner_idx >= 0) {
                        const auto& ownerP = plan.patches[owner_idx];
                        int Go = ownerP.ghost_margin;
                        sh.exterior_patch_idx[idx] = owner_idx;
                        sh.exterior_local_i[idx] = static_cast<int>(pgi - ownerP.global_box.i0) + Go;
                        sh.exterior_local_j[idx] = static_cast<int>(pgj - ownerP.global_box.j0) + Go;
                        sh.exterior_local_k[idx] = static_cast<int>(pgk - ownerP.global_box.k0) + Go;
                        sh.is_exposed[idx] = 1;
                    }
                }
            }
        }
    }

    void reset() {
        for (auto& sh : sheets) {
            std::fill(sh.coarse_was_recorded.begin(), sh.coarse_was_recorded.end(), 0);
            std::fill(sh.delta_F.begin(), sh.delta_F.end(), 0.0);
            std::fill(sh.fine_step_slots.begin(), sh.fine_step_slots.end(), 0.0);
        }
    }

    void clearFineStepSlots() {
        for (auto& sh : sheets) {
            std::fill(sh.fine_step_slots.begin(), sh.fine_step_slots.end(), 0.0);
        }
    }

    // Record coarse face flux F_coarse[0..NUM_COMP-1] at coarse face (cu, cv)
    inline void recordCoarseFaceFlux(int face_idx, int cu, int cv, const double* F_coarse, double dA_dt_coarse) {
        auto& sh = sheets[face_idx];
        size_t idx = static_cast<size_t>(cu) + static_cast<size_t>(cv) * static_cast<size_t>(sh.nu_coarse);
        if (!sh.is_exposed[idx]) return;
        sh.coarse_was_recorded[idx] = 1;
        const double scale = -sh.sgnIntoExteriorCoarse() * dA_dt_coarse;
        double* dst = &sh.delta_F[idx * NUM_COMP];
        for (int c = 0; c < NUM_COMP; ++c) {
            dst[c] += scale * F_coarse[c];
        }
    }

    // Record fine subface flux into dedicated 1-to-1 slot (zero atomics, thread-safe!)
    inline void writeFineSubfaceSlot(int face_idx, int fu, int fv, const double* F_fine) {
        auto& sh = sheets[face_idx];
        size_t f_idx = (static_cast<size_t>(fu) + static_cast<size_t>(fv) * static_cast<size_t>(sh.nu_fine)) * NUM_COMP;
        for (int c = 0; c < NUM_COMP; ++c) {
            sh.fine_step_slots[f_idx + c] = F_fine[c];
        }
    }

    // Deterministically reduce R x R fine subface slots in fixed lexical order into delta_F
    void commitFineSubstepSlots(double dA_dt_fine) {
        for (auto& sh : sheets) {
            const int R = sh.refinement_ratio;
            const double scale = sh.sgnIntoExteriorCoarse() * dA_dt_fine;
            for (int cv = 0; cv < sh.nv_coarse; ++cv) {
                for (int cu = 0; cu < sh.nu_coarse; ++cu) {
                    size_t c_idx = static_cast<size_t>(cu) + static_cast<size_t>(cv) * static_cast<size_t>(sh.nu_coarse);
                    if (!sh.is_exposed[c_idx] || !sh.coarse_was_recorded[c_idx]) continue;

                    double sum_comp[NUM_COMP] = {0.0};
                    for (int rv = 0; rv < R; ++rv) {
                        int fv = cv * R + rv;
                        for (int ru = 0; ru < R; ++ru) {
                            int fu = cu * R + ru;
                            const double* src = &sh.fine_step_slots[(static_cast<size_t>(fu) + static_cast<size_t>(fv) * static_cast<size_t>(sh.nu_fine)) * NUM_COMP];
                            for (int comp = 0; comp < NUM_COMP; ++comp) {
                                sum_comp[comp] += src[comp];
                            }
                        }
                    }
                    double* dst = &sh.delta_F[c_idx * NUM_COMP];
                    for (int comp = 0; comp < NUM_COMP; ++comp) {
                        dst[comp] += scale * sum_comp[comp];
                    }
                }
            }
        }
    }

    size_t allocatedBytes() const {
        size_t total = 0;
        for (const auto& sh : sheets) {
            total += sh.exterior_patch_idx.capacity() * sizeof(int) * 4;
            total += sh.is_exposed.capacity() * sizeof(uint8_t);
            total += (sh.delta_F.capacity() + sh.fine_step_slots.capacity()) * sizeof(double);
        }
        return total;
    }
};

} // namespace Blast

#endif // FLUX_REGISTER_3D_HPP

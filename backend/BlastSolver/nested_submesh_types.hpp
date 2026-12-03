#ifndef NESTED_SUBMESH_TYPES_HPP
#define NESTED_SUBMESH_TYPES_HPP

#include <cstdint>
#include <cmath>
#include <string>
#include <vector>
#include <array>
#include <algorithm>
#include <unordered_map>
#include <stdexcept>
#include <sstream>
#include <limits>

namespace Blast {

// Canonical IEEE-754 binary64 snapping tolerance shared identically with TypeScript.
// Prevents decimal representation drift (e.g. 0.3 / 0.1 = 2.9999999999999996 -> 3)
// while expanding genuinely mid-cell bounds outward to enclose requested regions.
inline constexpr double SUBMESH_SNAP_TOL = 1.0e-9;

// 64-bit half-open integer index box [i0, i1) x [j0, j1) x [k0, k1)
struct IndexBox3D {
    int64_t i0{0}, i1{0};
    int64_t j0{0}, j1{0};
    int64_t k0{0}, k1{0};

    constexpr int64_t nx() const { return (i1 > i0) ? (i1 - i0) : 0; }
    constexpr int64_t ny() const { return (j1 > j0) ? (j1 - j0) : 0; }
    constexpr int64_t nz() const { return (k1 > k0) ? (k1 - k0) : 0; }
    constexpr bool empty() const { return i1 <= i0 || j1 <= j0 || k1 <= k0; }
    constexpr uint64_t volume() const {
        if (empty()) return 0ULL;
        return static_cast<uint64_t>(nx()) * static_cast<uint64_t>(ny()) * static_cast<uint64_t>(nz());
    }

    constexpr bool containsCell(int64_t i, int64_t j, int64_t k) const {
        return i >= i0 && i < i1 && j >= j0 && j < j1 && k >= k0 && k < k1;
    }

    constexpr bool containsBox(const IndexBox3D& other) const {
        if (other.empty()) return true;
        if (empty()) return false;
        return other.i0 >= i0 && other.i1 <= i1 &&
               other.j0 >= j0 && other.j1 <= j1 &&
               other.k0 >= k0 && other.k1 <= k1;
    }

    constexpr IndexBox3D grow(int64_t g) const {
        return IndexBox3D{i0 - g, i1 + g, j0 - g, j1 + g, k0 - g, k1 + g};
    }

    constexpr IndexBox3D refine(int64_t ratio) const {
        return IndexBox3D{i0 * ratio, i1 * ratio, j0 * ratio, j1 * ratio, k0 * ratio, k1 * ratio};
    }

    constexpr IndexBox3D intersect(const IndexBox3D& o) const {
        IndexBox3D r{
            std::max(i0, o.i0), std::min(i1, o.i1),
            std::max(j0, o.j0), std::min(j1, o.j1),
            std::max(k0, o.k0), std::min(k1, o.k1)
        };
        if (r.empty()) return IndexBox3D{0, 0, 0, 0, 0, 0};
        return r;
    }

    constexpr bool operator==(const IndexBox3D& o) const {
        return i0 == o.i0 && i1 == o.i1 && j0 == o.j0 && j1 == o.j1 && k0 == o.k0 && k1 == o.k1;
    }
};

// User / JSON specification for a single static nested 3D submesh
struct SubMeshSpec3D {
    std::string id;
    std::string parent_id{"root"}; // "root" (or empty) for root domain, otherwise ancestor SubMeshSpec3D::id
    int refinement_ratio{2};       // Must be 2 or 4
    double xmin{0.0}, xmax{0.0};
    double ymin{0.0}, ymax{0.0};
    double zmin{0.0}, zmax{0.0};
    bool visible{true};
};

// Snapped, validated patch geometry in the N-level forest (index 0 is always root)
struct SnappedSubMesh3D {
    std::string id;
    std::string parent_id;
    int patch_index{0};           // 0 = root, 1..M = submeshes sorted by (level, insertion order)
    int parent_patch_index{-1};   // -1 for root, >= 0 for submeshes
    int level{0};                 // 0 = root, 1..N = nested submesh depth
    int refinement_ratio{1};      // 1 for root, 2 or 4 for submeshes
    uint64_t cumulative_ratio{1}; // Product of refinement ratios from root to this patch
    int ghost_margin{0};          // 0 for root, G (2 or 3) for submeshes

    // Index-space boxes:
    // - parent_box: cells covered in parent's Global Level-(level-1) index space (coarsened by R)
    // - parent_local_box: cells covered in direct parent's local interior coordinates [0, parent.nx_int)
    //   (Note: for union-nested patches, may rely on abutting parent-level uncles for 2-cell collar)
    // - global_box: this patch's interior cells in Global Level-(level) index space [0, root_nx * cumulative_ratio)
    IndexBox3D parent_global_box{};
    IndexBox3D parent_local_box{};
    IndexBox3D global_box{};

    // Interior and allocated (interior + 2*G) cell counts
    int nx_int{0}, ny_int{0}, nz_int{0};
    int nx_tot{0}, ny_tot{0}, nz_tot{0};

    // Exact FP64 world coordinates
    double dx{0.0};
    double xmin_int{0.0}, xmax_int{0.0};
    double ymin_int{0.0}, ymax_int{0.0};
    double zmin_int{0.0}, zmax_int{0.0};

    double xmin_alloc{0.0}, xmax_alloc{0.0};
    double ymin_alloc{0.0}, ymax_alloc{0.0};
    double zmin_alloc{0.0}, zmax_alloc{0.0};

    // True when the corresponding interior boundary face [Xmin, Xmax, Ymin, Ymax, Zmin, Zmax]
    // lies flush on the outer physical domain boundary.
    std::array<bool, 6> touches_domain_bc{false, false, false, false, false, false};

    std::vector<int> child_patch_indices;
    bool visible{true};
};

// Exact Pass-2 fine-to-fine halo copy descriptor between two patches at the same global level
struct SiblingCopyBox3D {
    int src_patch_index{0};
    int dst_patch_index{0};
    // Local allocated patch coordinates (including ghost_margin offset G):
    // src reads from interior [G, G + n_int), dst writes into halo [0, n_tot)
    IndexBox3D src_local_box{};
    IndexBox3D dst_local_box{};
};

// Exact Pass-1 coarse-to-fine ghost cell prolongation entry
struct ProlongGhostCell3D {
    int dst_local_i{0}, dst_local_j{0}, dst_local_k{0}; // Local allocated index in child [0, n_tot)
    int donor_patch_index{0};                            // Level-(level-1) patch owning the coarse cell (parent or abutting uncle)
    int donor_local_i{0}, donor_local_j{0}, donor_local_k{0}; // Local allocated index in donor patch
    // Sub-cell normalized offset in parent cell units: ((fine_center - coarse_center) / dx_coarse) in {-0.375, -0.25, -0.125, +0.125, +0.25, +0.375}
    double rel_x{0.0}, rel_y{0.0}, rel_z{0.0};
};

// Precomputed restriction mapping from a fine patch interior block to a coarse patch cell
struct RestrictBlock3D {
    int child_patch_index{0};
    int child_local_i0{0}, child_local_j0{0}, child_local_k0{0}; // Start of R x R x R fine block in child allocated coords
    int coarse_patch_index{0};
    int coarse_local_i{0}, coarse_local_j{0}, coarse_local_k{0}; // Target cell in coarse patch allocated coords
};

// Complete validated hierarchy & precomputed halo/restriction topology
struct NestedHierarchyPlan3D {
    bool valid{false};
    std::string error_message;
    std::vector<std::string> warnings;

    int max_level{0};
    int ghost_margin{2};
    std::vector<SnappedSubMesh3D> patches; // patches[0] == root, patches[1..M] sorted by level ascending

    // Per-patch precomputed schedules (sized == patches.size())
    std::vector<std::vector<ProlongGhostCell3D>> prolong_lists;
    std::vector<std::vector<SiblingCopyBox3D>> sibling_copies_by_level; // indexed by level 1..max_level
    std::vector<std::vector<RestrictBlock3D>> restrict_blocks_by_child; // indexed by child patch_index

    // Connected components of sibling halo exchange at each level (for minimal stream sync)
    std::vector<std::vector<std::vector<int>>> connected_components_by_level;
};

// Canonical snapping helper matching TypeScript binary64 behavior
inline void snapIntervalToGrid(
    double req_min, double req_max,
    double origin, double spacing,
    int64_t& out_i0, int64_t& out_i1
) {
    double u0 = (req_min - origin) / spacing;
    double u1 = (req_max - origin) / spacing;
    out_i0 = static_cast<int64_t>(std::floor(u0 + SUBMESH_SNAP_TOL));
    out_i1 = static_cast<int64_t>(std::ceil(u1 - SUBMESH_SNAP_TOL));
}

// Builds and validates an arbitrary-depth, multi-nest (disjoint + abutting) 3D submesh hierarchy.
inline NestedHierarchyPlan3D buildAndValidateHierarchy3D(
    int root_nx, int root_ny, int root_nz,
    double root_dx,
    double root_xmin, double root_ymin, double root_zmin,
    const std::vector<SubMeshSpec3D>& specs,
    int ghost_margin = 2
) {
    NestedHierarchyPlan3D plan;
    plan.ghost_margin = std::max(2, ghost_margin);

    if (root_nx < 4 || root_ny < 4 || root_nz < 4 || !(root_dx > 0.0) || !std::isfinite(root_dx)) {
        plan.error_message = "Invalid root 3D domain dimensions or non-positive cell size.";
        return plan;
    }

    // 0. Construct root patch at index 0
    SnappedSubMesh3D root{};
    root.id = "root";
    root.parent_id = "";
    root.patch_index = 0;
    root.parent_patch_index = -1;
    root.level = 0;
    root.refinement_ratio = 1;
    root.cumulative_ratio = 1ULL;
    root.ghost_margin = 0;
    root.global_box = IndexBox3D{0, root_nx, 0, root_ny, 0, root_nz};
    root.nx_int = root_nx; root.ny_int = root_ny; root.nz_int = root_nz;
    root.nx_tot = root_nx; root.ny_tot = root_ny; root.nz_tot = root_nz;
    root.dx = root_dx;
    root.xmin_int = root_xmin; root.xmax_int = root_xmin + root_nx * root_dx;
    root.ymin_int = root_ymin; root.ymax_int = root_ymin + root_ny * root_dx;
    root.zmin_int = root_zmin; root.zmax_int = root_zmin + root_nz * root_dx;
    root.xmin_alloc = root.xmin_int; root.xmax_alloc = root.xmax_int;
    root.ymin_alloc = root.ymin_int; root.ymax_alloc = root.ymax_int;
    root.zmin_alloc = root.zmin_int; root.zmax_alloc = root.zmax_int;
    root.touches_domain_bc = {true, true, true, true, true, true};

    plan.patches.push_back(root);
    if (specs.empty()) {
        plan.prolong_lists.resize(1);
        plan.restrict_blocks_by_child.resize(1);
        plan.sibling_copies_by_level.resize(1);
        plan.connected_components_by_level.resize(1);
        plan.valid = true;
        return plan;
    }

    // 1. Validate unique IDs and resolve parent topology (detecting cycles & unknown parents)
    std::unordered_map<std::string, size_t> id_to_spec_idx;
    for (size_t i = 0; i < specs.size(); ++i) {
        const auto& s = specs[i];
        if (s.id.empty() || s.id == "root") {
            plan.error_message = "SubMesh3D id cannot be empty or 'root'.";
            return plan;
        }
        if (!id_to_spec_idx.emplace(s.id, i).second) {
            plan.error_message = "Duplicate SubMesh3D id '" + s.id + "'.";
            return plan;
        }
        if (s.refinement_ratio != 2 && s.refinement_ratio != 4) {
            plan.error_message = "SubMesh3D '" + s.id + "' has invalid refinement_ratio=" +
                                 std::to_string(s.refinement_ratio) + " (must be 2 or 4).";
            return plan;
        }
        if (!(s.xmax > s.xmin) || !(s.ymax > s.ymin) || !(s.zmax > s.zmin) ||
            !std::isfinite(s.xmin) || !std::isfinite(s.xmax) ||
            !std::isfinite(s.ymin) || !std::isfinite(s.ymax) ||
            !std::isfinite(s.zmin) || !std::isfinite(s.zmax)) {
            plan.error_message = "SubMesh3D '" + s.id + "' has degenerate or non-finite bounds.";
            return plan;
        }
    }

    std::vector<int> spec_level(specs.size(), -1);
    std::vector<int> visit_state(specs.size(), 0); // 0=unvisited, 1=visiting, 2=done

    auto compute_level = [&](auto& self, size_t idx) -> bool {
        if (visit_state[idx] == 2) return true;
        if (visit_state[idx] == 1) {
            plan.error_message = "Cyclic parent_id dependency detected involving SubMesh3D '" + specs[idx].id + "'.";
            return false;
        }
        visit_state[idx] = 1;
        std::string pid = specs[idx].parent_id.empty() ? "root" : specs[idx].parent_id;
        if (pid == "root") {
            spec_level[idx] = 1;
        } else {
            auto it = id_to_spec_idx.find(pid);
            if (it == id_to_spec_idx.end()) {
                plan.error_message = "SubMesh3D '" + specs[idx].id + "' references unknown parent_id '" + pid + "'.";
                return false;
            }
            if (!self(self, it->second)) return false;
            spec_level[idx] = spec_level[it->second] + 1;
        }
        visit_state[idx] = 2;
        return true;
    };

    for (size_t i = 0; i < specs.size(); ++i) {
        if (!compute_level(compute_level, i)) return plan;
    }

    // Check consistent refinement_ratio per global level? Wait: what if two disjoint branches have
    // different R at level 1 (e.g. L1_A has R=2, L1_B has R=4)?
    // Supporting per-patch R cleanly for disjoint branches while requiring abutting siblings to share
    // identical cumulative_ratio / dx! Let's enforce: abutting patches at the same level MUST have
    // identical cumulative_ratio (identical dx_level), while disjoint branches may even have different R!
    // Even simpler & cleaner: sort specs by (level ascending, original index ascending).
    std::vector<size_t> order(specs.size());
    for (size_t i = 0; i < specs.size(); ++i) order[i] = i;
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        return spec_level[a] < spec_level[b];
    });

    std::unordered_map<std::string, int> id_to_patch_idx;
    id_to_patch_idx["root"] = 0;

    // 2. Snap every submesh in topological parent-first order
    for (size_t ord_i = 0; ord_i < order.size(); ++ord_i) {
        const auto& spec = specs[order[ord_i]];
        std::string pid = spec.parent_id.empty() ? "root" : spec.parent_id;
        int p_idx = id_to_patch_idx.at(pid);
        const SnappedSubMesh3D& parent = plan.patches[p_idx];

        uint64_t R = static_cast<uint64_t>(spec.refinement_ratio);
        if (parent.cumulative_ratio > (std::numeric_limits<uint64_t>::max() / (R * 1048576ULL))) {
            plan.error_message = "SubMesh3D '" + spec.id + "' exceeds 64-bit cumulative refinement ratio limit.";
            return plan;
        }
        uint64_t cum_R = parent.cumulative_ratio * R;
        double fine_dx = root_dx / static_cast<double>(cum_R);
        if (!(fine_dx > 1.0e-12) || !std::isfinite(fine_dx)) {
            plan.error_message = "SubMesh3D '" + spec.id + "' produces underflowed cell size dx=" + std::to_string(fine_dx);
            return plan;
        }

        // Snap requested bounds to parent's global cell grid (origin = root_min, spacing = parent.dx)
        int64_t pgi0 = 0, pgi1 = 0, pgj0 = 0, pgj1 = 0, pgk0 = 0, pgk1 = 0;
        snapIntervalToGrid(spec.xmin, spec.xmax, root_xmin, parent.dx, pgi0, pgi1);
        snapIntervalToGrid(spec.ymin, spec.ymax, root_ymin, parent.dx, pgj0, pgj1);
        snapIntervalToGrid(spec.zmin, spec.zmax, root_zmin, parent.dx, pgk0, pgk1);

        IndexBox3D p_glob_box{pgi0, pgi1, pgj0, pgj1, pgk0, pgk1};
        if (p_glob_box.nx() < 4 || p_glob_box.ny() < 4 || p_glob_box.nz() < 4) {
            plan.error_message = "SubMesh3D '" + spec.id + "' snapped size (" +
                                 std::to_string(p_glob_box.nx()) + "x" +
                                 std::to_string(p_glob_box.ny()) + "x" +
                                 std::to_string(p_glob_box.nz()) +
                                 " parent cells) is smaller than the minimum 4x4x4 parent cells.";
            return plan;
        }

        // Direct parent must contain (or at least intersect when straddling abutting uncles, checked below;
        // here we require direct containment in parent OR union of same-resolution parent-level patches,
        // and at minimum overlap with the declared parent).
        if (parent.global_box.intersect(p_glob_box).empty()) {
            plan.error_message = "SubMesh3D '" + spec.id + "' lies completely outside its declared parent '" + parent.id + "'.";
            return plan;
        }

        IndexBox3D glob_box = p_glob_box.refine(static_cast<int64_t>(R));
        int64_t dom_nx_L = static_cast<int64_t>(root_nx) * static_cast<int64_t>(cum_R);
        int64_t dom_ny_L = static_cast<int64_t>(root_ny) * static_cast<int64_t>(cum_R);
        int64_t dom_nz_L = static_cast<int64_t>(root_nz) * static_cast<int64_t>(cum_R);
        IndexBox3D dom_box_L{0, dom_nx_L, 0, dom_ny_L, 0, dom_nz_L};

        if (!dom_box_L.containsBox(glob_box)) {
            plan.error_message = "SubMesh3D '" + spec.id + "' extends outside the root domain bounds.";
            return plan;
        }

        int64_t nx_i64 = glob_box.nx();
        int64_t ny_i64 = glob_box.ny();
        int64_t nz_i64 = glob_box.nz();
        int G = plan.ghost_margin;
        if (nx_i64 + 2 * G > 16384 || ny_i64 + 2 * G > 16384 || nz_i64 + 2 * G > 16384) {
            plan.error_message = "SubMesh3D '" + spec.id + "' exceeds single-patch dimension limit (16384).";
            return plan;
        }

        SnappedSubMesh3D sm{};
        sm.id = spec.id;
        sm.parent_id = pid;
        sm.patch_index = static_cast<int>(plan.patches.size());
        sm.parent_patch_index = p_idx;
        sm.level = parent.level + 1;
        sm.refinement_ratio = spec.refinement_ratio;
        sm.cumulative_ratio = cum_R;
        sm.ghost_margin = G;
        sm.parent_global_box = p_glob_box;
        sm.parent_local_box = IndexBox3D{
            pgi0 - parent.global_box.i0, pgi1 - parent.global_box.i0,
            pgj0 - parent.global_box.j0, pgj1 - parent.global_box.j0,
            pgk0 - parent.global_box.k0, pgk1 - parent.global_box.k0
        };
        sm.global_box = glob_box;
        sm.nx_int = static_cast<int>(nx_i64);
        sm.ny_int = static_cast<int>(ny_i64);
        sm.nz_int = static_cast<int>(nz_i64);
        sm.nx_tot = sm.nx_int + 2 * G;
        sm.ny_tot = sm.ny_int + 2 * G;
        sm.nz_tot = sm.nz_int + 2 * G;
        sm.dx = fine_dx;

        sm.xmin_int = root_xmin + static_cast<double>(glob_box.i0) * fine_dx;
        sm.xmax_int = root_xmin + static_cast<double>(glob_box.i1) * fine_dx;
        sm.ymin_int = root_ymin + static_cast<double>(glob_box.j0) * fine_dx;
        sm.ymax_int = root_ymin + static_cast<double>(glob_box.j1) * fine_dx;
        sm.zmin_int = root_zmin + static_cast<double>(glob_box.k0) * fine_dx;
        sm.zmax_int = root_zmin + static_cast<double>(glob_box.k1) * fine_dx;

        sm.xmin_alloc = sm.xmin_int - static_cast<double>(G) * fine_dx;
        sm.xmax_alloc = sm.xmax_int + static_cast<double>(G) * fine_dx;
        sm.ymin_alloc = sm.ymin_int - static_cast<double>(G) * fine_dx;
        sm.ymax_alloc = sm.ymax_int + static_cast<double>(G) * fine_dx;
        sm.zmin_alloc = sm.zmin_int - static_cast<double>(G) * fine_dx;
        sm.zmax_alloc = sm.zmax_int + static_cast<double>(G) * fine_dx;

        sm.touches_domain_bc = {
            glob_box.i0 == 0,
            glob_box.i1 == dom_nx_L,
            glob_box.j0 == 0,
            glob_box.j1 == dom_ny_L,
            glob_box.k0 == 0,
            glob_box.k1 == dom_nz_L
        };
        sm.visible = spec.visible;

        plan.max_level = std::max(plan.max_level, sm.level);
        id_to_patch_idx[sm.id] = sm.patch_index;
        plan.patches[p_idx].child_patch_indices.push_back(sm.patch_index);
        plan.patches.push_back(std::move(sm));
    }

    // 3. Group patches by level
    std::vector<std::vector<int>> patches_at_level(plan.max_level + 1);
    for (const auto& p : plan.patches) {
        patches_at_level[p.level].push_back(p.patch_index);
    }

    // 4. Validate sibling interior disjointness, matching cumulative_ratio on abutting siblings,
    //    and absence of 1-coarse-cell slivers at each level >= 1
    for (int lvl = 1; lvl <= plan.max_level; ++lvl) {
        const auto& p_ids = patches_at_level[lvl];
        for (size_t a = 0; a < p_ids.size(); ++a) {
            const auto& A = plan.patches[p_ids[a]];
            for (size_t b = a + 1; b < p_ids.size(); ++b) {
                const auto& B = plan.patches[p_ids[b]];

                // Convert both to physical overlap test via common finest cumulative_ratio
                uint64_t rA = A.cumulative_ratio;
                uint64_t rB = B.cumulative_ratio;
                uint64_t rCommon = std::max(rA, rB);
                if (rCommon % rA != 0 || rCommon % rB != 0) {
                    rCommon = rA * rB;
                }
                IndexBox3D boxA_c = A.global_box.refine(static_cast<int64_t>(rCommon / rA));
                IndexBox3D boxB_c = B.global_box.refine(static_cast<int64_t>(rCommon / rB));

                if (!boxA_c.intersect(boxB_c).empty()) {
                    plan.error_message = "Sibling SubMesh3D patches '" + A.id + "' and '" + B.id +
                                         "' at level " + std::to_string(lvl) + " have overlapping interiors.";
                    return plan;
                }

                // Check Chebyshev / axis gap in common refined 64-bit integer index space (zero FP math)
                const uint64_t rParentCoarser = std::min(
                    plan.patches[A.parent_patch_index].cumulative_ratio,
                    plan.patches[B.parent_patch_index].cumulative_ratio
                );
                const int64_t p_unit = static_cast<int64_t>(rCommon / rParentCoarser);
                const int64_t gx = std::max<int64_t>(0, std::max(boxB_c.i0 - boxA_c.i1, boxA_c.i0 - boxB_c.i1));
                const int64_t gy = std::max<int64_t>(0, std::max(boxB_c.j0 - boxA_c.j1, boxA_c.j0 - boxB_c.j1));
                const int64_t gz = std::max<int64_t>(0, std::max(boxB_c.k0 - boxA_c.k1, boxA_c.k0 - boxB_c.k1));
                const int64_t max_g = std::max({gx, gy, gz});

                if (max_g == 0) {
                    // Abutting along face, edge, or corner (gap == 0): must share identical cumulative_ratio!
                    if (A.cumulative_ratio != B.cumulative_ratio) {
                        plan.error_message = "Abutting sibling SubMesh3D patches '" + A.id + "' and '" + B.id +
                                             "' at level " + std::to_string(lvl) +
                                             " must have identical cumulative refinement ratio.";
                        return plan;
                    }
                } else if (max_g < 2 * p_unit) {
                    plan.error_message = "Sibling SubMesh3D patches '" + A.id + "' and '" + B.id +
                                         "' at level " + std::to_string(lvl) +
                                         " are separated by a 1-parent-cell coarse sliver (gap=" +
                                         std::to_string(static_cast<double>(max_g) / static_cast<double>(p_unit)) +
                                         " parent cells). Either snap-abut (gap = 0) or separate by >= 2 parent cells.";
                    return plan;
                }
            }
        }
    }

    // 5. Union-Aware Proper Nesting Check + Precompute Prolongation & Restriction Lists
    plan.prolong_lists.resize(plan.patches.size());
    plan.restrict_blocks_by_child.resize(plan.patches.size());
    plan.sibling_copies_by_level.resize(plan.max_level + 1);
    plan.connected_components_by_level.resize(plan.max_level + 1);

    for (int lvl = 1; lvl <= plan.max_level; ++lvl) {
        const auto& p_ids = patches_at_level[lvl];
        const auto& prev_ids = patches_at_level[lvl - 1];

        // 5a. Build Pass-2 fine-to-fine SiblingCopyBox3D descriptors & adjacency for connected components
        std::unordered_map<int, size_t> patch_to_local_slot;
        for (size_t s = 0; s < p_ids.size(); ++s) patch_to_local_slot[p_ids[s]] = s;
        std::vector<std::vector<size_t>> adj(p_ids.size());

        for (size_t a = 0; a < p_ids.size(); ++a) {
            const auto& dstP = plan.patches[p_ids[a]];
            IndexBox3D halo_glob = dstP.global_box.grow(dstP.ghost_margin);

            for (size_t b = 0; b < p_ids.size(); ++b) {
                if (a == b) continue;
                const auto& srcP = plan.patches[p_ids[b]];
                if (srcP.cumulative_ratio != dstP.cumulative_ratio) continue;

                IndexBox3D ov = halo_glob.intersect(srcP.global_box);
                if (!ov.empty()) {
                    SiblingCopyBox3D copy_desc{};
                    copy_desc.src_patch_index = srcP.patch_index;
                    copy_desc.dst_patch_index = dstP.patch_index;

                    int Gs = srcP.ghost_margin;
                    int Gd = dstP.ghost_margin;
                    copy_desc.src_local_box = IndexBox3D{
                        (ov.i0 - srcP.global_box.i0) + Gs, (ov.i1 - srcP.global_box.i0) + Gs,
                        (ov.j0 - srcP.global_box.j0) + Gs, (ov.j1 - srcP.global_box.j0) + Gs,
                        (ov.k0 - srcP.global_box.k0) + Gs, (ov.k1 - srcP.global_box.k0) + Gs
                    };
                    copy_desc.dst_local_box = IndexBox3D{
                        (ov.i0 - dstP.global_box.i0) + Gd, (ov.i1 - dstP.global_box.i0) + Gd,
                        (ov.j0 - dstP.global_box.j0) + Gd, (ov.j1 - dstP.global_box.j0) + Gd,
                        (ov.k0 - dstP.global_box.k0) + Gd, (ov.k1 - dstP.global_box.k0) + Gd
                    };
                    plan.sibling_copies_by_level[lvl].push_back(copy_desc);
                    adj[a].push_back(b);
                    adj[b].push_back(a);
                }
            }
        }

        // Connected components at level lvl
        std::vector<uint8_t> comp_vis(p_ids.size(), 0);
        for (size_t s = 0; s < p_ids.size(); ++s) {
            if (comp_vis[s]) continue;
            std::vector<int> comp;
            std::vector<size_t> stack{s};
            comp_vis[s] = 1;
            while (!stack.empty()) {
                size_t cur = stack.back();
                stack.pop_back();
                comp.push_back(p_ids[cur]);
                for (size_t nb : adj[cur]) {
                    if (!comp_vis[nb]) {
                        comp_vis[nb] = 1;
                        stack.push_back(nb);
                    }
                }
            }
            std::sort(comp.begin(), comp.end());
            plan.connected_components_by_level[lvl].push_back(std::move(comp));
        }

        // 5b. Proper-nesting check (2-parent-cell collar in level-(lvl-1) union) + Prolongation & Restriction maps
        for (int child_idx : p_ids) {
            const auto& C = plan.patches[child_idx];
            const auto& declP = plan.patches[C.parent_patch_index];
            uint64_t p_cum_R = declP.cumulative_ratio;
            int64_t dom_nx_P = static_cast<int64_t>(root_nx) * static_cast<int64_t>(p_cum_R);
            int64_t dom_ny_P = static_cast<int64_t>(root_ny) * static_cast<int64_t>(p_cum_R);
            int64_t dom_nz_P = static_cast<int64_t>(root_nz) * static_cast<int64_t>(p_cum_R);

            auto find_parent_level_owner = [&](int64_t pgi, int64_t pgj, int64_t pgk) -> int {
                // Fast check declared parent first
                if (declP.global_box.containsCell(pgi, pgj, pgk)) {
                    return declP.patch_index;
                }
                for (int cand_idx : prev_ids) {
                    const auto& cand = plan.patches[cand_idx];
                    if (cand.cumulative_ratio == p_cum_R && cand.global_box.containsCell(pgi, pgj, pgk)) {
                        return cand.patch_index;
                    }
                }
                return -1;
            };

            // Verify 2-parent-cell proper nesting collar (required for TVD slopes on coarse donor cells!)
            int64_t margin_P = (lvl == 1) ? 0 : 2;
            IndexBox3D req_collar = C.parent_global_box.grow(margin_P);
            req_collar.i0 = std::max<int64_t>(0, req_collar.i0);
            req_collar.i1 = std::min<int64_t>(dom_nx_P, req_collar.i1);
            req_collar.j0 = std::max<int64_t>(0, req_collar.j0);
            req_collar.j1 = std::min<int64_t>(dom_ny_P, req_collar.j1);
            req_collar.k0 = std::max<int64_t>(0, req_collar.k0);
            req_collar.k1 = std::min<int64_t>(dom_nz_P, req_collar.k1);

            for (int64_t pk = req_collar.k0; pk < req_collar.k1; ++pk) {
                for (int64_t pj = req_collar.j0; pj < req_collar.j1; ++pj) {
                    for (int64_t pi = req_collar.i0; pi < req_collar.i1; ++pi) {
                        if (find_parent_level_owner(pi, pj, pk) < 0) {
                            plan.error_message = "SubMesh3D '" + C.id + "' violates proper nesting (requires >= 2 parent cells margin inside level-" +
                                                 std::to_string(lvl - 1) + " interior at coarse cell [" +
                                                 std::to_string(pi) + "," + std::to_string(pj) + "," + std::to_string(pk) + "]).";
                            return plan;
                        }
                    }
                }
            }

            // Build Restriction blocks (every parent cell in C.parent_global_box maps to its owner in level-(lvl-1))
            auto& rlist = plan.restrict_blocks_by_child[child_idx];
            rlist.reserve(static_cast<size_t>(C.parent_global_box.volume()));
            int R = C.refinement_ratio;
            int Gc = C.ghost_margin;

            for (int64_t pk = C.parent_global_box.k0; pk < C.parent_global_box.k1; ++pk) {
                for (int64_t pj = C.parent_global_box.j0; pj < C.parent_global_box.j1; ++pj) {
                    for (int64_t pi = C.parent_global_box.i0; pi < C.parent_global_box.i1; ++pi) {
                        int owner_idx = find_parent_level_owner(pi, pj, pk);
                        if (owner_idx < 0) {
                            plan.error_message = "Internal error: uncovered parent cell during restriction map build for '" + C.id + "'.";
                            return plan;
                        }
                        const auto& ownerP = plan.patches[owner_idx];
                        int Go = ownerP.ghost_margin;
                        RestrictBlock3D rb{};
                        rb.child_patch_index = child_idx;
                        rb.child_local_i0 = static_cast<int>((pi - C.parent_global_box.i0) * R) + Gc;
                        rb.child_local_j0 = static_cast<int>((pj - C.parent_global_box.j0) * R) + Gc;
                        rb.child_local_k0 = static_cast<int>((pk - C.parent_global_box.k0) * R) + Gc;
                        rb.coarse_patch_index = owner_idx;
                        rb.coarse_local_i = static_cast<int>(pi - ownerP.global_box.i0) + Go;
                        rb.coarse_local_j = static_cast<int>(pj - ownerP.global_box.j0) + Go;
                        rb.coarse_local_k = static_cast<int>(pk - ownerP.global_box.k0) + Go;
                        rlist.push_back(rb);
                    }
                }
            }

            // Build Pass-1 Prolongation ghost cell list (all halo cells inside root domain NOT covered by a same-level sibling)
            int64_t dom_nx_C = static_cast<int64_t>(root_nx) * static_cast<int64_t>(C.cumulative_ratio);
            int64_t dom_ny_C = static_cast<int64_t>(root_ny) * static_cast<int64_t>(C.cumulative_ratio);
            int64_t dom_nz_C = static_cast<int64_t>(root_nz) * static_cast<int64_t>(C.cumulative_ratio);

            auto is_covered_by_sibling = [&](int64_t fgi, int64_t fgj, int64_t fgk) -> bool {
                for (int sib_idx : p_ids) {
                    if (sib_idx == child_idx) continue;
                    const auto& S = plan.patches[sib_idx];
                    if (S.cumulative_ratio == C.cumulative_ratio && S.global_box.containsCell(fgi, fgj, fgk)) {
                        return true;
                    }
                }
                return false;
            };

            auto& plist = plan.prolong_lists[child_idx];
            double inv_R = 1.0 / static_cast<double>(R);

            for (int lk = 0; lk < C.nz_tot; ++lk) {
                int64_t fgk = C.global_box.k0 + static_cast<int64_t>(lk - Gc);
                for (int lj = 0; lj < C.ny_tot; ++lj) {
                    int64_t fgj = C.global_box.j0 + static_cast<int64_t>(lj - Gc);
                    for (int li = 0; li < C.nx_tot; ++li) {
                        bool is_interior = (li >= Gc && li < Gc + C.nx_int &&
                                            lj >= Gc && lj < Gc + C.ny_int &&
                                            lk >= Gc && lk < Gc + C.nz_int);
                        if (is_interior) continue;

                        int64_t fgi = C.global_box.i0 + static_cast<int64_t>(li - Gc);
                        // Ghost cells outside physical root domain are handled by physical domain BCs!
                        if (fgi < 0 || fgi >= dom_nx_C || fgj < 0 || fgj >= dom_ny_C || fgk < 0 || fgk >= dom_nz_C) {
                            continue;
                        }
                        // Ghost cells covered by an abutting sibling interior are filled by Pass-2 SiblingCopyBox3D!
                        if (is_covered_by_sibling(fgi, fgj, fgk)) {
                            continue;
                        }

                        int64_t pgi = fgi / R;
                        int64_t pgj = fgj / R;
                        int64_t pgk = fgk / R;
                        int donor_idx = find_parent_level_owner(pgi, pgj, pgk);
                        if (donor_idx < 0) {
                            plan.error_message = "SubMesh3D '" + C.id + "' ghost cell lacks coarse donor at parent cell [" +
                                                 std::to_string(pgi) + "," + std::to_string(pgj) + "," + std::to_string(pgk) + "].";
                            return plan;
                        }
                        const auto& donorP = plan.patches[donor_idx];
                        int Gd = donorP.ghost_margin;

                        int sub_i = static_cast<int>(fgi - pgi * R);
                        int sub_j = static_cast<int>(fgj - pgj * R);
                        int sub_k = static_cast<int>(fgk - pgk * R);

                        ProlongGhostCell3D pe{};
                        pe.dst_local_i = li;
                        pe.dst_local_j = lj;
                        pe.dst_local_k = lk;
                        pe.donor_patch_index = donor_idx;
                        pe.donor_local_i = static_cast<int>(pgi - donorP.global_box.i0) + Gd;
                        pe.donor_local_j = static_cast<int>(pgj - donorP.global_box.j0) + Gd;
                        pe.donor_local_k = static_cast<int>(pgk - donorP.global_box.k0) + Gd;
                        pe.rel_x = (static_cast<double>(sub_i) + 0.5) * inv_R - 0.5;
                        pe.rel_y = (static_cast<double>(sub_j) + 0.5) * inv_R - 0.5;
                        pe.rel_z = (static_cast<double>(sub_k) + 0.5) * inv_R - 0.5;
                        plist.push_back(pe);
                    }
                }
            }
        }
    }

    plan.valid = true;
    return plan;
}

} // namespace Blast

#endif // NESTED_SUBMESH_TYPES_HPP

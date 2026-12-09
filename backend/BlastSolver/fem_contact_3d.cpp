#include "fem_contact_3d.hpp"
#include <algorithm>
#include <iostream>

namespace Blast {

template <typename T>
FEMContact3D<T>::FEMContact3D() {
    m_candidate_pairs.reserve(10000);
}

static inline int64_t hashCell3D(int cx, int cy, int cz) {
    const int64_t p1 = 73856093;
    const int64_t p2 = 19349663;
    const int64_t p3 = 83492791;
    return (static_cast<int64_t>(cx) * p1) ^ (static_cast<int64_t>(cy) * p2) ^ (static_cast<int64_t>(cz) * p3);
}

template <typename T>
void FEMContact3D<T>::buildSpatialHash(FEMSolver3D<T>& solver) {
    for (auto& kv : m_bucket_nodes) kv.second.clear();
    for (auto& kv : m_bucket_facets) kv.second.clear();

    const auto& nodes = solver.getNodes();
    const auto& facets = solver.getSurfaceFacets();

    // Compute dynamic cell size based on average facet area
    T avg_area = static_cast<T>(0.0f);
    int valid_facets = 0;
    for (const auto& facet : facets) {
        if (!facet.is_eroded) {
            avg_area += facet.area;
            valid_facets++;
        }
    }

    if (valid_facets > 0) {
        T h_avg = std::sqrt(avg_area / static_cast<T>(valid_facets));
        m_cell_size = std::max(static_cast<T>(2.0f) * h_avg, static_cast<T>(1.0e-4f));
    }

    T inv_cell = static_cast<T>(1.0f) / m_cell_size;

    // Identify surface nodes using persistent buffer pool
    m_is_surface_node.assign(nodes.size(), false);
    for (const auto& facet : facets) {
        if (facet.is_eroded) continue;
        for (int k = 0; k < 4; ++k) {
            if (facet.node_ids[k] >= 0 && facet.node_ids[k] < static_cast<int>(nodes.size())) {
                m_is_surface_node[facet.node_ids[k]] = true;
            }
        }
    }

    // Hash Surface Nodes
    for (int i = 0; i < static_cast<int>(nodes.size()); ++i) {
        if (nodes[i].is_eroded || !m_is_surface_node[i]) continue;
        int cx = static_cast<int>(std::floor(nodes[i].x[0] * inv_cell));
        int cy = static_cast<int>(std::floor(nodes[i].x[1] * inv_cell));
        int cz = static_cast<int>(std::floor(nodes[i].x[2] * inv_cell));
        int64_t key = hashCell3D(cx, cy, cz);
        m_bucket_nodes[key].push_back(i);
    }

    // Hash Surface Facets across their full deformed AABB
    m_oversized_facets.clear();
    for (int f = 0; f < static_cast<int>(facets.size()); ++f) {
        if (facets[f].is_eroded) continue;
        const auto& facet = facets[f];

        const bool is_tri = (facet.node_ids[2] == facet.node_ids[3]);
        const int n_corners = is_tri ? 3 : 4;
        int n0 = facet.node_ids[0];
        T f_min[3] = {nodes[n0].x[0], nodes[n0].x[1], nodes[n0].x[2]};
        T f_max[3] = {nodes[n0].x[0], nodes[n0].x[1], nodes[n0].x[2]};
        for (int k = 1; k < n_corners; ++k) {
            int nid = facet.node_ids[k];
            for (int c = 0; c < 3; ++c) {
                f_min[c] = std::min(f_min[c], nodes[nid].x[c]);
                f_max[c] = std::max(f_max[c], nodes[nid].x[c]);
            }
        }

        int min_cx = static_cast<int>(std::floor(f_min[0] * inv_cell));
        int min_cy = static_cast<int>(std::floor(f_min[1] * inv_cell));
        int min_cz = static_cast<int>(std::floor(f_min[2] * inv_cell));
        int max_cx = static_cast<int>(std::floor(f_max[0] * inv_cell));
        int max_cy = static_cast<int>(std::floor(f_max[1] * inv_cell));
        int max_cz = static_cast<int>(std::floor(f_max[2] * inv_cell));

        if ((max_cx - min_cx) > 8 || (max_cy - min_cy) > 8 || (max_cz - min_cz) > 8) {
            m_oversized_facets.push_back(f);
        } else {
            for (int cx = min_cx; cx <= max_cx; ++cx) {
                for (int cy = min_cy; cy <= max_cy; ++cy) {
                    for (int cz = min_cz; cz <= max_cz; ++cz) {
                        int64_t key = hashCell3D(cx, cy, cz);
                        m_bucket_facets[key].push_back(f);
                    }
                }
            }
        }
    }
}

template <typename T>
void FEMContact3D<T>::findCandidatePairs(FEMSolver3D<T>& solver) {
    m_candidate_pairs.clear();
    const auto& nodes = solver.getNodes();
    const auto& facets = solver.getSurfaceFacets();
    const auto& elements = solver.getElements();

    T inv_cell = static_cast<T>(1.0f) / m_cell_size;

    // Reuse surface node mask, node-to-part, and per-node facet dedup stamp buffers
    m_node_part_id.assign(nodes.size(), -1);
    for (const auto& elem : elements) {
        if (elem.is_eroded) continue;
        const int n_elem_nodes = isTet4Element(elem) ? 4 : 8;
        for (int k = 0; k < n_elem_nodes; ++k) {
            if (elem.node_ids[k] >= 0 && elem.node_ids[k] < static_cast<int>(nodes.size())) {
                m_node_part_id[elem.node_ids[k]] = elem.part_id;
            }
        }
    }
    if (m_facet_seen_stamp.size() < facets.size()) {
        m_facet_seen_stamp.assign(facets.size(), 0);
        m_pair_stamp = 0;
    }

    auto tryAddCandidate = [&](int i, int f_idx, int stamp) {
        if (m_facet_seen_stamp[f_idx] == stamp) return;
        const auto& facet = facets[f_idx];
        if (facet.is_eroded) return;

        // Exclude self-nodes belonging to facet
        if (facet.node_ids[0] == i || facet.node_ids[1] == i ||
            facet.node_ids[2] == i || facet.node_ids[3] == i) return;

        // Exclude nodes belonging to the facet's own parent element and eroded parent elements
        if (facet.element_id >= 0 && facet.element_id < static_cast<int>(elements.size())) {
            const auto& f_elem = elements[facet.element_id];
            if (f_elem.is_eroded) return;
            if (f_elem.node_ids[0] == i || f_elem.node_ids[1] == i ||
                f_elem.node_ids[2] == i || f_elem.node_ids[3] == i ||
                f_elem.node_ids[4] == i || f_elem.node_ids[5] == i ||
                f_elem.node_ids[6] == i || f_elem.node_ids[7] == i) return;
        }

        m_facet_seen_stamp[f_idx] = stamp;
        ContactPairCandidate<T> pair;
        pair.node_idx = i;
        pair.facet_idx = f_idx;
        m_candidate_pairs.push_back(pair);
    };

    // Search 27-neighbor buckets around each surface node
    for (int i = 0; i < static_cast<int>(nodes.size()); ++i) {
        if (nodes[i].is_eroded || !m_is_surface_node[i]) continue;

        if (++m_pair_stamp > 1000000000) {
            std::fill(m_facet_seen_stamp.begin(), m_facet_seen_stamp.end(), 0);
            m_pair_stamp = 1;
        }
        const int stamp = m_pair_stamp;

        int cx = static_cast<int>(std::floor(nodes[i].x[0] * inv_cell));
        int cy = static_cast<int>(std::floor(nodes[i].x[1] * inv_cell));
        int cz = static_cast<int>(std::floor(nodes[i].x[2] * inv_cell));

        for (int dx = -1; dx <= 1; ++dx) {
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dz = -1; dz <= 1; ++dz) {
                    int64_t key = hashCell3D(cx + dx, cy + dy, cz + dz);
                    auto it = m_bucket_facets.find(key);
                    if (it != m_bucket_facets.end() && !it->second.empty()) {
                        for (int f_idx : it->second) {
                            tryAddCandidate(i, f_idx, stamp);
                        }
                    }
                }
            }
        }
        for (int f_idx : m_oversized_facets) {
            tryAddCandidate(i, f_idx, stamp);
        }
    }
}

template <typename T>
void FEMContact3D<T>::updateDynamicSurfaceNormals(FEMSolver3D<T>& solver) {
    const auto& nodes = solver.getNodes();
    auto& facets = solver.getSurfaceFacets();

    if (m_node_facets.size() < nodes.size()) {
        m_node_facets.resize(nodes.size());
    }
    for (size_t i = 0; i < nodes.size(); ++i) {
        m_node_facets[i].clear();
    }
    m_facet_corner_normals.assign(facets.size(), {{{static_cast<T>(0), static_cast<T>(0), static_cast<T>(0)},
                                                    {static_cast<T>(0), static_cast<T>(0), static_cast<T>(0)},
                                                    {static_cast<T>(0), static_cast<T>(0), static_cast<T>(0)},
                                                    {static_cast<T>(0), static_cast<T>(0), static_cast<T>(0)}}});

    // Step 1: Dynamically update facet unit normals and areas, build node-to-facets mapping
    for (int f = 0; f < static_cast<int>(facets.size()); ++f) {
        auto& facet = facets[f];
        if (facet.is_eroded) continue;

        const auto& n0 = nodes[facet.node_ids[0]];
        const auto& n1 = nodes[facet.node_ids[1]];
        const auto& n2 = nodes[facet.node_ids[2]];
        const auto& n3 = nodes[facet.node_ids[3]];

        T d1[3] = {n2.x[0] - n0.x[0], n2.x[1] - n0.x[1], n2.x[2] - n0.x[2]};
        T d2[3] = {n3.x[0] - n1.x[0], n3.x[1] - n1.x[1], n3.x[2] - n1.x[2]};

        T nx = d1[1]*d2[2] - d1[2]*d2[1];
        T ny = d1[2]*d2[0] - d1[0]*d2[2];
        T nz = d1[0]*d2[1] - d1[1]*d2[0];

        T len = std::sqrt(nx*nx + ny*ny + nz*nz);
        if (len > static_cast<T>(1.0e-12f)) {
            facet.normal[0] = nx / len;
            facet.normal[1] = ny / len;
            facet.normal[2] = nz / len;
            facet.area = static_cast<T>(0.5f) * len;
        }

        T min_fx = std::min({n0.x[0], n1.x[0], n2.x[0], n3.x[0]});
        T max_fx = std::max({n0.x[0], n1.x[0], n2.x[0], n3.x[0]});
        T min_fy = std::min({n0.x[1], n1.x[1], n2.x[1], n3.x[1]});
        T max_fy = std::max({n0.x[1], n1.x[1], n2.x[1], n3.x[1]});
        T min_fz = std::min({n0.x[2], n1.x[2], n2.x[2], n3.x[2]});
        T max_fz = std::max({n0.x[2], n1.x[2], n2.x[2], n3.x[2]});
        T margin = static_cast<T>(0.8f) * std::sqrt(facet.area > static_cast<T>(1.0e-12f) ? facet.area : static_cast<T>(1.0e-4f));
        facet.bbox_min[0] = min_fx - margin;
        facet.bbox_min[1] = min_fy - margin;
        facet.bbox_min[2] = min_fz - margin;
        facet.bbox_max[0] = max_fx + margin;
        facet.bbox_max[1] = max_fy + margin;
        facet.bbox_max[2] = max_fz + margin;

        const int n_corners = (facet.node_ids[2] == facet.node_ids[3]) ? 3 : 4;
        for (int k = 0; k < n_corners; ++k) {
            int nid = facet.node_ids[k];
            if (nid >= 0 && nid < static_cast<int>(nodes.size())) {
                m_node_facets[nid].push_back(f);
            }
        }
    }

    // Step 2: Compute feature-angle nodal surface normals for each facet's corner nodes
    for (int f = 0; f < static_cast<int>(facets.size()); ++f) {
        if (facets[f].is_eroded) continue;
        const auto& facet = facets[f];

        for (int k = 0; k < 4; ++k) {
            int nid = facet.node_ids[k];
            T n_acc[3] = {static_cast<T>(0.0f), static_cast<T>(0.0f), static_cast<T>(0.0f)};

            for (int neighbor_f : m_node_facets[nid]) {
                if (facets[neighbor_f].is_eroded) continue;
                T dot_prod = facet.normal[0] * facets[neighbor_f].normal[0] +
                             facet.normal[1] * facets[neighbor_f].normal[1] +
                             facet.normal[2] * facets[neighbor_f].normal[2];
                if (dot_prod > static_cast<T>(0.5f)) { // Feature angle <= 60 deg (filters out 90-deg sharp edges)
                    n_acc[0] += facets[neighbor_f].area * facets[neighbor_f].normal[0];
                    n_acc[1] += facets[neighbor_f].area * facets[neighbor_f].normal[1];
                    n_acc[2] += facets[neighbor_f].area * facets[neighbor_f].normal[2];
                }
            }

            T acc_len = std::sqrt(n_acc[0]*n_acc[0] + n_acc[1]*n_acc[1] + n_acc[2]*n_acc[2]);
            if (acc_len > static_cast<T>(1.0e-12f)) {
                m_facet_corner_normals[f][k][0] = n_acc[0] / acc_len;
                m_facet_corner_normals[f][k][1] = n_acc[1] / acc_len;
                m_facet_corner_normals[f][k][2] = n_acc[2] / acc_len;
            } else {
                m_facet_corner_normals[f][k][0] = facet.normal[0];
                m_facet_corner_normals[f][k][1] = facet.normal[1];
                m_facet_corner_normals[f][k][2] = facet.normal[2];
            }
        }
    }
}

template <typename T>
void FEMContact3D<T>::applyPenaltyForces(FEMSolver3D<T>& solver, T dt) {
    auto& nodes = solver.getNodes();
    const auto& facets = solver.getSurfaceFacets();
    const auto& elements = solver.getElements();
    const auto& materials = solver.getMaterialTables();

    for (auto& node : nodes) {
        node.f_contact[0] = 0.0f;
        node.f_contact[1] = 0.0f;
        node.f_contact[2] = 0.0f;
    }

    m_node_f_mag.assign(nodes.size(), static_cast<T>(0.0f));
    m_node_f_dir.assign(nodes.size(), {static_cast<T>(0.0f), static_cast<T>(0.0f), static_cast<T>(0.0f)});
    m_node_f_facet_idx.assign(nodes.size(), -1);
    m_node_N_shape.assign(nodes.size(), {static_cast<T>(0.0f), static_cast<T>(0.0f), static_cast<T>(0.0f), static_cast<T>(0.0f)});

    // Precompute O(1) part_id -> K_bulk lookup table once per step
    int max_part_id = 0;
    for (const auto& elem : elements) {
        if (!elem.is_eroded && elem.part_id > max_part_id) {
            max_part_id = elem.part_id;
        }
    }
    m_part_bulk_modulus.assign(static_cast<size_t>(max_part_id + 1), static_cast<T>(-1.0f));
    for (const auto& elem : elements) {
        if (elem.is_eroded || elem.part_id < 0) continue;
        if (m_part_bulk_modulus[elem.part_id] < static_cast<T>(0.0f)) {
            if (elem.mat_id >= 0 && elem.mat_id < static_cast<int>(materials.size())) {
                const auto& mat = materials[elem.mat_id];
                m_part_bulk_modulus[elem.part_id] = Blast::Materials::getEffectiveBulkModulus<T>(mat);
            } else {
                m_part_bulk_modulus[elem.part_id] = static_cast<T>(160.0e9f);
            }
        }
    }

    for (const auto& candidate : m_candidate_pairs) {
        auto& node = nodes[candidate.node_idx];
        const auto& facet = facets[candidate.facet_idx];
        if (facet.is_eroded || node.is_eroded) continue;

        // Enforce outward surface normal opposition across all contact pairs (unit-normal sum avoids high-aspect-ratio bias)
        T n_node[3] = {static_cast<T>(0.0f), static_cast<T>(0.0f), static_cast<T>(0.0f)};
        for (int neighbor_f : m_node_facets[candidate.node_idx]) {
            if (facets[neighbor_f].is_eroded || facets[neighbor_f].area <= static_cast<T>(0.5e-12f)) continue;
            n_node[0] += facets[neighbor_f].normal[0];
            n_node[1] += facets[neighbor_f].normal[1];
            n_node[2] += facets[neighbor_f].normal[2];
        }
        T n_node_len = std::sqrt(n_node[0]*n_node[0] + n_node[1]*n_node[1] + n_node[2]*n_node[2]);
        if (n_node_len <= static_cast<T>(1.0e-12f)) {
            continue;
        }
        T inv_n_len = static_cast<T>(1.0f) / n_node_len;
        T dot_normals = (n_node[0]*facet.normal[0] + n_node[1]*facet.normal[1] + n_node[2]*facet.normal[2]) * inv_n_len;
        if (dot_normals > static_cast<T>(-0.15f)) {
            continue;
        }

        // Fast bounding box reject using precomputed bounds
        if (node.x[0] < facet.bbox_min[0] || node.x[0] > facet.bbox_max[0] ||
            node.x[1] < facet.bbox_min[1] || node.x[1] > facet.bbox_max[1] ||
            node.x[2] < facet.bbox_min[2] || node.x[2] > facet.bbox_max[2]) continue;

        const bool is_tri = (facet.node_ids[2] == facet.node_ids[3]);
        T v0[3] = {nodes[facet.node_ids[0]].x[0], nodes[facet.node_ids[0]].x[1], nodes[facet.node_ids[0]].x[2]};
        T v1[3] = {nodes[facet.node_ids[1]].x[0], nodes[facet.node_ids[1]].x[1], nodes[facet.node_ids[1]].x[2]};
        T v2[3] = {nodes[facet.node_ids[2]].x[0], nodes[facet.node_ids[2]].x[1], nodes[facet.node_ids[2]].x[2]};
        T v3[3] = {nodes[facet.node_ids[3]].x[0], nodes[facet.node_ids[3]].x[1], nodes[facet.node_ids[3]].x[2]};

        // Closed-form analytical projection onto face local tangent frame (for tri: v3 == v2, so e3 = v2 - v0)
        T e1[3] = {v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2]};
        T e3[3] = {v3[0] - v0[0], v3[1] - v0[1], v3[2] - v0[2]};
        T dx_v0[3] = {node.x[0] - v0[0], node.x[1] - v0[1], node.x[2] - v0[2]};

        T len1_sq = e1[0]*e1[0] + e1[1]*e1[1] + e1[2]*e1[2];
        T len3_sq = e3[0]*e3[0] + e3[1]*e3[1] + e3[2]*e3[2];
        T dot_e1_e3 = e1[0]*e3[0] + e1[1]*e3[1] + e1[2]*e3[2];

        T det_tangent = len1_sq * len3_sq - dot_e1_e3 * dot_e1_e3;
        T u_param = is_tri ? static_cast<T>(1.0f / 3.0f) : static_cast<T>(0.5f);
        T v_param = is_tri ? static_cast<T>(1.0f / 3.0f) : static_cast<T>(0.5f);

        if (std::abs(det_tangent) > static_cast<T>(1.0e-12f)) {
            T proj1 = dx_v0[0]*e1[0] + dx_v0[1]*e1[1] + dx_v0[2]*e1[2];
            T proj3 = dx_v0[0]*e3[0] + dx_v0[1]*e3[1] + dx_v0[2]*e3[2];
            T inv_det = static_cast<T>(1.0f) / det_tangent;
            u_param = (proj1 * len3_sq - proj3 * dot_e1_e3) * inv_det;
            v_param = (proj3 * len1_sq - proj1 * dot_e1_e3) * inv_det;
        } else {
            u_param = (len1_sq > static_cast<T>(1.0e-12f)) ? ((dx_v0[0]*e1[0] + dx_v0[1]*e1[1] + dx_v0[2]*e1[2]) / len1_sq) : static_cast<T>(0.5f);
            v_param = (len3_sq > static_cast<T>(1.0e-12f)) ? ((dx_v0[0]*e3[0] + dx_v0[1]*e3[1] + dx_v0[2]*e3[2]) / len3_sq) : static_cast<T>(0.5f);
        }

        T N_shape[4];
        if (is_tri) {
            if (u_param < static_cast<T>(-0.05f) || v_param < static_cast<T>(-0.05f) ||
                (u_param + v_param) > static_cast<T>(1.05f)) continue;
            T u_clamped = std::max(static_cast<T>(0.0f), std::min(static_cast<T>(1.0f), u_param));
            T v_clamped = std::max(static_cast<T>(0.0f), std::min(static_cast<T>(1.0f), v_param));
            if (u_clamped + v_clamped > static_cast<T>(1.0f)) {
                T s_uv = u_clamped + v_clamped;
                u_clamped /= s_uv;
                v_clamped /= s_uv;
            }
            N_shape[0] = static_cast<T>(1.0f) - u_clamped - v_clamped;
            N_shape[1] = u_clamped;
            N_shape[2] = v_clamped;
            N_shape[3] = static_cast<T>(0.0f);
        } else {
            if (u_param < static_cast<T>(-0.05f) || u_param > static_cast<T>(1.05f) ||
                v_param < static_cast<T>(-0.05f) || v_param > static_cast<T>(1.05f)) continue;
            T u_clamped = std::max(static_cast<T>(0.0f), std::min(static_cast<T>(1.0f), u_param));
            T v_clamped = std::max(static_cast<T>(0.0f), std::min(static_cast<T>(1.0f), v_param));
            N_shape[0] = (static_cast<T>(1.0f) - u_clamped) * (static_cast<T>(1.0f) - v_clamped);
            N_shape[1] = u_clamped * (static_cast<T>(1.0f) - v_clamped);
            N_shape[2] = u_clamped * v_clamped;
            N_shape[3] = (static_cast<T>(1.0f) - u_clamped) * v_clamped;
        }

        // Interpolate exact target surface point on face
        T x_surf[3] = {
            N_shape[0]*v0[0] + N_shape[1]*v1[0] + N_shape[2]*v2[0] + N_shape[3]*v3[0],
            N_shape[0]*v0[1] + N_shape[1]*v1[1] + N_shape[2]*v2[1] + N_shape[3]*v3[1],
            N_shape[0]*v0[2] + N_shape[1]*v1[2] + N_shape[2]*v2[2] + N_shape[3]*v3[2]
        };

        // True geometric distance vector from exact projected surface point
        T dx_surf[3] = {node.x[0] - x_surf[0], node.x[1] - x_surf[1], node.x[2] - x_surf[2]};

        T contact_normal[3] = {facet.normal[0], facet.normal[1], facet.normal[2]};

        // Exact penetration depth along smooth surface contact normal
        T penetration = -(dx_surf[0]*contact_normal[0] + dx_surf[1]*contact_normal[1] + dx_surf[2]*contact_normal[2]);

        T h_elem = std::sqrt(facet.area > static_cast<T>(1.0e-24f) ? facet.area : static_cast<T>(1.0e-24f));
        if (facet.element_id >= 0 && facet.element_id < static_cast<int>(elements.size())) {
            T elem_V = elements[facet.element_id].V;
            if (elem_V > static_cast<T>(1.0e-30f) && facet.area > static_cast<T>(1.0e-24f)) {
                h_elem = (is_tri ? static_cast<T>(3.0f) : static_cast<T>(1.0f)) * elem_V / facet.area;
            }
        }
        T max_penetration = static_cast<T>(0.35f) * h_elem;

        // Tangential offset check: Ensure node is physically over the facet and not far off the edge
        T dx_t0 = dx_surf[0] + penetration * contact_normal[0];
        T dx_t1 = dx_surf[1] + penetration * contact_normal[1];
        T dx_t2 = dx_surf[2] + penetration * contact_normal[2];
        T d_tangent_sq = dx_t0*dx_t0 + dx_t1*dx_t1 + dx_t2*dx_t2;
        if (d_tangent_sq > static_cast<T>(0.04f) * h_elem * h_elem) continue;

        if (penetration > static_cast<T>(0.0f) && penetration <= max_penetration) {
            T eff_penetration = std::min(penetration, static_cast<T>(0.30f) * h_elem);

            T K_master = static_cast<T>(160.0e9f);
            T p_elem_master = static_cast<T>(0.0f);
            if (facet.element_id >= 0 && facet.element_id < static_cast<int>(elements.size())) {
                const auto& elem = elements[facet.element_id];
                p_elem_master = std::max(static_cast<T>(0.0f), -(elem.sigma[0][0] + elem.sigma[1][1] + elem.sigma[2][2]) / static_cast<T>(3.0f));
                if (elem.mat_id >= 0 && elem.mat_id < static_cast<int>(materials.size())) {
                    const auto& mat = materials[elem.mat_id];
                    T v_rel = (elem.V0 > static_cast<T>(1.0e-18f) && elem.V > static_cast<T>(0.0f))
                        ? (elem.V / elem.V0) : static_cast<T>(1.0f);
                    K_master = Blast::Materials::getEffectiveBulkModulus<T>(mat, v_rel);
                }
                K_master = std::max(K_master, static_cast<T>(3.0f) * p_elem_master);
            }

            T K_slave = K_master;
            int slave_part = m_node_part_id[candidate.node_idx];
            if (slave_part >= 0 && slave_part < static_cast<int>(m_part_bulk_modulus.size()) &&
                m_part_bulk_modulus[slave_part] > static_cast<T>(0.0f)) {
                K_slave = m_part_bulk_modulus[slave_part];
            }

            // Harmonic mean interface bulk modulus for general dissimilar materials
            T K_interface = (static_cast<T>(2.0f) * K_master * K_slave) / (K_master + K_slave + static_cast<T>(1.0e-30f));

            T m_facet_avg = is_tri
                ? ((nodes[facet.node_ids[0]].m + nodes[facet.node_ids[1]].m + nodes[facet.node_ids[2]].m) / static_cast<T>(3.0f))
                : (static_cast<T>(0.25f) * (nodes[facet.node_ids[0]].m + nodes[facet.node_ids[1]].m + nodes[facet.node_ids[2]].m + nodes[facet.node_ids[3]].m));
            T m_sum = node.m + m_facet_avg;
            T m_pair = (m_sum > static_cast<T>(1.0e-30f)) ? (node.m * m_facet_avg / m_sum) : static_cast<T>(1.0e-30f);

            T dt_safe = (dt > static_cast<T>(1.0e-12f)) ? dt : static_cast<T>(1.0e-12f);
            T k_dyn = static_cast<T>(0.50f) * m_pair / (dt_safe * dt_safe);
            T k_geom = (static_cast<T>(0.10f) * K_interface) * h_elem;
            T k_base = (k_geom < k_dyn) ? k_geom : k_dyn;
            T k_stiff = m_penalty_scale * k_base;
            if (k_stiff < static_cast<T>(1.0e5f)) k_stiff = static_cast<T>(1.0e5f);
            T f_spring = k_stiff * eff_penetration;

            T vf0 = N_shape[0]*nodes[facet.node_ids[0]].v[0] + N_shape[1]*nodes[facet.node_ids[1]].v[0] + N_shape[2]*nodes[facet.node_ids[2]].v[0] + N_shape[3]*nodes[facet.node_ids[3]].v[0];
            T vf1 = N_shape[0]*nodes[facet.node_ids[0]].v[1] + N_shape[1]*nodes[facet.node_ids[1]].v[1] + N_shape[2]*nodes[facet.node_ids[2]].v[1] + N_shape[3]*nodes[facet.node_ids[3]].v[1];
            T vf2 = N_shape[0]*nodes[facet.node_ids[0]].v[2] + N_shape[1]*nodes[facet.node_ids[1]].v[2] + N_shape[2]*nodes[facet.node_ids[2]].v[2] + N_shape[3]*nodes[facet.node_ids[3]].v[2];
            T v_rel_n = (node.v[0] - vf0)*contact_normal[0] + (node.v[1] - vf1)*contact_normal[1] + (node.v[2] - vf2)*contact_normal[2];

            T f_damp = static_cast<T>(0.0f);
            if (v_rel_n < static_cast<T>(0.0f)) {
                T c = static_cast<T>(2.0f) * m_contact_damping * std::sqrt(k_stiff * m_pair);
                f_damp = -c * v_rel_n;
            }

            T f_total = f_spring + f_damp;
            T v_limit = std::max(static_cast<T>(1.5f) * std::abs(v_rel_n), static_cast<T>(1.0f));
            T f_max = m_pair * v_limit / dt_safe;
            if (facet.element_id >= 0 && facet.element_id < static_cast<int>(elements.size())) {
                const auto& elem = elements[facet.element_id];
                if (elem.mat_id >= 0 && elem.mat_id < static_cast<int>(materials.size())) {
                    const auto& f_mat = materials[elem.mat_id];
                    float raw_sy = std::max(std::max(f_mat.yield_stress, f_mat.jc_A), std::max(f_mat.sg_Y0, f_mat.fc));
                    T sigma_y = static_cast<T>(raw_sy > 0.0f ? raw_sy : 400.0e6f);
                    T f_mat_cap = std::max(static_cast<T>(1.5f) * sigma_y, p_elem_master) * facet.area;
                    if (f_max > f_mat_cap && f_mat_cap > static_cast<T>(1.0e3f)) f_max = f_mat_cap;
                }
            }
            f_total = std::min(f_total, f_max);

            if (f_total > m_node_f_mag[candidate.node_idx]) {
                m_node_f_mag[candidate.node_idx] = f_total;
                m_node_f_dir[candidate.node_idx][0] = contact_normal[0];
                m_node_f_dir[candidate.node_idx][1] = contact_normal[1];
                m_node_f_dir[candidate.node_idx][2] = contact_normal[2];
                m_node_f_facet_idx[candidate.node_idx] = candidate.facet_idx;
                for (int k = 0; k < 4; ++k) {
                    m_node_N_shape[candidate.node_idx][k] = N_shape[k];
                }
            }
        }
    }

    // Pass 2: Apply equal and opposite normal & Coulomb friction forces to node and facet nodes
    for (size_t nid = 0; nid < nodes.size(); ++nid) {
        if (m_node_f_mag[nid] > static_cast<T>(0.0f)) {
            auto& node = nodes[nid];
            T f_mag = m_node_f_mag[nid];
            T nx = m_node_f_dir[nid][0];
            T ny = m_node_f_dir[nid][1];
            T nz = m_node_f_dir[nid][2];

            int fid = m_node_f_facet_idx[nid];
            const auto& facet = facets[fid];
            const bool is_tri = (facet.node_ids[2] == facet.node_ids[3]);

            T f_normal[3] = {f_mag * nx, f_mag * ny, f_mag * nz};

            // Coulomb Tangential Friction Force
            T f_tangential[3] = {static_cast<T>(0.0f), static_cast<T>(0.0f), static_cast<T>(0.0f)};
            if (m_mu_static > static_cast<T>(0.0f) || m_mu_kinetic > static_cast<T>(0.0f)) {
                T v_rel[3] = {node.v[0], node.v[1], node.v[2]};
                for (int k = 0; k < 4; ++k) {
                    int fnid = facet.node_ids[k];
                    T N_k = m_node_N_shape[nid][k];
                    v_rel[0] -= N_k * nodes[fnid].v[0];
                    v_rel[1] -= N_k * nodes[fnid].v[1];
                    v_rel[2] -= N_k * nodes[fnid].v[2];
                }

                T v_rel_n = v_rel[0]*nx + v_rel[1]*ny + v_rel[2]*nz;
                T v_tan[3] = {
                    v_rel[0] - v_rel_n * nx,
                    v_rel[1] - v_rel_n * ny,
                    v_rel[2] - v_rel_n * nz
                };

                T v_tan_len = std::sqrt(v_tan[0]*v_tan[0] + v_tan[1]*v_tan[1] + v_tan[2]*v_tan[2]);
                if (v_tan_len > static_cast<T>(1.0e-6f)) {
                    T mu = m_mu_kinetic + (m_mu_static - m_mu_kinetic) * std::exp(-static_cast<T>(10.0f) * v_tan_len);
                    T f_fric_limit = mu * f_mag;

                    T m_facet = is_tri
                        ? ((nodes[facet.node_ids[0]].m + nodes[facet.node_ids[1]].m + nodes[facet.node_ids[2]].m) / static_cast<T>(3.0f))
                        : (static_cast<T>(0.25f) * (nodes[facet.node_ids[0]].m + nodes[facet.node_ids[1]].m + nodes[facet.node_ids[2]].m + nodes[facet.node_ids[3]].m));
                    T m_pair = (node.m * m_facet) / (node.m + m_facet > static_cast<T>(1.0e-12f) ? node.m + m_facet : static_cast<T>(1.0e-12f));
                    T f_stick = m_pair * v_tan_len / (dt > static_cast<T>(1.0e-12f) ? dt : static_cast<T>(1.0e-12f));

                    T f_tan_mag = std::min(f_fric_limit, f_stick);
                    T inv_v_tan = static_cast<T>(1.0f) / v_tan_len;

                    f_tangential[0] = -f_tan_mag * (v_tan[0] * inv_v_tan);
                    f_tangential[1] = -f_tan_mag * (v_tan[1] * inv_v_tan);
                    f_tangential[2] = -f_tan_mag * (v_tan[2] * inv_v_tan);
                }
            }

            T f_total_node[3] = {
                f_normal[0] + f_tangential[0],
                f_normal[1] + f_tangential[1],
                f_normal[2] + f_tangential[2]
            };

            node.f_contact[0] += f_total_node[0];
            node.f_contact[1] += f_total_node[1];
            node.f_contact[2] += f_total_node[2];

            for (int k = 0; k < 4; ++k) {
                int fnid = facet.node_ids[k];
                T N_k = m_node_N_shape[nid][k];
                nodes[fnid].f_contact[0] -= N_k * f_total_node[0];
                nodes[fnid].f_contact[1] -= N_k * f_total_node[1];
                nodes[fnid].f_contact[2] -= N_k * f_total_node[2];
            }
        }
    }
}

template <typename T>
void FEMContact3D<T>::solveElementPinballContact(FEMSolver3D<T>& solver, T dt) {
    auto& nodes = solver.getNodes();
    const auto& elements = solver.getElements();
    auto& pinballs = solver.getPinballs();
    const int num_elems = static_cast<int>(elements.size());
    if (num_elems == 0 || pinballs.size() != elements.size()) return;

    // Reset nodal contact forces
    for (auto& n : nodes) {
        n.f_contact[0] = n.f_contact[1] = n.f_contact[2] = static_cast<T>(0.0f);
    }

    // Determine base cell size from [r_min, r_max] so octave 3 always covers 2 * r_max
    T r_min = static_cast<T>(1.0e30f);
    T r_max = static_cast<T>(0.0f);
    int active_count = 0;
    for (int e = 0; e < num_elems; ++e) {
        const auto& pb = pinballs[e];
        if ((pb.flags & FEM_PINBALL_ACTIVE) && pb.R > static_cast<T>(1.0e-9f)) {
            if (pb.R < r_min) r_min = pb.R;
            if (pb.R > r_max) r_max = pb.R;
            active_count++;
        }
    }
    if (active_count < 2 || r_min >= static_cast<T>(1.0e29f)) return;

    const T base_cell = std::max(
        std::max(static_cast<T>(2.0f) * r_min, static_cast<T>(0.25f) * r_max),
        static_cast<T>(1.0e-6f));
    const uint32_t table_size = kPinballTableSize;
    if (m_pb_cell_head.size() != static_cast<size_t>(4u * table_size)) {
        m_pb_cell_head.assign(4u * table_size, -1);
    } else {
        std::fill(m_pb_cell_head.begin(), m_pb_cell_head.end(), -1);
    }
    if (m_pb_next.size() < static_cast<size_t>(num_elems)) {
        m_pb_next.resize(num_elems, -1);
        m_pb_octave.resize(num_elems, 0);
        m_pb_J_accum.resize(static_cast<size_t>(num_elems) * 3, static_cast<T>(0.0f));
        m_pb_J_total.resize(static_cast<size_t>(num_elems) * 3, static_cast<T>(0.0f));
    }

    // Insert all active intact elements + active free eroded debris into 4-octave spatial hash
    bool octave_used[4] = {false, false, false, false};
    for (int e = 0; e < num_elems; ++e) {
        const auto& pb = pinballs[e];
        if (!(pb.flags & FEM_PINBALL_ACTIVE) || pb.R <= static_cast<T>(1.0e-9f)) {
            m_pb_next[e] = -1;
            continue;
        }
        const T ratio = (static_cast<T>(2.0f) * pb.R) / base_cell;
        int oct = 0;
        if (ratio > static_cast<T>(1.0f)) {
            oct = static_cast<int>(std::ceil(std::log2(static_cast<double>(ratio))));
            if (oct < 0) oct = 0;
            if (oct > 3) oct = 3;
        }
        m_pb_octave[e] = oct;
        octave_used[oct] = true;
        const T cell_h = base_cell * static_cast<T>(1 << oct);
        const T inv_h = static_cast<T>(1.0f) / cell_h;
        const int cx = static_cast<int>(std::floor(pb.x[0] * inv_h));
        const int cy = static_cast<int>(std::floor(pb.x[1] * inv_h));
        const int cz = static_cast<int>(std::floor(pb.x[2] * inv_h));
        const uint32_t bucket = static_cast<uint32_t>(oct) * table_size + femPinballHashCell3D(cx, cy, cz, table_size);
        m_pb_next[e] = m_pb_cell_head[bucket];
        m_pb_cell_head[bucket] = e;
    }

    // Store total impulse applied to intact elements across 4 Jacobi sweeps
    std::fill(m_pb_J_total.begin(), m_pb_J_total.begin() + static_cast<size_t>(num_elems) * 3, static_cast<T>(0.0f));
    const T dt_safe = (dt > static_cast<T>(1.0e-12f)) ? dt : static_cast<T>(1.0e-12f);
    const T inv_dt = static_cast<T>(1.0f) / dt_safe;
    const T jacobi_omega = static_cast<T>(0.5f);

    for (int sweep = 0; sweep < 4; ++sweep) {
        std::fill(m_pb_J_accum.begin(), m_pb_J_accum.begin() + static_cast<size_t>(num_elems) * 3, static_cast<T>(0.0f));

        for (int e = 0; e < num_elems; ++e) {
            const auto& pbA = pinballs[e];
            if (!(pbA.flags & FEM_PINBALL_ACTIVE) || pbA.R <= static_cast<T>(1.0e-9f)) continue;
            const bool a_free = (pbA.flags & FEM_PINBALL_FREE_DEBRIS) != 0;
            const bool a_surf = a_free || ((pbA.flags & FEM_PINBALL_EXPOSED) != 0);
            const bool a_tet = (pbA.flags & FEM_PINBALL_TET4) != 0;
            const int octA = m_pb_octave[e];

            const int oct_start = a_surf ? octA : (octA + 1);
            if (oct_start >= 4) continue;

            for (int octB = oct_start; octB < 4; ++octB) {
                if (!octave_used[octB]) continue;
                const T cell_h = base_cell * static_cast<T>(1 << octB);
                const T inv_h = static_cast<T>(1.0f) / cell_h;
                const int cx0 = static_cast<int>(std::floor(pbA.x[0] * inv_h));
                const int cy0 = static_cast<int>(std::floor(pbA.x[1] * inv_h));
                const int cz0 = static_cast<int>(std::floor(pbA.x[2] * inv_h));

                for (int dz = -1; dz <= 1; ++dz) {
                    for (int dy = -1; dy <= 1; ++dy) {
                        for (int dx = -1; dx <= 1; ++dx) {
                            const uint32_t bucket = static_cast<uint32_t>(octB) * table_size +
                                                    femPinballHashCell3D(cx0 + dx, cy0 + dy, cz0 + dz, table_size);
                            for (int nb = m_pb_cell_head[bucket]; nb >= 0; nb = m_pb_next[nb]) {
                                const auto& pbB = pinballs[nb];
                                if (!(pbB.flags & FEM_PINBALL_ACTIVE)) continue;
                                const bool b_free = (pbB.flags & FEM_PINBALL_FREE_DEBRIS) != 0;
                                const bool b_surf = b_free || ((pbB.flags & FEM_PINBALL_EXPOSED) != 0);
                                if (!a_surf && !b_surf) continue;
                                // Evaluate each unordered pair exactly once
                                if (a_surf && b_surf && octB == octA && nb <= e) continue;
                                const bool b_tet = (pbB.flags & FEM_PINBALL_TET4) != 0;

                                // Exact shared-node exclusion for intact elements
                                if (!a_free && !b_free) {
                                    if (femElementsShareNode(elements[e], a_tet, elements[nb], b_tet)) continue;
                                }

                                const auto& contact_pairs = solver.getContactPairs();
                                T pair_mu_s = m_mu_static, pair_mu_k = m_mu_kinetic, pair_pen = m_penalty_scale, pair_damp = m_contact_damping;
                                if (!contact_pairs.empty()) {
                                    resolveFEMContactPair<T>(
                                        pbA.part_id, pbB.part_id,
                                        contact_pairs.data(), static_cast<int>(contact_pairs.size()),
                                        m_mu_static, m_mu_kinetic, m_penalty_scale, m_contact_damping,
                                        pair_mu_s, pair_mu_k, pair_pen, pair_damp);
                                }
                                if (pair_pen <= static_cast<T>(0.0f)) continue;

                                T J_on_A[3];
                                if (computePinballPairImpulse<T>(
                                        pbA.x, pbA.v, pbA.m, pbA.R,
                                        pbB.x, pbB.v, pbB.m, pbB.R,
                                        dt_safe, pair_mu_k, jacobi_omega, J_on_A, pair_mu_s)) {
                                    m_pb_J_accum[e * 3 + 0] += J_on_A[0];
                                    m_pb_J_accum[e * 3 + 1] += J_on_A[1];
                                    m_pb_J_accum[e * 3 + 2] += J_on_A[2];
                                    m_pb_J_accum[nb * 3 + 0] -= J_on_A[0];
                                    m_pb_J_accum[nb * 3 + 1] -= J_on_A[1];
                                    m_pb_J_accum[nb * 3 + 2] -= J_on_A[2];
                                }
                            }
                        }
                    }
                }
            }
        }

        // Apply sweep velocity update for next sweep feedback and accumulate total impulse
        for (int e = 0; e < num_elems; ++e) {
            auto& pb = pinballs[e];
            if (!(pb.flags & FEM_PINBALL_ACTIVE)) continue;
            const T jx = m_pb_J_accum[e * 3 + 0];
            const T jy = m_pb_J_accum[e * 3 + 1];
            const T jz = m_pb_J_accum[e * 3 + 2];
            if (jx == static_cast<T>(0.0f) && jy == static_cast<T>(0.0f) && jz == static_cast<T>(0.0f)) continue;
            if (pb.m > static_cast<T>(1.0e-20f)) {
                const T inv_m = static_cast<T>(1.0f) / pb.m;
                pb.v[0] += jx * inv_m;
                pb.v[1] += jy * inv_m;
                pb.v[2] += jz * inv_m;
            }
            m_pb_J_total[e * 3 + 0] += jx;
            m_pb_J_total[e * 3 + 1] += jy;
            m_pb_J_total[e * 3 + 2] += jz;
        }
    }

    // Distribute accumulated impulse as contact force f_contact = m_pb_J_total / dt to intact element corner nodes
    for (int e = 0; e < num_elems; ++e) {
        const auto& pb = pinballs[e];
        if (!(pb.flags & FEM_PINBALL_ACTIVE) || (pb.flags & FEM_PINBALL_FREE_DEBRIS)) continue;
        const T fx = m_pb_J_total[e * 3 + 0] * inv_dt;
        const T fy = m_pb_J_total[e * 3 + 1] * inv_dt;
        const T fz = m_pb_J_total[e * 3 + 2] * inv_dt;
        if (fx == static_cast<T>(0.0f) && fy == static_cast<T>(0.0f) && fz == static_cast<T>(0.0f)) continue;

        const auto& elem = elements[e];
        const bool is_tet = (pb.flags & FEM_PINBALL_TET4) != 0;
        if (!is_tet) {
            const T w = static_cast<T>(0.125f);
            for (int k = 0; k < 8; ++k) {
                const int nid = elem.node_ids[k];
                nodes[nid].f_contact[0] += w * fx;
                nodes[nid].f_contact[1] += w * fy;
                nodes[nid].f_contact[2] += w * fz;
            }
        } else {
            for (int k = 0; k < 4; ++k) {
                const int nid = elem.node_ids[k];
                const T w = pb.tet_w[k];
                nodes[nid].f_contact[0] += w * fx;
                nodes[nid].f_contact[1] += w * fy;
                nodes[nid].f_contact[2] += w * fz;
            }
        }
    }
}

template <typename T>
void FEMContact3D<T>::solveContact(FEMSolver3D<T>& solver, T dt) {
    if (solver.getContactSearchMethod() == FEMContactSearchMethod::ElementPinball) {
        solveElementPinballContact(solver, dt);
        return;
    }
    updateDynamicSurfaceNormals(solver);
    buildSpatialHash(solver);
    findCandidatePairs(solver);
    applyPenaltyForces(solver, dt);
}

template <typename T>
void FEMContact3D<T>::solveMPMRebarContact(FEMSolver3D<T>& fem_solver, MPMSolver3D& mpm_solver, T dt) {
    auto& nodes = fem_solver.getNodes();
    const auto& trusses = fem_solver.getTrusses();
    const auto& beams = fem_solver.getBeams();
    auto& particles = mpm_solver.getParticles();

    if (particles.empty() || (trusses.empty() && beams.empty())) return;

    const auto& mat_tables = fem_solver.getMaterialTables();

    // Line-to-sphere contact helper lambda
    auto processSegmentContact = [&](int n1_id, int n2_id, T r_bar, int mat_id) {
        if (n1_id < 0 || n1_id >= static_cast<int>(nodes.size()) ||
            n2_id < 0 || n2_id >= static_cast<int>(nodes.size())) return;

        auto& node1 = nodes[n1_id];
        auto& node2 = nodes[n2_id];
        if (node1.is_eroded || node2.is_eroded) return;

        T s[3] = { node2.x[0] - node1.x[0], node2.x[1] - node1.x[1], node2.x[2] - node1.x[2] };
        T L2 = s[0]*s[0] + s[1]*s[1] + s[2]*s[2];
        if (L2 < static_cast<T>(1.0e-12f)) return;
        T L = std::sqrt(L2);

        T dt_safe = (dt > static_cast<T>(1.0e-12f)) ? dt : static_cast<T>(1.0e-12f);
        T E_mat = static_cast<T>(200.0e9f);
        if (mat_id >= 0 && mat_id < static_cast<int>(mat_tables.size())) {
            E_mat = static_cast<T>(mat_tables[mat_id].youngs_modulus > 0.0f ? mat_tables[mat_id].youngs_modulus : 200.0e9f);
        }
        T k_geom = (E_mat * static_cast<T>(3.14159265f) * r_bar * r_bar / L) * static_cast<T>(0.10f);

        for (auto& p : particles) {
            if (p.m <= 0.0f) continue;
            T r_debris = static_cast<T>(p.lp[0] > 0.0f ? p.lp[0] : 0.005f);
            T v_pad = (std::abs(p.v[0]) + std::abs(p.v[1]) + std::abs(p.v[2])) * dt_safe;
            T pad = r_bar + r_debris + v_pad + static_cast<T>(0.01f);
            T min_seg_p[3] = { std::min(node1.x[0], node2.x[0]) - pad, std::min(node1.x[1], node2.x[1]) - pad, std::min(node1.x[2], node2.x[2]) - pad };
            T max_seg_p[3] = { std::max(node1.x[0], node2.x[0]) + pad, std::max(node1.x[1], node2.x[1]) + pad, std::max(node1.x[2], node2.x[2]) + pad };

            // Broad-phase AABB test with velocity padding
            if (static_cast<T>(p.x[0]) < min_seg_p[0] || static_cast<T>(p.x[0]) > max_seg_p[0] ||
                static_cast<T>(p.x[1]) < min_seg_p[1] || static_cast<T>(p.x[1]) > max_seg_p[1] ||
                static_cast<T>(p.x[2]) < min_seg_p[2] || static_cast<T>(p.x[2]) > max_seg_p[2]) {
                continue;
            }

            // Projection of particle center onto segment [x1, x2]
            T xp_rel[3] = { static_cast<T>(p.x[0]) - node1.x[0], static_cast<T>(p.x[1]) - node1.x[1], static_cast<T>(p.x[2]) - node1.x[2] };
            T t = (xp_rel[0]*s[0] + xp_rel[1]*s[1] + xp_rel[2]*s[2]) / L2;
            T t_clamp = std::max(static_cast<T>(0.0f), std::min(static_cast<T>(1.0f), t));

            T xc[3] = { node1.x[0] + t_clamp * s[0], node1.x[1] + t_clamp * s[1], node1.x[2] + t_clamp * s[2] };
            T d[3] = { static_cast<T>(p.x[0]) - xc[0], static_cast<T>(p.x[1]) - xc[1], static_cast<T>(p.x[2]) - xc[2] };
            T dist2 = d[0]*d[0] + d[1]*d[1] + d[2]*d[2];
            T dist = std::sqrt(dist2 > static_cast<T>(1.0e-20f) ? dist2 : static_cast<T>(1.0e-20f));

            T R_contact = r_bar + r_debris;

            // Relative velocity
            T v_seg[3] = {
                (static_cast<T>(1.0f) - t_clamp) * node1.v[0] + t_clamp * node2.v[0],
                (static_cast<T>(1.0f) - t_clamp) * node1.v[1] + t_clamp * node2.v[1],
                (static_cast<T>(1.0f) - t_clamp) * node1.v[2] + t_clamp * node2.v[2]
            };
            T v_rel[3] = { static_cast<T>(p.v[0]) - v_seg[0], static_cast<T>(p.v[1]) - v_seg[1], static_cast<T>(p.v[2]) - v_seg[2] };

            T n[3];
            if (dist > static_cast<T>(1.0e-8f)) {
                n[0] = d[0] / dist; n[1] = d[1] / dist; n[2] = d[2] / dist;
            } else {
                n[0] = static_cast<T>(0.0f); n[1] = static_cast<T>(1.0f); n[2] = static_cast<T>(0.0f);
            }
            T v_n = v_rel[0]*n[0] + v_rel[1]*n[1] + v_rel[2]*n[2];

            // Velocity-aware continuous capture threshold
            T capture_depth = std::max(R_contact, static_cast<T>(1.5f) * std::abs(v_n) * dt_safe);

            if (dist < capture_depth) {
                T delta = R_contact - dist;
                if (delta <= static_cast<T>(0.0f) && v_n < static_cast<T>(0.0f)) delta = -v_n * dt_safe * static_cast<T>(0.5f);
                if (delta > static_cast<T>(0.0f)) {
                    T p_m = static_cast<T>(p.m > 0.0f ? p.m : 0.01f);
                    T m_seg_avg = static_cast<T>(0.5f) * (node1.m + node2.m);
                    T m_pair = (m_seg_avg > static_cast<T>(1.0e-30f) && (p_m + m_seg_avg) > static_cast<T>(1.0e-30f))
                        ? (p_m * m_seg_avg / (p_m + m_seg_avg)) : p_m;
                    T k_dyn = static_cast<T>(0.50f) * m_pair / (dt_safe * dt_safe);
                    T k_base = std::min(k_geom, k_dyn);
                    T k_pen = m_penalty_scale * k_base;
                    if (k_pen < static_cast<T>(1.0e5f)) k_pen = static_cast<T>(1.0e5f);

                    T f_norm_mag = k_pen * delta;
                    T f_damp = static_cast<T>(0.0f);
                    if (v_n < static_cast<T>(0.0f)) {
                        T c_damp = static_cast<T>(2.0f) * m_contact_damping * std::sqrt(k_pen * m_pair);
                        f_damp = -c_damp * v_n;
                    }
                    f_norm_mag += f_damp;

                    T v_limit = std::max(static_cast<T>(1.5f) * std::abs(v_n), static_cast<T>(1.0f));
                    T f_max = m_pair * v_limit / dt_safe;
                    f_norm_mag = std::min(f_norm_mag, f_max);

                    // Tangential friction
                    T v_t[3] = { v_rel[0] - v_n * n[0], v_rel[1] - v_n * n[1], v_rel[2] - v_n * n[2] };
                    T v_t_mag = std::sqrt(v_t[0]*v_t[0] + v_t[1]*v_t[1] + v_t[2]*v_t[2]);
                    T f_fric[3] = { static_cast<T>(0.0f), static_cast<T>(0.0f), static_cast<T>(0.0f) };
                    if (v_t_mag > static_cast<T>(1.0e-6f)) {
                        T mu = m_mu_kinetic + (m_mu_static - m_mu_kinetic) * std::exp(-static_cast<T>(10.0f) * v_t_mag);
                        T f_fric_mag = std::min(mu * f_norm_mag, m_pair * v_t_mag / dt_safe);
                        f_fric[0] = -f_fric_mag * (v_t[0] / v_t_mag);
                        f_fric[1] = -f_fric_mag * (v_t[1] / v_t_mag);
                        f_fric[2] = -f_fric_mag * (v_t[2] / v_t_mag);
                    }

                    T f_tot[3] = {
                        f_norm_mag * n[0] + f_fric[0],
                        f_norm_mag * n[1] + f_fric[1],
                        f_norm_mag * n[2] + f_fric[2]
                    };

                    // Apply contact force impulse on particle
                    if (p.m > 0.0f && dt_safe > static_cast<T>(0.0f)) {
                        p.v[0] += static_cast<float>((f_tot[0] * dt_safe) / static_cast<T>(p.m));
                        p.v[1] += static_cast<float>((f_tot[1] * dt_safe) / static_cast<T>(p.m));
                        p.v[2] += static_cast<float>((f_tot[2] * dt_safe) / static_cast<T>(p.m));
                    }

                    // Apply equal and opposite reaction force on rebar nodes
                    node1.f_contact[0] -= (static_cast<T>(1.0f) - t_clamp) * f_tot[0];
                    node1.f_contact[1] -= (static_cast<T>(1.0f) - t_clamp) * f_tot[1];
                    node1.f_contact[2] -= (static_cast<T>(1.0f) - t_clamp) * f_tot[2];

                    node2.f_contact[0] -= t_clamp * f_tot[0];
                    node2.f_contact[1] -= t_clamp * f_tot[1];
                    node2.f_contact[2] -= t_clamp * f_tot[2];
                }
            }
        }
    };

    int num_trusses = static_cast<int>(trusses.size());
    int num_beams = static_cast<int>(beams.size());

    if (num_trusses > 0) {
        for (const auto& truss : trusses) {
            if (truss.is_eroded || truss.node_ids[0] < 0 || truss.node_ids[1] < 0) continue;
            T r_rebar = std::sqrt(truss.A > static_cast<T>(1.0e-12f) ? (truss.A / static_cast<T>(3.1415926535f)) : static_cast<T>(0.0001f));
            processSegmentContact(truss.node_ids[0], truss.node_ids[1], r_rebar, truss.mat_id);
        }
    }

    if (num_beams > 0) {
        for (const auto& beam : beams) {
            if (beam.is_eroded || beam.node_ids[0] < 0 || beam.node_ids[1] < 0) continue;
            T r_rebar = std::sqrt(beam.A > static_cast<T>(1.0e-12f) ? (beam.A / static_cast<T>(3.1415926535f)) : static_cast<T>(0.0001f));
            processSegmentContact(beam.node_ids[0], beam.node_ids[1], r_rebar, beam.mat_id);
        }
    }
}

template <typename T>
void FEMContact3D<T>::solveMPMFacetContact(FEMSolver3D<T>& fem_solver, MPMSolver3D& mpm_solver, T dt) {
    auto& particles = mpm_solver.getParticles();
    const auto& facets = fem_solver.getSurfaceFacets();
    auto& nodes = fem_solver.getNodes();
    const auto& elements = fem_solver.getElements();
    const auto& materials = fem_solver.getMaterialTables();

    if (particles.empty() || facets.empty() || nodes.empty()) return;

    updateDynamicSurfaceNormals(fem_solver);
    buildSpatialHash(fem_solver);

    T inv_cell = static_cast<T>(1.0f) / m_cell_size;
    T dt_safe = (dt > static_cast<T>(1.0e-12f)) ? dt : static_cast<T>(1.0e-12f);

    for (auto& p : particles) {
        if (p.m <= 0.0f) continue;

        T r_debris = static_cast<T>(p.lp[0] > 0.0f ? p.lp[0] : 0.005f);
        T px = static_cast<T>(p.x[0]);
        T py = static_cast<T>(p.x[1]);
        T pz = static_cast<T>(p.x[2]);

        int pcx = static_cast<int>(std::floor(px * inv_cell));
        int pcy = static_cast<int>(std::floor(py * inv_cell));
        int pcz = static_cast<int>(std::floor(pz * inv_cell));

        T best_f_total = static_cast<T>(0.0f);
        T best_norm[3] = { static_cast<T>(0.0f), static_cast<T>(0.0f), static_cast<T>(0.0f) };
        T best_fric[3] = { static_cast<T>(0.0f), static_cast<T>(0.0f), static_cast<T>(0.0f) };
        int best_fid = -1;
        T best_N[4] = { static_cast<T>(0.0f), static_cast<T>(0.0f), static_cast<T>(0.0f), static_cast<T>(0.0f) };
        T best_dist_n = static_cast<T>(0.0f);
        T best_r_eff = r_debris;
        T best_capture_depth = static_cast<T>(0.0f);
        T best_v_rel_n = static_cast<T>(0.0f);

        T r_broad = std::min(r_debris, static_cast<T>(0.5f) * m_cell_size);
        T v_pad = (std::abs(p.v[0]) + std::abs(p.v[1]) + std::abs(p.v[2])) * dt_safe;
        T total_pad = r_broad + v_pad + static_cast<T>(0.005f);

        for (int dx = -1; dx <= 1; ++dx) {
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dz = -1; dz <= 1; ++dz) {
                    int64_t key = hashCell3D(pcx + dx, pcy + dy, pcz + dz);
                    auto it = m_bucket_facets.find(key);
                    if (it == m_bucket_facets.end() || it->second.empty()) continue;

                    for (int f_idx : it->second) {
                        const auto& facet = facets[f_idx];
                        if (facet.is_eroded) continue;

                        // Broad-phase AABB test with velocity-aware padding
                        if (px < facet.bbox_min[0] - total_pad || px > facet.bbox_max[0] + total_pad ||
                            py < facet.bbox_min[1] - total_pad || py > facet.bbox_max[1] + total_pad ||
                            pz < facet.bbox_min[2] - total_pad || pz > facet.bbox_max[2] + total_pad) {
                            continue;
                        }

                        const bool is_tri = (facet.node_ids[2] == facet.node_ids[3]);
                        T v0[3] = { nodes[facet.node_ids[0]].x[0], nodes[facet.node_ids[0]].x[1], nodes[facet.node_ids[0]].x[2] };
                        T v1[3] = { nodes[facet.node_ids[1]].x[0], nodes[facet.node_ids[1]].x[1], nodes[facet.node_ids[1]].x[2] };
                        T v2[3] = { nodes[facet.node_ids[2]].x[0], nodes[facet.node_ids[2]].x[1], nodes[facet.node_ids[2]].x[2] };
                        T v3[3] = { nodes[facet.node_ids[3]].x[0], nodes[facet.node_ids[3]].x[1], nodes[facet.node_ids[3]].x[2] };

                        // Closed-form analytical projection onto face local tangent frame
                        T e1[3] = { v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2] };
                        T e3[3] = { v3[0] - v0[0], v3[1] - v0[1], v3[2] - v0[2] };
                        T dx_v0[3] = { px - v0[0], py - v0[1], pz - v0[2] };

                        T len1_sq = e1[0]*e1[0] + e1[1]*e1[1] + e1[2]*e1[2];
                        T len3_sq = e3[0]*e3[0] + e3[1]*e3[1] + e3[2]*e3[2];
                        T dot_e1_e3 = e1[0]*e3[0] + e1[1]*e3[1] + e1[2]*e3[2];

                        T det_tangent = len1_sq * len3_sq - dot_e1_e3 * dot_e1_e3;
                        T u_param = is_tri ? static_cast<T>(1.0f / 3.0f) : static_cast<T>(0.5f);
                        T v_param = is_tri ? static_cast<T>(1.0f / 3.0f) : static_cast<T>(0.5f);

                        if (std::abs(det_tangent) > static_cast<T>(1.0e-12f)) {
                            T proj1 = dx_v0[0]*e1[0] + dx_v0[1]*e1[1] + dx_v0[2]*e1[2];
                            T proj3 = dx_v0[0]*e3[0] + dx_v0[1]*e3[1] + dx_v0[2]*e3[2];
                            T inv_det = static_cast<T>(1.0f) / det_tangent;
                            u_param = (proj1 * len3_sq - proj3 * dot_e1_e3) * inv_det;
                            v_param = (proj3 * len1_sq - proj1 * dot_e1_e3) * inv_det;
                        } else {
                            u_param = (len1_sq > static_cast<T>(1.0e-12f)) ? ((dx_v0[0]*e1[0] + dx_v0[1]*e1[1] + dx_v0[2]*e1[2]) / len1_sq) : static_cast<T>(0.5f);
                            v_param = (len3_sq > static_cast<T>(1.0e-12f)) ? ((dx_v0[0]*e3[0] + dx_v0[1]*e3[1] + dx_v0[2]*e3[2]) / len3_sq) : static_cast<T>(0.5f);
                        }

                        T N_shape[4];
                        if (is_tri) {
                            if (u_param < static_cast<T>(-0.08f) || v_param < static_cast<T>(-0.08f) ||
                                (u_param + v_param) > static_cast<T>(1.08f)) continue;
                            T u_clamped = std::max(static_cast<T>(0.0f), std::min(static_cast<T>(1.0f), u_param));
                            T v_clamped = std::max(static_cast<T>(0.0f), std::min(static_cast<T>(1.0f), v_param));
                            if (u_clamped + v_clamped > static_cast<T>(1.0f)) {
                                T s_uv = u_clamped + v_clamped;
                                u_clamped /= s_uv;
                                v_clamped /= s_uv;
                            }
                            N_shape[0] = static_cast<T>(1.0f) - u_clamped - v_clamped;
                            N_shape[1] = u_clamped;
                            N_shape[2] = v_clamped;
                            N_shape[3] = static_cast<T>(0.0f);
                        } else {
                            if (u_param < static_cast<T>(-0.08f) || u_param > static_cast<T>(1.08f) ||
                                v_param < static_cast<T>(-0.08f) || v_param > static_cast<T>(1.08f)) continue;
                            T u_clamped = std::max(static_cast<T>(0.0f), std::min(static_cast<T>(1.0f), u_param));
                            T v_clamped = std::max(static_cast<T>(0.0f), std::min(static_cast<T>(1.0f), v_param));
                            N_shape[0] = (static_cast<T>(1.0f) - u_clamped) * (static_cast<T>(1.0f) - v_clamped);
                            N_shape[1] = u_clamped * (static_cast<T>(1.0f) - v_clamped);
                            N_shape[2] = u_clamped * v_clamped;
                            N_shape[3] = (static_cast<T>(1.0f) - u_clamped) * v_clamped;
                        }

                        // Interpolate exact target surface point on face
                        T x_surf[3] = {
                            N_shape[0]*v0[0] + N_shape[1]*v1[0] + N_shape[2]*v2[0] + N_shape[3]*v3[0],
                            N_shape[0]*v0[1] + N_shape[1]*v1[1] + N_shape[2]*v2[1] + N_shape[3]*v3[1],
                            N_shape[0]*v0[2] + N_shape[1]*v1[2] + N_shape[2]*v2[2] + N_shape[3]*v3[2]
                        };

                        T dx_surf[3] = { px - x_surf[0], py - x_surf[1], pz - x_surf[2] };
                        T contact_normal[3] = { facet.normal[0], facet.normal[1], facet.normal[2] };

                        // Distance along facet normal
                        T dist_n = dx_surf[0]*contact_normal[0] + dx_surf[1]*contact_normal[1] + dx_surf[2]*contact_normal[2];

                        T h_elem = std::sqrt(facet.area > static_cast<T>(1.0e-24f) ? facet.area : static_cast<T>(1.0e-24f));
                        if (facet.element_id >= 0 && facet.element_id < static_cast<int>(elements.size())) {
                            T elem_V = elements[facet.element_id].V;
                            if (elem_V > static_cast<T>(1.0e-30f) && facet.area > static_cast<T>(1.0e-24f)) {
                                h_elem = (is_tri ? static_cast<T>(3.0f) : static_cast<T>(1.0f)) * elem_V / facet.area;
                            }
                        }

                        // Cap swollen gas/debris contact radius to local element scale
                        T r_eff = std::min(r_debris, static_cast<T>(0.25f) * h_elem);

                        // Tangential offset check with mesh-adaptive and particle radius tolerance
                        T dx_t0 = dx_surf[0] - dist_n * contact_normal[0];
                        T dx_t1 = dx_surf[1] - dist_n * contact_normal[1];
                        T dx_t2 = dx_surf[2] - dist_n * contact_normal[2];
                        T d_tangent_sq = dx_t0*dx_t0 + dx_t1*dx_t1 + dx_t2*dx_t2;
                        T d_tan_tol_sq = std::max(static_cast<T>(0.25f) * h_elem * h_elem, static_cast<T>(2.0f) * r_eff * r_eff);
                        if (d_tangent_sq > d_tan_tol_sq) continue;

                        T vf0 = N_shape[0]*nodes[facet.node_ids[0]].v[0] + N_shape[1]*nodes[facet.node_ids[1]].v[0] + N_shape[2]*nodes[facet.node_ids[2]].v[0] + N_shape[3]*nodes[facet.node_ids[3]].v[0];
                        T vf1 = N_shape[0]*nodes[facet.node_ids[0]].v[1] + N_shape[1]*nodes[facet.node_ids[1]].v[1] + N_shape[2]*nodes[facet.node_ids[2]].v[1] + N_shape[3]*nodes[facet.node_ids[3]].v[1];
                        T vf2 = N_shape[0]*nodes[facet.node_ids[0]].v[2] + N_shape[1]*nodes[facet.node_ids[1]].v[2] + N_shape[2]*nodes[facet.node_ids[2]].v[2] + N_shape[3]*nodes[facet.node_ids[3]].v[2];

                        T v_rel[3] = { static_cast<T>(p.v[0]) - vf0, static_cast<T>(p.v[1]) - vf1, static_cast<T>(p.v[2]) - vf2 };
                        T v_rel_n = v_rel[0]*contact_normal[0] + v_rel[1]*contact_normal[1] + v_rel[2]*contact_normal[2];

                        // Unidirectional compressive contact gate:
                        // Never accelerate particles separating (v_rel_n > 0) or exiting out a back face (dist_n < 0 && v_rel_n > 0).
                        if (v_rel_n > static_cast<T>(0.0f)) continue;

                        // Velocity-aware continuous capture threshold: prevents high-speed particles from skipping over contact zone
                        T capture_depth = std::max(static_cast<T>(0.50f) * h_elem, std::max(static_cast<T>(2.0f) * r_eff, static_cast<T>(1.5f) * std::abs(v_rel_n) * dt_safe));

                        if (dist_n < r_eff && dist_n > -capture_depth) {
                            T penetration = r_eff - dist_n;
                            T eff_penetration = std::min(penetration, capture_depth);

                            T K_master = static_cast<T>(160.0e9f);
                            T p_elem_master = static_cast<T>(0.0f);
                            if (facet.element_id >= 0 && facet.element_id < static_cast<int>(elements.size())) {
                                const auto& elem = elements[facet.element_id];
                                p_elem_master = std::max(static_cast<T>(0.0f), -(elem.sigma[0][0] + elem.sigma[1][1] + elem.sigma[2][2]) / static_cast<T>(3.0f));
                                if (elem.mat_id >= 0 && elem.mat_id < static_cast<int>(materials.size())) {
                                    const auto& mat = materials[elem.mat_id];
                                    T v_rel = (elem.V0 > static_cast<T>(1.0e-18f) && elem.V > static_cast<T>(0.0f))
                                        ? (elem.V / elem.V0) : static_cast<T>(1.0f);
                                    K_master = Blast::Materials::getEffectiveBulkModulus<T>(mat, v_rel);
                                }
                                K_master = std::max(K_master, static_cast<T>(3.0f) * p_elem_master);
                            }

                            T m_facet_avg = is_tri
                                ? ((nodes[facet.node_ids[0]].m + nodes[facet.node_ids[1]].m + nodes[facet.node_ids[2]].m) / static_cast<T>(3.0f))
                                : (static_cast<T>(0.25f) * (nodes[facet.node_ids[0]].m + nodes[facet.node_ids[1]].m + nodes[facet.node_ids[2]].m + nodes[facet.node_ids[3]].m));
                            T p_m = static_cast<T>(p.m > 0.0f ? p.m : 0.01f);
                            T m_sum = p_m + m_facet_avg;
                            T m_pair = (m_sum > static_cast<T>(1.0e-30f)) ? (p_m * m_facet_avg / m_sum) : static_cast<T>(1.0e-30f);

                            // Self-adaptive dynamic mass-time matched stiffness + bulk modulus stiffness (Dimensionless scale)
                            T k_dyn = static_cast<T>(0.50f) * m_pair / (dt_safe * dt_safe);
                            T k_geom = (static_cast<T>(0.10f) * K_master) * h_elem;
                            T k_base = std::min(k_geom, k_dyn);
                            T k_stiff = m_penalty_scale * k_base;
                            if (k_stiff < static_cast<T>(1.0e5f)) k_stiff = static_cast<T>(1.0e5f);
                            T f_spring = k_stiff * eff_penetration;

                            T f_damp = static_cast<T>(0.0f);
                            if (v_rel_n < static_cast<T>(0.0f)) {
                                T c = static_cast<T>(2.0f) * m_contact_damping * std::sqrt(k_stiff * m_pair);
                                f_damp = -c * v_rel_n;
                            }

                            T f_total = f_spring + f_damp;
                            T v_limit = std::max(static_cast<T>(1.5f) * std::abs(v_rel_n), static_cast<T>(1.0f));
                            T f_max = m_pair * v_limit / dt_safe;
                            if (facet.element_id >= 0 && facet.element_id < static_cast<int>(elements.size())) {
                                const auto& elem = elements[facet.element_id];
                                if (elem.mat_id >= 0 && elem.mat_id < static_cast<int>(materials.size())) {
                                    T sigma_y = static_cast<T>(materials[elem.mat_id].yield_stress > 0.0f ? materials[elem.mat_id].yield_stress : 400.0e6f);
                                    T area_frac = std::min(static_cast<T>(1.0f), std::max(static_cast<T>(0.10f), (static_cast<T>(4.0f) * r_eff * r_eff) / std::max(facet.area, static_cast<T>(1.0e-12f))));
                                    T eff_area = facet.area * area_frac;
                                    T f_mat_cap = std::max(static_cast<T>(1.5f) * sigma_y, p_elem_master) * eff_area;
                                    if (f_max > f_mat_cap && f_mat_cap > static_cast<T>(1.0e3f)) f_max = f_mat_cap;
                                }
                            }
                            f_total = std::min(f_total, f_max);

                            // Tangential friction
                            T f_tangential[3] = { static_cast<T>(0.0f), static_cast<T>(0.0f), static_cast<T>(0.0f) };
                            if (m_mu_kinetic > static_cast<T>(0.0f) || m_mu_static > static_cast<T>(0.0f)) {
                                T v_tan[3] = {
                                    v_rel[0] - v_rel_n * contact_normal[0],
                                    v_rel[1] - v_rel_n * contact_normal[1],
                                    v_rel[2] - v_rel_n * contact_normal[2]
                                };
                                T v_tan_len = std::sqrt(v_tan[0]*v_tan[0] + v_tan[1]*v_tan[1] + v_tan[2]*v_tan[2]);
                                if (v_tan_len > static_cast<T>(1.0e-6f)) {
                                    T mu = m_mu_kinetic + (m_mu_static - m_mu_kinetic) * std::exp(-static_cast<T>(10.0f) * v_tan_len);
                                    T f_fric_limit = mu * f_total;
                                    T f_stick = m_pair * v_tan_len / dt_safe;
                                    T f_tan_mag = std::min(f_fric_limit, f_stick);
                                    T inv_v_tan = static_cast<T>(1.0f) / v_tan_len;
                                    f_tangential[0] = -f_tan_mag * (v_tan[0] * inv_v_tan);
                                    f_tangential[1] = -f_tan_mag * (v_tan[1] * inv_v_tan);
                                    f_tangential[2] = -f_tan_mag * (v_tan[2] * inv_v_tan);
                                }
                            }

                            if (f_total > best_f_total) {
                                best_f_total = f_total;
                                best_norm[0] = contact_normal[0];
                                best_norm[1] = contact_normal[1];
                                best_norm[2] = contact_normal[2];
                                best_fric[0] = f_tangential[0];
                                best_fric[1] = f_tangential[1];
                                best_fric[2] = f_tangential[2];
                                best_fid = f_idx;
                                best_dist_n = dist_n;
                                best_r_eff = r_eff;
                                best_capture_depth = capture_depth;
                                best_v_rel_n = v_rel_n;
                                for (int k = 0; k < 4; ++k) best_N[k] = N_shape[k];
                            }
                        }
                    }
                }
            }
        }

        if (best_fid >= 0 && best_f_total > static_cast<T>(0.0f)) {
            const auto& facet = facets[best_fid];
            T f_tot[3] = {
                best_f_total * best_norm[0] + best_fric[0],
                best_f_total * best_norm[1] + best_fric[1],
                best_f_total * best_norm[2] + best_fric[2]
            };

            T f_react[3] = { f_tot[0], f_tot[1], f_tot[2] };

            // Enforce positional non-penetration for penetrating particles
            if (best_dist_n < static_cast<T>(0.0f) && best_v_rel_n <= static_cast<T>(0.0f)) {
                T target_clearance = static_cast<T>(0.05f) * best_r_eff;
                T corr = std::min(target_clearance - best_dist_n, best_capture_depth);
                if (corr > static_cast<T>(0.0f)) {
                    p.x[0] = static_cast<float>(px + corr * best_norm[0]);
                    p.x[1] = static_cast<float>(py + corr * best_norm[1]);
                    p.x[2] = static_cast<float>(pz + corr * best_norm[2]);
                }
            }

            // Apply contact force impulse on particle with kinematic non-penetration velocity cap
            if (p.m > 0.0f && dt > static_cast<T>(0.0f)) {
                T dt_safe = (dt > static_cast<T>(1.0e-12f)) ? dt : static_cast<T>(1.0e-12f);
                T p_m = static_cast<T>(p.m);
                T v_before[3] = {
                    static_cast<T>(p.v[0]),
                    static_cast<T>(p.v[1]),
                    static_cast<T>(p.v[2])
                };
                T vf0 = best_N[0]*nodes[facet.node_ids[0]].v[0] + best_N[1]*nodes[facet.node_ids[1]].v[0] + best_N[2]*nodes[facet.node_ids[2]].v[0] + best_N[3]*nodes[facet.node_ids[3]].v[0];
                T vf1 = best_N[0]*nodes[facet.node_ids[0]].v[1] + best_N[1]*nodes[facet.node_ids[1]].v[1] + best_N[2]*nodes[facet.node_ids[2]].v[1] + best_N[3]*nodes[facet.node_ids[3]].v[1];
                T vf2 = best_N[0]*nodes[facet.node_ids[0]].v[2] + best_N[1]*nodes[facet.node_ids[1]].v[2] + best_N[2]*nodes[facet.node_ids[2]].v[2] + best_N[3]*nodes[facet.node_ids[3]].v[2];

                T v_rel_n_before = (v_before[0] - vf0)*best_norm[0] + (v_before[1] - vf1)*best_norm[1] + (v_before[2] - vf2)*best_norm[2];

                T v_post[3] = {
                    v_before[0] + (f_tot[0] * dt_safe) / p_m,
                    v_before[1] + (f_tot[1] * dt_safe) / p_m,
                    v_before[2] + (f_tot[2] * dt_safe) / p_m
                };

                T v_post_rel_n = (v_post[0] - vf0)*best_norm[0] + (v_post[1] - vf1)*best_norm[1] + (v_post[2] - vf2)*best_norm[2];
                T max_outbound_vn = (std::abs(v_rel_n_before) > static_cast<T>(5.0f)) ? static_cast<T>(0.5f) * std::abs(v_rel_n_before) : static_cast<T>(5.0f);
                if (v_post_rel_n > max_outbound_vn) {
                    T excess_vn = v_post_rel_n - max_outbound_vn;
                    v_post[0] -= excess_vn * best_norm[0];
                    v_post[1] -= excess_vn * best_norm[1];
                    v_post[2] -= excess_vn * best_norm[2];
                }

                p.v[0] = static_cast<float>(v_post[0]);
                p.v[1] = static_cast<float>(v_post[1]);
                p.v[2] = static_cast<float>(v_post[2]);

                f_react[0] = p_m * (v_post[0] - v_before[0]) / dt_safe;
                f_react[1] = p_m * (v_post[1] - v_before[1]) / dt_safe;
                f_react[2] = p_m * (v_post[2] - v_before[2]) / dt_safe;
            }

            // Distribute equal and opposite reaction force to facet's 4 corner nodes
            for (int k = 0; k < 4; ++k) {
                int fnid = facet.node_ids[k];
                if (fnid >= 0 && fnid < static_cast<int>(nodes.size())) {
                    T N_k = best_N[k];
                    nodes[fnid].f_contact[0] -= N_k * f_react[0];
                    nodes[fnid].f_contact[1] -= N_k * f_react[1];
                    nodes[fnid].f_contact[2] -= N_k * f_react[2];
                }
            }
        }
    }
}

template <typename T>
void FEMContact3D<T>::solveMPMContact(FEMSolver3D<T>& fem_solver, MPMSolver3D& mpm_solver, T dt) {
    solveMPMFacetContact(fem_solver, mpm_solver, dt);
    solveMPMRebarContact(fem_solver, mpm_solver, dt);
}

// Explicit Instantiations
template class FEMContact3D<float>;
template class FEMContact3D<double>;

} // namespace Blast

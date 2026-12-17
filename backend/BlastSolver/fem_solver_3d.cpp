#include "fem_solver_3d.hpp"
#include "fem_contact_3d.hpp"
#include "ImmersedBoundary.hpp"
#include "materials/ConstitutiveGeomaterials.hpp"
#include <iostream>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <limits>
#include <algorithm>
#include <cstring>

namespace Blast {

// Hex8 isoparametric reference coordinates in [-1, +1]^3
static const float HEX8_XI[8][3] = {
    {-1.0f, -1.0f, -1.0f},
    { 1.0f, -1.0f, -1.0f},
    { 1.0f,  1.0f, -1.0f},
    {-1.0f,  1.0f, -1.0f},
    {-1.0f, -1.0f,  1.0f},
    { 1.0f, -1.0f,  1.0f},
    { 1.0f,  1.0f,  1.0f},
    {-1.0f,  1.0f,  1.0f}
};

// Flanagan-Belytschko Hourglass Base Gamma Vectors
static const float FB_GAMMA[4][8] = {
    { 1.0f,  1.0f, -1.0f, -1.0f, -1.0f, -1.0f,  1.0f,  1.0f}, // Gamma 1
    { 1.0f, -1.0f, -1.0f,  1.0f, -1.0f,  1.0f,  1.0f, -1.0f}, // Gamma 2
    { 1.0f, -1.0f,  1.0f, -1.0f,  1.0f, -1.0f,  1.0f, -1.0f}, // Gamma 3
    {-1.0f,  1.0f, -1.0f,  1.0f,  1.0f, -1.0f,  1.0f, -1.0f}  // Gamma 4
};

// Hex8 Element 12 Local Edges
static const int HEX8_EDGES[12][2] = {
    {0,1}, {1,2}, {2,3}, {3,0},
    {4,5}, {5,6}, {6,7}, {7,4},
    {0,4}, {1,5}, {2,6}, {3,7}
};

template <typename T>
FEMSolver3D<T>::FEMSolver3D() {
#ifdef __CUDACC__
    cudaStreamCreateWithFlags(&m_cuda_stream, cudaStreamNonBlocking);
#endif
}

template <typename T>
FEMSolver3D<T>::~FEMSolver3D() {
#ifdef __CUDACC__
    if (m_cuda_stream) {
        cudaStreamDestroy(m_cuda_stream);
        m_cuda_stream = nullptr;
    }
#endif
}

template <typename T>
void FEMSolver3D<T>::ensureGaussPointHistory() {
    bool need_gp_hist = (m_integration_scheme == FEMIntegrationScheme::FullGauss8 ||
                         m_integration_scheme == FEMIntegrationScheme::SelectiveReduced);
    if (!need_gp_hist) {
        for (const auto& elem : m_elements) {
            if (elem.is_eroded) continue;
            FEMIntegrationScheme es = resolveElementIntegrationScheme(elem, m_integration_scheme);
            if (es == FEMIntegrationScheme::FullGauss8 || es == FEMIntegrationScheme::SelectiveReduced) {
                need_gp_hist = true;
                break;
            }
        }
    }
    if (need_gp_hist) {
        if (m_gp_history.size() != m_elements.size()) {
            size_t old_size = m_gp_history.size();
            m_gp_history.resize(m_elements.size());
            for (size_t e = old_size; e < m_elements.size(); ++e) {
                for (int g = 0; g < 8; ++g) {
                    std::memset(m_gp_history[e].F_gp[g], 0, sizeof(m_gp_history[e].F_gp[g]));
                    m_gp_history[e].F_gp[g][0][0] = static_cast<T>(1.0f);
                    m_gp_history[e].F_gp[g][1][1] = static_cast<T>(1.0f);
                    m_gp_history[e].F_gp[g][2][2] = static_cast<T>(1.0f);
                    std::memset(m_gp_history[e].s_dev_gp[g], 0, sizeof(m_gp_history[e].s_dev_gp[g]));
                    m_gp_history[e].ep_bar_gp[g] = static_cast<T>(0.0f);
                    m_gp_history[e].temp_gp[g] = static_cast<T>(293.0f);
                    m_gp_history[e].damage_gp[g] = static_cast<T>(0.0f);
                    m_gp_history[e].lambda_gp[g] = static_cast<T>(0.0f);
                    m_gp_history[e].p_gp[g] = static_cast<T>(0.0f);
                    m_gp_history[e].e_int_gp[g] = static_cast<T>(0.0f);
                }
            }
        }
    } else {
        if (!m_gp_history.empty()) {
            m_gp_history.clear();
            m_gp_history.shrink_to_fit();
        }
    }
}

template <typename T>
void FEMSolver3D<T>::initializeDomain(T xmin, T xmax, T ymin, T ymax, T zmin, T zmax) {
    m_xmin = xmin; m_xmax = xmax;
    m_ymin = ymin; m_ymax = ymax;
    m_zmin = zmin; m_zmax = zmax;
}

template <typename T>
void FEMSolver3D<T>::createStructuredBoxMesh(int nx, int ny, int nz, T lx, T ly, T lz, T pos_x, T pos_y, T pos_z, const MaterialTable3D& material, const std::string& boundary_condition) {
    m_nodes.clear();
    m_elements.clear();
    m_material_tables.clear();
    addStructuredBoxMesh(nx, ny, nz, lx, ly, lz, pos_x, pos_y, pos_z, material, 0.0f, 0.0f, 0.0f, boundary_condition);
}

template <typename T>
static void rotateFEMNodesEuler(std::vector<FEMNode3D<T>>& nodes, size_t start_idx, T cx_pivot, T cy_pivot, T cz_pivot, T rot_x_deg, T rot_y_deg, T rot_z_deg) {
    if (std::abs(rot_x_deg) <= static_cast<T>(1.0e-6) &&
        std::abs(rot_y_deg) <= static_cast<T>(1.0e-6) &&
        std::abs(rot_z_deg) <= static_cast<T>(1.0e-6)) {
        return;
    }
    constexpr double DEG_TO_RAD = 3.14159265358979323846 / 180.0;
    const T cx = static_cast<T>(std::cos(static_cast<double>(rot_x_deg) * DEG_TO_RAD));
    const T sx = static_cast<T>(std::sin(static_cast<double>(rot_x_deg) * DEG_TO_RAD));
    const T cy = static_cast<T>(std::cos(static_cast<double>(rot_y_deg) * DEG_TO_RAD));
    const T sy = static_cast<T>(std::sin(static_cast<double>(rot_y_deg) * DEG_TO_RAD));
    const T cz = static_cast<T>(std::cos(static_cast<double>(rot_z_deg) * DEG_TO_RAD));
    const T sz = static_cast<T>(std::sin(static_cast<double>(rot_z_deg) * DEG_TO_RAD));

    for (size_t idx = start_idx; idx < nodes.size(); ++idx) {
        T u = nodes[idx].x[0] - cx_pivot;
        T v = nodes[idx].x[1] - cy_pivot;
        T w = nodes[idx].x[2] - cz_pivot;

        // Rotate X, then Y, then Z (consistent with PrimitiveGeometry::rotate_point_euler)
        T v1 = cx * v - sx * w;
        T w1 = sx * v + cx * w;
        T u2 = cy * u + sy * w1;
        T w2 = -sy * u + cy * w1;
        T u3 = cz * u2 - sz * v1;
        T v3 = sz * u2 + cz * v1;

        nodes[idx].x[0] = cx_pivot + u3;
        nodes[idx].x[1] = cy_pivot + v3;
        nodes[idx].x[2] = cz_pivot + w2;
        nodes[idx].x0[0] = nodes[idx].x[0];
        nodes[idx].x0[1] = nodes[idx].x[1];
        nodes[idx].x0[2] = nodes[idx].x[2];
    }
}

template <typename T>
void FEMSolver3D<T>::addStructuredBoxMesh(int nx, int ny, int nz, T lx, T ly, T lz, T pos_x, T pos_y, T pos_z, const MaterialTable3D& material, T vel_x, T vel_y, T vel_z, const std::string& boundary_condition, T rot_x, T rot_y, T rot_z) {
    int mat_id = static_cast<int>(m_material_tables.size());
    m_material_tables.push_back(material);

    nx = std::max(1, nx);
    ny = std::max(1, ny);
    nz = std::max(1, nz);

    T dx = lx / static_cast<T>(nx);
    T dy = ly / static_cast<T>(ny);
    T dz = lz / static_cast<T>(nz);

    int num_nodes_x = nx + 1;
    int num_nodes_y = ny + 1;
    int num_nodes_z = nz + 1;

    int base_node_idx = static_cast<int>(m_nodes.size());
    int base_elem_idx = static_cast<int>(m_elements.size());

    bool is_fixed_base = (boundary_condition == "Fixed Base" || boundary_condition == "Clamped" || boundary_condition == "FixedBase");
    bool is_fixed_entire = (boundary_condition == "Fixed Entire" || boundary_condition == "FixedEntire" || boundary_condition == "Encastre");

    // Create 3D Nodal Grid
    for (int k = 0; k < num_nodes_z; ++k) {
        for (int j = 0; j < num_nodes_y; ++j) {
            for (int i = 0; i < num_nodes_x; ++i) {
                FEMNode3D<T> node{};
                node.x[0] = pos_x + static_cast<T>(i) * dx;
                node.x[1] = pos_y + static_cast<T>(j) * dy;
                node.x[2] = pos_z + static_cast<T>(k) * dz;
                node.x0[0] = node.x[0]; node.x0[1] = node.x[1]; node.x0[2] = node.x[2];
                node.v[0] = vel_x; node.v[1] = vel_y; node.v[2] = vel_z;
                node.a[0] = 0.0f; node.a[1] = 0.0f; node.a[2] = 0.0f;
                node.f_ext[0] = 0.0f; node.f_ext[1] = 0.0f; node.f_ext[2] = 0.0f;
                node.f_int[0] = 0.0f; node.f_int[1] = 0.0f; node.f_int[2] = 0.0f;
                node.f_contact[0] = 0.0f; node.f_contact[1] = 0.0f; node.f_contact[2] = 0.0f;
                node.m = 0.0f;
                if (is_fixed_entire || (is_fixed_base && k == 0)) {
                    node.is_fixed[0] = true;
                    node.is_fixed[1] = true;
                    node.is_fixed[2] = true;
                }
                m_nodes.push_back(node);
            }
        }
    }

    rotateFEMNodesEuler(m_nodes, static_cast<size_t>(base_node_idx),
        pos_x + static_cast<T>(0.5) * lx,
        pos_y + static_cast<T>(0.5) * ly,
        pos_z + static_cast<T>(0.5) * lz,
        rot_x, rot_y, rot_z);

    int part_id = m_next_part_id++;

    // Create Hex8 Elements
    for (int k = 0; k < nz; ++k) {
        for (int j = 0; j < ny; ++j) {
            for (int i = 0; i < nx; ++i) {
                FEMElement3D<T> elem{};
                elem.node_ids[0] = base_node_idx + (k * num_nodes_y + j) * num_nodes_x + i;
                elem.node_ids[1] = base_node_idx + (k * num_nodes_y + j) * num_nodes_x + (i + 1);
                elem.node_ids[2] = base_node_idx + (k * num_nodes_y + (j + 1)) * num_nodes_x + (i + 1);
                elem.node_ids[3] = base_node_idx + (k * num_nodes_y + (j + 1)) * num_nodes_x + i;
                elem.node_ids[4] = base_node_idx + ((k + 1) * num_nodes_y + j) * num_nodes_x + i;
                elem.node_ids[5] = base_node_idx + ((k + 1) * num_nodes_y + j) * num_nodes_x + (i + 1);
                elem.node_ids[6] = base_node_idx + ((k + 1) * num_nodes_y + (j + 1)) * num_nodes_x + (i + 1);
                elem.node_ids[7] = base_node_idx + ((k + 1) * num_nodes_y + (j + 1)) * num_nodes_x + i;

                elem.mat_id = mat_id;
                elem.part_id = part_id;

                std::memset(elem.F, 0, sizeof(elem.F));
                elem.F[0][0] = 1.0f; elem.F[1][1] = 1.0f; elem.F[2][2] = 1.0f;
                std::memset(elem.sigma, 0, sizeof(elem.sigma));
                std::memset(elem.s_dev, 0, sizeof(elem.s_dev));

                T x_nodes[8][3];
                for (int n = 0; n < 8; ++n) {
                    int nid = elem.node_ids[n];
                    x_nodes[n][0] = m_nodes[nid].x[0];
                    x_nodes[n][1] = m_nodes[nid].x[1];
                    x_nodes[n][2] = m_nodes[nid].x[2];
                }

                T B[6][24], detJ;
                computeHex8BMatrix(x_nodes, B, detJ);
                elem.V0 = std::abs(detJ) * static_cast<T>(8.0f);
                elem.V = elem.V0;

                m_elements.push_back(elem);
            }
        }
    }

    m_surface_facets_dirty = true;
    computeLumpedMasses();
    extractBoundaryFacets();

    // Evaluate Time-Zero Baseline Timesteps (dt0)
    for (size_t e = base_elem_idx; e < m_elements.size(); ++e) {
        auto& elem = m_elements[e];
        T x_n[8][3];
        for (int n = 0; n < 8; ++n) {
            int nid = elem.node_ids[n];
            x_n[n][0] = m_nodes[nid].x[0];
            x_n[n][1] = m_nodes[nid].x[1];
            x_n[n][2] = m_nodes[nid].x[2];
        }
        T L_e = computeHex8CharacteristicLength(x_n, elem.V0);
        const auto& mat_tb = m_material_tables[elem.mat_id];
        T cd = computeDilatationalWaveSpeed<T>(mat_tb);
        elem.dt0 = L_e / cd;
    }
    ensureGaussPointHistory();
}

template <typename T>
void FEMSolver3D<T>::createStructuredCylinderMesh(int nr, int nz, T radius, T height, T pos_x, T pos_y, T pos_z, const MaterialTable3D& material, T inner_radius, const std::string& boundary_condition) {
    m_nodes.clear();
    m_elements.clear();
    m_material_tables.clear();
    addStructuredCylinderMesh(nr, nz, radius, height, pos_x, pos_y, pos_z, material, static_cast<T>(0.0f), static_cast<T>(0.0f), static_cast<T>(0.0f), inner_radius, boundary_condition);
}

template <typename T>
void FEMSolver3D<T>::addStructuredCylinderMesh(int nr, int nz, T radius, T height, T pos_x, T pos_y, T pos_z, const MaterialTable3D& material, T vel_x, T vel_y, T vel_z, T inner_radius, const std::string& boundary_condition, T rot_x, T rot_y, T rot_z) {
    int mat_id = static_cast<int>(m_material_tables.size());
    m_material_tables.push_back(material);

    int base_node_idx = static_cast<int>(m_nodes.size());
    int base_elem_idx = static_cast<int>(m_elements.size());
    int part_id = m_next_part_id++;

    bool is_fixed_base = (boundary_condition == "Fixed Base");
    bool is_fixed_entire = (boundary_condition == "Fixed Entire");

    int Nc = std::max(1, nr);
    int Nring = std::max(1, nr);
    int Nz = std::max(1, nz);

    bool is_hollow = (inner_radius > static_cast<T>(1.0e-6f) && inner_radius < radius);

    if (!is_hollow) {
        // High-Quality 5-Block Cubed-Circle / O-Grid Topology for Solid Cylinder
        // Core scale factor s_core chosen to equalize radial and circumferential edge lengths
        constexpr double M_PI_VAL = 3.14159265358979323846;
        T s_core = radius * (static_cast<T>(Nc) / (static_cast<T>(Nc) + static_cast<T>(2 * Nring)));

        struct Node2D { T x, y; };
        std::vector<Node2D> nodes2D;

        // 1. Core nodes: (Nc+1) x (Nc+1) flat Cartesian square grid from -s_core to +s_core
        std::vector<std::vector<int>> core_map(Nc + 1, std::vector<int>(Nc + 1, -1));
        for (int j = 0; j <= Nc; ++j) {
            T v = static_cast<T>(j) / static_cast<T>(Nc);
            T y_c = (static_cast<T>(2.0f) * v - static_cast<T>(1.0f)) * s_core;
            for (int i = 0; i <= Nc; ++i) {
                T u = static_cast<T>(i) / static_cast<T>(Nc);
                T x_c = (static_cast<T>(2.0f) * u - static_cast<T>(1.0f)) * s_core;

                core_map[i][j] = static_cast<int>(nodes2D.size());
                nodes2D.push_back({x_c, y_c});
            }
        }

        // Equal-Arc Outer Circle Parametrization
        auto getTopCirclePt = [&](T u) -> Node2D {
            double th = M_PI_VAL * 0.75 - static_cast<double>(u) * M_PI_VAL * 0.5;
            return { radius * static_cast<T>(std::cos(th)), radius * static_cast<T>(std::sin(th)) };
        };
        auto getBottomCirclePt = [&](T u) -> Node2D {
            double th = M_PI_VAL * 1.25 + static_cast<double>(u) * M_PI_VAL * 0.5;
            return { radius * static_cast<T>(std::cos(th)), radius * static_cast<T>(std::sin(th)) };
        };
        auto getRightCirclePt = [&](T u) -> Node2D {
            double th = M_PI_VAL * 1.75 + static_cast<double>(u) * M_PI_VAL * 0.5;
            return { radius * static_cast<T>(std::cos(th)), radius * static_cast<T>(std::sin(th)) };
        };
        auto getLeftCirclePt = [&](T u) -> Node2D {
            double th = M_PI_VAL * 1.25 - static_cast<double>(u) * M_PI_VAL * 0.5;
            return { radius * static_cast<T>(std::cos(th)), radius * static_cast<T>(std::sin(th)) };
        };

        // 2. Ring Quadrants (Nring layers from core boundary to outer radius R)
        // Top Ring
        std::vector<std::vector<int>> top_ring(Nc + 1, std::vector<int>(Nring + 1, -1));
        for (int i = 0; i <= Nc; ++i) top_ring[i][0] = core_map[i][Nc];
        for (int kr = 1; kr <= Nring; ++kr) {
            T t = static_cast<T>(kr) / static_cast<T>(Nring);
            for (int i = 0; i <= Nc; ++i) {
                T u = static_cast<T>(i) / static_cast<T>(Nc);
                T P_core_x = nodes2D[core_map[i][Nc]].x;
                T P_core_y = nodes2D[core_map[i][Nc]].y;
                Node2D P_circle = getTopCirclePt(u);
                T x = (static_cast<T>(1.0f) - t) * P_core_x + t * P_circle.x;
                T y = (static_cast<T>(1.0f) - t) * P_core_y + t * P_circle.y;
                top_ring[i][kr] = static_cast<int>(nodes2D.size());
                nodes2D.push_back({x, y});
            }
        }

        // Bottom Ring
        std::vector<std::vector<int>> bottom_ring(Nc + 1, std::vector<int>(Nring + 1, -1));
        for (int i = 0; i <= Nc; ++i) bottom_ring[i][0] = core_map[i][0];
        for (int kr = 1; kr <= Nring; ++kr) {
            T t = static_cast<T>(kr) / static_cast<T>(Nring);
            for (int i = 0; i <= Nc; ++i) {
                T u = static_cast<T>(i) / static_cast<T>(Nc);
                T P_core_x = nodes2D[core_map[i][0]].x;
                T P_core_y = nodes2D[core_map[i][0]].y;
                Node2D P_circle = getBottomCirclePt(u);
                T x = (static_cast<T>(1.0f) - t) * P_core_x + t * P_circle.x;
                T y = (static_cast<T>(1.0f) - t) * P_core_y + t * P_circle.y;
                bottom_ring[i][kr] = static_cast<int>(nodes2D.size());
                nodes2D.push_back({x, y});
            }
        }

        // Right Ring
        std::vector<std::vector<int>> right_ring(Nc + 1, std::vector<int>(Nring + 1, -1));
        for (int j = 0; j <= Nc; ++j) right_ring[j][0] = core_map[Nc][j];
        for (int kr = 1; kr <= Nring; ++kr) {
            right_ring[0][kr] = bottom_ring[Nc][kr];
            right_ring[Nc][kr] = top_ring[Nc][kr];
            T t = static_cast<T>(kr) / static_cast<T>(Nring);
            for (int j = 1; j < Nc; ++j) {
                T u = static_cast<T>(j) / static_cast<T>(Nc);
                T P_core_x = nodes2D[core_map[Nc][j]].x;
                T P_core_y = nodes2D[core_map[Nc][j]].y;
                Node2D P_circle = getRightCirclePt(u);
                T x = (static_cast<T>(1.0f) - t) * P_core_x + t * P_circle.x;
                T y = (static_cast<T>(1.0f) - t) * P_core_y + t * P_circle.y;
                right_ring[j][kr] = static_cast<int>(nodes2D.size());
                nodes2D.push_back({x, y});
            }
        }

        // Left Ring
        std::vector<std::vector<int>> left_ring(Nc + 1, std::vector<int>(Nring + 1, -1));
        for (int j = 0; j <= Nc; ++j) left_ring[j][0] = core_map[0][j];
        for (int kr = 1; kr <= Nring; ++kr) {
            left_ring[0][kr] = bottom_ring[0][kr];
            left_ring[Nc][kr] = top_ring[0][kr];
            T t = static_cast<T>(kr) / static_cast<T>(Nring);
            for (int j = 1; j < Nc; ++j) {
                T u = static_cast<T>(j) / static_cast<T>(Nc);
                T P_core_x = nodes2D[core_map[0][j]].x;
                T P_core_y = nodes2D[core_map[0][j]].y;
                Node2D P_circle = getLeftCirclePt(u);
                T x = (static_cast<T>(1.0f) - t) * P_core_x + t * P_circle.x;
                T y = (static_cast<T>(1.0f) - t) * P_core_y + t * P_circle.y;
                left_ring[j][kr] = static_cast<int>(nodes2D.size());
                nodes2D.push_back({x, y});
            }
        }

        // 3. Assemble 2D Quads topology to build adjacency graph for Laplacian smoothing
        struct Quad2D { int n0, n1, n2, n3; };
        std::vector<Quad2D> quads;

        for (int j = 0; j < Nc; ++j) {
            for (int i = 0; i < Nc; ++i) {
                quads.push_back({core_map[i][j], core_map[i+1][j], core_map[i+1][j+1], core_map[i][j+1]});
            }
        }
        for (int kr = 0; kr < Nring; ++kr) {
            for (int i = 0; i < Nc; ++i) {
                quads.push_back({top_ring[i][kr], top_ring[i+1][kr], top_ring[i+1][kr+1], top_ring[i][kr+1]});
            }
        }
        for (int kr = 0; kr < Nring; ++kr) {
            for (int i = 0; i < Nc; ++i) {
                quads.push_back({bottom_ring[i][kr+1], bottom_ring[i+1][kr+1], bottom_ring[i+1][kr], bottom_ring[i][kr]});
            }
        }
        for (int kr = 0; kr < Nring; ++kr) {
            for (int j = 0; j < Nc; ++j) {
                quads.push_back({right_ring[j][kr], right_ring[j][kr+1], right_ring[j+1][kr+1], right_ring[j+1][kr]});
            }
        }
        for (int kr = 0; kr < Nring; ++kr) {
            for (int j = 0; j < Nc; ++j) {
                quads.push_back({left_ring[j][kr+1], left_ring[j][kr], left_ring[j+1][kr], left_ring[j+1][kr+1]});
            }
        }


        int num_2d_nodes = static_cast<int>(nodes2D.size());

        // Create 3D Nodes by extruding 2D nodes over Nz layers
        T dz = height / static_cast<T>(Nz);
        for (int k = 0; k <= Nz; ++k) {
            T z_val = pos_z + static_cast<T>(k) * dz;
            for (int n2d = 0; n2d < num_2d_nodes; ++n2d) {
                FEMNode3D<T> node{};
                node.x[0] = pos_x + nodes2D[n2d].x;
                node.x[1] = pos_y + nodes2D[n2d].y;
                node.x[2] = z_val;
                node.x0[0] = node.x[0]; node.x0[1] = node.x[1]; node.x0[2] = node.x[2];
                node.v[0] = vel_x; node.v[1] = vel_y; node.v[2] = vel_z;
                node.a[0] = 0.0f; node.a[1] = 0.0f; node.a[2] = 0.0f;
                node.f_ext[0] = 0.0f; node.f_ext[1] = 0.0f; node.f_ext[2] = 0.0f;
                node.f_int[0] = 0.0f; node.f_int[1] = 0.0f; node.f_int[2] = 0.0f;
                node.f_contact[0] = 0.0f; node.f_contact[1] = 0.0f; node.f_contact[2] = 0.0f;
                node.m = 0.0f;
                if (is_fixed_entire || (is_fixed_base && k == 0)) {
                    node.is_fixed[0] = true;
                    node.is_fixed[1] = true;
                    node.is_fixed[2] = true;
                }
                m_nodes.push_back(node);
            }
        }

        auto getNode3D = [&](int n2d, int k) {
            return base_node_idx + k * num_2d_nodes + n2d;
        };

        // Create Hex8 Elements across all Z layers
        for (int k = 0; k < Nz; ++k) {
            for (const auto& q : quads) {
                FEMElement3D<T> elem{};
                elem.node_ids[0] = getNode3D(q.n0, k);
                elem.node_ids[1] = getNode3D(q.n1, k);
                elem.node_ids[2] = getNode3D(q.n2, k);
                elem.node_ids[3] = getNode3D(q.n3, k);
                elem.node_ids[4] = getNode3D(q.n0, k + 1);
                elem.node_ids[5] = getNode3D(q.n1, k + 1);
                elem.node_ids[6] = getNode3D(q.n2, k + 1);
                elem.node_ids[7] = getNode3D(q.n3, k + 1);

                elem.mat_id = mat_id;
                elem.part_id = part_id;

                std::memset(elem.F, 0, sizeof(elem.F));
                elem.F[0][0] = 1.0f; elem.F[1][1] = 1.0f; elem.F[2][2] = 1.0f;
                std::memset(elem.sigma, 0, sizeof(elem.sigma));
                std::memset(elem.s_dev, 0, sizeof(elem.s_dev));

                T x_nodes[8][3];
                for (int n = 0; n < 8; ++n) {
                    int nid = elem.node_ids[n];
                    x_nodes[n][0] = m_nodes[nid].x[0];
                    x_nodes[n][1] = m_nodes[nid].x[1];
                    x_nodes[n][2] = m_nodes[nid].x[2];
                }

                T B[6][24], detJ;
                computeHex8BMatrix(x_nodes, B, detJ);
                if (detJ <= static_cast<T>(0.0f)) {
                    std::cout << "[ERROR] Cylinder Element " << elem.node_ids[0] << " has non-positive Jacobian detJ = " << detJ << std::endl;
                }
                elem.V0 = std::abs(detJ) * static_cast<T>(8.0f);
                elem.V = elem.V0;

                m_elements.push_back(elem);
            }
        }
    } else {
        // Hollow Cylinder / Tube
        constexpr double M_PI_VAL = 3.14159265358979323846;
        int Ntheta = 4 * std::max(1, nr);
        int Nring = std::max(1, nr);
        int Nz = std::max(1, nz);

        int num_2d_nodes = Ntheta * (Nring + 1);
        T dtheta = static_cast<T>(2.0 * M_PI_VAL) / static_cast<T>(Ntheta);
        T dr = (radius - inner_radius) / static_cast<T>(Nring);
        T dz = height / static_cast<T>(Nz);

        std::vector<std::pair<T, T>> nodes2D(num_2d_nodes);
        for (int kr = 0; kr <= Nring; ++kr) {
            T r_val = inner_radius + static_cast<T>(kr) * dr;
            for (int th = 0; th < Ntheta; ++th) {
                T theta = static_cast<T>(th) * dtheta;
                T x = r_val * std::cos(theta);
                T y = r_val * std::sin(theta);
                nodes2D[kr * Ntheta + th] = {x, y};
            }
        }

        // Extrude 3D nodes
        for (int k = 0; k <= Nz; ++k) {
            T z_val = pos_z + static_cast<T>(k) * dz;
            for (int n2d = 0; n2d < num_2d_nodes; ++n2d) {
                FEMNode3D<T> node{};
                node.x[0] = pos_x + nodes2D[n2d].first;
                node.x[1] = pos_y + nodes2D[n2d].second;
                node.x[2] = z_val;
                node.x0[0] = node.x[0]; node.x0[1] = node.x[1]; node.x0[2] = node.x[2];
                node.v[0] = vel_x; node.v[1] = vel_y; node.v[2] = vel_z;
                node.a[0] = 0.0f; node.a[1] = 0.0f; node.a[2] = 0.0f;
                node.f_ext[0] = 0.0f; node.f_ext[1] = 0.0f; node.f_ext[2] = 0.0f;
                node.f_int[0] = 0.0f; node.f_int[1] = 0.0f; node.f_int[2] = 0.0f;
                node.f_contact[0] = 0.0f; node.f_contact[1] = 0.0f; node.f_contact[2] = 0.0f;
                node.m = 0.0f;
                if (is_fixed_entire || (is_fixed_base && k == 0)) {
                    node.is_fixed[0] = true;
                    node.is_fixed[1] = true;
                    node.is_fixed[2] = true;
                }
                m_nodes.push_back(node);
            }
        }

        auto getNode3D = [&](int th, int kr, int k) {
            return base_node_idx + k * num_2d_nodes + kr * Ntheta + (th % Ntheta);
        };

        // Hex8 Elements
        for (int k = 0; k < Nz; ++k) {
            for (int kr = 0; kr < Nring; ++kr) {
                for (int th = 0; th < Ntheta; ++th) {
                    FEMElement3D<T> elem{};
                    elem.node_ids[0] = getNode3D(th, kr, k);
                    elem.node_ids[1] = getNode3D(th, kr + 1, k);
                    elem.node_ids[2] = getNode3D(th + 1, kr + 1, k);
                    elem.node_ids[3] = getNode3D(th + 1, kr, k);
                    elem.node_ids[4] = getNode3D(th, kr, k + 1);
                    elem.node_ids[5] = getNode3D(th, kr + 1, k + 1);
                    elem.node_ids[6] = getNode3D(th + 1, kr + 1, k + 1);
                    elem.node_ids[7] = getNode3D(th + 1, kr, k + 1);

                    elem.mat_id = mat_id;
                    elem.part_id = part_id;

                    std::memset(elem.F, 0, sizeof(elem.F));
                    elem.F[0][0] = 1.0f; elem.F[1][1] = 1.0f; elem.F[2][2] = 1.0f;
                    std::memset(elem.sigma, 0, sizeof(elem.sigma));
                    std::memset(elem.s_dev, 0, sizeof(elem.s_dev));

                    T x_nodes[8][3];
                    for (int n = 0; n < 8; ++n) {
                        int nid = elem.node_ids[n];
                        x_nodes[n][0] = m_nodes[nid].x[0];
                        x_nodes[n][1] = m_nodes[nid].x[1];
                        x_nodes[n][2] = m_nodes[nid].x[2];
                    }

                    T B[6][24], detJ;
                    computeHex8BMatrix(x_nodes, B, detJ);
                    elem.V0 = std::abs(detJ) * static_cast<T>(8.0f);
                    elem.V = elem.V0;

                    m_elements.push_back(elem);
                }
            }
        }
    }

    rotateFEMNodesEuler(m_nodes, static_cast<size_t>(base_node_idx),
        pos_x, pos_y, pos_z + static_cast<T>(0.5) * height,
        rot_x, rot_y, rot_z);

    m_surface_facets_dirty = true;
    computeLumpedMasses();
    extractBoundaryFacets();

    // Evaluate Time-Zero Baseline Timesteps (dt0)
    for (size_t e = base_elem_idx; e < m_elements.size(); ++e) {
        auto& elem = m_elements[e];
        T x_n[8][3];
        for (int n = 0; n < 8; ++n) {
            int nid = elem.node_ids[n];
            x_n[n][0] = m_nodes[nid].x[0];
            x_n[n][1] = m_nodes[nid].x[1];
            x_n[n][2] = m_nodes[nid].x[2];
        }
        T L_e = computeHex8CharacteristicLength(x_n, elem.V0);
        const auto& mat_tb = m_material_tables[elem.mat_id];
        T cd = computeDilatationalWaveSpeed<T>(mat_tb);
        elem.dt0 = L_e / cd;
    }
    ensureGaussPointHistory();
}

template <typename T>
void FEMSolver3D<T>::createStructuredTetBoxMesh(int nx, int ny, int nz, T lx, T ly, T lz, T pos_x, T pos_y, T pos_z, const MaterialTable3D& material, const std::string& boundary_condition) {
    m_nodes.clear();
    m_elements.clear();
    m_material_tables.clear();
    addStructuredTetBoxMesh(nx, ny, nz, lx, ly, lz, pos_x, pos_y, pos_z, material, static_cast<T>(0.0f), static_cast<T>(0.0f), static_cast<T>(0.0f), boundary_condition);
}

template <typename T>
void FEMSolver3D<T>::addStructuredTetBoxMesh(int nx, int ny, int nz, T lx, T ly, T lz, T pos_x, T pos_y, T pos_z, const MaterialTable3D& material, T vel_x, T vel_y, T vel_z, const std::string& boundary_condition, T rot_x, T rot_y, T rot_z) {
    size_t base_elem_idx = m_elements.size();
    addStructuredBoxMesh(nx, ny, nz, lx, ly, lz, pos_x, pos_y, pos_z, material, vel_x, vel_y, vel_z, boundary_condition, rot_x, rot_y, rot_z);

    static const int FREUDENTHAL_TETS[6][4] = {
        {0, 1, 2, 6},
        {0, 1, 6, 5},
        {0, 2, 3, 6},
        {0, 3, 7, 6},
        {0, 4, 5, 6},
        {0, 7, 4, 6}
    };

    std::vector<FEMElement3D<T>> hex_elems(m_elements.begin() + base_elem_idx, m_elements.end());
    m_elements.resize(base_elem_idx);
    m_elements.reserve(base_elem_idx + hex_elems.size() * 6);

    for (const auto& hex : hex_elems) {
        const auto& mat_tb = m_material_tables[hex.mat_id];
        T cd = computeDilatationalWaveSpeed<T>(mat_tb);
        for (int t = 0; t < 6; ++t) {
            FEMElement3D<T> tet = hex;
            int n0 = hex.node_ids[FREUDENTHAL_TETS[t][0]];
            int n1 = hex.node_ids[FREUDENTHAL_TETS[t][1]];
            int n2 = hex.node_ids[FREUDENTHAL_TETS[t][2]];
            int n3 = hex.node_ids[FREUDENTHAL_TETS[t][3]];
            T x_tet[4][3] = {
                {m_nodes[n0].x[0], m_nodes[n0].x[1], m_nodes[n0].x[2]},
                {m_nodes[n1].x[0], m_nodes[n1].x[1], m_nodes[n1].x[2]},
                {m_nodes[n2].x[0], m_nodes[n2].x[1], m_nodes[n2].x[2]},
                {m_nodes[n3].x[0], m_nodes[n3].x[1], m_nodes[n3].x[2]}
            };
            T v_signed = computeTet4SignedVolume(x_tet);
            if (v_signed < static_cast<T>(0.0f)) {
                std::swap(n2, n3);
                std::swap(x_tet[2][0], x_tet[3][0]);
                std::swap(x_tet[2][1], x_tet[3][1]);
                std::swap(x_tet[2][2], x_tet[3][2]);
                v_signed = -v_signed;
            }
            tet.node_ids[0] = n0;
            tet.node_ids[1] = n1;
            tet.node_ids[2] = n2;
            tet.node_ids[3] = n3;
            tet.node_ids[4] = n3;
            tet.node_ids[5] = n3;
            tet.node_ids[6] = n3;
            tet.node_ids[7] = n3;
            tet.V0 = std::max(v_signed, static_cast<T>(1.0e-18f));
            tet.V = tet.V0;
            T L_e = computeTet4CharacteristicLength(x_tet, tet.V0);
            tet.dt0 = L_e / cd;
            m_elements.push_back(tet);
        }
    }

    m_surface_facets_dirty = true;
    computeLumpedMasses();
    extractBoundaryFacets();
    ensureGaussPointHistory();
}

template <typename T>
void FEMSolver3D<T>::addStructuredTetCylinderMesh(int nr, int nz, T radius, T height, T pos_x, T pos_y, T pos_z, const MaterialTable3D& material, T vel_x, T vel_y, T vel_z, T inner_radius, const std::string& boundary_condition, T rot_x, T rot_y, T rot_z) {
    size_t base_elem_idx = m_elements.size();
    addStructuredCylinderMesh(nr, nz, radius, height, pos_x, pos_y, pos_z, material, vel_x, vel_y, vel_z, inner_radius, boundary_condition, rot_x, rot_y, rot_z);

    static const int FREUDENTHAL_TETS[6][4] = {
        {0, 1, 2, 6},
        {0, 1, 6, 5},
        {0, 2, 3, 6},
        {0, 3, 7, 6},
        {0, 4, 5, 6},
        {0, 7, 4, 6}
    };

    std::vector<FEMElement3D<T>> hex_elems(m_elements.begin() + base_elem_idx, m_elements.end());
    m_elements.resize(base_elem_idx);
    m_elements.reserve(base_elem_idx + hex_elems.size() * 6);

    for (const auto& hex : hex_elems) {
        const auto& mat_tb = m_material_tables[hex.mat_id];
        T cd = computeDilatationalWaveSpeed<T>(mat_tb);
        for (int t = 0; t < 6; ++t) {
            FEMElement3D<T> tet = hex;
            int n0 = hex.node_ids[FREUDENTHAL_TETS[t][0]];
            int n1 = hex.node_ids[FREUDENTHAL_TETS[t][1]];
            int n2 = hex.node_ids[FREUDENTHAL_TETS[t][2]];
            int n3 = hex.node_ids[FREUDENTHAL_TETS[t][3]];
            T x_tet[4][3] = {
                {m_nodes[n0].x[0], m_nodes[n0].x[1], m_nodes[n0].x[2]},
                {m_nodes[n1].x[0], m_nodes[n1].x[1], m_nodes[n1].x[2]},
                {m_nodes[n2].x[0], m_nodes[n2].x[1], m_nodes[n2].x[2]},
                {m_nodes[n3].x[0], m_nodes[n3].x[1], m_nodes[n3].x[2]}
            };
            T v_signed = computeTet4SignedVolume(x_tet);
            if (v_signed < static_cast<T>(0.0f)) {
                std::swap(n2, n3);
                std::swap(x_tet[2][0], x_tet[3][0]);
                std::swap(x_tet[2][1], x_tet[3][1]);
                std::swap(x_tet[2][2], x_tet[3][2]);
                v_signed = -v_signed;
            }
            tet.node_ids[0] = n0;
            tet.node_ids[1] = n1;
            tet.node_ids[2] = n2;
            tet.node_ids[3] = n3;
            tet.node_ids[4] = n3;
            tet.node_ids[5] = n3;
            tet.node_ids[6] = n3;
            tet.node_ids[7] = n3;
            tet.V0 = std::max(v_signed, static_cast<T>(1.0e-18f));
            tet.V = tet.V0;
            T L_e = computeTet4CharacteristicLength(x_tet, tet.V0);
            tet.dt0 = L_e / cd;
            m_elements.push_back(tet);
        }
    }

    m_surface_facets_dirty = true;
    computeLumpedMasses();
    extractBoundaryFacets();
    ensureGaussPointHistory();
}

static inline uint64_t packSharedVoxelKey(int shared_grid_id, int64_t gi, int64_t gj, int64_t gk) {
    // Pack signed lattice coordinates + shared_grid_id into a 64-bit collision-free key
    // Supports ±262,143 cells per axis per shared_grid_id (19 bits/axis + 7 bits grid id)
    uint64_t ux = static_cast<uint64_t>(gi + 262144LL) & 0x7FFFFULL;
    uint64_t uy = static_cast<uint64_t>(gj + 262144LL) & 0x7FFFFULL;
    uint64_t uz = static_cast<uint64_t>(gk + 262144LL) & 0x7FFFFULL;
    uint64_t ug = static_cast<uint64_t>(shared_grid_id & 0x7F);
    return (ug << 57) | (uz << 38) | (uy << 19) | ux;
}

template <typename T>
void FEMSolver3D<T>::addSTLMesh(
    const std::string& stl_filepath, int nx, int ny, int nz,
    T pos_x, T pos_y, T pos_z, T scale_x, T scale_y, T scale_z,
    T rot_x, T rot_y, T rot_z, const std::string& origin_mode,
    const MaterialTable3D& material, T vel_x, T vel_y, T vel_z,
    bool use_tet4, const std::string& boundary_condition,
    T voxel_size, T voxel_origin_x, T voxel_origin_y, T voxel_origin_z,
    int shared_grid_id
) {
    if (stl_filepath.empty()) return;
    std::vector<Triangle> raw_triangles;
    try {
        raw_triangles = read_stl(stl_filepath);
    } catch (const std::exception& e) {
        std::cerr << "[ERROR] FEMSolver3D::addSTLMesh failed to load STL (" << stl_filepath << "): " << e.what() << std::endl;
        return;
    }
    if (raw_triangles.empty()) return;

    float sx = (scale_x > static_cast<T>(0.0f)) ? static_cast<float>(scale_x) : 1.0f;
    float sy = (scale_y > static_cast<T>(0.0f)) ? static_cast<float>(scale_y) : 1.0f;
    float sz = (scale_z > static_cast<T>(0.0f)) ? static_cast<float>(scale_z) : 1.0f;

    std::vector<Triangle> triangles = transform_triangles(
        raw_triangles, sx, sy, sz,
        static_cast<float>(pos_x), static_cast<float>(pos_y), static_cast<float>(pos_z),
        static_cast<float>(rot_x), static_cast<float>(rot_y), static_cast<float>(rot_z),
        origin_mode
    );

    float min_x = 1.0e30f, max_x = -1.0e30f;
    float min_y = 1.0e30f, max_y = -1.0e30f;
    float min_z = 1.0e30f, max_z = -1.0e30f;
    for (const auto& tri : triangles) {
        min_x = std::min({min_x, tri.v0.x, tri.v1.x, tri.v2.x});
        max_x = std::max({max_x, tri.v0.x, tri.v1.x, tri.v2.x});
        min_y = std::min({min_y, tri.v0.y, tri.v1.y, tri.v2.y});
        max_y = std::max({max_y, tri.v0.y, tri.v1.y, tri.v2.y});
        min_z = std::min({min_z, tri.v0.z, tri.v1.z, tri.v2.z});
        max_z = std::max({max_z, tri.v0.z, tri.v1.z, tri.v2.z});
    }
    if (min_x >= max_x || min_y >= max_y || min_z >= max_z) return;

    const bool use_shared_lattice = (voxel_size > static_cast<T>(1.0e-9f));
    int64_t g_i0 = 0, g_j0 = 0, g_k0 = 0;
    float dx = 0.0f, dy = 0.0f, dz = 0.0f;

    if (use_shared_lattice) {
        const float h = static_cast<float>(voxel_size);
        const float ox = static_cast<float>(voxel_origin_x);
        const float oy = static_cast<float>(voxel_origin_y);
        const float oz = static_cast<float>(voxel_origin_z);
        g_i0 = static_cast<int64_t>(std::floor((min_x - ox) / h));
        g_j0 = static_cast<int64_t>(std::floor((min_y - oy) / h));
        g_k0 = static_cast<int64_t>(std::floor((min_z - oz) / h));
        int64_t g_i1 = static_cast<int64_t>(std::ceil((max_x - ox) / h));
        int64_t g_j1 = static_cast<int64_t>(std::ceil((max_y - oy) / h));
        int64_t g_k1 = static_cast<int64_t>(std::ceil((max_z - oz) / h));
        nx = std::clamp(static_cast<int>(g_i1 - g_i0), 1, 2048);
        ny = std::clamp(static_cast<int>(g_j1 - g_j0), 1, 2048);
        nz = std::clamp(static_cast<int>(g_k1 - g_k0), 1, 2048);
        min_x = ox + static_cast<float>(g_i0) * h;
        min_y = oy + static_cast<float>(g_j0) * h;
        min_z = oz + static_cast<float>(g_k0) * h;
        max_x = min_x + static_cast<float>(nx) * h;
        max_y = min_y + static_cast<float>(ny) * h;
        max_z = min_z + static_cast<float>(nz) * h;
        dx = dy = dz = h;
    } else {
        nx = std::clamp(nx, 2, 512);
        ny = std::clamp(ny, 2, 512);
        nz = std::clamp(nz, 2, 512);
        dx = (max_x - min_x) / static_cast<float>(nx);
        dy = (max_y - min_y) / static_cast<float>(ny);
        dz = (max_z - min_z) / static_cast<float>(nz);
    }

    // Build 2D Y-Z acceleration bins for ray-casting
    int ny_bins = std::clamp(ny, 1, 256);
    int nz_bins = std::clamp(nz, 1, 256);
    const float bin_dy = (max_y - min_y) / static_cast<float>(ny_bins);
    const float bin_dz = (max_z - min_z) / static_cast<float>(nz_bins);
    std::vector<std::vector<int>> yz_bins(static_cast<size_t>(ny_bins) * nz_bins);
    for (int idx = 0; idx < static_cast<int>(triangles.size()); ++idx) {
        const auto& tri = triangles[idx];
        float t_min_y = std::min({tri.v0.y, tri.v1.y, tri.v2.y});
        float t_max_y = std::max({tri.v0.y, tri.v1.y, tri.v2.y});
        float t_min_z = std::min({tri.v0.z, tri.v1.z, tri.v2.z});
        float t_max_z = std::max({tri.v0.z, tri.v1.z, tri.v2.z});
        int by0 = std::clamp(static_cast<int>(std::floor((t_min_y - min_y) / std::max(bin_dy, 1.0e-9f))), 0, ny_bins - 1);
        int by1 = std::clamp(static_cast<int>(std::floor((t_max_y - min_y) / std::max(bin_dy, 1.0e-9f))), 0, ny_bins - 1);
        int bz0 = std::clamp(static_cast<int>(std::floor((t_min_z - min_z) / std::max(bin_dz, 1.0e-9f))), 0, nz_bins - 1);
        int bz1 = std::clamp(static_cast<int>(std::floor((t_max_z - min_z) / std::max(bin_dz, 1.0e-9f))), 0, nz_bins - 1);
        for (int bz = bz0; bz <= bz1; ++bz) {
            for (int by = by0; by <= by1; ++by) {
                yz_bins[by + bz * ny_bins].push_back(idx);
            }
        }
    }

    std::vector<uint8_t> voxel_inside(static_cast<size_t>(nx) * ny * nz, 0);

    // Parallelized ray-cast interior classification (OpenMP)
    #pragma omp parallel for schedule(dynamic)
    for (int k = 0; k < nz; ++k) {
        float z = min_z + (k + 0.5f) * dz;
        int bz = std::clamp(static_cast<int>(std::floor((z - min_z) / std::max(bin_dz, 1.0e-9f))), 0, nz_bins - 1);
        std::vector<int> candidates;
        std::vector<float> intersects;
        std::vector<float> alt;
        std::vector<float> clustered;
        for (int j = 0; j < ny; ++j) {
            float y = min_y + (j + 0.5f) * dy;
            int by = std::clamp(static_cast<int>(std::floor((y - min_y) / std::max(bin_dy, 1.0e-9f))), 0, ny_bins - 1);
            candidates.clear();
            for (int cbz = std::max(0, bz - 1); cbz <= std::min(nz_bins - 1, bz + 1); ++cbz) {
                for (int cby = std::max(0, by - 1); cby <= std::min(ny_bins - 1, by + 1); ++cby) {
                    const auto& b_tris = yz_bins[cby + cbz * ny_bins];
                    candidates.insert(candidates.end(), b_tris.begin(), b_tris.end());
                }
            }
            if (candidates.empty()) continue;
            std::sort(candidates.begin(), candidates.end());
            candidates.erase(std::unique(candidates.begin(), candidates.end()), candidates.end());

            auto traceRay = [&](float y_pos, float z_pos, std::vector<float>& out_hits) {
                struct RayHit { float x; int dir; };
                std::vector<RayHit> raw_hits;
                out_hits.clear();
                Point3D O = { min_x - 2.0f * dx, y_pos, z_pos };
                Point3D D = { 1.0f, 0.0f, 0.0f };
                for (int tidx : candidates) {
                    const auto& tri = triangles[tidx];
                    float t_hit;
                    if (ray_triangle_intersect(O, D, tri.v0, tri.v1, tri.v2, t_hit) && t_hit >= 0.0f) {
                        const int dir = (tri.normal.x >= 0.0f) ? 1 : -1;
                        raw_hits.push_back({ O.x + t_hit, dir });
                    }
                }
                if (raw_hits.empty()) return;
                std::sort(raw_hits.begin(), raw_hits.end(), [](const RayHit& a, const RayHit& b) {
                    return a.x < b.x;
                });
                const float eps_merge = std::max(1.0e-5f * dx, 1.0e-6f);
                int last_dir = 0;
                for (const auto& h : raw_hits) {
                    if (out_hits.empty() || h.dir != last_dir || (h.x - out_hits.back() > eps_merge)) {
                        out_hits.push_back(h.x);
                        last_dir = h.dir;
                    }
                }
            };

            traceRay(y + 1.234e-4f * dy, z + 5.678e-4f * dz, intersects);
            if (intersects.size() % 2 != 0) {
                const float offsets[4][2] = {{-0.05f*dy, 0.03f*dz}, {0.07f*dy, -0.04f*dz}, {-0.03f*dy, -0.06f*dz}, {0.06f*dy, 0.07f*dz}};
                for (int oi = 0; oi < 4; ++oi) {
                    traceRay(y + offsets[oi][0], z + offsets[oi][1], alt);
                    if (!alt.empty() && alt.size() % 2 == 0) {
                        intersects.swap(alt);
                        break;
                    }
                }
            }
            if (intersects.size() % 2 != 0) {
                WindingNumberBVH wn_bvh;
                wn_bvh.build(triangles);
                intersects.clear();
                const float step_x = std::max(1.0e-5f, std::min(dx * 0.25f, (max_x - min_x) * 0.125f));
                bool in_seg = false;
                float seg_start = min_x;
                for (float sx = min_x + 0.5f * step_x; sx < max_x; sx += step_x) {
                    const bool inside = wn_bvh.isInside(sx, y, z);
                    if (inside && !in_seg) {
                        seg_start = std::max(min_x, sx - 0.5f * step_x);
                        in_seg = true;
                    } else if (!inside && in_seg) {
                        const float seg_end = std::min(max_x, sx - 0.5f * step_x);
                        if (seg_end > seg_start) {
                            intersects.push_back(seg_start);
                            intersects.push_back(seg_end);
                        }
                        in_seg = false;
                    }
                }
                if (in_seg && max_x > seg_start) {
                    intersects.push_back(seg_start);
                    intersects.push_back(max_x);
                }
            }
            size_t num_pairs = intersects.size() / 2;
            if (num_pairs == 0) continue;
            for (int i = 0; i < nx; ++i) {
                float x = min_x + (i + 0.5f) * dx;
                for (size_t p_idx = 0; p_idx < num_pairs; ++p_idx) {
                    if (x >= intersects[2 * p_idx] && x <= intersects[2 * p_idx + 1]) {
                        voxel_inside[(static_cast<size_t>(k) * ny + j) * nx + i] = 1;
                        break;
                    }
                }
            }
        }
    }

    // Exact conservative surface voxelization (Akenine-Moller 13-axis SAT Triangle-AABB overlap):
    // Guarantees 100% watertight, pinhole-free STL surfaces regardless of triangle size, curvature,
    // or sub-voxel wall thickness (e.g., 0.4 mm bullet jackets). Shifting each triangle by -eps_in
    // along its outward normal keeps axis-aligned faces sitting on grid planes from bloating outward.
    {
        auto triIntersectsVoxelAABB = [](
            const float v0[3], const float v1[3], const float v2[3],
            float cx, float cy, float cz, float hx, float hy, float hz
        ) -> bool {
            const float u0[3] = { v0[0] - cx, v0[1] - cy, v0[2] - cz };
            const float u1[3] = { v1[0] - cx, v1[1] - cy, v1[2] - cz };
            const float u2[3] = { v2[0] - cx, v2[1] - cy, v2[2] - cz };

            // 1. Box face normals (X, Y, Z)
            if (std::min({u0[0], u1[0], u2[0]}) > hx || std::max({u0[0], u1[0], u2[0]}) < -hx) return false;
            if (std::min({u0[1], u1[1], u2[1]}) > hy || std::max({u0[1], u1[1], u2[1]}) < -hy) return false;
            if (std::min({u0[2], u1[2], u2[2]}) > hz || std::max({u0[2], u1[2], u2[2]}) < -hz) return false;

            const float e[3][3] = {
                { u1[0] - u0[0], u1[1] - u0[1], u1[2] - u0[2] },
                { u2[0] - u1[0], u2[1] - u1[1], u2[2] - u1[2] },
                { u0[0] - u2[0], u0[1] - u2[1], u0[2] - u2[2] }
            };

            // 2. Triangle plane normal
            const float nx_p = e[0][1] * e[1][2] - e[0][2] * e[1][1];
            const float ny_p = e[0][2] * e[1][0] - e[0][0] * e[1][2];
            const float nz_p = e[0][0] * e[1][1] - e[0][1] * e[1][0];
            const float r_plane = hx * std::abs(nx_p) + hy * std::abs(ny_p) + hz * std::abs(nz_p);
            const float d_plane = std::abs(nx_p * u0[0] + ny_p * u0[1] + nz_p * u0[2]);
            if (d_plane > r_plane) return false;

            // 3. Nine edge cross-product axes (X, Y, Z) x e[m]
            for (int m = 0; m < 3; ++m) {
                const float ex = e[m][0], ey = e[m][1], ez = e[m][2];
                // Axis X x e = (0, -ez, ey)
                {
                    const float p0 = -ez * u0[1] + ey * u0[2];
                    const float p1 = -ez * u1[1] + ey * u1[2];
                    const float p2 = -ez * u2[1] + ey * u2[2];
                    const float r = hy * std::abs(ez) + hz * std::abs(ey);
                    if (std::min({p0, p1, p2}) > r || std::max({p0, p1, p2}) < -r) return false;
                }
                // Axis Y x e = (ez, 0, -ex)
                {
                    const float p0 = ez * u0[0] - ex * u0[2];
                    const float p1 = ez * u1[0] - ex * u1[2];
                    const float p2 = ez * u2[0] - ex * u2[2];
                    const float r = hx * std::abs(ez) + hz * std::abs(ex);
                    if (std::min({p0, p1, p2}) > r || std::max({p0, p1, p2}) < -r) return false;
                }
                // Axis Z x e = (-ey, ex, 0)
                {
                    const float p0 = -ey * u0[0] + ex * u0[1];
                    const float p1 = -ey * u1[0] + ex * u1[1];
                    const float p2 = -ey * u2[0] + ex * u2[1];
                    const float r = hx * std::abs(ey) + hy * std::abs(ex);
                    if (std::min({p0, p1, p2}) > r || std::max({p0, p1, p2}) < -r) return false;
                }
            }
            return true;
        };

        const float inv_dx = 1.0f / std::max(dx, 1.0e-9f);
        const float inv_dy = 1.0f / std::max(dy, 1.0e-9f);
        const float inv_dz = 1.0f / std::max(dz, 1.0e-9f);
        const float hx = 0.4995f * dx;
        const float hy = 0.4995f * dy;
        const float hz = 0.4995f * dz;
        const float eps_in = 1.0e-3f * std::min({dx, dy, dz});

        for (const auto& tri : triangles) {
            const float e1x = tri.v1.x - tri.v0.x, e1y = tri.v1.y - tri.v0.y, e1z = tri.v1.z - tri.v0.z;
            const float e2x = tri.v2.x - tri.v0.x, e2y = tri.v2.y - tri.v0.y, e2z = tri.v2.z - tri.v0.z;
            const float nx_t = e1y * e2z - e1z * e2y;
            const float ny_t = e1z * e2x - e1x * e2z;
            const float nz_t = e1x * e2y - e1y * e2x;
            const float nlen = std::sqrt(nx_t * nx_t + ny_t * ny_t + nz_t * nz_t);
            float sx_in = 0.0f, sy_in = 0.0f, sz_in = 0.0f;
            if (nlen > 1.0e-12f) {
                sx_in = -eps_in * (nx_t / nlen);
                sy_in = -eps_in * (ny_t / nlen);
                sz_in = -eps_in * (nz_t / nlen);
            }
            const float v0[3] = { tri.v0.x + sx_in, tri.v0.y + sy_in, tri.v0.z + sz_in };
            const float v1[3] = { tri.v1.x + sx_in, tri.v1.y + sy_in, tri.v1.z + sz_in };
            const float v2[3] = { tri.v2.x + sx_in, tri.v2.y + sy_in, tri.v2.z + sz_in };

            const float t_min_x = std::min({v0[0], v1[0], v2[0]});
            const float t_max_x = std::max({v0[0], v1[0], v2[0]});
            const float t_min_y = std::min({v0[1], v1[1], v2[1]});
            const float t_max_y = std::max({v0[1], v1[1], v2[1]});
            const float t_min_z = std::min({v0[2], v1[2], v2[2]});
            const float t_max_z = std::max({v0[2], v1[2], v2[2]});

            const int ix0 = std::clamp(static_cast<int>(std::floor((t_min_x - min_x) * inv_dx)), 0, nx - 1);
            const int ix1 = std::clamp(static_cast<int>(std::floor((t_max_x - min_x) * inv_dx)), 0, nx - 1);
            const int iy0 = std::clamp(static_cast<int>(std::floor((t_min_y - min_y) * inv_dy)), 0, ny - 1);
            const int iy1 = std::clamp(static_cast<int>(std::floor((t_max_y - min_y) * inv_dy)), 0, ny - 1);
            const int iz0 = std::clamp(static_cast<int>(std::floor((t_min_z - min_z) * inv_dz)), 0, nz - 1);
            const int iz1 = std::clamp(static_cast<int>(std::floor((t_max_z - min_z) * inv_dz)), 0, nz - 1);

            for (int iz = iz0; iz <= iz1; ++iz) {
                const float cz = min_z + (static_cast<float>(iz) + 0.5f) * dz;
                for (int iy = iy0; iy <= iy1; ++iy) {
                    const float cy = min_y + (static_cast<float>(iy) + 0.5f) * dy;
                    const size_t row_base = (static_cast<size_t>(iz) * ny + iy) * nx;
                    for (int ix = ix0; ix <= ix1; ++ix) {
                        if (voxel_inside[row_base + ix]) continue;
                        const float cx = min_x + (static_cast<float>(ix) + 0.5f) * dx;
                        if (triIntersectsVoxelAABB(v0, v1, v2, cx, cy, cz, hx, hy, hz)) {
                            voxel_inside[row_base + ix] = 1;
                        }
                    }
                }
            }
        }
    }

    // Shared-grid occupancy deduplication (prevents overlapping co-grid parts such as jacket vs core)
    if (use_shared_lattice && shared_grid_id >= 0) {
        for (int k = 0; k < nz; ++k) {
            for (int j = 0; j < ny; ++j) {
                for (int i = 0; i < nx; ++i) {
                    size_t idx = (static_cast<size_t>(k) * ny + j) * nx + i;
                    if (!voxel_inside[idx]) continue;
                    uint64_t key = packSharedVoxelKey(shared_grid_id, g_i0 + i, g_j0 + j, g_k0 + k);
                    if (m_shared_voxel_occupied.find(key) != m_shared_voxel_occupied.end()) {
                        voxel_inside[idx] = 0;
                    } else {
                        m_shared_voxel_occupied.emplace(key, static_cast<uint8_t>(1));
                    }
                }
            }
        }
    }

    int mat_id = static_cast<int>(m_material_tables.size());
    m_material_tables.push_back(material);
    int part_id = m_next_part_id++;
    T cd = computeDilatationalWaveSpeed<T>(material);

    bool is_fixed_base = (boundary_condition == "Fixed Base" || boundary_condition == "Clamped" || boundary_condition == "FixedBase");
    bool is_fixed_entire = (boundary_condition == "Fixed Entire" || boundary_condition == "FixedEntire" || boundary_condition == "Encastre");

    const int num_nodes_x = nx + 1;
    const int num_nodes_y = ny + 1;
    const size_t plane_node_count = static_cast<size_t>(num_nodes_x) * static_cast<size_t>(num_nodes_y);
    std::vector<int> plane_curr(plane_node_count, -1);
    std::vector<int> plane_next(plane_node_count, -1);

    auto getOrCreatePlaneNode = [&](std::vector<int>& plane, int gi, int gj, int gk) -> int {
        size_t p_idx = static_cast<size_t>(gj) * num_nodes_x + gi;
        if (plane[p_idx] >= 0) return plane[p_idx];
        FEMNode3D<T> node{};
        node.x[0] = static_cast<T>(min_x + gi * dx);
        node.x[1] = static_cast<T>(min_y + gj * dy);
        node.x[2] = static_cast<T>(min_z + gk * dz);
        node.x0[0] = node.x[0]; node.x0[1] = node.x[1]; node.x0[2] = node.x[2];
        node.v[0] = vel_x; node.v[1] = vel_y; node.v[2] = vel_z;
        node.a[0] = static_cast<T>(0.0f); node.a[1] = static_cast<T>(0.0f); node.a[2] = static_cast<T>(0.0f);
        node.f_ext[0] = static_cast<T>(0.0f); node.f_ext[1] = static_cast<T>(0.0f); node.f_ext[2] = static_cast<T>(0.0f);
        node.f_int[0] = static_cast<T>(0.0f); node.f_int[1] = static_cast<T>(0.0f); node.f_int[2] = static_cast<T>(0.0f);
        node.f_contact[0] = static_cast<T>(0.0f); node.f_contact[1] = static_cast<T>(0.0f); node.f_contact[2] = static_cast<T>(0.0f);
        node.m = static_cast<T>(0.0f);
        if (is_fixed_entire || (is_fixed_base && gk == 0)) {
            node.is_fixed[0] = true;
            node.is_fixed[1] = true;
            node.is_fixed[2] = true;
        }
        int nid = static_cast<int>(m_nodes.size());
        m_nodes.push_back(node);
        plane[p_idx] = nid;
        return nid;
    };

    static const int FREUDENTHAL_TETS[6][4] = {
        {0, 1, 2, 6},
        {0, 1, 6, 5},
        {0, 2, 3, 6},
        {0, 3, 7, 6},
        {0, 4, 5, 6},
        {0, 7, 4, 6}
    };

    for (int k = 0; k < nz; ++k) {
        for (int j = 0; j < ny; ++j) {
            for (int i = 0; i < nx; ++i) {
                if (!voxel_inside[(static_cast<size_t>(k) * ny + j) * nx + i]) continue;
                int h_nodes[8] = {
                    getOrCreatePlaneNode(plane_curr, i,     j,     k),
                    getOrCreatePlaneNode(plane_curr, i + 1, j,     k),
                    getOrCreatePlaneNode(plane_curr, i + 1, j + 1, k),
                    getOrCreatePlaneNode(plane_curr, i,     j + 1, k),
                    getOrCreatePlaneNode(plane_next, i,     j,     k + 1),
                    getOrCreatePlaneNode(plane_next, i + 1, j,     k + 1),
                    getOrCreatePlaneNode(plane_next, i + 1, j + 1, k + 1),
                    getOrCreatePlaneNode(plane_next, i,     j + 1, k + 1)
                };
                if (use_tet4) {
                    for (int t = 0; t < 6; ++t) {
                        FEMElement3D<T> tet{};
                        int n0 = h_nodes[FREUDENTHAL_TETS[t][0]];
                        int n1 = h_nodes[FREUDENTHAL_TETS[t][1]];
                        int n2 = h_nodes[FREUDENTHAL_TETS[t][2]];
                        int n3 = h_nodes[FREUDENTHAL_TETS[t][3]];
                        T x_tet[4][3] = {
                            {m_nodes[n0].x[0], m_nodes[n0].x[1], m_nodes[n0].x[2]},
                            {m_nodes[n1].x[0], m_nodes[n1].x[1], m_nodes[n1].x[2]},
                            {m_nodes[n2].x[0], m_nodes[n2].x[1], m_nodes[n2].x[2]},
                            {m_nodes[n3].x[0], m_nodes[n3].x[1], m_nodes[n3].x[2]}
                        };
                        T v_signed = computeTet4SignedVolume(x_tet);
                        if (v_signed < static_cast<T>(0.0f)) {
                            std::swap(n2, n3);
                            std::swap(x_tet[2][0], x_tet[3][0]);
                            std::swap(x_tet[2][1], x_tet[3][1]);
                            std::swap(x_tet[2][2], x_tet[3][2]);
                            v_signed = -v_signed;
                        }
                        tet.node_ids[0] = n0; tet.node_ids[1] = n1; tet.node_ids[2] = n2; tet.node_ids[3] = n3;
                        tet.node_ids[4] = n3; tet.node_ids[5] = n3; tet.node_ids[6] = n3; tet.node_ids[7] = n3;
                        tet.mat_id = mat_id;
                        tet.part_id = part_id;
                        std::memset(tet.F, 0, sizeof(tet.F));
                        tet.F[0][0] = static_cast<T>(1.0f); tet.F[1][1] = static_cast<T>(1.0f); tet.F[2][2] = static_cast<T>(1.0f);
                        std::memset(tet.sigma, 0, sizeof(tet.sigma));
                        std::memset(tet.s_dev, 0, sizeof(tet.s_dev));
                        tet.V0 = std::max(v_signed, static_cast<T>(1.0e-18f));
                        tet.V = tet.V0;
                        T L_e = computeTet4CharacteristicLength(x_tet, tet.V0);
                        tet.dt0 = L_e / cd;
                        m_elements.push_back(tet);
                    }
                } else {
                    FEMElement3D<T> hex{};
                    for (int n = 0; n < 8; ++n) hex.node_ids[n] = h_nodes[n];
                    hex.mat_id = mat_id;
                    hex.part_id = part_id;
                    std::memset(hex.F, 0, sizeof(hex.F));
                    hex.F[0][0] = static_cast<T>(1.0f); hex.F[1][1] = static_cast<T>(1.0f); hex.F[2][2] = static_cast<T>(1.0f);
                    std::memset(hex.sigma, 0, sizeof(hex.sigma));
                    std::memset(hex.s_dev, 0, sizeof(hex.s_dev));
                    hex.V0 = static_cast<T>(dx * dy * dz);
                    hex.V = hex.V0;
                    T x_n[8][3];
                    for (int n = 0; n < 8; ++n) {
                        x_n[n][0] = m_nodes[h_nodes[n]].x[0];
                        x_n[n][1] = m_nodes[h_nodes[n]].x[1];
                        x_n[n][2] = m_nodes[h_nodes[n]].x[2];
                    }
                    T L_e = computeHex8CharacteristicLength(x_n, hex.V0);
                    hex.dt0 = L_e / cd;
                    m_elements.push_back(hex);
                }
            }
        }
        plane_curr.swap(plane_next);
        std::fill(plane_next.begin(), plane_next.end(), -1);
    }

    m_surface_facets_dirty = true;
    computeLumpedMasses();
    extractBoundaryFacets();
    ensureGaussPointHistory();
}

template <typename T>
void FEMSolver3D<T>::addVoxelizedCylinderMesh(
    T pos_x, T pos_y, T pos_z, T radius, T inner_radius, T height,
    T rot_x, T rot_y, T rot_z,
    T voxel_size, T voxel_origin_x, T voxel_origin_y, T voxel_origin_z,
    const MaterialTable3D& material, T vel_x, T vel_y, T vel_z,
    bool use_tet4, const std::string& boundary_condition, int shared_grid_id
) {
    if (radius <= static_cast<T>(1.0e-9f) || height <= static_cast<T>(1.0e-9f)) return;
    const float r_out = static_cast<float>(radius);
    const float r_in = std::max(0.0f, static_cast<float>(inner_radius));
    const float r_out_sq = r_out * r_out;
    const float r_in_sq = r_in * r_in;
    const float half_h = 0.5f * static_cast<float>(height);
    const float cx = static_cast<float>(pos_x);
    const float cy = static_cast<float>(pos_y);
    const float cz = static_cast<float>(pos_z);

    // Precompute inverse ZYX Euler rotation matrix (world -> local cylinder frame)
    const float deg2rad = 3.14159265358979323846f / 180.0f;
    const float rx = static_cast<float>(rot_x) * deg2rad;
    const float ry = static_cast<float>(rot_y) * deg2rad;
    const float rz = static_cast<float>(rot_z) * deg2rad;
    const float cxr = std::cos(rx), sxr = std::sin(rx);
    const float cyr = std::cos(ry), syr = std::sin(ry);
    const float czr = std::cos(rz), szr = std::sin(rz);
    // R = Rz * Ry * Rx; R^T transforms world offset -> local frame
    const float R00 = czr * cyr,                      R01 = czr * syr * sxr - szr * cxr, R02 = czr * syr * cxr + szr * sxr;
    const float R10 = szr * cyr,                      R11 = szr * syr * sxr + czr * cxr, R12 = szr * syr * cxr - czr * sxr;
    const float R20 = -syr,                           R21 = cyr * sxr,                   R22 = cyr * cxr;

    // Conservative rotated bounding box extents around (cx, cy, cz)
    const float ex = std::abs(R00) * r_out + std::abs(R01) * r_out + std::abs(R02) * half_h;
    const float ey = std::abs(R10) * r_out + std::abs(R11) * r_out + std::abs(R12) * half_h;
    const float ez = std::abs(R20) * r_out + std::abs(R21) * r_out + std::abs(R22) * half_h;

    const bool use_shared_lattice = (voxel_size > static_cast<T>(1.0e-9f));
    const float h = use_shared_lattice ? static_cast<float>(voxel_size) : (2.0f * r_out / 16.0f);
    const float ox = use_shared_lattice ? static_cast<float>(voxel_origin_x) : (cx - ex);
    const float oy = use_shared_lattice ? static_cast<float>(voxel_origin_y) : (cy - ey);
    const float oz = use_shared_lattice ? static_cast<float>(voxel_origin_z) : (cz - ez);

    int64_t g_i0 = static_cast<int64_t>(std::floor((cx - ex - ox) / h));
    int64_t g_j0 = static_cast<int64_t>(std::floor((cy - ey - oy) / h));
    int64_t g_k0 = static_cast<int64_t>(std::floor((cz - ez - oz) / h));
    int64_t g_i1 = static_cast<int64_t>(std::ceil((cx + ex - ox) / h));
    int64_t g_j1 = static_cast<int64_t>(std::ceil((cy + ey - oy) / h));
    int64_t g_k1 = static_cast<int64_t>(std::ceil((cz + ez - oz) / h));

    int nx = std::clamp(static_cast<int>(g_i1 - g_i0), 1, 2048);
    int ny = std::clamp(static_cast<int>(g_j1 - g_j0), 1, 2048);
    int nz = std::clamp(static_cast<int>(g_k1 - g_k0), 1, 2048);
    const float min_x = ox + static_cast<float>(g_i0) * h;
    const float min_y = oy + static_cast<float>(g_j0) * h;
    const float min_z = oz + static_cast<float>(g_k0) * h;

    int mat_id = static_cast<int>(m_material_tables.size());
    m_material_tables.push_back(material);
    int part_id = m_next_part_id++;
    T cd = computeDilatationalWaveSpeed<T>(material);

    bool is_fixed_base = (boundary_condition == "Fixed Base" || boundary_condition == "Clamped" || boundary_condition == "FixedBase");
    bool is_fixed_entire = (boundary_condition == "Fixed Entire" || boundary_condition == "FixedEntire" || boundary_condition == "Encastre");

    const int num_nodes_x = nx + 1;
    const int num_nodes_y = ny + 1;
    const size_t plane_node_count = static_cast<size_t>(num_nodes_x) * static_cast<size_t>(num_nodes_y);
    std::vector<int> plane_curr(plane_node_count, -1);
    std::vector<int> plane_next(plane_node_count, -1);

    auto getOrCreatePlaneNode = [&](std::vector<int>& plane, int gi, int gj, int gk) -> int {
        size_t p_idx = static_cast<size_t>(gj) * num_nodes_x + gi;
        if (plane[p_idx] >= 0) return plane[p_idx];
        FEMNode3D<T> node{};
        node.x[0] = static_cast<T>(min_x + gi * h);
        node.x[1] = static_cast<T>(min_y + gj * h);
        node.x[2] = static_cast<T>(min_z + gk * h);
        node.x0[0] = node.x[0]; node.x0[1] = node.x[1]; node.x0[2] = node.x[2];
        node.v[0] = vel_x; node.v[1] = vel_y; node.v[2] = vel_z;
        if (is_fixed_entire || (is_fixed_base && gk == 0)) {
            node.is_fixed[0] = node.is_fixed[1] = node.is_fixed[2] = true;
        }
        int nid = static_cast<int>(m_nodes.size());
        m_nodes.push_back(node);
        plane[p_idx] = nid;
        return nid;
    };

    static const int FREUDENTHAL_TETS[6][4] = {
        {0, 1, 2, 6}, {0, 1, 6, 5}, {0, 2, 3, 6},
        {0, 3, 7, 6}, {0, 4, 5, 6}, {0, 7, 4, 6}
    };

    for (int k = 0; k < nz; ++k) {
        const float wz = min_z + (k + 0.5f) * h - cz;
        for (int j = 0; j < ny; ++j) {
            const float wy = min_y + (j + 0.5f) * h - cy;
            for (int i = 0; i < nx; ++i) {
                const float wx = min_x + (i + 0.5f) * h - cx;
                // Local coordinates = R^T * (wx, wy, wz)
                const float lx = R00 * wx + R10 * wy + R20 * wz;
                const float ly = R01 * wx + R11 * wy + R21 * wz;
                const float lz = R02 * wx + R12 * wy + R22 * wz;
                const float r2 = lx * lx + ly * ly;
                if (!(std::abs(lz) <= half_h && r2 <= r_out_sq && (r_in <= 0.0f || r2 >= r_in_sq))) continue;
                if (use_shared_lattice && shared_grid_id >= 0) {
                    uint64_t key = packSharedVoxelKey(shared_grid_id, g_i0 + i, g_j0 + j, g_k0 + k);
                    if (m_shared_voxel_occupied.find(key) != m_shared_voxel_occupied.end()) continue;
                    m_shared_voxel_occupied.emplace(key, static_cast<uint8_t>(1));
                }
                int h_nodes[8] = {
                    getOrCreatePlaneNode(plane_curr, i,     j,     k),
                    getOrCreatePlaneNode(plane_curr, i + 1, j,     k),
                    getOrCreatePlaneNode(plane_curr, i + 1, j + 1, k),
                    getOrCreatePlaneNode(plane_curr, i,     j + 1, k),
                    getOrCreatePlaneNode(plane_next, i,     j,     k + 1),
                    getOrCreatePlaneNode(plane_next, i + 1, j,     k + 1),
                    getOrCreatePlaneNode(plane_next, i + 1, j + 1, k + 1),
                    getOrCreatePlaneNode(plane_next, i,     j + 1, k + 1)
                };
                if (use_tet4) {
                    for (int t = 0; t < 6; ++t) {
                        FEMElement3D<T> tet{};
                        int n0 = h_nodes[FREUDENTHAL_TETS[t][0]];
                        int n1 = h_nodes[FREUDENTHAL_TETS[t][1]];
                        int n2 = h_nodes[FREUDENTHAL_TETS[t][2]];
                        int n3 = h_nodes[FREUDENTHAL_TETS[t][3]];
                        T x_tet[4][3] = {
                            {m_nodes[n0].x[0], m_nodes[n0].x[1], m_nodes[n0].x[2]},
                            {m_nodes[n1].x[0], m_nodes[n1].x[1], m_nodes[n1].x[2]},
                            {m_nodes[n2].x[0], m_nodes[n2].x[1], m_nodes[n2].x[2]},
                            {m_nodes[n3].x[0], m_nodes[n3].x[1], m_nodes[n3].x[2]}
                        };
                        T v_signed = computeTet4SignedVolume(x_tet);
                        if (v_signed < static_cast<T>(0.0f)) {
                            std::swap(n2, n3);
                            std::swap(x_tet[2][0], x_tet[3][0]);
                            std::swap(x_tet[2][1], x_tet[3][1]);
                            std::swap(x_tet[2][2], x_tet[3][2]);
                            v_signed = -v_signed;
                        }
                        tet.node_ids[0] = n0; tet.node_ids[1] = n1; tet.node_ids[2] = n2; tet.node_ids[3] = n3;
                        tet.node_ids[4] = n3; tet.node_ids[5] = n3; tet.node_ids[6] = n3; tet.node_ids[7] = n3;
                        tet.mat_id = mat_id;
                        tet.part_id = part_id;
                        std::memset(tet.F, 0, sizeof(tet.F));
                        tet.F[0][0] = static_cast<T>(1.0f); tet.F[1][1] = static_cast<T>(1.0f); tet.F[2][2] = static_cast<T>(1.0f);
                        std::memset(tet.sigma, 0, sizeof(tet.sigma));
                        std::memset(tet.s_dev, 0, sizeof(tet.s_dev));
                        tet.V0 = std::max(v_signed, static_cast<T>(1.0e-18f));
                        tet.V = tet.V0;
                        T L_e = computeTet4CharacteristicLength(x_tet, tet.V0);
                        tet.dt0 = L_e / cd;
                        m_elements.push_back(tet);
                    }
                } else {
                    FEMElement3D<T> hex{};
                    for (int n = 0; n < 8; ++n) hex.node_ids[n] = h_nodes[n];
                    hex.mat_id = mat_id;
                    hex.part_id = part_id;
                    std::memset(hex.F, 0, sizeof(hex.F));
                    hex.F[0][0] = static_cast<T>(1.0f); hex.F[1][1] = static_cast<T>(1.0f); hex.F[2][2] = static_cast<T>(1.0f);
                    std::memset(hex.sigma, 0, sizeof(hex.sigma));
                    std::memset(hex.s_dev, 0, sizeof(hex.s_dev));
                    hex.V0 = static_cast<T>(h * h * h);
                    hex.V = hex.V0;
                    T x_n[8][3];
                    for (int n = 0; n < 8; ++n) {
                        x_n[n][0] = m_nodes[h_nodes[n]].x[0];
                        x_n[n][1] = m_nodes[h_nodes[n]].x[1];
                        x_n[n][2] = m_nodes[h_nodes[n]].x[2];
                    }
                    T L_e = computeHex8CharacteristicLength(x_n, hex.V0);
                    hex.dt0 = L_e / cd;
                    m_elements.push_back(hex);
                }
            }
        }
        plane_curr.swap(plane_next);
        std::fill(plane_next.begin(), plane_next.end(), -1);
    }

    m_surface_facets_dirty = true;
    computeLumpedMasses();
    extractBoundaryFacets();
    ensureGaussPointHistory();
}

template <typename T>
void FEMSolver3D<T>::addVoxelizedSphereMesh(
    T pos_x, T pos_y, T pos_z, T radius, T inner_radius,
    T voxel_size, T voxel_origin_x, T voxel_origin_y, T voxel_origin_z,
    const MaterialTable3D& material, T vel_x, T vel_y, T vel_z,
    bool use_tet4, const std::string& boundary_condition, int shared_grid_id
) {
    if (radius <= static_cast<T>(1.0e-9f)) return;
    const float r_out = static_cast<float>(radius);
    const float r_in = std::max(0.0f, static_cast<float>(inner_radius));
    const float r_out_sq = r_out * r_out;
    const float r_in_sq = r_in * r_in;
    const float cx = static_cast<float>(pos_x);
    const float cy = static_cast<float>(pos_y);
    const float cz = static_cast<float>(pos_z);

    const bool use_shared_lattice = (shared_grid_id >= 0 && voxel_size > static_cast<T>(1.0e-9f));
    const float h = (voxel_size > static_cast<T>(1.0e-9f)) ? static_cast<float>(voxel_size) : (2.0f * r_out / 16.0f);
    const float ox = use_shared_lattice ? static_cast<float>(voxel_origin_x) : (cx - r_out);
    const float oy = use_shared_lattice ? static_cast<float>(voxel_origin_y) : (cy - r_out);
    const float oz = use_shared_lattice ? static_cast<float>(voxel_origin_z) : (cz - r_out);

    int64_t g_i0 = static_cast<int64_t>(std::floor((cx - r_out - ox) / h));
    int64_t g_j0 = static_cast<int64_t>(std::floor((cy - r_out - oy) / h));
    int64_t g_k0 = static_cast<int64_t>(std::floor((cz - r_out - oz) / h));
    int64_t g_i1 = static_cast<int64_t>(std::ceil((cx + r_out - ox) / h));
    int64_t g_j1 = static_cast<int64_t>(std::ceil((cy + r_out - oy) / h));
    int64_t g_k1 = static_cast<int64_t>(std::ceil((cz + r_out - oz) / h));

    int nx = std::clamp(static_cast<int>(g_i1 - g_i0), 1, 2048);
    int ny = std::clamp(static_cast<int>(g_j1 - g_j0), 1, 2048);
    int nz = std::clamp(static_cast<int>(g_k1 - g_k0), 1, 2048);
    const float min_x = ox + static_cast<float>(g_i0) * h;
    const float min_y = oy + static_cast<float>(g_j0) * h;
    const float min_z = oz + static_cast<float>(g_k0) * h;

    int mat_id = static_cast<int>(m_material_tables.size());
    m_material_tables.push_back(material);
    int part_id = m_next_part_id++;
    T cd = computeDilatationalWaveSpeed<T>(material);

    bool is_fixed_base = (boundary_condition == "Fixed Base" || boundary_condition == "Clamped" || boundary_condition == "FixedBase");
    bool is_fixed_entire = (boundary_condition == "Fixed Entire" || boundary_condition == "FixedEntire" || boundary_condition == "Encastre");

    const int num_nodes_x = nx + 1;
    const int num_nodes_y = ny + 1;
    const size_t plane_node_count = static_cast<size_t>(num_nodes_x) * static_cast<size_t>(num_nodes_y);
    std::vector<int> plane_curr(plane_node_count, -1);
    std::vector<int> plane_next(plane_node_count, -1);

    auto getOrCreatePlaneNode = [&](std::vector<int>& plane, int gi, int gj, int gk) -> int {
        size_t p_idx = static_cast<size_t>(gj) * num_nodes_x + gi;
        if (plane[p_idx] >= 0) return plane[p_idx];
        FEMNode3D<T> node{};
        node.x[0] = static_cast<T>(min_x + gi * h);
        node.x[1] = static_cast<T>(min_y + gj * h);
        node.x[2] = static_cast<T>(min_z + gk * h);
        node.x0[0] = node.x[0]; node.x0[1] = node.x[1]; node.x0[2] = node.x[2];
        node.v[0] = vel_x; node.v[1] = vel_y; node.v[2] = vel_z;
        if (is_fixed_entire || (is_fixed_base && gk == 0)) {
            node.is_fixed[0] = node.is_fixed[1] = node.is_fixed[2] = true;
        }
        int nid = static_cast<int>(m_nodes.size());
        m_nodes.push_back(node);
        plane[p_idx] = nid;
        return nid;
    };

    static const int FREUDENTHAL_TETS[6][4] = {
        {0, 1, 2, 6}, {0, 1, 6, 5}, {0, 2, 3, 6},
        {0, 3, 7, 6}, {0, 4, 5, 6}, {0, 7, 4, 6}
    };

    for (int k = 0; k < nz; ++k) {
        float z = min_z + (k + 0.5f) * h - cz;
        for (int j = 0; j < ny; ++j) {
            float y = min_y + (j + 0.5f) * h - cy;
            for (int i = 0; i < nx; ++i) {
                float x = min_x + (i + 0.5f) * h - cx;
                float r2 = x * x + y * y + z * z;
                if (!(r2 <= r_out_sq && (r_in <= 0.0f || r2 >= r_in_sq))) continue;
                if (use_shared_lattice && shared_grid_id >= 0) {
                    uint64_t key = packSharedVoxelKey(shared_grid_id, g_i0 + i, g_j0 + j, g_k0 + k);
                    if (m_shared_voxel_occupied.find(key) != m_shared_voxel_occupied.end()) continue;
                    m_shared_voxel_occupied.emplace(key, static_cast<uint8_t>(1));
                }
                int h_nodes[8] = {
                    getOrCreatePlaneNode(plane_curr, i,     j,     k),
                    getOrCreatePlaneNode(plane_curr, i + 1, j,     k),
                    getOrCreatePlaneNode(plane_curr, i + 1, j + 1, k),
                    getOrCreatePlaneNode(plane_curr, i,     j + 1, k),
                    getOrCreatePlaneNode(plane_next, i,     j,     k + 1),
                    getOrCreatePlaneNode(plane_next, i + 1, j,     k + 1),
                    getOrCreatePlaneNode(plane_next, i + 1, j + 1, k + 1),
                    getOrCreatePlaneNode(plane_next, i,     j + 1, k + 1)
                };
                if (use_tet4) {
                    for (int t = 0; t < 6; ++t) {
                        FEMElement3D<T> tet{};
                        int n0 = h_nodes[FREUDENTHAL_TETS[t][0]];
                        int n1 = h_nodes[FREUDENTHAL_TETS[t][1]];
                        int n2 = h_nodes[FREUDENTHAL_TETS[t][2]];
                        int n3 = h_nodes[FREUDENTHAL_TETS[t][3]];
                        T x_tet[4][3] = {
                            {m_nodes[n0].x[0], m_nodes[n0].x[1], m_nodes[n0].x[2]},
                            {m_nodes[n1].x[0], m_nodes[n1].x[1], m_nodes[n1].x[2]},
                            {m_nodes[n2].x[0], m_nodes[n2].x[1], m_nodes[n2].x[2]},
                            {m_nodes[n3].x[0], m_nodes[n3].x[1], m_nodes[n3].x[2]}
                        };
                        T v_signed = computeTet4SignedVolume(x_tet);
                        if (v_signed < static_cast<T>(0.0f)) {
                            std::swap(n2, n3);
                            std::swap(x_tet[2][0], x_tet[3][0]);
                            std::swap(x_tet[2][1], x_tet[3][1]);
                            std::swap(x_tet[2][2], x_tet[3][2]);
                            v_signed = -v_signed;
                        }
                        tet.node_ids[0] = n0; tet.node_ids[1] = n1; tet.node_ids[2] = n2; tet.node_ids[3] = n3;
                        tet.node_ids[4] = n3; tet.node_ids[5] = n3; tet.node_ids[6] = n3; tet.node_ids[7] = n3;
                        tet.mat_id = mat_id;
                        tet.part_id = part_id;
                        std::memset(tet.F, 0, sizeof(tet.F));
                        tet.F[0][0] = static_cast<T>(1.0f); tet.F[1][1] = static_cast<T>(1.0f); tet.F[2][2] = static_cast<T>(1.0f);
                        tet.V0 = std::max(v_signed, static_cast<T>(1.0e-18f));
                        tet.V = tet.V0;
                        tet.dt0 = computeTet4CharacteristicLength(x_tet, tet.V0) / cd;
                        m_elements.push_back(tet);
                    }
                } else {
                    FEMElement3D<T> hex{};
                    for (int n = 0; n < 8; ++n) hex.node_ids[n] = h_nodes[n];
                    hex.mat_id = mat_id;
                    hex.part_id = part_id;
                    std::memset(hex.F, 0, sizeof(hex.F));
                    hex.F[0][0] = static_cast<T>(1.0f); hex.F[1][1] = static_cast<T>(1.0f); hex.F[2][2] = static_cast<T>(1.0f);
                    hex.V0 = static_cast<T>(h * h * h);
                    hex.V = hex.V0;
                    T x_n[8][3];
                    for (int n = 0; n < 8; ++n) {
                        x_n[n][0] = m_nodes[h_nodes[n]].x[0];
                        x_n[n][1] = m_nodes[h_nodes[n]].x[1];
                        x_n[n][2] = m_nodes[h_nodes[n]].x[2];
                    }
                    hex.dt0 = computeHex8CharacteristicLength(x_n, hex.V0) / cd;
                    m_elements.push_back(hex);
                }
            }
        }
        plane_curr.swap(plane_next);
        std::fill(plane_next.begin(), plane_next.end(), -1);
    }

    m_surface_facets_dirty = true;
    computeLumpedMasses();
    extractBoundaryFacets();
    ensureGaussPointHistory();
}

template <typename T>
void FEMSolver3D<T>::addGradedBoxMesh(
    int nx, int ny, int nz, T lx, T ly, T lz, T pos_x, T pos_y, T pos_z,
    T fine_dx, T impact_radius, const MaterialTable3D& material,
    T vel_x, T vel_y, T vel_z, const std::string& boundary_condition,
    T rot_x, T rot_y, T rot_z
) {
    if (fine_dx <= static_cast<T>(0.0f) || impact_radius <= static_cast<T>(0.0f)) {
        addStructuredBoxMesh(nx, ny, nz, lx, ly, lz, pos_x, pos_y, pos_z, material, vel_x, vel_y, vel_z, boundary_condition, rot_x, rot_y, rot_z);
        return;
    }

    // Build 1D symmetric graded coordinate array along an axis of length L
    auto buildGradedAxis = [&](T L, int n_hint) -> std::vector<T> {
        const T half_L = static_cast<T>(0.5f) * L;
        const T r_core = std::min(impact_radius, half_L);
        const T h_fine = std::max(fine_dx, L / static_cast<T>(512.0f));
        const T h_max = std::max(h_fine, L / static_cast<T>(std::max(n_hint, 2)));
        const T stretch = static_cast<T>(1.15f);

        std::vector<T> pos_half;
        pos_half.push_back(static_cast<T>(0.0f));
        T x = static_cast<T>(0.0f);
        T h = h_fine;
        while (x < half_L - static_cast<T>(1.0e-7f) * L && pos_half.size() < 256) {
            if (x >= r_core) {
                h = std::min(h * stretch, h_max);
            }
            T next_x = x + h;
            if (next_x >= half_L - static_cast<T>(0.25f) * h) {
                pos_half.push_back(half_L);
                break;
            }
            pos_half.push_back(next_x);
            x = next_x;
        }
        if (pos_half.back() < half_L) pos_half.push_back(half_L);

        std::vector<T> coords;
        coords.reserve(pos_half.size() * 2 - 1);
        for (int idx = static_cast<int>(pos_half.size()) - 1; idx >= 1; --idx) {
            coords.push_back(-pos_half[idx]);
        }
        for (size_t idx = 0; idx < pos_half.size(); ++idx) {
            coords.push_back(pos_half[idx]);
        }
        return coords;
    };

    std::vector<T> xs = buildGradedAxis(lx, nx);
    std::vector<T> ys = buildGradedAxis(ly, ny);
    std::vector<T> zs = buildGradedAxis(lz, nz);

    const int n_ex = static_cast<int>(xs.size()) - 1;
    const int n_ey = static_cast<int>(ys.size()) - 1;
    const int n_ez = static_cast<int>(zs.size()) - 1;
    if (n_ex <= 0 || n_ey <= 0 || n_ez <= 0) return;

    int mat_id = static_cast<int>(m_material_tables.size());
    m_material_tables.push_back(material);
    int base_node_idx = static_cast<int>(m_nodes.size());
    int base_elem_idx = static_cast<int>(m_elements.size());
    int part_id = m_next_part_id++;

    bool is_fixed_base = (boundary_condition == "Fixed Base" || boundary_condition == "Clamped" || boundary_condition == "FixedBase");
    bool is_fixed_entire = (boundary_condition == "Fixed Entire" || boundary_condition == "FixedEntire" || boundary_condition == "Encastre");

    constexpr T deg2rad = static_cast<T>(3.14159265358979323846 / 180.0);
    T cx_r = std::cos(rot_x * deg2rad), sx_r = std::sin(rot_x * deg2rad);
    T cy_r = std::cos(rot_y * deg2rad), sy_r = std::sin(rot_y * deg2rad);
    T cz_r = std::cos(rot_z * deg2rad), sz_r = std::sin(rot_z * deg2rad);

    const int nnx = n_ex + 1;
    const int nny = n_ey + 1;
    const int nnz = n_ez + 1;

    for (int k = 0; k < nnz; ++k) {
        for (int j = 0; j < nny; ++j) {
            for (int i = 0; i < nnx; ++i) {
                T lx_c = xs[i], ly_c = ys[j], lz_c = zs[k];
                // R_z * R_y * R_x
                T y1 = ly_c * cx_r - lz_c * sx_r;
                T z1 = ly_c * sx_r + lz_c * cx_r;
                T x2 = lx_c * cy_r + z1 * sy_r;
                T z2 = -lx_c * sy_r + z1 * cy_r;
                T x3 = x2 * cz_r - y1 * sz_r;
                T y3 = x2 * sz_r + y1 * cz_r;

                FEMNode3D<T> node{};
                node.x[0] = pos_x + x3;
                node.x[1] = pos_y + y3;
                node.x[2] = pos_z + z2;
                node.x0[0] = node.x[0]; node.x0[1] = node.x[1]; node.x0[2] = node.x[2];
                node.v[0] = vel_x; node.v[1] = vel_y; node.v[2] = vel_z;
                if (is_fixed_entire || (is_fixed_base && k == 0)) {
                    node.is_fixed[0] = node.is_fixed[1] = node.is_fixed[2] = true;
                }
                m_nodes.push_back(node);
            }
        }
    }

    auto nodeId = [&](int i, int j, int k) {
        return base_node_idx + (k * nny + j) * nnx + i;
    };

    T cd = computeDilatationalWaveSpeed<T>(material);
    for (int k = 0; k < n_ez; ++k) {
        for (int j = 0; j < n_ey; ++j) {
            for (int i = 0; i < n_ex; ++i) {
                FEMElement3D<T> elem{};
                elem.node_ids[0] = nodeId(i,     j,     k);
                elem.node_ids[1] = nodeId(i + 1, j,     k);
                elem.node_ids[2] = nodeId(i + 1, j + 1, k);
                elem.node_ids[3] = nodeId(i,     j + 1, k);
                elem.node_ids[4] = nodeId(i,     j,     k + 1);
                elem.node_ids[5] = nodeId(i + 1, j,     k + 1);
                elem.node_ids[6] = nodeId(i + 1, j + 1, k + 1);
                elem.node_ids[7] = nodeId(i,     j + 1, k + 1);
                elem.mat_id = mat_id;
                elem.part_id = part_id;
                std::memset(elem.F, 0, sizeof(elem.F));
                elem.F[0][0] = static_cast<T>(1.0f); elem.F[1][1] = static_cast<T>(1.0f); elem.F[2][2] = static_cast<T>(1.0f);
                T x_nodes[8][3];
                for (int n = 0; n < 8; ++n) {
                    x_nodes[n][0] = m_nodes[elem.node_ids[n]].x[0];
                    x_nodes[n][1] = m_nodes[elem.node_ids[n]].x[1];
                    x_nodes[n][2] = m_nodes[elem.node_ids[n]].x[2];
                }
                T B[6][24], detJ;
                computeHex8BMatrix(x_nodes, B, detJ);
                elem.V0 = std::abs(detJ) * static_cast<T>(8.0f);
                elem.V = elem.V0;
                elem.dt0 = computeHex8CharacteristicLength(x_nodes, elem.V0) / cd;
                m_elements.push_back(elem);
            }
        }
    }

    (void)base_elem_idx;
    m_surface_facets_dirty = true;
    computeLumpedMasses();
    extractBoundaryFacets();
    ensureGaussPointHistory();
}

template <typename T>
void FEMSolver3D<T>::applyAngularVelocityToNodeRange(size_t start_node, size_t end_node, T omega_x, T omega_y, T omega_z) {
    if (start_node >= m_nodes.size() || start_node >= end_node) return;
    if (std::abs(omega_x) < static_cast<T>(1.0e-12f) &&
        std::abs(omega_y) < static_cast<T>(1.0e-12f) &&
        std::abs(omega_z) < static_cast<T>(1.0e-12f)) return;

    end_node = std::min(end_node, m_nodes.size());
    T cx = static_cast<T>(0.0f), cy = static_cast<T>(0.0f), cz = static_cast<T>(0.0f);
    T m_sum = static_cast<T>(0.0f);
    for (size_t i = start_node; i < end_node; ++i) {
        T w = (m_nodes[i].m > static_cast<T>(0.0f)) ? m_nodes[i].m : static_cast<T>(1.0f);
        cx += w * m_nodes[i].x[0];
        cy += w * m_nodes[i].x[1];
        cz += w * m_nodes[i].x[2];
        m_sum += w;
    }
    if (m_sum <= static_cast<T>(0.0f)) return;
    cx /= m_sum; cy /= m_sum; cz /= m_sum;

    for (size_t i = start_node; i < end_node; ++i) {
        auto& n = m_nodes[i];
        T rx = n.x[0] - cx;
        T ry = n.x[1] - cy;
        T rz = n.x[2] - cz;
        if (!n.is_fixed[0]) n.v[0] += (omega_y * rz - omega_z * ry);
        if (!n.is_fixed[1]) n.v[1] += (omega_z * rx - omega_x * rz);
        if (!n.is_fixed[2]) n.v[2] += (omega_x * ry - omega_y * rx);
    }
}

template <typename T>
void FEMSolver3D<T>::addDetonator(const FEMDetonator3D& det) {
    m_detonators.push_back(det);
    igniteDetonator(static_cast<T>(det.x), static_cast<T>(det.y), static_cast<T>(det.z),
                    static_cast<T>(det.radius), det.target_part_id, static_cast<T>(det.time_delay));
}

template <typename T>
void FEMSolver3D<T>::igniteDetonator(T det_x, T det_y, T det_z, T det_r, int target_part_id, T time_delay) {
    for (size_t e = 0; e < m_elements.size(); ++e) {
        auto& elem = m_elements[e];
        if (elem.is_eroded) continue;
        if (target_part_id >= 0 && elem.part_id != target_part_id) continue;
        if (elem.mat_id < 0 || elem.mat_id >= static_cast<int>(m_material_tables.size())) continue;

        const auto& mat = m_material_tables[elem.mat_id];
        bool is_jwl_prog = (mat.material_model == MPMMaterialModel::JWLProgrammedBurn);
        bool is_crest = (mat.material_model == MPMMaterialModel::CRESTReactiveBurn);
        bool is_lee_tarver = (mat.material_model == MPMMaterialModel::LeeTarverIgnitionGrowth);
        if (!is_jwl_prog && !is_crest && !is_lee_tarver) continue;

        bool is_tet = isTet4Element(elem);
        int n_verts = is_tet ? 4 : 8;
        T cx = static_cast<T>(0.0f), cy = static_cast<T>(0.0f), cz = static_cast<T>(0.0f);
        for (int n = 0; n < n_verts; ++n) {
            int nid = elem.node_ids[n];
            cx += m_nodes[nid].x[0];
            cy += m_nodes[nid].x[1];
            cz += m_nodes[nid].x[2];
        }
        T inv_nv = static_cast<T>(1.0f) / static_cast<T>(n_verts);
        cx *= inv_nv; cy *= inv_nv; cz *= inv_nv;

        T dx = cx - det_x;
        T dy = cy - det_y;
        T dz = cz - det_z;
        T dist = std::sqrt(dx * dx + dy * dy + dz * dz);
        T h_elem = std::cbrt(std::max(elem.V0, static_cast<T>(1.0e-18f)));
        T eff_rad = std::max(det_r, static_cast<T>(1.75f) * h_elem);

        ReactionKinetics active_burn = mat.burn_model;
        if (is_crest && mat.burn_model == ReactionKinetics::ProgrammedBurn) active_burn = ReactionKinetics::CRESTEntropy;
        else if (is_lee_tarver && mat.burn_model == ReactionKinetics::ProgrammedBurn) active_burn = ReactionKinetics::LeeTarverODE;

        bool use_davis_prod = (mat.product_model == DetonationProductEOS::DavisProduct) || (is_crest && mat.product_model == DetonationProductEOS::JWLProductGas && mat.jwl_A <= 0.0f);
        T q_det = static_cast<T>(use_davis_prod ? std::max(mat.davis_q_det, mat.detonation_energy) : mat.detonation_energy);

        if (active_burn == ReactionKinetics::ProgrammedBurn) {
            T eff_dist = (det_r > static_cast<T>(0.0f)) ? std::max(static_cast<T>(0.0f), dist - det_r) : dist;
            T d_vel = static_cast<T>(mat.det_vel > 100.0f ? mat.det_vel : 6930.0f);
            T t_arr = time_delay + eff_dist / d_vel;
            if (t_arr < elem.t_arrival) {
                elem.t_arrival = t_arr;
            }
            if (elem.t_arrival <= m_sim_time) {
                elem.lambda = static_cast<T>(1.0f);
                elem.e_int = q_det;
                float v_rel = static_cast<float>(elem.V0 > static_cast<T>(0.0f) ? elem.V / elem.V0 : static_cast<T>(1.0f));
                float p_init = 0.0f;
                if (use_davis_prod) {
                    float rho0 = (mat.davis_rho0 > 10.0f) ? mat.davis_rho0 : mat.density;
                    p_init = CrestDavis::computeDavisProductPressure(v_rel, static_cast<float>(elem.e_int), mat.davis_a, mat.davis_b, mat.davis_k, mat.davis_vc, mat.davis_pc, mat.davis_q_det, rho0);
                } else {
                    p_init = JWL::computeJWLProductPressure(v_rel, static_cast<float>(elem.e_int), mat.jwl_A, mat.jwl_B, mat.jwl_R1, mat.jwl_R2, mat.jwl_omega, mat.density);
                }
                for (int r = 0; r < 3; ++r) {
                    for (int c = 0; c < 3; ++c) {
                        elem.sigma[r][c] = (r == c) ? static_cast<T>(-p_init) : static_cast<T>(0.0f);
                    }
                }
            }
        } else if (active_burn == ReactionKinetics::CRESTEntropy) {
            if (time_delay <= m_sim_time && dist <= eff_rad) {
                elem.s_shock = static_cast<T>((mat.crest_awe_c0 > 0.0f) ? std::max(0.02f, 2.0f * mat.crest_awe_c13) : 2.0f * std::max(mat.crest_s_threshold, 100.0f));
                elem.lambda = static_cast<T>(1.0f);
                elem.e_int = q_det;
                elem.v_min = static_cast<T>((mat.davis_vc > 0.1f) ? mat.davis_vc : 0.70f);
                T p_init = static_cast<T>((mat.davis_pc > 1.0e6f) ? mat.davis_pc : 15.0e9f);
                for (int r = 0; r < 3; ++r) {
                    for (int c = 0; c < 3; ++c) {
                        elem.sigma[r][c] = (r == c) ? -p_init : static_cast<T>(0.0f);
                    }
                }
            }
        } else if (active_burn == ReactionKinetics::LeeTarverODE) {
            if (time_delay <= m_sim_time && dist <= eff_rad) {
                elem.lambda = static_cast<T>(1.0f);
                elem.e_int = q_det;
                float p_init = 20.0e9f;
                if (!use_davis_prod && mat.jwl_A > 0.0f) {
                    p_init = JWL::computeJWLProductPressure(1.0f, static_cast<float>(elem.e_int), mat.jwl_A, mat.jwl_B, mat.jwl_R1, mat.jwl_R2, mat.jwl_omega, mat.density);
                }
                for (int r = 0; r < 3; ++r) {
                    for (int c = 0; c < 3; ++c) {
                        elem.sigma[r][c] = (r == c) ? static_cast<T>(-p_init) : static_cast<T>(0.0f);
                    }
                }
            }
        }
    }
}

template <typename T>
void FEMSolver3D<T>::setNodesAndElements(const std::vector<FEMNode3D<T>>& nodes, const std::vector<FEMElement3D<T>>& elements, const MaterialTable3D& mat) {
    m_nodes.clear();
    m_elements.clear();
    m_trusses.clear();
    m_beams.clear();
    m_rot_nodes.clear();
    m_global_to_rot_node.clear();
    m_material_tables.clear();
    m_next_part_id = 1;
    appendNodesAndElements(nodes, elements, mat);
}

template <typename T>
void FEMSolver3D<T>::setNodesAndElements(const std::vector<FEMNode3D<T>>& nodes, const std::vector<FEMElement3D<T>>& elements, const std::vector<MaterialTable3D>& materials) {
    m_nodes.clear();
    m_elements.clear();
    m_trusses.clear();
    m_beams.clear();
    m_rot_nodes.clear();
    m_global_to_rot_node.clear();
    m_material_tables = materials;
    if (m_material_tables.empty()) {
        MaterialTable3D def_mat{};
        m_material_tables.push_back(def_mat);
    }
    m_next_part_id = 1;

    m_nodes = nodes;
    for (size_t n = 0; n < m_nodes.size(); ++n) {
        m_nodes[n].x0[0] = m_nodes[n].x[0];
        m_nodes[n].x0[1] = m_nodes[n].x[1];
        m_nodes[n].x0[2] = m_nodes[n].x[2];
    }

    m_elements.reserve(elements.size());
    for (auto elem : elements) {
        if (elem.part_id <= 0) elem.part_id = 1;
        if (elem.mat_id < 0 || elem.mat_id >= static_cast<int>(m_material_tables.size())) {
            elem.mat_id = 0;
        }
        m_elements.push_back(elem);
    }

    for (size_t e = 0; e < m_elements.size(); ++e) {
        auto& elem = m_elements[e];
        const auto& mat_tb = m_material_tables[elem.mat_id];
        T cd = computeDilatationalWaveSpeed<T>(mat_tb);

        if (isTet4Element(elem)) {
            int n0 = elem.node_ids[0], n1 = elem.node_ids[1], n2 = elem.node_ids[2], n3 = elem.node_ids[3];
            T x_tet[4][3] = {
                {m_nodes[n0].x[0], m_nodes[n0].x[1], m_nodes[n0].x[2]},
                {m_nodes[n1].x[0], m_nodes[n1].x[1], m_nodes[n1].x[2]},
                {m_nodes[n2].x[0], m_nodes[n2].x[1], m_nodes[n2].x[2]},
                {m_nodes[n3].x[0], m_nodes[n3].x[1], m_nodes[n3].x[2]}
            };
            T v_signed = computeTet4SignedVolume(x_tet);
            if (v_signed < static_cast<T>(0.0f)) {
                std::swap(elem.node_ids[2], elem.node_ids[3]);
                elem.node_ids[4] = elem.node_ids[5] = elem.node_ids[6] = elem.node_ids[7] = elem.node_ids[3];
                std::swap(x_tet[2][0], x_tet[3][0]);
                std::swap(x_tet[2][1], x_tet[3][1]);
                std::swap(x_tet[2][2], x_tet[3][2]);
                v_signed = -v_signed;
            }
            elem.V0 = std::max(v_signed, static_cast<T>(1.0e-18f));
            elem.V = elem.V0;
            T L_e = computeTet4CharacteristicLength(x_tet, elem.V0);
            elem.dt0 = L_e / cd;
        } else {
            T x_nodes[8][3];
            for (int n = 0; n < 8; ++n) {
                int nid = elem.node_ids[n];
                x_nodes[n][0] = m_nodes[nid].x[0];
                x_nodes[n][1] = m_nodes[nid].x[1];
                x_nodes[n][2] = m_nodes[nid].x[2];
            }
            T B[6][24], detJ;
            computeHex8BMatrix(x_nodes, B, detJ);
            elem.V0 = std::abs(detJ) * static_cast<T>(8.0f);
            elem.V = elem.V0;
            T L_e = computeHex8CharacteristicLength(x_nodes, elem.V0);
            elem.dt0 = L_e / cd;
        }
    }
    ensureGaussPointHistory();

    m_surface_facets_dirty = true;
    computeLumpedMasses();
    extractBoundaryFacets();
    computeGlobalEnergy();
}

template <typename T>
void FEMSolver3D<T>::appendNodesAndElements(const std::vector<FEMNode3D<T>>& nodes, const std::vector<FEMElement3D<T>>& elements, const MaterialTable3D& mat) {
    int mat_id = static_cast<int>(m_material_tables.size());
    m_material_tables.push_back(mat);
    int part_id = m_next_part_id++;

    int base_node_idx = static_cast<int>(m_nodes.size());
    int base_elem_idx = static_cast<int>(m_elements.size());

    m_nodes.insert(m_nodes.end(), nodes.begin(), nodes.end());
    for (size_t n = base_node_idx; n < m_nodes.size(); ++n) {
        m_nodes[n].x0[0] = m_nodes[n].x[0];
        m_nodes[n].x0[1] = m_nodes[n].x[1];
        m_nodes[n].x0[2] = m_nodes[n].x[2];
    }

    for (auto elem : elements) {
        for (int n = 0; n < 8; ++n) {
            elem.node_ids[n] += base_node_idx;
        }
        if (elem.part_id <= 0) elem.part_id = part_id;
        if (elem.mat_id < 0 || elem.mat_id >= static_cast<int>(m_material_tables.size())) {
            elem.mat_id = mat_id;
        }
        m_elements.push_back(elem);
    }

    for (size_t e = base_elem_idx; e < m_elements.size(); ++e) {
        auto& elem = m_elements[e];
        const auto& mat_tb = m_material_tables[elem.mat_id];
        T cd = computeDilatationalWaveSpeed<T>(mat_tb);

        if (isTet4Element(elem)) {
            int n0 = elem.node_ids[0], n1 = elem.node_ids[1], n2 = elem.node_ids[2], n3 = elem.node_ids[3];
            T x_tet[4][3] = {
                {m_nodes[n0].x[0], m_nodes[n0].x[1], m_nodes[n0].x[2]},
                {m_nodes[n1].x[0], m_nodes[n1].x[1], m_nodes[n1].x[2]},
                {m_nodes[n2].x[0], m_nodes[n2].x[1], m_nodes[n2].x[2]},
                {m_nodes[n3].x[0], m_nodes[n3].x[1], m_nodes[n3].x[2]}
            };
            T v_signed = computeTet4SignedVolume(x_tet);
            if (v_signed < static_cast<T>(0.0f)) {
                std::swap(elem.node_ids[2], elem.node_ids[3]);
                elem.node_ids[4] = elem.node_ids[5] = elem.node_ids[6] = elem.node_ids[7] = elem.node_ids[3];
                std::swap(x_tet[2][0], x_tet[3][0]);
                std::swap(x_tet[2][1], x_tet[3][1]);
                std::swap(x_tet[2][2], x_tet[3][2]);
                v_signed = -v_signed;
            }
            elem.V0 = std::max(v_signed, static_cast<T>(1.0e-18f));
            elem.V = elem.V0;
            T L_e = computeTet4CharacteristicLength(x_tet, elem.V0);
            elem.dt0 = L_e / cd;
        } else {
            T x_nodes[8][3];
            for (int n = 0; n < 8; ++n) {
                int nid = elem.node_ids[n];
                x_nodes[n][0] = m_nodes[nid].x[0];
                x_nodes[n][1] = m_nodes[nid].x[1];
                x_nodes[n][2] = m_nodes[nid].x[2];
            }
            T B[6][24], detJ;
            computeHex8BMatrix(x_nodes, B, detJ);
            elem.V0 = std::abs(detJ) * static_cast<T>(8.0f);
            elem.V = elem.V0;
            T L_e = computeHex8CharacteristicLength(x_nodes, elem.V0);
            elem.dt0 = L_e / cd;
        }
    }
    ensureGaussPointHistory();

    m_surface_facets_dirty = true;
    computeLumpedMasses();
    extractBoundaryFacets();
    computeGlobalEnergy();
}

template <typename T>
void FEMSolver3D<T>::appendNodesAndElements(const std::vector<FEMNode3D<T>>& nodes, const std::vector<FEMElement3D<T>>& elements, const std::vector<MaterialTable3D>& materials) {
    if (m_nodes.empty() && m_elements.empty()) {
        setNodesAndElements(nodes, elements, materials);
        int max_pid = 1;
        for (const auto& el : m_elements) {
            if (el.part_id > max_pid) max_pid = el.part_id;
        }
        m_next_part_id = max_pid + 1;
        return;
    }

    int mat_offset = static_cast<int>(m_material_tables.size());
    if (materials.empty()) {
        MaterialTable3D def_mat{};
        m_material_tables.push_back(def_mat);
    } else {
        m_material_tables.insert(m_material_tables.end(), materials.begin(), materials.end());
    }

    int max_existing_pid = 0;
    for (const auto& el : m_elements) {
        if (el.part_id > max_existing_pid) max_existing_pid = el.part_id;
    }
    int part_offset = std::max(max_existing_pid, m_next_part_id - 1);

    int base_node_idx = static_cast<int>(m_nodes.size());
    int base_elem_idx = static_cast<int>(m_elements.size());

    m_nodes.insert(m_nodes.end(), nodes.begin(), nodes.end());
    for (size_t n = base_node_idx; n < m_nodes.size(); ++n) {
        m_nodes[n].x0[0] = m_nodes[n].x[0];
        m_nodes[n].x0[1] = m_nodes[n].x[1];
        m_nodes[n].x0[2] = m_nodes[n].x[2];
    }

    int max_new_pid = part_offset;
    for (auto elem : elements) {
        for (int n = 0; n < 8; ++n) {
            elem.node_ids[n] += base_node_idx;
        }
        int local_pid = (elem.part_id > 0) ? elem.part_id : 1;
        elem.part_id = part_offset + local_pid;
        if (elem.part_id > max_new_pid) max_new_pid = elem.part_id;

        int local_mid = (elem.mat_id >= 0) ? elem.mat_id : 0;
        elem.mat_id = std::clamp(mat_offset + local_mid, 0, static_cast<int>(m_material_tables.size()) - 1);
        m_elements.push_back(elem);
    }
    m_next_part_id = max_new_pid + 1;

    for (size_t e = base_elem_idx; e < m_elements.size(); ++e) {
        auto& elem = m_elements[e];
        const auto& mat_tb = m_material_tables[elem.mat_id];
        T cd = computeDilatationalWaveSpeed<T>(mat_tb);

        if (isTet4Element(elem)) {
            int n0 = elem.node_ids[0], n1 = elem.node_ids[1], n2 = elem.node_ids[2], n3 = elem.node_ids[3];
            T x_tet[4][3] = {
                {m_nodes[n0].x[0], m_nodes[n0].x[1], m_nodes[n0].x[2]},
                {m_nodes[n1].x[0], m_nodes[n1].x[1], m_nodes[n1].x[2]},
                {m_nodes[n2].x[0], m_nodes[n2].x[1], m_nodes[n2].x[2]},
                {m_nodes[n3].x[0], m_nodes[n3].x[1], m_nodes[n3].x[2]}
            };
            T v_signed = computeTet4SignedVolume(x_tet);
            if (v_signed < static_cast<T>(0.0f)) {
                std::swap(elem.node_ids[2], elem.node_ids[3]);
                elem.node_ids[4] = elem.node_ids[5] = elem.node_ids[6] = elem.node_ids[7] = elem.node_ids[3];
                std::swap(x_tet[2][0], x_tet[3][0]);
                std::swap(x_tet[2][1], x_tet[3][1]);
                std::swap(x_tet[2][2], x_tet[3][2]);
                v_signed = -v_signed;
            }
            elem.V0 = std::max(v_signed, static_cast<T>(1.0e-18f));
            elem.V = elem.V0;
            T L_e = computeTet4CharacteristicLength(x_tet, elem.V0);
            elem.dt0 = L_e / cd;
        } else {
            T x_nodes[8][3];
            for (int n = 0; n < 8; ++n) {
                int nid = elem.node_ids[n];
                x_nodes[n][0] = m_nodes[nid].x[0];
                x_nodes[n][1] = m_nodes[nid].x[1];
                x_nodes[n][2] = m_nodes[nid].x[2];
            }
            T B[6][24], detJ;
            computeHex8BMatrix(x_nodes, B, detJ);
            elem.V0 = std::abs(detJ) * static_cast<T>(8.0f);
            elem.V = elem.V0;
            T L_e = computeHex8CharacteristicLength(x_nodes, elem.V0);
            elem.dt0 = L_e / cd;
        }
    }
    ensureGaussPointHistory();

    m_surface_facets_dirty = true;
    computeLumpedMasses();
    extractBoundaryFacets();
    computeGlobalEnergy();
}

template <typename T>
int FEMSolver3D<T>::mergeCoincidentNodes(T tolerance) {
    if (m_nodes.size() < 2 || tolerance <= static_cast<T>(0.0f)) return 0;

    const T tol2 = tolerance * tolerance;
    const T inv_cell = static_cast<T>(1.0f) / std::max(tolerance * static_cast<T>(2.0f), static_cast<T>(1.0e-7f));

    struct GridKey {
        int64_t ix, iy, iz;
        bool operator==(const GridKey& o) const { return ix == o.ix && iy == o.iy && iz == o.iz; }
    };
    struct GridKeyHash {
        size_t operator()(const GridKey& k) const {
            size_t h = static_cast<size_t>(k.ix) * 73856093ULL;
            h ^= static_cast<size_t>(k.iy) * 19349663ULL;
            h ^= static_cast<size_t>(k.iz) * 83492791ULL;
            return h;
        }
    };

    std::unordered_map<GridKey, std::vector<int>, GridKeyHash> spatial_bins;
    std::vector<int> old_to_new(m_nodes.size(), -1);
    std::vector<FEMNode3D<T>> welded_nodes;
    welded_nodes.reserve(m_nodes.size());

    int merged_count = 0;
    for (size_t i = 0; i < m_nodes.size(); ++i) {
        const auto& nd = m_nodes[i];
        int64_t bx = static_cast<int64_t>(std::floor(nd.x[0] * inv_cell));
        int64_t by = static_cast<int64_t>(std::floor(nd.x[1] * inv_cell));
        int64_t bz = static_cast<int64_t>(std::floor(nd.x[2] * inv_cell));

        int matched_idx = -1;
        for (int64_t dz = -1; dz <= 1 && matched_idx < 0; ++dz) {
            for (int64_t dy = -1; dy <= 1 && matched_idx < 0; ++dy) {
                for (int64_t dx = -1; dx <= 1 && matched_idx < 0; ++dx) {
                    auto it = spatial_bins.find({bx + dx, by + dy, bz + dz});
                    if (it == spatial_bins.end()) continue;
                    for (int cand_idx : it->second) {
                        const auto& cn = welded_nodes[cand_idx];
                        T ddx = nd.x[0] - cn.x[0];
                        T ddy = nd.x[1] - cn.x[1];
                        T ddz = nd.x[2] - cn.x[2];
                        if (ddx * ddx + ddy * ddy + ddz * ddz <= tol2) {
                            matched_idx = cand_idx;
                            break;
                        }
                    }
                }
            }
        }

        if (matched_idx >= 0) {
            old_to_new[i] = matched_idx;
            for (int d = 0; d < 3; ++d) {
                if (nd.is_fixed[d]) welded_nodes[matched_idx].is_fixed[d] = true;
                if (nd.is_prescribed[d]) {
                    if (!welded_nodes[matched_idx].is_prescribed[d]) {
                        welded_nodes[matched_idx].v[d] = nd.v[d];
                    }
                    welded_nodes[matched_idx].is_prescribed[d] = true;
                } else if (!welded_nodes[matched_idx].is_prescribed[d] && !welded_nodes[matched_idx].is_fixed[d]) {
                    welded_nodes[matched_idx].v[d] = static_cast<T>(0.5) * (welded_nodes[matched_idx].v[d] + nd.v[d]);
                }
            }
            ++merged_count;
        } else {
            int new_idx = static_cast<int>(welded_nodes.size());
            welded_nodes.push_back(nd);
            old_to_new[i] = new_idx;
            spatial_bins[{bx, by, bz}].push_back(new_idx);
        }
    }

    if (merged_count == 0) return 0;

    m_nodes = std::move(welded_nodes);
    for (auto& elem : m_elements) {
        for (int n = 0; n < 8; ++n) {
            int old_id = elem.node_ids[n];
            if (old_id >= 0 && old_id < static_cast<int>(old_to_new.size())) {
                elem.node_ids[n] = old_to_new[old_id];
            }
        }
    }
    for (auto& tr : m_trusses) {
        for (int n = 0; n < 2; ++n) {
            int old_id = tr.node_ids[n];
            if (old_id >= 0 && old_id < static_cast<int>(old_to_new.size())) {
                tr.node_ids[n] = old_to_new[old_id];
            }
        }
    }
    for (auto& bm : m_beams) {
        for (int n = 0; n < 2; ++n) {
            int old_id = bm.node_ids[n];
            if (old_id >= 0 && old_id < static_cast<int>(old_to_new.size())) {
                bm.node_ids[n] = old_to_new[old_id];
            }
        }
    }
    if (!m_rot_nodes.empty()) {
        std::vector<FEMNodeRotationalState3D<T>> dedup_rot;
        dedup_rot.reserve(m_rot_nodes.size());
        std::vector<int> old_to_new_rot(m_rot_nodes.size(), -1);
        m_global_to_rot_node.assign(m_nodes.size(), -1);
        for (size_t r = 0; r < m_rot_nodes.size(); ++r) {
            int g_old = m_rot_nodes[r].global_node_id;
            int g_new = (g_old >= 0 && g_old < static_cast<int>(old_to_new.size())) ? old_to_new[g_old] : -1;
            if (g_new < 0 || g_new >= static_cast<int>(m_nodes.size())) continue;
            if (m_global_to_rot_node[g_new] < 0) {
                int new_r = static_cast<int>(dedup_rot.size());
                FEMNodeRotationalState3D<T> rn = m_rot_nodes[r];
                rn.global_node_id = g_new;
                dedup_rot.push_back(rn);
                m_global_to_rot_node[g_new] = new_r;
                old_to_new_rot[r] = new_r;
            } else {
                int new_r = m_global_to_rot_node[g_new];
                for (int c = 0; c < 3; ++c) {
                    if (m_rot_nodes[r].is_fixed[c]) dedup_rot[new_r].is_fixed[c] = true;
                }
                old_to_new_rot[r] = new_r;
            }
        }
        m_rot_nodes = std::move(dedup_rot);
        for (auto& bm : m_beams) {
            for (int k = 0; k < 2; ++k) {
                int old_r = bm.rot_node_ids[k];
                if (old_r >= 0 && old_r < static_cast<int>(old_to_new_rot.size())) {
                    bm.rot_node_ids[k] = old_to_new_rot[old_r];
                }
            }
        }
    }

    m_face_neighbors.clear();
    m_surface_facets_dirty = true;
    computeLumpedMasses();
    extractBoundaryFacets();
    computeGlobalEnergy();
    return merged_count;
}

template <typename T>
void FEMSolver3D<T>::addTruss(int n1, int n2, T area, const MaterialTable3D& mat, T failure_strain, int64_t lsdyna_id) {
    if (n1 < 0 || n1 >= static_cast<int>(m_nodes.size()) || n2 < 0 || n2 >= static_cast<int>(m_nodes.size()) || n1 == n2) {
        return;
    }
    MaterialTable3D truss_mat = mat;
    if (truss_mat.material_model == MPMMaterialModel::RHTConcrete ||
        truss_mat.material_model == MPMMaterialModel::KCConcrete ||
        truss_mat.material_model == MPMMaterialModel::CSCMConcrete) {
        truss_mat.youngs_modulus = 200.0e9f;
        truss_mat.yield_stress = 500.0e6f;
        truss_mat.hardening_modulus = 2.0e9f;
        truss_mat.poissons_ratio = 0.30f;
        truss_mat.density = 7850.0f;
        truss_mat.material_model = MPMMaterialModel::Hypoelastic;
        truss_mat.failure_strain = 0.20f;
    } else {
        if (truss_mat.youngs_modulus <= 0.0f) truss_mat.youngs_modulus = 200.0e9f;
        if (truss_mat.yield_stress <= 0.0f) truss_mat.yield_stress = 500.0e6f;
        if (truss_mat.density <= 0.0f) truss_mat.density = 7850.0f;
    }

    int mat_id = -1;
    for (size_t i = 0; i < m_material_tables.size(); ++i) {
        if (std::abs(m_material_tables[i].density - truss_mat.density) < 1.0f &&
            std::abs(m_material_tables[i].youngs_modulus - truss_mat.youngs_modulus) < 1.0e6f &&
            std::abs(m_material_tables[i].yield_stress - truss_mat.yield_stress) < 1.0e5f) {
            mat_id = static_cast<int>(i);
            break;
        }
    }
    if (mat_id < 0) {
        mat_id = static_cast<int>(m_material_tables.size());
        m_material_tables.push_back(truss_mat);
    }
    int part_id = m_next_part_id++;

    T dx = m_nodes[n2].x[0] - m_nodes[n1].x[0];
    T dy = m_nodes[n2].x[1] - m_nodes[n1].x[1];
    T dz = m_nodes[n2].x[2] - m_nodes[n1].x[2];
    T L0 = std::sqrt(dx*dx + dy*dy + dz*dz);

    FEMTrussElement3D<T> truss{};
    truss.node_ids[0] = n1;
    truss.node_ids[1] = n2;
    truss.A = area > static_cast<T>(0.0f) ? area : static_cast<T>(1.13097e-4f);
    truss.L0 = L0;
    truss.eps_p = static_cast<T>(0.0f);
    truss.ep_bar = static_cast<T>(0.0f);
    truss.failure_strain = failure_strain > static_cast<T>(0.0f) ? failure_strain : static_cast<T>(0.20f);
    truss.mat_id = mat_id;
    truss.part_id = part_id;
    truss.lsdyna_id = lsdyna_id;

    m_trusses.push_back(truss);
    T truss_density = (mat_id >= 0 && mat_id < static_cast<int>(m_material_tables.size()))
                        ? static_cast<T>(m_material_tables[mat_id].density)
                        : static_cast<T>(7850.0f);
    T half_truss_mass = truss_density * truss.A * L0 * static_cast<T>(0.5f);
    m_nodes[n1].m += half_truss_mass;
    m_nodes[n2].m += half_truss_mass;
}

template <typename T>
void FEMSolver3D<T>::addBeam3D(int n1, int n2, T diameter, const MaterialTable3D& mat, T failure_strain, int64_t lsdyna_id) {
    if (n1 < 0 || n1 >= static_cast<int>(m_nodes.size()) || n2 < 0 || n2 >= static_cast<int>(m_nodes.size()) || n1 == n2) {
        return;
    }
    MaterialTable3D beam_mat = mat;
    if (beam_mat.material_model == MPMMaterialModel::RHTConcrete ||
        beam_mat.material_model == MPMMaterialModel::KCConcrete ||
        beam_mat.material_model == MPMMaterialModel::CSCMConcrete) {
        beam_mat.youngs_modulus = 200.0e9f;
        beam_mat.yield_stress = 500.0e6f;
        beam_mat.hardening_modulus = 2.0e9f;
        beam_mat.poissons_ratio = 0.30f;
        beam_mat.density = 7850.0f;
        beam_mat.material_model = MPMMaterialModel::Hypoelastic;
        beam_mat.failure_strain = 0.20f;
    } else {
        if (beam_mat.youngs_modulus <= 0.0f) beam_mat.youngs_modulus = 200.0e9f;
        if (beam_mat.yield_stress <= 0.0f) beam_mat.yield_stress = 500.0e6f;
        if (beam_mat.density <= 0.0f) beam_mat.density = 7850.0f;
    }

    int mat_id = -1;
    for (size_t i = 0; i < m_material_tables.size(); ++i) {
        if (std::abs(m_material_tables[i].density - beam_mat.density) < 1.0f &&
            std::abs(m_material_tables[i].youngs_modulus - beam_mat.youngs_modulus) < 1.0e6f &&
            std::abs(m_material_tables[i].yield_stress - beam_mat.yield_stress) < 1.0e5f) {
            mat_id = static_cast<int>(i);
            break;
        }
    }
    if (mat_id < 0) {
        mat_id = static_cast<int>(m_material_tables.size());
        m_material_tables.push_back(beam_mat);
    }
    int part_id = m_next_part_id++;

    T d = diameter > static_cast<T>(0.0f) ? diameter : static_cast<T>(0.012f);
    T A = static_cast<T>(M_PI) * (d * d) * static_cast<T>(0.25f);
    T I_val = static_cast<T>(M_PI) * (d * d * d * d) / static_cast<T>(64.0f);
    T J_val = static_cast<T>(2.0f) * I_val;
    T Zp_val = (d * d * d) / static_cast<T>(6.0f);

    T dx = m_nodes[n2].x[0] - m_nodes[n1].x[0];
    T dy = m_nodes[n2].x[1] - m_nodes[n1].x[1];
    T dz = m_nodes[n2].x[2] - m_nodes[n1].x[2];
    T L0 = std::sqrt(dx*dx + dy*dy + dz*dz);
    if (L0 < static_cast<T>(1.0e-12f)) return;

    auto getOrCreateRotNode = [this](int global_node) -> int {
        if (global_node < 0 || global_node >= static_cast<int>(m_nodes.size())) return -1;
        if (m_global_to_rot_node.size() < m_nodes.size()) {
            m_global_to_rot_node.assign(m_nodes.size(), -1);
        }
        int existing = m_global_to_rot_node[global_node];
        if (existing >= 0 && existing < static_cast<int>(m_rot_nodes.size())) {
            return existing;
        }
        FEMNodeRotationalState3D<T> rnode{};
        rnode.global_node_id = global_node;
        int new_idx = static_cast<int>(m_rot_nodes.size());
        m_rot_nodes.push_back(rnode);
        m_global_to_rot_node[global_node] = new_idx;
        return new_idx;
    };

    int rot1 = getOrCreateRotNode(n1);
    int rot2 = getOrCreateRotNode(n2);

    FEMBeam3DElement<T> beam{};
    beam.node_ids[0] = n1;
    beam.node_ids[1] = n2;
    beam.rot_node_ids[0] = rot1;
    beam.rot_node_ids[1] = rot2;
    beam.d = d;
    beam.A = A;
    beam.I2 = I_val;
    beam.I3 = I_val;
    beam.J = J_val;
    beam.Zp = Zp_val;
    beam.L0 = L0;
    beam.failure_strain = failure_strain > static_cast<T>(0.0f) ? failure_strain : static_cast<T>(0.20f);
    beam.mat_id = mat_id;
    beam.part_id = part_id;
    beam.lsdyna_id = lsdyna_id;

    T invL = static_cast<T>(1.0f) / L0;
    T e1[3] = { dx * invL, dy * invL, dz * invL };

    T v_ref[3] = { static_cast<T>(0.0f), static_cast<T>(1.0f), static_cast<T>(0.0f) };
    if (std::abs(e1[1]) > static_cast<T>(0.90f)) {
        v_ref[0] = static_cast<T>(1.0f);
        v_ref[1] = static_cast<T>(0.0f);
        v_ref[2] = static_cast<T>(0.0f);
    }

    T e3_raw[3] = {
        e1[1] * v_ref[2] - e1[2] * v_ref[1],
        e1[2] * v_ref[0] - e1[0] * v_ref[2],
        e1[0] * v_ref[1] - e1[1] * v_ref[0]
    };
    T norm_e3 = std::sqrt(e3_raw[0]*e3_raw[0] + e3_raw[1]*e3_raw[1] + e3_raw[2]*e3_raw[2]);
    if (norm_e3 < static_cast<T>(1.0e-12f)) norm_e3 = static_cast<T>(1.0f);
    beam.e3[0] = e3_raw[0] / norm_e3;
    beam.e3[1] = e3_raw[1] / norm_e3;
    beam.e3[2] = e3_raw[2] / norm_e3;

    beam.e2[0] = beam.e3[1] * e1[2] - beam.e3[2] * e1[1];
    beam.e2[1] = beam.e3[2] * e1[0] - beam.e3[0] * e1[2];
    beam.e2[2] = beam.e3[0] * e1[1] - beam.e3[1] * e1[0];

    m_beams.push_back(beam);

    T beam_density = (mat_id >= 0 && mat_id < static_cast<int>(m_material_tables.size()))
                        ? static_cast<T>(m_material_tables[mat_id].density)
                        : static_cast<T>(7850.0f);
    T half_beam_mass = beam_density * beam.A * L0 * static_cast<T>(0.5f);
    m_nodes[n1].m += half_beam_mass;
    m_nodes[n2].m += half_beam_mass;

    T I_rot_half = static_cast<T>(0.5f) * beam_density * ( (beam.A * beam.L0 * beam.L0 * beam.L0) / static_cast<T>(12.0f) + beam.I2 * beam.L0 );
    if (rot1 >= 0 && rot1 < static_cast<int>(m_rot_nodes.size())) {
        m_rot_nodes[rot1].I_rot += I_rot_half;
    }
    if (rot2 >= 0 && rot2 < static_cast<int>(m_rot_nodes.size())) {
        m_rot_nodes[rot2].I_rot += I_rot_half;
    }
}

template <typename T>
void FEMSolver3D<T>::computeTrussForces1D(T dt) {
    (void)dt;
    if (m_trusses.empty()) return;

#ifdef _OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (int e = 0; e < static_cast<int>(m_trusses.size()); ++e) {
        auto& truss = m_trusses[e];
        if (truss.is_eroded || truss.L0 <= static_cast<T>(0.0f)) continue;

        int n1 = truss.node_ids[0];
        int n2 = truss.node_ids[1];

        T dx = m_nodes[n2].x[0] - m_nodes[n1].x[0];
        T dy = m_nodes[n2].x[1] - m_nodes[n1].x[1];
        T dz = m_nodes[n2].x[2] - m_nodes[n1].x[2];
        T L = std::sqrt(dx*dx + dy*dy + dz*dz);
        if (L < static_cast<T>(1.0e-12f)) continue;

        T invL = static_cast<T>(1.0f) / L;
        T e1[3] = { dx * invL, dy * invL, dz * invL };

        T eps = (L - truss.L0) / truss.L0;
        T dvx = m_nodes[n2].v[0] - m_nodes[n1].v[0];
        T dvy = m_nodes[n2].v[1] - m_nodes[n1].v[1];
        T dvz = m_nodes[n2].v[2] - m_nodes[n1].v[2];
        T axial_edot = (dvx * e1[0] + dvy * e1[1] + dvz * e1[2]) * invL;

        const auto& mat = m_material_tables[truss.mat_id];
        T sigma = static_cast<T>(0.0f);
        T current_yield = static_cast<T>(0.0f);
        bool eroded_truss = false;
        evaluateFEMAxialPlasticity<T>(
            mat, eps, axial_edot, static_cast<T>(293.0f),
            truss.eps_p, truss.ep_bar, sigma, current_yield,
            truss.failure_strain, eroded_truss);
        if (eroded_truss) {
            truss.sigma = static_cast<T>(0.0f);
            truss.is_eroded = true;
            continue;
        }
        truss.sigma = sigma;

        T N = sigma * truss.A;
        T fx = N * e1[0];
        T fy = N * e1[1];
        T fz = N * e1[2];

#ifdef _OPENMP
        #pragma omp atomic
        m_nodes[n2].f_int[0] += fx;
        #pragma omp atomic
        m_nodes[n2].f_int[1] += fy;
        #pragma omp atomic
        m_nodes[n2].f_int[2] += fz;

        #pragma omp atomic
        m_nodes[n1].f_int[0] -= fx;
        #pragma omp atomic
        m_nodes[n1].f_int[1] -= fy;
        #pragma omp atomic
        m_nodes[n1].f_int[2] -= fz;
#else
        m_nodes[n2].f_int[0] += fx;
        m_nodes[n2].f_int[1] += fy;
        m_nodes[n2].f_int[2] += fz;

        m_nodes[n1].f_int[0] -= fx;
        m_nodes[n1].f_int[1] -= fy;
        m_nodes[n1].f_int[2] -= fz;
#endif
    }
}

template <typename T>
void FEMSolver3D<T>::computeBeamForces3D(T dt) {
    if (m_beams.empty()) return;

    for (auto& rnode : m_rot_nodes) {
        rnode.m_int[0] = static_cast<T>(0.0f);
        rnode.m_int[1] = static_cast<T>(0.0f);
        rnode.m_int[2] = static_cast<T>(0.0f);
    }

#ifdef _OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (int e = 0; e < static_cast<int>(m_beams.size()); ++e) {
        auto& beam = m_beams[e];
        if (beam.is_eroded || beam.L0 <= static_cast<T>(0.0f)) continue;

        int n1 = beam.node_ids[0];
        int n2 = beam.node_ids[1];
        int r1 = beam.rot_node_ids[0];
        int r2 = beam.rot_node_ids[1];

        T dx = m_nodes[n2].x[0] - m_nodes[n1].x[0];
        T dy = m_nodes[n2].x[1] - m_nodes[n1].x[1];
        T dz = m_nodes[n2].x[2] - m_nodes[n1].x[2];
        T L = std::sqrt(dx*dx + dy*dy + dz*dz);
        if (L < static_cast<T>(1.0e-12f)) continue;

        T invL = static_cast<T>(1.0f) / L;
        T e1[3] = { dx * invL, dy * invL, dz * invL };

        T w1[3] = { static_cast<T>(0.0f), static_cast<T>(0.0f), static_cast<T>(0.0f) };
        T w2[3] = { static_cast<T>(0.0f), static_cast<T>(0.0f), static_cast<T>(0.0f) };
        if (r1 >= 0 && r1 < static_cast<int>(m_rot_nodes.size())) {
            w1[0] = m_rot_nodes[r1].omega[0];
            w1[1] = m_rot_nodes[r1].omega[1];
            w1[2] = m_rot_nodes[r1].omega[2];
        }
        if (r2 >= 0 && r2 < static_cast<int>(m_rot_nodes.size())) {
            w2[0] = m_rot_nodes[r2].omega[0];
            w2[1] = m_rot_nodes[r2].omega[1];
            w2[2] = m_rot_nodes[r2].omega[2];
        }

        // Co-rotate cross-section triad (beam.e2, beam.e3) with current axis e1 and axial twist
        T e1_old[3] = {
            beam.e2[1]*beam.e3[2] - beam.e2[2]*beam.e3[1],
            beam.e2[2]*beam.e3[0] - beam.e2[0]*beam.e3[2],
            beam.e2[0]*beam.e3[1] - beam.e2[1]*beam.e3[0]
        };
        T norm_e1_old = std::sqrt(e1_old[0]*e1_old[0] + e1_old[1]*e1_old[1] + e1_old[2]*e1_old[2]);
        if (norm_e1_old > static_cast<T>(1.0e-12f)) {
            e1_old[0] /= norm_e1_old;
            e1_old[1] /= norm_e1_old;
            e1_old[2] /= norm_e1_old;
        } else {
            e1_old[0] = e1[0]; e1_old[1] = e1[1]; e1_old[2] = e1[2];
        }
        T c_rot = e1_old[0]*e1[0] + e1_old[1]*e1[1] + e1_old[2]*e1[2];
        T rot_axis[3] = {
            e1_old[1]*e1[2] - e1_old[2]*e1[1],
            e1_old[2]*e1[0] - e1_old[0]*e1[2],
            e1_old[0]*e1[1] - e1_old[1]*e1[0]
        };
        T e2_rot[3] = { beam.e2[0], beam.e2[1], beam.e2[2] };
        if (static_cast<T>(1.0f) + c_rot > static_cast<T>(1.0e-12f)) {
            T ax_x_e2[3] = {
                rot_axis[1]*beam.e2[2] - rot_axis[2]*beam.e2[1],
                rot_axis[2]*beam.e2[0] - rot_axis[0]*beam.e2[2],
                rot_axis[0]*beam.e2[1] - rot_axis[1]*beam.e2[0]
            };
            T ax_x_ax_e2[3] = {
                rot_axis[1]*ax_x_e2[2] - rot_axis[2]*ax_x_e2[1],
                rot_axis[2]*ax_x_e2[0] - rot_axis[0]*ax_x_e2[2],
                rot_axis[0]*ax_x_e2[1] - rot_axis[1]*ax_x_e2[0]
            };
            T inv_1pc = static_cast<T>(1.0f) / (static_cast<T>(1.0f) + c_rot);
            e2_rot[0] = beam.e2[0] + ax_x_e2[0] + ax_x_ax_e2[0] * inv_1pc;
            e2_rot[1] = beam.e2[1] + ax_x_e2[1] + ax_x_ax_e2[1] * inv_1pc;
            e2_rot[2] = beam.e2[2] + ax_x_e2[2] + ax_x_ax_e2[2] * inv_1pc;
        }
        T dtheta_twist = static_cast<T>(0.5f) * ((w1[0] + w2[0])*e1[0] + (w1[1] + w2[1])*e1[1] + (w1[2] + w2[2])*e1[2]) * dt;
        if (std::abs(dtheta_twist) > static_cast<T>(1.0e-12f)) {
            T c_tw = std::cos(dtheta_twist);
            T s_tw = std::sin(dtheta_twist);
            T e1_x_e2[3] = {
                e1[1]*e2_rot[2] - e1[2]*e2_rot[1],
                e1[2]*e2_rot[0] - e1[0]*e2_rot[2],
                e1[0]*e2_rot[1] - e1[1]*e2_rot[0]
            };
            e2_rot[0] = c_tw * e2_rot[0] + s_tw * e1_x_e2[0];
            e2_rot[1] = c_tw * e2_rot[1] + s_tw * e1_x_e2[1];
            e2_rot[2] = c_tw * e2_rot[2] + s_tw * e1_x_e2[2];
        }
        // Re-orthonormalize e1, e2, e3
        T dot_e2_e1 = e2_rot[0]*e1[0] + e2_rot[1]*e1[1] + e2_rot[2]*e1[2];
        e2_rot[0] -= dot_e2_e1 * e1[0];
        e2_rot[1] -= dot_e2_e1 * e1[1];
        e2_rot[2] -= dot_e2_e1 * e1[2];
        T norm_e2 = std::sqrt(e2_rot[0]*e2_rot[0] + e2_rot[1]*e2_rot[1] + e2_rot[2]*e2_rot[2]);
        if (norm_e2 > static_cast<T>(1.0e-12f)) {
            beam.e2[0] = e2_rot[0] / norm_e2;
            beam.e2[1] = e2_rot[1] / norm_e2;
            beam.e2[2] = e2_rot[2] / norm_e2;
        }
        T e3_new[3] = {
            e1[1]*beam.e2[2] - e1[2]*beam.e2[1],
            e1[2]*beam.e2[0] - e1[0]*beam.e2[2],
            e1[0]*beam.e2[1] - e1[1]*beam.e2[0]
        };
        T norm_e3 = std::sqrt(e3_new[0]*e3_new[0] + e3_new[1]*e3_new[1] + e3_new[2]*e3_new[2]);
        if (norm_e3 > static_cast<T>(1.0e-12f)) {
            beam.e3[0] = e3_new[0] / norm_e3;
            beam.e3[1] = e3_new[1] / norm_e3;
            beam.e3[2] = e3_new[2] / norm_e3;
        }

        T eps = (L - beam.L0) / beam.L0;
        T dv[3] = { m_nodes[n2].v[0] - m_nodes[n1].v[0], m_nodes[n2].v[1] - m_nodes[n1].v[1], m_nodes[n2].v[2] - m_nodes[n1].v[2] };
        T axial_edot = (dv[0]*e1[0] + dv[1]*e1[1] + dv[2]*e1[2]) * invL;

        const auto& mat = m_material_tables[beam.mat_id];
        T E = static_cast<T>(mat.youngs_modulus > 0.0f ? mat.youngs_modulus : 200.0e9f);
        T nu = static_cast<T>(mat.poissons_ratio > 0.0f ? mat.poissons_ratio : 0.30f);
        T G = E / (static_cast<T>(2.0f) * (static_cast<T>(1.0f) + nu));

        T sigma = static_cast<T>(0.0f);
        T current_yield = static_cast<T>(0.0f);
        bool eroded_beam = false;
        evaluateFEMAxialPlasticity<T>(
            mat, eps, axial_edot, static_cast<T>(293.0f),
            beam.eps_p, beam.ep_bar, sigma, current_yield,
            beam.failure_strain, eroded_beam);
        if (eroded_beam) {
            beam.is_eroded = true;
            beam.N = static_cast<T>(0.0f);
            beam.V2 = static_cast<T>(0.0f);
            beam.V3 = static_cast<T>(0.0f);
            beam.M2 = static_cast<T>(0.0f);
            beam.M3 = static_cast<T>(0.0f);
            beam.T_tor = static_cast<T>(0.0f);
            continue;
        }
        T N = sigma * beam.A;

        T dw[3] = { w2[0] - w1[0], w2[1] - w1[1], w2[2] - w1[2] };
        T dot_kappa2 = (dw[0]*beam.e2[0] + dw[1]*beam.e2[1] + dw[2]*beam.e2[2]) * invL;
        T dot_kappa3 = (dw[0]*beam.e3[0] + dw[1]*beam.e3[1] + dw[2]*beam.e3[2]) * invL;
        T dot_kappa_tor = (dw[0]*e1[0] + dw[1]*e1[1] + dw[2]*e1[2]) * invL;

        beam.kappa2 += dot_kappa2 * dt;
        beam.kappa3 += dot_kappa3 * dt;
        beam.kappa_tor += dot_kappa_tor * dt;

        T omega_rigid[3] = {
            (e1[1]*dv[2] - e1[2]*dv[1]) * invL,
            (e1[2]*dv[0] - e1[0]*dv[2]) * invL,
            (e1[0]*dv[1] - e1[1]*dv[0]) * invL
        };
        T w_avg[3] = {
            static_cast<T>(0.5f) * (w1[0] + w2[0]),
            static_cast<T>(0.5f) * (w1[1] + w2[1]),
            static_cast<T>(0.5f) * (w1[2] + w2[2])
        };
        T dot_gamma12 = 0.0f;
        T dot_gamma13 = 0.0f;
        T V2 = 0.0f;
        T V3 = 0.0f;

        if (r1 >= 0 && r1 < static_cast<int>(m_rot_nodes.size()) && r2 >= 0 && r2 < static_cast<int>(m_rot_nodes.size())) {
            T w_rel[3] = { w_avg[0] - omega_rigid[0], w_avg[1] - omega_rigid[1], w_avg[2] - omega_rigid[2] };
            dot_gamma12 = -(w_rel[0]*beam.e3[0] + w_rel[1]*beam.e3[1] + w_rel[2]*beam.e3[2]);
            dot_gamma13 =  (w_rel[0]*beam.e2[0] + w_rel[1]*beam.e2[1] + w_rel[2]*beam.e2[2]);
            beam.gamma12 += dot_gamma12 * dt;
            beam.gamma13 += dot_gamma13 * dt;
            T kappa_shear = static_cast<T>(0.90f);
            V2 = kappa_shear * G * beam.A * beam.gamma12;
            V3 = kappa_shear * G * beam.A * beam.gamma13;
        }

        T M2 = E * beam.I2 * beam.kappa2;
        T M3 = E * beam.I3 * beam.kappa3;
        T M_res = std::sqrt(M2*M2 + M3*M3);
        T Mp = beam.Zp * current_yield;
        if (M_res > Mp && M_res > static_cast<T>(1.0e-12f)) {
            T scale_m = Mp / M_res;
            T kappa_res = std::sqrt(beam.kappa2*beam.kappa2 + beam.kappa3*beam.kappa3);
            M2 *= scale_m;
            M3 *= scale_m;
            beam.kappa2 *= scale_m;
            beam.kappa3 *= scale_m;
            if (beam.d > static_cast<T>(0.0f)) {
                beam.ep_bar += (static_cast<T>(1.0f) - scale_m) * kappa_res * static_cast<T>(0.5f) * beam.d;
                T fail_lim = (mat.enable_strain_erosion && mat.erosion_strain > 0.0f)
                    ? static_cast<T>(mat.erosion_strain)
                    : (mat.failure_strain > 0.0f ? static_cast<T>(mat.failure_strain) : beam.failure_strain);
                if (fail_lim > static_cast<T>(0.0f) && beam.ep_bar >= fail_lim) {
                    beam.is_eroded = true;
                    beam.N = static_cast<T>(0.0f);
                    beam.V2 = static_cast<T>(0.0f);
                    beam.V3 = static_cast<T>(0.0f);
                    beam.M2 = static_cast<T>(0.0f);
                    beam.M3 = static_cast<T>(0.0f);
                    beam.T_tor = static_cast<T>(0.0f);
                    continue;
                }
            }
        }

        T T_tor = G * beam.J * beam.kappa_tor;

        beam.N = N;
        beam.V2 = V2;
        beam.V3 = V3;
        beam.M2 = M2;
        beam.M3 = M3;
        beam.T_tor = T_tor;

        T f2_x = beam.N * e1[0] + beam.V2 * beam.e2[0] + beam.V3 * beam.e3[0];
        T f2_y = beam.N * e1[1] + beam.V2 * beam.e2[1] + beam.V3 * beam.e3[1];
        T f2_z = beam.N * e1[2] + beam.V2 * beam.e2[2] + beam.V3 * beam.e3[2];

#ifdef _OPENMP
        #pragma omp atomic
        m_nodes[n2].f_int[0] += f2_x;
        #pragma omp atomic
        m_nodes[n2].f_int[1] += f2_y;
        #pragma omp atomic
        m_nodes[n2].f_int[2] += f2_z;

        #pragma omp atomic
        m_nodes[n1].f_int[0] -= f2_x;
        #pragma omp atomic
        m_nodes[n1].f_int[1] -= f2_y;
        #pragma omp atomic
        m_nodes[n1].f_int[2] -= f2_z;
#else
        m_nodes[n2].f_int[0] += f2_x;
        m_nodes[n2].f_int[1] += f2_y;
        m_nodes[n2].f_int[2] += f2_z;

        m_nodes[n1].f_int[0] -= f2_x;
        m_nodes[n1].f_int[1] -= f2_y;
        m_nodes[n1].f_int[2] -= f2_z;
#endif

        T half_L = static_cast<T>(0.5f) * L;
        T V_cross[3] = {
            V3 * beam.e2[0] - V2 * beam.e3[0],
            V3 * beam.e2[1] - V2 * beam.e3[1],
            V3 * beam.e2[2] - V2 * beam.e3[2]
        };

        T m2_x = T_tor * e1[0] + M2 * beam.e2[0] + M3 * beam.e3[0] + half_L * V_cross[0];
        T m2_y = T_tor * e1[1] + M2 * beam.e2[1] + M3 * beam.e3[1] + half_L * V_cross[1];
        T m2_z = T_tor * e1[2] + M2 * beam.e2[2] + M3 * beam.e3[2] + half_L * V_cross[2];

        T m1_x = -T_tor * e1[0] - M2 * beam.e2[0] - M3 * beam.e3[0] + half_L * V_cross[0];
        T m1_y = -T_tor * e1[1] - M2 * beam.e2[1] - M3 * beam.e3[1] + half_L * V_cross[1];
        T m1_z = -T_tor * e1[2] - M2 * beam.e2[2] - M3 * beam.e3[2] + half_L * V_cross[2];

        if (r2 >= 0 && r2 < static_cast<int>(m_rot_nodes.size())) {
#ifdef _OPENMP
            #pragma omp atomic
            m_rot_nodes[r2].m_int[0] += m2_x;
            #pragma omp atomic
            m_rot_nodes[r2].m_int[1] += m2_y;
            #pragma omp atomic
            m_rot_nodes[r2].m_int[2] += m2_z;
#else
            m_rot_nodes[r2].m_int[0] += m2_x;
            m_rot_nodes[r2].m_int[1] += m2_y;
            m_rot_nodes[r2].m_int[2] += m2_z;
#endif
        }

        if (r1 >= 0 && r1 < static_cast<int>(m_rot_nodes.size())) {
#ifdef _OPENMP
            #pragma omp atomic
            m_rot_nodes[r1].m_int[0] += m1_x;
            #pragma omp atomic
            m_rot_nodes[r1].m_int[1] += m1_y;
            #pragma omp atomic
            m_rot_nodes[r1].m_int[2] += m1_z;
#else
            m_rot_nodes[r1].m_int[0] += m1_x;
            m_rot_nodes[r1].m_int[1] += m1_y;
            m_rot_nodes[r1].m_int[2] += m1_z;
#endif
        }
    }
}

template <typename T>
void FEMSolver3D<T>::updateRotationalKinematicsCentralDifference(T dt) {
    if (m_rot_nodes.empty()) return;

#ifdef _OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (int i = 0; i < static_cast<int>(m_rot_nodes.size()); ++i) {
        auto& rnode = m_rot_nodes[i];
        if (rnode.I_rot <= static_cast<T>(1.0e-12f)) continue;

        for (int c = 0; c < 3; ++c) {
            if (rnode.is_fixed[c]) {
                rnode.omega[c] = static_cast<T>(0.0f);
                rnode.alpha[c] = static_cast<T>(0.0f);
                continue;
            }
            T m_net = rnode.m_ext[c] - rnode.m_int[c];
            rnode.alpha[c] = m_net / rnode.I_rot;
            rnode.omega[c] += static_cast<T>(0.5f) * rnode.alpha[c] * dt;
        }
    }
}

template <typename T>
void FEMSolver3D<T>::computeLumpedMasses() {
    m_max_nodes_capacity = std::max(m_max_nodes_capacity, m_nodes.size() + 4 * m_elements.size());
    m_nodes.reserve(m_max_nodes_capacity);
    m_nodal_vol_cur.resize(m_max_nodes_capacity, static_cast<T>(0.0f));
    m_nodal_vol_ref.resize(m_max_nodes_capacity, static_cast<T>(0.0f));
    m_nodal_dvol_dt.resize(m_max_nodes_capacity, static_cast<T>(0.0f));
    m_node_elem_ref_count.assign(m_max_nodes_capacity, 0);

    for (auto& node : m_nodes) {
        node.m = static_cast<T>(0.0f);
    }
    for (auto& rnode : m_rot_nodes) {
        rnode.I_rot = static_cast<T>(0.0f);
    }

    for (const auto& elem : m_elements) {
        if (elem.is_eroded) continue;
        T density = (elem.mat_id >= 0 && elem.mat_id < static_cast<int>(m_material_tables.size()))
                    ? static_cast<T>(m_material_tables[elem.mat_id].density)
                    : static_cast<T>(7850.0f);
        T elem_mass = density * elem.V0;
        if (isTet4Element(elem)) {
            T node_mass = elem_mass * static_cast<T>(0.25f);
            for (int n = 0; n < 4; ++n) {
                int nid = elem.node_ids[n];
                m_nodes[nid].m += node_mass;
                if (nid >= 0 && nid < static_cast<int>(m_node_elem_ref_count.size())) {
                    m_node_elem_ref_count[nid]++;
                }
            }
        } else {
            T node_mass = elem_mass / static_cast<T>(8.0f);
            for (int n = 0; n < 8; ++n) {
                int nid = elem.node_ids[n];
                m_nodes[nid].m += node_mass;
                if (nid >= 0 && nid < static_cast<int>(m_node_elem_ref_count.size())) {
                    m_node_elem_ref_count[nid]++;
                }
            }
        }
    }

    for (const auto& truss : m_trusses) {
        if (truss.is_eroded || truss.L0 <= static_cast<T>(0.0f)) continue;
        T density = (truss.mat_id >= 0 && truss.mat_id < static_cast<int>(m_material_tables.size()))
                    ? static_cast<T>(m_material_tables[truss.mat_id].density)
                    : static_cast<T>(7850.0f);
        T truss_mass = density * truss.A * truss.L0;
        T half_mass = truss_mass * static_cast<T>(0.5f);
        m_nodes[truss.node_ids[0]].m += half_mass;
        m_nodes[truss.node_ids[1]].m += half_mass;
    }

    for (const auto& beam : m_beams) {
        if (beam.is_eroded || beam.L0 <= static_cast<T>(0.0f)) continue;
        T density = (beam.mat_id >= 0 && beam.mat_id < static_cast<int>(m_material_tables.size()))
                    ? static_cast<T>(m_material_tables[beam.mat_id].density)
                    : static_cast<T>(7850.0f);
        T beam_mass = density * beam.A * beam.L0;
        T half_mass = beam_mass * static_cast<T>(0.5f);
        m_nodes[beam.node_ids[0]].m += half_mass;
        m_nodes[beam.node_ids[1]].m += half_mass;

        T I_rot_half = static_cast<T>(0.5f) * density * ( (beam.A * beam.L0 * beam.L0 * beam.L0) / static_cast<T>(12.0f) + beam.I2 * beam.L0 );
        if (beam.rot_node_ids[0] >= 0 && beam.rot_node_ids[0] < static_cast<int>(m_rot_nodes.size())) {
            m_rot_nodes[beam.rot_node_ids[0]].I_rot += I_rot_half;
        }
        if (beam.rot_node_ids[1] >= 0 && beam.rot_node_ids[1] < static_cast<int>(m_rot_nodes.size())) {
            m_rot_nodes[beam.rot_node_ids[1]].I_rot += I_rot_half;
        }
    }
}

template <typename T>
void FEMSolver3D<T>::computeHex8BMatrix(const T x_nodes[8][3], T B[6][24], T& detJ) const {
    std::memset(B, 0, sizeof(T) * 6 * 24);

    // Evaluate shape function derivatives at center (xi=0, eta=0, zeta=0)
    T dN_dxi[8][3];
    for (int i = 0; i < 8; ++i) {
        dN_dxi[i][0] = 0.125f * HEX8_XI[i][0];
        dN_dxi[i][1] = 0.125f * HEX8_XI[i][1];
        dN_dxi[i][2] = 0.125f * HEX8_XI[i][2];
    }

    // Subtract element centroid to preserve 24-bit floating point precision in Jacobian
    T x_center[3] = {0.0f, 0.0f, 0.0f};
    for (int n = 0; n < 8; ++n) {
        x_center[0] += x_nodes[n][0];
        x_center[1] += x_nodes[n][1];
        x_center[2] += x_nodes[n][2];
    }
    x_center[0] *= static_cast<T>(0.125f);
    x_center[1] *= static_cast<T>(0.125f);
    x_center[2] *= static_cast<T>(0.125f);

    T x_rel[8][3];
    for (int n = 0; n < 8; ++n) {
        x_rel[n][0] = x_nodes[n][0] - x_center[0];
        x_rel[n][1] = x_nodes[n][1] - x_center[1];
        x_rel[n][2] = x_nodes[n][2] - x_center[2];
    }

    // Compute Jacobian matrix J (3x3)
    T J[3][3] = {{0.0f}};
    for (int i = 0; i < 8; ++i) {
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) {
                J[r][c] += dN_dxi[i][r] * x_rel[i][c];
            }
        }
    }

    // Determinant of J
    detJ = J[0][0] * (J[1][1]*J[2][2] - J[1][2]*J[2][1])
         - J[0][1] * (J[1][0]*J[2][2] - J[1][2]*J[2][0])
         + J[0][2] * (J[1][0]*J[2][1] - J[1][1]*J[2][0]);

    T invDetJ = static_cast<T>(0.0f);
    if (std::abs(detJ) > static_cast<T>(1.0e-15f)) {
        invDetJ = static_cast<T>(1.0f) / detJ;
    }

    // Inverse Jacobian J_inv (3x3)
    T J_inv[3][3];
    J_inv[0][0] = (J[1][1]*J[2][2] - J[1][2]*J[2][1]) * invDetJ;
    J_inv[0][1] = (J[0][2]*J[2][1] - J[0][1]*J[2][2]) * invDetJ;
    J_inv[0][2] = (J[0][1]*J[1][2] - J[0][2]*J[1][1]) * invDetJ;

    J_inv[1][0] = (J[1][2]*J[2][0] - J[1][0]*J[2][2]) * invDetJ;
    J_inv[1][1] = (J[0][0]*J[2][2] - J[0][2]*J[2][0]) * invDetJ;
    J_inv[1][2] = (J[0][2]*J[1][0] - J[0][0]*J[1][2]) * invDetJ;

    J_inv[2][0] = (J[1][0]*J[2][1] - J[1][1]*J[2][0]) * invDetJ;
    J_inv[2][1] = (J[0][1]*J[2][0] - J[0][0]*J[2][1]) * invDetJ;
    J_inv[2][2] = (J[0][0]*J[1][1] - J[0][1]*J[1][0]) * invDetJ;

    // Compute spatial shape function derivatives dN_dx[8][3]
    T dN_dx[8][3];
    for (int i = 0; i < 8; ++i) {
        for (int c = 0; c < 3; ++c) {
            dN_dx[i][c] = J_inv[c][0] * dN_dxi[i][0] + J_inv[c][1] * dN_dxi[i][1] + J_inv[c][2] * dN_dxi[i][2];
        }
    }

    // Assemble B Matrix (6x24)
    for (int i = 0; i < 8; ++i) {
        int col = i * 3;
        B[0][col + 0] = dN_dx[i][0];
        B[1][col + 1] = dN_dx[i][1];
        B[2][col + 2] = dN_dx[i][2];

        B[3][col + 0] = dN_dx[i][1]; B[3][col + 1] = dN_dx[i][0];
        B[4][col + 1] = dN_dx[i][2]; B[4][col + 2] = dN_dx[i][1];
        B[5][col + 0] = dN_dx[i][2]; B[5][col + 2] = dN_dx[i][0];
    }
}

template <typename T>
void FEMSolver3D<T>::computeHourglassForcesFB(FEMElement3D<T>& elem, T dt, const T x_nodes[8][3], const T v_nodes[8][3], const T B[6][24], const T dN_dx[8][3], T detJ, T cd, T char_len) {
    (void)dt;
    (void)B;
    (void)detJ;
    const T hg_coeff = resolveElementHourglassCoeff(elem, m_hourglass_coeff);
    if (elem.is_eroded || isTet4Element(elem) || hg_coeff <= static_cast<T>(1.0e-6)) return;

    const auto& mat = m_material_tables[elem.mat_id];
    T E = static_cast<T>(mat.youngs_modulus);
    T nu = static_cast<T>(mat.poissons_ratio > 0.0f ? mat.poissons_ratio : 0.30f);
    if (nu >= static_cast<T>(0.499f)) nu = static_cast<T>(0.499f);
    T G = E / (static_cast<T>(2.0f) * (static_cast<T>(1.0f) + nu));
    T nu_kf = (nu > static_cast<T>(0.45f)) ? static_cast<T>(0.45f) : nu;
    T lambda_kf = (E * nu_kf) / ((static_cast<T>(1.0f) + nu_kf) * (static_cast<T>(1.0f) - static_cast<T>(2.0f) * nu_kf));
    T density = static_cast<T>(mat.density);
    T V_cur = elem.V > static_cast<T>(0.0f) ? elem.V : elem.V0;
    T b_norm_sq = static_cast<T>(0.0f);
    for (int n = 0; n < 8; ++n) {
        b_norm_sq += dN_dx[n][0]*dN_dx[n][0] + dN_dx[n][1]*dN_dx[n][1] + dN_dx[n][2]*dN_dx[n][2];
    }

    T viscous_factor = static_cast<T>(0.05f) * hg_coeff * density * cd * char_len * char_len;
    T stiffness_factor = static_cast<T>(0.25f) * hg_coeff * E * char_len;
    T c_stiff_kf = static_cast<T>(0.5f) * hg_coeff * (lambda_kf + static_cast<T>(2.0f) * G) * V_cur * b_norm_sq;
    const FEMHourglassModel hg_model_elem = resolveElementHourglassModel(elem, m_hourglass_model);
    const FEMIntegrationScheme scheme_elem = resolveElementIntegrationScheme(elem, m_integration_scheme);
    const bool use_kf = (hg_model_elem == FEMHourglassModel::KosloffFrazier ||
                         scheme_elem == FEMIntegrationScheme::OnePointKF);

    // Newton-Schulz Polar Decomposition to extract element rotation R_elem
    T R_elem[3][3];
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            R_elem[r][c] = elem.F[r][c];
        }
    }
    for (int iter = 0; iter < 4; ++iter) {
        T det = R_elem[0][0]*(R_elem[1][1]*R_elem[2][2] - R_elem[1][2]*R_elem[2][1])
              - R_elem[0][1]*(R_elem[1][0]*R_elem[2][2] - R_elem[1][2]*R_elem[2][0])
              + R_elem[0][2]*(R_elem[1][0]*R_elem[2][1] - R_elem[1][1]*R_elem[2][0]);
        if (std::abs(det) < static_cast<T>(1.0e-9f)) {
            for (int r = 0; r < 3; ++r) {
                for (int c = 0; c < 3; ++c) {
                    R_elem[r][c] = (r == c ? static_cast<T>(1.0f) : static_cast<T>(0.0f));
                }
            }
            break;
        }
        T invDet = static_cast<T>(1.0f) / det;
        T R_inv_T[3][3];
        R_inv_T[0][0] = (R_elem[1][1]*R_elem[2][2] - R_elem[1][2]*R_elem[2][1]) * invDet;
        R_inv_T[1][0] = (R_elem[0][2]*R_elem[2][1] - R_elem[0][1]*R_elem[2][2]) * invDet;
        R_inv_T[2][0] = (R_elem[0][1]*R_elem[1][2] - R_elem[0][2]*R_elem[1][1]) * invDet;
        R_inv_T[0][1] = (R_elem[1][2]*R_elem[2][0] - R_elem[1][0]*R_elem[2][2]) * invDet;
        R_inv_T[1][1] = (R_elem[0][0]*R_elem[2][2] - R_elem[0][2]*R_elem[2][0]) * invDet;
        R_inv_T[2][1] = (R_elem[0][2]*R_elem[1][0] - R_elem[0][0]*R_elem[1][2]) * invDet;
        R_inv_T[0][2] = (R_elem[1][0]*R_elem[2][1] - R_elem[1][1]*R_elem[2][0]) * invDet;
        R_inv_T[1][2] = (R_elem[0][1]*R_elem[2][0] - R_elem[0][0]*R_elem[2][1]) * invDet;
        R_inv_T[2][2] = (R_elem[0][0]*R_elem[1][1] - R_elem[0][1]*R_elem[1][0]) * invDet;

        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) {
                R_elem[r][c] = static_cast<T>(0.5f) * (R_elem[r][c] + R_inv_T[r][c]);
            }
        }
    }

    T x_center[3] = {0.0f, 0.0f, 0.0f};
    T x0_center[3] = {0.0f, 0.0f, 0.0f};
    T v_center[3] = {0.0f, 0.0f, 0.0f};
    for (int n = 0; n < 8; ++n) {
        int nid = elem.node_ids[n];
        for (int c = 0; c < 3; ++c) {
            x_center[c] += x_nodes[n][c];
            x0_center[c] += m_nodes[nid].x0[c];
            v_center[c] += v_nodes[n][c];
        }
    }
    x_center[0] *= static_cast<T>(0.125f); x_center[1] *= static_cast<T>(0.125f); x_center[2] *= static_cast<T>(0.125f);
    x0_center[0] *= static_cast<T>(0.125f); x0_center[1] *= static_cast<T>(0.125f); x0_center[2] *= static_cast<T>(0.125f);
    v_center[0] *= static_cast<T>(0.125f); v_center[1] *= static_cast<T>(0.125f); v_center[2] *= static_cast<T>(0.125f);

    T u_rel[8][3], v_rel[8][3];
    for (int n = 0; n < 8; ++n) {
        int nid = elem.node_ids[n];
        T x_rel[3], x0_rel[3];
        for (int c = 0; c < 3; ++c) {
            x_rel[c] = x_nodes[n][c] - x_center[c];
            x0_rel[c] = m_nodes[nid].x0[c] - x0_center[c];
            v_rel[n][c] = v_nodes[n][c] - v_center[c];
        }

        // Rotate initial reference relative coordinates to current frame
        T x0_rot[3] = {0.0f, 0.0f, 0.0f};
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) {
                x0_rot[r] += R_elem[r][c] * x0_rel[c];
            }
        }

        for (int c = 0; c < 3; ++c) {
            u_rel[n][c] = x_rel[c] - x0_rot[c];
        }
    }

    for (int alpha = 0; alpha < 4; ++alpha) {
        T sub[3] = {0.0f, 0.0f, 0.0f};
        for (int n = 0; n < 8; ++n) {
            T g_raw = FB_GAMMA[alpha][n];
            for (int c = 0; c < 3; ++c) {
                sub[c] += g_raw * x_nodes[n][c];
            }
        }

        T gamma_ortho[8];
        for (int n = 0; n < 8; ++n) {
            gamma_ortho[n] = FB_GAMMA[alpha][n] - (sub[0] * dN_dx[n][0] + sub[1] * dN_dx[n][1] + sub[2] * dN_dx[n][2]);
        }

        T q_vel[3] = {0.0f, 0.0f, 0.0f};
        T q_disp[3] = {0.0f, 0.0f, 0.0f};
        for (int n = 0; n < 8; ++n) {
            for (int c = 0; c < 3; ++c) {
                q_vel[c] += gamma_ortho[n] * v_rel[n][c];
                q_disp[c] += gamma_ortho[n] * u_rel[n][c];
            }
        }

        for (int n = 0; n < 8; ++n) {
            int nid = elem.node_ids[n];
            for (int c = 0; c < 3; ++c) {
                T f_hg;
                if (use_kf) {
                    f_hg = gamma_ortho[n] * (c_stiff_kf * q_disp[c] + static_cast<T>(0.15f) * viscous_factor * q_vel[c]);
                } else if (hg_model_elem == FEMHourglassModel::FlanaganBelytschkoViscous) {
                    f_hg = gamma_ortho[n] * (viscous_factor * q_vel[c] + static_cast<T>(0.10f) * stiffness_factor * q_disp[c]);
                } else {
                    f_hg = gamma_ortho[n] * (stiffness_factor * q_disp[c] + static_cast<T>(0.25f) * viscous_factor * q_vel[c]);
                }
#ifdef _OPENMP
                #pragma omp atomic
                m_nodes[nid].f_int[c] += f_hg;
                #pragma omp atomic
                m_energy_tracker.E_hg += std::abs(f_hg * v_nodes[n][c] * dt);
#else
                m_nodes[nid].f_int[c] += f_hg;
                m_energy_tracker.E_hg += std::abs(f_hg * v_nodes[n][c] * dt);
#endif
            }
        }
    }
}

template <typename T>
void FEMSolver3D<T>::computeElementForces(T dt) {
    if (m_nodal_vol_cur.size() < m_nodes.size()) {
        m_nodal_vol_cur.resize(m_nodes.size(), static_cast<T>(0.0f));
        m_nodal_vol_ref.resize(m_nodes.size(), static_cast<T>(0.0f));
        m_nodal_dvol_dt.resize(m_nodes.size(), static_cast<T>(0.0f));
    } else if (m_nodal_dvol_dt.size() < m_nodes.size()) {
        m_nodal_dvol_dt.resize(m_nodes.size(), static_cast<T>(0.0f));
    }

    // Reset internal nodal forces and ANP volume accumulators
#ifdef _OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (int nid = 0; nid < static_cast<int>(m_nodes.size()); ++nid) {
        m_nodes[nid].f_int[0] = static_cast<T>(0.0f);
        m_nodes[nid].f_int[1] = static_cast<T>(0.0f);
        m_nodes[nid].f_int[2] = static_cast<T>(0.0f);
        m_nodal_vol_cur[nid] = static_cast<T>(0.0f);
        m_nodal_vol_ref[nid] = static_cast<T>(0.0f);
        m_nodal_dvol_dt[nid] = static_cast<T>(0.0f);
    }

    // Pass 1: Tet4-ANP Nodal Volume & Volume Rate Scatter (Bonet & Burton 1998; Puso & Solberg 2006)
#ifdef _OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (int e = 0; e < static_cast<int>(m_elements.size()); ++e) {
        auto& elem = m_elements[e];
        if (elem.is_eroded || !isTet4ANPElement(elem)) continue;
        const auto& mat = m_material_tables[elem.mat_id];
        bool is_energetic = (mat.material_model == MPMMaterialModel::JWLProgrammedBurn ||
                             mat.material_model == MPMMaterialModel::CRESTReactiveBurn ||
                             mat.material_model == MPMMaterialModel::LeeTarverIgnitionGrowth);
        if (is_energetic || elem.is_detached) continue;

        T x_cur_t[4][3], x_mid_t[4][3], v_t[4][3];
        T v_center_t[3] = {static_cast<T>(0.0f), static_cast<T>(0.0f), static_cast<T>(0.0f)};
        for (int n = 0; n < 4; ++n) {
            int nid = elem.node_ids[n];
            for (int c = 0; c < 3; ++c) {
                x_cur_t[n][c] = m_nodes[nid].x[c];
                v_t[n][c] = m_nodes[nid].v[c];
                x_mid_t[n][c] = x_cur_t[n][c] - static_cast<T>(0.5f) * v_t[n][c] * dt;
                v_center_t[c] += v_t[n][c];
            }
        }
        v_center_t[0] *= static_cast<T>(0.25f);
        v_center_t[1] *= static_cast<T>(0.25f);
        v_center_t[2] *= static_cast<T>(0.25f);

        T dN_cur_t[4][3], V_cur = static_cast<T>(0.0f);
        computeTet4ShapeGradients(x_cur_t, dN_cur_t, V_cur);

        T dN_t[4][3], V_mid = static_cast<T>(0.0f);
        computeTet4ShapeGradients(x_mid_t, dN_t, V_mid);
        if (V_cur <= static_cast<T>(1.0e-18f) || V_mid <= static_cast<T>(1.0e-18f)) continue;

        T div_v_elem = static_cast<T>(0.0f);
        for (int n = 0; n < 4; ++n) {
            div_v_elem += dN_t[n][0] * (v_t[n][0] - v_center_t[0])
                        + dN_t[n][1] * (v_t[n][1] - v_center_t[1])
                        + dN_t[n][2] * (v_t[n][2] - v_center_t[2]);
        }

        T v_cur_q = static_cast<T>(0.25f) * V_cur;
        T v_ref_q = static_cast<T>(0.25f) * elem.V0;
        T dvol_dt_q = static_cast<T>(0.25f) * V_mid * div_v_elem;
        for (int n = 0; n < 4; ++n) {
            int nid = elem.node_ids[n];
#ifdef _OPENMP
            #pragma omp atomic
            m_nodal_vol_cur[nid] += v_cur_q;
            #pragma omp atomic
            m_nodal_vol_ref[nid] += v_ref_q;
            #pragma omp atomic
            m_nodal_dvol_dt[nid] += dvol_dt_q;
#else
            m_nodal_vol_cur[nid] += v_cur_q;
            m_nodal_vol_ref[nid] += v_ref_q;
            m_nodal_dvol_dt[nid] += dvol_dt_q;
#endif
        }
    }

    if (!m_elements.empty() && m_gp_history.size() < m_elements.size()) {
        bool need_gp_hist = (m_integration_scheme == FEMIntegrationScheme::FullGauss8 ||
                             m_integration_scheme == FEMIntegrationScheme::SelectiveReduced);
        if (!need_gp_hist) {
            for (const auto& el : m_elements) {
                if (el.element_formulation == static_cast<int8_t>(FEMElementFormulation::Hex8_SRI) ||
                    el.element_formulation == static_cast<int8_t>(FEMElementFormulation::Hex8_FullGauss8)) {
                    need_gp_hist = true;
                    break;
                }
            }
        }
        if (need_gp_hist) {
            ensureGaussPointHistory();
        }
    }

    int any_facets_dirty = 0;
#ifdef _OPENMP
    #pragma omp parallel for reduction(|:any_facets_dirty) schedule(guided)
#endif
    for (int e = 0; e < static_cast<int>(m_elements.size()); ++e) {
        auto& elem = m_elements[e];
        if (elem.is_eroded) continue;

        const bool is_tet4 = isTet4Element(elem);
        const auto& mat = m_material_tables[elem.mat_id];
        const bool is_energetic = (mat.material_model == MPMMaterialModel::JWLProgrammedBurn ||
                                   mat.material_model == MPMMaterialModel::CRESTReactiveBurn ||
                                   mat.material_model == MPMMaterialModel::LeeTarverIgnitionGrowth);
        T E = static_cast<T>(mat.youngs_modulus);
        T nu = static_cast<T>(mat.poissons_ratio);
        T G = E / (static_cast<T>(2.0f) * (static_cast<T>(1.0f) + nu));
        T K = E / (static_cast<T>(3.0f) * (static_cast<T>(1.0f) - static_cast<T>(2.0f) * nu));
        T density = static_cast<T>(mat.density);

        T x_nodes[8][3], v_nodes[8][3];
        for (int n = 0; n < 8; ++n) {
            int nid = elem.node_ids[n];
            for (int c = 0; c < 3; ++c) {
                x_nodes[n][c] = m_nodes[nid].x[c];
                v_nodes[n][c] = m_nodes[nid].v[c];
            }
        }

        T x_mid[8][3];
        for (int n = 0; n < 8; ++n) {
            for (int c = 0; c < 3; ++c) {
                x_mid[n][c] = x_nodes[n][c] - static_cast<T>(0.5f) * v_nodes[n][c] * dt;
            }
        }

        const int num_nodes_elem = is_tet4 ? 4 : 8;
        const T inv_num_nodes = is_tet4 ? static_cast<T>(0.25f) : static_cast<T>(0.125f);
        T x0_center[3] = {static_cast<T>(0.0f), static_cast<T>(0.0f), static_cast<T>(0.0f)};
        for (int n = 0; n < num_nodes_elem; ++n) {
            int nid = elem.node_ids[n];
            x0_center[0] += m_nodes[nid].x0[0];
            x0_center[1] += m_nodes[nid].x0[1];
            x0_center[2] += m_nodes[nid].x0[2];
        }
        x0_center[0] *= inv_num_nodes;
        x0_center[1] *= inv_num_nodes;
        x0_center[2] *= inv_num_nodes;

        T cs_C = m_physics_params.cowper_symonds_C;
        T cs_P = m_physics_params.cowper_symonds_P;
        T b1 = static_cast<T>(mat.bulk_viscosity_b1 > 0.0f ? mat.bulk_viscosity_b1 : m_physics_params.bulk_viscosity_b1);
        T b2 = static_cast<T>(mat.bulk_viscosity_b2 > 0.0f ? mat.bulk_viscosity_b2 : m_physics_params.bulk_viscosity_b2);
        T v_rel_elem = (elem.V0 > static_cast<T>(1.0e-18f) && elem.V > static_cast<T>(0.0f))
            ? (elem.V / elem.V0) : static_cast<T>(1.0f);
        T p_elem_prev = -(elem.sigma[0][0] + elem.sigma[1][1] + elem.sigma[2][2]) / static_cast<T>(3.0f) - elem.q_visc;
        T cd = computeDilatationalWaveSpeed<T>(mat, v_rel_elem, elem.lambda, p_elem_prev, elem.e_int);

        const FEMIntegrationScheme elem_scheme = resolveElementIntegrationScheme(elem, m_integration_scheme);
        if (!is_tet4 && !is_energetic && (elem_scheme == FEMIntegrationScheme::FullGauss8 || elem_scheme == FEMIntegrationScheme::SelectiveReduced)) {
            auto& gp_hist = m_gp_history[e];
            static const T gp_coords[8][3] = {
                {static_cast<T>(-0.5773502691896257), static_cast<T>(-0.5773502691896257), static_cast<T>(-0.5773502691896257)},
                {static_cast<T>( 0.5773502691896257), static_cast<T>(-0.5773502691896257), static_cast<T>(-0.5773502691896257)},
                {static_cast<T>( 0.5773502691896257), static_cast<T>( 0.5773502691896257), static_cast<T>(-0.5773502691896257)},
                {static_cast<T>(-0.5773502691896257), static_cast<T>( 0.5773502691896257), static_cast<T>(-0.5773502691896257)},
                {static_cast<T>(-0.5773502691896257), static_cast<T>(-0.5773502691896257), static_cast<T>( 0.5773502691896257)},
                {static_cast<T>( 0.5773502691896257), static_cast<T>(-0.5773502691896257), static_cast<T>( 0.5773502691896257)},
                {static_cast<T>( 0.5773502691896257), static_cast<T>( 0.5773502691896257), static_cast<T>( 0.5773502691896257)},
                {static_cast<T>(-0.5773502691896257), static_cast<T>( 0.5773502691896257), static_cast<T>( 0.5773502691896257)}
            };

            T B_center[6][24], detJ_center;
            T B_center_cur[6][24], detJ_center_cur;
            computeHex8BMatrix(x_nodes, B_center_cur, detJ_center_cur);
            computeHex8BMatrix(x_mid, B_center, detJ_center);
            const T mat_min_vol = static_cast<T>(mat.min_volume_ratio > 0.0f ? mat.min_volume_ratio : 0.02f);
            const T crit_min_vol = m_erosion_criteria.min_volume_ratio > static_cast<T>(0.0f) ? m_erosion_criteria.min_volume_ratio : mat_min_vol;
            const bool has_global_er = (m_erosion_criteria.enable_strain_erosion || m_erosion_criteria.enable_stress_erosion ||
                                        m_erosion_criteria.enable_damage_erosion || m_erosion_criteria.enable_timestep_erosion);
            const T min_vol_r = (has_global_er && mat.min_volume_ratio == 0.02f) ? crit_min_vol : mat_min_vol;
            if (detJ_center_cur <= static_cast<T>(0.0f) || (elem.V0 > static_cast<T>(1.0e-30f) && (detJ_center_cur * static_cast<T>(8.0f) / elem.V0) <= min_vol_r)) {
                elem.V = detJ_center_cur * static_cast<T>(8.0f);
                elem.is_eroded = true;
                std::memset(elem.sigma, 0, sizeof(elem.sigma));
                std::memset(elem.s_dev, 0, sizeof(elem.s_dev));
                any_facets_dirty = 1;
                continue;
            }
            elem.V = detJ_center_cur * static_cast<T>(8.0f);

            T div_v_center = 0.0f;
            if (elem_scheme == FEMIntegrationScheme::SelectiveReduced) {
                T v_center_local[3] = {0.0f, 0.0f, 0.0f};
                for (int n = 0; n < 8; ++n) {
                    v_center_local[0] += v_nodes[n][0]; v_center_local[1] += v_nodes[n][1]; v_center_local[2] += v_nodes[n][2];
                }
                v_center_local[0] *= static_cast<T>(0.125f); v_center_local[1] *= static_cast<T>(0.125f); v_center_local[2] *= static_cast<T>(0.125f);

                T v_vec_center[24];
                for (int n = 0; n < 8; ++n) {
                    v_vec_center[n * 3 + 0] = v_nodes[n][0] - v_center_local[0];
                    v_vec_center[n * 3 + 1] = v_nodes[n][1] - v_center_local[1];
                    v_vec_center[n * 3 + 2] = v_nodes[n][2] - v_center_local[2];
                }
                T strain_rate_center[6] = {0.0f};
                for (int r = 0; r < 6; ++r) {
                    for (int c = 0; c < 24; ++c) {
                        strain_rate_center[r] += B_center[r][c] * v_vec_center[c];
                    }
                }
                div_v_center = strain_rate_center[0] + strain_rate_center[1] + strain_rate_center[2];
                if (std::abs(div_v_center) * dt < static_cast<T>(1.0e-15f)) {
                    div_v_center = static_cast<T>(0.0f);
                }
            }

            T sigma_avg[3][3] = {{0.0f}};
            T s_dev_avg[3][3] = {{0.0f}};
            T ep_bar_avg = 0.0f;
            T temp_avg = 0.0f;
            T damage_avg = 0.0f;
            T lambda_avg = 0.0f;
            T e_int_avg = 0.0f;
            T V_sum = 0.0f;
            T f_elem_total[24] = {0.0f};
            T dw_visc_total = static_cast<T>(0.0f);
            bool all_gp_valid = true;

            for (int g = 0; g < 8; ++g) {
                T dN_dxi_g[8][3];
                T xi = gp_coords[g][0];
                T eta = gp_coords[g][1];
                T zeta = gp_coords[g][2];
                for (int i = 0; i < 8; ++i) {
                    dN_dxi_g[i][0] = 0.125f * HEX8_XI[i][0] * (1.0f + HEX8_XI[i][1] * eta) * (1.0f + HEX8_XI[i][2] * zeta);
                    dN_dxi_g[i][1] = 0.125f * HEX8_XI[i][1] * (1.0f + HEX8_XI[i][0] * xi)  * (1.0f + HEX8_XI[i][2] * zeta);
                    dN_dxi_g[i][2] = 0.125f * HEX8_XI[i][2] * (1.0f + HEX8_XI[i][0] * xi)  * (1.0f + HEX8_XI[i][1] * eta);
                }

                T x_center_cur_local[3] = {0.0f, 0.0f, 0.0f};
                T x_center_local[3] = {0.0f, 0.0f, 0.0f};
                for (int n = 0; n < 8; ++n) {
                    x_center_cur_local[0] += x_nodes[n][0]; x_center_cur_local[1] += x_nodes[n][1]; x_center_cur_local[2] += x_nodes[n][2];
                    x_center_local[0] += x_mid[n][0]; x_center_local[1] += x_mid[n][1]; x_center_local[2] += x_mid[n][2];
                }
                x_center_cur_local[0] *= static_cast<T>(0.125f); x_center_cur_local[1] *= static_cast<T>(0.125f); x_center_cur_local[2] *= static_cast<T>(0.125f);
                x_center_local[0] *= static_cast<T>(0.125f); x_center_local[1] *= static_cast<T>(0.125f); x_center_local[2] *= static_cast<T>(0.125f);

                T x_cur_rel_local[8][3];
                T x_rel_local[8][3];
                for (int n = 0; n < 8; ++n) {
                    x_cur_rel_local[n][0] = x_nodes[n][0] - x_center_cur_local[0];
                    x_cur_rel_local[n][1] = x_nodes[n][1] - x_center_cur_local[1];
                    x_cur_rel_local[n][2] = x_nodes[n][2] - x_center_cur_local[2];
                    x_rel_local[n][0] = x_mid[n][0] - x_center_local[0];
                    x_rel_local[n][1] = x_mid[n][1] - x_center_local[1];
                    x_rel_local[n][2] = x_mid[n][2] - x_center_local[2];
                }

                T J_g_cur[3][3] = {{0.0f}};
                T J_g[3][3] = {{0.0f}};
                for (int i = 0; i < 8; ++i) {
                    for (int r = 0; r < 3; ++r) {
                        for (int c = 0; c < 3; ++c) {
                            J_g_cur[r][c] += dN_dxi_g[i][r] * x_cur_rel_local[i][c];
                            J_g[r][c] += dN_dxi_g[i][r] * x_rel_local[i][c];
                        }
                    }
                }

                T detJ_g_cur = J_g_cur[0][0] * (J_g_cur[1][1]*J_g_cur[2][2] - J_g_cur[1][2]*J_g_cur[2][1])
                             - J_g_cur[0][1] * (J_g_cur[1][0]*J_g_cur[2][2] - J_g_cur[1][2]*J_g_cur[2][0])
                             + J_g_cur[0][2] * (J_g_cur[1][0]*J_g_cur[2][1] - J_g_cur[1][1]*J_g_cur[2][0]);

                if (detJ_g_cur <= static_cast<T>(1.0e-15f)) {
                    elem.is_eroded = true;
                    any_facets_dirty = 1;
                    all_gp_valid = false;
                    break;
                }
                V_sum += detJ_g_cur;
                T invDetJ_g_cur = static_cast<T>(1.0f) / detJ_g_cur;

                T J_inv_g_cur[3][3];
                J_inv_g_cur[0][0] = (J_g_cur[1][1]*J_g_cur[2][2] - J_g_cur[1][2]*J_g_cur[2][1]) * invDetJ_g_cur;
                J_inv_g_cur[0][1] = (J_g_cur[0][2]*J_g_cur[2][1] - J_g_cur[0][1]*J_g_cur[2][2]) * invDetJ_g_cur;
                J_inv_g_cur[0][2] = (J_g_cur[0][1]*J_g_cur[1][2] - J_g_cur[0][2]*J_g_cur[1][1]) * invDetJ_g_cur;
                J_inv_g_cur[1][0] = (J_g_cur[1][2]*J_g_cur[2][0] - J_g_cur[1][0]*J_g_cur[2][2]) * invDetJ_g_cur;
                J_inv_g_cur[1][1] = (J_g_cur[0][0]*J_g_cur[2][2] - J_g_cur[0][2]*J_g_cur[2][0]) * invDetJ_g_cur;
                J_inv_g_cur[1][2] = (J_g_cur[0][2]*J_g_cur[1][0] - J_g_cur[0][0]*J_g_cur[1][2]) * invDetJ_g_cur;
                J_inv_g_cur[2][0] = (J_g_cur[1][0]*J_g_cur[2][1] - J_g_cur[1][1]*J_g_cur[2][0]) * invDetJ_g_cur;
                J_inv_g_cur[2][1] = (J_g_cur[0][1]*J_g_cur[2][0] - J_g_cur[0][0]*J_g_cur[2][1]) * invDetJ_g_cur;
                J_inv_g_cur[2][2] = (J_g_cur[0][0]*J_g_cur[1][1] - J_g_cur[0][1]*J_g_cur[1][0]) * invDetJ_g_cur;

                T dN_dx_g_cur[8][3];
                for (int i = 0; i < 8; ++i) {
                    for (int c = 0; c < 3; ++c) {
                        dN_dx_g_cur[i][c] = J_inv_g_cur[c][0] * dN_dxi_g[i][0] + J_inv_g_cur[c][1] * dN_dxi_g[i][1] + J_inv_g_cur[c][2] * dN_dxi_g[i][2];
                    }
                }

                T B_g_cur[6][24] = {{0.0f}};
                for (int i = 0; i < 8; ++i) {
                    int col = i * 3;
                    B_g_cur[0][col + 0] = dN_dx_g_cur[i][0];
                    B_g_cur[1][col + 1] = dN_dx_g_cur[i][1];
                    B_g_cur[2][col + 2] = dN_dx_g_cur[i][2];
                    B_g_cur[3][col + 0] = dN_dx_g_cur[i][1]; B_g_cur[3][col + 1] = dN_dx_g_cur[i][0];
                    B_g_cur[4][col + 1] = dN_dx_g_cur[i][2]; B_g_cur[4][col + 2] = dN_dx_g_cur[i][1];
                    B_g_cur[5][col + 0] = dN_dx_g_cur[i][2]; B_g_cur[5][col + 2] = dN_dx_g_cur[i][0];
                }

                T detJ_g = J_g[0][0] * (J_g[1][1]*J_g[2][2] - J_g[1][2]*J_g[2][1])
                         - J_g[0][1] * (J_g[1][0]*J_g[2][2] - J_g[1][2]*J_g[2][0])
                         + J_g[0][2] * (J_g[1][0]*J_g[2][1] - J_g[1][1]*J_g[2][0]);
                const T (&J_g_kin)[3][3] = (detJ_g > static_cast<T>(1.0e-15f)) ? J_g : J_g_cur;
                const T detJ_g_kin = (detJ_g > static_cast<T>(1.0e-15f)) ? detJ_g : detJ_g_cur;
                T invDetJ_g = static_cast<T>(1.0f) / detJ_g_kin;

                T J_inv_g[3][3];
                J_inv_g[0][0] = (J_g_kin[1][1]*J_g_kin[2][2] - J_g_kin[1][2]*J_g_kin[2][1]) * invDetJ_g;
                J_inv_g[0][1] = (J_g_kin[0][2]*J_g_kin[2][1] - J_g_kin[0][1]*J_g_kin[2][2]) * invDetJ_g;
                J_inv_g[0][2] = (J_g_kin[0][1]*J_g_kin[1][2] - J_g_kin[0][2]*J_g_kin[1][1]) * invDetJ_g;
                J_inv_g[1][0] = (J_g_kin[1][2]*J_g_kin[2][0] - J_g_kin[1][0]*J_g_kin[2][2]) * invDetJ_g;
                J_inv_g[1][1] = (J_g_kin[0][0]*J_g_kin[2][2] - J_g_kin[0][2]*J_g_kin[2][0]) * invDetJ_g;
                J_inv_g[1][2] = (J_g_kin[0][2]*J_g_kin[1][0] - J_g_kin[0][0]*J_g_kin[1][2]) * invDetJ_g;
                J_inv_g[2][0] = (J_g_kin[1][0]*J_g_kin[2][1] - J_g_kin[1][1]*J_g_kin[2][0]) * invDetJ_g;
                J_inv_g[2][1] = (J_g_kin[0][1]*J_g_kin[2][0] - J_g_kin[0][0]*J_g_kin[2][1]) * invDetJ_g;
                J_inv_g[2][2] = (J_g_kin[0][0]*J_g_kin[1][1] - J_g_kin[0][1]*J_g_kin[1][0]) * invDetJ_g;

                T dN_dx_g[8][3];
                for (int i = 0; i < 8; ++i) {
                    for (int c = 0; c < 3; ++c) {
                        dN_dx_g[i][c] = J_inv_g[c][0] * dN_dxi_g[i][0] + J_inv_g[c][1] * dN_dxi_g[i][1] + J_inv_g[c][2] * dN_dxi_g[i][2];
                    }
                }

                T B_g[6][24] = {{0.0f}};
                for (int i = 0; i < 8; ++i) {
                    int col = i * 3;
                    B_g[0][col + 0] = dN_dx_g[i][0];
                    B_g[1][col + 1] = dN_dx_g[i][1];
                    B_g[2][col + 2] = dN_dx_g[i][2];
                    B_g[3][col + 0] = dN_dx_g[i][1]; B_g[3][col + 1] = dN_dx_g[i][0];
                    B_g[4][col + 1] = dN_dx_g[i][2]; B_g[4][col + 2] = dN_dx_g[i][1];
                    B_g[5][col + 0] = dN_dx_g[i][2]; B_g[5][col + 2] = dN_dx_g[i][0];
                }

                T v_center_g[3] = {0.0f, 0.0f, 0.0f};
                for (int n = 0; n < 8; ++n) {
                    v_center_g[0] += v_nodes[n][0]; v_center_g[1] += v_nodes[n][1]; v_center_g[2] += v_nodes[n][2];
                }
                v_center_g[0] *= static_cast<T>(0.125f); v_center_g[1] *= static_cast<T>(0.125f); v_center_g[2] *= static_cast<T>(0.125f);

                T v_vec_g[24];
                for (int n = 0; n < 8; ++n) {
                    v_vec_g[n * 3 + 0] = v_nodes[n][0] - v_center_g[0];
                    v_vec_g[n * 3 + 1] = v_nodes[n][1] - v_center_g[1];
                    v_vec_g[n * 3 + 2] = v_nodes[n][2] - v_center_g[2];
                }

                T strain_rate_g[6] = {0.0f};
                for (int r = 0; r < 6; ++r) {
                    for (int c = 0; c < 24; ++c) {
                        strain_rate_g[r] += B_g[r][c] * v_vec_g[c];
                    }
                }

                T div_v_g = strain_rate_g[0] + strain_rate_g[1] + strain_rate_g[2];
                if (std::abs(div_v_g) * dt < static_cast<T>(1.0e-15f)) {
                    div_v_g = static_cast<T>(0.0f);
                }

                T h_e_g = std::cbrt(std::max(static_cast<T>(1.0e-18f), detJ_g * static_cast<T>(8.0f)));
                T q_visc_g = static_cast<T>(0.0f);
                if (div_v_g < static_cast<T>(0.0f)) {
                    T div_v_mag = -div_v_g;
                    q_visc_g = density * (b1 * cd * h_e_g * div_v_mag + b2 * (h_e_g * div_v_mag) * (h_e_g * div_v_mag));
                }

                T d_dev_g[3][3];
                T active_div_v = (elem_scheme == FEMIntegrationScheme::SelectiveReduced) ? div_v_center : div_v_g;
                d_dev_g[0][0] = strain_rate_g[0] - static_cast<T>(1.0f)/static_cast<T>(3.0f) * div_v_g;
                d_dev_g[1][1] = strain_rate_g[1] - static_cast<T>(1.0f)/static_cast<T>(3.0f) * div_v_g;
                d_dev_g[2][2] = strain_rate_g[2] - static_cast<T>(1.0f)/static_cast<T>(3.0f) * div_v_g;
                d_dev_g[0][1] = d_dev_g[1][0] = static_cast<T>(0.5f) * strain_rate_g[3];
                d_dev_g[1][2] = d_dev_g[2][1] = static_cast<T>(0.5f) * strain_rate_g[4];
                d_dev_g[2][0] = d_dev_g[0][2] = static_cast<T>(0.5f) * strain_rate_g[5];

                uint32_t user_seed_g = static_cast<uint32_t>(m_physics_params.random_seed) * 2654435761u;
                uint32_t elem_seed_g = user_seed_g ^ (static_cast<uint32_t>(elem.node_ids[0]) * 73856093u) ^ (static_cast<uint32_t>(elem.node_ids[6]) * 19349663u) ^ (static_cast<uint32_t>(e) * 83492791u) ^ (static_cast<uint32_t>(g) * 374761393u);
                T L_corr_g = std::max(static_cast<T>(3.0f) * h_e_g, static_cast<T>(mat.nonlocal_radius));
                T het_factor_g = computeFEMWeibullFactor(elem_seed_g, m_physics_params, x0_center[0], x0_center[1], x0_center[2], L_corr_g, &mat, h_e_g * h_e_g * h_e_g);

                T L_g[3][3] = {{static_cast<T>(0.0f)}};
                for (int i = 0; i < 8; ++i) {
                    for (int r = 0; r < 3; ++r) {
                        for (int c = 0; c < 3; ++c) {
                            L_g[r][c] += v_vec_g[i * 3 + r] * dN_dx_g[i][c];
                        }
                    }
                }
                T W_g[3][3];
                for (int r = 0; r < 3; ++r) {
                    for (int c = 0; c < 3; ++c) {
                        W_g[r][c] = static_cast<T>(0.5f) * (L_g[r][c] - L_g[c][r]);
                    }
                }
                T theta_sq_g = (W_g[0][1]*W_g[0][1] + W_g[1][2]*W_g[1][2] + W_g[2][0]*W_g[2][0]) * (dt * dt);
                T R_dt_g[3][3] = {
                    {static_cast<T>(1.0f), static_cast<T>(0.0f), static_cast<T>(0.0f)},
                    {static_cast<T>(0.0f), static_cast<T>(1.0f), static_cast<T>(0.0f)},
                    {static_cast<T>(0.0f), static_cast<T>(0.0f), static_cast<T>(1.0f)}
                };
                if (theta_sq_g > static_cast<T>(1.0e-24f)) {
                    T theta = std::sqrt(theta_sq_g);
                    T Omega[3][3];
                    for (int r = 0; r < 3; ++r) {
                        for (int c = 0; c < 3; ++c) {
                            Omega[r][c] = W_g[r][c] * dt;
                        }
                    }
                    T c1 = std::sin(theta) / theta;
                    T c2 = (static_cast<T>(1.0f) - std::cos(theta)) / theta_sq_g;
                    T Om2[3][3] = {{static_cast<T>(0.0f)}};
                    for (int r = 0; r < 3; ++r) {
                        for (int c = 0; c < 3; ++c) {
                            for (int k = 0; k < 3; ++k) {
                                Om2[r][c] += Omega[r][k] * Omega[k][c];
                            }
                        }
                    }
                    for (int r = 0; r < 3; ++r) {
                        for (int c = 0; c < 3; ++c) {
                            R_dt_g[r][c] = (r == c ? static_cast<T>(1.0f) : static_cast<T>(0.0f))
                                         + c1 * Omega[r][c] + c2 * Om2[r][c];
                        }
                    }
                    T s_temp[3][3] = {{static_cast<T>(0.0f)}};
                    for (int r = 0; r < 3; ++r) {
                        for (int c = 0; c < 3; ++c) {
                            for (int k = 0; k < 3; ++k) {
                                s_temp[r][c] += R_dt_g[r][k] * gp_hist.s_dev_gp[g][k][c];
                            }
                        }
                    }
                    for (int r = 0; r < 3; ++r) {
                        for (int c = 0; c < 3; ++c) {
                            gp_hist.s_dev_gp[g][r][c] = static_cast<T>(0.0f);
                            for (int k = 0; k < 3; ++k) {
                                gp_hist.s_dev_gp[g][r][c] += s_temp[r][k] * R_dt_g[c][k];
                            }
                        }
                    }
                }

                T F_new_g[3][3] = {{static_cast<T>(0.0f)}};
                T I_plus_Ldt_g[3][3];
                for (int r = 0; r < 3; ++r) {
                    for (int c = 0; c < 3; ++c) {
                        I_plus_Ldt_g[r][c] = (r == c ? static_cast<T>(1.0f) : static_cast<T>(0.0f)) + L_g[r][c] * dt;
                    }
                }
                for (int r = 0; r < 3; ++r) {
                    for (int c = 0; c < 3; ++c) {
                        for (int k = 0; k < 3; ++k) {
                            F_new_g[r][c] += I_plus_Ldt_g[r][k] * gp_hist.F_gp[g][k][c];
                        }
                    }
                }
                for (int r = 0; r < 3; ++r) {
                    for (int c = 0; c < 3; ++c) {
                        gp_hist.F_gp[g][r][c] = F_new_g[r][c];
                    }
                }

                T J_vol_g = static_cast<T>(1.0f);
                if (elem_scheme == FEMIntegrationScheme::SelectiveReduced) {
                    J_vol_g = (elem.V0 > static_cast<T>(1.0e-18f)) ? (elem.V / elem.V0) : static_cast<T>(1.0f);
                } else {
                    J_vol_g = gp_hist.F_gp[g][0][0] * (gp_hist.F_gp[g][1][1]*gp_hist.F_gp[g][2][2] - gp_hist.F_gp[g][1][2]*gp_hist.F_gp[g][2][1])
                            - gp_hist.F_gp[g][0][1] * (gp_hist.F_gp[g][1][0]*gp_hist.F_gp[g][2][2] - gp_hist.F_gp[g][1][2]*gp_hist.F_gp[g][2][0])
                            + gp_hist.F_gp[g][0][2] * (gp_hist.F_gp[g][1][0]*gp_hist.F_gp[g][2][1] - gp_hist.F_gp[g][1][1]*gp_hist.F_gp[g][2][0]);
                }

                T p_hydro_g = static_cast<T>(0.0f);
                runFEMConstitutivePoint<T>(
                    mat, m_physics_params, gp_hist.F_gp[g], d_dev_g, active_div_v, J_vol_g, dt,
                    h_e_g, q_visc_g, het_factor_g, elem.is_detached,
                    gp_hist.s_dev_gp[g], gp_hist.p_gp[g], p_hydro_g,
                    gp_hist.ep_bar_gp[g], gp_hist.damage_gp[g], gp_hist.lambda_gp[g],
                    gp_hist.temp_gp[g], gp_hist.e_int_gp[g]
                );

                T sigma_g[3][3];
                for (int r = 0; r < 3; ++r) {
                    for (int c = 0; c < 3; ++c) {
                        sigma_g[r][c] = gp_hist.s_dev_gp[g][r][c] - (r == c ? p_hydro_g : static_cast<T>(0.0f));
                    }
                }

                T sig_voigt_g[6] = {
                    sigma_g[0][0], sigma_g[1][1], sigma_g[2][2],
                    sigma_g[0][1], sigma_g[1][2], sigma_g[2][0]
                };

                for (int r = 0; r < 24; ++r) {
                    for (int c = 0; c < 6; ++c) {
                        f_elem_total[r] += B_g_cur[c][r] * sig_voigt_g[c] * detJ_g_cur;
                    }
                }
                if (q_visc_g > static_cast<T>(0.0f) && active_div_v < static_cast<T>(0.0f)) {
                    dw_visc_total += q_visc_g * (-active_div_v) * detJ_g_cur * dt;
                }

                for (int r = 0; r < 3; ++r) {
                    for (int c = 0; c < 3; ++c) {
                        sigma_avg[r][c] += 0.125f * sigma_g[r][c];
                        s_dev_avg[r][c] += 0.125f * gp_hist.s_dev_gp[g][r][c];
                    }
                }
                ep_bar_avg += 0.125f * gp_hist.ep_bar_gp[g];
                temp_avg += 0.125f * gp_hist.temp_gp[g];
                damage_avg += 0.125f * gp_hist.damage_gp[g];
                lambda_avg += 0.125f * gp_hist.lambda_gp[g];
                e_int_avg += 0.125f * gp_hist.e_int_gp[g];
            }

            if (!all_gp_valid || elem.is_eroded) continue;

            if (dw_visc_total > static_cast<T>(0.0f)) {
#ifdef _OPENMP
                #pragma omp atomic
                m_energy_tracker.E_visc += dw_visc_total;
#else
                m_energy_tracker.E_visc += dw_visc_total;
#endif
            }

            for (int n = 0; n < 8; ++n) {
                int nid = elem.node_ids[n];
#ifdef _OPENMP
                #pragma omp atomic
                m_nodes[nid].f_int[0] += f_elem_total[n * 3 + 0];
                #pragma omp atomic
                m_nodes[nid].f_int[1] += f_elem_total[n * 3 + 1];
                #pragma omp atomic
                m_nodes[nid].f_int[2] += f_elem_total[n * 3 + 2];
#else
                m_nodes[nid].f_int[0] += f_elem_total[n * 3 + 0];
                m_nodes[nid].f_int[1] += f_elem_total[n * 3 + 1];
                m_nodes[nid].f_int[2] += f_elem_total[n * 3 + 2];
#endif
            }

            for (int r = 0; r < 3; ++r) {
                for (int c = 0; c < 3; ++c) {
                    elem.sigma[r][c] = sigma_avg[r][c];
                    elem.s_dev[r][c] = s_dev_avg[r][c];
                }
            }
            elem.ep_bar = ep_bar_avg;
            elem.temperature = temp_avg;
            elem.damage = damage_avg;
            elem.lambda = lambda_avg;
            elem.e_int = e_int_avg;
            elem.q_visc = static_cast<T>(0.0f);
            elem.V = V_sum;

            T F_avg[3][3] = {{0.0f}};
            for (int g = 0; g < 8; ++g) {
                for (int r = 0; r < 3; ++r) {
                    for (int c = 0; c < 3; ++c) {
                        F_avg[r][c] += 0.125f * gp_hist.F_gp[g][r][c];
                    }
                }
            }
            for (int r = 0; r < 3; ++r) {
                for (int c = 0; c < 3; ++c) {
                    elem.F[r][c] = F_avg[r][c];
                }
            }
            continue;
        }


        T B[6][24], B_mid[6][24], detJ = static_cast<T>(0.0f);
        T v_center[3] = {static_cast<T>(0.0f), static_cast<T>(0.0f), static_cast<T>(0.0f)};
        const int num_elem_nodes = is_tet4 ? 4 : 8;
        const bool has_global_er = (m_erosion_criteria.enable_strain_erosion || m_erosion_criteria.enable_stress_erosion ||
                                    m_erosion_criteria.enable_damage_erosion || m_erosion_criteria.enable_timestep_erosion);
        const T mat_min_vol = static_cast<T>(mat.min_volume_ratio > 0.0f ? mat.min_volume_ratio : 0.02f);
        const T crit_min_vol = m_erosion_criteria.min_volume_ratio > static_cast<T>(0.0f) ? m_erosion_criteria.min_volume_ratio : mat_min_vol;
        const T min_vol_r = is_energetic
            ? static_cast<T>(0.005f)
            : ((has_global_er && mat.min_volume_ratio == 0.02f) ? crit_min_vol : mat_min_vol);

        if (is_tet4) {
            std::memset(B, 0, sizeof(T) * 6 * 24);
            std::memset(B_mid, 0, sizeof(T) * 6 * 24);
            T dN_tet[4][3], V_tet = static_cast<T>(0.0f);
            computeTet4ShapeGradients(x_nodes, dN_tet, V_tet);
            if (V_tet <= static_cast<T>(0.0f) || (elem.V0 > static_cast<T>(1.0e-30f) && (V_tet / elem.V0) <= min_vol_r)) {
                elem.V = V_tet;
                elem.is_eroded = true;
                std::memset(elem.sigma, 0, sizeof(elem.sigma));
                std::memset(elem.s_dev, 0, sizeof(elem.s_dev));
                any_facets_dirty = 1;
                continue;
            }
            elem.V = V_tet;
            detJ = V_tet;
            T dN_tet_mid[4][3], V_tet_mid = static_cast<T>(0.0f);
            computeTet4ShapeGradients(x_mid, dN_tet_mid, V_tet_mid);
            const T (&dN_kin)[4][3] = (V_tet_mid > static_cast<T>(1.0e-18f)) ? dN_tet_mid : dN_tet;
            for (int i = 0; i < 4; ++i) {
                int col = i * 3;
                B[0][col + 0] = dN_tet[i][0];
                B[1][col + 1] = dN_tet[i][1];
                B[2][col + 2] = dN_tet[i][2];
                B[3][col + 0] = dN_tet[i][1]; B[3][col + 1] = dN_tet[i][0];
                B[4][col + 1] = dN_tet[i][2]; B[4][col + 2] = dN_tet[i][1];
                B[5][col + 0] = dN_tet[i][2]; B[5][col + 2] = dN_tet[i][0];
                B_mid[0][col + 0] = dN_kin[i][0];
                B_mid[1][col + 1] = dN_kin[i][1];
                B_mid[2][col + 2] = dN_kin[i][2];
                B_mid[3][col + 0] = dN_kin[i][1]; B_mid[3][col + 1] = dN_kin[i][0];
                B_mid[4][col + 1] = dN_kin[i][2]; B_mid[4][col + 2] = dN_kin[i][1];
                B_mid[5][col + 0] = dN_kin[i][2]; B_mid[5][col + 2] = dN_kin[i][0];
                v_center[0] += v_nodes[i][0];
                v_center[1] += v_nodes[i][1];
                v_center[2] += v_nodes[i][2];
            }
            v_center[0] *= static_cast<T>(0.25f);
            v_center[1] *= static_cast<T>(0.25f);
            v_center[2] *= static_cast<T>(0.25f);
        } else {
            computeHex8BMatrix(x_nodes, B, detJ);
            if (detJ <= static_cast<T>(0.0f) || (elem.V0 > static_cast<T>(1.0e-30f) && (detJ * static_cast<T>(8.0f) / elem.V0) <= min_vol_r)) {
                elem.V = detJ * static_cast<T>(8.0f);
                elem.is_eroded = true;
                std::memset(elem.sigma, 0, sizeof(elem.sigma));
                std::memset(elem.s_dev, 0, sizeof(elem.s_dev));
                any_facets_dirty = 1;
                continue; // Skip force generation and cleanly erode inverted or severely crushed elements
            }
            elem.V = detJ * static_cast<T>(8.0f);
            T detJ_mid = static_cast<T>(0.0f);
            computeHex8BMatrix(x_mid, B_mid, detJ_mid);
            if (detJ_mid <= static_cast<T>(1.0e-15f)) {
                std::memcpy(B_mid, B, sizeof(T) * 6 * 24);
            }
            for (int n = 0; n < 8; ++n) {
                v_center[0] += v_nodes[n][0];
                v_center[1] += v_nodes[n][1];
                v_center[2] += v_nodes[n][2];
            }
            v_center[0] *= static_cast<T>(0.125f);
            v_center[1] *= static_cast<T>(0.125f);
            v_center[2] *= static_cast<T>(0.125f);
        }

        T v_vec[24] = {static_cast<T>(0.0f)};
        for (int n = 0; n < num_elem_nodes; ++n) {
            v_vec[n * 3 + 0] = v_nodes[n][0] - v_center[0];
            v_vec[n * 3 + 1] = v_nodes[n][1] - v_center[1];
            v_vec[n * 3 + 2] = v_nodes[n][2] - v_center[2];
        }

        T strain_rate[6] = {0.0f};
        for (int r = 0; r < 6; ++r) {
            for (int c = 0; c < num_elem_nodes * 3; ++c) {
                strain_rate[r] += B_mid[r][c] * v_vec[c];
            }
        }

        T div_v = strain_rate[0] + strain_rate[1] + strain_rate[2];
        if (std::abs(div_v) * dt < static_cast<T>(1.0e-15f)) {
            div_v = static_cast<T>(0.0f);
        }

        T h_e = is_tet4
              ? computeTet4CharacteristicLength(x_nodes, elem.V)
              : std::cbrt(elem.V > static_cast<T>(1.0e-18f) ? elem.V : static_cast<T>(1.0e-18f));
        v_rel_elem = (elem.V0 > static_cast<T>(1.0e-18f) && elem.V > static_cast<T>(0.0f))
            ? (elem.V / elem.V0) : static_cast<T>(1.0f);

        // Compute effective volumetric ratio J_elem and volumetric strain rate (Puso & Solberg 2006 stabilized Tet4-ANP)
        T J_elem = v_rel_elem;
        if (isTet4ANPElement(elem) && !is_energetic && !elem.is_detached) {
            T J_anp_sum = static_cast<T>(0.0f);
            T div_v_anp_sum = static_cast<T>(0.0f);
            int valid_anp = 0;
            for (int n = 0; n < 4; ++n) {
                int nid = elem.node_ids[n];
                if (m_nodal_vol_ref[nid] > static_cast<T>(1.0e-18f) && m_nodal_vol_cur[nid] > static_cast<T>(1.0e-18f)) {
                    J_anp_sum += m_nodal_vol_cur[nid] / m_nodal_vol_ref[nid];
                    div_v_anp_sum += m_nodal_dvol_dt[nid] / m_nodal_vol_cur[nid];
                    valid_anp++;
                }
            }
            if (valid_anp > 0) {
                T inv_valid = static_cast<T>(1.0f) / static_cast<T>(valid_anp);
                T J_anp = J_anp_sum * inv_valid;
                T div_v_anp = div_v_anp_sum * inv_valid;
                J_elem = static_cast<T>(0.85f) * J_anp + static_cast<T>(0.15f) * v_rel_elem;
                T div_v_eff = static_cast<T>(0.85f) * div_v_anp + static_cast<T>(0.15f) * div_v;
                if (std::abs(div_v_eff) * dt < static_cast<T>(1.0e-15f)) {
                    div_v_eff = static_cast<T>(0.0f);
                }
                T d_div_third = (div_v_eff - div_v) / static_cast<T>(3.0f);
                strain_rate[0] += d_div_third;
                strain_rate[1] += d_div_third;
                strain_rate[2] += d_div_third;
                div_v = div_v_eff;
            }
        }

        T p_constit = -(elem.sigma[0][0] + elem.sigma[1][1] + elem.sigma[2][2]) / static_cast<T>(3.0f) - elem.q_visc;
        T p_prev_elem = p_constit + elem.q_visc;
        cd = computeDilatationalWaveSpeed<T>(mat, J_elem, elem.lambda, p_prev_elem, elem.e_int);
        b1 = static_cast<T>(mat.bulk_viscosity_b1 > 0.0f ? mat.bulk_viscosity_b1 : m_physics_params.bulk_viscosity_b1);
        b2 = static_cast<T>(mat.bulk_viscosity_b2 > 0.0f ? mat.bulk_viscosity_b2 : m_physics_params.bulk_viscosity_b2);

        T rho_curr = density / std::max(static_cast<T>(0.05f), J_elem);
        T q_visc = (div_v < static_cast<T>(0.0f))
                 ? (rho_curr * (-b1 * h_e * div_v * cd + b2 * h_e * h_e * div_v * div_v))
                 : static_cast<T>(0.0f);
        elem.q_visc = q_visc;

        T d_dev[3][3];
        d_dev[0][0] = strain_rate[0] - static_cast<T>(1.0f)/static_cast<T>(3.0f) * div_v;
        d_dev[1][1] = strain_rate[1] - static_cast<T>(1.0f)/static_cast<T>(3.0f) * div_v;
        d_dev[2][2] = strain_rate[2] - static_cast<T>(1.0f)/static_cast<T>(3.0f) * div_v;
        d_dev[0][1] = d_dev[1][0] = static_cast<T>(0.5f) * strain_rate[3];
        d_dev[1][2] = d_dev[2][1] = static_cast<T>(0.5f) * strain_rate[4];
        d_dev[2][0] = d_dev[0][2] = static_cast<T>(0.5f) * strain_rate[5];

        T d_norm_sq = d_dev[0][0]*d_dev[0][0] + d_dev[1][1]*d_dev[1][1] + d_dev[2][2]*d_dev[2][2] +
                      static_cast<T>(2.0f)*(d_dev[0][1]*d_dev[0][1] + d_dev[1][2]*d_dev[1][2] + d_dev[2][0]*d_dev[2][0]);
        T ep_dot = std::sqrt(static_cast<T>(2.0f) / static_cast<T>(3.0f) * d_norm_sq);

        cs_C = m_physics_params.cowper_symonds_C;
        cs_P = m_physics_params.cowper_symonds_P;

        // Energetic solid yield & deterministic Weibull heterogeneity factor
        T dynamic_yield = static_cast<T>(mat.yield_stress);
        bool is_jc = (mat.material_model == MPMMaterialModel::JohnsonCookMieGruneisen && mat.jc_A > static_cast<T>(0.0f));
        T A_mat = is_jc ? static_cast<T>(mat.jc_A) : static_cast<T>(mat.yield_stress);
        T B_mat = is_jc ? static_cast<T>(mat.jc_B) : static_cast<T>(mat.hardening_modulus >= 0.0f ? mat.hardening_modulus : 0.0f);
        T n_exp = is_jc ? static_cast<T>(mat.jc_n) : static_cast<T>(1.0f);
        T C_rate = is_jc ? static_cast<T>(mat.jc_C) : static_cast<T>(0.0f);
        T m_exp = is_jc ? static_cast<T>(mat.jc_m) : static_cast<T>(0.0f);
        T T_melt = static_cast<T>(mat.T_melt > 0.0f ? mat.T_melt : 1793.0f);
        T T_room = static_cast<T>(mat.T_room > 0.0f ? mat.T_room : 293.0f);

        T ep_val = std::max(static_cast<T>(0.0f), elem.ep_bar);
        T hard_term = (B_mat > static_cast<T>(0.0f) && ep_val > static_cast<T>(0.0f))
            ? (B_mat * (n_exp > static_cast<T>(0.0f) ? std::pow(ep_val, n_exp) : static_cast<T>(1.0f)))
            : static_cast<T>(0.0f);
        T sigma_hard = A_mat + hard_term;

        T strain_rate_factor = static_cast<T>(1.0f);
        if (ep_dot > static_cast<T>(1.0e-3f)) {
            if (C_rate > static_cast<T>(0.0f)) {
                T ep_dot_star = std::max(static_cast<T>(1.0f), ep_dot);
                strain_rate_factor += C_rate * std::log(ep_dot_star);
                if (strain_rate_factor < static_cast<T>(0.1f)) strain_rate_factor = static_cast<T>(0.1f);
            } else if (cs_C > static_cast<T>(0.0f) && cs_P > static_cast<T>(0.0f)) {
                strain_rate_factor += std::pow(ep_dot / cs_C, static_cast<T>(1.0f) / cs_P);
            }
        }

        T thermal_factor = static_cast<T>(1.0f);
        if (m_exp > static_cast<T>(0.0f) && T_melt > T_room) {
            T T_star = (elem.temperature - T_room) / (T_melt - T_room);
            T_star = std::max(static_cast<T>(0.0f), std::min(static_cast<T>(1.0f), T_star));
            if (T_star > static_cast<T>(0.0f)) {
                thermal_factor = static_cast<T>(1.0f) - std::pow(T_star, m_exp);
                if (thermal_factor < static_cast<T>(0.01f)) thermal_factor = static_cast<T>(0.01f);
            }
        }
        uint32_t user_seed = static_cast<uint32_t>(m_physics_params.random_seed) * 2654435761u;
        uint32_t elem_seed = user_seed ^ (static_cast<uint32_t>(elem.node_ids[0]) * 73856093u) ^ (static_cast<uint32_t>(elem.node_ids[is_tet4 ? 3 : 6]) * 19349663u) ^ (static_cast<uint32_t>(e) * 83492791u);
        T L_corr = std::max(static_cast<T>(3.0f) * h_e, static_cast<T>(mat.nonlocal_radius));
        T het_factor = computeFEMWeibullFactor(elem_seed, m_physics_params, x0_center[0], x0_center[1], x0_center[2], L_corr, &mat, h_e * h_e * h_e);
        dynamic_yield = std::max(static_cast<T>(1.0f), sigma_hard * strain_rate_factor * thermal_factor);
        if (elem.is_detached) {
            dynamic_yield *= static_cast<T>(0.15f);
        }

        T dN_dx[8][3] = {{static_cast<T>(0.0f)}};
        T dN_dx_mid[8][3] = {{static_cast<T>(0.0f)}};
        for (int i = 0; i < num_elem_nodes; ++i) {
            dN_dx[i][0] = B[0][i * 3 + 0];
            dN_dx[i][1] = B[1][i * 3 + 1];
            dN_dx[i][2] = B[2][i * 3 + 2];
            dN_dx_mid[i][0] = B_mid[0][i * 3 + 0];
            dN_dx_mid[i][1] = B_mid[1][i * 3 + 1];
            dN_dx_mid[i][2] = B_mid[2][i * 3 + 2];
        }

        // 1. Calculate Velocity Gradient Tensor L[3][3] (midpoint kinematics)
        T L[3][3] = {{static_cast<T>(0.0f)}};
        for (int i = 0; i < num_elem_nodes; ++i) {
            for (int r = 0; r < 3; ++r) {
                for (int c = 0; c < 3; ++c) {
                    L[r][c] += (v_nodes[i][r] - v_center[r]) * dN_dx_mid[i][c];
                }
            }
        }

        // 2. Extract Anti-Symmetric Spin Tensor W[3][3]
        T W[3][3];
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) {
                W[r][c] = static_cast<T>(0.5f) * (L[r][c] - L[c][r]);
            }
        }

        // 3. Compute Rotation Angle theta and Rotation Matrix R_dt using Rodrigues' Formula
        T theta_sq = (W[0][1]*W[0][1] + W[1][2]*W[1][2] + W[2][0]*W[2][0]) * (dt * dt);
        T R_dt[3][3] = {
            {static_cast<T>(1.0f), static_cast<T>(0.0f), static_cast<T>(0.0f)},
            {static_cast<T>(0.0f), static_cast<T>(1.0f), static_cast<T>(0.0f)},
            {static_cast<T>(0.0f), static_cast<T>(0.0f), static_cast<T>(1.0f)}
        };

        if (theta_sq > static_cast<T>(1.0e-24f)) {
            T theta = std::sqrt(theta_sq);
            T Omega[3][3];
            for (int r = 0; r < 3; ++r) {
                for (int c = 0; c < 3; ++c) {
                    Omega[r][c] = W[r][c] * dt;
                }
            }

            T c1 = std::sin(theta) / theta;
            T c2 = (static_cast<T>(1.0f) - std::cos(theta)) / theta_sq;

            T Om2[3][3] = {{static_cast<T>(0.0f)}};
            for (int r = 0; r < 3; ++r) {
                for (int c = 0; c < 3; ++c) {
                    for (int k = 0; k < 3; ++k) {
                        Om2[r][c] += Omega[r][k] * Omega[k][c];
                    }
                }
            }

            for (int r = 0; r < 3; ++r) {
                for (int c = 0; c < 3; ++c) {
                    R_dt[r][c] = (r == c ? static_cast<T>(1.0f) : static_cast<T>(0.0f))
                               + c1 * Omega[r][c] + c2 * Om2[r][c];
                }
            }

            // Objective Jaumann Rotation of Deviatoric Stress Tensor: s_dev = R_dt * s_dev * R_dt^T
            T s_temp[3][3] = {{static_cast<T>(0.0f)}};
            for (int r = 0; r < 3; ++r) {
                for (int c = 0; c < 3; ++c) {
                    for (int k = 0; k < 3; ++k) {
                        s_temp[r][c] += R_dt[r][k] * elem.s_dev[k][c];
                    }
                }
            }

            for (int r = 0; r < 3; ++r) {
                for (int c = 0; c < 3; ++c) {
                    elem.s_dev[r][c] = static_cast<T>(0.0f);
                    for (int k = 0; k < 3; ++k) {
                        elem.s_dev[r][c] += s_temp[r][k] * R_dt[c][k];
                    }
                }
            }
        }

        // 4. Update Deformation Gradient Tensor F^{n+1} = (I + L * dt) * F^n
        T F_new[3][3] = {{static_cast<T>(0.0f)}};
        T I_plus_Ldt[3][3];
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) {
                I_plus_Ldt[r][c] = (r == c ? static_cast<T>(1.0f) : static_cast<T>(0.0f)) + L[r][c] * dt;
            }
        }
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) {
                for (int k = 0; k < 3; ++k) {
                    F_new[r][c] += I_plus_Ldt[r][k] * elem.F[k][c];
                }
            }
        }
        if (is_tet4 && !is_energetic && !elem.is_detached) {
            T detF_new = F_new[0][0] * (F_new[1][1] * F_new[2][2] - F_new[1][2] * F_new[2][1])
                       - F_new[0][1] * (F_new[1][0] * F_new[2][2] - F_new[1][2] * F_new[2][0])
                       + F_new[0][2] * (F_new[1][0] * F_new[2][1] - F_new[1][1] * F_new[2][0]);
            if (detF_new > static_cast<T>(1.0e-12f) && J_elem > static_cast<T>(1.0e-12f)) {
                T scale_anp = std::cbrt(J_elem / detF_new);
                for (int r = 0; r < 3; ++r) {
                    for (int c = 0; c < 3; ++c) {
                        F_new[r][c] *= scale_anp;
                    }
                }
            }
        }
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) {
                elem.F[r][c] = F_new[r][c];
            }
        }

        T vol_strain = J_elem - static_cast<T>(1.0f);
        if (std::abs(vol_strain) < static_cast<T>(1.0e-14f)) {
            vol_strain = static_cast<T>(0.0f);
        }

        T p_hydro = static_cast<T>(0.0f);

        // --- Three-Pillar Energetic Material Suite (JWL / Davis / Programmed Burn / Lee-Tarver / CREST) ---
        if (is_energetic) {
            const float v_rel_f = std::max(static_cast<float>(v_rel_elem), 0.02f);
            float lam_curr = static_cast<float>(elem.lambda);
            float lam_new = lam_curr;

            bool is_crest_kinetics = (mat.burn_model == ReactionKinetics::CRESTEntropy) ||
                                     (mat.material_model == MPMMaterialModel::CRESTReactiveBurn && mat.burn_model != ReactionKinetics::LeeTarverODE);
            bool is_lt_kinetics = (mat.burn_model == ReactionKinetics::LeeTarverODE) ||
                                  (mat.material_model == MPMMaterialModel::LeeTarverIgnitionGrowth && mat.burn_model != ReactionKinetics::CRESTEntropy);
            bool use_davis_solid = (mat.solid_model == SolidReactantEOS::DavisSolid) ||
                                   (mat.material_model == MPMMaterialModel::CRESTReactiveBurn);
            const bool awe = is_crest_kinetics && mat.crest_awe_c0 > 0.0f;
            bool use_davis_prod = !awe && ((mat.product_model == DetonationProductEOS::DavisProduct) ||
                                  (mat.material_model == MPMMaterialModel::CRESTReactiveBurn));
            CrestDavis::CRESTSolidParams awe_q{};
            float awe_vtmd = 1.0f;
            if (awe) {
                const float rho0s = (mat.davis_rho0 > 0.0f) ? mat.davis_rho0 : mat.density;
                awe_q = {mat.density, rho0s, mat.crest_awe_K0s, mat.detonation_energy,
                         mat.crest_awe_A1, mat.crest_awe_A2, mat.crest_awe_A3,
                         mat.crest_awe_B1, mat.crest_awe_B2, mat.crest_awe_B3,
                         mat.crest_awe_fc, mat.crest_awe_delta,
                         mat.crest_awe_Gamma1, mat.crest_awe_Gamma2, mat.crest_awe_gamma00, mat.crest_awe_m};
                awe_vtmd = rho0s / mat.density;
            }

            float p_curr_comp = static_cast<float>(-(elem.sigma[0][0] + elem.sigma[1][1] + elem.sigma[2][2]) / static_cast<T>(3.0f));
            if (p_curr_comp < 0.0f) p_curr_comp = 0.0f;

            if (awe) {
                elem.v_min = std::min(elem.v_min, static_cast<T>(v_rel_f));
                elem.s_shock = std::max(elem.s_shock, static_cast<T>(CrestDavis::computeCRESTShockEntropy(static_cast<double>(elem.v_min), awe_q)));
                float e_th_trial = std::max(0.0f, static_cast<float>(elem.e_int) - lam_curr * mat.detonation_energy);
                float p_react_trial = static_cast<float>(CrestDavis::computeCRESTSolidPressure(v_rel_f, e_th_trial, awe_q));
                float p_mech_trial = p_react_trial + static_cast<float>(q_visc);
                float p_eff_comp = (lam_curr <= 1.0e-5f) ? std::max(p_curr_comp, p_mech_trial) : p_mech_trial;
                if (p_eff_comp > 1.0e6f)
                    elem.s_shock = std::max(elem.s_shock, static_cast<T>(CrestDavis::computeCRESTShockEntropyFromPressure(p_eff_comp, awe_q)));
                lam_new = static_cast<float>(CrestDavis::advanceAWECRESTProgress(static_cast<double>(dt), static_cast<double>(elem.s_shock), lam_curr,
                    mat.crest_awe_c0, mat.crest_awe_c1, mat.crest_awe_c2, mat.crest_awe_c3, mat.crest_awe_c6,
                    mat.crest_awe_c8, mat.crest_awe_c9, mat.crest_awe_c10, mat.crest_awe_c11, mat.crest_awe_c12, mat.crest_awe_c13));
            } else if (is_crest_kinetics) {
                elem.v_min = std::min(elem.v_min, static_cast<T>(v_rel_f));
                float s_calc = CrestDavis::computeDavisShockEntropy(
                    static_cast<float>(elem.v_min), mat.davis_c0, mat.davis_s1, mat.davis_gamma0,
                    mat.davis_cv, mat.davis_t0, mat.davis_rho0);
                elem.s_shock = std::max(elem.s_shock, static_cast<T>(s_calc));

                float q_heat_trial = use_davis_prod ? mat.davis_q_det : mat.detonation_energy;
                float e_th_trial = std::max(0.0f, static_cast<float>(elem.e_int) - lam_curr * q_heat_trial);
                float p_react_trial = use_davis_solid
                    ? CrestDavis::computeDavisReactantPressure(v_rel_f, e_th_trial, mat.davis_c0, mat.davis_s1, mat.davis_gamma0, mat.davis_cv, mat.davis_t0, mat.davis_rho0)
                    : JWL::computeSolidReactantPressure(v_rel_f, e_th_trial, mat.mg_c0, mat.mg_s, mat.mg_gamma0, mat.density);
                float p_mech_trial = p_react_trial + static_cast<float>(q_visc);
                float p_eff_comp = (lam_curr <= 1.0e-5f) ? std::max(p_curr_comp, p_mech_trial) : p_mech_trial;
                if (p_eff_comp > 1.0e6f) {
                    float s_p = CrestDavis::computeDavisShockEntropyFromPressure(
                        p_eff_comp, mat.davis_c0, mat.davis_s1, mat.davis_cv, mat.davis_t0, mat.davis_rho0);
                    elem.s_shock = std::max(elem.s_shock, static_cast<T>(s_p));
                }

                lam_new = CrestDavis::advanceCRESTProgress(
                    static_cast<float>(dt), static_cast<float>(elem.s_shock), lam_curr,
                    mat.crest_b1, mat.crest_c1, mat.crest_m1,
                    mat.crest_b2, mat.crest_c2, mat.crest_c3, mat.crest_m2,
                    mat.crest_s0, mat.crest_s_threshold);
            } else if (is_lt_kinetics) {
                const float q_heat_lt = use_davis_prod ? mat.davis_q_det : mat.detonation_energy;
                const float e_th_lt = std::max(0.0f, static_cast<float>(elem.e_int) - lam_curr * q_heat_lt);
                float p_react_trial = (mat.solid_model == SolidReactantEOS::JWLReactant)
                    ? JWL::computeJWLReactantPressure(v_rel_f, e_th_lt, mat.jwlr_A, mat.jwlr_B, mat.jwlr_R1, mat.jwlr_R2, mat.jwlr_omega, mat.jwlr_Cv, mat.jwlr_T0, mat.density)
                    : use_davis_solid
                    ? CrestDavis::computeDavisReactantPressure(v_rel_f, e_th_lt, mat.davis_c0, mat.davis_s1, mat.davis_gamma0, mat.davis_cv, mat.davis_t0, mat.davis_rho0)
                    : JWL::computeSolidReactantPressure(v_rel_f, e_th_lt, mat.mg_c0, mat.mg_s, mat.mg_gamma0, mat.density);
                float p_lt = std::max(p_curr_comp, p_react_trial + static_cast<float>(q_visc));
                lam_new = LeeTarver::advanceLeeTarver(
                    static_cast<float>(dt), lam_curr, v_rel_f, p_lt,
                    mat.lt_I, mat.lt_a, mat.lt_b, mat.lt_x, mat.lt_ig_max,
                    mat.lt_G1, mat.lt_c, mat.lt_d, mat.lt_y, mat.lt_growth_max,
                    mat.lt_G2, mat.lt_e, mat.lt_g, mat.lt_z, mat.lt_comp_min);
            } else {
                // Programmed Wavefront Burn
                float t_arr = static_cast<float>(elem.t_arrival);
                float eff_dx = (mat.cell_dx > 0.0f) ? mat.cell_dx : std::max(2.0f * static_cast<float>(h_e), 0.002f);
                float tau_burn = std::max(static_cast<float>(mat.burn_zone_cells) * eff_dx / std::max(mat.det_vel, 100.0f), mat.tau_burn_min);
                float lam_prog = JWL::computeProgrammedProgress(static_cast<float>(m_sim_time), t_arr, tau_burn);
                lam_new = std::max(lam_curr, lam_prog);
            }

            elem.lambda = static_cast<T>(lam_new);
            float d_lam = std::max(0.0f, lam_new - lam_curr);

            float q_heat = use_davis_prod ? mat.davis_q_det : mat.detonation_energy;
            float e_th = static_cast<float>(elem.e_int) - lam_curr * q_heat;
            float e_prod = e_th + q_heat;

            float p_ambient = 101325.0f;
            const bool use_jwl_reactant = (mat.solid_model == SolidReactantEOS::JWLReactant);
            auto solid_pressure_at = [&](float v) -> float {
                return awe
                    ? (p_ambient + static_cast<float>(CrestDavis::computeCRESTSolidPressure(v, std::max(0.0f, e_th), awe_q)))
                    : use_jwl_reactant
                    ? (p_ambient + JWL::computeJWLReactantPressure(v, e_th, mat.jwlr_A, mat.jwlr_B, mat.jwlr_R1, mat.jwlr_R2, mat.jwlr_omega, mat.jwlr_Cv, mat.jwlr_T0, mat.density))
                    : use_davis_solid
                    ? (p_ambient + CrestDavis::computeDavisReactantPressure(v, e_th, mat.davis_c0, mat.davis_s1, mat.davis_gamma0, mat.davis_cv, mat.davis_t0, mat.davis_rho0))
                    : (p_ambient + JWL::computeSolidReactantPressure(v, e_th, mat.mg_c0, mat.mg_s, mat.mg_gamma0, mat.density));
            };
            auto product_pressure_at = [&](float v) -> float {
                return awe
                    ? JWL::computeJWLProductPressure(v * awe_vtmd, e_prod, mat.jwl_A, mat.jwl_B, mat.jwl_R1, mat.jwl_R2, mat.jwl_omega, static_cast<float>(awe_q.rho0s))
                    : use_davis_prod
                    ? CrestDavis::computeDavisProductPressure(v, e_prod, mat.davis_a, mat.davis_b, mat.davis_k, mat.davis_vc, mat.davis_pc, mat.davis_q_det, mat.davis_rho0)
                    : JWL::computeJWLProductPressure(v, e_prod, mat.jwl_A, mat.jwl_B, mat.jwl_R1, mat.jwl_R2, mat.jwl_omega, mat.density);
            };

            // Lee-Tarver kinetics use the selectable mixture rule (default: pressure equilibrium, volume additive);
            // all other reactive models keep the linear blend.
            const Mixture::Rule mix_rule = is_lt_kinetics
                ? static_cast<Mixture::Rule>(mat.mixture_rule) : Mixture::Rule::LinearBlend;
            const Mixture::Result mix = Mixture::mixturePressure(mix_rule, static_cast<double>(v_rel_f), static_cast<double>(lam_new),
                [&](double v) { return static_cast<double>(solid_pressure_at(static_cast<float>(v))); },
                [&](double v) { return static_cast<double>(product_pressure_at(static_cast<float>(v))); });
            float p_mix = static_cast<float>(mix.p);
            if (!std::isfinite(p_mix)) p_mix = 0.0f;   // numerical guard only; tension is physical and is not clipped
            // Phase pressures at the phase volumes chosen by the mixture rule (used by sound-speed/CFL closures)
            [[maybe_unused]] const float p_solid = solid_pressure_at(static_cast<float>(mix.v_s));
            [[maybe_unused]] const float p_prod = product_pressure_at(static_cast<float>(mix.v_p));

            float rho_eff = (mat.density > 10.0f) ? mat.density : (use_davis_solid ? mat.davis_rho0 : 1630.0f);
            float tr_deps = static_cast<float>(div_v * dt);
            float de_comp = -((p_mix + static_cast<float>(q_visc)) / rho_eff) * tr_deps * v_rel_f;   // PdV work in BOTH directions
            float de_chem = d_lam * q_heat;
            elem.e_int += static_cast<T>(de_comp + de_chem);

            float cv_eff = use_davis_solid ? (mat.davis_cv > 1.0f ? mat.davis_cv : 1000.0f) : (mat.Cp > 1.0f ? mat.Cp : 1000.0f);
            float t0_eff = use_davis_solid ? mat.davis_t0 : mat.T_room;
            elem.temperature = static_cast<T>(t0_eff) + elem.e_int / static_cast<T>(cv_eff);

            p_hydro = static_cast<T>(p_mix) + q_visc;

            T solid_frac = static_cast<T>(1.0f - lam_new);
            for (int r = 0; r < 3; ++r) {
                for (int c = 0; c < 3; ++c) {
                    elem.s_dev[r][c] += static_cast<T>(2.0f) * (solid_frac * G) * d_dev[r][c] * dt;
                }
            }
            if (elem.lambda >= static_cast<T>(0.99f)) {
                for (int r = 0; r < 3; ++r) {
                    for (int c = 0; c < 3; ++c) {
                        elem.s_dev[r][c] = static_cast<T>(0.0f);
                    }
                }
            } else {
                T s_norm = std::sqrt(
                    elem.s_dev[0][0]*elem.s_dev[0][0] + elem.s_dev[1][1]*elem.s_dev[1][1] + elem.s_dev[2][2]*elem.s_dev[2][2] +
                    static_cast<T>(2.0f)*(elem.s_dev[0][1]*elem.s_dev[0][1] + elem.s_dev[1][2]*elem.s_dev[1][2] + elem.s_dev[2][0]*elem.s_dev[2][0])
                );
                T vm_trial = std::sqrt(static_cast<T>(1.5f)) * s_norm;
                T q_yield = solid_frac * dynamic_yield;
                if (vm_trial > q_yield && vm_trial > static_cast<T>(1.0e-6f)) {
                    T scale = q_yield / vm_trial;
                    for (int r = 0; r < 3; ++r) {
                        for (int c = 0; c < 3; ++c) {
                            elem.s_dev[r][c] *= scale;
                        }
                    }
                }
            }
        } else {
            runFEMConstitutivePoint<T>(
                mat, m_physics_params, elem.F, d_dev, div_v, J_elem, dt, h_e, q_visc,
                het_factor, elem.is_detached,
                elem.s_dev, p_constit, p_hydro, elem.ep_bar, elem.damage, elem.lambda,
                elem.temperature, elem.e_int
            );
            if (mat.material_model == MPMMaterialModel::TaitWater ||
                mat.material_model == MPMMaterialModel::IdealGas) {
                elem.q_visc = static_cast<T>(0.0f);
            }
        }

        // Bulk viscosity q_visc is already included hydrostatically inside p_hydro.
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) {
                elem.sigma[r][c] = elem.s_dev[r][c] - (r == c ? p_hydro : static_cast<T>(0.0f));
            }
        }

        T sig_voigt[6] = {
            elem.sigma[0][0], elem.sigma[1][1], elem.sigma[2][2],
            elem.sigma[0][1], elem.sigma[1][2], elem.sigma[2][0]
        };

        T f_elem[24] = {0.0f};
        for (int r = 0; r < num_elem_nodes * 3; ++r) {
            for (int c = 0; c < 6; ++c) {
                f_elem[r] += B[c][r] * sig_voigt[c] * elem.V;
            }
        }
        if (elem.q_visc > static_cast<T>(0.0f) && div_v < static_cast<T>(0.0f)) {
            T dw_visc = elem.q_visc * (-div_v) * elem.V * dt;
#ifdef _OPENMP
            #pragma omp atomic
            m_energy_tracker.E_visc += dw_visc;
#else
            m_energy_tracker.E_visc += dw_visc;
#endif
        }

        for (int n = 0; n < num_elem_nodes; ++n) {
            int nid = elem.node_ids[n];
#ifdef _OPENMP
            #pragma omp atomic
            m_nodes[nid].f_int[0] += f_elem[n * 3 + 0];
            #pragma omp atomic
            m_nodes[nid].f_int[1] += f_elem[n * 3 + 1];
            #pragma omp atomic
            m_nodes[nid].f_int[2] += f_elem[n * 3 + 2];
#else
            m_nodes[nid].f_int[0] += f_elem[n * 3 + 0];
            m_nodes[nid].f_int[1] += f_elem[n * 3 + 1];
            m_nodes[nid].f_int[2] += f_elem[n * 3 + 2];
#endif
        }

        if (!is_tet4) {
            computeHourglassForcesFB(elem, dt, x_nodes, v_nodes, B, dN_dx, detJ, cd, h_e);
        }
    }
    if (any_facets_dirty) {
        m_surface_facets_dirty = true;
    }
}

template <typename T>
void FEMSolver3D<T>::evaluateErosionCriteria() {
    int erosion_occurred_flag = 0;

    if (m_physics_params.enable_nonlocal_damage && m_face_neighbors.size() != m_elements.size() * 6) {
        buildFaceConnectivity();
    }

    if (m_ep_bar_effective.size() < m_elements.size()) {
        m_ep_bar_effective.resize(m_elements.size());
    }
    for (size_t e = 0; e < m_elements.size(); ++e) {
        m_ep_bar_effective[e] = m_elements[e].ep_bar;
    }

    if (m_physics_params.enable_nonlocal_damage) {
        for (size_t e = 0; e < m_elements.size(); ++e) {
            if (m_elements[e].is_eroded) continue;
            const auto& mat = m_material_tables[m_elements[e].mat_id];
            float R_c = mat.nonlocal_radius;
            if (R_c > 1.0e-4f) {
                const bool self_tet = isTet4Element(m_elements[e]);
                const int n_self = self_tet ? 4 : 8;
                const T inv_n_self = self_tet ? static_cast<T>(0.25f) : static_cast<T>(0.125f);
                T c_self[3] = {static_cast<T>(0.0f), static_cast<T>(0.0f), static_cast<T>(0.0f)};
                for (int n = 0; n < n_self; ++n) {
                    int nid = m_elements[e].node_ids[n];
                    c_self[0] += m_nodes[nid].x0[0];
                    c_self[1] += m_nodes[nid].x0[1];
                    c_self[2] += m_nodes[nid].x0[2];
                }
                c_self[0] *= inv_n_self;
                c_self[1] *= inv_n_self;
                c_self[2] *= inv_n_self;

                T w_self = m_elements[e].V0 > static_cast<T>(0.0f) ? m_elements[e].V0 : static_cast<T>(1.0f);
                T w_sum = w_self;
                T val_sum = m_elements[e].ep_bar * w_self;
                T R_sq = std::max(static_cast<T>(1.0e-12f), static_cast<T>(R_c) * static_cast<T>(R_c));

                for (int f = 0; f < 6; ++f) {
                    int nb = m_face_neighbors[e * 6 + f];
                    if (nb >= 0 && nb < static_cast<int>(m_elements.size()) && !m_elements[nb].is_eroded) {
                        const auto& nb_elem = m_elements[nb];
                        const bool nb_tet = isTet4Element(nb_elem);
                        const int n_nb = nb_tet ? 4 : 8;
                        const T inv_n_nb = nb_tet ? static_cast<T>(0.25f) : static_cast<T>(0.125f);
                        T c_nb[3] = {static_cast<T>(0.0f), static_cast<T>(0.0f), static_cast<T>(0.0f)};
                        for (int n = 0; n < n_nb; ++n) {
                            int nid = nb_elem.node_ids[n];
                            c_nb[0] += m_nodes[nid].x0[0];
                            c_nb[1] += m_nodes[nid].x0[1];
                            c_nb[2] += m_nodes[nid].x0[2];
                        }
                        c_nb[0] *= inv_n_nb;
                        c_nb[1] *= inv_n_nb;
                        c_nb[2] *= inv_n_nb;

                        T dx = c_self[0] - c_nb[0];
                        T dy = c_self[1] - c_nb[1];
                        T dz = c_self[2] - c_nb[2];
                        T dist_sq = dx * dx + dy * dy + dz * dz;
                        T w_gauss = std::exp(-dist_sq / R_sq);
                        T w_nb = w_gauss * (nb_elem.V0 > static_cast<T>(0.0f) ? nb_elem.V0 : static_cast<T>(1.0f));
                        w_sum += w_nb;
                        val_sum += w_nb * nb_elem.ep_bar;
                    }
                }
                if (w_sum > static_cast<T>(0.0f)) {
                    m_ep_bar_effective[e] = val_sum / w_sum;
                }
            }
        }
    }

#ifdef _OPENMP
    #pragma omp parallel for reduction(|:erosion_occurred_flag) schedule(guided)
#endif
    for (int e = 0; e < static_cast<int>(m_elements.size()); ++e) {
        auto& elem = m_elements[e];
        if (elem.is_eroded) continue;

        const bool is_tet4 = isTet4Element(elem);
        const auto& mat = m_material_tables[elem.mat_id];
        const bool is_energetic = (mat.material_model == MPMMaterialModel::JWLProgrammedBurn ||
                                   mat.material_model == MPMMaterialModel::CRESTReactiveBurn ||
                                   mat.material_model == MPMMaterialModel::LeeTarverIgnitionGrowth);

        T x_curr[8][3];
        for (int n = 0; n < 8; ++n) {
            int nid = elem.node_ids[n];
            x_curr[n][0] = m_nodes[nid].x[0];
            x_curr[n][1] = m_nodes[nid].x[1];
            x_curr[n][2] = m_nodes[nid].x[2];
        }
        T V_cur = elem.V > static_cast<T>(0.0f) ? elem.V : elem.V0;
        T v_rel = (elem.V0 > static_cast<T>(1.0e-18f)) ? (V_cur / elem.V0) : static_cast<T>(1.0f);

        T L_e = is_tet4 ? computeTet4CharacteristicLength(x_curr, V_cur) : computeHex8CharacteristicLength(x_curr, V_cur);
        T p_elem = -(elem.sigma[0][0] + elem.sigma[1][1] + elem.sigma[2][2]) / static_cast<T>(3.0f) - elem.q_visc;
        T cd = computeDilatationalWaveSpeed<T>(mat, v_rel, elem.lambda, p_elem, elem.e_int);
        T current_dt = L_e / cd;

        const bool check_dt = (mat.enable_timestep_erosion || m_erosion_criteria.enable_timestep_erosion);
        const T mat_eta = (mat.enable_timestep_erosion && mat.timestep_erosion_factor > 1.0e-5f)
            ? static_cast<T>(mat.timestep_erosion_factor) : static_cast<T>(0.0f);
        const T dom_eta = (m_erosion_criteria.enable_timestep_erosion && m_erosion_criteria.timestep_erosion_factor > static_cast<T>(1.0e-5f))
            ? m_erosion_criteria.timestep_erosion_factor : static_cast<T>(0.0f);
        const T eta = std::max(mat_eta, dom_eta);

        T dt0_eff = elem.dt0;
        if (check_dt && eta > static_cast<T>(1.0e-5f) &&
            (dt0_eff <= static_cast<T>(1.0e-12f) || dt0_eff >= static_cast<T>(1.0e20f))) {
            T x_0[8][3];
            for (int n = 0; n < 8; ++n) {
                int nid = elem.node_ids[n];
                x_0[n][0] = m_nodes[nid].x0[0];
                x_0[n][1] = m_nodes[nid].x0[1];
                x_0[n][2] = m_nodes[nid].x0[2];
            }
            T L_e0 = is_tet4 ? computeTet4CharacteristicLength(x_0, elem.V0) : computeHex8CharacteristicLength(x_0, elem.V0);
            T cd0 = computeDilatationalWaveSpeed<T>(mat);
            dt0_eff = L_e0 / cd0;
        }

        if (is_energetic) {
            const T he_max_vol = std::max(static_cast<T>(50.0f), m_erosion_criteria.max_volume_ratio);
            if (elem.V <= static_cast<T>(1.0e-18f) || v_rel <= static_cast<T>(0.005f) || v_rel >= he_max_vol) {
                elem.is_eroded = true;
                elem.mpm_converted = true;
                std::memset(elem.sigma, 0, sizeof(elem.sigma));
                std::memset(elem.s_dev, 0, sizeof(elem.s_dev));
                erosion_occurred_flag = 1;
            }
            continue;
        }

        bool severe_crush = false;
        bool newly_fractured = false;
        const bool global_overrides = (m_erosion_criteria.enable_strain_erosion ||
                                       m_erosion_criteria.enable_stress_erosion ||
                                       m_erosion_criteria.enable_damage_erosion ||
                                       m_erosion_criteria.enable_timestep_erosion);
        const T mat_min_vol = static_cast<T>(mat.min_volume_ratio > 0.0f ? mat.min_volume_ratio : 0.02f);
        const T min_vol_r = (global_overrides && m_erosion_criteria.min_volume_ratio > static_cast<T>(0.0f))
            ? std::max(mat_min_vol, m_erosion_criteria.min_volume_ratio) : mat_min_vol;
        if (elem.V <= static_cast<T>(0.0f) || (elem.V0 > static_cast<T>(1.0e-30f) && (elem.V / elem.V0) <= min_vol_r)) {
            severe_crush = true;
        }
        const T mat_max_vol = static_cast<T>(mat.max_volume_ratio > 1.0f ? mat.max_volume_ratio : 0.0f);
        const T max_vol_r = (global_overrides && m_erosion_criteria.max_volume_ratio > static_cast<T>(1.0f) && mat.max_volume_ratio == 5.00f)
            ? m_erosion_criteria.max_volume_ratio : mat_max_vol;
        if (max_vol_r > static_cast<T>(1.0f) && v_rel >= max_vol_r) {
            newly_fractured = true;
        }

        if (check_dt && eta > static_cast<T>(1.0e-5f)) {
            if (current_dt <= eta * dt0_eff) {
                severe_crush = true;
            }
        }

        const int n_self_er = is_tet4 ? 4 : 8;
        const T inv_n_self_er = is_tet4 ? static_cast<T>(0.25f) : static_cast<T>(0.125f);
        T c_self_er[3] = {static_cast<T>(0.0f), static_cast<T>(0.0f), static_cast<T>(0.0f)};
        for (int n = 0; n < n_self_er; ++n) {
            int nid = elem.node_ids[n];
            c_self_er[0] += m_nodes[nid].x0[0];
            c_self_er[1] += m_nodes[nid].x0[1];
            c_self_er[2] += m_nodes[nid].x0[2];
        }
        c_self_er[0] *= inv_n_self_er;
        c_self_er[1] *= inv_n_self_er;
        c_self_er[2] *= inv_n_self_er;

        uint32_t user_seed = static_cast<uint32_t>(m_physics_params.random_seed) * 2654435761u;
        uint32_t elem_seed = user_seed ^ (static_cast<uint32_t>(elem.node_ids[0]) * 73856093u) ^ (static_cast<uint32_t>(elem.node_ids[is_tet4 ? 3 : 6]) * 19349663u) ^ (static_cast<uint32_t>(e) * 83492791u);
        T L_corr_er = std::max(static_cast<T>(3.0f) * L_e, static_cast<T>(mat.nonlocal_radius));
        T het_factor = computeFEMWeibullFactor(elem_seed, m_physics_params, c_self_er[0], c_self_er[1], c_self_er[2], L_corr_er, &mat, L_e * L_e * L_e);

        // Directional Material Anisotropy (Transverse Isotropy - per-material first, domain fallback)
        T aniso_factor = static_cast<T>(1.0f);
        const bool aniso_on = mat.enable_anisotropy || m_physics_params.enable_anisotropy;
        const T aniso_ratio_val = mat.enable_anisotropy ? static_cast<T>(mat.anisotropy_ratio) : m_physics_params.anisotropy_ratio;
        if (aniso_on && std::abs(aniso_ratio_val - static_cast<T>(1.0f)) > static_cast<T>(1.0e-4f)) {
            T ax = mat.enable_anisotropy ? static_cast<T>(mat.anisotropy_dir[0]) : m_physics_params.anisotropy_dir[0];
            T ay = mat.enable_anisotropy ? static_cast<T>(mat.anisotropy_dir[1]) : m_physics_params.anisotropy_dir[1];
            T az = mat.enable_anisotropy ? static_cast<T>(mat.anisotropy_dir[2]) : m_physics_params.anisotropy_dir[2];
            T alen = std::sqrt(ax * ax + ay * ay + az * az);
            if (alen > static_cast<T>(1.0e-6f)) {
                ax /= alen; ay /= alen; az /= alen;
                T s_a = ax * (elem.sigma[0][0]*ax + elem.sigma[0][1]*ay + elem.sigma[0][2]*az) +
                        ay * (elem.sigma[1][0]*ax + elem.sigma[1][1]*ay + elem.sigma[1][2]*az) +
                        az * (elem.sigma[2][0]*ax + elem.sigma[2][1]*ay + elem.sigma[2][2]*az);
                T s_dev_norm = std::sqrt(elem.sigma[0][0]*elem.sigma[0][0] + elem.sigma[1][1]*elem.sigma[1][1] + elem.sigma[2][2]*elem.sigma[2][2] + 
                                        static_cast<T>(2.0f)*(elem.sigma[0][1]*elem.sigma[0][1] + elem.sigma[1][2]*elem.sigma[1][2] + elem.sigma[2][0]*elem.sigma[2][0]));
                if (s_dev_norm > static_cast<T>(1.0e-6f)) {
                    T xi = std::clamp(std::abs(s_a) / s_dev_norm, static_cast<T>(0.0f), static_cast<T>(1.0f));
                    aniso_factor = static_cast<T>(1.0f) + (aniso_ratio_val - static_cast<T>(1.0f)) * (static_cast<T>(1.0f) - xi * xi);
                }
            }
        }

        // Directional Crack Band Normalization (Bažant formulation)
        T dir_factor = static_cast<T>(1.0f);
        if (mat.directional_crack_band && m_physics_params.enable_directional_crack_band) {
            T sxx = elem.sigma[0][0], syy = elem.sigma[1][1], szz = elem.sigma[2][2];
            T s_max = std::max({std::abs(sxx), std::abs(syy), std::abs(szz)});
            T s_norm = std::sqrt(sxx*sxx + syy*syy + szz*szz + 
                                static_cast<T>(2.0f)*(elem.sigma[0][1]*elem.sigma[0][1] + elem.sigma[1][2]*elem.sigma[1][2] + elem.sigma[2][0]*elem.sigma[2][0]));
            if (s_norm > static_cast<T>(1.0e-6f) && s_max > static_cast<T>(1.0e-6f)) {
                T n_dom = s_max / s_norm;
                dir_factor = std::clamp(n_dom, static_cast<T>(0.57735f), static_cast<T>(1.0f));
            }
        }
        (void)dir_factor;

        bool is_concrete = (mat.material_model == MPMMaterialModel::RHTConcrete ||
                            mat.material_model == MPMMaterialModel::KCConcrete ||
                            mat.material_model == MPMMaterialModel::CSCMConcrete);
        const bool cohesive_active = mat.enable_cohesive_splitting || m_physics_params.enable_cohesive_splitting;

        if (!(cohesive_active && elem.is_detached)) {
            if (mat.enable_strain_erosion || m_erosion_criteria.enable_strain_erosion || cohesive_active) {
                if (is_concrete) {
                    T conc_erosion_strain = static_cast<T>(
                        (mat.enable_strain_erosion && mat.erosion_strain > 0.0f) ? mat.erosion_strain :
                        (m_erosion_criteria.failure_strain > 0.0f ? m_erosion_criteria.failure_strain :
                         (mat.erosion_strain > 0.0f ? mat.erosion_strain : 0.10f)));
                    conc_erosion_strain *= (het_factor * aniso_factor);
                    bool damage_saturated = (elem.damage >= static_cast<T>(0.95f));
                    if ((damage_saturated && m_ep_bar_effective[e] >= conc_erosion_strain) || (elem.ep_bar >= static_cast<T>(1.5f) * conc_erosion_strain)) {
                        newly_fractured = true;
                    }
                } else {
                    T fail_strain = static_cast<T>(
                        (mat.enable_strain_erosion && mat.erosion_strain > 0.0f) ? mat.erosion_strain :
                        ((mat.enable_strain_erosion && mat.failure_strain > 0.0f) ? mat.failure_strain :
                         (m_erosion_criteria.failure_strain > 0.0f ? m_erosion_criteria.failure_strain :
                          (mat.erosion_strain > 0.0f ? mat.erosion_strain : mat.failure_strain))));
                    fail_strain *= (het_factor * aniso_factor);
                    if (fail_strain > static_cast<T>(0.0f) && (m_ep_bar_effective[e] >= fail_strain || elem.ep_bar >= static_cast<T>(2.0f) * fail_strain)) {
                        newly_fractured = true;
                    }
                }
            }

            if (mat.enable_damage_erosion || m_erosion_criteria.enable_damage_erosion || cohesive_active) {
                T max_dmg = static_cast<T>((mat.enable_damage_erosion && mat.max_damage > 0.0f)
                    ? mat.max_damage
                    : ((m_erosion_criteria.max_damage > static_cast<T>(0.0f)) ? m_erosion_criteria.max_damage : static_cast<T>(mat.max_damage > 0.0f ? mat.max_damage : 0.99f)));
                if (elem.damage >= max_dmg) {
                    const T crack_open_r = m_erosion_criteria.crack_open_erosion_ratio;
                    if (crack_open_r <= static_cast<T>(1.0f) || v_rel >= crack_open_r) {
                        newly_fractured = true;
                    }
                }
            }

            if (mat.enable_stress_erosion || m_erosion_criteria.enable_stress_erosion || cohesive_active) {
                T mean_s = (elem.sigma[0][0] + elem.sigma[1][1] + elem.sigma[2][2]) / static_cast<T>(3.0f);
                T fail_stress = static_cast<T>(
                    (mat.enable_stress_erosion && mat.erosion_stress > 0.0f) ? mat.erosion_stress :
                    ((mat.enable_stress_erosion && mat.tensile_failure_stress > 0.0f) ? mat.tensile_failure_stress :
                     (mat.erosion_stress > 0.0f ? mat.erosion_stress :
                      (mat.tensile_failure_stress > 0.0f ? mat.tensile_failure_stress : m_erosion_criteria.tensile_failure_stress))));
                fail_stress *= (het_factor * aniso_factor);
                if (fail_stress > static_cast<T>(0.0f) && mean_s >= fail_stress) {
                    if (!is_concrete || elem.damage >= static_cast<T>(0.95f)) {
                        newly_fractured = true;
                    }
                }
            }
        }

        if (severe_crush) {
            elem.is_eroded = true;
            elem.mpm_converted = false;
            std::memset(elem.sigma, 0, sizeof(elem.sigma));
            std::memset(elem.s_dev, 0, sizeof(elem.s_dev));
            erosion_occurred_flag = 1;
        } else if (newly_fractured) {
            if (cohesive_active && !elem.is_detached) {
                elem.damage = static_cast<T>(1.0f);
                elem.decay_step = 10;
                erosion_occurred_flag = 1;
            } else {
                elem.is_eroded = true;
                elem.mpm_converted = false;
                std::memset(elem.sigma, 0, sizeof(elem.sigma));
                std::memset(elem.s_dev, 0, sizeof(elem.s_dev));
                erosion_occurred_flag = 1;
            }
        }
    }

    const bool global_dt_erosion = m_erosion_criteria.enable_timestep_erosion;
    for (auto& tr : m_trusses) {
        if (tr.is_eroded || tr.L0 <= static_cast<T>(0.0f)) continue;
        const int mid = (tr.mat_id >= 0 && tr.mat_id < static_cast<int>(m_material_tables.size())) ? tr.mat_id : 0;
        const auto& mat = m_material_tables[mid];
        const bool check_dt = mat.enable_timestep_erosion || global_dt_erosion;
        const T eta = global_dt_erosion
            ? static_cast<T>(m_erosion_criteria.timestep_erosion_factor)
            : static_cast<T>(mat.timestep_erosion_factor);
        if (!check_dt || eta <= static_cast<T>(1.0e-5f)) continue;
        int n1 = tr.node_ids[0], n2 = tr.node_ids[1];
        if (n1 < 0 || n1 >= static_cast<int>(m_nodes.size()) || n2 < 0 || n2 >= static_cast<int>(m_nodes.size())) continue;
        T dx = m_nodes[n2].x[0] - m_nodes[n1].x[0];
        T dy = m_nodes[n2].x[1] - m_nodes[n1].x[1];
        T dz = m_nodes[n2].x[2] - m_nodes[n1].x[2];
        T L_cur = std::sqrt(dx*dx + dy*dy + dz*dz);
        if (L_cur <= eta * tr.L0) {
            tr.is_eroded = true;
            tr.sigma = static_cast<T>(0.0f);
            erosion_occurred_flag = 1;
        }
    }

    for (auto& bm : m_beams) {
        if (bm.is_eroded || bm.L0 <= static_cast<T>(0.0f)) continue;
        const int mid = (bm.mat_id >= 0 && bm.mat_id < static_cast<int>(m_material_tables.size())) ? bm.mat_id : 0;
        const auto& mat = m_material_tables[mid];
        const bool check_dt = mat.enable_timestep_erosion || global_dt_erosion;
        const T eta = global_dt_erosion
            ? static_cast<T>(m_erosion_criteria.timestep_erosion_factor)
            : static_cast<T>(mat.timestep_erosion_factor);
        if (!check_dt || eta <= static_cast<T>(1.0e-5f)) continue;
        int n1 = bm.node_ids[0], n2 = bm.node_ids[1];
        if (n1 < 0 || n1 >= static_cast<int>(m_nodes.size()) || n2 < 0 || n2 >= static_cast<int>(m_nodes.size())) continue;
        T dx = m_nodes[n2].x[0] - m_nodes[n1].x[0];
        T dy = m_nodes[n2].x[1] - m_nodes[n1].x[1];
        T dz = m_nodes[n2].x[2] - m_nodes[n1].x[2];
        T L_cur = std::sqrt(dx*dx + dy*dy + dz*dz);
        T d_val = bm.d > static_cast<T>(1.0e-6f) ? bm.d : static_cast<T>(0.012f);
        T dt0_ax = bm.L0;
        T dt0_bn = (bm.L0 * bm.L0) / (static_cast<T>(3.464f) * d_val);
        T dt0_eff = std::min(dt0_ax, dt0_bn);
        T dt_ax = L_cur;
        T dt_bn = (L_cur * L_cur) / (static_cast<T>(3.464f) * d_val);
        T dt_eff = std::min(dt_ax, dt_bn);
        if (dt0_eff > static_cast<T>(0.0f) && dt_eff <= eta * dt0_eff) {
            bm.is_eroded = true;
            bm.N = bm.V2 = bm.V3 = bm.M2 = bm.M3 = bm.T_tor = static_cast<T>(0.0f);
            erosion_occurred_flag = 1;
        }
    }

    bool any_cohesive_splitting = m_physics_params.enable_cohesive_splitting;
    if (!any_cohesive_splitting) {
        for (const auto& mt : m_material_tables) {
            if (mt.enable_cohesive_splitting) { any_cohesive_splitting = true; break; }
        }
    }

    const bool erosion_occurred = (erosion_occurred_flag != 0);
    if (any_cohesive_splitting && erosion_occurred) {
        splitFracturedElementNodes();
    }

    if (erosion_occurred || m_surface_facets_dirty) {
        m_surface_facets_dirty = true;
        processErodedElementsToMPM();
    }
    if (erosion_occurred) {
        computeLumpedMasses();
    }
    updateNodeErosionStatus();
}

template <typename T>
void FEMSolver3D<T>::splitFracturedElementNodes() {
    bool any_cohesive_splitting = m_physics_params.enable_cohesive_splitting;
    if (!any_cohesive_splitting) {
        for (const auto& mt : m_material_tables) {
            if (mt.enable_cohesive_splitting) { any_cohesive_splitting = true; break; }
        }
    }
    if (!any_cohesive_splitting) return;

    if (m_max_nodes_capacity < m_nodes.size() + 4 * m_elements.size()) {
        m_max_nodes_capacity = m_nodes.size() + 4 * m_elements.size();
        m_nodes.reserve(m_max_nodes_capacity);
    }
    if (m_node_elem_ref_count.size() < m_max_nodes_capacity) {
        m_node_elem_ref_count.resize(m_max_nodes_capacity, 0);
    }
    std::fill(m_node_elem_ref_count.begin(), m_node_elem_ref_count.begin() + m_nodes.size(), 0);

    for (const auto& elem : m_elements) {
        if (elem.is_eroded) continue;
        const int num_n = isTet4Element(elem) ? 4 : 8;
        for (int n = 0; n < num_n; ++n) {
            int nid = elem.node_ids[n];
            if (nid >= 0 && nid < static_cast<int>(m_nodes.size())) {
                m_node_elem_ref_count[nid]++;
            }
        }
    }

    bool any_split = false;
    for (size_t e = 0; e < m_elements.size(); ++e) {
        auto& elem = m_elements[e];
        if (elem.is_eroded || elem.is_detached || elem.decay_step < 5) continue;

        elem.is_detached = true;
        elem.damage = static_cast<T>(1.0f);
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) {
                elem.s_dev[r][c] *= static_cast<T>(0.15f);
            }
        }

        const bool is_tet4 = isTet4Element(elem);
        const int num_n = is_tet4 ? 4 : 8;
        T density = (elem.mat_id >= 0 && elem.mat_id < static_cast<int>(m_material_tables.size()))
                    ? static_cast<T>(m_material_tables[elem.mat_id].density)
                    : static_cast<T>(7850.0f);
        T m_elem_node = (density * elem.V0) / static_cast<T>(num_n);

        for (int n = 0; n < num_n; ++n) {
            int old_nid = elem.node_ids[n];
            if (old_nid < 0 || old_nid >= static_cast<int>(m_nodes.size())) continue;
            if (m_node_elem_ref_count[old_nid] > 1 && m_nodes.size() < m_max_nodes_capacity) {
                FEMNode3D<T> new_node = m_nodes[old_nid];
                new_node.m = m_elem_node;
                for (int c = 0; c < 3; ++c) {
                    new_node.f_int[c] = static_cast<T>(0.0f);
                    new_node.f_ext[c] = static_cast<T>(0.0f);
                    new_node.f_contact[c] = static_cast<T>(0.0f);
                }

                m_nodes[old_nid].m = std::max(m_elem_node * static_cast<T>(0.05f), m_nodes[old_nid].m - m_elem_node);
                m_node_elem_ref_count[old_nid]--;

                int new_nid = static_cast<int>(m_nodes.size());
                m_nodes.push_back(new_node);
                m_node_elem_ref_count[new_nid] = 1;

                elem.node_ids[n] = new_nid;
                if (is_tet4 && n == 3) {
                    elem.node_ids[4] = new_nid;
                    elem.node_ids[5] = new_nid;
                    elem.node_ids[6] = new_nid;
                    elem.node_ids[7] = new_nid;
                }
                any_split = true;
            }
        }

        if (m_face_neighbors.size() == m_elements.size() * 6) {
            for (int f = 0; f < 6; ++f) {
                int nb = m_face_neighbors[e * 6 + f];
                if (nb >= 0 && nb < static_cast<int>(m_elements.size())) {
                    for (int nf = 0; nf < 6; ++nf) {
                        if (m_face_neighbors[nb * 6 + nf] == static_cast<int>(e)) {
                            m_face_neighbors[nb * 6 + nf] = -1;
                        }
                    }
                }
                m_face_neighbors[e * 6 + f] = -1;
            }
        }
    }

    if (any_split) {
        if (m_nodal_vol_cur.size() < m_nodes.size()) {
            m_nodal_vol_cur.resize(m_nodes.size(), static_cast<T>(0.0f));
            m_nodal_vol_ref.resize(m_nodes.size(), static_cast<T>(0.0f));
        }
        m_surface_facets_dirty = true;
    }
}

template <typename T>
void FEMSolver3D<T>::syncMaterialTablesToMPM() {
    if (!m_mpm_solver || m_material_tables.empty()) return;
    auto& mpm_mats = m_mpm_solver->getMaterialTables();
    if (m_mpm_synced_fem_mat_count == 0) {
        m_mpm_material_offset = static_cast<int>(mpm_mats.size());
    }
    while (m_mpm_synced_fem_mat_count < m_material_tables.size()) {
        size_t expected_idx = static_cast<size_t>(m_mpm_material_offset) + m_mpm_synced_fem_mat_count;
        if (expected_idx == mpm_mats.size()) {
            mpm_mats.push_back(m_material_tables[m_mpm_synced_fem_mat_count]);
        } else if (expected_idx < mpm_mats.size()) {
            mpm_mats[expected_idx] = m_material_tables[m_mpm_synced_fem_mat_count];
        } else {
            mpm_mats.push_back(m_material_tables[m_mpm_synced_fem_mat_count]);
        }
        m_mpm_synced_fem_mat_count++;
    }
}

template <typename T>
void FEMSolver3D<T>::processErodedElementsToMPM() {
    if (!m_physics_params.convert_failed_elements_to_mpm || !m_mpm_solver) return;
    syncMaterialTablesToMPM();

    if (m_face_neighbors.size() != m_elements.size() * 6) {
        buildFaceConnectivity();
    }

    // Step 1: Identify newly eroded elements that qualify for conversion (exposure / tensile gating)
    std::vector<size_t> ready_elements;
    ready_elements.reserve(m_elements.size() / 16);

    for (size_t e = 0; e < m_elements.size(); ++e) {
        if (m_elements[e].is_eroded && !m_elements[e].mpm_converted) {
            int num_exposed = 0;
            for (int f = 0; f < 6; ++f) {
                int neighbor = m_face_neighbors[e * 6 + f];
                if (neighbor == -1 || m_elements[neighbor].is_eroded) {
                    num_exposed++;
                }
            }
            T V_elem = m_elements[e].V > static_cast<T>(0) ? m_elements[e].V : m_elements[e].V0;
            T V0_elem = m_elements[e].V0 > static_cast<T>(0) ? m_elements[e].V0 : static_cast<T>(1.0e-6f);
            T J_vol = V_elem / V0_elem;
            T mean_s = (m_elements[e].sigma[0][0] + m_elements[e].sigma[1][1] + m_elements[e].sigma[2][2]) / static_cast<T>(3.0f);

            bool is_tensile_failure = (J_vol >= static_cast<T>(0.98f)) || (mean_s >= static_cast<T>(0.0f));
            bool is_sufficiently_exposed = (num_exposed >= 2);

            if (is_tensile_failure || is_sufficiently_exposed) {
                ready_elements.push_back(e);
            }
        }
    }

    if (ready_elements.empty()) return;

    std::vector<MPMParticle3D> new_particles;
    new_particles.reserve(ready_elements.size() * static_cast<size_t>(m_physics_params.mpm_particles_per_failed_element));

    float clumping = std::clamp(static_cast<float>(m_physics_params.debris_clumping), 0.0f, 1.0f);
    int max_clump = std::clamp(m_physics_params.debris_max_clump_size, 1, 64);
    uint32_t user_seed = static_cast<uint32_t>(m_physics_params.random_seed) * 2654435761u;

    if (clumping > 0.001f && max_clump > 1) {
        // Multi-element aggregate clumping across ready elements
        std::unordered_map<size_t, int> elem_to_clump;
        elem_to_clump.reserve(ready_elements.size());
        std::vector<std::vector<size_t>> clumps;
        clumps.reserve(ready_elements.size());

        for (size_t e : ready_elements) {
            if (elem_to_clump.find(e) != elem_to_clump.end()) continue;

            // Start new clump with element e
            std::vector<size_t> current_clump;
            current_clump.push_back(e);
            elem_to_clump[e] = static_cast<int>(clumps.size());

            // BFS expansion across shared faces
            std::vector<size_t> queue;
            queue.push_back(e);
            size_t head = 0;

            while (head < queue.size() && static_cast<int>(current_clump.size()) < max_clump) {
                size_t curr = queue[head++];
                for (int f = 0; f < 6; ++f) {
                    int neighbor = m_face_neighbors[curr * 6 + f];
                    if (neighbor < 0 || neighbor >= static_cast<int>(m_elements.size())) continue;
                    size_t nb_idx = static_cast<size_t>(neighbor);

                    if (m_elements[nb_idx].is_eroded && !m_elements[nb_idx].mpm_converted &&
                        elem_to_clump.find(nb_idx) == elem_to_clump.end()) {
                        // Check stochastic bond retention probability
                        uint32_t bond_seed = user_seed ^ (static_cast<uint32_t>(std::min(curr, nb_idx)) * 73856093u) ^ (static_cast<uint32_t>(std::max(curr, nb_idx)) * 19349663u);
                        bond_seed = (bond_seed ^ 61u) ^ (bond_seed >> 16);
                        bond_seed *= 9u;
                        bond_seed = bond_seed ^ (bond_seed >> 4);
                        bond_seed *= 0x27d4eb2du;
                        bond_seed = bond_seed ^ (bond_seed >> 15);
                        float bond_draw = static_cast<float>(bond_seed & 0xFFFFu) / 65535.0f;

                        if (bond_draw <= clumping) {
                            elem_to_clump[nb_idx] = static_cast<int>(clumps.size());
                            current_clump.push_back(nb_idx);
                            queue.push_back(nb_idx);
                            if (static_cast<int>(current_clump.size()) >= max_clump) break;
                        }
                    }
                }
            }
            clumps.push_back(std::move(current_clump));
        }

        // Process each clump: compute clump COM velocity and convert elements
        for (const auto& clump : clumps) {
            float v_clump_com[3] = {0.0f, 0.0f, 0.0f};
            float total_m = 0.0f;
            for (size_t elem_idx : clump) {
                const auto& elem = m_elements[elem_idx];
                float rho_mat = (elem.mat_id >= 0 && elem.mat_id < static_cast<int>(m_material_tables.size())) ? static_cast<float>(m_material_tables[elem.mat_id].density) : 2400.0f;
                float m_elem = static_cast<float>(elem.V0) * rho_mat;
                if (m_elem <= 0.0f) m_elem = 1.0f;
                total_m += m_elem;
                for (int n = 0; n < 8; ++n) {
                    int nid = elem.node_ids[n];
                    for (int c = 0; c < 3; ++c) {
                        v_clump_com[c] += static_cast<float>(m_nodes[nid].v[c]) * (0.125f * m_elem);
                    }
                }
            }
            if (total_m > 0.0f) {
                float inv_m = 1.0f / total_m;
                v_clump_com[0] *= inv_m;
                v_clump_com[1] *= inv_m;
                v_clump_com[2] *= inv_m;
            }
            for (size_t elem_idx : clump) {
                m_elements[elem_idx].mpm_converted = true;
                convertElementToMPMParticles(m_elements[elem_idx], new_particles, v_clump_com);
            }
        }
    } else {
        // Un-clumped granular / fluid / individual mode (soil, water, sand, or debris_clumping == 0)
        for (size_t e : ready_elements) {
            float v_local[3] = {0.0f, 0.0f, 0.0f};
            int count = 0;
            for (int f = 0; f < 6; ++f) {
                int neighbor = m_face_neighbors[e * 6 + f];
                if (neighbor >= 0 && neighbor < static_cast<int>(m_elements.size()) && m_elements[neighbor].is_eroded) {
                    for (int n = 0; n < 8; ++n) {
                        int nid = m_elements[neighbor].node_ids[n];
                        for (int c = 0; c < 3; ++c) {
                            v_local[c] += static_cast<float>(m_nodes[nid].v[c]) * 0.125f;
                        }
                    }
                    count++;
                }
            }
            const float* p_local = nullptr;
            if (count > 0) {
                float inv_c = 1.0f / static_cast<float>(count);
                v_local[0] *= inv_c; v_local[1] *= inv_c; v_local[2] *= inv_c;
                p_local = v_local;
            }
            m_elements[e].mpm_converted = true;
            convertElementToMPMParticles(m_elements[e], new_particles, p_local);
        }
    }

    if (!new_particles.empty()) {
        m_mpm_solver->addParticlesDirect(new_particles);
    }
}

template <typename T>
void FEMSolver3D<T>::convertElementToMPMParticles(const FEMElement3D<T>& elem, std::vector<MPMParticle3D>& out_particles, const float* v_cluster_com) const {
    const auto& mat = m_material_tables[elem.mat_id];
    const bool is_tet4 = isTet4Element(elem);
    const int num_elem_nodes = is_tet4 ? 4 : 8;
    const float inv_num_nodes = is_tet4 ? 0.25f : 0.125f;

    float density = mat.density > 0.0f ? mat.density : 2400.0f;
    float V_elem = static_cast<float>(elem.V > static_cast<T>(1.0e-18f) ? elem.V : (elem.V0 > static_cast<T>(1.0e-18f) ? elem.V0 : static_cast<T>(1.0e-6f)));
    if (V_elem <= 0.0f) V_elem = 1.0e-6f;

    int np = m_physics_params.mpm_particles_per_failed_element;
    if (np != 1 && np != 8 && np != 27) np = 8;

    float p_mass = (density * V_elem) / static_cast<float>(np);
    float p_vol = V_elem / static_cast<float>(np);

    // Gather nodal positions and velocities
    T x_nodes[8][3]{}, v_nodes[8][3]{};
    float x_elem_com[3] = {0.0f, 0.0f, 0.0f};
    float v_elem_com[3] = {0.0f, 0.0f, 0.0f};
    for (int n = 0; n < num_elem_nodes; ++n) {
        int nid = elem.node_ids[n];
        for (int c = 0; c < 3; ++c) {
            x_nodes[n][c] = m_nodes[nid].x[c];
            v_nodes[n][c] = m_nodes[nid].v[c];
            x_elem_com[c] += static_cast<float>(m_nodes[nid].x[c]) * inv_num_nodes;
            v_elem_com[c] += static_cast<float>(m_nodes[nid].v[c]) * inv_num_nodes;
        }
    }

    auto edge_len = [&](int a, int b) -> float {
        float dx = static_cast<float>(x_nodes[b][0] - x_nodes[a][0]);
        float dy = static_cast<float>(x_nodes[b][1] - x_nodes[a][1]);
        float dz = static_cast<float>(x_nodes[b][2] - x_nodes[a][2]);
        return std::sqrt(dx*dx + dy*dy + dz*dz);
    };

    // Compute deformed element dimensions to handle crushed / flattened elements
    float hx = 0.0f, hy = 0.0f, hz = 0.0f;
    float h_min = 1.0e30f, h_max = 1.0e-5f;
    if (is_tet4) {
        static const int TET_EDGES[6][2] = {{0,1}, {0,2}, {0,3}, {1,2}, {1,3}, {2,3}};
        for (int k = 0; k < 6; ++k) {
            float el = edge_len(TET_EDGES[k][0], TET_EDGES[k][1]);
            h_min = std::min(h_min, el);
            h_max = std::max(h_max, el);
        }
        h_min = std::max(1.0e-5f, h_min);
        hx = hy = hz = h_min;
    } else {
        hx = 0.5f * (edge_len(0, 1) + edge_len(3, 2));
        hy = 0.5f * (edge_len(0, 3) + edge_len(1, 2));
        hz = 0.5f * (edge_len(0, 4) + edge_len(3, 7));
        h_min = std::max(1.0e-5f, std::min({hx, hy, hz}));
        h_max = std::max({hx, hy, hz, 1.0e-5f});
    }
    bool is_flattened = (h_min / h_max < 0.25f) || (elem.V0 > static_cast<T>(1.0e-18f) && (elem.V / elem.V0) < static_cast<T>(0.25f));

    // Clearance-aware geometric contact radius sizing: bounded by deformed minimum gap thickness
    float clearance_factor = (np == 27) ? 0.25f : 0.35f;
    float h_p = std::min(std::cbrt(p_vol) * clearance_factor, 0.38f * h_min);
    if (h_p < 1.0e-4f) h_p = 1.0e-4f;

    // Material-aware acoustic / Gurney velocity physical ceiling
    float E_mat = mat.youngs_modulus > 0.0f ? mat.youngs_modulus : 30.0e9f;
    float rho_mat = mat.density > 0.0f ? mat.density : 2400.0f;
    float c_bulk = std::sqrt(E_mat / (rho_mat > 1.0e-6f ? rho_mat : 2400.0f));
    float v_max_birth = std::clamp(c_bulk * 0.85f, 2000.0f, 3500.0f);
    float max_dev = 0.6f * v_max_birth;

    static const float HEX_NODES_LOCAL[8][3] = {
        {-1,-1,-1}, { 1,-1,-1}, { 1, 1,-1}, {-1, 1,-1},
        {-1,-1, 1}, { 1,-1, 1}, { 1, 1, 1}, {-1, 1, 1}
    };

    // Compute element center spin tensor W_ij for physical vorticity micro-mixing
    float W_spin[3][3] = {{0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f}};
    {
        float L_grad[3][3] = {{0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f}};
        bool valid_grad = false;
        if (is_tet4) {
            T dN_tet[4][3]{}, V_tet = static_cast<T>(0.0f);
            computeTet4ShapeGradients(x_nodes, dN_tet, V_tet);
            if (V_tet > static_cast<T>(1.0e-18f)) {
                for (int a = 0; a < 4; ++a) {
                    for (int r = 0; r < 3; ++r) {
                        for (int c = 0; c < 3; ++c) {
                            L_grad[r][c] += static_cast<float>(v_nodes[a][r]) * static_cast<float>(dN_tet[a][c]);
                        }
                    }
                }
                valid_grad = true;
            }
        } else {
            float J0[3][3] = {{0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f}};
            for (int a = 0; a < 8; ++a) {
                float dN_dxi[3] = {
                    0.125f * HEX_NODES_LOCAL[a][0],
                    0.125f * HEX_NODES_LOCAL[a][1],
                    0.125f * HEX_NODES_LOCAL[a][2]
                };
                for (int r = 0; r < 3; ++r) {
                    for (int c = 0; c < 3; ++c) {
                        J0[r][c] += static_cast<float>(x_nodes[a][r]) * dN_dxi[c];
                    }
                }
            }
            float detJ = J0[0][0]*(J0[1][1]*J0[2][2] - J0[1][2]*J0[2][1])
                       - J0[0][1]*(J0[1][0]*J0[2][2] - J0[1][2]*J0[2][0])
                       + J0[0][2]*(J0[1][0]*J0[2][1] - J0[1][1]*J0[2][0]);
            if (std::abs(detJ) > 1.0e-12f) {
                float inv_det = 1.0f / detJ;
                float invJ[3][3] = {
                    { (J0[1][1]*J0[2][2] - J0[1][2]*J0[2][1]) * inv_det, -(J0[0][1]*J0[2][2] - J0[0][2]*J0[2][1]) * inv_det,  (J0[0][1]*J0[1][2] - J0[0][2]*J0[1][1]) * inv_det},
                    {-(J0[1][0]*J0[2][2] - J0[1][2]*J0[2][0]) * inv_det,  (J0[0][0]*J0[2][2] - J0[0][2]*J0[2][0]) * inv_det, -(J0[0][0]*J0[1][2] - J0[0][2]*J0[1][0]) * inv_det},
                    { (J0[1][0]*J0[2][1] - J0[1][1]*J0[2][0]) * inv_det, -(J0[0][0]*J0[2][1] - J0[0][1]*J0[2][0]) * inv_det,  (J0[0][0]*J0[1][1] - J0[0][1]*J0[1][0]) * inv_det}
                };
                for (int a = 0; a < 8; ++a) {
                    float dN_dxi[3] = {
                        0.125f * HEX_NODES_LOCAL[a][0],
                        0.125f * HEX_NODES_LOCAL[a][1],
                        0.125f * HEX_NODES_LOCAL[a][2]
                    };
                    float dN_dx[3] = {
                        invJ[0][0]*dN_dxi[0] + invJ[0][1]*dN_dxi[1] + invJ[0][2]*dN_dxi[2],
                        invJ[1][0]*dN_dxi[0] + invJ[1][1]*dN_dxi[1] + invJ[1][2]*dN_dxi[2],
                        invJ[2][0]*dN_dxi[0] + invJ[2][1]*dN_dxi[1] + invJ[2][2]*dN_dxi[2]
                    };
                    for (int r = 0; r < 3; ++r) {
                        for (int c = 0; c < 3; ++c) {
                            L_grad[r][c] += static_cast<float>(v_nodes[a][r]) * dN_dx[c];
                        }
                    }
                }
                valid_grad = true;
            }
        }
        if (valid_grad) {
            for (int r = 0; r < 3; ++r) {
                for (int c = 0; c < 3; ++c) {
                    W_spin[r][c] = 0.5f * (L_grad[r][c] - L_grad[c][r]);
                }
            }
        }
    }

    auto hash_jitter = [](uint32_t seed) -> float {
        seed = (seed ^ 61u) ^ (seed >> 16);
        seed *= 9u;
        seed = seed ^ (seed >> 4);
        seed *= 0x27d4eb2du;
        seed = seed ^ (seed >> 15);
        return (static_cast<float>(seed & 0xFFFFu) / 32767.5f) - 1.0f;
    };
    uint32_t user_seed = static_cast<uint32_t>(m_physics_params.random_seed) * 2654435761u;
    uint32_t base_seed = user_seed ^ (static_cast<uint32_t>(elem.node_ids[0]) * 73856093u) ^ (static_cast<uint32_t>(elem.node_ids[is_tet4 ? 3 : 6]) * 19349663u);

    auto push_particle = [&](const float xp[3], const float vp[3]) {
        MPMParticle3D p{};
        p.x[0] = xp[0]; p.x[1] = xp[1]; p.x[2] = xp[2];
        p.v[0] = vp[0]; p.v[1] = vp[1]; p.v[2] = vp[2];
        p.m = p_mass;
        p.V0 = p_vol;
        p.V = p_vol;
        p.lp[0] = h_p; p.lp[1] = h_p; p.lp[2] = h_p;
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) {
                p.sigma[r][c] = 0.0f;
                p.B[r][c] = 0.0f;
                p.L_grad[r][c] = 0.0f;
            }
        }
        p.ep_bar = static_cast<float>(elem.ep_bar);
        p.damage = 1.0f;
        p.temperature = static_cast<float>(elem.temperature);
        p.object_id = elem.mat_id + m_mpm_material_offset;
        p.has_failed = true;
        out_particles.push_back(p);
    };

    if (np == 1) {
        float vp[3] = {v_elem_com[0], v_elem_com[1], v_elem_com[2]};
        if (v_cluster_com != nullptr && m_physics_params.debris_velocity_smoothing > static_cast<T>(1.0e-5f)) {
            float alpha_s = std::clamp(static_cast<float>(m_physics_params.debris_velocity_smoothing), 0.0f, 0.90f);
            for (int c = 0; c < 3; ++c) {
                vp[c] = (1.0f - alpha_s) * vp[c] + alpha_s * v_cluster_com[c];
            }
        }
        float v_mag_sq = vp[0]*vp[0] + vp[1]*vp[1] + vp[2]*vp[2];
        if (v_mag_sq > v_max_birth * v_max_birth) {
            float scale = v_max_birth / std::sqrt(v_mag_sq);
            vp[0] *= scale; vp[1] *= scale; vp[2] *= scale;
        }
        push_particle(x_elem_com, vp);
        return;
    }

    // 27 symmetric S4 barycentric orbits for Tet4 (1 centroid + 4 vertices + 6 edges + 4 faces + 12 (0.5, 0.25, 0.25, 0) permutations)
    static const float TET_27_BASE[27][4] = {
        {0.25f, 0.25f, 0.25f, 0.25f},
        {1.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 1.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 1.0f},
        {0.5f, 0.5f, 0.0f, 0.0f}, {0.5f, 0.0f, 0.5f, 0.0f}, {0.5f, 0.0f, 0.0f, 0.5f},
        {0.0f, 0.5f, 0.5f, 0.0f}, {0.0f, 0.5f, 0.0f, 0.5f}, {0.0f, 0.0f, 0.5f, 0.5f},
        {0.0f, 1.0f/3.0f, 1.0f/3.0f, 1.0f/3.0f}, {1.0f/3.0f, 0.0f, 1.0f/3.0f, 1.0f/3.0f},
        {1.0f/3.0f, 1.0f/3.0f, 0.0f, 1.0f/3.0f}, {1.0f/3.0f, 1.0f/3.0f, 1.0f/3.0f, 0.0f},
        {0.50f, 0.25f, 0.25f, 0.00f}, {0.50f, 0.25f, 0.00f, 0.25f}, {0.50f, 0.00f, 0.25f, 0.25f},
        {0.25f, 0.50f, 0.25f, 0.00f}, {0.25f, 0.50f, 0.00f, 0.25f}, {0.00f, 0.50f, 0.25f, 0.25f},
        {0.25f, 0.25f, 0.50f, 0.00f}, {0.25f, 0.00f, 0.50f, 0.25f}, {0.00f, 0.25f, 0.50f, 0.25f},
        {0.25f, 0.25f, 0.00f, 0.50f}, {0.25f, 0.00f, 0.25f, 0.50f}, {0.00f, 0.25f, 0.25f, 0.50f}
    };

    for (int p_idx = 0; p_idx < np; ++p_idx) {
        float xp[3] = {0.0f, 0.0f, 0.0f};
        float vp[3] = {0.0f, 0.0f, 0.0f};

        if (is_tet4) {
            float w[4]{};
            if (np == 8) {
                const bool corner_biased = (p_idx < 4);
                const int k_prim = p_idx % 4;
                for (int a = 0; a < 4; ++a) {
                    w[a] = corner_biased
                        ? ((a == k_prim) ? 0.58f : 0.14f)
                        : ((a == k_prim) ? 0.07f : 0.31f);
                }
            } else {
                const float contract = 0.62f;
                for (int a = 0; a < 4; ++a) {
                    w[a] = 0.25f + contract * (TET_27_BASE[p_idx][a] - 0.25f);
                }
            }
            float dw[4]{}, dw_mean = 0.0f;
            for (int a = 0; a < 4; ++a) {
                dw[a] = 0.02f * hash_jitter(base_seed ^ (static_cast<uint32_t>(p_idx) * 7919u + static_cast<uint32_t>(a + 1)));
                dw_mean += 0.25f * dw[a];
            }
            for (int a = 0; a < 4; ++a) {
                w[a] += (dw[a] - dw_mean);
                for (int c = 0; c < 3; ++c) {
                    xp[c] += static_cast<float>(x_nodes[a][c]) * w[a];
                    vp[c] += static_cast<float>(v_nodes[a][c]) * w[a];
                }
            }
        } else {
            float xi = 0.0f, eta = 0.0f, zeta = 0.0f;
            float jx = 0.08f * hash_jitter(base_seed ^ (static_cast<uint32_t>(p_idx) * 7919u + 1u));
            float jy = 0.08f * hash_jitter(base_seed ^ (static_cast<uint32_t>(p_idx) * 7919u + 2u));
            float jz = 0.08f * hash_jitter(base_seed ^ (static_cast<uint32_t>(p_idx) * 7919u + 3u));
            if (np == 8) {
                const float g_coord = 0.380f;
                xi   = (HEX_NODES_LOCAL[p_idx][0] + jx) * g_coord;
                eta  = (HEX_NODES_LOCAL[p_idx][1] + jy) * g_coord;
                zeta = (HEX_NODES_LOCAL[p_idx][2] + jz) * g_coord;
            } else {
                // np == 27 contracted 3x3x3 interior lattice
                const float step = 0.50f;
                int ix = (p_idx % 3) - 1;
                int iy = ((p_idx / 3) % 3) - 1;
                int iz = (p_idx / 9) - 1;
                xi   = (static_cast<float>(ix) + 0.5f * jx) * step;
                eta  = (static_cast<float>(iy) + 0.5f * jy) * step;
                zeta = (static_cast<float>(iz) + 0.5f * jz) * step;
            }

            if (is_flattened) {
                if (hz <= hx && hz <= hy) zeta *= 0.15f;
                else if (hx <= hy && hx <= hz) xi *= 0.15f;
                else eta *= 0.15f;
            }

            for (int a = 0; a < 8; ++a) {
                float Na = 0.125f * (1.0f + xi * HEX_NODES_LOCAL[a][0]) *
                                   (1.0f + eta * HEX_NODES_LOCAL[a][1]) *
                                   (1.0f + zeta * HEX_NODES_LOCAL[a][2]);
                for (int c = 0; c < 3; ++c) {
                    xp[c] += static_cast<float>(x_nodes[a][c]) * Na;
                    vp[c] += static_cast<float>(v_nodes[a][c]) * Na;
                }
            }
        }

        // Clumping toward element center-of-mass velocity to suppress unphysical explosive dispersion
        float clumping = std::clamp(static_cast<float>(m_physics_params.debris_clumping >= static_cast<T>(0.0f) ? m_physics_params.debris_clumping : static_cast<T>(0.60f)), 0.0f, 0.95f);
        vp[0] = (1.0f - clumping) * vp[0] + clumping * v_elem_com[0];
        vp[1] = (1.0f - clumping) * vp[1] + clumping * v_elem_com[1];
        vp[2] = (1.0f - clumping) * vp[2] + clumping * v_elem_com[2];

        // Bounded rotational spin from element shearing
        float offset_x = xp[0] - x_elem_com[0];
        float offset_y = xp[1] - x_elem_com[1];
        float offset_z = xp[2] - x_elem_com[2];

        float v_spin_x = W_spin[0][0]*offset_x + W_spin[0][1]*offset_y + W_spin[0][2]*offset_z;
        float v_spin_y = W_spin[1][0]*offset_x + W_spin[1][1]*offset_y + W_spin[1][2]*offset_z;
        float v_spin_z = W_spin[2][0]*offset_x + W_spin[2][1]*offset_y + W_spin[2][2]*offset_z;

        float spin_mag = std::sqrt(v_spin_x*v_spin_x + v_spin_y*v_spin_y + v_spin_z*v_spin_z);
        float v_com_speed = std::sqrt(v_elem_com[0]*v_elem_com[0] + v_elem_com[1]*v_elem_com[1] + v_elem_com[2]*v_elem_com[2]);
        float max_spin = std::max(2.0f, 0.05f * v_com_speed);
        if (spin_mag > max_spin) {
            float scale = max_spin / spin_mag;
            v_spin_x *= scale;
            v_spin_y *= scale;
            v_spin_z *= scale;
        }

        vp[0] += v_spin_x;
        vp[1] += v_spin_y;
        vp[2] += v_spin_z;

        // Inter-element cluster velocity smoothing (controlled independently from intra-element debris_clumping)
        if (v_cluster_com != nullptr && m_physics_params.debris_velocity_smoothing > static_cast<T>(1.0e-5f)) {
            float alpha_s = std::clamp(static_cast<float>(m_physics_params.debris_velocity_smoothing), 0.0f, 0.90f);
            vp[0] = (1.0f - alpha_s) * vp[0] + alpha_s * v_cluster_com[0];
            vp[1] = (1.0f - alpha_s) * vp[1] + alpha_s * v_cluster_com[1];
            vp[2] = (1.0f - alpha_s) * vp[2] + alpha_s * v_cluster_com[2];
        }

        // Filter out single-node hourglassing / rupture singularities
        float diff_x = vp[0] - v_elem_com[0];
        float diff_y = vp[1] - v_elem_com[1];
        float diff_z = vp[2] - v_elem_com[2];
        float diff_sq = diff_x*diff_x + diff_y*diff_y + diff_z*diff_z;
        if (diff_sq > max_dev * max_dev) {
            float scale = max_dev / std::sqrt(diff_sq);
            vp[0] = v_elem_com[0] + diff_x * scale;
            vp[1] = v_elem_com[1] + diff_y * scale;
            vp[2] = v_elem_com[2] + diff_z * scale;
        }

        float v_mag_sq = vp[0]*vp[0] + vp[1]*vp[1] + vp[2]*vp[2];
        if (v_mag_sq > v_max_birth * v_max_birth) {
            float scale = v_max_birth / std::sqrt(v_mag_sq);
            vp[0] *= scale; vp[1] *= scale; vp[2] *= scale;
        }

        // Geometric clearance check against embedded/neighboring rebar & beam elements at birth
        for (const auto& truss : m_trusses) {
            if (truss.is_eroded || truss.node_ids[0] < 0 || truss.node_ids[1] < 0) continue;
            int n1_id = truss.node_ids[0];
            int n2_id = truss.node_ids[1];
            if (n1_id >= static_cast<int>(m_nodes.size()) || n2_id >= static_cast<int>(m_nodes.size())) continue;

            float x1[3] = { static_cast<float>(m_nodes[n1_id].x[0]), static_cast<float>(m_nodes[n1_id].x[1]), static_cast<float>(m_nodes[n1_id].x[2]) };
            float x2[3] = { static_cast<float>(m_nodes[n2_id].x[0]), static_cast<float>(m_nodes[n2_id].x[1]), static_cast<float>(m_nodes[n2_id].x[2]) };

            float ab[3] = { x2[0] - x1[0], x2[1] - x1[1], x2[2] - x1[2] };
            float L2 = ab[0]*ab[0] + ab[1]*ab[1] + ab[2]*ab[2];
            if (L2 < 1.0e-12f) continue;

            float ap[3] = { xp[0] - x1[0], xp[1] - x1[1], xp[2] - x1[2] };
            float t_proj = (ap[0]*ab[0] + ap[1]*ab[1] + ap[2]*ab[2]) / L2;
            if (t_proj < -0.1f || t_proj > 1.1f) continue;
            t_proj = std::clamp(t_proj, 0.0f, 1.0f);

            float xc[3] = { x1[0] + t_proj * ab[0], x1[1] + t_proj * ab[1], x1[2] + t_proj * ab[2] };
            float d_vec[3] = { xp[0] - xc[0], xp[1] - xc[1], xp[2] - xc[2] };
            float dist2 = d_vec[0]*d_vec[0] + d_vec[1]*d_vec[1] + d_vec[2]*d_vec[2];
            float dist = std::sqrt(dist2 > 1.0e-20f ? dist2 : 1.0e-20f);

            float r_rebar = std::sqrt(truss.A > 1.0e-12f ? (static_cast<float>(truss.A) / 3.14159265f) : 0.0001f);
            float min_clearance = r_rebar + h_p + 1.0e-4f;
            if (dist < min_clearance) {
                if (dist > 1.0e-6f) {
                    float scale_push = min_clearance / dist;
                    xp[0] = xc[0] + d_vec[0] * scale_push;
                    xp[1] = xc[1] + d_vec[1] * scale_push;
                    xp[2] = xc[2] + d_vec[2] * scale_push;
                } else {
                    float to_com[3] = { xp[0] - x_elem_com[0], xp[1] - x_elem_com[1], xp[2] - x_elem_com[2] };
                    float to_com_len = std::sqrt(to_com[0]*to_com[0] + to_com[1]*to_com[1] + to_com[2]*to_com[2]);
                    if (to_com_len > 1.0e-6f) {
                        xp[0] = xc[0] + (to_com[0] / to_com_len) * min_clearance;
                        xp[1] = xc[1] + (to_com[1] / to_com_len) * min_clearance;
                        xp[2] = xc[2] + (to_com[2] / to_com_len) * min_clearance;
                    } else {
                        xp[0] += min_clearance;
                    }
                }
            }
        }

        for (const auto& beam : m_beams) {
            if (beam.is_eroded || beam.node_ids[0] < 0 || beam.node_ids[1] < 0) continue;
            int n1_id = beam.node_ids[0];
            int n2_id = beam.node_ids[1];
            if (n1_id >= static_cast<int>(m_nodes.size()) || n2_id >= static_cast<int>(m_nodes.size())) continue;

            float x1[3] = { static_cast<float>(m_nodes[n1_id].x[0]), static_cast<float>(m_nodes[n1_id].x[1]), static_cast<float>(m_nodes[n1_id].x[2]) };
            float x2[3] = { static_cast<float>(m_nodes[n2_id].x[0]), static_cast<float>(m_nodes[n2_id].x[1]), static_cast<float>(m_nodes[n2_id].x[2]) };

            float ab[3] = { x2[0] - x1[0], x2[1] - x1[1], x2[2] - x1[2] };
            float L2 = ab[0]*ab[0] + ab[1]*ab[1] + ab[2]*ab[2];
            if (L2 < 1.0e-12f) continue;

            float ap[3] = { xp[0] - x1[0], xp[1] - x1[1], xp[2] - x1[2] };
            float t_proj = (ap[0]*ab[0] + ap[1]*ab[1] + ap[2]*ab[2]) / L2;
            if (t_proj < -0.1f || t_proj > 1.1f) continue;
            t_proj = std::clamp(t_proj, 0.0f, 1.0f);

            float xc[3] = { x1[0] + t_proj * ab[0], x1[1] + t_proj * ab[1], x1[2] + t_proj * ab[2] };
            float d_vec[3] = { xp[0] - xc[0], xp[1] - xc[1], xp[2] - xc[2] };
            float dist2 = d_vec[0]*d_vec[0] + d_vec[1]*d_vec[1] + d_vec[2]*d_vec[2];
            float dist = std::sqrt(dist2 > 1.0e-20f ? dist2 : 1.0e-20f);

            float r_beam = std::sqrt(beam.A > 1.0e-12f ? (static_cast<float>(beam.A) / 3.14159265f) : 0.0001f);
            float min_clearance = r_beam + h_p + 1.0e-4f;
            if (dist < min_clearance) {
                if (dist > 1.0e-6f) {
                    float scale_push = min_clearance / dist;
                    xp[0] = xc[0] + d_vec[0] * scale_push;
                    xp[1] = xc[1] + d_vec[1] * scale_push;
                    xp[2] = xc[2] + d_vec[2] * scale_push;
                }
            }
        }

        push_particle(xp, vp);
    }
}

template <typename T>
void FEMSolver3D<T>::updateNodeErosionStatus() {
    m_active_elem_count.assign(m_nodes.size(), 0);

    for (const auto& elem : m_elements) {
        if (elem.is_eroded) continue;
        const int num_n = isTet4Element(elem) ? 4 : 8;
        for (int k = 0; k < num_n; ++k) {
            int nid = elem.node_ids[k];
            if (nid >= 0 && nid < static_cast<int>(m_nodes.size())) {
                m_active_elem_count[nid]++;
            }
        }
    }

    for (const auto& truss : m_trusses) {
        if (truss.is_eroded) continue;
        for (int k = 0; k < 2; ++k) {
            int nid = truss.node_ids[k];
            if (nid >= 0 && nid < static_cast<int>(m_nodes.size())) {
                m_active_elem_count[nid]++;
            }
        }
    }

    for (const auto& beam : m_beams) {
        if (beam.is_eroded) continue;
        for (int k = 0; k < 2; ++k) {
            int nid = beam.node_ids[k];
            if (nid >= 0 && nid < static_cast<int>(m_nodes.size())) {
                m_active_elem_count[nid]++;
            }
        }
    }

    bool node_eroded = false;
    for (size_t nid = 0; nid < m_nodes.size(); ++nid) {
        if (!m_nodes[nid].is_eroded && m_active_elem_count[nid] == 0) {
            m_nodes[nid].is_eroded = true;
            m_nodes[nid].v[0] = static_cast<T>(0.0f);
            m_nodes[nid].v[1] = static_cast<T>(0.0f);
            m_nodes[nid].v[2] = static_cast<T>(0.0f);
            m_nodes[nid].a[0] = static_cast<T>(0.0f);
            m_nodes[nid].a[1] = static_cast<T>(0.0f);
            m_nodes[nid].a[2] = static_cast<T>(0.0f);
            m_nodes[nid].f_int[0] = static_cast<T>(0.0f);
            m_nodes[nid].f_int[1] = static_cast<T>(0.0f);
            m_nodes[nid].f_int[2] = static_cast<T>(0.0f);
            m_nodes[nid].f_contact[0] = static_cast<T>(0.0f);
            m_nodes[nid].f_contact[1] = static_cast<T>(0.0f);
            m_nodes[nid].f_contact[2] = static_cast<T>(0.0f);
            node_eroded = true;
        }
    }

    if (node_eroded) {
        m_surface_facets_dirty = true;
    }
}

template <typename T>
void FEMSolver3D<T>::buildFaceConnectivity() {
    m_face_neighbors.assign(m_elements.size() * 6, -1);

    struct QuadKey {
        int n[4];
        bool operator==(const QuadKey& o) const {
            return n[0] == o.n[0] && n[1] == o.n[1] && n[2] == o.n[2] && n[3] == o.n[3];
        }
    };

    struct QuadHasher {
        std::size_t operator()(const QuadKey& k) const {
            std::size_t h = 0;
            for (int i = 0; i < 4; ++i) {
                h ^= std::hash<int>()(k.n[i]) + static_cast<std::size_t>(0x9e3779b9) + (h << 6) + (h >> 2);
            }
            return h;
        }
    };

    struct FaceRef {
        int elem_id;
        int face_id;
    };

    std::unordered_map<QuadKey, FaceRef, QuadHasher> face_map;
    face_map.reserve(m_elements.size() * 3);

    static const int HEX_FACES[6][4] = {
        {0, 3, 2, 1}, {4, 5, 6, 7}, {0, 1, 5, 4},
        {1, 2, 6, 5}, {2, 3, 7, 6}, {3, 0, 4, 7}
    };
    static const int TET_FACES[4][3] = {
        {0, 2, 1}, {0, 1, 3}, {1, 2, 3}, {2, 0, 3}
    };

    for (int e = 0; e < static_cast<int>(m_elements.size()); ++e) {
        const auto& elem = m_elements[e];
        const bool is_tet4 = isTet4Element(elem);
        const int num_faces = is_tet4 ? 4 : 6;
        for (int f = 0; f < num_faces; ++f) {
            QuadKey key;
            if (is_tet4) {
                key.n[0] = elem.node_ids[TET_FACES[f][0]];
                key.n[1] = elem.node_ids[TET_FACES[f][1]];
                key.n[2] = elem.node_ids[TET_FACES[f][2]];
                key.n[3] = -1;
            } else {
                for (int k = 0; k < 4; ++k) key.n[k] = elem.node_ids[HEX_FACES[f][k]];
            }
            std::sort(key.n, key.n + 4);

            auto it = face_map.find(key);
            if (it != face_map.end()) {
                int other_e = it->second.elem_id;
                int other_f = it->second.face_id;
                m_face_neighbors[e * 6 + f] = other_e;
                m_face_neighbors[other_e * 6 + other_f] = e;
            } else {
                face_map[key] = {e, f};
            }
        }
    }
}

template <typename T>
void FEMSolver3D<T>::extractBoundaryFacets() {
    m_surface_facets.clear();
    if (m_elements.empty()) {
        m_surface_facets_dirty = false;
        return;
    }

    if (m_face_neighbors.size() != m_elements.size() * 6) {
        buildFaceConnectivity();
    }

    static const int HEX_FACES[6][4] = {
        {0, 3, 2, 1}, {4, 5, 6, 7}, {0, 1, 5, 4},
        {1, 2, 6, 5}, {2, 3, 7, 6}, {3, 0, 4, 7}
    };
    static const int TET_FACES[4][3] = {
        {0, 2, 1}, {0, 1, 3}, {1, 2, 3}, {2, 0, 3}
    };

    for (int e = 0; e < static_cast<int>(m_elements.size()); ++e) {
        const auto& elem = m_elements[e];
        if (elem.is_eroded) continue;

        const bool is_tet4 = isTet4Element(elem);
        const int num_faces = is_tet4 ? 4 : 6;
        for (int f = 0; f < num_faces; ++f) {
            int neighbor = m_face_neighbors[e * 6 + f];
            bool is_boundary = (neighbor == -1 || m_elements[neighbor].is_eroded || elem.is_detached || m_elements[neighbor].is_detached);

            if (is_boundary) {
                FEMFacet3D<T> facet{};
                if (is_tet4) {
                    facet.node_ids[0] = elem.node_ids[TET_FACES[f][0]];
                    facet.node_ids[1] = elem.node_ids[TET_FACES[f][1]];
                    facet.node_ids[2] = elem.node_ids[TET_FACES[f][2]];
                    facet.node_ids[3] = facet.node_ids[2];
                } else {
                    for (int k = 0; k < 4; ++k) {
                        facet.node_ids[k] = elem.node_ids[HEX_FACES[f][k]];
                    }
                }
                facet.element_id = e;
                facet.part_id = elem.part_id;

                const auto& p0 = m_nodes[facet.node_ids[0]].x;
                const auto& p1 = m_nodes[facet.node_ids[1]].x;
                const auto& p2 = m_nodes[facet.node_ids[2]].x;
                const auto& p3 = m_nodes[facet.node_ids[3]].x;

                T v01[3] = {p1[0]-p0[0], p1[1]-p0[1], p1[2]-p0[2]};
                T v03[3] = {p3[0]-p0[0], p3[1]-p0[1], p3[2]-p0[2]};
                T n1[3] = {
                    v01[1]*v03[2] - v01[2]*v03[1],
                    v01[2]*v03[0] - v01[0]*v03[2],
                    v01[0]*v03[1] - v01[1]*v03[0]
                };

                T v23[3] = {p3[0]-p2[0], p3[1]-p2[1], p3[2]-p2[2]};
                T v21[3] = {p1[0]-p2[0], p1[1]-p2[1], p1[2]-p2[2]};
                T n2[3] = {
                    v23[1]*v21[2] - v23[2]*v21[1],
                    v23[2]*v21[0] - v23[0]*v21[2],
                    v23[0]*v21[1] - v23[1]*v21[0]
                };

                T n_sum[3] = {n1[0]+n2[0], n1[1]+n2[1], n1[2]+n2[2]};
                T mag = std::sqrt(n_sum[0]*n_sum[0] + n_sum[1]*n_sum[1] + n_sum[2]*n_sum[2]);
                if (mag > static_cast<T>(1.0e-12f)) {
                    facet.normal[0] = n_sum[0] / mag;
                    facet.normal[1] = n_sum[1] / mag;
                    facet.normal[2] = n_sum[2] / mag;
                    facet.area = static_cast<T>(0.5f) * mag;
                } else {
                    facet.normal[0] = 0.0f; facet.normal[1] = 0.0f; facet.normal[2] = 1.0f;
                    facet.area = 0.0f;
                }

                T margin = static_cast<T>(0.05f) * std::sqrt(facet.area > static_cast<T>(0.0f) ? facet.area : static_cast<T>(1.0e-4f));
                for (int c = 0; c < 3; ++c) {
                    facet.bbox_min[c] = std::min({p0[c], p1[c], p2[c], p3[c]}) - margin;
                    facet.bbox_max[c] = std::max({p0[c], p1[c], p2[c], p3[c]}) + margin;
                }

                m_surface_facets.push_back(facet);
            }
        }
    }

    m_surface_facets_dirty = false;
}

template <typename T>
void FEMSolver3D<T>::updateKinematicsCentralDifference(T dt) {
    (void)dt;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (int nid = 0; nid < static_cast<int>(m_nodes.size()); ++nid) {
        auto& node = m_nodes[nid];
        if (node.m <= static_cast<T>(1.0e-12f) || node.is_eroded) continue;

        for (int c = 0; c < 3; ++c) {
            if (node.is_fixed[c]) {
                node.v[c] = static_cast<T>(0.0f);
                node.a[c] = static_cast<T>(0.0f);
                continue;
            }
            if (node.is_prescribed[c]) {
                node.a[c] = static_cast<T>(0.0f);
                continue;
            }

            T f_net = node.f_ext[c] - node.f_int[c] + node.f_contact[c];
            node.a[c] = f_net / node.m;
        }
    }
}

template <typename T>
void FEMSolver3D<T>::computeGlobalEnergy() {
    T e_kin = static_cast<T>(0.0f);
    T e_int = static_cast<T>(0.0f);

#ifdef _OPENMP
    #pragma omp parallel for reduction(+:e_kin) schedule(static)
#endif
    for (int nid = 0; nid < static_cast<int>(m_nodes.size()); ++nid) {
        const auto& node = m_nodes[nid];
        T v2 = node.v[0]*node.v[0] + node.v[1]*node.v[1] + node.v[2]*node.v[2];
        e_kin += static_cast<T>(0.5f) * node.m * v2;
    }

    for (const auto& rnode : m_rot_nodes) {
        T w2 = rnode.omega[0]*rnode.omega[0] + rnode.omega[1]*rnode.omega[1] + rnode.omega[2]*rnode.omega[2];
        e_kin += static_cast<T>(0.5f) * rnode.I_rot * w2;
    }

#ifdef _OPENMP
    #pragma omp parallel for reduction(+:e_int) schedule(guided)
#endif
    for (int e = 0; e < static_cast<int>(m_elements.size()); ++e) {
        const auto& elem = m_elements[e];
        if (elem.is_eroded) continue;
        T s00 = elem.sigma[0][0]; T s11 = elem.sigma[1][1]; T s22 = elem.sigma[2][2];
        T s01 = elem.sigma[0][1]; T s12 = elem.sigma[1][2]; T s20 = elem.sigma[2][0];
        const auto& mat = m_material_tables[elem.mat_id];
        T E = static_cast<T>(mat.youngs_modulus > 0.0f ? mat.youngs_modulus : 210.0e9f);
        T nu = static_cast<T>(mat.poissons_ratio);
        T G = E / (static_cast<T>(2.0f) * (static_cast<T>(1.0f) + nu));
        T K = E / (static_cast<T>(3.0f) * (static_cast<T>(1.0f) - static_cast<T>(2.0f) * nu));

        T s_dev00 = s00 - (s00+s11+s22)/3.0f;
        T s_dev11 = s11 - (s00+s11+s22)/3.0f;
        T s_dev22 = s22 - (s00+s11+s22)/3.0f;
        T p = (s00+s11+s22)/3.0f + elem.q_visc;

        T w_dev = (s_dev00*s_dev00 + s_dev11*s_dev11 + s_dev22*s_dev22 + 2.0f*(s01*s01 + s12*s12 + s20*s20)) / (4.0f * G);
        T w_vol = (p * p) / (2.0f * K);

        // Since spatial velocity gradient integration accumulates logarithmic strain (d_eps = dV / V),
        // the exact mechanical work integral int(-sigma dV) maps to 0.5*(sigma^2/M)*V0 * (V/V0)^(2/3).
        T V_ref = elem.V0 > static_cast<T>(1.0e-18f) ? elem.V0 : elem.V;
        T J_cur = (V_ref > static_cast<T>(1.0e-18f) && elem.V > static_cast<T>(1.0e-18f)) ? (elem.V / V_ref) : static_cast<T>(1.0f);
        T V_work = V_ref * std::cbrt(J_cur * J_cur);
        e_int += (w_dev + w_vol) * V_work;
    }

    for (const auto& tr : m_trusses) {
        if (tr.is_eroded) continue;
        const auto& mat = m_material_tables[tr.mat_id];
        T E = static_cast<T>(mat.youngs_modulus > 0.0f ? mat.youngs_modulus : 200.0e9f);
        e_int += static_cast<T>(0.5f) * (tr.sigma * tr.sigma / E) * tr.A * tr.L0;
    }

    for (const auto& bm : m_beams) {
        if (bm.is_eroded) continue;
        const auto& mat = m_material_tables[bm.mat_id];
        T E = static_cast<T>(mat.youngs_modulus > 0.0f ? mat.youngs_modulus : 200.0e9f);
        T nu = static_cast<T>(mat.poissons_ratio);
        T G = E / (static_cast<T>(2.0f) * (static_cast<T>(1.0f) + nu));
        if (bm.A > static_cast<T>(1.0e-12f)) {
            e_int += static_cast<T>(0.5f) * (bm.N * bm.N / (E * bm.A)) * bm.L0;
            if (G > static_cast<T>(1.0f)) {
                e_int += static_cast<T>(0.5f) * ((bm.V2 * bm.V2 + bm.V3 * bm.V3) / (static_cast<T>(0.90f) * G * bm.A)) * bm.L0;
            }
        }
        if (bm.I2 > static_cast<T>(1.0e-16f)) {
            e_int += static_cast<T>(0.5f) * (bm.M2 * bm.M2 / (E * bm.I2)) * bm.L0;
        }
        if (bm.I3 > static_cast<T>(1.0e-16f)) {
            e_int += static_cast<T>(0.5f) * (bm.M3 * bm.M3 / (E * bm.I3)) * bm.L0;
        }
        if (bm.J > static_cast<T>(1.0e-16f) && G > static_cast<T>(1.0f)) {
            e_int += static_cast<T>(0.5f) * (bm.T_tor * bm.T_tor / (G * bm.J)) * bm.L0;
        }
    }

    m_energy_tracker.E_kin = e_kin;
    m_energy_tracker.E_int = e_int;
    m_energy_tracker.E_total = e_kin + e_int + m_energy_tracker.E_visc + m_energy_tracker.E_hg;

    if (m_energy_tracker.E_0 <= static_cast<T>(1.0e-12f)) {
        m_energy_tracker.E_0 = m_energy_tracker.E_total > static_cast<T>(1.0e-12f) ? m_energy_tracker.E_total : static_cast<T>(1.0f);
    }
}

template <typename T>
T FEMSolver3D<T>::computeStepSize(T cfl) const {
    T min_dt = static_cast<T>(1.0e30f);

#ifdef _OPENMP
    #pragma omp parallel for reduction(min:min_dt) schedule(guided)
#endif
    for (int e = 0; e < static_cast<int>(m_elements.size()); ++e) {
        const auto& elem = m_elements[e];
        if (elem.is_eroded) continue;

        T x_curr[8][3];
        for (int n = 0; n < 8; ++n) {
            int nid = elem.node_ids[n];
            x_curr[n][0] = m_nodes[nid].x[0];
            x_curr[n][1] = m_nodes[nid].x[1];
            x_curr[n][2] = m_nodes[nid].x[2];
        }
        T V_cur = elem.V > static_cast<T>(0.0f) ? elem.V : elem.V0;
        T L_e = isTet4Element(elem) ? computeTet4CharacteristicLength(x_curr, V_cur) : computeHex8CharacteristicLength(x_curr, V_cur);

        const auto& mat = m_material_tables[elem.mat_id];
        T v_rel = (elem.V0 > static_cast<T>(1.0e-18f)) ? (V_cur / elem.V0) : static_cast<T>(1.0f);
        T p_elem = -(elem.sigma[0][0] + elem.sigma[1][1] + elem.sigma[2][2]) / static_cast<T>(3.0f) - elem.q_visc;
        T cd = computeDilatationalWaveSpeed<T>(mat, v_rel, elem.lambda, p_elem, elem.e_int);

        T dt_e = cfl * (L_e / cd);
        if (dt_e > static_cast<T>(0.0f) && dt_e < min_dt) min_dt = dt_e;
    }

    for (const auto& truss : m_trusses) {
        if (truss.is_eroded || truss.L0 <= static_cast<T>(0.0f)) continue;
        int n1 = truss.node_ids[0];
        int n2 = truss.node_ids[1];
        T L = truss.L0;
        if (n1 >= 0 && n1 < static_cast<int>(m_nodes.size()) && n2 >= 0 && n2 < static_cast<int>(m_nodes.size())) {
            T dx = m_nodes[n2].x[0] - m_nodes[n1].x[0];
            T dy = m_nodes[n2].x[1] - m_nodes[n1].x[1];
            T dz = m_nodes[n2].x[2] - m_nodes[n1].x[2];
            T L_cur = std::sqrt(dx*dx + dy*dy + dz*dz);
            if (L_cur > static_cast<T>(1.0e-12f)) L = L_cur;
        }
        const auto& mat = m_material_tables[truss.mat_id];
        T E = static_cast<T>(mat.youngs_modulus > 0.0f ? mat.youngs_modulus : 200.0e9f);
        T density = static_cast<T>(mat.density > 0.0f ? mat.density : 7850.0f);
        T cd = std::sqrt(E / density);
        T dt_t = cfl * (L / (cd > static_cast<T>(1.0f) ? cd : static_cast<T>(5000.0f)));
        if (dt_t > static_cast<T>(0.0f) && dt_t < min_dt) min_dt = dt_t;
    }

    for (const auto& beam : m_beams) {
        if (beam.is_eroded || beam.L0 <= static_cast<T>(0.0f)) continue;
        int n1 = beam.node_ids[0];
        int n2 = beam.node_ids[1];
        T L = beam.L0;
        if (n1 >= 0 && n1 < static_cast<int>(m_nodes.size()) && n2 >= 0 && n2 < static_cast<int>(m_nodes.size())) {
            T dx = m_nodes[n2].x[0] - m_nodes[n1].x[0];
            T dy = m_nodes[n2].x[1] - m_nodes[n1].x[1];
            T dz = m_nodes[n2].x[2] - m_nodes[n1].x[2];
            T L_cur = std::sqrt(dx*dx + dy*dy + dz*dz);
            if (L_cur > static_cast<T>(1.0e-12f)) L = L_cur;
        }
        const auto& mat = m_material_tables[beam.mat_id];
        T E = static_cast<T>(mat.youngs_modulus > 0.0f ? mat.youngs_modulus : 200.0e9f);
        T density = static_cast<T>(mat.density > 0.0f ? mat.density : 7850.0f);
        T cd = std::sqrt(E / density);
        T dt_axial = L / (cd > static_cast<T>(1.0f) ? cd : static_cast<T>(5000.0f));
        T d_val = beam.d > static_cast<T>(1e-6f) ? beam.d : static_cast<T>(0.012f);
        T dt_bending = (L * L) / (static_cast<T>(3.464f) * d_val * cd);
        T dt_b = cfl * std::min(dt_axial, dt_bending);
        if (dt_b > static_cast<T>(0.0f) && dt_b < min_dt) min_dt = dt_b;
    }

    return (min_dt < static_cast<T>(1.0e30f)) ? min_dt : (m_last_dt > static_cast<T>(0.0f) ? m_last_dt : static_cast<T>(1.0e-6f));
}

template <typename T>
void FEMSolver3D<T>::syncElementPinballsCPU(T dt) {
    const size_t num_elems = m_elements.size();
    if (num_elems == 0) return;
    if (m_face_neighbors.size() != num_elems * 6) {
        buildFaceConnectivity();
    }
    if (m_pinballs.size() != num_elems) {
        m_pinballs.assign(num_elems, FEMPinball3D<T>{});
    }

    const bool erode_to_pb = m_erosion_criteria.erode_to_pinballs;
    const T dt_safe = (dt > static_cast<T>(1.0e-12f)) ? dt : static_cast<T>(1.0e-12f);
    const T restitution = std::max(static_cast<T>(0.0f), static_cast<T>(1.0f) - static_cast<T>(2.0f) * m_contact_damping);
    const bool any_domain_bc = (m_domain_bc[0] | m_domain_bc[1] | m_domain_bc[2] |
                                m_domain_bc[3] | m_domain_bc[4] | m_domain_bc[5]) != 0;

#ifdef _OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (int e = 0; e < static_cast<int>(num_elems); ++e) {
        const auto& elem = m_elements[e];
        auto& pb = m_pinballs[e];
        const bool is_tet = isTet4Element(elem);

        if (!elem.is_eroded) {
            const int n_faces = is_tet ? 4 : 6;
            bool exposed = false;
            for (int f = 0; f < n_faces; ++f) {
                const int nb = m_face_neighbors[static_cast<size_t>(e) * 6 + f];
                if (nb < 0 || nb >= static_cast<int>(num_elems) || m_elements[nb].is_eroded) {
                    exposed = true;
                    break;
                }
            }
            // Keep ALL intact elements active in the spatial hash so detached fragments cannot
            // tunnel through solid interiors; interior-vs-interior pairs are skipped in resolve.
            T x_c[3], v_c[3], r_c, tw[4];
            computeElementPinballGeometry<T>(elem, m_nodes.data(), m_pinball_radius_scale, is_tet, x_c, v_c, r_c, tw);
            const T rho0 = (elem.mat_id >= 0 && elem.mat_id < static_cast<int>(m_material_tables.size()))
                ? static_cast<T>(m_material_tables[elem.mat_id].density) : static_cast<T>(7850.0f);
            pb.x[0] = x_c[0]; pb.x[1] = x_c[1]; pb.x[2] = x_c[2];
            pb.v[0] = v_c[0]; pb.v[1] = v_c[1]; pb.v[2] = v_c[2];
            pb.m = std::max(rho0 * elem.V0, static_cast<T>(1.0e-15f));
            pb.R = r_c;
            pb.temperature = elem.temperature;
            pb.elem_id = e;
            pb.part_id = elem.part_id;
            pb.mat_id = elem.mat_id;
            pb.tet_w[0] = tw[0]; pb.tet_w[1] = tw[1]; pb.tet_w[2] = tw[2]; pb.tet_w[3] = tw[3];
            pb.flags = FEM_PINBALL_ACTIVE | (exposed ? FEM_PINBALL_EXPOSED : 0u) | (is_tet ? FEM_PINBALL_TET4 : 0u);
        } else {
            if (!erode_to_pb) {
                pb.flags = 0u;
                continue;
            }
            if (!(pb.flags & FEM_PINBALL_FREE_DEBRIS)) {
                // Newly eroded: latch pre-erosion centroid, velocity, mass, radius, temperature
                T x_c[3], v_c[3], r_c, tw[4];
                computeElementPinballGeometry<T>(elem, m_nodes.data(), m_pinball_radius_scale, is_tet, x_c, v_c, r_c, tw);
                const T rho0 = (elem.mat_id >= 0 && elem.mat_id < static_cast<int>(m_material_tables.size()))
                    ? static_cast<T>(m_material_tables[elem.mat_id].density) : static_cast<T>(7850.0f);
                pb.x[0] = x_c[0]; pb.x[1] = x_c[1]; pb.x[2] = x_c[2];
                pb.v[0] = v_c[0]; pb.v[1] = v_c[1]; pb.v[2] = v_c[2];
                pb.m = std::max(rho0 * elem.V0, static_cast<T>(1.0e-15f));
                const T V_cur_clamped = std::max(std::min(elem.V, elem.V0), static_cast<T>(0.10f) * elem.V0);
                const T vol_ratio_cbrt = (elem.V0 > static_cast<T>(1.0e-30f)) ? std::cbrt(V_cur_clamped / elem.V0) : static_cast<T>(1.0f);
                pb.R = static_cast<T>(0.85f) * r_c * vol_ratio_cbrt;
                pb.temperature = elem.temperature;
                pb.elem_id = e;
                pb.part_id = elem.part_id;
                pb.mat_id = elem.mat_id;
                pb.flags = FEM_PINBALL_ACTIVE | FEM_PINBALL_FREE_DEBRIS | (is_tet ? FEM_PINBALL_TET4 : 0u);
            } else if (pb.flags & FEM_PINBALL_ACTIVE) {
                // Advance free debris ballistically + CFL realizability velocity guard
                const T v2 = pb.v[0] * pb.v[0] + pb.v[1] * pb.v[1] + pb.v[2] * pb.v[2];
                if (!std::isfinite(v2)) {
                    pb.flags &= ~FEM_PINBALL_ACTIVE;
                    continue;
                }
                const T v_cfl_cap = (pb.R > static_cast<T>(1.0e-9f)) ? (pb.R / dt_safe) : static_cast<T>(1.0e6f);
                if (v2 > v_cfl_cap * v_cfl_cap) {
                    const T sc = v_cfl_cap / std::sqrt(v2);
                    pb.v[0] *= sc; pb.v[1] *= sc; pb.v[2] *= sc;
                }
                pb.x[0] += pb.v[0] * dt;
                pb.x[1] += pb.v[1] * dt;
                pb.x[2] += pb.v[2] * dt;
                if (any_domain_bc) {
                    applyPinballDomainBC<T>(
                        pb.x, pb.v, pb.R, pb.flags,
                        m_xmin, m_xmax, m_ymin, m_ymax, m_zmin, m_zmax,
                        m_domain_bc, m_friction_kinetic, restitution);
                }
            }
        }
    }
}

template <typename T>
void FEMSolver3D<T>::stepWithDt(T dt) {
    m_last_dt = dt;
    m_sim_time += dt;
    m_step_count++;

    for (auto& det : m_detonators) {
        if (!det.fired && m_sim_time >= static_cast<T>(det.time_delay)) {
            igniteDetonator(static_cast<T>(det.x), static_cast<T>(det.y), static_cast<T>(det.z),
                            static_cast<T>(det.radius), det.target_part_id, static_cast<T>(det.time_delay));
            det.fired = true;
        }
    }

    // 1. Half-Step Velocity & Nodal Position Update (2nd-Order Velocity-Verlet)
    if (m_v_half_list.size() < m_nodes.size()) {
        m_v_half_list.resize(m_nodes.size());
    }
#ifdef _OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (int nid = 0; nid < static_cast<int>(m_nodes.size()); ++nid) {
        auto& node = m_nodes[nid];
        if (node.m <= static_cast<T>(1.0e-12f) || node.is_eroded) continue;
        for (int c = 0; c < 3; ++c) {
            if (node.is_fixed[c]) {
                node.v[c] = static_cast<T>(0.0f);
                node.a[c] = static_cast<T>(0.0f);
                m_v_half_list[nid][c] = static_cast<T>(0.0f);
                continue;
            }
            if (node.is_prescribed[c]) {
                node.a[c] = static_cast<T>(0.0f);
                m_v_half_list[nid][c] = node.v[c];
                node.x[c] += node.v[c] * dt;
                continue;
            }
            T v_h = node.v[c] + static_cast<T>(0.5f) * node.a[c] * dt;
            m_v_half_list[nid][c] = v_h;
            node.x[c] += v_h * dt;
            node.v[c] = v_h;
        }
    }

#ifdef _OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (int r = 0; r < static_cast<int>(m_rot_nodes.size()); ++r) {
        auto& rnode = m_rot_nodes[r];
        if (rnode.I_rot <= static_cast<T>(1.0e-12f)) continue;
        for (int c = 0; c < 3; ++c) {
            if (rnode.is_fixed[c]) {
                rnode.omega[c] = static_cast<T>(0.0f);
                rnode.alpha[c] = static_cast<T>(0.0f);
                continue;
            }
            rnode.omega[c] += static_cast<T>(0.5f) * rnode.alpha[c] * dt;
        }
    }

    // 2. Internal Element Forces, Rebar Truss/Beam Forces, and Contact Penalty Assembly at new positions x^{n+1}
    if (m_contact_penalty_scale > static_cast<T>(0.0f)) {
        m_contact_solver.setContactPenaltyScale(m_contact_penalty_scale);
        m_contact_solver.setFrictionCoefficients(m_friction_static, m_friction_kinetic);
        m_contact_solver.setContactDamping(m_contact_damping);
        m_contact_solver.setSearchMethod(m_contact_search_method);
        if (m_contact_search_method == FEMContactSearchMethod::ElementPinball) {
            syncElementPinballsCPU(dt);
            m_contact_solver.solveContact(*this, dt);
        } else if (!getSurfaceFacets().empty()) {
            m_contact_solver.solveContact(*this, dt);
        } else {
            for (auto& node : m_nodes) {
                node.f_contact[0] = static_cast<T>(0.0f);
                node.f_contact[1] = static_cast<T>(0.0f);
                node.f_contact[2] = static_cast<T>(0.0f);
            }
        }
        if (m_has_pending_mpm_impulse && m_mpm_impulse_accum.size() == m_nodes.size() * 3) {
            T inv_dt = (dt > static_cast<T>(1.0e-15f)) ? (static_cast<T>(1.0f) / dt) : static_cast<T>(0.0f);
            for (size_t nid = 0; nid < m_nodes.size(); ++nid) {
                m_nodes[nid].f_contact[0] += m_mpm_impulse_accum[3 * nid + 0] * inv_dt;
                m_nodes[nid].f_contact[1] += m_mpm_impulse_accum[3 * nid + 1] * inv_dt;
                m_nodes[nid].f_contact[2] += m_mpm_impulse_accum[3 * nid + 2] * inv_dt;
                m_mpm_impulse_accum[3 * nid + 0] = static_cast<T>(0.0f);
                m_mpm_impulse_accum[3 * nid + 1] = static_cast<T>(0.0f);
                m_mpm_impulse_accum[3 * nid + 2] = static_cast<T>(0.0f);
            }
            m_has_pending_mpm_impulse = false;
        } else if (m_mpm_solver && !m_mpm_solver->getParticles().empty()) {
            m_contact_solver.solveMPMContact(*this, *m_mpm_solver, dt);
        }
    } else {
        for (auto& node : m_nodes) {
            node.f_contact[0] = static_cast<T>(0.0f);
            node.f_contact[1] = static_cast<T>(0.0f);
            node.f_contact[2] = static_cast<T>(0.0f);
        }
        if (m_has_pending_mpm_impulse) {
            std::fill(m_mpm_impulse_accum.begin(), m_mpm_impulse_accum.end(), static_cast<T>(0.0f));
            m_has_pending_mpm_impulse = false;
        }
    }

    computeElementForces(dt);
    computeTrussForces1D(dt);
    computeBeamForces3D(dt);
    if (m_lysmer_params.enabled) {
        applyLysmerDashpots(dt);
    }
    updateKinematicsCentralDifference(dt);
    updateRotationalKinematicsCentralDifference(dt);

    // 3. Complete 2nd-Order Full Velocity Update for step n+1
#ifdef _OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (int nid = 0; nid < static_cast<int>(m_nodes.size()); ++nid) {
        auto& node = m_nodes[nid];
        if (node.m <= static_cast<T>(1.0e-12f) || node.is_eroded) continue;
        for (int c = 0; c < 3; ++c) {
            if (node.is_fixed[c]) {
                node.v[c] = static_cast<T>(0.0f);
                node.a[c] = static_cast<T>(0.0f);
                continue;
            }
            if (node.is_prescribed[c]) {
                node.v[c] = m_v_half_list[nid][c];
                node.a[c] = static_cast<T>(0.0f);
                continue;
            }
            node.v[c] = m_v_half_list[nid][c] + static_cast<T>(0.5f) * node.a[c] * dt;
        }

        T v_mag_sq = node.v[0]*node.v[0] + node.v[1]*node.v[1] + node.v[2]*node.v[2];
        T v_max_phys = static_cast<T>(10000.0f);
        if (v_mag_sq > v_max_phys * v_max_phys) {
            T scale = v_max_phys / std::sqrt(v_mag_sq);
            node.v[0] *= scale;
            node.v[1] *= scale;
            node.v[2] *= scale;
        }
    }

    evaluateErosionCriteria();
    if (m_step_count % 32 == 0 || m_step_count == 1) {
        computeGlobalEnergy();
    }
}

template <typename T>
void FEMSolver3D<T>::step(T cfl) {
    m_last_cfl = cfl;
    T dt = computeStepSize(cfl);
    stepWithDt(dt);
}

template <typename T>
void FEMSolver3D<T>::setNodeFixed(int node_idx, bool fix_x, bool fix_y, bool fix_z) {
    if (node_idx >= 0 && node_idx < static_cast<int>(m_nodes.size())) {
        m_nodes[node_idx].is_fixed[0] = fix_x;
        m_nodes[node_idx].is_fixed[1] = fix_y;
        m_nodes[node_idx].is_fixed[2] = fix_z;
    }
}

template <typename T>
void FEMSolver3D<T>::setNodePrescribed(int node_idx, bool presc_x, bool presc_y, bool presc_z) {
    if (node_idx >= 0 && node_idx < static_cast<int>(m_nodes.size())) {
        m_nodes[node_idx].is_prescribed[0] = presc_x;
        m_nodes[node_idx].is_prescribed[1] = presc_y;
        m_nodes[node_idx].is_prescribed[2] = presc_z;
    }
}

template <typename T>
void FEMSolver3D<T>::setNodalVelocity(int node_idx, T vx, T vy, T vz) {
    if (node_idx >= 0 && node_idx < static_cast<int>(m_nodes.size())) {
        m_nodes[node_idx].v[0] = vx;
        m_nodes[node_idx].v[1] = vy;
        m_nodes[node_idx].v[2] = vz;
    }
}

template <typename T>
void FEMSolver3D<T>::applyLysmerDashpots(T dt) {
    (void)dt;
    if (!m_lysmer_params.enabled) return;
    const auto& facets = getSurfaceFacets();
    if (facets.empty()) return;

    T rho = static_cast<T>(m_lysmer_params.rho);
    T cp = static_cast<T>(m_lysmer_params.c_p);
    T cs = static_cast<T>(m_lysmer_params.c_s);
    T norm_rel = static_cast<T>(m_lysmer_params.normal_relaxation);
    T shear_rel = static_cast<T>(m_lysmer_params.shear_relaxation);

    for (const auto& facet : facets) {
        if (facet.is_eroded) continue;

        const bool is_tri = (facet.node_ids[2] == facet.node_ids[3]);
        const int num_facet_nodes = is_tri ? 3 : 4;
        const T inv_nodes = static_cast<T>(1.0f) / static_cast<T>(num_facet_nodes);

        if (m_lysmer_params.filter_box) {
            T cx = static_cast<T>(0.0f), cy = static_cast<T>(0.0f), cz = static_cast<T>(0.0f);
            for (int k = 0; k < num_facet_nodes; ++k) {
                cx += m_nodes[facet.node_ids[k]].x[0];
                cy += m_nodes[facet.node_ids[k]].x[1];
                cz += m_nodes[facet.node_ids[k]].x[2];
            }
            cx *= inv_nodes;
            cy *= inv_nodes;
            cz *= inv_nodes;
            T tol = static_cast<T>(m_lysmer_params.tol);

            bool on_bound = (std::abs(cx - static_cast<T>(m_lysmer_params.x_min)) <= tol) ||
                            (std::abs(cx - static_cast<T>(m_lysmer_params.x_max)) <= tol) ||
                            (std::abs(cy - static_cast<T>(m_lysmer_params.y_min)) <= tol) ||
                            (std::abs(cy - static_cast<T>(m_lysmer_params.y_max)) <= tol) ||
                            (std::abs(cz - static_cast<T>(m_lysmer_params.z_min)) <= tol) ||
                            (std::abs(cz - static_cast<T>(m_lysmer_params.z_max)) <= tol);
            if (!on_bound) continue;
        }

        T A_node = inv_nodes * facet.area;
        T nx = facet.normal[0], ny = facet.normal[1], nz = facet.normal[2];

        for (int k = 0; k < num_facet_nodes; ++k) {
            int nid = facet.node_ids[k];
            auto& node = m_nodes[nid];
            if (node.is_eroded || node.m <= static_cast<T>(1.0e-12f)) continue;

            T vn = node.v[0] * nx + node.v[1] * ny + node.v[2] * nz;
            T vs_x = node.v[0] - vn * nx;
            T vs_y = node.v[1] - vn * ny;
            T vs_z = node.v[2] - vn * nz;

            T fn = - A_node * rho * cp * norm_rel * vn;
            T fs_x = - A_node * rho * cs * shear_rel * vs_x;
            T fs_y = - A_node * rho * cs * shear_rel * vs_y;
            T fs_z = - A_node * rho * cs * shear_rel * vs_z;

            node.f_contact[0] += fn * nx + fs_x;
            node.f_contact[1] += fn * ny + fs_y;
            node.f_contact[2] += fn * nz + fs_z;
        }
    }
}

template <typename T>
T FEMSolver3D<T>::getMaxVelocity() const {
    T max_v = static_cast<T>(0.0f);
    for (const auto& node : m_nodes) {
        T v_mag = std::sqrt(node.v[0]*node.v[0] + node.v[1]*node.v[1] + node.v[2]*node.v[2]);
        if (v_mag > max_v) max_v = v_mag;
    }
    return max_v;
}

template <typename T>
T FEMSolver3D<T>::getMaxPlasticStrain() const {
    T max_ep = static_cast<T>(0.0f);
    for (const auto& elem : m_elements) {
        if (!elem.is_eroded && elem.ep_bar > max_ep) max_ep = elem.ep_bar;
    }
    return max_ep;
}

template <typename T>
T FEMSolver3D<T>::getMaxVonMisesStress() const {
    T max_vm = static_cast<T>(0.0f);
    for (const auto& elem : m_elements) {
        if (elem.is_eroded) continue;
        T mean_s = (elem.sigma[0][0] + elem.sigma[1][1] + elem.sigma[2][2]) / static_cast<T>(3.0f);
        T s00 = elem.sigma[0][0] - mean_s;
        T s11 = elem.sigma[1][1] - mean_s;
        T s22 = elem.sigma[2][2] - mean_s;
        T s01 = elem.sigma[0][1];
        T s12 = elem.sigma[1][2];
        T s20 = elem.sigma[2][0];

        T vm = std::sqrt(static_cast<T>(1.5f) * (s00*s00 + s11*s11 + s22*s22 + static_cast<T>(2.0f)*(s01*s01 + s12*s12 + s20*s20)));
        if (vm > max_vm) max_vm = vm;
    }
    return max_vm;
}

template <typename T>
void FEMSolver3D<T>::applyMPMContact(T dt) {
    if (!m_mpm_solver || m_mpm_solver->getParticles().empty() ||
        m_contact_penalty_scale <= static_cast<T>(0.0f) ||
        dt <= static_cast<T>(0.0f) || m_nodes.empty() || getSurfaceFacets().empty()) {
        return;
    }

    const size_t n_req = m_nodes.size() * 3;
    if (m_mpm_impulse_accum.size() != n_req) {
        m_mpm_impulse_accum.assign(n_req, static_cast<T>(0.0f));
    }

    for (auto& node : m_nodes) {
        node.f_contact[0] = static_cast<T>(0.0f);
        node.f_contact[1] = static_cast<T>(0.0f);
        node.f_contact[2] = static_cast<T>(0.0f);
    }

    m_contact_solver.setContactPenaltyScale(m_contact_penalty_scale);
    m_contact_solver.setFrictionCoefficients(m_friction_static, m_friction_kinetic);
    m_contact_solver.setContactDamping(m_contact_damping);
    m_contact_solver.setSearchMethod(m_contact_search_method);
    m_contact_solver.solveMPMContact(*this, *m_mpm_solver, dt);

    for (size_t nid = 0; nid < m_nodes.size(); ++nid) {
        m_mpm_impulse_accum[3 * nid + 0] += m_nodes[nid].f_contact[0] * dt;
        m_mpm_impulse_accum[3 * nid + 1] += m_nodes[nid].f_contact[1] * dt;
        m_mpm_impulse_accum[3 * nid + 2] += m_nodes[nid].f_contact[2] * dt;
        m_nodes[nid].f_contact[0] = static_cast<T>(0.0f);
        m_nodes[nid].f_contact[1] = static_cast<T>(0.0f);
        m_nodes[nid].f_contact[2] = static_cast<T>(0.0f);
    }
    m_has_pending_mpm_impulse = true;
}

// Explicit Instantiations for Single and Double Precision
template class FEMSolver3D<float>;
template class FEMSolver3D<double>;

} // namespace Blast

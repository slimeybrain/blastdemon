#include "fem_solver_3d.hpp"

#ifndef FEM_CONTACT_3D_HPP
#define FEM_CONTACT_3D_HPP

#include <vector>
#include <unordered_map>
#include <cmath>
#include <cstdint>

namespace Blast {

template <typename T>
class FEMSolver3D;

template <typename T>
struct ContactPairCandidate {
    int node_idx;
    int facet_idx;
};

template <typename T>
class FEMContact3D {
public:
    FEMContact3D();
    ~FEMContact3D() = default;

    void setContactPenaltyScale(T scale) { m_penalty_scale = scale; }
    void setContactStiffness(T k_stiff) { m_penalty_scale = k_stiff; }
    T getContactPenaltyScale() const { return m_penalty_scale; }
    void setFrictionCoefficients(T mu_static, T mu_kinetic) {
        m_mu_static = mu_static;
        m_mu_kinetic = mu_kinetic;
    }
    T getFrictionStatic() const { return m_mu_static; }
    T getFrictionKinetic() const { return m_mu_kinetic; }
    void setContactDamping(T damping) { m_contact_damping = std::max(static_cast<T>(0.0f), std::min(static_cast<T>(1.0f), damping)); }
    T getContactDamping() const { return m_contact_damping; }
    void setSearchMethod(FEMContactSearchMethod method) { m_search_method = method; }
    FEMContactSearchMethod getSearchMethod() const { return m_search_method; }

    void solveContact(FEMSolver3D<T>& solver, T dt);
    void solveElementPinballContact(FEMSolver3D<T>& solver, T dt);
    void solveMPMRebarContact(FEMSolver3D<T>& fem_solver, MPMSolver3D& mpm_solver, T dt);
    void solveMPMFacetContact(FEMSolver3D<T>& fem_solver, MPMSolver3D& mpm_solver, T dt);
    void solveMPMContact(FEMSolver3D<T>& fem_solver, MPMSolver3D& mpm_solver, T dt);

private:
    void updateDynamicSurfaceNormals(FEMSolver3D<T>& solver);
    void buildSpatialHash(FEMSolver3D<T>& solver);
    void findCandidatePairs(FEMSolver3D<T>& solver);
    void applyPenaltyForces(FEMSolver3D<T>& solver, T dt);

    T m_penalty_scale{1.0f};
    T m_mu_static{0.3f};
    T m_mu_kinetic{0.2f};
    T m_contact_damping{0.2f};
    T m_cell_size{0.05f};
    FEMContactSearchMethod m_search_method{FEMContactSearchMethod::HierarchicalOctaveGrid};

    // Pre-allocated spatial grid buffers to guarantee zero in-loop allocation
    std::unordered_map<int64_t, std::vector<int>> m_bucket_nodes;
    std::unordered_map<int64_t, std::vector<int>> m_bucket_facets;
    std::vector<int> m_oversized_facets;
    std::vector<int> m_facet_seen_stamp;
    int m_pair_stamp{0};
    std::vector<ContactPairCandidate<T>> m_candidate_pairs;

    std::vector<bool> m_is_surface_node;
    std::vector<int> m_node_part_id;
    std::vector<T> m_part_bulk_modulus;
    std::vector<std::vector<int>> m_node_facets;
    std::vector<std::array<std::array<T, 3>, 4>> m_facet_corner_normals;
    std::vector<T> m_node_f_mag;
    std::vector<std::array<T, 3>> m_node_f_dir;
    std::vector<int> m_node_f_facet_idx;
    std::vector<std::array<T, 4>> m_node_N_shape;

    // Pre-allocated 4-Octave Element Pinball buffers (zero hot-path allocation)
    static constexpr uint32_t kPinballTableSize = 262144u;
    std::vector<int> m_pb_cell_head;
    std::vector<int> m_pb_next;
    std::vector<int> m_pb_octave;
    std::vector<T> m_pb_J_accum; // 3 floats/pinball for Jacobi-relaxed impulse sweeps
    std::vector<T> m_pb_J_total; // 3 floats/pinball for total impulse across sweeps
};

} // namespace Blast

#endif // FEM_CONTACT_3D_HPP

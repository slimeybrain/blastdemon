#ifndef FEM_SOLVER_3D_CUDA_HPP
#define FEM_SOLVER_3D_CUDA_HPP

#include "fem_solver_3d.hpp"
#if defined(__CUDACC__) || defined(__CUDA_ARCH__) || defined(BLAST_ENABLE_CUDA)
#include <cuda_runtime.h>
#else
typedef struct CUstream_st* cudaStream_t;
#endif
#include <vector>
#include <string>

namespace Blast {

class MPMSolver3DCUDA;

template <typename T>
void launch_fem_reset_nodal_forces_kernel_3d(
    FEMNode3D<T>* d_nodes,
    int num_nodes,
    cudaStream_t stream
);

template <typename T>
void launch_fem_element_forces_kernel_3d(
    FEMNode3D<T>* d_nodes,
    int num_nodes,
    FEMElement3D<T>* d_elements,
    int num_elements,
    FEMGaussPointHistory3D<T>* d_gp_history,
    const MaterialTable3D* d_materials,
    BlastPhysicsParams<T> physics_params,
    T dt,
    T hourglass_coeff,
    FEMHourglassModel hg_model,
    FEMIntegrationScheme integration_scheme,
    cudaStream_t stream,
    T* d_nodal_vol_cur = nullptr,
    T* d_nodal_vol_ref = nullptr,
    T sim_time = static_cast<T>(0),
    T* d_nodal_dvol_dt = nullptr,
    T min_volume_ratio = static_cast<T>(0.02f),
    int* d_erosion_flag = nullptr
);

template <typename T>
void launch_fem_truss_forces_kernel_3d(
    FEMNode3D<T>* d_nodes,
    int num_nodes,
    FEMTrussElement3D<T>* d_trusses,
    int num_trusses,
    const MaterialTable3D* d_materials,
    T dt,
    cudaStream_t stream
);

template <typename T>
void launch_fem_beam_forces_kernel_3d(
    FEMNode3D<T>* d_nodes,
    int num_nodes,
    FEMBeam3DElement<T>* d_beams,
    int num_beams,
    FEMNodeRotationalState3D<T>* d_rot_nodes,
    int num_rot_nodes,
    const MaterialTable3D* d_materials,
    T dt,
    cudaStream_t stream
);

template <typename T>
void launch_fem_nodal_half_step_kernel_3d(
    FEMNode3D<T>* d_nodes,
    int num_nodes,
    T dt,
    cudaStream_t stream
);

template <typename T>
void launch_fem_nodal_full_step_kernel_3d(
    FEMNode3D<T>* d_nodes,
    int num_nodes,
    T dt,
    cudaStream_t stream
);


template <typename T>
void launch_fem_initial_timestep_erosion_kernel_3d(
    FEMNode3D<T>* d_nodes,
    int num_nodes,
    FEMElement3D<T>* d_elements,
    int num_elements,
    const FEMTrussElement3D<T>* d_trusses,
    int num_trusses,
    const FEMBeam3DElement<T>* d_beams,
    int num_beams,
    const MaterialTable3D* d_materials,
    FEMErosionCriteria<T> erosion_criteria,
    BlastPhysicsParams<T> physics_params,
    int* d_node_active_count,
    int* d_erosion_flag,
    cudaStream_t stream,
    bool enable_cohesive_splitting = false,
    const int* d_face_neighbors = nullptr,
    bool enable_nonlocal_damage = false
);

template <typename T>
void launch_fem_update_orphan_nodes_erosion_kernel_3d(
    FEMNode3D<T>* d_nodes,
    int num_nodes,
    const FEMElement3D<T>* d_elements,
    int num_elements,
    const FEMTrussElement3D<T>* d_trusses,
    int num_trusses,
    const FEMBeam3DElement<T>* d_beams,
    int num_beams,
    int* d_node_active_count,
    cudaStream_t stream
);

template <typename T>
void launch_fem_update_surface_facets_kernel_3d(
    FEMNode3D<T>* d_nodes,
    int num_nodes,
    const FEMElement3D<T>* d_elements,
    int num_elements,
    FEMFacet3D<T>* d_facets,
    int num_facets,
    T* d_node_normals,
    cudaStream_t stream
);

template <typename T>
struct alignas(32) LBVHNode3D {
    T aabb_min[3];
    int left_child;  // >= 0: internal node index; < 0: leaf node (~left_child is sorted facet index)
    T aabb_max[3];
    int right_child; // >= 0: internal node index; < 0: leaf node (~right_child is sorted facet index)
    int parent;
    int is_leaf;
};

template <typename T>
void launch_fem_contact_forces_kernel_3d(
    FEMNode3D<T>* d_nodes,
    int num_nodes,
    const FEMElement3D<T>* d_elements,
    int num_elements,
    const FEMFacet3D<T>* d_facets,
    int num_facets,
    const int* d_surface_nodes,
    int num_surface_nodes,
    const int* d_node_part_id,
    const int* d_part_mat_id,
    int max_parts,
    const T* d_node_normals,
    const MaterialTable3D* d_materials,
    FEMContactSearchMethod search_method,
    int* d_cell_counts,
    int* d_cell_offsets,
    int* d_cell_facet_ids,
    int max_hash_entries,
    int* d_oversized_facets,
    int* d_oversized_count,
    int max_oversized_facets,
    void* d_hash_scan_temp,
    size_t hash_scan_temp_bytes,
    uint32_t table_size,
    T base_cell_size,
    uint32_t* d_morton_codes,
    uint32_t* d_morton_codes_alt,
    int* d_sorted_facet_ids,
    int* d_facet_indices_in,
    LBVHNode3D<T>* d_bvh_nodes,
    int* d_bvh_leaf_parents,
    int* d_bvh_flags,
    void* d_bvh_temp_storage,
    size_t& bvh_temp_storage_bytes,
    T xmin, T xmax, T ymin, T ymax, T zmin, T zmax,
    T contact_penalty_scale,
    T mu_static,
    T mu_kinetic,
    T contact_damping,
    T dt,
    cudaStream_t stream
);

struct MPMParticle3DSoA;

template <typename T>
void launch_fem_mpm_debris_contact_kernel_3d(
    MPMParticle3DSoA soa,
    int num_particles,
    FEMNode3D<T>* d_nodes,
    int num_nodes,
    const FEMElement3D<T>* d_elements,
    int num_elements,
    const FEMFacet3D<T>* d_facets,
    int num_facets,
    const FEMTrussElement3D<T>* d_trusses,
    int num_trusses,
    const FEMBeam3DElement<T>* d_beams,
    int num_beams,
    const MaterialTable3D* d_materials,
    const int* d_cell_counts,
    const int* d_cell_offsets,
    const int* d_cell_facet_ids,
    int max_hash_entries,
    const int* d_oversized_facets,
    const int* d_oversized_count,
    int max_oversized_facets,
    uint32_t table_size,
    T base_cell_size,
    T contact_penalty_scale,
    T mu_static,
    T mu_kinetic,
    T contact_damping,
    T dt,
    T* d_mpm_impulse_accum,
    bool accumulate_impulse,
    cudaStream_t stream
);

template <typename T>
void launch_fem_lysmer_dashpots_kernel_3d(
    FEMNode3D<T>* d_nodes,
    const FEMFacet3D<T>* d_facets,
    int num_facets,
    const LysmerBoundaryParams& params,
    cudaStream_t stream
);

template <typename T>
T launch_fem_compute_step_size_kernel_3d(
    const FEMNode3D<T>* d_nodes,
    const FEMElement3D<T>* d_elements,
    int num_elements,
    const FEMTrussElement3D<T>* d_trusses,
    int num_trusses,
    const FEMBeam3DElement<T>* d_beams,
    int num_beams,
    const MaterialTable3D* d_materials,
    T cfl,
    T* d_reduction_buffer,
    cudaStream_t stream
);

template <typename T>
class FEMSolver3DCUDA {
public:
    FEMSolver3DCUDA();
    ~FEMSolver3DCUDA();

    void initializeDomain(T xmin, T xmax, T ymin, T ymax, T zmin, T zmax) {
        m_cpu_solver.initializeDomain(xmin, xmax, ymin, ymax, zmin, zmax);
    }
    void setHourglassCoeff(T q_hg) { m_cpu_solver.setHourglassCoeff(q_hg); }
    void setHourglassModel(FEMHourglassModel model) { m_cpu_solver.setHourglassModel(model); }
    void setIntegrationScheme(FEMIntegrationScheme scheme) { m_cpu_solver.setIntegrationScheme(scheme); }
    void setPhysicsParams(const BlastPhysicsParams<T>& params) { m_cpu_solver.setPhysicsParams(params); }
    const BlastPhysicsParams<T>& getPhysicsParams() const { return m_cpu_solver.getPhysicsParams(); }
    BlastPhysicsParams<T>& getPhysicsParams() { return m_cpu_solver.getPhysicsParams(); }
    void setMPMSolver(MPMSolver3D* mpm) { m_cpu_solver.setMPMSolver(mpm); }
    MPMSolver3D* getMPMSolver() const { return m_cpu_solver.getMPMSolver(); }
    void setCUDAMPMSolver(MPMSolver3DCUDA* mpm) { m_cuda_mpm_solver = mpm; }
    MPMSolver3DCUDA* getCUDAMPMSolver() const { return m_cuda_mpm_solver; }
    void setErosionCriteria(const FEMErosionCriteria<T>& criteria);
    void setContactPenaltyScale(T scale) { m_cpu_solver.setContactPenaltyScale(scale); }
    void setContactDamping(T damping) { m_cpu_solver.setContactDamping(damping); }
    void setFrictionCoefficients(T mu_s, T mu_k) { m_cpu_solver.setFrictionCoefficients(mu_s, mu_k); }
    void addContactPair(const FEMContactPairParam<T>& pair) { m_cpu_solver.addContactPair(pair); }
    void clearContactPairs() { m_cpu_solver.clearContactPairs(); }
    const std::vector<FEMContactPairParam<T>>& getContactPairs() const { return m_cpu_solver.getContactPairs(); }
    void setContactSearchMethod(FEMContactSearchMethod method) { m_cpu_solver.setContactSearchMethod(method); }
    FEMContactSearchMethod getContactSearchMethod() const { return m_cpu_solver.getContactSearchMethod(); }
    void setPinballRadiusScale(T scale) { m_cpu_solver.setPinballRadiusScale(scale); }
    T getPinballRadiusScale() const { return m_cpu_solver.getPinballRadiusScale(); }
    void setDomainBoundaryConditions(FEMDomainBoundaryCondition x_min, FEMDomainBoundaryCondition x_max,
                                     FEMDomainBoundaryCondition y_min, FEMDomainBoundaryCondition y_max,
                                     FEMDomainBoundaryCondition z_min, FEMDomainBoundaryCondition z_max) {
        m_cpu_solver.setDomainBoundaryConditions(x_min, x_max, y_min, y_max, z_min, z_max);
    }
    const std::vector<FEMPinball3D<T>>& getPinballs() const { syncToHost(); return m_cpu_solver.getPinballs(); }
    void clearSharedVoxelOccupancy() { m_cpu_solver.clearSharedVoxelOccupancy(); }

    void createStructuredBoxMesh(int nx, int ny, int nz, T lx, T ly, T lz, T pos_x, T pos_y, T pos_z, const MaterialTable3D& mat, const std::string& bc = "Free") {
        m_cpu_solver.createStructuredBoxMesh(nx, ny, nz, lx, ly, lz, pos_x, pos_y, pos_z, mat, bc);
        syncToDevice();
    }

    void addStructuredBoxMesh(int nx, int ny, int nz, T lx, T ly, T lz, T pos_x, T pos_y, T pos_z, const MaterialTable3D& mat, T vx = static_cast<T>(0), T vy = static_cast<T>(0), T vz = static_cast<T>(0), const std::string& bc = "Free", T rot_x = static_cast<T>(0), T rot_y = static_cast<T>(0), T rot_z = static_cast<T>(0)) {
        m_cpu_solver.addStructuredBoxMesh(nx, ny, nz, lx, ly, lz, pos_x, pos_y, pos_z, mat, vx, vy, vz, bc, rot_x, rot_y, rot_z);
        syncToDevice();
    }

    void addGradedBoxMesh(int nx, int ny, int nz, T lx, T ly, T lz, T pos_x, T pos_y, T pos_z, T fine_dx, T impact_radius, const MaterialTable3D& mat, T vx = static_cast<T>(0), T vy = static_cast<T>(0), T vz = static_cast<T>(0), const std::string& bc = "Free", T rot_x = static_cast<T>(0), T rot_y = static_cast<T>(0), T rot_z = static_cast<T>(0)) {
        m_cpu_solver.addGradedBoxMesh(nx, ny, nz, lx, ly, lz, pos_x, pos_y, pos_z, fine_dx, impact_radius, mat, vx, vy, vz, bc, rot_x, rot_y, rot_z);
        syncToDevice();
    }

    void addStructuredCylinderMesh(int nr, int nz, T radius, T height, T pos_x, T pos_y, T pos_z, const MaterialTable3D& mat, T vx = static_cast<T>(0), T vy = static_cast<T>(0), T vz = static_cast<T>(0), T inner_r = static_cast<T>(0), const std::string& bc = "Free", T rot_x = static_cast<T>(0), T rot_y = static_cast<T>(0), T rot_z = static_cast<T>(0)) {
        m_cpu_solver.addStructuredCylinderMesh(nr, nz, radius, height, pos_x, pos_y, pos_z, mat, vx, vy, vz, inner_r, bc, rot_x, rot_y, rot_z);
        syncToDevice();
    }

    void createStructuredTetBoxMesh(int nx, int ny, int nz, T lx, T ly, T lz, T pos_x, T pos_y, T pos_z, const MaterialTable3D& mat, const std::string& bc = "Free") {
        m_cpu_solver.createStructuredTetBoxMesh(nx, ny, nz, lx, ly, lz, pos_x, pos_y, pos_z, mat, bc);
        syncToDevice();
    }

    void addStructuredTetBoxMesh(int nx, int ny, int nz, T lx, T ly, T lz, T pos_x, T pos_y, T pos_z, const MaterialTable3D& mat, T vx = static_cast<T>(0), T vy = static_cast<T>(0), T vz = static_cast<T>(0), const std::string& bc = "Free", T rot_x = static_cast<T>(0), T rot_y = static_cast<T>(0), T rot_z = static_cast<T>(0)) {
        m_cpu_solver.addStructuredTetBoxMesh(nx, ny, nz, lx, ly, lz, pos_x, pos_y, pos_z, mat, vx, vy, vz, bc, rot_x, rot_y, rot_z);
        syncToDevice();
    }

    void addStructuredTetCylinderMesh(int nr, int nz, T radius, T height, T pos_x, T pos_y, T pos_z, const MaterialTable3D& mat, T vx = static_cast<T>(0), T vy = static_cast<T>(0), T vz = static_cast<T>(0), T inner_r = static_cast<T>(0), const std::string& bc = "Free", T rot_x = static_cast<T>(0), T rot_y = static_cast<T>(0), T rot_z = static_cast<T>(0)) {
        m_cpu_solver.addStructuredTetCylinderMesh(nr, nz, radius, height, pos_x, pos_y, pos_z, mat, vx, vy, vz, inner_r, bc, rot_x, rot_y, rot_z);
        syncToDevice();
    }

    void addVoxelizedSphereMesh(T pos_x, T pos_y, T pos_z, T radius, T inner_radius, T voxel_size, T voxel_origin_x, T voxel_origin_y, T voxel_origin_z, const MaterialTable3D& mat, T vx = static_cast<T>(0), T vy = static_cast<T>(0), T vz = static_cast<T>(0), bool use_tet4 = false, const std::string& bc = "Free", int shared_grid_id = 0) {
        m_cpu_solver.addVoxelizedSphereMesh(pos_x, pos_y, pos_z, radius, inner_radius, voxel_size, voxel_origin_x, voxel_origin_y, voxel_origin_z, mat, vx, vy, vz, use_tet4, bc, shared_grid_id);
        syncToDevice();
    }

    void addVoxelizedCylinderMesh(T pos_x, T pos_y, T pos_z, T radius, T inner_radius, T height, T rot_x, T rot_y, T rot_z, T voxel_size, T voxel_origin_x, T voxel_origin_y, T voxel_origin_z, const MaterialTable3D& mat, T vx = static_cast<T>(0), T vy = static_cast<T>(0), T vz = static_cast<T>(0), bool use_tet4 = false, const std::string& bc = "Free", int shared_grid_id = 0) {
        m_cpu_solver.addVoxelizedCylinderMesh(pos_x, pos_y, pos_z, radius, inner_radius, height, rot_x, rot_y, rot_z, voxel_size, voxel_origin_x, voxel_origin_y, voxel_origin_z, mat, vx, vy, vz, use_tet4, bc, shared_grid_id);
        syncToDevice();
    }

    void addSTLMesh(
        const std::string& filepath,
        int nx, int ny, int nz,
        T pos_x, T pos_y, T pos_z,
        T scale_x, T scale_y, T scale_z,
        T rot_x_deg, T rot_y_deg, T rot_z_deg,
        const std::string& origin_mode,
        const MaterialTable3D& mat,
        T vx = static_cast<T>(0), T vy = static_cast<T>(0), T vz = static_cast<T>(0),
        bool use_tet4 = true,
        const std::string& bc = "Free",
        T voxel_size = static_cast<T>(0),
        T voxel_origin_x = static_cast<T>(0),
        T voxel_origin_y = static_cast<T>(0),
        T voxel_origin_z = static_cast<T>(0),
        int shared_grid_id = 0
    ) {
        m_cpu_solver.addSTLMesh(filepath, nx, ny, nz, pos_x, pos_y, pos_z, scale_x, scale_y, scale_z, rot_x_deg, rot_y_deg, rot_z_deg, origin_mode, mat, vx, vy, vz, use_tet4, bc, voxel_size, voxel_origin_x, voxel_origin_y, voxel_origin_z, shared_grid_id);
        syncToDevice();
    }

    void applyAngularVelocityToNodeRange(size_t start_node, size_t end_node, T omega_x, T omega_y, T omega_z) {
        m_cpu_solver.applyAngularVelocityToNodeRange(start_node, end_node, omega_x, omega_y, omega_z);
        if (m_d_nodes) syncToDevice();
    }

    void clearDetonators() { m_cpu_solver.clearDetonators(); }
    void addDetonator(const FEMDetonator3D& det) {
        m_cpu_solver.addDetonator(det);
        if (m_d_elements) syncToDevice();
    }
    void addDetonator(T x, T y, T z, T radius, T delay = static_cast<T>(0), int target_part_id = -1) {
        m_cpu_solver.addDetonator(x, y, z, radius, delay, target_part_id);
        if (m_d_elements) syncToDevice();
    }
    void igniteDetonator(T det_x, T det_y, T det_z, T det_r, int target_part_id = -1, T time_delay = static_cast<T>(0)) {
        m_cpu_solver.igniteDetonator(det_x, det_y, det_z, det_r, target_part_id, time_delay);
        if (m_d_elements) syncToDevice();
    }

    void setNodesAndElements(const std::vector<FEMNode3D<T>>& nodes, const std::vector<FEMElement3D<T>>& elements, const MaterialTable3D& mat) {
        m_cpu_solver.setNodesAndElements(nodes, elements, mat);
        syncToDevice();
    }

    void setNodesAndElements(const std::vector<FEMNode3D<T>>& nodes, const std::vector<FEMElement3D<T>>& elements, const std::vector<MaterialTable3D>& materials) {
        m_cpu_solver.setNodesAndElements(nodes, elements, materials);
        syncToDevice();
    }

    void appendNodesAndElements(const std::vector<FEMNode3D<T>>& nodes, const std::vector<FEMElement3D<T>>& elements, const MaterialTable3D& mat) {
        m_cpu_solver.appendNodesAndElements(nodes, elements, mat);
        syncToDevice();
    }

    void appendNodesAndElements(const std::vector<FEMNode3D<T>>& nodes, const std::vector<FEMElement3D<T>>& elements, const std::vector<MaterialTable3D>& materials) {
        m_cpu_solver.appendNodesAndElements(nodes, elements, materials);
        syncToDevice();
    }

    int mergeCoincidentNodes(T tolerance = static_cast<T>(1.0e-4f)) {
        int merged = m_cpu_solver.mergeCoincidentNodes(tolerance);
        if (merged > 0) syncToDevice();
        return merged;
    }

    void setNodeFixed(int node_idx, bool fix_x, bool fix_y, bool fix_z) {
        m_cpu_solver.setNodeFixed(node_idx, fix_x, fix_y, fix_z);
        if (m_d_nodes) syncToDevice();
    }

    void setNodePrescribed(int node_idx, bool presc_x, bool presc_y, bool presc_z) {
        m_cpu_solver.setNodePrescribed(node_idx, presc_x, presc_y, presc_z);
        if (m_d_nodes) syncToDevice();
    }

    void setNodalVelocity(int node_idx, T vx, T vy, T vz) {
        m_cpu_solver.setNodalVelocity(node_idx, vx, vy, vz);
        if (m_d_nodes) syncToDevice();
    }

    int addNode(T x, T y, T z, T mass = static_cast<T>(1.0f)) {
        return m_cpu_solver.addNode(x, y, z, mass);
    }

    void addTruss(int n1, int n2, T area, const MaterialTable3D& mat, T failure_strain = static_cast<T>(0.20f), int64_t lsdyna_id = -1) {
        m_cpu_solver.addTruss(n1, n2, area, mat, failure_strain, lsdyna_id);
    }

    void addBeam3D(int n1, int n2, T diameter, const MaterialTable3D& mat, T failure_strain = static_cast<T>(0.20f), int64_t lsdyna_id = -1) {
        m_cpu_solver.addBeam3D(n1, n2, diameter, mat, failure_strain, lsdyna_id);
    }

    std::vector<FEMTrussElement3D<T>>& getTrusses() { syncToHost(); return m_cpu_solver.getTrusses(); }
    const std::vector<FEMTrussElement3D<T>>& getTrusses() const { syncToHost(); return m_cpu_solver.getTrusses(); }

    std::vector<FEMBeam3DElement<T>>& getBeams() { syncToHost(); return m_cpu_solver.getBeams(); }
    const std::vector<FEMBeam3DElement<T>>& getBeams() const { syncToHost(); return m_cpu_solver.getBeams(); }

    const std::vector<MaterialTable3D>& getMaterialTables() const { return m_cpu_solver.getMaterialTables(); }
    std::vector<MaterialTable3D>& getMaterialTables() { return m_cpu_solver.getMaterialTables(); }

    void syncToDevice();
    void syncToHost() const;

    void step(T cfl = 0.6f);
    void stepWithDt(T dt);
    void applyMPMContact(T dt);

    void setLysmerParams(const LysmerBoundaryParams& params) { m_cpu_solver.setLysmerParams(params); }
    const LysmerBoundaryParams& getLysmerParams() const { return m_cpu_solver.getLysmerParams(); }

    std::vector<FEMNode3D<T>>& getNodes() { syncToHost(); return m_cpu_solver.getNodes(); }
    const std::vector<FEMNode3D<T>>& getNodes() const { syncToHost(); return m_cpu_solver.getNodes(); }

    std::vector<FEMElement3D<T>>& getElements() { syncToHost(); return m_cpu_solver.getElements(); }
    const std::vector<FEMElement3D<T>>& getElements() const { syncToHost(); return m_cpu_solver.getElements(); }

    std::vector<FEMFacet3D<T>>& getSurfaceFacets() { syncToHost(); return m_cpu_solver.getSurfaceFacets(); }
    const std::vector<FEMFacet3D<T>>& getSurfaceFacets() const { syncToHost(); return m_cpu_solver.getSurfaceFacets(); }

    size_t getNodeCount() const { return m_cpu_solver.getNodes().size(); }
    size_t getElementCount() const { return m_cpu_solver.getElements().size(); }
    size_t getSurfaceFacetCount() const { return m_num_surface_facets; }
    FEMFacet3D<T>* getSurfaceFacetsDevice() { return m_d_facets; }
    const FEMFacet3D<T>* getSurfaceFacetsDevice() const { return m_d_facets; }
    FEMElement3D<T>* getElementsDevice() { return m_d_elements; }
    const FEMElement3D<T>* getElementsDevice() const { return m_d_elements; }
    FEMGaussPointHistory3D<T>* getGaussPointHistoryDevice() { return m_d_gp_history; }
    const FEMGaussPointHistory3D<T>* getGaussPointHistoryDevice() const { return m_d_gp_history; }
    FEMNode3D<T>* getNodesDevice() { return m_d_nodes; }
    const FEMNode3D<T>* getNodesDevice() const { return m_d_nodes; }

    void extractTelemetry(std::vector<float>& h_node_data, std::vector<float>& h_facet_data) const;
    size_t getAllocatedVRAM() const;

    T getSimTime() const { return m_sim_time; }
    int getStepCount() const { return m_step_count; }
    T getLastDt() const { return m_last_dt; }
    T getLastCFL() const { return m_last_cfl; }
    T getMaxVelocity() const { return m_last_v_max; }
    T getMaxPlasticStrain() const { return m_last_ep_max; }
    T getMaxVonMisesStress() const { return m_last_vm_max; }

    T computeStepSize(T cfl = static_cast<T>(0.6f));
    T computeStableTimestep(T cfl = static_cast<T>(0.6f)) { return computeStepSize(cfl); }

    void getMeshBoundingBox(T& min_x, T& max_x, T& min_y, T& max_y, T& min_z, T& max_z) const {
        m_cpu_solver.getMeshBoundingBox(min_x, max_x, min_y, max_y, min_z, max_z);
    }

    const FEMEnergyTracker<T>& getEnergyTracker() const { return m_energy_tracker; }
    FEMSolver3D<T>& getCpuSolver() { return m_cpu_solver; }
    cudaStream_t getStream() const { return m_cuda_stream; }

    void evaluateErosionCriteria();

private:
    void ensureOctaveHashCapacity(size_t facet_cap);
    FEMSolver3D<T> m_cpu_solver;
    FEMNode3D<T>* m_d_nodes{nullptr};
    FEMElement3D<T>* m_d_elements{nullptr};
    FEMGaussPointHistory3D<T>* m_d_gp_history{nullptr};
    size_t m_allocated_gp_history{0};
    MaterialTable3D* m_d_materials{nullptr};
    FEMFacet3D<T>* m_d_facets{nullptr};
    int* m_d_surface_nodes{nullptr};
    int* m_d_node_part_id{nullptr};
    int* m_d_part_mat_id{nullptr};
    T* m_d_node_normals{nullptr};
    T* m_d_nodal_vol_cur{nullptr};
    T* m_d_nodal_vol_ref{nullptr};
    T* m_d_nodal_dvol_dt{nullptr};
    int* m_d_face_neighbors{nullptr};
    T* m_d_reduction_buffer{nullptr};
    size_t m_allocated_reduction_count{0};
    int* m_d_node_active_count{nullptr};
    FEMTrussElement3D<T>* m_d_trusses{nullptr};
    size_t m_allocated_trusses{0};
    FEMBeam3DElement<T>* m_d_beams{nullptr};
    size_t m_allocated_beams{0};
    FEMNodeRotationalState3D<T>* m_d_rot_nodes{nullptr};
    size_t m_allocated_rot_nodes{0};
    int* m_d_erosion_flag{nullptr};
    int* m_h_erosion_flag_pinned{nullptr};

    // GPU Multi-Level Octave Spatial Hash Grid for Contact (Lossless CSR + Oversized Fallback)
    static constexpr int NUM_OCTAVES{4};
    size_t m_spatial_grid_capacity{65536};
    size_t m_allocated_hash_entries{0};
    size_t m_allocated_oversized_facets{0};
    void* m_d_hash_scan_temp{nullptr};
    size_t m_hash_scan_temp_bytes{0};
    int* m_d_cell_counts{nullptr};
    int* m_d_cell_offsets{nullptr};
    int* m_d_cell_facet_ids{nullptr};
    int* m_d_oversized_facets{nullptr};
    int* m_d_oversized_count{nullptr};

    // GPU Linear BVH (LBVH with 30-Bit Morton Codes)
    uint32_t* m_d_bvh_morton_codes{nullptr};
    uint32_t* m_d_bvh_morton_codes_alt{nullptr};
    int* m_d_bvh_sorted_facet_ids{nullptr};
    int* m_d_bvh_facet_indices_in{nullptr};
    LBVHNode3D<T>* m_d_bvh_nodes{nullptr};
    int* m_d_bvh_leaf_parents{nullptr};
    int* m_d_bvh_flags{nullptr};
    void* m_d_bvh_temp_storage{nullptr};
    size_t m_bvh_temp_storage_bytes{0};
    size_t m_allocated_bvh_facets{0};
    T m_bbox_min[3]{static_cast<T>(0), static_cast<T>(0), static_cast<T>(0)};
    T m_bbox_max[3]{static_cast<T>(1), static_cast<T>(1), static_cast<T>(1)};
    T m_base_cell_size{static_cast<T>(0.005f)};

    // GPU Direct Telemetry Extraction Buffers
    mutable float* m_d_telemetry_nodes{nullptr};
    mutable float* m_d_telemetry_facets{nullptr};
    mutable size_t m_allocated_telemetry_nodes{0};
    mutable size_t m_allocated_telemetry_facets{0};

    size_t m_allocated_nodes{0};
    size_t m_allocated_elements{0};
    size_t m_allocated_materials{0};
    size_t m_allocated_facets{0};
    size_t m_allocated_surface_nodes{0};
    size_t m_allocated_node_parts{0};
    size_t m_allocated_part_mat_id{0};
    size_t m_num_surface_facets{0};
    size_t m_num_surface_nodes{0};
    int m_max_part_id{0};

    cudaStream_t m_cuda_stream{nullptr};
    T m_sim_time{0.0f};
    T m_last_dt{1.0e-6f};
    T m_last_cfl{0.3f};
    int m_step_count{0};
    mutable bool m_gpu_dirty{false};
    mutable bool m_topology_dirty{false};
    mutable T m_last_v_max{0.0f};
    mutable T m_last_vm_max{0.0f};
    mutable T m_last_ep_max{0.0f};
    mutable FEMEnergyTracker<T> m_energy_tracker{};
    MPMSolver3DCUDA* m_cuda_mpm_solver{nullptr};
    T* m_d_mpm_impulse_accum{nullptr};
    bool m_has_pending_mpm_impulse{false};
    mutable size_t m_synced_debris_particle_count{0};
    int m_debris_mat_offset{-1};

    void buildOctaveHashOnDevice();
    void syncTopologyAfterSplitOrErosion(bool did_split);
    void rebuildSurfaceTopologyOnDevice();
    void ensurePinballBuffersAllocated(size_t elem_count);
    void solveElementPinballOnDevice(T dt);

    // GPU 4-Octave Surface-Only Element Pinball Contact buffers (zero hot-path allocation)
    static constexpr uint32_t kPinballTableSize = 262144u;
    FEMPinball3D<T>* m_d_pinballs{nullptr};
    size_t m_allocated_pinballs{0};
    int* m_d_pinball_cell_head{nullptr}; // 4 * kPinballTableSize
    int* m_d_pinball_next{nullptr};      // num_elements
    int* m_d_pinball_octave{nullptr};    // num_elements
    int* m_d_pinball_octave_used{nullptr}; // 4 ints
    T* m_d_pinball_J_accum{nullptr};     // 3 * num_elements
    T* m_d_pinball_J_total{nullptr};     // 3 * num_elements
    int* m_d_pinball_rmin_int{nullptr};  // 1 int (atomicMin on float-as-uint)
    int* m_h_pinball_meta_pinned{nullptr}; // [0]=rmin_bits, [1..4]=octave_used[0..3], [5]=num_facets, [6]=num_surf_nodes

    // GPU-resident eroding surface extraction buffers
    int* m_d_gpu_facet_count{nullptr};
    int* m_d_gpu_surf_node_count{nullptr};
    uint8_t* m_d_is_surface_node{nullptr};
    size_t m_allocated_is_surface_node{0};

    // Per-pair contact overrides on GPU
    FEMContactPairParam<T>* m_d_contact_pairs{nullptr};
    size_t m_allocated_contact_pairs{0};
    int m_num_contact_pairs{0};

    std::vector<int> m_h_node_part_scratch;
    std::vector<uint8_t> m_h_is_surf_node_scratch;
    std::vector<int> m_h_surf_nodes_scratch;
};

} // namespace Blast

#endif // FEM_SOLVER_3D_CUDA_HPP

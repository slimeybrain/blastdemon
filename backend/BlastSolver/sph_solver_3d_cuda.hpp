#ifndef SPH_SOLVER_3D_CUDA_HPP
#define SPH_SOLVER_3D_CUDA_HPP

#include "sph_solver_3d.hpp"
#include <stdexcept>
#include <iostream>
#include <string>

#if defined(__CUDACC__)
#include <cuda_runtime.h>

#define SPH_CUDA_CHECK(call)                                                         \
    do {                                                                             \
        cudaError_t err__ = (call);                                                  \
        if (err__ != cudaSuccess) {                                                  \
            std::string msg__ = std::string("[SPHSolver3DCUDA] CUDA error in ") +    \
                                #call + " at " + __FILE__ + ":" +                    \
                                std::to_string(__LINE__) + " -> " +                  \
                                cudaGetErrorString(err__);                           \
            std::cerr << msg__ << std::endl;                                         \
            throw std::runtime_error(msg__);                                         \
        }                                                                            \
    } while (0)
#endif

namespace Blast {

struct SPHDiagAccum3D {
    uint64_t act{0};
    uint64_t ero{0};
    double nbr_sum{0.0};
    double max_hr{1.0};
};

struct SPHLevelStats3D {
    double h_max[3]{0.0, 0.0, 0.0};
    uint32_t count[3]{0u, 0u, 0u};
    int32_t max_abs_cell{0};
};

template <typename RealType>
struct alignas(16) SPHVec4 {
    RealType x;
    RealType y;
    RealType z;
    RealType w;
};

// ============================================================================
// CUDA GPU 3D Gamma-SPH ALE Solver (Templated FP32 float / FP64 double)
// Zero external dependencies, pre-allocated SoA device buffers, gather-only
// Riemann-ALE kernels sharing exact Blast::SPH3DMath::__host__ __device__ math.
// ============================================================================

template <typename RealType = float>
class SPHSolver3DCUDA : public SPHSolver3D<RealType> {
public:
    SPHSolver3DCUDA();
    ~SPHSolver3DCUDA() override;

    SPHSolver3DCUDA(const SPHSolver3DCUDA&) = delete;
    SPHSolver3DCUDA& operator=(const SPHSolver3DCUDA&) = delete;

    bool isCUDA() const override { return true; }

    void setMaterialTable(int object_id, const MaterialTable3D& mat) override;
    void addRigidBoxObstacle(const SPHRigidBoxObstacle3D& box) override;
    void clearRigidObstacles() override;

    void finalizeInitialization() override;

    void step(float cfl = 0.40f) override;
    void stepWithDt(float dt) override;
    float computeStepSize(float cfl = 0.40f) override;

    void syncToHost() override;
    virtual void syncToDevice();

    // Auto-synchronizing const host queries (zero redundant D2H copy if already synced)
    SPHGaugeSample3D sampleGauge3D(double gx, double gy, double gz) const override;
    void extractSlice3D(const std::string& axis, double offset, int res_u, int res_v,
                        std::vector<float>& out_p, std::vector<float>& out_rho,
                        std::vector<float>& out_vel, std::vector<float>& out_vm,
                        std::vector<float>& out_dmg) const override;
    MPMVTKSnapshot3D extractVTKSnapshot(
        bool has_vel = true, bool has_stress = true, bool has_strain = true,
        bool has_damage = true, bool has_temp = true, bool has_pressure = true,
        bool has_material_id = true, bool has_object_id = true,
        bool has_particle_density = true,
        const MPMVTKDiagFlags& diag = MPMVTKDiagFlags{}) const override;
    void exportViewportParticles(std::vector<MPMParticle3D>& out_particles, int stride = 1) const override;
    void extractTelemetryToHost(std::vector<float>& out_particles, int stride = 1) const override;
    void computeConservationTotals(double& total_mass, double mom[3], double& e_kin, double& e_int) const override;
    size_t getAllocatedVRAM() const override;

protected:
    void allocateDeviceMemory(size_t cap, bool need_F, bool need_TL);
    void ensureRKDeviceBuffers();
    void ensureBardenhagenDeviceBuffers();
    void ensureHostSpatialHash();
    void freeDeviceMemoryNoThrow() noexcept;
    void uploadMetadataIfDirty();

    void sortParticlesMortonZOrderDevice();
    void buildSpatialHash3LevelDevice();
    void computeRenormalizationAndGradientsDevice();
    void computeTransportVelocityALEDevice(RealType dt);
    void computePairwiseForcesAndRatesDevice(RealType dt);
    void applyBoundaryTractionsAndObstaclesDevice(RealType dt);
    void resolveKinematicSolidContactDevice(RealType dt);
    void updateDetonatorsDevice(RealType dt);
    void performGasParticleSplittingDevice();
    void refreshDiagnosticsDevice();

    bool m_device_allocated{false};
    bool m_host_synced{true};
    bool m_host_hash_built{false};
    bool m_meta_dirty{false};
    size_t m_device_capacity{0};
    size_t m_mat_capacity{0};
    size_t m_box_capacity{0};
    size_t m_arena_bytes{0};
    size_t m_rk_arena_bytes{0};
    uint32_t m_max_radix_blocks{0};
    uint8_t* d_arena{nullptr};
    uint8_t* d_rk_arena{nullptr};
    mutable float* d_telemetry_buf{nullptr};
    mutable size_t m_telemetry_buf_floats{0};

    // Pre-allocated Device SoA Particle Buffers (256B-aligned sub-slices of d_arena; zero hot-path allocations)
    RealType *d_x{nullptr}, *d_y{nullptr}, *d_z{nullptr};
    RealType *d_vx{nullptr}, *d_vy{nullptr}, *d_vz{nullptr};
    RealType *d_v0x{nullptr}, *d_v0y{nullptr}, *d_v0z{nullptr};
    RealType *d_ax{nullptr}, *d_ay{nullptr}, *d_az{nullptr};

    RealType *d_mass{nullptr}, *d_vol{nullptr}, *d_vol0{nullptr}, *d_rho{nullptr};
    RealType *d_p{nullptr}, *d_e{nullptr}, *d_dm_dt{nullptr}, *d_de_dt{nullptr};
    RealType *d_h{nullptr}, *d_h0{nullptr}, *d_c_sound{nullptr}, *d_omega_h{nullptr};

    RealType *d_sxx{nullptr}, *d_syy{nullptr}, *d_szz{nullptr};
    RealType *d_sxy{nullptr}, *d_syz{nullptr}, *d_szx{nullptr};

    RealType *d_eps_p{nullptr}, *d_damage{nullptr}, *d_temperature{nullptr};
    RealType *d_lambda{nullptr}, *d_t_arrival{nullptr}, *d_s_shock{nullptr}, *d_weibull_factor{nullptr};

    RealType *d_B_inv{nullptr};      // 6 * cap
    RealType *d_grad_p{nullptr};     // 3 * cap (lazy: allocated only for SSPRK2 / RK3)
    RealType *d_grad_rho{nullptr};   // 3 * cap (lazy: allocated only for SSPRK2 / RK3)
    RealType *d_L_vel{nullptr};      // 9 * cap (lazy: allocated only for SSPRK2 / RK3)
    RealType *d_div_v0{nullptr};     // cap     (lazy: allocated only for SSPRK2 / RK3)
    RealType *d_nbr_count{nullptr};  // cap

    RealType *d_F_def{nullptr};      // 9 * cap (optional)
    RealType *d_X0{nullptr};         // 3 * cap (optional)

    uint32_t *d_uid{nullptr};
    int32_t *d_object_id{nullptr};
    int32_t *d_contact_group{nullptr};
    int8_t  *d_ale_mode{nullptr};
    uint8_t *d_h_level{nullptr};
    uint8_t *d_flags{nullptr};

    // Constitutive Material Tables & Rigid Obstacles on Device
    MaterialTable3D* d_materials{nullptr};
    SPHRigidBoxObstacle3D* d_rigid_boxes{nullptr};

    // Lazy SSP-RK2 / SSP-RK3 Stage Backup Buffers (0 B when SymplecticLeapfrog active)
    RealType *d_rk_x0{nullptr}, *d_rk_y0{nullptr}, *d_rk_z0{nullptr};
    RealType *d_rk_px0{nullptr}, *d_rk_py0{nullptr}, *d_rk_pz0{nullptr};
    RealType *d_rk_m0{nullptr}, *d_rk_vol0_stage{nullptr}, *d_rk_Etot0{nullptr};

    // Unified 3-Level Open-Addressed Morton Cell-Range Hash Table ([m_hash_size] slots across all levels)
    int32_t*  d_cell_head_pool{nullptr}; // [m_hash_size] cell_start
    int32_t*  d_cell_end_pool{nullptr};  // [m_hash_size] cell_end
    uint64_t* d_cell_key_pool{nullptr};  // [m_hash_size] open-addressed (lv, ix, iy, iz) key (0xFFFF.. = empty)
    RealType *d_sorted_xyzh{nullptr};               // [4 * cap] contiguous (x, y, z, h)
    SPHVec4<RealType> *d_pack_p1_vel_vol{nullptr};  // Non-owning alias of d_pack_f_hydro0
    SPHVec4<RealType> *d_pack_p1_prho_dmg{nullptr}; // Non-owning alias of d_pack_f_hydro1
    SPHVec4<RealType> *d_pack_f_hydro0{nullptr};    // [cap] owning {vx, vy, vz, p / vol}
    SPHVec4<RealType> *d_pack_f_hydro1{nullptr};    // [cap] owning {rho, e, c_sound, omega_h}
    SPHVec4<RealType> *d_pack_f_stress0{nullptr};   // [cap] owning {sxx, syy, szz, damage} (aliases d_morton_keys + d_sort_perm)
    SPHVec4<RealType> *d_pack_f_stress1{nullptr};   // [cap] owning {sxy, syz, szx, vol} (aliases d_morton_keys_tmp + d_sort_perm_tmp)
    SPHVec4<RealType> *d_pack_muscl{nullptr};       // [4 * cap] packed {grad_p, grad_rho, L_vel}
    SPHVec4<RealType> *d_surf_normal{nullptr};      // [cap] outward unit surface normal {nx, ny, nz, confidence}
    uint32_t *d_pack_f_flags{nullptr};              // [cap] packed (contact_group, dmg_failed, ale_active, is_solid)

    // Pure Device 64-Bit Morton Z-Order Radix Sort Scratch (keys & perms alias d_pack_f_stress0/1)
    uint64_t *d_morton_keys{nullptr}, *d_morton_keys_tmp{nullptr};
    uint32_t *d_sort_perm{nullptr}, *d_sort_perm_tmp{nullptr};
    uint32_t *d_radix_hist{nullptr}; // [16 * m_max_radix_blocks]
    RealType *d_scratch_real{nullptr};
    RealType *d_scratch_F{nullptr};
    RealType *d_scratch_X0{nullptr};
    int32_t  *d_scratch_i32{nullptr};
    int8_t   *d_scratch_i8{nullptr};
    uint8_t  *d_scratch_u8{nullptr};

    // Pre-Allocated Block Reduction, Termination & Gas Splitting Buffers
    RealType *d_red_a{nullptr};      // [1024]
    RealType *d_red_b{nullptr};      // [1024]
    RealType *d_red_out{nullptr};    // [8]
    SPHDiagAccum3D *d_diag_partials{nullptr}; // [1024]
    SPHDiagAccum3D *d_diag_out{nullptr};      // [1]
    SPHLevelStats3D *d_level_partials{nullptr}; // [1024]
    SPHLevelStats3D *d_level_out{nullptr};      // [1]
    int32_t  *d_terminated_flag{nullptr};     // [1]
    uint32_t *d_split_counter{nullptr};       // [2]

    // Multi-Resolution Sparse Nodal Bardenhagen Contact Device Hash (0 B when < 2 solid groups)
    uint8_t  *d_barden_arena{nullptr};
    size_t    m_barden_arena_bytes{0};
    uint32_t  m_dev_barden_cap{0u};
    uint64_t *d_bng_keys{nullptr};
    uint64_t *d_bnt_keys{nullptr};
    RealType *d_bng_data{nullptr};  // [7 * m_dev_barden_cap]: m, px/dvx, py/dvy, pz/dvz, gx/de, gy, gz
    int32_t  *d_bnt_slots{nullptr}; // [6 * m_dev_barden_cap]: up to 6 bng slot indices per shared node
    uint32_t *d_barden_iface_cnt{nullptr}; // [1]
};

} // namespace Blast

#endif // SPH_SOLVER_3D_CUDA_HPP

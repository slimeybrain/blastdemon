#include "sph_solver_3d.hpp"
#include <omp.h>
#include <iostream>
#include <stdexcept>
#include <cstring>
#include <numeric>

namespace Blast {

using SPH3DMath::isReflectingWallBC;
using SPH3DMath::reflectDeviatoricAxis;

template <typename RealType>
SPHSolver3D<RealType>::SPHSolver3D() {
    m_seeder = std::make_unique<MPMSolver3D>();
    m_material_tables.resize(1);
}

template <typename RealType>
void SPHSolver3D<RealType>::setDomainGeometry(float dx, float dy, float dz,
                                              float xmin, float ymin, float zmin,
                                              int nx, int ny, int nz) {
    m_dx = (dx > 1.0e-9f) ? dx : 0.01f;
    m_dy = (dy > 1.0e-9f) ? dy : m_dx;
    m_dz = (dz > 1.0e-9f) ? dz : m_dx;
    m_xmin = xmin;
    m_ymin = ymin;
    m_zmin = zmin;
    m_nx = std::max(1, nx);
    m_ny = std::max(1, ny);
    m_nz = std::max(1, nz);
    if (!m_seeder) m_seeder = std::make_unique<MPMSolver3D>();
    // Zero-allocation background grid reference for particle seeding
    m_seeder->setDomainGeometry(m_dx, m_dy, m_dz, m_xmin, m_ymin, m_zmin, m_nx, m_ny, m_nz);
}

template <typename RealType>
void SPHSolver3D<RealType>::setBoundaryConditions(MPMBoundaryCondition3D x_min, MPMBoundaryCondition3D x_max,
                                                  MPMBoundaryCondition3D y_min, MPMBoundaryCondition3D y_max,
                                                  MPMBoundaryCondition3D z_min, MPMBoundaryCondition3D z_max) {
    m_bcs[0] = x_min; m_bcs[1] = x_max;
    m_bcs[2] = y_min; m_bcs[3] = y_max;
    m_bcs[4] = z_min; m_bcs[5] = z_max;
}

template <typename RealType>
void SPHSolver3D<RealType>::setObjectALEMode(int obj_id, SPHALEMode mode) {
    if (obj_id < 0) return;
    if (obj_id >= static_cast<int>(m_obj_ale_mode.size())) {
        m_obj_ale_mode.resize(obj_id + 1, SPHALEMode::Inherit);
    }
    m_obj_ale_mode[obj_id] = mode;
}

template <typename RealType>
void SPHSolver3D<RealType>::setObjectContactGroup(int obj_id, int group_id) {
    if (obj_id < 0) return;
    if (obj_id >= static_cast<int>(m_obj_contact_group.size())) {
        m_obj_contact_group.resize(obj_id + 1, -1);
    }
    m_obj_contact_group[obj_id] = group_id;
}

template <typename RealType>
void SPHSolver3D<RealType>::setObjectKinematicFlags(int obj_id, bool is_rigid, bool is_fixed) {
    if (obj_id < 0) return;
    if (obj_id >= static_cast<int>(m_obj_kinematic_flags.size())) {
        m_obj_kinematic_flags.resize(obj_id + 1, 0u);
    }
    uint8_t f = 0u;
    if (is_rigid) f |= SPHParticleFlags::IsRigid;
    if (is_fixed) f |= SPHParticleFlags::IsFixed;
    m_obj_kinematic_flags[obj_id] = f;
}

template <typename RealType>
void SPHSolver3D<RealType>::addBoxObject(
    int obj_id, float pos_x, float pos_y, float pos_z,
    float size_x, float size_y, float size_z,
    float vel_x, float vel_y, float vel_z,
    float angular_vel_x, float angular_vel_y, float angular_vel_z,
    float density, float E, float nu,
    float yield_stress, float hardening, float failure_strain,
    float tensile_failure_stress, int ppc,
    MPMParticleDistribution particle_dist,
    MPMBoundaryFilling boundary_fill,
    float rot_x, float rot_y, float rot_z,
    float clip_z_min, float clip_z_max
) {
    if (!m_seeder) m_seeder = std::make_unique<MPMSolver3D>();
    m_seeder->addBoxObject(obj_id, pos_x, pos_y, pos_z, size_x, size_y, size_z,
                           vel_x, vel_y, vel_z, angular_vel_x, angular_vel_y, angular_vel_z,
                           density, E, nu, yield_stress, hardening, failure_strain,
                           tensile_failure_stress, ppc, particle_dist, boundary_fill,
                           rot_x, rot_y, rot_z, clip_z_min, clip_z_max);
}

template <typename RealType>
void SPHSolver3D<RealType>::addSphereObject(
    int obj_id, float pos_x, float pos_y, float pos_z,
    float radius, float inner_radius,
    float vel_x, float vel_y, float vel_z,
    float angular_vel_x, float angular_vel_y, float angular_vel_z,
    float density, float E, float nu,
    float yield_stress, float hardening, float failure_strain,
    float tensile_failure_stress, int ppc,
    MPMParticleDistribution particle_dist,
    MPMBoundaryFilling boundary_fill,
    float rot_x, float rot_y, float rot_z,
    float clip_z_min, float clip_z_max
) {
    if (!m_seeder) m_seeder = std::make_unique<MPMSolver3D>();
    m_seeder->addSphereObject(obj_id, pos_x, pos_y, pos_z, radius, inner_radius,
                              vel_x, vel_y, vel_z, angular_vel_x, angular_vel_y, angular_vel_z,
                              density, E, nu, yield_stress, hardening, failure_strain,
                              tensile_failure_stress, ppc, particle_dist, boundary_fill,
                              rot_x, rot_y, rot_z, clip_z_min, clip_z_max);
}

template <typename RealType>
void SPHSolver3D<RealType>::addCylinderObject(
    int obj_id, float pos_x, float pos_y, float pos_z,
    float radius, float inner_radius, float height,
    float vel_x, float vel_y, float vel_z,
    float angular_vel_x, float angular_vel_y, float angular_vel_z,
    float density, float E, float nu,
    float yield_stress, float hardening, float failure_strain,
    float tensile_failure_stress, int ppc,
    MPMParticleDistribution particle_dist,
    MPMBoundaryFilling boundary_fill,
    float rot_x, float rot_y, float rot_z,
    float clip_z_min, float clip_z_max
) {
    if (!m_seeder) m_seeder = std::make_unique<MPMSolver3D>();
    m_seeder->addCylinderObject(obj_id, pos_x, pos_y, pos_z, radius, inner_radius, height,
                                vel_x, vel_y, vel_z, angular_vel_x, angular_vel_y, angular_vel_z,
                                density, E, nu, yield_stress, hardening, failure_strain,
                                tensile_failure_stress, ppc, particle_dist, boundary_fill,
                                rot_x, rot_y, rot_z, clip_z_min, clip_z_max);
}

template <typename RealType>
void SPHSolver3D<RealType>::addSTLObject(
    int obj_id, const std::string& stl_filepath,
    float pos_x, float pos_y, float pos_z,
    float scale_x, float scale_y, float scale_z,
    float vel_x, float vel_y, float vel_z,
    float angular_vel_x, float angular_vel_y, float angular_vel_z,
    float density, float E, float nu,
    float yield_stress, float hardening, float failure_strain,
    float tensile_failure_stress, int ppc,
    MPMParticleDistribution particle_dist,
    MPMBoundaryFilling boundary_fill,
    const std::string& voxelization_method,
    float rot_x, float rot_y, float rot_z,
    const std::string& origin_mode
) {
    if (!m_seeder) m_seeder = std::make_unique<MPMSolver3D>();
    m_seeder->addSTLObject(obj_id, stl_filepath, pos_x, pos_y, pos_z, scale_x, scale_y, scale_z,
                           vel_x, vel_y, vel_z, angular_vel_x, angular_vel_y, angular_vel_z,
                           density, E, nu, yield_stress, hardening, failure_strain,
                           tensile_failure_stress, ppc, particle_dist, boundary_fill,
                           voxelization_method, rot_x, rot_y, rot_z, origin_mode);
}

template <typename RealType>
void SPHSolver3D<RealType>::addRawParticle(
    int obj_id, double x, double y, double z,
    double vx, double vy, double vz,
    double mass, double vol, double rho, double p, double e_int,
    double h_init, double temp
) {
    m_raw_seeds.push_back(RawSeedParticle{
        obj_id, x, y, z, vx, vy, vz, mass, vol, rho, p, e_int, h_init, temp
    });
}

template <typename RealType>
void SPHSolver3D<RealType>::setMaterialTable(int object_id, const MaterialTable3D& mat) {
    if (object_id < 0) return;
    if (object_id >= static_cast<int>(m_material_tables.size())) {
        m_material_tables.resize(object_id + 1);
    }
    m_material_tables[object_id] = mat;
    m_material_tables[object_id].synchronizePillars();
    if (m_material_tables[object_id].cell_dx <= 0.0f) {
        m_material_tables[object_id].cell_dx = m_dx;
    }
    if (m_seeder) {
        auto& st = m_seeder->getMaterialTables();
        if (object_id >= static_cast<int>(st.size())) st.resize(object_id + 1);
        st[object_id] = m_material_tables[object_id];
    }
}

template <typename RealType>
void SPHSolver3D<RealType>::initMaterialHeterogeneity(int obj_id) {
    if (m_seeder && obj_id >= 0 && obj_id < static_cast<int>(m_material_tables.size())) {
        auto& st = m_seeder->getMaterialTables();
        if (obj_id >= static_cast<int>(st.size())) st.resize(obj_id + 1);
        st[obj_id] = m_material_tables[obj_id];
        m_seeder->initMaterialHeterogeneity(obj_id);
    }
}

template <typename RealType>
void SPHSolver3D<RealType>::setObjectInitialTemperature(int obj_id, float temp_k, bool predetonated) {
    if (m_seeder) {
        const auto& mt = (obj_id >= 0 && obj_id < static_cast<int>(m_material_tables.size()))
                       ? m_material_tables[obj_id] : MaterialTable3D{};
        for (auto& p : m_seeder->getParticles()) {
            if (p.object_id == obj_id) {
                p.temperature = temp_k;
                if (!isEnergeticModel(mt.material_model) && mt.Cp > 0.0f && temp_k > mt.T_room) {
                    p.e_int = mt.Cp * (temp_k - mt.T_room);
                }
                if (predetonated && isEnergeticModel(mt.material_model)) {
                    p.lambda = 1.0f;
                    p.t_arrival = 0.0f;
                    p.e_int = mt.detonation_energy;
                }
            }
        }
    }
}

template <typename RealType>
void SPHSolver3D<RealType>::finalizeInitialization() {
    const size_t seeded_mpm = m_seeder ? m_seeder->getParticles().size() : 0ULL;
    const size_t seeded_raw = m_raw_seeds.size();
    const size_t n_init = seeded_mpm + seeded_raw;
    if (n_init == 0) {
        if (m_initialized && m_soa.count > 0) return;
        throw std::runtime_error("[SPHSolver3D] Cannot initialize 3D Gamma-SPH ALE solver with 0 particles.");
    }

    const float cap_mult = m_cfg.enable_gas_splitting ? std::max(1.0f, m_cfg.split_capacity_factor) : 1.0f;
    const size_t cap = std::max<size_t>(n_init, static_cast<size_t>(std::ceil(static_cast<double>(n_init) * cap_mult)));

    bool need_F = false;
    bool need_TL = (m_cfg.ale_mode == SPHALEMode::TotalLagrangianSolid);
    for (const auto& mt : m_material_tables) {
        if (mt.material_model == MPMMaterialModel::HyperelasticYeoh ||
            mt.material_model == MPMMaterialModel::HyperelasticMooneyRivlin) {
            need_F = true;
        }
    }
    for (auto m : m_obj_ale_mode) {
        if (m == SPHALEMode::TotalLagrangianSolid) need_TL = true;
    }

    const bool gpu_mode = this->isCUDA();
    m_soa.allocate(cap, need_F, need_TL, gpu_mode);
    if (!gpu_mode) {
        m_sort_scratch.allocate(cap, need_F, need_TL, false);
    } else {
        m_sort_scratch = SPHParticleSoA3D<RealType>{};
    }
    m_soa.count = n_init;

    RealType h_min_seed = static_cast<RealType>(1.0e30);
    RealType h_max_seed = static_cast<RealType>(0.0);

    size_t idx = 0;
    if (m_seeder) {
        const auto& pts = m_seeder->getParticles();
        for (size_t i = 0; i < pts.size(); ++i, ++idx) {
            const auto& p = pts[i];
            const int oid = std::max(0, p.object_id);
            const MaterialTable3D& mat = (oid < static_cast<int>(m_material_tables.size()))
                                       ? m_material_tables[oid] : m_material_tables[0];

            m_soa.x[idx] = static_cast<RealType>(p.x[0]);
            m_soa.y[idx] = static_cast<RealType>(p.x[1]);
            m_soa.z[idx] = static_cast<RealType>(p.x[2]);
            m_soa.vx[idx] = static_cast<RealType>(p.v[0]);
            m_soa.vy[idx] = static_cast<RealType>(p.v[1]);
            m_soa.vz[idx] = static_cast<RealType>(p.v[2]);
            m_soa.v0x[idx] = m_soa.vx[idx];
            m_soa.v0y[idx] = m_soa.vy[idx];
            m_soa.v0z[idx] = m_soa.vz[idx];

            const RealType vol_p = static_cast<RealType>(std::max(1.0e-24f, p.V > 0.0f ? p.V : p.V0));
            const RealType rho_p = static_cast<RealType>(p.rho > 0.0f ? p.rho : (mat.density > 0.0f ? mat.density : 1000.0f));
            const RealType mass_p = (p.m > 0.0f) ? static_cast<RealType>(p.m) : (rho_p * vol_p);

            m_soa.mass[idx] = mass_p;
            m_soa.vol[idx]  = vol_p;
            m_soa.vol0[idx] = static_cast<RealType>(p.V0 > 0.0f ? p.V0 : p.V);
            m_soa.rho[idx]  = mass_p / vol_p;
            m_soa.e[idx]    = static_cast<RealType>(p.e_int);
            m_soa.temperature[idx] = static_cast<RealType>(p.temperature);
            m_soa.eps_p[idx]  = static_cast<RealType>(p.ep_bar);
            m_soa.damage[idx] = static_cast<RealType>(p.damage);
            m_soa.lambda[idx] = static_cast<RealType>(p.lambda);
            m_soa.t_arrival[idx] = static_cast<RealType>(p.t_arrival);
            m_soa.s_shock[idx]   = static_cast<RealType>(p.s_shock);
            m_soa.weibull_factor[idx] = static_cast<RealType>(p.weibull_factor > 0.0f ? p.weibull_factor : 1.0f);

            const RealType dp_i = std::cbrt(vol_p);
            const RealType h_i = static_cast<RealType>(m_cfg.h_factor) * dp_i;
            m_soa.h[idx]  = h_i;
            m_soa.h0[idx] = h_i;
            if (h_i < h_min_seed) h_min_seed = h_i;
            if (h_i > h_max_seed) h_max_seed = h_i;

            // Extract pressure and deviatoric stress from Cauchy stress
            const RealType s00 = static_cast<RealType>(p.sigma.data[0]);
            const RealType s11 = static_cast<RealType>(p.sigma.data[1]);
            const RealType s22 = static_cast<RealType>(p.sigma.data[2]);
            const RealType p_init = -(s00 + s11 + s22) / static_cast<RealType>(3.0);
            m_soa.p[idx]   = p_init;
            m_soa.sxx[idx] = s00 + p_init;
            m_soa.syy[idx] = s11 + p_init;
            m_soa.szz[idx] = s22 + p_init;
            m_soa.sxy[idx] = static_cast<RealType>(p.sigma.data[3]);
            m_soa.syz[idx] = static_cast<RealType>(p.sigma.data[4]);
            m_soa.szx[idx] = static_cast<RealType>(p.sigma.data[5]);

            // Initial EOS pressure/sound speed evaluation
            if (mat.material_model == MPMMaterialModel::IdealGas && m_soa.e[idx] <= static_cast<RealType>(0)) {
                const RealType p_amb = static_cast<RealType>(m_cfg.ambient_pressure > 0.0f ? m_cfg.ambient_pressure : 101325.0f);
                const RealType gam = static_cast<RealType>(mat.ideal_gamma > 1.001f ? mat.ideal_gamma : 1.4f);
                m_soa.e[idx] = p_amb / ((gam - static_cast<RealType>(1.0)) * m_soa.rho[idx]);
            }
            RealType p_eos = m_soa.p[idx], c_eos = static_cast<RealType>(100.0);
            SPH3DMath::evalFluidOrGasEOS(mat, m_soa.rho[idx], m_soa.e[idx], static_cast<RealType>(1.0), m_soa.lambda[idx], p_eos, c_eos);
            if (std::abs(p_init) < static_cast<RealType>(1.0e-6)) m_soa.p[idx] = p_eos;
            m_soa.c_sound[idx] = c_eos;

            m_soa.uid[idx] = static_cast<uint32_t>(idx);
            m_soa.object_id[idx] = oid;
            const int cgrp = (oid < static_cast<int>(m_obj_contact_group.size()) && m_obj_contact_group[oid] >= 0)
                           ? m_obj_contact_group[oid] : oid;
            m_soa.contact_group[idx] = cgrp;
            const SPHALEMode amode = (oid < static_cast<int>(m_obj_ale_mode.size()))
                                   ? m_obj_ale_mode[oid] : SPHALEMode::Inherit;
            m_soa.ale_mode[idx] = static_cast<int8_t>(amode);
            uint8_t kflags = SPHParticleFlags::Active;
            if (oid < static_cast<int>(m_obj_kinematic_flags.size())) {
                kflags |= m_obj_kinematic_flags[oid];
            }
            m_soa.flags[idx] = kflags;
            if (need_TL) {
                m_soa.X0[idx * 3 + 0] = m_soa.x[idx];
                m_soa.X0[idx * 3 + 1] = m_soa.y[idx];
                m_soa.X0[idx * 3 + 2] = m_soa.z[idx];
            }
        }
        // Release temporary AoS seeder vector immediately so steady-state memory is strictly SoA!
        m_seeder.reset();
    }

    for (size_t i = 0; i < m_raw_seeds.size(); ++i, ++idx) {
        const auto& r = m_raw_seeds[i];
        const int oid = std::max(0, r.obj_id);
        if (oid >= static_cast<int>(m_material_tables.size())) {
            m_material_tables.resize(oid + 1);
        }
        const MaterialTable3D& mat = m_material_tables[oid];

        m_soa.x[idx] = static_cast<RealType>(r.x);
        m_soa.y[idx] = static_cast<RealType>(r.y);
        m_soa.z[idx] = static_cast<RealType>(r.z);
        m_soa.vx[idx] = static_cast<RealType>(r.vx);
        m_soa.vy[idx] = static_cast<RealType>(r.vy);
        m_soa.vz[idx] = static_cast<RealType>(r.vz);
        m_soa.v0x[idx] = m_soa.vx[idx];
        m_soa.v0y[idx] = m_soa.vy[idx];
        m_soa.v0z[idx] = m_soa.vz[idx];

        const RealType vol_p = static_cast<RealType>(std::max(1.0e-24, r.vol));
        const RealType rho_p = static_cast<RealType>(std::max(1.0e-7, r.rho));
        const RealType mass_p = (r.mass > 0.0) ? static_cast<RealType>(r.mass) : (rho_p * vol_p);

        m_soa.mass[idx] = mass_p;
        m_soa.vol[idx]  = vol_p;
        m_soa.vol0[idx] = vol_p;
        m_soa.rho[idx]  = rho_p;
        m_soa.p[idx]    = static_cast<RealType>(r.p);
        m_soa.e[idx]    = static_cast<RealType>(r.e_int);
        m_soa.temperature[idx] = static_cast<RealType>(r.temp);

        const RealType h_i = (r.h_init > 0.0)
            ? static_cast<RealType>(r.h_init)
            : (static_cast<RealType>(m_cfg.h_factor) * std::cbrt(vol_p));
        m_soa.h[idx]  = h_i;
        m_soa.h0[idx] = h_i;
        if (h_i < h_min_seed) h_min_seed = h_i;
        if (h_i > h_max_seed) h_max_seed = h_i;

        RealType p_eos = m_soa.p[idx], c_eos = static_cast<RealType>(100.0);
        SPH3DMath::evalFluidOrGasEOS(mat, m_soa.rho[idx], m_soa.e[idx], static_cast<RealType>(1.0), m_soa.lambda[idx], p_eos, c_eos);
        if (std::abs(m_soa.p[idx]) < static_cast<RealType>(1.0e-12)) m_soa.p[idx] = p_eos;
        m_soa.c_sound[idx] = c_eos;

        m_soa.uid[idx] = static_cast<uint32_t>(idx);
        m_soa.object_id[idx] = oid;
        const int cgrp = (oid < static_cast<int>(m_obj_contact_group.size()) && m_obj_contact_group[oid] >= 0)
                       ? m_obj_contact_group[oid] : oid;
        m_soa.contact_group[idx] = cgrp;
        const SPHALEMode amode = (oid < static_cast<int>(m_obj_ale_mode.size()))
                               ? m_obj_ale_mode[oid] : SPHALEMode::Inherit;
        m_soa.ale_mode[idx] = static_cast<int8_t>(amode);
        uint8_t kflags = SPHParticleFlags::Active;
        if (oid < static_cast<int>(m_obj_kinematic_flags.size())) {
            kflags |= m_obj_kinematic_flags[oid];
        }
        m_soa.flags[idx] = kflags;
        if (need_TL) {
            m_soa.X0[idx * 3 + 0] = m_soa.x[idx];
            m_soa.X0[idx * 3 + 1] = m_soa.y[idx];
            m_soa.X0[idx * 3 + 2] = m_soa.z[idx];
        }
    }
    m_raw_seeds.clear();
    m_raw_seeds.shrink_to_fit();

    // ------------------------------------------------------------------------
    // SPH-Specific Seed Sanitization (Conservative Sliver Merge + Wall Standoff)
    // Leaves MPMSolver3D completely untouched while guaranteeing SPH stability
    // across Hexagonal Partial, BlueNoise, Jittered, and Cartesian seedings.
    // ------------------------------------------------------------------------
    {
        const size_t n_obj_s = std::max<size_t>(1ULL, m_material_tables.size());
        std::vector<double> obj_sum_v2(n_obj_s, 0.0), obj_sum_v1(n_obj_s, 0.0);
        for (size_t i = 0; i < m_soa.count; ++i) {
            if (!(m_soa.flags[i] & SPHParticleFlags::Active)) continue;
            const int oid = m_soa.object_id[i];
            if (oid >= 0 && static_cast<size_t>(oid) < n_obj_s) {
                const double vi = static_cast<double>(m_soa.vol[i]);
                obj_sum_v2[oid] += vi * vi;
                obj_sum_v1[oid] += vi;
            }
        }
        std::vector<double> obj_v_nom(n_obj_s, 0.0);
        for (size_t o = 0; o < n_obj_s; ++o) {
            if (obj_sum_v1[o] > 1.0e-30) obj_v_nom[o] = obj_sum_v2[o] / obj_sum_v1[o];
        }

        // Identify sliver particles (vol < 0.55 * V_nom, e.g. Hexagonal Partial 0.5*V or BlueNoise boundary slivers)
        std::vector<size_t> slivers;
        std::vector<uint8_t> is_sliver(m_soa.count, 0);
        double max_dp_nom = 0.0;
        for (size_t i = 0; i < m_soa.count; ++i) {
            if (!(m_soa.flags[i] & SPHParticleFlags::Active)) continue;
            if (m_soa.flags[i] & (SPHParticleFlags::IsFixed | SPHParticleFlags::IsRigid)) continue;
            const int oid = m_soa.object_id[i];
            if (oid < 0 || static_cast<size_t>(oid) >= n_obj_s) continue;
            const double vn = obj_v_nom[oid];
            if (vn > 1.0e-30) {
                const double dp_n = std::cbrt(vn);
                if (dp_n > max_dp_nom) max_dp_nom = dp_n;
                if (static_cast<double>(m_soa.vol[i]) < 0.55 * vn) {
                    is_sliver[i] = 1;
                    slivers.push_back(i);
                }
            }
        }

        if (!slivers.empty() && max_dp_nom > 1.0e-12) {
            const double cell_s = 2.5 * max_dp_nom;
            const double inv_cs = 1.0 / cell_s;
            uint32_t h_sz = 1024u;
            while (h_sz < m_soa.count * 2u && h_sz < (1u << 22)) h_sz <<= 1u;
            const uint32_t h_mask = h_sz - 1u;
            std::vector<int32_t> head(h_sz, -1);
            std::vector<int32_t> next(m_soa.count, -1);
            std::vector<int32_t> cix(m_soa.count, 0), ciy(m_soa.count, 0), ciz(m_soa.count, 0);
            for (size_t i = 0; i < m_soa.count; ++i) {
                if (is_sliver[i] || !(m_soa.flags[i] & SPHParticleFlags::Active)) continue;
                const int32_t gx = static_cast<int32_t>(std::floor(static_cast<double>(m_soa.x[i]) * inv_cs));
                const int32_t gy = static_cast<int32_t>(std::floor(static_cast<double>(m_soa.y[i]) * inv_cs));
                const int32_t gz = static_cast<int32_t>(std::floor(static_cast<double>(m_soa.z[i]) * inv_cs));
                cix[i] = gx; ciy[i] = gy; ciz[i] = gz;
                const uint32_t sl = SPH3DMath::hashCell3D(gx, gy, gz, h_mask);
                next[i] = head[sl];
                head[sl] = static_cast<int32_t>(i);
            }

            std::vector<uint8_t> removed(m_soa.count, 0);
            size_t merged_count = 0;
            for (size_t si : slivers) {
                const int oid = m_soa.object_id[si];
                const double vn = obj_v_nom[oid];
                const double r_search = 2.5 * std::cbrt(vn);
                const double r2_max = r_search * r_search;
                const double xi = static_cast<double>(m_soa.x[si]);
                const double yi = static_cast<double>(m_soa.y[si]);
                const double zi = static_cast<double>(m_soa.z[si]);
                const int32_t gx = static_cast<int32_t>(std::floor(xi * inv_cs));
                const int32_t gy = static_cast<int32_t>(std::floor(yi * inv_cs));
                const int32_t gz = static_cast<int32_t>(std::floor(zi * inv_cs));

                int32_t best_j = -1;
                double best_d2 = r2_max;
                int32_t fallback_j = -1;
                double fallback_d2 = r2_max;
                const double vi = static_cast<double>(m_soa.vol[si]);

                for (int32_t dz = -1; dz <= 1; ++dz) {
                    for (int32_t dy = -1; dy <= 1; ++dy) {
                        for (int32_t dx = -1; dx <= 1; ++dx) {
                            const int32_t cx = gx + dx, cy = gy + dy, cz = gz + dz;
                            const uint32_t sl = SPH3DMath::hashCell3D(cx, cy, cz, h_mask);
                            for (int32_t j = head[sl]; j >= 0; j = next[j]) {
                                if (cix[j] != cx || ciy[j] != cy || ciz[j] != cz) continue;
                                if (m_soa.object_id[j] != oid) continue;
                                const double ddx = static_cast<double>(m_soa.x[j]) - xi;
                                const double ddy = static_cast<double>(m_soa.y[j]) - yi;
                                const double ddz = static_cast<double>(m_soa.z[j]) - zi;
                                const double d2 = ddx * ddx + ddy * ddy + ddz * ddz;
                                if (d2 < fallback_d2) {
                                    fallback_d2 = d2;
                                    fallback_j = j;
                                }
                                if (d2 < best_d2 && (static_cast<double>(m_soa.vol[j]) + vi) <= 1.85 * vn) {
                                    best_d2 = d2;
                                    best_j = j;
                                }
                            }
                        }
                    }
                }
                const int32_t target = (best_j >= 0) ? best_j : fallback_j;
                if (target >= 0) {
                    const size_t tj = static_cast<size_t>(target);
                    const double mi = static_cast<double>(m_soa.mass[si]);
                    const double mj = static_cast<double>(m_soa.mass[tj]);
                    const double m_new = mi + mj;
                    const double inv_m = (m_new > 1.0e-30) ? (1.0 / m_new) : 0.0;
                    const double v_new = static_cast<double>(m_soa.vol[tj]) + vi;
                    const double v0_new = static_cast<double>(m_soa.vol0[tj]) + static_cast<double>(m_soa.vol0[si]);
                    m_soa.x[tj]  = static_cast<RealType>((mj * m_soa.x[tj]  + mi * m_soa.x[si])  * inv_m);
                    m_soa.y[tj]  = static_cast<RealType>((mj * m_soa.y[tj]  + mi * m_soa.y[si])  * inv_m);
                    m_soa.z[tj]  = static_cast<RealType>((mj * m_soa.z[tj]  + mi * m_soa.z[si])  * inv_m);
                    m_soa.vx[tj] = static_cast<RealType>((mj * m_soa.vx[tj] + mi * m_soa.vx[si]) * inv_m);
                    m_soa.vy[tj] = static_cast<RealType>((mj * m_soa.vy[tj] + mi * m_soa.vy[si]) * inv_m);
                    m_soa.vz[tj] = static_cast<RealType>((mj * m_soa.vz[tj] + mi * m_soa.vz[si]) * inv_m);
                    m_soa.v0x[tj] = m_soa.vx[tj]; m_soa.v0y[tj] = m_soa.vy[tj]; m_soa.v0z[tj] = m_soa.vz[tj];
                    m_soa.e[tj]   = static_cast<RealType>((mj * m_soa.e[tj]  + mi * m_soa.e[si])  * inv_m);
                    m_soa.mass[tj] = static_cast<RealType>(m_new);
                    m_soa.vol[tj]  = static_cast<RealType>(v_new);
                    m_soa.vol0[tj] = static_cast<RealType>(v0_new);
                    m_soa.rho[tj]  = static_cast<RealType>(m_new / std::max(1.0e-30, v_new));
                    const RealType h_new = static_cast<RealType>(m_cfg.h_factor * std::cbrt(v_new));
                    m_soa.h[tj] = h_new;
                    m_soa.h0[tj] = h_new;
                    if (need_TL) {
                        m_soa.X0[tj * 3 + 0] = m_soa.x[tj];
                        m_soa.X0[tj * 3 + 1] = m_soa.y[tj];
                        m_soa.X0[tj * 3 + 2] = m_soa.z[tj];
                    }
                    removed[si] = 1;
                    merged_count++;
                }
            }

            if (merged_count > 0) {
                size_t dst = 0;
                for (size_t src = 0; src < m_soa.count; ++src) {
                    if (removed[src]) continue;
                    if (dst != src) {
                        m_soa.x[dst] = m_soa.x[src]; m_soa.y[dst] = m_soa.y[src]; m_soa.z[dst] = m_soa.z[src];
                        m_soa.vx[dst] = m_soa.vx[src]; m_soa.vy[dst] = m_soa.vy[src]; m_soa.vz[dst] = m_soa.vz[src];
                        m_soa.v0x[dst] = m_soa.v0x[src]; m_soa.v0y[dst] = m_soa.v0y[src]; m_soa.v0z[dst] = m_soa.v0z[src];
                        m_soa.mass[dst] = m_soa.mass[src]; m_soa.vol[dst] = m_soa.vol[src]; m_soa.vol0[dst] = m_soa.vol0[src];
                        m_soa.rho[dst] = m_soa.rho[src]; m_soa.p[dst] = m_soa.p[src]; m_soa.e[dst] = m_soa.e[src];
                        m_soa.h[dst] = m_soa.h[src]; m_soa.h0[dst] = m_soa.h0[src]; m_soa.c_sound[dst] = m_soa.c_sound[src];
                        m_soa.sxx[dst] = m_soa.sxx[src]; m_soa.syy[dst] = m_soa.syy[src]; m_soa.szz[dst] = m_soa.szz[src];
                        m_soa.sxy[dst] = m_soa.sxy[src]; m_soa.syz[dst] = m_soa.syz[src]; m_soa.szx[dst] = m_soa.szx[src];
                        m_soa.eps_p[dst] = m_soa.eps_p[src]; m_soa.damage[dst] = m_soa.damage[src];
                        m_soa.temperature[dst] = m_soa.temperature[src]; m_soa.lambda[dst] = m_soa.lambda[src];
                        m_soa.t_arrival[dst] = m_soa.t_arrival[src]; m_soa.s_shock[dst] = m_soa.s_shock[src];
                        m_soa.weibull_factor[dst] = m_soa.weibull_factor[src];
                        m_soa.object_id[dst] = m_soa.object_id[src]; m_soa.contact_group[dst] = m_soa.contact_group[src];
                        m_soa.ale_mode[dst] = m_soa.ale_mode[src]; m_soa.flags[dst] = m_soa.flags[src];
                        if (need_TL) {
                            m_soa.X0[dst * 3 + 0] = m_soa.X0[src * 3 + 0];
                            m_soa.X0[dst * 3 + 1] = m_soa.X0[src * 3 + 1];
                            m_soa.X0[dst * 3 + 2] = m_soa.X0[src * 3 + 2];
                        }
                    }
                    m_soa.uid[dst] = static_cast<uint32_t>(dst);
                    dst++;
                }
                m_soa.count = dst;
            }
        }

        // Enforce minimum 0.35 * dp_i standoff from reflecting domain walls so BlueNoise/Jittered
        // particles never start flush on Xmin/Ymin/Zmin (which causes r -> 0 mirror-ghost singularities).
        const RealType wall_pos[6] = {
            static_cast<RealType>(getXMin()), static_cast<RealType>(getXMax()),
            static_cast<RealType>(getYMin()), static_cast<RealType>(getYMax()),
            static_cast<RealType>(getZMin()), static_cast<RealType>(getZMax())
        };
        for (size_t i = 0; i < m_soa.count; ++i) {
            if (!(m_soa.flags[i] & SPHParticleFlags::Active)) continue;
            if (m_soa.flags[i] & (SPHParticleFlags::IsFixed | SPHParticleFlags::IsRigid)) continue;
            const RealType standoff = static_cast<RealType>(0.35) * std::cbrt(m_soa.vol[i]);
            if (isReflectingWallBC(m_bcs[0]) && m_soa.x[i] < wall_pos[0] + standoff) m_soa.x[i] = wall_pos[0] + standoff;
            if (isReflectingWallBC(m_bcs[1]) && m_soa.x[i] > wall_pos[1] - standoff) m_soa.x[i] = wall_pos[1] - standoff;
            if (isReflectingWallBC(m_bcs[2]) && m_soa.y[i] < wall_pos[2] + standoff) m_soa.y[i] = wall_pos[2] + standoff;
            if (isReflectingWallBC(m_bcs[3]) && m_soa.y[i] > wall_pos[3] - standoff) m_soa.y[i] = wall_pos[3] - standoff;
            if (isReflectingWallBC(m_bcs[4]) && m_soa.z[i] < wall_pos[4] + standoff) m_soa.z[i] = wall_pos[4] + standoff;
            if (isReflectingWallBC(m_bcs[5]) && m_soa.z[i] > wall_pos[5] - standoff) m_soa.z[i] = wall_pos[5] - standoff;
            if (need_TL) {
                m_soa.X0[i * 3 + 0] = m_soa.x[i];
                m_soa.X0[i * 3 + 1] = m_soa.y[i];
                m_soa.X0[i * 3 + 2] = m_soa.z[i];
            }
        }
    }

    // Compute per-object volume-weighted mean h so any remaining partial particles
    // maintain adequate neighbor support without collapsing the global CFL timestep.
    const size_t n_obj_slots = std::max<size_t>(1ULL, m_material_tables.size());
    std::vector<double> obj_sum_vh(n_obj_slots, 0.0), obj_sum_v(n_obj_slots, 0.0);
    double sum_vh = 0.0, sum_v = 0.0;
    h_min_seed = static_cast<RealType>(1.0e30);
    h_max_seed = static_cast<RealType>(0.0);
    for (size_t i = 0; i < m_soa.count; ++i) {
        if (m_soa.flags[i] & SPHParticleFlags::Active) {
            const double vi = static_cast<double>(m_soa.vol[i]);
            const double hi = static_cast<double>(m_soa.h[i]);
            sum_vh += vi * hi;
            sum_v  += vi;
            const int oid = m_soa.object_id[i];
            if (oid >= 0 && static_cast<size_t>(oid) < n_obj_slots) {
                obj_sum_vh[oid] += vi * hi;
                obj_sum_v[oid]  += vi;
            }
            if (m_soa.h[i] < h_min_seed) h_min_seed = m_soa.h[i];
            if (m_soa.h[i] > h_max_seed) h_max_seed = m_soa.h[i];
        }
    }
    for (size_t i = 0; i < m_soa.count; ++i) {
        if (!(m_soa.flags[i] & SPHParticleFlags::Active)) continue;
        const int oid = m_soa.object_id[i];
        if (oid >= 0 && static_cast<size_t>(oid) < n_obj_slots && obj_sum_v[oid] > 1.0e-30) {
            const RealType h_floor = static_cast<RealType>(0.85 * (obj_sum_vh[oid] / obj_sum_v[oid]));
            if (m_soa.h[i] < h_floor) {
                m_soa.h[i]  = h_floor;
                m_soa.h0[i] = h_floor;
            }
        }
    }
    const RealType h_nom = (sum_v > 1.0e-30) ? static_cast<RealType>(sum_vh / sum_v) : h_min_seed;
    m_h_base = (h_nom < static_cast<RealType>(1.0e20) && h_nom > static_cast<RealType>(1.0e-9))
             ? h_nom : static_cast<RealType>(0.01);
    m_h_max_cur = std::max(m_h_base, h_max_seed);

    // Multi-Resolution Sparse Nodal Bardenhagen Contact initialization (0 B if < 2 solid contact groups)
    {
        double dp_min_s = 1.0e30, dp_max_s = 0.0;
        int first_cgrp = -1;
        bool multi_grp = false;
        size_t n_solid = 0;
        for (size_t i = 0; i < m_soa.count; ++i) {
            if (!(m_soa.flags[i] & SPHParticleFlags::Active)) continue;
            const int oid = m_soa.object_id[i];
            if (oid < 0 || static_cast<size_t>(oid) >= m_material_tables.size()) continue;
            const MaterialTable3D& mat = m_material_tables[oid];
            if (mat.material_model == MPMMaterialModel::IdealGas ||
                mat.material_model == MPMMaterialModel::TaitWater) continue;
            n_solid++;
            const double dpi = std::cbrt(std::max(1.0e-24, static_cast<double>(m_soa.vol0[i])));
            if (dpi < dp_min_s) dp_min_s = dpi;
            if (dpi > dp_max_s) dp_max_s = dpi;
            const int cg = m_soa.contact_group[i];
            if (first_cgrp < 0) first_cgrp = cg;
            else if (cg != first_cgrp) multi_grp = true;
        }
        m_has_multi_solid_groups = multi_grp;
        if (multi_grp && dp_max_s > 1.0e-12) {
            // Base particle spacing dp_ref; Quadratic B-Spline grid uses dx_g = 0.65 * dp_level (support radius 0.975*dp).
            const double dp_ref = (dp_max_s <= 1.25 * dp_min_s) ? dp_max_s : dp_min_s;
            m_dp_contact_base = static_cast<RealType>(dp_ref);
            m_dp_contact_max  = static_cast<RealType>(dp_max_s);
            uint32_t cap = 32768u;
            const size_t target = std::clamp<size_t>(n_solid * 2ULL, 32768ULL, 524288ULL);
            while (cap < target && cap < 524288u) cap <<= 1u;
            m_barden_cap = cap;
            m_barden_mask = cap - 1u;
            if (!m_soa.de_dt.empty()) {
                m_bng_keys.assign(cap, SPH3DMath::kBardenEmptyKey);
                m_bnt_keys.assign(cap, SPH3DMath::kBardenEmptyKey);
                m_bng_data.assign(static_cast<size_t>(cap) * 8ULL, static_cast<RealType>(0.0));
                m_bnt_slots.assign(static_cast<size_t>(cap) * 6ULL, -1);
            }
        } else {
            m_dp_contact_base = static_cast<RealType>(0.001);
            m_dp_contact_max  = static_cast<RealType>(0.001);
            m_barden_cap = 0u;
            m_barden_mask = 0u;
            m_bng_keys.clear(); m_bnt_keys.clear();
            m_bng_data.clear(); m_bnt_slots.clear();
        }
    }

    // Optional hydrostatic / geostatic initial pressure & density equilibrium
    if (m_cfg.enable_hydrostatic_init && m_has_gravity) {
        const RealType g_mag = std::sqrt(m_gravity[0]*m_gravity[0] + m_gravity[1]*m_gravity[1] + m_gravity[2]*m_gravity[2]);
        const RealType z_surf = static_cast<RealType>(m_cfg.hydrostatic_surface_z);
        const RealType p_amb  = static_cast<RealType>(m_cfg.ambient_pressure);
        for (size_t i = 0; i < m_soa.count; ++i) {
            const RealType depth = std::max(static_cast<RealType>(0.0), z_surf - m_soa.z[i]);
            m_soa.p[i] = p_amb + m_soa.rho[i] * g_mag * depth;
        }
    }

    // Programmed burn initial detonation arrival times for immediate t=0 detonators
    for (auto& det : m_detonators) {
        if (det.time_delay <= 0.0f && !det.fired) {
            for (size_t i = 0; i < m_soa.count; ++i) {
                const int oid = m_soa.object_id[i];
                if (det.target_object_id >= 0 && oid != det.target_object_id) continue;
                const auto& mat = m_material_tables[oid];
                if (mat.material_model == MPMMaterialModel::JWLProgrammedBurn) {
                    const RealType dx = m_soa.x[i] - static_cast<RealType>(det.x);
                    const RealType dy = m_soa.y[i] - static_cast<RealType>(det.y);
                    const RealType dz = m_soa.z[i] - static_cast<RealType>(det.z);
                    const RealType dist = std::sqrt(dx*dx + dy*dy + dz*dz);
                    const RealType eff_d = std::max(static_cast<RealType>(0.0), dist - static_cast<RealType>(det.radius));
                    const RealType d_cj = static_cast<RealType>(mat.det_vel > 100.0f ? mat.det_vel : 6930.0f);
                    m_soa.t_arrival[i] = std::min(m_soa.t_arrival[i], eff_d / d_cj);
                } else {
                    // CREST / Lee-Tarver: energy-consistent fully-reacted trigger core (same as MPM)
                    const RealType trig_r = std::max(static_cast<RealType>(det.radius), static_cast<RealType>(2.5) * std::cbrt(m_soa.vol0[i]));
                    const RealType dx = m_soa.x[i] - static_cast<RealType>(det.x);
                    const RealType dy = m_soa.y[i] - static_cast<RealType>(det.y);
                    const RealType dz = m_soa.z[i] - static_cast<RealType>(det.z);
                    if (dx*dx + dy*dy + dz*dz <= trig_r * trig_r) {
                        SPH3DMath::igniteReactiveParticle3D<RealType>(mat, m_soa.lambda[i], m_soa.e[i], m_soa.s_shock[i]);
                    }
                }
            }
            det.fired = true;
        }
    }

    // Pre-allocate compact hash capacity (next_pow2(1.5 * cap): < 67% load even if every particle is isolated, < 2.5% in continuum)
    m_hash_size = 1024u;
    const size_t min_hash_slots = cap + (cap >> 1);
    while (m_hash_size < static_cast<uint32_t>(min_hash_slots) && m_hash_size < (1u << 28)) {
        m_hash_size <<= 1;
    }
    m_hash_mask = m_hash_size - 1u;

    if (!gpu_mode) {
        for (int lv = 0; lv < 3; ++lv) {
            m_cell_head[lv].assign(m_hash_size, -1);
        }
        m_particle_next.assign(cap, -1);
        m_cell_ix.assign(cap, 0);
        m_cell_iy.assign(cap, 0);
        m_cell_iz.assign(cap, 0);

        m_morton_keys.assign(cap, 0ULL);
        m_morton_keys_tmp.assign(cap, 0ULL);
        m_sort_perm.assign(cap, 0u);
        m_sort_perm_tmp.assign(cap, 0u);

        if (m_cfg.time_integrator != SPHTimeIntegrator::SymplecticLeapfrog) {
            m_rk_x0.assign(cap, static_cast<RealType>(0));
            m_rk_y0.assign(cap, static_cast<RealType>(0));
            m_rk_z0.assign(cap, static_cast<RealType>(0));
            m_rk_px0.assign(cap, static_cast<RealType>(0));
            m_rk_py0.assign(cap, static_cast<RealType>(0));
            m_rk_pz0.assign(cap, static_cast<RealType>(0));
            m_rk_m0.assign(cap, static_cast<RealType>(0));
            m_rk_vol0_stage.assign(cap, static_cast<RealType>(0));
            m_rk_Etot0.assign(cap, static_cast<RealType>(0));
        }

        sortParticlesMortonZOrder();
        buildSpatialHash3Level();
        computeRenormalizationAndGradients();
        refreshDiagnostics();
        m_initial_dt = SPHSolver3D<RealType>::computeStepSize(m_cfg.cfl);
    }

    m_sim_time = 0.0;
    m_step_count = 0;
    m_terminated = false;
    m_initialized = true;
}

// ============================================================================
// Morton Z-Order Radix Sort (Zero dynamic allocations, cache-coherent SoA)
// ============================================================================

template <typename RealType>
void SPHSolver3D<RealType>::sortParticlesMortonZOrder() {
    const size_t N = m_soa.count;
    if (N <= 1) return;

    const RealType inv_cell = static_cast<RealType>(1.0) / std::max(static_cast<RealType>(1.0e-9), static_cast<RealType>(2.0) * m_h_base);
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < N; ++i) {
        if (!(m_soa.flags[i] & SPHParticleFlags::Active)) {
            m_morton_keys[i] = 0xFFFFFFFFFFFFFFFFULL;
        } else {
            const int32_t ix = static_cast<int32_t>(std::floor(m_soa.x[i] * inv_cell));
            const int32_t iy = static_cast<int32_t>(std::floor(m_soa.y[i] * inv_cell));
            const int32_t iz = static_cast<int32_t>(std::floor(m_soa.z[i] * inv_cell));
            m_morton_keys[i] = SPH3DMath::mortonKey3D(ix, iy, iz);
        }
        m_sort_perm[i] = static_cast<uint32_t>(i);
    }

    // 8-pass 8-bit LSB radix sort on 64-bit Morton keys (O(N), zero heap allocation)
    uint64_t* keys_src = m_morton_keys.data();
    uint64_t* keys_dst = m_morton_keys_tmp.data();
    uint32_t* perm_src = m_sort_perm.data();
    uint32_t* perm_dst = m_sort_perm_tmp.data();

    for (int pass = 0; pass < 8; ++pass) {
        const int shift = pass * 8;
        size_t hist[256] = {0};
        for (size_t i = 0; i < N; ++i) {
            const uint8_t bucket = static_cast<uint8_t>((keys_src[i] >> shift) & 0xFFULL);
            hist[bucket]++;
        }
        // Skip pass if all keys reside in a single bucket!
        bool trivial = false;
        for (int b = 0; b < 256; ++b) {
            if (hist[b] == N) { trivial = true; break; }
        }
        if (trivial) continue;

        size_t offset[256];
        size_t sum = 0;
        for (int b = 0; b < 256; ++b) {
            offset[b] = sum;
            sum += hist[b];
        }
        for (size_t i = 0; i < N; ++i) {
            const uint8_t bucket = static_cast<uint8_t>((keys_src[i] >> shift) & 0xFFULL);
            const size_t dst = offset[bucket]++;
            keys_dst[dst] = keys_src[i];
            perm_dst[dst] = perm_src[i];
        }
        std::swap(keys_src, keys_dst);
        std::swap(perm_src, perm_dst);
    }

    // Permute SoA arrays via pre-allocated m_sort_scratch
    auto permute_vec = [N, perm_src](auto& vec, auto& scratch) {
        if (vec.empty()) return;
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < N; ++i) {
            scratch[i] = vec[perm_src[i]];
        }
        std::swap(vec, scratch);
    };

    permute_vec(m_soa.x, m_sort_scratch.x);
    permute_vec(m_soa.y, m_sort_scratch.y);
    permute_vec(m_soa.z, m_sort_scratch.z);
    permute_vec(m_soa.vx, m_sort_scratch.vx);
    permute_vec(m_soa.vy, m_sort_scratch.vy);
    permute_vec(m_soa.vz, m_sort_scratch.vz);
    permute_vec(m_soa.v0x, m_sort_scratch.v0x);
    permute_vec(m_soa.v0y, m_sort_scratch.v0y);
    permute_vec(m_soa.v0z, m_sort_scratch.v0z);
    permute_vec(m_soa.mass, m_sort_scratch.mass);
    permute_vec(m_soa.vol, m_sort_scratch.vol);
    permute_vec(m_soa.vol0, m_sort_scratch.vol0);
    permute_vec(m_soa.rho, m_sort_scratch.rho);
    permute_vec(m_soa.p, m_sort_scratch.p);
    permute_vec(m_soa.e, m_sort_scratch.e);
    permute_vec(m_soa.h, m_sort_scratch.h);
    permute_vec(m_soa.h0, m_sort_scratch.h0);
    permute_vec(m_soa.c_sound, m_sort_scratch.c_sound);
    permute_vec(m_soa.omega_h, m_sort_scratch.omega_h);
    permute_vec(m_soa.sxx, m_sort_scratch.sxx);
    permute_vec(m_soa.syy, m_sort_scratch.syy);
    permute_vec(m_soa.szz, m_sort_scratch.szz);
    permute_vec(m_soa.sxy, m_sort_scratch.sxy);
    permute_vec(m_soa.syz, m_sort_scratch.syz);
    permute_vec(m_soa.szx, m_sort_scratch.szx);
    permute_vec(m_soa.eps_p, m_sort_scratch.eps_p);
    permute_vec(m_soa.damage, m_sort_scratch.damage);
    permute_vec(m_soa.temperature, m_sort_scratch.temperature);
    permute_vec(m_soa.lambda, m_sort_scratch.lambda);
    permute_vec(m_soa.t_arrival, m_sort_scratch.t_arrival);
    permute_vec(m_soa.s_shock, m_sort_scratch.s_shock);
    permute_vec(m_soa.weibull_factor, m_sort_scratch.weibull_factor);
    permute_vec(m_soa.uid, m_sort_scratch.uid);
    permute_vec(m_soa.object_id, m_sort_scratch.object_id);
    permute_vec(m_soa.contact_group, m_sort_scratch.contact_group);
    permute_vec(m_soa.ale_mode, m_sort_scratch.ale_mode);
    permute_vec(m_soa.flags, m_sort_scratch.flags);

    if (!m_soa.F_def.empty()) {
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < N; ++i) {
            const size_t s = perm_src[i];
            for (int k = 0; k < 9; ++k) m_sort_scratch.F_def[i * 9 + k] = m_soa.F_def[s * 9 + k];
        }
        std::swap(m_soa.F_def, m_sort_scratch.F_def);
    }
    if (!m_soa.X0.empty()) {
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < N; ++i) {
            const size_t s = perm_src[i];
            for (int k = 0; k < 3; ++k) m_sort_scratch.X0[i * 3 + k] = m_soa.X0[s * 3 + k];
        }
        std::swap(m_soa.X0, m_sort_scratch.X0);
    }
}

// ============================================================================
// 3-Level Unbounded Compact Spatial Hash Build (Zero Heap Allocations)
// ============================================================================

template <typename RealType>
void SPHSolver3D<RealType>::buildSpatialHash3Level() {
    const size_t N = m_soa.count;
    RealType h_max0 = static_cast<RealType>(0.0);
    RealType h_max1 = static_cast<RealType>(0.0);
    RealType h_max2 = static_cast<RealType>(0.0);
    uint32_t cnt0 = 0u, cnt1 = 0u, cnt2 = 0u;

    #pragma omp parallel for reduction(max:h_max0, h_max1, h_max2) reduction(+:cnt0, cnt1, cnt2) schedule(static)
    for (size_t i = 0; i < N; ++i) {
        if (m_soa.flags[i] & SPHParticleFlags::Active) {
            const RealType hi = m_soa.h[i];
            const uint8_t lv = SPH3DMath::classifyHLevel(hi, m_h_base);
            m_soa.h_level[i] = lv;
            if (lv == 0u)      { if (hi > h_max0) h_max0 = hi; cnt0++; }
            else if (lv == 1u) { if (hi > h_max1) h_max1 = hi; cnt1++; }
            else               { if (hi > h_max2) h_max2 = hi; cnt2++; }
        } else {
            m_particle_next[i] = -1;
        }
    }
    m_level_h_max[0] = h_max0; m_level_h_max[1] = h_max1; m_level_h_max[2] = h_max2;
    m_level_count[0] = cnt0;   m_level_count[1] = cnt1;   m_level_count[2] = cnt2;
    m_h_max_cur = std::max(m_h_base, std::max(h_max0, std::max(h_max1, h_max2)));

    for (int lv = 0; lv < 3; ++lv) {
        if (m_level_count[lv] > 0u) {
            std::fill(m_cell_head[lv].begin(), m_cell_head[lv].end(), -1);
        }
    }

    // Compute cell coords in parallel, then link chains sequentially
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < N; ++i) {
        if (!(m_soa.flags[i] & SPHParticleFlags::Active)) continue;
        const uint8_t lv = m_soa.h_level[i];
        const RealType csize = SPH3DMath::levelCellSize(lv, m_h_base, m_h_max_cur);
        const RealType inv_c = static_cast<RealType>(1.0) / csize;
        m_cell_ix[i] = static_cast<int32_t>(std::floor(m_soa.x[i] * inv_c));
        m_cell_iy[i] = static_cast<int32_t>(std::floor(m_soa.y[i] * inv_c));
        m_cell_iz[i] = static_cast<int32_t>(std::floor(m_soa.z[i] * inv_c));
    }

    for (int32_t i = static_cast<int32_t>(N) - 1; i >= 0; --i) {
        if (!(m_soa.flags[i] & SPHParticleFlags::Active)) continue;
        const uint8_t lv = m_soa.h_level[i];
        const uint32_t slot = SPH3DMath::hashCell3D(m_cell_ix[i], m_cell_iy[i], m_cell_iz[i], m_hash_mask);
        m_particle_next[i] = m_cell_head[lv][slot];
        m_cell_head[lv][slot] = i;
    }
}

// ============================================================================
// Pass 1: Randles-Libersky B_i Renormalization, Grad-h Omega_i & MUSCL Gradients
// Includes zero-memory virtual mirror ghosts at Reflecting/Slip/Sticky domain faces!
// ============================================================================

template <typename RealType>
void SPHSolver3D<RealType>::computeRenormalizationAndGradients() {
    const size_t N = m_soa.count;
    const RealType ZERO = static_cast<RealType>(0.0);
    const RealType ONE  = static_cast<RealType>(1.0);
    const RealType TWO  = static_cast<RealType>(2.0);
    const bool do_renorm = (m_cfg.gradient_correction == SPHGradientCorrection::RandlesLibersky);

    const RealType wall_pos[6] = {
        static_cast<RealType>(getXMin()), static_cast<RealType>(getXMax()),
        static_cast<RealType>(getYMin()), static_cast<RealType>(getYMax()),
        static_cast<RealType>(getZMin()), static_cast<RealType>(getZMax())
    };

    #pragma omp parallel for schedule(dynamic, 256)
    for (size_t i = 0; i < N; ++i) {
        if (!(m_soa.flags[i] & SPHParticleFlags::Active)) continue;

        const RealType xi = m_soa.x[i], yi = m_soa.y[i], zi = m_soa.z[i];
        const RealType vxi = m_soa.vx[i], vyi = m_soa.vy[i], vzi = m_soa.vz[i];
        const RealType hi = m_soa.h[i];
        const RealType R_i = TWO * hi;
        const RealType pi = m_soa.p[i];
        const RealType rhoi = m_soa.rho[i];

        // Check if particle i is within 2*h_i of any reflecting/slip/sticky domain boundary
        int mx_min = 0, mx_max = 0, my_min = 0, my_max = 0, mz_min = 0, mz_max = 0;
        if (isReflectingWallBC(m_bcs[0]) && (xi - wall_pos[0]) < R_i && (xi >= wall_pos[0])) mx_min = -1;
        if (isReflectingWallBC(m_bcs[1]) && (wall_pos[1] - xi) < R_i && (xi <= wall_pos[1])) mx_max = +1;
        if (isReflectingWallBC(m_bcs[2]) && (yi - wall_pos[2]) < R_i && (yi >= wall_pos[2])) my_min = -1;
        if (isReflectingWallBC(m_bcs[3]) && (wall_pos[3] - yi) < R_i && (yi <= wall_pos[3])) my_max = +1;
        if (isReflectingWallBC(m_bcs[4]) && (zi - wall_pos[4]) < R_i && (zi >= wall_pos[4])) mz_min = -1;
        if (isReflectingWallBC(m_bcs[5]) && (wall_pos[5] - zi) < R_i && (zi <= wall_pos[5])) mz_max = +1;
        const bool near_wall = (mx_min != 0 || mx_max != 0 || my_min != 0 || my_max != 0 || mz_min != 0 || mz_max != 0);

        const bool i_intact = (m_soa.damage[i] < static_cast<RealType>(0.999));
        RealType M[6] = {ZERO, ZERO, ZERO, ZERO, ZERO, ZERO};
        RealType gp_raw[3] = {ZERO, ZERO, ZERO};
        RealType grho_raw[3] = {ZERO, ZERO, ZERO};
        RealType Lv_raw[9] = {ZERO};
        RealType dWdh_sum = ZERO;
        RealType nbr_cnt = ZERO;
        RealType gradC_x = ZERO, gradC_y = ZERO, gradC_z = ZERO;

        auto accumulate_neighbor = [&](RealType xj, RealType yj, RealType zj,
                                       RealType vxj, RealType vyj, RealType vzj,
                                       RealType Vj, RealType pj, RealType rhoj,
                                       bool same_continuum) {
            if (!same_continuum) return;
            const RealType dx = xj - xi;
            const RealType dy = yj - yi;
            const RealType dz = zj - zi;
            const RealType r2 = dx * dx + dy * dy + dz * dz;
            if (r2 >= R_i * R_i) return;
            const RealType r = std::sqrt(r2);

            RealType Wi, dWdri, inv_r_abs_dWi, dWdhi;
            SPH3DMath::evalKernel3D(r, hi, m_cfg.kernel_type, Wi, dWdri, inv_r_abs_dWi, dWdhi);
            dWdh_sum += Vj * dWdhi;

            if (r <= static_cast<RealType>(1.0e-14) || inv_r_abs_dWi <= ZERO) return;
            nbr_cnt += ONE;

            // grad_i W(r_ij, h_i) = inv_r_abs_dWi * (x_j - x_i)
            const RealType gWx = inv_r_abs_dWi * dx;
            const RealType gWy = inv_r_abs_dWi * dy;
            const RealType gWz = inv_r_abs_dWi * dz;

            const RealType VgWx = Vj * gWx;
            const RealType VgWy = Vj * gWy;
            const RealType VgWz = Vj * gWz;

            gradC_x += VgWx;
            gradC_y += VgWy;
            gradC_z += VgWz;

            M[0] += dx * VgWx;
            M[1] += dy * VgWy;
            M[2] += dz * VgWz;
            M[3] += dx * VgWy;
            M[4] += dy * VgWz;
            M[5] += dz * VgWx;

            const RealType dp = pj - pi;
            gp_raw[0] += dp * VgWx;
            gp_raw[1] += dp * VgWy;
            gp_raw[2] += dp * VgWz;

            const RealType drho = rhoj - rhoi;
            grho_raw[0] += drho * VgWx;
            grho_raw[1] += drho * VgWy;
            grho_raw[2] += drho * VgWz;

            const RealType dvx = vxj - vxi;
            const RealType dvy = vyj - vyi;
            const RealType dvz = vzj - vzi;
            Lv_raw[0] += dvx * VgWx; Lv_raw[1] += dvx * VgWy; Lv_raw[2] += dvx * VgWz;
            Lv_raw[3] += dvy * VgWx; Lv_raw[4] += dvy * VgWy; Lv_raw[5] += dvy * VgWz;
            Lv_raw[6] += dvz * VgWx; Lv_raw[7] += dvz * VgWy; Lv_raw[8] += dvz * VgWz;
        };

        // Self-contribution to dW/dh at r = 0
        {
            RealType W0, dW0, inv0, dWdh0;
            SPH3DMath::evalKernel3D(ZERO, hi, m_cfg.kernel_type, W0, dW0, inv0, dWdh0);
            dWdh_sum += m_soa.vol[i] * dWdh0;
        }

        const int32_t cgrp_i = m_soa.contact_group[i];

        // Query active h-levels in the compact spatial hash (exact support R_i = 2 * h_i)
        for (uint8_t lv = 0; lv < 3; ++lv) {
            if (m_level_count[lv] == 0u) continue;
            const RealType csize = SPH3DMath::levelCellSize(lv, m_h_base, m_h_max_cur);
            const RealType inv_c = ONE / csize;
            const RealType R_query = R_i;
            const int32_t c_min_x = static_cast<int32_t>(std::floor((xi - R_query) * inv_c));
            const int32_t c_max_x = static_cast<int32_t>(std::floor((xi + R_query) * inv_c));
            const int32_t c_min_y = static_cast<int32_t>(std::floor((yi - R_query) * inv_c));
            const int32_t c_max_y = static_cast<int32_t>(std::floor((yi + R_query) * inv_c));
            const int32_t c_min_z = static_cast<int32_t>(std::floor((zi - R_query) * inv_c));
            const int32_t c_max_z = static_cast<int32_t>(std::floor((zi + R_query) * inv_c));

            for (int32_t cz = c_min_z; cz <= c_max_z; ++cz) {
                for (int32_t cy = c_min_y; cy <= c_max_y; ++cy) {
                    for (int32_t cx = c_min_x; cx <= c_max_x; ++cx) {
                        const uint32_t slot = SPH3DMath::hashCell3D(cx, cy, cz, m_hash_mask);
                        for (int32_t j = m_cell_head[lv][slot]; j >= 0; j = m_particle_next[j]) {
                            if (m_cell_ix[j] != cx || m_cell_iy[j] != cy || m_cell_iz[j] != cz) continue;

                            const bool same_cont = (m_soa.contact_group[j] == cgrp_i) &&
                                                   (!i_intact || m_soa.damage[j] < static_cast<RealType>(0.999));
                            if (static_cast<size_t>(j) != i) {
                                accumulate_neighbor(
                                    m_soa.x[j], m_soa.y[j], m_soa.z[j],
                                    m_soa.vx[j], m_soa.vy[j], m_soa.vz[j],
                                    m_soa.vol[j], m_soa.p[j], m_soa.rho[j], same_cont
                                );
                            }

                            // On-the-fly virtual mirror ghost reflections (including mirror image of i itself!)
                            if (near_wall && same_cont) {
                                for (int mx = mx_min; mx <= mx_max; ++mx) {
                                    for (int my = my_min; my <= my_max; ++my) {
                                        for (int mz = mz_min; mz <= mz_max; ++mz) {
                                            if (mx == 0 && my == 0 && mz == 0) continue;
                                            RealType x_m = m_soa.x[j], y_m = m_soa.y[j], z_m = m_soa.z[j];
                                            RealType vx_m = m_soa.vx[j], vy_m = m_soa.vy[j], vz_m = m_soa.vz[j];

                                            if (mx != 0) {
                                                const int f = (mx < 0) ? 0 : 1;
                                                x_m = TWO * wall_pos[f] - x_m;
                                                vx_m = -vx_m;
                                                if (m_bcs[f] == MPMBoundaryCondition3D::Sticky) {
                                                    vy_m = -vy_m; vz_m = -vz_m;
                                                }
                                            }
                                            if (my != 0) {
                                                const int f = (my < 0) ? 2 : 3;
                                                y_m = TWO * wall_pos[f] - y_m;
                                                vy_m = -vy_m;
                                                if (m_bcs[f] == MPMBoundaryCondition3D::Sticky) {
                                                    vx_m = -vx_m; vz_m = -vz_m;
                                                }
                                            }
                                            if (mz != 0) {
                                                const int f = (mz < 0) ? 4 : 5;
                                                z_m = TWO * wall_pos[f] - z_m;
                                                vz_m = -vz_m;
                                                if (m_bcs[f] == MPMBoundaryCondition3D::Sticky) {
                                                    vx_m = -vx_m; vy_m = -vy_m;
                                                }
                                            }
                                            accumulate_neighbor(
                                                x_m, y_m, z_m, vx_m, vy_m, vz_m,
                                                m_soa.vol[j], m_soa.p[j], m_soa.rho[j], true
                                            );
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        m_soa.nbr_count[i] = nbr_cnt;
        m_soa.omega_h[i] = std::clamp(ONE + (hi / static_cast<RealType>(3.0)) * dWdh_sum,
                                      static_cast<RealType>(0.35), static_cast<RealType>(2.5));

        RealType B[6];
        SPH3DMath::invertSymmetric3x3Regularized(M, nbr_cnt, do_renorm, B);
        for (int k = 0; k < 6; ++k) m_soa.B_inv[i * 6 + k] = B[k];

        // Renormalized pressure & density gradients: grad_f = B * gp_raw
        SPH3DMath::mulSym3x3Vec(B, gp_raw[0], gp_raw[1], gp_raw[2],
                                m_soa.grad_p[i * 3 + 0], m_soa.grad_p[i * 3 + 1], m_soa.grad_p[i * 3 + 2]);
        SPH3DMath::mulSym3x3Vec(B, grho_raw[0], grho_raw[1], grho_raw[2],
                                m_soa.grad_rho[i * 3 + 0], m_soa.grad_rho[i * 3 + 1], m_soa.grad_rho[i * 3 + 2]);

        // Renormalized 3x3 velocity gradient L_vel[row * 3 + col] = (Lv_raw * B)[row, col]
        for (int r = 0; r < 3; ++r) {
            SPH3DMath::mulSym3x3Vec(B, Lv_raw[r * 3 + 0], Lv_raw[r * 3 + 1], Lv_raw[r * 3 + 2],
                                    m_soa.L_vel[i * 9 + r * 3 + 0],
                                    m_soa.L_vel[i * 9 + r * 3 + 1],
                                    m_soa.L_vel[i * 9 + r * 3 + 2]);
        }

        RealType sn_x = ZERO, sn_y = ZERO, sn_z = ZERO, sn_w = ZERO;
        if (i_intact) {
            const RealType g_mag = std::sqrt(gradC_x * gradC_x + gradC_y * gradC_y + gradC_z * gradC_z);
            const RealType g_norm = hi * g_mag;
            if (g_norm > static_cast<RealType>(0.02) && g_mag > static_cast<RealType>(1.0e-12)) {
                const RealType inv_g = -ONE / g_mag;
                sn_x = gradC_x * inv_g;
                sn_y = gradC_y * inv_g;
                sn_z = gradC_z * inv_g;
                sn_w = std::clamp((g_norm - static_cast<RealType>(0.02)) / static_cast<RealType>(0.10), ZERO, ONE);
            }
        }
        m_soa.surf_normal[i * 4 + 0] = sn_x;
        m_soa.surf_normal[i * 4 + 1] = sn_y;
        m_soa.surf_normal[i * 4 + 2] = sn_z;
        m_soa.surf_normal[i * 4 + 3] = sn_w;

        const int oid_i = m_soa.object_id[i];
        const MaterialTable3D& mat_i = m_material_tables[oid_i];
        const bool is_solid_i = (mat_i.material_model != MPMMaterialModel::IdealGas &&
                                 mat_i.material_model != MPMMaterialModel::TaitWater &&
                                 !(isEnergeticModel(mat_i.material_model) && m_soa.lambda[i] > static_cast<RealType>(0.5)));

        const SPHALEMode eff_ale = (m_soa.ale_mode[i] != static_cast<int8_t>(SPHALEMode::Inherit))
                                 ? static_cast<SPHALEMode>(m_soa.ale_mode[i]) : m_cfg.ale_mode;
        if (eff_ale == SPHALEMode::Eulerian) {
            m_soa.div_v0[i] = ZERO;
        } else {
            m_soa.div_v0[i] = is_solid_i
                ? (m_soa.L_vel[i * 9 + 0] + m_soa.L_vel[i * 9 + 4] + m_soa.L_vel[i * 9 + 8])
                : (Lv_raw[0] + Lv_raw[4] + Lv_raw[8]);
        }
    }
}

// ============================================================================
// Compute ALE Particle Transport Velocity v0 (Lagrangian, Eulerian, or ALE_SHIFT)
// ============================================================================

template <typename RealType>
void SPHSolver3D<RealType>::computeTransportVelocityALE([[maybe_unused]] RealType dt) {
    const size_t N = m_soa.count;
    const RealType ZERO = static_cast<RealType>(0.0);
    const RealType ONE  = static_cast<RealType>(1.0);
    const RealType TWO  = static_cast<RealType>(2.0);

    #pragma omp parallel for schedule(dynamic, 256)
    for (size_t i = 0; i < N; ++i) {
        if (!(m_soa.flags[i] & SPHParticleFlags::Active)) continue;
        if (m_soa.flags[i] & (SPHParticleFlags::IsFixed | SPHParticleFlags::IsRigid)) {
            const bool fixed = (m_soa.flags[i] & SPHParticleFlags::IsFixed) != 0;
            m_soa.v0x[i] = fixed ? ZERO : m_soa.vx[i];
            m_soa.v0y[i] = fixed ? ZERO : m_soa.vy[i];
            m_soa.v0z[i] = fixed ? ZERO : m_soa.vz[i];
            continue;
        }

        SPHALEMode eff_ale = (m_soa.ale_mode[i] != static_cast<int8_t>(SPHALEMode::Inherit))
                           ? static_cast<SPHALEMode>(m_soa.ale_mode[i]) : m_cfg.ale_mode;
        if (eff_ale == SPHALEMode::TotalLagrangianSolid && m_soa.damage[i] >= static_cast<RealType>(0.999)) {
            eff_ale = SPHALEMode::Lagrangian;
        }

        if (eff_ale == SPHALEMode::Eulerian) {
            m_soa.v0x[i] = ZERO;
            m_soa.v0y[i] = ZERO;
            m_soa.v0z[i] = ZERO;
            continue;
        }

        // Solid continuums carry Lagrangian tensor/plasticity/damage history: never apply fluid particle-shifting to solids!
        const int oid_i = m_soa.object_id[i];
        const MaterialTable3D& mat_i = m_material_tables[oid_i];
        const bool is_solid_i = (mat_i.material_model != MPMMaterialModel::IdealGas &&
                                 mat_i.material_model != MPMMaterialModel::TaitWater &&
                                 !(isEnergeticModel(mat_i.material_model) && m_soa.lambda[i] > static_cast<RealType>(0.5)));

        if (is_solid_i || eff_ale == SPHALEMode::Lagrangian || eff_ale == SPHALEMode::TotalLagrangianSolid || m_cfg.ale_shift_coeff <= 0.0f) {
            m_soa.v0x[i] = m_soa.vx[i];
            m_soa.v0y[i] = m_soa.vy[i];
            m_soa.v0z[i] = m_soa.vz[i];
            continue;
        }

        // ALE_SHIFT (fluids/gases/detonation products): Fickian/Oger concentration gradient regularization
        if (m_soa.nbr_count[i] < static_cast<RealType>(24.0)) {
            m_soa.v0x[i] = m_soa.vx[i];
            m_soa.v0y[i] = m_soa.vy[i];
            m_soa.v0z[i] = m_soa.vz[i];
            continue;
        }

        const RealType xi = m_soa.x[i], yi = m_soa.y[i], zi = m_soa.z[i];
        const RealType hi = m_soa.h[i];
        const RealType R_q = TWO * hi;
        const int32_t cgrp_i = m_soa.contact_group[i];
        RealType gradCx = ZERO, gradCy = ZERO, gradCz = ZERO;

        const RealType wall_pos[6] = {
            static_cast<RealType>(getXMin()), static_cast<RealType>(getXMax()),
            static_cast<RealType>(getYMin()), static_cast<RealType>(getYMax()),
            static_cast<RealType>(getZMin()), static_cast<RealType>(getZMax())
        };
        int mx_min = 0, mx_max = 0, my_min = 0, my_max = 0, mz_min = 0, mz_max = 0;
        if (isReflectingWallBC(m_bcs[0]) && (xi - wall_pos[0]) < R_q && (xi >= wall_pos[0])) mx_min = -1;
        if (isReflectingWallBC(m_bcs[1]) && (wall_pos[1] - xi) < R_q && (xi <= wall_pos[1])) mx_max = +1;
        if (isReflectingWallBC(m_bcs[2]) && (yi - wall_pos[2]) < R_q && (yi >= wall_pos[2])) my_min = -1;
        if (isReflectingWallBC(m_bcs[3]) && (wall_pos[3] - yi) < R_q && (yi <= wall_pos[3])) my_max = +1;
        if (isReflectingWallBC(m_bcs[4]) && (zi - wall_pos[4]) < R_q && (zi >= wall_pos[4])) mz_min = -1;
        if (isReflectingWallBC(m_bcs[5]) && (wall_pos[5] - zi) < R_q && (zi <= wall_pos[5])) mz_max = +1;
        const bool near_wall = (mx_min != 0 || mx_max != 0 || my_min != 0 || my_max != 0 || mz_min != 0 || mz_max != 0);

        auto accum_gradC = [&](RealType xj, RealType yj, RealType zj, RealType Vj) {
            const RealType dx = xj - xi;
            const RealType dy = yj - yi;
            const RealType dz = zj - zi;
            const RealType r2 = dx * dx + dy * dy + dz * dz;
            if (r2 >= R_q * R_q || r2 <= static_cast<RealType>(1.0e-24)) return;
            const RealType r = std::sqrt(r2);
            RealType Wi, dWdr, inv_r_abs_dW, dWdh;
            SPH3DMath::evalKernel3D(r, hi, m_cfg.kernel_type, Wi, dWdr, inv_r_abs_dW, dWdh);
            gradCx += Vj * inv_r_abs_dW * dx;
            gradCy += Vj * inv_r_abs_dW * dy;
            gradCz += Vj * inv_r_abs_dW * dz;
        };

        for (uint8_t lv = 0; lv < 3; ++lv) {
            if (m_level_count[lv] == 0u) continue;
            const RealType csize = SPH3DMath::levelCellSize(lv, m_h_base, m_h_max_cur);
            const RealType inv_c = ONE / csize;
            const int32_t x0 = static_cast<int32_t>(std::floor((xi - R_q) * inv_c));
            const int32_t x1 = static_cast<int32_t>(std::floor((xi + R_q) * inv_c));
            const int32_t y0 = static_cast<int32_t>(std::floor((yi - R_q) * inv_c));
            const int32_t y1 = static_cast<int32_t>(std::floor((yi + R_q) * inv_c));
            const int32_t z0 = static_cast<int32_t>(std::floor((zi - R_q) * inv_c));
            const int32_t z1 = static_cast<int32_t>(std::floor((zi + R_q) * inv_c));

            for (int32_t cz = z0; cz <= z1; ++cz) {
                for (int32_t cy = y0; cy <= y1; ++cy) {
                    for (int32_t cx = x0; cx <= x1; ++cx) {
                        const uint32_t slot = SPH3DMath::hashCell3D(cx, cy, cz, m_hash_mask);
                        for (int32_t j = m_cell_head[lv][slot]; j >= 0; j = m_particle_next[j]) {
                            if (m_cell_ix[j] != cx || m_cell_iy[j] != cy || m_cell_iz[j] != cz) continue;
                            if (m_soa.contact_group[j] != cgrp_i) continue;
                            const RealType Vj = m_soa.vol[j];
                            if (static_cast<size_t>(j) != i) {
                                accum_gradC(m_soa.x[j], m_soa.y[j], m_soa.z[j], Vj);
                            }
                            if (near_wall) {
                                for (int mx = mx_min; mx <= mx_max; ++mx) {
                                    for (int my = my_min; my <= my_max; ++my) {
                                        for (int mz = mz_min; mz <= mz_max; ++mz) {
                                            if (mx == 0 && my == 0 && mz == 0) continue;
                                            RealType xm = m_soa.x[j], ym = m_soa.y[j], zm = m_soa.z[j];
                                            if (mx != 0) xm = TWO * wall_pos[(mx < 0) ? 0 : 1] - xm;
                                            if (my != 0) ym = TWO * wall_pos[(my < 0) ? 2 : 3] - ym;
                                            if (mz != 0) zm = TWO * wall_pos[(mz < 0) ? 4 : 5] - zm;
                                            accum_gradC(xm, ym, zm, Vj);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        const RealType v_mag = std::sqrt(m_soa.vx[i]*m_soa.vx[i] + m_soa.vy[i]*m_soa.vy[i] + m_soa.vz[i]*m_soa.vz[i]);
        const RealType v_ref = std::max(v_mag, static_cast<RealType>(0.1) * m_soa.c_sound[i]);
        const RealType scale = static_cast<RealType>(m_cfg.ale_shift_coeff) * hi * v_ref;
        RealType dvx = -scale * gradCx;
        RealType dvy = -scale * gradCy;
        RealType dvz = -scale * gradCz;

        // Prevent ALE shifting from driving particles into reflecting walls
        if (near_wall) {
            const RealType wall_guard = static_cast<RealType>(0.6) * std::cbrt(m_soa.vol[i]);
            if (mx_min < 0 && (xi - wall_pos[0]) < wall_guard && dvx < ZERO) dvx = ZERO;
            if (mx_max > 0 && (wall_pos[1] - xi) < wall_guard && dvx > ZERO) dvx = ZERO;
            if (my_min < 0 && (yi - wall_pos[2]) < wall_guard && dvy < ZERO) dvy = ZERO;
            if (my_max > 0 && (wall_pos[3] - yi) < wall_guard && dvy > ZERO) dvy = ZERO;
            if (mz_min < 0 && (zi - wall_pos[4]) < wall_guard && dvz < ZERO) dvz = ZERO;
            if (mz_max > 0 && (wall_pos[5] - zi) < wall_guard && dvz > ZERO) dvz = ZERO;
        }

        const RealType dv_mag = std::sqrt(dvx*dvx + dvy*dvy + dvz*dvz);
        const RealType max_shift = static_cast<RealType>(0.20) * std::max(v_mag, static_cast<RealType>(0.05) * m_soa.c_sound[i]);
        if (dv_mag > max_shift && dv_mag > static_cast<RealType>(1.0e-12)) {
            const RealType clamp_s = max_shift / dv_mag;
            dvx *= clamp_s; dvy *= clamp_s; dvz *= clamp_s;
        }

        m_soa.v0x[i] = m_soa.vx[i] + dvx;
        m_soa.v0y[i] = m_soa.vy[i] + dvy;
        m_soa.v0z[i] = m_soa.vz[i] + dvz;
    }
}

// ============================================================================
// Pass 2: Gather-Only Pairwise Gamma-SPH ALE Riemann & Convective Fluxes
// ============================================================================

template <typename RealType>
void SPHSolver3D<RealType>::computePairwiseForcesAndRates([[maybe_unused]] RealType dt) {
    const size_t N = m_soa.count;
    const RealType ZERO = static_cast<RealType>(0.0);
    const RealType HALF = static_cast<RealType>(0.5);
    const RealType ONE  = static_cast<RealType>(1.0);
    const RealType TWO  = static_cast<RealType>(2.0);
    const bool use_muscl = (m_cfg.muscl_Order >= 1.5f);

    const RealType wall_pos[6] = {
        static_cast<RealType>(getXMin()), static_cast<RealType>(getXMax()),
        static_cast<RealType>(getYMin()), static_cast<RealType>(getYMax()),
        static_cast<RealType>(getZMin()), static_cast<RealType>(getZMax())
    };

    #pragma omp parallel for schedule(dynamic, 256)
    for (size_t i = 0; i < N; ++i) {
        m_soa.ax[i] = ZERO;
        m_soa.ay[i] = ZERO;
        m_soa.az[i] = ZERO;
        m_soa.dm_dt[i] = ZERO;
        m_soa.de_dt[i] = ZERO;

        if (!(m_soa.flags[i] & SPHParticleFlags::Active)) continue;

        const RealType xi = m_soa.x[i], yi = m_soa.y[i], zi = m_soa.z[i];
        const RealType vxi = m_soa.vx[i], vyi = m_soa.vy[i], vzi = m_soa.vz[i];
        const RealType v0xi = m_soa.v0x[i], v0yi = m_soa.v0y[i], v0zi = m_soa.v0z[i];
        const RealType Vi = m_soa.vol[i];
        const RealType hi = m_soa.h[i];
        const RealType R_i = TWO * hi;
        const RealType om_i = m_soa.omega_h[i];
        const int oid_i = m_soa.object_id[i];
        const int32_t cgrp_i = m_soa.contact_group[i];
        const MaterialTable3D& mat_i = m_material_tables[oid_i];
        const bool is_solid_i = (mat_i.material_model != MPMMaterialModel::IdealGas &&
                                 mat_i.material_model != MPMMaterialModel::TaitWater &&
                                 !(isEnergeticModel(mat_i.material_model) && m_soa.lambda[i] > static_cast<RealType>(0.95)));

        const SPHALEMode ale_i = (m_soa.ale_mode[i] != static_cast<int8_t>(SPHALEMode::Inherit))
                               ? static_cast<SPHALEMode>(m_soa.ale_mode[i]) : m_cfg.ale_mode;

        int mx_min = 0, mx_max = 0, my_min = 0, my_max = 0, mz_min = 0, mz_max = 0;
        if (isReflectingWallBC(m_bcs[0]) && (xi - wall_pos[0]) < R_i && (xi >= wall_pos[0])) mx_min = -1;
        if (isReflectingWallBC(m_bcs[1]) && (wall_pos[1] - xi) < R_i && (xi <= wall_pos[1])) mx_max = +1;
        if (isReflectingWallBC(m_bcs[2]) && (yi - wall_pos[2]) < R_i && (yi >= wall_pos[2])) my_min = -1;
        if (isReflectingWallBC(m_bcs[3]) && (wall_pos[3] - yi) < R_i && (yi <= wall_pos[3])) my_max = +1;
        if (isReflectingWallBC(m_bcs[4]) && (zi - wall_pos[4]) < R_i && (zi >= wall_pos[4])) mz_min = -1;
        if (isReflectingWallBC(m_bcs[5]) && (wall_pos[5] - zi) < R_i && (zi <= wall_pos[5])) mz_max = +1;
        const bool near_wall = (mx_min != 0 || mx_max != 0 || my_min != 0 || my_max != 0 || mz_min != 0 || mz_max != 0);

        RealType sum_dm = ZERO;
        RealType sum_dpx = ZERO, sum_dpy = ZERO, sum_dpz = ZERO;
        RealType sum_dEtot = ZERO;
        RealType sum_qfric = ZERO;
        RealType sum_dT_cond = ZERO;

        auto interact_pair = [&](size_t j_idx, bool is_ghost, bool ghost_sticky,
                                 RealType xj, RealType yj, RealType zj,
                                 RealType vxj, RealType vyj, RealType vzj,
                                 RealType v0xj, RealType v0yj, RealType v0zj,
                                 RealType sxxj, RealType syyj, RealType szzj,
                                 RealType sxyj, RealType syzj, RealType szxj) {
            const RealType dx = xj - xi;
            const RealType dy = yj - yi;
            const RealType dz = zj - zi;
            const RealType r2 = dx * dx + dy * dy + dz * dz;
            const RealType hj = m_soa.h[j_idx];
            const RealType R_max = TWO * std::max(hi, hj);
            if (r2 >= R_max * R_max || r2 <= static_cast<RealType>(1.0e-28)) return;
            const RealType r = std::sqrt(r2);

            RealType Wi, dWdri, inv_r_abs_dWi, dWdhi;
            RealType Wj, dWdrj, inv_r_abs_dWj, dWdhj;
            SPH3DMath::evalKernel3D(r, hi, m_cfg.kernel_type, Wi, dWdri, inv_r_abs_dWi, dWdhi);
            SPH3DMath::evalKernel3D(r, hj, m_cfg.kernel_type, Wj, dWdrj, inv_r_abs_dWj, dWdhj);

            const RealType Vj = m_soa.vol[j_idx];
            const RealType om_j = m_soa.omega_h[j_idx];

            const int oid_j = m_soa.object_id[j_idx];
            const bool same_grp = (m_soa.contact_group[j_idx] == cgrp_i);
            const MaterialTable3D& mat_j = m_material_tables[oid_j];
            const bool is_solid_j = (mat_j.material_model != MPMMaterialModel::IdealGas &&
                                     mat_j.material_model != MPMMaterialModel::TaitWater &&
                                     !(isEnergeticModel(mat_j.material_model) && m_soa.lambda[j_idx] > static_cast<RealType>(0.95)));

            // Unbonded solid-solid contact is resolved in the dedicated post-step
            // Jacobi Kinematic Impulse Contact pass (resolveKinematicSolidContact).
            if (!same_grp && is_solid_i && is_solid_j && !is_ghost) return;

            RealType g_coeff = (Vi * Vi * (inv_r_abs_dWi / om_i)) + (Vj * Vj * (inv_r_abs_dWj / om_j));
            if (g_coeff <= static_cast<RealType>(1.0e-30)) return;
            RealType Ax = g_coeff * dx;
            RealType Ay = g_coeff * dy;
            RealType Az = g_coeff * dz;

            // 2nd-Order MUSCL Linear Reconstruction with MinMod Slope Limiter to midpoint (x_i + x_j)/2
            RealType rhoL = m_soa.rho[i], rhoR = m_soa.rho[j_idx];
            RealType pL   = m_soa.p[i],   pR   = m_soa.p[j_idx];
            RealType uL   = vxi,          uR   = vxj;
            RealType vL   = vyi,          vR   = vyj;
            RealType wL   = vzi,          wR   = vzj;

            if (use_muscl && same_grp && !is_ghost && m_soa.damage[i] < static_cast<RealType>(0.5) && m_soa.damage[j_idx] < static_cast<RealType>(0.5)
                && m_soa.nbr_count[i] >= static_cast<RealType>(12.0) && m_soa.nbr_count[j_idx] >= static_cast<RealType>(12.0)) {
                const RealType dp_ij = pR - pL;
                const RealType dp_L = m_soa.grad_p[i * 3 + 0] * dx + m_soa.grad_p[i * 3 + 1] * dy + m_soa.grad_p[i * 3 + 2] * dz;
                const RealType dp_R = m_soa.grad_p[j_idx * 3 + 0] * dx + m_soa.grad_p[j_idx * 3 + 1] * dy + m_soa.grad_p[j_idx * 3 + 2] * dz;
                pL += HALF * SPH3DMath::minmodLimiter(dp_L, dp_ij);
                pR -= HALF * SPH3DMath::minmodLimiter(dp_R, dp_ij);

                const RealType drho_ij = rhoR - rhoL;
                const RealType drho_L = m_soa.grad_rho[i * 3 + 0] * dx + m_soa.grad_rho[i * 3 + 1] * dy + m_soa.grad_rho[i * 3 + 2] * dz;
                const RealType drho_R = m_soa.grad_rho[j_idx * 3 + 0] * dx + m_soa.grad_rho[j_idx * 3 + 1] * dy + m_soa.grad_rho[j_idx * 3 + 2] * dz;
                rhoL = std::max(static_cast<RealType>(1.0e-7), rhoL + HALF * SPH3DMath::minmodLimiter(drho_L, drho_ij));
                rhoR = std::max(static_cast<RealType>(1.0e-7), rhoR - HALF * SPH3DMath::minmodLimiter(drho_R, drho_ij));

                const RealType du_ij = uR - uL, dv_ij = vR - vL, dw_ij = wR - wL;
                const RealType du_L = m_soa.L_vel[i * 9 + 0] * dx + m_soa.L_vel[i * 9 + 1] * dy + m_soa.L_vel[i * 9 + 2] * dz;
                const RealType dv_L = m_soa.L_vel[i * 9 + 3] * dx + m_soa.L_vel[i * 9 + 4] * dy + m_soa.L_vel[i * 9 + 5] * dz;
                const RealType dw_L = m_soa.L_vel[i * 9 + 6] * dx + m_soa.L_vel[i * 9 + 7] * dy + m_soa.L_vel[i * 9 + 8] * dz;
                const RealType du_R = m_soa.L_vel[j_idx * 3 * 3 + 0] * dx + m_soa.L_vel[j_idx * 9 + 1] * dy + m_soa.L_vel[j_idx * 9 + 2] * dz;
                const RealType dv_R = m_soa.L_vel[j_idx * 9 + 3] * dx + m_soa.L_vel[j_idx * 9 + 4] * dy + m_soa.L_vel[j_idx * 9 + 5] * dz;
                const RealType dw_R = m_soa.L_vel[j_idx * 9 + 6] * dx + m_soa.L_vel[j_idx * 9 + 7] * dy + m_soa.L_vel[j_idx * 9 + 8] * dz;
                uL += HALF * SPH3DMath::minmodLimiter(du_L, du_ij);
                uR -= HALF * SPH3DMath::minmodLimiter(du_R, du_ij);
                vL += HALF * SPH3DMath::minmodLimiter(dv_L, dv_ij);
                vR -= HALF * SPH3DMath::minmodLimiter(dv_R, dv_ij);
                wL += HALF * SPH3DMath::minmodLimiter(dw_L, dw_ij);
                wR -= HALF * SPH3DMath::minmodLimiter(dw_R, dw_ij);
            }

            const SPHALEMode ale_j = (m_soa.ale_mode[j_idx] != static_cast<int8_t>(SPHALEMode::Inherit))
                                   ? static_cast<SPHALEMode>(m_soa.ale_mode[j_idx]) : m_cfg.ale_mode;
            const bool ale_active_i = (ale_i == SPHALEMode::Eulerian) || (!is_solid_i && ale_i == SPHALEMode::ALEShift);
            const bool ale_active_j = (ale_j == SPHALEMode::Eulerian) || (!is_solid_j && ale_j == SPHALEMode::ALEShift);
            const bool has_ale = (!is_ghost) && (ale_active_i || ale_active_j);

            RealType dm_ij, dpx_ij, dpy_ij, dpz_ij, dEtot_ij, qfric_ij;
            (void)ghost_sticky;
            SPH3DMath::computePairwiseGammaALEFlux3D<RealType>(
                m_cfg.flux_scheme,
                static_cast<RealType>(m_cfg.gamma_stab),
                static_cast<RealType>(m_cfg.av_alpha),
                static_cast<RealType>(m_cfg.av_beta),
                same_grp,
                static_cast<RealType>(m_cfg.contact_friction),
                static_cast<RealType>(m_cfg.contact_stiffness),
                Ax, Ay, Az,
                rhoL, uL, vL, wL, pL, m_soa.e[i], m_soa.c_sound[i],
                m_soa.sxx[i], m_soa.syy[i], m_soa.szz[i], m_soa.sxy[i], m_soa.syz[i], m_soa.szx[i],
                m_soa.damage[i], is_solid_i,
                rhoR, uR, vR, wR, pR, m_soa.e[j_idx], m_soa.c_sound[j_idx],
                sxxj, syyj, szzj, sxyj, syzj, szxj,
                m_soa.damage[j_idx], is_solid_j,
                HALF * (v0xi + v0xj), HALF * (v0yi + v0yj), HALF * (v0zi + v0zj),
                has_ale,
                dm_ij, dpx_ij, dpy_ij, dpz_ij, dEtot_ij, qfric_ij
            );

            sum_dm    += dm_ij;
            sum_dpx   += dpx_ij;
            sum_dpy   += dpy_ij;
            sum_dpz   += dpz_ij;
            sum_dEtot += dEtot_ij;
            sum_qfric += qfric_ij;

            // Optional Brookshaw SPH Laplacian Thermal Conduction
            if (m_cfg.enable_thermal_conduction && !is_ghost) {
                const RealType dT = m_soa.temperature[j_idx] - m_soa.temperature[i];
                // Brookshaw Laplacian: 2 * alpha_th * Σ V_j * (T_j - T_i) * inv_r_abs_dW
                sum_dT_cond += TWO * static_cast<RealType>(m_cfg.thermal_diffusivity) * Vj
                             * HALF * (inv_r_abs_dWi + inv_r_abs_dWj) * dT;
            }
        };

        for (uint8_t lv = 0; lv < 3; ++lv) {
            if (m_level_count[lv] == 0u) continue;
            const RealType csize = SPH3DMath::levelCellSize(lv, m_h_base, m_h_max_cur);
            const RealType inv_c = ONE / csize;
            const RealType R_query = TWO * std::max(hi, m_level_h_max[lv]);
            const int32_t c_min_x = static_cast<int32_t>(std::floor((xi - R_query) * inv_c));
            const int32_t c_max_x = static_cast<int32_t>(std::floor((xi + R_query) * inv_c));
            const int32_t c_min_y = static_cast<int32_t>(std::floor((yi - R_query) * inv_c));
            const int32_t c_max_y = static_cast<int32_t>(std::floor((yi + R_query) * inv_c));
            const int32_t c_min_z = static_cast<int32_t>(std::floor((zi - R_query) * inv_c));
            const int32_t c_max_z = static_cast<int32_t>(std::floor((zi + R_query) * inv_c));

            for (int32_t cz = c_min_z; cz <= c_max_z; ++cz) {
                for (int32_t cy = c_min_y; cy <= c_max_y; ++cy) {
                    for (int32_t cx = c_min_x; cx <= c_max_x; ++cx) {
                        const uint32_t slot = SPH3DMath::hashCell3D(cx, cy, cz, m_hash_mask);
                        for (int32_t j = m_cell_head[lv][slot]; j >= 0; j = m_particle_next[j]) {
                            if (m_cell_ix[j] != cx || m_cell_iy[j] != cy || m_cell_iz[j] != cz) continue;
                            const size_t ju = static_cast<size_t>(j);
                            if (ju != i) {
                                interact_pair(
                                    ju, false, false,
                                    m_soa.x[ju], m_soa.y[ju], m_soa.z[ju],
                                    m_soa.vx[ju], m_soa.vy[ju], m_soa.vz[ju],
                                    m_soa.v0x[ju], m_soa.v0y[ju], m_soa.v0z[ju],
                                    m_soa.sxx[ju], m_soa.syy[ju], m_soa.szz[ju],
                                    m_soa.sxy[ju], m_soa.syz[ju], m_soa.szx[ju]
                                );
                            }

                            if (near_wall) {
                                for (int mx = mx_min; mx <= mx_max; ++mx) {
                                    for (int my = my_min; my <= my_max; ++my) {
                                        for (int mz = mz_min; mz <= mz_max; ++mz) {
                                            if (mx == 0 && my == 0 && mz == 0) continue;
                                            RealType x_m = m_soa.x[ju], y_m = m_soa.y[ju], z_m = m_soa.z[ju];
                                            RealType vx_m = m_soa.vx[ju], vy_m = m_soa.vy[ju], vz_m = m_soa.vz[ju];
                                            RealType v0x_m = m_soa.v0x[ju], v0y_m = m_soa.v0y[ju], v0z_m = m_soa.v0z[ju];
                                            RealType sxy_m = m_soa.sxy[ju], syz_m = m_soa.syz[ju], szx_m = m_soa.szx[ju];
                                            bool any_sticky = false;

                                            if (mx != 0) {
                                                const int f = (mx < 0) ? 0 : 1;
                                                const bool sticky = (m_bcs[f] == MPMBoundaryCondition3D::Sticky);
                                                any_sticky = any_sticky || sticky;
                                                x_m = TWO * wall_pos[f] - x_m;
                                                vx_m = -vx_m; v0x_m = -v0x_m;
                                                if (sticky) { vy_m = -vy_m; vz_m = -vz_m; v0y_m = -v0y_m; v0z_m = -v0z_m; }
                                                reflectDeviatoricAxis(0, sticky, sxy_m, syz_m, szx_m);
                                            }
                                            if (my != 0) {
                                                const int f = (my < 0) ? 2 : 3;
                                                const bool sticky = (m_bcs[f] == MPMBoundaryCondition3D::Sticky);
                                                any_sticky = any_sticky || sticky;
                                                y_m = TWO * wall_pos[f] - y_m;
                                                vy_m = -vy_m; v0y_m = -v0y_m;
                                                if (sticky) { vx_m = -vx_m; vz_m = -vz_m; v0x_m = -v0x_m; v0z_m = -v0z_m; }
                                                reflectDeviatoricAxis(1, sticky, sxy_m, syz_m, szx_m);
                                            }
                                            if (mz != 0) {
                                                const int f = (mz < 0) ? 4 : 5;
                                                const bool sticky = (m_bcs[f] == MPMBoundaryCondition3D::Sticky);
                                                any_sticky = any_sticky || sticky;
                                                z_m = TWO * wall_pos[f] - z_m;
                                                vz_m = -vz_m; v0z_m = -v0z_m;
                                                if (sticky) { vx_m = -vx_m; vy_m = -vy_m; v0x_m = -v0x_m; v0y_m = -v0y_m; }
                                                reflectDeviatoricAxis(2, sticky, sxy_m, syz_m, szx_m);
                                            }
                                            interact_pair(
                                                ju, true, any_sticky,
                                                x_m, y_m, z_m, vx_m, vy_m, vz_m, v0x_m, v0y_m, v0z_m,
                                                m_soa.sxx[ju], m_soa.syy[ju], m_soa.szz[ju], sxy_m, syz_m, szx_m
                                            );
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // External gravity body force on momentum & total energy
        if (m_has_gravity) {
            const RealType mi = m_soa.mass[i];
            sum_dpx += mi * m_gravity[0];
            sum_dpy += mi * m_gravity[1];
            sum_dpz += mi * m_gravity[2];
            sum_dEtot += mi * (m_gravity[0] * vxi + m_gravity[1] * vyi + m_gravity[2] * vzi);
        }

        if (m_cfg.enable_frictional_heating && sum_qfric > ZERO) {
            sum_dEtot += sum_qfric;
        }
        if (m_cfg.enable_thermal_conduction && mat_i.Cp > 1.0f) {
            sum_dEtot += m_soa.mass[i] * static_cast<RealType>(mat_i.Cp) * sum_dT_cond;
        }

        // Store conservative rates: ax/ay/az store d(m*v)/dt, dm_dt stores dm/dt, de_dt stores d(E_tot)/dt
        m_soa.dm_dt[i] = sum_dm;
        m_soa.ax[i]    = sum_dpx;
        m_soa.ay[i]    = sum_dpy;
        m_soa.az[i]    = sum_dpz;
        m_soa.de_dt[i] = sum_dEtot;
    }
}

// ============================================================================
// Domain Boundary Conditions (Lysmer Dashpot, Transmitting, Terminate, Rigid Boxes)
// ============================================================================

template <typename RealType>
void SPHSolver3D<RealType>::applyBoundaryTractionsAndObstacles(RealType dt) {
    const size_t N = m_soa.count;
    const RealType ZERO = static_cast<RealType>(0.0);
    const RealType xmin = static_cast<RealType>(getXMin());
    const RealType xmax = static_cast<RealType>(getXMax());
    const RealType ymin = static_cast<RealType>(getYMin());
    const RealType ymax = static_cast<RealType>(getYMax());
    const RealType zmin = static_cast<RealType>(getZMin());
    const RealType zmax = static_cast<RealType>(getZMax());

    const RealType zp_lys = static_cast<RealType>(m_lysmer.rho * m_lysmer.c_p * m_lysmer.normal_relaxation);
    const RealType zs_lys = static_cast<RealType>(m_lysmer.rho * m_lysmer.c_s * m_lysmer.shear_relaxation);

    bool trigger_term = false;

    #pragma omp parallel for reduction(||:trigger_term) schedule(static)
    for (size_t i = 0; i < N; ++i) {
        if (!(m_soa.flags[i] & SPHParticleFlags::Active)) continue;
        if (m_soa.flags[i] & (SPHParticleFlags::IsFixed | SPHParticleFlags::IsRigid)) continue;

        RealType& xi = m_soa.x[i];
        RealType& yi = m_soa.y[i];
        RealType& zi = m_soa.z[i];
        RealType& vxi = m_soa.vx[i];
        RealType& vyi = m_soa.vy[i];
        RealType& vzi = m_soa.vz[i];
        const RealType dp_i = std::cbrt(m_soa.vol[i]);
        const RealType dp_area = dp_i * dp_i;
        const RealType inv_m = static_cast<RealType>(1.0) / std::max(static_cast<RealType>(1.0e-18), m_soa.mass[i]);

        auto check_face = [&](int f, RealType& coord, RealType wall, RealType sign_out, RealType& vn, RealType& vt1, RealType& vt2) {
            const auto bc = m_bcs[f];
            const RealType dist_out = (coord - wall) * sign_out; // > 0 means crossed outside domain
            if (bc == MPMBoundaryCondition3D::LysmerDashpot && dist_out > -m_soa.h[i]) {
                // Viscous absorbing traction t = -rho * c_p * v_n * n - rho * c_s * v_t
                const RealType damp_n = std::exp(-zp_lys * dp_area * inv_m * dt);
                const RealType damp_s = std::exp(-zs_lys * dp_area * inv_m * dt);
                vn *= damp_n;
                vt1 *= damp_s;
                vt2 *= damp_s;
            } else if (dist_out > ZERO) {
                if (bc == MPMBoundaryCondition3D::Transmitting) {
                    m_soa.flags[i] &= static_cast<uint8_t>(~SPHParticleFlags::Active);
                } else if (bc == MPMBoundaryCondition3D::Terminate) {
                    trigger_term = true;
                } else if (isReflectingWallBC(bc)) {
                    coord = wall - sign_out * static_cast<RealType>(0.25) * dp_i;
                    if (vn * sign_out > ZERO) vn = ZERO;
                    if (bc == MPMBoundaryCondition3D::Sticky) { vt1 = ZERO; vt2 = ZERO; }
                }
            }
        };

        check_face(0, xi, xmin, static_cast<RealType>(-1.0), vxi, vyi, vzi);
        check_face(1, xi, xmax, static_cast<RealType>(+1.0), vxi, vyi, vzi);
        check_face(2, yi, ymin, static_cast<RealType>(-1.0), vyi, vxi, vzi);
        check_face(3, yi, ymax, static_cast<RealType>(+1.0), vyi, vxi, vzi);
        check_face(4, zi, zmin, static_cast<RealType>(-1.0), vzi, vxi, vyi);
        check_face(5, zi, zmax, static_cast<RealType>(+1.0), vzi, vxi, vyi);

        // Rigid AABB obstacles penalty/projection
        for (const auto& box : m_rigid_boxes) {
            const RealType bx0 = static_cast<RealType>(box.xmin), bx1 = static_cast<RealType>(box.xmax);
            const RealType by0 = static_cast<RealType>(box.ymin), by1 = static_cast<RealType>(box.ymax);
            const RealType bz0 = static_cast<RealType>(box.zmin), bz1 = static_cast<RealType>(box.zmax);
            if (xi > bx0 && xi < bx1 && yi > by0 && yi < by1 && zi > bz0 && zi < bz1) {
                const RealType dx0 = xi - bx0, dx1 = bx1 - xi;
                const RealType dy0 = yi - by0, dy1 = by1 - yi;
                const RealType dz0 = zi - bz0, dz1 = bz1 - zi;
                const RealType dmin = std::min({dx0, dx1, dy0, dy1, dz0, dz1});
                if (dmin == dx0) { xi = bx0; if (vxi > ZERO) vxi = ZERO; }
                else if (dmin == dx1) { xi = bx1; if (vxi < ZERO) vxi = ZERO; }
                else if (dmin == dy0) { yi = by0; if (vyi > ZERO) vyi = ZERO; }
                else if (dmin == dy1) { yi = by1; if (vyi < ZERO) vyi = ZERO; }
                else if (dmin == dz0) { zi = bz0; if (vzi > ZERO) vzi = ZERO; }
                else { zi = bz1; if (vzi < ZERO) vzi = ZERO; }
            }
        }
    }

    if (trigger_term) m_terminated = true;
}

// ============================================================================
// Delayed & Velocity-Tracked Detonators + Large-Scale Gas Particle Splitting
// ============================================================================

template <typename RealType>
void SPHSolver3D<RealType>::updateDetonators(RealType dt) {
    for (auto& det : m_detonators) {
        if (det.fired) continue;
        if (det.track_mpm_velocity && m_sim_time < static_cast<double>(det.time_delay)) {
            SPHGaugeSample3D s = sampleGauge3D(det.x, det.y, det.z);
            if (s.valid) {
                det.x += static_cast<float>(s.vx * dt);
                det.y += static_cast<float>(s.vy * dt);
                det.z += static_cast<float>(s.vz * dt);
            }
        }
        if (m_sim_time >= static_cast<double>(det.time_delay)) {
            for (size_t i = 0; i < m_soa.count; ++i) {
                if (!(m_soa.flags[i] & SPHParticleFlags::Active)) continue;
                const int oid = m_soa.object_id[i];
                if (det.target_object_id >= 0 && oid != det.target_object_id) continue;
                const auto& mat = m_material_tables[oid];
                if (!isEnergeticModel(mat.material_model)) continue;
                const RealType dx = m_soa.x[i] - static_cast<RealType>(det.x);
                const RealType dy = m_soa.y[i] - static_cast<RealType>(det.y);
                const RealType dz = m_soa.z[i] - static_cast<RealType>(det.z);
                const RealType dist = std::sqrt(dx*dx + dy*dy + dz*dz);
                if (mat.material_model == MPMMaterialModel::JWLProgrammedBurn) {
                    const RealType eff_d = std::max(static_cast<RealType>(0.0), dist - static_cast<RealType>(det.radius));
                    const RealType d_cj = static_cast<RealType>(mat.det_vel > 100.0f ? mat.det_vel : 6930.0f);
                    m_soa.t_arrival[i] = std::min(m_soa.t_arrival[i], static_cast<RealType>(m_sim_time) + eff_d / d_cj);
                } else {
                    // CREST / Lee-Tarver: energy-consistent fully-reacted trigger core (same as MPM). The shock then
                    // propagates through the genuine entropy / pressure-driven kinetics, not a prescribed front.
                    const RealType trig_r = std::max(static_cast<RealType>(det.radius), static_cast<RealType>(2.5) * std::cbrt(m_soa.vol0[i]));
                    if (dist <= trig_r) {
                        SPH3DMath::igniteReactiveParticle3D<RealType>(mat, m_soa.lambda[i], m_soa.e[i], m_soa.s_shock[i]);
                    }
                }
            }
            det.fired = true;
        }
    }
}

template <typename RealType>
void SPHSolver3D<RealType>::resolveKinematicSolidContact(RealType dt) {
    const size_t N = m_soa.count;
    if (N == 0 || !m_has_multi_solid_groups || m_barden_cap == 0u) return;

    const RealType ZERO = static_cast<RealType>(0.0);
    const RealType HALF = static_cast<RealType>(0.5);
    const RealType ONE  = static_cast<RealType>(1.0);
    const RealType TWO  = static_cast<RealType>(2.0);
    const RealType stiff_fac = std::clamp(static_cast<RealType>(m_cfg.contact_stiffness), static_cast<RealType>(0.1), ONE);
    const RealType mu_f = static_cast<RealType>(m_cfg.contact_friction);
    const RealType dp_base = m_dp_contact_base;
    const RealType ox0 = static_cast<RealType>(m_xmin);
    const RealType oy0 = static_cast<RealType>(m_ymin);
    const RealType oz0 = static_cast<RealType>(m_zmin);

    auto is_solid_p = [&](size_t idx) -> bool {
        const int oid = m_soa.object_id[idx];
        const MaterialTable3D& mat = m_material_tables[oid];
        return (mat.material_model != MPMMaterialModel::IdealGas &&
                mat.material_model != MPMMaterialModel::TaitWater &&
                !(isEnergeticModel(mat.material_model) && m_soa.lambda[idx] > static_cast<RealType>(0.95)));
    };

    // Pass 1: Tag active interface particles (+(lv_c + 1)) AND un-truncated 2.60*dp continuum geometry support
    // (-(lv_c + 1)) so P2G volume gradients G_k = sum V_p grad(N) represent true non-hollow, un-truncated solids.
    size_t iface_count = 0;
    #pragma omp parallel for schedule(static) reduction(+:iface_count)
    for (size_t i = 0; i < N; ++i) {
        const uint8_t fl_i = m_soa.flags[i];
        if (!(fl_i & SPHParticleFlags::Active) || !is_solid_p(i)) {
            m_soa.dm_dt[i] = ZERO;
            continue;
        }
        const int cgrp_i = m_soa.contact_group[i];
        const RealType xi = m_soa.x[i], yi = m_soa.y[i], zi = m_soa.z[i];
        const RealType dpi = std::cbrt(std::max(static_cast<RealType>(1.0e-24), m_soa.vol0[i]));
        const RealType nbr_i = m_soa.nbr_count[i];
        const bool i_failed = ((fl_i & SPHParticleFlags::Failed) != 0u);
        const bool i_plast_debris = i_failed || (m_soa.eps_p[i] > static_cast<RealType>(0.15));
        const uint32_t coord_cap = i_plast_debris ? 4u : 3u;
        const bool i_under_sing = (i_plast_debris && nbr_i < static_cast<RealType>(6.0)) || (nbr_i < static_cast<RealType>(4.0));
        const RealType R_coord = static_cast<RealType>(1.45) * dpi;
        const RealType R_coord2 = R_coord * R_coord;
        uint32_t same_close_cnt = 0u;
        RealType dp_local = dpi;
        bool has_contact = false;
        bool has_geom = false;

        for (uint8_t lv = 0; lv < 3; ++lv) {
            if (m_level_count[lv] == 0u) continue;
            const RealType csize = SPH3DMath::levelCellSize(lv, m_h_base, m_h_max_cur);
            const RealType inv_c = ONE / csize;
            const RealType R_query = static_cast<RealType>(3.00) * std::max(dpi, m_dp_contact_max);
            const int32_t c_min_x = static_cast<int32_t>(std::floor((xi - R_query) * inv_c));
            const int32_t c_max_x = static_cast<int32_t>(std::floor((xi + R_query) * inv_c));
            const int32_t c_min_y = static_cast<int32_t>(std::floor((yi - R_query) * inv_c));
            const int32_t c_max_y = static_cast<int32_t>(std::floor((yi + R_query) * inv_c));
            const int32_t c_min_z = static_cast<int32_t>(std::floor((zi - R_query) * inv_c));
            const int32_t c_max_z = static_cast<int32_t>(std::floor((zi + R_query) * inv_c));

            for (int32_t cz = c_min_z; cz <= c_max_z; ++cz) {
                for (int32_t cy = c_min_y; cy <= c_max_y; ++cy) {
                    for (int32_t cx = c_min_x; cx <= c_max_x; ++cx) {
                        const uint32_t slot = SPH3DMath::hashCell3D(cx, cy, cz, m_hash_mask);
                        for (int32_t j = m_cell_head[lv][slot]; j >= 0; j = m_particle_next[j]) {
                            if (m_cell_ix[j] != cx || m_cell_iy[j] != cy || m_cell_iz[j] != cz) continue;
                            const size_t ju = static_cast<size_t>(j);
                            if (ju == i) continue;
                            if (m_soa.contact_group[ju] == cgrp_i) {
                                if (same_close_cnt < coord_cap) {
                                    const uint8_t fl_j_same = m_soa.flags[ju];
                                    if ((fl_j_same & SPHParticleFlags::Active) && is_solid_p(ju)) {
                                        const RealType dxs = m_soa.x[ju] - xi, dys = m_soa.y[ju] - yi, dzs = m_soa.z[ju] - zi;
                                        const RealType r2s = dxs * dxs + dys * dys + dzs * dzs;
                                        if (r2s < R_coord2 && r2s > static_cast<RealType>(1.0e-28)) {
                                            same_close_cnt++;
                                        }
                                    }
                                }
                                continue;
                            }
                            const uint8_t fl_j = m_soa.flags[ju];
                            if (!(fl_j & SPHParticleFlags::Active) || !is_solid_p(ju)) continue;

                            const RealType dx = m_soa.x[ju] - xi, dy = m_soa.y[ju] - yi, dz = m_soa.z[ju] - zi;
                            const RealType r2 = dx * dx + dy * dy + dz * dz;
                            const RealType dpj = std::cbrt(std::max(static_cast<RealType>(1.0e-24), m_soa.vol0[ju]));
                            const RealType dp_pair = std::max(dpi, dpj);
                            const RealType R_geom = static_cast<RealType>(2.60) * dp_pair;
                            if (r2 < R_geom * R_geom && r2 > static_cast<RealType>(1.0e-28)) {
                                has_geom = true;
                                if (dpj > dp_local) dp_local = dpj;
                                const RealType nbr_j = m_soa.nbr_count[ju];
                                const bool j_failed = ((fl_j & SPHParticleFlags::Failed) != 0u);
                                const bool j_plast_debris = j_failed || (m_soa.eps_p[ju] > static_cast<RealType>(0.15));
                                const bool j_under_sing = (j_plast_debris && nbr_j < static_cast<RealType>(6.0))
                                                       || (nbr_j < static_cast<RealType>(4.0));
                                const bool pair_undercoord = (i_under_sing || j_under_sing);
                                const bool pair_any_debris = (i_plast_debris || j_plast_debris);
                                const RealType R_touch = (pair_undercoord ? static_cast<RealType>(1.42) : static_cast<RealType>(1.28)) * dp_pair;
                                if (r2 < R_touch * R_touch) {
                                    const RealType dvx = m_soa.vx[i] - m_soa.vx[ju];
                                    const RealType dvy = m_soa.vy[i] - m_soa.vy[ju];
                                    const RealType dvz = m_soa.vz[i] - m_soa.vz[ju];
                                    const RealType vr_r = dvx * dx + dvy * dy + dvz * dz;
                                    if (vr_r > ZERO) {
                                        const RealType close_fac = pair_undercoord
                                            ? static_cast<RealType>(1.25)
                                            : (pair_any_debris ? static_cast<RealType>(1.18) : static_cast<RealType>(0.96));
                                        const RealType R_close = close_fac * dp_pair;
                                        const RealType dv2 = dvx * dvx + dvy * dvy + dvz * dvz;
                                        const RealType cone_c2 = pair_undercoord ? static_cast<RealType>(1.0e-4) : static_cast<RealType>(0.04);
                                        if (r2 < R_close * R_close || (vr_r * vr_r > cone_c2 * dv2 * r2)) {
                                            has_contact = true;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        const uint32_t deficit = (same_close_cnt < coord_cap) ? (coord_cap - same_close_cnt) : 0u;
        if (has_contact) {
            const uint32_t lv_c = SPH3DMath::bardenLevelForSpacing(dp_local, dp_base);
            const uint32_t code = (lv_c + 1u) + (deficit << 3u);
            m_soa.dm_dt[i] = static_cast<RealType>(code);
            iface_count++;
        } else if (has_geom) {
            const uint32_t lv_c = SPH3DMath::bardenLevelForSpacing(dp_local, dp_base);
            const uint32_t code = (lv_c + 1u) + (deficit << 3u);
            m_soa.dm_dt[i] = -static_cast<RealType>(code);
        } else {
            m_soa.dm_dt[i] = ZERO;
        }
    }

    if (iface_count == 0) return;

    auto findOrInsert = [](std::vector<uint64_t>& keys, uint32_t mask, uint64_t key, bool& is_new) -> int32_t {
        is_new = false;
        uint32_t slot = SPH3DMath::bardenHashSlot(key, mask);
        for (uint32_t p = 0; p < 64u; ++p) {
            const uint64_t cur = keys[slot];
            if (cur == key) return static_cast<int32_t>(slot);
            if (cur == SPH3DMath::kBardenEmptyKey) {
                keys[slot] = key;
                is_new = true;
                return static_cast<int32_t>(slot);
            }
            slot = (slot + 1u) & mask;
        }
        return -1;
    };

    auto lookupSlot = [](const std::vector<uint64_t>& keys, uint32_t mask, uint64_t key) -> int32_t {
        uint32_t slot = SPH3DMath::bardenHashSlot(key, mask);
        for (uint32_t p = 0; p < 64u; ++p) {
            const uint64_t cur = keys[slot];
            if (cur == key) return static_cast<int32_t>(slot);
            if (cur == SPH3DMath::kBardenEmptyKey) return -1;
            slot = (slot + 1u) & mask;
        }
        return -1;
    };

    const RealType Q_075  = static_cast<RealType>(0.75);
    const RealType DX_FAC = ONE;

    // 2 non-expansive P2G -> Nodal Solve -> G2P sub-iterations over tagged continuum band particles
    for (int b_iter = 0; b_iter < 2; ++b_iter) {

    // Clear sparse contact hash tables
    std::fill(m_bng_keys.begin(), m_bng_keys.end(), SPH3DMath::kBardenEmptyKey);
    std::fill(m_bnt_keys.begin(), m_bnt_keys.end(), SPH3DMath::kBardenEmptyKey);
    std::fill(m_bng_data.begin(), m_bng_data.end(), ZERO);
    std::fill(m_bnt_slots.begin(), m_bnt_slots.end(), -1);

    // Pass 2: RPIC Spin-Exact P2G Scatter (active tag > 0 scatters mass & RPIC rotational momentum d[0..3];
    // full 2.60*dp continuum band |tag| > 0 scatters volume gradient & volume occupancy d[4..7])
    for (size_t i = 0; i < N; ++i) {
        const RealType tag = m_soa.dm_dt[i];
        const RealType abs_tag = std::abs(tag);
        if (abs_tag < HALF) continue;
        const bool is_active_p = (tag > ZERO);
        const uint32_t raw_code = static_cast<uint32_t>(static_cast<int>(abs_tag + static_cast<RealType>(0.1)));
        const uint32_t lv_c = (raw_code - 1u) & 7u;
        const uint32_t deficit = (raw_code - 1u) >> 3u;
        const RealType dx_g = (DX_FAC * dp_base) * static_cast<RealType>(1u << lv_c);
        const RealType inv_dx = ONE / dx_g;
        const RealType inv_Vcell = inv_dx * inv_dx * inv_dx;

        const RealType fx = (m_soa.x[i] - ox0) * inv_dx;
        const RealType fy = (m_soa.y[i] - oy0) * inv_dx;
        const RealType fz = (m_soa.z[i] - oz0) * inv_dx;
        const int32_t ixc = static_cast<int32_t>(std::floor(fx + HALF));
        const int32_t iyc = static_cast<int32_t>(std::floor(fy + HALF));
        const int32_t izc = static_cast<int32_t>(std::floor(fz + HALF));
        const RealType dx_loc = fx - static_cast<RealType>(ixc);
        const RealType dy_loc = fy - static_cast<RealType>(iyc);
        const RealType dz_loc = fz - static_cast<RealType>(izc);

        const RealType wx_arr[3] = {
            HALF * (HALF - dx_loc) * (HALF - dx_loc),
            Q_075 - dx_loc * dx_loc,
            HALF * (HALF + dx_loc) * (HALF + dx_loc)
        };
        const RealType wy_arr[3] = {
            HALF * (HALF - dy_loc) * (HALF - dy_loc),
            Q_075 - dy_loc * dy_loc,
            HALF * (HALF + dy_loc) * (HALF + dy_loc)
        };
        const RealType wz_arr[3] = {
            HALF * (HALF - dz_loc) * (HALF - dz_loc),
            Q_075 - dz_loc * dz_loc,
            HALF * (HALF + dz_loc) * (HALF + dz_loc)
        };
        const RealType dwx_arr[3] = {
            -(HALF - dx_loc) * inv_dx,
            -TWO * dx_loc * inv_dx,
             (HALF + dx_loc) * inv_dx
        };
        const RealType dwy_arr[3] = {
            -(HALF - dy_loc) * inv_dx,
            -TWO * dy_loc * inv_dx,
             (HALF + dy_loc) * inv_dx
        };
        const RealType dwz_arr[3] = {
            -(HALF - dz_loc) * inv_dx,
            -TWO * dz_loc * inv_dx,
             (HALF + dz_loc) * inv_dx
        };

        const uint8_t fl_i = m_soa.flags[i];
        const bool i_immov = ((fl_i & SPHParticleFlags::IsFixed) != 0u) || ((fl_i & SPHParticleFlags::IsRigid) != 0u);
        const RealType m_c = std::max(static_cast<RealType>(1.0e-24), m_soa.mass[i]) *
                             (i_immov ? static_cast<RealType>(1.0e4) : ONE);
        const RealType V_p = std::max(static_cast<RealType>(1.0e-24), m_soa.vol0[i]);
        const RealType vfrac_p = V_p * inv_Vcell;
        const RealType scale_occ = (deficit > 0u)
            ? (ONE + static_cast<RealType>(0.90) * static_cast<RealType>(deficit))
            : ONE;
        const RealType vfrac_occ = vfrac_p * scale_occ;
        const RealType vxi = m_soa.vx[i], vyi = m_soa.vy[i], vzi = m_soa.vz[i];
        const bool use_rpic_spin = ((fl_i & SPHParticleFlags::Failed) == 0u)
                                && !(deficit > 0u && m_soa.eps_p[i] > static_cast<RealType>(0.15));
        RealType w01 = ZERO, w02 = ZERO, w12 = ZERO;
        if (use_rpic_spin) {
            const RealType* Li = &m_soa.L_vel[i * 9ULL];
            w01 = HALF * (Li[1] - Li[3]);
            w02 = HALF * (Li[2] - Li[6]);
            w12 = HALF * (Li[5] - Li[7]);
        }
        const uint32_t grp_id = static_cast<uint32_t>(m_soa.contact_group[i]) % 1022u;

        for (int kz = 0; kz < 3; ++kz) {
            const RealType wz  = wz_arr[kz];
            const RealType dwz = dwz_arr[kz];
            const RealType rz  = (static_cast<RealType>(kz - 1) - dz_loc) * dx_g;
            for (int ky = 0; ky < 3; ++ky) {
                const RealType wy  = wy_arr[ky];
                const RealType dwy = dwy_arr[ky];
                const RealType ry  = (static_cast<RealType>(ky - 1) - dy_loc) * dx_g;
                for (int kx = 0; kx < 3; ++kx) {
                    const RealType wx  = wx_arr[kx];
                    const RealType dwx = dwx_arr[kx];
                    const RealType w   = wx * wy * wz;
                    const RealType vgx = V_p * (dwx * wy * wz);
                    const RealType vgy = V_p * (wx * dwy * wz);
                    const RealType vgz = V_p * (wx * wy * dwz);

                    const uint64_t ng_key = SPH3DMath::bardenNodeKey(lv_c, ixc + kx - 1, iyc + ky - 1, izc + kz - 1, grp_id);
                    bool is_new_ng = false;
                    const int32_t s_ng = findOrInsert(m_bng_keys, m_barden_mask, ng_key, is_new_ng);
                    if (s_ng < 0) continue;

                    if (is_new_ng) {
                        const uint64_t nt_key = ng_key | static_cast<uint64_t>(SPH3DMath::kBardenTotalGrp);
                        bool dummy_new = false;
                        const int32_t s_nt = findOrInsert(m_bnt_keys, m_barden_mask, nt_key, dummy_new);
                        bool registered = false;
                        if (s_nt >= 0) {
                            int32_t* sl = &m_bnt_slots[static_cast<size_t>(s_nt) * 6ULL];
                            for (int c = 0; c < 6; ++c) {
                                if (sl[c] < 0) { sl[c] = s_ng; registered = true; break; }
                            }
                        }
                        if (!registered) {
                            m_bng_keys[s_ng] = SPH3DMath::kBardenEmptyKey;
                            continue;
                        }
                    }

                    RealType* d = &m_bng_data[static_cast<size_t>(s_ng) * 8ULL];
                    if (is_active_p) {
                        const RealType rx = (static_cast<RealType>(kx - 1) - dx_loc) * dx_g;
                        const RealType wm = w * m_c;
                        d[0] += wm;
                        d[1] += wm * (vxi + (w01 * ry + w02 * rz));
                        d[2] += wm * (vyi + (-w01 * rx + w12 * rz));
                        d[3] += wm * (vzi + (-w02 * rx - w12 * ry));
                    }
                    d[4] += vgx;
                    d[5] += vgy;
                    d[6] += vgz;
                    d[7] += vfrac_occ * w;
                }
            }
        }
    }

    // Pass 3: Exact Pairwise Multi-Group Nodal Bardenhagen Contact Solve with Bilateral [1,2,1]^3 Normal Filter
    // Smooths same-face Blue-Noise roughness (cos^2(theta) -> 1) while preserving sharp 90-deg stripping/borehole
    // corners and 180-deg thin-jacket walls (cos(theta) <= 0 -> weight 0), gated by continuum partition-of-unity.
    #pragma omp parallel for schedule(static)
    for (uint32_t s_nt = 0; s_nt < m_barden_cap; ++s_nt) {
        const uint64_t nt_key = m_bnt_keys[s_nt];
        if (nt_key == SPH3DMath::kBardenEmptyKey) continue;

        const int32_t* raw_sl = &m_bnt_slots[static_cast<size_t>(s_nt) * 6ULL];
        int32_t sl[6];
        int K = 0;
        for (int c = 0; c < 6; ++c) {
            if (raw_sl[c] >= 0) {
                const RealType mk = m_bng_data[static_cast<size_t>(raw_sl[c]) * 8ULL];
                if (mk > static_cast<RealType>(1.0e-24)) sl[K++] = raw_sl[c];
            }
        }
        if (K <= 1) continue;

        // Deterministic key order for exact CPU/GPU floating-point parity
        for (int a = 1; a < K; ++a) {
            const int32_t cur_s = sl[a];
            const uint64_t cur_k = m_bng_keys[cur_s];
            int b = a - 1;
            while (b >= 0 && m_bng_keys[sl[b]] > cur_k) {
                sl[b + 1] = sl[b];
                --b;
            }
            sl[b + 1] = cur_s;
        }

        uint32_t lv_n = 0u, dummy_g = 0u;
        int32_t ix_n = 0, iy_n = 0, iz_n = 0;
        SPH3DMath::bardenUnpackKey(nt_key, lv_n, ix_n, iy_n, iz_n, dummy_g);

        RealType m_loc[6], vth_loc[6], vx_loc[6], vy_loc[6], vz_loc[6];
        RealType gx_loc[6], gy_loc[6], gz_loc[6];
        RealType dvx_loc[6], dvy_loc[6], dvz_loc[6], de_loc[6];
        for (int k = 0; k < K; ++k) {
            const RealType* dg = &m_bng_data[static_cast<size_t>(sl[k]) * 8ULL];
            m_loc[k]   = dg[0];
            vth_loc[k] = dg[7];
            const RealType inv_m = ONE / dg[0];
            vx_loc[k] = dg[1] * inv_m;
            vy_loc[k] = dg[2] * inv_m;
            vz_loc[k] = dg[3] * inv_m;

            const uint32_t grp_k = static_cast<uint32_t>(m_bng_keys[sl[k]] & 0x3FFULL);
            const RealType g0x = dg[4], g0y = dg[5], g0z = dg[6];
            const RealType g0_n2 = g0x * g0x + g0y * g0y + g0z * g0z;
            RealType sx = ZERO, sy = ZERO, sz = ZERO;
            for (int dz = -1; dz <= 1; ++dz) {
                const RealType wz = (dz == 0) ? TWO : ONE;
                for (int dy = -1; dy <= 1; ++dy) {
                    const RealType wyz = wz * ((dy == 0) ? TWO : ONE);
                    for (int dx = -1; dx <= 1; ++dx) {
                        const RealType wb = wyz * ((dx == 0) ? TWO : ONE);
                        if (dx == 0 && dy == 0 && dz == 0) {
                            sx += wb * g0x;
                            sy += wb * g0y;
                            sz += wb * g0z;
                        } else {
                            const uint64_t nb_key = SPH3DMath::bardenNodeKey(lv_n, ix_n + dx, iy_n + dy, iz_n + dz, grp_k);
                            const int32_t s_nb = lookupSlot(m_bng_keys, m_barden_mask, nb_key);
                            if (s_nb >= 0) {
                                const RealType* dnb = &m_bng_data[static_cast<size_t>(s_nb) * 8ULL];
                                const RealType gnx = dnb[4], gny = dnb[5], gnz = dnb[6];
                                if (g0_n2 > static_cast<RealType>(1.0e-36)) {
                                    const RealType gn_n2 = gnx * gnx + gny * gny + gnz * gnz;
                                    const RealType dot = g0x * gnx + g0y * gny + g0z * gnz;
                                    if (dot > ZERO && gn_n2 > static_cast<RealType>(1.0e-36)) {
                                        const RealType w_bi = wb * ((dot * dot) / (g0_n2 * gn_n2));
                                        sx += w_bi * gnx;
                                        sy += w_bi * gny;
                                        sz += w_bi * gnz;
                                    }
                                } else {
                                    sx += wb * gnx;
                                    sy += wb * gny;
                                    sz += wb * gnz;
                                }
                            }
                        }
                    }
                }
            }
            gx_loc[k] = sx;
            gy_loc[k] = sy;
            gz_loc[k] = sz;
        }

        SPH3DMath::solveBardenNodeGroups3D<RealType>(
            K, m_loc, vth_loc, vx_loc, vy_loc, vz_loc,
            gx_loc, gy_loc, gz_loc,
            stiff_fac, mu_f, m_cfg.enable_frictional_heating,
            dvx_loc, dvy_loc, dvz_loc, de_loc);

        for (int k = 0; k < K; ++k) {
            RealType* dg = &m_bng_data[static_cast<size_t>(sl[k]) * 8ULL];
            dg[0] = -(ONE + de_loc[k]); // Negative solved sentinel + frictional heating (dg[4..7] 100% immutable!)
            dg[1] = dvx_loc[k];
            dg[2] = dvy_loc[k];
            dg[3] = dvz_loc[k];
        }
    }

    // Pass 4: G2P Velocity & Transport Update (ONLY active surface contact particles tag > 0!)
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < N; ++i) {
        const RealType tag = m_soa.dm_dt[i];
        if (tag < HALF) continue;
        const uint8_t fl = m_soa.flags[i];
        if (!(fl & SPHParticleFlags::Active) || (fl & SPHParticleFlags::IsFixed) || (fl & SPHParticleFlags::IsRigid)) continue;

        const uint32_t raw_code = static_cast<uint32_t>(static_cast<int>(tag + static_cast<RealType>(0.1)));
        const uint32_t lv_c = (raw_code - 1u) & 7u;
        const RealType dx_g = (DX_FAC * dp_base) * static_cast<RealType>(1u << lv_c);
        const RealType inv_dx = ONE / dx_g;

        const RealType fx = (m_soa.x[i] - ox0) * inv_dx;
        const RealType fy = (m_soa.y[i] - oy0) * inv_dx;
        const RealType fz = (m_soa.z[i] - oz0) * inv_dx;
        const int32_t ixc = static_cast<int32_t>(std::floor(fx + HALF));
        const int32_t iyc = static_cast<int32_t>(std::floor(fy + HALF));
        const int32_t izc = static_cast<int32_t>(std::floor(fz + HALF));
        const RealType dx_loc = fx - static_cast<RealType>(ixc);
        const RealType dy_loc = fy - static_cast<RealType>(iyc);
        const RealType dz_loc = fz - static_cast<RealType>(izc);

        const RealType wx_arr[3] = {
            HALF * (HALF - dx_loc) * (HALF - dx_loc),
            Q_075 - dx_loc * dx_loc,
            HALF * (HALF + dx_loc) * (HALF + dx_loc)
        };
        const RealType wy_arr[3] = {
            HALF * (HALF - dy_loc) * (HALF - dy_loc),
            Q_075 - dy_loc * dy_loc,
            HALF * (HALF + dy_loc) * (HALF + dy_loc)
        };
        const RealType wz_arr[3] = {
            HALF * (HALF - dz_loc) * (HALF - dz_loc),
            Q_075 - dz_loc * dz_loc,
            HALF * (HALF + dz_loc) * (HALF + dz_loc)
        };
        const uint32_t grp_id = static_cast<uint32_t>(m_soa.contact_group[i]) % 1022u;

        RealType dvx = ZERO, dvy = ZERO, dvz = ZERO, de = ZERO;
        RealType w_s = ZERO, rx_s = ZERO, ry_s = ZERO, rz_s = ZERO, dot_vr = ZERO;
        int n_s = 0;
        for (int kz = 0; kz < 3; ++kz) {
            const RealType wz = wz_arr[kz];
            const RealType rz = static_cast<RealType>(kz - 1) - dz_loc;
            for (int ky = 0; ky < 3; ++ky) {
                const RealType wy = wy_arr[ky];
                const RealType ry = static_cast<RealType>(ky - 1) - dy_loc;
                for (int kx = 0; kx < 3; ++kx) {
                    const RealType w = wx_arr[kx] * wy * wz;
                    const uint64_t ng_key = SPH3DMath::bardenNodeKey(lv_c, ixc + kx - 1, iyc + ky - 1, izc + kz - 1, grp_id);
                    const int32_t s_ng = lookupSlot(m_bng_keys, m_barden_mask, ng_key);
                    if (s_ng >= 0) {
                        const RealType* dg = &m_bng_data[static_cast<size_t>(s_ng) * 8ULL];
                        if (dg[0] < ZERO) {
                            const RealType rx = static_cast<RealType>(kx - 1) - dx_loc;
                            dvx += w * dg[1];
                            dvy += w * dg[2];
                            dvz += w * dg[3];
                            de  += w * ((-dg[0]) - ONE);
                            w_s += w;
                            rx_s += w * rx;
                            ry_s += w * ry;
                            rz_s += w * rz;
                            dot_vr += w * (dg[1] * rx + dg[2] * ry + dg[3] * rz);
                            n_s++;
                        }
                    }
                }
            }
        }
        if (dt > ZERO && n_s >= 2 && w_s > static_cast<RealType>(0.05) && m_soa.nbr_count[i] < static_cast<RealType>(10.0)) {
            const RealType cov_vr = dot_vr - (dvx * rx_s + dvy * ry_s + dvz * rz_s) / w_s;
            const RealType div_dt = (cov_vr * inv_dx) * dt;
            if (div_dt < static_cast<RealType>(-1.0e-5)) {
                const RealType eps_v = std::max(static_cast<RealType>(-0.18), div_dt);
                const RealType v_min = static_cast<RealType>(0.20) * m_soa.vol0[i];
                const RealType vol_n = std::max(v_min, m_soa.vol[i] * std::exp(eps_v));
                const RealType d_eps = (m_soa.vol[i] - vol_n) / std::max(static_cast<RealType>(1.0e-24), m_soa.vol[i]);
                m_soa.vol[i] = vol_n;
                m_soa.rho[i] = std::max(static_cast<RealType>(1.0e-7), m_soa.mass[i] / vol_n);
                if (m_soa.p[i] > ZERO && d_eps > ZERO) {
                    de += (m_soa.p[i] / m_soa.rho[i]) * d_eps;
                }
            }
        }
        m_soa.vx[i] += dvx;
        m_soa.vy[i] += dvy;
        m_soa.vz[i] += dvz;
        const SPHALEMode eff_ale = (m_soa.ale_mode[i] != static_cast<int8_t>(SPHALEMode::Inherit))
                                 ? static_cast<SPHALEMode>(m_soa.ale_mode[i]) : m_cfg.ale_mode;
        if (eff_ale != SPHALEMode::Eulerian) {
            m_soa.v0x[i] += dvx;
            m_soa.v0y[i] += dvy;
            m_soa.v0z[i] += dvz;
        }
        if (dt > ZERO) {
            m_soa.x[i] += dvx * dt;
            m_soa.y[i] += dvy * dt;
            m_soa.z[i] += dvz * dt;
        }
        if (de > ZERO) m_soa.e[i] += de;
    }
    } // end b_iter
}

template <typename RealType>
void SPHSolver3D<RealType>::performGasParticleSplitting() {
    if (!m_cfg.enable_gas_splitting || m_soa.count + 7 >= m_soa.capacity) return;

    const size_t n_cur = m_soa.count;
    const RealType ratio_thresh = static_cast<RealType>(std::max(1.8f, m_cfg.split_ratio));
    const uint8_t max_gen = static_cast<uint8_t>(std::clamp(m_cfg.max_split_level, 0, 3));
    if (max_gen == 0u) return;

    for (size_t i = 0; i < n_cur; ++i) {
        if (m_soa.count + 7 >= m_soa.capacity) break;
        const uint8_t fl = m_soa.flags[i];
        if (!(fl & SPHParticleFlags::Active)) continue;

        const uint8_t gen = (fl & SPHParticleFlags::SplitGenMask) >> SPHParticleFlags::SplitGenShift;
        if (gen >= max_gen) continue;

        const int oid = (m_soa.object_id[i] >= 0 && static_cast<size_t>(m_soa.object_id[i]) < m_material_tables.size())
                            ? m_soa.object_id[i] : 0;
        const auto& mat = m_material_tables[oid];
        const bool is_gas = (mat.material_model == MPMMaterialModel::IdealGas) ||
                            (isEnergeticModel(mat.material_model) && m_soa.lambda[i] > static_cast<RealType>(0.99));
        const bool is_liquid = (mat.material_model == MPMMaterialModel::TaitWater);
        if (mat.enable_gas_splitting == 0) continue;
        if (mat.enable_gas_splitting < 0 && !is_gas) continue;
        if (mat.enable_gas_splitting > 0 && !is_gas && !is_liquid) continue;

        if (m_soa.h[i] <= ratio_thresh * m_soa.h0[i]) continue;
        if (m_soa.nbr_count[i] > 96) continue;

        // Suppress splitting right next to another contact group / solid casing to prevent octant penetration spikes
        const RealType px = m_soa.x[i], py = m_soa.y[i], pz = m_soa.z[i];
        const RealType hi = m_soa.h[i];
        const int32_t cgrpi = m_soa.contact_group[i];
        const RealType clear_r2 = (static_cast<RealType>(1.25) * hi) * (static_cast<RealType>(1.25) * hi);
        bool near_other_body = false;
        for (uint8_t lv = 0; lv < 3 && !near_other_body; ++lv) {
            if (m_level_count[lv] == 0u) continue;
            const RealType csize = SPH3DMath::levelCellSize(lv, m_h_base, m_h_max_cur);
            const RealType inv_c = static_cast<RealType>(1.0) / csize;
            const RealType R_q = static_cast<RealType>(1.25) * hi;
            const int32_t c_min_x = static_cast<int32_t>(std::floor((px - R_q) * inv_c));
            const int32_t c_max_x = static_cast<int32_t>(std::floor((px + R_q) * inv_c));
            const int32_t c_min_y = static_cast<int32_t>(std::floor((py - R_q) * inv_c));
            const int32_t c_max_y = static_cast<int32_t>(std::floor((py + R_q) * inv_c));
            const int32_t c_min_z = static_cast<int32_t>(std::floor((pz - R_q) * inv_c));
            const int32_t c_max_z = static_cast<int32_t>(std::floor((pz + R_q) * inv_c));
            for (int32_t cz = c_min_z; cz <= c_max_z && !near_other_body; ++cz) {
                for (int32_t cy = c_min_y; cy <= c_max_y && !near_other_body; ++cy) {
                    for (int32_t cx = c_min_x; cx <= c_max_x && !near_other_body; ++cx) {
                        const uint32_t slot = SPH3DMath::hashCell3D(cx, cy, cz, m_hash_mask);
                        for (int32_t j = m_cell_head[lv][slot]; j >= 0; j = m_particle_next[j]) {
                            if (m_cell_ix[j] != cx || m_cell_iy[j] != cy || m_cell_iz[j] != cz) continue;
                            if (m_soa.contact_group[j] == cgrpi) continue;
                            const RealType dx = m_soa.x[j] - px, dy = m_soa.y[j] - py, dz = m_soa.z[j] - pz;
                            if (dx * dx + dy * dy + dz * dz < clear_r2) {
                                near_other_body = true;
                                break;
                            }
                        }
                    }
                }
            }
        }
        if (near_other_body) continue;

        // Conservatively split 1 parent gas particle into 8 octant daughter particles (mass/8, vol/8, h/2)
        const RealType sub_m   = m_soa.mass[i] * static_cast<RealType>(0.125);
        const RealType sub_vol = m_soa.vol[i]  * static_cast<RealType>(0.125);
        const RealType sub_v0  = m_soa.vol0[i] * static_cast<RealType>(0.125);
        const RealType sub_h   = m_soa.h[i]    * static_cast<RealType>(0.5);
        const RealType off     = static_cast<RealType>(0.25) * std::cbrt(m_soa.vol[i]);

        const RealType vxi = m_soa.vx[i], vyi = m_soa.vy[i], vzi = m_soa.vz[i];
        const RealType v0xi = m_soa.v0x[i], v0yi = m_soa.v0y[i], v0zi = m_soa.v0z[i];
        const RealType dv_cap = static_cast<RealType>(0.25) * (std::sqrt(vxi * vxi + vyi * vyi + vzi * vzi) + m_soa.c_sound[i]);
        const RealType* L = &m_soa.L_vel[i * 9];
        const uint8_t new_flags = static_cast<uint8_t>((fl & ~SPHParticleFlags::SplitGenMask) | SPHParticleFlags::SplitChild | (((gen + 1u) & 3u) << SPHParticleFlags::SplitGenShift));

        for (int oct = 0; oct < 8; ++oct) {
            const size_t dst = (oct == 0) ? i : (m_soa.count++);
            const RealType sx = (oct & 1) ? off : -off;
            const RealType sy = (oct & 2) ? off : -off;
            const RealType sz = (oct & 4) ? off : -off;

            RealType dvx = L[0] * sx + L[1] * sy + L[2] * sz;
            RealType dvy = L[3] * sx + L[4] * sy + L[5] * sz;
            RealType dvz = L[6] * sx + L[7] * sy + L[8] * sz;
            const RealType dvm = std::sqrt(dvx * dvx + dvy * dvy + dvz * dvz);
            if (dvm > dv_cap && dvm > static_cast<RealType>(1.0e-12)) {
                const RealType s = dv_cap / dvm;
                dvx *= s; dvy *= s; dvz *= s;
            }

            m_soa.x[dst] = px + sx;
            m_soa.y[dst] = py + sy;
            m_soa.z[dst] = pz + sz;
            m_soa.mass[dst] = sub_m;
            m_soa.vol[dst]  = sub_vol;
            m_soa.vol0[dst] = sub_v0;
            m_soa.h[dst]    = sub_h;
            m_soa.h0[dst]   = sub_h;
            m_soa.vx[dst]   = vxi + dvx;
            m_soa.vy[dst]   = vyi + dvy;
            m_soa.vz[dst]   = vzi + dvz;
            m_soa.ax[dst]   = static_cast<RealType>(0.0);
            m_soa.ay[dst]   = static_cast<RealType>(0.0);
            m_soa.az[dst]   = static_cast<RealType>(0.0);
            m_soa.flags[dst] = new_flags;
            if (oct > 0) {
                m_soa.v0x[dst] = v0xi + dvx; m_soa.v0y[dst] = v0yi + dvy; m_soa.v0z[dst] = v0zi + dvz;
                m_soa.rho[dst] = m_soa.rho[i]; m_soa.p[dst] = m_soa.p[i]; m_soa.e[dst] = m_soa.e[i];
                m_soa.c_sound[dst] = m_soa.c_sound[i]; m_soa.omega_h[dst] = m_soa.omega_h[i];
                m_soa.temperature[dst] = m_soa.temperature[i];
                m_soa.lambda[dst] = m_soa.lambda[i]; m_soa.t_arrival[dst] = m_soa.t_arrival[i];
                m_soa.uid[dst] = static_cast<uint32_t>(dst);
                m_soa.object_id[dst] = m_soa.object_id[i];
                m_soa.contact_group[dst] = cgrpi;
                m_soa.ale_mode[dst] = m_soa.ale_mode[i];
                m_soa.h_level[dst] = m_soa.h_level[i];
            }
        }
        m_split_count += 7;
    }
}

// ============================================================================
// Adaptive CFL Timestep & 2nd/3rd-Order Conservative Time Integration
// ============================================================================

template <typename RealType>
float SPHSolver3D<RealType>::computeStepSize(float cfl) {
    const size_t N = m_soa.count;
    RealType dt_min = static_cast<RealType>(1.0e10);
    RealType v_max = static_cast<RealType>(0.0);

    const RealType cfl_safe = std::max(static_cast<RealType>(0.05), static_cast<RealType>(cfl));
    #pragma omp parallel for reduction(min:dt_min) reduction(max:v_max) schedule(static)
    for (size_t i = 0; i < N; ++i) {
        if (!(m_soa.flags[i] & SPHParticleFlags::Active)) continue;
        if (m_soa.flags[i] & SPHParticleFlags::IsFixed) continue;

        const RealType vm = std::sqrt(m_soa.vx[i]*m_soa.vx[i] + m_soa.vy[i]*m_soa.vy[i] + m_soa.vz[i]*m_soa.vz[i]);
        if (vm > v_max) v_max = vm;
        if (m_soa.flags[i] & SPHParticleFlags::IsRigid) continue;

        const RealType sig_vel = std::max(static_cast<RealType>(1.0), m_soa.c_sound[i] + vm);
        RealType dt_i = m_soa.h[i] / sig_vel;
        const RealType m_safe = std::max(static_cast<RealType>(1.0e-24), m_soa.mass[i]);
        const RealType am = std::sqrt(m_soa.ax[i]*m_soa.ax[i] + m_soa.ay[i]*m_soa.ay[i] + m_soa.az[i]*m_soa.az[i]) / m_safe;
        if (am > static_cast<RealType>(1.0e-6)) {
            const RealType dt_acc = (static_cast<RealType>(0.25) * std::sqrt(m_soa.h[i] / am)) / cfl_safe;
            if (dt_acc < dt_i) dt_i = dt_acc;
        }
        if (m_cfg.enable_timestep_erosion && m_initial_dt > 0.0f &&
            static_cast<float>(dt_i) * cfl < m_cfg.timestep_erosion_factor * m_initial_dt) {
            m_soa.flags[i] &= static_cast<uint8_t>(~SPHParticleFlags::Active);
            continue;
        }
        if (dt_i < dt_min) dt_min = dt_i;
    }

    m_last_v_max = static_cast<float>(v_max);
    m_last_cfl = cfl;
    if (dt_min >= static_cast<RealType>(1.0e9)) return 1.0e-5f;
    return std::max(1.0e-11f, static_cast<float>(dt_min) * cfl);
}

template <typename RealType>
void SPHSolver3D<RealType>::step(float cfl) {
    if (!m_initialized) finalizeInitialization();
    const float dt = computeStepSize(cfl > 0.0f ? cfl : m_cfg.cfl);
    stepWithDt(dt);
}

template <typename RealType>
void SPHSolver3D<RealType>::stepWithDt(float dt_f) {
    if (!m_initialized) finalizeInitialization();
    if (m_terminated || dt_f <= 0.0f) return;

    const RealType dt = static_cast<RealType>(dt_f);
    const RealType ZERO = static_cast<RealType>(0.0);
    const RealType HALF = static_cast<RealType>(0.5);
    const RealType ONE  = static_cast<RealType>(1.0);
    m_last_dt = dt_f;

    if (m_cfg.morton_sort_interval > 0 && m_step_count > 0 && (m_step_count % m_cfg.morton_sort_interval == 0)) {
        sortParticlesMortonZOrder();
    }

    updateDetonators(dt);

    // Helper lambda to conservatively advance state from saved base (or in-place) with Zhang-Shu positivity guard
    auto advance_conservative_stage = [&](RealType w_old, RealType w_cur, RealType dt_stage, bool use_rk_base) {
        const size_t N = m_soa.count;
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < N; ++i) {
            if (!(m_soa.flags[i] & SPHParticleFlags::Active)) continue;

            if (m_soa.flags[i] & SPHParticleFlags::IsFixed) {
                m_soa.vx[i] = ZERO; m_soa.vy[i] = ZERO; m_soa.vz[i] = ZERO;
                continue;
            }
            if (m_soa.flags[i] & SPHParticleFlags::IsRigid) {
                const RealType bx = use_rk_base ? m_rk_x0[i] : m_soa.x[i];
                const RealType by = use_rk_base ? m_rk_y0[i] : m_soa.y[i];
                const RealType bz = use_rk_base ? m_rk_z0[i] : m_soa.z[i];
                m_soa.x[i] = w_old * bx + w_cur * (m_soa.x[i] + m_soa.vx[i] * dt_stage);
                m_soa.y[i] = w_old * by + w_cur * (m_soa.y[i] + m_soa.vy[i] * dt_stage);
                m_soa.z[i] = w_old * bz + w_cur * (m_soa.z[i] + m_soa.vz[i] * dt_stage);
                continue;
            }

            const RealType m_cur = m_soa.mass[i];
            const RealType px_cur = m_cur * m_soa.vx[i];
            const RealType py_cur = m_cur * m_soa.vy[i];
            const RealType pz_cur = m_cur * m_soa.vz[i];
            const RealType Etot_cur = m_cur * (m_soa.e[i] + HALF * (m_soa.vx[i]*m_soa.vx[i] + m_soa.vy[i]*m_soa.vy[i] + m_soa.vz[i]*m_soa.vz[i]));

            // Zhang-Shu scale-isolated positivity limiter on ALE mass flux (Directive 19 compliant)
            RealType dm = m_soa.dm_dt[i] * dt_stage;
            RealType flux_scale = ONE;
            const RealType m_floor = static_cast<RealType>(1.0e-7) * m_soa.vol[i];
            if (m_cur + dm < m_floor) {
                const RealType dm_cap = (m_cur > m_floor) ? HALF * (m_floor - m_cur) : ZERO;
                flux_scale = (dm < static_cast<RealType>(-1.0e-30)) ? std::clamp(dm_cap / dm, ZERO, ONE) : ZERO;
                dm = dm_cap;
            }

            const RealType m_cand = m_cur + dm;
            const RealType px_cand = px_cur + m_soa.ax[i] * dt_stage * flux_scale;
            const RealType py_cand = py_cur + m_soa.ay[i] * dt_stage * flux_scale;
            const RealType pz_cand = pz_cur + m_soa.az[i] * dt_stage * flux_scale;
            const RealType Etot_cand = Etot_cur + m_soa.de_dt[i] * dt_stage * flux_scale;

            const RealType div0 = std::clamp(m_soa.div_v0[i] * dt_stage, static_cast<RealType>(-0.45), static_cast<RealType>(0.45));
            const RealType vol_cand = m_soa.vol[i] * std::exp(div0);

            const RealType m_new   = use_rk_base ? (w_old * m_rk_m0[i]         + w_cur * m_cand)   : m_cand;
            const RealType vol_new = use_rk_base ? (w_old * m_rk_vol0_stage[i] + w_cur * vol_cand) : vol_cand;
            const RealType px_new  = use_rk_base ? (w_old * m_rk_px0[i]        + w_cur * px_cand)  : px_cand;
            const RealType py_new  = use_rk_base ? (w_old * m_rk_py0[i]        + w_cur * py_cand)  : py_cand;
            const RealType pz_new  = use_rk_base ? (w_old * m_rk_pz0[i]        + w_cur * pz_cand)  : pz_cand;
            const RealType Et_new  = use_rk_base ? (w_old * m_rk_Etot0[i]      + w_cur * Etot_cand): Etot_cand;

            m_soa.x[i] = use_rk_base ? (w_old * m_rk_x0[i] + w_cur * (m_soa.x[i] + m_soa.v0x[i] * dt_stage))
                                     : (m_soa.x[i] + m_soa.v0x[i] * dt_stage);
            m_soa.y[i] = use_rk_base ? (w_old * m_rk_y0[i] + w_cur * (m_soa.y[i] + m_soa.v0y[i] * dt_stage))
                                     : (m_soa.y[i] + m_soa.v0y[i] * dt_stage);
            m_soa.z[i] = use_rk_base ? (w_old * m_rk_z0[i] + w_cur * (m_soa.z[i] + m_soa.v0z[i] * dt_stage))
                                     : (m_soa.z[i] + m_soa.v0z[i] * dt_stage);

            const RealType inv_m = ONE / std::max(static_cast<RealType>(1.0e-24), m_new);
            const RealType vx_new = px_new * inv_m;
            const RealType vy_new = py_new * inv_m;
            const RealType vz_new = pz_new * inv_m;
            const RealType e_kin_spec = HALF * (vx_new * vx_new + vy_new * vy_new + vz_new * vz_new);
            const RealType e_int_new = std::max(ZERO, Et_new * inv_m - e_kin_spec);

            const int oid = m_soa.object_id[i];
            const MaterialTable3D& mat_i = m_material_tables[oid];
            const bool is_solid_i = (mat_i.material_model != MPMMaterialModel::IdealGas &&
                                     mat_i.material_model != MPMMaterialModel::TaitWater &&
                                     !(isEnergeticModel(mat_i.material_model) && m_soa.lambda[i] > static_cast<RealType>(0.5)));
            const RealType h_min_eff = is_solid_i
                ? std::max(static_cast<RealType>(m_cfg.h_min_ratio), static_cast<RealType>(0.50))
                : static_cast<RealType>(m_cfg.h_min_ratio);
            const RealType h_max_eff = is_solid_i
                ? std::min(static_cast<RealType>(m_cfg.h_max_ratio), static_cast<RealType>(1.35))
                : static_cast<RealType>(m_cfg.h_max_ratio);
            const RealType vol_min_h = std::max(static_cast<RealType>(1.0e-24), h_min_eff * h_min_eff * h_min_eff * m_soa.vol0[i]);
            const RealType vol_max_h = std::max(vol_min_h, h_max_eff * h_max_eff * h_max_eff * m_soa.vol0[i]);
            RealType vol_clamped = std::clamp(vol_new, vol_min_h, vol_max_h);
            const bool is_failed_solid = is_solid_i && (m_soa.damage[i] >= static_cast<RealType>(0.999));
            if (is_failed_solid) {
                const RealType vol_floor = static_cast<RealType>(0.85) * m_soa.vol0[i];
                const RealType vol_ceil  = static_cast<RealType>(1.50) * m_soa.vol0[i];
                if (vol_clamped > vol_ceil)  vol_clamped = vol_ceil;
                if (vol_clamped < vol_floor) vol_clamped = vol_floor;
            }

            m_soa.mass[i] = m_new;
            m_soa.vol[i]  = vol_clamped;
            m_soa.rho[i]  = std::max(static_cast<RealType>(1.0e-7), m_new / m_soa.vol[i]);
            m_soa.vx[i]   = vx_new;
            m_soa.vy[i]   = vy_new;
            m_soa.vz[i]   = vz_new;
            m_soa.e[i]    = e_int_new;

            // Adaptive variable smoothing length h_i(vol_i) clamped to [h_min_eff, h_max_ratio] * h0
            const RealType h_raw = m_soa.h0[i] * std::cbrt(m_soa.vol[i] / std::max(static_cast<RealType>(1.0e-24), m_soa.vol0[i]));
            const RealType h_max_cur_eff = is_failed_solid ? m_soa.h0[i] : (h_max_eff * m_soa.h0[i]);
            m_soa.h[i] = std::clamp(h_raw,
                                    h_min_eff * m_soa.h0[i],
                                    h_max_cur_eff);

            RealType L_loc[9];
            for (int k = 0; k < 9; ++k) L_loc[k] = m_soa.L_vel[i * 9 + k];

            SPH3DMath::updateConstitutivePoint3D<RealType>(
                m_material_tables[oid],
                w_cur * dt_stage,
                static_cast<RealType>(m_sim_time),
                L_loc,
                m_soa.rho[i], m_soa.vol[i], m_soa.vol0[i], m_soa.weibull_factor[i],
                m_soa.p[i], m_soa.e[i], m_soa.temperature[i], m_soa.c_sound[i],
                m_soa.sxx[i], m_soa.syy[i], m_soa.szz[i], m_soa.sxy[i], m_soa.syz[i], m_soa.szx[i],
                m_soa.eps_p[i], m_soa.damage[i], m_soa.lambda[i], m_soa.t_arrival[i], m_soa.s_shock[i],
                m_soa.flags[i]
            );
        }
    };

    if (m_cfg.time_integrator == SPHTimeIntegrator::SymplecticLeapfrog) {
        // 2nd-Order Symplectic Staggered Leapfrog (USL-SPH, O(dt^2)):
        // Single hash + single Riemann force pass per step; velocity is kicked first so
        // strain-rate L_vel(v_new), density, and deviatoric stress are staggered from velocity
        // (strictly stable |g| = 1 for hyperbolic elastoplasticity and acoustics).
        const size_t N = m_soa.count;
        const RealType TWO = static_cast<RealType>(2.0);
        const RealType wall_pos[6] = {
            static_cast<RealType>(getXMin()), static_cast<RealType>(getXMax()),
            static_cast<RealType>(getYMin()), static_cast<RealType>(getYMax()),
            static_cast<RealType>(getZMin()), static_cast<RealType>(getZMax())
        };

        // 1. Build 3-level spatial hash, Pass 1 renormalization & MUSCL gradients, ALE transport, and Pass 2 Riemann forces
        buildSpatialHash3Level();
        computeRenormalizationAndGradients();
        computeTransportVelocityALE(dt);
        computePairwiseForcesAndRates(dt);

        // 2. Conservative Kick (m_new, v_new, e_new) and updated ALE transport velocity v0_new
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < N; ++i) {
            const uint8_t fl = m_soa.flags[i];
            if (!(fl & SPHParticleFlags::Active)) continue;
            if (fl & SPHParticleFlags::IsFixed) {
                m_soa.vx[i] = ZERO; m_soa.vy[i] = ZERO; m_soa.vz[i] = ZERO;
                m_soa.v0x[i] = ZERO; m_soa.v0y[i] = ZERO; m_soa.v0z[i] = ZERO;
                continue;
            }
            if (fl & SPHParticleFlags::IsRigid) {
                continue;
            }

            const RealType m_cur = m_soa.mass[i];
            const RealType u_old = m_soa.vx[i], v_old = m_soa.vy[i], w_old = m_soa.vz[i];
            const RealType shift_x = m_soa.v0x[i] - u_old;
            const RealType shift_y = m_soa.v0y[i] - v_old;
            const RealType shift_z = m_soa.v0z[i] - w_old;

            const RealType px_cur = m_cur * u_old;
            const RealType py_cur = m_cur * v_old;
            const RealType pz_cur = m_cur * w_old;
            const RealType Etot_cur = m_cur * (m_soa.e[i] + HALF * (u_old*u_old + v_old*v_old + w_old*w_old));

            RealType dm = m_soa.dm_dt[i] * dt;
            RealType flux_scale = ONE;
            const RealType m_floor = static_cast<RealType>(1.0e-7) * m_soa.vol[i];
            if (m_cur + dm < m_floor) {
                const RealType dm_cap = (m_cur > m_floor) ? HALF * (m_floor - m_cur) : ZERO;
                flux_scale = (dm < static_cast<RealType>(-1.0e-30)) ? std::clamp(dm_cap / dm, ZERO, ONE) : ZERO;
                dm = dm_cap;
            }

            const RealType m_new  = m_cur + dm;
            const RealType px_new = px_cur + m_soa.ax[i] * dt * flux_scale;
            const RealType py_new = py_cur + m_soa.ay[i] * dt * flux_scale;
            const RealType pz_new = pz_cur + m_soa.az[i] * dt * flux_scale;
            const RealType Et_new = Etot_cur + m_soa.de_dt[i] * dt * flux_scale;

            const RealType inv_m = ONE / std::max(static_cast<RealType>(1.0e-24), m_new);
            const RealType vx_new = px_new * inv_m;
            const RealType vy_new = py_new * inv_m;
            const RealType vz_new = pz_new * inv_m;
            const RealType e_kin  = HALF * (vx_new*vx_new + vy_new*vy_new + vz_new*vz_new);
            const RealType e_new  = std::max(ZERO, Et_new * inv_m - e_kin);

            m_soa.mass[i] = m_new;
            m_soa.rho[i]  = std::max(static_cast<RealType>(1.0e-7), m_new / m_soa.vol[i]);
            m_soa.vx[i]   = vx_new;
            m_soa.vy[i]   = vy_new;
            m_soa.vz[i]   = vz_new;
            m_soa.e[i]    = e_new;

            const SPHALEMode eff_ale = (m_soa.ale_mode[i] != static_cast<int8_t>(SPHALEMode::Inherit))
                                     ? static_cast<SPHALEMode>(m_soa.ale_mode[i]) : m_cfg.ale_mode;
            if (eff_ale == SPHALEMode::Eulerian) {
                m_soa.v0x[i] = ZERO; m_soa.v0y[i] = ZERO; m_soa.v0z[i] = ZERO;
            } else {
                m_soa.v0x[i] = vx_new + shift_x;
                m_soa.v0y[i] = vy_new + shift_y;
                m_soa.v0z[i] = vz_new + shift_z;
            }
        }

        // 3. Staggered velocity gradient L_vel(v_new) reusing existing 3-level hash & B_inv
        #pragma omp parallel for schedule(dynamic, 256)
        for (size_t i = 0; i < N; ++i) {
            const uint8_t fl = m_soa.flags[i];
            if (!(fl & SPHParticleFlags::Active) || (fl & (SPHParticleFlags::IsFixed | SPHParticleFlags::IsRigid))) continue;

            const RealType xi = m_soa.x[i], yi = m_soa.y[i], zi = m_soa.z[i];
            const RealType vxi = m_soa.vx[i], vyi = m_soa.vy[i], vzi = m_soa.vz[i];
            const RealType hi = m_soa.h[i];
            const RealType R_i = TWO * hi;
            const bool i_intact = (m_soa.damage[i] < static_cast<RealType>(0.999));
            const int32_t cgrp_i = m_soa.contact_group[i];

            int mx_min = 0, mx_max = 0, my_min = 0, my_max = 0, mz_min = 0, mz_max = 0;
            if (isReflectingWallBC(m_bcs[0]) && (xi - wall_pos[0]) < R_i && (xi >= wall_pos[0])) mx_min = -1;
            if (isReflectingWallBC(m_bcs[1]) && (wall_pos[1] - xi) < R_i && (xi <= wall_pos[1])) mx_max = +1;
            if (isReflectingWallBC(m_bcs[2]) && (yi - wall_pos[2]) < R_i && (yi >= wall_pos[2])) my_min = -1;
            if (isReflectingWallBC(m_bcs[3]) && (wall_pos[3] - yi) < R_i && (yi <= wall_pos[3])) my_max = +1;
            if (isReflectingWallBC(m_bcs[4]) && (zi - wall_pos[4]) < R_i && (zi >= wall_pos[4])) mz_min = -1;
            if (isReflectingWallBC(m_bcs[5]) && (wall_pos[5] - zi) < R_i && (zi <= wall_pos[5])) mz_max = +1;
            const bool near_wall = (mx_min != 0 || mx_max != 0 || my_min != 0 || my_max != 0 || mz_min != 0 || mz_max != 0);

            RealType Lv_raw[9] = {ZERO, ZERO, ZERO, ZERO, ZERO, ZERO, ZERO, ZERO, ZERO};
            auto accum_vel = [&](RealType xj, RealType yj, RealType zj,
                                 RealType vxj, RealType vyj, RealType vzj, RealType Vj) {
                const RealType dx = xj - xi;
                const RealType dy = yj - yi;
                const RealType dz = zj - zi;
                const RealType r2 = dx * dx + dy * dy + dz * dz;
                if (r2 >= R_i * R_i || r2 <= static_cast<RealType>(1.0e-30)) return;
                const RealType r = std::sqrt(r2);
                RealType Wi, dWdri, inv_r_abs_dWi, dWdhi;
                SPH3DMath::evalKernel3D(r, hi, m_cfg.kernel_type, Wi, dWdri, inv_r_abs_dWi, dWdhi);
                const RealType VgWx = Vj * inv_r_abs_dWi * dx;
                const RealType VgWy = Vj * inv_r_abs_dWi * dy;
                const RealType VgWz = Vj * inv_r_abs_dWi * dz;
                const RealType dvx = vxj - vxi;
                const RealType dvy = vyj - vyi;
                const RealType dvz = vzj - vzi;
                Lv_raw[0] += dvx * VgWx; Lv_raw[1] += dvx * VgWy; Lv_raw[2] += dvx * VgWz;
                Lv_raw[3] += dvy * VgWx; Lv_raw[4] += dvy * VgWy; Lv_raw[5] += dvy * VgWz;
                Lv_raw[6] += dvz * VgWx; Lv_raw[7] += dvz * VgWy; Lv_raw[8] += dvz * VgWz;
            };

            for (uint8_t lv = 0; lv < 3; ++lv) {
                if (m_level_count[lv] == 0u) continue;
                const RealType csize = SPH3DMath::levelCellSize(lv, m_h_base, m_h_max_cur);
                const RealType inv_c = ONE / csize;
                const int32_t c_min_x = static_cast<int32_t>(std::floor((xi - R_i) * inv_c));
                const int32_t c_max_x = static_cast<int32_t>(std::floor((xi + R_i) * inv_c));
                const int32_t c_min_y = static_cast<int32_t>(std::floor((yi - R_i) * inv_c));
                const int32_t c_max_y = static_cast<int32_t>(std::floor((yi + R_i) * inv_c));
                const int32_t c_min_z = static_cast<int32_t>(std::floor((zi - R_i) * inv_c));
                const int32_t c_max_z = static_cast<int32_t>(std::floor((zi + R_i) * inv_c));

                for (int32_t cz = c_min_z; cz <= c_max_z; ++cz) {
                    for (int32_t cy = c_min_y; cy <= c_max_y; ++cy) {
                        for (int32_t cx = c_min_x; cx <= c_max_x; ++cx) {
                            const uint32_t slot = SPH3DMath::hashCell3D(cx, cy, cz, m_hash_mask);
                            for (int32_t j = m_cell_head[lv][slot]; j >= 0; j = m_particle_next[j]) {
                                if (m_cell_ix[j] != cx || m_cell_iy[j] != cy || m_cell_iz[j] != cz) continue;
                                const bool same_cont = (m_soa.contact_group[j] == cgrp_i) &&
                                                       (!i_intact || m_soa.damage[j] < static_cast<RealType>(0.999));
                                if (!same_cont) continue;

                                if (static_cast<size_t>(j) != i) {
                                    accum_vel(m_soa.x[j], m_soa.y[j], m_soa.z[j],
                                              m_soa.vx[j], m_soa.vy[j], m_soa.vz[j], m_soa.vol[j]);
                                }
                                if (near_wall) {
                                    for (int mx = mx_min; mx <= mx_max; ++mx) {
                                        for (int my = my_min; my <= my_max; ++my) {
                                            for (int mz = mz_min; mz <= mz_max; ++mz) {
                                                if (mx == 0 && my == 0 && mz == 0) continue;
                                                RealType x_m = m_soa.x[j], y_m = m_soa.y[j], z_m = m_soa.z[j];
                                                RealType vx_m = m_soa.vx[j], vy_m = m_soa.vy[j], vz_m = m_soa.vz[j];
                                                if (mx != 0) {
                                                    const int f = (mx < 0) ? 0 : 1;
                                                    x_m = TWO * wall_pos[f] - x_m; vx_m = -vx_m;
                                                    if (m_bcs[f] == MPMBoundaryCondition3D::Sticky) { vy_m = -vy_m; vz_m = -vz_m; }
                                                }
                                                if (my != 0) {
                                                    const int f = (my < 0) ? 2 : 3;
                                                    y_m = TWO * wall_pos[f] - y_m; vy_m = -vy_m;
                                                    if (m_bcs[f] == MPMBoundaryCondition3D::Sticky) { vx_m = -vx_m; vz_m = -vz_m; }
                                                }
                                                if (mz != 0) {
                                                    const int f = (mz < 0) ? 4 : 5;
                                                    z_m = TWO * wall_pos[f] - z_m; vz_m = -vz_m;
                                                    if (m_bcs[f] == MPMBoundaryCondition3D::Sticky) { vx_m = -vx_m; vy_m = -vy_m; }
                                                }
                                                accum_vel(x_m, y_m, z_m, vx_m, vy_m, vz_m, m_soa.vol[j]);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }

            RealType B[6];
            for (int k = 0; k < 6; ++k) B[k] = m_soa.B_inv[i * 6 + k];
            if (m_soa.nbr_count[i] < static_cast<RealType>(6.0)) {
                for (int k = 0; k < 9; ++k) m_soa.L_vel[i * 9 + k] = ZERO;
            } else {
                for (int r = 0; r < 3; ++r) {
                    SPH3DMath::mulSym3x3Vec(B, Lv_raw[r * 3 + 0], Lv_raw[r * 3 + 1], Lv_raw[r * 3 + 2],
                                            m_soa.L_vel[i * 9 + r * 3 + 0],
                                            m_soa.L_vel[i * 9 + r * 3 + 1],
                                            m_soa.L_vel[i * 9 + r * 3 + 2]);
                }
            }
            const int oid_i = m_soa.object_id[i];
            const MaterialTable3D& mat_i = m_material_tables[oid_i];
            const bool is_solid_i = (mat_i.material_model != MPMMaterialModel::IdealGas &&
                                     mat_i.material_model != MPMMaterialModel::TaitWater &&
                                     !(isEnergeticModel(mat_i.material_model) && m_soa.lambda[i] > static_cast<RealType>(0.5)));
            const SPHALEMode eff_ale = (m_soa.ale_mode[i] != static_cast<int8_t>(SPHALEMode::Inherit))
                                     ? static_cast<SPHALEMode>(m_soa.ale_mode[i]) : m_cfg.ale_mode;
            m_soa.div_v0[i] = (eff_ale == SPHALEMode::Eulerian)
                ? ZERO
                : (is_solid_i
                    ? (m_soa.L_vel[i * 9 + 0] + m_soa.L_vel[i * 9 + 4] + m_soa.L_vel[i * 9 + 8])
                    : (Lv_raw[0] + Lv_raw[4] + Lv_raw[8]));
        }

        // 4. Staggered Volume/Density, Constitutive Stress Update, Adaptive h, and Position Drift
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < N; ++i) {
            const uint8_t fl = m_soa.flags[i];
            if (!(fl & SPHParticleFlags::Active) || (fl & SPHParticleFlags::IsFixed)) continue;
            if (fl & SPHParticleFlags::IsRigid) {
                m_soa.x[i] += m_soa.vx[i] * dt;
                m_soa.y[i] += m_soa.vy[i] * dt;
                m_soa.z[i] += m_soa.vz[i] * dt;
                continue;
            }

            const int oid = m_soa.object_id[i];
            const MaterialTable3D& mat_i = m_material_tables[oid];
            const bool is_solid_i = (mat_i.material_model != MPMMaterialModel::IdealGas &&
                                     mat_i.material_model != MPMMaterialModel::TaitWater &&
                                     !(isEnergeticModel(mat_i.material_model) && m_soa.lambda[i] > static_cast<RealType>(0.5)));
            const RealType div0 = std::clamp(m_soa.div_v0[i] * dt, static_cast<RealType>(-0.45), static_cast<RealType>(0.45));
            RealType vol_new = std::max(static_cast<RealType>(1.0e-24), m_soa.vol[i] * std::exp(div0));
            const RealType h_min_eff = is_solid_i
                ? std::max(static_cast<RealType>(m_cfg.h_min_ratio), static_cast<RealType>(0.50))
                : static_cast<RealType>(m_cfg.h_min_ratio);
            const RealType h_max_eff = is_solid_i
                ? std::min(static_cast<RealType>(m_cfg.h_max_ratio), static_cast<RealType>(1.35))
                : static_cast<RealType>(m_cfg.h_max_ratio);
            const RealType vol_min_h = std::max(static_cast<RealType>(1.0e-24), h_min_eff * h_min_eff * h_min_eff * m_soa.vol0[i]);
            const RealType vol_max_h = std::max(vol_min_h, h_max_eff * h_max_eff * h_max_eff * m_soa.vol0[i]);
            vol_new = std::clamp(vol_new, vol_min_h, vol_max_h);
            const bool is_failed_solid = is_solid_i && (m_soa.damage[i] >= static_cast<RealType>(0.999));
            if (is_failed_solid) {
                const RealType vol_floor = static_cast<RealType>(0.85) * m_soa.vol0[i];
                const RealType vol_ceil  = static_cast<RealType>(1.50) * m_soa.vol0[i];
                if (vol_new > vol_ceil)  vol_new = vol_ceil;
                if (vol_new < vol_floor) vol_new = vol_floor;
            }
            if (is_solid_i && m_soa.nbr_count[i] < static_cast<RealType>(6.0)) {
                const RealType relax = std::min(ONE, (m_soa.c_sound[i] * dt) / std::max(static_cast<RealType>(1.0e-12), m_soa.h[i]));
                vol_new += relax * (m_soa.vol0[i] - vol_new);
            }
            m_soa.vol[i] = vol_new;
            m_soa.rho[i] = std::max(static_cast<RealType>(1.0e-7), m_soa.mass[i] / vol_new);
            RealType L_loc[9];
            for (int k = 0; k < 9; ++k) L_loc[k] = m_soa.L_vel[i * 9 + k];
            SPH3DMath::updateConstitutivePoint3D<RealType>(
                m_material_tables[oid],
                dt,
                static_cast<RealType>(m_sim_time + 0.5 * dt_f),
                L_loc,
                m_soa.rho[i], m_soa.vol[i], m_soa.vol0[i], m_soa.weibull_factor[i],
                m_soa.p[i], m_soa.e[i], m_soa.temperature[i], m_soa.c_sound[i],
                m_soa.sxx[i], m_soa.syy[i], m_soa.szz[i], m_soa.sxy[i], m_soa.syz[i], m_soa.szx[i],
                m_soa.eps_p[i], m_soa.damage[i], m_soa.lambda[i], m_soa.t_arrival[i], m_soa.s_shock[i],
                m_soa.flags[i]
            );

            const RealType h_raw = m_soa.h0[i] * std::cbrt(vol_new / std::max(static_cast<RealType>(1.0e-24), m_soa.vol0[i]));
            const RealType h_max_cur_eff = is_failed_solid ? m_soa.h0[i] : (h_max_eff * m_soa.h0[i]);
            m_soa.h[i] = std::clamp(h_raw,
                                    h_min_eff * m_soa.h0[i],
                                    h_max_cur_eff);

            const SPHALEMode eff_ale = (m_soa.ale_mode[i] != static_cast<int8_t>(SPHALEMode::Inherit))
                                     ? static_cast<SPHALEMode>(m_soa.ale_mode[i]) : m_cfg.ale_mode;
            if (eff_ale != SPHALEMode::Eulerian) {
                m_soa.x[i] += m_soa.v0x[i] * dt;
                m_soa.y[i] += m_soa.v0y[i] * dt;
                m_soa.z[i] += m_soa.v0z[i] * dt;
            }
        }
        applyBoundaryTractionsAndObstacles(dt);
    } else {
        // SSP-RK2 or Shu-Osher SSP-RK3
        const size_t N = m_soa.count;
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < N; ++i) {
            m_rk_x0[i] = m_soa.x[i]; m_rk_y0[i] = m_soa.y[i]; m_rk_z0[i] = m_soa.z[i];
            m_rk_m0[i] = m_soa.mass[i];
            m_rk_vol0_stage[i] = m_soa.vol[i];
            m_rk_px0[i] = m_soa.mass[i] * m_soa.vx[i];
            m_rk_py0[i] = m_soa.mass[i] * m_soa.vy[i];
            m_rk_pz0[i] = m_soa.mass[i] * m_soa.vz[i];
            m_rk_Etot0[i] = m_soa.mass[i] * (m_soa.e[i] + HALF * (m_soa.vx[i]*m_soa.vx[i] + m_soa.vy[i]*m_soa.vy[i] + m_soa.vz[i]*m_soa.vz[i]));
        }

        // Stage 1
        buildSpatialHash3Level();
        computeRenormalizationAndGradients();
        computeTransportVelocityALE(dt);
        computePairwiseForcesAndRates(dt);
        advance_conservative_stage(ZERO, ONE, dt, false);
        applyBoundaryTractionsAndObstacles(dt);

        if (m_cfg.time_integrator == SPHTimeIntegrator::SSPRK2) {
            // Stage 2: U^(n+1) = 1/2 U^n + 1/2 (U^(1) + dt L(U^(1)))
            buildSpatialHash3Level();
            computeRenormalizationAndGradients();
            computeTransportVelocityALE(dt);
            computePairwiseForcesAndRates(dt);
            advance_conservative_stage(HALF, HALF, dt, true);
            applyBoundaryTractionsAndObstacles(HALF * dt);
        } else {
            // SSP-RK3 Stage 2: U^(2) = 3/4 U^n + 1/4 (U^(1) + dt L(U^(1)))
            buildSpatialHash3Level();
            computeRenormalizationAndGradients();
            computeTransportVelocityALE(dt);
            computePairwiseForcesAndRates(dt);
            advance_conservative_stage(static_cast<RealType>(0.75), static_cast<RealType>(0.25), dt, true);
            applyBoundaryTractionsAndObstacles(static_cast<RealType>(0.25) * dt);

            // SSP-RK3 Stage 3: U^(n+1) = 1/3 U^n + 2/3 (U^(2) + dt L(U^(2)))
            buildSpatialHash3Level();
            computeRenormalizationAndGradients();
            computeTransportVelocityALE(dt);
            computePairwiseForcesAndRates(dt);
            advance_conservative_stage(static_cast<RealType>(1.0 / 3.0), static_cast<RealType>(2.0 / 3.0), dt, true);
            applyBoundaryTractionsAndObstacles(static_cast<RealType>(2.0 / 3.0) * dt);
        }
    }

    resolveKinematicSolidContact(dt);

    if (m_cfg.enable_gas_splitting) {
        performGasParticleSplitting();
    }

    m_sim_time += static_cast<double>(dt_f);
    m_step_count++;
    refreshDiagnostics();
}

// ============================================================================
// Diagnostics, Virtual Gauges, Slices, BlastPost VTK & Conservation Audit
// ============================================================================

template <typename RealType>
void SPHSolver3D<RealType>::refreshDiagnostics() {
    const size_t N = m_soa.count;
    size_t act = 0, ero = 0;
    double nbr_sum = 0.0;
    float max_hr = 1.0f;

    #pragma omp parallel for reduction(+:act,ero,nbr_sum) reduction(max:max_hr) schedule(static)
    for (size_t i = 0; i < N; ++i) {
        if (m_soa.flags[i] & SPHParticleFlags::Active) {
            act++;
            nbr_sum += static_cast<double>(m_soa.nbr_count[i]);
            const float hr = static_cast<float>(m_soa.h[i] / std::max(static_cast<RealType>(1.0e-12), m_soa.h0[i]));
            if (hr > max_hr) max_hr = hr;
        } else {
            ero++;
        }
    }
    m_active_count = act;
    m_eroded_count = ero;
    m_avg_neighbors = (act > 0) ? static_cast<float>(nbr_sum / static_cast<double>(act)) : 0.0f;
    m_max_h_ratio = max_hr;
}

template <typename RealType>
SPHGaugeSample3D SPHSolver3D<RealType>::sampleGauge3D(double gx, double gy, double gz) const {
    SPHGaugeSample3D res{};
    if (!m_initialized || m_soa.count == 0) return res;

    const RealType px = static_cast<RealType>(gx);
    const RealType py = static_cast<RealType>(gy);
    const RealType pz = static_cast<RealType>(gz);
    const RealType TWO = static_cast<RealType>(2.0);
    const RealType ONE = static_cast<RealType>(1.0);

    double w_sum = 0.0;
    for (uint8_t lv = 0; lv < 3; ++lv) {
        const RealType csize = SPH3DMath::levelCellSize(lv, m_h_base, m_h_max_cur);
        const RealType inv_c = ONE / csize;
        const RealType R_q = TWO * (lv == 0 ? TWO * m_h_base : (lv == 1 ? static_cast<RealType>(8.0) * m_h_base : m_h_max_cur));
        const int32_t x0 = static_cast<int32_t>(std::floor((px - R_q) * inv_c));
        const int32_t x1 = static_cast<int32_t>(std::floor((px + R_q) * inv_c));
        const int32_t y0 = static_cast<int32_t>(std::floor((py - R_q) * inv_c));
        const int32_t y1 = static_cast<int32_t>(std::floor((py + R_q) * inv_c));
        const int32_t z0 = static_cast<int32_t>(std::floor((pz - R_q) * inv_c));
        const int32_t z1 = static_cast<int32_t>(std::floor((pz + R_q) * inv_c));

        for (int32_t cz = z0; cz <= z1; ++cz) {
            for (int32_t cy = y0; cy <= y1; ++cy) {
                for (int32_t cx = x0; cx <= x1; ++cx) {
                    const uint32_t slot = SPH3DMath::hashCell3D(cx, cy, cz, m_hash_mask);
                    for (int32_t j = m_cell_head[lv][slot]; j >= 0; j = m_particle_next[j]) {
                        if (m_cell_ix[j] != cx || m_cell_iy[j] != cy || m_cell_iz[j] != cz) continue;
                        const RealType dx = px - m_soa.x[j];
                        const RealType dy = py - m_soa.y[j];
                        const RealType dz = pz - m_soa.z[j];
                        const RealType hj = m_soa.h[j];
                        const RealType r2 = dx*dx + dy*dy + dz*dz;
                        if (r2 >= (TWO * hj) * (TWO * hj)) continue;
                        const RealType r = std::sqrt(r2);
                        RealType Wj, dWdr, inv_r, dWdh;
                        SPH3DMath::evalKernel3D(r, hj, m_cfg.kernel_type, Wj, dWdr, inv_r, dWdh);
                        const double vw = static_cast<double>(m_soa.vol[j] * Wj);
                        if (vw <= 0.0) continue;

                        const double sxx = static_cast<double>(m_soa.sxx[j]);
                        const double syy = static_cast<double>(m_soa.syy[j]);
                        const double szz = static_cast<double>(m_soa.szz[j]);
                        const double sxy = static_cast<double>(m_soa.sxy[j]);
                        const double syz = static_cast<double>(m_soa.syz[j]);
                        const double szx = static_cast<double>(m_soa.szx[j]);
                        const double vm = std::sqrt(1.5 * (sxx*sxx + syy*syy + szz*szz + 2.0*(sxy*sxy + syz*syz + szx*szx)));

                        w_sum += vw;
                        res.pressure        += vw * static_cast<double>(m_soa.p[j]);
                        res.density         += vw * static_cast<double>(m_soa.rho[j]);
                        res.vx              += vw * static_cast<double>(m_soa.vx[j]);
                        res.vy              += vw * static_cast<double>(m_soa.vy[j]);
                        res.vz              += vw * static_cast<double>(m_soa.vz[j]);
                        res.von_mises       += vw * vm;
                        res.plastic_strain  += vw * static_cast<double>(m_soa.eps_p[j]);
                        res.damage          += vw * static_cast<double>(m_soa.damage[j]);
                        res.temperature     += vw * static_cast<double>(m_soa.temperature[j]);
                        res.internal_energy += vw * static_cast<double>(m_soa.e[j]);
                    }
                }
            }
        }
    }

    if (w_sum > 1.0e-12) {
        const double inv_w = 1.0 / w_sum;
        res.pressure        *= inv_w;
        res.density         *= inv_w;
        res.vx              *= inv_w;
        res.vy              *= inv_w;
        res.vz              *= inv_w;
        res.von_mises       *= inv_w;
        res.plastic_strain  *= inv_w;
        res.damage          *= inv_w;
        res.temperature     *= inv_w;
        res.internal_energy *= inv_w;
        res.valid = true;
    }
    return res;
}

template <typename RealType>
void SPHSolver3D<RealType>::extractSlice3D(
    const std::string& axis, double offset, int res_u, int res_v,
    std::vector<float>& out_p, std::vector<float>& out_rho,
    std::vector<float>& out_vel, std::vector<float>& out_vm,
    std::vector<float>& out_dmg
) const {
    const int nu = std::max(2, res_u);
    const int nv = std::max(2, res_v);
    const size_t total = static_cast<size_t>(nu) * static_cast<size_t>(nv);
    out_p.assign(total, 0.0f);
    out_rho.assign(total, 0.0f);
    out_vel.assign(total, 0.0f);
    out_vm.assign(total, 0.0f);
    out_dmg.assign(total, 0.0f);

    const double x0 = getXMin(), x1 = getXMax();
    const double y0 = getYMin(), y1 = getYMax();
    const double z0 = getZMin(), z1 = getZMax();

    #pragma omp parallel for collapse(2) schedule(dynamic, 16)
    for (int iv = 0; iv < nv; ++iv) {
        for (int iu = 0; iu < nu; ++iu) {
            const double fu = (iu + 0.5) / static_cast<double>(nu);
            const double fv = (iv + 0.5) / static_cast<double>(nv);
            double gx = 0.0, gy = 0.0, gz = 0.0;
            if (axis == "xz") {
                gx = x0 + fu * (x1 - x0);
                gy = offset;
                gz = z0 + fv * (z1 - z0);
            } else if (axis == "yz") {
                gx = offset;
                gy = y0 + fu * (y1 - y0);
                gz = z0 + fv * (z1 - z0);
            } else {
                gx = x0 + fu * (x1 - x0);
                gy = y0 + fv * (y1 - y0);
                gz = offset;
            }
            const SPHGaugeSample3D s = sampleGauge3D(gx, gy, gz);
            const size_t idx = static_cast<size_t>(iv) * static_cast<size_t>(nu) + static_cast<size_t>(iu);
            if (s.valid) {
                out_p[idx]   = static_cast<float>(s.pressure);
                out_rho[idx] = static_cast<float>(s.density);
                out_vel[idx] = static_cast<float>(std::sqrt(s.vx*s.vx + s.vy*s.vy + s.vz*s.vz));
                out_vm[idx]  = static_cast<float>(s.von_mises);
                out_dmg[idx] = static_cast<float>(s.damage);
            }
        }
    }
}

template <typename RealType>
MPMVTKSnapshot3D SPHSolver3D<RealType>::extractVTKSnapshot(
    bool has_vel, bool has_stress, bool has_strain,
    bool has_damage, bool has_temp, bool has_pressure,
    bool has_material_id, bool has_object_id,
    bool has_particle_density,
    const MPMVTKDiagFlags& diag
) const {
    MPMVTKSnapshot3D snap{};
    snap.has_vel = has_vel;
    snap.has_stress = has_stress;
    snap.has_strain = has_strain;
    snap.has_damage = has_damage;
    snap.has_temp = has_temp;
    snap.has_pressure = has_pressure;
    snap.has_material_id = has_material_id;
    snap.has_object_id = has_object_id;
    snap.has_particle_density = has_particle_density;
    snap.has_failed = diag.failed;
    snap.has_melted = diag.melted;
    snap.has_jacobian = diag.jacobian;

    size_t act = 0;
    for (size_t i = 0; i < m_soa.count; ++i) {
        if (m_soa.flags[i] & SPHParticleFlags::Active) act++;
    }
    snap.num_particles = static_cast<int>(act);
    snap.points.resize(act * 3ULL);
    if (has_vel) snap.vel.resize(act * 3ULL);
    if (has_stress) snap.von_mises.resize(act);
    if (has_pressure) snap.pressure.resize(act);
    if (has_strain) snap.ep_bar.resize(act);
    if (has_damage) snap.damage.resize(act);
    if (has_temp) snap.temp.resize(act);
    if (has_object_id) snap.obj_id.resize(act);
    if (has_material_id) snap.material_id.resize(act);
    if (has_particle_density) snap.particle_density.resize(act);
    if (diag.failed) snap.failed_flag.resize(act);
    if (diag.melted) snap.melted_flag.resize(act);
    if (diag.jacobian) snap.jacobian.resize(act);

    size_t k = 0;
    for (size_t i = 0; i < m_soa.count; ++i) {
        if (!(m_soa.flags[i] & SPHParticleFlags::Active)) continue;
        snap.points[k * 3 + 0] = static_cast<float>(m_soa.x[i]);
        snap.points[k * 3 + 1] = static_cast<float>(m_soa.y[i]);
        snap.points[k * 3 + 2] = static_cast<float>(m_soa.z[i]);
        if (has_vel) {
            snap.vel[k * 3 + 0] = static_cast<float>(m_soa.vx[i]);
            snap.vel[k * 3 + 1] = static_cast<float>(m_soa.vy[i]);
            snap.vel[k * 3 + 2] = static_cast<float>(m_soa.vz[i]);
        }
        if (has_stress) {
            const double sxx = static_cast<double>(m_soa.sxx[i]);
            const double syy = static_cast<double>(m_soa.syy[i]);
            const double szz = static_cast<double>(m_soa.szz[i]);
            const double sxy = static_cast<double>(m_soa.sxy[i]);
            const double syz = static_cast<double>(m_soa.syz[i]);
            const double szx = static_cast<double>(m_soa.szx[i]);
            snap.von_mises[k] = static_cast<float>(std::sqrt(1.5 * (sxx*sxx + syy*syy + szz*szz + 2.0*(sxy*sxy + syz*syz + szx*szx))));
        }
        if (has_pressure) snap.pressure[k] = static_cast<float>(m_soa.p[i]);
        if (has_strain)   snap.ep_bar[k]   = static_cast<float>(m_soa.eps_p[i]);
        if (has_damage)   snap.damage[k]   = static_cast<float>(m_soa.damage[i]);
        if (has_temp)     snap.temp[k]     = static_cast<float>(m_soa.temperature[i]);
        if (has_object_id) snap.obj_id[k]  = static_cast<uint8_t>(std::clamp(m_soa.object_id[i], 0, 255));
        if (has_material_id) snap.material_id[k] = static_cast<uint8_t>(std::clamp(m_soa.contact_group[i], 0, 255));
        if (has_particle_density) {
            snap.particle_density[k] = static_cast<uint8_t>(std::clamp(static_cast<int>(m_soa.nbr_count[i]), 0, 255));
        }
        if (diag.failed) {
            snap.failed_flag[k] = ((m_soa.flags[i] & SPHParticleFlags::Failed) || m_soa.damage[i] >= static_cast<RealType>(0.99)) ? 1u : 0u;
        }
        if (diag.melted) {
            const int oid = m_soa.object_id[i];
            const auto& mt = m_material_tables[oid];
            snap.melted_flag[k] = (mt.T_melt > mt.T_room && static_cast<float>(m_soa.temperature[i]) >= mt.T_melt) ? 1u : 0u;
        }
        if (diag.jacobian) {
            snap.jacobian[k] = static_cast<float>(m_soa.vol[i] / std::max(static_cast<RealType>(1.0e-24), m_soa.vol0[i]));
        }
        k++;
    }
    return snap;
}

template <typename RealType>
void SPHSolver3D<RealType>::exportViewportParticles(std::vector<MPMParticle3D>& out_particles, int stride) const {
    const int st = std::max(1, stride);
    out_particles.clear();
    out_particles.reserve((m_soa.count + st - 1) / st);

    auto stable_keep = [](uint32_t id, int s) -> bool {
        if (s <= 1) return true;
        uint32_t h = id * 0x9E3779B1u;
        h ^= (h >> 16);
        return (h % static_cast<uint32_t>(s)) == 0u;
    };

    for (size_t i = 0; i < m_soa.count; ++i) {
        if (!(m_soa.flags[i] & SPHParticleFlags::Active)) continue;
        if (!stable_keep(m_soa.uid[i], st)) continue;
        MPMParticle3D p{};
        p.x[0] = static_cast<float>(m_soa.x[i]);
        p.x[1] = static_cast<float>(m_soa.y[i]);
        p.x[2] = static_cast<float>(m_soa.z[i]);
        p.v[0] = static_cast<float>(m_soa.vx[i]);
        p.v[1] = static_cast<float>(m_soa.vy[i]);
        p.v[2] = static_cast<float>(m_soa.vz[i]);
        p.m    = static_cast<float>(m_soa.mass[i]);
        p.V0   = static_cast<float>(m_soa.vol0[i]);
        p.V    = static_cast<float>(m_soa.vol[i]);
        p.rho  = static_cast<float>(m_soa.rho[i]);
        p.J    = (p.V0 > 1.0e-24f) ? (p.V / p.V0) : 1.0f;
        p.e_int = static_cast<float>(m_soa.e[i]);
        p.temperature = static_cast<float>(m_soa.temperature[i]);

        const float pr = static_cast<float>(m_soa.p[i]);
        p.sigma.data[0] = static_cast<float>(m_soa.sxx[i]) - pr;
        p.sigma.data[1] = static_cast<float>(m_soa.syy[i]) - pr;
        p.sigma.data[2] = static_cast<float>(m_soa.szz[i]) - pr;
        p.sigma.data[3] = static_cast<float>(m_soa.sxy[i]);
        p.sigma.data[4] = static_cast<float>(m_soa.syz[i]);
        p.sigma.data[5] = static_cast<float>(m_soa.szx[i]);

        p.ep_bar = static_cast<float>(m_soa.eps_p[i]);
        p.damage = static_cast<float>(m_soa.damage[i]);
        p.lambda = static_cast<float>(m_soa.lambda[i]);
        p.t_arrival = static_cast<float>(m_soa.t_arrival[i]);
        p.has_failed = (m_soa.flags[i] & SPHParticleFlags::Failed) != 0;
        p.contact_radius = static_cast<float>(m_soa.h[i]) * 0.5f;
        p.object_id = m_soa.object_id[i];
        p.material_id = m_soa.contact_group[i];
        out_particles.push_back(p);
    }
}

template <typename RealType>
void SPHSolver3D<RealType>::extractTelemetryToHost(std::vector<float>& out_particles, int stride) const {
    out_particles.clear();
    const size_t N = m_soa.count;
    if (N == 0) return;

    constexpr size_t kMaxDefaultVisualParticles = 500000;
    size_t st = static_cast<size_t>(std::max(1, stride));
    if (st == 1 && N > kMaxDefaultVisualParticles) {
        st = (N + kMaxDefaultVisualParticles - 1) / kMaxDefaultVisualParticles;
    }
    out_particles.reserve(((N + st - 1) / st) * 8ULL);

    auto packHalf = [](float val) -> uint16_t {
        uint32_t x = 0;
        std::memcpy(&x, &val, sizeof(float));
        uint32_t sign = (x >> 16) & 0x8000u;
        int exp = static_cast<int>((x >> 23) & 0xFFu) - 127 + 15;
        uint32_t mant = x & 0x007FFFFFu;
        if (exp <= 0) return static_cast<uint16_t>(sign);
        if (exp == 0xFF - 127 + 15) return static_cast<uint16_t>(sign | 0x7C00u | (mant ? 0x0200u : 0u));
        if (exp > 30) return static_cast<uint16_t>(sign | 0x7BFFu);
        return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13));
    };
    auto bitsToFloat = [](uint32_t u) -> float {
        float f = 0.0f;
        std::memcpy(&f, &u, sizeof(float));
        return f;
    };
    auto stable_keep = [](uint32_t id, size_t s) -> bool {
        if (s <= 1) return true;
        uint32_t h = id * 0x9E3779B1u;
        h ^= (h >> 16);
        return (h % static_cast<uint32_t>(s)) == 0u;
    };

    for (size_t i = 0; i < N; ++i) {
        if (!(m_soa.flags[i] & SPHParticleFlags::Active)) continue;
        if (!stable_keep(m_soa.uid[i], st)) continue;

        const float pr = static_cast<float>(m_soa.p[i]);
        const float s00 = static_cast<float>(m_soa.sxx[i]) - pr;
        const float s11 = static_cast<float>(m_soa.syy[i]) - pr;
        const float s22 = static_cast<float>(m_soa.szz[i]) - pr;
        const float s01 = static_cast<float>(m_soa.sxy[i]);
        const float s12 = static_cast<float>(m_soa.syz[i]);
        const float s02 = static_cast<float>(m_soa.szx[i]);
        const float diff_xy = s00 - s11, diff_yz = s11 - s22, diff_zx = s22 - s00;
        const float vm = std::sqrt(std::max(0.0f,
            0.5f * (diff_xy * diff_xy + diff_yz * diff_yz + diff_zx * diff_zx) +
            3.0f * (s01 * s01 + s12 * s12 + s02 * s02)));
        const float vx = static_cast<float>(m_soa.vx[i]);
        const float vy = static_cast<float>(m_soa.vy[i]);
        const float vz = static_cast<float>(m_soa.vz[i]);
        const float speed = std::sqrt(vx * vx + vy * vy + vz * vz);

        const int oid = m_soa.object_id[i];
        float den = 7850.0f;
        float ep_or_lam = static_cast<float>(m_soa.eps_p[i]);
        if (oid >= 0 && oid < static_cast<int>(m_material_tables.size())) {
            const auto& mt = m_material_tables[oid];
            den = mt.density;
            if (isEnergeticModel(mt.material_model)) ep_or_lam = static_cast<float>(m_soa.lambda[i]);
        }

        const uint32_t word6 = static_cast<uint32_t>(packHalf(ep_or_lam)) | (static_cast<uint32_t>(packHalf(den)) << 16);
        const float dmg = std::clamp(static_cast<float>(m_soa.damage[i]), 0.0f, 1.0f);
        const uint32_t dmg_u8 = static_cast<uint32_t>(std::lround(dmg * 255.0f)) & 0xFFu;
        const uint32_t obj_u7 = static_cast<uint32_t>(std::max(0, oid)) & 0x7Fu;
        const uint32_t fail_u1 = (m_soa.flags[i] & SPHParticleFlags::Failed) ? 0x80u : 0x00u;
        const uint32_t clus_u16 = static_cast<uint32_t>(std::max(0, m_soa.contact_group[i])) & 0xFFFFu;
        const uint32_t word7 = dmg_u8 | ((obj_u7 | fail_u1) << 8) | (clus_u16 << 16);

        out_particles.push_back(static_cast<float>(m_soa.x[i]));
        out_particles.push_back(static_cast<float>(m_soa.y[i]));
        out_particles.push_back(static_cast<float>(m_soa.z[i]));
        out_particles.push_back(vm);
        out_particles.push_back(pr);
        out_particles.push_back(speed);
        out_particles.push_back(bitsToFloat(word6));
        out_particles.push_back(bitsToFloat(word7));
    }
}

template <typename RealType>
void SPHSolver3D<RealType>::computeConservationTotals(double& total_mass, double mom[3], double& e_kin, double& e_int) const {
    double m_sum = 0.0, px = 0.0, py = 0.0, pz = 0.0, ek = 0.0, ei = 0.0;
    const size_t N = m_soa.count;
    #pragma omp parallel for reduction(+:m_sum,px,py,pz,ek,ei) schedule(static)
    for (size_t i = 0; i < N; ++i) {
        if (!(m_soa.flags[i] & SPHParticleFlags::Active)) continue;
        const double mi = static_cast<double>(m_soa.mass[i]);
        const double u  = static_cast<double>(m_soa.vx[i]);
        const double v  = static_cast<double>(m_soa.vy[i]);
        const double w  = static_cast<double>(m_soa.vz[i]);
        m_sum += mi;
        px += mi * u;
        py += mi * v;
        pz += mi * w;
        ek += 0.5 * mi * (u*u + v*v + w*w);
        ei += mi * static_cast<double>(m_soa.e[i]);
    }
    total_mass = m_sum;
    mom[0] = px; mom[1] = py; mom[2] = pz;
    e_kin = ek;
    e_int = ei;
}

// Explicit template instantiations for FP32 and FP64
template class SPHSolver3D<float>;
template class SPHSolver3D<double>;

} // namespace Blast

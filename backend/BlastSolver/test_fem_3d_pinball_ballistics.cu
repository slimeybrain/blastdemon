#include "fem_solver_3d.hpp"
#include "fem_solver_3d_cuda.hpp"
#include "VTKWriter.hpp"
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <vector>

using namespace Blast;

static MaterialTable3D makeElasticSteel() {
    MaterialTable3D mat{};
    mat.material_model = MPMMaterialModel::LinearElastic;
    mat.density = 7850.0f;
    mat.youngs_modulus = 200.0e9f;
    mat.poissons_ratio = 0.30f;
    mat.yield_stress = 800.0e6f;
    mat.enable_strain_erosion = false;
    mat.enable_timestep_erosion = false;
    mat.enable_damage_erosion = false;
    mat.enable_stress_erosion = false;
    return mat;
}

static MaterialTable3D makeDuctileArmorSteel() {
    MaterialTable3D mat{};
    mat.material_model = MPMMaterialModel::JohnsonCookMieGruneisen;
    mat.density = 7850.0f;
    mat.youngs_modulus = 200.0e9f;
    mat.poissons_ratio = 0.30f;
    mat.yield_stress = 500.0e6f;
    mat.jc_A = 500.0e6f;
    mat.jc_B = 400.0e6f;
    mat.jc_n = 0.26f;
    mat.jc_C = 0.014f;
    mat.jc_m = 1.03f;
    mat.jc_d1 = 0.05f;
    mat.jc_d2 = 0.80f;
    mat.jc_d3 = -1.5f;
    mat.jc_d4 = 0.0f;
    mat.jc_d5 = 0.0f;
    mat.T_melt = 1793.0f;
    mat.T_room = 293.0f;
    mat.Cp = 477.0f;
    mat.mg_c0 = 4569.0f;
    mat.mg_s = 1.49f;
    mat.mg_gamma0 = 2.17f;
    mat.enable_timestep_erosion = true;
    mat.timestep_erosion_factor = 0.15f;
    mat.min_volume_ratio = 0.05f;
    mat.enable_damage_erosion = true;
    mat.max_damage = 0.99f;
    mat.enable_strain_erosion = false;
    mat.enable_stress_erosion = false;
    return mat;
}

static MaterialTable3D makeComp4HE() {
    MaterialTable3D mat{};
    mat.material_model = MPMMaterialModel::JWLProgrammedBurn;
    mat.density = 1601.0f;
    mat.youngs_modulus = 10.0e9f;
    mat.poissons_ratio = 0.30f;
    mat.jwl_A = 609.77e9f;
    mat.jwl_B = 12.95e9f;
    mat.jwl_R1 = 4.5f;
    mat.jwl_R2 = 1.4f;
    mat.jwl_omega = 0.25f;
    mat.detonation_energy = 9.0e9f;
    mat.det_vel = 8193.0f;
    mat.enable_timestep_erosion = true;
    mat.timestep_erosion_factor = 0.10f;
    mat.min_volume_ratio = 0.05f;
    mat.max_volume_ratio = 5.0f; // Must be auto-exempted to >= 50.0 for HE
    return mat;
}

// Test 1: Unbonded co-grid flush t = 0 equilibrium (Hex8 and Tet4)
static bool testCoGridFlushEquilibrium() {
    std::cout << "--- Test 1: Unbonded Co-Grid Flush t = 0 Equilibrium (Hex8 & Tet4) ---\n";
    MaterialTable3D steel = makeElasticSteel();

    // Hex8 co-grid touching at z = 0.04m
    {
        FEMSolver3D<double> solver;
        solver.initializeDomain(-1.0, 1.0, -1.0, 1.0, -1.0, 1.0);
        solver.setContactSearchMethod(FEMContactSearchMethod::ElementPinball);
        solver.setPinballRadiusScale(1.0);
        solver.addStructuredBoxMesh(4, 4, 4, 0.04, 0.04, 0.04, 0.0, 0.0, 0.0, steel, 0.0, 0.0, 0.0);
        solver.addStructuredBoxMesh(4, 4, 4, 0.04, 0.04, 0.04, 0.0, 0.0, 0.04, steel, 0.0, 0.0, 0.0);

        double max_f = 0.0;
        for (int s = 0; s < 20; ++s) {
            solver.stepWithDt(5.0e-7);
            for (const auto& n : solver.getNodes()) {
                double fm = std::sqrt(n.f_contact[0]*n.f_contact[0] + n.f_contact[1]*n.f_contact[1] + n.f_contact[2]*n.f_contact[2]);
                if (fm > max_f) max_f = fm;
            }
        }
        double max_v = solver.getMaxVelocity();
        std::cout << "  Hex8 Co-Grid Flush: max |f_contact| = " << max_f << " N, max |v| = " << max_v << " m/s\n";
        if (max_f > 1.0e-9 || max_v > 1.0e-9) {
            std::cerr << "[FAIL] Hex8 co-grid flush had spurious contact force or drift!\n";
            return false;
        }
    }

    // Tet4 co-grid touching at z = 0.03m
    {
        FEMSolver3D<double> solver;
        solver.initializeDomain(-1.0, 1.0, -1.0, 1.0, -1.0, 1.0);
        solver.setContactSearchMethod(FEMContactSearchMethod::ElementPinball);
        solver.setPinballRadiusScale(1.0);
        solver.addStructuredTetBoxMesh(3, 3, 3, 0.03, 0.03, 0.03, 0.0, 0.0, 0.0, steel, 0.0, 0.0, 0.0);
        solver.addStructuredTetBoxMesh(3, 3, 3, 0.03, 0.03, 0.03, 0.0, 0.0, 0.03, steel, 0.0, 0.0, 0.0);

        double max_f = 0.0;
        for (int s = 0; s < 20; ++s) {
            solver.stepWithDt(3.0e-7);
            for (const auto& n : solver.getNodes()) {
                double fm = std::sqrt(n.f_contact[0]*n.f_contact[0] + n.f_contact[1]*n.f_contact[1] + n.f_contact[2]*n.f_contact[2]);
                if (fm > max_f) max_f = fm;
            }
        }
        double max_v = solver.getMaxVelocity();
        std::cout << "  Tet4 Co-Grid Flush: max |f_contact| = " << max_f << " N, max |v| = " << max_v << " m/s\n";
        if (max_f > 1.0e-9) {
            std::cerr << "[FAIL] Tet4 co-grid flush had spurious contact force!\n";
            return false;
        }
    }
    std::cout << "  [PASS] Co-grid flush equilibrium verified.\n";
    return true;
}

// Test 2: Elastic Collision Momentum Conservation + Strict CPU vs GPU Parity
static bool testElasticCollisionAndCPUGPUParity() {
    std::cout << "--- Test 2: Elastic Collision Momentum Conservation & CPU/GPU Parity ---\n";
    MaterialTable3D steel = makeElasticSteel();

    auto setupSolver = [&](auto& solver) {
        solver.initializeDomain(-1.0, 1.0, -1.0, 1.0, -1.0, 1.0);
        solver.setContactSearchMethod(FEMContactSearchMethod::ElementPinball);
        solver.setPinballRadiusScale(1.0);
        solver.setContactDamping(0.0);
        solver.setFrictionCoefficients(0.0, 0.0);
        // Block A moving +50 m/s along Z, Block B stationary with 1 mm gap
        solver.addStructuredBoxMesh(3, 3, 3, 0.03, 0.03, 0.03, 0.0, 0.0, 0.0, steel, 0.0, 0.0, 50.0);
        solver.addStructuredBoxMesh(3, 3, 3, 0.03, 0.03, 0.03, 0.0, 0.0, 0.031, steel, 0.0, 0.0, 0.0);
    };

    FEMSolver3D<double> cpu_solver;
    FEMSolver3DCUDA<double> gpu_solver;
    setupSolver(cpu_solver);
    setupSolver(gpu_solver);
    gpu_solver.syncToDevice();

    auto computeTotalMomentumZ = [](const std::vector<FEMNode3D<double>>& nodes) {
        double pz = 0.0;
        for (const auto& n : nodes) pz += n.m * n.v[2];
        return pz;
    };

    double pz0 = computeTotalMomentumZ(cpu_solver.getNodes());
    const int n_steps = 120;
    const double dt = 4.0e-7;
    for (int s = 0; s < n_steps; ++s) {
        cpu_solver.stepWithDt(dt);
        gpu_solver.stepWithDt(dt);
    }
    gpu_solver.syncToHost();

    double pz_cpu = computeTotalMomentumZ(cpu_solver.getNodes());
    double pz_gpu = computeTotalMomentumZ(gpu_solver.getNodes());
    double rel_mom_cpu = std::abs(pz_cpu - pz0) / std::max(std::abs(pz0), 1.0e-15);
    double rel_mom_gpu = std::abs(pz_gpu - pz0) / std::max(std::abs(pz0), 1.0e-15);

    // Compare CPU vs GPU nodal positions and velocities across all nodes
    const auto& cpu_nodes = cpu_solver.getNodes();
    const auto& gpu_nodes = gpu_solver.getNodes();
    double max_pos_diff = 0.0;
    double max_vel_diff = 0.0;
    double com_z_A = 0.0, com_z_B = 0.0, mA = 0.0, mB = 0.0;
    size_t half_n = cpu_nodes.size() / 2;
    for (size_t i = 0; i < cpu_nodes.size(); ++i) {
        double dp = std::sqrt(
            std::pow(cpu_nodes[i].x[0] - gpu_nodes[i].x[0], 2) +
            std::pow(cpu_nodes[i].x[1] - gpu_nodes[i].x[1], 2) +
            std::pow(cpu_nodes[i].x[2] - gpu_nodes[i].x[2], 2));
        double dv = std::sqrt(
            std::pow(cpu_nodes[i].v[0] - gpu_nodes[i].v[0], 2) +
            std::pow(cpu_nodes[i].v[1] - gpu_nodes[i].v[1], 2) +
            std::pow(cpu_nodes[i].v[2] - gpu_nodes[i].v[2], 2));
        if (dp > max_pos_diff) max_pos_diff = dp;
        if (dv > max_vel_diff) max_vel_diff = dv;
        if (i < half_n) { com_z_A += cpu_nodes[i].m * cpu_nodes[i].x[2]; mA += cpu_nodes[i].m; }
        else { com_z_B += cpu_nodes[i].m * cpu_nodes[i].x[2]; mB += cpu_nodes[i].m; }
    }
    com_z_A /= mA;
    com_z_B /= mB;

    // Check momentum transfer to Block B (must be > 0, proving contact impulse transmitted!)
    double vz_B = 0.0;
    for (size_t i = half_n; i < cpu_nodes.size(); ++i) vz_B += cpu_nodes[i].m * cpu_nodes[i].v[2];
    vz_B /= mB;

    std::cout << "  Momentum rel err: CPU = " << rel_mom_cpu << ", GPU = " << rel_mom_gpu << "\n";
    std::cout << "  CPU vs GPU parity: max |dx| = " << max_pos_diff << " m, max |dv| = " << max_vel_diff << " m/s\n";
    std::cout << "  Block B acquired avg Vz = " << vz_B << " m/s (COM separation = " << (com_z_B - com_z_A) << " m)\n";

    if (rel_mom_cpu > 1.0e-12 || rel_mom_gpu > 1.0e-12) {
        std::cerr << "[FAIL] Linear momentum conservation violated (> 1e-12)!\n";
        return false;
    }
    if (max_pos_diff > 1.0e-7 || max_vel_diff > 1.0e-3) {
        std::cerr << "[FAIL] CPU/GPU parity exceeded tolerance!\n";
        return false;
    }
    if (vz_B < 10.0 || (com_z_B - com_z_A) < 0.028) {
        std::cerr << "[FAIL] Blocks failed to transfer momentum or interpenetrated!\n";
        return false;
    }
    std::cout << "  [PASS] Elastic collision momentum conservation & CPU/GPU parity verified.\n";
    return true;
}

// Test 3: Brittle-Safe crack_open_erosion_ratio Non-Evaporation under Compression
static bool testBrittleCrackOpenGate() {
    std::cout << "--- Test 3: Brittle-Safe crack_open_erosion_ratio Gate ---\n";
    MaterialTable3D brittle = makeElasticSteel();
    brittle.enable_damage_erosion = true;
    brittle.max_damage = 0.99f;

    FEMSolver3D<double> solver;
    solver.initializeDomain(-1.0, 1.0, -1.0, 1.0, -1.0, 1.0);
    solver.setContactSearchMethod(FEMContactSearchMethod::ElementPinball);
    FEMErosionCriteria<double> er = solver.getErosionCriteria();
    er.crack_open_erosion_ratio = 1.30;
    er.erode_to_pinballs = true;
    solver.setErosionCriteria(er);
    solver.addStructuredBoxMesh(2, 2, 2, 0.02, 0.02, 0.02, 0.0, 0.0, 0.0, brittle);

    // Pre-damage all elements to D = 1.0 under slight compression (V / V0 = 0.95 < 1.30)
    for (auto& e : solver.getElements()) {
        e.damage = 1.0;
        e.V = 0.95 * e.V0;
    }
    solver.evaluateErosionCriteria();
    int eroded_comp = 0;
    for (const auto& e : solver.getElements()) if (e.is_eroded) eroded_comp++;

    // Now open a tensile crack (V / V0 = 1.35 >= 1.30) on element 0
    solver.getElements()[0].V = 1.35 * solver.getElements()[0].V0;
    solver.evaluateErosionCriteria();
    int eroded_tens = 0;
    for (const auto& e : solver.getElements()) if (e.is_eroded) eroded_tens++;

    std::cout << "  Compressed damaged eroded = " << eroded_comp << " / 8, Tensile-opened eroded = " << eroded_tens << " / 8\n";
    if (eroded_comp != 0 || eroded_tens != 1) {
        std::cerr << "[FAIL] crack_open_erosion_ratio gate did not behave as expected!\n";
        return false;
    }
    std::cout << "  [PASS] Brittle crack-open erosion gate verified.\n";
    return true;
}

// Test 4: High-Velocity Ballistic Penetration + erode_to_pinballs + VTU & blastpost fem-mesh
static bool testBallisticPenetrationAndVTKExport() {
    std::cout << "--- Test 4: High-Velocity GPU Penetration + Free Pinballs + VTU Export ---\n";
    MaterialTable3D proj_mat = makeDuctileArmorSteel();
    proj_mat.jc_A = 1200.0e6f; // Hardened steel penetrator
    MaterialTable3D plate_mat = makeDuctileArmorSteel();
    plate_mat.jc_A = 300.0e6f; // Softer target plate
    plate_mat.jc_d1 = 0.02f;
    plate_mat.jc_d2 = 0.25f;

    FEMSolver3DCUDA<float> solver;
    solver.initializeDomain(-0.10f, 0.10f, -0.10f, 0.10f, -0.05f, 0.15f);
    solver.setContactSearchMethod(FEMContactSearchMethod::ElementPinball);
    solver.setPinballRadiusScale(1.0f);
    solver.setDomainBoundaryConditions(
        FEMDomainBoundaryCondition::Transmitting, FEMDomainBoundaryCondition::Transmitting,
        FEMDomainBoundaryCondition::Transmitting, FEMDomainBoundaryCondition::Transmitting,
        FEMDomainBoundaryCondition::Transmitting, FEMDomainBoundaryCondition::Transmitting
    );
    FEMErosionCriteria<float> er = solver.getCpuSolver().getErosionCriteria();
    er.erode_to_pinballs = true;
    er.crack_open_erosion_ratio = 1.25f;
    solver.setErosionCriteria(er);

    // Target plate at z in [0.00, 0.015], clamped at base edges
    solver.addStructuredBoxMesh(12, 12, 4, 0.06f, 0.06f, 0.015f, -0.03f, -0.03f, 0.0f, plate_mat, 0.0f, 0.0f, 0.0f);
    // Projectile impacting at -850 m/s along -Z
    solver.addStructuredBoxMesh(4, 4, 6, 0.012f, 0.012f, 0.024f, -0.006f, -0.006f, 0.016f, proj_mat, 0.0f, 0.0f, -850.0f);
    solver.syncToDevice();

    for (int s = 0; s < 250; ++s) {
        solver.step(0.5f);
    }
    solver.syncToHost();

    int intact_elems = 0, eroded_elems = 0, active_free_pb = 0;
    float max_pb_v = 0.0f;
    for (const auto& e : solver.getElements()) {
        if (e.is_eroded) eroded_elems++; else intact_elems++;
    }
    for (const auto& pb : solver.getPinballs()) {
        if ((pb.flags & FEM_PINBALL_ACTIVE) && (pb.flags & FEM_PINBALL_FREE_DEBRIS)) {
            active_free_pb++;
            float vm = std::sqrt(pb.v[0]*pb.v[0] + pb.v[1]*pb.v[1] + pb.v[2]*pb.v[2]);
            if (!std::isfinite(vm)) {
                std::cerr << "[FAIL] Non-finite velocity in free pinball!\n";
                return false;
            }
            if (vm > max_pb_v) max_pb_v = vm;
        }
    }

    std::cout << "  After 250 GPU steps: intact=" << intact_elems << ", eroded=" << eroded_elems
              << ", active_free_pinballs=" << active_free_pb << ", max_pb_v=" << max_pb_v << " m/s\n";

    if (eroded_elems == 0 || active_free_pb == 0 || max_pb_v > 10000.0f) {
        std::cerr << "[FAIL] Expected genuine erosion -> free pinball conversion with bounded velocity!\n";
        return false;
    }

    // Write VTU snapshot including VTK_VERTEX free pinballs for BlastPost validation
    const std::string vtu_out = "/tmp/test_fem_pinball_ballistics.vtu";
    export_vtu_fem_3d(vtu_out, solver.getCpuSolver(), "Binary");
    std::cout << "  Exported VTU with free pinballs to " << vtu_out << "\n";
    std::cout << "  [PASS] High-velocity GPU penetration & free pinball conversion verified.\n";
    return true;
}

// Test 5: 6-Face Domain Boundary Conditions (Reflecting bounce & Transmitting deactivation)
static bool testDomainBoundaryConditions() {
    std::cout << "--- Test 5: 6-Face Domain Boundary Conditions (Reflecting & Transmitting) ---\n";
    FEMPinball3D<double> pb_refl{};
    pb_refl.x[0] = 0.0; pb_refl.x[1] = 0.0; pb_refl.x[2] = 0.002;
    pb_refl.v[0] = 10.0; pb_refl.v[1] = 0.0; pb_refl.v[2] = -50.0;
    pb_refl.R = 0.005;
    pb_refl.flags = FEM_PINBALL_ACTIVE | FEM_PINBALL_FREE_DEBRIS;

    int bcs_refl[6] = {0, 0, 0, 0, static_cast<int>(FEMDomainBoundaryCondition::Reflecting), 0};
    applyPinballDomainBC(pb_refl.x, pb_refl.v, pb_refl.R, pb_refl.flags, -1.0, 1.0, -1.0, 1.0, 0.0, 1.0, bcs_refl, 0.1, 0.8);

    if (pb_refl.v[2] <= 0.0 || pb_refl.x[2] < pb_refl.R - 1.0e-12 || !(pb_refl.flags & FEM_PINBALL_ACTIVE)) {
        std::cerr << "[FAIL] Reflecting wall did not bounce pinball properly! z=" << pb_refl.x[2] << " vz=" << pb_refl.v[2] << "\n";
        return false;
    }

    FEMPinball3D<double> pb_trans = pb_refl;
    pb_trans.x[2] = -0.01;
    pb_trans.v[2] = -50.0;
    int bcs_trans[6] = {0, 0, 0, 0, static_cast<int>(FEMDomainBoundaryCondition::Transmitting), 0};
    applyPinballDomainBC(pb_trans.x, pb_trans.v, pb_trans.R, pb_trans.flags, -1.0, 1.0, -1.0, 1.0, 0.0, 1.0, bcs_trans, 0.1, 0.8);
    if (pb_trans.flags & FEM_PINBALL_ACTIVE) {
        std::cerr << "[FAIL] Transmitting boundary did not deactivate exiting pinball!\n";
        return false;
    }
    std::cout << "  Reflecting bounce vz=" << pb_refl.v[2] << " m/s; Transmitting active=" << ((pb_trans.flags & FEM_PINBALL_ACTIVE) != 0) << "\n";
    std::cout << "  [PASS] 6-face domain boundary conditions verified.\n";
    return true;
}

// Test 6: Energetic HE (JWLProgrammedBurn) Flyer Plate Compatibility
static bool testEnergeticHECompatibility() {
    std::cout << "--- Test 6: Energetic HE (JWLProgrammedBurn) Flyer Plate in Pinball Mode ---\n";
    MaterialTable3D he = makeComp4HE();
    MaterialTable3D steel = makeElasticSteel();

    FEMSolver3DCUDA<float> solver;
    solver.initializeDomain(-0.5f, 0.5f, -0.5f, 0.5f, -0.5f, 0.5f);
    solver.setContactSearchMethod(FEMContactSearchMethod::ElementPinball);
    solver.setPinballRadiusScale(1.0f);
    // HE charge z in [0.00, 0.03], Steel flyer plate z in [0.03, 0.04]
    solver.addStructuredBoxMesh(4, 4, 4, 0.04f, 0.04f, 0.03f, -0.02f, -0.02f, 0.0f, he, 0.0f, 0.0f, 0.0f, "Fixed Base");
    solver.addStructuredBoxMesh(4, 4, 2, 0.04f, 0.04f, 0.01f, -0.02f, -0.02f, 0.03f, steel, 0.0f, 0.0f, 0.0f);
    solver.addDetonator(0.0f, 0.0f, 0.002f, 0.01f, 0.0f, 1);
    solver.syncToDevice();

    int he_intact_mid = 0;
    for (int s = 0; s < 60; ++s) {
        solver.step(0.4f);
        if (s == 19) {
            solver.syncToHost();
            for (const auto& e : solver.getElements()) {
                if (e.part_id == 1 && !e.is_eroded) he_intact_mid++;
            }
        }
    }
    solver.syncToHost();

    // Measure flyer plate (part 2) average +Z velocity
    int he_total = 0;
    for (const auto& e : solver.getElements()) {
        if (e.part_id == 1) he_total++;
    }
    double vz_flyer = 0.0;
    int flyer_nodes = 0;
    for (const auto& n : solver.getNodes()) {
        if (n.x0[2] >= 0.0299f) {
            vz_flyer += n.v[2];
            flyer_nodes++;
        }
    }
    vz_flyer /= std::max(flyer_nodes, 1);

    std::cout << "  HE intact at mid-detonation = " << he_intact_mid << " / " << he_total
              << ", Flyer plate avg Vz = " << vz_flyer << " m/s\n";
    if (vz_flyer < 50.0 || he_intact_mid == 0) {
        std::cerr << "[FAIL] HE JWLProgrammedBurn failed to accelerate flyer plate or eroded prematurely!\n";
        return false;
    }
    std::cout << "  [PASS] Energetic HE compatibility verified.\n";
    return true;
}

// Test 7: Detached Single-Element High-Speed Impact & Multi-Octave Non-Tunneling (CPU + GPU)
static bool testDetachedElementNoTunneling() {
    std::cout << "--- Test 7: Detached Element Multi-Octave Non-Tunneling (CPU & GPU) ---\n";
    MaterialTable3D steel = makeElasticSteel();

    auto setup = [&](auto& solver) {
        solver.initializeDomain(-1.0, 1.0, -1.0, 1.0, -1.0, 1.0);
        solver.setContactSearchMethod(FEMContactSearchMethod::ElementPinball);
        solver.setPinballRadiusScale(1.0);
        solver.setContactDamping(0.0);
        solver.setFrictionCoefficients(0.0, 0.0);
        // 1) Small bystander element (h = 0.0055m -> forces base_cell = 0.0055m while main elements have h = 0.01m,
        //    so ratio = 1.82 in (1, 2) which previously broke floor(log2) octave lookup!)
        solver.addStructuredBoxMesh(1, 1, 1, 0.0055, 0.0055, 0.0055, 0.20, 0.20, 0.20, steel, 0.0, 0.0, 0.0);
        // 2) Thick solid 5x5x5 target block (h = 0.01m, z in [0.0, 0.05m], x,y in [-0.025, 0.025m])
        solver.addStructuredBoxMesh(5, 5, 5, 0.05, 0.05, 0.05, -0.025, -0.025, 0.0, steel, 0.0, 0.0, 0.0);
        // 3) Single detached Hex8 element (h = 0.01m) aimed at a 4-voxel corner seam (x=0, y=0) at 800 m/s
        solver.addStructuredBoxMesh(1, 1, 1, 0.01, 0.01, 0.01, -0.005, -0.005, -0.012, steel, 0.0, 0.0, 800.0);
    };

    FEMSolver3D<double> cpu_solver;
    FEMSolver3DCUDA<double> gpu_solver;
    setup(cpu_solver);
    setup(gpu_solver);
    gpu_solver.syncToDevice();

    auto totalMomZ = [](const std::vector<FEMNode3D<double>>& nodes) {
        double pz = 0.0;
        for (const auto& n : nodes) pz += n.m * n.v[2];
        return pz;
    };
    auto detachedStats = [](const auto& s) {
        const auto& elems = s.getElements();
        const auto& nodes = s.getNodes();
        const auto& det = elems.back(); // single detached hex element
        double zc = 0.0, vz = 0.0;
        for (int k = 0; k < 8; ++k) {
            zc += nodes[det.node_ids[k]].x[2];
            vz += nodes[det.node_ids[k]].v[2];
        }
        return std::make_pair(zc * 0.125, vz * 0.125);
    };

    const double pz0 = totalMomZ(cpu_solver.getNodes());
    const double dt = 2.0e-7;
    for (int s = 0; s < 150; ++s) {
        cpu_solver.stepWithDt(dt);
        gpu_solver.stepWithDt(dt);
    }
    gpu_solver.syncToHost();

    auto [zc_cpu, vz_cpu] = detachedStats(cpu_solver);
    auto [zc_gpu, vz_gpu] = detachedStats(gpu_solver);
    const double rel_mom_cpu = std::abs(totalMomZ(cpu_solver.getNodes()) - pz0) / std::max(std::abs(pz0), 1.0e-15);
    const double rel_mom_gpu = std::abs(totalMomZ(gpu_solver.getNodes()) - pz0) / std::max(std::abs(pz0), 1.0e-15);

    std::cout << "  CPU detached elem: z_c = " << zc_cpu * 1e3 << " mm, v_z = " << vz_cpu << " m/s, rel_mom_err = " << rel_mom_cpu << "\n";
    std::cout << "  GPU detached elem: z_c = " << zc_gpu * 1e3 << " mm, v_z = " << vz_gpu << " m/s, rel_mom_err = " << rel_mom_gpu << "\n";

    // Without contact, at 800 m/s for 30 us the element would travel +24 mm to z_c = +17 mm (deep inside target).
    // With proper contact, it must be strongly decelerated/rebounded and stay near the front face (z_c < 5 mm, v_z < 200 m/s).
    if (zc_cpu > 0.005 || zc_gpu > 0.005 || vz_cpu > 200.0 || vz_gpu > 200.0) {
        std::cerr << "[FAIL] Detached element tunneled into solid target!\n";
        return false;
    }
    if (rel_mom_cpu > 1.0e-11 || rel_mom_gpu > 1.0e-11) {
        std::cerr << "[FAIL] Momentum conservation violated during detached impact!\n";
        return false;
    }
    if (std::abs(zc_cpu - zc_gpu) > 1.0e-6 || std::abs(vz_cpu - vz_gpu) > 1.0e-3) {
        std::cerr << "[FAIL] CPU/GPU parity mismatch on detached impact!\n";
        return false;
    }
    std::cout << "  [PASS] Detached element arrested cleanly across mixed octaves with exact CPU/GPU parity.\n";
    return true;
}

// ============================================================================
// Test 8: Non-Cubic Thin-Plate Hex8 Equilibrium, Erosion Mass Conservation,
//         and Per-Pair Contact Override (CPU & GPU)
// ============================================================================
static bool testThinPlateHexAndMassConservationAndPerPairContact() {
    std::cout << "--- Test 8: Thin-Plate Hex8, Erosion Mass Conservation & Per-Pair Contact (CPU & GPU) ---\n";
    MaterialTable3D mat = makeElasticSteel();

    // 8a. Non-cubic 20x20x2 mm plate with 3 layers in Z (aspect ratio 10:1):
    // Non-adjacent layers (layer 0 vs layer 2, separated by 4 mm center-to-center) must NOT overlap.
    FEMSolver3D<double> plate;
    plate.setContactSearchMethod(FEMContactSearchMethod::ElementPinball);
    plate.setContactPenaltyScale(1.0);
    plate.setPinballRadiusScale(1.0);
    plate.addStructuredBoxMesh(1, 1, 3, 0.02, 0.02, 0.006, 0.0, 0.0, 0.0, mat, 0.0, 0.0, 0.0);
    for (int s = 0; s < 5; ++s) plate.stepWithDt(1.0e-7);
    double max_v = 0.0;
    for (const auto& nd : plate.getNodes()) {
        double vm = std::sqrt(nd.v[0]*nd.v[0] + nd.v[1]*nd.v[1] + nd.v[2]*nd.v[2]);
        if (vm > max_v) max_v = vm;
    }
    std::cout << "  8a Thin-plate 10:1 Hex8 max |v| = " << max_v << " m/s\n";
    if (max_v > 1.0e-9) {
        std::cerr << "[FAIL] Non-cubic thin-plate Hex8 had spurious self-contact!\n";
        return false;
    }

    // 8b. Mass conservation when an element erodes with erode_to_pinballs = true (CPU & GPU)
    MaterialTable3D erode_mat = makeElasticSteel();
    erode_mat.enable_damage_erosion = true;
    erode_mat.max_damage = 0.5f;
    auto runMassCheck = [&](bool gpu, double& rel_err_out) -> bool {
        FEMSolver3DCUDA<double> gpu_s;
        FEMSolver3D<double> cpu_s;
        auto setup = [&](auto& s) {
            s.setContactSearchMethod(FEMContactSearchMethod::ElementPinball);
            s.setContactPenaltyScale(1.0);
            FEMErosionCriteria<double> ec;
            ec.erode_to_pinballs = true;
            ec.crack_open_erosion_ratio = 0.0;
            s.setErosionCriteria(ec);
            s.addStructuredBoxMesh(2, 1, 1, 0.02, 0.01, 0.01, 0.0, 0.0, 0.0, erode_mat, 0.0, 0.0, 0.0);
        };
        if (gpu) {
            setup(gpu_s);
            double m0 = 0.0;
            for (const auto& nd : gpu_s.getNodes()) m0 += nd.m;
            gpu_s.getCpuSolver().getElements()[0].damage = 1.0;
            gpu_s.syncToDevice();
            for (int st = 0; st < 3; ++st) gpu_s.stepWithDt(1.0e-7);
            const auto& nodes = gpu_s.getNodes();
            const auto& pbs = gpu_s.getPinballs();
            double m_nodes = 0.0, m_free = 0.0;
            for (const auto& nd : nodes) if (!nd.is_eroded) m_nodes += nd.m;
            for (const auto& pb : pbs) if ((pb.flags & FEM_PINBALL_ACTIVE) && (pb.flags & FEM_PINBALL_FREE_DEBRIS)) m_free += pb.m;
            rel_err_out = std::abs((m_nodes + m_free) - m0) / m0;
            return (m_free > 0.0 && rel_err_out < 1.0e-6);
        } else {
            setup(cpu_s);
            double m0 = 0.0;
            for (const auto& nd : cpu_s.getNodes()) m0 += nd.m;
            cpu_s.getElements()[0].damage = 1.0;
            for (int st = 0; st < 3; ++st) cpu_s.stepWithDt(1.0e-7);
            double m_nodes = 0.0, m_free = 0.0;
            for (const auto& nd : cpu_s.getNodes()) if (!nd.is_eroded) m_nodes += nd.m;
            for (const auto& pb : cpu_s.getPinballs()) if ((pb.flags & FEM_PINBALL_ACTIVE) && (pb.flags & FEM_PINBALL_FREE_DEBRIS)) m_free += pb.m;
            rel_err_out = std::abs((m_nodes + m_free) - m0) / m0;
            return (m_free > 0.0 && rel_err_out < 1.0e-6);
        }
    };
    double err_cpu = 1.0, err_gpu = 1.0;
    bool ok_cpu = runMassCheck(false, err_cpu);
    bool ok_gpu = runMassCheck(true, err_gpu);
    std::cout << "  8b Erosion+FreePinball mass rel_err: CPU = " << err_cpu << ", GPU = " << err_gpu << "\n";
    if (!ok_cpu || !ok_gpu) {
        std::cerr << "[FAIL] Mass conservation violated on erode_to_pinballs!\n";
        return false;
    }

    // 8c. Per-pair contact override on CPU & GPU: global mu=0.5 vs pair (1,2) mu=0.0
    auto runPairFrictionCheck = [&](bool use_gpu, bool add_zero_pair) -> double {
        auto configure = [&](auto& s) {
            s.setContactSearchMethod(FEMContactSearchMethod::ElementPinball);
            s.setContactPenaltyScale(1.0);
            s.setFrictionCoefficients(0.5, 0.5);
            if (add_zero_pair) {
                FEMContactPairParam<double> cp{};
                cp.part_a = 1; cp.part_b = 2; cp.mu_static = 0.0; cp.mu_kinetic = 0.0; cp.penalty_scale = 1.0; cp.damping = 0.0;
                s.addContactPair(cp);
            }
            s.addStructuredBoxMesh(1, 1, 1, 0.01, 0.01, 0.01, 0.0, 0.0, 0.0, mat, 50.0, 0.0, 100.0);
            s.addStructuredBoxMesh(1, 1, 1, 0.01, 0.01, 0.01, 0.0, 0.0, 0.0099, mat, 0.0, 0.0, 0.0);
        };
        if (use_gpu) {
            FEMSolver3DCUDA<double> gs;
            configure(gs);
            gs.syncToDevice();
            for (int st = 0; st < 5; ++st) gs.stepWithDt(1.0e-6);
            const auto& nodes = gs.getNodes();
            double vx = 0.0;
            for (size_t i = 8; i < 16; ++i) vx += nodes[i].v[0];
            return vx / 8.0;
        } else {
            FEMSolver3D<double> cs;
            configure(cs);
            for (int st = 0; st < 5; ++st) cs.stepWithDt(1.0e-6);
            double vx = 0.0;
            for (size_t i = 8; i < 16; ++i) vx += cs.getNodes()[i].v[0];
            return vx / 8.0;
        }
    };
    const double vx_cpu_zero = runPairFrictionCheck(false, true);
    const double vx_gpu_zero = runPairFrictionCheck(true,  true);
    const double vx_cpu_fric = runPairFrictionCheck(false, false);
    const double vx_gpu_fric = runPairFrictionCheck(true,  false);
    std::cout << "  8c Per-pair mu=0 override vs global mu=0.5 (part 2 avg vx):\n"
              << "     pair mu=0:   CPU = " << vx_cpu_zero << " m/s, GPU = " << vx_gpu_zero << " m/s\n"
              << "     global 0.5:  CPU = " << vx_cpu_fric << " m/s, GPU = " << vx_gpu_fric << " m/s\n";
    if (std::abs(vx_cpu_zero - vx_gpu_zero) > 1.0e-9 ||
        std::abs(vx_cpu_fric - vx_gpu_fric) > 1.0e-9 ||
        !(vx_cpu_fric > vx_cpu_zero + 1.0) ||
        !(vx_gpu_fric > vx_gpu_zero + 1.0)) {
        std::cerr << "[FAIL] Per-pair friction override or CPU/GPU parity failed!\n";
        return false;
    }

    std::cout << "  [PASS] Thin-plate Hex8, erosion mass conservation, and per-pair contact verified.\n";
    return true;
}

int main() {
    std::cout << "=== Running test_fem_3d_pinball_ballistics ===\n";
    bool ok = true;
    ok &= testCoGridFlushEquilibrium();
    ok &= testElasticCollisionAndCPUGPUParity();
    ok &= testBrittleCrackOpenGate();
    ok &= testBallisticPenetrationAndVTKExport();
    ok &= testDomainBoundaryConditions();
    ok &= testEnergeticHECompatibility();
    ok &= testDetachedElementNoTunneling();
    ok &= testThinPlateHexAndMassConservationAndPerPairContact();
    if (!ok) {
        std::cerr << "=== SOME PINBALL BALLISTICS TESTS FAILED ===\n";
        return 1;
    }
    std::cout << "=== ALL 8 PINBALL BALLISTICS TESTS PASSED ===\n";
    return 0;
}

// Verifies the optional (default-OFF) 3D MPM VTU diagnostic fields: Failed, Melted, Jacobian.
// Uses the real MPMSolver3D (CPU) and MPMSolver3DCUDA extractors and the real VTU writer.
// Particle states are set explicitly (not simulated); the test checks the extraction logic,
// CPU/GPU parity, default-off behaviour, and that the arrays reach the written .vtu file.
#include "mpm_solver_3d.hpp"
#include "mpm_solver_3d_cuda.hpp"
#include "VTKWriter.hpp"
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

using namespace Blast;

static int g_fail = 0;
#define CHECK(cond, msg) do { if (!(cond)) { std::cerr << "[FAIL] " << (msg) << " (line " << __LINE__ << ")\n"; ++g_fail; } } while (0)

static MaterialTable3D makeMat() {
    MaterialTable3D mat{};
    mat.material_model = MPMMaterialModel::JohnsonCookMieGruneisen;
    mat.density = 8530.0f;
    mat.youngs_modulus = 110.0e9f;
    mat.poissons_ratio = 0.37f;
    mat.yield_stress = 112.0e6f;
    mat.jc_A = 112.0e6f; mat.jc_B = 505.0e6f; mat.jc_n = 0.42f; mat.jc_C = 0.009f; mat.jc_m = 1.68f;
    mat.T_room = 293.0f;
    mat.T_melt = 1189.0f;
    mat.Cp = 377.0f;
    return mat;
}

struct Expect { uint8_t failed; uint8_t melted; float J; };

static std::vector<MPMParticle3D> makeParticles(std::vector<Expect>& exp) {
    const float dp = 0.00025f;
    const float V0 = dp * dp * dp;
    struct Spec { float T; float dmg; int hf; float Vscale; Expect e; };
    const Spec specs[] = {
        {293.0f,  0.0f,   0, 1.00f, {0, 0, 1.00f}},  // intact, cold
        {300.0f,  1.0f,   1, 1.00f, {1, 0, 1.00f}},  // failed (latched), cold
        {1300.0f, 0.5f,   0, 1.00f, {0, 1, 1.00f}},  // intact but above T_melt
        {1300.0f, 0.995f, 0, 1.25f, {1, 1, 1.25f}},  // failed by damage threshold, molten, expanded
        {293.0f,  0.0f,   0, 0.80f, {0, 0, 0.80f}},  // compressed
        {1188.9f, 0.989f, 0, 1.00f, {0, 0, 1.00f}},  // just below both thresholds
    };
    std::vector<MPMParticle3D> parts;
    int i = 0;
    for (const auto& s : specs) {
        MPMParticle3D p{};
        p.x[0] = 0.01f + 0.002f * i; p.x[1] = 0.01f; p.x[2] = 0.01f;
        p.m = 8530.0f * V0;
        p.V0 = V0;
        p.V = V0 * s.Vscale;
        p.lp[0] = p.lp[1] = p.lp[2] = 0.5f * dp;
        p.object_id = 0; p.material_id = 0;
        p.temperature = s.T;
        p.damage = s.dmg;
        p.has_failed = s.hf;
        parts.push_back(p);
        exp.push_back(s.e);
        ++i;
    }
    return parts;
}

static std::string slurp(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    std::ostringstream ss; ss << f.rdbuf();
    return ss.str();
}

static void checkSnap(const MPMVTKSnapshot3D& snap, const std::vector<Expect>& exp, const char* tag) {
    const size_t n = exp.size();
    CHECK(static_cast<size_t>(snap.num_particles) == n, std::string(tag) + ": particle count");
    CHECK(snap.has_failed && snap.has_melted && snap.has_jacobian, std::string(tag) + ": has_* set");
    CHECK(snap.failed_flag.size() == n && snap.melted_flag.size() == n && snap.jacobian.size() == n,
          std::string(tag) + ": vector sizes");
    if (snap.failed_flag.size() != n || snap.melted_flag.size() != n || snap.jacobian.size() != n) return;
    for (size_t i = 0; i < n; ++i) {
        CHECK(snap.failed_flag[i] == exp[i].failed, std::string(tag) + ": Failed[" + std::to_string(i) + "]");
        CHECK(snap.melted_flag[i] == exp[i].melted, std::string(tag) + ": Melted[" + std::to_string(i) + "]");
        CHECK(std::fabs(snap.jacobian[i] - exp[i].J) < 1.0e-4f, std::string(tag) + ": Jacobian[" + std::to_string(i) + "]");
    }
}

int main() {
    std::cout << "MPM VTU diagnostic fields (Failed / Melted / Jacobian) verification\n";
    MPMVTKDiagFlags on{true, true, true};
    std::vector<Expect> exp;
    const auto parts = makeParticles(exp);
    const MaterialTable3D mat = makeMat();
    const float dx = 0.001f;

    // ---- CPU ----
    {
        MPMSolver3D cpu;
        cpu.initializeGrid(32, 32, 32, dx, dx, dx, 0.0f, 0.0f, 0.0f);
        cpu.setMaterialTable(0, mat);
        cpu.getParticles() = parts;

        auto def = cpu.extractVTKSnapshot();
        CHECK(!def.has_failed && !def.has_melted && !def.has_jacobian, "CPU default: diagnostics OFF");
        CHECK(def.failed_flag.empty() && def.melted_flag.empty() && def.jacobian.empty(), "CPU default: vectors empty");

        auto snap = cpu.extractVTKSnapshot(true, true, true, true, true, true, true, true, true, on);
        checkSnap(snap, exp, "CPU");

        const std::string f_on = "/tmp/blast_diag_on.vtu", f_off = "/tmp/blast_diag_off.vtu";
        export_vtu_mpm_3d_snapshot(f_on, snap, "Binary");
        export_vtu_mpm_3d_snapshot(f_off, def, "Binary");
        const std::string s_on = slurp(f_on), s_off = slurp(f_off);
        CHECK(s_on.find("Name=\"Failed\"") != std::string::npos, "VTU(on) contains Failed array");
        CHECK(s_on.find("Name=\"Melted\"") != std::string::npos, "VTU(on) contains Melted array");
        CHECK(s_on.find("Name=\"Jacobian\"") != std::string::npos, "VTU(on) contains Jacobian array");
        CHECK(s_off.find("Name=\"Failed\"") == std::string::npos &&
              s_off.find("Name=\"Melted\"") == std::string::npos &&
              s_off.find("Name=\"Jacobian\"") == std::string::npos, "VTU(default) contains none of the new arrays");
        std::remove(f_on.c_str()); std::remove(f_off.c_str());
    }

    // ---- GPU ----
    {
        MPMSolver3DCUDA gpu;
        gpu.initializeGrid(32, 32, 32, dx, dx, dx, 0.0f, 0.0f, 0.0f);
        gpu.setMaterialTable(0, mat);
        gpu.getParticles() = parts;
        gpu.setObjectMaterialMapping({0}, 1);
        gpu.uploadMaterialTableToDevice();
        gpu.syncToDevice();

        auto def = gpu.extractVTKSnapshot();
        CHECK(!def.has_failed && !def.has_melted && !def.has_jacobian, "GPU default: diagnostics OFF");
        CHECK(def.failed_flag.empty() && def.melted_flag.empty() && def.jacobian.empty(), "GPU default: vectors empty");

        auto snap = gpu.extractVTKSnapshot(true, true, true, true, true, true, true, true, true, on);
        checkSnap(snap, exp, "GPU");
    }

    // ---- GPU, production-like layout: object ids 1..3, tables set at those indices ----
    {
        MPMSolver3DCUDA gpu;
        gpu.initializeGrid(32, 32, 32, dx, dx, dx, 0.0f, 0.0f, 0.0f);
        MaterialTable3D cold = makeMat(); cold.T_melt = 5000.0f;           // object 2: never melts
        gpu.setMaterialTable(1, mat);                                      // object 1: T_melt 1189 K
        gpu.setMaterialTable(2, cold);
        gpu.setMaterialTable(3, mat);
        auto prod_parts = parts;
        for (auto& p : prod_parts) { p.object_id = 1; }
        gpu.getParticles() = prod_parts;
        gpu.setObjectMaterialMapping({0, 0, 1, 2}, 3);
        gpu.uploadMaterialTableToDevice();
        gpu.syncToDevice();
        auto snap = gpu.extractVTKSnapshot(true, true, true, true, true, true, true, true, true, on);
        checkSnap(snap, exp, "GPU(object id 1, production-like)");
    }

    if (g_fail == 0) {
        std::cout << "[PASS] test_mpm_vtk_diag_fields: Failed/Melted/Jacobian correct on CPU and GPU, default OFF, present in VTU only when enabled.\n";
        return 0;
    }
    std::cerr << g_fail << " check(s) failed\n";
    return 1;
}

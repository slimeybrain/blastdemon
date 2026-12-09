// V&V of the opt-in crack-band residual cohesion of failed Johnson-Cook debris.
// Drives the production ConstitutiveDispatcher3D::step on failed particles (no mocked data):
//   1. default OFF: failed debris carries zero stress at J >= 1 (unchanged behaviour)
//   2. linear softening s(J) = s0 (J_b - J)/(J_b - 1), s0 = min(A, 2 G_c / (h (J_b - 1)))
//   3. mesh independence: energy per crack area  h * integral s dJ = G_c for h = 1.0, 0.5, 0.25 mm
//   4. yield cap, molten cutoff, compression (J < 1) unchanged, non-JC models unaffected
#include "mpm_solver_3d.hpp"
#include "materials/ConstitutiveDispatcher.hpp"
#include <cmath>
#include <cstdio>
#include <iostream>

using namespace Blast;
using Disp = Blast::Materials::ConstitutiveDispatcher3D<float>;

static int g_fail = 0;
#define CHECK(cond, msg) do { if (!(cond)) { std::cerr << "[FAIL] " << (msg) << " (line " << __LINE__ << ")\n"; ++g_fail; } } while (0)

static MaterialTable3D makeMat(float h, bool enable, float A = 1.0e9f) {
    MaterialTable3D m{};
    m.material_model = MPMMaterialModel::JohnsonCookMieGruneisen;
    m.density = 8530.0f; m.youngs_modulus = 110.0e9f; m.poissons_ratio = 0.34f;
    m.jc_A = A; m.jc_B = 5.0e8f; m.jc_n = 0.3f; m.jc_C = 0.01f; m.jc_m = 1.0f;
    m.mg_c0 = 3940.0f; m.mg_s = 1.489f; m.mg_gamma0 = 2.0f;
    m.T_room = 293.0f; m.T_melt = 1189.0f; m.Cp = 385.0f;
    m.cell_dx = h; m.cohesive_fracture_energy = 1000.0f;
    m.enable_failed_cohesion = enable; m.failed_bulking_limit = 1.5f;
    return m;
}

// Returns the mean tensile stress carried by a failed particle at volume ratio J.
static float failedTension(const MaterialTable3D& mat, float J, float T = 293.0f, float* q_out = nullptr) {
    Materials::ConstitutiveState3D<float> st{};
    st.has_failed = true; st.damage = 1.0f; st.J = J; st.temperature = T;
    const float z[3][3] = {};
    Disp::step(mat, st, z, z, z, 1.0e-8f, mat.cell_dx, 1.0f, false, -1.0f);
    const float p = -(st.sigma[0][0] + st.sigma[1][1] + st.sigma[2][2]) / 3.0f;
    if (q_out) {
        float s2 = 0.0f;
        const float m = -p;
        for (int r = 0; r < 3; ++r) for (int c = 0; c < 3; ++c) {
            const float d = st.sigma[r][c] - (r == c ? m : 0.0f); s2 += d * d; }
        *q_out = std::sqrt(1.5f * s2);
    }
    return -p;
}

int main() {
    // 1. default OFF
    { auto m = makeMat(5.0e-4f, false);
      for (float J : {1.0f, 1.2f, 1.4f, 2.0f}) CHECK(std::fabs(failedTension(m, J)) < 1.0f, "OFF: zero stress at J>=1"); }

    // 2. linear softening, uncapped (A = 1 GPa): s0 = 2*1000/(5e-4*0.5) = 8 MPa
    { auto m = makeMat(5.0e-4f, true);
      const float s0 = 2.0f * 1000.0f / (5.0e-4f * 0.5f);
      for (float J : {1.0f, 1.1f, 1.25f, 1.4f}) {
          const float exp = s0 * (1.5f - J) / 0.5f;
          const float got = failedTension(m, J);
          std::printf("  J=%.2f  s=%.4e  exact=%.4e\n", J, got, exp);
          CHECK(std::fabs(got - exp) <= 1.0e-3f * s0, "linear softening law");
      }
      CHECK(std::fabs(failedTension(m, 1.5f)) < 1.0f, "zero at J_b");
      CHECK(std::fabs(failedTension(m, 2.5f)) < 1.0f, "zero beyond J_b");
      float q = 0.0f; failedTension(m, 1.1f, 293.0f, &q);
      CHECK(q > 0.0f, "shear cohesion present"); }

    // 3. mesh independence: h * integral s(J) dJ = G_c
    for (float h : {1.0e-3f, 5.0e-4f, 2.5e-4f}) {
      auto m = makeMat(h, true);
      double integ = 0.0; const int N = 2000;
      for (int i = 0; i < N; ++i) {
          const float J = 1.0f + (i + 0.5f) * 0.5f / N;
          integ += failedTension(m, J) * (0.5 / N);
      }
      const double Gc = integ * h;
      std::printf("  h=%.2e mm  G_c(num)=%.3f J/m^2 (target 1000)\n", h * 1e3, Gc);
      CHECK(std::fabs(Gc - 1000.0) / 1000.0 < 0.01, "fracture energy per area independent of h"); }

    // 4a. yield cap: A = 1 MPa < 8 MPa
    { auto m = makeMat(5.0e-4f, true, 1.0e6f);
      CHECK(std::fabs(failedTension(m, 1.0f) - 1.0e6f) < 1.0e3f, "s0 capped at A"); }
    // 4b. molten
    { auto m = makeMat(5.0e-4f, true);
      CHECK(std::fabs(failedTension(m, 1.1f, 1300.0f)) < 1.0f, "no cohesion when T >= T_melt"); }
    // 4c. compression (J < 1) identical on/off
    { auto a = makeMat(5.0e-4f, true), b = makeMat(5.0e-4f, false);
      for (float J : {0.95f, 0.8f}) CHECK(std::fabs(failedTension(a, J) - failedTension(b, J)) < 1.0f, "compression unchanged"); }
    // 4d. Steinberg-Guinan unaffected
    { auto m = makeMat(5.0e-4f, true); m.material_model = MPMMaterialModel::SteinbergGuinan; m.sg_Y0 = 1.0e9f;
      CHECK(std::fabs(failedTension(m, 1.1f)) < 1.0f, "non-JC unaffected"); }

    std::printf(g_fail ? "FAILED (%d)\n" : "ALL PASSED\n", g_fail);
    return g_fail ? 1 : 0;
}

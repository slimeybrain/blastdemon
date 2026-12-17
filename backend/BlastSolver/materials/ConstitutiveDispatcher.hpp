#pragma once

#include <cmath>
#include <algorithm>
#include "../mpm_solver_2d.hpp"
#include "../constitutive_concrete_models.hpp"
#include "ConstitutiveGeomaterials.hpp"

namespace Blast::Materials {

template <typename T>
struct ConstitutiveState3D {
    T sigma[3][3]{};
    T F_total[3][3]{
        {static_cast<T>(1.0), static_cast<T>(0.0), static_cast<T>(0.0)},
        {static_cast<T>(0.0), static_cast<T>(1.0), static_cast<T>(0.0)},
        {static_cast<T>(0.0), static_cast<T>(0.0), static_cast<T>(1.0)}
    };
    T hill_a[3]{static_cast<T>(1.0), static_cast<T>(0.0), static_cast<T>(0.0)};
    T hill_b[3]{static_cast<T>(0.0), static_cast<T>(1.0), static_cast<T>(0.0)};
    T ep_bar{static_cast<T>(0.0)};
    T ep_nl_prev{static_cast<T>(0.0)};
    T damage{static_cast<T>(0.0)};
    T lambda{static_cast<T>(0.0)}; // CDP: ep_t | KC/CSCM: lambda/kappa | Cap: X | JH2: delta_P | Foam: eps_v_p
    T temperature{static_cast<T>(293.0)};
    T e_internal{static_cast<T>(0.0)};
    T J{static_cast<T>(1.0)};
    bool has_failed{false};
};

template <typename T>
HD_MAT_FUNC void compute_cayley_rotation(const T W[3][3], T dt, T R[3][3]) {
    const T w01 = W[0][1] * dt;
    const T w02 = W[0][2] * dt;
    const T w12 = W[1][2] * dt;
    const T theta2 = w01 * w01 + w02 * w02 + w12 * w12;
    const T c = static_cast<T>(1.0) / (static_cast<T>(1.0) + static_cast<T>(0.25) * theta2);
    const T h_c = static_cast<T>(0.5) * c;

    const T dW[3][3] = {
        {static_cast<T>(0.0),  w01,  w02},
        {-w01, static_cast<T>(0.0),  w12},
        {-w02, -w12, static_cast<T>(0.0)}
    };

    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            const T dW2_ij = dW[i][0] * dW[0][j] + dW[i][1] * dW[1][j] + dW[i][2] * dW[2][j];
            R[i][j] = ((i == j) ? static_cast<T>(1.0) : static_cast<T>(0.0)) + c * dW[i][j] + h_c * dW2_ij;
        }
    }
}

template <typename T>
HD_MAT_FUNC void rotate_tensor_orthogonal(const T R[3][3], const T M[3][3], T out[3][3]) {
    T tmp[3][3];
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            tmp[i][j] = R[i][0] * M[0][j] + R[i][1] * M[1][j] + R[i][2] * M[2][j];
        }
    }
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            out[i][j] = tmp[i][0] * R[j][0] + tmp[i][1] * R[j][1] + tmp[i][2] * R[j][2];
        }
    }
}

template <typename T>
HD_MAT_FUNC T mat3_det(const T F[3][3]) {
    return F[0][0] * (F[1][1] * F[2][2] - F[1][2] * F[2][1]) -
           F[0][1] * (F[1][0] * F[2][2] - F[1][2] * F[2][0]) +
           F[0][2] * (F[1][0] * F[2][1] - F[1][1] * F[2][0]);
}

template <typename T>
HD_MAT_FUNC void orthonormalize_hill_triad(T a[3], T b[3], T Q[3][3]) {
    T na = std::sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]);
    if (na < static_cast<T>(1.0e-8)) {
        a[0] = static_cast<T>(1.0); a[1] = static_cast<T>(0.0); a[2] = static_cast<T>(0.0);
        na = static_cast<T>(1.0);
    }
    const T inv_a = static_cast<T>(1.0) / na;
    a[0] *= inv_a; a[1] *= inv_a; a[2] *= inv_a;

    T dot_ab = a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    b[0] -= dot_ab * a[0];
    b[1] -= dot_ab * a[1];
    b[2] -= dot_ab * a[2];
    T nb = std::sqrt(b[0] * b[0] + b[1] * b[1] + b[2] * b[2]);
    if (nb < static_cast<T>(1.0e-8)) {
        if (std::abs(a[0]) < static_cast<T>(0.9)) {
            b[0] = static_cast<T>(1.0); b[1] = static_cast<T>(0.0); b[2] = static_cast<T>(0.0);
        } else {
            b[0] = static_cast<T>(0.0); b[1] = static_cast<T>(1.0); b[2] = static_cast<T>(0.0);
        }
        dot_ab = a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        b[0] -= dot_ab * a[0]; b[1] -= dot_ab * a[1]; b[2] -= dot_ab * a[2];
        nb = std::sqrt(b[0] * b[0] + b[1] * b[1] + b[2] * b[2]);
    }
    const T inv_b = static_cast<T>(1.0) / std::max(static_cast<T>(1.0e-12), nb);
    b[0] *= inv_b; b[1] *= inv_b; b[2] *= inv_b;

    const T e3[3] = {
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0]
    };

    for (int r = 0; r < 3; ++r) {
        Q[r][0] = a[r];
        Q[r][1] = b[r];
        Q[r][2] = e3[r];
    }
}

template <typename T, typename MatType>
HD_MAT_FUNC T getEffectiveBulkModulus(const MatType& mat, T J_in = static_cast<T>(1.0)) {
    const T rho0 = std::max(static_cast<T>(1.0), static_cast<T>(mat.density));
    const MPMMaterialModel model = mat.material_model;
    const T J = std::max(static_cast<T>(0.05), J_in);

    if (model == MPMMaterialModel::TaitWater) {
        const T B = static_cast<T>(mat.tait_B > 0.0f ? mat.tait_B : 3.039e8f);
        const T g = static_cast<T>(mat.tait_gamma > 0.0f ? mat.tait_gamma : 7.15f);
        return g * B * std::pow(static_cast<T>(1.0) / J, g);
    }
    if (model == MPMMaterialModel::IdealGas) {
        const T g = static_cast<T>(mat.ideal_gamma > 1.0f ? mat.ideal_gamma : ((mat.tait_gamma > 1.0f && mat.tait_gamma < 5.0f) ? mat.tait_gamma : 1.4f));
        const T p_ref = static_cast<T>(mat.tait_p0 > 0.0f ? mat.tait_p0 : 101325.0f);
        return g * p_ref / J;
    }
    if (model == MPMMaterialModel::HyperelasticYeoh || model == MPMMaterialModel::HyperelasticMooneyRivlin) {
        return std::max(static_cast<T>(1.0e5), static_cast<T>(mat.k_bulk));
    }
    if (model == MPMMaterialModel::JohnsonHolmquistJH2) {
        const T mu = (static_cast<T>(1.0) / J) - static_cast<T>(1.0);
        const T K1 = std::max(static_cast<T>(1.0e6), static_cast<T>(mat.jh2_K1));
        if (mu > static_cast<T>(0.0)) {
            return std::max(K1, K1 + static_cast<T>(2.0) * static_cast<T>(mat.jh2_K2) * mu +
                                 static_cast<T>(3.0) * static_cast<T>(mat.jh2_K3) * mu * mu);
        }
        return K1;
    }
    if ((model == MPMMaterialModel::JohnsonCookMieGruneisen || model == MPMMaterialModel::SteinbergGuinan) &&
        mat.mg_c0 > 0.0f) {
        const T c0 = static_cast<T>(mat.mg_c0);
        const T s = static_cast<T>(mat.mg_s);
        const T mu = std::max(static_cast<T>(0.0), (static_cast<T>(1.0) / J) - static_cast<T>(1.0));
        return rho0 * c0 * c0 * (static_cast<T>(1.0) + static_cast<T>(2.0) * s * mu);
    }

    const T E = std::max(static_cast<T>(1.0e3), static_cast<T>(mat.youngs_modulus));
    const T nu = std::max(static_cast<T>(0.0), std::min(static_cast<T>(0.49999), static_cast<T>(mat.poissons_ratio)));
    return E / (static_cast<T>(3.0) * (static_cast<T>(1.0) - static_cast<T>(2.0) * nu));
}

template <typename T, typename MatType>
HD_MAT_FUNC T computeInstantaneousSoundSpeed(
    const MatType& mat,
    T J_in = static_cast<T>(1.0),
    T p_hydro = static_cast<T>(0.0),
    T e_int = static_cast<T>(0.0)
) {
    const MPMMaterialModel model = mat.material_model;
    const T J = std::max(static_cast<T>(0.05), J_in);
    const T rho0 = std::max(static_cast<T>(0.05), static_cast<T>(mat.density));
    const T rho = rho0 / J;

    if (model == MPMMaterialModel::TaitWater) {
        const T rho_w0 = std::max(static_cast<T>(1.0), static_cast<T>(mat.tait_rho0));
        const T rho_w = rho_w0 / std::max(static_cast<T>(0.45), J);
        Blast::TaitVariant v = Blast::TaitVariant::Isentropic;
        if (mat.tait_variant == 1) v = Blast::TaitVariant::CaloricGruneisen;
        else if (mat.tait_variant == 2) v = Blast::TaitVariant::ShockHugoniot;
        return Blast::TaitEOSWater::compute_sound_speed_unified<T>(
            rho_w, p_hydro, e_int, v,
            static_cast<T>(mat.tait_B), static_cast<T>(mat.tait_gamma), rho_w0,
            static_cast<T>(mat.tait_c0), static_cast<T>(mat.tait_gruneisen),
            static_cast<T>(mat.mg_s > 0.0f ? mat.mg_s : 1.75f)
        );
    }
    if (model == MPMMaterialModel::IdealGas) {
        const T g = static_cast<T>(mat.ideal_gamma > 1.0f ? mat.ideal_gamma : ((mat.tait_gamma > 1.0f && mat.tait_gamma < 5.0f) ? mat.tait_gamma : 1.4f));
        const T p_abs = std::max(static_cast<T>(1.0e4), p_hydro > static_cast<T>(0.0) ? p_hydro : static_cast<T>(101325.0));
        return std::sqrt(g * p_abs / rho);
    }

    T K_eff = getEffectiveBulkModulus<T>(mat, J);
    T G_eff = static_cast<T>(0.0);
    if (model == MPMMaterialModel::HyperelasticYeoh) {
        G_eff = static_cast<T>(2.0) * std::max(static_cast<T>(1.0e3), static_cast<T>(mat.yeoh_c10));
    } else if (model == MPMMaterialModel::HyperelasticMooneyRivlin) {
        G_eff = static_cast<T>(2.0) * std::max(static_cast<T>(1.0e3), static_cast<T>(mat.mr_c10 + mat.mr_c01));
    } else {
        const T E = std::max(static_cast<T>(1.0e3), static_cast<T>(mat.youngs_modulus));
        const T nu = std::max(static_cast<T>(0.0), std::min(static_cast<T>(0.49999), static_cast<T>(mat.poissons_ratio)));
        G_eff = E / (static_cast<T>(2.0) * (static_cast<T>(1.0) + nu));
    }

    if (model == MPMMaterialModel::SteinbergGuinan) {
        const T eta = std::max(static_cast<T>(0.1), static_cast<T>(1.0) / J);
        const T g_fac = static_cast<T>(1.0) + static_cast<T>(mat.sg_bp) * std::max(static_cast<T>(0.0), p_hydro) * std::pow(eta, static_cast<T>(-1.0 / 3.0));
        G_eff *= std::max(static_cast<T>(0.05), g_fac);
    }

    const T c_sq = (K_eff + static_cast<T>(4.0 / 3.0) * G_eff) / rho;
    return std::sqrt(std::max(static_cast<T>(1.0), c_sq));
}

template <typename T>
struct ConstitutiveDispatcher3D {
    template <typename MatType>
    HD_MAT_FUNC static void applyDeformationGradientUpdate(
        const T L_grad[3][3], T dt, T F[3][3]
    ) {
        T inc[3][3];
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                inc[i][j] = ((i == j) ? static_cast<T>(1.0) : static_cast<T>(0.0)) + L_grad[i][j] * dt;

        T F_new[3][3]{};
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                F_new[i][j] = inc[i][0] * F[0][j] + inc[i][1] * F[1][j] + inc[i][2] * F[2][j];

        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                F[i][j] = F_new[i][j];
    }

    template <typename MatType>
    HD_MAT_FUNC static void computeFailedDebrisEnvelope(
        const MatType& mat,
        const ConstitutiveState3D<T>& state,
        T& p_comp,
        T& q_max
    ) {
        const MPMMaterialModel model = mat.material_model;
        const bool is_concrete = isConcreteModel(model);
        const bool is_geo = isGeomaterialModel(model);
        const T J_eff = std::max(static_cast<T>(0.05), state.J);
        p_comp = static_cast<T>(0.0);

        T c_residual = static_cast<T>(0.0);
        T sigma_t_rubble = static_cast<T>(0.0);
        if (is_concrete) {
            const T c0 = std::max(static_cast<T>(0.04) * static_cast<T>(mat.fc), static_cast<T>(0.8e6));
            const T ep_debris = std::max(static_cast<T>(0.0), state.ep_bar - static_cast<T>(0.01));
            c_residual = c0 * std::exp(-ep_debris / static_cast<T>(0.08));
            sigma_t_rubble = std::min(c_residual * static_cast<T>(0.20), static_cast<T>(0.10) * static_cast<T>(mat.ft));
        }

        if (J_eff < static_cast<T>(1.0)) {
            if (usesMieGruneisenEOS(model) && mat.mg_c0 > 0.0f) {
                const T mu_vol = (static_cast<T>(1.0) - J_eff) / std::max(static_cast<T>(0.25), J_eff);
                p_comp = std::max(
                    static_cast<T>(0.0),
                    mie_gruneisen_compression_pressure<T>(
                        static_cast<T>(mat.density), static_cast<T>(mat.mg_c0),
                        static_cast<T>(mat.mg_s), static_cast<T>(mat.mg_gamma0), mu_vol, static_cast<T>(0.0)
                    )
                );
            } else {
                const T E_mod = mat.youngs_modulus > 0.0f ? static_cast<T>(mat.youngs_modulus) : static_cast<T>(30.0e9);
                const T nu = std::max(static_cast<T>(0.01), std::min(static_cast<T>(0.49), static_cast<T>(mat.poissons_ratio)));
                const T K_parent = E_mod / (static_cast<T>(3.0) * (static_cast<T>(1.0) - static_cast<T>(2.0) * nu));
                p_comp = K_parent * (static_cast<T>(1.0) - J_eff) / std::max(static_cast<T>(0.01), J_eff);
            }
        } else if (is_concrete && sigma_t_rubble > static_cast<T>(0.0)) {
            const T E_mod = mat.youngs_modulus > 0.0f ? static_cast<T>(mat.youngs_modulus) : static_cast<T>(30.0e9);
            const T nu = std::max(static_cast<T>(0.01), std::min(static_cast<T>(0.49), static_cast<T>(mat.poissons_ratio)));
            const T K_parent = E_mod / (static_cast<T>(3.0) * (static_cast<T>(1.0) - static_cast<T>(2.0) * nu));
            const T p_unconf = K_parent * (static_cast<T>(1.0) - J_eff) / std::max(static_cast<T>(0.01), J_eff);
            p_comp = std::max(p_unconf, -sigma_t_rubble);
        }

        q_max = c_residual;
        if (is_concrete || is_geo) {
            q_max = c_residual + static_cast<T>(0.60) * std::max(static_cast<T>(0.0), p_comp);
        } else if (model == MPMMaterialModel::JohnsonCookMieGruneisen ||
                   model == MPMMaterialModel::SteinbergGuinan ||
                   model == MPMMaterialModel::Hypoelastic ||
                   model == MPMMaterialModel::LinearElastic) {
            const T sig_y = (model == MPMMaterialModel::JohnsonCookMieGruneisen)
                ? static_cast<T>(mat.jc_A)
                : ((model == MPMMaterialModel::SteinbergGuinan) ? static_cast<T>(mat.sg_Y0) : static_cast<T>(mat.yield_stress));
            const bool melted = usesMieGruneisenEOS(model) && (mat.T_melt > mat.T_room) &&
                                (state.temperature >= static_cast<T>(mat.T_melt));
            q_max = fractured_metal_residual_strength<T>(p_comp, sig_y, melted);

            // Crack-band residual cohesion of failed Johnson-Cook debris (opt-in, JC only).
            // Linear softening in the volume ratio: s(J) = s0 * (J_b - J) / (J_b - 1) for 1 <= J < J_b.
            // Dissipated energy per unit volume = s0 * (J_b - 1) / 2; across a band of one cell (h) this
            // equals G_c when s0 = 2 * G_c / (h * (J_b - 1)), so the fracture energy per crack area is
            // independent of mesh size. s0 is capped at the intact yield A. Cohesion vanishes at J >= J_b
            // (bulked fragments are physically disconnected) and for molten material.
            if (model == MPMMaterialModel::JohnsonCookMieGruneisen && mat.enable_failed_cohesion && !melted &&
                mat.cell_dx > 0.0f && mat.cohesive_fracture_energy > 0.0f) {
                const T J_b = std::max(static_cast<T>(1.01), static_cast<T>(mat.failed_bulking_limit));
                if (J_eff >= static_cast<T>(1.0) && J_eff < J_b) {
                    const T s0 = std::min(std::max(sig_y, static_cast<T>(0.0)),
                        static_cast<T>(2.0) * static_cast<T>(mat.cohesive_fracture_energy) /
                        (static_cast<T>(mat.cell_dx) * (J_b - static_cast<T>(1.0))));
                    const T s_coh = s0 * (J_b - J_eff) / (J_b - static_cast<T>(1.0));
                    p_comp = -s_coh;                 // tensile cohesion (negative pressure)
                    q_max = std::max(q_max, s_coh);  // shear cohesion
                }
            }
        }
    }

    template <typename MatType>
    HD_MAT_FUNC static void clampFailedDeviatoricTransition(
        const MatType& mat,
        ConstitutiveState3D<T>& state,
        const T s_dev_in[3][3]
    ) {
        state.has_failed = true;
        state.damage = static_cast<T>(1.0);
        T p_comp = static_cast<T>(0.0), q_max = static_cast<T>(0.0);
        computeFailedDebrisEnvelope(mat, state, p_comp, q_max);

        if (q_max <= static_cast<T>(1.0e-5)) {
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c)
                    state.sigma[r][c] = (r == c) ? -p_comp : static_cast<T>(0.0);
            return;
        }

        T s_sq = static_cast<T>(0.0);
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c)
                s_sq += s_dev_in[r][c] * s_dev_in[r][c];
        const T q_cur = std::sqrt(std::max(static_cast<T>(0.0), static_cast<T>(1.5) * s_sq));
        const T scale = (q_cur > q_max && q_cur > static_cast<T>(1.0e-7)) ? (q_max / q_cur) : static_cast<T>(1.0);
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c)
                state.sigma[r][c] = s_dev_in[r][c] * scale - ((r == c) ? p_comp : static_cast<T>(0.0));
    }

    template <typename MatType>
    HD_MAT_FUNC static void handleFailedDebris(
        const MatType& mat,
        ConstitutiveState3D<T>& state,
        const T deps[3][3],
        const T W_spin[3][3],
        T dt
    ) {
        state.has_failed = true;
        state.damage = static_cast<T>(1.0);

        T p_comp = static_cast<T>(0.0), q_max = static_cast<T>(0.0);
        computeFailedDebrisEnvelope(mat, state, p_comp, q_max);

        if (q_max <= static_cast<T>(1.0e-5)) {
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c)
                    state.sigma[r][c] = (r == c) ? -p_comp : static_cast<T>(0.0);
            return;
        }

        const T E_mod = mat.youngs_modulus > 0.0f ? static_cast<T>(mat.youngs_modulus) : static_cast<T>(30.0e9);
        const T nu = std::max(static_cast<T>(0.01), std::min(static_cast<T>(0.49), static_cast<T>(mat.poissons_ratio)));
        const T mu_parent = static_cast<T>(0.05) * (E_mod / (static_cast<T>(2.0) * (static_cast<T>(1.0) + nu)));
        const T tr_deps = deps[0][0] + deps[1][1] + deps[2][2];

        T R[3][3], sig_rot[3][3];
        compute_cayley_rotation(W_spin, dt, R);
        rotate_tensor_orthogonal(R, state.sigma, sig_rot);

        T s_trial[3][3];
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) {
                const T d_dev = deps[r][c] - ((r == c) ? tr_deps / static_cast<T>(3.0) : static_cast<T>(0.0));
                s_trial[r][c] = sig_rot[r][c] + static_cast<T>(2.0) * mu_parent * d_dev;
            }
        }
        const T press_s = -(s_trial[0][0] + s_trial[1][1] + s_trial[2][2]) / static_cast<T>(3.0);
        for (int r = 0; r < 3; ++r) s_trial[r][r] += press_s;

        T s_sq = static_cast<T>(0.0);
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c)
                s_sq += s_trial[r][c] * s_trial[r][c];
        const T q_trial = std::sqrt(std::max(static_cast<T>(0.0), static_cast<T>(1.5) * s_sq));
        const T scale = (q_trial > q_max && q_trial > static_cast<T>(1.0e-7)) ? (q_max / q_trial) : static_cast<T>(1.0);
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) {
                state.sigma[r][c] = s_trial[r][c] * scale - ((r == c) ? p_comp : static_cast<T>(0.0));
            }
        }
    }

    // Physical hydrostatic cavitation spall limit for ductile metals:
    //   - When explicit stress erosion is enabled, honor the user's explicit hydrostatic tension limit directly.
    //   - Otherwise, prevent quasi-static uniaxial UTS values stored in tensile_failure_stress from prematurely
    //     capping 3D hydrostatic tension (and zeroing bulk tangent modulus) below the Bishop-Hill-Mott
    //     elastic-plastic spherical void cavitation threshold: p_cav = (2/3) * Y0 * [1 + ln(2 * G / Y0)].
    HD_MAT_FUNC static T computeCavitationSpallLimit(
        T Y0_unscaled,
        T G_shear,
        T tensile_fail_base,
        bool enable_stress_erosion,
        T scatter_aniso,
        T aniso_only = static_cast<T>(1.0)
    ) {
        if (enable_stress_erosion && tensile_fail_base > static_cast<T>(0.0)) {
            return tensile_fail_base;
        }
        // When a caller explicitly specifies a tensile cutoff below yield (e.g. weak plane, brazed joint,
        // brittle cast alloy, or explicit low-stress spall test where tensile_failure_stress < 0.95 * Y0),
        // it cannot be a ductile metal's uniaxial UTS (which always satisfies UTS >= Y0); honor it directly.
        if (tensile_fail_base > static_cast<T>(0.0) &&
            tensile_fail_base < static_cast<T>(0.95) * Y0_unscaled * scatter_aniso) {
            return tensile_fail_base;
        }
        const T Y_pos = std::max(static_cast<T>(1.0e5), Y0_unscaled);
        const T ratio = std::max(static_cast<T>(1.0), (static_cast<T>(2.0) * G_shear) / Y_pos);
        const T p_cav_hill = (static_cast<T>(2.0) / static_cast<T>(3.0)) * Y_pos *
            (static_cast<T>(1.0) + std::log(ratio)) * aniso_only;
        return std::max(tensile_fail_base, p_cav_hill);
    }

    // Mesh-objective, timestep-invariant Hillerborg / Grady fracture-energy spall evolution:
    //   Replaces arbitrary per-step damage jumps with volumetric separation work G_c / h_elem so that
    //   elastic unloading waves cannot trigger zero-energy {100} grid-plane brittle cleavage unzipping.
    template <typename MatType>
    HD_MAT_FUNC static void advanceSpallFractureEnergyDamage(
        const MatType& mat,
        ConstitutiveState3D<T>& state,
        T neg_p_raw,
        T p_spall_limit,
        T tr_deps,
        T h_elem,
        T K_bulk
    ) {
        if (p_spall_limit <= static_cast<T>(0.0)) return;
        if (mat.enable_stress_erosion) {
            if (neg_p_raw > p_spall_limit) {
                state.damage = std::max(state.damage, std::min(neg_p_raw / p_spall_limit, static_cast<T>(1.0)));
            }
        } else if (tr_deps > static_cast<T>(0.0)) {
            const T p_env = p_spall_limit * std::max(static_cast<T>(0.0), static_cast<T>(1.0) - state.damage);
            if (neg_p_raw <= p_env) return;
            const T G_c = std::max(static_cast<T>(100.0), static_cast<T>(mat.cohesive_fracture_energy));
            const T h_char = std::max(static_cast<T>(1.0e-5), h_elem);
            const T eps_v_spall = std::max(static_cast<T>(0.02),
                (static_cast<T>(2.0) * G_c) / std::max(static_cast<T>(1.0), p_spall_limit * h_char));
            const T K_tens = (usesMieGruneisenEOS(mat.material_model) && mat.mg_c0 > 0.0f)
                ? (static_cast<T>(mat.density) * static_cast<T>(mat.mg_c0) * static_cast<T>(mat.mg_c0))
                : K_bulk;
            const T J_cur = std::max(static_cast<T>(0.25), state.J);
            const T dp_step = std::max(static_cast<T>(1.0), (K_tens * tr_deps) / J_cur);
            const T f_above = std::min(static_cast<T>(1.0), std::max(static_cast<T>(0.0), (neg_p_raw - p_env) / dp_step));
            state.damage = std::min(static_cast<T>(1.0), state.damage + (f_above * tr_deps) / eps_v_spall);
        }
    }

    template <typename MatType>
    HD_MAT_FUNC static void step(
        const MatType& mat,
        ConstitutiveState3D<T>& state,
        const T deps[3][3],
        const T W_spin[3][3],
        const T L_grad[3][3],
        T dt,
        T h_elem,
        T weibull_factor = static_cast<T>(1.0),
        bool rotate_and_advance_kinematics = true,
        T ep_nonlocal = static_cast<T>(-1.0)
    ) {
        const MPMMaterialModel model = mat.material_model;
        const T dt_safe = std::max(static_cast<T>(1.0e-12), dt);
        const T tr_deps = deps[0][0] + deps[1][1] + deps[2][2];

        if (state.has_failed && model != MPMMaterialModel::JohnsonHolmquistJH2) {
            handleFailedDebris(mat, state, deps, W_spin, dt);
            return;
        }

        // --- 1. Tait Water / Weakly Compressible Shock Fluid ---
        if (model == MPMMaterialModel::TaitWater) {
            const T rho0 = std::max(static_cast<T>(1.0), static_cast<T>(mat.tait_rho0));
            T p_hydro = static_cast<T>(0.0);
            T sig_tait[3][3]{};
            update_constitutive_tait_fluid<T>(
                static_cast<T>(mat.tait_B), static_cast<T>(mat.tait_gamma), rho0,
                static_cast<T>(mat.tait_viscosity), static_cast<T>(mat.tait_p_cav),
                static_cast<T>(mat.tait_gruneisen), mat.tait_variant,
                state.J, dt, h_elem, state.e_internal, deps, sig_tait, p_hydro,
                mat.bulk_viscosity_b1 > 0.0f ? static_cast<T>(mat.bulk_viscosity_b1) : static_cast<T>(0.06),
                mat.bulk_viscosity_b2 > 0.0f ? static_cast<T>(mat.bulk_viscosity_b2) : static_cast<T>(1.20),
                static_cast<T>(mat.tait_p0)
            );
            const T rho_p = rho0 / std::max(static_cast<T>(0.05), state.J);
            T work_rate = static_cast<T>(0.0);
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c)
                    work_rate += sig_tait[r][c] * (deps[r][c] / dt_safe);
            state.e_internal = std::max(static_cast<T>(0.0), state.e_internal + (work_rate / rho_p) * dt);
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c)
                    state.sigma[r][c] = sig_tait[r][c];
            return;
        }

        // --- 1b. Ideal Gas EOS (Continuum Particle / Lagrangian Air) ---
        if (model == MPMMaterialModel::IdealGas) {
            const T gamma_g = static_cast<T>(mat.ideal_gamma > 1.0f ? mat.ideal_gamma : ((mat.tait_gamma > 1.0f && mat.tait_gamma < 5.0f) ? mat.tait_gamma : 1.4f));
            const T rho0 = std::max(static_cast<T>(0.01), static_cast<T>(mat.density));
            const T J_eff = std::max(static_cast<T>(0.02), state.J);
            const T rho = rho0 / J_eff;
            const T p0 = static_cast<T>(mat.tait_p0 > 0.0f ? mat.tait_p0 : 101325.0f);
            if (state.e_internal <= static_cast<T>(0.0)) {
                state.e_internal = p0 / ((gamma_g - static_cast<T>(1.0)) * rho0);
            }
            const T p_caloric = (gamma_g - static_cast<T>(1.0)) * rho * state.e_internal;
            const T tr_D = tr_deps / dt_safe;
            const T c_gas = std::sqrt(std::max(static_cast<T>(1.0), gamma_g * std::max(static_cast<T>(100.0), p_caloric) / rho));
            T q_visc_g = static_cast<T>(0.0);
            if (tr_D < static_cast<T>(0.0)) {
                const T b1_v = mat.bulk_viscosity_b1 > 0.0f ? static_cast<T>(mat.bulk_viscosity_b1) : static_cast<T>(0.06);
                const T b2_v = mat.bulk_viscosity_b2 > 0.0f ? static_cast<T>(mat.bulk_viscosity_b2) : static_cast<T>(1.20);
                q_visc_g = b1_v * rho * c_gas * h_elem * (-tr_D) + b2_v * rho * h_elem * h_elem * tr_D * tr_D;
            }
            const T p_tot = std::max(static_cast<T>(0.0), p_caloric + q_visc_g);
            state.e_internal = std::max(static_cast<T>(1.0), state.e_internal - (p_tot / rho) * tr_deps);
            const T p_new = std::max(static_cast<T>(0.0), (gamma_g - static_cast<T>(1.0)) * rho * state.e_internal + q_visc_g);
            const T mu_air = (mat.tait_viscosity > 0.0f && mat.tait_viscosity < 1.0e-3f) ? static_cast<T>(mat.tait_viscosity) : static_cast<T>(1.81e-5);
            for (int r = 0; r < 3; ++r) {
                for (int c = 0; c < 3; ++c) {
                    const T d_dev_rc = (deps[r][c] - ((r == c) ? tr_deps / static_cast<T>(3.0) : static_cast<T>(0.0))) / dt_safe;
                    state.sigma[r][c] = static_cast<T>(2.0) * mu_air * d_dev_rc - ((r == c) ? p_new : static_cast<T>(0.0));
                }
            }
            return;
        }

        // --- 2. Hyperelastic Finite Strain Models (Yeoh & Mooney-Rivlin using total F) ---
        if (model == MPMMaterialModel::HyperelasticYeoh ||
            model == MPMMaterialModel::HyperelasticMooneyRivlin) {
            if (rotate_and_advance_kinematics) {
                applyDeformationGradientUpdate<MatType>(L_grad, dt, state.F_total);
                state.J = std::max(static_cast<T>(1.0e-4), mat3_det(state.F_total));
            }
            if (model == MPMMaterialModel::HyperelasticYeoh) {
                update_constitutive_yeoh<T>(
                    static_cast<T>(mat.yeoh_c10), static_cast<T>(mat.yeoh_c20),
                    static_cast<T>(mat.yeoh_c30), static_cast<T>(mat.k_bulk),
                    state.F_total, state.sigma
                );
            } else {
                update_constitutive_mooney_rivlin<T>(
                    static_cast<T>(mat.mr_c10), static_cast<T>(mat.mr_c01),
                    static_cast<T>(mat.k_bulk),
                    state.F_total, state.sigma
                );
            }
            return;
        }

        // --- Prepare Rotated Stress Frame for Hypoelastic / Elastoplastic / Brittle Formulations ---
        T sig_base[3][3];
        T R_rot[3][3];
        if (rotate_and_advance_kinematics) {
            compute_cayley_rotation(W_spin, dt, R_rot);
            rotate_tensor_orthogonal(R_rot, state.sigma, sig_base);
        } else {
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c) {
                    sig_base[r][c] = state.sigma[r][c];
                    R_rot[r][c] = (r == c) ? static_cast<T>(1.0) : static_cast<T>(0.0);
                }
        }

        const T E_mod = std::max(static_cast<T>(1.0e3), static_cast<T>(mat.youngs_modulus));
        const T nu = std::max(static_cast<T>(0.0), std::min(static_cast<T>(0.49999), static_cast<T>(mat.poissons_ratio)));
        const T G_shear = E_mod / (static_cast<T>(2.0) * (static_cast<T>(1.0) + nu));
        const T K_bulk = E_mod / (static_cast<T>(3.0) * (static_cast<T>(1.0) - static_cast<T>(2.0) * nu));

        T deps_dev[3][3];
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c)
                deps_dev[r][c] = deps[r][c] - ((r == c) ? tr_deps / static_cast<T>(3.0) : static_cast<T>(0.0));

        const T eps_dot_eq = std::sqrt(std::max(static_cast<T>(0.0), (static_cast<T>(2.0) / static_cast<T>(3.0)) * (
            deps_dev[0][0] * deps_dev[0][0] + deps_dev[1][1] * deps_dev[1][1] + deps_dev[2][2] * deps_dev[2][2] +
            static_cast<T>(2.0) * (deps_dev[0][1] * deps_dev[0][1] + deps_dev[0][2] * deps_dev[0][2] + deps_dev[1][2] * deps_dev[1][2])
        ))) / dt_safe;
        // Microstructural Weibull flaw multiplier w_factor:
        //   - Ductile & shock metals: scales fracture loci (eps_f, eps_asb, erosion strain, cleavage spall) ONLY;
        //     bulk lattice dislocation flow stress remains exact (zero artificial yield cliffs or triaxiality bias).
        //   - Brittle ceramics, concrete, rock, geomaterials & cellular foams: scales flaw-governed strength envelopes
        //     and concrete fracture energy G_f proportionally (preserving cohesive opening displacement delta_u = 2*G_f/f_t).
        const T w_factor = (mat.enable_heterogeneity && weibull_factor > static_cast<T>(1.0e-3)) ? weibull_factor : static_cast<T>(1.0);
        // Exact integral-conserving spherical nonlocal damage increment (Pijaudier-Cabot & Bazant 1987):
        //   ep_drive = 0.35 * ep_bar + 0.65 * ep_nonlocal
        //   delta_ep_dmg = max(0, ep_drive - state.ep_nl_prev)
        // Because ep_nonlocal is a mass-weighted spherical Gaussian average of ep_bar,
        //   integral(delta_ep_dmg dm) == integral(delta_ep_local dm) identically:
        // zero lost damage work, zero artificial strengthening, and full isotropic shoulder transfer.
        auto nonlocalDamageInc = [&](T d_ep_local, T ep_bar_cur) -> T {
            if (ep_nonlocal < static_cast<T>(0.0)) {
                return d_ep_local;
            }
            const T ep_drive = static_cast<T>(0.35) * ep_bar_cur + static_cast<T>(0.65) * ep_nonlocal;
            const T d_ep_nl = std::max(static_cast<T>(0.0), ep_drive - state.ep_nl_prev);
            if (ep_drive > state.ep_nl_prev) {
                state.ep_nl_prev = ep_drive;
            }
            return d_ep_nl;
        };
        const T h_c = (h_elem > static_cast<T>(1.0e-6))
            ? h_elem
            : (mat.cdp_l_ch > 0.0f ? static_cast<T>(mat.cdp_l_ch) : static_cast<T>(0.05));

        // --- 3. Linear Elastic ---
        if (model == MPMMaterialModel::LinearElastic) {
            T s_trial[3][3];
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c)
                    s_trial[r][c] = sig_base[r][c] + static_cast<T>(2.0) * G_shear * deps_dev[r][c];
            const T p_s = -(s_trial[0][0] + s_trial[1][1] + s_trial[2][2]) / static_cast<T>(3.0);
            for (int r = 0; r < 3; ++r) s_trial[r][r] += p_s;

            const T J_eff = std::max(static_cast<T>(0.01), state.J);
            const T p_hydro = K_bulk * (static_cast<T>(1.0) - J_eff) / J_eff;
            for (int r = 0; r < 3; ++r) s_trial[r][r] -= p_hydro;
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c)
                    state.sigma[r][c] = s_trial[r][c];
            return;
        }

        // --- 4. Hill48 Orthotropic Plasticity with Corotational Local Frame ---
        if (model == MPMMaterialModel::Hill48Orthotropic) {
            if (rotate_and_advance_kinematics) {
                const T a_rot[3] = {
                    R_rot[0][0] * state.hill_a[0] + R_rot[0][1] * state.hill_a[1] + R_rot[0][2] * state.hill_a[2],
                    R_rot[1][0] * state.hill_a[0] + R_rot[1][1] * state.hill_a[1] + R_rot[1][2] * state.hill_a[2],
                    R_rot[2][0] * state.hill_a[0] + R_rot[2][1] * state.hill_a[1] + R_rot[2][2] * state.hill_a[2]
                };
                const T b_rot[3] = {
                    R_rot[0][0] * state.hill_b[0] + R_rot[0][1] * state.hill_b[1] + R_rot[0][2] * state.hill_b[2],
                    R_rot[1][0] * state.hill_b[0] + R_rot[1][1] * state.hill_b[1] + R_rot[1][2] * state.hill_b[2],
                    R_rot[2][0] * state.hill_b[0] + R_rot[2][1] * state.hill_b[1] + R_rot[2][2] * state.hill_b[2]
                };
                for (int k = 0; k < 3; ++k) {
                    state.hill_a[k] = a_rot[k];
                    state.hill_b[k] = b_rot[k];
                }
            }
            T Q[3][3];
            orthonormalize_hill_triad(state.hill_a, state.hill_b, Q);
            T deps_loc[3][3], sig_loc[3][3];
            mat3_rotate_to_local(Q, deps, deps_loc);
            mat3_rotate_to_local(Q, sig_base, sig_loc);

            update_constitutive_hill48<T>(
                static_cast<T>(mat.hill_F), static_cast<T>(mat.hill_G), static_cast<T>(mat.hill_H),
                static_cast<T>(mat.hill_L), static_cast<T>(mat.hill_M), static_cast<T>(mat.hill_N),
                static_cast<T>(mat.hill_sigma_y0), deps_loc, sig_loc, state.ep_bar,
                E_mod, nu, static_cast<T>(mat.hardening_modulus)
            );
            mat3_rotate_to_global(Q, sig_loc, state.sigma);
            const T erode_hill = ((mat.erosion_strain > 0.0f) ? static_cast<T>(mat.erosion_strain) : static_cast<T>(mat.failure_strain)) * w_factor;
            if (mat.enable_strain_erosion && erode_hill > static_cast<T>(0.0)) {
                const T ep_erode_h = (ep_nonlocal >= static_cast<T>(0.0))
                    ? (static_cast<T>(0.35) * state.ep_bar + static_cast<T>(0.65) * ep_nonlocal)
                    : state.ep_bar;
                state.damage = std::max(state.damage, std::max(static_cast<T>(0.0), std::min(static_cast<T>(1.0), ep_erode_h / erode_hill)));
                if (state.damage >= static_cast<T>(1.0)) {
                    T p_h = -(state.sigma[0][0] + state.sigma[1][1] + state.sigma[2][2]) / static_cast<T>(3.0);
                    T s_h[3][3];
                    for (int r = 0; r < 3; ++r)
                        for (int c = 0; c < 3; ++c)
                            s_h[r][c] = state.sigma[r][c] + ((r == c) ? p_h : static_cast<T>(0.0));
                    clampFailedDeviatoricTransition(mat, state, s_h);
                }
            }
            return;
        }

        // --- 5. Concrete Damage Plasticity (CDP) with Spectral Crack Closure ---
        if (model == MPMMaterialModel::ConcreteDamagePlasticity) {
            const T f_t0 = std::max(static_cast<T>(1.0e3), static_cast<T>(mat.cdp_f_t0) * w_factor);
            const T f_c0 = std::max(static_cast<T>(1.0e4), static_cast<T>(mat.cdp_f_c0) * w_factor);
            const T G_f_cdp = std::max(static_cast<T>(1.0e-3), static_cast<T>(mat.cdp_g_f) * w_factor);
            const T l_ch_cdp = mat.directional_crack_band
                ? h_c
                : (mat.cdp_l_ch > 0.0f ? static_cast<T>(mat.cdp_l_ch) : h_c);

            T ep_t = std::max(static_cast<T>(0.0), state.lambda);
            T ep_c = std::max(static_cast<T>(0.0), state.ep_bar - ep_t);
            const T eps_t_init = f_t0 / (E_mod + static_cast<T>(1.0e-12));
            const T eps_t_u = (static_cast<T>(2.0) * G_f_cdp) / (f_t0 * std::max(static_cast<T>(1.0e-5), l_ch_cdp) + static_cast<T>(1.0e-12));
            const T eps_t_span = std::max(static_cast<T>(0.2) * eps_t_init, eps_t_u - eps_t_init);
            T d_t = (ep_t > eps_t_init)
                ? std::min(static_cast<T>(0.99), (ep_t - eps_t_init) / (eps_t_span + static_cast<T>(1.0e-12)))
                : static_cast<T>(0.0);
            const T eps_c_peak = f_c0 / (E_mod + static_cast<T>(1.0e-12));
            T d_c = (ep_c > eps_c_peak)
                ? std::min(static_cast<T>(0.95), (ep_c - eps_c_peak) / (static_cast<T>(4.0) * eps_c_peak + static_cast<T>(1.0e-12)))
                : static_cast<T>(0.0);

            update_constitutive_cdp<T>(
                E_mod, nu, f_t0, f_c0, G_f_cdp, l_ch_cdp,
                deps, sig_base, d_t, d_c, ep_t, ep_c
            );

            state.lambda = ep_t;
            state.ep_bar = ep_t + ep_c;
            state.damage = std::max(d_t, d_c);
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c)
                    state.sigma[r][c] = sig_base[r][c];
            return;
        }

        // --- 6. Geomaterial Models: Drucker-Prager, Mohr-Coulomb, GeologicalCap, Hoek-Brown ---
        if (isGeomaterialModel(model)) {
            const T deg_to_rad = static_cast<T>(0.01745329251994329577);
            DruckerPragerParams<T> dp;
            dp.cohesion = static_cast<T>(mat.dp_cohesion) * w_factor;
            dp.friction_angle = static_cast<T>(mat.dp_friction_angle) * deg_to_rad;
            dp.dilatancy_angle = static_cast<T>(mat.dp_dilatancy_angle) * deg_to_rad;
            dp.tensile_cutoff = static_cast<T>(mat.dp_tensile_cutoff) * w_factor;
            dp.H_plastic = static_cast<T>(mat.dp_hardening_modulus);

            if (model == MPMMaterialModel::MohrCoulomb) {
                update_constitutive_mohr_coulomb<T>(E_mod, nu, dp, deps, sig_base, state.ep_bar);
                for (int r = 0; r < 3; ++r)
                    for (int c = 0; c < 3; ++c)
                        state.sigma[r][c] = sig_base[r][c];
                return;
            }
            if (model == MPMMaterialModel::HoekBrownRock) {
                const T sci = (mat.hb_sigma_ci > 0.0f ? static_cast<T>(mat.hb_sigma_ci) : std::max(static_cast<T>(1.0e6), static_cast<T>(mat.fc))) * w_factor;
                update_constitutive_hoek_brown<T>(
                    E_mod, nu, sci, static_cast<T>(mat.hb_mi),
                    static_cast<T>(mat.hb_gsi), static_cast<T>(mat.hb_D),
                    dp.dilatancy_angle, dp.tensile_cutoff, deps, sig_base, state.ep_bar
                );
                for (int r = 0; r < 3; ++r)
                    for (int c = 0; c < 3; ++c)
                        state.sigma[r][c] = sig_base[r][c];
                return;
            }

            // DruckerPragerSoil and GeologicalCap operate on (p_hydro, s_dev)
            T p_hydro = -(sig_base[0][0] + sig_base[1][1] + sig_base[2][2]) / static_cast<T>(3.0);
            T s_dev[3][3];
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c)
                    s_dev[r][c] = sig_base[r][c] + ((r == c) ? p_hydro : static_cast<T>(0.0));

            if (model == MPMMaterialModel::GeologicalCap) {
                update_constitutive_geological_cap<T>(
                    E_mod, nu, dp,
                    static_cast<T>(mat.cap_X0), static_cast<T>(mat.cap_W),
                    static_cast<T>(mat.cap_D1), static_cast<T>(mat.cap_D2), static_cast<T>(mat.cap_R),
                    deps, s_dev, p_hydro, state.lambda, state.ep_bar
                );
            } else {
                update_constitutive_drucker_prager<T>(
                    E_mod, nu, dp, deps, s_dev, p_hydro, state.ep_bar
                );
            }
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c)
                    state.sigma[r][c] = s_dev[r][c] - ((r == c) ? p_hydro : static_cast<T>(0.0));
            return;
        }

        // --- 7. Deshpande-Fleck Crushable Foam ---
        if (model == MPMMaterialModel::CrushableFoam) {
            T p_hydro = -(sig_base[0][0] + sig_base[1][1] + sig_base[2][2]) / static_cast<T>(3.0);
            T s_dev[3][3];
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c)
                    s_dev[r][c] = sig_base[r][c] + ((r == c) ? p_hydro : static_cast<T>(0.0));

            const T plateau = (mat.foam_plateau_stress > 0.0f ? static_cast<T>(mat.foam_plateau_stress) : static_cast<T>(mat.yield_stress)) * w_factor;
            const T t_cut = static_cast<T>(mat.dp_tensile_cutoff > 0.0f ? mat.dp_tensile_cutoff : mat.tensile_failure_stress);
            update_constitutive_crushable_foam<T>(
                E_mod, nu, plateau,
                static_cast<T>(mat.foam_densification_strain),
                static_cast<T>(mat.foam_alpha),
                static_cast<T>(mat.foam_hardening),
                t_cut, deps, s_dev, p_hydro, state.lambda, state.ep_bar
            );
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c)
                    state.sigma[r][c] = s_dev[r][c] - ((r == c) ? p_hydro : static_cast<T>(0.0));
            return;
        }

        // --- 8. Johnson-Holmquist II (JH-2) Ceramics & Brittle Glass ---
        if (model == MPMMaterialModel::JohnsonHolmquistJH2) {
            T p_hydro = -(sig_base[0][0] + sig_base[1][1] + sig_base[2][2]) / static_cast<T>(3.0);
            T s_dev[3][3];
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c)
                    s_dev[r][c] = sig_base[r][c] + ((r == c) ? p_hydro : static_cast<T>(0.0));

            const T K1_val = mat.jh2_K1 > 0.0f ? static_cast<T>(mat.jh2_K1) : K_bulk;
            update_constitutive_jh2<T>(
                G_shear, eps_dot_eq, state.J,
                static_cast<T>(mat.jh2_sigma_hel) * w_factor,
                static_cast<T>(mat.jh2_p_hel),
                static_cast<T>(mat.jh2_t_max) * w_factor,
                static_cast<T>(mat.jh2_A), static_cast<T>(mat.jh2_N),
                static_cast<T>(mat.jh2_B), static_cast<T>(mat.jh2_M),
                static_cast<T>(mat.jh2_C), static_cast<T>(mat.jh2_D1),
                static_cast<T>(mat.jh2_D2), K1_val,
                static_cast<T>(mat.jh2_K2), static_cast<T>(mat.jh2_K3),
                static_cast<T>(mat.jh2_beta),
                deps, s_dev, p_hydro, state.ep_bar, state.damage, state.lambda
            );
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c)
                    state.sigma[r][c] = s_dev[r][c] - ((r == c) ? p_hydro : static_cast<T>(0.0));
            return;
        }

        // --- 9. Steinberg-Guinan High-Pressure Shock Metal (*MAT_011) ---
        if (model == MPMMaterialModel::SteinbergGuinan) {
            const T J_eff = std::max(static_cast<T>(0.25), state.J);
            const T mu_vol = (static_cast<T>(1.0) - J_eff) / J_eff;
            T p_hydro = (mu_vol > static_cast<T>(0.0) && mat.mg_c0 > 0.0f)
                ? mie_gruneisen_compression_pressure<T>(
                    static_cast<T>(mat.density), static_cast<T>(mat.mg_c0),
                    static_cast<T>(mat.mg_s), static_cast<T>(mat.mg_gamma0), mu_vol, state.e_internal)
                : ((mat.mg_c0 > 0.0f) ? (static_cast<T>(mat.density) * static_cast<T>(mat.mg_c0) * static_cast<T>(mat.mg_c0) * mu_vol)
                                      : (K_bulk * mu_vol));

            const T p_s = -(sig_base[0][0] + sig_base[1][1] + sig_base[2][2]) / static_cast<T>(3.0);
            T s_dev[3][3];
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c)
                    s_dev[r][c] = sig_base[r][c] + ((r == c) ? p_s : static_cast<T>(0.0));

            const T d_soft_sg = (state.damage > static_cast<T>(0.70))
                ? std::min(static_cast<T>(1.0), (state.damage - static_cast<T>(0.70)) / static_cast<T>(0.30))
                : static_cast<T>(0.0);
            const T dmg_scale_sg = std::max(static_cast<T>(0.05), static_cast<T>(1.0) - d_soft_sg * std::sqrt(d_soft_sg));
            const T sg_Y0 = (mat.sg_Y0 > 0.0f ? static_cast<T>(mat.sg_Y0) : static_cast<T>(mat.yield_stress)) * dmg_scale_sg;
            const T sg_Ymax = static_cast<T>(mat.sg_Ymax) * dmg_scale_sg;
            const T ep_prev = state.ep_bar;

            update_constitutive_steinberg_guinan<T>(
                G_shear, state.temperature, static_cast<T>(mat.T_melt), J_eff,
                sg_Y0, sg_Ymax, static_cast<T>(mat.sg_beta), static_cast<T>(mat.sg_n),
                static_cast<T>(mat.sg_bp), static_cast<T>(mat.sg_bT), p_hydro,
                deps, s_dev, state.ep_bar
            );

            const T d_ep = std::max(static_cast<T>(0.0), state.ep_bar - ep_prev);
            if (d_ep > static_cast<T>(0.0) && mat.density > 0.0f && mat.Cp > 0.0f) {
                const T q_y = std::max(sg_Y0, std::sqrt(static_cast<T>(1.5) * (
                    s_dev[0][0]*s_dev[0][0] + s_dev[1][1]*s_dev[1][1] + s_dev[2][2]*s_dev[2][2] +
                    static_cast<T>(2.0) * (s_dev[0][1]*s_dev[0][1] + s_dev[0][2]*s_dev[0][2] + s_dev[1][2]*s_dev[1][2]))));
                state.e_internal += (static_cast<T>(0.90) * q_y * d_ep) / static_cast<T>(mat.density);
                state.temperature = static_cast<T>(mat.T_room) + state.e_internal / static_cast<T>(mat.Cp);
            }

            const T d_ep_dmg_sg = nonlocalDamageInc(d_ep, state.ep_bar);
            const T fail_strain_sg = static_cast<T>(mat.failure_strain) * w_factor;
            if (d_ep_dmg_sg > static_cast<T>(0.0) && fail_strain_sg > static_cast<T>(0.0)) {
                const T sigma_star_sg = std::max(static_cast<T>(-2.5), std::min(static_cast<T>(2.5),
                    -p_hydro / std::max(sg_Y0, static_cast<T>(1.0e6))));
                const T rt_arg_sg = std::max(static_cast<T>(-10.0), std::min(static_cast<T>(10.0),
                    static_cast<T>(-1.5) * (sigma_star_sg - static_cast<T>(1.0 / 3.0))));
                const T triax_mult_sg = std::max(static_cast<T>(0.15), std::min(static_cast<T>(4.0), std::exp(rt_arg_sg)));
                state.damage = std::min(static_cast<T>(1.0), state.damage + d_ep_dmg_sg / std::max(static_cast<T>(1.0e-4), fail_strain_sg * triax_mult_sg));
            }
            const T erode_strain_sg = ((mat.erosion_strain > 0.0f) ? static_cast<T>(mat.erosion_strain) : static_cast<T>(mat.failure_strain)) * w_factor;
            if (mat.enable_strain_erosion && erode_strain_sg > static_cast<T>(0.0)) {
                const T ep_erode = (ep_nonlocal >= static_cast<T>(0.0))
                    ? (static_cast<T>(0.35) * state.ep_bar + static_cast<T>(0.65) * ep_nonlocal)
                    : state.ep_bar;
                state.damage = std::max(state.damage, std::max(static_cast<T>(0.0), std::min(static_cast<T>(1.0), ep_erode / erode_strain_sg)));
            }
            const T fail_stress_sg = ((mat.enable_stress_erosion && mat.erosion_stress > 0.0f) ? static_cast<T>(mat.erosion_stress) : static_cast<T>(mat.tensile_failure_stress)) * w_factor;
            const T p_spall_sg = computeCavitationSpallLimit(static_cast<T>(mat.sg_Y0 > 0.0f ? mat.sg_Y0 : mat.yield_stress), G_shear, fail_stress_sg, mat.enable_stress_erosion, w_factor, static_cast<T>(1.0));
            const T p_hydro_sg_raw = p_hydro;
            advanceSpallFractureEnergyDamage(mat, state, -p_hydro_sg_raw, p_spall_sg, tr_deps, h_elem, K_bulk);
            if (p_spall_sg > static_cast<T>(0.0) && p_hydro < static_cast<T>(0.0)) {
                p_hydro = std::max(p_hydro, -p_spall_sg * std::max(static_cast<T>(0.0), static_cast<T>(1.0) - state.damage));
            }
            if (state.damage >= static_cast<T>(1.0)) {
                clampFailedDeviatoricTransition(mat, state, s_dev);
            } else {
                for (int r = 0; r < 3; ++r)
                    for (int c = 0; c < 3; ++c)
                        state.sigma[r][c] = s_dev[r][c] - ((r == c) ? p_hydro : static_cast<T>(0.0));
            }
            return;
        }

        // --- 10. Johnson-Cook + Mie-Gruneisen Metal ---
        if (model == MPMMaterialModel::JohnsonCookMieGruneisen) {
            const T J_eff = std::max(static_cast<T>(0.25), state.J);
            const T mu_vol = (static_cast<T>(1.0) - J_eff) / J_eff;
            T p_hydro = (mu_vol > static_cast<T>(0.0) && mat.mg_c0 > 0.0f)
                ? mie_gruneisen_compression_pressure<T>(
                    static_cast<T>(mat.density), static_cast<T>(mat.mg_c0),
                    static_cast<T>(mat.mg_s), static_cast<T>(mat.mg_gamma0), mu_vol, state.e_internal)
                : ((mat.mg_c0 > 0.0f) ? (static_cast<T>(mat.density) * static_cast<T>(mat.mg_c0) * static_cast<T>(mat.mg_c0) * mu_vol)
                                      : (K_bulk * mu_vol));
            T q_visc = static_cast<T>(0.0);
            if (tr_deps < static_cast<T>(0.0) && mat.density > 0.0f) {
                const T div_v = tr_deps / dt_safe;
                const T h_visc = std::max(static_cast<T>(1.0e-5), h_elem);
                const T rho_cur = static_cast<T>(mat.density) / J_eff;
                const T c_visc = computeInstantaneousSoundSpeed(mat, J_eff, p_hydro, state.e_internal);
                const T lv = -h_visc * div_v;
                const T M_comp = lv / std::max(static_cast<T>(1.0), c_visc);
                if (M_comp > static_cast<T>(0.015)) {
                    const T shock_w = std::min(static_cast<T>(1.0), (M_comp - static_cast<T>(0.015)) / static_cast<T>(0.035));
                    const T b1 = static_cast<T>(mat.bulk_viscosity_b1 > 0.0f ? mat.bulk_viscosity_b1 : 0.06f) * shock_w;
                    const T b2 = static_cast<T>(mat.bulk_viscosity_b2 > 0.0f ? mat.bulk_viscosity_b2 : 1.20f) * shock_w;
                    q_visc = rho_cur * (b1 * c_visc * lv + b2 * lv * lv);
                }
            }

            T T_star = (state.temperature - static_cast<T>(mat.T_room)) / std::max(static_cast<T>(1.0), static_cast<T>(mat.T_melt) - static_cast<T>(mat.T_room));
            T_star = std::max(static_cast<T>(0.0), std::min(static_cast<T>(1.0), T_star));
            if (T_star >= static_cast<T>(1.0)) {
                // Molten metal loses shear strength (s_dev = 0), cannot sustain hydrostatic tension (cavitation/spall cutoff),
                // and saturates damage so adiabatic shear bands register as fractured for crack splitting.
                state.damage = static_cast<T>(1.0);
                state.has_failed = true;
                const T p_melt = std::max(static_cast<T>(0.0), p_hydro);
                for (int r = 0; r < 3; ++r)
                    for (int c = 0; c < 3; ++c)
                        state.sigma[r][c] = (r == c) ? -p_melt : static_cast<T>(0.0);
                return;
            }

            const T p_s = -(sig_base[0][0] + sig_base[1][1] + sig_base[2][2]) / static_cast<T>(3.0);
            T s_trial[3][3];
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c)
                    s_trial[r][c] = sig_base[r][c] + ((r == c) ? p_s : static_cast<T>(0.0)) + static_cast<T>(2.0) * G_shear * deps_dev[r][c];

            T s_sq = static_cast<T>(0.0);
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c)
                    s_sq += s_trial[r][c] * s_trial[r][c];
            const T q_trial = std::sqrt(std::max(static_cast<T>(0.0), static_cast<T>(1.5) * s_sq));

            T aniso_factor = static_cast<T>(1.0);
            if (mat.enable_anisotropy && std::abs(mat.anisotropy_ratio - 1.0f) > 1.0e-3f) {
                const T ax = static_cast<T>(mat.anisotropy_dir[0]);
                const T ay = static_cast<T>(mat.anisotropy_dir[1]);
                const T az = static_cast<T>(mat.anisotropy_dir[2]);
                const T sigma_a = ax * (s_trial[0][0]*ax + s_trial[0][1]*ay + s_trial[0][2]*az) +
                                  ay * (s_trial[1][0]*ax + s_trial[1][1]*ay + s_trial[1][2]*az) +
                                  az * (s_trial[2][0]*ax + s_trial[2][1]*ay + s_trial[2][2]*az);
                const T q_norm = (q_trial > static_cast<T>(1.0e-12)) ? q_trial : static_cast<T>(1.0);
                const T xi = std::max(static_cast<T>(0.0), std::min(static_cast<T>(1.0), std::abs(sigma_a) / q_norm));
                aniso_factor = static_cast<T>(1.0) + (static_cast<T>(mat.anisotropy_ratio) - static_cast<T>(1.0)) * (static_cast<T>(1.0) - xi * xi);
            }

            const T A = static_cast<T>(mat.jc_A);
            const T B = static_cast<T>(mat.jc_B);
            const T n = static_cast<T>(mat.jc_n);
            const T C = static_cast<T>(mat.jc_C);
            const T m = static_cast<T>(mat.jc_m);

            const T eps0_dot = std::max(static_cast<T>(1.0e-12), static_cast<T>(mat.jc_eps0_dot > 0.0f ? mat.jc_eps0_dot : 1.0f));
            const T eps_dot_star = std::max(static_cast<T>(1.0e-5), eps_dot_eq / eps0_dot);
            const T ep_pos = std::max(static_cast<T>(0.0), state.ep_bar);
            const T hard_term = (B > static_cast<T>(0.0) && ep_pos > static_cast<T>(0.0))
                ? (B * (n > static_cast<T>(0.0) ? std::pow(ep_pos, n) : static_cast<T>(1.0)))
                : static_cast<T>(0.0);
            const T strain_term = A + hard_term;
            const T rate_term = (eps_dot_star > static_cast<T>(1.0)) ? (static_cast<T>(1.0) + C * std::log(eps_dot_star)) : static_cast<T>(1.0);
            const T temp_term = (m > static_cast<T>(0.0) && T_star > static_cast<T>(0.0))
                ? (static_cast<T>(1.0) - std::pow(T_star, m))
                : static_cast<T>(1.0);
            const T jc_yield_undam = strain_term * rate_term * temp_term * aniso_factor;
            // Smooth Lemaitre continuum damage softening for D in (0.70, 1.0):
            // Couples both yield strength and effective shear stiffness smoothly to prevent abrupt
            // stress-drop particle spray while leaving intact flow (D <= 0.70) exact.
            const T d_soft_jc = (state.damage > static_cast<T>(0.70))
                ? std::min(static_cast<T>(1.0), (state.damage - static_cast<T>(0.70)) / static_cast<T>(0.30))
                : static_cast<T>(0.0);
            const T dmg_scale_jc = std::max(static_cast<T>(0.05), static_cast<T>(1.0) - d_soft_jc * std::sqrt(d_soft_jc));
            const T jc_yield = jc_yield_undam * dmg_scale_jc;
            const T G_eff = G_shear * dmg_scale_jc;

            const T w_aniso = w_factor * aniso_factor;
            const T fail_strain_fallback = static_cast<T>(mat.failure_strain) * w_aniso;
            const T erode_strain_limit = ((mat.erosion_strain > 0.0f) ? static_cast<T>(mat.erosion_strain) : static_cast<T>(mat.failure_strain)) * w_aniso;
            const T tensile_fail_base = ((mat.enable_stress_erosion && mat.erosion_stress > 0.0f) ? static_cast<T>(mat.erosion_stress) : static_cast<T>(mat.tensile_failure_stress)) * w_aniso;
            const T p_spall_limit = computeCavitationSpallLimit(A, G_shear, tensile_fail_base, mat.enable_stress_erosion, w_aniso, aniso_factor);
            const T p_hydro_raw = p_hydro;

            T delta_ep = static_cast<T>(0.0);
            if (q_trial > jc_yield) {
                const T ep_eval = std::max(static_cast<T>(1.0e-4), state.ep_bar);
                const T H_jc = (B > static_cast<T>(0.0) && n > static_cast<T>(0.0))
                    ? std::min(static_cast<T>(10.0) * G_eff, B * n * std::pow(ep_eval, n - static_cast<T>(1.0)) * rate_term * temp_term * aniso_factor * dmg_scale_jc)
                    : static_cast<T>(0.0);
                delta_ep = (q_trial - jc_yield) / std::max(static_cast<T>(1.0), static_cast<T>(3.0) * G_eff + H_jc);
                const T scale = (q_trial > static_cast<T>(1.0e-12))
                    ? std::max(static_cast<T>(0.0), static_cast<T>(1.0) - (static_cast<T>(3.0) * G_eff * delta_ep) / q_trial)
                    : static_cast<T>(0.0);
                for (int r = 0; r < 3; ++r)
                    for (int c = 0; c < 3; ++c)
                        s_trial[r][c] *= scale;
                state.ep_bar += delta_ep;
            }
            if (delta_ep > static_cast<T>(0.0) && mat.density > 0.0f && mat.Cp > 0.0f) {
                state.e_internal += (static_cast<T>(0.90) * jc_yield * delta_ep) / static_cast<T>(mat.density);
                state.temperature = static_cast<T>(mat.T_room) + state.e_internal / static_cast<T>(mat.Cp);
            }

            // Unified 3D Johnson-Cook Ductile + Sub-Grid Adiabatic Shear-Band (ASB) Fracture Formulation:
            //   Channel 1 (3D Ductile Void-Growth & Void-Sheeting):
            //     - Axisymmetric tension/bulging (|xi| = 1, sigma* >= 1/3): exact published Johnson-Cook (1985) locus.
            //     - Generalized shear / plane strain (xi = 0): hardening-governed Bai-Wierzbicki / Xue Lode factor
            //       gamma_L(xi) = mu_L + (1 - mu_L) * xi^2, mu_L = clamp(0.65 + 0.35 * n, 0.70, 0.92).
            //     - Low-triaxiality shear bound (0 <= sigma* < 1/3): caps steep-D3 exponential blowup at Cockcroft-Latham
            //       sqrt(3) * eps_ut pure-shear limit with C^0 continuity at sigma* = 1/3.
            //     - Principal-stress compression cutoff (sigma* < 0): smooth Cockcroft-Latham / Bao-Wierzbicki tensile
            //       driving factor phi_tens = sqrt(clamp(s1* / s1_ref, 0, 1)) -> 0 when major principal stress sigma_1 <= 0.
            //   Channel 2 (Scale-Isolated Dodd-Bai / Grady Sub-Grid Adiabatic Shear-Band Collapse):
            //     - Activates strictly when physical Dodd-Bai ASB width w_ASB < h_elem (dynamic adiabatic Péclet regime),
            //       adiabatic thermal softening exceeds strain hardening (H_soft > H_hard), and thermal strength loss
            //       (1 - temp_term) >= 0.18 under unlocked shear confinement (sigma* > -1.50).
            //     - Regularizes post-instability shear collapse across h_elem via Grady surface fracture energy G_ASB.
            const bool has_jc_damage = (std::abs(mat.jc_d1) > 0.0f || std::abs(mat.jc_d2) > 0.0f);
            const T jc_flow_undam = std::max(jc_yield_undam, static_cast<T>(1.0e6));
            const T sigma_star = std::max(static_cast<T>(-2.5), std::min(static_cast<T>(2.5), -p_hydro_raw / jc_flow_undam));
            const T jc_rate_f = std::max(static_cast<T>(0.1), static_cast<T>(1.0) + static_cast<T>(mat.jc_d4) * std::log(std::max(static_cast<T>(1.0), eps_dot_star)));
            const T jc_temp_f = std::max(static_cast<T>(0.1), static_cast<T>(1.0) + static_cast<T>(mat.jc_d5) * T_star);

            T s_post_sq = static_cast<T>(0.0);
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c)
                    s_post_sq += s_trial[r][c] * s_trial[r][c];
            const T q_post = std::sqrt(std::max(static_cast<T>(0.0), static_cast<T>(1.5) * s_post_sq));
            const T det_s = s_trial[0][0] * (s_trial[1][1] * s_trial[2][2] - s_trial[1][2] * s_trial[2][1])
                          - s_trial[0][1] * (s_trial[1][0] * s_trial[2][2] - s_trial[1][2] * s_trial[2][0])
                          + s_trial[0][2] * (s_trial[1][0] * s_trial[2][1] - s_trial[1][1] * s_trial[2][0]);
            const T q3 = q_post * q_post * q_post;
            const T xi_lode = (q3 > static_cast<T>(1.0e-12))
                ? std::max(static_cast<T>(-1.0), std::min(static_cast<T>(1.0), (static_cast<T>(13.5) * det_s) / q3))
                : static_cast<T>(1.0);
            const T theta_lode = static_cast<T>(1.0 / 3.0) * std::acos(xi_lode);
            const T shear_w = std::max(static_cast<T>(0.0), static_cast<T>(1.0) - xi_lode * xi_lode);
            const T s1_ref = static_cast<T>(2.0 / 3.0) * std::cos(theta_lode);
            const T s1_star = sigma_star + s1_ref;
            const T phi_tens = (sigma_star >= static_cast<T>(0.0))
                ? static_cast<T>(1.0)
                : std::sqrt(std::max(static_cast<T>(0.0), std::min(static_cast<T>(1.0), s1_star / std::max(static_cast<T>(1.0e-6), s1_ref))));

            T eps_f_ductile = static_cast<T>(0.0);
            if (has_jc_damage) {
                const T exp_arg = std::max(static_cast<T>(-30.0), std::min(static_cast<T>(30.0), static_cast<T>(mat.jc_d3) * sigma_star));
                const T jc_axisym = std::max(static_cast<T>(0.02), static_cast<T>(mat.jc_d1) + static_cast<T>(mat.jc_d2) * std::exp(exp_arg));
                T eps_base = jc_axisym;
                T gamma_lode = static_cast<T>(1.0);
                if (mat.jc_d2 > 0.0f && mat.jc_d3 < 0.0f) {
                    const T mu_lode = std::max(static_cast<T>(0.70), std::min(static_cast<T>(0.92),
                        static_cast<T>(0.65) + static_cast<T>(0.35) * std::max(static_cast<T>(0.0), n)));
                    gamma_lode = mu_lode + (static_cast<T>(1.0) - mu_lode) * xi_lode * xi_lode;

                    const T exp_ut = std::max(static_cast<T>(-30.0), std::min(static_cast<T>(30.0),
                        static_cast<T>(mat.jc_d3) * static_cast<T>(1.0 / 3.0)));
                    const T eps_ut = std::max(static_cast<T>(0.02), static_cast<T>(mat.jc_d1) + static_cast<T>(mat.jc_d2) * std::exp(exp_ut));
                    const T sqrt3 = static_cast<T>(1.7320508075688772);
                    if (sigma_star < static_cast<T>(0.0)) {
                        const T jc_0 = std::max(static_cast<T>(0.02), static_cast<T>(mat.jc_d1) + static_cast<T>(mat.jc_d2));
                        eps_base = std::min(jc_0, eps_ut * sqrt3);
                    } else if (sigma_star < static_cast<T>(1.0 / 3.0)) {
                        const T eps_cap = eps_ut * std::pow(sqrt3, static_cast<T>(1.0) - static_cast<T>(3.0) * sigma_star);
                        eps_base = std::min(jc_axisym, eps_cap);
                    }
                }
                eps_f_ductile = std::max(static_cast<T>(1.0e-4), gamma_lode * eps_base * jc_rate_f * jc_temp_f * w_aniso);
            } else if (fail_strain_fallback > static_cast<T>(0.0)) {
                const T sigma_eff = std::max(static_cast<T>(0.0), sigma_star);
                const T rt_arg = std::max(static_cast<T>(-10.0), std::min(static_cast<T>(10.0),
                    static_cast<T>(-1.5) * (sigma_eff - static_cast<T>(1.0 / 3.0))));
                const T triax_mult = std::max(static_cast<T>(0.15), std::min(static_cast<T>(4.0), std::exp(rt_arg)));
                eps_f_ductile = std::max(static_cast<T>(1.0e-4), fail_strain_fallback * triax_mult * jc_rate_f * jc_temp_f);
            }

            const T delta_ep_dmg = nonlocalDamageInc(delta_ep, state.ep_bar);
            if (delta_ep_dmg > static_cast<T>(0.0)) {
                T dD_ductile = (eps_f_ductile > static_cast<T>(0.0))
                    ? ((phi_tens * delta_ep_dmg) / eps_f_ductile)
                    : static_cast<T>(0.0);

                T dD_asb = static_cast<T>(0.0);
                if (has_jc_damage &&
                    shear_w > static_cast<T>(1.0e-4) &&
                    mat.T_melt > mat.T_room && mat.Cp > 0.0f && mat.density > 0.0f &&
                    m > static_cast<T>(0.0) && eps_dot_eq > static_cast<T>(0.0)) {
                    const T dT_melt = static_cast<T>(mat.T_melt) - static_cast<T>(mat.T_room);
                    const T rho_cp = static_cast<T>(mat.density) * static_cast<T>(mat.Cp);
                    const T alpha_th = static_cast<T>(1.2e-5);
                    const T w_asb = static_cast<T>(2.0) * std::sqrt(
                        (alpha_th * rho_cp * static_cast<T>(0.5) * dT_melt) /
                        std::max(static_cast<T>(1.0), static_cast<T>(0.90) * jc_flow_undam * eps_dot_eq));
                    const T w_diff = static_cast<T>(2.0) * std::sqrt(
                        alpha_th * std::max(static_cast<T>(0.0), state.ep_bar) / eps_dot_eq);
                    const T w_band = std::max(std::max(w_asb, w_diff), static_cast<T>(1.0e-5));
                    const T h_char = std::max(static_cast<T>(1.0e-5), h_elem);
                    const T R_sub = h_char / w_band;
                    if (R_sub > static_cast<T>(1.0)) {
                        const T g_rate = std::min(static_cast<T>(1.0), (R_sub - static_cast<T>(1.0)) / static_cast<T>(2.0));
                        const T g_conf = std::max(static_cast<T>(0.0), std::min(static_cast<T>(1.0),
                            (sigma_star + static_cast<T>(1.50)) / static_cast<T>(0.50)));
                        const T T_star_post = std::max(static_cast<T>(0.0), std::min(static_cast<T>(1.0),
                            (state.temperature - static_cast<T>(mat.T_room)) / dT_melt));
                        const T T_star_s1 = std::min(T_star_post, static_cast<T>(0.05));
                        const T f_loc_th = std::min(static_cast<T>(2.8), std::sqrt(R_sub));
                        const T T_star_band = std::max(static_cast<T>(0.0), std::min(static_cast<T>(1.0),
                            T_star_s1 + f_loc_th * std::max(static_cast<T>(0.0), T_star_post - T_star_s1)));
                        const T temp_term_post = static_cast<T>(1.0) - std::pow(T_star_post, m);
                        const T loss_th = std::pow(T_star_band, m);
                        const T w_asb_nuc = std::max(static_cast<T>(0.75), std::min(static_cast<T>(1.25), w_factor));
                        const T g_therm = std::max(static_cast<T>(0.0), std::min(static_cast<T>(1.0),
                            (loss_th - static_cast<T>(0.21) * w_asb_nuc) / static_cast<T>(0.12)));
                        if (g_conf > static_cast<T>(0.0) && g_therm > static_cast<T>(0.0)) {
                            const T jc_cold = strain_term * rate_term * aniso_factor;
                            const T ep_eval_asb = std::max(static_cast<T>(1.0e-4),
                                state.ep_bar * std::min(static_cast<T>(4.0), std::sqrt(R_sub)));
                            const T lig = std::max(static_cast<T>(0.05), static_cast<T>(1.0) - state.damage);
                            const T H_hard = (B > static_cast<T>(0.0) && n > static_cast<T>(0.0))
                                ? (lig * B * n * std::pow(ep_eval_asb, n - static_cast<T>(1.0)) * std::exp(-ep_eval_asb) * rate_term * temp_term_post * aniso_factor)
                                : static_cast<T>(0.0);
                            const T dTs_dep = (static_cast<T>(0.90) * jc_cold * std::max(static_cast<T>(0.0), temp_term_post)) / (rho_cp * dT_melt);
                            const T H_soft_th = lig * jc_cold * m * std::pow(std::max(static_cast<T>(1.0e-6), T_star_post), m - static_cast<T>(1.0)) * dTs_dep;
                            const T dD_dep_duct = (delta_ep_dmg > static_cast<T>(1.0e-12)) ? (dD_ductile / delta_ep_dmg) : static_cast<T>(0.0);
                            const T H_soft = H_soft_th + jc_flow_undam * dD_dep_duct * state.damage;
                            if (H_soft > H_hard) {
                                const T g_instab = std::min(static_cast<T>(1.0),
                                    (H_soft - H_hard) / std::max(static_cast<T>(1.0e6), static_cast<T>(0.25) * H_soft));
                                const T w_asb_active = shear_w * g_rate * g_conf * g_instab * g_therm;
                                const T dT_rem = std::max(static_cast<T>(10.0), static_cast<T>(0.90) * static_cast<T>(mat.T_melt) - state.temperature);
                                const T G_asb = static_cast<T>(1.0 / 3.0) * w_asb * rho_cp * dT_rem / static_cast<T>(0.90);
                                const T eps_asb_cell = std::max(static_cast<T>(0.05),
                                    G_asb / std::max(static_cast<T>(1.0), h_char * jc_flow_undam)) * w_aniso;
                                dD_asb = w_asb_active * (delta_ep_dmg / std::max(static_cast<T>(1.0e-4), eps_asb_cell));
                            }
                        }
                    }
                }

                const T dD_step = std::max(dD_ductile, dD_asb);
                if (dD_step > static_cast<T>(0.0)) {
                    state.damage = std::min(static_cast<T>(1.0), state.damage + dD_step);
                }
            }
            if (mat.enable_strain_erosion && erode_strain_limit > static_cast<T>(0.0)) {
                const T ep_erode = (ep_nonlocal >= static_cast<T>(0.0))
                    ? (static_cast<T>(0.35) * state.ep_bar + static_cast<T>(0.65) * ep_nonlocal)
                    : state.ep_bar;
                state.damage = std::max(state.damage, std::max(static_cast<T>(0.0), std::min(static_cast<T>(1.0), ep_erode / erode_strain_limit)));
            }
            advanceSpallFractureEnergyDamage(mat, state, -p_hydro_raw, p_spall_limit, tr_deps, h_elem, K_bulk);
            if (p_spall_limit > static_cast<T>(0.0) && p_hydro < static_cast<T>(0.0)) {
                p_hydro = std::max(p_hydro, -p_spall_limit * std::max(static_cast<T>(0.0), static_cast<T>(1.0) - state.damage));
            }
            if (state.damage >= static_cast<T>(1.0)) {
                clampFailedDeviatoricTransition(mat, state, s_trial);
            } else {
                const T p_total = p_hydro + q_visc;
                for (int r = 0; r < 3; ++r)
                    for (int c = 0; c < 3; ++c)
                        state.sigma[r][c] = s_trial[r][c] - ((r == c) ? p_total : static_cast<T>(0.0));
            }
            return;
        }

        // --- 11. Concrete Models (RHT, K&C, CSCM) ---
        const T lame_lam = (E_mod * nu) / ((static_cast<T>(1.0) + nu) * (static_cast<T>(1.0) - static_cast<T>(2.0) * nu));
        T sig_trial[3][3];
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c)
                sig_trial[r][c] = sig_base[r][c] + static_cast<T>(2.0) * G_shear * deps[r][c] + ((r == c) ? lame_lam * tr_deps : static_cast<T>(0.0));

        T press = -(sig_trial[0][0] + sig_trial[1][1] + sig_trial[2][2]) / static_cast<T>(3.0);
        T s[3][3];
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c)
                s[r][c] = sig_trial[r][c] + ((r == c) ? press : static_cast<T>(0.0));

        if (model == MPMMaterialModel::RHTConcrete) {
            Blast::ConcreteModels::RHTStateVariables<T> rht_state;
            rht_state.damage = state.damage;
            rht_state.ep_bar = state.ep_bar;
            rht_state.p_hydro = press;
            Blast::ConcreteModels::updateRHTStress<T>(
                s, press, tr_deps, dt_safe, h_c, eps_dot_eq,
                static_cast<T>(mat.fc) * w_factor, static_cast<T>(mat.ft) * w_factor, G_shear, K_bulk,
                static_cast<T>(mat.G_f) * w_factor, static_cast<T>(mat.moisture_content),
                static_cast<T>(mat.rht_A), static_cast<T>(mat.rht_N),
                static_cast<T>(mat.rht_B), static_cast<T>(mat.rht_M),
                static_cast<T>(mat.rht_Q0), static_cast<T>(mat.rht_BQ),
                static_cast<T>(mat.rht_D1), static_cast<T>(mat.rht_D2),
                static_cast<T>(mat.rht_p_crush), static_cast<T>(mat.rht_p_lock),
                static_cast<T>(mat.rht_alpha0), static_cast<T>(mat.rht_n_comp),
                static_cast<T>(mat.rht_betac), static_cast<T>(mat.rht_deltat),
                static_cast<T>(mat.dif_cap_compression), static_cast<T>(mat.dif_cap_tension),
                rht_state,
                static_cast<T>(mat.rht_f_el_c)
            );
            state.damage = rht_state.damage;
            state.ep_bar = rht_state.ep_bar;
            press = rht_state.p_hydro;
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c)
                    state.sigma[r][c] = s[r][c] - ((r == c) ? press : static_cast<T>(0.0));
            return;
        }
        if (model == MPMMaterialModel::KCConcrete) {
            Blast::ConcreteModels::KCStateVariables<T> kc_state;
            kc_state.damage = state.damage;
            kc_state.lambda = state.lambda;
            kc_state.ep_bar = state.ep_bar;
            kc_state.p_hydro = press;
            Blast::ConcreteModels::updateKCStress<T>(
                s, press, tr_deps, dt_safe, h_c, eps_dot_eq,
                static_cast<T>(mat.fc) * w_factor, static_cast<T>(mat.ft) * w_factor, G_shear, K_bulk,
                static_cast<T>(mat.G_f) * w_factor, static_cast<T>(mat.moisture_content),
                mat.kc_auto_generate,
                static_cast<T>(mat.kc_a0), static_cast<T>(mat.kc_a1), static_cast<T>(mat.kc_a2),
                static_cast<T>(mat.kc_a0y), static_cast<T>(mat.kc_a1y), static_cast<T>(mat.kc_a2y),
                static_cast<T>(mat.kc_a1r), static_cast<T>(mat.kc_a2r),
                static_cast<T>(mat.kc_b1), static_cast<T>(mat.kc_omega),
                static_cast<T>(mat.dif_cap_compression), static_cast<T>(mat.dif_cap_tension),
                kc_state
            );
            state.damage = kc_state.damage;
            state.lambda = kc_state.lambda;
            state.ep_bar = kc_state.ep_bar;
            press = kc_state.p_hydro;
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c)
                    state.sigma[r][c] = s[r][c] - ((r == c) ? press : static_cast<T>(0.0));
            return;
        }
        if (model == MPMMaterialModel::CSCMConcrete) {
            Blast::ConcreteModels::CSCMStateVariables<T> cscm_state;
            cscm_state.damage = state.damage;
            cscm_state.damage_brittle = state.damage;
            cscm_state.damage_ductile = state.damage;
            cscm_state.kappa = state.lambda;
            cscm_state.ep_bar = state.ep_bar;
            cscm_state.p_hydro = press;
            Blast::ConcreteModels::updateCSCMStress<T>(
                s, press, tr_deps, dt_safe, h_c, eps_dot_eq,
                static_cast<T>(mat.fc) * w_factor, static_cast<T>(mat.ft) * w_factor, G_shear, K_bulk,
                static_cast<T>(mat.G_f) * w_factor,
                static_cast<T>(mat.cscm_alpha) * w_factor, static_cast<T>(mat.cscm_theta),
                static_cast<T>(mat.cscm_lambda) * w_factor, static_cast<T>(mat.cscm_beta),
                static_cast<T>(mat.cscm_R), static_cast<T>(mat.cscm_X0),
                static_cast<T>(mat.cscm_W), static_cast<T>(mat.cscm_D1),
                static_cast<T>(mat.cscm_D2),
                static_cast<T>(mat.dif_cap_compression), static_cast<T>(mat.dif_cap_tension),
                cscm_state
            );
            state.damage = cscm_state.damage;
            state.lambda = cscm_state.kappa;
            state.ep_bar = cscm_state.ep_bar;
            press = cscm_state.p_hydro;
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c)
                    state.sigma[r][c] = s[r][c] - ((r == c) ? press : static_cast<T>(0.0));
            return;
        }

        // --- 12. Default / Hypoelastic J2 (+ Optional Cowper-Symonds Rate Scaling & Fracture) ---
        T s_sq = static_cast<T>(0.0);
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c)
                s_sq += s[r][c] * s[r][c];
        const T q_trial_hypo = std::sqrt(std::max(static_cast<T>(0.0), static_cast<T>(1.5) * s_sq));

        T aniso_factor = static_cast<T>(1.0);
        if (mat.enable_anisotropy && std::abs(mat.anisotropy_ratio - 1.0f) > 1.0e-3f) {
            const T ax = static_cast<T>(mat.anisotropy_dir[0]);
            const T ay = static_cast<T>(mat.anisotropy_dir[1]);
            const T az = static_cast<T>(mat.anisotropy_dir[2]);
            const T sigma_a = ax * (s[0][0]*ax + s[0][1]*ay + s[0][2]*az) +
                              ay * (s[1][0]*ax + s[1][1]*ay + s[1][2]*az) +
                              az * (s[2][0]*ax + s[2][1]*ay + s[2][2]*az);
            const T q_norm = (q_trial_hypo > static_cast<T>(1.0e-12)) ? q_trial_hypo : static_cast<T>(1.0);
            const T xi = std::max(static_cast<T>(0.0), std::min(static_cast<T>(1.0), std::abs(sigma_a) / q_norm));
            aniso_factor = static_cast<T>(1.0) + (static_cast<T>(mat.anisotropy_ratio) - static_cast<T>(1.0)) * (static_cast<T>(1.0) - xi * xi);
        }

        const T yield_base = static_cast<T>(mat.yield_stress);
        const T fail_strain_phys = static_cast<T>(mat.failure_strain) * w_factor * aniso_factor;
        const T erode_strain_limit_h = ((mat.erosion_strain > 0.0f) ? static_cast<T>(mat.erosion_strain) : static_cast<T>(mat.failure_strain)) * w_factor * aniso_factor;
        const T fail_stress = ((mat.enable_stress_erosion && mat.erosion_stress > 0.0f) ? static_cast<T>(mat.erosion_stress) : static_cast<T>(mat.tensile_failure_stress)) * w_factor * aniso_factor;
        const T p_spall_hypo = computeCavitationSpallLimit(static_cast<T>(mat.yield_stress), G_shear, fail_stress, mat.enable_stress_erosion, w_factor * aniso_factor, aniso_factor);
        const T press_raw = press;

        T cs_rate = static_cast<T>(1.0);
        if (mat.cs_C > 0.0f && mat.cs_P > 0.0f && eps_dot_eq > static_cast<T>(0.0)) {
            const T inv_p = static_cast<T>(1.0) / std::max(static_cast<T>(0.05), static_cast<T>(mat.cs_P));
            cs_rate = static_cast<T>(1.0) + std::pow(eps_dot_eq / static_cast<T>(mat.cs_C), inv_p);
        }

        const T soft_factor = std::max(static_cast<T>(0.10), std::min(static_cast<T>(1.0), static_cast<T>(1.0) - static_cast<T>(0.70) * state.damage));
        const T yield_eff = (yield_base * soft_factor + static_cast<T>(mat.hardening_modulus) * state.ep_bar) * cs_rate * aniso_factor;
        const T yield_surf = q_trial_hypo - yield_eff;

        T delta_ep = static_cast<T>(0.0);
        if (q_trial_hypo > static_cast<T>(1.0e-5) && yield_surf > static_cast<T>(0.0)) {
            const T H_eff = static_cast<T>(mat.hardening_modulus) * cs_rate * aniso_factor;
            delta_ep = yield_surf / std::max(static_cast<T>(1.0), static_cast<T>(3.0) * G_shear + H_eff);
            const T scale = std::max(static_cast<T>(0.0), static_cast<T>(1.0) - (static_cast<T>(3.0) * G_shear * delta_ep) / q_trial_hypo);
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c)
                    s[r][c] *= scale;
            state.ep_bar += delta_ep;
            if (mat.density > 0.0f) {
                const T cp_h = (mat.Cp > 1.0f) ? static_cast<T>(mat.Cp) : static_cast<T>(470.0);
                const T t_room_h = (mat.T_room > 0.0f) ? static_cast<T>(mat.T_room) : static_cast<T>(293.0);
                state.e_internal += (static_cast<T>(0.90) * yield_eff * delta_ep) / static_cast<T>(mat.density);
                state.temperature = t_room_h + state.e_internal / cp_h;
            }
        }

        const T delta_ep_dmg_h = nonlocalDamageInc(delta_ep, state.ep_bar);
        if (delta_ep_dmg_h > static_cast<T>(0.0) && fail_strain_phys > static_cast<T>(0.0)) {
            const T sigma_star_h = std::max(static_cast<T>(-2.5), std::min(static_cast<T>(2.5), -press_raw / std::max(yield_base * aniso_factor, static_cast<T>(1.0e6))));
            const T rt_arg_h = std::max(static_cast<T>(-10.0), std::min(static_cast<T>(10.0),
                static_cast<T>(-1.5) * (sigma_star_h - static_cast<T>(1.0 / 3.0))));
            const T triax_mult = std::max(static_cast<T>(0.15), std::min(static_cast<T>(4.0), std::exp(rt_arg_h)));
            state.damage = std::min(static_cast<T>(1.0), state.damage + delta_ep_dmg_h / std::max(static_cast<T>(1.0e-4), fail_strain_phys * triax_mult));
        }
        if (mat.enable_strain_erosion && erode_strain_limit_h > static_cast<T>(0.0)) {
            const T ep_erode = (ep_nonlocal >= static_cast<T>(0.0))
                ? (static_cast<T>(0.35) * state.ep_bar + static_cast<T>(0.65) * ep_nonlocal)
                : state.ep_bar;
            state.damage = std::max(state.damage, std::max(static_cast<T>(0.0), std::min(static_cast<T>(1.0), ep_erode / erode_strain_limit_h)));
        }
        advanceSpallFractureEnergyDamage(mat, state, -press_raw, p_spall_hypo, tr_deps, h_elem, K_bulk);
        if (p_spall_hypo > static_cast<T>(0.0) && press < static_cast<T>(0.0)) {
            press = std::max(press, -p_spall_hypo * std::max(static_cast<T>(0.0), static_cast<T>(1.0) - state.damage));
        }

        if (state.damage >= static_cast<T>(1.0)) {
            clampFailedDeviatoricTransition(mat, state, s);
        } else {
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c)
                    state.sigma[r][c] = s[r][c] - ((r == c) ? press : static_cast<T>(0.0));
        }
    }
};

} // namespace Blast::Materials

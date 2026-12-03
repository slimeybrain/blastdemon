#ifndef CFD_HYDROSTATIC_3D_CPU_HPP
#define CFD_HYDROSTATIC_3D_CPU_HPP

#include <algorithm>
#include <cmath>
#include "cfd_eos_water.hpp"

namespace DetailTait64 {

inline double pressureIsentropicExact(
    double rho, double B_val, double gamma_val, double rho0_val, double p_cav_val, double p0_val
) {
    const double rho_safe = std::max(1.0, rho);
    const double r0 = std::max(1.0, rho0_val);
    const double mu = std::clamp((rho_safe - r0) / r0, -0.95, 9.0);
    const double p = B_val * std::expm1(gamma_val * std::log1p(mu)) + p0_val;
    return std::max(p_cav_val, p);
}

inline double densityIsentropicExact(
    double p, double B_val, double gamma_val, double rho0_val, double p0_val
) {
    const double r0 = std::max(1.0, rho0_val);
    const double rel_p = std::max(-0.999999, (p - p0_val) / B_val);
    return r0 + r0 * std::expm1(std::log1p(rel_p) / gamma_val);
}

inline void hydrostaticStateExact(
    double z, double z_surface, double g_acc, double p_atm,
    double& p_out, double& rho_out, double B_val, double gamma_val, double rho0_val
) {
    const double depth = std::max(0.0, z_surface - z);
    const double gm1 = gamma_val - 1.0;
    const double arg = std::max(-0.999999, (gm1 / gamma_val) * (rho0_val * g_acc * depth) / B_val);
    rho_out = rho0_val + rho0_val * std::expm1(std::log1p(arg) / gm1);
    p_out = pressureIsentropicExact(rho_out, B_val, gamma_val, rho0_val, Blast::TaitEOSWater::P_CAV, p_atm);
}

inline void soilHydrostaticStateExact(
    double z, double z_bed, double p_bed, double g_acc, double p0_val,
    double& p_out, double& rho_out, double B_soil, double gamma_soil, double rho0_soil, double p_cav_soil
) {
    const double depth = std::max(0.0, z_bed - z);
    const double gm1 = gamma_soil - 1.0;
    const double rho_top = densityIsentropicExact(p_bed, B_soil, gamma_soil, rho0_soil, p0_val);
    const double mu_top = std::clamp((rho_top - rho0_soil) / rho0_soil, -0.95, 9.0);
    const double base_m1 = std::expm1(gm1 * std::log1p(mu_top));
    const double arg_m1 = std::max(-0.999999, base_m1 + (gm1 / gamma_soil) * (rho0_soil * g_acc * depth) / B_soil);
    rho_out = rho0_soil + rho0_soil * std::expm1(std::log1p(arg_m1) / gm1);
    p_out = pressureIsentropicExact(rho_out, B_soil, gamma_soil, rho0_soil, p_cav_soil, p0_val);
}

inline void evalStratifiedZoneRefExact(
    const Blast::Stratified3DParams& strat,
    double fallback_gravity_z,
    double z_eval,
    int zone_id,
    double& p_out,
    double& rho_out
) {
    double g_mag = std::abs(strat.gravity_z);
    if (g_mag < 1.0e-6) g_mag = std::abs(fallback_gravity_z);
    if (g_mag < 1.0e-6) g_mag = 9.81;

    if (zone_id == 0) {
        const double z_air = z_eval - strat.water_surface_z;
        p_out = std::max(1.0, strat.p_atm - strat.air_rho * g_mag * z_air);
        rho_out = strat.air_rho;
    } else if (zone_id == 1) {
        hydrostaticStateExact(
            z_eval, strat.water_surface_z, g_mag, strat.p_atm,
            p_out, rho_out, strat.tait_B, strat.tait_gamma, strat.tait_rho0
        );
    } else {
        double p_bed = 0.0, rho_bed = 0.0;
        hydrostaticStateExact(
            strat.seabed_surface_z, strat.water_surface_z, g_mag, strat.p_atm,
            p_bed, rho_bed, strat.tait_B, strat.tait_gamma, strat.tait_rho0
        );
        const double gamma_soil = strat.soil_gamma > 0.0 ? strat.soil_gamma : 4.0;
        const double rho0_soil  = strat.soil_density > 0.0 ? strat.soil_density : 2000.0;
        const double c0_soil    = strat.soil_c0 > 0.0 ? strat.soil_c0 : 2500.0;
        const double B_soil     = (rho0_soil * c0_soil * c0_soil) / gamma_soil;
        const double p_cav_soil = strat.soil_p_cav != 0.0 ? strat.soil_p_cav : -1.0e5;
        soilHydrostaticStateExact(
            z_eval, strat.seabed_surface_z, p_bed, g_mag, strat.p_atm,
            p_out, rho_out, B_soil, gamma_soil, rho0_soil, p_cav_soil
        );
    }
}

inline int classifyStratifiedZoneExact(
    const Blast::Stratified3DParams& strat,
    double z_eval,
    double z_dom_lo,
    double z_dom_hi,
    double a_he = 0.0,
    double rho_hint = -1.0
) {
    if (!strat.enabled) return -1;
    if (a_he >= 0.5) return -1;
    const double z_cls = std::clamp(z_eval, z_dom_lo, std::max(z_dom_lo, z_dom_hi));
    if (rho_hint > 1600.0 || (z_cls < strat.seabed_surface_z && (rho_hint < 0.0 || rho_hint > 500.0))) {
        return 2; // Soil
    }
    if (z_cls > strat.water_surface_z) {
        return (rho_hint >= 300.0) ? 1 : 0; // Air (or splash)
    }
    if (z_cls >= strat.seabed_surface_z) {
        if (a_he > 0.02 && rho_hint > 0.0 && rho_hint < 100.0) return -1; // Gas cavity
        return 1; // Seawater
    }
    return 2; // Soil
}

} // namespace DetailTait64

#endif // CFD_HYDROSTATIC_3D_CPU_HPP

#include "cfd_solver_3d.hpp"
#include "cfd_hydrostatic_3d_cpu.hpp"
#include "flux_register_3d.hpp"
#include <cmath>
#include <algorithm>
#include <iostream>
#include <omp.h>
#include <atomic>
#include <unordered_map>
#include "ImmersedBoundary.hpp"

template <typename RealType, bool IsMultiMaterial>
CFDSolver3DImpl<RealType, IsMultiMaterial>::CFDSolver3DImpl(int nx, int ny, int nz, double cellSize, double xmin, double ymin, double zmin)
    : CFDSolver3DImplBase(nx, ny, nz, cellSize, xmin, ymin, zmin) {

    n_tiles_x = (nx + TILE_SIZE_3D - 1) / TILE_SIZE_3D;
    n_tiles_y = (ny + TILE_SIZE_3D - 1) / TILE_SIZE_3D;
    n_tiles_z = (nz + TILE_SIZE_3D - 1) / TILE_SIZE_3D;

    int total_tiles = n_tiles_x * n_tiles_y * n_tiles_z;
    states_pool.resize(total_tiles);
    U_pool.resize(total_tiles);
    states_pred.resize(total_tiles);
    states_int.resize(total_tiles);
    dW_dt_pool.resize(total_tiles);
    active_tiles.assign(total_tiles, 0);
    active_tile_indices.reserve(total_tiles);
    tile_is_fully_interior.assign(total_tiles, 0);
    physically_active_scratch.assign(total_tiles, 0);
    next_active_scratch.assign(total_tiles, 0);
    geom_pool.resize(total_tiles);
    #pragma omp parallel for
    for (int t = 0; t < total_tiles; ++t) {
        std::fill(geom_pool[t].cells, geom_pool[t].cells + TILE_CELLS_3D, GeometryPayload{0, 0, 0, 0, 0});
    }
    is_ideal_gas_val = !IsMultiMaterial;
    MultiMat::initializePrecalculatedTerms(currentMaterials);
}




template <typename RealType, bool IsMultiMaterial>
void CFDSolver3DImpl<RealType, IsMultiMaterial>::setBoundaryConditions(BCType3D xmin, BCType3D xmax, BCType3D ymin, BCType3D ymax, BCType3D zmin, BCType3D zmax) {
    CFDSolver3DImplBase::setBoundaryConditions(xmin, xmax, ymin, ymax, zmin, zmax);
}

template <typename RealType, bool IsMultiMaterial>
void CFDSolver3DImpl<RealType, IsMultiMaterial>::setDetonatorLocation(double x, double y, double z, double start_time) {
    detX = x; detY = y; detZ = z; detStartTime = start_time;
}

template <typename RealType, bool IsMultiMaterial>
void CFDSolver3DImpl<RealType, IsMultiMaterial>::setInitialCondition(const Charge3DParams& charge, const MultiMat::MaterialSet& materials, double amb_rho, double amb_p) {
    ambient_rho = amb_rho;
    ambient_p = amb_p;
    charge_radius = charge.radius;
    currentMaterials = materials;
    MultiMat::initializePrecalculatedTerms(currentMaterials);

    #pragma omp parallel for
    for (int t = 0; t < (int)states_pool.size(); ++t) {
        auto& tile = states_pool[t];
        auto& u_tile = U_pool[t];
        for (int i = 0; i < TILE_CELLS_3D; ++i) {
            tile.rho[i] = (RealType)ambient_rho;
            tile.ux[i] = 0.0;
            tile.uy[i] = 0.0;
            tile.uz[i] = 0.0;
            tile.p[i] = (RealType)ambient_p;
            CellState3D<IsMultiMaterial> temp_s;
            if constexpr (IsMultiMaterial) {
                temp_s.alpha1 = 0.0; temp_s.alpha2 = 0.0;
                temp_s.arho1 = 0.0; temp_s.arho2 = 0.0;
                tile.alpha1[i] = 0.0;
                tile.alpha2[i] = 0.0;
                tile.arho1[i] = 0.0;
                tile.arho2[i] = 0.0;
            }
            tile.floor_status[i] = 0;
            tile.peak_overpressure[i] = 0.0;
            tile.peak_impulse[i] = 0.0;

            u_tile.rho[i] = (RealType)ambient_rho;
            u_tile.rhoux[i] = 0.0;
            u_tile.rhouy[i] = 0.0;
            u_tile.rhouz[i] = 0.0;
            u_tile.E[i] = (RealType)getEnergy3D<IsMultiMaterial>(ambient_p, ambient_rho, temp_s, gamma, currentMaterials.products, currentMaterials.unreacted);
            if constexpr (IsMultiMaterial) {
                u_tile.alpha1[i] = 0.0;
                u_tile.alpha2[i] = 0.0;
                u_tile.arho1[i] = 0.0;
                u_tile.arho2[i] = 0.0;
            }
        }
    }

    const double deg2rad = 3.14159265358979323846 / 180.0;
    const double ax = charge.rot_x * deg2rad;
    const double ay = charge.rot_y * deg2rad;
    const double az = charge.rot_z * deg2rad;
    const double cx_rot = std::cos(ax), sx_rot = std::sin(ax);
    const double cy_rot = std::cos(ay), sy_rot = std::sin(ay);
    const double cz_rot = std::cos(az), sz_rot = std::sin(az);
    const bool has_rot = (charge.rot_x != 0.0 || charge.rot_y != 0.0 || charge.rot_z != 0.0);

    #pragma omp parallel for collapse(3)
    for (int tz = 0; tz < n_tiles_z; ++tz) {
        for (int ty = 0; ty < n_tiles_y; ++ty) {
            for (int tx = 0; tx < n_tiles_x; ++tx) {
                int t_idx = tx + ty * n_tiles_x + tz * n_tiles_x * n_tiles_y;
                auto& tile = states_pool[t_idx];
                bool tile_has_charge = false;

                for (int k = 0; k < TILE_SIZE_3D; ++k) {
                    int gz = tz * TILE_SIZE_3D + k;
                    if (gz >= nz) continue;
                    double z_c = zmin + (gz + 0.5) * cellSize;
                    for (int j = 0; j < TILE_SIZE_3D; ++j) {
                        int gy = ty * TILE_SIZE_3D + j;
                        if (gy >= ny) continue;
                        double y_c = ymin + (gy + 0.5) * cellSize;
                        for (int i = 0; i < TILE_SIZE_3D; ++i) {
                            int gx = tx * TILE_SIZE_3D + i;
                            if (gx >= nx) continue;
                            double x_c = xmin + (gx + 0.5) * cellSize;

                            int c_idx = i + j * TILE_SIZE_3D + k * TILE_SIZE_3D * TILE_SIZE_3D;
                            int points_inside = 0;

                            int total_points = 64;
                            for (double ox : {-0.375, -0.125, 0.125, 0.375}) {
                                for (double oy : {-0.375, -0.125, 0.125, 0.375}) {
                                    for (double oz : {-0.375, -0.125, 0.125, 0.375}) {
                                        double px = x_c + ox * cellSize;
                                        double py = y_c + oy * cellSize;
                                        double pz = z_c + oz * cellSize;
                                        double dx = px - charge.x;
                                        double dy = py - charge.y;
                                        double dz = pz - charge.z;
                                        double x_loc = dx;
                                        double y_loc = dy;
                                        double z_loc = dz;
                                        if (has_rot) {
                                            double x1 = cz_rot * dx + sz_rot * dy;
                                            double y1 = -sz_rot * dx + cz_rot * dy;
                                            double z1 = dz;

                                            double x2 = cy_rot * x1 - sy_rot * z1;
                                            double y2 = y1;
                                            double z2 = sy_rot * x1 + cy_rot * z1;

                                            x_loc = x2;
                                            y_loc = cx_rot * y2 + sx_rot * z2;
                                            z_loc = -sx_rot * y2 + cx_rot * z2;
                                        }
                                        bool inside = false;
                                        if (charge.shape_type == 0) { // Sphere
                                            double dist_sq = dx*dx + dy*dy + dz*dz;
                                            if (dist_sq <= charge.radius * charge.radius) inside = true;
                                        } else if (charge.shape_type == 1) { // Block
                                            if (std::abs(x_loc) <= charge.lx*0.5 && std::abs(y_loc) <= charge.ly*0.5 && std::abs(z_loc) <= charge.lz*0.5) inside = true;
                                        } else if (charge.shape_type == 2) { // Cylinder
                                            double dr_sq = x_loc*x_loc + y_loc*y_loc;
                                            if (dr_sq <= charge.radius*charge.radius && std::abs(z_loc) <= charge.height*0.5) inside = true;
                                        }
                                        if (inside) points_inside++;
                                    }
                                }
                            }
                            double f_vol = (double)points_inside / (double)total_points;


                            if (f_vol > 0.0) {
                                tile_has_charge = true;
                                CellState3D<IsMultiMaterial> temp_s;
                                if constexpr (IsMultiMaterial) {
                                    tile.alpha1[c_idx] = 0.0;
                                    tile.alpha2[c_idx] = (RealType)f_vol;
                                    tile.arho1[c_idx] = 0.0;
                                    tile.arho2[c_idx] = tile.alpha2[c_idx] * (RealType)materials.unreacted.rho0;
                                    tile.rho[c_idx] = ((RealType)1.0 - (RealType)f_vol) * (RealType)ambient_rho + tile.arho2[c_idx];
                                    RealType p_solid = (RealType)MultiMat::getReferencePressure_Unreacted<RealType>(materials.unreacted);
                                    tile.p[c_idx] = ((RealType)1.0 - f_vol) * (RealType)ambient_p + f_vol * std::max((RealType)ambient_p, p_solid);
                                    temp_s.alpha1 = (double)tile.alpha1[c_idx]; temp_s.alpha2 = (double)tile.alpha2[c_idx];
                                    temp_s.arho1 = (double)tile.arho1[c_idx]; temp_s.arho2 = (double)tile.arho2[c_idx];
                                } else {
                                    tile.rho[c_idx] = (RealType)(f_vol * materials.unreacted.rho0 + (1.0 - f_vol) * ambient_rho);
                                    double p_high = (gamma - 1.0) * materials.unreacted.rho0 * materials.detonation_energy;
                                    tile.p[c_idx] = (RealType)(f_vol * p_high + (1.0 - f_vol) * ambient_p);
                                }
                                auto& u_tile = U_pool[t_idx];
                                u_tile.rho[c_idx] = tile.rho[c_idx];
                                u_tile.rhoux[c_idx] = 0.0;
                                u_tile.rhouy[c_idx] = 0.0;
                                u_tile.rhouz[c_idx] = 0.0;
                                u_tile.E[c_idx] = (RealType)getEnergy3D<IsMultiMaterial>((double)tile.p[c_idx], (double)tile.rho[c_idx], temp_s, gamma, currentMaterials.products, currentMaterials.unreacted);
                                if constexpr (IsMultiMaterial) {
                                    u_tile.alpha1[c_idx] = tile.alpha1[c_idx];
                                    u_tile.alpha2[c_idx] = tile.alpha2[c_idx];
                                    u_tile.arho1[c_idx] = tile.arho1[c_idx];
                                    u_tile.arho2[c_idx] = tile.arho2[c_idx];
                                }
                            }
                        }
                    }
                }
                if (tile_has_charge) active_tiles[t_idx] = 1;
            }
        }
    }
    updateActiveRegions();
}

template <typename RealType, bool IsMultiMaterial>
void CFDSolver3DImpl<RealType, IsMultiMaterial>::setAcousticWavePacket(
    double x0, double sigma, double delta_p, double amb_rho, double amb_p) {
    this->ambient_rho = amb_rho;
    this->ambient_p = amb_p;
    this->charge_radius = sigma;
    double c_sound = std::sqrt(this->gamma * amb_p / amb_rho);
    double Z0 = amb_rho * c_sound;

    #pragma omp parallel for
    for (int t = 0; t < (int)states_pool.size(); ++t) {
        auto& tile = states_pool[t];
        auto& u_tile = U_pool[t];
        for (int i = 0; i < TILE_CELLS_3D; ++i) {
            tile.rho[i] = (RealType)amb_rho;
            tile.ux[i] = 0.0;
            tile.uy[i] = 0.0;
            tile.uz[i] = 0.0;
            tile.p[i] = (RealType)amb_p;
            if constexpr (IsMultiMaterial) {
                tile.alpha1[i] = 0.0; tile.alpha2[i] = 0.0;
                tile.arho1[i] = 0.0; tile.arho2[i] = 0.0;
            }
            tile.floor_status[i] = 0;
            tile.peak_overpressure[i] = 0.0;
            tile.peak_impulse[i] = 0.0;

            u_tile.rho[i] = (RealType)amb_rho;
            u_tile.rhoux[i] = 0.0;
            u_tile.rhouy[i] = 0.0;
            u_tile.rhouz[i] = 0.0;
            u_tile.E[i] = (RealType)(amb_p / (this->gamma - 1.0));
            if constexpr (IsMultiMaterial) {
                u_tile.alpha1[i] = 0.0; u_tile.alpha2[i] = 0.0;
                u_tile.arho1[i] = 0.0; u_tile.arho2[i] = 0.0;
            }
        }
    }

    #pragma omp parallel for collapse(3)
    for (int tz = 0; tz < n_tiles_z; ++tz) {
        for (int ty = 0; ty < n_tiles_y; ++ty) {
            for (int tx = 0; tx < n_tiles_x; ++tx) {
                int t_idx = tx + ty * n_tiles_x + tz * n_tiles_x * n_tiles_y;
                auto& tile = states_pool[t_idx];
                auto& u_tile = U_pool[t_idx];
                for (int k = 0; k < TILE_SIZE_3D; ++k) {
                    int gz = tz * TILE_SIZE_3D + k;
                    if (gz >= nz) continue;
                    for (int j = 0; j < TILE_SIZE_3D; ++j) {
                        int gy = ty * TILE_SIZE_3D + j;
                        if (gy >= ny) continue;
                        for (int i = 0; i < TILE_SIZE_3D; ++i) {
                            int gx = tx * TILE_SIZE_3D + i;
                            if (gx >= nx) continue;
                            double x_c = xmin + (gx + 0.5) * cellSize;
                            double dx_val = (x_c - x0) / sigma;
                            double dp = delta_p * std::exp(-dx_val * dx_val);
                            double p_cell = amb_p + dp;
                            double rho_cell = amb_rho + dp / (c_sound * c_sound);
                            double ux_cell = dp / Z0;

                            int c_idx = i + j * TILE_SIZE_3D + k * TILE_SIZE_3D * TILE_SIZE_3D;
                            tile.p[c_idx] = (RealType)p_cell;
                            tile.rho[c_idx] = (RealType)rho_cell;
                            tile.ux[c_idx] = (RealType)ux_cell;
                            tile.uy[c_idx] = 0.0;
                            tile.uz[c_idx] = 0.0;

                            RealType ke = (RealType)(0.5 * rho_cell * ux_cell * ux_cell);
                            u_tile.rho[c_idx] = (RealType)rho_cell;
                            u_tile.rhoux[c_idx] = (RealType)(rho_cell * ux_cell);
                            u_tile.rhouy[c_idx] = 0.0;
                            u_tile.rhouz[c_idx] = 0.0;
                            u_tile.E[c_idx] = (RealType)(p_cell / (this->gamma - 1.0)) + ke;
                        }
                    }
                }
            }
        }
    }
    updateActiveRegions();
}

template <typename RealType, bool IsMultiMaterial>
void CFDSolver3DImpl<RealType, IsMultiMaterial>::setStratifiedInitialCondition(
    const Charge3DParams& charge, const MultiMat::MaterialSet& materials, const Blast::Stratified3DParams& strat) {
    Blast::Stratified3DParams strat_snapped = strat;
    strat_snapped.enabled = true;
    if (patch_ghost_margin == 0 && strat.seabed_surface_z > zmin + 1.0e-12) {
        int gz_seabed = std::max(1, (int)std::round((strat.seabed_surface_z - zmin) / cellSize));
        strat_snapped.seabed_surface_z = zmin + (double)gz_seabed * cellSize;
    }
    strat_snapped.charge_x = charge.x;
    strat_snapped.charge_y = charge.y;
    strat_snapped.charge_z = charge.z;
    strat_snapped.charge_radius = charge.radius;
    this->stratified_params = strat_snapped;
    if (strat_snapped.gravity_z != 0.0) {
        this->setGravity(0.0, 0.0, strat_snapped.gravity_z);
    }
    double g_mag = std::abs(strat_snapped.gravity_z);
    if (g_mag < 1e-6) g_mag = 9.81;

    this->ambient_rho = strat_snapped.air_rho;
    this->ambient_p = strat_snapped.p_atm;
    this->charge_radius = charge.radius;
    this->currentMaterials = materials;
    MultiMat::initializePrecalculatedTerms(this->currentMaterials);

    #pragma omp parallel for collapse(3)
    for (int tz = 0; tz < n_tiles_z; ++tz) {
        for (int ty = 0; ty < n_tiles_y; ++ty) {
            for (int tx = 0; tx < n_tiles_x; ++tx) {
                int t_idx = tx + ty * n_tiles_x + tz * n_tiles_x * n_tiles_y;
                auto& tile = states_pool[t_idx];
                auto& u_tile = U_pool[t_idx];

                for (int k = 0; k < TILE_SIZE_3D; ++k) {
                    int gz = tz * TILE_SIZE_3D + k;
                    if (gz >= nz) continue;
                    double z_c = zmin + (gz + 0.5) * cellSize;
                    for (int j = 0; j < TILE_SIZE_3D; ++j) {
                        int gy = ty * TILE_SIZE_3D + j;
                        if (gy >= ny) continue;
                        for (int i = 0; i < TILE_SIZE_3D; ++i) {
                            int gx = tx * TILE_SIZE_3D + i;
                            if (gx >= nx) continue;
                            int c_idx = i + j * TILE_SIZE_3D + k * TILE_SIZE_3D * TILE_SIZE_3D;

                            double cell_p = strat_snapped.p_atm;
                            double cell_rho = strat_snapped.air_rho;
                            double cell_E = 0.0;
                            CellState3D<IsMultiMaterial> temp_s{};

                            if (z_c > strat_snapped.water_surface_z) {
                                // Zone 1: Atmosphere (Hydrostatic Air Column)
                                double z_air_depth = z_c - strat_snapped.water_surface_z;
                                cell_p = strat_snapped.p_atm - strat_snapped.air_rho * g_mag * z_air_depth;
                                cell_rho = strat_snapped.air_rho;
                                cell_E = getEnergy3D<IsMultiMaterial>(cell_p, cell_rho, temp_s, gamma, this->currentMaterials.products, this->currentMaterials.unreacted);
                            } else if (z_c >= strat_snapped.seabed_surface_z) {
                                // Zone 2: Seawater column (Modified Tait EOS, cancellation-free FP64)
                                double p_h = 0.0, rho_h = 0.0;
                                DetailTait64::hydrostaticStateExact(
                                    z_c, strat_snapped.water_surface_z, g_mag, strat_snapped.p_atm,
                                    p_h, rho_h, strat_snapped.tait_B, strat_snapped.tait_gamma, strat_snapped.tait_rho0
                                );
                                double e_h = Blast::TaitEOSWater::compute_energy_isentropic(
                                    rho_h, strat_snapped.tait_B, strat_snapped.tait_gamma, strat_snapped.tait_rho0
                                );
                                cell_p = p_h;
                                cell_rho = rho_h;
                                if constexpr (IsMultiMaterial) {
                                    cell_E = cell_rho * e_h;
                                } else if (this->is_water_tait_val) {
                                    cell_E = cell_rho * e_h;
                                } else {
                                    cell_E = cell_p / (gamma - 1.0);
                                }
                            } else {
                                // Zone 3: Geotechnical Seabed (exact Tait barotropic hydrostatic ODE dp/dz = -rho(z)*g)
                                double p_bed = 0.0, rho_bed = 0.0;
                                DetailTait64::hydrostaticStateExact(
                                    strat_snapped.seabed_surface_z, strat_snapped.water_surface_z, g_mag, strat_snapped.p_atm,
                                    p_bed, rho_bed, strat_snapped.tait_B, strat_snapped.tait_gamma, strat_snapped.tait_rho0
                                );
                                double gamma_soil = strat_snapped.soil_gamma > 0.0 ? strat_snapped.soil_gamma : 4.0;
                                double rho0_soil  = strat_snapped.soil_density > 0.0 ? strat_snapped.soil_density : 2000.0;
                                double c0_soil    = strat_snapped.soil_c0 > 0.0 ? strat_snapped.soil_c0 : 2500.0;
                                double B_soil     = (rho0_soil * c0_soil * c0_soil) / gamma_soil;
                                double p_cav_soil = strat_snapped.soil_p_cav != 0.0 ? strat_snapped.soil_p_cav : -1.0e5;
                                DetailTait64::soilHydrostaticStateExact(
                                    z_c, strat_snapped.seabed_surface_z, p_bed, g_mag, strat_snapped.p_atm,
                                    cell_p, cell_rho, B_soil, gamma_soil, rho0_soil, p_cav_soil
                                );
                                double e_soil = Blast::TaitEOSWater::compute_energy_isentropic(cell_rho, B_soil, gamma_soil, rho0_soil);
                                cell_E = cell_rho * e_soil;
                            }

                            tile.rho[c_idx] = (RealType)cell_rho;
                            tile.ux[c_idx] = 0.0;
                            tile.uy[c_idx] = 0.0;
                            tile.uz[c_idx] = 0.0;
                            tile.p[c_idx] = (RealType)cell_p;
                            tile.floor_status[c_idx] = 0;
                            tile.peak_overpressure[c_idx] = 0.0;
                            tile.peak_impulse[c_idx] = 0.0;

                            if constexpr (IsMultiMaterial) {
                                tile.alpha1[c_idx] = 0.0;
                                tile.alpha2[c_idx] = 0.0;
                                tile.arho1[c_idx] = 0.0;
                                tile.arho2[c_idx] = 0.0;
                            }

                            u_tile.rho[c_idx] = (RealType)cell_rho;
                            u_tile.rhoux[c_idx] = 0.0;
                            u_tile.rhouy[c_idx] = 0.0;
                            u_tile.rhouz[c_idx] = 0.0;
                            u_tile.E[c_idx] = (RealType)cell_E;

                            if constexpr (IsMultiMaterial) {
                                u_tile.alpha1[c_idx] = 0.0;
                                u_tile.alpha2[c_idx] = 0.0;
                                u_tile.arho1[c_idx] = 0.0;
                                u_tile.arho2[c_idx] = 0.0;
                            }
                        }
                    }
                }
            }
        }
    }

    if (charge.radius > 0.0 || charge.lx > 0.0) {
        const double deg2rad = 3.14159265358979323846 / 180.0;
        const double ax = charge.rot_x * deg2rad;
        const double ay = charge.rot_y * deg2rad;
        const double az = charge.rot_z * deg2rad;
        const double cx_rot = std::cos(ax), sx_rot = std::sin(ax);
        const double cy_rot = std::cos(ay), sy_rot = std::sin(ay);
        const double cz_rot = std::cos(az), sz_rot = std::sin(az);
        const bool has_rot = (charge.rot_x != 0.0 || charge.rot_y != 0.0 || charge.rot_z != 0.0);

        #pragma omp parallel for collapse(3)
        for (int tz = 0; tz < n_tiles_z; ++tz) {
            for (int ty = 0; ty < n_tiles_y; ++ty) {
                for (int tx = 0; tx < n_tiles_x; ++tx) {
                    int t_idx = tx + ty * n_tiles_x + tz * n_tiles_x * n_tiles_y;
                    auto& tile = states_pool[t_idx];
                    bool tile_has_charge = false;

                    for (int k = 0; k < TILE_SIZE_3D; ++k) {
                        int gz = tz * TILE_SIZE_3D + k;
                        if (gz >= nz) continue;
                        double z_c = zmin + (gz + 0.5) * cellSize;
                        for (int j = 0; j < TILE_SIZE_3D; ++j) {
                            int gy = ty * TILE_SIZE_3D + j;
                            if (gy >= ny) continue;
                            double y_c = ymin + (gy + 0.5) * cellSize;
                            for (int i = 0; i < TILE_SIZE_3D; ++i) {
                                int gx = tx * TILE_SIZE_3D + i;
                                if (gx >= nx) continue;
                                double x_c = xmin + (gx + 0.5) * cellSize;
                                int c_idx = i + j * TILE_SIZE_3D + k * TILE_SIZE_3D * TILE_SIZE_3D;

                                int points_inside = 0;
                                int total_points = 64;
                                for (double ox : {-0.375, -0.125, 0.125, 0.375}) {
                                    for (double oy : {-0.375, -0.125, 0.125, 0.375}) {
                                        for (double oz : {-0.375, -0.125, 0.125, 0.375}) {
                                            double px = x_c + ox * cellSize;
                                            double py = y_c + oy * cellSize;
                                            double pz = z_c + oz * cellSize;
                                            double dx = px - charge.x;
                                            double dy = py - charge.y;
                                            double dz = pz - charge.z;
                                            double x_loc = dx;
                                            double y_loc = dy;
                                            double z_loc = dz;
                                            if (has_rot) {
                                                double x1 = cz_rot * dx + sz_rot * dy;
                                                double y1 = -sz_rot * dx + cz_rot * dy;
                                                double z1 = dz;
                                                double x2 = cy_rot * x1 - sy_rot * z1;
                                                double y2 = y1;
                                                double z2 = sy_rot * x1 + cy_rot * z1;
                                                x_loc = x2;
                                                y_loc = cx_rot * y2 + sx_rot * z2;
                                                z_loc = -sx_rot * y2 + cx_rot * z2;
                                            }
                                            bool inside = false;
                                            if (charge.shape_type == 0) {
                                                double dist_sq = dx*dx + dy*dy + dz*dz;
                                                if (dist_sq <= charge.radius * charge.radius) inside = true;
                                            } else if (charge.shape_type == 1) {
                                                if (std::abs(x_loc) <= charge.lx*0.5 && std::abs(y_loc) <= charge.ly*0.5 && std::abs(z_loc) <= charge.lz*0.5) inside = true;
                                            } else if (charge.shape_type == 2) {
                                                double dr_sq = x_loc*x_loc + y_loc*y_loc;
                                                if (dr_sq <= charge.radius*charge.radius && std::abs(z_loc) <= charge.height*0.5) inside = true;
                                            }
                                            if (inside) points_inside++;
                                        }
                                    }
                                }
                                double f_vol = (double)points_inside / (double)total_points;
                                if (f_vol > 0.0) {
                                    tile_has_charge = true;
                                    CellState3D<IsMultiMaterial> temp_s;
                                    if constexpr (IsMultiMaterial) {
                                        tile.alpha1[c_idx] = 0.0;
                                        tile.alpha2[c_idx] = (RealType)f_vol;
                                        tile.arho1[c_idx] = 0.0;
                                        tile.arho2[c_idx] = tile.alpha2[c_idx] * (RealType)materials.unreacted.rho0;
                                        tile.rho[c_idx] = ((RealType)1.0 - (RealType)f_vol) * tile.rho[c_idx] + tile.arho2[c_idx];
                                        RealType p_solid = (RealType)MultiMat::getReferencePressure_Unreacted<RealType>(materials.unreacted);
                                        tile.p[c_idx] = ((RealType)1.0 - f_vol) * tile.p[c_idx] + f_vol * std::max(tile.p[c_idx], p_solid);
                                        temp_s.alpha1 = (double)tile.alpha1[c_idx]; temp_s.alpha2 = (double)tile.alpha2[c_idx];
                                        temp_s.arho1 = (double)tile.arho1[c_idx]; temp_s.arho2 = (double)tile.arho2[c_idx];
                                    } else {
                                        tile.rho[c_idx] = (RealType)(f_vol * materials.unreacted.rho0 + (1.0 - f_vol) * (double)tile.rho[c_idx]);
                                        double p_high = (gamma - 1.0) * materials.unreacted.rho0 * materials.detonation_energy;
                                        tile.p[c_idx] = (RealType)(f_vol * p_high + (1.0 - f_vol) * (double)tile.p[c_idx]);
                                    }
                                    auto& u_tile = U_pool[t_idx];
                                    u_tile.rho[c_idx] = tile.rho[c_idx];
                                    u_tile.rhoux[c_idx] = 0.0;
                                    u_tile.rhouy[c_idx] = 0.0;
                                    u_tile.rhouz[c_idx] = 0.0;
                                    u_tile.E[c_idx] = (RealType)getEnergy3D<IsMultiMaterial>((double)tile.p[c_idx], (double)tile.rho[c_idx], temp_s, gamma, this->currentMaterials.products, this->currentMaterials.unreacted);
                                    if constexpr (IsMultiMaterial) {
                                        u_tile.alpha1[c_idx] = tile.alpha1[c_idx];
                                        u_tile.alpha2[c_idx] = tile.alpha2[c_idx];
                                        u_tile.arho1[c_idx] = tile.arho1[c_idx];
                                        u_tile.arho2[c_idx] = tile.arho2[c_idx];
                                    }
                                }
                            }
                        }
                    }
                    if (tile_has_charge) active_tiles[t_idx] = 1;
                }
            }
        }
    }
    updateActiveRegions();
}

template <typename RealType, bool IsMultiMaterial>
void CFDSolver3DImpl<RealType, IsMultiMaterial>::rebuildActiveTileIndexFromFlags() {
    const int total_tiles = n_tiles_x * n_tiles_y * n_tiles_z;
    if (!permanently_covered_tiles.empty()) {
        for (int t = 0; t < total_tiles; ++t) {
            if (permanently_covered_tiles[t]) {
                active_tiles[t] = 0;
            }
        }
    }

    active_tile_indices.clear();
    std::fill(tile_is_fully_interior.begin(), tile_is_fully_interior.end(), static_cast<uint8_t>(0));

    for (int tz = 0; tz < n_tiles_z; ++tz) {
        for (int ty = 0; ty < n_tiles_y; ++ty) {
            for (int tx = 0; tx < n_tiles_x; ++tx) {
                int t_idx = tx + ty * n_tiles_x + tz * n_tiles_x * n_tiles_y;
                if (!active_tiles[t_idx]) continue;
                active_tile_indices.push_back(t_idx);

                bool is_interior = (tx >= 2 && tx < n_tiles_x - 2 &&
                                    ty >= 2 && ty < n_tiles_y - 2 &&
                                    tz >= 2 && tz < n_tiles_z - 2);
                if (patch_ghost_margin > 0) {
                    // Ensure tiles straddling nx_tot tail padding are never treated as unguarded interior
                    if ((tx + 2) * TILE_SIZE_3D > nx || (ty + 2) * TILE_SIZE_3D > ny || (tz + 2) * TILE_SIZE_3D > nz) {
                        is_interior = false;
                    }
                }
                if (is_interior && !geom_pool.empty()) {
                    for (int dtz = -1; dtz <= 1 && is_interior; ++dtz) {
                        for (int dty = -1; dty <= 1 && is_interior; ++dty) {
                            for (int dtx = -1; dtx <= 1 && is_interior; ++dtx) {
                                int n_tidx = (tx + dtx) + (ty + dty) * n_tiles_x + (tz + dtz) * n_tiles_x * n_tiles_y;
                                for (int c = 0; c < TILE_CELLS_3D; ++c) {
                                    if (geom_pool[n_tidx].cells[c].is_boundary) {
                                        is_interior = false;
                                        break;
                                    }
                                }
                            }
                        }
                    }
                }
                tile_is_fully_interior[t_idx] = is_interior ? 1 : 0;
            }
        }
    }
}

template <typename RealType, bool IsMultiMaterial>
void CFDSolver3DImpl<RealType, IsMultiMaterial>::updateActiveRegions() {
    const int total_tiles = n_tiles_x * n_tiles_y * n_tiles_z;
    if (static_cast<int>(physically_active_scratch.size()) != total_tiles) {
        physically_active_scratch.assign(total_tiles, 0);
        next_active_scratch.assign(total_tiles, 0);
        tile_is_fully_interior.assign(total_tiles, 0);
    }
    std::fill(physically_active_scratch.begin(), physically_active_scratch.end(), static_cast<uint8_t>(0));

    const int G = patch_ghost_margin;
    // Include 1 halo cell ring around interior [G - 1, nx - G] so prolongated parent shocks wake boundary fine tiles
    const int wake_min_x = (G > 0) ? (G - 1) : 0;
    const int wake_max_x = (G > 0) ? (nx - G) : (nx - 1);
    const int wake_min_y = (G > 0) ? (G - 1) : 0;
    const int wake_max_y = (G > 0) ? (ny - G) : (ny - 1);
    const int wake_min_z = (G > 0) ? (G - 1) : 0;
    const int wake_max_z = (G > 0) ? (nz - G) : (nz - 1);

    const int term_min_x = G;
    const int term_max_x = nx - G - 1;
    const int term_min_y = G;
    const int term_max_y = ny - G - 1;
    const int term_min_z = G;
    const int term_max_z = nz - G - 1;

    const bool is_nested_patch = (G > 0) || !covered_cells_mask.empty();
    const double wake_alpha_tol = is_nested_patch ? 1.0e-12 : 1.0e-4;
    const double wake_dp_tol    = is_nested_patch ? (1.0e-12 * ambient_p) : (1.0e-3 * ambient_p);
    const double wake_u2_tol    = is_nested_patch ? 1.0e-26 : 1.0e-2;

    if (stratified_params.enabled) {
        std::fill(physically_active_scratch.begin(), physically_active_scratch.end(), static_cast<uint8_t>(1));
    } else {
        #pragma omp parallel for collapse(3)
        for (int tz = 0; tz < n_tiles_z; ++tz) {
            for (int ty = 0; ty < n_tiles_y; ++ty) {
                for (int tx = 0; tx < n_tiles_x; ++tx) {
                    int t_idx = tx + ty * n_tiles_x + tz * n_tiles_x * n_tiles_y;
                    if (!permanently_covered_tiles.empty() && permanently_covered_tiles[t_idx]) {
                        physically_active_scratch[t_idx] = 0;
                        continue;
                    }
                    const auto& tile = states_pool[t_idx];
                    bool active = false;
                    for (int i = 0; i < TILE_CELLS_3D; ++i) {
                        if (G > 0) {
                            int gx_chk = tx * 8 + (i & 7);
                            int gy_chk = ty * 8 + ((i >> 3) & 7);
                            int gz_chk = tz * 8 + (i >> 6);
                            if (gx_chk < wake_min_x || gx_chk > wake_max_x ||
                                gy_chk < wake_min_y || gy_chk > wake_max_y ||
                                gz_chk < wake_min_z || gz_chk > wake_max_z) {
                                continue;
                            }
                        }
                        double u2 = (double)(tile.ux[i]*tile.ux[i] + tile.uy[i]*tile.uy[i] + tile.uz[i]*tile.uz[i]);
                        double dp = std::abs((double)tile.p[i] - ambient_p);
                        double a1 = 0.0, a2 = 0.0;
                        if constexpr (IsMultiMaterial) {
                            a1 = (double)tile.alpha1[i];
                            a2 = (double)tile.alpha2[i];
                        }
                        if (a1 > wake_alpha_tol || a2 > wake_alpha_tol || dp > wake_dp_tol || u2 > wake_u2_tol) {
                            active = true;
                            if (dp > 0.05 * ambient_p || u2 > 1.0) {
                                int lx = i & 7;
                                int ly = (i >> 3) & 7;
                                int lz = i >> 6;
                                int gx = tx * 8 + lx;
                                int gy = ty * 8 + ly;
                                int gz = tz * 8 + lz;
                                if ((patch_touches_domain_bc[0] && gx == term_min_x && bcXmin == BCType3D::TERMINATE) ||
                                    (patch_touches_domain_bc[1] && gx == term_max_x && bcXmax == BCType3D::TERMINATE) ||
                                    (patch_touches_domain_bc[2] && gy == term_min_y && bcYmin == BCType3D::TERMINATE) ||
                                    (patch_touches_domain_bc[3] && gy == term_max_y && bcYmax == BCType3D::TERMINATE) ||
                                    (patch_touches_domain_bc[4] && gz == term_min_z && bcZmin == BCType3D::TERMINATE) ||
                                    (patch_touches_domain_bc[5] && gz == term_max_z && bcZmax == BCType3D::TERMINATE)) {
                                    this->terminated = true;
                                }
                            }
                        }
                    }
                    physically_active_scratch[t_idx] = active ? 1 : 0;
                }
            }
        }
    }

    std::copy(physically_active_scratch.begin(), physically_active_scratch.end(), next_active_scratch.begin());
    for (int tz = 0; tz < n_tiles_z; ++tz) {
        for (int ty = 0; ty < n_tiles_y; ++ty) {
            for (int tx = 0; tx < n_tiles_x; ++tx) {
                int idx = tx + ty * n_tiles_x + tz * n_tiles_x * n_tiles_y;
                if (physically_active_scratch[idx]) {
                    if (is_nested_patch) {
                        for (int dz = -2; dz <= 2; ++dz) {
                            int nz_t = tz + dz;
                            if (nz_t < 0 || nz_t >= n_tiles_z) continue;
                            for (int dy = -2; dy <= 2; ++dy) {
                                int ny_t = ty + dy;
                                if (ny_t < 0 || ny_t >= n_tiles_y) continue;
                                for (int dx = -2; dx <= 2; ++dx) {
                                    int nx_t = tx + dx;
                                    if (nx_t < 0 || nx_t >= n_tiles_x) continue;
                                    next_active_scratch[nx_t + ny_t * n_tiles_x + nz_t * n_tiles_x * n_tiles_y] = 1;
                                }
                            }
                        }
                    } else {
                        if (tx > 0) next_active_scratch[idx - 1] = 1;
                        if (tx < n_tiles_x - 1) next_active_scratch[idx + 1] = 1;
                        if (ty > 0) next_active_scratch[idx - n_tiles_x] = 1;
                        if (ty < n_tiles_y - 1) next_active_scratch[idx + n_tiles_x] = 1;
                        if (tz > 0) next_active_scratch[idx - n_tiles_x * n_tiles_y] = 1;
                        if (tz < n_tiles_z - 1) next_active_scratch[idx + n_tiles_x * n_tiles_y] = 1;
                    }
                }
            }
        }
    }
    std::copy(next_active_scratch.begin(), next_active_scratch.end(), active_tiles.begin());
    rebuildActiveTileIndexFromFlags();
}

template <typename RealType, bool IsMultiMaterial>
struct Flux3DT {
    RealType rho, rhoux, rhouy, rhouz, E, alpha1, alpha2, arho1, arho2;
    RealType v_face;
};

template <typename RealType, bool IsMultiMaterial>
Flux3DT<RealType, IsMultiMaterial> getRusanovFlux3D(
    const typename CFDSolver3DImpl<RealType, IsMultiMaterial>::template CellState3DT<RealType, IsMultiMaterial>& sL, 
    const typename CFDSolver3DImpl<RealType, IsMultiMaterial>::template CellState3DT<RealType, IsMultiMaterial>& sR, 
    int dir, RealType gamma, const MultiMat::JWLParams& products, const MultiMat::JWLParams& unreacted,
    bool is_water = false, const Blast::TaitEOSParams* tait = nullptr) {
    
    auto physFlux = [](const typename CFDSolver3DImpl<RealType, IsMultiMaterial>::template CellState3DT<RealType, IsMultiMaterial>& s, int dir) {
        Flux3DT<RealType, IsMultiMaterial> f;
        RealType u_n = (dir == 0) ? s.ux : (dir == 1 ? s.uy : s.uz);
        f.rho = s.rho * u_n;
        f.rhoux = s.rho * u_n * s.ux + (dir == 0 ? s.p : (RealType)0.0);
        f.rhouy = s.rho * u_n * s.uy + (dir == 1 ? s.p : (RealType)0.0);
        f.rhouz = s.rho * u_n * s.uz + (dir == 2 ? s.p : (RealType)0.0);
        f.E = u_n * (s.E + s.p);
        if constexpr (IsMultiMaterial) {
            f.alpha1 = s.alpha1 * u_n; f.alpha2 = s.alpha2 * u_n;
            f.arho1 = s.arho1 * u_n; f.arho2 = s.arho2 * u_n;
        }
        return f;
    };

    Flux3DT<RealType, IsMultiMaterial> fL = physFlux(sL, dir);
    Flux3DT<RealType, IsMultiMaterial> fR = physFlux(sR, dir);

    RealType cL, cR;
    if (is_water && tait) {
        CellState3D<IsMultiMaterial> sL_tmp{}, sR_tmp{};
        sL_tmp.ux = sL.ux; sL_tmp.uy = sL.uy; sL_tmp.uz = sL.uz; sL_tmp.p = sL.p; sL_tmp.E = sL.E; sL_tmp.rho = sL.rho;
        sR_tmp.ux = sR.ux; sR_tmp.uy = sR.uy; sR_tmp.uz = sR.uz; sR_tmp.p = sR.p; sR_tmp.E = sR.E; sR_tmp.rho = sR.rho;
        cL = (RealType)getSoundSpeed3D<IsMultiMaterial>((double)sL.p, (double)sL.rho, sL_tmp, (double)gamma, products, unreacted, true, tait);
        cR = (RealType)getSoundSpeed3D<IsMultiMaterial>((double)sR.p, (double)sR.rho, sR_tmp, (double)gamma, products, unreacted, true, tait);
    } else if constexpr (IsMultiMaterial) {
        cL = MultiMat::getMixtureSoundSpeed(sL.p, sL.rho, sL.alpha1, sL.alpha2, sL.arho1, sL.arho2, gamma, products, unreacted);
        cR = MultiMat::getMixtureSoundSpeed(sR.p, sR.rho, sR.alpha1, sR.alpha2, sR.arho1, sR.arho2, gamma, products, unreacted);
    } else {
        cL = std::sqrt(gamma * sL.p / std::max((RealType)1e-6, sL.rho));
        cR = std::sqrt(gamma * sR.p / std::max((RealType)1e-6, sR.rho));
    }
    RealType uL = (dir == 0) ? sL.ux : (dir == 1 ? sL.uy : sL.uz);
    RealType uR = (dir == 0) ? sR.ux : (dir == 1 ? sR.uy : sR.uz);
    using std::abs;
    using std::max;
    RealType s_max = max(abs(uL) + cL, abs(uR) + cR);

    Flux3DT<RealType, IsMultiMaterial> f;
    f.rho = (RealType)0.5 * (fL.rho + fR.rho) - (RealType)0.5 * s_max * (sR.rho - sL.rho);
    f.rhoux = (RealType)0.5 * (fL.rhoux + fR.rhoux) - (RealType)0.5 * s_max * (sR.rho * sR.ux - sL.rho * sL.ux);
    f.rhouy = (RealType)0.5 * (fL.rhouy + fR.rhouy) - (RealType)0.5 * s_max * (sR.rho * sR.uy - sL.rho * sL.uy);
    f.rhouz = (RealType)0.5 * (fL.rhouz + fR.rhouz) - (RealType)0.5 * s_max * (sR.rho * sR.uz - sL.rho * sL.uz);
    f.E = (RealType)0.5 * (fL.E + fR.E) - (RealType)0.5 * s_max * (sR.E - sL.E);
    if constexpr (IsMultiMaterial) {
        f.alpha1 = (RealType)0.5 * (fL.alpha1 + fR.alpha1) - (RealType)0.5 * s_max * (sR.alpha1 - sL.alpha1);
        f.alpha2 = (RealType)0.5 * (fL.alpha2 + fR.alpha2) - (RealType)0.5 * s_max * (sR.alpha2 - sL.alpha2);
        f.arho1 = (RealType)0.5 * (fL.arho1 + fR.arho1) - (RealType)0.5 * s_max * (sR.arho1 - sL.arho1);
        f.arho2 = (RealType)0.5 * (fL.arho2 + fR.arho2) - (RealType)0.5 * s_max * (sR.arho2 - sL.arho2);
    }
    f.v_face = (RealType)0.5 * (uL + uR);
    return f;
}

template <typename RealType, bool IsMultiMaterial>
Flux3DT<RealType, IsMultiMaterial> getAUSMPlusFlux3D(
    const typename CFDSolver3DImpl<RealType, IsMultiMaterial>::template CellState3DT<RealType, IsMultiMaterial>& sL, 
    const typename CFDSolver3DImpl<RealType, IsMultiMaterial>::template CellState3DT<RealType, IsMultiMaterial>& sR, 
    int dir, RealType gamma, const MultiMat::JWLParams& products, const MultiMat::JWLParams& unreacted,
    bool is_water = false, const Blast::TaitEOSParams* tait = nullptr,
    RealType z_cL = (RealType)0.0, RealType z_cR = (RealType)0.0,
    bool has_gravity = false, RealType gravity_z = (RealType)0.0) {
    (void)z_cL;
    (void)z_cR;
    (void)gravity_z;
    
    RealType aL, aR;
    if (is_water && tait) {
        CellState3D<IsMultiMaterial> sL_tmp{}, sR_tmp{};
        sL_tmp.ux = sL.ux; sL_tmp.uy = sL.uy; sL_tmp.uz = sL.uz; sL_tmp.p = sL.p; sL_tmp.E = sL.E; sL_tmp.rho = sL.rho;
        sR_tmp.ux = sR.ux; sR_tmp.uy = sR.uy; sR_tmp.uz = sR.uz; sR_tmp.p = sR.p; sR_tmp.E = sR.E; sR_tmp.rho = sR.rho;
        aL = (RealType)getSoundSpeed3D<IsMultiMaterial>((double)sL.p, (double)sL.rho, sL_tmp, (double)gamma, products, unreacted, true, tait);
        aR = (RealType)getSoundSpeed3D<IsMultiMaterial>((double)sR.p, (double)sR.rho, sR_tmp, (double)gamma, products, unreacted, true, tait);
    } else if constexpr (IsMultiMaterial) {
        aL = MultiMat::getMixtureSoundSpeed(sL.p, sL.rho, sL.alpha1, sL.alpha2, sL.arho1, sL.arho2, gamma, products, unreacted);
        aR = MultiMat::getMixtureSoundSpeed(sR.p, sR.rho, sR.alpha1, sR.alpha2, sR.arho1, sR.arho2, gamma, products, unreacted);
    } else {
        using std::sqrt;
        aL = sqrt(gamma * sL.p / std::max((RealType)1e-6, sL.rho));
        aR = sqrt(gamma * sR.p / std::max((RealType)1e-6, sR.rho));
    }
    RealType a_half = (RealType)0.5 * (aL + aR);

    RealType uL = (dir == 0) ? sL.ux : (dir == 1 ? sL.uy : sL.uz);
    RealType uR = (dir == 0) ? sR.ux : (dir == 1 ? sR.uy : sR.uz);
    RealType ML = uL / a_half;
    RealType MR = uR / a_half;

    RealType alpha = (RealType)(3.0 / 16.0);
    RealType beta = (RealType)(1.0 / 8.0);

    auto get_M_plus = [beta](RealType M) {
        using std::abs;
        if (abs(M) <= (RealType)1.0) {
            RealType term = (RealType)0.25 * (M + (RealType)1.0) * (M + (RealType)1.0);
            return term + beta * (M * M - (RealType)1.0) * (M * M - (RealType)1.0);
        } else {
            return (RealType)0.5 * (M + abs(M));
        }
    };

    auto get_M_minus = [beta](RealType M) {
        using std::abs;
        if (abs(M) <= (RealType)1.0) {
            RealType term = (RealType)-0.25 * (M - (RealType)1.0) * (M - (RealType)1.0);
            return term - beta * (M * M - (RealType)1.0) * (M * M - (RealType)1.0);
        } else {
            return (RealType)0.5 * (M - abs(M));
        }
    };

    auto get_P_plus = [alpha](RealType M) {
        using std::abs;
        if (abs(M) <= (RealType)1.0) {
            RealType term = (RealType)0.25 * (M + (RealType)1.0) * (M + (RealType)1.0) * ((RealType)2.0 - M);
            return term + alpha * M * (M * M - (RealType)1.0) * (M * M - (RealType)1.0);
        } else {
            return (M >= (RealType)0.0) ? (RealType)1.0 : (RealType)0.0;
        }
    };

    auto get_P_minus = [alpha](RealType M) {
        using std::abs;
        if (abs(M) <= (RealType)1.0) {
            RealType term = (RealType)0.25 * (M - (RealType)1.0) * (M - (RealType)1.0) * ((RealType)2.0 + M);
            return term - alpha * M * (M * M - (RealType)1.0) * (M * M - (RealType)1.0);
        } else {
            return (M < (RealType)0.0) ? (RealType)1.0 : (RealType)0.0;
        }
    };

    RealType M_half_unmod = get_M_plus(ML) + get_M_minus(MR);
    RealType p_half_unmod = get_P_plus(ML) * sL.p + get_P_minus(MR) * sR.p;
    
    // AUSM+-up stabilization terms to prevent carbuncle/cube artifacts with Liou (2006) shock cutoff
    RealType M_bar_sq = (sL.ux*sL.ux + sL.uy*sL.uy + sL.uz*sL.uz + sR.ux*sR.ux + sR.uy*sR.uy + sR.uz*sR.uz) / ((RealType)2.0 * a_half * a_half);
    RealType fa = (M_bar_sq < (RealType)1.0) ? ((RealType)1.0 - M_bar_sq) : (RealType)0.0;
    RealType rho_half = (RealType)0.5 * (sL.rho + sR.rho);

    bool is_large_density_jump = (sL.rho > (RealType)1.5 * sR.rho || sR.rho > (RealType)1.5 * sL.rho);
    if (is_large_density_jump) {
        RealType zL_ausm = std::max((RealType)1e-3, sL.rho * aL);
        RealType zR_ausm = std::max((RealType)1e-3, sR.rho * aR);
        rho_half = (RealType)2.0 * sL.rho * sR.rho / (sL.rho + sR.rho);
        p_half_unmod = (zR_ausm * sL.p + zL_ausm * sR.p) / (zL_ausm + zR_ausm);
    }

    RealType dp_wave = sR.p - sL.p;

    RealType p_scale = (is_water && tait) ? (RealType)tait->B : std::min(sL.p, sR.p);
    RealType dp_rel = (p_scale > (RealType)1e-6) ? (std::abs(dp_wave) / p_scale) : (RealType)0.0;
    RealType Mo_sq = std::min((RealType)1.0, std::max(M_bar_sq, (RealType)1e-6));
    RealType Mo = std::sqrt(Mo_sq);
    RealType fa_Mo = Mo * ((RealType)2.0 - Mo);
    RealType shock_sense = (dp_rel > (RealType)0.2) ? ((RealType)1.0 / ((RealType)1.0 + dp_rel * dp_rel)) : (RealType)1.0;
    RealType Kp = (RealType)0.25 * fa * shock_sense;
    RealType Ku = (RealType)0.75 * fa_Mo * shock_sense;
    if (is_large_density_jump || (dir == 2 && has_gravity && std::abs(uL) < (RealType)1.0e-3 && std::abs(uR) < (RealType)1.0e-3)) {
        Kp = (RealType)0.0;
        if (is_large_density_jump) Ku = (RealType)0.0;
    }
    
    RealType M_half = M_half_unmod - Kp * dp_wave / std::max((RealType)1e-6, rho_half * a_half * a_half);
    RealType p_half = p_half_unmod - Ku * get_P_plus(ML) * get_P_minus(MR) * rho_half * a_half * (uR - uL);

    Flux3DT<RealType, IsMultiMaterial> F;
    if (M_half >= (RealType)0.0) {
        F.rho = M_half * a_half * sL.rho;
        F.rhoux = M_half * a_half * sL.rho * sL.ux + (dir == 0 ? p_half : (RealType)0.0);
        F.rhouy = M_half * a_half * sL.rho * sL.uy + (dir == 1 ? p_half : (RealType)0.0);
        F.rhouz = M_half * a_half * sL.rho * sL.uz + (dir == 2 ? p_half : (RealType)0.0);
        F.E = M_half * a_half * (sL.E + sL.p);
        if constexpr (IsMultiMaterial) {
            F.alpha1 = M_half * a_half * sL.alpha1;
            F.alpha2 = M_half * a_half * sL.alpha2;
            F.arho1 = M_half * a_half * sL.arho1;
            F.arho2 = M_half * a_half * sL.arho2;
        }
    } else {
        F.rho = M_half * a_half * sR.rho;
        F.rhoux = M_half * a_half * sR.rho * sR.ux + (dir == 0 ? p_half : (RealType)0.0);
        F.rhouy = M_half * a_half * sR.rho * sR.uy + (dir == 1 ? p_half : (RealType)0.0);
        F.rhouz = M_half * a_half * sR.rho * sR.uz + (dir == 2 ? p_half : (RealType)0.0);
        F.E = M_half * a_half * (sR.E + sR.p);
        if constexpr (IsMultiMaterial) {
            F.alpha1 = M_half * a_half * sR.alpha1;
            F.alpha2 = M_half * a_half * sR.alpha2;
            F.arho1 = M_half * a_half * sR.arho1;
            F.arho2 = M_half * a_half * sR.arho2;
        }
    }
    F.v_face = M_half * a_half;
    return F;
}

template <typename RealType>
static inline RealType minmod(RealType a, RealType b) {
    if (a * b <= (RealType)0.0) return 0.0;
    return (std::abs(a) < std::abs(b)) ? a : b;
}

template <typename RealType>
static inline RealType weno3(RealType qm1, RealType q0, RealType qp1) {
    double eps = 1e-6;
    double beta0 = (double)(qp1 - q0) * (double)(qp1 - q0);
    double beta1 = (double)(q0 - qm1) * (double)(q0 - qm1);
    double alpha0 = (2.0 / 3.0) / ((eps + beta0) * (eps + beta0));
    double alpha1 = (1.0 / 3.0) / ((eps + beta1) * (eps + beta1));
    double sum_alpha = alpha0 + alpha1;
    double w0, w1;
    if (sum_alpha < 1e-300) {
        w0 = 2.0 / 3.0;
        w1 = 1.0 / 3.0;
    } else {
        w0 = alpha0 / sum_alpha;
        w1 = alpha1 / sum_alpha;
    }
    return (RealType)(w0 * (0.5 * (double)q0 + 0.5 * (double)qp1) + w1 * (-0.5 * (double)qm1 + 1.5 * (double)q0));
}

template <typename RealType>
static inline bool thinc_reconstruct_cell_cpu(
    RealType vM, RealType vC, RealType vP,
    RealType& vFaceL, RealType& vFaceR,
    RealType beta = (RealType)1.6
) {
    if (vC <= (RealType)1e-5) {
        vFaceL = (RealType)0.0;
        vFaceR = (RealType)0.0;
        return true;
    }
    if (vC >= (RealType)(1.0 - 1e-5)) {
        vFaceL = (RealType)1.0;
        vFaceR = (RealType)1.0;
        return true;
    }

    RealType dL = vC - vM;
    RealType dR = vP - vC;

    if (dL * dR <= (RealType)0.0) {
        return false;
    }

    RealType theta = (dR > (RealType)0.0) ? (RealType)1.0 : (RealType)-1.0;
    RealType q = (theta > (RealType)0.0) ? vC : ((RealType)1.0 - vC);
    q = std::clamp(q, (RealType)1e-5, (RealType)(1.0 - 1e-5));

    RealType exp_term = std::exp(beta * ((RealType)2.0 * q - (RealType)1.0));
    RealType cosh_b = std::cosh(beta);
    RealType sinh_b = std::sinh(beta);
    RealType tanh_b = std::tanh(beta);

    RealType y = (cosh_b - exp_term) / sinh_b;
    y = std::clamp(y, (RealType)-0.999999, (RealType)0.999999);

    RealType a0 = (RealType)0.5 * ((RealType)1.0 - y);
    RealType denom = (RealType)1.0 - y * tanh_b;
    RealType tanh_1_minus_x0 = (std::abs(denom) > (RealType)1e-7) ? ((tanh_b - y) / denom) : (RealType)1.0;
    RealType a1 = (RealType)0.5 * ((RealType)1.0 + tanh_1_minus_x0);

    a0 = std::clamp(a0, (RealType)0.0, (RealType)1.0);
    a1 = std::clamp(a1, (RealType)0.0, (RealType)1.0);

    if (theta > (RealType)0.0) {
        vFaceL = a0;
        vFaceR = a1;
    } else {
        vFaceL = (RealType)1.0 - a0;
        vFaceR = (RealType)1.0 - a1;
    }

    return true;
}

template <typename RealType, typename StateT>
static inline RealType evalStratifiedSingleMatEnergy3D(
    const StateT& s, RealType gamma,
    const MultiMat::JWLParams& products, const MultiMat::JWLParams& unreacted,
    const Blast::TaitEOSParams* tait, const Blast::Stratified3DParams& strat,
    double z_eval, double z_dom_lo, double z_dom_hi
) {
    const RealType ke = (RealType)0.5 * s.rho * (s.ux * s.ux + s.uy * s.uy + s.uz * s.uz);
    const double z_cls = std::clamp(z_eval, z_dom_lo, std::max(z_dom_lo, z_dom_hi));
    if ((double)s.rho > 1600.0 || (z_cls < strat.seabed_surface_z && (double)s.rho > 500.0)) {
        const double gs = strat.soil_gamma > 0.0 ? strat.soil_gamma : 4.0;
        const double r0s = strat.soil_density > 0.0 ? strat.soil_density : 2000.0;
        const double c0s = strat.soil_c0 > 0.0 ? strat.soil_c0 : 2500.0;
        const double Bs = (r0s * c0s * c0s) / gs;
        return (RealType)((double)s.rho * Blast::TaitEOSWater::compute_energy_isentropic((double)s.rho, Bs, gs, r0s)) + ke;
    }
    if ((z_cls <= strat.water_surface_z || (double)s.rho >= 300.0) && tait) {
        if (tait->variant == Blast::TaitVariant::Isentropic) {
            return (RealType)((double)s.rho * Blast::TaitEOSWater::compute_energy_isentropic((double)s.rho, tait->B, tait->gamma, tait->rho0)) + ke;
        }
        CellState3D<false> s_tmp{};
        s_tmp.rho = s.rho;
        return (RealType)getEnergy3D<false>((double)s.p, (double)s.rho, s_tmp, (double)gamma, products, unreacted, true, tait) + ke;
    }
    return s.p / (gamma - (RealType)1.0) + ke;
}

template <typename RealType, bool IsMultiMaterial, typename StateT>
static inline RealType evalTotalEnergyConsistent3D(
    const StateT& s, RealType gamma,
    const MultiMat::JWLParams& products, const MultiMat::JWLParams& unreacted,
    bool is_water_tait, const Blast::TaitEOSParams* tait,
    const Blast::Stratified3DParams* strat = nullptr,
    double z_eval = 0.0, double z_dom_lo = 0.0, double z_dom_hi = 0.0
) {
    const RealType ke = (RealType)0.5 * s.rho * (s.ux * s.ux + s.uy * s.uy + s.uz * s.uz);
    if constexpr (IsMultiMaterial) {
        const double a_he = (double)s.alpha1 + (double)s.alpha2;
        bool use_water = false;
        bool use_soil = false;
        if (a_he < 0.5) {
            if (strat && strat->enabled) {
                const double z_cls = std::clamp(z_eval, z_dom_lo, std::max(z_dom_lo, z_dom_hi));
                if ((double)s.rho > 1600.0 || (z_cls < strat->seabed_surface_z && (double)s.rho > 500.0)) {
                    use_soil = true;
                } else if (z_cls <= strat->water_surface_z) {
                    if (!(a_he > 0.02 && (double)s.rho < 100.0)) use_water = true;
                } else if ((double)s.rho >= 300.0) {
                    use_water = true;
                }
            } else if (is_water_tait && tait) {
                if (!(a_he > 0.02 && (double)s.rho < 100.0)) use_water = true;
            }
        }
        if (use_water && tait) {
            if (a_he < 1.0e-8 && tait->variant == Blast::TaitVariant::Isentropic) {
                return (RealType)((double)s.rho * Blast::TaitEOSWater::compute_energy_isentropic((double)s.rho, tait->B, tait->gamma, tait->rho0)) + ke;
            }
            return (RealType)MultiMat::getMixtureEnergyTait<double>((double)s.p, (double)s.rho, (double)s.alpha1, (double)s.alpha2, (double)s.arho1, (double)s.arho2, *tait, products, unreacted) + ke;
        }
        if (use_soil && strat) {
            const double gs = strat->soil_gamma > 0.0 ? strat->soil_gamma : 4.0;
            const double r0s = strat->soil_density > 0.0 ? strat->soil_density : 2000.0;
            const double c0s = strat->soil_c0 > 0.0 ? strat->soil_c0 : 2500.0;
            const double Bs = (r0s * c0s * c0s) / gs;
            return (RealType)((double)s.rho * Blast::TaitEOSWater::compute_energy_isentropic((double)s.rho, Bs, gs, r0s)) + ke;
        }
        return (RealType)MultiMat::getMixtureEnergy((double)s.p, (double)s.rho, (double)s.alpha1, (double)s.alpha2, (double)s.arho1, (double)s.arho2, (double)gamma, products, unreacted) + ke;
    } else if (is_water_tait && tait) {
        CellState3D<IsMultiMaterial> s_tmp{};
        s_tmp.rho = s.rho;
        return (RealType)getEnergy3D<IsMultiMaterial>((double)s.p, (double)s.rho, s_tmp, (double)gamma, products, unreacted, true, tait) + ke;
    } else {
        return s.p / (gamma - (RealType)1.0) + ke;
    }
}

template <typename RealType, bool IsMultiMaterial>
typename CFDSolver3DImpl<RealType, IsMultiMaterial>::template CellState3DT<RealType, IsMultiMaterial> reconstruct(
    const typename CFDSolver3DImpl<RealType, IsMultiMaterial>::template CellState3DT<RealType, IsMultiMaterial>& sL, 
    const typename CFDSolver3DImpl<RealType, IsMultiMaterial>::template CellState3DT<RealType, IsMultiMaterial>& sC, 
    const typename CFDSolver3DImpl<RealType, IsMultiMaterial>::template CellState3DT<RealType, IsMultiMaterial>& sR, 
    RealType side, int spatialOrder, RealType gamma, const MultiMat::JWLParams& products, const MultiMat::JWLParams& unreacted,
    bool is_water = false, const Blast::TaitEOSParams* tait = nullptr,
    const Blast::Stratified3DParams* strat = nullptr,
    double z_eval = 0.0, double z_dom_lo = 0.0, double z_dom_hi = 0.0) {
    
    typename CFDSolver3DImpl<RealType, IsMultiMaterial>::template CellState3DT<RealType, IsMultiMaterial> res;
    
    if (spatialOrder == 1) {
        res = sC;
        res.E = evalTotalEnergyConsistent3D<RealType, IsMultiMaterial>(
            res, gamma, products, unreacted, is_water, tait, strat, z_eval, z_dom_lo, z_dom_hi);
        return res;
    }
    
    auto slope = [&](RealType L, RealType C, RealType R) { return minmod(C - L, R - C); };

    if (spatialOrder == 3) {
        if (side < (RealType)0.0) { // Right-biased for left face of i+1
            res.rho = std::max((RealType)1e-7, weno3(sR.rho, sC.rho, sL.rho));
            res.ux = weno3(sR.ux, sC.ux, sL.ux);
            res.uy = weno3(sR.uy, sC.uy, sL.uy);
            res.uz = weno3(sR.uz, sC.uz, sL.uz);
            res.p = std::max((RealType)1e-7, weno3(sR.p, sC.p, sL.p));
            if constexpr (IsMultiMaterial) {
                res.alpha1 = std::clamp(weno3(sR.alpha1, sC.alpha1, sL.alpha1), (RealType)0.0, (RealType)1.0);
                res.alpha2 = std::clamp(weno3(sR.alpha2, sC.alpha2, sL.alpha2), (RealType)0.0, (RealType)1.0);
            }
        } else { // Left-biased for right face of i
            res.rho = std::max((RealType)1e-7, weno3(sL.rho, sC.rho, sR.rho));
            res.ux = weno3(sL.ux, sC.ux, sR.ux);
            res.uy = weno3(sL.uy, sC.uy, sR.uy);
            res.uz = weno3(sL.uz, sC.uz, sR.uz);
            res.p = std::max((RealType)1e-7, weno3(sL.p, sC.p, sR.p));
            if constexpr (IsMultiMaterial) {
                res.alpha1 = std::clamp(weno3(sL.alpha1, sC.alpha1, sR.alpha1), (RealType)0.0, (RealType)1.0);
                res.alpha2 = std::clamp(weno3(sL.alpha2, sC.alpha2, sR.alpha2), (RealType)0.0, (RealType)1.0);
            }
        }
    } else { // spatialOrder == 2 (MinMod)
        res.rho = sC.rho + side * slope(sL.rho, sC.rho, sR.rho);
        res.ux = sC.ux + side * slope(sL.ux, sC.ux, sR.ux);
        res.uy = sC.uy + side * slope(sL.uy, sC.uy, sR.uy);
        res.uz = sC.uz + side * slope(sL.uz, sC.uz, sR.uz);
        res.p = sC.p + side * slope(sL.p, sC.p, sR.p);

        if constexpr (IsMultiMaterial) {
            res.alpha1 = std::clamp(sC.alpha1 + side * slope(sL.alpha1, sC.alpha1, sR.alpha1), (RealType)0.0, (RealType)1.0);
            res.alpha2 = std::clamp(sC.alpha2 + side * slope(sL.alpha2, sC.alpha2, sR.alpha2), (RealType)0.0, (RealType)1.0);
        }
    }

    if constexpr (IsMultiMaterial) {
        // Apply THINC-BVD for sharp volume fraction interface capturing
        RealType thinc_L_a1, thinc_R_a1;
        bool ok_a1 = thinc_reconstruct_cell_cpu(sL.alpha1, sC.alpha1, sR.alpha1, thinc_L_a1, thinc_R_a1, (RealType)1.6);
        if (ok_a1 && sC.alpha1 > (RealType)1e-4 && sC.alpha1 < (RealType)(1.0 - 1e-4)) {
            res.alpha1 = (side > (RealType)0.0) ? thinc_R_a1 : thinc_L_a1;
        }

        RealType thinc_L_a2, thinc_R_a2;
        bool ok_a2 = thinc_reconstruct_cell_cpu(sL.alpha2, sC.alpha2, sR.alpha2, thinc_L_a2, thinc_R_a2, (RealType)1.6);
        if (ok_a2 && sC.alpha2 > (RealType)1e-4 && sC.alpha2 < (RealType)(1.0 - 1e-4)) {
            res.alpha2 = (side > (RealType)0.0) ? thinc_R_a2 : thinc_L_a2;
        }

        res.alpha1 = std::clamp(res.alpha1, (RealType)0.0, (RealType)1.0);
        res.alpha2 = std::clamp(res.alpha2, (RealType)0.0, (RealType)(1.0 - res.alpha1));

        // Asymptotic machine-epsilon cutoff (Directive 19 Scale Isolation)
        const RealType a_eps = (RealType)1.0e-14;

        // Abgrall-consistent intrinsic phase density reconstruction
        RealType r1 = (sC.alpha1 > a_eps) ? (sC.arho1 / sC.alpha1) : sC.rho;
        RealType r2 = (sC.alpha2 > a_eps) ? (sC.arho2 / sC.alpha2) : sC.rho;
        RealType a0 = std::max((RealType)0.0, (RealType)1.0 - sC.alpha1 - sC.alpha2);
        RealType r0 = (a0 > a_eps) ? std::max((RealType)1e-7, (sC.rho - sC.arho1 - sC.arho2) / a0) : sC.rho;

        RealType r1_L = (sL.alpha1 > a_eps) ? (sL.arho1 / sL.alpha1) : r1;
        RealType r1_R = (sR.alpha1 > a_eps) ? (sR.arho1 / sR.alpha1) : r1;
        RealType r2_L = (sL.alpha2 > a_eps) ? (sL.arho2 / sL.alpha2) : r2;
        RealType r2_R = (sR.alpha2 > a_eps) ? (sR.arho2 / sR.alpha2) : r2;

        RealType a0_L = std::max((RealType)0.0, (RealType)1.0 - sL.alpha1 - sL.alpha2);
        RealType r0_L = (a0_L > a_eps) ? std::max((RealType)1e-7, (sL.rho - sL.arho1 - sL.arho2) / a0_L) : r0;
        RealType a0_R = std::max((RealType)0.0, (RealType)1.0 - sR.alpha1 - sR.alpha2);
        RealType r0_R = (a0_R > a_eps) ? std::max((RealType)1e-7, (sR.rho - sR.arho1 - sR.arho2) / a0_R) : r0;

        RealType r1_face = std::max((RealType)1e-7, r1 + side * slope(r1_L, r1, r1_R));
        RealType r2_face = std::max((RealType)1e-7, r2 + side * slope(r2_L, r2, r2_R));
        RealType r0_face = std::max((RealType)1e-7, r0 + side * slope(r0_L, r0, r0_R));

        res.arho1 = res.alpha1 * r1_face;
        res.arho2 = res.alpha2 * r2_face;
        RealType a0_face = std::max((RealType)0.0, (RealType)1.0 - res.alpha1 - res.alpha2);
        res.rho = res.arho1 + res.arho2 + a0_face * r0_face;
        res.rho = std::max((RealType)1e-7, res.rho);
        res.arho1 = std::clamp(res.arho1, (RealType)0.0, res.rho);
        res.arho2 = std::clamp(res.arho2, (RealType)0.0, res.rho - res.arho1);
    }

    res.E = evalTotalEnergyConsistent3D<RealType, IsMultiMaterial>(
        res, gamma, products, unreacted, is_water, tait, strat, z_eval, z_dom_lo, z_dom_hi);

    return res;
}

template <typename RealType, bool IsMultiMaterial>
void CFDSolver3DImpl<RealType, IsMultiMaterial>::getSliceDimensions(const Slice3D& slice, int& w, int& h, int& depth) const {
    int stride = slice.stride > 0 ? slice.stride : 1;
    depth = 1;
    int scale = 1;
    if (slice.axis == "xy" || slice.axis == "obstacles") {
        w = ((nx + stride - 1) / stride) * scale;
        h = ((ny + stride - 1) / stride) * scale;
    } else if (slice.axis == "xz") {
        w = ((nx + stride - 1) / stride) * scale;
        h = ((nz + stride - 1) / stride) * scale;
    } else if (slice.axis == "yz") {
        w = ((ny + stride - 1) / stride) * scale;
        h = ((nz + stride - 1) / stride) * scale;
    } else if (slice.axis == "volume") {
        int desired_factor = 1;
        int factor = desired_factor;
        while (factor > 1) {
            int test_w = ((nx + stride - 1) / stride) * factor;
            int test_h = ((ny + stride - 1) / stride) * factor;
            int test_d = ((nz + stride - 1) / stride) * factor;
            size_t test_voxels = (size_t)test_w * test_h * test_d;
            if (test_voxels <= 100000000ULL) break;
            factor /= 2;
        }
        if (factor < 1) factor = 1;

        w = ((nx + stride - 1) / stride) * factor;
        h = ((ny + stride - 1) / stride) * factor;
        depth = ((nz + stride - 1) / stride) * factor;
    } else {
        w = 0; h = 0; depth = 0;
    }
}

template <typename RealType, bool IsMultiMaterial>
void CFDSolver3DImpl<RealType, IsMultiMaterial>::computeFluxes(double dt, std::vector<ConservativeTile3D<RealType, IsMultiMaterial>>& target_pool) {
    RealType invDx = (RealType)(1.0 / cellSize);
    RealType gamma_r = (RealType)gamma;
    RealType dt_r = (RealType)dt;
    bool useAUSM = (currentFluxScheme == "AUSM+");
    int n_active = (int)active_tile_indices.size();
    const int G = patch_ghost_margin;
    const double dA_dt_coarse = cellSize * cellSize * dt;
    const bool has_coarse_cap = !coarse_capture_entries.empty();
    const bool has_fine_cap = (child_flux_reg != nullptr && G > 0);

    auto pack_flux_comp = [](const Flux3DT<RealType, IsMultiMaterial>& flx, double* out) {
        out[0] = static_cast<double>(flx.rho);
        out[1] = static_cast<double>(flx.rhoux);
        out[2] = static_cast<double>(flx.rhouy);
        out[3] = static_cast<double>(flx.rhouz);
        out[4] = static_cast<double>(flx.E);
        if constexpr (IsMultiMaterial) {
            out[5] = static_cast<double>(flx.alpha1);
            out[6] = static_cast<double>(flx.alpha2);
            out[7] = static_cast<double>(flx.arho1);
            out[8] = static_cast<double>(flx.arho2);
            out[9] = static_cast<double>(flx.v_face);
        }
    };

    #pragma omp parallel for schedule(guided)
    for (int a = 0; a < n_active; ++a) {
        int t_idx = active_tile_indices[a];
        int tx = t_idx % n_tiles_x;
        int ty = (t_idx / n_tiles_x) % n_tiles_y;
        int tz = t_idx / (n_tiles_x * n_tiles_y);

        auto& u = target_pool[t_idx];
        bool is_interior_tile = tile_is_fully_interior[t_idx];
        const int cap_begin = has_coarse_cap ? coarse_capture_tile_offsets[static_cast<size_t>(t_idx)] : 0;
        const int cap_end   = has_coarse_cap ? coarse_capture_tile_offsets[static_cast<size_t>(t_idx + 1)] : 0;

        for (int k = 0; k < TILE_SIZE_3D; ++k) {
            int gz = tz * TILE_SIZE_3D + k;
            if (gz >= nz || (G > 0 && (gz < G || gz >= nz - G))) continue;
            for (int j = 0; j < TILE_SIZE_3D; ++j) {
                int gy = ty * TILE_SIZE_3D + j;
                if (gy >= ny || (G > 0 && (gy < G || gy >= ny - G))) continue;
                for (int i = 0; i < TILE_SIZE_3D; ++i) {
                    int gx = tx * TILE_SIZE_3D + i;
                    if (gx >= nx || (G > 0 && (gx < G || gx >= nx - G))) continue;
                    int idx = i + j * TILE_SIZE_3D + k * TILE_SIZE_3D * TILE_SIZE_3D;

                    auto is_solid_cell = [&](int x, int y, int z) -> bool {
                        if (geom_pool.empty()) return false;
                        if (G > 0) {
                            if (patch_touches_domain_bc[0] && x < G) return bcXmin == BCType3D::REFLECTIVE;
                            if (patch_touches_domain_bc[1] && x >= nx - G) return bcXmax == BCType3D::REFLECTIVE;
                            if (patch_touches_domain_bc[2] && y < G) return bcYmin == BCType3D::REFLECTIVE;
                            if (patch_touches_domain_bc[3] && y >= ny - G) return bcYmax == BCType3D::REFLECTIVE;
                            if (patch_touches_domain_bc[4] && z < G) return bcZmin == BCType3D::REFLECTIVE;
                            if (patch_touches_domain_bc[5] && z >= nz - G) return bcZmax == BCType3D::REFLECTIVE;
                            if (x < 0 || x >= nx || y < 0 || y >= ny || z < 0 || z >= nz) return false;
                        } else {
                            if (x < 0) return bcXmin == BCType3D::REFLECTIVE;
                            if (x >= nx) return bcXmax == BCType3D::REFLECTIVE;
                            if (y < 0) return bcYmin == BCType3D::REFLECTIVE;
                            if (y >= ny) return bcYmax == BCType3D::REFLECTIVE;
                            if (z < 0) return bcZmin == BCType3D::REFLECTIVE;
                            if (z >= nz) return bcZmax == BCType3D::REFLECTIVE;
                        }
                        int st_idx = (x >> 3) + (y >> 3) * n_tiles_x + (z >> 3) * n_tiles_x * n_tiles_y;
                        int sc_idx = (x & 7) + (y & 7) * 8 + (z & 7) * 64;
                        return geom_pool[st_idx].cells[sc_idx].is_boundary;
                    };

                    bool is_boundary = false;
                    if (!geom_pool.empty() && !is_interior_tile) {
                        int c = (gx & 7) + (gy & 7) * 8 + (gz & 7) * 64;
                        is_boundary = geom_pool[t_idx].cells[c].is_boundary;
                    }

                    if (!is_boundary) {
                        auto sC = sampleStateInternal(gx, gy, gz);

                        RealType dt_dx = dt_r * invDx;

                        auto sample_func = [&](int tx_val, int ty_val, int tz_val, int qx_val, int qy_val, int qz_val, int dir_val) {
                            if (is_interior_tile) {
                                return sampleStateInternal(tx_val, ty_val, tz_val);
                            } else {
                                return sampleStateInternalIDW(tx_val, ty_val, tz_val, qx_val, qy_val, qz_val, dir_val);
                            }
                        };

                        auto compute_face_flux = [&](int dir,
                                                     int xL, int yL, int zL,
                                                     int xR, int yR, int zR,
                                                     int xLL, int yLL, int zLL,
                                                     int xRR, int yRR, int zRR) -> Flux3DT<RealType, IsMultiMaterial> {
                            bool solid_L = !is_interior_tile && is_solid_cell(xL, yL, zL);
                            bool solid_R = !is_interior_tile && is_solid_cell(xR, yR, zR);
                            if (solid_L && solid_R) {
                                return Flux3DT<RealType, IsMultiMaterial>{};
                            }
                            if (solid_L || solid_R) {
                                auto sL1 = sample_func(xL, yL, zL, gx, gy, gz, dir);
                                auto sR1 = sample_func(xR, yR, zR, gx, gy, gz, dir);
                                auto s_fluid = solid_L ? sR1 : sL1;
                                int s_gx = solid_L ? xL : xR;
                                int s_gy = solid_L ? yL : yR;
                                int s_gz = solid_L ? zL : zR;
                                int f_gz = solid_L ? zR : zL;
                                int ntx_dim = (nx + 7) / 8, nty_dim = (ny + 7) / 8;
                                int s_t_idx = (s_gx / 8) + (s_gy / 8) * ntx_dim + (s_gz / 8) * ntx_dim * nty_dim;
                                int s_c_idx = (s_gx % 8) + (s_gy % 8) * 8 + (s_gz % 8) * 64;

                                RealType vw_x = (RealType)0.0, vw_y = (RealType)0.0, vw_z = (RealType)0.0;
                                if (!solid_vel_tiles.empty() && s_t_idx >= 0 && s_t_idx < (int)solid_vel_tiles.size()) {
                                    vw_x = (RealType)solid_vel_tiles[s_t_idx].vx[s_c_idx];
                                    vw_y = (RealType)solid_vel_tiles[s_t_idx].vy[s_c_idx];
                                    vw_z = (RealType)solid_vel_tiles[s_t_idx].vz[s_c_idx];
                                }

                                RealType vn_wall = (dir == 0) ? vw_x : ((dir == 1) ? vw_y : vw_z);
                                RealType vn_fluid = (dir == 0) ? s_fluid.ux : ((dir == 1) ? s_fluid.uy : s_fluid.uz);
                                RealType n_out = solid_R ? (RealType)1.0 : (RealType)(-1.0);
                                RealType v_rel = n_out * (vn_fluid - vn_wall);
                                RealType p_base = s_fluid.p;
                                RealType g_z_val = (RealType)(this->stratified_params.enabled ? this->stratified_params.gravity_z : this->gravity_z);
                                RealType g_dir = (dir == 0) ? (RealType)this->gravity_x : ((dir == 1) ? (RealType)this->gravity_y : g_z_val);
                                if (g_dir != (RealType)0.0) {
                                    if (this->stratified_params.enabled && dir == 2) {
                                        double a_f = 0.0;
                                        if constexpr (IsMultiMaterial) {
                                            a_f = (double)(s_fluid.alpha1 + s_fluid.alpha2);
                                        }
                                        const double z_dom_lo_w = this->patch_touches_domain_bc[4]
                                            ? (this->zmin + (static_cast<double>(G) + 0.5) * this->cellSize) : -1.0e30;
                                        const double z_dom_hi_w = this->patch_touches_domain_bc[5]
                                            ? (this->zmin + (static_cast<double>(this->nz - G) - 0.5) * this->cellSize) : 1.0e30;
                                        const double z_f = zmin + ((double)f_gz + 0.5) * cellSize;
                                        const double z_w = z_f + 0.5 * (double)n_out * cellSize;
                                        const int zId_f = DetailTait64::classifyStratifiedZoneExact(
                                            this->stratified_params, z_f, z_dom_lo_w, z_dom_hi_w, a_f, (double)s_fluid.rho);
                                        if (zId_f >= 0 && zId_f <= 2) {
                                            double p0_f = 0.0, r0_f = 0.0, p0_w = 0.0, r0_w = 0.0;
                                            DetailTait64::evalStratifiedZoneRefExact(this->stratified_params, this->gravity_z, z_f, zId_f, p0_f, r0_f);
                                            DetailTait64::evalStratifiedZoneRefExact(this->stratified_params, this->gravity_z, z_w, zId_f, p0_w, r0_w);
                                            p_base += (RealType)(p0_w - p0_f);
                                        } else {
                                            p_base += (RealType)0.5 * n_out * s_fluid.rho * g_dir * (RealType)this->cellSize;
                                        }
                                    } else {
                                        p_base += (RealType)0.5 * n_out * s_fluid.rho * g_dir * (RealType)this->cellSize;
                                    }
                                }
                                RealType p_wall = p_base;
                                if (v_rel > (RealType)0.0) {
                                    RealType rho_f = std::max((RealType)1e-6, s_fluid.rho);
                                    RealType p_f = std::max((RealType)1.0, p_base);
                                    RealType g_eff = gamma_r;
                                    RealType c_f = std::sqrt(g_eff * p_f / rho_f);
                                    if constexpr (IsMultiMaterial) {
                                        if (this->is_water_tait_val) {
                                            c_f = MultiMat::getMixtureSoundSpeedTait<RealType>(
                                                p_base, rho_f, s_fluid.alpha1, s_fluid.alpha2, s_fluid.arho1, s_fluid.arho2,
                                                this->tait_water_params, currentMaterials.products, currentMaterials.unreacted);
                                        } else {
                                            c_f = MultiMat::getMixtureSoundSpeed<RealType>(
                                                p_base, rho_f, s_fluid.alpha1, s_fluid.alpha2, s_fluid.arho1, s_fluid.arho2,
                                                g_eff, currentMaterials.products, currentMaterials.unreacted);
                                        }
                                        c_f = std::max((RealType)1.0, c_f);
                                    } else if (this->is_water_tait_val) {
                                        CellState3D<IsMultiMaterial> s_tmp{};
                                        s_tmp.rho = rho_f;
                                        c_f = (RealType)getSoundSpeed3D<IsMultiMaterial>((double)p_base, (double)rho_f, s_tmp, (double)gamma, currentMaterials.products, currentMaterials.unreacted, true, &this->tait_water_params);
                                    }
                                    RealType b_sh = (RealType)0.25 * (g_eff + (RealType)1.0) * v_rel;
                                    RealType w_s = b_sh + std::sqrt(b_sh * b_sh + c_f * c_f);
                                    p_wall = p_base + rho_f * w_s * v_rel;
                                }
                                Flux3DT<RealType, IsMultiMaterial> flx{};
                                flx.rhoux = (dir == 0) ? p_wall : (RealType)0.0;
                                flx.rhouy = (dir == 1) ? p_wall : (RealType)0.0;
                                flx.rhouz = (dir == 2) ? p_wall : (RealType)0.0;
                                flx.E     = p_wall * vn_wall;
                                return flx;
                            }
                            auto sL2 = sample_func(xLL, yLL, zLL, gx, gy, gz, dir);
                            auto sL1 = sample_func(xL, yL, zL, gx, gy, gz, dir);
                            auto sR1 = sample_func(xR, yR, zR, gx, gy, gz, dir);
                            auto sR2 = sample_func(xRR, yRR, zRR, gx, gy, gz, dir);

                            int eff_order = spatialOrder;
                            if (!is_interior_tile && (is_solid_cell(xLL, yLL, zLL) || is_solid_cell(xRR, yRR, zRR))) {
                                eff_order = 1;
                            }
                            const double z_dom_lo = this->patch_touches_domain_bc[4]
                                ? (this->zmin + (static_cast<double>(G) + 0.5) * this->cellSize) : -1.0e30;
                            const double z_dom_hi = this->patch_touches_domain_bc[5]
                                ? (this->zmin + (static_cast<double>(this->nz - G) - 0.5) * this->cellSize) : 1.0e30;
                            RealType z_cL = (RealType)this->zmin + ((RealType)zL + (RealType)0.5) * (RealType)this->cellSize;
                            RealType z_cR = (RealType)this->zmin + ((RealType)zR + (RealType)0.5) * (RealType)this->cellSize;
                            auto get_mat_cpu = [&](const auto& state, RealType z_c) -> int {
                                if (!this->stratified_params.enabled) return 0;
                                RealType a_he = (RealType)0.0;
                                if constexpr (IsMultiMaterial) {
                                    a_he = state.alpha1 + state.alpha2;
                                    if (state.alpha1 >= (RealType)0.02 || (state.rho > (RealType)0.0 && state.arho1 / state.rho >= (RealType)0.02)) {
                                        return 3; // Detonation products
                                    }
                                }
                                if (a_he > (RealType)0.5) return 3; // Dominant HE
                                const double z_cls = std::clamp((double)z_c, z_dom_lo, std::max(z_dom_lo, z_dom_hi));
                                if (state.rho > (RealType)1600.0 || (z_cls < this->stratified_params.seabed_surface_z && state.rho > (RealType)500.0)) return 2; // Soil
                                if (z_cls <= this->stratified_params.water_surface_z) {
                                    if (a_he > (RealType)0.02 && state.rho < (RealType)100.0) return 0; // Gas cavity
                                    return 1; // Water
                                }
                                if (state.rho >= (RealType)300.0) return 1; // Splash / plume
                                return 0; // Gas
                            };
                            int mat_L = get_mat_cpu(sL1, z_cL);
                            int mat_R = get_mat_cpu(sR1, z_cR);
                            if (mat_L != mat_R && (mat_L == 2 || mat_R == 2)) {
                                eff_order = 1;
                            }
                            const double z_face = (dir == 2)
                                ? (this->zmin + static_cast<double>(zR) * this->cellSize)
                                : static_cast<double>(z_cL);
                            auto wL = reconstruct<RealType, IsMultiMaterial>(sL2, sL1, sR1, (RealType)0.5, eff_order, gamma_r, currentMaterials.products, currentMaterials.unreacted, this->is_water_tait_val, &this->tait_water_params, &this->stratified_params, z_face, z_dom_lo, z_dom_hi);
                            auto wR = reconstruct<RealType, IsMultiMaterial>(sL1, sR1, sR2, (RealType)-0.5, eff_order, gamma_r, currentMaterials.products, currentMaterials.unreacted, this->is_water_tait_val, &this->tait_water_params, &this->stratified_params, z_face, z_dom_lo, z_dom_hi);
                            bool has_g = this->stratified_params.enabled || std::abs(this->gravity_z) > 1e-6;
                            RealType g_z = (RealType)(this->stratified_params.enabled ? this->stratified_params.gravity_z : this->gravity_z);

                            if constexpr (!IsMultiMaterial) {
                                if (this->stratified_params.enabled && dir != 2) {
                                    wL.E = evalStratifiedSingleMatEnergy3D<RealType>(wL, gamma_r, currentMaterials.products, currentMaterials.unreacted, &this->tait_water_params, this->stratified_params, (double)z_cL, z_dom_lo, z_dom_hi);
                                    wR.E = evalStratifiedSingleMatEnergy3D<RealType>(wR, gamma_r, currentMaterials.products, currentMaterials.unreacted, &this->tait_water_params, this->stratified_params, (double)z_cR, z_dom_lo, z_dom_hi);
                                }
                            }

                            if (this->stratified_params.enabled && dir == 2 && has_g) {
                                const double z_LL = this->zmin + ((double)zLL + 0.5) * this->cellSize;
                                const double z_Lz = this->zmin + ((double)zL  + 0.5) * this->cellSize;
                                const double z_Rz = this->zmin + ((double)zR  + 0.5) * this->cellSize;
                                const double z_RR = this->zmin + ((double)zRR + 0.5) * this->cellSize;
                                const double z_fc = this->zmin + (double)zR * this->cellSize;
                                double a_LL = 0.0, a_L = 0.0, a_R = 0.0, a_RR = 0.0;
                                if constexpr (IsMultiMaterial) {
                                    a_LL = (double)(sL2.alpha1 + sL2.alpha2);
                                    a_L  = (double)(sL1.alpha1 + sL1.alpha2);
                                    a_R  = (double)(sR1.alpha1 + sR1.alpha2);
                                    a_RR = (double)(sR2.alpha1 + sR2.alpha2);
                                }
                                const int zId_LL = DetailTait64::classifyStratifiedZoneExact(this->stratified_params, z_LL, z_dom_lo, z_dom_hi, a_LL, (double)sL2.rho);
                                const int zId_L  = DetailTait64::classifyStratifiedZoneExact(this->stratified_params, z_Lz, z_dom_lo, z_dom_hi, a_L,  (double)sL1.rho);
                                const int zId_R  = DetailTait64::classifyStratifiedZoneExact(this->stratified_params, z_Rz, z_dom_lo, z_dom_hi, a_R,  (double)sR1.rho);
                                const int zId_RR = DetailTait64::classifyStratifiedZoneExact(this->stratified_params, z_RR, z_dom_lo, z_dom_hi, a_RR, (double)sR2.rho);
                                if (zId_L >= 0 && zId_L <= 2 && zId_R >= 0 && zId_R <= 2) {
                                    double p0_L = 0.0, r0_L = 0.0, p0_fL = 0.0, r0_fL = 0.0;
                                    DetailTait64::evalStratifiedZoneRefExact(this->stratified_params, this->gravity_z, z_Lz, zId_L, p0_L,  r0_L);
                                    DetailTait64::evalStratifiedZoneRefExact(this->stratified_params, this->gravity_z, z_fc, zId_L, p0_fL, r0_fL);
                                    double dp_wL = (double)sL1.p   - p0_L;
                                    double dr_wL = (double)sL1.rho - r0_L;
                                    if (eff_order >= 2 && zId_LL == zId_L && zId_R == zId_L) {
                                        double p0_LL = 0.0, r0_LL = 0.0, p0_R_in_L = 0.0, r0_R_in_L = 0.0;
                                        DetailTait64::evalStratifiedZoneRefExact(this->stratified_params, this->gravity_z, z_LL, zId_L, p0_LL,     r0_LL);
                                        DetailTait64::evalStratifiedZoneRefExact(this->stratified_params, this->gravity_z, z_Rz, zId_L, p0_R_in_L, r0_R_in_L);
                                        dp_wL += 0.5 * minmod<double>(dp_wL - ((double)sL2.p   - p0_LL), ((double)sR1.p   - p0_R_in_L) - dp_wL);
                                        dr_wL += 0.5 * minmod<double>(dr_wL - ((double)sL2.rho - r0_LL), ((double)sR1.rho - r0_R_in_L) - dr_wL);
                                    }

                                    double p0_R = 0.0, r0_R = 0.0, p0_fR = 0.0, r0_fR = 0.0;
                                    DetailTait64::evalStratifiedZoneRefExact(this->stratified_params, this->gravity_z, z_Rz, zId_R, p0_R,  r0_R);
                                    DetailTait64::evalStratifiedZoneRefExact(this->stratified_params, this->gravity_z, z_fc, zId_R, p0_fR, r0_fR);
                                    double dp_wR = (double)sR1.p   - p0_R;
                                    double dr_wR = (double)sR1.rho - r0_R;
                                    if (eff_order >= 2 && zId_L == zId_R && zId_RR == zId_R) {
                                        double p0_L_in_R = 0.0, r0_L_in_R = 0.0, p0_RR = 0.0, r0_RR = 0.0;
                                        DetailTait64::evalStratifiedZoneRefExact(this->stratified_params, this->gravity_z, z_Lz, zId_R, p0_L_in_R, r0_L_in_R);
                                        DetailTait64::evalStratifiedZoneRefExact(this->stratified_params, this->gravity_z, z_RR, zId_R, p0_RR,     r0_RR);
                                        dp_wR -= 0.5 * minmod<double>(dp_wR - ((double)sL1.p   - p0_L_in_R), ((double)sR2.p   - p0_RR) - dp_wR);
                                        dr_wR -= 0.5 * minmod<double>(dr_wR - ((double)sL1.rho - r0_L_in_R), ((double)sR2.rho - r0_RR) - dr_wR);
                                    }

                                    auto zone_p_floor = [&](int zId) -> double {
                                        if (zId == 0) return 1.0e-7;
                                        if (zId == 1) return this->is_water_tait_val ? this->tait_water_params.p_cav : Blast::TaitEOSWater::P_CAV;
                                        return (this->stratified_params.soil_p_cav != 0.0) ? this->stratified_params.soil_p_cav : -1.0e5;
                                    };
                                    wL.p = (RealType)std::max(zone_p_floor(zId_L), p0_fL + dp_wL);
                                    wR.p = (RealType)std::max(zone_p_floor(zId_R), p0_fR + dp_wR);
                                    if (a_L < 1.0e-6) wL.rho = (RealType)std::max(1.0e-7, r0_fL + dr_wL);
                                    if (a_R < 1.0e-6) wR.rho = (RealType)std::max(1.0e-7, r0_fR + dr_wR);
                                    if constexpr (IsMultiMaterial) {
                                        wL.E = evalTotalEnergyConsistent3D<RealType, true>(
                                            wL, gamma_r, currentMaterials.products, currentMaterials.unreacted,
                                            this->is_water_tait_val, &this->tait_water_params, &this->stratified_params,
                                            (double)z_cL, z_dom_lo, z_dom_hi);
                                        wR.E = evalTotalEnergyConsistent3D<RealType, true>(
                                            wR, gamma_r, currentMaterials.products, currentMaterials.unreacted,
                                            this->is_water_tait_val, &this->tait_water_params, &this->stratified_params,
                                            (double)z_cR, z_dom_lo, z_dom_hi);
                                    } else {
                                        wL.E = evalStratifiedSingleMatEnergy3D<RealType>(
                                            wL, gamma_r, currentMaterials.products, currentMaterials.unreacted,
                                            &this->tait_water_params, this->stratified_params,
                                            (double)z_cL, z_dom_lo, z_dom_hi);
                                        wR.E = evalStratifiedSingleMatEnergy3D<RealType>(
                                            wR, gamma_r, currentMaterials.products, currentMaterials.unreacted,
                                            &this->tait_water_params, this->stratified_params,
                                            (double)z_cR, z_dom_lo, z_dom_hi);
                                    }
                                }
                            }

                            auto flx = useAUSM ? getAUSMPlusFlux3D<RealType, IsMultiMaterial>(wL, wR, dir, gamma_r, currentMaterials.products, currentMaterials.unreacted, this->is_water_tait_val, &this->tait_water_params, z_cL, z_cR, has_g, g_z)
                                           : getRusanovFlux3D<RealType, IsMultiMaterial>(wL, wR, dir, gamma_r, currentMaterials.products, currentMaterials.unreacted, this->is_water_tait_val, &this->tait_water_params);
                            if constexpr (IsMultiMaterial) {
                                // Scale-isolated Hu-Adams-Shu (JCP 2013) conservative species flux positivity limiter:
                                // Activates ONLY when a face would drain a cell's t^n phase partial density arho_k < 0,
                                // preserving exact total mass flux flx.rho and exact conservation across faces & FluxRegister3D.
                                auto sample_n_masses = [&](int cx_in, int cy_in, int cz_in,
                                                           double& r_n, double& m0_n, double& m1_n, double& m2_n) {
                                    const int cx = std::clamp(cx_in, 0, nx - 1);
                                    const int cy = std::clamp(cy_in, 0, ny - 1);
                                    const int cz = std::clamp(cz_in, 0, nz - 1);
                                    const int tn = (cx >> 3) + (cy >> 3) * n_tiles_x + (cz >> 3) * n_tiles_x * n_tiles_y;
                                    const int cn = (cx & 7) + ((cy & 7) << 3) + ((cz & 7) << 6);
                                    const auto& st_n = states_pred[tn];
                                    r_n  = std::max(1.0e-15, static_cast<double>(st_n.rho[cn]));
                                    m1_n = std::clamp(static_cast<double>(st_n.arho1[cn]), 0.0, r_n);
                                    m2_n = std::clamp(static_cast<double>(st_n.arho2[cn]), 0.0, r_n - m1_n);
                                    m0_n = std::max(0.0, r_n - m1_n - m2_n);
                                };
                                double rL_n = 0.0, m0L = 0.0, m1L = 0.0, m2L = 0.0;
                                double rR_n = 0.0, m0R = 0.0, m1R = 0.0, m2R = 0.0;
                                sample_n_masses(xL, yL, zL, rL_n, m0L, m1L, m2L);
                                sample_n_masses(xR, yR, zR, rR_n, m0R, m1R, m2R);

                                const double dtdx_d = std::max(1.0e-30, static_cast<double>(dt_dx));
                                const double f_rho  = static_cast<double>(flx.rho);
                                const double f1_ho  = static_cast<double>(flx.arho1);
                                const double f2_ho  = static_cast<double>(flx.arho2);
                                const double f0_ho  = f_rho - f1_ho - f2_ho;

                                const double f1_upw = (f_rho >= 0.0) ? (f_rho * (m1L / rL_n)) : (f_rho * (m1R / rR_n));
                                const double f2_upw = (f_rho >= 0.0) ? (f_rho * (m2L / rL_n)) : (f_rho * (m2R / rR_n));
                                const double f0_upw = f_rho - f1_upw - f2_upw;

                                const double rate_L = std::max(0.16, std::max(0.0,  dtdx_d * f_rho / rL_n)) / dtdx_d;
                                const double rate_R = std::max(0.16, std::max(0.0, -dtdx_d * f_rho / rR_n)) / dtdx_d;

                                double theta_sp = 1.0;
                                auto bound_sp = [&](double f_ho, double f_upw, double mL, double mR) {
                                    const double f_max =  rate_L * mL;
                                    const double f_min = -rate_R * mR;
                                    if (f_ho > f_max && f_ho > f_upw) {
                                        theta_sp = std::min(theta_sp, std::max(0.0, (f_max - f_upw) / (f_ho - f_upw)));
                                    }
                                    if (f_ho < f_min && f_ho < f_upw) {
                                        theta_sp = std::min(theta_sp, std::max(0.0, (f_min - f_upw) / (f_ho - f_upw)));
                                    }
                                };
                                bound_sp(f0_ho, f0_upw, m0L, m0R);
                                bound_sp(f1_ho, f1_upw, m1L, m1R);
                                bound_sp(f2_ho, f2_upw, m2L, m2R);

                                if (theta_sp < 1.0) {
                                    flx.arho1 = static_cast<RealType>(f1_upw + theta_sp * (f1_ho - f1_upw));
                                    flx.arho2 = static_cast<RealType>(f2_upw + theta_sp * (f2_ho - f2_upw));
                                }
                            }
                            return flx;
                        };

                        // X-Fluxes
                        auto fxL = compute_face_flux(0, gx - 1, gy, gz, gx, gy, gz, gx - 2, gy, gz, gx + 1, gy, gz);
                        auto fxR = compute_face_flux(0, gx, gy, gz, gx + 1, gy, gz, gx - 1, gy, gz, gx + 2, gy, gz);

                        // Y-Fluxes
                        auto fyB = compute_face_flux(1, gx, gy - 1, gz, gx, gy, gz, gx, gy - 2, gz, gx, gy + 1, gz);
                        auto fyT = compute_face_flux(1, gx, gy, gz, gx, gy + 1, gz, gx, gy - 1, gz, gx, gy + 2, gz);

                        // Z-Fluxes
                        auto fzD = compute_face_flux(2, gx, gy, gz - 1, gx, gy, gz, gx, gy, gz - 2, gx, gy, gz + 1);
                        auto fzU = compute_face_flux(2, gx, gy, gz, gx, gy, gz + 1, gx, gy, gz - 1, gx, gy, gz + 2);

                        u.rho[idx] -= dt_dx * (fxR.rho - fxL.rho + fyT.rho - fyB.rho + fzU.rho - fzD.rho);
                        u.rhoux[idx] -= dt_dx * (fxR.rhoux - fxL.rhoux + fyT.rhoux - fyB.rhoux + fzU.rhoux - fzD.rhoux);
                        u.rhouy[idx] -= dt_dx * (fxR.rhouy - fxL.rhouy + fyT.rhouy - fyB.rhouy + fzU.rhouy - fzD.rhouy);
                        u.rhouz[idx] -= dt_dx * (fxR.rhouz - fxL.rhouz + fyT.rhouz - fyB.rhouz + fzU.rhouz - fzD.rhouz);
                        u.E[idx] -= dt_dx * (fxR.E - fxL.E + fyT.E - fyB.E + fzU.E - fzD.E);

                        if constexpr (IsMultiMaterial) {
                            u.alpha1[idx] -= dt_dx * (fxR.alpha1 - fxL.alpha1 + fyT.alpha1 - fyB.alpha1 + fzU.alpha1 - fzD.alpha1);
                            u.alpha2[idx] -= dt_dx * (fxR.alpha2 - fxL.alpha2 + fyT.alpha2 - fyB.alpha2 + fzU.alpha2 - fzD.alpha2);
                            
                            RealType div_u = fxR.v_face - fxL.v_face + fyT.v_face - fyB.v_face + fzU.v_face - fzD.v_face;
                            u.alpha1[idx] += dt_dx * sC.alpha1 * div_u;
                            u.alpha2[idx] += dt_dx * sC.alpha2 * div_u;

                            u.arho1[idx] -= dt_dx * (fxR.arho1 - fxL.arho1 + fyT.arho1 - fyB.arho1 + fzU.arho1 - fzD.arho1);
                            u.arho2[idx] -= dt_dx * (fxR.arho2 - fxL.arho2 + fyT.arho2 - fyB.arho2 + fzU.arho2 - fzD.arho2);
                        }

                        // Atomic-free fine boundary face capture for Berger-Colella FluxRegister3D
                        if (has_fine_cap) {
                            constexpr int NC = Blast::FluxRegister3D<IsMultiMaterial>::NUM_COMP;
                            double flx_buf[NC];
                            if (gx == G) {
                                pack_flux_comp(fxL, flx_buf);
                                child_flux_reg->writeFineSubfaceSlot(0, gy - G, gz - G, flx_buf);
                            }
                            if (gx == nx - G - 1) {
                                pack_flux_comp(fxR, flx_buf);
                                child_flux_reg->writeFineSubfaceSlot(1, gy - G, gz - G, flx_buf);
                            }
                            if (gy == G) {
                                pack_flux_comp(fyB, flx_buf);
                                child_flux_reg->writeFineSubfaceSlot(2, gx - G, gz - G, flx_buf);
                            }
                            if (gy == ny - G - 1) {
                                pack_flux_comp(fyT, flx_buf);
                                child_flux_reg->writeFineSubfaceSlot(3, gx - G, gz - G, flx_buf);
                            }
                            if (gz == G) {
                                pack_flux_comp(fzD, flx_buf);
                                child_flux_reg->writeFineSubfaceSlot(4, gx - G, gy - G, flx_buf);
                            }
                            if (gz == nz - G - 1) {
                                pack_flux_comp(fzU, flx_buf);
                                child_flux_reg->writeFineSubfaceSlot(5, gx - G, gy - G, flx_buf);
                            }
                        }

                        // Atomic-free coarse exterior collar face capture for direct child FluxRegister3D instances
                        for (int ce = cap_begin; ce < cap_end; ++ce) {
                            const auto& entry = coarse_capture_entries[static_cast<size_t>(ce)];
                            if (entry.gx == gx && entry.gy == gy && entry.gz == gz) {
                                constexpr int NC = Blast::FluxRegister3D<IsMultiMaterial>::NUM_COMP;
                                double flx_buf[NC];
                                switch (entry.flux_side) {
                                    case 0: pack_flux_comp(fxL, flx_buf); break;
                                    case 1: pack_flux_comp(fxR, flx_buf); break;
                                    case 2: pack_flux_comp(fyB, flx_buf); break;
                                    case 3: pack_flux_comp(fyT, flx_buf); break;
                                    case 4: pack_flux_comp(fzD, flx_buf); break;
                                    default: pack_flux_comp(fzU, flx_buf); break;
                                }
                                entry.reg->recordCoarseFaceFlux(entry.face_idx, entry.cu, entry.cv, flx_buf, dA_dt_coarse);
                            }
                        }
                    } else if (has_fine_cap) {
                        // Solid fine boundary cell facing a fluid exterior halo cell: record physical wall pressure flux
                        auto write_solid_subface = [&](int face_idx, int fu, int fv, int dir, int hx, int hy, int hz, RealType n_out) {
                            if (is_solid_cell(hx, hy, hz)) return;
                            auto s_fluid = sampleStateInternal(hx, hy, hz);
                            RealType vn_fluid = (dir == 0) ? s_fluid.ux : ((dir == 1) ? s_fluid.uy : s_fluid.uz);
                            RealType v_rel = n_out * vn_fluid;
                            RealType p_base = s_fluid.p;
                            RealType g_z_val = (RealType)(this->stratified_params.enabled ? this->stratified_params.gravity_z : this->gravity_z);
                            RealType g_dir = (dir == 0) ? (RealType)this->gravity_x : ((dir == 1) ? (RealType)this->gravity_y : g_z_val);
                            if (g_dir != (RealType)0.0) {
                                if (this->stratified_params.enabled && dir == 2) {
                                    double a_f = 0.0;
                                    if constexpr (IsMultiMaterial) {
                                        a_f = (double)(s_fluid.alpha1 + s_fluid.alpha2);
                                    }
                                    const double z_dom_lo_s = this->patch_touches_domain_bc[4]
                                        ? (this->zmin + (static_cast<double>(G) + 0.5) * this->cellSize) : -1.0e30;
                                    const double z_dom_hi_s = this->patch_touches_domain_bc[5]
                                        ? (this->zmin + (static_cast<double>(this->nz - G) - 0.5) * this->cellSize) : 1.0e30;
                                    const double z_f = zmin + ((double)hz + 0.5) * cellSize;
                                    const double z_w = z_f + 0.5 * (double)n_out * cellSize;
                                    const int zId_f = DetailTait64::classifyStratifiedZoneExact(
                                        this->stratified_params, z_f, z_dom_lo_s, z_dom_hi_s, a_f, (double)s_fluid.rho);
                                    if (zId_f >= 0 && zId_f <= 2) {
                                        double p0_f = 0.0, r0_f = 0.0, p0_w = 0.0, r0_w = 0.0;
                                        DetailTait64::evalStratifiedZoneRefExact(this->stratified_params, this->gravity_z, z_f, zId_f, p0_f, r0_f);
                                        DetailTait64::evalStratifiedZoneRefExact(this->stratified_params, this->gravity_z, z_w, zId_f, p0_w, r0_w);
                                        p_base += (RealType)(p0_w - p0_f);
                                    } else {
                                        p_base += (RealType)0.5 * n_out * s_fluid.rho * g_dir * (RealType)this->cellSize;
                                    }
                                } else {
                                    p_base += (RealType)0.5 * n_out * s_fluid.rho * g_dir * (RealType)this->cellSize;
                                }
                            }
                            RealType p_wall = p_base;
                            if (v_rel > (RealType)0.0) {
                                RealType rho_f = std::max((RealType)1e-6, s_fluid.rho);
                                RealType p_f = std::max((RealType)1.0e-7, p_base);
                                RealType c_f = std::sqrt(gamma_r * p_f / rho_f);
                                if constexpr (IsMultiMaterial) {
                                    if (this->is_water_tait_val) {
                                        c_f = MultiMat::getMixtureSoundSpeedTait<RealType>(
                                            p_base, rho_f, s_fluid.alpha1, s_fluid.alpha2, s_fluid.arho1, s_fluid.arho2,
                                            this->tait_water_params, currentMaterials.products, currentMaterials.unreacted);
                                    } else {
                                        c_f = MultiMat::getMixtureSoundSpeed<RealType>(
                                            p_base, rho_f, s_fluid.alpha1, s_fluid.alpha2, s_fluid.arho1, s_fluid.arho2,
                                            gamma_r, currentMaterials.products, currentMaterials.unreacted);
                                    }
                                    c_f = std::max((RealType)1.0, c_f);
                                } else if (this->is_water_tait_val) {
                                    CellState3D<IsMultiMaterial> s_tmp{};
                                    s_tmp.rho = rho_f;
                                    c_f = (RealType)getSoundSpeed3D<IsMultiMaterial>(
                                        (double)p_base, (double)rho_f, s_tmp, (double)gamma,
                                        currentMaterials.products, currentMaterials.unreacted, true, &this->tait_water_params);
                                }
                                RealType b_sh = (RealType)0.25 * (gamma_r + (RealType)1.0) * v_rel;
                                RealType w_s = b_sh + std::sqrt(b_sh * b_sh + c_f * c_f);
                                p_wall = p_base + rho_f * w_s * v_rel;
                            }
                            Flux3DT<RealType, IsMultiMaterial> flx{};
                            flx.rhoux = (dir == 0) ? p_wall : (RealType)0.0;
                            flx.rhouy = (dir == 1) ? p_wall : (RealType)0.0;
                            flx.rhouz = (dir == 2) ? p_wall : (RealType)0.0;
                            constexpr int NC = Blast::FluxRegister3D<IsMultiMaterial>::NUM_COMP;
                            double flx_buf[NC];
                            pack_flux_comp(flx, flx_buf);
                            child_flux_reg->writeFineSubfaceSlot(face_idx, fu, fv, flx_buf);
                        };
                        if (gx == G)          write_solid_subface(0, gy - G, gz - G, 0, gx - 1, gy, gz, (RealType)1.0);
                        if (gx == nx - G - 1) write_solid_subface(1, gy - G, gz - G, 0, gx + 1, gy, gz, (RealType)(-1.0));
                        if (gy == G)          write_solid_subface(2, gx - G, gz - G, 1, gx, gy - 1, gz, (RealType)1.0);
                        if (gy == ny - G - 1) write_solid_subface(3, gx - G, gz - G, 1, gx, gy + 1, gz, (RealType)(-1.0));
                        if (gz == G)          write_solid_subface(4, gx - G, gy - G, 2, gx, gy, gz - 1, (RealType)1.0);
                        if (gz == nz - G - 1) write_solid_subface(5, gx - G, gy - G, 2, gx, gy, gz + 1, (RealType)(-1.0));
                    }
                }
            }
        }
    }
}

template <typename RealType, bool IsMultiMaterial>
void CFDSolver3DImpl<RealType, IsMultiMaterial>::applyProgrammedBurn(double dt) {
    if constexpr (IsMultiMaterial) {
        int n_active = (int)active_tile_indices.size();
        const int G = patch_ghost_margin;
        #pragma omp parallel for schedule(guided)
        for (int a = 0; a < n_active; ++a) {
            int t_idx = active_tile_indices[a];
            int tx = t_idx % n_tiles_x;
            int ty = (t_idx / n_tiles_x) % n_tiles_y;
            int tz = t_idx / (n_tiles_x * n_tiles_y);
            auto& u = U_pool[t_idx];
            for (int k = 0; k < TILE_SIZE_3D; ++k) {
                int gz = tz * TILE_SIZE_3D + k;
                if (G > 0 && (gz < G || gz >= nz - G)) continue;
                RealType z_c = (RealType)zmin + ((RealType)gz + (RealType)0.5) * (RealType)cellSize;
                for (int j = 0; j < TILE_SIZE_3D; ++j) {
                    int gy = ty * TILE_SIZE_3D + j;
                    if (G > 0 && (gy < G || gy >= ny - G)) continue;
                    RealType y_c = (RealType)ymin + ((RealType)gy + (RealType)0.5) * (RealType)cellSize;
                    for (int i = 0; i < TILE_SIZE_3D; ++i) {
                        int gx = tx * TILE_SIZE_3D + i;
                        if (G > 0 && (gx < G || gx >= nx - G)) continue;
                        int c_idx = i + j * TILE_SIZE_3D + k * TILE_SIZE_3D * TILE_SIZE_3D;
                        if (!covered_cells_mask.empty() && covered_cells_mask[static_cast<size_t>(t_idx) * TILE_CELLS_3D + c_idx]) continue;
                        RealType x_c = (RealType)xmin + ((RealType)gx + (RealType)0.5) * (RealType)cellSize;

                        RealType tmp_alpha1 = u.alpha1[c_idx];
                        RealType tmp_alpha2 = u.alpha2[c_idx];
                        RealType tmp_arho1 = u.arho1[c_idx];
                        RealType tmp_arho2 = u.arho2[c_idx];
                        RealType dF = MultiMat::computeProgrammedBurn(
                            (RealType)currentTime, (RealType)dt, x_c, y_c, z_c,
                            (RealType)currentMaterials.det_vel, (RealType)detStartTime, (RealType)detX, (RealType)detY, (RealType)detZ,
                            (RealType)cellSize, (RealType)currentMaterials.products.rho0,
                            tmp_alpha1, tmp_alpha2, tmp_arho1, tmp_arho2
                        );
                        u.alpha1[c_idx] = tmp_alpha1;
                        u.alpha2[c_idx] = tmp_alpha2;
                        u.arho1[c_idx] = tmp_arho1;
                        u.arho2[c_idx] = tmp_arho2;
                        if (currentMaterials.detonation_energy > 0.0 && dF > (RealType)0.0) {
                            RealType rho_expl = u.arho1[c_idx] + u.arho2[c_idx];
                            u.E[c_idx] += dF * rho_expl * (RealType)currentMaterials.detonation_energy;
                        }
                        if (currentMaterials.afterburn.enabled) {
                            RealType arho0 = (RealType)0.0;
                            if (this->stratified_params.enabled) {
                                if (z_c > (RealType)this->stratified_params.water_surface_z && u.rho[c_idx] < (RealType)300.0) {
                                    arho0 = fmax((RealType)0.0, u.rho[c_idx] - u.arho1[c_idx] - u.arho2[c_idx]);
                                }
                            } else if (!this->is_water_tait_val) {
                                arho0 = fmax((RealType)0.0, u.rho[c_idx] - u.arho1[c_idx] - u.arho2[c_idx]);
                            }
                            RealType ke = (RealType)0.5 * (u.rhoux[c_idx] * u.rhoux[c_idx] + u.rhouy[c_idx] * u.rhouy[c_idx] + u.rhouz[c_idx] * u.rhouz[c_idx]) / u.rho[c_idx];
                            RealType R_ch = (RealType)charge_radius;
                            RealType tmp_alpha1_ab = u.alpha1[c_idx];
                            RealType tmp_arho1_ab = u.arho1[c_idx];

                            RealType vort_mag = (RealType)0.0;
                            if (i > 0 && i < TILE_SIZE_3D - 1 && j > 0 && j < TILE_SIZE_3D - 1 && k > 0 && k < TILE_SIZE_3D - 1) {
                                int c_px = c_idx + 1;
                                int c_mx = c_idx - 1;
                                int c_py = c_idx + TILE_SIZE_3D;
                                int c_my = c_idx - TILE_SIZE_3D;
                                int c_pz = c_idx + TILE_SIZE_3D * TILE_SIZE_3D;
                                int c_mz = c_idx - TILE_SIZE_3D * TILE_SIZE_3D;

                                RealType inv_rho_py = (RealType)1.0 / u.rho[c_py];
                                RealType inv_rho_my = (RealType)1.0 / u.rho[c_my];
                                RealType inv_rho_pz = (RealType)1.0 / u.rho[c_pz];
                                RealType inv_rho_mz = (RealType)1.0 / u.rho[c_mz];
                                RealType inv_rho_px = (RealType)1.0 / u.rho[c_px];
                                RealType inv_rho_mx = (RealType)1.0 / u.rho[c_mx];

                                RealType ux_py = u.rhoux[c_py] * inv_rho_py;
                                RealType ux_my = u.rhoux[c_my] * inv_rho_my;
                                RealType ux_pz = u.rhoux[c_pz] * inv_rho_pz;
                                RealType ux_mz = u.rhoux[c_mz] * inv_rho_mz;

                                RealType uy_px = u.rhouy[c_px] * inv_rho_px;
                                RealType uy_mx = u.rhouy[c_mx] * inv_rho_mx;
                                RealType uy_pz = u.rhouy[c_pz] * inv_rho_pz;
                                RealType uy_mz = u.rhouy[c_mz] * inv_rho_mz;

                                RealType uz_px = u.rhouz[c_px] * inv_rho_px;
                                RealType uz_mx = u.rhouz[c_mx] * inv_rho_mx;
                                RealType uz_py = u.rhouz[c_py] * inv_rho_py;
                                RealType uz_my = u.rhouz[c_my] * inv_rho_my;

                                RealType inv_2dx = (RealType)0.5 / (RealType)cellSize;
                                RealType wx = (uz_py - uz_my - (uy_pz - uy_mz)) * inv_2dx;
                                RealType wy = (ux_pz - ux_mz - (uz_px - uz_mx)) * inv_2dx;
                                RealType wz = (uy_px - uy_mx - (ux_py - ux_my)) * inv_2dx;
                                using std::sqrt;
                                vort_mag = sqrt(wx * wx + wy * wy + wz * wz);
                            }

                            MultiMat::computeAfterburn(
                                (RealType)dt, (RealType)currentTime, R_ch, (RealType)currentMaterials.det_vel,
                                currentMaterials.afterburn,
                                u.rho[c_idx], tmp_alpha1_ab, tmp_arho1_ab, arho0, u.E[c_idx], ke,
                                vort_mag
                            );
                            u.alpha1[c_idx] = tmp_alpha1_ab;
                            u.arho1[c_idx] = tmp_arho1_ab;
                        }
                    }
                }
            }
        }
    }
}

template <typename RealType, bool IsMultiMaterial>
void CFDSolver3DImpl<RealType, IsMultiMaterial>::updatePrimitiveFromConservative() {
    RealType gamma_r = (RealType)gamma;
    int n_active = (int)active_tile_indices.size();

    // Pre-compute stratified hydrostatic recovery constants for bad-cell fallback.
    // CRITICAL: bad cells in soil/water zones MUST recover to their correct hydrostatic
    // reference state, NOT to ambient air. Resetting soil/water cells to ambient air
    // (rho~1.2, p~101325) was the root cause of the seabed/water interface instability
    // and the persistent solid blue-line colormap artifact.
    const bool   strat_en        = stratified_params.enabled;
    const double strat_seabed_z  = stratified_params.seabed_surface_z;
    const double strat_water_z   = stratified_params.water_surface_z;
    const double strat_g_mag     = std::abs(stratified_params.gravity_z);
    const double strat_p_atm_r   = stratified_params.p_atm;
    const double strat_tait_B    = stratified_params.tait_B;
    const double strat_tait_g    = stratified_params.tait_gamma;
    const double strat_tait_r0   = stratified_params.tait_rho0;
    const double strat_rho_soil  = (stratified_params.soil_density > 0.0) ? stratified_params.soil_density : 2000.0;
    const double strat_c0_soil   = (stratified_params.soil_c0 > 0.0)      ? stratified_params.soil_c0      : 2500.0;
    const double strat_gam_soil  = (stratified_params.soil_gamma > 0.0)   ? stratified_params.soil_gamma   : 4.0;
    const double strat_pcav_soil = (stratified_params.soil_p_cav != 0.0)  ? stratified_params.soil_p_cav  : -1.0e5;

    const int G = patch_ghost_margin;
    const double z_dom_lo = patch_touches_domain_bc[4]
        ? (zmin + (static_cast<double>(G) + 0.5) * cellSize) : -1.0e30;
    const double z_dom_hi = patch_touches_domain_bc[5]
        ? (zmin + (static_cast<double>(nz - G) - 0.5) * cellSize) : 1.0e30;
    #pragma omp parallel for schedule(guided)
    for (int a = 0; a < n_active; ++a) {
        int t = active_tile_indices[a];
        int tx_tile = t % n_tiles_x;
        int ty_tile = (t / n_tiles_x) % n_tiles_y;
        auto& s = states_pool[t];
        auto& u = U_pool[t];
        // Tile z-index for per-cell z-coordinate computation in stratified fallback.
        int tz_tile = t / (n_tiles_x * n_tiles_y);
        for (int i = 0; i < TILE_CELLS_3D; ++i) {
            if (G > 0) {
                int gx_c = tx_tile * 8 + (i & 7);
                int gy_c = ty_tile * 8 + ((i >> 3) & 7);
                int gz_c = tz_tile * 8 + (i >> 6);
                if (gx_c < G || gx_c >= nx - G || gy_c < G || gy_c >= ny - G || gz_c < G || gz_c >= nz - G) continue;
            }
            RealType u_rho = u.rho[i];
            RealType u_rhoux = u.rhoux[i];
            RealType u_rhouy = u.rhouy[i];
            RealType u_rhouz = u.rhouz[i];
            RealType u_E = u.E[i];

            bool bad = std::isnan(u_rho) || std::isinf(u_rho) || u_rho < (RealType)1e-8 ||
                       std::isnan(u_rhoux) || std::isinf(u_rhoux) ||
                       std::isnan(u_rhouy) || std::isinf(u_rhouy) ||
                       std::isnan(u_rhouz) || std::isinf(u_rhouz) ||
                       std::isnan(u_E) || std::isinf(u_E);

            if constexpr (IsMultiMaterial) {
                bad = bad || std::isnan(u.alpha1[i]) || std::isinf(u.alpha1[i]) ||
                            std::isnan(u.alpha2[i]) || std::isinf(u.alpha2[i]) ||
                            std::isnan(u.arho1[i]) || std::isinf(u.arho1[i]) ||
                            std::isnan(u.arho2[i]) || std::isinf(u.arho2[i]);
            }

            if (!bad) {
                s.rho[i] = std::max(u_rho, (RealType)1e-8);
                s.ux[i] = u_rhoux / s.rho[i];
                s.uy[i] = u_rhouy / s.rho[i];
                s.uz[i] = u_rhouz / s.rho[i];
                RealType ke = (RealType)0.5 * s.rho[i] * (s.ux[i]*s.ux[i] + s.uy[i]*s.uy[i] + s.uz[i]*s.uz[i]);
                RealType e_int = u_E - ke;

                if constexpr (IsMultiMaterial) {
                    s.alpha1[i] = std::clamp(u.alpha1[i], (RealType)0.0, (RealType)1.0);
                    s.alpha2[i] = std::clamp(u.alpha2[i], (RealType)0.0, (RealType)1.0);
                    if (s.alpha1[i] + s.alpha2[i] > (RealType)1.0) {
                        RealType sum = s.alpha1[i] + s.alpha2[i];
                        s.alpha1[i] /= sum;
                        s.alpha2[i] /= sum;
                    }
                    s.arho1[i] = std::clamp(u.arho1[i], (RealType)0.0, s.rho[i]);
                    s.arho2[i] = std::clamp(u.arho2[i], (RealType)0.0, s.rho[i]);
                    if (s.arho1[i] + s.arho2[i] > s.rho[i]) {
                        RealType sum = s.arho1[i] + s.arho2[i];
                        s.arho1[i] = (s.arho1[i] / sum) * s.rho[i];
                        s.arho2[i] = (s.arho2[i] / sum) * s.rho[i];
                    }
                    int k = i / (TILE_SIZE_3D * TILE_SIZE_3D);
                    int gz = tz_tile * TILE_SIZE_3D + k;
                    const double z_c = zmin + (static_cast<double>(gz) + 0.5) * cellSize;
                    const double z_cls = std::clamp(z_c, z_dom_lo, std::max(z_dom_lo, z_dom_hi));
                    bool is_water = false;
                    bool is_soil = false;
                    RealType a_he = s.alpha1[i] + s.alpha2[i];
                    if (a_he < (RealType)0.5) {
                        if (strat_en) {
                            if (s.rho[i] > (RealType)1600.0 || (z_cls < strat_seabed_z && s.rho[i] > (RealType)500.0)) {
                                is_soil = true;
                            } else if (z_cls <= strat_water_z) {
                                if (!(a_he > (RealType)0.02 && s.rho[i] < (RealType)100.0)) {
                                    is_water = true;
                                }
                            } else if (s.rho[i] >= (RealType)300.0) {
                                is_water = true;
                            }
                        } else if (this->is_water_tait_val) {
                            if (!(a_he > (RealType)0.02 && s.rho[i] < (RealType)100.0)) {
                                is_water = true;
                            }
                        }
                    }
                    RealType p_val;
                    if (is_water) {
                        if ((double)a_he < 1.0e-8 && this->tait_water_params.variant == Blast::TaitVariant::Isentropic) {
                            p_val = (RealType)DetailTait64::pressureIsentropicExact(
                                (double)s.rho[i], this->tait_water_params.B, this->tait_water_params.gamma,
                                this->tait_water_params.rho0, this->tait_water_params.p_cav, this->tait_water_params.p0);
                        } else {
                            p_val = MultiMat::getMixturePressureTait<RealType>(e_int, s.rho[i], s.alpha1[i], s.alpha2[i], s.arho1[i], s.arho2[i], this->tait_water_params, currentMaterials.products, currentMaterials.unreacted);
                        }
                    } else if (is_soil) {
                        RealType B_soil = (RealType)((strat_rho_soil * strat_c0_soil * strat_c0_soil) / strat_gam_soil);
                        p_val = (RealType)DetailTait64::pressureIsentropicExact((double)s.rho[i], (double)B_soil, strat_gam_soil, strat_rho_soil, strat_pcav_soil, strat_p_atm_r);
                    } else {
                        p_val = MultiMat::getMixturePressure(e_int, s.rho[i], s.alpha1[i], s.alpha2[i], s.arho1[i], s.arho2[i], gamma_r, currentMaterials.products, currentMaterials.unreacted);
                    }
                    const RealType p_floor_chk = is_water
                        ? (RealType)this->tait_water_params.p_cav
                        : (is_soil ? (RealType)strat_pcav_soil : (RealType)1e-8);
                    if (std::isnan(p_val) || std::isinf(p_val) || p_val < p_floor_chk) {
                        bad = true;
                    } else {
                        s.p[i] = p_val;
                        u.alpha1[i] = s.alpha1[i];
                        u.alpha2[i] = s.alpha2[i];
                        u.arho1[i] = s.arho1[i];
                        u.arho2[i] = s.arho2[i];
                    }
                } else {
                    if (strat_en) [[unlikely]] {
                        auto recover_strat_single = [&]() __attribute__((noinline)) {
                            int k = i / (TILE_SIZE_3D * TILE_SIZE_3D);
                            int gz = tz_tile * TILE_SIZE_3D + k;
                            const double z_c = zmin + (static_cast<double>(gz) + 0.5) * cellSize;
                            const double z_cls = std::clamp(z_c, z_dom_lo, std::max(z_dom_lo, z_dom_hi));
                            RealType p_val;
                            RealType p_floor_chk = (RealType)1e-8;
                            if (s.rho[i] > (RealType)1600.0 || (z_cls < strat_seabed_z && s.rho[i] > (RealType)500.0)) {
                                double B_soil = (strat_rho_soil * strat_c0_soil * strat_c0_soil) / strat_gam_soil;
                                p_val = (RealType)DetailTait64::pressureIsentropicExact((double)s.rho[i], B_soil, strat_gam_soil, strat_rho_soil, strat_pcav_soil, strat_p_atm_r);
                                p_floor_chk = (RealType)strat_pcav_soil;
                            } else if (z_cls <= strat_water_z || s.rho[i] >= (RealType)300.0) {
                                if (this->tait_water_params.variant == Blast::TaitVariant::Isentropic) {
                                    p_val = (RealType)DetailTait64::pressureIsentropicExact(
                                        (double)s.rho[i], this->tait_water_params.B, this->tait_water_params.gamma,
                                        this->tait_water_params.rho0, this->tait_water_params.p_cav, this->tait_water_params.p0);
                                } else {
                                    CellState3D<IsMultiMaterial> s_tmp{};
                                    s_tmp.rho = s.rho[i];
                                    p_val = (RealType)getPressure3D<IsMultiMaterial>((double)e_int, (double)s.rho[i], s_tmp, (double)gamma, currentMaterials.products, currentMaterials.unreacted, true, &this->tait_water_params);
                                }
                                p_floor_chk = (RealType)this->tait_water_params.p_cav;
                            } else {
                                p_val = e_int * (gamma_r - (RealType)1.0);
                            }
                            if (std::isnan(p_val) || std::isinf(p_val) || p_val < p_floor_chk) {
                                bad = true;
                            } else {
                                s.p[i] = p_val;
                            }
                        };
                        recover_strat_single();
                    } else {
                        RealType p_val;
                        if (this->is_water_tait_val) {
                            CellState3D<IsMultiMaterial> s_tmp{};
                            s_tmp.rho = s.rho[i];
                            p_val = (RealType)getPressure3D<IsMultiMaterial>((double)e_int, (double)s.rho[i], s_tmp, (double)gamma, currentMaterials.products, currentMaterials.unreacted, true, &this->tait_water_params);
                        } else {
                            p_val = e_int * (gamma_r - (RealType)1.0);
                        }
                        if (std::isnan(p_val) || std::isinf(p_val) || (!this->is_water_tait_val && p_val < (RealType)1e-8)) {
                            bad = true;
                        } else {
                            s.p[i] = p_val;
                        }
                    }
                }
            }

            if (bad) {
                // Recover to the correct hydrostatic reference state for this cell's zone.
                // For soil/water cells, this is their Tait EOS hydrostatic state — NOT air.
                double rec_rho = ambient_rho;
                double rec_p   = ambient_p;
                if (strat_en) {
                    int k_local = i / (TILE_SIZE_3D * TILE_SIZE_3D);
                    int gz_cell = tz_tile * TILE_SIZE_3D + k_local;
                    double z_c  = zmin + (gz_cell + 0.5) * cellSize;
                    if (z_c < strat_seabed_z) {
                        double p_bed = 0.0, rho_bed_unused = 0.0;
                        DetailTait64::hydrostaticStateExact(
                            strat_seabed_z, strat_water_z, strat_g_mag, strat_p_atm_r,
                            p_bed, rho_bed_unused, strat_tait_B, strat_tait_g, strat_tait_r0);
                        double B_soil = (strat_rho_soil * strat_c0_soil * strat_c0_soil) / strat_gam_soil;
                        DetailTait64::soilHydrostaticStateExact(
                            z_c, strat_seabed_z, p_bed, strat_g_mag, strat_p_atm_r,
                            rec_p, rec_rho, B_soil, strat_gam_soil, strat_rho_soil, strat_pcav_soil);
                    } else if (z_c <= strat_water_z) {
                        double p_h = 0.0;
                        DetailTait64::hydrostaticStateExact(
                            z_c, strat_water_z, strat_g_mag, strat_p_atm_r,
                            p_h, rec_rho, strat_tait_B, strat_tait_g, strat_tait_r0);
                        rec_p = p_h;
                    } else {
                        rec_p = std::max(1.0, strat_p_atm_r - stratified_params.air_rho * strat_g_mag * (z_c - strat_water_z));
                        rec_rho = stratified_params.air_rho;
                    }
                }
                s.rho[i] = (RealType)rec_rho;
                s.ux[i]  = 0.0;
                s.uy[i]  = 0.0;
                s.uz[i]  = 0.0;
                s.p[i]   = (RealType)rec_p;
                CellState3D<IsMultiMaterial> temp_s;
                if constexpr (IsMultiMaterial) {
                    temp_s.alpha1 = 0.0; temp_s.alpha2 = 0.0;
                    temp_s.arho1 = 0.0; temp_s.arho2 = 0.0;
                    s.alpha1[i] = 0.0; s.alpha2[i] = 0.0;
                    s.arho1[i] = 0.0; s.arho2[i] = 0.0;
                }
                u.rho[i]   = (RealType)rec_rho;
                u.rhoux[i] = 0.0;
                u.rhouy[i] = 0.0;
                u.rhouz[i] = 0.0;
                u.E[i]     = (RealType)getEnergy3D<IsMultiMaterial>(
                    rec_p, rec_rho, temp_s, gamma, currentMaterials.products,
                    currentMaterials.unreacted, this->is_water_tait_val, &this->tait_water_params);
                if constexpr (IsMultiMaterial) {
                    u.alpha1[i] = 0.0; u.alpha2[i] = 0.0;
                    u.arho1[i] = 0.0; u.arho2[i] = 0.0;
                }
                s.floor_status[i] = (s.floor_status[i] & 2) | 1;
            } else {
                s.floor_status[i] = (s.floor_status[i] & 2);
            }

            if (!geom_pool.empty() && geom_pool[t].cells[i].is_boundary) {
                s.rho[i] = (RealType)ambient_rho;
                if (!solid_vel_tiles.empty()) {
                    s.ux[i] = (RealType)solid_vel_tiles[t].vx[i];
                    s.uy[i] = (RealType)solid_vel_tiles[t].vy[i];
                    s.uz[i] = (RealType)solid_vel_tiles[t].vz[i];
                } else {
                    s.ux[i] = 0.0;
                    s.uy[i] = 0.0;
                    s.uz[i] = 0.0;
                }
                s.p[i] = (RealType)ambient_p;
                CellState3D<IsMultiMaterial> temp_s;
                if constexpr (IsMultiMaterial) {
                    temp_s.alpha1 = 0.0; temp_s.alpha2 = 0.0;
                    temp_s.arho1 = 0.0; temp_s.arho2 = 0.0;
                    s.alpha1[i] = 0.0; s.alpha2[i] = 0.0;
                    s.arho1[i] = 0.0; s.arho2[i] = 0.0;
                }
                u.rho[i] = (RealType)ambient_rho;
                u.rhoux[i] = 0.0;
                u.rhouy[i] = 0.0;
                u.rhouz[i] = 0.0;
                u.E[i] = (RealType)getEnergy3D<IsMultiMaterial>(ambient_p, ambient_rho, temp_s, gamma, currentMaterials.products, currentMaterials.unreacted);
                if constexpr (IsMultiMaterial) {
                    u.alpha1[i] = 0.0; u.alpha2[i] = 0.0;
                    u.arho1[i] = 0.0; u.arho2[i] = 0.0;
                }
            }
        }
    }
}

template <typename RealType, bool IsMultiMaterial>
struct PhysicalFlux3D {
    RealType rho, rhoux, rhouy, rhouz, E;
    RealType alpha1, alpha2, arho1, arho2;
    RealType v_face;
};

template <typename RealType, bool IsMultiMaterial>
PhysicalFlux3D<RealType, IsMultiMaterial> getPhysicalFlux(
    const typename CFDSolver3DImpl<RealType, IsMultiMaterial>::template CellState3DT<RealType, IsMultiMaterial>& s, int dir, RealType gamma_val, 
    const MultiMat::JWLParams& products, const MultiMat::JWLParams& unreacted,
    bool is_water = false, const Blast::TaitEOSParams* tait = nullptr,
    const Blast::Stratified3DParams* strat = nullptr,
    double z_eval = 0.0, double z_dom_lo = 0.0, double z_dom_hi = 0.0) {
    PhysicalFlux3D<RealType, IsMultiMaterial> f;
    RealType total_E = evalTotalEnergyConsistent3D<RealType, IsMultiMaterial>(
        s, gamma_val, products, unreacted, is_water, tait, strat, z_eval, z_dom_lo, z_dom_hi);

    if (dir == 0) { // X
        f.rho = s.rho * s.ux;
        f.rhoux = s.rho * s.ux * s.ux + s.p;
        f.rhouy = s.rho * s.ux * s.uy;
        f.rhouz = s.rho * s.ux * s.uz;
        f.E = s.ux * (total_E + s.p);
        f.v_face = s.ux;
        if constexpr (IsMultiMaterial) {
            f.alpha1 = s.alpha1 * s.ux;
            f.alpha2 = s.alpha2 * s.ux;
            f.arho1 = s.arho1 * s.ux;
            f.arho2 = s.arho2 * s.ux;
        } else {
            f.alpha1 = 0; f.alpha2 = 0; f.arho1 = 0; f.arho2 = 0;
        }
    } else if (dir == 1) { // Y
        f.rho = s.rho * s.uy;
        f.rhoux = s.rho * s.uy * s.ux;
        f.rhouy = s.rho * s.uy * s.uy + s.p;
        f.rhouz = s.rho * s.uy * s.uz;
        f.E = s.uy * (total_E + s.p);
        f.v_face = s.uy;
        if constexpr (IsMultiMaterial) {
            f.alpha1 = s.alpha1 * s.uy;
            f.alpha2 = s.alpha2 * s.uy;
            f.arho1 = s.arho1 * s.uy;
            f.arho2 = s.arho2 * s.uy;
        } else {
            f.alpha1 = 0; f.alpha2 = 0; f.arho1 = 0; f.arho2 = 0;
        }
    } else { // Z
        f.rho = s.rho * s.uz;
        f.rhoux = s.rho * s.uz * s.ux;
        f.rhouy = s.rho * s.uz * s.uy;
        f.rhouz = s.rho * s.uz * s.uz + s.p;
        f.E = s.uz * (total_E + s.p);
        f.v_face = s.uz;
        if constexpr (IsMultiMaterial) {
            f.alpha1 = s.alpha1 * s.uz;
            f.alpha2 = s.alpha2 * s.uz;
            f.arho1 = s.arho1 * s.uz;
            f.arho2 = s.arho2 * s.uz;
        } else {
            f.alpha1 = 0; f.alpha2 = 0; f.arho1 = 0; f.arho2 = 0;
        }
    }
    return f;
}

template <typename RealType, bool IsMultiMaterial>
void computeTimeDerivative(
    const typename CFDSolver3DImpl<RealType, IsMultiMaterial>::template CellState3DT<RealType, IsMultiMaterial>& sC,
    const typename CFDSolver3DImpl<RealType, IsMultiMaterial>::template CellState3DT<RealType, IsMultiMaterial>& d_x,
    const typename CFDSolver3DImpl<RealType, IsMultiMaterial>::template CellState3DT<RealType, IsMultiMaterial>& d_y,
    const typename CFDSolver3DImpl<RealType, IsMultiMaterial>::template CellState3DT<RealType, IsMultiMaterial>& d_z,
    RealType gamma_r,
    typename CFDSolver3DImpl<RealType, IsMultiMaterial>::template CellState3DT<RealType, IsMultiMaterial>& dW_dt,
    RealType gx = 0, RealType gy = 0, RealType gz = 0) {
    
    dW_dt.rho = -(sC.ux * d_x.rho + sC.rho * d_x.ux +
                  sC.uy * d_y.rho + sC.rho * d_y.uy +
                  sC.uz * d_z.rho + sC.rho * d_z.uz);
                  
    dW_dt.ux = -(sC.ux * d_x.ux + sC.uy * d_y.ux + sC.uz * d_z.ux + (RealType)1.0 / sC.rho * d_x.p) + gx;
    dW_dt.uy = -(sC.ux * d_x.uy + sC.uy * d_y.uy + sC.uz * d_z.uy + (RealType)1.0 / sC.rho * d_y.p) + gy;
    dW_dt.uz = -(sC.ux * d_x.uz + sC.uy * d_y.uz + sC.uz * d_z.uz + (RealType)1.0 / sC.rho * d_z.p) + gz;
    
    dW_dt.p = -(sC.ux * d_x.p + sC.uy * d_y.p + sC.uz * d_z.p + gamma_r * sC.p * (d_x.ux + d_y.uy + d_z.uz));
    
    if constexpr (IsMultiMaterial) {
        dW_dt.alpha1 = -(sC.ux * d_x.alpha1 + sC.uy * d_y.alpha1 + sC.uz * d_z.alpha1);
        dW_dt.alpha2 = -(sC.ux * d_x.alpha2 + sC.uy * d_y.alpha2 + sC.uz * d_z.alpha2);
        
        dW_dt.arho1 = -(sC.ux * d_x.arho1 + sC.arho1 * d_x.ux +
                        sC.uy * d_y.arho1 + sC.arho1 * d_y.uy +
                        sC.uz * d_z.arho1 + sC.arho1 * d_z.uz);
        dW_dt.arho2 = -(sC.ux * d_x.arho2 + sC.arho2 * d_x.ux +
                        sC.uy * d_y.arho2 + sC.arho2 * d_y.uy +
                        sC.uz * d_z.arho2 + sC.arho2 * d_z.uz);
    } else {
        dW_dt.alpha1 = 0; dW_dt.alpha2 = 0; dW_dt.arho1 = 0; dW_dt.arho2 = 0;
    }
}

template <typename RealType, bool IsMultiMaterial>
void CFDSolver3DImpl<RealType, IsMultiMaterial>::step(double dt) {
    const double z_dom_lo = patch_touches_domain_bc[4]
        ? (zmin + (static_cast<double>(patch_ghost_margin) + 0.5) * cellSize) : -1.0e30;
    const double z_dom_hi = patch_touches_domain_bc[5]
        ? (zmin + (static_cast<double>(nz - patch_ghost_margin) - 0.5) * cellSize) : 1.0e30;

    auto copy_primitive_to_U = [&]() {
        int n_active = (int)active_tile_indices.size();
        if constexpr (!IsMultiMaterial) {
            if (this->stratified_params.enabled) {
                #pragma omp parallel for schedule(guided)
                for (int a = 0; a < n_active; ++a) {
                    int t = active_tile_indices[a];
                    int tz_c = t / (n_tiles_x * n_tiles_y);
                    auto& s = states_pool[t];
                    auto& u = U_pool[t];
                    for (int i = 0; i < TILE_CELLS_3D; ++i) {
                        u.rho[i] = s.rho[i];
                        u.rhoux[i] = s.rho[i] * s.ux[i];
                        u.rhouy[i] = s.rho[i] * s.uy[i];
                        u.rhouz[i] = s.rho[i] * s.uz[i];
                        CellState3DT<RealType, false> s_cell{};
                        s_cell.rho = s.rho[i]; s_cell.ux = s.ux[i]; s_cell.uy = s.uy[i]; s_cell.uz = s.uz[i]; s_cell.p = s.p[i];
                        const double z_cell = zmin + (static_cast<double>(tz_c * 8 + (i >> 6)) + 0.5) * cellSize;
                        u.E[i] = evalStratifiedSingleMatEnergy3D<RealType>(
                            s_cell, (RealType)gamma, currentMaterials.products, currentMaterials.unreacted,
                            &this->tait_water_params, this->stratified_params, z_cell, z_dom_lo, z_dom_hi);
                    }
                }
                return;
            }
        }
        #pragma omp parallel for schedule(guided)
        for (int a = 0; a < n_active; ++a) {
            int t = active_tile_indices[a];
            int tz_c = t / (n_tiles_x * n_tiles_y);
            auto& s = states_pool[t];
            auto& u = U_pool[t];
            for (int i = 0; i < TILE_CELLS_3D; ++i) {
                u.rho[i] = s.rho[i];
                u.rhoux[i] = s.rho[i] * s.ux[i];
                u.rhouy[i] = s.rho[i] * s.uy[i];
                u.rhouz[i] = s.rho[i] * s.uz[i];
                if constexpr (!IsMultiMaterial) {
                    if (!this->is_water_tait_val) {
                        RealType ke = (RealType)0.5 * s.rho[i] * (s.ux[i]*s.ux[i] + s.uy[i]*s.uy[i] + s.uz[i]*s.uz[i]);
                        u.E[i] = (RealType)(s.p[i] / (gamma - (RealType)1.0) + ke);
                        continue;
                    }
                }
                CellState3DT<RealType, IsMultiMaterial> s_cell{};
                s_cell.rho = s.rho[i]; s_cell.ux = s.ux[i]; s_cell.uy = s.uy[i]; s_cell.uz = s.uz[i]; s_cell.p = s.p[i];
                if constexpr (IsMultiMaterial) {
                    s_cell.alpha1 = s.alpha1[i]; s_cell.alpha2 = s.alpha2[i];
                    s_cell.arho1 = s.arho1[i]; s_cell.arho2 = s.arho2[i];
                }
                const double z_cell = zmin + (static_cast<double>(tz_c * 8 + (i >> 6)) + 0.5) * cellSize;
                u.E[i] = evalTotalEnergyConsistent3D<RealType, IsMultiMaterial>(
                    s_cell, (RealType)gamma, currentMaterials.products, currentMaterials.unreacted,
                    this->is_water_tait_val, &this->tait_water_params, &this->stratified_params,
                    z_cell, z_dom_lo, z_dom_hi);
                if constexpr (IsMultiMaterial) {
                    u.alpha1[i] = s.alpha1[i]; u.alpha2[i] = s.alpha2[i];
                    u.arho1[i] = s.arho1[i]; u.arho2[i] = s.arho2[i];
                }
            }
        }
    };

    copy_primitive_to_U();

    if (spaceTimeScheme == SpaceTimeScheme3D::MUSCL_HANCOCK) {
        int total_tiles = n_tiles_x * n_tiles_y * n_tiles_z;
        #pragma omp parallel for schedule(static)
        for (int t = 0; t < total_tiles; ++t) {
            states_pred[t] = states_pool[t];
        }
        RealType gamma_r = (RealType)gamma;
        RealType invDx = (RealType)(1.0 / cellSize);
        int n_active = (int)active_tile_indices.size();

        #pragma omp parallel for schedule(guided)
        for (int a = 0; a < n_active; ++a) {
            int t = active_tile_indices[a];
            int tx = t % n_tiles_x;
            int ty = (t / n_tiles_x) % n_tiles_y;
            int tz = t / (n_tiles_x * n_tiles_y);
            
            auto& s_pred_tile = states_pred[t];
            bool is_interior_tile = tile_is_fully_interior[t];
            
            auto sample_func = [&](int tx_val, int ty_val, int tz_val, int qx_val, int qy_val, int qz_val, int dir_val) {
                if (is_interior_tile) {
                    return sampleStateInternal(tx_val, ty_val, tz_val);
                } else {
                    return sampleStateInternalIDW(tx_val, ty_val, tz_val, qx_val, qy_val, qz_val, dir_val);
                }
            };
            
            auto cons_to_prim = [&](RealType u_rho, RealType u_rhoux, RealType u_rhouy, RealType u_rhouz, RealType u_E,
                                    RealType& u_alpha1, RealType& u_alpha2, RealType& u_arho1, RealType& u_arho2,
                                    CellState3DT<RealType, IsMultiMaterial>& out_s, RealType z_c = (RealType)0.0) {
                bool bad = std::isnan(u_rho) || std::isinf(u_rho) || u_rho < (RealType)1e-8 ||
                           std::isnan(u_rhoux) || std::isinf(u_rhoux) ||
                           std::isnan(u_rhouy) || std::isinf(u_rhouy) ||
                           std::isnan(u_rhouz) || std::isinf(u_rhouz) ||
                           std::isnan(u_E) || std::isinf(u_E);

                if constexpr (IsMultiMaterial) {
                    bad = bad || std::isnan(u_alpha1) || std::isinf(u_alpha1) ||
                                std::isnan(u_alpha2) || std::isinf(u_alpha2) ||
                                std::isnan(u_arho1) || std::isinf(u_arho1) ||
                                std::isnan(u_arho2) || std::isinf(u_arho2);
                }

                if (!bad) {
                    out_s.rho = std::max(u_rho, (RealType)1e-8);
                    out_s.ux = u_rhoux / out_s.rho;
                    out_s.uy = u_rhouy / out_s.rho;
                    out_s.uz = u_rhouz / out_s.rho;
                    RealType ke = (RealType)0.5 * out_s.rho * (out_s.ux*out_s.ux + out_s.uy*out_s.uy + out_s.uz*out_s.uz);
                    RealType e_int = u_E - ke;

                    if constexpr (IsMultiMaterial) {
                        out_s.alpha1 = std::clamp(u_alpha1, (RealType)0.0, (RealType)1.0);
                        out_s.alpha2 = std::clamp(u_alpha2, (RealType)0.0, (RealType)1.0);
                        if (out_s.alpha1 + out_s.alpha2 > (RealType)1.0) {
                            RealType sum = out_s.alpha1 + out_s.alpha2;
                            out_s.alpha1 /= sum;
                            out_s.alpha2 /= sum;
                        }
                        out_s.arho1 = std::clamp(u_arho1, (RealType)0.0, out_s.rho);
                        out_s.arho2 = std::clamp(u_arho2, (RealType)0.0, out_s.rho);
                        if (out_s.arho1 + out_s.arho2 > out_s.rho) {
                            RealType sum = out_s.arho1 + out_s.arho2;
                            out_s.arho1 = (out_s.arho1 / sum) * out_s.rho;
                            out_s.arho2 = (out_s.arho2 / sum) * out_s.rho;
                        }
                        bool is_water = false;
                        bool is_soil = false;
                        RealType a_he = out_s.alpha1 + out_s.alpha2;
                        if (a_he < (RealType)0.5) {
                            if (this->stratified_params.enabled) {
                                const double z_cls = std::clamp((double)z_c, z_dom_lo, std::max(z_dom_lo, z_dom_hi));
                                if (out_s.rho > (RealType)1600.0 || (z_cls < this->stratified_params.seabed_surface_z && out_s.rho > (RealType)500.0)) {
                                    is_soil = true;
                                } else if (z_cls <= this->stratified_params.water_surface_z) {
                                    if (!(a_he > (RealType)0.02 && out_s.rho < (RealType)100.0)) {
                                        is_water = true;
                                    }
                                } else if (out_s.rho >= (RealType)300.0) {
                                    is_water = true;
                                }
                            } else if (this->is_water_tait_val) {
                                if (!(a_he > (RealType)0.02 && out_s.rho < (RealType)100.0)) {
                                    is_water = true;
                                }
                            }
                        }
                        RealType p_val;
                        if (is_water) {
                            if ((double)a_he < 1.0e-8 && this->tait_water_params.variant == Blast::TaitVariant::Isentropic) {
                                p_val = (RealType)DetailTait64::pressureIsentropicExact(
                                    (double)out_s.rho, this->tait_water_params.B, this->tait_water_params.gamma,
                                    this->tait_water_params.rho0, this->tait_water_params.p_cav, this->tait_water_params.p0);
                            } else {
                                p_val = MultiMat::getMixturePressureTait<RealType>(e_int, out_s.rho, out_s.alpha1, out_s.alpha2, out_s.arho1, out_s.arho2, this->tait_water_params, currentMaterials.products, currentMaterials.unreacted);
                            }
                        } else if (is_soil) {
                            RealType gamma_soil = (RealType)(this->stratified_params.soil_gamma > 0.0 ? this->stratified_params.soil_gamma : 4.0);
                            RealType rho0_soil = (RealType)(this->stratified_params.soil_density > 0.0 ? this->stratified_params.soil_density : 2000.0);
                            RealType c0_soil = (RealType)(this->stratified_params.soil_c0 > 0.0 ? this->stratified_params.soil_c0 : 2500.0);
                            RealType B_soil = (rho0_soil * c0_soil * c0_soil) / gamma_soil;
                            RealType p0_soil = (RealType)this->stratified_params.p_atm;
                            RealType p_cav_soil = (RealType)(this->stratified_params.soil_p_cav != 0.0 ? this->stratified_params.soil_p_cav : -1.0e5);
                            p_val = (RealType)DetailTait64::pressureIsentropicExact((double)out_s.rho, (double)B_soil, (double)gamma_soil, (double)rho0_soil, (double)p_cav_soil, (double)p0_soil);
                        } else {
                            p_val = MultiMat::getMixturePressure(e_int, out_s.rho, out_s.alpha1, out_s.alpha2, out_s.arho1, out_s.arho2, gamma_r, currentMaterials.products, currentMaterials.unreacted);
                        }
                        const RealType p_floor_chk = is_water
                            ? (RealType)this->tait_water_params.p_cav
                            : (is_soil ? (RealType)(this->stratified_params.soil_p_cav != 0.0 ? this->stratified_params.soil_p_cav : -1.0e5)
                                       : (RealType)1e-8);
                        if (std::isnan(p_val) || std::isinf(p_val) || p_val < p_floor_chk) {
                            bad = true;
                        } else {
                            out_s.p = p_val;
                            u_alpha1 = out_s.alpha1;
                            u_alpha2 = out_s.alpha2;
                            u_arho1 = out_s.arho1;
                            u_arho2 = out_s.arho2;
                        }
                    } else if (this->stratified_params.enabled) {
                        const double z_cls = std::clamp((double)z_c, z_dom_lo, std::max(z_dom_lo, z_dom_hi));
                        RealType p_val;
                        RealType p_floor_chk = (RealType)1e-8;
                        if (out_s.rho > (RealType)1600.0 || (z_cls < this->stratified_params.seabed_surface_z && out_s.rho > (RealType)500.0)) {
                            double gs = this->stratified_params.soil_gamma > 0.0 ? this->stratified_params.soil_gamma : 4.0;
                            double r0s = this->stratified_params.soil_density > 0.0 ? this->stratified_params.soil_density : 2000.0;
                            double c0s = this->stratified_params.soil_c0 > 0.0 ? this->stratified_params.soil_c0 : 2500.0;
                            double Bs = (r0s * c0s * c0s) / gs;
                            double pcs = this->stratified_params.soil_p_cav != 0.0 ? this->stratified_params.soil_p_cav : -1.0e5;
                            p_val = (RealType)DetailTait64::pressureIsentropicExact((double)out_s.rho, Bs, gs, r0s, pcs, this->stratified_params.p_atm);
                            p_floor_chk = (RealType)pcs;
                        } else if (z_cls <= this->stratified_params.water_surface_z || out_s.rho >= (RealType)300.0) {
                            if (this->tait_water_params.variant == Blast::TaitVariant::Isentropic) {
                                p_val = (RealType)DetailTait64::pressureIsentropicExact(
                                    (double)out_s.rho, this->tait_water_params.B, this->tait_water_params.gamma,
                                    this->tait_water_params.rho0, this->tait_water_params.p_cav, this->tait_water_params.p0);
                            } else {
                                CellState3D<IsMultiMaterial> s_tmp{};
                                s_tmp.rho = out_s.rho;
                                p_val = (RealType)getPressure3D<IsMultiMaterial>((double)e_int, (double)out_s.rho, s_tmp, (double)gamma, currentMaterials.products, currentMaterials.unreacted, true, &this->tait_water_params);
                            }
                            p_floor_chk = (RealType)this->tait_water_params.p_cav;
                        } else {
                            p_val = e_int * (gamma_r - (RealType)1.0);
                        }
                        if (std::isnan(p_val) || std::isinf(p_val) || p_val < p_floor_chk) bad = true;
                        else out_s.p = p_val;
                    } else if (this->is_water_tait_val) {
                        CellState3D<IsMultiMaterial> s_tmp{};
                        s_tmp.rho = out_s.rho;
                        RealType p_val = (RealType)getPressure3D<IsMultiMaterial>((double)e_int, (double)out_s.rho, s_tmp, (double)gamma, currentMaterials.products, currentMaterials.unreacted, true, &this->tait_water_params);
                        if (std::isnan(p_val) || std::isinf(p_val)) {
                            bad = true;
                        } else {
                            out_s.p = p_val;
                        }
                    } else {
                        RealType p_val = e_int * (gamma_r - (RealType)1.0);
                        if (std::isnan(p_val) || std::isinf(p_val) || p_val < (RealType)1e-8) {
                            bad = true;
                        } else {
                            out_s.p = p_val;
                        }
                    }
                }

                if (bad) {
                    out_s.rho = (RealType)ambient_rho;
                    out_s.ux = 0.0;
                    out_s.uy = 0.0;
                    out_s.uz = 0.0;
                    out_s.p = (RealType)ambient_p;
                    if constexpr (IsMultiMaterial) {
                        out_s.alpha1 = 0.0; out_s.alpha2 = 0.0;
                        out_s.arho1 = 0.0; out_s.arho2 = 0.0;
                    }
                }
            };

            for (int k = 0; k < TILE_SIZE_3D; ++k) {
                int gz = tz * TILE_SIZE_3D + k;
                if (gz >= nz) continue;
                const double z_cell = zmin + (static_cast<double>(gz) + 0.5) * cellSize;
                for (int j = 0; j < TILE_SIZE_3D; ++j) {
                    int gy = ty * TILE_SIZE_3D + j;
                    if (gy >= ny) continue;
                    for (int i = 0; i < TILE_SIZE_3D; ++i) {
                        int gx = tx * TILE_SIZE_3D + i;
                        if (gx >= nx) continue;
                        int idx = i + j * TILE_SIZE_3D + k * TILE_SIZE_3D * TILE_SIZE_3D;
                        
                        bool is_boundary = false;
                        if (!geom_pool.empty() && !is_interior_tile) {
                            int c = (gx & 7) + (gy & 7) * 8 + (gz & 7) * 64;
                            is_boundary = geom_pool[t].cells[c].is_boundary;
                        }
                        if (is_boundary) continue;
                        
                        auto sC = sampleStateInternal(gx, gy, gz);
                        
                        auto sX_L = sample_func(gx - 1, gy, gz, gx, gy, gz, 0);
                        auto sX_R = sample_func(gx + 1, gy, gz, gx, gy, gz, 0);
                        auto sY_B = sample_func(gx, gy - 1, gz, gx, gy, gz, 1);
                        auto sY_T = sample_func(gx, gy + 1, gz, gx, gy, gz, 1);
                        auto sZ_D = sample_func(gx, gy, gz - 1, gx, gy, gz, 2);
                        auto sZ_U = sample_func(gx, gy, gz + 1, gx, gy, gz, 2);
                        
                        auto W_xL = reconstruct<RealType, IsMultiMaterial>(sX_L, sC, sX_R, (RealType)-0.5, spatialOrder, gamma_r, currentMaterials.products, currentMaterials.unreacted, this->is_water_tait_val, &this->tait_water_params, &this->stratified_params, z_cell, z_dom_lo, z_dom_hi);
                        auto W_xR = reconstruct<RealType, IsMultiMaterial>(sX_L, sC, sX_R, (RealType)0.5, spatialOrder, gamma_r, currentMaterials.products, currentMaterials.unreacted, this->is_water_tait_val, &this->tait_water_params, &this->stratified_params, z_cell, z_dom_lo, z_dom_hi);
                        auto W_yB = reconstruct<RealType, IsMultiMaterial>(sY_B, sC, sY_T, (RealType)-0.5, spatialOrder, gamma_r, currentMaterials.products, currentMaterials.unreacted, this->is_water_tait_val, &this->tait_water_params, &this->stratified_params, z_cell, z_dom_lo, z_dom_hi);
                        auto W_yT = reconstruct<RealType, IsMultiMaterial>(sY_B, sC, sY_T, (RealType)0.5, spatialOrder, gamma_r, currentMaterials.products, currentMaterials.unreacted, this->is_water_tait_val, &this->tait_water_params, &this->stratified_params, z_cell, z_dom_lo, z_dom_hi);
                        auto W_zD = reconstruct<RealType, IsMultiMaterial>(sZ_D, sC, sZ_U, (RealType)-0.5, spatialOrder, gamma_r, currentMaterials.products, currentMaterials.unreacted, this->is_water_tait_val, &this->tait_water_params, &this->stratified_params, z_cell, z_dom_lo, z_dom_hi);
                        auto W_zU = reconstruct<RealType, IsMultiMaterial>(sZ_D, sC, sZ_U, (RealType)0.5, spatialOrder, gamma_r, currentMaterials.products, currentMaterials.unreacted, this->is_water_tait_val, &this->tait_water_params, &this->stratified_params, z_cell, z_dom_lo, z_dom_hi);
                        if (this->stratified_params.enabled) {
                            double aD = 0.0, aC = 0.0, aU = 0.0;
                            if constexpr (IsMultiMaterial) {
                                aD = (double)(sZ_D.alpha1 + sZ_D.alpha2);
                                aC = (double)(sC.alpha1   + sC.alpha2);
                                aU = (double)(sZ_U.alpha1 + sZ_U.alpha2);
                            }
                            const double z_D = zmin + (static_cast<double>(gz - 1) + 0.5) * cellSize;
                            const double z_U = zmin + (static_cast<double>(gz + 1) + 0.5) * cellSize;
                            const int zId_D = DetailTait64::classifyStratifiedZoneExact(this->stratified_params, z_D,    z_dom_lo, z_dom_hi, aD, (double)sZ_D.rho);
                            const int zId_C = DetailTait64::classifyStratifiedZoneExact(this->stratified_params, z_cell, z_dom_lo, z_dom_hi, aC, (double)sC.rho);
                            const int zId_U = DetailTait64::classifyStratifiedZoneExact(this->stratified_params, z_U,    z_dom_lo, z_dom_hi, aU, (double)sZ_U.rho);
                            if (zId_C >= 0 && zId_C <= 2 && zId_D >= 0 && zId_D <= 2 && zId_U >= 0 && zId_U <= 2) {
                                double p0_D = 0.0, r0_D = 0.0, p0_C = 0.0, r0_C = 0.0, p0_U = 0.0, r0_U = 0.0;
                                double p0_fD = 0.0, r0_fD = 0.0, p0_fU = 0.0, r0_fU = 0.0;
                                DetailTait64::evalStratifiedZoneRefExact(this->stratified_params, this->gravity_z, z_D,                    zId_D, p0_D,  r0_D);
                                DetailTait64::evalStratifiedZoneRefExact(this->stratified_params, this->gravity_z, z_cell,                 zId_C, p0_C,  r0_C);
                                DetailTait64::evalStratifiedZoneRefExact(this->stratified_params, this->gravity_z, z_U,                    zId_U, p0_U,  r0_U);
                                DetailTait64::evalStratifiedZoneRefExact(this->stratified_params, this->gravity_z, z_cell - 0.5 * cellSize, zId_C, p0_fD, r0_fD);
                                DetailTait64::evalStratifiedZoneRefExact(this->stratified_params, this->gravity_z, z_cell + 0.5 * cellSize, zId_C, p0_fU, r0_fU);
                                const double dp_D = (double)sZ_D.p - p0_D;
                                const double dp_C = (double)sC.p   - p0_C;
                                const double dp_U = (double)sZ_U.p - p0_U;
                                const double slp_p = (spatialOrder >= 2) ? minmod<double>(dp_C - dp_D, dp_U - dp_C) : 0.0;
                                const double slp_r = (spatialOrder >= 2 && zId_D == zId_C && zId_U == zId_C)
                                    ? minmod<double>((double)sC.rho - r0_C - ((double)sZ_D.rho - r0_D),
                                                     (double)sZ_U.rho - r0_U - ((double)sC.rho - r0_C))
                                    : 0.0;
                                const double p_fl = (zId_C == 0) ? 1.0e-7
                                    : (zId_C == 1 ? (this->is_water_tait_val ? this->tait_water_params.p_cav : Blast::TaitEOSWater::P_CAV)
                                                  : (this->stratified_params.soil_p_cav != 0.0 ? this->stratified_params.soil_p_cav : -1.0e5));
                                W_zD.p = (RealType)std::max(p_fl, p0_fD + (dp_C - 0.5 * slp_p));
                                W_zU.p = (RealType)std::max(p_fl, p0_fU + (dp_C + 0.5 * slp_p));
                                if (aC < 1.0e-6) {
                                    W_zD.rho = (RealType)std::max(1.0e-7, r0_fD + ((double)sC.rho - r0_C - 0.5 * slp_r));
                                    W_zU.rho = (RealType)std::max(1.0e-7, r0_fU + ((double)sC.rho - r0_C + 0.5 * slp_r));
                                }
                            }
                        }
                        
                        auto F_L = getPhysicalFlux<RealType, IsMultiMaterial>(W_xL, 0, gamma_r, currentMaterials.products, currentMaterials.unreacted, this->is_water_tait_val, &this->tait_water_params, &this->stratified_params, z_cell, z_dom_lo, z_dom_hi);
                        auto F_R = getPhysicalFlux<RealType, IsMultiMaterial>(W_xR, 0, gamma_r, currentMaterials.products, currentMaterials.unreacted, this->is_water_tait_val, &this->tait_water_params, &this->stratified_params, z_cell, z_dom_lo, z_dom_hi);
                        auto G_B = getPhysicalFlux<RealType, IsMultiMaterial>(W_yB, 1, gamma_r, currentMaterials.products, currentMaterials.unreacted, this->is_water_tait_val, &this->tait_water_params, &this->stratified_params, z_cell, z_dom_lo, z_dom_hi);
                        auto G_T = getPhysicalFlux<RealType, IsMultiMaterial>(W_yT, 1, gamma_r, currentMaterials.products, currentMaterials.unreacted, this->is_water_tait_val, &this->tait_water_params, &this->stratified_params, z_cell, z_dom_lo, z_dom_hi);
                        auto H_D = getPhysicalFlux<RealType, IsMultiMaterial>(W_zD, 2, gamma_r, currentMaterials.products, currentMaterials.unreacted, this->is_water_tait_val, &this->tait_water_params, &this->stratified_params, z_cell, z_dom_lo, z_dom_hi);
                        auto H_U = getPhysicalFlux<RealType, IsMultiMaterial>(W_zU, 2, gamma_r, currentMaterials.products, currentMaterials.unreacted, this->is_water_tait_val, &this->tait_water_params, &this->stratified_params, z_cell, z_dom_lo, z_dom_hi);
                        
                        RealType dt_dx = (RealType)(0.5 * dt * invDx);
                        
                        RealType u_rho = sC.rho;
                        RealType u_rhoux = sC.rho * sC.ux;
                        RealType u_rhouy = sC.rho * sC.uy;
                        RealType u_rhouz = sC.rho * sC.uz;
                        RealType u_E = evalTotalEnergyConsistent3D<RealType, IsMultiMaterial>(
                            sC, gamma_r, currentMaterials.products, currentMaterials.unreacted,
                            this->is_water_tait_val, &this->tait_water_params, &this->stratified_params,
                            z_cell, z_dom_lo, z_dom_hi);
                        
                        u_rho -= dt_dx * (F_R.rho - F_L.rho + G_T.rho - G_B.rho + H_U.rho - H_D.rho);
                        u_rhoux -= dt_dx * (F_R.rhoux - F_L.rhoux + G_T.rhoux - G_B.rhoux + H_U.rhoux - H_D.rhoux);
                        u_rhouy -= dt_dx * (F_R.rhouy - F_L.rhouy + G_T.rhouy - G_B.rhouy + H_U.rhouy - H_D.rhouy);
                        u_rhouz -= dt_dx * (F_R.rhouz - F_L.rhouz + G_T.rhouz - G_B.rhouz + H_U.rhouz - H_D.rhouz);
                        u_E -= dt_dx * (F_R.E - F_L.E + G_T.E - G_B.E + H_U.E - H_D.E);
                        RealType g_z_mh = (RealType)(this->stratified_params.enabled ? this->stratified_params.gravity_z : this->gravity_z);
                        if (this->gravity_x != 0.0 || this->gravity_y != 0.0 || g_z_mh != (RealType)0.0) {
                            RealType half_dt = (RealType)(0.5 * dt);
                            u_rhoux += half_dt * sC.rho * (RealType)this->gravity_x;
                            u_rhouy += half_dt * sC.rho * (RealType)this->gravity_y;
                            u_rhouz += half_dt * sC.rho * g_z_mh;
                            u_E     += half_dt * (sC.rho * sC.ux * (RealType)this->gravity_x + sC.rho * sC.uy * (RealType)this->gravity_y + sC.rho * sC.uz * g_z_mh);
                        }
                        
                        RealType u_alpha1 = 0, u_alpha2 = 0, u_arho1 = 0, u_arho2 = 0;
                        if constexpr (IsMultiMaterial) {
                            u_alpha1 = sC.alpha1; u_alpha2 = sC.alpha2; u_arho1 = sC.arho1; u_arho2 = sC.arho2;
                            u_alpha1 -= dt_dx * (F_R.alpha1 - F_L.alpha1 + G_T.alpha1 - G_B.alpha1 + H_U.alpha1 - H_D.alpha1);
                            u_alpha2 -= dt_dx * (F_R.alpha2 - F_L.alpha2 + G_T.alpha2 - G_B.alpha2 + H_U.alpha2 - H_D.alpha2);
                            
                            RealType div_u = (W_xR.ux - W_xL.ux) + (W_yT.uy - W_yB.uy) + (W_zU.uz - W_zD.uz);
                            u_alpha1 += dt_dx * sC.alpha1 * div_u;
                            u_alpha2 += dt_dx * sC.alpha2 * div_u;
                            
                            u_arho1 -= dt_dx * (F_R.arho1 - F_L.arho1 + G_T.arho1 - G_B.arho1 + H_U.arho1 - H_D.arho1);
                            u_arho2 -= dt_dx * (F_R.arho2 - F_L.arho2 + G_T.arho2 - G_B.arho2 + H_U.arho2 - H_D.arho2);
                        }
                        
                        CellState3DT<RealType, IsMultiMaterial> pred_s;
                        RealType z_c = (RealType)z_cell;
                        cons_to_prim(u_rho, u_rhoux, u_rhouy, u_rhouz, u_E, u_alpha1, u_alpha2, u_arho1, u_arho2, pred_s, z_c);
                        
                        s_pred_tile.rho[idx] = pred_s.rho;
                        s_pred_tile.ux[idx] = pred_s.ux;
                        s_pred_tile.uy[idx] = pred_s.uy;
                        s_pred_tile.uz[idx] = pred_s.uz;
                        s_pred_tile.p[idx] = pred_s.p;
                        if constexpr (IsMultiMaterial) {
                            s_pred_tile.alpha1[idx] = pred_s.alpha1;
                            s_pred_tile.alpha2[idx] = pred_s.alpha2;
                            s_pred_tile.arho1[idx] = pred_s.arho1;
                            s_pred_tile.arho2[idx] = pred_s.arho2;
                        }
                    }
                }
            }
        }
        
        std::swap(states_pool, states_pred);
        computeFluxes(dt, U_pool);
        std::swap(states_pool, states_pred);

    } else if (spaceTimeScheme == SpaceTimeScheme3D::ADER_2 || spaceTimeScheme == SpaceTimeScheme3D::ADER_3) {
        int total_tiles = n_tiles_x * n_tiles_y * n_tiles_z;
        #pragma omp parallel for schedule(static)
        for (int t = 0; t < total_tiles; ++t) {
            states_pred[t] = states_pool[t];
        }
        RealType gamma_r = (RealType)gamma;
        RealType invDx = (RealType)(1.0 / cellSize);
        int n_active = (int)active_tile_indices.size();

        #pragma omp parallel for schedule(guided)
        for (int a = 0; a < n_active; ++a) {
            int t = active_tile_indices[a];
            int tx = t % n_tiles_x;
            int ty = (t / n_tiles_x) % n_tiles_y;
            int tz = t / (n_tiles_x * n_tiles_y);
            
            auto& s_pred_tile = states_pred[t];
            auto& dW_dt_tile = dW_dt_pool[t];
            bool is_interior_tile = tile_is_fully_interior[t];
            
            auto sample_func = [&](int tx_val, int ty_val, int tz_val, int qx_val, int qy_val, int qz_val, int dir_val) {
                if (is_interior_tile) {
                    return sampleStateInternal(tx_val, ty_val, tz_val);
                } else {
                    return sampleStateInternalIDW(tx_val, ty_val, tz_val, qx_val, qy_val, qz_val, dir_val);
                }
            };
            
            auto slope = [&](RealType L, RealType C, RealType R) {
                return minmod(C - L, R - C) * invDx;
            };

            for (int k = 0; k < TILE_SIZE_3D; ++k) {
                int gz = tz * TILE_SIZE_3D + k;
                if (gz >= nz) continue;
                for (int j = 0; j < TILE_SIZE_3D; ++j) {
                    int gy = ty * TILE_SIZE_3D + j;
                    if (gy >= ny) continue;
                    for (int i = 0; i < TILE_SIZE_3D; ++i) {
                        int gx = tx * TILE_SIZE_3D + i;
                        if (gx >= nx) continue;
                        int idx = i + j * TILE_SIZE_3D + k * TILE_SIZE_3D * TILE_SIZE_3D;
                        
                        bool is_boundary = false;
                        if (!geom_pool.empty() && !is_interior_tile) {
                            int c = (gx & 7) + (gy & 7) * 8 + (gz & 7) * 64;
                            is_boundary = geom_pool[t].cells[c].is_boundary;
                        }
                        if (is_boundary) continue;
                        
                        auto sC = sampleStateInternal(gx, gy, gz);
                        
                        auto sX_L = sample_func(gx - 1, gy, gz, gx, gy, gz, 0);
                        auto sX_R = sample_func(gx + 1, gy, gz, gx, gy, gz, 0);
                        auto sY_B = sample_func(gx, gy - 1, gz, gx, gy, gz, 1);
                        auto sY_T = sample_func(gx, gy + 1, gz, gx, gy, gz, 1);
                        auto sZ_D = sample_func(gx, gy, gz - 1, gx, gy, gz, 2);
                        auto sZ_U = sample_func(gx, gy, gz + 1, gx, gy, gz, 2);
                        
                        auto is_solid_cell = [&](int x, int y, int z) -> bool {
                            if (geom_pool.empty()) return false;
                            if (patch_ghost_margin > 0) {
                                const int G_bc = patch_ghost_margin;
                                if (patch_touches_domain_bc[0] && x < G_bc) return bcXmin == BCType3D::REFLECTIVE;
                                if (patch_touches_domain_bc[1] && x >= nx - G_bc) return bcXmax == BCType3D::REFLECTIVE;
                                if (patch_touches_domain_bc[2] && y < G_bc) return bcYmin == BCType3D::REFLECTIVE;
                                if (patch_touches_domain_bc[3] && y >= ny - G_bc) return bcYmax == BCType3D::REFLECTIVE;
                                if (patch_touches_domain_bc[4] && z < G_bc) return bcZmin == BCType3D::REFLECTIVE;
                                if (patch_touches_domain_bc[5] && z >= nz - G_bc) return bcZmax == BCType3D::REFLECTIVE;
                                if (x < 0 || x >= nx || y < 0 || y >= ny || z < 0 || z >= nz) return false;
                            } else {
                                if (x < 0) return bcXmin == BCType3D::REFLECTIVE;
                                if (x >= nx) return bcXmax == BCType3D::REFLECTIVE;
                                if (y < 0) return bcYmin == BCType3D::REFLECTIVE;
                                if (y >= ny) return bcYmax == BCType3D::REFLECTIVE;
                                if (z < 0) return bcZmin == BCType3D::REFLECTIVE;
                                if (z >= nz) return bcZmax == BCType3D::REFLECTIVE;
                            }
                            int st_idx = (x >> 3) + (y >> 3) * n_tiles_x + (z >> 3) * n_tiles_x * n_tiles_y;
                            int sc_idx = (x & 7) + (y & 7) * 8 + (z & 7) * 64;
                            return geom_pool[st_idx].cells[sc_idx].is_boundary;
                        };

                        RealType g_x_eff = (RealType)this->gravity_x;
                        RealType g_y_eff = (RealType)this->gravity_y;
                        RealType g_z_eff = (RealType)(this->stratified_params.enabled ? this->stratified_params.gravity_z : this->gravity_z);

                        bool solid_x_L = !is_interior_tile && is_solid_cell(gx - 1, gy, gz);
                        bool solid_x_R = !is_interior_tile && is_solid_cell(gx + 1, gy, gz);
                        bool is_confined_x = solid_x_L && solid_x_R;

                        bool solid_y_B = !is_interior_tile && is_solid_cell(gx, gy - 1, gz);
                        bool solid_y_T = !is_interior_tile && is_solid_cell(gx, gy + 1, gz);
                        bool is_confined_y = solid_y_B && solid_y_T;

                        bool solid_z_D = !is_interior_tile && is_solid_cell(gx, gy, gz - 1);
                        bool solid_z_U = !is_interior_tile && is_solid_cell(gx, gy, gz + 1);
                        bool is_confined_z = solid_z_D && solid_z_U;

                        CellState3DT<RealType, IsMultiMaterial> d_x, d_y, d_z;
                        if (is_confined_x || solid_x_L || solid_x_R) {
                            d_x.rho = 0; d_x.ux = 0; d_x.uy = 0; d_x.uz = 0; d_x.p = sC.rho * g_x_eff;
                            d_x.alpha1 = 0; d_x.alpha2 = 0; d_x.arho1 = 0; d_x.arho2 = 0;
                        } else {
                            d_x.rho = slope(sX_L.rho, sC.rho, sX_R.rho);
                            d_x.ux = slope(sX_L.ux, sC.ux, sX_R.ux);
                            d_x.uy = slope(sX_L.uy, sC.uy, sX_R.uy);
                            d_x.uz = slope(sX_L.uz, sC.uz, sX_R.uz);
                            d_x.p = slope(sX_L.p, sC.p, sX_R.p);
                            if constexpr (IsMultiMaterial) {
                                d_x.alpha1 = slope(sX_L.alpha1, sC.alpha1, sX_R.alpha1);
                                d_x.alpha2 = slope(sX_L.alpha2, sC.alpha2, sX_R.alpha2);
                                d_x.arho1 = slope(sX_L.arho1, sC.arho1, sX_R.arho1);
                                d_x.arho2 = slope(sX_L.arho2, sC.arho2, sX_R.arho2);
                            } else {
                                d_x.alpha1 = 0; d_x.alpha2 = 0; d_x.arho1 = 0; d_x.arho2 = 0;
                            }
                        }

                        if (is_confined_y || solid_y_B || solid_y_T) {
                            d_y.rho = 0; d_y.ux = 0; d_y.uy = 0; d_y.uz = 0; d_y.p = sC.rho * g_y_eff;
                            d_y.alpha1 = 0; d_y.alpha2 = 0; d_y.arho1 = 0; d_y.arho2 = 0;
                        } else {
                            d_y.rho = slope(sY_B.rho, sC.rho, sY_T.rho);
                            d_y.ux = slope(sY_B.ux, sC.ux, sY_T.ux);
                            d_y.uy = slope(sY_B.uy, sC.uy, sY_T.uy);
                            d_y.uz = slope(sY_B.uz, sC.uz, sY_T.uz);
                            d_y.p = slope(sY_B.p, sC.p, sY_T.p);
                            if constexpr (IsMultiMaterial) {
                                d_y.alpha1 = slope(sY_B.alpha1, sC.alpha1, sY_T.alpha1);
                                d_y.alpha2 = slope(sY_B.alpha2, sC.alpha2, sY_T.alpha2);
                                d_y.arho1 = slope(sY_B.arho1, sC.arho1, sY_T.arho1);
                                d_y.arho2 = slope(sY_B.arho2, sC.arho2, sY_T.arho2);
                            } else {
                                d_y.alpha1 = 0; d_y.alpha2 = 0; d_y.arho1 = 0; d_y.arho2 = 0;
                            }
                        }

                        if (is_confined_z || solid_z_D || solid_z_U) {
                            d_z.rho = 0; d_z.ux = 0; d_z.uy = 0; d_z.uz = 0; d_z.p = sC.rho * g_z_eff;
                            d_z.alpha1 = 0; d_z.alpha2 = 0; d_z.arho1 = 0; d_z.arho2 = 0;
                        } else {
                            d_z.rho = slope(sZ_D.rho, sC.rho, sZ_U.rho);
                            d_z.ux = slope(sZ_D.ux, sC.ux, sZ_U.ux);
                            d_z.uy = slope(sZ_D.uy, sC.uy, sZ_U.uy);
                            d_z.uz = slope(sZ_D.uz, sC.uz, sZ_U.uz);
                            d_z.p = slope(sZ_D.p, sC.p, sZ_U.p);
                            if (this->stratified_params.enabled) {
                                const double z_D = this->zmin + ((double)(gz - 1) + 0.5) * this->cellSize;
                                const double z_C = this->zmin + ((double)gz       + 0.5) * this->cellSize;
                                const double z_U = this->zmin + ((double)(gz + 1) + 0.5) * this->cellSize;
                                double aD = 0.0, aC = 0.0, aU = 0.0;
                                if constexpr (IsMultiMaterial) {
                                    aD = (double)(sZ_D.alpha1 + sZ_D.alpha2);
                                    aC = (double)(sC.alpha1   + sC.alpha2);
                                    aU = (double)(sZ_U.alpha1 + sZ_U.alpha2);
                                }
                                const int zId_D = DetailTait64::classifyStratifiedZoneExact(this->stratified_params, z_D, z_dom_lo, z_dom_hi, aD, (double)sZ_D.rho);
                                const int zId_C = DetailTait64::classifyStratifiedZoneExact(this->stratified_params, z_C, z_dom_lo, z_dom_hi, aC, (double)sC.rho);
                                const int zId_U = DetailTait64::classifyStratifiedZoneExact(this->stratified_params, z_U, z_dom_lo, z_dom_hi, aU, (double)sZ_U.rho);
                                if (zId_C >= 0 && zId_C <= 2 && zId_D >= 0 && zId_D <= 2 && zId_U >= 0 && zId_U <= 2) {
                                    double p0_D = 0.0, r0_D = 0.0, p0_C = 0.0, r0_C = 0.0, p0_U = 0.0, r0_U = 0.0;
                                    DetailTait64::evalStratifiedZoneRefExact(this->stratified_params, this->gravity_z, z_D, zId_D, p0_D, r0_D);
                                    DetailTait64::evalStratifiedZoneRefExact(this->stratified_params, this->gravity_z, z_C, zId_C, p0_C, r0_C);
                                    DetailTait64::evalStratifiedZoneRefExact(this->stratified_params, this->gravity_z, z_U, zId_U, p0_U, r0_U);
                                    if (zId_C == zId_D && zId_C == zId_U) {
                                        d_z.rho = slope((RealType)((double)sZ_D.rho - r0_D),
                                                        (RealType)((double)sC.rho   - r0_C),
                                                        (RealType)((double)sZ_U.rho - r0_U))
                                                  + (RealType)((r0_U - r0_D) * 0.5 * (double)invDx);
                                    } else {
                                        double p0_Cm = 0.0, r0_Cm = 0.0, p0_Cp = 0.0, r0_Cp = 0.0;
                                        DetailTait64::evalStratifiedZoneRefExact(this->stratified_params, this->gravity_z, z_C - 0.5 * this->cellSize, zId_C, p0_Cm, r0_Cm);
                                        DetailTait64::evalStratifiedZoneRefExact(this->stratified_params, this->gravity_z, z_C + 0.5 * this->cellSize, zId_C, p0_Cp, r0_Cp);
                                        d_z.rho = (RealType)((r0_Cp - r0_Cm) * (double)invDx);
                                    }
                                    d_z.p = slope((RealType)((double)sZ_D.p - p0_D),
                                                  (RealType)((double)sC.p   - p0_C),
                                                  (RealType)((double)sZ_U.p - p0_U))
                                            + sC.rho * g_z_eff;
                                }
                            }
                            if constexpr (IsMultiMaterial) {
                                d_z.alpha1 = slope(sZ_D.alpha1, sC.alpha1, sZ_U.alpha1);
                                d_z.alpha2 = slope(sZ_D.alpha2, sC.alpha2, sZ_U.alpha2);
                                d_z.arho1 = slope(sZ_D.arho1, sC.arho1, sZ_U.arho1);
                                d_z.arho2 = slope(sZ_D.arho2, sC.arho2, sZ_U.arho2);
                            } else {
                                d_z.alpha1 = 0; d_z.alpha2 = 0; d_z.arho1 = 0; d_z.arho2 = 0;
                            }
                        }
                        
                        CellState3DT<RealType, IsMultiMaterial> dW_dt;
                        computeTimeDerivative<RealType, IsMultiMaterial>(sC, d_x, d_y, d_z, gamma_r, dW_dt, g_x_eff, g_y_eff, g_z_eff);
                        
                        // Store the first time derivative
                        dW_dt_tile.rho[idx] = dW_dt.rho;
                        dW_dt_tile.ux[idx] = dW_dt.ux;
                        dW_dt_tile.uy[idx] = dW_dt.uy;
                        dW_dt_tile.uz[idx] = dW_dt.uz;
                        dW_dt_tile.p[idx] = dW_dt.p;
                        if constexpr (IsMultiMaterial) {
                            dW_dt_tile.alpha1[idx] = dW_dt.alpha1;
                            dW_dt_tile.alpha2[idx] = dW_dt.alpha2;
                            dW_dt_tile.arho1[idx] = dW_dt.arho1;
                            dW_dt_tile.arho2[idx] = dW_dt.arho2;
                        }
                        
                        // Predict midpoint state W^{n+1/2} with scale-isolated vacuum/partition-of-unity bounds
                        s_pred_tile.rho[idx] = std::max((RealType)1.0e-7, sC.rho + (RealType)0.5 * (RealType)dt * dW_dt.rho);
                        s_pred_tile.ux[idx] = sC.ux + (RealType)0.5 * (RealType)dt * dW_dt.ux;
                        s_pred_tile.uy[idx] = sC.uy + (RealType)0.5 * (RealType)dt * dW_dt.uy;
                        s_pred_tile.uz[idx] = sC.uz + (RealType)0.5 * (RealType)dt * dW_dt.uz;
                        s_pred_tile.p[idx] = sC.p + (RealType)0.5 * (RealType)dt * dW_dt.p;
                        if constexpr (IsMultiMaterial) {
                            s_pred_tile.alpha1[idx] = std::clamp(sC.alpha1 + (RealType)0.5 * (RealType)dt * dW_dt.alpha1, (RealType)0.0, (RealType)1.0);
                            s_pred_tile.alpha2[idx] = std::clamp(sC.alpha2 + (RealType)0.5 * (RealType)dt * dW_dt.alpha2, (RealType)0.0, (RealType)1.0 - s_pred_tile.alpha1[idx]);
                            s_pred_tile.arho1[idx] = std::clamp(sC.arho1 + (RealType)0.5 * (RealType)dt * dW_dt.arho1, (RealType)0.0, s_pred_tile.rho[idx]);
                            s_pred_tile.arho2[idx] = std::clamp(sC.arho2 + (RealType)0.5 * (RealType)dt * dW_dt.arho2, (RealType)0.0, s_pred_tile.rho[idx] - s_pred_tile.arho1[idx]);
                        }
                    }
                }
            }
        }
        
        if (spaceTimeScheme == SpaceTimeScheme3D::ADER_3) {
            // Temporarily swap states_pool and states_pred so that we sample from W^{n+1/2}
            std::swap(states_pool, states_pred);
            
            // Copy midpoint structure to states_int in parallel
            #pragma omp parallel for schedule(static)
            for (int t = 0; t < total_tiles; ++t) {
                const auto& sp = states_pred[t];
                auto& si = states_int[t];
                for (int c = 0; c < TILE_CELLS_3D; ++c) {
                    si.rho[c] = sp.rho[c];
                    si.ux[c]  = sp.ux[c];
                    si.uy[c]  = sp.uy[c];
                    si.uz[c]  = sp.uz[c];
                    si.p[c]   = sp.p[c];
                    if constexpr (IsMultiMaterial) {
                        si.alpha1[c] = sp.alpha1[c];
                        si.alpha2[c] = sp.alpha2[c];
                        si.arho1[c]  = sp.arho1[c];
                        si.arho2[c]  = sp.arho2[c];
                    }
                }
            }
            
            #pragma omp parallel for schedule(guided)
            for (int a = 0; a < n_active; ++a) {
                int t = active_tile_indices[a];
                int tx = t % n_tiles_x;
                int ty = (t / n_tiles_x) % n_tiles_y;
                int tz = t / (n_tiles_x * n_tiles_y);
                
                auto& s_int_tile = states_int[t];
                bool is_interior_tile = tile_is_fully_interior[t];
                
                auto sample_func = [&](int tx_val, int ty_val, int tz_val, int qx_val, int qy_val, int qz_val, int dir_val) {
                    if (is_interior_tile) {
                        return sampleStateInternal(tx_val, ty_val, tz_val);
                    } else {
                        return sampleStateInternalIDW(tx_val, ty_val, tz_val, qx_val, qy_val, qz_val, dir_val);
                    }
                };
                
                auto slope = [&](RealType L, RealType C, RealType R) {
                    return minmod(C - L, R - C) * invDx;
                };

                for (int k = 0; k < TILE_SIZE_3D; ++k) {
                    int gz = tz * TILE_SIZE_3D + k;
                    if (gz >= nz) continue;
                    for (int j = 0; j < TILE_SIZE_3D; ++j) {
                        int gy = ty * TILE_SIZE_3D + j;
                        if (gy >= ny) continue;
                        for (int i = 0; i < TILE_SIZE_3D; ++i) {
                            int gx = tx * TILE_SIZE_3D + i;
                            if (gx >= nx) continue;
                            int idx = i + j * TILE_SIZE_3D + k * TILE_SIZE_3D * TILE_SIZE_3D;
                            
                            bool is_boundary = false;
                            if (!geom_pool.empty() && !is_interior_tile) {
                                int c = (gx & 7) + (gy & 7) * 8 + (gz & 7) * 64;
                                is_boundary = geom_pool[t].cells[c].is_boundary;
                            }
                            if (is_boundary) continue;
                            
                            auto sC = sampleStateInternal(gx, gy, gz); // midpoint state
                            
                            auto sX_L = sample_func(gx - 1, gy, gz, gx, gy, gz, 0);
                            auto sX_R = sample_func(gx + 1, gy, gz, gx, gy, gz, 0);
                            auto sY_B = sample_func(gx, gy - 1, gz, gx, gy, gz, 1);
                            auto sY_T = sample_func(gx, gy + 1, gz, gx, gy, gz, 1);
                            auto sZ_D = sample_func(gx, gy, gz - 1, gx, gy, gz, 2);
                            auto sZ_U = sample_func(gx, gy, gz + 1, gx, gy, gz, 2);
                            
                            auto is_solid_cell = [&](int x, int y, int z) -> bool {
                                if (geom_pool.empty()) return false;
                                if (patch_ghost_margin > 0) {
                                    const int G_bc = patch_ghost_margin;
                                    if (patch_touches_domain_bc[0] && x < G_bc) return bcXmin == BCType3D::REFLECTIVE;
                                    if (patch_touches_domain_bc[1] && x >= nx - G_bc) return bcXmax == BCType3D::REFLECTIVE;
                                    if (patch_touches_domain_bc[2] && y < G_bc) return bcYmin == BCType3D::REFLECTIVE;
                                    if (patch_touches_domain_bc[3] && y >= ny - G_bc) return bcYmax == BCType3D::REFLECTIVE;
                                    if (patch_touches_domain_bc[4] && z < G_bc) return bcZmin == BCType3D::REFLECTIVE;
                                    if (patch_touches_domain_bc[5] && z >= nz - G_bc) return bcZmax == BCType3D::REFLECTIVE;
                                    if (x < 0 || x >= nx || y < 0 || y >= ny || z < 0 || z >= nz) return false;
                                } else {
                                    if (x < 0) return bcXmin == BCType3D::REFLECTIVE;
                                    if (x >= nx) return bcXmax == BCType3D::REFLECTIVE;
                                    if (y < 0) return bcYmin == BCType3D::REFLECTIVE;
                                    if (y >= ny) return bcYmax == BCType3D::REFLECTIVE;
                                    if (z < 0) return bcZmin == BCType3D::REFLECTIVE;
                                    if (z >= nz) return bcZmax == BCType3D::REFLECTIVE;
                                }
                                int st_idx = (x >> 3) + (y >> 3) * n_tiles_x + (z >> 3) * n_tiles_x * n_tiles_y;
                                int sc_idx = (x & 7) + (y & 7) * 8 + (z & 7) * 64;
                                return geom_pool[st_idx].cells[sc_idx].is_boundary;
                            };

                            RealType g_x_eff = (RealType)this->gravity_x;
                            RealType g_y_eff = (RealType)this->gravity_y;
                            RealType g_z_eff = (RealType)(this->stratified_params.enabled ? this->stratified_params.gravity_z : this->gravity_z);

                            bool solid_x_L = !is_interior_tile && is_solid_cell(gx - 1, gy, gz);
                            bool solid_x_R = !is_interior_tile && is_solid_cell(gx + 1, gy, gz);
                            bool is_confined_x = solid_x_L && solid_x_R;

                            bool solid_y_B = !is_interior_tile && is_solid_cell(gx, gy - 1, gz);
                            bool solid_y_T = !is_interior_tile && is_solid_cell(gx, gy + 1, gz);
                            bool is_confined_y = solid_y_B && solid_y_T;

                            bool solid_z_D = !is_interior_tile && is_solid_cell(gx, gy, gz - 1);
                            bool solid_z_U = !is_interior_tile && is_solid_cell(gx, gy, gz + 1);
                            bool is_confined_z = solid_z_D && solid_z_U;

                            CellState3DT<RealType, IsMultiMaterial> d_x, d_y, d_z;
                            if (is_confined_x || solid_x_L || solid_x_R) {
                                d_x.rho = 0; d_x.ux = 0; d_x.uy = 0; d_x.uz = 0; d_x.p = sC.rho * g_x_eff;
                                d_x.alpha1 = 0; d_x.alpha2 = 0; d_x.arho1 = 0; d_x.arho2 = 0;
                            } else {
                                d_x.rho = slope(sX_L.rho, sC.rho, sX_R.rho);
                                d_x.ux = slope(sX_L.ux, sC.ux, sX_R.ux);
                                d_x.uy = slope(sX_L.uy, sC.uy, sX_R.uy);
                                d_x.uz = slope(sX_L.uz, sC.uz, sX_R.uz);
                                d_x.p = slope(sX_L.p, sC.p, sX_R.p);
                                if constexpr (IsMultiMaterial) {
                                    d_x.alpha1 = slope(sX_L.alpha1, sC.alpha1, sX_R.alpha1);
                                    d_x.alpha2 = slope(sX_L.alpha2, sC.alpha2, sX_R.alpha2);
                                    d_x.arho1 = slope(sX_L.arho1, sC.arho1, sX_R.arho1);
                                    d_x.arho2 = slope(sX_L.arho2, sC.arho2, sX_R.arho2);
                                } else {
                                    d_x.alpha1 = 0; d_x.alpha2 = 0; d_x.arho1 = 0; d_x.arho2 = 0;
                                }
                            }

                            if (is_confined_y || solid_y_B || solid_y_T) {
                                d_y.rho = 0; d_y.ux = 0; d_y.uy = 0; d_y.uz = 0; d_y.p = sC.rho * g_y_eff;
                                d_y.alpha1 = 0; d_y.alpha2 = 0; d_y.arho1 = 0; d_y.arho2 = 0;
                            } else {
                                d_y.rho = slope(sY_B.rho, sC.rho, sY_T.rho);
                                d_y.ux = slope(sY_B.ux, sC.ux, sY_T.ux);
                                d_y.uy = slope(sY_B.uy, sC.uy, sY_T.uy);
                                d_y.uz = slope(sY_B.uz, sC.uz, sY_T.uz);
                                d_y.p = slope(sY_B.p, sC.p, sY_T.p);
                                if constexpr (IsMultiMaterial) {
                                    d_y.alpha1 = slope(sY_B.alpha1, sC.alpha1, sY_T.alpha1);
                                    d_y.alpha2 = slope(sY_B.alpha2, sC.alpha2, sY_T.alpha2);
                                    d_y.arho1 = slope(sY_B.arho1, sC.arho1, sY_T.arho1);
                                    d_y.arho2 = slope(sY_B.arho2, sC.arho2, sY_T.arho2);
                                } else {
                                    d_y.alpha1 = 0; d_y.alpha2 = 0; d_y.arho1 = 0; d_y.arho2 = 0;
                                }
                            }

                            if (is_confined_z || solid_z_D || solid_z_U) {
                                d_z.rho = 0; d_z.ux = 0; d_z.uy = 0; d_z.uz = 0; d_z.p = sC.rho * g_z_eff;
                                d_z.alpha1 = 0; d_z.alpha2 = 0; d_z.arho1 = 0; d_z.arho2 = 0;
                            } else {
                                d_z.rho = slope(sZ_D.rho, sC.rho, sZ_U.rho);
                                d_z.ux = slope(sZ_D.ux, sC.ux, sZ_U.ux);
                                d_z.uy = slope(sZ_D.uy, sC.uy, sZ_U.uy);
                                d_z.uz = slope(sZ_D.uz, sC.uz, sZ_U.uz);
                                d_z.p = slope(sZ_D.p, sC.p, sZ_U.p);
                                if (this->stratified_params.enabled) {
                                    const double z_D = this->zmin + ((double)(gz - 1) + 0.5) * this->cellSize;
                                    const double z_C = this->zmin + ((double)gz       + 0.5) * this->cellSize;
                                    const double z_U = this->zmin + ((double)(gz + 1) + 0.5) * this->cellSize;
                                    double aD = 0.0, aC = 0.0, aU = 0.0;
                                    if constexpr (IsMultiMaterial) {
                                        aD = (double)(sZ_D.alpha1 + sZ_D.alpha2);
                                        aC = (double)(sC.alpha1   + sC.alpha2);
                                        aU = (double)(sZ_U.alpha1 + sZ_U.alpha2);
                                    }
                                    const int zId_D = DetailTait64::classifyStratifiedZoneExact(this->stratified_params, z_D, z_dom_lo, z_dom_hi, aD, (double)sZ_D.rho);
                                    const int zId_C = DetailTait64::classifyStratifiedZoneExact(this->stratified_params, z_C, z_dom_lo, z_dom_hi, aC, (double)sC.rho);
                                    const int zId_U = DetailTait64::classifyStratifiedZoneExact(this->stratified_params, z_U, z_dom_lo, z_dom_hi, aU, (double)sZ_U.rho);
                                    if (zId_C >= 0 && zId_C <= 2 && zId_D >= 0 && zId_D <= 2 && zId_U >= 0 && zId_U <= 2) {
                                        double p0_D = 0.0, r0_D = 0.0, p0_C = 0.0, r0_C = 0.0, p0_U = 0.0, r0_U = 0.0;
                                        DetailTait64::evalStratifiedZoneRefExact(this->stratified_params, this->gravity_z, z_D, zId_D, p0_D, r0_D);
                                        DetailTait64::evalStratifiedZoneRefExact(this->stratified_params, this->gravity_z, z_C, zId_C, p0_C, r0_C);
                                        DetailTait64::evalStratifiedZoneRefExact(this->stratified_params, this->gravity_z, z_U, zId_U, p0_U, r0_U);
                                        if (zId_C == zId_D && zId_C == zId_U) {
                                            d_z.rho = slope((RealType)((double)sZ_D.rho - r0_D),
                                                            (RealType)((double)sC.rho   - r0_C),
                                                            (RealType)((double)sZ_U.rho - r0_U))
                                                      + (RealType)((r0_U - r0_D) * 0.5 * (double)invDx);
                                        } else {
                                            double p0_Cm = 0.0, r0_Cm = 0.0, p0_Cp = 0.0, r0_Cp = 0.0;
                                            DetailTait64::evalStratifiedZoneRefExact(this->stratified_params, this->gravity_z, z_C - 0.5 * this->cellSize, zId_C, p0_Cm, r0_Cm);
                                            DetailTait64::evalStratifiedZoneRefExact(this->stratified_params, this->gravity_z, z_C + 0.5 * this->cellSize, zId_C, p0_Cp, r0_Cp);
                                            d_z.rho = (RealType)((r0_Cp - r0_Cm) * (double)invDx);
                                        }
                                        d_z.p = slope((RealType)((double)sZ_D.p - p0_D),
                                                      (RealType)((double)sC.p   - p0_C),
                                                      (RealType)((double)sZ_U.p - p0_U))
                                                + sC.rho * g_z_eff;
                                    }
                                }
                                if constexpr (IsMultiMaterial) {
                                    d_z.alpha1 = slope(sZ_D.alpha1, sC.alpha1, sZ_U.alpha1);
                                    d_z.alpha2 = slope(sZ_D.alpha2, sC.alpha2, sZ_U.alpha2);
                                    d_z.arho1 = slope(sZ_D.arho1, sC.arho1, sZ_U.arho1);
                                    d_z.arho2 = slope(sZ_D.arho2, sC.arho2, sZ_U.arho2);
                                } else {
                                    d_z.alpha1 = 0; d_z.alpha2 = 0; d_z.arho1 = 0; d_z.arho2 = 0;
                                }
                            }
                            
                            CellState3DT<RealType, IsMultiMaterial> dW_dt_mid;
                            computeTimeDerivative<RealType, IsMultiMaterial>(sC, d_x, d_y, d_z, gamma_r, dW_dt_mid, g_x_eff, g_y_eff, g_z_eff);
                            
                            // states_pred contains the original state W^n because of the swap!
                            auto& s_orig = states_pred[t];
                            auto& dW_dt_orig = dW_dt_pool[t];
                            
                            s_int_tile.rho[idx] = std::max((RealType)1.0e-7, s_orig.rho[idx] + (RealType)dt * ((RealType)(1.0/6.0) * dW_dt_orig.rho[idx] + (RealType)(1.0/3.0) * dW_dt_mid.rho));
                            s_int_tile.ux[idx] = s_orig.ux[idx] + (RealType)dt * ((RealType)(1.0/6.0) * dW_dt_orig.ux[idx] + (RealType)(1.0/3.0) * dW_dt_mid.ux);
                            s_int_tile.uy[idx] = s_orig.uy[idx] + (RealType)dt * ((RealType)(1.0/6.0) * dW_dt_orig.uy[idx] + (RealType)(1.0/3.0) * dW_dt_mid.uy);
                            s_int_tile.uz[idx] = s_orig.uz[idx] + (RealType)dt * ((RealType)(1.0/6.0) * dW_dt_orig.uz[idx] + (RealType)(1.0/3.0) * dW_dt_mid.uz);
                            s_int_tile.p[idx] = s_orig.p[idx] + (RealType)dt * ((RealType)(1.0/6.0) * dW_dt_orig.p[idx] + (RealType)(1.0/3.0) * dW_dt_mid.p);
                            if constexpr (IsMultiMaterial) {
                                s_int_tile.alpha1[idx] = std::clamp(s_orig.alpha1[idx] + (RealType)dt * ((RealType)(1.0/6.0) * dW_dt_orig.alpha1[idx] + (RealType)(1.0/3.0) * dW_dt_mid.alpha1), (RealType)0.0, (RealType)1.0);
                                s_int_tile.alpha2[idx] = std::clamp(s_orig.alpha2[idx] + (RealType)dt * ((RealType)(1.0/6.0) * dW_dt_orig.alpha2[idx] + (RealType)(1.0/3.0) * dW_dt_mid.alpha2), (RealType)0.0, (RealType)1.0 - s_int_tile.alpha1[idx]);
                                s_int_tile.arho1[idx] = std::clamp(s_orig.arho1[idx] + (RealType)dt * ((RealType)(1.0/6.0) * dW_dt_orig.arho1[idx] + (RealType)(1.0/3.0) * dW_dt_mid.arho1), (RealType)0.0, s_int_tile.rho[idx]);
                                s_int_tile.arho2[idx] = std::clamp(s_orig.arho2[idx] + (RealType)dt * ((RealType)(1.0/6.0) * dW_dt_orig.arho2[idx] + (RealType)(1.0/3.0) * dW_dt_mid.arho2), (RealType)0.0, s_int_tile.rho[idx] - s_int_tile.arho1[idx]);
                            }
                        }
                    }
                }
            }
            
            // Swap states_pool (currently W^{n+1/2}) and states_pred (currently W^n),
            // then copy states_int (W_{int}) into states_pred so states_pool=W^n and states_pred=W_{int}.
            std::swap(states_pool, states_pred);
            #pragma omp parallel for schedule(static)
            for (int a = 0; a < n_active; ++a) {
                int tile_idx = active_tile_indices[a];
                const auto& src = states_int[tile_idx];
                auto& dst = states_pred[tile_idx];
                for (int c = 0; c < TILE_SIZE_3D * TILE_SIZE_3D * TILE_SIZE_3D; ++c) {
                    dst.rho[c] = src.rho[c];
                    dst.ux[c]  = src.ux[c];
                    dst.uy[c]  = src.uy[c];
                    dst.uz[c]  = src.uz[c];
                    dst.p[c]   = src.p[c];
                    if constexpr (IsMultiMaterial) {
                        dst.alpha1[c] = src.alpha1[c];
                        dst.alpha2[c] = src.alpha2[c];
                        dst.arho1[c]  = src.arho1[c];
                        dst.arho2[c]  = src.arho2[c];
                    }
                }
            }
        }
        
        std::swap(states_pool, states_pred);
        computeFluxes(dt, U_pool);
        std::swap(states_pool, states_pred);
    }

    if constexpr (IsMultiMaterial) {
        applyProgrammedBurn(dt);
    }

    if (this->gravity_x != 0.0 || this->gravity_y != 0.0 || this->gravity_z != 0.0) {
        RealType gx = (RealType)this->gravity_x;
        RealType gy = (RealType)this->gravity_y;
        RealType gz = (RealType)this->gravity_z;
        RealType dt_r = (RealType)dt;
        int n_act = (int)active_tile_indices.size();
        const int G_grav = patch_ghost_margin;
        #pragma omp parallel for schedule(guided)
        for (int a = 0; a < n_act; ++a) {
            int t = active_tile_indices[a];
            int tx_g = t % n_tiles_x;
            int ty_g = (t / n_tiles_x) % n_tiles_y;
            int tz_g = t / (n_tiles_x * n_tiles_y);
            auto& u = U_pool[t];
            for (int i = 0; i < TILE_CELLS_3D; ++i) {
                if (G_grav > 0) {
                    int gx_c = tx_g * 8 + (i & 7);
                    int gy_c = ty_g * 8 + ((i >> 3) & 7);
                    int gz_c = tz_g * 8 + (i >> 6);
                    if (gx_c < G_grav || gx_c >= nx - G_grav ||
                        gy_c < G_grav || gy_c >= ny - G_grav ||
                        gz_c < G_grav || gz_c >= nz - G_grav) continue;
                }
                u.rhoux[i] += dt_r * u.rho[i] * gx;
                u.rhouy[i] += dt_r * u.rho[i] * gy;
                u.rhouz[i] += dt_r * u.rho[i] * gz;
                u.E[i]     += dt_r * (u.rhoux[i] * gx + u.rhouy[i] * gy + u.rhouz[i] * gz);
            }
        }
    }

    updatePrimitiveFromConservative();
    applyBC();

    int n_active = (int)active_tile_indices.size();
    const int G_pk = patch_ghost_margin;
    #pragma omp parallel for schedule(guided)
    for (int a = 0; a < n_active; ++a) {
        int t = active_tile_indices[a];
        int tx_p = t % n_tiles_x;
        int ty_p = (t / n_tiles_x) % n_tiles_y;
        int tz_p = t / (n_tiles_x * n_tiles_y);
        auto& tile = states_pool[t];
        for (int i = 0; i < TILE_CELLS_3D; ++i) {
            if (G_pk > 0) {
                int gx_c = tx_p * 8 + (i & 7);
                int gy_c = ty_p * 8 + ((i >> 3) & 7);
                int gz_c = tz_p * 8 + (i >> 6);
                if (gx_c < G_pk || gx_c >= nx - G_pk ||
                    gy_c < G_pk || gy_c >= ny - G_pk ||
                    gz_c < G_pk || gz_c >= nz - G_pk) continue;
            }
            RealType op = tile.p[i] - (RealType)ambient_p;
            if (op < (RealType)0.0) op = (RealType)0.0;
            if (op > tile.peak_overpressure[i]) {
                tile.peak_overpressure[i] = op;
            }
            tile.peak_impulse[i] += op * (RealType)dt;
        }
    }


    currentTime += dt;
    updateActiveRegions();
}

template <typename RealType, bool IsMultiMaterial>
void CFDSolver3DImpl<RealType, IsMultiMaterial>::applyBC() {
    // Outer boundary conditions are handled dynamically in sample_func across ghost stencils.
}


template <typename RealType, bool IsMultiMaterial>
double CFDSolver3DImpl<RealType, IsMultiMaterial>::computeStepSize(double cfl) const {
    int n_active = (int)active_tile_indices.size();
    if (n_active == 0) return 1e-6;
    RealType max_s = (RealType)1e-6;
    const int G = patch_ghost_margin;

    #pragma omp parallel for reduction(max:max_s) schedule(guided)
    for (int a = 0; a < n_active; ++a) {
        int t = active_tile_indices[a];
        int tx = t % n_tiles_x;
        int ty = (t / n_tiles_x) % n_tiles_y;
        int tz = t / (n_tiles_x * n_tiles_y);
        const auto& tile = states_pool[t];
        for (int i = 0; i < TILE_CELLS_3D; ++i) {
            if (G > 0 || !covered_cells_mask.empty()) {
                int gx = tx * 8 + (i & 7);
                int gy = ty * 8 + ((i >> 3) & 7);
                int gz = tz * 8 + (i >> 6);
                if (gx < G || gx >= nx - G || gy < G || gy >= ny - G || gz < G || gz >= nz - G) continue;
                if (!covered_cells_mask.empty() && covered_cells_mask[static_cast<size_t>(t) * TILE_CELLS_3D + i]) continue;
            }
            if (!geom_pool.empty() && geom_pool[t].cells[i].is_boundary) continue;
            using std::abs;
            using std::sqrt;
            using std::max;
            RealType c;
            if (this->is_water_tait_val) {
                CellState3D<IsMultiMaterial> s_tmp{};
                s_tmp.ux = tile.ux[i]; s_tmp.uy = tile.uy[i]; s_tmp.uz = tile.uz[i]; s_tmp.p = tile.p[i]; s_tmp.rho = tile.rho[i];
                c = (RealType)getSoundSpeed3D<IsMultiMaterial>((double)tile.p[i], (double)tile.rho[i], s_tmp, (double)gamma, currentMaterials.products, currentMaterials.unreacted, true, &this->tait_water_params);
            } else if constexpr (IsMultiMaterial) {
                c = MultiMat::getMixtureSoundSpeed(tile.p[i], tile.rho[i], tile.alpha1[i], tile.alpha2[i], tile.arho1[i], tile.arho2[i], (RealType)gamma, currentMaterials.products, currentMaterials.unreacted);
                RealType a2 = tile.alpha2[i];
                RealType ar2 = tile.arho2[i];
                if (a2 > (RealType)1e-4 && ar2 > (RealType)10.0 && currentMaterials.det_vel > 0.0) {
                    c = max(c, (RealType)currentMaterials.det_vel);
                }
            } else {
                c = sqrt((RealType)gamma * tile.p[i] / max((RealType)1e-6, tile.rho[i]));
            }
            if (std::isnan(c) || std::isinf(c) || c < (RealType)0.0) c = (RealType)1482.0;
            RealType s = abs(tile.ux[i]) + abs(tile.uy[i]) + abs(tile.uz[i]) + (RealType)3.0 * c;
            if (s > max_s) {
                max_s = s;
            }
        }
    }
    double max_s_d = (double)max_s;
    if (std::isnan(max_s_d) || std::isinf(max_s_d) || max_s_d <= 0.0) {
        max_s_d = 1e-6;
    }
    max_s_d = std::clamp(max_s_d, 1e-6, 1e9);
    double dt = cfl * cellSize / max_s_d;
    return std::max(1.0e-11, dt);
}

template <typename RealType, bool IsMultiMaterial>
std::vector<float> CFDSolver3DImpl<RealType, IsMultiMaterial>::sampleGauge(const Gauge3D& gauge) const {

    int gx = std::clamp((int)((gauge.x - xmin) / cellSize), 0, nx - 1);
    int gy = std::clamp((int)((gauge.y - ymin) / cellSize), 0, ny - 1);
    int gz = std::clamp((int)((gauge.z - zmin) / cellSize), 0, nz - 1);

    if (!geom_pool.empty()) {
        auto is_solid = [&](int x, int y, int z) -> bool {
            if (x < 0 || x >= nx || y < 0 || y >= ny || z < 0 || z >= nz) return false;
            int t = (x >> 3) + (y >> 3) * n_tiles_x + (z >> 3) * n_tiles_x * n_tiles_y;
            int c = (x & 7) + ((y & 7) << 3) + ((z & 7) << 6);
            if (t >= 0 && t < (int)geom_pool.size()) {
                return geom_pool[t].cells[c].is_boundary != 0;
            }
            return false;
        };

        if (is_solid(gx, gy, gz)) {
            int best_x = gx, best_y = gy, best_z = gz;
            float best_dist_sq = 1e9f;
            for (int r = 1; r <= 3; ++r) {
                for (int dz = -r; dz <= r; ++dz) {
                    for (int dy = -r; dy <= r; ++dy) {
                        for (int dx = -r; dx <= r; ++dx) {
                            if (dx == 0 && dy == 0 && dz == 0) continue;
                            int cx = gx + dx, cy = gy + dy, cz = gz + dz;
                            if (cx < 0 || cx >= nx || cy < 0 || cy >= ny || cz < 0 || cz >= nz) continue;
                            if (!is_solid(cx, cy, cz)) {
                                float dist_sq = (float)(dx * dx + dy * dy + dz * dz);
                                if (dist_sq < best_dist_sq) {
                                    best_dist_sq = dist_sq;
                                    best_x = cx; best_y = cy; best_z = cz;
                                }
                            }
                        }
                    }
                }
                if (best_dist_sq < 1e8f) break;
            }
            gx = best_x; gy = best_y; gz = best_z;
        }
    }

    auto s = sampleState(gx, gy, gz);
    std::vector<float> vals(7, 0.0f);
    vals[0] = (float)s.p; vals[1] = (float)s.rho;
    vals[2] = (float)std::sqrt(s.ux*s.ux + s.uy*s.uy + s.uz*s.uz);
    vals[3] = (float)(s.E / std::max(s.rho, 1e-6));
    if constexpr (IsMultiMaterial) { vals[4] = (float)s.alpha1; vals[5] = (float)s.alpha2; vals[6] = (float)(1.0 - s.alpha1 - s.alpha2); }
    else { vals[6] = 1.0f; }
    return vals;
}

template <typename RealType, bool IsMultiMaterial>
std::vector<float> CFDSolver3DImpl<RealType, IsMultiMaterial>::getCellValues(int gx, int gy, int gz) const {
    auto s = sampleState(gx, gy, gz);
    std::vector<float> vals(10, 0.0f);
    vals[0] = (float)s.p; vals[1] = (float)s.rho;
    vals[2] = (float)std::sqrt(s.ux*s.ux + s.uy*s.uy + s.uz*s.uz);
    vals[3] = (float)(s.E / std::max(s.rho, 1e-6));
    if constexpr (IsMultiMaterial) { vals[4] = (float)s.alpha1; vals[5] = (float)s.alpha2; vals[6] = (float)(1.0 - s.alpha1 - s.alpha2); }
    else { vals[6] = 1.0f; }

    if (!geom_pool.empty()) {
        int t = (gx >> 3) + (gy >> 3) * n_tiles_x + (gz >> 3) * n_tiles_x * n_tiles_y;
        int c = (gx & 7) + (gy & 7) * 8 + (gz & 7) * 64;
        vals[7] = geom_pool[t].cells[c].is_boundary ? 1.0f : 0.0f;
    }
    vals[8] = (float)s.peak_overpressure;
    vals[9] = (float)s.peak_impulse;
    return vals;
}

template <typename RealType, bool IsMultiMaterial>
std::vector<float> CFDSolver3DImpl<RealType, IsMultiMaterial>::extractSlice(const Slice3D& slice) const {
    std::vector<float> data;
    std::string qty = (slice.quantities.empty()) ? "pressure" : slice.quantities[0];
    std::transform(qty.begin(), qty.end(), qty.begin(), [](unsigned char c) { return std::tolower(c); });
    int stride = slice.stride > 0 ? slice.stride : 1;

    auto is_solid = [&](int cx, int cy, int cz) {
        if (geom_pool.empty()) return false;
        if (cx < 0 || cx >= nx || cy < 0 || cy >= ny || cz < 0 || cz >= nz) return false;
        int t = (cx >> 3) + (cy >> 3) * n_tiles_x + (cz >> 3) * n_tiles_x * n_tiles_y;
        int c = (cx & 7) + (cy & 7) * 8 + (cz & 7) * 64;
        return geom_pool[t].cells[c].is_boundary != 0;
    };

    auto getVal = [&](const CellState3D<IsMultiMaterial>& s, int gx_c, int gy_c, int gz_c) -> float {
        if (qty == "solid" || qty == "solid_cells") {
            return is_solid(gx_c, gy_c, gz_c) ? 1.0f : 0.0f;
        }
        if (qty == "density" || qty == "rho") return (float)s.rho;
        if (qty == "velocity" || qty == "speed") return (float)std::sqrt(s.ux*s.ux + s.uy*s.uy + s.uz*s.uz);
        if (qty == "energy" || qty == "internal_energy") return (float)(s.E / std::max(s.rho, 1e-6));
        if (qty == "species1" || qty == "alpha1" || qty == "species_1" || qty == "species" || qty == "products" || qty == "detonation_products" || qty == "detonation" || qty == "reacted" || qty == "reacted_gas" || qty == "he_products" || qty == "alpha_1") return (float)s.alpha1;
        if (qty == "species2" || qty == "alpha2" || qty == "species_2" || qty == "unreacted" || qty == "unreacted_solid" || qty == "solid_he" || qty == "solid_explosive" || qty == "he_solid" || qty == "alpha_2") return (float)s.alpha2;
        if (qty == "species3" || qty == "species_3" || qty == "air" || qty == "ambient_air" || qty == "alpha3" || qty == "alpha_3") {
            if (this->stratified_params.enabled) {
                double z_c = (double)this->zmin + ((double)gz_c + 0.5) * (double)this->cellSize;
                if (z_c <= (double)this->stratified_params.water_surface_z || s.rho >= (RealType)300.0) {
                    return 0.0f;
                }
                return (float)std::max<double>(0.0, 1.0 - (double)s.alpha1 - (double)s.alpha2);
            }
            if (this->is_water_tait_val && s.rho >= (RealType)300.0) {
                return 0.0f;
            }
            return (float)std::max<double>(0.0, 1.0 - (double)s.alpha1 - (double)s.alpha2);
        }
        if (qty == "overpressure" || qty == "peak_overpressure") return (float)s.peak_overpressure;
        if (qty == "impulse" || qty == "peak_impulse") return (float)s.peak_impulse;
        if (qty == "materials" || qty == "material" || qty == "phase") {
            if (is_solid(gx_c, gy_c, gz_c)) return 5.0f; // FEM Solid / Obstacle
            double z_c = (double)this->zmin + ((double)gz_c + 0.5) * (double)this->cellSize;
            if constexpr (IsMultiMaterial) {
                if (s.alpha2 >= 0.5f || (s.alpha2 >= 0.05f && s.alpha2 >= s.alpha1)) return 3.0f; // Solid HE
                if (s.alpha1 >= 0.02f || (s.rho > 0.0f && s.arho1 / s.rho >= 0.02f)) return 4.0f; // Detonation products
            }
            if (this->stratified_params.enabled) {
                if (s.rho > 1600.0 || (z_c <= (double)this->stratified_params.seabed_surface_z && s.rho > 500.0)) return 2.0f; // Seabed Soil
                if (z_c <= (double)this->stratified_params.water_surface_z) {
                    if constexpr (IsMultiMaterial) {
                        if (s.alpha1 > 0.02f && s.rho < 100.0f) return 0.0f; // Gas cavity
                    }
                    return 1.0f; // Water
                }
            }
            if (s.rho >= 300.0) return 1.0f; // Water splash
            return 0.0f; // Air
        }
        if (qty == "water" || qty == "phase_water") {
            if (is_solid(gx_c, gy_c, gz_c)) return 0.0f;
            double z_c = (double)this->zmin + ((double)gz_c + 0.5) * (double)this->cellSize;
            if (this->stratified_params.enabled) {
                if (s.rho > 1600.0 || z_c <= (double)this->stratified_params.seabed_surface_z) return 0.0f;
                if (z_c <= (double)this->stratified_params.water_surface_z) {
                    if constexpr (IsMultiMaterial) {
                        if (s.alpha1 > 0.02f && s.rho < 100.0f) return 0.0f;
                    }
                    return 1.0f;
                }
            }
            return (s.rho >= 300.0 && s.rho <= 1600.0) ? 1.0f : 0.0f;
        }
        if (qty == "soil" || qty == "phase_soil" || qty == "sediment") {
            if (is_solid(gx_c, gy_c, gz_c)) return 0.0f;
            return (s.rho > 1600.0) ? 1.0f : 0.0f;
        }
        if (qty == "temperature" || qty == "temp" || qty == "T") {
            RealType ke = (RealType)0.5 * s.rho * (s.ux * s.ux + s.uy * s.uy + s.uz * s.uz);
            RealType e_int = (s.E - ke) / std::max((RealType)s.rho, (RealType)1e-6);
            if (this->stratified_params.enabled) {
                double z_c = (double)this->zmin + ((double)gz_c + 0.5) * (double)this->cellSize;
                RealType a_he = (RealType)0.0;
                if constexpr (IsMultiMaterial) a_he = s.alpha1 + s.alpha2;
                if (s.rho > (RealType)1600.0 || (z_c <= (double)this->stratified_params.seabed_surface_z && s.rho > (RealType)500.0)) {
                    return (float)this->stratified_params.soil_temperature;
                }
                if (z_c <= (double)this->stratified_params.water_surface_z && !(a_he > (RealType)0.02 && s.rho < (RealType)100.0)) {
                    return (float)this->stratified_params.water_temperature;
                }
                if constexpr (IsMultiMaterial) {
                    if (s.alpha1 >= (RealType)0.02) {
                        return (float)std::max((RealType)200.0, e_int / (RealType)1000.0);
                    }
                }
                return (float)std::max((RealType)200.0, e_int / (RealType)718.0);
            }
            if (this->is_water_tait_val) {
                return (float)288.15;
            }
            RealType c_v = (RealType)718.0;
            return (float)std::max((RealType)200.0, e_int / c_v);
        }
        if (qty == "afterburn_rate" || qty == "ab_rate" || qty == "combustion_rate") {
            if constexpr (!IsMultiMaterial) return 0.0f;
            else {
                if (!currentMaterials.afterburn.enabled || currentMaterials.afterburn.ambient_o2_fraction <= 0.0) return 0.0f;
                RealType ke = (RealType)0.5 * (RealType)s.rho * ((RealType)s.ux * (RealType)s.ux + (RealType)s.uy * (RealType)s.uy + (RealType)s.uz * (RealType)s.uz);
                RealType e_int = ((RealType)s.E - ke) / std::max((RealType)s.rho, (RealType)1e-6);
                if (e_int / (RealType)718.0 < (RealType)currentMaterials.afterburn.T_ign) return 0.0f;
                RealType arho0 = std::max((RealType)0.0, (RealType)(s.rho - s.arho1 - s.arho2));
                RealType rho_fuel = (RealType)currentMaterials.afterburn.f_fuel * (RealType)s.arho1;
                RealType rho_O2 = (RealType)currentMaterials.afterburn.ambient_o2_fraction * arho0;
                RealType tau_exp = (currentMaterials.afterburn.tau_expansion > (RealType)1e-4) ? (RealType)currentMaterials.afterburn.tau_expansion : (RealType)0.0;
                if (tau_exp <= (RealType)0.0) {
                    if (charge_radius > (RealType)1e-4) {
                        RealType Q_scale = (currentMaterials.afterburn.Q_ab > (RealType)1e5) ? (RealType)currentMaterials.afterburn.Q_ab : (RealType)4.29e6;
                        RealType rho_exp = (s.rho > (RealType)100.0) ? (RealType)s.rho : (RealType)1630.0;
                        constexpr RealType P_amb = (RealType)101325.0;
                        constexpr RealType c_amb = (RealType)340.0;
                        constexpr RealType k_fireball = (RealType)0.16;
                        RealType sedov_ratio = std::pow((RealType)(4.0 / 3.0 * M_PI) * rho_exp * Q_scale / P_amb, (RealType)(1.0 / 3.0));
                        tau_exp = (k_fireball * sedov_ratio * (RealType)charge_radius) / c_amb;
                    } else {
                        tau_exp = (RealType)0.005;
                    }
                }
                RealType k_mix = (RealType)1.0 / std::max(tau_exp, (RealType)1e-5);
                RealType f_fuel_safe = std::max((RealType)currentMaterials.afterburn.f_fuel, (RealType)0.01);
                RealType r_fuel = k_mix * std::min(rho_fuel, (RealType)(rho_O2 / (RealType)currentMaterials.afterburn.s_ratio));
                RealType r_expl = r_fuel / f_fuel_safe;
                return (float)(r_expl * (RealType)currentMaterials.afterburn.Q_ab);
            }
        }
        if (qty == "fuel_density" || qty == "fuel_rho" || qty == "rho_fuel") {
            if constexpr (!IsMultiMaterial) return 0.0f;
            else {
                RealType rho_fuel = (RealType)currentMaterials.afterburn.f_fuel * (RealType)s.arho1;
                return (float)std::max((RealType)0.0, rho_fuel);
            }
        }
        return (float)s.p;
    };

    if (slice.axis == "obstacles") {
        data.resize(obstacle_faces.size(), 0.0f);
        for (size_t f = 0; f < obstacle_faces.size(); ++f) {
            const auto& face = obstacle_faces[f];
            data[f] = getVal(sampleState(face.gx_fluid, face.gy_fluid, face.gz_fluid), face.gx_fluid, face.gy_fluid, face.gz_fluid);
        }
        return data;
    }

    if (slice.axis == "volume") {
        int factor = 1;
        int i_start = slice.roi_enabled ? slice.roi_i_start : 0;
        int j_start = slice.roi_enabled ? slice.roi_j_start : 0;
        int k_start = slice.roi_enabled ? slice.roi_k_start : 0;
        int i_end   = slice.roi_enabled ? slice.roi_i_end   : nx;
        int j_end   = slice.roi_enabled ? slice.roi_j_end   : ny;
        int k_end   = slice.roi_enabled ? slice.roi_k_end   : nz;

        int out_nx = ((i_end - i_start + stride - 1) / stride) * factor;
        int out_ny = ((j_end - j_start + stride - 1) / stride) * factor;
        int out_nz = ((k_end - k_start + stride - 1) / stride) * factor;
        data.resize((size_t)out_nx * out_ny * out_nz);

        #pragma omp parallel for collapse(3)
        for (int gz = 0; gz < out_nz; ++gz) {
            for (int gy = 0; gy < out_ny; ++gy) {
                for (int gx = 0; gx < out_nx; ++gx) {
                    int base_gx = std::clamp(i_start + (gx * stride) / factor, 0, nx - 1);
                    int base_gy = std::clamp(j_start + (gy * stride) / factor, 0, ny - 1);
                    int base_gz = std::clamp(k_start + (gz * stride) / factor, 0, nz - 1);

                    data[(size_t)gx + (size_t)gy * out_nx + (size_t)gz * out_nx * out_ny] = getVal(sampleState(base_gx, base_gy, base_gz), base_gx, base_gy, base_gz);
                }
            }
        }
        return data;
    }

    int scale = 1;
    int axis = (slice.axis == "xy" ? 0 : (slice.axis == "xz" ? 1 : 2));
    int base_w = 0, base_h = 0;
    if (axis == 0) { base_w = (nx + stride - 1) / stride; base_h = (ny + stride - 1) / stride; }
    else if (axis == 1) { base_w = (nx + stride - 1) / stride; base_h = (nz + stride - 1) / stride; }
    else { base_w = (ny + stride - 1) / stride; base_h = (nz + stride - 1) / stride; }

    int w = base_w * scale;
    int h = base_h * scale;

    data.resize(w * h, 0.0f);

    for (int j = 0; j < h; ++j) {
        for (int i = 0; i < w; ++i) {
            int gxc = (i / scale) * stride;
            int gyc = (j / scale) * stride;
            int gzc = (j / scale) * stride;

            if (axis == 0) {
                int gz = std::clamp((int)((slice.offset - zmin) / cellSize), 0, nz - 1);
                data[i + j * w] = getVal(sampleState(gxc, gyc, gz), gxc, gyc, gz);
            } else if (axis == 1) {
                int gy = std::clamp((int)((slice.offset - ymin) / cellSize), 0, ny - 1);
                data[i + j * w] = getVal(sampleState(gxc, gy, gzc), gxc, gy, gzc);
            } else {
                int gx = std::clamp((int)((slice.offset - xmin) / cellSize), 0, nx - 1);
                data[i + j * w] = getVal(sampleState(gx, gxc, gzc), gx, gxc, gzc);
            }
        }
    }
    return data;
}

template <typename RealType, bool IsMultiMaterial>
std::vector<SlicePayload3D> CFDSolver3DImpl<RealType, IsMultiMaterial>::extractAllSlices(const Slice3D& slice) const {
    std::vector<SlicePayload3D> results;

    // 1. Parent slice
    SlicePayload3D parent_sp;
    parent_sp.axis = slice.axis;
    parent_sp.offset = slice.offset;
    parent_sp.stride = slice.stride;
    parent_sp.level = 0;
    parent_sp.xmin = xmin; parent_sp.xmax = xmin + nx * cellSize;
    parent_sp.ymin = ymin; parent_sp.ymax = ymin + ny * cellSize;
    parent_sp.zmin = zmin; parent_sp.zmax = zmin + nz * cellSize;

    int base_w = 0, base_h = 0, depth = 1;
    getSliceDimensions(slice, base_w, base_h, depth);
    parent_sp.w = base_w;
    parent_sp.h = base_h;
    parent_sp.data = extractSlice(slice);

    results.push_back(std::move(parent_sp));
    return results;
}

template <typename RealType, bool IsMultiMaterial>
void CFDSolver3DImpl<RealType, IsMultiMaterial>::sampleSurfacePoints(
    const std::vector<Point3D>& points,
    const std::vector<std::string>& quantities,
    double dom_xmin, double dom_xmax,
    double dom_ymin, double dom_ymax,
    double dom_zmin, double dom_zmax,
    float outside_val,
    std::vector<std::vector<float>>& out_quantities
) const {
    size_t num_points = points.size();
    size_t num_qtys = quantities.size();
    out_quantities.resize(num_qtys);
    for (size_t q = 0; q < num_qtys; ++q) {
        out_quantities[q].resize(num_points, outside_val);
    }
    if (num_points == 0 || num_qtys == 0) return;

    std::vector<std::string> lowered_quantities(num_qtys);
    for (size_t q = 0; q < num_qtys; ++q) {
        lowered_quantities[q] = quantities[q];
        std::transform(lowered_quantities[q].begin(), lowered_quantities[q].end(), lowered_quantities[q].begin(), [](unsigned char c) { return std::tolower(c); });
    }

    const double tol = 1e-4 * cellSize;

    auto is_solid = [&](int cx, int cy, int cz) {
        if (geom_pool.empty()) return false;
        if (cx < 0 || cx >= nx || cy < 0 || cy >= ny || cz < 0 || cz >= nz) return false;
        int t = (cx >> 3) + (cy >> 3) * n_tiles_x + (cz >> 3) * n_tiles_x * n_tiles_y;
        int c = (cx & 7) + (cy & 7) * 8 + (cz & 7) * 64;
        return geom_pool[t].cells[c].is_boundary != 0;
    };

    auto getVal = [&](const CellState3D<IsMultiMaterial>& s, int gx_c, int gy_c, int gz_c, const std::string& qty) -> float {
        if (qty == "solid" || qty == "solid_cells") {
            return is_solid(gx_c, gy_c, gz_c) ? 1.0f : 0.0f;
        }
        if (qty == "density" || qty == "rho") return (float)s.rho;
        if (qty == "velocity" || qty == "speed") return (float)std::sqrt(s.ux*s.ux + s.uy*s.uy + s.uz*s.uz);
        if (qty == "energy" || qty == "internal_energy") return (float)(s.E / std::max(s.rho, 1e-6));
        if (qty == "species1" || qty == "alpha1" || qty == "reacted" || qty == "reacted_gas") return (float)s.alpha1;
        if (qty == "species2" || qty == "alpha2" || qty == "unreacted" || qty == "unreacted_solid") return (float)s.alpha2;
        if (qty == "species3" || qty == "species_3" || qty == "air" || qty == "ambient_air" || qty == "alpha3" || qty == "alpha_3") {
            if (this->stratified_params.enabled) {
                double z_c = (double)this->zmin + ((double)gz_c + 0.5) * (double)this->cellSize;
                if (z_c <= (double)this->stratified_params.water_surface_z || s.rho >= (RealType)300.0) {
                    return 0.0f;
                }
                return (float)std::max<double>(0.0, 1.0 - (double)s.alpha1 - (double)s.alpha2);
            }
            if (this->is_water_tait_val && s.rho >= (RealType)300.0) {
                return 0.0f;
            }
            return (float)std::max<double>(0.0, 1.0 - (double)s.alpha1 - (double)s.alpha2);
        }
        if (qty == "overpressure" || qty == "peak_overpressure") return (float)s.peak_overpressure;
        if (qty == "impulse" || qty == "peak_impulse") return (float)s.peak_impulse;
        if (qty == "materials" || qty == "material" || qty == "phase") {
            if (is_solid(gx_c, gy_c, gz_c)) return 5.0f; // FEM Solid / Obstacle
            double z_c = (double)this->zmin + ((double)gz_c + 0.5) * (double)this->cellSize;
            if constexpr (IsMultiMaterial) {
                if (s.alpha2 >= 0.5f || (s.alpha2 >= 0.05f && s.alpha2 >= s.alpha1)) return 3.0f; // Solid HE
                if (s.alpha1 >= 0.02f || (s.rho > 0.0f && s.arho1 / s.rho >= 0.02f)) return 4.0f; // Detonation products
            }
            if (this->stratified_params.enabled) {
                if (s.rho > 1600.0 || (z_c <= (double)this->stratified_params.seabed_surface_z && s.rho > 500.0)) return 2.0f; // Seabed Soil
                if (z_c <= (double)this->stratified_params.water_surface_z) {
                    if constexpr (IsMultiMaterial) {
                        if (s.alpha1 > 0.02f && s.rho < 100.0f) return 0.0f; // Gas cavity
                    }
                    return 1.0f; // Water
                }
            }
            if (s.rho >= 300.0) return 1.0f; // Water splash
            return 0.0f; // Air
        }
        if (qty == "temperature" || qty == "temp" || qty == "T") {
            RealType ke = (RealType)0.5 * s.rho * (s.ux * s.ux + s.uy * s.uy + s.uz * s.uz);
            RealType e_int = (s.E - ke) / std::max((RealType)s.rho, (RealType)1e-6);
            if (this->stratified_params.enabled) {
                double z_c = (double)this->zmin + ((double)gz_c + 0.5) * (double)this->cellSize;
                RealType a_he = (RealType)0.0;
                if constexpr (IsMultiMaterial) a_he = s.alpha1 + s.alpha2;
                if (s.rho > (RealType)1600.0 || (z_c <= (double)this->stratified_params.seabed_surface_z && s.rho > (RealType)500.0)) {
                    return (float)this->stratified_params.soil_temperature;
                }
                if (z_c <= (double)this->stratified_params.water_surface_z && !(a_he > (RealType)0.02 && s.rho < (RealType)100.0)) {
                    return (float)this->stratified_params.water_temperature;
                }
                if constexpr (IsMultiMaterial) {
                    if (s.alpha1 >= (RealType)0.02) {
                        return (float)std::max((RealType)200.0, e_int / (RealType)1000.0);
                    }
                }
                return (float)std::max((RealType)200.0, e_int / (RealType)718.0);
            }
            if (this->is_water_tait_val) {
                return (float)288.15;
            }
            RealType c_v = (RealType)718.0;
            return (float)std::max((RealType)200.0, e_int / c_v);
        }
        return (float)s.p;
    };

#ifdef _OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (size_t i = 0; i < num_points; ++i) {
        const auto& pt = points[i];
        if (pt.x < dom_xmin - tol || pt.x > dom_xmax + tol ||
            pt.y < dom_ymin - tol || pt.y > dom_ymax + tol ||
            pt.z < dom_zmin - tol || pt.z > dom_zmax + tol) {
            continue; // already initialized to outside_val
        }

        int gx = std::clamp((int)std::floor((pt.x - xmin) / cellSize), 0, nx - 1);
        int gy = std::clamp((int)std::floor((pt.y - ymin) / cellSize), 0, ny - 1);
        int gz = std::clamp((int)std::floor((pt.z - zmin) / cellSize), 0, nz - 1);

        int orig_gx = gx, orig_gy = gy, orig_gz = gz;
        bool point_is_solid = is_solid(orig_gx, orig_gy, orig_gz);

        if (point_is_solid) {
            double best_dist2 = 1e30;
            int best_gx = gx, best_gy = gy, best_gz = gz;
            bool found = false;

            // Search radius 1 (26 neighbors)
            for (int dz = -1; dz <= 1; ++dz) {
                int cz = gz + dz;
                if (cz < 0 || cz >= nz) continue;
                for (int dy = -1; dy <= 1; ++dy) {
                    int cy = gy + dy;
                    if (cy < 0 || cy >= ny) continue;
                    for (int dx_ = -1; dx_ <= 1; ++dx_) {
                        if (dx_ == 0 && dy == 0 && dz == 0) continue;
                        int cx = gx + dx_;
                        if (cx < 0 || cx >= nx) continue;

                        if (!is_solid(cx, cy, cz)) {
                            double ccx = xmin + (cx + 0.5) * cellSize;
                            double ccy = ymin + (cy + 0.5) * cellSize;
                            double ccz = zmin + (cz + 0.5) * cellSize;
                            double dist2 = (pt.x - ccx)*(pt.x - ccx) + (pt.y - ccy)*(pt.y - ccy) + (pt.z - ccz)*(pt.z - ccz);
                            if (dist2 < best_dist2) {
                                best_dist2 = dist2;
                                best_gx = cx; best_gy = cy; best_gz = cz;
                                found = true;
                            }
                        }
                    }
                }
            }

            // Search radius 2 if entirely surrounded in radius 1
            if (!found) {
                for (int dz = -2; dz <= 2; ++dz) {
                    int cz = gz + dz;
                    if (cz < 0 || cz >= nz) continue;
                    for (int dy = -2; dy <= 2; ++dy) {
                        int cy = gy + dy;
                        if (cy < 0 || cy >= ny) continue;
                        for (int dx_ = -2; dx_ <= 2; ++dx_) {
                            if (std::abs(dx_) <= 1 && std::abs(dy) <= 1 && std::abs(dz) <= 1) continue;
                            int cx = gx + dx_;
                            if (cx < 0 || cx >= nx) continue;

                            if (!is_solid(cx, cy, cz)) {
                                double ccx = xmin + (cx + 0.5) * cellSize;
                                double ccy = ymin + (cy + 0.5) * cellSize;
                                double ccz = zmin + (cz + 0.5) * cellSize;
                                double dist2 = (pt.x - ccx)*(pt.x - ccx) + (pt.y - ccy)*(pt.y - ccy) + (pt.z - ccz)*(pt.z - ccz);
                                if (dist2 < best_dist2) {
                                    best_dist2 = dist2;
                                    best_gx = cx; best_gy = cy; best_gz = cz;
                                    found = true;
                                }
                            }
                        }
                    }
                }
            }

            if (found) {
                gx = best_gx; gy = best_gy; gz = best_gz;
            }
        }

        auto s = sampleState(gx, gy, gz);
        for (size_t q = 0; q < num_qtys; ++q) {
            if (lowered_quantities[q] == "solid" || lowered_quantities[q] == "solid_cells") {
                out_quantities[q][i] = point_is_solid ? 1.0f : 0.0f;
            } else {
                out_quantities[q][i] = getVal(s, gx, gy, gz, lowered_quantities[q]);
            }
        }
    }
}

template <typename RealType, bool IsMultiMaterial>
void CFDSolver3DImpl<RealType, IsMultiMaterial>::captureBulkSnapshot(CFDBulkSnapshot3D& out_snap, bool need_vel, bool need_E, bool need_species) const {
    size_t N = (size_t)nx * ny * nz;
    out_snap.nx = nx; out_snap.ny = ny; out_snap.nz = nz;
    out_snap.cellSize = cellSize;
    out_snap.xmin = xmin; out_snap.ymin = ymin; out_snap.zmin = zmin;
    out_snap.has_vel = need_vel;
    out_snap.has_E = need_E;
    out_snap.has_species = need_species;

    out_snap.p.resize(N);
    out_snap.rho.resize(N);
    out_snap.overpressure.resize(N);
    out_snap.impulse.resize(N);
    out_snap.solid.resize(N);
    if (need_vel) out_snap.vel.resize(N);
    if (need_E) out_snap.E.resize(N);
    if (need_species) {
        out_snap.alpha1.resize(N);
        out_snap.alpha2.resize(N);
        out_snap.air.resize(N);
    }

#ifdef _OPENMP
    #pragma omp parallel for collapse(3) schedule(static)
#endif
    for (int gz = 0; gz < nz; ++gz) {
        for (int gy = 0; gy < ny; ++gy) {
            for (int gx = 0; gx < nx; ++gx) {
                size_t lin_idx = (size_t)gx + (size_t)gy * nx + (size_t)gz * nx * ny;
                int t = (gx >> 3) + (gy >> 3) * n_tiles_x + (gz >> 3) * n_tiles_x * n_tiles_y;
                int c = (gx & 7) + (gy & 7) * 8 + (gz & 7) * 64;

                const auto& s = states_pool[t];
                out_snap.p[lin_idx] = (float)s.p[c];
                out_snap.rho[lin_idx] = (float)s.rho[c];
                out_snap.overpressure[lin_idx] = (float)s.peak_overpressure[c];
                out_snap.impulse[lin_idx] = (float)s.peak_impulse[c];

                if (!geom_pool.empty()) {
                    out_snap.solid[lin_idx] = geom_pool[t].cells[c].is_boundary ? 1.0f : 0.0f;
                } else {
                    out_snap.solid[lin_idx] = 0.0f;
                }

                if (need_vel) {
                    RealType ux = s.ux[c], uy = s.uy[c], uz = s.uz[c];
                    out_snap.vel[lin_idx] = (float)std::sqrt(ux*ux + uy*uy + uz*uz);
                }
                if (need_E) {
                    auto st = sampleState(gx, gy, gz);
                    out_snap.E[lin_idx] = (float)(st.E / std::max(st.rho, 1e-6));
                }
                if (need_species) {
                    if constexpr (IsMultiMaterial) {
                        out_snap.alpha1[lin_idx] = (float)s.alpha1[c];
                        out_snap.alpha2[lin_idx] = (float)s.alpha2[c];
                        out_snap.air[lin_idx] = (float)(1.0 - s.alpha1[c] - s.alpha2[c]);
                    } else {
                        out_snap.alpha1[lin_idx] = 0.0f;
                        out_snap.alpha2[lin_idx] = 0.0f;
                        out_snap.air[lin_idx] = 1.0f;
                    }
                }
            }
        }
    }
}

extern void remap_1d_to_3d(const std::vector<double>& r_1d, const std::vector<MultiMaterialState>& states_1d,
                    CFDSolver3D& solver_3d, double x_expl, double y_expl, double z_expl, double R_remap);
extern void remap_2d_to_3d(int nr, int nz, double dr, double dz, const std::vector<State2D>& states_2d,
                    CFDSolver3D& solver_3d, double x_expl, double y_expl, double z_expl, double R_remap, double source_explosive_z = 0.0);
extern void remap_3d_to_3d(const CFDBulkSnapshot3D& src, CFDSolver3D& solver_3d,
                    double x_expl, double y_expl, double z_expl, double R_remap,
                    double src_x_expl, double src_y_expl, double src_z_expl);

template <typename RealType, bool IsMultiMaterial>
void CFDSolver3DImpl<RealType, IsMultiMaterial>::initializeFrom1D(const std::vector<double>& r_1d, const std::vector<MultiMaterialState>& states_1d, double x_expl, double y_expl, double z_expl, double R_remap) {
    currentTime = 0.0;
    const auto& outer_state_1d = states_1d.back();
    double amb_rho = (this->ambient_rho > 0.0) ? this->ambient_rho : outer_state_1d.rho;
    double amb_p = (this->ambient_p > 0.0) ? this->ambient_p : outer_state_1d.p;
    ambient_rho = amb_rho;
    ambient_p = amb_p;

    #pragma omp parallel for
    for (int t = 0; t < (int)states_pool.size(); ++t) {
        auto& tile = states_pool[t];
        auto& u_tile = U_pool[t];
        for (int i = 0; i < TILE_CELLS_3D; ++i) {
            tile.rho[i] = (RealType)amb_rho;
            tile.ux[i] = 0.0;
            tile.uy[i] = 0.0;
            tile.uz[i] = 0.0;
            tile.p[i] = (RealType)amb_p;
            CellState3D<IsMultiMaterial> temp_s;
            if constexpr (IsMultiMaterial) {
                temp_s.alpha1 = 0.0; temp_s.alpha2 = 0.0;
                temp_s.arho1 = 0.0; temp_s.arho2 = 0.0;
                tile.alpha1[i] = 0.0;
                tile.alpha2[i] = 0.0;
                tile.arho1[i] = 0.0;
                tile.arho2[i] = 0.0;
            }
            tile.floor_status[i] = 0;
            tile.peak_overpressure[i] = 0.0;
            tile.peak_impulse[i] = 0.0;

            u_tile.rho[i] = (RealType)amb_rho;
            u_tile.rhoux[i] = 0.0;
            u_tile.rhouy[i] = 0.0;
            u_tile.rhouz[i] = 0.0;
            u_tile.E[i] = (RealType)getEnergy3D<IsMultiMaterial>(amb_p, amb_rho, temp_s, gamma, currentMaterials.products, currentMaterials.unreacted);
            if constexpr (IsMultiMaterial) {
                u_tile.alpha1[i] = 0.0;
                u_tile.alpha2[i] = 0.0;
                u_tile.arho1[i] = 0.0;
                u_tile.arho2[i] = 0.0;
            }
        }
    }
    active_tiles.assign(states_pool.size(), 0);

    remap_1d_to_3d(r_1d, states_1d, *this, x_expl, y_expl, z_expl, R_remap);
    commitStates();

    double cut_r = (R_remap > 0.0) ? R_remap : (r_1d.empty() ? 0.0 : r_1d.back());
    double cell_sz_1d = (double)cellSize;
    #pragma omp parallel for
    for (int t = 0; t < (int)states_pool.size(); ++t) {
        int tx = t % n_tiles_x;
        int ty = (t / n_tiles_x) % n_tiles_y;
        int tz = t / (n_tiles_x * n_tiles_y);
        double t_x = xmin + (tx + 0.5) * TILE_SIZE_3D * cell_sz_1d;
        double t_y = ymin + (ty + 0.5) * TILE_SIZE_3D * cell_sz_1d;
        double t_z = zmin + (tz + 0.5) * TILE_SIZE_3D * cell_sz_1d;
        double dist = std::sqrt((t_x - x_expl)*(t_x - x_expl) + (t_y - y_expl)*(t_y - y_expl) + (t_z - z_expl)*(t_z - z_expl));
        if (dist <= cut_r + TILE_SIZE_3D * cell_sz_1d * 1.5) {
            active_tiles[t] = 1;
        }
    }

    active_tile_indices.clear();
    for (int t = 0; t < (int)states_pool.size(); ++t) {
        if (active_tiles[t]) {
            active_tile_indices.push_back(t);
        } else {
            auto& tile = states_pool[t];
            auto& u_tile = U_pool[t];
            for (int i = 0; i < TILE_CELLS_3D; ++i) {
                tile.rho[i] = (RealType)ambient_rho;
                tile.ux[i] = 0.0; tile.uy[i] = 0.0; tile.uz[i] = 0.0;
                tile.p[i] = (RealType)ambient_p;
                if constexpr (IsMultiMaterial) {
                    tile.alpha1[i] = 0.0; tile.alpha2[i] = 0.0;
                    tile.arho1[i] = 0.0; tile.arho2[i] = 0.0;
                }
                tile.floor_status[i] = 0;
                tile.peak_overpressure[i] = 0.0;
                tile.peak_impulse[i] = 0.0;

                u_tile.rho[i] = (RealType)ambient_rho;
                u_tile.rhoux[i] = 0.0; u_tile.rhouy[i] = 0.0; u_tile.rhouz[i] = 0.0;
                if constexpr (IsMultiMaterial) {
                    u_tile.alpha1[i] = 0.0; u_tile.alpha2[i] = 0.0;
                    u_tile.arho1[i] = 0.0; u_tile.arho2[i] = 0.0;
                    u_tile.E[i] = (RealType)MultiMat::getMixtureEnergy((double)ambient_p, (double)ambient_rho, 0.0, 0.0, 0.0, 0.0, (double)gamma, currentMaterials.products, currentMaterials.unreacted);
                } else {
                    u_tile.E[i] = (RealType)ambient_p / (gamma - (RealType)1.0);
                }
            }
        }
    }
}

template <typename RealType, bool IsMultiMaterial>
void CFDSolver3DImpl<RealType, IsMultiMaterial>::initializeFrom2D(int nr, int nz, double dr, double dz, const std::vector<State2D>& states_2d, double x_expl, double y_expl, double z_expl, double R_remap, double source_explosive_z) {
    currentTime = 0.0;
    if (states_2d.empty()) return;
    const auto& outer_state_2d = states_2d.back();
    double amb_rho = (this->ambient_rho > 0.0) ? this->ambient_rho : outer_state_2d.rho;
    double amb_p = (this->ambient_p > 0.0) ? this->ambient_p : outer_state_2d.p;
    ambient_rho = amb_rho;
    ambient_p = amb_p;

    #pragma omp parallel for
    for (int t = 0; t < (int)states_pool.size(); ++t) {
        auto& tile = states_pool[t];
        auto& u_tile = U_pool[t];
        for (int i = 0; i < TILE_CELLS_3D; ++i) {
            tile.rho[i] = (RealType)amb_rho;
            tile.ux[i] = 0.0; tile.uy[i] = 0.0; tile.uz[i] = 0.0;
            tile.p[i] = (RealType)amb_p;
            CellState3D<IsMultiMaterial> temp_s;
            if constexpr (IsMultiMaterial) {
                temp_s.alpha1 = 0.0; temp_s.alpha2 = 0.0;
                temp_s.arho1 = 0.0; temp_s.arho2 = 0.0;
                tile.alpha1[i] = 0.0; tile.alpha2[i] = 0.0;
                tile.arho1[i] = 0.0; tile.arho2[i] = 0.0;
            }
            tile.floor_status[i] = 0;
            tile.peak_overpressure[i] = 0.0;
            tile.peak_impulse[i] = 0.0;

            u_tile.rho[i] = (RealType)amb_rho;
            u_tile.rhoux[i] = 0.0; u_tile.rhouy[i] = 0.0; u_tile.rhouz[i] = 0.0;
            u_tile.E[i] = (RealType)getEnergy3D<IsMultiMaterial>(amb_p, amb_rho, temp_s, gamma, currentMaterials.products, currentMaterials.unreacted);
            if constexpr (IsMultiMaterial) {
                u_tile.alpha1[i] = 0.0; u_tile.alpha2[i] = 0.0;
                u_tile.arho1[i] = 0.0; u_tile.arho2[i] = 0.0;
            }
        }
    }
    active_tiles.assign(states_pool.size(), 0);

    remap_2d_to_3d(nr, nz, dr, dz, states_2d, *this, x_expl, y_expl, z_expl, R_remap, source_explosive_z);
    commitStates();


    double max_extent_2d = std::max((double)(nr * dr), (double)(nz * dz));
    double cut_r = (R_remap > 0.0) ? R_remap : max_extent_2d;
    double cell_sz_2d = (double)cellSize;
    #pragma omp parallel for
    for (int t = 0; t < (int)states_pool.size(); ++t) {
        int tx = t % n_tiles_x;
        int ty = (t / n_tiles_x) % n_tiles_y;
        int tz = t / (n_tiles_x * n_tiles_y);
        double t_x = xmin + (tx + 0.5) * TILE_SIZE_3D * cell_sz_2d;
        double t_y = ymin + (ty + 0.5) * TILE_SIZE_3D * cell_sz_2d;
        double t_z = zmin + (tz + 0.5) * TILE_SIZE_3D * cell_sz_2d;
        double dist = std::sqrt((t_x - x_expl)*(t_x - x_expl) + (t_y - y_expl)*(t_y - y_expl) + (t_z - z_expl)*(t_z - z_expl));
        if (dist <= cut_r + TILE_SIZE_3D * cell_sz_2d * 1.5) {
            active_tiles[t] = 1;
        }
    }

    active_tile_indices.clear();
    for (int t = 0; t < (int)states_pool.size(); ++t) {
        if (active_tiles[t]) {
            active_tile_indices.push_back(t);
        } else {
            auto& tile = states_pool[t];
            auto& u_tile = U_pool[t];
            for (int i = 0; i < TILE_CELLS_3D; ++i) {
                tile.rho[i] = (RealType)ambient_rho;
                tile.ux[i] = 0.0; tile.uy[i] = 0.0; tile.uz[i] = 0.0;
                tile.p[i] = (RealType)ambient_p;
                if constexpr (IsMultiMaterial) {
                    tile.alpha1[i] = 0.0; tile.alpha2[i] = 0.0;
                    tile.arho1[i] = 0.0; tile.arho2[i] = 0.0;
                }
                tile.floor_status[i] = 0;
                tile.peak_overpressure[i] = 0.0;
                tile.peak_impulse[i] = 0.0;

                u_tile.rho[i] = (RealType)ambient_rho;
                u_tile.rhoux[i] = 0.0; u_tile.rhouy[i] = 0.0; u_tile.rhouz[i] = 0.0;
                if constexpr (IsMultiMaterial) {
                    u_tile.alpha1[i] = 0.0; u_tile.alpha2[i] = 0.0;
                    u_tile.arho1[i] = 0.0; u_tile.arho2[i] = 0.0;
                    u_tile.E[i] = (RealType)MultiMat::getMixtureEnergy((double)ambient_p, (double)ambient_rho, 0.0, 0.0, 0.0, 0.0, (double)gamma, currentMaterials.products, currentMaterials.unreacted);
                } else {
                    u_tile.E[i] = (RealType)ambient_p / (gamma - (RealType)1.0);
                }
            }
        }
    }
}

template <typename RealType, bool IsMultiMaterial>
void CFDSolver3DImpl<RealType, IsMultiMaterial>::initializeFrom3D(const CFDBulkSnapshot3D& src, double x_expl, double y_expl, double z_expl, double R_remap, double src_x_expl, double src_y_expl, double src_z_expl) {
    currentTime = 0.0;
    if (src.p.empty() || src.rho.empty()) return;
    double amb_rho = (this->ambient_rho > 0.0) ? this->ambient_rho : 1.225;
    double amb_p = (this->ambient_p > 0.0) ? this->ambient_p : 101325.0;
    ambient_rho = amb_rho;
    ambient_p = amb_p;

    #pragma omp parallel for
    for (int t = 0; t < (int)states_pool.size(); ++t) {
        auto& tile = states_pool[t];
        auto& u_tile = U_pool[t];
        for (int i = 0; i < TILE_CELLS_3D; ++i) {
            tile.rho[i] = (RealType)amb_rho;
            tile.ux[i] = 0.0; tile.uy[i] = 0.0; tile.uz[i] = 0.0;
            tile.p[i] = (RealType)amb_p;
            CellState3D<IsMultiMaterial> temp_s;
            if constexpr (IsMultiMaterial) {
                temp_s.alpha1 = 0.0; temp_s.alpha2 = 0.0;
                temp_s.arho1 = 0.0; temp_s.arho2 = 0.0;
                tile.alpha1[i] = 0.0; tile.alpha2[i] = 0.0;
                tile.arho1[i] = 0.0; tile.arho2[i] = 0.0;
            }
            tile.floor_status[i] = 0;
            tile.peak_overpressure[i] = 0.0;
            tile.peak_impulse[i] = 0.0;

            u_tile.rho[i] = (RealType)amb_rho;
            u_tile.rhoux[i] = 0.0; u_tile.rhouy[i] = 0.0; u_tile.rhouz[i] = 0.0;
            u_tile.E[i] = (RealType)getEnergy3D<IsMultiMaterial>(amb_p, amb_rho, temp_s, gamma, currentMaterials.products, currentMaterials.unreacted);
            if constexpr (IsMultiMaterial) {
                u_tile.alpha1[i] = 0.0; u_tile.alpha2[i] = 0.0;
                u_tile.arho1[i] = 0.0; u_tile.arho2[i] = 0.0;
            }
        }
    }
    active_tiles.assign(states_pool.size(), 1);
    remap_3d_to_3d(src, *this, x_expl, y_expl, z_expl, R_remap, src_x_expl, src_y_expl, src_z_expl);
    commitStates();
    active_tile_indices.clear();
    for (int t = 0; t < (int)states_pool.size(); ++t) {
        active_tile_indices.push_back(t);
    }
}


template <typename RealType, bool IsMultiMaterial>
void CFDSolver3DImpl<RealType, IsMultiMaterial>::setCellStateMulti(int gx, int gy, int gz, const CellState3D<true>& s) {
    int t_idx = (gx / TILE_SIZE_3D) + (gy / TILE_SIZE_3D) * n_tiles_x + (gz / TILE_SIZE_3D) * n_tiles_x * n_tiles_y;
    int c_idx = (gx % TILE_SIZE_3D) + (gy % TILE_SIZE_3D) * TILE_SIZE_3D + (gz % TILE_SIZE_3D) * TILE_SIZE_3D * TILE_SIZE_3D;
    auto& tile = states_pool[t_idx];
    tile.rho[c_idx] = (RealType)s.rho; tile.ux[c_idx] = (RealType)s.ux; tile.uy[c_idx] = (RealType)s.uy; tile.uz[c_idx] = (RealType)s.uz;
    tile.p[c_idx] = (RealType)s.p;
    if constexpr (IsMultiMaterial) {
        tile.alpha1[c_idx] = (RealType)s.alpha1; tile.alpha2[c_idx] = (RealType)s.alpha2;
        tile.arho1[c_idx] = (RealType)s.arho1; tile.arho2[c_idx] = (RealType)s.arho2;
    }
    tile.peak_overpressure[c_idx] = 0.0;
    tile.peak_impulse[c_idx] = 0.0;
    active_tiles[t_idx] = 1;
}

template <typename RealType, bool IsMultiMaterial>
void CFDSolver3DImpl<RealType, IsMultiMaterial>::setCellStateIdeal(int gx, int gy, int gz, const CellState3D<false>& s) {
    int tx = gx / TILE_SIZE_3D;
    int ty = gy / TILE_SIZE_3D;
    int tz = gz / TILE_SIZE_3D;
    int t_idx = tx + ty * n_tiles_x + tz * n_tiles_x * n_tiles_y;
    int c_idx = (gx % TILE_SIZE_3D) + (gy % TILE_SIZE_3D) * TILE_SIZE_3D + (gz % TILE_SIZE_3D) * TILE_SIZE_3D * TILE_SIZE_3D;
    auto& tile = states_pool[t_idx];
    tile.rho[c_idx] = (RealType)s.rho; tile.ux[c_idx] = (RealType)s.ux; tile.uy[c_idx] = (RealType)s.uy; tile.uz[c_idx] = (RealType)s.uz;
    tile.p[c_idx] = (RealType)s.p;
    tile.peak_overpressure[c_idx] = 0.0;
    tile.peak_impulse[c_idx] = 0.0;
    active_tiles[t_idx] = 1;
}

template <typename RealType, bool IsMultiMaterial>
void CFDSolver3DImpl<RealType, IsMultiMaterial>::commitStates() {
    updateActiveRegions();
    if (this->stratified_params.enabled) {
        syncConservativeFromPrimitiveAll();
        return;
    }
    
    #pragma omp parallel for
    for (int t = 0; t < (int)states_pool.size(); ++t) {
        const auto& state_tile = states_pool[t];
        auto& u_tile = U_pool[t];
        for (int i = 0; i < TILE_CELLS_3D; ++i) {
            u_tile.rho[i] = state_tile.rho[i];
            u_tile.rhoux[i] = state_tile.rho[i] * state_tile.ux[i];
            u_tile.rhouy[i] = state_tile.rho[i] * state_tile.uy[i];
            u_tile.rhouz[i] = state_tile.rho[i] * state_tile.uz[i];
            RealType ke = (RealType)0.5 * state_tile.rho[i] * (state_tile.ux[i]*state_tile.ux[i] + state_tile.uy[i]*state_tile.uy[i] + state_tile.uz[i]*state_tile.uz[i]);
            RealType total_E;
            if constexpr (IsMultiMaterial) {
                if (this->is_water_tait_val) {
                    total_E = (RealType)MultiMat::getMixtureEnergyTait((double)state_tile.p[i], (double)state_tile.rho[i], (double)state_tile.alpha1[i], (double)state_tile.alpha2[i], (double)state_tile.arho1[i], (double)state_tile.arho2[i], this->tait_water_params, currentMaterials.products, currentMaterials.unreacted) + ke;
                } else {
                    total_E = (RealType)MultiMat::getMixtureEnergy((double)state_tile.p[i], (double)state_tile.rho[i], (double)state_tile.alpha1[i], (double)state_tile.alpha2[i], (double)state_tile.arho1[i], (double)state_tile.arho2[i], gamma, currentMaterials.products, currentMaterials.unreacted) + ke;
                }
            } else if (this->is_water_tait_val) {
                CellState3D<IsMultiMaterial> s_tmp{};
                s_tmp.rho = state_tile.rho[i];
                total_E = (RealType)getEnergy3D<IsMultiMaterial>((double)state_tile.p[i], (double)state_tile.rho[i], s_tmp, gamma, currentMaterials.products, currentMaterials.unreacted, true, &this->tait_water_params) + ke;
            } else {
                total_E = state_tile.p[i] / (gamma - (RealType)1.0) + ke;
            }
            u_tile.E[i] = total_E;
            if constexpr (IsMultiMaterial) {
                u_tile.arho1[i] = state_tile.arho1[i];
                u_tile.arho2[i] = state_tile.arho2[i];
                u_tile.alpha1[i] = state_tile.alpha1[i];
                u_tile.alpha2[i] = state_tile.alpha2[i];
            }
        }
    }
}

template <typename RealType, bool IsMultiMaterial> void CFDSolver3DImpl<RealType, IsMultiMaterial>::setFluxScheme(const std::string& name) { currentFluxScheme = name; }
template <typename RealType, bool IsMultiMaterial> void CFDSolver3DImpl<RealType, IsMultiMaterial>::setSpatialOrder(int order) { spatialOrder = order; }
template <typename RealType, bool IsMultiMaterial> void CFDSolver3DImpl<RealType, IsMultiMaterial>::setTemporalOrder(int order) {
    if (order == 5) {
        spaceTimeScheme = SpaceTimeScheme3D::ADER_2;
        temporalOrder = 2;
    } else if (order == 6) {
        spaceTimeScheme = SpaceTimeScheme3D::ADER_3;
        temporalOrder = 3;
    } else {
        spaceTimeScheme = SpaceTimeScheme3D::MUSCL_HANCOCK;
        temporalOrder = (order == 1) ? 1 : 2;
    }
}
template <typename RealType, bool IsMultiMaterial> bool CFDSolver3DImpl<RealType, IsMultiMaterial>::checkTermination() { return false; }

template <typename RealType, bool IsMultiMaterial>
void CFDSolver3DImpl<RealType, IsMultiMaterial>::uploadObstacleFaces(const std::vector<ObstacleFace>& faces) {
    obstacle_faces = faces;
}

template <typename RealType, bool IsMultiMaterial>
void CFDSolver3DImpl<RealType, IsMultiMaterial>::setSolidMask(const uint8_t* mask) {
    if (!mask) return;
    int total_tiles = n_tiles_x * n_tiles_y * n_tiles_z;
    if (geom_pool.size() != static_cast<size_t>(total_tiles)) {
        geom_pool.resize(total_tiles);
    }

    bool has_prev = (prev_mask_pool.size() == static_cast<size_t>(total_tiles));

    for (int gx = 0; gx < nx; ++gx) {
        for (int gy = 0; gy < ny; ++gy) {
            for (int gz = 0; gz < nz; ++gz) {
                int cfd_idx = gx + gy * nx + gz * nx * ny;
                int t_idx = (gx >> 3) + (gy >> 3) * n_tiles_x + (gz >> 3) * n_tiles_x * n_tiles_y;
                int c_idx = (gx & 7) + (gy & 7) * 8 + (gz & 7) * 64;

                bool prev_is_solid = has_prev && ((prev_mask_pool[t_idx].words[c_idx >> 6] & (1ULL << (c_idx & 63))) != 0);
                bool curr_is_solid = (mask[cfd_idx] != 0);

                if (curr_is_solid) {
                    float gx_sum = 0.0f, gy_sum = 0.0f, gz_sum = 0.0f;
                    for (int dk = -1; dk <= 1; ++dk) {
                        int nk = std::clamp(gz + dk, 0, nz - 1);
                        for (int dj = -1; dj <= 1; ++dj) {
                            int nj = std::clamp(gy + dj, 0, ny - 1);
                            for (int di = -1; di <= 1; ++di) {
                                if (di == 0 && dj == 0 && dk == 0) continue;
                                int ni = std::clamp(gx + di, 0, nx - 1);
                                float val = (mask[ni + nj * nx + nk * nx * ny] != 0) ? 1.0f : 0.0f;
                                float w = 1.0f / static_cast<float>(di * di + dj * dj + dk * dk);
                                gx_sum += w * static_cast<float>(di) * val;
                                gy_sum += w * static_cast<float>(dj) * val;
                                gz_sum += w * static_cast<float>(dk) * val;
                            }
                        }
                    }
                    float g_len = std::sqrt(gx_sum * gx_sum + gy_sum * gy_sum + gz_sum * gz_sum);
                    float nx_n = (g_len > 1.0e-6f) ? (-gx_sum / g_len) : 0.0f;
                    float ny_n = (g_len > 1.0e-6f) ? (-gy_sum / g_len) : 0.0f;
                    float nz_n = (g_len > 1.0e-6f) ? (-gz_sum / g_len) : 0.0f;
                    geom_pool[t_idx].cells[c_idx] = pack_geometry_payload(true, nx_n, ny_n, nz_n, 1.0f);
                } else {
                    geom_pool[t_idx].cells[c_idx] = pack_geometry_payload(false, 0.0f, 0.0f, 0.0f, 0.0f);
                }

                // Freshly uncovered cell: WAS solid, NOW fluid
                if (prev_is_solid && !curr_is_solid) {
                    RealType sum_w = (RealType)0.0;
                    RealType sum_rho = (RealType)0.0;
                    RealType sum_ux = (RealType)0.0;
                    RealType sum_uy = (RealType)0.0;
                    RealType sum_uz = (RealType)0.0;
                    RealType sum_p = (RealType)0.0;
                    RealType sum_a1 = (RealType)0.0;
                    RealType sum_a2 = (RealType)0.0;
                    RealType sum_arho1 = (RealType)0.0;
                    RealType sum_arho2 = (RealType)0.0;

                    for (int dz_n = -1; dz_n <= 1; ++dz_n) {
                        for (int dy_n = -1; dy_n <= 1; ++dy_n) {
                            for (int dx_n = -1; dx_n <= 1; ++dx_n) {
                                if (dx_n == 0 && dy_n == 0 && dz_n == 0) continue;
                                int nx_c = gx + dx_n;
                                int ny_c = gy + dy_n;
                                int nz_c = gz + dz_n;
                                if (nx_c >= 0 && nx_c < nx && ny_c >= 0 && ny_c < ny && nz_c >= 0 && nz_c < nz) {
                                    int nflat = nx_c + ny_c * nx + nz_c * nx * ny;
                                    int nt_idx = (nx_c >> 3) + (ny_c >> 3) * n_tiles_x + (nz_c >> 3) * n_tiles_x * n_tiles_y;
                                    int nc_idx = (nx_c & 7) + (ny_c & 7) * 8 + (nz_c & 7) * 64;
                                    bool n_prev_solid = has_prev && ((prev_mask_pool[nt_idx].words[nc_idx >> 6] & (1ULL << (nc_idx & 63))) != 0);
                                    if (mask[nflat] == 0 && !n_prev_solid) {
                                        RealType dist_sq = (RealType)(dx_n * dx_n + dy_n * dy_n + dz_n * dz_n);
                                        RealType w = (RealType)1.0 / dist_sq;

                                        sum_w += w;
                                        sum_rho += w * states_pool[nt_idx].rho[nc_idx];
                                        sum_ux  += w * states_pool[nt_idx].ux[nc_idx];
                                        sum_uy  += w * states_pool[nt_idx].uy[nc_idx];
                                        sum_uz  += w * states_pool[nt_idx].uz[nc_idx];
                                        sum_p   += w * states_pool[nt_idx].p[nc_idx];
                                        if constexpr (IsMultiMaterial) {
                                            sum_a1    += w * states_pool[nt_idx].alpha1[nc_idx];
                                            sum_a2    += w * states_pool[nt_idx].alpha2[nc_idx];
                                            sum_arho1 += w * states_pool[nt_idx].arho1[nc_idx];
                                            sum_arho2 += w * states_pool[nt_idx].arho2[nc_idx];
                                        }
                                    }
                                }
                            }
                        }
                    }

                    if (sum_w > (RealType)1e-8) {
                        RealType inv_w = (RealType)1.0 / sum_w;
                        RealType ext_rho = sum_rho * inv_w;
                        RealType ext_ux  = sum_ux * inv_w;
                        RealType ext_uy  = sum_uy * inv_w;
                        RealType ext_uz  = sum_uz * inv_w;
                        RealType ext_p   = sum_p * inv_w;

                        states_pool[t_idx].rho[c_idx] = ext_rho;
                        states_pool[t_idx].ux[c_idx]  = ext_ux;
                        states_pool[t_idx].uy[c_idx]  = ext_uy;
                        states_pool[t_idx].uz[c_idx]  = ext_uz;
                        states_pool[t_idx].p[c_idx]   = ext_p;

                        if constexpr (IsMultiMaterial) {
                            states_pool[t_idx].alpha1[c_idx] = sum_a1 * inv_w;
                            states_pool[t_idx].alpha2[c_idx] = sum_a2 * inv_w;
                            states_pool[t_idx].arho1[c_idx]  = sum_arho1 * inv_w;
                            states_pool[t_idx].arho2[c_idx]  = sum_arho2 * inv_w;
                        }

                        U_pool[t_idx].rho[c_idx]   = ext_rho;
                        U_pool[t_idx].rhoux[c_idx] = ext_rho * ext_ux;
                        U_pool[t_idx].rhouy[c_idx] = ext_rho * ext_uy;
                        U_pool[t_idx].rhouz[c_idx] = ext_rho * ext_uz;

                        RealType ke = (RealType)0.5 * ext_rho * (ext_ux * ext_ux + ext_uy * ext_uy + ext_uz * ext_uz);
                        U_pool[t_idx].E[c_idx]     = ext_p / (gamma - (RealType)1.0) + ke;

                        if constexpr (IsMultiMaterial) {
                            U_pool[t_idx].alpha1[c_idx] = sum_a1 * inv_w;
                            U_pool[t_idx].alpha2[c_idx] = sum_a2 * inv_w;
                            U_pool[t_idx].arho1[c_idx]  = sum_arho1 * inv_w;
                            U_pool[t_idx].arho2[c_idx]  = sum_arho2 * inv_w;
                        }
                    }
                }
            }
        }
    }
    if (prev_mask_pool.size() != static_cast<size_t>(total_tiles)) {
        prev_mask_pool.resize(total_tiles);
    }
    for (int t = 0; t < total_tiles; ++t) {
        const auto& gt = geom_pool[t];
        auto& mt = prev_mask_pool[t];
        for (int w = 0; w < 8; ++w) {
            uint64_t word = 0;
            int base = w * 64;
            for (int b = 0; b < 64; ++b) {
                if (gt.cells[base + b].is_boundary) {
                    word |= (1ULL << b);
                }
            }
            mt.words[w] = word;
        }
    }
}



template <typename RealType, bool IsMultiMaterial>
void CFDSolver3DImpl<RealType, IsMultiMaterial>::setGauges(const std::vector<Gauge3D>& gauges) {
    cpu_gauges = gauges;
    cpu_gauge_times.clear();
    cpu_gauge_values.clear();
}

template <typename RealType, bool IsMultiMaterial>
void CFDSolver3DImpl<RealType, IsMultiMaterial>::recordGaugesAsync(double t) {
    if (cpu_gauges.empty()) return;
    cpu_gauge_times.push_back(t);
    for (const auto& gauge : cpu_gauges) {
        auto vals = sampleGauge(gauge);
        cpu_gauge_values.insert(cpu_gauge_values.end(), vals.begin(), vals.end());
    }
}

template <typename RealType, bool IsMultiMaterial>
void CFDSolver3DImpl<RealType, IsMultiMaterial>::retrieveNewGaugeSamples(std::vector<double>& times, std::vector<float>& values) {
    times = std::move(cpu_gauge_times);
    values = std::move(cpu_gauge_values);
    cpu_gauge_times.clear();
    cpu_gauge_values.clear();
}

template <typename RealType, bool IsMultiMaterial>
void CFDSolver3DImpl<RealType, IsMultiMaterial>::setGeometry(const std::string& stl_filepath, const std::string& geometry_hash, const std::string& voxelization_method,
                                                             const std::atomic<bool>* terminate_flag,
                                                             std::function<void(double)> progress_callback) {
    voxelize_stl(
        stl_filepath,
        geometry_hash,
        voxelization_method,
        geom_pool,
        nx, ny, nz,
        cellSize,
        xmin, ymin, zmin,
        n_tiles_x, n_tiles_y, n_tiles_z,
        terminate_flag,
        progress_callback
    );
    has_loaded_geometry = true;
}

template <typename RealType, bool IsMultiMaterial>
void CFDSolver3DImpl<RealType, IsMultiMaterial>::setGeometryTriangles(const std::vector<Triangle>& triangles, const std::string& geometry_hash, const std::string& voxelization_method,
                                                                      const std::atomic<bool>* terminate_flag,
                                                                      std::function<void(double)> progress_callback) {
    voxelize_geometry(
        triangles,
        geometry_hash,
        voxelization_method,
        geom_pool,
        nx, ny, nz,
        cellSize,
        xmin, ymin, zmin,
        n_tiles_x, n_tiles_y, n_tiles_z,
        terminate_flag,
        progress_callback
    );
    has_loaded_geometry = true;
}

template <typename RealType, bool IsMultiMaterial>
std::pair<double, double> CFDSolver3DImpl<RealType, IsMultiMaterial>::getConservationTotals() const {
    double total_mass = 0.0;
    double total_energy = 0.0;
    double cell_vol = cellSize * cellSize * cellSize;
    const int G = patch_ghost_margin;

    int total_tiles = n_tiles_x * n_tiles_y * n_tiles_z;
    #pragma omp parallel for reduction(+:total_mass,total_energy)
    for (int t = 0; t < total_tiles; ++t) {
        int tx = t % n_tiles_x;
        int ty = (t / n_tiles_x) % n_tiles_y;
        int tz = t / (n_tiles_x * n_tiles_y);
        const auto& tile = U_pool[t];
        for (int c = 0; c < TILE_CELLS_3D; ++c) {
            if (G > 0 || !covered_cells_mask.empty()) {
                int gx = tx * 8 + (c & 7);
                int gy = ty * 8 + ((c >> 3) & 7);
                int gz = tz * 8 + (c >> 6);
                if (gx < G || gx >= nx - G || gy < G || gy >= ny - G || gz < G || gz >= nz - G) continue;
                if (!covered_cells_mask.empty() && covered_cells_mask[static_cast<size_t>(t) * TILE_CELLS_3D + c]) continue;
            }
            if (!geom_pool.empty() && geom_pool[t].cells[c].is_boundary) continue;
            total_mass += tile.rho[c] * cell_vol;
            total_energy += tile.E[c] * cell_vol;
        }
    }
    return {total_mass, total_energy};
}

template <typename RealType, bool IsMultiMaterial>
CFDFluidLedger3D CFDSolver3DImpl<RealType, IsMultiMaterial>::getFluidLedger() const {
    CFDFluidLedger3D ledger{};
    ledger.valid = true;
    const double cell_vol = cellSize * cellSize * cellSize;
    const int G = patch_ghost_margin;
    const int total_tiles = n_tiles_x * n_tiles_y * n_tiles_z;

    double m_sum = 0.0, px_sum = 0.0, py_sum = 0.0, pz_sum = 0.0, e_sum = 0.0, jwl_sum = 0.0;
    long long f_cells = 0;

    #pragma omp parallel for reduction(+:m_sum,px_sum,py_sum,pz_sum,e_sum,jwl_sum,f_cells)
    for (int t = 0; t < total_tiles; ++t) {
        int tx = t % n_tiles_x;
        int ty = (t / n_tiles_x) % n_tiles_y;
        int tz = t / (n_tiles_x * n_tiles_y);
        const auto& u = U_pool[t];
        for (int c = 0; c < TILE_CELLS_3D; ++c) {
            int gx = tx * 8 + (c & 7);
            int gy = ty * 8 + ((c >> 3) & 7);
            int gz = tz * 8 + (c >> 6);
            if (gx < G || gx >= nx - G || gy < G || gy >= ny - G || gz < G || gz >= nz - G) continue;
            if (!covered_cells_mask.empty() && covered_cells_mask[static_cast<size_t>(t) * TILE_CELLS_3D + c]) continue;
            if (!geom_pool.empty() && geom_pool[t].cells[c].is_boundary) continue;

            m_sum  += static_cast<double>(u.rho[c])   * cell_vol;
            px_sum += static_cast<double>(u.rhoux[c]) * cell_vol;
            py_sum += static_cast<double>(u.rhouy[c]) * cell_vol;
            pz_sum += static_cast<double>(u.rhouz[c]) * cell_vol;
            e_sum  += static_cast<double>(u.E[c])     * cell_vol;
            if constexpr (IsMultiMaterial) {
                jwl_sum += static_cast<double>(u.arho1[c]) * cell_vol;
            }
            ++f_cells;
        }
    }

    ledger.mass = m_sum;
    ledger.momentum[0] = px_sum;
    ledger.momentum[1] = py_sum;
    ledger.momentum[2] = pz_sum;
    ledger.energy = e_sum;
    ledger.jwl_mass = jwl_sum;
    ledger.fluid_cells = f_cells;
    ledger.fluid_volume = static_cast<double>(f_cells) * cell_vol;
    return ledger;
}

template <typename RealType, bool IsMultiMaterial>
void CFDSolver3DImpl<RealType, IsMultiMaterial>::configureNestedPatchRole(
    int ghost_margin,
    const std::array<bool, 6>& touches_bc,
    const std::vector<uint8_t>& perm_covered_tiles,
    const std::vector<uint8_t>& covered_cells
) {
    if (ghost_margin < 0) {
        updateActiveRegions();
        return;
    }
    patch_ghost_margin = ghost_margin;
    patch_touches_domain_bc = touches_bc;
    permanently_covered_tiles = perm_covered_tiles;
    covered_cells_mask = covered_cells;
    rebuildActiveTileIndexFromFlags();
}

template <typename RealType, bool IsMultiMaterial>
void CFDSolver3DImpl<RealType, IsMultiMaterial>::setCoarseFluxCaptures(const std::vector<CoarseFaceCaptureEntry>& entries) {
    const int total_tiles = n_tiles_x * n_tiles_y * n_tiles_z;
    coarse_capture_tile_offsets.assign(static_cast<size_t>(total_tiles + 1), 0);
    coarse_capture_entries.clear();
    if (entries.empty()) return;

    std::vector<std::vector<CoarseFaceCaptureEntry>> buckets(static_cast<size_t>(total_tiles));
    for (const auto& e : entries) {
        if (e.gx < 0 || e.gx >= nx || e.gy < 0 || e.gy >= ny || e.gz < 0 || e.gz >= nz) continue;
        int t_idx = (e.gx >> 3) + (e.gy >> 3) * n_tiles_x + (e.gz >> 3) * n_tiles_x * n_tiles_y;
        buckets[static_cast<size_t>(t_idx)].push_back(e);
    }

    int running = 0;
    for (int t = 0; t < total_tiles; ++t) {
        coarse_capture_tile_offsets[static_cast<size_t>(t)] = running;
        for (const auto& e : buckets[static_cast<size_t>(t)]) {
            coarse_capture_entries.push_back(e);
            ++running;
        }
    }
    coarse_capture_tile_offsets[static_cast<size_t>(total_tiles)] = running;
}

template <typename RealType, bool IsMultiMaterial>
void CFDSolver3DImpl<RealType, IsMultiMaterial>::syncConservativeFromPrimitiveAll() {
    const int total_tiles = n_tiles_x * n_tiles_y * n_tiles_z;
    const double z_dom_lo = patch_touches_domain_bc[4]
        ? (zmin + (static_cast<double>(patch_ghost_margin) + 0.5) * cellSize) : -1.0e30;
    const double z_dom_hi = patch_touches_domain_bc[5]
        ? (zmin + (static_cast<double>(nz - patch_ghost_margin) - 0.5) * cellSize) : 1.0e30;
    #pragma omp parallel for schedule(static)
    for (int t = 0; t < total_tiles; ++t) {
        const auto& s = states_pool[t];
        auto& u = U_pool[t];
        int tz = t / (n_tiles_x * n_tiles_y);
        for (int i = 0; i < TILE_CELLS_3D; ++i) {
            u.rho[i]   = s.rho[i];
            u.rhoux[i] = s.rho[i] * s.ux[i];
            u.rhouy[i] = s.rho[i] * s.uy[i];
            u.rhouz[i] = s.rho[i] * s.uz[i];
            RealType ke = (RealType)0.5 * s.rho[i] * (s.ux[i]*s.ux[i] + s.uy[i]*s.uy[i] + s.uz[i]*s.uz[i]);
            RealType total_E;
            if constexpr (IsMultiMaterial) {
                int k_loc = i >> 6;
                int gz_cell = tz * 8 + k_loc;
                double z_c = zmin + (gz_cell + 0.5) * cellSize;
                double z_cls = std::clamp(z_c, z_dom_lo, std::max(z_dom_lo, z_dom_hi));
                double a_he = (double)s.alpha1[i] + (double)s.alpha2[i];
                bool is_water = false;
                bool is_soil = false;
                if (a_he < 0.5) {
                    if (this->stratified_params.enabled) {
                        if (s.rho[i] > (RealType)1600.0 || (z_cls < this->stratified_params.seabed_surface_z && s.rho[i] > (RealType)500.0)) {
                            is_soil = true;
                        } else if (z_cls <= this->stratified_params.water_surface_z) {
                            if (!(a_he > 0.02 && s.rho[i] < (RealType)100.0)) is_water = true;
                        } else if (s.rho[i] >= (RealType)300.0) {
                            is_water = true;
                        }
                    } else if (this->is_water_tait_val) {
                        if (!(a_he > 0.02 && s.rho[i] < (RealType)100.0)) is_water = true;
                    }
                }
                if (is_water) {
                    if (a_he < 1.0e-8 && this->tait_water_params.variant == Blast::TaitVariant::Isentropic) {
                        total_E = (RealType)((double)s.rho[i] * Blast::TaitEOSWater::compute_energy_isentropic((double)s.rho[i], this->tait_water_params.B, this->tait_water_params.gamma, this->tait_water_params.rho0)) + ke;
                    } else {
                        total_E = MultiMat::getMixtureEnergyTait<RealType>(s.p[i], s.rho[i], s.alpha1[i], s.alpha2[i], s.arho1[i], s.arho2[i], this->tait_water_params, currentMaterials.products, currentMaterials.unreacted) + ke;
                    }
                } else if (is_soil) {
                    double gamma_soil = (this->stratified_params.soil_gamma > 0.0) ? this->stratified_params.soil_gamma : 4.0;
                    double rho0_soil  = (this->stratified_params.soil_density > 0.0) ? this->stratified_params.soil_density : 2000.0;
                    double c0_soil    = (this->stratified_params.soil_c0 > 0.0) ? this->stratified_params.soil_c0 : 2500.0;
                    double B_soil     = (rho0_soil * c0_soil * c0_soil) / gamma_soil;
                    total_E = (RealType)((double)s.rho[i] * Blast::TaitEOSWater::compute_energy_isentropic((double)s.rho[i], B_soil, gamma_soil, rho0_soil)) + ke;
                } else {
                    total_E = (RealType)MultiMat::getMixtureEnergy((double)s.p[i], (double)s.rho[i], (double)s.alpha1[i], (double)s.alpha2[i], (double)s.arho1[i], (double)s.arho2[i], gamma, currentMaterials.products, currentMaterials.unreacted) + ke;
                }
                u.alpha1[i] = s.alpha1[i]; u.alpha2[i] = s.alpha2[i];
                u.arho1[i]  = s.arho1[i];  u.arho2[i]  = s.arho2[i];
            } else if (this->stratified_params.enabled) {
                int k_loc = i >> 6;
                int gz_cell = tz * 8 + k_loc;
                double z_c = zmin + (gz_cell + 0.5) * cellSize;
                double z_cls = std::clamp(z_c, z_dom_lo, std::max(z_dom_lo, z_dom_hi));
                if (s.rho[i] > (RealType)1600.0 || (z_cls < this->stratified_params.seabed_surface_z && s.rho[i] > (RealType)500.0)) {
                    double gamma_soil = (this->stratified_params.soil_gamma > 0.0) ? this->stratified_params.soil_gamma : 4.0;
                    double rho0_soil  = (this->stratified_params.soil_density > 0.0) ? this->stratified_params.soil_density : 2000.0;
                    double c0_soil    = (this->stratified_params.soil_c0 > 0.0) ? this->stratified_params.soil_c0 : 2500.0;
                    double B_soil     = (rho0_soil * c0_soil * c0_soil) / gamma_soil;
                    total_E = (RealType)((double)s.rho[i] * Blast::TaitEOSWater::compute_energy_isentropic((double)s.rho[i], B_soil, gamma_soil, rho0_soil)) + ke;
                } else if (z_cls <= this->stratified_params.water_surface_z || s.rho[i] >= (RealType)300.0) {
                    if (this->tait_water_params.variant == Blast::TaitVariant::Isentropic) {
                        total_E = (RealType)((double)s.rho[i] * Blast::TaitEOSWater::compute_energy_isentropic((double)s.rho[i], this->tait_water_params.B, this->tait_water_params.gamma, this->tait_water_params.rho0)) + ke;
                    } else {
                        CellState3D<IsMultiMaterial> s_tmp{};
                        s_tmp.rho = s.rho[i];
                        total_E = (RealType)getEnergy3D<IsMultiMaterial>((double)s.p[i], (double)s.rho[i], s_tmp, gamma, currentMaterials.products, currentMaterials.unreacted, true, &this->tait_water_params) + ke;
                    }
                } else {
                    total_E = s.p[i] / ((RealType)gamma - (RealType)1.0) + ke;
                }
            } else if (this->is_water_tait_val) {
                CellState3D<IsMultiMaterial> s_tmp{};
                s_tmp.rho = s.rho[i];
                total_E = (RealType)getEnergy3D<IsMultiMaterial>((double)s.p[i], (double)s.rho[i], s_tmp, gamma, currentMaterials.products, currentMaterials.unreacted, true, &this->tait_water_params) + ke;
            } else {
                total_E = s.p[i] / ((RealType)gamma - (RealType)1.0) + ke;
            }
            u.E[i] = total_E;
        }
    }
}

template <typename RealType, bool IsMultiMaterial>
void CFDSolver3DImpl<RealType, IsMultiMaterial>::syncPrimitiveFromConservativeAll() {
    // Temporarily activate all uncovered tiles, recover primitives via EOS, then restore active flags
    std::vector<int> saved_indices = active_tile_indices;
    const int total_tiles = n_tiles_x * n_tiles_y * n_tiles_z;
    active_tile_indices.clear();
    for (int t = 0; t < total_tiles; ++t) {
        if (!permanently_covered_tiles.empty() && permanently_covered_tiles[t]) continue;
        active_tile_indices.push_back(t);
    }
    updatePrimitiveFromConservative();
    active_tile_indices.swap(saved_indices);
}

template class CFDSolver3DImpl<float, false>;
template class CFDSolver3DImpl<float, true>;
template class CFDSolver3DImpl<double, false>;
template class CFDSolver3DImpl<double, true>;

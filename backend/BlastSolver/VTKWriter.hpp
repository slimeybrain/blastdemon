#ifndef VTU_WRITER_HPP
#define VTU_WRITER_HPP

#include <string>
#include <vector>
#include <cstdint>

void export_vtu_1d(const std::string& filename, int n_cells, double dr, const std::vector<double>& rho, const std::vector<double>& u, const std::vector<double>& p, const std::vector<double>& E, const std::vector<double>& alpha1, const std::vector<double>& alpha2);

void export_vtu_2d(const std::string& filename, int nr, int nz, double dr, double dz, const std::vector<double>& rho, const std::vector<double>& ur, const std::vector<double>& uz, const std::vector<double>& p, const std::vector<double>& E, const std::vector<double>& alpha1, const std::vector<double>& alpha2);

void export_vtu_amr_2d(const std::string& filename,
                       const std::vector<double>& points,
                       const std::vector<int32_t>& connectivity,
                       const std::vector<int32_t>& offsets,
                       const std::vector<uint8_t>& types,
                       const std::vector<double>& rho,
                       const std::vector<double>& ur,
                       const std::vector<double>& uz,
                       const std::vector<double>& p,
                       const std::vector<double>& level);

void export_vtk_particles(const std::string& filename, int num_particles,
                           const double* pos_x, const double* pos_y,
                           const double* init_pos_x, const double* init_pos_y,
                           const double* stress_xx, const double* stress_yy,
                           const double* stress_xy, const double* stress_vm);

class CFDSolver3D;
struct Slice3D;

struct CFDSliceSnapshot3D {
    std::string axis = "xy";
    double offset = 0.0;
    int stride = 1;
    int nx = 0, ny = 0, nz = 0;
    double dx = 0.0, xmin = 0.0, ymin = 0.0, zmin = 0.0;
    int w = 0, h = 0;
    bool has_p = false, has_rho = false, has_vel = false, has_E = false;
    bool has_reacted = false, has_unreacted = false, has_air = false;
    bool has_solid = false, has_overpressure = false, has_impulse = false;
    bool has_temp = false, has_afterburn_rate = false, has_fuel_density = false;
    bool has_materials = false, has_water = false, has_soil = false;
    std::vector<float> p, rho, vel, E, reacted, unreacted, air, solid, overpressure, impulse;
    std::vector<float> temp, afterburn_rate, fuel_density;
    std::vector<float> materials, water, soil;
};

struct CFDVolumeSnapshot3D {
    int nx = 0, ny = 0, nz = 0;
    double cellSize = 0.0, xmin = 0.0, ymin = 0.0, zmin = 0.0;
    int stride = 1;
    bool roi_enabled = false;
    double roi_xmin = 0.0, roi_xmax = 1.0;
    double roi_ymin = 0.0, roi_ymax = 1.0;
    double roi_zmin = 0.0, roi_zmax = 1.0;
    int i_start = 0, i_end = 0, j_start = 0, j_end = 0, k_start = 0, k_end = 0;
    int nx_sub = 0, ny_sub = 0, nz_sub = 0;
    bool has_p = false, has_rho = false, has_vel = false, has_E = false;
    bool has_reacted = false, has_unreacted = false, has_air = false;
    bool has_solid = false, has_overpressure = false, has_impulse = false;
    bool has_temp = false, has_afterburn_rate = false, has_fuel_density = false;
    bool has_materials = false, has_water = false, has_soil = false;
    std::vector<float> p, rho, vel, E, reacted, unreacted, air, solid, overpressure, impulse;
    std::vector<float> temp, afterburn_rate, fuel_density;
    std::vector<float> materials, water, soil;
};

void export_vtu_slice_3d(const std::string& filename, const CFDSolver3D& solver, const Slice3D& slice, const std::string& format,
                         bool has_p, bool has_rho, bool has_vel, bool has_E,
                         bool has_reacted, bool has_unreacted, bool has_air,
                         bool has_solid = true, bool has_overpressure = true, bool has_impulse = true,
                         int slice_stride = 1);

void export_vtu_slice_3d_snapshot(const std::string& filename, const CFDSliceSnapshot3D& snap, const std::string& format = "Binary");

void export_vtu_volume_3d(const std::string& filename, const CFDSolver3D& solver, const std::string& format,
                          bool has_p, bool has_rho, bool has_vel, bool has_E,
                          bool has_reacted, bool has_unreacted, bool has_air,
                          bool has_solid = true, bool has_overpressure = true, bool has_impulse = true,
                          bool roi_enabled = false, double roi_xmin = 0.0, double roi_xmax = 1.0,
                          double roi_ymin = 0.0, double roi_ymax = 1.0,
                          double roi_zmin = 0.0, double roi_zmax = 1.0,
                          int volume_stride = 1);

void export_vtu_volume_3d_snapshot(const std::string& filename, const CFDVolumeSnapshot3D& snap, const std::string& format = "Binary");

void export_vts_cfd_3d_snapshot(const std::string& filename, const CFDVolumeSnapshot3D& snap, const std::string& format = "Binary");

namespace Blast {
template <typename T> class FEMSolver3D;
struct MPMParticle3D;
struct PhaseTrackingVTKSnapshot3D;
}

struct FEMVTKSnapshot3D {
    int num_points = 0;
    int num_cells = 0;
    std::vector<float> points;          // 3 * num_points
    std::vector<float> disp;            // 3 * num_points
    std::vector<float> vel;             // 3 * num_points
    std::vector<int32_t> connectivity;  // connectivity array
    std::vector<int32_t> offsets;       // num_cells
    std::vector<uint8_t> types;         // num_cells
    std::vector<int32_t> material_id;   // num_cells
    std::vector<int32_t> part_id;       // num_cells
    std::vector<int32_t> element_type;  // num_cells (0 = Solid Hex8, 1 = Truss, 2 = Beam, 3 = Solid Tet4, 4 = Free Pinball Vertex)
    std::vector<float> von_mises;       // num_cells
    std::vector<float> plastic_strain;  // num_cells
    std::vector<float> pressure;        // num_cells
    std::vector<float> temperature;     // num_cells
    std::vector<float> damage;          // num_cells
    std::vector<float> radius;          // num_cells (0 for mesh elements, R_pinball for VTK_VERTEX free debris)
    bool has_vel = true;
    bool has_disp = true;
    bool has_stress = true;
    bool has_strain = true;
    bool has_pressure = true;
    bool has_temp = true;
    bool has_damage = true;
};

void export_vtu_fem_3d_snapshot(const std::string& filename, const FEMVTKSnapshot3D& snap, const std::string& format = "Binary");

template <typename T>
FEMVTKSnapshot3D create_fem_snapshot(const Blast::FEMSolver3D<T>& solver,
                                     bool has_stress = true, bool has_strain = true, bool has_pressure = true,
                                     bool has_temp = true, bool has_damage = true, bool has_vel = true, bool has_disp = true);

template <typename T>
void export_vtu_fem_3d(const std::string& filename, const Blast::FEMSolver3D<T>& solver, const std::string& format = "Binary",
                       bool has_stress = true, bool has_strain = true, bool has_pressure = true,
                       bool has_temp = true, bool has_damage = true, bool has_vel = true, bool has_disp = true);

struct MPMVTKSnapshot3D {
    int num_particles = 0;
    bool has_vel = true;
    bool has_disp = false;
    bool has_stress = true;
    bool has_strain = true;
    bool has_damage = true;
    bool has_temp = true;
    bool has_pressure = true;
    bool has_material_id = true;
    bool has_object_id = true;
    bool has_particle_density = true;
    int compression_level = 6;
    std::string float_precision = "12-bit Mantissa (~4 sig. digits)";
    std::string mpm_topology = "Individual Vertices";
    bool is_groomed = false;
    std::vector<float> points;        // 3 * num_particles
    std::vector<float> vel;           // 3 * num_particles
    std::vector<float> von_mises;     // num_particles
    std::vector<float> pressure;      // num_particles
    std::vector<float> ep_bar;        // num_particles
    std::vector<float> damage;        // num_particles
    std::vector<float> temp;          // num_particles
    std::vector<uint8_t> obj_id;      // num_particles (1 B/particle UInt8)
    std::vector<uint8_t> material_id; // num_particles (1 B/particle UInt8)
    std::vector<uint8_t> particle_density; // num_particles (1 B/particle UInt8, 3x3x3 cell count)

    // Optional per-particle failure/melt diagnostics (default OFF to keep VTU size unchanged).
    bool has_failed = false;
    bool has_melted = false;
    bool has_jacobian = false;
    std::vector<uint8_t> failed_flag;  // num_particles: 1 if has_failed or damage >= 0.99
    std::vector<uint8_t> melted_flag;  // num_particles: 1 if T >= T_melt of the owning object's material (T_melt > T_room)
    std::vector<float> jacobian;       // num_particles: J = V / V0
};

// Optional diagnostic outputs requested for an MPM snapshot extraction (all default OFF).
struct MPMVTKDiagFlags {
    bool failed = false;
    bool melted = false;
    bool jacobian = false;
};


void apply_mpm_bit_grooming(MPMVTKSnapshot3D& snap);

void export_vtu_mpm_3d_snapshot(const std::string& filename, const MPMVTKSnapshot3D& snap, const std::string& format = "Binary");

void export_vtp_mpm_3d_snapshot(const std::string& filename, const MPMVTKSnapshot3D& snap, const std::string& format = "Binary");

struct MPMDensityGridSnapshot3D {
    int nx = 0, ny = 0, nz = 0;
    double dx = 0.0, dy = 0.0, dz = 0.0;
    double xmin = 0.0, ymin = 0.0, zmin = 0.0;
    int stride = 1;
    bool roi_enabled = false;
    double roi_xmin = 0.0, roi_xmax = 1.0;
    double roi_ymin = 0.0, roi_ymax = 1.0;
    double roi_zmin = 0.0, roi_zmax = 1.0;
    int i_start = 0, i_end = 0, j_start = 0, j_end = 0, k_start = 0, k_end = 0;
    int nx_sub = 0, ny_sub = 0, nz_sub = 0;
    int compression_level = 6;
    std::string float_precision = "12-bit Mantissa (~4 sig. digits)";
    std::vector<float> particle_count; // Cell count of particles
    std::vector<float> mass_density;   // Cell mass density (kg/m^3)
};

void export_vts_mpm_density_grid_snapshot(const std::string& filename, const MPMDensityGridSnapshot3D& snap, const std::string& format = "Binary");

void export_vtu_phase_particles_3d_snapshot(const std::string& filename, const Blast::PhaseTrackingVTKSnapshot3D& snap, const std::string& format = "Binary");

void export_vtu_mpm_3d(const std::string& filename, const std::vector<Blast::MPMParticle3D>& particles, const std::string& format = "Binary",
                       bool has_vel = true, bool has_disp = false, bool has_stress = true,
                       bool has_strain = true, bool has_damage = true, bool has_temp = true,
                       bool has_pressure = true, bool has_material_id = true, bool has_object_id = true,
                       bool has_particle_density = true);

struct ObstacleSurfaceSnapshot3D {
    int num_faces = 0;
    int num_points = 0;
    std::vector<float> points;          // 3 * num_points
    std::vector<int32_t> connectivity;  // 4 * num_faces
    std::vector<int32_t> offsets;       // num_faces
    std::vector<uint8_t> types;         // num_faces (VTK_QUAD = 9)
    bool has_p = true;
    bool has_rho = true;
    bool has_overpressure = true;
    bool has_impulse = true;
    std::vector<float> p;               // num_faces
    std::vector<float> rho;             // num_faces
    std::vector<float> overpressure;    // num_faces
    std::vector<float> impulse;         // num_faces
};

void export_vtu_obstacle_surface_snapshot(const std::string& filename, const ObstacleSurfaceSnapshot3D& snap, const std::string& format = "Binary");

#include "PrimitiveGeometry.hpp"

struct STLFacesSnapshot3D {
    int num_faces = 0;
    int num_points = 0;
    std::vector<float> points;          // 3 * num_points
    std::vector<int32_t> connectivity;  // 3 * num_faces
    std::vector<int32_t> offsets;       // num_faces
    std::vector<uint8_t> types;         // num_faces (VTK_TRIANGLE = 5)
    bool has_p = true;
    bool has_rho = true;
    bool has_overpressure = true;
    bool has_impulse = true;
    std::vector<float> p;               // num_points
    std::vector<float> rho;             // num_points
    std::vector<float> overpressure;    // num_points
    std::vector<float> impulse;         // num_points
};

void export_vtu_stl_faces_snapshot(const std::string& filename, const STLFacesSnapshot3D& snap, const std::string& format = "Binary");

std::vector<Triangle> subdivide_triangles_to_cell_size(const std::vector<Triangle>& input_triangles, double target_cell_size, int max_depth = 12);

void clear_vtu_mesh_cache();

void append_pvd_timestep(const std::string& pvd_filename, double sim_time, const std::string& relative_vtu_path, const std::string& part = "0");

struct MultiBlockEntry {
    int index = 0;
    std::string name;
    std::string relative_filepath;
};

void export_vtm_multiblock(const std::string& vtm_filename, const std::vector<MultiBlockEntry>& blocks);

void append_pvd_multiblock_timestep(const std::string& pvd_filename, double sim_time, const std::string& relative_vtm_path, const std::string& part = "0");

#endif


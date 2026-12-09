#include "VTKWriter.hpp"
#include "cfd_solver_3d.hpp"
#include "PhaseTrackingParticles3D.hpp"
#include <fstream>
#include <iostream>
#include <sstream>
#include <iomanip>
#include <algorithm>
#include <cmath>
#include <vector>
#include <zlib.h>
#include <cstdint>
#include <cstring>
#include <chrono>
#include <atomic>
#ifdef _OPENMP
#include <omp.h>
#endif

static const char base64_table[65] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

static inline size_t base64_calc_size(size_t len) {
    return ((len + 2) / 3) * 4;
}

static void base64_encode_append(std::string& ret, const unsigned char* buf, size_t bufLen) {
    if (bufLen == 0) return;
    size_t orig_size = ret.size();
    size_t needed = base64_calc_size(bufLen);
    ret.resize(orig_size + needed);
    char* dest = ret.data() + orig_size;

    size_t i = 0, j = 0;
    while (i + 2 < bufLen) {
        uint32_t triple = (static_cast<uint32_t>(buf[i]) << 16) |
                          (static_cast<uint32_t>(buf[i + 1]) << 8) |
                          (static_cast<uint32_t>(buf[i + 2]));
        dest[j++] = base64_table[(triple >> 18) & 0x3F];
        dest[j++] = base64_table[(triple >> 12) & 0x3F];
        dest[j++] = base64_table[(triple >> 6) & 0x3F];
        dest[j++] = base64_table[triple & 0x3F];
        i += 3;
    }
    if (i < bufLen) {
        uint32_t triple = static_cast<uint32_t>(buf[i++]) << 16;
        if (i < bufLen) triple |= static_cast<uint32_t>(buf[i++]) << 8;
        dest[j++] = base64_table[(triple >> 18) & 0x3F];
        dest[j++] = base64_table[(triple >> 12) & 0x3F];
        dest[j++] = (bufLen % 3 == 1) ? '=' : base64_table[(triple >> 6) & 0x3F];
        dest[j++] = '=';
    }
}

[[maybe_unused]] static std::string base64_encode(const unsigned char* buf, unsigned int bufLen) {
    std::string ret;
    ret.reserve(base64_calc_size(bufLen));
    base64_encode_append(ret, buf, bufLen);
    return ret;
}

static inline float bit_groom_float32(float val, int keep_mantissa_bits) {
    if (keep_mantissa_bits <= 0 || keep_mantissa_bits >= 23) return val;
    uint32_t bits;
    std::memcpy(&bits, &val, sizeof(uint32_t));
    uint32_t exp = (bits >> 23) & 0xFFu;
    if (exp == 0xFFu || (bits & 0x7FFFFFFFu) == 0u) return val;
    const int shift = 23 - keep_mantissa_bits;
    const uint32_t mask = ~((1u << shift) - 1u);
    const uint32_t half = 1u << (shift - 1);
    const uint32_t lsb = (bits >> shift) & 1u;
    bits = (bits + half - 1u + lsb) & mask;
    float out;
    std::memcpy(&out, &bits, sizeof(uint32_t));
    return out;
}

static inline void parse_mpm_mantissa_bits(const std::string& float_precision, int& points_bits, int& field_bits) {
    if (float_precision.find("Full") != std::string::npos || float_precision.find("23") != std::string::npos) {
        points_bits = 23;
        field_bits = 23;
    } else if (float_precision.find("16") != std::string::npos) {
        points_bits = 15; // 15 mantissa bits + 1 implicit bit = 16-bit significand (zeros full low byte)
        field_bits = 15;
    } else {
        // Default: "12-bit Mantissa (~4 sig. digits)"
        points_bits = 15; // Preserve 16-bit significand on coordinates (full low byte zeroed)
        field_bits = 12;  // 12 mantissa bits (~4 sig. digits, 11 low bits zeroed) on telemetry fields
    }
}

void apply_mpm_bit_grooming(MPMVTKSnapshot3D& snap) {
    if (snap.is_groomed) return;
    int points_bits = 23, field_bits = 23;
    parse_mpm_mantissa_bits(snap.float_precision, points_bits, field_bits);
    auto groom_vec = [](std::vector<float>& vec, int keep_bits) {
        if (keep_bits >= 23 || vec.empty()) return;
        const size_t n = vec.size();
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < n; ++i) {
            vec[i] = bit_groom_float32(vec[i], keep_bits);
        }
    };
    groom_vec(snap.points, points_bits);
    groom_vec(snap.vel, field_bits);
    groom_vec(snap.von_mises, field_bits);
    groom_vec(snap.pressure, field_bits);
    groom_vec(snap.ep_bar, field_bits);
    groom_vec(snap.damage, field_bits);
    groom_vec(snap.temp, field_bits);
    snap.is_groomed = true;
}

template<typename T>
static std::string zlib_encode_raw_block(const T* data, size_t count, int compression_level = 6) {
    int z_level = std::clamp(compression_level, 1, 9);
    uint32_t block_size = static_cast<uint32_t>(count * sizeof(T));
    if (block_size == 0 || data == nullptr) {
        uint32_t head[4] = {0, 0, 0, 0};
        return std::string(reinterpret_cast<const char*>(head), sizeof(head));
    }
    uint32_t num_blocks = 1;
    uLongf comp_size = compressBound(block_size);
    std::string ret;
    ret.resize(sizeof(uint32_t) * 4 + comp_size);
    unsigned char* comp_ptr = reinterpret_cast<unsigned char*>(&ret[sizeof(uint32_t) * 4]);
    int z_res = compress2(comp_ptr, &comp_size, reinterpret_cast<const unsigned char*>(data), block_size, z_level);
    if (z_res != Z_OK) {
        comp_size = block_size;
        std::memcpy(comp_ptr, data, block_size);
    }
    uint32_t head[4] = {num_blocks, block_size, block_size, static_cast<uint32_t>(comp_size)};
    std::memcpy(&ret[0], head, sizeof(head));
    ret.resize(sizeof(head) + comp_size);
    return ret;
}

template<typename T>
static std::string zlib_encode_raw_block(const std::vector<T>& data, int compression_level = 6) {
    return zlib_encode_raw_block(data.data(), data.size(), compression_level);
}

static std::string zlib_encode_raw_float_block(const std::vector<float>& data, int keep_mantissa_bits, int compression_level) {
    if (keep_mantissa_bits >= 23 || data.empty()) {
        return zlib_encode_raw_block(data, compression_level);
    }
    std::vector<float> groomed(data.size());
    for (size_t i = 0; i < data.size(); ++i) {
        groomed[i] = bit_groom_float32(data[i], keep_mantissa_bits);
    }
    return zlib_encode_raw_block(groomed, compression_level);
}

template<typename T>
static std::string binary_encode(const T* data, size_t count) {
    uint32_t num_blocks = 1;
    uint32_t block_size = static_cast<uint32_t>(count * sizeof(T));
    uLongf comp_size = compressBound(block_size);
    std::vector<unsigned char> comp(comp_size);
    if (block_size > 0 && data != nullptr) {
        int z_res = compress2(comp.data(), &comp_size, reinterpret_cast<const unsigned char*>(data), block_size, Z_BEST_SPEED);
        if (z_res != Z_OK) {
            comp_size = block_size;
            std::memcpy(comp.data(), data, block_size);
        }
    } else {
        comp_size = 0;
    }

    uint32_t head[4] = {num_blocks, block_size, block_size, static_cast<uint32_t>(comp_size)};

    std::string ret;
    ret.reserve(base64_calc_size(sizeof(head)) + base64_calc_size(comp_size));
    base64_encode_append(ret, reinterpret_cast<const unsigned char*>(head), sizeof(head));
    base64_encode_append(ret, comp.data(), comp_size);
    return ret;
}

template<typename T>
static std::string binary_encode(const std::vector<T>& data) {
    return binary_encode(data.data(), data.size());
}

template<typename T>
static std::string binary_encode_vector(const std::vector<T>& v1, const std::vector<T>& v2, const std::vector<T>& v3) {
    std::vector<T> data(v1.size() * 3);
    for(size_t i = 0; i < v1.size(); ++i) {
        data[i*3]   = v1[i];
        data[i*3+1] = v2[i];
        data[i*3+2] = v3[i];
    }
    return binary_encode(data);
}

void export_vtu_1d(const std::string& filename, int n_cells, double dr, const std::vector<double>& rho, const std::vector<double>& u, const std::vector<double>& p, const std::vector<double>& E, const std::vector<double>& alpha1, const std::vector<double>& alpha2) {
    std::ofstream out(filename);
    if (!out) return;

    int num_points = n_cells + 1;
    int num_cells = n_cells;

    std::vector<float> points(num_points * 3, 0.0f);
    for (int i = 0; i <= n_cells; ++i) {
        points[i * 3] = static_cast<float>(i * dr);
    }

    std::vector<int32_t> connectivity(num_cells * 2);
    std::vector<int32_t> offsets(num_cells);
    std::vector<uint8_t> types(num_cells, 3); // VTK_LINE

    for (int i = 0; i < num_cells; ++i) {
        connectivity[i * 2] = i;
        connectivity[i * 2 + 1] = i + 1;
        offsets[i] = (i + 1) * 2;
    }

    std::vector<float> rho_f(rho.begin(), rho.end());
    std::vector<float> p_f(p.begin(), p.end());
    std::vector<float> u_f(u.begin(), u.end());
    std::vector<float> E_f(E.begin(), E.end());
    std::vector<float> a1_f(alpha1.begin(), alpha1.end());
    std::vector<float> a2_f(alpha2.begin(), alpha2.end());

    out << "<?xml version=\"1.0\"?>\n";
    out << "<VTKFile type=\"UnstructuredGrid\" version=\"0.1\" byte_order=\"LittleEndian\" header_type=\"UInt32\" compressor=\"vtkZLibDataCompressor\">\n";
    out << "  <UnstructuredGrid>\n";
    out << "    <Piece NumberOfPoints=\"" << num_points << "\" NumberOfCells=\"" << num_cells << "\">\n";

    out << "      <Points>\n";
    out << "        <DataArray type=\"Float32\" Name=\"Points\" NumberOfComponents=\"3\" format=\"binary\">\n";
    out << "          " << binary_encode(points) << "\n";
    out << "        </DataArray>\n";
    out << "      </Points>\n";

    out << "      <Cells>\n";
    out << "        <DataArray type=\"Int32\" Name=\"connectivity\" format=\"binary\">\n";
    out << "          " << binary_encode(connectivity) << "\n";
    out << "        </DataArray>\n";
    out << "        <DataArray type=\"Int32\" Name=\"offsets\" format=\"binary\">\n";
    out << "          " << binary_encode(offsets) << "\n";
    out << "        </DataArray>\n";
    out << "        <DataArray type=\"UInt8\" Name=\"types\" format=\"binary\">\n";
    out << "          " << binary_encode(types) << "\n";
    out << "        </DataArray>\n";
    out << "      </Cells>\n";

    out << "      <CellData>\n";
    out << "        <DataArray type=\"Float32\" Name=\"Density\" format=\"binary\">\n          " << binary_encode(rho_f) << "\n        </DataArray>\n";
    out << "        <DataArray type=\"Float32\" Name=\"Pressure\" format=\"binary\">\n          " << binary_encode(p_f) << "\n        </DataArray>\n";
    out << "        <DataArray type=\"Float32\" Name=\"Velocity\" format=\"binary\">\n          " << binary_encode(u_f) << "\n        </DataArray>\n";
    out << "        <DataArray type=\"Float32\" Name=\"Energy\" format=\"binary\">\n          " << binary_encode(E_f) << "\n        </DataArray>\n";
    out << "        <DataArray type=\"Float32\" Name=\"Alpha1\" format=\"binary\">\n          " << binary_encode(a1_f) << "\n        </DataArray>\n";
    out << "        <DataArray type=\"Float32\" Name=\"Alpha2\" format=\"binary\">\n          " << binary_encode(a2_f) << "\n        </DataArray>\n";
    out << "      </CellData>\n";
    out << "    </Piece>\n";
    out << "  </UnstructuredGrid>\n";
    out << "</VTKFile>\n";

    out.close();
}

void export_vtu_2d(const std::string& filename, int nr, int nz, double dr, double dz, const std::vector<double>& rho, const std::vector<double>& ur, const std::vector<double>& uz, const std::vector<double>& p, const std::vector<double>& E, const std::vector<double>& alpha1, const std::vector<double>& alpha2) {
    std::ofstream out(filename);
    if (!out) return;

    int num_points = (nr + 1) * (nz + 1);
    int num_cells = nr * nz;

    std::vector<float> points(num_points * 3, 0.0f);
    for (int j = 0; j <= nz; ++j) {
        for (int i = 0; i <= nr; ++i) {
            int pt_idx = j * (nr + 1) + i;
            points[pt_idx * 3]     = static_cast<float>(i * dr);
            points[pt_idx * 3 + 1] = static_cast<float>(j * dz);
            points[pt_idx * 3 + 2] = 0.0f;
        }
    }

    std::vector<int32_t> connectivity(num_cells * 4);
    std::vector<int32_t> offsets(num_cells);
    std::vector<uint8_t> types(num_cells, 9); // VTK_QUAD

    int cell_idx = 0;
    for (int j = 0; j < nz; ++j) {
        for (int i = 0; i < nr; ++i) {
            int p0 = j * (nr + 1) + i;
            int p1 = p0 + 1;
            int p2 = (j + 1) * (nr + 1) + i + 1;
            int p3 = (j + 1) * (nr + 1) + i;

            connectivity[cell_idx * 4]     = p0;
            connectivity[cell_idx * 4 + 1] = p1;
            connectivity[cell_idx * 4 + 2] = p2;
            connectivity[cell_idx * 4 + 3] = p3;
            offsets[cell_idx] = (cell_idx + 1) * 4;
            cell_idx++;
        }
    }

    std::vector<float> rho_f(rho.begin(), rho.end());
    std::vector<float> p_f(p.begin(), p.end());
    std::vector<float> ur_f(ur.begin(), ur.end());
    std::vector<float> uz_f(uz.begin(), uz.end());
    std::vector<float> zero_vec(rho.size(), 0.0f);
    std::vector<float> E_f(E.begin(), E.end());
    std::vector<float> a1_f(alpha1.begin(), alpha1.end());
    std::vector<float> a2_f(alpha2.begin(), alpha2.end());

    out << "<?xml version=\"1.0\"?>\n";
    out << "<VTKFile type=\"UnstructuredGrid\" version=\"0.1\" byte_order=\"LittleEndian\" header_type=\"UInt32\" compressor=\"vtkZLibDataCompressor\">\n";
    out << "  <UnstructuredGrid>\n";
    out << "    <Piece NumberOfPoints=\"" << num_points << "\" NumberOfCells=\"" << num_cells << "\">\n";

    out << "      <Points>\n";
    out << "        <DataArray type=\"Float32\" Name=\"Points\" NumberOfComponents=\"3\" format=\"binary\">\n";
    out << "          " << binary_encode(points) << "\n";
    out << "        </DataArray>\n";
    out << "      </Points>\n";

    out << "      <Cells>\n";
    out << "        <DataArray type=\"Int32\" Name=\"connectivity\" format=\"binary\">\n";
    out << "          " << binary_encode(connectivity) << "\n";
    out << "        </DataArray>\n";
    out << "        <DataArray type=\"Int32\" Name=\"offsets\" format=\"binary\">\n";
    out << "          " << binary_encode(offsets) << "\n";
    out << "        </DataArray>\n";
    out << "        <DataArray type=\"UInt8\" Name=\"types\" format=\"binary\">\n";
    out << "          " << binary_encode(types) << "\n";
    out << "        </DataArray>\n";
    out << "      </Cells>\n";

    out << "      <CellData>\n";
    out << "        <DataArray type=\"Float32\" Name=\"Density\" format=\"binary\">\n          " << binary_encode(rho_f) << "\n        </DataArray>\n";
    out << "        <DataArray type=\"Float32\" Name=\"Pressure\" format=\"binary\">\n          " << binary_encode(p_f) << "\n        </DataArray>\n";
    out << "        <DataArray type=\"Float32\" Name=\"Velocity\" NumberOfComponents=\"3\" format=\"binary\">\n          " << binary_encode_vector(ur_f, uz_f, zero_vec) << "\n        </DataArray>\n";
    out << "        <DataArray type=\"Float32\" Name=\"Energy\" format=\"binary\">\n          " << binary_encode(E_f) << "\n        </DataArray>\n";
    out << "        <DataArray type=\"Float32\" Name=\"Alpha1\" format=\"binary\">\n          " << binary_encode(a1_f) << "\n        </DataArray>\n";
    out << "        <DataArray type=\"Float32\" Name=\"Alpha2\" format=\"binary\">\n          " << binary_encode(a2_f) << "\n        </DataArray>\n";
    out << "      </CellData>\n";
    out << "    </Piece>\n";
    out << "  </UnstructuredGrid>\n";
    out << "</VTKFile>\n";

    out.close();
}

void export_vtk_particles(const std::string& filename, int num_particles,
                           const double* pos_x, const double* pos_y,
                           const double* init_pos_x, const double* init_pos_y,
                           const double* /*stress_xx*/, const double* /*stress_yy*/,
                           const double* /*stress_xy*/, const double* stress_vm) {
    std::ofstream out(filename);
    if (!out) return;

    out << "# vtk DataFile Version 3.0\n";
    out << "MPM Particle Data\n";
    out << "ASCII\n";
    out << "DATASET POLYDATA\n";

    out << "POINTS " << num_particles << " double\n";
    for (int i = 0; i < num_particles; ++i) {
        out << pos_x[i] << " " << pos_y[i] << " 0.0\n";
    }

    out << "POINT_DATA " << num_particles << "\n";
    out << "VECTORS Displacement double\n";
    for (int i = 0; i < num_particles; ++i) {
        double dx = pos_x[i] - init_pos_x[i];
        double dy = pos_y[i] - init_pos_y[i];
        out << dx << " " << dy << " 0.0\n";
    }

    out << "SCALARS von_Mises double 1\nLOOKUP_TABLE default\n";
    for (int i = 0; i < num_particles; ++i) {
        out << stress_vm[i] << "\n";
    }

    out.close();
}

void export_vtu_slice_3d_snapshot(const std::string& filename, const CFDSliceSnapshot3D& snap, const std::string& format) {
    std::ofstream out(filename);
    if (!out) return;

    std::string axis = snap.axis;
    double offset = snap.offset;
    int stride = (snap.stride > 0) ? snap.stride : 1;

    int nx = snap.nx;
    int ny = snap.ny;
    int nz = snap.nz;
    double dx = snap.dx;
    double xmin = snap.xmin;
    double ymin = snap.ymin;
    double zmin = snap.zmin;

    int w = 0, h = 0;
    if (axis == "xy") { w = (nx + stride - 1) / stride; h = (ny + stride - 1) / stride; }
    else if (axis == "xz") { w = (nx + stride - 1) / stride; h = (nz + stride - 1) / stride; }
    else { w = (ny + stride - 1) / stride; h = (nz + stride - 1) / stride; }

    int num_points = (w + 1) * (h + 1);
    int num_cells = w * h;

    std::vector<float> points(num_points * 3, 0.0f);
    for (int j = 0; j <= h; ++j) {
        for (int i = 0; i <= w; ++i) {
            int pt_idx = j * (w + 1) + i;
            if (axis == "xy") {
                points[pt_idx * 3]     = static_cast<float>(xmin + i * stride * dx);
                points[pt_idx * 3 + 1] = static_cast<float>(ymin + j * stride * dx);
                points[pt_idx * 3 + 2] = static_cast<float>(offset);
            } else if (axis == "xz") {
                points[pt_idx * 3]     = static_cast<float>(xmin + i * stride * dx);
                points[pt_idx * 3 + 1] = static_cast<float>(offset);
                points[pt_idx * 3 + 2] = static_cast<float>(zmin + j * stride * dx);
            } else { // "yz"
                points[pt_idx * 3]     = static_cast<float>(offset);
                points[pt_idx * 3 + 1] = static_cast<float>(ymin + i * stride * dx);
                points[pt_idx * 3 + 2] = static_cast<float>(zmin + j * stride * dx);
            }
        }
    }

    std::vector<int32_t> connectivity(num_cells * 4);
    std::vector<int32_t> offsets(num_cells);
    std::vector<uint8_t> types(num_cells, 9); // VTK_QUAD

    int cell_idx = 0;
    for (int j = 0; j < h; ++j) {
        for (int i = 0; i < w; ++i) {
            int p0 = j * (w + 1) + i;
            int p1 = p0 + 1;
            int p2 = (j + 1) * (w + 1) + i + 1;
            int p3 = (j + 1) * (w + 1) + i;

            connectivity[cell_idx * 4]     = p0;
            connectivity[cell_idx * 4 + 1] = p1;
            connectivity[cell_idx * 4 + 2] = p2;
            connectivity[cell_idx * 4 + 3] = p3;
            offsets[cell_idx] = (cell_idx + 1) * 4;
            cell_idx++;
        }
    }

    out << "<?xml version=\"1.0\"?>\n";
    if (format == "ASCII") {
        out << "<VTKFile type=\"UnstructuredGrid\" version=\"0.1\" byte_order=\"LittleEndian\">\n";
    } else {
        out << "<VTKFile type=\"UnstructuredGrid\" version=\"0.1\" byte_order=\"LittleEndian\" header_type=\"UInt32\" compressor=\"vtkZLibDataCompressor\">\n";
    }
    out << "  <UnstructuredGrid>\n";
    out << "    <Piece NumberOfPoints=\"" << num_points << "\" NumberOfCells=\"" << num_cells << "\">\n";

    // Write Points
    out << "      <Points>\n";
    if (format == "ASCII") {
        out << "        <DataArray type=\"Float32\" Name=\"Points\" NumberOfComponents=\"3\" format=\"ascii\">\n          ";
        for (float v : points) out << v << " ";
        out << "\n        </DataArray>\n";
    } else {
        out << "        <DataArray type=\"Float32\" Name=\"Points\" NumberOfComponents=\"3\" format=\"binary\">\n";
        out << "          " << binary_encode(points) << "\n";
        out << "        </DataArray>\n";
    }
    out << "      </Points>\n";

    // Write Cells
    out << "      <Cells>\n";
    if (format == "ASCII") {
        out << "        <DataArray type=\"Int32\" Name=\"connectivity\" format=\"ascii\">\n          ";
        for (int32_t v : connectivity) out << v << " ";
        out << "\n        </DataArray>\n";
        out << "        <DataArray type=\"Int32\" Name=\"offsets\" format=\"ascii\">\n          ";
        for (int32_t v : offsets) out << v << " ";
        out << "\n        </DataArray>\n";
        out << "        <DataArray type=\"UInt8\" Name=\"types\" format=\"ascii\">\n          ";
        for (uint8_t v : types) out << (int)v << " ";
        out << "\n        </DataArray>\n";
    } else {
        out << "        <DataArray type=\"Int32\" Name=\"connectivity\" format=\"binary\">\n";
        out << "          " << binary_encode(connectivity) << "\n";
        out << "        </DataArray>\n";
        out << "        <DataArray type=\"Int32\" Name=\"offsets\" format=\"binary\">\n";
        out << "          " << binary_encode(offsets) << "\n";
        out << "        </DataArray>\n";
        out << "        <DataArray type=\"UInt8\" Name=\"types\" format=\"binary\">\n";
        out << "          " << binary_encode(types) << "\n";
        out << "        </DataArray>\n";
    }
    out << "      </Cells>\n";

    // Cell Data
    out << "      <CellData>\n";
    auto writeData = [&](const std::string& name, const std::vector<float>& data) {
        if (data.empty()) return;
        if (format == "ASCII") {
            out << "        <DataArray type=\"Float32\" Name=\"" << name << "\" format=\"ascii\">\n          ";
            for (float v : data) out << v << " ";
            out << "\n        </DataArray>\n";
        } else {
            out << "        <DataArray type=\"Float32\" Name=\"" << name << "\" format=\"binary\">\n          "
                << binary_encode(data) << "\n        </DataArray>\n";
        }
    };

    if (snap.has_p) writeData("Pressure", snap.p);
    if (snap.has_overpressure) writeData("Peak_Overpressure", snap.overpressure);
    if (snap.has_impulse) writeData("Peak_Impulse", snap.impulse);
    if (snap.has_rho) writeData("Density", snap.rho);
    if (snap.has_vel) writeData("Velocity", snap.vel);
    if (snap.has_E) writeData("Energy", snap.E);
    if (snap.has_reacted) writeData("Reacted_Explosive", snap.reacted);
    if (snap.has_unreacted) writeData("Unreacted_Explosive", snap.unreacted);
    if (snap.has_air) writeData("Air", snap.air);
    if (snap.has_solid) writeData("Solid", snap.solid);
    if (snap.has_materials) writeData("Material_ID", snap.materials);
    if (snap.has_water) writeData("Phase_Water", snap.water);
    if (snap.has_soil) writeData("Phase_Soil", snap.soil);
    if (snap.has_temp) writeData("Temperature", snap.temp);
    if (snap.has_afterburn_rate) writeData("Afterburn_Rate", snap.afterburn_rate);
    if (snap.has_fuel_density) writeData("Fuel_Density", snap.fuel_density);

    out << "      </CellData>\n";
    out << "    </Piece>\n";
    out << "  </UnstructuredGrid>\n";
    out << "</VTKFile>\n";

    out.close();
}

void export_vtu_slice_3d(const std::string& filename, const CFDSolver3D& solver, const Slice3D& slice, const std::string& format,
                         bool has_p, bool has_rho, bool has_vel, bool has_E,
                         bool has_reacted, bool has_unreacted, bool has_air,
                         bool has_solid, bool has_overpressure, bool has_impulse,
                         int slice_stride) {
    solver.invalidateTileCache();

    CFDSliceSnapshot3D snap;
    snap.axis = slice.axis;
    snap.offset = slice.offset;
    snap.stride = (slice_stride > 0) ? slice_stride : (slice.stride > 0 ? slice.stride : 1);
    snap.nx = solver.getNx();
    snap.ny = solver.getNy();
    snap.nz = solver.getNz();
    snap.dx = solver.getCellSize();
    snap.xmin = solver.getXMin();
    snap.ymin = solver.getYMin();
    snap.zmin = solver.getZMin();

    snap.has_p = has_p;
    snap.has_rho = has_rho;
    snap.has_vel = has_vel;
    snap.has_E = has_E;
    snap.has_reacted = has_reacted;
    snap.has_unreacted = has_unreacted;
    snap.has_air = has_air;
    snap.has_solid = has_solid;
    snap.has_overpressure = has_overpressure;
    snap.has_impulse = has_impulse;

    Slice3D slice_query = slice;
    slice_query.stride = snap.stride;

    if (has_rho) { slice_query.quantities = { "density" }; snap.rho = solver.extractSlice(slice_query); }
    if (has_p) { slice_query.quantities = { "pressure" }; snap.p = solver.extractSlice(slice_query); }
    if (has_vel) { slice_query.quantities = { "velocity" }; snap.vel = solver.extractSlice(slice_query); }
    if (has_E) { slice_query.quantities = { "energy" }; snap.E = solver.extractSlice(slice_query); }
    if (has_reacted) { slice_query.quantities = { "species1" }; snap.reacted = solver.extractSlice(slice_query); }
    if (has_unreacted) { slice_query.quantities = { "species2" }; snap.unreacted = solver.extractSlice(slice_query); }
    if (has_air) { slice_query.quantities = { "species3" }; snap.air = solver.extractSlice(slice_query); }
    if (has_solid) { slice_query.quantities = { "solid" }; snap.solid = solver.extractSlice(slice_query); }
    if (has_overpressure) { slice_query.quantities = { "overpressure" }; snap.overpressure = solver.extractSlice(slice_query); }
    if (has_impulse) { slice_query.quantities = { "impulse" }; snap.impulse = solver.extractSlice(slice_query); }

    export_vtu_slice_3d_snapshot(filename, snap, format);
}

void export_vtu_volume_3d_snapshot(const std::string& filename, const CFDVolumeSnapshot3D& snap, const std::string& format) {
    std::ofstream out(filename);
    if (!out) return;

    int nx = snap.nx;
    int ny = snap.ny;
    int nz = snap.nz;
    double cellSize = snap.cellSize;
    double xmin = snap.xmin;
    double ymin = snap.ymin;
    double zmin = snap.zmin;
    int stride = std::max(1, snap.stride);

    int i_start = 0, i_end = nx;
    int j_start = 0, j_end = ny;
    int k_start = 0, k_end = nz;

    if (snap.roi_enabled) {
        i_start = snap.i_start;
        i_end   = snap.i_end;
        j_start = snap.j_start;
        j_end   = snap.j_end;
        k_start = snap.k_start;
        k_end   = snap.k_end;
    }

    int nx_sub = (snap.nx_sub > 0) ? snap.nx_sub : ((i_end - i_start + stride - 1) / stride);
    int ny_sub = (snap.ny_sub > 0) ? snap.ny_sub : ((j_end - j_start + stride - 1) / stride);
    int nz_sub = (snap.nz_sub > 0) ? snap.nz_sub : ((k_end - k_start + stride - 1) / stride);

    if (nx_sub <= 0 || ny_sub <= 0 || nz_sub <= 0) return;

    int num_points = (nx_sub + 1) * (ny_sub + 1) * (nz_sub + 1);
    int num_cells = nx_sub * ny_sub * nz_sub;

    std::vector<float> points(num_points * 3);
    for (int k = 0; k <= nz_sub; ++k) {
        for (int j = 0; j <= ny_sub; ++j) {
            for (int i = 0; i <= nx_sub; ++i) {
                int pt_idx = i + j * (nx_sub + 1) + k * (nx_sub + 1) * (ny_sub + 1);
                points[pt_idx * 3]     = static_cast<float>(xmin + (i_start + i * stride) * cellSize);
                points[pt_idx * 3 + 1] = static_cast<float>(ymin + (j_start + j * stride) * cellSize);
                points[pt_idx * 3 + 2] = static_cast<float>(zmin + (k_start + k * stride) * cellSize);
            }
        }
    }

    std::vector<int32_t> connectivity(num_cells * 8);
    std::vector<int32_t> offsets(num_cells);
    std::vector<uint8_t> types(num_cells, 12); // VTK_HEXAHEDRON (12)

    for (int k = 0; k < nz_sub; ++k) {
        for (int j = 0; j < ny_sub; ++j) {
            for (int i = 0; i < nx_sub; ++i) {
                int c_idx = i + j * nx_sub + k * nx_sub * ny_sub;
                int p0 = i + j * (nx_sub + 1) + k * (nx_sub + 1) * (ny_sub + 1);
                int p1 = p0 + 1;
                int p2 = p0 + 1 + (nx_sub + 1);
                int p3 = p0 + (nx_sub + 1);
                int p4 = p0 + (nx_sub + 1) * (ny_sub + 1);
                int p5 = p4 + 1;
                int p6 = p4 + 1 + (nx_sub + 1);
                int p7 = p4 + (nx_sub + 1);

                connectivity[c_idx * 8]     = p0;
                connectivity[c_idx * 8 + 1] = p1;
                connectivity[c_idx * 8 + 2] = p2;
                connectivity[c_idx * 8 + 3] = p3;
                connectivity[c_idx * 8 + 4] = p4;
                connectivity[c_idx * 8 + 5] = p5;
                connectivity[c_idx * 8 + 6] = p6;
                connectivity[c_idx * 8 + 7] = p7;

                offsets[c_idx] = (c_idx + 1) * 8;
            }
        }
    }

    out << "<?xml version=\"1.0\"?>\n";
    if (format == "ASCII") {
        out << "<VTKFile type=\"UnstructuredGrid\" version=\"0.1\" byte_order=\"LittleEndian\">\n";
    } else {
        out << "<VTKFile type=\"UnstructuredGrid\" version=\"0.1\" byte_order=\"LittleEndian\" header_type=\"UInt32\" compressor=\"vtkZLibDataCompressor\">\n";
    }
    out << "  <UnstructuredGrid>\n";
    out << "    <Piece NumberOfPoints=\"" << num_points << "\" NumberOfCells=\"" << num_cells << "\">\n";

    out << "      <Points>\n";
    if (format == "ASCII") {
        out << "        <DataArray type=\"Float32\" Name=\"Points\" NumberOfComponents=\"3\" format=\"ascii\">\n          ";
        for (float v : points) out << v << " ";
        out << "\n        </DataArray>\n";
    } else {
        out << "        <DataArray type=\"Float32\" Name=\"Points\" NumberOfComponents=\"3\" format=\"binary\">\n";
        out << "          " << binary_encode(points) << "\n";
        out << "        </DataArray>\n";
    }
    out << "      </Points>\n";

    points.clear(); points.shrink_to_fit();

    out << "      <Cells>\n";
    if (format == "ASCII") {
        out << "        <DataArray type=\"Int32\" Name=\"connectivity\" format=\"ascii\">\n          ";
        for (int32_t v : connectivity) out << v << " ";
        out << "\n        </DataArray>\n";
        out << "        <DataArray type=\"Int32\" Name=\"offsets\" format=\"ascii\">\n          ";
        for (int32_t v : offsets) out << v << " ";
        out << "\n        </DataArray>\n";
        out << "        <DataArray type=\"UInt8\" Name=\"types\" format=\"ascii\">\n          ";
        for (uint8_t v : types) out << (int)v << " ";
        out << "\n        </DataArray>\n";
    } else {
        out << "        <DataArray type=\"Int32\" Name=\"connectivity\" format=\"binary\">\n";
        out << "          " << binary_encode(connectivity) << "\n";
        out << "        </DataArray>\n";
        out << "        <DataArray type=\"Int32\" Name=\"offsets\" format=\"binary\">\n";
        out << "          " << binary_encode(offsets) << "\n";
        out << "        </DataArray>\n";
        out << "        <DataArray type=\"UInt8\" Name=\"types\" format=\"binary\">\n";
        out << "          " << binary_encode(types) << "\n";
        out << "        </DataArray>\n";
    }
    out << "      </Cells>\n";

    connectivity.clear(); connectivity.shrink_to_fit();
    offsets.clear(); offsets.shrink_to_fit();
    types.clear(); types.shrink_to_fit();

    out << "      <CellData>\n";
    auto writeData = [&](const std::string& name, const std::vector<float>& data) {
        if (data.empty()) return;
        if (format == "ASCII") {
            out << "        <DataArray type=\"Float32\" Name=\"" << name << "\" format=\"ascii\">\n          ";
            for (float v : data) out << v << " ";
            out << "\n        </DataArray>\n";
        } else {
            out << "        <DataArray type=\"Float32\" Name=\"" << name << "\" format=\"binary\">\n          "
                << binary_encode(data) << "\n        </DataArray>\n";
        }
    };

    if (snap.has_p) writeData("Pressure", snap.p);
    if (snap.has_overpressure) writeData("Peak_Overpressure", snap.overpressure);
    if (snap.has_impulse) writeData("Peak_Impulse", snap.impulse);
    if (snap.has_rho) writeData("Density", snap.rho);
    if (snap.has_vel) writeData("Velocity", snap.vel);
    if (snap.has_E) writeData("Energy", snap.E);
    if (snap.has_reacted) writeData("Reacted_Explosive", snap.reacted);
    if (snap.has_unreacted) writeData("Unreacted_Explosive", snap.unreacted);
    if (snap.has_air) writeData("Air", snap.air);
    if (snap.has_solid) writeData("Solid", snap.solid);
    if (snap.has_materials) writeData("Material_ID", snap.materials);
    if (snap.has_water) writeData("Phase_Water", snap.water);
    if (snap.has_soil) writeData("Phase_Soil", snap.soil);
    if (snap.has_temp) writeData("Temperature", snap.temp);
    if (snap.has_afterburn_rate) writeData("Afterburn_Rate", snap.afterburn_rate);
    if (snap.has_fuel_density) writeData("Fuel_Density", snap.fuel_density);

    out << "      </CellData>\n";
    out << "    </Piece>\n";
    out << "  </UnstructuredGrid>\n";
    out << "</VTKFile>\n";

    out.close();
}

void export_vts_cfd_3d_snapshot(const std::string& filename, const CFDVolumeSnapshot3D& snap, const std::string& format) {
    std::ofstream out(filename);
    if (!out) return;

    int nx = snap.nx;
    int ny = snap.ny;
    int nz = snap.nz;
    double cellSize = snap.cellSize;
    double xmin = snap.xmin;
    double ymin = snap.ymin;
    double zmin = snap.zmin;
    int stride = std::max(1, snap.stride);

    int i_start = 0, i_end = nx;
    int j_start = 0, j_end = ny;
    int k_start = 0, k_end = nz;

    if (snap.roi_enabled) {
        i_start = snap.i_start;
        i_end   = snap.i_end;
        j_start = snap.j_start;
        j_end   = snap.j_end;
        k_start = snap.k_start;
        k_end   = snap.k_end;
    }

    int nx_sub = (snap.nx_sub > 0) ? snap.nx_sub : ((i_end - i_start + stride - 1) / stride);
    int ny_sub = (snap.ny_sub > 0) ? snap.ny_sub : ((j_end - j_start + stride - 1) / stride);
    int nz_sub = (snap.nz_sub > 0) ? snap.nz_sub : ((k_end - k_start + stride - 1) / stride);

    if (nx_sub <= 0 || ny_sub <= 0 || nz_sub <= 0) return;

    int num_points = (nx_sub + 1) * (ny_sub + 1) * (nz_sub + 1);
    int num_cells = nx_sub * ny_sub * nz_sub;

    std::vector<float> points;
    points.reserve(num_points * 3);
    for (int k = 0; k <= nz_sub; ++k) {
        float z = static_cast<float>(zmin + (k_start + k * stride) * cellSize);
        for (int j = 0; j <= ny_sub; ++j) {
            float y = static_cast<float>(ymin + (j_start + j * stride) * cellSize);
            for (int i = 0; i <= nx_sub; ++i) {
                float x = static_cast<float>(xmin + (i_start + i * stride) * cellSize);
                points.push_back(x);
                points.push_back(y);
                points.push_back(z);
            }
        }
    }

    out << "<?xml version=\"1.0\"?>\n";
    if (format == "ASCII") {
        out << "<VTKFile type=\"StructuredGrid\" version=\"0.1\" byte_order=\"LittleEndian\">\n";
    } else {
        out << "<VTKFile type=\"StructuredGrid\" version=\"0.1\" byte_order=\"LittleEndian\" header_type=\"UInt32\" compressor=\"vtkZLibDataCompressor\">\n";
    }
    out << "  <StructuredGrid WholeExtent=\"0 " << nx_sub << " 0 " << ny_sub << " 0 " << nz_sub << "\">\n";
    out << "    <Piece Extent=\"0 " << nx_sub << " 0 " << ny_sub << " 0 " << nz_sub << "\">\n";

    out << "      <Points>\n";
    if (format == "ASCII") {
        out << "        <DataArray type=\"Float32\" Name=\"Points\" NumberOfComponents=\"3\" format=\"ascii\">\n          ";
        for (float v : points) out << v << " ";
        out << "\n        </DataArray>\n";
    } else {
        out << "        <DataArray type=\"Float32\" Name=\"Points\" NumberOfComponents=\"3\" format=\"binary\">\n          "
            << binary_encode(points) << "\n        </DataArray>\n";
    }
    out << "      </Points>\n";

    out << "      <CellData>\n";
    auto writeData = [&](const std::string& name, const std::vector<float>& data) {
        if (data.empty()) return;
        int comps = (data.size() == static_cast<size_t>(num_cells * 3)) ? 3 : 1;
        if (format == "ASCII") {
            out << "        <DataArray type=\"Float32\" Name=\"" << name << "\"";
            if (comps > 1) out << " NumberOfComponents=\"" << comps << "\"";
            out << " format=\"ascii\">\n          ";
            for (float v : data) out << v << " ";
            out << "\n        </DataArray>\n";
        } else {
            out << "        <DataArray type=\"Float32\" Name=\"" << name << "\"";
            if (comps > 1) out << " NumberOfComponents=\"" << comps << "\"";
            out << " format=\"binary\">\n          "
                << binary_encode(data) << "\n        </DataArray>\n";
        }
    };

    if (snap.has_p) writeData("Pressure", snap.p);
    if (snap.has_overpressure) writeData("Peak_Overpressure", snap.overpressure);
    if (snap.has_impulse) writeData("Peak_Impulse", snap.impulse);
    if (snap.has_rho) writeData("Density", snap.rho);
    if (snap.has_vel) writeData("Velocity", snap.vel);
    if (snap.has_E) writeData("Energy", snap.E);
    if (snap.has_reacted) writeData("Reacted_Explosive", snap.reacted);
    if (snap.has_unreacted) writeData("Unreacted_Explosive", snap.unreacted);
    if (snap.has_air) writeData("Air", snap.air);
    if (snap.has_solid) writeData("Solid", snap.solid);
    if (snap.has_materials) writeData("Material_ID", snap.materials);
    if (snap.has_water) writeData("Phase_Water", snap.water);
    if (snap.has_soil) writeData("Phase_Soil", snap.soil);
    if (snap.has_temp) writeData("Temperature", snap.temp);
    if (snap.has_afterburn_rate) writeData("Afterburn_Rate", snap.afterburn_rate);
    if (snap.has_fuel_density) writeData("Fuel_Density", snap.fuel_density);

    out << "      </CellData>\n";
    out << "    </Piece>\n";
    out << "  </StructuredGrid>\n";
    out << "</VTKFile>\n";
    out.close();
}

void export_vts_mpm_density_grid_snapshot(const std::string& filename, const MPMDensityGridSnapshot3D& snap, const std::string& format) {
    std::ofstream out(filename);
    if (!out) return;

    int nx = snap.nx;
    int ny = snap.ny;
    int nz = snap.nz;
    double dx = snap.dx;
    double dy = snap.dy;
    double dz = snap.dz;
    double xmin = snap.xmin;
    double ymin = snap.ymin;
    double zmin = snap.zmin;
    int stride = std::max(1, snap.stride);

    int i_start = 0, i_end = nx;
    int j_start = 0, j_end = ny;
    int k_start = 0, k_end = nz;

    if (snap.roi_enabled) {
        i_start = snap.i_start;
        i_end   = snap.i_end;
        j_start = snap.j_start;
        j_end   = snap.j_end;
        k_start = snap.k_start;
        k_end   = snap.k_end;
    }

    int nx_sub = (snap.nx_sub > 0) ? snap.nx_sub : ((i_end - i_start + stride - 1) / stride);
    int ny_sub = (snap.ny_sub > 0) ? snap.ny_sub : ((j_end - j_start + stride - 1) / stride);
    int nz_sub = (snap.nz_sub > 0) ? snap.nz_sub : ((k_end - k_start + stride - 1) / stride);

    if (nx_sub <= 0 || ny_sub <= 0 || nz_sub <= 0) return;

    int num_points = (nx_sub + 1) * (ny_sub + 1) * (nz_sub + 1);
    int num_cells = nx_sub * ny_sub * nz_sub;

    std::vector<float> points;
    points.reserve(num_points * 3);
    for (int k = 0; k <= nz_sub; ++k) {
        float z = static_cast<float>(zmin + (k_start + k * stride) * dz);
        for (int j = 0; j <= ny_sub; ++j) {
            float y = static_cast<float>(ymin + (j_start + j * stride) * dy);
            for (int i = 0; i <= nx_sub; ++i) {
                float x = static_cast<float>(xmin + (i_start + i * stride) * dx);
                points.push_back(x);
                points.push_back(y);
                points.push_back(z);
            }
        }
    }

    // Interpolate cell values to points for immediate ParaView Contour/Isosurface extraction
    std::vector<float> pt_particle_density;
    std::vector<float> pt_mass_density;
    if (!snap.particle_count.empty() && snap.particle_count.size() == static_cast<size_t>(num_cells)) {
        pt_particle_density.assign(num_points, 0.0f);
        if (!snap.mass_density.empty() && snap.mass_density.size() == static_cast<size_t>(num_cells)) {
            pt_mass_density.assign(num_points, 0.0f);
        }
        #pragma omp parallel for collapse(2) schedule(static)
        for (int k = 0; k <= nz_sub; ++k) {
            for (int j = 0; j <= ny_sub; ++j) {
                for (int i = 0; i <= nx_sub; ++i) {
                    int p_idx = i + j * (nx_sub + 1) + k * (nx_sub + 1) * (ny_sub + 1);
                    float sum_cnt = 0.0f;
                    float sum_rho = 0.0f;
                    int n_adj = 0;
                    for (int dk = -1; dk <= 0; ++dk) {
                        int ck = k + dk;
                        if (ck < 0 || ck >= nz_sub) continue;
                        for (int dj = -1; dj <= 0; ++dj) {
                            int cj = j + dj;
                            if (cj < 0 || cj >= ny_sub) continue;
                            for (int di = -1; di <= 0; ++di) {
                                int ci = i + di;
                                if (ci < 0 || ci >= nx_sub) continue;
                                size_t c_idx = (static_cast<size_t>(ci) * ny_sub + cj) * nz_sub + ck;
                                sum_cnt += snap.particle_count[c_idx];
                                if (!pt_mass_density.empty()) {
                                    sum_rho += snap.mass_density[c_idx];
                                }
                                ++n_adj;
                            }
                        }
                    }
                    if (n_adj > 0) {
                        pt_particle_density[p_idx] = sum_cnt / static_cast<float>(n_adj);
                        if (!pt_mass_density.empty()) {
                            pt_mass_density[p_idx] = sum_rho / static_cast<float>(n_adj);
                        }
                    }
                }
            }
        }
    }

    out << "<?xml version=\"1.0\"?>\n";
    if (format == "ASCII") {
        out << "<VTKFile type=\"StructuredGrid\" version=\"0.1\" byte_order=\"LittleEndian\">\n";
    } else {
        out << "<VTKFile type=\"StructuredGrid\" version=\"0.1\" byte_order=\"LittleEndian\" header_type=\"UInt32\" compressor=\"vtkZLibDataCompressor\">\n";
    }

    out << "  <StructuredGrid WholeExtent=\"0 " << nx_sub << " 0 " << ny_sub << " 0 " << nz_sub << "\">\n";
    out << "    <Piece Extent=\"0 " << nx_sub << " 0 " << ny_sub << " 0 " << nz_sub << "\">\n";

    // 1. Point Coordinates
    out << "      <Points>\n";
    if (format == "ASCII") {
        out << "        <DataArray type=\"Float32\" Name=\"Points\" NumberOfComponents=\"3\" format=\"ascii\">\n          ";
        for (float v : points) out << v << " ";
        out << "\n        </DataArray>\n";
    } else {
        out << "        <DataArray type=\"Float32\" Name=\"Points\" NumberOfComponents=\"3\" format=\"binary\">\n          "
            << binary_encode(points) << "\n        </DataArray>\n";
    }
    out << "      </Points>\n";

    int points_bits = 23, field_bits = 23;
    parse_mpm_mantissa_bits(snap.float_precision, points_bits, field_bits);

    auto writeArray = [&](const std::string& name, const std::vector<float>& data) {
        if (data.empty()) return;
        if (format == "ASCII") {
            out << "        <DataArray type=\"Float32\" Name=\"" << name << "\" format=\"ascii\">\n          ";
            for (float v : data) out << v << " ";
            out << "\n        </DataArray>\n";
        } else {
            if (field_bits < 23) {
                std::vector<float> groomed(data.size());
                #pragma omp parallel for schedule(static)
                for (size_t idx = 0; idx < data.size(); ++idx) {
                    groomed[idx] = bit_groom_float32(data[idx], field_bits);
                }
                out << "        <DataArray type=\"Float32\" Name=\"" << name << "\" format=\"binary\">\n          "
                    << binary_encode(groomed) << "\n        </DataArray>\n";
            } else {
                out << "        <DataArray type=\"Float32\" Name=\"" << name << "\" format=\"binary\">\n          "
                    << binary_encode(data) << "\n        </DataArray>\n";
            }
        }
    };

    // 2. PointData (Enables 1-click Isosurface / Contour in ParaView)
    out << "      <PointData Scalars=\"Particle_Density\">\n";
    if (!pt_particle_density.empty()) writeArray("Particle_Density", pt_particle_density);
    if (!pt_mass_density.empty()) writeArray("Mass_Density", pt_mass_density);
    out << "      </PointData>\n";

    // 3. CellData (Cell-discrete counts and densities)
    out << "      <CellData Scalars=\"Particle_Count\">\n";
    if (!snap.particle_count.empty()) writeArray("Particle_Count", snap.particle_count);
    if (!snap.mass_density.empty()) writeArray("Cell_Mass_Density", snap.mass_density);
    out << "      </CellData>\n";

    out << "    </Piece>\n";
    out << "  </StructuredGrid>\n";
    out << "</VTKFile>\n";
    out.close();
}

void export_vtu_volume_3d(const std::string& filename, const CFDSolver3D& solver, const std::string& format,
                          bool has_p, bool has_rho, bool has_vel, bool has_E,
                          bool has_reacted, bool has_unreacted, bool has_air,
                          bool has_solid, bool has_overpressure, bool has_impulse,
                          bool roi_enabled, double roi_xmin, double roi_xmax,
                          double roi_ymin, double roi_ymax,
                          double roi_zmin, double roi_zmax,
                          int volume_stride) {
    solver.invalidateTileCache();

    CFDVolumeSnapshot3D snap;
    snap.nx = solver.getNx();
    snap.ny = solver.getNy();
    snap.nz = solver.getNz();
    snap.cellSize = solver.getCellSize();
    snap.xmin = solver.getXMin();
    snap.ymin = solver.getYMin();
    snap.zmin = solver.getZMin();
    snap.stride = std::max(1, volume_stride);
    snap.roi_enabled = roi_enabled;
    snap.roi_xmin = roi_xmin; snap.roi_xmax = roi_xmax;
    snap.roi_ymin = roi_ymin; snap.roi_ymax = roi_ymax;
    snap.roi_zmin = roi_zmin; snap.roi_zmax = roi_zmax;

    snap.has_p = has_p;
    snap.has_rho = has_rho;
    snap.has_vel = has_vel;
    snap.has_E = has_E;
    snap.has_reacted = has_reacted;
    snap.has_unreacted = has_unreacted;
    snap.has_air = has_air;
    snap.has_solid = has_solid;
    snap.has_overpressure = has_overpressure;
    snap.has_impulse = has_impulse;

    if (!snap.roi_enabled) {
        Slice3D vol_query;
        vol_query.axis = "volume";
        vol_query.stride = snap.stride;
        if (has_rho) { vol_query.quantities = { "density" }; snap.rho = solver.extractSlice(vol_query); }
        if (has_p) { vol_query.quantities = { "pressure" }; snap.p = solver.extractSlice(vol_query); }
        if (has_vel) { vol_query.quantities = { "velocity" }; snap.vel = solver.extractSlice(vol_query); }
        if (has_E) { vol_query.quantities = { "energy" }; snap.E = solver.extractSlice(vol_query); }
        if (has_reacted) { vol_query.quantities = { "species1" }; snap.reacted = solver.extractSlice(vol_query); }
        if (has_unreacted) { vol_query.quantities = { "species2" }; snap.unreacted = solver.extractSlice(vol_query); }
        if (has_air) { vol_query.quantities = { "species3" }; snap.air = solver.extractSlice(vol_query); }
        if (snap.has_solid) { vol_query.quantities = { "solid" }; snap.solid = solver.extractSlice(vol_query); }
        if (has_overpressure) { vol_query.quantities = { "overpressure" }; snap.overpressure = solver.extractSlice(vol_query); }
        if (has_impulse) { vol_query.quantities = { "impulse" }; snap.impulse = solver.extractSlice(vol_query); }
    } else {
        int i_start = std::clamp(static_cast<int>(std::floor((snap.roi_xmin - snap.xmin) / snap.cellSize)), 0, snap.nx - 1);
        int i_end   = std::clamp(static_cast<int>(std::ceil((snap.roi_xmax - snap.xmin) / snap.cellSize)), i_start + 1, snap.nx);
        int j_start = std::clamp(static_cast<int>(std::floor((snap.roi_ymin - snap.ymin) / snap.cellSize)), 0, snap.ny - 1);
        int j_end   = std::clamp(static_cast<int>(std::ceil((snap.roi_ymax - snap.ymin) / snap.cellSize)), j_start + 1, snap.ny);
        int k_start = std::clamp(static_cast<int>(std::floor((snap.roi_zmin - snap.zmin) / snap.cellSize)), 0, snap.nz - 1);
        int k_end   = std::clamp(static_cast<int>(std::ceil((snap.roi_zmax - snap.zmin) / snap.cellSize)), k_start + 1, snap.nz);

        snap.i_start = i_start; snap.i_end = i_end;
        snap.j_start = j_start; snap.j_end = j_end;
        snap.k_start = k_start; snap.k_end = k_end;
        snap.nx_sub = (i_end - i_start + snap.stride - 1) / snap.stride;
        snap.ny_sub = (j_end - j_start + snap.stride - 1) / snap.stride;
        snap.nz_sub = (k_end - k_start + snap.stride - 1) / snap.stride;
        int num_cells = snap.nx_sub * snap.ny_sub * snap.nz_sub;

        if (has_p) snap.p.resize(num_cells);
        if (has_rho) snap.rho.resize(num_cells);
        if (has_vel) snap.vel.resize(num_cells);
        if (has_E) snap.E.resize(num_cells);
        if (has_reacted) snap.reacted.resize(num_cells);
        if (has_unreacted) snap.unreacted.resize(num_cells);
        if (has_air) snap.air.resize(num_cells);
        if (snap.has_solid) snap.solid.resize(num_cells);
        if (has_overpressure) snap.overpressure.resize(num_cells);
        if (has_impulse) snap.impulse.resize(num_cells);

        for (int k = 0; k < snap.nz_sub; ++k) {
            for (int j = 0; j < snap.ny_sub; ++j) {
                for (int i = 0; i < snap.nx_sub; ++i) {
                    int c_idx = i + j * snap.nx_sub + k * snap.nx_sub * snap.ny_sub;
                    int gx = std::min(snap.nx - 1, i_start + i * snap.stride);
                    int gy = std::min(snap.ny - 1, j_start + j * snap.stride);
                    int gz = std::min(snap.nz - 1, k_start + k * snap.stride);
                    auto vals = solver.getCellValues(gx, gy, gz);
                    if (has_p && vals.size() > 0) snap.p[c_idx] = vals[0];
                    if (has_rho && vals.size() > 1) snap.rho[c_idx] = vals[1];
                    if (has_vel && vals.size() > 2) snap.vel[c_idx] = vals[2];
                    if (has_E && vals.size() > 3) snap.E[c_idx] = vals[3];
                    if (has_reacted && vals.size() > 4) snap.reacted[c_idx] = vals[4];
                    if (has_unreacted && vals.size() > 5) snap.unreacted[c_idx] = vals[5];
                    if (has_air && vals.size() > 6) snap.air[c_idx] = vals[6];
                    if (snap.has_solid && vals.size() > 7) snap.solid[c_idx] = vals[7];
                    if (has_overpressure && vals.size() > 8) snap.overpressure[c_idx] = vals[8];
                    if (has_impulse && vals.size() > 9) snap.impulse[c_idx] = vals[9];
                }
            }
        }
    }

    export_vtu_volume_3d_snapshot(filename, snap, format);
}

void export_vtu_amr_2d(const std::string& filename,
                       const std::vector<double>& points,
                       const std::vector<int32_t>& connectivity,
                       const std::vector<int32_t>& offsets,
                       const std::vector<uint8_t>& types,
                       const std::vector<double>& rho,
                       const std::vector<double>& ur,
                       const std::vector<double>& uz,
                       const std::vector<double>& p,
                       const std::vector<double>& level) {
    std::ofstream out(filename);
    if (!out) return;

    int num_points = static_cast<int>(points.size() / 3);
    int num_cells = static_cast<int>(offsets.size());

    std::vector<float> points_f(points.begin(), points.end());
    std::vector<float> rho_f(rho.begin(), rho.end());
    std::vector<float> ur_f(ur.begin(), ur.end());
    std::vector<float> uz_f(uz.begin(), uz.end());
    std::vector<float> p_f(p.begin(), p.end());
    std::vector<float> level_f(level.begin(), level.end());

    out << "<?xml version=\"1.0\"?>\n";
    out << "<VTKFile type=\"UnstructuredGrid\" version=\"0.1\" byte_order=\"LittleEndian\" header_type=\"UInt32\" compressor=\"vtkZLibDataCompressor\">\n";
    out << "  <UnstructuredGrid>\n";
    out << "    <Piece NumberOfPoints=\"" << num_points << "\" NumberOfCells=\"" << num_cells << "\">\n";

    out << "      <Points>\n";
    out << "        <DataArray type=\"Float32\" Name=\"Points\" NumberOfComponents=\"3\" format=\"binary\">\n";
    out << "          " << binary_encode(points_f) << "\n";
    out << "        </DataArray>\n";
    out << "      </Points>\n";

    out << "      <Cells>\n";
    out << "        <DataArray type=\"Int32\" Name=\"connectivity\" format=\"binary\">\n";
    out << "          " << binary_encode(connectivity) << "\n";
    out << "        </DataArray>\n";
    out << "        <DataArray type=\"Int32\" Name=\"offsets\" format=\"binary\">\n";
    out << "          " << binary_encode(offsets) << "\n";
    out << "        </DataArray>\n";
    out << "        <DataArray type=\"UInt8\" Name=\"types\" format=\"binary\">\n";
    out << "          " << binary_encode(types) << "\n";
    out << "        </DataArray>\n";
    out << "      </Cells>\n";

    out << "      <CellData>\n";
    out << "        <DataArray type=\"Float32\" Name=\"Density\" format=\"binary\">\n          " << binary_encode(rho_f) << "\n        </DataArray>\n";
    out << "        <DataArray type=\"Float32\" Name=\"Pressure\" format=\"binary\">\n          " << binary_encode(p_f) << "\n        </DataArray>\n";
    out << "        <DataArray type=\"Float32\" Name=\"VelocityR\" format=\"binary\">\n          " << binary_encode(ur_f) << "\n        </DataArray>\n";
    out << "        <DataArray type=\"Float32\" Name=\"VelocityZ\" format=\"binary\">\n          " << binary_encode(uz_f) << "\n        </DataArray>\n";
    out << "        <DataArray type=\"Float32\" Name=\"AMRLevel\" format=\"binary\">\n          " << binary_encode(level_f) << "\n        </DataArray>\n";
    out << "      </CellData>\n";
    out << "    </Piece>\n";
    out << "  </UnstructuredGrid>\n";
    out << "</VTKFile>\n";

    out.close();
}

#include "fem_solver_3d.hpp"
#include "mpm_solver_3d.hpp"

template <typename T>
FEMVTKSnapshot3D create_fem_snapshot(const Blast::FEMSolver3D<T>& solver,
                                     bool has_stress, bool has_strain, bool has_pressure,
                                     bool has_temp, bool has_damage, bool has_vel, bool has_disp) {
    FEMVTKSnapshot3D snap;
    const auto& nodes = solver.getNodes();
    const auto& elements = solver.getElements();
    const auto& trusses = solver.getTrusses();
    const auto& beams = solver.getBeams();
    const auto& pinballs = solver.getPinballs();

    int num_mesh_points = static_cast<int>(nodes.size());
    int num_free_pinballs = 0;
    for (const auto& pb : pinballs) {
        if ((pb.flags & Blast::FEM_PINBALL_ACTIVE) && (pb.flags & Blast::FEM_PINBALL_FREE_DEBRIS)) {
            num_free_pinballs++;
        }
    }

    int num_points = num_mesh_points + num_free_pinballs;
    int num_cells = num_free_pinballs;

    for (const auto& elem : elements) {
        if (!elem.is_eroded) num_cells++;
    }
    for (const auto& tr : trusses) {
        if (!tr.is_eroded) num_cells++;
    }
    for (const auto& bm : beams) {
        if (!bm.is_eroded) num_cells++;
    }

    snap.num_points = num_points;
    snap.num_cells = num_cells;
    snap.has_stress = has_stress;
    snap.has_strain = has_strain;
    snap.has_pressure = has_pressure;
    snap.has_temp = has_temp;
    snap.has_damage = has_damage;
    snap.has_vel = has_vel;
    snap.has_disp = has_disp;

    snap.points.resize(num_points * 3);
    snap.disp.resize(num_points * 3, 0.0f);
    snap.vel.resize(num_points * 3, 0.0f);

    for (int i = 0; i < num_mesh_points; ++i) {
        snap.points[i * 3 + 0] = static_cast<float>(nodes[i].x[0]);
        snap.points[i * 3 + 1] = static_cast<float>(nodes[i].x[1]);
        snap.points[i * 3 + 2] = static_cast<float>(nodes[i].x[2]);

        snap.disp[i * 3 + 0] = static_cast<float>(nodes[i].x[0] - nodes[i].x0[0]);
        snap.disp[i * 3 + 1] = static_cast<float>(nodes[i].x[1] - nodes[i].x0[1]);
        snap.disp[i * 3 + 2] = static_cast<float>(nodes[i].x[2] - nodes[i].x0[2]);

        snap.vel[i * 3 + 0] = static_cast<float>(nodes[i].v[0]);
        snap.vel[i * 3 + 1] = static_cast<float>(nodes[i].v[1]);
        snap.vel[i * 3 + 2] = static_cast<float>(nodes[i].v[2]);
    }

    snap.offsets.resize(num_cells);
    snap.types.resize(num_cells);
    snap.material_id.resize(num_cells);
    snap.part_id.resize(num_cells);
    snap.element_type.resize(num_cells);
    snap.von_mises.resize(num_cells, 0.0f);
    snap.plastic_strain.resize(num_cells, 0.0f);
    snap.pressure.resize(num_cells, 0.0f);
    snap.temperature.resize(num_cells, 0.0f);
    snap.damage.resize(num_cells, 0.0f);
    if (num_free_pinballs > 0) {
        snap.radius.resize(num_cells, 0.0f);
    }

    snap.connectivity.reserve(num_cells * 8);

    int c_idx = 0;

    // 1. Solid Elements (Hex8 = VTK_HEXAHEDRON 12, Tet4 = VTK_TETRA 10)
    for (const auto& elem : elements) {
        if (elem.is_eroded) continue;

        if (Blast::isTet4Element(elem)) {
            for (int n = 0; n < 4; ++n) {
                snap.connectivity.push_back(elem.node_ids[n]);
            }
            snap.offsets[c_idx] = static_cast<int32_t>(snap.connectivity.size());
            snap.types[c_idx] = 10; // VTK_TETRA
            snap.element_type[c_idx] = 3; // 3 = Solid Tet4
        } else {
            for (int n = 0; n < 8; ++n) {
                snap.connectivity.push_back(elem.node_ids[n]);
            }
            snap.offsets[c_idx] = static_cast<int32_t>(snap.connectivity.size());
            snap.types[c_idx] = 12; // VTK_HEXAHEDRON
            snap.element_type[c_idx] = 0; // 0 = Solid Hex8
        }

        snap.material_id[c_idx] = elem.mat_id;
        snap.part_id[c_idx] = elem.part_id;

        double mean_s = (elem.sigma[0][0] + elem.sigma[1][1] + elem.sigma[2][2]) / 3.0;
        double s00 = elem.sigma[0][0] - mean_s;
        double s11 = elem.sigma[1][1] - mean_s;
        double s22 = elem.sigma[2][2] - mean_s;
        double s01 = elem.sigma[0][1];
        double s12 = elem.sigma[1][2];
        double s20 = elem.sigma[2][0];

        snap.von_mises[c_idx] = static_cast<float>(std::sqrt(1.5 * (s00*s00 + s11*s11 + s22*s22 + 2.0*(s01*s01 + s12*s12 + s20*s20))));
        snap.plastic_strain[c_idx] = static_cast<float>(elem.ep_bar);
        snap.pressure[c_idx] = static_cast<float>(-mean_s);
        snap.temperature[c_idx] = static_cast<float>(elem.temperature);
        snap.damage[c_idx] = static_cast<float>(elem.damage);
        c_idx++;
    }

    // 2. 1D Rebar Truss Elements (VTK_LINE = 3)
    for (const auto& tr : trusses) {
        if (tr.is_eroded) continue;

        snap.connectivity.push_back(tr.node_ids[0]);
        snap.connectivity.push_back(tr.node_ids[1]);
        snap.offsets[c_idx] = static_cast<int32_t>(snap.connectivity.size());
        snap.types[c_idx] = 3; // VTK_LINE

        snap.material_id[c_idx] = tr.mat_id;
        snap.part_id[c_idx] = tr.part_id;
        snap.element_type[c_idx] = 1; // 1 = 1D Truss

        snap.von_mises[c_idx] = static_cast<float>(std::abs(static_cast<double>(tr.sigma)));
        snap.plastic_strain[c_idx] = static_cast<float>(tr.ep_bar);
        snap.pressure[c_idx] = 0.0f;
        snap.temperature[c_idx] = 300.0f;
        snap.damage[c_idx] = tr.is_eroded ? 1.0f : 0.0f;
        c_idx++;
    }

    // 3. 1D Timoshenko Structural Beam Elements (VTK_LINE = 3)
    const auto& mat_tables = solver.getMaterialTables();
    for (const auto& bm : beams) {
        if (bm.is_eroded) continue;

        snap.connectivity.push_back(bm.node_ids[0]);
        snap.connectivity.push_back(bm.node_ids[1]);
        snap.offsets[c_idx] = static_cast<int32_t>(snap.connectivity.size());
        snap.types[c_idx] = 3; // VTK_LINE

        snap.material_id[c_idx] = bm.mat_id;
        snap.part_id[c_idx] = bm.part_id;
        snap.element_type[c_idx] = 2; // 2 = 1D Beam

        double E = 200.0e9;
        double sigma_y = 500.0e6;
        double E_tan = 2.0e9;
        if (bm.mat_id >= 0 && bm.mat_id < static_cast<int>(mat_tables.size())) {
            if (mat_tables[bm.mat_id].youngs_modulus > 0.0f) E = static_cast<double>(mat_tables[bm.mat_id].youngs_modulus);
            if (mat_tables[bm.mat_id].yield_stress > 0.0f) sigma_y = static_cast<double>(mat_tables[bm.mat_id].yield_stress);
            if (mat_tables[bm.mat_id].hardening_modulus > 0.0f) E_tan = static_cast<double>(mat_tables[bm.mat_id].hardening_modulus);
        }
        double eps_bend = (static_cast<double>(bm.d) * 0.5) * std::sqrt(static_cast<double>(bm.kappa2 * bm.kappa2 + bm.kappa3 * bm.kappa3));
        double sig_eff = E * (std::abs(static_cast<double>(bm.eps_p)) + eps_bend);
        if (bm.ep_bar > 0.0f) {
            sig_eff = sigma_y + E_tan * static_cast<double>(bm.ep_bar);
        }

        snap.von_mises[c_idx] = static_cast<float>(sig_eff);
        snap.plastic_strain[c_idx] = static_cast<float>(bm.ep_bar);
        snap.pressure[c_idx] = 0.0f;
        snap.temperature[c_idx] = 300.0f;
        snap.damage[c_idx] = bm.is_eroded ? 1.0f : 0.0f;
        c_idx++;
    }

    // 4. Free Eroded DEM Pinball Debris (VTK_VERTEX = 1)
    if (num_free_pinballs > 0) {
        int p_idx = num_mesh_points;
        for (size_t e = 0; e < pinballs.size(); ++e) {
            const auto& pb = pinballs[e];
            if (!((pb.flags & Blast::FEM_PINBALL_ACTIVE) && (pb.flags & Blast::FEM_PINBALL_FREE_DEBRIS))) continue;

            snap.points[p_idx * 3 + 0] = static_cast<float>(pb.x[0]);
            snap.points[p_idx * 3 + 1] = static_cast<float>(pb.x[1]);
            snap.points[p_idx * 3 + 2] = static_cast<float>(pb.x[2]);
            snap.vel[p_idx * 3 + 0] = static_cast<float>(pb.v[0]);
            snap.vel[p_idx * 3 + 1] = static_cast<float>(pb.v[1]);
            snap.vel[p_idx * 3 + 2] = static_cast<float>(pb.v[2]);

            snap.connectivity.push_back(p_idx);
            snap.offsets[c_idx] = static_cast<int32_t>(snap.connectivity.size());
            snap.types[c_idx] = 1; // VTK_VERTEX

            snap.material_id[c_idx] = pb.mat_id;
            snap.part_id[c_idx] = pb.part_id;
            snap.element_type[c_idx] = 4; // 4 = Free Pinball Vertex
            snap.von_mises[c_idx] = 0.0f;
            snap.plastic_strain[c_idx] = (e < elements.size()) ? static_cast<float>(elements[e].ep_bar) : 0.0f;
            snap.pressure[c_idx] = 0.0f;
            snap.temperature[c_idx] = (e < elements.size()) ? static_cast<float>(elements[e].temperature) : 300.0f;
            snap.damage[c_idx] = 1.0f;
            snap.radius[c_idx] = static_cast<float>(pb.R);

            p_idx++;
            c_idx++;
        }
    }

    return snap;
}

void export_vtu_fem_3d_snapshot(const std::string& filename, const FEMVTKSnapshot3D& snap, const std::string& format) {
    std::ofstream out(filename);
    if (!out) return;

    int num_points = snap.num_points;
    int num_cells = snap.num_cells;

    out << "<?xml version=\"1.0\"?>\n";
    if (format == "ASCII") {
        out << "<VTKFile type=\"UnstructuredGrid\" version=\"0.1\" byte_order=\"LittleEndian\">\n";
    } else {
        out << "<VTKFile type=\"UnstructuredGrid\" version=\"0.1\" byte_order=\"LittleEndian\" header_type=\"UInt32\" compressor=\"vtkZLibDataCompressor\">\n";
    }
    out << "  <UnstructuredGrid>\n";
    out << "    <Piece NumberOfPoints=\"" << num_points << "\" NumberOfCells=\"" << num_cells << "\">\n";

    out << "      <Points>\n";
    if (format == "ASCII") {
        out << "        <DataArray type=\"Float32\" Name=\"Points\" NumberOfComponents=\"3\" format=\"ascii\">\n          ";
        for (float v : snap.points) out << v << " ";
        out << "\n        </DataArray>\n";
    } else {
        out << "        <DataArray type=\"Float32\" Name=\"Points\" NumberOfComponents=\"3\" format=\"binary\">\n";
        out << "          " << binary_encode(snap.points) << "\n";
        out << "        </DataArray>\n";
    }
    out << "      </Points>\n";

    out << "      <Cells>\n";
    if (format == "ASCII") {
        out << "        <DataArray type=\"Int32\" Name=\"connectivity\" format=\"ascii\">\n          ";
        for (int32_t v : snap.connectivity) out << v << " ";
        out << "\n        </DataArray>\n";
        out << "        <DataArray type=\"Int32\" Name=\"offsets\" format=\"ascii\">\n          ";
        for (int32_t v : snap.offsets) out << v << " ";
        out << "\n        </DataArray>\n";
        out << "        <DataArray type=\"UInt8\" Name=\"types\" format=\"ascii\">\n          ";
        for (uint8_t v : snap.types) out << (int)v << " ";
        out << "\n        </DataArray>\n";
    } else {
        out << "        <DataArray type=\"Int32\" Name=\"connectivity\" format=\"binary\">\n";
        out << "          " << binary_encode(snap.connectivity) << "\n";
        out << "        </DataArray>\n";
        out << "        <DataArray type=\"Int32\" Name=\"offsets\" format=\"binary\">\n";
        out << "          " << binary_encode(snap.offsets) << "\n";
        out << "        </DataArray>\n";
        out << "        <DataArray type=\"UInt8\" Name=\"types\" format=\"binary\">\n";
        out << "          " << binary_encode(snap.types) << "\n";
        out << "        </DataArray>\n";
    }
    out << "      </Cells>\n";

    out << "      <PointData>\n";
    auto writePointData = [&](const std::string& name, const std::vector<float>& data, int num_comp = 3) {
        if (data.empty()) return;
        if (format == "ASCII") {
            out << "        <DataArray type=\"Float32\" Name=\"" << name << "\" NumberOfComponents=\"" << num_comp << "\" format=\"ascii\">\n          ";
            for (float v : data) out << v << " ";
            out << "\n        </DataArray>\n";
        } else {
            out << "        <DataArray type=\"Float32\" Name=\"" << name << "\" NumberOfComponents=\"" << num_comp << "\" format=\"binary\">\n          " << binary_encode(data) << "\n        </DataArray>\n";
        }
    };

    if (snap.has_disp && !snap.disp.empty()) writePointData("Displacement", snap.disp, 3);
    if (snap.has_vel && !snap.vel.empty()) writePointData("Velocity", snap.vel, 3);
    out << "      </PointData>\n";

    out << "      <CellData>\n";
    auto writeCellDataInt = [&](const std::string& name, const std::vector<int32_t>& data) {
        if (data.empty()) return;
        if (format == "ASCII") {
            out << "        <DataArray type=\"Int32\" Name=\"" << name << "\" format=\"ascii\">\n          ";
            for (int32_t v : data) out << v << " ";
            out << "\n        </DataArray>\n";
        } else {
            out << "        <DataArray type=\"Int32\" Name=\"" << name << "\" format=\"binary\">\n          " << binary_encode(data) << "\n        </DataArray>\n";
        }
    };

    auto writeCellDataFloat = [&](const std::string& name, const std::vector<float>& data) {
        if (data.empty()) return;
        if (format == "ASCII") {
            out << "        <DataArray type=\"Float32\" Name=\"" << name << "\" format=\"ascii\">\n          ";
            for (float v : data) out << v << " ";
            out << "\n        </DataArray>\n";
        } else {
            out << "        <DataArray type=\"Float32\" Name=\"" << name << "\" format=\"binary\">\n          " << binary_encode(data) << "\n        </DataArray>\n";
        }
    };

    if (!snap.material_id.empty()) writeCellDataInt("Material_ID", snap.material_id);
    if (!snap.part_id.empty()) writeCellDataInt("Part_ID", snap.part_id);
    if (!snap.element_type.empty()) writeCellDataInt("Element_Type", snap.element_type);

    if (snap.has_stress && !snap.von_mises.empty()) writeCellDataFloat("von_Mises_Stress", snap.von_mises);
    if (snap.has_strain && !snap.plastic_strain.empty()) writeCellDataFloat("Plastic_Strain", snap.plastic_strain);
    if (snap.has_pressure && !snap.pressure.empty()) writeCellDataFloat("Hydrostatic_Pressure", snap.pressure);
    if (snap.has_temp && !snap.temperature.empty()) writeCellDataFloat("Temperature", snap.temperature);
    if (snap.has_damage && !snap.damage.empty()) writeCellDataFloat("Damage", snap.damage);
    if (!snap.radius.empty()) writeCellDataFloat("Radius", snap.radius);

    out << "      </CellData>\n";
    out << "    </Piece>\n";
    out << "  </UnstructuredGrid>\n";
    out << "</VTKFile>\n";

    out.close();
}

template <typename T>
void export_vtu_fem_3d(const std::string& filename, const Blast::FEMSolver3D<T>& solver, const std::string& format,
                       bool has_stress, bool has_strain, bool has_pressure,
                       bool has_temp, bool has_damage, bool has_vel, bool has_disp) {
    FEMVTKSnapshot3D snap = create_fem_snapshot(solver, has_stress, has_strain, has_pressure, has_temp, has_damage, has_vel, has_disp);
    export_vtu_fem_3d_snapshot(filename, snap, format);
}

template FEMVTKSnapshot3D create_fem_snapshot<float>(const Blast::FEMSolver3D<float>&, bool, bool, bool, bool, bool, bool, bool);
template FEMVTKSnapshot3D create_fem_snapshot<double>(const Blast::FEMSolver3D<double>&, bool, bool, bool, bool, bool, bool, bool);
template void export_vtu_fem_3d<float>(const std::string&, const Blast::FEMSolver3D<float>&, const std::string&, bool, bool, bool, bool, bool, bool, bool);
template void export_vtu_fem_3d<double>(const std::string&, const Blast::FEMSolver3D<double>&, const std::string&, bool, bool, bool, bool, bool, bool, bool);

void export_vtu_mpm_3d_snapshot(const std::string& filename, const MPMVTKSnapshot3D& snap, const std::string& format) {
    std::ofstream out(filename, std::ios::binary);
    if (!out) return;

    int num_points = snap.num_particles;
    if (num_points <= 0) return;

    const bool zero_cells = (snap.mpm_topology.find("Zero") != std::string::npos);
    const bool single_polyvertex = (snap.mpm_topology.find("Single") != std::string::npos ||
                                    snap.mpm_topology.find("PolyVertex") != std::string::npos);
    const int num_cells = zero_cells ? 0 : (single_polyvertex ? 1 : num_points);

    std::vector<int32_t> connectivity;
    std::vector<int32_t> offsets;
    std::vector<uint8_t> types;
    if (!zero_cells) {
        if (single_polyvertex) {
            connectivity.resize(num_points);
            for (int i = 0; i < num_points; ++i) {
                connectivity[i] = i;
            }
            offsets.push_back(static_cast<int32_t>(num_points));
            types.push_back(2); // VTK_POLY_VERTEX (2)
        } else {
            // Dedicated VTK_VERTEX cell (type 1) for every particle
            connectivity.resize(num_cells);
            offsets.resize(num_cells);
            types.assign(num_cells, 1); // VTK_VERTEX (1)
            #pragma omp parallel for schedule(static)
            for (int i = 0; i < num_cells; ++i) {
                connectivity[i] = i;
                offsets[i] = i + 1;
            }
        }
    }

    int points_bits = 23, field_bits = 23;
    if (!snap.is_groomed) {
        parse_mpm_mantissa_bits(snap.float_precision, points_bits, field_bits);
    }
    const int field_comp_level = (snap.num_particles > 50000) ? std::min(snap.compression_level, 1) : std::clamp(snap.compression_level, 1, 9);

    std::string points_raw, conn_raw, off_raw, types_raw;
    std::string vel_raw, vm_raw, p_raw, ep_raw, dmg_raw, temp_raw, obj_raw, mat_raw, pd_raw, failed_raw, melted_raw, jac_raw;

    if (format != "ASCII") {
        if (num_points > 5000000) {
            // Sequential compression for very large particle clouds (>5M) prevents 16 simultaneous
            // compressBound + bit-grooming scratch buffers from spiking Host RAM by +3..5 GB.
            points_raw = zlib_encode_raw_float_block(snap.points, points_bits, field_comp_level);
            conn_raw = zlib_encode_raw_block(connectivity, 1);
            std::vector<int32_t>().swap(connectivity);
            off_raw = zlib_encode_raw_block(offsets, 1);
            std::vector<int32_t>().swap(offsets);
            types_raw = zlib_encode_raw_block(types, 1);
            std::vector<uint8_t>().swap(types);
            if (snap.has_vel && !snap.vel.empty()) vel_raw = zlib_encode_raw_float_block(snap.vel, field_bits, field_comp_level);
            if (snap.has_stress && !snap.von_mises.empty()) vm_raw = zlib_encode_raw_float_block(snap.von_mises, field_bits, field_comp_level);
            if (snap.has_pressure && !snap.pressure.empty()) p_raw = zlib_encode_raw_float_block(snap.pressure, field_bits, field_comp_level);
            if (snap.has_strain && !snap.ep_bar.empty()) ep_raw = zlib_encode_raw_float_block(snap.ep_bar, field_bits, field_comp_level);
            if (snap.has_damage && !snap.damage.empty()) dmg_raw = zlib_encode_raw_float_block(snap.damage, field_bits, field_comp_level);
            if (snap.has_temp && !snap.temp.empty()) temp_raw = zlib_encode_raw_float_block(snap.temp, field_bits, field_comp_level);
            if (snap.has_object_id && !snap.obj_id.empty()) obj_raw = zlib_encode_raw_block(snap.obj_id, 1);
            if (snap.has_material_id && !snap.material_id.empty()) mat_raw = zlib_encode_raw_block(snap.material_id, 1);
            if (snap.has_particle_density && !snap.particle_density.empty()) pd_raw = zlib_encode_raw_block(snap.particle_density, 1);
            if (snap.has_failed && !snap.failed_flag.empty()) failed_raw = zlib_encode_raw_block(snap.failed_flag, 1);
            if (snap.has_melted && !snap.melted_flag.empty()) melted_raw = zlib_encode_raw_block(snap.melted_flag, 1);
            if (snap.has_jacobian && !snap.jacobian.empty()) jac_raw = zlib_encode_raw_float_block(snap.jacobian, field_bits, field_comp_level);
        } else {
            #pragma omp parallel sections
            {
                #pragma omp section
                { points_raw = zlib_encode_raw_float_block(snap.points, points_bits, field_comp_level); }
                #pragma omp section
                { conn_raw = zlib_encode_raw_block(connectivity, 1); }
                #pragma omp section
                { off_raw = zlib_encode_raw_block(offsets, 1); }
                #pragma omp section
                { types_raw = zlib_encode_raw_block(types, 1); }
                #pragma omp section
                { if (snap.has_vel && !snap.vel.empty()) vel_raw = zlib_encode_raw_float_block(snap.vel, field_bits, field_comp_level); }
                #pragma omp section
                { if (snap.has_stress && !snap.von_mises.empty()) vm_raw = zlib_encode_raw_float_block(snap.von_mises, field_bits, field_comp_level); }
                #pragma omp section
                { if (snap.has_pressure && !snap.pressure.empty()) p_raw = zlib_encode_raw_float_block(snap.pressure, field_bits, field_comp_level); }
                #pragma omp section
                { if (snap.has_strain && !snap.ep_bar.empty()) ep_raw = zlib_encode_raw_float_block(snap.ep_bar, field_bits, field_comp_level); }
                #pragma omp section
                { if (snap.has_damage && !snap.damage.empty()) dmg_raw = zlib_encode_raw_float_block(snap.damage, field_bits, field_comp_level); }
                #pragma omp section
                { if (snap.has_temp && !snap.temp.empty()) temp_raw = zlib_encode_raw_float_block(snap.temp, field_bits, field_comp_level); }
                #pragma omp section
                { if (snap.has_object_id && !snap.obj_id.empty()) obj_raw = zlib_encode_raw_block(snap.obj_id, 1); }
                #pragma omp section
                { if (snap.has_material_id && !snap.material_id.empty()) mat_raw = zlib_encode_raw_block(snap.material_id, 1); }
                #pragma omp section
                { if (snap.has_particle_density && !snap.particle_density.empty()) pd_raw = zlib_encode_raw_block(snap.particle_density, 1); }
                #pragma omp section
                { if (snap.has_failed && !snap.failed_flag.empty()) failed_raw = zlib_encode_raw_block(snap.failed_flag, 1); }
                #pragma omp section
                { if (snap.has_melted && !snap.melted_flag.empty()) melted_raw = zlib_encode_raw_block(snap.melted_flag, 1); }
                #pragma omp section
                { if (snap.has_jacobian && !snap.jacobian.empty()) jac_raw = zlib_encode_raw_float_block(snap.jacobian, field_bits, field_comp_level); }
            }
            std::vector<int32_t>().swap(connectivity);
            std::vector<int32_t>().swap(offsets);
            std::vector<uint8_t>().swap(types);
        }
    }

    size_t current_offset = 0;
    std::vector<const std::string*> appended_blocks;
    auto registerAppended = [&](const std::string& raw_blk) -> size_t {
        size_t off = current_offset;
        appended_blocks.push_back(&raw_blk);
        current_offset += raw_blk.size();
        return off;
    };

    out << "<?xml version=\"1.0\"?>\n";
    if (format == "ASCII") {
        out << "<VTKFile type=\"UnstructuredGrid\" version=\"0.1\" byte_order=\"LittleEndian\">\n";
    } else {
        out << "<VTKFile type=\"UnstructuredGrid\" version=\"0.1\" byte_order=\"LittleEndian\" header_type=\"UInt32\" compressor=\"vtkZLibDataCompressor\">\n";
    }
    out << "  <UnstructuredGrid>\n";
    out << "    <Piece NumberOfPoints=\"" << num_points << "\" NumberOfCells=\"" << num_cells << "\">\n";

    out << "      <Points>\n";
    if (format == "ASCII") {
        out << "        <DataArray type=\"Float32\" Name=\"Points\" NumberOfComponents=\"3\" format=\"ascii\">\n          ";
        for (float v : snap.points) out << v << " ";
        out << "\n        </DataArray>\n";
    } else {
        out << "        <DataArray type=\"Float32\" Name=\"Points\" NumberOfComponents=\"3\" format=\"appended\" offset=\"" << registerAppended(points_raw) << "\"/>\n";
    }
    out << "      </Points>\n";

    out << "      <Cells>\n";
    if (format == "ASCII") {
        out << "        <DataArray type=\"Int32\" Name=\"connectivity\" format=\"ascii\">\n          ";
        for (int32_t v : connectivity) out << v << " ";
        out << "\n        </DataArray>\n";
        out << "        <DataArray type=\"Int32\" Name=\"offsets\" format=\"ascii\">\n          ";
        for (int32_t v : offsets) out << v << " ";
        out << "\n        </DataArray>\n";
        out << "        <DataArray type=\"UInt8\" Name=\"types\" format=\"ascii\">\n          ";
        for (uint8_t v : types) out << (int)v << " ";
        out << "\n        </DataArray>\n";
    } else {
        out << "        <DataArray type=\"Int32\" Name=\"connectivity\" format=\"appended\" offset=\"" << registerAppended(conn_raw) << "\"/>\n";
        out << "        <DataArray type=\"Int32\" Name=\"offsets\" format=\"appended\" offset=\"" << registerAppended(off_raw) << "\"/>\n";
        out << "        <DataArray type=\"UInt8\" Name=\"types\" format=\"appended\" offset=\"" << registerAppended(types_raw) << "\"/>\n";
    }
    out << "      </Cells>\n";

    out << "      <PointData>\n";
    auto writeFloatPointData = [&](const std::string& name, const std::vector<float>& data, const std::string& raw_blk, int num_comp = 1) {
        if (data.empty()) return;
        if (format == "ASCII") {
            out << "        <DataArray type=\"Float32\" Name=\"" << name << "\" NumberOfComponents=\"" << num_comp << "\" format=\"ascii\">\n          ";
            for (float v : data) out << v << " ";
            out << "\n        </DataArray>\n";
        } else {
            out << "        <DataArray type=\"Float32\" Name=\"" << name << "\" NumberOfComponents=\"" << num_comp << "\" format=\"appended\" offset=\"" << registerAppended(raw_blk) << "\"/>\n";
        }
    };
    auto writeUInt8PointData = [&](const std::string& name, const std::vector<uint8_t>& data, const std::string& raw_blk) {
        if (data.empty()) return;
        if (format == "ASCII") {
            out << "        <DataArray type=\"UInt8\" Name=\"" << name << "\" NumberOfComponents=\"1\" format=\"ascii\">\n          ";
            for (uint8_t v : data) out << static_cast<int>(v) << " ";
            out << "\n        </DataArray>\n";
        } else {
            out << "        <DataArray type=\"UInt8\" Name=\"" << name << "\" NumberOfComponents=\"1\" format=\"appended\" offset=\"" << registerAppended(raw_blk) << "\"/>\n";
        }
    };

    if (snap.has_vel) writeFloatPointData("Velocity", snap.vel, vel_raw, 3);
    if (snap.has_stress) writeFloatPointData("von_Mises_Stress", snap.von_mises, vm_raw, 1);
    if (snap.has_pressure) writeFloatPointData("Pressure", snap.pressure, p_raw, 1);
    if (snap.has_strain) writeFloatPointData("Plastic_Strain", snap.ep_bar, ep_raw, 1);
    if (snap.has_damage) writeFloatPointData("Damage", snap.damage, dmg_raw, 1);
    if (snap.has_temp) writeFloatPointData("Temperature", snap.temp, temp_raw, 1);
    if (snap.has_object_id) writeUInt8PointData("ObjectID", snap.obj_id, obj_raw);
    if (snap.has_material_id) writeUInt8PointData("Material_ID", snap.material_id, mat_raw);
    if (snap.has_particle_density) writeUInt8PointData("Particle_Density", snap.particle_density, pd_raw);
    if (snap.has_failed && !snap.failed_flag.empty()) writeUInt8PointData("Failed", snap.failed_flag, failed_raw);
    if (snap.has_melted && !snap.melted_flag.empty()) writeUInt8PointData("Melted", snap.melted_flag, melted_raw);
    if (snap.has_jacobian && !snap.jacobian.empty()) writeFloatPointData("Jacobian", snap.jacobian, jac_raw, 1);

    out << "      </PointData>\n";
    out << "    </Piece>\n";
    out << "  </UnstructuredGrid>\n";
    if (format != "ASCII") {
        out << "  <AppendedData encoding=\"raw\">\n   _";
        for (const std::string* blk : appended_blocks) {
            out.write(blk->data(), static_cast<std::streamsize>(blk->size()));
        }
        out << "\n  </AppendedData>\n";
    }
    out << "</VTKFile>\n";

    out.close();
}

void export_vtp_mpm_3d_snapshot(const std::string& filename, const MPMVTKSnapshot3D& snap, const std::string& format) {
    std::ofstream out(filename, std::ios::binary);
    if (!out) return;

    int num_points = snap.num_particles;
    if (num_points <= 0) return;

    const bool zero_cells = (snap.mpm_topology.find("Zero") != std::string::npos);
    const bool single_polyvertex = (snap.mpm_topology.find("Single") != std::string::npos ||
                                    snap.mpm_topology.find("PolyVertex") != std::string::npos);
    const int num_cells = zero_cells ? 0 : (single_polyvertex ? 1 : num_points);

    std::vector<int32_t> connectivity;
    std::vector<int32_t> offsets;
    if (!zero_cells) {
        if (single_polyvertex) {
            connectivity.resize(num_points);
            for (int i = 0; i < num_points; ++i) {
                connectivity[i] = i;
            }
            offsets.push_back(static_cast<int32_t>(num_points));
        } else {
            // Dedicated vertex cell for every particle
            connectivity.resize(num_cells);
            offsets.resize(num_cells);
            #pragma omp parallel for schedule(static)
            for (int i = 0; i < num_cells; ++i) {
                connectivity[i] = i;
                offsets[i] = i + 1;
            }
        }
    }

    int points_bits = 23, field_bits = 23;
    if (!snap.is_groomed) {
        parse_mpm_mantissa_bits(snap.float_precision, points_bits, field_bits);
    }
    const int field_comp_level = (snap.num_particles > 50000) ? std::min(snap.compression_level, 1) : std::clamp(snap.compression_level, 1, 9);

    std::string points_raw, conn_raw, off_raw;
    std::string vel_raw, vm_raw, p_raw, ep_raw, dmg_raw, temp_raw, obj_raw, mat_raw, pd_raw, failed_raw, melted_raw, jac_raw;

    if (format != "ASCII") {
        #pragma omp parallel sections
        {
            #pragma omp section
            { points_raw = zlib_encode_raw_float_block(snap.points, points_bits, field_comp_level); }
            #pragma omp section
            { conn_raw = zlib_encode_raw_block(connectivity, 1); }
            #pragma omp section
            { off_raw = zlib_encode_raw_block(offsets, 1); }
            #pragma omp section
            { if (snap.has_vel && !snap.vel.empty()) vel_raw = zlib_encode_raw_float_block(snap.vel, field_bits, field_comp_level); }
            #pragma omp section
            { if (snap.has_stress && !snap.von_mises.empty()) vm_raw = zlib_encode_raw_float_block(snap.von_mises, field_bits, field_comp_level); }
            #pragma omp section
            { if (snap.has_pressure && !snap.pressure.empty()) p_raw = zlib_encode_raw_float_block(snap.pressure, field_bits, field_comp_level); }
            #pragma omp section
            { if (snap.has_strain && !snap.ep_bar.empty()) ep_raw = zlib_encode_raw_float_block(snap.ep_bar, field_bits, field_comp_level); }
            #pragma omp section
            { if (snap.has_damage && !snap.damage.empty()) dmg_raw = zlib_encode_raw_float_block(snap.damage, field_bits, field_comp_level); }
            #pragma omp section
            { if (snap.has_temp && !snap.temp.empty()) temp_raw = zlib_encode_raw_float_block(snap.temp, field_bits, field_comp_level); }
            #pragma omp section
            { if (snap.has_object_id && !snap.obj_id.empty()) obj_raw = zlib_encode_raw_block(snap.obj_id, 1); }
            #pragma omp section
            { if (snap.has_material_id && !snap.material_id.empty()) mat_raw = zlib_encode_raw_block(snap.material_id, 1); }
            #pragma omp section
            { if (snap.has_particle_density && !snap.particle_density.empty()) pd_raw = zlib_encode_raw_block(snap.particle_density, 1); }
            #pragma omp section
            { if (snap.has_failed && !snap.failed_flag.empty()) failed_raw = zlib_encode_raw_block(snap.failed_flag, 1); }
            #pragma omp section
            { if (snap.has_melted && !snap.melted_flag.empty()) melted_raw = zlib_encode_raw_block(snap.melted_flag, 1); }
            #pragma omp section
            { if (snap.has_jacobian && !snap.jacobian.empty()) jac_raw = zlib_encode_raw_float_block(snap.jacobian, field_bits, field_comp_level); }
        }
    }

    size_t current_offset = 0;
    std::vector<const std::string*> appended_blocks;
    auto registerAppended = [&](const std::string& raw_blk) -> size_t {
        size_t off = current_offset;
        appended_blocks.push_back(&raw_blk);
        current_offset += raw_blk.size();
        return off;
    };

    out << "<?xml version=\"1.0\"?>\n";
    if (format == "ASCII") {
        out << "<VTKFile type=\"PolyData\" version=\"0.1\" byte_order=\"LittleEndian\">\n";
    } else {
        out << "<VTKFile type=\"PolyData\" version=\"0.1\" byte_order=\"LittleEndian\" header_type=\"UInt32\" compressor=\"vtkZLibDataCompressor\">\n";
    }
    out << "  <PolyData>\n";
    out << "    <Piece NumberOfPoints=\"" << num_points << "\" NumberOfVerts=\"" << num_cells << "\" NumberOfLines=\"0\" NumberOfStrips=\"0\" NumberOfPolys=\"0\">\n";

    out << "      <Points>\n";
    if (format == "ASCII") {
        out << "        <DataArray type=\"Float32\" Name=\"Points\" NumberOfComponents=\"3\" format=\"ascii\">\n          ";
        for (float v : snap.points) out << v << " ";
        out << "\n        </DataArray>\n";
    } else {
        out << "        <DataArray type=\"Float32\" Name=\"Points\" NumberOfComponents=\"3\" format=\"appended\" offset=\"" << registerAppended(points_raw) << "\"/>\n";
    }
    out << "      </Points>\n";

    out << "      <Verts>\n";
    if (format == "ASCII") {
        out << "        <DataArray type=\"Int32\" Name=\"connectivity\" format=\"ascii\">\n          ";
        for (int32_t v : connectivity) out << v << " ";
        out << "\n        </DataArray>\n";
        out << "        <DataArray type=\"Int32\" Name=\"offsets\" format=\"ascii\">\n          ";
        for (int32_t v : offsets) out << v << " ";
        out << "\n        </DataArray>\n";
    } else {
        out << "        <DataArray type=\"Int32\" Name=\"connectivity\" format=\"appended\" offset=\"" << registerAppended(conn_raw) << "\"/>\n";
        out << "        <DataArray type=\"Int32\" Name=\"offsets\" format=\"appended\" offset=\"" << registerAppended(off_raw) << "\"/>\n";
    }
    out << "      </Verts>\n";

    out << "      <PointData>\n";
    auto writeFloatPointData = [&](const std::string& name, const std::vector<float>& data, const std::string& raw_blk, int num_comp = 1) {
        if (data.empty()) return;
        if (format == "ASCII") {
            out << "        <DataArray type=\"Float32\" Name=\"" << name << "\"";
            if (num_comp > 1) out << " NumberOfComponents=\"" << num_comp << "\"";
            out << " format=\"ascii\">\n          ";
            for (float v : data) out << v << " ";
            out << "\n        </DataArray>\n";
        } else {
            out << "        <DataArray type=\"Float32\" Name=\"" << name << "\"";
            if (num_comp > 1) out << " NumberOfComponents=\"" << num_comp << "\"";
            out << " format=\"appended\" offset=\"" << registerAppended(raw_blk) << "\"/>\n";
        }
    };
    auto writeUInt8PointData = [&](const std::string& name, const std::vector<uint8_t>& data, const std::string& raw_blk) {
        if (data.empty()) return;
        if (format == "ASCII") {
            out << "        <DataArray type=\"UInt8\" Name=\"" << name << "\" format=\"ascii\">\n          ";
            for (uint8_t v : data) out << static_cast<int>(v) << " ";
            out << "\n        </DataArray>\n";
        } else {
            out << "        <DataArray type=\"UInt8\" Name=\"" << name << "\" format=\"appended\" offset=\"" << registerAppended(raw_blk) << "\"/>\n";
        }
    };

    if (snap.has_vel) writeFloatPointData("Velocity", snap.vel, vel_raw, 3);
    if (snap.has_stress) writeFloatPointData("von_Mises_Stress", snap.von_mises, vm_raw, 1);
    if (snap.has_pressure) writeFloatPointData("Pressure", snap.pressure, p_raw, 1);
    if (snap.has_strain) writeFloatPointData("Plastic_Strain", snap.ep_bar, ep_raw, 1);
    if (snap.has_damage) writeFloatPointData("Damage", snap.damage, dmg_raw, 1);
    if (snap.has_temp) writeFloatPointData("Temperature", snap.temp, temp_raw, 1);
    if (snap.has_object_id) writeUInt8PointData("ObjectID", snap.obj_id, obj_raw);
    if (snap.has_material_id) writeUInt8PointData("Material_ID", snap.material_id, mat_raw);
    if (snap.has_particle_density) writeUInt8PointData("Particle_Density", snap.particle_density, pd_raw);
    if (snap.has_failed && !snap.failed_flag.empty()) writeUInt8PointData("Failed", snap.failed_flag, failed_raw);
    if (snap.has_melted && !snap.melted_flag.empty()) writeUInt8PointData("Melted", snap.melted_flag, melted_raw);
    if (snap.has_jacobian && !snap.jacobian.empty()) writeFloatPointData("Jacobian", snap.jacobian, jac_raw, 1);

    out << "      </PointData>\n";
    out << "    </Piece>\n";
    out << "  </PolyData>\n";
    if (format != "ASCII") {
        out << "  <AppendedData encoding=\"raw\">\n   _";
        for (const std::string* blk : appended_blocks) {
            out.write(blk->data(), static_cast<std::streamsize>(blk->size()));
        }
        out << "\n  </AppendedData>\n";
    }
    out << "</VTKFile>\n";

    out.close();
}

void export_vtu_mpm_3d(const std::string& filename, const std::vector<Blast::MPMParticle3D>& particles, const std::string& format,
                       bool has_vel, bool has_disp, bool has_stress,
                       bool has_strain, bool has_damage, bool has_temp,
                       bool has_pressure, bool has_material_id, bool has_object_id,
                       bool has_particle_density) {
    MPMVTKSnapshot3D snap;
    snap.num_particles = static_cast<int>(particles.size());
    snap.has_vel = has_vel;
    snap.has_disp = has_disp;
    snap.has_stress = has_stress;
    snap.has_strain = has_strain;
    snap.has_damage = has_damage;
    snap.has_temp = has_temp;
    snap.has_pressure = has_pressure;
    snap.has_material_id = has_material_id;
    snap.has_object_id = has_object_id;
    snap.has_particle_density = has_particle_density;

    if (snap.num_particles <= 0) return;

    snap.points.resize(snap.num_particles * 3);
    if (has_vel) snap.vel.resize(snap.num_particles * 3);
    if (has_stress) snap.von_mises.resize(snap.num_particles);
    if (has_pressure) snap.pressure.resize(snap.num_particles);
    if (has_strain) snap.ep_bar.resize(snap.num_particles);
    if (has_damage) snap.damage.resize(snap.num_particles);
    if (has_temp) snap.temp.resize(snap.num_particles);
    if (has_object_id) snap.obj_id.resize(snap.num_particles);
    if (has_material_id) snap.material_id.resize(snap.num_particles);
    if (has_particle_density) snap.particle_density.assign(snap.num_particles, 1);

    #pragma omp parallel for schedule(static)
    for (int i = 0; i < snap.num_particles; ++i) {
        const auto& p = particles[i];
        snap.points[i * 3 + 0] = static_cast<float>(p.x[0]);
        snap.points[i * 3 + 1] = static_cast<float>(p.x[1]);
        snap.points[i * 3 + 2] = static_cast<float>(p.x[2]);

        if (has_vel) {
            snap.vel[i * 3 + 0] = static_cast<float>(p.v[0]);
            snap.vel[i * 3 + 1] = static_cast<float>(p.v[1]);
            snap.vel[i * 3 + 2] = static_cast<float>(p.v[2]);
        }
        if (has_stress || has_pressure) {
            double mean_s = (p.sigma[0][0] + p.sigma[1][1] + p.sigma[2][2]) / 3.0;
            if (has_stress) {
                double s00 = p.sigma[0][0] - mean_s;
                double s11 = p.sigma[1][1] - mean_s;
                double s22 = p.sigma[2][2] - mean_s;
                double s01 = p.sigma[0][1];
                double s12 = p.sigma[1][2];
                double s20 = p.sigma[2][0];
                snap.von_mises[i] = static_cast<float>(std::sqrt(1.5 * (s00*s00 + s11*s11 + s22*s22 + 2.0*(s01*s01 + s12*s12 + s20*s20))));
            }
            if (has_pressure) {
                snap.pressure[i] = static_cast<float>(-mean_s);
            }
        }
        if (has_strain) snap.ep_bar[i] = static_cast<float>(p.ep_bar);
        if (has_damage) snap.damage[i] = static_cast<float>(p.damage);
        if (has_temp) snap.temp[i] = static_cast<float>(p.temperature);
        if (has_object_id) snap.obj_id[i] = static_cast<uint8_t>(std::clamp(p.object_id, 0, 255));
        if (has_material_id) snap.material_id[i] = static_cast<uint8_t>(std::clamp(p.material_id, 0, 255));
    }

    export_vtu_mpm_3d_snapshot(filename, snap, format);
}

void export_vtu_phase_particles_3d_snapshot(const std::string& filename, const Blast::PhaseTrackingVTKSnapshot3D& snap, const std::string& format) {
    std::ofstream out(filename);
    if (!out) return;

    int num_points = snap.num_particles;
    int num_cells = num_points;
    if (num_points <= 0) return;

    std::vector<int32_t> connectivity(num_cells);
    std::vector<int32_t> offsets(num_cells);
    std::vector<uint8_t> types(num_cells, 1); // VTK_VERTEX (1)
    for (int i = 0; i < num_cells; ++i) {
        connectivity[i] = i;
        offsets[i] = i + 1;
    }

    std::string points_encoded, conn_encoded, off_encoded, types_encoded;
    std::string vel_encoded, phase_encoded, vol_encoded, mass_encoded;

    if (format != "ASCII") {
        #pragma omp parallel sections
        {
            #pragma omp section
            { points_encoded = binary_encode(snap.points); }
            #pragma omp section
            { conn_encoded = binary_encode(connectivity); }
            #pragma omp section
            { off_encoded = binary_encode(offsets); }
            #pragma omp section
            { types_encoded = binary_encode(types); }
            #pragma omp section
            { if (!snap.vel.empty()) vel_encoded = binary_encode(snap.vel); }
            #pragma omp section
            { if (!snap.phase_id.empty()) phase_encoded = binary_encode(snap.phase_id); }
            #pragma omp section
            { if (!snap.volume.empty()) vol_encoded = binary_encode(snap.volume); }
            #pragma omp section
            { if (!snap.mass.empty()) mass_encoded = binary_encode(snap.mass); }
        }
    }

    out << "<?xml version=\"1.0\"?>\n";
    if (format == "ASCII") {
        out << "<VTKFile type=\"UnstructuredGrid\" version=\"0.1\" byte_order=\"LittleEndian\">\n";
    } else {
        out << "<VTKFile type=\"UnstructuredGrid\" version=\"0.1\" byte_order=\"LittleEndian\" header_type=\"UInt32\" compressor=\"vtkZLibDataCompressor\">\n";
    }
    out << "  <UnstructuredGrid>\n";
    out << "    <Piece NumberOfPoints=\"" << num_points << "\" NumberOfCells=\"" << num_cells << "\">\n";

    out << "      <Points>\n";
    if (format == "ASCII") {
        out << "        <DataArray type=\"Float32\" Name=\"Points\" NumberOfComponents=\"3\" format=\"ascii\">\n          ";
        for (float v : snap.points) out << v << " ";
        out << "\n        </DataArray>\n";
    } else {
        out << "        <DataArray type=\"Float32\" Name=\"Points\" NumberOfComponents=\"3\" format=\"binary\">\n          "
            << points_encoded << "\n        </DataArray>\n";
    }
    out << "      </Points>\n";

    out << "      <PointData Vectors=\"Velocity\">\n";
    if (!snap.vel.empty()) {
        if (format == "ASCII") {
            out << "        <DataArray type=\"Float32\" Name=\"Velocity\" NumberOfComponents=\"3\" format=\"ascii\">\n          ";
            for (float v : snap.vel) out << v << " ";
            out << "\n        </DataArray>\n";
        } else {
            out << "        <DataArray type=\"Float32\" Name=\"Velocity\" NumberOfComponents=\"3\" format=\"binary\">\n          "
                << vel_encoded << "\n        </DataArray>\n";
        }
    }
    if (!snap.phase_id.empty()) {
        if (format == "ASCII") {
            out << "        <DataArray type=\"Int32\" Name=\"PhaseID\" format=\"ascii\">\n          ";
            for (int32_t v : snap.phase_id) out << v << " ";
            out << "\n        </DataArray>\n";
        } else {
            out << "        <DataArray type=\"Int32\" Name=\"PhaseID\" format=\"binary\">\n          "
                << phase_encoded << "\n        </DataArray>\n";
        }
    }
    if (!snap.volume.empty()) {
        if (format == "ASCII") {
            out << "        <DataArray type=\"Float32\" Name=\"Volume\" format=\"ascii\">\n          ";
            for (float v : snap.volume) out << v << " ";
            out << "\n        </DataArray>\n";
        } else {
            out << "        <DataArray type=\"Float32\" Name=\"Volume\" format=\"binary\">\n          "
                << vol_encoded << "\n        </DataArray>\n";
        }
    }
    if (!snap.mass.empty()) {
        if (format == "ASCII") {
            out << "        <DataArray type=\"Float32\" Name=\"Mass\" format=\"ascii\">\n          ";
            for (float v : snap.mass) out << v << " ";
            out << "\n        </DataArray>\n";
        } else {
            out << "        <DataArray type=\"Float32\" Name=\"Mass\" format=\"binary\">\n          "
                << mass_encoded << "\n        </DataArray>\n";
        }
    }
    out << "      </PointData>\n";

    out << "      <Cells>\n";
    if (format == "ASCII") {
        out << "        <DataArray type=\"Int32\" Name=\"connectivity\" format=\"ascii\">\n          ";
        for (int v : connectivity) out << v << " ";
        out << "\n        </DataArray>\n";
        out << "        <DataArray type=\"Int32\" Name=\"offsets\" format=\"ascii\">\n          ";
        for (int v : offsets) out << v << " ";
        out << "\n        </DataArray>\n";
        out << "        <DataArray type=\"UInt8\" Name=\"types\" format=\"ascii\">\n          ";
        for (int v : types) out << (int)v << " ";
        out << "\n        </DataArray>\n";
    } else {
        out << "        <DataArray type=\"Int32\" Name=\"connectivity\" format=\"binary\">\n          "
            << conn_encoded << "\n        </DataArray>\n";
        out << "        <DataArray type=\"Int32\" Name=\"offsets\" format=\"binary\">\n          "
            << off_encoded << "\n        </DataArray>\n";
        out << "        <DataArray type=\"UInt8\" Name=\"types\" format=\"binary\">\n          "
            << types_encoded << "\n        </DataArray>\n";
    }
    out << "      </Cells>\n";

    out << "    </Piece>\n";
    out << "  </UnstructuredGrid>\n";
    out << "</VTKFile>\n";
    out.close();
}

void append_pvd_timestep(const std::string& pvd_filename, double sim_time, const std::string& relative_vtu_path, const std::string& part) {
    std::vector<std::string> entries;
    if (sim_time > 0.0) {
        std::ifstream in(pvd_filename);
        if (in.good()) {
            std::string line;
            while (std::getline(in, line)) {
                if (line.find("<DataSet") != std::string::npos) {
                    if (line.find("file=\"" + relative_vtu_path + "\"") == std::string::npos) {
                        entries.push_back(line);
                    }
                }
            }
        }
    }

    std::ostringstream time_ss;
    time_ss << std::setprecision(10) << sim_time;
    std::string new_entry = "    <DataSet timestep=\"" + time_ss.str() + "\" group=\"\" part=\"" + part + "\" file=\"" + relative_vtu_path + "\"/>";
    entries.push_back(new_entry);

    std::ofstream out(pvd_filename, std::ios::trunc);
    if (!out) return;
    out << "<?xml version=\"1.0\"?>\n";
    out << "<VTKFile type=\"Collection\" version=\"0.1\" byte_order=\"LittleEndian\">\n";
    out << "  <Collection>\n";
    for (const auto& e : entries) {
        out << e << "\n";
    }
    out << "  </Collection>\n";
    out << "</VTKFile>\n";
    out.close();
}

void export_vtm_multiblock(const std::string& vtm_filename, const std::vector<MultiBlockEntry>& blocks) {
    std::ofstream out(vtm_filename);
    if (!out) return;

    out << "<?xml version=\"1.0\"?>\n";
    out << "<VTKFile type=\"vtkMultiBlockDataSet\" version=\"1.0\" byte_order=\"LittleEndian\">\n";
    out << "  <vtkMultiBlockDataSet>\n";
    for (const auto& b : blocks) {
        out << "    <Block index=\"" << b.index << "\" name=\"" << b.name << "\">\n";
        out << "      <DataSet index=\"0\" file=\"" << b.relative_filepath << "\"/>\n";
        out << "    </Block>\n";
    }
    out << "  </vtkMultiBlockDataSet>\n";
    out << "</VTKFile>\n";
    out.close();
}

void append_pvd_multiblock_timestep(const std::string& pvd_filename, double sim_time, const std::string& relative_vtm_path, const std::string& part) {
    append_pvd_timestep(pvd_filename, sim_time, relative_vtm_path, part);
}

struct StaticMeshCache {
    int num_points = 0;
    int num_cells = 0;
    std::string points_b64;
    std::string connectivity_b64;
    std::string offsets_b64;
    std::string types_b64;
};

static std::shared_ptr<const StaticMeshCache> s_obstacle_cache = nullptr;
static std::mutex s_obstacle_mutex;

static std::shared_ptr<const StaticMeshCache> s_stl_faces_cache = nullptr;
static std::mutex s_stl_faces_mutex;

void export_vtu_obstacle_surface_snapshot(const std::string& filename, const ObstacleSurfaceSnapshot3D& snap, const std::string& format) {
    (void)format;
    std::ofstream out(filename);
    if (!out) return;

    int num_points = snap.num_points;
    int num_cells = snap.num_faces;
    if (num_points <= 0 || num_cells <= 0) return;

    std::shared_ptr<const StaticMeshCache> mesh_cache;
    {
        std::lock_guard<std::mutex> lock(s_obstacle_mutex);
        if (s_obstacle_cache && s_obstacle_cache->num_points == num_points && s_obstacle_cache->num_cells == num_cells && !s_obstacle_cache->points_b64.empty()) {
            mesh_cache = s_obstacle_cache;
        } else {
            auto new_cache = std::make_shared<StaticMeshCache>();
            new_cache->num_points = num_points;
            new_cache->num_cells = num_cells;
#ifdef _OPENMP
            #pragma omp parallel sections
#endif
            {
#ifdef _OPENMP
                #pragma omp section
#endif
                { new_cache->points_b64 = binary_encode(snap.points); }
#ifdef _OPENMP
                #pragma omp section
#endif
                { new_cache->connectivity_b64 = binary_encode(snap.connectivity); }
#ifdef _OPENMP
                #pragma omp section
#endif
                { new_cache->offsets_b64 = binary_encode(snap.offsets); }
#ifdef _OPENMP
                #pragma omp section
#endif
                { new_cache->types_b64 = binary_encode(snap.types); }
            }
            s_obstacle_cache = new_cache;
            mesh_cache = new_cache;
        }
    }

    std::string enc_p, enc_rho, enc_overp, enc_imp;
#ifdef _OPENMP
    #pragma omp parallel sections
#endif
    {
#ifdef _OPENMP
        #pragma omp section
#endif
        { if (snap.has_p && !snap.p.empty()) enc_p = binary_encode(snap.p); }
#ifdef _OPENMP
        #pragma omp section
#endif
        { if (snap.has_rho && !snap.rho.empty()) enc_rho = binary_encode(snap.rho); }
#ifdef _OPENMP
        #pragma omp section
#endif
        { if (snap.has_overpressure && !snap.overpressure.empty()) enc_overp = binary_encode(snap.overpressure); }
#ifdef _OPENMP
        #pragma omp section
#endif
        { if (snap.has_impulse && !snap.impulse.empty()) enc_imp = binary_encode(snap.impulse); }
    }

    out << "<?xml version=\"1.0\"?>\n";
    out << "<VTKFile type=\"UnstructuredGrid\" version=\"0.1\" byte_order=\"LittleEndian\" header_type=\"UInt32\" compressor=\"vtkZLibDataCompressor\">\n";
    out << "  <UnstructuredGrid>\n";
    out << "    <Piece NumberOfPoints=\"" << num_points << "\" NumberOfCells=\"" << num_cells << "\">\n";

    out << "      <Points>\n";
    out << "        <DataArray type=\"Float32\" Name=\"Points\" NumberOfComponents=\"3\" format=\"binary\">\n";
    out << "          " << mesh_cache->points_b64 << "\n";
    out << "        </DataArray>\n";
    out << "      </Points>\n";

    out << "      <Cells>\n";
    out << "        <DataArray type=\"Int32\" Name=\"connectivity\" format=\"binary\">\n";
    out << "          " << mesh_cache->connectivity_b64 << "\n";
    out << "        </DataArray>\n";
    out << "        <DataArray type=\"Int32\" Name=\"offsets\" format=\"binary\">\n";
    out << "          " << mesh_cache->offsets_b64 << "\n";
    out << "        </DataArray>\n";
    out << "        <DataArray type=\"UInt8\" Name=\"types\" format=\"binary\">\n";
    out << "          " << mesh_cache->types_b64 << "\n";
    out << "        </DataArray>\n";
    out << "      </Cells>\n";

    out << "      <CellData>\n";
    if (snap.has_p && !enc_p.empty()) {
        out << "        <DataArray type=\"Float32\" Name=\"Pressure\" format=\"binary\">\n          " << enc_p << "\n        </DataArray>\n";
    }
    if (snap.has_rho && !enc_rho.empty()) {
        out << "        <DataArray type=\"Float32\" Name=\"Density\" format=\"binary\">\n          " << enc_rho << "\n        </DataArray>\n";
    }
    if (snap.has_overpressure && !enc_overp.empty()) {
        out << "        <DataArray type=\"Float32\" Name=\"Peak_Overpressure\" format=\"binary\">\n          " << enc_overp << "\n        </DataArray>\n";
    }
    if (snap.has_impulse && !enc_imp.empty()) {
        out << "        <DataArray type=\"Float32\" Name=\"Peak_Impulse\" format=\"binary\">\n          " << enc_imp << "\n        </DataArray>\n";
    }
    out << "      </CellData>\n";

    out << "    </Piece>\n";
    out << "  </UnstructuredGrid>\n";
    out << "</VTKFile>\n";

    out.close();
}

void export_vtu_stl_faces_snapshot(const std::string& filename, const STLFacesSnapshot3D& snap, const std::string& format) {
    (void)format;
    std::ofstream out(filename);
    if (!out) return;

    int num_points = snap.num_points;
    int num_cells = snap.num_faces;
    if (num_points <= 0 || num_cells <= 0) return;

    std::shared_ptr<const StaticMeshCache> mesh_cache;
    {
        std::lock_guard<std::mutex> lock(s_stl_faces_mutex);
        if (s_stl_faces_cache && s_stl_faces_cache->num_points == num_points && s_stl_faces_cache->num_cells == num_cells && !s_stl_faces_cache->points_b64.empty()) {
            mesh_cache = s_stl_faces_cache;
        } else {
            auto new_cache = std::make_shared<StaticMeshCache>();
            new_cache->num_points = num_points;
            new_cache->num_cells = num_cells;
#ifdef _OPENMP
            #pragma omp parallel sections
#endif
            {
#ifdef _OPENMP
                #pragma omp section
#endif
                { new_cache->points_b64 = binary_encode(snap.points); }
#ifdef _OPENMP
                #pragma omp section
#endif
                { new_cache->connectivity_b64 = binary_encode(snap.connectivity); }
#ifdef _OPENMP
                #pragma omp section
#endif
                { new_cache->offsets_b64 = binary_encode(snap.offsets); }
#ifdef _OPENMP
                #pragma omp section
#endif
                { new_cache->types_b64 = binary_encode(snap.types); }
            }
            s_stl_faces_cache = new_cache;
            mesh_cache = new_cache;
        }
    }

    std::string enc_p, enc_rho, enc_overp, enc_imp;
#ifdef _OPENMP
    #pragma omp parallel sections
#endif
    {
#ifdef _OPENMP
        #pragma omp section
#endif
        { if (snap.has_p && !snap.p.empty()) enc_p = binary_encode(snap.p); }
#ifdef _OPENMP
        #pragma omp section
#endif
        { if (snap.has_rho && !snap.rho.empty()) enc_rho = binary_encode(snap.rho); }
#ifdef _OPENMP
        #pragma omp section
#endif
        { if (snap.has_overpressure && !snap.overpressure.empty()) enc_overp = binary_encode(snap.overpressure); }
#ifdef _OPENMP
        #pragma omp section
#endif
        { if (snap.has_impulse && !snap.impulse.empty()) enc_imp = binary_encode(snap.impulse); }
    }

    out << "<?xml version=\"1.0\"?>\n";
    out << "<VTKFile type=\"UnstructuredGrid\" version=\"0.1\" byte_order=\"LittleEndian\" header_type=\"UInt32\" compressor=\"vtkZLibDataCompressor\">\n";
    out << "  <UnstructuredGrid>\n";
    out << "    <Piece NumberOfPoints=\"" << num_points << "\" NumberOfCells=\"" << num_cells << "\">\n";

    out << "      <Points>\n";
    out << "        <DataArray type=\"Float32\" Name=\"Points\" NumberOfComponents=\"3\" format=\"binary\">\n";
    out << "          " << mesh_cache->points_b64 << "\n";
    out << "        </DataArray>\n";
    out << "      </Points>\n";

    out << "      <Cells>\n";
    out << "        <DataArray type=\"Int32\" Name=\"connectivity\" format=\"binary\">\n";
    out << "          " << mesh_cache->connectivity_b64 << "\n";
    out << "        </DataArray>\n";
    out << "        <DataArray type=\"Int32\" Name=\"offsets\" format=\"binary\">\n";
    out << "          " << mesh_cache->offsets_b64 << "\n";
    out << "        </DataArray>\n";
    out << "        <DataArray type=\"UInt8\" Name=\"types\" format=\"binary\">\n";
    out << "          " << mesh_cache->types_b64 << "\n";
    out << "        </DataArray>\n";
    out << "      </Cells>\n";

    out << "      <PointData>\n";
    if (snap.has_p && !enc_p.empty()) {
        out << "        <DataArray type=\"Float32\" Name=\"Pressure\" format=\"binary\">\n          " << enc_p << "\n        </DataArray>\n";
    }
    if (snap.has_rho && !enc_rho.empty()) {
        out << "        <DataArray type=\"Float32\" Name=\"Density\" format=\"binary\">\n          " << enc_rho << "\n        </DataArray>\n";
    }
    if (snap.has_overpressure && !enc_overp.empty()) {
        out << "        <DataArray type=\"Float32\" Name=\"Peak_Overpressure\" format=\"binary\">\n          " << enc_overp << "\n        </DataArray>\n";
    }
    if (snap.has_impulse && !enc_imp.empty()) {
        out << "        <DataArray type=\"Float32\" Name=\"Peak_Impulse\" format=\"binary\">\n          " << enc_imp << "\n        </DataArray>\n";
    }
    out << "      </PointData>\n";

    out << "    </Piece>\n";
    out << "  </UnstructuredGrid>\n";
    out << "</VTKFile>\n";

    out.close();
}

std::vector<Triangle> subdivide_triangles_to_cell_size(const std::vector<Triangle>& input_triangles, double target_cell_size, int max_depth) {
    if (input_triangles.empty()) return {};
    auto t_start = std::chrono::high_resolution_clock::now();

    double target_edge = std::max(target_cell_size, 1e-4);
    double target_edge2 = target_edge * target_edge;
    size_t n_in = input_triangles.size();

    // Phase 1: Parallel fast check - count how many triangles actually exceed target_edge2
    size_t large_count = 0;
#ifdef _OPENMP
    #pragma omp parallel for reduction(+:large_count) schedule(static)
#endif
    for (size_t i = 0; i < n_in; ++i) {
        const auto& t = input_triangles[i];
        double l01_2 = (double)(t.v1.x - t.v0.x)*(t.v1.x - t.v0.x) + (double)(t.v1.y - t.v0.y)*(t.v1.y - t.v0.y) + (double)(t.v1.z - t.v0.z)*(t.v1.z - t.v0.z);
        double l12_2 = (double)(t.v2.x - t.v1.x)*(t.v2.x - t.v1.x) + (double)(t.v2.y - t.v1.y)*(t.v2.y - t.v1.y) + (double)(t.v2.z - t.v1.z)*(t.v2.z - t.v1.z);
        double l20_2 = (double)(t.v0.x - t.v2.x)*(t.v0.x - t.v2.x) + (double)(t.v0.y - t.v2.y)*(t.v0.y - t.v2.y) + (double)(t.v0.z - t.v2.z)*(t.v0.z - t.v2.z);
        if (std::max({l01_2, l12_2, l20_2}) > target_edge2) {
            large_count++;
        }
    }

    if (large_count == 0) {
        auto t_end = std::chrono::high_resolution_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
        std::cout << "[INFO] All " << n_in << " CAD triangles already satisfy max edge " << target_edge << " m (checked in " << ms << " ms). No subdivision required." << std::endl;
        return input_triangles;
    }

    int num_threads = 1;
#ifdef _OPENMP
    num_threads = omp_get_max_threads();
#endif

    std::cout << "[INFO] Tessellating " << large_count << " large triangles (out of " << n_in << ") to max edge " << target_edge << " m using OpenMP with " << num_threads << " threads..." << std::endl;

    // Phase 2: Parallel chunked subdivision with Longest-Edge Bisection
    std::vector<std::vector<Triangle>> thread_buffers(num_threads);
    const size_t max_total_triangles = std::max((size_t)16000000, n_in * 6);
    std::atomic<size_t> global_triangle_count{n_in};

#ifdef _OPENMP
    #pragma omp parallel
#endif
    {
        int tid = 0;
#ifdef _OPENMP
        tid = omp_get_thread_num();
#endif
        auto& local_out = thread_buffers[tid];
        size_t est_chunk = (n_in / num_threads) + (large_count / num_threads) * 4;
        local_out.reserve(est_chunk);

        struct LocalTri {
            Triangle t;
            int depth;
        };
        std::vector<LocalTri> stack;
        stack.reserve(32);

#ifdef _OPENMP
        #pragma omp for schedule(dynamic, 2048)
#endif
        for (size_t i = 0; i < n_in; ++i) {
            const auto& tri = input_triangles[i];

            // Ensure input triangle has a valid unit normal
            Triangle safe_tri = tri;
            double n_len2 = (double)tri.normal.x * tri.normal.x + (double)tri.normal.y * tri.normal.y + (double)tri.normal.z * tri.normal.z;
            if (n_len2 < 1e-8) {
                double ex1 = tri.v1.x - tri.v0.x, ey1 = tri.v1.y - tri.v0.y, ez1 = tri.v1.z - tri.v0.z;
                double ex2 = tri.v2.x - tri.v0.x, ey2 = tri.v2.y - tri.v0.y, ez2 = tri.v2.z - tri.v0.z;
                double nx = ey1 * ez2 - ez1 * ey2;
                double ny = ez1 * ex2 - ex1 * ez2;
                double nz = ex1 * ey2 - ey1 * ex2;
                double elen = std::sqrt(nx * nx + ny * ny + nz * nz);
                if (elen > 1e-12) {
                    safe_tri.normal = { (float)(nx / elen), (float)(ny / elen), (float)(nz / elen) };
                } else {
                    safe_tri.normal = { 0.0f, 0.0f, 1.0f };
                }
            } else {
                double inv = 1.0 / std::sqrt(n_len2);
                safe_tri.normal = { (float)(tri.normal.x * inv), (float)(tri.normal.y * inv), (float)(tri.normal.z * inv) };
            }

            double l01_2 = (double)(safe_tri.v1.x - safe_tri.v0.x)*(safe_tri.v1.x - safe_tri.v0.x) + (double)(safe_tri.v1.y - safe_tri.v0.y)*(safe_tri.v1.y - safe_tri.v0.y) + (double)(safe_tri.v1.z - safe_tri.v0.z)*(safe_tri.v1.z - safe_tri.v0.z);
            double l12_2 = (double)(safe_tri.v2.x - safe_tri.v1.x)*(safe_tri.v2.x - safe_tri.v1.x) + (double)(safe_tri.v2.y - safe_tri.v1.y)*(safe_tri.v2.y - safe_tri.v1.y) + (double)(safe_tri.v2.z - safe_tri.v1.z)*(safe_tri.v2.z - safe_tri.v1.z);
            double l20_2 = (double)(safe_tri.v0.x - safe_tri.v2.x)*(safe_tri.v0.x - safe_tri.v2.x) + (double)(safe_tri.v0.y - safe_tri.v2.y)*(safe_tri.v0.y - safe_tri.v2.y) + (double)(safe_tri.v0.z - safe_tri.v2.z)*(safe_tri.v0.z - safe_tri.v2.z);

            if (std::max({l01_2, l12_2, l20_2}) <= target_edge2 || global_triangle_count.load(std::memory_order_relaxed) >= max_total_triangles) {
                local_out.push_back(safe_tri);
                continue;
            }

            stack.clear();
            stack.push_back({safe_tri, 0});

            while (!stack.empty()) {
                LocalTri lt = stack.back();
                stack.pop_back();

                const auto& t = lt.t;
                double a_l01_2 = (double)(t.v1.x - t.v0.x)*(t.v1.x - t.v0.x) + (double)(t.v1.y - t.v0.y)*(t.v1.y - t.v0.y) + (double)(t.v1.z - t.v0.z)*(t.v1.z - t.v0.z);
                double a_l12_2 = (double)(t.v2.x - t.v1.x)*(t.v2.x - t.v1.x) + (double)(t.v2.y - t.v1.y)*(t.v2.y - t.v1.y) + (double)(t.v2.z - t.v1.z)*(t.v2.z - t.v1.z);
                double a_l20_2 = (double)(t.v0.x - t.v2.x)*(t.v0.x - t.v2.x) + (double)(t.v0.y - t.v2.y)*(t.v0.y - t.v2.y) + (double)(t.v0.z - t.v2.z)*(t.v0.z - t.v2.z);

                double max_edge_sq = std::max({a_l01_2, a_l12_2, a_l20_2});

                if (max_edge_sq > target_edge2 && lt.depth < max_depth && global_triangle_count.load(std::memory_order_relaxed) < max_total_triangles) {
                    int num_long_edges = (a_l01_2 > target_edge2 ? 1 : 0) +
                                         (a_l12_2 > target_edge2 ? 1 : 0) +
                                         (a_l20_2 > target_edge2 ? 1 : 0);

                    if (num_long_edges == 1 || (max_edge_sq > 2.5 * std::min({a_l01_2, a_l12_2, a_l20_2}))) {
                        // Longest-Edge Bisection (1-to-2)
                        if (a_l01_2 >= a_l12_2 && a_l01_2 >= a_l20_2) {
                            Point3D m01 = { 0.5f * (t.v0.x + t.v1.x), 0.5f * (t.v0.y + t.v1.y), 0.5f * (t.v0.z + t.v1.z) };
                            stack.push_back({ {t.v0, m01, t.v2, t.normal}, lt.depth + 1 });
                            stack.push_back({ {m01, t.v1, t.v2, t.normal}, lt.depth + 1 });
                        } else if (a_l12_2 >= a_l01_2 && a_l12_2 >= a_l20_2) {
                            Point3D m12 = { 0.5f * (t.v1.x + t.v2.x), 0.5f * (t.v1.y + t.v2.y), 0.5f * (t.v1.z + t.v2.z) };
                            stack.push_back({ {t.v0, t.v1, m12, t.normal}, lt.depth + 1 });
                            stack.push_back({ {t.v0, m12, t.v2, t.normal}, lt.depth + 1 });
                        } else {
                            Point3D m20 = { 0.5f * (t.v2.x + t.v0.x), 0.5f * (t.v2.y + t.v0.y), 0.5f * (t.v2.z + t.v0.z) };
                            stack.push_back({ {t.v0, t.v1, m20, t.normal}, lt.depth + 1 });
                            stack.push_back({ {m20, t.v1, t.v2, t.normal}, lt.depth + 1 });
                        }
                        global_triangle_count.fetch_add(1, std::memory_order_relaxed);
                    } else {
                        // Regular 1-to-4 Subdivision
                        Point3D m01 = { 0.5f * (t.v0.x + t.v1.x), 0.5f * (t.v0.y + t.v1.y), 0.5f * (t.v0.z + t.v1.z) };
                        Point3D m12 = { 0.5f * (t.v1.x + t.v2.x), 0.5f * (t.v1.y + t.v2.y), 0.5f * (t.v1.z + t.v2.z) };
                        Point3D m20 = { 0.5f * (t.v2.x + t.v0.x), 0.5f * (t.v2.y + t.v0.y), 0.5f * (t.v2.z + t.v0.z) };

                        stack.push_back({ {t.v0, m01, m20, t.normal}, lt.depth + 1 });
                        stack.push_back({ {m01, t.v1, m12, t.normal}, lt.depth + 1 });
                        stack.push_back({ {m20, m12, t.v2, t.normal}, lt.depth + 1 });
                        stack.push_back({ {m01, m12, m20, t.normal}, lt.depth + 1 });
                        global_triangle_count.fetch_add(3, std::memory_order_relaxed);
                    }
                } else {
                    local_out.push_back(t);
                }
            }
        }
    }

    // Phase 3: Parallel concatenation
    size_t total_out = 0;
    std::vector<size_t> offsets(num_threads + 1, 0);
    for (int tid = 0; tid < num_threads; ++tid) {
        offsets[tid] = total_out;
        total_out += thread_buffers[tid].size();
    }
    offsets[num_threads] = total_out;

    std::vector<Triangle> result(total_out);

#ifdef _OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (int tid = 0; tid < num_threads; ++tid) {
        if (!thread_buffers[tid].empty()) {
            std::memcpy(&result[offsets[tid]], thread_buffers[tid].data(), thread_buffers[tid].size() * sizeof(Triangle));
        }
    }

    auto t_end = std::chrono::high_resolution_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
    std::cout << "[INFO] Multi-core tessellation finished: generated " << total_out << " triangles from " << n_in << " in " << ms << " ms (" << num_threads << " OpenMP threads)." << std::endl;

    return result;
}

void clear_vtu_mesh_cache() {
    {
        std::lock_guard<std::mutex> lock1(s_obstacle_mutex);
        s_obstacle_cache.reset();
    }
    {
        std::lock_guard<std::mutex> lock2(s_stl_faces_mutex);
        s_stl_faces_cache.reset();
    }
}


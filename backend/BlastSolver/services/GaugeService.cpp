#include "GaugeService.hpp"
#include "VTKService.hpp"
#include "SolverState.hpp"
#include "HDF5Writer.hpp"

#include <iostream>
#include <fstream>
#include <sstream>
#include <iomanip>
#include <filesystem>
#include <cmath>
#include <algorithm>

std::vector<GaugeDef> global_gauges;
std::vector<double> global_gauge_times;
std::vector<GaugeHistory> global_gauges_history;
std::vector<std::string> global_pinned_gauge_ids;
std::vector<size_t> global_pinned_gauge_indices;
std::mutex global_gauges_mutex;
GaugeOutputConfig global_gauge_config;

void write_gauge_files() {
    std::lock_guard<std::mutex> lock(global_gauges_mutex);
    if (global_gauges.empty()) return;
    flush_solver_gauges_locked();

    std::string default_dir = ".";
    try {
        if (std::filesystem::current_path().filename() == "build") {
            default_dir = "..";
        }
    } catch (...) {}
    if (!global_model_filename.empty()) {
        size_t lastSlash = global_model_filename.find_last_of('/');
        if (lastSlash != std::string::npos) {
            default_dir = global_model_filename.substr(0, lastSlash);
        }
    }
    std::string out_dir = get_absolute_path(global_gauge_config.output_dir, default_dir);
    if (!global_model_id.empty()) {
        out_dir = out_dir + "/" + global_model_id;
    }

    try {
        std::filesystem::create_directories(out_dir);
    } catch (const std::exception& e) {
        std::cerr << "[ERROR] Failed to create directory: " << out_dir << " - " << e.what() << std::endl;
    }

    std::string delimiter = ", ";
    if (global_gauge_config.ascii_delimiter == "Tab") delimiter = "\t";
    else if (global_gauge_config.ascii_delimiter == "Space") delimiter = " ";

    bool has_p = global_gauge_config.qty_pressure;
    bool has_rho = global_gauge_config.qty_density;
    bool has_vel = global_gauge_config.qty_velocity;
    bool has_E = global_gauge_config.qty_energy;
    bool has_reacted = global_gauge_config.qty_reacted;
    bool has_unreacted = global_gauge_config.qty_unreacted;
    bool has_air = global_gauge_config.qty_air;
    bool has_op = global_gauge_config.qty_overpressure;
    bool has_imp = global_gauge_config.qty_impulse;

    // 1. Export ASCII
    if (global_gauge_config.export_ascii) {
        for (size_t h_idx = 0; h_idx < global_gauges_history.size(); ++h_idx) {
            const auto& hist = global_gauges_history[h_idx];
            std::string filename = out_dir + "/" + global_gauge_config.custom_filename + "_" + hist.id + ".csv";
            std::ofstream out(filename);
            if (!out.is_open()) {
                std::cerr << "[ERROR] Failed to open ASCII gauge file: " << filename << std::endl;
                continue;
            }

            out << std::scientific << std::setprecision(global_gauge_config.ascii_precision);

            if (global_gauge_config.include_header) {
                out << "Time";
                if (has_p) out << delimiter << "Pressure";
                if (has_op) out << delimiter << "Overpressure";
                if (has_imp) out << delimiter << "Impulse";
                if (has_rho) out << delimiter << "Density";
                if (has_vel) out << delimiter << "Velocity";
                if (has_E) out << delimiter << "InternalEnergy";
                if (has_reacted) out << delimiter << "Reacted_Explosive";
                if (has_unreacted) out << delimiter << "Unreacted_Explosive";
                if (has_air) out << delimiter << "Air";
                out << "\n";
            }

            for (size_t t = 0; t < global_gauge_times.size(); ++t) {
                out << global_gauge_times[t];
                if (has_p) out << delimiter << hist.channel_values[0][t];
                if (has_op) out << delimiter << hist.channel_values[7][t];
                if (has_imp) out << delimiter << hist.channel_values[8][t];
                if (has_rho) out << delimiter << hist.channel_values[1][t];
                if (has_vel) out << delimiter << hist.channel_values[2][t];
                if (has_E) out << delimiter << hist.channel_values[3][t];
                if (has_reacted) out << delimiter << hist.channel_values[4][t];
                if (has_unreacted) out << delimiter << hist.channel_values[5][t];
                if (has_air) out << delimiter << hist.channel_values[6][t];
                out << "\n";
            }
            out.close();
            std::cout << "[INFO] Exported ASCII gauge: " << filename << std::endl;
        }
    }

    // 2. Export Binary
    if (global_gauge_config.export_binary) {
        for (size_t h_idx = 0; h_idx < global_gauges_history.size(); ++h_idx) {
            const auto& hist = global_gauges_history[h_idx];
            std::string filename = out_dir + "/" + global_gauge_config.custom_filename + "_" + hist.id + ".bin";
            std::ofstream out(filename, std::ios::binary);
            if (!out.is_open()) {
                std::cerr << "[ERROR] Failed to open Binary gauge file: " << filename << std::endl;
                continue;
            }

            char magic[4] = {'B', 'G', 'D', 'G'};
            out.write(magic, 4);

            uint32_t num_times = global_gauge_times.size();
            out.write(reinterpret_cast<const char*>(&num_times), sizeof(num_times));

            uint32_t bitmask = 0;
            if (has_p) bitmask |= 1;
            if (has_rho) bitmask |= 2;
            if (has_vel) bitmask |= 4;
            if (has_E) bitmask |= 8;
            if (has_reacted) bitmask |= 16;
            if (has_unreacted) bitmask |= 32;
            if (has_air) bitmask |= 64;
            if (has_op) bitmask |= 128;
            if (has_imp) bitmask |= 256;

            out.write(reinterpret_cast<const char*>(&bitmask), sizeof(bitmask));

            for (size_t t = 0; t < global_gauge_times.size(); ++t) {
                double time_val = global_gauge_times[t];
                out.write(reinterpret_cast<const char*>(&time_val), sizeof(time_val));

                if (has_p) { double v = hist.channel_values[0][t]; out.write(reinterpret_cast<const char*>(&v), sizeof(v)); }
                if (has_rho) { double v = hist.channel_values[1][t]; out.write(reinterpret_cast<const char*>(&v), sizeof(v)); }
                if (has_vel) { double v = hist.channel_values[2][t]; out.write(reinterpret_cast<const char*>(&v), sizeof(v)); }
                if (has_E) { double v = hist.channel_values[3][t]; out.write(reinterpret_cast<const char*>(&v), sizeof(v)); }
                if (has_reacted) { double v = hist.channel_values[4][t]; out.write(reinterpret_cast<const char*>(&v), sizeof(v)); }
                if (has_unreacted) { double v = hist.channel_values[5][t]; out.write(reinterpret_cast<const char*>(&v), sizeof(v)); }
                if (has_air) { double v = hist.channel_values[6][t]; out.write(reinterpret_cast<const char*>(&v), sizeof(v)); }
                if (has_op) { double v = hist.channel_values[7][t]; out.write(reinterpret_cast<const char*>(&v), sizeof(v)); }
                if (has_imp) { double v = hist.channel_values[8][t]; out.write(reinterpret_cast<const char*>(&v), sizeof(v)); }
            }
            out.close();
            std::cout << "[INFO] Exported Binary gauge: " << filename << std::endl;
        }
    }

    // 3. Export HDF5
    if (global_gauge_config.export_hdf5) {
        std::string filename = out_dir + "/" + global_gauge_config.custom_filename + ".h5";
        std::vector<std::string> gauge_ids;
        std::vector<std::vector<float>> p_data, rho_data, vel_data, E_data, reacted_data, unreacted_data, air_data, op_data, imp_data;

        for (size_t h_idx = 0; h_idx < global_gauges_history.size(); ++h_idx) {
            const auto& hist = global_gauges_history[h_idx];
            gauge_ids.push_back(hist.id);
            p_data.push_back(hist.channel_values[0]);
            rho_data.push_back(hist.channel_values[1]);
            vel_data.push_back(hist.channel_values[2]);
            E_data.push_back(hist.channel_values[3]);
            reacted_data.push_back(hist.channel_values[4]);
            unreacted_data.push_back(hist.channel_values[5]);
            air_data.push_back(hist.channel_values[6]);
            op_data.push_back(hist.channel_values[7]);
            imp_data.push_back(hist.channel_values[8]);
        }

        HDF5Writer::writeGauges(filename, global_gauge_times, gauge_ids,
                                p_data, rho_data, vel_data, E_data, reacted_data, unreacted_data, air_data, op_data, imp_data,
                                has_p, has_rho, has_vel, has_E, has_reacted, has_unreacted, has_air, has_op, has_imp);
        std::cout << "[INFO] Exported HDF5 gauge file: " << filename << std::endl;
    }
}

void read_external_gauge_file(const std::string& filepath, const std::string& format) {
    if (!std::filesystem::exists(filepath)) {
        std::cerr << "[WARN] External gauge file not found: " << filepath << std::endl;
        return;
    }

    bool is_bin = (format == "Binary Floats") || (filepath.size() >= 4 && filepath.substr(filepath.size() - 4) == ".bin");

    if (is_bin) {
        std::ifstream file(filepath, std::ios::binary);
        if (file.is_open()) {
            file.seekg(0, std::ios::end);
            size_t bytes = file.tellg();
            file.seekg(0, std::ios::beg);
            size_t num_floats = bytes / sizeof(float);
            size_t num_points = num_floats / 3;
            std::vector<float> coords(num_floats);
            file.read(reinterpret_cast<char*>(coords.data()), bytes);

            global_gauges.reserve(global_gauges.size() + num_points);
            for (size_t i = 0; i < num_points; ++i) {
                GaugeDef g;
                g.id = "P" + std::to_string(i + 1);
                g.x = coords[i * 3 + 0];
                g.y = coords[i * 3 + 1];
                g.z = coords[i * 3 + 2];
                g.r = 0.0;
                g.is_3d = true;
                global_gauges.push_back(g);
            }
            std::cout << "[INFO] Loaded " << num_points << " external binary probes from " << filepath << std::endl;
        }
    } else {
        std::ifstream file(filepath);
        if (file.is_open()) {
            std::string line;
            size_t count = 0;
            while (std::getline(file, line)) {
                if (line.empty() || line[0] == '#' || line[0] == '/' || line[0] == 'x' || line[0] == 'X') continue;
                std::stringstream ss(line);
                std::string token;
                std::vector<double> vals;
                std::string custom_id = "";
                while (std::getline(ss, token, ',')) {
                    if (token.empty()) continue;
                    try {
                        vals.push_back(std::stod(token));
                    } catch (...) {
                        if (custom_id.empty()) custom_id = token;
                    }
                }
                if (vals.size() >= 3) {
                    GaugeDef g;
                    g.id = custom_id.empty() ? ("P" + std::to_string(count + 1)) : custom_id;
                    g.x = vals[0];
                    g.y = vals[1];
                    g.z = vals[2];
                    g.r = 0.0;
                    g.is_3d = true;
                    global_gauges.push_back(g);
                    count++;
                } else if (vals.size() == 2) {
                    GaugeDef g;
                    g.id = custom_id.empty() ? ("P" + std::to_string(count + 1)) : custom_id;
                    g.r = vals[0];
                    g.z = vals[1];
                    g.x = 0.0;
                    g.y = 0.0;
                    g.is_3d = false;
                    global_gauges.push_back(g);
                    count++;
                }
            }
            std::cout << "[INFO] Loaded " << count << " external probes from " << filepath << std::endl;
        }
    }
}

void init_gauges(const nlohmann::json& msg, bool reset_history) {
    std::lock_guard<std::mutex> lock(global_gauges_mutex);
    const std::vector<GaugeDef> prev_gauges = global_gauges;
    const std::vector<std::string> prev_pinned_ids = global_pinned_gauge_ids;

    std::vector<GaugeDef> parsed_gauges;
    std::vector<std::string> parsed_pinned_ids;

    if (msg.contains("model_filename") && !msg["model_filename"].is_null()) {
        global_model_filename = msg.value("model_filename", "");
    }

    std::string source_mode = "manual";
    std::string ext_file = "";
    std::string ext_format = "Auto";

    if (msg.contains("gauge_source_mode")) source_mode = msg.value("gauge_source_mode", "manual");
    if (msg.contains("external_gauge_file")) ext_file = msg.value("external_gauge_file", "");
    if (msg.contains("external_gauge_format")) ext_format = msg.value("external_gauge_format", "Auto");

    if (msg.contains("pinned_gauge_ids") && msg["pinned_gauge_ids"].is_array()) {
        for (const auto& pid : msg["pinned_gauge_ids"]) {
            if (pid.is_string()) parsed_pinned_ids.push_back(pid.get<std::string>());
            else if (pid.is_number()) parsed_pinned_ids.push_back(std::to_string(pid.get<int>()));
        }
    }

    auto append_gauge_json = [&](const nlohmann::json& gauge) {
        if (!gauge.is_object()) return;
        GaugeDef g;
        g.id = gauge.value("id", gauge.value("name", ""));
        if (g.id.empty()) g.id = "G" + std::to_string(parsed_gauges.size() + 1);
        const bool has_r = gauge.contains("r");
        const bool has_xy = gauge.contains("x") || gauge.contains("y");
        if (has_r) {
            g.r = get_json_double(gauge, "r", 0.0);
            g.z = gauge.contains("z") ? get_json_double(gauge, "z", 0.0) : get_json_double(gauge, "y", 0.0);
            g.x = gauge.contains("x") ? get_json_double(gauge, "x", g.r) : g.r;
            g.y = get_json_double(gauge, "y", 0.0);
            g.is_3d = false;
        } else if (has_xy) {
            g.x = get_json_double(gauge, "x", 0.0);
            g.y = get_json_double(gauge, "y", 0.0);
            g.z = get_json_double(gauge, "z", 0.0);
            g.r = std::hypot(g.x, g.y);
            g.is_3d = true;
        } else {
            g.r = 0.0;
            g.z = get_json_double(gauge, "z", 0.0);
            g.x = 0.0;
            g.y = 0.0;
            g.is_3d = false;
        }
        parsed_gauges.push_back(g);
    };

    if (msg.contains("nodes") && msg["nodes"].is_array()) {
        for (const auto& node : msg["nodes"]) {
            std::string type = node.value("type", "");
            if (type == "VirtualGauges" || type == "VirtualGauges3D") {
                if (node.contains("parameters")) {
                    const auto& params = node["parameters"];
                    if (params.contains("source_mode")) source_mode = params.value("source_mode", source_mode);
                    if (params.contains("external_file_path")) ext_file = params.value("external_file_path", ext_file);
                    if (params.contains("external_file_format")) ext_format = params.value("external_file_format", ext_format);
                    if (params.contains("pinned_probe_ids") && params["pinned_probe_ids"].is_array()) {
                        for (const auto& pid : params["pinned_probe_ids"]) {
                            if (pid.is_string()) parsed_pinned_ids.push_back(pid.get<std::string>());
                            else if (pid.is_number()) parsed_pinned_ids.push_back(std::to_string(pid.get<int>()));
                        }
                    }

                    global_gauge_config.export_ascii = get_json_bool(params, "export_ascii", false);
                    global_gauge_config.export_binary = get_json_bool(params, "export_binary", false);
                    global_gauge_config.export_hdf5 = get_json_bool(params, "export_hdf5", false);
                    global_gauge_config.ascii_delimiter = params.value("ascii_delimiter", "Comma");
                    global_gauge_config.ascii_precision = params.value("ascii_precision", 6);
                    global_gauge_config.include_header = get_json_bool(params, "include_header", true);
                    global_gauge_config.output_dir = params.value("output_dir", "");
                    global_gauge_config.custom_filename = params.value("custom_filename", "gauges");
                    global_gauge_config.qty_pressure = get_json_bool(params, "qty_pressure", true);
                    global_gauge_config.qty_density = get_json_bool(params, "qty_density", true);
                    global_gauge_config.qty_velocity = get_json_bool(params, "qty_velocity", true);
                    global_gauge_config.qty_energy = get_json_bool(params, "qty_energy", true);
                    global_gauge_config.qty_reacted = get_json_bool(params, "qty_reacted", true);
                    global_gauge_config.qty_unreacted = get_json_bool(params, "qty_unreacted", true);
                    global_gauge_config.qty_air = get_json_bool(params, "qty_air", true);
                    global_gauge_config.qty_overpressure = get_json_bool(params, "qty_overpressure", true);
                    global_gauge_config.qty_impulse = get_json_bool(params, "qty_impulse", true);
                    global_gauge_config.qty_temperature = get_json_bool(params, "qty_temperature", true);
                    global_gauge_config.qty_afterburn_rate = get_json_bool(params, "qty_afterburn_rate", true);
                    global_gauge_config.qty_fuel_density = get_json_bool(params, "qty_fuel_density", true);
                }

                if (source_mode == "manual" && node.contains("parameters") && node["parameters"].contains("gauges") && node["parameters"]["gauges"].is_array()) {
                    for (const auto& gauge : node["parameters"]["gauges"]) {
                        append_gauge_json(gauge);
                    }
                }
            }
        }
    }

    if (parsed_gauges.empty() && msg.contains("gauges") && msg["gauges"].is_array()) {
        for (const auto& gauge : msg["gauges"]) {
            append_gauge_json(gauge);
        }
    }

    // Fallback: inspect domain mesh nodes when gauges are stored directly on the domain mesh (e.g. SparseDomainMesh2D / DomainMesh2D)
    if (parsed_gauges.empty() && msg.contains("nodes") && msg["nodes"].is_array()) {
        for (const auto& node : msg["nodes"]) {
            std::string type = node.value("type", "");
            if (type == "DomainMesh" || type == "DomainMesh2D" || type == "SparseDomainMesh2D" ||
                type == "DomainMesh3D" || type == "SparseDomainMesh3D" || type == "MarineHarbourDomain" ||
                type == "MPMDomain2D" || type == "MPMDomain3D") {
                if (node.contains("parameters") && node["parameters"].contains("gauges") && node["parameters"]["gauges"].is_array()) {
                    for (const auto& gauge : node["parameters"]["gauges"]) {
                        append_gauge_json(gauge);
                    }
                    if (!parsed_gauges.empty()) break;
                }
            }
        }
    }

    if (msg.contains("enable_gauges")) {
        global_enable_gauges = (msg.value("enable_gauges", "Enabled") != "Disabled");
    }

    if (msg.contains("modelId") && msg["modelId"].is_string()) {
        global_model_id = msg["modelId"].get<std::string>();
    } else if (msg.contains("model_id") && msg["model_id"].is_string()) {
        global_model_id = msg["model_id"].get<std::string>();
    }

    parse_vtk_config(msg);

    if (source_mode == "external_file" && !ext_file.empty()) {
        global_gauges.clear();
        read_external_gauge_file(ext_file, ext_format);
        parsed_gauges = global_gauges;
    }

    const bool msg_carries_gauge_schema =
        (msg.contains("nodes") && msg["nodes"].is_array()) ||
        (msg.contains("gauges") && msg["gauges"].is_array()) ||
        (source_mode == "external_file" && !ext_file.empty());

    // Critical: STEP* and EXEC_ALL* payloads do not carry `nodes` or `gauges`.
    // When `!reset_history` and no gauge schema was sent in `msg`, preserve the active gauges & history!
    if (!reset_history && parsed_gauges.empty() && !msg_carries_gauge_schema && !prev_gauges.empty()) {
        global_gauges = prev_gauges;
        global_pinned_gauge_ids = parsed_pinned_ids.empty() ? prev_pinned_ids : parsed_pinned_ids;
    } else {
        global_gauges = parsed_gauges;
        global_pinned_gauge_ids = parsed_pinned_ids;
    }

    bool same_gauges = (!reset_history) && !global_gauges.empty() && (prev_gauges.size() == global_gauges.size()) && !global_gauges_history.empty();
    if (same_gauges) {
        for (size_t i = 0; i < global_gauges.size(); ++i) {
            if (prev_gauges[i].id != global_gauges[i].id ||
                std::abs(prev_gauges[i].r - global_gauges[i].r) > 1e-9 ||
                std::abs(prev_gauges[i].z - global_gauges[i].z) > 1e-9 ||
                std::abs(prev_gauges[i].x - global_gauges[i].x) > 1e-9 ||
                std::abs(prev_gauges[i].y - global_gauges[i].y) > 1e-9) {
                same_gauges = false;
                break;
            }
        }
    }

    if (!same_gauges) {
        global_gauge_times.clear();
        global_pinned_gauge_indices.clear();
        global_gauges_history.clear();

        if (global_gauges.size() <= 64) {
            for (size_t i = 0; i < global_gauges.size(); ++i) {
                global_pinned_gauge_indices.push_back(i);
                GaugeHistory h;
                h.id = global_gauges[i].id;
                h.channel_values.resize(9);
                global_gauges_history.push_back(h);
            }
        } else {
            for (size_t i = 0; i < global_gauges.size(); ++i) {
                bool is_pinned = false;
                for (const auto& pid : global_pinned_gauge_ids) {
                    if (pid == global_gauges[i].id || pid == std::to_string(i)) {
                        is_pinned = true;
                        break;
                    }
                }
                if (is_pinned || (global_pinned_gauge_ids.empty() && global_pinned_gauge_indices.size() < 64)) {
                    global_pinned_gauge_indices.push_back(i);
                    GaugeHistory h;
                    h.id = global_gauges[i].id;
                    h.channel_values.resize(9);
                    global_gauges_history.push_back(h);
                    if (global_pinned_gauge_indices.size() >= 64) break;
                }
            }
        }
    }

    std::string default_dir = ".";
    try {
        if (std::filesystem::current_path().filename() == "build") {
            default_dir = "..";
        }
    } catch (...) {}
    if (!global_model_filename.empty()) {
        size_t lastSlash = global_model_filename.find_last_of('/');
        if (lastSlash != std::string::npos) {
            default_dir = global_model_filename.substr(0, lastSlash);
        }
    }
    if (global_gauge_config.output_dir.empty()) {
        global_gauge_config.output_dir = default_dir;
    }
    if (global_vtk_config.vtk_dir.empty()) {
        global_vtk_config.vtk_dir = default_dir;
    }

    if (!same_gauges) {
        if (global_solver_3d) {
            std::vector<Gauge3D> g3d;
            for (const auto& g : global_gauges) {
                if (g.is_3d) g3d.push_back({ g.id, g.x, g.y, g.z });
                else g3d.push_back({ g.id, g.r, 0.0, g.z });
            }
            global_solver_3d->setGauges(g3d);
        }
        if (global_solver_2d_cuda) {
            std::vector<Gauge2D> g2d;
            for (const auto& g : global_gauges) {
                g2d.push_back({ g.id, g.r, g.z });
            }
            global_solver_2d_cuda->setGauges(g2d);
        } else if (global_solver_2d) {
            std::vector<Gauge2D> g2d;
            for (const auto& g : global_gauges) {
                g2d.push_back({ g.id, g.r, g.z });
            }
            global_solver_2d->setGauges(g2d);
        }
    }

    bool has_vtk = false;
    if (msg.contains("nodes")) {
        for (const auto& node : msg["nodes"]) {
            if (node.value("type", "") == "VTKOutput") {
                has_vtk = true;
                break;
            }
        }
    }
    if (!has_vtk && msg.contains("parameters")) {
        const auto& params = msg["parameters"];
        if (params.contains("vtk_format") || params.contains("export_slices") || params.contains("export_fem") || params.contains("export_mpm") || params.contains("export_obstacles") || params.contains("export_stl_faces") || params.contains("export_cfd_2d")) {
            has_vtk = true;
        }
    }
    if (!has_vtk) {
        if (msg.contains("vtk_format") || msg.contains("export_cfd_2d") || msg.contains("export_obstacles") || msg.contains("export_stl_faces") || msg.contains("export_slices") || msg.contains("export_volumes") || msg.contains("vtk_dir")) {
            has_vtk = true;
        }
    }
    if (has_vtk) {
        global_enable_vtk = true;
        if (reset_history) {
            write_vtk_outputs(0, 0.0);
            global_last_vtk_time_1d = 0.0;
            global_last_vtk_time_2d = 0.0;
            global_last_vtk_time_3d = 0.0;
            global_last_vtk_time_fsi_2d = 0.0;
            global_last_vtk_time_fsi_3d = 0.0;
            global_last_vtk_time_fem_fsi_3d = 0.0;
            global_last_vtk_time_mpm_3d = 0.0;
            global_last_vtk_time_fem_3d = 0.0;
        }
    }
}

void sync_gauges_after_remap(const nlohmann::json& remap_msg, double start_time) {
    {
        std::lock_guard<std::mutex> lock(global_gauges_mutex);
        if (global_gauges.empty()) return;

        // Re-bind gauges onto active 2D/3D solver (handles solver reallocation & resets async sample queues)
        std::vector<double> dummy_times;
        std::vector<float> dummy_vals;
        if (global_solver_3d) {
            std::vector<Gauge3D> g3d;
            g3d.reserve(global_gauges.size());
            for (const auto& g : global_gauges) {
                if (g.is_3d) g3d.push_back({ g.id, g.x, g.y, g.z });
                else g3d.push_back({ g.id, g.r, 0.0, g.z });
            }
            global_solver_3d->setGauges(g3d);
            global_solver_3d->retrieveNewGaugeSamples(dummy_times, dummy_vals);
        } else if (global_solver_2d_cuda) {
            std::vector<Gauge2D> g2d;
            g2d.reserve(global_gauges.size());
            for (const auto& g : global_gauges) {
                g2d.push_back({ g.id, g.r, g.z });
            }
            global_solver_2d_cuda->setGauges(g2d);
            global_solver_2d_cuda->retrieveNewGaugeSamples(dummy_times, dummy_vals);
        } else if (global_solver_2d) {
            std::vector<Gauge2D> g2d;
            g2d.reserve(global_gauges.size());
            for (const auto& g : global_gauges) {
                g2d.push_back({ g.id, g.r, g.z });
            }
            global_solver_2d->setGauges(g2d);
            global_solver_2d->retrieveNewGaugeSamples(dummy_times, dummy_vals);
        }

        // Clear any unremapped t = 0.0 initial sample
        global_gauge_times.clear();
        for (auto& h : global_gauges_history) {
            for (auto& ch : h.channel_values) {
                ch.clear();
            }
            if (h.channel_values.size() < 9) h.channel_values.resize(9);
        }

        // Optionally seed pre-handoff [0, start_time) gauge history transferred from upstream Stage 1
        if (remap_msg.contains("upstream_gauge_history") && remap_msg["upstream_gauge_history"].is_object()) {
            const auto& ugh = remap_msg["upstream_gauge_history"];
            if (ugh.contains("times") && ugh["times"].is_array() && ugh.contains("values") && ugh["values"].is_object()) {
                const auto& u_times = ugh["times"];
                const auto& u_vals = ugh["values"];

                double p_atm = remap_msg.value("ambient_p", 101325.0);
                double rho_amb = remap_msg.value("ambient_rho", 1.225);
                if (global_solver_3d) {
                    p_atm = global_solver_3d->getAmbientP();
                    rho_amb = global_solver_3d->getAmbientRho();
                } else if (global_solver_2d_cuda) {
                    p_atm = global_solver_2d_cuda->getAmbientP();
                } else if (global_solver_2d) {
                    p_atm = global_solver_2d->getAmbientP();
                }
                double e_amb = p_atm / ((1.4 - 1.0) * std::max(rho_amb, 1e-6));

                std::vector<size_t> valid_t_indices;
                for (size_t ti = 0; ti < u_times.size(); ++ti) {
                    if (u_times[ti].is_number()) {
                        double tv = u_times[ti].get<double>();
                        if (tv < start_time - 1e-12) {
                            valid_t_indices.push_back(ti);
                            global_gauge_times.push_back(tv);
                        }
                    }
                }

                if (!valid_t_indices.empty()) {
                    for (auto& h : global_gauges_history) {
                        bool matched = u_vals.contains(h.id) && u_vals[h.id].is_array() && u_vals[h.id].size() >= 9;
                        for (size_t ch = 0; ch < 9; ++ch) {
                            h.channel_values[ch].reserve(valid_t_indices.size() + 16);
                            for (size_t idx : valid_t_indices) {
                                if (matched && idx < u_vals[h.id][ch].size() && u_vals[h.id][ch][idx].is_number()) {
                                    h.channel_values[ch].push_back(u_vals[h.id][ch][idx].get<float>());
                                } else {
                                    float def_v = 0.0f;
                                    if (ch == 0) def_v = static_cast<float>(p_atm);
                                    else if (ch == 1) def_v = static_cast<float>(rho_amb);
                                    else if (ch == 3) def_v = static_cast<float>(e_amb);
                                    else if (ch == 6) def_v = 1.0f;
                                    h.channel_values[ch].push_back(def_v);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // Record exact remapped state at t = start_time and flush immediately
    if (global_solver_3d) {
        record_gauges_3d(start_time);
    } else if (global_solver_2d_cuda || global_solver_2d || global_solver_mpm_2d) {
        record_gauges_2d(start_time);
    }
    flush_solver_gauges();
}

void record_gauges_1d(double t) {
    std::lock_guard<std::mutex> lock(global_gauges_mutex);
    if (global_gauges.empty() || !global_solver) return;
    int n_cells = global_solver->getNumCells();
    if (n_cells <= 0) return;
    double radius = global_solver->getRadius();
    double dx = radius / n_cells;
    double p_atm = global_solver->getAmbientP();
    
    double dt = 0.0;
    if (!global_gauge_times.empty()) {
        dt = std::max(0.0, t - global_gauge_times.back());
    }
    global_gauge_times.push_back(t);
    for (size_t h_idx = 0; h_idx < global_pinned_gauge_indices.size(); ++h_idx) {
        size_t g_idx = global_pinned_gauge_indices[h_idx];
        const auto& g = global_gauges[g_idx];
        double cell_pos = (g.r / dx) - 0.5;
        int i0 = std::clamp(static_cast<int>(std::floor(cell_pos)), 0, n_cells - 1);
        int i1 = std::clamp(i0 + 1, 0, n_cells - 1);
        float frac = static_cast<float>(std::clamp(cell_pos - static_cast<double>(i0), 0.0, 1.0));
        auto vals0 = global_solver->getCellValues(i0);
        auto vals1 = (i1 != i0) ? global_solver->getCellValues(i1) : vals0;
        float interp_p = vals0[0] + frac * (vals1[0] - vals0[0]);
        for (int ch = 0; ch < 7; ++ch) {
            float v = vals0[ch] + frac * (vals1[ch] - vals0[ch]);
            global_gauges_history[h_idx].channel_values[ch].push_back(v);
        }
        double overpressure = static_cast<double>(interp_p) - p_atm;
        global_gauges_history[h_idx].channel_values[7].push_back(static_cast<float>(overpressure));

        double impulse = 0.0;
        if (!global_gauges_history[h_idx].channel_values[8].empty()) {
            double prev_imp = global_gauges_history[h_idx].channel_values[8].back();
            double prev_op = global_gauges_history[h_idx].channel_values[7][global_gauges_history[h_idx].channel_values[7].size() - 2];
            impulse = prev_imp + 0.5 * (prev_op + overpressure) * dt;
        }
        global_gauges_history[h_idx].channel_values[8].push_back(static_cast<float>(impulse));
    }
}

void record_gauges_2d(double t) {
    std::lock_guard<std::mutex> lock(global_gauges_mutex);
    if (global_gauges.empty()) return;
    if (global_solver_2d_cuda) {
        global_solver_2d_cuda->recordGaugesAsync(t);
    } else if (global_solver_2d) {
        global_solver_2d->recordGaugesAsync(t);
    } else if (global_solver_mpm_2d) {
        int nx = global_solver_mpm_2d->getNx();
        int ny = global_solver_mpm_2d->getNy();
        float dx = global_solver_mpm_2d->getDx();
        float dy = global_solver_mpm_2d->getDy();
        if (nx <= 0 || ny <= 0 || dx <= 0.0f || dy <= 0.0f) return;

        std::vector<float> press = global_solver_mpm_2d->getGridScalarField("pressure");
        std::vector<float> rho = global_solver_mpm_2d->getGridScalarField("density");
        std::vector<float> vel = global_solver_mpm_2d->getGridScalarField("velocity");
        std::vector<float> vm = global_solver_mpm_2d->getGridScalarField("von_mises");
        std::vector<float> ep = global_solver_mpm_2d->getGridScalarField("plastic_strain");

        double dt = 0.0;
        if (!global_gauge_times.empty()) {
            dt = t - global_gauge_times.back();
        }
        global_gauge_times.push_back(t);

        for (size_t h_idx = 0; h_idx < global_pinned_gauge_indices.size(); ++h_idx) {
            size_t g_idx = global_pinned_gauge_indices[h_idx];
            const auto& g = global_gauges[g_idx];
            int i = std::clamp(static_cast<int>(g.r / dx), 0, nx - 1);
            int j = std::clamp(static_cast<int>(g.z / dy), 0, ny - 1);
            int idx = i * ny + j;
            float p_val = (idx >= 0 && idx < (int)press.size()) ? press[idx] : 0.0f;
            float r_val = (idx >= 0 && idx < (int)rho.size()) ? rho[idx] : 0.0f;
            float v_val = (idx >= 0 && idx < (int)vel.size()) ? vel[idx] : 0.0f;
            float vm_val = (idx >= 0 && idx < (int)vm.size()) ? vm[idx] : 0.0f;
            float ep_val = (idx >= 0 && idx < (int)ep.size()) ? ep[idx] : 0.0f;

            global_gauges_history[h_idx].channel_values[0].push_back(p_val);
            global_gauges_history[h_idx].channel_values[1].push_back(r_val);
            global_gauges_history[h_idx].channel_values[2].push_back(v_val);
            global_gauges_history[h_idx].channel_values[3].push_back(vm_val);
            global_gauges_history[h_idx].channel_values[4].push_back(ep_val);
            global_gauges_history[h_idx].channel_values[5].push_back(0.0);
            global_gauges_history[h_idx].channel_values[6].push_back(0.0);
            global_gauges_history[h_idx].channel_values[7].push_back(p_val);

            double impulse = 0.0;
            if (!global_gauges_history[h_idx].channel_values[8].empty()) {
                double prev_imp = global_gauges_history[h_idx].channel_values[8].back();
                double prev_op = global_gauges_history[h_idx].channel_values[7][global_gauges_history[h_idx].channel_values[7].size() - 2];
                impulse = prev_imp + 0.5 * (prev_op + static_cast<double>(p_val)) * dt;
            }
            global_gauges_history[h_idx].channel_values[8].push_back(impulse);
        }
    }
}

void record_gauges_3d(double t) {
    std::lock_guard<std::mutex> lock(global_gauges_mutex);
    if (global_gauges.empty() || !global_solver_3d) return;
    global_solver_3d->recordGaugesAsync(t);
}

namespace {
template <typename SolverT>
void record_fem_gauges_impl(SolverT* solver, double t) {
    if (!solver) return;
    const auto& nodes = solver->getNodes();
    const auto& elems = solver->getElements();
    const auto& mats = solver->getMaterialTables();
    if (nodes.empty()) return;

    double dt = 0.0;
    if (!global_gauge_times.empty()) {
        dt = std::max(0.0, t - global_gauge_times.back());
    }
    global_gauge_times.push_back(t);

    for (size_t h_idx = 0; h_idx < global_pinned_gauge_indices.size(); ++h_idx) {
        size_t g_idx = global_pinned_gauge_indices[h_idx];
        const auto& g = global_gauges[g_idx];
        const double gx = g.x, gy = g.y, gz = g.z;

        double p_val = 0.0, rho_val = 0.0, v_val = 0.0, vm_val = 0.0, ep_val = 0.0, dmg_val = 0.0;

        if (!elems.empty()) {
            size_t best_ei = 0;
            double best_d2 = std::numeric_limits<double>::max();
            bool found_elem = false;
            for (size_t ei = 0; ei < elems.size(); ++ei) {
                const auto& el = elems[ei];
                if (el.is_eroded) continue;
                const int nn = Blast::isTet4Element(el) ? 4 : 8;
                double cx = 0.0, cy = 0.0, cz = 0.0;
                for (int k = 0; k < nn; ++k) {
                    int nid = el.node_ids[k];
                    if (nid < 0 || nid >= static_cast<int>(nodes.size())) continue;
                    cx += static_cast<double>(nodes[nid].x[0]);
                    cy += static_cast<double>(nodes[nid].x[1]);
                    cz += static_cast<double>(nodes[nid].x[2]);
                }
                const double inv_nn = 1.0 / static_cast<double>(nn);
                cx *= inv_nn; cy *= inv_nn; cz *= inv_nn;
                double d2 = (cx - gx) * (cx - gx) + (cy - gy) * (cy - gy) + (cz - gz) * (cz - gz);
                if (!found_elem || d2 < best_d2) {
                    best_d2 = d2;
                    best_ei = ei;
                    found_elem = true;
                }
            }
            if (found_elem) {
                const auto& el = elems[best_ei];
                const int nn = Blast::isTet4Element(el) ? 4 : 8;
                double vx = 0.0, vy = 0.0, vz = 0.0;
                for (int k = 0; k < nn; ++k) {
                    int nid = el.node_ids[k];
                    if (nid < 0 || nid >= static_cast<int>(nodes.size())) continue;
                    vx += static_cast<double>(nodes[nid].v[0]);
                    vy += static_cast<double>(nodes[nid].v[1]);
                    vz += static_cast<double>(nodes[nid].v[2]);
                }
                const double inv_nn = 1.0 / static_cast<double>(nn);
                vx *= inv_nn; vy *= inv_nn; vz *= inv_nn;
                v_val = std::sqrt(vx * vx + vy * vy + vz * vz);
                const double s00 = static_cast<double>(el.sigma[0][0]);
                const double s11 = static_cast<double>(el.sigma[1][1]);
                const double s22 = static_cast<double>(el.sigma[2][2]);
                const double s01 = static_cast<double>(el.sigma[0][1]);
                const double s12 = static_cast<double>(el.sigma[1][2]);
                const double s20 = static_cast<double>(el.sigma[2][0]);
                p_val = -(s00 + s11 + s22) / 3.0;
                const double d01 = s00 - s11, d12 = s11 - s22, d20 = s22 - s00;
                vm_val = std::sqrt(0.5 * (d01 * d01 + d12 * d12 + d20 * d20) +
                                   3.0 * (s01 * s01 + s12 * s12 + s20 * s20));
                ep_val = static_cast<double>(el.ep_bar);
                dmg_val = static_cast<double>(el.damage);
                double rho0 = 7850.0;
                if (el.mat_id >= 0 && el.mat_id < static_cast<int>(mats.size())) {
                    rho0 = static_cast<double>(mats[el.mat_id].density);
                }
                double vol = static_cast<double>(el.V);
                double vol0 = static_cast<double>(el.V0);
                rho_val = (vol > 1e-18 && vol0 > 1e-18) ? (rho0 * (vol0 / vol)) : rho0;
            }
        }
        if (elems.empty() || (v_val == 0.0 && vm_val == 0.0)) {
            double best_d2 = std::numeric_limits<double>::max();
            size_t best_ni = 0;
            bool found_node = false;
            for (size_t ni = 0; ni < nodes.size(); ++ni) {
                double d2 = (static_cast<double>(nodes[ni].x[0]) - gx) * (static_cast<double>(nodes[ni].x[0]) - gx) +
                            (static_cast<double>(nodes[ni].x[1]) - gy) * (static_cast<double>(nodes[ni].x[1]) - gy) +
                            (static_cast<double>(nodes[ni].x[2]) - gz) * (static_cast<double>(nodes[ni].x[2]) - gz);
                if (!found_node || d2 < best_d2) {
                    best_d2 = d2;
                    best_ni = ni;
                    found_node = true;
                }
            }
            if (found_node && elems.empty()) {
                const auto& nd = nodes[best_ni];
                v_val = std::sqrt(static_cast<double>(nd.v[0]) * nd.v[0] +
                                  static_cast<double>(nd.v[1]) * nd.v[1] +
                                  static_cast<double>(nd.v[2]) * nd.v[2]);
            }
        }

        auto& hist = global_gauges_history[h_idx];
        hist.channel_values[0].push_back(static_cast<float>(p_val));
        hist.channel_values[1].push_back(static_cast<float>(rho_val));
        hist.channel_values[2].push_back(static_cast<float>(v_val));
        hist.channel_values[3].push_back(static_cast<float>(vm_val));
        hist.channel_values[4].push_back(static_cast<float>(ep_val));
        hist.channel_values[5].push_back(static_cast<float>(dmg_val));
        hist.channel_values[6].push_back(0.0f);
        hist.channel_values[7].push_back(static_cast<float>(p_val));

        double impulse = 0.0;
        if (!hist.channel_values[8].empty() && hist.channel_values[7].size() >= 2) {
            double prev_imp = hist.channel_values[8].back();
            double prev_op = hist.channel_values[7][hist.channel_values[7].size() - 2];
            impulse = prev_imp + 0.5 * (prev_op + p_val) * dt;
        }
        hist.channel_values[8].push_back(static_cast<float>(impulse));
    }
}
} // namespace

void record_gauges_fem_3d(double t) {
    std::lock_guard<std::mutex> lock(global_gauges_mutex);
    if (global_gauges.empty() || global_gauges_history.empty()) return;
    const std::string m_id = global_model_id.empty() ? "default_fem" : global_model_id;

    if (global_fem_solvers_cuda_float.count(m_id) && global_fem_solvers_cuda_float[m_id]) {
        record_fem_gauges_impl(global_fem_solvers_cuda_float[m_id].get(), t);
    } else if (global_fem_solvers_cuda_double.count(m_id) && global_fem_solvers_cuda_double[m_id]) {
        record_fem_gauges_impl(global_fem_solvers_cuda_double[m_id].get(), t);
    } else if (global_fem_solvers_float.count(m_id) && global_fem_solvers_float[m_id]) {
        record_fem_gauges_impl(global_fem_solvers_float[m_id].get(), t);
    } else if (global_fem_solvers_double.count(m_id) && global_fem_solvers_double[m_id]) {
        record_fem_gauges_impl(global_fem_solvers_double[m_id].get(), t);
    } else if (!global_fem_solvers_cuda_float.empty()) {
        record_fem_gauges_impl(global_fem_solvers_cuda_float.begin()->second.get(), t);
    } else if (!global_fem_solvers_cuda_double.empty()) {
        record_fem_gauges_impl(global_fem_solvers_cuda_double.begin()->second.get(), t);
    } else if (!global_fem_solvers_float.empty()) {
        record_fem_gauges_impl(global_fem_solvers_float.begin()->second.get(), t);
    } else if (!global_fem_solvers_double.empty()) {
        record_fem_gauges_impl(global_fem_solvers_double.begin()->second.get(), t);
    }
}

void record_gauges_sph_3d(double t) {
    std::lock_guard<std::mutex> lock(global_gauges_mutex);
    if (!global_solver_sph_3d || global_gauges.empty() || global_gauges_history.empty()) return;

    const double prev_t = global_gauge_times.empty() ? 0.0 : global_gauge_times.back();
    const double dt = std::max(0.0, t - prev_t);
    global_gauge_times.push_back(t);

    const size_t n_g = std::min(global_gauges.size(), global_gauges_history.size());
    for (size_t h_idx = 0; h_idx < n_g; ++h_idx) {
        const auto& g = global_gauges[h_idx];
        const double gx = g.is_3d ? g.x : g.r;
        const double gy = g.is_3d ? g.y : 0.0;
        const double gz = g.z;

        const Blast::SPHGaugeSample3D s = global_solver_sph_3d->sampleGauge3D(gx, gy, gz);
        const double p_val   = s.valid ? s.pressure : 0.0;
        const double rho_val = s.valid ? s.density : 0.0;
        const double v_val   = s.valid ? std::sqrt(s.vx*s.vx + s.vy*s.vy + s.vz*s.vz) : 0.0;
        const double vm_val  = s.valid ? s.von_mises : 0.0;
        const double ep_val  = s.valid ? s.plastic_strain : 0.0;
        const double dmg_val = s.valid ? s.damage : 0.0;

        auto& hist = global_gauges_history[h_idx];
        if (hist.channel_values.size() < 9) hist.channel_values.resize(9);
        hist.channel_values[0].push_back(static_cast<float>(p_val));
        hist.channel_values[1].push_back(static_cast<float>(rho_val));
        hist.channel_values[2].push_back(static_cast<float>(v_val));
        hist.channel_values[3].push_back(static_cast<float>(vm_val));
        hist.channel_values[4].push_back(static_cast<float>(ep_val));
        hist.channel_values[5].push_back(static_cast<float>(dmg_val));
        hist.channel_values[6].push_back(static_cast<float>(s.valid ? s.temperature : 293.0));
        hist.channel_values[7].push_back(static_cast<float>(p_val));

        double impulse = 0.0;
        if (!hist.channel_values[8].empty() && hist.channel_values[7].size() >= 2) {
            const double prev_imp = hist.channel_values[8].back();
            const double prev_op  = hist.channel_values[7][hist.channel_values[7].size() - 2];
            impulse = prev_imp + 0.5 * (prev_op + p_val) * dt;
        }
        hist.channel_values[8].push_back(static_cast<float>(impulse));
    }
}

void flush_solver_gauges_locked() {
    if (global_gauges.empty()) return;

    std::vector<double> times;
    std::vector<float> flat_vals;

    if (global_solver_3d) {
        global_solver_3d->retrieveNewGaugeSamples(times, flat_vals);
    } else if (global_solver_2d_cuda) {
        global_solver_2d_cuda->retrieveNewGaugeSamples(times, flat_vals);
    } else if (global_solver_2d) {
        global_solver_2d->retrieveNewGaugeSamples(times, flat_vals);
    } else {
        return;
    }

    if (times.empty()) return;

    size_t num_gauges = global_gauges.size();
    size_t num_channels = 7;
    double p_atm = 101325.0;
    if (global_solver_3d) {
        p_atm = global_solver_3d->getAmbientP();
    } else if (global_solver_2d_cuda) {
        p_atm = global_solver_2d_cuda->getAmbientP();
    } else if (global_solver_2d) {
        p_atm = global_solver_2d->getAmbientP();
    }

    for (size_t s = 0; s < times.size(); ++s) {
        double t = times[s];
        double dt = 0.0;
        if (!global_gauge_times.empty()) {
            dt = t - global_gauge_times.back();
        }
        global_gauge_times.push_back(t);

        for (size_t h_idx = 0; h_idx < global_pinned_gauge_indices.size(); ++h_idx) {
            size_t g_idx = global_pinned_gauge_indices[h_idx];
            for (size_t ch = 0; ch < 7; ++ch) {
                float val = flat_vals[s * num_gauges * num_channels + g_idx * num_channels + ch];
                global_gauges_history[h_idx].channel_values[ch].push_back(val);
            }

            double overpressure = global_gauges_history[h_idx].channel_values[0].back() - p_atm;
            global_gauges_history[h_idx].channel_values[7].push_back(overpressure);

            double impulse = 0.0;
            if (!global_gauges_history[h_idx].channel_values[8].empty()) {
                double prev_imp = global_gauges_history[h_idx].channel_values[8].back();
                double prev_op = global_gauges_history[h_idx].channel_values[7][global_gauges_history[h_idx].channel_values[7].size() - 2];
                impulse = prev_imp + 0.5 * (prev_op + overpressure) * dt;
            }
            global_gauges_history[h_idx].channel_values[8].push_back(impulse);
        }
    }
}

void flush_solver_gauges() {
    std::lock_guard<std::mutex> lock(global_gauges_mutex);
    flush_solver_gauges_locked();
}

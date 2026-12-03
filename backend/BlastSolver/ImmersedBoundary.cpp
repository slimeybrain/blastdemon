#include "ImmersedBoundary.hpp"
#ifdef _OPENMP
#include <omp.h>
#endif

std::string global_geometry_hash = "";
std::vector<GeometryTile3D> global_geometry_tiles;
int global_geometry_nx = 0;
int global_geometry_ny = 0;
int global_geometry_nz = 0;
double global_geometry_cellSize = 0.0;
std::string global_geometry_stl_filepath = "";
long long global_geometry_stl_size = 0;
long long global_geometry_stl_mtime = 0;
double global_geometry_xmin = 0.0;
double global_geometry_ymin = 0.0;
double global_geometry_zmin = 0.0;

static std::vector<Triangle> read_binary_stl_data(std::ifstream& file, uint32_t num_triangles) {
    size_t total_payload_bytes = static_cast<size_t>(num_triangles) * 50;
    std::vector<char> buffer(total_payload_bytes);
    file.read(buffer.data(), total_payload_bytes);
    if (!file && file.gcount() < static_cast<std::streamsize>(total_payload_bytes)) {
        throw std::runtime_error("Failed to read complete binary STL triangle payload (" +
                                 std::to_string(file.gcount()) + " / " +
                                 std::to_string(total_payload_bytes) + " bytes read)");
    }

    std::vector<Triangle> triangles(num_triangles);
#ifdef _OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (uint32_t i = 0; i < num_triangles; ++i) {
        const char* ptr = buffer.data() + static_cast<size_t>(i) * 50;
        float data[12];
        std::memcpy(data, ptr, 48);

        Triangle t;
        t.normal = {data[0], data[1], data[2]};
        t.v0 = {data[3], data[4], data[5]};
        t.v1 = {data[6], data[7], data[8]};
        t.v2 = {data[9], data[10], data[11]};
        triangles[i] = t;
    }
    return triangles;
}

static std::vector<Triangle> read_ascii_stl(std::ifstream& file) {
    std::vector<Triangle> triangles;
    std::string word;
    Triangle t;
    int vertex_idx = 0;
    while (file >> word) {
        if (word == "facet") {
            file >> word; // should be "normal"
            file >> t.normal.x >> t.normal.y >> t.normal.z;
            vertex_idx = 0;
        } else if (word == "vertex") {
            if (vertex_idx == 0) {
                file >> t.v0.x >> t.v0.y >> t.v0.z;
                vertex_idx++;
            } else if (vertex_idx == 1) {
                file >> t.v1.x >> t.v1.y >> t.v1.z;
                vertex_idx++;
            } else if (vertex_idx == 2) {
                file >> t.v2.x >> t.v2.y >> t.v2.z;
                vertex_idx++;
            }
        } else if (word == "endfacet") {
            triangles.push_back(t);
        }
    }
    return triangles;
}

#include <filesystem>
#include "services/SolverState.hpp"

std::vector<Triangle> read_stl(const std::string& filepath) {
    std::string effective_path = filepath;
    std::error_code ec;
    std::filesystem::path p(effective_path);

    if (!std::filesystem::exists(p, ec)) {
        std::string clean = effective_path;
        if (clean.rfind("./", 0) == 0) {
            clean = clean.substr(2);
        }
        std::filesystem::path clean_p(clean);

        if (!global_model_filename.empty()) {
            std::filesystem::path model_dir = std::filesystem::path(global_model_filename).parent_path();
            if (std::filesystem::exists(model_dir / clean_p, ec)) {
                effective_path = (model_dir / clean_p).string();
            } else if (std::filesystem::exists(model_dir / p, ec)) {
                effective_path = (model_dir / p).string();
            }
        }

        if (!std::filesystem::exists(effective_path, ec)) {
            std::filesystem::path proj_dir("/home/chris/antigrav/blastdemon");
            if (std::filesystem::exists(proj_dir / clean_p, ec)) {
                effective_path = (proj_dir / clean_p).string();
            } else if (std::filesystem::exists(proj_dir / p, ec)) {
                effective_path = (proj_dir / p).string();
            }
        }
    }

    std::ifstream file(effective_path, std::ios::binary);
    if (!file.is_open()) {
        throw std::runtime_error("Failed to open STL file: " + filepath + " (resolved to: " + effective_path + ")");
    }

    file.seekg(0, std::ios::end);
    size_t file_size = file.tellg();
    file.seekg(0, std::ios::beg);

    if (file_size < 84) {
        return read_ascii_stl(file);
    }

    char header[80];
    file.read(header, 80);
    
    uint32_t num_triangles = 0;
    file.read(reinterpret_cast<char*>(&num_triangles), 4);

    size_t expected_binary_size = 84 + static_cast<size_t>(num_triangles) * 50;
    bool is_binary = (file_size == expected_binary_size);
    
    std::string header_str(header, 5);
    if (header_str == "solid" && !is_binary) {
        file.seekg(0, std::ios::beg);
        return read_ascii_stl(file);
    }

    if (is_binary) {
        return read_binary_stl_data(file, num_triangles);
    } else {
        file.seekg(0, std::ios::beg);
        return read_ascii_stl(file);
    }
}

#include <unordered_map>
#include <algorithm>





void voxelize_geometry(
    const std::vector<Triangle>& triangles,
    const std::string& geometry_hash,
    const std::string& voxelization_method,
    std::vector<GeometryTile3D>& geom_pool,
    int nx, int ny, int nz,
    double cellSize,
    double xmin, double ymin, double zmin,
    int n_tiles_x, int n_tiles_y, int n_tiles_z,
    const std::atomic<bool>* terminate_flag,
    std::function<void(double)> progress_callback
) {
    if (progress_callback) progress_callback(0.01);

    if (geometry_hash == global_geometry_hash &&
        !global_geometry_tiles.empty() &&
        global_geometry_tiles.size() == (size_t)geom_pool.size() &&
        global_geometry_nx == nx &&
        global_geometry_ny == ny &&
        global_geometry_nz == nz &&
        std::abs(global_geometry_cellSize - cellSize) < 1e-9 &&
        std::abs(global_geometry_xmin - xmin) < 1e-9 &&
        std::abs(global_geometry_ymin - ymin) < 1e-9 &&
        std::abs(global_geometry_zmin - zmin) < 1e-9) {
        #pragma omp parallel for
        for (int t = 0; t < (int)geom_pool.size(); ++t) {
            geom_pool[t] = global_geometry_tiles[t];
        }
        std::cout << "[INFO] Loaded 3D geometry from cache (hash: " << geometry_hash << ")" << std::endl;
        return;
    }

    if (triangles.empty()) {
        int total_tiles = n_tiles_x * n_tiles_y * n_tiles_z;
        #pragma omp parallel for
        for (int t = 0; t < total_tiles; ++t) {
            std::fill(geom_pool[t].cells, geom_pool[t].cells + TILE_CELLS_3D, GeometryPayload{});
        }
        return;
    }

    if (terminate_flag && terminate_flag->load()) return;
    if (progress_callback) progress_callback(0.1);

    std::cout << "[INFO] Voxelizing 3D geometry (" << triangles.size() << " triangles) using method: " << voxelization_method << std::endl;

    int total_tiles = n_tiles_x * n_tiles_y * n_tiles_z;
    #pragma omp parallel for
    for (int t = 0; t < total_tiles; ++t) {
        std::fill(geom_pool[t].cells, geom_pool[t].cells + TILE_CELLS_3D, GeometryPayload{});
    }

    float box_half = 0.5f * (float)cellSize;

    // Normal accumulator and boundary flag vectors
    std::vector<Point3D> accumulated_normals(total_tiles * TILE_CELLS_3D, Point3D{0.0f, 0.0f, 0.0f});
    std::vector<uint8_t> has_boundary(total_tiles * TILE_CELLS_3D, 0);

    std::atomic<int> completed_triangles{0};
    int total_triangles = static_cast<int>(triangles.size());

#ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic, 1024)
#endif
    for (int i = 0; i < total_triangles; ++i) {
        if (terminate_flag && terminate_flag->load()) continue;
        const auto& tri = triangles[i];
        
        float min_x = std::min({tri.v0.x, tri.v1.x, tri.v2.x});
        float max_x = std::max({tri.v0.x, tri.v1.x, tri.v2.x});
        float min_y = std::min({tri.v0.y, tri.v1.y, tri.v2.y});
        float max_y = std::max({tri.v0.y, tri.v1.y, tri.v2.y});
        float min_z = std::min({tri.v0.z, tri.v1.z, tri.v2.z});
        float max_z = std::max({tri.v0.z, tri.v1.z, tri.v2.z});

        int gx_min = std::clamp(static_cast<int>((min_x - cellSize - xmin) / cellSize), 0, nx - 1);
        int gx_max = std::clamp(static_cast<int>((max_x + cellSize - xmin) / cellSize), 0, nx - 1);
        int gy_min = std::clamp(static_cast<int>((min_y - cellSize - ymin) / cellSize), 0, ny - 1);
        int gy_max = std::clamp(static_cast<int>((max_y + cellSize - ymin) / cellSize), 0, ny - 1);
        int gz_min = std::clamp(static_cast<int>((min_z - cellSize - zmin) / cellSize), 0, nz - 1);
        int gz_max = std::clamp(static_cast<int>((max_z + cellSize - zmin) / cellSize), 0, nz - 1);

        Point3D N_accum = tri.normal;
        float nlen_accum = std::sqrt(N_accum.x*N_accum.x + N_accum.y*N_accum.y + N_accum.z*N_accum.z);
        if (nlen_accum <= 1e-6f) {
            float ex1 = tri.v1.x - tri.v0.x, ey1 = tri.v1.y - tri.v0.y, ez1 = tri.v1.z - tri.v0.z;
            float ex2 = tri.v2.x - tri.v0.x, ey2 = tri.v2.y - tri.v0.y, ez2 = tri.v2.z - tri.v0.z;
            N_accum.x = ey1 * ez2 - ez1 * ey2;
            N_accum.y = ez1 * ex2 - ex1 * ez2;
            N_accum.z = ex1 * ey2 - ey1 * ex2;
            nlen_accum = std::sqrt(N_accum.x*N_accum.x + N_accum.y*N_accum.y + N_accum.z*N_accum.z);
        }
        if (nlen_accum > 1e-6f) {
            N_accum.x /= nlen_accum;
            N_accum.y /= nlen_accum;
            N_accum.z /= nlen_accum;
        }

        int updated_cells[128];
        int num_updated = 0;

        auto add_cell_boundary = [&](int gx, int gy, int gz) {
            if (gx < 0 || gx >= nx || gy < 0 || gy >= ny || gz < 0 || gz >= nz) return;
            int tx = gx / TILE_SIZE_3D;
            int ty = gy / TILE_SIZE_3D;
            int tz = gz / TILE_SIZE_3D;
            int t_idx = tx + ty * n_tiles_x + tz * n_tiles_x * n_tiles_y;
            int cx = gx % TILE_SIZE_3D;
            int cy = gy % TILE_SIZE_3D;
            int cz = gz % TILE_SIZE_3D;
            int idx = cx + cy * TILE_SIZE_3D + cz * TILE_SIZE_3D * TILE_SIZE_3D;
            int linear_idx = t_idx * TILE_CELLS_3D + idx;
            
            for (int k = 0; k < num_updated; ++k) {
                if (updated_cells[k] == linear_idx) return;
            }
            if (num_updated < 128) {
                updated_cells[num_updated++] = linear_idx;
            }

            has_boundary[linear_idx] = 1;
            Point3D aligned_N = N_accum;
            float cur_x = accumulated_normals[linear_idx].x;
            float cur_y = accumulated_normals[linear_idx].y;
            float cur_z = accumulated_normals[linear_idx].z;
            float dot = cur_x * aligned_N.x + cur_y * aligned_N.y + cur_z * aligned_N.z;
            if (dot < 0.0f) {
                aligned_N.x = -aligned_N.x;
                aligned_N.y = -aligned_N.y;
                aligned_N.z = -aligned_N.z;
            }
#ifdef _OPENMP
            #pragma omp atomic
            accumulated_normals[linear_idx].x += aligned_N.x;
            #pragma omp atomic
            accumulated_normals[linear_idx].y += aligned_N.y;
            #pragma omp atomic
            accumulated_normals[linear_idx].z += aligned_N.z;
#else
            accumulated_normals[linear_idx].x += aligned_N.x;
            accumulated_normals[linear_idx].y += aligned_N.y;
            accumulated_normals[linear_idx].z += aligned_N.z;
#endif
        };

        // 1. Mark cells containing the three vertices (stl nodes) of the triangle
        int gv0_x = static_cast<int>(std::floor((tri.v0.x - xmin) / cellSize));
        int gv0_y = static_cast<int>(std::floor((tri.v0.y - ymin) / cellSize));
        int gv0_z = static_cast<int>(std::floor((tri.v0.z - zmin) / cellSize));
        add_cell_boundary(gv0_x, gv0_y, gv0_z);

        int gv1_x = static_cast<int>(std::floor((tri.v1.x - xmin) / cellSize));
        int gv1_y = static_cast<int>(std::floor((tri.v1.y - ymin) / cellSize));
        int gv1_z = static_cast<int>(std::floor((tri.v1.z - zmin) / cellSize));
        add_cell_boundary(gv1_x, gv1_y, gv1_z);

        int gv2_x = static_cast<int>(std::floor((tri.v2.x - xmin) / cellSize));
        int gv2_y = static_cast<int>(std::floor((tri.v2.y - ymin) / cellSize));
        int gv2_z = static_cast<int>(std::floor((tri.v2.z - zmin) / cellSize));
        add_cell_boundary(gv2_x, gv2_y, gv2_z);

        // 2. Mark cells overlapping with the triangle
        for (int gz = gz_min; gz <= gz_max; ++gz) {
            float z_c = (float)(zmin + (gz + 0.5) * cellSize);
            for (int gy = gy_min; gy <= gy_max; ++gy) {
                float y_c = (float)(ymin + (gy + 0.5) * cellSize);
                for (int gx = gx_min; gx <= gx_max; ++gx) {
                    float x_c = (float)(xmin + (gx + 0.5) * cellSize);
                    Point3D P = {x_c, y_c, z_c};
                    if (tri_box_overlap(P, box_half, tri)) {
                        add_cell_boundary(gx, gy, gz);
                    }
                }
            }
        }

        int comp = ++completed_triangles;
        if (progress_callback && (comp % 10000 == 0 || comp == total_triangles)) {
#ifdef _OPENMP
            if (omp_get_thread_num() == 0) {
                progress_callback(0.1 + 0.3 * (double)comp / std::max(1, total_triangles));
            }
#else
            progress_callback(0.1 + 0.3 * (double)comp / std::max(1, total_triangles));
#endif
        }
    }
    if (terminate_flag && terminate_flag->load()) return;

    std::vector<uint8_t> is_inside(total_tiles * TILE_CELLS_3D, 0);

    if (voxelization_method == "watertight_floodfill") {
        std::cout << "[INFO] Performing 6-connectivity boundary flood fill..." << std::endl;
        std::vector<uint8_t> visited(nx * ny * nz, 0);
        std::vector<int> queue;
        queue.reserve(nx * ny * 6);

        auto get_linear_idx = [&](int gx, int gy, int gz) {
            int tx = gx / TILE_SIZE_3D;
            int ty = gy / TILE_SIZE_3D;
            int tz = gz / TILE_SIZE_3D;
            int t_idx = tx + ty * n_tiles_x + tz * n_tiles_x * n_tiles_y;
            int cx = gx % TILE_SIZE_3D;
            int cy = gy % TILE_SIZE_3D;
            int cz = gz % TILE_SIZE_3D;
            return t_idx * TILE_CELLS_3D + (cx + cy * TILE_SIZE_3D + cz * TILE_SIZE_3D * TILE_SIZE_3D);
        };

        // Seed domain boundary cells
        for (int gz = 0; gz < nz; ++gz) {
            for (int gy = 0; gy < ny; ++gy) {
                for (int gx : {0, nx - 1}) {
                    int idx = gx + gy * nx + gz * nx * ny;
                    int l_idx = get_linear_idx(gx, gy, gz);
                    if (!has_boundary[l_idx]) {
                        visited[idx] = 1;
                        queue.push_back(idx);
                    }
                }
            }
        }
        for (int gz = 0; gz < nz; ++gz) {
            for (int gx = 0; gx < nx; ++gx) {
                for (int gy : {0, ny - 1}) {
                    int idx = gx + gy * nx + gz * nx * ny;
                    if (!visited[idx]) {
                        int l_idx = get_linear_idx(gx, gy, gz);
                        if (!has_boundary[l_idx]) {
                            visited[idx] = 1;
                            queue.push_back(idx);
                        }
                    }
                }
            }
        }
        for (int gy = 0; gy < ny; ++gy) {
            for (int gx = 0; gx < nx; ++gx) {
                for (int gz : {0, nz - 1}) {
                    int idx = gx + gy * nx + gz * nx * ny;
                    if (!visited[idx]) {
                        int l_idx = get_linear_idx(gx, gy, gz);
                        if (!has_boundary[l_idx]) {
                            visited[idx] = 1;
                            queue.push_back(idx);
                        }
                    }
                }
            }
        }

        // BFS traversal
        size_t head = 0;
        while (head < queue.size()) {
            if (terminate_flag && terminate_flag->load()) return;
            if (progress_callback && (head % 10000 == 0 || head == queue.size() - 1)) {
                progress_callback(0.4 + 0.3 * (double)head / std::max(1, (int)queue.size() - 1));
            }
            int curr = queue[head++];
            int gz = curr / (nx * ny);
            int rem = curr % (nx * ny);
            int gy = rem / nx;
            int gx = rem % nx;

            const int dx[] = {1, -1, 0, 0, 0, 0};
            const int dy[] = {0, 0, 1, -1, 0, 0};
            const int dz[] = {0, 0, 0, 0, 1, -1};

            for (int d = 0; d < 6; ++d) {
                int nx_val = gx + dx[d];
                int ny_val = gy + dy[d];
                int nz_val = gz + dz[d];

                if (nx_val >= 0 && nx_val < nx && ny_val >= 0 && ny_val < ny && nz_val >= 0 && nz_val < nz) {
                    int n_idx = nx_val + ny_val * nx + nz_val * nx * ny;
                    if (!visited[n_idx]) {
                        int l_idx = get_linear_idx(nx_val, ny_val, nz_val);
                        if (!has_boundary[l_idx]) {
                            visited[n_idx] = 1;
                            queue.push_back(n_idx);
                        }
                    }
                }
            }
        }

        #pragma omp parallel for collapse(3)
        for (int gz = 0; gz < nz; ++gz) {
            for (int gy = 0; gy < ny; ++gy) {
                for (int gx = 0; gx < nx; ++gx) {
                    if (terminate_flag && terminate_flag->load()) continue;
                    int idx = gx + gy * nx + gz * nx * ny;
                    if (!visited[idx]) {
                        int l_idx = get_linear_idx(gx, gy, gz);
                        if (!has_boundary[l_idx]) {
                            is_inside[l_idx] = 1;
                        }
                    }
                }
            }
        }
    } else if (voxelization_method == "watertight_raycast") {
        std::cout << "[INFO] Binning triangles into Y-Z grid..." << std::endl;
        std::vector<std::vector<int>> grid_triangles(ny * nz);
        for (int i = 0; i < (int)triangles.size(); ++i) {
            const auto& tri = triangles[i];
            float min_y = std::min({tri.v0.y, tri.v1.y, tri.v2.y});
            float max_y = std::max({tri.v0.y, tri.v1.y, tri.v2.y});
            float min_z = std::min({tri.v0.z, tri.v1.z, tri.v2.z});
            float max_z = std::max({tri.v0.z, tri.v1.z, tri.v2.z});

            int gy_min = std::clamp(static_cast<int>(std::floor((min_y - ymin) / cellSize)), 0, ny - 1);
            int gy_max = std::clamp(static_cast<int>(std::floor((max_y - ymin) / cellSize)), 0, ny - 1);
            int gz_min = std::clamp(static_cast<int>(std::floor((min_z - zmin) / cellSize)), 0, nz - 1);
            int gz_max = std::clamp(static_cast<int>(std::floor((max_z - zmin) / cellSize)), 0, nz - 1);

            for (int gz = gz_min; gz <= gz_max; ++gz) {
                for (int gy = gy_min; gy <= gy_max; ++gy) {
                    grid_triangles[gy + gz * ny].push_back(i);
                }
            }
        }

        std::cout << "[INFO] Performing watertight interior voxelization..." << std::endl;
        std::atomic<int> completed_rays{0};
        #pragma omp parallel for collapse(2)
        for (int gz = 0; gz < nz; ++gz) {
            for (int gy = 0; gy < ny; ++gy) {
                if (terminate_flag && terminate_flag->load()) continue;
                float y_ray = (float)(ymin + (gy + 0.5f + 1.234e-4f) * cellSize);
                float z_ray = (float)(zmin + (gz + 0.5f + 5.678e-4f) * cellSize);

                const auto& candidate_indices = grid_triangles[gy + gz * ny];
                if (!candidate_indices.empty()) {
                    std::vector<float> intersects;
                    Point3D O = { (float)xmin - (float)cellSize, y_ray, z_ray };
                    Point3D D = { 1.0f, 0.0f, 0.0f };
                    for (int idx : candidate_indices) {
                        const auto& tri = triangles[idx];
                        float t;
                        if (ray_triangle_intersect(O, D, tri.v0, tri.v1, tri.v2, t)) {
                            intersects.push_back(O.x + t);
                        }
                    }

                    if (!intersects.empty()) {
                        std::sort(intersects.begin(), intersects.end());

                        for (int gx = 0; gx < nx; ++gx) {
                            float x_c = (float)(xmin + (gx + 0.5f) * cellSize);
                            int count = 0;
                            for (float xi : intersects) {
                                  if (xi < x_c) count++;
                                  else break;
                            }
                            if (count % 2 == 1) {
                                int tx = gx / TILE_SIZE_3D;
                                int ty = gy / TILE_SIZE_3D;
                                int tz = gz / TILE_SIZE_3D;
                                int t_idx = tx + ty * n_tiles_x + tz * n_tiles_x * n_tiles_y;
                                int cx = gx % TILE_SIZE_3D;
                                int cy = gy % TILE_SIZE_3D;
                                int cz = gz % TILE_SIZE_3D;
                                int idx = cx + cy * TILE_SIZE_3D + cz * TILE_SIZE_3D * TILE_SIZE_3D;
                                is_inside[t_idx * TILE_CELLS_3D + idx] = 1;
                            }
                        }
                    }
                }
                int comp = ++completed_rays;
                if (progress_callback && (comp % 100 == 0 || comp == ny * nz)) {
                    #ifdef _OPENMP
                    int thread_num = omp_get_thread_num();
                    #else
                    int thread_num = 0;
                    #endif
                    if (thread_num == 0) {
                        progress_callback(0.4 + 0.5 * (double)comp / (ny * nz));
                    }
                }
            }
        }
    } else if (voxelization_method == "winding_number") {
        std::cout << "[INFO] Performing generalized winding number interior voxelization..." << std::endl;
        if (triangles.size() > 50000) {
            std::cout << "[WARNING] Mesh size (" << triangles.size() << " triangles) is very large. Winding number computation may take a few seconds..." << std::endl;
        }

        std::atomic<int> completed_cells{0};
        int total_cells = nx * ny * nz;
        #pragma omp parallel for collapse(3)
        for (int gz = 0; gz < nz; ++gz) {
            for (int gy = 0; gy < ny; ++gy) {
                for (int gx = 0; gx < nx; ++gx) {
                    if (terminate_flag && terminate_flag->load()) continue;
                    int tx = gx / TILE_SIZE_3D;
                    int ty = gy / TILE_SIZE_3D;
                    int tz = gz / TILE_SIZE_3D;
                    int t_idx = tx + ty * n_tiles_x + tz * n_tiles_x * n_tiles_y;
                    int cx = gx % TILE_SIZE_3D;
                    int cy = gy % TILE_SIZE_3D;
                    int cz = gz % TILE_SIZE_3D;
                    int idx = cx + cy * TILE_SIZE_3D + cz * TILE_SIZE_3D * TILE_SIZE_3D;
                    int linear_idx = t_idx * TILE_CELLS_3D + idx;

                    if (!has_boundary[linear_idx]) {
                        float x_c = (float)(xmin + (gx + 0.5) * cellSize);
                        float y_c = (float)(ymin + (gy + 0.5) * cellSize);
                        float z_c = (float)(zmin + (gz + 0.5) * cellSize);
                        Point3D P = {x_c, y_c, z_c};

                        float sum = 0.0f;
                        for (int i = 0; i < (int)triangles.size(); ++i) {
                            sum += signed_solid_angle(P, triangles[i].v0, triangles[i].v1, triangles[i].v2);
                        }
                        float w = sum / (4.0f * (float)M_PI);
                        if (std::abs(w) > 0.5f) {
                            is_inside[linear_idx] = 1;
                        }
                    }
                    int comp = ++completed_cells;
                    if (progress_callback && (comp % 500 == 0 || comp == total_cells)) {
                        #ifdef _OPENMP
                        int thread_num = omp_get_thread_num();
                        #else
                        int thread_num = 0;
                        #endif
                        if (thread_num == 0) {
                            progress_callback(0.4 + 0.5 * (double)comp / total_cells);
                        }
                    }
                }
            }
        }
    }

    #pragma omp parallel for
    for (int t = 0; t < total_tiles; ++t) {
        int tx = t % n_tiles_x;
        int rem_t = t / n_tiles_x;
        int ty = rem_t % n_tiles_y;
        int tz = rem_t / n_tiles_y;
        for (int i = 0; i < TILE_CELLS_3D; ++i) {
            int linear_idx = t * TILE_CELLS_3D + i;
            if (has_boundary[linear_idx]) {
                float nx_val = accumulated_normals[linear_idx].x;
                float ny_val = accumulated_normals[linear_idx].y;
                float nz_val = accumulated_normals[linear_idx].z;
                float nlen = std::sqrt(nx_val*nx_val + ny_val*ny_val + nz_val*nz_val);
                if (nlen > 1e-6f) {
                    nx_val /= nlen; ny_val /= nlen; nz_val /= nlen;
                } else {
                    // Inherit continuous surface normal from 26-neighboring boundary cells
                    int cx = i % TILE_SIZE_3D;
                    int rem_c = i / TILE_SIZE_3D;
                    int cy = rem_c % TILE_SIZE_3D;
                    int cz = rem_c / TILE_SIZE_3D;
                    int gx = tx * TILE_SIZE_3D + cx;
                    int gy = ty * TILE_SIZE_3D + cy;
                    int gz = tz * TILE_SIZE_3D + cz;

                    float n_sum_x = 0.0f, n_sum_y = 0.0f, n_sum_z = 0.0f;
                    for (int dz = -1; dz <= 1; ++dz) {
                        int ngz = gz + dz;
                        if (ngz < 0 || ngz >= nz) continue;
                        for (int dy = -1; dy <= 1; ++dy) {
                            int ngy = gy + dy;
                            if (ngy < 0 || ngy >= ny) continue;
                            for (int dx = -1; dx <= 1; ++dx) {
                                if (dx == 0 && dy == 0 && dz == 0) continue;
                                int ngx = gx + dx;
                                if (ngx < 0 || ngx >= nx) continue;
                                int ntx = ngx / TILE_SIZE_3D;
                                int nty = ngy / TILE_SIZE_3D;
                                int ntz = ngz / TILE_SIZE_3D;
                                int nt_idx = ntx + nty * n_tiles_x + ntz * n_tiles_x * n_tiles_y;
                                int ncx = ngx % TILE_SIZE_3D;
                                int ncy = ngy % TILE_SIZE_3D;
                                int ncz = ngz % TILE_SIZE_3D;
                                int nl_idx = nt_idx * TILE_CELLS_3D + (ncx + ncy * TILE_SIZE_3D + ncz * TILE_SIZE_3D * TILE_SIZE_3D);
                                if (has_boundary[nl_idx]) {
                                    float nnx = accumulated_normals[nl_idx].x;
                                    float nny = accumulated_normals[nl_idx].y;
                                    float nnz = accumulated_normals[nl_idx].z;
                                    float nnlen = std::sqrt(nnx*nnx + nny*nny + nnz*nnz);
                                    if (nnlen > 1e-4f) {
                                        n_sum_x += nnx / nnlen;
                                        n_sum_y += nny / nnlen;
                                        n_sum_z += nnz / nnlen;
                                    }
                                }
                            }
                        }
                    }
                    float n_sum_len = std::sqrt(n_sum_x*n_sum_x + n_sum_y*n_sum_y + n_sum_z*n_sum_z);
                    if (n_sum_len > 1e-4f) {
                        nx_val = n_sum_x / n_sum_len;
                        ny_val = n_sum_y / n_sum_len;
                        nz_val = n_sum_z / n_sum_len;
                    } else {
                        nx_val = 1.0f; ny_val = 0.0f; nz_val = 0.0f;
                    }
                }
                geom_pool[t].cells[i] = pack_geometry_payload(true, nx_val, ny_val, nz_val);
            } else if (is_inside[linear_idx]) {
                geom_pool[t].cells[i] = pack_geometry_payload(true, 0.0f, 0.0f, 0.0f);
            }
        }
    }

    std::cout << "[INFO] Cleaning up voxelized geometry (removing isolated fluid cells)..." << std::endl;
    int num_removed = 0;
    for (int iter = 0; iter < 3; ++iter) {
        int removed_this_iter = 0;
        std::vector<GeometryTile3D> new_geom_pool = geom_pool;
        
        #pragma omp parallel for reduction(+:removed_this_iter)
        for (int gz = 0; gz < nz; ++gz) {
            for (int gy = 0; gy < ny; ++gy) {
                for (int gx = 0; gx < nx; ++gx) {
                    int tx = gx / TILE_SIZE_3D;
                    int ty = gy / TILE_SIZE_3D;
                    int tz = gz / TILE_SIZE_3D;
                    int t_idx = tx + ty * n_tiles_x + tz * n_tiles_x * n_tiles_y;
                    int cx = gx % TILE_SIZE_3D;
                    int cy = gy % TILE_SIZE_3D;
                    int cz = gz % TILE_SIZE_3D;
                    int idx = cx + cy * TILE_SIZE_3D + cz * TILE_SIZE_3D * TILE_SIZE_3D;
                    
                    if (!geom_pool[t_idx].cells[idx].is_boundary) {
                        int solid_neighbors = 0;
                        
                        auto is_solid = [&](int x, int y, int z) {
                            if (x < 0 || x >= nx || y < 0 || y >= ny || z < 0 || z >= nz) return false;
                            int ntx = x / TILE_SIZE_3D;
                            int nty = y / TILE_SIZE_3D;
                            int ntz = z / TILE_SIZE_3D;
                            int nt_idx = ntx + nty * n_tiles_x + ntz * n_tiles_x * n_tiles_y;
                            int ncx = x % TILE_SIZE_3D;
                            int ncy = y % TILE_SIZE_3D;
                            int ncz = z % TILE_SIZE_3D;
                            int nidx = ncx + ncy * TILE_SIZE_3D + ncz * TILE_SIZE_3D * TILE_SIZE_3D;
                            return geom_pool[nt_idx].cells[nidx].is_boundary != 0;
                        };
                        
                        if (is_solid(gx+1, gy, gz)) solid_neighbors++;
                        if (is_solid(gx-1, gy, gz)) solid_neighbors++;
                        if (is_solid(gx, gy+1, gz)) solid_neighbors++;
                        if (is_solid(gx, gy-1, gz)) solid_neighbors++;
                        if (is_solid(gx, gy, gz+1)) solid_neighbors++;
                        if (is_solid(gx, gy, gz-1)) solid_neighbors++;
                        
                        if (solid_neighbors >= 5) {
                            // Assign outward normal pointing towards remaining fluid direction
                            float n_out_x = 0.0f, n_out_y = 0.0f, n_out_z = 0.0f;
                            if (!is_solid(gx+1, gy, gz)) n_out_x += 1.0f;
                            if (!is_solid(gx-1, gy, gz)) n_out_x -= 1.0f;
                            if (!is_solid(gx, gy+1, gz)) n_out_y += 1.0f;
                            if (!is_solid(gx, gy-1, gz)) n_out_y -= 1.0f;
                            if (!is_solid(gx, gy, gz+1)) n_out_z += 1.0f;
                            if (!is_solid(gx, gy, gz-1)) n_out_z -= 1.0f;
                            float n_out_len = std::sqrt(n_out_x*n_out_x + n_out_y*n_out_y + n_out_z*n_out_z);
                            if (n_out_len > 1e-4f) {
                                n_out_x /= n_out_len; n_out_y /= n_out_len; n_out_z /= n_out_len;
                            }
                            new_geom_pool[t_idx].cells[idx] = pack_geometry_payload(true, n_out_x, n_out_y, n_out_z);
                            removed_this_iter++;
                        }
                    }
                }
            }
        }
        geom_pool = new_geom_pool;
        num_removed += removed_this_iter;
        if (removed_this_iter == 0) break;
    }
    
    if (num_removed > 0) {
        std::cout << "[INFO] Removed " << num_removed << " isolated fluid cells / dead ends to improve stability." << std::endl;
    }

    global_geometry_tiles = geom_pool;
    global_geometry_hash = geometry_hash;
    global_geometry_nx = nx;
    global_geometry_ny = ny;
    global_geometry_nz = nz;
    global_geometry_cellSize = cellSize;
    global_geometry_xmin = xmin;
    global_geometry_ymin = ymin;
    global_geometry_zmin = zmin;
    if (progress_callback) progress_callback(1.0);
    std::cout << "[INFO] Voxelization complete. Geometry cached with hash: " << geometry_hash << std::endl;
}

void voxelize_stl(
    const std::string& stl_filepath,
    const std::string& geometry_hash,
    const std::string& voxelization_method,
    std::vector<GeometryTile3D>& geom_pool,
    int nx, int ny, int nz,
    double cellSize,
    double xmin, double ymin, double zmin,
    int n_tiles_x, int n_tiles_y, int n_tiles_z,
    const std::atomic<bool>* terminate_flag,
    std::function<void(double)> progress_callback
) {
    if (progress_callback) progress_callback(0.01);
    long long current_size = 0;
    long long current_mtime = 0;
    if (!stl_filepath.empty()) {
        get_file_metadata(stl_filepath, current_size, current_mtime);
    }

    if (geometry_hash == global_geometry_hash &&
        stl_filepath == global_geometry_stl_filepath &&
        current_size == global_geometry_stl_size &&
        current_mtime == global_geometry_stl_mtime &&
        !global_geometry_tiles.empty() &&
        global_geometry_tiles.size() == (size_t)geom_pool.size() &&
        global_geometry_nx == nx &&
        global_geometry_ny == ny &&
        global_geometry_nz == nz &&
        std::abs(global_geometry_cellSize - cellSize) < 1e-9 &&
        std::abs(global_geometry_xmin - xmin) < 1e-9 &&
        std::abs(global_geometry_ymin - ymin) < 1e-9 &&
        std::abs(global_geometry_zmin - zmin) < 1e-9) {
        #pragma omp parallel for
        for (int t = 0; t < (int)geom_pool.size(); ++t) {
            geom_pool[t] = global_geometry_tiles[t];
        }
        std::cout << "[INFO] Loaded 3D geometry from cache (hash: " << geometry_hash << ", path: " << stl_filepath << ")" << std::endl;
        return;
    }

    if (stl_filepath.empty()) {
        int total_tiles = n_tiles_x * n_tiles_y * n_tiles_z;
        #pragma omp parallel for
        for (int t = 0; t < total_tiles; ++t) {
            std::fill(geom_pool[t].cells, geom_pool[t].cells + TILE_CELLS_3D, GeometryPayload{});
        }
        return;
    }

    std::vector<Triangle> triangles;
    try {
        triangles = read_stl(stl_filepath);
    } catch (const std::exception& e) {
        std::cerr << "[ERROR] Failed to load STL: " << e.what() << std::endl;
        return;
    }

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

    global_geometry_stl_filepath = stl_filepath;
    global_geometry_stl_size = current_size;
    global_geometry_stl_mtime = current_mtime;
}

void voxelize_flat_boundary(
    const std::vector<Triangle>& triangles,
    const std::string& voxelization_method,
    std::vector<uint8_t>& is_boundary,
    int nx, int ny, int nz,
    double cellSize,
    double xmin, double ymin, double zmin
) {
    is_boundary.assign(nx * ny * nz, 0);
    if (triangles.empty()) return;

    float box_half = 0.5f * (float)cellSize;

    // Boundary flag vector
    std::vector<uint8_t> has_boundary(nx * ny * nz, 0);

    #pragma omp parallel for
    for (int i = 0; i < (int)triangles.size(); ++i) {
        const auto& tri = triangles[i];
        
        float min_x = std::min({tri.v0.x, tri.v1.x, tri.v2.x});
        float max_x = std::max({tri.v0.x, tri.v1.x, tri.v2.x});
        float min_y = std::min({tri.v0.y, tri.v1.y, tri.v2.y});
        float max_y = std::max({tri.v0.y, tri.v1.y, tri.v2.y});
        float min_z = std::min({tri.v0.z, tri.v1.z, tri.v2.z});
        float max_z = std::max({tri.v0.z, tri.v1.z, tri.v2.z});

        int gx_min = std::clamp(static_cast<int>((min_x - cellSize - xmin) / cellSize), 0, nx - 1);
        int gx_max = std::clamp(static_cast<int>((max_x + cellSize - xmin) / cellSize), 0, nx - 1);
        int gy_min = std::clamp(static_cast<int>((min_y - cellSize - ymin) / cellSize), 0, ny - 1);
        int gy_max = std::clamp(static_cast<int>((max_y + cellSize - ymin) / cellSize), 0, ny - 1);
        int gz_min = std::clamp(static_cast<int>((min_z - cellSize - zmin) / cellSize), 0, nz - 1);
        int gz_max = std::clamp(static_cast<int>((max_z + cellSize - zmin) / cellSize), 0, nz - 1);

        for (int gz = gz_min; gz <= gz_max; ++gz) {
            float z_c = (float)(zmin + (gz + 0.5) * cellSize);
            for (int gy = gy_min; gy <= gy_max; ++gy) {
                float y_c = (float)(ymin + (gy + 0.5) * cellSize);
                for (int gx = gx_min; gx <= gx_max; ++gx) {
                    float x_c = (float)(xmin + (gx + 0.5) * cellSize);
                    Point3D P = {x_c, y_c, z_c};
                    if (tri_box_overlap(P, box_half, tri)) {
                        int idx = gx + gy * nx + gz * nx * ny;
                        #pragma omp critical
                        {
                            has_boundary[idx] = 1;
                        }
                    }
                }
            }
        }
    }

    std::vector<uint8_t> is_inside(nx * ny * nz, 0);

    if (voxelization_method == "watertight_floodfill") {
        std::vector<uint8_t> visited(nx * ny * nz, 0);
        std::vector<int> queue;
        queue.reserve(nx * ny * 6);

        // Seed domain boundary cells
        for (int gz = 0; gz < nz; ++gz) {
            for (int gy = 0; gy < ny; ++gy) {
                for (int gx : {0, nx - 1}) {
                    int idx = gx + gy * nx + gz * nx * ny;
                    if (!has_boundary[idx]) {
                        visited[idx] = 1;
                        queue.push_back(idx);
                    }
                }
            }
        }
        for (int gz = 0; gz < nz; ++gz) {
            for (int gx = 0; gx < nx; ++gx) {
                for (int gy : {0, ny - 1}) {
                    int idx = gx + gy * nx + gz * nx * ny;
                    if (!visited[idx]) {
                        if (!has_boundary[idx]) {
                            visited[idx] = 1;
                            queue.push_back(idx);
                        }
                    }
                }
            }
        }
        for (int gy = 0; gy < ny; ++gy) {
            for (int gx = 0; gx < nx; ++gx) {
                for (int gz : {0, nz - 1}) {
                    int idx = gx + gy * nx + gz * nx * ny;
                    if (!visited[idx]) {
                        if (!has_boundary[idx]) {
                            visited[idx] = 1;
                            queue.push_back(idx);
                        }
                    }
                }
            }
        }

        // BFS traversal
        size_t head = 0;
        while (head < queue.size()) {
            int curr = queue[head++];
            int gz = curr / (nx * ny);
            int rem = curr % (nx * ny);
            int gy = rem / nx;
            int gx = rem % nx;

            const int dx[] = {1, -1, 0, 0, 0, 0};
            const int dy[] = {0, 0, 1, -1, 0, 0};
            const int dz[] = {0, 0, 0, 0, 1, -1};

            for (int d = 0; d < 6; ++d) {
                int nx_val = gx + dx[d];
                int ny_val = gy + dy[d];
                int nz_val = gz + dz[d];

                if (nx_val >= 0 && nx_val < nx && ny_val >= 0 && ny_val < ny && nz_val >= 0 && nz_val < nz) {
                    int n_idx = nx_val + ny_val * nx + nz_val * nx * ny;
                    if (!visited[n_idx]) {
                        if (!has_boundary[n_idx]) {
                            visited[n_idx] = 1;
                            queue.push_back(n_idx);
                        }
                    }
                }
            }
        }

        #pragma omp parallel for collapse(3)
        for (int gz = 0; gz < nz; ++gz) {
            for (int gy = 0; gy < ny; ++gy) {
                for (int gx = 0; gx < nx; ++gx) {
                    int idx = gx + gy * nx + gz * nx * ny;
                    if (!visited[idx]) {
                        if (!has_boundary[idx]) {
                            is_inside[idx] = 1;
                        }
                    }
                }
            }
        }
    } else if (voxelization_method == "watertight_raycast") {
        std::vector<std::vector<int>> grid_triangles(ny * nz);
        for (int i = 0; i < (int)triangles.size(); ++i) {
            const auto& tri = triangles[i];
            float min_y = std::min({tri.v0.y, tri.v1.y, tri.v2.y});
            float max_y = std::max({tri.v0.y, tri.v1.y, tri.v2.y});
            float min_z = std::min({tri.v0.z, tri.v1.z, tri.v2.z});
            float max_z = std::max({tri.v0.z, tri.v1.z, tri.v2.z});

            int gy_min = std::clamp(static_cast<int>(std::floor((min_y - ymin) / cellSize)), 0, ny - 1);
            int gy_max = std::clamp(static_cast<int>(std::floor((max_y - ymin) / cellSize)), 0, ny - 1);
            int gz_min = std::clamp(static_cast<int>(std::floor((min_z - zmin) / cellSize)), 0, nz - 1);
            int gz_max = std::clamp(static_cast<int>(std::floor((max_z - zmin) / cellSize)), 0, nz - 1);

            for (int gz = gz_min; gz <= gz_max; ++gz) {
                for (int gy = gy_min; gy <= gy_max; ++gy) {
                    grid_triangles[gy + gz * ny].push_back(i);
                }
            }
        }

        #pragma omp parallel for collapse(2)
        for (int gz = 0; gz < nz; ++gz) {
            for (int gy = 0; gy < ny; ++gy) {
                float y_ray = (float)(ymin + (gy + 0.5f + 1.234e-4f) * cellSize);
                float z_ray = (float)(zmin + (gz + 0.5f + 5.678e-4f) * cellSize);

                const auto& candidate_indices = grid_triangles[gy + gz * ny];
                if (!candidate_indices.empty()) {
                    std::vector<float> intersects;
                    Point3D O = { (float)xmin - (float)cellSize, y_ray, z_ray };
                    Point3D D = { 1.0f, 0.0f, 0.0f };
                    for (int idx : candidate_indices) {
                        const auto& tri = triangles[idx];
                        float t;
                        if (ray_triangle_intersect(O, D, tri.v0, tri.v1, tri.v2, t)) {
                            intersects.push_back(O.x + t);
                        }
                    }

                    if (!intersects.empty()) {
                        std::sort(intersects.begin(), intersects.end());

                        for (int gx = 0; gx < nx; ++gx) {
                            float x_c = (float)(xmin + (gx + 0.5f) * cellSize);
                            int count = 0;
                            for (float xi : intersects) {
                                  if (xi < x_c) count++;
                                  else break;
                            }
                            if (count % 2 == 1) {
                                is_inside[gx + gy * nx + gz * nx * ny] = 1;
                            }
                        }
                    }
                }
            }
        }
    } else if (voxelization_method == "winding_number") {
        #pragma omp parallel for collapse(3)
        for (int gz = 0; gz < nz; ++gz) {
            for (int gy = 0; gy < ny; ++gy) {
                for (int gx = 0; gx < nx; ++gx) {
                    int idx = gx + gy * nx + gz * nx * ny;
                    if (!has_boundary[idx]) {
                        float x_c = (float)(xmin + (gx + 0.5) * cellSize);
                        float y_c = (float)(ymin + (gy + 0.5) * cellSize);
                        float z_c = (float)(zmin + (gz + 0.5) * cellSize);
                        Point3D P = {x_c, y_c, z_c};

                        float sum = 0.0f;
                        for (int i = 0; i < (int)triangles.size(); ++i) {
                            sum += signed_solid_angle(P, triangles[i].v0, triangles[i].v1, triangles[i].v2);
                        }
                        float w = sum / (4.0f * (float)M_PI);
                        if (std::abs(w) > 0.5f) {
                            is_inside[idx] = 1;
                        }
                    }
                }
            }
        }
    }

    #pragma omp parallel for collapse(3)
    for (int gz = 0; gz < nz; ++gz) {
        for (int gy = 0; gy < ny; ++gy) {
            for (int gx = 0; gx < nx; ++gx) {
                int idx = gx + gy * nx + gz * nx * ny;
                if (has_boundary[idx] || is_inside[idx]) {
                    is_boundary[idx] = 1;
                }
            }
        }
    }

    // Clean up isolated fluid cells
    for (int iter = 0; iter < 3; ++iter) {
        int removed_this_iter = 0;
        std::vector<uint8_t> new_is_boundary = is_boundary;
        #pragma omp parallel for collapse(3) reduction(+:removed_this_iter)
        for (int gz = 0; gz < nz; ++gz) {
            for (int gy = 0; gy < ny; ++gy) {
                for (int gx = 0; gx < nx; ++gx) {
                    int idx = gx + gy * nx + gz * nx * ny;
                    if (!is_boundary[idx]) {
                        int solid_neighbors = 0;
                        auto is_solid = [&](int x, int y, int z) {
                            if (x < 0 || x >= nx || y < 0 || y >= ny || z < 0 || z >= nz) return false;
                            return is_boundary[x + y * nx + z * nx * ny] != 0;
                        };
                        if (is_solid(gx+1, gy, gz)) solid_neighbors++;
                        if (is_solid(gx-1, gy, gz)) solid_neighbors++;
                        if (is_solid(gx, gy+1, gz)) solid_neighbors++;
                        if (is_solid(gx, gy-1, gz)) solid_neighbors++;
                        if (is_solid(gx, gy, gz+1)) solid_neighbors++;
                        if (is_solid(gx, gy, gz-1)) solid_neighbors++;
                        if (solid_neighbors >= 5) {
                            new_is_boundary[idx] = 1;
                            removed_this_iter++;
                        }
                    }
                }
            }
        }
        is_boundary = new_is_boundary;
        if (removed_this_iter == 0) break;
    }
}

namespace {
std::mutex g_patch_geom_cache_mutex;
std::unordered_map<std::string, std::vector<GeometryTile3D>> g_patch_geom_cache;
} // namespace

void clear_patch_geometry_cache() {
    std::lock_guard<std::mutex> lk(g_patch_geom_cache_mutex);
    g_patch_geom_cache.clear();
}

void voxelize_patch_geometry(
    const std::vector<Triangle>& triangles,
    const std::string& geometry_hash,
    const std::string& voxelization_method,
    std::vector<GeometryTile3D>& geom_pool,
    int nx, int ny, int nz,
    int64_t global_alloc_i0, int64_t global_alloc_j0, int64_t global_alloc_k0,
    double cellSize,
    double root_xmin, double root_ymin, double root_zmin,
    int n_tiles_x, int n_tiles_y, int n_tiles_z,
    const std::atomic<bool>* terminate_flag
) {
    const int total_tiles = n_tiles_x * n_tiles_y * n_tiles_z;
    std::string cache_key;
    if (!geometry_hash.empty()) {
        std::ostringstream oss;
        oss << geometry_hash << "|" << voxelization_method << "|"
            << global_alloc_i0 << "," << global_alloc_j0 << "," << global_alloc_k0 << "|"
            << nx << "x" << ny << "x" << nz << "|" << std::hexfloat << cellSize
            << "|" << root_xmin << "," << root_ymin << "," << root_zmin;
        cache_key = oss.str();
        std::lock_guard<std::mutex> lk(g_patch_geom_cache_mutex);
        auto it = g_patch_geom_cache.find(cache_key);
        if (it != g_patch_geom_cache.end() && static_cast<int>(it->second.size()) == total_tiles) {
            geom_pool = it->second;
            return;
        }
    }

    GeometryPayload empty_payload = pack_geometry_payload(false, 0.0f, 0.0f, 0.0f, 0.0f);
    geom_pool.assign(static_cast<size_t>(total_tiles), GeometryTile3D{});
    for (int t = 0; t < total_tiles; ++t) {
        for (int c = 0; c < TILE_CELLS_3D; ++c) {
            geom_pool[t].cells[c] = empty_payload;
        }
    }
    if (triangles.empty()) {
        if (!cache_key.empty()) {
            std::lock_guard<std::mutex> lk(g_patch_geom_cache_mutex);
            if (g_patch_geom_cache.size() >= 64) g_patch_geom_cache.clear();
            g_patch_geom_cache[cache_key] = geom_pool;
        }
        return;
    }

    // 4-cell stencil pad (1 cell for 26-neighbor normal inheritance + 3 iterations of dead-end pruning)
    // guarantees bitwise identical GeometryPayload across any shared cell of two patches!
    constexpr int PAD = 4;
    const int pnx = nx + 2 * PAD;
    const int pny = ny + 2 * PAD;
    const int pnz = nz + 2 * PAD;
    const int64_t gi_base = global_alloc_i0 - PAD;
    const int64_t gj_base = global_alloc_j0 - PAD;
    const int64_t gk_base = global_alloc_k0 - PAD;

    const size_t p_total = static_cast<size_t>(pnx) * static_cast<size_t>(pny) * static_cast<size_t>(pnz);
    auto pidx = [&](int px, int py, int pz) -> size_t {
        return static_cast<size_t>(px) + static_cast<size_t>(py) * static_cast<size_t>(pnx) +
               static_cast<size_t>(pz) * static_cast<size_t>(pnx) * static_cast<size_t>(pny);
    };

    // Global mesh X-minimum for patch-independent ray origin
    float global_tri_xmin = triangles[0].v0.x;
    for (const auto& tri : triangles) {
        global_tri_xmin = std::min({global_tri_xmin, tri.v0.x, tri.v1.x, tri.v2.x});
    }
    const float ray_origin_x = static_cast<float>(std::min(root_xmin, static_cast<double>(global_tri_xmin)) - std::max(1.0, cellSize * 8.0));
    const float box_half = static_cast<float>(0.5 * cellSize);

    const double pad_xmin = root_xmin + static_cast<double>(gi_base) * cellSize;
    const double pad_xmax = root_xmin + static_cast<double>(gi_base + pnx) * cellSize;
    const double pad_ymin = root_ymin + static_cast<double>(gj_base) * cellSize;
    const double pad_ymax = root_ymin + static_cast<double>(gj_base + pny) * cellSize;
    const double pad_zmin = root_zmin + static_cast<double>(gk_base) * cellSize;
    const double pad_zmax = root_zmin + static_cast<double>(gk_base + pnz) * cellSize;

    // Bin triangles overlapping padded patch into Y-Z columns (ascending triangle index -> deterministic!)
    std::vector<std::vector<int>> yz_surf_bins(static_cast<size_t>(pny) * static_cast<size_t>(pnz));
    std::vector<std::vector<int>> yz_ray_bins(static_cast<size_t>(pny) * static_cast<size_t>(pnz));

    const bool is_surface_only = (voxelization_method == "surface_only" ||
                                  voxelization_method == "flat" ||
                                  voxelization_method == "thin_shell");
    const bool is_winding = (voxelization_method == "winding_number");

    for (int ti = 0; ti < static_cast<int>(triangles.size()); ++ti) {
        const auto& tri = triangles[ti];
        double t_xmin = std::min({tri.v0.x, tri.v1.x, tri.v2.x});
        double t_xmax = std::max({tri.v0.x, tri.v1.x, tri.v2.x});
        double t_ymin = std::min({tri.v0.y, tri.v1.y, tri.v2.y});
        double t_ymax = std::max({tri.v0.y, tri.v1.y, tri.v2.y});
        double t_zmin = std::min({tri.v0.z, tri.v1.z, tri.v2.z});
        double t_zmax = std::max({tri.v0.z, tri.v1.z, tri.v2.z});

        if (t_ymax < pad_ymin - cellSize || t_ymin > pad_ymax + cellSize ||
            t_zmax < pad_zmin - cellSize || t_zmin > pad_zmax + cellSize) {
            continue;
        }

        int64_t gj0 = static_cast<int64_t>(std::floor((t_ymin - root_ymin) / cellSize)) - 1;
        int64_t gj1 = static_cast<int64_t>(std::floor((t_ymax - root_ymin) / cellSize)) + 1;
        int64_t gk0 = static_cast<int64_t>(std::floor((t_zmin - root_zmin) / cellSize)) - 1;
        int64_t gk1 = static_cast<int64_t>(std::floor((t_zmax - root_zmin) / cellSize)) + 1;

        int py0 = std::max(0, static_cast<int>(gj0 - gj_base));
        int py1 = std::min(pny - 1, static_cast<int>(gj1 - gj_base));
        int pz0 = std::max(0, static_cast<int>(gk0 - gk_base));
        int pz1 = std::min(pnz - 1, static_cast<int>(gk1 - gk_base));

        const bool overlaps_x_surf = !(t_xmax < pad_xmin - cellSize || t_xmin > pad_xmax + cellSize);
        const bool overlaps_x_ray  = !(t_xmin > pad_xmax + cellSize); // Keep all tris to the left of pad_xmax for +X rays!

        for (int pz = pz0; pz <= pz1; ++pz) {
            for (int py = py0; py <= py1; ++py) {
                size_t col = static_cast<size_t>(py) + static_cast<size_t>(pz) * static_cast<size_t>(pny);
                if (overlaps_x_surf) yz_surf_bins[col].push_back(ti);
                if (!is_surface_only && !is_winding && overlaps_x_ray) yz_ray_bins[col].push_back(ti);
            }
        }
    }

    std::vector<uint8_t> has_boundary(p_total, 0);
    std::vector<uint8_t> is_inside(p_total, 0);
    std::vector<Point3D> accum_normals(p_total, Point3D{0.0f, 0.0f, 0.0f});

    // Pass 1: Lock-free, thread-deterministic surface rasterization + interior classification per (py, pz) column
#ifdef _OPENMP
    #pragma omp parallel for collapse(2) schedule(dynamic, 4)
#endif
    for (int pz = 0; pz < pnz; ++pz) {
        for (int py = 0; py < pny; ++py) {
            if (terminate_flag && terminate_flag->load()) continue;
            const int64_t gj = gj_base + py;
            const int64_t gk = gk_base + pz;
            const float y_c = static_cast<float>(root_ymin + (static_cast<double>(gj) + 0.5) * cellSize);
            const float z_c = static_cast<float>(root_zmin + (static_cast<double>(gk) + 0.5) * cellSize);
            const size_t col = static_cast<size_t>(py) + static_cast<size_t>(pz) * static_cast<size_t>(pny);

            // 1a. Surface triangles in ascending triangle index order
            for (int ti : yz_surf_bins[col]) {
                const auto& tri = triangles[ti];
                Point3D e1 = {tri.v1.x - tri.v0.x, tri.v1.y - tri.v0.y, tri.v1.z - tri.v0.z};
                Point3D e2 = {tri.v2.x - tri.v0.x, tri.v2.y - tri.v0.y, tri.v2.z - tri.v0.z};
                Point3D n_raw = {
                    e1.y * e2.z - e1.z * e2.y,
                    e1.z * e2.x - e1.x * e2.z,
                    e1.x * e2.y - e1.y * e2.x
                };
                float n_len = std::sqrt(n_raw.x * n_raw.x + n_raw.y * n_raw.y + n_raw.z * n_raw.z);
                Point3D n_unit = (n_len > 1.0e-12f)
                    ? Point3D{n_raw.x / n_len, n_raw.y / n_len, n_raw.z / n_len}
                    : tri.normal;

                int64_t vx0 = static_cast<int64_t>(std::floor((std::min({tri.v0.x, tri.v1.x, tri.v2.x}) - root_xmin) / cellSize));
                int64_t vx1 = static_cast<int64_t>(std::floor((std::max({tri.v0.x, tri.v1.x, tri.v2.x}) - root_xmin) / cellSize));
                int px0 = std::max(0, static_cast<int>(vx0 - gi_base));
                int px1 = std::min(pnx - 1, static_cast<int>(vx1 - gi_base));

                int64_t v0i = static_cast<int64_t>(std::floor((tri.v0.x - root_xmin) / cellSize));
                int64_t v0j = static_cast<int64_t>(std::floor((tri.v0.y - root_ymin) / cellSize));
                int64_t v0k = static_cast<int64_t>(std::floor((tri.v0.z - root_zmin) / cellSize));
                int64_t v1i = static_cast<int64_t>(std::floor((tri.v1.x - root_xmin) / cellSize));
                int64_t v1j = static_cast<int64_t>(std::floor((tri.v1.y - root_ymin) / cellSize));
                int64_t v1k = static_cast<int64_t>(std::floor((tri.v1.z - root_zmin) / cellSize));
                int64_t v2i = static_cast<int64_t>(std::floor((tri.v2.x - root_xmin) / cellSize));
                int64_t v2j = static_cast<int64_t>(std::floor((tri.v2.y - root_ymin) / cellSize));
                int64_t v2k = static_cast<int64_t>(std::floor((tri.v2.z - root_zmin) / cellSize));

                for (int px = px0; px <= px1; ++px) {
                    const int64_t gi = gi_base + px;
                    bool hit = ((gi == v0i && gj == v0j && gk == v0k) ||
                                (gi == v1i && gj == v1j && gk == v1k) ||
                                (gi == v2i && gj == v2j && gk == v2k));
                    if (!hit) {
                        float x_c = static_cast<float>(root_xmin + (static_cast<double>(gi) + 0.5) * cellSize);
                        Point3D P = {x_c, y_c, z_c};
                        hit = tri_box_overlap(P, box_half, tri);
                    }
                    if (hit) {
                        size_t idx = pidx(px, py, pz);
                        has_boundary[idx] = 1;
                        Point3D aligned = n_unit;
                        float dot = accum_normals[idx].x * aligned.x +
                                    accum_normals[idx].y * aligned.y +
                                    accum_normals[idx].z * aligned.z;
                        if (dot < 0.0f) {
                            aligned.x = -aligned.x;
                            aligned.y = -aligned.y;
                            aligned.z = -aligned.z;
                        }
                        accum_normals[idx].x += aligned.x;
                        accum_normals[idx].y += aligned.y;
                        accum_normals[idx].z += aligned.z;
                    }
                }
            }

            // 1b. Interior classification (patch-independent!)
            if (!is_surface_only) {
                if (is_winding) {
                    for (int px = 0; px < pnx; ++px) {
                        size_t idx = pidx(px, py, pz);
                        if (has_boundary[idx]) continue;
                        const int64_t gi = gi_base + px;
                        float x_c = static_cast<float>(root_xmin + (static_cast<double>(gi) + 0.5) * cellSize);
                        Point3D P = {x_c, y_c, z_c};
                        float sum = 0.0f;
                        for (const auto& tri : triangles) {
                            sum += signed_solid_angle(P, tri.v0, tri.v1, tri.v2);
                        }
                        if (std::abs(sum / (4.0f * static_cast<float>(M_PI))) > 0.5f) {
                            is_inside[idx] = 1;
                        }
                    }
                } else if (!yz_ray_bins[col].empty()) {
                    // Deterministic global +X ray parity from ray_origin_x
                    float y_ray = static_cast<float>(root_ymin + (static_cast<double>(gj) + 0.5 + 1.234e-4) * cellSize);
                    float z_ray = static_cast<float>(root_zmin + (static_cast<double>(gk) + 0.5 + 5.678e-4) * cellSize);
                    Point3D O = {ray_origin_x, y_ray, z_ray};
                    Point3D D = {1.0f, 0.0f, 0.0f};
                    std::vector<float> hits;
                    for (int ti : yz_ray_bins[col]) {
                        const auto& tri = triangles[ti];
                        float t = 0.0f;
                        if (ray_triangle_intersect(O, D, tri.v0, tri.v1, tri.v2, t)) {
                            hits.push_back(O.x + t);
                        }
                    }
                    if (!hits.empty()) {
                        std::sort(hits.begin(), hits.end());
                        // Deduplicate grazing double-edge hits within 1e-5 * dx
                        const float dedup_eps = static_cast<float>(1.0e-5 * cellSize);
                        std::vector<float> clean_hits;
                        clean_hits.reserve(hits.size());
                        for (float hx : hits) {
                            if (clean_hits.empty() || std::abs(hx - clean_hits.back()) > dedup_eps) {
                                clean_hits.push_back(hx);
                            }
                        }
                        for (int px = 0; px < pnx; ++px) {
                            size_t idx = pidx(px, py, pz);
                            if (has_boundary[idx]) continue;
                            const int64_t gi = gi_base + px;
                            float x_c = static_cast<float>(root_xmin + (static_cast<double>(gi) + 0.5) * cellSize);
                            int cnt = 0;
                            for (float hx : clean_hits) {
                                if (hx < x_c) ++cnt;
                                else break;
                            }
                            if ((cnt & 1) != 0) {
                                is_inside[idx] = 1;
                            }
                        }
                    }
                }
            }
        }
    }

    // Pass 2: Pack padded GeometryPayload array (with 26-neighbor normal inheritance on padded grid)
    std::vector<GeometryPayload> pad_payload(p_total, empty_payload);
#ifdef _OPENMP
    #pragma omp parallel for collapse(3) schedule(static)
#endif
    for (int pz = 0; pz < pnz; ++pz) {
        for (int py = 0; py < pny; ++py) {
            for (int px = 0; px < pnx; ++px) {
                size_t idx = pidx(px, py, pz);
                if (has_boundary[idx]) {
                    float nx_v = accum_normals[idx].x;
                    float ny_v = accum_normals[idx].y;
                    float nz_v = accum_normals[idx].z;
                    float nlen = std::sqrt(nx_v * nx_v + ny_v * ny_v + nz_v * nz_v);
                    if (nlen > 1.0e-6f) {
                        nx_v /= nlen; ny_v /= nlen; nz_v /= nlen;
                    } else {
                        float sx = 0.0f, sy = 0.0f, sz = 0.0f;
                        for (int dz = -1; dz <= 1; ++dz) {
                            int nz_i = pz + dz;
                            if (nz_i < 0 || nz_i >= pnz) continue;
                            for (int dy = -1; dy <= 1; ++dy) {
                                int ny_i = py + dy;
                                if (ny_i < 0 || ny_i >= pny) continue;
                                for (int dx_i = -1; dx_i <= 1; ++dx_i) {
                                    if (dx_i == 0 && dy == 0 && dz == 0) continue;
                                    int nx_i = px + dx_i;
                                    if (nx_i < 0 || nx_i >= pnx) continue;
                                    size_t nidx = pidx(nx_i, ny_i, nz_i);
                                    if (has_boundary[nidx]) {
                                        float nnx = accum_normals[nidx].x;
                                        float nny = accum_normals[nidx].y;
                                        float nnz = accum_normals[nidx].z;
                                        float nnl = std::sqrt(nnx * nnx + nny * nny + nnz * nnz);
                                        if (nnl > 1.0e-4f) {
                                            sx += nnx / nnl; sy += nny / nnl; sz += nnz / nnl;
                                        }
                                    }
                                }
                            }
                        }
                        float sl = std::sqrt(sx * sx + sy * sy + sz * sz);
                        if (sl > 1.0e-4f) {
                            nx_v = sx / sl; ny_v = sy / sl; nz_v = sz / sl;
                        } else {
                            nx_v = 1.0f; ny_v = 0.0f; nz_v = 0.0f;
                        }
                    }
                    pad_payload[idx] = pack_geometry_payload(true, nx_v, ny_v, nz_v, 1.0f);
                } else if (is_inside[idx]) {
                    pad_payload[idx] = pack_geometry_payload(true, 0.0f, 0.0f, 0.0f, 1.0f);
                }
            }
        }
    }

    // Pass 3: 3-iteration dead-end fluid cell pruning on the padded volume
    for (int iter = 0; iter < 3; ++iter) {
        int removed = 0;
        std::vector<GeometryPayload> next_payload = pad_payload;
#ifdef _OPENMP
        #pragma omp parallel for collapse(3) reduction(+:removed) schedule(static)
#endif
        for (int pz = 1; pz < pnz - 1; ++pz) {
            for (int py = 1; py < pny - 1; ++py) {
                for (int px = 1; px < pnx - 1; ++px) {
                    size_t idx = pidx(px, py, pz);
                    if (!pad_payload[idx].is_boundary) {
                        int s_px = pad_payload[pidx(px + 1, py, pz)].is_boundary;
                        int s_mx = pad_payload[pidx(px - 1, py, pz)].is_boundary;
                        int s_py = pad_payload[pidx(px, py + 1, pz)].is_boundary;
                        int s_my = pad_payload[pidx(px, py - 1, pz)].is_boundary;
                        int s_pz = pad_payload[pidx(px, py, pz + 1)].is_boundary;
                        int s_mz = pad_payload[pidx(px, py, pz - 1)].is_boundary;
                        int solid_nb = s_px + s_mx + s_py + s_my + s_pz + s_mz;
                        if (solid_nb >= 5) {
                            float nox = (!s_px ? 1.0f : 0.0f) - (!s_mx ? 1.0f : 0.0f);
                            float noy = (!s_py ? 1.0f : 0.0f) - (!s_my ? 1.0f : 0.0f);
                            float noz = (!s_pz ? 1.0f : 0.0f) - (!s_mz ? 1.0f : 0.0f);
                            float nlen = std::sqrt(nox * nox + noy * noy + noz * noz);
                            if (nlen > 1.0e-4f) {
                                nox /= nlen; noy /= nlen; noz /= nlen;
                            }
                            next_payload[idx] = pack_geometry_payload(true, nox, noy, noz, 1.0f);
                            ++removed;
                        }
                    }
                }
            }
        }
        pad_payload.swap(next_payload);
        if (removed == 0) break;
    }

    // Extract interior + halo [0, nx) x [0, ny) x [0, nz) from [PAD, PAD + n) into tiled geom_pool
#ifdef _OPENMP
    #pragma omp parallel for collapse(3) schedule(static)
#endif
    for (int gz = 0; gz < nz; ++gz) {
        for (int gy = 0; gy < ny; ++gy) {
            for (int gx = 0; gx < nx; ++gx) {
                int t_idx = (gx >> 3) + (gy >> 3) * n_tiles_x + (gz >> 3) * n_tiles_x * n_tiles_y;
                int c_idx = (gx & 7) + ((gy & 7) << 3) + ((gz & 7) << 6);
                geom_pool[t_idx].cells[c_idx] = pad_payload[pidx(gx + PAD, gy + PAD, gz + PAD)];
            }
        }
    }

    if (!cache_key.empty()) {
        std::lock_guard<std::mutex> lk(g_patch_geom_cache_mutex);
        if (g_patch_geom_cache.size() >= 64) g_patch_geom_cache.clear();
        g_patch_geom_cache[cache_key] = geom_pool;
    }
}

void voxelize_patch_stl(
    const std::string& stl_filepath,
    const std::string& geometry_hash,
    const std::string& voxelization_method,
    std::vector<GeometryTile3D>& geom_pool,
    int nx, int ny, int nz,
    int64_t global_alloc_i0, int64_t global_alloc_j0, int64_t global_alloc_k0,
    double cellSize,
    double root_xmin, double root_ymin, double root_zmin,
    int n_tiles_x, int n_tiles_y, int n_tiles_z,
    const std::atomic<bool>* terminate_flag
) {
    std::vector<Triangle> tris = read_stl(stl_filepath);
    voxelize_patch_geometry(
        tris, geometry_hash, voxelization_method, geom_pool,
        nx, ny, nz, global_alloc_i0, global_alloc_j0, global_alloc_k0,
        cellSize, root_xmin, root_ymin, root_zmin,
        n_tiles_x, n_tiles_y, n_tiles_z, terminate_flag
    );
}





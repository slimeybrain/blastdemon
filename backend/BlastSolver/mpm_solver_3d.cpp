#include "mpm_solver_3d.hpp"
#include "initial_contact_tie.hpp"
#include "ImmersedBoundary.hpp"
#include "materials/ConstitutiveSolids.hpp"
#include "materials/ConstitutiveGeomaterials.hpp"
#include "materials/ConstitutiveDispatcher.hpp"
#include <fstream>

namespace Blast {

static inline size_t query_available_host_ram_bytes_3d() {
    std::ifstream meminfo("/proc/meminfo");
    if (!meminfo.is_open()) return 0;
    std::string key;
    size_t val_kb = 0;
    std::string unit;
    while (meminfo >> key >> val_kb) {
        std::getline(meminfo, unit);
        if (key == "MemAvailable:") {
            return val_kb * 1024ULL;
        }
    }
    return 0;
}

static inline uint32_t floatToBits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(float));
    return u;
}

static inline float hashLattice3DUnit(int ix, int iy, int iz, uint32_t salt) {
    uint64_t h = (static_cast<uint64_t>(static_cast<uint32_t>(ix)) * 0x9E3779B97F4A7C15ULL) ^
                 (static_cast<uint64_t>(static_cast<uint32_t>(iy)) * 0xBF58476D1CE4E5B9ULL) ^
                 (static_cast<uint64_t>(static_cast<uint32_t>(iz)) * 0x94D049BB133111EBULL) ^
                 (static_cast<uint64_t>(salt) * 0xD6E8FEB86659FD93ULL);
    h ^= (h >> 30); h *= 0xBF58476D1CE4E5B9ULL;
    h ^= (h >> 27); h *= 0x94D049BB133111EBULL;
    h ^= (h >> 31);
    return (static_cast<float>(h >> 40) * (2.0f / 16777215.0f)) - 1.0f; // [-1, +1]
}

static inline float valueNoise3DQuintic(float px, float py, float pz, uint32_t salt) {
    int ix = static_cast<int>(std::floor(px));
    int iy = static_cast<int>(std::floor(py));
    int iz = static_cast<int>(std::floor(pz));
    float fx = px - static_cast<float>(ix);
    float fy = py - static_cast<float>(iy);
    float fz = pz - static_cast<float>(iz);
    float ux = fx * fx * fx * (fx * (fx * 6.0f - 15.0f) + 10.0f);
    float uy = fy * fy * fy * (fy * (fy * 6.0f - 15.0f) + 10.0f);
    float uz = fz * fz * fz * (fz * (fz * 6.0f - 15.0f) + 10.0f);

    float c000 = hashLattice3DUnit(ix,     iy,     iz,     salt);
    float c100 = hashLattice3DUnit(ix + 1, iy,     iz,     salt);
    float c010 = hashLattice3DUnit(ix,     iy + 1, iz,     salt);
    float c110 = hashLattice3DUnit(ix + 1, iy + 1, iz,     salt);
    float c001 = hashLattice3DUnit(ix,     iy,     iz + 1, salt);
    float c101 = hashLattice3DUnit(ix + 1, iy,     iz + 1, salt);
    float c011 = hashLattice3DUnit(ix,     iy + 1, iz + 1, salt);
    float c111 = hashLattice3DUnit(ix + 1, iy + 1, iz + 1, salt);

    float c00 = c000 + ux * (c100 - c000);
    float c10 = c010 + ux * (c110 - c010);
    float c01 = c001 + ux * (c101 - c001);
    float c11 = c011 + ux * (c111 - c011);
    float c0  = c00  + uy * (c10  - c00);
    float c1  = c01  + uy * (c11  - c01);
    return c0 + uz * (c1 - c0);
}

static inline float computeWeibullFactor(float x, float y, float z, float V0, float weibull_modulus, float weibull_scale, float weibull_ref_volume = 0.0f) {
    if (weibull_modulus <= 0.001f) return 1.0f;
    // Spatially correlated, rotationally isotropic 3D microstructural random field:
    // Correlation length l_corr = 6 * cbrt(V0) (= 3 * dx at PPC=8) prevents P2G nodal averaging from
    // washing out microstructural scatter while dual non-axial orthonormal rotations eliminate grid alignment.
    const float l_corr = std::max(1.0e-6f, 6.0f * std::cbrt(std::max(1.0e-18f, V0)));
    const float sx = x / l_corr, sy = y / l_corr, sz = z / l_corr;

    // Octave 1 in orthonormal frame Q1 (cyclic ~37 deg rotation around (1,1,1))
    const float q1x =  0.80473785f * sx - 0.31061722f * sy + 0.50587936f * sz;
    const float q1y =  0.50587936f * sx + 0.80473785f * sy - 0.31061722f * sz;
    const float q1z = -0.31061722f * sx + 0.50587936f * sy + 0.80473785f * sz;

    // Octave 2 in independent orthonormal frame Q2 at 2.03x spatial frequency
    const float q2x = 2.03f * ( 0.36f * sx + 0.48f * sy - 0.80f * sz);
    const float q2y = 2.03f * (-0.80f * sx + 0.60f * sy);
    const float q2z = 2.03f * ( 0.48f * sx + 0.64f * sy + 0.60f * sz);

    const float n1 = valueNoise3DQuintic(q1x, q1y, q1z, 0x1A2B3C4Du);
    const float n2 = valueNoise3DQuintic(q2x, q2y, q2z, 0x5E6F7A8Bu);
    const float z_norm = (0.80f * n1 + 0.45f * n2) / 0.280f;
    const float u = std::clamp(0.5f * std::erfc(-z_norm * 0.70710678f), 0.001f, 0.999f);

    float m_w = weibull_modulus;
    float eta_w = (weibull_scale > 0.001f) ? weibull_scale : 1.0f;
    float gamma_mean = std::tgamma(1.0f + 1.0f / m_w);

    // weibull_ref_volume <= 0.0: scale-free mean-preserving microstructural scatter (size_scale = 1.0, E[w] = eta_w).
    // weibull_ref_volume >  0.0: Griffith weakest-link brittle volume scaling (V_ref / V0)^(1 / m_w).
    float size_scale = 1.0f;
    if (weibull_ref_volume > 1.0e-18f && V0 > 1.0e-18f) {
        size_scale = std::pow(weibull_ref_volume / V0, 1.0f / m_w);
    }

    float w = (std::pow(-std::log(1.0f - u), 1.0f / m_w) / gamma_mean) * eta_w * size_scale;
    return std::clamp(w, 0.10f, 3.0f);
}

// Cell-centered grid ghost node resolution for Method of Images (Symmetry / Reflecting / FreeSlip / Sticky)
inline bool resolve_ghost_node_3d(
    int& i, float& sign_v,
    int nx, Blast::MPMBoundaryCondition3D bc_min, Blast::MPMBoundaryCondition3D bc_max)
{
    sign_v = 1.0f;
    if (i < 0) {
        if (bc_min == Blast::MPMBoundaryCondition3D::FreeSlip ||
            bc_min == Blast::MPMBoundaryCondition3D::Reflecting ||
            bc_min == Blast::MPMBoundaryCondition3D::Sticky) {
            i = -1 - i;
            sign_v = -1.0f;
            return (i >= 0 && i < nx);
        }
        return false;
    } else if (i >= nx) {
        if (bc_max == Blast::MPMBoundaryCondition3D::FreeSlip ||
            bc_max == Blast::MPMBoundaryCondition3D::Reflecting ||
            bc_max == Blast::MPMBoundaryCondition3D::Sticky) {
            i = 2 * nx - 1 - i;
            sign_v = -1.0f;
            return (i >= 0 && i < nx);
        }
        return false;
    }
    return true;
}

MPMSolver3D::MPMSolver3D() {
}

void MPMSolver3D::syncMaterialFieldAllocation(size_t num_nodes) {
    if (m_contact_method == MPMContactMethod::MultiVelocityBardenhagen && num_nodes > 0) {
        m_mat_fields.resize(m_num_materials);
        for (int m = 0; m < m_num_materials; ++m) {
            m_mat_fields[m].m.assign(num_nodes, 0.0f);
            for (int c = 0; c < 3; ++c) {
                m_mat_fields[m].p[c].assign(num_nodes, 0.0f);
                m_mat_fields[m].f_int[c].assign(num_nodes, 0.0f);
                m_mat_fields[m].v[c].assign(num_nodes, 0.0f);
                m_mat_fields[m].dv[c].assign(num_nodes, 0.0f);
            }
        }
    } else {
        m_mat_fields.clear();
    }
}

void MPMSolver3D::initializeGrid(int nx, int ny, int nz, float dx, float dy, float dz, float xmin, float ymin, float zmin) {
    m_nx = nx;
    m_ny = ny;
    m_nz = nz;
    m_ntx = (m_nx + MPMGridView3D::TILE_DIM - 1) >> MPMGridView3D::TILE_SHIFT;
    m_nty = (m_ny + MPMGridView3D::TILE_DIM - 1) >> MPMGridView3D::TILE_SHIFT;
    m_ntz = (m_nz + MPMGridView3D::TILE_DIM - 1) >> MPMGridView3D::TILE_SHIFT;
    m_dx = dx;
    m_dy = dy;
    m_dz = dz;
    m_xmin = xmin;
    m_ymin = ymin;
    m_zmin = zmin;

    if (m_sparse_grid_mode) {
        const size_t total_logical_tiles = static_cast<size_t>(m_ntx) * m_nty * m_ntz;
        m_tile_table.assign(total_logical_tiles, -1);
        m_active_tiles.clear();
        m_tile_capacity = std::min(total_logical_tiles, std::max<size_t>(64, total_logical_tiles / 16));
        m_grid.assign(m_tile_capacity * MPMGridView3D::TILE_NODES, MPMGridNode3D{});
    } else {
        m_tile_table.clear();
        m_active_tiles.clear();
        m_tile_capacity = 0;
        m_grid.assign(static_cast<size_t>(m_nx) * m_ny * m_nz, MPMGridNode3D{});
    }
    m_particles.clear();
    m_aux_states.clear();
    m_terminated = false;

    syncMaterialFieldAllocation(m_grid.size());
}

void MPMSolver3D::setSparseGridMode(bool enable) {
    if (m_sparse_grid_mode == enable && !m_grid.empty()) return;
    m_sparse_grid_mode = enable;
    m_ntx = (m_nx + MPMGridView3D::TILE_DIM - 1) >> MPMGridView3D::TILE_SHIFT;
    m_nty = (m_ny + MPMGridView3D::TILE_DIM - 1) >> MPMGridView3D::TILE_SHIFT;
    m_ntz = (m_nz + MPMGridView3D::TILE_DIM - 1) >> MPMGridView3D::TILE_SHIFT;
    if (m_nx > 0 && m_ny > 0 && m_nz > 0) {
        if (m_sparse_grid_mode) {
            const size_t total_logical_tiles = static_cast<size_t>(m_ntx) * m_nty * m_ntz;
            m_tile_table.assign(total_logical_tiles, -1);
            m_active_tiles.clear();
            m_tile_capacity = std::min(total_logical_tiles, std::max<size_t>(64, total_logical_tiles / 16));
            m_grid.clear();
            m_grid.shrink_to_fit();
            m_grid.assign(m_tile_capacity * MPMGridView3D::TILE_NODES, MPMGridNode3D{});
        } else {
            m_tile_table.clear();
            m_tile_table.shrink_to_fit();
            m_active_tiles.clear();
            m_tile_capacity = 0;
            m_grid.assign(static_cast<size_t>(m_nx) * m_ny * m_nz, MPMGridNode3D{});
        }
        syncMaterialFieldAllocation(m_grid.size());
    }
}

void MPMSolver3D::setContactMethod(MPMContactMethod method) {
    m_contact_method = method;
    syncMaterialFieldAllocation(m_grid.size());
}

void MPMSolver3D::setObjectMaterialMapping(const std::vector<int>& obj_to_mat, int num_materials) {
    m_object_to_mat = obj_to_mat;
    m_num_materials = std::max(1, num_materials);

    for (auto& p : m_particles) {
        if (p.object_id >= 0 && p.object_id < static_cast<int>(m_object_to_mat.size())) {
            p.material_id = m_object_to_mat[p.object_id];
        } else if (p.object_id > 0 && (p.object_id - 1) < static_cast<int>(m_object_to_mat.size())) {
            p.material_id = m_object_to_mat[p.object_id - 1];
        } else {
            p.material_id = 0;
        }
    }

    m_mat_to_obj.assign(m_num_materials, 0);
    for (int m = 0; m < m_num_materials; ++m) {
        m_mat_to_obj[m] = std::max(1, m + 1);
    }
    for (size_t oi = 1; oi < m_object_to_mat.size(); ++oi) {
        int m = m_object_to_mat[oi];
        if (m >= 0 && m < m_num_materials) {
            m_mat_to_obj[m] = static_cast<int>(oi);
        }
    }

    syncMaterialFieldAllocation(m_grid.size());

    m_tie_mask.assign(static_cast<size_t>(std::max(1, m_num_materials)), 0u);
    m_num_tied_pairs = 0;
    if (m_initial_contact_tie && m_contact_method == MPMContactMethod::MultiVelocityBardenhagen) {
        m_tie_mask = compute_initial_contact_tie_mask(m_particles, m_num_materials, m_num_tied_pairs);
    }
}

void MPMSolver3D::ensureAuxParticleStates() {
    bool needs_aux = false;
    for (const auto& mat : m_material_tables) {
        if (isHyperelasticModel(mat.material_model) ||
            mat.material_model == MPMMaterialModel::Hill48Orthotropic) {
            needs_aux = true;
            break;
        }
    }
    if (!needs_aux) return;

    for (auto& p : m_particles) {
        const auto& mat = getMaterialTable(p.object_id);
        if ((isHyperelasticModel(mat.material_model) ||
             mat.material_model == MPMMaterialModel::Hill48Orthotropic) &&
            p.aux_state_idx < 0) {
            MPMParticleAux3D aux{};
            float ax = mat.anisotropy_dir[0], ay = mat.anisotropy_dir[1], az = mat.anisotropy_dir[2];
            float an = std::sqrt(ax * ax + ay * ay + az * az);
            if (an > 1.0e-6f) {
                aux.hill_a1[0] = ax / an;
                aux.hill_a1[1] = ay / an;
                aux.hill_a1[2] = az / an;
                if (std::abs(aux.hill_a1[0]) < 0.9f) {
                    aux.hill_a2[0] = 0.0f;
                    aux.hill_a2[1] = -aux.hill_a1[2];
                    aux.hill_a2[2] = aux.hill_a1[1];
                } else {
                    aux.hill_a2[0] = aux.hill_a1[2];
                    aux.hill_a2[1] = 0.0f;
                    aux.hill_a2[2] = -aux.hill_a1[0];
                }
                float bn = std::sqrt(aux.hill_a2[0] * aux.hill_a2[0] +
                                     aux.hill_a2[1] * aux.hill_a2[1] +
                                     aux.hill_a2[2] * aux.hill_a2[2]);
                if (bn > 1.0e-6f) {
                    aux.hill_a2[0] /= bn;
                    aux.hill_a2[1] /= bn;
                    aux.hill_a2[2] /= bn;
                }
            }
            p.aux_state_idx = static_cast<int>(m_aux_states.size());
            m_aux_states.push_back(aux);
        }
    }
}

void MPMSolver3D::setDomainGeometry(float dx, float dy, float dz, float xmin, float ymin, float zmin, int nx, int ny, int nz) {
    m_dx = dx;
    m_dy = dy;
    m_dz = dz;
    m_xmin = xmin;
    m_ymin = ymin;
    m_zmin = zmin;
    m_nx = nx;
    m_ny = ny;
    m_nz = nz;
    m_ntx = (m_nx + MPMGridView3D::TILE_DIM - 1) >> MPMGridView3D::TILE_SHIFT;
    m_nty = (m_ny + MPMGridView3D::TILE_DIM - 1) >> MPMGridView3D::TILE_SHIFT;
    m_ntz = (m_nz + MPMGridView3D::TILE_DIM - 1) >> MPMGridView3D::TILE_SHIFT;
    m_particles.clear();
    m_aux_states.clear();
}

void MPMSolver3D::setBoundaryConditions(MPMBoundaryCondition3D x_min, MPMBoundaryCondition3D x_max,
                                        MPMBoundaryCondition3D y_min, MPMBoundaryCondition3D y_max,
                                        MPMBoundaryCondition3D z_min, MPMBoundaryCondition3D z_max) {
    m_bc_x_min = x_min; m_bc_x_max = x_max;
    m_bc_y_min = y_min; m_bc_y_max = y_max;
    m_bc_z_min = z_min; m_bc_z_max = z_max;
}

float MPMSolver3D::evalLinear_S(float x_p, float x_i, float h) const {
    float q = std::abs(x_p - x_i) / h;
    return (q < 1.0f) ? (1.0f - q) : 0.0f;
}

float MPMSolver3D::evalLinear_dS(float x_p, float x_i, float h) const {
    float diff = x_p - x_i;
    float r = std::abs(diff);
    if (r >= h || r == 0.0f) return 0.0f;
    return (diff > 0.0f) ? (-1.0f / h) : (1.0f / h);
}

float MPMSolver3D::evalGIMP_S(float x_p, float x_i, float h, float l_p) const {
    float r = std::abs(x_p - x_i);
    if (r >= h + l_p) return 0.0f;
    if (r < l_p) {
        return 1.0f - (r * r + l_p * l_p) / (2.0f * h * l_p);
    } else if (r <= h - l_p) {
        return 1.0f - (r / h);
    } else {
        float term = h + l_p - r;
        return (term * term) / (4.0f * h * l_p);
    }
}

float MPMSolver3D::evalGIMP_dS(float x_p, float x_i, float h, float l_p) const {
    float diff = x_p - x_i;
    float r = std::abs(diff);
    if (r >= h + l_p) return 0.0f;
    float sign = (diff > 0.0f) ? 1.0f : ((diff < 0.0f) ? -1.0f : 0.0f);
    if (r < l_p) {
        return -sign * r / (h * l_p);
    } else if (r <= h - l_p) {
        return -sign / h;
    } else {
        float term = h + l_p - r;
        return -sign * term / (2.0f * h * l_p);
    }
}

float MPMSolver3D::evalBSpline_S(float x_p, float x_i, float h) const {
    float q = std::abs(x_p - x_i) / h;
    if (q < 0.5f) {
        return 0.75f - q * q;
    } else if (q < 1.5f) {
        return 0.5f * (1.5f - q) * (1.5f - q);
    }
    return 0.0f;
}

float MPMSolver3D::evalBSpline_dS(float x_p, float x_i, float h) const {
    float diff = x_p - x_i;
    float q = std::abs(diff) / h;
    float sign = (diff > 0.0f) ? 1.0f : ((diff < 0.0f) ? -1.0f : 0.0f);
    if (q < 0.5f) {
        return -2.0f * diff / (h * h);
    } else if (q < 1.5f) {
        return -sign * (1.5f - q) / h;
    }
    return 0.0f;
}

float MPMSolver3D::evalCubicBSpline_S(float x_p, float x_i, float h) const {
    float q = std::abs(x_p - x_i) / h;
    if (q < 1.0f) {
        return (2.0f / 3.0f) - q * q + 0.5f * q * q * q;
    } else if (q < 2.0f) {
        float term = 2.0f - q;
        return (1.0f / 6.0f) * term * term * term;
    }
    return 0.0f;
}

float MPMSolver3D::evalCubicBSpline_dS(float x_p, float x_i, float h) const {
    float diff = x_p - x_i;
    float q = std::abs(diff) / h;
    float sign = (diff > 0.0f) ? 1.0f : ((diff < 0.0f) ? -1.0f : 0.0f);
    if (q < 1.0f) {
        return (-2.0f * q + 1.5f * q * q) * sign / h;
    } else if (q < 2.0f) {
        float term = 2.0f - q;
        return -3.0f * term * term * sign / (6.0f * h);
    }
    return 0.0f;
}

float MPMSolver3D::evalWendland_C2(float r, float R_supp) const {
    if (r >= R_supp) return 0.0f;
    float q = r / R_supp;
    float term = 1.0f - q;
    return (term * term * term * term) * (1.0f + 4.0f * q);
}

namespace {

struct UnitPt3D { float x, y, z; };

// Generate a boundaryless, translation-invariant 3D blue-noise tile on the periodic 3-torus [0, Mx) x [0, My) x [0, Mz).
// Because zero walls exist on a torus, cropping to any geometry produces zero surface crust and zero sub-surface depletion.
std::vector<UnitPt3D> generatePeriodicBlueNoiseTile3D(int Mx, int My, int Mz, int obj_id) {
    Mx = std::clamp(Mx, 6, 36);
    My = std::clamp(My, 6, 36);
    Mz = std::clamp(Mz, 6, 36);
    const float Lx = static_cast<float>(Mx);
    const float Ly = static_cast<float>(My);
    const float Lz = static_cast<float>(Mz);
    const float inv_Lx = 1.0f / Lx;
    const float inv_Ly = 1.0f / Ly;
    const float inv_Lz = 1.0f / Lz;
    const size_t N = static_cast<size_t>(Mx) * My * Mz;

    std::vector<UnitPt3D> pts(N);
    size_t idx = 0;
    for (int kz = 0; kz < Mz; ++kz) {
        for (int ky = 0; ky < My; ++ky) {
            for (int kx = 0; kx < Mx; ++kx, ++idx) {
                float ux = (hashJitterUnit(obj_id, kx, ky, kz, 301u) + 0.5f) * Lx;
                float uy = (hashJitterUnit(obj_id, kx, ky, kz, 302u) + 0.5f) * Ly;
                float uz = (hashJitterUnit(obj_id, kx, ky, kz, 303u) + 0.5f) * Lz;
                if (ux >= Lx) ux -= Lx;
                if (uy >= Ly) uy -= Ly;
                if (uz >= Lz) uz -= Lz;
                pts[idx] = {ux, uy, uz};
            }
        }
    }

    const float r_cut = 1.55f;
    const float r_cut2 = r_cut * r_cut;
    const float inv_r_cut = 1.0f / r_cut;
    const float max_step = 0.35f;
    constexpr int num_iters = 15;

    const int gx = std::max(3, static_cast<int>(std::floor(Lx / r_cut)));
    const int gy = std::max(3, static_cast<int>(std::floor(Ly / r_cut)));
    const int gz = std::max(3, static_cast<int>(std::floor(Lz / r_cut)));
    const float inv_hx = static_cast<float>(gx) / Lx;
    const float inv_hy = static_cast<float>(gy) / Ly;
    const float inv_hz = static_cast<float>(gz) / Lz;
    const size_t n_cells = static_cast<size_t>(gx) * gy * gz;

    std::vector<int> cell_id(N, 0);
    std::vector<int> cell_counts(n_cells, 0);
    std::vector<int> cell_offsets(n_cells + 1, 0);
    std::vector<int> cursor(n_cells, 0);
    std::vector<int> sorted_ids(N, 0);
    std::vector<UnitPt3D> disp(N);

    for (int iter = 0; iter < num_iters; ++iter) {
        const float alpha_relax = 0.24f * (1.0f - 0.65f * (static_cast<float>(iter) / static_cast<float>(num_iters)));
        std::fill(cell_counts.begin(), cell_counts.end(), 0);
        for (size_t k = 0; k < N; ++k) {
            int cx = std::clamp(static_cast<int>(pts[k].x * inv_hx), 0, gx - 1);
            int cy = std::clamp(static_cast<int>(pts[k].y * inv_hy), 0, gy - 1);
            int cz = std::clamp(static_cast<int>(pts[k].z * inv_hz), 0, gz - 1);
            int cid = cx + cy * gx + cz * gx * gy;
            cell_id[k] = cid;
            cell_counts[cid]++;
        }
        cell_offsets[0] = 0;
        for (size_t c = 0; c < n_cells; ++c) {
            cell_offsets[c + 1] = cell_offsets[c] + cell_counts[c];
            cursor[c] = cell_offsets[c];
        }
        for (size_t k = 0; k < N; ++k) {
            sorted_ids[cursor[cell_id[k]]++] = static_cast<int>(k);
        }

        #pragma omp parallel for schedule(static)
        for (int ki = 0; ki < static_cast<int>(N); ++ki) {
            const size_t k = static_cast<size_t>(ki);
            const float xi = pts[k].x;
            const float yi = pts[k].y;
            const float zi = pts[k].z;
            const int cid = cell_id[k];
            const int cx = cid % gx;
            const int cy = (cid / gx) % gy;
            const int cz = cid / (gx * gy);

            float sx = 0.0f, sy = 0.0f, sz = 0.0f;
            for (int dz_c = -1; dz_c <= 1; ++dz_c) {
                const int ncz = (cz + dz_c + gz) % gz;
                for (int dy_c = -1; dy_c <= 1; ++dy_c) {
                    const int ncy = (cy + dy_c + gy) % gy;
                    for (int dx_c = -1; dx_c <= 1; ++dx_c) {
                        const int ncx = (cx + dx_c + gx) % gx;
                        const int ncid = ncx + ncy * gx + ncz * gx * gy;
                        const int beg = cell_offsets[ncid];
                        const int end = cell_offsets[ncid + 1];
                        for (int s = beg; s < end; ++s) {
                            const size_t m = static_cast<size_t>(sorted_ids[s]);
                            if (m == k) continue;
                            float rx = xi - pts[m].x;
                            float ry = yi - pts[m].y;
                            float rz = zi - pts[m].z;
                            rx -= Lx * std::nearbyintf(rx * inv_Lx);
                            ry -= Ly * std::nearbyintf(ry * inv_Ly);
                            rz -= Lz * std::nearbyintf(rz * inv_Lz);
                            float r2 = rx * rx + ry * ry + rz * rz;
                            if (r2 < r_cut2) {
                                if (r2 < 1.0e-18f) {
                                    float ux = hashJitterUnit(obj_id, ki, iter, 0, 201u);
                                    float uy = hashJitterUnit(obj_id, ki, iter, 0, 202u);
                                    float uz = hashJitterUnit(obj_id, ki, iter, 0, 203u);
                                    float un = std::sqrt(ux * ux + uy * uy + uz * uz) + 1.0e-9f;
                                    sx += ux / un;
                                    sy += uy / un;
                                    sz += uz / un;
                                } else {
                                    float r = std::sqrt(r2);
                                    float q = 1.0f - r * inv_r_cut;
                                    float w = (q * q) / r;
                                    sx += w * rx;
                                    sy += w * ry;
                                    sz += w * rz;
                                }
                            }
                        }
                    }
                }
            }

            float dpx = alpha_relax * sx;
            float dpy = alpha_relax * sy;
            float dpz = alpha_relax * sz;
            float dmag = std::sqrt(dpx * dpx + dpy * dpy + dpz * dpz);
            if (dmag > max_step) {
                float sc = max_step / dmag;
                dpx *= sc;
                dpy *= sc;
                dpz *= sc;
            }
            disp[k] = {dpx, dpy, dpz};
        }

        #pragma omp parallel for schedule(static)
        for (int ki = 0; ki < static_cast<int>(N); ++ki) {
            pts[ki].x = std::fmod(pts[ki].x + disp[ki].x + Lx, Lx);
            pts[ki].y = std::fmod(pts[ki].y + disp[ki].y + Ly, Ly);
            pts[ki].z = std::fmod(pts[ki].z + disp[ki].z + Lz, Lz);
        }
    }
    return pts;
}

} // anonymous namespace

void MPMSolver3D::addBoxObject(int obj_id, float pos_x, float pos_y, float pos_z,
                               float size_x, float size_y, float size_z,
                               float vel_x, float vel_y, float vel_z,
                               float angular_vel_x, float angular_vel_y, float angular_vel_z,
                               float density, float E, float nu,
                               float yield_stress, float hardening, float failure_strain,
                               float tensile_failure_stress, int ppc,
                               MPMParticleDistribution particle_dist,
                               MPMBoundaryFilling boundary_fill,
                               float rot_x, float rot_y, float rot_z,
                               float clip_z_min, float clip_z_max) {
    int particles_per_dim = static_cast<int>(std::round(std::cbrt(static_cast<float>(ppc))));
    if (particles_per_dim < 1) particles_per_dim = 1;

    float p_dx = m_dx / static_cast<float>(particles_per_dim);
    float p_dy = m_dy / static_cast<float>(particles_per_dim);
    float p_dz = m_dz / static_cast<float>(particles_per_dim);

    float min_x = pos_x - 0.5f * size_x;
    float max_x = pos_x + 0.5f * size_x;
    float min_y = pos_y - 0.5f * size_y;
    float max_y = pos_y + 0.5f * size_y;
    float min_z = pos_z - 0.5f * size_z;
    float max_z = pos_z + 0.5f * size_z;

    float dom_min_x = m_xmin; float dom_max_x = m_xmin + static_cast<float>(m_nx) * m_dx;
    float dom_min_y = m_ymin; float dom_max_y = m_ymin + static_cast<float>(m_ny) * m_dy;
    float dom_min_z = m_zmin; float dom_max_z = m_zmin + static_cast<float>(m_nz) * m_dz;

    if (rot_x == 0.0f && rot_y == 0.0f && rot_z == 0.0f) {
        min_x = std::max(min_x, dom_min_x); max_x = std::min(max_x, dom_max_x);
        min_y = std::max(min_y, dom_min_y); max_y = std::min(max_y, dom_max_y);
        min_z = std::max(min_z, dom_min_z); max_z = std::min(max_z, dom_max_z);
    }

    int nx_p = std::max(1, static_cast<int>(std::round((max_x - min_x) / p_dx)));
    int ny_p = std::max(1, static_cast<int>(std::round((max_y - min_y) / p_dy)));
    int nz_p = std::max(1, static_cast<int>(std::round((max_z - min_z) / p_dz)));
    float step_x = (max_x - min_x) / static_cast<float>(nx_p);
    float step_y = (max_y - min_y) / static_cast<float>(ny_p);
    float step_z = (max_z - min_z) / static_cast<float>(nz_p);

    float p_vol = step_x * step_y * step_z;
    float p_mass = p_vol * density;

    if (obj_id >= static_cast<int>(m_material_tables.size())) {
        m_material_tables.resize(obj_id + 1);
    }
    auto& mat = m_material_tables[obj_id];
    mat.density = density;
    mat.youngs_modulus = E;
    mat.poissons_ratio = nu;
    mat.yield_stress = yield_stress;
    mat.hardening_modulus = hardening;
    mat.failure_strain = failure_strain;
    mat.tensile_failure_stress = tensile_failure_stress;
    if (failure_strain > 0.0f) {
        mat.enable_strain_erosion = true;
        mat.erosion_strain = failure_strain;
    }

    const float half_sx = 0.5f * size_x;
    const float half_sy = 0.5f * size_y;
    const float half_sz = 0.5f * size_z;

    auto is_ninety_multiple = [](float deg) -> bool {
        float rem = std::fmod(std::abs(deg), 90.0f);
        return (rem < 1.0e-3f || std::abs(rem - 90.0f) < 1.0e-3f);
    };
    const bool is_oblique_rot = !(is_ninety_multiple(rot_x) && is_ninety_multiple(rot_y) && is_ninety_multiple(rot_z));

    if (particle_dist == MPMParticleDistribution::BlueNoise) {
        const int Mx = std::clamp(nx_p, 6, 36);
        const int My = std::clamp(ny_p, 6, 36);
        const int Mz = std::clamp(nz_p, 6, 36);
        const auto tile = generatePeriodicBlueNoiseTile3D(Mx, My, Mz, obj_id);
        const int ntx = (nx_p + Mx - 1) / Mx;
        const int nty = (ny_p + My - 1) / My;
        const int ntz = (nz_p + Mz - 1) / Mz;

        const size_t start_idx_bn = m_particles.size();
        size_t n_pre_clip = 0;
        for (int tz = 0; tz < ntz; ++tz) {
            for (int ty = 0; ty < nty; ++ty) {
                for (int tx = 0; tx < ntx; ++tx) {
                    for (const auto& u : tile) {
                        const float gu_x = static_cast<float>(tx * Mx) + u.x;
                        const float gu_y = static_cast<float>(ty * My) + u.y;
                        const float gu_z = static_cast<float>(tz * Mz) + u.z;
                        if (gu_x >= static_cast<float>(nx_p) ||
                            gu_y >= static_cast<float>(ny_p) ||
                            gu_z >= static_cast<float>(nz_p)) {
                            continue;
                        }
                        ++n_pre_clip;
                        const float lx = min_x + gu_x * step_x;
                        const float ly = min_y + gu_y * step_y;
                        const float lz = min_z + gu_z * step_z;

                        Point3D r_rot = rotate_point_euler(lx - pos_x, ly - pos_y, lz - pos_z, rot_x, rot_y, rot_z);
                        const float final_x = pos_x + r_rot.x;
                        const float final_y = pos_y + r_rot.y;
                        const float final_z = pos_z + r_rot.z;
                        if (final_x < dom_min_x || final_x > dom_max_x ||
                            final_y < dom_min_y || final_y > dom_max_y ||
                            final_z < dom_min_z || final_z > dom_max_z ||
                            final_z < clip_z_min || final_z > clip_z_max) {
                            continue;
                        }

                        MPMParticle3D p{};
                        p.x[0] = final_x; p.x[1] = final_y; p.x[2] = final_z;
                        p.v[0] = vel_x + (angular_vel_y * r_rot.z - angular_vel_z * r_rot.y);
                        p.v[1] = vel_y + (angular_vel_z * r_rot.x - angular_vel_x * r_rot.z);
                        p.v[2] = vel_z + (angular_vel_x * r_rot.y - angular_vel_y * r_rot.x);
                        p.B[0][0] = 0.0f;           p.B[0][1] = -angular_vel_z; p.B[0][2] =  angular_vel_y;
                        p.B[1][0] =  angular_vel_z; p.B[1][1] = 0.0f;           p.B[1][2] = -angular_vel_x;
                        p.B[2][0] = -angular_vel_y; p.B[2][1] =  angular_vel_x; p.B[2][2] = 0.0f;
                        p.lp[0] = 0.5f * step_x;
                        p.lp[1] = 0.5f * step_y;
                        p.lp[2] = 0.5f * step_z;
                        p.m = p_mass;
                        p.V0 = p_vol;
                        p.V = p_vol;
                        p.contact_radius = 0.5f * std::cbrt(std::max(1.0e-18f, p_vol));
                        p.damage = 0.0f;
                        p.has_failed = false;
                        p.sigma.zero();
                        p.ep_bar = 0.0f;
                        p.object_id = obj_id;
                        p.transfer_scheme = mat.transfer_scheme;
                        if (mat.enable_heterogeneity && mat.weibull_modulus > 0.001f) {
                            p.weibull_factor = computeWeibullFactor(final_x, final_y, final_z, p.V0, mat.weibull_modulus, mat.weibull_scale, mat.weibull_ref_volume);
                        } else {
                            p.weibull_factor = 1.0f;
                        }
                        m_particles.push_back(p);
                    }
                }
            }
        }
        if (n_pre_clip > 0 && m_particles.size() > start_idx_bn) {
            const float exact_vol_per_p = ((max_x - min_x) * (max_y - min_y) * (max_z - min_z)) / static_cast<float>(n_pre_clip);
            const float exact_m_per_p = exact_vol_per_p * density;
            const float exact_cr = 0.5f * std::cbrt(std::max(1.0e-18f, exact_vol_per_p));
            for (size_t i = start_idx_bn; i < m_particles.size(); ++i) {
                m_particles[i].V0 = exact_vol_per_p;
                m_particles[i].V  = exact_vol_per_p;
                m_particles[i].m  = exact_m_per_p;
                m_particles[i].contact_radius = exact_cr;
            }
        }
        seedMottGradyFragments(obj_id);
        return;
    }

    // When a Box is obliquely rotated and Partial boundary filling is selected, seed interior particles
    // on the exact world Cartesian 2x2x2 sub-grid (f_vol = 1.0, zero interior Moire beat stripes) and
    // resolve the two oblique boundary overhangs along each scanline using analytical ray-box intersection
    // split into a 2-particle equal-volume boundary pair (f_vol in [0.5, 1.0), zero low-mass cut-cell slivers).
    if (is_oblique_rot && boundary_fill == MPMBoundaryFilling::Partial) {
        float w_min_x = 1.0e30f, w_max_x = -1.0e30f;
        float w_min_y = 1.0e30f, w_max_y = -1.0e30f;
        float w_min_z = 1.0e30f, w_max_z = -1.0e30f;
        for (int cx = -1; cx <= 1; cx += 2) {
            for (int cy = -1; cy <= 1; cy += 2) {
                for (int cz = -1; cz <= 1; cz += 2) {
                    Point3D c_rot = rotate_point_euler(cx * half_sx, cy * half_sy, cz * half_sz, rot_x, rot_y, rot_z);
                    w_min_x = std::min(w_min_x, pos_x + c_rot.x); w_max_x = std::max(w_max_x, pos_x + c_rot.x);
                    w_min_y = std::min(w_min_y, pos_y + c_rot.y); w_max_y = std::max(w_max_y, pos_y + c_rot.y);
                    w_min_z = std::min(w_min_z, pos_z + c_rot.z); w_max_z = std::max(w_max_z, pos_z + c_rot.z);
                }
            }
        }
        w_min_x = std::max(dom_min_x, m_xmin + std::floor((w_min_x - m_xmin) / p_dx) * p_dx);
        w_max_x = std::min(dom_max_x, m_xmin + std::ceil((w_max_x - m_xmin) / p_dx) * p_dx);
        w_min_y = std::max(dom_min_y, m_ymin + std::floor((w_min_y - m_ymin) / p_dy) * p_dy);
        w_max_y = std::min(dom_max_y, m_ymin + std::ceil((w_max_y - m_ymin) / p_dy) * p_dy);
        w_min_z = std::max(std::max(dom_min_z, clip_z_min), m_zmin + std::floor((w_min_z - m_zmin) / p_dz) * p_dz);
        w_max_z = std::min(std::min(dom_max_z, clip_z_max), m_zmin + std::ceil((w_max_z - m_zmin) / p_dz) * p_dz);

        // Select the scanline world axis most aligned with the largest-area oblique box face normal
        Point3D u_loc[3] = {
            rotate_point_euler(1.0f, 0.0f, 0.0f, rot_x, rot_y, rot_z),
            rotate_point_euler(0.0f, 1.0f, 0.0f, rot_x, rot_y, rot_z),
            rotate_point_euler(0.0f, 0.0f, 1.0f, rot_x, rot_y, rot_z)
        };
        float half_s[3] = {half_sx, half_sy, half_sz};
        int best_la = 0;
        float min_oblique_h = 1.0e30f;
        for (int la = 0; la < 3; ++la) {
            float max_comp = std::max({std::abs(u_loc[la].x), std::abs(u_loc[la].y), std::abs(u_loc[la].z)});
            if (max_comp < 0.9999f && half_s[la] < min_oblique_h) {
                min_oblique_h = half_s[la];
                best_la = la;
            }
        }
        float u_best[3] = {std::abs(u_loc[best_la].x), std::abs(u_loc[best_la].y), std::abs(u_loc[best_la].z)};
        int a_ax = 0;
        if (u_best[1] > u_best[a_ax]) a_ax = 1;
        if (u_best[2] > u_best[a_ax]) a_ax = 2;
        int b_ax = (a_ax + 1) % 3;
        int c_ax = (a_ax + 2) % 3;

        float w_min_arr[3] = {w_min_x, w_min_y, w_min_z};
        float w_max_arr[3] = {w_max_x, w_max_y, w_max_z};
        float m_min_arr[3] = {m_xmin, m_ymin, m_zmin};
        float p_d_arr[3]   = {p_dx, p_dy, p_dz};
        float pos_arr[3]   = {pos_x, pos_y, pos_z};

        // Ray direction in local box frame for a unit step along world axis a_ax
        float dir_w[3] = {0.0f, 0.0f, 0.0f};
        dir_w[a_ax] = 1.0f;
        Point3D d_loc_pt = inv_rotate_point_euler(dir_w[0], dir_w[1], dir_w[2], rot_x, rot_y, rot_z);
        float d_loc[3] = {d_loc_pt.x, d_loc_pt.y, d_loc_pt.z};

        const float nominal_vol = p_dx * p_dy * p_dz;
        auto emit_oblique_particle = [&](float final_x, float final_y, float final_z, float f_vol) {
            if (final_x < dom_min_x || final_x > dom_max_x ||
                final_y < dom_min_y || final_y > dom_max_y ||
                final_z < dom_min_z || final_z > dom_max_z ||
                final_z < clip_z_min || final_z > clip_z_max) {
                return;
            }
            MPMParticle3D p{};
            p.x[0] = final_x; p.x[1] = final_y; p.x[2] = final_z;

            float rx_w = final_x - pos_x;
            float ry_w = final_y - pos_y;
            float rz_w = final_z - pos_z;
            p.v[0] = vel_x + (angular_vel_y * rz_w - angular_vel_z * ry_w);
            p.v[1] = vel_y + (angular_vel_z * rx_w - angular_vel_x * rz_w);
            p.v[2] = vel_z + (angular_vel_x * ry_w - angular_vel_y * rx_w);

            p.B[0][0] = 0.0f;             p.B[0][1] = -angular_vel_z; p.B[0][2] =  angular_vel_y;
            p.B[1][0] =  angular_vel_z;   p.B[1][1] = 0.0f;           p.B[1][2] = -angular_vel_x;
            p.B[2][0] = -angular_vel_y;   p.B[2][1] =  angular_vel_x; p.B[2][2] = 0.0f;

            float eff_vol = f_vol * nominal_vol;
            float lp_scale = std::cbrt(f_vol);
            p.lp[0] = 0.5f * p_dx * lp_scale;
            p.lp[1] = 0.5f * p_dy * lp_scale;
            p.lp[2] = 0.5f * p_dz * lp_scale;

            p.m = eff_vol * density;
            p.V0 = eff_vol;
            p.V = eff_vol;
            p.contact_radius = 0.5f * std::cbrt(std::max(1.0e-18f, eff_vol));

            p.damage = 0.0f;
            p.has_failed = false;
            p.sigma.zero();
            p.ep_bar = 0.0f;
            p.object_id = obj_id;
            p.transfer_scheme = mat.transfer_scheme;
            if (mat.enable_heterogeneity && mat.weibull_modulus > 0.001f) {
                p.weibull_factor = computeWeibullFactor(final_x, final_y, final_z, p.V0, mat.weibull_modulus, mat.weibull_scale, mat.weibull_ref_volume);
            } else {
                p.weibull_factor = 1.0f;
            }
            m_particles.push_back(p);
        };

        const bool use_jitter_ob = (particle_dist == MPMParticleDistribution::Jittered);

        int idx_c = 0;
        for (float coord_c = w_min_arr[c_ax] + 0.5f * p_d_arr[c_ax]; coord_c < w_max_arr[c_ax]; coord_c += p_d_arr[c_ax], ++idx_c) {
            int idx_b = 0;
            for (float coord_b = w_min_arr[b_ax] + 0.5f * p_d_arr[b_ax]; coord_b < w_max_arr[b_ax]; coord_b += p_d_arr[b_ax], ++idx_b) {
                float orig_w[3] = {0.0f, 0.0f, 0.0f};
                orig_w[b_ax] = coord_b;
                orig_w[c_ax] = coord_c;
                Point3D p0_pt = inv_rotate_point_euler(orig_w[0] - pos_arr[0], orig_w[1] - pos_arr[1], orig_w[2] - pos_arr[2], rot_x, rot_y, rot_z);
                float p0_loc[3] = {p0_pt.x, p0_pt.y, p0_pt.z};

                float t_enter = w_min_arr[a_ax];
                float t_exit  = w_max_arr[a_ax];
                bool hit = true;
                for (int la = 0; la < 3; ++la) {
                    if (std::abs(d_loc[la]) < 1.0e-8f) {
                        if (std::abs(p0_loc[la]) > half_s[la]) { hit = false; break; }
                    } else {
                        float t1 = (-half_s[la] - p0_loc[la]) / d_loc[la];
                        float t2 = ( half_s[la] - p0_loc[la]) / d_loc[la];
                        if (t1 > t2) std::swap(t1, t2);
                        t_enter = std::max(t_enter, t1);
                        t_exit  = std::min(t_exit, t2);
                    }
                }
                if (!hit || t_exit <= t_enter + 1.0e-6f) continue;

                float p_da = p_d_arr[a_ax];
                float m_mina = m_min_arr[a_ax];
                int i_start = static_cast<int>(std::ceil((t_enter - m_mina) / p_da));
                int i_end   = static_cast<int>(std::floor((t_exit - m_mina) / p_da));

                auto emit_at_a = [&](float coord_a, float f_vol, int idx_a_jit, bool allow_jit) {
                    float pt[3];
                    pt[a_ax] = coord_a;
                    pt[b_ax] = coord_b;
                    pt[c_ax] = coord_c;
                    if (allow_jit && use_jitter_ob) {
                        float jpt[3] = {
                            pt[0] + hashJitterUnit(obj_id, idx_a_jit, idx_b, idx_c, 1u) * p_dx,
                            pt[1] + hashJitterUnit(obj_id, idx_a_jit, idx_b, idx_c, 2u) * p_dy,
                            pt[2] + hashJitterUnit(obj_id, idx_a_jit, idx_b, idx_c, 3u) * p_dz
                        };
                        Point3D loc = inv_rotate_point_euler(jpt[0] - pos_x, jpt[1] - pos_y, jpt[2] - pos_z, rot_x, rot_y, rot_z);
                        if (std::abs(loc.x) <= half_sx && std::abs(loc.y) <= half_sy && std::abs(loc.z) <= half_sz) {
                            pt[0] = jpt[0]; pt[1] = jpt[1]; pt[2] = jpt[2];
                        }
                    }
                    emit_oblique_particle(pt[0], pt[1], pt[2], f_vol);
                };

                if (i_end - i_start >= 2) {
                    int i_first_int = i_start + 1;
                    int i_last_int  = i_end - 1;
                    float t_first_int = m_mina + static_cast<float>(i_first_int) * p_da;
                    float t_last_int  = m_mina + static_cast<float>(i_last_int) * p_da;

                    float w_left = (t_first_int - t_enter) / p_da;
                    float f_left = 0.5f * w_left;
                    emit_at_a(t_enter + 0.25f * (t_first_int - t_enter), f_left, i_start, false);
                    emit_at_a(t_enter + 0.75f * (t_first_int - t_enter), f_left, i_start + 1, false);

                    for (int i = i_first_int; i < i_last_int; ++i) {
                        emit_at_a(m_mina + (static_cast<float>(i) + 0.5f) * p_da, 1.0f, i, true);
                    }

                    float w_right = (t_exit - t_last_int) / p_da;
                    float f_right = 0.5f * w_right;
                    emit_at_a(t_last_int + 0.25f * (t_exit - t_last_int), f_right, i_last_int, false);
                    emit_at_a(t_last_int + 0.75f * (t_exit - t_last_int), f_right, i_end, false);
                } else {
                    float w_chord = (t_exit - t_enter) / p_da;
                    if (w_chord >= 1.0f) {
                        float f_half = 0.5f * w_chord;
                        emit_at_a(t_enter + 0.25f * (t_exit - t_enter), f_half, i_start, false);
                        emit_at_a(t_enter + 0.75f * (t_exit - t_enter), f_half, i_end, false);
                    } else if (w_chord >= 0.20f) {
                        emit_at_a(0.5f * (t_enter + t_exit), w_chord, i_start, false);
                    }
                }
            }
        }
        seedMottGradyFragments(obj_id);
        return;
    }

    const bool use_hex_stagger = (particle_dist == MPMParticleDistribution::Hexagonal) &&
                                 (boundary_fill == MPMBoundaryFilling::Partial) &&
                                 (ny_p >= 2);
    const bool use_jitter = (particle_dist == MPMParticleDistribution::Jittered);

    for (int iz = 0; iz < nz_p; ++iz) {
        float z_base = min_z + (static_cast<float>(iz) + 0.5f) * step_z;
        for (int ix = 0; ix < nx_p; ++ix) {
            float x_base = min_x + (static_cast<float>(ix) + 0.5f) * step_x;
            const bool odd_col = use_hex_stagger && (((iz + ix) & 1) == 1);
            const int ny_col = odd_col ? (ny_p + 1) : ny_p;
            for (int iy = 0; iy < ny_col; ++iy) {
                float x = x_base;
                float y = min_y + (static_cast<float>(iy) + 0.5f) * step_y;
                float z = z_base;
                float vol_scale = 1.0f;
                if (odd_col) {
                    if (iy == 0) {
                        y = min_y + 0.25f * step_y;
                        vol_scale = 0.5f;
                    } else if (iy == ny_p) {
                        y = max_y - 0.25f * step_y;
                        vol_scale = 0.5f;
                    } else {
                        y = min_y + static_cast<float>(iy) * step_y;
                        vol_scale = 1.0f;
                    }
                } else if (use_jitter) {
                    x = std::clamp(x + hashJitterUnit(obj_id, ix, iy, iz, 1u) * step_x,
                                   min_x + 1.0e-5f * step_x, max_x - 1.0e-5f * step_x);
                    y = std::clamp(y + hashJitterUnit(obj_id, ix, iy, iz, 2u) * step_y,
                                   min_y + 1.0e-5f * step_y, max_y - 1.0e-5f * step_y);
                    z = std::clamp(z + hashJitterUnit(obj_id, ix, iy, iz, 3u) * step_z,
                                   min_z + 1.0e-5f * step_z, max_z - 1.0e-5f * step_z);
                }
                MPMParticle3D p{};

                float rx = x - pos_x;
                float ry = y - pos_y;
                float rz = z - pos_z;

                Point3D r_rot = rotate_point_euler(rx, ry, rz, rot_x, rot_y, rot_z);
                float final_x = pos_x + r_rot.x;
                float final_y = pos_y + r_rot.y;
                float final_z = pos_z + r_rot.z;
                if (final_x < dom_min_x || final_x > dom_max_x ||
                    final_y < dom_min_y || final_y > dom_max_y ||
                    final_z < dom_min_z || final_z > dom_max_z ||
                    final_z < clip_z_min || final_z > clip_z_max) {
                    continue;
                }
                p.x[0] = final_x; p.x[1] = final_y; p.x[2] = final_z;

                p.v[0] = vel_x + (angular_vel_y * r_rot.z - angular_vel_z * r_rot.y);
                p.v[1] = vel_y + (angular_vel_z * r_rot.x - angular_vel_x * r_rot.z);
                p.v[2] = vel_z + (angular_vel_x * r_rot.y - angular_vel_y * r_rot.x);

                p.B[0][0] = 0.0f;             p.B[0][1] = -angular_vel_z; p.B[0][2] =  angular_vel_y;
                p.B[1][0] =  angular_vel_z;   p.B[1][1] = 0.0f;           p.B[1][2] = -angular_vel_x;
                p.B[2][0] = -angular_vel_y;   p.B[2][1] =  angular_vel_x; p.B[2][2] = 0.0f;

                p.lp[0] = 0.5f * step_x;
                p.lp[1] = 0.5f * step_y * vol_scale;
                p.lp[2] = 0.5f * step_z;

                float eff_vol = p_vol * vol_scale;
                p.m = p_mass * vol_scale;
                p.V0 = eff_vol;
                p.V = eff_vol;
                p.contact_radius = 0.5f * std::cbrt(std::max(1.0e-18f, eff_vol));

                p.damage = 0.0f;
                p.has_failed = false;

                p.sigma.zero();

                p.ep_bar = 0.0f;
                p.object_id = obj_id;
                p.transfer_scheme = mat.transfer_scheme;
                if (mat.enable_heterogeneity && mat.weibull_modulus > 0.001f) {
                    p.weibull_factor = computeWeibullFactor(final_x, final_y, final_z, p.V0, mat.weibull_modulus, mat.weibull_scale, mat.weibull_ref_volume);
                } else {
                    p.weibull_factor = 1.0f;
                }

                m_particles.push_back(p);
            }
        }
    }
    seedMottGradyFragments(obj_id);
}

void MPMSolver3D::addSphereObject(int obj_id, float pos_x, float pos_y, float pos_z, float radius, float inner_radius,
                                  float vel_x, float vel_y, float vel_z,
                                  float angular_vel_x, float angular_vel_y, float angular_vel_z,
                                  float density, float E, float nu,
                                  float yield_stress, float hardening, float failure_strain,
                                  float tensile_failure_stress, int ppc,
                                  MPMParticleDistribution particle_dist,
                                  MPMBoundaryFilling boundary_fill,
                                  float rot_x, float rot_y, float rot_z,
                                  float clip_z_min, float clip_z_max) {
    int particles_per_dim = static_cast<int>(std::round(std::cbrt(static_cast<float>(ppc))));
    if (particles_per_dim < 1) particles_per_dim = 1;

    float p_spacing = m_dx / static_cast<float>(particles_per_dim);
    float p_dx = p_spacing;
    float p_dy = m_dy / static_cast<float>(particles_per_dim);
    float p_dz = m_dz / static_cast<float>(particles_per_dim);

    float min_x = pos_x - radius; float max_x = pos_x + radius;
    float min_y = pos_y - radius; float max_y = pos_y + radius;
    float min_z = pos_z - radius; float max_z = pos_z + radius;

    float dom_min_x = m_xmin; float dom_max_x = m_xmin + static_cast<float>(m_nx) * m_dx;
    float dom_min_y = m_ymin; float dom_max_y = m_ymin + static_cast<float>(m_ny) * m_dy;
    float dom_min_z = m_zmin; float dom_max_z = m_zmin + static_cast<float>(m_nz) * m_dz;

    if (rot_x == 0.0f && rot_y == 0.0f && rot_z == 0.0f) {
        min_x = std::max(min_x, dom_min_x); max_x = std::min(max_x, dom_max_x);
        min_y = std::max(min_y, dom_min_y); max_y = std::min(max_y, dom_max_y);
        min_z = std::max(min_z, dom_min_z); max_z = std::min(max_z, dom_max_z);
        min_z = std::max(min_z, clip_z_min); max_z = std::min(max_z, clip_z_max);
    }

    float r2 = radius * radius;
    float r_in2 = (inner_radius > 0.0f) ? (inner_radius * inner_radius) : 0.0f;
    float nominal_vol = p_dx * p_dy * p_dz;

    if (obj_id >= static_cast<int>(m_material_tables.size())) {
        m_material_tables.resize(obj_id + 1);
    }
    auto& mat = m_material_tables[obj_id];
    mat.density = density;
    mat.youngs_modulus = E;
    mat.poissons_ratio = nu;
    mat.yield_stress = yield_stress;
    mat.hardening_modulus = hardening;
    mat.failure_strain = failure_strain;
    mat.tensile_failure_stress = tensile_failure_stress;
    if (failure_strain > 0.0f) {
        mat.enable_strain_erosion = true;
        mat.erosion_strain = failure_strain;
    }

    if (particle_dist == MPMParticleDistribution::BlueNoise) {
        const int nx_b = std::max(6, static_cast<int>(std::ceil((2.0f * radius) / p_dx)));
        const int ny_b = std::max(6, static_cast<int>(std::ceil((2.0f * radius) / p_dy)));
        const int nz_b = std::max(6, static_cast<int>(std::ceil((2.0f * radius) / p_dz)));
        const int Mx = std::clamp(nx_b, 6, 36);
        const int My = std::clamp(ny_b, 6, 36);
        const int Mz = std::clamp(nz_b, 6, 36);
        const auto tile = generatePeriodicBlueNoiseTile3D(Mx, My, Mz, obj_id);
        const int ntx = (nx_b + Mx - 1) / Mx;
        const int nty = (ny_b + My - 1) / My;
        const int ntz = (nz_b + Mz - 1) / Mz;
        const size_t start_idx_bn = m_particles.size();
        size_t n_pre_clip = 0;
        for (int tz = 0; tz < ntz; ++tz) {
            for (int ty = 0; ty < nty; ++ty) {
                for (int tx = 0; tx < ntx; ++tx) {
                    for (const auto& u : tile) {
                        const float rx = -radius + (static_cast<float>(tx * Mx) + u.x) * p_dx;
                        const float ry = -radius + (static_cast<float>(ty * My) + u.y) * p_dy;
                        const float rz = -radius + (static_cast<float>(tz * Mz) + u.z) * p_dz;
                        const float dist_sq = rx * rx + ry * ry + rz * rz;
                        if (dist_sq > r2 || dist_sq < r_in2) continue;
                        ++n_pre_clip;

                        Point3D r_rot = rotate_point_euler(rx, ry, rz, rot_x, rot_y, rot_z);
                        const float final_px = pos_x + r_rot.x;
                        const float final_py = pos_y + r_rot.y;
                        const float final_pz = pos_z + r_rot.z;
                        if (final_px < dom_min_x || final_px > dom_max_x ||
                            final_py < dom_min_y || final_py > dom_max_y ||
                            final_pz < dom_min_z || final_pz > dom_max_z ||
                            final_pz < clip_z_min || final_pz > clip_z_max) {
                            continue;
                        }

                        MPMParticle3D p{};
                        p.x[0] = final_px; p.x[1] = final_py; p.x[2] = final_pz;
                        p.v[0] = vel_x + (angular_vel_y * r_rot.z - angular_vel_z * r_rot.y);
                        p.v[1] = vel_y + (angular_vel_z * r_rot.x - angular_vel_x * r_rot.z);
                        p.v[2] = vel_z + (angular_vel_x * r_rot.y - angular_vel_y * r_rot.x);
                        p.B[0][0] = 0.0f;           p.B[0][1] = -angular_vel_z; p.B[0][2] =  angular_vel_y;
                        p.B[1][0] =  angular_vel_z; p.B[1][1] = 0.0f;           p.B[1][2] = -angular_vel_x;
                        p.B[2][0] = -angular_vel_y; p.B[2][1] =  angular_vel_x; p.B[2][2] = 0.0f;
                        p.lp[0] = 0.5f * p_dx;
                        p.lp[1] = 0.5f * p_dy;
                        p.lp[2] = 0.5f * p_dz;
                        p.m = nominal_vol * density;
                        p.V0 = nominal_vol;
                        p.V = nominal_vol;
                        p.contact_radius = 0.5f * std::cbrt(std::max(1.0e-18f, nominal_vol));
                        p.damage = 0.0f;
                        p.has_failed = false;
                        p.sigma.zero();
                        p.ep_bar = 0.0f;
                        p.object_id = obj_id;
                        p.transfer_scheme = mat.transfer_scheme;
                        if (mat.enable_heterogeneity && mat.weibull_modulus > 0.001f) {
                            p.weibull_factor = computeWeibullFactor(final_px, final_py, final_pz, p.V0, mat.weibull_modulus, mat.weibull_scale, mat.weibull_ref_volume);
                        } else {
                            p.weibull_factor = 1.0f;
                        }
                        m_particles.push_back(p);
                    }
                }
            }
        }
        if (n_pre_clip > 0 && m_particles.size() > start_idx_bn) {
            const float r_in_c = std::max(0.0f, inner_radius);
            const float exact_vol = (4.0f / 3.0f) * static_cast<float>(M_PI) * (radius * radius * radius - r_in_c * r_in_c * r_in_c);
            const float exact_vol_per_p = exact_vol / static_cast<float>(n_pre_clip);
            const float exact_m_per_p = exact_vol_per_p * density;
            const float exact_cr = 0.5f * std::cbrt(std::max(1.0e-18f, exact_vol_per_p));
            for (size_t i = start_idx_bn; i < m_particles.size(); ++i) {
                m_particles[i].V0 = exact_vol_per_p;
                m_particles[i].V  = exact_vol_per_p;
                m_particles[i].m  = exact_m_per_p;
                m_particles[i].contact_radius = exact_cr;
            }
        }
        seedMottGradyFragments(obj_id);
        return;
    }

    const bool use_jitter = (particle_dist == MPMParticleDistribution::Jittered);

    int layer_k = 0;
    for (float z = min_z + 0.5f * p_dz; z < max_z; z += p_dz, ++layer_k) {
        bool is_layer_b = (particle_dist == MPMParticleDistribution::Hexagonal && (layer_k % 2 == 1));
        float y_layer_offset = is_layer_b ? (0.5f * p_dy) : 0.0f;
        int row_j = 0;
        for (float y = min_y + 0.5f * p_dy + y_layer_offset; y < max_y; y += p_dy, ++row_j) {
            float x_offset = 0.0f;
            if (particle_dist == MPMParticleDistribution::Hexagonal) {
                x_offset = ((row_j + (is_layer_b ? 1 : 0)) % 2 == 1) ? (0.5f * p_dx) : 0.0f;
            }
            int col_i = 0;
            for (float x = min_x + 0.5f * p_dx + x_offset; x < max_x; x += p_dx, ++col_i) {
                float final_x = x;
                float final_y = y;
                float final_z = z;
                float f_vol = 1.0f;
                bool partial_boundary = false;

                if (boundary_fill == MPMBoundaryFilling::Partial) {
                    int sub_count = 0;
                    float sum_sx = 0.0f, sum_sy = 0.0f, sum_sz = 0.0f;
                    for (int si = -1; si <= 1; ++si) {
                        float sx = x + (static_cast<float>(si) / 3.0f) * p_dx;
                        for (int sj = -1; sj <= 1; ++sj) {
                            float sy = y + (static_cast<float>(sj) / 3.0f) * p_dy;
                            for (int sk = -1; sk <= 1; ++sk) {
                                float sz = z + (static_cast<float>(sk) / 3.0f) * p_dz;
                                float dsx = sx - pos_x;
                                float dsy = sy - pos_y;
                                float dsz = sz - pos_z;
                                float dist_sq = dsx * dsx + dsy * dsy + dsz * dsz;
                                if (dist_sq <= r2 && dist_sq >= r_in2) {
                                    sub_count++;
                                    sum_sx += sx;
                                    sum_sy += sy;
                                    sum_sz += sz;
                                }
                            }
                        }
                    }
                    if (sub_count == 0) continue;
                    f_vol = static_cast<float>(sub_count) / 27.0f;
                    if (f_vol < 0.10f) continue;
                    if (sub_count < 27) {
                        final_x = sum_sx / static_cast<float>(sub_count);
                        final_y = sum_sy / static_cast<float>(sub_count);
                        final_z = sum_sz / static_cast<float>(sub_count);
                        partial_boundary = true;
                    }
                } else {
                    float rx = x - pos_x;
                    float ry = y - pos_y;
                    float rz = z - pos_z;
                    float dist_sq = rx * rx + ry * ry + rz * rz;
                    if (dist_sq > r2 || dist_sq < r_in2) continue;
                }

                if (use_jitter && !partial_boundary) {
                    float jx = final_x + hashJitterUnit(obj_id, col_i, row_j, layer_k, 1u) * p_dx;
                    float jy = final_y + hashJitterUnit(obj_id, col_i, row_j, layer_k, 2u) * p_dy;
                    float jz = final_z + hashJitterUnit(obj_id, col_i, row_j, layer_k, 3u) * p_dz;
                    float dxj = jx - pos_x;
                    float dyj = jy - pos_y;
                    float dzj = jz - pos_z;
                    float d2 = dxj * dxj + dyj * dyj + dzj * dzj;
                    if (d2 <= r2 && d2 >= r_in2) {
                        final_x = jx;
                        final_y = jy;
                        final_z = jz;
                    }
                }

                float p_vol = f_vol * nominal_vol;
                float p_mass = p_vol * density;

                MPMParticle3D p{};

                float rx = final_x - pos_x;
                float ry = final_y - pos_y;
                float rz = final_z - pos_z;

                Point3D r_rot = rotate_point_euler(rx, ry, rz, rot_x, rot_y, rot_z);
                float final_px = pos_x + r_rot.x;
                float final_py = pos_y + r_rot.y;
                float final_pz = pos_z + r_rot.z;
                if (final_px < dom_min_x || final_px > dom_max_x ||
                    final_py < dom_min_y || final_py > dom_max_y ||
                    final_pz < dom_min_z || final_pz > dom_max_z ||
                    final_pz < clip_z_min || final_pz > clip_z_max) {
                    continue;
                }
                p.x[0] = final_px;
                p.x[1] = final_py;
                p.x[2] = final_pz;

                p.v[0] = vel_x + (angular_vel_y * r_rot.z - angular_vel_z * r_rot.y);
                p.v[1] = vel_y + (angular_vel_z * r_rot.x - angular_vel_x * r_rot.z);
                p.v[2] = vel_z + (angular_vel_x * r_rot.y - angular_vel_y * r_rot.x);

                p.B[0][0] = 0.0f;             p.B[0][1] = -angular_vel_z; p.B[0][2] =  angular_vel_y;
                p.B[1][0] =  angular_vel_z;   p.B[1][1] = 0.0f;           p.B[1][2] = -angular_vel_x;
                p.B[2][0] = -angular_vel_y;   p.B[2][1] =  angular_vel_x; p.B[2][2] = 0.0f;

                p.lp[0] = 0.5f * p_dx;
                p.lp[1] = 0.5f * p_dy;
                p.lp[2] = 0.5f * p_dz;

                p.m = p_mass;
                p.V0 = p_vol;
                p.V = p_vol;
                p.contact_radius = 0.5f * std::cbrt(p_vol > 1.0e-20f ? p_vol : nominal_vol);

                p.damage = 0.0f;
                p.has_failed = false;

                p.sigma.zero();

                p.ep_bar = 0.0f;
                p.object_id = obj_id;
                p.transfer_scheme = mat.transfer_scheme;
                if (mat.enable_heterogeneity && mat.weibull_modulus > 0.001f) {
                    p.weibull_factor = computeWeibullFactor(final_x, final_y, final_z, p.V0, mat.weibull_modulus, mat.weibull_scale, mat.weibull_ref_volume);
                } else {
                    p.weibull_factor = 1.0f;
                }

                m_particles.push_back(p);
            }
        }
    }
    seedMottGradyFragments(obj_id);
}

void MPMSolver3D::addCylinderObject(int obj_id, float pos_x, float pos_y, float pos_z,
                                      float radius, float inner_radius, float height,
                                      float vel_x, float vel_y, float vel_z,
                                      float angular_vel_x, float angular_vel_y, float angular_vel_z,
                                      float density, float E, float nu,
                                      float yield_stress, float hardening, float failure_strain,
                                      float tensile_failure_stress, int ppc,
                                      MPMParticleDistribution particle_dist,
                                      MPMBoundaryFilling boundary_fill,
                                      float rot_x, float rot_y, float rot_z,
                                      float clip_z_min, float clip_z_max) {
    int particles_per_dim = static_cast<int>(std::round(std::cbrt(static_cast<float>(ppc))));
    if (particles_per_dim < 1) particles_per_dim = 1;

    float p_spacing = m_dx / static_cast<float>(particles_per_dim);
    float p_dx = p_spacing;
    float p_dy = m_dy / static_cast<float>(particles_per_dim);
    float p_dz = m_dz / static_cast<float>(particles_per_dim);

    float min_x = pos_x - radius; float max_x = pos_x + radius;
    float min_y = pos_y - radius; float max_y = pos_y + radius;
    float half_h = 0.5f * height;
    float min_z = pos_z - half_h; float max_z = pos_z + half_h;

    float dom_min_x = m_xmin; float dom_max_x = m_xmin + static_cast<float>(m_nx) * m_dx;
    float dom_min_y = m_ymin; float dom_max_y = m_ymin + static_cast<float>(m_ny) * m_dy;
    float dom_min_z = m_zmin; float dom_max_z = m_zmin + static_cast<float>(m_nz) * m_dz;

    if (rot_x == 0.0f && rot_y == 0.0f && rot_z == 0.0f) {
        min_x = std::max(min_x, dom_min_x); max_x = std::min(max_x, dom_max_x);
        min_y = std::max(min_y, dom_min_y); max_y = std::min(max_y, dom_max_y);
        min_z = std::max(min_z, dom_min_z); max_z = std::min(max_z, dom_max_z);
        min_z = std::max(min_z, clip_z_min); max_z = std::min(max_z, clip_z_max);
    }

    float r_outer2 = radius * radius;
    float r_inner2 = inner_radius * inner_radius;
    float nominal_vol = p_dx * p_dy * p_dz;

    if (obj_id >= static_cast<int>(m_material_tables.size())) {
        m_material_tables.resize(obj_id + 1);
    }
    auto& mat = m_material_tables[obj_id];
    mat.density = density;
    mat.youngs_modulus = E;
    mat.poissons_ratio = nu;
    mat.yield_stress = yield_stress;
    mat.hardening_modulus = hardening;
    mat.failure_strain = failure_strain;
    mat.tensile_failure_stress = tensile_failure_stress;
    if (failure_strain > 0.0f) {
        mat.enable_strain_erosion = true;
        mat.erosion_strain = failure_strain;
    }

    if (particle_dist == MPMParticleDistribution::BlueNoise) {
        const int nx_b = std::max(6, static_cast<int>(std::ceil((2.0f * radius) / p_dx)));
        const int ny_b = std::max(6, static_cast<int>(std::ceil((2.0f * radius) / p_dy)));
        const int nz_b = std::max(6, static_cast<int>(std::ceil(height / p_dz)));
        const int Mx = std::clamp(nx_b, 6, 36);
        const int My = std::clamp(ny_b, 6, 36);
        const int Mz = std::clamp(nz_b, 6, 36);
        const auto tile = generatePeriodicBlueNoiseTile3D(Mx, My, Mz, obj_id);
        const int ntx = (nx_b + Mx - 1) / Mx;
        const int nty = (ny_b + My - 1) / My;
        const int ntz = (nz_b + Mz - 1) / Mz;
        const size_t start_idx_bn = m_particles.size();
        size_t n_pre_clip = 0;
        for (int tz = 0; tz < ntz; ++tz) {
            for (int ty = 0; ty < nty; ++ty) {
                for (int tx = 0; tx < ntx; ++tx) {
                    for (const auto& u : tile) {
                        const float rx = -radius + (static_cast<float>(tx * Mx) + u.x) * p_dx;
                        const float ry = -radius + (static_cast<float>(ty * My) + u.y) * p_dy;
                        const float rz = -half_h + (static_cast<float>(tz * Mz) + u.z) * p_dz;
                        const float r_xy2 = rx * rx + ry * ry;
                        if (r_xy2 > r_outer2 || r_xy2 < r_inner2 || std::abs(rz) > half_h) continue;
                        ++n_pre_clip;

                        Point3D r_rot = rotate_point_euler(rx, ry, rz, rot_x, rot_y, rot_z);
                        const float final_px = pos_x + r_rot.x;
                        const float final_py = pos_y + r_rot.y;
                        const float final_pz = pos_z + r_rot.z;
                        if (final_px < dom_min_x || final_px > dom_max_x ||
                            final_py < dom_min_y || final_py > dom_max_y ||
                            final_pz < dom_min_z || final_pz > dom_max_z ||
                            final_pz < clip_z_min || final_pz > clip_z_max) {
                            continue;
                        }

                        MPMParticle3D p{};
                        p.x[0] = final_px; p.x[1] = final_py; p.x[2] = final_pz;
                        p.v[0] = vel_x + (angular_vel_y * r_rot.z - angular_vel_z * r_rot.y);
                        p.v[1] = vel_y + (angular_vel_z * r_rot.x - angular_vel_x * r_rot.z);
                        p.v[2] = vel_z + (angular_vel_x * r_rot.y - angular_vel_y * r_rot.x);
                        p.B[0][0] = 0.0f;           p.B[0][1] = -angular_vel_z; p.B[0][2] =  angular_vel_y;
                        p.B[1][0] =  angular_vel_z; p.B[1][1] = 0.0f;           p.B[1][2] = -angular_vel_x;
                        p.B[2][0] = -angular_vel_y; p.B[2][1] =  angular_vel_x; p.B[2][2] = 0.0f;
                        p.lp[0] = 0.5f * p_dx;
                        p.lp[1] = 0.5f * p_dy;
                        p.lp[2] = 0.5f * p_dz;
                        p.m = nominal_vol * density;
                        p.V0 = nominal_vol;
                        p.V = nominal_vol;
                        p.contact_radius = 0.5f * std::cbrt(std::max(1.0e-18f, nominal_vol));
                        p.damage = 0.0f;
                        p.has_failed = false;
                        p.sigma.zero();
                        p.ep_bar = 0.0f;
                        p.object_id = obj_id;
                        p.transfer_scheme = mat.transfer_scheme;
                        if (mat.enable_heterogeneity && mat.weibull_modulus > 0.001f) {
                            p.weibull_factor = computeWeibullFactor(final_px, final_py, final_pz, p.V0, mat.weibull_modulus, mat.weibull_scale, mat.weibull_ref_volume);
                        } else {
                            p.weibull_factor = 1.0f;
                        }
                        m_particles.push_back(p);
                    }
                }
            }
        }
        if (n_pre_clip > 0 && m_particles.size() > start_idx_bn) {
            const float r_in_c = std::max(0.0f, inner_radius);
            const float exact_vol = static_cast<float>(M_PI) * (r_outer2 - r_in_c * r_in_c) * height;
            const float exact_vol_per_p = exact_vol / static_cast<float>(n_pre_clip);
            const float exact_m_per_p = exact_vol_per_p * density;
            const float exact_cr = 0.5f * std::cbrt(std::max(1.0e-18f, exact_vol_per_p));
            for (size_t i = start_idx_bn; i < m_particles.size(); ++i) {
                m_particles[i].V0 = exact_vol_per_p;
                m_particles[i].V  = exact_vol_per_p;
                m_particles[i].m  = exact_m_per_p;
                m_particles[i].contact_radius = exact_cr;
            }
        }
        seedMottGradyFragments(obj_id);
        return;
    }

    const bool use_jitter = (particle_dist == MPMParticleDistribution::Jittered);

    int layer_k = 0;
    for (float z = min_z + 0.5f * p_dz; z < max_z; z += p_dz, ++layer_k) {
        bool is_layer_b = (particle_dist == MPMParticleDistribution::Hexagonal && (layer_k % 2 == 1));
        float y_layer_offset = is_layer_b ? (0.5f * p_dy) : 0.0f;
        int row_j = 0;
        for (float y = min_y + 0.5f * p_dy + y_layer_offset; y < max_y; y += p_dy, ++row_j) {
            float x_offset = 0.0f;
            if (particle_dist == MPMParticleDistribution::Hexagonal) {
                x_offset = ((row_j + (is_layer_b ? 1 : 0)) % 2 == 1) ? (0.5f * p_dx) : 0.0f;
            }
            int col_i = 0;
            for (float x = min_x + 0.5f * p_dx + x_offset; x < max_x; x += p_dx, ++col_i) {
                float final_x = x;
                float final_y = y;
                float final_z = z;
                float f_vol = 1.0f;
                bool partial_boundary = false;

                if (boundary_fill == MPMBoundaryFilling::Partial) {
                    int sub_count = 0;
                    float sum_sx = 0.0f, sum_sy = 0.0f, sum_sz = 0.0f;
                    for (int si = -1; si <= 1; ++si) {
                        float sx = x + (static_cast<float>(si) / 3.0f) * p_dx;
                        for (int sj = -1; sj <= 1; ++sj) {
                            float sy = y + (static_cast<float>(sj) / 3.0f) * p_dy;
                            for (int sk = -1; sk <= 1; ++sk) {
                                float sz = z + (static_cast<float>(sk) / 3.0f) * p_dz;
                                float dsx = sx - pos_x;
                                float dsy = sy - pos_y;
                                float dsz = sz - pos_z;
                                float sr2 = dsx * dsx + dsy * dsy;
                                if (sr2 <= r_outer2 && sr2 >= r_inner2 && std::abs(dsz) <= half_h) {
                                    sub_count++;
                                    sum_sx += sx;
                                    sum_sy += sy;
                                    sum_sz += sz;
                                }
                            }
                        }
                    }
                    if (sub_count == 0) continue;
                    f_vol = static_cast<float>(sub_count) / 27.0f;
                    if (f_vol < 0.10f) continue;
                    if (sub_count < 27) {
                        final_x = sum_sx / static_cast<float>(sub_count);
                        final_y = sum_sy / static_cast<float>(sub_count);
                        final_z = sum_sz / static_cast<float>(sub_count);
                        partial_boundary = true;
                    }
                } else {
                    float rx = x - pos_x;
                    float ry = y - pos_y;
                    float rz = z - pos_z;
                    float r2 = rx * rx + ry * ry;
                    if (r2 > r_outer2 || r2 < r_inner2 || std::abs(rz) > half_h) continue;
                }

                if (use_jitter && !partial_boundary) {
                    float jx = final_x + hashJitterUnit(obj_id, col_i, row_j, layer_k, 1u) * p_dx;
                    float jy = final_y + hashJitterUnit(obj_id, col_i, row_j, layer_k, 2u) * p_dy;
                    float jz = final_z + hashJitterUnit(obj_id, col_i, row_j, layer_k, 3u) * p_dz;
                    float dxj = jx - pos_x;
                    float dyj = jy - pos_y;
                    float dzj = jz - pos_z;
                    float rj2 = dxj * dxj + dyj * dyj;
                    if (rj2 <= r_outer2 && rj2 >= r_inner2 && std::abs(dzj) <= half_h) {
                        final_x = jx;
                        final_y = jy;
                        final_z = jz;
                    }
                }

                float p_vol = f_vol * nominal_vol;
                float p_mass = p_vol * density;

                MPMParticle3D p{};

                float rx = final_x - pos_x;
                float ry = final_y - pos_y;
                float rz = final_z - pos_z;

                Point3D r_rot = rotate_point_euler(rx, ry, rz, rot_x, rot_y, rot_z);
                float final_px = pos_x + r_rot.x;
                float final_py = pos_y + r_rot.y;
                float final_pz = pos_z + r_rot.z;
                if (final_px < dom_min_x || final_px > dom_max_x ||
                    final_py < dom_min_y || final_py > dom_max_y ||
                    final_pz < dom_min_z || final_pz > dom_max_z ||
                    final_pz < clip_z_min || final_pz > clip_z_max) {
                    continue;
                }
                p.x[0] = final_px;
                p.x[1] = final_py;
                p.x[2] = final_pz;

                p.v[0] = vel_x + (angular_vel_y * r_rot.z - angular_vel_z * r_rot.y);
                p.v[1] = vel_y + (angular_vel_z * r_rot.x - angular_vel_x * r_rot.z);
                p.v[2] = vel_z + (angular_vel_x * r_rot.y - angular_vel_y * r_rot.x);

                p.B[0][0] = 0.0f;             p.B[0][1] = -angular_vel_z; p.B[0][2] =  angular_vel_y;
                p.B[1][0] =  angular_vel_z;   p.B[1][1] = 0.0f;           p.B[1][2] = -angular_vel_x;
                p.B[2][0] = -angular_vel_y;   p.B[2][1] =  angular_vel_x; p.B[2][2] = 0.0f;

                p.lp[0] = 0.5f * p_dx;
                p.lp[1] = 0.5f * p_dy;
                p.lp[2] = 0.5f * p_dz;

                p.m = p_mass;
                p.V0 = p_vol;
                p.V = p_vol;
                p.contact_radius = 0.5f * std::cbrt(p_vol > 1.0e-20f ? p_vol : nominal_vol);

                p.damage = 0.0f;
                p.has_failed = false;

                p.sigma.zero();

                p.ep_bar = 0.0f;
                p.object_id = obj_id;
                p.transfer_scheme = mat.transfer_scheme;
                if (mat.enable_heterogeneity && mat.weibull_modulus > 0.001f) {
                    p.weibull_factor = computeWeibullFactor(p.x[0], p.x[1], p.x[2], p.V0, mat.weibull_modulus, mat.weibull_scale, mat.weibull_ref_volume);
                } else {
                    p.weibull_factor = 1.0f;
                }

                m_particles.push_back(p);
            }
        }
    }
    seedMottGradyFragments(obj_id);
}

void MPMSolver3D::addSTLObject(int obj_id, const std::string& stl_filepath,
                              float pos_x, float pos_y, float pos_z,
                              float scale_x, float scale_y, float scale_z,
                              float vel_x, float vel_y, float vel_z,
                              float angular_vel_x, float angular_vel_y, float angular_vel_z,
                              float density, float E, float nu,
                              float yield_stress, float hardening, float failure_strain,
                              float tensile_failure_stress, int ppc,
                              MPMParticleDistribution particle_dist,
                              MPMBoundaryFilling boundary_fill,
                              const std::string& voxelization_method,
                              float rot_x, float rot_y, float rot_z,
                              const std::string& origin_mode) {
    (void)boundary_fill;
    if (stl_filepath.empty()) return;
    std::vector<Triangle> raw_triangles;
    try {
        raw_triangles = read_stl(stl_filepath);
    } catch (const std::exception& e) {
        std::cerr << "[ERROR] MPMSolver3D::addSTLObject failed to load STL: " << e.what() << std::endl;
        return;
    }
    if (raw_triangles.empty()) return;

    if (scale_x <= 0.0f) scale_x = 1.0f;
    if (scale_y <= 0.0f) scale_y = 1.0f;
    if (scale_z <= 0.0f) scale_z = 1.0f;

    std::vector<Triangle> triangles = transform_triangles(
        raw_triangles, scale_x, scale_y, scale_z,
        pos_x, pos_y, pos_z,
        rot_x, rot_y, rot_z,
        origin_mode
    );

    float min_x = 1.0e30f, max_x = -1.0e30f;
    float min_y = 1.0e30f, max_y = -1.0e30f;
    float min_z = 1.0e30f, max_z = -1.0e30f;

    for (auto& tri : triangles) {
        min_x = std::min({min_x, tri.v0.x, tri.v1.x, tri.v2.x});
        max_x = std::max({max_x, tri.v0.x, tri.v1.x, tri.v2.x});
        min_y = std::min({min_y, tri.v0.y, tri.v1.y, tri.v2.y});
        max_y = std::max({max_y, tri.v0.y, tri.v1.y, tri.v2.y});
        min_z = std::min({min_z, tri.v0.z, tri.v1.z, tri.v2.z});
        max_z = std::max({max_z, tri.v0.z, tri.v1.z, tri.v2.z});
    }

    float final_center_x = (origin_mode == "CAD Origin") ? pos_x : 0.5f * (min_x + max_x);
    float final_center_y = (origin_mode == "CAD Origin") ? pos_y : 0.5f * (min_y + max_y);
    float final_center_z = (origin_mode == "CAD Origin") ? pos_z : 0.5f * (min_z + max_z);

    // Preserve true leftmost STL coordinate for ray origin so entry/exit parity remains exact,
    // while clipping the particle sampling box strictly to the computational domain.
    const float stl_min_x = min_x;
    const float dom_min_x = m_xmin, dom_max_x = m_xmin + static_cast<float>(m_nx) * m_dx;
    const float dom_min_y = m_ymin, dom_max_y = m_ymin + static_cast<float>(m_ny) * m_dy;
    const float dom_min_z = m_zmin, dom_max_z = m_zmin + static_cast<float>(m_nz) * m_dz;
    min_x = std::max(min_x, dom_min_x); max_x = std::min(max_x, dom_max_x);
    min_y = std::max(min_y, dom_min_y); max_y = std::min(max_y, dom_max_y);
    min_z = std::max(min_z, dom_min_z); max_z = std::min(max_z, dom_max_z);
    if (min_x >= max_x || min_y >= max_y || min_z >= max_z) {
        std::cout << "[WARN] MPMSolver3D::addSTLObject object " << obj_id << " bounding box lies outside computational domain." << std::endl;
        return;
    }

    int particles_per_dim = static_cast<int>(std::round(std::cbrt(static_cast<float>(ppc))));
    if (particles_per_dim < 1) particles_per_dim = 1;

    float p_spacing = m_dx / static_cast<float>(particles_per_dim);
    float p_dx = p_spacing;
    float p_dy = m_dy / static_cast<float>(particles_per_dim);
    float p_dz = m_dz / static_cast<float>(particles_per_dim);

    // Guard against excessive particle counts (> 20M particles per object) to prevent system OOM
    const double est_nx = std::ceil((max_x - min_x) / std::max(p_dx, 1.0e-9f));
    const double est_ny = std::ceil((max_y - min_y) / std::max(p_dy, 1.0e-9f));
    const double est_nz = std::ceil((max_z - min_z) / std::max(p_dz, 1.0e-9f));
    if (est_nx * est_ny * est_nz > 5.0e7) {
        throw std::runtime_error("MPMSolver3D::addSTLObject: Estimated sampling grid exceeds 50M points. Check cell_size and STL scale.");
    }

    float p_vol = p_dx * p_dy * p_dz;
    float p_mass = p_vol * density;

    if (obj_id >= static_cast<int>(m_material_tables.size())) {
        m_material_tables.resize(obj_id + 1);
    }
    auto& mat = m_material_tables[obj_id];
    mat.density = density;
    mat.youngs_modulus = E;
    mat.poissons_ratio = nu;
    mat.yield_stress = yield_stress;
    mat.hardening_modulus = hardening;
    mat.failure_strain = failure_strain;
    mat.tensile_failure_stress = tensile_failure_stress;
    if (failure_strain > 0.0f) {
        mat.enable_strain_erosion = true;
        mat.erosion_strain = failure_strain;
    }

    std::cout << "[INFO] MPMSolver3D::addSTLObject loaded " << triangles.size() << " triangles. Sampling interior particles using method: "
              << voxelization_method << "..." << std::endl;
    size_t particle_count_before = m_particles.size();

    auto createParticle = [&](float x, float y, float z, float f_vol = 1.0f) -> MPMParticle3D {
        MPMParticle3D p{};
        p.x[0] = x; p.x[1] = y; p.x[2] = z;

        float rx = x - final_center_x;
        float ry = y - final_center_y;
        float rz = z - final_center_z;

        p.v[0] = vel_x + (angular_vel_y * rz - angular_vel_z * ry);
        p.v[1] = vel_y + (angular_vel_z * rx - angular_vel_x * rz);
        p.v[2] = vel_z + (angular_vel_x * ry - angular_vel_y * rx);

        p.B[0][0] = 0.0f;             p.B[0][1] = -angular_vel_z; p.B[0][2] =  angular_vel_y;
        p.B[1][0] =  angular_vel_z;   p.B[1][1] = 0.0f;           p.B[1][2] = -angular_vel_x;
        p.B[2][0] = -angular_vel_y;   p.B[2][1] =  angular_vel_x; p.B[2][2] = 0.0f;

        float eff_vol = f_vol * p_vol;
        float lp_scale = std::cbrt(std::max(0.10f, f_vol));
        p.lp[0] = 0.5f * p_dx * lp_scale;
        p.lp[1] = 0.5f * p_dy * lp_scale;
        p.lp[2] = 0.5f * p_dz * lp_scale;

        p.m = f_vol * p_mass;
        p.V0 = eff_vol;
        p.V = eff_vol;
        p.contact_radius = 0.5f * std::cbrt(std::max(1.0e-18f, eff_vol));

        p.damage = 0.0f;
        p.has_failed = false;

        p.sigma.zero();

        p.ep_bar = 0.0f;
        p.object_id = obj_id;
        const auto& mat_tbl = getMaterialTable(obj_id);
        p.transfer_scheme = mat_tbl.transfer_scheme;
        if (mat_tbl.enable_heterogeneity && mat_tbl.weibull_modulus > 0.001f) {
            p.weibull_factor = computeWeibullFactor(x, y, z, p.V0, mat_tbl.weibull_modulus, mat_tbl.weibull_scale, mat_tbl.weibull_ref_volume);
        } else {
            p.weibull_factor = 1.0f;
        }
        return p;
    };

    if (particle_dist == MPMParticleDistribution::BlueNoise) {
        const int nx_b = std::max(6, static_cast<int>(std::ceil((max_x - min_x) / p_dx)));
        const int ny_b = std::max(6, static_cast<int>(std::ceil((max_y - min_y) / p_dy)));
        const int nz_b = std::max(6, static_cast<int>(std::ceil((max_z - min_z) / p_dz)));
        const int Mx = std::clamp(nx_b, 6, 36);
        const int My = std::clamp(ny_b, 6, 36);
        const int Mz = std::clamp(nz_b, 6, 36);
        const auto tile = generatePeriodicBlueNoiseTile3D(Mx, My, Mz, obj_id);
        const int ntx = (nx_b + Mx - 1) / Mx;
        const int nty = (ny_b + My - 1) / My;
        const int ntz = (nz_b + Mz - 1) / Mz;

        if (voxelization_method == "winding_number") {
            std::vector<MPMParticle3D> new_particles;
            #pragma omp parallel
            {
                std::vector<MPMParticle3D> local_particles;
                #pragma omp for collapse(2) schedule(dynamic)
                for (int tz = 0; tz < ntz; ++tz) {
                    for (int ty = 0; ty < nty; ++ty) {
                        for (int tx = 0; tx < ntx; ++tx) {
                            for (const auto& u : tile) {
                                const float px = min_x + (static_cast<float>(tx * Mx) + u.x) * p_dx;
                                const float py = min_y + (static_cast<float>(ty * My) + u.y) * p_dy;
                                const float pz = min_z + (static_cast<float>(tz * Mz) + u.z) * p_dz;
                                if (px >= max_x || py >= max_y || pz >= max_z) continue;
                                Point3D P = { px, py, pz };
                                float sum_solid_angle = 0.0f;
                                for (const auto& tri : triangles) {
                                    sum_solid_angle += signed_solid_angle(P, tri.v0, tri.v1, tri.v2);
                                }
                                if (std::abs(sum_solid_angle / (4.0f * static_cast<float>(M_PI))) > 0.5f) {
                                    local_particles.push_back(createParticle(px, py, pz));
                                }
                            }
                        }
                    }
                }
                #pragma omp critical
                {
                    new_particles.insert(new_particles.end(), local_particles.begin(), local_particles.end());
                }
            }
            m_particles.insert(m_particles.end(), new_particles.begin(), new_particles.end());
        } else {
            int ny_bins = std::clamp(static_cast<int>(std::ceil((max_y - min_y) / p_dy)), 1, 2048);
            int nz_bins = std::clamp(static_cast<int>(std::ceil((max_z - min_z) / p_dz)), 1, 2048);
            const float bin_dy = (max_y - min_y) / static_cast<float>(ny_bins);
            const float bin_dz = (max_z - min_z) / static_cast<float>(nz_bins);
            std::vector<std::vector<int>> yz_bins(static_cast<size_t>(ny_bins) * nz_bins);

            for (int i = 0; i < static_cast<int>(triangles.size()); ++i) {
                const auto& tri = triangles[i];
                float t_min_y = std::min({tri.v0.y, tri.v1.y, tri.v2.y});
                float t_max_y = std::max({tri.v0.y, tri.v1.y, tri.v2.y});
                float t_min_z = std::min({tri.v0.z, tri.v1.z, tri.v2.z});
                float t_max_z = std::max({tri.v0.z, tri.v1.z, tri.v2.z});
                if (t_max_y < min_y || t_min_y > max_y || t_max_z < min_z || t_min_z > max_z) continue;
                int by0 = std::clamp(static_cast<int>(std::floor((t_min_y - min_y) / bin_dy)), 0, ny_bins - 1);
                int by1 = std::clamp(static_cast<int>(std::floor((t_max_y - min_y) / bin_dy)), 0, ny_bins - 1);
                int bz0 = std::clamp(static_cast<int>(std::floor((t_min_z - min_z) / bin_dz)), 0, nz_bins - 1);
                int bz1 = std::clamp(static_cast<int>(std::floor((t_max_z - min_z) / bin_dz)), 0, nz_bins - 1);
                for (int bz = bz0; bz <= bz1; ++bz) {
                    for (int by = by0; by <= by1; ++by) {
                        yz_bins[by + bz * ny_bins].push_back(i);
                    }
                }
            }

            std::vector<MPMParticle3D> new_particles;
            #pragma omp parallel
            {
                std::vector<MPMParticle3D> local_particles;
                std::vector<float> intersects;
                std::vector<int> candidate_indices;
                #pragma omp for collapse(2) schedule(dynamic)
                for (int tz = 0; tz < ntz; ++tz) {
                    for (int ty = 0; ty < nty; ++ty) {
                        for (const auto& u : tile) {
                            const float py = min_y + (static_cast<float>(ty * My) + u.y) * p_dy;
                            const float pz = min_z + (static_cast<float>(tz * Mz) + u.z) * p_dz;
                            if (py >= max_y || pz >= max_z) continue;

                            int by = std::clamp(static_cast<int>(std::floor((py - min_y) / bin_dy)), 0, ny_bins - 1);
                            int bz = std::clamp(static_cast<int>(std::floor((pz - min_z) / bin_dz)), 0, nz_bins - 1);
                            candidate_indices.clear();
                            for (int cbz = std::max(0, bz - 1); cbz <= std::min(nz_bins - 1, bz + 1); ++cbz) {
                                for (int cby = std::max(0, by - 1); cby <= std::min(ny_bins - 1, by + 1); ++cby) {
                                    const auto& bin_tris = yz_bins[cby + cbz * ny_bins];
                                    candidate_indices.insert(candidate_indices.end(), bin_tris.begin(), bin_tris.end());
                                }
                            }
                            if (candidate_indices.empty()) continue;
                            std::sort(candidate_indices.begin(), candidate_indices.end());
                            candidate_indices.erase(std::unique(candidate_indices.begin(), candidate_indices.end()), candidate_indices.end());

                            auto traceRay = [&](float y_pos, float z_pos, std::vector<float>& out_intersects) {
                                out_intersects.clear();
                                Point3D O = { stl_min_x - 1.0f * p_dx, y_pos, z_pos };
                                Point3D D = { 1.0f, 0.0f, 0.0f };
                                for (int idx : candidate_indices) {
                                    const auto& tri = triangles[idx];
                                    float t;
                                    if (ray_triangle_intersect(O, D, tri.v0, tri.v1, tri.v2, t) && t >= 0.0f) {
                                        out_intersects.push_back(O.x + t);
                                    }
                                }
                                if (out_intersects.empty()) return;
                                std::sort(out_intersects.begin(), out_intersects.end());
                                std::vector<float> clustered;
                                const float eps_merge = std::max(1e-3f * p_dx, 1e-5f);
                                for (float xi : out_intersects) {
                                    if (clustered.empty() || (xi - clustered.back() > eps_merge)) {
                                        clustered.push_back(xi);
                                    }
                                }
                                out_intersects = std::move(clustered);
                            };

                            traceRay(py + 1.234e-4f * p_dy, pz + 5.678e-4f * p_dz, intersects);
                            if (intersects.size() % 2 != 0) {
                                const float perturb_offsets[4][2] = {
                                    { -0.05f * p_dy,  0.03f * p_dz },
                                    {  0.07f * p_dy, -0.04f * p_dz },
                                    { -0.03f * p_dy, -0.06f * p_dz },
                                    {  0.06f * p_dy,  0.07f * p_dz }
                                };
                                for (int off_i = 0; off_i < 4; ++off_i) {
                                    std::vector<float> alt_intersects;
                                    traceRay(py + perturb_offsets[off_i][0], pz + perturb_offsets[off_i][1], alt_intersects);
                                    if (!alt_intersects.empty() && alt_intersects.size() % 2 == 0) {
                                        intersects = std::move(alt_intersects);
                                        break;
                                    }
                                }
                            }
                            size_t num_pairs = intersects.size() / 2;
                            if (num_pairs == 0) continue;

                            for (int tx = 0; tx < ntx; ++tx) {
                                const float px = min_x + (static_cast<float>(tx * Mx) + u.x) * p_dx;
                                if (px >= max_x) continue;
                                for (size_t p_idx = 0; p_idx < num_pairs; ++p_idx) {
                                    if (px >= intersects[2 * p_idx] && px <= intersects[2 * p_idx + 1]) {
                                        local_particles.push_back(createParticle(px, py, pz));
                                        break;
                                    }
                                }
                            }
                        }
                    }
                }
                #pragma omp critical
                {
                    new_particles.insert(new_particles.end(), local_particles.begin(), local_particles.end());
                }
            }
            m_particles.insert(m_particles.end(), new_particles.begin(), new_particles.end());
        }
        seedMottGradyFragments(obj_id);
        std::cout << "[INFO] Generated " << (m_particles.size() - particle_count_before) << " MPM particles for STL object " << obj_id << std::endl;
        return;
    }

    const bool use_jitter = (particle_dist == MPMParticleDistribution::Jittered);

    if (voxelization_method == "winding_number") {
        int nz_steps = std::max(1, static_cast<int>(std::ceil((max_z - min_z) / p_dz)));
        int ny_steps = std::max(1, static_cast<int>(std::ceil((max_y - min_y) / p_dy)));

        std::vector<MPMParticle3D> new_particles;
        #pragma omp parallel
        {
            std::vector<MPMParticle3D> local_particles;
            #pragma omp for schedule(dynamic)
            for (int layer_k = 0; layer_k < nz_steps; ++layer_k) {
                float z = min_z + (layer_k + 0.5f) * p_dz;
                if (z >= max_z) continue;
                bool is_layer_b = (particle_dist == MPMParticleDistribution::Hexagonal && (layer_k % 2 == 1));
                float y_layer_offset = is_layer_b ? (0.5f * p_dy) : 0.0f;

                for (int row_j = 0; row_j < ny_steps; ++row_j) {
                    float y = min_y + (row_j + 0.5f) * p_dy + y_layer_offset;
                    if (y >= max_y) continue;
                    float x_offset = 0.0f;
                    if (particle_dist == MPMParticleDistribution::Hexagonal) {
                        x_offset = ((row_j + (is_layer_b ? 1 : 0)) % 2 == 1) ? (0.5f * p_dx) : 0.0f;
                    }

                    int col_i = 0;
                    for (float x = min_x + 0.5f * p_dx + x_offset; x < max_x; x += p_dx, ++col_i) {
                        Point3D P = { x, y, z };
                        float sum_solid_angle = 0.0f;
                        for (const auto& tri : triangles) {
                            sum_solid_angle += signed_solid_angle(P, tri.v0, tri.v1, tri.v2);
                        }
                        float w = sum_solid_angle / (4.0f * static_cast<float>(M_PI));
                        if (std::abs(w) > 0.5f) {
                            float px = x, py = y, pz = z;
                            if (use_jitter) {
                                float jx = std::clamp(x + hashJitterUnit(obj_id, col_i, row_j, layer_k, 1u) * p_dx, min_x, max_x);
                                float jy = std::clamp(y + hashJitterUnit(obj_id, col_i, row_j, layer_k, 2u) * p_dy, min_y, max_y);
                                float jz = std::clamp(z + hashJitterUnit(obj_id, col_i, row_j, layer_k, 3u) * p_dz, min_z, max_z);
                                Point3D Pj = { jx, jy, jz };
                                float s_j = 0.0f;
                                for (const auto& tri : triangles) {
                                    s_j += signed_solid_angle(Pj, tri.v0, tri.v1, tri.v2);
                                }
                                if (std::abs(s_j / (4.0f * static_cast<float>(M_PI))) > 0.5f) {
                                    px = jx; py = jy; pz = jz;
                                }
                            }
                            local_particles.push_back(createParticle(px, py, pz));
                        }
                    }
                }
            }
            #pragma omp critical
            {
                new_particles.insert(new_particles.end(), local_particles.begin(), local_particles.end());
            }
        }
        m_particles.insert(m_particles.end(), new_particles.begin(), new_particles.end());
    } else {
        // Hardened 1D Ray-Casting: 3x3 halo candidate lookup, epsilon clustering, secondary perturbed ray fallback, and paired interval clamping
        int ny_bins = std::clamp(static_cast<int>(std::ceil((max_y - min_y) / p_dy)), 1, 2048);
        int nz_bins = std::clamp(static_cast<int>(std::ceil((max_z - min_z) / p_dz)), 1, 2048);
        const float bin_dy = (max_y - min_y) / static_cast<float>(ny_bins);
        const float bin_dz = (max_z - min_z) / static_cast<float>(nz_bins);
        std::vector<std::vector<int>> yz_bins(static_cast<size_t>(ny_bins) * nz_bins);

        for (int i = 0; i < static_cast<int>(triangles.size()); ++i) {
            const auto& tri = triangles[i];
            float t_min_y = std::min({tri.v0.y, tri.v1.y, tri.v2.y});
            float t_max_y = std::max({tri.v0.y, tri.v1.y, tri.v2.y});
            float t_min_z = std::min({tri.v0.z, tri.v1.z, tri.v2.z});
            float t_max_z = std::max({tri.v0.z, tri.v1.z, tri.v2.z});
            if (t_max_y < min_y || t_min_y > max_y || t_max_z < min_z || t_min_z > max_z) continue;

            int by0 = std::clamp(static_cast<int>(std::floor((t_min_y - min_y) / bin_dy)), 0, ny_bins - 1);
            int by1 = std::clamp(static_cast<int>(std::floor((t_max_y - min_y) / bin_dy)), 0, ny_bins - 1);
            int bz0 = std::clamp(static_cast<int>(std::floor((t_min_z - min_z) / bin_dz)), 0, nz_bins - 1);
            int bz1 = std::clamp(static_cast<int>(std::floor((t_max_z - min_z) / bin_dz)), 0, nz_bins - 1);

            for (int bz = bz0; bz <= bz1; ++bz) {
                for (int by = by0; by <= by1; ++by) {
                    yz_bins[by + bz * ny_bins].push_back(i);
                }
            }
        }

        int nz_steps = std::max(1, static_cast<int>(std::ceil((max_z - min_z) / p_dz)));
        int ny_steps = std::max(1, static_cast<int>(std::ceil((max_y - min_y) / p_dy)));

        std::vector<MPMParticle3D> new_particles;
        #pragma omp parallel
        {
            std::vector<MPMParticle3D> local_particles;
            std::vector<float> intersects;
            #pragma omp for schedule(dynamic)
            for (int layer_k = 0; layer_k < nz_steps; ++layer_k) {
                float z = min_z + (layer_k + 0.5f) * p_dz;
                if (z >= max_z) continue;
                bool is_layer_b = (particle_dist == MPMParticleDistribution::Hexagonal && (layer_k % 2 == 1));
                float y_layer_offset = is_layer_b ? (0.5f * p_dy) : 0.0f;

                for (int row_j = 0; row_j < ny_steps; ++row_j) {
                    float y = min_y + (row_j + 0.5f) * p_dy + y_layer_offset;
                    if (y >= max_y) continue;
                    float x_offset = 0.0f;
                    if (particle_dist == MPMParticleDistribution::Hexagonal) {
                        x_offset = ((row_j + (is_layer_b ? 1 : 0)) % 2 == 1) ? (0.5f * p_dx) : 0.0f;
                    }

                    intersects.clear();
                    int by = std::clamp(static_cast<int>(std::floor((y - min_y) / bin_dy)), 0, ny_bins - 1);
                    int bz = std::clamp(static_cast<int>(std::floor((z - min_z) / bin_dz)), 0, nz_bins - 1);

                    // 1. Gather candidate triangles from 3x3 bin neighborhood to prevent boundary-grazing misses
                    std::vector<int> candidate_indices;
                    int by_start = std::max(0, by - 1);
                    int by_end = std::min(ny_bins - 1, by + 1);
                    int bz_start = std::max(0, bz - 1);
                    int bz_end = std::min(nz_bins - 1, bz + 1);

                    for (int cbz = bz_start; cbz <= bz_end; ++cbz) {
                        for (int cby = by_start; cby <= by_end; ++cby) {
                            const auto& bin_tris = yz_bins[cby + cbz * ny_bins];
                            candidate_indices.insert(candidate_indices.end(), bin_tris.begin(), bin_tris.end());
                        }
                    }

                    if (candidate_indices.empty()) continue;
                    std::sort(candidate_indices.begin(), candidate_indices.end());
                    candidate_indices.erase(std::unique(candidate_indices.begin(), candidate_indices.end()), candidate_indices.end());

                    auto traceRay = [&](float y_pos, float z_pos, std::vector<float>& out_intersects) {
                        out_intersects.clear();
                        Point3D O = { stl_min_x - 1.0f * p_dx, y_pos, z_pos };
                        Point3D D = { 1.0f, 0.0f, 0.0f };
                        for (int idx : candidate_indices) {
                            const auto& tri = triangles[idx];
                            float t;
                            if (ray_triangle_intersect(O, D, tri.v0, tri.v1, tri.v2, t)) {
                                if (t >= 0.0f) {
                                    out_intersects.push_back(O.x + t);
                                }
                            }
                        }
                        if (out_intersects.empty()) return;
                        std::sort(out_intersects.begin(), out_intersects.end());

                        // 2. Cluster duplicate edge/vertex hits within physical tolerance
                        std::vector<float> clustered;
                        const float eps_merge = std::max(1e-3f * p_dx, 1e-5f);
                        for (float xi : out_intersects) {
                            if (clustered.empty() || (xi - clustered.back() > eps_merge)) {
                                clustered.push_back(xi);
                            }
                        }
                        out_intersects = std::move(clustered);
                    };

                    // Primary ray with irrational sub-pixel jitter
                    float y_ray = y + 1.234e-4f * p_dy;
                    float z_ray = z + 5.678e-4f * p_dz;
                    traceRay(y_ray, z_ray, intersects);

                    // 3. Secondary Perturbed Ray Fallback if parity is odd (non-manifold gap or grazing tangent)
                    if (intersects.size() % 2 != 0) {
                        const float perturb_offsets[4][2] = {
                            { -0.05f * p_dy,  0.03f * p_dz },
                            {  0.07f * p_dy, -0.04f * p_dz },
                            { -0.03f * p_dy, -0.06f * p_dz },
                            {  0.06f * p_dy,  0.07f * p_dz }
                        };
                        for (int off_i = 0; off_i < 4; ++off_i) {
                            std::vector<float> alt_intersects;
                            traceRay(y + perturb_offsets[off_i][0], z + perturb_offsets[off_i][1], alt_intersects);
                            if (!alt_intersects.empty() && alt_intersects.size() % 2 == 0) {
                                intersects = std::move(alt_intersects);
                                break;
                            }
                        }
                    }

                    // 4. Pairwise entry/exit interval clamping (prevents infinite leak to max_x on unclosed meshes)
                    size_t num_pairs = intersects.size() / 2;
                    if (num_pairs == 0) continue;

                    int col_i = 0;
                    for (float x = min_x + 0.5f * p_dx + x_offset; x < max_x; x += p_dx, ++col_i) {
                        if (boundary_fill == MPMBoundaryFilling::Partial) {
                            float x_left = x - 0.5f * p_dx;
                            float x_right = x + 0.5f * p_dx;
                            float overlap = 0.0f;
                            float weighted_cx = 0.0f;
                            float seg_min = x_left, seg_max = x_right;
                            for (size_t p_idx = 0; p_idx < num_pairs; ++p_idx) {
                                float seg_a = std::max(x_left, intersects[2 * p_idx]);
                                float seg_b = std::min(x_right, intersects[2 * p_idx + 1]);
                                if (seg_b > seg_a) {
                                    float len = seg_b - seg_a;
                                    overlap += len;
                                    weighted_cx += len * 0.5f * (seg_a + seg_b);
                                    seg_min = intersects[2 * p_idx];
                                    seg_max = intersects[2 * p_idx + 1];
                                }
                            }
                            float f_vol = overlap / p_dx;
                            if (f_vol >= 0.10f) {
                                float final_x = (f_vol < 0.999f) ? (weighted_cx / overlap) : x;
                                float final_y = y;
                                float final_z = z;
                                if (use_jitter && f_vol >= 0.999f) {
                                    float jx = final_x + hashJitterUnit(obj_id, col_i, row_j, layer_k, 1u) * p_dx;
                                    float jy = final_y + 0.5f * hashJitterUnit(obj_id, col_i, row_j, layer_k, 2u) * p_dy;
                                    float jz = final_z + 0.5f * hashJitterUnit(obj_id, col_i, row_j, layer_k, 3u) * p_dz;
                                    final_x = std::clamp(jx, seg_min + 0.05f * p_dx, seg_max - 0.05f * p_dx);
                                    final_y = std::clamp(jy, min_y, max_y);
                                    final_z = std::clamp(jz, min_z, max_z);
                                }
                                local_particles.push_back(createParticle(final_x, final_y, final_z, std::min(1.0f, f_vol)));
                            }
                        } else {
                            bool inside = false;
                            float seg_min = min_x, seg_max = max_x;
                            for (size_t p_idx = 0; p_idx < num_pairs; ++p_idx) {
                                if (x >= intersects[2 * p_idx] && x <= intersects[2 * p_idx + 1]) {
                                    inside = true;
                                    seg_min = intersects[2 * p_idx];
                                    seg_max = intersects[2 * p_idx + 1];
                                    break;
                                }
                            }
                            if (inside) {
                                float final_x = x, final_y = y, final_z = z;
                                if (use_jitter) {
                                    float jx = x + hashJitterUnit(obj_id, col_i, row_j, layer_k, 1u) * p_dx;
                                    float jy = y + 0.5f * hashJitterUnit(obj_id, col_i, row_j, layer_k, 2u) * p_dy;
                                    float jz = z + 0.5f * hashJitterUnit(obj_id, col_i, row_j, layer_k, 3u) * p_dz;
                                    if (seg_max - seg_min > 0.2f * p_dx) {
                                        final_x = std::clamp(jx, seg_min + 0.05f * p_dx, seg_max - 0.05f * p_dx);
                                    }
                                    final_y = std::clamp(jy, min_y, max_y);
                                    final_z = std::clamp(jz, min_z, max_z);
                                }
                                local_particles.push_back(createParticle(final_x, final_y, final_z));
                            }
                        }
                    }
                }
            }
            #pragma omp critical
            {
                new_particles.insert(new_particles.end(), local_particles.begin(), local_particles.end());
            }
        }
        m_particles.insert(m_particles.end(), new_particles.begin(), new_particles.end());
    }
    seedMottGradyFragments(obj_id);
    std::cout << "[INFO] Generated " << (m_particles.size() - particle_count_before) << " MPM particles for STL object " << obj_id << std::endl;
}

void MPMSolver3D::particleToGrid() {
    if (m_sparse_grid_mode) {
        const size_t total_logical_tiles = static_cast<size_t>(m_ntx) * m_nty * m_ntz;
        if (m_tile_table.size() != total_logical_tiles) {
            m_tile_table.assign(total_logical_tiles, -1);
            m_active_tiles.clear();
        }
        // Recycle active tiles when starting a new step (when FSI force cache is empty).
        // If m_f_ext_fsi is currently active (e.g. RK2 corrector stage), preserve existing
        // tile slot indices so restoreFSIForces() maps to identical physical slots.
        if (m_f_ext_fsi.empty()) {
            for (int t_idx : m_active_tiles) {
                if (t_idx >= 0 && static_cast<size_t>(t_idx) < m_tile_table.size()) {
                    m_tile_table[t_idx] = -1;
                }
            }
            m_active_tiles.clear();
        }

        // Pass 0: Activate 8x8x8 tiles within [-3, +3] cell reach of each particle
        // (covers [-2, +2] stencil reach plus +-1 neighbor halo for Bardenhagen normals & thermal conduction,
        // as well as Method-of-Images reflected ghost cells near domain boundaries).
        if (m_nx > 0 && m_ny > 0 && m_nz > 0) {
            for (const auto& p : m_particles) {
                if (p.state == 2 || p.m <= 0.0f) continue;
                const int base_i = static_cast<int>(std::floor((p.x[0] - m_xmin) / m_dx));
                const int base_j = static_cast<int>(std::floor((p.x[1] - m_ymin) / m_dy));
                const int base_k = static_cast<int>(std::floor((p.x[2] - m_zmin) / m_dz));

                const int tx_lo = std::clamp(base_i - 3, 0, m_nx - 1) >> MPMGridView3D::TILE_SHIFT;
                const int tx_hi = std::clamp(base_i + 3, 0, m_nx - 1) >> MPMGridView3D::TILE_SHIFT;
                const int ty_lo = std::clamp(base_j - 3, 0, m_ny - 1) >> MPMGridView3D::TILE_SHIFT;
                const int ty_hi = std::clamp(base_j + 3, 0, m_ny - 1) >> MPMGridView3D::TILE_SHIFT;
                const int tz_lo = std::clamp(base_k - 3, 0, m_nz - 1) >> MPMGridView3D::TILE_SHIFT;
                const int tz_hi = std::clamp(base_k + 3, 0, m_nz - 1) >> MPMGridView3D::TILE_SHIFT;

                for (int tx = tx_lo; tx <= tx_hi; ++tx) {
                    for (int ty = ty_lo; ty <= ty_hi; ++ty) {
                        for (int tz = tz_lo; tz <= tz_hi; ++tz) {
                            const int t_idx = (tx * m_nty + ty) * m_ntz + tz;
                            if (m_tile_table[t_idx] < 0) {
                                const int slot = static_cast<int>(m_active_tiles.size());
                                m_tile_table[t_idx] = slot;
                                m_active_tiles.push_back(t_idx);
                            }
                        }
                    }
                }
            }
        }

        const size_t needed_tiles = std::max<size_t>(1, m_active_tiles.size());
        if (needed_tiles > m_tile_capacity || m_grid.size() < needed_tiles * MPMGridView3D::TILE_NODES) {
            size_t new_cap = std::max(needed_tiles + (needed_tiles >> 1), std::max<size_t>(64, m_tile_capacity * 2));
            new_cap = std::min(total_logical_tiles, std::max(needed_tiles, new_cap));

            const size_t bytes_per_node = sizeof(MPMGridNode3D) +
                ((m_contact_method == MPMContactMethod::MultiVelocityBardenhagen) ? (static_cast<size_t>(m_num_materials) * 13 * sizeof(float)) : 0ULL);
            const size_t bytes_per_tile = static_cast<size_t>(MPMGridView3D::TILE_NODES) * bytes_per_node;
            const size_t avail_ram = query_available_host_ram_bytes_3d();
            const size_t current_pool_bytes = m_grid.capacity() * bytes_per_node;
            const size_t safety_reserve = 1024ULL * 1024ULL * 1024ULL; // 1 GiB host RAM reserve
            if (avail_ram > 0 && (avail_ram + current_pool_bytes) > safety_reserve) {
                const size_t max_safe_tiles = (avail_ram + current_pool_bytes - safety_reserve) / std::max<size_t>(1, bytes_per_tile);
                if (needed_tiles > max_safe_tiles) {
                    throw std::runtime_error(
                        "[OOM Guard] 3D Sparse MPM Grid requires " + std::to_string(needed_tiles) +
                        " active tiles (" + std::to_string((needed_tiles * bytes_per_tile) / (1024 * 1024)) +
                        " MB), exceeding safe available Host RAM budget.");
                }
                new_cap = std::min(new_cap, std::max(needed_tiles, max_safe_tiles));
            }

            m_tile_capacity = new_cap;
            // Free-Before-Reallocate: release old pool before allocating larger pool so peak RAM never spikes
            m_grid.clear();
            m_grid.shrink_to_fit();
            m_mat_fields.clear();
            m_mat_fields.shrink_to_fit();
            m_grid.resize(m_tile_capacity * MPMGridView3D::TILE_NODES);
            syncMaterialFieldAllocation(m_grid.size());
        }
    }

    const size_t active_limit = m_sparse_grid_mode
        ? (m_active_tiles.size() * static_cast<size_t>(MPMGridView3D::TILE_NODES))
        : m_grid.size();

    // Reset active 3D grid nodes
    for (size_t idx = 0; idx < active_limit; ++idx) {
        auto& node = m_grid[idx];
        node.m = 0.0f;
        node.m_solid = 0.0f;
        node.v_solid = 0.0f;
        node.m_energetic = 0.0f;
        node.m_reacted = 0.0f;
        node.v_energetic = 0.0f;
        node.v_reacted = 0.0f;
        node.p[0] = 0.0f; node.p[1] = 0.0f; node.p[2] = 0.0f;
        node.f_ext[0] = 0.0f; node.f_ext[1] = 0.0f; node.f_ext[2] = 0.0f;
        node.f_int[0] = 0.0f; node.f_int[1] = 0.0f; node.f_int[2] = 0.0f;
        node.plastic_strain = 0.0f;
        node.pressure = 0.0f;
        node.temperature = 0.0f;
        node.dT_cond = 0.0f;
        node.t_star = 0.0f;
        node.q_fric = 0.0f;
        node.w_sum = 0.0f;
    }

    if (m_contact_method == MPMContactMethod::MultiVelocityBardenhagen) {
        size_t num_nodes = m_grid.size();
        if (m_mat_fields.size() != static_cast<size_t>(m_num_materials) ||
            (!m_mat_fields.empty() && m_mat_fields[0].m.size() != num_nodes)) {
            syncMaterialFieldAllocation(num_nodes);
        } else {
            for (int m = 0; m < m_num_materials; ++m) {
                std::fill_n(m_mat_fields[m].m.begin(), active_limit, 0.0f);
                for (int c = 0; c < 3; ++c) {
                    std::fill_n(m_mat_fields[m].p[c].begin(), active_limit, 0.0f);
                    std::fill_n(m_mat_fields[m].f_int[c].begin(), active_limit, 0.0f);
                    std::fill_n(m_mat_fields[m].v[c].begin(), active_limit, 0.0f);
                    std::fill_n(m_mat_fields[m].dv[c].begin(), active_limit, 0.0f);
                }
            }
        }
    }

    const MPMGridView3D gv = getGridView();

    // P2G Scatter in 3D
    for (const auto& p : m_particles) {
        if (p.state == 2 || p.m <= 0.0f) continue;
        int p_mat_id = std::clamp(p.material_id, 0, std::max(0, m_num_materials - 1));
        const auto& p_mat_table = getMaterialTable(p.object_id);
        MPMMaterialModel model = p_mat_table.material_model;
        bool is_fluid_water = (model == MPMMaterialModel::TaitWater);
        bool is_energetic = (model == MPMMaterialModel::JWLProgrammedBurn ||
                             model == MPMMaterialModel::CRESTReactiveBurn ||
                             model == MPMMaterialModel::LeeTarverIgnitionGrowth);
        bool is_solid_mat = !is_fluid_water && !is_energetic && (model != MPMMaterialModel::DruckerPragerSoil);
        bool is_multi_mat = (m_contact_method == MPMContactMethod::MultiVelocityBardenhagen && !m_mat_fields.empty());
        float t_star_p = 0.0f;
        if (is_solid_mat && p_mat_table.T_melt > p_mat_table.T_room + 1.0f) {
            t_star_p = std::clamp((p.temperature - p_mat_table.T_room) / (p_mat_table.T_melt - p_mat_table.T_room), 0.0f, 1.0f);
        }
        float px = p.x[0] - m_xmin;
        float py = p.x[1] - m_ymin;
        float pz = p.x[2] - m_zmin;

        int base_i = static_cast<int>(std::floor(px / m_dx));
        int base_j = static_cast<int>(std::floor(py / m_dy));
        int base_k = static_cast<int>(std::floor(pz / m_dz));

        // Evaluate 3D Cauchy stress & Von Mises equivalent stress
        float s_xx = p.sigma[0][0]; float s_yy = p.sigma[1][1]; float s_zz = p.sigma[2][2];
        float s_xy = p.sigma[0][1]; float s_yz = p.sigma[1][2]; float s_zx = p.sigma[2][0];

        float press = - (s_xx + s_yy + s_zz) / 3.0f;
        float dev_xx = s_xx + press;
        float dev_yy = s_yy + press;
        float dev_zz = s_zz + press;

        // Von Mises stress in 3D: q = sqrt(1/2 * [(sxx-syy)^2 + (syy-szz)^2 + (szz-sxx)^2 + 6*(sxy^2+syz^2+szx^2)])
        float diff_xy = s_xx - s_yy;
        float diff_yz = s_yy - s_zz;
        float diff_zx = s_zz - s_xx;
        float vm_stress = std::sqrt(0.5f * (diff_xy * diff_xy + diff_yz * diff_yz + diff_zx * diff_zx) +
                                    3.0f * (s_xy * s_xy + s_yz * s_yz + s_zx * s_zx));
        (void)dev_xx; (void)dev_yy; (void)dev_zz; (void)vm_stress;

        int eff_scheme = (p.transfer_scheme >= 0) ? p.transfer_scheme : ((p_mat_table.transfer_scheme >= 0) ? p_mat_table.transfer_scheme : static_cast<int>(m_transfer_scheme));
        const float p_V_eff = (p.V > 1.0e-30f) ? p.V : (p.m / std::max(p_mat_table.density, 1000.0f));
        const float p_v_solid = (is_solid_mat || is_energetic) ? p_V_eff : 0.0f;

        if (eff_scheme == static_cast<int>(MPMTransferScheme::RadialMLS)) {
            const float inv_dx = 1.0f / m_dx, inv_dy = 1.0f / m_dy, inv_dz = 1.0f / m_dz;

            // Pass 1: Local partition of unity sum, centroid displacement, and 2nd-moment tensor via Parallel-Axis Theorem
            float local_w_sum = 0.0f;
            float sum_wx = 0.0f, sum_wy = 0.0f, sum_wz = 0.0f;
            float sum_wxx = 0.0f, sum_wxy = 0.0f, sum_wxz = 0.0f;
            float sum_wyy = 0.0f, sum_wyz = 0.0f, sum_wzz = 0.0f;

            for (int offset_i = -2; offset_i <= 2; ++offset_i) {
                int raw_i = base_i + offset_i;
                int i = raw_i;
                float sign_x = 1.0f;
                if (!resolve_ghost_node_3d(i, sign_x, m_nx, m_bc_x_min, m_bc_x_max)) continue;
                float node_x = (static_cast<float>(raw_i) + 0.5f) * m_dx;

                for (int offset_j = -2; offset_j <= 2; ++offset_j) {
                    int raw_j = base_j + offset_j;
                    int j = raw_j;
                    float sign_y = 1.0f;
                    if (!resolve_ghost_node_3d(j, sign_y, m_ny, m_bc_y_min, m_bc_y_max)) continue;
                    float node_y = (static_cast<float>(raw_j) + 0.5f) * m_dy;

                    for (int offset_k = -2; offset_k <= 2; ++offset_k) {
                        int raw_k = base_k + offset_k;
                        int k = raw_k;
                        float sign_z = 1.0f;
                        if (!resolve_ghost_node_3d(k, sign_z, m_nz, m_bc_z_min, m_bc_z_max)) continue;
                        float node_z = (static_cast<float>(raw_k) + 0.5f) * m_dz;

                        float dist_x = node_x - px;
                        float dist_y = node_y - py;
                        float dist_z = node_z - pz;
                        float rxn = dist_x * inv_dx, ryn = dist_y * inv_dy, rzn = dist_z * inv_dz;
                        float r_norm = std::sqrt(rxn * rxn + ryn * ryn + rzn * rzn);
                        if (r_norm >= 2.0f) continue;

                        float w = evalWendland_C2(r_norm, 2.0f);
                        if (w < 1.0e-7f) continue;

                        local_w_sum += w;
                        sum_wx += w * dist_x;
                        sum_wy += w * dist_y;
                        sum_wz += w * dist_z;

                        sum_wxx += w * dist_x * dist_x;
                        sum_wxy += w * dist_x * dist_y;
                        sum_wxz += w * dist_x * dist_z;
                        sum_wyy += w * dist_y * dist_y;
                        sum_wyz += w * dist_y * dist_z;
                        sum_wzz += w * dist_z * dist_z;
                    }
                }
            }

            if (local_w_sum <= 1.0e-7f) continue;
            float inv_w_sum = 1.0f / local_w_sum;
            float delta_x = sum_wx * inv_w_sum;
            float delta_y = sum_wy * inv_w_sum;
            float delta_z = sum_wz * inv_w_sum;
            float xc = px + delta_x;
            float yc = py + delta_y;
            float zc = pz + delta_z;

            // Parallel-Axis Moment Tensor: D = sum(w * (x - xc)(x - xc)^T) / w_sum
            //                                = sum(w * (x - p)(x - p)^T) / w_sum - delta * delta^T
            float D[3][3];
            D[0][0] = sum_wxx * inv_w_sum - delta_x * delta_x;
            D[0][1] = sum_wxy * inv_w_sum - delta_x * delta_y;
            D[0][2] = sum_wxz * inv_w_sum - delta_x * delta_z;
            D[1][0] = D[0][1];
            D[1][1] = sum_wyy * inv_w_sum - delta_y * delta_y;
            D[1][2] = sum_wyz * inv_w_sum - delta_y * delta_z;
            D[2][0] = D[0][2];
            D[2][1] = D[1][2];
            D[2][2] = sum_wzz * inv_w_sum - delta_z * delta_z;

            float D_inv[3][3];
            float Dn[3][3] = {
                {D[0][0] * inv_dx * inv_dx, D[0][1] * inv_dx * inv_dy, D[0][2] * inv_dx * inv_dz},
                {D[1][0] * inv_dy * inv_dx, D[1][1] * inv_dy * inv_dy, D[1][2] * inv_dy * inv_dz},
                {D[2][0] * inv_dz * inv_dx, D[2][1] * inv_dz * inv_dy, D[2][2] * inv_dz * inv_dz}
            };
            float det_norm = Dn[0][0] * (Dn[1][1] * Dn[2][2] - Dn[1][2] * Dn[1][2]) -
                             Dn[0][1] * (Dn[0][1] * Dn[2][2] - Dn[1][2] * Dn[0][2]) +
                             Dn[0][2] * (Dn[0][1] * Dn[1][2] - Dn[1][1] * Dn[0][2]);

            if (det_norm > 1.0e-5f) {
                float inv_det = 1.0f / det_norm;
                D_inv[0][0] =  (Dn[1][1] * Dn[2][2] - Dn[1][2] * Dn[1][2]) * inv_det * inv_dx * inv_dx;
                D_inv[0][1] = -(Dn[0][1] * Dn[2][2] - Dn[1][2] * Dn[0][2]) * inv_det * inv_dx * inv_dy;
                D_inv[0][2] =  (Dn[0][1] * Dn[1][2] - Dn[1][1] * Dn[0][2]) * inv_det * inv_dx * inv_dz;
                D_inv[1][0] = D_inv[0][1];
                D_inv[1][1] =  (Dn[0][0] * Dn[2][2] - Dn[0][2] * Dn[0][2]) * inv_det * inv_dy * inv_dy;
                D_inv[1][2] = -(Dn[0][0] * Dn[1][2] - Dn[0][1] * Dn[0][2]) * inv_det * inv_dy * inv_dz;
                D_inv[2][0] = D_inv[0][2];
                D_inv[2][1] = D_inv[1][2];
                D_inv[2][2] =  (Dn[0][0] * Dn[1][1] - Dn[0][1] * Dn[0][1]) * inv_det * inv_dz * inv_dz;
            } else {
                D_inv[0][0] = 5.5f * inv_dx * inv_dx; D_inv[0][1] = 0.0f;                    D_inv[0][2] = 0.0f;
                D_inv[1][0] = 0.0f;                   D_inv[1][1] = 5.5f * inv_dy * inv_dy;  D_inv[1][2] = 0.0f;
                D_inv[2][0] = 0.0f;                   D_inv[2][1] = 0.0f;                    D_inv[2][2] = 5.5f * inv_dz * inv_dz;
            }

            // Precompute sigma · D_inv
            float s_Dinv[3][3];
            for (int r = 0; r < 3; ++r) {
                for (int c = 0; c < 3; ++c) {
                    s_Dinv[r][c] = p.sigma[r][0] * D_inv[0][c] +
                                   p.sigma[r][1] * D_inv[1][c] +
                                   p.sigma[r][2] * D_inv[2][c];
                }
            }

            // Pass 2: Scatter mass, momentum, internal stress force (with Method-of-Images boundary mirroring)
            for (int offset_i = -2; offset_i <= 2; ++offset_i) {
                int raw_i = base_i + offset_i;
                int i = raw_i;
                float sign_x = 1.0f;
                if (!resolve_ghost_node_3d(i, sign_x, m_nx, m_bc_x_min, m_bc_x_max)) continue;
                float node_x = (static_cast<float>(raw_i) + 0.5f) * m_dx;

                for (int offset_j = -2; offset_j <= 2; ++offset_j) {
                    int raw_j = base_j + offset_j;
                    int j = raw_j;
                    float sign_y = 1.0f;
                    if (!resolve_ghost_node_3d(j, sign_y, m_ny, m_bc_y_min, m_bc_y_max)) continue;
                    float node_y = (static_cast<float>(raw_j) + 0.5f) * m_dy;

                    for (int offset_k = -2; offset_k <= 2; ++offset_k) {
                        int raw_k = base_k + offset_k;
                        int k = raw_k;
                        float sign_z = 1.0f;
                        if (!resolve_ghost_node_3d(k, sign_z, m_nz, m_bc_z_min, m_bc_z_max)) continue;
                        float node_z = (static_cast<float>(raw_k) + 0.5f) * m_dz;

                        float dist_x = node_x - px;
                        float dist_y = node_y - py;
                        float dist_z = node_z - pz;
                        float rxn = dist_x * inv_dx, ryn = dist_y * inv_dy, rzn = dist_z * inv_dz;
                        float r_norm = std::sqrt(rxn * rxn + ryn * ryn + rzn * rzn);
                        if (r_norm >= 2.0f) continue;

                        float w = evalWendland_C2(r_norm, 2.0f);
                        if (w < 1.0e-7f) continue;

                        float weight = w * inv_w_sum;

                        const long long slot = gv.slotIndex(i, j, k);
                        if (slot < 0) continue;
                        const size_t node_idx = static_cast<size_t>(slot);
                        auto& node = m_grid[node_idx];

                        node.m += p.m * weight;
                        node.w_sum += weight;
                        if (is_solid_mat) {
                            node.m_solid += p.m * weight;
                        }
                        if (p_v_solid > 0.0f) {
                            node.v_solid += p_v_solid * weight;
                        }
                        if (is_energetic) {
                            node.m_energetic += p.m * weight;
                            node.m_reacted += p.m * weight * p.lambda;
                            node.v_energetic += p.V * weight;
                            node.v_reacted += p.V * weight * p.lambda;
                        }

                        float dc_x = node_x - xc;
                        float dc_y = node_y - yc;
                        float dc_z = node_z - zc;

                        float v_apic_x = p.v[0] + (p.B[0][0] * dc_x + p.B[0][1] * dc_y + p.B[0][2] * dc_z);
                        float v_apic_y = p.v[1] + (p.B[1][0] * dc_x + p.B[1][1] * dc_y + p.B[1][2] * dc_z);
                        float v_apic_z = p.v[2] + (p.B[2][0] * dc_x + p.B[2][1] * dc_y + p.B[2][2] * dc_z);

                        node.p[0] += sign_x * p.m * weight * v_apic_x;
                        node.p[1] += sign_y * p.m * weight * v_apic_y;
                        node.p[2] += sign_z * p.m * weight * v_apic_z;

                        // Internal Stress Force: f_int += -V * weight * (s_Dinv · dc)
                        float f_stress_x = - p.V * weight * (s_Dinv[0][0] * dc_x + s_Dinv[0][1] * dc_y + s_Dinv[0][2] * dc_z);
                        float f_stress_y = - p.V * weight * (s_Dinv[1][0] * dc_x + s_Dinv[1][1] * dc_y + s_Dinv[1][2] * dc_z);
                        float f_stress_z = - p.V * weight * (s_Dinv[2][0] * dc_x + s_Dinv[2][1] * dc_y + s_Dinv[2][2] * dc_z);

                        node.f_int[0] += sign_x * f_stress_x;
                        node.f_int[1] += sign_y * f_stress_y;
                        node.f_int[2] += sign_z * f_stress_z;

                        float p_press = -(p.sigma[0][0] + p.sigma[1][1] + p.sigma[2][2]) / 3.0f;
                        node.pressure += p.m * weight * p_press;
                        node.temperature += p.m * weight * p.temperature;
                        if (is_solid_mat && !p.has_failed && p.damage < 0.99f && p.ep_bar > 0.0f) {
                            node.plastic_strain += p.m * weight * p.ep_bar;
                        }
                        if (is_solid_mat && t_star_p > 0.0f) {
                            node.t_star += p.m * weight * t_star_p;
                        }

                        if (is_multi_mat) {
                            auto& mf = m_mat_fields[p_mat_id];
                            mf.m[node_idx] += p.m * weight;
                            mf.p[0][node_idx] += sign_x * p.m * weight * v_apic_x;
                            mf.p[1][node_idx] += sign_y * p.m * weight * v_apic_y;
                            mf.p[2][node_idx] += sign_z * p.m * weight * v_apic_z;
                            mf.f_int[0][node_idx] += sign_x * f_stress_x;
                            mf.f_int[1][node_idx] += sign_y * f_stress_y;
                            mf.f_int[2][node_idx] += sign_z * f_stress_z;
                        }
                    }
                }
            }
        } else if (eff_scheme == static_cast<int>(MPMTransferScheme::CubicBSpline)) {
            const float D_inv_x = 3.0f / (m_dx * m_dx);
            const float D_inv_y = 3.0f / (m_dy * m_dy);
            const float D_inv_z = 3.0f / (m_dz * m_dz);
            float Sx_arr[5], dSx_arr[5], Sy_arr[5], dSy_arr[5], Sz_arr[5], dSz_arr[5];
            for (int offset = -2; offset <= 2; ++offset) {
                int idx = offset + 2;
                float nx_val = (static_cast<float>(base_i + offset) + 0.5f) * m_dx;
                Sx_arr[idx] = evalCubicBSpline_S(px, nx_val, m_dx);
                dSx_arr[idx] = Sx_arr[idx] * D_inv_x * (nx_val - px);

                float ny_val = (static_cast<float>(base_j + offset) + 0.5f) * m_dy;
                Sy_arr[idx] = evalCubicBSpline_S(py, ny_val, m_dy);
                dSy_arr[idx] = Sy_arr[idx] * D_inv_y * (ny_val - py);

                float nz_val = (static_cast<float>(base_k + offset) + 0.5f) * m_dz;
                Sz_arr[idx] = evalCubicBSpline_S(pz, nz_val, m_dz);
                dSz_arr[idx] = Sz_arr[idx] * D_inv_z * (nz_val - pz);
            }

            for (int offset_i = -2; offset_i <= 2; ++offset_i) {
                int raw_i = base_i + offset_i;
                int i = raw_i;
                float sign_x = 1.0f;
                if (!resolve_ghost_node_3d(i, sign_x, m_nx, m_bc_x_min, m_bc_x_max)) continue;
                int i_idx = offset_i + 2;
                float Sx = Sx_arr[i_idx];
                if (std::abs(Sx) < 1.0e-7f) continue;
                float dSx = dSx_arr[i_idx];
                float node_x = (static_cast<float>(raw_i) + 0.5f) * m_dx;

                for (int offset_j = -2; offset_j <= 2; ++offset_j) {
                    int raw_j = base_j + offset_j;
                    int j = raw_j;
                    float sign_y = 1.0f;
                    if (!resolve_ghost_node_3d(j, sign_y, m_ny, m_bc_y_min, m_bc_y_max)) continue;
                    int j_idx = offset_j + 2;
                    float Sy = Sy_arr[j_idx];
                    if (std::abs(Sy) < 1.0e-7f) continue;
                    float dSy = dSy_arr[j_idx];
                    float node_y = (static_cast<float>(raw_j) + 0.5f) * m_dy;

                    for (int offset_k = -2; offset_k <= 2; ++offset_k) {
                        int raw_k = base_k + offset_k;
                        int k = raw_k;
                        float sign_z = 1.0f;
                        if (!resolve_ghost_node_3d(k, sign_z, m_nz, m_bc_z_min, m_bc_z_max)) continue;
                        int k_idx = offset_k + 2;
                        float Sz = Sz_arr[k_idx];
                        if (std::abs(Sz) < 1.0e-7f) continue;
                        float dSz = dSz_arr[k_idx];
                        float node_z = (static_cast<float>(raw_k) + 0.5f) * m_dz;

                        float weight = Sx * Sy * Sz;
                        if (weight < 1.0e-7f) continue;
                        float dN_dx = dSx * Sy * Sz;
                        float dN_dy = Sx * dSy * Sz;
                        float dN_dz = Sx * Sy * dSz;

                        const long long slot = gv.slotIndex(i, j, k);
                        if (slot < 0) continue;
                        const size_t node_idx = static_cast<size_t>(slot);
                        auto& node = m_grid[node_idx];

                        // Mass scatter
                        node.m += p.m * weight;
                        node.w_sum += weight;
                        if (is_solid_mat) {
                            node.m_solid += p.m * weight;
                        }
                        if (p_v_solid > 0.0f) {
                            node.v_solid += p_v_solid * weight;
                        }
                        if (is_energetic) {
                            node.m_energetic += p.m * weight;
                            node.m_reacted += p.m * weight * p.lambda;
                            node.v_energetic += p.V * weight;
                            node.v_reacted += p.V * weight * p.lambda;
                        }

                        // APIC Momentum scatter in 3D: p_node += m_p * S * (v_p + w_apic * B_p * dist)
                        float dist_x = node_x - px;
                        float dist_y = node_y - py;
                        float dist_z = node_z - pz;

                        float w_apic = 1.0f;
                        float v_apic_x = p.v[0] + w_apic * (p.B[0][0] * dist_x + p.B[0][1] * dist_y + p.B[0][2] * dist_z);
                        float v_apic_y = p.v[1] + w_apic * (p.B[1][0] * dist_x + p.B[1][1] * dist_y + p.B[1][2] * dist_z);
                        float v_apic_z = p.v[2] + w_apic * (p.B[2][0] * dist_x + p.B[2][1] * dist_y + p.B[2][2] * dist_z);

                        node.p[0] += sign_x * p.m * weight * v_apic_x;
                        node.p[1] += sign_y * p.m * weight * v_apic_y;
                        node.p[2] += sign_z * p.m * weight * v_apic_z;

                        // 3D Internal Stress Force scatter: f_int += -V_p * sigma_p * dN
                        float f_stress_x = - p.V * (p.sigma[0][0] * dN_dx + p.sigma[0][1] * dN_dy + p.sigma[0][2] * dN_dz);
                        float f_stress_y = - p.V * (p.sigma[1][0] * dN_dx + p.sigma[1][1] * dN_dy + p.sigma[1][2] * dN_dz);
                        float f_stress_z = - p.V * (p.sigma[2][0] * dN_dx + p.sigma[2][1] * dN_dy + p.sigma[2][2] * dN_dz);

                        node.f_int[0] += sign_x * f_stress_x;
                        node.f_int[1] += sign_y * f_stress_y;
                        node.f_int[2] += sign_z * f_stress_z;

                        float p_press = -(p.sigma[0][0] + p.sigma[1][1] + p.sigma[2][2]) / 3.0f;
                        node.pressure += p.m * weight * p_press;
                        node.temperature += p.m * weight * p.temperature;
                        if (is_solid_mat && !p.has_failed && p.damage < 0.99f && p.ep_bar > 0.0f) {
                            node.plastic_strain += p.m * weight * p.ep_bar;
                        }
                        if (is_solid_mat && t_star_p > 0.0f) {
                            node.t_star += p.m * weight * t_star_p;
                        }

                        if (is_multi_mat) {
                            auto& mf = m_mat_fields[p_mat_id];
                            mf.m[node_idx] += p.m * weight;
                            mf.p[0][node_idx] += sign_x * p.m * weight * v_apic_x;
                            mf.p[1][node_idx] += sign_y * p.m * weight * v_apic_y;
                            mf.p[2][node_idx] += sign_z * p.m * weight * v_apic_z;
                            mf.f_int[0][node_idx] += sign_x * f_stress_x;
                            mf.f_int[1][node_idx] += sign_y * f_stress_y;
                            mf.f_int[2][node_idx] += sign_z * f_stress_z;
                        }
                    }
                }
            }
        } else {
            float Sx_arr[4], dSx_arr[4], Sy_arr[4], dSy_arr[4], Sz_arr[4], dSz_arr[4];
            if (eff_scheme == static_cast<int>(MPMTransferScheme::GIMP)) {
                for (int offset = -1; offset <= 2; ++offset) {
                    int idx = offset + 1;
                    float nx_val = (static_cast<float>(base_i + offset) + 0.5f) * m_dx;
                    Sx_arr[idx] = evalGIMP_S(px, nx_val, m_dx, p.lp[0]);
                    dSx_arr[idx] = evalGIMP_dS(px, nx_val, m_dx, p.lp[0]);

                    float ny_val = (static_cast<float>(base_j + offset) + 0.5f) * m_dy;
                    Sy_arr[idx] = evalGIMP_S(py, ny_val, m_dy, p.lp[1]);
                    dSy_arr[idx] = evalGIMP_dS(py, ny_val, m_dy, p.lp[1]);

                    float nz_val = (static_cast<float>(base_k + offset) + 0.5f) * m_dz;
                    Sz_arr[idx] = evalGIMP_S(pz, nz_val, m_dz, p.lp[2]);
                    dSz_arr[idx] = evalGIMP_dS(pz, nz_val, m_dz, p.lp[2]);
                }
            } else if (eff_scheme == static_cast<int>(MPMTransferScheme::BSpline)) {
                const float D_inv_x = 4.0f / (m_dx * m_dx);
                const float D_inv_y = 4.0f / (m_dy * m_dy);
                const float D_inv_z = 4.0f / (m_dz * m_dz);
                for (int offset = -1; offset <= 2; ++offset) {
                    int idx = offset + 1;
                    float nx_val = (static_cast<float>(base_i + offset) + 0.5f) * m_dx;
                    Sx_arr[idx] = evalBSpline_S(px, nx_val, m_dx);
                    dSx_arr[idx] = Sx_arr[idx] * D_inv_x * (nx_val - px);

                    float ny_val = (static_cast<float>(base_j + offset) + 0.5f) * m_dy;
                    Sy_arr[idx] = evalBSpline_S(py, ny_val, m_dy);
                    dSy_arr[idx] = Sy_arr[idx] * D_inv_y * (ny_val - py);

                    float nz_val = (static_cast<float>(base_k + offset) + 0.5f) * m_dz;
                    Sz_arr[idx] = evalBSpline_S(pz, nz_val, m_dz);
                    dSz_arr[idx] = Sz_arr[idx] * D_inv_z * (nz_val - pz);
                }
            } else {
                for (int offset = -1; offset <= 2; ++offset) {
                    int idx = offset + 1;
                    float nx_val = (static_cast<float>(base_i + offset) + 0.5f) * m_dx;
                    Sx_arr[idx] = evalLinear_S(px, nx_val, m_dx);
                    dSx_arr[idx] = evalLinear_dS(px, nx_val, m_dx);

                    float ny_val = (static_cast<float>(base_j + offset) + 0.5f) * m_dy;
                    Sy_arr[idx] = evalLinear_S(py, ny_val, m_dy);
                    dSy_arr[idx] = evalLinear_dS(py, ny_val, m_dy);

                    float nz_val = (static_cast<float>(base_k + offset) + 0.5f) * m_dz;
                    Sz_arr[idx] = evalLinear_S(pz, nz_val, m_dz);
                    dSz_arr[idx] = evalLinear_dS(pz, nz_val, m_dz);
                }
            }

            const bool is_standard_p2g = (eff_scheme == static_cast<int>(MPMTransferScheme::Standard));
            for (int offset_i = -1; offset_i <= 2; ++offset_i) {
                int raw_i = base_i + offset_i;
                int i = raw_i;
                float sign_x = 1.0f;
                if (!resolve_ghost_node_3d(i, sign_x, m_nx, m_bc_x_min, m_bc_x_max)) continue;
                int i_idx = offset_i + 1;
                float Sx = Sx_arr[i_idx];
                if (std::abs(Sx) < 1.0e-7f) continue;
                float dSx = dSx_arr[i_idx];
                float node_x = (static_cast<float>(raw_i) + 0.5f) * m_dx;

                for (int offset_j = -1; offset_j <= 2; ++offset_j) {
                    int raw_j = base_j + offset_j;
                    int j = raw_j;
                    float sign_y = 1.0f;
                    if (!resolve_ghost_node_3d(j, sign_y, m_ny, m_bc_y_min, m_bc_y_max)) continue;
                    int j_idx = offset_j + 1;
                    float Sy = Sy_arr[j_idx];
                    if (std::abs(Sy) < 1.0e-7f) continue;
                    float dSy = dSy_arr[j_idx];
                    float node_y = (static_cast<float>(raw_j) + 0.5f) * m_dy;

                    for (int offset_k = -1; offset_k <= 2; ++offset_k) {
                        int raw_k = base_k + offset_k;
                        int k = raw_k;
                        float sign_z = 1.0f;
                        if (!resolve_ghost_node_3d(k, sign_z, m_nz, m_bc_z_min, m_bc_z_max)) continue;
                        int k_idx = offset_k + 1;
                        float Sz = Sz_arr[k_idx];
                        if (std::abs(Sz) < 1.0e-7f) continue;
                        float dSz = dSz_arr[k_idx];
                        float node_z = (static_cast<float>(raw_k) + 0.5f) * m_dz;

                        float weight = Sx * Sy * Sz;
                        if (!is_standard_p2g && weight < 1.0e-7f) continue;
                        if (is_standard_p2g && weight <= 0.0f) continue;
                        float dN_dx = dSx * Sy * Sz;
                        float dN_dy = Sx * dSy * Sz;
                        float dN_dz = Sx * Sy * dSz;

                        const long long slot = gv.slotIndex(i, j, k);
                        if (slot < 0) continue;
                        const size_t node_idx = static_cast<size_t>(slot);
                        auto& node = m_grid[node_idx];

                        // Mass scatter
                        node.m += p.m * weight;
                        node.w_sum += weight;
                        if (is_solid_mat) {
                            node.m_solid += p.m * weight;
                        }
                        if (p_v_solid > 0.0f) {
                            node.v_solid += p_v_solid * weight;
                        }
                        if (is_energetic) {
                            node.m_energetic += p.m * weight;
                            node.m_reacted += p.m * weight * p.lambda;
                            node.v_energetic += p.V * weight;
                            node.v_reacted += p.V * weight * p.lambda;
                        }

                        // APIC Momentum scatter in 3D: p_node += m_p * S * (v_p + w_apic * B_p * dist)
                        float dist_x = node_x - px;
                        float dist_y = node_y - py;
                        float dist_z = node_z - pz;

                        float w_apic = 1.0f;
                        float v_apic_x = p.v[0] + w_apic * (p.B[0][0] * dist_x + p.B[0][1] * dist_y + p.B[0][2] * dist_z);
                        float v_apic_y = p.v[1] + w_apic * (p.B[1][0] * dist_x + p.B[1][1] * dist_y + p.B[1][2] * dist_z);
                        float v_apic_z = p.v[2] + w_apic * (p.B[2][0] * dist_x + p.B[2][1] * dist_y + p.B[2][2] * dist_z);

                        node.p[0] += sign_x * p.m * weight * v_apic_x;
                        node.p[1] += sign_y * p.m * weight * v_apic_y;
                        node.p[2] += sign_z * p.m * weight * v_apic_z;

                        // 3D Internal Stress Force scatter: f_int += -V_p * sigma_p * dN
                        float f_stress_x = - p.V * (p.sigma[0][0] * dN_dx + p.sigma[0][1] * dN_dy + p.sigma[0][2] * dN_dz);
                        float f_stress_y = - p.V * (p.sigma[1][0] * dN_dx + p.sigma[1][1] * dN_dy + p.sigma[1][2] * dN_dz);
                        float f_stress_z = - p.V * (p.sigma[2][0] * dN_dx + p.sigma[2][1] * dN_dy + p.sigma[2][2] * dN_dz);

                        node.f_int[0] += sign_x * f_stress_x;
                        node.f_int[1] += sign_y * f_stress_y;
                        node.f_int[2] += sign_z * f_stress_z;

                        float p_press = -(p.sigma[0][0] + p.sigma[1][1] + p.sigma[2][2]) / 3.0f;
                        node.pressure += p.m * weight * p_press;
                        node.temperature += p.m * weight * p.temperature;
                        if (is_solid_mat && !p.has_failed && p.damage < 0.99f && p.ep_bar > 0.0f) {
                            node.plastic_strain += p.m * weight * p.ep_bar;
                        }
                        if (is_solid_mat && t_star_p > 0.0f) {
                            node.t_star += p.m * weight * t_star_p;
                        }

                        if (is_multi_mat) {
                            auto& mf = m_mat_fields[p_mat_id];
                            mf.m[node_idx] += p.m * weight;
                            mf.p[0][node_idx] += sign_x * p.m * weight * v_apic_x;
                            mf.p[1][node_idx] += sign_y * p.m * weight * v_apic_y;
                            mf.p[2][node_idx] += sign_z * p.m * weight * v_apic_z;
                            mf.f_int[0][node_idx] += sign_x * f_stress_x;
                            mf.f_int[1][node_idx] += sign_y * f_stress_y;
                            mf.f_int[2][node_idx] += sign_z * f_stress_z;
                        }
                    }
                }
            }
        }
    }

    // Normalize telemetry scalars over active range
    for (size_t idx = 0; idx < active_limit; ++idx) {
        auto& node = m_grid[idx];
        if (node.m > MPMGridNode3D::MIN_MASS) {
            node.plastic_strain = (node.m_solid > MPMGridNode3D::MIN_MASS) ? (node.plastic_strain / node.m_solid) : 0.0f;
            node.t_star = (node.m_solid > MPMGridNode3D::MIN_MASS) ? (node.t_star / node.m_solid) : 0.0f;
            node.pressure /= node.m;
            node.temperature /= node.m;
        } else {
            node.temperature = 293.0f;
        }
    }
    (void)m_smooth_plastic_strain;
}

void MPMSolver3D::applyGridThermalConduction([[maybe_unused]] float dt) {
    if (!m_enable_thermal_conduction) return;
    constexpr float Fo_step = 0.05f; // Stable 3D 6-neighbor Fourier diffusion factor (<= 1/6)
    const MPMGridView3D gv = getGridView();

    auto processNode = [&](int i, int j, int k, size_t idx) {
        auto& node = m_grid[idx];
        node.dT_cond = 0.0f;
        if (node.m <= MPMGridNode3D::MIN_MASS) return;
        const float T_i = node.temperature;
        const float m_i = node.m;
        float flux_sum = 0.0f;
        const int di[6] = {-1, 1, 0, 0, 0, 0};
        const int dj[6] = {0, 0, -1, 1, 0, 0};
        const int dk[6] = {0, 0, 0, 0, -1, 1};
        for (int d = 0; d < 6; ++d) {
            const int ni = i + di[d];
            const int nj = j + dj[d];
            const int nk = k + dk[d];
            const long long n_slot = gv.slotIndex(ni, nj, nk);
            if (n_slot >= 0) {
                const auto& nb = m_grid[static_cast<size_t>(n_slot)];
                if (nb.m > MPMGridNode3D::MIN_MASS) {
                    const float m_harm = (2.0f * m_i * nb.m) / (m_i + nb.m);
                    flux_sum += m_harm * (nb.temperature - T_i);
                }
            }
        }
        node.dT_cond = (Fo_step / m_i) * flux_sum;
    };

    if (m_sparse_grid_mode) {
        const size_t num_active = m_active_tiles.size();
        #pragma omp parallel for schedule(static)
        for (size_t t_slot = 0; t_slot < num_active; ++t_slot) {
            const int t_idx = m_active_tiles[t_slot];
            const int tz = t_idx % m_ntz;
            const int ty = (t_idx / m_ntz) % m_nty;
            const int tx = t_idx / (m_ntz * m_nty);
            const int base_i = tx << MPMGridView3D::TILE_SHIFT;
            const int base_j = ty << MPMGridView3D::TILE_SHIFT;
            const int base_k = tz << MPMGridView3D::TILE_SHIFT;
            for (int lx = 0; lx < MPMGridView3D::TILE_DIM; ++lx) {
                const int i = base_i + lx;
                if (i >= m_nx) continue;
                for (int ly = 0; ly < MPMGridView3D::TILE_DIM; ++ly) {
                    const int j = base_j + ly;
                    if (j >= m_ny) continue;
                    for (int lz = 0; lz < MPMGridView3D::TILE_DIM; ++lz) {
                        const int k = base_k + lz;
                        if (k >= m_nz) continue;
                        const size_t idx = (t_slot << 9) | (static_cast<size_t>(lx) << 6) | (static_cast<size_t>(ly) << 3) | static_cast<size_t>(lz);
                        processNode(i, j, k, idx);
                    }
                }
            }
        }
    } else {
        #pragma omp parallel for collapse(2) schedule(static)
        for (int i = 0; i < m_nx; ++i) {
            for (int j = 0; j < m_ny; ++j) {
                for (int k = 0; k < m_nz; ++k) {
                    const size_t idx = (static_cast<size_t>(i) * m_ny + j) * m_nz + k;
                    processNode(i, j, k, idx);
                }
            }
        }
    }
}

void MPMSolver3D::updateGridKinematics(float dt) {
    float avg_p_mass = 0.001f;
    if (!m_particles.empty()) avg_p_mass = m_particles[0].m;

    auto processNode = [&](int i, int j, int k, size_t node_idx) {
        auto& node = m_grid[node_idx];
        if (node.m > MPMGridNode3D::MIN_MASS) {
            float m_ref = (node.w_sum > 1.0e-20f) ? (node.m / node.w_sum) : std::max(avg_p_mass, 1.0e-12f);
            float m_tol = 1.0e-8f * m_ref;
            float reg = (node.m * node.m) / (node.m * node.m + m_tol * m_tol);
            node.p[0] += dt * (node.f_ext[0] + reg * node.f_int[0]);
            node.p[1] += dt * (node.f_ext[1] + reg * node.f_int[1]);
            node.p[2] += dt * (node.f_ext[2] + reg * node.f_int[2]);

            // Apply 3D Boundary Conditions (x, y, z min/max across physical boundary faces)
            if ((i == 0 && m_bc_x_min == MPMBoundaryCondition3D::Sticky) ||
                (i == m_nx - 1 && m_bc_x_max == MPMBoundaryCondition3D::Sticky)) {
                node.p[0] = 0.0f; node.p[1] = 0.0f; node.p[2] = 0.0f;
            } else if ((i == 0 && m_bc_x_min == MPMBoundaryCondition3D::LysmerDashpot) ||
                       (i == m_nx - 1 && m_bc_x_max == MPMBoundaryCondition3D::LysmerDashpot)) {
                float A_trib = m_dy * m_dz;
                float C_n = A_trib * m_lysmer_params.rho * m_lysmer_params.c_p * m_lysmer_params.normal_relaxation;
                float C_s = A_trib * m_lysmer_params.rho * m_lysmer_params.c_s * m_lysmer_params.shear_relaxation;
                node.p[0] *= std::exp(- (C_n / node.m) * dt);
                node.p[1] *= std::exp(- (C_s / node.m) * dt);
                node.p[2] *= std::exp(- (C_s / node.m) * dt);
            }

            if ((j == 0 && m_bc_y_min == MPMBoundaryCondition3D::Sticky) ||
                (j == m_ny - 1 && m_bc_y_max == MPMBoundaryCondition3D::Sticky)) {
                node.p[0] = 0.0f; node.p[1] = 0.0f; node.p[2] = 0.0f;
            } else if ((j == 0 && m_bc_y_min == MPMBoundaryCondition3D::LysmerDashpot) ||
                       (j == m_ny - 1 && m_bc_y_max == MPMBoundaryCondition3D::LysmerDashpot)) {
                float A_trib = m_dx * m_dz;
                float C_n = A_trib * m_lysmer_params.rho * m_lysmer_params.c_p * m_lysmer_params.normal_relaxation;
                float C_s = A_trib * m_lysmer_params.rho * m_lysmer_params.c_s * m_lysmer_params.shear_relaxation;
                node.p[1] *= std::exp(- (C_n / node.m) * dt);
                node.p[0] *= std::exp(- (C_s / node.m) * dt);
                node.p[2] *= std::exp(- (C_s / node.m) * dt);
            }

            if ((k == 0 && m_bc_z_min == MPMBoundaryCondition3D::Sticky) ||
                (k == m_nz - 1 && m_bc_z_max == MPMBoundaryCondition3D::Sticky)) {
                node.p[0] = 0.0f; node.p[1] = 0.0f; node.p[2] = 0.0f;
            } else if ((k == 0 && m_bc_z_min == MPMBoundaryCondition3D::LysmerDashpot) ||
                       (k == m_nz - 1 && m_bc_z_max == MPMBoundaryCondition3D::LysmerDashpot)) {
                float A_trib = m_dx * m_dy;
                float C_n = A_trib * m_lysmer_params.rho * m_lysmer_params.c_p * m_lysmer_params.normal_relaxation;
                float C_s = A_trib * m_lysmer_params.rho * m_lysmer_params.c_s * m_lysmer_params.shear_relaxation;
                node.p[2] *= std::exp(- (C_n / node.m) * dt);
                node.p[0] *= std::exp(- (C_s / node.m) * dt);
                node.p[1] *= std::exp(- (C_s / node.m) * dt);
            }
        }
    };

    if (m_sparse_grid_mode) {
        const size_t num_active = m_active_tiles.size();
        #pragma omp parallel for schedule(static)
        for (size_t t_slot = 0; t_slot < num_active; ++t_slot) {
            const int t_idx = m_active_tiles[t_slot];
            const int tz = t_idx % m_ntz;
            const int ty = (t_idx / m_ntz) % m_nty;
            const int tx = t_idx / (m_ntz * m_nty);
            const int base_i = tx << MPMGridView3D::TILE_SHIFT;
            const int base_j = ty << MPMGridView3D::TILE_SHIFT;
            const int base_k = tz << MPMGridView3D::TILE_SHIFT;
            for (int lx = 0; lx < MPMGridView3D::TILE_DIM; ++lx) {
                const int i = base_i + lx;
                if (i >= m_nx) continue;
                for (int ly = 0; ly < MPMGridView3D::TILE_DIM; ++ly) {
                    const int j = base_j + ly;
                    if (j >= m_ny) continue;
                    for (int lz = 0; lz < MPMGridView3D::TILE_DIM; ++lz) {
                        const int k = base_k + lz;
                        if (k >= m_nz) continue;
                        const size_t node_idx = (t_slot << 9) | (static_cast<size_t>(lx) << 6) | (static_cast<size_t>(ly) << 3) | static_cast<size_t>(lz);
                        processNode(i, j, k, node_idx);
                    }
                }
            }
        }
    } else {
        #pragma omp parallel for collapse(2) schedule(static)
        for (int i = 0; i < m_nx; ++i) {
            for (int j = 0; j < m_ny; ++j) {
                for (int k = 0; k < m_nz; ++k) {
                    const size_t node_idx = (static_cast<size_t>(i) * m_ny + j) * m_nz + k;
                    processNode(i, j, k, node_idx);
                }
            }
        }
    }
}

void MPMSolver3D::updateGridKinematicsBardenhagen(float dt) {
    if (m_num_materials <= 0 || m_mat_fields.empty()) {
        updateGridKinematics(dt);
        return;
    }

    float avg_p_mass = 0.001f;
    if (!m_particles.empty()) avg_p_mass = m_particles[0].m;
    const MPMGridView3D gv = getGridView();

    auto processNode = [&](int i, int j, int k, size_t node_idx) {
        auto& node = m_grid[node_idx];

        // 1. Unconstrained acceleration for each material field
        float m_cm = 0.0f;
        float p_cm[3] = {0.0f, 0.0f, 0.0f};
        int active_count = 0;
        float m_ref = (node.w_sum > 1.0e-20f) ? (node.m / node.w_sum) : std::max(avg_p_mass, 1.0e-12f);
        float m_tol = 1.0e-3f * m_ref;
        int multi_mat_count = 0;
        for (int m = 0; m < m_num_materials; ++m) {
            if (m_mat_fields[m].m[node_idx] > MPMGridNode3D::MIN_MASS) multi_mat_count++;
        }
        const float cell_vol_f = std::max(m_dx * m_dy * m_dz, 1.0e-20f);
        for (int m = 0; m < m_num_materials; ++m) {
            auto& mf = m_mat_fields[m];
            float mat_mass = mf.m[node_idx];
            if (mat_mass > MPMGridNode3D::MIN_MASS) {
                active_count++;
                m_cm += mat_mass;

                // Cache pre-update velocity v_old in dv
                float inv_m = 1.0f / mat_mass;
                mf.dv[0][node_idx] = mf.p[0][node_idx] * inv_m;
                mf.dv[1][node_idx] = mf.p[1][node_idx] * inv_m;
                mf.dv[2][node_idx] = mf.p[2][node_idx] * inv_m;

                float m_tol_mat = m_tol;
                if (multi_mat_count >= 2) {
                    int obj_id = (m < static_cast<int>(m_mat_to_obj.size())) ? m_mat_to_obj[m] : (m + 1);
                    int eff_mat_scheme = (obj_id < static_cast<int>(m_material_tables.size()) && m_material_tables[obj_id].transfer_scheme >= 0)
                        ? m_material_tables[obj_id].transfer_scheme : static_cast<int>(m_transfer_scheme);
                    if (eff_mat_scheme == static_cast<int>(MPMTransferScheme::Standard)) {
                        float rho_m = (obj_id < static_cast<int>(m_material_tables.size()) && m_material_tables[obj_id].density > 1.0e-6f)
                            ? m_material_tables[obj_id].density : 7850.0f;
                        float m_p_mat = std::max(0.125f * rho_m * cell_vol_f, 1.0e-20f);
                        m_tol_mat = std::max(m_tol_mat, 0.05f * m_p_mat);
                    }
                }
                float reg = (mat_mass * mat_mass) / (mat_mass * mat_mass + m_tol_mat * m_tol_mat);

                // Include external force apportioned by mass
                float f_ext_x = (node.m > MPMGridNode3D::MIN_MASS) ? (node.f_ext[0] * (mat_mass / node.m)) : 0.0f;
                float f_ext_y = (node.m > MPMGridNode3D::MIN_MASS) ? (node.f_ext[1] * (mat_mass / node.m)) : 0.0f;
                float f_ext_z = (node.m > MPMGridNode3D::MIN_MASS) ? (node.f_ext[2] * (mat_mass / node.m)) : 0.0f;

                mf.p[0][node_idx] += dt * (reg * mf.f_int[0][node_idx] + f_ext_x);
                mf.p[1][node_idx] += dt * (reg * mf.f_int[1][node_idx] + f_ext_y);
                mf.p[2][node_idx] += dt * (reg * mf.f_int[2][node_idx] + f_ext_z);

                p_cm[0] += mf.p[0][node_idx];
                p_cm[1] += mf.p[1][node_idx];
                p_cm[2] += mf.p[2][node_idx];
            }
        }

        if (active_count == 0 || m_cm <= MPMGridNode3D::MIN_MASS) {
            node.p[0] = 0.0f; node.p[1] = 0.0f; node.p[2] = 0.0f;
            return;
        }

        float inv_m_cm = 1.0f / m_cm;
        float v_cm[3] = {p_cm[0] * inv_m_cm, p_cm[1] * inv_m_cm, p_cm[2] * inv_m_cm};

        // Helper to apply boundary conditions
        auto applyBC = [&](float& vx, float& vy, float& vz, float mass = 0.0f) {
            if (mass <= 1.0e-12f) mass = (m_cm > 1.0e-12f ? m_cm : 1.0f);
            if ((i == 0 && m_bc_x_min == MPMBoundaryCondition3D::Sticky) ||
                (i == m_nx - 1 && m_bc_x_max == MPMBoundaryCondition3D::Sticky)) {
                vx = 0.0f; vy = 0.0f; vz = 0.0f;
            } else if ((i == 0 && m_bc_x_min == MPMBoundaryCondition3D::LysmerDashpot) ||
                       (i == m_nx - 1 && m_bc_x_max == MPMBoundaryCondition3D::LysmerDashpot)) {
                float A_trib = m_dy * m_dz;
                float C_n = A_trib * m_lysmer_params.rho * m_lysmer_params.c_p * m_lysmer_params.normal_relaxation;
                float C_s = A_trib * m_lysmer_params.rho * m_lysmer_params.c_s * m_lysmer_params.shear_relaxation;
                vx *= std::exp(- (C_n / mass) * dt);
                vy *= std::exp(- (C_s / mass) * dt);
                vz *= std::exp(- (C_s / mass) * dt);
            }

            if ((j == 0 && m_bc_y_min == MPMBoundaryCondition3D::Sticky) ||
                (j == m_ny - 1 && m_bc_y_max == MPMBoundaryCondition3D::Sticky)) {
                vx = 0.0f; vy = 0.0f; vz = 0.0f;
            } else if ((j == 0 && m_bc_y_min == MPMBoundaryCondition3D::LysmerDashpot) ||
                       (j == m_ny - 1 && m_bc_y_max == MPMBoundaryCondition3D::LysmerDashpot)) {
                float A_trib = m_dx * m_dz;
                float C_n = A_trib * m_lysmer_params.rho * m_lysmer_params.c_p * m_lysmer_params.normal_relaxation;
                float C_s = A_trib * m_lysmer_params.rho * m_lysmer_params.c_s * m_lysmer_params.shear_relaxation;
                vy *= std::exp(- (C_n / mass) * dt);
                vx *= std::exp(- (C_s / mass) * dt);
                vz *= std::exp(- (C_s / mass) * dt);
            }

            if ((k == 0 && m_bc_z_min == MPMBoundaryCondition3D::Sticky) ||
                (k == m_nz - 1 && m_bc_z_max == MPMBoundaryCondition3D::Sticky)) {
                vx = 0.0f; vy = 0.0f; vz = 0.0f;
            } else if ((k == 0 && m_bc_z_min == MPMBoundaryCondition3D::LysmerDashpot) ||
                       (k == m_nz - 1 && m_bc_z_max == MPMBoundaryCondition3D::LysmerDashpot)) {
                float A_trib = m_dx * m_dy;
                float C_n = A_trib * m_lysmer_params.rho * m_lysmer_params.c_p * m_lysmer_params.normal_relaxation;
                float C_s = A_trib * m_lysmer_params.rho * m_lysmer_params.c_s * m_lysmer_params.shear_relaxation;
                vz *= std::exp(- (C_n / mass) * dt);
                vx *= std::exp(- (C_s / mass) * dt);
                vy *= std::exp(- (C_s / mass) * dt);
            }
        };

        // Identify materials with physical mass presence on this node
        int sig_count = 0;
        float sig_threshold = MPMGridNode3D::MIN_MASS;
        float cell_vol = m_dx * m_dy * m_dz;
        float phi_max1 = 0.0f;
        float phi_max2 = 0.0f;

        for (int m = 0; m < m_num_materials; ++m) {
            auto& mf = m_mat_fields[m];
            float mat_mass = mf.m[node_idx];
            if (mat_mass > sig_threshold) {
                sig_count++;
                int obj_id = (m < static_cast<int>(m_mat_to_obj.size())) ? m_mat_to_obj[m] : (m + 1);
                float rho_m = (obj_id < static_cast<int>(m_material_tables.size()) && m_material_tables[obj_id].density > 1.0f)
                    ? m_material_tables[obj_id].density : 1000.0f;
                float phi_m = mat_mass / std::max(rho_m * cell_vol, 1.0e-20f);
                if (phi_m > phi_max1) {
                    phi_max2 = phi_max1;
                    phi_max1 = phi_m;
                } else if (phi_m > phi_max2) {
                    phi_max2 = phi_m;
                }
            }
        }

        // Scale-isolated Bardenhagen vacuum-gap contact engagement factor
        float phi_total = phi_max1 + phi_max2;
        float beta_fringe = std::clamp((phi_max2 - 0.05f) / 0.05f, 0.0f, 1.0f);
        float beta_core   = std::clamp((phi_total - 0.40f) / 0.15f, 0.0f, 1.0f) *
                            std::clamp((phi_max2 - 0.01f) / 0.02f, 0.0f, 1.0f);
        float beta_contact = std::max(beta_fringe, beta_core);

        bool tie_node = false;
        if (m_num_tied_pairs > 0 && m_num_materials <= 16) {
            unsigned int present_t = 0u;
            for (int m = 0; m < m_num_materials; ++m) if (m_mat_fields[m].m[node_idx] > MPMGridNode3D::MIN_MASS) present_t |= (1u << m);
            for (int m = 0; m < m_num_materials && !tie_node; ++m)
                if ((present_t >> m) & 1u) tie_node = ((m_tie_mask[m] & present_t & ~(1u << m)) != 0u);
        }
        if ((sig_count <= 1 || beta_contact <= 0.0f) && !tie_node) {
            for (int m = 0; m < m_num_materials; ++m) {
                auto& mf = m_mat_fields[m];
                float mat_mass = mf.m[node_idx];
                if (mat_mass > MPMGridNode3D::MIN_MASS) {
                    float inv_m = 1.0f / mat_mass;
                    float vx = mf.p[0][node_idx] * inv_m;
                    float vy = mf.p[1][node_idx] * inv_m;
                    float vz = mf.p[2][node_idx] * inv_m;
                    applyBC(vx, vy, vz);
                    mf.v[0][node_idx] = vx;
                    mf.v[1][node_idx] = vy;
                    mf.v[2][node_idx] = vz;
                    mf.dv[0][node_idx] = vx - mf.dv[0][node_idx];
                    mf.dv[1][node_idx] = vy - mf.dv[1][node_idx];
                    mf.dv[2][node_idx] = vz - mf.dv[2][node_idx];
                } else {
                    mf.v[0][node_idx] = 0.0f;
                    mf.v[1][node_idx] = 0.0f;
                    mf.v[2][node_idx] = 0.0f;
                    mf.dv[0][node_idx] = 0.0f;
                    mf.dv[1][node_idx] = 0.0f;
                    mf.dv[2][node_idx] = 0.0f;
                }
            }
            float p0 = p_cm[0], p1 = p_cm[1], p2 = p_cm[2];
            applyBC(p0, p1, p2);
            node.p[0] = p0; node.p[1] = p1; node.p[2] = p2;
            return;
        }

        // 26-point isotropic 3D Sobel/Kumar gradient (face=16, edge=4, corner=1; axial sum=72)
        const float inv_72dx = 1.0f / (72.0f * m_dx);
        const float inv_72dy = 1.0f / (72.0f * m_dy);
        const float inv_72dz = 1.0f / (72.0f * m_dz);
        float G_weighted_total[3] = {0.0f, 0.0f, 0.0f};
        float G_unit_sum[3] = {0.0f, 0.0f, 0.0f};

        size_t nb_idx[3][3][3];
        for (int di = -1; di <= 1; ++di) {
            for (int dj = -1; dj <= 1; ++dj) {
                for (int dk = -1; dk <= 1; ++dk) {
                    int ni = i + di, nj = j + dj, nk = k + dk;
                    if (di == 0 && dj == 0 && dk == 0) {
                        nb_idx[1][1][1] = node_idx;
                    } else if (ni >= 0 && ni < m_nx && nj >= 0 && nj < m_ny && nk >= 0 && nk < m_nz) {
                        const long long s_ll = gv.slotIndex(ni, nj, nk);
                        nb_idx[di + 1][dj + 1][dk + 1] = (s_ll >= 0) ? static_cast<size_t>(s_ll) : node_idx;
                    } else {
                        nb_idx[di + 1][dj + 1][dk + 1] = node_idx;
                    }
                }
            }
        }

        auto compute_iso_grad = [&](const auto& mf_ref, float& gx, float& gy, float& gz) {
            constexpr float w_iso[4] = {0.0f, 16.0f, 4.0f, 1.0f};
            float sx = 0.0f, sy = 0.0f, sz = 0.0f;
            for (int di = -1; di <= 1; ++di) {
                for (int dj = -1; dj <= 1; ++dj) {
                    for (int dk = -1; dk <= 1; ++dk) {
                        const int L1 = std::abs(di) + std::abs(dj) + std::abs(dk);
                        if (L1 == 0) continue;
                        const float wm = w_iso[L1] * mf_ref.m[nb_idx[di + 1][dj + 1][dk + 1]];
                        sx -= static_cast<float>(di) * wm;
                        sy -= static_cast<float>(dj) * wm;
                        sz -= static_cast<float>(dk) * wm;
                    }
                }
            }
            gx = sx * inv_72dx;
            gy = sy * inv_72dy;
            gz = sz * inv_72dz;
        };

        for (int m = 0; m < m_num_materials; ++m) {
            auto& mf = m_mat_fields[m];
            float mat_mass = mf.m[node_idx];
            if (mat_mass > sig_threshold) {
                float gm_x, gm_y, gm_z;
                compute_iso_grad(mf, gm_x, gm_y, gm_z);

                float gm_len = std::sqrt(gm_x * gm_x + gm_y * gm_y + gm_z * gm_z);
                if (gm_len > 1.0e-20f) {
                    float inv_gm = 1.0f / gm_len;
                    float gh_x = gm_x * inv_gm;
                    float gh_y = gm_y * inv_gm;
                    float gh_z = gm_z * inv_gm;
                    G_weighted_total[0] += mat_mass * gh_x;
                    G_weighted_total[1] += mat_mass * gh_y;
                    G_weighted_total[2] += mat_mass * gh_z;
                    G_unit_sum[0] += gh_x;
                    G_unit_sum[1] += gh_y;
                    G_unit_sum[2] += gh_z;
                }
            }
        }

        float mu = m_dem_friction;
        float rest = std::clamp(m_dem_restitution, 0.0f, 1.0f);
        float grad_thresh = 1.0e-4f;
        bool any_fluid_node = (node.m_energetic > 0.05f * m_cm) || (node.m_solid < 0.5f * m_cm);
        float alpha_weld = 0.0f;
        if (m_enable_impact_welding && !any_fluid_node &&
            (node.pressure > 0.0f || (node.t_star > 0.35f && node.plastic_strain > 0.15f))) {
            float E_rel_avail = 0.0f;
            for (int m = 0; m < m_num_materials; ++m) {
                float mat_mass = m_mat_fields[m].m[node_idx];
                if (mat_mass > MPMGridNode3D::MIN_MASS) {
                    float inv_m = 1.0f / mat_mass;
                    float dvx = m_mat_fields[m].p[0][node_idx] * inv_m - v_cm[0];
                    float dvy = m_mat_fields[m].p[1][node_idx] * inv_m - v_cm[1];
                    float dvz = m_mat_fields[m].p[2][node_idx] * inv_m - v_cm[2];
                    E_rel_avail += 0.5f * mat_mass * (dvx * dvx + dvy * dvy + dvz * dvz);
                }
            }
            float t_star_flash = (m_cm > MPMGridNode3D::MIN_MASS && (node.t_star > 0.02f || node.plastic_strain > 0.01f))
                ? ((E_rel_avail / m_cm) / (400.0f * 1000.0f))
                : 0.0f;
            float t_star_eff = node.t_star + t_star_flash;
            float w_thermal = std::clamp((t_star_eff - 0.05f) / 0.35f, 0.0f, 1.0f);
            float w_plastic = std::clamp((node.plastic_strain - 0.005f) / 0.05f, 0.0f, 1.0f);
            float weld_fill = std::clamp((phi_max1 - 0.05f) / 0.10f, 0.0f, 1.0f);
            alpha_weld = beta_contact * w_thermal * w_plastic * weld_fill;
        }
        if (tie_node) {
            const float tie_eps = 1.0e5f * 1.1920929e-7f;
            const float eff_rest_tie = rest * (1.0f - alpha_weld);
            unsigned int present = 0u;
            float f_mass[16], f_v[16][3], f_gm[16][3], f_gh[16][3];
            for (int m = 0; m < m_num_materials; ++m) {
                auto& mf = m_mat_fields[m];
                f_mass[m] = 0.0f;
                for (int d = 0; d < 3; ++d) { f_v[m][d] = 0.0f; f_gm[m][d] = 0.0f; f_gh[m][d] = 0.0f; }
                if (!(mf.m[node_idx] > MPMGridNode3D::MIN_MASS)) continue;
                present |= (1u << m);
                f_mass[m] = mf.m[node_idx];
                const float inv_mm = 1.0f / f_mass[m];
                for (int d = 0; d < 3; ++d) f_v[m][d] = mf.p[d][node_idx] * inv_mm;
                compute_iso_grad(mf, f_gm[m][0], f_gm[m][1], f_gm[m][2]);
                const float gl = std::sqrt(f_gm[m][0] * f_gm[m][0] + f_gm[m][1] * f_gm[m][1] + f_gm[m][2] * f_gm[m][2]);
                if (gl > 1.0e-20f) for (int d = 0; d < 3; ++d) f_gh[m][d] = f_gm[m][d] / gl;
            }
            int parent[16];
            for (int m = 0; m < 16; ++m) parent[m] = m;
            auto find_root = [&](int a) { while (parent[a] != a) { parent[a] = parent[parent[a]]; a = parent[a]; } return a; };
            for (int a = 0; a < m_num_materials; ++a) {
                if (!((present >> a) & 1u)) continue;
                for (int b = a + 1; b < m_num_materials; ++b) {
                    if (!((present >> b) & 1u)) continue;
                    if (!((m_tie_mask[a] >> b) & 1u)) continue;
                    const float nx_ = f_gh[a][0] - f_gh[b][0], ny_ = f_gh[a][1] - f_gh[b][1], nz_ = f_gh[a][2] - f_gh[b][2];
                    const float nl = std::sqrt(nx_ * nx_ + ny_ * ny_ + nz_ * nz_);
                    bool active = true;
                    if (nl > 1.0e-4f) {
                        const float sep_rate = ((f_v[a][0] - f_v[b][0]) * nx_ + (f_v[a][1] - f_v[b][1]) * ny_ + (f_v[a][2] - f_v[b][2]) * nz_) / nl;
                        const float va_mag = std::sqrt(f_v[a][0] * f_v[a][0] + f_v[a][1] * f_v[a][1] + f_v[a][2] * f_v[a][2]);
                        const float vb_mag = std::sqrt(f_v[b][0] * f_v[b][0] + f_v[b][1] * f_v[b][1] + f_v[b][2] * f_v[b][2]);
                        active = (sep_rate >= -tie_eps * std::max(va_mag, vb_mag));
                    }
                    if (active) {
                        const int ra = find_root(a), rb = find_root(b);
                        if (ra != rb) { if (ra < rb) parent[rb] = ra; else parent[ra] = rb; }
                    }
                }
            }
            float c_mass[16], c_p[16][3], c_gm[16][3], c_v[16][3], c_gh[16][3];
            for (int r = 0; r < 16; ++r) {
                c_mass[r] = 0.0f;
                for (int d = 0; d < 3; ++d) { c_p[r][d] = 0.0f; c_gm[r][d] = 0.0f; c_v[r][d] = 0.0f; c_gh[r][d] = 0.0f; }
            }
            for (int m = 0; m < m_num_materials; ++m) {
                if (!((present >> m) & 1u)) continue;
                const int r = find_root(m);
                c_mass[r] += f_mass[m];
                for (int d = 0; d < 3; ++d) { c_p[r][d] += f_mass[m] * f_v[m][d]; c_gm[r][d] += f_gm[m][d]; }
            }
            int n_cl = 0;
            float Gw_tot[3] = {0.0f, 0.0f, 0.0f}, G_unit[3] = {0.0f, 0.0f, 0.0f};
            for (int r = 0; r < m_num_materials; ++r) {
                if (c_mass[r] <= 1.0e-20f) continue;
                n_cl++;
                const float inv_c = 1.0f / c_mass[r];
                for (int d = 0; d < 3; ++d) c_v[r][d] = c_p[r][d] * inv_c;
                const float gl = std::sqrt(c_gm[r][0] * c_gm[r][0] + c_gm[r][1] * c_gm[r][1] + c_gm[r][2] * c_gm[r][2]);
                if (gl > 1.0e-20f) {
                    for (int d = 0; d < 3; ++d) { c_gh[r][d] = c_gm[r][d] / gl; Gw_tot[d] += c_mass[r] * c_gh[r][d]; G_unit[d] += c_gh[r][d]; }
                }
            }
            float c_corr[16][3];
            for (int r = 0; r < m_num_materials; ++r) {
                for (int d = 0; d < 3; ++d) c_corr[r][d] = c_v[r][d];
                if (c_mass[r] <= 1.0e-20f || n_cl <= 1) continue;
                const float eff_fr = any_fluid_node ? 0.0f : mu;
                const float m_other_c = m_cm - c_mass[r];
                float G_c[3];
                if (m_other_c > 1.0e-20f) {
                    const float inv_o = 1.0f / m_other_c;
                    for (int d = 0; d < 3; ++d) G_c[d] = c_gh[r][d] - (Gw_tot[d] - c_mass[r] * c_gh[r][d]) * inv_o;
                } else {
                    const float inv_other = 1.0f / static_cast<float>(n_cl - 1);
                    const float factor_self = static_cast<float>(n_cl) * inv_other;
                    for (int d = 0; d < 3; ++d) G_c[d] = factor_self * c_gh[r][d] - inv_other * G_unit[d];
                }
                const float glen = std::sqrt(G_c[0] * G_c[0] + G_c[1] * G_c[1] + G_c[2] * G_c[2]);
                if (glen > grad_thresh) {
                    const float inv_g = 1.0f / glen;
                    const float n[3] = {G_c[0] * inv_g, G_c[1] * inv_g, G_c[2] * inv_g};
                    const float v_rel[3] = {c_v[r][0] - v_cm[0], c_v[r][1] - v_cm[1], c_v[r][2] - v_cm[2]};
                    const float v_approach = v_rel[0] * n[0] + v_rel[1] * n[1] + v_rel[2] * n[2];
                    if (v_approach > 0.0f && beta_contact > 0.0f) {
                        const float v_cm_n = v_cm[0] * n[0] + v_cm[1] * n[1] + v_cm[2] * n[2];
                        const float v_norm = v_cm_n - eff_rest_tie * v_approach;
                        const float v_star_n = c_v[r][0] * n[0] + c_v[r][1] * n[1] + c_v[r][2] * n[2];
                        float v_tang[3], v_cm_tang[3], v_slip[3];
                        for (int d = 0; d < 3; ++d) { v_tang[d] = c_v[r][d] - v_star_n * n[d]; v_cm_tang[d] = v_cm[d] - v_cm_n * n[d]; v_slip[d] = v_tang[d] - v_cm_tang[d]; }
                        const float slip_speed = std::sqrt(v_slip[0] * v_slip[0] + v_slip[1] * v_slip[1] + v_slip[2] * v_slip[2]);
                        const float max_friction_dv = eff_fr * v_approach;
                        float v_tang_corr[3];
                        if (slip_speed <= max_friction_dv || slip_speed < 1.0e-7f) {
                            for (int d = 0; d < 3; ++d) v_tang_corr[d] = v_cm_tang[d];
                        } else {
                            const float factor = (eff_fr > 0.0f) ? (1.0f - max_friction_dv / slip_speed) : 1.0f;
                            for (int d = 0; d < 3; ++d) v_tang_corr[d] = v_cm_tang[d] + factor * v_slip[d];
                        }
                        if (alpha_weld > 0.0f)
                            for (int d = 0; d < 3; ++d) v_tang_corr[d] = (1.0f - alpha_weld) * v_tang_corr[d] + alpha_weld * v_cm_tang[d];
                        for (int d = 0; d < 3; ++d) {
                            const float v_bard = v_norm * n[d] + v_tang_corr[d];
                            c_corr[r][d] = c_v[r][d] + beta_contact * (v_bard - c_v[r][d]);
                        }
                    }
                    if (alpha_weld > 0.0f)
                        for (int d = 0; d < 3; ++d) c_corr[r][d] += alpha_weld * (v_cm[d] - c_corr[r][d]);
                } else if (beta_contact > 0.0f) {
                    for (int d = 0; d < 3; ++d) c_corr[r][d] = c_v[r][d] + beta_contact * (v_cm[d] - c_v[r][d]);
                    if (alpha_weld > 0.0f)
                        for (int d = 0; d < 3; ++d) c_corr[r][d] += alpha_weld * (v_cm[d] - c_corr[r][d]);
                }
            }
            if (n_cl >= 2) {
                double R_cl[3] = {0.0, 0.0, 0.0};
                double m_cl_d = 0.0;
                for (int r = 0; r < m_num_materials; ++r) {
                    if (c_mass[r] <= 1.0e-20f) continue;
                    const double md = static_cast<double>(c_mass[r]);
                    m_cl_d += md;
                    for (int d = 0; d < 3; ++d)
                        R_cl[d] += md * (static_cast<double>(c_corr[r][d]) - static_cast<double>(c_v[r][d]));
                }
                if (m_cl_d > 1.0e-20 && (R_cl[0] != 0.0 || R_cl[1] != 0.0 || R_cl[2] != 0.0)) {
                    const float dv_shift[3] = {
                        static_cast<float>(R_cl[0] / m_cl_d),
                        static_cast<float>(R_cl[1] / m_cl_d),
                        static_cast<float>(R_cl[2] / m_cl_d)
                    };
                    for (int r = 0; r < m_num_materials; ++r) {
                        if (c_mass[r] <= 1.0e-20f) continue;
                        for (int d = 0; d < 3; ++d) c_corr[r][d] -= dv_shift[d];
                    }
                }
            }
            float E_fric_tie = 0.0f;
            for (int m = 0; m < m_num_materials; ++m) {
                auto& mf = m_mat_fields[m];
                if (!((present >> m) & 1u)) {
                    for (int d = 0; d < 3; ++d) { mf.v[d][node_idx] = 0.0f; mf.dv[d][node_idx] = 0.0f; }
                    continue;
                }
                const int r = find_root(m);
                float vc[3] = {c_corr[r][0], c_corr[r][1], c_corr[r][2]};
                if (m_enable_frictional_heating && n_cl > 1) {
                    float b = 0.0f, a_ = 0.0f;
                    for (int d = 0; d < 3; ++d) { b += (f_v[m][d] - v_cm[d]) * (f_v[m][d] - v_cm[d]); a_ += (vc[d] - v_cm[d]) * (vc[d] - v_cm[d]); }
                    if (b > a_) E_fric_tie += 0.5f * f_mass[m] * (b - a_);
                }
                applyBC(vc[0], vc[1], vc[2]);
                for (int d = 0; d < 3; ++d) { mf.v[d][node_idx] = vc[d]; mf.dv[d][node_idx] = vc[d] - mf.dv[d][node_idx]; }
            }
            if (m_enable_frictional_heating && E_fric_tie > 0.0f && node.m > MPMGridNode3D::MIN_MASS) node.q_fric = E_fric_tie / node.m;
            float tp0 = p_cm[0], tp1 = p_cm[1], tp2 = p_cm[2];
            applyBC(tp0, tp1, tp2);
            node.p[0] = tp0; node.p[1] = tp1; node.p[2] = tp2;
            return;
        }
        float eff_rest = rest * (1.0f - alpha_weld);
        float E_fric_node = 0.0f;
        float pf_mass[16], pf_vstar[16][3], pf_vcorr[16][3];
        for (int m = 0; m < 16; ++m) {
            pf_mass[m] = 0.0f;
            pf_vstar[m][0] = pf_vstar[m][1] = pf_vstar[m][2] = 0.0f;
            pf_vcorr[m][0] = pf_vcorr[m][1] = pf_vcorr[m][2] = 0.0f;
        }

        for (int m = 0; m < m_num_materials; ++m) {
            auto& mf = m_mat_fields[m];
            float mat_mass = mf.m[node_idx];
            if (mat_mass <= MPMGridNode3D::MIN_MASS) {
                continue;
            }

            // Fluid/gas materials experience zero Coulomb friction along boundaries
            float eff_friction = mu;
            int obj_id = (m < static_cast<int>(m_mat_to_obj.size())) ? m_mat_to_obj[m] : (m + 1);
            if (obj_id < static_cast<int>(m_material_tables.size())) {
                auto m_model = m_material_tables[obj_id].material_model;
                if (m_model == MPMMaterialModel::CRESTReactiveBurn ||
                    m_model == MPMMaterialModel::JWLProgrammedBurn ||
                    m_model == MPMMaterialModel::LeeTarverIgnitionGrowth) {
                    eff_friction = 0.0f;
                }
            }

            float inv_m = 1.0f / mat_mass;
            float v_star[3] = {mf.p[0][node_idx] * inv_m,
                               mf.p[1][node_idx] * inv_m,
                               mf.p[2][node_idx] * inv_m};

            float v_corr[3] = {v_star[0], v_star[1], v_star[2]};

            if (mat_mass >= sig_threshold) {
                float gm_x, gm_y, gm_z;
                compute_iso_grad(mf, gm_x, gm_y, gm_z);

                float gm_len = std::sqrt(gm_x * gm_x + gm_y * gm_y + gm_z * gm_z);
                float inv_gm = (gm_len > 1.0e-20f) ? (1.0f / gm_len) : 0.0f;
                float g_hat[3] = {
                    gm_x * inv_gm,
                    gm_y * inv_gm,
                    gm_z * inv_gm
                };
                float m_other = m_cm - mat_mass;
                float G_m[3];
                if (m_other > 1.0e-20f) {
                    float inv_m_other = 1.0f / m_other;
                    G_m[0] = g_hat[0] - (G_weighted_total[0] - mat_mass * g_hat[0]) * inv_m_other;
                    G_m[1] = g_hat[1] - (G_weighted_total[1] - mat_mass * g_hat[1]) * inv_m_other;
                    G_m[2] = g_hat[2] - (G_weighted_total[2] - mat_mass * g_hat[2]) * inv_m_other;
                } else {
                    float inv_other = 1.0f / static_cast<float>(sig_count - 1);
                    float factor_self = static_cast<float>(sig_count) * inv_other;
                    G_m[0] = factor_self * g_hat[0] - inv_other * G_unit_sum[0];
                    G_m[1] = factor_self * g_hat[1] - inv_other * G_unit_sum[1];
                    G_m[2] = factor_self * g_hat[2] - inv_other * G_unit_sum[2];
                }
                float g_len = std::sqrt(G_m[0] * G_m[0] + G_m[1] * G_m[1] + G_m[2] * G_m[2]);

                if (g_len > grad_thresh) {
                    float inv_g = 1.0f / g_len;
                    float n[3] = {G_m[0] * inv_g, G_m[1] * inv_g, G_m[2] * inv_g};

                    float v_rel[3] = {v_star[0] - v_cm[0],
                                      v_star[1] - v_cm[1],
                                      v_star[2] - v_cm[2]};
                    float v_approach = v_rel[0] * n[0] + v_rel[1] * n[1] + v_rel[2] * n[2];

                    if (v_approach > 0.0f) {
                        float v_cm_n = v_cm[0] * n[0] + v_cm[1] * n[1] + v_cm[2] * n[2];
                        float v_norm = v_cm_n - eff_rest * v_approach;

                        float v_star_n = v_star[0] * n[0] + v_star[1] * n[1] + v_star[2] * n[2];
                        float v_tang[3] = {v_star[0] - v_star_n * n[0],
                                           v_star[1] - v_star_n * n[1],
                                           v_star[2] - v_star_n * n[2]};
                        float v_cm_tang[3] = {v_cm[0] - v_cm_n * n[0],
                                              v_cm[1] - v_cm_n * n[1],
                                              v_cm[2] - v_cm_n * n[2]};

                        float v_slip[3] = {v_tang[0] - v_cm_tang[0],
                                           v_tang[1] - v_cm_tang[1],
                                           v_tang[2] - v_cm_tang[2]};
                        float slip_speed = std::sqrt(v_slip[0] * v_slip[0] + v_slip[1] * v_slip[1] + v_slip[2] * v_slip[2]);

                        float max_friction_dv = eff_friction * v_approach;
                        float v_tang_corr[3];
                        float slip_speed_post = 0.0f;
                        if (slip_speed <= max_friction_dv || slip_speed < 1.0e-7f) {
                            v_tang_corr[0] = v_cm_tang[0];
                            v_tang_corr[1] = v_cm_tang[1];
                            v_tang_corr[2] = v_cm_tang[2];
                            slip_speed_post = 0.0f;
                        } else {
                            float factor = (eff_friction > 0.0f) ? (1.0f - max_friction_dv / slip_speed) : 1.0f;
                            v_tang_corr[0] = v_cm_tang[0] + factor * v_slip[0];
                            v_tang_corr[1] = v_cm_tang[1] + factor * v_slip[1];
                            v_tang_corr[2] = v_cm_tang[2] + factor * v_slip[2];
                            slip_speed_post = factor * slip_speed;
                        }

                        float v_col[3] = {
                            v_norm * n[0] + v_tang_corr[0],
                            v_norm * n[1] + v_tang_corr[1],
                            v_norm * n[2] + v_tang_corr[2]
                        };
                        v_corr[0] = v_star[0] + beta_contact * (v_col[0] - v_star[0]);
                        v_corr[1] = v_star[1] + beta_contact * (v_col[1] - v_star[1]);
                        v_corr[2] = v_star[2] + beta_contact * (v_col[2] - v_star[2]);

                        if (m_enable_frictional_heating) {
                            float eff_slip_post = (1.0f - beta_contact) * slip_speed + beta_contact * slip_speed_post;
                            float dE_tang = 0.5f * mat_mass * std::max(0.0f, slip_speed * slip_speed - eff_slip_post * eff_slip_post);
                            float eff_rest_b = (1.0f - beta_contact) + beta_contact * eff_rest;
                            float dE_norm = 0.5f * mat_mass * (1.0f - eff_rest_b * eff_rest_b) * (v_approach * v_approach);
                            E_fric_node += dE_tang + dE_norm;
                        }
                    }

                    if (alpha_weld > 0.0f) {
                        if (m_enable_frictional_heating) {
                            float dvx = v_corr[0] - v_cm[0];
                            float dvy = v_corr[1] - v_cm[1];
                            float dvz = v_corr[2] - v_cm[2];
                            float dv2 = dvx * dvx + dvy * dvy + dvz * dvz;
                            float one_m_a = 1.0f - alpha_weld;
                            E_fric_node += 0.5f * mat_mass * (1.0f - one_m_a * one_m_a) * dv2;
                        }
                        v_corr[0] += alpha_weld * (v_cm[0] - v_corr[0]);
                        v_corr[1] += alpha_weld * (v_cm[1] - v_corr[1]);
                        v_corr[2] += alpha_weld * (v_cm[2] - v_corr[2]);
                    }
                } else {
                    v_corr[0] = v_star[0] + beta_contact * (v_cm[0] - v_star[0]);
                    v_corr[1] = v_star[1] + beta_contact * (v_cm[1] - v_star[1]);
                    v_corr[2] = v_star[2] + beta_contact * (v_cm[2] - v_star[2]);
                }
            }

            if (m < 16) {
                pf_mass[m] = mat_mass;
                pf_vstar[m][0] = v_star[0]; pf_vstar[m][1] = v_star[1]; pf_vstar[m][2] = v_star[2];
                pf_vcorr[m][0] = v_corr[0]; pf_vcorr[m][1] = v_corr[1]; pf_vcorr[m][2] = v_corr[2];
            } else {
                applyBC(v_corr[0], v_corr[1], v_corr[2]);
                mf.v[0][node_idx] = v_corr[0];
                mf.v[1][node_idx] = v_corr[1];
                mf.v[2][node_idx] = v_corr[2];
                mf.dv[0][node_idx] = v_corr[0] - mf.dv[0][node_idx];
                mf.dv[1][node_idx] = v_corr[1] - mf.dv[1][node_idx];
                mf.dv[2][node_idx] = v_corr[2] - mf.dv[2][node_idx];
            }
        }

        if (sig_count >= 2 && m_num_materials <= 16) {
            double R_pf[3] = {0.0, 0.0, 0.0};
            double m_pf_d = 0.0;
            for (int m = 0; m < m_num_materials; ++m) {
                if (pf_mass[m] <= MPMGridNode3D::MIN_MASS) continue;
                const double md = static_cast<double>(pf_mass[m]);
                m_pf_d += md;
                for (int d = 0; d < 3; ++d)
                    R_pf[d] += md * (static_cast<double>(pf_vcorr[m][d]) - static_cast<double>(pf_vstar[m][d]));
            }
            if (m_pf_d > 1.0e-20 && (R_pf[0] != 0.0 || R_pf[1] != 0.0 || R_pf[2] != 0.0)) {
                const float dv_shift[3] = {
                    static_cast<float>(R_pf[0] / m_pf_d),
                    static_cast<float>(R_pf[1] / m_pf_d),
                    static_cast<float>(R_pf[2] / m_pf_d)
                };
                for (int m = 0; m < m_num_materials; ++m) {
                    if (pf_mass[m] <= MPMGridNode3D::MIN_MASS) continue;
                    for (int d = 0; d < 3; ++d) pf_vcorr[m][d] -= dv_shift[d];
                }
            }
        }

        for (int m = 0; m < m_num_materials && m < 16; ++m) {
            auto& mf = m_mat_fields[m];
            if (pf_mass[m] <= MPMGridNode3D::MIN_MASS) {
                mf.v[0][node_idx] = 0.0f;
                mf.v[1][node_idx] = 0.0f;
                mf.v[2][node_idx] = 0.0f;
                mf.dv[0][node_idx] = 0.0f;
                mf.dv[1][node_idx] = 0.0f;
                mf.dv[2][node_idx] = 0.0f;
                continue;
            }
            float vc[3] = {pf_vcorr[m][0], pf_vcorr[m][1], pf_vcorr[m][2]};
            applyBC(vc[0], vc[1], vc[2]);
            mf.v[0][node_idx] = vc[0];
            mf.v[1][node_idx] = vc[1];
            mf.v[2][node_idx] = vc[2];
            mf.dv[0][node_idx] = vc[0] - mf.dv[0][node_idx];
            mf.dv[1][node_idx] = vc[1] - mf.dv[1][node_idx];
            mf.dv[2][node_idx] = vc[2] - mf.dv[2][node_idx];
        }

        if (m_enable_frictional_heating && node.m > MPMGridNode3D::MIN_MASS && E_fric_node > 0.0f) {
            node.q_fric = E_fric_node / node.m;
        }

        float p0 = p_cm[0], p1 = p_cm[1], p2 = p_cm[2];
        applyBC(p0, p1, p2);
        node.p[0] = p0;
        node.p[1] = p1;
        node.p[2] = p2;
    };

    if (m_sparse_grid_mode) {
        const size_t num_active = m_active_tiles.size();
        #pragma omp parallel for schedule(static)
        for (size_t t_slot = 0; t_slot < num_active; ++t_slot) {
            const int t_idx = m_active_tiles[t_slot];
            const int tz = t_idx % m_ntz;
            const int ty = (t_idx / m_ntz) % m_nty;
            const int tx = t_idx / (m_ntz * m_nty);
            const int base_i = tx << MPMGridView3D::TILE_SHIFT;
            const int base_j = ty << MPMGridView3D::TILE_SHIFT;
            const int base_k = tz << MPMGridView3D::TILE_SHIFT;
            for (int lx = 0; lx < MPMGridView3D::TILE_DIM; ++lx) {
                const int i = base_i + lx;
                if (i >= m_nx) continue;
                for (int ly = 0; ly < MPMGridView3D::TILE_DIM; ++ly) {
                    const int j = base_j + ly;
                    if (j >= m_ny) continue;
                    for (int lz = 0; lz < MPMGridView3D::TILE_DIM; ++lz) {
                        const int k = base_k + lz;
                        if (k >= m_nz) continue;
                        const size_t node_idx = (t_slot << 9) | (static_cast<size_t>(lx) << 6) | (static_cast<size_t>(ly) << 3) | static_cast<size_t>(lz);
                        processNode(i, j, k, node_idx);
                    }
                }
            }
        }
    } else {
        #pragma omp parallel for collapse(2) schedule(static)
        for (int i = 0; i < m_nx; ++i) {
            for (int j = 0; j < m_ny; ++j) {
                for (int k = 0; k < m_nz; ++k) {
                    const size_t node_idx = (static_cast<size_t>(i) * m_ny + j) * m_nz + k;
                    processNode(i, j, k, node_idx);
                }
            }
        }
    }
}

MPMSolver3D::MPMGatheredKinematics3D MPMSolver3D::gatherParticleKinematics(const MPMParticle3D& p, float dt) const {
    MPMGatheredKinematics3D kin;
    int p_mat = std::clamp(p.material_id, 0, std::max(0, m_num_materials - 1));
    bool is_multi_mat = (m_contact_method == MPMContactMethod::MultiVelocityBardenhagen && !m_mat_fields.empty());
    float px = p.x[0] - m_xmin;
    float py = p.x[1] - m_ymin;
    float pz = p.x[2] - m_zmin;

    int base_i = static_cast<int>(std::floor(px / m_dx));
    int base_j = static_cast<int>(std::floor(py / m_dy));
    int base_k = static_cast<int>(std::floor(pz / m_dz));

    float v_pic_x = 0.0f; float v_pic_y = 0.0f; float v_pic_z = 0.0f;
    float v_grad_x = 0.0f; float v_grad_y = 0.0f; float v_grad_z = 0.0f;
    float delta_v_grid_x = 0.0f; float delta_v_grid_y = 0.0f; float delta_v_grid_z = 0.0f;
    float weight_sum = 0.0f;
    float weight_grad_sum = 0.0f;
    float ep_grid = 0.0f;
    float q_fric_grid = 0.0f;
    float t_interp_grid = 0.0f;
    float dt_cond_grid = 0.0f;
    float sum_wd_x = 0.0f, sum_wd_y = 0.0f, sum_wd_z = 0.0f;
    float sum_wxx = 0.0f, sum_wxy = 0.0f, sum_wxz = 0.0f;
    float sum_wyy = 0.0f, sum_wyz = 0.0f, sum_wzz = 0.0f;
    float sum_b_grad_x = 0.0f, sum_b_grad_y = 0.0f, sum_b_grad_z = 0.0f;
    float sum_l_grad_x = 0.0f, sum_l_grad_y = 0.0f, sum_l_grad_z = 0.0f;
    float A_mat[3][3] = {{0,0,0},{0,0,0},{0,0,0}};
    float geom_delta_x = 0.0f, geom_delta_y = 0.0f, geom_delta_z = 0.0f;
    bool truncated_open_bc = false;
    float w_min_stencil = 1.0f;

    const MPMGridView3D gv = getGridView();
    const auto& p_mat_table = getMaterialTable(p.object_id);
    int eff_scheme = (p.transfer_scheme >= 0) ? p.transfer_scheme : ((p_mat_table.transfer_scheme >= 0) ? p_mat_table.transfer_scheme : static_cast<int>(m_transfer_scheme));
    if (eff_scheme == static_cast<int>(MPMTransferScheme::RadialMLS)) {
        const float inv_dx = 1.0f / m_dx, inv_dy = 1.0f / m_dy, inv_dz = 1.0f / m_dz;

        float local_w_sum = 0.0f;
        float sum_wx = 0.0f, sum_wy = 0.0f, sum_wz = 0.0f;
        float r_wxx = 0.0f, r_wxy = 0.0f, r_wxz = 0.0f;
        float r_wyy = 0.0f, r_wyz = 0.0f, r_wzz = 0.0f;

        for (int offset_i = -2; offset_i <= 2; ++offset_i) {
            int raw_i = base_i + offset_i;
            int i = raw_i;
            float sign_x = 1.0f;
            if (!resolve_ghost_node_3d(i, sign_x, m_nx, m_bc_x_min, m_bc_x_max)) { truncated_open_bc = true; continue; }
            float node_x = (static_cast<float>(raw_i) + 0.5f) * m_dx;

            for (int offset_j = -2; offset_j <= 2; ++offset_j) {
                int raw_j = base_j + offset_j;
                int j = raw_j;
                float sign_y = 1.0f;
                if (!resolve_ghost_node_3d(j, sign_y, m_ny, m_bc_y_min, m_bc_y_max)) { truncated_open_bc = true; continue; }
                float node_y = (static_cast<float>(raw_j) + 0.5f) * m_dy;

                for (int offset_k = -2; offset_k <= 2; ++offset_k) {
                    int raw_k = base_k + offset_k;
                    int k = raw_k;
                    float sign_z = 1.0f;
                    if (!resolve_ghost_node_3d(k, sign_z, m_nz, m_bc_z_min, m_bc_z_max)) { truncated_open_bc = true; continue; }
                    float node_z = (static_cast<float>(raw_k) + 0.5f) * m_dz;

                    float dist_x = node_x - px;
                    float dist_y = node_y - py;
                    float dist_z = node_z - pz;
                    float rxn = dist_x * inv_dx, ryn = dist_y * inv_dy, rzn = dist_z * inv_dz;
                    float r_norm = std::sqrt(rxn * rxn + ryn * ryn + rzn * rzn);
                    if (r_norm >= 2.0f) continue;

                    float w = evalWendland_C2(r_norm, 2.0f);
                    if (w < 1.0e-7f) continue;

                    local_w_sum += w;
                    sum_wx += w * dist_x; sum_wy += w * dist_y; sum_wz += w * dist_z;
                    r_wxx += w * dist_x * dist_x; r_wxy += w * dist_x * dist_y; r_wxz += w * dist_x * dist_z;
                    r_wyy += w * dist_y * dist_y; r_wyz += w * dist_y * dist_z; r_wzz += w * dist_z * dist_z;
                }
            }
        }

        if (local_w_sum > 1.0e-7f) {
            float inv_w_sum = 1.0f / local_w_sum;
            float delta_x = sum_wx * inv_w_sum;
            float delta_y = sum_wy * inv_w_sum;
            float delta_z = sum_wz * inv_w_sum;
            geom_delta_x = delta_x;
            geom_delta_y = delta_y;
            geom_delta_z = delta_z;
            float xc = px + delta_x;
            float yc = py + delta_y;
            float zc = pz + delta_z;

            float D[3][3];
            D[0][0] = r_wxx * inv_w_sum - delta_x * delta_x;
            D[0][1] = r_wxy * inv_w_sum - delta_x * delta_y;
            D[0][2] = r_wxz * inv_w_sum - delta_x * delta_z;
            D[1][0] = D[0][1];
            D[1][1] = r_wyy * inv_w_sum - delta_y * delta_y;
            D[1][2] = r_wyz * inv_w_sum - delta_y * delta_z;
            D[2][0] = D[0][2];
            D[2][1] = D[1][2];
            D[2][2] = r_wzz * inv_w_sum - delta_z * delta_z;

            float Dn[3][3] = {
                {D[0][0] * inv_dx * inv_dx, D[0][1] * inv_dx * inv_dy, D[0][2] * inv_dx * inv_dz},
                {D[1][0] * inv_dy * inv_dx, D[1][1] * inv_dy * inv_dy, D[1][2] * inv_dy * inv_dz},
                {D[2][0] * inv_dz * inv_dx, D[2][1] * inv_dz * inv_dy, D[2][2] * inv_dz * inv_dz}
            };
            float det_norm = Dn[0][0] * (Dn[1][1] * Dn[2][2] - Dn[1][2] * Dn[2][1]) -
                             Dn[0][1] * (Dn[1][0] * Dn[2][2] - Dn[1][2] * Dn[2][0]) +
                             Dn[0][2] * (Dn[1][0] * Dn[2][1] - Dn[1][1] * Dn[2][0]);

            float D_inv[3][3] = {{0,0,0},{0,0,0},{0,0,0}};
            if (det_norm > 1.0e-5f) {
                float invDet = 1.0f / det_norm;
                D_inv[0][0] =  (Dn[1][1] * Dn[2][2] - Dn[1][2] * Dn[2][1]) * invDet * inv_dx * inv_dx;
                D_inv[0][1] = -(Dn[0][1] * Dn[2][2] - Dn[0][2] * Dn[2][1]) * invDet * inv_dx * inv_dy;
                D_inv[0][2] =  (Dn[0][1] * Dn[1][2] - Dn[0][2] * Dn[1][1]) * invDet * inv_dx * inv_dz;
                D_inv[1][0] = -(Dn[1][0] * Dn[2][2] - Dn[1][2] * Dn[2][0]) * invDet * inv_dy * inv_dx;
                D_inv[1][1] =  (Dn[0][0] * Dn[2][2] - Dn[0][2] * Dn[2][0]) * invDet * inv_dy * inv_dy;
                D_inv[1][2] = -(Dn[0][0] * Dn[1][2] - Dn[0][2] * Dn[1][0]) * invDet * inv_dy * inv_dz;
                D_inv[2][0] =  (Dn[1][0] * Dn[2][1] - Dn[1][1] * Dn[2][0]) * invDet * inv_dz * inv_dx;
                D_inv[2][1] = -(Dn[0][0] * Dn[2][1] - Dn[0][1] * Dn[2][0]) * invDet * inv_dz * inv_dy;
                D_inv[2][2] =  (Dn[0][0] * Dn[1][1] - Dn[0][1] * Dn[1][0]) * invDet * inv_dz * inv_dz;
            } else {
                D_inv[0][0] = 5.5f * inv_dx * inv_dx;
                D_inv[1][1] = 5.5f * inv_dy * inv_dy;
                D_inv[2][2] = 5.5f * inv_dz * inv_dz;
            }

            for (int offset_i = -2; offset_i <= 2; ++offset_i) {
                int raw_i = base_i + offset_i;
                int i = raw_i;
                float sign_x = 1.0f;
                if (!resolve_ghost_node_3d(i, sign_x, m_nx, m_bc_x_min, m_bc_x_max)) { truncated_open_bc = true; continue; }
                float node_x = (static_cast<float>(raw_i) + 0.5f) * m_dx;

                for (int offset_j = -2; offset_j <= 2; ++offset_j) {
                    int raw_j = base_j + offset_j;
                    int j = raw_j;
                    float sign_y = 1.0f;
                    if (!resolve_ghost_node_3d(j, sign_y, m_ny, m_bc_y_min, m_bc_y_max)) { truncated_open_bc = true; continue; }
                    float node_y = (static_cast<float>(raw_j) + 0.5f) * m_dy;

                    for (int offset_k = -2; offset_k <= 2; ++offset_k) {
                        int raw_k = base_k + offset_k;
                        int k = raw_k;
                        float sign_z = 1.0f;
                        if (!resolve_ghost_node_3d(k, sign_z, m_nz, m_bc_z_min, m_bc_z_max)) { truncated_open_bc = true; continue; }
                        float node_z = (static_cast<float>(raw_k) + 0.5f) * m_dz;

                        float dist_x = node_x - px;
                        float dist_y = node_y - py;
                        float dist_z = node_z - pz;
                        float rxn = dist_x * inv_dx, ryn = dist_y * inv_dy, rzn = dist_z * inv_dz;
                        float r_norm = std::sqrt(rxn * rxn + ryn * ryn + rzn * rzn);
                        if (r_norm >= 2.0f) continue;

                        float w = evalWendland_C2(r_norm, 2.0f);
                        if (w < 1.0e-7f) continue;
                        float weight = w * inv_w_sum;

                        const long long slot = gv.slotIndex(i, j, k);
                        if (slot < 0) continue;
                        size_t node_idx = static_cast<size_t>(slot);
                        const auto& node = m_grid[node_idx];

                        float n_vx = 0.0f, n_vy = 0.0f, n_vz = 0.0f;
                        float delta_vx = 0.0f, delta_vy = 0.0f, delta_vz = 0.0f;
                        float m_val = 0.0f;
                        bool node_valid = false;

                        if (is_multi_mat) {
                            m_val = m_mat_fields[p_mat].m[node_idx];
                            if (m_val > MPMGridNode3D::MIN_MASS) {
                                n_vx = m_mat_fields[p_mat].v[0][node_idx];
                                n_vy = m_mat_fields[p_mat].v[1][node_idx];
                                n_vz = m_mat_fields[p_mat].v[2][node_idx];
                                delta_vx = m_mat_fields[p_mat].dv[0][node_idx];
                                delta_vy = m_mat_fields[p_mat].dv[1][node_idx];
                                delta_vz = m_mat_fields[p_mat].dv[2][node_idx];
                                node_valid = true;
                            }
                        } else if (node.m > MPMGridNode3D::MIN_MASS) {
                            m_val = node.m;
                            float m_tol = 1.0e-8f * std::max(p.m, 1.0e-12f);
                            float inv_m = 1.0f / node.m;
                            float reg = (node.m * node.m) / (node.m * node.m + m_tol * m_tol);
                            n_vx = node.p[0] * inv_m;
                            n_vy = node.p[1] * inv_m;
                            n_vz = node.p[2] * inv_m;
                            delta_vx = dt * (node.f_ext[0] + reg * node.f_int[0]) * inv_m;
                            delta_vy = dt * (node.f_ext[1] + reg * node.f_int[1]) * inv_m;
                            delta_vz = dt * (node.f_ext[2] + reg * node.f_int[2]) * inv_m;
                            node_valid = true;
                        }

                        if (node_valid) {
                            float eff_vx = sign_x * n_vx;
                            float eff_vy = sign_y * n_vy;
                            float eff_vz = sign_z * n_vz;
                            float eff_dvx = sign_x * delta_vx;
                            float eff_dvy = sign_y * delta_vy;
                            float eff_dvz = sign_z * delta_vz;

                            v_pic_x += weight * eff_vx;
                            v_pic_y += weight * eff_vy;
                            v_pic_z += weight * eff_vz;

                            delta_v_grid_x += weight * eff_dvx;
                            delta_v_grid_y += weight * eff_dvy;
                            delta_v_grid_z += weight * eff_dvz;

                            weight_sum += weight;
                            bool is_contact_node = is_multi_mat && ((node.m - m_val) > 1.0e-5f * node.m);
                            if (!is_contact_node && node.m_solid > 1.0e-8f) {
                                ep_grid += weight * node.plastic_strain;
                            } else if (is_contact_node) {
                                ep_grid += weight * p.ep_bar;
                            }
                            float w_sym = 1.0f;
                            float w_grad = 1.0f;

                            q_fric_grid += w_sym * weight * node.q_fric;
                            t_interp_grid += weight * (node.temperature + node.dT_cond);
                            dt_cond_grid += weight * node.dT_cond;

                            float dc_x = node_x - xc;
                            float dc_y = node_y - yc;
                            float dc_z = node_z - zc;

                            float d_dinv_x = D_inv[0][0] * dc_x + D_inv[0][1] * dc_y + D_inv[0][2] * dc_z;
                            float d_dinv_y = D_inv[1][0] * dc_x + D_inv[1][1] * dc_y + D_inv[1][2] * dc_z;
                            float d_dinv_z = D_inv[2][0] * dc_x + D_inv[2][1] * dc_y + D_inv[2][2] * dc_z;

                            sum_wd_x += weight * dist_x;
                            sum_wd_y += weight * dist_y;
                            sum_wd_z += weight * dist_z;
                            sum_wxx += weight * dist_x * dist_x;
                            sum_wxy += weight * dist_x * dist_y;
                            sum_wxz += weight * dist_x * dist_z;
                            sum_wyy += weight * dist_y * dist_y;
                            sum_wyz += weight * dist_y * dist_z;
                            sum_wzz += weight * dist_z * dist_z;
                            sum_b_grad_x += w_grad * weight * d_dinv_x;
                            sum_b_grad_y += w_grad * weight * d_dinv_y;
                            sum_b_grad_z += w_grad * weight * d_dinv_z;
                            sum_l_grad_x += w_grad * weight * d_dinv_x;
                            sum_l_grad_y += w_grad * weight * d_dinv_y;
                            sum_l_grad_z += w_grad * weight * d_dinv_z;

                            v_grad_x += w_grad * weight * eff_vx;
                            v_grad_y += w_grad * weight * eff_vy;
                            v_grad_z += w_grad * weight * eff_vz;
                            weight_grad_sum += w_grad * weight;

                            float rel_vx = eff_vx - p.v[0];
                            float rel_vy = eff_vy - p.v[1];
                            float rel_vz = eff_vz - p.v[2];

                            A_mat[0][0] += weight * rel_vx * dist_x;
                            A_mat[0][1] += weight * rel_vx * dist_y;
                            A_mat[0][2] += weight * rel_vx * dist_z;

                            A_mat[1][0] += weight * rel_vy * dist_x;
                            A_mat[1][1] += weight * rel_vy * dist_y;
                            A_mat[1][2] += weight * rel_vy * dist_z;

                            A_mat[2][0] += weight * rel_vz * dist_x;
                            A_mat[2][1] += weight * rel_vz * dist_y;
                            A_mat[2][2] += weight * rel_vz * dist_z;

                            kin.B_new[0][0] += w_grad * weight * rel_vx * d_dinv_x;
                            kin.B_new[0][1] += w_grad * weight * rel_vx * d_dinv_y;
                            kin.B_new[0][2] += w_grad * weight * rel_vx * d_dinv_z;

                            kin.B_new[1][0] += w_grad * weight * rel_vy * d_dinv_x;
                            kin.B_new[1][1] += w_grad * weight * rel_vy * d_dinv_y;
                            kin.B_new[1][2] += w_grad * weight * rel_vy * d_dinv_z;

                            kin.B_new[2][0] += w_grad * weight * rel_vz * d_dinv_x;
                            kin.B_new[2][1] += w_grad * weight * rel_vz * d_dinv_y;
                            kin.B_new[2][2] += w_grad * weight * rel_vz * d_dinv_z;

                            kin.L_new[0][0] += w_grad * rel_vx * weight * d_dinv_x;
                            kin.L_new[0][1] += w_grad * rel_vx * weight * d_dinv_y;
                            kin.L_new[0][2] += w_grad * rel_vx * weight * d_dinv_z;

                            kin.L_new[1][0] += w_grad * rel_vy * weight * d_dinv_x;
                            kin.L_new[1][1] += w_grad * rel_vy * weight * d_dinv_y;
                            kin.L_new[1][2] += w_grad * rel_vy * weight * d_dinv_z;

                            kin.L_new[2][0] += w_grad * rel_vz * weight * d_dinv_x;
                            kin.L_new[2][1] += w_grad * rel_vz * weight * d_dinv_y;
                            kin.L_new[2][2] += w_grad * rel_vz * weight * d_dinv_z;
                        }
                    }
                }
            }
        }
    } else {
        float d_scale = (eff_scheme == static_cast<int>(MPMTransferScheme::BSpline)) ? 4.0f : 3.0f;
        float D_inv_x = d_scale / (m_dx * m_dx);
        float D_inv_y = d_scale / (m_dy * m_dy);
        float D_inv_z = d_scale / (m_dz * m_dz);
        const bool is_standard = (eff_scheme == static_cast<int>(MPMTransferScheme::Standard));

        int min_offset = -1;
        int max_offset = 2;
        if (eff_scheme == static_cast<int>(MPMTransferScheme::CubicBSpline)) {
            min_offset = -2;
            max_offset = 2;
        }

        float Sx_arr[5], dSx_arr[5], Sy_arr[5], dSy_arr[5], Sz_arr[5], dSz_arr[5];
        for (int offset = min_offset; offset <= max_offset; ++offset) {
            int idx = offset - min_offset;
            float nx = (static_cast<float>(base_i + offset) + 0.5f) * m_dx;
            if (eff_scheme == static_cast<int>(MPMTransferScheme::GIMP)) {
                Sx_arr[idx] = evalGIMP_S(px, nx, m_dx, p.lp[0]);
                dSx_arr[idx] = evalGIMP_dS(px, nx, m_dx, p.lp[0]);
            } else if (eff_scheme == static_cast<int>(MPMTransferScheme::BSpline)) {
                Sx_arr[idx] = evalBSpline_S(px, nx, m_dx);
                dSx_arr[idx] = Sx_arr[idx] * D_inv_x * (nx - px);
            } else if (eff_scheme == static_cast<int>(MPMTransferScheme::CubicBSpline)) {
                Sx_arr[idx] = evalCubicBSpline_S(px, nx, m_dx);
                dSx_arr[idx] = Sx_arr[idx] * D_inv_x * (nx - px);
            } else {
                Sx_arr[idx] = evalLinear_S(px, nx, m_dx);
                dSx_arr[idx] = evalLinear_dS(px, nx, m_dx);
            }

            float ny = (static_cast<float>(base_j + offset) + 0.5f) * m_dy;
            if (eff_scheme == static_cast<int>(MPMTransferScheme::GIMP)) {
                Sy_arr[idx] = evalGIMP_S(py, ny, m_dy, p.lp[1]);
                dSy_arr[idx] = evalGIMP_dS(py, ny, m_dy, p.lp[1]);
            } else if (eff_scheme == static_cast<int>(MPMTransferScheme::BSpline)) {
                Sy_arr[idx] = evalBSpline_S(py, ny, m_dy);
                dSy_arr[idx] = Sy_arr[idx] * D_inv_y * (ny - py);
            } else if (eff_scheme == static_cast<int>(MPMTransferScheme::CubicBSpline)) {
                Sy_arr[idx] = evalCubicBSpline_S(py, ny, m_dy);
                dSy_arr[idx] = Sy_arr[idx] * D_inv_y * (ny - py);
            } else {
                Sy_arr[idx] = evalLinear_S(py, ny, m_dy);
                dSy_arr[idx] = evalLinear_dS(py, ny, m_dy);
            }

            float nz = (static_cast<float>(base_k + offset) + 0.5f) * m_dz;
            if (eff_scheme == static_cast<int>(MPMTransferScheme::GIMP)) {
                Sz_arr[idx] = evalGIMP_S(pz, nz, m_dz, p.lp[2]);
                dSz_arr[idx] = evalGIMP_dS(pz, nz, m_dz, p.lp[2]);
            } else if (eff_scheme == static_cast<int>(MPMTransferScheme::BSpline)) {
                Sz_arr[idx] = evalBSpline_S(pz, nz, m_dz);
                dSz_arr[idx] = Sz_arr[idx] * D_inv_z * (nz - pz);
            } else if (eff_scheme == static_cast<int>(MPMTransferScheme::CubicBSpline)) {
                Sz_arr[idx] = evalCubicBSpline_S(pz, nz, m_dz);
                dSz_arr[idx] = Sz_arr[idx] * D_inv_z * (nz - pz);
            } else {
                Sz_arr[idx] = evalLinear_S(pz, nz, m_dz);
                dSz_arr[idx] = evalLinear_dS(pz, nz, m_dz);
            }
        }

        float sum_wgd_x = 0.0f, sum_wgd_y = 0.0f, sum_wgd_z = 0.0f;
        float sum_wgxx = 0.0f, sum_wgxy = 0.0f, sum_wgxz = 0.0f;
        float sum_wgyy = 0.0f, sum_wgyz = 0.0f, sum_wgzz = 0.0f;
        float A_grad[3][3] = {{0,0,0},{0,0,0},{0,0,0}};
        float face_sup_x[2] = {0.0f, 0.0f};
        float face_sup_y[2] = {0.0f, 0.0f};
        float face_sup_z[2] = {0.0f, 0.0f};

        bool any_missing_node = false;
        for (int offset_i = min_offset; offset_i <= max_offset; ++offset_i) {
            int i_idx = offset_i - min_offset;
            float Sx = Sx_arr[i_idx];
            if (std::abs(Sx) < 1.0e-7f) continue;
            int raw_i = base_i + offset_i;
            int i = raw_i;
            float sign_x = 1.0f;
            if (!resolve_ghost_node_3d(i, sign_x, m_nx, m_bc_x_min, m_bc_x_max)) { truncated_open_bc = true; continue; }
            float dSx = dSx_arr[i_idx];
            float node_x = (static_cast<float>(raw_i) + 0.5f) * m_dx;

            for (int offset_j = min_offset; offset_j <= max_offset; ++offset_j) {
                int j_idx = offset_j - min_offset;
                float Sy = Sy_arr[j_idx];
                if (std::abs(Sy) < 1.0e-7f) continue;
                int raw_j = base_j + offset_j;
                int j = raw_j;
                float sign_y = 1.0f;
                if (!resolve_ghost_node_3d(j, sign_y, m_ny, m_bc_y_min, m_bc_y_max)) { truncated_open_bc = true; continue; }
                float dSy = dSy_arr[j_idx];
                float node_y = (static_cast<float>(raw_j) + 0.5f) * m_dy;

                for (int offset_k = min_offset; offset_k <= max_offset; ++offset_k) {
                    int k_idx = offset_k - min_offset;
                    float Sz = Sz_arr[k_idx];
                    if (std::abs(Sz) < 1.0e-7f) continue;
                    int raw_k = base_k + offset_k;
                    int k = raw_k;
                    float sign_z = 1.0f;
                    if (!resolve_ghost_node_3d(k, sign_z, m_nz, m_bc_z_min, m_bc_z_max)) { truncated_open_bc = true; continue; }
                    float dSz = dSz_arr[k_idx];
                    float node_z = (static_cast<float>(raw_k) + 0.5f) * m_dz;

                    float weight = Sx * Sy * Sz;
                    if (!is_standard && weight < 1.0e-7f) continue;
                    if (is_standard && weight <= 0.0f) continue;
                    float dN_dx = dSx * Sy * Sz;
                    float dN_dy = Sx * dSy * Sz;
                    float dN_dz = Sx * Sy * dSz;

                    const long long slot = gv.slotIndex(i, j, k);
                    if (slot < 0) {
                        any_missing_node = true;
                        continue;
                    }
                    size_t node_idx = static_cast<size_t>(slot);
                    const auto& node = m_grid[node_idx];

                    float n_vx = 0.0f, n_vy = 0.0f, n_vz = 0.0f;
                    float delta_vx = 0.0f, delta_vy = 0.0f, delta_vz = 0.0f;
                    float m_val = 0.0f;
                    bool node_valid = false;

                    if (node.m > MPMGridNode3D::MIN_MASS) {
                        if (is_multi_mat) {
                            m_val = m_mat_fields[p_mat].m[node_idx];
                            if (m_val > MPMGridNode3D::MIN_MASS) {
                                n_vx = m_mat_fields[p_mat].v[0][node_idx];
                                n_vy = m_mat_fields[p_mat].v[1][node_idx];
                                n_vz = m_mat_fields[p_mat].v[2][node_idx];
                                delta_vx = m_mat_fields[p_mat].dv[0][node_idx];
                                delta_vy = m_mat_fields[p_mat].dv[1][node_idx];
                                delta_vz = m_mat_fields[p_mat].dv[2][node_idx];
                                node_valid = true;
                            }
                        } else {
                            m_val = node.m;
                            float m_ref = (node.w_sum > 1.0e-20f) ? (node.m / node.w_sum) : std::max(p.m, 1.0e-12f);
                            float m_tol = 1.0e-8f * m_ref;
                            float inv_m = 1.0f / node.m;
                            float reg = (node.m * node.m) / (node.m * node.m + m_tol * m_tol);
                            n_vx = node.p[0] * inv_m;
                            n_vy = node.p[1] * inv_m;
                            n_vz = node.p[2] * inv_m;
                            delta_vx = dt * (node.f_ext[0] + reg * node.f_int[0]) * inv_m;
                            delta_vy = dt * (node.f_ext[1] + reg * node.f_int[1]) * inv_m;
                            delta_vz = dt * (node.f_ext[2] + reg * node.f_int[2]) * inv_m;
                            node_valid = true;
                        }
                    }

                    if (!node_valid) {
                        any_missing_node = true;
                    } else {
                            float eff_vx = sign_x * n_vx;
                            float eff_vy = sign_y * n_vy;
                            float eff_vz = sign_z * n_vz;
                            float eff_dvx = sign_x * delta_vx;
                            float eff_dvy = sign_y * delta_vy;
                            float eff_dvz = sign_z * delta_vz;

                            float dist_x = node_x - px;
                            float dist_y = node_y - py;
                            float dist_z = node_z - pz;

                            float p_m_ref = std::max(p.m, 1.0e-20f);
                            bool is_contact_node = is_multi_mat && ((node.m - m_val) > 1.0e-5f * node.m);
                            bool is_engaged_contact = is_contact_node &&
                                                      (m_val > 0.05f * p_m_ref) &&
                                                      ((node.m - m_val) > 0.01f * p_m_ref);
                            float reg_dv_node = 1.0f;
                            if (!is_engaged_contact && is_standard) {
                                float w_node_support = (!is_contact_node && node.w_sum > 1.0e-20f) ? node.w_sum : (m_val / p_m_ref);
                                float reg_dv = std::min(1.0f, std::min(w_node_support, m_val / p_m_ref));
                                reg_dv_node = reg_dv;
                                w_min_stencil = std::min(w_min_stencil, reg_dv);
                                float v_old_x = eff_vx - eff_dvx;
                                float v_old_y = eff_vy - eff_dvy;
                                float v_old_z = eff_vz - eff_dvz;
                                eff_dvx *= reg_dv;
                                eff_dvy *= reg_dv;
                                eff_dvz *= reg_dv;
                                eff_vx = v_old_x + eff_dvx;
                                eff_vy = v_old_y + eff_dvy;
                                eff_vz = v_old_z + eff_dvz;
                            }
                            if (is_standard) {
                                face_sup_x[(dist_x > 0.0f) ? 1 : 0] += (Sy * Sz) * reg_dv_node;
                                face_sup_y[(dist_y > 0.0f) ? 1 : 0] += (Sx * Sz) * reg_dv_node;
                                face_sup_z[(dist_z > 0.0f) ? 1 : 0] += (Sx * Sy) * reg_dv_node;
                            }

                            v_pic_x += weight * eff_vx;
                            v_pic_y += weight * eff_vy;
                            v_pic_z += weight * eff_vz;

                            delta_v_grid_x += weight * eff_dvx;
                            delta_v_grid_y += weight * eff_dvy;
                            delta_v_grid_z += weight * eff_dvz;
                            float rx_n = dist_x / m_dx, ry_n = dist_y / m_dy, rz_n = dist_z / m_dz;
                            float r_eucl = std::sqrt(rx_n * rx_n + ry_n * ry_n + rz_n * rz_n);
                            float w_sym = is_contact_node ? std::clamp((1.0f - r_eucl) * 2.0f, 0.0f, 1.0f) : 1.0f;

                            weight_sum += weight;
                            if (!is_contact_node && node.m_solid > 1.0e-8f) {
                                ep_grid += weight * node.plastic_strain;
                            } else if (is_contact_node) {
                                ep_grid += weight * p.ep_bar;
                            }

                            q_fric_grid += w_sym * weight * node.q_fric;
                            t_interp_grid += weight * (node.temperature + node.dT_cond);
                            dt_cond_grid += weight * node.dT_cond;

                            sum_wd_x += weight * dist_x;
                            sum_wd_y += weight * dist_y;
                            sum_wd_z += weight * dist_z;

                            sum_wxx += weight * dist_x * dist_x;
                            sum_wxy += weight * dist_x * dist_y;
                            sum_wxz += weight * dist_x * dist_z;
                            sum_wyy += weight * dist_y * dist_y;
                            sum_wyz += weight * dist_y * dist_z;
                            sum_wzz += weight * dist_z * dist_z;

                            float b_grad_x = is_standard ? dN_dx : (weight * dist_x * D_inv_x);
                            float b_grad_y = is_standard ? dN_dy : (weight * dist_y * D_inv_y);
                            float b_grad_z = is_standard ? dN_dz : (weight * dist_z * D_inv_z);

                            sum_b_grad_x += b_grad_x;
                            sum_b_grad_y += b_grad_y;
                            sum_b_grad_z += b_grad_z;
                            sum_l_grad_x += dN_dx;
                            sum_l_grad_y += dN_dy;
                            sum_l_grad_z += dN_dz;

                            float rel_vx = eff_vx - p.v[0];
                            float rel_vy = eff_vy - p.v[1];
                            float rel_vz = eff_vz - p.v[2];

                            A_mat[0][0] += weight * rel_vx * dist_x;
                            A_mat[0][1] += weight * rel_vx * dist_y;
                            A_mat[0][2] += weight * rel_vx * dist_z;

                            A_mat[1][0] += weight * rel_vy * dist_x;
                            A_mat[1][1] += weight * rel_vy * dist_y;
                            A_mat[1][2] += weight * rel_vy * dist_z;

                            A_mat[2][0] += weight * rel_vz * dist_x;
                            A_mat[2][1] += weight * rel_vz * dist_y;
                            A_mat[2][2] += weight * rel_vz * dist_z;

                            float m_ref_p = std::max(0.15f * p.m, 1.0e-20f);
                            float w_grad = is_engaged_contact ? 1.0f : (is_standard ? (reg_dv_node * reg_dv_node) : std::min(1.0f, m_val / m_ref_p));
                            float wg = weight * w_grad;
                            v_grad_x += wg * eff_vx;
                            v_grad_y += wg * eff_vy;
                            v_grad_z += wg * eff_vz;
                            weight_grad_sum += wg;
                            sum_wgd_x += wg * dist_x;
                            sum_wgd_y += wg * dist_y;
                            sum_wgd_z += wg * dist_z;
                            sum_wgxx += wg * dist_x * dist_x;
                            sum_wgxy += wg * dist_x * dist_y;
                            sum_wgxz += wg * dist_x * dist_z;
                            sum_wgyy += wg * dist_y * dist_y;
                            sum_wgyz += wg * dist_y * dist_z;
                            sum_wgzz += wg * dist_z * dist_z;
                            A_grad[0][0] += wg * rel_vx * dist_x;
                            A_grad[0][1] += wg * rel_vx * dist_y;
                            A_grad[0][2] += wg * rel_vx * dist_z;
                            A_grad[1][0] += wg * rel_vy * dist_x;
                            A_grad[1][1] += wg * rel_vy * dist_y;
                            A_grad[1][2] += wg * rel_vy * dist_z;
                            A_grad[2][0] += wg * rel_vz * dist_x;
                            A_grad[2][1] += wg * rel_vz * dist_y;
                            A_grad[2][2] += wg * rel_vz * dist_z;

                            kin.B_new[0][0] += rel_vx * b_grad_x;
                            kin.B_new[0][1] += rel_vx * b_grad_y;
                            kin.B_new[0][2] += rel_vx * b_grad_z;

                            kin.B_new[1][0] += rel_vy * b_grad_x;
                            kin.B_new[1][1] += rel_vy * b_grad_y;
                            kin.B_new[1][2] += rel_vy * b_grad_z;

                            kin.B_new[2][0] += rel_vz * b_grad_x;
                            kin.B_new[2][1] += rel_vz * b_grad_y;
                            kin.B_new[2][2] += rel_vz * b_grad_z;

                            kin.L_new[0][0] += rel_vx * dN_dx;
                            kin.L_new[0][1] += rel_vx * dN_dy;
                            kin.L_new[0][2] += rel_vx * dN_dz;

                            kin.L_new[1][0] += rel_vy * dN_dx;
                            kin.L_new[1][1] += rel_vy * dN_dy;
                            kin.L_new[1][2] += rel_vy * dN_dz;

                            kin.L_new[2][0] += rel_vz * dN_dx;
                            kin.L_new[2][1] += rel_vz * dN_dy;
                            kin.L_new[2][2] += rel_vz * dN_dz;
                    }
                }
            }
        }
        if (any_missing_node) {
            weight_sum = std::min(weight_sum, 0.998f);
        }

        if (weight_sum > 1.0e-7f) {
            float inv_w = 1.0f / weight_sum;
            v_pic_x *= inv_w;
            v_pic_y *= inv_w;
            v_pic_z *= inv_w;
            delta_v_grid_x *= inv_w;
            delta_v_grid_y *= inv_w;
            delta_v_grid_z *= inv_w;

            float delta_x = sum_wd_x * inv_w;
            float delta_y = sum_wd_y * inv_w;
            float delta_z = sum_wd_z * inv_w;

            if (truncated_open_bc) {
                if (m_velocity_scheme == MPMVelocityScheme::APIC) {
                    v_pic_x -= p.B[0][0] * delta_x + p.B[0][1] * delta_y + p.B[0][2] * delta_z;
                    v_pic_y -= p.B[1][0] * delta_x + p.B[1][1] * delta_y + p.B[1][2] * delta_z;
                    v_pic_z -= p.B[2][0] * delta_x + p.B[2][1] * delta_y + p.B[2][2] * delta_z;
                }
                for (int r = 0; r < 3; ++r) {
                    for (int c = 0; c < 3; ++c) {
                        kin.B_new[r][c] = p.B[r][c];
                        kin.L_new[r][c] = 0.5f * (p.B[r][c] - p.B[c][r]);
                    }
                }
            } else {
                float dv_p[3] = {v_pic_x - p.v[0], v_pic_y - p.v[1], v_pic_z - p.v[2]};
                float bg[3] = {sum_b_grad_x, sum_b_grad_y, sum_b_grad_z};
                float lg[3] = {sum_l_grad_x, sum_l_grad_y, sum_l_grad_z};
                float sum_wd[3] = {sum_wd_x, sum_wd_y, sum_wd_z};
                for (int r = 0; r < 3; ++r) {
                    for (int c = 0; c < 3; ++c) {
                        kin.B_new[r][c] -= dv_p[r] * bg[c];
                        kin.L_new[r][c] -= dv_p[r] * lg[c];
                        A_mat[r][c] -= dv_p[r] * sum_wd[c];
                    }
                }

                bool is_boundary_stencil = (weight_sum < 0.999f ||
                                            std::abs(delta_x) > 1.0e-4f * m_dx ||
                                            std::abs(delta_y) > 1.0e-4f * m_dy ||
                                            std::abs(delta_z) > 1.0e-4f * m_dz);
                if (is_boundary_stencil || eff_scheme == static_cast<int>(MPMTransferScheme::GIMP)) {
                    float D00 = sum_wxx - weight_sum * delta_x * delta_x;
                    float D01 = sum_wxy - weight_sum * delta_x * delta_y;
                    float D02 = sum_wxz - weight_sum * delta_x * delta_z;
                    float D11 = sum_wyy - weight_sum * delta_y * delta_y;
                    float D12 = sum_wyz - weight_sum * delta_y * delta_z;
                    float D22 = sum_wzz - weight_sum * delta_z * delta_z;

                    float det_D = D00 * (D11 * D22 - D12 * D12) - D01 * (D01 * D22 - D12 * D02) + D02 * (D01 * D12 - D11 * D02);
                    float det_ref_abs = (1.0f / 64.0f) * (m_dx * m_dx) * (m_dy * m_dy) * (m_dz * m_dz);
                    float diag_ref_abs = 0.25f * (m_dx * m_dx);
                    float D_min_diag = std::min({D00, D11, D22});
                    float D_max_diag = std::max({D00, D11, D22});
                    bool is_well_conditioned = (weight_sum > 0.25f) &&
                                               (det_D > 1.0e-3f * det_ref_abs) &&
                                               (D_min_diag > 0.05f * diag_ref_abs) &&
                                               (D_min_diag > 0.12f * D_max_diag);

                    if (is_well_conditioned) {
                        float inv_det = 1.0f / det_D;
                        float D_inv_mat[3][3];
                        D_inv_mat[0][0] =  (D11 * D22 - D12 * D12) * inv_det;
                        D_inv_mat[0][1] = -(D01 * D22 - D12 * D02) * inv_det;
                        D_inv_mat[0][2] =  (D01 * D12 - D11 * D02) * inv_det;
                        D_inv_mat[1][0] = D_inv_mat[0][1];
                        D_inv_mat[1][1] =  (D00 * D22 - D02 * D02) * inv_det;
                        D_inv_mat[1][2] = -(D00 * D12 - D01 * D02) * inv_det;
                        D_inv_mat[2][0] = D_inv_mat[0][2];
                        D_inv_mat[2][1] = D_inv_mat[1][2];
                        D_inv_mat[2][2] =  (D00 * D11 - D01 * D01) * inv_det;

                        for (int r = 0; r < 3; ++r) {
                            for (int c = 0; c < 3; ++c) {
                                float val = A_mat[r][0] * D_inv_mat[0][c] + A_mat[r][1] * D_inv_mat[1][c] + A_mat[r][2] * D_inv_mat[2][c];
                                kin.B_new[r][c] = val;
                                if (is_boundary_stencil) {
                                    kin.L_new[r][c] = val;
                                }
                            }
                        }
                    } else {
                        if (is_boundary_stencil) {
                            for (int r = 0; r < 3; ++r) {
                                for (int c = 0; c < 3; ++c) {
                                    kin.B_new[r][c] = p.B[r][c];
                                    kin.L_new[r][c] = 0.5f * (p.B[r][c] - p.B[c][r]);
                                }
                            }
                        } else {
                            for (int r = 0; r < 3; ++r) {
                                for (int c = 0; c < 3; ++c) {
                                    kin.B_new[r][c] = kin.L_new[r][c];
                                }
                            }
                        }
                    }
                } else if (!is_standard && weight_grad_sum > 0.25f && weight_grad_sum < 0.999f * weight_sum) {
                    float inv_wg = 1.0f / weight_grad_sum;
                    float dgx = sum_wgd_x * inv_wg;
                    float dgy = sum_wgd_y * inv_wg;
                    float dgz = sum_wgd_z * inv_wg;
                    float v_ref_g[3] = {v_grad_x * inv_wg - p.v[0], v_grad_y * inv_wg - p.v[1], v_grad_z * inv_wg - p.v[2]};
                    float sum_wgd[3] = {sum_wgd_x, sum_wgd_y, sum_wgd_z};
                    for (int r = 0; r < 3; ++r) {
                        for (int c = 0; c < 3; ++c) {
                            A_grad[r][c] -= v_ref_g[r] * sum_wgd[c];
                        }
                    }
                    float D00 = sum_wgxx - weight_grad_sum * dgx * dgx;
                    float D01 = sum_wgxy - weight_grad_sum * dgx * dgy;
                    float D02 = sum_wgxz - weight_grad_sum * dgx * dgz;
                    float D11 = sum_wgyy - weight_grad_sum * dgy * dgy;
                    float D12 = sum_wgyz - weight_grad_sum * dgy * dgz;
                    float D22 = sum_wgzz - weight_grad_sum * dgz * dgz;
                    float det_D = D00 * (D11 * D22 - D12 * D12) - D01 * (D01 * D22 - D12 * D02) + D02 * (D01 * D12 - D11 * D02);
                    float det_ref_abs = (1.0f / 64.0f) * (m_dx * m_dx) * (m_dy * m_dy) * (m_dz * m_dz);
                    float diag_ref_abs = 0.25f * (m_dx * m_dx);
                    float D_min_diag = std::min({D00, D11, D22});
                    float D_max_diag = std::max({D00, D11, D22});
                    if (det_D > 1.0e-3f * det_ref_abs && D_min_diag > 0.05f * diag_ref_abs && D_min_diag > 0.12f * D_max_diag) {
                        float inv_det = 1.0f / det_D;
                        float D_inv_mat[3][3];
                        D_inv_mat[0][0] =  (D11 * D22 - D12 * D12) * inv_det;
                        D_inv_mat[0][1] = -(D01 * D22 - D12 * D02) * inv_det;
                        D_inv_mat[0][2] =  (D01 * D12 - D11 * D02) * inv_det;
                        D_inv_mat[1][0] = D_inv_mat[0][1];
                        D_inv_mat[1][1] =  (D00 * D22 - D02 * D02) * inv_det;
                        D_inv_mat[1][2] = -(D00 * D12 - D01 * D02) * inv_det;
                        D_inv_mat[2][0] = D_inv_mat[0][2];
                        D_inv_mat[2][1] = D_inv_mat[1][2];
                        D_inv_mat[2][2] =  (D00 * D11 - D01 * D01) * inv_det;
                        for (int r = 0; r < 3; ++r) {
                            for (int c = 0; c < 3; ++c) {
                                kin.L_new[r][c] = A_grad[r][0] * D_inv_mat[0][c] + A_grad[r][1] * D_inv_mat[1][c] + A_grad[r][2] * D_inv_mat[2][c];
                            }
                        }
                    }
                }
                if (eff_scheme == static_cast<int>(MPMTransferScheme::Standard) && !is_boundary_stencil) {
                    float rx = (px / m_dx) - static_cast<float>(base_i) - 0.5f;
                    float ry = (py / m_dy) - static_cast<float>(base_j) - 0.5f;
                    float rz = (pz / m_dz) - static_cast<float>(base_k) - 0.5f;
                    float sx_min = std::min(1.0f - std::abs(rx), std::abs(rx));
                    float sy_min = std::min(1.0f - std::abs(ry), std::abs(ry));
                    float sz_min = std::min(1.0f - std::abs(rz), std::abs(rz));
                    float reg_x = (sx_min * sx_min) / (sx_min * sx_min + 1.0e-4f);
                    float reg_y = (sy_min * sy_min) / (sy_min * sy_min + 1.0e-4f);
                    float reg_z = (sz_min * sz_min) / (sz_min * sz_min + 1.0e-4f);
                    float reg_grad[3] = {reg_x, reg_y, reg_z};
                    float wx_sup = std::min(1.0f, std::min(face_sup_x[0], face_sup_x[1]));
                    float wy_sup = std::min(1.0f, std::min(face_sup_y[0], face_sup_y[1]));
                    float wz_sup = std::min(1.0f, std::min(face_sup_z[0], face_sup_z[1]));
                    float s_axis[3] = {wx_sup * wx_sup, wy_sup * wy_sup, wz_sup * wz_sup};
                    float L_rel[3][3];
                    for (int r = 0; r < 3; ++r) {
                        for (int c = 0; c < 3; ++c) {
                            float w_rc = 0.5f * (kin.B_new[r][c] - kin.B_new[c][r]);
                            L_rel[r][c] = s_axis[c] * (kin.L_new[r][c] - w_rc);
                        }
                    }
                    float D_rel[3][3];
                    for (int r = 0; r < 3; ++r) {
                        for (int c = 0; c < 3; ++c) {
                            D_rel[r][c] = 0.5f * (L_rel[r][c] + L_rel[c][r]) * reg_grad[r] * reg_grad[c];
                        }
                    }
                    float nu_fs = std::clamp(getMaterialTable(p.object_id).poissons_ratio, 0.0f, 0.49f);
                    float c_fs = -nu_fs / (1.0f - nu_fs);
                    float d_diag[3] = {D_rel[0][0], D_rel[1][1], D_rel[2][2]};
                    for (int a = 0; a < 3; ++a) {
                        int b = (a + 1) % 3;
                        int c = (a + 2) % 3;
                        float s_tan = std::min(s_axis[b], s_axis[c]) * (1.0f - s_axis[a]);
                        D_rel[a][a] = d_diag[a] + s_tan * c_fs * (d_diag[b] + d_diag[c]);
                    }
                    for (int r = 0; r < 3; ++r) {
                        for (int c = 0; c < 3; ++c) {
                            float w_rc = 0.5f * (kin.B_new[r][c] - kin.B_new[c][r]);
                            kin.L_new[r][c] = w_rc + D_rel[r][c];
                        }
                    }
                }

                if (m_velocity_scheme == MPMVelocityScheme::APIC) {
                    v_pic_x -= (kin.B_new[0][0] * delta_x + kin.B_new[0][1] * delta_y + kin.B_new[0][2] * delta_z);
                    v_pic_y -= (kin.B_new[1][0] * delta_x + kin.B_new[1][1] * delta_y + kin.B_new[1][2] * delta_z);
                    v_pic_z -= (kin.B_new[2][0] * delta_x + kin.B_new[2][1] * delta_y + kin.B_new[2][2] * delta_z);
                }
            }
        }
    }

    float ep_smoothed = (weight_sum > 1.0e-7f) ? (ep_grid / weight_sum) : 0.0f;
    kin.q_fric = (weight_sum > 1.0e-7f) ? (q_fric_grid / weight_sum) : 0.0f;
    kin.t_interp = (weight_sum > 1.0e-7f) ? (t_interp_grid / weight_sum) : p.temperature;
    kin.dt_cond = (weight_sum > 1.0e-7f) ? (dt_cond_grid / weight_sum) : 0.0f;

    if (weight_sum <= 1.0e-7f) {
        v_pic_x = p.v[0];
        v_pic_y = p.v[1];
        v_pic_z = p.v[2];
        delta_v_grid_x = 0.0f;
        delta_v_grid_y = 0.0f;
        delta_v_grid_z = 0.0f;
    } else if (eff_scheme == static_cast<int>(MPMTransferScheme::RadialMLS)) {
        float inv_w = 1.0f / weight_sum;
        v_pic_x *= inv_w;
        v_pic_y *= inv_w;
        v_pic_z *= inv_w;
        delta_v_grid_x *= inv_w;
        delta_v_grid_y *= inv_w;
        delta_v_grid_z *= inv_w;

        float inv_wg = (weight_grad_sum > 1.0e-7f) ? (1.0f / weight_grad_sum) : inv_w;
        if (truncated_open_bc) {
            float dcx = sum_wd_x * inv_wg - geom_delta_x;
            float dcy = sum_wd_y * inv_wg - geom_delta_y;
            float dcz = sum_wd_z * inv_wg - geom_delta_z;
            if (m_velocity_scheme == MPMVelocityScheme::APIC) {
                v_pic_x -= p.B[0][0] * dcx + p.B[0][1] * dcy + p.B[0][2] * dcz;
                v_pic_y -= p.B[1][0] * dcx + p.B[1][1] * dcy + p.B[1][2] * dcz;
                v_pic_z -= p.B[2][0] * dcx + p.B[2][1] * dcy + p.B[2][2] * dcz;
            }
            for (int r = 0; r < 3; ++r) {
                for (int c = 0; c < 3; ++c) {
                    kin.B_new[r][c] = p.B[r][c];
                    kin.L_new[r][c] = 0.5f * (p.B[r][c] - p.B[c][r]);
                }
            }
        } else {
            float v_ref_x = (weight_grad_sum > 1.0e-7f) ? (v_grad_x / weight_grad_sum) : v_pic_x;
            float v_ref_y = (weight_grad_sum > 1.0e-7f) ? (v_grad_y / weight_grad_sum) : v_pic_y;
            float v_ref_z = (weight_grad_sum > 1.0e-7f) ? (v_grad_z / weight_grad_sum) : v_pic_z;
            float dv_p[3] = {v_ref_x - p.v[0], v_ref_y - p.v[1], v_ref_z - p.v[2]};
            float bg[3] = {sum_b_grad_x, sum_b_grad_y, sum_b_grad_z};
            float lg[3] = {sum_l_grad_x, sum_l_grad_y, sum_l_grad_z};
            float sum_wd[3] = {sum_wd_x, sum_wd_y, sum_wd_z};
            for (int r = 0; r < 3; ++r) {
                for (int c = 0; c < 3; ++c) {
                    kin.B_new[r][c] -= dv_p[r] * bg[c];
                    kin.L_new[r][c] -= dv_p[r] * lg[c];
                    A_mat[r][c] -= dv_p[r] * sum_wd[c];
                }
            }

            float delta_x = sum_wd_x * inv_wg;
            float delta_y = sum_wd_y * inv_wg;
            float delta_z = sum_wd_z * inv_wg;
            float shift_x = delta_x - geom_delta_x;
            float shift_y = delta_y - geom_delta_y;
            float shift_z = delta_z - geom_delta_z;

            bool is_boundary_stencil = (weight_sum < 0.999f ||
                                        weight_grad_sum < 0.999f * weight_sum ||
                                        std::abs(shift_x) > 1.0e-4f * m_dx ||
                                        std::abs(shift_y) > 1.0e-4f * m_dy ||
                                        std::abs(shift_z) > 1.0e-4f * m_dz);
            if (is_boundary_stencil || eff_scheme == static_cast<int>(MPMTransferScheme::GIMP)) {
                float w_cov = (weight_grad_sum > 1.0e-7f) ? weight_grad_sum : weight_sum;
                float D00 = sum_wxx - w_cov * delta_x * delta_x;
                float D01 = sum_wxy - w_cov * delta_x * delta_y;
                float D02 = sum_wxz - w_cov * delta_x * delta_z;
                float D11 = sum_wyy - w_cov * delta_y * delta_y;
                float D12 = sum_wyz - w_cov * delta_y * delta_z;
                float D22 = sum_wzz - w_cov * delta_z * delta_z;

                float det_D = D00 * (D11 * D22 - D12 * D12) - D01 * (D01 * D22 - D12 * D02) + D02 * (D01 * D12 - D11 * D02);
                float det_ref_abs = (1.0f / 64.0f) * (m_dx * m_dx) * (m_dy * m_dy) * (m_dz * m_dz);
                float Dn00 = D00 / (m_dx * m_dx);
                float Dn11 = D11 / (m_dy * m_dy);
                float Dn22 = D22 / (m_dz * m_dz);
                float Dn_min_diag = std::min({Dn00, Dn11, Dn22});
                float Dn_max_diag = std::max({Dn00, Dn11, Dn22});
                bool is_well_conditioned = (w_cov > 0.25f) &&
                                           (det_D > 1.0e-3f * det_ref_abs) &&
                                           (Dn_min_diag > 0.05f * 0.25f) &&
                                           (Dn_min_diag > 0.12f * Dn_max_diag);

                if (is_well_conditioned) {
                    float inv_det = 1.0f / det_D;
                    float D_inv_mat[3][3];
                    D_inv_mat[0][0] =  (D11 * D22 - D12 * D12) * inv_det;
                    D_inv_mat[0][1] = -(D01 * D22 - D12 * D02) * inv_det;
                    D_inv_mat[0][2] =  (D01 * D12 - D11 * D02) * inv_det;
                    D_inv_mat[1][0] = D_inv_mat[0][1];
                    D_inv_mat[1][1] =  (D00 * D22 - D02 * D02) * inv_det;
                    D_inv_mat[1][2] = -(D00 * D12 - D01 * D02) * inv_det;
                    D_inv_mat[2][0] = D_inv_mat[0][2];
                    D_inv_mat[2][1] = D_inv_mat[1][2];
                    D_inv_mat[2][2] =  (D00 * D11 - D01 * D01) * inv_det;

                    for (int r = 0; r < 3; ++r) {
                        for (int c = 0; c < 3; ++c) {
                            float val = A_mat[r][0] * D_inv_mat[0][c] + A_mat[r][1] * D_inv_mat[1][c] + A_mat[r][2] * D_inv_mat[2][c];
                            kin.B_new[r][c] = val;
                            if (is_boundary_stencil) {
                                kin.L_new[r][c] = val;
                            }
                        }
                    }
                } else {
                    // Under-resolved boundary stencil (rank < 3, e.g. sharp corner or single node):
                    // insufficient spatial dimensions to invert covariance matrix D.
                    if (is_boundary_stencil) {
                        for (int r = 0; r < 3; ++r) {
                            for (int c = 0; c < 3; ++c) {
                                kin.B_new[r][c] = p.B[r][c];
                                kin.L_new[r][c] = 0.5f * (p.B[r][c] - p.B[c][r]);
                            }
                        }
                    } else {
                        for (int r = 0; r < 3; ++r) {
                            for (int c = 0; c < 3; ++c) {
                                kin.B_new[r][c] = kin.L_new[r][c];
                            }
                        }
                    }
                }
            } else if (eff_scheme == static_cast<int>(MPMTransferScheme::Standard)) {
                float rx = (px / m_dx) - static_cast<float>(base_i) - 0.5f;
                float ry = (py / m_dy) - static_cast<float>(base_j) - 0.5f;
                float rz = (pz / m_dz) - static_cast<float>(base_k) - 0.5f;
                float sx_min = std::min(1.0f - std::abs(rx), std::abs(rx));
                float sy_min = std::min(1.0f - std::abs(ry), std::abs(ry));
                float sz_min = std::min(1.0f - std::abs(rz), std::abs(rz));
                float reg_x = (sx_min * sx_min) / (sx_min * sx_min + 1.0e-4f);
                float reg_y = (sy_min * sy_min) / (sy_min * sy_min + 1.0e-4f);
                float reg_z = (sz_min * sz_min) / (sz_min * sz_min + 1.0e-4f);
                float reg_grad[3] = {reg_x, reg_y, reg_z};
                for (int r = 0; r < 3; ++r) {
                    for (int c = 0; c < 3; ++c) {
                        float w_rc = 0.5f * (kin.B_new[r][c] - kin.B_new[c][r]);
                        float d_rc = 0.5f * (kin.L_new[r][c] + kin.L_new[c][r]);
                        kin.L_new[r][c] = w_rc + reg_grad[r] * reg_grad[c] * d_rc;
                    }
                }
            }

            if (m_velocity_scheme == MPMVelocityScheme::APIC) {
                v_pic_x -= (kin.B_new[0][0] * shift_x + kin.B_new[0][1] * shift_y + kin.B_new[0][2] * shift_z);
                v_pic_y -= (kin.B_new[1][0] * shift_x + kin.B_new[1][1] * shift_y + kin.B_new[1][2] * shift_z);
                v_pic_z -= (kin.B_new[2][0] * shift_x + kin.B_new[2][1] * shift_y + kin.B_new[2][2] * shift_z);
            }
        }
    }

    float target_vx = v_pic_x;
    float target_vy = v_pic_y;
    float target_vz = v_pic_z;

    if (m_velocity_scheme == MPMVelocityScheme::APIC) {
        target_vx = v_pic_x;
        target_vy = v_pic_y;
        target_vz = v_pic_z;
    } else if (m_velocity_scheme == MPMVelocityScheme::FLIP) {
        float alpha = std::clamp(m_flip_blend, 0.0f, 1.0f);
        float v_flip_x = p.v[0] + delta_v_grid_x;
        float v_flip_y = p.v[1] + delta_v_grid_y;
        float v_flip_z = p.v[2] + delta_v_grid_z;
        target_vx = alpha * v_flip_x + (1.0f - alpha) * v_pic_x;
        target_vy = alpha * v_flip_y + (1.0f - alpha) * v_pic_y;
        target_vz = alpha * v_flip_z + (1.0f - alpha) * v_pic_z;
    }

    kin.target_v[0] = target_vx;
    kin.target_v[1] = target_vy;
    kin.target_v[2] = target_vz;
    kin.ep_smoothed = ep_smoothed;
    return kin;
}

template <bool FUSE_STRESS>
void MPMSolver3D::gridToParticleInternal(float dt) {
    if constexpr (FUSE_STRESS) {
        ensureAuxParticleStates();
    }
    float max_B = 25000.0f / std::min({m_dx, m_dy, m_dz});
    float v_max_global = 0.0f;
    const size_t num_particles = m_particles.size();

    // Clean Single-Grid G2P Gather for all particles (Momentum-conserving continuum mechanics)
    #pragma omp parallel for reduction(max:v_max_global) schedule(dynamic, 64)
    for (size_t p_idx = 0; p_idx < num_particles; ++p_idx) {
        auto& p = m_particles[p_idx];
        if (p.state == 2 || p.m <= 0.0f) continue;
        const auto& mat = getMaterialTable(p.object_id);
        bool is_melted = (mat.T_melt > mat.T_room && p.temperature >= mat.T_melt);
        bool is_fluid_p = is_melted || (p.lambda >= 0.1f) ||
                          (mat.material_model == MPMMaterialModel::CRESTReactiveBurn) ||
                          (mat.material_model == MPMMaterialModel::JWLProgrammedBurn) ||
                          (mat.material_model == MPMMaterialModel::LeeTarverIgnitionGrowth) ||
                          (mat.material_model == MPMMaterialModel::TaitWater);
        (void)is_fluid_p;

        auto kin = gatherParticleKinematics(p, dt);
        p.v[0] = std::clamp(kin.target_v[0], -25000.0f, 25000.0f);
        p.v[1] = std::clamp(kin.target_v[1], -25000.0f, 25000.0f);
        p.v[2] = std::clamp(kin.target_v[2], -25000.0f, 25000.0f);

        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) {
                p.B[r][c] = (m_velocity_scheme == MPMVelocityScheme::APIC) ? std::clamp(kin.B_new[r][c], -max_B, max_B) : 0.0f;
                p.L_grad[r][c] = std::clamp(kin.L_new[r][c], -max_B, max_B);
            }
        }

        float p_speed = std::sqrt(p.v[0]*p.v[0] + p.v[1]*p.v[1] + p.v[2]*p.v[2]);
        if (p_speed > v_max_global) v_max_global = p_speed;

        // Update Particle Position
        p.x[0] += dt * p.v[0];
        p.x[1] += dt * p.v[1];
        p.x[2] += dt * p.v[2];

        // Domain Boundary Clamping at Physical Domain Boundaries
        float phys_min_x = m_xmin;
        float phys_max_x = m_xmin + static_cast<float>(m_nx) * m_dx;
        float phys_min_y = m_ymin;
        float phys_max_y = m_ymin + static_cast<float>(m_ny) * m_dy;
        float phys_min_z = m_zmin;
        float phys_max_z = m_zmin + static_cast<float>(m_nz) * m_dz;

        bool passed_out = false;
        if (p.x[0] < phys_min_x) {
            if (m_bc_x_min == MPMBoundaryCondition3D::Reflecting) {
                p.x[0] = 2.0f * phys_min_x - p.x[0];
                if (p.x[0] < phys_min_x) p.x[0] = phys_min_x;
                p.v[0] = std::abs(p.v[0]);
            } else if (m_bc_x_min == MPMBoundaryCondition3D::Terminate) {
                m_terminated = true;
                passed_out = true;
            } else if (m_bc_x_min == MPMBoundaryCondition3D::Transmitting ||
                       m_bc_x_min == MPMBoundaryCondition3D::LysmerDashpot) {
                passed_out = true;
            } else {
                p.x[0] = phys_min_x;
                if (p.v[0] < 0.0f) { p.v[0] = 0.0f; }
            }
        } else if (p.x[0] > phys_max_x) {
            if (m_bc_x_max == MPMBoundaryCondition3D::Reflecting) {
                p.x[0] = 2.0f * phys_max_x - p.x[0];
                if (p.x[0] > phys_max_x) p.x[0] = phys_max_x;
                p.v[0] = -std::abs(p.v[0]);
            } else if (m_bc_x_max == MPMBoundaryCondition3D::Terminate) {
                m_terminated = true;
                passed_out = true;
            } else if (m_bc_x_max == MPMBoundaryCondition3D::Transmitting ||
                       m_bc_x_max == MPMBoundaryCondition3D::LysmerDashpot) {
                passed_out = true;
            } else {
                p.x[0] = phys_max_x;
                if (p.v[0] > 0.0f) { p.v[0] = 0.0f; }
            }
        }

        if (p.x[1] < phys_min_y) {
            if (m_bc_y_min == MPMBoundaryCondition3D::Reflecting) {
                p.x[1] = 2.0f * phys_min_y - p.x[1];
                if (p.x[1] < phys_min_y) p.x[1] = phys_min_y;
                p.v[1] = std::abs(p.v[1]);
            } else if (m_bc_y_min == MPMBoundaryCondition3D::Terminate) {
                m_terminated = true;
                passed_out = true;
            } else if (m_bc_y_min == MPMBoundaryCondition3D::Transmitting ||
                       m_bc_y_min == MPMBoundaryCondition3D::LysmerDashpot) {
                passed_out = true;
            } else {
                p.x[1] = phys_min_y;
                if (p.v[1] < 0.0f) { p.v[1] = 0.0f; }
            }
        } else if (p.x[1] > phys_max_y) {
            if (m_bc_y_max == MPMBoundaryCondition3D::Reflecting) {
                p.x[1] = 2.0f * phys_max_y - p.x[1];
                if (p.x[1] > phys_max_y) p.x[1] = phys_max_y;
                p.v[1] = -std::abs(p.v[1]);
            } else if (m_bc_y_max == MPMBoundaryCondition3D::Terminate) {
                m_terminated = true;
                passed_out = true;
            } else if (m_bc_y_max == MPMBoundaryCondition3D::Transmitting ||
                       m_bc_y_max == MPMBoundaryCondition3D::LysmerDashpot) {
                passed_out = true;
            } else {
                p.x[1] = phys_max_y;
                if (p.v[1] > 0.0f) { p.v[1] = 0.0f; }
            }
        }

        if (p.x[2] < phys_min_z) {
            if (m_bc_z_min == MPMBoundaryCondition3D::Reflecting) {
                p.x[2] = 2.0f * phys_min_z - p.x[2];
                if (p.x[2] < phys_min_z) p.x[2] = phys_min_z;
                p.v[2] = std::abs(p.v[2]);
            } else if (m_bc_z_min == MPMBoundaryCondition3D::Terminate) {
                m_terminated = true;
                passed_out = true;
            } else if (m_bc_z_min == MPMBoundaryCondition3D::Transmitting ||
                       m_bc_z_min == MPMBoundaryCondition3D::LysmerDashpot) {
                passed_out = true;
            } else {
                p.x[2] = phys_min_z;
                if (p.v[2] < 0.0f) { p.v[2] = 0.0f; }
            }
        } else if (p.x[2] > phys_max_z) {
            if (m_bc_z_max == MPMBoundaryCondition3D::Reflecting) {
                p.x[2] = 2.0f * phys_max_z - p.x[2];
                if (p.x[2] > phys_max_z) p.x[2] = phys_max_z;
                p.v[2] = -std::abs(p.v[2]);
            } else if (m_bc_z_max == MPMBoundaryCondition3D::Terminate) {
                m_terminated = true;
                passed_out = true;
            } else if (m_bc_z_max == MPMBoundaryCondition3D::Transmitting ||
                       m_bc_z_max == MPMBoundaryCondition3D::LysmerDashpot) {
                passed_out = true;
            } else {
                p.x[2] = phys_max_z;
                if (p.v[2] > 0.0f) { p.v[2] = 0.0f; }
            }
        }

        // Global domain escape check
        if (p.x[0] < m_xmin - 2.0f * m_dx || p.x[0] >= m_xmin + (m_nx + 2.0f) * m_dx ||
            p.x[1] < m_ymin - 2.0f * m_dy || p.x[1] >= m_ymin + (m_ny + 2.0f) * m_dy ||
            p.x[2] < m_zmin - 2.0f * m_dz || p.x[2] >= m_zmin + (m_nz + 2.0f) * m_dz) {
            passed_out = true;
        }

        if (passed_out) {
            p.state = 2; // Inactive / Passed out of domain
            p.m = 0.0f;
            p.v[0] = 0.0f; p.v[1] = 0.0f; p.v[2] = 0.0f;
            for (int r = 0; r < 3; ++r) {
                for (int c = 0; c < 3; ++c) {
                    p.B[r][c] = 0.0f;
                    p.L_grad[r][c] = 0.0f;
                    p.sigma[r][c] = 0.0f;
                }
            }
            continue;
        }

        const bool is_energetic_model = (mat.material_model == MPMMaterialModel::CRESTReactiveBurn) ||
                                        (mat.material_model == MPMMaterialModel::JWLProgrammedBurn) ||
                                        (mat.material_model == MPMMaterialModel::LeeTarverIgnitionGrowth);
        const float cp_eff = (mat.Cp > 1.0f) ? mat.Cp : 470.0f;
        const float t_room_eff = (mat.T_room > 0.0f) ? mat.T_room : 293.0f;
        if (m_enable_frictional_heating && kin.q_fric > 0.0f) {
            p.e_int = std::max(p.e_int, cp_eff * std::max(0.0f, p.temperature - t_room_eff)) + kin.q_fric;
            p.temperature = t_room_eff + p.e_int / cp_eff;
        }
        if (m_enable_thermal_conduction && !is_energetic_model) {
            float e_base = std::max(p.e_int, cp_eff * std::max(0.0f, p.temperature - t_room_eff));
            float dT_cond_p = kin.dt_cond;
            p.e_int = std::max(0.0f, e_base + cp_eff * dT_cond_p);
            p.temperature = t_room_eff + p.e_int / cp_eff;
        }

        if constexpr (FUSE_STRESS) {
            updateParticleStress(p, dt, p.L_grad, mat, kin.ep_smoothed);
        }

        // Density-Based Particle Erosion (Standalone MPM or when not deferred to FV Coupler)
        if (mat.enable_density_erosion && p.state != 2 && p.m > 0.0f) {
            const bool is_fluid_or_energetic = (mat.material_model == MPMMaterialModel::TaitWater) || is_energetic_model;
            const bool defer_to_fv = m_defer_fv_erosion_to_coupler && mat.erode_to_fv_grid && is_fluid_or_energetic;
            if (!defer_to_fv) {
                const float rho_p = p.m / std::max(p.V, 1.0e-30f);
                const float rho0 = (mat.material_model == MPMMaterialModel::TaitWater && mat.tait_rho0 > 0.0f) ? mat.tait_rho0 : mat.density;
                const float rho_thresh = std::max(mat.erosion_min_density, mat.erosion_min_density_ratio * rho0);
                const bool burn_ready = !is_energetic_model || (p.lambda >= 0.5f || p.V > 1.05f * p.V0);
                if (rho_thresh > 0.0f && burn_ready && rho_p < rho_thresh) {
                    p.state = 2;
                    p.m = 0.0f;
                    p.v[0] = 0.0f; p.v[1] = 0.0f; p.v[2] = 0.0f;
                    for (int r = 0; r < 3; ++r) {
                        for (int c = 0; c < 3; ++c) {
                            p.B[r][c] = 0.0f;
                            p.L_grad[r][c] = 0.0f;
                            p.sigma[r][c] = 0.0f;
                        }
                    }
                }
            }
        }
    }
    m_last_v_max = v_max_global;

    // In-place zero-allocation compaction of terminated particles
    auto it = std::remove_if(m_particles.begin(), m_particles.end(), [](const MPMParticle3D& pt) {
        return pt.state == 2 || pt.m <= 0.0f;
    });
    if (it != m_particles.end()) {
        m_particles.erase(it, m_particles.end());
    }
}

void MPMSolver3D::gridToParticle(float dt) {
    gridToParticleInternal<false>(dt);
}

void MPMSolver3D::gridToParticleAndStress(float dt) {
    gridToParticleInternal<true>(dt);
}

void MPMSolver3D::updateParticleStress(MPMParticle3D& p, float dt, const float L[3][3], const MaterialTable3D& mat, float ep_smoothed) {
    // Symmetric strain increment D*dt and spin tensor W
        float deps[3][3], W[3][3];
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c) {
                deps[r][c] = 0.5f * (L[r][c] + L[c][r]) * dt;
                W[r][c]    = 0.5f * (L[r][c] - L[c][r]);
            }
        const float tr_deps = deps[0][0] + deps[1][1] + deps[2][2];

        // Physical logarithmic strain volume evolution with scale-isolated realizability bounds (Directive 19)
        const bool is_fluid_water = (mat.material_model == MPMMaterialModel::TaitWater);
        const bool is_energetic_p = (mat.material_model == MPMMaterialModel::JWLProgrammedBurn ||
                                     mat.material_model == MPMMaterialModel::CRESTReactiveBurn ||
                                     mat.material_model == MPMMaterialModel::LeeTarverIgnitionGrowth);
        const bool is_solid_mat = (!is_fluid_water && !is_energetic_p);
        const float V_min_limit = is_solid_mat ? (0.25f * p.V0) : (1.0e-4f * p.V0);
        const float V_max_limit = is_solid_mat ? (3.0f * p.V0)  : (1.0e4f * p.V0);
        const int eff_scheme = (p.transfer_scheme >= 0) ? p.transfer_scheme : ((mat.transfer_scheme >= 0) ? mat.transfer_scheme : static_cast<int>(m_transfer_scheme));
        const float V_prev_step = p.V;
        p.V = std::clamp(p.V * std::exp(std::clamp(tr_deps, -0.5f, 0.5f)), V_min_limit, V_max_limit);
        const bool is_gimp_p = (eff_scheme == static_cast<int>(MPMTransferScheme::GIMP));
        const bool cap_failed_lp_prev = p.has_failed && is_solid_mat && !isConcreteModel(mat.material_model);
        const float V_lp_prev = cap_failed_lp_prev ? std::min(V_prev_step, p.V0) : V_prev_step;
        const float V_lp_cur_pre = cap_failed_lp_prev ? std::min(p.V, p.V0) : p.V;
        if (is_gimp_p && V_lp_cur_pre != V_lp_prev) {
            if (p.lp[0] > 0.0f && p.lp[1] > 0.0f && p.lp[2] > 0.0f && V_lp_prev > 1.0e-30f) {
                float lp_scale = std::cbrt(V_lp_cur_pre / V_lp_prev);
                p.lp[0] *= lp_scale; p.lp[1] *= lp_scale; p.lp[2] *= lp_scale;
            } else {
                float lp_val = 0.5f * std::cbrt(V_lp_cur_pre);
                p.lp[0] = lp_val; p.lp[1] = lp_val; p.lp[2] = lp_val;
            }
        }

        // Thermal Sintering & Solid-State Re-Welding (Healing of fractured metal under hot compression when impact welding is enabled)
        if (m_enable_impact_welding && is_solid_mat && mat.T_melt > mat.T_room &&
            p.temperature >= 0.75f * mat.T_melt && p.temperature < mat.T_melt &&
            p.V < p.V0 && tr_deps <= 1.0e-4f) {
            float d_dev00 = deps[0][0] - tr_deps / 3.0f;
            float d_dev11 = deps[1][1] - tr_deps / 3.0f;
            float d_dev22 = deps[2][2] - tr_deps / 3.0f;
            float deps_eq_sinter = std::sqrt(std::max(0.0f, (2.0f / 3.0f) * (
                d_dev00 * d_dev00 + d_dev11 * d_dev11 + d_dev22 * d_dev22 +
                2.0f * (deps[0][1] * deps[0][1] + deps[0][2] * deps[0][2] + deps[1][2] * deps[1][2]))));
            if (deps_eq_sinter < 0.025f) {
                p.damage = std::max(0.0f, p.damage - 0.15f);
                if (p.damage < 0.50f) {
                    p.has_failed = false;
                }
            }
        }

        const bool dispatch_energetic = is_energetic_p && !p.has_failed && (p.damage < 1.0f);
        if (!dispatch_energetic) {
            Blast::Materials::ConstitutiveState3D<float> st{};
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c)
                    st.sigma[r][c] = p.sigma[r][c];
            st.ep_bar = p.ep_bar;
            st.damage = p.damage;
            st.lambda = p.lambda;
            st.e_internal = p.e_int;
            st.temperature = p.temperature;
            st.has_failed = p.has_failed;
            st.J = p.V / (p.V0 > 1.0e-20f ? p.V0 : 1.0e-20f);

            const bool use_aux = (p.aux_state_idx >= 0 && static_cast<size_t>(p.aux_state_idx) < m_aux_states.size());
            if (use_aux) {
                const auto& aux = m_aux_states[p.aux_state_idx];
                for (int r = 0; r < 3; ++r)
                    for (int c = 0; c < 3; ++c)
                        st.F_total[r][c] = aux.F[r][c];
                for (int k = 0; k < 3; ++k) {
                    st.hill_a[k] = aux.hill_a1[k];
                    st.hill_b[k] = aux.hill_a2[k];
                }
            } else if (mat.material_model == MPMMaterialModel::Hill48Orthotropic) {
                float ax = mat.anisotropy_dir[0], ay = mat.anisotropy_dir[1], az = mat.anisotropy_dir[2];
                float an = std::sqrt(ax * ax + ay * ay + az * az);
                if (an > 1.0e-6f) {
                    st.hill_a[0] = ax / an;
                    st.hill_a[1] = ay / an;
                    st.hill_a[2] = az / an;
                    if (std::abs(st.hill_a[0]) < 0.9f) {
                        st.hill_b[0] = 0.0f; st.hill_b[1] = -st.hill_a[2]; st.hill_b[2] = st.hill_a[1];
                    } else {
                        st.hill_b[0] = st.hill_a[2]; st.hill_b[1] = 0.0f; st.hill_b[2] = -st.hill_a[0];
                    }
                    float bn = std::sqrt(st.hill_b[0]*st.hill_b[0] + st.hill_b[1]*st.hill_b[1] + st.hill_b[2]*st.hill_b[2]);
                    if (bn > 1.0e-6f) { st.hill_b[0] /= bn; st.hill_b[1] /= bn; st.hill_b[2] /= bn; }
                }
            }

            const float h_elem = (mat.cell_dx > 0.0f) ? mat.cell_dx : ((m_dx > 0.0f) ? m_dx : std::cbrt(std::max(1.0e-18f, p.V0)));
            st.ep_nl_prev = p.ep_nl_prev;
            const bool use_nl_cpu = (mat.smooth_plastic_strain > 0) ||
                                    (mat.smooth_plastic_strain < 0 && m_smooth_plastic_strain) ||
                                    (mat.nonlocal_radius > 0.0f);
            const float ep_nl_arg = use_nl_cpu ? ep_smoothed : -1.0f;
            Blast::Materials::ConstitutiveDispatcher3D<float>::step(
                mat, st, deps, W, L, dt, h_elem, p.weibull_factor, true, ep_nl_arg
            );

            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c)
                    p.sigma[r][c] = st.sigma[r][c];
            p.ep_bar = st.ep_bar;
            p.ep_nl_prev = st.ep_nl_prev;
            p.damage = st.damage;
            p.lambda = st.lambda;
            p.e_int = st.e_internal;
            p.temperature = st.temperature;
            p.has_failed = st.has_failed;
            const bool cap_failed_lp_now = p.has_failed && is_solid_mat && !isConcreteModel(mat.material_model);
            if (isHyperelasticModel(mat.material_model)) {
                p.V = std::clamp(st.J * p.V0, V_min_limit, V_max_limit);
                float V_lp_hyper = cap_failed_lp_now ? std::min(p.V, p.V0) : p.V;
                if (is_gimp_p && V_lp_hyper != V_lp_cur_pre) {
                    if (p.lp[0] > 0.0f && p.lp[1] > 0.0f && p.lp[2] > 0.0f && V_lp_cur_pre > 1.0e-30f) {
                        float lp_scale = std::cbrt(V_lp_hyper / V_lp_cur_pre);
                        p.lp[0] *= lp_scale; p.lp[1] *= lp_scale; p.lp[2] *= lp_scale;
                    } else {
                        float lp_val = 0.5f * std::cbrt(V_lp_hyper);
                        p.lp[0] = lp_val; p.lp[1] = lp_val; p.lp[2] = lp_val;
                    }
                }
            } else if (is_gimp_p) {
                const float V_lp_final = cap_failed_lp_now ? std::min(p.V, p.V0) : p.V;
                if (V_lp_final != V_lp_cur_pre) {
                    if (p.lp[0] > 0.0f && p.lp[1] > 0.0f && p.lp[2] > 0.0f && V_lp_cur_pre > 1.0e-30f) {
                        float lp_scale = std::cbrt(V_lp_final / V_lp_cur_pre);
                        p.lp[0] *= lp_scale; p.lp[1] *= lp_scale; p.lp[2] *= lp_scale;
                    } else {
                        float lp_f = 0.5f * std::cbrt(V_lp_final);
                        p.lp[0] = lp_f; p.lp[1] = lp_f; p.lp[2] = lp_f;
                    }
                }
            }
            if (use_aux) {
                auto& aux = m_aux_states[p.aux_state_idx];
                for (int r = 0; r < 3; ++r)
                    for (int c = 0; c < 3; ++c)
                        aux.F[r][c] = st.F_total[r][c];
                for (int k = 0; k < 3; ++k) {
                    aux.hill_a1[k] = st.hill_a[k];
                    aux.hill_a2[k] = st.hill_b[k];
                }
            }
            return;
        }

        // --- Three-Pillar Energetic Material Architecture ---
        // Pillar 1: Solid Reactant EOS (Mie-Grüneisen / Davis Solid)
        // Pillar 2: Reaction Kinetics (Programmed Wavefront / Lee-Tarver 3-Stage ODE / CREST Entropy)
        // Pillar 3: Detonation Products EOS (JWL Product Gas / Davis Detonation Product)
        if (mat.material_model == MPMMaterialModel::CRESTReactiveBurn ||
            mat.material_model == MPMMaterialModel::JWLProgrammedBurn ||
            mat.material_model == MPMMaterialModel::LeeTarverIgnitionGrowth) {

            const float v_rel = std::max(p.V / (p.V0 > 1.0e-20f ? p.V0 : 1.0e-20f), 0.02f);
            float lam_curr = p.lambda;
            float lam_new = lam_curr;

            // Pillar 2: Reaction Kinetics Rate Law
            bool is_crest_kinetics = (mat.burn_model == ReactionKinetics::CRESTEntropy) ||
                                     (mat.material_model == MPMMaterialModel::CRESTReactiveBurn && mat.burn_model != ReactionKinetics::LeeTarverODE);
            bool is_lt_kinetics = (mat.burn_model == ReactionKinetics::LeeTarverODE) ||
                                  (mat.material_model == MPMMaterialModel::LeeTarverIgnitionGrowth && mat.burn_model != ReactionKinetics::CRESTEntropy);

            bool use_davis_solid = (mat.solid_model == SolidReactantEOS::DavisSolid) ||
                                   (mat.material_model == MPMMaterialModel::CRESTReactiveBurn);
            // AWE CREST (finite-strain solid EOS + JWL products + 2-stage rate) when crest_awe_c0 > 0
            const bool awe = is_crest_kinetics && mat.crest_awe_c0 > 0.0f;
            bool use_davis_prod = !awe && ((mat.product_model == DetonationProductEOS::DavisProduct) ||
                                  (mat.material_model == MPMMaterialModel::CRESTReactiveBurn));
            CrestDavis::CRESTSolidParams awe_q{};
            float awe_vtmd = 1.0f;
            if (awe) {
                const float rho0s = (mat.davis_rho0 > 0.0f) ? mat.davis_rho0 : mat.density;
                awe_q = {mat.density, rho0s, mat.crest_awe_K0s, mat.detonation_energy,
                         mat.crest_awe_A1, mat.crest_awe_A2, mat.crest_awe_A3,
                         mat.crest_awe_B1, mat.crest_awe_B2, mat.crest_awe_B3,
                         mat.crest_awe_fc, mat.crest_awe_delta,
                         mat.crest_awe_Gamma1, mat.crest_awe_Gamma2, mat.crest_awe_gamma00, mat.crest_awe_m};
                awe_vtmd = rho0s / mat.density;
            }

            // Thermodynamic state shared by the kinetics (pressure for the rate) and the mixture update.
            // Convention: e_int is total specific energy from the initial state, e_th = e_int - lam*q is the
            // thermal energy of the unreacted phase and e_prod = e_th + q that of the products.
            const float q_heat = use_davis_prod ? mat.davis_q_det : mat.detonation_energy;
            const float rho_ref = (mat.density > 10.0f) ? mat.density : (use_davis_solid ? mat.davis_rho0 : 1630.0f);
            const float e_th_start = p.e_int - lam_curr * q_heat;
            float e_th = e_th_start;
            float e_prod = e_th + q_heat;
            const float p_old = -(p.sigma[0][0] + p.sigma[1][1] + p.sigma[2][2]) / 3.0f;
            // Relative-volume increment of this step (tr_deps is dV/V). PdV work per unit mass = -p dV / rho0.
            const float dv_rel = tr_deps * v_rel;

            const bool use_jwl_reactant = (mat.solid_model == SolidReactantEOS::JWLReactant);
            auto solid_pressure_at = [&](float v) -> float {
                return awe
                    ? static_cast<float>(CrestDavis::computeCRESTSolidPressure(v, std::max(0.0f, e_th), awe_q))
                    : use_jwl_reactant
                    ? JWL::computeJWLReactantPressure(v, e_th, mat.jwlr_A, mat.jwlr_B, mat.jwlr_R1, mat.jwlr_R2, mat.jwlr_omega, mat.jwlr_Cv, mat.jwlr_T0, mat.density)
                    : use_davis_solid
                    ? CrestDavis::computeDavisReactantPressure(v, e_th, mat.davis_c0, mat.davis_s1, mat.davis_gamma0, mat.davis_cv, mat.davis_t0, mat.davis_rho0)
                    : JWL::computeSolidReactantPressure(v, e_th, mat.mg_c0, mat.mg_s, mat.mg_gamma0, mat.density);
            };
            auto product_pressure_at = [&](float v) -> float {
                return awe
                    ? JWL::computeJWLProductPressure(v * awe_vtmd, e_prod, mat.jwl_A, mat.jwl_B, mat.jwl_R1, mat.jwl_R2, mat.jwl_omega, static_cast<float>(awe_q.rho0s))
                    : use_davis_prod
                    ? CrestDavis::computeDavisProductPressure(v, e_prod, mat.davis_a, mat.davis_b, mat.davis_k, mat.davis_vc, mat.davis_pc, mat.davis_q_det, mat.davis_rho0)
                    : JWL::computeJWLProductPressure(v, e_prod, mat.jwl_A, mat.jwl_B, mat.jwl_R1, mat.jwl_R2, mat.jwl_omega, mat.density);
            };
            // Two-phase mixture. Lee-Tarver kinetics use the selectable mixture rule (default: pressure
            // equilibrium with volume additivity); all other reactive models keep the linear blend.
            const Mixture::Rule mix_rule = is_lt_kinetics
                ? static_cast<Mixture::Rule>(mat.mixture_rule) : Mixture::Rule::LinearBlend;
            // Full Lee-Tarver closure: common pressure AND temperature between phases (needs the product heat
            // capacity jwlp_Cv); otherwise pressure-only equilibrium / linear blend.
            const bool use_thermal = is_lt_kinetics && use_jwl_reactant && !awe && !use_davis_prod &&
                                     mix_rule == Mixture::Rule::PressureEquilibrium && mat.jwlp_Cv > 0.0f;
            Mixture::ThermalParams tp{};
            if (use_thermal) {
                tp = {mat.jwlr_A, mat.jwlr_B, mat.jwlr_R1, mat.jwlr_R2, mat.jwlr_omega, mat.jwlr_Cv, mat.jwlr_T0,
                      mat.jwl_A, mat.jwl_B, mat.jwl_R1, mat.jwl_R2, mat.jwl_omega, mat.jwlp_Cv,
                      static_cast<double>(mat.detonation_energy) * mat.density, mat.density};
            }
            auto mixture_at = [&](float lam_mix) -> Mixture::Result {
                if (use_thermal) return Mixture::thermalMixture(static_cast<double>(v_rel), static_cast<double>(lam_mix), static_cast<double>(e_th), tp);
                return Mixture::mixturePressure(mix_rule, static_cast<double>(v_rel), static_cast<double>(lam_mix),
                    [&](double v) { return static_cast<double>(solid_pressure_at(static_cast<float>(v))); },
                    [&](double v) { return static_cast<double>(product_pressure_at(static_cast<float>(v))); });
            };

            if (awe) {
                p.v_min = std::min(p.v_min, v_rel);
                float s_calc = static_cast<float>(CrestDavis::computeCRESTShockEntropy(p.v_min, awe_q));
                p.s_shock = std::max(p.s_shock, s_calc);
                float e_th_trial = std::max(0.0f, p.e_int - lam_curr * mat.detonation_energy);
                float p_curr_comp = -(p.sigma[0][0] + p.sigma[1][1] + p.sigma[2][2]) / 3.0f;
                float p_react_trial = static_cast<float>(CrestDavis::computeCRESTSolidPressure(v_rel, e_th_trial, awe_q));
                float p_eff_comp = (lam_curr <= 1.0e-5f) ? std::max(p_curr_comp, p_react_trial) : p_react_trial;
                if (p_eff_comp > 1.0e6f)
                    p.s_shock = std::max(p.s_shock, static_cast<float>(CrestDavis::computeCRESTShockEntropyFromPressure(p_eff_comp, awe_q)));
                lam_new = static_cast<float>(CrestDavis::advanceAWECRESTProgress(dt, p.s_shock, p.lambda,
                    mat.crest_awe_c0, mat.crest_awe_c1, mat.crest_awe_c2, mat.crest_awe_c3, mat.crest_awe_c6,
                    mat.crest_awe_c8, mat.crest_awe_c9, mat.crest_awe_c10, mat.crest_awe_c11, mat.crest_awe_c12, mat.crest_awe_c13));
            } else if (is_crest_kinetics) {
                p.v_min = std::min(p.v_min, v_rel);
                float s_calc = CrestDavis::computeDavisShockEntropy(p.v_min, mat.davis_c0, mat.davis_s1, mat.davis_gamma0, mat.davis_cv, mat.davis_t0, mat.davis_rho0);
                p.s_shock = std::max(p.s_shock, s_calc);

                float q_heat_trial = use_davis_prod ? mat.davis_q_det : mat.detonation_energy;
                float e_th_trial = std::max(0.0f, p.e_int - lam_curr * q_heat_trial);
                float p_curr_comp = -(p.sigma[0][0] + p.sigma[1][1] + p.sigma[2][2]) / 3.0f;
                float p_react_trial = use_davis_solid
                    ? CrestDavis::computeDavisReactantPressure(v_rel, e_th_trial, mat.davis_c0, mat.davis_s1, mat.davis_gamma0, mat.davis_cv, mat.davis_t0, mat.davis_rho0)
                    : JWL::computeSolidReactantPressure(v_rel, e_th_trial, mat.mg_c0, mat.mg_s, mat.mg_gamma0, mat.density);
                float p_eff_comp = (lam_curr <= 1.0e-5f) ? std::max(p_curr_comp, p_react_trial) : p_react_trial;
                if (p_eff_comp > 1.0e6f) {
                    float s_p = CrestDavis::computeDavisShockEntropyFromPressure(p_eff_comp, mat.davis_c0, mat.davis_s1, mat.davis_cv, mat.davis_t0, mat.davis_rho0);
                    p.s_shock = std::max(p.s_shock, s_p);
                }


                lam_new = CrestDavis::advanceCRESTProgress(dt, p.s_shock, p.lambda, mat.crest_b1, mat.crest_c1, mat.crest_m1, mat.crest_b2, mat.crest_c2, mat.crest_c3, mat.crest_m2, mat.crest_s0, mat.crest_s_threshold);
            } else if (is_lt_kinetics) {
                // Rate pressure: evaluated at the NEW volume (predictor with the old pressure's PdV work) instead
                // of last step's stored stress, removing the one-step lag in the stiff p^y, p^z rate terms.
                e_th = e_th_start - p_old * dv_rel / rho_ref;
                e_prod = e_th + q_heat;
                float p_curr = static_cast<float>(mixture_at(lam_curr).p);
                e_th = e_th_start; e_prod = e_th + q_heat;
                if (!(p_curr > 0.0f)) p_curr = 0.0f;

                lam_new = LeeTarver::advanceLeeTarver(dt, lam_curr, v_rel, p_curr,
                    mat.lt_I, mat.lt_a, mat.lt_b, mat.lt_x, mat.lt_ig_max,
                    mat.lt_G1, mat.lt_c, mat.lt_d, mat.lt_y, mat.lt_growth_max,
                    mat.lt_G2, mat.lt_e, mat.lt_g, mat.lt_z, mat.lt_comp_min);
            } else {
                // Programmed Wavefront Burn
                float t_arr = p.t_arrival;
                float eff_dx = (mat.cell_dx > 0.0f) ? mat.cell_dx : std::max(2.0f * std::cbrt(p.V0), 0.01f);
                float tau_burn = std::max(static_cast<float>(mat.burn_zone_cells) * eff_dx / std::max(mat.det_vel, 100.0f), mat.tau_burn_min);
                float lam_prog = JWL::computeProgrammedProgress(static_cast<float>(m_sim_time), t_arr, tau_burn);
                lam_new = std::max(lam_curr, lam_prog);
            }

            p.lambda = lam_new;
            float d_lam = std::max(0.0f, lam_new - lam_curr);

            // Second-order (trapezoidal) implicit PdV work: e_th_new = e_th0 - 0.5 (p_old + p_new) dV / rho0,
            // with p_new = p_mix(e_th_new) closed by 3 fixed-point iterations. Work is applied in BOTH
            // compression and expansion (expanding gas must cool).
            Mixture::Result mix = mixture_at(lam_new);

            // Artificial bulk viscosity (von Neumann-Richtmyer + Landshoff linear term), same form and
            // coefficients as the GPU reactive path and the FEM solver; active only under compression:
            //   q = rho * ( b1 * c * h * |tr D| + b2 * h^2 * (tr D)^2 ),  h = V_p^(1/3)
            // It is a stress (not thermodynamic pressure): it enters sigma and the energy balance (it
            // dissipates into heat) but NOT the reaction rate, which sees the thermodynamic pressure.
            float q_visc = 0.0f;
            {
                const float tr_D = tr_deps / std::max(1.0e-12f, dt);
                if (tr_D < 0.0f) {
                    const float rho_cur = rho_ref / v_rel;
                    const float h_elem = std::cbrt(p.V);
                    const float p_prod_q = product_pressure_at(static_cast<float>(mix.v_p));
                    float c_solid;
                    if (use_jwl_reactant) c_solid = JWL::computeJWLReactantSoundSpeed(v_rel, e_th, mat.jwlr_A, mat.jwlr_B, mat.jwlr_R1, mat.jwlr_R2, mat.jwlr_omega, mat.jwlr_Cv, mat.jwlr_T0, mat.density);
                    else c_solid = use_davis_solid ? mat.davis_c0 : mat.mg_c0;
                    const float c_prod = JWL::computeJWLSoundSpeed(v_rel, std::max(p_prod_q, 1.0f), mat.jwl_A, mat.jwl_B, mat.jwl_R1, mat.jwl_R2, mat.jwl_omega, rho_ref);
                    const float c_mix = (1.0f - lam_new) * std::max(c_solid, 0.0f) + lam_new * c_prod;
                    const float b1 = mat.bulk_viscosity_b1 > 0.0f ? mat.bulk_viscosity_b1 : 0.06f;
                    const float b2 = mat.bulk_viscosity_b2 > 0.0f ? mat.bulk_viscosity_b2 : 1.20f;
                    const float M_comp = h_elem * std::fabs(tr_D) / std::max(1.0f, c_mix);
                    const float b1_eff = (M_comp > 0.02f) ? b1 : (b1 * 50.0f * M_comp);
                    const float b2_eff = (M_comp > 0.05f) ? b2 : (b2 * 20.0f * M_comp);
                    q_visc = rho_cur * (b1_eff * c_mix * h_elem * std::fabs(tr_D) + b2_eff * h_elem * h_elem * tr_D * tr_D);
                    const float q_max = 1.5f * rho_cur * c_mix * std::min(2500.0f, h_elem * std::fabs(tr_D));
                    q_visc = std::min(q_max, q_visc);
                }
            }
            {
                float p_prev = static_cast<float>(mix.p);
                for (int it = 0; it < 3; ++it) {
                    // p_old is the previous TOTAL stress pressure (thermodynamic + viscous); the new total adds q_visc.
                    e_th = e_th_start - 0.5f * (p_old + p_prev + q_visc) * dv_rel / rho_ref;
                    e_prod = e_th + q_heat;
                    mix = mixture_at(lam_new);
                    p_prev = static_cast<float>(mix.p);
                }
            }
            float p_mix = static_cast<float>(mix.p);
            if (!std::isfinite(p_mix)) p_mix = 0.0f;   // numerical guard only; tension is physical and is NOT clipped
            [[maybe_unused]] const float p_solid = solid_pressure_at(static_cast<float>(mix.v_s));
            [[maybe_unused]] const float p_prod = product_pressure_at(static_cast<float>(mix.v_p));

            // e_int_new = e_int + d_lam*q + dE_work  =>  e_th_new = e_th_start + dE_work (consistent with e_th = e_int - lam q)
            const float de_work = e_th - e_th_start;
            const float de_chem = d_lam * q_heat;
            p.e_int += de_work + de_chem;

            if (use_thermal) {
                p.temperature = static_cast<float>(mix.T);
            } else if (use_jwl_reactant && !awe) {
                p.temperature = JWL::computeJWLReactantTemperature(v_rel, e_th, mat.jwlr_A, mat.jwlr_B, mat.jwlr_R1, mat.jwlr_R2, mat.jwlr_Cv, mat.jwlr_T0, mat.density);
            } else {
                float cv_eff = use_davis_solid ? (mat.davis_cv > 1.0f ? mat.davis_cv : 1000.0f) : (mat.Cp > 1.0f ? mat.Cp : 1000.0f);
                float t0_eff = use_davis_solid ? mat.davis_t0 : mat.T_room;
                p.temperature = t0_eff + p.e_int / cv_eff;
            }

            // Deviatoric shear stress relaxation with radial return plasticity
            float sig_base[3][3];
            rotate_stress_cayley_3d(p.sigma, W, dt, sig_base);

            const float E_mod    = mat.youngs_modulus;
            const float nu_val   = mat.poissons_ratio;
            const float mu_shear = E_mod / (2.0f * (1.0f + nu_val));   // solid-phase shear modulus (unscaled)
            // Phase scaling: the stored deviator is rescaled ONLY by the change in solid fraction this step,
            // then the solid-phase increment is added with weight (1 - lam_new).
            const float solid_ratio = (1.0f - lam_new) / std::max(1.0f - lam_curr, 1.0e-6f);

            float deps_dev[3][3];
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c) {
                    deps_dev[r][c] = deps[r][c];
                    if (r == c) deps_dev[r][c] -= tr_deps / 3.0f;
                }

            float s_trial[3][3];
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c)
                    s_trial[r][c] = solid_ratio * sig_base[r][c] + (1.0f - lam_new) * 2.0f * mu_shear * deps_dev[r][c];

            float p_s = -(s_trial[0][0] + s_trial[1][1] + s_trial[2][2]) / 3.0f;
            for (int r = 0; r < 3; ++r)
                s_trial[r][r] += p_s;

            // Radial return plasticity for solid phase
            float s_mag_sq = 0.0f;
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c)
                    s_mag_sq += s_trial[r][c] * s_trial[r][c];
            float q_trial = std::sqrt(1.5f * s_mag_sq);
            float q_yield = (1.0f - lam_new) * (mat.yield_stress > 1.0e5f ? mat.yield_stress : 100.0e6f);
            if (q_trial > q_yield && q_trial > 1.0e-6f) {
                float scale = q_yield / q_trial;
                for (int r = 0; r < 3; ++r)
                    for (int c = 0; c < 3; ++c)
                        s_trial[r][c] *= scale;
            }

            for (int r = 0; r < 3; ++r)
                s_trial[r][r] -= (p_mix + q_visc);
            p.sigma = s_trial;
            return;
        }

}

void MPMSolver3D::updateStressState(float dt) {
    ensureAuxParticleStates();
    const size_t num_particles = m_particles.size();
    #pragma omp parallel for schedule(dynamic, 64)
    for (size_t p_idx = 0; p_idx < num_particles; ++p_idx) {
        auto& p = m_particles[p_idx];
        const auto& mat = getMaterialTable(p.object_id);
        float L[3][3];
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c)
                L[r][c] = p.L_grad[r][c];
        updateParticleStress(p, dt, L, mat);
    }
}

float MPMSolver3D::computeStepSize(float cfl) const {
    if (m_particles.empty()) return 1.0e-6f;
    float max_speed = 100.0f;
    const size_t num_particles = m_particles.size();

    #pragma omp parallel for reduction(max:max_speed) schedule(static)
    for (size_t p_idx = 0; p_idx < num_particles; ++p_idx) {
        const auto& p = m_particles[p_idx];
        if (p.state == 2 || p.m <= 0.0f) continue;
        if (std::isnan(p.v[0]) || std::isnan(p.v[1]) || std::isnan(p.v[2])) continue;
        const auto& mat = getMaterialTable(p.object_id);
        float c_s = 0.0f;
        if (mat.material_model == MPMMaterialModel::CRESTReactiveBurn ||
            mat.material_model == MPMMaterialModel::JWLProgrammedBurn ||
            mat.material_model == MPMMaterialModel::LeeTarverIgnitionGrowth) {
            float C0 = (mat.solid_model == SolidReactantEOS::DavisSolid) ? mat.davis_c0 : (mat.mg_c0 > 100.0f ? mat.mg_c0 : 2500.0f);
            if (mat.solid_model == SolidReactantEOS::JWLReactant) {
                const float v_rel_c = std::max(p.V / (p.V0 > 1.0e-20f ? p.V0 : 1.0e-20f), 0.02f);
                const float e_th_c = p.e_int - p.lambda * mat.detonation_energy;
                C0 = JWL::computeJWLReactantSoundSpeed(v_rel_c, e_th_c, mat.jwlr_A, mat.jwlr_B, mat.jwlr_R1, mat.jwlr_R2, mat.jwlr_omega, mat.jwlr_Cv, mat.jwlr_T0, mat.density);
            }
            float c_det = (mat.product_model == DetonationProductEOS::DavisProduct) ? ((mat.davis_pc > 1.0e6f) ? 7500.0f : 6000.0f) : (mat.det_vel > 1000.0f ? mat.det_vel : 6930.0f);
            float lam = p.lambda;
            if (lam >= 1.0f) {
                float v_rel = std::max(p.V / (p.V0 > 1.0e-20f ? p.V0 : 1.0e-20f), 0.02f);
                float p_p = -0.33333334f * (p.sigma[0][0] + p.sigma[1][1] + p.sigma[2][2]);
                p_p = std::max(1.0f, p_p);
                bool use_davis_solid = (mat.solid_model == SolidReactantEOS::DavisSolid) || (mat.material_model == MPMMaterialModel::CRESTReactiveBurn);
                bool use_davis_prod = (mat.product_model == DetonationProductEOS::DavisProduct) || (mat.material_model == MPMMaterialModel::CRESTReactiveBurn);
                float rho_ref = (mat.density > 10.0f) ? mat.density : (use_davis_solid ? mat.davis_rho0 : 1630.0f);
                if (use_davis_prod) {
                    float gamma_eff = mat.davis_k + 1.0f;
                    float rho_cur = rho_ref / v_rel;
                    c_s = std::sqrt(std::max(100.0f, gamma_eff * p_p / rho_cur));
                } else {
                    c_s = JWL::computeJWLSoundSpeed(v_rel, p_p, mat.jwl_A, mat.jwl_B, mat.jwl_R1, mat.jwl_R2, mat.jwl_omega, rho_ref);
                }
            } else if (lam > 0.0f) {
                c_s = c_det;
            } else {
                c_s = C0;
            }
        } else {
            float J_val = p.V / (p.V0 > 1.0e-20f ? p.V0 : 1.0e-20f);
            float p_p = -0.33333334f * (p.sigma[0][0] + p.sigma[1][1] + p.sigma[2][2]);
            c_s = Blast::Materials::computeInstantaneousSoundSpeed<float>(mat, J_val, p_p, p.e_int);
        }
        if (std::isnan(c_s) || std::isinf(c_s)) continue;
        float v_mag = std::sqrt(p.v[0] * p.v[0] + p.v[1] * p.v[1] + p.v[2] * p.v[2]);
        v_mag = std::min(25000.0f, v_mag);
        float total_speed = c_s + v_mag;
        if (total_speed > max_speed) max_speed = total_speed;
    }
    float min_h = std::min({m_dx, m_dy, m_dz});
    float dt_crit = min_h / max_speed;
    float stability_factor = 1.0f / std::sqrt(3.0f); // 3D Courant stability factor (~0.577)
    return std::max(1.0e-8f, cfl * stability_factor * dt_crit);
}

void MPMSolver3D::storeFSIForces() {
    const size_t active_limit = m_sparse_grid_mode
        ? std::min(m_grid.size(), m_active_tiles.size() * static_cast<size_t>(MPMGridView3D::TILE_NODES))
        : m_grid.size();
    m_f_ext_fsi.resize(active_limit * 3, 0.0f);
    for (size_t i = 0; i < active_limit; ++i) {
        m_f_ext_fsi[i * 3 + 0] = m_grid[i].f_ext[0];
        m_f_ext_fsi[i * 3 + 1] = m_grid[i].f_ext[1];
        m_f_ext_fsi[i * 3 + 2] = m_grid[i].f_ext[2];
    }
}

void MPMSolver3D::restoreFSIForces() {
    const size_t n_restore = std::min(m_grid.size(), m_f_ext_fsi.size() / 3);
    for (size_t i = 0; i < n_restore; ++i) {
        m_grid[i].f_ext[0] = m_f_ext_fsi[i * 3 + 0];
        m_grid[i].f_ext[1] = m_f_ext_fsi[i * 3 + 1];
        m_grid[i].f_ext[2] = m_f_ext_fsi[i * 3 + 2];
    }
}

void MPMSolver3D::clearFSIForces() {
    m_f_ext_fsi.clear();
}

void MPMSolver3D::stepWithDt(float dt, bool run_p2g) {
    if (m_particles.empty()) return;
    for (auto& mat : m_material_tables) {
        mat.synchronizePillars();
    }
    ensureAuxParticleStates();
    m_last_dt = dt;
    m_sim_time += static_cast<double>(dt);
    m_step_count++;

    auto doGridKinematics = [this](float sub_dt) {
        if (m_contact_method == MPMContactMethod::MultiVelocityBardenhagen) {
            updateGridKinematicsBardenhagen(sub_dt);
        } else {
            updateGridKinematics(sub_dt);
        }
        applyGridThermalConduction(sub_dt);
        if (m_grid_kinematics_callback) {
            m_grid_kinematics_callback(sub_dt);
        }
    };

    auto applyGravityToGrid = [this]() {
        if (m_has_gravity) {
            const size_t active_limit = m_sparse_grid_mode
                ? std::min(m_grid.size(), m_active_tiles.size() * static_cast<size_t>(MPMGridView3D::TILE_NODES))
                : m_grid.size();
            for (size_t idx = 0; idx < active_limit; ++idx) {
                auto& node = m_grid[idx];
                if (node.m > MPMGridNode3D::MIN_MASS) {
                    node.f_ext[0] += node.m * m_gravity[0];
                    node.f_ext[1] += node.m * m_gravity[1];
                    node.f_ext[2] += node.m * m_gravity[2];
                }
            }
        }
    };

    if (m_time_scheme == MPMTimeIntegrationScheme::RK2) {
        // --- 2nd-Order Midpoint RK2 Scheme ---
        // 1. Predictor Stage (Half-step dt/2)
        if (run_p2g) {
            m_f_ext_fsi.clear();
            const size_t active_limit = m_sparse_grid_mode
                ? std::min(m_grid.size(), m_active_tiles.size() * static_cast<size_t>(MPMGridView3D::TILE_NODES))
                : m_grid.size();
            for (size_t idx = 0; idx < active_limit; ++idx) {
                m_grid[idx].f_ext[0] = 0.0f; m_grid[idx].f_ext[1] = 0.0f; m_grid[idx].f_ext[2] = 0.0f;
            }
            particleToGrid();
        }
        if (!m_f_ext_fsi.empty()) {
            restoreFSIForces();
        }
        applyGravityToGrid();
        doGridKinematics(0.5f * dt);
        gridToParticleAndStress(0.5f * dt);

        // 2. Corrector Stage: full step from t^{n+1/2} state to t^{n+1}
        // Grid kinematics uses full dt for acceleration; particles advance by dt/2
        // (midpoint rule: position updated once at dt/2 in predictor, once at dt/2 here).
        particleToGrid();
        if (!m_f_ext_fsi.empty()) {
            restoreFSIForces();
            m_f_ext_fsi.clear();
        }
        applyGravityToGrid();
        doGridKinematics(dt);
        updateDetonators(dt);
        gridToParticleAndStress(dt * 0.5f);
    } else {
        // --- 2nd-Order Symplectic Staggered Leapfrog / USL (Single-pass) ---
        if (run_p2g) {
            m_f_ext_fsi.clear();
            const size_t active_limit = m_sparse_grid_mode
                ? std::min(m_grid.size(), m_active_tiles.size() * static_cast<size_t>(MPMGridView3D::TILE_NODES))
                : m_grid.size();
            for (size_t idx = 0; idx < active_limit; ++idx) {
                m_grid[idx].f_ext[0] = 0.0f; m_grid[idx].f_ext[1] = 0.0f; m_grid[idx].f_ext[2] = 0.0f;
            }
            particleToGrid();
        }
        if (!m_f_ext_fsi.empty()) {
            restoreFSIForces();
            m_f_ext_fsi.clear();
        }
        applyGravityToGrid();
        
        if (m_time_scheme == MPMTimeIntegrationScheme::USF) {
            // USF: Update Stress First
            doGridKinematics(dt);
            updateDetonators(dt);
            gridToParticleAndStress(dt);
        } else {
            // USL: Update Stress Last (default)
            doGridKinematics(dt);
            updateDetonators(dt);
            gridToParticleAndStress(dt);
        }
    }

    // 3. Resolve Discrete Element (DEM) Contact & Collisions
    if (m_contact_method == MPMContactMethod::SubGridDEM || m_enable_dem_contact) {
        evaluateDEMContact(dt);
    }

    if (m_step_count % 10 == 0) {
        updateFragmentClusters();
    }
}

void MPMSolver3D::evaluateDEMContact(float dt) {
    if ((!m_enable_dem_contact && m_contact_method != MPMContactMethod::SubGridDEM) || m_particles.empty() || dt <= 1.0e-12f) return;

    const size_t num_particles = m_particles.size();
    if (m_dem_particle_next.size() < num_particles) {
        m_dem_particle_next.resize(num_particles, -1);
    }

    constexpr uint32_t HASH_TABLE_SIZE = 65536u;
    if (m_dem_cell_head.size() != HASH_TABLE_SIZE) {
        m_dem_cell_head.assign(HASH_TABLE_SIZE, -1);
    } else {
        std::fill(m_dem_cell_head.begin(), m_dem_cell_head.end(), -1);
    }

    // Determine spatial hash bin size: twice the characteristic grid cell spacing
    float max_cell_size = std::max({m_dx, m_dy, m_dz});
    if (max_cell_size < 1.0e-4f) max_cell_size = 0.02f;
    float h_bin = std::max(max_cell_size, 1.25f * m_dem_contact_scale * max_cell_size);
    float inv_h_bin = 1.0f / h_bin;

    auto hashCoords = [](int cx, int cy, int cz) -> uint32_t {
        return ((static_cast<uint32_t>(cx) * 73856093u) ^
                (static_cast<uint32_t>(cy) * 19349663u) ^
                (static_cast<uint32_t>(cz) * 83492791u)) & (HASH_TABLE_SIZE - 1u);
    };

    // Pass 1: Insert all active particles into uniform spatial hash table
    for (size_t i = 0; i < num_particles; ++i) {
        const auto& p = m_particles[i];
        if (p.state == 2 || p.m <= 0.0f) {
            m_dem_particle_next[i] = -1;
            continue;
        }

        int cx = static_cast<int>(std::floor((p.x[0] - m_xmin) * inv_h_bin));
        int cy = static_cast<int>(std::floor((p.x[1] - m_ymin) * inv_h_bin));
        int cz = static_cast<int>(std::floor((p.x[2] - m_zmin) * inv_h_bin));

        uint32_t bucket = hashCoords(cx, cy, cz);
        m_dem_particle_next[i] = m_dem_cell_head[bucket];
        m_dem_cell_head[bucket] = static_cast<int>(i);
    }

    const float contact_scale = std::max(0.1f, m_dem_contact_scale);
    const float restitution   = std::clamp(m_dem_restitution, 0.0f, 1.0f);
    const float friction_coef = std::max(0.0f, m_dem_friction);
    const float min_h = std::min({m_dx, m_dy, m_dz});

    // Pass 2: Evaluate pairwise kinematic impulse contact across 27 neighbor bins
    #pragma omp parallel for schedule(dynamic, 64)
    for (size_t i = 0; i < num_particles; ++i) {
        auto& p = m_particles[i];
        if (p.state == 2 || p.m <= 0.0f) continue;
        if (p.object_id >= 0 && static_cast<size_t>(p.object_id) < m_material_tables.size()) {
            if (m_material_tables[p.object_id].material_model == MPMMaterialModel::TaitWater) continue;
        }

        float p_vx = p.v[0];
        float p_vy = p.v[1];
        float p_vz = p.v[2];
        float total_dv_p = 0.0f;

        int cx = static_cast<int>(std::floor((p.x[0] - m_xmin) * inv_h_bin));
        int cy = static_cast<int>(std::floor((p.x[1] - m_ymin) * inv_h_bin));
        int cz = static_cast<int>(std::floor((p.x[2] - m_zmin) * inv_h_bin));

        float r_p = (p.contact_radius > 1.0e-6f) ? p.contact_radius : (0.5f * std::cbrt(std::max(1.0e-18f, p.V0)));

        for (int dz_idx = -1; dz_idx <= 1; ++dz_idx) {
            for (int dy_idx = -1; dy_idx <= 1; ++dy_idx) {
                for (int dx_idx = -1; dx_idx <= 1; ++dx_idx) {
                    uint32_t bucket = hashCoords(cx + dx_idx, cy + dy_idx, cz + dz_idx);
                    int j = m_dem_cell_head[bucket];

                    while (j != -1) {
                        // Symmetric pair filtering: evaluate pair (i, j) only when i < j
                        if (static_cast<size_t>(j) > i) {
                            auto& q = m_particles[j];
                            if (q.state != 2 && q.m > 0.0f) {
                                if (q.object_id >= 0 && static_cast<size_t>(q.object_id) < m_material_tables.size()) {
                                    if (m_material_tables[q.object_id].material_model == MPMMaterialModel::TaitWater) {
                                        j = m_dem_particle_next[j];
                                        continue;
                                    }
                                }
                                // Multi-scenario material eligibility filter:
                                // Intra-object contact is strictly excluded to prevent continuum popcorn fragmentation
                                if (p.object_id != q.object_id) {
                                    auto isGasParticle = [this](const MPMParticle3D& pt) -> bool {
                                        if (pt.state == 1) return true;
                                        if (pt.object_id >= 0 && static_cast<size_t>(pt.object_id) < m_material_tables.size()) {
                                            const auto& mat = m_material_tables[pt.object_id];
                                            bool is_energetic = (mat.material_model == MPMMaterialModel::CRESTReactiveBurn ||
                                                                 mat.material_model == MPMMaterialModel::JWLProgrammedBurn ||
                                                                 mat.material_model == MPMMaterialModel::LeeTarverIgnitionGrowth);
                                            if (is_energetic) return pt.lambda > 0.5f;
                                        }
                                        return false;
                                    };

                                    bool p_is_gas = isGasParticle(p);
                                    bool q_is_gas = isGasParticle(q);
                                    bool p_is_solid = !p_is_gas;
                                    bool q_is_solid = !q_is_gas;

                                    bool eligible = false;
                                    if (m_dem_contact_mode == MPMDEMContactMode::GasSolidOnly) {
                                        eligible = (p_is_gas && q_is_solid) || (p_is_solid && q_is_gas);
                                    } else if (m_dem_contact_mode == MPMDEMContactMode::BallisticAndGas) {
                                        bool is_gas_solid = (p_is_gas && q_is_solid) || (p_is_solid && q_is_gas);
                                        bool is_solid_solid = p_is_solid && q_is_solid;
                                        eligible = is_gas_solid || is_solid_solid;
                                    } else { // AllDynamic
                                        eligible = true;
                                    }

                                    if (eligible) {
                                        float r_q = (q.contact_radius > 1.0e-6f) ? q.contact_radius : (0.5f * std::cbrt(std::max(1.0e-18f, q.V0)));
                                        float R_sum = contact_scale * (r_p + r_q);
                                        float R_sum_sq = R_sum * R_sum;

                                        float rx = p.x[0] - q.x[0];
                                        float ry = p.x[1] - q.x[1];
                                        float rz = p.x[2] - q.x[2];
                                        float dist_sq = rx * rx + ry * ry + rz * rz;

                                        if (dist_sq < R_sum_sq && dist_sq > 1.0e-14f) {
                                            float dist = std::sqrt(dist_sq);
                                            float inv_dist = 1.0f / dist;
                                            float nx = rx * inv_dist;
                                            float ny = ry * inv_dist;
                                            float nz = rz * inv_dist;

                                            // Relative velocity v_rel = v_p - v_q
                                            float vx_rel = p_vx - q.v[0];
                                            float vy_rel = p_vy - q.v[1];
                                            float vz_rel = p_vz - q.v[2];

                                            float v_n = vx_rel * nx + vy_rel * ny + vz_rel * nz;

                                            // Strict Approach Velocity Gate:
                                            // Only dynamic active approach faster than threshold generates impulse.
                                            // Static proximity at rest (v_n >= 0 or |v_n| <= v_thresh) generates IDENTICALLY ZERO force!
                                            if (v_n < -m_dem_velocity_threshold) {
                                                // Reduced effective mass: mu = (m_p * m_q) / (m_p + m_q)
                                                float m_eff = (p.m * q.m) / (p.m + q.m);

                                                float target_vn = - restitution * v_n;
                                                float dv_n = target_vn - v_n;
                                                float max_dvn = (1.0f + restitution) * (-v_n);
                                                dv_n = std::min(std::max(dv_n, 0.0f), max_dvn);
                                                float J_n = m_eff * dv_n;

                                                if (J_n > 0.0f) {
                                                    // Tangential Coulomb friction
                                                    float v_tx = vx_rel - v_n * nx;
                                                    float v_ty = vy_rel - v_n * ny;
                                                    float v_tz = vz_rel - v_n * nz;
                                                    float v_t_mag = std::sqrt(v_tx * v_tx + v_ty * v_ty + v_tz * v_tz);

                                                    float J_tx = 0.0f, J_ty = 0.0f, J_tz = 0.0f;
                                                    if (v_t_mag > 1.0e-5f && friction_coef > 0.0f) {
                                                        float J_t_limit = std::min(friction_coef * J_n, m_eff * v_t_mag);
                                                        float inv_vt = J_t_limit / v_t_mag;
                                                        J_tx = v_tx * inv_vt;
                                                        J_ty = v_ty * inv_vt;
                                                        J_tz = v_tz * inv_vt;
                                                    }

                                                    // Total impulse on particle p: J_total = J_n * n - J_t
                                                    float Jx = J_n * nx - J_tx;
                                                    float Jy = J_n * ny - J_ty;
                                                    float Jz = J_n * nz - J_tz;

                                                    float inv_mp = 1.0f / p.m;
                                                    float inv_mq = 1.0f / q.m;

                                                    float dv_p_x = Jx * inv_mp;
                                                    float dv_p_y = Jy * inv_mp;
                                                    float dv_p_z = Jz * inv_mp;

                                                    float dv_mag_p = std::sqrt(dv_p_x * dv_p_x + dv_p_y * dv_p_y + dv_p_z * dv_p_z);
                                                    float cell_dx = std::min({m_dx, m_dy, m_dz});
                                                    if (cell_dx < 1.0e-4f) cell_dx = 0.004f;
                                                    float dv_limit = std::min(std::abs(v_n), 0.5f * (cell_dx / std::max(dt, 1.0e-12f)));
                                                    if (dv_mag_p > dv_limit && dv_mag_p > 1.0e-7f) {
                                                        float scale = dv_limit / dv_mag_p;
                                                        dv_p_x *= scale;
                                                        dv_p_y *= scale;
                                                        dv_p_z *= scale;
                                                        Jx *= scale;
                                                        Jy *= scale;
                                                        Jz *= scale;
                                                    }

                                                    #pragma omp atomic
                                                    p.v[0] += dv_p_x;
                                                    #pragma omp atomic
                                                    p.v[1] += dv_p_y;
                                                    #pragma omp atomic
                                                    p.v[2] += dv_p_z;

                                                    #pragma omp atomic
                                                    q.v[0] -= Jx * inv_mq;
                                                    #pragma omp atomic
                                                    q.v[1] -= Jy * inv_mq;
                                                    #pragma omp atomic
                                                    q.v[2] -= Jz * inv_mq;

                                                    p_vx += dv_p_x;
                                                    p_vy += dv_p_y;
                                                    p_vz += dv_p_z;
                                                    total_dv_p += std::sqrt(dv_p_x * dv_p_x + dv_p_y * dv_p_y + dv_p_z * dv_p_z);
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        j = m_dem_particle_next[j];
                    }
                }
            }
        }

        if (total_dv_p > 25.0f) {
            float relax = std::max(0.2f, 1.0f - (total_dv_p - 25.0f) * 0.005f);
            for (int r = 0; r < 3; ++r) {
                for (int c = 0; c < 3; ++c) {
                    p.B[r][c] *= relax;
                }
            }
        }
    }
}

void MPMSolver3D::updateFragmentClusters() {
    float clump_r = 0.015f;
    float clump_r_sq = clump_r * clump_r;
    float inv_clump = 1.0f / clump_r;

    std::unordered_map<int64_t, std::vector<size_t>> hash_grid;
    std::vector<size_t> failed_indices;
    failed_indices.reserve(m_particles.size() / 4);

    for (size_t i = 0; i < m_particles.size(); ++i) {
        if (m_particles[i].state == 1 || m_particles[i].has_failed) {
            failed_indices.push_back(i);
            int64_t h = (static_cast<int64_t>(std::floor(m_particles[i].x[0] * inv_clump)) * 73856093) ^
                        (static_cast<int64_t>(std::floor(m_particles[i].x[1] * inv_clump)) * 19349663) ^
                        (static_cast<int64_t>(std::floor(m_particles[i].x[2] * inv_clump)) * 83492791);
            hash_grid[h].push_back(i);
            m_particles[i].cluster_id = 0;
        }
    }

    int next_cluster_id = 1;
    for (size_t idx : failed_indices) {
        if (m_particles[idx].cluster_id != 0) continue;
        int current_id = next_cluster_id++;
        m_particles[idx].cluster_id = current_id;

        std::vector<size_t> queue = { idx };
        size_t head = 0;
        while (head < queue.size() && queue.size() < 64) {
            size_t curr = queue[head++];
            int64_t bx = static_cast<int64_t>(std::floor(m_particles[curr].x[0] * inv_clump));
            int64_t by = static_cast<int64_t>(std::floor(m_particles[curr].x[1] * inv_clump));
            int64_t bz = static_cast<int64_t>(std::floor(m_particles[curr].x[2] * inv_clump));

            for (int64_t dx = -1; dx <= 1; ++dx) {
                for (int64_t dy = -1; dy <= 1; ++dy) {
                    for (int64_t dz = -1; dz <= 1; ++dz) {
                        int64_t h = ((bx + dx) * 73856093) ^ ((by + dy) * 19349663) ^ ((bz + dz) * 83492791);
                        auto it = hash_grid.find(h);
                        if (it == hash_grid.end()) continue;
                        for (size_t neighbor : it->second) {
                            if (m_particles[neighbor].cluster_id == 0) {
                                float dist_sq = (m_particles[curr].x[0] - m_particles[neighbor].x[0])*(m_particles[curr].x[0] - m_particles[neighbor].x[0]) +
                                                (m_particles[curr].x[1] - m_particles[neighbor].x[1])*(m_particles[curr].x[1] - m_particles[neighbor].x[1]) +
                                                (m_particles[curr].x[2] - m_particles[neighbor].x[2])*(m_particles[curr].x[2] - m_particles[neighbor].x[2]);
                                if (dist_sq <= clump_r_sq) {
                                    m_particles[neighbor].cluster_id = current_id;
                                    queue.push_back(neighbor);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

void MPMSolver3D::initMaterialHeterogeneity(int obj_id) {
    if (obj_id < 0 || obj_id >= static_cast<int>(m_material_tables.size())) return;
    auto& mat = m_material_tables[obj_id];
    // Effective scheme: an explicit material/object scheme is ALWAYS honoured; only 'inherit' (<0) falls back to the
    // domain scheme. (A previous rule silently rewrote an explicit material-level BSpline to the domain scheme,
    // which made the effective scheme impossible to predict from the UI - removed. Legacy models are migrated by
    // the frontend, see frontend/src/transfer-scheme.ts.)
    int eff_ts = mat.transfer_scheme;
    if (eff_ts < 0) {
        eff_ts = static_cast<int>(m_transfer_scheme);
    }
    mat.transfer_scheme = eff_ts;
    for (auto& p : m_particles) {
        if (p.object_id == obj_id) {
            p.transfer_scheme = eff_ts;
            if (mat.enable_heterogeneity && mat.weibull_modulus > 0.001f) {
                p.weibull_factor = computeWeibullFactor(p.x[0], p.x[1], p.x[2], p.V0, mat.weibull_modulus, mat.weibull_scale, mat.weibull_ref_volume);
            } else {
                p.weibull_factor = 1.0f;
            }
        }
    }
}

void MPMSolver3D::seedMottGradyFragments(int obj_id) {
    (void)obj_id;
}

void MPMSolver3D::step(float cfl) {
    if (m_particles.empty()) return;
    for (auto& mat : m_material_tables) {
        mat.synchronizePillars();
    }
    float dt = computeStepSize(cfl);
    if (m_step_count == 0) {
        dt = 0.5f * dt;
    } else {
        dt = std::min(dt, 1.5f * (m_last_dt > 0.0f ? m_last_dt : dt));
    }
    m_last_cfl = cfl;
    stepWithDt(dt);
}

MPMVTKSnapshot3D MPMSolver3D::extractVTKSnapshot(bool has_vel, bool has_stress, bool has_strain, bool has_damage, bool has_temp, bool has_pressure, bool has_material_id, bool has_object_id, bool has_particle_density) const {
    MPMVTKSnapshot3D snap;
    size_t count = m_particles.size();
    snap.num_particles = static_cast<int>(count);
    snap.has_vel = has_vel;
    snap.has_stress = has_stress;
    snap.has_strain = has_strain;
    snap.has_damage = has_damage;
    snap.has_temp = has_temp;
    snap.has_pressure = has_pressure;
    snap.has_material_id = has_material_id;
    snap.has_object_id = has_object_id;
    snap.has_particle_density = has_particle_density;

    if (count == 0) return snap;

    snap.points.resize(count * 3);
    if (has_vel) snap.vel.resize(count * 3);
    if (has_stress) snap.von_mises.resize(count);
    if (has_pressure) snap.pressure.resize(count);
    if (has_strain) snap.ep_bar.resize(count);
    if (has_damage) snap.damage.resize(count);
    if (has_temp) snap.temp.resize(count);
    if (has_object_id) snap.obj_id.resize(count);
    if (has_material_id) snap.material_id.resize(count);
    if (has_particle_density) snap.particle_density.resize(count);

    if (has_particle_density && m_sparse_grid_mode && m_active_tiles.empty() &&
        m_nx > 0 && m_ny > 0 && m_nz > 0 && m_dx > 0.0f && m_dy > 0.0f && m_dz > 0.0f) {
        const size_t total_logical_tiles = static_cast<size_t>(m_ntx) * m_nty * m_ntz;
        if (m_tile_table.size() != total_logical_tiles) {
            m_tile_table.assign(total_logical_tiles, -1);
        }
        for (const auto& p : m_particles) {
            if (p.state == 2 || p.m <= 0.0f) continue;
            const int cx = std::clamp(static_cast<int>(std::floor((p.x[0] - m_xmin) / m_dx)), 0, m_nx - 1);
            const int cy = std::clamp(static_cast<int>(std::floor((p.x[1] - m_ymin) / m_dy)), 0, m_ny - 1);
            const int cz = std::clamp(static_cast<int>(std::floor((p.x[2] - m_zmin) / m_dz)), 0, m_nz - 1);
            const int tx_lo = std::max(0, cx - 1) >> MPMGridView3D::TILE_SHIFT;
            const int tx_hi = std::min(m_nx - 1, cx + 1) >> MPMGridView3D::TILE_SHIFT;
            const int ty_lo = std::max(0, cy - 1) >> MPMGridView3D::TILE_SHIFT;
            const int ty_hi = std::min(m_ny - 1, cy + 1) >> MPMGridView3D::TILE_SHIFT;
            const int tz_lo = std::max(0, cz - 1) >> MPMGridView3D::TILE_SHIFT;
            const int tz_hi = std::min(m_nz - 1, cz + 1) >> MPMGridView3D::TILE_SHIFT;
            for (int tx = tx_lo; tx <= tx_hi; ++tx) {
                for (int ty = ty_lo; ty <= ty_hi; ++ty) {
                    for (int tz = tz_lo; tz <= tz_hi; ++tz) {
                        const int t_idx = (tx * m_nty + ty) * m_ntz + tz;
                        if (m_tile_table[t_idx] < 0) {
                            m_tile_table[t_idx] = static_cast<int>(m_active_tiles.size());
                            m_active_tiles.push_back(t_idx);
                        }
                    }
                }
            }
        }
        const size_t needed_nodes = std::max<size_t>(1, m_active_tiles.size()) * MPMGridView3D::TILE_NODES;
        if (m_grid.size() < needed_nodes) {
            m_tile_capacity = std::max(m_tile_capacity, m_active_tiles.size());
            m_grid.resize(m_tile_capacity * MPMGridView3D::TILE_NODES);
        }
    }

    const MPMGridView3D gv = getGridView();
    const size_t active_grid_nodes = m_sparse_grid_mode
        ? (m_active_tiles.size() * static_cast<size_t>(MPMGridView3D::TILE_NODES))
        : (static_cast<size_t>(m_nx) * m_ny * m_nz);
    const bool can_count_grid = has_particle_density && !m_grid.empty() &&
                                m_nx > 0 && m_ny > 0 && m_nz > 0 &&
                                m_dx > 0.0f && m_dy > 0.0f && m_dz > 0.0f &&
                                active_grid_nodes > 0 &&
                                m_grid.size() >= active_grid_nodes;
    const float inv_dx = can_count_grid ? (1.0f / m_dx) : 0.0f;
    const float inv_dy = can_count_grid ? (1.0f / m_dy) : 0.0f;
    const float inv_dz = can_count_grid ? (1.0f / m_dz) : 0.0f;

    auto cell_slot_ptr = [](MPMGridNode3D& node, int slot) -> int* {
        switch (slot) {
            case 0: return reinterpret_cast<int*>(&node.dT_cond);
            case 1: return reinterpret_cast<int*>(&node.q_fric);
            case 2: return reinterpret_cast<int*>(&node.t_star);
            case 3: return reinterpret_cast<int*>(&node.v_energetic);
            case 4: return reinterpret_cast<int*>(&node.v_reacted);
            case 5: return reinterpret_cast<int*>(&node.f_int[0]);
            case 6: return reinterpret_cast<int*>(&node.f_int[1]);
            default: return reinterpret_cast<int*>(&node.f_int[2]);
        }
    };
    auto cell_slot_read = [](const MPMGridNode3D& node, int slot) -> int {
        switch (slot) {
            case 0: return *reinterpret_cast<const int*>(&node.dT_cond);
            case 1: return *reinterpret_cast<const int*>(&node.q_fric);
            case 2: return *reinterpret_cast<const int*>(&node.t_star);
            case 3: return *reinterpret_cast<const int*>(&node.v_energetic);
            case 4: return *reinterpret_cast<const int*>(&node.v_reacted);
            case 5: return *reinterpret_cast<const int*>(&node.f_int[0]);
            case 6: return *reinterpret_cast<const int*>(&node.f_int[1]);
            default: return *reinterpret_cast<const int*>(&node.f_int[2]);
        }
    };

    if (can_count_grid) {
        #pragma omp parallel for schedule(static)
        for (size_t n = 0; n < active_grid_nodes; ++n) {
            for (int s = 0; s < 8; ++s) {
                *cell_slot_ptr(m_grid[n], s) = -1;
            }
        }
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < count; ++i) {
            const auto& p = m_particles[i];
            int cx = std::clamp(static_cast<int>(std::floor((p.x[0] - m_xmin) * inv_dx)), 0, m_nx - 1);
            int cy = std::clamp(static_cast<int>(std::floor((p.x[1] - m_ymin) * inv_dy)), 0, m_ny - 1);
            int cz = std::clamp(static_cast<int>(std::floor((p.x[2] - m_zmin) * inv_dz)), 0, m_nz - 1);
            const long long c_slot = gv.slotIndex(cx, cy, cz);
            if (c_slot < 0) continue;
            MPMGridNode3D& cell = m_grid[static_cast<size_t>(c_slot)];
            for (int s = 0; s < 8; ++s) {
                int* slot_ptr = cell_slot_ptr(cell, s);
                int expected = -1;
                if (__atomic_compare_exchange_n(slot_ptr, &expected, static_cast<int>(i), false, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {
                    break;
                }
            }
        }
    }

    const float cell_min_dx = std::min({m_dx, m_dy, m_dz});

    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < count; ++i) {
        const auto& p = m_particles[i];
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
        if (has_particle_density) {
            if (can_count_grid) {
                int cx = std::clamp(static_cast<int>(std::floor((p.x[0] - m_xmin) * inv_dx)), 0, m_nx - 1);
                int cy = std::clamp(static_cast<int>(std::floor((p.x[1] - m_ymin) * inv_dy)), 0, m_ny - 1);
                int cz = std::clamp(static_cast<int>(std::floor((p.x[2] - m_zmin) * inv_dz)), 0, m_nz - 1);
                int ix_lo = std::max(0, cx - 1), ix_hi = std::min(m_nx - 1, cx + 1);
                int iy_lo = std::max(0, cy - 1), iy_hi = std::min(m_ny - 1, cy + 1);
                int iz_lo = std::max(0, cz - 1), iz_hi = std::min(m_nz - 1, cz + 1);

                const int my_obj = p.object_id;
                const bool my_failed = p.has_failed || (p.damage >= 0.99f);
                const float dp_i = (p.lp[0] > 1.0e-9f) ? (2.0f * p.lp[0]) : (0.5f * cell_min_dx);

                int neighbor_count = 1; // Always count self
                for (int ix = ix_lo; ix <= ix_hi; ++ix) {
                    for (int iy = iy_lo; iy <= iy_hi; ++iy) {
                        for (int iz = iz_lo; iz <= iz_hi; ++iz) {
                            const long long c_slot = gv.slotIndex(ix, iy, iz);
                            if (c_slot < 0) continue;
                            const MPMGridNode3D& cell = m_grid[static_cast<size_t>(c_slot)];
                            for (int s = 0; s < 8; ++s) {
                                int q = cell_slot_read(cell, s);
                                if (q < 0) break;
                                if (static_cast<size_t>(q) == i) continue;
                                const auto& pq = m_particles[q];
                                if (pq.object_id != my_obj) continue;
                                const bool q_failed = pq.has_failed || (pq.damage >= 0.99f);
                                if (my_failed != q_failed) continue;

                                const float dp_q = (pq.lp[0] > 1.0e-9f) ? (2.0f * pq.lp[0]) : dp_i;
                                const float r_cut = 1.80f * 0.5f * (dp_i + dp_q);
                                const float dx_pq = p.x[0] - pq.x[0];
                                const float dy_pq = p.x[1] - pq.x[1];
                                const float dz_pq = p.x[2] - pq.x[2];
                                if (dx_pq * dx_pq + dy_pq * dy_pq + dz_pq * dz_pq <= r_cut * r_cut) {
                                    ++neighbor_count;
                                }
                            }
                        }
                    }
                }
                snap.particle_density[i] = static_cast<uint8_t>(std::clamp(neighbor_count, 1, 255));
            } else {
                snap.particle_density[i] = 1;
            }
        }
    }

    if (can_count_grid) {
        #pragma omp parallel for schedule(static)
        for (size_t n = 0; n < active_grid_nodes; ++n) {
            MPMGridNode3D& g = m_grid[n];
            g.dT_cond = 0.0f;
            g.q_fric = 0.0f;
            g.t_star = 0.0f;
            g.v_energetic = 0.0f;
            g.v_reacted = 0.0f;
            g.f_int[0] = 0.0f;
            g.f_int[1] = 0.0f;
            g.f_int[2] = 0.0f;
        }
    }
    return snap;
}

void MPMSolver3D::extractDensityGrid(std::vector<float>& out_counts, std::vector<float>& out_density,
                                     int i_start, int i_end,
                                     int j_start, int j_end,
                                     int k_start, int k_end,
                                     int stride) const {
    if (m_nx <= 0 || m_ny <= 0 || m_nz <= 0 || m_dx <= 0.0f || m_dy <= 0.0f || m_dz <= 0.0f) return;

    int is = (i_end > i_start) ? i_start : 0;
    int ie = (i_end > i_start) ? i_end : m_nx;
    int js = (j_end > j_start) ? j_start : 0;
    int je = (j_end > j_start) ? j_end : m_ny;
    int ks = (k_end > k_start) ? k_start : 0;
    int ke = (k_end > k_start) ? k_end : m_nz;

    int s = std::max(1, stride);
    int nx_sub = (ie - is + s - 1) / s;
    int ny_sub = (je - js + s - 1) / s;
    int nz_sub = (ke - ks + s - 1) / s;

    size_t num_cells_sub = static_cast<size_t>(nx_sub) * ny_sub * nz_sub;
    if (num_cells_sub == 0) return;

    out_counts.assign(num_cells_sub, 0.0f);
    out_density.assign(num_cells_sub, 0.0f);

    const float inv_dx = 1.0f / m_dx;
    const float inv_dy = 1.0f / m_dy;
    const float inv_dz = 1.0f / m_dz;
    const double cell_volume = static_cast<double>(m_dx) * m_dy * m_dz * s * s * s;
    const float inv_cell_vol = (cell_volume > 1.0e-30) ? static_cast<float>(1.0 / cell_volume) : 0.0f;

    // Fast particle binning
    for (const auto& p : m_particles) {
        int cx = static_cast<int>(std::floor((p.x[0] - m_xmin) * inv_dx));
        int cy = static_cast<int>(std::floor((p.x[1] - m_ymin) * inv_dy));
        int cz = static_cast<int>(std::floor((p.x[2] - m_zmin) * inv_dz));

        if (cx < is || cx >= ie || cy < js || cy >= je || cz < ks || cz >= ke) continue;

        int sx = (cx - is) / s;
        int sy = (cy - js) / s;
        int sz = (cz - ks) / s;
        if (sx < 0 || sx >= nx_sub || sy < 0 || sy >= ny_sub || sz < 0 || sz >= nz_sub) continue;

        size_t c_idx = (static_cast<size_t>(sx) * ny_sub + sy) * nz_sub + sz;
        out_counts[c_idx] += 1.0f;
        out_density[c_idx] += static_cast<float>(p.m);
    }

    // Convert accumulated cell mass to physical density (kg/m^3)
    #pragma omp parallel for schedule(static)
    for (size_t c = 0; c < num_cells_sub; ++c) {
        out_density[c] *= inv_cell_vol;
    }
}

void MPMSolver3D::applyStratifiedInitialCondition(const Blast::Stratified3DParams& strat) {
    if (strat.gravity_z != 0.0) {
        setGravity(0.0f, 0.0f, static_cast<float>(strat.gravity_z));
    }
    float g_mag = std::abs(static_cast<float>(strat.gravity_z));
    if (g_mag < 1.0e-6f) g_mag = 9.81f;

    for (auto& mat : m_material_tables) {
        if (mat.material_model == MPMMaterialModel::TaitWater) {
            mat.tait_p0 = static_cast<float>(strat.p_atm);
        }
    }

    float p_atm = static_cast<float>(strat.p_atm);
    float z_surf = static_cast<float>(strat.water_surface_z);
    float z_bed = static_cast<float>(strat.seabed_surface_z);

    for (auto& p : m_particles) {
        float z_c = p.x[2];
        const MaterialTable3D* mat_ptr = nullptr;
        if (p.object_id >= 0 && static_cast<size_t>(p.object_id) < m_material_tables.size()) {
            mat_ptr = &m_material_tables[p.object_id];
        } else if (p.material_id >= 0 && static_cast<size_t>(p.material_id) < m_material_tables.size()) {
            mat_ptr = &m_material_tables[p.material_id];
        } else if (!m_material_tables.empty()) {
            mat_ptr = &m_material_tables[0];
        }

        float rho_water = (mat_ptr && mat_ptr->tait_rho0 > 0.0f) ? mat_ptr->tait_rho0 : static_cast<float>(strat.tait_rho0);
        float tait_B = (mat_ptr && mat_ptr->tait_B > 0.0f) ? mat_ptr->tait_B : static_cast<float>(strat.tait_B);
        float tait_gamma = (mat_ptr && mat_ptr->tait_gamma > 0.0f) ? mat_ptr->tait_gamma : static_cast<float>(strat.tait_gamma);

        bool is_water = (mat_ptr && mat_ptr->material_model == MPMMaterialModel::TaitWater);
        bool is_soil = (mat_ptr && mat_ptr->material_model == MPMMaterialModel::DruckerPragerSoil);
        bool is_energetic = (mat_ptr && (
            mat_ptr->material_model == MPMMaterialModel::CRESTReactiveBurn ||
            mat_ptr->material_model == MPMMaterialModel::JWLProgrammedBurn ||
            mat_ptr->material_model == MPMMaterialModel::LeeTarverIgnitionGrowth
        ));

        if (is_water) {
            if (z_c > z_surf) {
                p.sigma.setIsotropic(p_atm);
                p.rho = rho_water;
                p.J = 1.0f;
                p.V = p.V0;
            } else {
                float p_h = 0.0f, rho_h = 0.0f, e_h = 0.0f;
                Blast::TaitEOSWater::compute_hydrostatic_state(
                    z_c, z_surf, g_mag, p_atm,
                    p_h, rho_h, e_h, tait_B, tait_gamma, rho_water
                );
                p.rho = rho_h;
                p.J = rho_water / rho_h;
                p.V = p.V0 * p.J;
                p.sigma.setIsotropic(p_h);
                p.e_int = e_h;
            }
        } else if (is_soil) {
            double p_bed = static_cast<double>(p_atm + rho_water * g_mag * std::max(0.0f, z_surf - z_bed));
            double sig_v = 0.0, u_p = 0.0, sig_h = 0.0;
            Blast::TaitEOSWater::compute_geostatic_stress(
                static_cast<double>(z_c), static_cast<double>(z_bed), p_bed, strat.soil_density, static_cast<double>(rho_water),
                static_cast<double>(g_mag), strat.k0_earth_pressure,
                sig_v, u_p, sig_h
            );
            p.sigma[0][0] = -static_cast<float>(sig_h);
            p.sigma[1][1] = -static_cast<float>(sig_h);
            p.sigma[2][2] = -static_cast<float>(sig_v);
            p.sigma[0][1] = 0.0f;
            p.sigma[1][2] = 0.0f;
            p.sigma[2][0] = 0.0f;
            p.rho = static_cast<float>(strat.soil_density);
            p.J = 1.0f;
            p.V = p.V0;
        } else if (is_energetic) {
            // Energetic materials: protect detonation state and reference density.
            // If particle was already ignited at t=0, keep its detonation energy and CJ stress intact.
            // If unreacted solid, assign ambient hydrostatic confining stress from water column without overwriting density or volume.
            if (p.lambda <= 0.0f && p.e_int < 1.0e4f) {
                float p_h = p_atm;
                if (z_c <= z_surf) {
                    p_h += rho_water * g_mag * std::max(0.0f, z_surf - z_c);
                }
                p.sigma.setIsotropic(p_h);
            }
        } else {
            // Structural solid: maintain material reference density, apply ambient confining pressure if submerged.
            if (z_c <= z_surf) {
                float p_h = p_atm + rho_water * g_mag * std::max(0.0f, z_surf - z_c);
                p.sigma.setIsotropic(p_h);
            }
        }
    }
}

void MPMSolver3D::addDetonator(float x, float y, float z, float radius, float time_delay, bool track_velocity, int target_object_id) {
    MPMDetonator3D det;
    det.x = x;
    det.y = y;
    det.z = z;
    det.radius = radius;
    det.time_delay = time_delay;
    det.track_mpm_velocity = track_velocity;
    det.fired = false;
    det.target_object_id = target_object_id;
    m_detonators.push_back(det);
}

bool MPMSolver3D::interpolateGridVelocity(float x, float y, float z, float& vx, float& vy, float& vz, int target_object_id) const {
    vx = 0.0f; vy = 0.0f; vz = 0.0f;
    if (m_grid.empty()) return false;
    const MPMGridView3D gv = getGridView();

    float px = x - m_xmin;
    float py = y - m_ymin;
    float pz = z - m_zmin;

    if (px < 0.0f || px >= static_cast<float>(m_nx) * m_dx ||
        py < 0.0f || py >= static_cast<float>(m_ny) * m_dy ||
        pz < 0.0f || pz >= static_cast<float>(m_nz) * m_dz) {
        return false;
    }

    int eff_scheme = static_cast<int>(m_transfer_scheme);
    int eff_mat = -1;
    if (m_contact_method == MPMContactMethod::MultiVelocityBardenhagen && !m_mat_fields.empty()) {
        if (target_object_id >= 0 && target_object_id < static_cast<int>(m_object_to_mat.size())) {
            eff_mat = m_object_to_mat[target_object_id];
        } else if (target_object_id > 0 && (target_object_id - 1) < static_cast<int>(m_object_to_mat.size())) {
            eff_mat = m_object_to_mat[target_object_id - 1];
        }
        if (eff_mat < 0 || eff_mat >= m_num_materials) {
            eff_mat = -1; // Fallback to global mixture grid if material not mapped
        }
    }

    int base_i = static_cast<int>(std::floor(px / m_dx));
    int base_j = static_cast<int>(std::floor(py / m_dy));
    int base_k = static_cast<int>(std::floor(pz / m_dz));

    float sum_vx = 0.0f, sum_vy = 0.0f, sum_vz = 0.0f;
    float weight_sum = 0.0f;

    if (eff_scheme == static_cast<int>(MPMTransferScheme::RadialMLS)) {
        const float inv_dx = 1.0f / m_dx, inv_dy = 1.0f / m_dy, inv_dz = 1.0f / m_dz;
        for (int offset_i = -2; offset_i <= 2; ++offset_i) {
            int raw_i = base_i + offset_i;
            int i = raw_i;
            float sign_x = 1.0f;
            if (!resolve_ghost_node_3d(i, sign_x, m_nx, m_bc_x_min, m_bc_x_max)) continue;
            float node_x = (static_cast<float>(raw_i) + 0.5f) * m_dx;

            for (int offset_j = -2; offset_j <= 2; ++offset_j) {
                int raw_j = base_j + offset_j;
                int j = raw_j;
                float sign_y = 1.0f;
                if (!resolve_ghost_node_3d(j, sign_y, m_ny, m_bc_y_min, m_bc_y_max)) continue;
                float node_y = (static_cast<float>(raw_j) + 0.5f) * m_dy;

                for (int offset_k = -2; offset_k <= 2; ++offset_k) {
                    int raw_k = base_k + offset_k;
                    int k = raw_k;
                    float sign_z = 1.0f;
                    if (!resolve_ghost_node_3d(k, sign_z, m_nz, m_bc_z_min, m_bc_z_max)) continue;
                    float node_z = (static_cast<float>(raw_k) + 0.5f) * m_dz;

                    float dist_x = (node_x - px) * inv_dx;
                    float dist_y = (node_y - py) * inv_dy;
                    float dist_z = (node_z - pz) * inv_dz;
                    float r_norm = std::sqrt(dist_x * dist_x + dist_y * dist_y + dist_z * dist_z);
                    if (r_norm >= 2.0f) continue;

                    float weight = evalWendland_C2(r_norm, 2.0f);
                    if (weight < 1.0e-7f) continue;

                    const long long slot = gv.slotIndex(i, j, k);
                    if (slot < 0) continue;
                    size_t node_idx = static_cast<size_t>(slot);
                    float n_vx = 0.0f, n_vy = 0.0f, n_vz = 0.0f;
                    bool node_valid = false;

                    if (eff_mat >= 0) {
                        float m_val = m_mat_fields[eff_mat].m[node_idx];
                        if (m_val > MPMGridNode3D::MIN_MASS) {
                            n_vx = m_mat_fields[eff_mat].v[0][node_idx];
                            n_vy = m_mat_fields[eff_mat].v[1][node_idx];
                            n_vz = m_mat_fields[eff_mat].v[2][node_idx];
                            node_valid = true;
                        }
                    }
                    if (!node_valid) {
                        const auto& node = m_grid[node_idx];
                        if (node.m > MPMGridNode3D::MIN_MASS) {
                            n_vx = node.v(0);
                            n_vy = node.v(1);
                            n_vz = node.v(2);
                            node_valid = true;
                        }
                    }

                    if (node_valid) {
                        sum_vx += weight * sign_x * n_vx;
                        sum_vy += weight * sign_y * n_vy;
                        sum_vz += weight * sign_z * n_vz;
                        weight_sum += weight;
                    }
                }
            }
        }
    } else {
        int min_offset = -1;
        int max_offset = 2;
        if (eff_scheme == static_cast<int>(MPMTransferScheme::CubicBSpline)) {
            min_offset = -2;
            max_offset = 2;
        }

        float Sx_arr[5], Sy_arr[5], Sz_arr[5];
        float lp_x = 0.5f * m_dx, lp_y = 0.5f * m_dy, lp_z = 0.5f * m_dz;

        for (int offset = min_offset; offset <= max_offset; ++offset) {
            int idx = offset - min_offset;
            float nx = (static_cast<float>(base_i + offset) + 0.5f) * m_dx;
            if (eff_scheme == static_cast<int>(MPMTransferScheme::GIMP)) {
                Sx_arr[idx] = evalGIMP_S(px, nx, m_dx, lp_x);
            } else if (eff_scheme == static_cast<int>(MPMTransferScheme::BSpline)) {
                Sx_arr[idx] = evalBSpline_S(px, nx, m_dx);
            } else if (eff_scheme == static_cast<int>(MPMTransferScheme::CubicBSpline)) {
                Sx_arr[idx] = evalCubicBSpline_S(px, nx, m_dx);
            } else {
                Sx_arr[idx] = evalLinear_S(px, nx, m_dx);
            }

            float ny = (static_cast<float>(base_j + offset) + 0.5f) * m_dy;
            if (eff_scheme == static_cast<int>(MPMTransferScheme::GIMP)) {
                Sy_arr[idx] = evalGIMP_S(py, ny, m_dy, lp_y);
            } else if (eff_scheme == static_cast<int>(MPMTransferScheme::BSpline)) {
                Sy_arr[idx] = evalBSpline_S(py, ny, m_dy);
            } else if (eff_scheme == static_cast<int>(MPMTransferScheme::CubicBSpline)) {
                Sy_arr[idx] = evalCubicBSpline_S(py, ny, m_dy);
            } else {
                Sy_arr[idx] = evalLinear_S(py, ny, m_dy);
            }

            float nz = (static_cast<float>(base_k + offset) + 0.5f) * m_dz;
            if (eff_scheme == static_cast<int>(MPMTransferScheme::GIMP)) {
                Sz_arr[idx] = evalGIMP_S(pz, nz, m_dz, lp_z);
            } else if (eff_scheme == static_cast<int>(MPMTransferScheme::BSpline)) {
                Sz_arr[idx] = evalBSpline_S(pz, nz, m_dz);
            } else if (eff_scheme == static_cast<int>(MPMTransferScheme::CubicBSpline)) {
                Sz_arr[idx] = evalCubicBSpline_S(pz, nz, m_dz);
            } else {
                Sz_arr[idx] = evalLinear_S(pz, nz, m_dz);
            }
        }

        for (int offset_i = min_offset; offset_i <= max_offset; ++offset_i) {
            int i_idx = offset_i - min_offset;
            float Sx = Sx_arr[i_idx];
            if (std::abs(Sx) < 1.0e-7f) continue;
            int raw_i = base_i + offset_i;
            int i = raw_i;
            float sign_x = 1.0f;
            if (!resolve_ghost_node_3d(i, sign_x, m_nx, m_bc_x_min, m_bc_x_max)) continue;

            for (int offset_j = min_offset; offset_j <= max_offset; ++offset_j) {
                int j_idx = offset_j - min_offset;
                float Sy = Sy_arr[j_idx];
                if (std::abs(Sy) < 1.0e-7f) continue;
                int raw_j = base_j + offset_j;
                int j = raw_j;
                float sign_y = 1.0f;
                if (!resolve_ghost_node_3d(j, sign_y, m_ny, m_bc_y_min, m_bc_y_max)) continue;

                for (int offset_k = min_offset; offset_k <= max_offset; ++offset_k) {
                    int k_idx = offset_k - min_offset;
                    float Sz = Sz_arr[k_idx];
                    if (std::abs(Sz) < 1.0e-7f) continue;
                    int raw_k = base_k + offset_k;
                    int k = raw_k;
                    float sign_z = 1.0f;
                    if (!resolve_ghost_node_3d(k, sign_z, m_nz, m_bc_z_min, m_bc_z_max)) continue;

                    float weight = Sx * Sy * Sz;
                    if (weight < 1.0e-7f) continue;
                    const long long slot = gv.slotIndex(i, j, k);
                    if (slot < 0) continue;
                    size_t node_idx = static_cast<size_t>(slot);
                    float n_vx = 0.0f, n_vy = 0.0f, n_vz = 0.0f;
                    bool node_valid = false;

                    if (eff_mat >= 0) {
                        float m_val = m_mat_fields[eff_mat].m[node_idx];
                        if (m_val > MPMGridNode3D::MIN_MASS) {
                            n_vx = m_mat_fields[eff_mat].v[0][node_idx];
                            n_vy = m_mat_fields[eff_mat].v[1][node_idx];
                            n_vz = m_mat_fields[eff_mat].v[2][node_idx];
                            node_valid = true;
                        }
                    }
                    if (!node_valid) {
                        const auto& node = m_grid[node_idx];
                        if (node.m > MPMGridNode3D::MIN_MASS) {
                            n_vx = node.v(0);
                            n_vy = node.v(1);
                            n_vz = node.v(2);
                            node_valid = true;
                        }
                    }

                    if (node_valid) {
                        sum_vx += weight * sign_x * n_vx;
                        sum_vy += weight * sign_y * n_vy;
                        sum_vz += weight * sign_z * n_vz;
                        weight_sum += weight;
                    }
                }
            }
        }
    }

    if (weight_sum > 1.0e-6f) {
        vx = sum_vx / weight_sum;
        vy = sum_vy / weight_sum;
        vz = sum_vz / weight_sum;
        return true;
    }
    return false;
}

void MPMSolver3D::updateDetonators(float dt) {
    if (m_detonators.empty()) return;

    for (auto& det : m_detonators) {
        // If tracking velocity and not yet fired, advect with consistent grid velocity
        if (det.track_mpm_velocity && !det.fired) {
            float vx = 0.0f, vy = 0.0f, vz = 0.0f;
            if (interpolateGridVelocity(det.x, det.y, det.z, vx, vy, vz, det.target_object_id)) {
                det.x += vx * dt;
                det.y += vy * dt;
                det.z += vz * dt;
            }
        }

        // Check if ignition delay has expired
        if (!det.fired && static_cast<float>(m_sim_time) >= det.time_delay) {
            fireDetonator(det);
            det.fired = true;
        }
    }
}

void MPMSolver3D::fireDetonator(MPMDetonator3D& det) {
    float det_x = det.x;
    float det_y = det.y;
    float det_z = det.z;
    float det_r = det.radius;

    for (auto& p : m_particles) {
        if (det.target_object_id >= 0 && p.object_id != det.target_object_id) {
            continue;
        }

        const MaterialTable3D* mat_ptr = nullptr;
        if (p.object_id >= 0 && static_cast<size_t>(p.object_id) < m_material_tables.size()) {
            mat_ptr = &m_material_tables[p.object_id];
        } else if (p.material_id >= 0 && static_cast<size_t>(p.material_id) < m_material_tables.size()) {
            mat_ptr = &m_material_tables[p.material_id];
        } else if (!m_material_tables.empty()) {
            mat_ptr = &m_material_tables[0];
        }
        if (!mat_ptr) continue;
        const auto& mat = *mat_ptr;

        bool is_energetic = (mat.material_model == MPMMaterialModel::JWLProgrammedBurn ||
                             mat.material_model == MPMMaterialModel::CRESTReactiveBurn ||
                             mat.material_model == MPMMaterialModel::LeeTarverIgnitionGrowth);
        if (!is_energetic) continue;

        float dx = p.x[0] - det_x;
        float dy = p.x[1] - det_y;
        float dz = p.x[2] - det_z;
        float dist = std::sqrt(dx * dx + dy * dy + dz * dz);
        float eff_dist = (det_r > 0.0f) ? std::max(0.0f, dist - det_r) : dist;

        if (mat.material_model == MPMMaterialModel::JWLProgrammedBurn) {
            float det_v = std::max(mat.det_vel, 100.0f);
            float t_arr = static_cast<float>(m_sim_time) + eff_dist / det_v;
            p.t_arrival = std::min(p.t_arrival, t_arr);

            float core_radius = std::max(det_r, 1.5f * m_dx);
            if (dist <= core_radius) {
                p.lambda = 1.0f;
                p.e_int = mat.detonation_energy;
                float v_ratio = (p.V0 > 0.0f) ? (p.V / p.V0) : 1.0f;
                float p_init = Blast::JWL::computeJWLProductPressure(
                    v_ratio, mat.detonation_energy,
                    mat.jwl_A, mat.jwl_B, mat.jwl_R1, mat.jwl_R2,
                    mat.jwl_omega, mat.density
                );
                p.sigma.setIsotropic(-p_init);
            }
        } else if (mat.material_model == MPMMaterialModel::CRESTReactiveBurn) {
            float trigger_radius = std::max(det_r, 2.5f * m_dx);
            if (dist <= trigger_radius) {
                p.s_shock = (mat.crest_awe_c0 > 0.0f) ? std::max(0.02f, 2.0f * mat.crest_awe_c13) : 1.5f * mat.crest_s_threshold;
                p.lambda = 1.0f;
                p.e_int = std::max(mat.davis_q_det, mat.detonation_energy);
                p.v_min = (mat.davis_vc > 0.1f) ? mat.davis_vc : 0.70f;
                p.V = p.v_min * p.V0;
                float p_init = ((mat.davis_pc > 1.0e6f) ? mat.davis_pc : 15.0e9f);
                p.sigma.setIsotropic(-p_init);
                p.t_arrival = static_cast<float>(m_sim_time);
            }
        } else if (mat.material_model == MPMMaterialModel::LeeTarverIgnitionGrowth) {
            float trigger_radius = std::max(det_r, 2.5f * m_dx);
            if (dist <= trigger_radius) {
                p.lambda = 1.0f;
                p.e_int = mat.detonation_energy;
                p.sigma.setIsotropic(-20.0e9f);
                p.t_arrival = static_cast<float>(m_sim_time);
            }
        }
    }
}

} // namespace Blast

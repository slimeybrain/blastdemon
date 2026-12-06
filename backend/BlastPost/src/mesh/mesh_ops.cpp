#include "blastpost/mesh/mesh_ops.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>
#include <queue>
#include <unordered_map>
#include "compute/spatial_hash.hpp"

namespace blastpost {

void compute_vertex_normals(SurfaceMesh& mesh) {
  const size_t nv = mesh.num_vertices();
  const size_t nt = mesh.num_triangles();
  mesh.normals.assign(nv, Vec3f{0.0f, 0.0f, 0.0f});
  if (nv == 0 || nt == 0) return;

  for (size_t t = 0; t < nt; ++t) {
    uint32_t i0 = mesh.indices[3 * t];
    uint32_t i1 = mesh.indices[3 * t + 1];
    uint32_t i2 = mesh.indices[3 * t + 2];
    Vec3f fn = cross(mesh.vertices[i1] - mesh.vertices[i0],
                     mesh.vertices[i2] - mesh.vertices[i0]);
    mesh.normals[i0] += fn;
    mesh.normals[i1] += fn;
    mesh.normals[i2] += fn;
  }

#pragma omp parallel for
  for (int64_t i = 0; i < static_cast<int64_t>(nv); ++i) {
    mesh.normals[static_cast<size_t>(i)] = normalize(mesh.normals[static_cast<size_t>(i)]);
  }
}

namespace {

inline int find_pinned_plane(const Vec3f& v, const std::vector<ClipPlane>& planes, float eps) {
  int mask = 0;
  for (size_t k = 0; k < planes.size() && k < 30; ++k) {
    float d = std::fabs(dot(v - planes[k].point, planes[k].normal));
    if (d <= eps) mask |= (1 << static_cast<int>(k));
  }
  return mask;
}

uint64_t undirected_edge_key(uint32_t a, uint32_t b) {
  if (a > b) std::swap(a, b);
  return (static_cast<uint64_t>(a) << 32) | static_cast<uint64_t>(b);
}

void compact_mesh(SurfaceMesh& mesh, const std::vector<uint8_t>& tri_alive) {
  const size_t old_nv = mesh.num_vertices();
  const size_t old_nt = mesh.num_triangles();

  std::vector<int32_t> remap(old_nv, -1);
  std::vector<uint32_t> new_indices;
  new_indices.reserve(mesh.indices.size());

  uint32_t next_v = 0;
  for (size_t t = 0; t < old_nt; ++t) {
    if (!tri_alive[t]) continue;
    uint32_t tri[3] = {mesh.indices[3 * t], mesh.indices[3 * t + 1], mesh.indices[3 * t + 2]};
    if (tri[0] == tri[1] || tri[1] == tri[2] || tri[2] == tri[0]) continue;
    for (int k = 0; k < 3; ++k) {
      if (remap[tri[k]] < 0) {
        remap[tri[k]] = static_cast<int32_t>(next_v++);
      }
      new_indices.push_back(static_cast<uint32_t>(remap[tri[k]]));
    }
  }

  std::vector<Vec3f> new_verts(next_v);
  const bool has_normals = (mesh.normals.size() == old_nv);
  const bool has_colors = (mesh.colors.size() == old_nv);
  std::vector<Vec3f> new_normals(has_normals ? next_v : 0);
  std::vector<RGBColor> new_colors(has_colors ? next_v : 0);

  std::vector<MeshAttribute> new_attrs = mesh.attributes;
  for (auto& a : new_attrs) {
    a.values.assign(static_cast<size_t>(next_v) * static_cast<size_t>(a.num_components), 0.0f);
  }

  for (size_t v = 0; v < old_nv; ++v) {
    int32_t nv_idx = remap[v];
    if (nv_idx < 0) continue;
    size_t dst = static_cast<size_t>(nv_idx);
    new_verts[dst] = mesh.vertices[v];
    if (has_normals) new_normals[dst] = mesh.normals[v];
    if (has_colors) new_colors[dst] = mesh.colors[v];
    for (size_t ai = 0; ai < new_attrs.size(); ++ai) {
      int nc = new_attrs[ai].num_components;
      if (mesh.attributes[ai].values.size() == old_nv * static_cast<size_t>(nc)) {
        for (int c = 0; c < nc; ++c) {
          new_attrs[ai].values[dst * static_cast<size_t>(nc) + static_cast<size_t>(c)] =
              mesh.attributes[ai].values[v * static_cast<size_t>(nc) + static_cast<size_t>(c)];
        }
      }
    }
  }

  mesh.vertices = std::move(new_verts);
  mesh.normals = std::move(new_normals);
  mesh.colors = std::move(new_colors);
  mesh.attributes = std::move(new_attrs);
  mesh.indices = std::move(new_indices);
}

}  // namespace

void taubin_smooth(SurfaceMesh& mesh,
                   int iterations,
                   const std::vector<ClipPlane>& clip_planes,
                   float plane_eps,
                   float lambda,
                   float mu) {
  const size_t nv = mesh.num_vertices();
  const size_t nt = mesh.num_triangles();
  if (iterations <= 0 || nv == 0 || nt == 0) return;

  // Build CSR vertex adjacency + detect boundary edges & clip-plane pinned status
  std::vector<uint32_t> deg(nv, 0);
  std::unordered_map<uint64_t, int> edge_counts;
  edge_counts.reserve(nt * 2);

  for (size_t t = 0; t < nt; ++t) {
    uint32_t i0 = mesh.indices[3 * t];
    uint32_t i1 = mesh.indices[3 * t + 1];
    uint32_t i2 = mesh.indices[3 * t + 2];
    edge_counts[undirected_edge_key(i0, i1)]++;
    edge_counts[undirected_edge_key(i1, i2)]++;
    edge_counts[undirected_edge_key(i2, i0)]++;
  }

  std::vector<uint8_t> is_boundary(nv, 0);
  for (const auto& [ek, cnt] : edge_counts) {
    uint32_t a = static_cast<uint32_t>(ek >> 32);
    uint32_t b = static_cast<uint32_t>(ek & 0xFFFFFFFFULL);
    deg[a]++;
    deg[b]++;
    if (cnt == 1) {
      is_boundary[a] = 1;
      is_boundary[b] = 1;
    }
  }

  std::vector<uint32_t> offsets(nv + 1, 0);
  for (size_t i = 0; i < nv; ++i) offsets[i + 1] = offsets[i] + deg[i];
  std::vector<uint32_t> nbrs(offsets[nv]);
  std::vector<uint32_t> cur = offsets;
  for (const auto& [ek, cnt] : edge_counts) {
    (void)cnt;
    uint32_t a = static_cast<uint32_t>(ek >> 32);
    uint32_t b = static_cast<uint32_t>(ek & 0xFFFFFFFFULL);
    nbrs[cur[a]++] = b;
    nbrs[cur[b]++] = a;
  }

  std::vector<int> plane_mask(nv, 0);
  if (!clip_planes.empty()) {
#pragma omp parallel for
    for (int64_t i = 0; i < static_cast<int64_t>(nv); ++i) {
      plane_mask[static_cast<size_t>(i)] =
          find_pinned_plane(mesh.vertices[static_cast<size_t>(i)], clip_planes, plane_eps);
    }
  }

  std::vector<Vec3f> temp(nv);
  auto smooth_step = [&](float factor) {
#pragma omp parallel for
    for (int64_t idx = 0; idx < static_cast<int64_t>(nv); ++idx) {
      size_t i = static_cast<size_t>(idx);
      if (is_boundary[i] || deg[i] == 0) {
        temp[i] = mesh.vertices[i];
        continue;
      }
      int pmask = plane_mask[i];
      Vec3f avg{0.0f, 0.0f, 0.0f};
      int valid_cnt = 0;
      for (uint32_t p = offsets[i]; p < offsets[i + 1]; ++p) {
        uint32_t j = nbrs[p];
        // If vertex lies on a clip plane, only average with neighbors also on that clip plane
        // or project displacement onto the plane so sharp crease lines never round off!
        if (pmask != 0 && (plane_mask[j] & pmask) != pmask) continue;
        avg += mesh.vertices[j];
        valid_cnt++;
      }
      if (valid_cnt == 0) {
        temp[i] = mesh.vertices[i];
        continue;
      }
      avg = avg / static_cast<float>(valid_cnt);
      Vec3f disp = (avg - mesh.vertices[i]) * factor;
      if (pmask != 0) {
        for (size_t k = 0; k < clip_planes.size() && k < 30; ++k) {
          if (pmask & (1 << static_cast<int>(k))) {
            disp = disp - clip_planes[k].normal * dot(disp, clip_planes[k].normal);
          }
        }
      }
      temp[i] = mesh.vertices[i] + disp;
    }
    mesh.vertices.swap(temp);
  };

  for (int it = 0; it < iterations; ++it) {
    smooth_step(lambda);
    smooth_step(mu);
  }
}

void filter_small_components(SurfaceMesh& mesh, size_t min_tris) {
  const size_t nv = mesh.num_vertices();
  const size_t nt = mesh.num_triangles();
  if (min_tris <= 1 || nv == 0 || nt == 0) return;

  // Disjoint-set over vertices, then count triangles per root
  std::vector<uint32_t> parent(nv);
  std::iota(parent.begin(), parent.end(), 0U);
  auto find_root = [&](uint32_t x) {
    while (parent[x] != x) {
      parent[x] = parent[parent[x]];
      x = parent[x];
    }
    return x;
  };
  auto unite = [&](uint32_t a, uint32_t b) {
    a = find_root(a);
    b = find_root(b);
    if (a != b) parent[b] = a;
  };

  for (size_t t = 0; t < nt; ++t) {
    uint32_t i0 = mesh.indices[3 * t];
    uint32_t i1 = mesh.indices[3 * t + 1];
    uint32_t i2 = mesh.indices[3 * t + 2];
    unite(i0, i1);
    unite(i1, i2);
  }

  std::vector<size_t> comp_tris(nv, 0);
  for (size_t t = 0; t < nt; ++t) {
    comp_tris[find_root(mesh.indices[3 * t])]++;
  }

  std::vector<uint8_t> tri_alive(nt, 0);
  size_t kept = 0;
  for (size_t t = 0; t < nt; ++t) {
    if (comp_tris[find_root(mesh.indices[3 * t])] >= min_tris) {
      tri_alive[t] = 1;
      kept++;
    }
  }
  if (kept == nt) return;
  compact_mesh(mesh, tri_alive);
}

namespace {

// Symmetric 4x4 Garland-Heckbert Quadric Matrix Q
struct Quadric {
  double m[10] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
  // Layout:
  // [ m0 m1 m2 m3 ]
  // [ m1 m4 m5 m6 ]
  // [ m2 m5 m7 m8 ]
  // [ m3 m6 m8 m9 ]

  static Quadric from_plane(double a, double b, double c, double d, double weight = 1.0) {
    Quadric q;
    q.m[0] = weight * a * a;
    q.m[1] = weight * a * b;
    q.m[2] = weight * a * c;
    q.m[3] = weight * a * d;
    q.m[4] = weight * b * b;
    q.m[5] = weight * b * c;
    q.m[6] = weight * b * d;
    q.m[7] = weight * c * c;
    q.m[8] = weight * c * d;
    q.m[9] = weight * d * d;
    return q;
  }

  Quadric& operator+=(const Quadric& o) {
    for (int i = 0; i < 10; ++i) m[i] += o.m[i];
    return *this;
  }

  Quadric operator+(const Quadric& o) const {
    Quadric r = *this;
    r += o;
    return r;
  }

  double evaluate(const Vec3f& v) const {
    double x = v.x, y = v.y, z = v.z;
    return m[0] * x * x + 2.0 * m[1] * x * y + 2.0 * m[2] * x * z + 2.0 * m[3] * x +
           m[4] * y * y + 2.0 * m[5] * y * z + 2.0 * m[6] * y +
           m[7] * z * z + 2.0 * m[8] * z + m[9];
  }
};

}  // namespace

void decimate_mesh_qem(SurfaceMesh& mesh,
                       size_t target_tris,
                       const std::vector<ClipPlane>& clip_planes,
                       float plane_eps) {
  const size_t nv = mesh.num_vertices();
  const size_t nt = mesh.num_triangles();
  if (nt <= target_tris || target_tris == 0 || nv < 4) return;

  std::vector<Quadric> Q(nv);
  std::vector<std::vector<uint32_t>> vert_tris(nv);
  std::unordered_map<uint64_t, int> edge_counts;
  edge_counts.reserve(nt * 2);

  for (size_t t = 0; t < nt; ++t) {
    uint32_t i0 = mesh.indices[3 * t];
    uint32_t i1 = mesh.indices[3 * t + 1];
    uint32_t i2 = mesh.indices[3 * t + 2];
    vert_tris[i0].push_back(static_cast<uint32_t>(t));
    vert_tris[i1].push_back(static_cast<uint32_t>(t));
    vert_tris[i2].push_back(static_cast<uint32_t>(t));

    edge_counts[undirected_edge_key(i0, i1)]++;
    edge_counts[undirected_edge_key(i1, i2)]++;
    edge_counts[undirected_edge_key(i2, i0)]++;

    const Vec3f& v0 = mesh.vertices[i0];
    const Vec3f& v1 = mesh.vertices[i1];
    const Vec3f& v2 = mesh.vertices[i2];
    Vec3f cr = cross(v1 - v0, v2 - v0);
    double area2 = std::sqrt(static_cast<double>(dot(cr, cr)));
    if (area2 < 1e-20) continue;
    Vec3f n = cr / static_cast<float>(area2);
    double d = -(static_cast<double>(n.x) * v0.x +
                 static_cast<double>(n.y) * v0.y +
                 static_cast<double>(n.z) * v0.z);
    Quadric fq = Quadric::from_plane(n.x, n.y, n.z, d, area2 * 0.5);
    Q[i0] += fq;
    Q[i1] += fq;
    Q[i2] += fq;
  }

  // Add clip-plane quadric constraints so planar cut faces stay razor flat
  std::vector<int> plane_mask(nv, 0);
  if (!clip_planes.empty()) {
    for (size_t i = 0; i < nv; ++i) {
      int pm = find_pinned_plane(mesh.vertices[i], clip_planes, plane_eps);
      plane_mask[i] = pm;
      for (size_t k = 0; k < clip_planes.size() && k < 30; ++k) {
        if (pm & (1 << static_cast<int>(k))) {
          const auto& cp = clip_planes[k];
          double d = -static_cast<double>(dot(cp.point, cp.normal));
          Q[i] += Quadric::from_plane(cp.normal.x, cp.normal.y, cp.normal.z, d, 10.0);
        }
      }
    }
  }

  // Boundary edge preservation planes
  std::vector<uint8_t> is_boundary(nv, 0);
  for (size_t t = 0; t < nt; ++t) {
    uint32_t tri[3] = {mesh.indices[3 * t], mesh.indices[3 * t + 1], mesh.indices[3 * t + 2]};
    Vec3f fn = normalize(cross(mesh.vertices[tri[1]] - mesh.vertices[tri[0]],
                               mesh.vertices[tri[2]] - mesh.vertices[tri[0]]));
    for (int e = 0; e < 3; ++e) {
      uint32_t a = tri[e], b = tri[(e + 1) % 3];
      if (edge_counts[undirected_edge_key(a, b)] == 1) {
        is_boundary[a] = 1;
        is_boundary[b] = 1;
        Vec3f edge_dir = mesh.vertices[b] - mesh.vertices[a];
        float elen = length(edge_dir);
        if (elen > 1e-16f) {
          Vec3f bn = normalize(cross(edge_dir, fn));
          double d = -static_cast<double>(dot(mesh.vertices[a], bn));
          Quadric bq = Quadric::from_plane(bn.x, bn.y, bn.z, d, static_cast<double>(elen) * 50.0);
          Q[a] += bq;
          Q[b] += bq;
        }
      }
    }
  }

  struct EdgeCandidate {
    double cost;
    uint32_t u;
    uint32_t v;
    uint32_t ver_u;
    uint32_t ver_v;
    float blend_t;
    Vec3f pos;
    bool operator>(const EdgeCandidate& o) const { return cost > o.cost; }
  };

  std::vector<uint32_t> vert_version(nv, 0);
  std::vector<uint8_t> vert_removed(nv, 0);
  std::vector<uint8_t> tri_alive(nt, 1);

  auto make_candidate = [&](uint32_t u, uint32_t v) -> EdgeCandidate {
    Quadric qsum = Q[u] + Q[v];
    const Vec3f& pu = mesh.vertices[u];
    const Vec3f& pv = mesh.vertices[v];

    // Evaluate endpoints and midpoint (robust, never places collapsed vertices outside edge hull
    // on rank-deficient flat armor plates, and gives exact blend_t in [0, 1] for attributes!)
    float best_t = 0.5f;
    double best_cost = std::numeric_limits<double>::infinity();

    // Restrict collapse direction if one endpoint is pinned to more clip planes or boundary
    bool u_strict = (is_boundary[u] && !is_boundary[v]) ||
                    ((plane_mask[u] & ~plane_mask[v]) != 0);
    bool v_strict = (is_boundary[v] && !is_boundary[u]) ||
                    ((plane_mask[v] & ~plane_mask[u]) != 0);

    const float samples[5] = {0.0f, 0.25f, 0.5f, 0.75f, 1.0f};
    for (float t : samples) {
      if (u_strict && t > 0.0f) continue;
      if (v_strict && t < 1.0f) continue;
      Vec3f cand = pu + (pv - pu) * t;
      double c = std::max(0.0, qsum.evaluate(cand));
      if (c < best_cost) {
        best_cost = c;
        best_t = t;
      }
    }
    if (!std::isfinite(best_cost)) {
      best_cost = 1e30;  // Disallow collapsing incompatible crease corners into interior
    }
    // Slight tie-breaker favoring shorter edges so triangles stay well-shaped (aspect ratio regularization)
    Vec3f diff = pv - pu;
    best_cost += 1e-10 * static_cast<double>(dot(diff, diff));
    return EdgeCandidate{best_cost, u, v, vert_version[u], vert_version[v],
                         best_t, pu + (pv - pu) * best_t};
  };

  std::priority_queue<EdgeCandidate, std::vector<EdgeCandidate>, std::greater<EdgeCandidate>> pq;
  for (const auto& [ek, cnt] : edge_counts) {
    (void)cnt;
    uint32_t u = static_cast<uint32_t>(ek >> 32);
    uint32_t v = static_cast<uint32_t>(ek & 0xFFFFFFFFULL);
    pq.push(make_candidate(u, v));
  }

  size_t live_tris = nt;
  const bool has_colors = (mesh.colors.size() == nv);

  while (!pq.empty() && live_tris > target_tris) {
    EdgeCandidate ec = pq.top();
    pq.pop();

    uint32_t u = ec.u, v = ec.v;
    if (vert_removed[u] || vert_removed[v]) continue;
    if (vert_version[u] != ec.ver_u || vert_version[v] != ec.ver_v) continue;
    if (ec.cost >= 1e29) continue;

    // Check link / normal-flip condition on incident triangles of u and v
    bool flips = false;
    auto check_incident = [&](uint32_t center, uint32_t other) {
      for (uint32_t t : vert_tris[center]) {
        if (!tri_alive[t]) continue;
        uint32_t i0 = mesh.indices[3 * t];
        uint32_t i1 = mesh.indices[3 * t + 1];
        uint32_t i2 = mesh.indices[3 * t + 2];
        if (i0 == other || i1 == other || i2 == other) continue;  // shared face will be deleted

        Vec3f p0 = mesh.vertices[i0];
        Vec3f p1 = mesh.vertices[i1];
        Vec3f p2 = mesh.vertices[i2];
        Vec3f old_n = cross(p1 - p0, p2 - p0);
        float old_len = length(old_n);
        if (old_len < 1e-20f) continue;

        if (i0 == center) p0 = ec.pos;
        else if (i1 == center) p1 = ec.pos;
        else p2 = ec.pos;

        Vec3f new_n = cross(p1 - p0, p2 - p0);
        float new_len = length(new_n);
        if (new_len < 1e-20f) {
          flips = true;
          return;
        }
        if (dot(old_n / old_len, new_n / new_len) < 0.25f) {
          flips = true;
          return;
        }
      }
    };
    check_incident(u, v);
    if (!flips) check_incident(v, u);
    if (flips) continue;

    // Commit collapse v -> u
    float t_blend = ec.blend_t;
    mesh.vertices[u] = ec.pos;
    if (has_colors) {
      auto lerp_u8 = [&](uint8_t a, uint8_t b) {
        return static_cast<uint8_t>(std::clamp(
            std::round((1.0f - t_blend) * static_cast<float>(a) + t_blend * static_cast<float>(b)),
            0.0f, 255.0f));
      };
      mesh.colors[u].r = lerp_u8(mesh.colors[u].r, mesh.colors[v].r);
      mesh.colors[u].g = lerp_u8(mesh.colors[u].g, mesh.colors[v].g);
      mesh.colors[u].b = lerp_u8(mesh.colors[u].b, mesh.colors[v].b);
    }
    for (auto& attr : mesh.attributes) {
      int nc = attr.num_components;
      if (attr.values.size() == nv * static_cast<size_t>(nc)) {
        for (int c = 0; c < nc; ++c) {
          float au = attr.values[static_cast<size_t>(u) * static_cast<size_t>(nc) + static_cast<size_t>(c)];
          float av = attr.values[static_cast<size_t>(v) * static_cast<size_t>(nc) + static_cast<size_t>(c)];
          attr.values[static_cast<size_t>(u) * static_cast<size_t>(nc) + static_cast<size_t>(c)] =
              (1.0f - t_blend) * au + t_blend * av;
        }
      }
    }

    Q[u] += Q[v];
    is_boundary[u] = is_boundary[u] | is_boundary[v];
    plane_mask[u] |= plane_mask[v];
    vert_removed[v] = 1;
    vert_version[u]++;

    // Update triangles incident to v and remove degenerate shared triangles
    for (uint32_t t : vert_tris[v]) {
      if (!tri_alive[t]) continue;
      uint32_t& i0 = mesh.indices[3 * t];
      uint32_t& i1 = mesh.indices[3 * t + 1];
      uint32_t& i2 = mesh.indices[3 * t + 2];
      if (i0 == u || i1 == u || i2 == u) {
        tri_alive[t] = 0;
        if (live_tris > 0) live_tris--;
      } else {
        if (i0 == v) i0 = u;
        if (i1 == v) i1 = u;
        if (i2 == v) i2 = u;
        vert_tris[u].push_back(t);
      }
    }
    vert_tris[v].clear();

    // Compact vert_tris[u] and re-push incident edges
    std::vector<uint32_t> unique_nbrs;
    size_t write_k = 0;
    for (size_t k = 0; k < vert_tris[u].size(); ++k) {
      uint32_t t = vert_tris[u][k];
      if (!tri_alive[t]) continue;
      uint32_t i0 = mesh.indices[3 * t];
      uint32_t i1 = mesh.indices[3 * t + 1];
      uint32_t i2 = mesh.indices[3 * t + 2];
      if (i0 == i1 || i1 == i2 || i2 == i0) {
        tri_alive[t] = 0;
        if (live_tris > 0) live_tris--;
        continue;
      }
      vert_tris[u][write_k++] = t;
      if (i0 != u) unique_nbrs.push_back(i0);
      if (i1 != u) unique_nbrs.push_back(i1);
      if (i2 != u) unique_nbrs.push_back(i2);
    }
    vert_tris[u].resize(write_k);

    std::sort(unique_nbrs.begin(), unique_nbrs.end());
    unique_nbrs.erase(std::unique(unique_nbrs.begin(), unique_nbrs.end()), unique_nbrs.end());
    for (uint32_t nb : unique_nbrs) {
      if (!vert_removed[nb]) {
        uint32_t a = std::min(u, nb);
        uint32_t b = std::max(u, nb);
        pq.push(make_candidate(a, b));
      }
    }
  }

  compact_mesh(mesh, tri_alive);
  compute_vertex_normals(mesh);
}

void clip_mesh_uncapped(SurfaceMesh& mesh,
                        const std::vector<ClipPlane>& clip_planes,
                        ClipCombine clip_combine,
                        const std::optional<ClipBox>& keep_box,
                        const std::vector<ClipBox>& exclude_boxes) {
  if (mesh.empty()) return;
  if (clip_planes.empty() && !keep_box.has_value() && exclude_boxes.empty()) return;

  std::vector<DeviceClipPlane> dplanes;
  for (const auto& cp : clip_planes) {
    Vec3f n = normalize(cp.normal);
    dplanes.push_back({cp.point.x, cp.point.y, cp.point.z, n.x, n.y, n.z});
  }
  DeviceClipBox dkbox{};
  if (keep_box.has_value()) {
    dkbox = {keep_box->min_pt.x, keep_box->min_pt.y, keep_box->min_pt.z,
             keep_box->max_pt.x, keep_box->max_pt.y, keep_box->max_pt.z};
  }
  std::vector<DeviceClipBox> deboxes;
  for (const auto& eb : exclude_boxes) {
    deboxes.push_back({eb.min_pt.x, eb.min_pt.y, eb.min_pt.z,
                       eb.max_pt.x, eb.max_pt.y, eb.max_pt.z});
  }

  const size_t nv = mesh.num_vertices();
  std::vector<float> sdf(nv);
  for (size_t i = 0; i < nv; ++i) {
    sdf[i] = eval_clip_sdf(
        mesh.vertices[i].x, mesh.vertices[i].y, mesh.vertices[i].z,
        dplanes.data(), static_cast<int>(dplanes.size()),
        clip_combine == ClipCombine::Union,
        keep_box.has_value(), dkbox,
        deboxes.data(), static_cast<int>(deboxes.size()));
  }

  const size_t nt = mesh.num_triangles();
  std::vector<uint8_t> tri_alive(nt, 0);
  for (size_t t = 0; t < nt; ++t) {
    uint32_t i0 = mesh.indices[3 * t];
    uint32_t i1 = mesh.indices[3 * t + 1];
    uint32_t i2 = mesh.indices[3 * t + 2];
    if (sdf[i0] >= 0.0f && sdf[i1] >= 0.0f && sdf[i2] >= 0.0f) {
      tri_alive[t] = 1;
    }
  }
  compact_mesh(mesh, tri_alive);
}

RGBColor sample_colormap(float t, const std::string& colormap) {
  t = std::clamp(t, 0.0f, 1.0f);
  auto lerp_rgb = [](const std::array<uint8_t, 3>& a,
                     const std::array<uint8_t, 3>& b,
                     float f) -> RGBColor {
    return {
        static_cast<uint8_t>(std::round((1.0f - f) * a[0] + f * b[0])),
        static_cast<uint8_t>(std::round((1.0f - f) * a[1] + f * b[1])),
        static_cast<uint8_t>(std::round((1.0f - f) * a[2] + f * b[2])),
    };
  };

  auto eval_stops = [&](const std::array<std::array<uint8_t, 3>, 6>& stops) {
    float scaled = t * 5.0f;
    int idx = std::min(4, static_cast<int>(scaled));
    return lerp_rgb(stops[static_cast<size_t>(idx)],
                    stops[static_cast<size_t>(idx + 1)],
                    scaled - static_cast<float>(idx));
  };

  if (colormap == "viridis") {
    static constexpr std::array<std::array<uint8_t, 3>, 6> stops = {{
        {68, 1, 84}, {65, 68, 135}, {42, 120, 142},
        {34, 168, 132}, {122, 209, 81}, {253, 231, 37}}};
    return eval_stops(stops);
  }
  if (colormap == "plasma") {
    static constexpr std::array<std::array<uint8_t, 3>, 6> stops = {{
        {13, 8, 135}, {106, 0, 168}, {177, 42, 144},
        {225, 100, 98}, {252, 166, 54}, {240, 249, 33}}};
    return eval_stops(stops);
  }
  if (colormap == "rainbow") {
    static constexpr std::array<std::array<uint8_t, 3>, 6> stops = {{
        {0, 0, 255}, {0, 255, 255}, {0, 255, 0},
        {255, 255, 0}, {255, 128, 0}, {255, 0, 0}}};
    return eval_stops(stops);
  }
  if (colormap == "rainbow-blended-white" || colormap == "rainbow-blender-white" ||
      colormap == "rainbow-white" || colormap == "rainbow_blended_white" ||
      colormap == "rainbow_blender_white" || colormap == "rainbow_white") {
    struct Stop {
      float pos;
      std::array<uint8_t, 3> rgb;
    };
    static constexpr std::array<Stop, 7> stops = {{
        {0.00f, {255, 255, 255}},
        {0.17f, {0, 0, 255}},
        {0.34f, {0, 255, 255}},
        {0.50f, {0, 255, 0}},
        {0.67f, {255, 255, 0}},
        {0.84f, {255, 0, 0}},
        {1.00f, {224, 0, 255}},
    }};
    for (size_t i = 0; i + 1 < stops.size(); ++i) {
      if (t <= stops[i + 1].pos) {
        float f = (t - stops[i].pos) / (stops[i + 1].pos - stops[i].pos);
        return lerp_rgb(stops[i].rgb, stops[i + 1].rgb, std::clamp(f, 0.0f, 1.0f));
      }
    }
    return {stops.back().rgb[0], stops.back().rgb[1], stops.back().rgb[2]};
  }
  // Default: turbo
  static constexpr std::array<std::array<uint8_t, 3>, 6> turbo_stops = {{
      {48, 18, 59}, {70, 134, 251}, {27, 229, 181},
      {164, 252, 60}, {251, 126, 33}, {122, 4, 3}}};
  return eval_stops(turbo_stops);
}

bool bake_vertex_colors(SurfaceMesh& mesh,
                        const std::string& field_name,
                        const std::string& colormap,
                        const std::optional<std::pair<float, float>>& range) {
  const size_t nv = mesh.num_vertices();
  if (nv == 0 || field_name.empty()) return false;

  const MeshAttribute* target = nullptr;
  for (const auto& a : mesh.attributes) {
    if (a.name == field_name) {
      target = &a;
      break;
    }
  }
  if (!target) return false;

  std::vector<float> scalars(nv, 0.0f);
  if (target->num_components == 1) {
    scalars = target->values;
  } else {
    int nc = target->num_components;
    for (size_t i = 0; i < nv; ++i) {
      float sq = 0.0f;
      for (int c = 0; c < nc; ++c) {
        float v = target->values[i * static_cast<size_t>(nc) + static_cast<size_t>(c)];
        sq += v * v;
      }
      scalars[i] = std::sqrt(sq);
    }
  }

  float vmin = 0.0f, vmax = 1.0f;
  if (range.has_value()) {
    vmin = range->first;
    vmax = range->second;
  } else {
    auto [mn_it, mx_it] = std::minmax_element(scalars.begin(), scalars.end());
    vmin = *mn_it;
    vmax = *mx_it;
  }

  float span = (vmax - vmin > 1e-20f) ? (vmax - vmin) : 1.0f;
  mesh.colors.resize(nv);
#pragma omp parallel for
  for (int64_t i = 0; i < static_cast<int64_t>(nv); ++i) {
    float t = (scalars[static_cast<size_t>(i)] - vmin) / span;
    mesh.colors[static_cast<size_t>(i)] = sample_colormap(t, colormap);
  }
  return true;
}

void transform_points(std::vector<Vec3f>& points, float scale, UpAxis up_axis) {
  if (scale == 1.0f && up_axis == UpAxis::Z) return;
#pragma omp parallel for
  for (int64_t i = 0; i < static_cast<int64_t>(points.size()); ++i) {
    Vec3f p = points[static_cast<size_t>(i)] * scale;
    if (up_axis == UpAxis::Y) {
      // Right-handed +90 deg rotation around X: (x, y, z) -> (x, -z, y) so Y-up becomes Z-up
      p = {p.x, -p.z, p.y};
    }
    points[static_cast<size_t>(i)] = p;
  }
}

void transform_mesh(SurfaceMesh& mesh, float scale, UpAxis up_axis) {
  if (scale == 1.0f && up_axis == UpAxis::Z) return;
  transform_points(mesh.vertices, scale, up_axis);
  if (up_axis == UpAxis::Y && mesh.normals.size() == mesh.vertices.size()) {
#pragma omp parallel for
    for (int64_t i = 0; i < static_cast<int64_t>(mesh.normals.size()); ++i) {
      Vec3f n = mesh.normals[static_cast<size_t>(i)];
      mesh.normals[static_cast<size_t>(i)] = {n.x, -n.z, n.y};
    }
  }
}

double compute_signed_volume(const SurfaceMesh& mesh) {
  const size_t nt = mesh.num_triangles();
  double vol6 = 0.0;
#pragma omp parallel for reduction(+ : vol6)
  for (int64_t t = 0; t < static_cast<int64_t>(nt); ++t) {
    size_t k = static_cast<size_t>(t);
    const Vec3f& v0 = mesh.vertices[mesh.indices[3 * k]];
    const Vec3f& v1 = mesh.vertices[mesh.indices[3 * k + 1]];
    const Vec3f& v2 = mesh.vertices[mesh.indices[3 * k + 2]];
    double cx = static_cast<double>(v1.y) * v2.z - static_cast<double>(v1.z) * v2.y;
    double cy = static_cast<double>(v1.z) * v2.x - static_cast<double>(v1.x) * v2.z;
    double cz = static_cast<double>(v1.x) * v2.y - static_cast<double>(v1.y) * v2.x;
    vol6 += static_cast<double>(v0.x) * cx +
            static_cast<double>(v0.y) * cy +
            static_cast<double>(v0.z) * cz;
  }
  return vol6 / 6.0;
}

void append_mesh(SurfaceMesh& dst, const SurfaceMesh& src) {
  if (src.empty()) return;
  if (dst.empty()) {
    dst = src;
    return;
  }
  const uint32_t v_offset = static_cast<uint32_t>(dst.vertices.size());
  dst.vertices.insert(dst.vertices.end(), src.vertices.begin(), src.vertices.end());
  if (!src.normals.empty()) {
    dst.normals.resize(v_offset, Vec3f{0, 0, 1});
    dst.normals.insert(dst.normals.end(), src.normals.begin(), src.normals.end());
  }
  if (!src.colors.empty() || !dst.colors.empty()) {
    dst.colors.resize(v_offset, RGBColor{200, 200, 200});
    if (!src.colors.empty()) {
      dst.colors.insert(dst.colors.end(), src.colors.begin(), src.colors.end());
    } else {
      dst.colors.resize(v_offset + src.vertices.size(), RGBColor{200, 200, 200});
    }
  }
  for (auto& da : dst.attributes) {
    bool matched = false;
    for (const auto& sa : src.attributes) {
      if (sa.name == da.name && sa.num_components == da.num_components) {
        da.values.insert(da.values.end(), sa.values.begin(), sa.values.end());
        matched = true;
        break;
      }
    }
    if (!matched) {
      da.values.resize(dst.vertices.size() * static_cast<size_t>(da.num_components), 0.0f);
    }
  }
  dst.indices.reserve(dst.indices.size() + src.indices.size());
  for (uint32_t idx : src.indices) {
    dst.indices.push_back(idx + v_offset);
  }
}

}  // namespace blastpost

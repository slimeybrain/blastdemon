# Implementation Plan: Voxelised GPU 3D FEM + Element Pinball Eroding Contact (1-Click MPM Switch)

## Goal Description

Enable taking any existing **3D MPM bullet-impact model** in BlastDaemon — preserving **100% of existing materials (including HE JWL / CREST / Lee-Tarver reactive burn), STLs, primitives, detonators, velocities, spin, and domain boundary conditions** — and switching it directly to **High-Resolution Voxelised GPU Explicit 3D FEM with 4-Octave Surface-Only Element-Center Pinball Eroding Self-Contact (Belytschko & Neal 1991)** to achieve crisp, non-blobby, `@terminal.frames`-caliber ballistic impacts and direct Blender export.

### Why This Architecture Fits BlastDaemon Cleanly
- **Full Material & HE Parity Already Exists:** `FEMSolver3DCUDA` (`backend/BlastSolver/fem_solver_3d_cuda.hpp`) already executes the exact same `MaterialTable3D` / `ConstitutiveDispatcher3D` / `JWLProgrammedBurn` / `CRESTReactiveBurn` / `LeeTarverIgnitionGrowth` / Johnson-Cook / Mie-Grüneisen / Concrete models as `MPMSolver3DCUDA`.
- **Compact & 10×–25× Faster Than Equivalent-Resolution MPM:** `1M` Hex8 elements uses only `~430 MB` VRAM (vs. `1.8–3.5 GB` for `8M`-particle MPM at the same `dx`), has `8×` fewer constitutive evaluations and `~80×–200×` fewer global atomics, skips LBVH allocation in Pinball mode, and requires zero Marching Cubes surface reconstruction.
- **Element-Center Pinballs Solve Co-Grid Unbonded Parts Exactly:** On a shared voxel grid of pitch `dx`, adjacent unbonded parts have element centers `1.0 * dx` apart and inscribed radii `R_e = 0.5 * dx` → **exact `g = 0.0` flush tangent contact at `t = 0`** with a well-defined normal, zero artificial overlap, zero `t = 0` exclusion hacks, and automatic eroding self-contact.
- **Zero-Penetration at Full Acoustic `dt`:** Belytschko-Neal velocity-impulse + Coulomb friction contact (`v_corr = max(0, -v_n) + beta * (pen / dt)`, `J_n = m_eff * v_corr`, with 2 Jacobi-relaxed sweeps on the surface pinballs) enforces tight non-penetration (`pen < 0.01 * dx`) without shrinking the explicit acoustic CFL timestep.

```mermaid
flowchart LR
    A["Existing MPM 3D Model<br/>(STLs, Primitives, Materials, HE, Detonators, 6-Face BCs)"] -->|"1-Click Clone in Pipeline Browser"| B["Voxelised FEM 3D Model<br/>(Shared DomainMesh3D Voxel Grids)"]
    B --> C["OpenMP High-Res STL/Primitive Voxelizer<br/>(Up to 512/axis, Shared-Grid Dedup, Thin-Wall Safe, Spin)"]
    C --> D["FEMSolver3DCUDA<br/>(Hex8-1pt / Tet4-ANP + JC/MG/HE + Compression-Safe Erosion)"]
    D --> E["GPU 4-Octave Surface-Only Element Pinball Contact<br/>(2 Jacobi Impulse Sweeps + Erode-to-Pinball + 6-Face Domain BCs)"]
    E --> D
    D --> F["GPU-Resident Exposed Facet Compaction<br/>(Viewport Telemetry + Async VTU with VTK_VERTEX Pinballs)"]
    F --> G["blastpost fem-mesh<br/>(Per-Part Exterior + Fresh Crater Faces + Pinball Debris -> Blender)"]
```

---

## Key Engineering Defaults

- `pinball_radius_scale = 1.0` × exact element inscribed radius `r_in` (`0.5 * cbrt(V0)` at centroid for Hex8; `3 * V0 / A_total` at exact incenter for Tet4 — guaranteeing exact `g >= 0` flush contact with zero `t = 0` overlap for both topologies).
- `erode_to_pinballs = true` in Pinball mode (eroded elements convert into free momentum-conserving DEM pinballs).
- **Material-Failure-First Erosion:** `enable_timestep_erosion = true` (`timestep_erosion_factor = 0.10`, `min_volume_ratio = 0.05`), `enable_damage_erosion = true` gated strictly by `crack_open_erosion_ratio = 1.30` (`V / V0 > 1.30`), `enable_strain_erosion = false`, `enable_stress_erosion = false`. Intact/compressed failed material handles large plastic flow; only super-distorted or visibly open tensile crack elements erode.
- HE energetic materials automatically default to `max_volume_ratio = 50.0` so expanding detonation products never erode prematurely.
- 1-click **"Clone as Voxelised FEM (Pinball)"** creates a **non-destructive sibling model tab** so you can run and compare MPM vs. Voxelised FEM side-by-side.

---

## Proposed Changes

### Phase 1: GPU 4-Octave Surface-Only Element Pinball Contact, Erode-to-Pinball, Brittle-Safe Erosion & 6-Face Domain BCs

#### [MODIFY] `backend/BlastSolver/fem_solver_3d.hpp`
- Extend `FEMContactSearchMethod`:
  ```cpp
  enum class FEMContactSearchMethod {
      HierarchicalOctaveGrid = 0,
      LinearBVH = 1,
      ElementPinball = 2   // Belytschko-Neal (1991) surface-only 4-octave element pinball contact
  };
  ```
- Extend `FEMErosionCriteria<T>`:
  - `T crack_open_erosion_ratio{1.30f};` — damage-based erosion triggers only when `V / V0 > crack_open_erosion_ratio` (preventing compressed brittle cores/ceramics from evaporating under shock reflection).
  - `bool erode_to_pinballs{false};` — eroded elements become free momentum-conserving DEM pinballs (`x_e, v_e, m_e, R_e, part_id, mat_id, temperature`).
  - Automatic HE expansion guard: for energetic materials (`JWLProgrammedBurn`, `CRESTReactiveBurn`, `LeeTarverIgnitionGrowth`), use `max(max_volume_ratio, 50.0f)` unless explicitly configured lower on the HE material.
- Add 6-face domain boundary condition enum & struct (`FEMDomainBoundaryCondition`: `Infinite = 0`, `Transmitting = 1`, `Reflecting = 2`, `RigidWall = 3`) + `setDomainBoundaryConditions(x_min, x_max, y_min, y_max, z_min, z_max)` and `m_pinball_radius_scale{1.0f}` on `FEMSolver3D` / `FEMSolver3DCUDA`.
- Add lean `48-byte` `FEMPinball3D<T>` struct (`x[3], v[3], m, R, elem_id, part_id, mat_id, flags` where `flags` encodes `is_active`, `is_surface`, `is_free_debris`).

#### [MODIFY] `backend/BlastSolver/fem_solver_3d_cuda.hpp` & `backend/BlastSolver/fem_solver_3d_cuda.cu`
- **Compact Memory Allocation:** In `ElementPinball` mode, skip allocating the heavy LBVH & facet-hash buffers (`m_d_bvh_*`, `m_d_cell_facet_ids`); allocate only `m_d_pinballs` (`48 B/elem`), `m_d_pinball_cell_head` (`4 * table_size * 4 B`), `m_d_pinball_next` (`4 B/elem`), and `m_d_pinball_dv` (`12 B/elem` for Jacobi sweeps).
- Implement 4 lean CUDA kernels for `FEMContactSearchMethod::ElementPinball`:
  1. `fem_pinball_sync_elements_kernel_3d`:
     - **Intact elements with >= 1 exposed face (`has_exposed_face`):** computes exact inscribed sphere center & radius (`Hex8`: centroid `w_k = 1/8`, `r_in = 0.5 * cbrt(V0)`; `Tet4`: exact incenter `w_k = A_k / A_total`, `r_in = 3 * V0 / A_total`), `R_e = pinball_radius_scale * r_in`, and mass-weighted velocity `v_e`. Interior elements surrounded on all faces by intact neighbors are skipped (`~10×–15×` less contact work!).
     - **Newly eroded elements (`erode_to_pinballs == true`):** latches `is_free_debris = true` with exact pre-erosion `(x_e, v_e, m_e, R_e, temperature)` and advances free debris via 2nd-order Velocity-Verlet (`x_e += v_e * dt`, gravity).
     - **CFL Velocity Guard (Directive 19 realizability):** guards any NaN/Inf or runaway free pinball exceeding the single-step CFL non-tunneling limit `0.5 * (2 * R_e) / dt`.
     - **6-Face Domain Boundary Conditions:** applies `Infinite` (no-op), `Transmitting` (deactivate free pinballs exiting `[xmin..xmax, ymin..ymax, zmin..zmax]`), `Reflecting` (elastic/symmetry bounce `v_n = -e * v_n`, tangential free), or `RigidWall` (bounce + Coulomb friction) to free pinballs (and intact FEM nodes in `launch_fem_nodal_full_step_kernel_3d`).
  2. `fem_pinball_clear_hash_kernel_3d`: resets the 4-octave hash table heads (`4 * table_size`).
  3. `fem_pinball_insert_kernel_3d`: inserts **only** exposed surface elements + active free debris into radius octave `L_e = clamp(floor(log2(2 * R_e / base_cell)), 0, 3)` using infinite signed-integer coordinate hashing `(floor(x / cell_size), ...)` + `atomicExch` linked list.
  4. `fem_pinball_resolve_contact_kernel_3d` (**2 Jacobi-relaxed impulse sweeps**, `omega = 0.5`):
     - Each active surface/debris pinball `e` loops over `3×3×3` neighbor cells across octaves `L >= L_e`.
     - **Exact shared-node exclusion:** if both `e` and `nb` are intact FEM elements, skip if they share any corner node ID (register-only check — zero adjacency memory!). Unbonded co-grid parts share no node IDs, so they engage cleanly at exact `g = 0`.
     - Compute gap `g = |x_nb - x_e| - (R_e + R_nb)`. If `g < 0`:
       - Compute `v_corr = max(0, -v_n) + beta * (-g / dt)` (`beta = 0.35`), `J_n = m_eff * v_corr`, and Coulomb friction `J_t = min(m_eff * |v_t|, mu * J_n)`.
       - Clamp per-pair `|dv|` to `0.5 * h_min / dt`.
       - Distribute `f_contact = J / dt` to intact element corner nodes via `atomicAdd` using exact weights `w_k` (`1/8` Hex8, `A_k / A_total` Tet4), or update `v_e` directly for free eroded pinballs!
- Implement matching CPU reference path in `backend/BlastSolver/fem_contact_3d.cpp` for strict CPU/GPU parity verification.
- Update `launch_fem_initial_timestep_erosion_kernel_3d` & CPU `evaluateErosionCriteria` with compression-safe brittle fracture gating (`V / V0 > crack_open_erosion_ratio`) and HE `max_volume_ratio` exemption.

---

### Phase 2: 100% GPU-Resident Eroding Surface Extraction (No PCIe Stalls)

#### [MODIFY] `backend/BlastSolver/fem_solver_3d_cuda.hpp` & `backend/BlastSolver/fem_solver_3d_cuda.cu`
- Add `rebuildSurfaceTopologyOnDevice()`:
  - When elements erode (without cohesive node-splitting or MPM debris conversion), run `fem_extract_exposed_facets_kernel_3d_device` + `fem_compact_surface_nodes_kernel_3d_device` strictly on `m_cuda_stream` using `m_d_face_neighbors`.
  - Immediately updates per-element `has_exposed_face` flags on GPU so newly uncovered interior elements enter the Surface-Only Pinball hash on the very next substep — eliminating full PCIe host-device round-trips (`20×–50×` speedup during active penetration).

---

### Phase 3: Shared World-Space Voxel Grids, High-Res OpenMP Thin-Wall STL Voxelizer & Full MPM Parity

#### [MODIFY] `backend/BlastSolver/fem_solver_3d.hpp` & `backend/BlastSolver/fem_solver_3d.cpp`
- Upgrade `addSTLMesh`:
  - Lift the hardcoded `128` voxel clamp to `512` per axis (with explicit element-count / VRAM safety logging).
  - Add **shared world-space lattice snapping** (`voxel_size > 0`, `voxel_origin_x/y/z`) + **shared-grid occupancy deduplication** (`m_occupied_voxels` keyed by `(grid_key, i, j, k)`) so all STLs sharing a `DomainMesh3D` voxel grid (copper jacket + lead filler + AP steel core) meet **flush to machine precision** with zero sub-voxel overlap or duplicate voxels!
  - Add **pinhole-free thin-wall triangle-voxel intersection fallback** (marks unoccupied voxels intersected by STL triangles, respecting part priority so inner cores claim voxels first) → 100% watertight copper jackets.
  - Parallelize the ray-casting voxelization loop with `#pragma omp parallel for schedule(dynamic)` (`< 0.5 s` for `1M` elements).
- Add `addVoxelizedSphereMesh(...)` (world-space lattice-aligned), `addGradedBoxMesh(...)` (radially graded armor plates), `Symmetry X/Y/Z` BC support, and `angular_vel_x/y/z` rifling spin initialization (`v_i += omega × (x_i - x_com)`).
- Update `backend/BlastSolver/VTKWriter.hpp` / `VTKWriter.cpp` so free eroded pinballs are written cleanly as `VTK_VERTEX (1)` cells (with `Radius`, `Velocity`, `Temperature`, `Part_ID`, `Material_ID`) inside the same FEM `.vtu` file!

#### [MODIFY] `backend/BlastSolver/main.cpp`
- In `INIT_FEM_3D`:
  - Parse `"Element Pinball (Eroding Self-Contact)"` → `FEMContactSearchMethod::ElementPinball`, `pinball_radius_scale`, `erode_to_pinballs`, `crack_open_erosion_ratio`, and 6-face domain BCs (`bc_x_min` .. `bc_z_max`).
  - Parse per-object or domain-inherited `voxel_size` and `voxel_origin_x/y/z` (from linked `DomainMesh3D`).
  - Handle `shape_type == "Sphere"` via `addVoxelizedSphereMesh`, pass `angular_vel_x/y/z`, and strictly respect `"Hex8"` for STL objects.

---

### Phase 4: Frontend SSOT Wiring, Per-Object `DomainMesh3D` Voxel Grids & 1-Click MPM → FEM Clone

Strictly adhering to **Directives 6, 12, 15, and 18**:

#### [MODIFY] `frontend/src/serialization.ts`
- **Fix STL `Hex8` override bug** at lines 4523–4527: stop silently overriding `element_topology: 'Hex8'` to `'Tet4_ANP'` for STL objects.
- Resolve shared voxel grid (`voxel_size`, `voxel_origin_x/y/z`, domain bounds) from a `DomainMesh3D` connected to `FEMObject3D` (if present), falling back to the `DomainMesh3D` connected to `FEMDomain3D`, falling back to `FEMDomain3D.voxel_size`.
- Serialize `voxel_size`, `voxel_origin_x/y/z`, `pinball_radius_scale`, `erode_to_pinballs`, `crack_open_erosion_ratio`, `bc_x_min`..`bc_z_max`, `angular_vel_x/y/z`, and `Sphere` radius.
- Add `voxel_size`, `pinball_radius_scale`, and `crack_open_erosion_ratio` to `numericKeys` across all 4 required files:
  - `frontend/src/serialization.ts`
  - `frontend/src/property-editor.ts`
  - `frontend/src/node-viewer.ts`
  - `frontend/src/graph-renderer.ts`

#### [MODIFY] `frontend/src/property-grid.ts`, `property-editor.ts`, `graph-renderer.ts`, `node-viewer.ts`, `state-manager.ts`, `parameter-definitions.ts`
- Add `'Element Pinball (Eroding Self-Contact)'` to `contact_search_method` dropdown in all 4 UI components, plus `bc_x_min`..`bc_z_max` dropdowns (`Infinite`, `Transmitting`, `Reflecting`, `Rigid Wall`) on `FEMDomain3D`.
- Register `voxel_size`, `pinball_radius_scale`, `erode_to_pinballs`, `crack_open_erosion_ratio`, and FEM 6-face domain BCs in `parameter-definitions.ts` with full engineering documentation, and align defaults identically between `state-manager.ts` and `graph-renderer.ts`.

#### [MODIFY] `frontend/src/pipeline-browser.ts`
- Allow 1-click linking of a `DomainMesh3D` voxel grid to `FEMDomain3D` (default shared grid) and optionally to individual `FEMObject3D`s (per-object voxel grid override) via `showQuickAssignPopup`.
- Add a first-class 1-click action **"Clone as Voxelised FEM (Pinball)"** directly on `MPMDomain3D` model/domain rows in the Pipeline Browser:
  - Clones into a sibling `FEMDomain3D` model (leaving the original MPM model untouched).
  - Reuses/clones the existing `DomainMesh3D` as the shared world-space voxel grid so all parts align flush on the exact same lattice.
  - Copies all `Material` nodes (including HE reactive burn, JC, Concrete), `STLGeometry` nodes, `Detonator` nodes, `VTKOutput`, `Telemetry3DViewport`, and maps 6-face domain BCs from `MPMDomain3D` → `FEMDomain3D`.
  - Converts every `MPMObject3D` (STL, Box, Cylinder, Sphere, transforms, velocities, `angular_vel_x/y/z`, material links) into a `FEMObject3D` (`element_topology: 'Hex8'`).
  - Sets `device: 'CUDA (GPU)'`, `contact_search_method: 'Element Pinball (Eroding Self-Contact)'`, `erode_to_pinballs: true`, isotropic petalling defaults (`enable_heterogeneity: true`, `enable_nonlocal_damage: true`), and material-failure-first erosion defaults (`enable_timestep_erosion: true`, `timestep_erosion_factor: 0.10`, `min_volume_ratio: 0.05`, `enable_damage_erosion: true`, `crack_open_erosion_ratio: 1.30`, `enable_strain_erosion: false`, `enable_stress_erosion: false`), calling `setModelStatus(newModelId, 'UNINITIALIZED')`.

---

### Phase 5: Direct FEM-to-Blender Surface Mesh Exporter (`blastpost fem-mesh`)

#### [NEW] `backend/BlastPost/include/blastpost/pipeline/fem_mesh_pipeline.hpp`
#### [NEW] `backend/BlastPost/src/pipeline/fem_mesh_pipeline.cpp`
#### [MODIFY] `backend/BlastPost/src/io/vtu_reader.cpp` & `backend/BlastPost/src/main.cpp`
- Extend `vtu_reader` to parse `VTK_HEXAHEDRON (12)`, `VTK_TETRA (10)`, and `VTK_VERTEX (1)` (free eroded pinballs) + cell/point data (`Part_ID`, `Material_ID`, `VonMises_Stress`, `Plastic_Strain`, `Damage`, `Temperature`, `Radius`).
- Implement `blastpost fem-mesh <input.vtu | dir> [options]`:
  - Extracts strictly **boundary faces** (faces referenced by exactly 1 active cell) via fast sorted face-hash deduplication — capturing the exterior + every newly exposed crater wall & shard face with **zero Marching Cubes blurring**.
  - Writes free eroded pinball debris (`VTK_VERTEX`) to a companion `*_pinballs.ply` cloud for instancing sharp micro-shards/sparks in Blender.
  - Splits output per `Part_ID` / `Material_ID` into `.ply` / `.obj` sequences with `--flat` or `--crease-angle <deg>` (default `35°`) normals and `VonMises_Stress` / `Plastic_Strain` / `Temperature` vertex attributes + optional `--color-by`.

---

## Verification Plan

All verification executes genuine solver binaries (`FEMSolver3DCUDA`, `FEMSolver3D`, `blastpost`) on concrete 3D meshes (strictly adhering to Directives 16, 17, 19, and 20).

### Automated Tests
1. **Build & Existing FEM Regression Suite:**
   ```bash
   make BlastSolver blastpost frontend
   ./backend/build/test_fem_3d_ballistic_compare
   ./backend/build/test_fem_3d_erosion_stability
   ./backend/build/test_fem_3d_gpu_contact_methods
   ```
2. **New Pinball Eroding Self-Contact & Ballistics Suite (`test_fem_3d_pinball_ballistics`):**
   - **Elastic Collision Momentum & Energy Parity:** Two Hex8 blocks colliding via `ElementPinball` (`e_momentum <= 1e-12`, `e_energy <= 1e-3`, `pen < 0.01 * dx`, CPU vs. GPU parity `< 1e-4`).
   - **Unbonded Co-Grid Flush Contact (`t = 0`):** Two unbonded parts voxelised on the same grid moving together at `850 m/s` → exact zero spurious separation (`max |f_contact| == 0`).
   - **Brittle Core Non-Evaporation:** Hardened brittle steel / ceramic projectile impacting RHA at `850 m/s` with `crack_open_erosion_ratio = 1.15` → compressed damaged bulk retains `> 70%` solid FEM elements while tensile crack planes erode cleanly to momentum-conserving pinballs (`e_momentum <= 1e-3`).
   - **6-Face Domain BCs:** Free eroded pinballs cleanly bounce on `Reflecting` / `RigidWall` faces and deactivate on `Transmitting` faces.
   - **High-Velocity Penetration & HE Compatibility:** Voxelised Hex8 hardened steel penetrator (`775 m/s`) into `22 mm` RHA steel plate (JC + MG + `erode_to_pinballs`), plus voxelised Hex8 `JWLProgrammedBurn` HE charge accelerating a Hex8 steel flyer plate (`max_volume_ratio` expansion verified).
3. **`blastpost fem-mesh` Test:**
   - Export an eroded Hex8 + `VTK_VERTEX` pinball `.vtu`, run `blastpost fem-mesh --flat --color-by VonMises_Stress`, and validate output PLYs via `backend/BlastPost/tests/test_blender_ply.py`.

### Manual Verification
1. Open an existing MPM bullet-impact model (with STLs, JC steel/copper, and/or HE) in BlastDaemon.
2. Click **"Clone as Voxelised FEM (Pinball)"** in the Pipeline Browser, run on GPU, and compare crater sharpness, petalling, fragmentation, and speed side-by-side against MPM.
3. Run `blastpost fem-mesh` on the exported `.vtu` sequence and inspect the per-part `.ply` + `*_pinballs.ply` meshes in Blender.

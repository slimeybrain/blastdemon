# `blastpost` User Guide

> **Living Document:** This user guide is the canonical, continually maintained reference for `blastpost` (see Directive 24 in `AGENTS.md`). Whenever CLI options, presets, defaults, subcommands, output formats, or workflows in `backend/BlastPost/` change, update this file and verify synchronization with `python3 scripts/check_blastpost_guide.py`.

`blastpost` is BlastDaemon's standalone **C++20 + CUDA / OpenMP** command-line utility for post-processing `.vtu` MPM particle simulation outputs into clean, compact, attribute-rich surface meshes and point clouds for Blender, ParaView, and downstream CAD/CAE workflows.

It uses a **sparse `8×8×8` active-brick architecture**, so memory scales strictly with occupied particle volume rather than bounding-box air—allowing widely scattered fragmentation and ejecta domains to be reconstructed rapidly on GPU (CUDA) or CPU (OpenMP).

---

## 1. Building & Testing

From the repository root:

```bash
# Build blastpost (CUDA + OpenMP)
make blastpost

# Run BlastPost unit & parity tests
ctest --test-dir build -R blastpost --output-on-failure
```

Alternatively, with CMake directly:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target blastpost -j
```

The resulting binary is `./build/blastpost`. Run `./build/blastpost --help` (or `-h`) at any time to display the built-in usage summary.

---

## 2. Subcommands Overview

| Subcommand | Usage | Purpose |
|---|---|---|
| `info` | `blastpost info <input.vtu>` | Inspect point/cell counts, encoding, spatial bounds, estimated particle spacing `dp`, `PointData` arrays, and `Material_ID` / `ObjectID` breakdowns. |
| `surface` | `blastpost surface <input.vtu \| dir \| glob...> [options]` | Reconstruct watertight, per-material surface meshes from MPM point clouds with optional clipping, smoothing, decimation, and field interpolation. |
| `points` | `blastpost points <input.vtu \| dir \| glob...> [options]` | Export filtered/strided MPM point clouds as compact binary `.ply` files for Blender Geometry Nodes or point renderers. |

**Input Resolution:**
- Pass a single `.vtu` file, one or more directories (all `.vtu` files inside are collected and sorted alphabetically), or quoted shell globs (e.g., `"out/vtk_output_mpm_*.vtu"`).
- Multiple inputs are processed sequentially as a batch time-series.

---

## 3. Quick-Start Workflows

### 3.1 Inspect a VTU File
Always start with `info` to check domain bounds, available field names, material IDs, and the suggested `--voxel-size`:

```bash
./build/blastpost info /path/to/vtk_output_mpm_0000000250.vtu
```

### 3.2 Reconstruct Half-Model Per-Material Surfaces for Blender (in mm)
```bash
./build/blastpost surface /path/to/vtk_output_mpm_0000000250.vtu \
  --out-dir ./meshes_25us \
  --voxel-size 0.0001375 \
  --quality high \
  --min-density 3 \
  --clip 0,0,0:0,0,1 \
  --fields Pressure,Plastic_Strain,Damage,von_Mises_Stress \
  --color-by Plastic_Strain --colormap turbo \
  --decimate 0.35 \
  --scale 1000 \
  --verbose
```

### 3.3 Batch Process a Time-Series Animation
`blastpost` automatically locks estimated `dp` and voxel size across batch frames. Passing an explicit `--voxel-size` and `--color-range` guarantees completely flicker-free geometry and consistent color scales across the entire sequence:

```bash
./build/blastpost surface "/path/to/vtk_output_mpm_*.vtu" \
  --out-dir ./anim_ply \
  --voxel-size 0.00014 \
  --quality medium \
  --min-density 3 \
  --clip 0,0,0:0,0,1 \
  --color-by Plastic_Strain --color-range 0,1.5 \
  --scale 1000
```

### 3.4 Export a Filtered Point Cloud for Blender Geometry Nodes
```bash
./build/blastpost points /path/to/vtk_output_mpm_0000000250.vtu \
  --out-dir ./pts_25us \
  --min-density 3 \
  --stride 2 \
  --fields Plastic_Strain,Velocity \
  --color-by Velocity_mag \
  --scale 1000
```

---

## 4. Quality Presets & Surface Reconstruction (`surface`)

Choose a preset with `--quality <preset>`. Any explicit flag (`--method`, `--voxel-scale`, `--smooth-iters`, `--decimate`, `--target-tris`) overrides the preset default.

| Preset | Default `--method` | Default `--voxel-scale` (when `--voxel-size` omitted) | Default `--smooth-iters` | Default `--decimate` | Typical Use Case |
|---|---|---|---|---|---|
| `draft` | `isotropic` | `1.5 × dp` | `2` | `0.25` (25% tris) | Fast previews & clipping checks |
| `medium` *(default)* | `isotropic` | `1.0 × dp` | `4` | `0.50` (50% tris) | Balanced animations & general use |
| `high` | `anisotropic` | `0.75 × dp` | `4` | `0.80` (80% tris) | Crisp edges, thin walls, hero renders |
| `ultra` | `anisotropic` | `0.50 × dp` | `5` | `1.00` (no decimation) | Maximum geometric fidelity |

### Reconstruction Tuning Options

| Flag | Default | Description |
|---|---|---|
| `--quality <preset>` | `medium` | Select `draft`, `medium`, `high`, or `ultra`. |
| `--voxel-size <float>` | Auto (`voxel_scale × dp`) | Fixed voxel spacing `h` in simulation units (meters). Strongly recommended for animations. |
| `--particle-spacing <float>` | Auto-estimated | Override intrinsic MPM particle spacing `dp` (normally estimated from the largest material group). |
| `--voxel-scale <float>` | Preset (`0.50–1.50`) | Multiplier on `dp` (`h = voxel_scale × dp`) when `--voxel-size` is omitted. |
| `--method <mode>` | Preset | `isotropic` (`iso`) for fast spherical SPH kernels, or `anisotropic` (`aniso`) for Yu–Turk covariance-stretched kernels on thin structures and sharp edges. |
| `--radius-scale <float>` | `2.0` | Kernel support radius multiplier on `dp` (`R = max(radius_scale × dp, 1.8 × h)`). |
| `--iso <float>` | `0.5` | Volume-calibrated SPH isosurface threshold. Lower values inflate slightly; higher values tighten the shell. |
| `--aniso-kr <float>` | `4.0` | Maximum singular-value stretch ratio for `anisotropic` reconstruction. |

---

## 5. Particle Filtering & Cross-Section Clipping (`surface` & `points`)

All spatial filters and clip primitives operate in **native simulation coordinates** (prior to `--scale` and `--up-axis`).

### 5.1 Low-Density Spray & Island Filtering

| Flag | Scope | Default | Description |
|---|---|---|---|
| `--min-density <float>` | `surface`, `points` | Off | Exclude particles whose density field is below the threshold (e.g. `--min-density 3` to suppress mist/spray). |
| `--density-field <name>` | `surface`, `points` | `Particle_Density` | Scalar VTU `PointData` field inspected by `--min-density`. |
| `--min-neighbors <int>` | `surface` | `0` | Exclude particles with fewer than `N` geometric neighbors inside the kernel support radius. |
| `--min-component-tris <int>` | `surface` | `0` | Remove disconnected floating mesh islands smaller than `N` triangles after extraction. |

### 5.2 Half-Space & Box Clipping

| Flag | Scope | Default | Description |
|---|---|---|---|
| `--clip <px,py,pz:nx,ny,nz>` | `surface`, `points` | None | Keep half-space `dot(x - p, n) >= 0`. Normal `n` is auto-normalized. Repeatable for multi-plane cuts. |
| `--clip-combine <mode>` | `surface`, `points` | `intersect` | `intersect` (`and`): keep points satisfying **all** `--clip` planes (half/quarter models). `union` (`or`): keep points satisfying **any** `--clip` plane (carving out a cutaway wedge). |
| `--clip-mode <mode>` | `surface` | `capped` | `capped`: sharp CSG planar cap on the implicit field with interpolated interior fields (vertices on cap planes are pinned during smoothing/decimation). `particles`: discard particles before splatting (rounded cut edge, no flat cap). `mesh`: slice extracted triangles post-reconstruction (hollow/open shell). |
| `--keep-box <x0,y0,z0,x1,y1,z1>` | `surface`, `points` | None | Crop strictly to an axis-aligned bounding box. |
| `--exclude-box <x0,y0,z0,x1,y1,z1>` | `surface`, `points` | None | Carve out an axis-aligned box region. Repeatable. |

**Clipping Examples:**
- **Half-model (`z >= 0`):** `--clip 0,0,0:0,0,1`
- **Quarter-model (`x >= 0` AND `z >= 0`):** `--clip 0,0,0:1,0,0 --clip 0,0,0:0,0,1`
- **90-degree cutaway wedge (remove `x < 0` AND `z < 0`):** `--clip 0,0,0:1,0,0 --clip 0,0,0:0,0,1 --clip-combine union`

---

## 6. Material Grouping, Field Interpolation & Vertex Coloring

| Flag | Scope | Default | Description |
|---|---|---|---|
| `--group-by <field>` | `surface`, `points` | `Material_ID` | Partition particles by `Material_ID` (falls back to `ObjectID` if missing), `ObjectID`, or `none`. Separate reconstruction prevents blurring across material interfaces. |
| `--materials <id,id,...>` | `surface`, `points` | All | Restrict processing to the specified comma-separated group IDs (e.g., `--materials 0,2`). |
| `--split-objects` | `surface`, `points` | On *(default)* | Emit one file per group (`<base>_mat_<id>_<frame>.<ext>` or `<base>_obj_<id>_<frame>.<ext>`, keeping the trailing frame number at the end for Blender sequence import). |
| `--merge` | `surface`, `points` | Off | Merge all processed groups into one output file. In `surface` mode, attaches `Material_ID` / `ObjectID` as a vertex attribute and re-bakes `--color-by` using the unified global range (unless `--color-range` is set). |
| `--fields <name,name\|all>` | `surface`, `points` | None | Interpolate (for `surface`) or copy (for `points`) VTU `PointData` arrays onto output vertices. Use `all` (or `*`) for every array. In `.ply`, 3-component vectors are stored as `<name>_x`, `<name>_y`, `<name>_z`. |
| `--color-by <field>` | `surface`, `points` | None | Bake 8-bit RGB vertex colors (`red`, `green`, `blue`) from a scalar field, or append `_mag` to a vector field (e.g., `Velocity_mag`). |
| `--colormap <name>` | `surface`, `points` | `turbo` | Colormap for `--color-by`: `turbo`, `viridis`, `plasma`, or `rainbow`. |
| `--color-range <min,max>` | `surface`, `points` | Auto min/max | Explicit clamp range for `--color-by` (essential for consistent color scales across animations). |

---

## 7. Mesh Compactness, Coordinate Transforms, Output & Execution

| Flag | Scope | Default | Description |
|---|---|---|---|
| `--smooth-iters <int>` | `surface` | Preset (`2–5`) | Taubin volume-preserving smoothing iterations (pins vertices lying on `capped` clip planes). |
| `--decimate <ratio>` | `surface` | Preset (`0.25–1.0`) | Garland–Heckbert QEM triangle retention ratio in `(0, 1]` (e.g., `0.35` retains 35% of triangles). |
| `--target-tris <int>` | `surface` | Unset | Explicit QEM target triangle count per surface (overrides `--decimate`). |
| `--stride <int>` | `points` | `1` | Keep every `N`-th filtered particle for lightweight point-cloud previews. |
| `--scale <float>` | `surface`, `points` | `1.0` | Coordinate multiplier (e.g., `--scale 1000` converts meters to millimeters). |
| `--up-axis <z\|y>` | `surface`, `points` | `z` | `z`: keep native `(x, y, z)`. `y`: apply right-handed `+90°` X-rotation `(x, y, z) -> (x, -z, y)` so Y-up simulations become Z-up in Blender. |
| `-o, --output <path>` | `surface`, `points` | Auto from input | Output file path (single merged file) or stem prefix when splitting per material (`<stem>_mat_<id>.<ext>`). Inferred format applies if `--format` is omitted. |
| `--out-dir <dir>` | `surface`, `points` | Input directory | Destination directory (created automatically if it does not exist). |
| `--format <fmt>` | `surface` | `ply` | Output mesh format: `ply` (default, binary little-endian, full attributes & colors), `vtp` (VTK XML PolyData for ParaView), `stl` (geometry only), or `obj` (geometry + normals). `points` always writes `.ply`. |
| `--ascii` | `surface`, `points` | Off (binary) | Write human-readable ASCII instead of compact binary little-endian. |
| `--backend <mode>` | `surface` | `auto` | Compute backend: `auto` (CUDA if available, else OpenMP CPU), `cuda` (`gpu`), or `cpu`. |
| `--threads <int>` | `surface`, `points` | All cores (`0`) | Limit OpenMP CPU thread count. |
| `-v, --verbose` | `surface`, `points` | Off | Print active backend/GPU name, per-stage timings (`vtu_read`, `estimate_spacing`, `mesh_post_ops`, `write_mesh`, `total_frame`), and active brick counts. |
| `-h, --help` | All | — | Display CLI usage summary and exit. |

---

## 8. Blender Import Guide

1. **Import PLY:** Use **File → Import → Stanford PLY (.ply)** (or in Python: `bpy.ops.wm.ply_import(filepath=path, import_attributes=True)`).
2. **Preserve Simulation Fields:** Make sure **Import Attributes** is checked. Every `--fields` array appears under **Object Data Properties → Attributes** as `float` point attributes.
3. **Display Baked Colors (`--color-by`):** In the Shader Editor, add an **Input → Attribute** node, set **Name** to `Col`, and connect **Color** to your shader's **Base Color**.
4. **Drive Shaders Directly from Raw Physics Fields:** Add an **Input → Attribute** node with the field name (e.g., `Plastic_Strain`, `Damage`, `Pressure`), pass **Fac** through a **Map Range** + **Color Ramp** node, and plug into **Base Color**, **Roughness**, or **Emission**.
5. **Scale & Viewport Clipping:** For millimeter- or centimeter-scale MPM simulations stored in meters, export with `--scale 1000` so meshes sit comfortably at Blender's default camera clip distances.

---

## 9. Maintenance & Synchronization Check

To verify that every CLI flag and subcommand implemented in `backend/BlastPost/src/main.cpp` is documented in this guide (and that no raw LaTeX delimiters are present), run:

```bash
python3 scripts/check_blastpost_guide.py
```

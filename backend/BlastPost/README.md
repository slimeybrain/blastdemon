# `blastpost` — Standalone Blast Demon VTU Post-Processing Utility

`blastpost` is a zero-Python-dependency **C++20 + CUDA + OpenMP** command-line utility for post-processing Blast Demon `.vtu` simulation outputs into compact, attribute-rich, Blender-ready surface meshes and point clouds.

> **Full User Guide:** For the complete, continually maintained CLI reference, quality preset table, clipping modes, and Blender import guide, see [BLASTPOST_USER_GUIDE.md](../../BLASTPOST_USER_GUIDE.md).

## Key Features
- **Sparse `8×8×8` Active-Brick Architecture**: Memory scales strictly with occupied particle volume rather than bounding-box air, handling widely scattered fragmentation domains effortlessly on both GPU (CUDA) and CPU (OpenMP).
- **Per-Material Surface Extraction**: Automatically separates `Material_ID` (or `ObjectID`) groups into independent watertight surfaces (`<base>_mat_<id>_<frame>.ply`) without smearing across contact boundaries.
- **Volume-Calibrated Isotropic & Yu–Turk Anisotropic Kernels**: Fixed `--voxel-size` support for temporally flicker-free animations, with `draft`, `medium`, `high`, and `ultra` quality presets.
- **Low-Density Spray Exclusion**: `--min-density` filters out isolated spray/mist particles via `Particle_Density` (plus `--min-neighbors` geometric filtering).
- **Capped Multi-Plane & Box Clipping**: Plot half/quarter cross-sections (`--clip px,py,pz:nx,ny,nz`) or carve out wedges/boxes (`--clip-combine union`, `--exclude-box`, `--keep-box`) with razor-sharp planar caps and interpolated interior fields.
- **Compact Blender 5.2 Binary `.ply` Export**: Edge-indexed Marching Cubes, volume-preserving Taubin smoothing, Garland–Heckbert QEM mesh decimation (`--decimate`), `--scale` (e.g., `1000` for mm), `Col` vertex colors, and custom `float` point attributes (`Pressure`, `Plastic_Strain`, `Damage`, `von_Mises_Stress`, `Velocity_mag`).

## Build Instructions

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc)
ctest --test-dir build --output-on-failure
```

## Example Usage

### 1. Inspect a VTU File
```bash
./build/blastpost info /path/to/vtk_output_mpm_0000000250.vtu
```

### 2. Reconstruct Half-Model Per-Material Surfaces for Blender (in mm)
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

### 3. Batch Process a Time-Series Sequence
```bash
./build/blastpost surface "/path/to/vtk_output_mpm_*.vtu" \
  --out-dir ./anim_ply \
  --voxel-size 0.00014 \
  --quality medium \
  --min-density 3 \
  --clip 0,0,0:0,0,1 \
  --scale 1000
```

### 4. Export Filtered Point Cloud for Blender Geometry Nodes
```bash
./build/blastpost points /path/to/vtk_output_mpm_0000000250.vtu \
  --out-dir ./pts_25us --min-density 3 --stride 2 \
  --fields Plastic_Strain,Velocity --color-by Plastic_Strain --scale 1000
```

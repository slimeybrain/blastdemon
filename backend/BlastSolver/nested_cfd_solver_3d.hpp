#ifndef NESTED_CFD_SOLVER_3D_HPP
#define NESTED_CFD_SOLVER_3D_HPP

#include <memory>
#include <vector>
#include <string>
#include "cfd_solver_3d.hpp"
#include "nested_submesh_types.hpp"
#include "flux_register_3d.hpp"

namespace Blast {

struct HierarchyRuntimeStats3D {
    int num_patches{1};
    int max_level{0};
    uint64_t total_allocated_cells{0};
    uint64_t total_uncovered_leaf_cells{0};
    uint64_t equivalent_uniform_cells{0};
    double memory_compression_ratio{1.0};
    std::vector<double> per_level_compute_ms;
};

// Abstract query extension on nested 3D CFD solvers so verification tests,
// telemetry, I/O, and obstacle pipelines can inspect patch-level hierarchy state cleanly.
class NestedCFDSolver3DBase : public CFDSolver3D {
public:
    ~NestedCFDSolver3DBase() override = default;

    virtual const NestedHierarchyPlan3D& getHierarchyPlan() const = 0;
    virtual int getPatchCount() const = 0;
    virtual const CFDSolver3D& getPatchSolver(int patch_index) const = 0;
    virtual CFDSolver3D& getPatchSolverMutable(int patch_index) = 0;
    virtual int resolveDeepestPatchAtPoint(double x, double y, double z) const = 0;
    virtual CellState3D<true> sampleCompositePointState(double x, double y, double z) const = 0;
    virtual HierarchyRuntimeStats3D getHierarchyStats() const = 0;
    virtual bool hasLoadedGeometryForAllPatches() const = 0;
    virtual void setRequireGeometryGuard(bool require_geom) = 0;
    virtual std::vector<ObstacleFace> extractCompositeObstacleFaces(std::vector<int>* out_face_levels = nullptr) const = 0;
};

// Factory creating a CPU OpenMP NestedCFDSolver3D<RealType, IsMultiMaterial>
// Throws std::runtime_error if hierarchy validation or system memory budget fails.
std::unique_ptr<NestedCFDSolver3DBase> createNestedCFDSolver3DCPU(
    int root_nx, int root_ny, int root_nz,
    double root_dx,
    double root_xmin, double root_ymin, double root_zmin,
    const std::vector<SubMeshSpec3D>& submesh_specs,
    bool use_double_precision,
    bool multi_material,
    SpaceTimeScheme3D scheme = SpaceTimeScheme3D::ADER_2
);

// Factory creating a CUDA GPU NestedCFDSolver3DCuda<RealType, IsMultiMaterial>
// Throws std::runtime_error if hierarchy validation, CUDA availability, or VRAM/RAM budget fails.
std::unique_ptr<NestedCFDSolver3DBase> createNestedCFDSolver3DCUDA(
    int root_nx, int root_ny, int root_nz,
    double root_dx,
    double root_xmin, double root_ymin, double root_zmin,
    const std::vector<SubMeshSpec3D>& submesh_specs,
    bool use_double_precision,
    bool multi_material,
    SpaceTimeScheme3D scheme = SpaceTimeScheme3D::ADER_2
);

} // namespace Blast

#endif // NESTED_CFD_SOLVER_3D_HPP

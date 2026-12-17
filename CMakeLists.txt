cmake_minimum_required(VERSION 3.20)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Choose the type of build." FORCE)
endif()

# Detect concrete local GPU compute capability (e.g., 120 -> 120-real) before project()
# so nvcc receives explicit -gencode flags that ccache can direct-hit (unlike -arch=native).
if(NOT DEFINED BLAST_CUDA_ARCH_OVERRIDE)
    execute_process(
        COMMAND nvidia-smi --query-gpu=compute_cap --format=csv,noheader
        OUTPUT_VARIABLE _NVIDIA_SMI_CAP
        ERROR_QUIET
        OUTPUT_STRIP_TRAILING_WHITESPACE
    )
    if(_NVIDIA_SMI_CAP)
        string(REGEX MATCH "^[0-9]+\\.[0-9]+" _FIRST_GPU_CAP "${_NVIDIA_SMI_CAP}")
        string(REPLACE "." "" _DETECTED_CUDA_ARCH "${_FIRST_GPU_CAP}")
    endif()
endif()

if(BLAST_CUDA_ARCH_OVERRIDE)
    set(CMAKE_CUDA_ARCHITECTURES "${BLAST_CUDA_ARCH_OVERRIDE}")
elseif(_DETECTED_CUDA_ARCH)
    set(CMAKE_CUDA_ARCHITECTURES "${_DETECTED_CUDA_ARCH}-real")
else()
    set(CMAKE_CUDA_ARCHITECTURES native)
endif()

project(BlastDaemon CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
# Ensure concrete architecture overrides any stale default cached before GPU upgrade
if(BLAST_CUDA_ARCH_OVERRIDE)
    set(CMAKE_CUDA_ARCHITECTURES "${BLAST_CUDA_ARCH_OVERRIDE}")
elseif(_DETECTED_CUDA_ARCH)
    set(CMAKE_CUDA_ARCHITECTURES "${_DETECTED_CUDA_ARCH}-real")
endif()
message(STATUS "Targeting CUDA architectures: ${CMAKE_CUDA_ARCHITECTURES}")
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} --use_fast_math")

# Compiler caching for near-zero rebuild times (with PCH & CUDA direct-mode support)
find_program(CCACHE_PROGRAM ccache)
if(CCACHE_PROGRAM)
    set(_CCACHE_OPTS "sloppiness=pch_defines,time_macros,include_file_mtime,include_file_ctime")
    set(CMAKE_CXX_COMPILER_LAUNCHER "${CCACHE_PROGRAM};${_CCACHE_OPTS}")
    set(CMAKE_CUDA_COMPILER_LAUNCHER "${CCACHE_PROGRAM};${_CCACHE_OPTS}")
    message(STATUS "ccache found and enabled for CXX (PCH-aware) and CUDA: ${CCACHE_PROGRAM}")
endif()


# Workstation-safe build controls (prevents RAM/swap exhaustion during heavy CUDA template builds)
option(BLAST_SAFE_BUILD "Cap nvcc internal threads and Ninja CUDA/link job pools for workstation responsiveness" OFF)
set(BLAST_CUDA_POOL_SIZE "2" CACHE STRING "Max concurrent heavy nvcc compilations in Ninja")
set(BLAST_LINK_POOL_SIZE "2" CACHE STRING "Max concurrent heavy executable link jobs in Ninja")
set(BLAST_NVCC_THREADS "4" CACHE STRING "Internal nvcc --threads / --split-compile count")

if(BLAST_SAFE_BUILD OR (DEFINED ENV{BLAST_SAFE_BUILD} AND "$ENV{BLAST_SAFE_BUILD}" STREQUAL "ON"))
    set(_EFF_CUDA_POOL 1)
    set(_EFF_LINK_POOL 1)
    set(_EFF_NVCC_THREADS 2)
    message(STATUS "BLAST_SAFE_BUILD enabled: cuda_compile=${_EFF_CUDA_POOL}, cxx_link=${_EFF_LINK_POOL}, nvcc_threads=${_EFF_NVCC_THREADS}")
else()
    set(_EFF_CUDA_POOL "${BLAST_CUDA_POOL_SIZE}")
    set(_EFF_LINK_POOL "${BLAST_LINK_POOL_SIZE}")
    set(_EFF_NVCC_THREADS "${BLAST_NVCC_THREADS}")
endif()

# Apply strict compiler warnings and high optimizations
if(MSVC)
    add_compile_options(/W4 /O2)
else()
    add_compile_options(
        $<$<COMPILE_LANGUAGE:CXX>:-Wall>
        $<$<COMPILE_LANGUAGE:CXX>:-Wextra>
        $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CONFIG:>>:-O3>
        $<$<COMPILE_LANGUAGE:CXX>:-march=native>
        $<$<BOOL:${CCACHE_PROGRAM}>:$<$<COMPILE_LANGUAGE:CXX>:-fpch-preprocess>>
        $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CONFIG:>>:-O3>
        $<$<COMPILE_LANGUAGE:CUDA>:-march=native>
        $<$<COMPILE_LANGUAGE:CUDA>:--threads=${_EFF_NVCC_THREADS}>
        $<$<COMPILE_LANGUAGE:CUDA>:--split-compile=${_EFF_NVCC_THREADS}>
        $<$<COMPILE_LANGUAGE:CUDA>:--diag-suppress=177,550,2190,20012>
    )
endif()

# Cap concurrent heavy nvcc compilations and static CUDA link jobs when using Ninja to prevent OOM
set_property(GLOBAL PROPERTY JOB_POOLS
    cuda_compile=${_EFF_CUDA_POOL}
    cxx_link=${_EFF_LINK_POOL}
)
set(CMAKE_JOB_POOL_LINK cxx_link)

# OpenMP for CPU solver parallelism
find_package(OpenMP)

# Find ZLIB (needed for VTKWriter)
find_package(ZLIB REQUIRED)

# Find HDF5
set(HDF5_USE_STATIC_LIBRARIES ON)
find_package(HDF5 COMPONENTS C)

# Daemon (Broker)
add_executable(Broker
    backend/BlastDaemon/Broker.cpp
    backend/BlastSolver/PrimitiveGeometryParser.cpp
)
target_include_directories(Broker PRIVATE
    backend/BlastSolver/include
)
# Broker is explicitly restricted to C++17
set_target_properties(Broker PROPERTIES CXX_STANDARD 17)

# Core Solver Library — 1D, 2D, and 3D CPU + CUDA solver components compiled once
add_library(BlastSolverCore STATIC
    backend/BlastSolver/PrimitiveGeometryParser.cpp
    backend/BlastSolver/services/SolverState.cpp
    backend/BlastSolver/services/GaugeService.cpp
    backend/BlastSolver/services/VTKService.cpp
    backend/BlastSolver/services/TelemetryService.cpp
    backend/BlastSolver/system_memory_guard.cpp
    backend/BlastSolver/cfd_solver.cpp
    backend/BlastSolver/cfd_solver_init.cpp
    backend/BlastSolver/cfd_solver_step.cpp
    backend/BlastSolver/cfd_solver_fluxes.cpp
    backend/BlastSolver/HDF5Writer.cpp
    backend/BlastSolver/XDMFWriter.cpp
    # 2D CPU solver
    backend/BlastSolver/cfd_solver_2d_init.cpp
    backend/BlastSolver/cfd_solver_2d_step.cpp
    backend/BlastSolver/cfd_solver_2d_fluxes.cpp
    backend/BlastSolver/cfd_solver_2d_amr.cpp
    # 2D MPM solver
    backend/BlastSolver/mpm_solver_2d.cpp
    # 3D MPM, Gamma-SPH ALE & FSI solvers
    backend/BlastSolver/mpm_solver_3d.cpp
    backend/BlastSolver/mpm_solver_3d_cuda.cu
    backend/BlastSolver/sph_solver_3d.cpp
    backend/BlastSolver/sph_solver_3d_cuda.cu
    backend/BlastSolver/fsi_coupler_3d.cpp
    backend/BlastSolver/coupling/DynamicHybridCoupler3D.cpp
    # 3D Hexahedral FEM solver
    backend/BlastSolver/fem_solver_3d.cpp
    backend/BlastSolver/ls_dyna_reader_3d.cpp
    backend/BlastSolver/fem_contact_3d.cpp
    backend/BlastSolver/fem_fsi_coupler_3d.cpp
    backend/BlastSolver/fem_fsi_coupler_3d_cuda.cu
    backend/BlastSolver/fem_solver_3d_cuda.cu
    # 2D CUDA solver
    backend/BlastSolver/cfd_solver_2d_cuda.cu
    backend/BlastSolver/cfd_solver_2d_amr_cuda.cu
    # 3D Solver
    backend/BlastSolver/ImmersedBoundary.cpp
    backend/BlastSolver/cfd_solver_3d.cpp
    backend/BlastSolver/nested_cfd_solver_3d.cpp
    backend/BlastSolver/nested_cfd_patch_kernels_3d.cu
    backend/BlastSolver/nested_cfd_patch_step_3d.cu
    backend/BlastSolver/nested_cfd_kernels_3d.cu
    backend/BlastSolver/nested_cfd_solver_3d_cuda.cu
    backend/BlastSolver/cfd_solver_3d_cuda_f32_single.cu
    backend/BlastSolver/cfd_solver_3d_cuda_f32_multi.cu
    backend/BlastSolver/cfd_solver_3d_cuda_f64_single.cu
    backend/BlastSolver/cfd_solver_3d_cuda_f64_multi.cu
    backend/BlastSolver/remapper_3d.cpp
    # IPC and Command Dispatch
    backend/BlastSolver/ipc/SharedMemoryIPC.cpp
    backend/BlastSolver/dispatch/CommandDispatcher.cpp
    backend/BlastSolver/dispatch/DispatchCFD.cpp
    backend/BlastSolver/dispatch/DispatchMPM.cpp
    backend/BlastSolver/dispatch/DispatchFEM.cpp
    backend/BlastSolver/dispatch/DispatchFSI.cpp
    backend/BlastSolver/dispatch/DispatchRemap.cpp
    # Lagrangian Phase Tracking Particles (LPTP)
    backend/BlastSolver/PhaseTrackingParticles3D.cpp
    backend/BlastSolver/PhaseTrackingParticles3D_cuda.cu
    # VTK output writer
    backend/BlastSolver/VTKWriter.cpp
)

set_source_files_properties(
    backend/BlastSolver/mpm_solver_3d_cuda.cu
    backend/BlastSolver/sph_solver_3d_cuda.cu
    backend/BlastSolver/fem_fsi_coupler_3d_cuda.cu
    backend/BlastSolver/fem_solver_3d_cuda.cu
    backend/BlastSolver/cfd_solver_2d_cuda.cu
    backend/BlastSolver/cfd_solver_2d_amr_cuda.cu
    backend/BlastSolver/cfd_solver_3d_cuda_f32_single.cu
    backend/BlastSolver/cfd_solver_3d_cuda_f32_multi.cu
    backend/BlastSolver/cfd_solver_3d_cuda_f64_single.cu
    backend/BlastSolver/cfd_solver_3d_cuda_f64_multi.cu
    backend/BlastSolver/PhaseTrackingParticles3D_cuda.cu
    PROPERTIES JOB_POOL_COMPILE cuda_compile
)

target_include_directories(BlastSolverCore PUBLIC
    backend/BlastSolver
    backend/BlastSolver/include
    backend/BlastSolver/services
    backend/BlastSolver/coupling
    backend/BlastSolver/ipc
    backend/BlastSolver/dispatch
    backend/BlastSolver/elements
    backend/BlastSolver/materials
    backend/BlastSolver/verification
    ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES}
)

target_compile_options(BlastSolverCore PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
)

# Precompiled headers for near-instant CXX incremental build times
target_precompile_headers(BlastSolverCore PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:<vector>>
    $<$<COMPILE_LANGUAGE:CXX>:<string>>
    $<$<COMPILE_LANGUAGE:CXX>:<memory>>
    $<$<COMPILE_LANGUAGE:CXX>:<cmath>>
    $<$<COMPILE_LANGUAGE:CXX>:<iostream>>
    $<$<COMPILE_LANGUAGE:CXX>:<algorithm>>
    $<$<COMPILE_LANGUAGE:CXX>:<thread>>
    $<$<COMPILE_LANGUAGE:CXX>:<atomic>>
    $<$<COMPILE_LANGUAGE:CXX>:<chrono>>
    $<$<COMPILE_LANGUAGE:CXX>:<mutex>>
    $<$<COMPILE_LANGUAGE:CXX>:${CMAKE_CURRENT_SOURCE_DIR}/backend/BlastSolver/include/nlohmann/json.hpp>
)

# OpenMP linkage for BlastSolverCore
if(OpenMP_CXX_FOUND)
    target_link_libraries(BlastSolverCore PUBLIC OpenMP::OpenMP_CXX)
    target_compile_options(BlastSolverCore PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler -fopenmp>
    )
    message(STATUS "OpenMP found and enabled for BlastSolverCore.")
endif()

target_link_libraries(BlastSolverCore PUBLIC ${CMAKE_DL_LIBS} ZLIB::ZLIB cudart)

if(HDF5_FOUND)
    target_include_directories(BlastSolverCore PUBLIC ${HDF5_INCLUDE_DIRS})
    target_link_libraries(BlastSolverCore PUBLIC ${HDF5_LIBRARIES})
    message(STATUS "Building BlastSolverCore with HDF5 support.")
else()
    target_compile_definitions(BlastSolverCore PUBLIC NO_HDF5)
    message(WARNING "HDF5 not found. Building BlastSolverCore without HDF5 support (NO_HDF5 defined).")
endif()

# Main Solver (Worker Executable)
add_executable(BlastSolver backend/BlastSolver/main.cpp)
target_link_libraries(BlastSolver PRIVATE BlastSolverCore)
target_precompile_headers(BlastSolver REUSE_FROM BlastSolverCore)

# BlastCLI - Standalone C++20 Multi-Physics CLI Runner
add_executable(blastcli backend/BlastCLI/main.cpp)
target_include_directories(blastcli PRIVATE backend/BlastSolver/include)
target_link_libraries(blastcli PRIVATE BlastSolverCore)
target_precompile_headers(blastcli REUSE_FROM BlastSolverCore)

# BlastStudio - Standalone Desktop Shell
add_executable(BlastStudio backend/BlastStudio/main.cpp)
target_include_directories(BlastStudio PRIVATE backend/BlastSolver/include)
target_link_libraries(BlastStudio PRIVATE ${CMAKE_DL_LIBS})

# blast_verify - Headless Living Verification Compendium Runner
add_executable(blast_verify
    backend/BlastSolver/verification/vv_runner_main.cpp
    backend/BlastSolver/verification/vv_framework.cpp
    backend/BlastSolver/verification/vv_mesh_visualizer.cpp
    backend/BlastSolver/verification/vv_l1_unit_elements.cpp
    backend/BlastSolver/verification/vv_l2_canonical_benchmarks.cpp
    backend/BlastSolver/verification/vv_l3_component_tests.cpp
    backend/BlastSolver/verification/vv_l4_full_scale_systems.cpp
    backend/BlastSolver/verification/vv_mpm_compact_contact.cpp
    backend/BlastSolver/verification/vv_mpm_sparse_grid.cpp
    backend/BlastSolver/verification/vv_lee_tarver.cpp
    backend/BlastSolver/verification/vv_mat_audit.cpp
    backend/BlastSolver/verification/vv_fem_coupling_fixes.cpp
    backend/BlastSolver/verification/vv_nested_submesh.cpp
    backend/BlastSolver/verification/vv_mpm_gimp.cpp
    backend/BlastSolver/verification/vv_sph_3d.cpp
)
target_include_directories(blast_verify PRIVATE
    backend/BlastSolver
    backend/BlastSolver/include
    backend/BlastSolver/elements
    backend/BlastSolver/materials
    backend/BlastSolver/verification
)
target_link_libraries(blast_verify PRIVATE BlastSolverCore)
target_precompile_headers(blast_verify REUSE_FROM BlastSolverCore)

# Optional standalone test binaries (default: OFF, build with -DBUILD_TESTS=ON)
option(BUILD_TESTS "Build standalone test executables" OFF)

if(BUILD_TESTS)
    message(STATUS "Building standalone test executables.")

    # Custom target to explicitly build all standalone tests on demand
    add_custom_target(all_tests)

    # Helper macro to add test executable if source file exists (EXCLUDE_FROM_ALL so default build is instantaneous)
    macro(add_test_executable_if_exists target_name source_file)
        if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${source_file}")
            add_executable(${target_name} EXCLUDE_FROM_ALL ${source_file})
            target_compile_options(${target_name} PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>)
            target_link_libraries(${target_name} PRIVATE BlastSolverCore)
            add_dependencies(all_tests ${target_name})
        endif()
    endmacro()

    add_test_executable_if_exists(test_cuda_solver backend/BlastSolver/test_cuda_solver.cu)
    add_test_executable_if_exists(test_benchmark_3d backend/BlastSolver/test_benchmark_3d.cu)
    add_test_executable_if_exists(test_amr_2d_debug backend/BlastSolver/test_amr_2d_debug.cpp)
    add_test_executable_if_exists(test_amr_2d_compare backend/BlastSolver/test_amr_2d_compare.cpp)
    add_test_executable_if_exists(test_remap_tnt backend/BlastSolver/test_remap_tnt.cpp)
    add_test_executable_if_exists(test_3d_cpu_gpu_equivalence backend/BlastSolver/test_3d_cpu_gpu_equivalence.cu)
    add_test_executable_if_exists(test_mpm_plasticity backend/BlastSolver/test_mpm_plasticity.cpp)
    add_test_executable_if_exists(test_cylinder_impact backend/BlastSolver/test_cylinder_impact.cpp)
    add_test_executable_if_exists(test_mpm_particle_termination backend/BlastSolver/test_mpm_particle_termination.cpp)
    add_test_executable_if_exists(test_mpm_rotated_primitives backend/BlastSolver/test_mpm_rotated_primitives.cpp)
    add_test_executable_if_exists(test_mpm_isotropic_seeding backend/BlastSolver/test_mpm_isotropic_seeding.cpp)
    add_test_executable_if_exists(test_mpm_isotropic_petalling backend/BlastSolver/test_mpm_isotropic_petalling.cpp)
    add_test_executable_if_exists(test_mpm_dfgs_crack_splitting backend/BlastSolver/test_mpm_dfgs_crack_splitting.cpp)
    add_test_executable_if_exists(test_mpm_vtk_diag_fields backend/BlastSolver/test_mpm_vtk_diag_fields.cpp)
    add_test_executable_if_exists(test_failed_debris_cohesion backend/BlastSolver/test_failed_debris_cohesion.cpp)
    add_test_executable_if_exists(test_borvik_1999_shear_plug backend/BlastSolver/test_borvik_1999_shear_plug.cpp)
    add_test_executable_if_exists(test_mpm_762_ball_vs_armor backend/BlastSolver/test_mpm_762_ball_vs_armor.cpp)
    add_test_executable_if_exists(test_weibull_heterogeneity backend/BlastSolver/test_weibull_heterogeneity.cpp)
    add_test_executable_if_exists(test_mpm_tlmpm backend/BlastSolver/test_mpm_tlmpm.cpp)
    add_test_executable_if_exists(test_mpm_continuum_contact backend/BlastSolver/test_mpm_continuum_contact.cpp)
    add_test_executable_if_exists(test_mpm_dem_contact backend/BlastSolver/test_mpm_dem_contact.cpp)
    add_test_executable_if_exists(test_mpm_3d_memory_audit backend/BlastSolver/test_mpm_3d_memory_audit.cpp)
    add_test_executable_if_exists(test_mpm_bardenhagen_contact backend/BlastSolver/test_mpm_bardenhagen_contact.cpp)
    add_test_executable_if_exists(test_mpm_compact_bardenhagen_parity backend/BlastSolver/test_mpm_compact_bardenhagen_parity.cpp)
    add_test_executable_if_exists(test_ui_param_roundtrip backend/BlastSolver/test_ui_param_roundtrip.cpp)
    if(TARGET test_mpm_compact_bardenhagen_parity)
        target_sources(test_mpm_compact_bardenhagen_parity PRIVATE
            backend/BlastSolver/verification/vv_mpm_compact_contact.cpp
            backend/BlastSolver/verification/vv_framework.cpp)
    endif()
    add_test_executable_if_exists(test_fsi_3d backend/BlastSolver/test_fsi_3d.cu)
    add_test_executable_if_exists(test_fsi_gap_conservation backend/BlastSolver/test_fsi_gap_conservation.cu)
    add_test_executable_if_exists(test_fsi_phase1_baseline backend/BlastSolver/test_fsi_phase1_baseline.cu)
    add_test_executable_if_exists(test_fem_3d_element_math backend/BlastSolver/test_fem_3d_element_math.cpp)
    add_test_executable_if_exists(test_fem_3d_hourglass backend/BlastSolver/test_fem_3d_hourglass.cpp)
    add_test_executable_if_exists(test_fem_3d_taylor_impact backend/BlastSolver/test_fem_3d_taylor_impact.cpp)
    add_test_executable_if_exists(test_fem_3d_contact backend/BlastSolver/test_fem_3d_contact.cpp)
    add_test_executable_if_exists(test_fem_3d_sliding_contact backend/BlastSolver/test_fem_3d_sliding_contact.cpp)
    add_test_executable_if_exists(test_fem_3d_ls_dyna_reader backend/BlastSolver/test_fem_3d_ls_dyna_reader.cpp)
    add_test_executable_if_exists(test_fem_3d_ls_dyna_transform backend/BlastSolver/test_fem_3d_ls_dyna_transform.cpp)
    add_test_executable_if_exists(test_fem_3d_precision_parity backend/BlastSolver/test_fem_3d_precision_parity.cu)
    add_test_executable_if_exists(test_fem_3d_cpu_gpu_equivalence backend/BlastSolver/test_fem_3d_cpu_gpu_equivalence.cu)
    add_test_executable_if_exists(test_fem_3d_gpu_contact_methods backend/BlastSolver/test_fem_3d_gpu_contact_methods.cu)
    add_test_executable_if_exists(test_fem_3d_pinball_ballistics backend/BlastSolver/test_fem_3d_pinball_ballistics.cu)
    add_test_executable_if_exists(test_fem_fsi_3d_uncovering backend/BlastSolver/test_fem_fsi_3d_uncovering.cpp)
    add_test_executable_if_exists(test_contact_impact backend/BlastSolver/test_contact_impact.cpp)
    add_test_executable_if_exists(test_fem_3d_large_rotation backend/BlastSolver/test_fem_3d_large_rotation.cpp)
    add_test_executable_if_exists(test_fem_3d_erosion_stability backend/BlastSolver/test_fem_3d_erosion_stability.cpp)
    add_test_executable_if_exists(test_fem_3d_timestep_erosion backend/BlastSolver/test_fem_3d_timestep_erosion.cpp)
    add_test_executable_if_exists(test_fem_3d_ballistic_impact backend/BlastSolver/test_fem_3d_ballistic_impact.cpp)
    add_test_executable_if_exists(test_fem_3d_ballistic_compare backend/BlastSolver/test_fem_3d_ballistic_compare.cu)
    add_test_executable_if_exists(test_concrete_single_element backend/BlastSolver/test_concrete_single_element.cpp)
    add_test_executable_if_exists(test_concrete_parity backend/BlastSolver/test_concrete_parity.cu)
    add_test_executable_if_exists(test_fem_3d_rebar_elements backend/BlastSolver/test_fem_3d_rebar_elements.cpp)
    add_test_executable_if_exists(test_rc_box_internal_blast backend/BlastSolver/test_rc_box_internal_blast.cpp)
    add_test_executable_if_exists(test_fem_3d_mpm_hex_contact backend/BlastSolver/test_fem_3d_mpm_hex_contact.cpp)
    add_test_executable_if_exists(test_fem_3d_mpm_debris_blast_accel backend/BlastSolver/test_fem_3d_mpm_debris_blast_accel.cu)
    add_test_executable_if_exists(test_crest_davis_mpm backend/BlastSolver/test_crest_davis_mpm.cpp)
    add_test_executable_if_exists(test_user_taylor_anvil backend/BlastSolver/test_user_taylor_anvil.cpp)
    add_test_executable_if_exists(test_user_sc3 backend/BlastSolver/test_user_sc3.cpp)
    add_test_executable_if_exists(test_user_sc1 backend/BlastSolver/test_user_sc1.cpp)
    add_test_executable_if_exists(test_radial_mls_motion backend/BlastSolver/test_radial_mls_motion.cpp)
    add_test_executable_if_exists(test_memory_guard backend/BlastSolver/test_memory_guard.cpp)
    add_test_executable_if_exists(test_thin_shell_stability backend/BlastSolver/test_thin_shell_stability.cu)
    add_test_executable_if_exists(test_afterburn_cfd backend/BlastSolver/test_afterburn_cfd.cpp)
    add_test_executable_if_exists(test_multiblock_vtm backend/BlastSolver/test_multiblock_vtm.cpp)
    add_test_executable_if_exists(test_harbour_diag backend/BlastSolver/test_harbour_diag.cu)
    add_test_executable_if_exists(test_quiescent_harbour backend/BlastSolver/test_quiescent_harbour.cu)
    add_test_executable_if_exists(test_sleeve_diag backend/BlastSolver/test_sleeve_diag.cu)
    add_test_executable_if_exists(test_zonal_interface_gpu backend/BlastSolver/test_zonal_interface_gpu.cu)
    add_test_executable_if_exists(test_phase_tracking_adaptive backend/BlastSolver/test_phase_tracking_adaptive.cu)
    add_test_executable_if_exists(test_detonator_delay_diag backend/BlastSolver/test_detonator_delay_diag.cpp)
endif()

# BlastPost - Standalone CUDA/OpenMP VTU Post-Processing & MPM Surface Reconstruction CLI
add_subdirectory(backend/BlastPost)

# Living Theory Manual sync & audit targets
find_package(Python3 COMPONENTS Interpreter QUIET)
if(Python3_Interpreter_FOUND)
    add_custom_target(update_theory_manual
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/scripts/update_theory_manual.py --update
        WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
        COMMENT "Regenerating SVG figures and syncing THEORY_MANUAL.md"
    )
    add_custom_target(theory_check
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/scripts/update_theory_manual.py --check
        WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
        COMMENT "Auditing THEORY_MANUAL.md citations, figures, Directive 7, and node coverage"
    )
endif()



cmake_minimum_required(VERSION 3.20)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  set(BLASTPOST_STANDALONE ON)
else()
  set(BLASTPOST_STANDALONE OFF)
endif()

if(BLASTPOST_STANDALONE)
  project(BlastPost VERSION 0.1.0 LANGUAGES CXX)

  set(CMAKE_CXX_STANDARD 20)
  set(CMAKE_CXX_STANDARD_REQUIRED ON)
  set(CMAKE_CXX_EXTENSIONS OFF)

  if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
  endif()

  find_package(ZLIB REQUIRED)
  find_package(OpenMP REQUIRED)

  option(BLASTPOST_ENABLE_CUDA "Enable CUDA backend when CUDA toolkit is available" ON)
  set(BLASTPOST_HAS_CUDA OFF)
  if(BLASTPOST_ENABLE_CUDA)
    include(CheckLanguage)
    check_language(CUDA)
    if(CMAKE_CUDA_COMPILER)
      if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        set(CMAKE_CUDA_ARCHITECTURES native)
      endif()
      enable_language(CUDA)
      find_package(CUDAToolkit REQUIRED)
      set(CMAKE_CUDA_STANDARD 17)
      set(CMAKE_CUDA_STANDARD_REQUIRED ON)
      set(BLASTPOST_HAS_CUDA ON)
      message(STATUS "BlastPost: CUDA backend ENABLED (${CMAKE_CUDA_COMPILER}, arch=${CMAKE_CUDA_ARCHITECTURES})")
    else()
      message(STATUS "BlastPost: CUDA compiler not found, building CPU-only (OpenMP)")
    endif()
  endif()
else()
  # Integrated into BlastDaemon root CMakeLists.txt (CXX + CUDA already enabled)
  if(CMAKE_CUDA_COMPILER)
    set(BLASTPOST_HAS_CUDA ON)
  else()
    set(BLASTPOST_HAS_CUDA OFF)
  endif()
endif()

set(BLASTPOST_SOURCES
  src/core/backend.cpp
  src/io/vtu_reader.cpp
  src/io/mesh_writer.cpp
  src/io/fragment_writer.cpp
  src/mesh/marching_cubes_cpu.cpp
  src/mesh/mesh_ops.cpp
  src/compute/cpu/surface_cpu.cpp
  src/pipeline/surface_pipeline.cpp
  src/pipeline/fem_mesh_pipeline.cpp
  src/pipeline/fragment_pipeline.cpp
)

if(BLASTPOST_HAS_CUDA)
  list(APPEND BLASTPOST_SOURCES src/compute/cuda/surface_cuda.cu)
  if(NOT BLASTPOST_STANDALONE)
    set_source_files_properties(
      src/compute/cuda/surface_cuda.cu
      PROPERTIES JOB_POOL_COMPILE cuda_compile
    )
  endif()
endif()

add_library(BlastPostCore STATIC ${BLASTPOST_SOURCES})
target_include_directories(BlastPostCore PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/include
  ${CMAKE_CURRENT_SOURCE_DIR}/src
)
target_link_libraries(BlastPostCore PUBLIC ZLIB::ZLIB)

if(OpenMP_CXX_FOUND)
  target_link_libraries(BlastPostCore PUBLIC OpenMP::OpenMP_CXX)
endif()

target_compile_options(BlastPostCore PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wall -Wextra -Wno-unused-parameter>
)

if(BLASTPOST_HAS_CUDA)
  target_compile_definitions(BlastPostCore PUBLIC BLASTPOST_USE_CUDA=1)
  if(TARGET CUDA::cudart)
    target_link_libraries(BlastPostCore PUBLIC CUDA::cudart)
  else()
    target_link_libraries(BlastPostCore PUBLIC cudart)
    target_include_directories(BlastPostCore PUBLIC ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
  endif()
  target_compile_options(BlastPostCore PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 --expt-relaxed-constexpr --extended-lambda>
  )
  if(OpenMP_CXX_FOUND)
    target_compile_options(BlastPostCore PRIVATE
      $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-fopenmp>
    )
  endif()
endif()

add_executable(blastpost src/main.cpp)
target_link_libraries(blastpost PRIVATE BlastPostCore)
if(NOT BLASTPOST_STANDALONE)
  set_target_properties(blastpost PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
endif()

# Build unit tests when standalone (default ON) or when BlastDaemon BUILD_TESTS=ON
if(BLASTPOST_STANDALONE)
  option(BLASTPOST_BUILD_TESTS "Build BlastPost unit tests" ON)
  set(_BP_BUILD_TESTS ${BLASTPOST_BUILD_TESTS})
else()
  set(_BP_BUILD_TESTS ${BUILD_TESTS})
endif()

if(_BP_BUILD_TESTS)
  if(BLASTPOST_STANDALONE)
    enable_testing()
  endif()

  set(_BP_TEST_EXCL "")
  if(NOT BLASTPOST_STANDALONE)
    set(_BP_TEST_EXCL EXCLUDE_FROM_ALL)
  endif()

  add_executable(test_blastpost_vtu_reader ${_BP_TEST_EXCL} tests/test_vtu_reader.cpp)
  target_link_libraries(test_blastpost_vtu_reader PRIVATE BlastPostCore)
  add_test(NAME test_blastpost_vtu_reader COMMAND test_blastpost_vtu_reader)

  add_executable(test_blastpost_mesh_ops ${_BP_TEST_EXCL} tests/test_mesh_ops.cpp)
  target_link_libraries(test_blastpost_mesh_ops PRIVATE BlastPostCore)
  add_test(NAME test_blastpost_mesh_ops COMMAND test_blastpost_mesh_ops)

  add_executable(test_blastpost_surface_parity ${_BP_TEST_EXCL} tests/test_surface_parity.cpp)
  target_link_libraries(test_blastpost_surface_parity PRIVATE BlastPostCore)
  add_test(NAME test_blastpost_surface_parity COMMAND test_blastpost_surface_parity)

  add_executable(test_blastpost_fragment_pipeline ${_BP_TEST_EXCL} tests/test_fragment_pipeline.cpp)
  target_link_libraries(test_blastpost_fragment_pipeline PRIVATE BlastPostCore)
  add_test(NAME test_blastpost_fragment_pipeline COMMAND test_blastpost_fragment_pipeline)

  if(TARGET all_tests)
    add_dependencies(all_tests
      test_blastpost_vtu_reader
      test_blastpost_mesh_ops
      test_blastpost_surface_parity
      test_blastpost_fragment_pipeline
    )
  endif()
endif()

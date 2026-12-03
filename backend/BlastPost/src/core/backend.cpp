#include "blastpost/core/backend.hpp"

#include <omp.h>
#ifdef BLASTPOST_USE_CUDA
#include <cuda_runtime.h>
#endif

namespace blastpost {

DeviceInfo query_device_info(int requested_threads) {
  DeviceInfo info;
  if (requested_threads > 0) {
    omp_set_num_threads(requested_threads);
  }
  info.cpu_threads = omp_get_max_threads();

#ifdef BLASTPOST_USE_CUDA
  info.cuda_compiled = true;
  int device_count = 0;
  cudaError_t err = cudaGetDeviceCount(&device_count);
  if (err == cudaSuccess && device_count > 0) {
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, 0) == cudaSuccess) {
      info.cuda_available = true;
      info.gpu_name = prop.name;
      info.total_vram_bytes = prop.totalGlobalMem;
      size_t free_mem = 0, total_mem = 0;
      if (cudaMemGetInfo(&free_mem, &total_mem) == cudaSuccess) {
        info.free_vram_bytes = free_mem;
      } else {
        info.free_vram_bytes = prop.totalGlobalMem;
      }
    }
  } else {
    // Clear sticky runtime error if no GPU driver is active
    cudaGetLastError();
  }
#endif

  return info;
}

Backend resolve_backend(Backend requested, const DeviceInfo& info) {
  if (requested == Backend::Cpu) {
    return Backend::Cpu;
  }
  if (requested == Backend::Cuda) {
    if (info.cuda_available) return Backend::Cuda;
    return Backend::Cpu;
  }
  return info.cuda_available ? Backend::Cuda : Backend::Cpu;
}

}  // namespace blastpost

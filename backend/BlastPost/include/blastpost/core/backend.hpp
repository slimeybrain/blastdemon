#pragma once

#include <cstddef>
#include <string>
#include "blastpost/core/types.hpp"

namespace blastpost {

struct DeviceInfo {
  bool cuda_compiled = false;
  bool cuda_available = false;
  std::string gpu_name;
  size_t total_vram_bytes = 0;
  size_t free_vram_bytes = 0;
  int cpu_threads = 1;
};

DeviceInfo query_device_info(int requested_threads = 0);
Backend resolve_backend(Backend requested, const DeviceInfo& info);

}  // namespace blastpost

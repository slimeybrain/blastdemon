#pragma once

#include <chrono>
#include <iomanip>
#include <iostream>
#include <string>

namespace blastpost {

class ScopedTimer {
 public:
  ScopedTimer(std::string label, bool enabled)
      : label_(std::move(label)),
        enabled_(enabled),
        start_(std::chrono::steady_clock::now()) {}

  ~ScopedTimer() {
    if (enabled_) {
      double ms = elapsed_ms();
      std::cerr << "  [timer] " << std::left << std::setw(28) << label_
                << std::right << std::setw(9) << std::fixed << std::setprecision(2)
                << ms << " ms\n";
    }
  }

  double elapsed_ms() const {
    auto now = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(now - start_).count();
  }

 private:
  std::string label_;
  bool enabled_;
  std::chrono::steady_clock::time_point start_;
};

}  // namespace blastpost

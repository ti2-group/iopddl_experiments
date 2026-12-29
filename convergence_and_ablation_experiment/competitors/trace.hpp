#pragma once

#include <chrono>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <mutex>
#include <utility>

namespace convergence {

inline unsigned seed(unsigned fallback) {
  const char* value = std::getenv("IOPDDL_CONVERGENCE_SEED");
  return value == nullptr ? fallback : std::strtoul(value, nullptr, 10);
}

template <class Cost, class Expand>
void record(Cost cost, Expand expand) {
  // All hooks for one solver call this overload through a single adapter.
  static std::mutex mutex;
  static Cost best = std::numeric_limits<Cost>::max();
  static const char* path = std::getenv("IOPDDL_CONVERGENCE_TRACE");
  if (path == nullptr) return;
  const auto found = std::chrono::steady_clock::now().time_since_epoch();
  std::lock_guard<std::mutex> lock(mutex);
  if (cost >= best) return;
  const auto solution = expand();
  static std::ofstream out(path);
  out << std::chrono::duration_cast<std::chrono::nanoseconds>(found).count()
      << ' ' << cost << " [";
  const char* separator = "";
  for (const auto strategy : solution) {
    out << separator << +strategy;
    separator = ",";
  }
  out << "]\n" << std::flush;
  best = cost;
}

}  // namespace convergence

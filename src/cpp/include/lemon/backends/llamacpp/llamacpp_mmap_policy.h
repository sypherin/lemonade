#pragma once

#include <string>

namespace lemon {
namespace backends {
namespace llamacpp {

inline bool is_rocm_backend(const std::string& resolved_backend) {
    return resolved_backend == "rocm-stable" || resolved_backend == "rocm-nightly";
}

// --no-mmap speeds up model loads on ROCm iGPU systems, but the Vulkan backend
// loads faster with mmap left on, so the opt-out is scoped to ROCm.
inline bool should_disable_mmap(const std::string& resolved_backend,
                                bool has_igpu) {
    return has_igpu && is_rocm_backend(resolved_backend);
}

}  // namespace llamacpp
}  // namespace backends
}  // namespace lemon

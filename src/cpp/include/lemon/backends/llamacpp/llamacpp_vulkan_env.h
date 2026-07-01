#pragma once

#include <string>

namespace lemon {
namespace backends {
namespace llamacpp {

// On AMD APUs the Vulkan backend allocates from the small dedicated VRAM
// carve-out by default; GGML_VK_PREFER_HOST_MEMORY=1 allocates from the full
// unified memory pool instead, letting larger models load. The child process
// inherits the parent environment, so when the parent already sets the
// variable we leave it alone and the user's value wins.
inline bool should_prefer_vulkan_host_memory(const std::string& resolved_backend,
                                             bool has_igpu,
                                             const char* parent_env_value) {
    return resolved_backend == "vulkan" && has_igpu &&
           parent_env_value == nullptr;
}

}  // namespace llamacpp
}  // namespace backends
}  // namespace lemon

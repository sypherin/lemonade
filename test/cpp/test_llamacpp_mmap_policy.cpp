// Test for lemon::backends::llamacpp::should_disable_mmap().
// Build with: cmake --build --preset default --target test_llamacpp_mmap_policy
// Run with: ctest --test-dir build -R LlamaCppMmapPolicyTest --output-on-failure

#include "lemon/backends/llamacpp/llamacpp_mmap_policy.h"

#include <cstdio>

using lemon::backends::llamacpp::is_rocm_backend;
using lemon::backends::llamacpp::should_disable_mmap;

static int g_failures = 0;

static void check(const char* name, bool ok) {
    std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", name);
    if (!ok) ++g_failures;
}

int main() {
    check("rocm-stable is a rocm backend", is_rocm_backend("rocm-stable"));
    check("rocm-nightly is a rocm backend", is_rocm_backend("rocm-nightly"));
    check("vulkan is not a rocm backend", !is_rocm_backend("vulkan"));

    check("rocm-stable + iGPU disables mmap",
          should_disable_mmap("rocm-stable", true));
    check("rocm-nightly + iGPU disables mmap",
          should_disable_mmap("rocm-nightly", true));

    check("vulkan + iGPU keeps mmap",
          !should_disable_mmap("vulkan", true));
    check("cpu + iGPU keeps mmap",
          !should_disable_mmap("cpu", true));
    check("cuda + iGPU keeps mmap",
          !should_disable_mmap("cuda", true));
    check("metal + iGPU keeps mmap",
          !should_disable_mmap("metal", true));
    check("system + iGPU keeps mmap",
          !should_disable_mmap("system", true));

    check("rocm-stable without iGPU keeps mmap",
          !should_disable_mmap("rocm-stable", false));
    check("vulkan without iGPU keeps mmap",
          !should_disable_mmap("vulkan", false));

    if (g_failures == 0) {
        std::printf("All llamacpp_mmap_policy tests passed\n");
    }
    return g_failures == 0 ? 0 : 1;
}

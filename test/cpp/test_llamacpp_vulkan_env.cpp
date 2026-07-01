// Test for lemon::backends::llamacpp::should_prefer_vulkan_host_memory().
// Build with: cmake --build --preset default --target test_llamacpp_vulkan_env
// Run with: ctest --test-dir build -R LlamaCppVulkanEnvTest --output-on-failure

#include "lemon/backends/llamacpp/llamacpp_vulkan_env.h"

#include <cstdio>

using lemon::backends::llamacpp::should_prefer_vulkan_host_memory;

static int g_failures = 0;

static void check(const char* name, bool ok) {
    std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", name);
    if (!ok) ++g_failures;
}

int main() {
    check("vulkan + iGPU sets GGML_VK_PREFER_HOST_MEMORY",
          should_prefer_vulkan_host_memory("vulkan", true, nullptr));

    check("parent override '0' is respected",
          !should_prefer_vulkan_host_memory("vulkan", true, "0"));
    check("parent override '1' is not clobbered",
          !should_prefer_vulkan_host_memory("vulkan", true, "1"));
    check("parent override empty string is respected",
          !should_prefer_vulkan_host_memory("vulkan", true, ""));

    check("vulkan without iGPU does not set it",
          !should_prefer_vulkan_host_memory("vulkan", false, nullptr));

    check("rocm-stable does not set it",
          !should_prefer_vulkan_host_memory("rocm-stable", true, nullptr));
    check("rocm-nightly does not set it",
          !should_prefer_vulkan_host_memory("rocm-nightly", true, nullptr));
    check("cpu does not set it",
          !should_prefer_vulkan_host_memory("cpu", true, nullptr));
    check("cuda does not set it",
          !should_prefer_vulkan_host_memory("cuda", true, nullptr));
    check("system does not set it",
          !should_prefer_vulkan_host_memory("system", true, nullptr));

    if (g_failures == 0) {
        std::printf("All llamacpp_vulkan_env tests passed\n");
    }
    return g_failures == 0 ? 0 : 1;
}

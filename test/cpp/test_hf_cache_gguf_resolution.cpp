// Test for lemon::backends::llamacpp::resolve_gguf_path().
// Build with: cmake --build --preset default --target test_hf_cache_gguf_resolution
// Run with: ctest --test-dir build -R HfCacheGgufResolutionTest --output-on-failure
//
// Optional read-only check against a real cache directory:
//   LEMON_TEST_HF_REAL_DIR=<dir> LEMON_TEST_HF_REAL_VARIANT=<variant> \
//     ./test_hf_cache_gguf_resolution
// prints the resolved path and asserts it is never a directory.

#include "lemon/backends/llamacpp/llamacpp_gguf.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

using lemon::backends::llamacpp::resolve_gguf_path;

static int g_failures = 0;

static void check(const char* name, bool ok) {
    std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", name);
    if (!ok) ++g_failures;
}

static void check_eq(const char* name, const std::string& actual, const std::string& expected) {
    bool ok = actual == expected;
    std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", name);
    if (!ok) {
        std::printf("       expected: %s\n       actual:   %s\n", expected.c_str(), actual.c_str());
        ++g_failures;
    }
}

static void write_file(const fs::path& p, const std::string& content = "GGUFx") {
    fs::create_directories(p.parent_path());
    std::ofstream out(p, std::ios::binary);
    out << content;
}

// Build a HF hub cache dir (models--org--repo) with refs/main -> <sha> and the
// given repo-relative files inside snapshots/<sha>/.
static fs::path make_hub_cache(const fs::path& root, const std::string& name,
                               const std::vector<std::string>& repo_files) {
    fs::path cache_dir = root / name;
    const std::string sha = "0123456789abcdef";
    write_file(cache_dir / "refs" / "main", sha);
    for (const auto& rel : repo_files) {
        write_file(cache_dir / "snapshots" / sha / rel);
    }
    return cache_dir;
}

int main() {
    fs::path root = fs::temp_directory_path() /
        ("lemon_hf_gguf_res_test_" +
         std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    fs::remove_all(root);
    fs::create_directories(root);
    const std::string sha = "0123456789abcdef";

    // Case: single GGUF, empty variant resolves to it.
    {
        fs::path cache = make_hub_cache(root, "models--org--single",
            {"model-Q4_K_M.gguf"});
        fs::path expected = cache / "snapshots" / sha / "model-Q4_K_M.gguf";
        check_eq("single gguf: empty variant resolves to the file",
                 resolve_gguf_path(cache.string(), ""), expected.string());
        check_eq("single gguf: quant label resolves to the file",
                 resolve_gguf_path(cache.string(), "Q4_K_M"), expected.string());
        check_eq("single gguf: exact filename resolves to the file",
                 resolve_gguf_path(cache.string(), "model-Q4_K_M.gguf"), expected.string());
    }

    // Case: sharded GGUF in a variant folder — must pick the FIRST shard.
    {
        fs::path cache = make_hub_cache(root, "models--unsloth--sharded",
            {"UD-Q4_K_XL/GLM-4.5-Air-UD-Q4_K_XL-00001-of-00002.gguf",
             "UD-Q4_K_XL/GLM-4.5-Air-UD-Q4_K_XL-00002-of-00002.gguf"});
        fs::path expected = cache / "snapshots" / sha /
            "UD-Q4_K_XL/GLM-4.5-Air-UD-Q4_K_XL-00001-of-00002.gguf";
        check_eq("sharded: variant folder resolves to first shard",
                 resolve_gguf_path(cache.string(), "UD-Q4_K_XL"), expected.string());
    }

    // Case: multiple quant variants in one snapshot — the label selects the set.
    {
        fs::path cache = make_hub_cache(root, "models--unsloth--multiquant",
            {"UD-Q2_K_XL/m-UD-Q2_K_XL-00001-of-00002.gguf",
             "UD-Q2_K_XL/m-UD-Q2_K_XL-00002-of-00002.gguf",
             "UD-Q4_K_XL/m-UD-Q4_K_XL-00001-of-00002.gguf",
             "UD-Q4_K_XL/m-UD-Q4_K_XL-00002-of-00002.gguf"});
        fs::path expected_q4 = cache / "snapshots" / sha /
            "UD-Q4_K_XL/m-UD-Q4_K_XL-00001-of-00002.gguf";
        fs::path expected_q2 = cache / "snapshots" / sha /
            "UD-Q2_K_XL/m-UD-Q2_K_XL-00001-of-00002.gguf";
        check_eq("multi-quant folders: UD-Q4_K_XL selects its first shard",
                 resolve_gguf_path(cache.string(), "UD-Q4_K_XL"), expected_q4.string());
        check_eq("multi-quant folders: UD-Q2_K_XL selects its first shard",
                 resolve_gguf_path(cache.string(), "UD-Q2_K_XL"), expected_q2.string());
    }

    // Case: multiple flat quant files — suffix match selects the right one.
    {
        fs::path cache = make_hub_cache(root, "models--org--flatquant",
            {"model-Q4_K_M.gguf", "model-Q8_0.gguf"});
        fs::path expected = cache / "snapshots" / sha / "model-Q8_0.gguf";
        check_eq("flat multi-quant: Q8_0 selects the matching file",
                 resolve_gguf_path(cache.string(), "Q8_0"), expected.string());
    }

    // Case: refs-only skeleton (the live GLM-4.5-Air bug) — a cache dir that
    // exists but holds no GGUF payload must resolve to "", never the directory.
    {
        fs::path cache = root / "models--unsloth--skeleton";
        write_file(cache / "refs" / "main", sha);
        std::string resolved = resolve_gguf_path(cache.string(), "UD-Q4_K_XL");
        check_eq("refs-only skeleton: resolves to empty, not the hub directory",
                 resolved, "");
        check("refs-only skeleton: result is not a directory",
              !fs::is_directory(fs::path(resolved)));
    }

    // Case: cache dir does not exist.
    {
        fs::path cache = root / "models--org--missing";
        check_eq("missing cache dir: resolves to empty",
                 resolve_gguf_path(cache.string(), "Q4_K_M"), "");
    }

    // Case: GGUFs exist but the requested variant does not.
    {
        fs::path cache = make_hub_cache(root, "models--org--wrongvariant",
            {"model-Q4_K_M.gguf"});
        check_eq("variant absent from repo: resolves to empty",
                 resolve_gguf_path(cache.string(), "IQ2_XXS"), "");
    }

    fs::remove_all(root);

    // Optional read-only verification against a real cache directory.
    const char* real_dir = std::getenv("LEMON_TEST_HF_REAL_DIR");
    if (real_dir && real_dir[0]) {
        const char* real_variant_env = std::getenv("LEMON_TEST_HF_REAL_VARIANT");
        std::string real_variant = real_variant_env ? real_variant_env : "";
        std::string resolved = resolve_gguf_path(real_dir, real_variant);
        std::printf("real cache dir:  %s\nreal variant:    %s\nresolved path:   %s\n",
                    real_dir, real_variant.c_str(),
                    resolved.empty() ? "(empty — no matching GGUF)" : resolved.c_str());
        check("real cache: result is never a directory",
              resolved.empty() || !fs::is_directory(fs::path(resolved)));
        if (!resolved.empty()) {
            check("real cache: resolved file exists", fs::is_regular_file(fs::path(resolved)));
            std::error_code ec;
            auto size = fs::file_size(fs::path(resolved), ec);
            if (!ec) {
                std::printf("resolved size:   %ju bytes\n", static_cast<uintmax_t>(size));
            }
        }
    }

    if (g_failures == 0) {
        std::printf("All hf_cache_gguf_resolution tests passed\n");
    }
    return g_failures == 0 ? 0 : 1;
}

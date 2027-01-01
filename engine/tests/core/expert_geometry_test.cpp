// The same Flash-Next IQ3_S table must load on flash_next and point q4_lite users to the right build.
#include "strata/kernels/cpu/expert_layout.hpp"

#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>

namespace fs = std::filesystem;
namespace cpu = strata::kernels::cpu;

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    const auto dir = fs::temp_directory_path() / ("tundra-geometry-" +
        std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    if (!fs::create_directory(dir)) return 2;
    const auto table = dir / "native_experts.txt";
    fs::copy_file(argv[1], table);
    const auto& g = strata::core::kCompiledGeometry;
    std::string err;
    const bool loaded = cpu::expert_layout_load(dir.string(), g.n_layers, g.n_expert, err);
    const bool lite = std::string(strata::core::kGeometryName) == "q4_lite";
    const bool matched = lite
        ? !loaded && err.find("layer 0 blob is 2176000 B but its formats make 1392640") != std::string::npos &&
              err.find("q4_lite") != std::string::npos && err.find("flash_next") != std::string::npos
        : loaded && cpu::expert_layout().blob_bytes(0) == 2176000;
    std::printf("%s: %s\n", strata::core::kGeometryName, loaded ? "loaded" : err.c_str());

    // A one-byte error is not a different build. Never accept or redirect it.
    std::ofstream(table) << "0 18 20 0 2176001 1386491904 1711166464 913711104\n";
    err.clear();
    const bool refused = !cpu::expert_layout_load(dir.string(), 1, g.n_expert, err) &&
                         err.find("blob is 2176001") != std::string::npos &&
                         err.find("use the flash_next") == std::string::npos;
    fs::remove(table);
    fs::remove(dir);
    return matched && refused ? 0 : 1;
}

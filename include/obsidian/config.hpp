#pragma once

#include "obsidian/model.hpp"
#include "obsidian/server.hpp"

#include <string>

namespace obsidian {

struct RunConfig {
    std::string model_path;
    std::string audio_mmproj_path;
    MemProfile  profile = MemProfile::AUTO;
    KvFormat    kv_format = KvFormat::NVFP4;
    int         max_ctx = 524288;
    int         slots = 2;
    bool        use_dflash2 = true;
    int         dflash2_block = 8;
    bool        force_cpu = false;
    int         cpu_threads = 0;
    ServerConfig server;
};

bool load_run_config_json(const std::string& path, RunConfig& cfg, std::string& err);

} // namespace obsidian

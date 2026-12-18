#include "obsidian/config.hpp"

#include "obsidian/basalt_format.hpp"

#include <filesystem>
#include <fstream>
#include <sstream>

namespace obsidian {

bool load_run_config_json(const std::string& path, RunConfig& cfg, std::string& err) {
    std::ifstream ifs(path);
    if (!ifs) {
        err = "config: failed to open " + path;
        return false;
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    JsonValue root;
    if (!parse_json(oss.str(), root, err)) {
        err = "config: parse error in " + path + ": " + err;
        return false;
    }
    if (!root.is_object()) {
        err = "config: root must be a JSON object";
        return false;
    }
    if (auto* v = root.get("model")) {
        cfg.model_path = v->as_str();
        namespace fs = std::filesystem;
        std::error_code ec;
        fs::path mp(cfg.model_path);
        if (!cfg.model_path.empty() && mp.is_relative() && !fs::exists(mp, ec)) {
            fs::path cfg_dir = fs::weakly_canonical(fs::path(path), ec).parent_path();
            if (!cfg_dir.empty()) {
                fs::path c1 = cfg_dir / mp;
                fs::path c2 = cfg_dir.parent_path() / mp;
                if (fs::exists(c1, ec)) cfg.model_path = fs::weakly_canonical(c1, ec).string();
                else if (fs::exists(c2, ec)) cfg.model_path = fs::weakly_canonical(c2, ec).string();
            }
        }
    }
    if (auto* v = root.get("audio_mmproj")) {
        cfg.audio_mmproj_path = v->as_str();
        namespace fs = std::filesystem;
        std::error_code ec;
        fs::path ap(cfg.audio_mmproj_path);
        if (!cfg.audio_mmproj_path.empty() && ap.is_relative() && !fs::exists(ap, ec)) {
            fs::path cfg_dir = fs::weakly_canonical(fs::path(path), ec).parent_path();
            if (!cfg_dir.empty()) {
                fs::path c1 = cfg_dir / ap;
                fs::path c2 = cfg_dir.parent_path() / ap;
                if (fs::exists(c1, ec)) cfg.audio_mmproj_path = fs::weakly_canonical(c1, ec).string();
                else if (fs::exists(c2, ec)) cfg.audio_mmproj_path = fs::weakly_canonical(c2, ec).string();
            }
        }
    }
    if (auto* v = root.get("profile")) {
        const std::string p = v->as_str();
        if (p == "36g" || p == "36gb") cfg.profile = MemProfile::M5_36GB;
        else if (p == "48g" || p == "48gb") cfg.profile = MemProfile::M5_48GB;
        else if (p == "64g" || p == "64gb") cfg.profile = MemProfile::M5_64GB;
        else if (p == "128g" || p == "128gb") cfg.profile = MemProfile::M5_128GB;
        else cfg.profile = MemProfile::AUTO;
    }
    if (auto* v = root.get("kv")) {
        const std::string k = v->as_str();
        if (k == "fp16") cfg.kv_format = KvFormat::FP16;
        else if (k == "int8" || k == "i8") cfg.kv_format = KvFormat::INT8;
        else cfg.kv_format = KvFormat::NVFP4;
    }
    if (auto* v = root.get("max_context")) cfg.max_ctx = static_cast<int>(v->as_i64(cfg.max_ctx));
    if (auto* v = root.get("slots")) cfg.slots = static_cast<int>(v->as_i64(cfg.slots));
    if (auto* v = root.get("dflash2")) cfg.use_dflash2 = v->as_bool(cfg.use_dflash2);
    if (auto* v = root.get("dflash2_block")) cfg.dflash2_block = static_cast<int>(v->as_i64(cfg.dflash2_block));
    if (auto* v = root.get("cpu")) cfg.force_cpu = v->as_bool(cfg.force_cpu);
    if (auto* v = root.get("threads")) cfg.cpu_threads = static_cast<int>(v->as_i64(cfg.cpu_threads));

    if (auto* s = root.get("server"); s && s->is_object()) {
        if (auto* v = s->get("host")) cfg.server.host = v->as_str();
        if (auto* v = s->get("port")) cfg.server.port = static_cast<int>(v->as_i64(cfg.server.port));
        if (auto* v = s->get("served_model")) cfg.server.served_model = v->as_str();
        if (auto* v = s->get("enable_thinking")) cfg.server.enable_thinking = v->as_bool(cfg.server.enable_thinking);
        if (auto* v = s->get("sys_cache_file")) cfg.server.sys_cache_file = v->as_str();
    }
    return true;
}

} // namespace obsidian

#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <unordered_map>
#include <variant>
#include <vector>

namespace obsidian {

// Minimal self-contained JSON value (zero external dependencies)
struct JsonValue {
    using Object = std::map<std::string, JsonValue>;
    using Array  = std::vector<JsonValue>;
    using Data   = std::variant<std::nullptr_t, bool, double, int64_t, std::string, Array, Object>;

    Data data = nullptr;

    bool is_null()   const { return std::holds_alternative<std::nullptr_t>(data); }
    bool is_bool()   const { return std::holds_alternative<bool>(data); }
    bool is_int()    const { return std::holds_alternative<int64_t>(data); }
    bool is_double() const { return std::holds_alternative<double>(data); }
    bool is_string() const { return std::holds_alternative<std::string>(data); }
    bool is_array()  const { return std::holds_alternative<Array>(data); }
    bool is_object() const { return std::holds_alternative<Object>(data); }

    int64_t as_i64(int64_t def = 0) const;
    uint64_t as_u64(uint64_t def = 0) const;
    double as_f64(double def = 0.0) const;
    bool as_bool(bool def = false) const;
    const std::string& as_str() const;
    const Array& as_array() const;
    const Object& as_object() const;

    const JsonValue* get(const std::string& key) const;
    bool has(const std::string& key) const { return get(key) != nullptr; }
};

bool parse_json(const std::string& text, JsonValue& out, std::string& err);
std::string json_escape(const std::string& s);
std::string json_stringify(const JsonValue& v);

// ============================================================================
// BASALTMF v2 Container Format
// ============================================================================
struct BasaltSection {
    std::string name;
    uint64_t offset = 0;
    uint64_t size   = 0;
    uint8_t sha256[32] = {};
};

struct DenseIndexEntry {
    std::string name;
    int src_type = 0;
    int kind     = 0; // 0=placeholder(dense_i8/head_i8), 2=F32, 4=BF16, 5=F16
    uint64_t offset = 0;
    uint64_t bytes  = 0;
    int64_t ne0 = 0;
    int64_t ne1 = 0;
};

struct DenseI8Entry {
    uint64_t codes_offset  = 0; // relative to dense_i8 section start
    uint64_t scales_offset = 0; // relative to dense_i8 section start
    int64_t n_in  = 0;
    int64_t n_out = 0;
};

struct HcFp8Entry {
    uint64_t codes_offset  = 0; // relative to hc_fp8 section start
    uint64_t scales_offset = 0; // relative to hc_fp8 section start
    int64_t rows = 0;
    int64_t cols = 0;
};

struct ExpertLayerLayout {
    int layer = 0;
    int gu_type = 0;      // 40 = NVFP4
    int d_type  = 0;      // 40 = NVFP4
    uint64_t offset = 0;  // relative to experts section start
    uint64_t blob_bytes = 0;
};

struct GgufTensorSpan {
    std::string name;
    std::string type_name;
    int type_id = 0;
    std::vector<int64_t> shape;
    uint64_t file_offset = 0; // absolute byte offset inside .basalt file
    uint64_t bytes = 0;
};

class BasaltFile {
public:
    BasaltFile() = default;
    ~BasaltFile();

    BasaltFile(const BasaltFile&) = delete;
    BasaltFile& operator=(const BasaltFile&) = delete;

    bool open(const std::string& path, std::string& err);
    void close();

    const std::string& path() const { return path_; }
    uint64_t file_size() const { return file_size_; }

    const BasaltSection* find_section(const std::string& name) const;
    const std::vector<BasaltSection>& sections() const { return sections_; }

    // Read arbitrary slice from file using pread / OS seek-read (thread-safe)
    bool read_at(uint64_t file_offset, void* dst, uint64_t bytes, std::string& err) const;
    // Direct fd pread bypassing mmap VM page-table faults (thread-safe, ideal for parallel NVMe gathers)
    bool pread_at(uint64_t file_offset, void* dst, uint64_t bytes) const;
    bool read_section(const std::string& name, std::vector<uint8_t>& out, std::string& err) const;
    bool read_section_str(const std::string& name, std::string& out, std::string& err) const;

    // Parsed metadata tables
    const JsonValue& meta() const { return meta_; }
    const std::unordered_map<std::string, DenseIndexEntry>& dense_index() const { return dense_index_; }
    const std::unordered_map<std::string, DenseI8Entry>& dense_i8() const { return dense_i8_; }
    const std::unordered_map<std::string, HcFp8Entry>& hc_fp8() const { return hc_fp8_; }
    const std::vector<ExpertLayerLayout>& expert_layers() const { return expert_layers_; }
    const std::unordered_map<std::string, GgufTensorSpan>& gguf_tensors() const { return gguf_tensors_; }
    int n_experts_per_layer() const { return n_experts_; }

    // Optional mmap base pointer (for zero-copy Metal newBufferWithBytesNoCopy on Apple Silicon)
    const uint8_t* mmap_base() const { return mmap_base_; }
    bool map_readonly(std::string& err);

private:
    std::string path_;
    uint64_t file_size_ = 0;
#ifdef _WIN32
    void* win_handle_ = nullptr;
    void* win_map_ = nullptr;
#else
    int fd_ = -1;
#endif
    const uint8_t* mmap_base_ = nullptr;

    std::vector<BasaltSection> sections_;
    std::unordered_map<std::string, size_t> section_map_;

    JsonValue meta_;
    std::unordered_map<std::string, DenseIndexEntry> dense_index_;
    std::unordered_map<std::string, DenseI8Entry> dense_i8_;
    std::unordered_map<std::string, HcFp8Entry> hc_fp8_;
    std::vector<ExpertLayerLayout> expert_layers_;
    std::unordered_map<std::string, GgufTensorSpan> gguf_tensors_;
    int n_experts_ = 0;

    bool parse_metadata(std::string& err);
};

} // namespace obsidian

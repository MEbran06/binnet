#pragma once
// The model file: named arrays, like a PyTorch state_dict.
//
// A model class says what its layers are; the file only holds their numbers,
// each array under a name ("2.linear.w") with a type and a shape. Loading checks
// that every name, type and shape matches the class.
//
// Layout (little-endian):
//   "BNM2", u32 entry count,
//   per entry: u16 name length, name, u8 type, u8 dims, u32 dims[], u32 offset, u32 bytes,
//   then the arrays, each starting at a multiple of 16 bytes from the file's start
//   (so a file in flash can be used in place), then u32 CRC-32 of everything before it.

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <vector>

namespace binnet {

enum class DType : uint8_t { U32 = 0, I16 = 1, I32 = 2, I64 = 3, F64 = 4 };

inline size_t dtype_size(DType t) {
    switch (t) { case DType::U32: case DType::I32: return 4; case DType::I16: return 2; default: return 8; }
}

namespace io_detail {
inline uint32_t crc32(const uint8_t* p, size_t n) {
    uint32_t c = 0xFFFFFFFFu;
    for (size_t i = 0; i < n; ++i) {
        c ^= p[i];
        for (int b = 0; b < 8; ++b) c = (c >> 1) ^ (0xEDB88320u & (0u - (c & 1u)));
    }
    return ~c;
}
inline void put_le(std::vector<uint8_t>& b, uint32_t v, int bytes) { for (int i = 0; i < bytes; ++i) b.push_back((uint8_t)(v >> (8 * i))); }
inline uint32_t get_le(const uint8_t* p, int bytes) { uint32_t v = 0; for (int i = 0; i < bytes; ++i) v |= (uint32_t)p[i] << (8 * i); return v; }
}  // namespace io_detail

class Writer {
public:
    void put(const std::string& name, DType type, std::vector<uint32_t> dims, const void* data, size_t count) {
        Entry e{name, type, std::move(dims), std::vector<uint8_t>(count * dtype_size(type))};
        if (count) std::memcpy(e.data.data(), data, e.data.size());
        entries_.push_back(std::move(e));
    }
    std::vector<uint8_t> bytes() const {
        using namespace io_detail;
        std::vector<uint8_t> b = {'B', 'N', 'M', '2'};
        put_le(b, (uint32_t)entries_.size(), 4);
        std::vector<size_t> off_at;
        for (const Entry& e : entries_) {
            put_le(b, (uint32_t)e.name.size(), 2);
            b.insert(b.end(), e.name.begin(), e.name.end());
            b.push_back((uint8_t)e.type);
            b.push_back((uint8_t)e.dims.size());
            for (uint32_t d : e.dims) put_le(b, d, 4);
            off_at.push_back(b.size());
            put_le(b, 0, 4);
            put_le(b, (uint32_t)e.data.size(), 4);
        }
        for (size_t i = 0; i < entries_.size(); ++i) {
            while (b.size() % 16) b.push_back(0);
            const uint32_t off = (uint32_t)b.size();
            for (int k = 0; k < 4; ++k) b[off_at[i] + k] = (uint8_t)(off >> (8 * k));
            b.insert(b.end(), entries_[i].data.begin(), entries_[i].data.end());
        }
        put_le(b, crc32(b.data(), b.size()), 4);
        return b;
    }
private:
    struct Entry { std::string name; DType type; std::vector<uint32_t> dims; std::vector<uint8_t> data; };
    std::vector<Entry> entries_;
};

class Reader {
public:
    struct Entry { DType type; std::vector<uint32_t> dims; const uint8_t* data; size_t bytes; };

    // Parse a file's bytes (kept by the caller while the Reader is used). On error
    // returns false and says why in error().
    bool parse(const uint8_t* p, size_t n) {
        using namespace io_detail;
        entries_.clear();
        if (n < 12 || std::memcmp(p, "BNM2", 4) != 0) return fail("not a binnet model file (BNM2)");
        if (get_le(p + n - 4, 4) != crc32(p, n - 4)) return fail("the file is damaged (checksum)");
        const uint32_t count = get_le(p + 4, 4);
        size_t at = 8;
        for (uint32_t i = 0; i < count; ++i) {
            if (at + 2 > n - 4) return fail("truncated header");
            const uint32_t len = get_le(p + at, 2); at += 2;
            if (at + len + 2 > n - 4) return fail("truncated header");
            std::string name((const char*)p + at, len); at += len;
            Entry e; e.type = (DType)p[at]; const int nd = p[at + 1]; at += 2;
            if (at + 4 * (size_t)nd + 8 > n - 4) return fail("truncated header");
            for (int d = 0; d < nd; ++d) { e.dims.push_back(get_le(p + at, 4)); at += 4; }
            const uint32_t off = get_le(p + at, 4), bytes = get_le(p + at + 4, 4); at += 8;
            if ((size_t)off + bytes > n - 4) return fail("an array runs past the end of the file");
            e.data = p + off; e.bytes = bytes;
            entries_[name] = e;
        }
        return true;
    }
    const Entry* find(const std::string& name) const {
        auto it = entries_.find(name);
        return it == entries_.end() ? nullptr : &it->second;
    }
    // Copy array `name` into out[0 .. count), checking its type and shape.
    bool get(const std::string& name, DType type, const std::vector<uint32_t>& dims, void* out, size_t count) {
        const Entry* e = find(name);
        if (!e) return fail("missing " + name);
        if (e->type != type || e->dims != dims) return fail(name + " has another type or shape than the model");
        if (e->bytes != count * dtype_size(type)) return fail(name + " has the wrong size");
        if (count) std::memcpy(out, e->data, e->bytes);
        return true;
    }
    size_t size() const { return entries_.size(); }
    const std::string& error() const { return err_; }
    bool fail(const std::string& why) { if (err_.empty()) err_ = why; return false; }

private:
    std::map<std::string, Entry> entries_;
    std::string err_;
};

inline bool write_file(const std::string& path, const std::vector<uint8_t>& b) {
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return false;
    const bool ok = std::fwrite(b.data(), 1, b.size(), f) == b.size();
    return std::fclose(f) == 0 && ok;
}
inline bool read_file(const std::string& path, std::vector<uint8_t>& b) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    std::fseek(f, 0, SEEK_END); const long n = std::ftell(f); std::fseek(f, 0, SEEK_SET);
    b.resize(n > 0 ? (size_t)n : 0);
    const bool ok = n >= 0 && std::fread(b.data(), 1, b.size(), f) == b.size();
    std::fclose(f);
    return ok;
}

}  // namespace binnet

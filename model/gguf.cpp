// gguf.cpp - reading the header of a GGUF file (gguf.h). The format is ggml's: little-endian, a magic word, the counts,
// the keys, the tensors, then the weights.
#include "model/gguf.h"

#include <algorithm>
#include <bit>
#include <cstring>
#include <fstream>

namespace qwen4_amd::model {

namespace {

static_assert(std::endian::native == std::endian::little);

enum Type : uint32_t { u8, i8, u16, i16, u32, i32, f32, boolean, string, list, u64, i64, f64 };

// Reads through a buffer. After an error everything reads as zero, and ok() is false.
class Reader {
public:
    explicit Reader(const std::filesystem::path& file) : in_(file, std::ios::binary), buffer_(1 << 20) {
        in_.seekg(0, std::ios::end);
        size_ = in_ ? static_cast<uint64_t>(in_.tellg()) : 0;
        in_.seekg(0);
        ok_ = static_cast<bool>(in_);
    }
    bool ok() const { return ok_; }
    void refuse() { ok_ = false; }
    uint64_t size() const { return size_; }
    uint64_t place() const { return place_; }
    uint64_t left() const { return size_ - place_; }

    void bytes(void* to, uint64_t n) {
        auto* out = static_cast<char*>(to);
        if (!ok_ || n > left()) {
            ok_ = false;
            if (to) std::memset(to, 0, n);
            return;
        }
        place_ += n;
        while (n > 0) {
            if (at_ == end_ && !fill()) {
                if (out) std::memset(out, 0, n);
                return;
            }
            const uint64_t take = std::min<uint64_t>(n, end_ - at_);
            if (out) {
                std::memcpy(out, buffer_.data() + at_, take);
                out += take;
            }
            at_ += take, n -= take;
        }
    }
    void skip(uint64_t n) {
        if (n > left()) ok_ = false;
        else bytes(nullptr, n);
    }
    template <class T>
    T number() {
        T v{};
        bytes(&v, sizeof v);
        return v;
    }
    std::string text() {
        const auto n = number<uint64_t>();
        if (n > left() || n > (uint64_t{1} << 28)) {
            ok_ = false;
            return {};
        }
        std::string s(n, '\0');
        bytes(s.data(), n);
        return s;
    }

private:
    bool fill() {
        in_.read(buffer_.data(), static_cast<std::streamsize>(buffer_.size()));
        at_ = 0, end_ = static_cast<size_t>(in_.gcount());
        ok_ = ok_ && end_ > 0;
        return ok_;
    }
    std::ifstream in_;
    std::vector<char> buffer_;
    size_t at_ = 0, end_ = 0;
    uint64_t size_ = 0, place_ = 0;
    bool ok_ = false;
};

uint64_t width(uint32_t type) {
    switch (type) {
    case u8: case i8: case boolean: return 1;
    case u16: case i16: return 2;
    case u32: case i32: case f32: return 4;
    case u64: case i64: case f64: return 8;
    default: return 0;
    }
}

int64_t integer_of(Reader& r, uint32_t type) {
    switch (type) {
    case u8: case boolean: return r.number<uint8_t>();
    case i8: return r.number<int8_t>();
    case u16: return r.number<uint16_t>();
    case i16: return r.number<int16_t>();
    case u32: return r.number<uint32_t>();
    case i32: return r.number<int32_t>();
    case u64: return static_cast<int64_t>(r.number<uint64_t>());
    default: return r.number<int64_t>();
    }
}

}  // namespace

Result<Gguf> Gguf::open(const std::filesystem::path& file, Lists lists) {
    const std::u8string u8name = file.filename().u8string();
    const std::string name(u8name.begin(), u8name.end());
    Reader r(file);
    if (!r.ok()) return fail("{} cannot be read", name);
    char magic[4];
    r.bytes(magic, 4);
    const auto version = r.number<uint32_t>();
    if (std::memcmp(magic, "GGUF", 4) != 0 || version < 2 || version > 3) return fail("{} is not a GGUF file", name);
    const auto tensors = r.number<uint64_t>(), keys = r.number<uint64_t>();
    if (tensors > 1 << 20 || keys > 1 << 16) return fail("the header of {} is damaged", name);

    Gguf g;
    for (uint64_t k = 0; k < keys && r.ok(); ++k) {
        std::string key = r.text();
        const auto type = r.number<uint32_t>();
        Value value;
        if (type == string) {
            value = r.text();
        } else if (type == f32) {
            value = static_cast<double>(r.number<float>());
        } else if (type == f64) {
            value = r.number<double>();
        } else if (type == list) {
            const auto of = r.number<uint32_t>();
            const auto n = r.number<uint64_t>();
            const bool keep = lists == Lists::read || n <= 256;
            if (n > r.left()) r.refuse();
            if (of == string) {
                std::vector<std::string> v;
                if (keep && r.ok()) v.reserve(n);
                for (uint64_t i = 0; i < n && r.ok(); ++i) {
                    if (keep) v.push_back(r.text());
                    else r.skip(r.number<uint64_t>());
                }
                value = std::move(v);
            } else if (width(of) == 0) {
                r.refuse();
            } else if (keep && of != f32 && of != f64) {
                std::vector<int64_t> v;
                for (uint64_t i = 0; i < n && r.ok(); ++i) v.push_back(integer_of(r, of));
                value = std::move(v);
            } else {
                r.skip(n * width(of));
            }
        } else if (width(type) != 0) {
            value = integer_of(r, type);
        } else {
            r.refuse();
        }
        g.values_.insert_or_assign(std::move(key), std::move(value));
    }

    std::vector<uint64_t> offsets;
    for (uint64_t t = 0; t < tensors && r.ok(); ++t) {
        Tensor tensor;
        tensor.name = r.text();
        const auto dimensions = r.number<uint32_t>();
        if (dimensions > 8) r.refuse();
        r.skip(uint64_t{dimensions} * 8 + 4);   // the shape and the type
        offsets.push_back(r.number<uint64_t>());
        g.tensors_.push_back(std::move(tensor));
    }
    if (!r.ok()) return fail("the header of {} is damaged or cut off", name);

    // A tensor ends where the next one begins.
    const uint64_t align = std::max<uint64_t>(1, static_cast<uint64_t>(g.integer("general.alignment", 32)));
    const uint64_t data = (r.place() + align - 1) / align * align;
    std::vector<uint64_t> sorted = offsets;
    sorted.push_back(r.size() > data ? r.size() - data : 0);
    std::ranges::sort(sorted);
    if (!offsets.empty() && sorted.back() <= *std::ranges::max_element(offsets))
        return fail("{} is not complete: it ends before its last weights", name);
    for (size_t t = 0; t < offsets.size(); ++t)
        g.tensors_[t].bytes = *std::ranges::upper_bound(sorted, offsets[t]) - offsets[t];
    return g;
}

const Gguf::Value* Gguf::find(std::string_view key) const {
    const auto it = values_.find(std::string(key));
    return it == values_.end() ? nullptr : &it->second;
}
int64_t Gguf::integer(std::string_view key, int64_t fallback) const {
    const Value* v = find(key);
    const auto* n = v ? std::get_if<int64_t>(v) : nullptr;
    return n ? *n : fallback;
}
std::string_view Gguf::text(std::string_view key) const {
    const Value* v = find(key);
    const auto* s = v ? std::get_if<std::string>(v) : nullptr;
    return s ? std::string_view(*s) : std::string_view();
}
std::span<const std::string> Gguf::texts(std::string_view key) const {
    const Value* v = find(key);
    const auto* l = v ? std::get_if<std::vector<std::string>>(v) : nullptr;
    return l ? std::span<const std::string>(*l) : std::span<const std::string>();
}
std::span<const int64_t> Gguf::integers(std::string_view key) const {
    const Value* v = find(key);
    const auto* l = v ? std::get_if<std::vector<int64_t>>(v) : nullptr;
    return l ? std::span<const int64_t>(*l) : std::span<const int64_t>();
}

}  // namespace qwen4_amd::model

// gguf.h - the header of a GGUF file: its keys with their values, and which tensors it has. Reads no weights. A header is
// read once and then used by any number of threads.
#pragma once

#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <variant>
#include <vector>

#include "names.h"

namespace qwen4_amd::model {

struct Tensor {
    std::string name;
    uint64_t bytes = 0;    // in the file, padding included
};

class Gguf {
public:
    // How much of a header is wanted. A tokenizer's lists are 8 MB, and most callers want none of them.
    enum class Lists { skip, read };
    static Result<Gguf> open(const std::filesystem::path& file, Lists lists = Lists::skip);

    // The value of a key; the fallback where the file does not have it or has another kind of value.
    int64_t integer(std::string_view key, int64_t fallback = 0) const;
    std::string_view text(std::string_view key) const;
    // A list; empty where the file has none or it was not read.
    std::span<const std::string> texts(std::string_view key) const;
    std::span<const int64_t> integers(std::string_view key) const;

    std::span<const Tensor> tensors() const { return tensors_; }

private:
    using Value = std::variant<std::monostate, int64_t, double, std::string, std::vector<std::string>, std::vector<int64_t>>;
    const Value* find(std::string_view key) const;

    std::unordered_map<std::string, Value> values_;
    std::vector<Tensor> tensors_;
};

}  // namespace qwen4_amd::model

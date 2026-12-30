// Making the Qwen4 vocabulary, the encode variants with and without special tokens, and decoding. The pre-split
// scanner is split.h; the merging is the SDK's (sdk/text/bpe.h).
#include "text/tokenizer.h"

#include <algorithm>
#include <cstdio>
#include <cstring>

#include "sdk/text/hash.h"
#include "text/split.h"

namespace qwen4_amd::text {

namespace {

using nibbler::text::detail::hash_bytes;

// tokenization_qwen4.py: 248044 base tokens + 276 special/reserved slots = the model's vocabulary.
constexpr TokenId kSpecialSlots = 276;
constexpr TokenId kExpectedVocab = 248320;

// The files write a token's bytes as letters: the printable ones of Latin-1 stand for themselves, and the other 68 bytes, in
// their order, for the characters from U+0100 on (GPT-2's way). -1: no byte.
int byte_of(std::uint32_t character) {
    const auto itself = [](std::uint32_t c) { return (c >= 0x21 && c <= 0x7E) || (c >= 0xA1 && c <= 0xAC) || (c >= 0xAE && c <= 0xFF); };
    if (character < 0x100) return itself(character) ? static_cast<int>(character) : -1;
    std::uint32_t nth = character - 0x100;
    for (std::uint32_t b = 0; b < 0x100; ++b)
        if (!itself(b) && nth-- == 0) return static_cast<int>(b);
    return -1;
}

bool append_bytes(std::string_view token, std::vector<char>& out) {
    const auto* s = reinterpret_cast<const std::uint8_t*>(token.data());
    if (!utf8_valid(token)) return false;
    for (std::size_t p = 0; p < token.size();) {
        const detail::Char c = detail::decode(s + p);
        const int byte = byte_of(c.cp);
        if (byte < 0) return false;
        out.push_back(static_cast<char>(byte));
        p += c.len;
    }
    return true;
}

}  // namespace

bool Tokenizer::load(std::span<const std::string> tokens, std::string* error) {
    std::string dummy;
    if (error == nullptr) error = &dummy;
    if (tokens.size() != static_cast<std::size_t>(kExpectedVocab)) {
        *error = "it has " + std::to_string(tokens.size()) + " tokens, expected " + std::to_string(kExpectedVocab);
        return false;
    }
    // The base tokens stand in the order of their ranks, which are the token ids.
    constexpr TokenId base = kExpectedVocab - kSpecialSlots;
    std::vector<char> blob;
    blob.reserve(std::size_t{2} << 20);
    std::vector<std::uint32_t> offset;
    offset.reserve(kExpectedVocab + 1);
    offset.push_back(0);
    for (TokenId id = 0; id < base; ++id) {
        if (!append_bytes(tokens[static_cast<std::size_t>(id)], blob) || blob.size() - offset.back() > 255) {
            *error = "token " + std::to_string(id) + " is not a text of at most 255 bytes";
            return false;
        }
        offset.push_back(static_cast<std::uint32_t>(blob.size()));
    }
    // The special ones: slots the model does not use have a name of the file's making there.
    std::vector<std::string> special(tokens.end() - kSpecialSlots, tokens.end());
    for (std::string& name : special)
        if (!name.starts_with("<")) name.clear();
    std::vector<TokenId> special_slots(1024, -1);
    std::size_t smin = SIZE_MAX, smax = 0;
    for (TokenId k = 0; k < kSpecialSlots; ++k) {
        std::string& name = special[static_cast<std::size_t>(k)];
        if (name.empty()) name = "<|reserved_token_" + std::to_string(base + k) + "|>";
        // encode_with_special finds a special token from its '<' to the first '>' after it, so every name must be
        // '<' ... '>' with no other '>' in it (true for all 276).
        if (name.size() < 2 || name.size() > 64 || name.front() != '<' || name.find('>') != name.size() - 1) {
            *error = "special token " + std::to_string(base + k) + " is not <...> with one '>'";
            return false;
        }
        smin = std::min(smin, name.size());
        smax = std::max(smax, name.size());
        blob.insert(blob.end(), name.begin(), name.end());
        offset.push_back(static_cast<std::uint32_t>(blob.size()));
        const std::uint64_t h = hash_bytes(reinterpret_cast<const std::uint8_t*>(name.data()), name.size());
        for (std::size_t i = h & 1023;; i = (i + 1) & 1023) {
            if (special_slots[i] < 0) {
                special_slots[i] = base + k;
                break;
            }
            const TokenId o = special_slots[i];
            if (std::string_view(blob.data() + offset[o], offset[o + 1] - offset[o]) == name) {
                *error = "two special tokens are named " + name;
                return false;
            }
        }
    }

    blob_ = std::move(blob);
    offset_ = std::move(offset);
    special_slots_ = std::move(special_slots);
    base_tokens_ = base;
    special_min_ = smin;
    special_max_ = smax;
    // built where the bytes stay: the pairs point into them
    vocab_size_ = 0;
    std::string why;
    if (!pairs_.build(blob_.data(), std::span(offset_).first(static_cast<std::size_t>(base) + 1), &why)) {
        *error = why;
        return false;
    }
    vocab_size_ = kExpectedVocab;
    return true;
}

TokenId Tokenizer::special_id(std::string_view name) const {
    if (special_slots_.empty() || name.size() < special_min_ || name.size() > special_max_) return -1;
    const std::uint64_t h = hash_bytes(reinterpret_cast<const std::uint8_t*>(name.data()), name.size());
    for (std::size_t i = h & 1023;; i = (i + 1) & 1023) {
        const TokenId id = special_slots_[i];
        if (id < 0) return -1;
        if (token_bytes(id) == name) return id;
    }
}

void Tokenizer::encode(std::string_view text, std::vector<TokenId>& out) const {
    if (vocab_size_ == 0) return;
    if (utf8_valid(text)) {
        encode_valid(reinterpret_cast<const std::uint8_t*>(text.data()), text.size(), out);
        return;
    }
    std::string clean;
    clean.reserve(text.size() + text.size() / 2);
    utf8_sanitize(text, clean);
    encode_valid(reinterpret_cast<const std::uint8_t*>(clean.data()), clean.size(), out);
}

void Tokenizer::encode_with_special(std::string_view text, std::vector<TokenId>& out) const {
    if (vocab_size_ == 0) return;
    if (utf8_valid(text)) {
        encode_specials(reinterpret_cast<const std::uint8_t*>(text.data()), text.size(), out);
        return;
    }
    // the replacement touches only bytes >= 0x80, so it cannot make or break the (ASCII) text of a special token
    std::string clean;
    clean.reserve(text.size() + text.size() / 2);
    utf8_sanitize(text, clean);
    encode_specials(reinterpret_cast<const std::uint8_t*>(clean.data()), clean.size(), out);
}

void Tokenizer::encode_valid(const std::uint8_t* s, std::size_t n, std::vector<TokenId>& out) const {
    std::size_t p = 0;
    while (p < n) {
        const std::size_t e = detail::piece_end(s, p, n);
        pairs_.encode(s + p, e - p, out);
        p = e;
    }
}

void Tokenizer::encode_specials(const std::uint8_t* s, std::size_t n, std::vector<TokenId>& out) const {
    std::size_t seg = 0, i = 0;
    while (i < n) {
        const void* lt = std::memchr(s + i, '<', n - i);
        if (lt == nullptr) break;
        i = static_cast<std::size_t>(static_cast<const std::uint8_t*>(lt) - s);
        const std::size_t limit = std::min(n, i + special_max_);
        const void* gt = i + 1 < limit ? std::memchr(s + i + 1, '>', limit - i - 1) : nullptr;
        if (gt != nullptr) {
            const std::size_t j = static_cast<std::size_t>(static_cast<const std::uint8_t*>(gt) - s) + 1;
            const TokenId id = special_id({reinterpret_cast<const char*>(s + i), j - i});
            if (id >= 0) {
                encode_valid(s + seg, i - seg, out);
                out.push_back(id);
                seg = i = j;
                continue;
            }
        }
        ++i;
    }
    encode_valid(s + seg, n - seg, out);
}

bool Tokenizer::decode(std::span<const TokenId> ids, std::string& out) const {
    bool ok = true;
    for (const TokenId id : ids) {
        if (static_cast<std::uint32_t>(id) >= static_cast<std::uint32_t>(vocab_size_)) {
            ok = false;
            continue;
        }
        out.append(blob_.data() + offset_[id], offset_[id + 1] - offset_[id]);
    }
    return ok;
}

}  // namespace qwen4_amd::text

// places.cpp - positions of tokens and pictures (places.h).
#include "engine/places.h"

#include <algorithm>

namespace qwen4_amd {

namespace {

uint64_t mixed(uint64_t x) {   // splitmix64's end
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ x >> 30) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ x >> 27) * 0x94D049BB133111EBull;
    return x ^ x >> 31;
}

}  // namespace

Place place_of(std::span<const Picture> pictures, int32_t token) {
    int32_t shift = 0;
    for (const Picture& p : pictures) {
        if (token < p.at) break;
        if (token < p.end()) {
            const int32_t start = p.at + shift, i = token - p.at;
            return {start, start + i / p.gw, start + i % p.gw, 0};
        }
        shift += std::max(p.gh, p.gw) - p.tokens();
    }
    return {token + shift, token + shift, token + shift, 0};
}

const Picture* picture_at(std::span<const Picture> pictures, int32_t token) {
    for (const Picture& p : pictures)
        if (token >= p.at && token < p.end()) return &p;
    return nullptr;
}

void put_keys(std::span<int32_t> tokens, std::span<const Picture> pictures) {
    for (const Picture& p : pictures)
        for (int32_t i = 0; i < p.tokens(); ++i)
            tokens[static_cast<size_t>(p.at + i)] =
                0x40000000 | static_cast<int32_t>(mixed(p.content ^ mixed(static_cast<uint64_t>(i) + 1)) & 0x3FFFFFFF);
}

}  // namespace qwen4_amd

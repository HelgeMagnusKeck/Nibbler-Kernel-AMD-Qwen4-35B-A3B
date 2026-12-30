// places.h - where the tokens of a prompt with pictures stand. A picture's tokens share one time and have rows and columns
// instead, so the text behind it goes on earlier than its number of tokens says. And what a picture's token is for the
// conversation cache: a key made of the picture's content.
#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace qwen4_amd {

inline constexpr int32_t kImagePad = 248056;   // the token a picture's content replaces

// A picture in a prompt: gh rows of gw tokens each, the first at token `at`.
struct Picture {
    int32_t at = 0, gh = 0, gw = 0;
    uint64_t content = 0;                                // equal for equal pictures at equal size
    std::shared_ptr<const std::vector<float>> rows;      // what the encoder made of it, one row of 2048 per token
    int32_t tokens() const { return gh * gw; }
    int32_t end() const { return at + tokens(); }
};

// The place of one token: time, row, column, and a zero. Only the first counts for text.
using Place = std::array<int32_t, 4>;
Place place_of(std::span<const Picture> pictures, int32_t token);
// The time of a token or of the end of the text; a picture's tokens all have its first one's.
inline int32_t time_of(std::span<const Picture> pictures, int32_t token) { return place_of(pictures, token)[0]; }
// The picture that has the token; null: it is text.
const Picture* picture_at(std::span<const Picture> pictures, int32_t token);

// Tokens with every picture's replaced by keys, which are no tokens: at least 2^30.
void put_keys(std::span<int32_t> tokens, std::span<const Picture> pictures);

}  // namespace qwen4_amd

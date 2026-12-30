// media.h - pictures as the vision tower reads them, at the size the model's own processor would give them. They come
// decoded and upright from nibbler::Media. A plan needs no pixels, so it also says how many tokens a picture takes. Any
// thread.
#pragma once

#include <cstdint>
#include <vector>

#include "names.h"
#include "sdk/api/kernel.h"

namespace qwen4_amd::media {

inline constexpr int kPatch = 16;          // pixels along a patch's side
inline constexpr int kMerge = 2;           // 2 x 2 patches become one token
inline constexpr int kFactor = kPatch * kMerge;                           // sizes are multiples of 32

// Patches along time (t, 1 for a picture), height (h) and width (w).
struct Grid {
    int t = 0, h = 0, w = 0;
};

struct Size {
    int width = 0, height = 0;
};

// ---- the plan --------------------------------------------------------------------------------------------------------

inline constexpr int64_t kImageMinPixels = 65536;      // the checkpoint's processor enlarges smaller pictures,
inline constexpr int64_t kImageMaxPixels = 16777216;   // and shrinks larger ones

struct ImageOptions {
    int64_t min_pixels = kImageMinPixels;
    int64_t max_pixels = kImageMaxPixels;
};

struct Plan {
    Grid grid;   // in patches
    Size size;   // in pixels: the picture is resized to it
    int32_t tokens() const { return grid.t * (grid.h / kMerge) * (grid.w / kMerge); }
};

// Fails for a picture without pixels and for one more than 200 times as long as wide.
Result<Plan> plan_image(int width, int height, const ImageOptions& options = {});

// ---- the pixels ------------------------------------------------------------------------------------------------------

// The picture at the plan's size: width * height * 3 bytes, R G B, row by row from the top. Takes as long as decoding
// takes.
Result<std::vector<uint8_t>> read_picture(const nibbler::Media& media, const Plan& plan);

}  // namespace qwen4_amd::media

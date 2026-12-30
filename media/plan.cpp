// plan.cpp - the rules of the model's processor for sizes (media.h). The arithmetic is Python's, in
// doubles and with halves rounded to even, because a size that differs by one step is another prompt.
#include <algorithm>
#include <cmath>

#include "media/internal.h"

#pragma fp_contract(off)

namespace qwen4_amd::media {

namespace detail {

namespace {

constexpr int kF = kFactor;

int64_t round_to_factor(int64_t x) { return static_cast<int64_t>(std::nearbyint(static_cast<double>(x) / kF)) * kF; }
int64_t shrink(int64_t x, double beta) {
    return std::max<int64_t>(kF, static_cast<int64_t>(std::floor(static_cast<double>(x) / beta / kF)) * kF);
}
int64_t enlarge(int64_t x, double beta) {
    return static_cast<int64_t>(std::ceil(static_cast<double>(x) * beta / kF)) * kF;
}

// h and w brought into the limits.
Result<Size> fit(int64_t h, int64_t w, int64_t min_pixels, int64_t max_pixels, int width, int height) {
    if (static_cast<double>(std::max(h, w)) / static_cast<double>(std::min(h, w)) > 200)
        return fail("{} x {} pixels are too narrow: one side may be at most 200 times the other", width, height);
    int64_t hb = round_to_factor(h), wb = round_to_factor(w);
    const auto all = static_cast<double>(h * w);
    if (hb * wb > max_pixels) {
        const double beta = std::sqrt(all / static_cast<double>(max_pixels));
        hb = shrink(h, beta), wb = shrink(w, beta);
    } else if (hb * wb < min_pixels) {
        const double beta = std::sqrt(static_cast<double>(min_pixels) / all);
        hb = enlarge(h, beta), wb = enlarge(w, beta);
    }
    if (hb < kF || wb < kF) return fail("{} x {} pixels are too few", width, height);
    if (hb > 1'000'000 || wb > 1'000'000) return fail("{} x {} pixels are too narrow", width, height);
    return Size{static_cast<int>(wb), static_cast<int>(hb)};
}

}  // namespace

Result<Size> smart_resize(int height, int width, int64_t min_pixels, int64_t max_pixels) {
    if (height <= 0 || width <= 0) return fail("it has {} x {} pixels", width, height);
    return fit(height, width, min_pixels, max_pixels, width, height);
}

}  // namespace detail

Result<Plan> plan_image(int width, int height, const ImageOptions& o) {
    const auto size = detail::smart_resize(height, width, o.min_pixels, o.max_pixels);
    if (!size) return std::unexpected(size.error());
    return Plan{.grid = {1, size->height / kPatch, size->width / kPatch}, .size = *size};
}

Result<std::vector<uint8_t>> read_picture(const nibbler::Media& media, const Plan& plan) {
    const size_t source = static_cast<size_t>(media.width) * static_cast<size_t>(media.height) * 3;
    std::vector<uint8_t> rgb;
    size_t wrong = 0;
    const int64_t first = 0;
    const auto r = media.read({&first, 1}, [&](std::span<const uint8_t> pixels) {
        if (pixels.size() != source) {
            wrong = pixels.size();
            return;
        }
        rgb.resize(static_cast<size_t>(plan.size.width) * static_cast<size_t>(plan.size.height) * 3);
        detail::resize_rgb(pixels.data(), media.width, media.height, rgb.data(), plan.size.width, plan.size.height);
    });
    if (!r) return std::unexpected(r.error());
    if (wrong)
        return fail(Fault::broken, "the picture has {} bytes, not the {} of {} x {} pixels", wrong, source, media.width, media.height);
    if (rgb.empty()) return fail("it could not be decoded");
    return rgb;
}

}  // namespace qwen4_amd::media

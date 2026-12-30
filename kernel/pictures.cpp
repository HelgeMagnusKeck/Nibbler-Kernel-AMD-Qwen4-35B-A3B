// pictures.cpp - reading pictures, and the cache of what was read (pictures.h).
#include "kernel/pictures.h"

#include <chrono>

namespace qwen4_amd {

namespace {

using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }
int64_t bytes_of(const std::vector<float>& rows) { return static_cast<int64_t>(rows.size() * sizeof(float)); }

}  // namespace

PictureReader::Rows PictureReader::find(uint64_t key) {
    std::lock_guard lock(mutex_);
    const auto it = at_.find(key);
    if (it == at_.end()) return nullptr;
    order_.splice(order_.begin(), order_, it->second);
    ++counts_.hits;
    return it->second->second;
}

void PictureReader::keep(uint64_t key, const Rows& rows) {
    std::lock_guard lock(mutex_);
    if (bytes_of(*rows) > most_ || at_.contains(key)) return;
    order_.emplace_front(key, rows);
    at_[key] = order_.begin();
    counts_.bytes += bytes_of(*rows);
    while (counts_.bytes > most_) {
        counts_.bytes -= bytes_of(*order_.back().second);
        at_.erase(order_.back().first);
        order_.pop_back();
    }
}

Result<> PictureReader::prepare(QwenPrompt& prompt, bool cache) {
    for (size_t i = 0; i < prompt.pictures.size(); ++i) {
        Picture& to = prompt.pictures[i];
        const PromptPicture& from = prompt.media[i];
        if (cache && (to.rows = find(to.content))) continue;
        const auto t0 = Clock::now();
        const auto rgb = media::read_picture(*from.source, from.plan);
        if (!rgb) return fail_with(from.name, rgb.error());
        const double decode_ms = ms_since(t0);
        Result<std::vector<float>> rows = fail(Fault::busy, "the engine has stopped: send the request again");
        double encode_ms = 0;
        const auto encode = [&] {
            const auto t1 = Clock::now();
            rows = encoder_->encode(*rgb, from.plan);
            encode_ms = ms_since(t1);
        };
        {
            std::lock_guard one(encoding_);
            // Another request may have had the same picture read meanwhile.
            if (cache && (to.rows = find(to.content))) continue;
            if (encoder_->on_card()) engine_.run(encode);
            else encode();
        }
        if (!rows) return fail_with(from.name, rows.error());
        to.rows = std::make_shared<const std::vector<float>>(std::move(*rows));
        if (cache) keep(to.content, to.rows);
        std::lock_guard lock(mutex_);
        ++counts_.encoded, counts_.tokens += static_cast<uint64_t>(to.tokens());
        counts_.decode_ms += decode_ms, counts_.encode_ms += encode_ms;
    }
    std::lock_guard lock(mutex_);
    counts_.pictures += prompt.pictures.size();
    return {};
}

PictureCounts PictureReader::counts() const {
    std::lock_guard lock(mutex_);
    return counts_;
}

}  // namespace qwen4_amd

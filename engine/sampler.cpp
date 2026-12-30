// sampler.cpp - choosing a token (sampler.h). A vocabulary is 248320 scores, so the passes over all of them are simple
// loops the compiler turns into vector code; what follows works on few candidates.
#include "engine/sampler.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace qwen4_amd {

namespace {

constexpr float kNever = -std::numeric_limits<float>::infinity();
constexpr size_t kBlock = 256;   // scores looked at together for "is one of them good enough"

float highest(std::span<const float> x) {
    float m = kNever;
    for (const float v : x) m = m > v ? m : v;
    return m;
}

// Every token that is not allowed gets a score nothing chooses. The tokens of `list` ascend.
void forbid(std::span<float> scores, const Allowed& allowed) {
    if (!allowed.bits.empty()) {
        for (size_t i = 0; i < scores.size(); ++i)
            if (!(allowed.bits[i >> 5] >> (i & 31) & 1)) scores[i] = kNever;
        return;
    }
    size_t from = 0;
    for (const int32_t id : allowed.list) {
        std::fill(scores.begin() + static_cast<ptrdiff_t>(from), scores.begin() + id, kNever);
        from = static_cast<size_t>(id) + 1;
    }
    std::fill(scores.begin() + static_cast<ptrdiff_t>(std::min(from, scores.size())), scores.end(), kNever);
}

}  // namespace

double drawn(uint64_t seed, uint64_t number) {
    uint64_t z = seed + 0x9E3779B97F4A7C15ull * (number + 1);   // splitmix64
    z = (z ^ z >> 30) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ z >> 27) * 0x94D049BB133111EBull;
    z ^= z >> 31;
    return static_cast<double>(z >> 11) * 0x1.0p-53;
}

Sampler::Sampler(int32_t vocab) : counts_(static_cast<size_t>(vocab), 0) {}

void Sampler::best(std::span<const float> scores, size_t count) {
    // A heap whose top is the worst of the best so far. Most blocks have nothing better, and one pass says so.
    const auto worse = [](const Candidate& a, const Candidate& b) { return a.score != b.score ? a.score > b.score : a.id < b.id; };
    candidates_.clear();
    for (size_t at = 0; at < scores.size(); at += kBlock) {
        const auto block = scores.subspan(at, std::min(kBlock, scores.size() - at));
        if (candidates_.size() == count && highest(block) <= candidates_.front().score) continue;
        for (size_t i = 0; i < block.size(); ++i) {
            if (block[i] == kNever) continue;
            const Candidate c{block[i], static_cast<int32_t>(at + i)};
            if (candidates_.size() < count) {
                candidates_.push_back(c);
                std::ranges::push_heap(candidates_, worse);
            } else if (c.score > candidates_.front().score) {
                std::ranges::pop_heap(candidates_, worse);
                candidates_.back() = c;
                std::ranges::push_heap(candidates_, worse);
            }
        }
    }
}

int32_t Sampler::choose(std::span<float> scores, const nibbler::Sampling& s, std::span<const int32_t> last, uint64_t number,
                        const Allowed& allowed) {
    if (s.repetition != 1.0f || s.presence != 0.0f || s.frequency != 0.0f) {
        const auto recent = last.last(std::min(last.size(), static_cast<size_t>(std::max(0, s.last_n))));
        const auto counted = [&](int32_t id) { return id >= 0 && static_cast<size_t>(id) < counts_.size(); };
        for (const int32_t id : recent)
            if (counted(id)) ++counts_[static_cast<size_t>(id)];
        for (const int32_t id : recent) {
            if (!counted(id)) continue;
            const auto i = static_cast<size_t>(id);
            if (counts_[i] == 0) continue;   // done at its first place
            float& x = scores[i];
            x = x > 0 ? x / s.repetition : x * s.repetition;
            x -= s.presence + s.frequency * static_cast<float>(counts_[i]);
            counts_[i] = 0;
        }
    }
    if (!allowed.all()) forbid(scores, allowed);

    const float top = highest(scores);
    if (top == kNever) return -1;
    if (s.temperature <= 0 || s.top_k == 1) return static_cast<int32_t>(std::ranges::find(scores, top) - scores.begin());

    // Without top-k everything counts. Candidates far below the best are left out while the ones that remain reach top-p.
    const double scale = 1.0 / static_cast<double>(s.temperature);
    const auto weight = [&](float x) { return std::exp((static_cast<double>(x) - static_cast<double>(top)) * scale); };
    double sum = 0;
    if (s.top_k > 0 && static_cast<size_t>(s.top_k) < scores.size()) {
        best(scores, static_cast<size_t>(s.top_k));
        for (const Candidate& c : candidates_) sum += weight(c.score);
    } else {
        const float far = top - 24 * s.temperature;
        candidates_.clear();
        for (size_t i = 0; i < scores.size(); ++i) {
            if (scores[i] == kNever) continue;
            sum += weight(scores[i]);
            if (scores[i] >= far) candidates_.push_back({scores[i], static_cast<int32_t>(i)});
        }
        double kept = 0;
        for (const Candidate& c : candidates_) kept += weight(c.score);
        if (kept < std::min(static_cast<double>(s.top_p), 1.0 - 1e-9) * sum) {
            candidates_.clear();
            for (size_t i = 0; i < scores.size(); ++i)
                if (scores[i] != kNever) candidates_.push_back({scores[i], static_cast<int32_t>(i)});
        }
    }
    std::ranges::sort(candidates_, [](const Candidate& a, const Candidate& b) { return a.score != b.score ? a.score > b.score : a.id < b.id; });

    // top-p: the fewest that reach it, the best first; min-p: a share of the best one's probability.
    const double enough = s.top_p >= 1 ? std::numeric_limits<double>::infinity() : static_cast<double>(s.top_p) * sum;
    double kept = 0;
    weights_.clear();
    for (const Candidate& c : candidates_) {
        const double w = weight(c.score);
        if (!weights_.empty() && (kept >= enough || w < static_cast<double>(s.min_p))) break;   // the best one's weight is 1
        weights_.push_back(w), kept += w;
    }
    double at = drawn(s.seed, number) * kept;
    for (size_t i = 0; i < weights_.size(); ++i)
        if ((at -= weights_[i]) < 0) return candidates_[i].id;
    return candidates_[weights_.size() - 1].id;
}

void Sampler::probabilities(std::span<const float> scores, int32_t count, std::vector<NibAlternative>& top) {
    const float most = highest(scores);
    double sum = 0;
    for (size_t at = 0; at < scores.size(); at += kBlock) {
        float part = 0;
        for (const float x : scores.subspan(at, std::min(kBlock, scores.size() - at))) part += std::exp(x - most);
        sum += static_cast<double>(part);
    }
    log_sum_ = most + static_cast<float>(std::log(sum));
    top.clear();
    if (count <= 0) return;
    best(scores, static_cast<size_t>(count));
    std::ranges::sort(candidates_, [](const Candidate& a, const Candidate& b) { return a.score != b.score ? a.score > b.score : a.id < b.id; });
    for (const Candidate& c : candidates_) top.push_back({c.id, c.score - log_sum_});
}

}  // namespace qwen4_amd

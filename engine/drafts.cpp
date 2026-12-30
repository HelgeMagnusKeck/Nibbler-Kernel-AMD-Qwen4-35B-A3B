// drafts.cpp - the choice of the next pass's drafts and of its size (drafts.h).
#include "engine/drafts.h"

#include <algorithm>

namespace qwen4_amd {

int Drafts::class_of(int32_t n) { return n <= 3 ? std::max(n, 1) - 1 : n <= 5 ? 3 : n <= 8 ? 4 : n <= 15 ? 5 : 6; }

void Drafts::Count::add(double k, double r, double memory) {
    kept += k, refused += r;
    if (const double all = kept + refused; all > memory) kept *= memory / all, refused *= memory / all;
}

Drafts::Choice Drafts::choose(int32_t match, int32_t copies, int32_t steps, int32_t size, double ms) const {
    Choice best;
    double most = best.tokens / ms;
    double tokens = 1, reached = 1;
    for (int32_t n = 1; n <= std::min({steps, size - 1, kMostPass - 1}); ++n) {
        reached *= steps_[static_cast<size_t>(n) - 1].rate(), tokens += reached;
        const double more = kDraftPassMs * (n - 1);   // the first one comes with the round's own pass
        if (tokens / (ms + more) > most) most = tokens / (ms + more), best = {false, n, tokens, more};
    }
    if (match <= 0) return best;
    const int32_t n = std::min(copies, size - 1);     // they cost nothing, so as many as there is room for
    const double rate = copies_[static_cast<size_t>(class_of(match))].rate();
    tokens = reached = 1;
    for (int32_t i = 0; i < n; ++i) reached *= rate, tokens += reached;
    if (n > 0 && tokens / ms > most) best = {true, n, tokens, 0};
    return best;
}

void Drafts::learn(const Choice& choice, int32_t match, int32_t offered, int32_t kept, bool refused) {
    if (choice.copy) {
        copies_[static_cast<size_t>(class_of(match))].add(kept, refused, 64);
        return;
    }
    for (int32_t i = 0; i < std::min(offered, kMostPass - 1); ++i) {
        if (i > kept || (i == kept && !refused)) break;
        steps_[static_cast<size_t>(i)].add(i < kept, i == kept, 40);
    }
    // Of a step nobody has tried for a while the count moves slowly to a little worse than the step before it; otherwise a
    // bad stretch would end it for good.
    if (offered == 0) steps_[0].kept += 0.01 * (4 - steps_[0].kept), steps_[0].refused += 0.01 * (2 - steps_[0].refused);
    for (size_t i = static_cast<size_t>(std::max(offered, 1)); i < steps_.size(); ++i) {
        const double likely = 0.95 * steps_[i - 1].rate();
        steps_[i].kept += 0.02 * (6 * likely - steps_[i].kept), steps_[i].refused += 0.02 * (6 * (1 - likely) - steps_[i].refused);
    }
}

int32_t PassSize::choose(std::span<const Round> rounds, int32_t least, bool anew) {
    const auto of = [&](int32_t size) { return rounds[static_cast<size_t>(size - least)]; };
    const auto last = least + static_cast<int32_t>(rounds.size()) - 1;
    int32_t best = least;
    if (anew || size_ < least || size_ > last) {
        for (int32_t k = least; k <= last; ++k)
            if (of(k).per_token() < of(best).per_token()) best = k;
    } else {
        for (int32_t k = least; k <= last; ++k) {
            double& lost = lost_[static_cast<size_t>(k)];
            lost = std::max(0.0, lost + (of(size_).per_token() - of(k).per_token()) * of(size_).tokens);
            if (lost > lost_[static_cast<size_t>(best)]) best = k;
        }
        if (lost_[static_cast<size_t>(best)] < kNewGraphMs) return size_;
    }
    lost_ = {};
    return size_ = best;
}

}  // namespace qwen4_amd

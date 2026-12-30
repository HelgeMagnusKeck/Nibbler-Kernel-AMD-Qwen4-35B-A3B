// lookup.cpp - finding what the reply may be copying (lookup.h).
#include "engine/lookup.h"

#include <algorithm>

namespace qwen4_amd {

void PromptLookup::clear() {
    seq_.clear();
    prev_.clear();
    side_.clear();
    side_prev_.clear();
    side_ends_.clear();
    views_begin_ = copies_end_ = 0;
    behind_side_.clear();
    last_.clear();
}

void PromptLookup::set_side(std::span<const int32_t> side, std::span<const int32_t> copies,
                            std::span<const int32_t> views) {
    // one array: the copies' pieces, the views', then the prediction (newest, so it wins ties), kPieceEnd between
    side_.clear();
    side_ends_.clear();
    behind_side_.clear();
    if (!copies.empty()) {
        side_.assign(copies.begin(), copies.end());
        side_.push_back(kPieceEnd);
    }
    views_begin_ = static_cast<int32_t>(side_.size());
    if (!views.empty()) {
        side_.insert(side_.end(), views.begin(), views.end());
        side_.push_back(kPieceEnd);
    }
    copies_end_ = static_cast<int32_t>(side_.size());
    side_.insert(side_.end(), side.begin(), side.end());
    side_prev_.resize(side_.size());
    for (size_t k = 0; k < side_.size(); ++k) {
        if (side_[k] == kPieceEnd) {
            side_prev_[k] = -1;
            side_ends_.push_back(static_cast<int32_t>(k));
            continue;
        }
        const auto it = last_.find(side_[k]);
        side_prev_[k] = it == last_.end() ? -1 : it->second;
        if (side_prev_[k] >= 0) behind_side_.emplace(side_[k], side_prev_[k]);   // the token's first side place
        last_[side_[k]] = -2 - static_cast<int32_t>(k);
    }
    side_ends_.push_back(static_cast<int32_t>(side_.size()));
}

void PromptLookup::push(int32_t token) {
    const auto it = last_.find(token);
    prev_.push_back(it == last_.end() ? -1 : it->second);
    last_[token] = static_cast<int32_t>(seq_.size());
    seq_.push_back(token);
}

void PromptLookup::push(std::span<const int32_t> tokens) {
    for (int32_t t : tokens) push(t);
}

PromptLookup::Match PromptLookup::find() const {
    Match best;
    Match view;   // the longest match in the views: taken only when longer than best (lookup.h set_side)
    const int n = static_cast<int>(seq_.size());
    if (n < 1) return best;
    const int32_t* s = seq_.data();
    const int32_t* side = side_.data();
    int tries = 0, side_tries = 0;
    for (int32_t p = prev_[static_cast<size_t>(n) - 1]; p != -1 && tries < kMaxTries;) {
        int len = 1;   // the token at p equals s[n - 1]
        if (p < -1 && side_tries == kMaxTries) {   // the side's tries are used up: on to the prompt's places
            const auto it = behind_side_.find(s[n - 1]);
            p = it == behind_side_.end() ? -1 : it->second;
            continue;
        }
        if (p >= 0) {
            ++tries;
            const int j = p;
            while (len < kMaxMatch && j - len >= 0 && s[j - len] == s[n - 1 - len]) ++len;
            if (len > best.length) {
                best = {len, j + 1, n - 1 - j, false};
                if (len == kMaxMatch) break;
            }
            p = prev_[static_cast<size_t>(j)];
        } else {   // a place in the side text: the match stays inside its piece (a kPieceEnd never equals a token),
                   // and a piece's last token proposes nothing
            ++side_tries;
            const int k = -2 - p;
            while (len < kMaxMatch && k - len >= 0 && n - 1 - len >= 0 && side[k - len] == s[n - 1 - len]) ++len;
            const bool in_view = k >= views_begin_ && k < copies_end_;
            Match& to = in_view ? view : best;
            if (len > to.length) {
                const int end = *std::upper_bound(side_ends_.begin(), side_ends_.end(), k);
                if (k + 1 < end) {
                    to = {len, k + 1, end - 1 - k, true, k < copies_end_};
                    if (len == kMaxMatch && !in_view) break;   // a full view match still loses a tie: walk on
                }
            }
            p = side_prev_[static_cast<size_t>(k)];
        }
    }
    return view.length > best.length ? view : best;
}

}  // namespace qwen4_amd

// conversations.cpp - finding, cutting, copying and moving conversations (conversations.h).
#include "engine/conversations.h"

#include <algorithm>
#include <climits>

namespace qwen4_amd {

namespace {

constexpr int32_t kWorthParking = 1024;   // shorter ones are read again in less time than it takes to think about it
constexpr llama_state_seq_flags kState = LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY;

int32_t common(std::span<const int32_t> a, std::span<const int32_t> b) {
    return static_cast<int32_t>(std::ranges::mismatch(a, b).in1 - a.begin());
}

}  // namespace

Reuse reusable(const Conversation& c, std::string_view salt, std::span<const int32_t> tokens, int32_t limit) {
    if (c.tokens.empty() || c.salt != salt) return {};
    const int32_t same = common(c.tokens, tokens);
    if (same == std::ssize(c.tokens) && same <= limit) return {same, nullptr};
    Reuse best;
    for (const Snapshot& s : c.snapshots)
        if (s.tokens <= std::min(same, limit) && s.tokens > best.tokens) best = {s.tokens, &s};
    return best;
}

Conversations::Conversations(Loaded& model, int32_t slots, int32_t snapshots, int64_t ram)
    : m_(model), most_(snapshots), ram_(ram), slots_(static_cast<size_t>(slots)) {}

Conversations::Place Conversations::enter(std::span<const int32_t> free, std::string_view salt, std::span<const int32_t> tokens,
                                          std::span<const Picture> pictures, bool cache) {
    // The last token of a prompt is always read: the reply's first one comes out of it.
    const auto limit = static_cast<int32_t>(tokens.size()) - 1;
    int32_t slot = -1;
    Reuse best;
    std::optional<Conversation> back;   // one without a slot that knows much more of the request
    if (cache) {
        ++counts_.lookups;
        for (const int32_t s : free)
            if (const Reuse r = reusable(in(s), salt, tokens, limit); r.tokens > best.tokens) best = r, slot = s;
        auto found = parked_.end();
        int32_t most = best.tokens + kWorthParking / 2;
        for (auto it = parked_.begin(); it != parked_.end(); ++it)
            if (const Reuse r = reusable(*it, salt, tokens, limit); r.tokens > most) most = r.tokens, found = it;
        if (found != parked_.end()) back = std::move(*found), parked_.erase(found), slot = -1;
    }
    if (slot < 0) {   // an empty slot, else the one nobody has used for the longest time
        slot = *std::ranges::min_element(free, {}, [&](int32_t s) { return in(s).tokens.empty() ? 0 : in(s).used; });
        best = {};
    }
    // What the slot has and this request does not go on with: worth keeping when it is more than what is shared.
    const auto had = static_cast<int32_t>(in(slot).tokens.size());
    if (ram_ > 0 && had >= kWorthParking && had - best.tokens > best.tokens) {
        const int32_t shared = best.tokens;
        const bool parked = park(slot, shared > 0);
        if (parked && shared > 0) best = reusable(in(slot), salt, tokens, limit);
    }
    if (back && unpark(std::move(*back), slot)) best = reusable(in(slot), salt, tokens, limit);
    if (best.tokens > 0) {
        ++counts_.hits, counts_.tokens_reused += best.tokens;
        go_back(slot, best);
    } else {
        counts_.evictions += !in(slot).tokens.empty();
        forget(slot);
    }
    Conversation& c = in(slot);
    c.salt = salt, c.used = ++clock_;
    c.pictures.clear();
    for (const Picture& p : pictures)
        if (p.end() <= best.tokens) c.pictures.push_back({p.at, p.gh, p.gw, p.content, nullptr});
    return {slot, best.tokens};
}

void Conversations::cut(int32_t slot, int32_t tokens) {
    const Conversation& c = in(slot);
    const llama_pos from = tokens > 0 ? time_of(c.pictures, tokens) : -1;
    llama_memory_seq_rm(llama_get_memory(m_.target.get()), slot, from, -1);
    if (m_.draft) llama_memory_seq_rm(llama_get_memory(m_.draft.get()), slot, from, -1);
}

void Conversations::go_back(int32_t slot, const Reuse& to) {
    Conversation& c = in(slot);
    if (to.snapshot) {
        const Snapshot& s = *to.snapshot;
        llama_state_seq_set_data_ext(m_.target.get(), s.state.data.get(), s.bytes, slot, kState);
        c.hidden = s.hidden;
    }
    cut(slot, to.tokens);
    const int32_t n = to.tokens;
    std::erase_if(c.snapshots, [&](const Snapshot& s) { return s.tokens > n; });
    c.tokens.resize(static_cast<size_t>(n));
}

void Conversations::forget(int32_t slot) {
    cut(slot, 0);
    in(slot) = {};
}

void Conversations::remember(int32_t slot) {
    if (most_ < 1) return;
    Conversation& c = in(slot);
    Snapshot s;
    if (snapshots() >= most_)
        if (auto old = drop_one(&c)) s = std::move(*old);   // its memory is used again
    s.tokens = static_cast<int32_t>(c.tokens.size());
    s.bytes = llama_state_seq_get_size_ext(m_.target.get(), slot, kState);
    s.state.resize(s.bytes);
    s.bytes = llama_state_seq_get_data_ext(m_.target.get(), s.state.data.get(), s.bytes, slot, kState);
    s.hidden = c.hidden;
    if (s.bytes == 0) return;
    ++counts_.snapshots_taken;
    c.snapshots.push_back(std::move(s));
}

// The snapshot that is missed least: of the conversation nobody has used for the longest time, the one with the shortest
// way from the one before it to the one behind it. The current conversation keeps its first and its last two, if others
// have any.
std::optional<Snapshot> Conversations::drop_one(const Conversation* current) {
    Conversation* from = nullptr;
    const auto look = [&](Conversation& c) {
        if (c.snapshots.empty() || (&c == current && c.snapshots.size() <= 3)) return;
        if (!from || c.used < from->used) from = &c;
    };
    for (Conversation& c : parked_) look(c);
    for (Conversation& c : slots_) look(c);
    if (!from)
        for (Conversation& c : slots_)
            if (!c.snapshots.empty() && (!from || c.used < from->used)) from = &c;
    if (!from) return std::nullopt;
    auto& all = from->snapshots;
    size_t least = 0;
    int32_t way = INT_MAX;
    const size_t first = all.size() > 3 ? 1 : 0, last = all.size() > 3 ? all.size() - 2 : all.size();
    for (size_t i = first; i < last; ++i) {
        const int32_t before = i > 0 ? all[i - 1].tokens : 0;
        const int32_t behind = i + 1 < all.size() ? all[i + 1].tokens : static_cast<int32_t>(from->tokens.size());
        if (behind - before < way) way = behind - before, least = i;
    }
    Snapshot s = std::move(all[least]);
    all.erase(all.begin() + static_cast<ptrdiff_t>(least));
    ++counts_.snapshots_dropped;
    return s;
}

bool Conversations::park(int32_t slot, bool stay) {
    Conversation& c = in(slot);
    llama_context* const contexts[] = {m_.target.get(), m_.draft.get()};
    size_t bytes[2] = {};
    for (size_t i = 0; i < 2; ++i)
        if (contexts[i]) bytes[i] = llama_state_seq_get_size_ext(contexts[i], slot, LLAMA_STATE_SEQ_FLAGS_NONE);
    const auto all = static_cast<int64_t>(bytes[0] + bytes[1]);
    if (all > ram_) return false;
    while (!parked_.empty() && parked_bytes() + all > ram_) parked_.pop_back(), ++counts_.evictions;
    Conversation copy{.salt = c.salt, .tokens = c.tokens, .pictures = c.pictures, .snapshots = {}, .hidden = c.hidden, .used = c.used,
                      .model_state = {}, .draft_state = {}};
    Block* const to[] = {&copy.model_state, &copy.draft_state};
    for (size_t i = 0; i < 2; ++i) {
        if (!contexts[i]) continue;
        to[i]->resize(bytes[i]);
        if (llama_state_seq_get_data_ext(contexts[i], to[i]->data.get(), bytes[i], slot, LLAMA_STATE_SEQ_FLAGS_NONE) == 0) return false;
    }
    // The snapshots stay with the slot when the request goes on from one of them.
    if (!stay) copy.snapshots = std::move(c.snapshots), c.snapshots.clear();
    parked_.push_front(std::move(copy));
    ++counts_.parked;
    return true;
}

bool Conversations::unpark(Conversation&& from, int32_t slot) {
    forget(slot);
    llama_context* const contexts[] = {m_.target.get(), m_.draft.get()};
    const Block* const blocks[] = {&from.model_state, &from.draft_state};
    for (size_t i = 0; i < 2; ++i) {
        if (!contexts[i]) continue;
        if (llama_state_seq_set_data_ext(contexts[i], blocks[i]->data.get(), blocks[i]->size, slot, LLAMA_STATE_SEQ_FLAGS_NONE) == 0) {
            forget(slot);
            return false;
        }
    }
    in(slot) = std::move(from);
    in(slot).model_state = {}, in(slot).draft_state = {};
    ++counts_.returned;
    return true;
}

int32_t Conversations::kept() const {
    return static_cast<int32_t>(parked_.size()) +
           static_cast<int32_t>(std::ranges::count_if(slots_, [](const Conversation& c) { return !c.tokens.empty(); }));
}
int32_t Conversations::snapshots() const {
    size_t n = 0;
    for (const Conversation& c : slots_) n += c.snapshots.size();
    for (const Conversation& c : parked_) n += c.snapshots.size();
    return static_cast<int32_t>(n);
}
int64_t Conversations::parked_bytes() const {
    int64_t n = 0;
    for (const Conversation& c : parked_) n += static_cast<int64_t>(c.parked_bytes());
    return n;
}

}  // namespace qwen4_amd

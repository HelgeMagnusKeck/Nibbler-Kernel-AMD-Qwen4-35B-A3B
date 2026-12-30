// conversations.h - what the engine remembers of the conversations it has read: the tokens in a slot, and points in them
// from which it can go on. Attention can be cut at any token, but the recurrent layers know only their present state, so
// such a point is a copy of that state in the system's memory. A conversation that loses its slot can move there as a
// whole.
#pragma once

#include <list>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "engine/loaded.h"
#include "engine/places.h"

namespace qwen4_amd {

struct Block {   // memory that is not set to zero first, which would take longer than the copy
    std::unique_ptr<uint8_t[]> data;
    size_t size = 0;
    void resize(size_t n) {
        if (n > size) data = std::make_unique_for_overwrite<uint8_t[]>(n), size = n;
    }
};

// A point to go on from: behind the first `tokens` tokens.
struct Snapshot {
    int32_t tokens = 0;
    size_t bytes = 0;
    Block state;
    std::vector<float> hidden;   // the last of these tokens' hidden state, for the draft layer
};

struct Conversation {
    std::string salt;                   // it is shared only with requests that have the same
    std::vector<int32_t> tokens;        // what is in the slot, pictures as keys (places.h)
    std::vector<Picture> pictures;      // of these tokens; without their rows
    std::vector<Snapshot> snapshots;    // ascending
    std::vector<float> hidden;          // the last token's hidden state
    uint64_t used = 0;                  // when, on the engine's clock of requests
    Block model_state, draft_state;     // everything, for a conversation without a slot
    size_t parked_bytes() const { return model_state.size + draft_state.size; }
};

// Where a request for `tokens` can go on in a conversation: behind so many tokens, at its end or at a snapshot.
struct Reuse {
    int32_t tokens = 0;
    const Snapshot* snapshot = nullptr;   // null: at the end of what is there
};
// At most `limit` tokens. The pointer is good until the conversation changes.
Reuse reusable(const Conversation& c, std::string_view salt, std::span<const int32_t> tokens, int32_t limit);

struct CacheCounts {
    int64_t lookups = 0, hits = 0, tokens_reused = 0, evictions = 0;
    int64_t snapshots_taken = 0, snapshots_dropped = 0, parked = 0, returned = 0;
};

class Conversations {
public:
    // `snapshots`: at most so many, of all conversations together. `ram`: bytes for conversations without a slot.
    Conversations(Loaded& model, int32_t slots, int32_t snapshots, int64_t ram);

    // The slot in `free` in which the request has the least to read, with everything set up to go on: the slot holds the
    // first `tokens` of the request's tokens, and nothing else.
    struct Place {
        int32_t slot = -1, tokens = 0;
    };
    Place enter(std::span<const int32_t> free, std::string_view salt, std::span<const int32_t> tokens,
                std::span<const Picture> pictures, bool cache);

    Conversation& in(int32_t slot) { return slots_[static_cast<size_t>(slot)]; }
    // Remembers the slot's state as it is now.
    void remember(int32_t slot);
    // The slot is empty again.
    void forget(int32_t slot);

    int32_t kept() const;                 // conversations, with and without a slot
    int32_t snapshots() const;
    int64_t parked_bytes() const;
    const CacheCounts& counts() const { return counts_; }

private:
    void cut(int32_t slot, int32_t tokens);   // both contexts forget what is behind
    void go_back(int32_t slot, const Reuse& to);
    // Copies the slot's conversation to the system's memory. `stay`: the slot goes on with its snapshots.
    bool park(int32_t slot, bool stay);
    bool unpark(Conversation&& from, int32_t slot);
    std::optional<Snapshot> drop_one(const Conversation* current);

    Loaded& m_;
    int32_t most_;
    int64_t ram_;
    std::vector<Conversation> slots_;
    std::list<Conversation> parked_;      // the latest first
    uint64_t clock_ = 0;
    CacheCounts counts_;
};

}  // namespace qwen4_amd

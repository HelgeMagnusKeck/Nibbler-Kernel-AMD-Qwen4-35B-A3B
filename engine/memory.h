// memory.h - what a start takes of the card's memory, before it happens: from the headers of the model's files and from
// what llama.cpp allocates for given settings. tests/engine/sizes.cpp holds it against llama.cpp's own numbers.
#pragma once

#include <cstdint>

#include "engine/settings.h"
#include "names.h"

namespace qwen4_amd {

// In bytes. What the picture encoder takes is in it, unless it runs on the processor.
struct Need {
    uint64_t weights = 0;      // on the card
    uint64_t state = 0;        // of all slots, whatever their context: the recurrent state, the last hidden states
    uint64_t per_token = 0;    // what one token of context takes, in one slot
    uint64_t work = 0;         // room to compute in; it grows with the context too
    uint64_t pictures = 0;     // the picture encoder, with room for the largest picture
    uint64_t mapped = 0;       // the system's memory the card can reach, and the experts that stay there
    uint64_t ram = 0;          // the system's memory besides: tables the processor reads from the mapped file
    int32_t context = 0;       // for so many tokens
    uint64_t conversations(int32_t slots) const { return per_token * static_cast<uint64_t>(context) * static_cast<uint64_t>(slots); }
    uint64_t card(int32_t slots) const { return weights + state + conversations(slots) + work + pictures; }
};

inline constexpr int32_t kLeastContext = 4096;
inline constexpr int32_t kUsualContext = 262144;      // the most the kernel takes by itself
inline constexpr int32_t kRoomyContext = 65536;       // for less than this it reads pictures on the processor
inline constexpr uint64_t kSpare = 192ull << 20;      // left free on the card: other programs' windows grow, too

// What the picture encoder computes in, for pictures of up to so many pixels.
uint64_t picture_work(int64_t max_pixels);
// What Vulkan's driver takes of the card besides llama.cpp's buffers, once everything has run.
uint64_t driver_work(int32_t step);
// What llama.cpp's Vulkan backend allocates for itself while it reads a prompt, once the prompt fills the context. No dry
// run shows it: the buffers grow with every pass.
uint64_t reading_work(const Settings& settings, int32_t context);

class Memory {
public:
    // Reads the headers.
    static Result<Memory> of(const Settings& settings);
    // What the settings need with this context.
    Need need(int32_t context) const;
    // The largest context that fits into so many bytes of the card's memory, a multiple of 1024; 0: not even the least.
    int32_t largest(uint64_t card) const;

private:
    Settings s_;
    uint64_t weights_ = 0, largest_ = 0, experts_ = 0, tables_ = 0, pictures_ = 0;   // largest_: one tensor on the card
};

}  // namespace qwen4_amd

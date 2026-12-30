// gpu.h - the AMD graphics card: which one it is, how its memory is used, and the start of Vulkan on it. What the card is
// and how full it is comes from the Linux driver's files, so a plan can ask without touching the card.
#pragma once

#include <string>

#include "ggml-backend.h"
#include "names.h"
#include "sdk/api/kernel.h"

namespace qwen4_amd::gpu {

// The kernel's GPUs for the interface (Kernel::gpu).
extern const nibbler::Gpu kAmd;

struct Card {
    std::string pci;              // "0000:0c:00.0"
    std::string arch;             // "gfx1030"
    int32_t units = 0;            // compute units
    bool shares_memory = false;   // built into the processor
};
// The computer's AMD card; with several, the one with the most memory.
Result<Card> card();

// In bytes, by all programs.
struct CardMemory {
    uint64_t total = 0, used = 0;                  // the card's own
    uint64_t borrowed_total = 0, borrowed_used = 0;   // the system's that the card may use, slowly
    uint64_t ram_free = 0;                         // the system's
};
Result<CardMemory> memory(const Card& card);

// What this process has of the card's memory, and of the system's for the card.
struct Own {
    uint64_t card = 0, borrowed = 0;
};
Own own(const Card& card);

// The driver takes a few tenths of a second to give a closed model's memory back, and the next model would find the card
// full. Made before the closing, wait() behind it: returns when what this process has given up is free, or after 2 s.
class Closing {
public:
    Closing();
    void wait() const;

private:
    uint64_t used_ = 0, own_ = 0;
};

// The card for llama.cpp. Null before kAmd.start().
ggml_backend_dev_t device();

}  // namespace qwen4_amd::gpu

// settings.h - what one start of the engine is made of: the files, the sizes, and where the parts of the model go. The
// options (kernel/settings.h) become this, and the plan (model/memory.h) and the engine read it.
#pragma once

#include <cstdint>

#include "model/files.h"

namespace qwen4_amd {

// The precision of a conversation's keys and values.
enum class Precision : int32_t { q4, q8, f16 };

// Where the picture encoder runs.
enum class Pictures : int32_t { off, gpu, cpu };

struct Settings {
    model::Files files;
    int32_t context = 0;             // tokens one conversation may have; 0: as many as fit
    int32_t slots = 1;               // requests that run at once
    Precision precision = Precision::q4;
    int32_t cpu_layers = 0;          // layers, from the first on, whose experts stay in the system's memory
    int32_t draft = 5;               // tokens the draft layer proposes per round, at most 7; 0: none
    int32_t copy = 7;                // tokens a round may copy from the conversation, at most 7; 0: none
    int32_t chunk = 1024;            // tokens of a prompt read between two looks at the queue
    int32_t step = 512;              // of these, what the GPU takes in one go
    int32_t draft_step = 256;        // the same for the draft layer: its work memory grows with it as fast as the model's
    int32_t snapshots = 16;          // points conversations can go on from
    int64_t ram_cache = 0;           // bytes of system memory for conversations that have lost their slot
    Pictures pictures = Pictures::gpu;
    bool pictures_open = false;      // nobody has said where they are read: the processor does it where the context needs the room
    int64_t max_pixels = 0;          // larger pictures are made smaller
    int64_t picture_cache = 0;       // bytes of system memory for pictures already read
    int32_t threads = 0;             // of the processor, for what stays there; 0: one per core

    // How many tokens a round can take back, which is the longest draft.
    int32_t longest_draft() const { return draft > copy ? draft : copy; }
    bool drafts() const { return draft > 0 && files.draft_layer; }
};

}  // namespace qwen4_amd

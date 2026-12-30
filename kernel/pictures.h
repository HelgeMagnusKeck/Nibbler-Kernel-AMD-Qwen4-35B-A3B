// pictures.h - a prompt's pictures on the engine's side: decoded, brought to their size and run through the picture encoder
// before the request is submitted. What the encoder made is kept in the system's memory for the next request of the
// conversation, which sends its pictures again.
#pragma once

#include <list>
#include <memory>
#include <mutex>
#include <unordered_map>

#include "engine/engine.h"
#include "kernel/front.h"
#include "vision/encoder.h"

namespace qwen4_amd {

struct PictureCounts {
    uint64_t pictures = 0, hits = 0, encoded = 0, tokens = 0;
    double decode_ms = 0, encode_ms = 0;
    int64_t bytes = 0;        // in the cache
};

class PictureReader {
public:
    // On the card the encoder runs on the engine's thread, between its rounds; on the processor beside them.
    PictureReader(std::unique_ptr<vision::Encoder> encoder, Rounds& engine, int64_t cache_bytes)
        : encoder_(std::move(encoder)), engine_(engine), most_(cache_bytes) {}

    // Gives every picture of the prompt its rows. Any thread; waits for the encoder.
    Result<> prepare(QwenPrompt& prompt, bool cache);
    PictureCounts counts() const;

private:
    using Rows = std::shared_ptr<const std::vector<float>>;
    Rows find(uint64_t key);
    void keep(uint64_t key, const Rows& rows);

    std::unique_ptr<vision::Encoder> encoder_;
    Rounds& engine_;
    const int64_t most_;
    std::mutex encoding_;                          // one picture at a time
    mutable std::mutex mutex_;
    std::list<std::pair<uint64_t, Rows>> order_;   // the latest first
    std::unordered_map<uint64_t, std::list<std::pair<uint64_t, Rows>>::iterator> at_;
    PictureCounts counts_;
};

}  // namespace qwen4_amd

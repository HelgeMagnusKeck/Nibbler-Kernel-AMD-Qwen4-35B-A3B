// encoder.h - the picture encoder: from a picture's pixels to the rows the model reads at its tokens. Used by one thread;
// when it runs on the card, by the engine's.
#pragma once

#include <memory>
#include <vector>

#include "engine/loaded.h"
#include "media/media.h"
#include "names.h"

struct mtmd_context;

namespace qwen4_amd::vision {

inline constexpr int32_t kRowWidth = 2048;   // values per token

class Encoder {
public:
    // Reads the encoder's file. `model`: its loaded model.
    static Result<std::unique_ptr<Encoder>> open(const Settings& settings, const llama_model* model, ggml_backend_dev_t device);
    ~Encoder();
    Encoder(const Encoder&) = delete;
    Encoder& operator=(const Encoder&) = delete;

    // `rgb`: the picture at the plan's size (media::read_picture). One row per token of the plan, row by row.
    Result<std::vector<float>> encode(const std::vector<uint8_t>& rgb, const media::Plan& plan);

    bool on_card() const { return on_card_; }

private:
    Encoder() = default;
    mtmd_context* context_ = nullptr;
    bool on_card_ = false;
};

}  // namespace qwen4_amd::vision

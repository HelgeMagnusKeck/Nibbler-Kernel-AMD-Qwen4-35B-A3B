// engine.h - the engine for the server: engine/ and the picture encoder behind the interface's Engine.
#pragma once

#include <memory>

#include "engine/settings.h"
#include "ggml-backend.h"
#include "sdk/api/kernel.h"

namespace qwen4_amd {

// What this engine can do itself, besides pictures: those it can read when the encoder is loaded.
inline constexpr nibbler::Abilities kAbilities = {
    .ends_thinking = true, .grammar = true, .logprobs = true, .one_call = true, .tools = true, .turns = true};

Result<std::unique_ptr<nibbler::Engine>> open_engine(const Settings& settings, const nibbler::Front& front, ggml_backend_dev_t device,
                                                     nibbler::Turns* turns);

}  // namespace qwen4_amd

// settings.h - this kernel's options (what --help lists), and the engine's settings made from them.
#pragma once

#include "engine/settings.h"
#include "sdk/api/kernel.h"

namespace qwen4_amd {

std::span<const nibbler::Option> options();

// The engine's settings for one start. The context is 0 when the user leaves it to the kernel. Fails with a sentence when
// a value is out of its range or a file is missing.
Result<Settings> settings(const nibbler::Start& start);

}  // namespace qwen4_amd

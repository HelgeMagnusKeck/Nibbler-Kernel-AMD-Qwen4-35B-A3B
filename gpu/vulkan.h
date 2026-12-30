// vulkan.h - Vulkan's library, which comes with the driver and may be missing: loaded when it is first needed, so that the
// kernel file loads everywhere and can say what is missing.
#pragma once

namespace qwen4_amd::gpu {

// Loads the library if it has not been. False: the computer has none.
bool has_vulkan();

}  // namespace qwen4_amd::gpu

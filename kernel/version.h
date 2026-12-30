// version.h - the kernel's version. The commit comes from the build.
#pragma once

#include <string_view>

namespace qwen4_amd {

inline constexpr std::string_view kVersion = "0.1.0";
#ifdef QWEN4_AMD_COMMIT
inline constexpr std::string_view kCommit = QWEN4_AMD_COMMIT;
#else
inline constexpr std::string_view kCommit = "unknown";
#endif

}  // namespace qwen4_amd

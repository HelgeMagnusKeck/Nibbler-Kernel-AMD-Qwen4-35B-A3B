// names.h - the names of Nibbler's SDK as this kernel's code uses them.
#pragma once

#include "sdk/api/result.h"

namespace nibbler::json {}

namespace qwen4_amd {
namespace json = nibbler::json;
using nibbler::Error;
using nibbler::fail;
using nibbler::fail_with;
using nibbler::Fault;
using nibbler::Result;
}  // namespace qwen4_amd

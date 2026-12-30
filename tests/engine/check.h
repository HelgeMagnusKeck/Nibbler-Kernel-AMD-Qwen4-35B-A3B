// check.h - counts what a test has checked and prints what failed.
#pragma once

#include <cstdio>
#include <string_view>

inline int g_checks = 0, g_failed = 0;

inline bool check(bool ok, std::string_view what) {
    ++g_checks;
    if (!ok) ++g_failed, std::printf("FAILED %.*s\n", static_cast<int>(what.size()), what.data());
    return ok;
}

inline int result(const char* name) {
    std::printf("%s: %d checks, %d failed\n%s\n", name, g_checks, g_failed, g_failed ? "FAILED" : "PASS");
    return g_failed ? 1 : 0;
}

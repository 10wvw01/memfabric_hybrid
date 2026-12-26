#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>

inline bool ReadWaitWindows(uint32_t& windows)
{
    const char* value = std::getenv("MF_FUSED_WAIT_WINDOWS");
    windows = 64;
    if (value == nullptr) return true;
    char* end = nullptr;
    const long parsed = std::strtol(value, &end, 10);
    if (*end != '\0' || parsed < 1 || parsed > 256) {
        std::fprintf(stderr, "ERROR: MF_FUSED_WAIT_WINDOWS must be in [1, 256], got %s\n", value);
        return false;
    }
    windows = static_cast<uint32_t>(parsed);
    return true;
}

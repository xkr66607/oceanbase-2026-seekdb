#pragma once

#include <cstdint>
#include <cstring>

namespace mvd {

// Binary16 normals and signed zero are the shared lossless subset used by
// the snapshot and the journal. No rounding is permitted on this path.
inline bool encode_half(float x, std::uint16_t& result) {
    std::uint32_t bits;
    std::memcpy(&bits, &x, sizeof bits);
    const auto sign = static_cast<std::uint16_t>((bits >> 16) & 0x8000);
    if ((bits & 0x7fffffffU) == 0) {
        result = sign;
        return true;
    }
    const auto exponent = (bits >> 23) & 255;
    if (exponent < 113 || exponent > 142 || (bits & 8191) != 0) return false;
    result = static_cast<std::uint16_t>(sign | ((exponent - 112) << 10) | ((bits >> 13) & 1023));
    return true;
}

inline float decode_half(const char* data) {
    const auto h = static_cast<unsigned char>(data[0])
        | (static_cast<unsigned>(static_cast<unsigned char>(data[1])) << 8);
    const auto exponent = (h >> 10) & 31;
    const std::uint32_t bits = ((h & 0x8000U) << 16)
        | (exponent ? ((exponent + 112) << 23) | ((h & 1023U) << 13) : 0U);
    float value;
    std::memcpy(&value, &bits, sizeof value);
    return value;
}

} // namespace mvd

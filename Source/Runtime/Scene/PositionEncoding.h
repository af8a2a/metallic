#pragma once

#include <array>
#include <cmath>
#include <cstdint>
#include <span>

namespace metallic::scene {

// Offline validation codec. Seam-connected quantized coordinates share
// an exponent and coordinate space. Literal seams retain full precision.
// The integer origin only changes storage, never the quantization grid.
struct PositionGrid
{
    int32_t origin[3] = {};
    int32_t exponent  = -16;
};
struct PackedPosition64
{
    uint32_t low  = 0;
    uint32_t high = 0;  // Bit 63 is reserved and must be zero.
};
static_assert(sizeof(PositionGrid) == 16);
static_assert(sizeof(PackedPosition64) == 8);
inline constexpr int32_t  kPositionGridIntegerLimit = 1 << 24;
inline constexpr uint32_t kPositionLocalMask        = (1u << 21) - 1u;

inline bool quantizePositionCoordinate(float value, int32_t exponent, int32_t& result)
{
    // Bound exponent and integer conversion explicitly; no NaN/overflow cast.
    if(!std::isfinite(value) || exponent < -30 || exponent > 30) {
        return false;
    }
    const double rounded = std::floor(std::ldexp(double(value), -exponent) + 0.5);
    if(rounded < -double(kPositionGridIntegerLimit) || rounded > double(kPositionGridIntegerLimit)) {
        return false;
    }
    result = static_cast<int32_t>(rounded);
    return true;
}

inline bool makePositionGrid(std::span<const std::array<float, 3>> positions, int32_t exponent, PositionGrid& output)
{
    if(positions.empty()) {
        return false;
    }
    PositionGrid grid{{kPositionGridIntegerLimit, kPositionGridIntegerLimit, kPositionGridIntegerLimit}, exponent};
    int32_t      maximum[3]{-kPositionGridIntegerLimit, -kPositionGridIntegerLimit, -kPositionGridIntegerLimit};
    for(const auto& position : positions) {
        for(uint32_t axis = 0; axis < 3; ++axis) {
            int32_t q;
            if(!quantizePositionCoordinate(position[axis], exponent, q)) {
                return false;
            }
            if(q < grid.origin[axis]) {
                grid.origin[axis] = q;
            }
            if(q > maximum[axis]) {
                maximum[axis] = q;
            }
        }
    }
    for(uint32_t axis = 0; axis < 3; ++axis) {
        if(int64_t(maximum[axis]) - grid.origin[axis] > kPositionLocalMask) {
            return false;
        }
    }
    output = grid;
    return true;
}

inline bool packPosition64(const std::array<float, 3>& position, const PositionGrid& grid, PackedPosition64& output)
{
    uint32_t local[3];
    for(uint32_t axis = 0; axis < 3; ++axis) {
        if(grid.origin[axis] < -kPositionGridIntegerLimit || grid.origin[axis] > kPositionGridIntegerLimit) {
            return false;
        }
        int32_t q;
        if(!quantizePositionCoordinate(position[axis], grid.exponent, q)) {
            return false;
        }
        const int64_t delta = int64_t(q) - grid.origin[axis];
        if(delta < 0 || delta > kPositionLocalMask) {
            return false;
        }
        local[axis] = static_cast<uint32_t>(delta);
    }
    output = {local[0] | (local[1] << 21), (local[1] >> 11) | (local[2] << 10)};
    return true;
}

inline bool unpackPosition64(PackedPosition64 packed, const PositionGrid& grid, std::array<float, 3>& output)
{
    if((packed.high & 0x80000000u) || grid.exponent < -30 || grid.exponent > 30) {
        return false;
    }
    const uint32_t local[3]{packed.low & kPositionLocalMask, ((packed.low >> 21) | (packed.high << 11)) & kPositionLocalMask,
                            (packed.high >> 10) & kPositionLocalMask};
    std::array<float, 3> decoded;
    for(uint32_t axis = 0; axis < 3; ++axis) {
        if(grid.origin[axis] < -kPositionGridIntegerLimit || grid.origin[axis] > kPositionGridIntegerLimit) {
            return false;
        }
        const int64_t q = int64_t(grid.origin[axis]) + local[axis];
        if(q < -kPositionGridIntegerLimit || q > kPositionGridIntegerLimit) {
            return false;
        }
        // Integers through 2^24 and the power-of-two scale are exactly FP32.
        decoded[axis] = std::ldexp(static_cast<float>(q), grid.exponent);
    }
    output = decoded;
    return true;
}

inline double positionGridErrorBound(int32_t exponent)
{
    return std::sqrt(3.0) * std::ldexp(0.5, exponent);
}

}  // namespace metallic::scene

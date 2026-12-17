#ifndef METALLIC_LUMEN_CARD_UPDATE_INTEROP
#define METALLIC_LUMEN_CARD_UPDATE_INTEROP

#ifdef __cplusplus
#include <cstdint>
namespace metallic::render {
#define METALLIC_CARD_UPDATE_FLAG inline constexpr uint32_t
#else
namespace Metallic.Lumen {
#define METALLIC_CARD_UPDATE_FLAG public static const uint
#endif

// One word per fixed Surface Cache atlas slot, published each frame.
METALLIC_CARD_UPDATE_FLAG kLumenCardCaptured = 1u;
METALLIC_CARD_UPDATE_FLAG kLumenCardRelit = 2u;
METALLIC_CARD_UPDATE_FLAG kLumenCardResetLighting = 4u;
METALLIC_CARD_UPDATE_FLAG kLumenCardStochasticRelit = 8u;
METALLIC_CARD_UPDATE_FLAG kLumenCardResetStochasticLighting = 16u;

// Surface Cache scene buffer: the original four header words, range tag and count,
// then sorted (scene object, first slot, exclusive end slot) records, followed optionally
// by an O(1) direct objectId -> packed (first | (count << 16)) lookup table.
METALLIC_CARD_UPDATE_FLAG kLumenCardSceneHeaderWords = 4u;
METALLIC_CARD_UPDATE_FLAG kLumenCardSceneRangeTag = 0x53435231u;
METALLIC_CARD_UPDATE_FLAG kLumenCardSceneRangeCount = 5u;
METALLIC_CARD_UPDATE_FLAG kLumenCardSceneRangeBase = 6u;
METALLIC_CARD_UPDATE_FLAG kLumenCardSceneRangeStride = 3u;

METALLIC_CARD_UPDATE_FLAG kLumenCardSceneDirectTag = 0x53435232u;
METALLIC_CARD_UPDATE_FLAG kLumenCardSceneDirectHeaderWords = 4u;
METALLIC_CARD_UPDATE_FLAG kLumenCardSceneDirectObjectCountOffset = 1u;
METALLIC_CARD_UPDATE_FLAG kLumenCardSceneDirectAtlasWidthOffset = 2u;
METALLIC_CARD_UPDATE_FLAG kLumenCardSceneDirectAtlasHeightOffset = 3u;
METALLIC_CARD_UPDATE_FLAG kLumenCardSceneDirectMultiRangeBit = 0x80000000u;
METALLIC_CARD_UPDATE_FLAG kLumenCardSceneDirectDefaultCapacity = 4096u;
METALLIC_CARD_UPDATE_FLAG kLumenCardSceneDirectMaxCapacity = 65536u;

#undef METALLIC_CARD_UPDATE_FLAG
}
#endif

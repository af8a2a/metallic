implementing VisibilityBufferShading;

import GPUDriven;
using Metallic.GPUDriven;
import Core;
import MaterialTextureDecode;
using Metallic;
import Material;
using Metallic.Material;

import OpenPBR;
import OpenPBRClosure;
import OpenPBRTextureLUT;
import MaterialProgram;
using Metallic.OpenPBR;

static const uint kModeMeshlet = 0u;
static const uint kModePrimitive = 1u;
static const uint kModeLOD = 2u;
static const uint kModeShaded = 3u;
static const uint kModeBaseColor = 4u;
static const uint kEnvironmentModeProcedural = 0u;
static const uint kEnvironmentModeMap = 1u;
static const uint kEnvironmentModeDisabled = 2u;
static const float kPreviewEnvironmentIntensity = 1.0;
static const float kPreviewEnvironmentRotationRadians = 0.0;
static const uint kPreviewEnvironmentMode = kEnvironmentModeDisabled;
static const uint kPreviewEnvironmentVisible = 1u;
static const uint kStreamMaxMeshletVertices = 128u;
static const uint kStreamMaxMeshletTriangles = 128u;
static const uint kStreamPayloadHeaderBytes = 112u;
static const uint kStreamPayloadClusterBytes = 96u;
static const uint kStreamPayloadClusterWords = kStreamPayloadClusterBytes / 4u;
static const uint kStreamPayloadAttributePosition = 1u << 0u;
static const uint kStreamPayloadAttributeNormal = 1u << 1u;
static const uint kStreamPayloadAttributeTexcoord0 = 1u << 2u;
static const uint kStreamPayloadAttributeTangent = 1u << 4u;
static const uint kStreamPayloadFormatFloat32x2 = 1u;
static const uint kStreamPayloadFormatFloat32x4 = 2u;
static const uint kStreamPayloadFormatFloat32x3 = 4u;
static const uint kStreamInvalidDeviceOffset = 0xffffffffu;
static const uint kStreamStateResident = 2u;
static const uint kStreamStateLockedFallback = 3u;
static const uint kStreamPageStateMask = 0x00000007u;
static const uint kStreamPageDeviceOffsetMask = 0xfffffff8u;
static const float kPi = 3.14159265358979323846;

struct GPUDrivenStreamDeferredBindings
{
    uint pageBuffer;
    uint activeGroupBuffer;
    uint pageTableBuffer;
    uint activeHeaderBuffer;
    uint paramsBuffer;
    uint visibleClusterBuffer;
    uint visibleRecordBase;
    uint visibleRecordCapacity;
};

struct GPUDrivenDeferredSurface
{
    float3 worldPosition;
    float3 geometryNormal;
    float3 normal;
    float3 tangent;
    float2 texcoord;
    float tangentSign;
    uint materialIndex;
    uint primitiveIndex;
    uint lodLevel;
    uint lodGroupIndex;
};

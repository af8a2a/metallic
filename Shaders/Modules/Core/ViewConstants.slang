#language slang 2026
implementing ShaderCore;

namespace Metallic
{
public struct ViewCameraConstants
{
    public float4 eye;
    public float4 center;
    public float4 upProjection;
    public float4 viewport;
    public float4 clipOrtho; // near plane, far plane, orthographic height, fixed 1 for reversed Z.
};

public struct ViewCameraBasis
{
    public float4 forward;      // xyz = unit forward,      w = 1.0 / max(renderWidth, 1)
    public float4 rightHalfFov; // xyz = right * halfWidth, w = 1.0 / max(renderHeight, 1)
    public float4 upHalfFov;    // xyz = up * halfHeight,   w = orthographic ? 1.0 : 0.0
    public float4 projection;   // x = 1/(halfWidth*denomX), y = 1/(halfHeight^2), z = coneWidth, w = coneSpread
};

public struct ViewConstants
{
    public ViewCameraConstants current;
    public ViewCameraConstants previous;
    public float4 jitter;
    public uint4 frame;
    public float4 outputSize;
    public ViewCameraBasis currentBasis;
    public ViewCameraBasis previousBasis;
};
} // namespace Metallic

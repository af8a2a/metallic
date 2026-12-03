module SkyViewDispatch;

import Core;
import AtmosphereTypes;
using Metallic;

// Bin 0 is reserved for background/sky tiles; MaterialBin::count lives at byte offset 4.
// Emit zero workgroups when no visible background pixel exists in the frame.
[shader("compute")]
[numthreads(1, 1, 1)]
void skyViewDispatchMain(uniform SkyViewDispatchParams params)
{
    ByteAddressBuffer bins = resolveUniform(ResourceHandle<ByteAddressBuffer>(params.materialBins));
    RWByteAddressBuffer indirect = resolveUniform(ResourceHandle<RWByteAddressBuffer>(params.indirect));
    indirect.Store3(0u, bins.Load(4u) != 0u ? params.groups.xyz : uint3(0u));
}

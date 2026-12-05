#language slang 2026
module OpenPBRPathContinuation;

import Core;
import OpenPBRPathTracing;

#if !METALLIC_PT_SPLIT_PRIMARY || !METALLIC_PT_SINGLE_SAMPLE || SHARC_UPDATE
#error Primary continuation requires the split single-sample guide request.
#endif

#if METALLIC_TEXTURE_FEEDBACK_WAVE
[MaximallyReconverges]
#endif
[shader("compute")]
[numthreads(64, 1, 1)]
void openPbrPathContinuationMain(uint3 id : SV_DispatchThreadID)
{
    Metallic.OpenPBRPathTracing::dispatchOpenPbrPrimarySplitContinuation(id.x);
}

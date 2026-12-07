#language slang 2026
module OpenPBR;

#ifdef METALLIC_OPENPBR_CUSTOM_LAYERS
#if !METALLIC_OPENPBR_CUSTOM_LAYERS
#define OPENPBR_PRUNE_UNUSED_LAYERS_MODULE 1
#else
#define OPENPBR_PRUNE_UNUSED_LAYERS_MODULE 0
#endif
#elif defined(METALLIC_CUSTOM_MATERIALS) && !METALLIC_CUSTOM_MATERIALS
#define OPENPBR_PRUNE_UNUSED_LAYERS_MODULE 1
#else
#define OPENPBR_PRUNE_UNUSED_LAYERS_MODULE 0
#endif

__include "OpenPBR/Context.slang";
__include "OpenPBR/AggregateLobe.slang";
__include "OpenPBR/Api.slang";
__include "OpenPBR/Basis.slang";
__include "OpenPBR/BSDF.slang";
__include "OpenPBR/BSDFLobeType.slang";
#if !OPENPBR_PRUNE_UNUSED_LAYERS_MODULE
__include "OpenPBR/CoatingLobe.slang";
__include "OpenPBR/Complex.slang";
#endif
__include "OpenPBR/ComprehensiveMicrofacetLobe.slang";
__include "OpenPBR/ConstantReflectionCoefficient.slang";
__include "OpenPBR/Constants.slang";
__include "OpenPBR/DataConstants.slang";
__include "OpenPBR/DiffuseLobe.slang";
__include "OpenPBR/DiffuseSpecular.slang";
#if !OPENPBR_PRUNE_UNUSED_LAYERS_MODULE
__include "OpenPBR/DispersionUtils.slang";
__include "OpenPBR/FuzzLobe.slang";
#endif
__include "OpenPBR/GenericFlippedLobe.slang";
__include "OpenPBR/GenericMinimalMicrofacetLobe.slang";
__include "OpenPBR/HomogeneousVolume.slang";
__include "OpenPBR/IORReflectionCoefficient.slang";
__include "OpenPBR/LobeUtils.slang";
__include "OpenPBR/Math.slang";
__include "OpenPBR/MicrofacetMultipleScatteringData.slang";
__include "OpenPBR/MicrofacetMultipleScatteringLobes.slang";
__include "OpenPBR/ReflectionTransmissionCoefficient.slang";
__include "OpenPBR/ReflectionTransmissionCoefficientStructs.slang";
__include "OpenPBR/ResolvedInputs.slang";
__include "OpenPBR/Sampling.slang";
#if !OPENPBR_PRUNE_UNUSED_LAYERS_MODULE
__include "OpenPBR/ThinFilmIridescenceUtils.slang";
#endif
__include "OpenPBR/ThinWallDiffuseTransmissionLobe.slang";
__include "OpenPBR/ThinWallSpecularTransmissionLobe.slang";
__include "OpenPBR/VNDFMicrofacetDistribution.slang";
__include "OpenPBR/VolumeUtils.slang";

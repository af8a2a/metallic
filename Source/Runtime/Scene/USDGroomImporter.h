#pragma once

#include "Runtime/Scene/StrandAsset.h"

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace metallic::scene {

struct UsdGroomImportOptions {
    std::filesystem::path materialRoot = PROJECT_SOURCE_DIR "/Asset";
    std::vector<std::string> defaultMaterials = {"asset://Materials/Examples/ChestnutFiber.material"};
    float defaultRadius = 0.002f;
    float defaultOpacity = 0.85f;
    // Subdivisions per cubic curve span (for catmullRom / bspline / bezier UsdGeomBasisCurves).
    uint32_t cubicSubdivisionsPerSegment = 4u;
    // Guide ratio used when no explicit groom_guide primvar / guide prim is authored in the USD stage.
    float autoGuideRatio = 0.05f;
    bool generateGuidesIfMissing = true;
    // When true, binds imported render strands and guides to the scalp UsdGeomMesh if present.
    bool bindToScalpMesh = true;
    // Optional explicit prim path for the scalp mesh (e.g. "/Head/ScalpMesh"); empty picks first UsdGeomMesh.
    std::string scalpMeshPrimPath;
};

struct UsdGroomImportResult {
    StrandAsset asset;
    uint32_t importedCurveCount = 0;
    uint32_t importedGuideCount = 0;
    uint32_t importedScalpTriangles = 0;
    bool usedNativeOpenUsd = false;
    std::string warning;
};

bool isUsdGroomPath(const std::filesystem::path& path);

// Imports UsdGeomBasisCurves (and optional scalp UsdGeomMesh) into a validated StrandAsset (.mgrm v2 ready).
// Uses External/OpenUSD when METALLIC_HAS_OPENUSD=1 (.usd/.usda/.usdc/.usdz), and includes a standards-compliant
// built-in .usda BasisCurves/Mesh parser when OpenUSD binary libraries are disabled in the build.
bool importUsdGroom(
    const std::filesystem::path& usdPath,
    const UsdGroomImportOptions& options,
    UsdGroomImportResult& outResult,
    std::string& error);

} // namespace metallic::scene

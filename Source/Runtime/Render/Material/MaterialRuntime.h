#pragma once

#include "Runtime/Render/Material/SceneMaterialData.h"
#include "Runtime/Render/Material/MaterialValueProgram.h"
#include "Runtime/Render/GAPI/RHI.h"
#include "Runtime/Material/MaterialFeatures.h"
#include "Runtime/Scene/Scene.h"

#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace metallic::render {

// Optional allocation policy for material edits (e.g. budget refusal). Null uses
// Device::createBuffer. Failures leave the published generation untouched.
using MaterialBufferAllocator = Result<std::unique_ptr<Buffer>> (*)(Device&, const BufferDesc&);

enum class MaterialDomain : uint32_t { Surface, Fiber };
enum class MaterialEvaluationTarget : uint32_t { SurfaceRayHit, RayHitWithFiber, VisibilityBuffer, StrandVisibility };
// Stable shader IDs. CPU input normalization accepts zero; GPU publications
// always carry an explicit ID so shader models need no parameter inference.
enum class MaterialProgramId : uint32_t { OpenPBRComposite = 1, RTXCRChiang = 2, SingleSlab = 3, DualSlab = 4, RTXCRFarField = 5 };
enum class MaterialParameterType : uint32_t { Float4, Texture, Float, UInt, UInt4 };

struct MaterialParameterSchema
{
    std::string_view id;
    MaterialParameterType type;
    uint32_t offset;
    uint32_t size;
};

struct MaterialSchema
{
    uint64_t abi;
    uint32_t byteSize;
    uint32_t alignment;
    std::span<const MaterialParameterSchema> parameters;
};

struct MaterialCapabilities
{
    bool rayHit;
    bool visibilityBuffer;
    bool externalLayer;
    bool exactStandalonePdf;
};

struct MaterialDefinition
{
    MaterialProgramId id;
    std::string_view name;
    MaterialDomain domain;
    uint32_t implementationRevision;
    MaterialCapabilities capabilities;
    std::string_view approximations;
};

// Executable identity contains no instance index, parameter value or texture
// handle. Registration keys leave compiler-dependent components at zero.
struct MaterialProgramKey
{
    uint64_t definitionHash = 0;
    uint64_t irHash = 0;
    uint64_t specializationSignature = 0;
    MaterialDomain domain = MaterialDomain::Surface;
    uint64_t qualityProfile = 0;
    uint64_t targetCapabilities = 0;
    bool operator==(const MaterialProgramKey&) const = default;
};

struct MaterialProgram
{
    const MaterialDefinition* definition;
    const MaterialSchema* schema;
    // Built-in registration identity. MaterialExecutable fills the compilation
    // signature and IR identity; SlangCompiler still owns the disk SPIR-V cache.
    MaterialProgramKey key;
};

struct MaterialInstance
{
    const MaterialProgram* program;
    uint32_t parameterIndex;
};

// Version of the scene upload transport, independent of shader model types.
inline constexpr uint64_t kSceneMaterialABI = 0x4d41544c00000002ull;

std::span<const MaterialProgram> builtinMaterialPrograms();
const MaterialProgram* findMaterialProgram(MaterialProgramId id);
// Authoring definition implementation -> shared existing program. Defaults,
// resource URIs and instance overrides never add shader variants.
const MaterialProgram* findMaterialProgram(std::string_view implementation);
// Resolve an authored CPU input record before its explicit ID is published.
MaterialProgramId sceneMaterialProgramId(const SceneMaterialData& parameters);

// Strict layout validation precedes allocation/copy. Destination defaults are
// always supplied by its definition; incompatible or absent values keep them.
bool validateMaterialSchema(const MaterialSchema& schema, std::string& diagnostics);
bool migrateMaterialParameters(const MaterialSchema& source, std::span<const std::byte> values,
    const MaterialSchema& destination, std::span<const std::byte> defaults,
    std::vector<std::byte>& migrated, std::string& diagnostics);

// Immutable, source-index-preserving CPU snapshot paired with one GPU upload.
// Publication is performed by ScenePathTraceResources only after upload succeeds.
// Recording and scene updates follow the existing frame-boundary coordinator.
class MaterialGeneration final
{
public:
    static std::shared_ptr<const MaterialGeneration> create(
        std::span<const SceneMaterialData> parameters,
        uint64_t sourceRevision,
        std::string& diagnostics,
        std::span<const scene::RenderMaterial> authored = {});
    // Lower an authored/versioned parameter layout to the built-in execution ABI.
    // Layout changes preserve semantic IDs/types; defaults belong to the model.
    static std::shared_ptr<const MaterialGeneration> create(
        const MaterialSchema& source, std::span<const std::byte> parameters,
        uint64_t sourceRevision, std::string& diagnostics);

    uint64_t serial() const { return serial_; }
    // Stable while successive parameter uploads select the same compiled bins.
    uint64_t classificationSerial() const { return classificationSerial_; }
    uint64_t sourceRevision() const { return sourceRevision_; }
    std::span<const MaterialInstance> instances() const { return instances_; }
    std::span<const SceneMaterialData> parameters() const { return parameters_; }
    std::span<const material::MaterialFeatureResolution> features() const { return features_; }
    uint32_t programCount() const { return programCount_; }
    std::shared_ptr<const MaterialGeneration> withUpdatedParameters(
        std::span<const SceneMaterialData> parameters, uint64_t sourceRevision,
        std::span<const scene::RenderMaterial> authored) const;
    bool supports(MaterialEvaluationTarget target, std::string& diagnostics) const;

private:
    uint64_t serial_ = 0;
    uint64_t classificationSerial_ = 0;
    uint64_t sourceRevision_ = 0;
    uint32_t programCount_ = 0;
    std::vector<MaterialInstance> instances_;
    std::vector<SceneMaterialData> parameters_;
    std::vector<material::MaterialFeatureResolution> features_;
};

// One publication owns both the immutable CPU identity and its GPU parameters.
// Retain this object through the existing frame completion, never just its raw
// buffer pointer. Textures retain their own immutable descriptor snapshots.
class MaterialBindingGeneration final
{
public:
    MaterialBindingGeneration(std::shared_ptr<const MaterialGeneration> generation, std::unique_ptr<Buffer> buffer,
        std::shared_ptr<const MaterialValueProgramSet> values = {}, std::shared_ptr<Buffer> valueBuffer = {});
    const std::shared_ptr<const MaterialGeneration>& generation() const { return generation_; }
    Buffer* buffer() const { return buffer_.get(); }
    const std::shared_ptr<const MaterialValueProgramSet>& values() const { return values_; }
    Buffer* valueBuffer() const { return valueBuffer_.get(); }
    const std::shared_ptr<Buffer>& valueBufferOwner() const { return valueBuffer_; }
    // Derived once from this exact immutable GPU publication, including custom programs.
    bool strictlyOpaqueShadows() const { return strictlyOpaqueShadows_; }
    bool hasFiberMaterials() const { return hasFiberMaterials_; }
    bool strictlyOpaqueSurface() const { return strictlyOpaqueSurface_; }
    bool hasAlphaCoverage() const { return hasAlphaCoverage_; }
private:
    std::shared_ptr<const MaterialGeneration> generation_;
    std::unique_ptr<Buffer> buffer_;
    std::shared_ptr<const MaterialValueProgramSet> values_;
    std::shared_ptr<Buffer> valueBuffer_;
    bool strictlyOpaqueShadows_ = false;
    bool hasFiberMaterials_ = false;
    bool strictlyOpaqueSurface_ = false;
    bool hasAlphaCoverage_ = true;
};

} // namespace metallic::render

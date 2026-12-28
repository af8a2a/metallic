#include "Editor/EditorApplicationInternal.h"
#include "Runtime/Render/RenderGraph/RenderGraphRealtimeGI.h"
#include "Runtime/Render/Subsystem/GPUSceneSubsystem.h"
#include "imnodes.h"
#include "imgui_internal.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iterator>
#include <unordered_map>

namespace metallic {

using namespace editor_app_detail;

namespace editor_app_detail {

std::string makeUniqueNodeName(const render::RenderGraph& graph, const std::string& type)
{
    std::string base = type;
    constexpr const char* suffix = "Pass";
    if (base.size() > std::strlen(suffix) &&
        base.compare(base.size() - std::strlen(suffix), std::strlen(suffix), suffix) == 0) {
        base.resize(base.size() - std::strlen(suffix));
    }
    if (base.empty()) {
        base = "Pass";
    }

    std::string name = base;
    uint32_t index = 1;
    while (graph.findNode(name) != nullptr) {
        name = base + std::to_string(++index);
    }
    return name;
}

render::RenderGraphProperties defaultPropertiesForPass(const std::string& type)
{
    if (type == "ClearColorPass") {
        return render::RenderGraphProperties{
            {"color", {0.04f, 0.06f, 0.09f, 1.0f}},
        };
    }
    if (type == "BunnyWireframePass") {
        return render::RenderGraphProperties{
            {"path", "Asset/StandfordBunny/scene.gltf"},
            {"camera", {
                {"projection", "perspective"},
                {"fovDegrees", 60.0f},
                {"znear", 0.1f},
                {"zfar", 10000.0f},
                {"eye", {-0.0168404f, 0.110154f, 0.22f}},
                {"center", {-0.0168404f, 0.110154f, -0.00153695f}},
                {"up", {0.0f, 1.0f, 0.0f}},
            }},
        };
    }
    if (type == "SceneRayQueryVisualizationPass") {
        return render::RenderGraphProperties{
            {"path", "Asset/StandfordBunny/scene.gltf"},
            {"granularity", "instance"},
            {"camera", {
                {"projection", "perspective"},
                {"fovDegrees", 60.0f},
                {"znear", 0.1f},
                {"zfar", 10000.0f},
                {"eye", {-0.0168404f, 0.110154f, 0.22f}},
                {"center", {-0.0168404f, 0.110154f, -0.00153695f}},
                {"up", {0.0f, 1.0f, 0.0f}},
            }},
        };
    }
    if (type == "SceneMaterialVisualizationPass") {
        return render::RenderGraphProperties{
            {"path", "Asset/ABeautifulGame/glTF/ABeautifulGame.gltf"},
            {"mode", "material"},
            {"camera", {
                {"projection", "perspective"},
                {"fovDegrees", 45.0f},
                {"znear", 0.001f},
                {"zfar", 10000.0f},
                {"eye", {0.0f, 0.42f, 1.15f}},
                {"center", {0.0f, 0.075f, 0.0f}},
                {"up", {0.0f, 1.0f, 0.0f}},
            }},
        };
    }
    if (type == "VisibilityBufferPass") {
        return render::RenderGraphProperties{
            {"path", "Asset/SuperSponza/NewSponza_Main_glTF_003.gltf"},
            {"visualization", "meshlet"},
            {"camera", {
                {"projection", "perspective"},
                {"fovDegrees", 60.0f},
                {"znear", 0.1f},
                {"zfar", 10000.0f},
                {"eye", {0.0f, 2.0f, 8.0f}},
                {"center", {0.0f, 1.0f, 0.0f}},
                {"up", {0.0f, 1.0f, 0.0f}},
            }},
        };
    }
    if (type == "GPUDrivenStreamAssetPass") {
        return render::RenderGraphProperties{
            {"path", "Asset/SuperSponza/NewSponza_Main_glTF_003.gltf"},
            {"autoBuildStreamAsset", false},
            {"enableGpuLodSelection", true},
            {"selectedLodLevel", 0},
            {"maxResidentPages", 4096},
            {"maxPageUploadsPerFrame", 64},
            {"pageLoadConcurrency", 2},
            {"maxPageLoadsInFlight", 128},
            {"maxActiveGroups", 262144},
            {"maxTraversalWorkers", 1024},
            {"maxTraversalWorkItems", 1048576},
            {"debugColorMode", "page"},
            {"camera", {
                {"projection", "perspective"},
                {"fovDegrees", 60.0f},
                {"znear", 0.1f},
                {"zfar", 10000.0f},
                {"eye", {0.0f, 2.0f, 8.0f}},
                {"center", {0.0f, 1.0f, 0.0f}},
                {"up", {0.0f, 1.0f, 0.0f}},
            }},
        };
    }
    if (type == "SceneRealtimeLightingPass") {
        return render::RenderGraphProperties{
            {"path", "Asset/meet_mat.glb"},
            {"camera", {{"eye", {0.0f, 0.25f, 3.0f}}, {"center", {0.0f, 0.15f, 0.0f}},
                {"up", {0.0f, 1.0f, 0.0f}}, {"fovDegrees", 50.0f}}},
        };
    }
    if (type == "ScenePathTracePass") {
        return render::RenderGraphProperties{
            {"path", "Asset/ABeautifulGame/glTF/ABeautifulGame.gltf"},
            {"bsdf", "openpbr"},
            {"maxDepth", 12},
            {"samples", 1},
            {"accumulate", true},
            {"camera", {
                {"projection", "perspective"},
                {"fovDegrees", 45.0f},
                {"znear", 0.001f},
                {"zfar", 10000.0f},
                {"eye", {0.0f, 0.42f, 1.15f}},
                {"center", {0.0f, 0.075f, 0.0f}},
                {"up", {0.0f, 1.0f, 0.0f}},
            }},
        };
    }
    if (type == "NRDDenoisePass") {
        return render::RenderGraphProperties{
            {"denoiser", "REBLUR"},
            {"enableValidation", true},
            {"relaxHistoryLength", 30},
            {"relaxFastHistoryLength", 6},
            {"relaxAtrousIterations", 5},
            {"relaxDiffusePrepassRadius", 30.0f},
            {"relaxSpecularPrepassRadius", 50.0f},
            {"relaxMinHitDistanceWeight", 0.1f},
            {"relaxAntiFirefly", true},
            {"resetSerial", 0},
            {"camera", {
                {"projection", "perspective"},
                {"fovDegrees", 50.0f},
                {"znear", 0.001f},
                {"zfar", 10000.0f},
                {"eye", {0.0f, 0.25f, 3.0f}},
                {"center", {0.0f, 0.15f, 0.0f}},
                {"up", {0.0f, 1.0f, 0.0f}},
            }},
        };
    }
    if (type == "RTXDICompositePass") {
        return render::RenderGraphProperties{{"exposure", 1.0f}};
    }
    return render::RenderGraphProperties::object();
}


bool isMarkedRenderGraphOutput(const render::RenderGraph& graph, std::string_view fullName)
{
    for (const render::RenderGraphOutput& output : graph.outputs()) {
        if (render::makeRenderGraphFieldName(output.passName, output.fieldName) == fullName) {
            return true;
        }
    }
    return false;
}


render::RenderGraphNode* findRenderGraphNodeForOutput(
    render::RenderGraph& graph,
    std::string_view outputName)
{
    std::string passName;
    std::string fieldName;
    if (!render::splitRenderGraphFieldName(outputName, passName, fieldName)) {
        return nullptr;
    }
    return graph.findNode(passName);
}


ImU32 colorForPassType(const std::string& type)
{
    uint32_t hash = 2166136261u;
    for (const char c : type) {
        hash ^= static_cast<uint8_t>(c);
        hash *= 16777619u;
    }

    const float hue = static_cast<float>(hash % 360u) / 360.0f;
    float r = 0.0f;
    float g = 0.0f;
    float b = 0.0f;
    ImGui::ColorConvertHSVtoRGB(hue, 0.72f, 0.78f, r, g, b);
    return ImGui::GetColorU32(ImVec4(r, g, b, 1.0f));
}

const char* renderGraphFieldVisibilityName(render::RenderGraphFieldVisibility visibility)
{
    return visibility == render::RenderGraphFieldVisibility::Input ? "Input" : "Output";
}

const char* renderGraphResourceTypeName(render::RenderGraphResourceType type)
{
    switch (type) {
    case render::RenderGraphResourceType::Texture2D:
        return "Texture2D";
    case render::RenderGraphResourceType::Buffer:
        return "Buffer";
    case render::RenderGraphResourceType::AccelerationStructure:
        return "AccelerationStructure";
    }

    return "Unknown";
}

const char* renderGraphResourceAccessName(render::RenderGraphResourceAccess access)
{
    switch (access) {
    case render::RenderGraphResourceAccess::None:
        return "None";
    case render::RenderGraphResourceAccess::TextureSampleRead:
        return "SampleRead";
    case render::RenderGraphResourceAccess::TextureSampleReadGeneral:
        return "SampleReadGeneral";
    case render::RenderGraphResourceAccess::TextureColorWrite:
        return "ColorWrite";
    case render::RenderGraphResourceAccess::TextureDepthStencilWrite:
        return "DepthStencilWrite";
    case render::RenderGraphResourceAccess::TextureTransferRead:
        return "TransferRead";
    case render::RenderGraphResourceAccess::TextureTransferWrite:
        return "TransferWrite";
    case render::RenderGraphResourceAccess::TextureStorageRead:
        return "StorageRead";
    case render::RenderGraphResourceAccess::TextureStorageWrite:
        return "StorageWrite";
    case render::RenderGraphResourceAccess::TextureStorageReadWrite:
        return "StorageReadWrite";
    case render::RenderGraphResourceAccess::BufferShaderRead:
        return "ShaderRead";
    case render::RenderGraphResourceAccess::BufferStorageRead:
        return "StorageRead";
    case render::RenderGraphResourceAccess::BufferStorageWrite:
        return "StorageWrite";
    case render::RenderGraphResourceAccess::BufferStorageReadWrite:
        return "StorageReadWrite";
    case render::RenderGraphResourceAccess::BufferTransferRead:
        return "TransferRead";
    case render::RenderGraphResourceAccess::BufferTransferWrite:
        return "TransferWrite";
    case render::RenderGraphResourceAccess::BufferConstantRead:
        return "ConstantRead";
    case render::RenderGraphResourceAccess::BufferIndirectRead:
        return "IndirectRead";
    case render::RenderGraphResourceAccess::AccelerationStructureBuildRead:
        return "ASBuildRead";
    case render::RenderGraphResourceAccess::AccelerationStructureBuildWrite:
        return "ASBuildWrite";
    case render::RenderGraphResourceAccess::AccelerationStructureBuildReadWrite:
        return "ASBuildReadWrite";
    case render::RenderGraphResourceAccess::AccelerationStructureShaderRead:
        return "ASShaderRead";
    case render::RenderGraphResourceAccess::BufferAccelerationStructureBuildRead:
        return "ASBuildInputRead";
    case render::RenderGraphResourceAccess::BufferAccelerationStructureScratchReadWrite:
        return "ASScratchReadWrite";
    }

    return "Unknown";
}

const char* renderGraphBindlessAccessName(render::RenderGraphBindlessAccess access)
{
    switch (access) {
    case render::RenderGraphBindlessAccess::None:
        return "None";
    case render::RenderGraphBindlessAccess::SampledImage:
        return "SampledImage";
    case render::RenderGraphBindlessAccess::Buffer:
        return "Buffer";
    }

    return "Unknown";
}

const char* renderGraphFormatName(render::Format format)
{
    switch (format) {
    case render::Format::Unknown:
        return "Unknown";
    case render::Format::R8Unorm:
        return "R8Unorm";
    case render::Format::R8Snorm:
        return "R8Snorm";
    case render::Format::R8Uint:
        return "R8Uint";
    case render::Format::R8Sint:
        return "R8Sint";
    case render::Format::RG8Unorm:
        return "RG8Unorm";
    case render::Format::RG8Snorm:
        return "RG8Snorm";
    case render::Format::RG8Uint:
        return "RG8Uint";
    case render::Format::RG8Sint:
        return "RG8Sint";
    case render::Format::BGRA8Unorm:
        return "BGRA8Unorm";
    case render::Format::BGRA8sRGB:
        return "BGRA8sRGB";
    case render::Format::RGBA8Unorm:
        return "RGBA8Unorm";
    case render::Format::RGBA8Snorm:
        return "RGBA8Snorm";
    case render::Format::RGBA8sRGB:
        return "RGBA8sRGB";
    case render::Format::RGBA8Uint:
        return "RGBA8Uint";
    case render::Format::RGBA8Sint:
        return "RGBA8Sint";
    case render::Format::R16Unorm:
        return "R16Unorm";
    case render::Format::R16Snorm:
        return "R16Snorm";
    case render::Format::R16Uint:
        return "R16Uint";
    case render::Format::R16Sint:
        return "R16Sint";
    case render::Format::R16Sfloat:
        return "R16Sfloat";
    case render::Format::RG16Unorm:
        return "RG16Unorm";
    case render::Format::RG16Snorm:
        return "RG16Snorm";
    case render::Format::RG16Uint:
        return "RG16Uint";
    case render::Format::RG16Sint:
        return "RG16Sint";
    case render::Format::RG16Sfloat:
        return "RG16Sfloat";
    case render::Format::RGBA16Unorm:
        return "RGBA16Unorm";
    case render::Format::RGBA16Snorm:
        return "RGBA16Snorm";
    case render::Format::RGBA16Uint:
        return "RGBA16Uint";
    case render::Format::RGBA16Sint:
        return "RGBA16Sint";
    case render::Format::RGBA16Sfloat:
        return "RGBA16Sfloat";
    case render::Format::R32Uint:
        return "R32Uint";
    case render::Format::R32Sint:
        return "R32Sint";
    case render::Format::R32Sfloat:
        return "R32Sfloat";
    case render::Format::RG32Uint:
        return "RG32Uint";
    case render::Format::RG32Sint:
        return "RG32Sint";
    case render::Format::RG32Sfloat:
        return "RG32Sfloat";
    case render::Format::RGB32Uint:
        return "RGB32Uint";
    case render::Format::RGB32Sint:
        return "RGB32Sint";
    case render::Format::RGB32Sfloat:
        return "RGB32Sfloat";
    case render::Format::RGBA32Uint:
        return "RGBA32Uint";
    case render::Format::RGBA32Sint:
        return "RGBA32Sint";
    case render::Format::RGBA32Sfloat:
        return "RGBA32Sfloat";
    case render::Format::A2B10G10R10UnormPack32:
        return "A2B10G10R10UnormPack32";
    case render::Format::A2R10G10B10UintPack32:
        return "A2R10G10B10UintPack32";
    case render::Format::B10G11R11UfloatPack32:
        return "B10G11R11UfloatPack32";
    case render::Format::E5B9G9R9UfloatPack32:
        return "E5B9G9R9UfloatPack32";
    case render::Format::D32Sfloat:
        return "D32Sfloat";
    }

    return "Unknown";
}

std::string renderGraphFieldTag(const render::RenderGraphField& field)
{
    std::string tag = "[";
    tag += field.resourceType == render::RenderGraphResourceType::Texture2D &&
        field.textureType == render::TextureType::Texture3D ? "Texture3D" : renderGraphResourceTypeName(field.resourceType);
    tag += "/";
    tag += renderGraphResourceAccessName(field.access);
    if (field.bindlessAccess != render::RenderGraphBindlessAccess::None) {
        tag += "/";
        tag += renderGraphBindlessAccessName(field.bindlessAccess);
    }
    if (field.optional) {
        tag += "/Optional";
    }
    tag += "]";
    return tag;
}

void setRenderGraphFieldTooltip(const render::RenderGraphField& field)
{
    if (!ImGui::IsItemHovered()) {
        return;
    }

    std::string text = std::string(field.resourceType == render::RenderGraphResourceType::Texture2D &&
        field.textureType == render::TextureType::Texture3D ? "Texture3D" : renderGraphResourceTypeName(field.resourceType)) +
        " / " +
        renderGraphResourceAccessName(field.access);
    if (field.bindlessAccess != render::RenderGraphBindlessAccess::None) {
        text += "\nBindless: ";
        text += renderGraphBindlessAccessName(field.bindlessAccess);
    }
    if (field.resourceType == render::RenderGraphResourceType::Texture2D) {
        text += "\nFormat: ";
        text += renderGraphFormatName(field.format);
        if (field.textureType == render::TextureType::Texture3D) {
            text += "\nVolume: " + std::to_string(field.width) + " x " +
                std::to_string(field.height) + " x " + std::to_string(field.depth);
        }
    } else if (field.resourceType == render::RenderGraphResourceType::Buffer) {
        text += "\nSize: ";
        text += std::to_string(field.size);
        text += " bytes";
        if (field.structureStride > 0) {
            text += "\nStride: ";
            text += std::to_string(field.structureStride);
        }
    }
    if (field.optional) {
        text += "\nOptional";
    }
    if (!field.description.empty()) {
        text += "\n";
        text += field.description;
    }
    ImGui::SetTooltip("%s", text.c_str());
}


} // namespace editor_app_detail

void EditorApplication::addRenderGraphNode(std::string type, ImVec2 screenPosition)
{
    if (type.empty()) {
        return;
    }
    if (type == "FinalBlitPass" && !renderGraph_.presentationOutputName().empty()) {
        renderGraphStatus_ = "The graph already has a FinalBlit presentation output";
        return;
    }

    const std::string nodeName = makeUniqueNodeName(renderGraph_, type);
    render::RenderGraphProperties properties = defaultPropertiesForPass(type);
    const float fallbackOffset = static_cast<float>(renderGraph_.nodes().size()) * 34.0f * mainScale_;
    render::RenderGraphNode* node = renderGraph_.addNode(
        std::move(type),
        nodeName,
        std::move(properties),
        72.0f * mainScale_ + fallbackOffset,
        96.0f * mainScale_ + fallbackOffset);
    if (node == nullptr) {
        renderGraphStatus_ = "Failed to add render pass node";
        return;
    }

    if (screenPosition.x >= 0.0f && screenPosition.y >= 0.0f) {
        ImNodes::SetNodeScreenSpacePos(static_cast<int>(node->id), screenPosition);
        const ImVec2 gridPosition = ImNodes::GetNodeGridSpacePos(static_cast<int>(node->id));
        renderGraph_.setNodePosition(node->id, gridPosition.x, gridPosition.y);
    } else {
        graphEditorPositionsInitialized_ = false;
    }

    selectedGraphNodeId_ = static_cast<int>(node->id);
    selectedGraphLinkId_ = -1;
    if (node->type == "FinalBlitPass") {
        activePreviewOutput_ = renderGraph_.presentationOutputName();
        copyToBuffer(activePreviewOutput_, previewOutputBuffer_, sizeof(previewOutputBuffer_));
        copyToBuffer(activePreviewOutput_, graphOutputBuffer_, sizeof(graphOutputBuffer_));
    }
    viewportPreviewValid_ = false;
    renderGraphStatus_ = std::string("Added ") + node->name;
}

void EditorApplication::markRenderGraphOutput(std::string outputName)
{
    if (outputName.empty()) {
        return;
    }

    renderGraph_.clearOutputs();
    if (!renderGraph_.markOutput(outputName)) {
        renderGraphStatus_ = std::string("Invalid graph output '") + outputName + "'";
        return;
    }
    copyToBuffer(outputName, graphOutputBuffer_, sizeof(graphOutputBuffer_));
    viewportPreviewValid_ = false;
    renderGraphStatus_ = std::string("Graph output set to ") + outputName;
}

void EditorApplication::setActivePreviewOutput(std::string outputName)
{
    if (outputName.empty()) {
        return;
    }

    pendingVisibilityPreviewNodeId_ = 0;
    visibilityPreviewOutput_.clear();
    visibilityPreviewReturnOutput_.clear();
    activePreviewOutput_ = std::move(outputName);
    copyToBuffer(activePreviewOutput_, previewOutputBuffer_, sizeof(previewOutputBuffer_));
    if (graphExecutor_ != nullptr &&
        graphExecutor_->compiled() &&
        graphExecutor_->isExportedOutput(activePreviewOutput_) &&
        graphExecutor_->outputResource(activePreviewOutput_) != nullptr &&
        bindViewportPreviewOutput(activePreviewOutput_)) {
        viewportPreviewValid_ = true;
        viewportPreviewNeedsRender_ = true;
    } else {
        destroyViewportDescriptor();
        viewportPreviewValid_ = false;
        viewportPreviewNeedsRender_ = true;
    }
    renderGraphStatus_ = std::string("Preview output set to ") + activePreviewOutput_;
}

bool EditorApplication::bindViewportPreviewOutput(std::string_view outputName)
{
    if (graphExecutor_ == nullptr || !imguiRendererInitialized_) {
        return false;
    }
    if (!graphExecutor_->isExportedOutput(outputName)) {
        renderGraphStatus_ = std::string("RenderGraph preview output requires recompilation: ") + std::string(outputName);
        return false;
    }
    render::RenderGraphResource* output = graphExecutor_->outputResource(outputName);
    if (output == nullptr || output->view == nullptr) {
        renderGraphStatus_ = std::string("RenderGraph preview output texture is not available: ") + std::string(outputName);
        return false;
    }
    if (output->desc.type != render::TextureType::Texture2D) {
        renderGraphStatus_ = "Volume resources cannot be shown in the 2D viewport; preview FinalBlit.color";
        return false;
    }

    auto descriptor = imguiBackend_.addTexture(*output->view);
    if (!descriptor) {
        renderGraphStatus_ = std::string("ImGui viewport texture registration failed: ") + render::resultToString(descriptor);
        return false;
    }
    destroyViewportDescriptor();
    viewportDescriptor_ = *descriptor;
    return true;
}
int EditorApplication::graphInputAttributeId(const render::RenderGraphNode& node, uint32_t fieldIndex) const
{
    return static_cast<int>(node.id * 100u + 1u + fieldIndex);
}

int EditorApplication::graphOutputAttributeId(const render::RenderGraphNode& node, uint32_t fieldIndex) const
{
    return static_cast<int>(node.id * 100u + 51u + fieldIndex);
}

void EditorApplication::drawRenderGraphNode(const render::RenderGraphNode& node)
{
    std::unique_ptr<render::RenderGraphPass> pass = render::createRenderGraphPass(node.type);
    render::RenderPassReflection reflection;
    if (pass != nullptr) {
        pass->setProperties(node.properties);
        reflection = pass->reflect(render::RenderGraphCompileContext{});
    }

    ImNodes::BeginNode(static_cast<int>(node.id));
    ImNodes::BeginNodeTitleBar();
    ImGui::TextUnformatted(node.name.c_str());
    ImGui::SameLine();
    ImGui::TextDisabled("(%s)", node.type.c_str());
    ImNodes::EndNodeTitleBar();

    uint32_t inputIndex = 0;
    uint32_t outputIndex = 0;
    for (const render::RenderGraphField& field : reflection.fields()) {
        if (field.visibility == render::RenderGraphFieldVisibility::Input) {
            ImNodes::BeginInputAttribute(graphInputAttributeId(node, inputIndex++));
            ImGui::TextUnformatted(field.name.c_str());
            ImGui::SameLine();
            ImGui::TextDisabled("%s", renderGraphFieldTag(field).c_str());
            setRenderGraphFieldTooltip(field);
            ImNodes::EndInputAttribute();
        }
    }

    if (node.type == "ClearColorPass" && node.properties.contains("color")) {
        ImNodes::BeginStaticAttribute(static_cast<int>(node.id * 100u + 90u));
        const auto& color = node.properties["color"];
        ImGui::ColorButton(
            "##ClearPreview",
            ImVec4(
                color.size() > 0 ? color[0].get<float>() : 0.0f,
                color.size() > 1 ? color[1].get<float>() : 0.0f,
                color.size() > 2 ? color[2].get<float>() : 0.0f,
                color.size() > 3 ? color[3].get<float>() : 1.0f),
            ImGuiColorEditFlags_NoTooltip,
            ImVec2(34.0f * mainScale_, 16.0f * mainScale_));
        ImNodes::EndStaticAttribute();
    }

    for (const render::RenderGraphField& field : reflection.fields()) {
        if (field.visibility == render::RenderGraphFieldVisibility::Output) {
            const std::string fullName = render::makeRenderGraphFieldName(node.name, field.name);
            const bool markedOutput = field.presentationOutput || isMarkedRenderGraphOutput(renderGraph_, fullName);
            const bool previewOutput = fullName == activePreviewOutput_;
            const int attributeId = graphOutputAttributeId(node, outputIndex++);
            if (markedOutput) {
                ImNodes::PushColorStyle(ImNodesCol_Pin, IM_COL32(231, 65, 65, 255));
                ImNodes::PushColorStyle(ImNodesCol_PinHovered, IM_COL32(255, 112, 112, 255));
            } else if (previewOutput) {
                ImNodes::PushColorStyle(ImNodesCol_Pin, IM_COL32(82, 196, 126, 255));
                ImNodes::PushColorStyle(ImNodesCol_PinHovered, IM_COL32(125, 230, 158, 255));
            }
            ImNodes::BeginOutputAttribute(
                attributeId,
                markedOutput || previewOutput ? ImNodesPinShape_QuadFilled : ImNodesPinShape_CircleFilled);
            std::string label = field.name;
            label += "  ";
            label += renderGraphFieldTag(field);
            if (markedOutput) {
                label += field.presentationOutput ? "  [Present]" : "  [Graph Output]";
            }
            if (previewOutput) {
                label += "  [Preview]";
            }
            const float textWidth = ImGui::CalcTextSize(label.c_str()).x;
            ImGui::Indent(std::max(90.0f * mainScale_ - textWidth, 0.0f));
            ImGui::TextUnformatted(label.c_str());
            setRenderGraphFieldTooltip(field);
            ImNodes::EndOutputAttribute();
            if (markedOutput || previewOutput) {
                ImNodes::PopColorStyle();
                ImNodes::PopColorStyle();
            }
        }
    }

    ImNodes::EndNode();
}

namespace {

const auto& graphResolution(const render::RenderGraph& graph)
{
    // Older graphs omit the default resolution. Merely opening a comparison
    // preview can make that default explicit, without changing the document.
    static const auto defaults = render::RenderView{}.renderResolutionProperties();
    const auto& view = graph.viewProperties();
    const auto it = view.find("renderResolution");
    return it == view.end() ? defaults : *it;
}

bool sameGraphContent(const render::RenderGraph& a, const render::RenderGraph& b, bool includeLayout)
{
    // Runtime overlays, camera motion and the compiler's dirty flag do not
    // constitute an authored edit. Compare in place on idle editor frames.
    return a.name() == b.name() && graphResolution(a) == graphResolution(b) &&
        std::ranges::equal(a.nodes(), b.nodes(), [includeLayout](const auto& x, const auto& y) {
            return x.id == y.id && x.type == y.type && x.name == y.name &&
                (!includeLayout || (x.uiX == y.uiX && x.uiY == y.uiY)) && x.properties == y.properties;
        }) &&
        std::ranges::equal(a.edges(), b.edges(), [](const auto& x, const auto& y) {
            return x.id == y.id && x.srcPass == y.srcPass && x.srcField == y.srcField &&
                x.dstPass == y.dstPass && x.dstField == y.dstField;
        }) &&
        std::ranges::equal(a.outputs(), b.outputs(), [](const auto& x, const auto& y) {
            return x.passName == y.passName && x.fieldName == y.fieldName;
        });
}

} // namespace

bool editor::AuthoredGraphEqual::operator()(const render::RenderGraph& a, const render::RenderGraph& b) const
{
    return sameGraphContent(a, b, true);
}

void EditorApplication::finishRenderGraphInput()
{
    if (!renderGraphInput_) { return; }
    const auto edit = *std::exchange(renderGraphInput_, std::nullopt);
    const auto* node = renderGraph_.findNode(edit.node);
    if (!node) { return; } // The same interaction can remove the selected node.
    if (edit.scenePath) {
        auto properties = node->properties;
        if (properties.contains("path") && properties["path"] == graphScenePathBuffer_) { return; }
        properties["path"] = graphScenePathBuffer_;
        renderGraph_.setNodeProperties(edit.node, std::move(properties));
        historyResources_.invalidateAll();
        renderGraphStatus_ = "Updated static scene path";
    } else {
        if (graphNodeNameBuffer_ == node->name) { return; }
        if (!renderGraph_.renameNode(edit.node, graphNodeNameBuffer_)) {
            graphNodeNameBuffer_ = node->name;
            renderGraphStatus_ = "Node names must be unique and non-empty.";
            return;
        }
        copyToBuffer(renderGraph_.firstOutputName(), graphOutputBuffer_, sizeof(graphOutputBuffer_));
    }
    viewportPreviewValid_ = false;
    recordRenderGraphEdit();
}

void EditorApplication::recordRenderGraphEdit(bool editing)
{
    renderHistory_.record(renderGraph_, editing);
}

void EditorApplication::resetGraphSelection()
{
    graphEditorPositionsInitialized_ = false;
    renderGraphInput_.reset();
    editingGraphNodeId_ = editingGraphScenePathNodeId_ = -1;
    selectedGraphNodeId_ = selectedGraphLinkId_ = -1;
}

void EditorApplication::restoreRenderGraph()
{
    const auto& snapshot = renderHistory_.current();
    resetGraphSelection();
    if (sameGraphContent(renderGraph_, snapshot, false)) {
        for (const auto& node : snapshot.nodes()) { renderGraph_.setNodePosition(node.id, node.uiX, node.uiY); }
        return;
    }

    auto restored = snapshot;
    auto view = renderGraph_.viewProperties();
    if (graphResolution(renderGraph_) != graphResolution(snapshot)) {
        const auto& resolution = graphResolution(snapshot);
        viewportView_.setRenderResolutionProperties(resolution);
        view["renderResolution"] = resolution;
    }
    restored.setViewProperties(std::move(view));
    for (const auto& node : snapshot.nodes()) {
        const auto* current = renderGraph_.findNode(node.id);
        if (current && current->type == node.type) {
            restored.setNodeRuntimeProperties(node.id, current->runtimeProperties);
        }
    }
    renderGraph_ = std::move(restored);
    if (scene_.valid()) { applyLoadedSceneToRenderGraph(scene_.sourcePath()); }
    renderGraph_.markDirty();
    pendingVisibilityPreviewNodeId_ = 0;
    visibilityPreviewOutput_.clear();
    visibilityPreviewReturnOutput_.clear();
    viewportCompileFailed_ = false;
    viewportPreviewValid_ = false;
    historyResources_.invalidateAll();
    copyToBuffer(renderGraph_.firstOutputName(), graphOutputBuffer_, sizeof(graphOutputBuffer_));
    setActivePreviewOutput(renderGraph_.firstOutputName());
}

void EditorApplication::drawRenderGraphEditorWindow()
{
    resourceInspectorVisible_ = false;
    if (graphExecutor_) { graphExecutor_->setExecutionCaptureEnabled(false); }
    if (!renderGraphEditorOpen_) {
        return;
    }

    ImGuiWindowClass windowClass;
    windowClass.ParentViewportId = 0;
    windowClass.ViewportFlagsOverrideSet = ImGuiViewportFlags_NoAutoMerge;
    windowClass.ViewportFlagsOverrideClear =
        ImGuiViewportFlags_NoDecoration | ImGuiViewportFlags_NoTaskBarIcon;
    ImGui::SetNextWindowClass(&windowClass);

    const ImGuiViewport* viewport = ImGui::GetMainViewport();
    ImGui::SetNextWindowPos(
        ImVec2(viewport->WorkPos.x + 48.0f * mainScale_, viewport->WorkPos.y + 48.0f * mainScale_),
        ImGuiCond_FirstUseEver);
    ImGui::SetNextWindowSize(ImVec2(1220.0f * mainScale_, 760.0f * mainScale_), ImGuiCond_FirstUseEver);

    bool open = true;
    const bool visible = ImGui::Begin("Render Graph Editor", &open,
        ImGuiWindowFlags_NoDocking | ImGuiWindowFlags_NoTitleBar |
        (renderHistory_.dirty() ? ImGuiWindowFlags_UnsavedDocument : 0));
    if (!open && !documentPromptOpen()) { requestPendingSceneAction(PendingSceneAction::CloseRender); }
    if (!visible || !open) {
        ImGui::End();
        return;
    }

    if (ImGui::Button(gpuDrivenScenesOnly_ ? "Reset Scene" : "New Graph")) {
        resetDefaultRenderGraph();
    }
    if (!gpuDrivenScenesOnly_) {
        ImGui::SameLine();
        if (ImGui::Button("Load")) { loadRenderGraph(); }
    }
    ImGui::SameLine();
    if (ImGui::Button("Save")) {
        saveRenderGraph();
    }
    ImGui::SameLine();
    if (ImGui::Button("Save As...")) {
        saveRenderGraph(true);
    }
    ImGui::SameLine();
    if (ImGui::Button("Close")) { requestPendingSceneAction(PendingSceneAction::CloseRender); }
    ImGui::SameLine();
    if (renderHistory_.dirty()) {
        ImGui::TextUnformatted("Modified");
        ImGui::SameLine();
    }
    if (ImGui::Button("Validate")) {
        std::string log;
        renderGraph_.validate(log);
        renderGraphStatus_ = log;
    }
    if (!renderGraphStatus_.empty()) {
        ImGui::SameLine();
        ImGui::TextDisabled("%s", renderGraphStatus_.c_str());
    }

    ImGui::Separator();

    if (ImGui::BeginTabBar("RenderGraphEditorTabs")) {
        if (ImGui::BeginTabItem("Editor")) {
            const ImGuiStyle& style = ImGui::GetStyle();
            const float spacing = style.ItemSpacing.x;
            const ImVec2 available = ImGui::GetContentRegionAvail();
            const float bottomHeight = std::min(
                218.0f * mainScale_,
                std::max(150.0f * mainScale_, available.y * 0.42f));
            const float topHeight = std::max(260.0f * mainScale_, available.y - bottomHeight - spacing);
            const float sideWidth = std::min(420.0f * mainScale_, std::max(1.0f, (available.x - spacing) * 0.38f));
            const float canvasWidth = std::max(1.0f, available.x - sideWidth - spacing);

            ImGui::BeginChild("GraphCanvasPanel", ImVec2(canvasWidth, topHeight), true);
            ImGui::TextUnformatted("Graph Editor");
            ImGui::Separator();
            drawRenderGraphPanel();
            ImGui::EndChild();

            ImGui::SameLine();

            ImGui::BeginChild("RenderUIPanel", ImVec2(0.0f, topHeight), true);
            ImGui::TextUnformatted("Render UI");
            ImGui::Separator();
            drawRenderGraphRenderUiPanel();
            ImGui::EndChild();

            ImGui::BeginChild("GraphSettingsPanel", ImVec2(sideWidth, 0.0f), true);
            ImGui::TextUnformatted("Graph Editor Settings");
            ImGui::Separator();
            drawRenderGraphSettingsPanel();
            ImGui::EndChild();

            ImGui::SameLine();

            ImGui::BeginChild("RenderPassesPanel", ImVec2(0.0f, 0.0f), true);
            ImGui::TextUnformatted("Render Passes");
            ImGui::Separator();
            drawRenderPassesPanel();
            ImGui::EndChild();
            ImGui::EndTabItem();
        }
        if (ImGui::BeginTabItem("Execution")) {
            const auto previousSelection = graphExecutionViewer_.selectedPassId();
            if (graphExecutor_) { graphExecutionViewer_.update(graphExecutor_->executionSnapshot()); }
            graphExecutionViewer_.draw(mainScale_);
            if (graphExecutor_) { graphExecutor_->setExecutionCaptureEnabled(graphExecutionViewer_.wantsCapture()); }
            const auto selectedPass = graphExecutionViewer_.selectedPassId();
            if (selectedPass != UINT32_MAX && selectedPass != previousSelection && renderGraph_.findNode(selectedPass)) {
                selectedGraphNodeId_ = static_cast<int>(selectedPass);
            }
            ImGui::EndTabItem();
        }
        if (ImGui::BeginTabItem("Resources", nullptr, resourceInspectorSelectTab_ ? ImGuiTabItemFlags_SetSelected : 0)) {
            resourceInspectorVisible_ = true;
            resourceInspectorSelectTab_ = false;
            resourceInspector_.draw(debugRuntime_ ? *debugRuntime_ : resourceInspector_.runtime(), *device_, imguiBackend_, mainScale_);
            ImGui::EndTabItem();
        }
        ImGui::EndTabBar();
    }
    recordRenderGraphEdit(ImGui::IsMouseDown(ImGuiMouseButton_Left));
    ImGui::End();
}

void EditorApplication::drawRenderGraphPanel()
{
    struct AttributeInfo {
        std::string fullName;
        render::RenderGraphFieldVisibility visibility = render::RenderGraphFieldVisibility::Output;
        render::RenderGraphResourceType resourceType = render::RenderGraphResourceType::Texture2D;
        render::RenderGraphResourceAccess access = render::RenderGraphResourceAccess::None;
        std::string tag;
    };
    std::unordered_map<int, AttributeInfo> attributes;
    std::unordered_map<std::string, int> inputAttributeIds;
    std::unordered_map<std::string, int> outputAttributeIds;

    for (const render::RenderGraphNode& node : renderGraph_.nodes()) {
        std::unique_ptr<render::RenderGraphPass> pass = render::createRenderGraphPass(node.type);
        if (pass == nullptr) {
            continue;
        }
        pass->setProperties(node.properties);
        const render::RenderPassReflection reflection = pass->reflect(render::RenderGraphCompileContext{});
        uint32_t inputIndex = 0;
        uint32_t outputIndex = 0;
        for (const render::RenderGraphField& field : reflection.fields()) {
            const std::string fullName = render::makeRenderGraphFieldName(node.name, field.name);
            AttributeInfo info{
                .fullName = fullName,
                .visibility = field.visibility,
                .resourceType = field.resourceType,
                .access = field.access,
                .tag = renderGraphFieldTag(field),
            };
            if (field.visibility == render::RenderGraphFieldVisibility::Input) {
                const int attrId = graphInputAttributeId(node, inputIndex++);
                attributes.emplace(attrId, info);
                inputAttributeIds.emplace(fullName, attrId);
            } else {
                const int attrId = graphOutputAttributeId(node, outputIndex++);
                attributes.emplace(attrId, info);
                outputAttributeIds.emplace(fullName, attrId);
            }
        }
    }

    ImNodes::BeginNodeEditor();
    ImNodes::PushAttributeFlag(ImNodesAttributeFlags_EnableLinkDetachWithDragClick);
    if (!graphEditorPositionsInitialized_) {
        for (const render::RenderGraphNode& node : renderGraph_.nodes()) {
            ImNodes::SetNodeGridSpacePos(
                static_cast<int>(node.id),
                ImVec2(node.uiX, node.uiY));
        }
        graphEditorPositionsInitialized_ = true;
    }

    for (const render::RenderGraphNode& node : renderGraph_.nodes()) {
        drawRenderGraphNode(node);
    }
    ImNodes::PopAttributeFlag();

    for (const render::RenderGraphEdge& edge : renderGraph_.edges()) {
        const std::string src = render::makeRenderGraphFieldName(edge.srcPass, edge.srcField);
        const std::string dst = render::makeRenderGraphFieldName(edge.dstPass, edge.dstField);
        const auto srcAttr = outputAttributeIds.find(src);
        const auto dstAttr = inputAttributeIds.find(dst);
        if (srcAttr != outputAttributeIds.end() && dstAttr != inputAttributeIds.end()) {
            ImNodes::Link(static_cast<int>(edge.id), srcAttr->second, dstAttr->second);
        }
    }

    ImNodes::MiniMap(0.16f, ImNodesMiniMapLocation_BottomRight);
    ImNodes::EndNodeEditor();

    if (ImGui::BeginDragDropTarget()) {
        if (const ImGuiPayload* payload = ImGui::AcceptDragDropPayload(kRenderPassDragPayload)) {
            const char* payloadData = static_cast<const char*>(payload->Data);
            if (payloadData != nullptr && payload->DataSize > 1) {
                addRenderGraphNode(
                    std::string(payloadData, static_cast<size_t>(payload->DataSize - 1)),
                    ImGui::GetMousePos());
            }
        }
        ImGui::EndDragDropTarget();
    }

    for (const render::RenderGraphNode& node : renderGraph_.nodes()) {
        const ImVec2 position = ImNodes::GetNodeGridSpacePos(static_cast<int>(node.id));
        if (node.uiX != position.x || node.uiY != position.y) {
            renderGraph_.setNodePosition(node.id, position.x, position.y);
        }
    }

    int hoveredAttribute = 0;
    if (ImNodes::IsPinHovered(&hoveredAttribute)) {
        const auto hovered = attributes.find(hoveredAttribute);
        if (hovered != attributes.end()) {
            ImGui::SetTooltip(
                "%s\n%s",
                hovered->second.fullName.c_str(),
                hovered->second.tag.c_str());
            if (hovered->second.visibility == render::RenderGraphFieldVisibility::Output &&
                ImGui::IsMouseClicked(ImGuiMouseButton_Right)) {
                copyToBuffer(hovered->second.fullName, graphOutputBuffer_, sizeof(graphOutputBuffer_));
                ImGui::OpenPopup("RenderGraphOutputPinMenu");
            }
        }
    }

    if (ImGui::BeginPopup("RenderGraphOutputPinMenu")) {
        ImGui::TextUnformatted(graphOutputBuffer_);
        ImGui::Separator();
        if (ImGui::MenuItem("Inspect Resource")) {
            resourceInspector_.select(graphOutputBuffer_);
            resourceInspectorSelectTab_ = true;
        }
        if (ImGui::MenuItem("Preview This Output")) {
            setActivePreviewOutput(graphOutputBuffer_);
        }
        if (ImGui::MenuItem("Set Graph Output", nullptr, false,
                graphOutputBuffer_ != renderGraph_.presentationOutputName())) {
            markRenderGraphOutput(graphOutputBuffer_);
        }
        ImGui::EndPopup();
    }

    int startedAttribute = 0;
    int endedAttribute = 0;
    if (ImNodes::IsLinkCreated(&startedAttribute, &endedAttribute)) {
        const auto started = attributes.find(startedAttribute);
        const auto ended = attributes.find(endedAttribute);
        if (started != attributes.end() && ended != attributes.end()) {
            const AttributeInfo* src = &started->second;
            const AttributeInfo* dst = &ended->second;
            if (src->visibility == render::RenderGraphFieldVisibility::Input &&
                dst->visibility == render::RenderGraphFieldVisibility::Output) {
                std::swap(src, dst);
            }
            if (src->visibility == render::RenderGraphFieldVisibility::Output &&
                dst->visibility == render::RenderGraphFieldVisibility::Input) {
                if (src->resourceType != dst->resourceType) {
                    renderGraphStatus_ = std::string("Cannot link ") +
                        renderGraphResourceTypeName(src->resourceType) +
                        " output to " +
                        renderGraphResourceTypeName(dst->resourceType) +
                        " input";
                } else if (renderGraph_.addEdge(src->fullName, dst->fullName) == nullptr) {
                    renderGraphStatus_ = "Link already exists or endpoint is invalid";
                } else {
                    viewportPreviewValid_ = false;
                }
            }
        }
    }

    int destroyedLink = 0;
    if (ImNodes::IsLinkDestroyed(&destroyedLink)) {
        renderGraph_.removeEdge(static_cast<uint32_t>(destroyedLink));
        viewportPreviewValid_ = false;
    }

    const int selectedNodeCount = ImNodes::NumSelectedNodes();
    if (selectedNodeCount > 0) {
        std::vector<int> selectedNodes(static_cast<size_t>(selectedNodeCount));
        ImNodes::GetSelectedNodes(selectedNodes.data());
        selectedGraphNodeId_ = selectedNodes.front();
        selectedGraphLinkId_ = -1;
    }
    const int selectedLinkCount = ImNodes::NumSelectedLinks();
    if (selectedLinkCount > 0) {
        std::vector<int> selectedLinks(static_cast<size_t>(selectedLinkCount));
        ImNodes::GetSelectedLinks(selectedLinks.data());
        selectedGraphLinkId_ = selectedLinks.front();
        selectedGraphNodeId_ = -1;
    }

    if (ImGui::IsWindowFocused(ImGuiFocusedFlags_RootAndChildWindows) &&
        !ImGui::GetInputTextState(ImGui::GetActiveID()) && !documentPromptOpen() &&
        ImGui::IsKeyPressed(ImGuiKey_Delete)) {
        if (selectedGraphLinkId_ >= 0 && renderGraph_.removeEdge(static_cast<uint32_t>(selectedGraphLinkId_))) {
            selectedGraphLinkId_ = -1;
            viewportPreviewValid_ = false;
        } else if (selectedGraphNodeId_ >= 0 &&
            renderGraph_.removeNode(static_cast<uint32_t>(selectedGraphNodeId_))) {
            selectedGraphNodeId_ = -1;
            viewportPreviewValid_ = false;
        }
    }
}

void EditorApplication::drawRenderGraphSettingsPanel()
{
    const std::string graphName = renderGraph_.name();
    if (ImGui::BeginCombo("Open Graph", graphName.c_str())) {
        ImGui::Selectable(graphName.c_str(), true);
        ImGui::EndCombo();
    }

    ImGui::PushItemWidth(-1.0f);
    inputUtf8Text("##GraphPath", graphFilePath_);
    ImGui::PopItemWidth();
    if (isSinglePathPreview()) {
        ImGui::TextDisabled("Single-path preview. Save exports a separate graph.");
    } else if (graphNewDocument_) {
        ImGui::TextDisabled("Recovered draft. Save creates a local copy.");
    } else if (!graphDocumentText_) {
        ImGui::TextDisabled("Built-in template. Save creates a local copy.");
    }

    if (ImGui::Button(gpuDrivenScenesOnly_ ? "Reset Scene" : "New Graph")) {
        resetDefaultRenderGraph();
    }
    if (!gpuDrivenScenesOnly_) {
        ImGui::SameLine();
        if (ImGui::Button("Load")) { loadRenderGraph(); }
    }
    ImGui::SameLine();
    if (ImGui::Button("Save")) {
        saveRenderGraph();
    }

    if (ImGui::Button("Validate Graph")) {
        std::string log;
        renderGraph_.validate(log);
        renderGraphStatus_ = log;
    }

    if (ImGui::BeginCombo(gpuDrivenScenesOnly_ ? "Scene" : "Built-in Sample", "Load...")) {
        const auto samples = gpuDrivenScenesOnly_ ? render::listGPUDrivenSceneSamples() : render::listBuiltInRenderSamples();
        for (const render::RenderSampleDesc& desc : samples) {
            if (ImGui::Selectable(desc.name.c_str())) {
                loadBuiltInSample(desc.id.c_str());
            }
            if (!desc.description.empty() && ImGui::IsItemHovered()) {
                ImGui::SetTooltip("%s", desc.description.c_str());
            }
        }
        ImGui::EndCombo();
    }
    if (!gpuDrivenScenesOnly_) {
        const auto samples = render::listBuiltInRenderSamples();
        const auto studio = std::find_if(samples.begin(), samples.end(), [&](const auto& sample) {
            return sample.category == "Studio LookDev" && sample.graphPath == graphFilePath_;
        });
        if (ImGui::BeginCombo("Studio LookDev Scene", studio != samples.end() ? studio->name.c_str() : "Select studio scene...")) {
            bool available = false;
            for (const auto& sample : samples) {
                if (sample.category != "Studio LookDev") { continue; }
                available = true;
                if (ImGui::Selectable(sample.name.c_str(), studio != samples.end() && sample.id == studio->id)) {
                    loadBuiltInSample(sample.id.c_str());
                }
                if (ImGui::IsItemHovered()) { ImGui::SetTooltip("%s", sample.description.c_str()); }
            }
            if (!available) { ImGui::TextDisabled("No Studio LookDev scenes. Run BuildStudioLookDev.py and restart."); }
            ImGui::EndCombo();
        }
        const auto current = std::find_if(samples.begin(), samples.end(), [&](const auto& sample) {
            return sample.category == "Painter Validation" && sample.graphPath == graphFilePath_;
        });
        if (ImGui::BeginCombo("Painter Material Scene", current != samples.end() ? current->name.c_str() : "Select scene...")) {
            bool available = false;
            for (const auto& sample : samples) {
                if (sample.category != "Painter Validation") { continue; }
                available = true;
                if (ImGui::Selectable(sample.name.c_str(), current != samples.end() && sample.id == current->id)) {
                    loadBuiltInSample(sample.id.c_str());
                }
                if (ImGui::IsItemHovered()) { ImGui::SetTooltip("%s", sample.description.c_str()); }
            }
            if (!available) { ImGui::TextDisabled("No imported Painter scenes. Run BuildLookDevScenes.py and restart."); }
            ImGui::EndCombo();
        }
    }
    if (lookDevComparisonGraph_) {
        int selectedPath = static_cast<int>(lookDevRenderPath_);
        if (ImGui::Combo("LookDev Render Path", &selectedPath,
                "Comparison\0Path Trace Only\0Deferred Only\0")) {
            setLookDevRenderPath(static_cast<render::LookDevRenderPath>(selectedPath));
        }
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("Only modes remove the inactive passes. Scene, camera and display settings are retained.");
        }
    }
    if (!gpuDrivenScenesOnly_) {
        drawEnvironmentQuickControls();
    }
    ImGui::Separator();
    const std::string presentationOutput = renderGraph_.presentationOutputName();
    if (!presentationOutput.empty()) {
        ImGui::TextUnformatted("Final Output (automatic)");
        ImGui::TextWrapped("%s", presentationOutput.c_str());
        if (ImGui::Button("Show Final Output")) {
            setActivePreviewOutput(presentationOutput);
        }
        ImGui::Separator();
    }
    ImGui::TextUnformatted("Graph Output");
    ImGui::PushItemWidth(-1.0f);
    ImGui::InputText("##GraphOutput", graphOutputBuffer_, sizeof(graphOutputBuffer_));
    ImGui::PopItemWidth();
    if (ImGui::Button("Set Graph Output")) {
        markRenderGraphOutput(graphOutputBuffer_);
    }

    for (const render::RenderGraphOutput& output : renderGraph_.outputs()) {
        const std::string outputName = render::makeRenderGraphFieldName(output.passName, output.fieldName);
        ImGui::BulletText("%s", outputName.c_str());
    }

    ImGui::Separator();
    ImGui::TextUnformatted("Preview Output");
    ImGui::PushItemWidth(-1.0f);
    ImGui::InputText("##PreviewOutput", previewOutputBuffer_, sizeof(previewOutputBuffer_));
    ImGui::PopItemWidth();
    if (ImGui::Button("Set Preview Output")) {
        setActivePreviewOutput(previewOutputBuffer_);
    }
    if (!activePreviewOutput_.empty()) {
        ImGui::TextDisabled("Active: %s", activePreviewOutput_.c_str());
    }

    for (const render::RenderGraphOutput& output : renderGraph_.outputs()) {
        const std::string outputName = render::makeRenderGraphFieldName(output.passName, output.fieldName);
        const bool selected = outputName == activePreviewOutput_;
        if (ImGui::Selectable(outputName.c_str(), selected)) {
            setActivePreviewOutput(outputName);
        }
    }
    ImGui::Separator();
    ImGui::Text("Nodes: %zu", renderGraph_.nodes().size());
    ImGui::Text("Edges: %zu", renderGraph_.edges().size());
    if (!renderGraphStatus_.empty()) {
        ImGui::Separator();
        ImGui::TextWrapped("%s", renderGraphStatus_.c_str());
    }
}

void EditorApplication::drawRenderPassesPanel()
{
    const float spacing = ImGui::GetStyle().ItemSpacing.x;
    const float clearWidth = ImGui::CalcTextSize("Clear").x + ImGui::GetStyle().FramePadding.x * 2.0f;
    ImGui::SetNextItemWidth(std::max(1.0f, ImGui::GetContentRegionAvail().x - clearWidth - spacing));
    bool searchChanged = ImGui::InputTextWithHint(
        "##RenderPassSearch", "Search name, type or description...",
        renderPassSearch_, sizeof(renderPassSearch_), ImGuiInputTextFlags_EscapeClearsAll);
    ImGui::SameLine();
    ImGui::BeginDisabled(renderPassSearch_[0] == '\0');
    if (ImGui::Button("Clear")) {
        renderPassSearch_[0] = '\0';
        searchChanged = true;
    }
    ImGui::EndDisabled();

    // Keep the search field visible while scrolling through the matching cards.
    if (!ImGui::BeginChild("RenderPassResults", ImVec2(0.0f, 0.0f))) {
        ImGui::EndChild();
        return;
    }
    if (searchChanged) {
        ImGui::SetScrollY(0.0f);
    }

    const float cardWidth = 148.0f * mainScale_;
    const float cardHeight = 86.0f * mainScale_;
    const int columnCount = std::max(
        1,
        static_cast<int>((ImGui::GetContentRegionAvail().x + spacing) / (cardWidth + spacing)));

    int matchCount = 0;
    if (ImGui::BeginTable("RenderPassPalette", columnCount, ImGuiTableFlags_SizingStretchSame)) {
        for (const render::RenderGraphPassInfo& passInfo : render::listRenderGraphPassTypes()) {
            if (renderPassSearch_[0] != '\0' &&
                ImStristr(passInfo.type.c_str(), nullptr, renderPassSearch_, nullptr) == nullptr &&
                ImStristr(render::renderGraphPassKindName(passInfo.kind), nullptr, renderPassSearch_, nullptr) == nullptr &&
                ImStristr(passInfo.description.c_str(), nullptr, renderPassSearch_, nullptr) == nullptr) {
                continue;
            }
            ++matchCount;
            ImGui::TableNextColumn();
            ImGui::PushID(passInfo.type.c_str());

            const ImVec2 cardMin = ImGui::GetCursorScreenPos();
            const bool clicked = ImGui::InvisibleButton("RenderPassCard", ImVec2(cardWidth, cardHeight));
            const ImVec2 cardMax = ImGui::GetItemRectMax();
            const bool hovered = ImGui::IsItemHovered();

            ImDrawList* drawList = ImGui::GetWindowDrawList();
            const ImU32 accent = colorForPassType(passInfo.type);
            const ImU32 border = hovered ? IM_COL32(235, 235, 235, 255) : accent;
            drawList->PushClipRect(cardMin, cardMax, true);
            drawList->AddRectFilled(cardMin, cardMax, IM_COL32(25, 28, 34, 255), 3.0f * mainScale_);
            drawList->AddRect(cardMin, cardMax, border, 3.0f * mainScale_, 0, 1.5f * mainScale_);

            const ImVec2 iconMin(cardMin.x + 10.0f * mainScale_, cardMin.y + 8.0f * mainScale_);
            const ImVec2 iconMax(cardMax.x - 10.0f * mainScale_, cardMin.y + 42.0f * mainScale_);
            drawList->AddRectFilled(iconMin, iconMax, accent, 2.0f * mainScale_);
            drawList->AddRect(iconMin, iconMax, IM_COL32(8, 10, 14, 255), 2.0f * mainScale_);
            const char letter[2] = {passInfo.type.empty() ? '?' : passInfo.type.front(), '\0'};
            drawList->AddText(
                ImVec2(iconMin.x + 8.0f * mainScale_, iconMin.y + 5.0f * mainScale_),
                IM_COL32(230, 255, 200, 255),
                letter);
            drawList->AddText(
                ImVec2(cardMin.x + 2.0f * mainScale_, cardMin.y + 49.0f * mainScale_),
                IM_COL32(235, 238, 242, 255),
                passInfo.type.c_str());
            drawList->AddText(
                ImVec2(cardMin.x + 2.0f * mainScale_, cardMin.y + 66.0f * mainScale_),
                IM_COL32(155, 164, 178, 255),
                render::renderGraphPassKindName(passInfo.kind));
            drawList->PopClipRect();

            if (clicked) {
                addRenderGraphNode(passInfo.type, ImVec2(-1.0f, -1.0f));
            }

            if (ImGui::BeginDragDropSource(ImGuiDragDropFlags_SourceAllowNullID)) {
                ImGui::SetDragDropPayload(
                    kRenderPassDragPayload,
                    passInfo.type.c_str(),
                    passInfo.type.size() + 1);
                ImGui::TextUnformatted(passInfo.type.c_str());
                ImGui::EndDragDropSource();
            }

            if (hovered) {
                if (passInfo.description.empty()) {
                    ImGui::SetTooltip("%s", render::renderGraphPassKindName(passInfo.kind));
                } else {
                    ImGui::SetTooltip(
                        "%s\n%s",
                        render::renderGraphPassKindName(passInfo.kind),
                        passInfo.description.c_str());
                }
            }

            ImGui::PopID();
        }
        ImGui::EndTable();
    }
    if (matchCount == 0) {
        ImGui::TextDisabled("No matching render passes.");
    }
    ImGui::EndChild();
}

void EditorApplication::drawRenderGraphRenderUiPanel()
{
    const render::RenderGraphEdge* edge = selectedGraphLinkId_ >= 0
        ? renderGraph_.findEdge(static_cast<uint32_t>(selectedGraphLinkId_))
        : nullptr;
    if (edge != nullptr) {
        ImGui::TextUnformatted("Selected Edge");
        ImGui::Separator();
        ImGui::Text(
            "%s -> %s",
            render::makeRenderGraphFieldName(edge->srcPass, edge->srcField).c_str(),
            render::makeRenderGraphFieldName(edge->dstPass, edge->dstField).c_str());
        if (ImGui::Button("Delete Edge")) {
            renderGraph_.removeEdge(edge->id);
            selectedGraphLinkId_ = -1;
            viewportPreviewValid_ = false;
        }
        return;
    }

    ImGui::TextUnformatted("Render Graph Selection");
    ImGui::Separator();

    render::RenderGraphNode* node = selectedGraphNodeId_ >= 0
        ? renderGraph_.findNode(static_cast<uint32_t>(selectedGraphNodeId_))
        : nullptr;
    if (node == nullptr) {
        ImGui::Text("Graph: %s", renderGraph_.name().c_str());
        ImGui::Text("Graph Output: %s", renderGraph_.firstOutputName().c_str());
        ImGui::Text("Preview Output: %s", activePreviewOutput_.c_str());
        ImGui::Text("Nodes: %zu", renderGraph_.nodes().size());
        ImGui::Text("Edges: %zu", renderGraph_.edges().size());
        return;
    }

    if (renderGraphInput_ && renderGraphInput_->node != node->id) { finishRenderGraphInput(); }
    if (editingGraphNodeId_ != static_cast<int>(node->id)) {
        graphNodeNameBuffer_ = node->name;
        editingGraphNodeId_ = static_cast<int>(node->id);
    }

    std::unique_ptr<render::RenderGraphPass> pass = render::createRenderGraphPass(node->type);
    if (pass != nullptr) {
        pass->setProperties(effectiveNodeProperties(*node));
        ImGui::TextWrapped(
            "Type: %s (%s)",
            node->type.c_str(),
            render::renderGraphPassKindName(pass->kind()));
    } else {
        ImGui::TextWrapped("Type: %s", node->type.c_str());
    }
    ImGui::TextUnformatted("Name");
    ImGui::SetNextItemWidth(-std::numeric_limits<float>::min());
    if (inputUtf8Text("##NodeName", graphNodeNameBuffer_)) {
        renderGraphInput_ = RenderGraphInput{ImGui::GetItemID(), node->id, false};
    }
    if (ImGui::IsItemDeactivatedAfterEdit()) { finishRenderGraphInput(); }

    const bool hasStaticScenePath =
        node->type == "VisibilityBufferPass" ||
        node->type == "GPUDrivenStreamAssetPass" ||
        node->type == "SceneRayQueryVisualizationPass" ||
        node->type == "SceneMaterialVisualizationPass" ||
        node->type == "ScenePathTracePass" ||
        node->type == "VisibilityBufferDeferredPass" ||
        node->type == "SceneRealtimeLightingPass";
    if (hasStaticScenePath) {
        if (editingGraphScenePathNodeId_ != static_cast<int>(node->id)) {
            const auto& properties = node->properties;
            if (properties.contains("path") && properties["path"].is_string()) {
                graphScenePathBuffer_ = properties["path"].get<std::string>();
            } else {
                graphScenePathBuffer_ = defaultPropertiesForPass(node->type).value("path", std::string{});
            }
            editingGraphScenePathNodeId_ = static_cast<int>(node->id);
        }

        ImGui::TextUnformatted("Scene Path");
        ImGui::SetNextItemWidth(-std::numeric_limits<float>::min());
        if (inputUtf8Text("##ScenePath", graphScenePathBuffer_)) {
            renderGraphInput_ = RenderGraphInput{ImGui::GetItemID(), node->id, true};
        }
        if (ImGui::IsItemDeactivatedAfterEdit()) { finishRenderGraphInput(); }
    }

    bool drewRuntimeSettings = false;
    if (pass != nullptr) {
        const std::vector<render::RenderGraphRuntimeSetting> settings = pass->runtimeSettings();
        if (!settings.empty()) {
            ImGui::Separator();
            ImGui::TextUnformatted("Runtime Settings");
            drewRuntimeSettings = drawRuntimeSettingsForNode(*node, false, false);
        }
    }

    if (!drewRuntimeSettings && !node->properties.empty()) {
        const std::string propertiesText = node->properties.dump(2);
        ImGui::TextWrapped("%s", propertiesText.c_str());
    }
    if (pass != nullptr) {
        pass->setProperties(effectiveNodeProperties(*node));
        const render::RenderPassReflection reflection = pass->reflect(render::RenderGraphCompileContext{});
        ImGui::Separator();
        ImGui::TextUnformatted("Fields");
        for (const render::RenderGraphField& field : reflection.fields()) {
            const std::string fullName = render::makeRenderGraphFieldName(node->name, field.name);
            ImGui::PushID(fullName.c_str());
            if (field.presentationOutput) {
                ImGui::TextUnformatted("Present (automatic)");
                ImGui::SameLine();
            } else if (field.visibility == render::RenderGraphFieldVisibility::Output) {
                bool output = isMarkedRenderGraphOutput(renderGraph_, fullName);
                if (ImGui::Checkbox("Graph Output", &output)) {
                    if (output) {
                        markRenderGraphOutput(fullName);
                    } else {
                        renderGraph_.clearOutputs();
                        copyToBuffer("", graphOutputBuffer_, sizeof(graphOutputBuffer_));
                        viewportPreviewValid_ = false;
                        renderGraphStatus_ = "Graph output cleared";
                    }
                }
                ImGui::SameLine();
            }
            ImGui::Text(
                "%s %s %s",
                renderGraphFieldVisibilityName(field.visibility),
                field.name.c_str(),
                renderGraphFieldTag(field).c_str());
            setRenderGraphFieldTooltip(field);
            ImGui::PopID();
        }
    }

    ImGui::Separator();
    if (ImGui::Button("Delete Node")) {
        renderGraph_.removeNode(node->id);
        selectedGraphNodeId_ = -1;
        copyToBuffer(renderGraph_.firstOutputName(), graphOutputBuffer_, sizeof(graphOutputBuffer_));
        viewportPreviewValid_ = false;
    }
}


} // namespace metallic

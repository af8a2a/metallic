#include "RHITest.h"
#include "Runtime/Environment/WorldEnvironment.h"
#include "SharedPreviewDevice.h"
#include "Runtime/Material/MaterialGraph.h"
#include "Runtime/Render/Material/MaterialValueProgram.h"
#include "Runtime/Render/RenderSample.h"
#include "Runtime/Scene/SceneDocument.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <stdexcept>

namespace metallic::tests {
namespace {
using namespace render;
using Json = nlohmann::json;
class MaterialGraphSceneTest final : public RHITest
{
public:
    MaterialGraphSceneTest() { name="material_graph_scene"; type=RHITestType::Rendering; }
    RHITestResult run(RHITestContext& context) override
    {
        try {
            std::string log;
            const auto check = [&](const auto& condition, const std::string& message) {
                if (!condition) { throw std::runtime_error(log.empty() ? message : message + ": " + log); }
            };
            const auto writeText = [](const std::filesystem::path& path, const std::string& contents) {
                std::ofstream file(path);
                file << contents;
                file.close();
                if (!file) { throw std::runtime_error("Could not write " + path.string()); }
            };
            const auto root=std::filesystem::absolute(context.outputDirectory);
            std::filesystem::create_directories(root);
            const auto source=std::filesystem::path(PROJECT_SOURCE_DIR)/"Asset/LookDev/OpenPBRDefault";
            std::filesystem::copy_file(source/"OpenPbrDefault.gltf",root/"GraphScene.gltf",std::filesystem::copy_options::overwrite_existing);
            std::filesystem::copy_file(source/"Shaderball.bin",root/"Shaderball.bin",std::filesystem::copy_options::overwrite_existing);
            std::filesystem::remove(root/"GraphScene.metallic_scene.json");
            const std::array<uint8_t,4> gray{128,166,199,255}, normal{166,153,246,255};
            check(saveRgba8Png(root/"Color.png",gray.data(),1,1,log),"Write color texture");
            check(saveRgba8Png(root/"Normal.png",normal.data(),1,1,log),"Write normal texture");
            material::MaterialAssetLibrary library(root);
            const auto publish=[&](const char* name,const material::MaterialDefinition& definition) {
                writeText(root / (std::string(name) + ".materialdef"), material::serializeMaterialDefinition(definition));
                material::MaterialInstance instance; instance.definition="asset://"+std::string(name)+".materialdef";
                instance.parameters["baseColor"]={1.,1.,1.}; instance.parameters["metalness"]=0.; instance.parameters["roughness"]=.35;
                instance.resources["baseColorTexture"]="asset://Color.png";
                instance.resources["normalTexture"]="asset://Normal.png";
                check(library.save("asset://"+std::string(name)+".material",instance,log),"Publish asset");
            };
            publish("Legacy",material::defaultOpenPBRDefinition());
            auto graph=material::defaultMaterialGraph();
            graph["nodes"][0]=material::makeMaterialGraphNode("Texture",1);
            auto normalTexture=material::makeMaterialGraphNode("Texture",4); normalTexture["texture"]="normal";
            auto normalMap=material::makeMaterialGraphNode("NormalMap",5); normalMap["inputs"]["value"]={{"node",4}};
            graph["nodes"].push_back(normalTexture); graph["nodes"].push_back(normalMap);
            graph["nodes"][1]["inputs"]["normalTS"]={{"node",5}};
            material::CompiledMaterialFrontend compiled,sdk;
            check(material::compileMaterialGraph(graph,compiled,log),"Compile textured graph");
            check(material::compileSlangMaterial("Material evaluate() { return withNormal(openPBR(sampleBaseColor(uv(),0),0,.35),normalMap(sampleNormal(uv(),0))); }",
                Json::object(),sdk,log),"Compile matching SDK");
            check(compiled.signature==sdk.signature,"Graph/SDK canonical mismatch");
            publish("Graph",compiled.definition); publish("SDK",sdk.definition);
            scene::SceneDocument document;
            if (!document.load(root / "GraphScene.gltf")) {
                return RHITestResult::fail("Load GraphScene.gltf: " + document.lastLoadResult().error);
            }
            check(document.setMaterialAsset(0,"asset://Legacy.material",root,log),"Bind reference asset");
            RenderSampleLoadResult sample; check(loadBuiltInRenderSample("lookdev-vbuffer",sample,log),"Load sample");
            for (const char* pass : {"Reference","Deferred","VBuffer"}) { sample.graph.findNode(pass)->properties["path"]=(root/"GraphScene.gltf").string(); }
            for (const char* pass : {"Reference","Deferred"}) {
                auto& props=sample.graph.findNode(pass)->properties;
                props["samples"]=1; props["maxDepth"]=1; props["accumulate"]=false; props["outputLinear"]=true; props["debugDisableShadows"]=true;
            }
            scene::EnvironmentSettings environment; environment.enabled=false;
            scene::LightingSettings lighting; lighting.autoExposure.enabled=false;
            environment::WorldEnvironment celestial;
            auto& sun=celestial.sun; sun.enabled=true; sun.illuminance=2;
            sun.direction=float3(-.4f,-.6f,-1);
            const auto capture=[&](const char* output,const std::string& label) {
                // Restart replays frame zero, including camera/path sample seeds.
                RenderGraphPreviewRenderer preview;
                preview.bindRuntimeScene(&document);
                check(preview.setWorldEnvironment(celestial), label + " world environment");
                preview.setEnvironment(environment);
                check(preview.setLighting(lighting), label + " lighting");
                preview.setRawReadbackEnabled(true);
                // Fetch diagnostics after the operation. Function arguments can be evaluated in either order.
                const auto checkPreview = [&](const Result<>& result, const char* stage) {
                    if (!result) {
                        std::string message = label + " (" + output + ") " + stage + ": " + resultToString(result);
                        if (!preview.lastLog().empty()) { message += ": " + preview.lastLog(); }
                        throw std::runtime_error(message);
                    }
                };
                checkPreview(metallic::tests::initializeSharedPreview(preview, context.enableValidation, true, false), "initialize");
                checkPreview(preview.render(sample.graph, 128, 128, output), "render");
                const auto& bytes = preview.readbackBytes();
                check(preview.readbackFormat() == Format::RGBA32Sfloat && bytes.size() == 128 * 128 * 16,
                    label + " HDR readback format");
                std::vector<float> pixels(bytes.size() / sizeof(float));
                std::memcpy(pixels.data(), bytes.data(), bytes.size());
                double energy = 0;
                for (size_t i = 0; i < pixels.size(); ++i) {
                    if (!std::isfinite(pixels[i])) { throw std::runtime_error(label + " nonfinite pixel"); }
                    if (i % 4 != 3) { energy += std::abs(pixels[i]); }
                }
                check(energy > 1, label + " empty image");
                check(saveRgba8Png(root / (label + ".png"), reinterpret_cast<const uint8_t*>(preview.pixels().data()),
                    128, 128, log), "Save " + label);
                return pixels;
            };
            const auto difference=[](const auto& a,const auto& b) {
                double sum=0,energy=0; for (size_t i=0;i<a.size();++i) { if (i%4!=3) { sum+=std::abs(a[i]-b[i]); energy+=std::abs(a[i]); } }
                return sum/std::max(energy,1e-20);
            };
            const auto legacy=capture("Deferred.color","legacy-textured");
            const auto legacyPT=capture("Reference.color","legacy-textured-pt");
            check(document.setMaterialAsset(0,"asset://Graph.material",root,log),"Bind graph");
            const auto graphPixels=capture("Deferred.color","graph-textured");
            const auto graphPT=capture("Reference.color","graph-textured-pt");
            const auto error=difference(legacy,graphPixels), errorPT=difference(legacyPT,graphPT);
            check(error<1e-5,"Graph texture/normal differs from legacy oracle: "+std::to_string(error));
            check(errorPT<1e-5,"PT graph texture/normal differs from legacy oracle: "+std::to_string(errorPT));
            check(document.setMaterialAsset(0,"asset://SDK.material",root,log),"Bind SDK");
            const auto sdkPixels=capture("Deferred.color","sdk-textured");
            check(difference(graphPixels,sdkPixels)<1e-6,"Graph and SDK scene output mismatch");
            sample.graph.findNode("Deferred")->properties["materialBinning"]=false; sample.graph.markDirty();
            const auto unbinned=capture("Deferred.color","graph-unbinned");
            check(difference(graphPixels,unbinned)<1e-5,"Graph program binning changes lighting");
            // Parameter edits must change runtime bytes/output while retaining executable identity.
            check(material::compileMaterialGraph(material::defaultMaterialGraph(),compiled,log),"Compile parameter graph");
            auto material=document.materials()[0]; material.valueProgram=compiled.definition.surfaceProgram;
            material.valueParameters.fill(.18f); check(document.setMaterialProperties(0,material),"Apply parameter graph");
            const auto first=MaterialValueProgramSet::create(document.materials(),log); check(bool(first),"Build graph program set");
            const auto firstImage=capture("Deferred.color","graph-parameter-dark");
            material.valueParameters[0]=.8f; material.valueParameters[1]=.4f;
            check(document.setMaterialProperties(0,material),"Update instance");
            const auto second=MaterialValueProgramSet::create(document.materials(),log);
            check(second && first->key()==second->key() && first->source()==second->source(),"Parameter edit changed executable");
            check(first->instances()[0].parameters!=second->instances()[0].parameters,"Parameter bytes unchanged");
            const auto secondImage=capture("Deferred.color","graph-parameter-color");
            check(difference(firstImage,secondImage)>.05,"Instance update did not reach lighting");
            writeText(root / "MaterialGraphAcceptance.json", Json{{"textureNormalRelativeError",error},{"ptTextureNormalRelativeError",errorPT},
                {"sdkRelativeError",difference(graphPixels,sdkPixels)},{"binRelativeError",difference(graphPixels,unbinned)},
                {"parameterImageChange",difference(firstImage,secondImage)}}.dump(2));
            return RHITestResult::pass("Graph/SDK asset execution, texture single application, authored TBN normal oracle in PT+Deferred, bin equivalence and dynamic instance updates");
        } catch (const std::exception& error) { return RHITestResult::fail(error.what()); }
    }
};
METALLIC_REGISTER_RHI_TEST(MaterialGraphSceneTest);

class MaterialGraphCustomClosureSceneTest final : public RHITest
{
public:
    MaterialGraphCustomClosureSceneTest() { name = "material_graph_custom_closure_scene"; type = RHITestType::Rendering; }
    RHITestResult run(RHITestContext& context) override
    {
        try {
            std::string log;
            const auto check = [&](const auto& condition, const std::string& message) {
                if (!condition) { throw std::runtime_error(log.empty() ? message : message + ": " + log); }
            };
            const auto readText = [](const std::filesystem::path& path) {
                std::ifstream file(path, std::ios::binary);
                return std::string{std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
            };
            const auto writeText = [](const std::filesystem::path& path, const std::string& contents) {
                std::ofstream file(path, std::ios::binary | std::ios::trunc);
                file << contents;
                file.close();
                if (!file) { throw std::runtime_error("Could not write " + path.string()); }
            };
            const auto root = std::filesystem::absolute(context.outputDirectory / "custom_closure");
            std::filesystem::create_directories(root);
            const auto assetRoot = std::filesystem::path(PROJECT_SOURCE_DIR) / "Asset";
            const auto source = assetRoot / "LookDev/OpenPBRDefault";
            std::filesystem::copy_file(source / "OpenPbrDefault.gltf", root / "CustomClosureScene.gltf", std::filesystem::copy_options::overwrite_existing);
            std::filesystem::copy_file(source / "Shaderball.bin", root / "Shaderball.bin", std::filesystem::copy_options::overwrite_existing);
            std::filesystem::remove(root / "CustomClosureScene.metallic_scene.json");

            // Verify compile key stability across MaterialGraph, renamed/repositioned graph, Slang SDK, and shipped .material asset.
            const Json shippedGraph = Json::parse(readText(assetRoot / "Materials/Graphs/OrenNayarClay.materialgraph"));
            const std::string shippedSlang = readText(assetRoot / "Materials/Graphs/OrenNayarClay.material.slang");
            Json renamedGraph = shippedGraph;
            renamedGraph["output"] = 404;
            for (auto& node : renamedGraph["nodes"]) {
                const int oldId = node["id"].get<int>();
                node["id"] = oldId * 101;
                node["position"] = {oldId * 275.0, -oldId * 190.0};
                if (node["kind"] == "Parameter") {
                    node["name"] = "Relabeled_" + std::to_string(oldId);
                    node["default"] = Json::array({0.25, 0.25, 0.25, 0.25});
                }
                for (auto& [_, v] : node["inputs"].items()) {
                    if (v.is_object() && v.contains("node")) { v["node"] = v["node"].get<int>() * 101; }
                }
            }
            std::reverse(renamedGraph["nodes"].begin(), renamedGraph["nodes"].end());

            material::CompiledMaterialFrontend compiledGraph, compiledRenamed, compiledSdk;
            check(material::compileMaterialGraph(shippedGraph, compiledGraph, log), "Compile shipped OrenNayar graph");
            check(material::compileMaterialGraph(renamedGraph, compiledRenamed, log), "Compile renamed OrenNayar graph");
            check(material::compileSlangMaterial(shippedSlang, compiledGraph.definition.valueParameters, compiledSdk, log), "Compile shipped OrenNayar SDK");
            check(compiledGraph.signature == compiledRenamed.signature && compiledGraph.signature == compiledSdk.signature,
                "Custom closure compile signature changed across rename/layout/SDK");

            // Bind the shipped .material asset referencing CustomOrenNayar.materialdef.
            scene::SceneDocument document;
            check(document.load(root / "CustomClosureScene.gltf"), document.lastLoadResult().error);
            check(document.setMaterialAsset(0, "asset://Materials/Examples/OrenNayarClay.material", assetRoot, log),
                "Bind shipped OrenNayarClay.material asset");
            const auto assetProgramSet = MaterialValueProgramSet::create(document.materials(), log);
            check(bool(assetProgramSet) && assetProgramSet->programCount() == 1u &&
                assetProgramSet->manifests()[0].closureFamily == MaterialClosureFamily::SingleSlabClosure,
                "OrenNayar asset failed to build SingleSlab program set");

            // Confirm Graph and renamed Graph produce identical MaterialValueProgramSet key, programKey, and Slang source.
            auto matFromRenamed = document.materials()[0];
            matFromRenamed.valueProgram = compiledRenamed.definition.surfaceProgram;
            const auto renamedProgramSet = MaterialValueProgramSet::create({&matFromRenamed, 1}, log);
            check(bool(renamedProgramSet) &&
                renamedProgramSet->key() == assetProgramSet->key() &&
                renamedProgramSet->manifests()[0].programKey == assetProgramSet->manifests()[0].programKey &&
                renamedProgramSet->source() == assetProgramSet->source(),
                "Renamed/repositioned custom closure graph altered MaterialValueProgramSet key or Slang code");

            RenderSampleLoadResult sample;
            check(loadBuiltInRenderSample("lookdev-vbuffer", sample, log), "Load lookdev-vbuffer sample");
            for (const char* pass : {"Reference", "Deferred", "VBuffer"}) {
                sample.graph.findNode(pass)->properties["path"] = (root / "CustomClosureScene.gltf").string();
            }
            for (const char* pass : {"Reference", "Deferred"}) {
                auto& props = sample.graph.findNode(pass)->properties;
                props["samples"] = 1;
                props["maxDepth"] = 1;
                props["accumulate"] = false;
                props["outputLinear"] = true;
                props["debugDisableShadows"] = true;
            }
            scene::EnvironmentSettings environment; environment.enabled = false;
            scene::LightingSettings lighting; lighting.autoExposure.enabled = false;
            environment::WorldEnvironment celestial;
            celestial.sun.enabled = true;
            celestial.sun.illuminance = 2.0f;
            celestial.sun.direction = float3(-0.4f, -0.6f, -1.0f);

            const auto capture = [&](const char* output, const std::string& label) {
                RenderGraphPreviewRenderer preview;
                preview.bindRuntimeScene(&document);
                check(preview.setWorldEnvironment(celestial), label + " world environment");
                preview.setEnvironment(environment);
                check(preview.setLighting(lighting), label + " lighting");
                preview.setRawReadbackEnabled(true);
                const auto initRes = metallic::tests::initializeSharedPreview(preview, context.enableValidation, true, false);
                check(bool(initRes), label + " initialize: " + resultToString(initRes));
                const auto renderRes = preview.render(sample.graph, 128, 128, output);
                check(bool(renderRes), label + " render: " + preview.lastLog());
                check(preview.lastLog().find("error[E") == std::string::npos, label + " shader error: " + preview.lastLog());
                const auto& bytes = preview.readbackBytes();
                check(preview.readbackFormat() == Format::RGBA32Sfloat && bytes.size() == 128 * 128 * 16,
                    label + " HDR readback format");
                std::vector<float> pixels(bytes.size() / sizeof(float));
                std::memcpy(pixels.data(), bytes.data(), bytes.size());
                double energy = 0.0;
                for (size_t i = 0; i < pixels.size(); ++i) {
                    if (!std::isfinite(pixels[i])) { throw std::runtime_error(label + " nonfinite pixel"); }
                    if (i % 4 != 3) { energy += std::abs(pixels[i]); }
                }
                check(energy > 1.0, label + " empty image");
                check(saveRgba8Png(root / (label + ".png"), reinterpret_cast<const uint8_t*>(preview.pixels().data()),
                    128, 128, log), "Save " + label);
                return pixels;
            };
            const auto relativeError = [](const auto& a, const auto& b) {
                double diff = 0.0, energy = 0.0;
                for (size_t i = 0; i < a.size(); ++i) {
                    if (i % 4 != 3) { diff += std::abs(a[i] - b[i]); energy += std::abs(a[i]); }
                }
                return diff / std::max(energy, 1e-20);
            };

            const auto frameEnergy = [](const auto& pixels) {
                double sum = 0.0;
                for (size_t i = 0; i < pixels.size(); ++i) {
                    if (i % 4 != 3) { sum += std::abs(pixels[i]); }
                }
                return sum;
            };

            // 1. Evaluate shipped OrenNayarClay.material (roughness=0.9) on BOTH PT and VBuffer (binned + unbinned).
            const auto orenPT = capture("Reference.color", "oren-rough-pt");
            const auto orenVB = capture("Deferred.color", "oren-rough-vb");
            sample.graph.findNode("Deferred")->properties["materialBinning"] = false;
            sample.graph.markDirty();
            const auto orenVBUnbinned = capture("Deferred.color", "oren-rough-vb-unbinned");
            sample.graph.findNode("Deferred")->properties["materialBinning"] = true;
            sample.graph.markDirty();
            const double binErr = relativeError(orenVB, orenVBUnbinned);
            check(binErr < 1e-5, "OrenNayar VBuffer binning mismatch: " + std::to_string(binErr));

            // 2. Dynamic roughness -> 0.0 must preserve executable key AND recover exact Lambertian diffuse in both PT and VBuffer.
            auto zeroRoughMat = document.materials()[0];
            zeroRoughMat.valueParameters[4] = zeroRoughMat.valueParameters[5] =
                zeroRoughMat.valueParameters[6] = zeroRoughMat.valueParameters[7] = 0.0f;
            check(document.setMaterialProperties(0, zeroRoughMat), "Set OrenNayar roughness=0");
            const auto zeroRoughSet = MaterialValueProgramSet::create(document.materials(), log);
            check(bool(zeroRoughSet) && zeroRoughSet->key() == assetProgramSet->key() &&
                zeroRoughSet->manifests()[0].programKey == assetProgramSet->manifests()[0].programKey,
                "Dynamic roughness edit changed OrenNayar executable key");
            const auto orenZeroPT = capture("Reference.color", "oren-zero-pt");
            const auto orenZeroVB = capture("Deferred.color", "oren-zero-vb");

            // Compare against pure Lambertian Slab with identical albedo [0.72, 0.36, 0.24].
            auto lambertMat = zeroRoughMat;
            lambertMat.valueProgram = R"({"version":3,"nodes":{},"outputs":{},"closure":{"op":"slab","reflectance":{"op":"parameter","index":0}}})";
            check(document.setMaterialProperties(0, lambertMat), "Bind Lambertian oracle");
            const auto lambertPT = capture("Reference.color", "lambert-oracle-pt");
            const auto lambertVB = capture("Deferred.color", "lambert-oracle-vb");

            const double zeroLimitPTErr = relativeError(lambertPT, orenZeroPT);
            const double zeroLimitVBErr = relativeError(lambertVB, orenZeroVB);
            const double orenEffectPT = relativeError(orenZeroPT, orenPT);
            const double orenEffectVB = relativeError(orenZeroVB, orenVB);
            const double ptRoughRatio = frameEnergy(orenPT) / std::max(frameEnergy(orenZeroPT), 1e-20);
            const double vbRoughRatio = frameEnergy(orenVB) / std::max(frameEnergy(orenZeroVB), 1e-20);
            const double ptVsVbRatioDiff = std::abs(ptRoughRatio - vbRoughRatio);
            check(zeroLimitPTErr < 1e-5 && zeroLimitVBErr < 1e-5,
                "OrenNayar roughness=0 did not match Lambertian oracle (PT=" + std::to_string(zeroLimitPTErr) +
                ", VB=" + std::to_string(zeroLimitVBErr) + ")");
            check(orenEffectPT > 0.02 && orenEffectVB > 0.02,
                "OrenNayar roughness=0.9 did not produce distinct rough-diffuse shading (PT=" +
                std::to_string(orenEffectPT) + ", VB=" + std::to_string(orenEffectVB) + ")");
            check(ptVsVbRatioDiff < 0.05,
                "OrenNayar PT vs VBuffer rough-to-Lambert response disagreed (ptRatio=" +
                std::to_string(ptRoughRatio) + ", vbRatio=" + std::to_string(vbRoughRatio) + ")");

            writeText(root / "CustomClosureAcceptance.json", Json{
                {"signature", compiledGraph.signature},
                {"programKey", assetProgramSet->manifests()[0].programKey},
                {"binRelativeError", binErr},
                {"ptRoughToLambertRatio", ptRoughRatio},
                {"vbRoughToLambertRatio", vbRoughRatio},
                {"ptVsVbRatioDiff", ptVsVbRatioDiff},
                {"zeroRoughnessLambertPTErr", zeroLimitPTErr},
                {"zeroRoughnessLambertVBErr", zeroLimitVBErr},
                {"orenNayarRoughEffectPT", orenEffectPT},
                {"orenNayarRoughEffectVB", orenEffectVB},
            }.dump(2));

            return RHITestResult::pass("Custom OrenNayar closure asset evaluated in PT+VBuffer (binErr=" +
                std::to_string(binErr) + ", ptRatio=" + std::to_string(ptRoughRatio) +
                ", vbRatio=" + std::to_string(vbRoughRatio) +
                ", orenEffectPT=" + std::to_string(orenEffectPT) + ", orenEffectVB=" + std::to_string(orenEffectVB) +
                ", zeroLimitErr=" + std::to_string(std::max(zeroLimitPTErr, zeroLimitVBErr)) + ", stable compile key)");
        } catch (const std::exception& error) { return RHITestResult::fail(error.what()); }
    }
};
METALLIC_REGISTER_RHI_TEST(MaterialGraphCustomClosureSceneTest);
} // namespace
} // namespace metallic::tests

#include "Runtime/Material/MaterialGraph.h"
#include "Runtime/Scene/SceneDocument.h"
#include <gtest/gtest.h>
#include <algorithm>
#include <array>
#include <fstream>

namespace metallic::tests {
namespace {
using namespace material;
using Json = nlohmann::json;

TEST(MaterialGraph, DefaultGraphAndSDKHaveIdenticalCanonicalIR)
{
    CompiledMaterialFrontend graph, text;
    std::string error;
    ASSERT_TRUE(compileMaterialGraph(defaultMaterialGraph(),graph,error)) << error;
    ASSERT_TRUE(compileSlangMaterial("import MaterialAuthoringSDK; Material evaluate() { let c = parameter(0); return openPBR(c,0,.35); }",
        graph.definition.valueParameters,text,error)) << error;
    EXPECT_EQ(graph.signature,text.signature);
    EXPECT_EQ(graph.definition.implementation,"OpenPBR.Value");
    EXPECT_EQ(graph.reflection["parameterMask"],1);
    EXPECT_EQ(graph.reflection["sideEffects"],false);
    const auto ir = render::MaterialValueIR::parse(graph.definition.surfaceProgram);
    EXPECT_TRUE(ir.outputs().contains("surfaceBaseColor"));
    EXPECT_TRUE(ir.outputs().contains("normalTS"));
    EXPECT_FALSE(ir.outputs().contains("coverage"));
}

TEST(MaterialGraph, NontrivialCoverageSelectsMaskAndKeepsSeparateSlice)
{
    auto graph=defaultMaterialGraph(); graph["nodes"][2]["inputs"]["coverage"]={{"node",1}};
    CompiledMaterialFrontend compiled; std::string error;
    ASSERT_TRUE(compileMaterialGraph(graph,compiled,error)) << error;
    const auto ir=render::MaterialValueIR::parse(compiled.definition.surfaceProgram);
    EXPECT_TRUE(ir.outputs().contains("coverage"));
    EXPECT_EQ(ir.slice(true).usage().parameterMask,1u);
    for (const auto& feature : compiled.definition.schema.features) {
        if (feature.name=="alphaMode") { EXPECT_EQ(feature.defaultValue,"mask"); }
    }
}

TEST(MaterialGraph, PositionsNamesIDsAndDefaultsDoNotChangeCodeIdentity)
{
    auto source = defaultMaterialGraph(); CompiledMaterialFrontend a,b; std::string error;
    ASSERT_TRUE(compileMaterialGraph(source,a,error)) << error;
    source["nodes"][0]["position"]={321,654}; source["nodes"][0]["label"]="Albedo";
    source["nodes"][0]["default"]={.8,.1,.1,1.}; source["nodes"][0]["id"]=40;
    source["nodes"][1]["inputs"]["baseColor"]={{"node",40}};
    std::reverse(source["nodes"].begin(),source["nodes"].end());
    ASSERT_TRUE(compileMaterialGraph(source,b,error)) << error;
    EXPECT_EQ(a.signature,b.signature); EXPECT_NE(a.definition.valueParameters,b.definition.valueParameters);
    source["nodes"][2]["slot"]=1;
    ASSERT_TRUE(compileMaterialGraph(source,b,error)) << error;
    EXPECT_NE(a.signature,b.signature);
}

TEST(MaterialGraph, RejectsInvalidPinsCyclesAndDefaultsTransactionally)
{
    CompiledMaterialFrontend good, result; std::string error;
    ASSERT_TRUE(compileMaterialGraph(defaultMaterialGraph(),good,error));
    const auto reject = [&](Json source) {
        result=good;
        EXPECT_FALSE(compileMaterialGraph(source,result,error)); EXPECT_FALSE(error.empty());
        EXPECT_EQ(result.signature,good.signature);
        EXPECT_EQ(result.definition.surfaceProgram,good.definition.surfaceProgram);
    };
    auto source=defaultMaterialGraph(); source["nodes"][1]["inputs"]["baseColor"]={{"node",2}}; reject(source);
    source=defaultMaterialGraph(); source["nodes"][2]["inputs"]["surface"]={{"node",1}}; reject(source);
    source=defaultMaterialGraph(); source["nodes"][1]["inputs"]["baseColor"]={{"node",99}}; reject(source);
    source=defaultMaterialGraph(); source["nodes"][0]["slot"]=16; reject(source);
    source=defaultMaterialGraph(); source["nodes"][0]["default"]={1,2}; reject(source);
    source=defaultMaterialGraph(); source["nodes"][0]["id"]=2; reject(source);
    source=defaultMaterialGraph(); source["version"]=2; reject(source);
    source=defaultMaterialGraph(); source["nodes"][1]["inputs"]["typo"]=0; reject(source);
    source=defaultMaterialGraph(); source["nodes"][0]=makeMaterialGraphNode("Math",1);
    source["nodes"][0]["inputs"]["a"]={{"node",1}}; reject(source);
    source=defaultMaterialGraph(); auto parameter=makeMaterialGraphNode("Parameter",4); parameter["default"]={1,1,1,1};
    source["nodes"].push_back(parameter); source["nodes"][1]["inputs"]["roughness"]={{"node",4}}; reject(source);
}

TEST(MaterialGraph, TextureNormalMathReflectionAndDeadCode)
{
    auto source=defaultMaterialGraph();
    auto texture=makeMaterialGraphNode("Texture",4); texture["texture"]="normal";
    auto normal=makeMaterialGraphNode("NormalMap",5); normal["inputs"]["value"]={{"node",4}};
    source["nodes"].push_back(texture); source["nodes"].push_back(normal);
    source["nodes"][1]["inputs"]["normalTS"]={{"node",5}};
    CompiledMaterialFrontend a,b; std::string error;
    ASSERT_TRUE(compileMaterialGraph(source,a,error)) << error;
    EXPECT_EQ(a.reflection["textureMask"],4); EXPECT_EQ(a.reflection["resources"][0],"normal");
    EXPECT_NE(a.reflection["features"].get<uint32_t>() & render::ValueNormalMapping,0u);
    auto unused=makeMaterialGraphNode("Math",6); unused["inputs"]["a"]={{"node",6}};
    source["nodes"].push_back(unused);
    ASSERT_TRUE(compileMaterialGraph(source,b,error)) << error;
    EXPECT_EQ(a.signature,b.signature);
    ASSERT_TRUE(compileSlangMaterial("Material evaluate() { return withNormal(openPBR(parameter(0),0,.35),normalMap(sampleNormal(uv(),0))); }",
        a.definition.valueParameters,b,error)) << error;
    EXPECT_EQ(a.signature,b.signature);
}

TEST(MaterialGraph, SlabMixLayerShareBackendBudgetsAndSDK)
{
    for (const auto* operation : {"Mix","Layer"}) {
        auto source=defaultMaterialGraph(true);
        auto second=makeMaterialGraphNode("Slab",4); second["inputs"]["diffuseAlbedo"]=.5;
        auto composite=makeMaterialGraphNode(operation,5);
        composite["inputs"]["a"]={{"node",2}}; composite["inputs"]["b"]={{"node",4}};
        source["nodes"].push_back(second); source["nodes"].push_back(composite);
        source["nodes"][2]["inputs"]["surface"]={{"node",5}};
        CompiledMaterialFrontend graph,text; std::string error;
        ASSERT_TRUE(compileMaterialGraph(source,graph,error)) << error;
        const std::string slabA = "physicalSlab(parameter(0),float4(.04,.04,.04,0),.35)";
        const std::string slabB = "physicalSlab(.5,float4(.04,.04,.04,0),.35)";
        const std::string expr = std::string(operation)=="Mix"
            ? "mix(" + slabA + "," + slabB + ",0)"
            : "layer(" + slabA + "," + slabB + ")";
        ASSERT_TRUE(compileSlangMaterial("Material evaluate() { return " + expr + "; }",graph.definition.valueParameters,text,error)) << error;
        EXPECT_EQ(graph.signature,text.signature); EXPECT_EQ(graph.definition.implementation,"Slab.Surface");
        source["nodes"][4]["inputs"]["b"]={{"node",5}};
        EXPECT_FALSE(compileMaterialGraph(source,text,error));
    }
    // Physical Slab modifiers + dual normal bases match between Graph and SDK.
    {
        auto source = defaultMaterialGraph(true);
        auto normalTex = makeMaterialGraphNode("Texture", 4); normalTex["texture"] = "normal";
        auto normalMap = makeMaterialGraphNode("NormalMap", 5); normalMap["inputs"]["value"] = {{"node", 4}};
        auto coat = makeMaterialGraphNode("Slab", 6);
        coat["inputs"]["diffuseAlbedo"] = 0.0;
        coat["inputs"]["f0"] = Json::array({0.04, 0.04, 0.04, 0.0});
        coat["inputs"]["roughness"] = 0.05;
        coat["inputs"]["opticalDepth"] = Json::array({0.2, 0.1, 0.05, 0.0});
        auto& base = source["nodes"][1];
        base["inputs"]["f0"] = Json::array({1.0, 0.77, 0.34, 0.0});
        base["inputs"]["f90"] = Json::array({0.95, 0.9, 0.85, 0.0});
        base["inputs"]["roughness"] = 0.3;
        base["inputs"]["anisotropy"] = 0.65;
        base["inputs"]["fuzzWeight"] = 0.25;
        base["inputs"]["fuzzColor"] = Json::array({0.8, 0.7, 0.6, 0.0});
        base["inputs"]["fuzzRoughness"] = 0.45;
        base["inputs"]["normalTS"] = {{"node", 5}};
        auto layer = makeMaterialGraphNode("Layer", 7);
        layer["inputs"]["a"] = {{"node", 6}};
        layer["inputs"]["b"] = {{"node", 2}};
        source["nodes"].push_back(normalTex);
        source["nodes"].push_back(normalMap);
        source["nodes"].push_back(coat);
        source["nodes"].push_back(layer);
        source["nodes"][2]["inputs"]["surface"] = {{"node", 7}};
        CompiledMaterialFrontend graph, sdk; std::string error;
        ASSERT_TRUE(compileMaterialGraph(source, graph, error)) << error;
        ASSERT_TRUE(compileSlangMaterial(
            "Material evaluate() {"
            "  let top = withOpticalDepth(physicalSlab(0, float4(.04,.04,.04,0), .05), float4(.2,.1,.05,0));"
            "  let base = withNormal(withFuzz(withAnisotropy(withEdgeColor(physicalSlab(parameter(0), float4(1,.77,.34,0), .3), float4(.95,.9,.85,0)), .65), .25, float4(.8,.7,.6,0), .45), normalMap(sampleNormal(uv(), 0)));"
            "  return layer(top, base);"
            "}", graph.definition.valueParameters, sdk, error)) << error;
        EXPECT_EQ(graph.signature, sdk.signature);
        EXPECT_EQ(graph.reflection["payloadBytes"], 224);
    }
    // Legacy diffuse-only slab(reflectance, opticalDepth) SDK and graph compatibility.
    {
        auto legacy = defaultMaterialGraph(true);
        legacy["nodes"][1]["inputs"] = Json{{"reflectance", {{"node", 1}}}, {"opticalDepth", 0.0}};
        CompiledMaterialFrontend graph, sdk; std::string error;
        ASSERT_TRUE(compileMaterialGraph(legacy, graph, error)) << error;
        ASSERT_TRUE(compileSlangMaterial("Material evaluate() { return slab(parameter(0), 0); }",
            graph.definition.valueParameters, sdk, error)) << error;
        EXPECT_EQ(graph.signature, sdk.signature);
    }
    CompiledMaterialFrontend result; std::string error;
    // 3-Slab depth-2 layer succeeds; depth-3 (4-deep layer) and 5-Slab trees are rejected.
    EXPECT_TRUE(compileSlangMaterial("Material evaluate() { return layer(slab(1,0),layer(slab(1,0),slab(1,0))); }",Json::object(),result,error)) << error;
    EXPECT_EQ(result.reflection["closureRecords"], 3);
    EXPECT_EQ(result.reflection["layerDepth"], 2);
    EXPECT_EQ(result.reflection["reduced"], true);
    EXPECT_FALSE(compileSlangMaterial("Material evaluate() { return layer(slab(1,0),layer(slab(1,0),layer(slab(1,0),slab(1,0)))); }",Json::object(),result,error));
    EXPECT_FALSE(compileSlangMaterial("Material evaluate() { return mix(mix(slab(.1,0),slab(.2,0),.5),mix(slab(.3,0),mix(slab(.4,0),slab(.5,0),.5),.5),.5); }",Json::object(),result,error));
}

TEST(MaterialGraph, DielectricCoatMatchesSDKAndRejectsUnsupportedLayers)
{
    auto source = defaultMaterialGraph(true);
    source["nodes"][1]["inputs"] = Json{{"reflectance", {{"node", 1}}}, {"opticalDepth", 0.0}};
    auto coat = makeMaterialGraphNode("DielectricCoat", 4);
    coat["inputs"]["thickness"] = .25;
    coat["inputs"]["absorption"] = Json::array({.2, .4, .8, 0.});
    auto layer = makeMaterialGraphNode("Layer", 5);
    layer["inputs"]["a"] = {{"node", 4}};
    layer["inputs"]["b"] = {{"node", 2}};
    source["nodes"].push_back(coat);
    source["nodes"].push_back(layer);
    source["nodes"][2]["inputs"]["surface"] = {{"node", 5}};
    CompiledMaterialFrontend graph, sdk;
    std::string error;
    ASSERT_TRUE(compileMaterialGraph(source, graph, error)) << error;
    ASSERT_TRUE(compileSlangMaterial(
        "Material evaluate() { return layer(dielectricCoat(1.5,.35,.25,float4(.2,.4,.8,0)),slab(parameter(0),0)); }",
        graph.definition.valueParameters, sdk, error)) << error;
    EXPECT_EQ(graph.signature, sdk.signature);
    EXPECT_EQ(sdk.reflection["dielectricCoat"], true);
    EXPECT_EQ(sdk.reflection["normalBasisCount"], 1);
    EXPECT_EQ(sdk.reflection["payloadBytes"], 224);
    EXPECT_EQ(sdk.reflection["reduced"], false);

    const auto compile = [&](const std::string& expression) {
        return compileSlangMaterial("Material evaluate() { return " + expression + "; }", Json::object(), sdk, error);
    };
    ASSERT_TRUE(compile("layer(withNormal(dielectricCoat(parameter(1),.5,parameter(2),parameter(3)),float4(.6,0,.8,0)),"
                       "withNormal(slab(1,0),float4(.6,0,.8,0)))")) << error;
    EXPECT_EQ(sdk.reflection["parameterMask"], 14);
    EXPECT_EQ(sdk.reflection["normalBasisCount"], 1);
    const auto reject = [&](const std::string& expression, const char* reason) {
        EXPECT_FALSE(compile(expression)) << expression;
        EXPECT_NE(error.find(reason), std::string::npos) << expression << " " << error;
    };
    const std::string top = "dielectricCoat(1.5,.35,.25,.2)";
    reject(top, "exactly one Layer");
    reject("layer(slab(.3,0)," + top + ")", "top leaf");
    reject("mix(" + top + ",slab(1,0),.5)", "exactly one Layer");
    reject("layer(" + top + ",mix(slab(.2,0),slab(.8,0),.5))", "no subtree reduction");
    reject("layer(" + top + ",physicalSlab(.5,.04,.4))", "diffuse substrate");
    reject("layer(" + top + ",withFuzz(slab(1,0),parameter(0),1,.3))", "diffuse substrate");
    reject("layer(" + top + ",withNormal(slab(1,0),float4(0,.6,.8,0)))", "share a normal basis");
    reject("layer(dielectricCoat(.99,.5,0,1),slab(1,0))", "IOR");
    reject("layer(dielectricCoat(1.5,1.1,0,1),slab(1,0))", "roughness");
    reject("layer(dielectricCoat(1.5,.5,1001,1),slab(1,0))", "thickness");
    reject("layer(dielectricCoat(1.5,.5,0,float4(0,0,1001,0)),slab(1,0))", "absorption");
}

TEST(MaterialGraph, DielectricLayerHasStrictValueInputsAndSurfaceDomain)
{
    const Json coat{{"op", "dielectricCoat"}, {"ior", 1.5}, {"roughness", .5}, {"thickness", 0}, {"absorption", .1}};
    const Json base{{"op", "slab"}, {"reflectance", 1}};
    const auto invalid = [&](const Json& a, const Json& b, const char* reason) {
        const Json source{{"version", 3}, {"outputs", Json::object()}, {"nodes", Json::object()},
            {"closure", {{"op", "layer"}, {"a", a}, {"b", b}}}};
        try {
            (void)render::MaterialValueIR::lower(source);
            FAIL() << "Invalid Layer accepted " << source.dump();
        } catch (const std::exception& e) {
            EXPECT_NE(std::string(e.what()).find(reason), std::string::npos) << e.what();
        }
    };
    auto malformed = coat;
    malformed["opticalDepth"] = .1;
    invalid(malformed, base, "Dielectric coat requires");
    malformed.erase("absorption");
    invalid(malformed, base, "Dielectric coat requires");
    malformed = coat;
    malformed["thickness"] = -1;
    invalid(malformed, base, "thickness");
    invalid(coat, Json{{"op", "fiber"}}, "projected scattering");
    invalid(coat, coat, "top leaf");
}

TEST(MaterialGraph, SDKRejectsSideEffectsUnknownSyntaxAndBudgets)
{
    CompiledMaterialFrontend result; std::string error;
    for (const char* source : {"Material evaluate() { return textureStore(0,1); }", "Material evaluate() { while (1) {} return slab(1,0); }",
        "import Evil; Material evaluate() { return slab(1,0); }", "Material evaluate() { return openPBR(parameter(16),0,1); }",
        "Material evaluate() { return openPBR(sampleCustom(8,uv(),0),0,1); }",
        "Material evaluate() { return slab(1e999,0); }", "Material evaluate() { return mix(openPBR(1,0,1),slab(1,0),.5); }",
        "Material evaluate() { return slab(1,0); } garbage", "Material evaluate() { let a=slab(1,0); return a+a; }"}) {
        EXPECT_FALSE(compileSlangMaterial(source,Json::object(),result,error)) << source; EXPECT_FALSE(error.empty());
    }
    EXPECT_FALSE(compileSlangMaterial(std::string(17000,' '),Json::object(),result,error));
    EXPECT_TRUE(compileSlangMaterial("/*sdk*/ Material evaluate() { return openPBR(float4(-.1,.2,.3,1),0,.35); }",Json::object(),result,error)) << error;
}

TEST(MaterialGraph, MathPaletteAndPackedTextureChannelsLowerToExistingIR)
{
    for (const auto* op : {"add","multiply","dot","lerp","clamp","select","sin","fract","abs","saturate","normalize"}) {
        auto graph=defaultMaterialGraph(); auto math=makeMaterialGraphNode("Math",4);
        math["operation"]=op; math["inputs"]["a"]={{"node",1}};
        graph["nodes"].push_back(math); graph["nodes"][1]["inputs"]["baseColor"]={{"node",4}};
        CompiledMaterialFrontend compiled; std::string error;
        EXPECT_TRUE(compileMaterialGraph(graph,compiled,error)) << op << ": " << error;
    }
    auto graph=defaultMaterialGraph(); auto texture=makeMaterialGraphNode("Texture",4); texture["texture"]="metallicRoughness";
    auto channel=makeMaterialGraphNode("Swizzle",5); channel["components"]="yyyy"; channel["inputs"]["value"]={{"node",4}};
    graph["nodes"].push_back(texture); graph["nodes"].push_back(channel);
    graph["nodes"][1]["inputs"]["roughness"]={{"node",5}};
    CompiledMaterialFrontend compiled,sdk; std::string error;
    ASSERT_TRUE(compileMaterialGraph(graph,compiled,error)) << error;
    ASSERT_TRUE(compileSlangMaterial("Material evaluate() { return openPBR(parameter(0),0,y(sampleMetallicRoughness(uv(),0))); }",
        compiled.definition.valueParameters,sdk,error)) << error;
    EXPECT_EQ(compiled.signature,sdk.signature);
    EXPECT_TRUE(compileSlangMaterial("Material evaluate() { let a=parameter(0)*2-1; return openPBR(lerp(a,float4(.1,.2,.3,1),.5),0,.35); }",
        Json::object(),sdk,error)) << error;
}

TEST(MaterialGraph, CoverageBaseAlphaAndInvalidStageAccess)
{
    auto graph=defaultMaterialGraph(); graph["nodes"].push_back(makeMaterialGraphNode("BaseAlpha",4));
    graph["nodes"][2]["inputs"]["coverage"]={{"node",4}};
    CompiledMaterialFrontend compiled,sdk; std::string error;
    ASSERT_TRUE(compileMaterialGraph(graph,compiled,error)) << error;
    ASSERT_TRUE(compileSlangMaterial("Material evaluate() { return surface(openPBR(parameter(0),0,.35),0,alpha()); }",
        compiled.definition.valueParameters,sdk,error)) << error;
    EXPECT_EQ(compiled.signature,sdk.signature);
    graph["nodes"][1]["inputs"]["baseColor"]={{"node",4}};
    EXPECT_FALSE(compileMaterialGraph(graph,compiled,error));
    EXPECT_NE(error.find("Coverage-only"),std::string::npos);
    EXPECT_FALSE(compileSlangMaterial("Material evaluate() { return surface(slab(1,0),0,sampleBaseColor(uv(),0)); }",
        Json::object(),compiled,error));
}

TEST(MaterialGraph, DefinitionInstanceSceneSaveReloadClosesAuthoringLoop)
{
    CompiledMaterialFrontend compiled; std::string error;
    ASSERT_TRUE(compileMaterialGraph(defaultMaterialGraph(),compiled,error)) << error;
    const auto root=std::filesystem::path(PROJECT_SOURCE_DIR)/"build/material-graph-cpu";
    std::filesystem::create_directories(root);
    { std::ofstream file(root/"Graph.materialdef"); file<<serializeMaterialDefinition(compiled.definition); }
    MaterialInstance instance; instance.definition="asset://Graph.materialdef";
    instance.valueParameters={{"0",{.2,.4,.7,1.}}};
    MaterialAssetLibrary library(root);
    ASSERT_TRUE(library.save("asset://Graph.material",instance,error)) << error;
    const auto source=std::filesystem::path(PROJECT_SOURCE_DIR)/"Asset/LookDev/OpenPBRDefault";
    std::filesystem::copy_file(source/"OpenPbrDefault.gltf",root/"Scene.gltf",std::filesystem::copy_options::overwrite_existing);
    std::filesystem::copy_file(source/"Shaderball.bin",root/"Shaderball.bin",std::filesystem::copy_options::overwrite_existing);
    std::filesystem::remove(root/"Scene.metallic_scene.json");
    scene::SceneDocument document; ASSERT_TRUE(document.load(root/"Scene.gltf"));
    ASSERT_TRUE(document.setMaterialAsset(0,"asset://Graph.material",root,error)) << error;
    EXPECT_EQ(document.materials()[0].valueProgram,compiled.definition.surfaceProgram);
    EXPECT_FLOAT_EQ(document.materials()[0].valueParameters[1],.4f);
    ASSERT_TRUE(document.save(error)) << error;
    scene::SceneDocument reloaded; ASSERT_TRUE(reloaded.load(document.documentPath()));
    EXPECT_TRUE(reloaded.documentWarning().empty()) << reloaded.documentWarning();
    EXPECT_EQ(reloaded.materials()[0].valueProgram,compiled.definition.surfaceProgram);
    EXPECT_EQ(reloaded.materials()[0].valueParameters,document.materials()[0].valueParameters);
}

TEST(MaterialGraph, ExtendedParameterSlotsMetadataAndCustomTextures)
{
    auto graph = defaultMaterialGraph(true);
    graph["nodes"][0]["slot"] = 8;
    graph["nodes"][0]["name"] = "Base Tint";
    graph["nodes"][0]["paramType"] = "color";
    graph["nodes"][0]["default"] = Json::array({0.9, 0.4, 0.2, 1.0});
    auto roughParam = makeMaterialGraphNode("Parameter", 4);
    roughParam["slot"] = 15;
    roughParam["name"] = "Micro Roughness";
    roughParam["paramType"] = "scalar";
    roughParam["min"] = 0.05;
    roughParam["max"] = 0.95;
    roughParam["default"] = Json::array({0.25, 0.25, 0.25, 0.25});
    auto customTex = makeMaterialGraphNode("Texture", 5);
    customTex["texture"] = "custom3";
    auto mulNode = makeMaterialGraphNode("Math", 6);
    mulNode["operation"] = "multiply";
    mulNode["inputs"]["a"] = {{"node", 1}};
    mulNode["inputs"]["b"] = {{"node", 5}};
    graph["nodes"].push_back(roughParam);
    graph["nodes"].push_back(customTex);
    graph["nodes"].push_back(mulNode);
    graph["nodes"][1]["inputs"]["diffuseAlbedo"] = {{"node", 6}};
    graph["nodes"][1]["inputs"]["roughness"] = {{"node", 4}};
    CompiledMaterialFrontend compiled, renamed, sdk;
    std::string error;
    ASSERT_TRUE(compileMaterialGraph(graph, compiled, error)) << error;
    EXPECT_EQ(compiled.reflection["parameterBytes"], 256);
    EXPECT_EQ(compiled.reflection["parameterMask"], (1u << 8) | (1u << 15));
    EXPECT_EQ(compiled.reflection["textureMask"], 1u << 9); // 6 standard + custom3
    ASSERT_EQ(compiled.reflection["resources"].size(), 1u);
    EXPECT_EQ(compiled.reflection["resources"][0], "custom3");
    ASSERT_EQ(compiled.definition.valueParameterMetadata.size(), 2u);
    EXPECT_EQ(compiled.definition.valueParameterMetadata[0]["slot"], 8);
    EXPECT_EQ(compiled.definition.valueParameterMetadata[0]["name"], "Base Tint");
    EXPECT_EQ(compiled.definition.valueParameterMetadata[0]["type"], "color");
    EXPECT_EQ(compiled.definition.valueParameterMetadata[1]["slot"], 15);
    EXPECT_EQ(compiled.definition.valueParameterMetadata[1]["type"], "scalar");
    // Parameter names/types/ranges must not alter canonical IR signature.
    graph["nodes"][0]["name"] = "Renamed Tint";
    graph["nodes"][3]["min"] = 0.1;
    ASSERT_TRUE(compileMaterialGraph(graph, renamed, error)) << error;
    EXPECT_EQ(compiled.signature, renamed.signature);
    // Slang SDK sampleCustom(3, uv(), 0) + parameter(8) + parameter(15) matches Graph canonical IR.
    ASSERT_TRUE(compileSlangMaterial(
        "Material evaluate() {"
        "  let albedo = multiply(parameter(8), sampleCustom(3, uv(), 0));"
        "  return physicalSlab(albedo, float4(.04,.04,.04,0), parameter(15));"
        "}", compiled.definition.valueParameters, sdk, error)) << error;
    EXPECT_EQ(compiled.signature, sdk.signature);
}

TEST(MaterialGraph, BoundedNSlabTreesAndStaticPruning)
{
    std::string error;
    // 3-Slab: Layer(Clearcoat, Mix(Gold, Velvet, parameter(2))) matches between Graph and Slang SDK.
    {
        auto graph = defaultMaterialGraph(true);
        auto& gold = graph["nodes"][1];
        gold["inputs"]["diffuseAlbedo"] = Json::array({0.0, 0.0, 0.0, 0.0});
        gold["inputs"]["f0"] = Json::array({1.0, 0.77, 0.34, 0.0});
        gold["inputs"]["roughness"] = 0.25;
        auto velvet = makeMaterialGraphNode("Slab", 4);
        velvet["inputs"]["diffuseAlbedo"] = Json::array({0.2, 0.03, 0.08, 0.0});
        velvet["inputs"]["f0"] = Json::array({0.02, 0.02, 0.02, 0.0});
        velvet["inputs"]["roughness"] = 0.8;
        velvet["inputs"]["fuzzWeight"] = 0.85;
        velvet["inputs"]["fuzzColor"] = Json::array({0.9, 0.4, 0.6, 0.0});
        velvet["inputs"]["fuzzRoughness"] = 0.45;
        auto coat = makeMaterialGraphNode("Slab", 5);
        coat["inputs"]["diffuseAlbedo"] = Json::array({0.0, 0.0, 0.0, 0.0});
        coat["inputs"]["f0"] = Json::array({0.04, 0.04, 0.04, 0.0});
        coat["inputs"]["roughness"] = 0.05;
        coat["inputs"]["opticalDepth"] = Json::array({0.1, 0.04, 0.02, 0.0});
        auto weightParam = makeMaterialGraphNode("Parameter", 6);
        weightParam["slot"] = 2;
        weightParam["default"] = Json::array({0.5, 0.5, 0.5, 0.5});
        auto mixNode = makeMaterialGraphNode("Mix", 7);
        mixNode["inputs"]["a"] = {{"node", 2}};
        mixNode["inputs"]["b"] = {{"node", 4}};
        mixNode["inputs"]["weight"] = {{"node", 6}};
        auto layerNode = makeMaterialGraphNode("Layer", 8);
        layerNode["inputs"]["a"] = {{"node", 5}};
        layerNode["inputs"]["b"] = {{"node", 7}};
        graph["nodes"].push_back(velvet);
        graph["nodes"].push_back(coat);
        graph["nodes"].push_back(weightParam);
        graph["nodes"].push_back(mixNode);
        graph["nodes"].push_back(layerNode);
        graph["nodes"][2]["inputs"]["surface"] = {{"node", 8}};
        CompiledMaterialFrontend compiled, sdk;
        ASSERT_TRUE(compileMaterialGraph(graph, compiled, error)) << error;
        EXPECT_EQ(compiled.reflection["closureRecords"], 3);
        EXPECT_EQ(compiled.reflection["operatorCount"], 2);
        EXPECT_EQ(compiled.reflection["layerDepth"], 1);
        EXPECT_EQ(compiled.reflection["reduced"], true);
        EXPECT_EQ(compiled.reflection["payloadBytes"], 224);
        ASSERT_TRUE(compileSlangMaterial(
            "Material evaluate() {"
            "  let gold = physicalSlab(0, float4(1,.77,.34,0), .25);"
            "  let velvet = withFuzz(physicalSlab(float4(.2,.03,.08,0), float4(.02,.02,.02,0), .8), .85, float4(.9,.4,.6,0), .45);"
            "  let coat = withOpticalDepth(physicalSlab(0, float4(.04,.04,.04,0), .05), float4(.1,.04,.02,0));"
            "  return layer(coat, mix(gold, velvet, parameter(2)));"
            "}", compiled.definition.valueParameters, sdk, error)) << error;
        EXPECT_EQ(compiled.signature, sdk.signature);
    }
    // 4-Slab: Mix(Layer(CoatA, MetalA), Layer(CoatB, DiffuseB), weight).
    {
        CompiledMaterialFrontend fourSlab;
        ASSERT_TRUE(compileSlangMaterial(
            "Material evaluate() {"
            "  let a = layer(physicalSlab(0, float4(.04,.04,.04,0), .05), physicalSlab(0, float4(1,.77,.34,0), .25));"
            "  let b = layer(physicalSlab(0, float4(.04,.04,.04,0), .1), physicalSlab(float4(.6,.2,.1,0), float4(.02,.02,.02,0), .7));"
            "  return mix(a, b, parameter(0));"
            "}", Json::object(), fourSlab, error)) << error;
        EXPECT_EQ(fourSlab.reflection["closureRecords"], 4);
        EXPECT_EQ(fourSlab.reflection["operatorCount"], 3);
        EXPECT_EQ(fourSlab.reflection["layerDepth"], 1);
        EXPECT_EQ(fourSlab.reflection["reduced"], true);
        EXPECT_EQ(fourSlab.reflection["payloadBytes"], 224);
    }
    // Static pruning: constant weight 0/1 and empty zero top-layer collapse to SingleSlabClosure.
    {
        CompiledMaterialFrontend directA, directB, pruned0, pruned1, prunedEmptyLayer;
        ASSERT_TRUE(compileSlangMaterial("Material evaluate() { return slab(float4(.2,.4,.6,0), 0); }", Json::object(), directA, error)) << error;
        ASSERT_TRUE(compileSlangMaterial("Material evaluate() { return slab(float4(.8,.1,.2,0), 0); }", Json::object(), directB, error)) << error;
        ASSERT_TRUE(compileSlangMaterial("Material evaluate() { return mix(slab(float4(.2,.4,.6,0), 0), slab(float4(.8,.1,.2,0), 0), 0); }", Json::object(), pruned0, error)) << error;
        ASSERT_TRUE(compileSlangMaterial("Material evaluate() { return mix(slab(float4(.2,.4,.6,0), 0), slab(float4(.8,.1,.2,0), 0), 1); }", Json::object(), pruned1, error)) << error;
        ASSERT_TRUE(compileSlangMaterial("Material evaluate() { return layer(slab(0, 0), slab(float4(.8,.1,.2,0), 0)); }", Json::object(), prunedEmptyLayer, error)) << error;
        EXPECT_EQ(pruned0.signature, directA.signature);
        EXPECT_EQ(pruned0.reflection["closureRecords"], 1);
        EXPECT_EQ(pruned0.reflection["payloadBytes"], 112);
        EXPECT_EQ(pruned1.signature, directB.signature);
        EXPECT_EQ(prunedEmptyLayer.signature, directB.signature);
    }
}

TEST(MaterialGraph, ExtendedMathNoise2DOpenPBRInputsAndSourceGraphPersistence)
{
    std::string error;
    // All newly added Math ops compile cleanly.
    for (const auto* op : {"subtract", "divide", "pow", "min", "max", "step", "cos", "sqrt", "exp",
            "floor", "oneMinus", "smoothstep", "cross", "reflect", "length", "distance", "vec3", "append"}) {
        auto graph = defaultMaterialGraph();
        auto math = makeMaterialGraphNode("Math", 4);
        math["operation"] = op;
        math["inputs"]["a"] = {{"node", 1}};
        math["inputs"]["b"] = 0.5;
        math["inputs"]["t"] = 0.75;
        graph["nodes"].push_back(math);
        graph["nodes"][1]["inputs"]["baseColor"] = {{"node", 4}};
        CompiledMaterialFrontend compiled;
        EXPECT_TRUE(compileMaterialGraph(graph, compiled, error)) << op << ": " << error;
    }
    // Procedural Noise2D + Smoothstep matches between Graph and Slang SDK, and works in Coverage.
    {
        auto graph = defaultMaterialGraph(true);
        auto noise = makeMaterialGraphNode("Noise2D", 4);
        noise["inputs"]["scale"] = 8.0;
        auto smooth = makeMaterialGraphNode("Math", 5);
        smooth["operation"] = "smoothstep";
        smooth["inputs"]["a"] = 0.3;
        smooth["inputs"]["b"] = 0.7;
        smooth["inputs"]["t"] = {{"node", 4}};
        graph["nodes"].push_back(noise);
        graph["nodes"].push_back(smooth);
        graph["nodes"][1]["inputs"]["diffuseAlbedo"] = {{"node", 5}};
        graph["nodes"][2]["inputs"]["coverage"] = {{"node", 5}};
        CompiledMaterialFrontend compiled, sdk;
        ASSERT_TRUE(compileMaterialGraph(graph, compiled, error)) << error;
        ASSERT_TRUE(compileSlangMaterial(
            "Material evaluate() {"
            "  let m = smoothstep(.3, .7, noise2D(uv(), 8));"
            "  return surface(physicalSlab(m, float4(.04,.04,.04,0), .35), 0, m);"
            "}", compiled.definition.valueParameters, sdk, error)) << error;
        EXPECT_EQ(compiled.signature, sdk.signature);
        EXPECT_FALSE(compiled.definition.materialGraphSource.empty());
        // Source graph persists across MaterialDefinition serialize/deserialize round-trip.
        MaterialDefinition decoded;
        ASSERT_TRUE(deserializeMaterialDefinition(serializeMaterialDefinition(compiled.definition), decoded, error)) << error;
        EXPECT_EQ(Json::parse(decoded.materialGraphSource), graph);
    }
    // Extended OpenPBR node inputs (coatIOR, fuzz, anisotropy) match Slang SDK modifiers.
    {
        auto graph = defaultMaterialGraph(false);
        graph["nodes"][1]["inputs"]["coatIOR"] = 1.8;
        graph["nodes"][1]["inputs"]["fuzzWeight"] = 0.4;
        graph["nodes"][1]["inputs"]["fuzzColor"] = Json::array({0.9, 0.6, 0.4, 0.0});
        graph["nodes"][1]["inputs"]["fuzzRoughness"] = 0.35;
        graph["nodes"][1]["inputs"]["specularAnisotropy"] = 0.5;
        CompiledMaterialFrontend compiled, sdk;
        ASSERT_TRUE(compileMaterialGraph(graph, compiled, error)) << error;
        ASSERT_TRUE(compileSlangMaterial(
            "Material evaluate() {"
            "  let base = openPBR(parameter(0), 0, .35);"
            "  return withCoatIOR(withFuzz(withAnisotropy(base, .5), .4, float4(.9,.6,.4,0), .35), 1.8);"
            "}", compiled.definition.valueParameters, sdk, error)) << error;
        EXPECT_EQ(compiled.signature, sdk.signature);
    }
}

TEST(MaterialGraph, SubstancePortLibraryCompilesResolvesAndLoadsShowcase)
{
    const auto projectRoot = std::filesystem::path(PROJECT_SOURCE_DIR);
    const auto libraryRoot = projectRoot / "Asset/Materials/SubstancePort";
    const auto indexPath = libraryRoot / "LibraryIndex.json";
    ASSERT_TRUE(std::filesystem::exists(indexPath)) << indexPath.string();

    Json indexDoc;
    {
        std::ifstream file(indexPath);
        ASSERT_TRUE(file.good());
        file >> indexDoc;
    }
    ASSERT_TRUE(indexDoc.contains("materials") && indexDoc["materials"].is_array());
    ASSERT_EQ(indexDoc["materials"].size(), 12u);

    MaterialAssetLibrary library(libraryRoot);
    size_t reducedTreeCount = 0;
    for (const auto& entry : indexDoc["materials"]) {
        const std::string name = entry.at("name").get<std::string>();
        const auto graphPath = libraryRoot / (name + ".materialgraph");
        ASSERT_TRUE(std::filesystem::exists(graphPath)) << name;

        Json graphDoc;
        {
            std::ifstream file(graphPath);
            ASSERT_TRUE(file.good()) << name;
            file >> graphDoc;
        }

        CompiledMaterialFrontend compiled;
        std::string error;
        ASSERT_TRUE(compileMaterialGraph(graphDoc, compiled, error)) << name << ": " << error;
        EXPECT_FALSE(compiled.definition.materialGraphSource.empty()) << name;
        if (compiled.reflection.value("reduced", false)) {
            ++reducedTreeCount;
        }

        ResolvedMaterialInstance resolved;
        ASSERT_TRUE(library.resolve("asset://" + name + ".material", resolved, error)) << name << ": " << error;
        EXPECT_EQ(resolved.definition.surfaceProgram, compiled.definition.surfaceProgram) << name;
        EXPECT_FALSE(resolved.definition.materialGraphSource.empty()) << name;
        EXPECT_GE(resolved.definition.valueParameterMetadata.size(), 4u) << name;
    }
    EXPECT_GE(reducedTreeCount, 1u);

    const auto showcasePath = projectRoot / "Asset/LookDev/SubstanceShowcase/SubstanceShowcase.metallic_scene.json";
    ASSERT_TRUE(std::filesystem::exists(showcasePath)) << showcasePath.string();
    scene::SceneDocument document;
    ASSERT_TRUE(document.loadDeferredMeshlets(showcasePath, {}));
    EXPECT_TRUE(document.valid());
    EXPECT_TRUE(document.documentWarning().empty()) << document.documentWarning();
    ASSERT_EQ(document.materials().size(), 12u);
    for (const auto& mat : document.materials()) {
        EXPECT_FALSE(mat.valueProgram.empty()) << mat.name;
        EXPECT_FALSE(mat.materialGraphSource.empty()) << mat.name;
        EXPECT_GE(mat.valueParameterMetadata.size(), 4u) << mat.name;
    }
}

TEST(MaterialGraph, ClothLookDevLibraryCompilesResolvesAndLoadsShowcase)
{
    const auto projectRoot = std::filesystem::path(PROJECT_SOURCE_DIR);
    const auto libraryRoot = projectRoot / "Asset/Materials/ClothLibrary";
    const auto indexPath = libraryRoot / "LibraryIndex.json";
    ASSERT_TRUE(std::filesystem::exists(indexPath)) << indexPath.string();

    Json indexDoc;
    {
        std::ifstream file(indexPath);
        ASSERT_TRUE(file.good());
        file >> indexDoc;
    }
    ASSERT_TRUE(indexDoc.contains("materials") && indexDoc["materials"].is_array());
    ASSERT_EQ(indexDoc["materials"].size(), 8u);

    MaterialAssetLibrary library(libraryRoot);
    size_t reducedTreeCount = 0;
    size_t alphaCutoutCount = 0;
    for (const auto& entry : indexDoc["materials"]) {
        const std::string name = entry.at("name").get<std::string>();
        const bool expectCutout = entry.value("alphaCutout", false);
        const auto graphPath = libraryRoot / (name + ".materialgraph");
        ASSERT_TRUE(std::filesystem::exists(graphPath)) << name;

        Json graphDoc;
        {
            std::ifstream file(graphPath);
            ASSERT_TRUE(file.good()) << name;
            file >> graphDoc;
        }

        CompiledMaterialFrontend compiled;
        std::string error;
        ASSERT_TRUE(compileMaterialGraph(graphDoc, compiled, error)) << name << ": " << error;
        EXPECT_FALSE(compiled.definition.materialGraphSource.empty()) << name;
        if (compiled.reflection.value("reduced", false)) {
            ++reducedTreeCount;
        }

        const auto ir = render::MaterialValueIR::parse(compiled.definition.surfaceProgram);
        if (expectCutout) {
            EXPECT_TRUE(ir.outputs().contains("coverage")) << name;
            ++alphaCutoutCount;
        }

        ResolvedMaterialInstance resolved;
        ASSERT_TRUE(library.resolve("asset://" + name + ".material", resolved, error)) << name << ": " << error;
        EXPECT_EQ(resolved.definition.surfaceProgram, compiled.definition.surfaceProgram) << name;
        EXPECT_FALSE(resolved.definition.materialGraphSource.empty()) << name;
        EXPECT_GE(resolved.definition.valueParameterMetadata.size(), 5u) << name;
        EXPECT_TRUE(resolved.features.value("doubleSided", false)) << name;
        if (expectCutout) {
            EXPECT_EQ(resolved.features.value("alphaMode", std::string{}), "mask") << name;
        }
    }
    EXPECT_GE(reducedTreeCount, 1u);
    EXPECT_GE(alphaCutoutCount, 1u);

    const auto showcasePath = projectRoot / "Asset/LookDev/ClothShowcase/ClothShowcase.metallic_scene.json";
    ASSERT_TRUE(std::filesystem::exists(showcasePath)) << showcasePath.string();
    scene::SceneDocument document;
    ASSERT_TRUE(document.loadDeferredMeshlets(showcasePath, {}));
    EXPECT_TRUE(document.valid());
    EXPECT_TRUE(document.documentWarning().empty()) << document.documentWarning();
    ASSERT_EQ(document.materials().size(), 9u);
    for (size_t i = 0; i < 8u; ++i) {
        const auto& mat = document.materials()[i];
        EXPECT_FALSE(mat.valueProgram.empty()) << mat.name;
        EXPECT_FALSE(mat.materialGraphSource.empty()) << mat.name;
        EXPECT_TRUE(mat.doubleSided) << mat.name;
        EXPECT_GE(mat.valueParameterMetadata.size(), 5u) << mat.name;
    }
}

TEST(MaterialGraph, ClearcoatShowcaseCompilesResolvesAndLoads)
{
    const auto projectRoot = std::filesystem::path(PROJECT_SOURCE_DIR);
    const auto libraryRoot = projectRoot / "Asset/Materials/ClearcoatLibrary";
    const auto indexPath = libraryRoot / "LibraryIndex.json";
    ASSERT_TRUE(std::filesystem::exists(indexPath)) << indexPath.string();

    Json indexDoc;
    {
        std::ifstream file(indexPath);
        ASSERT_TRUE(file.good());
        file >> indexDoc;
    }
    ASSERT_TRUE(indexDoc.contains("materials") && indexDoc["materials"].is_array());
    ASSERT_EQ(indexDoc["materials"].size(), 8u);

    MaterialAssetLibrary library(libraryRoot);
    size_t reducedTreeCount = 0;
    for (const auto& entry : indexDoc["materials"]) {
        const std::string name = entry.at("name").get<std::string>();
        const auto graphPath = libraryRoot / (name + ".materialgraph");
        ASSERT_TRUE(std::filesystem::exists(graphPath)) << name;

        Json graphDoc;
        {
            std::ifstream file(graphPath);
            ASSERT_TRUE(file.good()) << name;
            file >> graphDoc;
        }

        CompiledMaterialFrontend compiled;
        std::string error;
        ASSERT_TRUE(compileMaterialGraph(graphDoc, compiled, error)) << name << ": " << error;
        EXPECT_EQ(compiled.reflection.value("closureFamily", 0), 1) << name;
        EXPECT_GE(compiled.reflection.value("closureRecords", 0), 2) << name;
        EXPECT_FALSE(compiled.definition.materialGraphSource.empty()) << name;
        if (compiled.reflection.value("reduced", false)) {
            ++reducedTreeCount;
        }

        ResolvedMaterialInstance resolved;
        ASSERT_TRUE(library.resolve("asset://" + name + ".material", resolved, error)) << name << ": " << error;
        EXPECT_EQ(resolved.definition.surfaceProgram, compiled.definition.surfaceProgram) << name;
        EXPECT_FALSE(resolved.definition.materialGraphSource.empty()) << name;
        EXPECT_GE(resolved.definition.valueParameterMetadata.size(), 5u) << name;
    }
    EXPECT_GE(reducedTreeCount, 1u);

    const auto showcasePath = projectRoot / "Asset/LookDev/ClearcoatShowcase/ClearcoatShowcase.metallic_scene.json";
    ASSERT_TRUE(std::filesystem::exists(showcasePath)) << showcasePath.string();
    scene::SceneDocument document;
    ASSERT_TRUE(document.loadDeferredMeshlets(showcasePath, {}));
    EXPECT_TRUE(document.valid());
    EXPECT_TRUE(document.documentWarning().empty()) << document.documentWarning();
    ASSERT_EQ(document.materials().size(), 9u);
    for (size_t i = 0; i < 8u; ++i) {
        const auto& mat = document.materials()[i];
        EXPECT_FALSE(mat.valueProgram.empty()) << mat.name;
        EXPECT_FALSE(mat.materialGraphSource.empty()) << mat.name;
        EXPECT_GE(mat.valueParameterMetadata.size(), 5u) << mat.name;
    }
}

TEST(MaterialGraph, ThinFabricBlendOutputCompilesWithoutChangingCodeIdentity)
{
    CompiledMaterialFrontend baseCompiled, blendCompiled, veilCompiled;
    std::string error;

    auto baseGraph = defaultMaterialGraph();
    ASSERT_TRUE(compileMaterialGraph(baseGraph, baseCompiled, error)) << error;

    auto blendGraph = baseGraph;
    blendGraph["nodes"][2]["alphaMode"] = "blend";
    blendGraph["nodes"][2]["thinFabricGrazing"] = 1.5;
    blendGraph["nodes"][2]["thinFabricDenier"] = 80.0;
    ASSERT_TRUE(compileMaterialGraph(blendGraph, blendCompiled, error)) << error;

    // Grazing strength & denier are material data defaults, not shader code variants.
    EXPECT_EQ(blendCompiled.signature, baseCompiled.signature);
    EXPECT_EQ(blendCompiled.definition.implementation, "OpenPBR.Value");
    bool sawBlend = false, sawGrazing = false, sawDenier = false;
    for (const auto& feature : blendCompiled.definition.schema.features) {
        if (feature.name == "alphaMode") {
            EXPECT_EQ(feature.defaultValue, "blend");
            sawBlend = true;
        }
    }
    for (const auto& param : blendCompiled.definition.schema.parameters) {
        if (param.name == "thinFabricGrazing") {
            EXPECT_DOUBLE_EQ(param.defaultValue.get<double>(), 1.5);
            sawGrazing = true;
        } else if (param.name == "thinFabricDenier") {
            EXPECT_DOUBLE_EQ(param.defaultValue.get<double>(), 80.0);
            sawDenier = true;
        }
    }
    EXPECT_TRUE(sawBlend && sawGrazing && sawDenier);
    EXPECT_EQ(blendCompiled.reflection["thinFabric"]["alphaMode"], "blend");
    EXPECT_DOUBLE_EQ(blendCompiled.reflection["thinFabric"]["denier"].get<double>(), 80.0);

    // Lowering a BLEND OpenPBR.Value graph produces a valid RenderMaterial with matching grazing/denier.
    ResolvedMaterialInstance resolved;
    resolved.definition = blendCompiled.definition;
    resolved.valueParameters = blendCompiled.definition.valueParameters;
    for (const auto& p : resolved.definition.schema.parameters) { resolved.parameters[p.name] = p.defaultValue; }
    for (const auto& r : resolved.definition.schema.resources) { resolved.resources[r.name] = r.defaultValue; }
    for (const auto& f : resolved.definition.schema.features) { resolved.features[f.name] = f.defaultValue; }
    scene::RenderMaterial lowered;
    ASSERT_TRUE(lowerMaterialInstance(resolved, {}, lowered, error)) << error;
    EXPECT_EQ(lowered.alphaMode, "BLEND");
    EXPECT_FLOAT_EQ(lowered.thinFabricGrazing, 1.5f);
    EXPECT_FLOAT_EQ(lowered.thinFabricDenier, 80.0f);

    // White veil preset compiles cleanly and preserves signature.
    auto veilGraph = baseGraph;
    veilGraph["nodes"][2]["alphaMode"] = "blend";
    veilGraph["nodes"][2]["thinFabricGrazing"] = 0.25;
    veilGraph["nodes"][2]["thinFabricDenier"] = 0.0;
    ASSERT_TRUE(compileMaterialGraph(veilGraph, veilCompiled, error)) << error;
    EXPECT_EQ(veilCompiled.signature, baseCompiled.signature);

    // Legacy Output node omitting alphaMode/thinFabricGrazing/thinFabricDenier compiles to defaults.
    auto legacyGraph = baseGraph;
    legacyGraph["nodes"][2].erase("alphaMode");
    legacyGraph["nodes"][2].erase("thinFabricGrazing");
    legacyGraph["nodes"][2].erase("thinFabricDenier");
    CompiledMaterialFrontend legacyCompiled;
    ASSERT_TRUE(compileMaterialGraph(legacyGraph, legacyCompiled, error)) << error;
    EXPECT_EQ(legacyCompiled.signature, baseCompiled.signature);

    // Reject custom Coverage IR on alphaMode=blend and out-of-range grazing/denier.
    auto badCoverage = blendGraph;
    badCoverage["nodes"][2]["inputs"]["coverage"] = {{"node", 1}};
    EXPECT_FALSE(compileMaterialGraph(badCoverage, veilCompiled, error));

    auto badGrazing = blendGraph;
    badGrazing["nodes"][2]["thinFabricGrazing"] = 5.0;
    EXPECT_FALSE(compileMaterialGraph(badGrazing, veilCompiled, error));

    auto badDenier = blendGraph;
    badDenier["nodes"][2]["thinFabricDenier"] = 200.0;
    EXPECT_FALSE(compileMaterialGraph(badDenier, veilCompiled, error));
}

namespace {
std::filesystem::path writeMultiMaterialTestGltf(const std::filesystem::path& dir,
    const std::string& stem, const std::vector<std::string>& materialNames)
{
    std::filesystem::create_directories(dir);
    const auto binName = stem + ".bin";
    const auto binPath = dir / binName;
    const auto gltfPath = dir / (stem + ".gltf");
    const std::array<float, 9> positions{0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f};
    const std::array<float, 9> normals{0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f};
    const std::array<uint16_t, 3> indices{0, 1, 2};
    {
        std::ofstream bin(binPath, std::ios::binary | std::ios::trunc);
        bin.write(reinterpret_cast<const char*>(positions.data()), sizeof(positions));
        bin.write(reinterpret_cast<const char*>(normals.data()), sizeof(normals));
        bin.write(reinterpret_cast<const char*>(indices.data()), sizeof(indices));
    }
    Json materials = Json::array();
    Json primitives = Json::array();
    for (size_t i = 0; i < materialNames.size(); ++i) {
        const double shade = 0.2 + 0.6 * double(i) / double(std::max<size_t>(materialNames.size(), 1));
        materials.push_back({
            {"name", materialNames[i]},
            {"pbrMetallicRoughness", {
                {"baseColorFactor", {shade, 0.4, 1.0 - shade * 0.5, 1.0}},
                {"metallicFactor", 0.0},
                {"roughnessFactor", 0.3 + 0.1 * double(i % 5)},
            }},
        });
        primitives.push_back({
            {"attributes", {{"POSITION", 0}, {"NORMAL", 1}}},
            {"indices", 2},
            {"material", i},
        });
    }
    Json gltf{
        {"asset", {{"version", "2.0"}}},
        {"scene", 0},
        {"scenes", {{{"nodes", {0}}}}},
        {"nodes", {{{"mesh", 0}, {"name", "MultiMaterialModel"}}}},
        {"materials", std::move(materials)},
        {"meshes", {{{"primitives", std::move(primitives)}}}},
        {"buffers", {{{"uri", binName}, {"byteLength", 78}}}},
        {"bufferViews", {
            {{"buffer", 0}, {"byteOffset", 0}, {"byteLength", 36}, {"target", 34962}},
            {{"buffer", 0}, {"byteOffset", 36}, {"byteLength", 36}, {"target", 34962}},
            {{"buffer", 0}, {"byteOffset", 72}, {"byteLength", 6}, {"target", 34963}}}},
        {"accessors", {
            {{"bufferView", 0}, {"componentType", 5126}, {"count", 3}, {"type", "VEC3"},
             {"min", {0.0, 0.0, 0.0}}, {"max", {1.0, 1.0, 0.0}}},
            {{"bufferView", 1}, {"componentType", 5126}, {"count", 3}, {"type", "VEC3"}},
            {{"bufferView", 2}, {"componentType", 5123}, {"count", 3}, {"type", "SCALAR"}}}},
    };
    std::ofstream(gltfPath, std::ios::binary | std::ios::trunc) << gltf.dump(2);
    std::filesystem::remove(dir / (stem + ".metallic_scene.json"));
    return gltfPath;
}

struct ScopedTempDirectory
{
    std::filesystem::path path;
    explicit ScopedTempDirectory(const std::string& tag)
        : path(std::filesystem::temp_directory_path() / ("metallic_m5_" + tag))
    {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
        std::filesystem::create_directories(path);
    }
    ~ScopedTempDirectory()
    {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
};
} // namespace

TEST(MaterialGraph, MultiMaterialApplyAndAtomicUndo)
{
    ScopedTempDirectory tmp("multi_apply_undo");
    const auto gltfPath = writeMultiMaterialTestGltf(tmp.path, "MultiMat",
        {"MatAlpha", "MatBeta", "MatGamma", "MatDelta"});
    scene::SceneDocument doc;
    ASSERT_TRUE(doc.load(gltfPath)) << doc.lastLoadResult().error;
    ASSERT_EQ(doc.materials().size(), 4u);

    const std::vector<scene::RenderMaterial> originals(doc.materials().begin(), doc.materials().end());

    // Compile a CustomClosure (OrenNayar) graph with 2 named parameters and apply to all 4 materials at once.
    Json graph{
        {"type", "Metallic.MaterialGraph"},
        {"version", 1},
        {"nodes", Json::array({
            makeMaterialGraphNode("Parameter", 1),
            makeMaterialGraphNode("Parameter", 2),
            makeMaterialGraphNode("CustomClosure", 3),
            makeMaterialGraphNode("Output", 4),
        })},
        {"output", 4},
    };
    graph["nodes"][0]["slot"] = 0;
    graph["nodes"][0]["name"] = "Clay Albedo";
    graph["nodes"][0]["paramType"] = "color";
    graph["nodes"][0]["default"] = Json::array({0.72, 0.36, 0.24, 0.0});
    graph["nodes"][1]["slot"] = 1;
    graph["nodes"][1]["name"] = "Clay Roughness";
    graph["nodes"][1]["paramType"] = "scalar";
    graph["nodes"][1]["default"] = Json::array({0.85, 0.85, 0.85, 0.85});
    graph["nodes"][2]["closure"] = "OrenNayar";
    graph["nodes"][2]["inputs"]["diffuseAlbedo"] = {{"node", 1}};
    graph["nodes"][2]["inputs"]["roughness"] = {{"node", 2}};
    graph["nodes"][3]["inputs"]["surface"] = {{"node", 3}};

    CompiledMaterialFrontend compiled;
    std::string error;
    ASSERT_TRUE(compileMaterialGraph(graph, compiled, error)) << error;

    const std::array<int32_t, 4> allTargets{0, 1, 2, 3};
    MaterialBatchApplyTransaction tx;
    ASSERT_TRUE(applyCompiledMaterialToScene(doc, allTargets, compiled, tx, error)) << error;
    ASSERT_EQ(tx.before.size(), 4u);
    ASSERT_EQ(tx.after.size(), 4u);
    for (int32_t i = 0; i < 4; ++i) {
        EXPECT_EQ(doc.materials()[i].valueProgram, compiled.definition.surfaceProgram);
        EXPECT_FALSE(doc.materials()[i].materialGraphSource.empty());
        EXPECT_FLOAT_EQ(doc.materials()[i].valueParameters[0], 0.72f);
        EXPECT_FLOAT_EQ(doc.materials()[i].valueParameters[4], 0.85f);
        EXPECT_EQ(doc.materials()[i].valueParameterMetadata.size(), 2u);
        EXPECT_FALSE(scene::materialPropertiesEqual(doc.materials()[i], originals[i]));
    }

    // Persisted scene retains all N applied materials.
    ASSERT_TRUE(doc.save(error)) << error;
    scene::SceneDocument reloaded;
    ASSERT_TRUE(reloaded.load(doc.documentPath())) << reloaded.lastLoadResult().error;
    ASSERT_EQ(reloaded.materials().size(), 4u);
    for (int32_t i = 0; i < 4; ++i) {
        EXPECT_EQ(reloaded.materials()[i].valueProgram, compiled.definition.surfaceProgram);
        EXPECT_EQ(reloaded.materials()[i].valueParameters, doc.materials()[i].valueParameters);
    }

    // Single atomic undo rolls back all 4 materials identically.
    ASSERT_TRUE(undoMaterialBatchApply(doc, tx, error)) << error;
    for (int32_t i = 0; i < 4; ++i) {
        EXPECT_TRUE(scene::materialPropertiesEqual(doc.materials()[i], originals[i])) << "Material " << i;
    }

    // Single atomic redo re-applies all 4 materials identically.
    ASSERT_TRUE(redoMaterialBatchApply(doc, tx, error)) << error;
    for (int32_t i = 0; i < 4; ++i) {
        EXPECT_TRUE(scene::materialPropertiesEqual(doc.materials()[i], tx.after[i].properties)) << "Material " << i;
    }
    ASSERT_TRUE(undoMaterialBatchApply(doc, tx, error)) << error;

    // Atomicity on failure: out-of-range index leaves all materials untouched.
    const std::array<int32_t, 3> badIndexTargets{0, 1, 99};
    MaterialBatchApplyTransaction failedTx;
    EXPECT_FALSE(applyCompiledMaterialToScene(doc, badIndexTargets, compiled, failedTx, error));
    EXPECT_NE(error.find("Material[99]"), std::string::npos) << error;
    for (int32_t i = 0; i < 4; ++i) {
        EXPECT_TRUE(scene::materialPropertiesEqual(doc.materials()[i], originals[i]));
    }

    // Atomicity on failure: one incompatible material (unlit) rejects the entire batch and pinpoints it.
    auto unlitMat = doc.materials()[2];
    unlitMat.unlit = true;
    ASSERT_TRUE(doc.setMaterialProperties(2, unlitMat));
    EXPECT_FALSE(applyCompiledMaterialToScene(doc, allTargets, compiled, failedTx, error));
    EXPECT_NE(error.find("Material[2]"), std::string::npos) << error;
    EXPECT_NE(error.find("MatGamma"), std::string::npos) << error;
    EXPECT_TRUE(scene::materialPropertiesEqual(doc.materials()[0], originals[0]));
    EXPECT_TRUE(scene::materialPropertiesEqual(doc.materials()[1], originals[1]));
    EXPECT_TRUE(scene::materialPropertiesEqual(doc.materials()[3], originals[3]));
}

TEST(MaterialGraph, SceneBatchCompileExportsAllMaterialsAndPinpointsFailure)
{
    ScopedTempDirectory tmp("scene_batch_compile");
    const auto gltfPath = writeMultiMaterialTestGltf(tmp.path, "BatchScene",
        {"ClayWall", "BrushedBrass", "PlainMat"});
    scene::SceneDocument doc;
    ASSERT_TRUE(doc.load(gltfPath)) << doc.lastLoadResult().error;

    // Apply two distinct graphs to materials 0 and 1, leave material 2 as default OpenPBR.
    CompiledMaterialFrontend clayCompiled, brassCompiled;
    std::string error;
    auto clayGraph = defaultMaterialGraph(true);
    clayGraph["nodes"][1] = makeMaterialGraphNode("CustomClosure", 2);
    clayGraph["nodes"][1]["closure"] = "OrenNayar";
    clayGraph["nodes"][1]["inputs"]["diffuseAlbedo"] = {{"node", 1}};
    clayGraph["nodes"][1]["inputs"]["roughness"] = 0.85;
    ASSERT_TRUE(compileMaterialGraph(clayGraph, clayCompiled, error)) << error;

    auto brassGraph = defaultMaterialGraph(false);
    brassGraph["nodes"][0]["default"] = Json::array({0.88, 0.72, 0.35, 1.0});
    brassGraph["nodes"][1]["inputs"]["metallic"] = 1.0;
    brassGraph["nodes"][1]["inputs"]["roughness"] = 0.25;
    ASSERT_TRUE(compileMaterialGraph(brassGraph, brassCompiled, error)) << error;

    MaterialBatchApplyTransaction tx0, tx1;
    const int32_t idx0 = 0, idx1 = 1;
    ASSERT_TRUE(applyCompiledMaterialToScene(doc, {&idx0, 1}, clayCompiled, tx0, error)) << error;
    ASSERT_TRUE(applyCompiledMaterialToScene(doc, {&idx1, 1}, brassCompiled, tx1, error)) << error;
    ASSERT_TRUE(doc.save(error)) << error;

    // Batch compile the multi-material .metallic_scene.json.
    const auto outDir = tmp.path / "scene_export";
    SceneMaterialBatchCompileResult batchResult;
    ASSERT_TRUE(compileSceneMaterialsBatch(doc.documentPath(), outDir, batchResult, error)) << error;
    ASSERT_EQ(batchResult.materials.size(), 3u);
    EXPECT_TRUE(std::filesystem::exists(batchResult.manifestPath));
    EXPECT_EQ(batchResult.materials[0].materialName, "ClayWall");
    EXPECT_EQ(batchResult.materials[1].materialName, "BrushedBrass");
    EXPECT_EQ(batchResult.materials[2].materialName, "PlainMat");
    EXPECT_EQ(batchResult.materials[0].signature, clayCompiled.signature);
    EXPECT_EQ(batchResult.materials[1].signature, brassCompiled.signature);
    for (const auto& entry : batchResult.materials) {
        EXPECT_TRUE(std::filesystem::exists(entry.definitionPath));
        EXPECT_TRUE(std::filesystem::exists(entry.instancePath));
        EXPECT_TRUE(std::filesystem::exists(entry.reflectionPath));
        std::ifstream defFile(entry.definitionPath);
        std::string defText{std::istreambuf_iterator<char>(defFile), std::istreambuf_iterator<char>()};
        MaterialDefinition parsedDef;
        EXPECT_TRUE(deserializeMaterialDefinition(defText, parsedDef, error)) << error;
        std::ifstream reflFile(entry.reflectionPath);
        const Json refl = Json::parse(reflFile);
        EXPECT_EQ(refl.at("materialIndex").get<uint32_t>(), entry.materialIndex);
        EXPECT_EQ(refl.at("materialName").get<std::string>(), entry.materialName);
    }

    // Batch manifest JSON with mixed Graph + SDK + ValueIR entries.
    const auto manifestPath = tmp.path / "Mixed.batch.json";
    {
        const Json manifest{
            {"type", "Metallic.MaterialSceneBatch"},
            {"version", 1},
            {"materials", Json::array({
                {{"name", "GraphClay"}, {"graph", clayGraph}},
                {{"name", "SdkClay"},
                 {"slang", "import MaterialAuthoringSDK; Material evaluate() { return customClosure(\"OrenNayar\", parameter(0), 0.85); }"},
                 {"parameters", {{"0", {0.18, 0.18, 0.18, 1.0}}}}},
            })},
        };
        std::ofstream(manifestPath, std::ios::binary | std::ios::trunc) << manifest.dump(2);
    }
    const auto mixedOutDir = tmp.path / "mixed_export";
    SceneMaterialBatchCompileResult mixedResult;
    ASSERT_TRUE(compileSceneMaterialsBatch(manifestPath, mixedOutDir, mixedResult, error)) << error;
    ASSERT_EQ(mixedResult.materials.size(), 2u);
    EXPECT_EQ(mixedResult.materials[0].signature, mixedResult.materials[1].signature);

    // Failing multi-material batch pinpoints exact failing material and writes ZERO partial outputs.
    const auto badBatchPath = tmp.path / "Bad.batch.json";
    {
        const Json badBatch{
            {"type", "Metallic.MaterialSceneBatch"},
            {"version", 1},
            {"materials", Json::array({
                {{"name", "ValidClay"}, {"graph", clayGraph}},
                {{"name", "BrokenAlloy"}, {"slang", "import SomeNativeModule; Material evaluate() { return openPBR(parameter(0), 0, 0.3); }"}},
                {{"name", "ValidBrass"}, {"graph", brassGraph}},
            })},
        };
        std::ofstream(badBatchPath, std::ios::binary | std::ios::trunc) << badBatch.dump(2);
    }
    const auto failOutDir = tmp.path / "fail_export_must_not_exist";
    SceneMaterialBatchCompileResult failedResult;
    EXPECT_FALSE(compileSceneMaterialsBatch(badBatchPath, failOutDir, failedResult, error));
    EXPECT_NE(error.find("Material[1]"), std::string::npos) << error;
    EXPECT_NE(error.find("BrokenAlloy"), std::string::npos) << error;
    EXPECT_FALSE(std::filesystem::exists(failOutDir));
}

TEST(MaterialGraph, GF2ToonUsesAnIndependentSingleSlabAndReflectsItsMapInputs)
{
    MaterialAssetLibrary library(std::filesystem::path(PROJECT_SOURCE_DIR) / "Asset");
    MaterialDefinition gf2, stylized;
    std::string error;
    ASSERT_TRUE(library.loadDefinition("asset://Materials/GF2Toon.materialdef", gf2, error)) << error;
    ASSERT_TRUE(library.loadDefinition("asset://Materials/StylizedToon.materialdef", stylized, error)) << error;
    const auto ir = render::MaterialValueIR::parse(gf2.surfaceProgram);
    const auto previous = render::MaterialValueIR::parse(stylized.surfaceProgram);
    ASSERT_TRUE(ir.closure());
    ASSERT_TRUE(previous.closure());
    EXPECT_NE(ir.hash(), previous.hash());
    EXPECT_EQ(ir.closure()->nodes()[0].slab.fuzzColor[3], render::kSlabCustomKernelGF2Toon);
    EXPECT_EQ(previous.closure()->nodes()[0].slab.fuzzColor[3], render::kSlabCustomKernelStylizedToon);
    EXPECT_EQ(render::lowerMaterialClosure(*ir.closure()).family, render::MaterialClosureFamily::SingleSlabClosure);
    EXPECT_TRUE(ir.outputs().contains("closure0AuxData"));
    EXPECT_EQ(ir.slice(false).usage().textureMask, 3u | (0x3fu << render::kMaterialValueStandardTextureSlotCount));
    EXPECT_EQ(ir.slice(false).usage().parameterMask, 0xffffu);
    EXPECT_FALSE(render::unregisterCustomSurfaceClosure("GF2Toon"));
    EXPECT_TRUE(ir.slice(false).isGF2Toon());
    EXPECT_FALSE(ir.slice(true).isGF2Toon());
    EXPECT_FALSE(previous.isGF2Toon());

    auto graph = Json::parse(gf2.surfaceProgram);
    const auto leaf = graph.at("closure");
    for (const auto* op : {"mix", "layer"}) {
        graph["closure"] = {{"op", op}, {"a", leaf}, {"b", leaf}};
        if (std::string_view(op) == "mix") { graph["closure"]["weight"] = 0.5; }
        EXPECT_THROW((void)render::MaterialValueIR::lower(graph), std::invalid_argument);
    }
}

TEST(MaterialGraph, GF2ToonResolvesAtlasAndPairedMapsAndSupportsTransparentFringes)
{
    MaterialAssetLibrary library(std::filesystem::path(PROJECT_SOURCE_DIR) / "Asset");
    MaterialInstance instance;
    instance.definition = "asset://Materials/GF2Toon.materialdef";
    ResolvedMaterialInstance resolved;
    std::string error;
    ASSERT_TRUE(library.resolve(instance, resolved, error)) << error;
    instance.valueParameters["4"] = {0.8, 0.35, 0.5, 0.0625};
    EXPECT_FALSE(library.resolve(instance, resolved, error));
    EXPECT_NE(error.find("customTexture1"), std::string::npos);
    instance.resources["customTexture1"] = "asset://Ramp.png";
    instance.resources["customTexture0"] = "asset://Face.png";
    EXPECT_FALSE(library.resolve(instance, resolved, error));
    EXPECT_NE(error.find("customTexture3"), std::string::npos);
    instance.resources["customTexture3"] = "asset://Omni.png";
    EXPECT_FALSE(library.resolve(instance, resolved, error));
    EXPECT_NE(error.find("customTexture2"), std::string::npos);
    instance.resources["customTexture2"] = "asset://UV1.png";
    ASSERT_TRUE(library.resolve(instance, resolved, error)) << error;
    instance.valueParameters["4"][3] = 1.0;
    EXPECT_FALSE(library.resolve(instance, resolved, error));

    scene::RenderMaterial base, result;
    CompiledMaterialFrontend compiled;
    base.alphaMode = "BLEND";
    compiled.definition.surfaceProgram = resolved.definition.surfaceProgram;
    ASSERT_TRUE(buildAppliedMaterialProperties(base, compiled, result, error)) << error;
    EXPECT_EQ(result.alphaMode, "BLEND");
    MaterialDefinition legacy;
    ASSERT_TRUE(library.loadDefinition("asset://Materials/StylizedToon.materialdef", legacy, error)) << error;
    compiled.definition.surfaceProgram = legacy.surfaceProgram;
    EXPECT_FALSE(buildAppliedMaterialProperties(base, compiled, result, error));
}

TEST(MaterialGraph, CustomClosureRegistrationAssetResolutionAndStableCompileKey)
{
    std::string error;
    ASSERT_TRUE(render::findCustomSurfaceClosure("OrenNayar").has_value());

    // 1. Shipped example graph, Slang SDK, and .material asset share identical canonical IR & compile key.
    const auto assetRoot = std::filesystem::path(PROJECT_SOURCE_DIR) / "Asset";
    auto readAll = [](const std::filesystem::path& p) {
        std::ifstream f(p, std::ios::binary);
        return std::string{std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>()};
    };
    const Json shippedGraph = Json::parse(readAll(assetRoot / "Materials/Graphs/OrenNayarClay.materialgraph"));
    const std::string shippedSlang = readAll(assetRoot / "Materials/Graphs/OrenNayarClay.material.slang");

    CompiledMaterialFrontend graphCompiled, sdkCompiled;
    ASSERT_TRUE(compileMaterialGraph(shippedGraph, graphCompiled, error)) << error;
    ASSERT_TRUE(compileSlangMaterial(shippedSlang, graphCompiled.definition.valueParameters, sdkCompiled, error)) << error;
    EXPECT_EQ(graphCompiled.definition.implementation, "Slab.Surface");
    EXPECT_EQ(graphCompiled.signature, sdkCompiled.signature);
    ASSERT_TRUE(graphCompiled.reflection.contains("customClosures"));
    EXPECT_EQ(graphCompiled.reflection["customClosures"], Json::array({"OrenNayar"}));

    // Resolve shipped .material asset referencing CustomOrenNayar.materialdef.
    MaterialAssetLibrary library(assetRoot);
    ResolvedMaterialInstance resolved;
    ASSERT_TRUE(library.resolve("asset://Materials/Examples/OrenNayarClay.material", resolved, error)) << error;
    EXPECT_EQ(resolved.definition.implementation, "Slab.Surface");
    const auto assetIR = render::MaterialValueIR::parse(resolved.definition.surfaceProgram);
    EXPECT_EQ(assetIR.hash(), graphCompiled.signature);

    // Distinct from standard Lambertian Slab with identical parameters.
    auto lambertGraph = defaultMaterialGraph(true);
    lambertGraph["nodes"][1]["inputs"]["f0"] = Json::array({0.0, 0.0, 0.0, 0.0});
    lambertGraph["nodes"][1]["inputs"]["f90"] = Json::array({0.0, 0.0, 0.0, 0.0});
    lambertGraph["nodes"][1]["inputs"]["roughness"] = {{"node", 4}};
    auto rParam = makeMaterialGraphNode("Parameter", 4);
    rParam["slot"] = 1;
    lambertGraph["nodes"].push_back(rParam);
    CompiledMaterialFrontend lambertCompiled;
    ASSERT_TRUE(compileMaterialGraph(lambertGraph, lambertCompiled, error)) << error;
    EXPECT_NE(lambertCompiled.signature, graphCompiled.signature);

    // 2. Compile key invariance under node renaming, layout changes, node reordering, and parameter edits.
    Json relocated = shippedGraph;
    // Remap IDs 1->101, 2->202, 3->303, 4->404, move canvas positions, rename labels, change defaults, reverse array.
    relocated["output"] = 404;
    for (auto& node : relocated["nodes"]) {
        const int oldId = node["id"].get<int>();
        node["id"] = oldId * 101;
        node["position"] = {oldId * 313.5, -oldId * 217.25};
        if (node["kind"] == "Parameter") {
            node["name"] = "RenamedParam_" + std::to_string(oldId);
            node["default"] = Json::array({0.11, 0.22, 0.33, 0.44});
        }
        for (auto& [_, inputVal] : node["inputs"].items()) {
            if (inputVal.is_object() && inputVal.contains("node")) {
                inputVal["node"] = inputVal["node"].get<int>() * 101;
            }
        }
    }
    std::reverse(relocated["nodes"].begin(), relocated["nodes"].end());
    CompiledMaterialFrontend relocatedCompiled;
    ASSERT_TRUE(compileMaterialGraph(relocated, relocatedCompiled, error)) << error;
    EXPECT_EQ(relocatedCompiled.signature, graphCompiled.signature);

    CompiledMaterialFrontend renamedSdkCompiled;
    ASSERT_TRUE(compileSlangMaterial(
        "/* layout/comments ignored */\nimport MaterialAuthoringSDK;\nMaterial evaluate() {\n"
        "  let renamed_albedo = parameter(0);\n  let renamed_r = parameter(1);\n"
        "  return orenNayar(renamed_albedo, renamed_r);\n}\n",
        Json::object(), renamedSdkCompiled, error)) << error;
    EXPECT_EQ(renamedSdkCompiled.signature, graphCompiled.signature);

    // 3. Dynamic C++ custom closure registration extends MaterialGraph, Slang SDK, and .material assets.
    struct UnregisterGuard {
        std::string name;
        ~UnregisterGuard() { (void)render::unregisterCustomSurfaceClosure(name); }
    };
    render::CustomSurfaceClosureDesc velvetClay;
    velvetClay.name = "VelvetClayExample";
    velvetClay.kernelId = render::kSlabCustomKernelOrenNayar;
    velvetClay.inputs = {
        {"albedo", {0.5f, 0.3f, 0.2f, 0.0f}, false},
        {"roughness", {0.8f, 0.8f, 0.8f, 0.8f}, true},
        {"sheen", {0.35f, 0.35f, 0.35f, 0.35f}, true},
    };
    velvetClay.lowerToClosureIR = [](const std::map<std::string, Json>& in) -> Json {
        return Json{
            {"op", "slab"},
            {"customKernel", static_cast<uint32_t>(render::kSlabCustomKernelOrenNayar)},
            {"diffuseAlbedo", in.at("albedo")},
            {"f0", Json::array({0.0, 0.0, 0.0, 0.0})},
            {"f90", Json::array({0.0, 0.0, 0.0, 0.0})},
            {"roughness", in.at("roughness")},
            {"fuzzWeight", in.at("sheen")},
            {"fuzzColor", Json::array({0.9, 0.85, 0.8, 0.0})},
            {"fuzzRoughness", 0.5},
        };
    };
    ASSERT_TRUE(render::registerCustomSurfaceClosure(velvetClay, error)) << error;
    UnregisterGuard guard{"VelvetClayExample"};
    // Duplicate and reserved names fail closed.
    EXPECT_FALSE(render::registerCustomSurfaceClosure(velvetClay, error));
    auto reserved = velvetClay;
    reserved.name = "slab";
    EXPECT_FALSE(render::registerCustomSurfaceClosure(reserved, error));

    Json dynGraph{
        {"type", "Metallic.MaterialGraph"},
        {"version", 1},
        {"nodes", Json::array({
            makeMaterialGraphNode("Parameter", 1),
            {{"id", 2}, {"kind", "CustomClosure"}, {"closure", "VelvetClayExample"}, {"position", {240, 80}},
             {"inputs", {{"albedo", {{"node", 1}}}, {"roughness", 0.75}, {"sheen", 0.4}}}},
            makeMaterialGraphNode("Output", 3),
        })},
        {"output", 3},
    };
    dynGraph["nodes"][2]["inputs"]["surface"] = {{"node", 2}};
    CompiledMaterialFrontend dynGraphCompiled, dynSdkCompiled;
    ASSERT_TRUE(compileMaterialGraph(dynGraph, dynGraphCompiled, error)) << error;
    ASSERT_TRUE(compileSlangMaterial(
        "import MaterialAuthoringSDK; Material evaluate() { return customClosure(\"VelvetClayExample\", parameter(0), 0.75, 0.4); }",
        dynGraphCompiled.definition.valueParameters, dynSdkCompiled, error)) << error;
    EXPECT_EQ(dynGraphCompiled.signature, dynSdkCompiled.signature);

    // Unknown custom closure fails closed in both frontends.
    Json unknownGraph = dynGraph;
    unknownGraph["nodes"][1]["closure"] = "UnregisteredClosure";
    CompiledMaterialFrontend sentinel = dynGraphCompiled;
    EXPECT_FALSE(compileMaterialGraph(unknownGraph, sentinel, error));
    EXPECT_NE(error.find("UnregisteredClosure"), std::string::npos) << error;
    EXPECT_EQ(sentinel.signature, dynGraphCompiled.signature);
    EXPECT_FALSE(compileSlangMaterial(
        "Material evaluate() { return customClosure(\"UnregisteredClosure\", parameter(0)); }",
        Json::object(), sentinel, error));
    EXPECT_NE(error.find("UnregisteredClosure"), std::string::npos) << error;
    EXPECT_EQ(sentinel.signature, dynGraphCompiled.signature);
}

TEST(MaterialGraph, OverBudgetDiagnosticsPinpointOffenderWithoutPartialPublish)
{
    std::string error;
    CompiledMaterialFrontend baseline;
    ASSERT_TRUE(compileMaterialGraph(defaultMaterialGraph(), baseline, error)) << error;
    const uint64_t sentinelSig = baseline.signature;
    CompiledMaterialFrontend sentinel = baseline;

    // 1. >128 graph nodes: pinpoints node count and first overflowing node ID/kind; output untouched.
    {
        auto bigGraph = defaultMaterialGraph();
        for (uint32_t i = 4; i <= 128; ++i) {
            bigGraph["nodes"].push_back(makeMaterialGraphNode("Constant", i));
        }
        auto overflowNode = makeMaterialGraphNode("Constant", 777);
        bigGraph["nodes"].push_back(overflowNode);
        ASSERT_EQ(bigGraph["nodes"].size(), 129u);
        EXPECT_FALSE(compileMaterialGraph(bigGraph, sentinel, error));
        EXPECT_NE(error.find("128"), std::string::npos) << error;
        EXPECT_NE(error.find("129"), std::string::npos) << error;
        EXPECT_NE(error.find("node #777"), std::string::npos) << error;
        EXPECT_NE(error.find("Constant"), std::string::npos) << error;
        EXPECT_EQ(sentinel.signature, sentinelSig);

        // >128 SDK statements also pinpoint offending statement #129.
        std::string manyStatements = "import MaterialAuthoringSDK;\nMaterial evaluate() {\n";
        for (int i = 0; i < 129; ++i) {
            manyStatements += "    let v" + std::to_string(i) + " = 0.5;\n";
        }
        manyStatements += "    return openPBR(v0, 0.0, 0.35);\n}\n";
        EXPECT_FALSE(compileSlangMaterial(manyStatements, Json::object(), sentinel, error));
        EXPECT_NE(error.find("#129"), std::string::npos) << error;
        EXPECT_EQ(sentinel.signature, sentinelSig);
    }

    // 2. >2 Slab (strict 2-Slab profile) AND >4 Slab / >2 layerDepth (default profile): pinpoint graph node ID.
    {
        Json threeSlab{
            {"type", "Metallic.MaterialGraph"},
            {"version", 1},
            {"nodes", Json::array({
                makeMaterialGraphNode("Slab", 10),
                makeMaterialGraphNode("Slab", 11),
                makeMaterialGraphNode("Mix", 12),
                makeMaterialGraphNode("Slab", 13),
                makeMaterialGraphNode("Mix", 14),
                makeMaterialGraphNode("Output", 15),
            })},
            {"output", 15},
        };
        threeSlab["nodes"][2]["inputs"]["a"] = {{"node", 10}};
        threeSlab["nodes"][2]["inputs"]["b"] = {{"node", 11}};
        threeSlab["nodes"][2]["inputs"]["weight"] = 0.5;
        threeSlab["nodes"][4]["inputs"]["a"] = {{"node", 12}};
        threeSlab["nodes"][4]["inputs"]["b"] = {{"node", 13}};
        threeSlab["nodes"][4]["inputs"]["weight"] = 0.5;
        threeSlab["nodes"][5]["inputs"]["surface"] = {{"node", 14}};

        render::RealtimeBackendProfile strictTwoSlab;
        strictTwoSlab.maxClosures = 2;
        strictTwoSlab.maxOperators = 1;
        EXPECT_FALSE(compileMaterialGraph(threeSlab, sentinel, error, strictTwoSlab));
        EXPECT_NE(error.find("maxClosures"), std::string::npos) << error;
        EXPECT_NE(error.find("3 > 2"), std::string::npos) << error;
        EXPECT_NE(error.find("graph node #13"), std::string::npos) << error;
        EXPECT_EQ(sentinel.signature, sentinelSig);

        // 5-Slab tree exceeds default maxClosures=4 and pinpoints the 5th Slab node (#24).
        Json fiveSlab{
            {"type", "Metallic.MaterialGraph"},
            {"version", 1},
            {"nodes", Json::array({
                makeMaterialGraphNode("Slab", 20),
                makeMaterialGraphNode("Slab", 21),
                makeMaterialGraphNode("Slab", 22),
                makeMaterialGraphNode("Slab", 23),
                makeMaterialGraphNode("Slab", 24),
                makeMaterialGraphNode("Mix", 30),
                makeMaterialGraphNode("Mix", 31),
                makeMaterialGraphNode("Mix", 32),
                makeMaterialGraphNode("Mix", 33),
                makeMaterialGraphNode("Output", 40),
            })},
            {"output", 40},
        };
        fiveSlab["nodes"][5]["inputs"] = {{"a", {{"node", 20}}}, {"b", {{"node", 21}}}, {"weight", 0.5}};
        fiveSlab["nodes"][6]["inputs"] = {{"a", {{"node", 22}}}, {"b", {{"node", 23}}}, {"weight", 0.5}};
        fiveSlab["nodes"][7]["inputs"] = {{"a", {{"node", 30}}}, {"b", {{"node", 31}}}, {"weight", 0.5}};
        fiveSlab["nodes"][8]["inputs"] = {{"a", {{"node", 32}}}, {"b", {{"node", 24}}}, {"weight", 0.5}};
        fiveSlab["nodes"][9]["inputs"]["surface"] = {{"node", 33}};
        EXPECT_FALSE(compileMaterialGraph(fiveSlab, sentinel, error));
        EXPECT_NE(error.find("maxClosures"), std::string::npos) << error;
        EXPECT_NE(error.find("5 > 4"), std::string::npos) << error;
        EXPECT_NE(error.find("graph node #24"), std::string::npos) << error;
        EXPECT_EQ(sentinel.signature, sentinelSig);

        // 3-deep Layer exceeds default maxLayerDepth=2 and pinpoints offending Layer node (#52).
        Json deepLayer{
            {"type", "Metallic.MaterialGraph"},
            {"version", 1},
            {"nodes", Json::array({
                makeMaterialGraphNode("Slab", 41),
                makeMaterialGraphNode("Slab", 42),
                makeMaterialGraphNode("Slab", 43),
                makeMaterialGraphNode("Slab", 44),
                makeMaterialGraphNode("Layer", 50),
                makeMaterialGraphNode("Layer", 51),
                makeMaterialGraphNode("Layer", 52),
                makeMaterialGraphNode("Output", 53),
            })},
            {"output", 53},
        };
        deepLayer["nodes"][4]["inputs"] = {{"a", {{"node", 41}}}, {"b", {{"node", 42}}}};
        deepLayer["nodes"][5]["inputs"] = {{"a", {{"node", 43}}}, {"b", {{"node", 50}}}};
        deepLayer["nodes"][6]["inputs"] = {{"a", {{"node", 44}}}, {"b", {{"node", 51}}}};
        deepLayer["nodes"][7]["inputs"]["surface"] = {{"node", 52}};
        EXPECT_FALSE(compileMaterialGraph(deepLayer, sentinel, error));
        EXPECT_NE(error.find("maxLayerDepth"), std::string::npos) << error;
        EXPECT_NE(error.find("3 > 2"), std::string::npos) << error;
        EXPECT_NE(error.find("graph node #52"), std::string::npos) << error;
        EXPECT_EQ(sentinel.signature, sentinelSig);
    }

    // 3. >16 KiB Slang SDK source and >16 KiB Value IR: pinpoint size and line/node; output untouched.
    {
        std::string hugeSlang = "import MaterialAuthoringSDK;\nMaterial evaluate() {\n";
        while (hugeSlang.size() <= 17000) {
            hugeSlang += "    // padding comment line for 16 KiB boundary test\n";
        }
        hugeSlang += "    return openPBR(parameter(0), 0.0, 0.35);\n}\n";
        EXPECT_FALSE(compileSlangMaterial(hugeSlang, Json::object(), sentinel, error));
        EXPECT_NE(error.find("16 KiB"), std::string::npos) << error;
        EXPECT_NE(error.find("line "), std::string::npos) << error;
        EXPECT_EQ(sentinel.signature, sentinelSig);

        // Graph under 128 nodes whose lowered Value IR exceeds 16 KiB pinpoints the offending node.
        Json denseGraph{
            {"type", "Metallic.MaterialGraph"},
            {"version", 1},
            {"nodes", Json::array()},
            {"output", 120},
        };
        auto baseParam = makeMaterialGraphNode("Parameter", 1);
        denseGraph["nodes"].push_back(baseParam);
        uint32_t prevId = 1;
        for (uint32_t id = 2; id <= 118; ++id) {
            auto mathNode = makeMaterialGraphNode("Math", id);
            mathNode["operation"] = "clamp";
            mathNode["inputs"]["a"] = {{"node", prevId}};
            mathNode["inputs"]["b"] = Json::array({0.123456789123456, 0.234567891234567, 0.345678912345678, 0.456789123456789});
            mathNode["inputs"]["t"] = Json::array({0.876543219876543, 0.765432198765432, 0.654321987654321, 0.543219876543219});
            denseGraph["nodes"].push_back(std::move(mathNode));
            prevId = id;
        }
        auto surf = makeMaterialGraphNode("OpenPBR", 119);
        surf["inputs"]["baseColor"] = {{"node", prevId}};
        auto outNode = makeMaterialGraphNode("Output", 120);
        outNode["inputs"]["surface"] = {{"node", 119}};
        denseGraph["nodes"].push_back(std::move(surf));
        denseGraph["nodes"].push_back(std::move(outNode));
        ASSERT_LE(denseGraph["nodes"].size(), 128u);
        EXPECT_FALSE(compileMaterialGraph(denseGraph, sentinel, error));
        EXPECT_NE(error.find("16 KiB"), std::string::npos) << error;
        EXPECT_NE(error.find("node #"), std::string::npos) << error;
        EXPECT_EQ(sentinel.signature, sentinelSig);

        // Deep 120-node chain under 16 KiB also fails closed on Value IR depth budget without stack overflow.
        Json deepChain{
            {"type", "Metallic.MaterialGraph"},
            {"version", 1},
            {"nodes", Json::array()},
            {"output", 120},
        };
        deepChain["nodes"].push_back(makeMaterialGraphNode("Parameter", 1));
        prevId = 1;
        for (uint32_t id = 2; id <= 118; ++id) {
            auto absNode = makeMaterialGraphNode("Math", id);
            absNode["operation"] = "abs";
            absNode["inputs"]["a"] = {{"node", prevId}};
            deepChain["nodes"].push_back(std::move(absNode));
            prevId = id;
        }
        auto deepSurf = makeMaterialGraphNode("OpenPBR", 119);
        deepSurf["inputs"]["baseColor"] = {{"node", prevId}};
        auto deepOut = makeMaterialGraphNode("Output", 120);
        deepOut["inputs"]["surface"] = {{"node", 119}};
        deepChain["nodes"].push_back(std::move(deepSurf));
        deepChain["nodes"].push_back(std::move(deepOut));
        EXPECT_FALSE(compileMaterialGraph(deepChain, sentinel, error));
        EXPECT_NE(error.find("depth/visit budget"), std::string::npos) << error;
        EXPECT_EQ(sentinel.signature, sentinelSig);
    }

    // 4. >64 scene programs: pinpoints Material[64] name and publishes zero files / zero scene mutations.
    {
        ScopedTempDirectory tmp("over_64_programs");
        Json entries = Json::array();
        for (int i = 0; i < 65; ++i) {
            const std::string matName = (i == 64) ? "OverflowMat65" : ("UniqueMat_" + std::to_string(i));
            entries.push_back({
                {"name", matName},
                {"valueProgram", {{"version", 1}, {"emissive", double(i + 1) * 0.01}}},
            });
        }
        const auto batchPath = tmp.path / "Over64.batch.json";
        std::ofstream(batchPath, std::ios::binary | std::ios::trunc)
            << Json{{"type", "Metallic.MaterialSceneBatch"}, {"version", 1}, {"materials", entries}}.dump();
        const auto failOutDir = tmp.path / "over64_must_not_publish";
        SceneMaterialBatchCompileResult failedBatch;
        EXPECT_FALSE(compileSceneMaterialsBatch(batchPath, failOutDir, failedBatch, error));
        EXPECT_NE(error.find("Material[64]"), std::string::npos) << error;
        EXPECT_NE(error.find("OverflowMat65"), std::string::npos) << error;
        EXPECT_NE(error.find("64"), std::string::npos) << error;
        EXPECT_FALSE(std::filesystem::exists(failOutDir));

        // Scene apply exceeding 64 unique programs also pinpoints Material[64] and mutates nothing.
        std::vector<std::string> names;
        names.reserve(65);
        for (int i = 0; i < 65; ++i) {
            names.push_back(i == 64 ? "OverflowSceneMat65" : ("SceneMat_" + std::to_string(i)));
        }
        const auto gltfPath = writeMultiMaterialTestGltf(tmp.path, "Scene65", names);
        scene::SceneDocument doc;
        ASSERT_TRUE(doc.load(gltfPath)) << doc.lastLoadResult().error;
        for (int i = 0; i < 64; ++i) {
            auto mat = doc.materials()[i];
            mat.valueProgram = Json{{"version", 1}, {"emissive", double(i + 1) * 0.01}}.dump();
            ASSERT_TRUE(doc.setMaterialProperties(i, mat));
        }
        const auto before64 = doc.materials()[64];
        auto extraGraph = defaultMaterialGraph();
        extraGraph["nodes"][2]["inputs"]["emissive"] = 0.99;
        CompiledMaterialFrontend extraCompiled;
        ASSERT_TRUE(compileMaterialGraph(extraGraph, extraCompiled, error)) << error;
        const int32_t idx64 = 64;
        MaterialBatchApplyTransaction failedTx;
        EXPECT_FALSE(applyCompiledMaterialToScene(doc, {&idx64, 1}, extraCompiled, failedTx, error));
        EXPECT_NE(error.find("Material[64]"), std::string::npos) << error;
        EXPECT_NE(error.find("OverflowSceneMat65"), std::string::npos) << error;
        EXPECT_TRUE(scene::materialPropertiesEqual(doc.materials()[64], before64));
    }
}
} // namespace
} // namespace metallic::tests

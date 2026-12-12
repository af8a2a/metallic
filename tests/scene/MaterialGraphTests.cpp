#include "Runtime/Material/MaterialGraph.h"
#include "Runtime/Scene/SceneDocument.h"
#include <gtest/gtest.h>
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
} // namespace
} // namespace metallic::tests

#include "Runtime/Material/MaterialGraph.h"
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string_view>

int main(int argc, char** argv)
{
    using namespace metallic::material;
    const auto printUsage = [] {
        std::cerr
            << "Usage:\n"
            << "  MetallicMaterialCompile <file.materialgraph|file.material.slang> <output.materialdef> [parameter-defaults.json]\n"
            << "  MetallicMaterialCompile --scene <scene.metallic_scene.json|scene.gltf|scene.glb|batch.json> <output-dir>\n";
    };
    if (argc < 3 || argc > 4) {
        printUsage();
        return 2;
    }
    try {
        const std::string_view arg1(argv[1]);
        const bool explicitScene = arg1 == "--scene";
        const std::filesystem::path inputPath = explicitScene ? std::filesystem::path(argv[2]) : std::filesystem::path(argv[1]);
        const std::filesystem::path outputPath = explicitScene ? (argc == 4 ? std::filesystem::path(argv[3]) : std::filesystem::path{}) : std::filesystem::path(argv[2]);
        const auto ext = inputPath.extension().string();
        const bool autoScene = !explicitScene && argc == 3 &&
            (ext == ".gltf" || ext == ".glb" || ext == ".json") &&
            outputPath.extension() != ".materialdef";

        if (explicitScene || autoScene) {
            if (explicitScene && argc != 4) {
                printUsage();
                return 2;
            }
            SceneMaterialBatchCompileResult batchResult;
            std::string error;
            if (!compileSceneMaterialsBatch(inputPath, outputPath, batchResult, error)) {
                std::cerr << error << '\n';
                return 1;
            }
            std::ifstream manifest(batchResult.manifestPath, std::ios::binary);
            if (manifest) {
                std::cout << manifest.rdbuf() << '\n';
            }
            return 0;
        }

        const auto read = [](const std::filesystem::path& path) {
            std::ifstream file(path, std::ios::binary);
            if (!file || std::filesystem::file_size(path) > 262144) {
                throw std::runtime_error("Cannot read input (256 KiB limit): " + path.string());
            }
            return std::string{std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
        };
        const auto source = read(inputPath);
        const auto parameters = argc == 4 ? nlohmann::json::parse(read(argv[3])) : nlohmann::json::object();
        const bool graph = ext == ".materialgraph";
        CompiledMaterialFrontend compiled;
        std::string error;
        const bool ok = graph
            ? compileMaterialGraph(nlohmann::json::parse(source), compiled, error)
            : compileSlangMaterial(source, parameters, compiled, error);
        if (!ok) { std::cerr << error << '\n'; return 1; }
        if (outputPath.extension() != ".materialdef") {
            throw std::runtime_error("Output must have .materialdef extension");
        }
        if (!outputPath.parent_path().empty()) { std::filesystem::create_directories(outputPath.parent_path()); }
        const auto write = [](const auto& path, const std::string& text) {
            std::ofstream file(path, std::ios::binary); file << text; file.close();
            if (!file) { throw std::runtime_error("Cannot write output"); }
        };
        write(outputPath, serializeMaterialDefinition(compiled.definition));
        auto instancePath = outputPath; instancePath.replace_extension(".material");
        MaterialInstance instance; instance.definition = "asset://" + outputPath.filename().generic_string();
        write(instancePath, serializeMaterialInstance(instance));
        auto reflectionPath = outputPath; reflectionPath.replace_extension(".reflection.json");
        write(reflectionPath, compiled.reflection.dump(2));
        std::cout << compiled.reflection.dump(2) << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

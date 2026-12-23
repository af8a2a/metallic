#include "Runtime/Render/Profiling/RHIProfiling.h"
#include "Runtime/Render/Core/CharacterCameraPresets.h"
#include "Runtime/Render/Core/CharacterLookDevPreset.h"
#include "Runtime/Render/Core/ShaderWarmup.h"
#include "Runtime/Render/Core/StudioLightingPresets.h"
#include "Runtime/Render/RenderGraph/RenderGraphExecutor.h"
#include "Runtime/Render/Subsystem/CharacterRigSubsystem.h"
#include "Runtime/Render/Subsystem/EnvironmentLightingSubsystem.h"
#include "Runtime/Render/Subsystem/GroomSubsystem.h"
#include "Runtime/Scene/SceneDocument.h"
#include "Runtime/Task/TaskSystem.h"
#include "Editor/EditorApplication.h"
#include "Editor/NsightLaunchOptions.h"
#include "Runtime/Render/RenderSample.h"

#include <SDL3/SDL.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#ifndef PROJECT_SOURCE_DIR
#define PROJECT_SOURCE_DIR "."
#endif

namespace {

constexpr const char* kFlagshipPipelineSampleId = "groom-realtime-strands-lumen-dlss";
constexpr const char* kFlagshipNRPipelineSampleId = "groom-realtime-strands-lumen-dlss-nr";
constexpr const char* kLumenPipelineSampleId = "groom-realtime-strands-lumen";
constexpr const char* kDLSSPipelineSampleId = "groom-realtime-strands-dlss";
constexpr const char* kRealtimePipelineSampleId = "groom-realtime-strands";
constexpr const char* kPathTracingPipelineSampleId = "groom-pathtracing-lss";
constexpr const char* kPathTracingRRPipelineSampleId = "groom-pathtracing-lss-dlss-rr";
constexpr std::string_view kCharacterIdPrefix = "high-quality-character-";

std::filesystem::path resolveProjectPath(std::string_view path)
{
    std::filesystem::path resolved(path);
    if (resolved.is_relative()) {
        resolved = std::filesystem::path(PROJECT_SOURCE_DIR) / resolved;
    }
    return resolved;
}

std::string toLowerAscii(std::string_view text)
{
    std::string lowered;
    lowered.reserve(text.size());
    for (const unsigned char ch : text) {
        lowered.push_back(static_cast<char>(std::tolower(ch)));
    }
    return lowered;
}

std::string shortCharacterKey(std::string_view sampleId)
{
    if (sampleId.starts_with(kCharacterIdPrefix)) {
        return std::string(sampleId.substr(kCharacterIdPrefix.size()));
    }
    return std::string(sampleId);
}

void printUsage()
{
    std::puts(metallic::render::ShaderWarmupLaunchOptions::kUsage);
    std::puts(metallic::NsightLaunchOptions::kUsage);
    spdlog::info(
        "HighQualityCharacter (local-only reconstructed character test launcher) options:\n"
        "  Default: Launch local Annie (KoralinaWolfCut) on flagship Lumen GI + SkinSSS + DLSS-DLAA\n"
        "  --list, --list-characters    List discovered local reconstructed character scenes and exit\n"
        "  --character <key|id|path>    Select local character preset (e.g. annie-wolfcut, annie-coven,\n"
        "                               annie-bae, annie-portrait, or a local scene path)\n"
        "  --scene <path>               Explicitly override the character scene (.metallic_scene.json / .glb)\n"
        "  --lumen-dlss                 Use flagship Lumen GI + SkinSSS + DLSS-DLAA pipeline (default)\n"
        "  --lumen-dlss-nr              Use flagship Lumen GI + SkinSSS + DLSS-NR pipeline\n"
        "  --lumen                      Use Lumen GI + SkinSSS + Hair-TAA pipeline (no DLSS)\n"
        "  --dlss                       Use Strands + SkinSSS + DLSS-DLAA pipeline (no Lumen)\n"
        "  --realtime                   Use base real-time Strands + SkinSSS pipeline\n"
        "  --pathtracing                Use hardware LSS Path Tracing reference pipeline\n"
        "  --pathtracing-rr             Use hardware LSS Path Tracing + DLSS-RR pipeline\n"
        "  --sample <id>                Override pipeline with any built-in sample ID\n"
        "  --hdri <path>                Override environment HDRI (.exr or .hdr)\n"
        "  --pose <bind|relaxed|runway|walk> Select M2 runtime pose preset (default: relaxed)\n"
        "  --procedural-heel <cm>       Enable procedural ankle plantarflexion high-heel lift in cm (e.g. 8.5)\n"
        "  --breathing / --no-breathing Toggle live thoracic & belly breathing animation\n"
        "  --idle-motion / --no-idle-motion Toggle M2.4 natural idle weight-shift sway & gaze drift\n"
        "  --softbody / --no-softbody   Toggle M2.4 CBBE 3BA damped inertial breast/glute/belly springs\n"
        "  --softbody-amp <val>         Set M2.4 soft-body inertial amplitude scale [0..2.0]\n"
        "  --walk-speed <hz>            Set M2.4 CatwalkWalk stride cadence in Hz (default: 0.78)\n"
        "  --no-leg-ik                  Disable analytical 2-bone leg IK ground pinning\n"
        "  --morph <Name=Value>         Apply GPU lock-step body/outfit morph delta (repeatable, e.g. Breasts=0.8)\n"
        "  --morph-preset <name>        Apply curated morph preset (curvier|voluptuous|athletic)\n"
        "  --no-smp-physics             Disable M2.3 custom outfit SMP cloth/vine secondary dynamics\n"
        "  --no-smp-collision           Disable M2.3 anatomical body collision constraints (for A/B checks)\n"
        "  --smp-wind <m/s>             Set M2.3 aerodynamic wind strength in m/s (e.g. 0.0, 2.5, 4.5)\n"
        "  --smp-wind-azimuth <deg>     Set M2.3 horizontal wind direction in degrees (0=+X, 90=+Z, -90=-Z)\n"
        "  --smp-turbulence <val>       Set M2.3 wind gust turbulence [0..1.5]\n"
        "  --smp-stiffness <val>        Set M2.3 cloth restoring stiffness scale [0.05..3.0]\n"
        "  --smp-prewarm <frames>       Pre-settle SMP physics by N 60Hz steps on frame 0 (for captures)\n"
        "  --capture-fullbody <dir>     Capture 1080p full-body & neck/wrist/ankle seam views to <dir>\n"
        "  --capture-oit-angles <dir>   Capture 8 multi-angle OIT stress shots (Editor znear=0.001) to <dir>\n"
        "  --capture-smp-motion <dir>   Capture 4-step dynamic SMP wind/sway motion timeline to <dir>\n"
        "  --capture-walk-cycle <dir>   Capture 6-phase M2.4 catwalk stride + 3BA soft-body & SMP motion to <dir>\n"
        "  --capture-idle-motion <dir>  Capture 4-step M2.4 idle weight-shift sway & head/gaze sequence to <dir>\n"
        "  --expression <name>          Set M3.1 facial expression (neutral|soft-smile|warm-smile|surprised|pensive|fierce|wink|closed)\n"
        "  --eye-gaze <mode>            Set M3.1 eye gaze mode (forward|camera|manual)\n"
        "  --eye-yaw <deg>              Set M3.1 manual eye yaw in degrees (+ = char left, [-24..24])\n"
        "  --eye-pitch <deg>            Set M3.1 manual eye pitch in degrees (+ = look up, [-15..15])\n"
        "  --blink / --no-blink         Toggle M3.1 procedural natural blinking\n"
        "  --capture-facial-expressions <dir> Capture 7 close-up M3.1 blink, gaze & facial expression portraits to <dir>\n"
        "  --studio-lighting <preset>   Select M3.2 portrait studio lighting (default|dual-rim|softbox|dramatic|golden|neon)\n"
        "  --studio-azimuth <deg>       Rotate M3.2 studio light rig around character [-180..180]\n"
        "  --capture-studio-showcase <dir> Capture 6 M3.2 studio lighting presets + 3 modular wardrobe slot states to <dir>\n"
        "  --hairstyle <name|path>      Select M3.3 3D Groom hairstyle (KoralinaWolfCut|AnnieCoven|KoralinaBae|path)\n"
        "  --hair-color <preset>        Select M3.3 live hair dye preset (default|jet-obsidian|espresso-brown|\n"
        "                               chestnut-copper|honey-blonde|platinum-silver|sakura-rose|crimson-wine|midnight-blue)\n"
        "  --capture-hair-showcase <dir> Capture 3x3 M3.3 hairstyle hot-swap + zero-reload hair dye showcase to <dir>\n"
        "  --camera-preset <name>       Select M3.4 portrait camera preset (fullbody|bust|closeup|profile|back|runway)\n"
        "  --focal-mm <mm>              Select M3.4 cinema prime focal length in mm (24..150, e.g. 35, 50, 85, 135)\n"
        "  --turntable                  Start M3.4 360-degree smooth turntable orbit on launch\n"
        "  --capture-camera-showcase <dir> Capture 3x3 M3.4 camera presets, lens compression & 360 turntable to <dir>\n"
        "  --lookdev-preset <path>      Load M3.5 LookDev JSON preset (.lookdev_preset.json) on launch or capture\n"
        "  --watch-assets               Watch the preset and character assets. F5 also reloads the active scene\n"
        "  --lookdev-session            Keep one hidden renderer for JSON lines on stdin until EOF. Each request\n"
        "                               takes snapshot (*.png), optional preset, gpuStats (*.stats.json), reload (bool)\n"
        "  --dof-fstop <val>            Enable M3.5 Cinematic DoF at f-stop [1.0..22.0] (e.g. 1.4, 1.8, 2.8)\n"
        "  --dof-focus <m>              Enable M3.5 Cinematic DoF with manual focus distance in meters [0.05..50.0]\n"
        "  --capture-m35-showcase <dir> Capture M3.5 Cinematic DoF sweep, focus-pull & LookDev JSON round-trip to <dir>\n"
        "  --anim-clip <name|path>      Load M4.1 Skyrim SE .hkx (.mcanim.bin) clip (e.g. Goetia_MageWalk, SpellIdle_Arcane)\n"
        "  --anim-speed <val>           Set M4.1 HKX clip playback speed multiplier [0.1..2.5]\n"
        "  --anim-time <sec>            Freeze M4.1 HKX clip at deterministic timestamp in seconds\n"
        "  --no-clip-floor-ik           Disable M4.1 clip floor-penetration Leg IK protection\n"
        "  --capture-hkx-showcase <dir> Capture 10-shot M4.1 Skyrim SE OAR HKX playback, walk stride & cross-fade suite to <dir>\n"
        "  --riglogic / --no-riglogic   Enable/disable M4.2 OpenRigLogic DNA evaluator (PSD + Joint + AnimatedMap)\n"
        "  --dna <path>                 Load explicit OpenRigLogic .dna file (default: auto-discover <Char>.dna)\n"
        "  --capture-m42-showcase <dir> Capture 8-shot M4.2 OpenRigLogic A/B PSD anti-clipping, Joint gaze & HKX suite to <dir>\n"
        "  --wrinkles / --no-wrinkles   Enable/disable M4.3 OpenRigLogic dynamic skin wrinkle micro-normal/roughness/cavity shading\n"
        "  --wrinkle-strength <val>     Scale M4.3 dynamic skin wrinkle normal/cavity/roughness strength [0.0..2.5]\n"
        "  --wrinkle-debug              Overlay M4.3 color-coded 6-zone UV wrinkle mask on HeadSkin\n"
        "  --capture-m43-showcase <dir> Capture 9-shot M4.3 dynamic skin wrinkle A/B macro comparison suite to <dir>\n"
        "  --head-gaze / --no-head-gaze Enable/disable M4.4 RaceMenu coordinated Spine2+Neck+Head+Eye camera tracking\n"
        "  --head-gaze-weight <val>     Set M4.4 head/neck gaze follow weight [0.0..1.2]\n"
        "  --breath-lip / --no-breath-lip Toggle M4.4 micro-breathing lip parting synced to breathing phase\n"
        "  --capture-m44-showcase <dir> Capture 11-shot M4.4 eyelid coupling, breath lip parting & RaceMenu gaze suite to <dir>\n"
        "  --eye-optics / --no-eye-optics Toggle M4.5A corneal Snell parallax, iris caustics, limbus & dynamic lid shadow\n"
        "  --tear-line / --no-tear-line Toggle M4.5A lower-eyelid tear-line meniscus & inner caruncle wetness\n"
        "  --cheek-blush <val>          Set M4.5A dynamic cheek blush intensity scale [0.0..2.0]\n"
        "  --capture-m45a-showcase <dir> Capture 9-shot M4.5A macro corneal optics, tear-line & cheek blush A/B suite to <dir>\n"
        "  --anim-state <state>         Enter M4.5B HKX state machine (idle|walk|run|turn-left|turn-right|turn-180|wave|pose)\n"
        "  --anim-timeline <preset>     Run M4.5B choreographed HKX timeline (off|runway|locomotion|poses)\n"
        "  --anim-blend-scale <val>     Scale M4.5B C2 quintic transition blend durations [0.25..2.5]\n"
        "  --anim-no-root-yaw           Disable M4.5B root heading yaw sweep during Turn states\n"
        "  --anim-no-sync-expressions   Disable M4.5B automatic facial expression sync across timeline cues\n"
        "  --capture-m45b-showcase <dir> Capture 12-shot M4.5B multi-HKX state machine & choreography transition suite to <dir>\n"
        "  --facial-perf <preset>       Run M4.5C parallel facial acting & 11-viseme speech timeline (off|runway|greeting|spectrum)\n"
        "  --facial-speech-amp <val>    Set M4.5C soft-speech viseme amplitude [0.0..1.5]\n"
        "  --facial-no-speech           Disable M4.5C speech visemes (keep emotional arc & brow/gaze cues)\n"
        "  --facial-no-sync-body        Run M4.5C facial performance on independent clock instead of body timeline lock\n"
        "  --capture-m45c-showcase <dir> Capture 10-shot M4.5C facial performance, viseme speech & body co-performance suite to <dir>\n"
        "  --ozz / --no-ozz             Enable or bypass M5.1 ozz-animation SIMD runtime (A/B validation vs legacy scalar)\n"
        "  --capture-m51-ozz-bench <dir> Run M5.1 ozz-animation vs Legacy CPU benchmark, 260-bone parity & 4x A/B GPU regression to <dir>\n"
        "  --ozz-partial-mask <mask>    Set M5.2 ozz partial-body blend mask (off|upper-body|upper-no-head|right-arm|left-arm)\n"
        "  --ozz-partial-clip <name>    Set M5.2 partial-body overlay clip name (e.g. Ashe_Wave)\n"
        "  --ozz-partial-weight <val>   Set M5.2 partial-body overlay weight [0..1]\n"
        "  --ozz-additive-clip <name>   Enable M5.2 true AdditiveAnimationBuilder clip layer (e.g. Runway_Idle, Goetia_MageIdle)\n"
        "  --ozz-additive-weight <val>  Set M5.2 additive clip layer weight [0..1]\n"
        "  --ozz-leg-soften <val>       Set M5.2 ozz::IKTwoBoneJob knee anti-pop soften [0.85..1.0]\n"
        "  --no-ozz-ik                  Disable M5.2 ozz::IKTwoBoneJob & ozz::IKAimJob (fallback to analytical IK)\n"
        "  --capture-m52-showcase <dir> Capture 8-shot M5.2 ozz partial-body blending, additive layers & IKTwoBone/IKAim showcase to <dir>\n"
        "  --foot-lock / --no-foot-lock Toggle M5.3 hysteresis XZ foot-locking & vertical stance floor-lock\n"
        "  --ankle-align / --no-ankle-align Toggle M5.3 sole roll leveling & forefoot/toe ground protection\n"
        "  --foot-lock-weight <val>     Set M5.3 foot-lock authority weight [0..1]\n"
        "  --prebake-ozz                Run M5.3 pure-CPU offline batch pre-bake of all .mcanim.bin -> .ozz & .additive.ozz and exit\n"
        "  --prebake-force              Force rebuild of all .ozz & .additive.ozz archives during --prebake-ozz\n"
        "  --prebake-no-additive        Skip .additive.ozz delta archives during --prebake-ozz\n"
        "  --prebake-report <json>      Optional JSON report path for --prebake-ozz\n"
        "  --capture-m53-showcase <dir> Run M5.3 batch pre-bake, 4x 60Hz A/B gait-grounding audit & 8-shot RTX 5070 Ti showcase to <dir>\n"
        "  --root-motion <mode>         Set M5.4A world Root Motion mode (inplace|free|runway|circle)\n"
        "  --root-speed <scale>         Set M5.4A stride-extracted speed scale [0.25..2.0]\n"
        "  --runway-length <meters>     Set M5.4A RunwayCatwalk total span along Z [1.5..8.0 m]\n"
        "  --circle-radius <meters>     Set M5.4A CircularShowcase patrol radius [0.75..3.5 m]\n"
        "  --follow-cam / --no-follow-cam Toggle M5.4A damped camera tracking of world root XZ\n"
        "  --follow-heading / --no-follow-heading Toggle M5.4A third-person heading yaw camera follow\n"
        "  --capture-m54-showcase <dir> Run M5.4A 4x 60Hz Root Motion / Walk+Run Foot-Lock audit & 8-shot RTX 5070 Ti showcase to <dir>\n"
        "  --terrain <mode>             Set M5.4B terrain adaptation source (flat|auto|stage|hill)\n"
        "  --no-terrain                 Disable M5.4B slope/stairs terrain adaptation (baseline A/B)\n"
        "  --terrain-normal-align <0..1> Set M5.4B 3D ankle pitch/roll surface-normal alignment strength\n"
        "  --terrain-max-slope <deg>    Set M5.4B max walkable slope angle clamp [10..45 deg]\n"
        "  --capture-m54b-showcase <dir> Run M5.4B 4x 60Hz Slope/Stairs/CrossSlope audit & 8-shot RTX 5070 Ti showcase to <dir>\n"
        "  --hand-ik / --no-hand-ik     Toggle M5.4C dual-arm ozz::IKTwoBoneJob, forearm twist & 15-bone hand grips\n"
        "  --handrail / --no-handrail   Toggle M5.4C automatic stage brass handrail sliding contact IK\n"
        "  --prop <preset>              Attach M5.4C rigid handheld prop (none|lantern-r|lantern-l|staff-r|staff-2h)\n"
        "  --reach <x,y,z>              Enable M5.4C world-space 3D reach target IK at (x,y,z) meters\n"
        "  --reach-left                 Use Left Arm for --reach target instead of Right Arm\n"
        "  --capture-m54c-showcase <dir> Run M5.4C 4x 60Hz Dual-Arm IK / Handrail / Props audit & 8-shot RTX 5070 Ti showcase to <dir>\n"
        "  --inertial / --no-inertial   Toggle M5.5A full-body inertial COM posture feedback (accel, curve bank, slope & prop lean)\n"
        "  --inertial-strength <0..2>   Set M5.5A inertial posture response gain (default 1.0)\n"
        "  --stride-warp / --no-stride-warp Toggle M5.5A speed-matched dynamic stride warping\n"
        "  --orient-warp / --no-orient-warp Toggle M5.5A curved-path orientation warping S-twist\n"
        "  --turn-in-place / --no-turn-in-place Toggle M5.5A Idle camera-orbit auto Turn-in-Place locked-foot pivot\n"
        "  --capture-m55a-showcase <dir> Run M5.5A 4x 60Hz Inertial/Warping/Turn-in-Place audit & 8-shot RTX 5070 Ti showcase to <dir>\n"
        "  --prop-interact <mode>       Enable M5.5B world prop interaction state machine (off|deliver-a-b|deliver-b-c|patrol|pickup|transfer)\n"
        "  --no-prop-auto-transfer      Disable M5.5B automatic handrail-aware hand-to-hand prop transfer\n"
        "  --capture-m55b-showcase <dir> Run M5.5B 4x 60Hz Pickup/Transfer/Placement audit & 8-shot RTX 5070 Ti showcase to <dir>\n"
        "  --play-control               Start in M6.1 Third-Person Play Control mode (WASD/Gamepad + Spring Simulation Bone + Dead Blending)\n"
        "  --control-mode <mode>        Set M6.1 motion control mode (off|thirdperson|strafe|demo)\n"
        "  --dead-blend / --no-dead-blend Toggle M6.1 Orangeduck SoA Dead Blending on animation cuts\n"
        "  --dead-blend-halflife <sec>  Set M6.1 Dead Blending exponential velocity-decay halflife [0.03..0.35 s]\n"
        "  --capture-m61-showcase <dir> Run M6.1 4x 60Hz Dead-Blend/SimBone/Control audits & 8-shot RTX 5070 Ti showcase to <dir>\n"
        "  --motion-backend <sm|mm>     Select IMotionSynthesisBackend (sm=M6.1 StateMachine, mm=M6.2 Classic Motion Matching)\n"
        "  --motion-style <style>       Select M6.2 locomotion style (auto|sq|runway|goetia|vanargand|leviathan)\n"
        "  --capture-m62-showcase <dir> Run M6.2 4x 60Hz Classic Motion Matching audits & 8-shot RTX 5070 Ti showcase to <dir>\n"
        "  --snapshot-smoke <path.png>  Run Editor smoke sequence and export a clean zero-UI HD PNG snapshot to <path.png>\n"
        "  --smoke-test                 Render one frame and exit\n"
        "  --debug-control              Enable local Agent debug control\n"
        "  --wait-for-graphics-debugger Wait before Vulkan initialization");
}

void printDiscoveredCharacters(const std::vector<metallic::render::RenderSampleDesc>& characters)
{
    if (characters.empty()) {
        spdlog::warn(
            "No local HighQualityCharacter scenes were found.\n"
            "Local reconstructed assets are intentionally excluded from git and CI.\n"
            "Generate Annie locally with Tools/ConvertSkyrimPresetToHeadGlb.py and Tools/ConvertSkyrimHairToGroom.py,\n"
            "or place custom scenes under Asset/LookDev/GroomShowcase/LocalCharacters/*.metallic_scene.json.");
        return;
    }
    spdlog::info("Discovered {} local HighQualityCharacter scene(s):", characters.size());
    for (const auto& entry : characters) {
        spdlog::info("  {:18s} | {:44s} | {}", shortCharacterKey(entry.id), entry.id, entry.scenePath);
    }
}

const metallic::render::RenderSampleDesc* findLocalCharacter(
    const std::vector<metallic::render::RenderSampleDesc>& characters,
    std::string_view query)
{
    const std::string needle = toLowerAscii(query);
    for (const auto& entry : characters) {
        if (toLowerAscii(entry.id) == needle || toLowerAscii(shortCharacterKey(entry.id)) == needle) {
            return &entry;
        }
    }
    const metallic::render::RenderSampleDesc* partialMatch = nullptr;
    for (const auto& entry : characters) {
        if (toLowerAscii(entry.id).find(needle) != std::string::npos ||
            toLowerAscii(entry.name).find(needle) != std::string::npos) {
            if (partialMatch != nullptr) { return nullptr; }
            partialMatch = &entry;
        }
    }
    return partialMatch;
}

bool writeRgba8Ppm(const std::filesystem::path& path, const std::vector<uint32_t>& rgba, uint32_t width, uint32_t height)
{
    if (rgba.size() < size_t(width) * size_t(height)) { return false; }
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out.good()) { return false; }
    const std::string header = "P6\n" + std::to_string(width) + " " + std::to_string(height) + "\n255\n";
    out.write(header.data(), std::streamsize(header.size()));
    std::vector<uint8_t> rgb(size_t(width) * size_t(height) * 3u);
    const auto* src = reinterpret_cast<const uint8_t*>(rgba.data());
    for (size_t i = 0; i < size_t(width) * size_t(height); ++i) {
        rgb[i * 3u + 0u] = src[i * 4u + 0u];
        rgb[i * 3u + 1u] = src[i * 4u + 1u];
        rgb[i * 3u + 2u] = src[i * 4u + 2u];
    }
    out.write(reinterpret_cast<const char*>(rgb.data()), std::streamsize(rgb.size()));
    return out.good();
}

struct DLSSSROverrides {
    std::string preset;
    float antiGhostingStrength = -1.0f;
    float movingBlendBias = -1.0f;
};

void applyDlssSrOverrides(metallic::render::RenderGraph& g, const DLSSSROverrides& overrides)
{
    if (auto* dlss = g.findNode("DLSSSR")) {
        if (!overrides.preset.empty()) {
            dlss->properties["preset"] = overrides.preset;
        }
        if (overrides.antiGhostingStrength >= 0.0f) {
            dlss->properties["antiGhostingStrength"] = overrides.antiGhostingStrength;
        }
        if (overrides.movingBlendBias >= 0.0f) {
            dlss->properties["movingBlendBias"] = overrides.movingBlendBias;
        }
    }
}

int runFullBodyCapture(
    const std::string& sampleId,
    const std::string& scenePath,
    const std::string& hdriOverride,
    const metallic::render::CharacterRigRuntimeControls& rigControls,
    const std::filesystem::path& outDir,
    const DLSSSROverrides& dlssOverrides,
    bool oitAngleSweep = false)
{
    using namespace metallic;
    using namespace metallic::render;

    std::string log;
    RenderSampleLoadResult sample;
    if (!loadBuiltInRenderSample(sampleId, sample, log)) {
        spdlog::error("[FullBodyCapture] Failed to load sample '{}': {}", sampleId, log);
        return 1;
    }
    if (!scenePath.empty() && !setRenderSampleScenePath(sample, scenePath, log)) {
        spdlog::error("[FullBodyCapture] Failed to override scene '{}': {}", scenePath, log);
        return 1;
    }

    const std::filesystem::path resolvedScene = resolveProjectPath(sample.desc.scenePath);
    scene::SceneDocument document;
    if (!document.load(resolvedScene)) {
        spdlog::error("[FullBodyCapture] Failed to load scene: {}", resolvedScene.string());
        return 1;
    }
    if (!document.documentWarning().empty()) {
        spdlog::warn("[FullBodyCapture] Scene warning: {}", document.documentWarning());
    }
    if (!hdriOverride.empty()) {
        auto env = document.environment();
        env.path = resolveProjectPath(hdriOverride);
        env.enabled = true;
        document.setEnvironment(env);
    }

    const auto taskInit = task::initializeTaskSystem({});
    if (!taskInit) { return 1; }
    struct TaskGuard { ~TaskGuard() { task::shutdownTaskSystem(); } } taskGuard;
    if (!SDL_Init(SDL_INIT_VIDEO)) { return 1; }
    struct SDLGuard { ~SDLGuard() { SDL_Quit(); } } sdlGuard;

    constexpr uint32_t kWidth = 1920u;
    constexpr uint32_t kHeight = 1080u;
    constexpr uint32_t kFrames = 12u;

    RenderGraphPreviewRenderer preview;
    if (!preview.subsystemHost()->configure<EnvironmentLightingSubsystem>(
            {.initialDecodeTimeoutMilliseconds = 15000}, log)) {
        spdlog::error("[FullBodyCapture] Configure EnvironmentLightingSubsystem failed: {}", log);
        return 1;
    }
    if (!preview.subsystemHost()->configure<CharacterRigSubsystem>(
            {.initialControls = rigControls}, log)) {
        spdlog::error("[FullBodyCapture] Configure CharacterRigSubsystem failed: {}", log);
        return 1;
    }
    const bool needStreamline = sample.desc.requiresStreamline;
    if (!preview.initialize(false, true, false, false, {}, needStreamline)) {
        spdlog::error("[FullBodyCapture] Preview init failed: {}", preview.lastLog());
        return 1;
    }
    preview.bindRuntimeScene(&document);
    preview.setEnvironment(document.environment());
    preview.setLighting(document.lighting());

    struct CaptureShot {
        const char* name;
        std::array<double, 3> eye;
        std::array<double, 3> center;
        double fovDeg;
    };
    // Detect vertical high-heel mountMatrix lift from primary source (+ procedural heel lift if requested)
    double liftY = 0.0;
    if (!document.sources().empty()) {
        const double ty = static_cast<double>(document.sources().front().mountMatrix.a13);
        if (std::isfinite(ty) && ty > 0.0 && ty <= 0.35) {
            liftY = ty;
        }
    }
    if (rigControls.highHeelMode == HighHeelPostureMode::ProceduralAnklePose &&
        rigControls.proceduralHeelHeightMeters > 0.0f) {
        liftY += static_cast<double>(rigControls.proceduralHeelHeightMeters) * 0.85;
    }
    spdlog::info("[FullBodyCapture] Auto vertical lift offset = {:+.4f} m (pose={}, procHeel={:.1f}cm, breath={})",
        liftY,
        static_cast<int>(rigControls.posePreset),
        rigControls.proceduralHeelHeightMeters * 100.0f,
        rigControls.breathingEnabled);

    const bool posedArms = rigControls.enabled && rigControls.posePreset != CharacterPosePreset::BindAPose;
    const double wristX = posedArms ? 0.25 : 0.35;
    const double wristY = posedArms ? 0.90 : 0.98;

    // Metric 1:1m standing character shots (feet soles Y=0.0m, height ~1.70m + liftY, eyes Y~1.59m + liftY,
    // neck Y~1.44m + liftY, L/R wrists adapted for BindAPose vs Relaxed/Runway, ankles/heels Y~0.00..0.26m)
    const std::vector<CaptureShot> shots = oitAngleSweep
        ? std::vector<CaptureShot>{
            {"OIT_01_UserFrontKnees",    { 0.04, 0.56 + liftY * 0.45,  0.68}, { 0.04, 0.52 + liftY * 0.45,  0.00}, 45.0},
            {"OIT_02_UserObliqueLeft",   {-0.29, 0.71,                 0.69}, { 0.03, 0.54,                -0.02}, 45.0},
            {"OIT_03_SideRightVeil",     { 0.78, 0.56 + liftY * 0.45,  0.18}, { 0.00, 0.52 + liftY * 0.45,  0.00}, 45.0},
            {"OIT_04_SideLeftOverlap",   {-0.78, 0.56 + liftY * 0.45,  0.18}, { 0.00, 0.52 + liftY * 0.45,  0.00}, 45.0},
            {"OIT_05_BackKneesVeil",     {-0.18, 0.58 + liftY * 0.45, -0.78}, { 0.00, 0.52 + liftY * 0.45,  0.00}, 45.0},
            {"OIT_06_LowUpwardKnees",    { 0.25, 0.22,                 0.72}, { 0.02, 0.56,                 0.00}, 45.0},
            {"OIT_07_HighDownwardLegs",  { 0.22, 1.15,                 0.75}, { 0.02, 0.55,                 0.00}, 45.0},
            {"OIT_08_FullBodyEditorZ",   { 0.00, 0.94 + liftY * 0.55,  2.55}, { 0.00, 0.88 + liftY * 0.50,  0.00}, 45.0},
        }
        : std::vector<CaptureShot>{
            {"FullBody_Front",            {0.00, 0.94 + liftY * 0.55,  2.82}, {0.00, 0.88 + liftY * 0.50,  0.00}, 38.0},
            {"FullBody_ThreeQuarter",     {1.55, 0.98 + liftY * 0.55,  2.30}, {0.00, 0.88 + liftY * 0.50,  0.00}, 38.0},
            {"FullBody_Back",             {0.00, 0.96 + liftY * 0.55, -2.82}, {0.00, 0.90 + liftY * 0.50,  0.00}, 38.0},
            {"Seam_FaceNeck",             {0.00, 1.54 + liftY,         0.56}, {0.00, 1.50 + liftY,         0.02}, 36.0},
            {"Seam_WristHands",           {wristX, wristY + liftY,     0.46}, {wristX, wristY - 0.02 + liftY, 0.02}, 36.0},
            {"Seam_AnkleFeet",            {0.00, 0.16 + liftY * 0.25,  0.72}, {0.00, 0.12 + liftY * 0.25, -0.02}, 34.0},
            {"Material_StockingsCloseup", {0.38, 0.56 + liftY * 0.45,  1.02}, {0.00, 0.52 + liftY * 0.45,  0.00}, 35.0},
            {"Material_TorsoFurGem",      {0.24, 1.30 + liftY * 0.80,  0.90}, {0.00, 1.24 + liftY * 0.80,  0.00}, 35.0},
        };
    const double znearVal = oitAngleSweep ? 0.001 : 0.03;

    std::filesystem::create_directories(outDir);
    nlohmann::json report = nlohmann::json::array();

    for (size_t idx = 0; idx < shots.size(); ++idx) {
        const auto& shot = shots[idx];
        nlohmann::json cam{
            {"eye", shot.eye},
            {"center", shot.center},
            {"up", {0.0, 1.0, 0.0}},
            {"fovDegrees", shot.fovDeg},
            {"projection", "perspective"},
            {"znear", znearVal},
            {"zfar", 100.0},
        };
        RenderView view;
        if (!view.setCameraProperties(cam) || !view.setRenderResolution(kWidth, kHeight)) {
            spdlog::error("[FullBodyCapture] Failed to configure RenderView for {}", shot.name);
            return 1;
        }
        view.setAdaptiveResolution(false);
        preview.bindRenderView(&view);

        RenderGraph g = sample.graph;
        const bool hasPathTrace = (g.findNode("PathTrace") != nullptr);
        const bool hasDlssRr = (g.findNode("DLSSRR") != nullptr);
        const bool isPathTraceRef = hasPathTrace && !hasDlssRr;
        if (auto* vb = g.findNode("VBuffer")) {
            vb->properties["camera"] = cam;
            vb->properties["temporalJitter"] = true;
        }
        if (auto* st = g.findNode("Strands")) {
            st->properties["camera"] = cam;
            st->properties["rasterMode"] = "meshShader";
            st->properties["temporalJitter"] = true;
        }
        if (auto* as = g.findNode("SceneAS")) {
            as->properties["camera"] = cam;
        }
        if (auto* pt = g.findNode("PathTrace")) {
            pt->properties["camera"] = cam;
            pt->properties["samples"] = 1;
            pt->properties["maxDepth"] = isPathTraceRef ? 8 : 6;
            pt->properties["accumulate"] = false;
        }
        if (auto* rr = g.findNode("DLSSRR")) {
            rr->properties["camera"] = cam;
            rr->properties["mode"] = "DLAA";
            rr->properties["resetSerial"] = int(idx + 1);
        }
        if (auto* sim = g.findNode("SimGuides")) {
            const float azRad = rigControls.smpWindAzimuthDeg * (3.14159265f / 180.0f);
            const float gWind = std::clamp(rigControls.smpWindStrength * 0.35f, 0.0f, 3.5f);
            sim->properties["wind"] = nlohmann::json::array({
                std::cos(azRad) * gWind, 0.0, std::sin(azRad) * gWind});
            sim->properties["windTurbulence"] = std::clamp(rigControls.smpWindTurbulence * 0.45f, 0.05f, 1.2f);
            sim->properties["resetSerial"] = int(idx + 1);
        }
        if (auto* res = g.findNode("Resolve")) {
            res->properties["resetSerial"] = int(idx + 1);
        }
        if (auto* fc = g.findNode("FringeComposite")) {
            fc->properties["resetSerial"] = int(idx + 1);
        }
        applyDlssSrOverrides(g, dlssOverrides);
        g.markDirty();

        const bool hasDlssNr = (g.findNode("DLSSNR") != nullptr);
        const char* outputPort = hasDlssNr ? "DLSSNR.color" : "FinalBlit.color";

        double vbufferMs = 0.0, deferredMs = 0.0, skinSssMs = 0.0;
        double strandsMs = 0.0, fiberMs = 0.0, dlssSrMs = 0.0, dlssNrMs = 0.0, pathTraceMs = 0.0, totalMs = 0.0;
        const uint32_t warmupFrames = isPathTraceRef ? 8u : ((g.findNode("DLSSSR") != nullptr || hasDlssNr) ? 24u : kFrames);
        for (uint32_t f = 0; f < warmupFrames; ++f) {
            const bool readback = !isPathTraceRef && (f == warmupFrames - 1u);
            if (!preview.render(g, kWidth, kHeight, outputPort, readback)) {
                spdlog::error("[FullBodyCapture] {} render failed: {}", shot.name, preview.lastLog());
                return 1;
            }
            std::vector<RenderGraphExecutionStats> stats;
            if (preview.collectCompletedGpuExecutionStats().transform([&](auto v) { stats = std::move(v); }) && !stats.empty()) {
                const auto& st = stats.back();
                totalMs = st.gpuMilliseconds;
                for (const auto& n : st.nodes) {
                    if (n.name == "VBuffer") { vbufferMs = n.gpuMilliseconds; }
                    else if (n.name == "Deferred") { deferredMs = n.gpuMilliseconds; }
                    else if (n.name == "SkinSSS") { skinSssMs = n.gpuMilliseconds; }
                    else if (n.name == "Strands") { strandsMs = n.gpuMilliseconds; }
                    else if (n.name == "Fiber") { fiberMs = n.gpuMilliseconds; }
                    else if (n.name == "DLSSSR" || n.name == "DLSSRR") { dlssSrMs = n.gpuMilliseconds; }
                    else if (n.name == "DLSSNR") { dlssNrMs = n.gpuMilliseconds; }
                    else if (n.name == "PathTrace") { pathTraceMs = n.gpuMilliseconds; }
                }
            }
        }
        if (isPathTraceRef) {
            constexpr int kPtRefSamples = 64;
            if (auto* pt = g.findNode("PathTrace")) {
                pt->runtimeProperties["samples"] = kPtRefSamples;
            }
            if (!preview.render(g, kWidth, kHeight, outputPort, true)) {
                spdlog::error("[FullBodyCapture] {} {}spp PathTrace reference render failed: {}",
                    shot.name, kPtRefSamples, preview.lastLog());
                return 1;
            }
        }
        const auto ppmPath = outDir / (std::string(shot.name) + ".ppm");
        writeRgba8Ppm(ppmPath, preview.pixels(), kWidth, kHeight);
        spdlog::info("[FullBodyCapture] Saved {} ({:.2f} ms total: VBuf={:.2f} Def={:.2f} SSS={:.2f} Str={:.2f} Fib={:.2f} PT={:.2f} DLSS={:.2f} NR={:.2f})",
            ppmPath.filename().string(), totalMs, vbufferMs, deferredMs, skinSssMs, strandsMs, fiberMs, pathTraceMs, dlssSrMs, dlssNrMs);
        report.push_back({
            {"shot", shot.name},
            {"vbufferMs", vbufferMs},
            {"deferredMs", deferredMs},
            {"skinSssMs", skinSssMs},
            {"strandsMs", strandsMs},
            {"fiberMs", fiberMs},
            {"pathTrace1sppMs", pathTraceMs},
            {"dlssSrMs", dlssSrMs},
            {"dlssNrMs", dlssNrMs},
            {"totalMs", totalMs},
        });
    }
    preview.bindRenderView(nullptr);
    std::ofstream(outDir / "FullBodyReport.json") << report.dump(2) << "\n";
    return 0;
}

int runSmpMotionCapture(
    const std::string& sampleId,
    const std::string& scenePath,
    const std::string& hdriOverride,
    const metallic::render::CharacterRigRuntimeControls& rigControls,
    const std::filesystem::path& outDir,
    const DLSSSROverrides& dlssOverrides)
{
    using namespace metallic;
    using namespace metallic::render;

    std::string log;
    RenderSampleLoadResult sample;
    if (!loadBuiltInRenderSample(sampleId, sample, log)) {
        spdlog::error("[SmpMotionCapture] Failed to load sample '{}': {}", sampleId, log);
        return 1;
    }
    if (!scenePath.empty() && !setRenderSampleScenePath(sample, scenePath, log)) {
        spdlog::error("[SmpMotionCapture] Failed to override scene '{}': {}", scenePath, log);
        return 1;
    }

    const std::filesystem::path resolvedScene = resolveProjectPath(sample.desc.scenePath);
    scene::SceneDocument document;
    if (!document.load(resolvedScene)) {
        spdlog::error("[SmpMotionCapture] Failed to load scene: {}", resolvedScene.string());
        return 1;
    }
    if (!hdriOverride.empty()) {
        auto env = document.environment();
        env.path = resolveProjectPath(hdriOverride);
        env.enabled = true;
        document.setEnvironment(env);
    }

    const auto taskInit = task::initializeTaskSystem({});
    if (!taskInit) { return 1; }
    struct TaskGuard { ~TaskGuard() { task::shutdownTaskSystem(); } } taskGuard;
    if (!SDL_Init(SDL_INIT_VIDEO)) { return 1; }
    struct SDLGuard { ~SDLGuard() { SDL_Quit(); } } sdlGuard;

    constexpr uint32_t kWidth = 1920u;
    constexpr uint32_t kHeight = 1080u;

    CharacterRigRuntimeControls simCtrl = rigControls;
    simCtrl.smpPrewarmFrames = 1u; // Use deterministic 60Hz stepping across timeline

    RenderGraphPreviewRenderer preview;
    if (!preview.subsystemHost()->configure<EnvironmentLightingSubsystem>(
            {.initialDecodeTimeoutMilliseconds = 15000}, log)) {
        return 1;
    }
    if (!preview.subsystemHost()->configure<CharacterRigSubsystem>(
            {.initialControls = simCtrl}, log)) {
        return 1;
    }
    if (!preview.initialize(false, true, false, false, {}, sample.desc.requiresStreamline)) {
        spdlog::error("[SmpMotionCapture] Preview init failed: {}", preview.lastLog());
        return 1;
    }
    preview.bindRuntimeScene(&document);
    preview.setEnvironment(document.environment());
    preview.setLighting(document.lighting());

    double liftY = 0.0;
    if (!document.sources().empty()) {
        const double ty = static_cast<double>(document.sources().front().mountMatrix.a13);
        if (std::isfinite(ty) && ty > 0.0 && ty <= 0.35) { liftY = ty; }
    }

    // 3/4 lower-to-full-body framing showing skirt/loincloth drape, thighs/knees collision, and vine leaves
    nlohmann::json cam{
        {"eye", {1.20, 0.88 + liftY * 0.55, 1.95}},
        {"center", {0.00, 0.84 + liftY * 0.50, 0.00}},
        {"up", {0.0, 1.0, 0.0}},
        {"fovDegrees", 38.0},
        {"projection", "perspective"},
        {"znear", 0.03},
        {"zfar", 100.0},
    };
    RenderView view;
    if (!view.setCameraProperties(cam) || !view.setRenderResolution(kWidth, kHeight)) {
        return 1;
    }
    view.setAdaptiveResolution(false);
    preview.bindRenderView(&view);

    RenderGraph g = sample.graph;
    if (auto* vb = g.findNode("VBuffer")) {
        vb->properties["camera"] = cam;
        vb->properties["temporalJitter"] = true;
    }
    if (auto* st = g.findNode("Strands")) {
        st->properties["camera"] = cam;
        st->properties["rasterMode"] = "meshShader";
        st->properties["temporalJitter"] = true;
    }
    if (auto* sim = g.findNode("SimGuides")) {
        const float azRad = simCtrl.smpWindAzimuthDeg * (3.14159265f / 180.0f);
        const float gWind = std::clamp(simCtrl.smpWindStrength * 0.35f, 0.0f, 3.5f);
        sim->properties["wind"] = nlohmann::json::array({std::cos(azRad) * gWind, 0.0, std::sin(azRad) * gWind});
        sim->properties["windTurbulence"] = std::clamp(simCtrl.smpWindTurbulence * 0.45f, 0.05f, 1.2f);
        sim->properties["resetSerial"] = 1;
    }
    applyDlssSrOverrides(g, dlssOverrides);
    g.markDirty();

    std::filesystem::create_directories(outDir);
    // Capture 4 snapshots at 60Hz frames: 12 (0.20s), 36 (0.60s), 60 (1.00s), 84 (1.40s)
    struct Snap { uint32_t frame; const char* name; };
    const std::array<Snap, 4> snaps{{
        {12u, "SMP_T0_20s"},
        {36u, "SMP_T0_60s"},
        {60u, "SMP_T1_00s"},
        {84u, "SMP_T1_40s"},
    }};
    uint32_t snapIdx = 0u;
    for (uint32_t f = 1u; f <= snaps.back().frame; ++f) {
        const bool readback = (snapIdx < snaps.size() && f == snaps[snapIdx].frame);
        if (!preview.render(g, kWidth, kHeight, "FinalBlit.color", readback)) {
            spdlog::error("[SmpMotionCapture] frame {} failed: {}", f, preview.lastLog());
            return 1;
        }
        if (readback) {
            const auto ppmPath = outDir / (std::string(snaps[snapIdx].name) + ".ppm");
            writeRgba8Ppm(ppmPath, preview.pixels(), kWidth, kHeight);
            spdlog::info("[SmpMotionCapture] Saved {} (frame {})", ppmPath.filename().string(), f);
            ++snapIdx;
        }
    }
    preview.bindRenderView(nullptr);
    return 0;
}

int runTimelineCapture(
    const std::string& sampleId,
    const std::string& scenePath,
    const std::string& hdriOverride,
    const metallic::render::CharacterRigRuntimeControls& rigControls,
    const std::filesystem::path& outDir,
    bool walkCycleMode,
    const DLSSSROverrides& dlssOverrides)
{
    using namespace metallic;
    using namespace metallic::render;

    std::string log;
    RenderSampleLoadResult sample;
    if (!loadBuiltInRenderSample(sampleId, sample, log)) {
        spdlog::error("[TimelineCapture] Failed to load sample '{}': {}", sampleId, log);
        return 1;
    }
    if (!scenePath.empty() && !setRenderSampleScenePath(sample, scenePath, log)) {
        spdlog::error("[TimelineCapture] Failed to override scene '{}': {}", scenePath, log);
        return 1;
    }

    const std::filesystem::path resolvedScene = resolveProjectPath(sample.desc.scenePath);
    scene::SceneDocument document;
    if (!document.load(resolvedScene)) {
        spdlog::error("[TimelineCapture] Failed to load scene: {}", resolvedScene.string());
        return 1;
    }
    if (!hdriOverride.empty()) {
        auto env = document.environment();
        env.path = resolveProjectPath(hdriOverride);
        env.enabled = true;
        document.setEnvironment(env);
    }

    const auto taskInit = task::initializeTaskSystem({});
    if (!taskInit) { return 1; }
    struct TaskGuard { ~TaskGuard() { task::shutdownTaskSystem(); } } taskGuard;
    if (!SDL_Init(SDL_INIT_VIDEO)) { return 1; }
    struct SDLGuard { ~SDLGuard() { SDL_Quit(); } } sdlGuard;

    constexpr uint32_t kWidth = 1920u;
    constexpr uint32_t kHeight = 1080u;

    CharacterRigRuntimeControls simCtrl = rigControls;
    simCtrl.smpPrewarmFrames = 1u; // Deterministic 60Hz stepping
    if (walkCycleMode) {
        simCtrl.posePreset = CharacterPosePreset::CatwalkWalk;
    }

    RenderGraphPreviewRenderer preview;
    if (!preview.subsystemHost()->configure<EnvironmentLightingSubsystem>(
            {.initialDecodeTimeoutMilliseconds = 15000}, log)) {
        return 1;
    }
    if (!preview.subsystemHost()->configure<CharacterRigSubsystem>(
            {.initialControls = simCtrl}, log)) {
        return 1;
    }
    if (!preview.initialize(false, true, false, false, {}, sample.desc.requiresStreamline)) {
        spdlog::error("[TimelineCapture] Preview init failed: {}", preview.lastLog());
        return 1;
    }
    preview.bindRuntimeScene(&document);
    preview.setEnvironment(document.environment());
    preview.setLighting(document.lighting());

    double liftY = 0.0;
    if (!document.sources().empty()) {
        const double ty = static_cast<double>(document.sources().front().mountMatrix.a13);
        if (std::isfinite(ty) && ty > 0.0 && ty <= 0.35) { liftY = ty; }
    }

    // 3/4 full-body view for walk stride + skirt + soft-body; portrait-to-hip view for idle micro-motion
    nlohmann::json cam = walkCycleMode
        ? nlohmann::json{
            {"eye", {1.55, 0.96 + liftY * 0.55, 2.25}},
            {"center", {0.00, 0.88 + liftY * 0.50, 0.00}},
            {"up", {0.0, 1.0, 0.0}},
            {"fovDegrees", 38.0},
            {"projection", "perspective"},
            {"znear", 0.03},
            {"zfar", 100.0},
          }
        : nlohmann::json{
            {"eye", {0.22, 1.32 + liftY * 0.85, 1.35}},
            {"center", {0.00, 1.24 + liftY * 0.85, 0.00}},
            {"up", {0.0, 1.0, 0.0}},
            {"fovDegrees", 36.0},
            {"projection", "perspective"},
            {"znear", 0.03},
            {"zfar", 100.0},
          };

    RenderView view;
    if (!view.setCameraProperties(cam) || !view.setRenderResolution(kWidth, kHeight)) {
        return 1;
    }
    view.setAdaptiveResolution(false);
    preview.bindRenderView(&view);

    RenderGraph g = sample.graph;
    if (auto* vb = g.findNode("VBuffer")) {
        vb->properties["camera"] = cam;
        vb->properties["temporalJitter"] = true;
    }
    if (auto* st = g.findNode("Strands")) {
        st->properties["camera"] = cam;
        st->properties["rasterMode"] = "meshShader";
        st->properties["temporalJitter"] = true;
    }
    if (auto* sim = g.findNode("SimGuides")) {
        const float azRad = simCtrl.smpWindAzimuthDeg * (3.14159265f / 180.0f);
        const float gWind = std::clamp(simCtrl.smpWindStrength * 0.35f, 0.0f, 3.5f);
        sim->properties["wind"] = nlohmann::json::array({std::cos(azRad) * gWind, 0.0, std::sin(azRad) * gWind});
        sim->properties["windTurbulence"] = std::clamp(simCtrl.smpWindTurbulence * 0.45f, 0.05f, 1.2f);
        sim->properties["resetSerial"] = 1;
    }
    applyDlssSrOverrides(g, dlssOverrides);
    g.markDirty();

    std::filesystem::create_directories(outDir);
    struct Snap { uint32_t frame; std::string name; };
    std::vector<Snap> snaps;
    if (walkCycleMode) {
        // Warm up 24 frames (0.40s) so soft-body & SMP are in steady gait oscillation,
        // then capture 6 evenly-spaced phases across 1 full stride cycle (60Hz / walkCadenceHz)
        const float cycleFrames = 60.0f / std::clamp(simCtrl.walkCadenceHz, 0.35f, 1.40f);
        for (uint32_t i = 0u; i < 6u; ++i) {
            const uint32_t fr = 24u + static_cast<uint32_t>(std::lround(cycleFrames * (static_cast<float>(i) / 6.0f)));
            char buf[32];
            std::snprintf(buf, sizeof(buf), "Walk_P%02u", i * 17u);
            snaps.push_back({fr, buf});
        }
    } else {
        // Idle micro-motion spans ~5.5s across sway + gaze plateau shifts (sampled at 0.5s, 2.0s, 3.5s, 5.0s)
        snaps = {
            {30u,  "Idle_T0_5s"},
            {120u, "Idle_T2_0s"},
            {210u, "Idle_T3_5s"},
            {300u, "Idle_T5_0s"},
        };
    }

    uint32_t snapIdx = 0u;
    for (uint32_t f = 1u; f <= snaps.back().frame; ++f) {
        const bool readback = (snapIdx < snaps.size() && f == snaps[snapIdx].frame);
        if (!preview.render(g, kWidth, kHeight, "FinalBlit.color", readback)) {
            spdlog::error("[TimelineCapture] frame {} failed: {}", f, preview.lastLog());
            return 1;
        }
        if (readback) {
            const auto ppmPath = outDir / (snaps[snapIdx].name + ".ppm");
            writeRgba8Ppm(ppmPath, preview.pixels(), kWidth, kHeight);
            spdlog::info("[TimelineCapture] Saved {} (frame {})", ppmPath.filename().string(), f);
            ++snapIdx;
        }
    }
    preview.bindRenderView(nullptr);
    return 0;
}

int runFacialExpressionsCapture(
    const std::string& sampleId,
    const std::string& scenePath,
    const std::string& hdriOverride,
    const metallic::render::CharacterRigRuntimeControls& baseRigControls,
    const std::filesystem::path& outDir,
    const DLSSSROverrides& dlssOverrides)
{
    using namespace metallic;
    using namespace metallic::render;

    std::string log;
    RenderSampleLoadResult sample;
    if (!loadBuiltInRenderSample(sampleId, sample, log)) {
        spdlog::error("[FacialCapture] Failed to load sample '{}': {}", sampleId, log);
        return 1;
    }
    if (!scenePath.empty() && !setRenderSampleScenePath(sample, scenePath, log)) {
        spdlog::error("[FacialCapture] Failed to override scene '{}': {}", scenePath, log);
        return 1;
    }

    const std::filesystem::path resolvedScene = resolveProjectPath(sample.desc.scenePath);
    scene::SceneDocument document;
    if (!document.load(resolvedScene)) {
        spdlog::error("[FacialCapture] Failed to load scene: {}", resolvedScene.string());
        return 1;
    }
    if (!hdriOverride.empty()) {
        auto env = document.environment();
        env.path = resolveProjectPath(hdriOverride);
        env.enabled = true;
        document.setEnvironment(env);
    }

    const auto taskInit = task::initializeTaskSystem({});
    if (!taskInit) { return 1; }
    struct TaskGuard { ~TaskGuard() { task::shutdownTaskSystem(); } } taskGuard;
    if (!SDL_Init(SDL_INIT_VIDEO)) { return 1; }
    struct SDLGuard { ~SDLGuard() { SDL_Quit(); } } sdlGuard;

    constexpr uint32_t kWidth = 1920u;
    constexpr uint32_t kHeight = 1080u;

    CharacterRigRuntimeControls initCtrl = baseRigControls;
    initCtrl.enabled = true;
    initCtrl.posePreset = CharacterPosePreset::BindAPose;
    initCtrl.breathingEnabled = false;
    initCtrl.idleMicroMotionEnabled = false;
    initCtrl.facialAnimationEnabled = true;
    initCtrl.autoBlinkEnabled = false;
    initCtrl.eyeMicroSaccadesEnabled = false;
    initCtrl.manualBlinkOverride = 0.0f;
    initCtrl.fixedTimeSeconds = 0.0f;

    RenderGraphPreviewRenderer preview;
    if (!preview.subsystemHost()->configure<EnvironmentLightingSubsystem>(
            {.initialDecodeTimeoutMilliseconds = 15000}, log)) {
        spdlog::error("[FacialCapture] Configure EnvironmentLightingSubsystem failed: {}", log);
        return 1;
    }
    if (!preview.subsystemHost()->configure<CharacterRigSubsystem>(
            {.initialControls = initCtrl}, log)) {
        spdlog::error("[FacialCapture] Configure CharacterRigSubsystem failed: {}", log);
        return 1;
    }
    if (!preview.initialize(false, true, false, false, {}, sample.desc.requiresStreamline)) {
        spdlog::error("[FacialCapture] Preview init failed: {}", preview.lastLog());
        return 1;
    }
    preview.bindRuntimeScene(&document);
    preview.setEnvironment(document.environment());
    preview.setLighting(document.lighting());

    double liftY = 0.0;
    if (!document.sources().empty()) {
        const double ty = static_cast<double>(document.sources().front().mountMatrix.a13);
        if (std::isfinite(ty) && ty > 0.0 && ty <= 0.35) {
            liftY = ty;
        }
    }

    struct FacialShot {
        const char* name;
        CharacterFacialExpressionPreset preset;
        CharacterEyeGazeMode gazeMode;
        float eyeYawDeg;
        float eyePitchDeg;
        float manualBlinkOverride;
        std::array<double, 3> eye;
        std::array<double, 3> center;
        double fovDeg;
    };

    const std::vector<FacialShot> shots = {
        {"01_Neutral_CameraLookAt",   CharacterFacialExpressionPreset::Neutral,     CharacterEyeGazeMode::LookAtCamera,  0.0f,   0.0f, 0.00f, {-0.10, 1.59 + liftY, 0.44}, {0.00, 1.565 + liftY, 0.06}, 34.0},
        {"02_MidBlink_50pct",         CharacterFacialExpressionPreset::Neutral,     CharacterEyeGazeMode::Forward,       0.0f,   0.0f, 0.50f, { 0.00, 1.58 + liftY, 0.44}, {0.00, 1.565 + liftY, 0.06}, 34.0},
        {"03_FullBlink_ClosedLashes", CharacterFacialExpressionPreset::Neutral,     CharacterEyeGazeMode::Forward,       0.0f,   0.0f, 1.00f, { 0.00, 1.58 + liftY, 0.44}, {0.00, 1.565 + liftY, 0.06}, 34.0},
        {"04_WarmSmile_GazeLeft",     CharacterFacialExpressionPreset::WarmSmile,   CharacterEyeGazeMode::Manual,       14.0f,   2.0f, 0.00f, { 0.00, 1.58 + liftY, 0.44}, {0.00, 1.560 + liftY, 0.06}, 34.0},
        {"05_Surprised_GazeUp",       CharacterFacialExpressionPreset::Surprised,   CharacterEyeGazeMode::Manual,        0.0f,  10.0f, 0.00f, { 0.00, 1.58 + liftY, 0.44}, {0.00, 1.565 + liftY, 0.06}, 34.0},
        {"06_Fierce_GazeRightDown",   CharacterFacialExpressionPreset::Fierce,      CharacterEyeGazeMode::Manual,      -13.0f,  -9.0f, 0.00f, { 0.00, 1.58 + liftY, 0.44}, {0.00, 1.565 + liftY, 0.06}, 34.0},
        {"07_PlayfulWink",            CharacterFacialExpressionPreset::PlayfulWink, CharacterEyeGazeMode::LookAtCamera,  0.0f,   0.0f, 0.00f, { 0.05, 1.58 + liftY, 0.44}, {0.00, 1.560 + liftY, 0.06}, 34.0},
    };

    std::filesystem::create_directories(outDir);
    CharacterRigSubsystem* rig = nullptr;

    for (size_t idx = 0; idx < shots.size(); ++idx) {
        const auto& s = shots[idx];
        nlohmann::json cam{
            {"eye", s.eye},
            {"center", s.center},
            {"up", {0.0, 1.0, 0.0}},
            {"fovDegrees", s.fovDeg},
            {"projection", "perspective"},
            {"znear", 0.02},
            {"zfar", 100.0},
        };
        RenderView view;
        if (!view.setCameraProperties(cam) || !view.setRenderResolution(kWidth, kHeight)) {
            spdlog::error("[FacialCapture] Failed to configure RenderView for {}", s.name);
            return 1;
        }
        view.setAdaptiveResolution(false);
        preview.bindRenderView(&view);

        RenderGraph g = sample.graph;
        if (auto* vb = g.findNode("VBuffer")) {
            vb->properties["camera"] = cam;
            vb->properties["temporalJitter"] = true;
        }
        if (auto* st = g.findNode("Strands")) {
            st->properties["camera"] = cam;
            st->properties["rasterMode"] = "meshShader";
            st->properties["temporalJitter"] = true;
        }
        if (auto* as = g.findNode("SceneAS")) {
            as->properties["camera"] = cam;
        }
        if (auto* sim = g.findNode("SimGuides")) {
            sim->properties["wind"] = nlohmann::json::array({0.0, 0.0, 0.0});
            sim->properties["windTurbulence"] = 0.0;
            sim->properties["resetSerial"] = int(idx + 1);
        }
        if (auto* res = g.findNode("Resolve")) { res->properties["resetSerial"] = int(idx + 1); }
        if (auto* fc = g.findNode("FringeComposite")) { fc->properties["resetSerial"] = int(idx + 1); }
        applyDlssSrOverrides(g, dlssOverrides);
        g.markDirty();

        const bool hasDlssNr = (g.findNode("DLSSNR") != nullptr);
        const char* outputPort = hasDlssNr ? "DLSSNR.color" : "FinalBlit.color";

        // Warm up once before applying preset on shot 0 (instantiates CharacterRigSubsystem & loads rig manifest!)
        if (idx == 0) {
            if (!preview.render(g, kWidth, kHeight, outputPort, false)) {
                spdlog::error("[FacialCapture] Initial rig-load frame failed: {}", preview.lastLog());
                return 1;
            }
            rig = preview.subsystemHost()->get<CharacterRigSubsystem>();
        }
        if (rig != nullptr) {
            auto c = rig->controls();
            c.facialAnimationEnabled = true;
            c.autoBlinkEnabled = false;
            c.eyeMicroSaccadesEnabled = false;
            c.eyeGazeMode = s.gazeMode;
            c.eyeManualYawDeg = s.eyeYawDeg;
            c.eyeManualPitchDeg = s.eyePitchDeg;
            c.manualBlinkOverride = s.manualBlinkOverride;
            c.blinkClosurePeak = 0.90f;
            c.eyelidGazeFollowStrength = 0.75f;
            rig->setControls(c);
            rig->applyFacialExpressionPreset(s.preset);
            rig->resetAnimationHistory();
        }

        constexpr uint32_t kWarmupFrames = 24u;
        double totalMs = 0.0;
        for (uint32_t f = 0; f < kWarmupFrames; ++f) {
            const bool readback = (f == kWarmupFrames - 1u);
            if (!preview.render(g, kWidth, kHeight, outputPort, readback)) {
                spdlog::error("[FacialCapture] {} render failed: {}", s.name, preview.lastLog());
                return 1;
            }
            std::vector<RenderGraphExecutionStats> stats;
            if (preview.collectCompletedGpuExecutionStats().transform([&](auto v) { stats = std::move(v); }) && !stats.empty()) {
                totalMs = stats.back().gpuMilliseconds;
            }
        }
        const auto ppmPath = outDir / (std::string(s.name) + ".ppm");
        writeRgba8Ppm(ppmPath, preview.pixels(), kWidth, kHeight);
        spdlog::info("[FacialCapture] Saved {} ({:.2f} ms GPU)", ppmPath.string(), totalMs);
    }

    if (rig != nullptr) {
        const auto st = rig->status();
        spdlog::info("[FacialCapture] Summary: facialSliders={} hasEyeRig={} morphEntries={}",
            st.facialSliderCount, st.hasEyeRig, st.morphEntryCount);
    }
    return 0;
}

int runStudioShowcaseCapture(
    const std::string& sampleId,
    const std::string& scenePath,
    const std::string& hdriOverride,
    const metallic::render::CharacterRigRuntimeControls& baseRigControls,
    const metallic::render::StudioLightingControls& baseStudioControls,
    const std::filesystem::path& outDir,
    const DLSSSROverrides& dlssOverrides)
{
    using namespace metallic;
    using namespace metallic::render;

    std::string log;
    RenderSampleLoadResult sample;
    if (!loadBuiltInRenderSample(sampleId, sample, log)) {
        spdlog::error("[StudioShowcase] Failed to load sample '{}': {}", sampleId, log);
        return 1;
    }
    if (!scenePath.empty() && !setRenderSampleScenePath(sample, scenePath, log)) {
        spdlog::error("[StudioShowcase] Failed to override scene '{}': {}", scenePath, log);
        return 1;
    }

    const std::filesystem::path resolvedScene = resolveProjectPath(sample.desc.scenePath);
    scene::SceneDocument document;
    if (!document.load(resolvedScene)) {
        spdlog::error("[StudioShowcase] Failed to load scene: {}", resolvedScene.string());
        return 1;
    }
    if (!hdriOverride.empty()) {
        auto env = document.environment();
        env.path = resolveProjectPath(hdriOverride);
        env.enabled = true;
        document.setEnvironment(env);
    }

    const auto taskInit = task::initializeTaskSystem({});
    if (!taskInit) { return 1; }
    struct TaskGuard { ~TaskGuard() { task::shutdownTaskSystem(); } } taskGuard;
    if (!SDL_Init(SDL_INIT_VIDEO)) { return 1; }
    struct SDLGuard { ~SDLGuard() { SDL_Quit(); } } sdlGuard;

    constexpr uint32_t kWidth = 1920u;
    constexpr uint32_t kHeight = 1080u;

    CharacterRigRuntimeControls initCtrl = baseRigControls;
    initCtrl.enabled = true;
    initCtrl.posePreset = CharacterPosePreset::RelaxedStudio;
    initCtrl.breathingEnabled = false;
    initCtrl.idleMicroMotionEnabled = false;
    initCtrl.facialAnimationEnabled = true;
    initCtrl.autoBlinkEnabled = false;
    initCtrl.eyeMicroSaccadesEnabled = false;
    initCtrl.eyeGazeMode = CharacterEyeGazeMode::LookAtCamera;
    initCtrl.initialFacialPreset = CharacterFacialExpressionPreset::SoftSmile;
    initCtrl.smpPrewarmFrames = initCtrl.smpPhysicsEnabled ? 36u : 0u;
    initCtrl.fixedTimeSeconds = 0.0f;

    RenderGraphPreviewRenderer preview;
    if (!preview.subsystemHost()->configure<EnvironmentLightingSubsystem>(
            {.initialDecodeTimeoutMilliseconds = 15000}, log)) {
        spdlog::error("[StudioShowcase] Configure EnvironmentLightingSubsystem failed: {}", log);
        return 1;
    }
    if (!preview.subsystemHost()->configure<CharacterRigSubsystem>(
            {.initialControls = initCtrl}, log)) {
        spdlog::error("[StudioShowcase] Configure CharacterRigSubsystem failed: {}", log);
        return 1;
    }
    if (!preview.initialize(false, true, false, false, {}, sample.desc.requiresStreamline)) {
        spdlog::error("[StudioShowcase] Preview init failed: {}", preview.lastLog());
        return 1;
    }
    preview.bindRuntimeScene(&document);

    float liftY = 0.0f;
    if (!document.sources().empty()) {
        const float ty = document.sources().front().mountMatrix.a13;
        if (std::isfinite(ty) && ty > 0.0f && ty <= 0.35f) {
            liftY = ty;
        }
    }
    const scene::LightingSettings authoredLighting = document.lighting();
    const scene::EnvironmentSettings authoredEnv = document.environment();

    enum class SlotMode : uint8_t { AllOn = 0, NoAccessories = 1, CoreLayer = 2 };
    struct ShowcaseShot {
        const char* name;
        StudioLightingPreset lightPreset;
        SlotMode slotMode;
        std::array<double, 3> eye;
        std::array<double, 3> center;
        double fovDeg;
    };

    const std::vector<ShowcaseShot> shots = {
        // 6 Portrait Studio Lighting Presets (upper-body/face 3/4 view showcasing SkinSSS, hair rim glow, wet cornea & lace)
        {"01_Light_SceneDefault",    StudioLightingPreset::SceneDefault,    SlotMode::AllOn,         {-0.22, 1.54 + liftY, 0.92}, {0.00, 1.44 + liftY, 0.02}, 36.0},
        {"02_Light_DualRimWarmCool", StudioLightingPreset::DualRimWarmCool, SlotMode::AllOn,         {-0.22, 1.54 + liftY, 0.92}, {0.00, 1.44 + liftY, 0.02}, 36.0},
        {"03_Light_SoftboxBeauty",   StudioLightingPreset::SoftboxBeauty,   SlotMode::AllOn,         {-0.22, 1.54 + liftY, 0.92}, {0.00, 1.44 + liftY, 0.02}, 36.0},
        {"04_Light_DramaticSideRim", StudioLightingPreset::DramaticSideRim, SlotMode::AllOn,         {-0.22, 1.54 + liftY, 0.92}, {0.00, 1.44 + liftY, 0.02}, 36.0},
        {"05_Light_GoldenHour",      StudioLightingPreset::GoldenHour,      SlotMode::AllOn,         {-0.22, 1.54 + liftY, 0.92}, {0.00, 1.44 + liftY, 0.02}, 36.0},
        {"06_Light_NeonCyberDuo",    StudioLightingPreset::NeonCyberDuo,    SlotMode::AllOn,         {-0.22, 1.54 + liftY, 0.92}, {0.00, 1.44 + liftY, 0.02}, 36.0},
        // 3 Modular Outfit Slot Toggle States (full-body view under DualRimWarmCool)
        {"07_Slots_FullOutfit",      StudioLightingPreset::DualRimWarmCool, SlotMode::AllOn,         { 0.32, 0.98 + liftY * 0.55, 2.55}, {0.00, 0.90 + liftY * 0.50, 0.00}, 38.0},
        {"08_Slots_NoAccessories",   StudioLightingPreset::DualRimWarmCool, SlotMode::NoAccessories, { 0.32, 0.98 + liftY * 0.55, 2.55}, {0.00, 0.90 + liftY * 0.50, 0.00}, 38.0},
        {"09_Slots_CoreLayer",       StudioLightingPreset::DualRimWarmCool, SlotMode::CoreLayer,     { 0.32, 0.98 + liftY * 0.55, 2.55}, {0.00, 0.90 + liftY * 0.50, 0.00}, 38.0},
    };

    auto containsLower = [](const std::string& hay, std::initializer_list<const char*> needles) -> bool {
        std::string low = toLowerAscii(hay);
        for (const char* n : needles) {
            if (low.find(n) != std::string::npos) { return true; }
        }
        return false;
    };
    auto applySlotMode = [&](SlotMode mode) {
        for (const auto& src : document.sources()) {
            if (src.id == "character" || src.id == "main") { continue; }
            bool want = true;
            if (mode == SlotMode::NoAccessories) {
                want = !containsLower(src.id, {"belt", "waistrim", "necklace", "shoulder", "collar", "knee", "vine", "hat", "cape", "blindfold", "thighband", "bracer", "cloak"});
            } else if (mode == SlotMode::CoreLayer) {
                const std::string lowId = toLowerAscii(src.id);
                want = (lowId == "outfit_bra" || lowId.ends_with("_bra")) ||
                    containsLower(lowId, {"panty", "undersuit", "bodysuit", "stocking", "shoes", "boots", "glove"});
            }
            if (src.enabled != want) {
                (void)document.Scene::setSourceEnabled(src.id, want);
            }
        }
    };

    std::filesystem::create_directories(outDir);
    for (size_t idx = 0; idx < shots.size(); ++idx) {
        const auto& s = shots[idx];
        applySlotMode(s.slotMode);

        StudioLightingControls sc = baseStudioControls;
        sc.preset = s.lightPreset;
        scene::LightingSettings evalLighting;
        scene::EnvironmentSettings evalEnv;
        evaluateStudioLightingPreset(sc, authoredLighting, authoredEnv, liftY, evalLighting, evalEnv);
        preview.setEnvironment(evalEnv);
        preview.setLighting(evalLighting);

        nlohmann::json cam{
            {"eye", s.eye},
            {"center", s.center},
            {"up", {0.0, 1.0, 0.0}},
            {"fovDegrees", s.fovDeg},
            {"projection", "perspective"},
            {"znear", 0.02},
            {"zfar", 100.0},
        };
        RenderView view;
        if (!view.setCameraProperties(cam) || !view.setRenderResolution(kWidth, kHeight)) {
            spdlog::error("[StudioShowcase] Failed to configure RenderView for {}", s.name);
            return 1;
        }
        view.setAdaptiveResolution(false);
        preview.bindRenderView(&view);

        RenderGraph g = sample.graph;
        if (auto* vb = g.findNode("VBuffer")) {
            vb->properties["camera"] = cam;
            vb->properties["temporalJitter"] = true;
        }
        if (auto* st = g.findNode("Strands")) {
            st->properties["camera"] = cam;
            st->properties["rasterMode"] = "meshShader";
            st->properties["temporalJitter"] = true;
        }
        if (auto* as = g.findNode("SceneAS")) {
            as->properties["camera"] = cam;
        }
        if (auto* sim = g.findNode("SimGuides")) {
            sim->properties["wind"] = nlohmann::json::array({0.0, 0.0, 0.0});
            sim->properties["windTurbulence"] = 0.0;
            sim->properties["resetSerial"] = int(idx + 1);
        }
        if (auto* res = g.findNode("Resolve")) { res->properties["resetSerial"] = int(idx + 1); }
        if (auto* fc = g.findNode("FringeComposite")) { fc->properties["resetSerial"] = int(idx + 1); }
        applyDlssSrOverrides(g, dlssOverrides);
        g.markDirty();

        const bool hasDlssNr = (g.findNode("DLSSNR") != nullptr);
        const char* outputPort = hasDlssNr ? "DLSSNR.color" : "FinalBlit.color";

        constexpr uint32_t kWarmupFrames = 24u;
        double totalMs = 0.0;
        for (uint32_t f = 0; f < kWarmupFrames; ++f) {
            const bool readback = (f == kWarmupFrames - 1u);
            if (!preview.render(g, kWidth, kHeight, outputPort, readback)) {
                spdlog::error("[StudioShowcase] {} render failed: {}", s.name, preview.lastLog());
                return 1;
            }
            std::vector<RenderGraphExecutionStats> stats;
            if (preview.collectCompletedGpuExecutionStats().transform([&](auto v) { stats = std::move(v); }) && !stats.empty()) {
                totalMs = stats.back().gpuMilliseconds;
            }
        }
        const auto ppmPath = outDir / (std::string(s.name) + ".ppm");
        writeRgba8Ppm(ppmPath, preview.pixels(), kWidth, kHeight);
        spdlog::info("[StudioShowcase] Saved {} ({}, {:.2f} ms GPU)",
            ppmPath.string(), studioLightingPresetName(s.lightPreset), totalMs);
    }
    return 0;
}

std::filesystem::path resolveHairstyleAssetPath(std::string_view query, bool metricFullBody, std::string& outDisplayName)
{
    if (query.empty()) {
        return {};
    }
    std::error_code ec;
    const std::filesystem::path direct = resolveProjectPath(query);
    if (std::filesystem::is_regular_file(direct, ec)) {
        outDisplayName = direct.stem().stem().string();
        return direct;
    }

    const std::filesystem::path root = std::filesystem::path(PROJECT_SOURCE_DIR) /
        (metricFullBody
            ? "Asset/LookDev/GroomShowcase/LocalCharacters/AnnieFullBody/Grooms"
            : "Asset/LookDev/GroomShowcase/Candidates/SkyrimAnnie/Grooms");
    if (!std::filesystem::is_directory(root, ec)) {
        return {};
    }
    const std::string qLow = toLowerAscii(query);
    std::filesystem::path partialMatch;
    std::string partialName;
    for (const auto& dirEntry : std::filesystem::directory_iterator(root, ec)) {
        if (ec || !dirEntry.is_directory()) { continue; }
        const std::string dirLow = toLowerAscii(dirEntry.path().filename().string());
        if (dirLow.find("eyelash") != std::string::npos || dirLow.find("lash") != std::string::npos ||
            dirLow.find("eyebrow") != std::string::npos || dirLow.find("brow") != std::string::npos) {
            continue;
        }
        for (const auto& fileEntry : std::filesystem::directory_iterator(dirEntry.path(), ec)) {
            if (ec || !fileEntry.is_regular_file()) { continue; }
            const std::string fname = fileEntry.path().filename().string();
            const std::string fnameLow = toLowerAscii(fname);
            if (!fnameLow.ends_with(".strands.json")) { continue; }
            const std::string stem = fname.substr(0u, fname.size() - std::string_view(".strands.json").size());
            const std::string stemLow = toLowerAscii(stem);
            if (stemLow == qLow || dirLow == qLow) {
                outDisplayName = stem;
                return fileEntry.path();
            }
            if (partialMatch.empty() && (stemLow.find(qLow) != std::string::npos || dirLow.find(qLow) != std::string::npos)) {
                partialMatch = fileEntry.path();
                partialName = stem;
            }
        }
    }
    if (!partialMatch.empty()) {
        outDisplayName = partialName;
        return partialMatch;
    }
    return {};
}

bool swapPrimaryScalpHairstyle(
    metallic::scene::Scene& scene,
    const std::filesystem::path& assetPath,
    const std::string& displayName)
{
    if (assetPath.empty()) {
        return false;
    }
    auto isPrimaryScalp = [](const metallic::scene::GroomInstance& inst) -> bool {
        const std::string comb = toLowerAscii(inst.name + " " + inst.assetPath.generic_string());
        return comb.find("eyelash") == std::string::npos &&
            comb.find("lash") == std::string::npos &&
            comb.find("eyebrow") == std::string::npos &&
            comb.find("brow") == std::string::npos;
    };
    for (const auto& inst : scene.groomInstances()) {
        if (isPrimaryScalp(inst)) {
            metallic::scene::GroomInstance updated = inst;
            updated.assetPath = assetPath;
            if (!displayName.empty()) {
                updated.name = displayName;
            }
            updated.visible = true;
            return scene.setGroomInstance(std::move(updated));
        }
    }
    return false;
}

int runHairShowcaseCapture(
    const std::string& sampleId,
    const std::string& scenePath,
    const std::string& hdriOverride,
    const metallic::render::CharacterRigRuntimeControls& baseRigControls,
    const metallic::render::StudioLightingControls& baseStudioControls,
    const std::filesystem::path& outDir,
    const DLSSSROverrides& dlssOverrides)
{
    using namespace metallic;
    using namespace metallic::render;

    std::string log;
    RenderSampleLoadResult sample;
    if (!loadBuiltInRenderSample(sampleId, sample, log)) {
        spdlog::error("[HairShowcase] Failed to load sample '{}': {}", sampleId, log);
        return 1;
    }
    if (!scenePath.empty() && !setRenderSampleScenePath(sample, scenePath, log)) {
        spdlog::error("[HairShowcase] Failed to override scene '{}': {}", scenePath, log);
        return 1;
    }

    const std::filesystem::path resolvedScene = resolveProjectPath(sample.desc.scenePath);
    scene::SceneDocument document;
    if (!document.load(resolvedScene)) {
        spdlog::error("[HairShowcase] Failed to load scene: {}", resolvedScene.string());
        return 1;
    }
    if (!hdriOverride.empty()) {
        auto env = document.environment();
        env.path = resolveProjectPath(hdriOverride);
        env.enabled = true;
        document.setEnvironment(env);
    }

    // Hide any headwear/blindfold slots so crown, bangs, eyebrows and lashes are unobstructed.
    for (const auto& src : document.sources()) {
        const std::string lowId = toLowerAscii(src.id);
        if (lowId.find("hat") != std::string::npos || lowId.find("blindfold") != std::string::npos ||
            lowId.find("hood") != std::string::npos || lowId.find("helmet") != std::string::npos) {
            if (src.enabled) {
                (void)document.Scene::setSourceEnabled(src.id, false);
            }
        }
    }

    const bool isMetricScene =
        toLowerAscii(resolvedScene.generic_string()).find("localcharacters") != std::string::npos ||
        toLowerAscii(resolvedScene.generic_string()).find("anniefullbody") != std::string::npos;

    const auto taskInit = task::initializeTaskSystem({});
    if (!taskInit) { return 1; }
    struct TaskGuard { ~TaskGuard() { task::shutdownTaskSystem(); } } taskGuard;
    if (!SDL_Init(SDL_INIT_VIDEO)) { return 1; }
    struct SDLGuard { ~SDLGuard() { SDL_Quit(); } } sdlGuard;

    constexpr uint32_t kWidth = 1920u;
    constexpr uint32_t kHeight = 1080u;

    CharacterRigRuntimeControls initCtrl = baseRigControls;
    initCtrl.enabled = true;
    initCtrl.posePreset = CharacterPosePreset::RelaxedStudio;
    initCtrl.breathingEnabled = false;
    initCtrl.idleMicroMotionEnabled = false;
    initCtrl.facialAnimationEnabled = true;
    initCtrl.autoBlinkEnabled = false;
    initCtrl.eyeMicroSaccadesEnabled = false;
    initCtrl.eyeGazeMode = CharacterEyeGazeMode::LookAtCamera;
    initCtrl.initialFacialPreset = CharacterFacialExpressionPreset::SoftSmile;
    initCtrl.smpPrewarmFrames = initCtrl.smpPhysicsEnabled ? 36u : 0u;
    initCtrl.fixedTimeSeconds = 0.0f;

    RenderGraphPreviewRenderer preview;
    if (!preview.subsystemHost()->configure<EnvironmentLightingSubsystem>(
            {.initialDecodeTimeoutMilliseconds = 15000}, log)) {
        spdlog::error("[HairShowcase] Configure EnvironmentLightingSubsystem failed: {}", log);
        return 1;
    }
    if (!preview.subsystemHost()->configure<CharacterRigSubsystem>(
            {.initialControls = initCtrl}, log)) {
        spdlog::error("[HairShowcase] Configure CharacterRigSubsystem failed: {}", log);
        return 1;
    }
    if (!preview.initialize(false, true, false, false, {}, sample.desc.requiresStreamline)) {
        spdlog::error("[HairShowcase] Preview init failed: {}", preview.lastLog());
        return 1;
    }
    preview.bindRuntimeScene(&document);

    float liftY = 0.0f;
    if (!document.sources().empty()) {
        const float ty = document.sources().front().mountMatrix.a13;
        if (std::isfinite(ty) && ty > 0.0f && ty <= 0.35f) {
            liftY = ty;
        }
    }
    StudioLightingControls sc = baseStudioControls;
    if (sc.isDefaultUnmodified()) {
        sc.preset = StudioLightingPreset::DualRimWarmCool;
    }
    scene::LightingSettings evalLighting;
    scene::EnvironmentSettings evalEnv;
    evaluateStudioLightingPreset(sc, document.lighting(), document.environment(), liftY, evalLighting, evalEnv);
    preview.setEnvironment(evalEnv);
    preview.setLighting(evalLighting);

    const nlohmann::json cam{
        {"eye", {-0.18, 1.56 + liftY, 0.88}},
        {"center", {0.00, 1.49 + liftY, 0.02}},
        {"up", {0.0, 1.0, 0.0}},
        {"fovDegrees", 34.0},
        {"projection", "perspective"},
        {"znear", 0.02},
        {"zfar", 100.0},
    };
    RenderView view;
    if (!view.setCameraProperties(cam) || !view.setRenderResolution(kWidth, kHeight)) {
        spdlog::error("[HairShowcase] Failed to configure RenderView");
        return 1;
    }
    view.setAdaptiveResolution(false);
    preview.bindRenderView(&view);

    RenderGraph g = sample.graph;
    if (auto* vb = g.findNode("VBuffer")) {
        vb->properties["camera"] = cam;
        vb->properties["temporalJitter"] = true;
    }
    if (auto* st = g.findNode("Strands")) {
        st->properties["camera"] = cam;
        st->properties["rasterMode"] = "meshShader";
        st->properties["temporalJitter"] = true;
    }
    if (auto* as = g.findNode("SceneAS")) {
        as->properties["camera"] = cam;
    }
    if (auto* sim = g.findNode("SimGuides")) {
        sim->properties["wind"] = nlohmann::json::array({0.0, 0.0, 0.0});
        sim->properties["windTurbulence"] = 0.0;
    }
    applyDlssSrOverrides(g, dlssOverrides);

    struct HairShot {
        const char* filename;
        const char* hairstyle;
        GroomHairDyePreset dye;
    };
    // Grouped by hairstyle so consecutive dye changes verify zero-reload GPU material updates!
    const std::vector<HairShot> shots = {
        {"01_WolfCut_Default",          "KoralinaWolfCut", GroomHairDyePreset::AssetDefault},
        {"02_WolfCut_ChestnutCopper",   "KoralinaWolfCut", GroomHairDyePreset::ChestnutCopper},
        {"03_WolfCut_SakuraRose",       "KoralinaWolfCut", GroomHairDyePreset::SakuraRose},
        {"04_AnnieCoven_Default",       "AnnieCoven",      GroomHairDyePreset::AssetDefault},
        {"05_AnnieCoven_HoneyBlonde",   "AnnieCoven",      GroomHairDyePreset::HoneyBlonde},
        {"06_AnnieCoven_CrimsonWine",   "AnnieCoven",      GroomHairDyePreset::CrimsonWine},
        {"07_KoralinaBae_Default",      "KoralinaBae",     GroomHairDyePreset::AssetDefault},
        {"08_KoralinaBae_PlatinumSilver","KoralinaBae",    GroomHairDyePreset::PlatinumSilver},
        {"09_KoralinaBae_MidnightBlue", "KoralinaBae",     GroomHairDyePreset::MidnightBlue},
    };

    GroomSubsystem* groomSub = preview.subsystemHost()->get<GroomSubsystem>();

    const bool hasDlssNr = (g.findNode("DLSSNR") != nullptr);
    const char* outputPort = hasDlssNr ? "DLSSNR.color" : "FinalBlit.color";

    std::filesystem::create_directories(outDir);
    std::string activeHairstyle;
    for (size_t idx = 0; idx < shots.size(); ++idx) {
        const auto& s = shots[idx];
        const bool styleChanged = (activeHairstyle != s.hairstyle);
        if (styleChanged) {
            std::string displayName;
            const std::filesystem::path hsPath = resolveHairstyleAssetPath(s.hairstyle, isMetricScene, displayName);
            if (hsPath.empty() || !swapPrimaryScalpHairstyle(document, hsPath, displayName)) {
                spdlog::error("[HairShowcase] Failed to resolve/swap hairstyle '{}'", s.hairstyle);
                return 1;
            }
            activeHairstyle = s.hairstyle;
            if (auto* sim = g.findNode("SimGuides")) { sim->properties["resetSerial"] = int(idx + 1); }
            if (auto* res = g.findNode("Resolve")) { res->properties["resetSerial"] = int(idx + 1); }
            if (auto* fc = g.findNode("FringeComposite")) { fc->properties["resetSerial"] = int(idx + 1); }
            g.markDirty();
        } else {
            // Pure material dye change: do NOT mark graph dirty or reset SimGuides!
            if (auto* res = g.findNode("Resolve")) { res->properties["resetSerial"] = int(idx + 1); }
            if (auto* fc = g.findNode("FringeComposite")) { fc->properties["resetSerial"] = int(idx + 1); }
        }

        if (groomSub == nullptr) {
            groomSub = preview.subsystemHost()->get<GroomSubsystem>();
        }
        const GroomHairAppearanceOverride targetDye = makeGroomHairDyeOverride(s.dye);
        if (groomSub != nullptr) {
            groomSub->setHairAppearanceOverride(targetDye);
        }

        const uint64_t geomUploadsBefore = groomSub != nullptr ? groomSub->snapshot().geometryUploadCount : 0u;
        const uint64_t matUploadsBefore = groomSub != nullptr ? groomSub->snapshot().materialUploadCount : 0u;

        constexpr uint32_t kWarmupFrames = 20u;
        double totalMs = 0.0;
        for (uint32_t f = 0; f < kWarmupFrames; ++f) {
            const bool readback = (f == kWarmupFrames - 1u);
            if (!preview.render(g, kWidth, kHeight, outputPort, readback)) {
                spdlog::error("[HairShowcase] {} render failed: {}", s.filename, preview.lastLog());
                return 1;
            }
            if (groomSub == nullptr) {
                groomSub = preview.subsystemHost()->get<GroomSubsystem>();
                if (groomSub != nullptr && targetDye.enabled) {
                    groomSub->setHairAppearanceOverride(targetDye);
                }
            }
            std::vector<RenderGraphExecutionStats> stats;
            if (preview.collectCompletedGpuExecutionStats().transform([&](auto v) { stats = std::move(v); }) && !stats.empty()) {
                totalMs = stats.back().gpuMilliseconds;
            }
        }

        const uint32_t segCount = groomSub != nullptr ? groomSub->snapshot().segmentCount : 0u;
        const uint32_t guideCount = groomSub != nullptr ? groomSub->snapshot().guideCount : 0u;
        const uint64_t deltaGeom = groomSub != nullptr ? (groomSub->snapshot().geometryUploadCount - geomUploadsBefore) : 0u;
        const uint64_t deltaMat = groomSub != nullptr ? (groomSub->snapshot().materialUploadCount - matUploadsBefore) : 0u;
        const auto ppmPath = outDir / (std::string(s.filename) + ".ppm");
        writeRgba8Ppm(ppmPath, preview.pixels(), kWidth, kHeight);
        spdlog::info(
            "[HairShowcase] Saved {} (style={}, dye={}, segs={}, guides={}, +geomUploads={}, +matUploads={}, {:.2f} ms GPU)",
            ppmPath.filename().string(),
            s.hairstyle,
            groomHairDyePresetLabel(s.dye),
            segCount,
            guideCount,
            deltaGeom,
            deltaMat,
            totalMs);
    }
    return 0;
}

int runCameraShowcaseCapture(
    const std::string& sampleId,
    const std::string& scenePath,
    const std::string& hdriOverride,
    const metallic::render::CharacterRigRuntimeControls& baseRigControls,
    const metallic::render::StudioLightingControls& baseStudioControls,
    const std::filesystem::path& outDir,
    const DLSSSROverrides& dlssOverrides)
{
    using namespace metallic;
    using namespace metallic::render;

    std::string log;
    RenderSampleLoadResult sample;
    if (!loadBuiltInRenderSample(sampleId, sample, log)) {
        spdlog::error("[CameraShowcase] Failed to load sample '{}': {}", sampleId, log);
        return 1;
    }
    if (!scenePath.empty() && !setRenderSampleScenePath(sample, scenePath, log)) {
        spdlog::error("[CameraShowcase] Failed to override scene '{}': {}", scenePath, log);
        return 1;
    }

    const std::filesystem::path resolvedScene = resolveProjectPath(sample.desc.scenePath);
    scene::SceneDocument document;
    if (!document.load(resolvedScene)) {
        spdlog::error("[CameraShowcase] Failed to load scene: {}", resolvedScene.string());
        return 1;
    }
    if (!hdriOverride.empty()) {
        auto env = document.environment();
        env.path = resolveProjectPath(hdriOverride);
        env.enabled = true;
        document.setEnvironment(env);
    }

    // Hide blindfold/hat if present so facial presets and 360 turntable show eyes & hair cleanly.
    for (const auto& src : document.sources()) {
        const std::string lowId = toLowerAscii(src.id);
        if (lowId.find("blindfold") != std::string::npos || lowId.find("hat") != std::string::npos) {
            if (src.enabled) {
                (void)document.Scene::setSourceEnabled(src.id, false);
            }
        }
    }

    const bool isMetricScene =
        toLowerAscii(resolvedScene.generic_string()).find("localcharacters") != std::string::npos ||
        toLowerAscii(resolvedScene.generic_string()).find("anniefullbody") != std::string::npos;

    const auto taskInit = task::initializeTaskSystem({});
    if (!taskInit) { return 1; }
    struct TaskGuard { ~TaskGuard() { task::shutdownTaskSystem(); } } taskGuard;
    if (!SDL_Init(SDL_INIT_VIDEO)) { return 1; }
    struct SDLGuard { ~SDLGuard() { SDL_Quit(); } } sdlGuard;

    constexpr uint32_t kWidth = 1920u;
    constexpr uint32_t kHeight = 1080u;

    CharacterRigRuntimeControls initCtrl = baseRigControls;
    initCtrl.enabled = true;
    initCtrl.posePreset = CharacterPosePreset::RelaxedStudio;
    initCtrl.breathingEnabled = false;
    initCtrl.idleMicroMotionEnabled = false;
    initCtrl.facialAnimationEnabled = true;
    initCtrl.autoBlinkEnabled = false;
    initCtrl.eyeMicroSaccadesEnabled = false;
    initCtrl.eyeGazeMode = CharacterEyeGazeMode::LookAtCamera;
    initCtrl.initialFacialPreset = CharacterFacialExpressionPreset::SoftSmile;
    initCtrl.smpPrewarmFrames = initCtrl.smpPhysicsEnabled ? 36u : 0u;
    initCtrl.fixedTimeSeconds = 0.0f;

    RenderGraphPreviewRenderer preview;
    if (!preview.subsystemHost()->configure<EnvironmentLightingSubsystem>(
            {.initialDecodeTimeoutMilliseconds = 15000}, log)) {
        spdlog::error("[CameraShowcase] Configure EnvironmentLightingSubsystem failed: {}", log);
        return 1;
    }
    if (!preview.subsystemHost()->configure<CharacterRigSubsystem>(
            {.initialControls = initCtrl}, log)) {
        spdlog::error("[CameraShowcase] Configure CharacterRigSubsystem failed: {}", log);
        return 1;
    }
    if (!preview.initialize(false, true, false, false, {}, sample.desc.requiresStreamline)) {
        spdlog::error("[CameraShowcase] Preview init failed: {}", preview.lastLog());
        return 1;
    }
    preview.bindRuntimeScene(&document);

    float liftY = 0.0f;
    if (!document.sources().empty()) {
        const float ty = document.sources().front().mountMatrix.a13;
        if (std::isfinite(ty) && ty > 0.0f && ty <= 0.35f) {
            liftY = ty;
        }
    }

    StudioLightingControls sc = baseStudioControls;
    if (sc.isDefaultUnmodified()) {
        sc.preset = StudioLightingPreset::DualRimWarmCool;
    }
    scene::LightingSettings evalLighting;
    scene::EnvironmentSettings evalEnv;
    evaluateStudioLightingPreset(sc, document.lighting(), document.environment(), liftY, evalLighting, evalEnv);
    preview.setEnvironment(evalEnv);
    preview.setLighting(evalLighting);

    struct CamShot {
        const char* filename;
        CharacterCameraPreset preset;
        float focalMm;
        float azimuthOffsetDeg;
    };
    const std::vector<CamShot> shots = {
        {"01_Cam_FullBody_50mm",       CharacterCameraPreset::FullBodyFront,  50.0f,    0.0f},
        {"02_Cam_UpperBust_85mm",      CharacterCameraPreset::UpperBodyBust,  85.0f,    0.0f},
        {"03_Cam_FaceCloseup_85mm",    CharacterCameraPreset::FaceCloseup,    85.0f,    0.0f},
        {"04_Cam_SideProfile_85mm",    CharacterCameraPreset::SideProfile,    85.0f,    0.0f},
        {"05_Cam_BackDetail_50mm",     CharacterCameraPreset::BackDetail,     50.0f,    0.0f},
        {"06_Cam_LowAngleRunway_35mm", CharacterCameraPreset::LowAngleRunway, 35.0f,    0.0f},
        {"07_Lens_FaceCloseup_35mm",   CharacterCameraPreset::FaceCloseup,    35.0f,    0.0f},
        {"08_Turntable_120deg",        CharacterCameraPreset::FullBodyFront,  50.0f,  120.0f},
        {"09_Turntable_240deg",        CharacterCameraPreset::FullBodyFront,  50.0f, -120.0f},
    };

    std::filesystem::create_directories(outDir);
    for (size_t idx = 0; idx < shots.size(); ++idx) {
        const auto& s = shots[idx];
        CharacterCameraControls cc{};
        cc.activePreset = s.preset;
        cc.focalLengthMm = s.focalMm;
        cc.orbitAzimuthOffsetDeg = s.azimuthOffsetDeg;
        const nlohmann::json cam = evaluateCharacterCameraPreset(cc, liftY, isMetricScene);

        RenderView view;
        if (!view.setCameraProperties(cam) || !view.setRenderResolution(kWidth, kHeight)) {
            spdlog::error("[CameraShowcase] Failed to configure RenderView for {}", s.filename);
            return 1;
        }
        view.setAdaptiveResolution(false);
        view.cameraCut();
        preview.bindRenderView(&view);

        RenderGraph g = sample.graph;
        if (auto* vb = g.findNode("VBuffer")) {
            vb->properties["camera"] = cam;
            vb->properties["temporalJitter"] = true;
        }
        if (auto* st = g.findNode("Strands")) {
            st->properties["camera"] = cam;
            st->properties["rasterMode"] = "meshShader";
            st->properties["temporalJitter"] = true;
        }
        if (auto* as = g.findNode("SceneAS")) {
            as->properties["camera"] = cam;
        }
        if (auto* sim = g.findNode("SimGuides")) {
            sim->properties["wind"] = nlohmann::json::array({0.0, 0.0, 0.0});
            sim->properties["windTurbulence"] = 0.0;
            sim->properties["resetSerial"] = int(idx + 1);
        }
        if (auto* res = g.findNode("Resolve")) { res->properties["resetSerial"] = int(idx + 1); }
        if (auto* fc = g.findNode("FringeComposite")) { fc->properties["resetSerial"] = int(idx + 1); }
        applyDlssSrOverrides(g, dlssOverrides);
        g.markDirty();

        const bool hasDlssNr = (g.findNode("DLSSNR") != nullptr);
        const char* outputPort = hasDlssNr ? "DLSSNR.color" : "FinalBlit.color";

        constexpr uint32_t kWarmupFrames = 20u;
        double totalMs = 0.0;
        for (uint32_t f = 0; f < kWarmupFrames; ++f) {
            const bool readback = (f == kWarmupFrames - 1u);
            if (!preview.render(g, kWidth, kHeight, outputPort, readback)) {
                spdlog::error("[CameraShowcase] {} render failed: {}", s.filename, preview.lastLog());
                return 1;
            }
            std::vector<RenderGraphExecutionStats> stats;
            if (preview.collectCompletedGpuExecutionStats().transform([&](auto v) { stats = std::move(v); }) && !stats.empty()) {
                totalMs = stats.back().gpuMilliseconds;
            }
        }
        const auto ppmPath = outDir / (std::string(s.filename) + ".ppm");
        writeRgba8Ppm(ppmPath, preview.pixels(), kWidth, kHeight);
        spdlog::info("[CameraShowcase] Saved {} (preset={}, {:.0f}mm vFOV={:.1f}deg az={:+.0f}deg, {:.2f} ms GPU)",
            ppmPath.filename().string(),
            characterCameraPresetLabel(s.preset),
            s.focalMm,
            focalLengthMmToVerticalFovDeg(s.focalMm),
            s.azimuthOffsetDeg,
            totalMs);
    }
    return 0;
}

float computeAutoFocusDistanceM(
    const nlohmann::json& cam,
    float liftY,
    bool isMetricFullBody,
    const metallic::scene::Scene* scene = nullptr,
    const metallic::render::CharacterRigSubsystem* rig = nullptr)
{
    const auto& e = cam.at("eye");
    const auto& c = cam.at("center");
    const double ex = e[0].get<double>();
    const double ey = e[1].get<double>();
    const double ez = e[2].get<double>();
    const double cx = c[0].get<double>();
    const double cy = c[1].get<double>();
    const double cz = c[2].get<double>();
    const double dx = cx - ex;
    const double dy = cy - ey;
    const double dz = cz - ez;
    const double len = std::sqrt(dx * dx + dy * dy + dz * dz);
    if (!std::isfinite(len) || len < 1e-4) {
        return 1.8f;
    }
    const double fx = dx / len;
    const double fy = dy / len;
    const double fz = dz / len;
    double ax = 0.0;
    double ay = isMetricFullBody ? (1.575 + static_cast<double>(liftY)) : 0.14;
    double az = isMetricFullBody ? 0.080 : 0.10;
    if (rig != nullptr && scene != nullptr) {
        metallic::render::CharacterEyeAutoFocusResult eyeAf{};
        const float3 camPos(static_cast<float>(ex), static_cast<float>(ey), static_cast<float>(ez));
        const float3 camFwd(static_cast<float>(fx), static_cast<float>(fy), static_cast<float>(fz));
        if (rig->getLiveEyeAutoFocusWorldPos(scene, camPos, camFwd, eyeAf)) {
            ax = static_cast<double>(eyeAf.anchorWorldPos.x);
            ay = static_cast<double>(eyeAf.anchorWorldPos.y);
            az = static_cast<double>(eyeAf.anchorWorldPos.z);
        }
    }
    const double viewZ = (ax - ex) * fx + (ay - ey) * fy + (az - ez) * fz;
    const double focus = (std::isfinite(viewZ) && viewZ > 0.05) ? viewZ : len;
    return static_cast<float>(std::clamp(focus, 0.05, 50.0));
}

void applyDepthOfFieldNodeProperties(
    metallic::render::RenderGraph& g,
    const metallic::render::CharacterDoFControls& dof,
    float effectiveFocusM,
    float focalLengthMm)
{
    if (auto* dofNode = g.findNode(metallic::render::kDepthOfFieldGraphNodeName)) {
        dofNode->properties["enabled"] = dof.enabled;
        dofNode->properties["fStop"] = dof.fStop;
        dofNode->properties["focusDistanceM"] = effectiveFocusM;
        dofNode->properties["focalLengthMm"] = focalLengthMm;
        dofNode->properties["maxBlurRadiusPx"] = dof.maxBlurRadiusPx;
        dofNode->properties["bokehHighlightBoost"] = dof.bokehHighlightBoost;
        (void)g.setNodeRuntimeProperty(dofNode->id, "enabled", dof.enabled);
        (void)g.setNodeRuntimeProperty(dofNode->id, "fStop", dof.fStop);
        (void)g.setNodeRuntimeProperty(dofNode->id, "focusDistanceM", effectiveFocusM);
        (void)g.setNodeRuntimeProperty(dofNode->id, "focalLengthMm", focalLengthMm);
        (void)g.setNodeRuntimeProperty(dofNode->id, "maxBlurRadiusPx", dof.maxBlurRadiusPx);
        (void)g.setNodeRuntimeProperty(dofNode->id, "bokehHighlightBoost", dof.bokehHighlightBoost);
    }
}

struct ImageParityMetrics {
    double mae = 0.0;
    double rmse = 0.0;
    double psnrDb = 99.99;
    uint32_t maxDiff = 0u;
};

ImageParityMetrics computeRgba8Parity(
    const std::vector<uint32_t>& a,
    const std::vector<uint32_t>& b,
    uint32_t width,
    uint32_t height)
{
    ImageParityMetrics m{};
    const size_t pixelCount = size_t(width) * size_t(height);
    if (pixelCount == 0u || a.size() < pixelCount || b.size() < pixelCount) {
        m.mae = 255.0;
        m.rmse = 255.0;
        m.psnrDb = 0.0;
        m.maxDiff = 255u;
        return m;
    }
    const auto* pa = reinterpret_cast<const uint8_t*>(a.data());
    const auto* pb = reinterpret_cast<const uint8_t*>(b.data());
    double sumAbs = 0.0;
    double sumSq = 0.0;
    uint32_t maxD = 0u;
    for (size_t i = 0u; i < pixelCount; ++i) {
        for (size_t c = 0u; c < 3u; ++c) {
            const int diff = std::abs(int(pa[i * 4u + c]) - int(pb[i * 4u + c]));
            sumAbs += static_cast<double>(diff);
            sumSq += static_cast<double>(diff * diff);
            maxD = std::max(maxD, static_cast<uint32_t>(diff));
        }
    }
    const double n = static_cast<double>(pixelCount * 3u);
    m.mae = sumAbs / n;
    m.rmse = std::sqrt(sumSq / n);
    m.maxDiff = maxD;
    if (m.rmse <= 1e-12) {
        m.psnrDb = 99.99;
    } else {
        m.psnrDb = 20.0 * std::log10(255.0 / m.rmse);
    }
    return m;
}

int runM35ShowcaseCapture(
    const std::string& sampleId,
    const std::string& scenePath,
    const std::string& hdriOverride,
    const metallic::render::CharacterRigRuntimeControls& baseRigControls,
    const metallic::render::StudioLightingControls& baseStudioControls,
    const std::filesystem::path& outDir,
    const DLSSSROverrides& dlssOverrides)
{
    using namespace metallic;
    using namespace metallic::render;

    std::string log;
    RenderSampleLoadResult sample;
    if (!loadBuiltInRenderSample(sampleId, sample, log)) {
        spdlog::error("[M35Showcase] Failed to load sample '{}': {}", sampleId, log);
        return 1;
    }
    if (!scenePath.empty() && !setRenderSampleScenePath(sample, scenePath, log)) {
        spdlog::error("[M35Showcase] Failed to override scene '{}': {}", scenePath, log);
        return 1;
    }
    if (sample.graph.findNode(kDepthOfFieldGraphNodeName) == nullptr) {
        spdlog::error("[M35Showcase] Pipeline sample '{}' does not include a '{}' node.",
            sampleId, kDepthOfFieldGraphNodeName);
        return 1;
    }

    const std::filesystem::path resolvedScene = resolveProjectPath(sample.desc.scenePath);
    scene::SceneDocument document;
    if (!document.load(resolvedScene)) {
        spdlog::error("[M35Showcase] Failed to load scene: {}", resolvedScene.string());
        return 1;
    }
    if (!hdriOverride.empty()) {
        auto env = document.environment();
        env.path = resolveProjectPath(hdriOverride);
        env.enabled = true;
        document.setEnvironment(env);
    }

    const bool isMetricScene =
        toLowerAscii(resolvedScene.generic_string()).find("localcharacters") != std::string::npos ||
        toLowerAscii(resolvedScene.generic_string()).find("anniefullbody") != std::string::npos;

    const auto taskInit = task::initializeTaskSystem({});
    if (!taskInit) { return 1; }
    struct TaskGuard { ~TaskGuard() { task::shutdownTaskSystem(); } } taskGuard;
    if (!SDL_Init(SDL_INIT_VIDEO)) { return 1; }
    struct SDLGuard { ~SDLGuard() { SDL_Quit(); } } sdlGuard;

    constexpr uint32_t kWidth = 1920u;
    constexpr uint32_t kHeight = 1080u;
    constexpr uint32_t kWarmupFrames = 24u;

    CharacterRigRuntimeControls initCtrl = baseRigControls;
    initCtrl.enabled = true;
    initCtrl.posePreset = CharacterPosePreset::RelaxedStudio;
    initCtrl.breathingEnabled = false;
    initCtrl.idleMicroMotionEnabled = false;
    initCtrl.facialAnimationEnabled = true;
    initCtrl.autoBlinkEnabled = false;
    initCtrl.eyeMicroSaccadesEnabled = false;
    initCtrl.manualBlinkOverride = 0.0f;
    initCtrl.eyeGazeMode = CharacterEyeGazeMode::LookAtCamera;
    initCtrl.initialFacialPreset = CharacterFacialExpressionPreset::SoftSmile;
    initCtrl.smpPrewarmFrames = initCtrl.smpPhysicsEnabled ? 36u : 0u;
    initCtrl.fixedTimeSeconds = 0.0f;

    RenderGraphPreviewRenderer preview;
    if (!preview.subsystemHost()->configure<EnvironmentLightingSubsystem>(
            {.initialDecodeTimeoutMilliseconds = 15000}, log)) {
        spdlog::error("[M35Showcase] Configure EnvironmentLightingSubsystem failed: {}", log);
        return 1;
    }
    if (!preview.subsystemHost()->configure<CharacterRigSubsystem>(
            {.initialControls = initCtrl}, log)) {
        spdlog::error("[M35Showcase] Configure CharacterRigSubsystem failed: {}", log);
        return 1;
    }
    if (!preview.initialize(false, true, false, false, {}, sample.desc.requiresStreamline)) {
        spdlog::error("[M35Showcase] Preview init failed: {}", preview.lastLog());
        return 1;
    }
    preview.bindRuntimeScene(&document);

    const scene::LightingSettings authoredLighting = document.lighting();
    const scene::EnvironmentSettings authoredEnv = document.environment();

    float baseLiftY = 0.0f;
    if (!document.sources().empty()) {
        const float ty = document.sources().front().mountMatrix.a13;
        if (std::isfinite(ty) && ty > 0.0f && ty <= 0.35f) {
            baseLiftY = ty;
        }
    }

    auto hideHeadwearSlots = [&]() {
        for (const auto& src : document.sources()) {
            const std::string lowId = toLowerAscii(src.id);
            const bool hide = lowId.find("blindfold") != std::string::npos ||
                lowId.find("hat") != std::string::npos ||
                lowId.find("hood") != std::string::npos ||
                lowId.find("helmet") != std::string::npos;
            if (hide && src.enabled) {
                (void)document.Scene::setSourceEnabled(src.id, false);
            }
        }
    };
    hideHeadwearSlots();

    StudioLightingControls sweepStudio = baseStudioControls;
    if (sweepStudio.isDefaultUnmodified()) {
        sweepStudio.preset = StudioLightingPreset::DualRimWarmCool;
    }
    {
        scene::LightingSettings evalLighting;
        scene::EnvironmentSettings evalEnv;
        evaluateStudioLightingPreset(sweepStudio, authoredLighting, authoredEnv, baseLiftY, evalLighting, evalEnv);
        preview.setEnvironment(evalEnv);
        preview.setLighting(evalLighting);
    }

    struct ShotGPUTimings {
        double totalMs = 0.0;
        double dofMs = 0.0;
        double vbufferMs = 0.0;
        double deferredMs = 0.0;
        double skinSssMs = 0.0;
        double strandsMs = 0.0;
        double dlssSrMs = 0.0;
    };

    int nextResetSerial = 1;
    const bool hasDlssNr = (sample.graph.findNode("DLSSNR") != nullptr);
    const char* outputPort = hasDlssNr ? "DLSSNR.color" : "FinalBlit.color";

    auto renderConfiguredShot = [&](
        const std::string& shotName,
        const CharacterCameraControls& camCtrl,
        const CharacterDoFControls& dofCtrl,
        uint32_t frameCount,
        float liftY,
        float& outFocusM,
        ShotGPUTimings& outTimings) -> bool {
        const nlohmann::json cam = evaluateCharacterCameraPreset(camCtrl, liftY, isMetricScene);
        const CharacterRigSubsystem* rigBefore = preview.subsystemHost()->get<CharacterRigSubsystem>();
        const float autoFocusM = computeAutoFocusDistanceM(cam, liftY, isMetricScene, &document, rigBefore);
        outFocusM = dofCtrl.autoFocusFace ? autoFocusM : std::clamp(dofCtrl.focusDistanceM, 0.05f, 50.0f);

        RenderView view;
        if (!view.setCameraProperties(cam) || !view.setRenderResolution(kWidth, kHeight)) {
            spdlog::error("[M35Showcase] Failed to configure RenderView for {}", shotName);
            return false;
        }
        view.setAdaptiveResolution(false);
        view.cameraCut();
        preview.bindRenderView(&view);

        RenderGraph g = sample.graph;
        const int serial = nextResetSerial++;
        if (auto* vb = g.findNode("VBuffer")) {
            vb->properties["camera"] = cam;
            vb->properties["temporalJitter"] = true;
        }
        if (auto* st = g.findNode("Strands")) {
            st->properties["camera"] = cam;
            st->properties["rasterMode"] = "meshShader";
            st->properties["temporalJitter"] = true;
        }
        if (auto* as = g.findNode("SceneAS")) {
            as->properties["camera"] = cam;
        }
        if (auto* sim = g.findNode("SimGuides")) {
            sim->properties["wind"] = nlohmann::json::array({0.0, 0.0, 0.0});
            sim->properties["windTurbulence"] = 0.0;
            sim->properties["resetSerial"] = serial;
        }
        if (auto* res = g.findNode("Resolve")) { res->properties["resetSerial"] = serial; }
        if (auto* fc = g.findNode("FringeComposite")) { fc->properties["resetSerial"] = serial; }
        if (auto* dlss = g.findNode("DLSSSR")) { dlss->properties["resetSerial"] = serial; }
        applyDlssSrOverrides(g, dlssOverrides);
        applyDepthOfFieldNodeProperties(g, dofCtrl, outFocusM, camCtrl.focalLengthMm);
        g.markDirty();

        outTimings = {};
        for (uint32_t f = 0u; f < frameCount; ++f) {
            const bool readback = (f == frameCount - 1u);
            if (!preview.render(g, kWidth, kHeight, outputPort, readback)) {
                spdlog::error("[M35Showcase] {} render failed: {}", shotName, preview.lastLog());
                preview.bindRenderView(nullptr);
                return false;
            }
            // Refresh live Eye-AF after frame 0 rig pose evaluation (handles first load and pose transitions).
            if (f == 0u && dofCtrl.enabled && dofCtrl.autoFocusFace) {
                const CharacterRigSubsystem* liveRig = preview.subsystemHost()->get<CharacterRigSubsystem>();
                const float liveFocusM = computeAutoFocusDistanceM(cam, liftY, isMetricScene, &document, liveRig);
                if (std::abs(liveFocusM - outFocusM) > 1e-4f) {
                    outFocusM = liveFocusM;
                    applyDepthOfFieldNodeProperties(g, dofCtrl, outFocusM, camCtrl.focalLengthMm);
                }
            }
            std::vector<RenderGraphExecutionStats> stats;
            if (preview.collectCompletedGpuExecutionStats().transform([&](auto v) { stats = std::move(v); }) && !stats.empty()) {
                const auto& st = stats.back();
                outTimings.totalMs = st.gpuMilliseconds;
                for (const auto& n : st.nodes) {
                    if (n.name == kDepthOfFieldGraphNodeName) { outTimings.dofMs = n.gpuMilliseconds; }
                    else if (n.name == "VBuffer") { outTimings.vbufferMs = n.gpuMilliseconds; }
                    else if (n.name == "Deferred") { outTimings.deferredMs = n.gpuMilliseconds; }
                    else if (n.name == "SkinSSS") { outTimings.skinSssMs = n.gpuMilliseconds; }
                    else if (n.name == "Strands") { outTimings.strandsMs = n.gpuMilliseconds; }
                    else if (n.name == "DLSSSR" || n.name == "DLSSRR") { outTimings.dlssSrMs = n.gpuMilliseconds; }
                }
            }
        }
        preview.bindRenderView(nullptr);
        return true;
    };

    std::filesystem::create_directories(outDir);
    nlohmann::json shotsReport = nlohmann::json::array();

    // =========================================================================
    // Pillar A: Cinematic DoF Aperture Sweep (85mm Bust & Closeup + Focus Pull)
    // =========================================================================
    struct DoFShowcaseShot {
        const char* filename;
        CharacterCameraPreset camPreset;
        float focalMm;
        bool dofEnabled;
        float fStop;
        bool autoFocus;
        float focusOffsetFromAutoM;
        float highlightBoost;
    };
    const std::vector<DoFShowcaseShot> dofShots = {
        {"01_Bust85_DoF_Off",                  CharacterCameraPreset::UpperBodyBust, 85.0f, false, 2.8f, true,   0.00f, 0.35f},
        {"02_Bust85_DoF_f5_6",                 CharacterCameraPreset::UpperBodyBust, 85.0f, true,  5.6f, true,   0.00f, 0.35f},
        {"03_Bust85_DoF_f2_8",                 CharacterCameraPreset::UpperBodyBust, 85.0f, true,  2.8f, true,   0.00f, 0.40f},
        {"04_Bust85_DoF_f1_4",                 CharacterCameraPreset::UpperBodyBust, 85.0f, true,  1.4f, true,   0.00f, 0.45f},
        {"05_Closeup85_Focus_Eyes_f1_4",       CharacterCameraPreset::FaceCloseup,   85.0f, true,  1.4f, true,   0.00f, 0.45f},
        {"06_Closeup85_FocusPull_Near_f1_4",   CharacterCameraPreset::FaceCloseup,   85.0f, true,  1.4f, false, -0.16f, 0.45f},
        {"07_Closeup85_FocusPull_Far_f1_4",    CharacterCameraPreset::FaceCloseup,   85.0f, true,  1.4f, false, +0.35f, 0.45f},
    };

    double bustDofOffMs = 0.0;
    double bustDofF14TotalMs = 0.0;
    double bustDofF14PassMs = 0.0;

    for (const auto& s : dofShots) {
        CharacterCameraControls cc{};
        cc.activePreset = s.camPreset;
        cc.focalLengthMm = s.focalMm;

        const nlohmann::json previewCam = evaluateCharacterCameraPreset(cc, baseLiftY, isMetricScene);
        const CharacterRigSubsystem* currentRig = preview.subsystemHost()->get<CharacterRigSubsystem>();
        const float autoM = computeAutoFocusDistanceM(previewCam, baseLiftY, isMetricScene, &document, currentRig);

        CharacterDoFControls dof{};
        dof.enabled = s.dofEnabled;
        dof.autoFocusFace = s.autoFocus;
        dof.fStop = s.fStop;
        dof.focusDistanceM = std::clamp(autoM + s.focusOffsetFromAutoM, 0.05f, 50.0f);
        dof.maxBlurRadiusPx = 32.0f;
        dof.bokehHighlightBoost = s.highlightBoost;

        float usedFocusM = dof.focusDistanceM;
        ShotGPUTimings timings{};
        if (!renderConfiguredShot(s.filename, cc, dof, kWarmupFrames, baseLiftY, usedFocusM, timings)) {
            return 1;
        }
        const auto ppmPath = outDir / (std::string(s.filename) + ".ppm");
        writeRgba8Ppm(ppmPath, preview.pixels(), kWidth, kHeight);
        spdlog::info(
            "[M35Showcase] Saved {} (DoF={}, f/{:.1f}, focus={:.3f}m {}, {:.0f}mm | total={:.2f}ms, DoF={:.2f}ms)",
            ppmPath.filename().string(),
            dof.enabled ? "ON" : "OFF",
            dof.fStop,
            usedFocusM,
            dof.autoFocusFace ? "auto" : "manual",
            cc.focalLengthMm,
            timings.totalMs,
            timings.dofMs);

        if (std::string_view(s.filename) == "01_Bust85_DoF_Off") {
            bustDofOffMs = timings.totalMs;
        } else if (std::string_view(s.filename) == "04_Bust85_DoF_f1_4") {
            bustDofF14TotalMs = timings.totalMs;
            bustDofF14PassMs = timings.dofMs;
        }

        shotsReport.push_back({
            {"shot", s.filename},
            {"dofEnabled", dof.enabled},
            {"fStop", dof.fStop},
            {"autoFocusFace", dof.autoFocusFace},
            {"focusDistanceM", usedFocusM},
            {"focalLengthMm", cc.focalLengthMm},
            {"totalMs", timings.totalMs},
            {"dofMs", timings.dofMs},
            {"vbufferMs", timings.vbufferMs},
            {"deferredMs", timings.deferredMs},
            {"strandsMs", timings.strandsMs},
            {"dlssSrMs", timings.dlssSrMs},
        });
    }

    // =========================================================================
    // Pillar B: Full LookDev JSON Preset Round-Trip Test (Reference vs Reloaded)
    // =========================================================================
    CharacterRigSubsystem* rig = preview.subsystemHost()->get<CharacterRigSubsystem>();
    GroomSubsystem* groomSub = preview.subsystemHost()->get<GroomSubsystem>();
    if (rig == nullptr || groomSub == nullptr) {
        spdlog::error("[M35Showcase] Required subsystems unavailable for preset round-trip (rig={}, groom={})",
            rig != nullptr, groomSub != nullptr);
        return 1;
    }

    // Resolve KoralinaBae (styled) and KoralinaWolfCut (reset) hairstyles
    std::string baeDisplayName;
    const std::filesystem::path baeHairPath = resolveHairstyleAssetPath("KoralinaBae", isMetricScene, baeDisplayName);
    std::string wolfDisplayName;
    const std::filesystem::path wolfHairPath = resolveHairstyleAssetPath("KoralinaWolfCut", isMetricScene, wolfDisplayName);

    // 1. Apply styled state for Reference capture
    for (const auto& src : document.sources()) {
        if (src.id == "character" || src.id == "main") { continue; }
        const std::string lowId = toLowerAscii(src.id);
        const bool hideAccessory =
            lowId.find("hat") != std::string::npos ||
            lowId.find("blindfold") != std::string::npos ||
            lowId.find("cape") != std::string::npos ||
            lowId.find("cloak") != std::string::npos ||
            lowId.find("necklace") != std::string::npos ||
            lowId.find("belt") != std::string::npos ||
            lowId.find("waistrim") != std::string::npos ||
            lowId.find("vine") != std::string::npos;
        const bool want = !hideAccessory;
        if (src.enabled != want) {
            (void)document.Scene::setSourceEnabled(src.id, want);
        }
    }
    if (!baeHairPath.empty()) {
        (void)swapPrimaryScalpHairstyle(document, baeHairPath, baeDisplayName);
    }
    GroomHairAppearanceOverride styledDye = makeGroomHairDyeOverride(GroomHairDyePreset::SakuraRose);
    styledDye.harmonizeEyebrows = true;
    groomSub->setHairAppearanceOverride(styledDye);

    {
        CharacterRigRuntimeControls rc = rig->controls();
        rc.enabled = true;
        rc.posePreset = CharacterPosePreset::RelaxedStudio;
        rc.breathingEnabled = false;
        rc.idleMicroMotionEnabled = false;
        rc.facialAnimationEnabled = true;
        rc.autoBlinkEnabled = false;
        rc.eyeMicroSaccadesEnabled = false;
        rc.manualBlinkOverride = 0.0f;
        rc.eyeGazeMode = CharacterEyeGazeMode::LookAtCamera;
        rc.fixedTimeSeconds = 0.0f;
        rig->setControls(rc);
        std::map<std::string, float> styledBodyMorphs = {
            {"Breasts", 0.45f},
            {"Waist", -0.25f},
            {"Hips", 0.35f},
        };
        rig->applyMorphAndFacialState(
            CharacterFacialExpressionPreset::WarmSmile,
            {},
            styledBodyMorphs);
        rig->resetSmpSimulation();
        rig->resetAnimationHistory();
    }

    StudioLightingControls styledLighting{};
    styledLighting.preset = StudioLightingPreset::DramaticSideRim;
    styledLighting.rigAzimuthOffsetDeg = 18.0f;
    styledLighting.rimIntensityScale = 1.25f;
    {
        scene::LightingSettings evalLighting;
        scene::EnvironmentSettings evalEnv;
        evaluateStudioLightingPreset(styledLighting, authoredLighting, authoredEnv, baseLiftY, evalLighting, evalEnv);
        preview.setEnvironment(evalEnv);
        preview.setLighting(evalLighting);
    }

    CharacterCameraControls styledCamera{};
    styledCamera.activePreset = CharacterCameraPreset::UpperBodyBust;
    styledCamera.focalLengthMm = 85.0f;
    styledCamera.orbitAzimuthOffsetDeg = 14.0f;
    styledCamera.distanceScale = 0.94f;

    CharacterDoFControls styledDoF{};
    styledDoF.enabled = true;
    styledDoF.autoFocusFace = true;
    styledDoF.fStop = 2.0f;
    styledDoF.maxBlurRadiusPx = 32.0f;
    styledDoF.bokehHighlightBoost = 0.45f;

    float refFocusM = 1.8f;
    ShotGPUTimings refTimings{};
    if (!renderConfiguredShot("08_Preset_Reference", styledCamera, styledDoF, kWarmupFrames, baseLiftY, refFocusM, refTimings)) {
        return 1;
    }
    const std::vector<uint32_t> refPixels = preview.pixels();
    const auto refPpmPath = outDir / "08_Preset_Reference.ppm";
    writeRgba8Ppm(refPpmPath, refPixels, kWidth, kHeight);
    spdlog::info(
        "[M35Showcase] Saved {} (style={}, dye={}, expr=WarmSmile, light={}, f/{:.1f}, focus={:.3f}m | total={:.2f}ms, DoF={:.2f}ms)",
        refPpmPath.filename().string(),
        baeDisplayName.empty() ? "default" : baeDisplayName,
        groomHairDyePresetLabel(styledDye.preset),
        studioLightingPresetName(styledLighting.preset),
        styledDoF.fStop,
        refFocusM,
        refTimings.totalMs,
        refTimings.dofMs);

    // 2. Capture live state & serialize to LookDev JSON preset file
    CharacterLookDevPreset presetToSave{};
    presetToSave.schemaVersion = kCharacterLookDevPresetSchemaVersion;
    presetToSave.name = "M35_RoundTrip_Test";
    presetToSave.notes = "M3.5 automated DoF + LookDev JSON preset round-trip verification";
    presetToSave.savedTimestamp = currentUtcTimestampIso8601();
    presetToSave.outfitScenePath = normalizeLookDevAssetPathForPreset(resolvedScene);
    presetToSave.outfitSlotVisibility = captureOutfitSlotVisibility(document);
    presetToSave.groom = captureCharacterGroomState(document, groomSub);
    presetToSave.rig = captureCharacterRigPresetState(*rig);
    presetToSave.lighting = styledLighting;
    presetToSave.camera = styledCamera;
    presetToSave.dof = styledDoF;
    presetToSave.dof.focusDistanceM = refFocusM;

    const std::filesystem::path presetJsonPath = outDir / "M35_RoundTrip_Test.lookdev_preset.json";
    std::string presetError;
    if (!saveCharacterLookDevPresetFile(presetJsonPath, presetToSave, presetError)) {
        spdlog::error("[M35Showcase] Failed to save LookDev preset JSON '{}': {}", presetJsonPath.string(), presetError);
        return 1;
    }
    spdlog::info("[M35Showcase] Saved LookDev preset JSON -> '{}'", presetJsonPath.string());

    // 3. Reset ALL state to completely different defaults & render 8 frames (aligning Halton jitter mod 16: 24 + 8 = 32)
    for (const auto& src : document.sources()) {
        if (src.id == "character" || src.id == "main") { continue; }
        if (!src.enabled) {
            (void)document.Scene::setSourceEnabled(src.id, true);
        }
    }
    if (!wolfHairPath.empty()) {
        (void)swapPrimaryScalpHairstyle(document, wolfHairPath, wolfDisplayName);
    }
    groomSub->setHairAppearanceOverride(makeGroomHairDyeOverride(GroomHairDyePreset::JetObsidian));
    {
        CharacterRigRuntimeControls resetRc = rig->controls();
        resetRc.posePreset = CharacterPosePreset::BindAPose;
        resetRc.eyeGazeMode = CharacterEyeGazeMode::Forward;
        rig->setControls(resetRc);
        rig->applyMorphAndFacialState(CharacterFacialExpressionPreset::Fierce, {}, {});
        rig->resetSmpSimulation();
        rig->resetAnimationHistory();
    }
    {
        StudioLightingControls resetLight{};
        resetLight.preset = StudioLightingPreset::NeonCyberDuo;
        resetLight.rigAzimuthOffsetDeg = -60.0f;
        scene::LightingSettings evalLighting;
        scene::EnvironmentSettings evalEnv;
        evaluateStudioLightingPreset(resetLight, authoredLighting, authoredEnv, baseLiftY, evalLighting, evalEnv);
        preview.setEnvironment(evalEnv);
        preview.setLighting(evalLighting);
    }
    CharacterCameraControls resetCamera{};
    resetCamera.activePreset = CharacterCameraPreset::FullBodyFront;
    resetCamera.focalLengthMm = 35.0f;
    resetCamera.orbitAzimuthOffsetDeg = -45.0f;
    CharacterDoFControls resetDoF{};
    resetDoF.enabled = false;
    resetDoF.autoFocusFace = false;
    resetDoF.fStop = 8.0f;
    resetDoF.focusDistanceM = 4.5f;

    float resetFocusM = 4.5f;
    ShotGPUTimings resetTimings{};
    if (!renderConfiguredShot("Preset_ResetCheck", resetCamera, resetDoF, 8u, baseLiftY, resetFocusM, resetTimings)) {
        return 1;
    }
    const ImageParityMetrics resetParity = computeRgba8Parity(refPixels, preview.pixels(), kWidth, kHeight);
    spdlog::info("[M35Showcase] Reset divergence check (Ref vs Reset): MAE={:.2f}/255 PSNR={:.2f} dB maxDiff={}",
        resetParity.mae, resetParity.psnrDb, resetParity.maxDiff);

    // 4. Reload strictly from the saved JSON file and restore EVERY section
    auto loadedPreset = loadCharacterLookDevPresetFile(presetJsonPath, presetError);
    if (!loadedPreset) {
        spdlog::error("[M35Showcase] Failed to reload LookDev preset JSON '{}': {}", presetJsonPath.string(), presetError);
        return 1;
    }
    (void)applyOutfitSlotVisibility(document, loadedPreset->outfitSlotVisibility);
    if (!loadedPreset->groom.scalpHairstyleAssetPath.empty()) {
        const std::filesystem::path restoredHairPath = resolveLookDevPresetAssetPath(loadedPreset->groom.scalpHairstyleAssetPath);
        (void)swapPrimaryScalpHairstyle(document, restoredHairPath, loadedPreset->groom.scalpHairstyleName);
    }
    (void)applyCharacterGroomLayerVisibility(document, loadedPreset->groom);
    groomSub->setHairAppearanceOverride(loadedPreset->groom.hairAppearance);

    applyCharacterRigPresetState(loadedPreset->rig, *rig);
    rig->resetSmpSimulation();
    rig->resetAnimationHistory();

    {
        scene::LightingSettings evalLighting;
        scene::EnvironmentSettings evalEnv;
        evaluateStudioLightingPreset(loadedPreset->lighting, authoredLighting, authoredEnv, baseLiftY, evalLighting, evalEnv);
        preview.setEnvironment(evalEnv);
        preview.setLighting(evalLighting);
    }

    float reloadFocusM = 1.8f;
    ShotGPUTimings reloadTimings{};
    if (!renderConfiguredShot("09_Preset_Reloaded", loadedPreset->camera, loadedPreset->dof, kWarmupFrames, baseLiftY, reloadFocusM, reloadTimings)) {
        return 1;
    }
    const std::vector<uint32_t> reloadedPixels = preview.pixels();
    const auto reloadPpmPath = outDir / "09_Preset_Reloaded.ppm";
    writeRgba8Ppm(reloadPpmPath, reloadedPixels, kWidth, kHeight);

    const ImageParityMetrics roundTripParity = computeRgba8Parity(refPixels, reloadedPixels, kWidth, kHeight);
    const bool roundTripPassed = (resetParity.mae >= 5.0) && (roundTripParity.psnrDb >= 35.0);
    spdlog::info(
        "[M35Showcase] Saved {} | Round-Trip Parity (Ref vs Reloaded): PSNR={:.2f} dB, MAE={:.4f}/255, RMSE={:.4f}/255, maxDiff={} ({})",
        reloadPpmPath.filename().string(),
        roundTripParity.psnrDb,
        roundTripParity.mae,
        roundTripParity.rmse,
        roundTripParity.maxDiff,
        roundTripPassed ? "PASS" : "FAIL");
    spdlog::info(
        "[M35Showcase] GPU DoF Timing Summary (1080p): Bust DoF Off={:.2f} ms | Bust DoF f/1.4={:.2f} ms (DepthOfField pass={:.2f} ms)",
        bustDofOffMs, bustDofF14TotalMs, bustDofF14PassMs);

    shotsReport.push_back({
        {"shot", "08_Preset_Reference"},
        {"dofEnabled", styledDoF.enabled},
        {"fStop", styledDoF.fStop},
        {"focusDistanceM", refFocusM},
        {"focalLengthMm", styledCamera.focalLengthMm},
        {"totalMs", refTimings.totalMs},
        {"dofMs", refTimings.dofMs},
    });
    shotsReport.push_back({
        {"shot", "09_Preset_Reloaded"},
        {"dofEnabled", loadedPreset->dof.enabled},
        {"fStop", loadedPreset->dof.fStop},
        {"focusDistanceM", reloadFocusM},
        {"focalLengthMm", loadedPreset->camera.focalLengthMm},
        {"totalMs", reloadTimings.totalMs},
        {"dofMs", reloadTimings.dofMs},
    });

    nlohmann::json report{
        {"shots", std::move(shotsReport)},
        {"gpuTimingSummary", {
            {"bustDofOffTotalMs", bustDofOffMs},
            {"bustDofF14TotalMs", bustDofF14TotalMs},
            {"bustDofF14PassMs", bustDofF14PassMs},
        }},
        {"presetRoundTrip", {
            {"presetFile", presetJsonPath.string()},
            {"referenceVsResetMae", resetParity.mae},
            {"referenceVsResetPsnrDb", resetParity.psnrDb},
            {"referenceVsReloadedMae", roundTripParity.mae},
            {"referenceVsReloadedRmse", roundTripParity.rmse},
            {"referenceVsReloadedPsnrDb", roundTripParity.psnrDb},
            {"referenceVsReloadedMaxDiff", roundTripParity.maxDiff},
            {"passed", roundTripPassed},
        }},
    };
    std::ofstream(outDir / "M35ShowcaseReport.json") << report.dump(2) << "\n";
    return roundTripPassed ? 0 : 1;
}

int runHkxShowcaseCapture(
    const std::string& sampleId,
    const std::string& scenePath,
    const std::string& hdriOverride,
    const metallic::render::CharacterRigRuntimeControls& baseRigControls,
    const metallic::render::StudioLightingControls& studioLighting,
    const std::filesystem::path& outDir,
    const DLSSSROverrides& dlssOverrides)
{
    using namespace metallic;
    using namespace metallic::render;

    std::string log;
    RenderSampleLoadResult sample;
    if (!loadBuiltInRenderSample(sampleId, sample, log)) {
        spdlog::error("[HkxShowcase] Failed to load sample '{}': {}", sampleId, log);
        return 1;
    }
    if (!scenePath.empty() && !setRenderSampleScenePath(sample, scenePath, log)) {
        spdlog::error("[HkxShowcase] Failed to override scene '{}': {}", scenePath, log);
        return 1;
    }

    const std::filesystem::path resolvedScene = resolveProjectPath(sample.desc.scenePath);
    scene::SceneDocument document;
    if (!document.load(resolvedScene)) {
        spdlog::error("[HkxShowcase] Failed to load scene: {}", resolvedScene.string());
        return 1;
    }
    if (!hdriOverride.empty()) {
        auto env = document.environment();
        env.path = resolveProjectPath(hdriOverride);
        env.enabled = true;
        document.setEnvironment(env);
    }

    const auto taskInit = task::initializeTaskSystem({});
    if (!taskInit) { return 1; }
    struct TaskGuard { ~TaskGuard() { task::shutdownTaskSystem(); } } taskGuard;
    if (!SDL_Init(SDL_INIT_VIDEO)) { return 1; }
    struct SDLGuard { ~SDLGuard() { SDL_Quit(); } } sdlGuard;

    constexpr uint32_t kWidth = 1920u;
    constexpr uint32_t kHeight = 1080u;

    CharacterRigRuntimeControls initRig = baseRigControls;
    initRig.enabled = true;
    initRig.posePreset = CharacterPosePreset::BindAPose;
    initRig.breathingEnabled = false;
    initRig.idleMicroMotionEnabled = false;
    initRig.fixedTimeSeconds = 0.0f;

    RenderGraphPreviewRenderer preview;
    if (!preview.subsystemHost()->configure<EnvironmentLightingSubsystem>(
            {.initialDecodeTimeoutMilliseconds = 15000}, log)) {
        spdlog::error("[HkxShowcase] Configure EnvironmentLightingSubsystem failed: {}", log);
        return 1;
    }
    if (!preview.subsystemHost()->configure<CharacterRigSubsystem>(
            {.initialControls = initRig}, log)) {
        spdlog::error("[HkxShowcase] Configure CharacterRigSubsystem failed: {}", log);
        return 1;
    }
    if (!preview.initialize(false, true, false, false, {}, sample.desc.requiresStreamline)) {
        spdlog::error("[HkxShowcase] Preview init failed: {}", preview.lastLog());
        return 1;
    }
    preview.bindRuntimeScene(&document);
    preview.setEnvironment(document.environment());
    preview.setLighting(document.lighting());

    float liftY = 0.0f;
    if (!document.sources().empty()) {
        const float ty = document.sources().front().mountMatrix.a13;
        if (std::isfinite(ty) && ty > 0.0f && ty <= 0.35f) {
            liftY = ty;
        }
    }

    StudioLightingControls effectiveLight = studioLighting;
    if (effectiveLight.isDefaultUnmodified()) {
        effectiveLight.preset = StudioLightingPreset::DualRimWarmCool;
    }
    {
        scene::LightingSettings evalLighting;
        scene::EnvironmentSettings evalEnv;
        evaluateStudioLightingPreset(effectiveLight, document.lighting(), document.environment(), liftY, evalLighting, evalEnv);
        preview.setLighting(evalLighting);
        preview.setEnvironment(evalEnv);
    }

    struct HkxShot {
        const char* name;
        const char* clipName;
        float clipTimeSec;
        CharacterCameraPreset camPreset;
        float focalMm;
        float orbitAzimuthDeg;
        CharacterFacialExpressionPreset expression;
        bool liveCrossFadeFromPrev;
        uint32_t dynamicStepsBeforeCapture;
    };

    const std::vector<HkxShot> shots = {
        {"01_RaceMenu_APose_Ref",      "RaceMenu_APose",    0.00f, CharacterCameraPreset::FullBodyFront, 50.0f,   0.0f, CharacterFacialExpressionPreset::Neutral,   false,  0u},
        {"02_Goetia_MageIdle_Front",   "Goetia_MageIdle",   2.20f, CharacterCameraPreset::FullBodyFront, 50.0f,   0.0f, CharacterFacialExpressionPreset::SoftSmile, false, 18u},
        {"03_SVFI_BothHandsHip_Front", "SVFI_BothHandsHip", 3.50f, CharacterCameraPreset::FullBodyFront, 50.0f,   0.0f, CharacterFacialExpressionPreset::WarmSmile, false, 18u},
        {"04_SVFI_RightHandHip_3Q",    "SVFI_RightHandHip", 2.00f, CharacterCameraPreset::FullBodyFront, 50.0f,  28.0f, CharacterFacialExpressionPreset::SoftSmile, false, 18u},
        {"05_SpellIdle_Arcane_Bust",   "SpellIdle_Arcane",  4.00f, CharacterCameraPreset::UpperBodyBust, 85.0f,  10.0f, CharacterFacialExpressionPreset::Fierce,    false, 18u},
        {"06_Goetia_Walk_Phase0",      "Goetia_MageWalk",   0.00f, CharacterCameraPreset::FullBodyFront, 50.0f,  34.0f, CharacterFacialExpressionPreset::SoftSmile, false, 18u},
        {"07_Goetia_Walk_Phase25",     "Goetia_MageWalk",   0.28f, CharacterCameraPreset::FullBodyFront, 50.0f,  34.0f, CharacterFacialExpressionPreset::SoftSmile, false, 12u},
        {"08_Goetia_Walk_Phase50",     "Goetia_MageWalk",   0.57f, CharacterCameraPreset::FullBodyFront, 50.0f,  34.0f, CharacterFacialExpressionPreset::SoftSmile, false, 12u},
        {"09_Vanargand_Walk_3Q",       "Vanargand_Walk",    0.45f, CharacterCameraPreset::FullBodyFront, 50.0f, -32.0f, CharacterFacialExpressionPreset::SoftSmile, false, 18u},
        {"10_CrossFade_MidTransition", "SVFI_BothHandsHip", 3.50f, CharacterCameraPreset::UpperBodyBust, 85.0f,  12.0f, CharacterFacialExpressionPreset::WarmSmile, true,  10u},
    };

    std::filesystem::create_directories(outDir);
    nlohmann::json report = nlohmann::json::array();

    // Render 1 bootstrap frame to activate CharacterRigSubsystem & bind skeleton
    {
        CharacterCameraControls camCtrl{};
        camCtrl.activePreset = CharacterCameraPreset::FullBodyFront;
        camCtrl.focalLengthMm = 50.0f;
        const nlohmann::json cam = evaluateCharacterCameraPreset(camCtrl, liftY, /*isMetricFullBody=*/true);
        RenderView view;
        if (!view.setCameraProperties(cam) || !view.setRenderResolution(kWidth, kHeight)) {
            return 1;
        }
        view.setAdaptiveResolution(false);
        preview.bindRenderView(&view);
        RenderGraph g = sample.graph;
        if (auto* vb = g.findNode("VBuffer")) { vb->properties["camera"] = cam; }
        if (auto* st = g.findNode("Strands")) { st->properties["camera"] = cam; }
        if (auto* as = g.findNode("SceneAS")) { as->properties["camera"] = cam; }
        applyDlssSrOverrides(g, dlssOverrides);
        g.markDirty();
        if (!preview.render(g, kWidth, kHeight, "FinalBlit.color", false)) {
            spdlog::error("[HkxShowcase] Bootstrap render failed: {}", preview.lastLog());
            return 1;
        }
    }

    auto* rig = preview.subsystemHost()->get<CharacterRigSubsystem>();
    if (rig == nullptr || !rig->hasActiveRig()) {
        spdlog::error("[HkxShowcase] CharacterRigSubsystem not active for scene '{}'", resolvedScene.string());
        return 1;
    }

    for (size_t idx = 0u; idx < shots.size(); ++idx) {
        const auto& shot = shots[idx];
        const std::filesystem::path clipPath = resolveCharacterAnimationClipPath(
            shot.clipName, rig->animationsSearchDirectory());
        if (clipPath.empty()) {
            spdlog::error("[HkxShowcase] Could not resolve animation clip '{}'", shot.clipName);
            return 1;
        }

        if (shot.liveCrossFadeFromPrev) {
            const auto fromClip = resolveCharacterAnimationClipPath("SpellIdle_Arcane", rig->animationsSearchDirectory());
            if (!fromClip.empty()) {
                std::string clipErr;
                auto r0 = rig->loadAnimationClip(fromClip, true, false, &clipErr);
                if (!r0) {
                    spdlog::error("[HkxShowcase] Cross-fade source clip failed: {}", clipErr.empty() ? errorToString(r0.error()) : clipErr);
                    return 1;
                }
                auto c0 = rig->controls();
                c0.fixedTimeSeconds = 4.0f;
                c0.clipPlaying = false;
                rig->setControls(c0);
                CharacterCameraControls seedCamCtrl{};
                seedCamCtrl.activePreset = shot.camPreset;
                seedCamCtrl.focalLengthMm = shot.focalMm;
                seedCamCtrl.orbitAzimuthOffsetDeg = shot.orbitAzimuthDeg;
                const nlohmann::json seedCam = evaluateCharacterCameraPreset(seedCamCtrl, liftY, true);
                RenderView seedView;
                (void)seedView.setCameraProperties(seedCam);
                (void)seedView.setRenderResolution(kWidth, kHeight);
                seedView.setAdaptiveResolution(false);
                preview.bindRenderView(&seedView);
                RenderGraph seedG = sample.graph;
                if (auto* vb = seedG.findNode("VBuffer")) { vb->properties["camera"] = seedCam; }
                if (auto* st = seedG.findNode("Strands")) { st->properties["camera"] = seedCam; }
                if (auto* as = seedG.findNode("SceneAS")) { as->properties["camera"] = seedCam; }
                seedG.markDirty();
                (void)preview.render(seedG, kWidth, kHeight, "FinalBlit.color", false);
            }
            std::string clipErr;
            auto r1 = rig->loadAnimationClip(clipPath, true, /*crossFade=*/false, &clipErr);
            if (!r1) {
                spdlog::error("[HkxShowcase] Cross-fade target clip failed: {}", clipErr.empty() ? errorToString(r1.error()) : clipErr);
                return 1;
            }
            rig->triggerPoseCrossFade(0.32f);
            auto c1 = rig->controls();
            c1.fixedTimeSeconds = -1.0f;
            c1.clipPlaying = false;
            c1.breathingEnabled = false;
            rig->setControls(c1);
            rig->setClipTimeSeconds(shot.clipTimeSec);
        } else {
            std::string clipErr;
            auto loadRes = rig->loadAnimationClip(clipPath, true, /*crossFade=*/false, &clipErr);
            if (!loadRes) {
                spdlog::error("[HkxShowcase] Failed to load '{}': {}", clipPath.string(), clipErr.empty() ? errorToString(loadRes.error()) : clipErr);
                return 1;
            }
            auto ctrl = rig->controls();
            ctrl.enabled = true;
            ctrl.posePreset = CharacterPosePreset::AnimationClip;
            ctrl.clipFloorContactIk = baseRigControls.clipFloorContactIk;
            ctrl.clipAdditiveBreathing = false;
            ctrl.breathingEnabled = false;
            ctrl.idleMicroMotionEnabled = false;
            ctrl.smpPhysicsEnabled = baseRigControls.smpPhysicsEnabled;
            ctrl.softBodyEnabled = baseRigControls.softBodyEnabled;
            ctrl.smpWindStrength = 0.85f;
            ctrl.smpPrewarmFrames = (shot.dynamicStepsBeforeCapture > 0u) ? 24u : 0u;
            ctrl.eyeGazeMode = CharacterEyeGazeMode::LookAtCamera;
            ctrl.autoBlinkEnabled = false;
            ctrl.eyeMicroSaccadesEnabled = false;
            ctrl.fixedTimeSeconds = shot.clipTimeSec;
            ctrl.clipPlaying = false;
            rig->setControls(ctrl);
            rig->resetSmpSimulation();
        }
        rig->applyFacialExpressionPreset(shot.expression);

        CharacterCameraControls camCtrl{};
        camCtrl.activePreset = shot.camPreset;
        camCtrl.focalLengthMm = shot.focalMm;
        camCtrl.orbitAzimuthOffsetDeg = shot.orbitAzimuthDeg;
        const nlohmann::json cam = evaluateCharacterCameraPreset(camCtrl, liftY, /*isMetricFullBody=*/true);
        RenderView view;
        if (!view.setCameraProperties(cam) || !view.setRenderResolution(kWidth, kHeight)) {
            spdlog::error("[HkxShowcase] Failed to configure RenderView for {}", shot.name);
            return 1;
        }
        view.setAdaptiveResolution(false);
        preview.bindRenderView(&view);

        RenderGraph g = sample.graph;
        if (auto* vb = g.findNode("VBuffer")) {
            vb->properties["camera"] = cam;
            vb->properties["temporalJitter"] = true;
        }
        if (auto* st = g.findNode("Strands")) {
            st->properties["camera"] = cam;
            st->properties["rasterMode"] = "meshShader";
            st->properties["temporalJitter"] = true;
        }
        if (auto* as = g.findNode("SceneAS")) {
            as->properties["camera"] = cam;
        }
        if (auto* sim = g.findNode("SimGuides")) {
            sim->properties["resetSerial"] = int(idx + 1u);
        }
        if (auto* res = g.findNode("Resolve")) {
            res->properties["resetSerial"] = int(idx + 1u);
        }
        if (auto* fc = g.findNode("FringeComposite")) {
            fc->properties["resetSerial"] = int(idx + 1u);
        }
        applyDlssSrOverrides(g, dlssOverrides);
        g.markDirty();

        const uint32_t frames = shot.liveCrossFadeFromPrev
            ? std::max(shot.dynamicStepsBeforeCapture, 8u)
            : std::max(shot.dynamicStepsBeforeCapture, 16u);
        double totalMs = 0.0;
        for (uint32_t f = 0u; f < frames; ++f) {
            const bool readback = (f == frames - 1u);
            if (!preview.render(g, kWidth, kHeight, "FinalBlit.color", readback)) {
                spdlog::error("[HkxShowcase] {} frame {} failed: {}", shot.name, f, preview.lastLog());
                return 1;
            }
            std::vector<RenderGraphExecutionStats> stats;
            if (preview.collectCompletedGpuExecutionStats().transform([&](auto v) { stats = std::move(v); }) && !stats.empty()) {
                totalMs = stats.back().gpuMilliseconds;
            }
        }

        const auto ppmPath = outDir / (std::string(shot.name) + ".ppm");
        writeRgba8Ppm(ppmPath, preview.pixels(), kWidth, kHeight);
        const CharacterRigStatus st = rig->status();
        spdlog::info(
            "[HkxShowcase] Saved {} | clip='{}' t={:.2f}s bound={} crossFade={} | GPU={:.2f} ms",
            ppmPath.filename().string(),
            st.loadedClipLabel,
            shot.clipTimeSec,
            st.loadedClipMatchedTrackCount,
            st.crossFadeActive,
            totalMs);
        report.push_back({
            {"shot", shot.name},
            {"clip", st.loadedClipName},
            {"label", st.loadedClipLabel},
            {"clipTimeSec", shot.clipTimeSec},
            {"boundTracks", st.loadedClipMatchedTrackCount},
            {"crossFadeActive", st.crossFadeActive},
            {"gpuMs", totalMs},
        });
    }

    std::ofstream repOut(outDir / "report.json", std::ios::trunc);
    repOut << report.dump(2) << "\n";
    spdlog::info("[HkxShowcase] Completed {} shots -> {}", shots.size(), outDir.string());
    return 0;
}

int runM42RigLogicShowcaseCapture(
    const std::string& sampleId,
    const std::string& scenePath,
    const std::string& hdriOverride,
    const metallic::render::CharacterRigRuntimeControls& baseRigControls,
    const metallic::render::StudioLightingControls& studioLighting,
    const std::filesystem::path& outDir,
    const DLSSSROverrides& dlssOverrides)
{
    using namespace metallic;
    using namespace metallic::render;

    std::string log;
    RenderSampleLoadResult sample;
    if (!loadBuiltInRenderSample(sampleId, sample, log)) {
        spdlog::error("[M42Showcase] Failed to load sample '{}': {}", sampleId, log);
        return 1;
    }
    if (!scenePath.empty() && !setRenderSampleScenePath(sample, scenePath, log)) {
        spdlog::error("[M42Showcase] Failed to override scene '{}': {}", scenePath, log);
        return 1;
    }

    const std::filesystem::path resolvedScene = resolveProjectPath(sample.desc.scenePath);
    scene::SceneDocument document;
    if (!document.load(resolvedScene)) {
        spdlog::error("[M42Showcase] Failed to load scene: {}", resolvedScene.string());
        return 1;
    }
    // Keep face, eyes, lashes, eyelids, and brows 100% unobstructed for A/B facial close-ups
    for (const auto& src : document.sources()) {
        const std::string lowId = toLowerAscii(src.id);
        if (lowId.find("blindfold") != std::string::npos ||
            lowId.find("mask") != std::string::npos ||
            lowId.find("hat") != std::string::npos) {
            (void)document.Scene::setSourceEnabled(src.id, false);
        }
    }
    if (!hdriOverride.empty()) {
        auto env = document.environment();
        env.path = resolveProjectPath(hdriOverride);
        env.enabled = true;
        document.setEnvironment(env);
    }

    const auto taskInit = task::initializeTaskSystem({});
    if (!taskInit) { return 1; }
    struct TaskGuard { ~TaskGuard() { task::shutdownTaskSystem(); } } taskGuard;
    if (!SDL_Init(SDL_INIT_VIDEO)) { return 1; }
    struct SDLGuard { ~SDLGuard() { SDL_Quit(); } } sdlGuard;

    constexpr uint32_t kWidth = 1920u;
    constexpr uint32_t kHeight = 1080u;

    CharacterRigRuntimeControls initRig = baseRigControls;
    initRig.enabled = true;
    initRig.posePreset = CharacterPosePreset::RelaxedStudio;
    initRig.breathingEnabled = false;
    initRig.idleMicroMotionEnabled = false;
    initRig.facialAnimationEnabled = true;
    initRig.autoBlinkEnabled = false;
    initRig.eyeMicroSaccadesEnabled = false;
    initRig.fixedTimeSeconds = 0.0f;

    RenderGraphPreviewRenderer preview;
    if (!preview.subsystemHost()->configure<EnvironmentLightingSubsystem>(
            {.initialDecodeTimeoutMilliseconds = 15000}, log)) {
        spdlog::error("[M42Showcase] Configure EnvironmentLightingSubsystem failed: {}", log);
        return 1;
    }
    if (!preview.subsystemHost()->configure<CharacterRigSubsystem>(
            {.initialControls = initRig}, log)) {
        spdlog::error("[M42Showcase] Configure CharacterRigSubsystem failed: {}", log);
        return 1;
    }
    if (!preview.initialize(false, true, false, false, {}, sample.desc.requiresStreamline)) {
        spdlog::error("[M42Showcase] Preview init failed: {}", preview.lastLog());
        return 1;
    }
    preview.bindRuntimeScene(&document);
    preview.setEnvironment(document.environment());
    preview.setLighting(document.lighting());

    float liftY = 0.0f;
    if (!document.sources().empty()) {
        const float ty = document.sources().front().mountMatrix.a13;
        if (std::isfinite(ty) && ty > 0.0f && ty <= 0.35f) {
            liftY = ty;
        }
    }

    StudioLightingControls effectiveLight = studioLighting;
    if (effectiveLight.isDefaultUnmodified()) {
        effectiveLight.preset = StudioLightingPreset::SoftboxBeauty;
    }
    {
        scene::LightingSettings evalLighting;
        scene::EnvironmentSettings evalEnv;
        evaluateStudioLightingPreset(effectiveLight, document.lighting(), document.environment(), liftY, evalLighting, evalEnv);
        preview.setLighting(evalLighting);
        preview.setEnvironment(evalEnv);
    }

    // Bootstrap 1 frame so CharacterRigSubsystem initializes & auto-loads AnnieFullBody.dna
    {
        CharacterCameraControls bootCamCtrl{};
        bootCamCtrl.activePreset = CharacterCameraPreset::FaceCloseup;
        bootCamCtrl.focalLengthMm = 105.0f;
        const nlohmann::json bootCam = evaluateCharacterCameraPreset(bootCamCtrl, liftY, true);
        RenderView bootView;
        (void)bootView.setCameraProperties(bootCam);
        (void)bootView.setRenderResolution(kWidth, kHeight);
        bootView.setAdaptiveResolution(false);
        preview.bindRenderView(&bootView);
        RenderGraph bootG = sample.graph;
        if (auto* vb = bootG.findNode("VBuffer")) { vb->properties["camera"] = bootCam; }
        if (auto* st = bootG.findNode("Strands")) { st->properties["camera"] = bootCam; }
        if (auto* as = bootG.findNode("SceneAS")) { as->properties["camera"] = bootCam; }
        bootG.markDirty();
        if (!preview.render(bootG, kWidth, kHeight, "FinalBlit.color", false)) {
            spdlog::error("[M42Showcase] Bootstrap frame failed: {}", preview.lastLog());
            return 1;
        }
    }

    auto* rig = preview.subsystemHost()->get<CharacterRigSubsystem>();
    if (!rig || !rig->hasActiveRig()) {
        spdlog::error("[M42Showcase] Active CharacterRigSubsystem unavailable.");
        return 1;
    }
    if (!rig->hasRigLogicDna()) {
        spdlog::error("[M42Showcase] OpenRigLogic .dna asset was not loaded (expected AnnieFullBody.dna beside mcchar.json).");
        return 1;
    }

    struct M42Shot {
        const char* name;
        bool useRigLogic;
        CharacterPosePreset pose;
        const char* clipName; // nullptr if not AnimationClip
        float clipTimeSec;
        CharacterFacialExpressionPreset exprPreset;
        float manualBlink;
        CharacterEyeGazeMode gazeMode;
        float eyeYawDeg;
        float eyePitchDeg;
        std::vector<std::pair<std::string, float>> morphOverrides;
        std::vector<std::pair<std::string, float>> guiOverrides;
        CharacterCameraPreset camPreset;
        float focalMm;
        float distanceScale;
        float orbitAzimuthDeg;
    };

    const std::vector<M42Shot> shots = {
        {
            "01_WarmSmile_Blink_LinearRaw",
            false, CharacterPosePreset::RelaxedStudio, nullptr, 0.0f,
            CharacterFacialExpressionPreset::WarmSmile, 1.0f,
            CharacterEyeGazeMode::Forward, 0.0f, 0.0f,
            {}, {},
            CharacterCameraPreset::FaceCloseup, 105.0f, 0.88f, 8.0f,
        },
        {
            "02_WarmSmile_Blink_RigLogicPSD",
            true, CharacterPosePreset::RelaxedStudio, nullptr, 0.0f,
            CharacterFacialExpressionPreset::WarmSmile, 1.0f,
            CharacterEyeGazeMode::Forward, 0.0f, 0.0f,
            {}, {},
            CharacterCameraPreset::FaceCloseup, 105.0f, 0.88f, 8.0f,
        },
        {
            "03_LookDown_Blink_LinearRaw",
            false, CharacterPosePreset::RelaxedStudio, nullptr, 0.0f,
            CharacterFacialExpressionPreset::Neutral, 1.0f,
            CharacterEyeGazeMode::Manual, 0.0f, -10.0f,
            {{"LookDown", 0.85f}}, {},
            CharacterCameraPreset::FaceCloseup, 105.0f, 0.88f, -8.0f,
        },
        {
            "04_LookDown_Blink_RigLogicPSD",
            true, CharacterPosePreset::RelaxedStudio, nullptr, 0.0f,
            CharacterFacialExpressionPreset::Neutral, 1.0f,
            CharacterEyeGazeMode::Manual, 0.0f, -10.0f,
            {{"LookDown", 0.85f}}, {},
            CharacterCameraPreset::FaceCloseup, 105.0f, 0.88f, -8.0f,
        },
        {
            "05_Happy_JawOpen_LinearRaw",
            false, CharacterPosePreset::RelaxedStudio, nullptr, 0.0f,
            CharacterFacialExpressionPreset::Neutral, 0.0f,
            CharacterEyeGazeMode::LookAtCamera, 0.0f, 0.0f,
            {{"MoodHappy", 0.85f}, {"BigAah", 0.90f}}, {},
            CharacterCameraPreset::FaceCloseup, 105.0f, 0.92f, 0.0f,
        },
        {
            "06_Happy_JawOpen_RigLogicPSD",
            true, CharacterPosePreset::RelaxedStudio, nullptr, 0.0f,
            CharacterFacialExpressionPreset::Neutral, 0.0f,
            CharacterEyeGazeMode::LookAtCamera, 0.0f, 0.0f,
            {{"MoodHappy", 0.85f}, {"BigAah", 0.90f}}, {},
            CharacterCameraPreset::FaceCloseup, 105.0f, 0.92f, 0.0f,
        },
        {
            "07_RigLogic_GazeSurprised_JointBS",
            true, CharacterPosePreset::RelaxedStudio, nullptr, 0.0f,
            CharacterFacialExpressionPreset::Neutral, 0.0f,
            CharacterEyeGazeMode::Forward, 0.0f, 0.0f,
            {},
            {{"CTRL_surprised", 0.85f}, {"CTRL_eyeGazeYaw", 0.85f}, {"CTRL_eyeGazePitch", 0.65f}},
            CharacterCameraPreset::FaceCloseup, 105.0f, 0.92f, -10.0f,
        },
        {
            "08_RigLogic_HKX_GoetiaIdle_Bust",
            true, CharacterPosePreset::AnimationClip, "Goetia_MageIdle", 1.80f,
            CharacterFacialExpressionPreset::Neutral, 0.0f,
            CharacterEyeGazeMode::LookAtCamera, 0.0f, 0.0f,
            {},
            {{"CTRL_warmSmile", 0.90f}},
            CharacterCameraPreset::UpperBodyBust, 85.0f, 1.0f, 12.0f,
        },
    };

    std::error_code mkEc;
    std::filesystem::create_directories(outDir, mkEc);
    nlohmann::json report = nlohmann::json::array();

    auto sliderValByName = [&](std::string_view name) -> float {
        const auto& sliders = rig->morphSliders();
        const auto eff = rig->effectiveMorphWeights();
        for (const auto& s : sliders) {
            if (s.name == name && s.index < eff.size()) {
                return eff[s.index];
            }
        }
        return 0.0f;
    };

    for (size_t idx = 0u; idx < shots.size(); ++idx) {
        const auto& shot = shots[idx];

        if (shot.clipName != nullptr) {
            const auto clipPath = resolveCharacterAnimationClipPath(shot.clipName, rig->animationsSearchDirectory());
            if (!clipPath.empty()) {
                std::string clipErr;
                auto clipRes = rig->loadAnimationClip(clipPath, true, /*crossFade=*/false, &clipErr);
                if (!clipRes) {
                    spdlog::warn("[M42Showcase] Clip '{}' load skipped: {}", shot.clipName, clipErr);
                }
            }
        }

        CharacterRigRuntimeControls rc = rig->controls();
        rc.enabled = true;
        rc.rigLogicEnabled = shot.useRigLogic;
        rc.posePreset = shot.pose;
        rc.breathingEnabled = false;
        rc.idleMicroMotionEnabled = false;
        rc.facialAnimationEnabled = true;
        rc.autoBlinkEnabled = false;
        rc.eyeMicroSaccadesEnabled = false;
        rc.manualBlinkOverride = shot.manualBlink;
        rc.eyeGazeMode = shot.gazeMode;
        rc.eyeManualYawDeg = shot.eyeYawDeg;
        rc.eyeManualPitchDeg = shot.eyePitchDeg;
        rc.clipPlaying = false;
        rc.fixedTimeSeconds = (shot.clipName != nullptr) ? shot.clipTimeSec : 0.0f;
        rc.smpPhysicsEnabled = baseRigControls.smpPhysicsEnabled;
        rc.softBodyEnabled = baseRigControls.softBodyEnabled;
        rc.smpWindStrength = (shot.clipName != nullptr) ? 0.65f : 0.15f;
        rc.smpPrewarmFrames = (shot.clipName != nullptr) ? 20u : 8u;
        rig->setControls(rc);

        rig->resetFacialMorphWeights();
        rig->resetRigLogicGuiControls();
        if (shot.exprPreset != CharacterFacialExpressionPreset::Neutral) {
            rig->applyFacialExpressionPreset(shot.exprPreset);
        }
        for (const auto& [mName, mVal] : shot.morphOverrides) {
            (void)rig->setMorphWeightByName(mName, mVal);
        }
        for (const auto& [gName, gVal] : shot.guiOverrides) {
            (void)rig->setRigLogicGuiControlByName(gName, gVal);
        }
        rig->resetSmpSimulation();

        CharacterCameraControls camCtrl{};
        camCtrl.activePreset = shot.camPreset;
        camCtrl.focalLengthMm = shot.focalMm;
        camCtrl.distanceScale = shot.distanceScale;
        camCtrl.orbitAzimuthOffsetDeg = shot.orbitAzimuthDeg;
        const nlohmann::json cam = evaluateCharacterCameraPreset(camCtrl, liftY, true);
        if (cam.contains("eye") && cam["eye"].is_array() && cam["eye"].size() == 3u) {
            rig->setGazeCameraWorldPos(float3(
                cam["eye"][0].get<float>(),
                cam["eye"][1].get<float>(),
                cam["eye"][2].get<float>()));
        }

        RenderView view;
        if (!view.setCameraProperties(cam) || !view.setRenderResolution(kWidth, kHeight)) {
            spdlog::error("[M42Showcase] Failed to configure RenderView for {}", shot.name);
            return 1;
        }
        view.setAdaptiveResolution(false);
        preview.bindRenderView(&view);

        RenderGraph g = sample.graph;
        if (auto* vb = g.findNode("VBuffer")) {
            vb->properties["camera"] = cam;
            vb->properties["temporalJitter"] = true;
        }
        if (auto* st = g.findNode("Strands")) {
            st->properties["camera"] = cam;
            st->properties["rasterMode"] = "meshShader";
            st->properties["temporalJitter"] = true;
        }
        if (auto* as = g.findNode("SceneAS")) {
            as->properties["camera"] = cam;
        }
        if (auto* sim = g.findNode("SimGuides")) { sim->properties["resetSerial"] = int(idx + 1u); }
        if (auto* res = g.findNode("Resolve")) { res->properties["resetSerial"] = int(idx + 1u); }
        if (auto* fc = g.findNode("FringeComposite")) { fc->properties["resetSerial"] = int(idx + 1u); }
        applyDlssSrOverrides(g, dlssOverrides);
        g.markDirty();

        constexpr uint32_t kFrames = 16u;
        double totalMs = 0.0;
        for (uint32_t f = 0u; f < kFrames; ++f) {
            const bool readback = (f == kFrames - 1u);
            if (!preview.render(g, kWidth, kHeight, "FinalBlit.color", readback)) {
                spdlog::error("[M42Showcase] {} frame {} failed: {}", shot.name, f, preview.lastLog());
                return 1;
            }
            std::vector<RenderGraphExecutionStats> stats;
            if (preview.collectCompletedGpuExecutionStats().transform([&](auto v) { stats = std::move(v); }) && !stats.empty()) {
                totalMs = stats.back().gpuMilliseconds;
            }
        }

        const auto ppmPath = outDir / (std::string(shot.name) + ".ppm");
        writeRgba8Ppm(ppmPath, preview.pixels(), kWidth, kHeight);
        const CharacterRigStatus st = rig->status();

        nlohmann::json animMapsJson = nlohmann::json::object();
        for (const auto& am : rig->rigLogicEvaluator().animatedMaps()) {
            animMapsJson[am.name] = am.value;
        }
        nlohmann::json entry = {
            {"shot", shot.name},
            {"rigLogicEnabled", shot.useRigLogic},
            {"rigLogicEvalUs", st.rigLogicEvalMicroseconds},
            {"gpuMs", totalMs},
            {"effectiveMorphs", {
                {"BlinkLeft", sliderValByName("BlinkLeft")},
                {"BlinkRight", sliderValByName("BlinkRight")},
                {"SquintLeft", sliderValByName("SquintLeft")},
                {"SquintRight", sliderValByName("SquintRight")},
                {"LookUp", sliderValByName("LookUp")},
                {"LookDown", sliderValByName("LookDown")},
                {"MoodHappy", sliderValByName("MoodHappy")},
                {"BigAah", sliderValByName("BigAah")},
                {"MoodSurprise", sliderValByName("MoodSurprise")},
            }},
            {"animatedMaps", animMapsJson},
        };
        report.push_back(entry);
        spdlog::info(
            "[M42Showcase] Saved {} | RL={} ({:.2f}us) | BlinkL={:.3f} SquintL={:.3f} LookDown={:.3f} Happy={:.3f} BigAah={:.3f} | GPU={:.2f}ms",
            ppmPath.filename().string(),
            shot.useRigLogic ? "ON" : "OFF",
            st.rigLogicEvalMicroseconds,
            sliderValByName("BlinkLeft"),
            sliderValByName("SquintLeft"),
            sliderValByName("LookDown"),
            sliderValByName("MoodHappy"),
            sliderValByName("BigAah"),
            totalMs);
    }

    std::ofstream repOut(outDir / "report.json", std::ios::trunc);
    repOut << report.dump(2) << "\n";
    spdlog::info("[M42Showcase] Completed {} shots -> {}", shots.size(), outDir.string());
    return 0;
}

int runM43WrinkleShowcaseCapture(
    const std::string& sampleId,
    const std::string& scenePath,
    const std::string& hdriOverride,
    const metallic::render::CharacterRigRuntimeControls& baseRigControls,
    const metallic::render::StudioLightingControls& studioLighting,
    const std::filesystem::path& outDir,
    const DLSSSROverrides& dlssOverrides)
{
    using namespace metallic;
    using namespace metallic::render;

    std::string log;
    RenderSampleLoadResult sample;
    if (!loadBuiltInRenderSample(sampleId, sample, log)) {
        spdlog::error("[M43Showcase] Failed to load sample '{}': {}", sampleId, log);
        return 1;
    }
    if (!scenePath.empty() && !setRenderSampleScenePath(sample, scenePath, log)) {
        spdlog::error("[M43Showcase] Failed to override scene '{}': {}", scenePath, log);
        return 1;
    }

    const std::filesystem::path resolvedScene = resolveProjectPath(sample.desc.scenePath);
    scene::SceneDocument document;
    if (!document.load(resolvedScene)) {
        spdlog::error("[M43Showcase] Failed to load scene: {}", resolvedScene.string());
        return 1;
    }
    for (const auto& src : document.sources()) {
        const std::string lowId = toLowerAscii(src.id);
        if (lowId.find("blindfold") != std::string::npos ||
            lowId.find("mask") != std::string::npos ||
            lowId.find("hat") != std::string::npos) {
            (void)document.Scene::setSourceEnabled(src.id, false);
        }
    }
    if (!hdriOverride.empty()) {
        auto env = document.environment();
        env.path = resolveProjectPath(hdriOverride);
        env.enabled = true;
        document.setEnvironment(env);
    }

    const auto taskInit = task::initializeTaskSystem({});
    if (!taskInit) { return 1; }
    struct TaskGuard { ~TaskGuard() { task::shutdownTaskSystem(); } } taskGuard;
    if (!SDL_Init(SDL_INIT_VIDEO)) { return 1; }
    struct SDLGuard { ~SDLGuard() { SDL_Quit(); } } sdlGuard;

    constexpr uint32_t kWidth = 1920u;
    constexpr uint32_t kHeight = 1080u;

    CharacterRigRuntimeControls initRig = baseRigControls;
    initRig.enabled = true;
    initRig.posePreset = CharacterPosePreset::RelaxedStudio;
    initRig.breathingEnabled = false;
    initRig.idleMicroMotionEnabled = false;
    initRig.facialAnimationEnabled = true;
    initRig.rigLogicEnabled = true;
    initRig.autoBlinkEnabled = false;
    initRig.eyeMicroSaccadesEnabled = false;
    initRig.fixedTimeSeconds = 0.0f;

    RenderGraphPreviewRenderer preview;
    if (!preview.subsystemHost()->configure<EnvironmentLightingSubsystem>(
            {.initialDecodeTimeoutMilliseconds = 15000}, log)) {
        spdlog::error("[M43Showcase] Configure EnvironmentLightingSubsystem failed: {}", log);
        return 1;
    }
    if (!preview.subsystemHost()->configure<CharacterRigSubsystem>(
            {.initialControls = initRig}, log)) {
        spdlog::error("[M43Showcase] Configure CharacterRigSubsystem failed: {}", log);
        return 1;
    }
    if (!preview.initialize(false, true, false, false, {}, sample.desc.requiresStreamline)) {
        spdlog::error("[M43Showcase] Preview init failed: {}", preview.lastLog());
        return 1;
    }
    preview.bindRuntimeScene(&document);
    preview.setEnvironment(document.environment());
    preview.setLighting(document.lighting());

    float liftY = 0.0f;
    if (!document.sources().empty()) {
        const float ty = document.sources().front().mountMatrix.a13;
        if (std::isfinite(ty) && ty > 0.0f && ty <= 0.35f) {
            liftY = ty;
        }
    }

    // Use clean portrait raking studio lighting (DualRimWarmCool offset +28 deg) so skin tones stay
    // natural while wrinkle micro-normals, Cavity AO, and specular crease ridges read clearly.
    StudioLightingControls effectiveLight = studioLighting;
    if (effectiveLight.isDefaultUnmodified()) {
        effectiveLight.preset = StudioLightingPreset::DualRimWarmCool;
        effectiveLight.rigAzimuthOffsetDeg = 28.0f;
    }
    {
        scene::LightingSettings evalLighting;
        scene::EnvironmentSettings evalEnv;
        evaluateStudioLightingPreset(effectiveLight, document.lighting(), document.environment(), liftY, evalLighting, evalEnv);
        preview.setLighting(evalLighting);
        preview.setEnvironment(evalEnv);
    }

    // Keep default KoralinaWolfCut hairstyle; for unobstructed forehead/glabella/debug A/B inspection
    // hide scalp hair while keeping 3D eyebrows & eyelashes 100% scalp-deformed on Annie's rigged face.
    auto setScalpHairVisible = [&](bool visible) {
        for (const auto& inst : document.groomInstances()) {
            if (classifyCharacterGroomLayer(inst) == CharacterGroomLayerRole::Scalp) {
                (void)document.Scene::setGroomInstanceVisible(inst.id, visible);
            }
        }
    };

    // Bootstrap 1 frame so CharacterRigSubsystem initializes & auto-loads AnnieFullBody.dna
    {
        CharacterCameraControls bootCamCtrl{};
        bootCamCtrl.activePreset = CharacterCameraPreset::FaceCloseup;
        bootCamCtrl.focalLengthMm = 105.0f;
        const nlohmann::json bootCam = evaluateCharacterCameraPreset(bootCamCtrl, liftY, true);
        RenderView bootView;
        (void)bootView.setCameraProperties(bootCam);
        (void)bootView.setRenderResolution(kWidth, kHeight);
        bootView.setAdaptiveResolution(false);
        preview.bindRenderView(&bootView);
        RenderGraph bootG = sample.graph;
        if (auto* vb = bootG.findNode("VBuffer")) { vb->properties["camera"] = bootCam; }
        if (auto* st = bootG.findNode("Strands")) { st->properties["camera"] = bootCam; }
        if (auto* as = bootG.findNode("SceneAS")) { as->properties["camera"] = bootCam; }
        bootG.markDirty();
        if (!preview.render(bootG, kWidth, kHeight, "FinalBlit.color", false)) {
            spdlog::error("[M43Showcase] Bootstrap frame failed: {}", preview.lastLog());
            return 1;
        }
    }

    auto* rig = preview.subsystemHost()->get<CharacterRigSubsystem>();
    if (!rig || !rig->hasActiveRig() || !rig->hasRigLogicDna()) {
        spdlog::error("[M43Showcase] CharacterRigSubsystem or OpenRigLogic DNA unavailable.");
        return 1;
    }

    struct M43Shot {
        const char* name;
        bool wrinklesEnabled;
        bool debugMask;
        bool showScalpHair;
        float strength;
        std::vector<std::pair<std::string, float>> guiOverrides;
        std::vector<std::pair<std::string, float>> morphOverrides;
        float orbitAzimuthDeg;
        float distanceScale;
        float targetHeightOffsetM;
    };

    const std::vector<M43Shot> shots = {
        {
            "01_Fierce_Wrinkles_OFF",
            false, false, false, 1.0f,
            {{"CTRL_fierce", 1.0f}}, {},
            8.0f, 0.85f, 0.015f,
        },
        {
            "02_Fierce_Wrinkles_ON",
            true, false, false, 1.0f,
            {{"CTRL_fierce", 1.0f}}, {},
            8.0f, 0.85f, 0.015f,
        },
        {
            "03_WarmSmile_Wrinkles_OFF",
            false, false, true, 1.0f,
            {{"CTRL_warmSmile", 1.0f}}, {},
            14.0f, 0.86f, -0.005f,
        },
        {
            "04_WarmSmile_Wrinkles_ON",
            true, false, true, 1.0f,
            {{"CTRL_warmSmile", 1.0f}}, {},
            14.0f, 0.86f, -0.005f,
        },
        {
            "05_Surprised_Wrinkles_OFF",
            false, false, false, 1.0f,
            {{"CTRL_surprised", 1.0f}}, {},
            -10.0f, 0.88f, 0.020f,
        },
        {
            "06_Surprised_Wrinkles_ON",
            true, false, false, 1.0f,
            {{"CTRL_surprised", 1.0f}}, {},
            -10.0f, 0.88f, 0.020f,
        },
        {
            "07_PlayfulWink_Asym_Wrinkles_ON",
            true, false, true, 1.0f,
            {{"CTRL_playfulWink", 1.0f}}, {{"SquintRight", 0.72f}},
            -14.0f, 0.88f, 0.0f,
        },
        {
            "08_AllZones_DebugMask",
            true, true, false, 1.0f,
            {{"CTRL_surprised", 0.85f}, {"CTRL_fierce", 0.85f}, {"CTRL_warmSmile", 0.90f}}, {},
            0.0f, 0.92f, 0.010f,
        },
        {
            "09_Fierce_Beauty_WithHair_3Quarter",
            true, false, true, 1.0f,
            {{"CTRL_fierce", 0.95f}}, {},
            -20.0f, 0.96f, 0.005f,
        },
    };

    std::error_code mkEc;
    std::filesystem::create_directories(outDir, mkEc);
    nlohmann::json report = nlohmann::json::array();

    for (size_t idx = 0u; idx < shots.size(); ++idx) {
        const auto& shot = shots[idx];
        setScalpHairVisible(shot.showScalpHair);

        CharacterRigRuntimeControls rc = rig->controls();
        rc.enabled = true;
        rc.rigLogicEnabled = true;
        rc.posePreset = CharacterPosePreset::RelaxedStudio;
        rc.breathingEnabled = false;
        rc.idleMicroMotionEnabled = false;
        rc.facialAnimationEnabled = true;
        rc.autoBlinkEnabled = false;
        rc.eyeMicroSaccadesEnabled = false;
        rc.manualBlinkOverride = 0.0f;
        rc.eyeGazeMode = CharacterEyeGazeMode::LookAtCamera;
        rc.dynamicWrinklesEnabled = shot.wrinklesEnabled;
        rc.dynamicWrinkleNormalStrength = shot.strength;
        rc.dynamicWrinkleCavityStrength = shot.strength;
        rc.dynamicWrinkleRoughnessStrength = shot.strength;
        rc.dynamicWrinkleDebugMask = shot.debugMask;
        rc.fixedTimeSeconds = 0.0f;
        rc.smpWindStrength = 0.15f;
        rc.smpPrewarmFrames = 6u;
        rig->setControls(rc);

        rig->resetFacialMorphWeights();
        rig->resetRigLogicGuiControls();
        for (const auto& [gName, gVal] : shot.guiOverrides) {
            (void)rig->setRigLogicGuiControlByName(gName, gVal);
        }
        for (const auto& [mName, mVal] : shot.morphOverrides) {
            (void)rig->setMorphWeightByName(mName, mVal);
        }

        CharacterCameraControls camCtrl{};
        camCtrl.activePreset = CharacterCameraPreset::FaceCloseup;
        camCtrl.focalLengthMm = 105.0f;
        camCtrl.distanceScale = shot.distanceScale;
        camCtrl.orbitAzimuthOffsetDeg = shot.orbitAzimuthDeg;
        camCtrl.targetHeightOffsetM = shot.targetHeightOffsetM;
        const nlohmann::json cam = evaluateCharacterCameraPreset(camCtrl, liftY, true);
        if (cam.contains("eye") && cam["eye"].is_array() && cam["eye"].size() == 3u) {
            rig->setGazeCameraWorldPos(float3(
                cam["eye"][0].get<float>(),
                cam["eye"][1].get<float>(),
                cam["eye"][2].get<float>()));
        }

        RenderView view;
        if (!view.setCameraProperties(cam) || !view.setRenderResolution(kWidth, kHeight)) {
            spdlog::error("[M43Showcase] Failed to configure RenderView for {}", shot.name);
            return 1;
        }
        view.setAdaptiveResolution(false);
        preview.bindRenderView(&view);

        RenderGraph g = sample.graph;
        if (auto* vb = g.findNode("VBuffer")) {
            vb->properties["camera"] = cam;
            vb->properties["temporalJitter"] = true;
        }
        if (auto* st = g.findNode("Strands")) {
            st->properties["camera"] = cam;
            st->properties["rasterMode"] = "meshShader";
            st->properties["temporalJitter"] = true;
        }
        if (auto* as = g.findNode("SceneAS")) {
            as->properties["camera"] = cam;
        }
        if (auto* sim = g.findNode("SimGuides")) { sim->properties["resetSerial"] = int(idx + 1u); }
        if (auto* res = g.findNode("Resolve")) { res->properties["resetSerial"] = int(idx + 1u); }
        if (auto* fc = g.findNode("FringeComposite")) { fc->properties["resetSerial"] = int(idx + 1u); }
        applyDlssSrOverrides(g, dlssOverrides);
        g.markDirty();

        constexpr uint32_t kFrames = 16u;
        double totalMs = 0.0;
        for (uint32_t f = 0u; f < kFrames; ++f) {
            const bool readback = (f == kFrames - 1u);
            if (!preview.render(g, kWidth, kHeight, "FinalBlit.color", readback)) {
                spdlog::error("[M43Showcase] {} frame {} failed: {}", shot.name, f, preview.lastLog());
                return 1;
            }
            std::vector<RenderGraphExecutionStats> stats;
            if (preview.collectCompletedGpuExecutionStats().transform([&](auto v) { stats = std::move(v); }) && !stats.empty()) {
                totalMs = stats.back().gpuMilliseconds;
            }
        }

        const auto ppmPath = outDir / (std::string(shot.name) + ".ppm");
        writeRgba8Ppm(ppmPath, preview.pixels(), kWidth, kHeight);
        const CharacterDynamicWrinkleParams wp = rig->currentDynamicWrinkleParams();
        report.push_back({
            {"shot", shot.name},
            {"wrinklesEnabled", shot.wrinklesEnabled},
            {"gpuActive", wp.enabled != 0u},
            {"headMaterialIndex", wp.targetMaterialIndex},
            {"uvCenterU", wp.params2[1]},
            {"forehead", wp.weights0[0]},
            {"glabella", wp.weights0[1]},
            {"crowsfeetL", wp.weights0[2]},
            {"crowsfeetR", wp.weights0[3]},
            {"nasolabialL", wp.weights1[0]},
            {"nasolabialR", wp.weights1[1]},
            {"gpuMs", totalMs},
        });
        spdlog::info(
            "[M43Showcase] Saved {} | W={} (mat={} uC={:.4f}) | fh={:.2f} gl={:.2f} cfL={:.2f} cfR={:.2f} nlL={:.2f} nlR={:.2f} | GPU={:.2f}ms",
            ppmPath.filename().string(),
            wp.enabled ? "ON" : "OFF",
            wp.targetMaterialIndex,
            wp.params2[1],
            wp.weights0[0], wp.weights0[1],
            wp.weights0[2], wp.weights0[3],
            wp.weights1[0], wp.weights1[1],
            totalMs);
    }

    std::ofstream repOut(outDir / "report.json", std::ios::trunc);
    repOut << report.dump(2) << "\n";
    spdlog::info("[M43Showcase] Completed {} shots -> {}", shots.size(), outDir.string());
    return 0;
}

int runM44PhysioShowcaseCapture(
    const std::string& sampleId,
    const std::string& scenePath,
    const std::string& hdriOverride,
    const metallic::render::CharacterRigRuntimeControls& baseRigControls,
    const metallic::render::StudioLightingControls& studioLighting,
    const std::filesystem::path& outDir,
    const DLSSSROverrides& dlssOverrides)
{
    using namespace metallic;
    using namespace metallic::render;

    std::string log;
    RenderSampleLoadResult sample;
    if (!loadBuiltInRenderSample(sampleId, sample, log)) {
        spdlog::error("[M44Showcase] Failed to load sample '{}': {}", sampleId, log);
        return 1;
    }
    if (!scenePath.empty() && !setRenderSampleScenePath(sample, scenePath, log)) {
        spdlog::error("[M44Showcase] Failed to override scene '{}': {}", scenePath, log);
        return 1;
    }

    const std::filesystem::path resolvedScene = resolveProjectPath(sample.desc.scenePath);
    scene::SceneDocument document;
    if (!document.load(resolvedScene)) {
        spdlog::error("[M44Showcase] Failed to load scene: {}", resolvedScene.string());
        return 1;
    }
    for (const auto& src : document.sources()) {
        const std::string lowId = toLowerAscii(src.id);
        if (lowId.find("blindfold") != std::string::npos ||
            lowId.find("mask") != std::string::npos ||
            lowId.find("hat") != std::string::npos) {
            (void)document.Scene::setSourceEnabled(src.id, false);
        }
    }
    if (!hdriOverride.empty()) {
        auto env = document.environment();
        env.path = resolveProjectPath(hdriOverride);
        env.enabled = true;
        document.setEnvironment(env);
    }

    const auto taskInit = task::initializeTaskSystem({});
    if (!taskInit) { return 1; }
    struct TaskGuard { ~TaskGuard() { task::shutdownTaskSystem(); } } taskGuard;
    if (!SDL_Init(SDL_INIT_VIDEO)) { return 1; }
    struct SDLGuard { ~SDLGuard() { SDL_Quit(); } } sdlGuard;

    constexpr uint32_t kWidth = 1920u;
    constexpr uint32_t kHeight = 1080u;

    CharacterRigRuntimeControls initRig = baseRigControls;
    initRig.enabled = true;
    initRig.posePreset = CharacterPosePreset::RelaxedStudio;
    initRig.breathingEnabled = false;
    initRig.idleMicroMotionEnabled = false;
    initRig.facialAnimationEnabled = true;
    initRig.rigLogicEnabled = true;
    initRig.dynamicWrinklesEnabled = true;
    initRig.autoBlinkEnabled = false;
    initRig.eyeMicroSaccadesEnabled = false;
    initRig.fixedTimeSeconds = 0.0f;

    RenderGraphPreviewRenderer preview;
    if (!preview.subsystemHost()->configure<EnvironmentLightingSubsystem>(
            {.initialDecodeTimeoutMilliseconds = 15000}, log)) {
        spdlog::error("[M44Showcase] Configure EnvironmentLightingSubsystem failed: {}", log);
        return 1;
    }
    if (!preview.subsystemHost()->configure<CharacterRigSubsystem>(
            {.initialControls = initRig}, log)) {
        spdlog::error("[M44Showcase] Configure CharacterRigSubsystem failed: {}", log);
        return 1;
    }
    if (!preview.initialize(false, true, false, false, {}, sample.desc.requiresStreamline)) {
        spdlog::error("[M44Showcase] Preview init failed: {}", preview.lastLog());
        return 1;
    }
    preview.bindRuntimeScene(&document);
    preview.setEnvironment(document.environment());
    preview.setLighting(document.lighting());

    float liftY = 0.0f;
    if (!document.sources().empty()) {
        const float ty = document.sources().front().mountMatrix.a13;
        if (std::isfinite(ty) && ty > 0.0f && ty <= 0.35f) {
            liftY = ty;
        }
    }

    StudioLightingControls effectiveLight = studioLighting;
    if (effectiveLight.isDefaultUnmodified()) {
        effectiveLight.preset = StudioLightingPreset::DualRimWarmCool;
        effectiveLight.rigAzimuthOffsetDeg = 22.0f;
    }
    {
        scene::LightingSettings evalLighting;
        scene::EnvironmentSettings evalEnv;
        evaluateStudioLightingPreset(effectiveLight, document.lighting(), document.environment(), liftY, evalLighting, evalEnv);
        preview.setLighting(evalLighting);
        preview.setEnvironment(evalEnv);
    }

    // Bootstrap 1 frame so CharacterRigSubsystem initializes & auto-loads AnnieFullBody.dna
    {
        CharacterCameraControls bootCamCtrl{};
        bootCamCtrl.activePreset = CharacterCameraPreset::FaceCloseup;
        bootCamCtrl.focalLengthMm = 105.0f;
        const nlohmann::json bootCam = evaluateCharacterCameraPreset(bootCamCtrl, liftY, true);
        RenderView bootView;
        (void)bootView.setCameraProperties(bootCam);
        (void)bootView.setRenderResolution(kWidth, kHeight);
        bootView.setAdaptiveResolution(false);
        preview.bindRenderView(&bootView);
        RenderGraph bootG = sample.graph;
        if (auto* vb = bootG.findNode("VBuffer")) { vb->properties["camera"] = bootCam; }
        if (auto* st = bootG.findNode("Strands")) { st->properties["camera"] = bootCam; }
        if (auto* as = bootG.findNode("SceneAS")) { as->properties["camera"] = bootCam; }
        bootG.markDirty();
        if (!preview.render(bootG, kWidth, kHeight, "FinalBlit.color", false)) {
            spdlog::error("[M44Showcase] Bootstrap frame failed: {}", preview.lastLog());
            return 1;
        }
    }

    auto* rig = preview.subsystemHost()->get<CharacterRigSubsystem>();
    if (!rig || !rig->hasActiveRig() || !rig->hasRigLogicDna()) {
        spdlog::error("[M44Showcase] CharacterRigSubsystem or OpenRigLogic DNA unavailable.");
        return 1;
    }

    struct M44Shot {
        const char* name;
        CharacterCameraPreset camPreset;
        float focalMm;
        float orbitAzimuthDeg;
        float orbitElevationDeg;
        float distanceScale;
        float targetHeightOffsetM;
        CharacterEyeGazeMode gazeMode;
        bool headGazeEnabled;
        float headGazeWeight;
        float manualYawDeg;
        float manualPitchDeg;
        float eyelidPitchFollow;
        float eyelidYawCouple;
        float gazeBrowLift;
        bool breathingEnabled;
        bool breathLipEnabled;
        float breathLipAmp;
        float fixedTimeSec;
    };

    const std::vector<M44Shot> shots = {
        // 1-2: Downward Gaze Eyelid Coupling A/B (upper lid drapes down smoothly, no exposed upper sclera)
        {
            "01_LookDown_Coupling_OFF",
            CharacterCameraPreset::FaceCloseup, 105.0f, 0.0f, 0.0f, 0.80f, 0.015f,
            CharacterEyeGazeMode::Manual, false, 0.0f, 0.0f, -10.5f, 0.0f, 0.0f, 0.0f,
            false, false, 0.0f, 0.0f,
        },
        {
            "02_LookDown_Coupling_ON",
            CharacterCameraPreset::FaceCloseup, 105.0f, 0.0f, 0.0f, 0.80f, 0.015f,
            CharacterEyeGazeMode::Manual, false, 0.0f, 0.0f, -10.5f, 1.0f, 0.65f, 0.55f,
            false, false, 0.0f, 0.0f,
        },
        // 3-4: Upward Gaze Eyelid + Brow Lift + Subtle Forehead Crease A/B
        {
            "03_LookUp_Coupling_OFF",
            CharacterCameraPreset::FaceCloseup, 105.0f, 0.0f, 0.0f, 0.80f, 0.015f,
            CharacterEyeGazeMode::Manual, false, 0.0f, 0.0f, +10.5f, 0.0f, 0.0f, 0.0f,
            false, false, 0.0f, 0.0f,
        },
        {
            "04_LookUp_Coupling_ON",
            CharacterCameraPreset::FaceCloseup, 105.0f, 0.0f, 0.0f, 0.80f, 0.015f,
            CharacterEyeGazeMode::Manual, false, 0.0f, 0.0f, +10.5f, 1.0f, 0.65f, 0.85f,
            false, false, 0.0f, 0.0f,
        },
        // 5: Asymmetric Horizontal Saccade Lid/Canthus Coupling (abducting left outer corner)
        {
            "05_SideGlance_AsymLid_ON",
            CharacterCameraPreset::FaceCloseup, 105.0f, 0.0f, 0.0f, 0.80f, 0.015f,
            CharacterEyeGazeMode::Manual, false, 0.0f, +14.5f, 0.0f, 0.85f, 1.10f, 0.55f,
            false, false, 0.0f, 0.0f,
        },
        // 6-7: Micro-Breath Lip Parting A/B (Quiet End-Exhale t=3.0s vs Peak Inhale-Flow t=1.20s @ 0.25Hz)
        {
            "06_BreathLip_QuietExhale",
            CharacterCameraPreset::FaceCloseup, 115.0f, 6.0f, -2.0f, 0.72f, -0.028f,
            CharacterEyeGazeMode::Forward, false, 0.0f, 0.0f, 0.0f, 0.85f, 0.65f, 0.55f,
            true, true, 1.15f, 3.00f,
        },
        {
            "07_BreathLip_PeakInhale",
            CharacterCameraPreset::FaceCloseup, 115.0f, 6.0f, -2.0f, 0.72f, -0.028f,
            CharacterEyeGazeMode::Forward, false, 0.0f, 0.0f, 0.0f, 0.85f, 0.65f, 0.55f,
            true, true, 1.15f, 1.20f,
        },
        // 8-9: RaceMenu Coordinated Spine2+Neck+Head+Eye Camera Tracking A/B at +48 deg orbit
        {
            "08_RaceMenuGaze_Left48_EyesOnly",
            CharacterCameraPreset::UpperBodyBust, 85.0f, 48.0f, 2.0f, 0.90f, 0.04f,
            CharacterEyeGazeMode::LookAtCamera, false, 0.0f, 0.0f, 0.0f, 0.85f, 0.65f, 0.55f,
            false, false, 0.0f, 0.0f,
        },
        {
            "09_RaceMenuGaze_Left48_HeadNeckEye",
            CharacterCameraPreset::UpperBodyBust, 85.0f, 48.0f, 2.0f, 0.90f, 0.04f,
            CharacterEyeGazeMode::LookAtCamera, true, 0.78f, 0.0f, 0.0f, 0.85f, 0.65f, 0.55f,
            false, false, 0.0f, 0.0f,
        },
        // 10: High Oblique Right -48 deg / +22 deg elevation (3D coordinated Spine2+Neck+Head+Eye+Lid+Brow!)
        {
            "10_RaceMenuGaze_Right48High_Full",
            CharacterCameraPreset::UpperBodyBust, 85.0f, -48.0f, 22.0f, 0.90f, 0.04f,
            CharacterEyeGazeMode::LookAtCamera, true, 0.78f, 0.0f, 0.0f, 0.90f, 0.75f, 0.70f,
            true, true, 1.0f, 1.20f,
        },
        // 11: Behind-Character Release Verification (+135 deg orbit -> natural forward neck, zero over-twist)
        {
            "11_RaceMenuGaze_Behind135_Release",
            CharacterCameraPreset::UpperBodyBust, 85.0f, 135.0f, 4.0f, 0.95f, 0.03f,
            CharacterEyeGazeMode::LookAtCamera, true, 0.78f, 0.0f, 0.0f, 0.85f, 0.65f, 0.55f,
            false, false, 0.0f, 0.0f,
        },
    };

    std::error_code mkEc;
    std::filesystem::create_directories(outDir, mkEc);
    nlohmann::json report = nlohmann::json::array();

    for (size_t idx = 0u; idx < shots.size(); ++idx) {
        const auto& shot = shots[idx];

        CharacterRigRuntimeControls rc = rig->controls();
        rc.enabled = true;
        rc.rigLogicEnabled = true;
        rc.dynamicWrinklesEnabled = true;
        rc.dynamicWrinkleDebugMask = false;
        rc.posePreset = CharacterPosePreset::RelaxedStudio;
        rc.breathingEnabled = shot.breathingEnabled;
        rc.breathingRateHz = 0.25f;
        rc.breathingAmplitude = 1.0f;
        rc.breathLipPartingEnabled = shot.breathLipEnabled;
        rc.breathLipPartingAmplitude = shot.breathLipAmp;
        rc.idleMicroMotionEnabled = false;
        rc.facialAnimationEnabled = true;
        rc.autoBlinkEnabled = false;
        rc.eyeMicroSaccadesEnabled = false;
        rc.manualBlinkOverride = 0.0f;
        rc.eyeGazeMode = shot.gazeMode;
        rc.headGazeFollowEnabled = shot.headGazeEnabled;
        rc.headGazeFollowWeight = shot.headGazeWeight;
        rc.headGazeMaxYawDeg = 36.0f;
        rc.headGazeMaxPitchDeg = 20.0f;
        rc.headGazeSmoothingSec = 0.0f; // Deterministic steady-state snap
        rc.eyeManualYawDeg = shot.manualYawDeg;
        rc.eyeManualPitchDeg = shot.manualPitchDeg;
        rc.eyelidGazeFollowStrength = shot.eyelidPitchFollow;
        rc.eyelidYawCouplingStrength = shot.eyelidYawCouple;
        rc.gazeBrowLiftStrength = shot.gazeBrowLift;
        rc.fixedTimeSeconds = shot.fixedTimeSec;
        rc.smpWindStrength = 0.12f;
        rc.smpPrewarmFrames = 6u;
        rig->setControls(rc);
        rig->resetFacialMorphWeights();
        rig->resetRigLogicGuiControls();

        CharacterCameraControls camCtrl{};
        camCtrl.activePreset = shot.camPreset;
        camCtrl.focalLengthMm = shot.focalMm;
        camCtrl.orbitAzimuthOffsetDeg = shot.orbitAzimuthDeg;
        camCtrl.orbitElevationOffsetDeg = shot.orbitElevationDeg;
        camCtrl.distanceScale = shot.distanceScale;
        camCtrl.targetHeightOffsetM = shot.targetHeightOffsetM;
        const nlohmann::json cam = evaluateCharacterCameraPreset(camCtrl, liftY, true);
        if (cam.contains("eye") && cam["eye"].is_array() && cam["eye"].size() == 3u) {
            rig->setGazeCameraWorldPos(float3(
                cam["eye"][0].get<float>(),
                cam["eye"][1].get<float>(),
                cam["eye"][2].get<float>()));
        }

        RenderView view;
        if (!view.setCameraProperties(cam) || !view.setRenderResolution(kWidth, kHeight)) {
            spdlog::error("[M44Showcase] Failed to configure RenderView for {}", shot.name);
            return 1;
        }
        view.setAdaptiveResolution(false);
        preview.bindRenderView(&view);

        RenderGraph g = sample.graph;
        if (auto* vb = g.findNode("VBuffer")) {
            vb->properties["camera"] = cam;
            vb->properties["temporalJitter"] = true;
        }
        if (auto* st = g.findNode("Strands")) {
            st->properties["camera"] = cam;
            st->properties["rasterMode"] = "meshShader";
            st->properties["temporalJitter"] = true;
        }
        if (auto* as = g.findNode("SceneAS")) {
            as->properties["camera"] = cam;
        }
        if (auto* sim = g.findNode("SimGuides")) { sim->properties["resetSerial"] = int(idx + 1u); }
        if (auto* res = g.findNode("Resolve")) { res->properties["resetSerial"] = int(idx + 1u); }
        if (auto* fc = g.findNode("FringeComposite")) { fc->properties["resetSerial"] = int(idx + 1u); }
        applyDlssSrOverrides(g, dlssOverrides);
        g.markDirty();

        constexpr uint32_t kFrames = 16u;
        double totalMs = 0.0;
        for (uint32_t f = 0u; f < kFrames; ++f) {
            const bool readback = (f == kFrames - 1u);
            if (!preview.render(g, kWidth, kHeight, "FinalBlit.color", readback)) {
                spdlog::error("[M44Showcase] {} frame {} failed: {}", shot.name, f, preview.lastLog());
                return 1;
            }
            std::vector<RenderGraphExecutionStats> stats;
            if (preview.collectCompletedGpuExecutionStats().transform([&](auto v) { stats = std::move(v); }) && !stats.empty()) {
                totalMs = stats.back().gpuMilliseconds;
            }
        }

        const auto ppmPath = outDir / (std::string(shot.name) + ".ppm");
        writeRgba8Ppm(ppmPath, preview.pixels(), kWidth, kHeight);
        const CharacterRigStatus st = rig->status();
        const CharacterDynamicWrinkleParams wp = rig->currentDynamicWrinkleParams();
        report.push_back({
            {"shot", shot.name},
            {"headYawDeg", st.liveHeadGazeYawDeg},
            {"headPitchDeg", st.liveHeadGazePitchDeg},
            {"headRollDeg", st.liveHeadGazeRollDeg},
            {"eyeYawDeg", st.liveEyeYawDeg},
            {"eyePitchDeg", st.liveEyePitchDeg},
            {"breathLipParting", st.liveBreathLipParting},
            {"wrinkleForehead", wp.weights0[0]},
            {"wrinkleCrowsL", wp.weights0[2]},
            {"wrinkleCrowsR", wp.weights0[3]},
            {"gpuMs", totalMs},
        });
        spdlog::info(
            "[M44Showcase] Saved {} | Head(Y={:+.1f},P={:+.1f},R={:+.1f}) Eye(Y={:+.1f},P={:+.1f}) LipBreath={:.2f} ForeheadW={:.2f} | GPU={:.2f}ms",
            ppmPath.filename().string(),
            st.liveHeadGazeYawDeg,
            st.liveHeadGazePitchDeg,
            st.liveHeadGazeRollDeg,
            st.liveEyeYawDeg,
            st.liveEyePitchDeg,
            st.liveBreathLipParting,
            wp.weights0[0],
            totalMs);
    }

    std::ofstream repOut(outDir / "report.json", std::ios::trunc);
    repOut << report.dump(2) << "\n";
    spdlog::info("[M44Showcase] Completed {} shots -> {}", shots.size(), outDir.string());
    return 0;
}

int runM45APeriocularShowcaseCapture(
    const std::string& sampleId,
    const std::string& scenePath,
    const std::string& hdriOverride,
    const metallic::render::CharacterRigRuntimeControls& baseRigControls,
    const metallic::render::StudioLightingControls& studioLighting,
    const std::filesystem::path& outDir,
    const DLSSSROverrides& dlssOverrides)
{
    using namespace metallic;
    using namespace metallic::render;

    std::string log;
    RenderSampleLoadResult sample;
    if (!loadBuiltInRenderSample(sampleId, sample, log)) {
        spdlog::error("[M45AShowcase] Failed to load sample '{}': {}", sampleId, log);
        return 1;
    }
    if (!scenePath.empty() && !setRenderSampleScenePath(sample, scenePath, log)) {
        spdlog::error("[M45AShowcase] Failed to override scene '{}': {}", scenePath, log);
        return 1;
    }

    const std::filesystem::path resolvedScene = resolveProjectPath(sample.desc.scenePath);
    scene::SceneDocument document;
    if (!document.load(resolvedScene)) {
        spdlog::error("[M45AShowcase] Failed to load scene: {}", resolvedScene.string());
        return 1;
    }
    for (const auto& src : document.sources()) {
        const std::string lowId = toLowerAscii(src.id);
        if (lowId.find("blindfold") != std::string::npos ||
            lowId.find("mask") != std::string::npos ||
            lowId.find("hat") != std::string::npos) {
            (void)document.Scene::setSourceEnabled(src.id, false);
        }
    }
    if (!hdriOverride.empty()) {
        auto env = document.environment();
        env.path = resolveProjectPath(hdriOverride);
        env.enabled = true;
        document.setEnvironment(env);
    }

    const auto taskInit = task::initializeTaskSystem({});
    if (!taskInit) { return 1; }
    struct TaskGuard { ~TaskGuard() { task::shutdownTaskSystem(); } } taskGuard;
    if (!SDL_Init(SDL_INIT_VIDEO)) { return 1; }
    struct SDLGuard { ~SDLGuard() { SDL_Quit(); } } sdlGuard;

    constexpr uint32_t kWidth = 1920u;
    constexpr uint32_t kHeight = 1080u;

    CharacterRigRuntimeControls initRig = baseRigControls;
    initRig.enabled = true;
    initRig.posePreset = CharacterPosePreset::RelaxedStudio;
    initRig.breathingEnabled = false;
    initRig.idleMicroMotionEnabled = false;
    initRig.facialAnimationEnabled = true;
    initRig.rigLogicEnabled = true;
    initRig.dynamicWrinklesEnabled = true;
    initRig.autoBlinkEnabled = false;
    initRig.eyeMicroSaccadesEnabled = false;
    initRig.headGazeFollowEnabled = false;
    initRig.fixedTimeSeconds = 0.0f;

    RenderGraphPreviewRenderer preview;
    if (!preview.subsystemHost()->configure<EnvironmentLightingSubsystem>(
            {.initialDecodeTimeoutMilliseconds = 15000}, log)) {
        spdlog::error("[M45AShowcase] Configure EnvironmentLightingSubsystem failed: {}", log);
        return 1;
    }
    if (!preview.subsystemHost()->configure<CharacterRigSubsystem>(
            {.initialControls = initRig}, log)) {
        spdlog::error("[M45AShowcase] Configure CharacterRigSubsystem failed: {}", log);
        return 1;
    }
    if (!preview.initialize(false, true, false, false, {}, sample.desc.requiresStreamline)) {
        spdlog::error("[M45AShowcase] Preview init failed: {}", preview.lastLog());
        return 1;
    }
    preview.bindRuntimeScene(&document);
    preview.setEnvironment(document.environment());
    preview.setLighting(document.lighting());

    float liftY = 0.0f;
    if (!document.sources().empty()) {
        const float ty = document.sources().front().mountMatrix.a13;
        if (std::isfinite(ty) && ty > 0.0f && ty <= 0.35f) {
            liftY = ty;
        }
    }

    StudioLightingControls effectiveLight = studioLighting;
    if (effectiveLight.isDefaultUnmodified()) {
        effectiveLight.preset = StudioLightingPreset::DualRimWarmCool;
        effectiveLight.rigAzimuthOffsetDeg = 26.0f;
    }
    {
        scene::LightingSettings evalLighting;
        scene::EnvironmentSettings evalEnv;
        evaluateStudioLightingPreset(effectiveLight, document.lighting(), document.environment(), liftY, evalLighting, evalEnv);
        preview.setLighting(evalLighting);
        preview.setEnvironment(evalEnv);
    }

    // Bootstrap 1 frame so CharacterRigSubsystem resolves HeadSkin + Eyes material indices & loads DNA
    {
        CharacterCameraControls bootCamCtrl{};
        bootCamCtrl.activePreset = CharacterCameraPreset::FaceCloseup;
        bootCamCtrl.focalLengthMm = 120.0f;
        const nlohmann::json bootCam = evaluateCharacterCameraPreset(bootCamCtrl, liftY, true);
        RenderView bootView;
        (void)bootView.setCameraProperties(bootCam);
        (void)bootView.setRenderResolution(kWidth, kHeight);
        bootView.setAdaptiveResolution(false);
        preview.bindRenderView(&bootView);
        RenderGraph bootG = sample.graph;
        if (auto* vb = bootG.findNode("VBuffer")) { vb->properties["camera"] = bootCam; }
        if (auto* st = bootG.findNode("Strands")) { st->properties["camera"] = bootCam; }
        if (auto* as = bootG.findNode("SceneAS")) { as->properties["camera"] = bootCam; }
        bootG.markDirty();
        if (!preview.render(bootG, kWidth, kHeight, "FinalBlit.color", false)) {
            spdlog::error("[M45AShowcase] Bootstrap frame failed: {}", preview.lastLog());
            return 1;
        }
    }

    auto* rig = preview.subsystemHost()->get<CharacterRigSubsystem>();
    if (!rig || !rig->hasActiveRig() || !rig->hasRigLogicDna()) {
        spdlog::error("[M45AShowcase] CharacterRigSubsystem or OpenRigLogic DNA unavailable.");
        return 1;
    }

    struct M45AShot {
        const char* name;
        bool eyeOptics;
        bool tearLine;
        bool blush;
        bool debugMask;
        float eyeOpticsStr;
        float tearLineStr;
        float blushStr;
        float blushBase;
        float manualYawDeg;
        float manualPitchDeg;
        std::vector<std::pair<std::string, float>> guiOverrides;
        float focalMm;
        float orbitAzimuthDeg;
        float orbitElevationDeg;
        float distanceScale;
        float targetHeightOffsetM;
    };

    const std::vector<M45AShot> shots = {
        // 1-2: Front Eye Macro A/B (Corneal dome catchlight + Limbus dark ring + Iris caustics + Tear-line meniscus)
        {
            "01_EyeMacro_Front_OFF",
            false, false, false, false, 0.0f, 0.0f, 0.0f, 0.0f,
            0.0f, 0.0f, {},
            135.0f, 4.0f, 2.0f, 0.56f, 0.020f,
        },
        {
            "02_EyeMacro_Front_ON",
            true, true, true, false, 1.0f, 1.15f, 1.0f, 0.25f,
            0.0f, 0.0f, {},
            135.0f, 4.0f, 2.0f, 0.56f, 0.020f,
        },
        // 3-4: 36-deg Oblique Eye Macro A/B (Proves Snell Corneal Parallax Depth + Oblique Iris Caustic)
        {
            "03_EyeMacro_Oblique36_OFF",
            false, false, false, false, 0.0f, 0.0f, 0.0f, 0.0f,
            0.0f, 0.0f, {},
            135.0f, 36.0f, 4.0f, 0.54f, 0.020f,
        },
        {
            "04_EyeMacro_Oblique36_ON",
            true, true, true, false, 1.15f, 1.20f, 1.0f, 0.25f,
            0.0f, 0.0f, {},
            135.0f, 36.0f, 4.0f, 0.54f, 0.020f,
        },
        // 5-6: Downward Gaze Dynamic Upper-Eyelid Shadow A/B (LookDown -9 deg)
        {
            "05_LookDown_LidShadow_OFF",
            false, false, false, false, 0.0f, 0.0f, 0.0f, 0.0f,
            0.0f, -9.0f, {},
            135.0f, 6.0f, -2.0f, 0.58f, 0.018f,
        },
        {
            "06_LookDown_LidShadow_ON",
            true, true, true, false, 1.0f, 1.15f, 1.0f, 0.25f,
            0.0f, -9.0f, {},
            135.0f, 6.0f, -2.0f, 0.58f, 0.018f,
        },
        // 7-8: WarmSmile Emotional Cheek Blush + Periocular Full Portrait A/B
        {
            "07_WarmSmile_Periocular_OFF",
            false, false, false, false, 0.0f, 0.0f, 0.0f, 0.0f,
            0.0f, 0.0f, {{"CTRL_warmSmile", 1.0f}},
            105.0f, 12.0f, 2.0f, 0.84f, 0.002f,
        },
        {
            "08_WarmSmile_Periocular_ON",
            true, true, true, false, 1.0f, 1.10f, 1.15f, 0.25f,
            0.0f, 0.0f, {{"CTRL_warmSmile", 1.0f}},
            105.0f, 12.0f, 2.0f, 0.84f, 0.002f,
        },
        // 9: Anatomical Debug Mask Overlay (Iris violet, Limbus gold, Tear-line aqua, Blush coral)
        {
            "09_M45A_DebugMask",
            true, true, true, true, 1.0f, 1.0f, 1.0f, 0.35f,
            0.0f, 0.0f, {{"CTRL_warmSmile", 0.75f}},
            115.0f, 6.0f, 2.0f, 0.74f, 0.012f,
        },
    };

    std::error_code mkEc;
    std::filesystem::create_directories(outDir, mkEc);
    nlohmann::json report = nlohmann::json::array();

    for (size_t idx = 0u; idx < shots.size(); ++idx) {
        const auto& shot = shots[idx];

        CharacterRigRuntimeControls rc = rig->controls();
        rc.enabled = true;
        rc.rigLogicEnabled = true;
        rc.dynamicWrinklesEnabled = true;
        rc.dynamicWrinkleDebugMask = shot.debugMask;
        rc.eyeOpticsEnabled = shot.eyeOptics;
        rc.eyeOpticsStrength = shot.eyeOpticsStr;
        rc.tearLineWetnessEnabled = shot.tearLine;
        rc.tearLineWetnessStrength = shot.tearLineStr;
        rc.cheekBlushEnabled = shot.blush;
        rc.cheekBlushStrength = shot.blushStr;
        rc.cheekBlushBase = shot.blushBase;
        rc.posePreset = CharacterPosePreset::RelaxedStudio;
        rc.breathingEnabled = false;
        rc.idleMicroMotionEnabled = false;
        rc.facialAnimationEnabled = true;
        rc.autoBlinkEnabled = false;
        rc.eyeMicroSaccadesEnabled = false;
        rc.manualBlinkOverride = 0.0f;
        rc.eyeGazeMode = CharacterEyeGazeMode::Manual;
        rc.headGazeFollowEnabled = false;
        rc.eyeManualYawDeg = shot.manualYawDeg;
        rc.eyeManualPitchDeg = shot.manualPitchDeg;
        rc.eyelidGazeFollowStrength = 0.80f;
        rc.eyelidYawCouplingStrength = 0.65f;
        rc.gazeBrowLiftStrength = 0.55f;
        rc.fixedTimeSeconds = 0.0f;
        rc.smpWindStrength = 0.12f;
        rc.smpPrewarmFrames = 6u;
        rig->setControls(rc);
        rig->resetFacialMorphWeights();
        rig->resetRigLogicGuiControls();
        for (const auto& [gName, gVal] : shot.guiOverrides) {
            (void)rig->setRigLogicGuiControlByName(gName, gVal);
        }

        CharacterCameraControls camCtrl{};
        camCtrl.activePreset = CharacterCameraPreset::FaceCloseup;
        camCtrl.focalLengthMm = shot.focalMm;
        camCtrl.orbitAzimuthOffsetDeg = shot.orbitAzimuthDeg;
        camCtrl.orbitElevationOffsetDeg = shot.orbitElevationDeg;
        camCtrl.distanceScale = shot.distanceScale;
        camCtrl.targetHeightOffsetM = shot.targetHeightOffsetM;
        const nlohmann::json cam = evaluateCharacterCameraPreset(camCtrl, liftY, true);
        if (cam.contains("eye") && cam["eye"].is_array() && cam["eye"].size() == 3u) {
            rig->setGazeCameraWorldPos(float3(
                cam["eye"][0].get<float>(),
                cam["eye"][1].get<float>(),
                cam["eye"][2].get<float>()));
        }

        RenderView view;
        if (!view.setCameraProperties(cam) || !view.setRenderResolution(kWidth, kHeight)) {
            spdlog::error("[M45AShowcase] Failed to configure RenderView for {}", shot.name);
            return 1;
        }
        view.setAdaptiveResolution(false);
        preview.bindRenderView(&view);

        RenderGraph g = sample.graph;
        if (auto* vb = g.findNode("VBuffer")) {
            vb->properties["camera"] = cam;
            vb->properties["temporalJitter"] = true;
        }
        if (auto* st = g.findNode("Strands")) {
            st->properties["camera"] = cam;
            st->properties["rasterMode"] = "meshShader";
            st->properties["temporalJitter"] = true;
        }
        if (auto* as = g.findNode("SceneAS")) {
            as->properties["camera"] = cam;
        }
        if (auto* sim = g.findNode("SimGuides")) { sim->properties["resetSerial"] = int(idx + 1u); }
        if (auto* res = g.findNode("Resolve")) { res->properties["resetSerial"] = int(idx + 1u); }
        if (auto* fc = g.findNode("FringeComposite")) { fc->properties["resetSerial"] = int(idx + 1u); }
        applyDlssSrOverrides(g, dlssOverrides);
        g.markDirty();

        constexpr uint32_t kFrames = 16u;
        double totalMs = 0.0;
        for (uint32_t f = 0u; f < kFrames; ++f) {
            const bool readback = (f == kFrames - 1u);
            if (!preview.render(g, kWidth, kHeight, "FinalBlit.color", readback)) {
                spdlog::error("[M45AShowcase] {} frame {} failed: {}", shot.name, f, preview.lastLog());
                return 1;
            }
            std::vector<RenderGraphExecutionStats> stats;
            if (preview.collectCompletedGpuExecutionStats().transform([&](auto v) { stats = std::move(v); }) && !stats.empty()) {
                totalMs = stats.back().gpuMilliseconds;
            }
        }

        const auto ppmPath = outDir / (std::string(shot.name) + ".ppm");
        writeRgba8Ppm(ppmPath, preview.pixels(), kWidth, kHeight);
        const CharacterRigStatus st = rig->status();
        const CharacterDynamicWrinkleParams wp = rig->currentDynamicWrinkleParams();
        report.push_back({
            {"shot", shot.name},
            {"headMat", wp.targetMaterialIndex},
            {"eyeMat", wp.eyeMaterialIndex},
            {"flags", wp.flags},
            {"liveLidShadow", st.liveEyeLidShadow},
            {"liveCheekBlush", st.liveCheekBlush},
            {"gpuMs", totalMs},
        });
        spdlog::info(
            "[M45AShowcase] Saved {} | HeadMat={} EyeMat={} flags=0x{:x} LidShadow={:.2f} Blush={:.2f} | GPU={:.2f}ms",
            ppmPath.filename().string(),
            wp.targetMaterialIndex,
            wp.eyeMaterialIndex,
            wp.flags,
            st.liveEyeLidShadow,
            st.liveCheekBlush,
            totalMs);
    }

    std::ofstream repOut(outDir / "report.json", std::ios::trunc);
    repOut << report.dump(2) << "\n";
    spdlog::info("[M45AShowcase] Completed {} shots -> {}", shots.size(), outDir.string());
    return 0;
}

int runM45BStateMachineShowcaseCapture(
    const std::string& sampleId,
    const std::string& explicitScenePath,
    const std::string& hdriOverride,
    const metallic::render::CharacterRigRuntimeControls& baseRigControls,
    const metallic::render::StudioLightingControls& studioLighting,
    const std::filesystem::path& outDir,
    const DLSSSROverrides& dlssOverrides)
{
    using namespace metallic;
    using namespace metallic::render;

    std::string log;
    RenderSampleLoadResult sample;
    if (!loadBuiltInRenderSample(sampleId, sample, log)) {
        spdlog::error("[M45BShowcase] Failed to load sample '{}': {}", sampleId, log);
        return 1;
    }
    if (!explicitScenePath.empty() && !setRenderSampleScenePath(sample, explicitScenePath, log)) {
        spdlog::error("[M45BShowcase] Failed to override scene '{}': {}", explicitScenePath, log);
        return 1;
    }

    const std::filesystem::path resolvedScene = resolveProjectPath(sample.desc.scenePath);
    scene::SceneDocument document;
    if (!document.load(resolvedScene)) {
        spdlog::error("[M45BShowcase] Failed to load scene: {}", resolvedScene.string());
        return 1;
    }
    if (!hdriOverride.empty()) {
        auto env = document.environment();
        env.path = resolveProjectPath(hdriOverride);
        env.enabled = true;
        document.setEnvironment(env);
    }

    const auto taskInit = task::initializeTaskSystem({});
    if (!taskInit) { return 1; }
    struct TaskGuard { ~TaskGuard() { task::shutdownTaskSystem(); } } taskGuard;
    if (!SDL_Init(SDL_INIT_VIDEO)) { return 1; }
    struct SDLGuard { ~SDLGuard() { SDL_Quit(); } } sdlGuard;

    constexpr uint32_t kWidth = 1920u;
    constexpr uint32_t kHeight = 1080u;

    CharacterRigRuntimeControls initRig = baseRigControls;
    initRig.enabled = true;
    initRig.posePreset = CharacterPosePreset::AnimationStateMachine;
    initRig.animTimelinePreset = CharacterAnimTimelinePreset::RunwayShowcase;
    initRig.animTimelineLoop = true;
    initRig.animApplyTurnRootYaw = true;
    initRig.animTimelineSyncExpressions = true;
    initRig.animStateBlendScale = 1.0f;
    initRig.clipPlaying = true;
    initRig.clipPlaybackSpeed = 1.0f;
    initRig.clipFloorContactIk = true;
    initRig.clipAdditiveBreathing = true;
    initRig.legIkEnabled = true;
    initRig.useDualQuaternionSkinning = true;
    initRig.smpPhysicsEnabled = true;
    initRig.smpBodyCollisionEnabled = true;
    initRig.smpWindStrength = 0.45f;
    initRig.softBodyEnabled = true;
    initRig.facialAnimationEnabled = true;
    initRig.rigLogicEnabled = true;
    initRig.dynamicWrinklesEnabled = true;
    initRig.eyeOpticsEnabled = true;
    initRig.tearLineWetnessEnabled = true;
    initRig.cheekBlushEnabled = true;
    initRig.autoBlinkEnabled = false;
    initRig.eyeMicroSaccadesEnabled = false;
    initRig.eyeGazeMode = CharacterEyeGazeMode::LookAtCamera;
    initRig.headGazeFollowEnabled = true;
    initRig.headGazeFollowWeight = 0.72f;
    initRig.headGazeSmoothingSec = 0.14f;
    initRig.fixedTimeSeconds = 0.0f;

    RenderGraphPreviewRenderer preview;
    if (!preview.subsystemHost()->configure<EnvironmentLightingSubsystem>(
            {.initialDecodeTimeoutMilliseconds = 15000}, log)) {
        spdlog::error("[M45BShowcase] Configure EnvironmentLightingSubsystem failed: {}", log);
        return 1;
    }
    if (!preview.subsystemHost()->configure<CharacterRigSubsystem>(
            {.initialControls = initRig}, log)) {
        spdlog::error("[M45BShowcase] Configure CharacterRigSubsystem failed: {}", log);
        return 1;
    }
    if (!preview.initialize(false, true, false, false, {}, sample.desc.requiresStreamline)) {
        spdlog::error("[M45BShowcase] Preview init failed: {}", preview.lastLog());
        return 1;
    }
    preview.bindRuntimeScene(&document);
    preview.setEnvironment(document.environment());
    preview.setLighting(document.lighting());

    float liftY = 0.0f;
    if (!document.sources().empty()) {
        const float ty = document.sources().front().mountMatrix.a13;
        if (std::isfinite(ty) && ty > 0.0f && ty <= 0.35f) {
            liftY = ty;
        }
    }

    StudioLightingControls effectiveLight = studioLighting;
    if (effectiveLight.isDefaultUnmodified()) {
        effectiveLight.preset = StudioLightingPreset::DualRimWarmCool;
        effectiveLight.rigAzimuthOffsetDeg = 18.0f;
    }
    {
        scene::LightingSettings evalLighting;
        scene::EnvironmentSettings evalEnv;
        evaluateStudioLightingPreset(effectiveLight, document.lighting(), document.environment(), liftY, evalLighting, evalEnv);
        preview.setLighting(evalLighting);
        preview.setEnvironment(evalEnv);
    }

    CharacterCameraControls camCtrl{};
    camCtrl.activePreset = CharacterCameraPreset::FullBodyFront;
    camCtrl.focalLengthMm = 50.0f;
    camCtrl.orbitAzimuthOffsetDeg = 8.0f;
    camCtrl.orbitElevationOffsetDeg = 2.0f;
    camCtrl.distanceScale = 1.02f;
    camCtrl.targetHeightOffsetM = 0.02f;
    const nlohmann::json cam = evaluateCharacterCameraPreset(camCtrl, liftY, true);

    RenderView view;
    if (!view.setCameraProperties(cam) || !view.setRenderResolution(kWidth, kHeight)) {
        spdlog::error("[M45BShowcase] Failed to configure RenderView.");
        return 1;
    }
    view.setAdaptiveResolution(false);
    preview.bindRenderView(&view);

    RenderGraph g = sample.graph;
    if (auto* vb = g.findNode("VBuffer")) {
        vb->properties["camera"] = cam;
        vb->properties["temporalJitter"] = true;
    }
    if (auto* st = g.findNode("Strands")) {
        st->properties["camera"] = cam;
        st->properties["rasterMode"] = "meshShader";
        st->properties["temporalJitter"] = true;
    }
    if (auto* as = g.findNode("SceneAS")) {
        as->properties["camera"] = cam;
    }
    applyDlssSrOverrides(g, dlssOverrides);
    g.markDirty();

    // Bootstrap 1 frame to load rig, clip bank & DNA
    if (!preview.render(g, kWidth, kHeight, "FinalBlit.color", false)) {
        spdlog::error("[M45BShowcase] Bootstrap frame failed: {}", preview.lastLog());
        return 1;
    }

    auto* rig = preview.subsystemHost()->get<CharacterRigSubsystem>();
    if (!rig || !rig->hasActiveRig()) {
        spdlog::error("[M45BShowcase] CharacterRigSubsystem unavailable.");
        return 1;
    }
    if (cam.contains("eye") && cam["eye"].is_array() && cam["eye"].size() == 3u) {
        rig->setGazeCameraWorldPos(float3(
            cam["eye"][0].get<float>(),
            cam["eye"][1].get<float>(),
            cam["eye"][2].get<float>()));
    }

    struct M45BShot {
        const char* name;
        const char* desc;
        float targetTimeSec;
        bool expectBlend;
    };

    // RunwayShowcase (15.50s):
    //   [0.00..2.20] Idle       | [2.20..5.20] Walk (blend 0.36s -> mid 2.38s)
    //   [5.20..6.90] TurnLeft   (blend 0.30s -> mid 5.35s, yaw +65 deg)
    //   [6.90..9.10] HipPose    (blend 0.42s -> mid 7.11s, yaw +65 deg)
    //   [9.10..11.00] TurnRight (blend 0.32s -> mid 9.26s, yaw -65 deg -> 0)
    //   [11.00..13.80] Wave     (blend 0.34s -> mid 11.17s, WarmSmile)
    //   [13.80..15.50] IdleEnd  (blend 0.40s -> mid 14.00s, loop closure)
    const std::vector<M45BShot> shots = {
        {"01_Idle_Runway",          "Steady Runway_Idle (SoftSmile)",               1.10f, false},
        {"02_Blend_IdleToWalk",     "Mid-Blend Idle -> Walk (C2 Quintic)",          2.38f, true},
        {"03_Walk_CatwalkStride",   "Steady Runway_Walk Mid-Stride",                3.60f, false},
        {"04_Blend_WalkToTurnL",    "Mid-Blend Walk -> TurnLeft (C2 Quintic)",      5.35f, true},
        {"05_TurnLeft_Pivot34",     "Turn_Left90 3/4 Pivot + Live M4.4 Gaze",       6.10f, false},
        {"06_Blend_TurnLToPose",    "Mid-Blend TurnLeft -> HipPose (C2 Quintic)",   7.11f, true},
        {"07_Pose_HandsOnHip_34",   "Poised 3/4 SVFI_BothHandsHip + Eye Contact",   8.15f, false},
        {"08_TurnRight_Return",     "Turn_Right90 Sweeping Back to Front",         10.10f, false},
        {"09_Blend_TurnRToWave",    "Mid-Blend TurnRight -> Wave (C2 Quintic)",    11.17f, true},
        {"10_Wave_GreetingPeak",    "Peak Ashe_Wave Greeting + WarmSmile Blush",   12.45f, false},
        {"11_Blend_WaveToIdle",     "Mid-Blend Wave -> Idle (C2 Quintic)",         14.00f, true},
        {"12_Idle_LoopClosed",      "Loop Closed Runway_Idle (Heading 0.0 deg)",   14.95f, false},
    };

    std::error_code mkEc;
    std::filesystem::create_directories(outDir, mkEc);
    nlohmann::json shotRecords = nlohmann::json::array();

    constexpr uint32_t kStepFrames = 22u; // 22 consecutive 60Hz frames (~0.367s) sweeping straight across each boundary!
    constexpr float kDt = 1.0f / 60.0f;
    float globalMaxBoneStepDeg = 0.0f;
    float blendWindowMaxBoneStepDeg = 0.0f;
    float globalMinFootY = 9.0f;

    for (size_t idx = 0u; idx < shots.size(); ++idx) {
        const auto& shot = shots[idx];
        const float startT = std::max(0.0f, shot.targetTimeSec - static_cast<float>(kStepFrames - 1u) * kDt);
        double totalMs = 0.0;
        float windowMaxStepDeg = 0.0f;
        float windowMinFootY = 9.0f;

        for (uint32_t f = 0u; f < kStepFrames; ++f) {
            const float curT = (f + 1u == kStepFrames)
                ? shot.targetTimeSec
                : (startT + static_cast<float>(f) * kDt);
            CharacterRigRuntimeControls rc = rig->controls();
            rc.fixedTimeSeconds = curT;
            rig->setControls(rc);
            if (f == 0u) {
                rig->resetAnimationHistory();
                if (auto* sim = g.findNode("SimGuides")) { sim->properties["resetSerial"] = int(idx + 1u); }
                if (auto* res = g.findNode("Resolve")) { res->properties["resetSerial"] = int(idx + 1u); }
                if (auto* fc = g.findNode("FringeComposite")) { fc->properties["resetSerial"] = int(idx + 1u); }
                g.markDirty();
            }
            const bool readback = (f == kStepFrames - 1u);
            if (!preview.render(g, kWidth, kHeight, "FinalBlit.color", readback)) {
                spdlog::error("[M45BShowcase] {} frame {} failed: {}", shot.name, f, preview.lastLog());
                return 1;
            }
            const CharacterRigStatus st = rig->status();
            if (f >= 2u) { // Skip frame 0-1 reset jump; measure true 60Hz consecutive-frame continuity
                windowMaxStepDeg = std::max(windowMaxStepDeg, st.lastMaxBoneStepDeg);
                globalMaxBoneStepDeg = std::max(globalMaxBoneStepDeg, st.lastMaxBoneStepDeg);
                if (st.animTransitionBlending) {
                    blendWindowMaxBoneStepDeg = std::max(blendWindowMaxBoneStepDeg, st.lastMaxBoneStepDeg);
                }
            }
            if (st.lastMinFootY > 0.0f) {
                windowMinFootY = std::min(windowMinFootY, st.lastMinFootY);
                globalMinFootY = std::min(globalMinFootY, st.lastMinFootY);
            }
            std::vector<RenderGraphExecutionStats> stats;
            if (preview.collectCompletedGpuExecutionStats().transform([&](auto v) { stats = std::move(v); }) && !stats.empty()) {
                totalMs = stats.back().gpuMilliseconds;
            }
        }

        const auto ppmPath = outDir / (std::string(shot.name) + ".ppm");
        writeRgba8Ppm(ppmPath, preview.pixels(), kWidth, kHeight);
        const CharacterRigStatus st = rig->status();
        shotRecords.push_back({
            {"shot", shot.name},
            {"desc", shot.desc},
            {"timeSec", shot.targetTimeSec},
            {"segment", st.animTimelineSegmentLabel},
            {"segmentIndex", st.animTimelineSegmentIndex},
            {"state", characterAnimStateDisplayName(st.animCurrentState)},
            {"clip", st.animCurrentClipLabel},
            {"blending", st.animTransitionBlending},
            {"outgoingClip", st.animOutgoingClipLabel},
            {"blendAlpha", st.animTransitionAlpha},
            {"headingYawDeg", st.animHeadingYawDeg},
            {"headGazeYawDeg", st.liveHeadGazeYawDeg},
            {"cheekBlush", st.liveCheekBlush},
            {"windowMaxBoneStepDeg", windowMaxStepDeg},
            {"windowMinFootY", windowMinFootY},
            {"cachedClips", st.animCachedClipCount},
            {"gpuMs", totalMs},
        });
        spdlog::info(
            "[M45BShowcase] Saved {} | t={:.2f}s [{}] {} (blend={} a={:.2f} from '{}') | Yaw={:+.1f}deg GazeYaw={:+.1f}deg | maxStep={:.2f}deg minFootY={:.4f}m | GPU={:.2f}ms",
            ppmPath.filename().string(),
            shot.targetTimeSec,
            st.animTimelineSegmentLabel,
            st.animCurrentClipLabel,
            st.animTransitionBlending ? "ON" : "OFF",
            st.animTransitionAlpha,
            st.animOutgoingClipLabel,
            st.animHeadingYawDeg,
            st.liveHeadGazeYawDeg,
            windowMaxStepDeg,
            windowMinFootY,
            totalMs);
    }

    // Part B: Verify interactive manual State Machine live transitions (Idle -> Walk -> Run [phase-matched] -> TurnLeft -> Wave -> ResetHeading)
    nlohmann::json manualChecks = nlohmann::json::array();
    {
        CharacterRigRuntimeControls rc = rig->controls();
        rc.fixedTimeSeconds = -1.0f;
        rc.clipPlaying = true;
        rc.animTimelinePreset = CharacterAnimTimelinePreset::Off;
        rig->setControls(rc);
        rig->resetAnimStateMachineHeading();

        const std::array<CharacterAnimStateId, 5> seq = {
            CharacterAnimStateId::Idle,
            CharacterAnimStateId::Walk,
            CharacterAnimStateId::Run,
            CharacterAnimStateId::TurnLeft,
            CharacterAnimStateId::Wave,
        };
        for (size_t si = 0u; si < seq.size(); ++si) {
            std::string err;
            auto req = rig->requestAnimState(seq[si], 0.25f, true, &err);
            float maxStep = 0.0f;
            bool sawBlend = false;
            for (uint32_t f = 0u; f < 6u; ++f) {
                (void)preview.render(g, kWidth, kHeight, "FinalBlit.color", false);
                const auto st = rig->status();
                if (f >= 1u) {
                    maxStep = std::max(maxStep, st.lastMaxBoneStepDeg);
                }
                if (st.animTransitionBlending) {
                    sawBlend = true;
                }
            }
            const auto st = rig->status();
            manualChecks.push_back({
                {"requestedState", characterAnimStateDisplayName(seq[si])},
                {"ok", static_cast<bool>(req)},
                {"clip", st.animCurrentClipLabel},
                {"sawBlend", sawBlend},
                {"headingYawDeg", st.animHeadingYawDeg},
                {"maxBoneStepDeg", maxStep},
            });
            spdlog::info(
                "[M45BShowcase][ManualSM] -> {} ok={} clip='{}' sawBlend={} yaw={:+.1f}deg maxStep={:.2f}deg",
                characterAnimStateDisplayName(seq[si]),
                static_cast<bool>(req),
                st.animCurrentClipLabel,
                sawBlend,
                st.animHeadingYawDeg,
                maxStep);
        }
    }

    nlohmann::json fullReport = {
        {"timeline", "RunwayShowcase"},
        {"durationSec", rig->animTimelineDurationSeconds()},
        {"cachedClipCount", rig->status().animCachedClipCount},
        {"globalMaxBoneStepDeg", globalMaxBoneStepDeg},
        {"blendWindowMaxBoneStepDeg", blendWindowMaxBoneStepDeg},
        {"globalMinFootY", globalMinFootY},
        {"shots", std::move(shotRecords)},
        {"manualStateMachineChecks", std::move(manualChecks)},
    };
    std::ofstream repOut(outDir / "report.json", std::ios::trunc);
    repOut << fullReport.dump(2) << "\n";
    spdlog::info(
        "[M45BShowcase] Completed {} timeline shots + 5 manual state transitions -> {} (globalMaxStep={:.2f}deg, blendMaxStep={:.2f}deg, minFootY={:.4f}m)",
        shots.size(),
        outDir.string(),
        globalMaxBoneStepDeg,
        blendWindowMaxBoneStepDeg,
        globalMinFootY);
    return 0;
}

int runM45CFacialPerfShowcaseCapture(
    const std::string& sampleId,
    const std::string& explicitScenePath,
    const std::string& hdriOverride,
    const metallic::render::CharacterRigRuntimeControls& baseRigControls,
    const metallic::render::StudioLightingControls& studioLighting,
    const std::filesystem::path& outDir,
    const DLSSSROverrides& dlssOverrides)
{
    using namespace metallic;
    using namespace metallic::render;

    std::string log;
    RenderSampleLoadResult sample;
    if (!loadBuiltInRenderSample(sampleId, sample, log)) {
        spdlog::error("[M45CShowcase] Failed to load sample '{}': {}", sampleId, log);
        return 1;
    }
    if (!explicitScenePath.empty() && !setRenderSampleScenePath(sample, explicitScenePath, log)) {
        spdlog::error("[M45CShowcase] Failed to override scene '{}': {}", explicitScenePath, log);
        return 1;
    }

    const std::filesystem::path resolvedScene = resolveProjectPath(sample.desc.scenePath);
    scene::SceneDocument document;
    if (!document.load(resolvedScene)) {
        spdlog::error("[M45CShowcase] Failed to load scene: {}", resolvedScene.string());
        return 1;
    }
    if (!hdriOverride.empty()) {
        auto env = document.environment();
        env.path = resolveProjectPath(hdriOverride);
        env.enabled = true;
        document.setEnvironment(env);
    }

    const auto taskInit = task::initializeTaskSystem({});
    if (!taskInit) { return 1; }
    struct TaskGuard { ~TaskGuard() { task::shutdownTaskSystem(); } } taskGuard;
    if (!SDL_Init(SDL_INIT_VIDEO)) { return 1; }
    struct SDLGuard { ~SDLGuard() { SDL_Quit(); } } sdlGuard;

    constexpr uint32_t kWidth = 1920u;
    constexpr uint32_t kHeight = 1080u;

    CharacterRigRuntimeControls initRig = baseRigControls;
    initRig.enabled = true;
    initRig.posePreset = CharacterPosePreset::RelaxedStudio;
    initRig.facialAnimationEnabled = true;
    initRig.rigLogicEnabled = true;
    initRig.dynamicWrinklesEnabled = true;
    initRig.eyeOpticsEnabled = true;
    initRig.tearLineWetnessEnabled = true;
    initRig.cheekBlushEnabled = true;
    initRig.autoBlinkEnabled = false;
    initRig.eyeMicroSaccadesEnabled = false;
    initRig.eyeGazeMode = CharacterEyeGazeMode::LookAtCamera;
    initRig.headGazeFollowEnabled = true;
    initRig.headGazeFollowWeight = 0.72f;
    initRig.headGazeSmoothingSec = 0.10f;
    initRig.smpPhysicsEnabled = true;
    initRig.smpWindStrength = 0.35f;
    initRig.softBodyEnabled = true;
    initRig.fixedTimeSeconds = 0.0f;

    RenderGraphPreviewRenderer preview;
    if (!preview.subsystemHost()->configure<EnvironmentLightingSubsystem>(
            {.initialDecodeTimeoutMilliseconds = 15000}, log)) {
        spdlog::error("[M45CShowcase] Configure EnvironmentLightingSubsystem failed: {}", log);
        return 1;
    }
    if (!preview.subsystemHost()->configure<CharacterRigSubsystem>(
            {.initialControls = initRig}, log)) {
        spdlog::error("[M45CShowcase] Configure CharacterRigSubsystem failed: {}", log);
        return 1;
    }
    if (!preview.initialize(false, true, false, false, {}, sample.desc.requiresStreamline)) {
        spdlog::error("[M45CShowcase] Preview init failed: {}", preview.lastLog());
        return 1;
    }
    preview.bindRuntimeScene(&document);
    preview.setEnvironment(document.environment());
    preview.setLighting(document.lighting());

    float liftY = 0.0f;
    if (!document.sources().empty()) {
        const float ty = document.sources().front().mountMatrix.a13;
        if (std::isfinite(ty) && ty > 0.0f && ty <= 0.35f) {
            liftY = ty;
        }
    }

    StudioLightingControls effectiveLight = studioLighting;
    if (effectiveLight.isDefaultUnmodified()) {
        effectiveLight.preset = StudioLightingPreset::DualRimWarmCool;
        effectiveLight.rigAzimuthOffsetDeg = 22.0f;
    }
    {
        scene::LightingSettings evalLighting;
        scene::EnvironmentSettings evalEnv;
        evaluateStudioLightingPreset(effectiveLight, document.lighting(), document.environment(), liftY, evalLighting, evalEnv);
        preview.setLighting(evalLighting);
        preview.setEnvironment(evalEnv);
    }

    // Bootstrap 1 frame to initialize rig, DNA & clip bank
    {
        CharacterCameraControls bootCamCtrl{};
        bootCamCtrl.activePreset = CharacterCameraPreset::FaceCloseup;
        bootCamCtrl.focalLengthMm = 105.0f;
        const nlohmann::json bootCam = evaluateCharacterCameraPreset(bootCamCtrl, liftY, true);
        RenderView bootView;
        (void)bootView.setCameraProperties(bootCam);
        (void)bootView.setRenderResolution(kWidth, kHeight);
        bootView.setAdaptiveResolution(false);
        preview.bindRenderView(&bootView);
        RenderGraph bootG = sample.graph;
        if (auto* vb = bootG.findNode("VBuffer")) { vb->properties["camera"] = bootCam; }
        if (auto* st = bootG.findNode("Strands")) { st->properties["camera"] = bootCam; }
        if (auto* as = bootG.findNode("SceneAS")) { as->properties["camera"] = bootCam; }
        bootG.markDirty();
        if (!preview.render(bootG, kWidth, kHeight, "FinalBlit.color", false)) {
            spdlog::error("[M45CShowcase] Bootstrap frame failed: {}", preview.lastLog());
            return 1;
        }
    }

    auto* rig = preview.subsystemHost()->get<CharacterRigSubsystem>();
    if (!rig || !rig->hasActiveRig() || !rig->hasRigLogicDna()) {
        spdlog::error("[M45CShowcase] CharacterRigSubsystem or OpenRigLogic DNA unavailable.");
        return 1;
    }

    struct M45CShot {
        const char* name;
        const char* desc;
        CharacterPosePreset posePreset;
        CharacterAnimTimelinePreset bodyTimeline;
        CharacterFacialPerformancePreset facialPerf;
        float targetTimeSec;
        CharacterCameraPreset camPreset;
        float focalMm;
        float orbitAzimuthDeg;
        float orbitElevationDeg;
        float distanceScale;
        float targetHeightOffsetM;
    };

    const std::vector<M45CShot> shots = {
        // Part 1: Portrait Close-Up Co-Articulated Speech Visemes & Emotional Acting
        {
            "01_Portrait_Speech_Oh",
            "SoftGreeting Speech Rounded 'Oh' + Brow Accent",
            CharacterPosePreset::RelaxedStudio,
            CharacterAnimTimelinePreset::Off,
            CharacterFacialPerformancePreset::SoftGreeting,
            2.38f,
            CharacterCameraPreset::FaceCloseup, 105.0f, 8.0f, 2.0f, 0.86f, 0.000f,
        },
        {
            "02_Portrait_Speech_BMP",
            "SoftGreeting Bilabial 'M/BMP' Lip Closure (Suppressed Open Jaw)",
            CharacterPosePreset::RelaxedStudio,
            CharacterAnimTimelinePreset::Off,
            CharacterFacialPerformancePreset::SoftGreeting,
            4.16f,
            CharacterCameraPreset::FaceCloseup, 105.0f, 8.0f, 2.0f, 0.86f, 0.000f,
        },
        {
            "03_Portrait_ShyGlance_LidShadow",
            "SoftGreeting Shy Down-Side Glance + M4.4 Lid + M4.5A LidShadow",
            CharacterPosePreset::RelaxedStudio,
            CharacterAnimTimelinePreset::Off,
            CharacterFacialPerformancePreset::SoftGreeting,
            5.45f,
            CharacterCameraPreset::FaceCloseup, 105.0f, 8.0f, 2.0f, 0.86f, 0.000f,
        },
        {
            "04_Portrait_PlayfulWink_Blush",
            "SoftGreeting Playful Left Wink + Raised Right Brow + Cheek Blush",
            CharacterPosePreset::RelaxedStudio,
            CharacterAnimTimelinePreset::Off,
            CharacterFacialPerformancePreset::SoftGreeting,
            7.26f,
            CharacterCameraPreset::FaceCloseup, 105.0f, 8.0f, 2.0f, 0.86f, 0.000f,
        },
        {
            "05_Spectrum_CuriousWonder",
            "EmotionalSpectrum Curious Wonder ('Oh/Oo' + M4.3 Forehead Creases)",
            CharacterPosePreset::RelaxedStudio,
            CharacterAnimTimelinePreset::Off,
            CharacterFacialPerformancePreset::EmotionalSpectrum,
            5.25f,
            CharacterCameraPreset::FaceCloseup, 105.0f, 10.0f, 2.0f, 0.86f, 0.005f,
        },
        {
            "06_Spectrum_PensiveGlabella",
            "EmotionalSpectrum Pensive Thought (M4.3 Glabella + Downward Gaze)",
            CharacterPosePreset::RelaxedStudio,
            CharacterAnimTimelinePreset::Off,
            CharacterFacialPerformancePreset::EmotionalSpectrum,
            7.65f,
            CharacterCameraPreset::FaceCloseup, 105.0f, 10.0f, 2.0f, 0.86f, 0.005f,
        },
        // Part 2: Parallel Body + Facial Co-Performance (M4.5B RunwayShowcase + M4.5C RunwayCoPerformance LOCK-STEP)
        {
            "07_CoPerf_34Pose_Wink",
            "Co-Perf t=7.55s: 3/4 HipPose (+65d Yaw) + Gaze Lock + Playful Wink",
            CharacterPosePreset::AnimationStateMachine,
            CharacterAnimTimelinePreset::RunwayShowcase,
            CharacterFacialPerformancePreset::RunwayCoPerformance,
            7.55f,
            CharacterCameraPreset::UpperBodyBust, 85.0f, 8.0f, 2.0f, 0.86f, 0.05f,
        },
        {
            "08_CoPerf_34Pose_Whisper",
            "Co-Perf t=8.55s: 3/4 HipPose (+65d Yaw) + Soft Whisper 'Oh/Ee'",
            CharacterPosePreset::AnimationStateMachine,
            CharacterAnimTimelinePreset::RunwayShowcase,
            CharacterFacialPerformancePreset::RunwayCoPerformance,
            8.55f,
            CharacterCameraPreset::UpperBodyBust, 85.0f, 8.0f, 2.0f, 0.86f, 0.05f,
        },
        {
            "09_CoPerf_Wave_Hello_Bust",
            "Co-Perf t=12.31s: Ashe_Wave + WarmSmile + Soft 'Hello' Open Vowel + Blush",
            CharacterPosePreset::AnimationStateMachine,
            CharacterAnimTimelinePreset::RunwayShowcase,
            CharacterFacialPerformancePreset::RunwayCoPerformance,
            12.31f,
            CharacterCameraPreset::UpperBodyBust, 85.0f, 6.0f, 2.0f, 0.94f, 0.03f,
        },
        {
            "10_CoPerf_Wave_Hello_FullBody",
            "Co-Perf t=12.14s: Full-Body Hero Synergy (Wave + Speech + SMP + Gaze)",
            CharacterPosePreset::AnimationStateMachine,
            CharacterAnimTimelinePreset::RunwayShowcase,
            CharacterFacialPerformancePreset::RunwayCoPerformance,
            12.14f,
            CharacterCameraPreset::FullBodyFront, 50.0f, 8.0f, 2.0f, 1.02f, 0.02f,
        },
    };

    std::error_code mkEc;
    std::filesystem::create_directories(outDir, mkEc);
    nlohmann::json shotRecords = nlohmann::json::array();

    constexpr uint32_t kWarmFrames = 18u;
    constexpr float kDt = 1.0f / 60.0f;

    for (size_t idx = 0u; idx < shots.size(); ++idx) {
        const auto& shot = shots[idx];

        CharacterRigRuntimeControls rc = rig->controls();
        rc.enabled = true;
        rc.posePreset = shot.posePreset;
        rc.animTimelinePreset = shot.bodyTimeline;
        rc.animTimelineLoop = true;
        rc.animApplyTurnRootYaw = true;
        rc.animTimelineSyncExpressions = false;
        rc.facialPerformancePreset = shot.facialPerf;
        rc.facialPerformancePlaying = true;
        rc.facialPerformanceLoop = true;
        rc.facialPerformanceSyncBodyTimeline = (shot.bodyTimeline != CharacterAnimTimelinePreset::Off);
        rc.facialPerformanceSpeechEnabled = true;
        rc.facialPerformanceHeadGazeAccents = true;
        rc.facialPerformanceIntensity = 1.05f;
        rc.facialPerformanceSpeechIntensity = 1.00f;
        rc.facialPerformanceSpeed = 1.0f;
        rc.breathingEnabled = true;
        rc.idleMicroMotionEnabled = false;
        rc.facialAnimationEnabled = true;
        rc.rigLogicEnabled = true;
        rc.dynamicWrinklesEnabled = true;
        rc.eyeOpticsEnabled = true;
        rc.tearLineWetnessEnabled = true;
        rc.cheekBlushEnabled = true;
        rc.autoBlinkEnabled = false;
        rc.eyeMicroSaccadesEnabled = false;
        rc.eyeGazeMode = CharacterEyeGazeMode::LookAtCamera;
        rc.headGazeFollowEnabled = true;
        rc.headGazeFollowWeight = 0.72f;
        rc.smpPhysicsEnabled = true;
        rc.smpWindStrength = 0.35f;
        rc.softBodyEnabled = true;
        rig->setControls(rc);
        rig->resetFacialMorphWeights();
        rig->resetRigLogicGuiControls();
        if (shot.bodyTimeline != CharacterAnimTimelinePreset::Off) {
            rig->setAnimTimelinePreset(shot.bodyTimeline, true, true);
        }
        rig->setFacialPerformancePreset(shot.facialPerf, true);

        CharacterCameraControls camCtrl{};
        camCtrl.activePreset = shot.camPreset;
        camCtrl.focalLengthMm = shot.focalMm;
        camCtrl.orbitAzimuthOffsetDeg = shot.orbitAzimuthDeg;
        camCtrl.orbitElevationOffsetDeg = shot.orbitElevationDeg;
        camCtrl.distanceScale = shot.distanceScale;
        camCtrl.targetHeightOffsetM = shot.targetHeightOffsetM;
        const nlohmann::json cam = evaluateCharacterCameraPreset(camCtrl, liftY, true);
        if (cam.contains("eye") && cam["eye"].is_array() && cam["eye"].size() == 3u) {
            rig->setGazeCameraWorldPos(float3(
                cam["eye"][0].get<float>(),
                cam["eye"][1].get<float>(),
                cam["eye"][2].get<float>()));
        }

        RenderView view;
        if (!view.setCameraProperties(cam) || !view.setRenderResolution(kWidth, kHeight)) {
            spdlog::error("[M45CShowcase] Failed to configure RenderView for {}", shot.name);
            return 1;
        }
        view.setAdaptiveResolution(false);
        preview.bindRenderView(&view);

        RenderGraph g = sample.graph;
        if (auto* vb = g.findNode("VBuffer")) {
            vb->properties["camera"] = cam;
            vb->properties["temporalJitter"] = true;
        }
        if (auto* st = g.findNode("Strands")) {
            st->properties["camera"] = cam;
            st->properties["rasterMode"] = "meshShader";
            st->properties["temporalJitter"] = true;
        }
        if (auto* as = g.findNode("SceneAS")) {
            as->properties["camera"] = cam;
        }
        applyDlssSrOverrides(g, dlssOverrides);
        g.markDirty();

        const float startT = std::max(0.0f, shot.targetTimeSec - static_cast<float>(kWarmFrames - 1u) * kDt);
        double totalMs = 0.0;
        for (uint32_t f = 0u; f < kWarmFrames; ++f) {
            const float curT = (f + 1u == kWarmFrames)
                ? shot.targetTimeSec
                : (startT + static_cast<float>(f) * kDt);
            CharacterRigRuntimeControls stepRc = rig->controls();
            stepRc.fixedTimeSeconds = curT;
            rig->setControls(stepRc);
            if (f == 0u) {
                rig->resetAnimationHistory();
                if (auto* sim = g.findNode("SimGuides")) { sim->properties["resetSerial"] = int(idx + 1u); }
                if (auto* res = g.findNode("Resolve")) { res->properties["resetSerial"] = int(idx + 1u); }
                if (auto* fc = g.findNode("FringeComposite")) { fc->properties["resetSerial"] = int(idx + 1u); }
                g.markDirty();
            }
            const bool readback = (f == kWarmFrames - 1u);
            if (!preview.render(g, kWidth, kHeight, "FinalBlit.color", readback)) {
                spdlog::error("[M45CShowcase] {} frame {} failed: {}", shot.name, f, preview.lastLog());
                return 1;
            }
            std::vector<RenderGraphExecutionStats> stats;
            if (preview.collectCompletedGpuExecutionStats().transform([&](auto v) { stats = std::move(v); }) && !stats.empty()) {
                totalMs = stats.back().gpuMilliseconds;
            }
        }

        const auto ppmPath = outDir / (std::string(shot.name) + ".ppm");
        writeRgba8Ppm(ppmPath, preview.pixels(), kWidth, kHeight);
        const CharacterRigStatus st = rig->status();
        const CharacterDynamicWrinkleParams wp = rig->currentDynamicWrinkleParams();
        shotRecords.push_back({
            {"shot", shot.name},
            {"desc", shot.desc},
            {"timeSec", shot.targetTimeSec},
            {"bodySegment", st.animTimelineSegmentLabel},
            {"bodyHeadingYawDeg", st.animHeadingYawDeg},
            {"facialCue", st.facialPerformanceCueLabel},
            {"activeViseme", st.facialPerformanceActiveViseme},
            {"speechEnvelope", st.facialPerformanceSpeechEnvelope},
            {"headGazeYawDeg", st.liveHeadGazeYawDeg},
            {"eyeYawDeg", st.liveEyeYawDeg},
            {"eyePitchDeg", st.liveEyePitchDeg},
            {"lidShadow", st.liveEyeLidShadow},
            {"cheekBlush", st.liveCheekBlush},
            {"wrinkleForehead", wp.weights0[0]},
            {"wrinkleGlabella", wp.weights0[1]},
            {"wrinkleNasoL", wp.weights1[0]},
            {"gpuMs", totalMs},
        });
        spdlog::info(
            "[M45CShowcase] Saved {} | t={:.2f}s Cue='{}' Viseme='{}' Speech={:.2f} | Body='{}' Yaw={:+.0f}d | LidSh={:.2f} Blush={:.2f} W(F={:.2f},G={:.2f},N={:.2f}) | GPU={:.2f}ms",
            ppmPath.filename().string(),
            shot.targetTimeSec,
            st.facialPerformanceCueLabel,
            st.facialPerformanceActiveViseme.empty() ? "-" : st.facialPerformanceActiveViseme,
            st.facialPerformanceSpeechEnvelope,
            st.animTimelineSegmentLabel.empty() ? "RelaxedStudio" : st.animTimelineSegmentLabel,
            st.animHeadingYawDeg,
            st.liveEyeLidShadow,
            st.liveCheekBlush,
            wp.weights0[0],
            wp.weights0[1],
            wp.weights1[0],
            totalMs);
    }

    std::ofstream repOut(outDir / "report.json", std::ios::trunc);
    repOut << shotRecords.dump(2) << "\n";
    spdlog::info("[M45CShowcase] Completed {} shots -> {}", shots.size(), outDir.string());
    return 0;
}

int runM51OzzBenchmarkAndRegressionCapture(
    const std::string& sampleId,
    const std::string& explicitScenePath,
    const std::string& hdriOverride,
    const metallic::render::CharacterRigRuntimeControls& baseRigControls,
    const metallic::render::StudioLightingControls& studioLighting,
    const std::filesystem::path& outDir,
    const DLSSSROverrides& dlssOverrides)
{
    using namespace metallic;
    using namespace metallic::render;

    std::string log;
    RenderSampleLoadResult sample;
    if (!loadBuiltInRenderSample(sampleId, sample, log)) {
        spdlog::error("[M51OzzBench] Failed to load sample '{}': {}", sampleId, log);
        return 1;
    }
    if (!explicitScenePath.empty() && !setRenderSampleScenePath(sample, explicitScenePath, log)) {
        spdlog::error("[M51OzzBench] Failed to override scene '{}': {}", explicitScenePath, log);
        return 1;
    }

    const std::filesystem::path resolvedScene = resolveProjectPath(sample.desc.scenePath);
    scene::SceneDocument document;
    if (!document.load(resolvedScene)) {
        spdlog::error("[M51OzzBench] Failed to load scene: {}", resolvedScene.string());
        return 1;
    }
    if (!hdriOverride.empty()) {
        auto env = document.environment();
        env.path = resolveProjectPath(hdriOverride);
        env.enabled = true;
        document.setEnvironment(env);
    }

    const auto taskInit = task::initializeTaskSystem({});
    if (!taskInit) { return 1; }
    struct TaskGuard { ~TaskGuard() { task::shutdownTaskSystem(); } } taskGuard;
    if (!SDL_Init(SDL_INIT_VIDEO)) { return 1; }
    struct SDLGuard { ~SDLGuard() { SDL_Quit(); } } sdlGuard;

    constexpr uint32_t kWidth = 1920u;
    constexpr uint32_t kHeight = 1080u;

    CharacterRigRuntimeControls initRig = baseRigControls;
    initRig.enabled = true;
    initRig.posePreset = CharacterPosePreset::AnimationStateMachine;
    initRig.animTimelinePreset = CharacterAnimTimelinePreset::RunwayShowcase;
    initRig.facialPerformancePreset = CharacterFacialPerformancePreset::RunwayCoPerformance;
    initRig.facialPerformanceSyncBodyTimeline = true;
    initRig.facialPerformanceSpeechEnabled = true;
    initRig.facialPerformanceHeadGazeAccents = true;
    initRig.ozzAnimationEnabled = true;
    initRig.facialAnimationEnabled = true;
    initRig.rigLogicEnabled = true;
    initRig.dynamicWrinklesEnabled = true;
    initRig.eyeOpticsEnabled = true;
    initRig.tearLineWetnessEnabled = true;
    initRig.cheekBlushEnabled = true;
    initRig.autoBlinkEnabled = false;
    initRig.eyeMicroSaccadesEnabled = false;
    initRig.eyeGazeMode = CharacterEyeGazeMode::LookAtCamera;
    initRig.headGazeFollowEnabled = true;
    initRig.headGazeFollowWeight = 0.72f;
    initRig.headGazeSmoothingSec = 0.0f;
    initRig.clipPlaying = false;
    initRig.facialPerformancePlaying = false;
    initRig.smpPhysicsEnabled = true;
    initRig.smpWindStrength = 0.35f;
    initRig.softBodyEnabled = true;
    initRig.fixedTimeSeconds = 0.0f;

    RenderGraphPreviewRenderer preview;
    if (!preview.subsystemHost()->configure<EnvironmentLightingSubsystem>(
            {.initialDecodeTimeoutMilliseconds = 15000}, log)) {
        spdlog::error("[M51OzzBench] Configure EnvironmentLightingSubsystem failed: {}", log);
        return 1;
    }
    if (!preview.subsystemHost()->configure<CharacterRigSubsystem>(
            {.initialControls = initRig}, log)) {
        spdlog::error("[M51OzzBench] Configure CharacterRigSubsystem failed: {}", log);
        return 1;
    }
    if (!preview.initialize(false, true, false, false, {}, sample.desc.requiresStreamline)) {
        spdlog::error("[M51OzzBench] Preview init failed: {}", preview.lastLog());
        return 1;
    }
    preview.bindRuntimeScene(&document);
    preview.setEnvironment(document.environment());
    preview.setLighting(document.lighting());

    float liftY = 0.0f;
    if (!document.sources().empty()) {
        const float ty = document.sources().front().mountMatrix.a13;
        if (std::isfinite(ty) && ty > 0.0f && ty <= 0.35f) {
            liftY = ty;
        }
    }

    StudioLightingControls effectiveLight = studioLighting;
    if (effectiveLight.isDefaultUnmodified()) {
        effectiveLight.preset = StudioLightingPreset::DualRimWarmCool;
        effectiveLight.rigAzimuthOffsetDeg = 22.0f;
    }
    {
        scene::LightingSettings evalLighting;
        scene::EnvironmentSettings evalEnv;
        evaluateStudioLightingPreset(effectiveLight, document.lighting(), document.environment(), liftY, evalLighting, evalEnv);
        preview.setLighting(evalLighting);
        preview.setEnvironment(evalEnv);
    }

    // Bootstrap 1 frame so CharacterRigSubsystem loads skeleton, ozz skeleton/clips & OpenRigLogic DNA
    {
        CharacterCameraControls bootCamCtrl{};
        bootCamCtrl.activePreset = CharacterCameraPreset::FullBodyFront;
        bootCamCtrl.focalLengthMm = 50.0f;
        const nlohmann::json bootCam = evaluateCharacterCameraPreset(bootCamCtrl, liftY, true);
        RenderView bootView;
        (void)bootView.setCameraProperties(bootCam);
        (void)bootView.setRenderResolution(kWidth, kHeight);
        bootView.setAdaptiveResolution(false);
        preview.bindRenderView(&bootView);
        RenderGraph bootG = sample.graph;
        if (auto* vb = bootG.findNode("VBuffer")) { vb->properties["camera"] = bootCam; }
        if (auto* st = bootG.findNode("Strands")) { st->properties["camera"] = bootCam; }
        if (auto* as = bootG.findNode("SceneAS")) { as->properties["camera"] = bootCam; }
        bootG.markDirty();
        if (!preview.render(bootG, kWidth, kHeight, "FinalBlit.color", false)) {
            spdlog::error("[M51OzzBench] Bootstrap frame failed: {}", preview.lastLog());
            return 1;
        }
    }

    auto* rig = preview.subsystemHost()->get<CharacterRigSubsystem>();
    if (!rig || !rig->hasActiveRig() || !rig->isOzzAnimationActive()) {
        spdlog::error("[M51OzzBench] CharacterRigSubsystem or ozz-animation backend unavailable.");
        return 1;
    }

    std::error_code mkEc;
    std::filesystem::create_directories(outDir, mkEc);

    // ------------------------------------------------------------------------
    // Part 1: 400-Iteration Pure CPU Benchmark + Exact 260-Bone World Parity
    // ------------------------------------------------------------------------
    const auto benchCases = rig->runOzzVsLegacyBenchmark(400u);
    nlohmann::json cpuBenchJson = nlohmann::json::array();
    double sumOzzUs = 0.0, sumLegacyUs = 0.0;
    float worstPosMmAll = 0.0f, worstRotDegAll = 0.0f;
    for (const auto& c : benchCases) {
        sumOzzUs += static_cast<double>(c.ozzMeanUs);
        sumLegacyUs += static_cast<double>(c.legacyMeanUs);
        worstPosMmAll = std::max(worstPosMmAll, c.maxBonePosDiffMm);
        worstRotDegAll = std::max(worstRotDegAll, c.maxBoneRotDiffDeg);
        cpuBenchJson.push_back({
            {"label", c.label},
            {"sampleTimeSec", c.sampleTimeSec},
            {"dualClipBlending", c.dualClipBlending},
            {"ozzMeanUs", c.ozzMeanUs},
            {"legacyMeanUs", c.legacyMeanUs},
            {"speedupRatio", c.speedupRatio},
            {"maxBonePosDiffMm", c.maxBonePosDiffMm},
            {"maxBoneRotDiffDeg", c.maxBoneRotDiffDeg},
            {"worstBoneName", c.worstBoneName},
        });
        spdlog::info(
            "[M51OzzBench][CPU] {:28s} | ozz={:6.2f}us vs legacy={:6.2f}us ({:.2f}x) | 260-bone parity: maxPos={:.4f}mm maxRot={:.4f}deg ({})",
            c.label, c.ozzMeanUs, c.legacyMeanUs, c.speedupRatio,
            c.maxBonePosDiffMm, c.maxBoneRotDiffDeg, c.worstBoneName);
    }

    // ------------------------------------------------------------------------
    // Part 2: 4 Full 1920x1080 RTX 5070 Ti A/B Visual Regression Pairs (ozz vs Legacy)
    // ------------------------------------------------------------------------
    struct M51Shot {
        const char* name;
        const char* desc;
        float targetTimeSec;
        CharacterCameraPreset camPreset;
        float focalMm;
        float orbitAzimuthDeg;
        float orbitElevationDeg;
        float distanceScale;
        float targetHeightOffsetM;
    };
    const std::vector<M51Shot> shots = {
        {
            "01_Walk_Stride",
            "Single-Clip Locomotion (t=3.50s Walk Stride)",
            3.50f, CharacterCameraPreset::FullBodyFront, 50.0f, 12.0f, 2.0f, 1.02f, 0.02f,
        },
        {
            "02_WalkToTurn_DualBlend",
            "Live Dual-Clip C2 BlendingJob (t=5.32s Walk -> TurnLeft + Root Yaw)",
            5.32f, CharacterCameraPreset::FullBodyFront, 50.0f, 10.0f, 2.0f, 1.02f, 0.02f,
        },
        {
            "03_HipPose34_Wink",
            "3/4 Hip Pose +65d Yaw + RaceMenu Gaze + M4.5C Playful Wink (t=7.55s)",
            7.55f, CharacterCameraPreset::UpperBodyBust, 85.0f, 8.0f, 2.0f, 0.88f, 0.05f,
        },
        {
            "04_WaveHello_CoPerf",
            "Ashe_Wave + M4.5C Open Vowel Speech + SMP + 3D Groom (t=12.31s)",
            12.31f, CharacterCameraPreset::UpperBodyBust, 85.0f, 6.0f, 2.0f, 0.94f, 0.03f,
        },
    };

    auto computeRgbPsnrAndMad = [](const std::vector<uint32_t>& a, const std::vector<uint32_t>& b, double& outMad) -> double {
        const size_t n = std::min(a.size(), b.size());
        if (n == 0u) { outMad = 0.0; return 99.0; }
        double mseSum = 0.0;
        double madSum = 0.0;
        for (size_t i = 0u; i < n; ++i) {
            const uint32_t pa = a[i];
            const uint32_t pb = b[i];
            for (int shift = 0; shift <= 16; shift += 8) {
                const double ca = static_cast<double>((pa >> shift) & 0xFFu);
                const double cb = static_cast<double>((pb >> shift) & 0xFFu);
                const double diff = std::abs(ca - cb);
                mseSum += diff * diff;
                madSum += diff;
            }
        }
        const double denom = static_cast<double>(n) * 3.0;
        const double mse = mseSum / denom;
        outMad = madSum / denom;
        if (mse <= 1e-12) {
            return 99.0;
        }
        return 10.0 * std::log10((255.0 * 255.0) / mse);
    };

    constexpr uint32_t kWarmFrames = 16u;
    constexpr float kDt = 1.0f / 60.0f;
    nlohmann::json abShotsJson = nlohmann::json::array();

    for (size_t idx = 0u; idx < shots.size(); ++idx) {
        const auto& shot = shots[idx];
        std::vector<uint32_t> pixelsLegacy;
        std::vector<uint32_t> pixelsOzz;
        double gpuMsLegacy = 0.0, gpuMsOzz = 0.0;

        for (int pass = 0; pass < 2; ++pass) {
            const bool useOzz = (pass == 1);
            CharacterRigRuntimeControls rc = baseRigControls;
            rc.enabled = true;
            rc.posePreset = CharacterPosePreset::AnimationStateMachine;
            rc.animTimelinePreset = CharacterAnimTimelinePreset::RunwayShowcase;
            rc.animTimelineLoop = true;
            rc.animApplyTurnRootYaw = true;
            rc.animTimelineSyncExpressions = false;
            rc.facialPerformancePreset = CharacterFacialPerformancePreset::RunwayCoPerformance;
            rc.facialPerformanceSyncBodyTimeline = true;
            rc.facialPerformanceSpeechEnabled = true;
            rc.facialPerformanceHeadGazeAccents = true;
            rc.facialPerformancePlaying = false;
            rc.facialPerformanceIntensity = 1.0f;
            rc.facialPerformanceSpeechIntensity = 0.85f;
            rc.facialAnimationEnabled = true;
            rc.rigLogicEnabled = true;
            rc.dynamicWrinklesEnabled = true;
            rc.eyeOpticsEnabled = true;
            rc.tearLineWetnessEnabled = true;
            rc.cheekBlushEnabled = true;
            rc.autoBlinkEnabled = false;
            rc.eyeMicroSaccadesEnabled = false;
            rc.eyeGazeMode = CharacterEyeGazeMode::LookAtCamera;
            rc.headGazeFollowEnabled = true;
            rc.headGazeFollowWeight = 0.72f;
            rc.headGazeSmoothingSec = 0.0f;
            rc.clipPlaying = false;
            rc.clipAdditiveBreathing = true;
            rc.clipFloorContactIk = true;
            rc.smpPhysicsEnabled = true;
            rc.smpWindStrength = 0.35f;
            rc.softBodyEnabled = true;
            rc.ozzAnimationEnabled = useOzz;
            rc.fixedTimeSeconds = shot.targetTimeSec;
            rig->setControls(rc);
            rig->resetFacialMorphWeights();
            rig->resetRigLogicGuiControls();
            rig->setAnimTimelinePreset(CharacterAnimTimelinePreset::RunwayShowcase, true, true);
            rig->setFacialPerformancePreset(CharacterFacialPerformancePreset::RunwayCoPerformance, true);

            CharacterCameraControls camCtrl{};
            camCtrl.activePreset = shot.camPreset;
            camCtrl.focalLengthMm = shot.focalMm;
            camCtrl.orbitAzimuthOffsetDeg = shot.orbitAzimuthDeg;
            camCtrl.orbitElevationOffsetDeg = shot.orbitElevationDeg;
            camCtrl.distanceScale = shot.distanceScale;
            camCtrl.targetHeightOffsetM = shot.targetHeightOffsetM;
            const nlohmann::json cam = evaluateCharacterCameraPreset(camCtrl, liftY, true);
            if (cam.contains("eye") && cam["eye"].is_array() && cam["eye"].size() == 3u) {
                rig->setGazeCameraWorldPos(float3(
                    cam["eye"][0].get<float>(),
                    cam["eye"][1].get<float>(),
                    cam["eye"][2].get<float>()));
            }

            RenderView view;
            if (!view.setCameraProperties(cam) || !view.setRenderResolution(kWidth, kHeight)) {
                spdlog::error("[M51OzzBench] Failed to configure RenderView for {}", shot.name);
                return 1;
            }
            view.setAdaptiveResolution(false);
            preview.bindRenderView(&view);

            RenderGraph g = sample.graph;
            if (auto* vb = g.findNode("VBuffer")) {
                vb->properties["camera"] = cam;
                vb->properties["temporalJitter"] = true;
            }
            if (auto* st = g.findNode("Strands")) {
                st->properties["camera"] = cam;
                st->properties["rasterMode"] = "meshShader";
                st->properties["temporalJitter"] = true;
            }
            if (auto* as = g.findNode("SceneAS")) {
                as->properties["camera"] = cam;
            }
            applyDlssSrOverrides(g, dlssOverrides);
            g.markDirty();

            const float startT = std::max(0.0f, shot.targetTimeSec - static_cast<float>(kWarmFrames - 1u) * kDt);
            double lastGpuMs = 0.0;
            for (uint32_t f = 0u; f < kWarmFrames; ++f) {
                const float curT = (f + 1u == kWarmFrames)
                    ? shot.targetTimeSec
                    : (startT + static_cast<float>(f) * kDt);
                CharacterRigRuntimeControls stepRc = rig->controls();
                stepRc.fixedTimeSeconds = curT;
                stepRc.ozzAnimationEnabled = useOzz;
                rig->setControls(stepRc);
                if (f == 0u) {
                    rig->resetAnimationHistory();
                    const int resetVal = static_cast<int>(idx * 2u + static_cast<size_t>(pass) + 1u);
                    if (auto* sim = g.findNode("SimGuides")) { sim->properties["resetSerial"] = resetVal; }
                    if (auto* res = g.findNode("Resolve")) { res->properties["resetSerial"] = resetVal; }
                    if (auto* fc = g.findNode("FringeComposite")) { fc->properties["resetSerial"] = resetVal; }
                    g.markDirty();
                }
                const bool readback = (f == kWarmFrames - 1u);
                if (!preview.render(g, kWidth, kHeight, "FinalBlit.color", readback)) {
                    spdlog::error("[M51OzzBench] {} pass={} failed: {}", shot.name, pass, preview.lastLog());
                    return 1;
                }
                std::vector<RenderGraphExecutionStats> stats;
                if (preview.collectCompletedGpuExecutionStats().transform([&](auto v) { stats = std::move(v); }) && !stats.empty()) {
                    lastGpuMs = stats.back().gpuMilliseconds;
                }
            }

            const std::string suffix = useOzz ? "_Ozz.ppm" : "_Legacy.ppm";
            writeRgba8Ppm(outDir / (std::string(shot.name) + suffix), preview.pixels(), kWidth, kHeight);
            if (useOzz) {
                pixelsOzz = preview.pixels();
                gpuMsOzz = lastGpuMs;
            } else {
                pixelsLegacy = preview.pixels();
                gpuMsLegacy = lastGpuMs;
            }
        }

        double mad = 0.0;
        const double psnrDb = computeRgbPsnrAndMad(pixelsLegacy, pixelsOzz, mad);
        abShotsJson.push_back({
            {"shot", shot.name},
            {"desc", shot.desc},
            {"timeSec", shot.targetTimeSec},
            {"psnrDb", psnrDb},
            {"meanAbsDiffRgb", mad},
            {"gpuMsLegacy", gpuMsLegacy},
            {"gpuMsOzz", gpuMsOzz},
        });
        spdlog::info(
            "[M51OzzBench][A/B] {:24s} | PSNR={:.2f} dB | MAD={:.3f}/255 | GPU ozz={:.2f}ms legacy={:.2f}ms",
            shot.name, psnrDb, mad, gpuMsOzz, gpuMsLegacy);
    }

    const CharacterRigStatus finalSt = rig->status();
    const double compRatioPct = (finalSt.ozzTotalSourceBytes > 0u)
        ? (100.0 * static_cast<double>(finalSt.ozzTotalCompressedBytes) / static_cast<double>(finalSt.ozzTotalSourceBytes))
        : 100.0;
    const double avgOzzUs = benchCases.empty() ? 0.0 : (sumOzzUs / static_cast<double>(benchCases.size()));
    const double avgLegacyUs = benchCases.empty() ? 0.0 : (sumLegacyUs / static_cast<double>(benchCases.size()));
    const double avgSpeedup = (sumOzzUs > 1e-6) ? (sumLegacyUs / sumOzzUs) : 1.0;
    const nlohmann::json fullReport = {
        {"ozzStatus", {
            {"compiledIn", finalSt.ozzCompiledIn},
            {"active", finalSt.ozzActive},
            {"jointCount", finalSt.ozzJointCount},
            {"soaJointCount", finalSt.ozzSoaJointCount},
            {"cachedClipCount", finalSt.ozzCachedClipCount},
            {"diskCacheHitCount", finalSt.ozzDiskCacheHitCount},
            {"bakedClipCount", finalSt.ozzBakedClipCount},
            {"nativeOzzClipCount", finalSt.ozzNativeOzzClipCount},
            {"totalSourceBytes", finalSt.ozzTotalSourceBytes},
            {"totalCompressedBytes", finalSt.ozzTotalCompressedBytes},
            {"compressedSizePct", compRatioPct},
        }},
        {"summary", {
            {"avgOzzUs", avgOzzUs},
            {"avgLegacyUs", avgLegacyUs},
            {"avgSpeedupRatio", avgSpeedup},
            {"worstBonePosDiffMm", worstPosMmAll},
            {"worstBoneRotDiffDeg", worstRotDegAll},
        }},
        {"cpuBenchmark", cpuBenchJson},
        {"visualAB", abShotsJson},
    };
    std::ofstream repOut(outDir / "report.json", std::ios::trunc);
    repOut << fullReport.dump(2) << "\n";
    spdlog::info(
        "[M51OzzBench] Done -> {} | avg ozz={:.2f}us vs legacy={:.2f}us ({:.2f}x) | worst 260-bone diff={:.4f}mm / {:.4f}deg | archive={:.1f} KiB ({:.1f}% of raw)",
        outDir.string(),
        avgOzzUs,
        avgLegacyUs,
        avgSpeedup,
        worstPosMmAll,
        worstRotDegAll,
        static_cast<double>(finalSt.ozzTotalCompressedBytes) / 1024.0,
        compRatioPct);
    return 0;
}

int runM52OzzLayersAndIkShowcaseCapture(
    const std::string& sampleId,
    const std::string& explicitScenePath,
    const std::string& hdriOverride,
    const metallic::render::CharacterRigRuntimeControls& baseRigControls,
    const metallic::render::StudioLightingControls& studioLighting,
    const std::filesystem::path& outDir,
    const DLSSSROverrides& dlssOverrides)
{
    using namespace metallic;
    using namespace metallic::render;

    std::string log;
    RenderSampleLoadResult sample;
    if (!loadBuiltInRenderSample(sampleId, sample, log)) {
        spdlog::error("[M52OzzShowcase] Failed to load sample '{}': {}", sampleId, log);
        return 1;
    }
    if (!explicitScenePath.empty() && !setRenderSampleScenePath(sample, explicitScenePath, log)) {
        spdlog::error("[M52OzzShowcase] Failed to override scene '{}': {}", explicitScenePath, log);
        return 1;
    }

    const std::filesystem::path resolvedScene = resolveProjectPath(sample.desc.scenePath);
    scene::SceneDocument document;
    if (!document.load(resolvedScene)) {
        spdlog::error("[M52OzzShowcase] Failed to load scene: {}", resolvedScene.string());
        return 1;
    }
    if (!hdriOverride.empty()) {
        auto env = document.environment();
        env.path = resolveProjectPath(hdriOverride);
        env.enabled = true;
        document.setEnvironment(env);
    }

    const auto taskInit = task::initializeTaskSystem({});
    if (!taskInit) { return 1; }
    struct TaskGuard { ~TaskGuard() { task::shutdownTaskSystem(); } } taskGuard;
    if (!SDL_Init(SDL_INIT_VIDEO)) { return 1; }
    struct SDLGuard { ~SDLGuard() { SDL_Quit(); } } sdlGuard;

    constexpr uint32_t kWidth = 1920u;
    constexpr uint32_t kHeight = 1080u;
    constexpr uint32_t kWarmFrames = 16u;
    constexpr float kDt = 1.0f / 60.0f;

    CharacterRigRuntimeControls initRig = baseRigControls;
    initRig.enabled = true;
    initRig.ozzAnimationEnabled = true;
    initRig.ozzTwoBoneIkEnabled = true;
    initRig.ozzAimIkEnabled = true;
    initRig.posePreset = CharacterPosePreset::AnimationStateMachine;
    initRig.animTargetState = CharacterAnimStateId::Walk;
    initRig.animTimelinePreset = CharacterAnimTimelinePreset::Off;
    initRig.facialAnimationEnabled = true;
    initRig.rigLogicEnabled = true;
    initRig.dynamicWrinklesEnabled = true;
    initRig.eyeOpticsEnabled = true;
    initRig.tearLineWetnessEnabled = true;
    initRig.cheekBlushEnabled = true;
    initRig.smpPhysicsEnabled = true;
    initRig.softBodyEnabled = true;
    initRig.fixedTimeSeconds = 1.45f;
    initRig.clipPlaying = false;

    RenderGraphPreviewRenderer preview;
    if (!preview.subsystemHost()->configure<EnvironmentLightingSubsystem>(
            {.initialDecodeTimeoutMilliseconds = 15000}, log)) {
        spdlog::error("[M52OzzShowcase] Configure EnvironmentLightingSubsystem failed: {}", log);
        return 1;
    }
    if (!preview.subsystemHost()->configure<CharacterRigSubsystem>(
            {.initialControls = initRig}, log)) {
        spdlog::error("[M52OzzShowcase] Configure CharacterRigSubsystem failed: {}", log);
        return 1;
    }
    if (!preview.initialize(false, true, false, false, {}, sample.desc.requiresStreamline)) {
        spdlog::error("[M52OzzShowcase] Preview init failed: {}", preview.lastLog());
        return 1;
    }
    preview.bindRuntimeScene(&document);
    preview.setEnvironment(document.environment());
    preview.setLighting(document.lighting());

    float liftY = 0.0f;
    if (!document.sources().empty()) {
        const float ty = document.sources().front().mountMatrix.a13;
        if (std::isfinite(ty) && ty > 0.0f && ty <= 0.35f) {
            liftY = ty;
        }
    }

    StudioLightingControls effectiveLight = studioLighting;
    if (effectiveLight.isDefaultUnmodified()) {
        effectiveLight.preset = StudioLightingPreset::DualRimWarmCool;
        effectiveLight.rigAzimuthOffsetDeg = 22.0f;
    }
    {
        scene::LightingSettings evalLighting;
        scene::EnvironmentSettings evalEnv;
        evaluateStudioLightingPreset(effectiveLight, document.lighting(), document.environment(), liftY, evalLighting, evalEnv);
        preview.setLighting(evalLighting);
        preview.setEnvironment(evalEnv);
    }

    // Bootstrap 1 frame to initialize skeleton, ozz masks, animations & DNA
    {
        CharacterCameraControls bootCamCtrl{};
        bootCamCtrl.activePreset = CharacterCameraPreset::FullBodyFront;
        bootCamCtrl.focalLengthMm = 50.0f;
        const nlohmann::json bootCam = evaluateCharacterCameraPreset(bootCamCtrl, liftY, true);
        RenderView bootView;
        (void)bootView.setCameraProperties(bootCam);
        (void)bootView.setRenderResolution(kWidth, kHeight);
        bootView.setAdaptiveResolution(false);
        preview.bindRenderView(&bootView);
        RenderGraph bootG = sample.graph;
        if (auto* vb = bootG.findNode("VBuffer")) { vb->properties["camera"] = bootCam; }
        if (auto* st = bootG.findNode("Strands")) { st->properties["camera"] = bootCam; }
        if (auto* as = bootG.findNode("SceneAS")) { as->properties["camera"] = bootCam; }
        bootG.markDirty();
        if (!preview.render(bootG, kWidth, kHeight, "FinalBlit.color", false)) {
            spdlog::error("[M52OzzShowcase] Bootstrap frame failed: {}", preview.lastLog());
            return 1;
        }
    }

    auto* rig = preview.subsystemHost()->get<CharacterRigSubsystem>();
    if (!rig || !rig->hasActiveRig() || !rig->isOzzAnimationActive()) {
        spdlog::error("[M52OzzShowcase] CharacterRigSubsystem or ozz-animation backend unavailable.");
        return 1;
    }

    std::error_code mkEc;
    std::filesystem::create_directories(outDir, mkEc);

    auto computeRgbPsnrAndMad = [](const std::vector<uint32_t>& a, const std::vector<uint32_t>& b, double& outMad) -> double {
        const size_t n = std::min(a.size(), b.size());
        if (n == 0u) { outMad = 0.0; return 99.0; }
        double mseSum = 0.0;
        double madSum = 0.0;
        for (size_t i = 0u; i < n; ++i) {
            const uint32_t pa = a[i];
            const uint32_t pb = b[i];
            for (int shift = 0; shift <= 16; shift += 8) {
                const double ca = static_cast<double>((pa >> shift) & 0xFFu);
                const double cb = static_cast<double>((pb >> shift) & 0xFFu);
                const double diff = std::abs(ca - cb);
                mseSum += diff * diff;
                madSum += diff;
            }
        }
        const double denom = static_cast<double>(n) * 3.0;
        const double mse = mseSum / denom;
        outMad = madSum / denom;
        if (mse <= 1e-12) { return 99.0; }
        return 10.0 * std::log10((255.0 * 255.0) / mse);
    };

    struct M52Shot {
        const char* name;
        const char* desc;
        CharacterPosePreset posePreset;
        CharacterAnimStateId animState;
        CharacterAnimTimelinePreset timelinePreset;
        float targetTimeSec;
        CharacterOzzPartialMask partialMask;
        const char* partialClip;
        float partialWeight;
        float partialSpeed;
        bool additiveEnabled;
        const char* additiveClip;
        float additiveWeight;
        CharacterOzzPartialMask additiveMask;
        HighHeelPostureMode heelMode;
        float proceduralHeelM;
        float legSoften;
        bool headGazeEnabled;
        CharacterFacialPerformancePreset facialPerf;
        CharacterCameraPreset camPreset;
        float focalMm;
        float orbitAzimuthDeg;
        float orbitElevationDeg;
        float distanceScale;
        float targetHeightOffsetM;
    };

    const std::vector<M52Shot> shots = {
        {
            "01_Base_Walk_Only",
            "Baseline Walk Stride (No Partial/Additive Layer — Natural Arm Swing)",
            CharacterPosePreset::AnimationStateMachine, CharacterAnimStateId::Walk, CharacterAnimTimelinePreset::Off,
            1.45f,
            CharacterOzzPartialMask::Off, "Ashe_Wave", 0.0f, 1.0f,
            false, "Runway_Idle", 0.0f, CharacterOzzPartialMask::UpperBody,
            HighHeelPostureMode::Auto, 0.0f, 0.97f,
            true, CharacterFacialPerformancePreset::Off,
            CharacterCameraPreset::FullBodyFront, 50.0f, 14.0f, 2.0f, 1.04f, 0.02f,
        },
        {
            "02_Walk_Plus_RightArmWave",
            "Walk Lower Body + Left Arm Swing + RightArmWave Mask (Ashe_Wave @ 1.0)",
            CharacterPosePreset::AnimationStateMachine, CharacterAnimStateId::Walk, CharacterAnimTimelinePreset::Off,
            1.45f,
            CharacterOzzPartialMask::RightArmWave, "Ashe_Wave", 1.0f, 1.0f,
            false, "Runway_Idle", 0.0f, CharacterOzzPartialMask::UpperBody,
            HighHeelPostureMode::Auto, 0.0f, 0.97f,
            true, CharacterFacialPerformancePreset::Off,
            CharacterCameraPreset::FullBodyFront, 50.0f, 14.0f, 2.0f, 1.04f, 0.02f,
        },
        {
            "03_Walk_Plus_UpperBodyWave",
            "Walk Lower Body + Feathered UpperBody Mask (Ashe_Wave @ 1.0)",
            CharacterPosePreset::AnimationStateMachine, CharacterAnimStateId::Walk, CharacterAnimTimelinePreset::Off,
            1.45f,
            CharacterOzzPartialMask::UpperBody, "Ashe_Wave", 1.0f, 1.0f,
            false, "Runway_Idle", 0.0f, CharacterOzzPartialMask::UpperBody,
            HighHeelPostureMode::Auto, 0.0f, 0.97f,
            true, CharacterFacialPerformancePreset::Off,
            CharacterCameraPreset::FullBodyFront, 50.0f, 14.0f, 2.0f, 1.04f, 0.02f,
        },
        {
            "04_Walk_RightArmWave_Bust85",
            "85mm Bust: Walk + RightArmWave + IKAimJob Gaze + M4.5C Greeting Speech",
            CharacterPosePreset::AnimationStateMachine, CharacterAnimStateId::Walk, CharacterAnimTimelinePreset::Off,
            1.45f,
            CharacterOzzPartialMask::RightArmWave, "Ashe_Wave", 1.0f, 1.0f,
            false, "Runway_Idle", 0.0f, CharacterOzzPartialMask::UpperBody,
            HighHeelPostureMode::Auto, 0.0f, 0.97f,
            true, CharacterFacialPerformancePreset::SoftGreeting,
            CharacterCameraPreset::UpperBodyBust, 85.0f, 10.0f, 2.0f, 0.96f, 0.02f,
        },
        {
            "05_Walk_Plus_AdditiveLayer",
            "Walk + True AdditiveAnimationBuilder Delta (Runway_Idle.additive.ozz @ 0.90)",
            CharacterPosePreset::AnimationStateMachine, CharacterAnimStateId::Walk, CharacterAnimTimelinePreset::Off,
            1.45f,
            CharacterOzzPartialMask::Off, "Ashe_Wave", 0.0f, 1.0f,
            true, "Runway_Idle", 0.90f, CharacterOzzPartialMask::UpperBody,
            HighHeelPostureMode::Auto, 0.0f, 0.97f,
            true, CharacterFacialPerformancePreset::Off,
            CharacterCameraPreset::FullBodyFront, 50.0f, 14.0f, 2.0f, 1.04f, 0.02f,
        },
        {
            "06_HighHeel_IKTwoBone_Soften",
            "ozz::IKTwoBoneJob (soften=0.97) on RelaxedStudio + 8.5cm Procedural Heel",
            CharacterPosePreset::RelaxedStudio, CharacterAnimStateId::Idle, CharacterAnimTimelinePreset::Off,
            0.0f,
            CharacterOzzPartialMask::Off, "Ashe_Wave", 0.0f, 1.0f,
            false, "Runway_Idle", 0.0f, CharacterOzzPartialMask::UpperBody,
            HighHeelPostureMode::ProceduralAnklePose, 0.085f, 0.97f,
            true, CharacterFacialPerformancePreset::Off,
            CharacterCameraPreset::FullBodyFront, 50.0f, 34.0f, 2.0f, 1.00f, 0.00f,
        },
        {
            "07_IKAimJob_HipPose34_Gaze",
            "ozz::IKAimJob Child-to-Parent (Head->Neck->Spine2) on +65d Yaw Hip Pose + Wink",
            CharacterPosePreset::AnimationStateMachine, CharacterAnimStateId::Pose, CharacterAnimTimelinePreset::RunwayShowcase,
            7.55f,
            CharacterOzzPartialMask::Off, "Ashe_Wave", 0.0f, 1.0f,
            false, "Runway_Idle", 0.0f, CharacterOzzPartialMask::UpperBody,
            HighHeelPostureMode::Auto, 0.0f, 0.97f,
            true, CharacterFacialPerformancePreset::RunwayCoPerformance,
            CharacterCameraPreset::UpperBodyBust, 85.0f, 8.0f, 2.0f, 0.88f, 0.05f,
        },
        {
            "08_FullM52_CoPerf_Hero",
            "Full-Stack M5.2 Hero: Walk + RightArmWave + Additive + IK2B + IKAim + Speech",
            CharacterPosePreset::AnimationStateMachine, CharacterAnimStateId::Walk, CharacterAnimTimelinePreset::Off,
            1.45f,
            CharacterOzzPartialMask::RightArmWave, "Ashe_Wave", 1.0f, 1.0f,
            true, "Runway_Idle", 0.70f, CharacterOzzPartialMask::UpperBody,
            HighHeelPostureMode::Auto, 0.0f, 0.97f,
            true, CharacterFacialPerformancePreset::SoftGreeting,
            CharacterCameraPreset::FullBodyFront, 50.0f, -14.0f, 2.0f, 1.02f, 0.02f,
        },
    };

    std::vector<uint32_t> baseWalkPixels;
    nlohmann::json shotsJson = nlohmann::json::array();

    for (size_t idx = 0u; idx < shots.size(); ++idx) {
        const auto& shot = shots[idx];
        CharacterRigRuntimeControls rc = baseRigControls;
        rc.enabled = true;
        rc.posePreset = shot.posePreset;
        rc.animTargetState = shot.animState;
        rc.animTimelinePreset = shot.timelinePreset;
        rc.animTimelineLoop = true;
        rc.animApplyTurnRootYaw = true;
        rc.animTimelineSyncExpressions = false;
        rc.ozzAnimationEnabled = true;
        rc.ozzPartialMask = shot.partialMask;
        rc.ozzPartialClipName = shot.partialClip;
        rc.ozzPartialWeight = shot.partialWeight;
        rc.ozzPartialPlaybackSpeed = shot.partialSpeed;
        rc.ozzPartialLoop = true;
        rc.ozzAdditiveLayerEnabled = shot.additiveEnabled;
        rc.ozzAdditiveClipName = shot.additiveClip;
        rc.ozzAdditiveWeight = shot.additiveWeight;
        rc.ozzAdditiveMask = shot.additiveMask;
        rc.ozzAdditivePlaybackSpeed = 1.0f;
        rc.ozzTwoBoneIkEnabled = true;
        rc.ozzLegIkSoften = shot.legSoften;
        rc.ozzAimIkEnabled = true;
        rc.highHeelMode = shot.heelMode;
        rc.proceduralHeelHeightMeters = shot.proceduralHeelM;
        rc.legIkEnabled = true;
        rc.clipFloorContactIk = true;
        rc.clipAdditiveBreathing = true;
        rc.breathingEnabled = true;
        rc.idleMicroMotionEnabled = false;
        rc.clipPlaying = false;
        rc.facialAnimationEnabled = true;
        rc.rigLogicEnabled = true;
        rc.dynamicWrinklesEnabled = true;
        rc.eyeOpticsEnabled = true;
        rc.tearLineWetnessEnabled = true;
        rc.cheekBlushEnabled = true;
        rc.autoBlinkEnabled = false;
        rc.eyeMicroSaccadesEnabled = false;
        rc.eyeGazeMode = CharacterEyeGazeMode::LookAtCamera;
        rc.headGazeFollowEnabled = shot.headGazeEnabled;
        rc.headGazeFollowWeight = 0.72f;
        rc.headGazeSmoothingSec = 0.0f;
        rc.facialPerformancePreset = shot.facialPerf;
        rc.facialPerformanceSyncBodyTimeline = (shot.timelinePreset != CharacterAnimTimelinePreset::Off);
        rc.facialPerformanceSpeechEnabled = true;
        rc.facialPerformanceHeadGazeAccents = true;
        rc.facialPerformancePlaying = false;
        rc.facialPerformanceIntensity = 1.0f;
        rc.facialPerformanceSpeechIntensity = 0.85f;
        rc.smpPhysicsEnabled = true;
        rc.smpWindStrength = 0.35f;
        rc.softBodyEnabled = true;
        rc.fixedTimeSeconds = shot.targetTimeSec;
        rig->setControls(rc);
        rig->resetFacialMorphWeights();
        rig->resetRigLogicGuiControls();
        if (shot.posePreset == CharacterPosePreset::AnimationStateMachine) {
            if (shot.timelinePreset != CharacterAnimTimelinePreset::Off) {
                rig->setAnimTimelinePreset(shot.timelinePreset, true, true);
            } else {
                rig->setAnimTimelinePreset(CharacterAnimTimelinePreset::Off, true, true);
                rig->resetAnimStateMachineHeading();
                (void)rig->requestAnimState(shot.animState, 0.0f, true);
            }
        }
        rig->setFacialPerformancePreset(shot.facialPerf, true);
        if (shot.facialPerf == CharacterFacialPerformancePreset::Off) {
            rig->applyFacialExpressionPreset(CharacterFacialExpressionPreset::SoftSmile);
        }

        const float shotLiftY = liftY + (shot.heelMode == HighHeelPostureMode::ProceduralAnklePose ? shot.proceduralHeelM : 0.0f);
        CharacterCameraControls camCtrl{};
        camCtrl.activePreset = shot.camPreset;
        camCtrl.focalLengthMm = shot.focalMm;
        camCtrl.orbitAzimuthOffsetDeg = shot.orbitAzimuthDeg;
        camCtrl.orbitElevationOffsetDeg = shot.orbitElevationDeg;
        camCtrl.distanceScale = shot.distanceScale;
        camCtrl.targetHeightOffsetM = shot.targetHeightOffsetM;
        const nlohmann::json cam = evaluateCharacterCameraPreset(camCtrl, shotLiftY, true);
        if (cam.contains("eye") && cam["eye"].is_array() && cam["eye"].size() == 3u) {
            rig->setGazeCameraWorldPos(float3(
                cam["eye"][0].get<float>(),
                cam["eye"][1].get<float>(),
                cam["eye"][2].get<float>()));
        }

        RenderView view;
        if (!view.setCameraProperties(cam) || !view.setRenderResolution(kWidth, kHeight)) {
            spdlog::error("[M52OzzShowcase] Failed to configure RenderView for {}", shot.name);
            return 1;
        }
        view.setAdaptiveResolution(false);
        preview.bindRenderView(&view);

        RenderGraph g = sample.graph;
        if (auto* vb = g.findNode("VBuffer")) {
            vb->properties["camera"] = cam;
            vb->properties["temporalJitter"] = true;
        }
        if (auto* st = g.findNode("Strands")) {
            st->properties["camera"] = cam;
            st->properties["rasterMode"] = "meshShader";
            st->properties["temporalJitter"] = true;
        }
        if (auto* as = g.findNode("SceneAS")) {
            as->properties["camera"] = cam;
        }
        applyDlssSrOverrides(g, dlssOverrides);
        g.markDirty();

        const float startT = std::max(0.0f, shot.targetTimeSec - static_cast<float>(kWarmFrames - 1u) * kDt);
        double lastGpuMs = 0.0;
        for (uint32_t f = 0u; f < kWarmFrames; ++f) {
            const float curT = (f + 1u == kWarmFrames)
                ? shot.targetTimeSec
                : (startT + static_cast<float>(f) * kDt);
            CharacterRigRuntimeControls stepRc = rig->controls();
            stepRc.fixedTimeSeconds = curT;
            rig->setControls(stepRc);
            if (f == 0u) {
                rig->resetAnimationHistory();
                const int resetVal = static_cast<int>(idx + 1u);
                if (auto* sim = g.findNode("SimGuides")) { sim->properties["resetSerial"] = resetVal; }
                if (auto* res = g.findNode("Resolve")) { res->properties["resetSerial"] = resetVal; }
                if (auto* fc = g.findNode("FringeComposite")) { fc->properties["resetSerial"] = resetVal; }
                g.markDirty();
            }
            const bool readback = (f == kWarmFrames - 1u);
            if (!preview.render(g, kWidth, kHeight, "FinalBlit.color", readback)) {
                spdlog::error("[M52OzzShowcase] {} render failed: {}", shot.name, preview.lastLog());
                return 1;
            }
            std::vector<RenderGraphExecutionStats> stats;
            if (preview.collectCompletedGpuExecutionStats().transform([&](auto v) { stats = std::move(v); }) && !stats.empty()) {
                lastGpuMs = stats.back().gpuMilliseconds;
            }
        }

        writeRgba8Ppm(outDir / (std::string(shot.name) + ".ppm"), preview.pixels(), kWidth, kHeight);
        if (idx == 0u) {
            baseWalkPixels = preview.pixels();
        }
        double diffVsBasePsnr = 99.0;
        double diffVsBaseMad = 0.0;
        const bool sameCamAsBase = (idx == 1u || idx == 2u || idx == 4u);
        if (sameCamAsBase && !baseWalkPixels.empty()) {
            diffVsBasePsnr = computeRgbPsnrAndMad(baseWalkPixels, preview.pixels(), diffVsBaseMad);
        }

        const CharacterRigStatus st = rig->status();
        shotsJson.push_back({
            {"shot", shot.name},
            {"desc", shot.desc},
            {"timeSec", shot.targetTimeSec},
            {"ozzActive", st.ozzActive},
            {"ozzPartialActive", st.ozzPartialLayerActive},
            {"ozzPartialMask", characterOzzPartialMaskName(st.ozzPartialMask)},
            {"ozzPartialClip", st.ozzPartialClipLabel},
            {"ozzPartialMaskedJoints", st.ozzPartialMaskedJointCount},
            {"ozzAdditiveActive", st.ozzAdditiveLayerActive},
            {"ozzAdditiveClip", st.ozzAdditiveClipLabel},
            {"ozzAdditiveClipCount", st.ozzAdditiveClipCount},
            {"ozzTwoBoneIkActive", st.ozzTwoBoneIkActive},
            {"ozzLeftLegReached", st.ozzLeftLegIkReached},
            {"ozzRightLegReached", st.ozzRightLegIkReached},
            {"ozzAimIkActive", st.ozzAimIkActive},
            {"ozzAimReached", st.ozzAimIkReached},
            {"headGazeYawDeg", st.liveHeadGazeYawDeg},
            {"headGazePitchDeg", st.liveHeadGazePitchDeg},
            {"headGazeRollDeg", st.liveHeadGazeRollDeg},
            {"minFootY", st.lastMinFootY},
            {"animEvalUs", st.lastAnimEvalMicroseconds},
            {"gpuMs", lastGpuMs},
            {"diffVsBaseWalkPsnrDb", sameCamAsBase ? diffVsBasePsnr : -1.0},
            {"diffVsBaseWalkMad", sameCamAsBase ? diffVsBaseMad : -1.0},
        });
        spdlog::info(
            "[M52OzzShowcase] {:28s} | Partial={}({}j) Add={} | IK2B={}(L:{} R:{}) IKAim={}({}) | Gaze=({:+.1f},{:+.1f})d | eval={:.1f}us GPU={:.2f}ms{}",
            shot.name,
            st.ozzPartialLayerActive ? characterOzzPartialMaskName(st.ozzPartialMask) : "off",
            st.ozzPartialLayerActive ? st.ozzPartialMaskedJointCount : 0u,
            st.ozzAdditiveLayerActive ? st.ozzAdditiveClipLabel.c_str() : "off",
            st.ozzTwoBoneIkActive ? "on" : "off",
            st.ozzLeftLegIkReached ? "ok" : "-",
            st.ozzRightLegIkReached ? "ok" : "-",
            st.ozzAimIkActive ? "on" : "off",
            st.ozzAimIkReached ? "ok" : "-",
            st.liveHeadGazeYawDeg,
            st.liveHeadGazePitchDeg,
            st.lastAnimEvalMicroseconds,
            lastGpuMs,
            sameCamAsBase
                ? (" | vsBase MAD=" + std::to_string(diffVsBaseMad).substr(0, 5) + " PSNR=" + std::to_string(diffVsBasePsnr).substr(0, 5) + "dB")
                : std::string{});
    }

    const CharacterRigStatus finalSt = rig->status();
    const nlohmann::json fullReport = {
        {"ozzStatus", {
            {"compiledIn", finalSt.ozzCompiledIn},
            {"active", finalSt.ozzActive},
            {"jointCount", finalSt.ozzJointCount},
            {"soaJointCount", finalSt.ozzSoaJointCount},
            {"cachedClipCount", finalSt.ozzCachedClipCount},
            {"additiveClipCount", finalSt.ozzAdditiveClipCount},
            {"totalCompressedBytes", finalSt.ozzTotalCompressedBytes},
        }},
        {"shots", shotsJson},
    };
    std::ofstream repOut(outDir / "report.json", std::ios::trunc);
    repOut << fullReport.dump(2) << "\n";
    spdlog::info("[M52OzzShowcase] Completed 8 shots -> {} (cached={} clips, additive={} clips)",
        outDir.string(), finalSt.ozzCachedClipCount, finalSt.ozzAdditiveClipCount);
    return 0;
}

int runM53PrebakeOzzClipsOnly(
    const std::filesystem::path& scenePath,
    bool includeAdditive,
    bool forceRebuild,
    const std::filesystem::path& reportJsonPath)
{
    using namespace metallic;
    using namespace metallic::render;

    if (!CharacterOzzRuntime::isCompiledIn()) {
        spdlog::error("[M53PreBake] ozz-animation support is not compiled in.");
        return 1;
    }

    // Locate sibling .mcrig.json -> .mcchar.json purely on CPU (zero Vulkan/SDL startup!)
    const std::filesystem::path sceneDir = scenePath.parent_path();
    const std::string fn = scenePath.filename().string();
    constexpr std::string_view kSceneExt = ".metallic_scene.json";
    const std::string stem = (fn.size() > kSceneExt.size() && fn.ends_with(kSceneExt))
        ? fn.substr(0u, fn.size() - kSceneExt.size())
        : scenePath.stem().string();
    std::filesystem::path rigPath = sceneDir / (stem + ".mcrig.json");
    std::error_code ec;
    if (!std::filesystem::is_regular_file(rigPath, ec)) {
        spdlog::error("[M53PreBake] Rig manifest not found: {}", rigPath.string());
        return 1;
    }

    nlohmann::json rigJson;
    {
        std::ifstream f(rigPath);
        if (!f.good()) { spdlog::error("[M53PreBake] Failed to open {}", rigPath.string()); return 1; }
        f >> rigJson;
    }
    const std::string mcRel = rigJson.value("mcchar", std::string{});
    const std::filesystem::path mcPath = std::filesystem::path(mcRel).is_absolute()
        ? std::filesystem::path(mcRel)
        : (rigPath.parent_path() / mcRel);
    if (!std::filesystem::is_regular_file(mcPath, ec)) {
        spdlog::error("[M53PreBake] Character base manifest not found: {}", mcPath.string());
        return 1;
    }

    nlohmann::json mcJson;
    {
        std::ifstream f(mcPath);
        if (!f.good()) { spdlog::error("[M53PreBake] Failed to open {}", mcPath.string()); return 1; }
        f >> mcJson;
    }

    const auto& skelJson = mcJson.at("skeleton");
    const uint32_t xpmsseCount = skelJson.at("boneCount").get<uint32_t>();
    std::vector<CharacterOzzBoneDesc> baseBones(xpmsseCount);
    for (const auto& jb : skelJson.at("bones")) {
        const uint32_t idx = jb.at("index").get<uint32_t>();
        if (idx >= xpmsseCount) { continue; }
        CharacterOzzBoneDesc& bd = baseBones[idx];
        bd.index = idx;
        bd.parent = jb.value("parent", -1);
        bd.name = jb.value("name", std::string{});
        float4x4 restLocal = float4x4::Identity();
        if (jb.contains("restLocalMatrix") && jb["restLocalMatrix"].is_array() && jb["restLocalMatrix"].size() == 16u) {
            float v[16];
            for (int k = 0; k < 16; ++k) { v[k] = jb["restLocalMatrix"][k].get<float>(); }
            restLocal = float4x4(
                v[0],  v[1],  v[2],  v[3],
                v[4],  v[5],  v[6],  v[7],
                v[8],  v[9],  v[10], v[11],
                v[12], v[13], v[14], v[15]);
        }
        bd.restTrs = animDecomposeMat4(restLocal);
    }

    const std::filesystem::path mcDir = mcPath.parent_path();
    const std::string charName = mcJson.value("name", rigPath.stem().string());
    const std::filesystem::path skelOzzPath = mcDir / (charName + std::string(kCharacterOzzSkeletonExtension));
    const std::filesystem::path animDir = mcDir / "Animations";

    const auto t0 = std::chrono::steady_clock::now();
    CharacterOzzRuntime ozz;
    std::string skelErr;
    if (!ozz.buildSkeleton(baseBones, skelOzzPath, &skelErr)) {
        spdlog::error("[M53PreBake] Failed to build ozz skeleton: {}", skelErr);
        return 1;
    }

    const auto clips = discoverCharacterAnimationClips(animDir);
    uint32_t totalClips = 0u, baseHit = 0u, baseNew = 0u, addHit = 0u, addNew = 0u, failed = 0u;
    uint64_t totalSrcBytes = 0u, totalBaseBytes = 0u, totalAddBytes = 0u;
    nlohmann::json clipsJson = nlohmann::json::array();

    for (const auto& dc : clips) {
        if (dc.isNativeOzz) { continue; }
        ++totalClips;
        std::string err;
        auto loaded = CharacterAnimationClip::loadFromFile(dc.filePath, &err);
        if (!loaded || !loaded->valid()) {
            spdlog::warn("[M53PreBake] Skip invalid clip '{}': {}", dc.name, err);
            ++failed;
            continue;
        }
        auto baseRes = ozz.ensureClipFromMcAnim(*loaded, baseBones, &err, forceRebuild);
        if (!baseRes) {
            spdlog::warn("[M53PreBake] Base bake failed '{}': {}", dc.name, err);
            ++failed;
            continue;
        }
        uint64_t srcB = 0u, baseB = 0u, addB = 0u;
        bool bHit = false, aHit = false;
        if (const auto* bs = ozz.clipStats(*baseRes)) {
            srcB = bs->sourceBytes;
            baseB = bs->ozzBytes;
            bHit = bs->loadedFromDiskCache;
            totalSrcBytes += srcB;
            totalBaseBytes += baseB;
            if (bHit) { ++baseHit; } else { ++baseNew; }
        }
        if (includeAdditive) {
            auto addRes = ozz.ensureAdditiveClipFromMcAnim(*loaded, baseBones, &err, forceRebuild);
            if (!addRes) {
                spdlog::warn("[M53PreBake] Additive bake failed '{}': {}", dc.name, err);
                ++failed;
                continue;
            }
            if (const auto* as = ozz.clipStats(*addRes)) {
                addB = as->ozzBytes;
                aHit = as->loadedFromDiskCache;
                totalAddBytes += addB;
                if (aHit) { ++addHit; } else { ++addNew; }
            }
        }
        clipsJson.push_back({
            {"name", dc.name},
            {"label", dc.label},
            {"category", dc.category},
            {"durationSec", loaded->durationSeconds},
            {"sourceBytes", srcB},
            {"baseOzzBytes", baseB},
            {"additiveOzzBytes", addB},
            {"baseRatioPct", srcB > 0u ? (100.0 * double(baseB) / double(srcB)) : 0.0},
            {"additiveRatioPct", srcB > 0u ? (100.0 * double(addB) / double(srcB)) : 0.0},
            {"baseCacheHit", bHit},
            {"additiveCacheHit", aHit},
        });
    }

    const float elapsedMs = std::chrono::duration<float, std::milli>(
        std::chrono::steady_clock::now() - t0).count();
    const double basePct = (totalSrcBytes > 0u) ? (100.0 * double(totalBaseBytes) / double(totalSrcBytes)) : 0.0;
    const double addPct  = (totalSrcBytes > 0u) ? (100.0 * double(totalAddBytes) / double(totalSrcBytes)) : 0.0;

    spdlog::info(
        "[M53PreBake] Done in {:.1f}ms | {} clips (failed={}) | Source={:.1f} KiB -> Base .ozz={:.1f} KiB ({:.1f}%, {} hit/{} new) | Additive .additive.ozz={:.1f} KiB ({:.1f}%, {} hit/{} new)",
        elapsedMs, totalClips, failed,
        double(totalSrcBytes) / 1024.0,
        double(totalBaseBytes) / 1024.0, basePct, baseHit, baseNew,
        double(totalAddBytes) / 1024.0, addPct, addHit, addNew);

    if (!reportJsonPath.empty()) {
        std::filesystem::create_directories(reportJsonPath.parent_path(), ec);
        nlohmann::json rep = {
            {"skeletonOzzPath", skelOzzPath.generic_string()},
            {"animationsDir", animDir.generic_string()},
            {"jointCount", ozz.jointCount()},
            {"soaJointCount", ozz.soaJointCount()},
            {"includeAdditive", includeAdditive},
            {"forceRebuild", forceRebuild},
            {"totalClips", totalClips},
            {"failedCount", failed},
            {"baseCacheHits", baseHit},
            {"baseNewlyBaked", baseNew},
            {"additiveCacheHits", addHit},
            {"additiveNewlyBaked", addNew},
            {"totalSourceBytes", totalSrcBytes},
            {"totalBaseOzzBytes", totalBaseBytes},
            {"totalAdditiveOzzBytes", totalAddBytes},
            {"baseCompressedPct", basePct},
            {"additiveCompressedPct", addPct},
            {"elapsedMs", elapsedMs},
            {"clips", clipsJson},
        };
        std::ofstream out(reportJsonPath, std::ios::trunc);
        out << rep.dump(2) << "\n";
    }
    return (failed == 0u) ? 0 : 1;
}

int runM53FootLockAndGaitShowcaseCapture(
    const std::string& sampleId,
    const std::string& explicitScenePath,
    const std::string& hdriOverride,
    const metallic::render::CharacterRigRuntimeControls& baseRigControls,
    const metallic::render::StudioLightingControls& studioLighting,
    const std::filesystem::path& outDir,
    const DLSSSROverrides& dlssOverrides)
{
    using namespace metallic;
    using namespace metallic::render;

    std::string log;
    RenderSampleLoadResult sample;
    if (!loadBuiltInRenderSample(sampleId, sample, log)) {
        spdlog::error("[M53GaitShowcase] Failed to load sample '{}': {}", sampleId, log);
        return 1;
    }
    if (!explicitScenePath.empty() && !setRenderSampleScenePath(sample, explicitScenePath, log)) {
        spdlog::error("[M53GaitShowcase] Failed to override scene '{}': {}", explicitScenePath, log);
        return 1;
    }

    const std::filesystem::path resolvedScene = resolveProjectPath(sample.desc.scenePath);
    scene::SceneDocument document;
    if (!document.load(resolvedScene)) {
        spdlog::error("[M53GaitShowcase] Failed to load scene: {}", resolvedScene.string());
        return 1;
    }
    if (!hdriOverride.empty()) {
        auto env = document.environment();
        env.path = resolveProjectPath(hdriOverride);
        env.enabled = true;
        document.setEnvironment(env);
    }

    const auto taskInit = task::initializeTaskSystem({});
    if (!taskInit) { return 1; }
    struct TaskGuard { ~TaskGuard() { task::shutdownTaskSystem(); } } taskGuard;
    if (!SDL_Init(SDL_INIT_VIDEO)) { return 1; }
    struct SDLGuard { ~SDLGuard() { SDL_Quit(); } } sdlGuard;

    constexpr uint32_t kWidth = 1920u;
    constexpr uint32_t kHeight = 1080u;
    constexpr uint32_t kWarmFrames = 24u; // 0.40s stepping so Foot-Lock hysteresis & pelvis drop settle naturally
    constexpr float kDt = 1.0f / 60.0f;

    CharacterRigRuntimeControls initRig = baseRigControls;
    initRig.enabled = true;
    initRig.ozzAnimationEnabled = true;
    initRig.ozzTwoBoneIkEnabled = true;
    initRig.ozzAimIkEnabled = true;
    initRig.ozzFootLockEnabled = true;
    initRig.ozzFootAnkleAlignEnabled = true;
    initRig.posePreset = CharacterPosePreset::AnimationStateMachine;
    initRig.animTargetState = CharacterAnimStateId::Walk;
    initRig.animTimelinePreset = CharacterAnimTimelinePreset::Off;
    initRig.facialAnimationEnabled = true;
    initRig.rigLogicEnabled = true;
    initRig.dynamicWrinklesEnabled = true;
    initRig.eyeOpticsEnabled = true;
    initRig.tearLineWetnessEnabled = true;
    initRig.cheekBlushEnabled = true;
    initRig.smpPhysicsEnabled = true;
    initRig.softBodyEnabled = true;
    initRig.fixedTimeSeconds = 0.0f;
    initRig.clipPlaying = false;

    RenderGraphPreviewRenderer preview;
    if (!preview.subsystemHost()->configure<EnvironmentLightingSubsystem>(
            {.initialDecodeTimeoutMilliseconds = 15000}, log)) {
        spdlog::error("[M53GaitShowcase] Configure EnvironmentLightingSubsystem failed: {}", log);
        return 1;
    }
    if (!preview.subsystemHost()->configure<CharacterRigSubsystem>(
            {.initialControls = initRig}, log)) {
        spdlog::error("[M53GaitShowcase] Configure CharacterRigSubsystem failed: {}", log);
        return 1;
    }
    if (!preview.initialize(false, true, false, false, {}, sample.desc.requiresStreamline)) {
        spdlog::error("[M53GaitShowcase] Preview init failed: {}", preview.lastLog());
        return 1;
    }
    preview.bindRuntimeScene(&document);
    preview.setEnvironment(document.environment());
    preview.setLighting(document.lighting());

    float liftY = 0.0f;
    if (!document.sources().empty()) {
        const float ty = document.sources().front().mountMatrix.a13;
        if (std::isfinite(ty) && ty > 0.0f && ty <= 0.35f) {
            liftY = ty;
        }
    }

    StudioLightingControls effectiveLight = studioLighting;
    if (effectiveLight.isDefaultUnmodified()) {
        effectiveLight.preset = StudioLightingPreset::DualRimWarmCool;
        effectiveLight.rigAzimuthOffsetDeg = 22.0f;
    }
    {
        scene::LightingSettings evalLighting;
        scene::EnvironmentSettings evalEnv;
        evaluateStudioLightingPreset(effectiveLight, document.lighting(), document.environment(), liftY, evalLighting, evalEnv);
        preview.setLighting(evalLighting);
        preview.setEnvironment(evalEnv);
    }

    // Bootstrap 1 frame to initialize skeleton, ozz masks, animations & DNA
    {
        CharacterCameraControls bootCamCtrl{};
        bootCamCtrl.activePreset = CharacterCameraPreset::FullBodyFront;
        bootCamCtrl.focalLengthMm = 50.0f;
        const nlohmann::json bootCam = evaluateCharacterCameraPreset(bootCamCtrl, liftY, true);
        RenderView bootView;
        (void)bootView.setCameraProperties(bootCam);
        (void)bootView.setRenderResolution(kWidth, kHeight);
        bootView.setAdaptiveResolution(false);
        preview.bindRenderView(&bootView);
        RenderGraph bootG = sample.graph;
        if (auto* vb = bootG.findNode("VBuffer")) { vb->properties["camera"] = bootCam; }
        if (auto* st = bootG.findNode("Strands")) { st->properties["camera"] = bootCam; }
        if (auto* as = bootG.findNode("SceneAS")) { as->properties["camera"] = bootCam; }
        bootG.markDirty();
        if (!preview.render(bootG, kWidth, kHeight, "FinalBlit.color", false)) {
            spdlog::error("[M53GaitShowcase] Bootstrap frame failed: {}", preview.lastLog());
            return 1;
        }
    }

    auto* rig = preview.subsystemHost()->get<CharacterRigSubsystem>();
    if (!rig || !rig->hasActiveRig() || !rig->isOzzAnimationActive()) {
        spdlog::error("[M53GaitShowcase] CharacterRigSubsystem or ozz-animation backend unavailable.");
        return 1;
    }

    std::error_code mkEc;
    std::filesystem::create_directories(outDir, mkEc);

    // Part 1: Batch Pre-Bake All Discovered .mcanim.bin -> .ozz + .additive.ozz
    const auto prebakeSum = rig->prebakeAllDiscoveredOzzClips(/*includeAdditive=*/true, /*forceRebuild=*/false);
    nlohmann::json prebakeJson = {
        {"totalClips", prebakeSum.totalClips},
        {"baseCacheHits", prebakeSum.baseCacheHits},
        {"baseNewlyBaked", prebakeSum.baseNewlyBaked},
        {"additiveCacheHits", prebakeSum.additiveCacheHits},
        {"additiveNewlyBaked", prebakeSum.additiveNewlyBaked},
        {"failedCount", prebakeSum.failedCount},
        {"totalSourceBytes", prebakeSum.totalSourceBytes},
        {"totalBaseOzzBytes", prebakeSum.totalBaseOzzBytes},
        {"totalAdditiveOzzBytes", prebakeSum.totalAdditiveOzzBytes},
        {"baseCompressedPct", prebakeSum.totalSourceBytes > 0u ? (100.0 * double(prebakeSum.totalBaseOzzBytes) / double(prebakeSum.totalSourceBytes)) : 0.0},
        {"additiveCompressedPct", prebakeSum.totalSourceBytes > 0u ? (100.0 * double(prebakeSum.totalAdditiveOzzBytes) / double(prebakeSum.totalSourceBytes)) : 0.0},
        {"elapsedMs", prebakeSum.elapsedMs},
    };

    // Part 2: 4-Case 60Hz Quantitative Gait-Grounding & Foot-Sliding A/B Regression Audit
    const auto auditCases = rig->runM53GaitGroundingAudit();
    nlohmann::json auditJson = nlohmann::json::array();
    for (const auto& ac : auditCases) {
        nlohmann::json trace = nlohmann::json::array();
        for (const auto& fr : ac.frames) {
            trace.push_back({
                {"t", fr.timeSec},
                {"offFootY", fr.offMinFootY},
                {"onFootY", fr.onMinFootY},
                {"offToeY", fr.offMinToeY},
                {"onToeY", fr.onMinToeY},
                {"offAnklePenMm", fr.offAnklePenMm},
                {"onAnklePenMm", fr.onAnklePenMm},
                {"offToePenMm", fr.offToePenMm},
                {"onToePenMm", fr.onToePenMm},
                {"offSlideMm", fr.offPivotSlideMm},
                {"onSlideMm", fr.onPivotSlideMm},
                {"lockL", fr.leftLockWeight},
                {"lockR", fr.rightLockWeight},
                {"pelvisDropMm", fr.pelvisDropMm},
            });
        }
        auditJson.push_back({
            {"label", ac.label},
            {"frameCount", ac.frameCount},
            {"durationSec", ac.durationSec},
            {"offMaxAnklePenMm", ac.offMaxAnklePenMm},
            {"onMaxAnklePenMm", ac.onMaxAnklePenMm},
            {"offMaxToePenMm", ac.offMaxToePenMm},
            {"onMaxToePenMm", ac.onMaxToePenMm},
            {"offMeanStanceRollDeg", ac.offMeanStanceRollDeg},
            {"onMeanStanceRollDeg", ac.onMeanStanceRollDeg},
            {"offTotalPivotSlideMm", ac.offTotalPivotSlideMm},
            {"onTotalPivotSlideMm", ac.onTotalPivotSlideMm},
            {"offMaxPivotSlideMps", ac.offMaxPivotSlideMps},
            {"onMaxPivotSlideMps", ac.onMaxPivotSlideMps},
            {"onMaxPelvisDropMm", ac.onMaxPelvisDropMm},
            {"onMeanLockDutyPct", ac.onMeanLockDutyPct},
            {"offMeanEvalUs", ac.offMeanEvalUs},
            {"onMeanEvalUs", ac.onMeanEvalUs},
            {"frames", std::move(trace)},
        });
    }

    // Part 3: 8 Full 1920x1080 RTX 5070 Ti Visual Verification Plates
    struct M53Shot {
        const char* name;
        const char* desc;
        CharacterAnimStateId animState;
        CharacterAnimTimelinePreset timelinePreset;
        float targetTimeSec;
        bool footLockEnabled;
        bool ankleAlignEnabled;
        CharacterOzzPartialMask partialMask;
        bool additiveEnabled;
        CharacterFacialPerformancePreset facialPerf;
        CharacterCameraPreset camPreset;
        float focalMm;
        float orbitAzimuthDeg;
        float orbitElevationDeg;
        float distanceScale;
        float targetHeightOffsetM;
    };

    const std::vector<M53Shot> shots = {
        {
            "01_Walk_Stance_FloorLock_OFF",
            "Walk Mid-Stance Baseline (Foot-Lock & Ankle-Align OFF)",
            CharacterAnimStateId::Walk, CharacterAnimTimelinePreset::Off, 0.52f,
            false, false, CharacterOzzPartialMask::Off, false, CharacterFacialPerformancePreset::Off,
            CharacterCameraPreset::FullBodyFront, 50.0f, 32.0f, -4.0f, 0.92f, -0.14f,
        },
        {
            "02_Walk_Stance_FloorLock_ON",
            "Walk Mid-Stance (M5.3 Foot-Lock + Ankle Floor Alignment ON)",
            CharacterAnimStateId::Walk, CharacterAnimTimelinePreset::Off, 0.52f,
            true, true, CharacterOzzPartialMask::Off, false, CharacterFacialPerformancePreset::Off,
            CharacterCameraPreset::FullBodyFront, 50.0f, 32.0f, -4.0f, 0.92f, -0.14f,
        },
        {
            "03_Run_Strike_FloorLock_ON",
            "Goetia_MageRun Heel-Strike (IKTwoBoneJob Soften + Foot-Lock + Toe Guard)",
            CharacterAnimStateId::Run, CharacterAnimTimelinePreset::Off, 0.38f,
            true, true, CharacterOzzPartialMask::Off, false, CharacterFacialPerformancePreset::Off,
            CharacterCameraPreset::FullBodyFront, 50.0f, 38.0f, -2.0f, 0.98f, -0.06f,
        },
        {
            "04_TurnLeft90_Pivot_OFF",
            "Turn_Left90 Mid-Turn +45d Root Yaw (Foot-Lock OFF Baseline)",
            CharacterAnimStateId::TurnLeft, CharacterAnimTimelinePreset::Off, 0.85f,
            false, false, CharacterOzzPartialMask::Off, false, CharacterFacialPerformancePreset::Off,
            CharacterCameraPreset::FullBodyFront, 50.0f, 18.0f, -3.0f, 0.96f, -0.10f,
        },
        {
            "05_TurnLeft90_Pivot_ON",
            "Turn_Left90 Mid-Turn +45d Root Yaw (M5.3 Pivot XZ Foot-Lock ON)",
            CharacterAnimStateId::TurnLeft, CharacterAnimTimelinePreset::Off, 0.85f,
            true, true, CharacterOzzPartialMask::Off, false, CharacterFacialPerformancePreset::Off,
            CharacterCameraPreset::FullBodyFront, 50.0f, 18.0f, -3.0f, 0.96f, -0.10f,
        },
        {
            "06_Transition_WalkToTurn_Lock_ON",
            "RunwayShowcase Live C2 Dual-Clip Blend Walk->TurnLeft (t=5.32s Foot-Lock ON)",
            CharacterAnimStateId::Walk, CharacterAnimTimelinePreset::RunwayShowcase, 5.32f,
            true, true, CharacterOzzPartialMask::Off, false, CharacterFacialPerformancePreset::RunwayCoPerformance,
            CharacterCameraPreset::FullBodyFront, 50.0f, 20.0f, -2.0f, 0.98f, -0.06f,
        },
        {
            "07_BootsCloseUp_AnkleAlign_ON",
            "Macro 85mm Boots/Ankles/Toes Grounding Close-Up (Ankle Roll + Toe Guard ON)",
            CharacterAnimStateId::Walk, CharacterAnimTimelinePreset::Off, 0.52f,
            true, true, CharacterOzzPartialMask::Off, false, CharacterFacialPerformancePreset::Off,
            CharacterCameraPreset::FullBodyFront, 85.0f, 40.0f, -8.0f, 0.56f, -0.42f,
        },
        {
            "08_FullM53_WalkWave_Grounded_Hero",
            "Full-Stack M5.3 Hero: Walk + RightArmWave + Additive + FootLock + AnkleAlign + IKAim",
            CharacterAnimStateId::Walk, CharacterAnimTimelinePreset::Off, 1.45f,
            true, true, CharacterOzzPartialMask::RightArmWave, true, CharacterFacialPerformancePreset::SoftGreeting,
            CharacterCameraPreset::FullBodyFront, 50.0f, -16.0f, 1.0f, 1.02f, 0.00f,
        },
    };

    nlohmann::json shotsJson = nlohmann::json::array();
    for (size_t idx = 0u; idx < shots.size(); ++idx) {
        const auto& shot = shots[idx];
        CharacterRigRuntimeControls rc = baseRigControls;
        rc.enabled = true;
        rc.posePreset = CharacterPosePreset::AnimationStateMachine;
        rc.animTargetState = shot.animState;
        rc.animTimelinePreset = shot.timelinePreset;
        rc.animTimelineLoop = true;
        rc.animApplyTurnRootYaw = true;
        rc.animTimelineSyncExpressions = false;
        rc.ozzAnimationEnabled = true;
        rc.ozzPartialMask = shot.partialMask;
        rc.ozzPartialClipName = "Ashe_Wave";
        rc.ozzPartialWeight = (shot.partialMask != CharacterOzzPartialMask::Off) ? 1.0f : 0.0f;
        rc.ozzPartialPlaybackSpeed = 1.0f;
        rc.ozzPartialLoop = true;
        rc.ozzAdditiveLayerEnabled = shot.additiveEnabled;
        rc.ozzAdditiveClipName = "Runway_Idle";
        rc.ozzAdditiveWeight = shot.additiveEnabled ? 0.70f : 0.0f;
        rc.ozzAdditiveMask = CharacterOzzPartialMask::UpperBody;
        rc.ozzAdditivePlaybackSpeed = 1.0f;
        rc.ozzTwoBoneIkEnabled = true;
        rc.ozzLegIkSoften = 0.97f;
        rc.ozzAimIkEnabled = true;
        rc.ozzFootLockEnabled = shot.footLockEnabled;
        rc.ozzFootLockWeight = 1.0f;
        rc.ozzFootAnkleAlignEnabled = shot.ankleAlignEnabled;
        rc.ozzFootAnkleAlignStrength = 0.88f;
        rc.ozzFootPelvisDropMaxM = 0.035f;
        rc.legIkEnabled = true;
        rc.clipFloorContactIk = true;
        rc.clipAdditiveBreathing = true;
        rc.breathingEnabled = true;
        rc.idleMicroMotionEnabled = false;
        rc.clipPlaying = false;
        rc.facialAnimationEnabled = true;
        rc.rigLogicEnabled = true;
        rc.dynamicWrinklesEnabled = true;
        rc.eyeOpticsEnabled = true;
        rc.tearLineWetnessEnabled = true;
        rc.cheekBlushEnabled = true;
        rc.autoBlinkEnabled = false;
        rc.eyeMicroSaccadesEnabled = false;
        rc.eyeGazeMode = CharacterEyeGazeMode::LookAtCamera;
        rc.headGazeFollowEnabled = true;
        rc.headGazeFollowWeight = 0.72f;
        rc.headGazeSmoothingSec = 0.0f;
        rc.facialPerformancePreset = shot.facialPerf;
        rc.facialPerformanceSyncBodyTimeline = (shot.timelinePreset != CharacterAnimTimelinePreset::Off);
        rc.facialPerformanceSpeechEnabled = true;
        rc.facialPerformanceHeadGazeAccents = true;
        rc.facialPerformancePlaying = false;
        rc.facialPerformanceIntensity = 1.0f;
        rc.facialPerformanceSpeechIntensity = 0.85f;
        rc.smpPhysicsEnabled = true;
        rc.smpWindStrength = 0.35f;
        rc.softBodyEnabled = true;
        rc.fixedTimeSeconds = shot.targetTimeSec;
        rig->setControls(rc);
        rig->resetFacialMorphWeights();
        rig->resetRigLogicGuiControls();
        if (shot.timelinePreset != CharacterAnimTimelinePreset::Off) {
            rig->setAnimTimelinePreset(shot.timelinePreset, true, true);
        } else {
            rig->setAnimTimelinePreset(CharacterAnimTimelinePreset::Off, true, true);
            rig->resetAnimStateMachineHeading();
            (void)rig->requestAnimState(shot.animState, 0.0f, true);
        }
        rig->setFacialPerformancePreset(shot.facialPerf, true);
        if (shot.facialPerf == CharacterFacialPerformancePreset::Off) {
            rig->applyFacialExpressionPreset(CharacterFacialExpressionPreset::SoftSmile);
        }

        CharacterCameraControls camCtrl{};
        camCtrl.activePreset = shot.camPreset;
        camCtrl.focalLengthMm = shot.focalMm;
        camCtrl.orbitAzimuthOffsetDeg = shot.orbitAzimuthDeg;
        camCtrl.orbitElevationOffsetDeg = shot.orbitElevationDeg;
        camCtrl.distanceScale = shot.distanceScale;
        camCtrl.targetHeightOffsetM = shot.targetHeightOffsetM;
        const nlohmann::json cam = evaluateCharacterCameraPreset(camCtrl, liftY, true);
        if (cam.contains("eye") && cam["eye"].is_array() && cam["eye"].size() == 3u) {
            rig->setGazeCameraWorldPos(float3(
                cam["eye"][0].get<float>(),
                cam["eye"][1].get<float>(),
                cam["eye"][2].get<float>()));
        }

        RenderView view;
        if (!view.setCameraProperties(cam) || !view.setRenderResolution(kWidth, kHeight)) {
            spdlog::error("[M53GaitShowcase] Failed to configure RenderView for {}", shot.name);
            return 1;
        }
        view.setAdaptiveResolution(false);
        preview.bindRenderView(&view);

        RenderGraph g = sample.graph;
        if (auto* vb = g.findNode("VBuffer")) { vb->properties["camera"] = cam; vb->properties["temporalJitter"] = true; }
        if (auto* st = g.findNode("Strands")) { st->properties["camera"] = cam; st->properties["rasterMode"] = "meshShader"; st->properties["temporalJitter"] = true; }
        if (auto* as = g.findNode("SceneAS")) { as->properties["camera"] = cam; }
        applyDlssSrOverrides(g, dlssOverrides);
        g.markDirty();

        const float startT = std::max(0.0f, shot.targetTimeSec - static_cast<float>(kWarmFrames - 1u) * kDt);
        double lastGpuMs = 0.0;
        for (uint32_t f = 0u; f < kWarmFrames; ++f) {
            const float curT = (f + 1u == kWarmFrames)
                ? shot.targetTimeSec
                : (startT + static_cast<float>(f) * kDt);
            CharacterRigRuntimeControls stepRc = rig->controls();
            stepRc.fixedTimeSeconds = curT;
            rig->setControls(stepRc);
            if (f == 0u) {
                rig->resetAnimationHistory();
                const int resetVal = static_cast<int>(idx + 1u);
                if (auto* sim = g.findNode("SimGuides")) { sim->properties["resetSerial"] = resetVal; }
                if (auto* res = g.findNode("Resolve")) { res->properties["resetSerial"] = resetVal; }
                if (auto* fc = g.findNode("FringeComposite")) { fc->properties["resetSerial"] = resetVal; }
                g.markDirty();
            }
            const bool readback = (f == kWarmFrames - 1u);
            if (!preview.render(g, kWidth, kHeight, "FinalBlit.color", readback)) {
                spdlog::error("[M53GaitShowcase] {} render failed: {}", shot.name, preview.lastLog());
                return 1;
            }
            std::vector<RenderGraphExecutionStats> stats;
            if (preview.collectCompletedGpuExecutionStats().transform([&](auto v) { stats = std::move(v); }) && !stats.empty()) {
                lastGpuMs = stats.back().gpuMilliseconds;
            }
        }

        writeRgba8Ppm(outDir / (std::string(shot.name) + ".ppm"), preview.pixels(), kWidth, kHeight);
        const CharacterRigStatus st = rig->status();
        shotsJson.push_back({
            {"shot", shot.name},
            {"desc", shot.desc},
            {"timeSec", shot.targetTimeSec},
            {"footLockEnabled", shot.footLockEnabled},
            {"ankleAlignEnabled", shot.ankleAlignEnabled},
            {"ozzFootLockActive", st.ozzFootLockActive},
            {"leftLockW", st.ozzLeftFootLockWeight},
            {"rightLockW", st.ozzRightFootLockWeight},
            {"leftGroundW", st.ozzLeftFootGroundWeight},
            {"rightGroundW", st.ozzRightFootGroundWeight},
            {"pelvisDropMm", st.ozzPelvisDropMeters * 1000.0f},
            {"leftSlideMm", st.ozzLeftFootSlideMm},
            {"rightSlideMm", st.ozzRightFootSlideMm},
            {"minFootY", st.lastMinFootY},
            {"minToeY", st.ozzMinToeY},
            {"animEvalUs", st.lastAnimEvalMicroseconds},
            {"gpuMs", lastGpuMs},
        });
        spdlog::info(
            "[M53GaitShowcase] {:32s} | Lock L:{:.0f}% R:{:.0f}% | Ground L:{:.0f}% R:{:.0f}% | Drop={:.1f}mm | minFootY={:.4f} minToeY={:.4f} | eval={:.1f}us GPU={:.2f}ms",
            shot.name,
            st.ozzLeftFootLockWeight * 100.0f, st.ozzRightFootLockWeight * 100.0f,
            st.ozzLeftFootGroundWeight * 100.0f, st.ozzRightFootGroundWeight * 100.0f,
            st.ozzPelvisDropMeters * 1000.0f,
            st.lastMinFootY, st.ozzMinToeY,
            st.lastAnimEvalMicroseconds, lastGpuMs);
    }

    const nlohmann::json fullReport = {
        {"prebake", prebakeJson},
        {"gaitAudit", auditJson},
        {"shots", shotsJson},
    };
    std::ofstream repOut(outDir / "report.json", std::ios::trunc);
    repOut << fullReport.dump(2) << "\n";
    spdlog::info("[M53GaitShowcase] Completed 24-clip pre-bake + 4x 60Hz A/B gait audits + 8 shots -> {}", outDir.string());
    return 0;
}

// ============================================================================
// M5.4A World Root Motion, Walk/Run 100% World XZ Foot-Locking, Runway/Circle
// Path Choreography & Damped Follow-Camera Verification Suite (RTX 5070 Ti)
// ============================================================================
int runM54RootMotionShowcaseCapture(
    const std::string& sampleId,
    const std::string& explicitScenePath,
    const std::string& hdriOverride,
    const metallic::render::CharacterRigRuntimeControls& baseRigControls,
    const metallic::render::StudioLightingControls& studioLightingControls,
    const std::string& outDirStr,
    const DLSSSROverrides& dlssOverrides)
{
    using namespace metallic;
    using namespace metallic::render;

    std::string log;
    RenderSampleLoadResult sample;
    if (!loadBuiltInRenderSample(sampleId, sample, log)) {
        spdlog::error("[M54RootMotion] Failed to load sample '{}': {}", sampleId, log);
        return 1;
    }
    if (!explicitScenePath.empty() && !setRenderSampleScenePath(sample, explicitScenePath, log)) {
        spdlog::error("[M54RootMotion] Failed to override scene '{}': {}", explicitScenePath, log);
        return 1;
    }

    const std::filesystem::path resolvedScene = resolveProjectPath(sample.desc.scenePath);
    scene::SceneDocument document;
    if (!document.load(resolvedScene)) {
        spdlog::error("[M54RootMotion] Failed to load scene: {}", resolvedScene.string());
        return 1;
    }
    if (!hdriOverride.empty()) {
        auto env = document.environment();
        env.path = resolveProjectPath(hdriOverride);
        env.enabled = true;
        document.setEnvironment(env);
    }

    const auto taskInit = task::initializeTaskSystem({});
    if (!taskInit) { return 1; }
    struct TaskGuard { ~TaskGuard() { task::shutdownTaskSystem(); } } taskGuard;
    if (!SDL_Init(SDL_INIT_VIDEO)) { return 1; }
    struct SDLGuard { ~SDLGuard() { SDL_Quit(); } } sdlGuard;

    const std::filesystem::path outDir = resolveProjectPath(outDirStr);
    std::error_code ec;
    std::filesystem::create_directories(outDir, ec);

    constexpr uint32_t kWidth = 1920u;
    constexpr uint32_t kHeight = 1080u;
    constexpr float kDt = 1.0f / 60.0f;
    constexpr uint32_t kWarmFrames = 24u;

    CharacterRigRuntimeControls initRig = baseRigControls;
    initRig.enabled = true;
    initRig.posePreset = CharacterPosePreset::AnimationStateMachine;
    initRig.animTargetState = CharacterAnimStateId::Walk;
    initRig.animTimelinePreset = CharacterAnimTimelinePreset::Off;
    initRig.ozzAnimationEnabled = true;
    initRig.ozzTwoBoneIkEnabled = true;
    initRig.ozzAimIkEnabled = true;
    initRig.ozzFootLockEnabled = true;
    initRig.ozzFootAnkleAlignEnabled = true;
    initRig.rootMotionMode = CharacterRootMotionMode::InPlace;
    initRig.facialAnimationEnabled = true;
    initRig.rigLogicEnabled = true;
    initRig.dynamicWrinklesEnabled = true;
    initRig.eyeOpticsEnabled = true;
    initRig.tearLineWetnessEnabled = true;
    initRig.cheekBlushEnabled = true;
    initRig.smpPhysicsEnabled = true;
    initRig.softBodyEnabled = true;
    initRig.fixedTimeSeconds = 0.0f;
    initRig.clipPlaying = false;

    RenderGraphPreviewRenderer preview;
    if (!preview.subsystemHost()->configure<EnvironmentLightingSubsystem>(
            {.initialDecodeTimeoutMilliseconds = 15000}, log)) {
        spdlog::error("[M54RootMotion] Configure EnvironmentLightingSubsystem failed: {}", log);
        return 1;
    }
    if (!preview.subsystemHost()->configure<CharacterRigSubsystem>(
            {.initialControls = initRig}, log)) {
        spdlog::error("[M54RootMotion] Configure CharacterRigSubsystem failed: {}", log);
        return 1;
    }
    if (!preview.initialize(false, true, false, false, {}, sample.desc.requiresStreamline)) {
        spdlog::error("[M54RootMotion] Preview init failed: {}", preview.lastLog());
        return 1;
    }
    preview.bindRuntimeScene(&document);
    preview.setEnvironment(document.environment());
    preview.setLighting(document.lighting());

    float liftY = 0.0f;
    if (!document.sources().empty()) {
        const float ty = document.sources().front().mountMatrix.a13;
        if (std::isfinite(ty) && ty > 0.0f && ty <= 0.35f) {
            liftY = ty;
        }
    }

    StudioLightingControls effectiveLight = studioLightingControls;
    if (effectiveLight.isDefaultUnmodified()) {
        effectiveLight.preset = StudioLightingPreset::DualRimWarmCool;
        effectiveLight.rigAzimuthOffsetDeg = 22.0f;
    }
    {
        scene::LightingSettings evalLighting;
        scene::EnvironmentSettings evalEnv;
        evaluateStudioLightingPreset(effectiveLight, document.lighting(), document.environment(), liftY, evalLighting, evalEnv);
        preview.setLighting(evalLighting);
        preview.setEnvironment(evalEnv);
    }

    // Warm 1 boot frame so CharacterRigSubsystem loads manifest, skeleton & ozz caches
    {
        CharacterCameraControls bootCamCtrl{};
        bootCamCtrl.activePreset = CharacterCameraPreset::FullBodyFront;
        bootCamCtrl.focalLengthMm = 50.0f;
        const nlohmann::json bootCam = evaluateCharacterCameraPreset(bootCamCtrl, liftY, true);
        RenderView bootView;
        if (!bootView.setCameraProperties(bootCam) || !bootView.setRenderResolution(kWidth, kHeight)) {
            spdlog::error("[M54RootMotion] Failed to configure boot RenderView");
            return 1;
        }
        bootView.setAdaptiveResolution(false);
        preview.bindRenderView(&bootView);
        RenderGraph bootGraph = sample.graph;
        if (auto* vb = bootGraph.findNode("VBuffer")) { vb->properties["camera"] = bootCam; }
        if (auto* st = bootGraph.findNode("Strands")) { st->properties["camera"] = bootCam; st->properties["rasterMode"] = "meshShader"; }
        if (auto* as = bootGraph.findNode("SceneAS")) { as->properties["camera"] = bootCam; }
        applyDlssSrOverrides(bootGraph, dlssOverrides);
        bootGraph.markDirty();
        if (!preview.render(bootGraph, kWidth, kHeight, "FinalBlit.color", /*readback=*/false)) {
            spdlog::error("[M54RootMotion] Boot render failed: {}", preview.lastLog());
            return 1;
        }
    }

    auto* rig = preview.subsystemHost()->get<CharacterRigSubsystem>();
    if (!rig || !rig->hasActiveRig() || !rig->isOzzAnimationActive()) {
        spdlog::error("[M54RootMotion] CharacterRigSubsystem or ozz-animation backend unavailable.");
        return 1;
    }

    // ========================================================================
    // Phase 1: 4-Case 60Hz Quantitative World Root Motion & Foot-Lock Audit
    // ========================================================================
    const auto auditCases = rig->runM54RootMotionAudit();
    nlohmann::json auditJson = nlohmann::json::array();
    for (const auto& c : auditCases) {
        const float slipReductionPct = (c.offTotalStanceSlipMm > 1e-3f)
            ? (100.0f * (1.0f - c.onTotalStanceSlipMm / c.offTotalStanceSlipMm))
            : 0.0f;
        spdlog::info(
            "[M54Audit] {:26s} | Dist={:5.2f}m vMean={:.2f}m/s vMax={:.2f}m/s | X=[{:+.2f},{:+.2f}] Z=[{:+.2f},{:+.2f}] | YawSpan={:5.0f}deg PathErr={:4.1f}mm | Slip: {:.0f}->{:.0f}mm ({:+.1f}%) MaxSlip:{:.2f}->{:.2f}m/s | ToePen={:.2f}mm Drop={:.1f}mm Lock={:.0f}% | SMP={:.1f}mm 3BA={:.1f}mm | {:.1f}us",
            c.label, c.totalDistanceMeters, c.meanSpeedMps, c.maxSpeedMps,
            c.minPosX, c.maxPosX, c.minPosZ, c.maxPosZ,
            c.headingSpanDeg, c.pathRadialErrorMm,
            c.offTotalStanceSlipMm, c.onTotalStanceSlipMm, slipReductionPct,
            c.offMaxStanceSlipMps, c.onMaxStanceSlipMps,
            c.onMaxToePenMm, c.onMaxPelvisDropMm, c.onMeanLockDutyPct,
            c.maxSmpTrailMm, c.maxSoftBodyDispMm, c.onMeanEvalUs);
        nlohmann::json framesArr = nlohmann::json::array();
        // Subsample every 2nd frame (30Hz) for compact rich plotting JSON
        for (size_t fi = 0u; fi < c.frames.size(); fi += 2u) {
            const auto& fr = c.frames[fi];
            framesArr.push_back({
                {"t", fr.timeSec},
                {"x", fr.posX},
                {"z", fr.posZ},
                {"yaw", fr.headingYawDeg},
                {"spd", fr.speedMps},
                {"offSlipMm", fr.offStanceSlipMm},
                {"onSlipMm", fr.onStanceSlipMm},
                {"offToePenMm", fr.offToePenMm},
                {"onToePenMm", fr.onToePenMm},
                {"lLock", fr.leftLockWeight},
                {"rLock", fr.rightLockWeight},
                {"dropMm", fr.pelvisDropMm},
                {"smpMm", fr.smpTrailMm},
                {"softMm", fr.softBodyDispMm},
            });
        }
        auditJson.push_back({
            {"label", c.label},
            {"mode", characterRootMotionModeName(c.mode)},
            {"frameCount", c.frameCount},
            {"durationSec", c.durationSec},
            {"totalDistanceMeters", c.totalDistanceMeters},
            {"meanSpeedMps", c.meanSpeedMps},
            {"maxSpeedMps", c.maxSpeedMps},
            {"minPosX", c.minPosX},
            {"maxPosX", c.maxPosX},
            {"minPosZ", c.minPosZ},
            {"maxPosZ", c.maxPosZ},
            {"headingSpanDeg", c.headingSpanDeg},
            {"pathRadialErrorMm", c.pathRadialErrorMm},
            {"offTotalStanceSlipMm", c.offTotalStanceSlipMm},
            {"onTotalStanceSlipMm", c.onTotalStanceSlipMm},
            {"slipReductionPct", slipReductionPct},
            {"offMaxStanceSlipMps", c.offMaxStanceSlipMps},
            {"onMaxStanceSlipMps", c.onMaxStanceSlipMps},
            {"offMaxToePenMm", c.offMaxToePenMm},
            {"onMaxToePenMm", c.onMaxToePenMm},
            {"onMaxAnklePenMm", c.onMaxAnklePenMm},
            {"onMaxPelvisDropMm", c.onMaxPelvisDropMm},
            {"onMeanLockDutyPct", c.onMeanLockDutyPct},
            {"maxSmpTrailMm", c.maxSmpTrailMm},
            {"maxSoftBodyDispMm", c.maxSoftBodyDispMm},
            {"onMeanEvalUs", c.onMeanEvalUs},
            {"frames", framesArr},
        });
    }

    // ========================================================================
    // Phase 2: 8-Shot RTX 5070 Ti Flagship Verification Suite
    // ========================================================================
    struct M54Shot {
        const char* name;
        const char* desc;
        CharacterRootMotionMode mode;
        CharacterAnimStateId initialState;
        float simDurationSec;
        float runwayLenM;
        float circleRadM;
        float turnHoldSec;
        CharacterOzzPartialMask partialMask;
        CharacterFacialPerformancePreset facialPerf;
        CharacterCameraPreset camPreset;
        float focalMm;
        float orbitAzimuthDeg;
        float orbitElevationDeg;
        float distanceScale;
        float targetHeightOffsetM;
        bool followRoot;
        bool followHeading;
        float followTauSec;
        bool dofEnabled;
        float dofFstop;
        float clipPlaybackSpeed;
    };

    const std::array<M54Shot, 8> shots = {{
        {"01_Runway_Outbound_Walk_FollowCam",
         "RunwayCatwalk Outbound (+Z) | Stride-Matched World Walk + 100% XZ Foot-Lock + Damped Follow-Cam",
         CharacterRootMotionMode::RunwayCatwalk, CharacterAnimStateId::Walk, 1.35f, 3.2f, 1.35f, 1.8f,
         CharacterOzzPartialMask::Off, CharacterFacialPerformancePreset::Off,
         CharacterCameraPreset::FullBodyFront, 50.0f, 22.0f, 3.0f, 1.02f, 0.0f, true, false, 0.22f, false, 2.8f, 1.0f},
        {"02_Runway_FrontMark_Pose_DoF",
         "RunwayCatwalk Front Mark (Z=+1.6m) | Editorial Pose + Live World Eye-AF f/2.2 DoF + RaceMenu Gaze",
         CharacterRootMotionMode::RunwayCatwalk, CharacterAnimStateId::Walk, 2.75f, 3.2f, 1.35f, 1.8f,
         CharacterOzzPartialMask::Off, CharacterFacialPerformancePreset::Off,
         CharacterCameraPreset::UpperBodyBust, 85.0f, -10.0f, 3.0f, 1.12f, 0.06f, true, false, 0.20f, true, 2.2f, 1.0f},
        {"03_Runway_PivotTurn180_Locked",
         "RunwayCatwalk Front Pivot Turn 180 deg | Locked Stance Heel + Centrifugal SMP & Groom Swirl",
         CharacterRootMotionMode::RunwayCatwalk, CharacterAnimStateId::Walk, 4.45f, 3.2f, 1.35f, 1.8f,
         CharacterOzzPartialMask::Off, CharacterFacialPerformancePreset::Off,
         CharacterCameraPreset::FullBodyFront, 50.0f, 16.0f, 3.5f, 1.00f, 0.0f, true, false, 0.22f, false, 2.8f, 1.0f},
        {"04_Runway_ReturnWalk_BackDetail",
         "RunwayCatwalk Return Walk (-Z, Yaw=180) | Zero Frustum/LOD Cull + Moving Groom DOM + SMP Trail",
         CharacterRootMotionMode::RunwayCatwalk, CharacterAnimStateId::Walk, 6.45f, 3.2f, 1.35f, 1.8f,
         CharacterOzzPartialMask::Off, CharacterFacialPerformancePreset::Off,
         CharacterCameraPreset::FullBodyFront, 50.0f, 24.0f, 5.0f, 0.95f, 0.02f, true, false, 0.22f, false, 2.8f, 1.0f},
        {"05_Circle_Patrol_QuarterOrbit_Side",
         "CircularShowcase Walk (R=1.35m CCW) | Curved World Stride + 100% XZ Foot-Lock + Follow-Cam",
         CharacterRootMotionMode::CircularShowcase, CharacterAnimStateId::Walk, 4.60f, 3.2f, 1.35f, 1.8f,
         CharacterOzzPartialMask::Off, CharacterFacialPerformancePreset::Off,
         CharacterCameraPreset::FullBodyFront, 50.0f, 32.0f, 4.0f, 1.02f, 0.0f, true, true, 0.24f, false, 2.8f, 1.0f},
        {"06_Circle_Patrol_Run_Inertia",
         "CircularShowcase Run (R=1.35m CCW, 0.72x Cadence ~2.8m/s) | Airflow SMP Skirt & 3D Groom Trail",
         CharacterRootMotionMode::CircularShowcase, CharacterAnimStateId::Run, 3.60f, 3.2f, 1.35f, 1.8f,
         CharacterOzzPartialMask::Off, CharacterFacialPerformancePreset::Off,
         CharacterCameraPreset::FullBodyFront, 50.0f, 38.0f, 4.5f, 1.06f, 0.0f, true, true, 0.20f, false, 2.8f, 0.72f},
        {"07_FixedStudioCam_WalkPast_FootLock",
         "Fixed World Camera (No Follow) | Stride Past Lens at Z=+1.1m — Crisp Boot Lock & Ankle Alignment",
         CharacterRootMotionMode::FreeLocomotion, CharacterAnimStateId::Walk, 1.05f, 3.2f, 1.35f, 1.8f,
         CharacterOzzPartialMask::Off, CharacterFacialPerformancePreset::Off,
         CharacterCameraPreset::FullBodyFront, 50.0f, 26.0f, -2.5f, 0.72f, -0.44f, false, false, 0.0f, false, 2.8f, 1.0f},
        {"08_Hero_Runway_WalkWave_FollowHeading",
         "Full-Stack M5.4A Hero | Runway Walk + RightArmWave Partial + Facial Perf + Follow-Heading + f/2.8 Eye-AF",
         CharacterRootMotionMode::RunwayCatwalk, CharacterAnimStateId::Walk, 1.55f, 3.2f, 1.35f, 1.8f,
         CharacterOzzPartialMask::RightArmWave, CharacterFacialPerformancePreset::RunwayCoPerformance,
         CharacterCameraPreset::LowAngleRunway, 50.0f, -14.0f, -3.5f, 1.06f, 0.04f, true, true, 0.22f, true, 2.8f, 1.0f},
    }};

    nlohmann::json shotsJson = nlohmann::json::array();
    for (size_t idx = 0u; idx < shots.size(); ++idx) {
        const auto& shot = shots[idx];
        CharacterRigRuntimeControls rc = baseRigControls;
        rc.enabled = true;
        rc.posePreset = CharacterPosePreset::AnimationStateMachine;
        rc.animTimelinePreset = CharacterAnimTimelinePreset::Off;
        rc.animTargetState = shot.initialState;
        rc.animApplyTurnRootYaw = true;
        rc.animTimelineSyncExpressions = true;
        rc.ozzAnimationEnabled = true;
        rc.ozzPartialMask = shot.partialMask;
        rc.ozzPartialClipName = "Ashe_Wave";
        rc.ozzPartialWeight = (shot.partialMask != CharacterOzzPartialMask::Off) ? 1.0f : 0.0f;
        rc.ozzPartialPlaybackSpeed = 1.0f;
        rc.ozzPartialLoop = true;
        rc.ozzAdditiveLayerEnabled = false;
        rc.ozzTwoBoneIkEnabled = true;
        rc.ozzLegIkSoften = 0.97f;
        rc.ozzAimIkEnabled = true;
        rc.ozzFootLockEnabled = true;
        rc.ozzFootLockWeight = 1.0f;
        rc.ozzFootAnkleAlignEnabled = true;
        rc.ozzFootAnkleAlignStrength = 0.88f;
        rc.ozzFootPelvisDropMaxM = 0.035f;
        rc.rootMotionMode = shot.mode;
        rc.rootMotionSpeedScale = 1.0f;
        rc.rootMotionRunwayLengthM = shot.runwayLenM;
        rc.rootMotionCircleRadiusM = shot.circleRadM;
        rc.rootMotionCircleClockwise = false;
        rc.rootMotionTurnHoldSec = shot.turnHoldSec;
        rc.legIkEnabled = true;
        rc.clipFloorContactIk = true;
        rc.clipAdditiveBreathing = true;
        rc.breathingEnabled = true;
        rc.idleMicroMotionEnabled = false;
        rc.clipPlaying = true;
        rc.clipLoop = true;
        rc.clipPlaybackSpeed = shot.clipPlaybackSpeed;
        rc.facialAnimationEnabled = true;
        rc.rigLogicEnabled = true;
        rc.dynamicWrinklesEnabled = true;
        rc.eyeOpticsEnabled = true;
        rc.tearLineWetnessEnabled = true;
        rc.cheekBlushEnabled = true;
        rc.autoBlinkEnabled = false;
        rc.eyeMicroSaccadesEnabled = false;
        rc.eyeGazeMode = CharacterEyeGazeMode::LookAtCamera;
        rc.headGazeFollowEnabled = true;
        rc.headGazeFollowWeight = 0.72f;
        rc.headGazeSmoothingSec = 0.16f;
        rc.facialPerformancePreset = shot.facialPerf;
        rc.facialPerformanceSyncBodyTimeline = false;
        rc.facialPerformanceSpeechEnabled = true;
        rc.facialPerformanceHeadGazeAccents = true;
        rc.facialPerformancePlaying = (shot.facialPerf != CharacterFacialPerformancePreset::Off);
        rc.facialPerformanceIntensity = 1.0f;
        rc.facialPerformanceSpeechIntensity = 0.85f;
        rc.smpPhysicsEnabled = true;
        rc.smpWindStrength = 0.20f; // Gentle ambient studio air + strong locomotion relative airflow!
        rc.softBodyEnabled = true;
        rc.fixedTimeSeconds = -1.0f;
        rc.fixedStepDeltaSeconds = kDt;

        rig->setControls(rc);
        rig->resetAnimationHistory();
        rig->resetRootMotionPose();
        rig->resetFacialMorphWeights();
        rig->resetRigLogicGuiControls();
        rig->setRootMotionMode(shot.mode, /*resetOrigin=*/true);
        (void)rig->requestAnimState(shot.initialState, 0.0f, true);
        rig->setFacialPerformancePreset(shot.facialPerf, /*resetTime=*/true);
        if (shot.facialPerf == CharacterFacialPerformancePreset::Off) {
            rig->applyFacialExpressionPreset(CharacterFacialExpressionPreset::SoftSmile);
        }

        CharacterCameraControls camCtrl{};
        camCtrl.activePreset = shot.camPreset;
        camCtrl.focalLengthMm = shot.focalMm;
        camCtrl.orbitAzimuthOffsetDeg = shot.orbitAzimuthDeg;
        camCtrl.orbitElevationOffsetDeg = shot.orbitElevationDeg;
        camCtrl.distanceScale = shot.distanceScale;
        camCtrl.targetHeightOffsetM = shot.targetHeightOffsetM;
        camCtrl.followCharacterRoot = shot.followRoot;
        camCtrl.followCharacterHeading = shot.followHeading;
        camCtrl.followDampingTauSec = shot.followTauSec;

        const uint32_t totalSimFrames = std::max(kWarmFrames, static_cast<uint32_t>(std::round(shot.simDurationSec / kDt)));
        const uint32_t preStepFrames = totalSimFrames - kWarmFrames;

        float3 smoothedCamRoot(0.0f, 0.0f, 0.0f);
        float smoothedCamYaw = 0.0f;
        bool camInit = false;

        auto updateDampedCameraJson = [&](bool snap) -> nlohmann::json {
            const float3 liveRoot = rig->liveRootWorldOffset();
            const float liveYaw = rig->liveRootWorldHeadingYawDeg();
            if (snap || !camInit || camCtrl.followDampingTauSec <= 1e-4f) {
                smoothedCamRoot = liveRoot;
                smoothedCamYaw = liveYaw;
                camInit = true;
            } else {
                const float alpha = 1.0f - std::exp(-kDt / std::clamp(camCtrl.followDampingTauSec, 0.01f, 1.0f));
                smoothedCamRoot = smoothedCamRoot + (liveRoot - smoothedCamRoot) * alpha;
                const float err = wrapAngleDeg180(liveYaw - smoothedCamYaw);
                smoothedCamYaw = wrapAngleDeg180(smoothedCamYaw + err * alpha);
            }
            const std::array<double, 3> rootOff{
                static_cast<double>(smoothedCamRoot.x),
                static_cast<double>(smoothedCamRoot.y),
                static_cast<double>(smoothedCamRoot.z),
            };
            return evaluateCharacterCameraPreset(camCtrl, liftY, /*isMetricFullBody=*/true, rootOff, static_cast<double>(smoothedCamYaw));
        };

        // Fast-forward deterministic 60Hz CPU root motion, path choreography, Foot-Lock, SMP & SoftBody
        for (uint32_t pf = 0u; pf < preStepFrames; ++pf) {
            const nlohmann::json stepCam = updateDampedCameraJson(pf == 0u);
            if (stepCam.contains("eye") && stepCam["eye"].is_array() && stepCam["eye"].size() == 3u) {
                rig->setGazeCameraWorldPos(float3(
                    stepCam["eye"][0].get<float>(),
                    stepCam["eye"][1].get<float>(),
                    stepCam["eye"][2].get<float>()));
            }
            rig->advanceDeterministicPose(kDt);
        }

        RenderView view;
        if (!view.setRenderResolution(kWidth, kHeight)) {
            spdlog::error("[M54RootMotion] Failed to configure RenderView for {}", shot.name);
            return 1;
        }
        view.setAdaptiveResolution(false);
        preview.bindRenderView(&view);

        RenderGraph g = sample.graph;
        applyDlssSrOverrides(g, dlssOverrides);
        if (auto* dof = g.findNode(kDepthOfFieldGraphNodeName)) {
            dof->properties["enabled"] = shot.dofEnabled;
            dof->properties["fStop"] = shot.dofFstop;
            dof->properties["focalLengthMm"] = shot.focalMm;
            dof->properties["maxBlurRadiusPx"] = 28.0f;
            dof->properties["bokehHighlightBoost"] = 0.35f;
        }

        double lastGpuMs = 0.0;
        float lastEyeAfDistM = 0.0f;
        for (uint32_t f = 0u; f < kWarmFrames; ++f) {
            const nlohmann::json cam = updateDampedCameraJson(f == 0u && preStepFrames == 0u);
            const float3 camEye(
                cam["eye"][0].get<float>(),
                cam["eye"][1].get<float>(),
                cam["eye"][2].get<float>());
            const float3 camCenter(
                cam["center"][0].get<float>(),
                cam["center"][1].get<float>(),
                cam["center"][2].get<float>());
            rig->setGazeCameraWorldPos(camEye);

            (void)view.setCameraProperties(cam);
            if (f == 0u) {
                view.cameraCut();
            }
            if (f == 0u) {
                if (auto* vb = g.findNode("VBuffer")) { vb->properties["camera"] = cam; vb->properties["temporalJitter"] = true; }
                if (auto* st = g.findNode("Strands")) { st->properties["camera"] = cam; st->properties["rasterMode"] = "meshShader"; st->properties["temporalJitter"] = true; }
                if (auto* as = g.findNode("SceneAS")) { as->properties["camera"] = cam; }
            }
            if (shot.dofEnabled) {
                if (auto* dof = g.findNode(kDepthOfFieldGraphNodeName)) {
                    const float3 delta = camCenter - camEye;
                    const float cDist = std::max(length(delta), 0.1f);
                    const float3 fwd = delta * (1.0f / cDist);
                    float focusM = cDist;
                    CharacterEyeAutoFocusResult eyeAf{};
                    if (rig->getLiveEyeAutoFocusWorldPos(&document, camEye, fwd, eyeAf)) {
                        const float3 toEye = eyeAf.anchorWorldPos - camEye;
                        const float viewZ = dot(toEye, fwd);
                        if (std::isfinite(viewZ) && viewZ > 0.1f) {
                            focusM = viewZ;
                        }
                    }
                    lastEyeAfDistM = focusM;
                    if (f == 0u) {
                        dof->properties["focusDistanceM"] = focusM;
                    } else {
                        (void)g.setNodeRuntimeProperty(dof->id, "focusDistanceM", focusM);
                    }
                }
            }
            if (f == 0u) {
                const int resetVal = static_cast<int>(idx + 1u);
                if (auto* sim = g.findNode("SimGuides")) { sim->properties["resetSerial"] = resetVal; }
                if (auto* res = g.findNode("Resolve")) { res->properties["resetSerial"] = resetVal; }
                if (auto* fc = g.findNode("FringeComposite")) { fc->properties["resetSerial"] = resetVal; }
                g.markDirty();
            }
            const bool readback = (f == kWarmFrames - 1u);
            if (!preview.render(g, kWidth, kHeight, "FinalBlit.color", readback)) {
                spdlog::error("[M54RootMotion] {} render failed: {}", shot.name, preview.lastLog());
                return 1;
            }
            std::vector<RenderGraphExecutionStats> stats;
            if (preview.collectCompletedGpuExecutionStats().transform([&](auto v) { stats = std::move(v); }) && !stats.empty()) {
                lastGpuMs = stats.back().gpuMilliseconds;
            }
        }

        writeRgba8Ppm(outDir / (std::string(shot.name) + ".ppm"), preview.pixels(), kWidth, kHeight);
        const CharacterRigStatus st = rig->status();
        shotsJson.push_back({
            {"shot", shot.name},
            {"desc", shot.desc},
            {"mode", characterRootMotionModeName(shot.mode)},
            {"simDurationSec", shot.simDurationSec},
            {"rootPos", {st.rootWorldPosition.x, st.rootWorldPosition.y, st.rootWorldPosition.z}},
            {"rootYawDeg", st.rootWorldHeadingYawDeg},
            {"rootSpeedMps", st.rootWorldSpeedMps},
            {"rootTotalDistM", st.rootTotalDistanceMeters},
            {"pathPhase", st.rootPathPhaseLabel},
            {"leftLockW", st.ozzLeftFootLockWeight},
            {"rightLockW", st.ozzRightFootLockWeight},
            {"pelvisDropMm", st.ozzPelvisDropMeters * 1000.0f},
            {"leftSlideMm", st.ozzLeftFootSlideMm},
            {"rightSlideMm", st.ozzRightFootSlideMm},
            {"minFootY", st.lastMinFootY},
            {"minToeY", st.ozzMinToeY},
            {"smpTrailMm", st.lastSmpHemTrailMm},
            {"softBodyDispMm", st.lastSoftBodyDispMm},
            {"eyeAfFocusM", lastEyeAfDistM},
            {"animEvalUs", st.lastAnimEvalMicroseconds},
            {"gpuMs", lastGpuMs},
        });
        spdlog::info(
            "[M54RootMotion] {:38s} | Pos=({:+.2f},{:+.2f})m Yaw={:+5.0f}deg v={:.2f}m/s Dist={:.2f}m | Lock L:{:.0f}% R:{:.0f}% minToeY={:.4f} | SMP={:.1f}mm 3BA={:.1f}mm | {:.1f}us GPU={:.2f}ms",
            shot.name,
            st.rootWorldPosition.x, st.rootWorldPosition.z,
            st.rootWorldHeadingYawDeg, st.rootWorldSpeedMps, st.rootTotalDistanceMeters,
            st.ozzLeftFootLockWeight * 100.0f, st.ozzRightFootLockWeight * 100.0f,
            st.ozzMinToeY, st.lastSmpHemTrailMm, st.lastSoftBodyDispMm,
            st.lastAnimEvalMicroseconds, lastGpuMs);
    }

    const nlohmann::json fullReport = {
        {"rootMotionAudit", auditJson},
        {"shots", shotsJson},
    };
    std::ofstream repOut(outDir / "report.json", std::ios::trunc);
    repOut << fullReport.dump(2) << "\n";
    spdlog::info("[M54RootMotion] Completed 4x 60Hz Root Motion/Foot-Lock audits + 8 RTX 5070 Ti shots -> {}", outDir.string());
    return 0;
}

// ============================================================================
// M5.4B Slope / Stairs Terrain Adaptation, Pelvis Drop & 3D Ankle Alignment
// Verification Suite (RTX 5070 Ti)
// ============================================================================
int runM54BTerrainShowcaseCapture(
    const std::string& sampleId,
    const std::string& explicitScenePath,
    const std::string& hdriOverride,
    const metallic::render::CharacterRigRuntimeControls& baseRigControls,
    const metallic::render::StudioLightingControls& studioLightingControls,
    const std::string& outDirStr,
    const DLSSSROverrides& dlssOverrides)
{
    using namespace metallic;
    using namespace metallic::render;

    std::string log;
    RenderSampleLoadResult sample;
    if (!loadBuiltInRenderSample(sampleId, sample, log)) {
        spdlog::error("[M54BTerrain] Failed to load sample '{}': {}", sampleId, log);
        return 1;
    }
    if (!explicitScenePath.empty() && !setRenderSampleScenePath(sample, explicitScenePath, log)) {
        spdlog::error("[M54BTerrain] Failed to override scene '{}': {}", explicitScenePath, log);
        return 1;
    }

    const std::filesystem::path resolvedScene = resolveProjectPath(sample.desc.scenePath);
    scene::SceneDocument document;
    if (!document.load(resolvedScene)) {
        spdlog::error("[M54BTerrain] Failed to load scene: {}", resolvedScene.string());
        return 1;
    }
    if (!hdriOverride.empty()) {
        auto env = document.environment();
        env.path = resolveProjectPath(hdriOverride);
        env.enabled = true;
        document.setEnvironment(env);
    }

    const auto taskInit = task::initializeTaskSystem({});
    if (!taskInit) { return 1; }
    struct TaskGuard { ~TaskGuard() { task::shutdownTaskSystem(); } } taskGuard;
    if (!SDL_Init(SDL_INIT_VIDEO)) { return 1; }
    struct SDLGuard { ~SDLGuard() { SDL_Quit(); } } sdlGuard;

    const std::filesystem::path outDir = resolveProjectPath(outDirStr);
    std::error_code ec;
    std::filesystem::create_directories(outDir, ec);

    constexpr uint32_t kWidth = 1920u;
    constexpr uint32_t kHeight = 1080u;
    constexpr float kDt = 1.0f / 60.0f;
    constexpr uint32_t kWarmFrames = 24u;

    CharacterRigRuntimeControls initRig = baseRigControls;
    initRig.enabled = true;
    initRig.posePreset = CharacterPosePreset::AnimationStateMachine;
    initRig.animTargetState = CharacterAnimStateId::Walk;
    initRig.animTimelinePreset = CharacterAnimTimelinePreset::Off;
    initRig.ozzAnimationEnabled = true;
    initRig.ozzTwoBoneIkEnabled = true;
    initRig.ozzAimIkEnabled = true;
    initRig.ozzFootLockEnabled = true;
    initRig.ozzFootAnkleAlignEnabled = true;
    initRig.rootMotionMode = CharacterRootMotionMode::InPlace;
    initRig.terrainAdaptationEnabled = true;
    initRig.terrainMode = CharacterTerrainMode::AutoScene;
    initRig.terrainNormalAlignStrength = 0.92f;
    initRig.terrainMaxSlopeDeg = 32.0f;
    initRig.terrainMaxPelvisDropM = 0.16f;
    initRig.facialAnimationEnabled = true;
    initRig.rigLogicEnabled = true;
    initRig.dynamicWrinklesEnabled = true;
    initRig.eyeOpticsEnabled = true;
    initRig.tearLineWetnessEnabled = true;
    initRig.cheekBlushEnabled = true;
    initRig.smpPhysicsEnabled = true;
    initRig.softBodyEnabled = true;
    initRig.fixedTimeSeconds = 0.0f;
    initRig.clipPlaying = false;

    RenderGraphPreviewRenderer preview;
    if (!preview.subsystemHost()->configure<EnvironmentLightingSubsystem>(
            {.initialDecodeTimeoutMilliseconds = 15000}, log)) {
        spdlog::error("[M54BTerrain] Configure EnvironmentLightingSubsystem failed: {}", log);
        return 1;
    }
    if (!preview.subsystemHost()->configure<CharacterRigSubsystem>(
            {.initialControls = initRig}, log)) {
        spdlog::error("[M54BTerrain] Configure CharacterRigSubsystem failed: {}", log);
        return 1;
    }
    if (!preview.initialize(false, true, false, false, {}, sample.desc.requiresStreamline)) {
        spdlog::error("[M54BTerrain] Preview init failed: {}", preview.lastLog());
        return 1;
    }
    preview.bindRuntimeScene(&document);
    preview.setEnvironment(document.environment());
    preview.setLighting(document.lighting());

    float liftY = 0.0f;
    if (!document.sources().empty()) {
        const float ty = document.sources().front().mountMatrix.a13;
        if (std::isfinite(ty) && ty > 0.0f && ty <= 0.35f) {
            liftY = ty;
        }
    }

    StudioLightingControls effectiveLight = studioLightingControls;
    if (effectiveLight.isDefaultUnmodified()) {
        effectiveLight.preset = StudioLightingPreset::DualRimWarmCool;
        effectiveLight.rigAzimuthOffsetDeg = 24.0f;
    }
    {
        scene::LightingSettings evalLighting;
        scene::EnvironmentSettings evalEnv;
        evaluateStudioLightingPreset(effectiveLight, document.lighting(), document.environment(), liftY, evalLighting, evalEnv);
        preview.setLighting(evalLighting);
        preview.setEnvironment(evalEnv);
    }

    // Warm 1 boot frame so CharacterRigSubsystem loads manifest, walkable terrain grid & ozz caches
    {
        CharacterCameraControls bootCamCtrl{};
        bootCamCtrl.activePreset = CharacterCameraPreset::FullBodyFront;
        bootCamCtrl.focalLengthMm = 50.0f;
        const nlohmann::json bootCam = evaluateCharacterCameraPreset(bootCamCtrl, liftY, true);
        RenderView bootView;
        if (!bootView.setCameraProperties(bootCam) || !bootView.setRenderResolution(kWidth, kHeight)) {
            spdlog::error("[M54BTerrain] Failed to configure boot RenderView");
            return 1;
        }
        bootView.setAdaptiveResolution(false);
        preview.bindRenderView(&bootView);
        RenderGraph bootGraph = sample.graph;
        if (auto* vb = bootGraph.findNode("VBuffer")) { vb->properties["camera"] = bootCam; }
        if (auto* st = bootGraph.findNode("Strands")) { st->properties["camera"] = bootCam; st->properties["rasterMode"] = "meshShader"; }
        if (auto* as = bootGraph.findNode("SceneAS")) { as->properties["camera"] = bootCam; }
        applyDlssSrOverrides(bootGraph, dlssOverrides);
        bootGraph.markDirty();
        if (!preview.render(bootGraph, kWidth, kHeight, "FinalBlit.color", /*readback=*/false)) {
            spdlog::error("[M54BTerrain] Boot render failed: {}", preview.lastLog());
            return 1;
        }
    }

    auto* rig = preview.subsystemHost()->get<CharacterRigSubsystem>();
    if (!rig || !rig->hasActiveRig()) {
        spdlog::error("[M54BTerrain] CharacterRigSubsystem is not active on scene '{}'", resolvedScene.string());
        return 1;
    }

    const uint32_t walkableTris = rig->walkableTerrainTriangleCount();
    const CharacterTerrainMode activeStageMode = (walkableTris > 0u)
        ? CharacterTerrainMode::AutoScene
        : CharacterTerrainMode::RunwayRampAndStairs;
    spdlog::info("[M54BTerrain] Loaded scene '{}' | walkableTris={} | stageMode={}",
        resolvedScene.filename().string(), walkableTris, characterTerrainModeName(activeStageMode));

    // ========================================================================
    // Phase 1: 4-Case 60Hz Quantitative Slope / Stairs / Cross-Slope Audit
    // ========================================================================
    const auto auditCases = rig->runM54BTerrainAdaptationAudit();
    nlohmann::json auditJson = nlohmann::json::array();
    for (const auto& c : auditCases) {
        spdlog::info(
            "[M54BTerrain][Audit] {:30s} | Y=[{:+.3f},{:+.3f}]m PitchMax={:.1f}deg RollMax={:.1f}deg | Err OFF={:.1f}mm -> ON={:.2f}mm (mean {:.1f}->{:.2f}mm) | ToePen OFF={:.1f} -> ON={:.2f}mm | PelvisDrop={:.1f}mm | Slip={:.1f}mm | {:.1f}us/f",
            c.label,
            c.minRootY, c.maxRootY,
            c.maxSlopePitchDeg, c.maxSlopeRollDeg,
            c.offMaxFootErrMm, c.onMaxFootErrMm,
            c.offMeanFootErrMm, c.onMeanFootErrMm,
            c.offMaxToePenMm, c.onMaxToePenMm,
            c.onMaxPelvisDropMm,
            c.onTotalStanceSlipMm,
            c.onMeanEvalUs);
        nlohmann::json framesArr = nlohmann::json::array();
        for (const auto& fs : c.frames) {
            framesArr.push_back({
                {"t", fs.timeSec},
                {"x", fs.posX},
                {"y", fs.posY},
                {"z", fs.posZ},
                {"groundY", fs.groundRootY},
                {"lGroundY", fs.leftFootGroundY},
                {"rGroundY", fs.rightFootGroundY},
                {"offErrMm", fs.offMaxFootErrMm},
                {"onErrMm", fs.onMaxFootErrMm},
                {"offToePenMm", fs.offMaxToePenMm},
                {"onToePenMm", fs.onMaxToePenMm},
                {"lPitchDeg", fs.leftSlopePitchDeg},
                {"rPitchDeg", fs.rightSlopePitchDeg},
                {"lRollDeg", fs.leftSlopeRollDeg},
                {"rRollDeg", fs.rightSlopeRollDeg},
                {"pelvisDropMm", fs.pelvisDropMm},
                {"onSlipMm", fs.onStanceSlipMm},
            });
        }
        auditJson.push_back({
            {"label", c.label},
            {"terrainMode", characterTerrainModeName(c.terrainMode)},
            {"rootMotionMode", characterRootMotionModeName(c.rootMotionMode)},
            {"frameCount", c.frameCount},
            {"durationSec", c.durationSec},
            {"walkableTriCount", c.walkableTriCount},
            {"minRootY", c.minRootY},
            {"maxRootY", c.maxRootY},
            {"maxSlopePitchDeg", c.maxSlopePitchDeg},
            {"maxSlopeRollDeg", c.maxSlopeRollDeg},
            {"offMaxFootErrMm", c.offMaxFootErrMm},
            {"onMaxFootErrMm", c.onMaxFootErrMm},
            {"offMeanFootErrMm", c.offMeanFootErrMm},
            {"onMeanFootErrMm", c.onMeanFootErrMm},
            {"offMaxToePenMm", c.offMaxToePenMm},
            {"onMaxToePenMm", c.onMaxToePenMm},
            {"onMaxAnklePenMm", c.onMaxAnklePenMm},
            {"onMaxPelvisDropMm", c.onMaxPelvisDropMm},
            {"onTotalStanceSlipMm", c.onTotalStanceSlipMm},
            {"onMeanEvalUs", c.onMeanEvalUs},
            {"frames", framesArr},
        });
    }

    // ========================================================================
    // Phase 2: 8-Shot RTX 5070 Ti Slope & Stairs Terrain Verification Suite
    // ========================================================================
    struct M54BShot {
        const char* name;
        const char* desc;
        bool terrainEnabled;
        CharacterRootMotionMode rootMode;
        CharacterAnimStateId initialState;
        float3 startPos;
        float startYawDeg;
        float simDurationSec;
        float runwayLenM;
        float circleRadM;
        float turnHoldSec;
        CharacterOzzPartialMask partialMask;
        CharacterFacialPerformancePreset facialPerf;
        CharacterCameraPreset camPreset;
        float focalMm;
        float orbitAzimuthDeg;
        float orbitElevationDeg;
        float distanceScale;
        float targetHeightOffsetM;
        bool followRoot;
        bool followHeading;
        float followTauSec;
        bool dofEnabled;
        float dofFstop;
    };

    const std::array<M54BShot, 8> shots = {{
        {"01_Ramp14_Ascent_OFF_Baseline",
         "Terrain OFF Baseline | Mid-Ramp (+14.04 deg, Z~+1.25m) — Flat Y=0 Walk Buries Shins in Stone Ramp",
         false, CharacterRootMotionMode::RunwayCatwalk, CharacterAnimStateId::Walk,
         float3(0.0f, 0.0f, 0.0f), 0.0f, 1.35f, 4.4f, 1.35f, 1.4f,
         CharacterOzzPartialMask::Off, CharacterFacialPerformancePreset::Off,
         CharacterCameraPreset::FullBodyFront, 50.0f, 58.0f, 3.0f, 0.92f, 0.0f, true, false, 0.14f, false, 2.8f},
        {"02_Ramp14_Ascent_ON_Adapted",
         "Terrain ON Adapted | Mid-Ramp (+14.04 deg) — Root Elevation + Pelvis Adaptation + Flush Uphill Pitch",
         true, CharacterRootMotionMode::RunwayCatwalk, CharacterAnimStateId::Walk,
         float3(0.0f, 0.0f, 0.0f), 0.0f, 1.35f, 4.4f, 1.35f, 1.4f,
         CharacterOzzPartialMask::Off, CharacterFacialPerformancePreset::Off,
         CharacterCameraPreset::FullBodyFront, 50.0f, 58.0f, 3.0f, 0.92f, 0.0f, true, false, 0.14f, false, 2.8f},
        {"03_Ramp14_Boots_Macro_Pitch",
         "Terrain ON Macro | +14.04 deg Ramp Boot Contact — Exact Heel & Forefoot Pitch Alignment (0mm Clip)",
         true, CharacterRootMotionMode::RunwayCatwalk, CharacterAnimStateId::Walk,
         float3(0.0f, 0.0f, 0.0f), 0.0f, 1.35f, 4.4f, 1.35f, 1.4f,
         CharacterOzzPartialMask::Off, CharacterFacialPerformancePreset::Off,
         CharacterCameraPreset::FullBodyFront, 50.0f, 80.0f, -1.0f, 0.52f, -0.58f, true, false, 0.12f, false, 2.8f},
        {"04_ElevatedDeck40cm_Pose_EyeAF_DoF",
         "Elevated Front Pose Deck (Y=+0.40m, Z=+2.20m) | 3D Follow-Cam + World Eye-AF f/2.2 DoF + Groom DOM",
         true, CharacterRootMotionMode::RunwayCatwalk, CharacterAnimStateId::Walk,
         float3(0.0f, 0.0f, 0.0f), 0.0f, 3.10f, 4.4f, 1.35f, 1.6f,
         CharacterOzzPartialMask::Off, CharacterFacialPerformancePreset::Off,
         CharacterCameraPreset::UpperBodyBust, 85.0f, -10.0f, 3.0f, 1.12f, 0.06f, true, false, 0.16f, true, 2.2f},
        {"05_Ramp14_Descent_DownhillPitch",
         "Ramp Downhill Descent (-14.04 deg, Yaw=180) | Downhill Plantarflexion + Pelvis Drop + SMP Flow",
         true, CharacterRootMotionMode::RunwayCatwalk, CharacterAnimStateId::Walk,
         float3(0.0f, 0.0f, 0.0f), 0.0f, 7.15f, 4.4f, 1.35f, 1.2f,
         CharacterOzzPartialMask::Off, CharacterFacialPerformancePreset::Off,
         CharacterCameraPreset::FullBodyFront, 50.0f, 64.0f, 2.5f, 0.90f, 0.0f, true, false, 0.14f, false, 2.8f},
        {"06_Stairs5Step_Climb_SplitFoot",
         "5-Step Grand Stairs Climb (-Z, 8cm Rise/30cm Tread) | Split-Step Foot Placement & Pelvis Drop",
         true, CharacterRootMotionMode::FreeLocomotion, CharacterAnimStateId::Walk,
         float3(0.0f, 0.0f, -0.10f), 180.0f, 1.15f, 4.4f, 1.35f, 1.4f,
         CharacterOzzPartialMask::Off, CharacterFacialPerformancePreset::Off,
         CharacterCameraPreset::FullBodyFront, 50.0f, 58.0f, 5.5f, 0.92f, 0.0f, true, false, 0.14f, false, 2.8f},
        {"07_Stairs5Step_Boots_Macro_Nosing",
         "5-Step Stairs Macro | Horizontal Tread Alignment + Brass Nosing Swing Clearance (0mm Riser Clip)",
         true, CharacterRootMotionMode::FreeLocomotion, CharacterAnimStateId::Walk,
         float3(0.0f, 0.0f, -0.10f), 180.0f, 1.15f, 4.4f, 1.35f, 1.4f,
         CharacterOzzPartialMask::Off, CharacterFacialPerformancePreset::Off,
         CharacterCameraPreset::FullBodyFront, 50.0f, 78.0f, 1.5f, 0.54f, -0.56f, true, false, 0.12f, false, 2.8f},
        {"08_CrossSlope_Circle_AnkleRoll_Hero",
         "Full-Stack M5.4B Hero | Lateral Cross-Slope 14 deg Roll + RightArmWave + Facial Perf + f/2.8 Eye-AF",
         true, CharacterRootMotionMode::CircularShowcase, CharacterAnimStateId::Walk,
         float3(1.35f, 0.0f, 0.0f), 0.0f, 2.25f, 4.4f, 1.35f, 1.4f,
         CharacterOzzPartialMask::RightArmWave, CharacterFacialPerformancePreset::RunwayCoPerformance,
         CharacterCameraPreset::FullBodyFront, 50.0f, -18.0f, 3.5f, 1.06f, -0.06f, true, true, 0.18f, true, 2.8f},
    }};

    nlohmann::json shotsJson = nlohmann::json::array();
    for (size_t idx = 0u; idx < shots.size(); ++idx) {
        const auto& shot = shots[idx];
        CharacterRigRuntimeControls rc = baseRigControls;
        rc.enabled = true;
        rc.posePreset = CharacterPosePreset::AnimationStateMachine;
        rc.animTimelinePreset = CharacterAnimTimelinePreset::Off;
        rc.animTargetState = shot.initialState;
        rc.animApplyTurnRootYaw = true;
        rc.animTimelineSyncExpressions = true;
        rc.ozzAnimationEnabled = true;
        rc.ozzPartialMask = shot.partialMask;
        rc.ozzPartialClipName = "Ashe_Wave";
        rc.ozzPartialWeight = (shot.partialMask != CharacterOzzPartialMask::Off) ? 1.0f : 0.0f;
        rc.ozzPartialPlaybackSpeed = 1.0f;
        rc.ozzPartialLoop = true;
        rc.ozzAdditiveLayerEnabled = false;
        rc.ozzTwoBoneIkEnabled = true;
        rc.ozzLegIkSoften = 0.97f;
        rc.ozzAimIkEnabled = true;
        rc.ozzFootLockEnabled = true;
        rc.ozzFootLockWeight = 1.0f;
        rc.ozzFootAnkleAlignEnabled = true;
        rc.ozzFootAnkleAlignStrength = 0.88f;
        rc.ozzFootPelvisDropMaxM = 0.035f;
        rc.rootMotionMode = shot.rootMode;
        rc.rootMotionSpeedScale = 1.0f;
        rc.rootMotionRunwayLengthM = shot.runwayLenM;
        rc.rootMotionCircleRadiusM = shot.circleRadM;
        rc.rootMotionCircleClockwise = false;
        rc.rootMotionTurnHoldSec = shot.turnHoldSec;
        rc.terrainAdaptationEnabled = shot.terrainEnabled;
        rc.terrainMode = activeStageMode;
        rc.terrainNormalAlignStrength = 0.92f;
        rc.terrainMaxSlopeDeg = 32.0f;
        rc.terrainMaxPelvisDropM = 0.16f;
        rc.legIkEnabled = true;
        rc.clipFloorContactIk = true;
        rc.clipAdditiveBreathing = true;
        rc.breathingEnabled = true;
        rc.idleMicroMotionEnabled = false;
        rc.clipPlaying = true;
        rc.clipLoop = true;
        rc.clipPlaybackSpeed = 1.0f;
        rc.facialAnimationEnabled = true;
        rc.rigLogicEnabled = true;
        rc.dynamicWrinklesEnabled = true;
        rc.eyeOpticsEnabled = true;
        rc.tearLineWetnessEnabled = true;
        rc.cheekBlushEnabled = true;
        rc.autoBlinkEnabled = false;
        rc.eyeMicroSaccadesEnabled = false;
        rc.eyeGazeMode = CharacterEyeGazeMode::LookAtCamera;
        rc.headGazeFollowEnabled = true;
        rc.headGazeFollowWeight = 0.72f;
        rc.headGazeSmoothingSec = 0.16f;
        rc.facialPerformancePreset = shot.facialPerf;
        rc.facialPerformanceSyncBodyTimeline = false;
        rc.facialPerformanceSpeechEnabled = true;
        rc.facialPerformanceHeadGazeAccents = true;
        rc.facialPerformancePlaying = (shot.facialPerf != CharacterFacialPerformancePreset::Off);
        rc.facialPerformanceIntensity = 1.0f;
        rc.facialPerformanceSpeechIntensity = 0.85f;
        rc.smpPhysicsEnabled = true;
        rc.smpWindStrength = 0.20f;
        rc.softBodyEnabled = true;
        rc.fixedTimeSeconds = -1.0f;
        rc.fixedStepDeltaSeconds = kDt;

        rig->setControls(rc);
        rig->resetAnimationHistory();
        rig->resetRootMotionPose();
        rig->resetFacialMorphWeights();
        rig->resetRigLogicGuiControls();
        rig->setRootMotionMode(shot.rootMode, /*resetOrigin=*/true);
        (void)rig->requestAnimState(shot.initialState, 0.0f, true);
        if (length(shot.startPos) > 1e-4f || std::abs(shot.startYawDeg) > 1e-4f) {
            rig->setRootWorldPose(shot.startPos, shot.startYawDeg, /*resetVelocity=*/true);
        }
        rig->setFacialPerformancePreset(shot.facialPerf, /*resetTime=*/true);
        if (shot.facialPerf == CharacterFacialPerformancePreset::Off) {
            rig->applyFacialExpressionPreset(CharacterFacialExpressionPreset::SoftSmile);
        }

        CharacterCameraControls camCtrl{};
        camCtrl.activePreset = shot.camPreset;
        camCtrl.focalLengthMm = shot.focalMm;
        camCtrl.orbitAzimuthOffsetDeg = shot.orbitAzimuthDeg;
        camCtrl.orbitElevationOffsetDeg = shot.orbitElevationDeg;
        camCtrl.distanceScale = shot.distanceScale;
        camCtrl.targetHeightOffsetM = shot.targetHeightOffsetM;
        camCtrl.followCharacterRoot = shot.followRoot;
        camCtrl.followCharacterHeading = shot.followHeading;
        camCtrl.followDampingTauSec = shot.followTauSec;

        const uint32_t totalSimFrames = std::max(kWarmFrames, static_cast<uint32_t>(std::round(shot.simDurationSec / kDt)));
        const uint32_t preStepFrames = totalSimFrames - kWarmFrames;

        float3 smoothedCamRoot(0.0f, 0.0f, 0.0f);
        float smoothedCamYaw = 0.0f;
        bool camInit = false;

        auto updateDampedCameraJson = [&](bool snap) -> nlohmann::json {
            const float3 liveRoot = rig->liveRootWorldOffset();
            const float liveYaw = rig->liveRootWorldHeadingYawDeg();
            if (snap || !camInit || camCtrl.followDampingTauSec <= 1e-4f) {
                smoothedCamRoot = liveRoot;
                smoothedCamYaw = liveYaw;
                camInit = true;
            } else {
                const float alpha = 1.0f - std::exp(-kDt / std::clamp(camCtrl.followDampingTauSec, 0.01f, 1.0f));
                smoothedCamRoot = smoothedCamRoot + (liveRoot - smoothedCamRoot) * alpha;
                const float err = wrapAngleDeg180(liveYaw - smoothedCamYaw);
                smoothedCamYaw = wrapAngleDeg180(smoothedCamYaw + err * alpha);
            }
            const std::array<double, 3> rootOff{
                static_cast<double>(smoothedCamRoot.x),
                static_cast<double>(smoothedCamRoot.y),
                static_cast<double>(smoothedCamRoot.z),
            };
            return evaluateCharacterCameraPreset(camCtrl, liftY, /*isMetricFullBody=*/true, rootOff, static_cast<double>(smoothedCamYaw));
        };

        for (uint32_t pf = 0u; pf < preStepFrames; ++pf) {
            const nlohmann::json stepCam = updateDampedCameraJson(pf == 0u);
            if (stepCam.contains("eye") && stepCam["eye"].is_array() && stepCam["eye"].size() == 3u) {
                rig->setGazeCameraWorldPos(float3(
                    stepCam["eye"][0].get<float>(),
                    stepCam["eye"][1].get<float>(),
                    stepCam["eye"][2].get<float>()));
            }
            rig->advanceDeterministicPose(kDt);
        }

        RenderView view;
        if (!view.setRenderResolution(kWidth, kHeight)) {
            spdlog::error("[M54BTerrain] Failed to configure RenderView for {}", shot.name);
            return 1;
        }
        view.setAdaptiveResolution(false);
        preview.bindRenderView(&view);

        RenderGraph g = sample.graph;
        applyDlssSrOverrides(g, dlssOverrides);
        if (auto* dof = g.findNode(kDepthOfFieldGraphNodeName)) {
            dof->properties["enabled"] = shot.dofEnabled;
            dof->properties["fStop"] = shot.dofFstop;
            dof->properties["focalLengthMm"] = shot.focalMm;
            dof->properties["maxBlurRadiusPx"] = 28.0f;
            dof->properties["bokehHighlightBoost"] = 0.35f;
        }

        double lastGpuMs = 0.0;
        float lastEyeAfDistM = 0.0f;
        for (uint32_t f = 0u; f < kWarmFrames; ++f) {
            const nlohmann::json cam = updateDampedCameraJson(f == 0u && preStepFrames == 0u);
            const float3 camEye(
                cam["eye"][0].get<float>(),
                cam["eye"][1].get<float>(),
                cam["eye"][2].get<float>());
            const float3 camCenter(
                cam["center"][0].get<float>(),
                cam["center"][1].get<float>(),
                cam["center"][2].get<float>());
            rig->setGazeCameraWorldPos(camEye);

            (void)view.setCameraProperties(cam);
            if (f == 0u) {
                view.cameraCut();
            }
            if (f == 0u) {
                if (auto* vb = g.findNode("VBuffer")) { vb->properties["camera"] = cam; vb->properties["temporalJitter"] = true; }
                if (auto* st = g.findNode("Strands")) { st->properties["camera"] = cam; st->properties["rasterMode"] = "meshShader"; st->properties["temporalJitter"] = true; }
                if (auto* as = g.findNode("SceneAS")) { as->properties["camera"] = cam; }
            }
            if (shot.dofEnabled) {
                if (auto* dof = g.findNode(kDepthOfFieldGraphNodeName)) {
                    const float3 delta = camCenter - camEye;
                    const float cDist = std::max(length(delta), 0.1f);
                    const float3 fwd = delta * (1.0f / cDist);
                    float focusM = cDist;
                    CharacterEyeAutoFocusResult eyeAf{};
                    if (rig->getLiveEyeAutoFocusWorldPos(&document, camEye, fwd, eyeAf)) {
                        const float3 toEye = eyeAf.anchorWorldPos - camEye;
                        const float viewZ = dot(toEye, fwd);
                        if (std::isfinite(viewZ) && viewZ > 0.1f) {
                            focusM = viewZ;
                        }
                    }
                    lastEyeAfDistM = focusM;
                    if (f == 0u) {
                        dof->properties["focusDistanceM"] = focusM;
                    } else {
                        (void)g.setNodeRuntimeProperty(dof->id, "focusDistanceM", focusM);
                    }
                }
            }
            if (f == 0u) {
                const int resetVal = static_cast<int>(idx + 1u);
                if (auto* sim = g.findNode("SimGuides")) { sim->properties["resetSerial"] = resetVal; }
                if (auto* res = g.findNode("Resolve")) { res->properties["resetSerial"] = resetVal; }
                if (auto* fc = g.findNode("FringeComposite")) { fc->properties["resetSerial"] = resetVal; }
                g.markDirty();
            }
            const bool readback = (f == kWarmFrames - 1u);
            if (!preview.render(g, kWidth, kHeight, "FinalBlit.color", readback)) {
                spdlog::error("[M54BTerrain] {} render failed: {}", shot.name, preview.lastLog());
                return 1;
            }
            std::vector<RenderGraphExecutionStats> stats;
            if (preview.collectCompletedGpuExecutionStats().transform([&](auto v) { stats = std::move(v); }) && !stats.empty()) {
                lastGpuMs = stats.back().gpuMilliseconds;
            }
        }

        writeRgba8Ppm(outDir / (std::string(shot.name) + ".ppm"), preview.pixels(), kWidth, kHeight);
        const CharacterRigStatus st = rig->status();
        shotsJson.push_back({
            {"shot", shot.name},
            {"desc", shot.desc},
            {"terrainEnabled", shot.terrainEnabled},
            {"terrainMode", characterTerrainModeName(st.terrainMode)},
            {"rootMotionMode", characterRootMotionModeName(shot.rootMode)},
            {"simDurationSec", shot.simDurationSec},
            {"rootPos", {st.rootWorldPosition.x, st.rootWorldPosition.y, st.rootWorldPosition.z}},
            {"rootGroundY", st.terrainRootGroundY},
            {"leftGroundY", st.terrainLeftFootGroundY},
            {"rightGroundY", st.terrainRightFootGroundY},
            {"leftPitchDeg", st.terrainLeftSlopePitchDeg},
            {"rightPitchDeg", st.terrainRightSlopePitchDeg},
            {"leftRollDeg", st.terrainLeftSlopeRollDeg},
            {"rightRollDeg", st.terrainRightSlopeRollDeg},
            {"footHeightErrMm", st.terrainMaxFootHeightErrMm},
            {"pelvisDropMm", st.ozzPelvisDropMeters * 1000.0f},
            {"rootYawDeg", st.rootWorldHeadingYawDeg},
            {"eyeAfFocusM", lastEyeAfDistM},
            {"animEvalUs", st.lastAnimEvalMicroseconds},
            {"gpuMs", lastGpuMs},
        });
        spdlog::info(
            "[M54BTerrain] {:38s} | Pos=({:+.2f},{:+.2f},{:+.2f})m Ground L:{:+.2f} R:{:+.2f}m | Pitch L:{:+5.1f} R:{:+5.1f} Roll L:{:+5.1f} R:{:+5.1f} | PelvisDrop={:.1f}mm Err={:.2f}mm | GPU={:.2f}ms",
            shot.name,
            st.rootWorldPosition.x, st.rootWorldPosition.y, st.rootWorldPosition.z,
            st.terrainLeftFootGroundY, st.terrainRightFootGroundY,
            st.terrainLeftSlopePitchDeg, st.terrainRightSlopePitchDeg,
            st.terrainLeftSlopeRollDeg, st.terrainRightSlopeRollDeg,
            st.ozzPelvisDropMeters * 1000.0f,
            st.terrainMaxFootHeightErrMm,
            lastGpuMs);
    }

    const nlohmann::json fullReport = {
        {"scene", resolvedScene.filename().string()},
        {"sampleId", sampleId},
        {"walkableTriCount", walkableTris},
        {"stageTerrainMode", characterTerrainModeName(activeStageMode)},
        {"terrainAudit", auditJson},
        {"shots", shotsJson},
    };
    std::ofstream repOut(outDir / "m54b_terrain_report.json", std::ios::trunc);
    repOut << fullReport.dump(2) << "\n";
    spdlog::info("[M54BTerrain] Completed 4x 60Hz Slope/Stairs/CrossSlope audits + 8 RTX 5070 Ti shots -> {}", outDir.string());
    return 0;
}

int runM54CHandInteractionShowcaseCapture(
    const std::string& sampleId,
    const std::string& explicitScenePath,
    const std::string& hdriOverride,
    const metallic::render::CharacterRigRuntimeControls& baseRigControls,
    const metallic::render::StudioLightingControls& studioLighting,
    const std::filesystem::path& outDir,
    const DLSSSROverrides& dlssOverrides)
{
    using namespace metallic;
    using namespace metallic::render;

    std::string log;
    RenderSampleLoadResult sample;
    if (!loadBuiltInRenderSample(sampleId, sample, log)) {
        spdlog::error("[M54CHandIK] Failed to load sample '{}': {}", sampleId, log);
        return 1;
    }
    if (!explicitScenePath.empty() && !setRenderSampleScenePath(sample, explicitScenePath, log)) {
        spdlog::error("[M54CHandIK] Failed to override scene '{}': {}", explicitScenePath, log);
        return 1;
    }

    const std::filesystem::path resolvedScene = resolveProjectPath(sample.desc.scenePath);
    scene::SceneDocument document;
    if (!document.load(resolvedScene)) {
        spdlog::error("[M54CHandIK] Failed to load scene: {}", resolvedScene.string());
        return 1;
    }
    if (!hdriOverride.empty()) {
        auto env = document.environment();
        env.path = resolveProjectPath(hdriOverride);
        env.enabled = true;
        document.setEnvironment(env);
    }

    const auto taskInit = task::initializeTaskSystem({});
    if (!taskInit) { return 1; }
    struct TaskGuard { ~TaskGuard() { task::shutdownTaskSystem(); } } taskGuard;
    if (!SDL_Init(SDL_INIT_VIDEO)) { return 1; }
    struct SDLGuard { ~SDLGuard() { SDL_Quit(); } } sdlGuard;

    constexpr uint32_t kWidth = 1920u;
    constexpr uint32_t kHeight = 1080u;
    constexpr uint32_t kWarmFrames = 18u;
    constexpr float kDt = 1.0f / 60.0f;

    CharacterRigRuntimeControls initRig = baseRigControls;
    initRig.enabled = true;
    initRig.ozzAnimationEnabled = true;
    initRig.ozzTwoBoneIkEnabled = true;
    initRig.ozzAimIkEnabled = true;
    initRig.ozzFootLockEnabled = true;
    initRig.ozzFootAnkleAlignEnabled = true;
    initRig.terrainAdaptationEnabled = true;
    initRig.terrainMode = CharacterTerrainMode::AutoScene;
    initRig.handIkEnabled = true;
    initRig.handrailContactEnabled = true;
    initRig.posePreset = CharacterPosePreset::AnimationStateMachine;
    initRig.animTargetState = CharacterAnimStateId::Walk;
    initRig.animTimelinePreset = CharacterAnimTimelinePreset::Off;
    initRig.fixedTimeSeconds = -1.0f;
    initRig.fixedStepDeltaSeconds = kDt;

    RenderGraphPreviewRenderer preview;
    if (!preview.subsystemHost()->configure<EnvironmentLightingSubsystem>(
            {.initialDecodeTimeoutMilliseconds = 15000}, log)) {
        spdlog::error("[M54CHandIK] Configure EnvironmentLightingSubsystem failed: {}", log);
        return 1;
    }
    if (!preview.subsystemHost()->configure<CharacterRigSubsystem>(
            {.initialControls = initRig}, log)) {
        spdlog::error("[M54CHandIK] Configure CharacterRigSubsystem failed: {}", log);
        return 1;
    }
    if (!preview.initialize(false, true, false, false, {}, sample.desc.requiresStreamline)) {
        spdlog::error("[M54CHandIK] Preview init failed: {}", preview.lastLog());
        return 1;
    }
    preview.bindRuntimeScene(&document);
    preview.setEnvironment(document.environment());
    preview.setLighting(document.lighting());

    float liftY = 0.0f;
    if (!document.sources().empty()) {
        const float ty = document.sources().front().mountMatrix.a13;
        if (std::isfinite(ty) && ty > 0.0f && ty <= 0.35f) {
            liftY = ty;
        }
    }

    auto applyLightingPreset = [&](StudioLightingPreset preset, float azDeg, float exposureEv) {
        StudioLightingControls lc = studioLighting;
        lc.preset = preset;
        lc.rigAzimuthOffsetDeg = azDeg;
        lc.exposureOffsetEV = exposureEv;
        scene::LightingSettings evalLighting;
        scene::EnvironmentSettings evalEnv;
        evaluateStudioLightingPreset(lc, document.lighting(), document.environment(), liftY, evalLighting, evalEnv);
        preview.setLighting(evalLighting);
        preview.setEnvironment(evalEnv);
    };
    applyLightingPreset(StudioLightingPreset::DualRimWarmCool, 22.0f, 0.0f);

    // Bootstrap 1 frame to initialize skeleton, ozz masks, walkable terrain grid, handrail & dynamic props
    {
        CharacterCameraControls bootCamCtrl{};
        bootCamCtrl.activePreset = CharacterCameraPreset::FullBodyFront;
        bootCamCtrl.focalLengthMm = 50.0f;
        const nlohmann::json bootCam = evaluateCharacterCameraPreset(bootCamCtrl, liftY, true);
        RenderView bootView;
        (void)bootView.setCameraProperties(bootCam);
        (void)bootView.setRenderResolution(kWidth, kHeight);
        bootView.setAdaptiveResolution(false);
        preview.bindRenderView(&bootView);
        RenderGraph bootG = sample.graph;
        if (auto* vb = bootG.findNode("VBuffer")) { vb->properties["camera"] = bootCam; }
        if (auto* st = bootG.findNode("Strands")) { st->properties["camera"] = bootCam; }
        if (auto* as = bootG.findNode("SceneAS")) { as->properties["camera"] = bootCam; }
        bootG.markDirty();
        if (!preview.render(bootG, kWidth, kHeight, "FinalBlit.color", false)) {
            spdlog::error("[M54CHandIK] Bootstrap frame failed: {}", preview.lastLog());
            return 1;
        }
    }

    auto* rig = preview.subsystemHost()->get<CharacterRigSubsystem>();
    if (!rig || !rig->hasActiveRig()) {
        spdlog::error("[M54CHandIK] CharacterRigSubsystem unavailable.");
        return 1;
    }

    std::error_code mkEc;
    std::filesystem::create_directories(outDir, mkEc);

    // ========================================================================
    // Phase 1: 4-Case 60Hz Quantitative Dual-Arm IK / Handrail / Props Audit
    // ========================================================================
    const auto auditCases = rig->runM54CHandInteractionAudit();
    nlohmann::json auditJson = nlohmann::json::array();
    for (const auto& ac : auditCases) {
        nlohmann::json trace = nlohmann::json::array();
        for (const auto& fr : ac.frames) {
            trace.push_back({
                {"t", fr.timeSec},
                {"x", fr.posX},
                {"y", fr.posY},
                {"z", fr.posZ},
                {"lW", fr.leftArmW},
                {"rW", fr.rightArmW},
                {"lErrMm", fr.leftErrMm},
                {"rErrMm", fr.rightErrMm},
                {"lTwistDeg", fr.leftTwistDeg},
                {"rTwistDeg", fr.rightTwistDeg},
                {"pendulumDeg", fr.pendulumDeg},
                {"secondaryErrMm", fr.secondaryErrMm},
                {"railSide", fr.handrailSide},
            });
        }
        auditJson.push_back({
            {"label", ac.label},
            {"frameCount", ac.frameCount},
            {"durationSec", ac.durationSec},
            {"maxLeftErrMm", ac.maxLeftErrMm},
            {"maxRightErrMm", ac.maxRightErrMm},
            {"meanActiveErrMm", ac.meanActiveErrMm},
            {"maxSecondaryGripErrMm", ac.maxSecondaryGripErrMm},
            {"maxForearmTwistDeg", ac.maxForearmTwistDeg},
            {"maxPendulumSwingDeg", ac.maxPendulumSwingDeg},
            {"handrailActiveDutyPct", ac.handrailActiveDutyPct},
            {"switchedHandrailSides", ac.switchedHandrailSides},
            {"meanEvalUs", ac.meanEvalUs},
            {"frames", std::move(trace)},
        });
        spdlog::info(
            "[M54CHandIK][Audit] {:38s} | MaxErr L:{:.2f} R:{:.2f} Mean:{:.2f}mm | 2ndErr:{:.2f}mm | Twist:{:.1f}d | Pend:{:.1f}d | RailDuty:{:.1f}% Switch:{} | {:.1f}us/f",
            ac.label,
            ac.maxLeftErrMm,
            ac.maxRightErrMm,
            ac.meanActiveErrMm,
            ac.maxSecondaryGripErrMm,
            ac.maxForearmTwistDeg,
            ac.maxPendulumSwingDeg,
            ac.handrailActiveDutyPct,
            ac.switchedHandrailSides ? "YES" : "no",
            ac.meanEvalUs);
    }

    // ========================================================================
    // Phase 2: 8-Shot 1080p RTX 5070 Ti Visual Verification Suite
    // ========================================================================
    struct M54CShot {
        const char* name;
        const char* desc;
        CharacterRootMotionMode rootMode;
        CharacterTerrainMode terrainMode;
        CharacterAnimStateId initialState;
        float3 startPos;
        float startYawDeg;
        float simDurationSec;
        bool handrailOn;
        CharacterHandheldPropPreset propPreset;
        bool worldReachOn;
        float3 worldReachPos;
        CharacterFacialPerformancePreset facialPerf;
        StudioLightingPreset lightingPreset;
        float lightAzDeg;
        float exposureEv;
        CharacterCameraPreset camPreset;
        float focalMm;
        float orbitAzimuthDeg;
        float orbitElevationDeg;
        float distanceScale;
        float targetHeightOffsetM;
        float3 extraTargetWorldOffset;
        bool followRoot;
        bool followHeading;
        bool dofEnabled;
        float dofFstop;
    };

    const std::array<M54CShot, 8> shots = {{
        {
            "01_Handrail_Ramp14_RightHand_Ascent",
            "Climbing +14 deg Stone Ramp (+Z) | Right Arm ozz::IKTwoBoneJob Gliding on Brushed Brass Handrail",
            CharacterRootMotionMode::RunwayCatwalk, CharacterTerrainMode::AutoScene, CharacterAnimStateId::Walk,
            float3(0.0f, 0.0f, 0.0f), 0.0f, 1.35f,
            true, CharacterHandheldPropPreset::None, false, float3(0.0f),
            CharacterFacialPerformancePreset::Off,
            StudioLightingPreset::DualRimWarmCool, 24.0f, 0.0f,
            CharacterCameraPreset::FullBodyFront, 50.0f, -44.0f, 4.0f, 0.90f, 0.02f, float3(-0.08f, 0.0f, 0.0f),
            true, false, false, 2.8f,
        },
        {
            "02_Handrail_PalmFingers_Macro_Grip",
            "85mm Macro | Right Palm & 15-Bone HandrailGlide Draped Over Brass Rail + ForearmTwist1/2",
            CharacterRootMotionMode::RunwayCatwalk, CharacterTerrainMode::AutoScene, CharacterAnimStateId::Walk,
            float3(0.0f, 0.0f, 0.0f), 0.0f, 1.35f,
            true, CharacterHandheldPropPreset::None, false, float3(0.0f),
            CharacterFacialPerformancePreset::Off,
            StudioLightingPreset::DualRimWarmCool, 18.0f, 0.0f,
            CharacterCameraPreset::FullBodyFront, 85.0f, -54.0f, 12.0f, 0.48f, 0.22f, float3(-0.36f, 0.0f, 0.08f),
            true, false, false, 2.8f,
        },
        {
            "03_Handrail_Stairs5Step_LeftHand_Switch",
            "Climbing 5-Step Grand Stairs (-Z, Yaw=180) | Auto Left-Hand Handrail Switch + Split-Foot Stair IK",
            CharacterRootMotionMode::FreeLocomotion, CharacterTerrainMode::AutoScene, CharacterAnimStateId::Walk,
            float3(0.0f, 0.0f, -0.10f), 180.0f, 1.15f,
            true, CharacterHandheldPropPreset::None, false, float3(0.0f),
            CharacterFacialPerformancePreset::Off,
            StudioLightingPreset::DualRimWarmCool, -145.0f, 0.0f,
            CharacterCameraPreset::FullBodyFront, 50.0f, 34.0f, 6.0f, 0.92f, 0.02f, float3(-0.08f, 0.0f, 0.0f),
            true, true, false, 2.8f,
        },
        {
            "04_Lantern_RightHand_LumenGI_Ramp",
            "Filigree Brass Lantern (Right Hand) | Dramatic Studio + Live Warm Amber Emissive Lumen GI on Ramp",
            CharacterRootMotionMode::RunwayCatwalk, CharacterTerrainMode::AutoScene, CharacterAnimStateId::Walk,
            float3(0.0f, 0.0f, 0.0f), 0.0f, 1.35f,
            false, CharacterHandheldPropPreset::BrassLanternRight, false, float3(0.0f),
            CharacterFacialPerformancePreset::Off,
            StudioLightingPreset::DramaticSideRim, 16.0f, -0.35f,
            CharacterCameraPreset::FullBodyFront, 50.0f, 14.0f, 3.0f, 0.88f, 0.04f, float3(-0.08f, 0.0f, 0.10f),
            true, false, false, 2.8f,
        },
        {
            "05_Lantern_Grip_Pendulum_Macro",
            "85mm Macro | 15-Bone CylinderGrip Around Lantern Bail Bar + 2-DOF Gravity Pendulum Tilt",
            CharacterRootMotionMode::RunwayCatwalk, CharacterTerrainMode::AutoScene, CharacterAnimStateId::Walk,
            float3(0.0f, 0.0f, 0.0f), 0.0f, 1.35f,
            false, CharacterHandheldPropPreset::BrassLanternRight, false, float3(0.0f),
            CharacterFacialPerformancePreset::Off,
            StudioLightingPreset::DramaticSideRim, 10.0f, -0.25f,
            CharacterCameraPreset::FullBodyFront, 85.0f, 22.0f, 3.0f, 0.48f, 0.14f, float3(-0.20f, 0.0f, 0.28f),
            true, false, false, 2.8f,
        },
        {
            "06_Staff_TwoHanded_SecondaryIK_Walk",
            "Two-Handed Ceremonial Gold Staff Walk | Right Primary Grip + Left Secondary Arm Collar IK (Y=+0.28m)",
            CharacterRootMotionMode::RunwayCatwalk, CharacterTerrainMode::AutoScene, CharacterAnimStateId::Walk,
            float3(0.0f, 0.0f, 0.0f), 0.0f, 1.25f,
            false, CharacterHandheldPropPreset::CeremonialStaffTwoHand, false, float3(0.0f),
            CharacterFacialPerformancePreset::Off,
            StudioLightingPreset::DualRimWarmCool, 20.0f, 0.0f,
            CharacterCameraPreset::FullBodyFront, 50.0f, -18.0f, 3.0f, 0.90f, 0.06f, float3(0.0f, 0.0f, 0.05f),
            true, false, false, 2.8f,
        },
        {
            "07_WorldReach_3DTarget_ArmClavicle",
            "World 3D Reach Target (-0.34, 1.44, 0.44) | Clavicle Lead + Soft-Limit Elbow + PointReach + Gaze Glance",
            CharacterRootMotionMode::InPlace, CharacterTerrainMode::FlatFloor, CharacterAnimStateId::Idle,
            float3(0.0f, 0.0f, 0.0f), 0.0f, 0.65f,
            false, CharacterHandheldPropPreset::None, true, float3(-0.34f, 1.44f, 0.44f),
            CharacterFacialPerformancePreset::Off,
            StudioLightingPreset::SoftboxBeauty, 14.0f, 0.0f,
            CharacterCameraPreset::UpperBodyBust, 50.0f, -46.0f, 4.0f, 1.42f, -0.10f, float3(-0.14f, 0.0f, 0.14f),
            false, false, false, 2.8f,
        },
        {
            "08_Hero_LanternLeft_HandrailRight_FullStack",
            "Full-Stack M5.4C Hero | Left Hand Glowing Lantern + Right Hand Brass Handrail + Ramp Pitch + Facial + f/2.8 DoF",
            CharacterRootMotionMode::RunwayCatwalk, CharacterTerrainMode::AutoScene, CharacterAnimStateId::Walk,
            float3(0.0f, 0.0f, 0.0f), 0.0f, 1.35f,
            true, CharacterHandheldPropPreset::BrassLanternLeft, false, float3(0.0f),
            CharacterFacialPerformancePreset::RunwayCoPerformance,
            StudioLightingPreset::DramaticSideRim, 20.0f, -0.20f,
            CharacterCameraPreset::FullBodyFront, 50.0f, -24.0f, 3.5f, 0.94f, 0.04f, float3(0.0f, 0.0f, 0.04f),
            true, false, true, 2.8f,
        },
    }};

    nlohmann::json shotsJson = nlohmann::json::array();
    for (size_t idx = 0u; idx < shots.size(); ++idx) {
        const auto& shot = shots[idx];
        applyLightingPreset(shot.lightingPreset, shot.lightAzDeg, shot.exposureEv);

        CharacterRigRuntimeControls rc = baseRigControls;
        rc.enabled = true;
        rc.posePreset = CharacterPosePreset::AnimationStateMachine;
        rc.animTimelinePreset = CharacterAnimTimelinePreset::Off;
        rc.animTargetState = shot.initialState;
        rc.animApplyTurnRootYaw = true;
        rc.animTimelineSyncExpressions = true;
        rc.ozzAnimationEnabled = true;
        rc.ozzPartialMask = CharacterOzzPartialMask::Off;
        rc.ozzAdditiveLayerEnabled = false;
        rc.ozzTwoBoneIkEnabled = true;
        rc.ozzLegIkSoften = 0.97f;
        rc.ozzAimIkEnabled = true;
        rc.ozzFootLockEnabled = true;
        rc.ozzFootLockWeight = 1.0f;
        rc.ozzFootAnkleAlignEnabled = true;
        rc.ozzFootAnkleAlignStrength = 0.88f;
        rc.ozzFootPelvisDropMaxM = 0.035f;
        rc.rootMotionMode = shot.rootMode;
        rc.rootMotionSpeedScale = 1.0f;
        rc.rootMotionRunwayLengthM = 4.4f;
        rc.rootMotionTurnHoldSec = 1.4f;
        rc.terrainAdaptationEnabled = (shot.terrainMode != CharacterTerrainMode::FlatFloor);
        rc.terrainMode = shot.terrainMode;
        rc.terrainNormalAlignStrength = 0.92f;
        rc.terrainMaxSlopeDeg = 32.0f;
        rc.terrainMaxPelvisDropM = 0.16f;
        rc.handIkEnabled = true;
        rc.armIkSoften = 0.96f;
        rc.armClavicleLeadWeight = shot.worldReachOn ? 0.36f : 0.24f;
        rc.forearmTwistDistribution = 1.0f;
        rc.handrailContactEnabled = shot.handrailOn;
        rc.handrailContactWeight = 1.0f;
        rc.handheldPropPreset = shot.propPreset;
        rc.propPendulumEnabled = true;
        rc.propPendulumAmplitude = 1.15f;
        rc.propTwoHandedIkEnabled = true;
        rc.worldReachEnabled = shot.worldReachOn;
        rc.worldReachRightHand = true;
        rc.worldReachTargetPos = shot.worldReachPos;
        rc.worldReachWeight = 1.0f;
        rc.worldReachGazeGlance = shot.worldReachOn;
        rc.legIkEnabled = true;
        rc.clipFloorContactIk = true;
        rc.clipAdditiveBreathing = true;
        rc.breathingEnabled = true;
        rc.idleMicroMotionEnabled = false;
        rc.clipPlaying = true;
        rc.clipLoop = true;
        rc.clipPlaybackSpeed = 1.0f;
        rc.facialAnimationEnabled = true;
        rc.rigLogicEnabled = true;
        rc.dynamicWrinklesEnabled = true;
        rc.eyeOpticsEnabled = true;
        rc.tearLineWetnessEnabled = true;
        rc.cheekBlushEnabled = true;
        rc.autoBlinkEnabled = false;
        rc.eyeMicroSaccadesEnabled = false;
        rc.eyeGazeMode = CharacterEyeGazeMode::LookAtCamera;
        rc.headGazeFollowEnabled = true;
        rc.headGazeFollowWeight = 0.72f;
        rc.headGazeSmoothingSec = 0.14f;
        rc.facialPerformancePreset = shot.facialPerf;
        rc.facialPerformanceSyncBodyTimeline = false;
        rc.facialPerformanceSpeechEnabled = true;
        rc.facialPerformanceHeadGazeAccents = true;
        rc.facialPerformancePlaying = (shot.facialPerf != CharacterFacialPerformancePreset::Off);
        rc.facialPerformanceIntensity = 1.0f;
        rc.facialPerformanceSpeechIntensity = 0.85f;
        rc.smpPhysicsEnabled = true;
        rc.smpWindStrength = 0.20f;
        rc.softBodyEnabled = true;
        rc.fixedTimeSeconds = -1.0f;
        rc.fixedStepDeltaSeconds = kDt;

        rig->setControls(rc);
        rig->resetAnimationHistory();
        rig->resetRootMotionPose();
        rig->resetFacialMorphWeights();
        rig->resetRigLogicGuiControls();
        rig->setRootMotionMode(shot.rootMode, /*resetOrigin=*/true);
        (void)rig->requestAnimState(shot.initialState, 0.0f, true);
        if (length(shot.startPos) > 1e-4f || std::abs(shot.startYawDeg) > 1e-4f) {
            rig->setRootWorldPose(shot.startPos, shot.startYawDeg, /*resetVelocity=*/true);
        }
        rig->setFacialPerformancePreset(shot.facialPerf, /*resetTime=*/true);
        if (shot.facialPerf == CharacterFacialPerformancePreset::Off) {
            rig->applyFacialExpressionPreset(CharacterFacialExpressionPreset::SoftSmile);
        }

        CharacterCameraControls camCtrl{};
        camCtrl.activePreset = shot.camPreset;
        camCtrl.focalLengthMm = shot.focalMm;
        camCtrl.orbitAzimuthOffsetDeg = shot.orbitAzimuthDeg;
        camCtrl.orbitElevationOffsetDeg = shot.orbitElevationDeg;
        camCtrl.distanceScale = shot.distanceScale;
        camCtrl.targetHeightOffsetM = shot.targetHeightOffsetM;
        camCtrl.followCharacterRoot = shot.followRoot;
        camCtrl.followCharacterHeading = shot.followHeading;
        camCtrl.followDampingTauSec = 0.14f;

        const uint32_t totalSimFrames = std::max(kWarmFrames, static_cast<uint32_t>(std::round(shot.simDurationSec / kDt)));
        const uint32_t preStepFrames = totalSimFrames - kWarmFrames;

        float3 smoothedCamRoot(0.0f, 0.0f, 0.0f);
        float smoothedCamYaw = 0.0f;
        bool camInit = false;

        auto updateDampedCameraJson = [&](bool snap) -> nlohmann::json {
            const float3 liveRoot = rig->liveRootWorldOffset();
            const float liveYaw = rig->liveRootWorldHeadingYawDeg();
            if (snap || !camInit || camCtrl.followDampingTauSec <= 1e-4f) {
                smoothedCamRoot = liveRoot;
                smoothedCamYaw = liveYaw;
                camInit = true;
            } else {
                const float alpha = 1.0f - std::exp(-kDt / std::clamp(camCtrl.followDampingTauSec, 0.01f, 1.0f));
                smoothedCamRoot = smoothedCamRoot + (liveRoot - smoothedCamRoot) * alpha;
                const float err = wrapAngleDeg180(liveYaw - smoothedCamYaw);
                smoothedCamYaw = wrapAngleDeg180(smoothedCamYaw + err * alpha);
            }
            const std::array<double, 3> rootOff{
                static_cast<double>(smoothedCamRoot.x + shot.extraTargetWorldOffset.x),
                static_cast<double>(smoothedCamRoot.y + shot.extraTargetWorldOffset.y),
                static_cast<double>(smoothedCamRoot.z + shot.extraTargetWorldOffset.z),
            };
            return evaluateCharacterCameraPreset(camCtrl, liftY, /*isMetricFullBody=*/true, rootOff, static_cast<double>(smoothedCamYaw));
        };

        for (uint32_t pf = 0u; pf < preStepFrames; ++pf) {
            const nlohmann::json stepCam = updateDampedCameraJson(pf == 0u);
            if (stepCam.contains("eye") && stepCam["eye"].is_array() && stepCam["eye"].size() == 3u) {
                rig->setGazeCameraWorldPos(float3(
                    stepCam["eye"][0].get<float>(),
                    stepCam["eye"][1].get<float>(),
                    stepCam["eye"][2].get<float>()));
            }
            rig->advanceDeterministicPose(kDt);
        }

        RenderView view;
        if (!view.setRenderResolution(kWidth, kHeight)) {
            spdlog::error("[M54CHandIK] Failed to configure RenderView for {}", shot.name);
            return 1;
        }
        view.setAdaptiveResolution(false);
        preview.bindRenderView(&view);

        RenderGraph g = sample.graph;
        applyDlssSrOverrides(g, dlssOverrides);
        if (auto* dof = g.findNode(kDepthOfFieldGraphNodeName)) {
            dof->properties["enabled"] = shot.dofEnabled;
            dof->properties["fStop"] = shot.dofFstop;
            dof->properties["focalLengthMm"] = shot.focalMm;
            dof->properties["maxBlurRadiusPx"] = 28.0f;
            dof->properties["bokehHighlightBoost"] = 0.35f;
        }

        double lastGpuMs = 0.0;
        for (uint32_t f = 0u; f < kWarmFrames; ++f) {
            const nlohmann::json cam = updateDampedCameraJson(f == 0u && preStepFrames == 0u);
            const float3 camEye(
                cam["eye"][0].get<float>(),
                cam["eye"][1].get<float>(),
                cam["eye"][2].get<float>());
            const float3 camCenter(
                cam["center"][0].get<float>(),
                cam["center"][1].get<float>(),
                cam["center"][2].get<float>());
            rig->setGazeCameraWorldPos(camEye);

            (void)view.setCameraProperties(cam);
            if (f == 0u) {
                view.cameraCut();
                if (auto* vb = g.findNode("VBuffer")) { vb->properties["camera"] = cam; vb->properties["temporalJitter"] = true; }
                if (auto* st = g.findNode("Strands")) { st->properties["camera"] = cam; st->properties["rasterMode"] = "meshShader"; st->properties["temporalJitter"] = true; }
                if (auto* as = g.findNode("SceneAS")) { as->properties["camera"] = cam; }
            }
            if (shot.dofEnabled) {
                if (auto* dof = g.findNode(kDepthOfFieldGraphNodeName)) {
                    const float3 delta = camCenter - camEye;
                    const float cDist = std::max(length(delta), 0.1f);
                    const float3 fwd = delta * (1.0f / cDist);
                    float focusM = cDist;
                    CharacterEyeAutoFocusResult eyeAf{};
                    if (rig->getLiveEyeAutoFocusWorldPos(&document, camEye, fwd, eyeAf)) {
                        const float3 toEye = eyeAf.anchorWorldPos - camEye;
                        const float viewZ = dot(toEye, fwd);
                        if (std::isfinite(viewZ) && viewZ > 0.1f) {
                            focusM = viewZ;
                        }
                    }
                    if (f == 0u) {
                        dof->properties["focusDistanceM"] = focusM;
                    } else {
                        (void)g.setNodeRuntimeProperty(dof->id, "focusDistanceM", focusM);
                    }
                }
            }
            if (f == 0u) {
                const int resetVal = static_cast<int>(idx + 1u);
                if (auto* sim = g.findNode("SimGuides")) { sim->properties["resetSerial"] = resetVal; }
                if (auto* res = g.findNode("Resolve")) { res->properties["resetSerial"] = resetVal; }
                if (auto* fc = g.findNode("FringeComposite")) { fc->properties["resetSerial"] = resetVal; }
                g.markDirty();
            }
            const bool readback = (f == kWarmFrames - 1u);
            if (!preview.render(g, kWidth, kHeight, "FinalBlit.color", readback)) {
                spdlog::error("[M54CHandIK] {} render failed: {}", shot.name, preview.lastLog());
                return 1;
            }
            std::vector<RenderGraphExecutionStats> stats;
            if (preview.collectCompletedGpuExecutionStats().transform([&](auto v) { stats = std::move(v); }) && !stats.empty()) {
                lastGpuMs = stats.back().gpuMilliseconds;
            }
        }

        writeRgba8Ppm(outDir / (std::string(shot.name) + ".ppm"), preview.pixels(), kWidth, kHeight);
        const CharacterRigStatus st = rig->status();
        shotsJson.push_back({
            {"shot", shot.name},
            {"desc", shot.desc},
            {"rootPos", {st.rootWorldPosition.x, st.rootWorldPosition.y, st.rootWorldPosition.z}},
            {"rootYawDeg", st.rootWorldHeadingYawDeg},
            {"handIkActive", st.handIkActive},
            {"handrailActive", st.handrailContactActive},
            {"handrailSide", st.handrailActiveSide},
            {"leftArmW", st.leftArmIkWeight},
            {"rightArmW", st.rightArmIkWeight},
            {"leftErrMm", st.leftHandTargetErrMm},
            {"rightErrMm", st.rightHandTargetErrMm},
            {"leftTwistDeg", st.leftForearmTwistDeg},
            {"rightTwistDeg", st.rightForearmTwistDeg},
            {"propPreset", characterHandheldPropPresetName(st.activeHandheldProp)},
            {"propAttached", st.propAttachedActive},
            {"pendulumDeg", st.propPendulumSwingDeg},
            {"secondaryErrMm", st.propSecondaryGripErrMm},
            {"animEvalUs", st.lastAnimEvalMicroseconds},
            {"gpuMs", lastGpuMs},
        });
        spdlog::info(
            "[M54CHandIK] {:44s} | Rail={}({}) | L:w={:.2f} e={:.2f}mm tw={:+.1f}d | R:w={:.2f} e={:.2f}mm tw={:+.1f}d | Prop={} pend={:.1f}d 2nd={:.2f}mm | GPU={:.2f}ms",
            shot.name,
            st.handrailContactActive ? "ON" : "off",
            st.handrailActiveSide == 0 ? "L" : (st.handrailActiveSide == 1 ? "R" : "-"),
            st.leftArmIkWeight, st.leftHandTargetErrMm, st.leftForearmTwistDeg,
            st.rightArmIkWeight, st.rightHandTargetErrMm, st.rightForearmTwistDeg,
            characterHandheldPropPresetName(st.activeHandheldProp),
            st.propPendulumSwingDeg,
            st.propSecondaryGripErrMm,
            lastGpuMs);
    }

    const CharacterRigStatus finalSt = rig->status();
    const nlohmann::json fullReport = {
        {"scene", resolvedScene.filename().string()},
        {"sampleId", sampleId},
        {"handrailDetected", finalSt.handrailDetected},
        {"hasLanternProp", finalSt.hasLanternProp},
        {"hasStaffProp", finalSt.hasStaffProp},
        {"handInteractionAudit", auditJson},
        {"shots", shotsJson},
    };
    std::ofstream repOut(outDir / "m54c_hand_ik_report.json", std::ios::trunc);
    repOut << fullReport.dump(2) << "\n";
    spdlog::info("[M54CHandIK] Completed 4x 60Hz Dual-Arm IK / Handrail / Props audits + 8 RTX 5070 Ti shots -> {}", outDir.string());
    return 0;
}

int runM55AInertialAndWarpingShowcaseCapture(
    const std::string& sampleId,
    const std::string& explicitScenePath,
    const std::string& hdriOverride,
    const metallic::render::CharacterRigRuntimeControls& baseRigControls,
    const metallic::render::StudioLightingControls& studioLighting,
    const std::filesystem::path& outDir,
    const DLSSSROverrides& dlssOverrides)
{
    using namespace metallic;
    using namespace metallic::render;

    std::string log;
    RenderSampleLoadResult sample;
    if (!loadBuiltInRenderSample(sampleId, sample, log)) {
        spdlog::error("[M55AInertial] Failed to load sample '{}': {}", sampleId, log);
        return 1;
    }
    if (!explicitScenePath.empty() && !setRenderSampleScenePath(sample, explicitScenePath, log)) {
        spdlog::error("[M55AInertial] Failed to override scene '{}': {}", explicitScenePath, log);
        return 1;
    }

    const std::filesystem::path resolvedScene = resolveProjectPath(sample.desc.scenePath);
    scene::SceneDocument document;
    if (!document.load(resolvedScene)) {
        spdlog::error("[M55AInertial] Failed to load scene: {}", resolvedScene.string());
        return 1;
    }
    if (!hdriOverride.empty()) {
        auto env = document.environment();
        env.path = resolveProjectPath(hdriOverride);
        env.enabled = true;
        document.setEnvironment(env);
    }

    const auto taskInit = task::initializeTaskSystem({});
    if (!taskInit) { return 1; }
    struct TaskGuard { ~TaskGuard() { task::shutdownTaskSystem(); } } taskGuard;
    if (!SDL_Init(SDL_INIT_VIDEO)) { return 1; }
    struct SDLGuard { ~SDLGuard() { SDL_Quit(); } } sdlGuard;

    constexpr uint32_t kWidth = 1920u;
    constexpr uint32_t kHeight = 1080u;
    constexpr uint32_t kWarmFrames = 18u;
    constexpr float kDt = 1.0f / 60.0f;

    CharacterRigRuntimeControls initRig = baseRigControls;
    initRig.enabled = true;
    initRig.ozzAnimationEnabled = true;
    initRig.ozzTwoBoneIkEnabled = true;
    initRig.ozzAimIkEnabled = true;
    initRig.ozzFootLockEnabled = true;
    initRig.ozzFootAnkleAlignEnabled = true;
    initRig.terrainAdaptationEnabled = true;
    initRig.terrainMode = CharacterTerrainMode::AutoScene;
    initRig.handIkEnabled = true;
    initRig.handrailContactEnabled = true;
    initRig.inertialPostureEnabled = true;
    initRig.strideWarpingEnabled = true;
    initRig.orientationWarpingEnabled = true;
    initRig.turnInPlaceEnabled = true;
    initRig.posePreset = CharacterPosePreset::AnimationStateMachine;
    initRig.animTargetState = CharacterAnimStateId::Walk;
    initRig.animTimelinePreset = CharacterAnimTimelinePreset::Off;
    initRig.fixedTimeSeconds = -1.0f;
    initRig.fixedStepDeltaSeconds = kDt;

    RenderGraphPreviewRenderer preview;
    if (!preview.subsystemHost()->configure<EnvironmentLightingSubsystem>(
            {.initialDecodeTimeoutMilliseconds = 15000}, log)) {
        spdlog::error("[M55AInertial] Configure EnvironmentLightingSubsystem failed: {}", log);
        return 1;
    }
    if (!preview.subsystemHost()->configure<CharacterRigSubsystem>(
            {.initialControls = initRig}, log)) {
        spdlog::error("[M55AInertial] Configure CharacterRigSubsystem failed: {}", log);
        return 1;
    }
    if (!preview.initialize(false, true, false, false, {}, sample.desc.requiresStreamline)) {
        spdlog::error("[M55AInertial] Preview init failed: {}", preview.lastLog());
        return 1;
    }
    preview.bindRuntimeScene(&document);
    preview.setEnvironment(document.environment());
    preview.setLighting(document.lighting());

    float liftY = 0.0f;
    if (!document.sources().empty()) {
        const float ty = document.sources().front().mountMatrix.a13;
        if (std::isfinite(ty) && ty > 0.0f && ty <= 0.35f) {
            liftY = ty;
        }
    }

    auto applyLightingPreset = [&](StudioLightingPreset preset, float azDeg, float exposureEv) {
        StudioLightingControls lc = studioLighting;
        lc.preset = preset;
        lc.rigAzimuthOffsetDeg = azDeg;
        lc.exposureOffsetEV = exposureEv;
        scene::LightingSettings evalLighting;
        scene::EnvironmentSettings evalEnv;
        evaluateStudioLightingPreset(lc, document.lighting(), document.environment(), liftY, evalLighting, evalEnv);
        preview.setLighting(evalLighting);
        preview.setEnvironment(evalEnv);
    };
    applyLightingPreset(StudioLightingPreset::DualRimWarmCool, 22.0f, 0.0f);

    // Bootstrap 1 frame to initialize skeleton, ozz masks, walkable terrain grid, handrail & props
    {
        CharacterCameraControls bootCamCtrl{};
        bootCamCtrl.activePreset = CharacterCameraPreset::FullBodyFront;
        bootCamCtrl.focalLengthMm = 50.0f;
        const nlohmann::json bootCam = evaluateCharacterCameraPreset(bootCamCtrl, liftY, true);
        RenderView bootView;
        (void)bootView.setCameraProperties(bootCam);
        (void)bootView.setRenderResolution(kWidth, kHeight);
        bootView.setAdaptiveResolution(false);
        preview.bindRenderView(&bootView);
        RenderGraph bootG = sample.graph;
        if (auto* vb = bootG.findNode("VBuffer")) { vb->properties["camera"] = bootCam; }
        if (auto* st = bootG.findNode("Strands")) { st->properties["camera"] = bootCam; }
        if (auto* as = bootG.findNode("SceneAS")) { as->properties["camera"] = bootCam; }
        bootG.markDirty();
        if (!preview.render(bootG, kWidth, kHeight, "FinalBlit.color", false)) {
            spdlog::error("[M55AInertial] Bootstrap frame failed: {}", preview.lastLog());
            return 1;
        }
    }

    auto* rig = preview.subsystemHost()->get<CharacterRigSubsystem>();
    if (!rig || !rig->hasActiveRig()) {
        spdlog::error("[M55AInertial] CharacterRigSubsystem unavailable.");
        return 1;
    }

    std::error_code mkEc;
    std::filesystem::create_directories(outDir, mkEc);

    // ========================================================================
    // Phase 1: 4-Case 60Hz Quantitative Inertial / Warping / Turn-in-Place Audit
    // ========================================================================
    const auto auditCases = rig->runM55AInertialAndWarpingAudit();
    nlohmann::json auditJson = nlohmann::json::array();
    for (const auto& ac : auditCases) {
        nlohmann::json trace = nlohmann::json::array();
        for (const auto& fr : ac.frames) {
            trace.push_back({
                {"t", fr.timeSec},
                {"x", fr.posX},
                {"y", fr.posY},
                {"z", fr.posZ},
                {"yawDeg", fr.rootYawDeg},
                {"speedMps", fr.speedMps},
                {"accelFwd", fr.accelFwdMps2},
                {"centripetalLat", fr.centripetalLatMps2},
                {"leanPitchDeg", fr.leanPitchDeg},
                {"bankRollDeg", fr.bankRollDeg},
                {"expectedBankDeg", fr.expectedBankDeg},
                {"slopePitchDeg", fr.slopePitchDeg},
                {"strideScale", fr.strideScale},
                {"orientWarpYawDeg", fr.orientWarpYawDeg},
                {"footSlideMm", fr.footSlideMm},
                {"footErrMm", fr.footErrMm},
                {"camYawErrDeg", fr.camYawErrDeg},
                {"turnInPlaceActive", fr.turnInPlaceActive},
            });
        }
        auditJson.push_back({
            {"label", ac.label},
            {"frameCount", ac.frameCount},
            {"durationSec", ac.durationSec},
            {"minLeanPitchDeg", ac.minLeanPitchDeg},
            {"maxLeanPitchDeg", ac.maxLeanPitchDeg},
            {"maxAbsBankRollDeg", ac.maxAbsBankRollDeg},
            {"meanBankPhysicsErrDeg", ac.meanBankPhysicsErrDeg},
            {"maxOrientWarpYawDeg", ac.maxOrientWarpYawDeg},
            {"minStrideScale", ac.minStrideScale},
            {"maxStrideScale", ac.maxStrideScale},
            {"measuredStrideRatio", ac.measuredStrideRatio},
            {"totalStanceSlideMm", ac.totalStanceSlideMm},
            {"maxFootErrMm", ac.maxFootErrMm},
            {"turnInPlaceTriggers", ac.turnInPlaceTriggers},
            {"finalCamYawErrDeg", ac.finalCamYawErrDeg},
            {"meanEvalUs", ac.meanEvalUs},
            {"frames", std::move(trace)},
        });
        spdlog::info(
            "[M55AInertial][Audit] {:38s} | Pitch:[{:+.1f},{:+.1f}]d | MaxBank:{:.1f}d (physErr:{:.2f}d) | Orient:{:.1f}d | StrideRatio:{:.2f}x | Slide:{:.1f}mm | TiP:{} (endErr:{:.1f}d) | {:.1f}us/f",
            ac.label,
            ac.minLeanPitchDeg, ac.maxLeanPitchDeg,
            ac.maxAbsBankRollDeg, ac.meanBankPhysicsErrDeg,
            ac.maxOrientWarpYawDeg,
            ac.measuredStrideRatio,
            ac.totalStanceSlideMm,
            ac.turnInPlaceTriggers, ac.finalCamYawErrDeg,
            ac.meanEvalUs);
    }

    // ========================================================================
    // Phase 2: 8-Shot 1080p RTX 5070 Ti Visual Verification Suite
    // ========================================================================
    struct M55AShot {
        const char* name;
        const char* desc;
        CharacterRootMotionMode rootMode;
        CharacterTerrainMode terrainMode;
        CharacterAnimStateId initialState;
        float3 startPos;
        float startYawDeg;
        float simDurationSec;
        float speedScale;
        float circleRadiusM;
        bool inertialOn;
        float inertialStrength;
        bool strideWarpOn;
        bool orientWarpOn;
        bool turnInPlaceOn;
        float turnInPlaceOrbitAtSec;  // >= 0 triggers camera orbit jump to orbitAzimuthDeg at this time
        bool handrailOn;
        CharacterHandheldPropPreset propPreset;
        CharacterFacialPerformancePreset facialPerf;
        StudioLightingPreset lightingPreset;
        float lightAzDeg;
        float exposureEv;
        CharacterCameraPreset camPreset;
        float focalMm;
        float orbitAzimuthDeg;
        float orbitElevationDeg;
        float distanceScale;
        float targetHeightOffsetM;
        float3 extraTargetWorldOffset;
        bool followRoot;
        bool followHeading;
        bool dofEnabled;
        float dofFstop;
    };

    const std::array<M55AShot, 8> shots = {{
        {
            "01_CircleRun_Bank_OFF_Baseline",
            "Circular Run (R=1.50m) | M5.5A OFF Baseline (Rigid Vertical Torso, No Curve Banking)",
            CharacterRootMotionMode::CircularShowcase, CharacterTerrainMode::AutoScene, CharacterAnimStateId::Run,
            float3(1.45f, 0.0f, -0.45f), 18.0f, 0.68f, 1.0f, 1.50f,
            false, 0.0f, false, false, false, -1.0f,
            false, CharacterHandheldPropPreset::None, CharacterFacialPerformancePreset::Off,
            StudioLightingPreset::SoftboxBeauty, 24.0f, 0.0f,
            CharacterCameraPreset::FullBodyFront, 50.0f, 22.0f, 4.0f, 0.94f, 0.04f, float3(0.0f),
            true, true, false, 2.8f,
        },
        {
            "02_CircleRun_Bank_OrientWarp_ON",
            "Circular Run (R=1.50m) | M5.5A ON: Physical Centripetal Curve Bank + Orient Warp S-Twist + Level Gaze",
            CharacterRootMotionMode::CircularShowcase, CharacterTerrainMode::AutoScene, CharacterAnimStateId::Run,
            float3(1.45f, 0.0f, -0.45f), 18.0f, 0.68f, 1.0f, 1.50f,
            true, 1.08f, true, true, false, -1.0f,
            false, CharacterHandheldPropPreset::None, CharacterFacialPerformancePreset::Off,
            StudioLightingPreset::SoftboxBeauty, 24.0f, 0.0f,
            CharacterCameraPreset::FullBodyFront, 50.0f, 22.0f, 4.0f, 0.94f, 0.04f, float3(0.0f),
            true, true, false, 2.8f,
        },
        {
            "03_Ramp14_Uphill_ForwardLean_ON",
            "Climbing +14 deg Stone Ramp | Forward Uphill COM Lean + Level Horizon Gaze + Right Brass Handrail",
            CharacterRootMotionMode::RunwayCatwalk, CharacterTerrainMode::AutoScene, CharacterAnimStateId::Walk,
            float3(0.0f, 0.0f, 0.0f), 0.0f, 1.35f, 1.0f, 1.35f,
            true, 1.15f, true, true, false, -1.0f,
            true, CharacterHandheldPropPreset::None, CharacterFacialPerformancePreset::Off,
            StudioLightingPreset::DualRimWarmCool, 20.0f, 0.0f,
            CharacterCameraPreset::FullBodyFront, 50.0f, -72.0f, 4.0f, 0.96f, 0.04f, float3(0.0f),
            true, false, false, 2.8f,
        },
        {
            "04_Ramp14_Downhill_BrakeBrace_ON",
            "Descending -14 deg Stone Ramp | Backward Downhill Braking Brace + Left Brass Handrail + 3D Ankle Pitch",
            CharacterRootMotionMode::FreeLocomotion, CharacterTerrainMode::AutoScene, CharacterAnimStateId::Walk,
            float3(0.0f, 0.0f, 2.02f), 180.0f, 1.10f, 1.0f, 1.35f,
            true, 1.15f, true, true, false, -1.0f,
            true, CharacterHandheldPropPreset::None, CharacterFacialPerformancePreset::Off,
            StudioLightingPreset::DualRimWarmCool, -155.0f, 0.0f,
            CharacterCameraPreset::FullBodyFront, 50.0f, 72.0f, 4.0f, 0.96f, 0.04f, float3(0.0f),
            true, true, false, 2.8f,
        },
        {
            "05_StrideWarp_SlowStroll_055x",
            "Stride Warping 0.55x Slow Stroll | Compact Speed-Matched Foot Trajectory + Zero Ground Skate",
            CharacterRootMotionMode::FreeLocomotion, CharacterTerrainMode::AutoScene, CharacterAnimStateId::Walk,
            float3(0.55f, 0.0f, 0.00f), 90.0f, 1.08f, 0.55f, 1.35f,
            true, 1.0f, true, true, false, -1.0f,
            false, CharacterHandheldPropPreset::None, CharacterFacialPerformancePreset::Off,
            StudioLightingPreset::SoftboxBeauty, 16.0f, 0.0f,
            CharacterCameraPreset::FullBodyFront, 50.0f, 0.0f, 3.0f, 0.94f, 0.02f, float3(0.0f),
            true, false, false, 2.8f,
        },
        {
            "06_StrideWarp_BriskStride_145x",
            "Stride Warping 1.45x Brisk Stride | Extended Athletic Stride + Adaptive Pelvis Drop + Zero Skate",
            CharacterRootMotionMode::FreeLocomotion, CharacterTerrainMode::AutoScene, CharacterAnimStateId::Walk,
            float3(0.18f, 0.0f, 0.00f), 90.0f, 1.08f, 1.45f, 1.35f,
            true, 1.0f, true, true, false, -1.0f,
            false, CharacterHandheldPropPreset::None, CharacterFacialPerformancePreset::Off,
            StudioLightingPreset::SoftboxBeauty, 16.0f, 0.0f,
            CharacterCameraPreset::FullBodyFront, 50.0f, 0.0f, 3.0f, 0.94f, 0.02f, float3(0.0f),
            true, false, false, 2.8f,
        },
        {
            "07_Idle_AutoTurnInPlace_PivotStep",
            "Idle Camera Orbit (+108 deg) | Auto Turn-in-Place Mid-Pivot Step + Locked Stance Boot + Leading Gaze",
            CharacterRootMotionMode::InPlace, CharacterTerrainMode::AutoScene, CharacterAnimStateId::Idle,
            float3(0.0f, 0.0f, 0.0f), 0.0f, 1.02f, 1.0f, 1.35f,
            true, 1.0f, false, true, true, 0.10f,
            false, CharacterHandheldPropPreset::None, CharacterFacialPerformancePreset::Off,
            StudioLightingPreset::DualRimWarmCool, 65.0f, 0.0f,
            CharacterCameraPreset::FullBodyFront, 50.0f, 108.0f, 5.0f, 0.94f, 0.02f, float3(0.0f),
            false, false, false, 2.8f,
        },
        {
            "08_Hero_PropCounter_Bank_Handrail_FullStack",
            "Full-Stack M5.5A Hero | Weighted Lantern Spine Counter-Balance + Uphill Lean + Handrail + Facial + f/2.8 DoF",
            CharacterRootMotionMode::RunwayCatwalk, CharacterTerrainMode::AutoScene, CharacterAnimStateId::Walk,
            float3(0.0f, 0.0f, 0.0f), 0.0f, 1.35f, 1.0f, 1.35f,
            true, 1.15f, true, true, false, -1.0f,
            true, CharacterHandheldPropPreset::BrassLanternLeft, CharacterFacialPerformancePreset::RunwayCoPerformance,
            StudioLightingPreset::DramaticSideRim, 22.0f, -0.20f,
            CharacterCameraPreset::FullBodyFront, 50.0f, -24.0f, 3.5f, 0.94f, 0.04f, float3(0.0f, 0.0f, 0.04f),
            true, false, true, 2.8f,
        },
    }};

    nlohmann::json shotsJson = nlohmann::json::array();
    for (size_t idx = 0u; idx < shots.size(); ++idx) {
        const auto& shot = shots[idx];
        applyLightingPreset(shot.lightingPreset, shot.lightAzDeg, shot.exposureEv);

        CharacterRigRuntimeControls rc = baseRigControls;
        rc.enabled = true;
        rc.posePreset = CharacterPosePreset::AnimationStateMachine;
        rc.animTimelinePreset = CharacterAnimTimelinePreset::Off;
        rc.animTargetState = shot.initialState;
        rc.animApplyTurnRootYaw = true;
        rc.animTimelineSyncExpressions = true;
        rc.ozzAnimationEnabled = true;
        rc.ozzPartialMask = CharacterOzzPartialMask::Off;
        rc.ozzAdditiveLayerEnabled = false;
        rc.ozzTwoBoneIkEnabled = true;
        rc.ozzLegIkSoften = 0.97f;
        rc.ozzAimIkEnabled = true;
        rc.ozzFootLockEnabled = true;
        rc.ozzFootLockWeight = 1.0f;
        rc.ozzFootAnkleAlignEnabled = true;
        rc.ozzFootAnkleAlignStrength = 0.88f;
        rc.ozzFootPelvisDropMaxM = 0.035f;
        rc.rootMotionMode = shot.rootMode;
        rc.rootMotionSpeedScale = shot.speedScale;
        rc.rootMotionRunwayLengthM = 4.4f;
        rc.rootMotionCircleRadiusM = shot.circleRadiusM;
        rc.rootMotionCircleClockwise = false;
        rc.rootMotionTurnHoldSec = 1.4f;
        rc.terrainAdaptationEnabled = (shot.terrainMode != CharacterTerrainMode::FlatFloor);
        rc.terrainMode = shot.terrainMode;
        rc.terrainNormalAlignStrength = 0.92f;
        rc.terrainMaxSlopeDeg = 32.0f;
        rc.terrainMaxPelvisDropM = 0.16f;
        rc.handIkEnabled = true;
        rc.armIkSoften = 0.96f;
        rc.armClavicleLeadWeight = 0.24f;
        rc.forearmTwistDistribution = 1.0f;
        rc.handrailContactEnabled = shot.handrailOn;
        rc.handrailContactWeight = 1.0f;
        rc.handheldPropPreset = shot.propPreset;
        rc.propPendulumEnabled = true;
        rc.propPendulumAmplitude = 1.15f;
        rc.propTwoHandedIkEnabled = true;
        rc.worldReachEnabled = false;
        rc.inertialPostureEnabled = shot.inertialOn;
        rc.inertialPostureStrength = shot.inertialStrength;
        rc.inertialMaxPitchDeg = 16.0f;
        rc.inertialMaxBankDeg = 18.0f;
        rc.inertialSlopeLeanGain = 0.56f;
        rc.inertialPropCounterGain = 1.15f;
        rc.strideWarpingEnabled = shot.strideWarpOn;
        rc.strideWarpStrength = 1.0f;
        rc.orientationWarpingEnabled = shot.orientWarpOn;
        rc.orientationWarpMaxDeg = 22.0f;
        rc.turnInPlaceEnabled = shot.turnInPlaceOn;
        rc.turnInPlaceTriggerDeg = 62.0f;
        rc.turnInPlaceDwellSec = 0.18f;
        rc.legIkEnabled = true;
        rc.clipFloorContactIk = true;
        rc.clipAdditiveBreathing = true;
        rc.breathingEnabled = true;
        rc.idleMicroMotionEnabled = false;
        rc.clipPlaying = true;
        rc.clipLoop = true;
        rc.clipPlaybackSpeed = 1.0f;
        rc.facialAnimationEnabled = true;
        rc.rigLogicEnabled = true;
        rc.dynamicWrinklesEnabled = true;
        rc.eyeOpticsEnabled = true;
        rc.tearLineWetnessEnabled = true;
        rc.cheekBlushEnabled = true;
        rc.autoBlinkEnabled = false;
        rc.eyeMicroSaccadesEnabled = false;
        rc.eyeGazeMode = CharacterEyeGazeMode::LookAtCamera;
        rc.headGazeFollowEnabled = true;
        rc.headGazeFollowWeight = 0.72f;
        rc.headGazeSmoothingSec = 0.14f;
        rc.facialPerformancePreset = shot.facialPerf;
        rc.facialPerformanceSyncBodyTimeline = false;
        rc.facialPerformanceSpeechEnabled = true;
        rc.facialPerformanceHeadGazeAccents = true;
        rc.facialPerformancePlaying = (shot.facialPerf != CharacterFacialPerformancePreset::Off);
        rc.facialPerformanceIntensity = 1.0f;
        rc.facialPerformanceSpeechIntensity = 0.85f;
        rc.smpPhysicsEnabled = true;
        rc.smpWindStrength = 0.20f;
        rc.softBodyEnabled = true;
        rc.fixedTimeSeconds = -1.0f;
        rc.fixedStepDeltaSeconds = kDt;

        rig->setControls(rc);
        rig->resetAnimationHistory();
        rig->resetRootMotionPose();
        rig->resetFacialMorphWeights();
        rig->resetRigLogicGuiControls();
        rig->setRootMotionMode(shot.rootMode, /*resetOrigin=*/true);
        (void)rig->requestAnimState(shot.initialState, 0.0f, true);
        if (length(shot.startPos) > 1e-4f || std::abs(shot.startYawDeg) > 1e-4f) {
            rig->setRootWorldPose(shot.startPos, shot.startYawDeg, /*resetVelocity=*/true);
        }
        rig->setFacialPerformancePreset(shot.facialPerf, /*resetTime=*/true);
        if (shot.facialPerf == CharacterFacialPerformancePreset::Off) {
            rig->applyFacialExpressionPreset(CharacterFacialExpressionPreset::SoftSmile);
        }

        CharacterCameraControls camCtrl{};
        camCtrl.activePreset = shot.camPreset;
        camCtrl.focalLengthMm = shot.focalMm;
        camCtrl.orbitAzimuthOffsetDeg = shot.orbitAzimuthDeg;
        camCtrl.orbitElevationOffsetDeg = shot.orbitElevationDeg;
        camCtrl.distanceScale = shot.distanceScale;
        camCtrl.targetHeightOffsetM = shot.targetHeightOffsetM;
        camCtrl.followCharacterRoot = shot.followRoot;
        camCtrl.followCharacterHeading = shot.followHeading;
        camCtrl.followDampingTauSec = 0.14f;

        const uint32_t totalSimFrames = std::max(kWarmFrames, static_cast<uint32_t>(std::round(shot.simDurationSec / kDt)));
        const uint32_t preStepFrames = totalSimFrames - kWarmFrames;

        float3 smoothedCamRoot(0.0f, 0.0f, 0.0f);
        float smoothedCamYaw = 0.0f;
        bool camInit = false;

        auto updateDampedCameraJson = [&](bool snap, float simTimeNow) -> nlohmann::json {
            const float3 liveRoot = rig->liveRootWorldOffset();
            const float liveYaw = rig->liveRootWorldHeadingYawDeg();
            if (snap || !camInit || camCtrl.followDampingTauSec <= 1e-4f) {
                smoothedCamRoot = liveRoot;
                smoothedCamYaw = liveYaw;
                camInit = true;
            } else {
                const float alpha = 1.0f - std::exp(-kDt / std::clamp(camCtrl.followDampingTauSec, 0.01f, 1.0f));
                smoothedCamRoot = smoothedCamRoot + (liveRoot - smoothedCamRoot) * alpha;
                const float err = wrapAngleDeg180(liveYaw - smoothedCamYaw);
                smoothedCamYaw = wrapAngleDeg180(smoothedCamYaw + err * alpha);
            }
            CharacterCameraControls effCam = camCtrl;
            if (shot.turnInPlaceOrbitAtSec >= 0.0f && simTimeNow < shot.turnInPlaceOrbitAtSec) {
                effCam.orbitAzimuthOffsetDeg = 0.0f;
            }
            const std::array<double, 3> rootOff{
                static_cast<double>(smoothedCamRoot.x + shot.extraTargetWorldOffset.x),
                static_cast<double>(smoothedCamRoot.y + shot.extraTargetWorldOffset.y),
                static_cast<double>(smoothedCamRoot.z + shot.extraTargetWorldOffset.z),
            };
            return evaluateCharacterCameraPreset(effCam, liftY, /*isMetricFullBody=*/true, rootOff, static_cast<double>(smoothedCamYaw));
        };

        for (uint32_t pf = 0u; pf < preStepFrames; ++pf) {
            const float simTimeNow = static_cast<float>(pf) * kDt;
            const nlohmann::json stepCam = updateDampedCameraJson(pf == 0u, simTimeNow);
            if (stepCam.contains("eye") && stepCam["eye"].is_array() && stepCam["eye"].size() == 3u) {
                rig->setGazeCameraWorldPos(float3(
                    stepCam["eye"][0].get<float>(),
                    stepCam["eye"][1].get<float>(),
                    stepCam["eye"][2].get<float>()));
            }
            rig->advanceDeterministicPose(kDt);
        }

        RenderView view;
        if (!view.setRenderResolution(kWidth, kHeight)) {
            spdlog::error("[M55AInertial] Failed to configure RenderView for {}", shot.name);
            return 1;
        }
        view.setAdaptiveResolution(false);
        preview.bindRenderView(&view);

        RenderGraph g = sample.graph;
        applyDlssSrOverrides(g, dlssOverrides);
        if (auto* dof = g.findNode(kDepthOfFieldGraphNodeName)) {
            dof->properties["enabled"] = shot.dofEnabled;
            dof->properties["fStop"] = shot.dofFstop;
            dof->properties["focalLengthMm"] = shot.focalMm;
            dof->properties["maxBlurRadiusPx"] = 28.0f;
            dof->properties["bokehHighlightBoost"] = 0.35f;
        }

        double lastGpuMs = 0.0;
        for (uint32_t f = 0u; f < kWarmFrames; ++f) {
            const float simTimeNow = static_cast<float>(preStepFrames + f) * kDt;
            const nlohmann::json cam = updateDampedCameraJson(f == 0u && preStepFrames == 0u, simTimeNow);
            const float3 camEye(
                cam["eye"][0].get<float>(),
                cam["eye"][1].get<float>(),
                cam["eye"][2].get<float>());
            const float3 camCenter(
                cam["center"][0].get<float>(),
                cam["center"][1].get<float>(),
                cam["center"][2].get<float>());
            rig->setGazeCameraWorldPos(camEye);

            (void)view.setCameraProperties(cam);
            if (f == 0u) {
                view.cameraCut();
                if (auto* vb = g.findNode("VBuffer")) { vb->properties["camera"] = cam; vb->properties["temporalJitter"] = true; }
                if (auto* st = g.findNode("Strands")) { st->properties["camera"] = cam; st->properties["rasterMode"] = "meshShader"; st->properties["temporalJitter"] = true; }
                if (auto* as = g.findNode("SceneAS")) { as->properties["camera"] = cam; }
            }
            if (shot.dofEnabled) {
                if (auto* dof = g.findNode(kDepthOfFieldGraphNodeName)) {
                    const float3 delta = camCenter - camEye;
                    const float cDist = std::max(length(delta), 0.1f);
                    const float3 fwd = delta * (1.0f / cDist);
                    float focusM = cDist;
                    CharacterEyeAutoFocusResult eyeAf{};
                    if (rig->getLiveEyeAutoFocusWorldPos(&document, camEye, fwd, eyeAf)) {
                        const float3 toEye = eyeAf.anchorWorldPos - camEye;
                        const float viewZ = dot(toEye, fwd);
                        if (std::isfinite(viewZ) && viewZ > 0.1f) {
                            focusM = viewZ;
                        }
                    }
                    if (f == 0u) {
                        dof->properties["focusDistanceM"] = focusM;
                    } else {
                        (void)g.setNodeRuntimeProperty(dof->id, "focusDistanceM", focusM);
                    }
                }
            }
            if (f == 0u) {
                const int resetVal = static_cast<int>(idx + 1u);
                if (auto* sim = g.findNode("SimGuides")) { sim->properties["resetSerial"] = resetVal; }
                if (auto* res = g.findNode("Resolve")) { res->properties["resetSerial"] = resetVal; }
                if (auto* fc = g.findNode("FringeComposite")) { fc->properties["resetSerial"] = resetVal; }
                g.markDirty();
            }
            const bool readback = (f == kWarmFrames - 1u);
            if (!preview.render(g, kWidth, kHeight, "FinalBlit.color", readback)) {
                spdlog::error("[M55AInertial] {} render failed: {}", shot.name, preview.lastLog());
                return 1;
            }
            std::vector<RenderGraphExecutionStats> stats;
            if (preview.collectCompletedGpuExecutionStats().transform([&](auto v) { stats = std::move(v); }) && !stats.empty()) {
                lastGpuMs = stats.back().gpuMilliseconds;
            }
        }

        writeRgba8Ppm(outDir / (std::string(shot.name) + ".ppm"), preview.pixels(), kWidth, kHeight);
        const CharacterRigStatus st = rig->status();
        shotsJson.push_back({
            {"shot", shot.name},
            {"desc", shot.desc},
            {"rootPos", {st.rootWorldPosition.x, st.rootWorldPosition.y, st.rootWorldPosition.z}},
            {"rootYawDeg", st.rootWorldHeadingYawDeg},
            {"rootSpeedMps", st.rootWorldSpeedMps},
            {"inertialActive", st.inertialPostureActive},
            {"leanPitchDeg", st.inertialLeanPitchDeg},
            {"bankRollDeg", st.inertialBankRollDeg},
            {"slopePitchDeg", st.inertialSlopePitchDeg},
            {"comShiftMm", st.inertialComShiftMm},
            {"strideWarpActive", st.strideWarpingActive},
            {"strideScale", st.strideWarpEffectiveScale},
            {"orientWarpActive", st.orientationWarpingActive},
            {"orientWarpYawDeg", st.orientationWarpYawDeg},
            {"turnInPlaceActive", st.turnInPlaceActive},
            {"turnInPlaceYawErrDeg", st.turnInPlaceYawErrDeg},
            {"turnInPlaceCount", st.turnInPlaceTriggerCount},
            {"handrailActive", st.handrailContactActive},
            {"handrailSide", st.handrailActiveSide},
            {"propPreset", characterHandheldPropPresetName(st.activeHandheldProp)},
            {"animState", characterAnimStateDisplayName(st.animCurrentState)},
            {"animEvalUs", st.lastAnimEvalMicroseconds},
            {"gpuMs", lastGpuMs},
        });
        spdlog::info(
            "[M55AInertial] {:44s} | Pitch:{:+.1f}d Bank:{:+.1f}d Slope:{:+.1f}d | Stride:{:.2f}x Orient:{:+.1f}d | TiP:{}({}) | Rail:{} | GPU={:.2f}ms",
            shot.name,
            st.inertialLeanPitchDeg, st.inertialBankRollDeg, st.inertialSlopePitchDeg,
            st.strideWarpEffectiveScale, st.orientationWarpYawDeg,
            st.turnInPlaceActive ? "PIVOT" : "idle", st.turnInPlaceTriggerCount,
            st.handrailContactActive ? "ON" : "off",
            lastGpuMs);
    }

    const nlohmann::json fullReport = {
        {"scene", resolvedScene.filename().string()},
        {"sampleId", sampleId},
        {"inertialWarpingAudit", auditJson},
        {"shots", shotsJson},
    };
    std::ofstream repOut(outDir / "m55a_inertial_warp_report.json", std::ios::trunc);
    repOut << fullReport.dump(2) << "\n";
    spdlog::info("[M55AInertial] Completed 4x 60Hz Inertial/Warping/Turn-in-Place audits + 8 RTX 5070 Ti shots -> {}", outDir.string());
    return 0;
}

int runM55BPropInteractionShowcaseCapture(
    const std::string& sampleId,
    const std::string& explicitScenePath,
    const std::string& hdriOverride,
    const metallic::render::CharacterRigRuntimeControls& baseRigControls,
    const metallic::render::StudioLightingControls& studioLighting,
    const std::filesystem::path& outDir,
    const DLSSSROverrides& dlssOverrides)
{
    using namespace metallic;
    using namespace metallic::render;

    std::string log;
    RenderSampleLoadResult sample;
    if (!loadBuiltInRenderSample(sampleId, sample, log)) {
        spdlog::error("[M55BPropInteract] Failed to load sample '{}': {}", sampleId, log);
        return 1;
    }
    if (!explicitScenePath.empty() && !setRenderSampleScenePath(sample, explicitScenePath, log)) {
        spdlog::error("[M55BPropInteract] Failed to override scene '{}': {}", explicitScenePath, log);
        return 1;
    }

    const std::filesystem::path resolvedScene = resolveProjectPath(sample.desc.scenePath);
    scene::SceneDocument document;
    if (!document.load(resolvedScene)) {
        spdlog::error("[M55BPropInteract] Failed to load scene: {}", resolvedScene.string());
        return 1;
    }
    if (!hdriOverride.empty()) {
        auto env = document.environment();
        env.path = resolveProjectPath(hdriOverride);
        env.enabled = true;
        document.setEnvironment(env);
    }

    const auto taskInit = task::initializeTaskSystem({});
    if (!taskInit) { return 1; }
    struct TaskGuard { ~TaskGuard() { task::shutdownTaskSystem(); } } taskGuard;
    if (!SDL_Init(SDL_INIT_VIDEO)) { return 1; }
    struct SDLGuard { ~SDLGuard() { SDL_Quit(); } } sdlGuard;

    constexpr uint32_t kWidth = 1920u;
    constexpr uint32_t kHeight = 1080u;
    constexpr uint32_t kWarmFrames = 16u;
    constexpr float kDt = 1.0f / 60.0f;

    CharacterRigRuntimeControls initRig = baseRigControls;
    initRig.enabled = true;
    initRig.ozzAnimationEnabled = true;
    initRig.ozzTwoBoneIkEnabled = true;
    initRig.ozzAimIkEnabled = true;
    initRig.ozzFootLockEnabled = true;
    initRig.ozzFootAnkleAlignEnabled = true;
    initRig.terrainAdaptationEnabled = true;
    initRig.terrainMode = CharacterTerrainMode::AutoScene;
    initRig.handIkEnabled = true;
    initRig.handrailContactEnabled = true;
    initRig.inertialPostureEnabled = true;
    initRig.strideWarpingEnabled = true;
    initRig.orientationWarpingEnabled = true;
    initRig.turnInPlaceEnabled = false;
    initRig.posePreset = CharacterPosePreset::AnimationStateMachine;
    initRig.animTargetState = CharacterAnimStateId::Idle;
    initRig.animTimelinePreset = CharacterAnimTimelinePreset::Off;
    initRig.fixedTimeSeconds = -1.0f;
    initRig.fixedStepDeltaSeconds = kDt;

    RenderGraphPreviewRenderer preview;
    if (!preview.subsystemHost()->configure<EnvironmentLightingSubsystem>(
            {.initialDecodeTimeoutMilliseconds = 15000}, log)) {
        spdlog::error("[M55BPropInteract] Configure EnvironmentLightingSubsystem failed: {}", log);
        return 1;
    }
    if (!preview.subsystemHost()->configure<CharacterRigSubsystem>(
            {.initialControls = initRig}, log)) {
        spdlog::error("[M55BPropInteract] Configure CharacterRigSubsystem failed: {}", log);
        return 1;
    }
    if (!preview.initialize(false, true, false, false, {}, sample.desc.requiresStreamline)) {
        spdlog::error("[M55BPropInteract] Preview init failed: {}", preview.lastLog());
        return 1;
    }
    preview.bindRuntimeScene(&document);
    preview.setEnvironment(document.environment());
    preview.setLighting(document.lighting());

    float liftY = 0.0f;
    if (!document.sources().empty()) {
        const float ty = document.sources().front().mountMatrix.a13;
        if (std::isfinite(ty) && ty > 0.0f && ty <= 0.35f) {
            liftY = ty;
        }
    }

    auto applyLightingPreset = [&](StudioLightingPreset preset, float azDeg, float exposureEv) {
        StudioLightingControls lc = studioLighting;
        lc.preset = preset;
        lc.rigAzimuthOffsetDeg = azDeg;
        lc.exposureOffsetEV = exposureEv;
        scene::LightingSettings evalLighting;
        scene::EnvironmentSettings evalEnv;
        evaluateStudioLightingPreset(lc, document.lighting(), document.environment(), liftY, evalLighting, evalEnv);
        preview.setLighting(evalLighting);
        preview.setEnvironment(evalEnv);
    };
    applyLightingPreset(StudioLightingPreset::DramaticSideRim, 20.0f, -0.20f);

    // Bootstrap 1 frame so skeleton, ozz, walkable terrain, handrail, pedestals & props initialize
    {
        CharacterCameraControls bootCamCtrl{};
        bootCamCtrl.activePreset = CharacterCameraPreset::FullBodyFront;
        bootCamCtrl.focalLengthMm = 50.0f;
        const nlohmann::json bootCam = evaluateCharacterCameraPreset(bootCamCtrl, liftY, true);
        RenderView bootView;
        (void)bootView.setCameraProperties(bootCam);
        (void)bootView.setRenderResolution(kWidth, kHeight);
        bootView.setAdaptiveResolution(false);
        preview.bindRenderView(&bootView);
        RenderGraph bootG = sample.graph;
        if (auto* vb = bootG.findNode("VBuffer")) { vb->properties["camera"] = bootCam; }
        if (auto* st = bootG.findNode("Strands")) { st->properties["camera"] = bootCam; }
        if (auto* as = bootG.findNode("SceneAS")) { as->properties["camera"] = bootCam; }
        bootG.markDirty();
        if (!preview.render(bootG, kWidth, kHeight, "FinalBlit.color", false)) {
            spdlog::error("[M55BPropInteract] Bootstrap frame failed: {}", preview.lastLog());
            return 1;
        }
    }

    auto* rig = preview.subsystemHost()->get<CharacterRigSubsystem>();
    if (!rig || !rig->hasActiveRig()) {
        spdlog::error("[M55BPropInteract] CharacterRigSubsystem unavailable.");
        return 1;
    }

    std::error_code mkEc;
    std::filesystem::create_directories(outDir, mkEc);

    // ========================================================================
    // Phase 1: 4-Case 60Hz Quantitative Prop Pickup / Transfer / Place Audit
    // ========================================================================
    const auto auditCases = rig->runM55BPropInteractionAudit();
    nlohmann::json auditJson = nlohmann::json::array();
    for (const auto& ac : auditCases) {
        nlohmann::json trace = nlohmann::json::array();
        for (const auto& fr : ac.frames) {
            trace.push_back({
                {"t", fr.timeSec},
                {"phase", fr.phase},
                {"x", fr.posX},
                {"y", fr.posY},
                {"z", fr.posZ},
                {"propX", fr.propX},
                {"propY", fr.propY},
                {"propZ", fr.propZ},
                {"lW", fr.leftArmW},
                {"rW", fr.rightArmW},
                {"handErrMm", fr.handErrMm},
                {"handoffJumpMm", fr.handoffJumpMm},
                {"pendulumDeg", fr.pendulumDeg},
                {"spineLeanDeg", fr.spineLeanDeg},
                {"carrySide", fr.carrySide},
                {"railSide", fr.handrailSide},
            });
        }
        auditJson.push_back({
            {"label", ac.label},
            {"frameCount", ac.frameCount},
            {"durationSec", ac.durationSec},
            {"reachedPickup", ac.reachedPickup},
            {"reachedTransfer", ac.reachedTransfer},
            {"reachedPlacement", ac.reachedPlacement},
            {"deliveriesCompleted", ac.deliveriesCompleted},
            {"transfersCompleted", ac.transfersCompleted},
            {"maxHandoffJumpMm", ac.maxHandoffJumpMm},
            {"maxGraspReachErrMm", ac.maxGraspReachErrMm},
            {"finalPlaceErrMm", ac.finalPlaceErrMm},
            {"maxPendulumDeg", ac.maxPendulumDeg},
            {"handrailCarryDutyPct", ac.handrailCarryDutyPct},
            {"meanEvalUs", ac.meanEvalUs},
            {"frames", std::move(trace)},
        });
        spdlog::info(
            "[M55BPropInteract][Audit] {:40s} | Pick:{} Xfer:{}({}) Place:{}({}) | Jump:{:.2f}mm GraspErr:{:.2f}mm PlaceErr:{:.2f}mm | RailCarry:{:.1f}% | {:.1f}us/f",
            ac.label,
            ac.reachedPickup ? "YES" : "no",
            ac.reachedTransfer ? "YES" : "no", ac.transfersCompleted,
            ac.reachedPlacement ? "YES" : "no", ac.deliveriesCompleted,
            ac.maxHandoffJumpMm, ac.maxGraspReachErrMm, ac.finalPlaceErrMm,
            ac.handrailCarryDutyPct, ac.meanEvalUs);
    }

    // ========================================================================
    // Phase 2: 8-Shot 1080p RTX 5070 Ti Full-Lifecycle Storyboard Showcase
    // ========================================================================
    struct M55BShot {
        const char* name;
        const char* desc;
        CharacterPropInteractMode mode;
        bool preferredRight;
        bool autoTransfer;
        float3 startPos;
        float startYawDeg;
        CharacterPropInteractPhase triggerPhase;
        float minRootZ;      // > -99 filters z >= minRootZ (ramp)
        float maxRootZ;      // < +99 filters z <= maxRootZ (stairs)
        float postTriggerSec;
        float maxSimSec;
        bool requireTransferred;
        StudioLightingPreset lightingPreset;
        float lightAzDeg;
        float exposureEv;
        CharacterCameraPreset camPreset;
        float focalMm;
        float orbitAzimuthDeg;
        float orbitElevationDeg;
        float distanceScale;
        float targetHeightOffsetM;
        float3 extraTargetWorldOffset;
        bool followRoot;
        bool followHeading;
        bool dofEnabled;
        float dofFstop;
    };

    const std::array<M55BShot, 8> shots = {{
        {
            "01_WorldResting_PedestalA_LumenGI",
            "Approaching Marble Pedestal A | Glowing Brass Lantern Resting Flush (0.0mm) Casting Warm Lumen GI",
            CharacterPropInteractMode::DeliverAtoB, true, true,
            float3(-0.08f, 0.0f, -0.58f), 12.0f,
            CharacterPropInteractPhase::ApproachSource, -100.0f, 100.0f, 0.16f, 3.0f, false,
            StudioLightingPreset::DramaticSideRim, 16.0f, -0.25f,
            CharacterCameraPreset::FullBodyFront, 50.0f, 34.0f, 7.0f, 0.96f, 0.00f, float3(0.24f, -0.02f, 0.28f),
            true, false, false, 2.8f,
        },
        {
            "02_ReachAndGrasp_PedestalA_LeanGaze",
            "Pedestal A GraspClose | Forward Spine Lean + Gaze Locked On Bail Bar + Right 15-Bone CylinderGrip",
            CharacterPropInteractMode::DeliverAtoB, true, true,
            float3(0.0f, 0.0f, -0.32f), 0.0f,
            CharacterPropInteractPhase::GraspClose, -100.0f, 100.0f, 0.10f, 5.0f, false,
            StudioLightingPreset::DramaticSideRim, 26.0f, -0.20f,
            CharacterCameraPreset::FullBodyFront, 50.0f, 18.0f, 6.0f, 0.88f, 0.04f, float3(0.14f, 0.0f, 0.02f),
            true, false, false, 2.8f,
        },
        {
            "03_GraspClose_Macro_85mm_ZeroGap",
            "85mm Macro | Right Fingers Wrapped Around Stationary Horizontal Bail + Lantern Base Flush On Marble Dish",
            CharacterPropInteractMode::DeliverAtoB, true, true,
            float3(0.0f, 0.0f, -0.32f), 0.0f,
            CharacterPropInteractPhase::GraspClose, -100.0f, 100.0f, 0.14f, 5.0f, false,
            StudioLightingPreset::DramaticSideRim, 30.0f, -0.15f,
            CharacterCameraPreset::FullBodyFront, 85.0f, 22.0f, 8.0f, 0.44f, 0.12f, float3(0.23f, -0.04f, 0.02f),
            true, false, false, 2.8f,
        },
        {
            "04_ZeroSnap_Lift_Arc_PedestalA",
            "Zero-Snap Handoff LiftFromSource | Lantern Raised +16cm Clear Of Pedestal A Rim + Smooth 2-DOF Pendulum",
            CharacterPropInteractMode::DeliverAtoB, true, true,
            float3(0.0f, 0.0f, -0.32f), 0.0f,
            CharacterPropInteractPhase::LiftFromSource, -100.0f, 100.0f, 0.24f, 5.5f, false,
            StudioLightingPreset::DramaticSideRim, 26.0f, -0.20f,
            CharacterCameraPreset::FullBodyFront, 50.0f, 18.0f, 6.0f, 0.88f, 0.04f, float3(0.14f, 0.0f, 0.02f),
            true, false, false, 2.8f,
        },
        {
            "05_MidChest_HandTransfer_RightToLeft",
            "Two-Hand Chest Exchange | Right -> Left Hand-to-Hand Transfer (<0.5mm Palm Continuity) + Focused Gaze",
            CharacterPropInteractMode::TransferDemo, true, true,
            float3(0.24f, 0.0f, 0.0f), 0.0f,
            CharacterPropInteractPhase::HandTransfer, -100.0f, 100.0f, 0.43f, 3.0f, false,
            StudioLightingPreset::DramaticSideRim, 16.0f, -0.22f,
            CharacterCameraPreset::FullBodyFront, 50.0f, -18.0f, 4.0f, 0.66f, 0.22f, float3(0.0f, 0.0f, 0.12f),
            true, true, false, 2.8f,
        },
        {
            "06_Ramp14_AutoTransfer_LeftLantern_RightRail",
            "Climbing +14 deg Ramp | After Auto Right->Left Transfer: Left Carries Lantern + Right Glides Brass Handrail",
            CharacterPropInteractMode::DeliverAtoB, true, true,
            float3(0.0f, 0.0f, -0.32f), 0.0f,
            CharacterPropInteractPhase::CarryTransport, 1.05f, 100.0f, 0.05f, 7.5f, true,
            StudioLightingPreset::DramaticSideRim, 22.0f, -0.20f,
            CharacterCameraPreset::FullBodyFront, 50.0f, -24.0f, 4.0f, 0.94f, 0.04f, float3(-0.04f, 0.0f, 0.04f),
            true, false, false, 2.8f,
        },
        {
            "07_PlaceRelease_PedestalB_FrontDeck",
            "Front Upper Deck Pedestal B ReleaseAtDest | Pendulum Damped 0.0 deg + Zero-Snap Seated + Fingers Opening",
            CharacterPropInteractMode::DeliverAtoB, true, true,
            float3(0.0f, 0.0f, -0.32f), 0.0f,
            CharacterPropInteractPhase::ReleaseAtDest, -100.0f, 100.0f, 0.08f, 9.0f, false,
            StudioLightingPreset::DramaticSideRim, 28.0f, -0.20f,
            CharacterCameraPreset::FullBodyFront, 50.0f, 22.0f, 6.0f, 0.90f, 0.04f, float3(0.14f, 0.0f, 0.02f),
            true, false, false, 2.8f,
        },
        {
            "08_Hero_Stairs5_DeliverBtoC_FullStack_DoF",
            "Full-Stack M5.5B Hero | Climbing 5-Step Stairs To Pedestal C: Right Lantern + Left Handrail + f/2.8 Eye-AF DoF",
            CharacterPropInteractMode::DeliverBtoC, false, true,
            float3(0.02f, 0.40f, 1.78f), 0.0f,
            CharacterPropInteractPhase::CarryTransport, -100.0f, -1.05f, 0.05f, 10.5f, true,
            StudioLightingPreset::DramaticSideRim, -152.0f, -0.22f,
            CharacterCameraPreset::FullBodyFront, 50.0f, 22.0f, 5.0f, 0.95f, 0.04f, float3(-0.04f, 0.0f, -0.04f),
            true, true, true, 2.8f,
        },
    }};

    nlohmann::json shotsJson = nlohmann::json::array();
    for (size_t idx = 0u; idx < shots.size(); ++idx) {
        const auto& shot = shots[idx];
        applyLightingPreset(shot.lightingPreset, shot.lightAzDeg, shot.exposureEv);

        CharacterRigRuntimeControls rc = baseRigControls;
        rc.enabled = true;
        rc.posePreset = CharacterPosePreset::AnimationStateMachine;
        rc.animTimelinePreset = CharacterAnimTimelinePreset::Off;
        rc.animTargetState = CharacterAnimStateId::Idle;
        rc.animApplyTurnRootYaw = true;
        rc.animTimelineSyncExpressions = true;
        rc.ozzAnimationEnabled = true;
        rc.ozzPartialMask = CharacterOzzPartialMask::Off;
        rc.ozzAdditiveLayerEnabled = false;
        rc.ozzTwoBoneIkEnabled = true;
        rc.ozzLegIkSoften = 0.97f;
        rc.ozzAimIkEnabled = true;
        rc.ozzFootLockEnabled = true;
        rc.ozzFootLockWeight = 1.0f;
        rc.ozzFootAnkleAlignEnabled = true;
        rc.ozzFootAnkleAlignStrength = 0.88f;
        rc.ozzFootPelvisDropMaxM = 0.035f;
        rc.rootMotionMode = CharacterRootMotionMode::InPlace;
        rc.rootMotionSpeedScale = 1.0f;
        rc.terrainAdaptationEnabled = true;
        rc.terrainMode = CharacterTerrainMode::AutoScene;
        rc.terrainNormalAlignStrength = 0.92f;
        rc.terrainMaxSlopeDeg = 32.0f;
        rc.terrainMaxPelvisDropM = 0.16f;
        rc.handIkEnabled = true;
        rc.armIkSoften = 0.96f;
        rc.armClavicleLeadWeight = 0.28f;
        rc.forearmTwistDistribution = 1.0f;
        rc.handrailContactEnabled = true;
        rc.handrailContactWeight = 1.0f;
        rc.handheldPropPreset = CharacterHandheldPropPreset::None;
        rc.propPendulumEnabled = true;
        rc.propPendulumAmplitude = 1.10f;
        rc.propTwoHandedIkEnabled = true;
        rc.worldReachEnabled = false;
        rc.inertialPostureEnabled = true;
        rc.inertialPostureStrength = 1.08f;
        rc.strideWarpingEnabled = true;
        rc.orientationWarpingEnabled = true;
        rc.turnInPlaceEnabled = false;
        rc.propInteractMode = shot.mode;
        rc.propInteractAutoHandTransfer = shot.autoTransfer;
        rc.propInteractPreferredHandRight = shot.preferredRight;
        rc.propInteractSpeedScale = 1.0f;
        rc.propInteractSpineBendDeg = 11.5f;
        rc.propInteractGazeLock = true;
        rc.legIkEnabled = true;
        rc.clipFloorContactIk = true;
        rc.clipAdditiveBreathing = true;
        rc.breathingEnabled = true;
        rc.idleMicroMotionEnabled = false;
        rc.clipPlaying = true;
        rc.clipLoop = true;
        rc.clipPlaybackSpeed = 1.0f;
        rc.facialAnimationEnabled = true;
        rc.rigLogicEnabled = true;
        rc.dynamicWrinklesEnabled = true;
        rc.eyeOpticsEnabled = true;
        rc.tearLineWetnessEnabled = true;
        rc.cheekBlushEnabled = true;
        rc.autoBlinkEnabled = false;
        rc.eyeMicroSaccadesEnabled = false;
        rc.eyeGazeMode = CharacterEyeGazeMode::LookAtCamera;
        rc.headGazeFollowEnabled = true;
        rc.headGazeFollowWeight = 0.72f;
        rc.headGazeSmoothingSec = 0.12f;
        rc.facialPerformancePreset = CharacterFacialPerformancePreset::Off;
        rc.smpPhysicsEnabled = true;
        rc.smpWindStrength = 0.18f;
        rc.softBodyEnabled = true;
        rc.fixedTimeSeconds = -1.0f;
        rc.fixedStepDeltaSeconds = kDt;

        rig->setControls(rc);
        rig->resetAnimationHistory();
        rig->resetRootMotionPose();
        rig->resetFacialMorphWeights();
        rig->resetRigLogicGuiControls();
        rig->setPropInteractMode(shot.mode, /*restart=*/true);
        rig->setRootWorldPose(shot.startPos, shot.startYawDeg, /*resetVelocity=*/true);
        rig->applyFacialExpressionPreset(CharacterFacialExpressionPreset::SoftSmile);

        CharacterCameraControls camCtrl{};
        camCtrl.activePreset = shot.camPreset;
        camCtrl.focalLengthMm = shot.focalMm;
        camCtrl.orbitAzimuthOffsetDeg = shot.orbitAzimuthDeg;
        camCtrl.orbitElevationOffsetDeg = shot.orbitElevationDeg;
        camCtrl.distanceScale = shot.distanceScale;
        camCtrl.targetHeightOffsetM = shot.targetHeightOffsetM;
        camCtrl.followCharacterRoot = shot.followRoot;
        camCtrl.followCharacterHeading = shot.followHeading;
        camCtrl.followDampingTauSec = 0.12f;

        float3 smoothedCamRoot(0.0f, 0.0f, 0.0f);
        float smoothedCamYaw = 0.0f;
        bool camInit = false;

        auto updateDampedCameraJson = [&](bool snap) -> nlohmann::json {
            const float3 liveRoot = rig->liveRootWorldOffset();
            const float liveYaw = rig->liveRootWorldHeadingYawDeg();
            if (snap || !camInit || camCtrl.followDampingTauSec <= 1e-4f) {
                smoothedCamRoot = liveRoot;
                smoothedCamYaw = liveYaw;
                camInit = true;
            } else {
                const float alpha = 1.0f - std::exp(-kDt / std::clamp(camCtrl.followDampingTauSec, 0.01f, 1.0f));
                smoothedCamRoot = smoothedCamRoot + (liveRoot - smoothedCamRoot) * alpha;
                const float err = wrapAngleDeg180(liveYaw - smoothedCamYaw);
                smoothedCamYaw = wrapAngleDeg180(smoothedCamYaw + err * alpha);
            }
            const std::array<double, 3> rootOff{
                static_cast<double>(smoothedCamRoot.x + shot.extraTargetWorldOffset.x),
                static_cast<double>(smoothedCamRoot.y + shot.extraTargetWorldOffset.y),
                static_cast<double>(smoothedCamRoot.z + shot.extraTargetWorldOffset.z),
            };
            return evaluateCharacterCameraPreset(camCtrl, liftY, /*isMetricFullBody=*/true, rootOff, static_cast<double>(smoothedCamYaw));
        };

        // Advance deterministically until the exact target phase & dwell is reached (leaving kWarmFrames for GPU warmup)
        const uint32_t maxPreFrames = static_cast<uint32_t>(std::round(shot.maxSimSec / kDt));
        const float warmSpanSec = static_cast<float>(kWarmFrames) * kDt;
        const float preDwellGoal = std::max(0.0f, shot.postTriggerSec - warmSpanSec);
        bool triggered = false;
        float postSec = 0.0f;
        for (uint32_t pf = 0u; pf < maxPreFrames; ++pf) {
            const nlohmann::json stepCam = updateDampedCameraJson(pf == 0u);
            if (stepCam.contains("eye") && stepCam["eye"].is_array() && stepCam["eye"].size() == 3u) {
                rig->setGazeCameraWorldPos(float3(
                    stepCam["eye"][0].get<float>(),
                    stepCam["eye"][1].get<float>(),
                    stepCam["eye"][2].get<float>()));
            }
            rig->advanceDeterministicPose(kDt);
            const CharacterRigStatus curSt = rig->status();
            const bool condMet =
                (curSt.propInteractPhase == shot.triggerPhase) &&
                (curSt.rootWorldPosition.z >= shot.minRootZ) &&
                (curSt.rootWorldPosition.z <= shot.maxRootZ) &&
                (!shot.requireTransferred || curSt.propInteractTransferCount >= 1u);
            if (!triggered && condMet) {
                triggered = true;
                postSec = 0.0f;
            }
            if (triggered) {
                if (postSec >= preDwellGoal) {
                    break;
                }
                postSec += kDt;
            }
        }

        // For ultra-short phases (< kWarmFrames), pause progression on the final GPU TAA/DLSS convergence frames
        // AFTER advancing into the exact target instant so the captured frame hits the exact requested sub-phase!
        const bool holdShortPhase = (shot.postTriggerSec < warmSpanSec * 0.85f &&
            (shot.triggerPhase == CharacterPropInteractPhase::GraspClose ||
             shot.triggerPhase == CharacterPropInteractPhase::ReleaseAtDest ||
             shot.triggerPhase == CharacterPropInteractPhase::LiftFromSource));
        if (holdShortPhase) {
            const uint32_t extraSteps = static_cast<uint32_t>(std::round(shot.postTriggerSec / kDt));
            for (uint32_t es = 0u; es < extraSteps; ++es) {
                const nlohmann::json stepCam = updateDampedCameraJson(false);
                if (stepCam.contains("eye") && stepCam["eye"].is_array() && stepCam["eye"].size() == 3u) {
                    rig->setGazeCameraWorldPos(float3(
                        stepCam["eye"][0].get<float>(),
                        stepCam["eye"][1].get<float>(),
                        stepCam["eye"][2].get<float>()));
                }
                rig->advanceDeterministicPose(kDt);
            }
            CharacterRigRuntimeControls freezeRc = rig->controls();
            freezeRc.clipPlaying = false;
            freezeRc.fixedStepDeltaSeconds = 0.0f;
            rig->setControls(freezeRc);
        }

        RenderView view;
        if (!view.setRenderResolution(kWidth, kHeight)) {
            spdlog::error("[M55BPropInteract] Failed to configure RenderView for {}", shot.name);
            return 1;
        }
        view.setAdaptiveResolution(false);
        preview.bindRenderView(&view);

        RenderGraph g = sample.graph;
        applyDlssSrOverrides(g, dlssOverrides);
        if (auto* dof = g.findNode(kDepthOfFieldGraphNodeName)) {
            dof->properties["enabled"] = shot.dofEnabled;
            dof->properties["fStop"] = shot.dofFstop;
            dof->properties["focalLengthMm"] = shot.focalMm;
            dof->properties["maxBlurRadiusPx"] = 28.0f;
            dof->properties["bokehHighlightBoost"] = 0.35f;
        }

        double lastGpuMs = 0.0;
        for (uint32_t f = 0u; f < kWarmFrames; ++f) {
            const nlohmann::json cam = updateDampedCameraJson(false);
            const float3 camEye(
                cam["eye"][0].get<float>(),
                cam["eye"][1].get<float>(),
                cam["eye"][2].get<float>());
            const float3 camCenter(
                cam["center"][0].get<float>(),
                cam["center"][1].get<float>(),
                cam["center"][2].get<float>());
            rig->setGazeCameraWorldPos(camEye);

            (void)view.setCameraProperties(cam);
            if (f == 0u) {
                view.cameraCut();
                if (auto* vb = g.findNode("VBuffer")) { vb->properties["camera"] = cam; vb->properties["temporalJitter"] = true; }
                if (auto* st = g.findNode("Strands")) { st->properties["camera"] = cam; st->properties["rasterMode"] = "meshShader"; st->properties["temporalJitter"] = true; }
                if (auto* as = g.findNode("SceneAS")) { as->properties["camera"] = cam; }
            }
            if (shot.dofEnabled) {
                if (auto* dof = g.findNode(kDepthOfFieldGraphNodeName)) {
                    const float3 delta = camCenter - camEye;
                    const float cDist = std::max(length(delta), 0.1f);
                    const float3 fwd = delta * (1.0f / cDist);
                    float focusM = cDist;
                    CharacterEyeAutoFocusResult eyeAf{};
                    if (rig->getLiveEyeAutoFocusWorldPos(&document, camEye, fwd, eyeAf)) {
                        const float3 toEye = eyeAf.anchorWorldPos - camEye;
                        const float viewZ = dot(toEye, fwd);
                        if (std::isfinite(viewZ) && viewZ > 0.1f) {
                            focusM = viewZ;
                        }
                    }
                    if (f == 0u) {
                        dof->properties["focusDistanceM"] = focusM;
                    } else {
                        (void)g.setNodeRuntimeProperty(dof->id, "focusDistanceM", focusM);
                    }
                }
            }
            if (f == 0u) {
                const int resetVal = static_cast<int>(idx + 1u);
                if (auto* sim = g.findNode("SimGuides")) { sim->properties["resetSerial"] = resetVal; }
                if (auto* res = g.findNode("Resolve")) { res->properties["resetSerial"] = resetVal; }
                if (auto* fc = g.findNode("FringeComposite")) { fc->properties["resetSerial"] = resetVal; }
                g.markDirty();
            }
            const bool readback = (f == kWarmFrames - 1u);
            if (!preview.render(g, kWidth, kHeight, "FinalBlit.color", readback)) {
                spdlog::error("[M55BPropInteract] {} render failed: {}", shot.name, preview.lastLog());
                return 1;
            }
            std::vector<RenderGraphExecutionStats> stats;
            if (preview.collectCompletedGpuExecutionStats().transform([&](auto v) { stats = std::move(v); }) && !stats.empty()) {
                lastGpuMs = stats.back().gpuMilliseconds;
            }
        }

        writeRgba8Ppm(outDir / (std::string(shot.name) + ".ppm"), preview.pixels(), kWidth, kHeight);
        const CharacterRigStatus st = rig->status();
        shotsJson.push_back({
            {"shot", shot.name},
            {"desc", shot.desc},
            {"phase", st.propInteractPhaseLabel},
            {"rootPos", {st.rootWorldPosition.x, st.rootWorldPosition.y, st.rootWorldPosition.z}},
            {"rootYawDeg", st.rootWorldHeadingYawDeg},
            {"propWorldPos", {st.propLiveWorldPos.x, st.propLiveWorldPos.y, st.propLiveWorldPos.z}},
            {"restingPedestal", st.propRestingPedestal},
            {"carrySide", st.propCarryHandSide},
            {"handrailActive", st.handrailContactActive},
            {"handrailSide", st.handrailActiveSide},
            {"leftArmW", st.leftArmIkWeight},
            {"rightArmW", st.rightArmIkWeight},
            {"leftErrMm", st.leftHandTargetErrMm},
            {"rightErrMm", st.rightHandTargetErrMm},
            {"handoffJumpMm", st.propLastHandoffJumpMm},
            {"placeErrMm", st.propLastPlaceErrorMm},
            {"pendulumDeg", st.propPendulumSwingDeg},
            {"leanPitchDeg", st.inertialLeanPitchDeg},
            {"bankRollDeg", st.inertialBankRollDeg},
            {"transfers", st.propInteractTransferCount},
            {"deliveries", st.propInteractDeliveryCount},
            {"gpuMs", lastGpuMs},
        });
        spdlog::info(
            "[M55BPropInteract] {:44s} | Phase:{:22s} | Hand:{} Rail:{}({}) | Jump:{:.2f}mm Place:{:.2f}mm Pend:{:.1f}d | GPU={:.2f}ms",
            shot.name,
            st.propInteractPhaseLabel,
            st.propCarryHandSide == 0 ? "L" : (st.propCarryHandSide == 1 ? "R" : "-"),
            st.handrailContactActive ? "ON" : "off",
            st.handrailActiveSide == 0 ? "L" : (st.handrailActiveSide == 1 ? "R" : "-"),
            st.propLastHandoffJumpMm, st.propLastPlaceErrorMm, st.propPendulumSwingDeg,
            lastGpuMs);
    }

    const CharacterRigStatus finalSt = rig->status();
    const nlohmann::json fullReport = {
        {"scene", resolvedScene.filename().string()},
        {"sampleId", sampleId},
        {"pedestalsDetected", finalSt.propPedestalsDetected},
        {"handrailDetected", finalSt.handrailDetected},
        {"propInteractionAudit", auditJson},
        {"shots", shotsJson},
    };
    std::ofstream repOut(outDir / "m55b_prop_interact_report.json", std::ios::trunc);
    repOut << fullReport.dump(2) << "\n";
    spdlog::info("[M55BPropInteract] Completed 4x 60Hz Prop Pickup/Transfer/Place audits + 8 RTX 5070 Ti shots -> {}", outDir.string());
    return 0;
}

int runM61ControlAndDeadBlendShowcaseCapture(
    const std::string& sampleId,
    const std::string& scenePath,
    const std::string& hdriOverride,
    const metallic::render::CharacterRigRuntimeControls& baseRigControls,
    const metallic::render::StudioLightingControls& baseStudioControls,
    const std::filesystem::path& outDir,
    const DLSSSROverrides& dlssOverrides)
{
    using namespace metallic;
    using namespace metallic::render;

    std::string log;
    RenderSampleLoadResult sample;
    if (!loadBuiltInRenderSample(sampleId, sample, log)) {
        spdlog::error("[M61MotionCtrl] Failed to load sample '{}': {}", sampleId, log);
        return 1;
    }
    if (!scenePath.empty() && !setRenderSampleScenePath(sample, scenePath, log)) {
        spdlog::error("[M61MotionCtrl] Failed to override scene '{}': {}", scenePath, log);
        return 1;
    }

    const std::filesystem::path resolvedScene = resolveProjectPath(sample.desc.scenePath);
    scene::SceneDocument document;
    if (!document.load(resolvedScene)) {
        spdlog::error("[M61MotionCtrl] Failed to load scene: {}", resolvedScene.string());
        return 1;
    }
    if (!hdriOverride.empty()) {
        auto env = document.environment();
        env.path = resolveProjectPath(hdriOverride);
        env.enabled = true;
        document.setEnvironment(env);
    }

    const auto taskInit = task::initializeTaskSystem({});
    if (!taskInit) { return 1; }
    struct TaskGuard { ~TaskGuard() { task::shutdownTaskSystem(); } } taskGuard;
    if (!SDL_Init(SDL_INIT_VIDEO)) { return 1; }
    struct SDLGuard { ~SDLGuard() { SDL_Quit(); } } sdlGuard;

    constexpr uint32_t kWidth = 1920u;
    constexpr uint32_t kHeight = 1080u;
    constexpr float kDt = 1.0f / 60.0f;
    constexpr uint32_t kWarmFrames = 14u;

    CharacterRigRuntimeControls initCtrl = baseRigControls;
    initCtrl.enabled = true;
    initCtrl.posePreset = CharacterPosePreset::AnimationStateMachine;
    initCtrl.animTimelinePreset = CharacterAnimTimelinePreset::Off;
    initCtrl.animTargetState = CharacterAnimStateId::Idle;
    initCtrl.clipPlaying = true;
    initCtrl.clipLoop = true;
    initCtrl.ozzAnimationEnabled = true;
    initCtrl.ozzTwoBoneIkEnabled = true;
    initCtrl.ozzAimIkEnabled = true;
    initCtrl.ozzFootLockEnabled = true;
    initCtrl.ozzFootAnkleAlignEnabled = true;
    initCtrl.terrainAdaptationEnabled = true;
    initCtrl.terrainMode = CharacterTerrainMode::AutoScene;
    initCtrl.handIkEnabled = true;
    initCtrl.handrailContactEnabled = true;
    initCtrl.inertialPostureEnabled = true;
    initCtrl.strideWarpingEnabled = true;
    initCtrl.orientationWarpingEnabled = true;
    initCtrl.deadBlendingEnabled = true;
    initCtrl.deadBlendHalflifeSec = 0.11f;
    initCtrl.deadBlendDurationSec = 0.26f;
    initCtrl.motionControlMode = CharacterMotionControlMode::ThirdPersonPlay;
    initCtrl.smpPhysicsEnabled = true;
    initCtrl.softBodyEnabled = true;
    initCtrl.facialAnimationEnabled = true;
    initCtrl.rigLogicEnabled = true;
    initCtrl.dynamicWrinklesEnabled = true;
    initCtrl.eyeOpticsEnabled = true;
    initCtrl.tearLineWetnessEnabled = true;
    initCtrl.cheekBlushEnabled = true;
    initCtrl.fixedTimeSeconds = -1.0f;
    initCtrl.fixedStepDeltaSeconds = kDt;

    RenderGraphPreviewRenderer preview;
    if (!preview.subsystemHost()->configure<EnvironmentLightingSubsystem>(
            {.initialDecodeTimeoutMilliseconds = 15000}, log)) {
        spdlog::error("[M61MotionCtrl] Configure EnvironmentLightingSubsystem failed: {}", log);
        return 1;
    }
    if (!preview.subsystemHost()->configure<CharacterRigSubsystem>(
            {.initialControls = initCtrl}, log)) {
        spdlog::error("[M61MotionCtrl] Configure CharacterRigSubsystem failed: {}", log);
        return 1;
    }
    if (!preview.initialize(false, true, false, false, {}, sample.desc.requiresStreamline)) {
        spdlog::error("[M61MotionCtrl] Preview init failed: {}", preview.lastLog());
        return 1;
    }
    preview.bindRuntimeScene(&document);

    float liftY = 0.0f;
    if (!document.sources().empty()) {
        const float ty = document.sources().front().mountMatrix.a13;
        if (std::isfinite(ty) && ty > 0.0f && ty <= 0.35f) {
            liftY = ty;
        }
    }

    auto applyLightingPreset = [&](StudioLightingPreset preset, float azDeg, float exposureEv) {
        StudioLightingControls sc = baseStudioControls;
        sc.preset = preset;
        sc.rigAzimuthOffsetDeg = azDeg;
        sc.exposureOffsetEV = exposureEv;
        scene::LightingSettings evalLighting;
        scene::EnvironmentSettings evalEnv;
        evaluateStudioLightingPreset(sc, document.lighting(), document.environment(), liftY, evalLighting, evalEnv);
        preview.setEnvironment(evalEnv);
        preview.setLighting(evalLighting);
    };
    applyLightingPreset(StudioLightingPreset::DramaticSideRim, 18.0f, -0.18f);

    // Bootstrap 1 frame so CharacterRigSubsystem initializes skeleton, ozz, terrain, handrails & pedestals
    {
        CharacterCameraControls bootCamCtrl{};
        bootCamCtrl.activePreset = CharacterCameraPreset::FullBodyFront;
        bootCamCtrl.focalLengthMm = 50.0f;
        const nlohmann::json bootCam = evaluateCharacterCameraPreset(bootCamCtrl, liftY, true);
        RenderView bootView;
        (void)bootView.setCameraProperties(bootCam);
        (void)bootView.setRenderResolution(kWidth, kHeight);
        bootView.setAdaptiveResolution(false);
        preview.bindRenderView(&bootView);
        RenderGraph bootG = sample.graph;
        if (auto* vb = bootG.findNode("VBuffer")) { vb->properties["camera"] = bootCam; }
        if (auto* st = bootG.findNode("Strands")) { st->properties["camera"] = bootCam; }
        if (auto* as = bootG.findNode("SceneAS")) { as->properties["camera"] = bootCam; }
        bootG.markDirty();
        if (!preview.render(bootG, kWidth, kHeight, "FinalBlit.color", false)) {
            spdlog::error("[M61MotionCtrl] Bootstrap frame failed: {}", preview.lastLog());
            return 1;
        }
    }

    auto* rig = preview.subsystemHost()->get<CharacterRigSubsystem>();
    if (rig == nullptr || !rig->hasActiveRig()) {
        spdlog::error("[M61MotionCtrl] Active CharacterRig not found for '{}'", resolvedScene.string());
        return 1;
    }

    std::filesystem::create_directories(outDir);

    // ========================================================================
    // Phase 1: 4-Case 60 Hz Quantitative Audit (Dead Blend A/B + SimBone + Stage + Strafe)
    // ========================================================================
    const auto auditCases = rig->runM61ControlAndDeadBlendAudit();
    nlohmann::json auditJson = nlohmann::json::array();
    for (const auto& ac : auditCases) {
        nlohmann::json framesArr = nlohmann::json::array();
        for (const auto& fs : ac.frames) {
            framesArr.push_back({
                {"t", fs.timeSec},
                {"x", fs.posX}, {"y", fs.posY}, {"z", fs.posZ},
                {"simX", fs.simX}, {"simZ", fs.simZ},
                {"yawDeg", fs.rootYawDeg},
                {"spd", fs.simSpeedMps},
                {"lagMm", fs.simToRootLagMm},
                {"stepDeg", fs.maxBoneStepDeg},
                {"accelDeg", fs.boneAccelSpikeDeg},
                {"dbResDeg", fs.deadBlendResidualDeg},
                {"slideMm", fs.footSlideMm},
                {"leanDeg", fs.leanPitchDeg},
                {"bankDeg", fs.bankRollDeg},
                {"railSide", fs.handrailSide},
                {"gait", fs.gait},
            });
        }
        auditJson.push_back({
            {"label", ac.label},
            {"frameCount", ac.frameCount},
            {"durationSec", ac.durationSec},
            {"deadBlendMaxBoneStepDeg", ac.deadBlendMaxBoneStepDeg},
            {"crossFadeMaxBoneStepDeg", ac.crossFadeMaxBoneStepDeg},
            {"deadBlendPeakAccelDeg", ac.deadBlendPeakAccelDeg},
            {"crossFadePeakAccelDeg", ac.crossFadePeakAccelDeg},
            {"deadBlendEvalUs", ac.deadBlendEvalUs},
            {"deadBlendCuts", ac.deadBlendCuts},
            {"maxSimToRootLagMm", ac.maxSimToRootLagMm},
            {"maxSpeedMps", ac.maxSpeedMps},
            {"totalDistanceM", ac.totalDistanceM},
            {"totalFootSlideMm", ac.totalFootSlideMm},
            {"maxFootErrMm", ac.maxFootErrMm},
            {"handrailActiveDutyPct", ac.handrailActiveDutyPct},
            {"meanBackendUs", ac.meanBackendUs},
            {"meanEvalUs", ac.meanEvalUs},
            {"frames", std::move(framesArr)},
        });
        spdlog::info(
            "[M61Audit] {:42s} | DB_Step:{:.2f}d vs CF:{:.2f}d | DB_Acc:{:.2f}d vs CF:{:.2f}d | Cuts:{} | Lag:{:.1f}mm | Slide:{:.2f}mm | Rail:{:.1f}% | DB={:.1f}us Eval={:.1f}us/f",
            ac.label,
            ac.deadBlendMaxBoneStepDeg, ac.crossFadeMaxBoneStepDeg,
            ac.deadBlendPeakAccelDeg, ac.crossFadePeakAccelDeg,
            ac.deadBlendCuts, ac.maxSimToRootLagMm, ac.totalFootSlideMm,
            ac.handrailActiveDutyPct, ac.deadBlendEvalUs, ac.meanEvalUs);
    }

    // ========================================================================
    // Phase 2: 8-Shot 1080p RTX 5070 Ti M6.1 Control & Dead Blending Showcase
    // ========================================================================
    enum class M61ShotKind : uint8_t {
        RapidCutCrossFade,
        RapidCutDeadBlend,
        DemoCurveBank,
        DemoReversalRun,
        RampVirtualStick,
        StairsVirtualStick,
        StrafeOrbit,
        HeroFullStack,
    };

    struct M61Shot {
        const char* name;
        const char* desc;
        M61ShotKind kind;
        float simDurationSec;
        bool deadBlendOn;
        bool terrainOn;
        bool handrailOn;
        CharacterHandheldPropPreset prop;
        StudioLightingPreset lightingPreset;
        float lightAzDeg;
        float exposureEv;
        CharacterCameraPreset camPreset;
        float focalMm;
        float orbitAzimuthDeg;
        float orbitElevationDeg;
        float distanceScale;
        float targetHeightOffsetM;
        bool followRoot;
        bool followHeading;
        bool dofEnabled;
        float dofFstop;
    };

    const std::array<M61Shot, 8> shots = {{
        {
            "01_DeadBlend_A_CrossFade_MidRapidCut",
            "Baseline Legacy Cross-Fade (DeadBlend OFF) | Mid Rapid Chained Walk->Run->Turn Cut",
            M61ShotKind::RapidCutCrossFade, 0.85f, false, false, false, CharacterHandheldPropPreset::None,
            StudioLightingPreset::DualRimWarmCool, 18.0f, -0.06f,
            CharacterCameraPreset::FullBodyFront, 50.0f, 24.0f, 4.0f, 0.94f, 0.02f,
            true, false, false, 2.8f,
        },
        {
            "02_DeadBlend_B_Momentum_MidRapidCut",
            "M6.1 Orangeduck SoA Dead Blending (ON) | Same Instant: Momentum-Preserving Limb Arc + Single Sample",
            M61ShotKind::RapidCutDeadBlend, 0.85f, true, false, false, CharacterHandheldPropPreset::None,
            StudioLightingPreset::DualRimWarmCool, 18.0f, -0.06f,
            CharacterCameraPreset::FullBodyFront, 50.0f, 24.0f, 4.0f, 0.94f, 0.02f,
            true, false, false, 2.8f,
        },
        {
            "03_SpringSimBone_Figure8_CurveBank",
            "AutoTrajectoryDemo Curve | Spring Simulation Bone + Centripetal Bank + Orientation Warping",
            M61ShotKind::DemoCurveBank, 1.40f, true, true, false, CharacterHandheldPropPreset::None,
            StudioLightingPreset::DualRimWarmCool, 24.0f, -0.06f,
            CharacterCameraPreset::FullBodyFront, 50.0f, 30.0f, 5.0f, 0.98f, 0.02f,
            true, true, false, 2.8f,
        },
        {
            "04_SpringSimBone_180Reversal_RunBurst",
            "AutoTrajectoryDemo 180 deg Reversal | Sharp Stick Cut -> Dead-Blended Run Burst + Accel Pitch",
            M61ShotKind::DemoReversalRun, 2.95f, true, true, false, CharacterHandheldPropPreset::None,
            StudioLightingPreset::DualRimWarmCool, -135.0f, 0.04f,
            CharacterCameraPreset::FullBodyFront, 50.0f, -32.0f, 5.0f, 1.00f, 0.02f,
            true, true, false, 2.8f,
        },
        {
            "05_ThirdPerson_Ramp14_VirtualStick_Rail",
            "Third-Person Play (+14 deg Ramp) | Virtual Gamepad Up Ramp + Right Brass Handrail + 3D Slope IK",
            M61ShotKind::RampVirtualStick, 1.45f, true, true, true, CharacterHandheldPropPreset::None,
            StudioLightingPreset::DramaticSideRim, 24.0f, -0.10f,
            CharacterCameraPreset::FullBodyFront, 50.0f, 30.0f, 5.0f, 0.94f, 0.04f,
            true, false, false, 2.8f,
        },
        {
            "06_ThirdPerson_Stairs5_ReturnRun_Rail",
            "Third-Person Play (5-Step Stairs) | Virtual Stick Climb + Left Brass Handrail + Pelvis Drop",
            M61ShotKind::StairsVirtualStick, 1.65f, true, true, true, CharacterHandheldPropPreset::None,
            StudioLightingPreset::DualRimWarmCool, -135.0f, 0.02f,
            CharacterCameraPreset::FullBodyFront, 50.0f, -30.0f, 5.0f, 0.94f, 0.04f,
            true, true, false, 2.8f,
        },
        {
            "07_StrafeLockOn_CameraFacing_Orbit",
            "Strafe Lock-On Mode | Lateral Orbit Facing Camera + RaceMenu Head/Eye Gaze Lock + Dead Blending",
            M61ShotKind::StrafeOrbit, 1.15f, true, true, false, CharacterHandheldPropPreset::None,
            StudioLightingPreset::DualRimWarmCool, 16.0f, -0.06f,
            CharacterCameraPreset::FullBodyFront, 50.0f, 24.0f, 4.0f, 0.94f, 0.03f,
            true, true, false, 2.8f,
        },
        {
            "08_Hero_M61_PlayControl_FullStack_DoF",
            "M6.1 Full-Stack Hero | Third-Person Ramp Climb + Left Warm Lantern + Right Rail + DeadBlend + f/2.8 DoF",
            M61ShotKind::HeroFullStack, 1.45f, true, true, true, CharacterHandheldPropPreset::BrassLanternLeft,
            StudioLightingPreset::DramaticSideRim, 26.0f, -0.14f,
            CharacterCameraPreset::FullBodyFront, 50.0f, 32.0f, 4.0f, 0.88f, 0.04f,
            true, false, true, 2.8f,
        },
    }};

    nlohmann::json shotsJson = nlohmann::json::array();
    for (size_t idx = 0u; idx < shots.size(); ++idx) {
        const auto& shot = shots[idx];
        applyLightingPreset(shot.lightingPreset, shot.lightAzDeg, shot.exposureEv);

        CharacterRigRuntimeControls rc = baseRigControls;
        rc.enabled = true;
        rc.posePreset = CharacterPosePreset::AnimationStateMachine;
        rc.animTimelinePreset = CharacterAnimTimelinePreset::Off;
        rc.animTargetState = CharacterAnimStateId::Idle;
        rc.animApplyTurnRootYaw = true;
        rc.ozzAnimationEnabled = true;
        rc.ozzPartialMask = CharacterOzzPartialMask::Off;
        rc.ozzAdditiveLayerEnabled = false;
        rc.ozzTwoBoneIkEnabled = true;
        rc.ozzLegIkSoften = 0.97f;
        rc.ozzAimIkEnabled = true;
        rc.ozzFootLockEnabled = true;
        rc.ozzFootLockWeight = 1.0f;
        rc.ozzFootAnkleAlignEnabled = true;
        rc.ozzFootAnkleAlignStrength = 0.88f;
        rc.rootMotionMode = CharacterRootMotionMode::InPlace;
        rc.rootMotionSpeedScale = 1.0f;
        rc.terrainAdaptationEnabled = shot.terrainOn;
        rc.terrainMode = shot.terrainOn ? CharacterTerrainMode::AutoScene : CharacterTerrainMode::FlatFloor;
        rc.terrainNormalAlignStrength = 0.92f;
        rc.terrainMaxSlopeDeg = 32.0f;
        rc.terrainMaxPelvisDropM = 0.16f;
        rc.handIkEnabled = true;
        rc.handrailContactEnabled = shot.handrailOn;
        rc.handrailContactWeight = 1.0f;
        rc.handheldPropPreset = shot.prop;
        rc.propPendulumEnabled = true;
        rc.propPendulumAmplitude = 1.05f;
        rc.worldReachEnabled = false;
        rc.propInteractMode = CharacterPropInteractMode::Off;
        rc.inertialPostureEnabled = true;
        rc.inertialPostureStrength = 1.05f;
        rc.strideWarpingEnabled = true;
        rc.orientationWarpingEnabled = true;
        rc.turnInPlaceEnabled = false;
        rc.deadBlendingEnabled = shot.deadBlendOn;
        rc.deadBlendHalflifeSec = 0.11f;
        rc.deadBlendDurationSec = 0.24f;
        rc.motionControlStageBoundsClamp = shot.terrainOn;
        rc.legIkEnabled = true;
        rc.clipFloorContactIk = true;
        rc.clipAdditiveBreathing = true;
        rc.breathingEnabled = true;
        rc.idleMicroMotionEnabled = false;
        rc.clipPlaying = true;
        rc.clipLoop = true;
        rc.clipPlaybackSpeed = 1.0f;
        rc.facialAnimationEnabled = true;
        rc.rigLogicEnabled = true;
        rc.dynamicWrinklesEnabled = true;
        rc.eyeOpticsEnabled = true;
        rc.tearLineWetnessEnabled = true;
        rc.cheekBlushEnabled = true;
        rc.autoBlinkEnabled = false;
        rc.eyeMicroSaccadesEnabled = false;
        rc.eyeGazeMode = CharacterEyeGazeMode::LookAtCamera;
        rc.headGazeFollowEnabled = true;
        rc.headGazeFollowWeight = 0.72f;
        rc.headGazeSmoothingSec = 0.12f;
        rc.facialPerformancePreset = CharacterFacialPerformancePreset::Off;
        rc.smpPhysicsEnabled = true;
        rc.smpWindStrength = 0.22f;
        rc.softBodyEnabled = true;
        rc.fixedTimeSeconds = -1.0f;
        rc.fixedStepDeltaSeconds = kDt;

        rig->setControls(rc);
        rig->resetAnimationHistory();
        rig->resetRootMotionPose();
        rig->resetFacialMorphWeights();
        rig->resetRigLogicGuiControls();
        rig->applyFacialExpressionPreset(CharacterFacialExpressionPreset::SoftSmile);

        if (shot.kind == M61ShotKind::RapidCutCrossFade || shot.kind == M61ShotKind::RapidCutDeadBlend) {
            rig->setMotionControlMode(CharacterMotionControlMode::Off, false);
            (void)rig->requestAnimState(CharacterAnimStateId::Idle, 0.0f, true);
            rig->setRootWorldPose(float3(0.22f, 0.0f, 0.0f), 0.0f, true);
        } else if (shot.kind == M61ShotKind::DemoCurveBank) {
            rig->setMotionControlMode(CharacterMotionControlMode::AutoTrajectoryDemo, true);
            rig->setRootWorldPose(float3(-0.05f, 0.0f, -0.35f), 0.0f, true);
        } else if (shot.kind == M61ShotKind::DemoReversalRun) {
            rig->setMotionControlMode(CharacterMotionControlMode::AutoTrajectoryDemo, true);
            rig->setRootWorldPose(float3(0.08f, 0.0f, 0.20f), 0.0f, true);
        } else if (shot.kind == M61ShotKind::RampVirtualStick || shot.kind == M61ShotKind::HeroFullStack) {
            rig->setMotionControlMode(CharacterMotionControlMode::ThirdPersonPlay, true);
            rig->setRootWorldPose(float3(-0.02f, 0.0f, -0.20f), 0.0f, true);
        } else if (shot.kind == M61ShotKind::StairsVirtualStick) {
            rig->setMotionControlMode(CharacterMotionControlMode::ThirdPersonPlay, true);
            rig->setRootWorldPose(float3(-0.02f, 0.0f, 0.25f), 180.0f, true);
        } else if (shot.kind == M61ShotKind::StrafeOrbit) {
            rig->setMotionControlMode(CharacterMotionControlMode::StrafeLockOn, true);
            rig->setRootWorldPose(float3(0.16f, 0.0f, -0.15f), 0.0f, true);
        }

        CharacterCameraControls camCtrl{};
        camCtrl.activePreset = shot.camPreset;
        camCtrl.focalLengthMm = shot.focalMm;
        camCtrl.orbitAzimuthOffsetDeg = shot.orbitAzimuthDeg;
        camCtrl.orbitElevationOffsetDeg = shot.orbitElevationDeg;
        camCtrl.distanceScale = shot.distanceScale;
        camCtrl.targetHeightOffsetM = shot.targetHeightOffsetM;
        camCtrl.followCharacterRoot = shot.followRoot;
        camCtrl.followCharacterHeading = shot.followHeading;
        camCtrl.followDampingTauSec = 0.12f;

        float3 smoothedCamRoot(0.0f, 0.0f, 0.0f);
        float smoothedCamYaw = 0.0f;
        bool camInit = false;
        auto updateDampedCameraJson = [&](bool snap) -> nlohmann::json {
            const float3 liveRoot = rig->liveRootWorldOffset();
            const float liveYaw = rig->liveRootWorldHeadingYawDeg();
            if (snap || !camInit || camCtrl.followDampingTauSec <= 1e-4f) {
                smoothedCamRoot = liveRoot;
                smoothedCamYaw = liveYaw;
                camInit = true;
            } else {
                const float alpha = 1.0f - std::exp(-kDt / std::clamp(camCtrl.followDampingTauSec, 0.01f, 1.0f));
                smoothedCamRoot = smoothedCamRoot + (liveRoot - smoothedCamRoot) * alpha;
                const float err = wrapAngleDeg180(liveYaw - smoothedCamYaw);
                smoothedCamYaw = wrapAngleDeg180(smoothedCamYaw + err * alpha);
            }
            const std::array<double, 3> rootOff{
                static_cast<double>(smoothedCamRoot.x),
                static_cast<double>(smoothedCamRoot.y),
                static_cast<double>(smoothedCamRoot.z),
            };
            return evaluateCharacterCameraPreset(camCtrl, liftY, /*isMetricFullBody=*/true, rootOff, static_cast<double>(smoothedCamYaw));
        };

        auto feedVirtualInput = [&](uint32_t frameIdx) {
            const float ft = static_cast<float>(frameIdx) * kDt;
            if (shot.kind == M61ShotKind::RapidCutCrossFade || shot.kind == M61ShotKind::RapidCutDeadBlend) {
                if (frameIdx == 10u) { (void)rig->requestAnimState(CharacterAnimStateId::Walk, 0.24f, true); }
                else if (frameIdx == 24u) { (void)rig->requestAnimState(CharacterAnimStateId::Run, 0.24f, true); }
                else if (frameIdx == 38u) { (void)rig->requestAnimState(CharacterAnimStateId::TurnLeft, 0.24f, true); }
                else if (frameIdx == 48u) { (void)rig->requestAnimState(CharacterAnimStateId::Walk, 0.24f, true); }
            } else if (shot.kind == M61ShotKind::RampVirtualStick || shot.kind == M61ShotKind::HeroFullStack) {
                rig->setMotionControlLiveInput(float2(0.0f, 1.0f), 0.0f, false, CharacterMotionGait::Walk, true);
            } else if (shot.kind == M61ShotKind::StairsVirtualStick) {
                rig->setMotionControlLiveInput(float2(0.0f, -1.0f), 180.0f, false, CharacterMotionGait::Walk, true);
            } else if (shot.kind == M61ShotKind::StrafeOrbit) {
                const float orb = ft * (2.0f * 3.14159265f / 4.0f);
                rig->setMotionControlLiveInput(float2(std::cos(orb) * 0.85f, std::sin(orb) * 0.85f), 0.0f, true, CharacterMotionGait::Walk, true);
            }
        };

        const uint32_t totalFrames = static_cast<uint32_t>(std::round(shot.simDurationSec / kDt));
        const uint32_t preFrames = (totalFrames > kWarmFrames) ? (totalFrames - kWarmFrames) : 0u;
        for (uint32_t pf = 0u; pf < preFrames; ++pf) {
            feedVirtualInput(pf);
            const nlohmann::json stepCam = updateDampedCameraJson(pf == 0u);
            if (stepCam.contains("eye") && stepCam["eye"].is_array() && stepCam["eye"].size() == 3u) {
                rig->setGazeCameraWorldPos(float3(
                    stepCam["eye"][0].get<float>(),
                    stepCam["eye"][1].get<float>(),
                    stepCam["eye"][2].get<float>()));
            }
            rig->advanceDeterministicPose(kDt);
        }

        RenderView view;
        if (!view.setRenderResolution(kWidth, kHeight)) {
            spdlog::error("[M61MotionCtrl] Failed to configure RenderView for {}", shot.name);
            return 1;
        }
        view.setAdaptiveResolution(false);
        preview.bindRenderView(&view);

        RenderGraph g = sample.graph;
        applyDlssSrOverrides(g, dlssOverrides);
        if (auto* dof = g.findNode(kDepthOfFieldGraphNodeName)) {
            dof->properties["enabled"] = shot.dofEnabled;
            dof->properties["fStop"] = shot.dofFstop;
            dof->properties["focalLengthMm"] = shot.focalMm;
            dof->properties["maxBlurRadiusPx"] = 28.0f;
            dof->properties["bokehHighlightBoost"] = 0.35f;
        }

        double lastGpuMs = 0.0;
        for (uint32_t f = 0u; f < kWarmFrames; ++f) {
            feedVirtualInput(preFrames + f);
            const nlohmann::json cam = updateDampedCameraJson(false);
            const float3 camEye(
                cam["eye"][0].get<float>(),
                cam["eye"][1].get<float>(),
                cam["eye"][2].get<float>());
            const float3 camCenter(
                cam["center"][0].get<float>(),
                cam["center"][1].get<float>(),
                cam["center"][2].get<float>());
            rig->setGazeCameraWorldPos(camEye);

            (void)view.setCameraProperties(cam);
            if (f == 0u) {
                view.cameraCut();
                if (auto* vb = g.findNode("VBuffer")) { vb->properties["camera"] = cam; vb->properties["temporalJitter"] = true; }
                if (auto* st = g.findNode("Strands")) { st->properties["camera"] = cam; st->properties["rasterMode"] = "meshShader"; st->properties["temporalJitter"] = true; }
                if (auto* as = g.findNode("SceneAS")) { as->properties["camera"] = cam; }
            }
            if (shot.dofEnabled) {
                if (auto* dof = g.findNode(kDepthOfFieldGraphNodeName)) {
                    const float3 delta = camCenter - camEye;
                    const float cDist = std::max(length(delta), 0.1f);
                    const float3 fwd = delta * (1.0f / cDist);
                    float focusM = cDist;
                    CharacterEyeAutoFocusResult eyeAf{};
                    if (rig->getLiveEyeAutoFocusWorldPos(&document, camEye, fwd, eyeAf)) {
                        const float3 toEye = eyeAf.anchorWorldPos - camEye;
                        const float viewZ = dot(toEye, fwd);
                        if (std::isfinite(viewZ) && viewZ > 0.1f) {
                            focusM = viewZ;
                        }
                    }
                    if (f == 0u) {
                        dof->properties["focusDistanceM"] = focusM;
                    } else {
                        (void)g.setNodeRuntimeProperty(dof->id, "focusDistanceM", focusM);
                    }
                }
            }
            if (f == 0u) {
                const int resetVal = static_cast<int>(idx + 1u);
                if (auto* sim = g.findNode("SimGuides")) { sim->properties["resetSerial"] = resetVal; }
                if (auto* res = g.findNode("Resolve")) { res->properties["resetSerial"] = resetVal; }
                if (auto* fc = g.findNode("FringeComposite")) { fc->properties["resetSerial"] = resetVal; }
                g.markDirty();
            }
            const bool readback = (f == kWarmFrames - 1u);
            if (!preview.render(g, kWidth, kHeight, "FinalBlit.color", readback)) {
                spdlog::error("[M61MotionCtrl] {} render failed: {}", shot.name, preview.lastLog());
                return 1;
            }
            std::vector<RenderGraphExecutionStats> stats;
            if (preview.collectCompletedGpuExecutionStats().transform([&](auto v) { stats = std::move(v); }) && !stats.empty()) {
                lastGpuMs = stats.back().gpuMilliseconds;
            }
        }

        writeRgba8Ppm(outDir / (std::string(shot.name) + ".ppm"), preview.pixels(), kWidth, kHeight);
        const CharacterRigStatus st = rig->status();
        shotsJson.push_back({
            {"shot", shot.name},
            {"desc", shot.desc},
            {"backend", st.motionSynthesisBackendName},
            {"controlMode", characterMotionControlModeName(st.motionControlMode)},
            {"gait", characterMotionGaitLabel(st.motionControlGait)},
            {"deadBlendEnabled", shot.deadBlendOn},
            {"deadBlendActive", st.deadBlendingActive},
            {"deadBlendCuts", st.deadBlendCutCount},
            {"deadBlendResidualDeg", st.deadBlendMaxResidualDeg},
            {"maxBoneStepDeg", st.lastMaxBoneStepDeg},
            {"simSpeedMps", std::hypot(st.simBoneWorldVel.x, st.simBoneWorldVel.z)},
            {"simToRootLagMm", st.simToRootLagMm},
            {"leanPitchDeg", st.inertialLeanPitchDeg},
            {"bankRollDeg", st.inertialBankRollDeg},
            {"handrailActive", st.handrailContactActive},
            {"handrailSide", st.handrailActiveSide},
            {"gpuMs", lastGpuMs},
        });
        spdlog::info(
            "[M61MotionCtrl] {:44s} | DB:{}({}c,res={:.1f}d) | Step:{:.2f}d | Spd:{:.2f}m/s Lag:{:.1f}mm | Rail:{} | GPU={:.2f}ms",
            shot.name,
            shot.deadBlendOn ? (st.deadBlendingActive ? "ON" : "rdy") : "off",
            st.deadBlendCutCount, st.deadBlendMaxResidualDeg,
            st.lastMaxBoneStepDeg,
            std::hypot(st.simBoneWorldVel.x, st.simBoneWorldVel.z),
            st.simToRootLagMm,
            st.handrailContactActive ? (st.handrailActiveSide == 0 ? "L" : "R") : "-",
            lastGpuMs);
    }

    const CharacterRigStatus finalSt = rig->status();
    const nlohmann::json fullReport = {
        {"scene", resolvedScene.filename().string()},
        {"sampleId", sampleId},
        {"activeBackend", finalSt.motionSynthesisBackendName},
        {"motionControlAudit", auditJson},
        {"shots", shotsJson},
    };
    std::ofstream repOut(outDir / "m61_motion_control_report.json", std::ios::trunc);
    repOut << fullReport.dump(2) << "\n";
    spdlog::info("[M61MotionCtrl] Completed 4x 60Hz Motion Control/DeadBlend audits + 8 RTX 5070 Ti shots -> {}", outDir.string());
    return 0;
}

int runM62MotionMatchingShowcaseCapture(
    const std::string& sampleId,
    const std::string& scenePath,
    const std::string& hdriOverride,
    const metallic::render::CharacterRigRuntimeControls& baseRigControls,
    const metallic::render::StudioLightingControls& baseStudioControls,
    const std::filesystem::path& outDir,
    const DLSSSROverrides& dlssOverrides)
{
    using namespace metallic;
    using namespace metallic::render;

    std::string log;
    RenderSampleLoadResult sample;
    if (!loadBuiltInRenderSample(sampleId, sample, log)) {
        spdlog::error("[M62MotionMatch] Failed to load sample '{}': {}", sampleId, log);
        return 1;
    }
    if (!scenePath.empty() && !setRenderSampleScenePath(sample, scenePath, log)) {
        spdlog::error("[M62MotionMatch] Failed to override scene '{}': {}", scenePath, log);
        return 1;
    }

    const std::filesystem::path resolvedScene = resolveProjectPath(sample.desc.scenePath);
    scene::SceneDocument document;
    if (!document.load(resolvedScene)) {
        spdlog::error("[M62MotionMatch] Failed to load scene: {}", resolvedScene.string());
        return 1;
    }
    if (!hdriOverride.empty()) {
        auto env = document.environment();
        env.path = resolveProjectPath(hdriOverride);
        env.enabled = true;
        document.setEnvironment(env);
    }

    const auto taskInit = task::initializeTaskSystem({});
    if (!taskInit) { return 1; }
    struct TaskGuard { ~TaskGuard() { task::shutdownTaskSystem(); } } taskGuard;
    if (!SDL_Init(SDL_INIT_VIDEO)) { return 1; }
    struct SDLGuard { ~SDLGuard() { SDL_Quit(); } } sdlGuard;

    constexpr uint32_t kWidth = 1920u;
    constexpr uint32_t kHeight = 1080u;
    constexpr float kDt = 1.0f / 60.0f;
    constexpr uint32_t kWarmFrames = 14u;

    CharacterRigRuntimeControls initCtrl = baseRigControls;
    initCtrl.enabled = true;
    initCtrl.posePreset = CharacterPosePreset::AnimationStateMachine;
    initCtrl.animTimelinePreset = CharacterAnimTimelinePreset::Off;
    initCtrl.clipPlaying = true;
    initCtrl.clipLoop = true;
    initCtrl.ozzAnimationEnabled = true;
    initCtrl.ozzTwoBoneIkEnabled = true;
    initCtrl.ozzAimIkEnabled = true;
    initCtrl.ozzFootLockEnabled = true;
    initCtrl.ozzFootAnkleAlignEnabled = true;
    initCtrl.terrainAdaptationEnabled = true;
    initCtrl.terrainMode = CharacterTerrainMode::AutoScene;
    initCtrl.handIkEnabled = true;
    initCtrl.handrailContactEnabled = true;
    initCtrl.inertialPostureEnabled = true;
    initCtrl.strideWarpingEnabled = true;
    initCtrl.orientationWarpingEnabled = true;
    initCtrl.deadBlendingEnabled = true;
    initCtrl.deadBlendHalflifeSec = 0.11f;
    initCtrl.deadBlendDurationSec = 0.24f;
    initCtrl.motionBackendKind = CharacterMotionBackendKind::ClassicMotionMatching;
    initCtrl.motionControlMode = CharacterMotionControlMode::ThirdPersonPlay;
    initCtrl.smpPhysicsEnabled = true;
    initCtrl.softBodyEnabled = true;
    initCtrl.facialAnimationEnabled = true;
    initCtrl.rigLogicEnabled = true;
    initCtrl.dynamicWrinklesEnabled = true;
    initCtrl.eyeOpticsEnabled = true;
    initCtrl.tearLineWetnessEnabled = true;
    initCtrl.cheekBlushEnabled = true;
    initCtrl.fixedTimeSeconds = -1.0f;
    initCtrl.fixedStepDeltaSeconds = kDt;

    RenderGraphPreviewRenderer preview;
    if (!preview.subsystemHost()->configure<EnvironmentLightingSubsystem>(
            {.initialDecodeTimeoutMilliseconds = 15000}, log)) {
        spdlog::error("[M62MotionMatch] Configure EnvironmentLightingSubsystem failed: {}", log);
        return 1;
    }
    if (!preview.subsystemHost()->configure<CharacterRigSubsystem>(
            {.initialControls = initCtrl}, log)) {
        spdlog::error("[M62MotionMatch] Configure CharacterRigSubsystem failed: {}", log);
        return 1;
    }
    if (!preview.initialize(false, true, false, false, {}, sample.desc.requiresStreamline)) {
        spdlog::error("[M62MotionMatch] Preview init failed: {}", preview.lastLog());
        return 1;
    }
    preview.bindRuntimeScene(&document);

    float liftY = 0.0f;
    if (!document.sources().empty()) {
        const float ty = document.sources().front().mountMatrix.a13;
        if (std::isfinite(ty) && ty > 0.0f && ty <= 0.35f) {
            liftY = ty;
        }
    }

    auto applyLightingPreset = [&](StudioLightingPreset preset, float azDeg, float exposureEv) {
        StudioLightingControls sc = baseStudioControls;
        sc.preset = preset;
        sc.rigAzimuthOffsetDeg = azDeg;
        sc.exposureOffsetEV = exposureEv;
        scene::LightingSettings evalLighting;
        scene::EnvironmentSettings evalEnv;
        evaluateStudioLightingPreset(sc, document.lighting(), document.environment(), liftY, evalLighting, evalEnv);
        preview.setEnvironment(evalEnv);
        preview.setLighting(evalLighting);
    };
    applyLightingPreset(StudioLightingPreset::DramaticSideRim, 20.0f, -0.10f);

    // Bootstrap 1 frame so CharacterRigSubsystem initializes skeleton, ozz, MotionDB, terrain & handrails
    {
        CharacterCameraControls bootCamCtrl{};
        bootCamCtrl.activePreset = CharacterCameraPreset::FullBodyFront;
        bootCamCtrl.focalLengthMm = 50.0f;
        const nlohmann::json bootCam = evaluateCharacterCameraPreset(bootCamCtrl, liftY, true);
        RenderView bootView;
        (void)bootView.setCameraProperties(bootCam);
        (void)bootView.setRenderResolution(kWidth, kHeight);
        bootView.setAdaptiveResolution(false);
        preview.bindRenderView(&bootView);
        RenderGraph bootG = sample.graph;
        if (auto* vb = bootG.findNode("VBuffer")) { vb->properties["camera"] = bootCam; }
        if (auto* st = bootG.findNode("Strands")) { st->properties["camera"] = bootCam; }
        if (auto* as = bootG.findNode("SceneAS")) { as->properties["camera"] = bootCam; }
        bootG.markDirty();
        if (!preview.render(bootG, kWidth, kHeight, "FinalBlit.color", false)) {
            spdlog::error("[M62MotionMatch] Bootstrap frame failed: {}", preview.lastLog());
            return 1;
        }
    }

    auto* rig = preview.subsystemHost()->get<CharacterRigSubsystem>();
    if (rig == nullptr || !rig->hasActiveRig() || !rig->hasMotionMatchingDatabase()) {
        spdlog::error("[M62MotionMatch] Active CharacterRig or AnnieMotionDB.mcmdb.bin unavailable.");
        return 1;
    }
    std::filesystem::create_directories(outDir);

    // ========================================================================
    // Phase 1: 4-Case 60 Hz Quantitative Classic Motion Matching Audit
    // ========================================================================
    const auto auditCases = rig->runM62MotionMatchingAudit();
    nlohmann::json auditJson = nlohmann::json::array();
    for (const auto& ac : auditCases) {
        nlohmann::json framesArr = nlohmann::json::array();
        for (const auto& fs : ac.frames) {
            framesArr.push_back({
                {"t", fs.timeSec},
                {"x", fs.posX}, {"y", fs.posY}, {"z", fs.posZ},
                {"yawDeg", fs.rootYawDeg},
                {"simSpd", fs.simSpeedMps},
                {"lagMm", fs.simToRootLagMm},
                {"cost", fs.matchCost},
                {"searchUs", fs.searchUs},
                {"prunedPct", fs.prunedPct},
                {"stepDeg", fs.maxBoneStepDeg},
                {"slideMm", fs.footSlideMm},
                {"pitchDeg", fs.leanPitchDeg},
                {"bankDeg", fs.bankRollDeg},
                {"clipId", fs.activeClipId},
                {"railSide", fs.handrailSide},
                {"styleId", fs.styleId},
                {"gait", fs.gait},
            });
        }
        auditJson.push_back({
            {"label", ac.label},
            {"backendName", ac.backendName},
            {"frameCount", ac.frameCount},
            {"durationSec", ac.durationSec},
            {"uniqueClipsMatched", ac.uniqueClipsMatched},
            {"uniqueDirectionsMatched", ac.uniqueDirectionsMatched},
            {"uniqueStylesMatched", ac.uniqueStylesMatched},
            {"clipSwitches", ac.clipSwitches},
            {"deadBlendCuts", ac.deadBlendCuts},
            {"meanMatchCost", ac.meanMatchCost},
            {"meanSearchUs", ac.meanSearchUs},
            {"meanPrunedPct", ac.meanPrunedPct},
            {"maxBoneStepDeg", ac.maxBoneStepDeg},
            {"peakAccelDeg", ac.peakAccelDeg},
            {"maxSimToRootLagMm", ac.maxSimToRootLagMm},
            {"maxSpeedMps", ac.maxSpeedMps},
            {"totalDistanceM", ac.totalDistanceM},
            {"totalFootSlideMm", ac.totalFootSlideMm},
            {"maxFootErrMm", ac.maxFootErrMm},
            {"handrailActiveDutyPct", ac.handrailActiveDutyPct},
            {"meanEvalUs", ac.meanEvalUs},
            {"turnInPlaceTriggers", ac.turnInPlaceTriggers},
            {"smBaselineMaxBoneStepDeg", ac.smBaselineMaxBoneStepDeg},
            {"smBaselineTotalFootSlideMm", ac.smBaselineTotalFootSlideMm},
            {"smBaselineUniqueClips", ac.smBaselineUniqueClips},
            {"matchedClipNames", ac.matchedClipNames},
            {"frames", std::move(framesArr)},
        });
        spdlog::info(
            "[M62Audit] {:40s} | Clips:{}(Dirs:{},Sty:{}) Sw:{} DB:{} TIP:{} | Cost:{:.2f} Prune:{:.1f}% Search:{:.1f}us | Step:{:.1f}d Acc:{:.1f}d Lag:{:.1f}mm Dist:{:.1f}m Rail:{:.1f}% | Eval:{:.1f}us/f",
            ac.label,
            ac.uniqueClipsMatched, ac.uniqueDirectionsMatched, ac.uniqueStylesMatched,
            ac.clipSwitches, ac.deadBlendCuts, ac.turnInPlaceTriggers,
            ac.meanMatchCost, ac.meanPrunedPct, ac.meanSearchUs,
            ac.maxBoneStepDeg, ac.peakAccelDeg, ac.maxSimToRootLagMm, ac.totalDistanceM,
            ac.handrailActiveDutyPct, ac.meanEvalUs);
    }

    // ========================================================================
    // Phase 2: 8-Shot 1080p RTX 5070 Ti Classic Motion Matching Showcase
    // ========================================================================
    enum class M62ShotKind : uint8_t {
        CurveWalkArc,
        ReversalRunBurst,
        StrafeDiagFL,
        StrafeBackR,
        StyleGoetiaSprint,
        StyleVanargandRun,
        StageStairsLeftRail,
        HeroRampLanternRailDoF,
    };

    struct M62Shot {
        const char* name;
        const char* desc;
        M62ShotKind kind;
        CharacterMotionStyle style;
        float simDurationSec;
        bool handrailOn;
        CharacterHandheldPropPreset prop;
        StudioLightingPreset lightingPreset;
        float lightAzDeg;
        float exposureEv;
        float orbitAzimuthDeg;
        float orbitElevationDeg;
        float distanceScale;
        float targetHeightOffsetM;
        bool followHeading;
        bool dofEnabled;
        float dofFstop;
    };

    const std::array<M62Shot, 8> shots = {{
        {
            "01_MM_CurveTurn_WalkFL_Arc",
            "M6.2 Classic MM | AutoTrajectoryDemo Curved Walk Arc + Centripetal Bank + SoA Dead Blend",
            M62ShotKind::CurveWalkArc, CharacterMotionStyle::AutoAll, 1.35f, false, CharacterHandheldPropPreset::None,
            StudioLightingPreset::DualRimWarmCool, 24.0f, -0.06f,
            30.0f, 5.0f, 0.96f, 0.02f, true, false, 2.8f,
        },
        {
            "02_MM_180Reversal_BriskRun",
            "M6.2 Classic MM | Sharp 180 deg Reversal -> SIMD Matched Run + Forward Accel Lean",
            M62ShotKind::ReversalRunBurst, CharacterMotionStyle::AutoAll, 1.35f, false, CharacterHandheldPropPreset::None,
            StudioLightingPreset::DualRimWarmCool, -135.0f, 0.02f,
            -30.0f, 5.0f, 0.96f, 0.02f, true, false, 2.8f,
        },
        {
            "03_MM_8Way_Strafe_DiagonalFL",
            "M6.2 Classic MM | 8-Way Strafe Lock-On (Diagonal Forward-Left, SQ8Way) + Eye-Gaze Lock",
            M62ShotKind::StrafeDiagFL, CharacterMotionStyle::SQ8Way, 0.95f, false, CharacterHandheldPropPreset::None,
            StudioLightingPreset::DualRimWarmCool, 18.0f, -0.06f,
            24.0f, 4.0f, 0.94f, 0.03f, false, false, 2.8f,
        },
        {
            "04_MM_8Way_Strafe_BackRight",
            "M6.2 Classic MM | 8-Way Strafe Lock-On (Backward-Right, SQ8Way) + 360 deg Directional Retrieval",
            M62ShotKind::StrafeBackR, CharacterMotionStyle::SQ8Way, 0.95f, false, CharacterHandheldPropPreset::None,
            StudioLightingPreset::DualRimWarmCool, 18.0f, -0.06f,
            24.0f, 4.0f, 0.94f, 0.03f, false, false, 2.8f,
        },
        {
            "05_MM_Style_Goetia_Sprint",
            "M6.2 Classic MM | Goetia Arcane Style Sprint (mt_sprintforward + Dead-Blended Burst)",
            M62ShotKind::StyleGoetiaSprint, CharacterMotionStyle::Goetia, 0.95f, false, CharacterHandheldPropPreset::None,
            StudioLightingPreset::DualRimWarmCool, 24.0f, -0.06f,
            30.0f, 5.0f, 0.96f, 0.03f, true, false, 2.8f,
        },
        {
            "06_MM_Style_Vanargand_Run",
            "M6.2 Classic MM | Vanargand II Agile Style Curving Run + Dynamic SMP Skirt Flow",
            M62ShotKind::StyleVanargandRun, CharacterMotionStyle::Vanargand, 1.05f, false, CharacterHandheldPropPreset::None,
            StudioLightingPreset::DramaticSideRim, 24.0f, -0.08f,
            28.0f, 5.0f, 0.96f, 0.03f, true, false, 2.8f,
        },
        {
            "07_MM_Stage_Stairs5_LeftRail",
            "M6.2 Classic MM | Runway Style 5-Step Stairs Climb + Left Brass Handrail + Pelvis Drop",
            M62ShotKind::StageStairsLeftRail, CharacterMotionStyle::Runway, 1.55f, true, CharacterHandheldPropPreset::None,
            StudioLightingPreset::DualRimWarmCool, -135.0f, 0.02f,
            -30.0f, 5.0f, 0.94f, 0.04f, true, false, 2.8f,
        },
        {
            "08_Hero_MM_Ramp14_Lantern_Rail_DoF",
            "M6.2 Full-Stack Hero | Classic MM Ramp Climb + Left Warm Lantern + Right Rail + f/2.8 DoF",
            M62ShotKind::HeroRampLanternRailDoF, CharacterMotionStyle::Runway, 1.40f, true, CharacterHandheldPropPreset::BrassLanternLeft,
            StudioLightingPreset::DramaticSideRim, 26.0f, -0.14f,
            32.0f, 4.0f, 0.88f, 0.04f, false, true, 2.8f,
        },
    }};

    nlohmann::json shotsJson = nlohmann::json::array();
    for (size_t idx = 0u; idx < shots.size(); ++idx) {
        const auto& shot = shots[idx];
        applyLightingPreset(shot.lightingPreset, shot.lightAzDeg, shot.exposureEv);

        CharacterRigRuntimeControls rc = baseRigControls;
        rc.enabled = true;
        rc.posePreset = CharacterPosePreset::AnimationStateMachine;
        rc.animTimelinePreset = CharacterAnimTimelinePreset::Off;
        rc.animApplyTurnRootYaw = true;
        rc.ozzAnimationEnabled = true;
        rc.ozzPartialMask = CharacterOzzPartialMask::Off;
        rc.ozzAdditiveLayerEnabled = false;
        rc.ozzTwoBoneIkEnabled = true;
        rc.ozzLegIkSoften = 0.97f;
        rc.ozzAimIkEnabled = true;
        rc.ozzFootLockEnabled = true;
        rc.ozzFootLockWeight = 1.0f;
        rc.ozzFootAnkleAlignEnabled = true;
        rc.ozzFootAnkleAlignStrength = 0.88f;
        rc.rootMotionMode = CharacterRootMotionMode::InPlace;
        rc.rootMotionSpeedScale = 1.0f;
        rc.terrainAdaptationEnabled = true;
        rc.terrainMode = CharacterTerrainMode::AutoScene;
        rc.terrainNormalAlignStrength = 0.92f;
        rc.terrainMaxSlopeDeg = 32.0f;
        rc.terrainMaxPelvisDropM = 0.16f;
        rc.handIkEnabled = true;
        rc.handrailContactEnabled = shot.handrailOn;
        rc.handrailContactWeight = 1.0f;
        rc.handheldPropPreset = shot.prop;
        rc.propPendulumEnabled = true;
        rc.propPendulumAmplitude = 1.05f;
        rc.worldReachEnabled = false;
        rc.propInteractMode = CharacterPropInteractMode::Off;
        rc.inertialPostureEnabled = true;
        rc.inertialPostureStrength = 1.05f;
        rc.strideWarpingEnabled = true;
        rc.orientationWarpingEnabled = true;
        rc.turnInPlaceEnabled = false;
        rc.deadBlendingEnabled = true;
        rc.deadBlendHalflifeSec = 0.11f;
        rc.deadBlendDurationSec = 0.24f;
        rc.motionBackendKind = CharacterMotionBackendKind::ClassicMotionMatching;
        rc.motionMatchingStyle = shot.style;
        rc.motionMatchingTrajectoryWeight = 1.35f;
        rc.motionMatchingPoseWeight = 1.00f;
        rc.motionMatchingContinuationBias = 0.22f;
        rc.motionMatchingSearchIntervalSec = 0.08f;
        rc.motionMatchingAllowDodge = false;
        rc.motionControlStageBoundsClamp = true;
        rc.legIkEnabled = true;
        rc.clipFloorContactIk = true;
        rc.clipAdditiveBreathing = true;
        rc.breathingEnabled = true;
        rc.idleMicroMotionEnabled = false;
        rc.clipPlaying = true;
        rc.clipLoop = true;
        rc.clipPlaybackSpeed = 1.0f;
        rc.facialAnimationEnabled = true;
        rc.rigLogicEnabled = true;
        rc.dynamicWrinklesEnabled = true;
        rc.eyeOpticsEnabled = true;
        rc.tearLineWetnessEnabled = true;
        rc.cheekBlushEnabled = true;
        rc.autoBlinkEnabled = false;
        rc.eyeMicroSaccadesEnabled = false;
        rc.eyeGazeMode = CharacterEyeGazeMode::LookAtCamera;
        rc.headGazeFollowEnabled = true;
        rc.headGazeFollowWeight = 0.72f;
        rc.headGazeSmoothingSec = 0.12f;
        rc.facialPerformancePreset = CharacterFacialPerformancePreset::Off;
        rc.smpPhysicsEnabled = true;
        rc.smpWindStrength = 0.24f;
        rc.softBodyEnabled = true;
        rc.fixedTimeSeconds = -1.0f;
        rc.fixedStepDeltaSeconds = kDt;

        rig->setControls(rc);
        rig->resetAnimationHistory();
        rig->resetRootMotionPose();
        rig->resetFacialMorphWeights();
        rig->resetRigLogicGuiControls();
        rig->applyFacialExpressionPreset(CharacterFacialExpressionPreset::SoftSmile);
        (void)rig->selectMotionSynthesisBackendKind(CharacterMotionBackendKind::ClassicMotionMatching, true);

        if (shot.kind == M62ShotKind::CurveWalkArc) {
            rig->setMotionControlMode(CharacterMotionControlMode::AutoTrajectoryDemo, true);
            rig->setRootWorldPose(float3(-0.04f, 0.0f, -0.35f), 0.0f, true);
        } else if (shot.kind == M62ShotKind::ReversalRunBurst) {
            rig->setMotionControlMode(CharacterMotionControlMode::ThirdPersonPlay, true);
            rig->setRootWorldPose(float3(0.10f, 0.0f, 1.45f), 0.0f, true);
        } else if (shot.kind == M62ShotKind::StrafeDiagFL) {
            rig->setMotionControlMode(CharacterMotionControlMode::StrafeLockOn, true);
            rig->setRootWorldPose(float3(-0.08f, 0.0f, -0.35f), 0.0f, true);
        } else if (shot.kind == M62ShotKind::StrafeBackR) {
            rig->setMotionControlMode(CharacterMotionControlMode::StrafeLockOn, true);
            rig->setRootWorldPose(float3(0.45f, 0.0f, 0.35f), 0.0f, true);
        } else if (shot.kind == M62ShotKind::StyleGoetiaSprint) {
            rig->setMotionControlMode(CharacterMotionControlMode::ThirdPersonPlay, true);
            rig->setRootWorldPose(float3(-0.04f, 0.0f, -2.05f), 0.0f, true);
        } else if (shot.kind == M62ShotKind::StyleVanargandRun) {
            rig->setMotionControlMode(CharacterMotionControlMode::ThirdPersonPlay, true);
            rig->setRootWorldPose(float3(-0.04f, 0.0f, -1.35f), 0.0f, true);
        } else if (shot.kind == M62ShotKind::StageStairsLeftRail) {
            rig->setMotionControlMode(CharacterMotionControlMode::ThirdPersonPlay, true);
            rig->setRootWorldPose(float3(-0.02f, 0.0f, 0.25f), 180.0f, true);
        } else if (shot.kind == M62ShotKind::HeroRampLanternRailDoF) {
            rig->setMotionControlMode(CharacterMotionControlMode::ThirdPersonPlay, true);
            rig->setRootWorldPose(float3(-0.02f, 0.0f, -0.20f), 0.0f, true);
        }

        CharacterCameraControls camCtrl{};
        camCtrl.activePreset = CharacterCameraPreset::FullBodyFront;
        camCtrl.focalLengthMm = 50.0f;
        camCtrl.orbitAzimuthOffsetDeg = shot.orbitAzimuthDeg;
        camCtrl.orbitElevationOffsetDeg = shot.orbitElevationDeg;
        camCtrl.distanceScale = shot.distanceScale;
        camCtrl.targetHeightOffsetM = shot.targetHeightOffsetM;
        camCtrl.followCharacterRoot = true;
        camCtrl.followCharacterHeading = shot.followHeading;
        camCtrl.followDampingTauSec = 0.12f;

        float3 smoothedCamRoot(0.0f, 0.0f, 0.0f);
        float smoothedCamYaw = 0.0f;
        bool camInit = false;
        auto updateDampedCameraJson = [&](bool snap) -> nlohmann::json {
            const float3 liveRoot = rig->liveRootWorldOffset();
            const float liveYaw = rig->liveRootWorldHeadingYawDeg();
            if (snap || !camInit || camCtrl.followDampingTauSec <= 1e-4f) {
                smoothedCamRoot = liveRoot;
                smoothedCamYaw = liveYaw;
                camInit = true;
            } else {
                const float alpha = 1.0f - std::exp(-kDt / std::clamp(camCtrl.followDampingTauSec, 0.01f, 1.0f));
                smoothedCamRoot = smoothedCamRoot + (liveRoot - smoothedCamRoot) * alpha;
                const float err = wrapAngleDeg180(liveYaw - smoothedCamYaw);
                smoothedCamYaw = wrapAngleDeg180(smoothedCamYaw + err * alpha);
            }
            const std::array<double, 3> rootOff{
                static_cast<double>(smoothedCamRoot.x),
                static_cast<double>(smoothedCamRoot.y),
                static_cast<double>(smoothedCamRoot.z),
            };
            return evaluateCharacterCameraPreset(camCtrl, liftY, /*isMetricFullBody=*/true, rootOff, static_cast<double>(smoothedCamYaw));
        };

        auto feedInput = [&](uint32_t frameIdx) {
            const float ft = static_cast<float>(frameIdx) * kDt;
            if (shot.kind == M62ShotKind::ReversalRunBurst) {
                if (ft < 0.45f) {
                    rig->setMotionControlLiveInput(float2(0.0f, 1.0f), 0.0f, false, CharacterMotionGait::Walk, true);
                } else {
                    rig->setMotionControlLiveInput(float2(-0.12f, -1.0f), 180.0f, false, CharacterMotionGait::Run, true);
                }
            } else if (shot.kind == M62ShotKind::StrafeDiagFL) {
                rig->setMotionControlLiveInput(float2(0.707f, 0.707f), 0.0f, true, CharacterMotionGait::Walk, true);
            } else if (shot.kind == M62ShotKind::StrafeBackR) {
                rig->setMotionControlLiveInput(float2(-0.707f, -0.707f), 0.0f, true, CharacterMotionGait::Walk, true);
            } else if (shot.kind == M62ShotKind::StyleGoetiaSprint) {
                rig->setMotionControlLiveInput(float2(0.0f, 1.0f), 0.0f, false, CharacterMotionGait::Sprint, true);
            } else if (shot.kind == M62ShotKind::StyleVanargandRun) {
                rig->setMotionControlLiveInput(float2(0.06f, 0.998f), 0.0f, false, CharacterMotionGait::Run, true);
            } else if (shot.kind == M62ShotKind::StageStairsLeftRail) {
                rig->setMotionControlLiveInput(float2(0.0f, -1.0f), 180.0f, false, CharacterMotionGait::Walk, true);
            } else if (shot.kind == M62ShotKind::HeroRampLanternRailDoF) {
                rig->setMotionControlLiveInput(float2(0.0f, 1.0f), 0.0f, false, CharacterMotionGait::Walk, true);
            }
        };

        const uint32_t totalFrames = static_cast<uint32_t>(std::round(shot.simDurationSec / kDt));
        const uint32_t preFrames = (totalFrames > kWarmFrames) ? (totalFrames - kWarmFrames) : 0u;
        for (uint32_t pf = 0u; pf < preFrames; ++pf) {
            feedInput(pf);
            const nlohmann::json stepCam = updateDampedCameraJson(pf == 0u);
            if (stepCam.contains("eye") && stepCam["eye"].is_array() && stepCam["eye"].size() == 3u) {
                rig->setGazeCameraWorldPos(float3(
                    stepCam["eye"][0].get<float>(),
                    stepCam["eye"][1].get<float>(),
                    stepCam["eye"][2].get<float>()));
            }
            rig->advanceDeterministicPose(kDt);
        }

        RenderView view;
        if (!view.setRenderResolution(kWidth, kHeight)) {
            spdlog::error("[M62MotionMatch] Failed to configure RenderView for {}", shot.name);
            return 1;
        }
        view.setAdaptiveResolution(false);
        preview.bindRenderView(&view);

        RenderGraph g = sample.graph;
        applyDlssSrOverrides(g, dlssOverrides);
        if (auto* dof = g.findNode(kDepthOfFieldGraphNodeName)) {
            dof->properties["enabled"] = shot.dofEnabled;
            dof->properties["fStop"] = shot.dofFstop;
            dof->properties["focalLengthMm"] = 50.0f;
            dof->properties["maxBlurRadiusPx"] = 28.0f;
            dof->properties["bokehHighlightBoost"] = 0.35f;
        }

        double lastGpuMs = 0.0;
        for (uint32_t f = 0u; f < kWarmFrames; ++f) {
            feedInput(preFrames + f);
            const nlohmann::json cam = updateDampedCameraJson(false);
            const float3 camEye(
                cam["eye"][0].get<float>(),
                cam["eye"][1].get<float>(),
                cam["eye"][2].get<float>());
            const float3 camCenter(
                cam["center"][0].get<float>(),
                cam["center"][1].get<float>(),
                cam["center"][2].get<float>());
            rig->setGazeCameraWorldPos(camEye);

            (void)view.setCameraProperties(cam);
            if (f == 0u) {
                view.cameraCut();
                if (auto* vb = g.findNode("VBuffer")) { vb->properties["camera"] = cam; vb->properties["temporalJitter"] = true; }
                if (auto* st = g.findNode("Strands")) { st->properties["camera"] = cam; st->properties["rasterMode"] = "meshShader"; st->properties["temporalJitter"] = true; }
                if (auto* as = g.findNode("SceneAS")) { as->properties["camera"] = cam; }
            }
            if (shot.dofEnabled) {
                if (auto* dof = g.findNode(kDepthOfFieldGraphNodeName)) {
                    const float3 delta = camCenter - camEye;
                    const float cDist = std::max(length(delta), 0.1f);
                    const float3 fwd = delta * (1.0f / cDist);
                    float focusM = cDist;
                    CharacterEyeAutoFocusResult eyeAf{};
                    if (rig->getLiveEyeAutoFocusWorldPos(&document, camEye, fwd, eyeAf)) {
                        const float3 toEye = eyeAf.anchorWorldPos - camEye;
                        const float viewZ = dot(toEye, fwd);
                        if (std::isfinite(viewZ) && viewZ > 0.1f) {
                            focusM = viewZ;
                        }
                    }
                    if (f == 0u) {
                        dof->properties["focusDistanceM"] = focusM;
                    } else {
                        (void)g.setNodeRuntimeProperty(dof->id, "focusDistanceM", focusM);
                    }
                }
            }
            if (f == 0u) {
                const int resetVal = static_cast<int>(idx + 1u);
                if (auto* sim = g.findNode("SimGuides")) { sim->properties["resetSerial"] = resetVal; }
                if (auto* res = g.findNode("Resolve")) { res->properties["resetSerial"] = resetVal; }
                if (auto* fc = g.findNode("FringeComposite")) { fc->properties["resetSerial"] = resetVal; }
                g.markDirty();
            }
            const bool readback = (f == kWarmFrames - 1u);
            if (!preview.render(g, kWidth, kHeight, "FinalBlit.color", readback)) {
                spdlog::error("[M62MotionMatch] Render failed on {} frame {}: {}", shot.name, f, preview.lastLog());
                return 1;
            }
            std::vector<RenderGraphExecutionStats> stats;
            if (preview.collectCompletedGpuExecutionStats().transform([&](auto v) { stats = std::move(v); }) && !stats.empty()) {
                lastGpuMs = stats.back().gpuMilliseconds;
            }
        }

        writeRgba8Ppm(outDir / (std::string(shot.name) + ".ppm"), preview.pixels(), kWidth, kHeight);
        const CharacterRigStatus st = rig->status();
        shotsJson.push_back({
            {"shot", shot.name},
            {"desc", shot.desc},
            {"style", characterMotionStyleName(shot.style)},
            {"backend", st.motionSynthesisBackendName},
            {"matchedClip", st.motionMatchedClipName},
            {"matchedTimeSec", st.motionMatchedClipTimeSec},
            {"matchCost", st.motionSynthesisCost},
            {"prunedPct", st.motionLastPrunedPct},
            {"searchUs", st.motionLastSearchUs},
            {"clipSwitches", st.motionClipSwitchCount},
            {"deadBlendCuts", st.deadBlendCutCount},
            {"gait", characterMotionGaitLabel(st.motionControlGait)},
            {"simSpeedMps", std::hypot(st.simBoneWorldVel.x, st.simBoneWorldVel.z)},
            {"simToRootLagMm", st.simToRootLagMm},
            {"maxBoneStepDeg", st.lastMaxBoneStepDeg},
            {"leanPitchDeg", st.inertialLeanPitchDeg},
            {"bankRollDeg", st.inertialBankRollDeg},
            {"handrailActive", st.handrailContactActive},
            {"handrailSide", st.handrailActiveSide},
            {"gpuMs", lastGpuMs},
        });
        spdlog::info(
            "[M62MotionMatch] {:36s} | Clip:{:24s} @{:.2f}s | Cost:{:.2f} Prune:{:.1f}% {:.1f}us | Spd:{:.2f}m/s Lag:{:.1f}mm Rail:{} | GPU={:.2f}ms",
            shot.name,
            st.motionMatchedClipName.empty() ? "-" : st.motionMatchedClipName,
            st.motionMatchedClipTimeSec,
            st.motionSynthesisCost,
            st.motionLastPrunedPct,
            st.motionLastSearchUs,
            std::hypot(st.simBoneWorldVel.x, st.simBoneWorldVel.z),
            st.simToRootLagMm,
            st.handrailContactActive ? (st.handrailActiveSide == 0 ? "L" : "R") : "-",
            lastGpuMs);
    }

    const CharacterRigStatus finalSt = rig->status();
    const nlohmann::json fullReport = {
        {"scene", resolvedScene.filename().string()},
        {"sampleId", sampleId},
        {"activeBackend", finalSt.motionSynthesisBackendName},
        {"motionDbClipCount", finalSt.motionDbClipCount},
        {"motionDbFrameCount", finalSt.motionDbFrameCount},
        {"motionDbSearchableFrames", finalSt.motionDbSearchableFrames},
        {"motionMatchingAudit", auditJson},
        {"shots", shotsJson},
    };
    std::ofstream repOut(outDir / "m62_motion_matching_report.json", std::ios::trunc);
    repOut << fullReport.dump(2) << "\n";
    spdlog::info("[M62MotionMatch] Completed 4x 60Hz Motion Matching audits + 8 RTX 5070 Ti shots -> {}", outDir.string());
    return 0;
}

int runM63LearnedMotionMatchingShowcaseCapture(
    const std::string& sampleId,
    const std::string& explicitScenePath,
    const std::string& hdriOverride,
    const metallic::render::CharacterRigRuntimeControls& baseRigControls,
    const metallic::render::StudioLightingControls& baseStudioControls,
    const std::filesystem::path& outDir,
    const DLSSSROverrides& dlssOverrides)
{
    using namespace metallic;
    using namespace metallic::render;

    std::string log;
    RenderSampleLoadResult sample;
    if (!loadBuiltInRenderSample(sampleId, sample, log)) {
        spdlog::error("[M63NeuralLMM] Failed to load sample '{}': {}", sampleId, log);
        return 1;
    }
    if (!explicitScenePath.empty() && !setRenderSampleScenePath(sample, explicitScenePath, log)) {
        spdlog::error("[M63NeuralLMM] Failed to override scene '{}': {}", explicitScenePath, log);
        return 1;
    }

    const std::filesystem::path resolvedScene = resolveProjectPath(sample.desc.scenePath);
    scene::SceneDocument document;
    if (!document.load(resolvedScene)) {
        spdlog::error("[M63NeuralLMM] Failed to load scene: {}", resolvedScene.string());
        return 1;
    }
    if (!hdriOverride.empty()) {
        auto env = document.environment();
        env.path = resolveProjectPath(hdriOverride);
        env.enabled = true;
        document.setEnvironment(env);
    }

    const auto taskInit = task::initializeTaskSystem({});
    if (!taskInit) { return 1; }
    struct TaskGuard { ~TaskGuard() { task::shutdownTaskSystem(); } } taskGuard;
    if (!SDL_Init(SDL_INIT_VIDEO)) { return 1; }
    struct SDLGuard { ~SDLGuard() { SDL_Quit(); } } sdlGuard;

    constexpr uint32_t kWidth = 1920u;
    constexpr uint32_t kHeight = 1080u;
    constexpr float kDt = 1.0f / 60.0f;
    constexpr uint32_t kWarmFrames = 14u;

    CharacterRigRuntimeControls initCtrl = baseRigControls;
    initCtrl.enabled = true;
    initCtrl.posePreset = CharacterPosePreset::AnimationStateMachine;
    initCtrl.animTimelinePreset = CharacterAnimTimelinePreset::Off;
    initCtrl.clipPlaying = true;
    initCtrl.clipLoop = true;
    initCtrl.ozzAnimationEnabled = true;
    initCtrl.ozzTwoBoneIkEnabled = true;
    initCtrl.ozzAimIkEnabled = true;
    initCtrl.ozzFootLockEnabled = true;
    initCtrl.ozzFootAnkleAlignEnabled = true;
    initCtrl.terrainAdaptationEnabled = true;
    initCtrl.terrainMode = CharacterTerrainMode::AutoScene;
    initCtrl.handIkEnabled = true;
    initCtrl.handrailContactEnabled = true;
    initCtrl.inertialPostureEnabled = true;
    initCtrl.strideWarpingEnabled = true;
    initCtrl.orientationWarpingEnabled = true;
    initCtrl.deadBlendingEnabled = true;
    initCtrl.deadBlendHalflifeSec = 0.11f;
    initCtrl.deadBlendDurationSec = 0.24f;
    initCtrl.motionBackendKind = CharacterMotionBackendKind::LearnedMotionMatching;
    initCtrl.motionControlMode = CharacterMotionControlMode::ThirdPersonPlay;
    initCtrl.smpPhysicsEnabled = true;
    initCtrl.softBodyEnabled = true;
    initCtrl.facialAnimationEnabled = true;
    initCtrl.rigLogicEnabled = true;
    initCtrl.dynamicWrinklesEnabled = true;
    initCtrl.eyeOpticsEnabled = true;
    initCtrl.tearLineWetnessEnabled = true;
    initCtrl.cheekBlushEnabled = true;
    initCtrl.fixedTimeSeconds = -1.0f;
    initCtrl.fixedStepDeltaSeconds = kDt;

    RenderGraphPreviewRenderer preview;
    if (!preview.subsystemHost()->configure<EnvironmentLightingSubsystem>(
            {.initialDecodeTimeoutMilliseconds = 15000}, log)) {
        spdlog::error("[M63NeuralLMM] Configure EnvironmentLightingSubsystem failed: {}", log);
        return 1;
    }
    if (!preview.subsystemHost()->configure<CharacterRigSubsystem>(
            {.initialControls = initCtrl}, log)) {
        spdlog::error("[M63NeuralLMM] Configure CharacterRigSubsystem failed: {}", log);
        return 1;
    }
    if (!preview.initialize(false, true, false, false, {}, sample.desc.requiresStreamline)) {
        spdlog::error("[M63NeuralLMM] Preview init failed: {}", preview.lastLog());
        return 1;
    }
    preview.bindRuntimeScene(&document);

    float liftY = 0.0f;
    if (!document.sources().empty()) {
        const float ty = document.sources().front().mountMatrix.a13;
        if (std::isfinite(ty) && ty > 0.0f && ty <= 0.35f) {
            liftY = ty;
        }
    }

    auto applyLightingPreset = [&](StudioLightingPreset preset, float azDeg, float exposureEv) {
        StudioLightingControls sc = baseStudioControls;
        sc.preset = preset;
        sc.rigAzimuthOffsetDeg = azDeg;
        sc.exposureOffsetEV = exposureEv;
        scene::LightingSettings evalLighting;
        scene::EnvironmentSettings evalEnv;
        evaluateStudioLightingPreset(sc, document.lighting(), document.environment(), liftY, evalLighting, evalEnv);
        preview.setEnvironment(evalEnv);
        preview.setLighting(evalLighting);
    };
    applyLightingPreset(StudioLightingPreset::DramaticSideRim, 20.0f, -0.10f);

    {
        CharacterCameraControls bootCamCtrl{};
        bootCamCtrl.activePreset = CharacterCameraPreset::FullBodyFront;
        bootCamCtrl.focalLengthMm = 50.0f;
        const nlohmann::json bootCam = evaluateCharacterCameraPreset(bootCamCtrl, liftY, true);
        RenderView bootView;
        (void)bootView.setCameraProperties(bootCam);
        (void)bootView.setRenderResolution(kWidth, kHeight);
        bootView.setAdaptiveResolution(false);
        preview.bindRenderView(&bootView);
        RenderGraph bootG = sample.graph;
        if (auto* vb = bootG.findNode("VBuffer")) { vb->properties["camera"] = bootCam; }
        if (auto* st = bootG.findNode("Strands")) { st->properties["camera"] = bootCam; }
        if (auto* as = bootG.findNode("SceneAS")) { as->properties["camera"] = bootCam; }
        bootG.markDirty();
        if (!preview.render(bootG, kWidth, kHeight, "FinalBlit.color", false)) {
            spdlog::error("[M63NeuralLMM] Bootstrap frame failed: {}", preview.lastLog());
            return 1;
        }
    }

    auto* rig = preview.subsystemHost()->get<CharacterRigSubsystem>();
    if (rig == nullptr || !rig->hasActiveRig() || !rig->hasLearnedMotionMatchingModel()) {
        spdlog::error("[M63NeuralLMM] Active CharacterRig or NeuralLMM (AnnieLearnedMM.mclmm.json) unavailable.");
        return 1;
    }
    std::filesystem::create_directories(outDir);

    // ========================================================================
    // Phase 1: 5x2 Head-to-Head 60 Hz Classic MM vs Neural Learned MM Audit
    // ========================================================================
    const auto auditCases = rig->runM63LearnedVsClassicAudit();
    nlohmann::json auditJson = nlohmann::json::array();
    for (const auto& ac : auditCases) {
        auditJson.push_back({
            {"label", ac.label},
            {"backendName", ac.backendName},
            {"frameCount", ac.frameCount},
            {"durationSec", ac.durationSec},
            {"clipSwitches", ac.clipSwitches},
            {"deadBlendCuts", ac.deadBlendCuts},
            {"meanMatchCost", ac.meanMatchCost},
            {"meanSearchUs", ac.meanSearchUs},
            {"lmmMeanDecompUs", ac.lmmMeanDecompUs},
            {"lmmMeanStepperUs", ac.lmmMeanStepperUs},
            {"lmmMeanProjectorUs", ac.lmmMeanProjectorUs},
            {"lmmProjectionCount", ac.lmmProjectionCount},
            {"maxBoneStepDeg", ac.maxBoneStepDeg},
            {"peakAccelDeg", ac.peakAccelDeg},
            {"maxSimToRootLagMm", ac.maxSimToRootLagMm},
            {"maxSpeedMps", ac.maxSpeedMps},
            {"totalDistanceM", ac.totalDistanceM},
            {"totalFootSlideMm", ac.totalFootSlideMm},
            {"maxFootErrMm", ac.maxFootErrMm},
            {"handrailActiveDutyPct", ac.handrailActiveDutyPct},
            {"meanEvalUs", ac.meanEvalUs},
            {"turnInPlaceTriggers", ac.turnInPlaceTriggers},
        });
        spdlog::info(
            "[M63Audit] {:36s} | Cuts:{:2} Projs:{:2} TIP:{} | D:{:5.1f} S:{:5.1f} P:{:5.1f}us | Step:{:5.1f}d Acc:{:5.1f}d Slide:{:5.1f}mm Lag:{:5.1f}mm Dist:{:4.1f}m Rail:{:4.1f}% | Eval:{:6.1f}us/f",
            ac.label,
            ac.deadBlendCuts, ac.lmmProjectionCount, ac.turnInPlaceTriggers,
            ac.lmmMeanDecompUs, ac.lmmMeanStepperUs, ac.meanSearchUs,
            ac.maxBoneStepDeg, ac.peakAccelDeg, ac.totalFootSlideMm, ac.maxSimToRootLagMm,
            ac.totalDistanceM, ac.handrailActiveDutyPct, ac.meanEvalUs);
    }

    // ========================================================================
    // Phase 2: 8-Shot 1080p RTX 5070 Ti Classic vs Neural LMM & 5-Style Morph Showcase
    // ========================================================================
    enum class M63ShotKind : uint8_t {
        WalkArcClassic,
        WalkArcLmm,
        Lmm180ReversalRun,
        LmmStrafeDiagFL,
        LmmMorphRunwayVanargand,
        LmmMorphGoetiaLeviathan,
        LmmStairs5LeftRail,
        HeroLmmRampLanternRailDoF,
    };
    struct M63Shot {
        const char* name;
        const char* desc;
        M63ShotKind kind;
        CharacterMotionBackendKind backend;
        CharacterMotionStyle style;
        bool morphEnabled;
        std::array<float, kLmmStyleDim> morphWeights;
        float simDurationSec;
        bool handrailOn;
        CharacterHandheldPropPreset prop;
        StudioLightingPreset lightingPreset;
        float lightAzDeg;
        float exposureEv;
        float orbitAzimuthDeg;
        float orbitElevationDeg;
        float distanceScale;
        float targetHeightOffsetM;
        bool followHeading;
        bool dofEnabled;
        float dofFstop;
    };

    const std::array<M63Shot, 8> shots = {{
        {
            "01_AB_ClassicMM_WalkArc",
            "M6.3 A/B Baseline | Classic MM (SIMD AABB) Runway Curved Walk Arc",
            M63ShotKind::WalkArcClassic, CharacterMotionBackendKind::ClassicMotionMatching, CharacterMotionStyle::Runway,
            false, {0.0f, 1.0f, 0.0f, 0.0f, 0.0f}, 1.20f, false, CharacterHandheldPropPreset::None,
            StudioLightingPreset::DualRimWarmCool, 24.0f, -0.06f, -26.0f, 5.0f, 0.96f, 0.02f, true, false, 2.8f,
        },
        {
            "02_AB_NeuralLMM_WalkArc",
            "M6.3 A/B Neural LMM | SimdMlpRuntime AVX2/FMA Runway Curved Walk Arc (Direct 24-Bone TRS)",
            M63ShotKind::WalkArcLmm, CharacterMotionBackendKind::LearnedMotionMatching, CharacterMotionStyle::Runway,
            false, {0.0f, 1.0f, 0.0f, 0.0f, 0.0f}, 1.20f, false, CharacterHandheldPropPreset::None,
            StudioLightingPreset::DualRimWarmCool, 24.0f, -0.06f, -26.0f, 5.0f, 0.96f, 0.02f, true, false, 2.8f,
        },
        {
            "03_LMM_180Reversal_Run",
            "M6.3 Neural LMM | Sharp 180 deg Reversal -> Projector Cut + SoA Dead Blend + Run Burst",
            M63ShotKind::Lmm180ReversalRun, CharacterMotionBackendKind::LearnedMotionMatching, CharacterMotionStyle::Runway,
            false, {0.0f, 1.0f, 0.0f, 0.0f, 0.0f}, 1.25f, false, CharacterHandheldPropPreset::None,
            StudioLightingPreset::DualRimWarmCool, -135.0f, 0.02f, 26.0f, 5.0f, 0.96f, 0.02f, true, false, 2.8f,
        },
        {
            "04_LMM_8Way_Strafe_DiagFL",
            "M6.3 Neural LMM | 8-Way Strafe Lock-On Diagonal Forward-Left (SQ8Way) + Eye-Gaze Lock",
            M63ShotKind::LmmStrafeDiagFL, CharacterMotionBackendKind::LearnedMotionMatching, CharacterMotionStyle::SQ8Way,
            false, {1.0f, 0.0f, 0.0f, 0.0f, 0.0f}, 0.95f, false, CharacterHandheldPropPreset::None,
            StudioLightingPreset::DualRimWarmCool, 18.0f, -0.06f, -24.0f, 4.0f, 0.94f, 0.03f, false, false, 2.8f,
        },
        {
            "05_LMM_StyleMorph_RunwayVanargand_50_50",
            "M6.3 Neural LMM | Continuous 50/50 Runway + Vanargand Latent Style Morphing Run",
            M63ShotKind::LmmMorphRunwayVanargand, CharacterMotionBackendKind::LearnedMotionMatching, CharacterMotionStyle::Runway,
            true, {0.0f, 0.5f, 0.0f, 0.5f, 0.0f}, 0.95f, false, CharacterHandheldPropPreset::None,
            StudioLightingPreset::DramaticSideRim, 24.0f, -0.08f, -28.0f, 5.0f, 0.96f, 0.03f, true, false, 2.8f,
        },
        {
            "06_LMM_StyleMorph_GoetiaLeviathan_50_50",
            "M6.3 Neural LMM | Continuous 50/50 Goetia Arcane + Leviathan Heroic Latent Sprint Morph",
            M63ShotKind::LmmMorphGoetiaLeviathan, CharacterMotionBackendKind::LearnedMotionMatching, CharacterMotionStyle::Goetia,
            true, {0.0f, 0.0f, 0.5f, 0.0f, 0.5f}, 0.80f, false, CharacterHandheldPropPreset::None,
            StudioLightingPreset::DualRimWarmCool, 24.0f, -0.06f, -30.0f, 5.0f, 0.96f, 0.03f, true, false, 2.8f,
        },
        {
            "07_LMM_Stairs5_LeftHandrail",
            "M6.3 Neural LMM | 5-Step Stairs Climb + Left Brass Handrail IK + M6.2.5 Smooth Pelvis",
            M63ShotKind::LmmStairs5LeftRail, CharacterMotionBackendKind::LearnedMotionMatching, CharacterMotionStyle::Runway,
            false, {0.0f, 1.0f, 0.0f, 0.0f, 0.0f}, 1.55f, true, CharacterHandheldPropPreset::None,
            StudioLightingPreset::DualRimWarmCool, -135.0f, 0.02f, -30.0f, 5.0f, 0.94f, 0.04f, true, false, 2.8f,
        },
        {
            "08_Hero_LMM_Ramp14_Lantern_Rail_DoF",
            "M6.3 Full-Stack Hero | Neural LMM Ramp 14d + Warm Lantern + Right Rail + f/2.8 Eye-AF DoF",
            M63ShotKind::HeroLmmRampLanternRailDoF, CharacterMotionBackendKind::LearnedMotionMatching, CharacterMotionStyle::Runway,
            true, {0.0f, 0.65f, 0.0f, 0.35f, 0.0f}, 1.35f, true, CharacterHandheldPropPreset::BrassLanternLeft,
            StudioLightingPreset::DramaticSideRim, 26.0f, -0.14f, 22.0f, 4.0f, 0.90f, 0.04f, false, true, 2.8f,
        },
    }};

    nlohmann::json shotsJson = nlohmann::json::array();
    RenderGraph g = sample.graph;
    applyDlssSrOverrides(g, dlssOverrides);
    bool lastDofEnabled = false;
    bool graphPrimed = false;
    for (size_t idx = 0u; idx < shots.size(); ++idx) {
        const auto& shot = shots[idx];
        applyLightingPreset(shot.lightingPreset, shot.lightAzDeg, shot.exposureEv);

        CharacterRigRuntimeControls rc = baseRigControls;
        rc.enabled = true;
        rc.posePreset = CharacterPosePreset::AnimationStateMachine;
        rc.animTimelinePreset = CharacterAnimTimelinePreset::Off;
        rc.animApplyTurnRootYaw = true;
        rc.ozzAnimationEnabled = true;
        rc.ozzPartialMask = CharacterOzzPartialMask::Off;
        rc.ozzAdditiveLayerEnabled = false;
        rc.ozzTwoBoneIkEnabled = true;
        rc.ozzLegIkSoften = 0.97f;
        rc.ozzAimIkEnabled = true;
        rc.ozzFootLockEnabled = true;
        rc.ozzFootLockWeight = 1.0f;
        rc.ozzFootAnkleAlignEnabled = true;
        rc.ozzFootAnkleAlignStrength = 0.88f;
        rc.rootMotionMode = CharacterRootMotionMode::InPlace;
        rc.rootMotionSpeedScale = 1.0f;
        rc.terrainAdaptationEnabled = true;
        rc.terrainMode = CharacterTerrainMode::AutoScene;
        rc.terrainNormalAlignStrength = 0.92f;
        rc.terrainMaxSlopeDeg = 32.0f;
        rc.terrainMaxPelvisDropM = 0.16f;
        rc.handIkEnabled = true;
        rc.handrailContactEnabled = shot.handrailOn;
        rc.handrailContactWeight = 1.0f;
        rc.handheldPropPreset = shot.prop;
        rc.propPendulumEnabled = true;
        rc.propPendulumAmplitude = 1.05f;
        rc.worldReachEnabled = false;
        rc.propInteractMode = CharacterPropInteractMode::Off;
        rc.inertialPostureEnabled = true;
        rc.inertialPostureStrength = 1.05f;
        rc.strideWarpingEnabled = true;
        rc.orientationWarpingEnabled = true;
        rc.turnInPlaceEnabled = false;
        rc.deadBlendingEnabled = true;
        rc.deadBlendHalflifeSec = 0.11f;
        rc.deadBlendDurationSec = 0.24f;
        rc.motionBackendKind = shot.backend;
        rc.motionMatchingStyle = shot.style;
        rc.motionMatchingTrajectoryWeight = 1.35f;
        rc.motionMatchingPoseWeight = 1.00f;
        rc.motionMatchingContinuationBias = 0.32f;
        rc.motionMatchingSearchIntervalSec = 0.10f;
        rc.motionMatchingAllowDodge = false;
        rc.lmmStyleMorphEnabled = shot.morphEnabled;
        rc.lmmStyleWeights = shot.morphWeights;
        rc.lmmManifoldAnchorRate = 0.14f;
        rc.motionControlStageBoundsClamp = true;
        rc.legIkEnabled = true;
        rc.clipFloorContactIk = true;
        rc.clipAdditiveBreathing = true;
        rc.breathingEnabled = true;
        rc.idleMicroMotionEnabled = false;
        rc.clipPlaying = true;
        rc.clipLoop = true;
        rc.clipPlaybackSpeed = 1.0f;
        rc.facialAnimationEnabled = true;
        rc.rigLogicEnabled = true;
        rc.dynamicWrinklesEnabled = true;
        rc.eyeOpticsEnabled = true;
        rc.tearLineWetnessEnabled = true;
        rc.cheekBlushEnabled = true;
        rc.autoBlinkEnabled = false;
        rc.eyeMicroSaccadesEnabled = false;
        rc.eyeGazeMode = CharacterEyeGazeMode::LookAtCamera;
        rc.headGazeFollowEnabled = true;
        rc.headGazeFollowWeight = 0.72f;
        rc.headGazeSmoothingSec = 0.12f;
        rc.facialPerformancePreset = CharacterFacialPerformancePreset::Off;
        rc.smpPhysicsEnabled = true;
        rc.smpWindStrength = 0.24f;
        rc.softBodyEnabled = true;
        rc.fixedTimeSeconds = -1.0f;
        rc.fixedStepDeltaSeconds = kDt;

        rig->setControls(rc);
        rig->resetAnimationHistory();
        rig->resetRootMotionPose();
        rig->resetFacialMorphWeights();
        rig->resetRigLogicGuiControls();
        rig->applyFacialExpressionPreset(CharacterFacialExpressionPreset::SoftSmile);
        (void)rig->selectMotionSynthesisBackendKind(shot.backend, true);

        if (shot.kind == M63ShotKind::WalkArcClassic || shot.kind == M63ShotKind::WalkArcLmm) {
            rig->setMotionControlMode(CharacterMotionControlMode::AutoTrajectoryDemo, true);
            // Wide-open right-side plaza corridor clear of X=0.56 pedestals & X=-0.42 glass rail!
            rig->setRootWorldPose(float3(1.18f, 0.0f, -1.25f), 0.0f, true);
        } else if (shot.kind == M63ShotKind::Lmm180ReversalRun) {
            rig->setMotionControlMode(CharacterMotionControlMode::ThirdPersonPlay, true);
            rig->setRootWorldPose(float3(1.22f, 0.0f, 1.20f), 0.0f, true);
        } else if (shot.kind == M63ShotKind::LmmStrafeDiagFL) {
            rig->setMotionControlMode(CharacterMotionControlMode::StrafeLockOn, true);
            rig->setRootWorldPose(float3(1.05f, 0.0f, -0.55f), 0.0f, true);
        } else if (shot.kind == M63ShotKind::LmmMorphRunwayVanargand) {
            rig->setMotionControlMode(CharacterMotionControlMode::ThirdPersonPlay, true);
            rig->setRootWorldPose(float3(1.25f, 0.0f, -1.55f), 0.0f, true);
        } else if (shot.kind == M63ShotKind::LmmMorphGoetiaLeviathan) {
            rig->setMotionControlMode(CharacterMotionControlMode::ThirdPersonPlay, true);
            rig->setRootWorldPose(float3(1.25f, 0.0f, -1.85f), 0.0f, true);
        } else if (shot.kind == M63ShotKind::LmmStairs5LeftRail) {
            rig->setMotionControlMode(CharacterMotionControlMode::ThirdPersonPlay, true);
            rig->setRootWorldPose(float3(-0.02f, 0.0f, 0.25f), 180.0f, true);
        } else if (shot.kind == M63ShotKind::HeroLmmRampLanternRailDoF) {
            rig->setMotionControlMode(CharacterMotionControlMode::ThirdPersonPlay, true);
            rig->setRootWorldPose(float3(-0.02f, 0.0f, 0.10f), 0.0f, true);
        }

        CharacterCameraControls camCtrl{};
        camCtrl.activePreset = CharacterCameraPreset::FullBodyFront;
        camCtrl.focalLengthMm = 50.0f;
        camCtrl.orbitAzimuthOffsetDeg = shot.orbitAzimuthDeg;
        camCtrl.orbitElevationOffsetDeg = shot.orbitElevationDeg;
        camCtrl.distanceScale = shot.distanceScale;
        camCtrl.targetHeightOffsetM = shot.targetHeightOffsetM;
        camCtrl.followCharacterRoot = true;
        camCtrl.followCharacterHeading = shot.followHeading;
        camCtrl.followDampingTauSec = 0.12f;

        float3 smoothedCamRoot(0.0f, 0.0f, 0.0f);
        float smoothedCamYaw = 0.0f;
        bool camInit = false;
        auto updateDampedCameraJson = [&](bool snap) -> nlohmann::json {
            const float3 liveRoot = rig->liveRootWorldOffset();
            const float liveYaw = rig->liveRootWorldHeadingYawDeg();
            if (snap || !camInit || camCtrl.followDampingTauSec <= 1e-4f) {
                smoothedCamRoot = liveRoot;
                smoothedCamYaw = liveYaw;
                camInit = true;
            } else {
                const float alpha = 1.0f - std::exp(-kDt / std::clamp(camCtrl.followDampingTauSec, 0.01f, 1.0f));
                smoothedCamRoot = smoothedCamRoot + (liveRoot - smoothedCamRoot) * alpha;
                const float err = wrapAngleDeg180(liveYaw - smoothedCamYaw);
                smoothedCamYaw = wrapAngleDeg180(smoothedCamYaw + err * alpha);
            }
            const std::array<double, 3> rootOff{
                static_cast<double>(smoothedCamRoot.x),
                static_cast<double>(smoothedCamRoot.y),
                static_cast<double>(smoothedCamRoot.z),
            };
            return evaluateCharacterCameraPreset(camCtrl, liftY, /*isMetricFullBody=*/true, rootOff, static_cast<double>(smoothedCamYaw));
        };

        auto feedInput = [&](uint32_t frameIdx) {
            const float ft = static_cast<float>(frameIdx) * kDt;
            if (shot.kind == M63ShotKind::Lmm180ReversalRun) {
                if (ft < 0.45f) {
                    rig->setMotionControlLiveInput(float2(0.0f, 1.0f), 0.0f, false, CharacterMotionGait::Walk, true);
                } else {
                    rig->setMotionControlLiveInput(float2(-0.12f, -1.0f), 180.0f, false, CharacterMotionGait::Run, true);
                }
            } else if (shot.kind == M63ShotKind::LmmStrafeDiagFL) {
                rig->setMotionControlLiveInput(float2(0.707f, 0.707f), 0.0f, true, CharacterMotionGait::Walk, true);
            } else if (shot.kind == M63ShotKind::LmmMorphRunwayVanargand) {
                rig->setMotionControlLiveInput(float2(0.06f, 0.998f), 0.0f, false, CharacterMotionGait::Run, true);
            } else if (shot.kind == M63ShotKind::LmmMorphGoetiaLeviathan) {
                rig->setMotionControlLiveInput(float2(0.0f, 1.0f), 0.0f, false, CharacterMotionGait::Sprint, true);
            } else if (shot.kind == M63ShotKind::LmmStairs5LeftRail) {
                rig->setMotionControlLiveInput(float2(0.0f, -1.0f), 180.0f, false, CharacterMotionGait::Walk, true);
            } else if (shot.kind == M63ShotKind::HeroLmmRampLanternRailDoF) {
                rig->setMotionControlLiveInput(float2(0.0f, 1.0f), 0.0f, false, CharacterMotionGait::Walk, true);
            }
        };

        const uint32_t totalFrames = static_cast<uint32_t>(std::round(shot.simDurationSec / kDt));
        const uint32_t preFrames = (totalFrames > kWarmFrames) ? (totalFrames - kWarmFrames) : 0u;
        for (uint32_t pf = 0u; pf < preFrames; ++pf) {
            feedInput(pf);
            const nlohmann::json stepCam = updateDampedCameraJson(pf == 0u);
            if (stepCam.contains("eye") && stepCam["eye"].is_array() && stepCam["eye"].size() == 3u) {
                rig->setGazeCameraWorldPos(float3(
                    stepCam["eye"][0].get<float>(),
                    stepCam["eye"][1].get<float>(),
                    stepCam["eye"][2].get<float>()));
            }
            rig->advanceDeterministicPose(kDt);
        }

        RenderView view;
        if (!view.setRenderResolution(kWidth, kHeight)) {
            spdlog::error("[M63NeuralLMM] Failed to configure RenderView for {}", shot.name);
            return 1;
        }
        view.setAdaptiveResolution(false);
        preview.bindRenderView(&view);

        const bool needRecompile = (!graphPrimed || shot.dofEnabled != lastDofEnabled);
        if (auto* dof = g.findNode(kDepthOfFieldGraphNodeName)) {
            if (needRecompile) {
                dof->properties["enabled"] = shot.dofEnabled;
                dof->properties["fStop"] = shot.dofFstop;
                dof->properties["focalLengthMm"] = 50.0f;
                dof->properties["maxBlurRadiusPx"] = 28.0f;
                dof->properties["bokehHighlightBoost"] = 0.35f;
            } else {
                (void)g.setNodeRuntimeProperty(dof->id, "enabled", shot.dofEnabled);
                (void)g.setNodeRuntimeProperty(dof->id, "fStop", shot.dofFstop);
            }
        }

        double lastGpuMs = 0.0;
        for (uint32_t f = 0u; f < kWarmFrames; ++f) {
            feedInput(preFrames + f);
            const nlohmann::json cam = updateDampedCameraJson(false);
            const float3 camEye(cam["eye"][0].get<float>(), cam["eye"][1].get<float>(), cam["eye"][2].get<float>());
            const float3 camCenter(cam["center"][0].get<float>(), cam["center"][1].get<float>(), cam["center"][2].get<float>());
            rig->setGazeCameraWorldPos(camEye);

            (void)view.setCameraProperties(cam);
            if (f == 0u) {
                view.cameraCut();
                if (needRecompile) {
                    if (auto* vb = g.findNode("VBuffer")) { vb->properties["camera"] = cam; vb->properties["temporalJitter"] = true; }
                    if (auto* st = g.findNode("Strands")) { st->properties["camera"] = cam; st->properties["rasterMode"] = "meshShader"; st->properties["temporalJitter"] = true; }
                    if (auto* as = g.findNode("SceneAS")) { as->properties["camera"] = cam; }
                }
            }
            if (shot.dofEnabled) {
                if (auto* dof = g.findNode(kDepthOfFieldGraphNodeName)) {
                    const float3 delta = camCenter - camEye;
                    const float cDist = std::max(length(delta), 0.1f);
                    const float3 fwd = delta * (1.0f / cDist);
                    float focusM = cDist;
                    CharacterEyeAutoFocusResult eyeAf{};
                    if (rig->getLiveEyeAutoFocusWorldPos(&document, camEye, fwd, eyeAf)) {
                        const float viewZ = dot(eyeAf.anchorWorldPos - camEye, fwd);
                        if (std::isfinite(viewZ) && viewZ > 0.1f) {
                            focusM = viewZ;
                        }
                    }
                    if (f == 0u && needRecompile) {
                        dof->properties["focusDistanceM"] = focusM;
                    } else {
                        (void)g.setNodeRuntimeProperty(dof->id, "focusDistanceM", focusM);
                    }
                }
            }
            if (f == 0u) {
                const int resetVal = static_cast<int>(idx + 1u);
                if (needRecompile) {
                    if (auto* sim = g.findNode("SimGuides")) { sim->properties["resetSerial"] = resetVal; }
                    if (auto* res = g.findNode("Resolve")) { res->properties["resetSerial"] = resetVal; }
                    if (auto* fc = g.findNode("FringeComposite")) { fc->properties["resetSerial"] = resetVal; }
                    g.markDirty();
                    graphPrimed = true;
                    lastDofEnabled = shot.dofEnabled;
                } else {
                    if (auto* sim = g.findNode("SimGuides")) { (void)g.setNodeRuntimeProperty(sim->id, "resetSerial", resetVal); }
                    if (auto* res = g.findNode("Resolve")) { (void)g.setNodeRuntimeProperty(res->id, "resetSerial", resetVal); }
                    if (auto* fc = g.findNode("FringeComposite")) { (void)g.setNodeRuntimeProperty(fc->id, "resetSerial", resetVal); }
                }
            }
            const bool readback = (f == kWarmFrames - 1u);
            if (!preview.render(g, kWidth, kHeight, "FinalBlit.color", readback)) {
                spdlog::error("[M63NeuralLMM] Render failed on {} frame {}: {}", shot.name, f, preview.lastLog());
                return 1;
            }
            std::vector<RenderGraphExecutionStats> stats;
            if (preview.collectCompletedGpuExecutionStats().transform([&](auto v) { stats = std::move(v); }) && !stats.empty()) {
                lastGpuMs = stats.back().gpuMilliseconds;
            }
        }

        writeRgba8Ppm(outDir / (std::string(shot.name) + ".ppm"), preview.pixels(), kWidth, kHeight);
        const CharacterRigStatus st = rig->status();
        shotsJson.push_back({
            {"shot", shot.name},
            {"desc", shot.desc},
            {"backend", st.motionSynthesisBackendName},
            {"morphEnabled", shot.morphEnabled},
            {"decompUs", st.lmmLastDecompUs},
            {"stepperUs", st.lmmLastStepperUs},
            {"projectorUs", st.lmmLastProjectorUs},
            {"deadBlendCuts", st.deadBlendCutCount},
            {"gait", characterMotionGaitLabel(st.motionControlGait)},
            {"simSpeedMps", std::hypot(st.simBoneWorldVel.x, st.simBoneWorldVel.z)},
            {"simToRootLagMm", st.simToRootLagMm},
            {"maxBoneStepDeg", st.lastMaxBoneStepDeg},
            {"handrailActive", st.handrailContactActive},
            {"handrailSide", st.handrailActiveSide},
            {"gpuMs", lastGpuMs},
        });
        spdlog::info(
            "[M63NeuralLMM] {:40s} | Backend:{:36s} | D:{:5.1f} S:{:5.1f} P:{:5.1f}us | Spd:{:.2f}m/s Lag:{:.1f}mm Rail:{} | GPU={:.2f}ms",
            shot.name,
            st.motionSynthesisBackendName,
            st.lmmLastDecompUs, st.lmmLastStepperUs, st.lmmLastProjectorUs,
            std::hypot(st.simBoneWorldVel.x, st.simBoneWorldVel.z),
            st.simToRootLagMm,
            st.handrailContactActive ? (st.handrailActiveSide == 0 ? "L" : "R") : "-",
            lastGpuMs);
    }

    const CharacterRigStatus finalSt = rig->status();
    const nlohmann::json fullReport = {
        {"scene", resolvedScene.filename().string()},
        {"sampleId", sampleId},
        {"lmmRuntimeName", finalSt.lmmRuntimeName},
        {"lmmTotalWeightBytes", finalSt.lmmTotalWeightBytes},
        {"lmmTrainingFrames", finalSt.lmmTrainingFrames},
        {"lmmTrainedRotErrDeg", finalSt.lmmTrainedRotErrDeg},
        {"lmmTrainedFootErrMm", finalSt.lmmTrainedFootErrMm},
        {"headToHeadAudit", auditJson},
        {"shots", shotsJson},
    };
    std::ofstream repOut(outDir / "m63_learned_mm_report.json", std::ios::trunc);
    repOut << fullReport.dump(2) << "\n";
    spdlog::info("[M63NeuralLMM] Completed 5x2 Classic vs Neural LMM audits + 8 RTX 5070 Ti shots -> {}", outDir.string());
    return 0;
}

} // namespace

int main(int argc, char** argv)
{
    metallic::render::profiling::initializeRHIProfiling();
    metallic::NsightLaunchOptions nsightOptions;
    metallic::render::ShaderWarmupLaunchOptions warmupOptions;

    bool listOnly = false;
    bool smokeTest = false;
    bool waitForGraphicsDebugger = false;
    bool debugControl = false;
    bool explicitPipeline = false;
    std::string pipelineSampleId = kFlagshipPipelineSampleId;
    std::string characterQuery;
    std::string sceneOverride;
    std::string hdriOverride;
    std::string captureFullBodyOutDir;
    std::string captureOitAnglesOutDir;
    std::string captureSmpMotionOutDir;
    std::string captureWalkCycleOutDir;
    std::string captureIdleMotionOutDir;
    std::string captureFacialOutDir;
    std::string captureStudioShowcaseOutDir;
    std::string captureHairShowcaseOutDir;
    std::string captureCameraShowcaseOutDir;
    std::string captureM35ShowcaseOutDir;
    std::string captureHkxShowcaseOutDir;
    std::string captureM42ShowcaseOutDir;
    std::string captureM43ShowcaseOutDir;
    std::string captureM44ShowcaseOutDir;
    std::string captureM45AShowcaseOutDir;
    std::string captureM45BShowcaseOutDir;
    std::string captureM45CShowcaseOutDir;
    std::string captureM51OzzBenchOutDir;
    std::string captureM52ShowcaseOutDir;
    std::string captureM53ShowcaseOutDir;
    std::string captureM54ShowcaseOutDir;
    std::string captureM54BShowcaseOutDir;
    std::string captureM54CShowcaseOutDir;
    std::string captureM55AShowcaseOutDir;
    std::string captureM55BShowcaseOutDir;
    std::string captureM61ShowcaseOutDir;
    std::string captureM62ShowcaseOutDir;
    std::string captureM63ShowcaseOutDir;
    bool prebakeOzzOnly = false;
    bool prebakeOzzForce = false;
    bool prebakeOzzIncludeAdditive = true;
    std::string prebakeOzzReportPath;
    std::string lookDevPresetPath;
    bool watchAssets = false;
    bool lookDevSession = false;
    bool explicitRigCliOverride = false;
    std::string snapshotSmokePath;
    std::string hairstyleOverride;
    std::optional<metallic::render::GroomHairDyePreset> hairColorOverride;
    std::optional<metallic::render::CharacterCameraControls> initialCameraOverride;
    std::optional<float> dofFstopOverride;
    std::optional<float> dofFocusOverride;
    DLSSSROverrides dlssOverrides{};
    metallic::render::StudioLightingControls studioLightingControls{};
    metallic::render::CharacterRigRuntimeControls rigControls{};
    bool explicitBreathingFlag = false;
    bool explicitIdleFlag = false;
    bool explicitSmpPrewarmFlag = false;

    for (int index = 1; index < argc; ++index) {
        if (warmupOptions.consume(argv[index])) { continue; }
        const int nsightArgument = nsightOptions.consume(argc, argv, index);
        if (nsightArgument < 0) { return 1; }
        if (nsightArgument > 0) { continue; }

        const std::string_view argument(argv[index]);
        if (argument == "--help" || argument == "-h") {
            printUsage();
            return 0;
        }
        if (argument == "--list" || argument == "--list-characters") {
            listOnly = true;
            continue;
        }
        if (argument == "--lumen-dlss") {
            pipelineSampleId = kFlagshipPipelineSampleId;
            explicitPipeline = true;
            continue;
        }
        if (argument == "--lumen-dlss-nr") {
            pipelineSampleId = kFlagshipNRPipelineSampleId;
            explicitPipeline = true;
            continue;
        }
        if (argument == "--lumen") {
            pipelineSampleId = kLumenPipelineSampleId;
            explicitPipeline = true;
            continue;
        }
        if (argument == "--dlss") {
            pipelineSampleId = kDLSSPipelineSampleId;
            explicitPipeline = true;
            continue;
        }
        if (argument == "--realtime") {
            pipelineSampleId = kRealtimePipelineSampleId;
            explicitPipeline = true;
            continue;
        }
        if (argument == "--pathtracing") {
            pipelineSampleId = kPathTracingPipelineSampleId;
            explicitPipeline = true;
            continue;
        }
        if (argument == "--pathtracing-rr") {
            pipelineSampleId = kPathTracingRRPipelineSampleId;
            explicitPipeline = true;
            continue;
        }
        if (argument == "--smoke-test") {
            smokeTest = true;
            continue;
        }
        if (argument == "--watch-assets") {
            watchAssets = true;
            continue;
        }
        if (argument == "--lookdev-session") {
            lookDevSession = true;
            continue;
        }
        if (argument == "--turntable") {
            if (!initialCameraOverride.has_value()) {
                initialCameraOverride = metallic::render::CharacterCameraControls{};
            }
            initialCameraOverride->turntableEnabled = true;
            continue;
        }
        if (argument == "--debug-control") {
            debugControl = true;
            continue;
        }
        if (argument == "--wait-for-graphics-debugger") {
            waitForGraphicsDebugger = true;
            continue;
        }
        if (argument == "--breathing") {
            rigControls.breathingEnabled = true;
            explicitBreathingFlag = true;
            continue;
        }
        if (argument == "--no-breathing") {
            rigControls.breathingEnabled = false;
            explicitBreathingFlag = true;
            continue;
        }
        if (argument == "--idle-motion") {
            rigControls.idleMicroMotionEnabled = true;
            explicitIdleFlag = true;
            continue;
        }
        if (argument == "--no-idle-motion") {
            rigControls.idleMicroMotionEnabled = false;
            explicitIdleFlag = true;
            continue;
        }
        if (argument == "--softbody") {
            rigControls.softBodyEnabled = true;
            continue;
        }
        if (argument == "--no-softbody") {
            rigControls.softBodyEnabled = false;
            continue;
        }
        if (argument == "--no-leg-ik") {
            rigControls.legIkEnabled = false;
            explicitRigCliOverride = true;
            continue;
        }
        if (argument == "--no-clip-floor-ik") {
            rigControls.clipFloorContactIk = false;
            explicitRigCliOverride = true;
            continue;
        }
        if (argument == "--no-smp-physics") {
            rigControls.smpPhysicsEnabled = false;
            continue;
        }
        if (argument == "--no-smp-collision") {
            rigControls.smpBodyCollisionEnabled = false;
            continue;
        }
        if (argument == "--blink") {
            rigControls.autoBlinkEnabled = true;
            continue;
        }
        if (argument == "--no-blink") {
            rigControls.autoBlinkEnabled = false;
            continue;
        }
        if (argument == "--riglogic") {
            rigControls.rigLogicEnabled = true;
            explicitRigCliOverride = true;
            continue;
        }
        if (argument == "--no-riglogic") {
            rigControls.rigLogicEnabled = false;
            explicitRigCliOverride = true;
            continue;
        }
        if (argument == "--wrinkles") {
            rigControls.dynamicWrinklesEnabled = true;
            explicitRigCliOverride = true;
            continue;
        }
        if (argument == "--no-wrinkles") {
            rigControls.dynamicWrinklesEnabled = false;
            explicitRigCliOverride = true;
            continue;
        }
        if (argument == "--wrinkle-debug") {
            rigControls.dynamicWrinklesEnabled = true;
            rigControls.dynamicWrinkleDebugMask = true;
            explicitRigCliOverride = true;
            continue;
        }
        if (argument == "--head-gaze") {
            rigControls.headGazeFollowEnabled = true;
            rigControls.eyeGazeMode = metallic::render::CharacterEyeGazeMode::LookAtCamera;
            explicitRigCliOverride = true;
            continue;
        }
        if (argument == "--no-head-gaze") {
            rigControls.headGazeFollowEnabled = false;
            explicitRigCliOverride = true;
            continue;
        }
        if (argument == "--breath-lip") {
            rigControls.breathLipPartingEnabled = true;
            explicitRigCliOverride = true;
            continue;
        }
        if (argument == "--no-breath-lip") {
            rigControls.breathLipPartingEnabled = false;
            explicitRigCliOverride = true;
            continue;
        }
        if (argument == "--eye-optics") {
            rigControls.eyeOpticsEnabled = true;
            explicitRigCliOverride = true;
            continue;
        }
        if (argument == "--no-eye-optics") {
            rigControls.eyeOpticsEnabled = false;
            explicitRigCliOverride = true;
            continue;
        }
        if (argument == "--tear-line") {
            rigControls.tearLineWetnessEnabled = true;
            explicitRigCliOverride = true;
            continue;
        }
        if (argument == "--no-tear-line") {
            rigControls.tearLineWetnessEnabled = false;
            explicitRigCliOverride = true;
            continue;
        }
        if (argument == "--anim-no-root-yaw") {
            rigControls.animApplyTurnRootYaw = false;
            explicitRigCliOverride = true;
            continue;
        }
        if (argument == "--anim-no-sync-expressions") {
            rigControls.animTimelineSyncExpressions = false;
            explicitRigCliOverride = true;
            continue;
        }
        if (argument == "--facial-no-speech") {
            rigControls.facialPerformanceSpeechEnabled = false;
            explicitRigCliOverride = true;
            continue;
        }
        if (argument == "--facial-no-sync-body") {
            rigControls.facialPerformanceSyncBodyTimeline = false;
            explicitRigCliOverride = true;
            continue;
        }
        if (argument == "--ozz") {
            rigControls.ozzAnimationEnabled = true;
            explicitRigCliOverride = true;
            continue;
        }
        if (argument == "--no-ozz") {
            rigControls.ozzAnimationEnabled = false;
            explicitRigCliOverride = true;
            continue;
        }
        if (argument == "--no-ozz-ik") {
            rigControls.ozzTwoBoneIkEnabled = false;
            rigControls.ozzAimIkEnabled = false;
            explicitRigCliOverride = true;
            continue;
        }
        if (argument == "--foot-lock") {
            rigControls.ozzFootLockEnabled = true;
            explicitRigCliOverride = true;
            continue;
        }
        if (argument == "--no-foot-lock") {
            rigControls.ozzFootLockEnabled = false;
            explicitRigCliOverride = true;
            continue;
        }
        if (argument == "--ankle-align") {
            rigControls.ozzFootAnkleAlignEnabled = true;
            explicitRigCliOverride = true;
            continue;
        }
        if (argument == "--no-ankle-align") {
            rigControls.ozzFootAnkleAlignEnabled = false;
            explicitRigCliOverride = true;
            continue;
        }
        if (argument == "--prebake-ozz") {
            prebakeOzzOnly = true;
            continue;
        }
        if (argument == "--prebake-force") {
            prebakeOzzForce = true;
            continue;
        }
        if (argument == "--prebake-no-additive") {
            prebakeOzzIncludeAdditive = false;
            continue;
        }
        if (argument == "--follow-cam") {
            if (!initialCameraOverride.has_value()) {
                initialCameraOverride = metallic::render::CharacterCameraControls{};
            }
            initialCameraOverride->followCharacterRoot = true;
            continue;
        }
        if (argument == "--no-follow-cam") {
            if (!initialCameraOverride.has_value()) {
                initialCameraOverride = metallic::render::CharacterCameraControls{};
            }
            initialCameraOverride->followCharacterRoot = false;
            continue;
        }
        if (argument == "--follow-heading") {
            if (!initialCameraOverride.has_value()) {
                initialCameraOverride = metallic::render::CharacterCameraControls{};
            }
            initialCameraOverride->followCharacterHeading = true;
            continue;
        }
        if (argument == "--no-follow-heading") {
            if (!initialCameraOverride.has_value()) {
                initialCameraOverride = metallic::render::CharacterCameraControls{};
            }
            initialCameraOverride->followCharacterHeading = false;
            continue;
        }
        if (argument == "--no-terrain") {
            rigControls.terrainAdaptationEnabled = false;
            explicitRigCliOverride = true;
            continue;
        }
        if (argument == "--hand-ik") {
            rigControls.handIkEnabled = true;
            explicitRigCliOverride = true;
            continue;
        }
        if (argument == "--no-hand-ik") {
            rigControls.handIkEnabled = false;
            explicitRigCliOverride = true;
            continue;
        }
        if (argument == "--handrail") {
            rigControls.handIkEnabled = true;
            rigControls.handrailContactEnabled = true;
            explicitRigCliOverride = true;
            continue;
        }
        if (argument == "--no-handrail") {
            rigControls.handrailContactEnabled = false;
            explicitRigCliOverride = true;
            continue;
        }
        if (argument == "--reach-left") {
            rigControls.worldReachRightHand = false;
            explicitRigCliOverride = true;
            continue;
        }
        if (argument == "--inertial") {
            rigControls.inertialPostureEnabled = true;
            explicitRigCliOverride = true;
            continue;
        }
        if (argument == "--no-inertial") {
            rigControls.inertialPostureEnabled = false;
            explicitRigCliOverride = true;
            continue;
        }
        if (argument == "--stride-warp") {
            rigControls.strideWarpingEnabled = true;
            explicitRigCliOverride = true;
            continue;
        }
        if (argument == "--no-stride-warp") {
            rigControls.strideWarpingEnabled = false;
            explicitRigCliOverride = true;
            continue;
        }
        if (argument == "--orient-warp") {
            rigControls.orientationWarpingEnabled = true;
            explicitRigCliOverride = true;
            continue;
        }
        if (argument == "--no-orient-warp") {
            rigControls.orientationWarpingEnabled = false;
            explicitRigCliOverride = true;
            continue;
        }
        if (argument == "--turn-in-place") {
            rigControls.turnInPlaceEnabled = true;
            explicitRigCliOverride = true;
            continue;
        }
        if (argument == "--no-turn-in-place") {
            rigControls.turnInPlaceEnabled = false;
            explicitRigCliOverride = true;
            continue;
        }
        if (argument == "--no-prop-auto-transfer") {
            rigControls.propInteractAutoHandTransfer = false;
            explicitRigCliOverride = true;
            continue;
        }
        if (argument == "--play-control") {
            rigControls.motionControlMode = metallic::render::CharacterMotionControlMode::ThirdPersonPlay;
            rigControls.posePreset = metallic::render::CharacterPosePreset::AnimationStateMachine;
            rigControls.animTimelinePreset = metallic::render::CharacterAnimTimelinePreset::Off;
            rigControls.clipPlaying = true;
            rigControls.deadBlendingEnabled = true;
            explicitRigCliOverride = true;
            continue;
        }
        if (argument == "--dead-blend") {
            rigControls.deadBlendingEnabled = true;
            explicitRigCliOverride = true;
            continue;
        }
        if (argument == "--no-dead-blend") {
            rigControls.deadBlendingEnabled = false;
            explicitRigCliOverride = true;
            continue;
        }
        if (argument == "--character" || argument == "--scene" || argument == "--sample" ||
            argument == "--hdri" || argument == "--capture-fullbody" || argument == "--capture-oit-angles" || argument == "--capture-smp-motion" ||
            argument == "--capture-walk-cycle" || argument == "--capture-idle-motion" ||
            argument == "--capture-facial-expressions" || argument == "--capture-studio-showcase" ||
            argument == "--capture-hair-showcase" || argument == "--hairstyle" || argument == "--hair-color" ||
            argument == "--capture-camera-showcase" || argument == "--camera-preset" || argument == "--focal-mm" ||
            argument == "--capture-m35-showcase" || argument == "--lookdev-preset" ||
            argument == "--capture-hkx-showcase" || argument == "--anim-clip" ||
            argument == "--capture-m42-showcase" || argument == "--dna" ||
            argument == "--capture-m43-showcase" || argument == "--wrinkle-strength" ||
            argument == "--capture-m44-showcase" || argument == "--head-gaze-weight" ||
            argument == "--capture-m45a-showcase" || argument == "--cheek-blush" ||
            argument == "--capture-m45b-showcase" || argument == "--anim-state" ||
            argument == "--anim-timeline" || argument == "--anim-blend-scale" ||
            argument == "--capture-m45c-showcase" || argument == "--facial-perf" ||
            argument == "--facial-speech-amp" || argument == "--capture-m51-ozz-bench" ||
            argument == "--capture-m52-showcase" || argument == "--ozz-partial-mask" ||
            argument == "--ozz-partial-clip" || argument == "--ozz-partial-weight" ||
            argument == "--ozz-additive-clip" || argument == "--ozz-additive-weight" ||
            argument == "--ozz-leg-soften" || argument == "--capture-m53-showcase" ||
            argument == "--foot-lock-weight" || argument == "--prebake-report" ||
            argument == "--root-motion" || argument == "--root-speed" ||
            argument == "--runway-length" || argument == "--circle-radius" ||
            argument == "--capture-m54-showcase" ||
            argument == "--terrain" || argument == "--terrain-normal-align" ||
            argument == "--terrain-max-slope" || argument == "--capture-m54b-showcase" ||
            argument == "--prop" || argument == "--reach" || argument == "--capture-m54c-showcase" ||
            argument == "--inertial-strength" || argument == "--capture-m55a-showcase" ||
            argument == "--prop-interact" || argument == "--capture-m55b-showcase" ||
            argument == "--control-mode" || argument == "--dead-blend-halflife" || argument == "--capture-m61-showcase" ||
            argument == "--motion-backend" || argument == "--motion-style" || argument == "--capture-m62-showcase" ||
            argument == "--capture-m63-showcase" || argument == "--lmm-style-morph" ||
            argument == "--anim-speed" || argument == "--anim-time" ||
            argument == "--dof-fstop" || argument == "--dof-focus" ||
            argument == "--snapshot-smoke" ||
            argument == "--studio-lighting" || argument == "--studio-azimuth" ||
            argument == "--expression" || argument == "--eye-gaze" ||
            argument == "--eye-yaw" || argument == "--eye-pitch" ||
            argument == "--pose" || argument == "--procedural-heel" ||
            argument == "--morph" || argument == "--morph-preset" ||
            argument == "--smp-wind" || argument == "--smp-wind-azimuth" ||
            argument == "--smp-turbulence" || argument == "--smp-stiffness" ||
            argument == "--smp-prewarm" || argument == "--softbody-amp" ||
            argument == "--walk-speed" ||
            argument == "--dlss-preset" || argument == "--dlss-anti-ghosting" ||
            argument == "--dlss-moving-bias") {
            if (index + 1 >= argc || std::string_view(argv[index + 1]).empty() ||
                std::string_view(argv[index + 1]).starts_with("--")) {
                spdlog::error("{} requires a value", argument);
                printUsage();
                return 1;
            }
            const std::string value = argv[++index];
            if (argument == "--character") {
                characterQuery = value;
            } else if (argument == "--scene") {
                sceneOverride = value;
            } else if (argument == "--sample") {
                pipelineSampleId = value;
                explicitPipeline = true;
            } else if (argument == "--hdri") {
                hdriOverride = value;
            } else if (argument == "--pose") {
                const std::string pLow = toLowerAscii(value);
                if (pLow == "bind" || pLow == "apose" || pLow == "bindapose") {
                    rigControls.posePreset = metallic::render::CharacterPosePreset::BindAPose;
                } else if (pLow == "relaxed" || pLow == "studio" || pLow == "relaxedstudio") {
                    rigControls.posePreset = metallic::render::CharacterPosePreset::RelaxedStudio;
                } else if (pLow == "runway") {
                    rigControls.posePreset = metallic::render::CharacterPosePreset::Runway;
                } else if (pLow == "walk" || pLow == "catwalk" || pLow == "catwalkwalk") {
                    rigControls.posePreset = metallic::render::CharacterPosePreset::CatwalkWalk;
                } else if (pLow == "clip" || pLow == "anim" || pLow == "hkx") {
                    rigControls.posePreset = metallic::render::CharacterPosePreset::AnimationClip;
                } else if (pLow == "state_machine" || pLow == "statemachine" || pLow == "sm" || pLow == "timeline") {
                    rigControls.posePreset = metallic::render::CharacterPosePreset::AnimationStateMachine;
                } else {
                    spdlog::error("Unknown --pose '{}'; expected bind|relaxed|runway|walk|clip|state_machine", value);
                    return 1;
                }
                explicitRigCliOverride = true;
            } else if (argument == "--procedural-heel") {
                try {
                    const float cm = std::stof(value);
                    rigControls.highHeelMode = metallic::render::HighHeelPostureMode::ProceduralAnklePose;
                    rigControls.proceduralHeelHeightMeters = std::clamp(cm * 0.01f, 0.0f, 0.115f);
                } catch (...) {
                    spdlog::error("Invalid --procedural-heel value '{}'", value);
                    return 1;
                }
            } else if (argument == "--morph") {
                const size_t eq = value.find('=');
                if (eq == std::string::npos || eq == 0u || eq + 1u >= value.size()) {
                    spdlog::error("Invalid --morph '{}'; expected Name=Value (e.g. Breasts=0.8)", value);
                    return 1;
                }
                try {
                    const std::string mName = value.substr(0u, eq);
                    const float mVal = std::stof(value.substr(eq + 1u));
                    rigControls.initialMorphOverrides.emplace_back(mName, mVal);
                } catch (...) {
                    spdlog::error("Invalid numeric value in --morph '{}'", value);
                    return 1;
                }
            } else if (argument == "--morph-preset") {
                const std::string pLow = toLowerAscii(value);
                if (pLow == "curvier") {
                    rigControls.initialMorphOverrides = {
                        {"Breasts", 0.55f}, {"BreastCleavage", 0.35f}, {"Waist", -0.35f},
                        {"Hips", 0.45f}, {"BigButt", 0.55f}, {"Thighs", 0.30f},
                    };
                } else if (pLow == "voluptuous") {
                    rigControls.initialMorphOverrides = {
                        {"Breasts", 0.95f}, {"BreastsNewSH", 0.45f}, {"BreastCleavage", 0.55f},
                        {"Waist", -0.50f}, {"Hips", 0.70f}, {"BigButt", 0.85f}, {"Thighs", 0.50f},
                    };
                } else if (pLow == "athletic") {
                    rigControls.initialMorphOverrides = {
                        {"BreastsSmall", 0.45f}, {"Waist", -0.25f}, {"SlimThighs", 0.45f},
                        {"ShoulderWidth", 0.25f}, {"TummyTuck", 0.35f}, {"ButtSmall", 0.25f},
                    };
                } else {
                    spdlog::error("Unknown --morph-preset '{}'; expected curvier|voluptuous|athletic", value);
                    return 1;
                }
            } else if (argument == "--smp-wind") {
                try {
                    rigControls.smpWindStrength = std::clamp(std::stof(value), 0.0f, 10.0f);
                } catch (...) {
                    spdlog::error("Invalid --smp-wind value '{}'", value);
                    return 1;
                }
            } else if (argument == "--smp-wind-azimuth") {
                try {
                    rigControls.smpWindAzimuthDeg = std::stof(value);
                } catch (...) {
                    spdlog::error("Invalid --smp-wind-azimuth value '{}'", value);
                    return 1;
                }
            } else if (argument == "--smp-turbulence") {
                try {
                    rigControls.smpWindTurbulence = std::clamp(std::stof(value), 0.0f, 1.5f);
                } catch (...) {
                    spdlog::error("Invalid --smp-turbulence value '{}'", value);
                    return 1;
                }
            } else if (argument == "--smp-stiffness") {
                try {
                    rigControls.smpStiffness = std::clamp(std::stof(value), 0.05f, 3.0f);
                } catch (...) {
                    spdlog::error("Invalid --smp-stiffness value '{}'", value);
                    return 1;
                }
            } else if (argument == "--smp-prewarm") {
                try {
                    rigControls.smpPrewarmFrames = static_cast<uint32_t>(std::max(0, std::stoi(value)));
                    explicitSmpPrewarmFlag = true;
                } catch (...) {
                    spdlog::error("Invalid --smp-prewarm value '{}'", value);
                    return 1;
                }
            } else if (argument == "--softbody-amp") {
                try {
                    rigControls.softBodyAmplitude = std::clamp(std::stof(value), 0.0f, 2.0f);
                } catch (...) {
                    spdlog::error("Invalid --softbody-amp value '{}'", value);
                    return 1;
                }
            } else if (argument == "--walk-speed") {
                try {
                    rigControls.walkCadenceHz = std::clamp(std::stof(value), 0.35f, 1.40f);
                } catch (...) {
                    spdlog::error("Invalid --walk-speed value '{}'", value);
                    return 1;
                }
            } else if (argument == "--dlss-preset") {
                dlssOverrides.preset = value;
            } else if (argument == "--dlss-anti-ghosting") {
                try {
                    dlssOverrides.antiGhostingStrength = std::clamp(std::stof(value), 0.0f, 1.0f);
                } catch (...) {
                    spdlog::error("Invalid --dlss-anti-ghosting value '{}'", value);
                    return 1;
                }
            } else if (argument == "--dlss-moving-bias") {
                try {
                    dlssOverrides.movingBlendBias = std::clamp(std::stof(value), 0.0f, 1.0f);
                } catch (...) {
                    spdlog::error("Invalid --dlss-moving-bias value '{}'", value);
                    return 1;
                }
            } else if (argument == "--capture-facial-expressions") {
                captureFacialOutDir = value;
            } else if (argument == "--capture-studio-showcase") {
                captureStudioShowcaseOutDir = value;
            } else if (argument == "--capture-hair-showcase") {
                captureHairShowcaseOutDir = value;
            } else if (argument == "--capture-camera-showcase") {
                captureCameraShowcaseOutDir = value;
            } else if (argument == "--capture-m35-showcase") {
                captureM35ShowcaseOutDir = value;
            } else if (argument == "--capture-hkx-showcase") {
                captureHkxShowcaseOutDir = value;
            } else if (argument == "--capture-m42-showcase") {
                captureM42ShowcaseOutDir = value;
            } else if (argument == "--capture-m43-showcase") {
                captureM43ShowcaseOutDir = value;
            } else if (argument == "--capture-m44-showcase") {
                captureM44ShowcaseOutDir = value;
            } else if (argument == "--capture-m45a-showcase") {
                captureM45AShowcaseOutDir = value;
            } else if (argument == "--cheek-blush") {
                try {
                    const float b = std::clamp(std::stof(value), 0.0f, 2.0f);
                    rigControls.cheekBlushEnabled = (b > 1e-4f);
                    rigControls.cheekBlushStrength = b;
                    explicitRigCliOverride = true;
                } catch (...) {
                    spdlog::error("Invalid --cheek-blush value '{}'", value);
                    return 1;
                }
            } else if (argument == "--head-gaze-weight") {
                try {
                    rigControls.headGazeFollowEnabled = true;
                    rigControls.headGazeFollowWeight = std::clamp(std::stof(value), 0.0f, 1.2f);
                    explicitRigCliOverride = true;
                } catch (...) {
                    spdlog::error("Invalid --head-gaze-weight value '{}'", value);
                    return 1;
                }
            } else if (argument == "--wrinkle-strength") {
                try {
                    const float s = std::clamp(std::stof(value), 0.0f, 2.5f);
                    rigControls.dynamicWrinklesEnabled = true;
                    rigControls.dynamicWrinkleNormalStrength = s;
                    rigControls.dynamicWrinkleCavityStrength = s;
                    rigControls.dynamicWrinkleRoughnessStrength = s;
                    explicitRigCliOverride = true;
                } catch (...) {
                    spdlog::error("Invalid --wrinkle-strength value '{}'", value);
                    return 1;
                }
            } else if (argument == "--dna") {
                rigControls.rigLogicDnaPath = value;
                rigControls.rigLogicEnabled = true;
                explicitRigCliOverride = true;
            } else if (argument == "--anim-clip") {
                rigControls.animationClipPath = value;
                rigControls.posePreset = metallic::render::CharacterPosePreset::AnimationClip;
                explicitRigCliOverride = true;
            } else if (argument == "--anim-state") {
                const auto parsedState = metallic::render::parseCharacterAnimStateId(value);
                if (!parsedState) {
                    spdlog::error("Unknown --anim-state '{}'; expected idle|walk|run|turn-left|turn-right|turn-180|wave|pose", value);
                    return 1;
                }
                rigControls.animTargetState = *parsedState;
                rigControls.animTimelinePreset = metallic::render::CharacterAnimTimelinePreset::Off;
                rigControls.posePreset = metallic::render::CharacterPosePreset::AnimationStateMachine;
                explicitRigCliOverride = true;
            } else if (argument == "--anim-timeline") {
                const auto parsedTl = metallic::render::parseCharacterAnimTimelinePreset(value);
                if (!parsedTl) {
                    spdlog::error("Unknown --anim-timeline '{}'; expected off|runway|locomotion|poses", value);
                    return 1;
                }
                rigControls.animTimelinePreset = *parsedTl;
                if (*parsedTl != metallic::render::CharacterAnimTimelinePreset::Off) {
                    rigControls.posePreset = metallic::render::CharacterPosePreset::AnimationStateMachine;
                }
                explicitRigCliOverride = true;
            } else if (argument == "--anim-blend-scale") {
                try {
                    rigControls.animStateBlendScale = std::clamp(std::stof(value), 0.25f, 2.50f);
                    explicitRigCliOverride = true;
                } catch (...) {
                    spdlog::error("Invalid --anim-blend-scale value '{}'", value);
                    return 1;
                }
            } else if (argument == "--capture-m45b-showcase") {
                captureM45BShowcaseOutDir = value;
            } else if (argument == "--facial-perf") {
                const auto parsedFp = metallic::render::parseCharacterFacialPerformancePreset(value);
                if (!parsedFp) {
                    spdlog::error("Unknown --facial-perf '{}'; expected off|runway|greeting|spectrum", value);
                    return 1;
                }
                rigControls.facialPerformancePreset = *parsedFp;
                if (*parsedFp != metallic::render::CharacterFacialPerformancePreset::Off) {
                    rigControls.facialAnimationEnabled = true;
                }
                explicitRigCliOverride = true;
            } else if (argument == "--facial-speech-amp") {
                try {
                    rigControls.facialPerformanceSpeechIntensity = std::clamp(std::stof(value), 0.0f, 1.50f);
                    explicitRigCliOverride = true;
                } catch (...) {
                    spdlog::error("Invalid --facial-speech-amp value '{}'", value);
                    return 1;
                }
            } else if (argument == "--capture-m45c-showcase") {
                captureM45CShowcaseOutDir = value;
            } else if (argument == "--capture-m51-ozz-bench") {
                captureM51OzzBenchOutDir = value;
            } else if (argument == "--capture-m52-showcase") {
                captureM52ShowcaseOutDir = value;
            } else if (argument == "--ozz-partial-mask") {
                const auto parsedMask = metallic::render::parseCharacterOzzPartialMask(value);
                if (!parsedMask) {
                    spdlog::error("Unknown --ozz-partial-mask '{}'; expected off|upper-body|upper-no-head|right-arm|left-arm", value);
                    return 1;
                }
                rigControls.ozzPartialMask = *parsedMask;
                explicitRigCliOverride = true;
            } else if (argument == "--ozz-partial-clip") {
                rigControls.ozzPartialClipName = value;
                if (rigControls.ozzPartialMask == metallic::render::CharacterOzzPartialMask::Off) {
                    rigControls.ozzPartialMask = metallic::render::CharacterOzzPartialMask::RightArmWave;
                }
                explicitRigCliOverride = true;
            } else if (argument == "--ozz-partial-weight") {
                try {
                    rigControls.ozzPartialWeight = std::clamp(std::stof(value), 0.0f, 1.0f);
                    explicitRigCliOverride = true;
                } catch (...) {
                    spdlog::error("Invalid --ozz-partial-weight value '{}'", value);
                    return 1;
                }
            } else if (argument == "--ozz-additive-clip") {
                rigControls.ozzAdditiveClipName = value;
                rigControls.ozzAdditiveLayerEnabled = true;
                explicitRigCliOverride = true;
            } else if (argument == "--ozz-additive-weight") {
                try {
                    rigControls.ozzAdditiveWeight = std::clamp(std::stof(value), 0.0f, 1.0f);
                    rigControls.ozzAdditiveLayerEnabled = (rigControls.ozzAdditiveWeight > 1e-4f);
                    explicitRigCliOverride = true;
                } catch (...) {
                    spdlog::error("Invalid --ozz-additive-weight value '{}'", value);
                    return 1;
                }
            } else if (argument == "--ozz-leg-soften") {
                try {
                    rigControls.ozzLegIkSoften = std::clamp(std::stof(value), 0.85f, 1.0f);
                    explicitRigCliOverride = true;
                } catch (...) {
                    spdlog::error("Invalid --ozz-leg-soften value '{}'", value);
                    return 1;
                }
            } else if (argument == "--capture-m53-showcase") {
                captureM53ShowcaseOutDir = value;
            } else if (argument == "--foot-lock-weight") {
                try {
                    rigControls.ozzFootLockWeight = std::clamp(std::stof(value), 0.0f, 1.0f);
                    rigControls.ozzFootLockEnabled = (rigControls.ozzFootLockWeight > 1e-4f);
                    explicitRigCliOverride = true;
                } catch (...) {
                    spdlog::error("Invalid --foot-lock-weight value '{}'", value);
                    return 1;
                }
            } else if (argument == "--prebake-report") {
                prebakeOzzReportPath = value;
                prebakeOzzOnly = true;
            } else if (argument == "--capture-m54-showcase") {
                captureM54ShowcaseOutDir = value;
            } else if (argument == "--capture-m54b-showcase") {
                captureM54BShowcaseOutDir = value;
            } else if (argument == "--capture-m54c-showcase") {
                captureM54CShowcaseOutDir = value;
            } else if (argument == "--capture-m55a-showcase") {
                captureM55AShowcaseOutDir = value;
            } else if (argument == "--capture-m55b-showcase") {
                captureM55BShowcaseOutDir = value;
            } else if (argument == "--capture-m61-showcase") {
                captureM61ShowcaseOutDir = value;
            } else if (argument == "--capture-m62-showcase") {
                captureM62ShowcaseOutDir = value;
            } else if (argument == "--capture-m63-showcase") {
                captureM63ShowcaseOutDir = value;
            } else if (argument == "--lmm-style-morph") {
                float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f, w3 = 0.0f, w4 = 0.0f;
                if (std::sscanf(value.c_str(), "%f,%f,%f,%f,%f", &w0, &w1, &w2, &w3, &w4) != 5 ||
                    !std::isfinite(w0) || !std::isfinite(w1) || !std::isfinite(w2) || !std::isfinite(w3) || !std::isfinite(w4)) {
                    spdlog::error("Invalid --lmm-style-morph '{}'; expected 5 comma-separated weights (SQ,Runway,Goetia,Vanargand,Leviathan)", value);
                    return 1;
                }
                rigControls.lmmStyleMorphEnabled = true;
                rigControls.lmmStyleWeights = {
                    std::clamp(w0, 0.0f, 1.0f),
                    std::clamp(w1, 0.0f, 1.0f),
                    std::clamp(w2, 0.0f, 1.0f),
                    std::clamp(w3, 0.0f, 1.0f),
                    std::clamp(w4, 0.0f, 1.0f),
                };
                explicitRigCliOverride = true;
            } else if (argument == "--motion-backend") {
                metallic::render::CharacterMotionBackendKind parsedBk = metallic::render::CharacterMotionBackendKind::StateMachineAdapter;
                if (!metallic::render::parseCharacterMotionBackendKind(value, parsedBk)) {
                    spdlog::error("Unknown --motion-backend '{}'; expected sm|mm|lmm", value);
                    return 1;
                }
                rigControls.motionBackendKind = parsedBk;
                explicitRigCliOverride = true;
            } else if (argument == "--motion-style") {
                if (const auto parsedStyle = metallic::render::parseCharacterMotionStyle(value)) {
                    rigControls.motionMatchingStyle = *parsedStyle;
                    explicitRigCliOverride = true;
                } else {
                    spdlog::error("Unknown --motion-style '{}'; expected auto|sq|runway|goetia|vanargand|leviathan", value);
                    return 1;
                }
            } else if (argument == "--control-mode") {
                metallic::render::CharacterMotionControlMode parsedMc = metallic::render::CharacterMotionControlMode::Off;
                if (!metallic::render::parseCharacterMotionControlMode(value, parsedMc)) {
                    spdlog::error("Unknown --control-mode '{}'; expected off|thirdperson|strafe|demo", value);
                    return 1;
                }
                rigControls.motionControlMode = parsedMc;
                if (parsedMc != metallic::render::CharacterMotionControlMode::Off) {
                    rigControls.posePreset = metallic::render::CharacterPosePreset::AnimationStateMachine;
                    rigControls.animTimelinePreset = metallic::render::CharacterAnimTimelinePreset::Off;
                    rigControls.clipPlaying = true;
                }
                explicitRigCliOverride = true;
            } else if (argument == "--dead-blend-halflife") {
                try {
                    rigControls.deadBlendHalflifeSec = std::clamp(std::stof(value), 0.03f, 0.35f);
                    rigControls.deadBlendingEnabled = true;
                    explicitRigCliOverride = true;
                } catch (...) {
                    spdlog::error("Invalid --dead-blend-halflife value '{}'", value);
                    return 1;
                }
            } else if (argument == "--prop-interact") {
                metallic::render::CharacterPropInteractMode parsedPi = metallic::render::CharacterPropInteractMode::Off;
                if (!metallic::render::parseCharacterPropInteractMode(value, parsedPi)) {
                    spdlog::error("Unknown --prop-interact '{}'; expected off|deliver-a-b|deliver-b-c|patrol|pickup|transfer", value);
                    return 1;
                }
                rigControls.handIkEnabled = true;
                rigControls.propInteractMode = parsedPi;
                if (parsedPi != metallic::render::CharacterPropInteractMode::Off) {
                    rigControls.posePreset = metallic::render::CharacterPosePreset::AnimationStateMachine;
                    rigControls.animTimelinePreset = metallic::render::CharacterAnimTimelinePreset::Off;
                    rigControls.clipPlaying = true;
                }
                explicitRigCliOverride = true;
            } else if (argument == "--inertial-strength") {
                try {
                    rigControls.inertialPostureStrength = std::clamp(std::stof(value), 0.0f, 2.0f);
                    rigControls.inertialPostureEnabled = (rigControls.inertialPostureStrength > 1e-4f);
                    explicitRigCliOverride = true;
                } catch (...) {
                    spdlog::error("Invalid --inertial-strength value '{}'", value);
                    return 1;
                }
            } else if (argument == "--prop") {
                metallic::render::CharacterHandheldPropPreset parsedProp = metallic::render::CharacterHandheldPropPreset::None;
                if (!metallic::render::parseCharacterHandheldPropPreset(value, parsedProp)) {
                    spdlog::error("Unknown --prop '{}'; expected none|lantern-r|lantern-l|staff-r|staff-2h", value);
                    return 1;
                }
                rigControls.handIkEnabled = true;
                rigControls.handheldPropPreset = parsedProp;
                explicitRigCliOverride = true;
            } else if (argument == "--reach") {
                float rx = 0.0f, ry = 0.0f, rz = 0.0f;
                if (std::sscanf(value.c_str(), "%f,%f,%f", &rx, &ry, &rz) != 3 ||
                    !std::isfinite(rx) || !std::isfinite(ry) || !std::isfinite(rz)) {
                    spdlog::error("Invalid --reach '{}'; expected x,y,z in meters (e.g. -0.34,1.38,0.42)", value);
                    return 1;
                }
                rigControls.handIkEnabled = true;
                rigControls.worldReachEnabled = true;
                rigControls.worldReachTargetPos = float3(rx, ry, rz);
                explicitRigCliOverride = true;
            } else if (argument == "--terrain") {
                metallic::render::CharacterTerrainMode parsedTm = metallic::render::CharacterTerrainMode::AutoScene;
                if (!metallic::render::parseCharacterTerrainMode(value, parsedTm)) {
                    spdlog::error("Unknown --terrain '{}'; expected flat|auto|stage|hill", value);
                    return 1;
                }
                rigControls.terrainMode = parsedTm;
                rigControls.terrainAdaptationEnabled = (parsedTm != metallic::render::CharacterTerrainMode::FlatFloor);
                explicitRigCliOverride = true;
            } else if (argument == "--terrain-normal-align") {
                try {
                    rigControls.terrainNormalAlignStrength = std::clamp(std::stof(value), 0.0f, 1.0f);
                    explicitRigCliOverride = true;
                } catch (...) {
                    spdlog::error("Invalid --terrain-normal-align value '{}'", value);
                    return 1;
                }
            } else if (argument == "--terrain-max-slope") {
                try {
                    rigControls.terrainMaxSlopeDeg = std::clamp(std::stof(value), 10.0f, 45.0f);
                    explicitRigCliOverride = true;
                } catch (...) {
                    spdlog::error("Invalid --terrain-max-slope value '{}'", value);
                    return 1;
                }
            } else if (argument == "--root-motion") {
                metallic::render::CharacterRootMotionMode parsedRm = metallic::render::CharacterRootMotionMode::InPlace;
                if (!metallic::render::parseCharacterRootMotionMode(value, parsedRm)) {
                    spdlog::error("Unknown --root-motion '{}'; expected inplace|free|runway|circle", value);
                    return 1;
                }
                rigControls.rootMotionMode = parsedRm;
                if (parsedRm == metallic::render::CharacterRootMotionMode::RunwayCatwalk ||
                    parsedRm == metallic::render::CharacterRootMotionMode::CircularShowcase) {
                    rigControls.posePreset = metallic::render::CharacterPosePreset::AnimationStateMachine;
                    rigControls.animTimelinePreset = metallic::render::CharacterAnimTimelinePreset::Off;
                    rigControls.animTargetState = metallic::render::CharacterAnimStateId::Walk;
                    rigControls.clipPlaying = true;
                }
                explicitRigCliOverride = true;
            } else if (argument == "--root-speed") {
                try {
                    rigControls.rootMotionSpeedScale = std::clamp(std::stof(value), 0.25f, 2.0f);
                    explicitRigCliOverride = true;
                } catch (...) {
                    spdlog::error("Invalid --root-speed value '{}'", value);
                    return 1;
                }
            } else if (argument == "--runway-length") {
                try {
                    rigControls.rootMotionRunwayLengthM = std::clamp(std::stof(value), 1.5f, 8.0f);
                    explicitRigCliOverride = true;
                } catch (...) {
                    spdlog::error("Invalid --runway-length value '{}'", value);
                    return 1;
                }
            } else if (argument == "--circle-radius") {
                try {
                    rigControls.rootMotionCircleRadiusM = std::clamp(std::stof(value), 0.75f, 3.5f);
                    explicitRigCliOverride = true;
                } catch (...) {
                    spdlog::error("Invalid --circle-radius value '{}'", value);
                    return 1;
                }
            } else if (argument == "--anim-speed") {
                try {
                    rigControls.clipPlaybackSpeed = std::clamp(std::stof(value), 0.10f, 2.50f);
                    explicitRigCliOverride = true;
                } catch (...) {
                    spdlog::error("Invalid --anim-speed value '{}'", value);
                    return 1;
                }
            } else if (argument == "--anim-time") {
                try {
                    rigControls.fixedTimeSeconds = std::max(0.0f, std::stof(value));
                    rigControls.clipPlaying = false;
                    explicitRigCliOverride = true;
                } catch (...) {
                    spdlog::error("Invalid --anim-time value '{}'", value);
                    return 1;
                }
            } else if (argument == "--lookdev-preset") {
                lookDevPresetPath = value;
            } else if (argument == "--dof-fstop") {
                try {
                    const float val = std::stof(value);
                    if (!std::isfinite(val)) {
                        spdlog::error("Invalid non-finite --dof-fstop value '{}'", value);
                        return 1;
                    }
                    dofFstopOverride = std::clamp(val, 1.0f, 22.0f);
                } catch (...) {
                    spdlog::error("Invalid --dof-fstop value '{}'", value);
                    return 1;
                }
            } else if (argument == "--dof-focus") {
                try {
                    const float val = std::stof(value);
                    if (!std::isfinite(val)) {
                        spdlog::error("Invalid non-finite --dof-focus value '{}'", value);
                        return 1;
                    }
                    dofFocusOverride = std::clamp(val, 0.05f, 50.0f);
                } catch (...) {
                    spdlog::error("Invalid --dof-focus value '{}'", value);
                    return 1;
                }
            } else if (argument == "--snapshot-smoke") {
                snapshotSmokePath = value;
                smokeTest = true;
            } else if (argument == "--camera-preset") {
                metallic::render::CharacterCameraPreset parsedPreset = metallic::render::CharacterCameraPreset::FullBodyFront;
                if (!metallic::render::parseCharacterCameraPreset(value, parsedPreset)) {
                    spdlog::error("Unknown --camera-preset '{}'; expected fullbody|bust|closeup|profile|back|runway", value);
                    return 1;
                }
                if (!initialCameraOverride.has_value()) {
                    initialCameraOverride = metallic::render::CharacterCameraControls{};
                }
                initialCameraOverride->activePreset = parsedPreset;
                initialCameraOverride->focalLengthMm = metallic::render::characterCameraDefaultFocalMm(parsedPreset);
            } else if (argument == "--focal-mm") {
                try {
                    const float mm = std::clamp(std::stof(value), 24.0f, 150.0f);
                    if (!initialCameraOverride.has_value()) {
                        initialCameraOverride = metallic::render::CharacterCameraControls{};
                    }
                    initialCameraOverride->focalLengthMm = mm;
                } catch (...) {
                    spdlog::error("Invalid --focal-mm value '{}'", value);
                    return 1;
                }
            } else if (argument == "--hairstyle") {
                hairstyleOverride = value;
            } else if (argument == "--hair-color") {
                metallic::render::GroomHairDyePreset parsedDye = metallic::render::GroomHairDyePreset::AssetDefault;
                if (!metallic::render::parseGroomHairDyePreset(value, parsedDye)) {
                    spdlog::error(
                        "Unknown --hair-color '{}'; expected default|jet-obsidian|espresso-brown|chestnut-copper|"
                        "honey-blonde|platinum-silver|sakura-rose|crimson-wine|midnight-blue",
                        value);
                    return 1;
                }
                hairColorOverride = parsedDye;
            } else if (argument == "--studio-lighting") {
                if (!metallic::render::parseStudioLightingPreset(value, studioLightingControls.preset)) {
                    spdlog::error("Unknown --studio-lighting '{}'; expected default|dual-rim|softbox|dramatic|golden|neon", value);
                    return 1;
                }
            } else if (argument == "--studio-azimuth") {
                try {
                    studioLightingControls.rigAzimuthOffsetDeg = std::clamp(std::stof(value), -180.0f, 180.0f);
                } catch (...) {
                    spdlog::error("Invalid --studio-azimuth value '{}'", value);
                    return 1;
                }
            } else if (argument == "--expression") {
                const std::string eLow = toLowerAscii(value);
                if (eLow == "neutral") { rigControls.initialFacialPreset = metallic::render::CharacterFacialExpressionPreset::Neutral; }
                else if (eLow == "soft-smile" || eLow == "softsmile") { rigControls.initialFacialPreset = metallic::render::CharacterFacialExpressionPreset::SoftSmile; }
                else if (eLow == "warm-smile" || eLow == "warmsmile" || eLow == "smile") { rigControls.initialFacialPreset = metallic::render::CharacterFacialExpressionPreset::WarmSmile; }
                else if (eLow == "surprised" || eLow == "surprise") { rigControls.initialFacialPreset = metallic::render::CharacterFacialExpressionPreset::Surprised; }
                else if (eLow == "pensive" || eLow == "sad") { rigControls.initialFacialPreset = metallic::render::CharacterFacialExpressionPreset::Pensive; }
                else if (eLow == "fierce" || eLow == "angry") { rigControls.initialFacialPreset = metallic::render::CharacterFacialExpressionPreset::Fierce; }
                else if (eLow == "wink" || eLow == "playful-wink") { rigControls.initialFacialPreset = metallic::render::CharacterFacialExpressionPreset::PlayfulWink; }
                else if (eLow == "closed" || eLow == "eyes-closed") { rigControls.initialFacialPreset = metallic::render::CharacterFacialExpressionPreset::EyesClosed; }
                else {
                    spdlog::error("Unknown --expression '{}'", value);
                    return 1;
                }
            } else if (argument == "--eye-gaze") {
                const std::string gLow = toLowerAscii(value);
                if (gLow == "forward") { rigControls.eyeGazeMode = metallic::render::CharacterEyeGazeMode::Forward; }
                else if (gLow == "camera" || gLow == "lookat") { rigControls.eyeGazeMode = metallic::render::CharacterEyeGazeMode::LookAtCamera; }
                else if (gLow == "manual") { rigControls.eyeGazeMode = metallic::render::CharacterEyeGazeMode::Manual; }
                else {
                    spdlog::error("Unknown --eye-gaze '{}'; expected forward|camera|manual", value);
                    return 1;
                }
            } else if (argument == "--eye-yaw") {
                try {
                    rigControls.eyeGazeMode = metallic::render::CharacterEyeGazeMode::Manual;
                    rigControls.eyeManualYawDeg = std::clamp(std::stof(value), -24.0f, 24.0f);
                } catch (...) {
                    spdlog::error("Invalid --eye-yaw value '{}'", value);
                    return 1;
                }
            } else if (argument == "--eye-pitch") {
                try {
                    rigControls.eyeGazeMode = metallic::render::CharacterEyeGazeMode::Manual;
                    rigControls.eyeManualPitchDeg = std::clamp(std::stof(value), -15.0f, 15.0f);
                } catch (...) {
                    spdlog::error("Invalid --eye-pitch value '{}'", value);
                    return 1;
                }
            } else if (argument == "--capture-walk-cycle") {
                captureWalkCycleOutDir = value;
            } else if (argument == "--capture-idle-motion") {
                captureIdleMotionOutDir = value;
            } else if (argument == "--capture-smp-motion") {
                captureSmpMotionOutDir = value;
            } else if (argument == "--capture-oit-angles") {
                captureOitAnglesOutDir = value;
            } else {
                captureFullBodyOutDir = value;
            }
            continue;
        }

        spdlog::error("Unknown argument: {}", argument);
        printUsage();
        return 1;
    }

    std::optional<metallic::render::CharacterLookDevPreset> loadedLookDevPreset;
    if (smokeTest && (lookDevSession || watchAssets)) {
        spdlog::error("Use --lookdev-session for repeated captures, or --watch-assets for interactive preview. "
                      "Single-shot smoke tests exit after rendering.");
        return 1;
    }
    if (!lookDevPresetPath.empty()) {
        std::string presetError;
        const std::filesystem::path resolvedPresetPath = resolveProjectPath(lookDevPresetPath);
        auto parsedPreset = metallic::render::loadCharacterLookDevPresetFile(resolvedPresetPath, presetError);
        if (!parsedPreset) {
            spdlog::error("Failed to load --lookdev-preset '{}': {}", resolvedPresetPath.string(), presetError);
            return 1;
        }
        loadedLookDevPreset = std::move(*parsedPreset);
        spdlog::info("[HighQualityCharacter] Loaded LookDev preset '{}' from '{}'",
            loadedLookDevPreset->name, resolvedPresetPath.string());
        if (sceneOverride.empty() && characterQuery.empty() && !loadedLookDevPreset->outfitScenePath.empty()) {
            sceneOverride = loadedLookDevPreset->outfitScenePath;
        }
        if (studioLightingControls.isDefaultUnmodified()) {
            studioLightingControls = loadedLookDevPreset->lighting;
        }
        metallic::render::applyCharacterRigPresetToControls(loadedLookDevPreset->rig, rigControls);
    }

    const auto localCharacters = metallic::render::listLocalHighQualityCharacterSamples();
    if (listOnly) {
        printDiscoveredCharacters(localCharacters);
        return 0;
    }

    std::string selectedSampleId;
    std::string selectedScenePath = sceneOverride;

    if (selectedScenePath.empty()) {
        if (!characterQuery.empty()) {
            if (const auto* match = findLocalCharacter(localCharacters, characterQuery)) {
                selectedSampleId = explicitPipeline ? pipelineSampleId : match->id;
                selectedScenePath = match->scenePath;
            } else {
                std::error_code ec;
                if (std::filesystem::is_regular_file(resolveProjectPath(characterQuery), ec)) {
                    selectedSampleId = pipelineSampleId;
                    selectedScenePath = characterQuery;
                } else {
                    spdlog::error("Local character preset or scene not found: '{}'", characterQuery);
                    printDiscoveredCharacters(localCharacters);
                    return 2;
                }
            }
        } else if (!localCharacters.empty()) {
            const auto& preferred = localCharacters.front();
            selectedSampleId = explicitPipeline ? pipelineSampleId : preferred.id;
            selectedScenePath = preferred.scenePath;
        } else {
            spdlog::error(
                "No local HighQualityCharacter scenes found on disk (local-only assets are skipped in CI).\n"
                "Generate Annie assets locally or pass --scene <path-to-local-scene>.");
            printDiscoveredCharacters(localCharacters);
            return 2;
        }
    } else {
        selectedSampleId = pipelineSampleId;
    }

    std::error_code sceneEc;
    const std::filesystem::path resolvedScene = resolveProjectPath(selectedScenePath);
    if (!std::filesystem::is_regular_file(resolvedScene, sceneEc)) {
        spdlog::error("Requested local character scene does not exist: '{}'", resolvedScene.string());
        return 2;
    }

    const bool useExplicitSceneOverride = explicitPipeline || !sceneOverride.empty() ||
        selectedSampleId.rfind(kCharacterIdPrefix, 0) != 0;
    if (prebakeOzzOnly) {
        spdlog::info("[HighQualityCharacter] Running M5.3 pure-CPU offline batch .ozz/.additive.ozz pre-bake for '{}'",
            resolvedScene.string());
        return runM53PrebakeOzzClipsOnly(
            resolvedScene,
            prebakeOzzIncludeAdditive,
            prebakeOzzForce,
            prebakeOzzReportPath);
    }
    if (!captureM63ShowcaseOutDir.empty()) {
        spdlog::info("[HighQualityCharacter] Capturing M6.3 Neural Learned Motion Matching (SimdMlpRuntime AVX2/FMA) A/B showcase: sample='{}' out='{}'",
            selectedSampleId, captureM63ShowcaseOutDir);
        return runM63LearnedMotionMatchingShowcaseCapture(
            selectedSampleId,
            useExplicitSceneOverride ? selectedScenePath : std::string(),
            hdriOverride,
            rigControls,
            studioLightingControls,
            captureM63ShowcaseOutDir,
            dlssOverrides);
    }
    if (!captureM62ShowcaseOutDir.empty()) {
        spdlog::info("[HighQualityCharacter] Capturing M6.2 Classic Motion Matching (SIMD AABB + 8-Way/Multi-Style DB) showcase: sample='{}' out='{}'",
            selectedSampleId, captureM62ShowcaseOutDir);
        return runM62MotionMatchingShowcaseCapture(
            selectedSampleId,
            useExplicitSceneOverride ? selectedScenePath : std::string(),
            hdriOverride,
            rigControls,
            studioLightingControls,
            captureM62ShowcaseOutDir,
            dlssOverrides);
    }
    if (!captureM61ShowcaseOutDir.empty()) {
        spdlog::info("[HighQualityCharacter] Capturing M6.1 IMotionSynthesisBackend, SoA Dead Blending & Interactive Control showcase: sample='{}' out='{}'",
            selectedSampleId, captureM61ShowcaseOutDir);
        return runM61ControlAndDeadBlendShowcaseCapture(
            selectedSampleId,
            useExplicitSceneOverride ? selectedScenePath : std::string(),
            hdriOverride,
            rigControls,
            studioLightingControls,
            captureM61ShowcaseOutDir,
            dlssOverrides);
    }
    if (!captureM55BShowcaseOutDir.empty()) {
        spdlog::info("[HighQualityCharacter] Capturing M5.5B World Prop Pickup/Transfer/Placement showcase: sample='{}' out='{}'",
            selectedSampleId, captureM55BShowcaseOutDir);
        return runM55BPropInteractionShowcaseCapture(
            selectedSampleId,
            useExplicitSceneOverride ? selectedScenePath : std::string(),
            hdriOverride,
            rigControls,
            studioLightingControls,
            captureM55BShowcaseOutDir,
            dlssOverrides);
    }
    if (!captureM55AShowcaseOutDir.empty()) {
        spdlog::info("[HighQualityCharacter] Capturing M5.5A Full-Body Inertial COM Posture, Stride/Orientation Warping & Auto Turn-in-Place showcase: sample='{}' out='{}'",
            selectedSampleId, captureM55AShowcaseOutDir);
        return runM55AInertialAndWarpingShowcaseCapture(
            selectedSampleId,
            useExplicitSceneOverride ? selectedScenePath : std::string(),
            hdriOverride,
            rigControls,
            studioLightingControls,
            captureM55AShowcaseOutDir,
            dlssOverrides);
    }
    if (!captureM54CShowcaseOutDir.empty()) {
        spdlog::info("[HighQualityCharacter] Capturing M5.4C Dual-Arm IK, Stage Handrail Contact & Handheld Props showcase: sample='{}' out='{}'",
            selectedSampleId, captureM54CShowcaseOutDir);
        return runM54CHandInteractionShowcaseCapture(
            selectedSampleId,
            useExplicitSceneOverride ? selectedScenePath : std::string(),
            hdriOverride,
            rigControls,
            studioLightingControls,
            captureM54CShowcaseOutDir,
            dlssOverrides);
    }
    if (!captureM54BShowcaseOutDir.empty()) {
        spdlog::info("[HighQualityCharacter] Capturing M5.4B Slope / Stairs Terrain Adaptation, Pelvis Drop & 3D Ankle Alignment showcase: sample='{}' out='{}'",
            selectedSampleId, captureM54BShowcaseOutDir);
        return runM54BTerrainShowcaseCapture(
            selectedSampleId,
            useExplicitSceneOverride ? selectedScenePath : std::string(),
            hdriOverride,
            rigControls,
            studioLightingControls,
            captureM54BShowcaseOutDir,
            dlssOverrides);
    }
    if (!captureM54ShowcaseOutDir.empty()) {
        spdlog::info("[HighQualityCharacter] Capturing M5.4A World Root Motion, Walk/Run 100% XZ Foot-Locking & Path Choreography showcase: sample='{}' out='{}'",
            selectedSampleId, captureM54ShowcaseOutDir);
        return runM54RootMotionShowcaseCapture(
            selectedSampleId,
            useExplicitSceneOverride ? selectedScenePath : std::string(),
            hdriOverride,
            rigControls,
            studioLightingControls,
            captureM54ShowcaseOutDir,
            dlssOverrides);
    }
    if (!captureM53ShowcaseOutDir.empty()) {
        spdlog::info("[HighQualityCharacter] Capturing M5.3 pre-bake, 4x 60Hz A/B gait-grounding audit & 8-shot showcase: sample='{}' out='{}'",
            selectedSampleId, captureM53ShowcaseOutDir);
        return runM53FootLockAndGaitShowcaseCapture(
            selectedSampleId,
            useExplicitSceneOverride ? selectedScenePath : std::string(),
            hdriOverride,
            rigControls,
            studioLightingControls,
            captureM53ShowcaseOutDir,
            dlssOverrides);
    }
    if (!captureM52ShowcaseOutDir.empty()) {
        spdlog::info("[HighQualityCharacter] Capturing M5.2 ozz partial-body blending, additive layers & IKTwoBone/IKAim showcase: sample='{}' out='{}'",
            selectedSampleId, captureM52ShowcaseOutDir);
        return runM52OzzLayersAndIkShowcaseCapture(
            selectedSampleId,
            useExplicitSceneOverride ? selectedScenePath : std::string(),
            hdriOverride,
            rigControls,
            studioLightingControls,
            captureM52ShowcaseOutDir,
            dlssOverrides);
    }
    if (!captureM51OzzBenchOutDir.empty()) {
        spdlog::info("[HighQualityCharacter] Running M5.1 ozz-animation vs Legacy CPU benchmark, 260-bone parity & A/B GPU regression: sample='{}' out='{}'",
            selectedSampleId, captureM51OzzBenchOutDir);
        return runM51OzzBenchmarkAndRegressionCapture(
            selectedSampleId,
            useExplicitSceneOverride ? selectedScenePath : std::string(),
            hdriOverride,
            rigControls,
            studioLightingControls,
            captureM51OzzBenchOutDir,
            dlssOverrides);
    }
    if (!captureM45CShowcaseOutDir.empty()) {
        spdlog::info("[HighQualityCharacter] Capturing M4.5C parallel facial performance, viseme speech & co-performance showcase: sample='{}' out='{}'",
            selectedSampleId, captureM45CShowcaseOutDir);
        return runM45CFacialPerfShowcaseCapture(
            selectedSampleId,
            useExplicitSceneOverride ? selectedScenePath : std::string(),
            hdriOverride,
            rigControls,
            studioLightingControls,
            captureM45CShowcaseOutDir,
            dlssOverrides);
    }
    if (!captureM45BShowcaseOutDir.empty()) {
        spdlog::info("[HighQualityCharacter] Capturing M4.5B multi-HKX state machine & choreography transition showcase: sample='{}' out='{}'",
            selectedSampleId, captureM45BShowcaseOutDir);
        return runM45BStateMachineShowcaseCapture(
            selectedSampleId,
            useExplicitSceneOverride ? selectedScenePath : std::string(),
            hdriOverride,
            rigControls,
            studioLightingControls,
            captureM45BShowcaseOutDir,
            dlssOverrides);
    }
    if (!captureM45AShowcaseOutDir.empty()) {
        spdlog::info("[HighQualityCharacter] Capturing M4.5A macro corneal optics, tear-line & cheek blush showcase: sample='{}' out='{}'",
            selectedSampleId, captureM45AShowcaseOutDir);
        return runM45APeriocularShowcaseCapture(
            selectedSampleId,
            useExplicitSceneOverride ? selectedScenePath : std::string(),
            hdriOverride,
            rigControls,
            studioLightingControls,
            captureM45AShowcaseOutDir,
            dlssOverrides);
    }
    if (!captureM44ShowcaseOutDir.empty()) {
        spdlog::info("[HighQualityCharacter] Capturing M4.4 eyelid coupling, breath lip parting & RaceMenu gaze showcase: sample='{}' out='{}'",
            selectedSampleId, captureM44ShowcaseOutDir);
        return runM44PhysioShowcaseCapture(
            selectedSampleId,
            useExplicitSceneOverride ? selectedScenePath : std::string(),
            hdriOverride,
            rigControls,
            studioLightingControls,
            captureM44ShowcaseOutDir,
            dlssOverrides);
    }
    if (!captureM43ShowcaseOutDir.empty()) {
        spdlog::info("[HighQualityCharacter] Capturing M4.3 dynamic skin wrinkle A/B showcase: sample='{}' out='{}'",
            selectedSampleId, captureM43ShowcaseOutDir);
        return runM43WrinkleShowcaseCapture(
            selectedSampleId,
            useExplicitSceneOverride ? selectedScenePath : std::string(),
            hdriOverride,
            rigControls,
            studioLightingControls,
            captureM43ShowcaseOutDir,
            dlssOverrides);
    }
    if (!captureM42ShowcaseOutDir.empty()) {
        spdlog::info("[HighQualityCharacter] Capturing M4.2 OpenRigLogic DNA A/B PSD, Joint gaze & HKX suite: sample='{}' out='{}'",
            selectedSampleId, captureM42ShowcaseOutDir);
        return runM42RigLogicShowcaseCapture(
            selectedSampleId,
            useExplicitSceneOverride ? selectedScenePath : std::string(),
            hdriOverride,
            rigControls,
            studioLightingControls,
            captureM42ShowcaseOutDir,
            dlssOverrides);
    }
    if (!captureHkxShowcaseOutDir.empty()) {
        spdlog::info("[HighQualityCharacter] Capturing M4.1 Skyrim SE .hkx animation showcase: sample='{}' out='{}'",
            selectedSampleId, captureHkxShowcaseOutDir);
        return runHkxShowcaseCapture(
            selectedSampleId,
            useExplicitSceneOverride ? selectedScenePath : std::string(),
            hdriOverride,
            rigControls,
            studioLightingControls,
            captureHkxShowcaseOutDir,
            dlssOverrides);
    }
    if (!captureM35ShowcaseOutDir.empty()) {
        spdlog::info("[HighQualityCharacter] Capturing M3.5 Cinematic DoF & LookDev JSON Preset showcase: sample='{}' out='{}'",
            selectedSampleId, captureM35ShowcaseOutDir);
        return runM35ShowcaseCapture(
            selectedSampleId,
            useExplicitSceneOverride ? selectedScenePath : std::string(),
            hdriOverride,
            rigControls,
            studioLightingControls,
            captureM35ShowcaseOutDir,
            dlssOverrides);
    }
    if (!captureCameraShowcaseOutDir.empty()) {
        spdlog::info("[HighQualityCharacter] Capturing M3.4 portrait camera presets, lens compression & 360 turntable: sample='{}' out='{}'",
            selectedSampleId, captureCameraShowcaseOutDir);
        return runCameraShowcaseCapture(
            selectedSampleId,
            useExplicitSceneOverride ? selectedScenePath : std::string(),
            hdriOverride,
            rigControls,
            studioLightingControls,
            captureCameraShowcaseOutDir,
            dlssOverrides);
    }
    if (!captureHairShowcaseOutDir.empty()) {
        spdlog::info("[HighQualityCharacter] Capturing M3.3 3D Groom hairstyle hot-swap & hair dye showcase: sample='{}' out='{}'",
            selectedSampleId, captureHairShowcaseOutDir);
        return runHairShowcaseCapture(
            selectedSampleId,
            useExplicitSceneOverride ? selectedScenePath : std::string(),
            hdriOverride,
            rigControls,
            studioLightingControls,
            captureHairShowcaseOutDir,
            dlssOverrides);
    }
    if (!captureStudioShowcaseOutDir.empty()) {
        spdlog::info("[HighQualityCharacter] Capturing M3.2 studio lighting & modular wardrobe showcase: sample='{}' out='{}'",
            selectedSampleId, captureStudioShowcaseOutDir);
        return runStudioShowcaseCapture(
            selectedSampleId,
            useExplicitSceneOverride ? selectedScenePath : std::string(),
            hdriOverride,
            rigControls,
            studioLightingControls,
            captureStudioShowcaseOutDir,
            dlssOverrides);
    }
    if (!captureFacialOutDir.empty()) {
        spdlog::info("[HighQualityCharacter] Capturing M3.1 facial vitality & expressions: sample='{}' out='{}'",
            selectedSampleId, captureFacialOutDir);
        return runFacialExpressionsCapture(
            selectedSampleId,
            useExplicitSceneOverride ? selectedScenePath : std::string(),
            hdriOverride,
            rigControls,
            captureFacialOutDir,
            dlssOverrides);
    }
    if (!captureWalkCycleOutDir.empty()) {
        if (!explicitBreathingFlag) { rigControls.breathingEnabled = true; }
        spdlog::info("[HighQualityCharacter] Capturing M2.4 walk cycle: sample='{}' cadence={:.2f}Hz softBody={} out='{}'",
            selectedSampleId, rigControls.walkCadenceHz, rigControls.softBodyEnabled, captureWalkCycleOutDir);
        return runTimelineCapture(
            selectedSampleId,
            useExplicitSceneOverride ? selectedScenePath : std::string(),
            hdriOverride,
            rigControls,
            captureWalkCycleOutDir,
            /*walkCycleMode=*/true,
            dlssOverrides);
    }
    if (!captureIdleMotionOutDir.empty()) {
        if (!explicitBreathingFlag) { rigControls.breathingEnabled = true; }
        if (!explicitIdleFlag) { rigControls.idleMicroMotionEnabled = true; }
        spdlog::info("[HighQualityCharacter] Capturing M2.4 idle micro-motion: sample='{}' out='{}'",
            selectedSampleId, captureIdleMotionOutDir);
        return runTimelineCapture(
            selectedSampleId,
            useExplicitSceneOverride ? selectedScenePath : std::string(),
            hdriOverride,
            rigControls,
            captureIdleMotionOutDir,
            /*walkCycleMode=*/false,
            dlssOverrides);
    }
    if (!captureSmpMotionOutDir.empty()) {
        if (!explicitBreathingFlag) {
            rigControls.breathingEnabled = true;
        }
        if (!explicitIdleFlag) {
            rigControls.idleMicroMotionEnabled = false;
        }
        spdlog::info("[HighQualityCharacter] Capturing SMP motion sequence: sample='{}' scene='{}' wind={:.2f}m/s@{:.0f}deg out='{}'",
            selectedSampleId, selectedScenePath, rigControls.smpWindStrength, rigControls.smpWindAzimuthDeg, captureSmpMotionOutDir);
        return runSmpMotionCapture(
            selectedSampleId,
            useExplicitSceneOverride ? selectedScenePath : std::string(),
            hdriOverride,
            rigControls,
            captureSmpMotionOutDir,
            dlssOverrides);
    }
    if (!captureOitAnglesOutDir.empty()) {
        if (!explicitBreathingFlag) { rigControls.breathingEnabled = false; }
        if (!explicitIdleFlag) { rigControls.idleMicroMotionEnabled = false; }
        if (!explicitSmpPrewarmFlag && rigControls.smpPhysicsEnabled) {
            rigControls.smpPrewarmFrames = 36u;
        }
        spdlog::info("[HighQualityCharacter] Capturing OIT multi-angle stress views (znear=0.001): sample='{}' out='{}'",
            selectedSampleId, captureOitAnglesOutDir);
        return runFullBodyCapture(
            selectedSampleId,
            useExplicitSceneOverride ? selectedScenePath : std::string(),
            hdriOverride,
            rigControls,
            captureOitAnglesOutDir,
            dlssOverrides,
            /*oitAngleSweep=*/true);
    }
    if (!captureFullBodyOutDir.empty()) {
        if (!explicitBreathingFlag) {
            rigControls.breathingEnabled = false;
        }
        if (!explicitIdleFlag) {
            rigControls.idleMicroMotionEnabled = false;
        }
        if (!explicitSmpPrewarmFlag && rigControls.smpPhysicsEnabled && rigControls.smpWindStrength > 0.05f) {
            rigControls.smpPrewarmFrames = 36u; // Settle 0.6s wind wave deterministically for static full-body captures
        }
        spdlog::info("[HighQualityCharacter] Capturing full-body views: sample='{}' scene='{}' out='{}'",
            selectedSampleId, selectedScenePath, captureFullBodyOutDir);
        return runFullBodyCapture(
            selectedSampleId,
            useExplicitSceneOverride ? selectedScenePath : std::string(),
            hdriOverride,
            rigControls,
            captureFullBodyOutDir,
            dlssOverrides);
    }
    spdlog::info("[HighQualityCharacter] Launching sample='{}' scene='{}'", selectedSampleId, selectedScenePath);

    metallic::EditorApplication app;
    if (loadedLookDevPreset.has_value()) {
        if (!hairstyleOverride.empty()) {
            const bool isMetricScene =
                toLowerAscii(resolvedScene.generic_string()).find("localcharacters") != std::string::npos ||
                toLowerAscii(resolvedScene.generic_string()).find("anniefullbody") != std::string::npos;
            std::string displayName;
            const std::filesystem::path hsPath = resolveHairstyleAssetPath(hairstyleOverride, isMetricScene, displayName);
            if (hsPath.empty()) {
                spdlog::error("Requested --hairstyle '{}' not found.", hairstyleOverride);
                return 2;
            }
            loadedLookDevPreset->groom.scalpHairstyleAssetPath =
                metallic::render::normalizeLookDevAssetPathForPreset(hsPath);
            loadedLookDevPreset->groom.scalpHairstyleName = displayName;
        }
        if (hairColorOverride.has_value()) {
            loadedLookDevPreset->groom.hairAppearance = metallic::render::makeGroomHairDyeOverride(*hairColorOverride);
        }
        if (!studioLightingControls.isDefaultUnmodified()) {
            loadedLookDevPreset->lighting = studioLightingControls;
        }
        if (initialCameraOverride.has_value()) {
            loadedLookDevPreset->camera = *initialCameraOverride;
        }
        if (dofFstopOverride.has_value() || dofFocusOverride.has_value()) {
            loadedLookDevPreset->dof.enabled = true;
            if (dofFstopOverride.has_value()) {
                loadedLookDevPreset->dof.fStop = *dofFstopOverride;
            }
            if (dofFocusOverride.has_value()) {
                loadedLookDevPreset->dof.autoFocusFace = false;
                loadedLookDevPreset->dof.focusDistanceM = *dofFocusOverride;
            }
        }
        app.setInitialLookDevPreset(std::move(*loadedLookDevPreset), resolveProjectPath(lookDevPresetPath));
    } else {
        if (!hairstyleOverride.empty()) {
            const bool isMetricScene =
                toLowerAscii(resolvedScene.generic_string()).find("localcharacters") != std::string::npos ||
                toLowerAscii(resolvedScene.generic_string()).find("anniefullbody") != std::string::npos;
            std::string displayName;
            const std::filesystem::path hsPath = resolveHairstyleAssetPath(hairstyleOverride, isMetricScene, displayName);
            if (hsPath.empty()) {
                spdlog::error("Requested --hairstyle '{}' not found.", hairstyleOverride);
                return 2;
            }
            app.setInitialHairstyle(hsPath, displayName);
        }
        if (hairColorOverride.has_value()) {
            app.setInitialHairAppearanceOverride(metallic::render::makeGroomHairDyeOverride(*hairColorOverride));
        }
        if (!studioLightingControls.isDefaultUnmodified()) {
            app.setInitialStudioLightingControls(studioLightingControls);
        }
        if (initialCameraOverride.has_value()) {
            app.setInitialCharacterCameraControls(*initialCameraOverride);
        }
        if (dofFstopOverride.has_value() || dofFocusOverride.has_value()) {
            metallic::render::CharacterDoFControls dofCtrl{};
            dofCtrl.enabled = true;
            if (dofFstopOverride.has_value()) {
                dofCtrl.fStop = *dofFstopOverride;
            }
            if (dofFocusOverride.has_value()) {
                dofCtrl.autoFocusFace = false;
                dofCtrl.focusDistanceM = *dofFocusOverride;
            }
            app.setInitialCharacterDoFControls(dofCtrl);
        }
        if (explicitRigCliOverride) {
            app.setInitialCharacterRigControls(rigControls);
        }
    }
    if (watchAssets || lookDevSession) { app.enableCharacterAssetWatch(lookDevSession); }
    if (!snapshotSmokePath.empty()) {
        app.setSmokeCleanSnapshotPath(snapshotSmokePath);
    }
    return app.run(
        smokeTest || lookDevSession,
        waitForGraphicsDebugger,
        selectedSampleId.c_str(),
        useExplicitSceneOverride ? selectedScenePath.c_str() : nullptr,
        nullptr,
        nsightOptions.mode,
        false,
        debugControl,
        false,
        warmupOptions.skip,
        metallic::render::LookDevRenderPath::Comparison,
        nullptr,
        false,
        false,
        hdriOverride.empty() ? nullptr : hdriOverride.c_str());
}

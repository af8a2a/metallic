# Metallic

<p align="left">
  <a href="README.md">简体中文</a> | <strong>English</strong>
</p>

![C++23](https://img.shields.io/badge/C%2B%2B-23-00599C?style=flat-square&logo=cplusplus)
![Vulkan 1.4](https://img.shields.io/badge/Vulkan-1.4%20%2B%20Shader%20Object-AC162C?style=flat-square&logo=vulkan)
![Slang](https://img.shields.io/badge/Shaders-Slang-4B32C3?style=flat-square)
![Platform](https://img.shields.io/badge/Platform-Windows%20x64-0078D6?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-2EA44F?style=flat-square)

**Metallic** is an experimental **C++23 + Slang + Vulkan 1.4** unified real-time and offline-reference rendering framework. Built around a data-driven **RenderGraph**, a modern Vulkan 1.4 RHI (`VK_EXT_descriptor_heap`, `VK_EXT_shader_object`, `VK_KHR_device_address_commands`), and asynchronous meshlet streaming, Metallic integrates **GPU-Driven Visibility Buffer rendering, Lumen-style real-time GI, Virtual Shadow Maps, OpenPBR path tracing, 16.8M PPLL & hardware LSS strand hair, Separable Burley subsurface scattering, Task/Mesh Shader Shell-Fur, PCG terrain with dynamic volumetric clouds**, and a full **GPU character rigging, sparse morphing, SMP cloth dynamics, and 3BA soft-body** pipeline.

<p align="center">
  <img src="Documentation/Showcase/hero_banner.jpg" alt="Metallic Renderer Showcase Hero Banner" width="100%">
</p>

---

## Rendering Showcase

> All showcase figures below were captured offline at native **1920×1080** on an **NVIDIA GeForce RTX 5070 Ti** from built-in repository samples and can be reproduced locally via the listed commands.

### 1. Flagship Portrait Hair, Skin Subsurface Scattering & Hardware LSS Path Tracing

<p align="center">
  <img src="Documentation/Showcase/01_groom_skinsss_vs_lss_pt.jpg" alt="Groom Real-Time Flagship vs Hardware LSS Path Tracing" width="96%">
</p>

- **Left — Real-Time Flagship (`groom-realtime-strands-lumen-dlss`)**: `GroomSubsystem` (`.mgrm` v2) + Task/Mesh Shader 16.8M zero-copy PPLL + DOM self-shadowing & Zinke Dual-Scattering + XPBD strand simulation with 7-primitive anatomical head/shoulder colliders + **Separable Burley SkinSSS** (OpenPBR dual-lobe specular, fuzz, wet cornea clearcoat, hairline warm shadow bleed, backlit ear transmission) + Lumen bidirectional GI + **DLSS-DLAA Post-Fringe** (`16.34 ms / 61.2 fps`; `23.04 dB` portrait ROI PSNR against a 64 spp hardware LSS path-traced reference).
- **Right — Hardware Ray-Traced (`groom-pathtracing-lss-dlss-rr`)**: Dynamic hardware **Linear Swept Spheres (LSS)** in-place BLAS refit + 6-bounce OpenPBR/Chiang path tracing + **NVIDIA DLSS Ray Reconstruction**.

### 2. Built-In Technology Showcase Gallery

| Sponza Real-Time Lumen GI + VSM | 6-Archetype Chiang 2016 Hair Library |
| :---: | :---: |
| ![Sponza Realtime GI and VSM](Documentation/Showcase/02_sponza_lumen_gi_vsm.jpg) | ![Groom 6-Archetype Hair Library](Documentation/Showcase/03_groom_hair_library.jpg) |
| **Lumen GI + VSM** (`sponza-gi-realtime` · `9.20 ms`)<br>Mesh Cards Surface Cache, Global Distance Field, Radiance Cache & Virtual Shadow Maps | **Groom Hair Library** (`groom-hair-library` · `9.62 ms`)<br>23,040 strands comparing Jet Black, Chestnut, Blonde, Copper Red, Silver White & Wet Dark fiber absorption |

| 4×4 km PCG Canyon Terrain & Dynamic Clouds | OpenPBR Path Tracing + DLSS-RR |
| :---: | :---: |
| ![Ancient Rift Valley PCG Terrain and Volumetric Clouds](Documentation/Showcase/04_rift_valley_pcg_clouds.jpg) | ![ABeautifulGame OpenPBR Path Tracing + DLSS-RR](Documentation/Showcase/05_abeautifulgame_pt_dlss_rr.jpg) |
| **Ancient Rift Valley 4×4** (`gpu-driven-ancient-rift-valley-4x4-daylight` · `6.36 ms`)<br>GPU-driven asynchronous meshlet streaming, Virtual Texturing, moving volumetric clouds & cloud shadows | **ABeautifulGame OpenPBR** (`pathtracing-sample-dlss-rr` · `10.26 ms`)<br>Multi-bounce dielectric refraction, OpenPBR metals/stone & real-time Streamline DLSS-RR denoising |

| Task/Mesh Shader Real-Time Shell-Fur | OpenPBR Cloth & Fabric LookDev Library |
| :---: | :---: |
| ![Shell-Fur VSM + Lumen GI](Documentation/Showcase/06_shell_fur_vsm_lumen.jpg) | ![OpenPBR Cloth & Fabric Library](Documentation/Showcase/07_openpbr_cloth_library.jpg) |
| **Shell-Fur VSM + Lumen** (`shell-fur-vsm-lumen-lookdev` · `12.86 ms`)<br>Position-welded smooth normals, inter-shell micro-parallax, stochastic Early-Z V-Buffer, World VSM & Lumen GI | **OpenPBR Cloth Library** (`lookdev-cloth-library` · `15.29 ms`)<br>8 physically distinct fabrics: velvet fuzz, ribbed silk, twill, woven linen, lace, coated nylon & metallic brocade |

---

### 3. Runtime Character Rigging, Live GPU Morphs & SMP Soft-Body Dynamics

The **[Gemini walk sample](Asset/Characters/Gemini/README.md)** ships with a skinned character, 4-layer native 3D Groom strands (coreless hair, brows, lashes), 19 OpenPBR materials, and an in-place walk cycle. Binary character assets under `Asset/Characters/**` are stored via **Git LFS** (ensure `git-lfs` is installed and run `git lfs pull` after cloning). Build the optional `HighQualityCharacter` target and launch the preset from the repository root, or play [Gemini.glb](Asset/Characters/Gemini/Gemini.glb) in a standalone glTF viewer.

```powershell
HighQualityCharacter.exe --lumen-dlss --lookdev-preset Asset/Characters/Gemini/GeminiWalk.lookdev_preset.json
```

Launch **[Lisbeth GF2 Toon](Tools/ToonCharacter/README.md)** from the Codex action `HighQualityCharacter - Lisbeth GF2 Toon`. Building `Metallic`, `LookDev`, or `HighQualityCharacter` uses Python 3 to check SHA-256 hashes for 93 files. Missing or damaged files are restored from a verified cache or the [GitHub release](https://github.com/af8a2a/metallic/releases/tag/lisbeth-gf2-v1) (105.5 MiB). Run `python -B scripts/InitializeProject.py` to install ahead of time or append `--check` for offline verification only. Set the CMake option `METALLIC_INITIALIZE_ASSETS_ON_BUILD` to `OFF` when working on local asset changes to prevent automatic restoration.

> [!NOTE]
> Metallic ships the `CharacterRigSubsystem` runtime, fused GPU DQS + sparse morph compute kernels, the dockable **`Character Rig`** editor panel, and asset conversion tools under `Tools/`. The renders below were generated locally on RTX 5070 Ti using the flagship portrait pipeline (Lumen GI + SkinSSS + 3D Groom hair/brows/lashes + DLSS-DLAA). **The external characters and outfits shown in these comparisons remain local. CI skips tests that depend on them.**

| Live GPU Lock-Step Body & Outfit Morphs (M2.2) | Custom SMP Cloth Chains & 13-Capsule Anti-Penetration (M2.3) |
| :---: | :---: |
| ![GPU Lock-Step Body and Outfit Morphs](Documentation/Showcase/char_m22_morph_lockstep.jpg) | ![SMP Cloth 13-Capsule Anti-Penetration A/B](Documentation/Showcase/char_m23_smp_collision_ab.jpg) |
| **Single-Pass Sparse Position & Finite-Difference Normal Morphs** (`.mcmorph.bin`)<br>`Athletic / Baseline / Voluptuous` 28 live sliders deform body & all outfit slots in lock-step with zero extra passes, exact per-vertex motion vectors & dynamic CLAS | **Sub-Stepped XPBD Cloth/Vine Dynamics A/B Comparison**<br>Top: body collision OFF (long skirt slices through thighs under strong wind); Bottom: 13 morph-coupled anatomical torso/thigh/forearm capsules enabled — zero clipping |

| Catwalk Walk Loop & 2-Bone Leg IK (M2.4) | CBBE 3BA Damped Soft-Body Inertial Springs (M2.4) |
| :---: | :---: |
| ![Catwalk Walk Loop with Leg IK and SMP](Documentation/Showcase/char_m24_walk_cycle.jpg) | ![3BA Soft-Body 5x Inertial Delta Heatmap](Documentation/Showcase/char_m24_softbody_heatmap.jpg) |
| **6-Phase `CatwalkWalk` Gait + Dual High-Heel Modes**<br>Analytical 2-bone Leg IK floor pinning, figure-8 pelvis sway, idle weight-shift & gaze drift, zero-readback GPU Groom scalp tracking & anti-penetration skirt drape | **3BA Progressive Chest Chain + Glute/Belly Inertial Springs (5× Delta Heatmap)**<br>Auto-detects `L/R Breast01..03`, `NPC L/R Butt`, and `NPC Belly`, locked 100% with outfits under strict anatomical bounds & diaphragmatic belly breathing |

---

## Performance Reference (RTX 5070 Ti · 1920×1080)

| Built-In Sample | Rendering Highlights | GPU Time | Equivalent FPS |
| :--- | :--- | ---: | ---: |
| `gpu-driven-ancient-rift-valley-4x4-daylight` | 4×4 km PCG terrain streaming + VSM + volumetric clouds & shadows | `6.36 ms` | `157 fps` |
| `sponza-gi-realtime` | Visibility Buffer + Lumen-style real-time GI + VSM | `9.20 ms` | `109 fps` |
| `groom-hair-library` | 6-archetype Chiang hair library (23,040 strands / 253K segments) | `9.62 ms` | `104 fps` |
| `pathtracing-sample-dlss-rr` | `ABeautifulGame` OpenPBR path tracing + DLSS-RR | `10.26 ms` | `97 fps` |
| `groom-realtime-strands-dlss` | 15K Groom 16.8M PPLL + SkinSSS + DLSS-DLAA | `11.45 ms` | `87 fps` |
| `shell-fur-vsm-lumen-lookdev` | Task/Mesh Shell-Fur + World VSM + Lumen GI | `12.86 ms` | `78 fps` |
| `lookdev-cloth-library` | OpenPBR 8-fabric cloth LookDev showcase | `15.29 ms` | `65 fps` |
| `groom-realtime-strands-lumen-dlss` | **Flagship**: Lumen bidirectional GI + SkinSSS + 16.8M PPLL + DLSS-DLAA | `16.34 ms` | `61 fps` |
| `groom-pathtracing-lss-dlss-rr` | Dynamic hardware LSS BLAS refit + 6-bounce path tracing + DLSS-RR | `44.71 ms` | `22 fps` |

---

## Architecture & Feature Overview

| Subsystem | Capabilities |
| :--- | :--- |
| **Editor & Tooling** | SDL3 + Dear ImGui (docking) + ImNodes; Viewport, Scene Browser, Inspector, Material Graph, standalone RenderGraph Editor, **Character Rig Panel**, Profiler, NVML Monitor, Console, and `metallicctl` remote debug protocol |
| **RenderGraph & Shaders** | `.metallic_graph.json` declarative graph assets, pass reflection, active-subgraph culling, topological sorting, automatic synchronization barriers, Bindless Descriptor Heap binding; SPIR-V 1.6 (Vulkan 1.4 target), **ShaderCacheV3** disk+memory cache & background Slang hot reload |
| **RHI & Vulkan 1.4 Backend** | RAII device/resource abstraction; Volk, VMA (64-bit `VkBufferUsageFlags2` / Maintenance5), Dynamic Rendering, Synchronization2, Buffer Device Address, `VK_EXT_descriptor_heap`, `VK_EXT_shader_object`, `VK_KHR_device_address_commands`, `VK_KHR_unified_image_layouts`, `VK_EXT_device_generated_commands`, Timeline Semaphores, dedicated async compute/copy queues, and versioned Pipeline Cache |
| **GPU-Driven & Streaming** | glTF/GLB & OpenUSD import; offline meshlet/LOD/cluster cooking (`MeshletStreamAsset`) with asynchronous runtime page residency; two-phase HZB culling, Visibility Buffer, material binning, Mesh Shader draw, dynamic CLAS/PTLAS/BLAS & recursive GPU tessellation |
| **Real-Time GI, Shadows & Sky** | Physical lighting units (lux/cd), Cluster Light Grid, Auto Exposure & ACES2 tonemapping; Lumen-style GI (Mesh Cards Surface Cache, Mesh & Global Distance Fields, Radiance Cache, ScreenTrace, ShortRangeAO), Virtual Shadow Maps (VSM), physical atmosphere, volumetric fog & dynamic clouds |
| **Hair, Fur & Subsurface** | `GroomSubsystem` (`.mgrm` v2), zero-copy Task+Mesh+PPLL strands, DOM self-shadows & Zinke Dual-Scattering, XPBD strand sim + 7-primitive anatomical colliders, dynamic hardware LSS RT; **Separable Burley SkinSSS** (hairline bleed, backlit transmission, wet cornea); Deferred Stochastic & Alpha-Blended **Shell-Fur** |
| **Character Rigging & Physics** | `CharacterRigSubsystem`: in-place GPU DQS/LBS write to resident `streamPages` + incremental CLAS refit + per-vertex motion vectors; single-pass sparse position & finite-difference normal morphs (`.mcmorph.bin`); analytical 2-bone Leg IK, dual high-heel modes, idle sway/gaze & `CatwalkWalk`; custom SMP cloth/vine XPBD with 13 morph-coupled colliders & CBBE 3BA damped soft-body springs |
| **Path Tracing, Denoising & AA** | Unified OpenPBR surface closure, SHaRC radiance cache, RTXDI / ReSTIR DI, NRD denoising; NVIDIA Streamline **DLSS-SR / DLAA / DLSS-RR / DLSS-NR** & Reflex low latency |
| **Profiling & Diagnostics** | Tracy CPU/GPU timelines, NVTX markers, one-click Nsight Graphics Capture + Replay GPU Trace, and Nsight Aftermath GPU crash dumps |

---

## Requirements

- **OS & Compiler**: Windows x64 + Visual Studio MSVC (run builds in an x64 Developer PowerShell)
- **GPU & Graphics API**: **Vulkan 1.4** GPU & driver supporting `VK_EXT_shader_object`, `VK_KHR_device_address_commands`, and `VK_EXT_descriptor_heap` (NVIDIA RTX GPU required for hardware ray tracing, CLAS, LSS, and DLSS features)
- **Build Tools**: CMake ≥ 3.27, Ninja, Git (with submodules)
- **Shader Compiler**: Slang (bundled under `External/slang`, or specify `-DSLANG_ROOT=<path>`)

---

## Quick Start

### 1. Clone Repository & Submodules

```powershell
git clone --recurse-submodules <repo-url>
cd Metallic
# If already cloned without submodules:
git submodule update --init --recursive
```

### 2. Configure & Build

Use the provided CMake Presets (Ninja + `/Z7` embedded debug info + optional `sccache`):

```powershell
# Fast development build (glTF + DLSS + SHaRC)
cmake --preset metallic-dev
cmake --build --preset metallic-dev

# Optimized build with debug symbols (recommended for Showcases & Nsight Graphics Capture)
cmake --preset metallic-relwithdebinfo
cmake --build --preset metallic-relwithdebinfo
```

Full build with OpenUSD, NRD, and test suites (build reusable prebuilt dependencies once first):

```powershell
cmake --preset metallic-deps-debug
cmake --build --preset metallic-deps-debug
cmake --preset metallic-full
cmake --build --preset metallic-full
```

### 3. Run Editor & Built-In Showcases

The helper script `./scripts/RunMetallic.ps1` automatically initializes the x64 MSVC environment and incrementally builds the target:

```powershell
# Launch main editor (defaults to Sponza real-time GI / physical atmosphere)
.\scripts\RunMetallic.ps1 -Target Metallic -Preset metallic-relwithdebinfo

# Launch flagship Groom Hair + SkinSSS + Lumen GI + DLSS-DLAA portrait
.\scripts\RunMetallic.ps1 -Target LookDev -Preset metallic-relwithdebinfo -ProgramArguments @('--sample', 'groom-realtime-strands-lumen-dlss')

# Launch 6-archetype Chiang Hair Material Library
.\scripts\RunMetallic.ps1 -Target LookDev -Preset metallic-relwithdebinfo -ProgramArguments @('--sample', 'groom-hair-library')

# Advanced short fur on an orange tabby and a circular Bogu shelf
python Tools/FetchOrangeTabby.py
.\scripts\RunMetallic.ps1 -Target LookDev -Preset metallic-relwithdebinfo -ProgramArguments @('--sample', 'groom-orange-tabby')

# Launch Sponza real-time GI vs Path Tracing split comparison
.\scripts\RunMetallic.ps1 -Target LookDev -Preset metallic-relwithdebinfo -ProgramArguments @('--sample', 'sponza-gi-compare')

# Launch ABeautifulGame OpenPBR Path Tracing + DLSS-RR
.\scripts\RunMetallic.ps1 -Target LookDev -Preset metallic-relwithdebinfo -ProgramArguments @('--sample', 'pathtracing-sample-dlss-rr')

# Launch Shell-Fur World VSM + Lumen GI LookDev
.\scripts\RunMetallic.ps1 -Target LookDev -Preset metallic-relwithdebinfo -ProgramArguments @('--sample', 'shell-fur-vsm-lumen-lookdev')

# Launch 4x4 km Ancient Rift Valley PCG Canyon + Moving Clouds (tune wind in Runtime Settings -> CloudView)
.\scripts\RunMetallic.ps1 -Target MetallicPCGWorld -Preset metallic-relwithdebinfo -ExecutablePath 'Source/LookDev.exe' -ProgramArguments @('--sample', 'gpu-driven-ancient-rift-valley-4x4-daylight')
```

The [Orange Tabby guide](Asset/Characters/OrangeTabby/README.md) covers five Bogu shelf views, a neutral studio and fur comparisons. The [GitHub release](https://github.com/af8a2a/metallic/releases/tag/orange-tabby-v2) includes runtime assets and the editable Blender project.

Headless 1080p showcase capture and built-in sample discovery:

```powershell
# List all built-in sample IDs
.\build-relwithdebinfo\Source\LookDev.exe --list-samples

# Render any built-in sample headless at borderless 1920x1080 to PPM
.\build-relwithdebinfo\Source\LookDev.exe --sample sponza-gi-realtime --frames 48 --capture out.ppm

# Run Groom flagship real-time vs hardware LSS path-tracing benchmark
.\build-relwithdebinfo\Source\MetallicGroomSample.exe --compare-flagship Captures\GroomFlagship
```

#### Save and recover LookDev documents

- Click a scene panel, the material graph, the SDK text editor or the render graph. `Ctrl+S` saves that document. `Ctrl+Z` undoes one edit and `Ctrl+Y` or `Ctrl+Shift+Z` redoes it. The File and Edit menus show the target. Ordinary text fields keep their own undo.
- Applying a material graph changes the scene. Use `Edit → Undo Scene Edit` to revert the entire batch. Compiling or previewing a graph leaves its unsaved changes intact.
- Viewport resolution changes belong to the render graph, even while its editor is closed. Focus the Render Graph Editor and press `Ctrl+Z` to restore the previous resolution without moving the camera.
- `Ctrl+Shift+S` saves all modified documents. The prompt before switching files, closing a window or quitting lists affected documents. Discard leaves items marked `stays open` untouched. Cancelling a save keeps completed saves and leaves the remaining documents open.
- After about two idle seconds, automatic drafts go to `.metallic-local/drafts/`. Saving or undoing back to the saved state removes the current automatic draft. `Keep Drafts` writes the latest edits before closing. Use `File → Recover Drafts...` to reopen a draft as an unsaved copy in `.metallic-local/recovered/`. The editor numbers copies when filenames collide. The recovery list shows the newest drafts first. You can delete old drafts after verifying your copies.

#### Record MP4 or GIF offline

`LookDev --record` renders the sample preview in one process, preserving frame history. The clip excludes desktop windows, editor UI and audio. Use FFmpeg with `libx264` for MP4 or `palettegen` and `paletteuse` for GIF. Put it on PATH or pass `--ffmpeg <executable>`. With `imageio-ffmpeg` installed, run `python -c "import imageio_ffmpeg as f; print(f.get_ffmpeg_exe())"` to find its executable.

```powershell
$lookdev = '.\build-relwithdebinfo\Source\LookDev.exe'
$shot = @('--sample', 'lookdev-substance-library', '--render-path', 'deferred',
          '--camera', '-4,4.3,14.2,0,3.4,0,35', '--orbit-degrees', '31.46')
& $lookdev @shot --record .cache\materials.mp4 --width 1280 --height 720 --warmup 32 --fps 30 --frames 90
& $lookdev @shot --record .cache\materials.gif --width 640 --height 360 --warmup 32 --fps 20 --frames 60
```

- Choose either `--record` or `--capture`. Recording defaults to 32 warmup frames followed by three seconds of output. For recordings, `--frames` counts encoded frames only. For stills it counts all renders. Use `--warmup 0` to include startup.
- MP4 defaults to 30 fps and requires even dimensions. Looping GIF defaults to 20 fps. GIF rounds timestamps to 10 ms increments, so 10, 20 or 25 fps work well.
- The camera stays fixed by default. Signed `--orbit-degrees` rotates around the `--camera` target on the world Y axis, excluding the duplicate endpoint for a full turn. Camera movement, environment time and auto exposure use the specified frame rate. Other simulations retain their own clocks. Readback and encoding affect wall time, so use separate runs to measure performance.
- Supply a new filename. LookDev creates parent directories and preserves existing files. Success returns exit code 0 and logs a JSON line with `event` set to `LookDevRecord`, the file, sample, camera, dimensions, frame count and fps. Errors return a nonzero exit code.

Run `python tests/editor/RunLookDevRecordSmoke.py --executable $lookdev --ffmpeg <path>` to check still capture and decode both recording formats.

#### Agent debugging and review

Append `--debug-bundle <new-directory>` to a recording command for per-frame evidence. JSON cases can schedule setting changes, retain a trigger window, read GPU resources and trace selected OpenPBR samples.

```powershell
python -m pip install -r Tools/AgentDebug/requirements.txt
python Tools/MetallicAgent.py run Tools/AgentDebug/Examples/Calibration.json --executable $lookdev --output .cache/calibration
python Tools/MetallicAgent.py report .cache/calibration --output .cache/calibration-view
```

Open `.cache/calibration-view/index.html` to inspect frames and timings. See the [debugging guide](Documentation/AgentDebug.md) and [v1 case schema](Tools/AgentDebug/Case.schema.json) for replay, image and temporal analysis, independent benchmarks, live stepping and read-only MCP access.

Inside the editor, switch between all samples via the top **Built-in Sample** menu, or drag-and-drop `.gltf` / `.glb` / `.usd` scenes and `.metallic_graph.json` pipelines directly into the viewport.

### 4. Run Tests

CPU, scene, task system, and offline tooling regression tests (no optional closed-source SDKs required):

```powershell
cmake --preset metallic-ci
cmake --build --preset metallic-ci
ctest --preset metallic-ci
```

---

## License

Metallic itself is released under the [MIT License](LICENSE). Third-party dependencies under `External/` and bundled shaders/assets under `Shaders/Licenses/` and `Asset/` remain subject to their respective original licenses; review the corresponding license notices prior to redistribution or commercial use. The figures `Documentation/Showcase/char_m2*.jpg` illustrate the runtime character rigging and physics pipeline only; the external character and outfit assets used to render them are not distributed with this repository.

#pragma once

#include "Runtime/Render/GAPI/RHIResult.h"

#include <SDL3/SDL.h>
#include <spdlog/spdlog.h>

#include <filesystem>
#include <span>
#include <string>
#include <vector>

#ifdef _WIN32
#include <Windows.h>
#endif

namespace metallic::lookdev {

struct RecordOptions {
    std::filesystem::path ffmpeg = "ffmpeg";
    uint32_t fps = 0;
    uint32_t warmup = 32;
    double orbitDegrees = 0.0;
    bool gif = false;
};

inline std::string utf8Path(const std::filesystem::path& path)
{
    const auto value = path.u8string();
    return {reinterpret_cast<const char*>(value.data()), value.size()};
}

// One FFmpeg process per take. The input pipe provides backpressure so that a
// slow encoder cannot drop frames or retain an unbounded queue of readbacks.
class FrameRecorder {
public:
    FrameRecorder() = default;
    FrameRecorder(const FrameRecorder&) = delete;
    FrameRecorder& operator=(const FrameRecorder&) = delete;

    ~FrameRecorder()
    {
        if (process_) {
            if (input_) { SDL_CloseIO(input_); }
            SDL_KillProcess(process_, true);
            SDL_WaitProcess(process_, true, nullptr);
            SDL_DestroyProcess(process_);
        }
        if (!staged_.empty()) {
            std::error_code ec;
            std::filesystem::remove(staged_, ec);
            std::filesystem::remove(staged_.parent_path(), ec);
            if (ec) { spdlog::warn("Could not remove recording staging directory: {}", ec.message()); }
        }
    }

    [[nodiscard]] render::Result<> start(const RecordOptions& options, const std::filesystem::path& output,
        uint32_t width, uint32_t height)
    {
        namespace fs = std::filesystem;
        std::error_code ec;
        output_ = fs::absolute(output, ec);
        const bool exists = !ec && fs::exists(output_, ec);
        if (ec || exists) {
            spdlog::error("Cannot record to '{}': {}", utf8Path(output), ec ? ec.message() : "file already exists");
            return render::makeError(render::Error::InvalidArgument);
        }
        // Reserve a private sibling directory. Only publish the file once
        // FFmpeg has written its trailer and exited successfully.
        auto staging = output_;
        staging += ".part";
        fs::create_directories(output_.parent_path(), ec);
        if (ec || !fs::create_directory(staging, ec)) {
            spdlog::error("Cannot stage '{}': {}", utf8Path(staging), ec ? ec.message() : "directory already exists");
            return render::makeError(render::Error::Failure);
        }
        staged_ = staging / (options.gif ? "clip.gif" : "clip.mp4");
        std::vector<std::string> args{utf8Path(options.ffmpeg), "-hide_banner", "-loglevel", "error",
            "-nostdin", "-n", "-xerror", "-f", "rawvideo", "-pixel_format", "rgba",
            "-video_size", std::to_string(width) + "x" + std::to_string(height),
            "-framerate", std::to_string(options.fps), "-i", "pipe:0", "-an", "-fps_mode", "passthrough"};
        if (options.gif) {
            // Per-frame palettes avoid buffering the entire clip for a global palette.
            args.insert(args.end(), {"-vf", "format=rgb24,split[a][b];[a]palettegen=stats_mode=single[p];"
                "[b][p]paletteuse=new=1:dither=bayer", "-loop", "0"});
        } else {
            args.insert(args.end(), {"-vf", "scale=out_color_matrix=bt709,format=yuv420p",
                "-c:v", "libx264", "-crf", "16", "-colorspace", "bt709", "-color_primaries", "bt709",
                "-color_trc", "iec61966-2-1", "-movflags", "+faststart"});
        }
        args.push_back(utf8Path(staged_));
        std::vector<const char*> argv;
        for (const auto& arg : args) { argv.push_back(arg.c_str()); }
        argv.push_back(nullptr);
        // Pipe only stdin. Keep diagnostics attached to the launching CLI and
        // never leave a child output pipe waiting for a reader.
        const auto props = SDL_CreateProperties();
        if (props && SDL_SetPointerProperty(props, SDL_PROP_PROCESS_CREATE_ARGS_POINTER, argv.data()) &&
            SDL_SetNumberProperty(props, SDL_PROP_PROCESS_CREATE_STDIN_NUMBER, SDL_PROCESS_STDIO_APP)) {
            process_ = SDL_CreateProcessWithProperties(props);
        }
        if (props) { SDL_DestroyProperties(props); }
        if (!process_) {
            spdlog::error("Cannot start FFmpeg '{}': {}. Set --ffmpeg to the executable path.", args.front(), SDL_GetError());
            return render::makeError(render::Error::Failure);
        }
        input_ = SDL_GetProcessInput(process_);
        if (!input_) {
            spdlog::error("Cannot open FFmpeg input: {}", SDL_GetError());
            return render::makeError(render::Error::Failure);
        }
#ifdef _WIN32
        // SDL creates a nonblocking pipe. Blocking writes let the OS transfer
        // multi-megabyte frames without polling for every pipe-sized chunk.
        const auto handle = SDL_GetPointerProperty(SDL_GetIOProperties(input_), SDL_PROP_IOSTREAM_WINDOWS_HANDLE_POINTER, nullptr);
        DWORD mode = PIPE_WAIT;
        if (!handle) {
            spdlog::error("Cannot access FFmpeg input handle: {}", SDL_GetError());
            return render::makeError(render::Error::Failure);
        }
        if (!SetNamedPipeHandleState(handle, &mode, nullptr, nullptr)) {
            spdlog::error("Cannot configure FFmpeg input pipe (Win32 error {})", GetLastError());
            return render::makeError(render::Error::Failure);
        }
#endif
        return {};
    }

    [[nodiscard]] render::Result<> write(std::span<const uint32_t> pixels)
    {
        auto bytes = std::as_bytes(pixels);
        while (!bytes.empty()) {
            const size_t written = SDL_WriteIO(input_, bytes.data(), bytes.size());
            if (written) {
                bytes = bytes.subspan(written);
            } else if (SDL_GetIOStatus(input_) == SDL_IO_STATUS_NOT_READY) {
                SDL_Delay(1);
            } else {
                spdlog::error("FFmpeg input failed: {}", SDL_GetError());
                return render::makeError(render::Error::Failure);
            }
        }
        return {};
    }

    [[nodiscard]] render::Result<> finish()
    {
        const bool closed = SDL_CloseIO(input_);
        input_ = nullptr;
        int exitCode = 0;
        if (!closed || !SDL_WaitProcess(process_, true, &exitCode)) {
            spdlog::error("Failed to finalize FFmpeg: {}", SDL_GetError());
            return render::makeError(render::Error::Failure);
        }
        SDL_DestroyProcess(process_);
        process_ = nullptr;
        if (exitCode != 0) {
            spdlog::error("FFmpeg exited with code {}", exitCode);
            return render::makeError(render::Error::Failure);
        }
        std::error_code ec;
        if (std::filesystem::file_size(staged_, ec) == 0 || ec) {
            spdlog::error("FFmpeg did not produce a nonempty recording: {}", utf8Path(staged_));
            return render::makeError(render::Error::Failure);
        }
        // A second writer may have created the target during rendering.
        // rename() would silently replace that file.
#ifdef _WIN32
        if (!MoveFileW(staged_.c_str(), output_.c_str())) {
            ec = std::error_code(static_cast<int>(GetLastError()), std::system_category());
        }
#else
        std::filesystem::create_hard_link(staged_, output_, ec);
#endif
        if (ec) {
            spdlog::error("Cannot publish '{}': {}", utf8Path(output_), ec.message());
            return render::makeError(render::Error::Failure);
        }
        return {};
    }

private:
    SDL_Process* process_ = nullptr;
    SDL_IOStream* input_ = nullptr;
    std::filesystem::path output_;
    std::filesystem::path staged_;
};

} // namespace metallic::lookdev

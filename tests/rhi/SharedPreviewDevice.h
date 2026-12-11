#pragma once

#include "Runtime/Render/GAPI/RHI.h"
#include "Runtime/Render/RenderGraph/RenderGraphExecutor.h"

namespace metallic::tests {

// Acquire a process-wide shared Preview Device owned by RHITestEnvironment,
// keyed by capability tier. Returns nullptr when process-wide sharing is
// inactive (e.g. isolated --tb-child runs) or when the request requires a
// dedicated device (Streamline, or an active custom ValidationSink).
render::Result<render::Device*> acquireSharedPreviewDevice(
    bool enableValidation = false,
    bool enableRayQuery = false,
    bool enableAftermath = true,
    bool enableSynchronizationValidation = false,
    render::ValidationSink validationSink = {},
    bool enableStreamline = false);

// Acquire a process-wide shared Test Device owned by RHITestEnvironment, keyed
// by the full capability/policy fields of DeviceDesc. Returns nullptr when
// process-wide sharing is inactive or when the request requires a dedicated
// device (Streamline, active custom ValidationSink, disabled ShaderObject,
// custom MemoryBudgetPolicy, or custom backendExtensions).
render::Result<render::Device*> acquireSharedTestDevice(const render::DeviceDesc& desc);

// Initialize a RenderGraphPreviewRenderer from the process-wide shared Preview
// Device pool when eligible, falling back to preview.initialize(...) otherwise.
inline render::Result<> initializeSharedPreview(
    render::RenderGraphPreviewRenderer& preview,
    bool enableValidation = false,
    bool enableRayQuery = false,
    bool enableAftermath = true,
    bool enableSynchronizationValidation = false,
    render::ValidationSink validationSink = {},
    bool enableStreamline = false)
{
    auto shared = acquireSharedPreviewDevice(
        enableValidation,
        enableRayQuery,
        enableAftermath,
        enableSynchronizationValidation,
        validationSink,
        enableStreamline);
    if (!shared) {
        return std::unexpected(shared.error());
    }
    if (*shared != nullptr) {
        return preview.initializeWithDevice(**shared, enableStreamline);
    }
    return preview.initialize(
        enableValidation,
        enableRayQuery,
        enableAftermath,
        enableSynchronizationValidation,
        validationSink,
        enableStreamline);
}

} // namespace metallic::tests

#pragma once

#include "FrameWarper.h"
#include "MathUtils.h"
#include "PathSolver.h"

#include <cstdint>
#include <string>

namespace lfstab {

// Zero-copy OpenFX OpenGL 3.3+ GPU warper (NVIDIA, AMD Mesa, Intel Mesa).
// Runs directly on the host's bound FBO and source GL texture with zero PCIe copies.
class GpuWarperGL {
public:
    GpuWarperGL() = default;
    ~GpuWarperGL();

    GpuWarperGL(const GpuWarperGL&) = delete;
    GpuWarperGL& operator=(const GpuWarperGL&) = delete;

    // Called from kOfxActionOpenGLContextAttached (or lazily on first GL render)
    bool initContext();

    // Called from kOfxActionOpenGLContextDetached / destructor
    void releaseContext();

    // Render srcTexId (GL_TEXTURE_2D or GL_TEXTURE_RECTANGLE) into currently bound host FBO
    bool renderTexture(uint32_t srcTexId,
                       uint32_t srcTexTarget,
                       int srcWidth,
                       int srcHeight,
                       int dstWidth,
                       int dstHeight,
                       const SolvedFrame& solved,
                       const WarpRenderOptions& opts);

    std::string rendererName() const { return rendererName_; }
    bool isReady() const { return ready_; }

private:
    bool compileProgram(bool isRect, uint32_t& outProg);

    bool ready_{false};
    uint32_t vao_{0};
    uint32_t prog2D_{0};
    uint32_t progRect_{0};
    std::string rendererName_;
};

} // namespace lfstab

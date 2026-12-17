#include "GpuWarperGL.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#ifdef __linux__
#include <dlfcn.h>
#include <GL/gl.h>
#include <GL/glext.h>
#include <GL/glx.h>
#endif

namespace lfstab {

#ifdef __linux__

namespace {

// Dynamically resolved OpenGL 3.3+ function pointers (zero GLEW dependency)
struct GLProcs {
    bool loaded{false};
    bool ok{false};

    PFNGLCREATESHADERPROC           CreateShader{nullptr};
    PFNGLSHADERSOURCEPROC           ShaderSource{nullptr};
    PFNGLCOMPILESHADERPROC          CompileShader{nullptr};
    PFNGLGETSHADERIVPROC            GetShaderiv{nullptr};
    PFNGLDELETESHADERPROC           DeleteShader{nullptr};
    PFNGLCREATEPROGRAMPROC          CreateProgram{nullptr};
    PFNGLATTACHSHADERPROC           AttachShader{nullptr};
    PFNGLLINKPROGRAMPROC            LinkProgram{nullptr};
    PFNGLGETPROGRAMIVPROC           GetProgramiv{nullptr};
    PFNGLUSEPROGRAMPROC             UseProgram{nullptr};
    PFNGLDELETEPROGRAMPROC          DeleteProgram{nullptr};
    PFNGLGETUNIFORMLOCATIONPROC     GetUniformLocation{nullptr};
    PFNGLUNIFORM1IPROC              Uniform1i{nullptr};
    PFNGLUNIFORM1FPROC              Uniform1f{nullptr};
    PFNGLUNIFORM2IPROC              Uniform2i{nullptr};
    PFNGLUNIFORMMATRIX3FVPROC       UniformMatrix3fv{nullptr};
    PFNGLGENVERTEXARRAYSPROC        GenVertexArrays{nullptr};
    PFNGLBINDVERTEXARRAYPROC        BindVertexArray{nullptr};
    PFNGLDELETEVERTEXARRAYSPROC     DeleteVertexArrays{nullptr};
    PFNGLACTIVETEXTUREPROC          ActiveTexture{nullptr};

    static void* getProc(const char* name) {
        using GlxGetProcFn = void (*(*)(const GLubyte*))();
        static GlxGetProcFn glxGetProc = nullptr;
        static bool checkedGlx = false;
        if (!checkedGlx) {
            checkedGlx = true;
            glxGetProc = reinterpret_cast<GlxGetProcFn>(dlsym(RTLD_DEFAULT, "glXGetProcAddressARB"));
            if (!glxGetProc) {
                glxGetProc = reinterpret_cast<GlxGetProcFn>(dlsym(RTLD_DEFAULT, "glXGetProcAddress"));
            }
        }
        if (glxGetProc) {
            void* p = reinterpret_cast<void*>(glxGetProc(reinterpret_cast<const GLubyte*>(name)));
            if (p) return p;
        }
        return dlsym(RTLD_DEFAULT, name);
    }

    bool load() {
        if (loaded) return ok;
        loaded = true;
        CreateShader       = reinterpret_cast<PFNGLCREATESHADERPROC>(getProc("glCreateShader"));
        ShaderSource       = reinterpret_cast<PFNGLSHADERSOURCEPROC>(getProc("glShaderSource"));
        CompileShader      = reinterpret_cast<PFNGLCOMPILESHADERPROC>(getProc("glCompileShader"));
        GetShaderiv        = reinterpret_cast<PFNGLGETSHADERIVPROC>(getProc("glGetShaderiv"));
        DeleteShader       = reinterpret_cast<PFNGLDELETESHADERPROC>(getProc("glDeleteShader"));
        CreateProgram      = reinterpret_cast<PFNGLCREATEPROGRAMPROC>(getProc("glCreateProgram"));
        AttachShader       = reinterpret_cast<PFNGLATTACHSHADERPROC>(getProc("glAttachShader"));
        LinkProgram        = reinterpret_cast<PFNGLLINKPROGRAMPROC>(getProc("glLinkProgram"));
        GetProgramiv       = reinterpret_cast<PFNGLGETPROGRAMIVPROC>(getProc("glGetProgramiv"));
        UseProgram         = reinterpret_cast<PFNGLUSEPROGRAMPROC>(getProc("glUseProgram"));
        DeleteProgram      = reinterpret_cast<PFNGLDELETEPROGRAMPROC>(getProc("glDeleteProgram"));
        GetUniformLocation = reinterpret_cast<PFNGLGETUNIFORMLOCATIONPROC>(getProc("glGetUniformLocation"));
        Uniform1i          = reinterpret_cast<PFNGLUNIFORM1IPROC>(getProc("glUniform1i"));
        Uniform1f          = reinterpret_cast<PFNGLUNIFORM1FPROC>(getProc("glUniform1f"));
        Uniform2i          = reinterpret_cast<PFNGLUNIFORM2IPROC>(getProc("glUniform2i"));
        UniformMatrix3fv   = reinterpret_cast<PFNGLUNIFORMMATRIX3FVPROC>(getProc("glUniformMatrix3fv"));
        GenVertexArrays    = reinterpret_cast<PFNGLGENVERTEXARRAYSPROC>(getProc("glGenVertexArrays"));
        BindVertexArray    = reinterpret_cast<PFNGLBINDVERTEXARRAYPROC>(getProc("glBindVertexArray"));
        DeleteVertexArrays = reinterpret_cast<PFNGLDELETEVERTEXARRAYSPROC>(getProc("glDeleteVertexArrays"));
        ActiveTexture      = reinterpret_cast<PFNGLACTIVETEXTUREPROC>(getProc("glActiveTexture"));

        ok = CreateShader && ShaderSource && CompileShader && GetShaderiv && DeleteShader &&
             CreateProgram && AttachShader && LinkProgram && GetProgramiv && UseProgram &&
             DeleteProgram && GetUniformLocation && Uniform1i && Uniform1f && Uniform2i &&
             UniformMatrix3fv && GenVertexArrays && BindVertexArray && DeleteVertexArrays &&
             ActiveTexture;
        return ok;
    }
};

static GLProcs gGL;

// Fullscreen triangle vertex shader (no VBO needed in OpenGL 3.3 Core)
constexpr const char* kVertSrc = R"GLSL(
#version 330 core
void main() {
    vec2 pos = vec2((gl_VertexID == 1) ? 3.0 : -1.0,
                    (gl_VertexID == 2) ? 3.0 : -1.0);
    gl_Position = vec4(pos, 0.0, 1.0);
}
)GLSL";

// Exact Lanczos-4 / Bicubic Catmull-Rom / Bilinear homography fragment shader using texelFetch
constexpr const char* kFragBody = R"GLSL(
uniform SAMPLER_TYPE uSrcTex;
uniform ivec2 uSrcSize;
uniform ivec2 uDstSize;
uniform mat3 uInvH;
uniform int uQuality;    // 0 = Lanczos4, 1 = Bicubic, 2 = Bilinear
uniform int uEdgeFill;   // 0 = Black, 1 = Reflect, 2 = Replicate
uniform float uSplitWipe;
uniform int uShowGuides;
uniform float uAppliedZoom;
uniform int uClamped;

out vec4 fragColor;

const float PI = 3.14159265358979323846;

int reflectCoord(int p, int len) {
    if (len <= 1) return 0;
    int period = 2 * (len - 1);
    p = abs(p) % period;
    return (p >= len) ? (period - p) : p;
}

vec4 fetchPixel(int x, int y) {
    if (x < 0 || x >= uSrcSize.x || y < 0 || y >= uSrcSize.y) {
        if (uEdgeFill == 0) {
            return vec4(0.0, 0.0, 0.0, 1.0);
        } else if (uEdgeFill == 1) {
            x = reflectCoord(x, uSrcSize.x);
            y = reflectCoord(y, uSrcSize.y);
        } else {
            x = clamp(x, 0, uSrcSize.x - 1);
            y = clamp(y, 0, uSrcSize.y - 1);
        }
    }
    return FETCH_EXPR(uSrcTex, ivec2(x, y));
}

float lanczos4Weight(float x) {
    float ax = abs(x);
    if (ax < 1e-5) return 1.0;
    if (ax >= 4.0) return 0.0;
    float pix = PI * ax;
    return (sin(pix) / pix) * (sin(pix * 0.25) / (pix * 0.25));
}

float cubicWeight(float x) {
    float ax = abs(x);
    if (ax < 1.0) {
        return (1.25 * ax - 2.25) * ax * ax + 1.0; // OpenCV Catmull-Rom (a = -0.75)
    } else if (ax < 2.0) {
        return ((-0.75 * ax + 3.75) * ax - 6.0) * ax + 3.0;
    }
    return 0.0;
}

vec4 sampleLanczos4(vec2 p) {
    int ix = int(floor(p.x));
    int iy = int(floor(p.y));
    float fx = p.x - float(ix);
    float fy = p.y - float(iy);

    float wx[8];
    float wy[8];
    float sumX = 0.0;
    float sumY = 0.0;
    for (int i = 0; i < 8; ++i) {
        float d = float(i - 3);
        wx[i] = lanczos4Weight(d - fx);
        wy[i] = lanczos4Weight(d - fy);
        sumX += wx[i];
        sumY += wy[i];
    }
    float invX = 1.0 / max(sumX, 1e-6);
    float invY = 1.0 / max(sumY, 1e-6);
    for (int i = 0; i < 8; ++i) {
        wx[i] *= invX;
        wy[i] *= invY;
    }

    vec4 acc = vec4(0.0);
    for (int j = 0; j < 8; ++j) {
        vec4 rowAcc = vec4(0.0);
        int sy = iy + j - 3;
        for (int i = 0; i < 8; ++i) {
            rowAcc += fetchPixel(ix + i - 3, sy) * wx[i];
        }
        acc += rowAcc * wy[j];
    }
    return acc;
}

vec4 sampleBicubic(vec2 p) {
    int ix = int(floor(p.x));
    int iy = int(floor(p.y));
    float fx = p.x - float(ix);
    float fy = p.y - float(iy);

    float wx[4];
    float wy[4];
    float sumX = 0.0;
    float sumY = 0.0;
    for (int i = 0; i < 4; ++i) {
        float d = float(i - 1);
        wx[i] = cubicWeight(d - fx);
        wy[i] = cubicWeight(d - fy);
        sumX += wx[i];
        sumY += wy[i];
    }
    float invX = 1.0 / max(sumX, 1e-6);
    float invY = 1.0 / max(sumY, 1e-6);
    for (int i = 0; i < 4; ++i) {
        wx[i] *= invX;
        wy[i] *= invY;
    }

    vec4 acc = vec4(0.0);
    for (int j = 0; j < 4; ++j) {
        vec4 rowAcc = vec4(0.0);
        int sy = iy + j - 1;
        for (int i = 0; i < 4; ++i) {
            rowAcc += fetchPixel(ix + i - 1, sy) * wx[i];
        }
        acc += rowAcc * wy[j];
    }
    return acc;
}

vec4 sampleBilinear(vec2 p) {
    int ix = int(floor(p.x));
    int iy = int(floor(p.y));
    float fx = p.x - float(ix);
    float fy = p.y - float(iy);

    vec4 c00 = fetchPixel(ix, iy);
    vec4 c10 = fetchPixel(ix + 1, iy);
    vec4 c01 = fetchPixel(ix, iy + 1);
    vec4 c11 = fetchPixel(ix + 1, iy + 1);
    return mix(mix(c00, c10, fx), mix(c01, c11, fx), fy);
}

void main() {
    vec2 outPx = gl_FragCoord.xy - vec2(0.5);
    int ox = int(outPx.x);
    int oy = int(outPx.y);

    // Split comparison wipe (Left = Stabilized, Right = Original)
    if (uSplitWipe < 0.999) {
        int splitX = int(round(uSplitWipe * float(uDstSize.x)));
        int barW = max(2, uDstSize.x / 960);
        if (abs(ox - splitX) <= barW / 2) {
            fragColor = vec4(1.0, 1.0, 1.0, 1.0);
            return;
        }
        if (ox > splitX) {
            int sx = (uSrcSize.x == uDstSize.x) ? ox : int(round(float(ox) * (float(uSrcSize.x) / float(uDstSize.x))));
            int sy = (uSrcSize.y == uDstSize.y) ? oy : int(round(float(oy) * (float(uSrcSize.y) / float(uDstSize.y))));
            fragColor = fetchPixel(sx, sy);
            return;
        }
    }

    vec3 sp = uInvH * vec3(outPx, 1.0);
    vec2 srcPx = sp.xy / max(sp.z, 1e-6);

    vec4 col;
    if (uQuality == 0) {
        col = sampleLanczos4(srcPx);
    } else if (uQuality == 1) {
        col = sampleBicubic(srcPx);
    } else {
        col = sampleBilinear(srcPx);
    }

    // Preserve HDR highlights (> 1.0), prevent negative ringing below 0, clamp alpha [0, 1]
    col.rgb = max(col.rgb, vec3(0.0));
    col.a = clamp(col.a, 0.0, 1.0);

    // Optional lightweight safe-frame crop & crosshair guides on GPU
    if (uShowGuides != 0) {
        int thick = max(1, uDstSize.x / 960);
        vec3 guideCol = (uClamped != 0) ? vec3(1.0, 0.78, 0.15) : vec3(0.15, 0.95, 0.35);
        int cx = uDstSize.x / 2;
        int cy = uDstSize.y / 2;
        int arm = max(8, uDstSize.x / 80);
        if ((abs(ox - cx) <= arm && abs(oy - cy) < thick) ||
            (abs(oy - cy) <= arm && abs(ox - cx) < thick)) {
            col.rgb = guideCol;
        }
        if (uAppliedZoom > 1.001) {
            int mx = int(round(float(uDstSize.x) * 0.5 * (1.0 - 1.0 / uAppliedZoom)));
            int my = int(round(float(uDstSize.y) * 0.5 * (1.0 - 1.0 / uAppliedZoom)));
            bool onH = (ox >= mx && ox <= uDstSize.x - mx) &&
                       (abs(oy - my) < thick || abs(oy - (uDstSize.y - my)) < thick);
            bool onV = (oy >= my && oy <= uDstSize.y - my) &&
                       (abs(ox - mx) < thick || abs(ox - (uDstSize.x - mx)) < thick);
            if (onH || onV) {
                col.rgb = guideCol;
            }
        }
    }

    fragColor = col;
}
)GLSL";

} // namespace

#endif // __linux__

GpuWarperGL::~GpuWarperGL() {
    // Note: GL resources should be released in releaseContext() while context is current.
    ready_ = false;
    vao_ = 0;
    prog2D_ = 0;
    progRect_ = 0;
}

bool GpuWarperGL::compileProgram(bool isRect, uint32_t& outProg) {
#ifdef __linux__
    if (!gGL.load()) return false;

    std::string fragSrc = "#version 330 core\n";
    if (isRect) {
        fragSrc += "#define SAMPLER_TYPE sampler2DRect\n"
                   "#define FETCH_EXPR(tex, c) texelFetch(tex, c)\n";
    } else {
        fragSrc += "#define SAMPLER_TYPE sampler2D\n"
                   "#define FETCH_EXPR(tex, c) texelFetch(tex, c, 0)\n";
    }
    fragSrc += kFragBody;

    GLuint vs = gGL.CreateShader(GL_VERTEX_SHADER);
    const char* vPtr = kVertSrc;
    gGL.ShaderSource(vs, 1, &vPtr, nullptr);
    gGL.CompileShader(vs);
    GLint ok = 0;
    gGL.GetShaderiv(vs, GL_COMPILE_STATUS, &ok);
    if (!ok) {
        gGL.DeleteShader(vs);
        return false;
    }

    GLuint fs = gGL.CreateShader(GL_FRAGMENT_SHADER);
    const char* fPtr = fragSrc.c_str();
    gGL.ShaderSource(fs, 1, &fPtr, nullptr);
    gGL.CompileShader(fs);
    gGL.GetShaderiv(fs, GL_COMPILE_STATUS, &ok);
    if (!ok) {
        gGL.DeleteShader(vs);
        gGL.DeleteShader(fs);
        return false;
    }

    GLuint prog = gGL.CreateProgram();
    gGL.AttachShader(prog, vs);
    gGL.AttachShader(prog, fs);
    gGL.LinkProgram(prog);
    gGL.GetProgramiv(prog, GL_LINK_STATUS, &ok);
    gGL.DeleteShader(vs);
    gGL.DeleteShader(fs);
    if (!ok) {
        gGL.DeleteProgram(prog);
        return false;
    }

    outProg = static_cast<uint32_t>(prog);
    return true;
#else
    (void)isRect;
    (void)outProg;
    return false;
#endif
}

bool GpuWarperGL::initContext() {
#ifdef __linux__
    if (ready_) return true;
    if (!gGL.load()) return false;

    const GLubyte* rend = glGetString(GL_RENDERER);
    if (rend) {
        rendererName_ = reinterpret_cast<const char*>(rend);
    }

    GLuint vao = 0;
    gGL.GenVertexArrays(1, &vao);
    if (vao == 0) return false;
    vao_ = static_cast<uint32_t>(vao);

    if (!compileProgram(false, prog2D_)) {
        releaseContext();
        return false;
    }
    ready_ = true;
    return true;
#else
    return false;
#endif
}

void GpuWarperGL::releaseContext() {
#ifdef __linux__
    if (gGL.ok) {
        if (prog2D_)   { gGL.DeleteProgram(static_cast<GLuint>(prog2D_)); prog2D_ = 0; }
        if (progRect_) { gGL.DeleteProgram(static_cast<GLuint>(progRect_)); progRect_ = 0; }
        if (vao_)      { GLuint v = static_cast<GLuint>(vao_); gGL.DeleteVertexArrays(1, &v); vao_ = 0; }
    }
#endif
    ready_ = false;
}

bool GpuWarperGL::renderTexture(uint32_t srcTexId,
                                uint32_t srcTexTarget,
                                int srcWidth,
                                int srcHeight,
                                int dstWidth,
                                int dstHeight,
                                const SolvedFrame& solved,
                                const WarpRenderOptions& opts) {
#ifdef __linux__
    if (srcWidth <= 0 || srcHeight <= 0 || dstWidth <= 0 || dstHeight <= 0 || srcTexId == 0) return false;
    if (!ready_ && !initContext()) return false;

    const bool isRect = (srcTexTarget == GL_TEXTURE_RECTANGLE);
    if (isRect && progRect_ == 0) {
        if (!compileProgram(true, progRect_)) return false;
    }
    const GLuint prog = static_cast<GLuint>(isRect ? progRect_ : prog2D_);
    if (prog == 0) return false;

    // OpenGL textures have y=0 at BOTTOM -> conjugate canonical top-down invWarpNorm by FlipY!
    const NormDims srcDims = NormDims::fromSize(srcWidth, srcHeight);
    const NormDims dstDims = NormDims::fromSize(dstWidth, dstHeight);
    const cv::Matx33d H_inv_px = normToPixelHomography(
        flipYHomography(solved.invWarpNorm), srcDims, dstDims);

    // OpenGL mat3 is column-major
    float Hcol[9] = {
        static_cast<float>(H_inv_px(0, 0)), static_cast<float>(H_inv_px(1, 0)), static_cast<float>(H_inv_px(2, 0)),
        static_cast<float>(H_inv_px(0, 1)), static_cast<float>(H_inv_px(1, 1)), static_cast<float>(H_inv_px(2, 1)),
        static_cast<float>(H_inv_px(0, 2)), static_cast<float>(H_inv_px(1, 2)), static_cast<float>(H_inv_px(2, 2))
    };

    // Save all touched OpenGL host state carefully
    GLint prevProg = 0, prevVao = 0, prevActiveTex = 0, prevTex2D = 0, prevTexRect = 0;
    GLint prevViewport[4] = {0, 0, 0, 0};
    glGetIntegerv(GL_CURRENT_PROGRAM, &prevProg);
    glGetIntegerv(GL_VERTEX_ARRAY_BINDING, &prevVao);
    glGetIntegerv(GL_ACTIVE_TEXTURE, &prevActiveTex);
    glGetIntegerv(GL_VIEWPORT, prevViewport);

    const GLboolean prevBlend   = glIsEnabled(GL_BLEND);
    const GLboolean prevDepth   = glIsEnabled(GL_DEPTH_TEST);
    const GLboolean prevCull    = glIsEnabled(GL_CULL_FACE);
    const GLboolean prevScissor = glIsEnabled(GL_SCISSOR_TEST);

    gGL.ActiveTexture(GL_TEXTURE0);
    glGetIntegerv(GL_TEXTURE_BINDING_2D, &prevTex2D);
    glGetIntegerv(GL_TEXTURE_BINDING_RECTANGLE, &prevTexRect);

    glDisable(GL_BLEND);
    glDisable(GL_DEPTH_TEST);
    glDisable(GL_CULL_FACE);
    glDisable(GL_SCISSOR_TEST);
    glViewport(0, 0, dstWidth, dstHeight);

    gGL.UseProgram(prog);
    glBindTexture(static_cast<GLenum>(srcTexTarget), static_cast<GLuint>(srcTexId));

    gGL.Uniform1i(gGL.GetUniformLocation(prog, "uSrcTex"), 0);
    gGL.Uniform2i(gGL.GetUniformLocation(prog, "uSrcSize"), srcWidth, srcHeight);
    gGL.Uniform2i(gGL.GetUniformLocation(prog, "uDstSize"), dstWidth, dstHeight);
    gGL.UniformMatrix3fv(gGL.GetUniformLocation(prog, "uInvH"), 1, GL_FALSE, Hcol);
    gGL.Uniform1i(gGL.GetUniformLocation(prog, "uQuality"), static_cast<int>(opts.quality));
    gGL.Uniform1i(gGL.GetUniformLocation(prog, "uEdgeFill"), static_cast<int>(opts.edgeFill));
    gGL.Uniform1f(gGL.GetUniformLocation(prog, "uSplitWipe"), static_cast<float>(opts.splitWipe));
    gGL.Uniform1i(gGL.GetUniformLocation(prog, "uShowGuides"),
                  (opts.overlayMode != OverlayMode::Off) ? 1 : 0);
    gGL.Uniform1f(gGL.GetUniformLocation(prog, "uAppliedZoom"), static_cast<float>(solved.appliedZoom));
    gGL.Uniform1i(gGL.GetUniformLocation(prog, "uClamped"), (solved.dampingAlpha < 0.99) ? 1 : 0);

    gGL.BindVertexArray(static_cast<GLuint>(vao_));
    glDrawArrays(GL_TRIANGLES, 0, 3);

    // Restore OpenGL host state completely
    gGL.BindVertexArray(static_cast<GLuint>(prevVao));
    gGL.UseProgram(static_cast<GLuint>(prevProg));
    glBindTexture(GL_TEXTURE_2D, static_cast<GLuint>(prevTex2D));
    glBindTexture(GL_TEXTURE_RECTANGLE, static_cast<GLuint>(prevTexRect));
    gGL.ActiveTexture(static_cast<GLenum>(prevActiveTex));
    glViewport(prevViewport[0], prevViewport[1], prevViewport[2], prevViewport[3]);

    if (prevBlend)   glEnable(GL_BLEND);
    if (prevDepth)   glEnable(GL_DEPTH_TEST);
    if (prevCull)    glEnable(GL_CULL_FACE);
    if (prevScissor) glEnable(GL_SCISSOR_TEST);

    return (glGetError() == GL_NO_ERROR);
#else
    (void)srcTexId; (void)srcTexTarget; (void)srcWidth; (void)srcHeight;
    (void)dstWidth; (void)dstHeight; (void)solved; (void)opts;
    return false;
#endif
}

} // namespace lfstab

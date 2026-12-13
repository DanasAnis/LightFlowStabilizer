#include "GpuWarperCuda.h"
#include "warp_frame_ptx.h"

#include <opencv2/core.hpp>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <vector>

#if defined(__linux__)
#include <dlfcn.h>
#elif defined(_WIN32)
#include <windows.h>
#endif

namespace lfstab {

namespace {

// Minimal CUDA Driver API ABI definitions (zero compile-time CUDA Toolkit header requirement!)
using CUresult    = int;
using CUdevice    = int;
using CUcontext   = struct CUctx_st*;
using CUmodule    = struct CUmod_st*;
using CUfunction  = struct CUfunc_st*;
using CUstream    = struct CUstream_st*;
using CUdeviceptr = unsigned long long;

constexpr CUresult CUDA_SUCCESS = 0;
constexpr unsigned int CU_STREAM_NON_BLOCKING = 0x1;

struct CudaWarpParams {
    int32_t srcW;
    int32_t srcH;
    int32_t dstW;
    int32_t dstH;
    int32_t srcStrideBytes;
    int32_t dstStrideBytes;
    int32_t bitDepth;
    int32_t quality;
    int32_t edgeFill;
    int32_t clampNegRgb;
    int32_t yOffset;
    int32_t yCount;
    float   splitWipe;
    float   h00, h01, h02;
    float   h10, h11, h12;
    float   h20, h21, h22;
};

struct CudaDriverApi {
    bool loadAttempted{false};
    bool ok{false};
    void* lib{nullptr};

    CUresult (*cuInit)(unsigned int) = nullptr;
    CUresult (*cuDeviceGetCount)(int*) = nullptr;
    CUresult (*cuDeviceGet)(CUdevice*, int) = nullptr;
    CUresult (*cuDeviceGetName)(char*, int, CUdevice) = nullptr;
    CUresult (*cuDevicePrimaryCtxRetain)(CUcontext*, CUdevice) = nullptr;
    CUresult (*cuDevicePrimaryCtxRelease)(CUdevice) = nullptr;
    CUresult (*cuCtxPushCurrent)(CUcontext) = nullptr;
    CUresult (*cuCtxPopCurrent)(CUcontext*) = nullptr;
    CUresult (*cuCtxGetCurrent)(CUcontext*) = nullptr;
    CUresult (*cuModuleLoadData)(CUmodule*, const void*) = nullptr;
    CUresult (*cuModuleUnload)(CUmodule) = nullptr;
    CUresult (*cuModuleGetFunction)(CUfunction*, CUmodule, const char*) = nullptr;
    CUresult (*cuMemAlloc)(CUdeviceptr*, size_t) = nullptr;
    CUresult (*cuMemFree)(CUdeviceptr) = nullptr;
    CUresult (*cuMemAllocHost)(void**, size_t) = nullptr;
    CUresult (*cuMemFreeHost)(void*) = nullptr;
    CUresult (*cuStreamCreate)(CUstream*, unsigned int) = nullptr;
    CUresult (*cuStreamDestroy)(CUstream) = nullptr;
    CUresult (*cuStreamSynchronize)(CUstream) = nullptr;
    CUresult (*cuMemcpyHtoDAsync)(CUdeviceptr, const void*, size_t, CUstream) = nullptr;
    CUresult (*cuMemcpyDtoHAsync)(void*, CUdeviceptr, size_t, CUstream) = nullptr;
    CUresult (*cuLaunchKernel)(CUfunction,
                               unsigned int, unsigned int, unsigned int,
                               unsigned int, unsigned int, unsigned int,
                               unsigned int, CUstream, void**, void**) = nullptr;

    void* sym(const char* name) {
#if defined(__linux__)
        return dlsym(lib, name);
#elif defined(_WIN32)
        return reinterpret_cast<void*>(GetProcAddress(static_cast<HMODULE>(lib), name));
#else
        (void)name;
        return nullptr;
#endif
    }

    template <typename Fn>
    bool loadSym(const char* name, Fn& out, const char* fallbackName = nullptr) {
        void* p = sym(name);
        if (!p && fallbackName) p = sym(fallbackName);
        out = reinterpret_cast<Fn>(p);
        return out != nullptr;
    }

    bool load() {
        if (loadAttempted) return ok;
        loadAttempted = true;

#if defined(__linux__)
        lib = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
        if (!lib) lib = dlopen("libcuda.so", RTLD_NOW | RTLD_LOCAL);
#elif defined(_WIN32)
        lib = LoadLibraryA("nvcuda.dll");
#endif
        if (!lib) return false;

        ok = loadSym("cuInit", cuInit) &&
             loadSym("cuDeviceGetCount", cuDeviceGetCount) &&
             loadSym("cuDeviceGet", cuDeviceGet) &&
             loadSym("cuDeviceGetName", cuDeviceGetName) &&
             loadSym("cuDevicePrimaryCtxRetain", cuDevicePrimaryCtxRetain) &&
             loadSym("cuDevicePrimaryCtxRelease_v2", cuDevicePrimaryCtxRelease, "cuDevicePrimaryCtxRelease") &&
             loadSym("cuCtxPushCurrent_v2", cuCtxPushCurrent, "cuCtxPushCurrent") &&
             loadSym("cuCtxPopCurrent_v2", cuCtxPopCurrent, "cuCtxPopCurrent") &&
             loadSym("cuCtxGetCurrent", cuCtxGetCurrent) &&
             loadSym("cuModuleLoadData", cuModuleLoadData) &&
             loadSym("cuModuleUnload", cuModuleUnload) &&
             loadSym("cuModuleGetFunction", cuModuleGetFunction) &&
             loadSym("cuMemAlloc_v2", cuMemAlloc, "cuMemAlloc") &&
             loadSym("cuMemFree_v2", cuMemFree, "cuMemFree") &&
             loadSym("cuMemAllocHost_v2", cuMemAllocHost, "cuMemAllocHost") &&
             loadSym("cuMemFreeHost", cuMemFreeHost) &&
             loadSym("cuStreamCreate", cuStreamCreate) &&
             loadSym("cuStreamDestroy_v2", cuStreamDestroy, "cuStreamDestroy") &&
             loadSym("cuStreamSynchronize", cuStreamSynchronize) &&
             loadSym("cuMemcpyHtoDAsync_v2", cuMemcpyHtoDAsync, "cuMemcpyHtoDAsync") &&
             loadSym("cuMemcpyDtoHAsync_v2", cuMemcpyDtoHAsync, "cuMemcpyDtoHAsync") &&
             loadSym("cuLaunchKernel", cuLaunchKernel);

        if (!ok) return false;
        if (cuInit(0) != CUDA_SUCCESS) {
            ok = false;
            return false;
        }
        return true;
    }
};

constexpr int kNumStreams = 4;

} // namespace

struct GpuWarperCuda::Impl {
    std::mutex mtx;
    CudaDriverApi api;

    bool standaloneAttempted{false};
    bool standaloneReady{false};
    CUdevice device{0};
    CUcontext primaryCtx{nullptr};
    std::string gpuName;

    // Cache loaded CUmodule + kernel function per CUDA context (supports both our primaryCtx and host-provided OFX CUDA contexts!)
    struct CtxModule {
        CUmodule mod{nullptr};
        CUfunction fn{nullptr};
    };
    std::unordered_map<CUcontext, CtxModule> ctxModules;

    // Persistent pinned host buffers + VRAM device buffers + concurrent streams
    void*       srcPinned{nullptr};
    size_t      srcPinnedCap{0};
    void*       dstPinned{nullptr};
    size_t      dstPinnedCap{0};
    CUdeviceptr srcDev{0};
    size_t      srcDevCap{0};
    CUdeviceptr dstDev{0};
    size_t      dstDevCap{0};
    CUstream    streams[kNumStreams]{nullptr, nullptr, nullptr, nullptr};

    ~Impl() { cleanup(); }

    bool getOrLoadKernelLocked(CUcontext ctx, CUfunction& outFn) {
        auto it = ctxModules.find(ctx);
        if (it != ctxModules.end() && it->second.fn != nullptr) {
            outFn = it->second.fn;
            return true;
        }
        CUmodule mod = nullptr;
        CUfunction fn = nullptr;
        if (api.cuModuleLoadData(&mod, kWarpFramePtx) != CUDA_SUCCESS || !mod) {
            return false;
        }
        if (api.cuModuleGetFunction(&fn, mod, "lfstabWarpKernel") != CUDA_SUCCESS || !fn) {
            api.cuModuleUnload(mod);
            return false;
        }
        ctxModules[ctx] = {mod, fn};
        outFn = fn;
        return true;
    }

    bool initStandaloneLocked() {
        if (standaloneAttempted) return standaloneReady;
        standaloneAttempted = true;

        if (!api.load()) return false;

        int devCount = 0;
        if (api.cuDeviceGetCount(&devCount) != CUDA_SUCCESS || devCount <= 0) {
            return false;
        }
        if (api.cuDeviceGet(&device, 0) != CUDA_SUCCESS) {
            return false;
        }

        char nameBuf[256] = {0};
        if (api.cuDeviceGetName(nameBuf, sizeof(nameBuf) - 1, device) == CUDA_SUCCESS) {
            gpuName = nameBuf;
        } else {
            gpuName = "NVIDIA CUDA";
        }

        if (api.cuDevicePrimaryCtxRetain(&primaryCtx, device) != CUDA_SUCCESS || !primaryCtx) {
            return false;
        }

        if (api.cuCtxPushCurrent(primaryCtx) != CUDA_SUCCESS) {
            api.cuDevicePrimaryCtxRelease(device);
            primaryCtx = nullptr;
            return false;
        }

        CUfunction fn = nullptr;
        bool modOk = getOrLoadKernelLocked(primaryCtx, fn);
        bool streamsOk = modOk;
        if (streamsOk) {
            for (int i = 0; i < kNumStreams; ++i) {
                if (api.cuStreamCreate(&streams[i], CU_STREAM_NON_BLOCKING) != CUDA_SUCCESS) {
                    streamsOk = false;
                    break;
                }
            }
        }

        CUcontext popped = nullptr;
        api.cuCtxPopCurrent(&popped);

        if (!streamsOk) {
            cleanup();
            return false;
        }

        standaloneReady = true;
        return true;
    }

    bool ensureHostBuffer(void*& ptr, size_t& cap, size_t needed) {
        if (ptr && cap >= needed) return true;
        if (ptr) {
            api.cuMemFreeHost(ptr);
            ptr = nullptr;
            cap = 0;
        }
        if (api.cuMemAllocHost(&ptr, needed) != CUDA_SUCCESS || !ptr) return false;
        cap = needed;
        return true;
    }

    bool ensureDevBuffer(CUdeviceptr& ptr, size_t& cap, size_t needed) {
        if (ptr && cap >= needed) return true;
        if (ptr) {
            api.cuMemFree(ptr);
            ptr = 0;
            cap = 0;
        }
        if (api.cuMemAlloc(&ptr, needed) != CUDA_SUCCESS || !ptr) return false;
        cap = needed;
        return true;
    }

    bool warpDeviceLocked(const void* srcDevPtr, int srcW, int srcH, int srcRowBytes,
                          void* dstDevPtr, int dstW, int dstH, int dstRowBytes,
                          int bitDepth,
                          const cv::Matx33d& invH_px,
                          const WarpRenderOptions& opts,
                          bool clampNegRgb,
                          void* hostCudaStream) {
        if (!api.load()) return false;

        CUcontext curCtx = nullptr;
        if (api.cuCtxGetCurrent(&curCtx) != CUDA_SUCCESS || !curCtx) {
            return false;
        }

        CUfunction fn = nullptr;
        if (!getOrLoadKernelLocked(curCtx, fn)) {
            return false;
        }

        CudaWarpParams p{};
        p.srcW = srcW;
        p.srcH = srcH;
        p.dstW = dstW;
        p.dstH = dstH;
        p.srcStrideBytes = srcRowBytes;
        p.dstStrideBytes = dstRowBytes;
        p.bitDepth = bitDepth;
        p.quality = static_cast<int32_t>(opts.quality);
        p.edgeFill = static_cast<int32_t>(opts.edgeFill);
        p.clampNegRgb = clampNegRgb ? 1 : 0;
        p.yOffset = 0;
        p.yCount = dstH;
        p.splitWipe = static_cast<float>(opts.splitWipe);
        p.h00 = static_cast<float>(invH_px(0, 0)); p.h01 = static_cast<float>(invH_px(0, 1)); p.h02 = static_cast<float>(invH_px(0, 2));
        p.h10 = static_cast<float>(invH_px(1, 0)); p.h11 = static_cast<float>(invH_px(1, 1)); p.h12 = static_cast<float>(invH_px(1, 2));
        p.h20 = static_cast<float>(invH_px(2, 0)); p.h21 = static_cast<float>(invH_px(2, 1)); p.h22 = static_cast<float>(invH_px(2, 2));

        CUdeviceptr sPtr = reinterpret_cast<CUdeviceptr>(srcDevPtr);
        CUdeviceptr dPtr = reinterpret_cast<CUdeviceptr>(dstDevPtr);
        void* args[3] = { &sPtr, &dPtr, &p };

        const unsigned int bx = 16, by = 16;
        const unsigned int gx = (static_cast<unsigned int>(dstW) + bx - 1u) / bx;
        const unsigned int gy = (static_cast<unsigned int>(dstH) + by - 1u) / by;
        CUstream stream = reinterpret_cast<CUstream>(hostCudaStream);

        if (api.cuLaunchKernel(fn, gx, gy, 1, bx, by, 1, 0, stream, args, nullptr) != CUDA_SUCCESS) {
            return false;
        }
        // Per OpenFX CUDA spec: if host provided a stream, do NOT synchronize; otherwise synchronize!
        if (!stream) {
            api.cuStreamSynchronize(nullptr);
        }
        return true;
    }

    bool warpHostLocked(const cv::Mat& srcMat, cv::Mat& dstMat, int bitDepth,
                        const cv::Matx33d& invH_px, const WarpRenderOptions& opts, bool clampNegRgb) {
        if (!initStandaloneLocked()) return false;

        const int srcW = srcMat.cols;
        const int srcH = srcMat.rows;
        const int dstW = dstMat.cols;
        const int dstH = dstMat.rows;
        if (srcW <= 0 || srcH <= 0 || dstW <= 0 || dstH <= 0) return false;

        const size_t pixBytes = (bitDepth == 32) ? 16 : (bitDepth == 16 ? 8 : 4);
        const size_t srcRowBytes = static_cast<size_t>(srcW) * pixBytes;
        const size_t dstRowBytes = static_cast<size_t>(dstW) * pixBytes;
        const size_t srcBytes = static_cast<size_t>(srcH) * srcRowBytes;
        const size_t dstBytes = static_cast<size_t>(dstH) * dstRowBytes;

        if (api.cuCtxPushCurrent(primaryCtx) != CUDA_SUCCESS) return false;

        bool ok = false;
        do {
            CUfunction fn = nullptr;
            if (!getOrLoadKernelLocked(primaryCtx, fn)) break;
            if (!ensureHostBuffer(srcPinned, srcPinnedCap, srcBytes) ||
                !ensureHostBuffer(dstPinned, dstPinnedCap, dstBytes) ||
                !ensureDevBuffer(srcDev, srcDevCap, srcBytes) ||
                !ensureDevBuffer(dstDev, dstDevCap, dstBytes)) {
                break;
            }

            // 1. Parallel copy into cached pinned host staging + immediate async H2D DMA
            // Split upload into 2 halves so PCIe DMA begins while the 2nd half is still copying!
            uint8_t* sPin = static_cast<uint8_t*>(srcPinned);
            auto copySrcRows = [&](int y0, int y1) {
                if (srcMat.isContinuous() && srcMat.step[0] == srcRowBytes) {
                    const int chunks = std::min(12, std::max(1, (y1 - y0) / 32));
                    cv::parallel_for_(cv::Range(0, chunks), [&](const cv::Range& r) {
                        for (int c = r.start; c < r.end; ++c) {
                            int cy0 = y0 + (c * (y1 - y0)) / chunks;
                            int cy1 = y0 + ((c + 1) * (y1 - y0)) / chunks;
                            size_t off = static_cast<size_t>(cy0) * srcRowBytes;
                            std::memcpy(sPin + off, srcMat.data + off, static_cast<size_t>(cy1 - cy0) * srcRowBytes);
                        }
                    });
                } else {
                    cv::parallel_for_(cv::Range(y0, y1), [&](const cv::Range& r) {
                        for (int y = r.start; y < r.end; ++y) {
                            std::memcpy(sPin + static_cast<size_t>(y) * srcRowBytes, srcMat.ptr<uint8_t>(y), srcRowBytes);
                        }
                    });
                }
            };

            const int midSrc = srcH / 2;
            copySrcRows(0, midSrc);
            if (api.cuMemcpyHtoDAsync(srcDev, sPin, static_cast<size_t>(midSrc) * srcRowBytes, streams[0]) != CUDA_SUCCESS) {
                break;
            }
            copySrcRows(midSrc, srcH);
            const size_t secondOff = static_cast<size_t>(midSrc) * srcRowBytes;
            if (api.cuMemcpyHtoDAsync(srcDev + secondOff, sPin + secondOff, srcBytes - secondOff, streams[0]) != CUDA_SUCCESS) {
                break;
            }

            // Wait for upload stream before launching multi-band compute+D2H pipeline
            if (api.cuStreamSynchronize(streams[0]) != CUDA_SUCCESS) break;

            // 2. Launch 4 horizontal output bands on 4 concurrent streams:
            // Each band runs warp kernel (<0.15ms) and immediately begins async PCIe D2H!
            CudaWarpParams baseP{};
            baseP.srcW = srcW;
            baseP.srcH = srcH;
            baseP.dstW = dstW;
            baseP.dstH = dstH;
            baseP.srcStrideBytes = static_cast<int32_t>(srcRowBytes);
            baseP.dstStrideBytes = static_cast<int32_t>(dstRowBytes);
            baseP.bitDepth = bitDepth;
            baseP.quality = static_cast<int32_t>(opts.quality);
            baseP.edgeFill = static_cast<int32_t>(opts.edgeFill);
            baseP.clampNegRgb = clampNegRgb ? 1 : 0;
            baseP.splitWipe = static_cast<float>(opts.splitWipe);
            baseP.h00 = static_cast<float>(invH_px(0, 0)); baseP.h01 = static_cast<float>(invH_px(0, 1)); baseP.h02 = static_cast<float>(invH_px(0, 2));
            baseP.h10 = static_cast<float>(invH_px(1, 0)); baseP.h11 = static_cast<float>(invH_px(1, 1)); baseP.h12 = static_cast<float>(invH_px(1, 2));
            baseP.h20 = static_cast<float>(invH_px(2, 0)); baseP.h21 = static_cast<float>(invH_px(2, 1)); baseP.h22 = static_cast<float>(invH_px(2, 2));

            uint8_t* dPin = static_cast<uint8_t*>(dstPinned);
            int bandY0[kNumStreams], bandY1[kNumStreams];
            bool launchOk = true;

            for (int b = 0; b < kNumStreams; ++b) {
                bandY0[b] = (b * dstH) / kNumStreams;
                bandY1[b] = ((b + 1) * dstH) / kNumStreams;
                int yCnt = bandY1[b] - bandY0[b];
                if (yCnt <= 0) continue;

                CudaWarpParams bp = baseP;
                bp.yOffset = bandY0[b];
                bp.yCount = yCnt;

                size_t byteOff = static_cast<size_t>(bandY0[b]) * dstRowBytes;
                size_t byteLen = static_cast<size_t>(yCnt) * dstRowBytes;
                CUdeviceptr bandDstDev = dstDev + byteOff;
                void* args[3] = { &srcDev, &bandDstDev, &bp };

                const unsigned int bx = 16, by = 16;
                const unsigned int gx = (static_cast<unsigned int>(dstW) + bx - 1u) / bx;
                const unsigned int gy = (static_cast<unsigned int>(yCnt) + by - 1u) / by;

                if (api.cuLaunchKernel(fn, gx, gy, 1, bx, by, 1, 0, streams[b], args, nullptr) != CUDA_SUCCESS ||
                    api.cuMemcpyDtoHAsync(dPin + byteOff, bandDstDev, byteLen, streams[b]) != CUDA_SUCCESS) {
                    launchOk = false;
                    break;
                }
            }
            if (!launchOk) break;

            // 3. As each band finishes PCIe D2H, immediately parallel-copy cached pinned RAM -> dstMat
            // while subsequent bands are still transferring over PCIe!
            bool copyOk = true;
            for (int b = 0; b < kNumStreams; ++b) {
                int y0 = bandY0[b];
                int y1 = bandY1[b];
                if (y1 <= y0) continue;
                if (api.cuStreamSynchronize(streams[b]) != CUDA_SUCCESS) {
                    copyOk = false;
                    break;
                }
                if (dstMat.isContinuous() && dstMat.step[0] == dstRowBytes) {
                    const int chunks = std::min(8, std::max(1, (y1 - y0) / 32));
                    cv::parallel_for_(cv::Range(0, chunks), [&](const cv::Range& r) {
                        for (int c = r.start; c < r.end; ++c) {
                            int cy0 = y0 + (c * (y1 - y0)) / chunks;
                            int cy1 = y0 + ((c + 1) * (y1 - y0)) / chunks;
                            size_t off = static_cast<size_t>(cy0) * dstRowBytes;
                            std::memcpy(dstMat.data + off, dPin + off, static_cast<size_t>(cy1 - cy0) * dstRowBytes);
                        }
                    });
                } else {
                    cv::parallel_for_(cv::Range(y0, y1), [&](const cv::Range& r) {
                        for (int y = r.start; y < r.end; ++y) {
                            std::memcpy(dstMat.ptr<uint8_t>(y), dPin + static_cast<size_t>(y) * dstRowBytes, dstRowBytes);
                        }
                    });
                }
            }
            ok = copyOk;
        } while (false);

        CUcontext popped = nullptr;
        api.cuCtxPopCurrent(&popped);
        return ok;
    }

    void cleanup() {
        standaloneReady = false;
        if (primaryCtx && api.ok) {
            if (api.cuCtxPushCurrent(primaryCtx) == CUDA_SUCCESS) {
                for (int i = 0; i < kNumStreams; ++i) {
                    if (streams[i]) {
                        api.cuStreamDestroy(streams[i]);
                        streams[i] = nullptr;
                    }
                }
                if (srcPinned) { api.cuMemFreeHost(srcPinned); srcPinned = nullptr; srcPinnedCap = 0; }
                if (dstPinned) { api.cuMemFreeHost(dstPinned); dstPinned = nullptr; dstPinnedCap = 0; }
                if (srcDev)    { api.cuMemFree(srcDev); srcDev = 0; srcDevCap = 0; }
                if (dstDev)    { api.cuMemFree(dstDev); dstDev = 0; dstDevCap = 0; }
                auto it = ctxModules.find(primaryCtx);
                if (it != ctxModules.end()) {
                    if (it->second.mod) api.cuModuleUnload(it->second.mod);
                    ctxModules.erase(it);
                }
                CUcontext popped = nullptr;
                api.cuCtxPopCurrent(&popped);
            }
            api.cuDevicePrimaryCtxRelease(device);
            primaryCtx = nullptr;
        }
        ctxModules.clear();
    }
};

GpuWarperCuda::GpuWarperCuda() : impl_(std::make_unique<Impl>()) {}
GpuWarperCuda::~GpuWarperCuda() = default;

bool GpuWarperCuda::initStandalone() {
    std::lock_guard<std::mutex> lk(impl_->mtx);
    return impl_->initStandaloneLocked();
}

bool GpuWarperCuda::warpDeviceBuffers(const void* srcDevPtr, int srcW, int srcH, int srcRowBytes,
                                      void* dstDevPtr, int dstW, int dstH, int dstRowBytes,
                                      int bitDepth,
                                      const cv::Matx33d& invH_px,
                                      const WarpRenderOptions& opts,
                                      bool clampNegRgb,
                                      void* hostCudaStream) {
    std::lock_guard<std::mutex> lk(impl_->mtx);
    return impl_->warpDeviceLocked(srcDevPtr, srcW, srcH, srcRowBytes,
                                   dstDevPtr, dstW, dstH, dstRowBytes,
                                   bitDepth, invH_px, opts, clampNegRgb, hostCudaStream);
}

bool GpuWarperCuda::warpHostBuffers(const cv::Mat& srcMat,
                                    cv::Mat& dstMat,
                                    int bitDepth,
                                    const cv::Matx33d& invH_px,
                                    const WarpRenderOptions& opts,
                                    bool clampNegRgb) {
    std::lock_guard<std::mutex> lk(impl_->mtx);
    return impl_->warpHostLocked(srcMat, dstMat, bitDepth, invH_px, opts, clampNegRgb);
}

std::string GpuWarperCuda::deviceName() const {
    std::lock_guard<std::mutex> lk(impl_->mtx);
    return impl_->gpuName;
}

bool GpuWarperCuda::isAvailable() const {
    std::lock_guard<std::mutex> lk(impl_->mtx);
    return impl_->standaloneReady;
}

GpuWarperCuda& sharedCudaWarper() {
    // Intentionally immortal singleton: prevents CUDA primary-context teardown races/deadlocks
    // when the NLE host unloads shared libraries alongside OpenGL/Vulkan/WebGPU plugins.
    static GpuWarperCuda* instance = new GpuWarperCuda();
    return *instance;
}

} // namespace lfstab

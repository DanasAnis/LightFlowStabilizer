#include <stdint.h>
#include <math.h>

// Forward-compatible CUDA PTX kernel for LightFlow Stabilizer.
// Supports 32-bit float RGBA (native float4 __ldg texture-cached reads), 16-bit RGBA, and 8-bit RGBA,
// full 3x3 Perspective Homography, exact Lanczos-4 / Bicubic / Bilinear, Edge Fill, and Split Wipe.
// Works both in Zero-Copy OpenFX CUDA mode (host VRAM pointers) and multi-stream async CPU-buffer mode
// (chunked by yStart..yEnd to overlap PCIe H2D, compute, and PCIe D2H!).

struct CudaWarpParams {
    int srcW;
    int srcH;
    int dstW;
    int dstH;
    int srcStrideBytes;
    int dstStrideBytes;
    int bitDepth;      // 32, 16, or 8
    int quality;       // 0 = Lanczos4, 1 = Bicubic, 2 = Bilinear
    int edgeFill;      // 0 = Black, 1 = Reflect, 2 = Replicate
    int clampNegRgb;   // 1 = clamp negative Lanczos/Bicubic RGB ringing to 0.0
    int yOffset;       // output row offset for chunked streaming (0 for full frame)
    int yCount;        // number of output rows in this launch (dstH for full frame)
    float splitWipe;   // 0.0..1.0
    float h00, h01, h02;
    float h10, h11, h12;
    float h20, h21, h22;
};

__device__ __forceinline__ int reflectCoord(int p, int len) {
    if (len <= 1) return 0;
    int period = 2 * (len - 1);
    p = abs(p) % period;
    return (p >= len) ? (period - p) : p;
}

__device__ __forceinline__ float4 loadPixel(const uint8_t* __restrict__ srcBase,
                                            int x, int y,
                                            const CudaWarpParams& p) {
    if (x < 0 || x >= p.srcW || y < 0 || y >= p.srcH) {
        if (p.edgeFill == 0) {
            return make_float4(0.0f, 0.0f, 0.0f, 1.0f);
        } else if (p.edgeFill == 1) {
            x = reflectCoord(x, p.srcW);
            y = reflectCoord(y, p.srcH);
        } else {
            x = max(0, min(x, p.srcW - 1));
            y = max(0, min(y, p.srcH - 1));
        }
    }

    const uint8_t* row = srcBase + (size_t)y * (size_t)p.srcStrideBytes;
    if (p.bitDepth == 32) {
        return __ldg(reinterpret_cast<const float4*>(row) + x);
    } else if (p.bitDepth == 16) {
        ushort4 v = __ldg(reinterpret_cast<const ushort4*>(row) + x);
        const float s = 1.0f / 65535.0f;
        return make_float4(v.x * s, v.y * s, v.z * s, v.w * s);
    } else {
        uchar4 v = __ldg(reinterpret_cast<const uchar4*>(row) + x);
        const float s = 1.0f / 255.0f;
        return make_float4(v.x * s, v.y * s, v.z * s, v.w * s);
    }
}

__device__ __forceinline__ void storePixel(uint8_t* __restrict__ dstBase,
                                           int x, int localY,
                                           float4 c,
                                           const CudaWarpParams& p) {
    uint8_t* row = dstBase + (size_t)localY * (size_t)p.dstStrideBytes;
    if (p.bitDepth == 32) {
        reinterpret_cast<float4*>(row)[x] = c;
    } else if (p.bitDepth == 16) {
        ushort4 v;
        v.x = (uint16_t)(fminf(fmaxf(c.x, 0.0f), 1.0f) * 65535.0f + 0.5f);
        v.y = (uint16_t)(fminf(fmaxf(c.y, 0.0f), 1.0f) * 65535.0f + 0.5f);
        v.z = (uint16_t)(fminf(fmaxf(c.z, 0.0f), 1.0f) * 65535.0f + 0.5f);
        v.w = (uint16_t)(fminf(fmaxf(c.w, 0.0f), 1.0f) * 65535.0f + 0.5f);
        reinterpret_cast<ushort4*>(row)[x] = v;
    } else {
        uchar4 v;
        v.x = (uint8_t)(fminf(fmaxf(c.x, 0.0f), 1.0f) * 255.0f + 0.5f);
        v.y = (uint8_t)(fminf(fmaxf(c.y, 0.0f), 1.0f) * 255.0f + 0.5f);
        v.z = (uint8_t)(fminf(fmaxf(c.z, 0.0f), 1.0f) * 255.0f + 0.5f);
        v.w = (uint8_t)(fminf(fmaxf(c.w, 0.0f), 1.0f) * 255.0f + 0.5f);
        reinterpret_cast<uchar4*>(row)[x] = v;
    }
}

__device__ __forceinline__ float cubicWeight(float x) {
    float ax = fabsf(x);
    if (ax < 1.0f) {
        return (1.25f * ax - 2.25f) * ax * ax + 1.0f;
    } else if (ax < 2.0f) {
        return ((-0.75f * ax + 3.75f) * ax - 6.0f) * ax + 3.0f;
    }
    return 0.0f;
}

__device__ __forceinline__ float4 sampleLanczos4(const uint8_t* __restrict__ srcBase,
                                                 float sx, float sy,
                                                 const CudaWarpParams& p) {
    const float PI = 3.14159265358979323846f;
    int ix = (int)floorf(sx);
    int iy = (int)floorf(sy);
    float fx = sx - (float)ix;
    float fy = sy - (float)iy;

    float wx[8], wy[8];
    float sx1 = __sinf(PI * fx);
    float sy1 = __sinf(PI * fy);
    float sxq, cxq, syq, cyq;
    __sincosf((PI * 0.25f) * fx, &sxq, &cxq);
    __sincosf((PI * 0.25f) * fy, &syq, &cyq);
    const float S = 0.7071067811865475f;

    float sinQx[8] = {
        -S * (cxq + sxq), -cxq, -S * (cxq - sxq), -sxq,
         S * (cxq - sxq),  cxq,  S * (cxq + sxq),  sxq
    };
    float sinQy[8] = {
        -S * (cyq + syq), -cyq, -S * (cyq - syq), -syq,
         S * (cyq - syq),  cyq,  S * (cyq + syq),  syq
    };

    const float invPi2_4 = 4.0f / (PI * PI);
    float sumX = 0.0f, sumY = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float d = (float)(i - 3);
        float sign = ((i & 1) == 0) ? 1.0f : -1.0f;
        float dx = d - fx;
        float wxi = (fabsf(dx) < 1e-5f) ? 1.0f : ((sign * sx1) * sinQx[i] * invPi2_4 / (dx * dx));
        wx[i] = wxi;
        sumX += wxi;

        float dy = d - fy;
        float wyi = (fabsf(dy) < 1e-5f) ? 1.0f : ((sign * sy1) * sinQy[i] * invPi2_4 / (dy * dy));
        wy[i] = wyi;
        sumY += wyi;
    }

    float invX = 1.0f / fmaxf(sumX, 1e-6f);
    float invY = 1.0f / fmaxf(sumY, 1e-6f);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        wx[i] *= invX;
        wy[i] *= invY;
    }

    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    if (p.bitDepth == 32 && ix >= 3 && ix + 4 < p.srcW && iy >= 3 && iy + 4 < p.srcH) {
        // Fast coalesced 128-bit float4 texture-cached interior path!
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float4* row = reinterpret_cast<const float4*>(
                srcBase + (size_t)(iy + j - 3) * (size_t)p.srcStrideBytes) + (ix - 3);
            float4 rAcc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float4 v = __ldg(row + i);
                float w = wx[i];
                rAcc.x = fmaf(v.x, w, rAcc.x);
                rAcc.y = fmaf(v.y, w, rAcc.y);
                rAcc.z = fmaf(v.z, w, rAcc.z);
                rAcc.w = fmaf(v.w, w, rAcc.w);
            }
            float wyj = wy[j];
            acc.x = fmaf(rAcc.x, wyj, acc.x);
            acc.y = fmaf(rAcc.y, wyj, acc.y);
            acc.z = fmaf(rAcc.z, wyj, acc.z);
            acc.w = fmaf(rAcc.w, wyj, acc.w);
        }
    } else {
        for (int j = 0; j < 8; ++j) {
            float4 rAcc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            int syi = iy + j - 3;
            for (int i = 0; i < 8; ++i) {
                float4 v = loadPixel(srcBase, ix + i - 3, syi, p);
                float w = wx[i];
                rAcc.x = fmaf(v.x, w, rAcc.x);
                rAcc.y = fmaf(v.y, w, rAcc.y);
                rAcc.z = fmaf(v.z, w, rAcc.z);
                rAcc.w = fmaf(v.w, w, rAcc.w);
            }
            float wyj = wy[j];
            acc.x = fmaf(rAcc.x, wyj, acc.x);
            acc.y = fmaf(rAcc.y, wyj, acc.y);
            acc.z = fmaf(rAcc.z, wyj, acc.z);
            acc.w = fmaf(rAcc.w, wyj, acc.w);
        }
    }
    return acc;
}

__device__ __forceinline__ float4 sampleBicubic(const uint8_t* __restrict__ srcBase,
                                                float sx, float sy,
                                                const CudaWarpParams& p) {
    int ix = (int)floorf(sx);
    int iy = (int)floorf(sy);
    float fx = sx - (float)ix;
    float fy = sy - (float)iy;

    float wx[4], wy[4];
    float sumX = 0.0f, sumY = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float d = (float)(i - 1);
        wx[i] = cubicWeight(d - fx);
        wy[i] = cubicWeight(d - fy);
        sumX += wx[i];
        sumY += wy[i];
    }
    float invX = 1.0f / fmaxf(sumX, 1e-6f);
    float invY = 1.0f / fmaxf(sumY, 1e-6f);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        wx[i] *= invX;
        wy[i] *= invY;
    }

    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (p.bitDepth == 32 && ix >= 1 && ix + 2 < p.srcW && iy >= 1 && iy + 2 < p.srcH) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float4* row = reinterpret_cast<const float4*>(
                srcBase + (size_t)(iy + j - 1) * (size_t)p.srcStrideBytes) + (ix - 1);
            float4 rAcc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float4 v = __ldg(row + i);
                float w = wx[i];
                rAcc.x = fmaf(v.x, w, rAcc.x);
                rAcc.y = fmaf(v.y, w, rAcc.y);
                rAcc.z = fmaf(v.z, w, rAcc.z);
                rAcc.w = fmaf(v.w, w, rAcc.w);
            }
            float wyj = wy[j];
            acc.x = fmaf(rAcc.x, wyj, acc.x);
            acc.y = fmaf(rAcc.y, wyj, acc.y);
            acc.z = fmaf(rAcc.z, wyj, acc.z);
            acc.w = fmaf(rAcc.w, wyj, acc.w);
        }
    } else {
        for (int j = 0; j < 4; ++j) {
            float4 rAcc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            int syi = iy + j - 1;
            for (int i = 0; i < 4; ++i) {
                float4 v = loadPixel(srcBase, ix + i - 1, syi, p);
                float w = wx[i];
                rAcc.x = fmaf(v.x, w, rAcc.x);
                rAcc.y = fmaf(v.y, w, rAcc.y);
                rAcc.z = fmaf(v.z, w, rAcc.z);
                rAcc.w = fmaf(v.w, w, rAcc.w);
            }
            float wyj = wy[j];
            acc.x = fmaf(rAcc.x, wyj, acc.x);
            acc.y = fmaf(rAcc.y, wyj, acc.y);
            acc.z = fmaf(rAcc.z, wyj, acc.z);
            acc.w = fmaf(rAcc.w, wyj, acc.w);
        }
    }
    return acc;
}

__device__ __forceinline__ float4 sampleBilinear(const uint8_t* __restrict__ srcBase,
                                                 float sx, float sy,
                                                 const CudaWarpParams& p) {
    int ix = (int)floorf(sx);
    int iy = (int)floorf(sy);
    float fx = sx - (float)ix;
    float fy = sy - (float)iy;
    float4 c00 = loadPixel(srcBase, ix, iy, p);
    float4 c10 = loadPixel(srcBase, ix + 1, iy, p);
    float4 c01 = loadPixel(srcBase, ix, iy + 1, p);
    float4 c11 = loadPixel(srcBase, ix + 1, iy + 1, p);
    float4 top = make_float4(
        c00.x + (c10.x - c00.x) * fx,
        c00.y + (c10.y - c00.y) * fx,
        c00.z + (c10.z - c00.z) * fx,
        c00.w + (c10.w - c00.w) * fx
    );
    float4 bot = make_float4(
        c01.x + (c11.x - c01.x) * fx,
        c01.y + (c11.y - c01.y) * fx,
        c01.z + (c11.z - c01.z) * fx,
        c01.w + (c11.w - c01.w) * fx
    );
    return make_float4(
        top.x + (bot.x - top.x) * fy,
        top.y + (bot.y - top.y) * fy,
        top.z + (bot.z - top.z) * fy,
        top.w + (bot.w - top.w) * fy
    );
}

extern "C" __global__ void lfstabWarpKernel(const uint8_t* __restrict__ srcBase,
                                            uint8_t* __restrict__ dstBase,
                                            CudaWarpParams p) {
    int ox = blockIdx.x * blockDim.x + threadIdx.x;
    int localY = blockIdx.y * blockDim.y + threadIdx.y;
    if (ox >= p.dstW || localY >= p.yCount) return;

    int oy = p.yOffset + localY;
    if (oy >= p.dstH) return;

    // Split comparison wipe (Left = Stabilized, Right = Original)
    if (p.splitWipe < 0.999f) {
        int splitX = (int)lrintf(p.splitWipe * (float)p.dstW);
        int barW = max(2, p.dstW / 960);
        if (abs(ox - splitX) <= barW / 2) {
            storePixel(dstBase, ox, localY, make_float4(1.0f, 1.0f, 1.0f, 1.0f), p);
            return;
        }
        if (ox > splitX) {
            // Map unstabilized pixel cleanly even if src and dst resolutions differ
            int sx = (p.srcW == p.dstW) ? ox : (int)lrintf((float)ox * ((float)p.srcW / (float)p.dstW));
            int sy = (p.srcH == p.dstH) ? oy : (int)lrintf((float)oy * ((float)p.srcH / (float)p.dstH));
            storePixel(dstBase, ox, localY, loadPixel(srcBase, sx, sy, p), p);
            return;
        }
    }

    float fx = (float)ox;
    float fy = (float)oy;
    float sw = p.h20 * fx + p.h21 * fy + p.h22;
    float invW = 1.0f / fmaxf(sw, 1e-6f);
    float sx = (p.h00 * fx + p.h01 * fy + p.h02) * invW;
    float sy = (p.h10 * fx + p.h11 * fy + p.h12) * invW;

    float4 col;
    if (p.quality == 0) {
        col = sampleLanczos4(srcBase, sx, sy, p);
    } else if (p.quality == 1) {
        col = sampleBicubic(srcBase, sx, sy, p);
    } else {
        col = sampleBilinear(srcBase, sx, sy, p);
    }

    if (p.bitDepth == 32) {
        if (p.clampNegRgb != 0) {
            col.x = fmaxf(col.x, 0.0f);
            col.y = fmaxf(col.y, 0.0f);
            col.z = fmaxf(col.z, 0.0f);
        }
        col.w = fminf(fmaxf(col.w, 0.0f), 1.0f);
    }

    storePixel(dstBase, ox, localY, col, p);
}

# Design Philosophy — LightFlow Stabilizer

## Why LightFlow Stabilizer Exists

Linux video editors—especially Lightworks users—have long faced a frustrating choice when dealing with handheld footage: either bounce clips out to external command-line tools (creating extra transcoded copies on disk and breaking edit flow) or switch to a different NLE altogether just to steady a few shaky shots.

**LightFlow Stabilizer** was created around one simple idea:

> **Stabilization should happen right on your timeline, preserve every bit of your original image quality, run on whatever Linux hardware you own, and stay 100% open source.**

---

## Core Design Principles

### 1. Stay Inside Your Edit (Non-Destructive & Self-Contained)
- **Zero intermediate video files:** LightFlow never writes stabilized proxy videos or hidden media folders to your hard drive.
- **Persistent project data:** Motion analysis is compressed with `zlib` and stored directly inside a persistent OpenFX parameter (`motionData`). Your stabilization travels seamlessly with project saves, archives, proxy-to-4K switches, and background exports.
- **Analyze once, experiment freely:** Optical flow tracks all three motion models (*Perspective*, *Similarity*, and *Translation*) in a single pass. Switching modes, toggling Camera Lock, or adjusting smoothing runs the path solver in 1–2 milliseconds—no re-analyzing required.

### 2. Preserve Original Video Quality First
Many stabilizers quietly degrade footage through bilinear filtering, excessive fixed crop margins, or 8-bit internal conversions. LightFlow treats image fidelity as non-negotiable:
- **Full-precision pipeline:** Optical flow tracking runs on a temporary CLAHE-enhanced grayscale proxy (for speed and resilience on flat Log/RAW footage), while rendering operates directly on the host's native **32-bit float**, **16-bit**, or **8-bit** RGBA buffer. HDR highlights above `1.0` are never clipped.
- **Sharp resampling:** Defaults to an 8×8 **Lanczos-4** kernel with a smart non-negative float ringing guard, preserving micro-contrast and fine detail significantly better than bilinear or simple bicubic warps.
- **Minimum-necessary zoom:** Instead of a hardcoded crop percentage, LightFlow solves the exact analytical minimum zoom across all four projected corners so borders stay clean with the least possible scaling.
- **Cropping Ratio quality budget:** A single violent bump shouldn't force the entire clip to zoom in 35% and turn soft. The **Cropping Ratio** constraint smoothly eases stabilization around isolated spikes while keeping the rest of the clip crisp.
- **Bit-exact passthrough:** When no warp is needed (unanalyzed or identity frames), pixels pass through untouched.

### 3. Cinematographic Motion, Not "Jello" Floating
Simple moving-average or causal exponential filters turn camera shake into slow, seasick drifting and lag behind real camera pans. LightFlow models stabilization the way a real camera operator moves:
- **Bidirectional Optical Flow + Grid Bucketing:** Features are detected evenly across an 8×6 spatial grid and tracked both forward and backward (`prev → curr → prev`). Any point that fails forward-backward consistency (moving pedestrians, cars, occlusions, motion blur) is discarded before model fitting (`USAC_MAGSAC` for 8-DOF Homography, `RANSAC + LM` for 4-DOF Similarity).
- **`SL(3)` Lie-Algebra Representation:** Inter-frame transforms are mapped into the traceless tangent space $\mathfrak{sl}(3)$ via matrix logarithm and reconstructed via matrix exponential. This guarantees every correction matrix is strictly invertible and orientation-preserving—preventing perspective blow-up even during long 360° pans.
- **O(N) L1/IRLS Optimal Camera Path:** Inspired by L1 cinematographic path optimization, the solver minimizes weighted 1st, 2nd, and 3rd path derivatives via fast banded Cholesky factorization—naturally producing tripod-still holds, constant-velocity dolly pans, and smooth ease-in/ease-out.
- **Canonical Resolution-Independent Coordinates:** All trajectories are stored in centered normalized coordinates (`[-1, 1]`) with exact symmetric pixel centers `0.5 * (W - 1), 0.5 * (H - 1)` and canonical top-down orientation. This ensures identical framing whether the host renders 720p proxies or 4K masters, and prevents vertical/rotational shifts even if a host flips `rowBytes` sign between pause and playback.

### 4. Hardware-Inclusive Acceleration Without Bloat
Linux editors run on every combination of NVIDIA, AMD, Intel, and CPU-only systems. Rather than locking users into a single GPU vendor or requiring gigabytes of SDK runtimes:
- **Zero-copy first:** Supports OpenFX **CUDA** (with async streams) and **OpenGL 3.3 Core** so hosts that pass VRAM buffers skip PCIe transfers completely.
- **Dynamic driver loading:** Both `libcuda.so.1` (with forward-compatible embedded PTX) and `libvulkan.so.1` (with embedded SPIR-V) are loaded dynamically at runtime via `dlopen`. No CUDA Toolkit installation is needed, no external shader files can go missing, and software renderers like `llvmpipe` are automatically skipped.
- **Lean ABI hygiene:** Links only the four core OpenCV computer-vision modules (`core`, `imgproc`, `video`, `calib3d`) and `zlib`, avoiding `opencv_videoio`/`highgui` so FFmpeg/Qt/GTK libraries never conflict with the host NLE.

### 5. Built Openly with Transparency
LightFlow Stabilizer is open source so anyone can inspect the math, verify the automated OpenFX host test suite, port it to other platforms, or adapt it for their own workflow.

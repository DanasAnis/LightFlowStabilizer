# Contributing to LightFlow Stabilizer

Contributions, bug reports, performance ideas, and platform ports are very welcome!

## Building & Running the Automated Test Suite

LightFlow Stabilizer includes a standalone OpenFX 1.4 host simulator (`tests/test_ofx_harness.cpp`) that `dlopen()`s the compiled `.ofx` binary directly and verifies:
- OpenFX 1.4 descriptor compliance & exported symbol hygiene
- Shake reduction across Perspective, Similarity, Translation, and Camera Lock
- Bit-exact passthrough, 32-bit float HDR (> 1.0) preservation, and Lanczos-4 sharpness
- Persistent parameter export cloning and proxy-to-full-res independence
- Strict host deferred render-time analysis, 16-bit & 8-bit pixel depths
- Scene cut detection
- Zero-shift orientation parity across positive and negative `rowBytes`
- 1080p & 4K CUDA vs Vulkan vs CPU speed & pixel-parity benchmarks

Build and run tests:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTS=ON
cmake --build build -j"$(nproc)"
LIGHTFLOW_NO_GUI_PROGRESS=1 ./build/test_ofx_harness \
    ./build/LightFlowStabilizer.ofx.bundle/Contents/Linux-x86-64/LightFlowStabilizer.ofx
```

## Updating GPU Shaders

- **Vulkan Compute (`shaders/warp_frame.comp`):** CMake automatically regenerates `src/warp_frame_spv.h` whenever `glslangValidator` is available. Keep `src/warp_frame_spv.h` committed so users without `glslang-tools` can still build.
- **CUDA PTX (`shaders/warp_frame.cu`):** Regenerate `src/warp_frame_ptx.h` with `nvcc -O3 --use_fast_math -ptx -arch=compute_75` (forward-compatible across Turing, Ampere, Ada, Blackwell, and newer NVIDIA GPUs) so users without the CUDA Toolkit can still build and run CUDA acceleration via `libcuda.so.1`.

## Porting Notes (Windows / macOS)

The core C++17 engine (`MathUtils`, `MotionTracker`, `PathSolver`, `TrajectoryCodec`, `FrameWarper`, `LightFlowOFX`) is cross-platform:
- `GpuWarperCuda.cpp` already supports dynamic `nvcuda.dll` loading on Windows (`#ifdef _WIN32`).
- `ProgressUI.cpp` + `ProgressUI_mac.mm` provide built-in zero-dependency native progress bar dialogs on Linux (`kdialog`/`zenity`/`yad`), Windows (`comctl32`/`user32` Win32 UI thread), and macOS (`Cocoa` `NSPanel` + `NSProgressIndicator`), all wired automatically in `CMakeLists.txt` (`Win64` / `MacOS` / `Linux-x86-64` / `Linux-arm-64`).
- `CMakeLists.txt` sets the OpenFX architecture folder (`Linux-x86-64` / `Linux-arm-64`); for Windows/macOS ports, add `Win64` or `MacOS` bundle output targets and dynamic `LoadLibrary` / `wglGetProcAddress` equivalents in `GpuWarperVulkan.cpp` / `GpuWarperGL.cpp`.

## Code & Dependency Guidelines

- Never link `opencv_videoio` or `opencv_highgui` into the `.ofx` shared library (prevents FFmpeg/Qt/GTK symbol clashes inside NLE hosts).
- Keep symbol visibility hidden (`-fvisibility=hidden`) so only `OfxGetNumberOfPlugins` and `OfxGetPlugin` are exported.
- Never allow C++ or OpenCV exceptions to escape `mainEntry()`.

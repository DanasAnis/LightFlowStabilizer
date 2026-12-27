# LightFlow Stabilizer

**LightFlow Stabilizer** is an open-source, non-destructive optical-flow video stabilization plugin built on the **OpenFX 1.4** standard for **Lightworks on Linux** (and compatible with other OpenFX 1.4 hosts).

It is designed to keep you inside your NLE—stabilizing handheld footage directly on your timeline with studio-grade camera path optimization, zero extra intermediate video files, multi-vendor GPU acceleration (**NVIDIA CUDA**, **OpenGL**, **Vulkan**), and strict preservation of original image sharpness and dynamic range.

> **Documentation:** [User Guide](docs/USER_GUIDE.md) · [Design Philosophy](docs/PHILOSOPHY.md) · [Contributing & Building](CONTRIBUTING.md) · [License](LICENSE)

---

## Highlights

- **Non-Destructive Timeline Effect** — Creates zero intermediate video files. Only a tiny compressed motion trajectory (a few kilobytes) is stored inside the effect's persistent OpenFX parameters, traveling automatically with your project and background exports.
- **Four Switchable Motion Models (Single-Pass Analysis)**
  - **Perspective (8-DOF Homography):** Corrects pan, tilt, roll, zoom, and perspective/keystone wobble, with automatic matrix conditioning checks and safe fallback.
  - **Similarity (4-DOF):** Corrects pan, tilt, roll, and zoom — ideal for handheld shots with foreground parallax.
  - **Translation + Horizon (3-DOF Rigid):** Corrects X/Y shake and locks horizon/vertical roll (Z-axis rotation) with **zero zoom pumping and zero perspective warping** — great for architectural, horizon, and parallax shots where Perspective feels wobbly.
  - **Translation (2-DOF):** Corrects X/Y shake only — decoupled from roll so rotating shots never leak bogus shifts.
  - All four models are derived from one bidirectional optical-flow pass, so switching modes is instantaneous with no re-analysis.
- **Cinematographic Path Optimization & High-Speed Background Tracking (`v1.2`)**
  - **Pipelined Multi-Threaded Optical Flow (`AVX2 + FMA`):** 3-stage pipeline overlaps host frame decoding with parallel frame preparation, uses vectorized 2-tap luma downsamplers across 32f/16u/8u and an exact upper-bound-pruned L1-cache Shi-Tomasi micro-tile corner detector, plus an optional **`Fast (50/60fps 2x)`** mode that halves host frame fetches (~2× faster on 50/60fps & gentle handheld pans).
  - **Corridor-Constrained Cinematic L1:** Fast `O(N)` banded IRLS solver operating in `SL(3)` Lie-algebra space anticipates crop boundaries ahead of big jolts, pairs with **Gimbal Roll Smoothing** for dead-level horizons, and produces silky constant-velocity pans and ease-in/out.
  - **Gaussian:** Boundary-reflected zero-phase low-pass smoothing for fast continuous action.
  - **Drift-Safe Camera Lock:** Median-anchored corridor-constrained L1 tripod lock with strict **effective magnification protection** — stays locked like a concrete tripod on handheld shots while resisting scale-drift zoom-ins when huge moving subjects (e.g. passing trains/cars) cross the frame.
  - **Background-Focused Optical Flow & Keyframe Drift Anchoring:** Multi-tier RANSAC with temporal continuity automatically rejects fast-moving or expanding foreground clusters in favor of the static background, while periodic keyframe anchor verification eliminates long-shot sub-pixel drift.
  - **Rolling Shutter Dewarp:** Real-time velocity-compensated CMOS scanline jello/skew correction (`0.0–1.0`, zero extra GPU cost across CUDA, Vulkan, OpenGL, and CPU).
  - **Automatic Scene Cut Detection:** Splits trajectories cleanly at hard cuts so neighboring shots never affect each other.
- **Original Video Quality Preservation**
  - **Native 32-bit Float (HDR/Log), 16-bit, and 8-bit Processing:** Optical flow runs on a CLAHE-enhanced luma proxy while final warping operates directly on full-resolution, full-bit-depth host frames without clamping HDR highlights (`> 1.0`).
  - **Lanczos-4 Default Resampling:** Defaults to full **Lanczos-4** (with a non-negative float ringing guard) for consistent WYSIWYG sharpness across timeline playback and export, with clean **Bicubic** and **Bilinear** options.
  - **Exact Analytical Auto-Zoom & Crop Ratio:** Computes the exact minimum zoom across all four projected corners so black borders never appear, while **Crop Ratio** smoothly dampens isolated extreme jolts so one bad bump never ruins sharpness across the whole clip.
  - **Bit-Exact Passthrough:** Untouched or identity frames copy byte-for-byte with zero generational loss.
- **Visual Overlays & Live Engine Readout**
  - **Motion Guide Overlay:** Optional top-left translucent dark badge with a live-warped viewport frame (teal-green → amber → orange health border + live zoom & roll readout) so you can visually see how every slider affects stabilization in real time. Available with the shaded cartoon red shark (**`Motion Guide`**) or as a clean logo-free geometric reticle (**`Motion Guide (Minimal)`**).
  - **Diagnostics HUD:** Safe-crop border, center crosshair, and frame/zoom/backend telemetry banner.
  - **Live Engine Indicator:** Compact read-only **Engine** line directly beneath **Acceleration** showing the active compute backend (`● GPU (CUDA)`, `● GPU (OpenGL)`, `● GPU (Vulkan)`, or `○ CPU (Multi-Core)`).
- **Multi-Tier Cross-Vendor GPU Acceleration + Fast CPU Fallback**
  - **Tier 1 — Zero-Copy OpenFX CUDA & OpenGL:** Warps directly in VRAM when the host provides CUDA device pointers or OpenGL textures.
  - **Tier 2A — Persistent-Worker Direct-DMA CUDA (NVIDIA):** Dedicated CUDA worker thread binds the primary context once and transfers frames directly between OpenFX buffers and VRAM (zero intermediate staging copies, ~3× faster 4K playback/export rendering — ~80 fps @ 4K 16-bit / ~49 fps @ 4K 32-bit float Lanczos-4) via dynamically loaded `libcuda.so.1` / `nvcuda.dll` (no CUDA Toolkit required!).
  - **Tier 2B — Vulkan Compute (NVIDIA, AMD RADV, Intel ANV):** Dynamically loads `libvulkan.so.1` with embedded SPIR-V, prefers discrete GPUs over integrated GPUs, and skips software `llvmpipe`.
  - **Tier 3 — Fast Multi-Core `AVX2 + FMA` SIMD CPU Fallback:** Portable runtime-dispatched (`target_clones`) LUT-based Lanczos-4/Bicubic/Bilinear playback/export warpers for both 32-bit float and 16-bit integer timelines (~72 fps @ 1080p Lanczos-4, ~120 fps @ 4K Bilinear on CPU!).
- **Built-In Cross-Platform Progress Bar** — Supports `OfxProgressSuiteV2`/`V1` plus a responsive native progress window showing percentage, frame counter, live analysis **`fps`**, ETA, and a **Cancel** button on Linux (`python3` / `kdialog` / `zenity` / `yad`), Windows (built-in Win32 progress window on its own UI thread), and macOS (built-in Cocoa `NSPanel` + `NSProgressIndicator`).

---

## Quick Install (Linux)

### 1. Install Prerequisites

- **Ubuntu / Debian / TUXEDO OS / Linux Mint:**
  ```bash
  sudo apt update
  sudo apt install build-essential cmake libopencv-dev zlib1g-dev libgl-dev libvulkan-dev
  ```
- **Fedora:**
  ```bash
  sudo dnf install gcc-c++ cmake opencv-devel zlib-devel mesa-libGL-devel vulkan-headers
  ```
- **Arch Linux / Manjaro:**
  ```bash
  sudo pacman -S base-devel cmake opencv zlib libglvnd vulkan-headers
  ```

*(Vulkan headers are optional; NVIDIA CUDA uses embedded PTX and loads `libcuda.so.1` dynamically at runtime, so the CUDA Toolkit is not required to build or run. For the native progress bar, `kdialog` on KDE Plasma or `zenity` on GNOME/XFCE is detected automatically.)*

### 2. Build & Install from Any Folder

Clone or download this repository anywhere on your system, open a terminal inside it, and run:

```bash
chmod +x install.sh
./install.sh
```

This builds `LightFlowStabilizer.ofx.bundle` in Release mode, installs it to `/usr/OFX/Plugins/` (override with `OFX_INSTALL_DIR=/custom/path ./install.sh`), and refreshes Lightworks' OpenFX plugin cache.

To compile without installing:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j"$(nproc)"
```

---

## Quick Install (Windows — No Compiling Required)

Prebuilt, 100% self-contained 64-bit Windows bundles (**zero external DLL dependencies** — OpenCV, zlib, and the C++ runtime are statically linked) are built automatically via GitHub Actions.

1. **Close Lightworks / DaVinci Resolve** before installing.
2. **Download `LightFlowStabilizer-Win64.zip`:**
   - From the **[Releases](https://github.com/DanasAnis/LightFlowStabilizer/releases)** page *(if a tagged release is published)*, **or**
   - From the **[Actions](https://github.com/DanasAnis/LightFlowStabilizer/actions)** tab → click the latest green **Build Windows OFX (Standalone Static)** run → scroll down to **Artifacts** → download **`LightFlowStabilizer-Win64`**.
3. **Extract (Unzip)** the downloaded archive to any folder (do not run the installer directly from inside the zip preview).
4. **Double-click `install_windows.bat`** and click **Yes** when Windows asks for Administrator permission.
   - *(If Windows SmartScreen shows a "Windows protected your PC" prompt because the script is unsigned, click **More info → Run anyway** — or install manually in Step 5.)*
   - The script copies `LightFlowStabilizer.ofx.bundle` into `C:\Program Files\Common Files\OFX\Plugins\` and refreshes Lightworks' `OpenFxPluginCache.xml` automatically.
5. **Manual Install (Alternative):** Copy the `LightFlowStabilizer.ofx.bundle` folder into `C:\Program Files\Common Files\OFX\Plugins\`, then delete `%USERPROFILE%\Lightworks\Plug-Ins\OpenFxPluginCache.xml` so Lightworks rescans plugins cleanly.
6. **Restart Lightworks** (look under **VFX → Plugins → Stabilize → LightFlow Stabilizer**) or **DaVinci Resolve**.

*(Note: NVIDIA CUDA acceleration loads `nvcuda.dll` dynamically from your standard NVIDIA driver; AMD/Intel GPUs and non-NVIDIA systems automatically use the fast multi-core SIMD CPU warper.)*

---

## Quick Install (macOS — Universal: Apple Silicon & Intel, No Compiling Required)

Prebuilt, self-contained **Universal 2** (`arm64` + `x86_64`, macOS 12+) bundles (**zero Homebrew or Xcode dependencies** — OpenCV is statically linked and only Apple system libraries are referenced) are built automatically via GitHub Actions.

1. **Close Lightworks / DaVinci Resolve** before installing.
2. **Download `LightFlowStabilizer-macOS-Universal.zip`** from the **[Releases](https://github.com/DanasAnis/LightFlowStabilizer/releases)** page (zero GitHub account required).
3. **Unzip** the archive, then **right-click `install_macos.command` → Open** (required once on macOS because the script is unsigned; if macOS blocks it, allow it under *System Settings → Privacy & Security → Open Anyway*).
   - Enter your macOS administrator password when prompted — the script copies `LightFlowStabilizer.ofx.bundle` into `/Library/OFX/Plugins/`, strips the download quarantine flag, ad-hoc signs the bundle for Apple Silicon & Intel, and refreshes Lightworks' OpenFX cache.
4. **Restart Lightworks** (**VFX → Plugins → Stabilize → LightFlow Stabilizer**) or **DaVinci Resolve**.

---

## Quick Start in Lightworks

1. Apply **VFX → Plugins → Stabilize → LightFlow Stabilizer** to a clip on your timeline.
2. Click **Stabilize** — a progress bar tracks optical flow analysis across the clip (you can cancel anytime).
3. Adjust **Mode** (defaults to **Similarity**), **Smooth**, **Strength**, **Crop Ratio**, **Camera Lock**, and **Zoom** live without re-analyzing.
4. Drag **Split Wipe** to inspect Stabilized (left) vs Original (right), or toggle **Overlay → Motion Guide** to visualize live camera stabilization in the top-left corner.
5. Export normally — your stabilization data is saved directly inside the Lightworks project.

For a full walkthrough of every control, shooting recipes, and 4K export speed tips, read the **[User Guide](docs/USER_GUIDE.md)**.

---

## Project Layout

```text
LightFlowStabilizer/
├── CMakeLists.txt            # Release build, optional shader rebuilds, test harness
├── install.sh                # Portable build + install script for Linux
├── install_windows.bat       # 1-click Windows OpenFX installer (no compiler needed)
├── install_macos.command     # 1-click macOS OpenFX installer (no compiler needed)
├── LICENSE                   # MIT License
├── CONTRIBUTING.md           # Developer & porting guide
├── docs/
│   ├── PHILOSOPHY.md         # Architecture & design philosophy
│   └── USER_GUIDE.md         # Complete editor manual, presets & troubleshooting
├── shaders/
│   ├── warp_frame.cu         # CUDA kernel source (compiled to embedded PTX)
│   └── warp_frame.comp       # Vulkan GLSL compute shader (compiled to embedded SPIR-V)
├── src/
│   ├── MathUtils.h           # SL(3) Lie algebra, pixel-center symmetry, analytical auto-zoom
│   ├── MotionTracker.*       # Grid-bucketed features + bidirectional LK optical flow + cuts
│   ├── PathSolver.*          # Banded O(N) L1/IRLS cinematographic path & crop barrier
│   ├── TrajectoryCodec.*     # Compact zlib + base64 persistent OFX serialization
│   ├── FrameWarper.*         # 32f/16u/8u dispatcher + fast multi-core SIMD CPU warper
│   ├── GpuWarperCuda.*       # Dynamic libcuda.so.1 / nvcuda.dll (Zero-Copy OFX CUDA + persistent direct-DMA worker)
│   ├── GpuWarperGL.*         # Zero-Copy OpenFX OpenGL 3.3 Core GLSL shader
│   ├── GpuWarperVulkan.*     # Dynamic libvulkan.so.1 cross-vendor compute warper
│   ├── ProgressUI.*          # Native Linux progress dialog (kdialog / zenity / yad)
│   └── LightFlowOFX.cpp      # OpenFX 1.4 plugin entry point & lifecycle
├── tests/
│   └── test_ofx_harness.cpp  # Real OpenFX 1.4 host simulator, regression & GPU/CPU benchmarks
└── third_party/
    └── openfx/include/       # Official OpenFX 1.4 C API headers (BSD-3-Clause)
```

---

## Platform Support

- **Officially supported:** **Linux** (`x86_64` and `arm64`) — run `./install.sh` from any folder.
- **Windows (Win64 — No Compiling Required):** Every push/release automatically builds a standalone, statically linked **`LightFlowStabilizer-Win64.zip`** via GitHub Actions (zero external OpenCV/zlib/CRT DLL dependencies). Windows users simply unzip it and double-click **`install_windows.bat`** to install into `C:\Program Files\Common Files\OFX\Plugins\` and refresh Lightworks' OpenFX cache.
- **macOS (Universal: Apple Silicon & Intel — No Compiling Required):** Automated GitHub Actions builds produce a self-contained static Universal 2 **`LightFlowStabilizer-macOS-Universal.zip`** (`arm64` + `x86_64`, macOS 12+) with a native Cocoa progress bar (`src/ProgressUI_mac.mm`) and 1-click **`install_macos.command`** installer. See [CONTRIBUTING.md](CONTRIBUTING.md) for details.

## Credits & Acknowledgements

Special thanks to **hugly** (Lightworks community forum) for extensive Windows & Lightworks testing, detailed performance benchmarking, and invaluable UI, overlay, and workflow feedback that directly shaped LightFlow Stabilizer.

> Also looking for a standalone desktop version with hardware `NVDEC`/`NVENC` batch processing and built-in benchmarking? Check out **[LightFlowStabilizer-App](https://github.com/DanasAnis/LightFlowStabilizer-App)**.

## Support This Project

LightFlow Stabilizer is completely free and open-source. Building, testing, and refining these plugins takes meaningful time and resources — if this tool helps your editing workflow and you would like to support ongoing development, any contribution via **[PayPal](https://paypal.me/DanasAnis)** is deeply appreciated. Thank you!

## License & Third-Party Notices

- LightFlow Stabilizer source code is licensed under the **[MIT License](LICENSE)**.
- OpenFX API headers in `third_party/openfx/include/` are licensed under the **[BSD-3-Clause License](third_party/openfx/LICENSE)** by the OpenFX project.
- Uses **OpenCV** (Apache 2.0) and **zlib** (zlib License).

## Disclaimer

> This project was created with AI assistance (Google Gemini) to solve my own video-editing workflow needs and is shared publicly in the hope that others find it useful and may want to improve it. All code and tools are provided "as is" under the MIT License, without warranty of any kind. Use at your own risk — please back up important projects before testing.

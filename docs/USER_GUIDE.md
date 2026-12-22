# LightFlow Stabilizer — User Guide

Welcome to **LightFlow Stabilizer**! This guide walks through installation, day-to-day usage in Lightworks, every control in the effect panel, recommended recipes for common shots, and tips for fast 4K exports.

---

## 1. Installation (Linux)

### Dependencies

Make sure you have a C++17 compiler, CMake, OpenCV development headers, and zlib installed:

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

### Build & Install

Open a terminal inside the downloaded `LightFlowStabilizer` folder (anywhere on your disk) and run:

```bash
chmod +x install.sh
./install.sh
```

What `install.sh` does:
1. Compiles `LightFlowStabilizer.ofx.bundle` in Release mode with optimizations.
2. Installs the bundle into `/usr/OFX/Plugins/` (or a custom directory if you run `OFX_INSTALL_DIR=/your/path ./install.sh`).
3. Backs up and clears Lightworks' OpenFX plugin cache (`~/Lightworks/Plug-Ins/OpenFxPluginCache.xml`) so Lightworks discovers the new build cleanly on next launch.

> **Tip:** Close Lightworks before running `./install.sh`, then reopen Lightworks so it scans the new plugin.

---

## 2. Step-by-Step Workflow in Lightworks

1. **Apply the Effect:**
   Open the **VFX** tab, go to **Plugins → Stabilize**, and drag **LightFlow Stabilizer** onto your shaky clip.
   *(Until you click Stabilize, your clip passes through bit-for-bit untouched.)*
2. **Analyze Motion:**
   Click the **Stabilize** button at the top of the effect settings.
   - A native progress window appears showing live percentage, frame progress, estimated time left, and a **Cancel** button.
   - Analysis runs once per clip and tracks all three motion models simultaneously.
   - When finished, **Status** updates with a concise summary such as:
     `320f | Similarity | +6.4% | 89%`
3. **Tune Interactively (No Re-Analysis Needed!):**
   Switch **Mode** (`Perspective`, `Similarity`, `Translation`, `Translation + Horizon`), toggle **Camera Lock**, or move **Smooth**, **Strength**, **Crop Ratio**, **Roll Shutter**, and **Zoom**. Changes recalculate instantaneously.
4. **Compare Before & After:**
   Drag **Split Wipe** left/right to view Stabilized (left) vs Original (right) live on your viewer.
5. **Save & Export:**
   Export your sequence as usual. Your analyzed motion data is saved inside the Lightworks project and carried automatically into background renders and exports—no intermediate files are created.

---

## 3. Control Reference

### Analysis Controls *(Top of Panel)*

| Control | Description |
| :--- | :--- |
| **Status** | Read-only summary showing analyzed frame count, active mode, required auto-zoom percentage, tracking confidence, and detected shot count (if cuts exist). |
| **Tracking** | The *only* pre-analysis setting (placed right above **STABILIZE**):<br>• **Standard (Default):** 960px proxy, every frame — balanced accuracy & speed.<br>• **High:** 1280px proxy, every frame — maximum precision for fine detail / heavy 4K telephoto.<br>• **Fast:** 640px proxy, every frame — lighter tracking while keeping full output resolution.<br>• **Fast (2x Step):** 640px proxy, samples every 2nd frame with exact mathematical half-step splitting — **~2× faster analysis in Lightworks**, great for 50/60fps footage and gentle handheld pans.<br>*(Output is always full native resolution regardless of Tracking mode.)* |
| **STABILIZE** | Runs bidirectional optical-flow tracking across the clip and solves the initial optimal camera path. |
| **Reset Analysis** | Clears stored motion data and returns to bit-exact original passthrough. |

### Core Stabilization Controls

| Control | Default | What It Does |
| :--- | :---: | :--- |
| **Mode** | `Similarity` | **Similarity (4-DOF, Default):** Removes pan, tilt, roll, and zoom cleanly — natural first-click results across most handheld footage.<br>**Perspective (8-DOF):** Removes pan, tilt, roll, zoom, and perspective/keystone wobble.<br>**Translation + Horizon (3-DOF Rigid):** Removes X/Y shake and actively steadies horizon & vertical roll (Z-axis rotation) with **no zoom pumping and no perspective wobble**. Ideal for architecture, landscapes, and gimbal-like walking shots.<br>**Translation (2-DOF):** Removes X/Y jitter only (roll-decoupled). Safest for chaotic scenes or heavy foreground motion.<br>*(Tip: Save your favorite mode as a Lightworks Template or Resolve Preset for 1-click recall.)* |
| **Camera Lock** | `Off` | Locks the shot to a stationary tripod-like view anchored at the **midpoint** of the clip (minimizing zoom). Best for handheld static shots, interviews, or telephoto locks. |
| **Zoom** | `Auto Fixed` | **Auto Fixed:** Applies the exact minimum constant zoom needed across the clip so no black borders ever appear and framing never breathes.<br>**Auto Dynamic:** Gently zooms in only around shaky moments and relaxes back to `1.0x` native pixels during calm sections.<br>**Off:** Disables auto-zoom so you can reframe manually or use Edge Fill. |
| **Crop Ratio** | `0.50` | Controls your maximum zoom/quality budget.<br>• **Higher (`0.70–0.90`):** Preserves more of the original frame (less zoom, sharper image) by gently dampening stabilization on extreme bumps.<br>• **Lower (`0.10–0.40`):** Allows stronger crop/zoom (up to 40–50%) for heavily shaken footage. |
| **Smooth** | `0.35` | Strength of camera path smoothing (`0.0` = micro-jitter removal only, `0.35` = gimbal-like handheld, `0.75–1.0` = floating steadicam). |
| **Strength** | `1.00` | Blends between raw handheld motion (`0.0`) and full stabilization (`1.0`). Keyframable! |

### Compare & Overlay

| Control | Default | What It Does |
| :--- | :---: | :--- |
| **Split Wipe** | `1.0` | Drag left to wipe between Stabilized (left) and Original (right). Keyframable for before/after demos. |
| **Overlay** | `Off` | **Off (Default):** Clean video output.<br>**Motion Guide:** Top-left semi-transparent dark rounded badge with an original glossy cartoon red shark inside a live-warped viewport frame (green = smooth, amber/orange = Crop Ratio clamping) plus live zoom & roll readout.<br>**Motion Guide (Minimal):** Same live-warped corner badge with a sleek geometric coral-red shark silhouette.<br>**Diagnostics HUD:** Safe-crop frame border, center crosshair, and frame/zoom/engine telemetry banner.<br>**Both:** Shows Motion Guide (cartoon shark) and Diagnostics HUD stacked cleanly without overlap. |

### Advanced Settings *(Collapsed by Default)*

| Control | Default | What It Does |
| :--- | :---: | :--- |
| **Path Solver** | `Cinematic L1` | **Cinematic L1:** Produces steady holds, linear pans, and natural ease-in/out.<br>**Gaussian:** Classic smooth zero-phase low-pass filter; helpful for fast erratic sports/action. |
| **Resampling** | `Lanczos-4` | **Lanczos-4 (Default):** Sharpest output for both timeline playback and export.<br>**Bicubic:** Smooth with minimal ringing on hard graphics/text.<br>**Bilinear:** Ultra-fast zero-PCIe `AVX2+FMA` CPU filter (~120 fps @ 4K) when cutting on CPU-only machines. |
| **Acceleration** | `Auto` | **Auto:** Automatically uses zero-copy OpenFX CUDA/OpenGL if provided by the host, otherwise persistent-worker Direct-DMA CUDA (NVIDIA) → Vulkan Compute (AMD/Intel/NVIDIA) → Fast `AVX2+FMA` Multi-Core CPU.<br>You can also force **CUDA**, **Vulkan**, or **CPU** directly. |
| **Engine** | *(Read-only)* | Live status line showing the active compute backend (`● GPU (CUDA)`, `● GPU (OpenGL)`, `● GPU (Vulkan)`, or `○ CPU (Multi-Core)`). |
| **Manual Zoom** | `0.0%` | Extra zoom percentage stacked on top of Auto-Zoom (or standalone when Zoom is `Off`). Keyframable. |
| **Roll Shutter** | `0.0` | Compensates CMOS rolling-shutter ("jello"/skew) wobble on mirrorless cameras and smartphones (`0.0` = off, `0.35–0.65` typical). |
| **Edge Fill** | `Black` | Border fill mode (`Black`, `Mirror`, or `Replicate`) used only when **Zoom** is set to `Off`. |

---

## 4. Recommended Shot Recipes

- **Handheld Walking / Travel B-Roll:**
  `Mode: Similarity` (or `Perspective`) · `Path Solver: Cinematic L1` · `Smooth: 0.40–0.55` · `Crop Ratio: 0.45` · `Zoom: Auto Fixed`
- **Handheld Static Shot (Fake Tripod):**
  `Camera Lock: On` · `Mode: Similarity` (or `Perspective`) · `Crop Ratio: 0.55`
- **Large Moving Foreground Subject (Passing Train / Crowd / Vlog):**
  Automatic multi-tier background-lock RANSAC handles moving foregrounds automatically — just click **Stabilize** with `Mode: Similarity` or `Translation + Horizon`.
- **Maximum Sharpness on Mostly Calm Clip with One Brief Bump:**
  `Zoom: Auto Dynamic` · `Crop Ratio: 0.70` · `Resampling: Lanczos-4`
- **Strong Foreground Parallax / Architecture / Level Horizon (No Perspective Wobble):**
  Switch `Mode` to **`Translation + Horizon`** — removes X/Y jitter and keeps the horizon & vertical lines locked steady with zero zoom pumping or keystone warping (instant switch, no re-analysis!).

---

## 5. Performance & 4K Export Tips

- **GPU Verification:** Check the **Engine** readout under **Acceleration** (`● GPU (CUDA)`, `● GPU (OpenGL)`, `● GPU (Vulkan)`, or `○ CPU (Multi-Core)`).
- **4K Timeline Scrubbing on CPU-Only Machines:** On GPU systems, **Lanczos-4** is already fast; on CPU-only machines editing 4K, you can switch **Resampling** to `Bilinear` while cutting and switch back to `Lanczos-4` before export.
- **Long Clips (Multi-Minute Footage):** Switch **Tracking** right above **STABILIZE** to `Fast (2x Step)` for ~2× faster analysis on 50/60fps or smooth handheld footage (or `Fast` for every-frame 640px tracking). You can also analyze with **Lightworks Proxies enabled** (or temporarily on **8-bit** GPU precision) — because LightFlow's stored trajectory is 100% resolution- and bit-depth-independent, switching proxies off / back to 16-bit or 32-bit float renders and exports at full native 4K quality with zero re-analysis!
- **Faster 4K Exports in Lightworks:** In Lightworks **Project → Video → GPU Precision**, `32-bit float` transfers `132 MB` per 4K frame (`265 MB` round-trip on CPU-buffered OFX paths). If your source media is standard 8-bit or 10-bit footage and you don't require HDR float headroom, switching GPU Precision to **16-bit** (or **8-bit**) cuts memory transfer by **2×–4×** and speeds up 4K exports significantly.
- **Trimmed Clips:** Apply LightFlow *after* making rough trims on long clips so analysis only tracks the frames you actually use.

---

## 6. Troubleshooting

- **Plugin doesn't appear in Lightworks after install:**
  Confirm `/usr/OFX/Plugins/LightFlowStabilizer.ofx.bundle/Contents/Linux-x86-64/LightFlowStabilizer.ofx` exists, close Lightworks, delete `~/Lightworks/Plug-Ins/OpenFxPluginCache.xml`, and relaunch Lightworks.
- **No progress bar appears during analysis:**
  LightFlow uses a built-in dark progress dialog via Python (`python3-gi` / `python3-tk`) and falls back to `kdialog` (KDE) or `zenity` (GNOME/XFCE). Analysis still works normally without them—they only provide the floating progress dialog.
- **Image looks slightly warped on a shot with objects very close to the camera:**
  Switch **Mode** from `Perspective` to `Similarity` or `Translation`.
- **Re-analyzing after trimming or replacing a clip:**
  Click **Reset Analysis** and then **Stabilize** again to refresh the motion table for the new frame range.

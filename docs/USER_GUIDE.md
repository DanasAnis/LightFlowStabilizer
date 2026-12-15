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
   - When finished, **Status** updates with a summary such as:
     `Analyzed 320f | Perspective | Zoom +6.4% | Track 89%`
3. **Tune Interactively (No Re-Analysis Needed!):**
   Switch **Mode** (`Perspective`, `Similarity`, `Translation`, `Translation + Horizon`), toggle **Camera Lock**, or move **Smooth**, **Strength**, **Crop Ratio**, **Roll Shutter**, and **Zoom**. Changes recalculate instantaneously.
4. **Compare Before & After:**
   Drag **Split Wipe** left/right to view Stabilized (left) vs Original (right) live on your viewer.
5. **Save & Export:**
   Export your sequence as usual. Your analyzed motion data is saved inside the Lightworks project and carried automatically into background renders and exports—no intermediate files are created.

---

## 3. Control Reference

### Analysis Controls

| Control | Description |
| :--- | :--- |
| **Stabilize** | Runs bidirectional optical-flow tracking across the clip and solves the initial optimal camera path. |
| **Reset Analysis** | Clears stored motion data and returns to bit-exact original passthrough. |
| **Status** | Read-only summary showing analyzed frame count, active mode, required auto-zoom percentage, tracking confidence, and detected shot count (if cuts exist). |

### Core Stabilization Controls

| Control | Default | What It Does |
| :--- | :---: | :--- |
| **Mode** | `Perspective` | **Perspective (8-DOF):** Removes pan, tilt, roll, zoom, and perspective/keystone wobble. Best all-rounder.<br>**Similarity (4-DOF):** Removes pan, tilt, roll, and zoom only. Use if strong foreground/background parallax causes slight perspective warping.<br>**Translation + Horizon (3-DOF Rigid):** Removes X/Y shake and actively steadies horizon & vertical roll (Z-axis rotation) with **no zoom pumping and no perspective wobble**. Ideal for architecture, landscapes, and gimbal-like walking shots.<br>**Translation (2-DOF):** Removes X/Y jitter only (roll-decoupled). Safest for chaotic scenes or heavy foreground motion. |
| **Camera Lock** | `Off` | Locks the shot to a stationary tripod-like view anchored at the **midpoint** of the clip (minimizing zoom). Best for handheld static shots, interviews, or telephoto locks. |
| **Zoom** | `Auto (Fixed Clip)` | **Auto (Fixed Clip):** Applies the exact minimum constant zoom needed across the clip so no black borders ever appear and framing never breathes.<br>**Auto (Dynamic):** Gently zooms in only around shaky moments and relaxes back to `1.0x` native pixels during calm sections.<br>**Off (Manual Only):** Disables auto-zoom so you can reframe manually or use Edge Fill. |
| **Crop Ratio** | `0.50` | Controls your maximum zoom/quality budget.<br>• **Higher (`0.70–0.90`):** Preserves more of the original frame (less zoom, sharper image) by gently dampening stabilization on extreme bumps.<br>• **Lower (`0.10–0.40`):** Allows stronger crop/zoom (up to 40–50%) for heavily shaken footage. |
| **Smooth** | `0.35` | Strength of camera path smoothing (`0.0` = micro-jitter removal only, `0.35` = gimbal-like handheld, `0.75–1.0` = floating steadicam). |
| **Strength** | `1.00` | Blends between raw handheld motion (`0.0`) and full stabilization (`1.0`). Keyframable! |

### Quality, Tracking & Diagnostics

| Control | Default | What It Does |
| :--- | :---: | :--- |
| **Path Solver** | `Cinematic L1` | **Cinematic L1 (Optimal Path):** Produces steady holds, linear pans, and natural ease-in/out.<br>**Zero-Phase Gaussian:** Classic smooth low-pass filter; helpful for fast erratic sports/action. |
| **Resampling Quality** | `Auto (Fast Preview / Lanczos-4 Export)` | **Auto (Recommended):** Automatically uses ultra-fast multi-core Bilinear for smooth timeline playback/scrubbing, and switches to full **Lanczos-4** during Export.<br>**Lanczos-4 (Always Highest Quality):** Sharpest output for both preview and export.<br>**Bicubic (Always Balanced):** Smooth with minimal ringing on hard graphics/text.<br>**Bilinear (Always Fastest):** Fastest mode for both preview and export. |
| **GPU / Acceleration** | `Auto` | **Auto (CUDA / OpenGL / Vulkan):** Automatically uses zero-copy OpenFX CUDA/OpenGL if provided by the host, otherwise 4-stream pinned CUDA (NVIDIA) → Vulkan Compute (AMD/Intel/NVIDIA) → Fast Multi-Core CPU.<br>You can also force **CUDA GPU**, **Vulkan GPU**, or **CPU (Fast Multi-Core)** for testing. |
| **Manual Zoom** | `0.0%` | Extra zoom percentage stacked on top of Auto-Zoom (or standalone when Zoom is `Off`). Keyframable. |
| **Roll Shutter** | `0.0` | Compensates CMOS rolling-shutter ("jello"/skew) wobble on mirrorless cameras and smartphones (`0.0` = off, `0.35–0.65` typical). |
| **Edge Fill (Zoom Off)** | `Black` | Border fill mode (`Black`, `Mirror (Reflect)`, or `Replicate`) used only when **Zoom** is set to `Off`. |
| **Tracking Accuracy** | `Standard (960px)` | Resolution of the internal optical-flow tracking proxy (`Fast 640px`, `Standard 960px`, `High 1280px`). Only affects analysis speed/precision—output is always full original resolution. *(Re-click **Stabilize** after changing this.)* |
| **Center Mask** | `0.0` | Excludes a central square fraction (`0.0` to `0.7`) from tracking. Useful when a large moving person fills the center of the frame. *(Re-click **Stabilize** after changing this.)* |
| **Split Wipe** | `1.0` | Drag left to wipe between Stabilized (left) and Original (right). Keyframable for before/after demos. |
| **Show Diagnostics Overlay** | `Off` | Displays the safe-frame crop border (green = normal, amber = Crop Ratio dampening active), center crosshair, zoom readout, and active GPU/CPU backend. |

---

## 4. Recommended Shot Recipes

- **Handheld Walking / Travel B-Roll:**
  `Mode: Perspective` · `Path Solver: Cinematic L1` · `Smooth: 0.40–0.55` · `Crop Ratio: 0.45` · `Zoom: Auto (Fixed Clip)`
- **Handheld Static Shot (Fake Tripod):**
  `Camera Lock: On` · `Mode: Perspective` (or `Similarity`) · `Crop Ratio: 0.55`
- **Talking Head / Vlog (Person Moving in Center):**
  `Center Mask: 0.35–0.50` → click **Stabilize** → `Mode: Similarity` or `Translation` · `Smooth: 0.35`
- **Maximum Sharpness on Mostly Calm Clip with One Brief Bump:**
  `Zoom: Auto (Dynamic)` · `Crop Ratio: 0.70` · `Resampling Quality: Lanczos-4`
- **Strong Foreground Parallax / Architecture / Level Horizon (No Perspective Wobble):**
  Switch `Mode` to **`Translation + Horizon`** — removes X/Y jitter and keeps the horizon & vertical lines locked steady with zero zoom pumping or keystone warping (instant switch, no re-analysis!).

---

## 5. Performance & 4K Export Tips

- **GPU Usage:** Enable **Show Diagnostics Overlay** briefly to verify which backend is active (`CUDA GPU`, `Vulkan GPU`, `OpenGL GPU`, or `CPU (Multi-Core SIMD)`).
- **4K Timeline Scrubbing:** Leave **Resampling Quality** on the default `Auto (Fast Preview / Lanczos-4 Export)` — it uses ultra-fast direct multi-core Bilinear while editing and automatically renders full Lanczos-4 on Export.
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

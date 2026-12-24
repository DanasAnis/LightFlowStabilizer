# LightFlow Stabilizer — User Guide

Welcome to **LightFlow Stabilizer**! This guide walks through installation, day-to-day usage in Lightworks, a complete plain-English explanation of every control and status readout, recommended shot recipes, and performance tips.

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
   *(Until you click **STABILIZE**, your clip passes through bit-for-bit untouched.)*
2. **Choose Tracking & Analyze:**
   Leave **Tracking** on `Standard` (recommended) and click **STABILIZE** at the top of the panel.
   - A native progress window appears showing live percentage, frame progress, **live `fps`**, estimated time left, and a **Cancel** button.
   - Analysis runs once per clip and tracks all four motion models simultaneously.
   - When finished, **Status** (directly below the buttons) updates with a clear summary starting with the Tracking mode used, such as:
     `Standard (960) | 1626f | Zoom +8.4% | Track 92%`
3. **Tune Interactively (No Re-Analysis Needed!):**
   Switch **Mode** (`Perspective`, `Similarity`, `Translation`, `Translation + Horizon`), toggle **Camera Lock**, or adjust **Zoom**, **Crop Ratio**, **Smooth**, **Strength**, **Roll Shutter**, or **Manual Zoom**. Every change recalculates instantaneously.
4. **Compare Before & After:**
   Drag **Split Wipe** left/right to view Stabilized (left) vs Original (right), or toggle **Overlay → Motion Guide** / **Motion Guide (Minimal)** to inspect stabilization live in the top-left corner.
5. **Save & Export:**
   Leave **Overlay** on `Off` and export normally. Your analyzed motion data is saved inside the Lightworks project and carried automatically into background renders and exports—no intermediate files are created.

---

## 3. Complete Control Reference (Top to Bottom)

Everything at the top of the panel is for **analyzing** the clip; every control below **Status** updates **live without re-analyzing**.

### Analysis Controls *(Top of Panel)*

| Control | Default | What It Does & How to Use It |
| :--- | :---: | :--- |
| **Tracking** | `Standard (960)` | **The *only* setting you choose before clicking STABILIZE.** Includes both fixed target widths and relative source scales for easy side-by-side testing (output is always full native resolution):<br>• **Standard (`960`, Default):** Fixed 960px target width (capped at source width) — equals `1/4` on 4K, `1/2` on 1080p, native on SD.<br>• **High (`1280`):** Fixed 1280px target width for finer telephoto detail.<br>• **Fast (`640`):** Fixed 640px target width.<br>• **Faster (`640 1/2 rate`):** 640px width sampling every **2nd frame** with mathematical half-step splitting (~2× faster in Lightworks; best for 50/60fps & gentle pans).<br>• **Original size / 1/2 size / 1/4 size / 1/8 size:** Relative tracking scales proportional to your source resolution (safe floor of 160px on small clips). |
| **STABILIZE** | *(Button)* | Scans every frame of the clip with bidirectional optical flow and stores a compact motion table inside the effect. Clicking **STABILIZE** again safely replaces the previous analysis (e.g. after trimming a clip or changing **Tracking**). A live progress bar displays frame progress, percentage, **live `fps`**, ETA, and a **Cancel** button. |
| **Reset Analysis** | *(Button)* | Deletes the stored motion table and returns the clip to **bit-exact untouched passthrough** without removing the effect or losing your slider settings/templates (useful for clean A/B comparisons or clearing stale tracking data after replacing/slipping media). |
| **Status** | *(Read-only)* | Self-explanatory summary of your analyzed clip (also shown at the start of the **Diagnostics HUD** banner), e.g. `1/4 size | 1626f | Zoom +8.4% | Track 92%`:<br>• **`1/4 size`** — Exact **Tracking** mode used for the current analysis (saved with the clip!).<br>• **`1626f`** — Total frames analyzed (confirms the whole clip was tracked).<br>• **`Zoom +8.4%`** — Current Auto-Zoom magnification applied *(if this number feels too high, raise **Crop Ratio** to preserve more sharpness)*!<br>• **`Track 92%`** — Average tracking confidence *(very low % indicates heavy motion blur or extreme foreground occlusion)*.<br>• **`N shots`** *(shown only when cuts exist)* — Number of separate shots split by automatic scene-cut detection. |

### Core Stabilization & Compare Controls *(Live — No Re-Analysis Needed)*

| Control | Default | What It Does & How to Use It |
| :--- | :---: | :--- |
| **Mode** | `Similarity` | Choose how many axes of camera shake to correct (all modes are computed from the same single analysis pass, so switching is instant):<br>• **Similarity (4-DOF, Default):** Corrects pan, tilt, roll, and zoom — natural first-click results across almost all handheld footage.<br>• **Perspective (8-DOF):** Corrects pan, tilt, roll, zoom, *and* perspective/keystone wobble (great for wide-angle architectural/landscape shots without close foreground parallax).<br>• **Translation + Horizon (3-DOF Rigid):** Corrects X/Y shake and locks horizon & vertical roll (Z-axis rotation) with **zero zoom pumping and zero perspective warping** — ideal when Perspective feels wobbly.<br>• **Translation (2-DOF):** Corrects X/Y jitter only (roll-decoupled). Safest for chaotic scenes or extreme foreground parallax.<br>*(Tip: Save your favorite starting preset as a Lightworks Effect Template for 1-click recall.)* |
| **Camera Lock** | `Off` | Locks the camera to a **stationary tripod-like view** anchored at the clip's midpoint (minimizing zoom). Best for handheld static shots, interviews, or telephoto locks where you don't want any camera drift. |
| **Zoom** | `Auto Fixed` | Controls how black stabilization borders are hidden:<br>• **Auto Fixed (Default):** Applies the smallest constant zoom needed across the clip so black edges never appear and framing never "breathes".<br>• **Auto Dynamic:** Zooms in gently only around shaky bumps and relaxes back to `1.0x` native sharpness during calm sections.<br>• **Off:** Disables automatic zoom so you can inspect the raw stabilization borders, crop manually via **Manual Zoom**, or use **Edge Fill**. |
| **Crop Ratio** | `0.50` | Controls your maximum zoom/sharpness budget:<br>• **Higher (`0.70–0.90`):** Preserves more of the original frame (less zoom, higher sharpness) by smoothly relaxing stabilization on isolated extreme bumps.<br>• **Lower (`0.10–0.40`):** Allows stronger zoom/cropping so even large jolts are smoothed completely. |
| **Smooth** | `0.35` | Controls how strongly the camera path is smoothed (`0.0` = removes high-frequency micro-jitter while keeping handheld feel, `0.35` = gimbal-like, `0.75–1.0` = floating steadicam). |
| **Strength** | `1.00` | Blends smoothly between untouched original motion (`0.0`) and full stabilization (`1.0`). Keyframable! |
| **Split Wipe** | `1.00` | Drag left to wipe between **Stabilized (left)** and **Original (right)** live in the viewer. Keyframable for before/after demos. |
| **Overlay** | `Off` | Optional visual helper burned into the preview (remember to leave **Off** for final exports!):<br>• **Off (Default):** Clean video output.<br>• **Motion Guide:** Top-left semi-transparent dark rounded badge showing a static reference box, a live-warped viewport outline (green = smooth, amber/orange = Crop Ratio damping active), the shaded **Cartoon Red Shark**, and a live Zoom (`Z`) & Roll (`R`) readout.<br>• **Motion Guide (Minimal):** Same crisp top-left geometric reference box, live-warped viewport outline, reticle, and Zoom/Roll readout — **without the shark logo**.<br>• **Diagnostics HUD:** Full-frame safe-crop box, center crosshair, and status telemetry banner.<br>• **Both:** Stacks **Motion Guide** and **Diagnostics HUD** cleanly without overlap. |

### Advanced Settings *(Collapsed by Default — All Live, No Re-Analysis Needed)*

| Control | Default | What It Does & How to Use It |
| :--- | :---: | :--- |
| **Path Solver** | `Cinematic L1` | **Cinematic L1 (Default):** Produces steady tripod holds, clean constant-speed pans, and natural ease-in/out.<br>**Gaussian:** Classic smooth low-pass smoothing; helpful for continuous fast-moving action/sports. |
| **Resampling** | `Lanczos-4` | Pixel interpolation filter used during **playback and export rendering** *(does not affect analysis)*:<br>• **Lanczos-4 (Default):** Sharpest detail preservation for both timeline playback and final exports.<br>• **Bicubic:** Slightly softer with minimal edge ringing on sharp text/graphics.<br>• **Bilinear:** Fastest CPU filter (~120 fps @ 4K on multi-core CPUs) when editing 4K without a dedicated GPU. |
| **Acceleration** | `Auto` | Compute backend used for **playback and export frame warping** *(does not affect analysis)*:<br>• **Auto (Default):** Automatically picks Zero-Copy OpenFX CUDA/OpenGL if supported by the host, otherwise Direct-DMA CUDA (NVIDIA) → Vulkan Compute (AMD/Intel/NVIDIA) → Multi-Core `AVX2+FMA` CPU.<br>• You can also force **CUDA**, **Vulkan**, or **CPU** manually for testing. |
| **Engine** | *(Read-only)* | Live readout showing which backend is currently rendering frames (`● GPU (CUDA)`, `● GPU (OpenGL)`, `● GPU (Vulkan)`, or `○ CPU (Multi-Core)`). |
| **Manual Zoom** | `0.0%` | Extra manual zoom (`0%–50%`) stacked on top of Auto-Zoom (or standalone when **Zoom** is `Off`). Keyframable and instant (`O(1)`). |
| **Roll Shutter** | `0.0` | Compensates CMOS rolling-shutter ("jello"/vertical-line skew) wobble from mirrorless cameras and phones (`0.0` = off, `0.35–0.65` typical). |
| **Edge Fill** | `Black` | Border fill mode (`Black`, `Mirror`, or `Replicate`) used only when **Zoom** is set to `Off`. |

---

## 4. Recommended Shot Recipes

- **Handheld Walking / Travel B-Roll:**
  `Mode: Similarity` (or `Perspective`) · `Path Solver: Cinematic L1` · `Smooth: 0.40–0.55` · `Crop Ratio: 0.45` · `Zoom: Auto Fixed`
- **Handheld Static Shot (Fake Tripod):**
  `Camera Lock: On` · `Mode: Similarity` (or `Perspective`) · `Crop Ratio: 0.55`
- **Large Moving Foreground Subject (Passing Train / Crowd / Vlog):**
  Automatic multi-tier background-lock RANSAC handles moving foregrounds automatically — just click **STABILIZE** with `Mode: Similarity` or `Translation + Horizon`.
- **Maximum Sharpness on Mostly Calm Clip with One Brief Bump:**
  `Zoom: Auto Dynamic` · `Crop Ratio: 0.70` · `Resampling: Lanczos-4`
- **Strong Foreground Parallax / Architecture / Level Horizon (No Perspective Wobble):**
  Switch `Mode` to **`Translation + Horizon`** — removes X/Y jitter and keeps the horizon & vertical lines locked steady with zero zoom pumping or keystone warping (instant switch, no re-analysis!).

---

## 5. Performance: Analysis Speed vs. Playback/Export Speed

It helps to understand that **Analysis** and **Playback/Export Rendering** are two completely different stages:

1. **Analysis Speed (Clicking `STABILIZE`):**
   - LightFlow's own optical-flow tracking runs in background CPU threads at **300–1,000+ fps** (`~1–3 ms/frame`).
   - Inside Lightworks, **~90% of the analysis wait time is the host's own frame-fetch call (`clipGetImage`)** decoding and transferring frames to the OpenFX plugin. That is why on fast modern CPUs, `Fast`, `Standard`, and `High` Tracking modes often finish in nearly the same time!
   - **How to speed up analysis on long multi-minute clips:**
     - **Option A (Zero Quality Loss — Best!):** Enable **Lightworks Proxies** (or temporarily switch Lightworks *Project → Video → GPU Precision* to **8-bit**) while clicking **STABILIZE**. Because LightFlow's stored motion path is **100% resolution- and bit-depth-independent**, switching proxies off / back to 16-bit or 32-bit float renders and exports at full native 4K quality with **no re-analysis needed**!
     - **Option B (50/60fps & Gentle Pans):** Pick **`Tracking → Fast (50/60fps 2x)`** right above **STABILIZE** — it asks the host for half as many frames (~2× faster analysis).
     - **Option C:** Apply LightFlow *after* rough-trimming long clips so only the frames you actually keep are analyzed.

2. **Playback & Export Rendering Speed (After Analysis Is Done):**
   - Once analyzed, frame warping is accelerated by **Direct-DMA CUDA** (~80 fps @ 4K 16-bit, ~49 fps @ 4K 32-bit float, ~190 fps @ 1080p in full **Lanczos-4**), **Vulkan Compute**, or **`AVX2 + FMA` Multi-Core CPU** (~72 fps @ 1080p Lanczos-4, ~120 fps @ 4K Bilinear).
   - Check the **Engine** line under **Advanced Settings** to verify your active GPU backend (`● GPU (CUDA)` / `● GPU (Vulkan)`).
   - In Lightworks **Project → Video → GPU Precision**, `16-bit` cuts 4K OpenFX memory transfers in half compared to `32-bit float` (`66 MB` vs `132 MB` per frame) and gives noticeably smoother 4K timeline playback & faster exports for standard 8-bit/10-bit footage.

---

## 6. Troubleshooting

- **Plugin doesn't appear in Lightworks after install:**
  Confirm `/usr/OFX/Plugins/LightFlowStabilizer.ofx.bundle/Contents/Linux-x86-64/LightFlowStabilizer.ofx` exists, close Lightworks, delete `~/Lightworks/Plug-Ins/OpenFxPluginCache.xml`, and relaunch Lightworks.
- **No progress bar appears during analysis:**
  LightFlow uses a built-in dark progress dialog via Python (`python3-gi` / `python3-tk`) and falls back to `kdialog` (KDE) or `zenity` (GNOME/XFCE). Analysis still works normally without them—they only provide the floating progress dialog.
- **Image looks slightly warped on a shot with objects very close to the camera:**
  Switch **Mode** from `Perspective` to `Similarity`, `Translation + Horizon`, or `Translation`.
- **Re-analyzing after trimming or replacing a clip:**
  Click **Reset Analysis** and then **STABILIZE** again to refresh the motion table for the new frame range.

#!/usr/bin/env bash
set -euo pipefail

# Works from any folder on any Linux machine
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build"
BUNDLE_NAME="LightFlowStabilizer.ofx.bundle"
TARGET_DIR="${OFX_INSTALL_DIR:-/usr/OFX/Plugins}"

for tool in cmake g++; do
    if ! command -v "${tool}" >/dev/null 2>&1; then
        echo "ERROR: '${tool}' is not installed. Please install CMake and a C++17 compiler first."
        echo "  Ubuntu/Debian: sudo apt install build-essential cmake libopencv-dev zlib1g-dev libgl-dev libvulkan-dev"
        echo "  Fedora:        sudo dnf install gcc-c++ cmake opencv-devel zlib-devel mesa-libGL-devel vulkan-headers"
        echo "  Arch Linux:    sudo pacman -S base-devel cmake opencv zlib libglvnd vulkan-headers"
        exit 1
    fi
done

echo "==> Building LightFlowStabilizer (Release)..."
cmake -S "${SCRIPT_DIR}" -B "${BUILD_DIR}" -DCMAKE_BUILD_TYPE=Release
cmake --build "${BUILD_DIR}" -j"$(nproc)"

BUNDLE_SRC="${BUILD_DIR}/${BUNDLE_NAME}"
if [[ ! -d "${BUNDLE_SRC}" ]]; then
    echo "ERROR: Built bundle not found at ${BUNDLE_SRC}"
    exit 1
fi

echo "==> Installing ${BUNDLE_NAME} to ${TARGET_DIR}/ (atomic unlink-and-replace)..."
DST_BUNDLE="${TARGET_DIR}/${BUNDLE_NAME}"
STAGE_BUNDLE="${TARGET_DIR}/.${BUNDLE_NAME}.tmp.$$"
if [[ -d "${TARGET_DIR}" && -w "${TARGET_DIR}" ]]; then
    rm -rf "${STAGE_BUNDLE}"
    cp -a "${BUNDLE_SRC}" "${STAGE_BUNDLE}"
    chmod -R a+rX "${STAGE_BUNDLE}"
    rm -rf "${DST_BUNDLE}"
    mv -f "${STAGE_BUNDLE}" "${DST_BUNDLE}"
else
    sudo mkdir -p "${TARGET_DIR}"
    sudo rm -rf "${STAGE_BUNDLE}"
    sudo cp -a "${BUNDLE_SRC}" "${STAGE_BUNDLE}"
    sudo chmod -R a+rX "${STAGE_BUNDLE}"
    sudo rm -rf "${DST_BUNDLE}"
    sudo mv -f "${STAGE_BUNDLE}" "${DST_BUNDLE}"
fi

if pgrep -x ntcardvt >/dev/null 2>&1; then
    echo "    Note: Lightworks is currently running (old plugin stays safely mapped until restart)."
fi

# Refresh Lightworks OpenFX cache so Lightworks rescans the updated plugin cleanly
LWKS_CACHE="${HOME}/Lightworks/Plug-Ins/OpenFxPluginCache.xml"
if [[ -f "${LWKS_CACHE}" ]]; then
    echo "==> Refreshing Lightworks OpenFX plugin cache..."
    cp -f "${LWKS_CACHE}" "${LWKS_CACHE}.bak"
    rm -f "${LWKS_CACHE}"
fi

echo ""
echo "==> Installed successfully!"
echo "    Bundle: ${TARGET_DIR}/${BUNDLE_NAME}"
echo "    Open Lightworks and look under: VFX -> Plugins -> Stabilize -> LightFlow Stabilizer"

#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUNDLE_NAME="LightFlowStabilizer.ofx.bundle"
TARGET_DIR="/Library/OFX/Plugins"
DST_BUNDLE="${TARGET_DIR}/${BUNDLE_NAME}"
SRC_BUNDLE=""

if [[ -f "${SCRIPT_DIR}/${BUNDLE_NAME}/Contents/MacOS/LightFlowStabilizer.ofx" ]]; then
    SRC_BUNDLE="${SCRIPT_DIR}/${BUNDLE_NAME}"
elif [[ -f "${SCRIPT_DIR}/build/${BUNDLE_NAME}/Contents/MacOS/LightFlowStabilizer.ofx" ]]; then
    SRC_BUNDLE="${SCRIPT_DIR}/build/${BUNDLE_NAME}"
fi

echo ""
echo "============================================================"
echo "  LightFlow Stabilizer - macOS OpenFX Installer"
echo "============================================================"

if [[ -z "${SRC_BUNDLE}" ]]; then
    echo ""
    echo "ERROR: Prebuilt macOS plugin not found:"
    echo "  ${BUNDLE_NAME}/Contents/MacOS/LightFlowStabilizer.ofx"
    echo ""
    echo "Please download the prebuilt LightFlowStabilizer-macOS zip from:"
    echo "  https://github.com/DanasAnis/LightFlowStabilizer/releases"
    echo ""
    read -r -p "Press Enter to close..."
    exit 1
fi

echo "  Source : ${SRC_BUNDLE}"
echo "  Target : ${DST_BUNDLE}"
echo ""
echo "Administrator password is required to install into ${TARGET_DIR}."

sudo mkdir -p "${TARGET_DIR}"

# Atomic unlink-and-replace install
STAGE_BUNDLE="${TARGET_DIR}/.${BUNDLE_NAME}.tmp.$$"
sudo rm -rf "${STAGE_BUNDLE}"
sudo cp -a "${SRC_BUNDLE}" "${STAGE_BUNDLE}"
sudo chmod -R a+rX "${STAGE_BUNDLE}"

# Strip Gatekeeper quarantine flag and ensure valid Apple Silicon ad-hoc signature
sudo xattr -dr com.apple.quarantine "${STAGE_BUNDLE}" 2>/dev/null || true
sudo codesign --force --deep --sign - "${STAGE_BUNDLE}" 2>/dev/null || true

sudo rm -rf "${DST_BUNDLE}"
sudo mv -f "${STAGE_BUNDLE}" "${DST_BUNDLE}"

# Refresh Lightworks OpenFX plugin cache so Lightworks rescans cleanly
LWKS_CACHE="${HOME}/Lightworks/Plug-Ins/OpenFxPluginCache.xml"
if [[ -f "${LWKS_CACHE}" ]]; then
    echo "Refreshing Lightworks OpenFX plugin cache..."
    cp -f "${LWKS_CACHE}" "${LWKS_CACHE}.bak"
    rm -f "${LWKS_CACHE}"
fi

echo ""
echo "Installed successfully!"
echo "  Bundle: ${DST_BUNDLE}"
echo ""
echo "Restart Lightworks (VFX -> Plugins -> Stabilize -> LightFlow Stabilizer)"
echo "or DaVinci Resolve to start using LightFlow Stabilizer."
echo ""
read -r -p "Press Enter to close..."

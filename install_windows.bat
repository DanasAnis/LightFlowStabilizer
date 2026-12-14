@echo off
setlocal EnableExtensions

set "SCRIPT_DIR=%~dp0"
set "BUNDLE_NAME=LightFlowStabilizer.ofx.bundle"
set "TARGET_DIR=C:\Program Files\Common Files\OFX\Plugins"
set "DST_BUNDLE=%TARGET_DIR%\%BUNDLE_NAME%"
set "SRC_BUNDLE="

:: Locate prebuilt Win64 bundle (Release zip root OR local CMake build folder)
if exist "%SCRIPT_DIR%%BUNDLE_NAME%\Contents\Win64\LightFlowStabilizer.ofx" (
    set "SRC_BUNDLE=%SCRIPT_DIR%%BUNDLE_NAME%"
) else if exist "%SCRIPT_DIR%build\%BUNDLE_NAME%\Contents\Win64\LightFlowStabilizer.ofx" (
    set "SRC_BUNDLE=%SCRIPT_DIR%build\%BUNDLE_NAME%"
)

if "%SRC_BUNDLE%"=="" (
    echo.
    echo ERROR: Prebuilt Windows plugin not found:
    echo   %BUNDLE_NAME%\Contents\Win64\LightFlowStabilizer.ofx
    echo.
    echo If you downloaded the source code instead of the Windows release zip, please download
    echo the prebuilt "LightFlowStabilizer-Win64.zip" from GitHub Releases / Actions Artifacts:
    echo   https://github.com/DanasAnis/LightFlowStabilizer/releases
    echo.
    pause
    exit /b 1
)

:: Check for Administrator privileges (required to write into C:\Program Files\Common Files\OFX\Plugins)
net session >nul 2>&1
if %errorlevel% neq 0 (
    echo Requesting Administrator permission to install into "%TARGET_DIR%"...
    powershell -NoProfile -ExecutionPolicy Bypass -Command "Start-Process -FilePath '%~f0' -Verb RunAs"
    exit /b %errorlevel%
)

echo.
echo ============================================================
echo   LightFlow Stabilizer - Windows OpenFX Installer
echo ============================================================
echo   Source : %SRC_BUNDLE%
echo   Target : %DST_BUNDLE%
echo.

if not exist "%TARGET_DIR%" mkdir "%TARGET_DIR%"

if exist "%DST_BUNDLE%" (
    echo Removing previous installation...
    rmdir /s /q "%DST_BUNDLE%"
)

echo Copying %BUNDLE_NAME%...
xcopy "%SRC_BUNDLE%" "%DST_BUNDLE%\" /E /I /Y /Q >nul
if %errorlevel% neq 0 (
    echo.
    echo ERROR: Failed to copy plugin bundle. Make sure Lightworks / Resolve are closed and try again.
    pause
    exit /b 1
)

:: Refresh Lightworks OpenFX plugin cache so Lightworks rescans the plugin cleanly on next launch
set "LWKS_CACHE=%USERPROFILE%\Lightworks\Plug-Ins\OpenFxPluginCache.xml"
if exist "%LWKS_CACHE%" (
    echo Refreshing Lightworks OpenFX plugin cache...
    copy /Y "%LWKS_CACHE%" "%LWKS_CACHE%.bak" >nul
    del /F /Q "%LWKS_CACHE%" >nul
)

echo.
echo Installed successfully!
echo   Bundle: %DST_BUNDLE%
echo.
echo Restart Lightworks (VFX -^> Plugins -^> Stabilize -^> LightFlow Stabilizer)
echo or DaVinci Resolve to start using LightFlow Stabilizer.
echo.
pause
exit /b 0

cmake_minimum_required(VERSION 3.16)
project(LightFlowStabilizer LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(ENABLE_NATIVE_OPT "Enable -march=native SIMD tuning for local builds" ON)
option(BUILD_TESTS "Build OpenFX host verification & benchmark harness" ON)

# Link only core computer-vision OpenCV modules (never videoio/highgui, avoiding FFmpeg/Qt ABI clashes with hosts)
find_package(OpenCV REQUIRED COMPONENTS core imgproc video calib3d)
find_package(ZLIB REQUIRED)
find_package(OpenGL QUIET)

# Vulkan Compute GPU acceleration (NVIDIA, AMD RADV, Intel ANV)
# Loaded dynamically via dlopen("libvulkan.so.1") at runtime — only vulkan/vulkan.h is needed at compile time.
find_path(VULKAN_INCLUDE_DIR vulkan/vulkan.h)
find_program(GLSLANG_VALIDATOR glslangValidator)

set(WARP_SPV_HEADER "${CMAKE_CURRENT_SOURCE_DIR}/src/warp_frame_spv.h")
if(GLSLANG_VALIDATOR AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/shaders/warp_frame.comp")
    add_custom_command(
        OUTPUT "${WARP_SPV_HEADER}"
        COMMAND "${GLSLANG_VALIDATOR}" -V --vn kWarpFrameSpv
                "${CMAKE_CURRENT_SOURCE_DIR}/shaders/warp_frame.comp"
                -o "${WARP_SPV_HEADER}"
        DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/shaders/warp_frame.comp"
        COMMENT "Compiling Vulkan compute shader warp_frame.comp -> warp_frame_spv.h"
        VERBATIM
    )
endif()

set(OFX_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/openfx/include")

set(LIGHTFLOW_SOURCES
    src/MotionTracker.cpp
    src/PathSolver.cpp
    src/TrajectoryCodec.cpp
    src/FrameWarper.cpp
    src/GpuWarperCuda.cpp
    src/GpuWarperGL.cpp
    src/GpuWarperVulkan.cpp
    src/ProgressUI.cpp
    src/LightFlowOFX.cpp
    "${WARP_SPV_HEADER}"
)

if(APPLE)
    enable_language(OBJCXX)
    list(APPEND LIGHTFLOW_SOURCES src/ProgressUI_mac.mm)
    set_source_files_properties(src/ProgressUI_mac.mm PROPERTIES COMPILE_OPTIONS "-fobjc-arc")
endif()

add_library(LightFlowStabilizer MODULE ${LIGHTFLOW_SOURCES})

target_include_directories(LightFlowStabilizer PRIVATE
    "${OFX_INCLUDE_DIR}"
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
    ${OpenCV_INCLUDE_DIRS}
)

target_link_libraries(LightFlowStabilizer PRIVATE
    ${OpenCV_LIBS}
    ZLIB::ZLIB
    ${CMAKE_DL_LIBS}
)

if(WIN32)
    target_link_libraries(LightFlowStabilizer PRIVATE comctl32 user32 gdi32)
    if(MINGW)
        target_link_options(LightFlowStabilizer PRIVATE -static-libgcc -static-libstdc++)
    endif()
elseif(APPLE)
    find_library(COCOA_FRAMEWORK Cocoa REQUIRED)
    target_link_libraries(LightFlowStabilizer PRIVATE "${COCOA_FRAMEWORK}")
endif()

if(OpenGL_FOUND AND UNIX AND NOT APPLE)
    target_link_libraries(LightFlowStabilizer PRIVATE OpenGL::GL)
endif()

if(VULKAN_INCLUDE_DIR AND EXISTS "${WARP_SPV_HEADER}")
    message(STATUS "LightFlowStabilizer: Vulkan Compute GPU support ENABLED (NVIDIA/AMD/Intel)")
    target_compile_definitions(LightFlowStabilizer PRIVATE LFSTAB_HAS_VULKAN=1)
    target_include_directories(LightFlowStabilizer PRIVATE "${VULKAN_INCLUDE_DIR}")
else()
    message(STATUS "LightFlowStabilizer: Vulkan headers not found; building with CUDA + OpenGL GPU + Fast Multi-Core CPU")
endif()

if(MSVC)
    target_compile_options(LightFlowStabilizer PRIVATE /O2 /W3 /EHsc /DNOMINMAX /D_CRT_SECURE_NO_WARNINGS)
else()
    target_compile_options(LightFlowStabilizer PRIVATE
        -O3
        -fvisibility=hidden
        -Wall
        -Wextra
        -Wno-unused-parameter
    )
    if(ENABLE_NATIVE_OPT AND NOT CMAKE_CROSSCOMPILING)
        target_compile_options(LightFlowStabilizer PRIVATE -march=native)
    endif()
endif()

set_target_properties(LightFlowStabilizer PROPERTIES
    PREFIX ""
    SUFFIX ".ofx"
)

if(WIN32)
    set(OFX_ARCH_DIR "Win64")
elseif(APPLE)
    set(OFX_ARCH_DIR "MacOS")
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
    set(OFX_ARCH_DIR "Linux-x86-64")
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
    set(OFX_ARCH_DIR "Linux-arm-64")
else()
    set(OFX_ARCH_DIR "Linux-${CMAKE_SYSTEM_PROCESSOR}")
endif()

set(OFX_BUNDLE_DIR "${CMAKE_BINARY_DIR}/LightFlowStabilizer.ofx.bundle")

set(OFX_BIN_OUT_DIR "${OFX_BUNDLE_DIR}/Contents/${OFX_ARCH_DIR}")
set_target_properties(LightFlowStabilizer PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${OFX_BIN_OUT_DIR}"
    RUNTIME_OUTPUT_DIRECTORY "${OFX_BIN_OUT_DIR}"
    LIBRARY_OUTPUT_DIRECTORY_RELEASE "${OFX_BIN_OUT_DIR}"
    RUNTIME_OUTPUT_DIRECTORY_RELEASE "${OFX_BIN_OUT_DIR}"
    LIBRARY_OUTPUT_DIRECTORY_RELWITHDEBINFO "${OFX_BIN_OUT_DIR}"
    RUNTIME_OUTPUT_DIRECTORY_RELWITHDEBINFO "${OFX_BIN_OUT_DIR}"
    LIBRARY_OUTPUT_DIRECTORY_DEBUG "${OFX_BIN_OUT_DIR}"
    RUNTIME_OUTPUT_DIRECTORY_DEBUG "${OFX_BIN_OUT_DIR}"
)

if(BUILD_TESTS)
    find_package(OpenCV REQUIRED COMPONENTS core imgproc video calib3d imgcodecs)
    add_executable(test_ofx_harness
        tests/test_ofx_harness.cpp
    )
    target_include_directories(test_ofx_harness PRIVATE
        "${OFX_INCLUDE_DIR}"
        "${CMAKE_CURRENT_SOURCE_DIR}/src"
        ${OpenCV_INCLUDE_DIRS}
    )
    target_link_libraries(test_ofx_harness PRIVATE
        ${OpenCV_LIBS}
        ${CMAKE_DL_LIBS}
    )
    if(MSVC)
        target_compile_options(test_ofx_harness PRIVATE /O2 /W3 /EHsc /DNOMINMAX)
    else()
        target_compile_options(test_ofx_harness PRIVATE
            -O2
            -Wall
            -Wextra
            -Wno-unused-parameter
        )
    endif()
endif()

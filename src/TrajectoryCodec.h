#pragma once

#include "MotionTracker.h"

#include <map>
#include <string>

namespace lfstab {

struct TrajectoryBlob {
    double aspectRatio{16.0 / 9.0};
    uint8_t trackMode{0}; // Tracking choice index (0..7) used during analysis
    std::map<int, FrameStepMotion> steps;
};

class TrajectoryCodec {
public:
    // Encode analyzed step motions into a compact ASCII base64(zlib(binary)) string
    // safe for storing in an OpenFX persistent string parameter.
    static std::string encode(const TrajectoryBlob& blob);

    // Decode from persistent string parameter. Returns true on success.
    static bool decode(const std::string& encoded, TrajectoryBlob& outBlob);
};

} // namespace lfstab

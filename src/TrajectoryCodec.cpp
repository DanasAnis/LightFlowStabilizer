#include "TrajectoryCodec.h"

#include <zlib.h>

#include <cstdint>
#include <cstring>
#include <vector>

namespace lfstab {

namespace {

constexpr uint32_t kMagic = 0x4C465331u; // "LFS1"
constexpr uint16_t kVersion = 1;

struct PackedHeader {
    uint32_t magic;
    uint16_t version;
    uint16_t reserved;
    uint32_t count;
    float aspectRatio;
};

struct PackedStep {
    int32_t frame;
    float h[8]; // H_persp entries (0,0)..(2,1), since H(2,2) == 1.0
    float simDx;
    float simDy;
    float simAngle;
    float simLogScale;
    float transDx;
    float transDy;
    float inlierRatio;
    uint16_t inlierCount;
    uint8_t flags;
    uint8_t pad;
};

static_assert(sizeof(PackedStep) == 68, "Unexpected PackedStep size");

static const char kB64Table[] =
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

std::string base64Encode(const uint8_t* data, size_t len) {
    std::string out;
    out.reserve(((len + 2) / 3) * 4);
    for (size_t i = 0; i < len; i += 3) {
        uint32_t v = static_cast<uint32_t>(data[i]) << 16;
        if (i + 1 < len) v |= static_cast<uint32_t>(data[i + 1]) << 8;
        if (i + 2 < len) v |= static_cast<uint32_t>(data[i + 2]);

        out.push_back(kB64Table[(v >> 18) & 0x3Fu]);
        out.push_back(kB64Table[(v >> 12) & 0x3Fu]);
        out.push_back((i + 1 < len) ? kB64Table[(v >> 6) & 0x3Fu] : '=');
        out.push_back((i + 2 < len) ? kB64Table[v & 0x3Fu] : '=');
    }
    return out;
}

bool base64Decode(const std::string& in, std::vector<uint8_t>& out) {
    static int8_t lut[256];
    static bool lutInit = false;
    if (!lutInit) {
        std::memset(lut, -1, sizeof(lut));
        for (int i = 0; i < 64; ++i) {
            lut[static_cast<uint8_t>(kB64Table[i])] = static_cast<int8_t>(i);
        }
        lutInit = true;
    }

    out.clear();
    out.reserve((in.size() * 3) / 4);
    uint32_t buf = 0;
    int bits = 0;
    for (unsigned char ch : in) {
        if (ch == '=' || ch == '\n' || ch == '\r' || ch == ' ') continue;
        int8_t val = lut[ch];
        if (val < 0) return false;
        buf = (buf << 6) | static_cast<uint32_t>(val);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back(static_cast<uint8_t>((buf >> bits) & 0xFFu));
        }
    }
    return true;
}

} // namespace

std::string TrajectoryCodec::encode(const TrajectoryBlob& blob) {
    if (blob.steps.empty()) {
        return {};
    }

    PackedHeader hdr{};
    hdr.magic = kMagic;
    hdr.version = kVersion;
    hdr.reserved = static_cast<uint16_t>(blob.trackMode & 0xFFu);
    hdr.count = static_cast<uint32_t>(blob.steps.size());
    hdr.aspectRatio = static_cast<float>(blob.aspectRatio);

    const size_t rawSize = sizeof(PackedHeader) + blob.steps.size() * sizeof(PackedStep);
    std::vector<uint8_t> raw(rawSize);
    std::memcpy(raw.data(), &hdr, sizeof(PackedHeader));

    uint8_t* ptr = raw.data() + sizeof(PackedHeader);
    for (const auto& kv : blob.steps) {
        const FrameStepMotion& s = kv.second;
        cv::Matx33d H = normalizeH22(s.H_persp);

        PackedStep ps{};
        ps.frame = static_cast<int32_t>(s.frame);
        ps.h[0] = static_cast<float>(H(0, 0));
        ps.h[1] = static_cast<float>(H(0, 1));
        ps.h[2] = static_cast<float>(H(0, 2));
        ps.h[3] = static_cast<float>(H(1, 0));
        ps.h[4] = static_cast<float>(H(1, 1));
        ps.h[5] = static_cast<float>(H(1, 2));
        ps.h[6] = static_cast<float>(H(2, 0));
        ps.h[7] = static_cast<float>(H(2, 1));
        ps.simDx = static_cast<float>(s.simDx);
        ps.simDy = static_cast<float>(s.simDy);
        ps.simAngle = static_cast<float>(s.simAngle);
        ps.simLogScale = static_cast<float>(s.simLogScale);
        ps.transDx = static_cast<float>(s.transDx);
        ps.transDy = static_cast<float>(s.transDy);
        ps.inlierRatio = s.inlierRatio;
        ps.inlierCount = s.inlierCount;
        ps.flags = s.flags;
        ps.pad = 0;

        std::memcpy(ptr, &ps, sizeof(PackedStep));
        ptr += sizeof(PackedStep);
    }

    // Prefix compressed buffer with 4-byte uncompressed size
    uLongf compBound = compressBound(static_cast<uLong>(rawSize));
    std::vector<uint8_t> comp(4 + compBound);
    uint32_t rawSize32 = static_cast<uint32_t>(rawSize);
    std::memcpy(comp.data(), &rawSize32, 4);

    uLongf compSize = compBound;
    int zres = compress2(comp.data() + 4, &compSize, raw.data(), static_cast<uLong>(rawSize), Z_BEST_SPEED);
    if (zres != Z_OK) {
        return {};
    }
    comp.resize(4 + compSize);

    return "LFSZ1:" + base64Encode(comp.data(), comp.size());
}

bool TrajectoryCodec::decode(const std::string& encoded, TrajectoryBlob& outBlob) {
    outBlob.steps.clear();
    if (encoded.size() <= 6 || encoded.compare(0, 6, "LFSZ1:") != 0) {
        return false;
    }

    std::vector<uint8_t> comp;
    if (!base64Decode(encoded.substr(6), comp) || comp.size() < 5) {
        return false;
    }

    uint32_t rawSize32 = 0;
    std::memcpy(&rawSize32, comp.data(), 4);
    // Sanity cap: 64 MB uncompressed (~950,000 frames)
    if (rawSize32 < sizeof(PackedHeader) || rawSize32 > (64u * 1024u * 1024u)) {
        return false;
    }

    std::vector<uint8_t> raw(rawSize32);
    uLongf destLen = rawSize32;
    int zres = uncompress(raw.data(), &destLen, comp.data() + 4, static_cast<uLong>(comp.size() - 4));
    if (zres != Z_OK || destLen != rawSize32) {
        return false;
    }

    PackedHeader hdr{};
    std::memcpy(&hdr, raw.data(), sizeof(PackedHeader));
    if (hdr.magic != kMagic || hdr.version != kVersion) {
        return false;
    }

    const size_t expectedSize = sizeof(PackedHeader) + static_cast<size_t>(hdr.count) * sizeof(PackedStep);
    if (raw.size() != expectedSize) {
        return false;
    }

    outBlob.aspectRatio = (hdr.aspectRatio > 0.1f && hdr.aspectRatio < 10.0f)
                              ? static_cast<double>(hdr.aspectRatio)
                              : (16.0 / 9.0);
    outBlob.trackMode = static_cast<uint8_t>(hdr.reserved & 0xFFu);

    const uint8_t* ptr = raw.data() + sizeof(PackedHeader);
    for (uint32_t i = 0; i < hdr.count; ++i) {
        PackedStep ps{};
        std::memcpy(&ps, ptr, sizeof(PackedStep));
        ptr += sizeof(PackedStep);

        FrameStepMotion s;
        s.frame = static_cast<int>(ps.frame);
        s.H_persp = cv::Matx33d(
            ps.h[0], ps.h[1], ps.h[2],
            ps.h[3], ps.h[4], ps.h[5],
            ps.h[6], ps.h[7], 1.0
        );
        s.simDx = ps.simDx;
        s.simDy = ps.simDy;
        s.simAngle = ps.simAngle;
        s.simLogScale = ps.simLogScale;
        s.transDx = ps.transDx;
        s.transDy = ps.transDy;
        s.inlierRatio = ps.inlierRatio;
        s.inlierCount = ps.inlierCount;
        s.flags = ps.flags;

        outBlob.steps[s.frame] = s;
    }

    return !outBlob.steps.empty();
}

} // namespace lfstab

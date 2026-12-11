#pragma once

#include <chrono>
#include <string>

namespace lfstab {

// Cross-desktop native Linux progress dialog (KDE kdialog, GNOME/GTK zenity, or yad)
// with live percentage, frame counter, ETA, and Cancel button support.
// Gracefully becomes a no-op on headless environments or non-Linux platforms.
class NativeProgressDialog {
public:
    NativeProgressDialog() = default;
    ~NativeProgressDialog();

    NativeProgressDialog(const NativeProgressDialog&) = delete;
    NativeProgressDialog& operator=(const NativeProgressDialog&) = delete;

    bool start(const std::string& title, const std::string& initialText);

    // Update progress in [0.0, 1.0]. Returns false if the user clicked Cancel.
    bool update(double fraction, const std::string& statusText);

    void finish();

private:
    enum class Backend {
        None,
        Zenity,
        Yad,
        KDialog
    };

    Backend backend_{Backend::None};
    int stdinFd_{-1};
    int childPid_{-1};

    // kdialog D-Bus state
    std::string kdialogService_;
    std::string kdialogPath_;
    std::string dbusTool_; // "qdbus6", "qdbus", or "gdbus"

    int lastPct_{-1};
    std::chrono::steady_clock::time_point lastUpdateTime_{};
    bool cancelled_{false};
};

} // namespace lfstab

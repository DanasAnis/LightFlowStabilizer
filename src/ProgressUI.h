#pragma once

#include <atomic>
#include <chrono>
#include <memory>
#include <mutex>
#include <string>

namespace lfstab {

// Cross-platform native progress dialog with live percentage, frame counter, ETA, and Cancel button.
// - Linux:   Built-in dark cursor-relative dialog (GTK3/Tk via isolated helper) with kdialog/zenity/yad fallback
// - Windows: Built-in dark Win32 progress window running on its own responsive UI thread
// - macOS:   Built-in dark Cocoa NSPanel + NSProgressIndicator (ProgressUI_mac.mm)
// Gracefully becomes a no-op in headless sessions or when LIGHTFLOW_NO_GUI_PROGRESS=1.
class NativeProgressDialog {
public:
    NativeProgressDialog();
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
        LinuxDark,
        Zenity,
        Yad,
        KDialog,
        Win32,
        MacOS
    };

    Backend backend_{Backend::None};
    int stdinFd_{-1};
    int childPid_{-1};

    // Linux kdialog D-Bus state
    std::string kdialogService_;
    std::string kdialogPath_;
    std::string dbusTool_;

#ifdef _WIN32
    struct Win32State;
    std::unique_ptr<Win32State> win32_;
#endif
#ifdef __APPLE__
    void* macHandle_{nullptr};
#endif

    int lastPct_{-1};
    std::chrono::steady_clock::time_point lastUpdateTime_{};
    bool cancelled_{false};
};

} // namespace lfstab

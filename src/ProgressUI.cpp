#include "ProgressUI.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <vector>

#if defined(__linux__)
#include <cctype>
#include <fcntl.h>
#include <signal.h>
#include <spawn.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

extern char** environ;
#elif defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <thread>
#elif defined(__APPLE__)
namespace lfstab {
void* macProgressStart(const std::string& title, const std::string& initialText);
bool  macProgressUpdate(void* rawHandle, int pct, const std::string& statusText);
void  macProgressFinish(void* rawHandle);
} // namespace lfstab
#endif

namespace lfstab {

#ifdef _WIN32
struct NativeProgressDialog::Win32State {
    std::thread uiThread;
    std::mutex textMtx;
    std::string pendingText;
    std::atomic<int> pendingPct{0};
    std::atomic<bool> cancelled{false};
    std::atomic<bool> shouldClose{false};
    std::atomic<bool> ready{false};
    HWND hwnd{nullptr};
    HWND labelHwnd{nullptr};
    HWND cancelHwnd{nullptr};
    HBRUSH bgBrush{nullptr};
    HFONT uiFont{nullptr};
    RECT barRect{16, 48, 444, 68};

    static constexpr UINT kMsgUpdate = WM_APP + 1;
    static constexpr UINT kMsgClose  = WM_APP + 2;
    static constexpr int  kIdCancel  = 1001;

    static void enableDarkTitleBar(HWND hWnd) {
        HMODULE hDwm = LoadLibraryA("dwmapi.dll");
        if (!hDwm) return;
        using DwmSetAttrFn = HRESULT(WINAPI*)(HWND, DWORD, LPCVOID, DWORD);
        auto fn = reinterpret_cast<DwmSetAttrFn>(GetProcAddress(hDwm, "DwmSetWindowAttribute"));
        if (fn) {
            BOOL useDark = TRUE;
            // DWMWA_USE_IMMERSIVE_DARK_MODE = 20 (Win11 / Win10 20H1+), fallback 19 (older Win10)
            if (FAILED(fn(hWnd, 20, &useDark, sizeof(useDark)))) {
                fn(hWnd, 19, &useDark, sizeof(useDark));
            }
        }
        FreeLibrary(hDwm);
    }

    static LRESULT CALLBACK wndProc(HWND hWnd, UINT msg, WPARAM wParam, LPARAM lParam) {
        auto* st = reinterpret_cast<Win32State*>(GetWindowLongPtrA(hWnd, GWLP_USERDATA));
        switch (msg) {
            case WM_CREATE: {
                auto* cs = reinterpret_cast<CREATESTRUCTA*>(lParam);
                SetWindowLongPtrA(hWnd, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(cs->lpCreateParams));
                return 0;
            }
            case WM_ERASEBKGND: {
                if (st && st->bgBrush) {
                    HDC hdc = reinterpret_cast<HDC>(wParam);
                    RECT rc{};
                    GetClientRect(hWnd, &rc);
                    FillRect(hdc, &rc, st->bgBrush);
                    return 1;
                }
                break;
            }
            case WM_CTLCOLORSTATIC: {
                if (st && st->bgBrush) {
                    HDC hdc = reinterpret_cast<HDC>(wParam);
                    SetTextColor(hdc, RGB(228, 232, 238));
                    SetBkColor(hdc, RGB(28, 30, 35));
                    return reinterpret_cast<LRESULT>(st->bgBrush);
                }
                break;
            }
            case WM_DRAWITEM: {
                auto* dis = reinterpret_cast<DRAWITEMSTRUCT*>(lParam);
                if (st && dis && dis->CtlID == static_cast<UINT>(kIdCancel)) {
                    const bool pressed = (dis->itemState & ODS_SELECTED) != 0;
                    const COLORREF fillCol = pressed ? RGB(74, 80, 94) : RGB(50, 54, 64);
                    const COLORREF borderCol = pressed ? RGB(108, 118, 138) : RGB(78, 84, 98);

                    HBRUSH fillBr = CreateSolidBrush(fillCol);
                    HPEN pen = CreatePen(PS_SOLID, 1, borderCol);
                    HGDIOBJ oldBr = SelectObject(dis->hDC, fillBr);
                    HGDIOBJ oldPen = SelectObject(dis->hDC, pen);

                    FillRect(dis->hDC, &dis->rcItem, st->bgBrush ? st->bgBrush : fillBr);
                    RoundRect(dis->hDC, dis->rcItem.left, dis->rcItem.top,
                              dis->rcItem.right, dis->rcItem.bottom, 6, 6);

                    SelectObject(dis->hDC, oldPen);
                    SelectObject(dis->hDC, oldBr);
                    DeleteObject(pen);
                    DeleteObject(fillBr);

                    SetBkMode(dis->hDC, TRANSPARENT);
                    SetTextColor(dis->hDC, RGB(236, 239, 244));
                    HGDIOBJ oldFont = st->uiFont ? SelectObject(dis->hDC, st->uiFont) : nullptr;
                    DrawTextA(dis->hDC, "Cancel", -1, &dis->rcItem,
                              DT_CENTER | DT_VCENTER | DT_SINGLELINE);
                    if (oldFont) SelectObject(dis->hDC, oldFont);
                    return TRUE;
                }
                break;
            }
            case WM_PAINT: {
                PAINTSTRUCT ps{};
                HDC hdc = BeginPaint(hWnd, &ps);
                if (st) {
                    RECT rc{};
                    GetClientRect(hWnd, &rc);
                    if (st->bgBrush) {
                        FillRect(hdc, &rc, st->bgBrush);
                    }

                    // Custom dark progress bar track + smooth accent fill
                    const RECT& br = st->barRect;
                    HBRUSH trackBr = CreateSolidBrush(RGB(44, 48, 56));
                    HPEN borderPen = CreatePen(PS_SOLID, 1, RGB(68, 74, 88));
                    HGDIOBJ oldBr = SelectObject(hdc, trackBr);
                    HGDIOBJ oldPen = SelectObject(hdc, borderPen);
                    RoundRect(hdc, br.left, br.top, br.right, br.bottom, 5, 5);
                    SelectObject(hdc, oldPen);
                    SelectObject(hdc, oldBr);
                    DeleteObject(borderPen);
                    DeleteObject(trackBr);

                    const int pct = std::clamp(st->pendingPct.load(), 0, 100);
                    const int innerW = std::max(0, static_cast<int>(br.right - br.left) - 2);
                    const int fillW = (innerW * pct) / 100;
                    if (fillW > 0) {
                        HBRUSH fillBr = CreateSolidBrush(RGB(54, 148, 238));
                        HPEN fillPen = CreatePen(PS_SOLID, 1, RGB(54, 148, 238));
                        HGDIOBJ oBr2 = SelectObject(hdc, fillBr);
                        HGDIOBJ oPen2 = SelectObject(hdc, fillPen);
                        RoundRect(hdc, br.left + 1, br.top + 1,
                                  br.left + 1 + fillW, br.bottom - 1, 4, 4);
                        SelectObject(hdc, oPen2);
                        SelectObject(hdc, oBr2);
                        DeleteObject(fillPen);
                        DeleteObject(fillBr);
                    }
                }
                EndPaint(hWnd, &ps);
                return 0;
            }
            case WM_COMMAND:
                if (LOWORD(wParam) == kIdCancel && st) {
                    st->cancelled.store(true);
                    DestroyWindow(hWnd);
                    return 0;
                }
                break;
            case WM_CLOSE:
                if (st) st->cancelled.store(true);
                DestroyWindow(hWnd);
                return 0;
            case kMsgUpdate:
                if (st) {
                    if (st->labelHwnd) {
                        std::lock_guard<std::mutex> lk(st->textMtx);
                        SetWindowTextA(st->labelHwnd, st->pendingText.c_str());
                    }
                    InvalidateRect(hWnd, &st->barRect, FALSE);
                }
                return 0;
            case kMsgClose:
                DestroyWindow(hWnd);
                return 0;
            case WM_DESTROY:
                PostQuitMessage(0);
                return 0;
            default:
                break;
        }
        return DefWindowProcA(hWnd, msg, wParam, lParam);
    }
};
#endif

namespace {

bool isProgressSuppressed() {
    const char* noGui = std::getenv("LIGHTFLOW_NO_GUI_PROGRESS");
    return (noGui && std::strcmp(noGui, "1") == 0);
}

#ifdef __linux__

bool isExecutableFile(const std::string& path) {
    struct stat st{};
    return (stat(path.c_str(), &st) == 0 && S_ISREG(st.st_mode) && access(path.c_str(), X_OK) == 0);
}

std::string findInPath(const char* prog) {
    const char* pathEnv = std::getenv("PATH");
    if (!pathEnv) pathEnv = "/usr/local/bin:/usr/bin:/bin";
    std::string paths(pathEnv);
    size_t start = 0;
    while (start <= paths.size()) {
        size_t colon = paths.find(':', start);
        std::string dir = (colon == std::string::npos)
                              ? paths.substr(start)
                              : paths.substr(start, colon - start);
        if (!dir.empty()) {
            std::string candidate = dir + "/" + prog;
            if (isExecutableFile(candidate)) {
                return candidate;
            }
        }
        if (colon == std::string::npos) break;
        start = colon + 1;
    }
    return {};
}

bool hasGuiSession() {
    if (isProgressSuppressed()) return false;
    const char* disp = std::getenv("DISPLAY");
    const char* wayland = std::getenv("WAYLAND_DISPLAY");
    return (disp && disp[0] != '\0') || (wayland && wayland[0] != '\0');
}

bool preferKdeDialog() {
    const char* desk = std::getenv("XDG_CURRENT_DESKTOP");
    if (!desk) return false;
    std::string lower(desk);
    for (char& ch : lower) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    return lower.find("kde") != std::string::npos || lower.find("plasma") != std::string::npos;
}

int runCommandCapture(const std::vector<std::string>& args, std::string* outStdout) {
    if (args.empty()) return -1;

    int pipeFd[2] = {-1, -1};
    if (outStdout) {
        if (pipe(pipeFd) != 0) return -1;
    }

    int devNull = open("/dev/null", O_RDWR);

    posix_spawn_file_actions_t actions;
    posix_spawn_file_actions_init(&actions);
    if (devNull >= 0) {
        posix_spawn_file_actions_adddup2(&actions, devNull, STDIN_FILENO);
        posix_spawn_file_actions_adddup2(&actions, devNull, STDERR_FILENO);
        if (!outStdout) {
            posix_spawn_file_actions_adddup2(&actions, devNull, STDOUT_FILENO);
        }
    }
    if (outStdout) {
        posix_spawn_file_actions_addclose(&actions, pipeFd[0]);
        posix_spawn_file_actions_adddup2(&actions, pipeFd[1], STDOUT_FILENO);
        posix_spawn_file_actions_addclose(&actions, pipeFd[1]);
    }
    if (devNull >= 0) {
        posix_spawn_file_actions_addclose(&actions, devNull);
    }

    std::vector<char*> argv;
    argv.reserve(args.size() + 1);
    for (const auto& s : args) {
        argv.push_back(const_cast<char*>(s.c_str()));
    }
    argv.push_back(nullptr);

    pid_t pid = -1;
    int spRes = posix_spawn(&pid, argv[0], &actions, nullptr, argv.data(), environ);
    posix_spawn_file_actions_destroy(&actions);
    if (devNull >= 0) close(devNull);

    if (outStdout) {
        close(pipeFd[1]);
    }

    if (spRes != 0) {
        if (outStdout) close(pipeFd[0]);
        return -1;
    }

    if (outStdout) {
        outStdout->clear();
        char buf[256];
        ssize_t n = 0;
        while ((n = read(pipeFd[0], buf, sizeof(buf))) > 0) {
            outStdout->append(buf, static_cast<size_t>(n));
        }
        close(pipeFd[0]);
    }

    int status = 0;
    if (waitpid(pid, &status, 0) < 0) return -1;
    return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
}

bool spawnStdinPipeProcess(const std::vector<std::string>& args, int& outStdinFd, int& outPid) {
    int sockFd[2] = {-1, -1};
    if (socketpair(AF_UNIX, SOCK_STREAM, 0, sockFd) != 0) return false;

    int devNull = open("/dev/null", O_RDWR);

    posix_spawn_file_actions_t actions;
    posix_spawn_file_actions_init(&actions);
    posix_spawn_file_actions_addclose(&actions, sockFd[1]);
    posix_spawn_file_actions_adddup2(&actions, sockFd[0], STDIN_FILENO);
    posix_spawn_file_actions_addclose(&actions, sockFd[0]);
    if (devNull >= 0) {
        posix_spawn_file_actions_adddup2(&actions, devNull, STDOUT_FILENO);
        posix_spawn_file_actions_adddup2(&actions, devNull, STDERR_FILENO);
        posix_spawn_file_actions_addclose(&actions, devNull);
    }

    std::vector<char*> argv;
    argv.reserve(args.size() + 1);
    for (const auto& s : args) {
        argv.push_back(const_cast<char*>(s.c_str()));
    }
    argv.push_back(nullptr);

    pid_t pid = -1;
    int spRes = posix_spawn(&pid, argv[0], &actions, nullptr, argv.data(), environ);
    posix_spawn_file_actions_destroy(&actions);
    if (devNull >= 0) close(devNull);
    close(sockFd[0]);

    if (spRes != 0) {
        close(sockFd[1]);
        return false;
    }

    outStdinFd = sockFd[1];
    outPid = static_cast<int>(pid);
    return true;
}

bool writeAllNoSigPipe(int fd, const std::string& data) {
    if (fd < 0) return false;
    const char* p = data.data();
    size_t rem = data.size();
    while (rem > 0) {
        ssize_t n = send(fd, p, rem, MSG_NOSIGNAL);
        if (n <= 0) return false;
        p += n;
        rem -= static_cast<size_t>(n);
    }
    return true;
}

#endif // __linux__

} // namespace

NativeProgressDialog::NativeProgressDialog() = default;

NativeProgressDialog::~NativeProgressDialog() {
    finish();
}

bool NativeProgressDialog::start(const std::string& title, const std::string& initialText) {
    finish();
    cancelled_ = false;
    lastPct_ = -1;
    lastUpdateTime_ = std::chrono::steady_clock::now();

    if (isProgressSuppressed()) {
        return false;
    }

#if defined(__linux__)
    if (!hasGuiSession()) {
        return false;
    }

    const std::string kdialogPath = findInPath("kdialog");
    const std::string zenityPath  = findInPath("zenity");
    const std::string yadPath     = findInPath("yad");

    std::string dbusTool = findInPath("qdbus6");
    if (dbusTool.empty()) dbusTool = findInPath("qdbus");
    if (dbusTool.empty()) dbusTool = findInPath("gdbus");

    auto tryStartKDialog = [&]() -> bool {
        if (kdialogPath.empty() || dbusTool.empty()) return false;
        std::string out;
        int rc = runCommandCapture(
            {kdialogPath, "--title", title, "--progressbar", initialText, "100"},
            &out
        );
        if (rc != 0 || out.empty()) return false;

        while (!out.empty() && (out.back() == '\n' || out.back() == '\r' || out.back() == ' ')) {
            out.pop_back();
        }
        size_t sp = out.find(' ');
        if (sp == std::string::npos) return false;
        kdialogService_ = out.substr(0, sp);
        kdialogPath_ = out.substr(sp + 1);
        while (!kdialogPath_.empty() && kdialogPath_.front() == ' ') {
            kdialogPath_.erase(kdialogPath_.begin());
        }
        if (kdialogService_.empty() || kdialogPath_.empty()) return false;

        dbusTool_ = dbusTool;
        backend_ = Backend::KDialog;

        if (dbusTool_.find("gdbus") != std::string::npos) {
            runCommandCapture({dbusTool_, "call", "--session",
                               "--dest", kdialogService_,
                               "--object-path", kdialogPath_,
                               "--method", "org.kde.kdialog.ProgressDialog.showCancelButton",
                               "true"}, nullptr);
        } else {
            runCommandCapture({dbusTool_, kdialogService_, kdialogPath_, "showCancelButton", "true"}, nullptr);
        }
        return true;
    };

    auto tryStartZenity = [&]() -> bool {
        if (zenityPath.empty()) return false;
        if (spawnStdinPipeProcess(
                {zenityPath, "--progress", "--title=" + title, "--text=" + initialText,
                 "--percentage=0", "--auto-close", "--width=420"},
                stdinFd_, childPid_)) {
            backend_ = Backend::Zenity;
            return true;
        }
        return false;
    };

    auto tryStartYad = [&]() -> bool {
        if (yadPath.empty()) return false;
        if (spawnStdinPipeProcess(
                {yadPath, "--progress", "--title=" + title, "--text=" + initialText,
                 "--percentage=0", "--auto-close", "--width=420"},
                stdinFd_, childPid_)) {
            backend_ = Backend::Yad;
            return true;
        }
        return false;
    };

    if (preferKdeDialog()) {
        if (tryStartKDialog() || tryStartZenity() || tryStartYad()) return true;
    } else {
        if (tryStartZenity() || tryStartYad() || tryStartKDialog()) return true;
    }
#elif defined(_WIN32)
    win32_ = std::make_unique<Win32State>();
    win32_->pendingText = initialText;

    // Capture cursor position immediately on the calling thread (right after clicking Stabilize)
    // so multi-monitor positioning opens directly underneath the Stabilize button on the active display.
    POINT cursorPt{0, 0};
    const bool hasCursor = (GetCursorPos(&cursorPt) != 0);

    Win32State* st = win32_.get();
    win32_->uiThread = std::thread([st, title, initialText, cursorPt, hasCursor]() {
        HINSTANCE hInst = GetModuleHandleA(nullptr);
        const char* clsName = "LightFlowProgressDarkWndClass";
        WNDCLASSA wc{};
        wc.lpfnWndProc = Win32State::wndProc;
        wc.hInstance = hInst;
        wc.hbrBackground = nullptr;
        wc.hCursor = LoadCursor(nullptr, IDC_ARROW);
        wc.lpszClassName = clsName;
        RegisterClassA(&wc);

        st->bgBrush = CreateSolidBrush(RGB(28, 30, 35));
        st->uiFont = CreateFontA(
            -14, 0, 0, 0, FW_NORMAL, FALSE, FALSE, FALSE,
            DEFAULT_CHARSET, OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS,
            CLEARTYPE_QUALITY, DEFAULT_PITCH | FF_SWISS, "Segoe UI"
        );
        HFONT activeFont = st->uiFont ? st->uiFont
                                      : reinterpret_cast<HFONT>(GetStockObject(DEFAULT_GUI_FONT));

        const DWORD style = WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU | WS_VISIBLE;
        const DWORD exStyle = WS_EX_TOPMOST | WS_EX_DLGMODALFRAME;
        const int clientW = 460;
        const int clientH = 122;
        RECT adj{0, 0, clientW, clientH};
        AdjustWindowRectEx(&adj, style, FALSE, exStyle);
        const int winW = adj.right - adj.left;
        const int winH = adj.bottom - adj.top;

        int posX = 0;
        int posY = 0;
        if (hasCursor) {
            RECT workArea{0, 0, GetSystemMetrics(SM_CXSCREEN), GetSystemMetrics(SM_CYSCREEN)};
            HMONITOR hMon = MonitorFromPoint(cursorPt, MONITOR_DEFAULTTONEAREST);
            if (hMon) {
                MONITORINFO mi{};
                mi.cbSize = sizeof(mi);
                if (GetMonitorInfoA(hMon, &mi)) {
                    workArea = mi.rcWork;
                }
            }
            posX = cursorPt.x - winW / 2;
            posY = cursorPt.y + 28;
            if (posY + winH > workArea.bottom - 12) {
                posY = cursorPt.y - winH - 24;
            }
            const int minX = workArea.left + 12;
            const int maxX = std::max(minX, static_cast<int>(workArea.right) - winW - 12);
            const int minY = workArea.top + 12;
            const int maxY = std::max(minY, static_cast<int>(workArea.bottom) - winH - 12);
            posX = std::clamp(posX, minX, maxX);
            posY = std::clamp(posY, minY, maxY);
        } else {
            const int scrW = GetSystemMetrics(SM_CXSCREEN);
            const int scrH = GetSystemMetrics(SM_CYSCREEN);
            posX = std::max(0, (scrW - winW) / 2);
            posY = std::max(0, (scrH - winH) / 2);
        }

        st->barRect = {18, 48, clientW - 18, 66};

        st->hwnd = CreateWindowExA(
            exStyle,
            clsName,
            title.c_str(),
            style,
            posX, posY, winW, winH,
            nullptr, nullptr, hInst, st
        );

        if (!st->hwnd) {
            if (st->uiFont) { DeleteObject(st->uiFont); st->uiFont = nullptr; }
            if (st->bgBrush) { DeleteObject(st->bgBrush); st->bgBrush = nullptr; }
            st->ready.store(true);
            return;
        }

        Win32State::enableDarkTitleBar(st->hwnd);

        st->labelHwnd = CreateWindowExA(
            0, "STATIC", initialText.c_str(),
            WS_CHILD | WS_VISIBLE | SS_LEFT | SS_NOPREFIX,
            18, 18, clientW - 36, 22,
            st->hwnd, nullptr, hInst, nullptr
        );
        st->cancelHwnd = CreateWindowExA(
            0, "BUTTON", "Cancel",
            WS_CHILD | WS_VISIBLE | BS_OWNERDRAW,
            clientW - 108, 82, 90, 28,
            st->hwnd, reinterpret_cast<HMENU>(static_cast<INT_PTR>(Win32State::kIdCancel)),
            hInst, nullptr
        );

        if (activeFont) {
            SendMessageA(st->labelHwnd, WM_SETFONT, reinterpret_cast<WPARAM>(activeFont), TRUE);
            SendMessageA(st->cancelHwnd, WM_SETFONT, reinterpret_cast<WPARAM>(activeFont), TRUE);
        }

        ShowWindow(st->hwnd, SW_SHOW);
        UpdateWindow(st->hwnd);
        st->ready.store(true);

        MSG msg{};
        while (GetMessageA(&msg, nullptr, 0, 0) > 0) {
            TranslateMessage(&msg);
            DispatchMessageA(&msg);
        }
        st->hwnd = nullptr;
        if (st->uiFont) { DeleteObject(st->uiFont); st->uiFont = nullptr; }
        if (st->bgBrush) { DeleteObject(st->bgBrush); st->bgBrush = nullptr; }
    });

    backend_ = Backend::Win32;
    return true;
#elif defined(__APPLE__)
    macHandle_ = macProgressStart(title, initialText);
    if (macHandle_) {
        backend_ = Backend::MacOS;
        return true;
    }
#endif

    return false;
}

bool NativeProgressDialog::update(double fraction, const std::string& statusText) {
    if (backend_ == Backend::None) return true;
    if (cancelled_) return false;

    const int pct = std::clamp(static_cast<int>(std::lround(fraction * 100.0)), 0, 99);
    const auto now = std::chrono::steady_clock::now();
    const auto elapsedMs = std::chrono::duration_cast<std::chrono::milliseconds>(now - lastUpdateTime_).count();

#if defined(__linux__)
    const int minIntervalMs = (backend_ == Backend::KDialog) ? 180 : 80;
    if (lastPct_ >= 0 && pct == lastPct_ && elapsedMs < minIntervalMs) {
        return true;
    }
    if (lastPct_ >= 0 && elapsedMs < minIntervalMs && pct < 99) {
        return true;
    }

    lastPct_ = pct;
    lastUpdateTime_ = now;

    if (backend_ == Backend::Zenity || backend_ == Backend::Yad) {
        if (childPid_ > 0) {
            int st = 0;
            pid_t r = waitpid(static_cast<pid_t>(childPid_), &st, WNOHANG);
            if (r == static_cast<pid_t>(childPid_)) {
                childPid_ = -1;
                if (stdinFd_ >= 0) { close(stdinFd_); stdinFd_ = -1; }
                backend_ = Backend::None;
                cancelled_ = true;
                return false;
            }
        }
        std::string msg = std::to_string(pct) + "\n#" + statusText + "\n";
        if (!writeAllNoSigPipe(stdinFd_, msg)) {
            cancelled_ = true;
            return false;
        }
        return true;
    }

    if (backend_ == Backend::KDialog) {
        std::string cancelOut;
        int rc = 0;
        if (dbusTool_.find("gdbus") != std::string::npos) {
            rc = runCommandCapture({dbusTool_, "call", "--session",
                                    "--dest", kdialogService_,
                                    "--object-path", kdialogPath_,
                                    "--method", "org.kde.kdialog.ProgressDialog.wasCancelled"},
                                   &cancelOut);
        } else {
            rc = runCommandCapture({dbusTool_, kdialogService_, kdialogPath_, "wasCancelled"},
                                   &cancelOut);
        }

        if (rc != 0 || cancelOut.find("true") != std::string::npos) {
            cancelled_ = true;
            finish();
            return false;
        }

        if (dbusTool_.find("gdbus") != std::string::npos) {
            runCommandCapture({dbusTool_, "call", "--session",
                               "--dest", kdialogService_,
                               "--object-path", kdialogPath_,
                               "--method", "org.freedesktop.DBus.Properties.Set",
                               "org.kde.kdialog.ProgressDialog", "value",
                               "<int32 " + std::to_string(pct) + ">"}, nullptr);
            runCommandCapture({dbusTool_, "call", "--session",
                               "--dest", kdialogService_,
                               "--object-path", kdialogPath_,
                               "--method", "org.kde.kdialog.ProgressDialog.setLabelText",
                               statusText}, nullptr);
        } else {
            runCommandCapture({dbusTool_, kdialogService_, kdialogPath_,
                               "Set", "", "value", std::to_string(pct)}, nullptr);
            runCommandCapture({dbusTool_, kdialogService_, kdialogPath_,
                               "setLabelText", statusText}, nullptr);
        }
        return true;
    }
#elif defined(_WIN32)
    if (backend_ == Backend::Win32 && win32_) {
        if (win32_->cancelled.load()) {
            cancelled_ = true;
            return false;
        }
        if (lastPct_ >= 0 && pct == lastPct_ && elapsedMs < 50) {
            return true;
        }
        lastPct_ = pct;
        lastUpdateTime_ = now;
        win32_->pendingPct.store(pct);
        {
            std::lock_guard<std::mutex> lk(win32_->textMtx);
            win32_->pendingText = statusText;
        }
        if (win32_->ready.load() && win32_->hwnd) {
            PostMessageA(win32_->hwnd, Win32State::kMsgUpdate, 0, 0);
        }
        return true;
    }
#elif defined(__APPLE__)
    if (backend_ == Backend::MacOS && macHandle_) {
        if (lastPct_ >= 0 && pct == lastPct_ && elapsedMs < 60) {
            return true;
        }
        lastPct_ = pct;
        lastUpdateTime_ = now;
        if (!macProgressUpdate(macHandle_, pct, statusText)) {
            cancelled_ = true;
            return false;
        }
        return true;
    }
#else
    (void)pct; (void)elapsedMs; (void)statusText;
#endif

    return true;
}

void NativeProgressDialog::finish() {
#if defined(__linux__)
    if (backend_ == Backend::Zenity || backend_ == Backend::Yad) {
        if (stdinFd_ >= 0) {
            if (!cancelled_) {
                writeAllNoSigPipe(stdinFd_, "100\n");
            }
            close(stdinFd_);
            stdinFd_ = -1;
        }
        if (childPid_ > 0) {
            if (cancelled_) {
                kill(static_cast<pid_t>(childPid_), SIGTERM);
            }
            int st = 0;
            waitpid(static_cast<pid_t>(childPid_), &st, 0);
            childPid_ = -1;
        }
    } else if (backend_ == Backend::KDialog) {
        if (!kdialogService_.empty() && !kdialogPath_.empty() && !dbusTool_.empty()) {
            if (dbusTool_.find("gdbus") != std::string::npos) {
                runCommandCapture({dbusTool_, "call", "--session",
                                   "--dest", kdialogService_,
                                   "--object-path", kdialogPath_,
                                   "--method", "org.kde.kdialog.ProgressDialog.close"}, nullptr);
            } else {
                runCommandCapture({dbusTool_, kdialogService_, kdialogPath_, "close"}, nullptr);
            }
        }
        kdialogService_.clear();
        kdialogPath_.clear();
    }
#elif defined(_WIN32)
    if (backend_ == Backend::Win32 && win32_) {
        // Wait briefly for window creation if analysis finished in <10ms
        for (int i = 0; i < 40 && !win32_->ready.load(); ++i) {
            Sleep(5);
        }
        if (win32_->hwnd) {
            PostMessageA(win32_->hwnd, Win32State::kMsgClose, 0, 0);
        }
        if (win32_->uiThread.joinable()) {
            win32_->uiThread.join();
        }
        win32_.reset();
    }
#elif defined(__APPLE__)
    if (backend_ == Backend::MacOS && macHandle_) {
        macProgressFinish(macHandle_);
        macHandle_ = nullptr;
    }
#endif
    backend_ = Backend::None;
}

} // namespace lfstab

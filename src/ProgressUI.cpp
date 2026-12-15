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

bool spawnStdinPipeProcess(const std::vector<std::string>& args,
                           int& outStdinFd,
                           int& outPid,
                           const std::vector<std::string>& envOverrides = {}) {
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

    // Build child environment cleanly without mutating host process environment
    std::vector<std::string> envStorage;
    std::vector<char*> envp;
    char** spawnEnv = environ;
    if (!envOverrides.empty()) {
        std::vector<std::string> overrideKeys;
        overrideKeys.reserve(envOverrides.size());
        for (const auto& kv : envOverrides) {
            size_t eq = kv.find('=');
            if (eq != std::string::npos) {
                overrideKeys.push_back(kv.substr(0, eq + 1));
            }
        }
        if (environ) {
            for (char** ep = environ; *ep != nullptr; ++ep) {
                std::string entry(*ep);
                bool replaced = false;
                for (const auto& k : overrideKeys) {
                    if (entry.compare(0, k.size(), k) == 0) {
                        replaced = true;
                        break;
                    }
                }
                if (!replaced) {
                    envStorage.push_back(std::move(entry));
                }
            }
        }
        for (const auto& kv : envOverrides) {
            envStorage.push_back(kv);
        }
        envp.reserve(envStorage.size() + 1);
        for (auto& s : envStorage) {
            envp.push_back(const_cast<char*>(s.c_str()));
        }
        envp.push_back(nullptr);
        spawnEnv = envp.data();
    }

    pid_t pid = -1;
    int spRes = posix_spawn(&pid, argv[0], &actions, nullptr, argv.data(), spawnEnv);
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

// Isolated dark-themed cursor-relative Linux progress dialog (GTK3 primary, Tkinter fallback).
// Runs in a separate child process so it never touches Lightworks' GUI/X11/OpenGL threads,
// and uses X11/XWayland pointer coordinates so it opens directly below the Stabilize button
// on multi-monitor desktops (KDE Wayland, GNOME Wayland, X11, XFCE, etc.).
static const char* kLinuxDarkProgressScript = R"PY(
import os, sys

TITLE = sys.argv[1] if len(sys.argv) > 1 else "LightFlow Stabilizer"
INIT_TEXT = sys.argv[2] if len(sys.argv) > 2 else "Analyzing optical flow..."
WIN_W, WIN_H = 460, 126

def run_gtk():
    import gi
    gi.require_version("Gtk", "3.0")
    from gi.repository import Gtk, Gdk, GLib

    css = b"""
    window {
        background-color: #1c1e23;
        border: 1px solid #3c4250;
    }
    .lf-header {
        background-color: #252830;
        border-bottom: 1px solid #323744;
        padding: 6px 12px;
    }
    .lf-title {
        color: #e4e8ee;
        font-weight: 600;
        font-size: 12px;
    }
    .lf-close {
        background-image: none;
        background-color: transparent;
        color: #9aa2b1;
        border: none;
        box-shadow: none;
        padding: 0 6px;
        min-height: 20px;
        min-width: 20px;
        font-size: 14px;
    }
    .lf-close:hover {
        color: #ffffff;
        background-color: #3a3f4d;
        border-radius: 4px;
    }
    .lf-status {
        color: #dce0e8;
        font-size: 12.5px;
    }
    progressbar trough {
        background-color: #2c3038;
        border: 1px solid #444a58;
        border-radius: 5px;
        min-height: 16px;
    }
    progressbar progress {
        background-image: none;
        background-color: #3694ee;
        border-radius: 4px;
        min-height: 14px;
    }
    .lf-cancel {
        background-image: none;
        background-color: #323640;
        color: #eceff4;
        border: 1px solid #4e5462;
        border-radius: 5px;
        box-shadow: none;
        padding: 4px 16px;
        font-size: 12px;
    }
    .lf-cancel:hover {
        background-color: #3e4452;
        border-color: #626a7c;
    }
    .lf-cancel:active {
        background-color: #4a505e;
    }
    """
    prov = Gtk.CssProvider()
    prov.load_from_data(css)
    Gtk.StyleContext.add_provider_for_screen(
        Gdk.Screen.get_default(), prov, Gtk.STYLE_PROVIDER_PRIORITY_APPLICATION
    )

    win = Gtk.Window(type=Gtk.WindowType.TOPLEVEL)
    win.set_title(TITLE)
    win.set_default_size(WIN_W, WIN_H)
    win.set_size_request(WIN_W, WIN_H)
    win.set_resizable(False)
    win.set_decorated(False)
    win.set_keep_above(True)
    win.set_skip_taskbar_hint(True)

    # Position directly below the mouse cursor on the active monitor
    try:
        disp = Gdk.Display.get_default()
        _, px, py = disp.get_default_seat().get_pointer().get_position()
        mon = disp.get_monitor_at_point(px, py)
        wa = mon.get_workarea() if mon else None
        if wa and wa.width > 0 and wa.height > 0:
            x = int(px - WIN_W // 2)
            y = int(py + 28)
            if y + WIN_H > wa.y + wa.height - 12:
                y = int(py - WIN_H - 24)
            min_x = wa.x + 12
            max_x = max(min_x, wa.x + wa.width - WIN_W - 12)
            min_y = wa.y + 12
            max_y = max(min_y, wa.y + wa.height - WIN_H - 12)
            x = max(min_x, min(x, max_x))
            y = max(min_y, min(y, max_y))
            win.move(x, y)
    except Exception:
        win.set_position(Gtk.WindowPosition.CENTER)

    cancelled = [False]

    def on_cancel(*_args):
        cancelled[0] = True
        Gtk.main_quit()

    def on_key(_w, ev):
        if ev.keyval == Gdk.KEY_Escape:
            on_cancel()
            return True
        return False

    win.connect("delete-event", lambda *a: (on_cancel(), False)[1])
    win.connect("key-press-event", on_key)

    root = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=0)
    win.add(root)

    # Draggable dark header bar
    hdr_ev = Gtk.EventBox()
    hdr_ev.get_style_context().add_class("lf-header")
    hdr_box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
    hdr_ev.add(hdr_box)
    title_lbl = Gtk.Label(label=TITLE)
    title_lbl.set_xalign(0.0)
    title_lbl.get_style_context().add_class("lf-title")
    hdr_box.pack_start(title_lbl, True, True, 0)
    close_btn = Gtk.Button(label="\u00d7")
    close_btn.get_style_context().add_class("lf-close")
    close_btn.set_can_focus(False)
    close_btn.connect("clicked", on_cancel)
    hdr_box.pack_end(close_btn, False, False, 0)

    def on_hdr_press(_w, ev):
        if ev.button == 1:
            win.begin_move_drag(ev.button, int(ev.x_root), int(ev.y_root), ev.time)
        return False
    hdr_ev.connect("button-press-event", on_hdr_press)
    root.pack_start(hdr_ev, False, False, 0)

    # Body
    body = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=10)
    body.set_margin_start(16)
    body.set_margin_end(16)
    body.set_margin_top(12)
    body.set_margin_bottom(12)
    root.pack_start(body, True, True, 0)

    status_lbl = Gtk.Label(label=INIT_TEXT)
    status_lbl.set_xalign(0.0)
    status_lbl.set_ellipsize(3)
    status_lbl.get_style_context().add_class("lf-status")
    body.pack_start(status_lbl, False, False, 0)

    bar = Gtk.ProgressBar()
    bar.set_fraction(0.0)
    body.pack_start(bar, False, False, 0)

    btn_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=0)
    cancel_btn = Gtk.Button(label="Cancel")
    cancel_btn.get_style_context().add_class("lf-cancel")
    cancel_btn.connect("clicked", on_cancel)
    btn_row.pack_end(cancel_btn, False, False, 0)
    body.pack_end(btn_row, False, False, 0)

    os.set_blocking(sys.stdin.fileno(), False)
    buf = [""]

    def on_stdin(_src, cond):
        if cond & GLib.IO_IN:
            try:
                chunk = os.read(sys.stdin.fileno(), 4096)
            except BlockingIOError:
                return True
            if not chunk:
                Gtk.main_quit()
                return False
            buf[0] += chunk.decode("utf-8", errors="replace")
            while "\n" in buf[0]:
                line, buf[0] = buf[0].split("\n", 1)
                line = line.strip()
                if not line:
                    continue
                if line.startswith("#"):
                    status_lbl.set_text(line[1:])
                else:
                    try:
                        pct = int(line)
                        bar.set_fraction(max(0.0, min(1.0, pct / 100.0)))
                        if pct >= 100:
                            Gtk.main_quit()
                            return False
                    except ValueError:
                        pass
        if cond & (GLib.IO_HUP | GLib.IO_ERR):
            Gtk.main_quit()
            return False
        return True

    GLib.io_add_watch(sys.stdin.fileno(), GLib.IO_IN | GLib.IO_HUP | GLib.IO_ERR, on_stdin)
    win.show_all()
    Gtk.main()
    sys.exit(1 if cancelled[0] else 0)

def run_tk():
    import queue, threading
    import tkinter as tk

    root = tk.Tk()
    root.overrideredirect(True)
    root.attributes("-topmost", True)
    root.configure(bg="#3c4250")

    px, py = root.winfo_pointerxy()
    sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
    x = max(12, min(px - WIN_W // 2, sw - WIN_W - 12))
    y = py + 28
    if y + WIN_H > sh - 12:
        y = max(12, py - WIN_H - 24)
    root.geometry(f"{WIN_W}x{WIN_H}+{x}+{y}")

    inner = tk.Frame(root, bg="#1c1e23")
    inner.pack(fill="both", expand=True, padx=1, pady=1)

    hdr = tk.Frame(inner, bg="#252830", height=28)
    hdr.pack(fill="x")
    tk.Label(hdr, text=TITLE, bg="#252830", fg="#e4e8ee", font=("Sans", 9, "bold")).pack(side="left", padx=10, pady=4)

    cancelled = [False]
    def on_cancel(*_a):
        cancelled[0] = True
        root.quit()

    tk.Button(hdr, text="\u00d7", command=on_cancel, bg="#252830", fg="#9aa2b1",
              activebackground="#3a3f4d", activeforeground="#ffffff",
              bd=0, highlightthickness=0, padx=6).pack(side="right", padx=4)

    status_var = tk.StringVar(value=INIT_TEXT)
    tk.Label(inner, textvariable=status_var, bg="#1c1e23", fg="#dce0e8",
             anchor="w", font=("Sans", 9)).pack(fill="x", padx=16, pady=(10, 6))

    bar_w = WIN_W - 34
    cv = tk.Canvas(inner, width=bar_w, height=16, bg="#2c3038",
                   highlightthickness=1, highlightbackground="#444a58")
    cv.pack(padx=16)
    fill_rect = cv.create_rectangle(1, 1, 1, 15, fill="#3694ee", outline="")

    tk.Button(inner, text="Cancel", command=on_cancel, bg="#323640", fg="#eceff4",
              activebackground="#4a505e", activeforeground="#ffffff",
              bd=1, relief="solid", highlightthickness=0, padx=14, pady=2).pack(side="right", padx=16, pady=8)

    q = queue.Queue()
    def reader():
        for raw in sys.stdin:
            q.put(raw.strip())
        q.put(None)
    threading.Thread(target=reader, daemon=True).start()

    def poll():
        try:
            while True:
                item = q.get_nowait()
                if item is None:
                    root.quit()
                    return
                if item.startswith("#"):
                    status_var.set(item[1:])
                else:
                    try:
                        pct = max(0, min(100, int(item)))
                        cv.coords(fill_rect, 1, 1, 1 + int((bar_w - 2) * pct / 100.0), 15)
                        if pct >= 100:
                            root.quit()
                            return
                    except ValueError:
                        pass
        except queue.Empty:
            pass
        root.after(30, poll)

    root.after(30, poll)
    root.mainloop()
    sys.exit(1 if cancelled[0] else 0)

try:
    run_gtk()
except Exception:
    run_tk()
)PY";

int detectLinuxDarkDialogSupport(const std::string& pythonPath) {
    static int cached = -1; // -1 = unknown, 0 = unsupported, 1 = supported
    if (cached >= 0) return cached;
    if (pythonPath.empty()) {
        cached = 0;
        return 0;
    }
    int rc = runCommandCapture(
        {pythonPath, "-c",
         "ok=False\n"
         "try:\n"
         " import gi; gi.require_version('Gtk','3.0'); from gi.repository import Gtk; ok=True\n"
         "except Exception:\n"
         " try:\n"
         "  import tkinter; ok=True\n"
         " except Exception:\n"
         "  pass\n"
         "raise SystemExit(0 if ok else 1)\n"},
        nullptr
    );
    cached = (rc == 0) ? 1 : 0;
    return cached;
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

    const std::string pythonPath  = findInPath("python3");
    const std::string kdialogPath = findInPath("kdialog");
    const std::string zenityPath  = findInPath("zenity");
    const std::string yadPath     = findInPath("yad");

    // Primary Linux dialog: sleek dark-themed floating progress card positioned directly
    // below the mouse pointer on the active monitor (works on X11, KDE Wayland & GNOME Wayland).
    if (detectLinuxDarkDialogSupport(pythonPath) == 1) {
        std::vector<std::string> envOverrides;
        const char* disp = std::getenv("DISPLAY");
        if (disp && disp[0] != '\0') {
            envOverrides.push_back("GDK_BACKEND=x11");
        }
        envOverrides.push_back("GTK_THEME=Adwaita:dark");
        if (spawnStdinPipeProcess(
                {pythonPath, "-c", kLinuxDarkProgressScript, title, initialText},
                stdinFd_, childPid_, envOverrides)) {
            backend_ = Backend::LinuxDark;
            return true;
        }
    }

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
    const int minIntervalMs = (backend_ == Backend::KDialog) ? 180
                            : (backend_ == Backend::LinuxDark ? 50 : 80);
    if (lastPct_ >= 0 && pct == lastPct_ && elapsedMs < minIntervalMs) {
        return true;
    }
    if (lastPct_ >= 0 && elapsedMs < minIntervalMs && pct < 99) {
        return true;
    }

    lastPct_ = pct;
    lastUpdateTime_ = now;

    if (backend_ == Backend::LinuxDark || backend_ == Backend::Zenity || backend_ == Backend::Yad) {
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
    if (backend_ == Backend::LinuxDark || backend_ == Backend::Zenity || backend_ == Backend::Yad) {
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

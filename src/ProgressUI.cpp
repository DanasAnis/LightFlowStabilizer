#include "ProgressUI.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

#ifdef __linux__
#include <cctype>
#include <cstdlib>
#include <fcntl.h>
#include <signal.h>
#include <spawn.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

extern char** environ;
#endif

namespace lfstab {

namespace {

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
    const char* noGui = std::getenv("LIGHTFLOW_NO_GUI_PROGRESS");
    if (noGui && std::strcmp(noGui, "1") == 0) {
        return false;
    }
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

// Run a short command via posix_spawn, optionally capturing stdout, redirecting stderr to /dev/null.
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

NativeProgressDialog::~NativeProgressDialog() {
    finish();
}

bool NativeProgressDialog::start(const std::string& title, const std::string& initialText) {
    finish();
    cancelled_ = false;
    lastPct_ = -1;
    lastUpdateTime_ = std::chrono::steady_clock::now();

#ifdef __linux__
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

        // Parse "<service> <objectPath>" from kdialog output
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

        // Enable Cancel button on kdialog progress window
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
#endif

    return false;
}

bool NativeProgressDialog::update(double fraction, const std::string& statusText) {
    if (backend_ == Backend::None) return true;
    if (cancelled_) return false;

#ifdef __linux__
    const int pct = std::clamp(static_cast<int>(std::lround(fraction * 100.0)), 0, 99);
    const auto now = std::chrono::steady_clock::now();
    const auto elapsedMs = std::chrono::duration_cast<std::chrono::milliseconds>(now - lastUpdateTime_).count();

    // Throttle IPC updates so dialog stays smooth with negligible CPU overhead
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
                // Dialog closed or Cancel pressed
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
#endif

    return true;
}

void NativeProgressDialog::finish() {
#ifdef __linux__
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
#endif
    backend_ = Backend::None;
}

} // namespace lfstab

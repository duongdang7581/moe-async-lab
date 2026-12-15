#include "shell.hpp"

#if defined(_WIN32)
#error "gpuctl dùng fork/exec của POSIX: hãy build và chạy trong WSL2, Linux hoặc macOS"
#endif

#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <sys/utsname.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>

namespace gpuctl {

CommandError::CommandError(const std::vector<std::string>& argv_, const Result& result_)
    : std::runtime_error("lệnh lỗi (mã " + std::to_string(result_.rc) + "): " + shell_join(argv_) + "\n  " +
                         trim(result_.err.empty() ? result_.out : result_.err).substr(0, 500)),
      argv(argv_),
      result(result_) {}

std::string describe(const std::vector<std::string>& argv, const Env& env, const std::string& input) {
    std::vector<std::string> parts;
    for (const auto& kv : env) parts.push_back(kv.first + "=" + kv.second);
    parts.push_back(shell_join(argv));
    const std::string text = join(parts, " ");
    return input.empty() ? text : "echo " + shell_quote(trim(input)) + " | " + text;
}

Result Shell::run(const std::vector<std::string>& argv, const RunOpts& opts) {
    if ((opts.mutate || verbose) && echo) echo("  $ " + describe(argv, opts.env, opts.input));
    Result result = execute(argv, opts);
    if (opts.check && result.rc != 0) throw CommandError(argv, result);
    return result;
}

// ---------------------------------------------------------------- RealShell
RealShell::RealShell() {
    signal(SIGPIPE, SIG_IGN);  // lệnh con thoát sớm thì không làm chết gpuctl khi ghi stdin
    echo = [](const std::string& line) { std::cout << line << std::endl; };
}

PlatformInfo RealShell::platform() {
    PlatformInfo info;
    utsname uts{};
    info.os = uname(&uts) == 0 ? uts.sysname : "unknown";
    if (info.os == "Linux") {
        std::ifstream version("/proc/version");
        std::stringstream buf;
        buf << version.rdbuf();
        info.wsl = lower(buf.str()).find("microsoft") != std::string::npos;
    }
    if (const char* path = std::getenv("PATH")) {
        for (const auto& dir : split(path, ':')) {
            const std::string candidate = (dir.empty() ? "." : dir) + "/nvidia-cuda-mps-control";
            if (access(candidate.c_str(), X_OK) == 0) {
                info.mps_control = candidate;
                break;
            }
        }
    }
    info.is_root = geteuid() == 0;
    return info;
}

void RealShell::makedirs(const std::string& path) { std::filesystem::create_directories(path); }

bool RealShell::exists(const std::string& path) { return std::filesystem::exists(path); }

namespace {

void close_fd(int& fd) {
    if (fd >= 0) close(fd);
    fd = -1;
}

std::string read_temp(int& fd) {
    std::string text;
    if (fd < 0) return text;
    lseek(fd, 0, SEEK_SET);
    char buf[4096];
    ssize_t n;
    while ((n = read(fd, buf, sizeof buf)) > 0) text.append(buf, static_cast<size_t>(n));
    close_fd(fd);
    return text;
}

int make_temp() {
    char name[] = "/tmp/gpuctl-outXXXXXX";
    const int fd = mkstemp(name);
    if (fd >= 0) unlink(name);  // file biến mất khi đóng fd
    return fd;
}

void write_all(int fd, const std::string& data) {
    size_t done = 0;
    while (done < data.size()) {
        const ssize_t n = write(fd, data.data() + done, data.size() - done);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return;  // lệnh con không đọc stdin nữa
        done += static_cast<size_t>(n);
    }
}

}  // namespace

Result RealShell::execute(const std::vector<std::string>& argv, const RunOpts& opts) {
    int in_pipe[2] = {-1, -1}, out_pipe[2] = {-1, -1}, err_pipe[2] = {-1, -1};
    int out_file = -1, err_file = -1;
    auto close_all = [&] {
        for (int* fd : {&in_pipe[0], &in_pipe[1], &out_pipe[0], &out_pipe[1], &err_pipe[0], &err_pipe[1], &out_file, &err_file}) {
            close_fd(*fd);
        }
    };
    if (pipe(in_pipe) != 0 || pipe(out_pipe) != 0 || pipe(err_pipe) != 0) {
        const std::string why = std::strerror(errno);
        close_all();
        return {126, "", "không tạo được pipe: " + why};
    }
    if (opts.daemonizes) {
        out_file = make_temp();
        err_file = make_temp();
    }
    const pid_t pid = fork();
    if (pid < 0) {
        const std::string why = std::strerror(errno);
        close_all();
        return {126, "", "không fork được: " + why};
    }

    if (pid == 0) {  // tiến trình con
        dup2(in_pipe[0], STDIN_FILENO);
        if (opts.daemonizes) {
            dup2(out_file, STDOUT_FILENO);
            dup2(err_file, STDERR_FILENO);
            close(out_file);
            close(err_file);
        } else {
            dup2(out_pipe[1], STDOUT_FILENO);
            dup2(err_pipe[1], STDERR_FILENO);
        }
        for (int fd : {in_pipe[0], in_pipe[1], out_pipe[0], out_pipe[1], err_pipe[0], err_pipe[1]}) close(fd);
        signal(SIGPIPE, SIG_DFL);  // gpuctl bỏ qua SIGPIPE, lệnh con thì không (như subprocess của Python)
        for (const auto& kv : opts.env) setenv(kv.first.c_str(), kv.second.c_str(), 1);
        std::vector<char*> args;
        for (const auto& a : argv) args.push_back(const_cast<char*>(a.c_str()));
        args.push_back(nullptr);
        execvp(args[0], args.data());
        const std::string msg = "không tìm thấy lệnh " + argv[0] + "\n";
        if (write(STDERR_FILENO, msg.data(), msg.size()) < 0) {}
        _exit(127);
    }

    close_fd(in_pipe[0]);
    close_fd(out_pipe[1]);
    close_fd(err_pipe[1]);
    write_all(in_pipe[1], opts.input);  // đầu vào luôn ngắn (như "quit"), nên ghi hết trước rồi mới đọc
    close_fd(in_pipe[1]);

    Result result;
    if (opts.daemonizes) {
        close_fd(out_pipe[0]);
        close_fd(err_pipe[0]);
    }
    // Đọc song song stdout và stderr để lệnh con không bị nghẽn khi một bên đầy.
    while (out_pipe[0] >= 0 || err_pipe[0] >= 0) {
        pollfd fds[2] = {{out_pipe[0], POLLIN, 0}, {err_pipe[0], POLLIN, 0}};
        if (poll(fds, 2, -1) < 0) {
            if (errno == EINTR) continue;
            break;
        }
        for (int i = 0; i < 2; ++i) {
            int& fd = i == 0 ? out_pipe[0] : err_pipe[0];
            if (fd < 0 || !(fds[i].revents & (POLLIN | POLLHUP | POLLERR))) continue;
            char buf[4096];
            const ssize_t n = read(fd, buf, sizeof buf);
            if (n > 0) (i == 0 ? result.out : result.err).append(buf, static_cast<size_t>(n));
            else close_fd(fd);
        }
    }
    int status = 0;
    while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
    result.rc = WIFEXITED(status) ? WEXITSTATUS(status) : 128 + WTERMSIG(status);
    if (opts.daemonizes) {
        result.out = read_temp(out_file);
        result.err = read_temp(err_file);
    }
    return result;
}

}  // namespace gpuctl

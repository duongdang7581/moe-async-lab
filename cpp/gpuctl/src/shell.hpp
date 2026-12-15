// Chạy lệnh hệ thống. Mọi lệnh của gpuctl đều đi qua đây, nên có thể thay bằng bộ mô phỏng.
#pragma once

#include <functional>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "text.hpp"

namespace gpuctl {

struct Result {
    int rc = 0;
    std::string out;
    std::string err;
};

struct CommandError : std::runtime_error {
    CommandError(const std::vector<std::string>& argv, const Result& result);
    std::vector<std::string> argv;
    Result result;
};

struct RunOpts {
    std::string input;            // gửi vào stdin
    Env env;                      // biến môi trường thêm vào
    bool check = true;            // mã thoát khác 0 thì ném CommandError
    bool mutate = false;          // lệnh làm thay đổi hệ thống: luôn in ra
    // Lệnh tự tách ra chạy nền (như `nvidia-cuda-mps-control -d`): ghi đầu ra vào file tạm thay vì
    // pipe, để tiến trình nền có giữ lại stdout/stderr thì gpuctl cũng không bị treo chờ.
    bool daemonizes = false;
};

struct PlatformInfo {
    std::string os;  // "Linux", "Darwin", ...
    bool wsl = false;
    std::optional<std::string> mps_control;
    bool is_root = false;
};

std::string describe(const std::vector<std::string>& argv, const Env& env = {}, const std::string& input = "");

class Shell {
public:
    virtual ~Shell() = default;
    virtual PlatformInfo platform() = 0;
    virtual void makedirs(const std::string& path) = 0;
    virtual bool exists(const std::string& path) = 0;
    virtual bool simulated() const = 0;

    // In lệnh (nếu cần), chạy, và kiểm tra mã thoát.
    Result run(const std::vector<std::string>& argv, const RunOpts& opts = {});

    bool verbose = false;
    std::function<void(const std::string&)> echo;

protected:
    virtual Result execute(const std::vector<std::string>& argv, const RunOpts& opts) = 0;
};

// Chạy lệnh thật bằng fork + execvp (Linux, macOS, WSL2).
class RealShell : public Shell {
public:
    RealShell();
    PlatformInfo platform() override;
    void makedirs(const std::string& path) override;
    bool exists(const std::string& path) override;
    bool simulated() const override { return false; }

protected:
    Result execute(const std::vector<std::string>& argv, const RunOpts& opts) override;
};

}  // namespace gpuctl

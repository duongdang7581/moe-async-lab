// Máy giả lập để chạy thử gpuctl khi không có GPU: giả nvidia-smi, MPS và docker.
//
// Đầu ra bắt chước định dạng trong tài liệu NVIDIA, nên đi qua đúng các bộ đọc dùng với máy thật.
// Máy giả cũng kiểm tra lỗi như máy thật: không xóa được instance MIG khi còn container hay daemon
// MPS đang dùng, client MPS phải trỏ đúng daemon của thiết bị mình. Trạng thái được lưu trong
// .gpuctl/sim-machine.json (cùng định dạng với bản Python) để up, status, down dùng chung một máy.
#pragma once

#include <filesystem>
#include <optional>
#include <string>
#include <vector>

#include "shell.hpp"
#include "state.hpp"

namespace gpuctl {

class SimShell : public Shell {
public:
    SimShell(const std::string& preset, const std::filesystem::path& base_dir);
    PlatformInfo platform() override;
    void makedirs(const std::string& path) override;
    bool exists(const std::string& path) override;
    bool simulated() const override { return true; }

    const json& machine() const { return m_; }
    static std::vector<std::string> presets();

protected:
    Result execute(const std::vector<std::string>& argv, const RunOpts& opts) override;

private:
    void save() const;
    json& gpu(int index);
    std::optional<std::string> device_problem(const std::string& uuid) const;
    std::vector<std::string> users_of(const std::string& uuid) const;
    int free_count(const json& g, int pid) const;

    Result smi(std::vector<std::string> args);
    std::string field(const json& g, const std::string& name) const;
    std::string listing() const;
    Result set_mig(json& g, bool on);
    Result mig(std::vector<std::string> args);
    std::string lgip(const json& g) const;
    Result create(json& g, int pid);
    Result destroy_ci(json& g, int gi, int ci);
    Result destroy_gi(json& g, int gi);
    Result mps(const std::vector<std::string>& args, const std::string& input, const Env& env);
    Result docker(const std::vector<std::string>& args);
    Result docker_run(const std::vector<std::string>& args);

    std::filesystem::path path_;
    json m_;
};

}  // namespace gpuctl

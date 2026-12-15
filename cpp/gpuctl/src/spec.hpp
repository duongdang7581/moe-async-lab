// Đọc file khai báo kiểu docker-compose, có thêm khối `gpu:` cho từng dịch vụ.
// Cùng định dạng với bản Python, nên các file trong examples/ dùng chung được:
//
//   name: lab
//   x-gpuctl:
//     allow_degrade: false     # true: thiếu phần cứng riêng thì hạ 'hard' xuống 'soft'
//   services:
//     train:
//       image: my-image
//       command: python train.py
//       cpus: 4                # như docker run --cpus
//       mem_limit: 16g         # như docker run --memory
//       gpu:
//         sm: 40%              # phần sức tính của GPU (như --cpus)
//         memory: 20GiB        # trần VRAM (như --memory)
//         isolation: hard      # hard = phần cứng riêng (MIG), soft = MPS, none = chia thời gian
//         device: 0            # (tùy chọn) ghim vào GPU số 0
#pragma once

#include <cstdint>
#include <filesystem>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "text.hpp"

namespace gpuctl {

struct SpecError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

struct GpuRequest {
    std::optional<double> sm;       // phần SM của một GPU đầy đủ, 0..1
    std::optional<int64_t> memory;  // byte
    std::string isolation = "soft";
    std::optional<int> device;

    std::pair<int64_t, double> size_key() const { return {memory.value_or(0), sm.value_or(0.0)}; }
};

struct Service {
    std::string name;
    std::string image;
    std::optional<std::vector<std::string>> command;
    Env environment;
    std::vector<std::string> volumes;
    std::vector<std::string> ports;
    std::optional<std::string> user;
    std::optional<std::string> working_dir;
    std::optional<std::string> cpus;
    std::optional<std::string> cpuset;
    std::optional<std::string> mem_limit;
    std::vector<std::string> docker_args;
    std::optional<GpuRequest> gpu;
};

struct Spec {
    std::string project;
    std::vector<Service> services;  // giữ đúng thứ tự trong file
    std::filesystem::path base_dir;
    std::filesystem::path path;
    bool allow_degrade = false;
    std::vector<std::string> warnings;

    const Service& service(const std::string& name) const;
};

Spec load_spec(const std::filesystem::path& path);
Spec parse_spec_text(const std::string& yaml_text, const std::filesystem::path& base_dir,
                     const std::string& default_name = "stack");

}  // namespace gpuctl

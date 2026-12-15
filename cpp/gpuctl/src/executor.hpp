// Các bước 3 đến 6 của pipeline: bật MIG, tạo instance, khởi động MPS, chạy container; và dọn dẹp.
//
// Lệnh dùng ở đây bám theo tài liệu NVIDIA:
//   nvidia-smi -i N -mig 1                       bật MIG (A100 sẽ reset GPU)
//   nvidia-smi mig -i N -cgi <profile> -C        tạo GPU instance kèm compute instance mặc định
//   nvidia-smi mig -i N -gi G -ci C -dci, -dgi   xóa compute instance rồi GPU instance
//   CUDA_VISIBLE_DEVICES=<uuid> CUDA_MPS_PIPE_DIRECTORY=... nvidia-cuda-mps-control -d
//                                               một daemon MPS cho mỗi GPU hoặc instance MIG
//   echo quit | nvidia-cuda-mps-control          tắt daemon
//   docker run --gpus device=<uuid> ...          giao đúng GPU hoặc instance MIG cho container
#pragma once

#include <functional>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "planner.hpp"
#include "shell.hpp"
#include "spec.hpp"
#include "state.hpp"

namespace gpuctl {

struct ExecError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

extern const char* const kMpsBase;
using Logger = std::function<void(const std::string&)>;

std::pair<std::string, std::string> mps_dirs(const std::string& project, const std::string& slot_key);  // (pipe, log)

void enable_mig(Shell& shell, int index);
void disable_mig(Shell& shell, int index);
std::set<std::string> mig_uuids(Shell& shell, int index);

struct CreatedInstance {
    std::string uuid;
    int gi = 0;
    int ci = 0;
};
// "Successfully created GPU instance ID  2 on GPU  0 using profile MIG 3g.20gb (ID  9)" -> 2
std::optional<int> parse_created_gi(const std::string& output);
// "Successfully created compute instance ID  0 on GPU  0 GPU instance ID  2 ..." -> 0
std::optional<int> parse_created_ci(const std::string& output);
CreatedInstance create_mig_instance(Shell& shell, int index, int profile_id);
void destroy_mig_instance(Shell& shell, int gpu, int gi, int ci);

Env mps_start_env(const std::string& uuid, const std::string& pipe, const std::string& log);
void start_mps(Shell& shell, const std::string& uuid, const std::string& pipe, const std::string& log);
void stop_mps(Shell& shell, const std::string& pipe);

std::string container_name(const std::string& project, const std::string& service);
std::vector<std::string> docker_run_args(const std::string& project, const Service& svc, const Assignment* assignment,
                                         const std::string& slot_uuid, const std::string& pipe, bool gpus_all);
std::map<std::string, std::string> container_status(Shell& shell, const std::string& project);

std::vector<std::string> preview_commands(const Spec& spec, const Plan& plan);
void run_up(const Spec& spec, Plan& plan, Shell& shell, const StateStore& store, json& state, const Logger& log);
std::vector<std::string> run_down(json& state, Shell& shell, const StateStore& store, bool keep_mig);

}  // namespace gpuctl

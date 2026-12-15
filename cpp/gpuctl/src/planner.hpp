// Bước 2 của pipeline: xếp từng dịch vụ cần GPU vào một ô (slot) trên GPU.
//
//   hard -> phần cứng dành riêng: một instance MIG, hoặc nguyên một GPU không hỗ trợ MIG
//           (giống --cpuset-cpus + --memory)
//   soft -> client MPS có trần % SM và trần VRAM (giống --cpus + --memory)
//   none -> dùng chung theo lát thời gian, không có trần nào được cưỡng chế
//
// make_plan chỉ tính toán, không chạy lệnh nào, nên kiểm thử được mà không cần GPU.
#pragma once

#include <cstdint>
#include <deque>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include "discover.hpp"
#include "spec.hpp"

namespace gpuctl {

constexpr double kMigMemoryTolerance = 0.95;  // 1g.10gb thực ra ~9,75 GiB nhưng vẫn coi là đủ cho 10GiB

struct Slot {
    std::string key;
    int gpu = 0;
    std::string kind;                  // "full" = cả GPU, "mig" = một instance MIG
    std::string role;                  // "exclusive" = một dịch vụ dùng riêng, "shared" = dùng chung
    std::optional<std::string> uuid;   // với MIG thì chỉ biết sau khi tạo instance
    double fraction = 1.0;             // phần SM so với cả GPU
    int64_t memory = 0;
    std::optional<int> profile_id;
    std::optional<std::string> profile_name;
    int slices = 0;
    std::vector<std::string> services;
    int64_t mem_used = 0;
    double sm_used = 0.0;              // tổng phần SM (so với cả GPU) các dịch vụ trong ô đã xin
};

struct Assignment {
    std::string service;
    std::string slot;
    std::string mode;                   // mig | gpu | mps | mig+mps | timeslice | mig+timeslice
    std::optional<int> sm_percent;      // trần MPS, tính theo phần SM của ô
    std::optional<int64_t> mem_limit_mib;
    std::string note;
};

struct Plan {
    std::string project;
    std::deque<Slot> slots;  // deque: thêm ô mới không làm hỏng tham chiếu tới các ô cũ
    std::vector<Assignment> assignments;
    std::vector<int> enable_mig;
    bool deferred = false;
    bool gpus_all = false;  // Docker trên Windows/WSL chỉ nhận --gpus all, không chọn được từng GPU
    std::vector<std::string> warnings;
    std::vector<std::string> errors;

    Slot& slot(const std::string& key);
    const Slot& slot(const std::string& key) const;
    const Assignment* find(const std::string& service) const;
    std::vector<const Slot*> mps_slots() const;
    bool needs_root() const;
};

const std::map<std::string, std::string>& mode_names();
bool is_mps_mode(const std::string& mode);
std::string describe_need(const GpuRequest& req);
Plan make_plan(const Spec& spec, const Inventory& inv);

}  // namespace gpuctl

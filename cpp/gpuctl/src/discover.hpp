// Bước 1 của pipeline: dò GPU, MIG và MPS trên máy. Chỉ đọc, không thay đổi gì.
//
// Mọi thông tin lấy từ nvidia-smi. Các bộ đọc bám theo định dạng trong tài liệu MIG của NVIDIA:
//   nvidia-smi --query-gpu=...   (CSV)
//   nvidia-smi -L                (danh sách GPU và thiết bị MIG kèm UUID)
//   nvidia-smi mig -i N -lgip    (bảng profile MIG: ID, Free/Total, bộ nhớ, số SM)
#pragma once

#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include "shell.hpp"

namespace gpuctl {

extern const char* const kQueryFields;

struct MigProfile {
    int id = 0;
    std::string name;  // ví dụ "3g.40gb"
    int slices = 1;    // số lát tính toán, ví dụ 3
    int sm_count = 0;
    int64_t memory = 0;  // byte
    int free = 0;        // còn tạo thêm được bao nhiêu, theo nvidia-smi
    int total = 0;
};

struct MigDevice {
    std::string name;
    int index = 0;
    std::string uuid;
};

struct Gpu {
    int index = 0;
    std::string uuid;
    std::string name;
    int64_t memory = 0;
    bool mig_capable = false;
    bool mig_enabled = false;
    bool mig_pending = false;
    std::vector<MigProfile> profiles;
    std::vector<MigDevice> mig_devices;

    int max_slices() const;
    int mem_slices_total() const;  // A100/H100/B200: 7 lát tính toán nhưng 8 lát bộ nhớ
    double fraction(const MigProfile& p) const;
    int mem_slices(const MigProfile& p) const;
    const MigProfile* profile_by_name(const std::string& name) const;
};

struct Inventory {
    std::vector<Gpu> gpus;
    std::string os;
    bool wsl = false;
    std::optional<std::string> mps_control;
    bool is_root = false;
    std::vector<std::string> notes;

    bool mps_available() const;
    std::string mps_reason() const;
};

std::vector<Gpu> parse_query(const std::string& text);
std::map<int, std::vector<MigProfile>> parse_lgip(const std::string& text);
std::map<int, std::vector<MigDevice>> parse_list(const std::string& text);
Inventory discover(Shell& shell);

}  // namespace gpuctl

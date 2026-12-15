#include "discover.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <regex>

namespace gpuctl {

const char* const kQueryFields = "index,uuid,name,memory.total,mig.mode.current,mig.mode.pending";

namespace {

bool is_na(const std::string& s) {
    return s.empty() || s == "[N/A]" || s == "N/A" || s == "[Not Supported]" || s == "Not Supported";
}

bool all_digits(const std::string& s) {
    return !s.empty() && std::all_of(s.begin(), s.end(), [](unsigned char c) { return std::isdigit(c); });
}

}  // namespace

int Gpu::max_slices() const {
    int best = 0;
    for (const auto& p : profiles) best = std::max(best, p.slices);
    return best > 0 ? best : 7;
}

int Gpu::mem_slices_total() const { return max_slices() == 7 ? 8 : max_slices(); }

double Gpu::fraction(const MigProfile& p) const { return static_cast<double>(p.slices) / max_slices(); }

int Gpu::mem_slices(const MigProfile& p) const {
    int64_t biggest = 0;
    for (const auto& q : profiles) biggest = std::max(biggest, q.memory);
    const double unit = static_cast<double>(biggest) / mem_slices_total();
    return std::max(1, static_cast<int>(std::lround(static_cast<double>(p.memory) / unit)));
}

const MigProfile* Gpu::profile_by_name(const std::string& name) const {
    // "1c.3g.40gb" là một phần của instance 3g.40gb
    const std::string base = std::regex_replace(name, std::regex(R"(^\d+c\.)"), "");
    for (const auto& p : profiles) {
        if (p.name == base) return &p;
    }
    return nullptr;
}

bool Inventory::mps_available() const { return os == "Linux" && !wsl && mps_control.has_value(); }

std::string Inventory::mps_reason() const {
    if (os != "Linux") return "MPS chỉ chạy trên Linux, máy này là " + os;
    if (wsl) return "WSL2 không chạy được MPS";
    if (!mps_control) return "không tìm thấy lệnh nvidia-cuda-mps-control";
    return "sẵn sàng";
}

std::vector<Gpu> parse_query(const std::string& text) {
    std::vector<Gpu> gpus;
    for (const auto& line : splitlines(text)) {
        std::vector<std::string> parts;
        for (const auto& p : split(line, ',')) parts.push_back(trim(p));
        if (parts.size() < 6 || !all_digits(parts[0])) continue;
        const std::string& current = parts[parts.size() - 2];
        const std::string& pending = parts[parts.size() - 1];
        Gpu g;
        g.index = std::stoi(parts[0]);
        g.uuid = parts[1];
        g.name = join(std::vector<std::string>(parts.begin() + 2, parts.end() - 3), ", ");
        g.memory = static_cast<int64_t>(std::stod(parts[parts.size() - 3])) * (1LL << 20);
        g.mig_capable = !is_na(current);
        g.mig_enabled = g.mig_capable && current == "Enabled";
        g.mig_pending = g.mig_capable && pending != current;
        gpus.push_back(g);
    }
    return gpus;
}

std::map<int, std::vector<MigProfile>> parse_lgip(const std::string& text) {
    static const std::regex row(R"(^\|\s*(\d+)\s+MIG\s+(\S+)\s+(\d+)\s+(\d+)/(\d+)\s+([\d.]+)\s+\S+\s+(\d+))");
    static const std::regex slices_re(R"(^(?:\d+c\.)?(\d+)g\.)");
    std::map<int, std::vector<MigProfile>> result;
    for (const auto& line : splitlines(text)) {
        std::smatch m;
        if (!std::regex_search(line, m, row)) continue;
        MigProfile p;
        p.name = m[2].str();
        p.id = std::stoi(m[3].str());
        p.free = std::stoi(m[4].str());
        p.total = std::stoi(m[5].str());
        p.memory = static_cast<int64_t>(std::stod(m[6].str()) * (1LL << 30));
        p.sm_count = std::stoi(m[7].str());
        std::smatch s;
        p.slices = std::regex_search(p.name, s, slices_re) ? std::stoi(s[1].str()) : 1;
        result[std::stoi(m[1].str())].push_back(p);
    }
    return result;
}

std::map<int, std::vector<MigDevice>> parse_list(const std::string& text) {
    static const std::regex gpu_re(R"(^\s*GPU\s+(\d+):.*\(UUID:\s*(GPU-[^)\s]+)\))");
    static const std::regex mig_re(R"(^\s+MIG\s+(\S+)\s+Device\s+(\d+):\s*\(UUID:\s*(MIG-[^)\s]+)\))");
    std::map<int, std::vector<MigDevice>> result;
    std::optional<int> current;
    for (const auto& line : splitlines(text)) {
        std::smatch m;
        if (std::regex_search(line, m, gpu_re)) {
            current = std::stoi(m[1].str());
            result[*current];
        } else if (current && std::regex_search(line, m, mig_re)) {
            result[*current].push_back({m[1].str(), std::stoi(m[2].str()), m[3].str()});
        }
    }
    return result;
}

Inventory discover(Shell& shell) {
    const PlatformInfo info = shell.platform();
    Inventory inv;
    inv.os = info.os;
    inv.wsl = info.wsl;
    inv.mps_control = info.mps_control;
    inv.is_root = info.is_root;

    RunOpts read_only;
    read_only.check = false;
    const Result res = shell.run({"nvidia-smi", std::string("--query-gpu=") + kQueryFields,
                                  "--format=csv,noheader,nounits"}, read_only);
    if (res.rc != 0) {
        inv.notes.push_back("nvidia-smi không chạy được: " + trim(res.err.empty() ? res.out : res.err).substr(0, 200));
        return inv;
    }
    inv.gpus = parse_query(res.out);
    const auto listing = parse_list(shell.run({"nvidia-smi", "-L"}, read_only).out);
    for (auto& gpu : inv.gpus) {
        if (const auto it = listing.find(gpu.index); it != listing.end()) gpu.mig_devices = it->second;
        if (gpu.mig_enabled) {
            const Result lgip = shell.run({"nvidia-smi", "mig", "-i", std::to_string(gpu.index), "-lgip"}, read_only);
            const auto profiles = parse_lgip(lgip.out);
            if (const auto it = profiles.find(gpu.index); it != profiles.end()) gpu.profiles = it->second;
            if (gpu.profiles.empty()) {
                inv.notes.push_back("GPU " + std::to_string(gpu.index) + ": MIG đang bật nhưng không đọc được bảng profile");
            }
        }
    }
    return inv;
}

}  // namespace gpuctl

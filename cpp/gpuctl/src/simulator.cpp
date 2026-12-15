#include "simulator.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <map>
#include <set>
#include <stdexcept>

namespace fs = std::filesystem;

namespace gpuctl {
namespace {

struct ProfileRow {
    int id;
    const char* name;
    int slices;
    int sm;
    double mem_gib;
    int total;
};

// (ID, tên, lát tính toán, số SM, bộ nhớ GiB, số instance tối đa), gần đúng cho A100 80GB
const std::vector<ProfileRow> kA100_80GB = {
    {19, "1g.10gb", 1, 14, 9.75, 7}, {20, "1g.10gb+me", 1, 14, 9.75, 1}, {15, "1g.20gb", 1, 14, 19.62, 4},
    {14, "2g.20gb", 2, 28, 19.62, 3}, {9, "3g.40gb", 3, 42, 39.38, 2},    {5, "4g.40gb", 4, 56, 39.38, 1},
    {0, "7g.80gb", 7, 98, 79.25, 1},
};

struct Preset {
    const char* key;
    const char* name;
    int memory_mib;
    const std::vector<ProfileRow>* profiles;
    bool wsl;
};

const std::vector<Preset> kPresets = {
    {"a100-80gb", "NVIDIA A100-SXM4-80GB", 81920, &kA100_80GB, false},
    {"rtx4090", "NVIDIA GeForce RTX 4090", 24564, nullptr, false},
    {"laptop-wsl", "NVIDIA GeForce RTX 4060 Laptop GPU", 8188, nullptr, true},
};

const std::map<int, int> kCiProfile = {{1, 0}, {2, 1}, {3, 2}, {4, 3}, {7, 4}};
const std::set<std::string> kValueOpts = {"--cpus",    "--cpuset-cpus", "--memory",     "-p",         "--publish",
                                          "--user",    "-w",            "--workdir",    "--network",  "--shm-size",
                                          "--entrypoint", "--hostname", "--env",        "--volume"};

// SHA-1, chỉ để sinh UUID và ID container giả ổn định (cùng giá trị với bản Python), không dùng cho bảo mật.
std::string sha1_hex(const std::string& msg) {
    uint32_t h[5] = {0x67452301, 0xEFCDAB89, 0x98BADCFE, 0x10325476, 0xC3D2E1F0};
    std::string data = msg;
    const uint64_t bits = static_cast<uint64_t>(msg.size()) * 8;
    data += static_cast<char>(0x80);
    while (data.size() % 64 != 56) data += '\0';
    for (int i = 7; i >= 0; --i) data += static_cast<char>((bits >> (i * 8)) & 0xff);
    auto rol = [](uint32_t x, int n) { return (x << n) | (x >> (32 - n)); };
    for (size_t off = 0; off < data.size(); off += 64) {
        uint32_t w[80];
        for (int i = 0; i < 16; ++i) {
            w[i] = 0;
            for (int j = 0; j < 4; ++j) w[i] = (w[i] << 8) | static_cast<uint8_t>(data[off + 4 * i + j]);
        }
        for (int i = 16; i < 80; ++i) w[i] = rol(w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16], 1);
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4];
        for (int i = 0; i < 80; ++i) {
            uint32_t f, k;
            if (i < 20) f = (b & c) | (~b & d), k = 0x5A827999;
            else if (i < 40) f = b ^ c ^ d, k = 0x6ED9EBA1;
            else if (i < 60) f = (b & c) | (b & d) | (c & d), k = 0x8F1BBCDC;
            else f = b ^ c ^ d, k = 0xCA62C1D6;
            const uint32_t t = rol(a, 5) + f + e + k + w[i];
            e = d, d = c, c = rol(b, 30), b = a, a = t;
        }
        h[0] += a, h[1] += b, h[2] += c, h[3] += d, h[4] += e;
    }
    return strprintf("%08x%08x%08x%08x%08x", h[0], h[1], h[2], h[3], h[4]);
}

std::string make_uuid(const std::string& kind, const std::string& seed) {
    const std::string h = sha1_hex(seed);
    return kind + "-" + h.substr(0, 8) + "-" + h.substr(8, 4) + "-" + h.substr(12, 4) + "-" + h.substr(16, 4) + "-" +
           h.substr(20, 12);
}

const json* find_profile(const json& g, int pid) {
    if (!g["profiles"].is_array()) return nullptr;
    for (const auto& p : g["profiles"]) {
        if (p[0].get<int>() == pid) return &p;
    }
    return nullptr;
}

int mem_slices(const json& g, const json& prof) {
    double biggest = 0;
    for (const auto& p : g["profiles"]) biggest = std::max(biggest, p[4].get<double>());
    return std::max(1, static_cast<int>(std::lround(prof[4].get<double>() / (biggest / 8))));
}

int floor_div(int a, int b) { return a >= 0 ? a / b : -((-a + b - 1) / b); }

}  // namespace

std::vector<std::string> SimShell::presets() {
    std::vector<std::string> keys;
    for (const auto& p : kPresets) keys.push_back(p.key);
    return keys;
}

SimShell::SimShell(const std::string& preset, const fs::path& base_dir)
    : path_(base_dir / ".gpuctl" / "sim-machine.json") {
    echo = [](const std::string& line) { std::cout << line << std::endl; };
    if (fs::exists(path_)) {
        std::ifstream in(path_);
        json data = json::parse(in);
        if (data.value("preset", "") == preset) {
            m_ = data;
            return;
        }
    }
    std::vector<std::string> names, unknown;
    for (const auto& n : split(preset, ',')) {
        const std::string key = trim(n);
        if (key.empty()) continue;
        names.push_back(key);
        if (std::none_of(kPresets.begin(), kPresets.end(), [&](const Preset& p) { return key == p.key; })) unknown.push_back(key);
    }
    if (names.empty() || !unknown.empty()) {
        throw std::invalid_argument("máy giả lập không có: '" + (unknown.empty() ? preset : join(unknown, ", ")) + "'" +
                                    ". Chọn trong: " + join(presets(), ", ") + " (ghép bằng dấu phẩy)");
    }
    bool wsl = false;
    json gpus = json::array();
    for (size_t i = 0; i < names.size(); ++i) {
        const Preset& p = *std::find_if(kPresets.begin(), kPresets.end(), [&](const Preset& x) { return names[i] == x.key; });
        wsl = wsl || p.wsl;
        json profiles = nullptr;
        if (p.profiles) {
            profiles = json::array();
            for (const auto& r : *p.profiles) profiles.push_back({r.id, r.name, r.slices, r.sm, r.mem_gib, r.total});
        }
        gpus.push_back({{"index", static_cast<int>(i)},
                        {"uuid", make_uuid("GPU", preset + "|" + std::to_string(i))},
                        {"name", p.name},
                        {"memory_mib", p.memory_mib},
                        {"bus", strprintf("00000000:%02X:00.0", 0x17 + 0x10 * static_cast<int>(i))},
                        {"profiles", profiles},
                        {"mig_enabled", false},
                        {"instances", json::array()},
                        {"next_gi", 1}});
    }
    m_ = {{"preset", preset}, {"os", "Linux"}, {"wsl", wsl}, {"mps", !wsl}, {"root", true}, {"gpus", gpus},
          {"mps_daemons", json::object()}, {"containers", json::object()}, {"dirs", json::array()}};
}

void SimShell::save() const {
    fs::create_directories(path_.parent_path());
    std::ofstream out(path_);
    out << m_.dump(1) << "\n";
}

PlatformInfo SimShell::platform() {
    PlatformInfo info;
    info.os = m_["os"].get<std::string>();
    info.wsl = m_["wsl"].get<bool>();
    info.is_root = m_["root"].get<bool>();
    if (m_["mps"].get<bool>()) info.mps_control = "/usr/bin/nvidia-cuda-mps-control";
    return info;
}

void SimShell::makedirs(const std::string& path) {
    auto& dirs = m_["dirs"];
    if (std::find(dirs.begin(), dirs.end(), path) == dirs.end()) {
        dirs.push_back(path);
        save();
    }
}

bool SimShell::exists(const std::string& path) {
    const auto& dirs = m_["dirs"];
    if (std::find(dirs.begin(), dirs.end(), path) != dirs.end()) return true;
    if (!ends_with(path, "/control.log")) return false;
    const std::string dir = path.substr(0, path.size() - std::string("/control.log").size());
    for (const auto& kv : m_["mps_daemons"].items()) {
        if (kv.value()["log"] == dir) return true;
    }
    return false;
}

Result SimShell::execute(const std::vector<std::string>& argv, const RunOpts& opts) {
    const std::vector<std::string> args(argv.begin() + 1, argv.end());
    Result result;
    if (argv[0] == "nvidia-smi") result = smi(args);
    else if (argv[0] == "nvidia-cuda-mps-control") result = mps(args, opts.input, opts.env);
    else if (argv[0] == "docker") result = docker(args);
    else result = {127, "", "không tìm thấy lệnh " + argv[0]};
    if (opts.mutate) save();
    return result;
}

// ---------------------------------------------------------------- tiện ích
json& SimShell::gpu(int index) {
    for (auto& g : m_["gpus"]) {
        if (g["index"].get<int>() == index) return g;
    }
    throw std::out_of_range("máy giả không có GPU " + std::to_string(index));
}

int SimShell::free_count(const json& g, int pid) const {
    const json& prof = *find_profile(g, pid);
    int used_c = 0, used_m = 0, count = 0;
    for (const auto& inst : g["instances"]) {
        const json& p = *find_profile(g, inst["pid"].get<int>());
        used_c += p[2].get<int>();
        used_m += mem_slices(g, p);
        if (inst["pid"].get<int>() == pid) ++count;
    }
    const int by_total = prof[5].get<int>() - count;
    const int by_compute = floor_div(7 - used_c, prof[2].get<int>());
    const int by_mem = floor_div(8 - used_m, mem_slices(g, prof));
    return std::max(0, std::min({by_total, by_compute, by_mem}));
}

std::vector<std::string> SimShell::users_of(const std::string& uuid) const {
    std::vector<std::string> users;
    for (const auto& kv : m_["containers"].items()) {
        if (kv.value()["device"] == uuid) users.push_back(kv.key());
    }
    for (const auto& kv : m_["mps_daemons"].items()) {
        if (kv.value()["uuid"] == uuid) users.push_back("MPS " + kv.key());
    }
    return users;
}

std::optional<std::string> SimShell::device_problem(const std::string& uuid) const {
    for (const auto& g : m_["gpus"]) {
        if (g["uuid"] == uuid) {
            if (!g["mig_enabled"].get<bool>()) return std::nullopt;
            return "GPU " + std::to_string(g["index"].get<int>()) + " đang bật MIG, phải giao một instance MIG chứ không phải cả GPU";
        }
        for (const auto& inst : g["instances"]) {
            if (inst["uuid"] == uuid) return std::nullopt;
        }
    }
    return "không có thiết bị " + uuid;
}

// ---------------------------------------------------------------- nvidia-smi
Result SimShell::smi(std::vector<std::string> args) {
    std::optional<int> index;
    if (args.size() >= 2 && args[0] == "-i") {
        index = std::stoi(args[1]);
        args.erase(args.begin(), args.begin() + 2);
    }
    if (!args.empty() && starts_with(args[0], "--query-gpu=")) {
        const auto fields = split(args[0].substr(std::string("--query-gpu=").size()), ',');
        std::vector<std::string> rows;
        for (const auto& g : m_["gpus"]) {
            if (index && g["index"].get<int>() != *index) continue;
            std::vector<std::string> values;
            for (const auto& f : fields) values.push_back(field(g, f));
            rows.push_back(join(values, ", "));
        }
        return {0, join(rows, "\n") + "\n", ""};
    }
    if (args == std::vector<std::string>{"-L"}) return {0, listing(), ""};
    if (!args.empty() && args[0] == "-mig" && index && args.size() == 2) return set_mig(gpu(*index), args[1] == "1");
    if (!args.empty() && args[0] == "mig") return mig(std::vector<std::string>(args.begin() + 1, args.end()));
    return {2, "", "mô phỏng chưa hỗ trợ: nvidia-smi " + join(args, " ")};
}

std::string SimShell::field(const json& g, const std::string& name) const {
    if (name == "index") return std::to_string(g["index"].get<int>());
    if (name == "uuid") return g["uuid"].get<std::string>();
    if (name == "name") return g["name"].get<std::string>();
    if (name == "memory.total") return std::to_string(g["memory_mib"].get<int>());
    if (name == "memory.used") {
        std::set<std::string> ids = {g["uuid"].get<std::string>()};
        for (const auto& inst : g["instances"]) ids.insert(inst["uuid"].get<std::string>());
        long used = 0;
        for (const auto& kv : m_["containers"].items()) {
            const json& c = kv.value();
            if (!c["device"].is_string() || !ids.count(c["device"].get<std::string>())) continue;
            used += c["env"].contains("GPUCTL_MEMORY_MIB") ? std::stol(c["env"]["GPUCTL_MEMORY_MIB"].get<std::string>()) : 1024;
        }
        return std::to_string(used);
    }
    if (name == "mig.mode.current" || name == "mig.mode.pending") {
        if (g["profiles"].is_null()) return "[N/A]";
        return g["mig_enabled"].get<bool>() ? "Enabled" : "Disabled";
    }
    return "[N/A]";
}

std::string SimShell::listing() const {
    std::string out;
    for (const auto& g : m_["gpus"]) {
        out += "GPU " + std::to_string(g["index"].get<int>()) + ": " + g["name"].get<std::string>() + " (UUID: " +
               g["uuid"].get<std::string>() + ")\n";
        std::vector<json> insts(g["instances"].begin(), g["instances"].end());
        std::stable_sort(insts.begin(), insts.end(), [](const json& a, const json& b) { return a["gi"].get<int>() < b["gi"].get<int>(); });
        for (size_t k = 0; k < insts.size(); ++k) {
            out += strprintf("  MIG %-13s Device %2zu: (UUID: %s)\n", insts[k]["name"].get<std::string>().c_str(), k,
                             insts[k]["uuid"].get<std::string>().c_str());
        }
    }
    return out;
}

Result SimShell::set_mig(json& g, bool on) {
    const std::string bus = g["bus"].get<std::string>();
    if (g["profiles"].is_null()) {
        return {3, "", std::string("Unable to ") + (on ? "enable" : "disable") + " MIG Mode for GPU " + bus + ": Not Supported"};
    }
    if (on) {
        if (!users_of(g["uuid"].get<std::string>()).empty()) {
            return {0, "Warning: MIG mode is in pending enable state for GPU " + bus + ":In use by another client\n" + bus +
                           " is currently being used by one or more other processes (e.g. CUDA application or a monitoring "
                           "application such as another instance of nvidia-smi).\nAll done.\n", ""};
        }
        g["mig_enabled"] = true;
        return {0, "Enabled MIG Mode for GPU " + bus + "\nAll done.\n", ""};
    }
    if (!g["instances"].empty()) return {1, "", "Unable to disable MIG Mode for GPU " + bus + ": In use by another client"};
    g["mig_enabled"] = false;
    return {0, "Disabled MIG Mode for GPU " + bus + "\nAll done.\n", ""};
}

Result SimShell::mig(std::vector<std::string> args) {
    if (args.size() < 2 || args[0] != "-i") return {2, "", "mô phỏng cần -i <GPU>"};
    json& g = gpu(std::stoi(args[1]));
    args.erase(args.begin(), args.begin() + 2);
    if (!g["mig_enabled"].get<bool>()) return {6, "No MIG-enabled devices found.\n", ""};
    if (args == std::vector<std::string>{"-lgip"}) return {0, lgip(g), ""};
    if (args.size() == 3 && args[0] == "-cgi" && args[2] == "-C") return create(g, std::stoi(args[1]));
    if (args.size() == 5 && args[0] == "-gi" && args[2] == "-ci" && args[4] == "-dci") {
        return destroy_ci(g, std::stoi(args[1]), std::stoi(args[3]));
    }
    if (args.size() == 3 && args[0] == "-gi" && args[2] == "-dgi") return destroy_gi(g, std::stoi(args[1]));
    return {2, "", "mô phỏng chưa hỗ trợ: nvidia-smi mig " + join(args, " ")};
}

std::string SimShell::lgip(const json& g) const {
    const std::string bar = "+" + std::string(77, '-') + "+";
    std::string out = bar + "\n"
                      "| GPU instance profiles:                                                      |\n"
                      "| GPU   Name             ID    Instances   Memory     P2P    SM    DEC   ENC  |\n"
                      "|                              Free/Total   GiB              CE    JPEG  OFA  |\n"
                      "|" + std::string(77, '=') + "|\n";
    for (const auto& p : g["profiles"]) {
        out += strprintf("|   %d  MIG %-13s %3d     %d/%-8d %-10.2f No     %-5d 0     0   |\n", g["index"].get<int>(),
                         p[1].get<std::string>().c_str(), p[0].get<int>(), free_count(g, p[0].get<int>()), p[5].get<int>(),
                         p[4].get<double>(), p[3].get<int>());
        out += "|" + std::string(61, ' ') + strprintf("%-6d0     0   |\n", p[2].get<int>());
        out += bar + "\n";
    }
    return out;
}

Result SimShell::create(json& g, int pid) {
    const json* prof = find_profile(g, pid);
    const int idx = g["index"].get<int>();
    if (!prof) return {2, "", "Invalid GPU instance profile ID " + std::to_string(pid)};
    if (free_count(g, pid) < 1) {
        return {1, "", strprintf("Unable to create a GPU instance on GPU %2d using profile %d: Insufficient Resources", idx, pid)};
    }
    const int gi = g["next_gi"].get<int>();
    g["next_gi"] = gi + 1;
    const std::string name = (*prof)[1].get<std::string>();
    const std::string uuid = make_uuid("MIG", m_["preset"].get<std::string>() + "|" + std::to_string(idx) + "|" + std::to_string(gi) +
                                                  "|" + std::to_string(m_["dirs"].size()) + "|" + std::to_string(g["instances"].size()));
    g["instances"].push_back({{"gi", gi}, {"ci", 0}, {"ci_alive", true}, {"pid", pid}, {"name", name}, {"uuid", uuid}});
    const int ci_profile = kCiProfile.count((*prof)[2].get<int>()) ? kCiProfile.at((*prof)[2].get<int>()) : 0;
    return {0,
            strprintf("Successfully created GPU instance ID %2d on GPU %2d using profile MIG %s (ID %2d)\n", gi, idx, name.c_str(), pid) +
                strprintf("Successfully created compute instance ID  0 on GPU %2d GPU instance ID %2d using profile MIG %s (ID %2d)\n",
                          idx, gi, name.c_str(), ci_profile),
            ""};
}

Result SimShell::destroy_ci(json& g, int gi, int ci) {
    const int idx = g["index"].get<int>();
    for (auto& inst : g["instances"]) {
        if (inst["gi"].get<int>() != gi || inst["ci"].get<int>() != ci || !inst["ci_alive"].get<bool>()) continue;
        const auto busy = users_of(inst["uuid"].get<std::string>());
        if (!busy.empty()) {
            return {1, "", strprintf("Unable to destroy compute instance ID %2d from GPU %2d GPU instance ID %2d: In use by another client (",
                                     ci, idx, gi) + join(busy, ", ") + ")"};
        }
        inst["ci_alive"] = false;
        return {0, strprintf("Successfully destroyed compute instance ID %2d from GPU %2d GPU instance ID %2d\n", ci, idx, gi), ""};
    }
    return {1, "", strprintf("Unable to destroy compute instance ID %2d from GPU %2d GPU instance ID %2d: Not Found", ci, idx, gi)};
}

Result SimShell::destroy_gi(json& g, int gi) {
    const int idx = g["index"].get<int>();
    auto& insts = g["instances"];
    for (auto it = insts.begin(); it != insts.end(); ++it) {
        if ((*it)["gi"].get<int>() != gi) continue;
        if ((*it)["ci_alive"].get<bool>()) {
            return {1, "", strprintf("Unable to destroy GPU instance ID %2d from GPU %2d: In use by another client", gi, idx)};
        }
        insts.erase(it);
        return {0, strprintf("Successfully destroyed GPU instance ID %2d from GPU %2d\n", gi, idx), ""};
    }
    return {1, "", strprintf("Unable to destroy GPU instance ID %2d from GPU %2d: Not Found", gi, idx)};
}

// ---------------------------------------------------------------- MPS
Result SimShell::mps(const std::vector<std::string>& args, const std::string& input, const Env& env) {
    if (!m_["mps"].get<bool>()) return {127, "", "không tìm thấy lệnh nvidia-cuda-mps-control"};
    const std::string* pipe_env = env_get(env, "CUDA_MPS_PIPE_DIRECTORY");
    const std::string pipe = pipe_env ? *pipe_env : "/tmp/nvidia-mps";
    auto& daemons = m_["mps_daemons"];
    if (args == std::vector<std::string>{"-d"}) {
        if (daemons.contains(pipe)) return {1, "", "An instance of this daemon is already running"};
        const std::string* visible = env_get(env, "CUDA_VISIBLE_DEVICES");
        const std::string uuid = visible ? *visible : "";
        if (const auto problem = device_problem(uuid)) return {1, "", "MPS: " + *problem};
        const std::string* log = env_get(env, "CUDA_MPS_LOG_DIRECTORY");
        daemons[pipe] = {{"uuid", uuid}, {"log", log ? *log : "/var/log/nvidia-mps"}};
        return {0, "", ""};
    }
    if (args.empty() && trim(input) == "quit") {
        if (!daemons.contains(pipe)) return {1, "", "Cannot find MPS control daemon process (pipe " + pipe + ")"};
        daemons.erase(pipe);
        return {0, "", ""};
    }
    return {2, "", "mô phỏng chưa hỗ trợ: nvidia-cuda-mps-control " + join(args, " ")};
}

// ---------------------------------------------------------------- docker
Result SimShell::docker(const std::vector<std::string>& args) {
    auto& containers = m_["containers"];
    if (!args.empty() && args[0] == "run") return docker_run(std::vector<std::string>(args.begin() + 1, args.end()));
    if (args.size() == 3 && args[0] == "rm" && args[1] == "-f") {
        if (!containers.contains(args[2])) return {1, "", "Error response from daemon: No such container: " + args[2]};
        containers.erase(args[2]);
        return {0, args[2] + "\n", ""};
    }
    if (args.size() >= 2 && args[0] == "ps" && args[1] == "-a") {
        std::optional<std::string> want;
        for (const auto& a : args) {
            if (starts_with(a, "label=")) want = a.substr(6);
        }
        std::string out;
        for (const auto& kv : containers.items()) {
            const json& labels = kv.value()["labels"];
            const std::string project = labels.value("gpuctl.project", "");
            if (want && *want != "gpuctl.project=" + project) continue;
            out += labels.value("gpuctl.service", "") + "\tUp (mô phỏng)\n";
        }
        return {0, out, ""};
    }
    return {2, "", "mô phỏng chưa hỗ trợ: docker " + join(args, " ")};
}

Result SimShell::docker_run(const std::vector<std::string>& args) {
    std::string name, device;
    json labels = json::object(), env = json::object();
    std::vector<std::string> volumes;
    bool ipc_host = false;
    for (size_t i = 0; i < args.size();) {
        const std::string& a = args[i];
        const std::string next = i + 1 < args.size() ? args[i + 1] : "";
        auto kv = [&](const std::string& text) {
            const auto eq = text.find('=');
            return std::make_pair(text.substr(0, eq), eq == std::string::npos ? "" : text.substr(eq + 1));
        };
        if (a == "--name") name = next;
        else if (a == "--label") labels[kv(next).first] = kv(next).second;
        else if (a == "-e") env[kv(next).first] = kv(next).second;
        else if (a == "-v") volumes.push_back(next);
        else if (a == "--gpus") device = next.find('=') == std::string::npos ? next : next.substr(next.find('=') + 1);
        else if (a == "--ipc=host") ipc_host = true;
        else if (kValueOpts.count(a)) {}  // --cpus, --memory, -p, ...: bỏ qua cả giá trị đi kèm
        else if (starts_with(a, "-")) {   // cờ không có giá trị, như -d hay --rm
            ++i;
            continue;
        } else {
            break;  // tới tên image
        }
        i += a == "--ipc=host" ? 1 : 2;
    }
    auto& containers = m_["containers"];
    if (containers.contains(name)) {
        return {125, "", "docker: Error response from daemon: Conflict. The container name \"/" + name + "\" is already in use."};
    }
    if (!device.empty() && device != "all") {
        if (const auto problem = device_problem(device)) return {125, "", "docker: " + *problem + " (mô phỏng)"};
    }
    if (env.contains("CUDA_MPS_PIPE_DIRECTORY")) {
        const std::string pipe = env["CUDA_MPS_PIPE_DIRECTORY"].get<std::string>();
        const auto& daemons = m_["mps_daemons"];
        const bool mounted = std::any_of(volumes.begin(), volumes.end(), [&](const std::string& v) { return split(v, ':')[0] == pipe; });
        if (!daemons.contains(pipe) || daemons[pipe]["uuid"] != device || !mounted || !ipc_host) {
            return {125, "", "docker: client MPS không nối được daemon: cần daemon cho đúng thiết bị, mount thư mục pipe và "
                             "--ipc=host (mô phỏng)"};
        }
    }
    // Cùng chuỗi băm với bản Python: tên + số thư mục + repr của danh sách tên container đã sắp xếp.
    std::vector<std::string> existing;
    for (const auto& kv : containers.items()) existing.push_back(kv.key());
    std::sort(existing.begin(), existing.end());
    for (auto& n : existing) n = "'" + n + "'";
    const std::string id = sha1_hex(name + std::to_string(m_["dirs"].size()) + "[" + join(existing, ", ") + "]");
    containers[name] = {{"id", id}, {"labels", labels}, {"env", env}, {"device", device.empty() ? json(nullptr) : json(device)}};
    return {0, id + "\n", ""};
}

}  // namespace gpuctl

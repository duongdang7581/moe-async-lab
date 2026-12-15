// Kiểm thử gpuctl không cần GPU: bộ đọc, bộ lập kế hoạch, và trọn luồng up/status/down trên máy giả.
// Cùng 17 trường hợp với tests/test_gpuctl.py của bản Python.
//
// Chạy: ./build/gpuctl_tests            (hoặc: ctest --test-dir build)
//       ./build/gpuctl_tests planner    (chỉ chạy các test có chữ "planner" trong tên)
#include <stdlib.h>
#include <unistd.h>

#include <cmath>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "cli.hpp"
#include "discover.hpp"
#include "executor.hpp"
#include "planner.hpp"
#include "simulator.hpp"
#include "spec.hpp"
#include "state.hpp"
#include "units.hpp"

#ifndef GPUCTL_EXAMPLES_DIR
#error "cần định nghĩa GPUCTL_EXAMPLES_DIR (CMakeLists.txt đã làm việc này)"
#endif

namespace fs = std::filesystem;
using namespace gpuctl;

// ------------------------------------------------------------------ bộ kiểm thử tối giản
namespace {

int g_failures = 0;

struct TestCase {
    std::string name;
    std::function<void()> fn;
};

std::vector<TestCase>& registry() {
    static std::vector<TestCase> tests;
    return tests;
}

struct Register {
    Register(const char* name, std::function<void()> fn) { registry().push_back({name, std::move(fn)}); }
};

template <typename T>
auto show(const T& v, int) -> decltype(std::declval<std::ostream&>() << v, std::string()) {
    std::ostringstream out;
    out << v;
    return out.str();
}
template <typename T>
std::string show(const T&, long) {
    return "?";
}

void fail(const char* file, int line, const std::string& what) {
    ++g_failures;
    std::cerr << "    " << file << ":" << line << ": " << what << "\n";
}

}  // namespace

#define TEST(name)                                       \
    static void name();                                  \
    static const Register register_##name(#name, name); \
    static void name()

#define CHECK(cond)                                                    \
    do {                                                               \
        if (!(cond)) fail(__FILE__, __LINE__, "CHECK(" #cond ") sai"); \
    } while (0)

#define CHECK_EQ(a, b)                                                                                      \
    do {                                                                                                    \
        const auto& va_ = (a);                                                                              \
        const auto& vb_ = (b);                                                                              \
        if (!(va_ == vb_)) {                                                                                \
            fail(__FILE__, __LINE__, "CHECK_EQ(" #a ", " #b "): " + show(va_, 0) + " != " + show(vb_, 0)); \
        }                                                                                                   \
    } while (0)

#define CHECK_NEAR(a, b)                                                                              \
    do {                                                                                              \
        const double va_ = (a), vb_ = (b);                                                            \
        if (std::fabs(va_ - vb_) > 1e-7) {                                                            \
            fail(__FILE__, __LINE__, "CHECK_NEAR(" #a ", " #b "): " + show(va_, 0) + " != " + show(vb_, 0)); \
        }                                                                                             \
    } while (0)

#define CHECK_THROWS(expr, type)                                                     \
    do {                                                                             \
        bool thrown_ = false;                                                        \
        try {                                                                        \
            (void)(expr);                                                            \
        } catch (const type&) {                                                      \
            thrown_ = true;                                                          \
        } catch (...) {                                                              \
        }                                                                            \
        if (!thrown_) fail(__FILE__, __LINE__, "CHECK_THROWS(" #expr ", " #type ")"); \
    } while (0)

// ------------------------------------------------------------------ dữ liệu mẫu
namespace {

const fs::path kExamples = GPUCTL_EXAMPLES_DIR;

// Mẫu đầu ra theo tài liệu MIG của NVIDIA (A100 40GB)
const char* const kLgipSample = R"(+-----------------------------------------------------------------------------+
| GPU instance profiles:                                                      |
| GPU   Name             ID    Instances   Memory     P2P    SM    DEC   ENC  |
|                              Free/Total   GiB              CE    JPEG  OFA  |
|=============================================================================|
|   0  MIG 1g.5gb        19     7/7        4.75       No     14     0     0   |
|                                                             1     0     0   |
+-----------------------------------------------------------------------------+
|   0  MIG 1g.5gb+me     20     1/1        4.75       No     14     1     0   |
|                                                             1     1     1   |
+-----------------------------------------------------------------------------+
|   0  MIG 2g.10gb       14     3/3        9.75       No     28     1     0   |
|                                                             2     0     0   |
+-----------------------------------------------------------------------------+
|   0  MIG 3g.20gb        9     2/2        19.62      No     42     2     0   |
|                                                             3     0     0   |
+-----------------------------------------------------------------------------+
|   0  MIG 4g.20gb        5     1/1        19.62      No     56     2     0   |
|                                                             4     0     0   |
+-----------------------------------------------------------------------------+
|   0  MIG 7g.40gb        0     1/1        39.50      No     98     5     0   |
|                                                             7     1     1   |
+-----------------------------------------------------------------------------+
)";

const char* const kListSample = R"(GPU 0: NVIDIA H100 80GB HBM3 (UUID: GPU-c08d91cb-e324-655c-71ba-7570956445bc)
  MIG 1c.3g.40gb  Device  0: (UUID: MIG-c788539f-c1ea-5a36-8b4d-9b07d024b1bb)
  MIG 1c.3g.40gb  Device  1: (UUID: MIG-405bbda1-6b05-535f-9702-f95e8cd170ce)
GPU 1: A100-SXM4-40GB (UUID: GPU-5d5ba0d6-d33d-2b2c-524d-9e3d8d2b8a77)
    MIG 1g.5gb      Device  0: (UUID: MIG-c6d4f1ef-42e4-5de3-91c7-45d71c87eb3f)
GPU 2: NVIDIA L4 (UUID: GPU-3a23c669-1f69-c64e-cf85-44e9b07e7a2a)
)";

const char* const kCgiSample =
    "Successfully created GPU instance ID  2 on GPU  0 using profile MIG 3g.20gb (ID  9)\n"
    "Successfully created compute instance ID  0 on GPU  0 GPU instance ID  2 using profile MIG 3g.20gb (ID  2)\n";

const char* const kQuerySample =
    "0, GPU-aaa, NVIDIA A100-SXM4-80GB, 81920, Enabled, Enabled\n"
    "1, GPU-bbb, NVIDIA GeForce RTX 4090, 24564, [N/A], [N/A]\n";

constexpr int64_t kGiB = int64_t{1} << 30;
constexpr int64_t kMiB = int64_t{1} << 20;

// Thư mục tạm, tự xóa khi ra khỏi phạm vi.
struct TempDir {
    fs::path path;
    TempDir() {
        std::string tmpl = (fs::temp_directory_path() / "gpuctl-test-XXXXXX").string();
        if (!mkdtemp(tmpl.data())) throw std::runtime_error("không tạo được thư mục tạm");
        path = tmpl;
    }
    ~TempDir() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

void silence(Shell& shell) {
    shell.echo = [](const std::string&) {};
}

Inventory sim_inventory(const std::string& preset, const fs::path& dir, const std::vector<int>& enable_mig = {}) {
    SimShell shell(preset, dir);
    silence(shell);
    RunOpts mutate;
    mutate.mutate = true;
    for (int index : enable_mig) shell.run({"nvidia-smi", "-i", std::to_string(index), "-mig", "1"}, mutate);
    return discover(shell);
}

// services_yaml là mapping YAML (dạng flow cho gọn), ví dụ "{a: {image: x, gpu: {isolation: hard}}}"
Spec spec_of(const std::string& services_yaml, const std::string& opts_yaml = "{}") {
    return parse_spec_text("name: t\nx-gpuctl: " + opts_yaml + "\nservices: " + services_yaml + "\n", ".");
}

const Assignment& assignment(const Plan& plan, const std::string& service) {
    const Assignment* a = plan.find(service);
    if (!a) throw std::runtime_error("kế hoạch không có dịch vụ " + service);
    return *a;
}

bool any_contains(const std::vector<std::string>& items, const std::string& part) {
    for (const auto& s : items) {
        if (s.find(part) != std::string::npos) return true;
    }
    return false;
}

// Chạy CLI như người dùng gõ, gom stdout và stderr lại.
struct CliRun {
    int code;
    std::string out;
};

CliRun quiet(const std::vector<std::string>& args) {
    std::ostringstream out, err;
    auto* old_out = std::cout.rdbuf(out.rdbuf());
    auto* old_err = std::cerr.rdbuf(err.rdbuf());
    int code = -1;
    try {
        code = run_cli(args);
    } catch (...) {
        std::cout.rdbuf(old_out);
        std::cerr.rdbuf(old_err);
        throw;
    }
    std::cout.rdbuf(old_out);
    std::cerr.rdbuf(old_err);
    return {code, out.str() + err.str()};
}

std::vector<std::string> concat(std::vector<std::string> a, const std::vector<std::string>& b) {
    a.insert(a.end(), b.begin(), b.end());
    return a;
}

json read_json(const fs::path& path) {
    std::ifstream in(path);
    return json::parse(in);
}

struct EndToEnd {
    TempDir tmp;
    std::string write(const std::string& name, const std::string& src) {
        const fs::path path = tmp.path / name;
        fs::copy_file(kExamples / src, path, fs::copy_options::overwrite_existing);
        return path.string();
    }
    json machine() const { return read_json(tmp.path / ".gpuctl/sim-machine.json"); }
};

}  // namespace

// ------------------------------------------------------------------ đơn vị
TEST(units_memory) {
    CHECK_EQ(parse_memory("8GiB"), 8 * kGiB);
    CHECK_EQ(parse_memory("512m"), 512 * kMiB);
    CHECK_EQ(parse_memory("1024"), 1024);
    for (const char* bad : {"abc", "0", "-1g", "5 parsecs"}) CHECK_THROWS(parse_memory(bad), std::invalid_argument);
}

TEST(units_fraction) {
    CHECK_NEAR(parse_fraction("30%"), 0.3);
    CHECK_NEAR(parse_fraction("30"), 0.3);
    CHECK_NEAR(parse_fraction("0.3"), 0.3);
    CHECK_EQ(parse_fraction("1"), 1.0);
    for (const char* bad : {"0", "150%", "x"}) CHECK_THROWS(parse_fraction(bad), std::invalid_argument);
}

// ------------------------------------------------------------------ bộ đọc đầu ra nvidia-smi
TEST(parser_lgip) {
    const auto all = parse_lgip(kLgipSample);
    const auto& profiles = all.at(0);
    std::vector<std::string> names;
    for (const auto& p : profiles) names.push_back(p.name);
    CHECK(names == (std::vector<std::string>{"1g.5gb", "1g.5gb+me", "2g.10gb", "3g.20gb", "4g.20gb", "7g.40gb"}));
    const auto& p = profiles.at(3);
    CHECK_EQ(p.id, 9);
    CHECK_EQ(p.slices, 3);
    CHECK_EQ(p.sm_count, 42);
    CHECK_EQ(p.free, 2);
    CHECK_EQ(p.total, 2);
    CHECK_NEAR(static_cast<double>(p.memory) / kGiB, 19.62);
}

TEST(parser_list) {
    const auto devices = parse_list(kListSample);
    CHECK_EQ(devices.at(0).size(), size_t{2});
    CHECK_EQ(devices.at(0).at(0).name, std::string("1c.3g.40gb"));
    CHECK_EQ(devices.at(0).at(1).name, std::string("1c.3g.40gb"));
    CHECK_EQ(devices.at(1).at(0).uuid, std::string("MIG-c6d4f1ef-42e4-5de3-91c7-45d71c87eb3f"));
    CHECK(devices.at(2).empty());
}

TEST(parser_query_and_create_output) {
    const auto gpus = parse_query(kQuerySample);
    CHECK_EQ(gpus.size(), size_t{2});
    CHECK(gpus.at(0).mig_capable && gpus.at(0).mig_enabled);
    CHECK(!gpus.at(1).mig_capable);
    CHECK_EQ(gpus.at(1).memory, 24564 * kMiB);
    CHECK(parse_created_gi(kCgiSample) == std::optional<int>(2));
    CHECK(parse_created_ci(kCgiSample) == std::optional<int>(0));
}

// ------------------------------------------------------------------ file khai báo
TEST(spec_errors) {
    CHECK_THROWS(spec_of("{a: {image: x, gpu: {isolation: medium}}}"), SpecError);
    CHECK_THROWS(spec_of("{a: {image: x, gpu: {sm: 200%}}}"), SpecError);
    CHECK_THROWS(spec_of("{a: {gpu: {}}}"), SpecError);
}

TEST(spec_examples_load) {
    int count = 0;
    for (const auto& entry : fs::directory_iterator(kExamples)) {
        if (entry.path().extension() != ".yml") continue;
        ++count;
        const Spec spec = load_spec(entry.path());
        if (spec.services.empty()) fail(__FILE__, __LINE__, entry.path().filename().string() + " không có dịch vụ");
    }
    CHECK(count >= 3);
}

// ------------------------------------------------------------------ lập kế hoạch
TEST(planner_mixed_machine) {
    TempDir tmp;
    const Inventory inv = sim_inventory("a100-80gb,rtx4090", tmp.path, {0});
    const Plan plan = make_plan(load_spec(kExamples / "mixed-a100-4090.yml"), inv);
    CHECK(plan.errors.empty());
    const auto& train = assignment(plan, "train");
    CHECK_EQ(train.mode, std::string("mig"));
    CHECK(plan.slot(train.slot).profile_name == std::optional<std::string>("3g.40gb"));
    const auto& big = assignment(plan, "infer-big");
    CHECK_EQ(big.mode, std::string("mps"));
    CHECK_EQ(big.slot, std::string("gpu1"));
    CHECK(big.sm_percent == std::optional<int>(60));
    CHECK(assignment(plan, "infer-small").mem_limit_mib == std::optional<int64_t>(8192));
    CHECK_EQ(assignment(plan, "notebook").mode, std::string("timeslice"));
    CHECK(plan.find("monitor") == nullptr);
}

TEST(planner_mig_disabled_is_deferred) {
    TempDir tmp;
    const Inventory inv = sim_inventory("a100-80gb", tmp.path);
    const Plan plan = make_plan(spec_of("{a: {image: x, gpu: {isolation: hard}}}"), inv);
    CHECK(plan.deferred);
    CHECK(plan.enable_mig == std::vector<int>{0});
}

// Bốn worker 25% trên A100 bật MIG phải vào một instance đủ 100%, không chen nhau trong 2g.
TEST(planner_pool_counts_total_demand) {
    TempDir tmp;
    const Inventory inv = sim_inventory("a100-80gb", tmp.path, {0});
    const std::string worker = "{image: x, gpu: {sm: 25%, memory: 4GiB, isolation: soft}}";
    const Plan plan = make_plan(spec_of("{w0: " + worker + ", w1: " + worker + ", w2: " + worker + ", w3: " + worker + "}"), inv);
    CHECK(plan.errors.empty());
    std::set<std::string> slots;
    std::set<int> percents;
    for (const auto& a : plan.assignments) {
        slots.insert(a.slot);
        percents.insert(a.sm_percent.value_or(-1));
    }
    CHECK_EQ(slots.size(), size_t{1});
    CHECK(plan.slot(*slots.begin()).profile_name == std::optional<std::string>("7g.80gb"));
    CHECK(percents == std::set<int>{25});
    CHECK(!any_contains(plan.warnings, "vượt"));
}

TEST(planner_laptop_falls_back_to_timeslice) {
    TempDir tmp;
    const Inventory inv = sim_inventory("laptop-wsl", tmp.path);
    const Spec spec = load_spec(kExamples / "laptop.yml");
    const Plan plan = make_plan(spec, inv);
    CHECK(plan.errors.empty());
    std::set<std::string> modes;
    for (const auto& a : plan.assignments) modes.insert(a.mode);
    CHECK(modes == std::set<std::string>{"timeslice"});
    CHECK(any_contains(plan.warnings, "MPS"));
    for (const auto& cmd : preview_commands(spec, plan)) CHECK(cmd.find("--gpus all") != std::string::npos);  // WSL
}

TEST(planner_hard_without_mig_takes_whole_gpu_or_fails) {
    TempDir tmp;
    const Inventory inv = sim_inventory("laptop-wsl", tmp.path);
    const std::string hard = "{image: x, gpu: {isolation: hard}}";
    Plan plan = make_plan(spec_of("{a: " + hard + "}"), inv);
    CHECK_EQ(assignment(plan, "a").mode, std::string("gpu"));
    plan = make_plan(spec_of("{a: " + hard + ", b: " + hard + "}"), inv);
    CHECK_EQ(plan.errors.size(), size_t{1});
    plan = make_plan(spec_of("{a: " + hard + ", b: " + hard + "}", "{allow_degrade: true}"), inv);
    CHECK(any_contains(plan.warnings, "hạ xuống soft"));
    CHECK_EQ(plan.errors.size(), size_t{1});  // b được hạ cấp, nhưng GPU duy nhất đã bị a giữ riêng
    CHECK(!plan.errors.empty() && plan.errors[0].rfind("b:", 0) == 0);
}

TEST(planner_too_much_memory) {
    TempDir tmp;
    const Inventory inv = sim_inventory("rtx4090", tmp.path);
    const Plan plan = make_plan(spec_of("{a: {image: x, gpu: {memory: 40GiB}}}"), inv);
    CHECK(!plan.errors.empty());
}

TEST(planner_mps_client_args) {
    TempDir tmp;
    const Inventory inv = sim_inventory("rtx4090", tmp.path);
    const Spec spec = spec_of("{a: {image: img, environment: {CUDA_VISIBLE_DEVICES: '0'}, gpu: {sm: 30%, memory: 2GiB}}}");
    const Plan plan = make_plan(spec, inv);
    const auto args = docker_run_args("t", spec.service("a"), plan.find("a"), inv.gpus.at(0).uuid, "/p", false);
    const std::string joined = join(args, " ");
    for (const char* part : {"--ipc=host", "-v /p:/p", "CUDA_MPS_PIPE_DIRECTORY=/p", "CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=30",
                             "CUDA_MPS_PINNED_DEVICE_MEM_LIMIT=0=2048MB"}) {
        if (joined.find(part) == std::string::npos) fail(__FILE__, __LINE__, std::string("thiếu '") + part + "' trong: " + joined);
    }
    CHECK(joined.find("CUDA_VISIBLE_DEVICES") == std::string::npos);
}

// ------------------------------------------------------------------ trọn luồng trên máy giả
TEST(e2e_up_status_down) {
    EndToEnd t;
    const std::string f = t.write("stack.yml", "mixed-a100-4090.yml");
    const std::vector<std::string> sim = {"--simulate", "a100-80gb,rtx4090"};
    auto r = quiet(concat(sim, {"up", "-f", f}));  // thiếu --enable-mig
    CHECK_EQ(r.code, 2);
    r = quiet(concat(sim, {"up", "-f", f, "--enable-mig", "--yes"}));
    CHECK_EQ(r.code, 0);
    if (r.code != 0) std::cerr << r.out;
    json m = t.machine();
    CHECK_EQ(m["containers"].size(), size_t{5});
    CHECK_EQ(m["mps_daemons"].size(), size_t{1});
    CHECK_EQ(m["gpus"][0]["instances"].size(), size_t{1});
    r = quiet(concat(sim, {"up", "-f", f, "--yes"}));  // dựng lần hai phải bị chặn
    CHECK_EQ(r.code, 1);
    r = quiet(concat(sim, {"status", "-f", f}));
    CHECK_EQ(r.code, 0);
    CHECK(t.machine().dump().find("3g.40gb") != std::string::npos);
    r = quiet(concat(sim, {"down", "-f", f}));
    CHECK_EQ(r.code, 0);
    m = t.machine();
    CHECK(m["containers"].empty() && m["mps_daemons"].empty());
    CHECK(m["gpus"][0]["instances"].empty());
    CHECK(m["gpus"][0]["mig_enabled"] == false);
    CHECK(!fs::exists(t.tmp.path / ".gpuctl/mixed.json"));
}

TEST(e2e_laptop_up_down) {
    EndToEnd t;
    const std::string f = t.write("stack.yml", "laptop.yml");
    const std::vector<std::string> sim = {"--simulate", "laptop-wsl"};
    auto r = quiet(concat(sim, {"up", "-f", f, "--yes"}));
    CHECK_EQ(r.code, 0);
    std::set<std::string> devices;
    const json m = t.machine();  // giữ json trong biến: vòng for trên t.machine()[...] sẽ trỏ vào đối tượng đã hủy
    for (const auto& kv : m["containers"].items()) devices.insert(kv.value()["device"].get<std::string>());
    CHECK(devices == std::set<std::string>{"all"});
    r = quiet(concat(sim, {"down", "-f", f}));
    CHECK_EQ(r.code, 0);
    CHECK(t.machine()["containers"].empty());
}

TEST(e2e_failure_midway_is_cleaned_by_down) {
    EndToEnd t;
    const std::string f = t.write("stack.yml", "four-workers.yml");
    const std::vector<std::string> sim = {"--simulate", "rtx4090"};
    {
        SimShell shell("rtx4090", t.tmp.path);
        silence(shell);
        RunOpts mutate;
        mutate.mutate = true;
        shell.run({"docker", "run", "-d", "--name", "workers-worker2", "img"}, mutate);  // tên bị chiếm sẵn
    }
    auto r = quiet(concat(sim, {"up", "-f", f, "--yes"}));
    CHECK_EQ(r.code, 1);
    CHECK(r.out.find("Conflict") != std::string::npos);
    const json state = read_json(t.tmp.path / ".gpuctl/workers.json");
    std::vector<std::string> services;
    for (const auto& c : state["containers"]) services.push_back(c["service"].get<std::string>());
    CHECK(services == (std::vector<std::string>{"worker0", "worker1"}));
    r = quiet(concat(sim, {"down", "-f", f}));
    CHECK_EQ(r.code, 0);
    std::set<std::string> names;
    const json m = t.machine();
    for (const auto& kv : m["containers"].items()) names.insert(kv.key());
    CHECK(names == std::set<std::string>{"workers-worker2"});  // chỉ còn container không phải của gpuctl
    CHECK(t.machine()["mps_daemons"].empty());
}

// ------------------------------------------------------------------ chạy
int main(int argc, char** argv) {
    const std::string filter = argc > 1 ? argv[1] : "";
    int ran = 0, failed_tests = 0;
    for (const auto& test : registry()) {
        if (!filter.empty() && test.name.find(filter) == std::string::npos) continue;
        ++ran;
        const int before = g_failures;
        try {
            test.fn();
        } catch (const std::exception& e) {
            fail(__FILE__, __LINE__, std::string("ngoại lệ: ") + e.what());
        }
        const bool ok = g_failures == before;
        failed_tests += ok ? 0 : 1;
        std::cout << (ok ? "ok    " : "FAIL  ") << test.name << std::endl;
    }
    std::cout << "\nĐã chạy " << ran << " test: " << (failed_tests ? std::to_string(failed_tests) + " lỗi" : "OK") << "\n";
    return failed_tests ? 1 : 0;
}

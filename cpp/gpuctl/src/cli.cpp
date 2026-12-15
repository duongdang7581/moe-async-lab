#include "cli.hpp"

#include <algorithm>
#include <filesystem>
#include <iostream>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <stdexcept>
#include <utility>

#include "discover.hpp"
#include "executor.hpp"
#include "planner.hpp"
#include "shell.hpp"
#include "simulator.hpp"
#include "spec.hpp"
#include "state.hpp"
#include "text.hpp"
#include "units.hpp"

namespace fs = std::filesystem;

namespace gpuctl {
namespace {

using Rows = std::vector<std::vector<std::string>>;

const std::vector<std::pair<std::string, std::string>> kCommands = {
    {"discover", "xem GPU, MIG, MPS của máy"},
    {"plan", "xem kế hoạch xếp chỗ, không thay đổi gì"},
    {"up", "dựng: bật MIG, tạo instance, chạy MPS, chạy container"},
    {"status", "xem container và giới hạn GPU đang áp"},
    {"down", "dọn: container, MPS, instance MIG, trả MIG về như cũ"},
};

struct Args {
    std::string prog = "gpuctl";
    std::optional<std::string> simulate;
    bool verbose = false;
    std::string cmd;
    std::string file = "gpu-stack.yml";
    bool enable_mig = false;
    bool dry_run = false;
    bool yes = false;
    bool keep_mig = false;
};

struct UsageError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// ------------------------------------------------------------------ đọc tham số
std::string usage(const std::string& cmd) {
    if (cmd == "discover") return "usage: gpuctl discover [-h]";
    if (cmd == "plan" || cmd == "status") return "usage: gpuctl " + cmd + " [-h] [-f FILE]";
    if (cmd == "up") return "usage: gpuctl up [-h] [-f FILE] [--enable-mig] [--dry-run] [-y]";
    if (cmd == "down") return "usage: gpuctl down [-h] [-f FILE] [--keep-mig]";
    return "usage: gpuctl [-h] [--simulate MAY] [-v] {discover,plan,up,status,down} ...";
}

std::string main_help() {
    std::string text = usage("") + "\n\nQuản lý GPU cho container giống Docker quản lý CPU, dùng MIG và MPS.\n\nLệnh:\n";
    for (const auto& [name, help] : kCommands) text += strprintf("  %-10s %s\n", name.c_str(), help.c_str());
    text += "\nTùy chọn:\n"
            "  -h, --help        in hướng dẫn này rồi thoát\n"
            "  --simulate MAY    chạy trên máy giả lập: " + join(SimShell::presets(), ", ") +
            ", ghép bằng dấu phẩy, ví dụ a100-80gb,rtx4090\n"
            "  -v, --verbose     in cả các lệnh chỉ đọc\n";
    return text;
}

std::string command_help(const std::string& cmd) {
    std::string text = usage(cmd) + "\n\n";
    for (const auto& [name, help] : kCommands) {
        if (name == cmd) text += help + "\n";
    }
    text += "\nTùy chọn:\n  -h, --help        in hướng dẫn này rồi thoát\n";
    if (cmd != "discover") text += "  -f, --file FILE   file khai báo (mặc định gpu-stack.yml)\n";
    if (cmd == "up") {
        text += "  --enable-mig      cho phép bật MIG (A100 sẽ reset GPU)\n"
                "  --dry-run         chỉ in các lệnh sẽ chạy\n"
                "  -y, --yes         không hỏi xác nhận\n";
    }
    if (cmd == "down") text += "  --keep-mig        giữ MIG ở trạng thái bật\n";
    return text;
}

// Nhận "--file X", "--file=X", "-f X" và "-fX" như argparse.
bool take_value(const std::vector<std::string>& argv, size_t& i, const std::string& short_opt,
                const std::string& long_opt, std::string& out) {
    const std::string& a = argv[i];
    if (starts_with(a, long_opt + "=")) {
        out = a.substr(long_opt.size() + 1);
        return true;
    }
    if (!short_opt.empty() && a.size() > short_opt.size() && starts_with(a, short_opt) && !starts_with(a, "--")) {
        out = a.substr(short_opt.size());
        return true;
    }
    if (a != long_opt && a != short_opt) return false;
    if (i + 1 >= argv.size()) throw UsageError("tùy chọn " + a + " cần một giá trị");
    out = argv[++i];
    return true;
}

// Trả về mã thoát nếu phải dừng ngay (đã in hướng dẫn), ngược lại nullopt.
std::optional<int> parse_args(const std::vector<std::string>& argv, Args& args) {
    size_t i = 0;
    for (; i < argv.size(); ++i) {
        const std::string& a = argv[i];
        std::string value;
        if (a == "-h" || a == "--help") {
            std::cout << main_help();
            return 0;
        }
        if (a == "-v" || a == "--verbose") {
            args.verbose = true;
        } else if (take_value(argv, i, "", "--simulate", value)) {
            args.simulate = value;
        } else if (starts_with(a, "-") && a != "-") {
            throw UsageError("tùy chọn không nhận ra: " + a);
        } else {
            break;
        }
    }
    if (i == argv.size()) throw UsageError("thiếu tên lệnh (discover, plan, up, status, down)");
    args.cmd = argv[i++];
    const bool known = std::any_of(kCommands.begin(), kCommands.end(), [&](const auto& c) { return c.first == args.cmd; });
    if (!known) {
        const std::string bad = args.cmd;
        args.cmd.clear();
        throw UsageError("lệnh không hợp lệ: '" + bad + "' (chọn trong discover, plan, up, status, down)");
    }
    std::vector<std::string> unknown;
    for (; i < argv.size(); ++i) {
        const std::string& a = argv[i];
        std::string value;
        if (a == "-h" || a == "--help") {
            std::cout << command_help(args.cmd);
            return 0;
        }
        if (args.cmd != "discover" && take_value(argv, i, "-f", "--file", value)) {
            args.file = value;
        } else if (args.cmd == "up" && a == "--enable-mig") {
            args.enable_mig = true;
        } else if (args.cmd == "up" && a == "--dry-run") {
            args.dry_run = true;
        } else if (args.cmd == "up" && (a == "-y" || a == "--yes")) {
            args.yes = true;
        } else if (args.cmd == "down" && a == "--keep-mig") {
            args.keep_mig = true;
        } else {
            unknown.push_back(a);
        }
    }
    if (!unknown.empty()) throw UsageError("tham số không nhận ra: " + join(unknown, " "));
    return std::nullopt;
}

// ------------------------------------------------------------------ in ra màn hình
void stage(int n, const std::string& text) { std::cout << "\n[" << n << "/6] " << text << "\n"; }

void print_inventory(const Inventory& inv, bool simulated) {
    const std::string mps = inv.mps_available() ? "sẵn sàng" : "không dùng được (" + inv.mps_reason() + ")";
    std::cout << "  Máy: " << inv.os << (inv.wsl ? " (WSL2)" : "") << (simulated ? " - giả lập" : "")
              << " | root: " << (inv.is_root ? "có" : "không") << " | MPS: " << mps << "\n";
    for (const auto& g : inv.gpus) {
        std::string mig;
        if (!g.mig_capable) mig = "không hỗ trợ";
        else if (g.mig_enabled) mig = "đang bật";
        else mig = std::string("hỗ trợ, đang tắt") + (g.mig_pending ? " (chờ áp dụng)" : "");
        std::cout << "  GPU " << g.index << ": " << g.name << ", " << fmt_bytes(g.memory) << ", MIG " << mig << "\n";
        if (!g.profiles.empty()) {
            std::vector<std::string> names;
            for (const auto& p : g.profiles) {
                if (p.name.find('+') == std::string::npos) names.push_back(strprintf("%s (%d/%d)", p.name.c_str(), p.free, p.total));
            }
            std::cout << "    profile MIG còn tạo được: " << join(names, ", ") << "\n";
        }
        if (!g.mig_devices.empty()) {
            std::vector<std::string> names;
            for (const auto& d : g.mig_devices) names.push_back(d.name);
            std::cout << "    instance MIG đang có: " << join(names, ", ") << "\n";
        }
    }
    for (const auto& note : inv.notes) std::cout << "  Ghi chú: " << note << "\n";
}

void print_plan(const Spec& spec, const Plan& plan) {
    Rows rows = {{"DỊCH VỤ", "CÁCH CHIA", "Ô", "SM", "VRAM", "CPU/RAM (Docker)"}};
    for (const auto& svc : spec.services) {
        std::vector<std::string> limits;
        if (svc.cpus && !svc.cpus->empty()) limits.push_back("--cpus " + *svc.cpus);
        if (svc.cpuset && !svc.cpuset->empty()) limits.push_back("--cpuset " + *svc.cpuset);
        if (svc.mem_limit && !svc.mem_limit->empty()) limits.push_back("--memory " + *svc.mem_limit);
        const std::string cpu = limits.empty() ? "-" : join(limits, ", ");
        const Assignment* a = plan.find(svc.name);
        if (!svc.gpu) {
            rows.push_back({svc.name, "không dùng GPU", "-", "-", "-", cpu});
        } else if (!a) {
            rows.push_back({svc.name, plan.deferred ? "chờ bật MIG" : "chưa xếp được", "-", fmt_pct(svc.gpu->sm),
                            fmt_bytes(svc.gpu->memory), cpu});
        } else {
            const Slot& slot = plan.slot(a->slot);
            std::string sm, mem;
            if (a->mode == "mig" || a->mode == "gpu") {
                sm = fmt_pct(slot.fraction);
                mem = fmt_bytes(slot.memory);
            } else {
                const std::string word = is_mps_mode(a->mode) ? "trần" : "gợi ý";
                const std::string of = slot.kind == "mig" ? " của MIG" : "";
                sm = a->sm_percent ? word + " " + std::to_string(*a->sm_percent) + "%" + of : "không trần";
                mem = a->mem_limit_mib ? word + " " + fmt_bytes(*a->mem_limit_mib * (int64_t{1} << 20)) : "không trần";
            }
            const std::string where = a->slot + (slot.profile_name ? " (" + *slot.profile_name + ")" : "");
            rows.push_back({svc.name, mode_names().at(a->mode), where, sm, mem, cpu});
        }
    }
    print_table(std::cout, rows);
    for (const auto& w : spec.warnings) std::cout << "  Cảnh báo: " << w << "\n";
    for (const auto& w : plan.warnings) std::cout << "  Cảnh báo: " << w << "\n";
    for (const auto& e : plan.errors) std::cout << "  LỖI: " << e << "\n";
}

bool confirm(const std::string& question) {
    std::cout << question << " [y/N] " << std::flush;
    std::string answer;
    if (!std::getline(std::cin, answer)) return false;
    static const std::set<std::string> yes = {"y", "yes", "c", "co", "có", "cÓ"};
    return yes.count(lower(trim(answer))) > 0;
}

void need_root(const Inventory& inv, const std::string& what, const std::string& prog) {
    if (!inv.is_root) throw ExecError(what + " cần quyền root. Chạy lại bằng sudo, ví dụ: sudo " + prog + " ...");
}

// ------------------------------------------------------------------ các lệnh
int cmd_discover(const Args&, Shell& shell) {
    print_inventory(discover(shell), shell.simulated());
    return 0;
}

int cmd_plan(const Args& args, Shell& shell) {
    const Spec spec = load_spec(args.file);
    const Inventory inv = discover(shell);
    print_inventory(inv, shell.simulated());
    const Plan plan = make_plan(spec, inv);
    std::cout << "\nKế hoạch cho dự án '" << spec.project << "':\n";
    print_plan(spec, plan);
    if (!plan.errors.empty()) return 1;
    if (plan.deferred) return 2;
    std::cout << "\nCác lệnh `up` sẽ chạy:\n";
    for (const auto& cmd : preview_commands(spec, plan)) std::cout << "  " << cmd << "\n";
    return 0;
}

int cmd_up(const Args& args, Shell& shell) {
    const Spec spec = load_spec(args.file);
    const StateStore store(spec.base_dir, spec.project);
    if (const auto existing = store.load(); existing && !existing->empty()) {
        throw ExecError("dự án '" + spec.project + "' đang chạy (" + store.path().string() + "). Chạy `gpuctl down` trước.");
    }

    stage(1, "Dò phần cứng");
    Inventory inv = discover(shell);
    print_inventory(inv, shell.simulated());
    stage(2, "Lập kế hoạch");
    Plan plan = make_plan(spec, inv);
    json state = new_state(spec.project, spec.path.string(), shell.simulated());

    if (!plan.enable_mig.empty() && plan.errors.empty()) {
        std::vector<std::string> ids;
        for (int index : plan.enable_mig) ids.push_back(std::to_string(index));
        stage(3, "Bật MIG trên GPU " + join(ids, ", "));
        if (args.dry_run || !args.enable_mig) {
            print_plan(spec, plan);
            if (args.dry_run && args.enable_mig) {
                std::cout << "\n  --dry-run không bật MIG, nên chưa chọn được kích thước instance. Lệnh đầu tiên `up` sẽ chạy:\n";
                for (int index : plan.enable_mig) std::cout << "    nvidia-smi -i " << index << " -mig 1\n";
                std::cout << "  Các bước sau được lập lại sau khi MIG bật. Muốn xem trước trọn vẹn, chạy thử với --simulate.\n";
                return 0;
            }
            std::cout << "\n  Cần bật MIG trước khi xếp được instance. Thêm --enable-mig để gpuctl tự bật.\n"
                         "  Lưu ý: trên A100 việc này reset GPU, nên mọi tiến trình đang dùng GPU đó phải dừng trước.\n";
            return 2;
        }
        need_root(inv, "Bật MIG", args.prog);
        for (int index : plan.enable_mig) {
            enable_mig(shell, index);
            state["mig_enabled_by_us"].push_back(index);
            store.save(state);  // để `down` biết mà tắt lại
        }
        inv = discover(shell);
        plan = make_plan(spec, inv);
        std::cout << "  Kế hoạch sau khi bật MIG:\n";
    } else {
        stage(3, "Bật MIG: không cần");
    }

    print_plan(spec, plan);
    if (!plan.errors.empty()) {
        std::cout << "\nDừng vì kế hoạch còn lỗi."
                  << (state["mig_enabled_by_us"].empty() ? "" : " MIG đã bật; chạy `gpuctl down` để tắt lại.") << "\n";
        return 1;
    }
    if (args.dry_run) {
        std::cout << "\nCác lệnh sẽ chạy (--dry-run, chưa chạy gì):\n";
        for (const auto& cmd : preview_commands(spec, plan)) std::cout << "  " << cmd << "\n";
        return 0;
    }
    if (plan.needs_root()) need_root(inv, "Tạo instance MIG và chạy daemon MPS", args.prog);
    if (!args.yes && !confirm("\nTiến hành?")) {
        std::cout << "Đã hủy."
                  << (state["mig_enabled_by_us"].empty() ? "" : " MIG đã bật; chạy `gpuctl down` để tắt lại.") << "\n";
        return 1;
    }
    try {
        run_up(spec, plan, shell, store, state, [](const std::string& line) { std::cout << line << "\n"; });
    } catch (const ExecError& e) {
        std::cout << "\nLỖI: " << e.what() << "\nĐã dừng giữa chừng. Những gì đã tạo được ghi trong "
                  << store.path().string() << "; chạy `gpuctl down` để dọn.\n";
        return 1;
    } catch (const CommandError& e) {
        std::cout << "\nLỖI: " << e.what() << "\nĐã dừng giữa chừng. Những gì đã tạo được ghi trong "
                  << store.path().string() << "; chạy `gpuctl down` để dọn.\n";
        return 1;
    }
    std::cout << "\nXong. Xem: " << args.prog << (args.simulate ? " --simulate " + *args.simulate : "") << " status -f "
              << args.file << "\n";
    return 0;
}

std::string json_text(const json& value) { return value.is_string() ? value.get<std::string>() : value.dump(); }

int cmd_status(const Args& args, Shell& shell) {
    const Spec spec = load_spec(args.file);
    const auto loaded = StateStore(spec.base_dir, spec.project).load();
    if (!loaded || loaded->empty()) {
        std::cout << "Dự án '" << spec.project << "' chưa chạy.\n";
        return 0;
    }
    const json& state = *loaded;
    std::cout << "Dự án '" << spec.project << "' dựng lúc " << json_text(state["created"])
              << (state.value("simulated", false) ? " (giả lập)" : "") << "\n";
    const auto running = container_status(shell, spec.project);
    std::map<std::string, std::string> uuids;
    for (const auto& m : state["mig_instances"]) uuids[m["slot"].get<std::string>()] = json_text(m["uuid"]);
    std::map<int, std::string> gpu_uuids;
    for (const auto& g : discover(shell).gpus) gpu_uuids[g.index] = g.uuid;

    Rows rows = {{"DỊCH VỤ", "CONTAINER", "CÁCH CHIA", "Ô", "THIẾT BỊ", "TRẦN SM", "TRẦN VRAM"}};
    for (const auto& c : state["containers"]) {
        const std::string service = c["service"].get<std::string>();
        const auto run_it = running.find(service);
        const std::string status = run_it != running.end() ? run_it->second : "không thấy";
        const json& assignments = state["assignments"];
        if (!assignments.contains(service) || assignments[service].is_null()) {
            rows.push_back({service, status, "không dùng GPU", "-", "-", "-", "-"});
            continue;
        }
        const json& a = assignments[service];
        const std::string slot_key = a["slot"].get<std::string>();
        const std::string mode = a["mode"].get<std::string>();
        const json& slot = state["slots"][slot_key];
        std::string device;
        if (const auto u = uuids.find(slot_key); u != uuids.end() && !u->second.empty()) {
            device = u->second;
        } else {
            const auto g = gpu_uuids.find(slot["gpu"].get<int>());
            device = g != gpu_uuids.end() ? g->second : "?";
        }
        std::string sm, mem;
        if (mode == "mig" || mode == "gpu") {  // phần cứng riêng: trần chính là kích thước ô
            sm = fmt_pct(slot["fraction"].get<double>()) + " (riêng)";
            mem = fmt_bytes(slot["memory"].get<int64_t>()) + " (riêng)";
        } else {
            const json& pct = a["sm_percent"];
            const json& mib = a["mem_limit_mib"];
            sm = pct.is_number() && pct.get<int64_t>() != 0 ? std::to_string(pct.get<int64_t>()) + "%" : "-";
            mem = mib.is_number() && mib.get<int64_t>() != 0 ? std::to_string(mib.get<int64_t>()) + " MiB" : "-";
        }
        rows.push_back({service, status, mode_names().at(mode), slot_key, device.substr(0, 16) + "...", sm, mem});
    }
    print_table(std::cout, rows);
    if (!state["mps_daemons"].empty()) {
        std::vector<std::string> daemons;
        for (const auto& d : state["mps_daemons"]) daemons.push_back(json_text(d["slot"]) + " (" + json_text(d["pipe"]) + ")");
        std::cout << "  Daemon MPS: " << join(daemons, ", ") << "\n";
    }
    RunOpts no_check;
    no_check.check = false;
    const Result res =
        shell.run({"nvidia-smi", "--query-gpu=index,memory.used,memory.total", "--format=csv,noheader,nounits"}, no_check);
    for (const auto& line : splitlines(res.out)) {
        auto parts = split(line, ',');
        for (auto& p : parts) p = trim(p);
        if (parts.size() == 3) std::cout << "  GPU " << parts[0] << ": đang dùng " << parts[1] << " / " << parts[2] << " MiB\n";
    }
    return 0;
}

int cmd_down(const Args& args, Shell& shell) {
    const Spec spec = load_spec(args.file);
    const StateStore store(spec.base_dir, spec.project);
    auto state = store.load();
    if (!state || state->empty()) {
        std::cout << "Dự án '" << spec.project << "' không có gì để dọn.\n";
        return 0;
    }
    std::cout << "Dọn dự án '" << spec.project << "':\n";
    const auto problems = run_down(*state, shell, store, args.keep_mig);
    if (!problems.empty()) {
        std::cout << "\nCòn lỗi khi dọn (đã giữ lại state để chạy `down` lần nữa):\n";
        for (const auto& p : problems) std::cout << "  - " << p << "\n";
        return 1;
    }
    std::cout << "Đã dọn sạch.\n";
    return 0;
}

}  // namespace

int run_cli(const std::vector<std::string>& argv, const std::string& prog) {
    Args args;
    args.prog = prog;
    try {
        if (const auto code = parse_args(argv, args)) return *code;
    } catch (const UsageError& e) {
        std::cerr << usage(args.cmd) << "\ngpuctl: lỗi: " << e.what() << "\n";
        return 2;
    }
    try {
        const fs::path base =
            args.cmd == "discover" ? fs::current_path() : fs::weakly_canonical(fs::absolute(args.file)).parent_path();
        std::unique_ptr<Shell> shell;
        if (args.simulate) shell = std::make_unique<SimShell>(*args.simulate, base);
        else shell = std::make_unique<RealShell>();
        shell->verbose = args.verbose;
        if (args.cmd == "discover") return cmd_discover(args, *shell);
        if (args.cmd == "plan") return cmd_plan(args, *shell);
        if (args.cmd == "up") return cmd_up(args, *shell);
        if (args.cmd == "status") return cmd_status(args, *shell);
        return cmd_down(args, *shell);
    } catch (const std::exception& e) {  // SpecError, ExecError, CommandError, giá trị sai, lỗi đọc file...
        std::cerr << "Lỗi: " << e.what() << "\n";
        return 1;
    }
}

}  // namespace gpuctl

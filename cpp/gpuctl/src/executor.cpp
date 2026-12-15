#include "executor.hpp"

#include <algorithm>
#include <regex>

#include "discover.hpp"

namespace gpuctl {

const char* const kMpsBase = "/tmp/gpuctl-mps";

std::pair<std::string, std::string> mps_dirs(const std::string& project, const std::string& slot_key) {
    const std::string base = std::string(kMpsBase) + "/" + project + "/" + slot_key;
    return {base + "/pipe", base + "/log"};
}

// ------------------------------------------------------------------ MIG
void enable_mig(Shell& shell, int index) {
    RunOpts mutate;
    mutate.mutate = true;
    shell.run({"nvidia-smi", "-i", std::to_string(index), "-mig", "1"}, mutate);
    RunOpts read_only;
    read_only.check = false;
    const Result res = shell.run({"nvidia-smi", "-i", std::to_string(index), "--query-gpu=mig.mode.current",
                                  "--format=csv,noheader"}, read_only);
    if (trim(res.out) != "Enabled") {
        throw ExecError("GPU " + std::to_string(index) + ": MIG chưa bật xong (đang ở trạng thái chờ). Thường do còn tiến "
                        "trình đang dùng GPU: dừng chúng (kể cả nvidia-persistenced, dcgm), hoặc reset GPU bằng "
                        "`sudo nvidia-smi -i " + std::to_string(index) + " -r`, rồi chạy lại.");
    }
}

void disable_mig(Shell& shell, int index) {
    RunOpts mutate;
    mutate.mutate = true;
    shell.run({"nvidia-smi", "-i", std::to_string(index), "-mig", "0"}, mutate);
}

std::set<std::string> mig_uuids(Shell& shell, int index) {
    std::set<std::string> uuids;
    const auto listing = parse_list(shell.run({"nvidia-smi", "-L"}).out);
    if (const auto it = listing.find(index); it != listing.end()) {
        for (const auto& d : it->second) uuids.insert(d.uuid);
    }
    return uuids;
}

std::optional<int> parse_created_gi(const std::string& output) {
    static const std::regex re(R"(created GPU instance ID\s+(\d+))");
    std::smatch m;
    if (std::regex_search(output, m, re)) return std::stoi(m[1].str());
    return std::nullopt;
}

std::optional<int> parse_created_ci(const std::string& output) {
    static const std::regex re(R"(created compute instance ID\s+(\d+))");
    std::smatch m;
    if (std::regex_search(output, m, re)) return std::stoi(m[1].str());
    return std::nullopt;
}

// Tạo một instance và trả về UUID, GI, CI. UUID tìm bằng cách so danh sách trước và sau.
CreatedInstance create_mig_instance(Shell& shell, int index, int profile_id) {
    const auto before = mig_uuids(shell, index);
    RunOpts mutate;
    mutate.mutate = true;
    const Result res = shell.run({"nvidia-smi", "mig", "-i", std::to_string(index), "-cgi", std::to_string(profile_id), "-C"},
                                 mutate);
    const auto gi = parse_created_gi(res.out);
    const auto ci = parse_created_ci(res.out);
    if (!gi || !ci) throw ExecError("GPU " + std::to_string(index) + ": không đọc được ID instance vừa tạo từ đầu ra:\n" + res.out);
    std::vector<std::string> fresh;
    for (const auto& uuid : mig_uuids(shell, index)) {
        if (!before.count(uuid)) fresh.push_back(uuid);
    }
    if (fresh.size() != 1) {
        throw ExecError("GPU " + std::to_string(index) + ": không xác định được UUID của instance vừa tạo (thấy " +
                        std::to_string(fresh.size()) + " UUID mới)");
    }
    return {fresh.front(), *gi, *ci};
}

void destroy_mig_instance(Shell& shell, int gpu, int gi, int ci) {
    RunOpts mutate;
    mutate.mutate = true;
    const auto i = std::to_string(gpu);
    shell.run({"nvidia-smi", "mig", "-i", i, "-gi", std::to_string(gi), "-ci", std::to_string(ci), "-dci"}, mutate);
    shell.run({"nvidia-smi", "mig", "-i", i, "-gi", std::to_string(gi), "-dgi"}, mutate);
}

// ------------------------------------------------------------------ MPS
Env mps_start_env(const std::string& uuid, const std::string& pipe, const std::string& log) {
    return {{"CUDA_VISIBLE_DEVICES", uuid}, {"CUDA_MPS_PIPE_DIRECTORY", pipe}, {"CUDA_MPS_LOG_DIRECTORY", log}};
}

void start_mps(Shell& shell, const std::string& uuid, const std::string& pipe, const std::string& log) {
    shell.makedirs(pipe);
    shell.makedirs(log);
    RunOpts opts;
    opts.env = mps_start_env(uuid, pipe, log);
    opts.mutate = true;
    opts.daemonizes = true;
    shell.run({"nvidia-cuda-mps-control", "-d"}, opts);
    if (!shell.exists(log + "/control.log")) {
        throw ExecError("daemon MPS cho " + uuid + " không tạo control.log trong " + log + "; xem lại quyền và driver");
    }
}

void stop_mps(Shell& shell, const std::string& pipe) {
    RunOpts opts;
    opts.input = "quit\n";
    opts.env = {{"CUDA_MPS_PIPE_DIRECTORY", pipe}};
    opts.mutate = true;
    shell.run({"nvidia-cuda-mps-control"}, opts);
}

// ------------------------------------------------------------------ Docker
std::string container_name(const std::string& project, const std::string& service) { return project + "-" + service; }

// Lệnh docker run cho một dịch vụ: giới hạn CPU như Docker thường, cộng phần GPU từ kế hoạch.
std::vector<std::string> docker_run_args(const std::string& project, const Service& svc, const Assignment* a,
                                         const std::string& slot_uuid, const std::string& pipe, bool gpus_all) {
    std::vector<std::string> args = {"docker", "run", "-d", "--name", container_name(project, svc.name),
                                     "--label", "gpuctl.project=" + project, "--label", "gpuctl.service=" + svc.name};
    if (svc.cpus) args.insert(args.end(), {"--cpus", *svc.cpus});
    if (svc.cpuset) args.insert(args.end(), {"--cpuset-cpus", *svc.cpuset});
    if (svc.mem_limit) args.insert(args.end(), {"--memory", *svc.mem_limit});
    Env env = svc.environment;
    if (a) {
        args.insert(args.end(), {"--gpus", gpus_all ? std::string("all") : "device=" + slot_uuid});
        env_set(env, "GPUCTL_MODE", a->mode);
        env_set(env, "GPUCTL_SLOT", a->slot);
        if (a->sm_percent) env_set(env, "GPUCTL_SM_PERCENT", std::to_string(*a->sm_percent));
        if (a->mem_limit_mib) env_set(env, "GPUCTL_MEMORY_MIB", std::to_string(*a->mem_limit_mib));
        if (is_mps_mode(a->mode)) {
            args.insert(args.end(), {"--ipc=host", "-v", pipe + ":" + pipe});  // client nói chuyện với daemon qua thư mục pipe
            env_erase(env, "CUDA_VISIBLE_DEVICES");                            // client MPS không được đặt biến này
            env_set(env, "CUDA_MPS_PIPE_DIRECTORY", pipe);
            if (a->sm_percent) env_set(env, "CUDA_MPS_ACTIVE_THREAD_PERCENTAGE", std::to_string(*a->sm_percent));
            if (a->mem_limit_mib) env_set(env, "CUDA_MPS_PINNED_DEVICE_MEM_LIMIT", "0=" + std::to_string(*a->mem_limit_mib) + "MB");
        }
    }
    for (const auto& kv : env) args.insert(args.end(), {"-e", kv.first + "=" + kv.second});
    for (const auto& v : svc.volumes) args.insert(args.end(), {"-v", v});
    for (const auto& p : svc.ports) args.insert(args.end(), {"-p", p});
    if (svc.user) args.insert(args.end(), {"--user", *svc.user});
    if (svc.working_dir) args.insert(args.end(), {"-w", *svc.working_dir});
    args.insert(args.end(), svc.docker_args.begin(), svc.docker_args.end());
    args.push_back(svc.image);
    if (svc.command) args.insert(args.end(), svc.command->begin(), svc.command->end());
    return args;
}

std::map<std::string, std::string> container_status(Shell& shell, const std::string& project) {
    RunOpts read_only;
    read_only.check = false;
    const Result res = shell.run({"docker", "ps", "-a", "--filter", "label=gpuctl.project=" + project, "--format",
                                  "{{.Label \"gpuctl.service\"}}\t{{.Status}}"}, read_only);
    std::map<std::string, std::string> status;
    for (const auto& line : splitlines(res.out)) {
        const auto tab = line.find('\t');
        const std::string service = line.substr(0, tab);
        if (!service.empty()) status[service] = tab == std::string::npos ? "" : line.substr(tab + 1);
    }
    return status;
}

// ------------------------------------------------------------------ up / down
namespace {

std::vector<const Slot*> mig_slots_big_first(const Plan& plan) {
    std::vector<const Slot*> out;
    for (const auto& s : plan.slots) {
        if (s.kind == "mig") out.push_back(&s);
    }
    std::stable_sort(out.begin(), out.end(), [](const Slot* a, const Slot* b) { return a->slices > b->slices; });
    return out;
}

json optional_json(const std::optional<int>& v) { return v ? json(*v) : json(nullptr); }
json optional_json(const std::optional<int64_t>& v) { return v ? json(*v) : json(nullptr); }
json optional_json(const std::optional<std::string>& v) { return v ? json(*v) : json(nullptr); }

}  // namespace

// Các lệnh `up` sẽ chạy, để xem trước (--dry-run). UUID của instance MIG chưa biết nên để chỗ trống.
std::vector<std::string> preview_commands(const Spec& spec, const Plan& plan) {
    std::vector<std::string> cmds;
    for (int i : plan.enable_mig) cmds.push_back("nvidia-smi -i " + std::to_string(i) + " -mig 1");
    std::map<std::string, std::string> uuid_of;
    for (const Slot* slot : mig_slots_big_first(plan)) {
        cmds.push_back("nvidia-smi mig -i " + std::to_string(slot->gpu) + " -cgi " + std::to_string(slot->profile_id.value_or(0)) +
                       " -C    # " + slot->key + ": " + slot->profile_name.value_or(""));
        uuid_of[slot->key] = "<UUID-" + slot->key + ">";
    }
    for (const auto& slot : plan.slots) uuid_of.emplace(slot.key, slot.uuid.value_or(""));
    for (const Slot* slot : plan.mps_slots()) {
        const auto [pipe, log] = mps_dirs(plan.project, slot->key);
        cmds.push_back(describe({"nvidia-cuda-mps-control", "-d"}, mps_start_env(uuid_of[slot->key], pipe, log)));
    }
    for (const auto& svc : spec.services) {
        const Assignment* a = plan.find(svc.name);
        const std::string pipe = a ? mps_dirs(plan.project, a->slot).first : "";
        cmds.push_back(shell_join(docker_run_args(plan.project, svc, a, a ? uuid_of[a->slot] : "", pipe, plan.gpus_all)));
    }
    return cmds;
}

// Thực hiện kế hoạch. Lưu state sau mỗi bước, để `down` dọn được cả khi lỗi giữa chừng.
void run_up(const Spec& spec, Plan& plan, Shell& shell, const StateStore& store, json& state, const Logger& log) {
    const std::string& project = plan.project;
    state["assignments"] = json::object();
    for (const auto& a : plan.assignments) {
        state["assignments"][a.service] = {{"service", a.service}, {"slot", a.slot}, {"mode", a.mode},
                                           {"sm_percent", optional_json(a.sm_percent)},
                                           {"mem_limit_mib", optional_json(a.mem_limit_mib)}, {"note", a.note}};
    }
    state["slots"] = json::object();
    for (const auto& s : plan.slots) {
        state["slots"][s.key] = {{"gpu", s.gpu}, {"kind", s.kind}, {"profile", optional_json(s.profile_name)},
                                 {"fraction", s.fraction}, {"memory", s.memory}};
    }
    store.save(state);

    const auto mig_slots = mig_slots_big_first(plan);
    if (!mig_slots.empty()) log("[4/6] Tạo instance MIG (lớn trước, nhỏ sau để đỡ phân mảnh)");
    for (const Slot* s : mig_slots) {
        Slot& slot = plan.slot(s->key);
        const CreatedInstance inst = create_mig_instance(shell, slot.gpu, slot.profile_id.value_or(0));
        slot.uuid = inst.uuid;
        state["mig_instances"].push_back({{"slot", slot.key}, {"gpu", slot.gpu}, {"gi", inst.gi}, {"ci", inst.ci},
                                          {"uuid", inst.uuid}, {"profile", optional_json(slot.profile_name)}});
        state["slots"][slot.key]["uuid"] = inst.uuid;
        store.save(state);
    }

    const auto mps = plan.mps_slots();
    if (!mps.empty()) log("[5/6] Khởi động MPS (mỗi GPU hoặc instance MIG một daemon riêng)");
    for (const Slot* slot : mps) {
        const auto [pipe, logdir] = mps_dirs(project, slot->key);
        start_mps(shell, slot->uuid.value_or(""), pipe, logdir);
        state["mps_daemons"].push_back({{"slot", slot->key}, {"uuid", slot->uuid.value_or("")}, {"pipe", pipe}, {"log", logdir}});
        store.save(state);
    }

    log("[6/6] Chạy container");
    for (const auto& svc : spec.services) {
        const Assignment* a = plan.find(svc.name);
        const std::string slot_uuid = a ? plan.slot(a->slot).uuid.value_or("") : "";
        const std::string pipe = a ? mps_dirs(project, a->slot).first : "";
        RunOpts mutate;
        mutate.mutate = true;
        const Result res = shell.run(docker_run_args(project, svc, a, slot_uuid, pipe, plan.gpus_all), mutate);
        state["containers"].push_back({{"service", svc.name}, {"name", container_name(project, svc.name)},
                                       {"id", trim(res.out).substr(0, 12)}});
        store.save(state);
    }
}

// Dọn theo thứ tự ngược: container, MPS, instance MIG, rồi trả MIG về trạng thái cũ.
std::vector<std::string> run_down(json& state, Shell& shell, const StateStore& store, bool keep_mig) {
    std::vector<std::string> problems;
    auto attempt = [&](const std::string& what, const std::function<void()>& fn) {
        try {
            fn();
            return true;
        } catch (const std::exception& e) {  // dọn tiếp phần còn lại dù một bước lỗi
            problems.push_back(what + ": " + e.what());
            return false;
        }
    };
    auto sweep = [&](const std::string& key, const std::function<bool(const json&)>& clean) {
        const json items = state[key];
        for (auto it = items.rbegin(); it != items.rend(); ++it) {
            if (!clean(*it)) continue;
            auto& list = state[key];
            const auto pos = std::find(list.begin(), list.end(), *it);
            if (pos != list.end()) list.erase(pos);  // dọn xong thì gỡ khỏi state, lần sau không làm lại
        }
    };
    RunOpts mutate;
    mutate.mutate = true;
    sweep("containers", [&](const json& c) {
        return attempt("xóa container " + c["name"].get<std::string>(),
                       [&] { shell.run({"docker", "rm", "-f", c["name"].get<std::string>()}, mutate); });
    });
    sweep("mps_daemons", [&](const json& d) {
        return attempt("tắt MPS " + d["slot"].get<std::string>(), [&] { stop_mps(shell, d["pipe"].get<std::string>()); });
    });
    sweep("mig_instances", [&](const json& m) {
        return attempt("xóa instance MIG " + m["slot"].get<std::string>(), [&] {
            destroy_mig_instance(shell, m["gpu"].get<int>(), m["gi"].get<int>(), m["ci"].get<int>());
        });
    });
    if (!keep_mig) {
        sweep("mig_enabled_by_us", [&](const json& i) {
            return attempt("tắt MIG trên GPU " + std::to_string(i.get<int>()), [&] { disable_mig(shell, i.get<int>()); });
        });
    }
    if (problems.empty()) store.remove();
    else store.save(state);
    return problems;
}

}  // namespace gpuctl

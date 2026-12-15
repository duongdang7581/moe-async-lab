#include "planner.hpp"

#include <algorithm>
#include <functional>
#include <set>
#include <tuple>

#include "units.hpp"

namespace gpuctl {

const std::map<std::string, std::string>& mode_names() {
    static const std::map<std::string, std::string> names = {
        {"mig", "MIG riêng"},
        {"gpu", "cả GPU dành riêng"},
        {"mps", "MPS trên cả GPU"},
        {"mig+mps", "MPS trong MIG"},
        {"timeslice", "chia thời gian"},
        {"mig+timeslice", "chia thời gian trong MIG"},
    };
    return names;
}

bool is_mps_mode(const std::string& mode) { return mode == "mps" || mode == "mig+mps"; }

Slot& Plan::slot(const std::string& key) {
    for (auto& s : slots) {
        if (s.key == key) return s;
    }
    throw std::out_of_range("không có ô " + key);
}

const Slot& Plan::slot(const std::string& key) const { return const_cast<Plan*>(this)->slot(key); }

const Assignment* Plan::find(const std::string& service) const {
    for (const auto& a : assignments) {
        if (a.service == service) return &a;
    }
    return nullptr;
}

std::vector<const Slot*> Plan::mps_slots() const {
    std::vector<const Slot*> out;
    for (const auto& s : slots) {
        if (std::any_of(s.services.begin(), s.services.end(), [&](const std::string& n) { return is_mps_mode(find(n)->mode); })) {
            out.push_back(&s);
        }
    }
    return out;
}

bool Plan::needs_root() const {
    return !enable_mig.empty() ||
           std::any_of(slots.begin(), slots.end(), [](const Slot& s) { return s.kind == "mig"; }) ||
           !mps_slots().empty();
}

std::string describe_need(const GpuRequest& req) {
    std::vector<std::string> parts;
    if (req.sm) parts.push_back(fmt_pct(req.sm) + " SM");
    if (req.memory) parts.push_back(fmt_bytes(req.memory) + " VRAM");
    return parts.empty() ? "một phần GPU" : join(parts, ", ");
}

namespace {

// Phần còn trống của một GPU bật MIG, tính theo lát tính toán và lát bộ nhớ.
class MigBudget {
public:
    explicit MigBudget(const Gpu& gpu) : gpu_(&gpu), free_compute_(gpu.max_slices()), free_mem_(gpu.mem_slices_total()) {
        for (const auto& dev : gpu.mig_devices) {  // instance có sẵn trên máy, gpuctl không đụng tới
            const MigProfile* p = gpu.profiles.empty() ? nullptr : gpu.profile_by_name(dev.name);
            if (p) {
                free_compute_ -= p->slices;
                free_mem_ -= gpu.mem_slices(*p);
            }
        }
    }
    bool fits(const MigProfile& p) const {
        const auto it = planned_.find(p.id);
        const int count = it == planned_.end() ? 0 : it->second;
        return p.slices <= free_compute_ && gpu_->mem_slices(p) <= free_mem_ && count < p.free;
    }
    void take(const MigProfile& p) {
        free_compute_ -= p.slices;
        free_mem_ -= gpu_->mem_slices(p);
        planned_[p.id] += 1;
    }

private:
    const Gpu* gpu_;
    int free_compute_;
    int free_mem_;
    std::map<int, int> planned_;
};

// Profile nhỏ nhất vẫn đủ SM và VRAM, và còn chỗ trên GPU.
const MigProfile* pick_profile(const Gpu& gpu, const MigBudget& budget, const GpuRequest& req) {
    const MigProfile* best = nullptr;
    for (const auto& p : gpu.profiles) {
        if (p.name.find('+') != std::string::npos) continue;  // bỏ biến thể +me/+gfx (thêm bộ giải mã media, đồ họa)
        if (req.memory && static_cast<double>(p.memory) < static_cast<double>(*req.memory) * kMigMemoryTolerance) continue;
        if (req.sm && gpu.fraction(p) + 1e-9 < *req.sm) continue;
        if (!budget.fits(p)) continue;
        if (!best || std::make_pair(p.slices, p.memory) < std::make_pair(best->slices, best->memory)) best = &p;
    }
    return best;
}

}  // namespace

Plan make_plan(const Spec& spec, const Inventory& inv) {
    Plan plan;
    plan.project = spec.project;
    plan.gpus_all = inv.wsl || inv.os == "Windows";

    std::vector<const Service*> svcs;
    for (const auto& s : spec.services) {
        if (s.gpu) svcs.push_back(&s);
    }
    if (svcs.empty()) return plan;
    if (plan.gpus_all && inv.gpus.size() > 1) {
        plan.warnings.push_back("Docker trên Windows/WSL chỉ nhận --gpus all: mọi container thấy mọi GPU, "
                                "gpuctl không tách được GPU cho từng container");
    }
    if (inv.gpus.empty()) {
        plan.errors.push_back("Không thấy GPU NVIDIA nào." + (inv.notes.empty() ? "" : " " + join(inv.notes, " ")));
        return plan;
    }

    std::map<int, const Gpu*> gpus;
    for (const auto& g : inv.gpus) gpus[g.index] = &g;
    std::vector<std::string> indices;
    for (const auto& kv : gpus) indices.push_back(std::to_string(kv.first));

    auto pool_of = [&](const Service& s) {
        std::vector<const Gpu*> pool;
        if (s.gpu->device) {
            if (gpus.count(*s.gpu->device)) pool.push_back(gpus.at(*s.gpu->device));
        } else {
            for (const auto& g : inv.gpus) pool.push_back(&g);
        }
        return pool;
    };

    for (const Service* s : svcs) {
        if (s->gpu->device && !gpus.count(*s->gpu->device)) {
            plan.errors.push_back(s->name + ": không có GPU số " + std::to_string(*s->gpu->device) + " (máy có GPU " +
                                  join(indices, ", ") + ")");
            continue;
        }
        int64_t biggest = 0;
        for (const Gpu* g : pool_of(*s)) biggest = std::max(biggest, g->memory);
        if (s->gpu->memory && *s->gpu->memory > biggest) {
            plan.errors.push_back(s->name + ": xin " + fmt_bytes(s->gpu->memory) + " VRAM nhưng GPU lớn nhất chỉ có " +
                                  fmt_bytes(biggest));
        }
    }
    if (!plan.errors.empty()) return plan;

    std::map<int, MigBudget> budgets;
    for (const auto& g : inv.gpus) budgets.emplace(g.index, MigBudget(g));
    std::map<int, int> mig_count;

    auto candidates = [&](const Service& s, const std::function<bool(const Gpu&)>& ok) {
        std::vector<const Gpu*> out;
        for (const Gpu* g : pool_of(s)) {
            if (ok(*g)) out.push_back(g);
        }
        return out;
    };
    auto full_slot = [&](const Gpu& g) -> Slot* {
        for (auto& sl : plan.slots) {
            if (sl.key == "gpu" + std::to_string(g.index)) return &sl;
        }
        return nullptr;
    };
    auto get_full_slot = [&](const Gpu& g, const std::string& role = "shared") -> Slot& {
        if (Slot* sl = full_slot(g)) return *sl;
        Slot sl;
        sl.key = "gpu" + std::to_string(g.index);
        sl.gpu = g.index;
        sl.kind = "full";
        sl.role = role;
        sl.uuid = g.uuid;
        sl.memory = g.memory;
        plan.slots.push_back(sl);
        return plan.slots.back();
    };
    auto add_mig_slot = [&](const Gpu& g, const MigProfile& p, const std::string& role) -> Slot& {
        const int n = ++mig_count[g.index];
        budgets.at(g.index).take(p);
        Slot sl;
        sl.key = "gpu" + std::to_string(g.index) + "-mig" + std::to_string(n);
        sl.gpu = g.index;
        sl.kind = "mig";
        sl.role = role;
        sl.fraction = g.fraction(p);
        sl.memory = p.memory;
        sl.profile_id = p.id;
        sl.profile_name = p.name;
        sl.slices = p.slices;
        plan.slots.push_back(sl);
        return plan.slots.back();
    };
    auto assign = [&](const Service& s, Slot& slot, const std::string& mode, const std::string& note = "") {
        const GpuRequest& req = *s.gpu;
        Assignment a{s.name, slot.key, mode, std::nullopt, std::nullopt, note};
        if (mode != "mig" && mode != "gpu") {
            if (req.sm) a.sm_percent = ceil_pct(std::min(1.0, *req.sm / slot.fraction));
            if (req.memory) a.mem_limit_mib = to_mib(*req.memory);
        }
        slot.services.push_back(s.name);
        slot.mem_used += req.memory.value_or(0);
        slot.sm_used += req.sm.value_or(0.0);
        plan.assignments.push_back(a);
    };
    auto used = [&](const Gpu& g) -> int64_t {
        const Slot* sl = full_slot(g);
        return sl ? sl->mem_used : 0;
    };
    auto sm_used = [&](const Gpu& g) -> double {
        const Slot* sl = full_slot(g);
        return sl ? sl->sm_used : 0.0;
    };
    auto in_enable_list = [&](int index) {
        return std::find(plan.enable_mig.begin(), plan.enable_mig.end(), index) != plan.enable_mig.end();
    };
    // GPU không ở chế độ MIG và chưa bị dịch vụ hard nào giữ riêng.
    auto shared_full_gpus = [&](const Service& s) {
        return candidates(s, [&](const Gpu& g) {
            const Slot* sl = full_slot(g);
            return !g.mig_enabled && !in_enable_list(g.index) && (!sl || sl->role == "shared");
        });
    };
    auto by_size = [](const Service* a, const Service* b) { return a->gpu->size_key() > b->gpu->size_key(); };

    // Xếp các dịch vụ còn lại vào instance MIG dùng chung, xét TỔNG nhu cầu của cả nhóm.
    // Thử gom cả nhóm vào một instance vừa đủ; không vừa thì bớt dần từ cuối danh sách.
    // Với MPS, tổng SM xin không vượt phần SM của instance, nên các trần cộng lại không quá 100%.
    auto pack_into_mig = [&](std::vector<const Service*> remaining, const std::string& mode) {
        while (!remaining.empty()) {
            const Service& first = *remaining.front();
            const int64_t first_mem = first.gpu->memory.value_or(0);
            const double first_sm = first.gpu->sm.value_or(0.0);
            Slot* pool = nullptr;
            for (auto& sl : plan.slots) {
                const bool same_mode = std::all_of(sl.services.begin(), sl.services.end(),
                                                   [&](const std::string& n) { return plan.find(n)->mode == mode; });
                if (sl.kind == "mig" && sl.role == "shared" && same_mode &&
                    (!first.gpu->device || sl.gpu == *first.gpu->device) && sl.mem_used + first_mem <= sl.memory &&
                    (mode != "mig+mps" || sl.sm_used + first_sm <= sl.fraction + 1e-9)) {
                    pool = &sl;
                    break;
                }
            }
            if (pool) {
                assign(first, *pool, mode);
                remaining.erase(remaining.begin());
                continue;
            }
            bool placed = false;
            for (size_t k = remaining.size(); k >= 1 && !placed; --k) {
                std::set<int> pins;
                double sum_sm = 0, max_sm = 0;
                int64_t sum_mem = 0;
                for (size_t i = 0; i < k; ++i) {
                    const GpuRequest& r = *remaining[i]->gpu;
                    if (r.device) pins.insert(*r.device);
                    sum_sm += r.sm.value_or(0.0);
                    max_sm = std::max(max_sm, r.sm.value_or(0.0));
                    sum_mem += r.memory.value_or(0);
                }
                const double need_sm = mode == "mig+mps" ? sum_sm : max_sm;
                if (pins.size() > 1 || need_sm > 1 + 1e-9) continue;
                GpuRequest need;
                if (need_sm > 0) need.sm = need_sm;
                if (sum_mem > 0) need.memory = sum_mem;
                for (const auto& g : inv.gpus) {
                    if (!(g.mig_enabled && !g.profiles.empty()) || (!pins.empty() && !pins.count(g.index))) continue;
                    const MigProfile* p = pick_profile(g, budgets.at(g.index), need);
                    if (!p) continue;
                    Slot& slot = add_mig_slot(g, *p, "shared");
                    for (size_t i = 0; i < k; ++i) assign(*remaining[i], slot, mode);
                    remaining.erase(remaining.begin(), remaining.begin() + static_cast<long>(k));
                    placed = true;
                    break;
                }
            }
            if (!placed) {
                plan.errors.push_back(first.name + ": không còn GPU hay instance MIG nào đủ " + describe_need(*first.gpu));
                remaining.erase(remaining.begin());
            }
        }
    };

    // 1. hard: phần cứng dành riêng
    std::vector<const Service*> hard, soft, timeslice, degraded;
    for (const Service* s : svcs) {
        if (s->gpu->isolation == "hard") hard.push_back(s);
        else if (s->gpu->isolation == "soft") soft.push_back(s);
        else timeslice.push_back(s);
    }
    std::stable_sort(hard.begin(), hard.end(), by_size);
    for (const Service* s : hard) {
        const GpuRequest& req = *s->gpu;
        bool done = false;
        for (const Gpu* g : candidates(*s, [](const Gpu& g) { return g.mig_enabled && !g.profiles.empty(); })) {
            if (const MigProfile* p = pick_profile(*g, budgets.at(g->index), req)) {
                Slot& slot = add_mig_slot(*g, *p, "exclusive");
                assign(*s, slot, "mig", "instance " + p->name + ": " + fmt_pct(slot.fraction) + " SM, " + fmt_bytes(p->memory));
                done = true;
                break;
            }
        }
        if (done) continue;
        std::vector<const Gpu*> whole;
        for (const Gpu* g : candidates(*s, [&](const Gpu& g) { return !g.mig_capable && full_slot(g) == nullptr; })) {
            if (req.memory.value_or(0) <= g->memory) whole.push_back(g);
        }
        if (!whole.empty()) {
            const Gpu* g = *std::min_element(whole.begin(), whole.end(), [](const Gpu* a, const Gpu* b) { return a->memory < b->memory; });
            assign(*s, get_full_slot(*g, "exclusive"), "gpu", "GPU không có MIG nên dành nguyên chiếc");
            continue;
        }
        const auto off = candidates(*s, [](const Gpu& g) { return g.mig_capable && !g.mig_enabled; });
        if (!off.empty()) {
            if (!in_enable_list(off[0]->index)) plan.enable_mig.push_back(off[0]->index);
            plan.deferred = true;
            continue;
        }
        if (spec.allow_degrade) {
            plan.warnings.push_back(s->name + ": không còn phần cứng riêng (MIG hoặc GPU trống) cho " + describe_need(req) +
                                    ", hạ xuống soft vì allow_degrade: true");
            degraded.push_back(s);
            continue;
        }
        plan.errors.push_back(s->name + ": isolation hard cần một instance MIG hoặc một GPU trống, nhưng không còn chỗ cho " +
                              describe_need(req) + ". MIG chỉ có trên A100, H100, B200, RTX PRO 6000... Hãy đổi sang soft, "
                              "hoặc đặt x-gpuctl.allow_degrade: true.");
    }
    if (plan.deferred) {
        std::vector<std::string> ids;
        for (int i : plan.enable_mig) ids.push_back(std::to_string(i));
        plan.warnings.push_back("GPU " + join(ids, ", ") + " hỗ trợ MIG nhưng đang tắt. Cần bật MIG (gpuctl up "
                                "--enable-mig) thì mới chọn được kích thước instance.");
        return plan;
    }

    // 2. soft: MPS
    soft.insert(soft.end(), degraded.begin(), degraded.end());
    std::stable_sort(soft.begin(), soft.end(), by_size);
    std::stable_sort(timeslice.begin(), timeslice.end(), by_size);
    if (!soft.empty() && !inv.mps_available()) {
        std::vector<std::string> names;
        for (const Service* s : soft) names.push_back(s->name);
        plan.warnings.push_back("Không dùng được MPS (" + inv.mps_reason() + "): " + join(names, ", ") +
                                " sẽ chia thời gian GPU. Trần SM/VRAM chỉ được báo cho ứng dụng qua biến GPUCTL_*, "
                                "không bị cưỡng chế.");
        timeslice.insert(timeslice.begin(), soft.begin(), soft.end());
        soft.clear();
    }
    std::vector<const Service*> to_mig;
    for (const Service* s : soft) {
        const int64_t need = s->gpu->memory.value_or(0);
        const double sm = s->gpu->sm.value_or(0.0);
        std::vector<const Gpu*> fits, roomy;
        for (const Gpu* g : shared_full_gpus(*s)) {
            if (used(*g) + need <= g->memory) fits.push_back(g);
        }
        for (const Gpu* g : fits) {
            if (sm_used(*g) + sm <= 1 + 1e-9) roomy.push_back(g);  // ưu tiên GPU còn đủ phần SM
        }
        if (fits.empty()) {
            to_mig.push_back(s);
            continue;
        }
        const auto& choices = roomy.empty() ? fits : roomy;
        const Gpu* g = *std::min_element(choices.begin(), choices.end(), [&](const Gpu* a, const Gpu* b) {
            return std::make_tuple(sm_used(*a), static_cast<double>(used(*a)) / a->memory) <
                   std::make_tuple(sm_used(*b), static_cast<double>(used(*b)) / b->memory);
        });
        assign(*s, get_full_slot(*g), "mps");
    }
    pack_into_mig(to_mig, "mig+mps");

    // 3. none (và soft khi không có MPS): chia thời gian
    to_mig.clear();
    for (const Service* s : timeslice) {
        const int64_t need = s->gpu->memory.value_or(0);
        const auto fulls = shared_full_gpus(*s);
        if (fulls.empty()) {
            to_mig.push_back(s);
            continue;
        }
        auto load = [&](const Gpu* g) {
            const Slot* sl = full_slot(*g);
            return std::make_tuple(sl ? sl->services.size() : size_t{0}, used(*g));
        };
        const Gpu* g = *std::min_element(fulls.begin(), fulls.end(), [&](const Gpu* a, const Gpu* b) { return load(a) < load(b); });
        Slot& slot = get_full_slot(*g);
        if (slot.mem_used + need > g->memory) {
            plan.warnings.push_back("GPU " + std::to_string(g->index) + ": tổng VRAM khai báo vượt " + fmt_bytes(g->memory) +
                                    "; chia thời gian không có trần nên dịch vụ có thể hết bộ nhớ");
        }
        assign(*s, slot, "timeslice");
    }
    pack_into_mig(to_mig, "mig+timeslice");

    // 4. cảnh báo giống khi đặt tổng --cpus vượt số lõi
    for (const Slot* slot : plan.mps_slots()) {
        int clients = 0, total = 0;
        for (const auto& n : slot->services) {
            const Assignment* a = plan.find(n);
            if (!is_mps_mode(a->mode)) continue;
            ++clients;
            total += a->sm_percent.value_or(100);
        }
        if (clients > 1 && total > 100) {
            plan.warnings.push_back(slot->key + ": tổng trần SM của các client MPS là " + std::to_string(total) +
                                    "% > 100%, các container sẽ tranh nhau phần chung (giống đặt tổng --cpus vượt số lõi)");
        }
    }
    for (const auto& a : plan.assignments) {
        const Service& svc = spec.service(a.service);
        if (is_mps_mode(a.mode) && svc.user && *svc.user != "0" && *svc.user != "root" && *svc.user != "0:0") {
            plan.warnings.push_back(a.service + ": client MPS phải chạy cùng user với daemon MPS (user chạy gpuctl, thường "
                                    "là root), nhưng dịch vụ đặt user: " + *svc.user);
        }
        if (is_mps_mode(a.mode) && env_get(svc.environment, "CUDA_VISIBLE_DEVICES")) {
            plan.warnings.push_back(a.service + ": bỏ CUDA_VISIBLE_DEVICES khỏi environment, client MPS không được đặt biến này");
        }
    }
    return plan;
}

}  // namespace gpuctl

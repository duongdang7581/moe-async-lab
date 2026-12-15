"""Bước 2 của pipeline: xếp từng dịch vụ cần GPU vào một ô (slot) trên GPU.

  hard -> phần cứng dành riêng: một instance MIG, hoặc nguyên một GPU không hỗ trợ MIG
          (giống --cpuset-cpus + --memory)
  soft -> client MPS có trần % SM và trần VRAM (giống --cpus + --memory)
  none -> dùng chung theo lát thời gian, không có trần nào được cưỡng chế

make_plan chỉ tính toán, không chạy lệnh nào, nên kiểm thử được mà không cần GPU.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

from .spec import GpuRequest
from .units import ceil_pct, fmt_bytes, fmt_pct, to_mib

MIG_MEMORY_TOLERANCE = 0.95  # 1g.10gb thực ra ~9,75 GiB nhưng vẫn coi là đủ cho yêu cầu 10GiB

MODES = {
    "mig": "MIG riêng",
    "gpu": "cả GPU dành riêng",
    "mps": "MPS trên cả GPU",
    "mig+mps": "MPS trong MIG",
    "timeslice": "chia thời gian",
    "mig+timeslice": "chia thời gian trong MIG",
}
MPS_MODES = ("mps", "mig+mps")


@dataclass
class Slot:
    key: str
    gpu: int
    kind: str                   # "full" = cả GPU, "mig" = một instance MIG
    role: str                   # "exclusive" = một dịch vụ dùng riêng, "shared" = dùng chung
    uuid: str | None = None     # với MIG thì chỉ biết sau khi tạo instance
    fraction: float = 1.0       # phần SM so với cả GPU
    memory: int = 0
    profile_id: int | None = None
    profile_name: str | None = None
    slices: int = 0
    services: list[str] = field(default_factory=list)
    mem_used: int = 0
    sm_used: float = 0.0        # tổng phần SM (so với cả GPU) các dịch vụ trong ô đã xin


@dataclass
class Assignment:
    service: str
    slot: str
    mode: str
    sm_percent: int | None = None     # trần MPS, tính theo phần SM của ô
    mem_limit_mib: int | None = None
    note: str = ""


@dataclass
class Plan:
    project: str
    slots: list[Slot] = field(default_factory=list)
    assignments: dict[str, Assignment] = field(default_factory=dict)
    enable_mig: list[int] = field(default_factory=list)
    deferred: bool = False
    gpus_all: bool = False      # Docker trên Windows/WSL chỉ nhận --gpus all, không chọn được từng GPU
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    def slot(self, key):
        return next(s for s in self.slots if s.key == key)

    def mps_slots(self):
        return [s for s in self.slots if any(self.assignments[n].mode in MPS_MODES for n in s.services)]

    def needs_root(self):
        return bool(self.enable_mig or any(s.kind == "mig" for s in self.slots) or self.mps_slots())


class _MigBudget:
    """Phần còn trống của một GPU bật MIG, tính theo lát tính toán và lát bộ nhớ."""

    def __init__(self, gpu):
        self.gpu = gpu
        self.free_compute = gpu.max_slices
        self.free_mem = gpu.mem_slices_total
        self.planned = Counter()
        for dev in gpu.mig_devices:  # instance có sẵn trên máy, gpuctl không đụng tới
            p = gpu.profile_by_name(dev.name) if gpu.profiles else None
            if p:
                self.free_compute -= p.slices
                self.free_mem -= gpu.mem_slices(p)

    def fits(self, p):
        return (p.slices <= self.free_compute and self.gpu.mem_slices(p) <= self.free_mem
                and self.planned[p.id] < p.free)

    def take(self, p):
        self.free_compute -= p.slices
        self.free_mem -= self.gpu.mem_slices(p)
        self.planned[p.id] += 1


def _pick_profile(gpu, budget, req):
    """Profile nhỏ nhất vẫn đủ SM và VRAM, và còn chỗ trên GPU."""
    best = None
    for p in gpu.profiles:
        if "+" in p.name:
            continue  # bỏ các biến thể +me/+gfx (thêm bộ giải mã media hay đồ họa)
        if req.memory and p.memory < req.memory * MIG_MEMORY_TOLERANCE:
            continue
        if req.sm and gpu.fraction(p) + 1e-9 < req.sm:
            continue
        if not budget.fits(p):
            continue
        if best is None or (p.slices, p.memory) < (best.slices, best.memory):
            best = p
    return best


def describe_need(req):
    parts = []
    if req.sm:
        parts.append(f"{fmt_pct(req.sm)} SM")
    if req.memory:
        parts.append(f"{fmt_bytes(req.memory)} VRAM")
    return ", ".join(parts) or "một phần GPU"


def make_plan(spec, inv):
    plan = Plan(project=spec.project, gpus_all=inv.wsl or inv.os == "Windows")
    svcs = [s for s in spec.services.values() if s.gpu]
    if not svcs:
        return plan
    if plan.gpus_all and len(inv.gpus) > 1:
        plan.warnings.append("Docker trên Windows/WSL chỉ nhận --gpus all: mọi container thấy mọi GPU, "
                             "gpuctl không tách được GPU cho từng container")
    if not inv.gpus:
        plan.errors.append("Không thấy GPU NVIDIA nào." + (" " + " ".join(inv.notes) if inv.notes else ""))
        return plan

    gpus = {g.index: g for g in inv.gpus}
    for s in svcs:
        if s.gpu.device is not None and s.gpu.device not in gpus:
            plan.errors.append(f"{s.name}: không có GPU số {s.gpu.device} "
                               f"(máy có GPU {', '.join(map(str, gpus))})")
            continue
        pool = [gpus[s.gpu.device]] if s.gpu.device is not None else inv.gpus
        biggest = max(g.memory for g in pool)
        if s.gpu.memory and s.gpu.memory > biggest:
            plan.errors.append(f"{s.name}: xin {fmt_bytes(s.gpu.memory)} VRAM nhưng GPU lớn nhất "
                               f"chỉ có {fmt_bytes(biggest)}")
    if plan.errors:
        return plan

    budgets = {g.index: _MigBudget(g) for g in inv.gpus}
    mig_count = Counter()

    def candidates(s, ok):
        pool = [gpus[s.gpu.device]] if s.gpu.device is not None else inv.gpus
        return [g for g in pool if ok(g)]

    def full_slot(g):
        return next((sl for sl in plan.slots if sl.key == f"gpu{g.index}"), None)

    def get_full_slot(g, role="shared"):
        slot = full_slot(g)
        if slot is None:
            slot = Slot(key=f"gpu{g.index}", gpu=g.index, kind="full", role=role, uuid=g.uuid,
                        memory=g.memory)
            plan.slots.append(slot)
        return slot

    def add_mig_slot(g, p, role):
        mig_count[g.index] += 1
        budgets[g.index].take(p)
        slot = Slot(key=f"gpu{g.index}-mig{mig_count[g.index]}", gpu=g.index, kind="mig", role=role,
                    fraction=g.fraction(p), memory=p.memory, profile_id=p.id, profile_name=p.name,
                    slices=p.slices)
        plan.slots.append(slot)
        return slot

    def assign(s, slot, mode, note=""):
        req = s.gpu
        sm_pct = mem_mib = None
        if mode not in ("mig", "gpu"):
            if req.sm:
                sm_pct = ceil_pct(min(1.0, req.sm / slot.fraction))
            if req.memory:
                mem_mib = to_mib(req.memory)
        slot.services.append(s.name)
        slot.mem_used += req.memory or 0
        slot.sm_used += req.sm or 0
        plan.assignments[s.name] = Assignment(s.name, slot.key, mode, sm_pct, mem_mib, note)

    def shared_full_gpus(s):
        """GPU không ở chế độ MIG và chưa bị dịch vụ hard nào giữ riêng."""
        def ok(g):
            slot = full_slot(g)
            return (not g.mig_enabled and g.index not in plan.enable_mig
                    and (slot is None or slot.role == "shared"))
        return candidates(s, ok)

    def used(g):
        slot = full_slot(g)
        return slot.mem_used if slot else 0

    def sm_used(g):
        slot = full_slot(g)
        return slot.sm_used if slot else 0.0

    def pack_into_mig(group, mode):
        """Xếp các dịch vụ còn lại vào instance MIG dùng chung, xét TỔNG nhu cầu của cả nhóm.

        Thử gom cả nhóm vào một instance vừa đủ; không vừa thì bớt dần từ cuối danh sách.
        Với MPS, tổng SM xin không vượt phần SM của instance, nên các trần cộng lại không quá 100%.
        """
        remaining = list(group)
        while remaining:
            first = remaining[0]
            pool = next((sl for sl in plan.slots
                         if sl.kind == "mig" and sl.role == "shared"
                         and all(plan.assignments[n].mode == mode for n in sl.services)
                         and (first.gpu.device is None or sl.gpu == first.gpu.device)
                         and sl.mem_used + (first.gpu.memory or 0) <= sl.memory
                         and (mode != "mig+mps" or sl.sm_used + (first.gpu.sm or 0) <= sl.fraction + 1e-9)),
                        None)
            if pool:
                assign(first, pool, mode)
                remaining.pop(0)
                continue
            placed = False
            for k in range(len(remaining), 0, -1):
                chunk = remaining[:k]
                pins = {s.gpu.device for s in chunk} - {None}
                sms = [s.gpu.sm or 0 for s in chunk]
                need_sm = sum(sms) if mode == "mig+mps" else max(sms)
                if len(pins) > 1 or need_sm > 1 + 1e-9:
                    continue
                need = GpuRequest(sm=need_sm or None, memory=sum(s.gpu.memory or 0 for s in chunk) or None)
                for g in inv.gpus:
                    if not (g.mig_enabled and g.profiles) or (pins and g.index not in pins):
                        continue
                    p = _pick_profile(g, budgets[g.index], need)
                    if p:
                        pool = add_mig_slot(g, p, "shared")
                        for s in chunk:
                            assign(s, pool, mode)
                        remaining = remaining[k:]
                        placed = True
                        break
                if placed:
                    break
            if not placed:
                plan.errors.append(f"{first.name}: không còn GPU hay instance MIG nào đủ {describe_need(first.gpu)}")
                remaining.pop(0)

    # 1. hard: phần cứng dành riêng
    by_size = lambda s: s.gpu.size_key()  # noqa: E731
    degraded = []
    for s in sorted((s for s in svcs if s.gpu.isolation == "hard"), key=by_size, reverse=True):
        req = s.gpu
        slot = None
        for g in candidates(s, lambda g: g.mig_enabled and g.profiles):
            p = _pick_profile(g, budgets[g.index], req)
            if p:
                slot = add_mig_slot(g, p, "exclusive")
                assign(s, slot, "mig", f"instance {p.name}: {fmt_pct(slot.fraction)} SM, "
                                       f"{fmt_bytes(p.memory)}")
                break
        if slot:
            continue
        whole = [g for g in candidates(s, lambda g: not g.mig_capable and full_slot(g) is None)
                 if (req.memory or 0) <= g.memory]
        if whole:
            g = min(whole, key=lambda g: g.memory)  # GPU nhỏ nhất còn đủ dùng
            assign(s, get_full_slot(g, role="exclusive"), "gpu",
                   "GPU không có MIG nên dành nguyên chiếc")
            continue
        off = candidates(s, lambda g: g.mig_capable and not g.mig_enabled)
        if off:
            if off[0].index not in plan.enable_mig:
                plan.enable_mig.append(off[0].index)
            plan.deferred = True
            continue
        if spec.allow_degrade:
            plan.warnings.append(f"{s.name}: không còn phần cứng riêng (MIG hoặc GPU trống) cho "
                                 f"{describe_need(req)}, hạ xuống soft vì allow_degrade: true")
            degraded.append(s)
            continue
        plan.errors.append(f"{s.name}: isolation hard cần một instance MIG hoặc một GPU trống, nhưng không "
                           f"còn chỗ cho {describe_need(req)}. MIG chỉ có trên A100, H100, B200, "
                           "RTX PRO 6000... Hãy đổi sang soft, hoặc đặt x-gpuctl.allow_degrade: true.")

    if plan.deferred:
        plan.warnings.append(f"GPU {', '.join(map(str, plan.enable_mig))} hỗ trợ MIG nhưng đang tắt. "
                             "Cần bật MIG (gpuctl up --enable-mig) thì mới chọn được kích thước instance.")
        return plan

    # 2. soft: MPS
    soft = sorted([s for s in svcs if s.gpu.isolation == "soft"] + degraded, key=by_size, reverse=True)
    timeslice = sorted((s for s in svcs if s.gpu.isolation == "none"), key=by_size, reverse=True)
    if soft and not inv.mps_available:
        plan.warnings.append(f"Không dùng được MPS ({inv.mps_reason()}): {', '.join(s.name for s in soft)} "
                             "sẽ chia thời gian GPU. Trần SM/VRAM chỉ được báo cho ứng dụng qua biến "
                             "GPUCTL_*, không bị cưỡng chế.")
        timeslice = soft + timeslice
        soft = []
    to_mig = []
    for s in soft:
        need, sm = s.gpu.memory or 0, s.gpu.sm or 0
        fits = [g for g in shared_full_gpus(s) if used(g) + need <= g.memory]
        if fits:
            roomy = [g for g in fits if sm_used(g) + sm <= 1 + 1e-9]  # ưu tiên GPU còn đủ phần SM
            g = min(roomy or fits, key=lambda g: (sm_used(g), used(g) / g.memory))
            assign(s, get_full_slot(g), "mps")
        else:
            to_mig.append(s)
    pack_into_mig(to_mig, "mig+mps")

    # 3. none (và soft khi không có MPS): chia thời gian
    to_mig = []
    for s in timeslice:
        need = s.gpu.memory or 0
        fulls = shared_full_gpus(s)
        if not fulls:
            to_mig.append(s)
            continue
        g = min(fulls, key=lambda g: (len(full_slot(g).services) if full_slot(g) else 0, used(g)))
        slot = get_full_slot(g)
        if slot.mem_used + need > g.memory:
            plan.warnings.append(f"GPU {g.index}: tổng VRAM khai báo vượt {fmt_bytes(g.memory)}; chia thời "
                                 "gian không có trần nên dịch vụ có thể hết bộ nhớ")
        assign(s, slot, "timeslice")
    pack_into_mig(to_mig, "mig+timeslice")

    # 4. cảnh báo giống khi đặt tổng --cpus vượt số lõi
    for slot in plan.mps_slots():
        clients = [plan.assignments[n] for n in slot.services if plan.assignments[n].mode in MPS_MODES]
        total = sum(a.sm_percent or 100 for a in clients)
        if len(clients) > 1 and total > 100:
            plan.warnings.append(f"{slot.key}: tổng trần SM của các client MPS là {total}% > 100%, "
                                 "các container sẽ tranh nhau phần chung (giống đặt tổng --cpus vượt số lõi)")
    for name, a in plan.assignments.items():
        svc = spec.services[name]
        if a.mode in MPS_MODES and svc.user and svc.user not in ("0", "root", "0:0"):
            plan.warnings.append(f"{name}: client MPS phải chạy cùng user với daemon MPS (user chạy gpuctl, "
                                 f"thường là root), nhưng dịch vụ đặt user: {svc.user}")
        if "CUDA_VISIBLE_DEVICES" in svc.environment and a.mode in MPS_MODES:
            plan.warnings.append(f"{name}: bỏ CUDA_VISIBLE_DEVICES khỏi environment, client MPS không được đặt biến này")
    return plan

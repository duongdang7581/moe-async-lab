"""Bước 1 của pipeline: dò GPU, MIG và MPS trên máy. Chỉ đọc, không thay đổi gì.

Mọi thông tin lấy từ nvidia-smi. Các bộ đọc bám theo định dạng trong tài liệu MIG của NVIDIA:
  nvidia-smi --query-gpu=...   (CSV)
  nvidia-smi -L                (danh sách GPU và thiết bị MIG kèm UUID)
  nvidia-smi mig -i N -lgip    (bảng profile MIG: ID, Free/Total, bộ nhớ, số SM)
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

QUERY_FIELDS = "index,uuid,name,memory.total,mig.mode.current,mig.mode.pending"
_NA = {"[N/A]", "N/A", "[Not Supported]", "Not Supported", ""}


@dataclass
class MigProfile:
    id: int
    name: str        # ví dụ "3g.40gb"
    slices: int      # số lát tính toán, ví dụ 3
    sm_count: int
    memory: int      # byte
    free: int        # còn tạo thêm được bao nhiêu, theo nvidia-smi
    total: int


@dataclass
class MigDevice:
    name: str
    index: int
    uuid: str


@dataclass
class Gpu:
    index: int
    uuid: str
    name: str
    memory: int
    mig_capable: bool
    mig_enabled: bool
    mig_pending: bool = False
    profiles: list[MigProfile] = field(default_factory=list)
    mig_devices: list[MigDevice] = field(default_factory=list)

    @property
    def max_slices(self):
        return max((p.slices for p in self.profiles), default=7)

    @property
    def mem_slices_total(self):
        # A100/H100/B200 chia 7 lát tính toán nhưng 8 lát bộ nhớ; RTX PRO 6000 chia 4 và 4
        return 8 if self.max_slices == 7 else self.max_slices

    def fraction(self, profile):
        return profile.slices / self.max_slices

    def mem_slices(self, profile):
        biggest = max(p.memory for p in self.profiles)
        return max(1, round(profile.memory / (biggest / self.mem_slices_total)))

    def profile_by_name(self, name):
        base = re.sub(r"^\d+c\.", "", name)  # "1c.3g.40gb" là một phần của instance 3g.40gb
        return next((p for p in self.profiles if p.name == base), None)


@dataclass
class Inventory:
    gpus: list[Gpu]
    os: str
    wsl: bool
    mps_control: str | None
    is_root: bool
    notes: list[str] = field(default_factory=list)

    @property
    def mps_available(self):
        return self.os == "Linux" and not self.wsl and self.mps_control is not None

    def mps_reason(self):
        if self.os != "Linux":
            return f"MPS chỉ chạy trên Linux, máy này là {self.os}"
        if self.wsl:
            return "WSL2 không chạy được MPS"
        if self.mps_control is None:
            return "không tìm thấy lệnh nvidia-cuda-mps-control"
        return "sẵn sàng"


def parse_query(text):
    """Dòng CSV từ --query-gpu=QUERY_FIELDS -> danh sách Gpu."""
    gpus = []
    for line in text.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 6 or not parts[0].isdigit():
            continue
        current, pending, mem = parts[-2], parts[-1], parts[-3]
        capable = current not in _NA
        gpus.append(Gpu(index=int(parts[0]), uuid=parts[1], name=", ".join(parts[2:-3]),
                        memory=int(float(mem)) * 2**20, mig_capable=capable,
                        mig_enabled=capable and current == "Enabled",
                        mig_pending=capable and pending != current))
    return gpus


_LGIP = re.compile(r"^\|\s*(\d+)\s+MIG\s+(\S+)\s+(\d+)\s+(\d+)/(\d+)\s+([\d.]+)\s+\S+\s+(\d+)")
_SLICES = re.compile(r"^(?:\d+c\.)?(\d+)g\.")


def parse_lgip(text):
    """Bảng `nvidia-smi mig -lgip` -> {chỉ số GPU: [MigProfile]}."""
    result = {}
    for line in text.splitlines():
        m = _LGIP.match(line)
        if not m:
            continue
        gpu, name, pid, free, total, mem, sm = m.groups()
        slices = _SLICES.match(name)
        result.setdefault(int(gpu), []).append(MigProfile(
            id=int(pid), name=name, slices=int(slices.group(1)) if slices else 1, sm_count=int(sm),
            memory=int(float(mem) * 2**30), free=int(free), total=int(total)))
    return result


_L_GPU = re.compile(r"^\s*GPU\s+(\d+):.*\(UUID:\s*(GPU-[^)\s]+)\)")
_L_MIG = re.compile(r"^\s+MIG\s+(\S+)\s+Device\s+(\d+):\s*\(UUID:\s*(MIG-[^)\s]+)\)")


def parse_list(text):
    """`nvidia-smi -L` -> {chỉ số GPU: [MigDevice]}."""
    result, current = {}, None
    for line in text.splitlines():
        m = _L_GPU.match(line)
        if m:
            current = int(m.group(1))
            result.setdefault(current, [])
            continue
        m = _L_MIG.match(line)
        if m and current is not None:
            result[current].append(MigDevice(name=m.group(1), index=int(m.group(2)), uuid=m.group(3)))
    return result


def discover(shell):
    info = shell.platform()
    inv = Inventory(gpus=[], os=info["os"], wsl=info["wsl"], mps_control=info["mps_control"],
                    is_root=info["is_root"])
    res = shell.run(["nvidia-smi", f"--query-gpu={QUERY_FIELDS}", "--format=csv,noheader,nounits"],
                    check=False)
    if res.rc != 0:
        inv.notes.append("nvidia-smi không chạy được: " + (res.err or res.out).strip()[:200])
        return inv
    inv.gpus = parse_query(res.out)
    listing = parse_list(shell.run(["nvidia-smi", "-L"], check=False).out)
    for gpu in inv.gpus:
        gpu.mig_devices = listing.get(gpu.index, [])
        if gpu.mig_enabled:
            lgip = shell.run(["nvidia-smi", "mig", "-i", str(gpu.index), "-lgip"], check=False)
            gpu.profiles = parse_lgip(lgip.out).get(gpu.index, [])
            if not gpu.profiles:
                inv.notes.append(f"GPU {gpu.index}: MIG đang bật nhưng không đọc được bảng profile")
    return inv

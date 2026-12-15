"""Đọc file khai báo kiểu docker-compose, có thêm khối `gpu:` cho từng dịch vụ.

    name: lab
    x-gpuctl:
      allow_degrade: false     # true: thiếu phần cứng riêng thì hạ 'hard' xuống 'soft'
    services:
      train:
        image: my-image
        command: python train.py
        cpus: 4                # như docker run --cpus
        mem_limit: 16g         # như docker run --memory
        gpu:
          sm: 40%              # phần sức tính của GPU (như --cpus)
          memory: 20GiB        # trần VRAM (như --memory)
          isolation: hard      # hard = phần cứng riêng (MIG), soft = MPS, none = chia thời gian
          device: 0            # (tùy chọn) ghim vào GPU số 0
"""
from __future__ import annotations

import re
import shlex
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from .units import parse_fraction, parse_memory

ISOLATIONS = ("hard", "soft", "none")
_SERVICE_KEYS = {"image", "command", "environment", "volumes", "ports", "user", "working_dir",
                 "cpus", "cpuset", "mem_limit", "x-docker-args", "gpu"}
_GPU_KEYS = {"sm", "memory", "isolation", "device"}


class SpecError(ValueError):
    pass


@dataclass
class GpuRequest:
    sm: float | None = None       # phần SM của một GPU đầy đủ, 0..1
    memory: int | None = None     # byte
    isolation: str = "soft"
    device: int | None = None

    def size_key(self):
        return (self.memory or 0, self.sm or 0.0)


@dataclass
class Service:
    name: str
    image: str
    command: list[str] | None = None
    environment: dict[str, str] = field(default_factory=dict)
    volumes: list[str] = field(default_factory=list)
    ports: list[str] = field(default_factory=list)
    user: str | None = None
    working_dir: str | None = None
    cpus: str | None = None
    cpuset: str | None = None
    mem_limit: str | None = None
    docker_args: list[str] = field(default_factory=list)
    gpu: GpuRequest | None = None


@dataclass
class Spec:
    project: str
    services: dict[str, Service]
    base_dir: Path
    path: Path | None = None
    allow_degrade: bool = False
    warnings: list[str] = field(default_factory=list)


def load_spec(path) -> Spec:
    path = Path(path).resolve()
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise SpecError(f"không thấy file {path}") from None
    except yaml.YAMLError as exc:
        raise SpecError(f"{path.name}: YAML lỗi: {exc}") from None
    spec = parse_spec(data or {}, base_dir=path.parent, default_name=path.stem)
    spec.path = path
    return spec


def parse_spec(data, base_dir, default_name="stack") -> Spec:
    if not isinstance(data, dict):
        raise SpecError("file khai báo phải là một mapping YAML")
    project = re.sub(r"[^a-z0-9_-]+", "-", str(data.get("name") or default_name).lower()).strip("-") or "stack"
    opts = data.get("x-gpuctl") or {}
    if not isinstance(opts, dict):
        raise SpecError("x-gpuctl phải là một mapping")
    raw_services = data.get("services")
    if not isinstance(raw_services, dict) or not raw_services:
        raise SpecError("cần khối services: với ít nhất một dịch vụ")
    spec = Spec(project=project, services={}, base_dir=Path(base_dir),
                allow_degrade=bool(opts.get("allow_degrade", False)))
    for name, raw in raw_services.items():
        spec.services[str(name)] = _parse_service(str(name), raw or {}, spec)
    return spec


def _opt_str(value):
    return None if value is None else str(value)


def _parse_service(name, raw, spec):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name):
        raise SpecError(f"tên dịch vụ không hợp lệ: {name!r}")
    if not isinstance(raw, dict):
        raise SpecError(f"{name}: phải là một mapping")
    unknown = set(raw) - _SERVICE_KEYS
    if unknown:
        spec.warnings.append(f"{name}: bỏ qua khóa chưa hỗ trợ: {', '.join(sorted(unknown))}")
    if not raw.get("image"):
        raise SpecError(f"{name}: thiếu image")

    command = raw.get("command")
    if isinstance(command, str):
        command = shlex.split(command)
    elif isinstance(command, list):
        command = [str(c) for c in command]
    elif command is not None:
        raise SpecError(f"{name}: command phải là chuỗi hoặc danh sách")

    env = raw.get("environment") or {}
    if isinstance(env, list):
        env = dict(item.split("=", 1) if "=" in item else (item, "") for item in map(str, env))
    elif isinstance(env, dict):
        env = {str(k): "" if v is None else str(v) for k, v in env.items()}
    else:
        raise SpecError(f"{name}: environment phải là mapping hoặc danh sách KEY=VALUE")

    svc = Service(
        name=name, image=str(raw["image"]), command=command, environment=env,
        volumes=[_resolve_volume(str(v), spec.base_dir) for v in raw.get("volumes") or []],
        ports=[str(p) for p in raw.get("ports") or []],
        user=_opt_str(raw.get("user")), working_dir=_opt_str(raw.get("working_dir")),
        cpus=_opt_str(raw.get("cpus")), cpuset=_opt_str(raw.get("cpuset")),
        mem_limit=_opt_str(raw.get("mem_limit")),
        docker_args=[str(a) for a in raw.get("x-docker-args") or []],
    )
    gpu = raw.get("gpu")
    if gpu is not None and gpu is not False:
        svc.gpu = _parse_gpu(name, {} if gpu is True else gpu)
    return svc


def _parse_gpu(name, raw):
    if not isinstance(raw, dict):
        raise SpecError(f"{name}.gpu phải là mapping, ví dụ {{sm: 30%, memory: 8GiB}}")
    unknown = set(raw) - _GPU_KEYS
    if unknown:
        raise SpecError(f"{name}.gpu: khóa không hỗ trợ {', '.join(sorted(unknown))} "
                        "(dùng: sm, memory, isolation, device)")
    isolation = str(raw.get("isolation", "soft")).lower()
    if isolation not in ISOLATIONS:
        raise SpecError(f"{name}.gpu.isolation phải là hard, soft hoặc none (đang là {isolation!r})")
    try:
        req = GpuRequest(sm=parse_fraction(raw.get("sm")), memory=parse_memory(raw.get("memory")),
                         isolation=isolation)
    except ValueError as exc:
        raise SpecError(f"{name}.gpu: {exc}") from None
    device = raw.get("device")
    if device is not None:
        if isinstance(device, bool) or not isinstance(device, int) or device < 0:
            raise SpecError(f"{name}.gpu.device phải là số thứ tự GPU (0, 1, ...)")
        req.device = device
    return req


def _resolve_volume(volume, base_dir):
    """'./results:/app/results' -> đường dẫn tuyệt đối, vì docker run -v cần đường dẫn đầy đủ."""
    if volume.startswith(("./", "../", "~")):
        host, sep, rest = volume.partition(":")
        host_path = Path(host).expanduser()
        if not host_path.is_absolute():
            host_path = (Path(base_dir) / host_path).resolve()
        return f"{host_path}{sep}{rest}"
    return volume

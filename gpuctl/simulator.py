"""Máy giả lập để chạy thử gpuctl khi không có GPU: giả nvidia-smi, MPS và docker.

Đầu ra bắt chước định dạng trong tài liệu NVIDIA, nên đi qua đúng các bộ đọc dùng với máy thật.
Máy giả cũng kiểm tra lỗi như máy thật: không xóa được instance MIG khi còn container hay daemon
MPS đang dùng, client MPS phải trỏ đúng daemon của thiết bị mình. Trạng thái được lưu trong
.gpuctl/sim-machine.json để các lệnh up, status, down chạy riêng vẫn thấy cùng một máy.
"""
from __future__ import annotations

import hashlib
import json
import posixpath
from pathlib import Path

from .shell import CommandError, Result, describe

# (ID, tên, lát tính toán, số SM, bộ nhớ GiB, số instance tối đa), gần đúng cho A100 80GB
A100_80GB = [
    (19, "1g.10gb", 1, 14, 9.75, 7),
    (20, "1g.10gb+me", 1, 14, 9.75, 1),
    (15, "1g.20gb", 1, 14, 19.62, 4),
    (14, "2g.20gb", 2, 28, 19.62, 3),
    (9, "3g.40gb", 3, 42, 39.38, 2),
    (5, "4g.40gb", 4, 56, 39.38, 1),
    (0, "7g.80gb", 7, 98, 79.25, 1),
]

PRESETS = {
    "a100-80gb": {"name": "NVIDIA A100-SXM4-80GB", "memory_mib": 81920, "profiles": A100_80GB},
    "rtx4090": {"name": "NVIDIA GeForce RTX 4090", "memory_mib": 24564, "profiles": None},
    "laptop-wsl": {"name": "NVIDIA GeForce RTX 4060 Laptop GPU", "memory_mib": 8188, "profiles": None,
                   "wsl": True},
}
_CI_PROFILE = {1: 0, 2: 1, 3: 2, 4: 3, 7: 4}
_VALUE_OPTS = {"--cpus", "--cpuset-cpus", "--memory", "-p", "--publish", "--user", "-w", "--workdir",
               "--network", "--shm-size", "--entrypoint", "--hostname", "--env", "--volume"}


def _uuid(kind, *parts):
    h = hashlib.sha1("|".join(map(str, parts)).encode()).hexdigest()
    return f"{kind}-{h[:8]}-{h[8:12]}-{h[12:16]}-{h[16:20]}-{h[20:32]}"


class SimShell:
    simulated = True

    def __init__(self, preset, base_dir, echo=print, verbose=False):
        self.path = Path(base_dir) / ".gpuctl" / "sim-machine.json"
        self.echo, self.verbose = echo, verbose
        self.m = self._load(preset)

    # ---------------------------------------------------------- trạng thái máy giả
    def _load(self, preset):
        if self.path.exists():
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if data.get("preset") == preset:
                return data
        names = [n.strip() for n in preset.split(",") if n.strip()]
        unknown = [n for n in names if n not in PRESETS]
        if not names or unknown:
            raise ValueError(f"máy giả lập không có: {', '.join(unknown) or preset!r}. "
                             f"Chọn trong: {', '.join(PRESETS)} (ghép bằng dấu phẩy)")
        wsl = any(PRESETS[n].get("wsl") for n in names)
        gpus = [{"index": i, "uuid": _uuid("GPU", preset, i), "name": PRESETS[n]["name"],
                 "memory_mib": PRESETS[n]["memory_mib"], "bus": f"00000000:{0x17 + 0x10 * i:02X}:00.0",
                 "profiles": [list(p) for p in PRESETS[n]["profiles"]] if PRESETS[n]["profiles"] else None,
                 "mig_enabled": False, "instances": [], "next_gi": 1} for i, n in enumerate(names)]
        return {"preset": preset, "os": "Linux", "wsl": wsl, "mps": not wsl, "root": True, "gpus": gpus,
                "mps_daemons": {}, "containers": {}, "dirs": []}

    def _save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.m, indent=1, ensure_ascii=False), encoding="utf-8")

    def platform(self):
        return {"os": self.m["os"], "wsl": self.m["wsl"], "is_root": self.m["root"],
                "mps_control": "/usr/bin/nvidia-cuda-mps-control" if self.m["mps"] else None}

    def makedirs(self, path):
        if path not in self.m["dirs"]:
            self.m["dirs"].append(path)
            self._save()

    def exists(self, path):
        if path in self.m["dirs"]:
            return True
        return path.endswith("/control.log") and any(
            d["log"] == posixpath.dirname(path) for d in self.m["mps_daemons"].values())

    def run(self, argv, *, input=None, env=None, check=True, mutate=False):
        if mutate or self.verbose:
            self.echo(f"  $ {describe(argv, env, input)}")
        handler = {"nvidia-smi": self._smi, "nvidia-cuda-mps-control": self._mps,
                   "docker": self._docker}.get(argv[0])
        result = handler(list(argv[1:]), input or "", env or {}) if handler else \
            Result(127, "", f"không tìm thấy lệnh {argv[0]}")
        if mutate:
            self._save()
        if check and result.rc != 0:
            raise CommandError(argv, result)
        return result

    # ---------------------------------------------------------- tiện ích
    def _gpu(self, index):
        return next(g for g in self.m["gpus"] if g["index"] == int(index))

    @staticmethod
    def _prof(g, pid):
        return next((p for p in g["profiles"] or [] if p[0] == int(pid)), None)

    @staticmethod
    def _mem_slices(g, prof):
        unit = max(p[4] for p in g["profiles"]) / 8
        return max(1, round(prof[4] / unit))

    def _free_count(self, g, pid):
        prof = self._prof(g, pid)
        used_c = sum(self._prof(g, i["pid"])[2] for i in g["instances"])
        used_m = sum(self._mem_slices(g, self._prof(g, i["pid"])) for i in g["instances"])
        count = sum(1 for i in g["instances"] if i["pid"] == prof[0])
        return max(0, min(prof[5] - count, (7 - used_c) // prof[2], (8 - used_m) // self._mem_slices(g, prof)))

    def _users_of(self, uuid):
        users = [n for n, c in self.m["containers"].items() if c["device"] == uuid]
        users += [f"MPS {p}" for p, d in self.m["mps_daemons"].items() if d["uuid"] == uuid]
        return users

    def _device_ok(self, uuid):
        for g in self.m["gpus"]:
            if g["uuid"] == uuid:
                return None if not g["mig_enabled"] else \
                    f"GPU {g['index']} đang bật MIG, phải giao một instance MIG chứ không phải cả GPU"
            if any(i["uuid"] == uuid for i in g["instances"]):
                return None
        return f"không có thiết bị {uuid}"

    # ---------------------------------------------------------- nvidia-smi
    def _smi(self, args, _input, _env):
        index = None
        if args[:1] == ["-i"]:
            index, args = int(args[1]), args[2:]
        if args and args[0].startswith("--query-gpu="):
            fields = args[0].split("=", 1)[1].split(",")
            rows = [", ".join(self._field(g, f) for f in fields)
                    for g in self.m["gpus"] if index is None or g["index"] == index]
            return Result(0, "\n".join(rows) + "\n", "")
        if args == ["-L"]:
            return Result(0, self._listing(), "")
        if args[:1] == ["-mig"] and index is not None:
            return self._set_mig(self._gpu(index), args[1] == "1")
        if args[:1] == ["mig"]:
            return self._mig(args[1:])
        return Result(2, "", f"mô phỏng chưa hỗ trợ: nvidia-smi {' '.join(args)}")

    def _field(self, g, f):
        if f == "index":
            return str(g["index"])
        if f == "uuid":
            return g["uuid"]
        if f == "name":
            return g["name"]
        if f == "memory.total":
            return str(g["memory_mib"])
        if f == "memory.used":
            ids = {g["uuid"], *(i["uuid"] for i in g["instances"])}
            return str(sum(int(c["env"].get("GPUCTL_MEMORY_MIB", 1024))
                           for c in self.m["containers"].values() if c["device"] in ids))
        if f in ("mig.mode.current", "mig.mode.pending"):
            return "[N/A]" if g["profiles"] is None else ("Enabled" if g["mig_enabled"] else "Disabled")
        return "[N/A]"

    def _listing(self):
        lines = []
        for g in self.m["gpus"]:
            lines.append(f"GPU {g['index']}: {g['name']} (UUID: {g['uuid']})")
            for k, inst in enumerate(sorted(g["instances"], key=lambda i: i["gi"])):
                lines.append(f"  MIG {inst['name']:<13} Device {k:>2}: (UUID: {inst['uuid']})")
        return "\n".join(lines) + "\n"

    def _set_mig(self, g, on):
        if g["profiles"] is None:
            return Result(3, "", f"Unable to {'enable' if on else 'disable'} MIG Mode for GPU {g['bus']}: Not Supported")
        if on:
            busy = self._users_of(g["uuid"])
            if busy:
                return Result(0, f"Warning: MIG mode is in pending enable state for GPU {g['bus']}:In use by "
                                 f"another client\n{g['bus']} is currently being used by one or more other "
                                 "processes (e.g. CUDA application or a monitoring application such as another "
                                 "instance of nvidia-smi).\nAll done.\n", "")
            g["mig_enabled"] = True
            return Result(0, f"Enabled MIG Mode for GPU {g['bus']}\nAll done.\n", "")
        if g["instances"]:
            return Result(1, "", f"Unable to disable MIG Mode for GPU {g['bus']}: In use by another client")
        g["mig_enabled"] = False
        return Result(0, f"Disabled MIG Mode for GPU {g['bus']}\nAll done.\n", "")

    def _mig(self, args):
        if args[:1] != ["-i"]:
            return Result(2, "", "mô phỏng cần -i <GPU>")
        g, args = self._gpu(args[1]), args[2:]
        if not g["mig_enabled"]:
            return Result(6, "No MIG-enabled devices found.\n", "")
        if args == ["-lgip"]:
            return Result(0, self._lgip(g), "")
        if len(args) == 3 and args[0] == "-cgi" and args[2] == "-C":
            return self._create(g, args[1])
        if len(args) == 5 and args[0] == "-gi" and args[2] == "-ci" and args[4] == "-dci":
            return self._destroy_ci(g, int(args[1]), int(args[3]))
        if len(args) == 3 and args[0] == "-gi" and args[2] == "-dgi":
            return self._destroy_gi(g, int(args[1]))
        return Result(2, "", f"mô phỏng chưa hỗ trợ: nvidia-smi mig {' '.join(args)}")

    def _lgip(self, g):
        bar = "+" + "-" * 77 + "+"
        lines = [bar,
                 "| GPU instance profiles:                                                      |",
                 "| GPU   Name             ID    Instances   Memory     P2P    SM    DEC   ENC  |",
                 "|                              Free/Total   GiB              CE    JPEG  OFA  |",
                 "|" + "=" * 77 + "|"]
        for pid, name, slices, sm, mem, total in g["profiles"]:
            free = self._free_count(g, pid)
            lines.append(f"|   {g['index']}  MIG {name:<13} {pid:>3}     {free}/{total:<8} {mem:<10.2f} "
                         f"No     {sm:<5} 0     0   |")
            lines.append(f"|{'':61}{slices:<6}0     0   |")
            lines.append(bar)
        return "\n".join(lines) + "\n"

    def _create(self, g, pid):
        prof = self._prof(g, pid)
        if prof is None:
            return Result(2, "", f"Invalid GPU instance profile ID {pid}")
        if self._free_count(g, pid) < 1:
            return Result(1, "", f"Unable to create a GPU instance on GPU {g['index']:>2} using profile "
                                 f"{pid}: Insufficient Resources")
        gi = g["next_gi"]
        g["next_gi"] += 1
        uuid = _uuid("MIG", self.m["preset"], g["index"], gi, len(self.m["dirs"]), len(g["instances"]))
        g["instances"].append({"gi": gi, "ci": 0, "ci_alive": True, "pid": prof[0], "name": prof[1],
                               "uuid": uuid})
        return Result(0, f"Successfully created GPU instance ID {gi:>2} on GPU {g['index']:>2} using profile "
                         f"MIG {prof[1]} (ID {prof[0]:>2})\n"
                         f"Successfully created compute instance ID  0 on GPU {g['index']:>2} GPU instance "
                         f"ID {gi:>2} using profile MIG {prof[1]} (ID {_CI_PROFILE.get(prof[2], 0):>2})\n", "")

    def _destroy_ci(self, g, gi, ci):
        inst = next((i for i in g["instances"] if i["gi"] == gi and i["ci"] == ci and i["ci_alive"]), None)
        if inst is None:
            return Result(1, "", f"Unable to destroy compute instance ID {ci:>2} from GPU {g['index']:>2} GPU "
                                 f"instance ID {gi:>2}: Not Found")
        busy = self._users_of(inst["uuid"])
        if busy:
            return Result(1, "", f"Unable to destroy compute instance ID {ci:>2} from GPU {g['index']:>2} GPU "
                                 f"instance ID {gi:>2}: In use by another client ({', '.join(busy)})")
        inst["ci_alive"] = False
        return Result(0, f"Successfully destroyed compute instance ID {ci:>2} from GPU {g['index']:>2} GPU "
                         f"instance ID {gi:>2}\n", "")

    def _destroy_gi(self, g, gi):
        inst = next((i for i in g["instances"] if i["gi"] == gi), None)
        if inst is None:
            return Result(1, "", f"Unable to destroy GPU instance ID {gi:>2} from GPU {g['index']:>2}: Not Found")
        if inst["ci_alive"]:
            return Result(1, "", f"Unable to destroy GPU instance ID {gi:>2} from GPU {g['index']:>2}: "
                                 "In use by another client")
        g["instances"].remove(inst)
        return Result(0, f"Successfully destroyed GPU instance ID {gi:>2} from GPU {g['index']:>2}\n", "")

    # ---------------------------------------------------------- MPS
    def _mps(self, args, input_text, env):
        if not self.m["mps"]:
            return Result(127, "", "không tìm thấy lệnh nvidia-cuda-mps-control")
        pipe = env.get("CUDA_MPS_PIPE_DIRECTORY", "/tmp/nvidia-mps")
        daemons = self.m["mps_daemons"]
        if args == ["-d"]:
            if pipe in daemons:
                return Result(1, "", "An instance of this daemon is already running")
            uuid = env.get("CUDA_VISIBLE_DEVICES", "")
            problem = self._device_ok(uuid)
            if problem:
                return Result(1, "", f"MPS: {problem}")
            daemons[pipe] = {"uuid": uuid, "log": env.get("CUDA_MPS_LOG_DIRECTORY", "/var/log/nvidia-mps")}
            return Result(0, "", "")
        if not args and input_text.strip() == "quit":
            if pipe not in daemons:
                return Result(1, "", f"Cannot find MPS control daemon process (pipe {pipe})")
            del daemons[pipe]
            return Result(0, "", "")
        return Result(2, "", f"mô phỏng chưa hỗ trợ: nvidia-cuda-mps-control {' '.join(args)}")

    # ---------------------------------------------------------- docker
    def _docker(self, args, _input, _env):
        if args[:1] == ["run"]:
            return self._docker_run(args[1:])
        if args[:2] == ["rm", "-f"] and len(args) == 3:
            if self.m["containers"].pop(args[2], None) is None:
                return Result(1, "", f"Error response from daemon: No such container: {args[2]}")
            return Result(0, args[2] + "\n", "")
        if args[:2] == ["ps", "-a"]:
            want = next((a.split("=", 1)[1] for a in args if a.startswith("label=")), None)
            rows = [f"{c['labels'].get('gpuctl.service', '')}\tUp (mô phỏng)"
                    for c in self.m["containers"].values()
                    if want is None or f"{want}" == f"gpuctl.project={c['labels'].get('gpuctl.project')}"]
            return Result(0, "\n".join(rows) + ("\n" if rows else ""), "")
        return Result(2, "", f"mô phỏng chưa hỗ trợ: docker {' '.join(args)}")

    def _docker_run(self, args):
        opts = {"labels": {}, "env": {}, "volumes": [], "device": None, "ipc_host": False, "name": None}
        i = 0
        while i < len(args):
            a = args[i]
            if a == "--name":
                opts["name"] = args[i + 1]
            elif a == "--label":
                k, _, v = args[i + 1].partition("=")
                opts["labels"][k] = v
            elif a == "-e":
                k, _, v = args[i + 1].partition("=")
                opts["env"][k] = v
            elif a == "-v":
                opts["volumes"].append(args[i + 1])
            elif a == "--gpus":
                opts["device"] = args[i + 1].split("=", 1)[1] if "=" in args[i + 1] else args[i + 1]
            elif a == "--ipc=host":
                opts["ipc_host"] = True
            elif a in _VALUE_OPTS:
                pass  # --cpus, --memory, -p, ...: bỏ qua cả giá trị đi kèm
            elif a.startswith("-"):
                i += 1  # cờ không có giá trị, như -d hay --rm
                continue
            else:
                break  # tới tên image
            i += 1 if a == "--ipc=host" else 2
        name = opts["name"]
        if name in self.m["containers"]:
            return Result(125, "", f'docker: Error response from daemon: Conflict. The container name "/{name}" '
                                   "is already in use.")
        if opts["device"] and opts["device"] != "all":
            problem = self._device_ok(opts["device"])
            if problem:
                return Result(125, "", f"docker: {problem} (mô phỏng)")
        pipe = opts["env"].get("CUDA_MPS_PIPE_DIRECTORY")
        if pipe:
            daemon = self.m["mps_daemons"].get(pipe)
            mounted = any(v.split(":")[0] == pipe for v in opts["volumes"])
            if daemon is None or daemon["uuid"] != opts["device"] or not mounted or not opts["ipc_host"]:
                return Result(125, "", "docker: client MPS không nối được daemon: cần daemon cho đúng thiết bị, "
                                       "mount thư mục pipe và --ipc=host (mô phỏng)")
        cid = hashlib.sha1(f"{name}{len(self.m['dirs'])}{sorted(self.m['containers'])}".encode()).hexdigest()
        self.m["containers"][name] = {"id": cid, "labels": opts["labels"], "env": opts["env"],
                                      "device": opts["device"]}
        return Result(0, cid + "\n", "")

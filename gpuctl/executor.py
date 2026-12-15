"""Các bước 3 đến 6 của pipeline: bật MIG, tạo instance, khởi động MPS, chạy container; và dọn dẹp.

Lệnh dùng ở đây bám theo tài liệu NVIDIA:
  nvidia-smi -i N -mig 1                       bật MIG (A100 sẽ reset GPU)
  nvidia-smi mig -i N -cgi <profile> -C        tạo GPU instance kèm compute instance mặc định
  nvidia-smi mig -i N -gi G -ci C -dci, -dgi   xóa compute instance rồi GPU instance
  CUDA_VISIBLE_DEVICES=<uuid> CUDA_MPS_PIPE_DIRECTORY=... nvidia-cuda-mps-control -d
                                               một daemon MPS cho mỗi GPU hoặc instance MIG
  echo quit | nvidia-cuda-mps-control          tắt daemon
  docker run --gpus device=<uuid> ...          giao đúng GPU hoặc instance MIG cho container
"""
from __future__ import annotations

import re
import shlex

from .discover import parse_list
from .planner import MPS_MODES
from .shell import describe

MPS_BASE = "/tmp/gpuctl-mps"
# "Successfully created GPU instance ID  2 on GPU  0 using profile MIG 3g.20gb (ID  9)"
GI_CREATED = re.compile(r"created GPU instance ID\s+(\d+)")
# "Successfully created compute instance ID  0 on GPU  0 GPU instance ID  2 using profile ..."
CI_CREATED = re.compile(r"created compute instance ID\s+(\d+)")


class ExecError(RuntimeError):
    pass


def mps_dirs(project, slot_key):
    base = f"{MPS_BASE}/{project}/{slot_key}"
    return f"{base}/pipe", f"{base}/log"


# ------------------------------------------------------------------ MIG
def enable_mig(shell, index):
    shell.run(["nvidia-smi", "-i", str(index), "-mig", "1"], mutate=True)
    res = shell.run(["nvidia-smi", "-i", str(index), "--query-gpu=mig.mode.current",
                     "--format=csv,noheader"], check=False)
    if res.out.strip() != "Enabled":
        raise ExecError(f"GPU {index}: MIG chưa bật xong (đang ở trạng thái chờ). Thường do còn tiến trình "
                        "đang dùng GPU: dừng chúng (kể cả nvidia-persistenced, dcgm), hoặc reset GPU bằng "
                        f"`sudo nvidia-smi -i {index} -r`, rồi chạy lại.")


def disable_mig(shell, index):
    shell.run(["nvidia-smi", "-i", str(index), "-mig", "0"], mutate=True)


def mig_uuids(shell, index):
    devices = parse_list(shell.run(["nvidia-smi", "-L"]).out).get(index, [])
    return {d.uuid for d in devices}


def create_mig_instance(shell, index, profile_id):
    """Tạo một instance và trả về (UUID, GI, CI). UUID tìm bằng cách so danh sách trước và sau."""
    before = mig_uuids(shell, index)
    res = shell.run(["nvidia-smi", "mig", "-i", str(index), "-cgi", str(profile_id), "-C"], mutate=True)
    gi, ci = GI_CREATED.search(res.out), CI_CREATED.search(res.out)
    if not gi or not ci:
        raise ExecError(f"GPU {index}: không đọc được ID instance vừa tạo từ đầu ra:\n{res.out}")
    new = mig_uuids(shell, index) - before
    if len(new) != 1:
        raise ExecError(f"GPU {index}: không xác định được UUID của instance vừa tạo (thấy {len(new)} UUID mới)")
    return new.pop(), int(gi.group(1)), int(ci.group(1))


def destroy_mig_instance(shell, inst):
    i, gi, ci = str(inst["gpu"]), str(inst["gi"]), str(inst["ci"])
    shell.run(["nvidia-smi", "mig", "-i", i, "-gi", gi, "-ci", ci, "-dci"], mutate=True)
    shell.run(["nvidia-smi", "mig", "-i", i, "-gi", gi, "-dgi"], mutate=True)


# ------------------------------------------------------------------ MPS
def mps_start_env(uuid, pipe, log):
    return {"CUDA_VISIBLE_DEVICES": uuid, "CUDA_MPS_PIPE_DIRECTORY": pipe, "CUDA_MPS_LOG_DIRECTORY": log}


def start_mps(shell, uuid, pipe, log):
    shell.makedirs(pipe)
    shell.makedirs(log)
    shell.run(["nvidia-cuda-mps-control", "-d"], env=mps_start_env(uuid, pipe, log), mutate=True)
    if not shell.exists(f"{log}/control.log"):
        raise ExecError(f"daemon MPS cho {uuid} không tạo control.log trong {log}; xem lại quyền và driver")


def stop_mps(shell, pipe):
    shell.run(["nvidia-cuda-mps-control"], input="quit\n", env={"CUDA_MPS_PIPE_DIRECTORY": pipe},
              mutate=True)


# ------------------------------------------------------------------ Docker
def container_name(project, service):
    return f"{project}-{service}"


def docker_run_args(project, svc, assignment=None, slot_uuid=None, pipe=None, gpus_all=False):
    """Lệnh docker run cho một dịch vụ: giới hạn CPU như Docker thường, cộng phần GPU từ kế hoạch."""
    args = ["docker", "run", "-d", "--name", container_name(project, svc.name),
            "--label", f"gpuctl.project={project}", "--label", f"gpuctl.service={svc.name}"]
    if svc.cpus:
        args += ["--cpus", svc.cpus]
    if svc.cpuset:
        args += ["--cpuset-cpus", svc.cpuset]
    if svc.mem_limit:
        args += ["--memory", svc.mem_limit]
    env = dict(svc.environment)
    if assignment:
        args += ["--gpus", "all" if gpus_all else f"device={slot_uuid}"]
        env.update({"GPUCTL_MODE": assignment.mode, "GPUCTL_SLOT": assignment.slot})
        if assignment.sm_percent:
            env["GPUCTL_SM_PERCENT"] = str(assignment.sm_percent)
        if assignment.mem_limit_mib:
            env["GPUCTL_MEMORY_MIB"] = str(assignment.mem_limit_mib)
        if assignment.mode in MPS_MODES:
            args += ["--ipc=host", "-v", f"{pipe}:{pipe}"]   # client nói chuyện với daemon qua thư mục pipe
            env.pop("CUDA_VISIBLE_DEVICES", None)              # client MPS không được đặt biến này
            env["CUDA_MPS_PIPE_DIRECTORY"] = pipe
            if assignment.sm_percent:
                env["CUDA_MPS_ACTIVE_THREAD_PERCENTAGE"] = str(assignment.sm_percent)
            if assignment.mem_limit_mib:
                env["CUDA_MPS_PINNED_DEVICE_MEM_LIMIT"] = f"0={assignment.mem_limit_mib}MB"
    for key, value in env.items():
        args += ["-e", f"{key}={value}"]
    for volume in svc.volumes:
        args += ["-v", volume]
    for port in svc.ports:
        args += ["-p", port]
    if svc.user:
        args += ["--user", svc.user]
    if svc.working_dir:
        args += ["-w", svc.working_dir]
    args += svc.docker_args
    args.append(svc.image)
    if svc.command:
        args += svc.command
    return args


def container_status(shell, project):
    res = shell.run(["docker", "ps", "-a", "--filter", f"label=gpuctl.project={project}",
                     "--format", '{{.Label "gpuctl.service"}}\t{{.Status}}'], check=False)
    status = {}
    for line in res.out.splitlines():
        service, _, text = line.partition("\t")
        if service:
            status[service] = text
    return status


# ------------------------------------------------------------------ up / down
def preview_commands(spec, plan):
    """Các lệnh `up` sẽ chạy, để xem trước (--dry-run). UUID của instance MIG chưa biết nên để chỗ trống."""
    cmds = [f"nvidia-smi -i {i} -mig 1" for i in plan.enable_mig]
    uuid_of = {}
    for slot in sorted((s for s in plan.slots if s.kind == "mig"), key=lambda s: -s.slices):
        cmds.append(f"nvidia-smi mig -i {slot.gpu} -cgi {slot.profile_id} -C    # {slot.key}: {slot.profile_name}")
        uuid_of[slot.key] = f"<UUID-{slot.key}>"
    for slot in plan.slots:
        uuid_of.setdefault(slot.key, slot.uuid)
    for slot in plan.mps_slots():
        pipe, log = mps_dirs(plan.project, slot.key)
        cmds.append(describe(["nvidia-cuda-mps-control", "-d"], mps_start_env(uuid_of[slot.key], pipe, log)))
    for name, svc in spec.services.items():
        a = plan.assignments.get(name)
        pipe = mps_dirs(plan.project, a.slot)[0] if a else None
        cmds.append(shlex.join(docker_run_args(plan.project, svc, a, uuid_of[a.slot] if a else None, pipe,
                                               plan.gpus_all)))
    return cmds


def run_up(spec, plan, shell, store, state, log=print):
    """Thực hiện kế hoạch. Lưu state sau mỗi bước, để `down` dọn được cả khi lỗi giữa chừng."""
    project = plan.project
    state["assignments"] = {n: vars(a) for n, a in plan.assignments.items()}
    state["slots"] = {s.key: {"gpu": s.gpu, "kind": s.kind, "profile": s.profile_name,
                              "fraction": s.fraction, "memory": s.memory} for s in plan.slots}
    store.save(state)

    mig_slots = sorted((s for s in plan.slots if s.kind == "mig"), key=lambda s: -s.slices)
    if mig_slots:
        log("[4/6] Tạo instance MIG (lớn trước, nhỏ sau để đỡ phân mảnh)")
    for slot in mig_slots:
        uuid, gi, ci = create_mig_instance(shell, slot.gpu, slot.profile_id)
        slot.uuid = uuid
        state["mig_instances"].append({"slot": slot.key, "gpu": slot.gpu, "gi": gi, "ci": ci,
                                       "uuid": uuid, "profile": slot.profile_name})
        state["slots"][slot.key]["uuid"] = uuid
        store.save(state)

    mps = plan.mps_slots()
    if mps:
        log("[5/6] Khởi động MPS (mỗi GPU hoặc instance MIG một daemon riêng)")
    for slot in mps:
        pipe, logdir = mps_dirs(project, slot.key)
        start_mps(shell, slot.uuid, pipe, logdir)
        state["mps_daemons"].append({"slot": slot.key, "uuid": slot.uuid, "pipe": pipe, "log": logdir})
        store.save(state)

    log("[6/6] Chạy container")
    for name, svc in spec.services.items():
        a = plan.assignments.get(name)
        slot_uuid = plan.slot(a.slot).uuid if a else None
        pipe = mps_dirs(project, a.slot)[0] if a else None
        res = shell.run(docker_run_args(project, svc, a, slot_uuid, pipe, plan.gpus_all), mutate=True)
        state["containers"].append({"service": name, "name": container_name(project, name),
                                    "id": res.out.strip()[:12]})
        store.save(state)
    return state


def run_down(state, shell, store, keep_mig=False, log=print):
    """Dọn theo thứ tự ngược: container, MPS, instance MIG, rồi trả MIG về trạng thái cũ."""
    problems = []

    def attempt(what, fn, *args):
        try:
            fn(*args)
            return True
        except Exception as exc:  # dọn tiếp phần còn lại dù một bước lỗi
            problems.append(f"{what}: {exc}")
            return False

    def remove_container(name):
        shell.run(["docker", "rm", "-f", name], mutate=True)

    steps = [("containers", lambda c: (f"xóa container {c['name']}", remove_container, c["name"])),
             ("mps_daemons", lambda d: (f"tắt MPS {d['slot']}", stop_mps, shell, d["pipe"])),
             ("mig_instances", lambda m: (f"xóa instance MIG {m['slot']}", destroy_mig_instance, shell, m))]
    if not keep_mig:
        steps.append(("mig_enabled_by_us", lambda i: (f"tắt MIG trên GPU {i}", disable_mig, shell, i)))
    for key, make in steps:
        for item in list(reversed(state[key])):
            if attempt(*make(item)):
                state[key].remove(item)   # dọn xong thì gỡ khỏi state, lần sau không làm lại
    if problems:
        store.save(state)
    else:
        store.delete()
    return problems

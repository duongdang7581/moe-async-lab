"""Giao diện dòng lệnh của gpuctl.

  python -m gpuctl discover                      xem GPU, MIG, MPS của máy
  python -m gpuctl plan   -f gpu-stack.yml       xem kế hoạch, không thay đổi gì
  python -m gpuctl up     -f gpu-stack.yml       dựng: MIG -> MPS -> container
  python -m gpuctl status -f gpu-stack.yml       xem container và giới hạn đang áp
  python -m gpuctl down   -f gpu-stack.yml       dọn sạch, trả GPU về như cũ

Thêm --simulate a100-80gb,rtx4090 (đặt trước tên lệnh) để chạy trên máy giả lập.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .discover import discover
from .executor import ExecError, container_status, enable_mig, preview_commands, run_down, run_up
from .planner import MODES, MPS_MODES, make_plan
from .shell import CommandError, RealShell
from .simulator import PRESETS, SimShell
from .spec import SpecError, load_spec
from .state import StateStore, new_state
from .units import fmt_bytes, fmt_pct


def table(rows, indent="  "):
    widths = [max(len(str(r[i])) for r in rows) for i in range(len(rows[0]))]
    for r in rows:
        print(indent + "  ".join(str(c).ljust(w) for c, w in zip(r, widths)).rstrip())


def stage(n, text):
    print(f"\n[{n}/6] {text}")


def print_inventory(inv, simulated):
    mps = "sẵn sàng" if inv.mps_available else f"không dùng được ({inv.mps_reason()})"
    print(f"  Máy: {inv.os}{' (WSL2)' if inv.wsl else ''}{' - giả lập' if simulated else ''} | "
          f"root: {'có' if inv.is_root else 'không'} | MPS: {mps}")
    for g in inv.gpus:
        if not g.mig_capable:
            mig = "không hỗ trợ"
        elif g.mig_enabled:
            mig = "đang bật"
        else:
            mig = "hỗ trợ, đang tắt" + (" (chờ áp dụng)" if g.mig_pending else "")
        print(f"  GPU {g.index}: {g.name}, {fmt_bytes(g.memory)}, MIG {mig}")
        if g.profiles:
            print("    profile MIG còn tạo được: " + ", ".join(
                f"{p.name} ({p.free}/{p.total})" for p in g.profiles if "+" not in p.name))
        if g.mig_devices:
            print("    instance MIG đang có: " + ", ".join(d.name for d in g.mig_devices))
    for note in inv.notes:
        print(f"  Ghi chú: {note}")


def print_plan(spec, plan):
    rows = [("DỊCH VỤ", "CÁCH CHIA", "Ô", "SM", "VRAM", "CPU/RAM (Docker)")]
    for name, svc in spec.services.items():
        cpu = ", ".join(x for x in (svc.cpus and f"--cpus {svc.cpus}", svc.cpuset and f"--cpuset {svc.cpuset}",
                                    svc.mem_limit and f"--memory {svc.mem_limit}") if x) or "-"
        a = plan.assignments.get(name)
        if not svc.gpu:
            rows.append((name, "không dùng GPU", "-", "-", "-", cpu))
        elif not a:
            rows.append((name, "chờ bật MIG" if plan.deferred else "chưa xếp được", "-",
                         fmt_pct(svc.gpu.sm), fmt_bytes(svc.gpu.memory), cpu))
        else:
            slot = plan.slot(a.slot)
            if a.mode in ("mig", "gpu"):
                sm, mem = fmt_pct(slot.fraction), fmt_bytes(slot.memory)
            else:
                word = "trần" if a.mode in MPS_MODES else "gợi ý"
                of = " của MIG" if slot.kind == "mig" else ""
                sm = f"{word} {a.sm_percent}%{of}" if a.sm_percent else "không trần"
                mem = f"{word} {fmt_bytes(a.mem_limit_mib * 2**20)}" if a.mem_limit_mib else "không trần"
            where = a.slot + (f" ({slot.profile_name})" if slot.profile_name else "")
            rows.append((name, MODES[a.mode], where, sm, mem, cpu))
    table(rows)
    for w in spec.warnings + plan.warnings:
        print(f"  Cảnh báo: {w}")
    for e in plan.errors:
        print(f"  LỖI: {e}")


def confirm(question):
    try:
        return input(f"{question} [y/N] ").strip().lower() in ("y", "yes", "c", "co", "có")
    except EOFError:
        return False


def need_root(inv, what):
    if not inv.is_root:
        raise ExecError(f"{what} cần quyền root. Chạy lại bằng sudo, ví dụ: sudo python3 -m gpuctl ...")


# ------------------------------------------------------------------ các lệnh
def cmd_discover(args, shell):
    print_inventory(discover(shell), shell.simulated)
    return 0


def cmd_plan(args, shell):
    spec = load_spec(args.file)
    inv = discover(shell)
    print_inventory(inv, shell.simulated)
    plan = make_plan(spec, inv)
    print(f"\nKế hoạch cho dự án '{spec.project}':")
    print_plan(spec, plan)
    if plan.errors:
        return 1
    if plan.deferred:
        return 2
    print("\nCác lệnh `up` sẽ chạy:")
    for cmd in preview_commands(spec, plan):
        print(f"  {cmd}")
    return 0


def cmd_up(args, shell):
    spec = load_spec(args.file)
    store = StateStore(spec.base_dir, spec.project)
    if store.load():
        raise ExecError(f"dự án '{spec.project}' đang chạy ({store.path}). Chạy `gpuctl down` trước.")

    stage(1, "Dò phần cứng")
    inv = discover(shell)
    print_inventory(inv, shell.simulated)
    stage(2, "Lập kế hoạch")
    plan = make_plan(spec, inv)
    state = new_state(spec.project, spec.path, shell.simulated)

    if plan.enable_mig and not plan.errors:
        stage(3, f"Bật MIG trên GPU {', '.join(map(str, plan.enable_mig))}")
        if args.dry_run or not args.enable_mig:
            print_plan(spec, plan)
            if args.dry_run and args.enable_mig:
                print("\n  --dry-run không bật MIG, nên chưa chọn được kích thước instance. Lệnh đầu tiên `up` sẽ chạy:")
                for index in plan.enable_mig:
                    print(f"    nvidia-smi -i {index} -mig 1")
                print("  Các bước sau được lập lại sau khi MIG bật. Muốn xem trước trọn vẹn, chạy thử với --simulate.")
                return 0
            print("\n  Cần bật MIG trước khi xếp được instance. Thêm --enable-mig để gpuctl tự bật.\n"
                  "  Lưu ý: trên A100 việc này reset GPU, nên mọi tiến trình đang dùng GPU đó phải dừng trước.")
            return 2
        need_root(inv, "Bật MIG")
        for index in plan.enable_mig:
            enable_mig(shell, index)
            state["mig_enabled_by_us"].append(index)
            store.save(state)  # để `down` biết mà tắt lại
        inv = discover(shell)
        plan = make_plan(spec, inv)
        print("  Kế hoạch sau khi bật MIG:")
    else:
        stage(3, "Bật MIG: không cần")

    print_plan(spec, plan)
    if plan.errors:
        print("\nDừng vì kế hoạch còn lỗi." + (" MIG đã bật; chạy `gpuctl down` để tắt lại."
                                             if state["mig_enabled_by_us"] else ""))
        return 1
    if args.dry_run:
        print("\nCác lệnh sẽ chạy (--dry-run, chưa chạy gì):")
        for cmd in preview_commands(spec, plan):
            print(f"  {cmd}")
        return 0
    if plan.needs_root():
        need_root(inv, "Tạo instance MIG và chạy daemon MPS")
    if not args.yes and not confirm("\nTiến hành?"):
        print("Đã hủy." + (" MIG đã bật; chạy `gpuctl down` để tắt lại." if state["mig_enabled_by_us"] else ""))
        return 1
    try:
        run_up(spec, plan, shell, store, state, log=print)
    except (ExecError, CommandError) as exc:
        print(f"\nLỖI: {exc}\nĐã dừng giữa chừng. Những gì đã tạo được ghi trong {store.path}; "
              "chạy `gpuctl down` để dọn.")
        return 1
    print(f"\nXong. Xem: python -m gpuctl{' --simulate ' + args.simulate if args.simulate else ''} status "
          f"-f {args.file}")
    return 0


def cmd_status(args, shell):
    spec = load_spec(args.file)
    state = StateStore(spec.base_dir, spec.project).load()
    if not state:
        print(f"Dự án '{spec.project}' chưa chạy.")
        return 0
    print(f"Dự án '{spec.project}' dựng lúc {state['created']}{' (giả lập)' if state['simulated'] else ''}")
    running = container_status(shell, spec.project)
    uuids = {m["slot"]: m["uuid"] for m in state["mig_instances"]}
    gpu_uuids = {g.index: g.uuid for g in discover(shell).gpus}
    rows = [("DỊCH VỤ", "CONTAINER", "CÁCH CHIA", "Ô", "THIẾT BỊ", "TRẦN SM", "TRẦN VRAM")]
    for c in state["containers"]:
        a = state["assignments"].get(c["service"])
        if a:
            slot = state["slots"][a["slot"]]
            device = uuids.get(a["slot"]) or gpu_uuids.get(slot["gpu"], "?")
            if a["mode"] in ("mig", "gpu"):   # phần cứng riêng: trần chính là kích thước ô
                sm, mem = f"{fmt_pct(slot['fraction'])} (riêng)", f"{fmt_bytes(slot['memory'])} (riêng)"
            else:
                sm = f"{a['sm_percent']}%" if a["sm_percent"] else "-"
                mem = f"{a['mem_limit_mib']} MiB" if a["mem_limit_mib"] else "-"
            rows.append((c["service"], running.get(c["service"], "không thấy"), MODES[a["mode"]], a["slot"],
                         device[:16] + "...", sm, mem))
        else:
            rows.append((c["service"], running.get(c["service"], "không thấy"), "không dùng GPU", "-", "-", "-", "-"))
    table(rows)
    if state["mps_daemons"]:
        print("  Daemon MPS: " + ", ".join(f"{d['slot']} ({d['pipe']})" for d in state["mps_daemons"]))
    res = shell.run(["nvidia-smi", "--query-gpu=index,memory.used,memory.total", "--format=csv,noheader,nounits"],
                    check=False)
    for line in res.out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 3:
            print(f"  GPU {parts[0]}: đang dùng {parts[1]} / {parts[2]} MiB")
    return 0


def cmd_down(args, shell):
    spec = load_spec(args.file)
    store = StateStore(spec.base_dir, spec.project)
    state = store.load()
    if not state:
        print(f"Dự án '{spec.project}' không có gì để dọn.")
        return 0
    print(f"Dọn dự án '{spec.project}':")
    problems = run_down(state, shell, store, keep_mig=args.keep_mig)
    if problems:
        print("\nCòn lỗi khi dọn (đã giữ lại state để chạy `down` lần nữa):")
        for p in problems:
            print(f"  - {p}")
        return 1
    print("Đã dọn sạch.")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(prog="gpuctl", description="Quản lý GPU cho container giống Docker quản lý CPU, "
                                                             "dùng MIG và MPS.")
    ap.add_argument("--simulate", metavar="MAY", help=f"chạy trên máy giả lập: {', '.join(PRESETS)}, "
                                                      "ghép bằng dấu phẩy, ví dụ a100-80gb,rtx4090")
    ap.add_argument("-v", "--verbose", action="store_true", help="in cả các lệnh chỉ đọc")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("discover", help="xem GPU, MIG, MPS của máy")
    parsers = {name: sub.add_parser(name, help=text) for name, text in [
        ("plan", "xem kế hoạch xếp chỗ, không thay đổi gì"),
        ("up", "dựng: bật MIG, tạo instance, chạy MPS, chạy container"),
        ("status", "xem container và giới hạn GPU đang áp"),
        ("down", "dọn: container, MPS, instance MIG, trả MIG về như cũ")]}
    for p in parsers.values():
        p.add_argument("-f", "--file", default="gpu-stack.yml", help="file khai báo (mặc định gpu-stack.yml)")
    parsers["up"].add_argument("--enable-mig", action="store_true", help="cho phép bật MIG (A100 sẽ reset GPU)")
    parsers["up"].add_argument("--dry-run", action="store_true", help="chỉ in các lệnh sẽ chạy")
    parsers["up"].add_argument("-y", "--yes", action="store_true", help="không hỏi xác nhận")
    parsers["down"].add_argument("--keep-mig", action="store_true", help="giữ MIG ở trạng thái bật")
    args = ap.parse_args(argv)

    base = Path(args.file).resolve().parent if getattr(args, "file", None) else Path.cwd()
    try:
        shell = SimShell(args.simulate, base) if args.simulate else RealShell(verbose=args.verbose)
        shell.verbose = args.verbose
        handler = {"discover": cmd_discover, "plan": cmd_plan, "up": cmd_up, "status": cmd_status,
                   "down": cmd_down}[args.cmd]
        return handler(args, shell)
    except (SpecError, ExecError, CommandError, ValueError) as exc:
        print(f"Lỗi: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130

"""Tải GPU để kiểm chứng giới hạn mà gpuctl đặt cho container.

Mỗi giây in số TFLOPS đạt được. Với --probe-memory, thử xin VRAM từng khối tới khi bị chặn,
để thấy trần VRAM có được cưỡng chế thật không.

Chạy trong container do gpuctl dựng, ví dụ: python gpu_burn.py --seconds 60 --probe-memory
"""
import argparse
import os
import time

import torch


def describe_limits():
    mode = os.environ.get("GPUCTL_MODE", "không qua gpuctl")
    sm = os.environ.get("CUDA_MPS_ACTIVE_THREAD_PERCENTAGE") or os.environ.get("GPUCTL_SM_PERCENT") or "100"
    mem = os.environ.get("GPUCTL_MEMORY_MIB")
    return mode, sm, mem


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seconds", type=float, default=30)
    ap.add_argument("--size", type=int, default=4096, help="kích thước ma trận vuông")
    ap.add_argument("--probe-memory", action="store_true", help="thử xin VRAM tới khi bị chặn")
    args = ap.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("Không thấy GPU trong container.")
    name = os.environ.get("GPUCTL_SLOT", "gpu")
    mode, sm, mem = describe_limits()
    props = torch.cuda.get_device_properties(0)
    free, total = torch.cuda.mem_get_info()
    print(f"[{name}] {props.name}: CUDA thấy {props.multi_processor_count} SM, VRAM trống {free / 2**30:.1f}"
          f"/{total / 2**30:.1f} GiB | chế độ {mode} | trần SM {sm}% | trần VRAM {mem or 'không'} MiB",
          flush=True)
    if mem and mode in ("timeslice", "mig+timeslice"):
        # chia thời gian không có trần cứng: tự giới hạn bộ cấp phát của PyTorch cho đúng phần được chia
        torch.cuda.set_per_process_memory_fraction(min(1.0, int(mem) * 2**20 / props.total_memory))
        print(f"[{name}] chia thời gian: tự giới hạn PyTorch ở {mem} MiB (chỉ là tự giác)", flush=True)

    n = args.size
    a = torch.randn(n, n, device="cuda", dtype=torch.float16)
    b = torch.randn(n, n, device="cuda", dtype=torch.float16)
    c = torch.empty(n, n, device="cuda", dtype=torch.float16)
    end = time.time() + args.seconds
    t_last, count, history = time.time(), 0, []
    while time.time() < end:
        torch.mm(a, b, out=c)
        count += 1
        if count % 10 == 0:
            torch.cuda.synchronize()
            now = time.time()
            if now - t_last >= 1.0:
                tflops = count * 2 * n**3 / (now - t_last) / 1e12
                history.append(tflops)
                print(f"[{name}] {tflops:6.1f} TFLOPS", flush=True)
                t_last, count = now, 0
    if history:
        print(f"[{name}] trung bình {sum(history) / len(history):.1f} TFLOPS", flush=True)

    if args.probe_memory:
        del a, b, c
        torch.cuda.empty_cache()
        blocks, step = [], 256 * 2**20
        try:
            while True:
                blocks.append(torch.empty(step, dtype=torch.uint8, device="cuda"))
        except RuntimeError:  # gồm torch.cuda.OutOfMemoryError
            pass
        got = len(blocks) * step / 2**20
        print(f"[{name}] xin được {got:.0f} MiB VRAM trước khi bị chặn (trần khai báo: {mem or 'không'} MiB)",
              flush=True)


if __name__ == "__main__":
    main()

"""Kiểm tra container có dùng được GPU NVIDIA không, và GPU làm việc bất đồng bộ tốt tới đâu.

  1. GPU nhìn thấy từ trong container: tên, bộ nhớ, driver, bản CUDA của PyTorch,
     và bản PyTorch này có mã chạy cho GPU đó không
  2. Tốc độ nhân ma trận (TFLOPS) với FP32 và FP16
  3. Băng thông chép RAM -> GPU: bộ nhớ thường so với bộ nhớ ghim (pinned)
  4. Chép và tính cùng lúc bằng 2 CUDA stream (bất đồng bộ ngay trên phần cứng GPU)
  5. Chạy mô hình MoE của thí nghiệm 1 bằng PyTorch, đối chiếu với bản numpy

Chạy:   python gpu_check.py
        python gpu_check.py --device cpu    # chạy thử trên máy không có GPU (số đo không có ý nghĩa)
Kết quả được lưu thêm vào results/gpu_check.json để gửi cho người khác xem.
"""
import argparse
import contextlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

from moe_core import MoEConfig, expert_weights, gate_weights, make_tokens, mixer_weights, reference_forward

HERE = Path(__file__).resolve().parent
MiB = 2**20

NO_GPU_HELP = """Không thấy GPU nào từ trong container. Kiểm tra lần lượt:
  - Máy thật đã cài driver NVIDIA, và lệnh nvidia-smi chạy được ở máy thật.
  - Windows: Docker Desktop đang dùng WSL 2 backend, và đã chạy `wsl --update`.
  - Linux: đã cài NVIDIA Container Toolkit và chạy `sudo nvidia-ctk runtime configure --runtime=docker`.
  - Container được chạy kèm GPU: dùng `docker compose -f docker-compose.gpu.yml run --rm gpu`
    hoặc `docker run --gpus all ...`.
  - Driver đủ mới cho bản CUDA của image: cu132 cần driver >= 580, cu126 cần driver >= 525."""


class Device:
    """Gói các thao tác riêng của CUDA, để script vẫn chạy thử được trên CPU."""

    def __init__(self, name):
        self.name = name
        self.cuda = name.startswith("cuda")

    def sync(self):
        if self.cuda:
            torch.cuda.synchronize()  # chờ mọi stream trên GPU chạy xong

    def new_stream(self):
        return torch.cuda.Stream() if self.cuda else None

    def use(self, stream):
        return torch.cuda.stream(stream) if self.cuda else contextlib.nullcontext()

    def pinned(self, nbytes):
        return torch.empty(nbytes, dtype=torch.uint8, pin_memory=self.cuda)

    def timed(self, fn, repeat=1):
        """Thời gian trung bình (giây) mỗi lần gọi fn(), tính cả lúc chờ GPU làm xong."""
        self.sync()
        t0 = time.perf_counter()
        for _ in range(repeat):
            fn()
        self.sync()
        return (time.perf_counter() - t0) / repeat


# ---------------------------------------------------------------- 1. thông tin GPU
def arch_supported(cap, arch_list):
    """Bản PyTorch có mã chạy được cho GPU có compute capability `cap` không."""
    major, minor = cap
    for arch in arch_list:
        kind, _, num = arch.partition("_")
        digits = "".join(ch for ch in num if ch.isdigit())
        if not digits:
            continue
        a_major, a_minor = divmod(int(digits), 10)
        if kind == "sm" and a_major == major and a_minor <= minor:
            return True  # mã máy chạy được trên GPU cùng thế hệ, đời bằng hoặc mới hơn
        if kind == "compute" and (a_major, a_minor) <= (major, minor):
            return True  # mã PTX, driver dịch lại được cho GPU mới hơn
    return False


def suggest_flavor(cap):
    if tuple(cap) < (7, 5):
        return "GPU này đời Maxwell/Pascal/Volta: sửa TORCH_CUDA=cu126 trong file .env rồi build lại."
    if tuple(cap) >= (10, 0):
        return "GPU này đời Blackwell: cần TORCH_CUDA=cu132 (sửa file .env, build lại) và driver NVIDIA >= 580."
    return ("Dùng TORCH_CUDA=cu132 với driver NVIDIA >= 580. Nếu chưa cập nhật được driver thì sửa"
            " TORCH_CUDA=cu126 trong file .env rồi build lại.")


def driver_version():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    lines = out.stdout.strip().splitlines()
    return lines[0].strip() if out.returncode == 0 and lines else None


def check_gpu(report, explain=True):
    report["torch"] = torch.__version__
    report["torch_cuda"] = torch.version.cuda
    print(f"PyTorch {torch.__version__} | CUDA trong PyTorch: {torch.version.cuda or 'không có (bản CPU)'}"
          f" | Python {platform.python_version()}")
    if not torch.cuda.is_available():
        print(NO_GPU_HELP if explain else "Không thấy GPU.")
        report["gpu_ok"] = False
        return False

    drv = driver_version()
    report["driver"] = drv
    print(f"Driver NVIDIA: {drv or 'không đọc được (container thiếu nvidia-smi, không sao)'}")
    gpus = []
    for i in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(i)
        gpus.append({"index": i, "name": p.name, "memory_gib": round(p.total_memory / 2**30, 1),
                     "capability": f"{p.major}.{p.minor}", "sm_count": p.multi_processor_count})
        print(f"  GPU {i}: {p.name} | {p.total_memory / 2**30:.1f} GiB | compute capability "
              f"{p.major}.{p.minor} | {p.multi_processor_count} SM")
    report["gpus"] = gpus

    cap = torch.cuda.get_device_capability(0)
    archs = torch.cuda.get_arch_list()
    report["arch_list"] = archs
    print(f"  Bản PyTorch này có mã cho: {' '.join(archs)}")
    if not arch_supported(cap, archs):
        print(f"  CẢNH BÁO: GPU 0 (compute capability {cap[0]}.{cap[1]}) không có trong danh sách trên.")
        print("  " + suggest_flavor(cap))
    try:
        value = (torch.arange(8, device="cuda", dtype=torch.float32) * 2).sum().item()
        if value != 56.0:
            raise RuntimeError(f"kết quả sai: {value} thay vì 56")
    except Exception as exc:  # in nguyên lỗi để dễ tra cứu
        print(f"  LỖI khi chạy thử trên GPU: {exc}")
        print("  " + suggest_flavor(cap))
        report["gpu_ok"] = False
        return False
    print("  Chạy thử một phép tính trên GPU: OK")
    report["gpu_ok"] = True
    return True


# ---------------------------------------------------------------- 2. nhân ma trận
def bench_matmul(dev, n, report):
    rows = {}
    for label, dtype in (("FP32", torch.float32), ("FP16", torch.float16)):
        if dtype == torch.float16 and not dev.cuda:
            continue  # CPU tính FP16 rất chậm, bỏ qua
        a = torch.randn(n, n, device=dev.name, dtype=dtype)
        b = torch.randn(n, n, device=dev.name, dtype=dtype)
        dev.timed(lambda: a @ b, repeat=3)  # chạy nháp
        sec = dev.timed(lambda: a @ b, repeat=10)
        tflops = 2 * n**3 / sec / 1e12
        rows[label] = round(tflops, 2)
        print(f"  {label}: {tflops:6.1f} TFLOPS   (ma trận {n}x{n}, {sec * 1000:.2f} ms mỗi lần)")
    report["matmul_tflops"] = rows


# ---------------------------------------------------------------- 3. chép RAM -> GPU
def bench_h2d(dev, nbytes, report):
    dst = torch.empty(nbytes, dtype=torch.uint8, device=dev.name)
    sources = {"thường": torch.empty(nbytes, dtype=torch.uint8)}
    try:
        sources["ghim (pinned)"] = dev.pinned(nbytes)
    except RuntimeError as exc:  # WSL2 giới hạn bộ nhớ ghim
        print(f"  Không cấp được {nbytes // MiB} MB bộ nhớ ghim: {exc}")
    rows = {}
    for label, src in sources.items():
        dev.timed(lambda: dst.copy_(src, non_blocking=True))  # chạy nháp
        sec = dev.timed(lambda: dst.copy_(src, non_blocking=True), repeat=5)
        rows[label] = round(nbytes / sec / 1e9, 2)
        print(f"  Bộ nhớ {label:<14}: {nbytes / sec / 1e9:6.1f} GB/s   ({nbytes // MiB} MB mỗi lần)")
    report["h2d_gbps"] = rows


# ---------------------------------------------------------------- 4. chép + tính cùng lúc
def bench_overlap(dev, nbytes, n, report):
    """Chép RAM -> GPU trên một stream, nhân ma trận trên stream khác: có chạy chồng được không?"""
    try:
        src = dev.pinned(nbytes)  # chép bất đồng bộ chỉ thật sự chạy song song khi nguồn là bộ nhớ ghim
    except RuntimeError as exc:
        print(f"  Bỏ qua: không cấp được bộ nhớ ghim ({exc})")
        return
    dst = torch.empty(nbytes, dtype=torch.uint8, device=dev.name)
    dtype = torch.float16 if dev.cuda else torch.float32
    a = torch.randn(n, n, device=dev.name, dtype=dtype)
    b = torch.randn(n, n, device=dev.name, dtype=dtype)
    c = torch.empty(n, n, device=dev.name, dtype=dtype)

    def copy():
        dst.copy_(src, non_blocking=True)

    def matmul():
        torch.mm(a, b, out=c)

    dev.timed(copy)
    dev.timed(matmul)  # chạy nháp
    t_copy = dev.timed(copy, repeat=3)
    k = max(1, round(t_copy / dev.timed(matmul, repeat=3)))  # số phép nhân để thời gian tính ~ thời gian chép

    def compute():
        for _ in range(k):
            matmul()

    copy_stream, compute_stream = dev.new_stream(), dev.new_stream()

    def serial():  # cùng một stream: xong chép mới tới tính
        copy()
        compute()

    def overlapped():  # hai stream: bộ chép (copy engine) và các SM làm việc cùng lúc
        with dev.use(copy_stream):
            copy()
        with dev.use(compute_stream):
            compute()

    rounds = 5
    t_compute = dev.timed(compute, repeat=rounds)
    t_serial = dev.timed(serial, repeat=rounds)
    t_overlap = dev.timed(overlapped, repeat=rounds)
    shorter = min(t_copy, t_compute)
    hidden = min(max((t_serial - t_overlap) / shorter, 0.0), 1.0) if shorter > 0 else 0.0
    print(f"  Chỉ chép {nbytes // MiB} MB: {t_copy * 1000:6.1f} ms | chỉ tính ({k} phép nhân {n}x{n}):"
          f" {t_compute * 1000:6.1f} ms")
    print(f"  Nối tiếp trên 1 stream:  {t_serial * 1000:6.1f} ms")
    print(f"  Chồng lên nhau, 2 stream: {t_overlap * 1000:6.1f} ms  -> giấu được {hidden:.0%} thời gian của việc ngắn hơn")
    report["overlap"] = {"copy_ms": round(t_copy * 1000, 2), "compute_ms": round(t_compute * 1000, 2),
                         "serial_ms": round(t_serial * 1000, 2), "overlap_ms": round(t_overlap * 1000, 2),
                         "hidden_fraction": round(hidden, 3)}


# ---------------------------------------------------------------- 5. MoE bằng PyTorch
def rms_norm(x, eps=1e-6):
    return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)


def load_weights(cfg, device):
    def to(arr):
        return torch.from_numpy(np.ascontiguousarray(arr)).to(device)

    layers = []
    for layer in range(cfg.n_layers):
        wa, wo = mixer_weights(cfg, layer)
        experts = [tuple(to(w) for w in expert_weights(cfg, layer, e)) for e in range(cfg.n_experts)]
        layers.append((to(wa), to(wo), to(gate_weights(cfg, layer)), experts))
    return layers


def torch_moe_forward(cfg, x, layers):
    """Cùng mô hình với moe_core.reference_forward, viết bằng PyTorch.

    Token được xếp theo expert (sort) để mỗi expert tính một khối liền nhau,
    giống cách các hệ MoE thật gom token trước khi gọi kernel.
    """
    k = cfg.top_k
    for wa, wo, wg, experts in layers:
        x = x + torch.tanh(rms_norm(x) @ wa) @ wo
        hn = rms_norm(x)
        top_val, top_idx = torch.topk(hn @ wg, k, dim=1)
        gate = torch.softmax(top_val, dim=1)
        flat = top_idx.reshape(-1)                     # (số token * k,)
        order = torch.argsort(flat, stable=True)       # gom các lượt chọn theo expert
        tok, slot = order // k, order % k
        counts = torch.bincount(flat, minlength=cfg.n_experts).tolist()  # 1 lần đồng bộ mỗi lớp
        out = torch.zeros_like(hn)
        start = 0
        for e, cnt in enumerate(counts):
            if cnt:
                t, s = tok[start:start + cnt], slot[start:start + cnt]
                w1, w2 = experts[e]
                y = torch.relu(hn[t] @ w1) @ w2
                out.index_add_(0, t, gate[t, s].unsqueeze(1) * y)
            start += cnt
        x = x + out
    return x


def check_moe(dev, report):
    cfg = MoEConfig()
    x_np = make_tokens(cfg, 1024)
    ref = reference_forward(cfg, x_np)  # lần đầu sinh luôn trọng số
    t_numpy = min(Device("cpu").timed(lambda: reference_forward(cfg, x_np)) for _ in range(3))

    layers = load_weights(cfg, dev.name)
    x = torch.from_numpy(x_np).to(dev.name)
    with torch.inference_mode():
        torch_moe_forward(cfg, x, layers)  # chạy nháp
        t_torch = min(dev.timed(lambda: torch_moe_forward(cfg, x, layers)) for _ in range(5))
        y = torch_moe_forward(cfg, x, layers).cpu().numpy()

    err = np.abs(y - ref)
    off_tokens = int((err.max(axis=1) > 1e-3).sum())
    print(f"  {cfg}, 1024 token")
    print(f"  numpy trên CPU: {t_numpy * 1000:7.1f} ms | PyTorch trên {dev.name}: {t_torch * 1000:7.1f} ms"
          f"  ({t_numpy / t_torch:.1f}x)")
    print(f"  Sai số lớn nhất so với numpy: {err.max():.1e}", end="")
    if off_tokens:
        print(f"  ({off_tokens}/1024 token lệch: làm tròn số thực làm router chọn expert khác ở ranh giới)")
    else:
        print("  -> kết quả khớp")
    report["moe"] = {"numpy_ms": round(t_numpy * 1000, 2), "torch_ms": round(t_torch * 1000, 2),
                     "device": dev.name, "max_abs_err": float(err.max()), "tokens_off": off_tokens}


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--out", default=str(HERE / "results" / "gpu_check.json"))
    args = ap.parse_args()

    report = {"torch_cuda_flavor": os.environ.get("TORCH_CUDA")}
    out = Path(args.out)

    def save():
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2, ensure_ascii=False))
        print(f"\nĐã lưu {out}")

    print("== 1. GPU nhìn thấy từ trong container ==")
    gpu_ok = check_gpu(report, explain=args.device != "cpu")
    name = args.device if args.device != "auto" else ("cuda" if gpu_ok else None)
    if name is None or (name == "cuda" and not gpu_ok):
        save()
        sys.exit(1)

    dev = Device(name)
    if not dev.cuda:
        print("\n(Đang chạy thử trên CPU: các số đo bên dưới không nói gì về GPU.)")
    report["device"] = name

    print("\n== 2. Tốc độ nhân ma trận ==")
    bench_matmul(dev, 4096 if dev.cuda else 1024, report)
    print("\n== 3. Băng thông chép RAM -> GPU ==")
    bench_h2d(dev, (128 if dev.cuda else 32) * MiB, report)
    print("\n== 4. Chép và tính cùng lúc bằng 2 CUDA stream ==")
    bench_overlap(dev, (128 if dev.cuda else 16) * MiB, 2048 if dev.cuda else 256, report)
    print("\n== 5. Mô hình MoE của lab: PyTorch so với numpy ==")
    check_moe(dev, report)
    save()


if __name__ == "__main__":
    main()

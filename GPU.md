# Chạy MoE Async Lab trong container có GPU NVIDIA

Container **không chứa driver**. Driver NVIDIA nằm ở máy thật. Khi container chạy kèm GPU,
Docker Desktop (Windows) hoặc NVIDIA Container Toolkit (Linux) gắn driver vào container.
Bên trong container chỉ có Python, PyTorch và các thư viện CUDA.

```
Máy thật: driver NVIDIA
 └─ Docker Desktop + WSL 2 (Windows)   hoặc   Docker + NVIDIA Container Toolkit (Linux)
     └─ container moe-async-lab-gpu: Python 3.12 + PyTorch 2.14.1 + thư viện CUDA
```

| File | Vai trò |
|---|---|
| `Dockerfile.gpu` | Image Python + PyTorch có CUDA + numpy + mã của lab |
| `docker-compose.gpu.yml` | Dịch vụ `gpu` được cấp mọi GPU của máy |
| `.env` | Chọn bản CUDA: `TORCH_CUDA=cu132` (mặc định) hoặc `cu126` |
| `gpu_check.py` | Kiểm tra GPU từ trong container và đo các con số liên quan tới bất đồng bộ |

## Bước 0: Xem GPU, driver và chọn bản CUDA

Mở PowerShell (Windows) hoặc terminal (Linux) và chạy `nvidia-smi`. Dòng đầu cho biết
**Driver Version**, bảng bên dưới cho biết tên GPU. Sau đó chọn `TORCH_CUDA` trong file `.env`:

| GPU của bạn | `TORCH_CUDA` | Driver tối thiểu |
|---|---|---|
| GTX 16xx, RTX 20xx, RTX 30xx, RTX 40xx, RTX 50xx | `cu132` (mặc định) | 580 |
| GTX 9xx, GTX 10xx, Titan V (Maxwell, Pascal, Volta) | `cu126` | 525 |
| GPU từ GTX 16xx trở lên (trừ RTX 50xx), nhưng driver chỉ từ 525 đến 579 | `cu126`, hoặc cập nhật driver để dùng `cu132` | 525 |

Vì sao chọn PyTorch 2.14.1: đây là bản cuối cùng còn có gói CUDA 12.6 cho GPU đời
Maxwell/Pascal/Volta. Từ PyTorch 2.15, các GPU này phải tự build PyTorch từ mã nguồn.
CUDA 13 chỉ hỗ trợ từ Turing (GTX 16xx, RTX 20xx) trở lên và cần driver từ 580.

## Bước 1a: Windows 10/11 với Docker Desktop

1. Cài hoặc cập nhật driver NVIDIA cho **Windows** (từ nvidia.com/drivers hoặc NVIDIA App).
   **Không** cài driver NVIDIA bên trong WSL.
2. Mở PowerShell: `wsl --install` (nếu chưa có WSL), rồi `wsl --update`.
3. Cài Docker Desktop. Vào Settings → General, bật **Use the WSL 2 based engine**.
4. Kiểm tra Docker đã thấy GPU:

   ```powershell
   docker run --rm -it --gpus=all nvcr.io/nvidia/k8s/cuda-sample:nbody nbody -gpu -benchmark
   ```

   Nếu kết quả in ra tên GPU của bạn là được.

## Bước 1b: Linux (Ubuntu/Debian)

1. Cài driver: `sudo ubuntu-drivers install`, khởi động lại máy, rồi chạy thử `nvidia-smi`.
2. Cài Docker Engine theo https://docs.docker.com/engine/install/
3. Cài NVIDIA Container Toolkit:

   ```bash
   sudo apt-get update && sudo apt-get install -y --no-install-recommends ca-certificates curl gnupg2
   curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | \
     sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg \
     && curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list | \
     sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | \
     sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list
   sudo apt-get update
   sudo apt-get install -y nvidia-container-toolkit
   sudo nvidia-ctk runtime configure --runtime=docker
   sudo systemctl restart docker
   ```

4. Kiểm tra: `sudo docker run --rm --runtime=nvidia --gpus all ubuntu nvidia-smi`
   phải in ra bảng giống `nvidia-smi` trên máy thật.

## Bước 2: Build và chạy container của lab

Trong thư mục `moe-async-lab`:

```bash
docker compose -f docker-compose.gpu.yml build     # lần đầu tải PyTorch + CUDA, image vài GB
docker compose -f docker-compose.gpu.yml run --rm gpu
```

Nếu không dùng Compose:

```bash
docker build -f Dockerfile.gpu --build-arg TORCH_CUDA=cu132 -t moe-async-lab-gpu .
docker run --rm --gpus all -v "$(pwd)/results:/app/results" moe-async-lab-gpu      # Linux
docker run --rm --gpus all -v "${PWD}/results:/app/results" moe-async-lab-gpu      # PowerShell
```

## Đọc kết quả `gpu_check.py`

1. **GPU nhìn thấy từ trong container**: tên GPU, bộ nhớ, compute capability, driver. Nếu có
   dòng CẢNH BÁO về kiến trúc thì làm theo gợi ý (thường là đổi `TORCH_CUDA` rồi build lại).
2. **Nhân ma trận**: số TFLOPS FP32 và FP16. GPU có Tensor Core (dòng RTX) thường cho FP16
   cao hơn FP32 nhiều lần.
3. **Chép RAM → GPU**: bộ nhớ ghim (pinned) thường nhanh hơn bộ nhớ thường. Quan trọng hơn,
   chỉ khi chép từ bộ nhớ ghim thì việc chép mới thật sự chạy song song được với việc tính.
4. **Chép và tính cùng lúc bằng 2 CUDA stream**: con số "giấu được X%" càng gần 100% thì bộ
   chép (copy engine) và các nhân tính của GPU càng làm việc song song tốt. Đây chính là nền
   phần cứng của kỹ thuật nạp trước expert ở thí nghiệm 2.
5. **MoE bằng PyTorch**: chạy lại mô hình của thí nghiệm 1 trên GPU, so tốc độ với numpy
   trên CPU và kiểm tra kết quả khớp nhau.

Mọi con số được lưu vào `results/gpu_check.json`.

Các thí nghiệm cũ vẫn chạy được trong container này, nhưng vẫn tính bằng numpy trên CPU:

```bash
docker compose -f docker-compose.gpu.yml run --rm gpu python offload_prefetch.py
docker compose -f docker-compose.gpu.yml run --rm gpu python router.py --spawn 4
```

## Lỗi thường gặp

| Bạn thấy | Nguyên nhân | Cách sửa |
|---|---|---|
| `could not select device driver ... with capabilities: [[gpu]]` | Docker chưa biết cách gắn GPU | Linux: làm lại bước 1b.3. Windows: bật WSL 2 backend, chạy `wsl --update` |
| `gpu_check.py` báo "Không thấy GPU nào" | Container chạy không kèm GPU, hoặc lệnh kiểm tra ở bước 1 chưa chạy được | Chạy đúng lệnh có `-f docker-compose.gpu.yml`. Làm lại bước 1 cho tới khi lệnh kiểm tra chạy được |
| `no kernel image is available for execution on the device`, hoặc CẢNH BÁO kiến trúc | Bản CUDA không có mã cho GPU của bạn | Đổi `TORCH_CUDA` trong `.env` theo bảng ở bước 0, rồi build lại |
| `The NVIDIA driver on your system is too old` hoặc `CUDA driver version is insufficient` | Driver cũ hơn bản CUDA trong image | Cập nhật driver, hoặc chuyển sang `cu126` |
| Không cấp được bộ nhớ ghim (thường trên WSL 2) | WSL 2 giới hạn bộ nhớ ghim | Script tự bỏ qua phần đó. Đóng bớt ứng dụng rồi chạy lại |
| Dùng macOS | Docker trên Mac không có GPU NVIDIA | Dùng máy Windows/Linux có GPU NVIDIA, hoặc máy chủ GPU |

## Nguồn

- Docker Desktop GPU: https://docs.docker.com/desktop/features/gpu/
- GPU trong Compose: https://docs.docker.com/compose/how-tos/gpu-support/
- Cài NVIDIA Container Toolkit: https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html
- Lệnh kiểm tra của NVIDIA: https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/sample-workload.html
- CUDA trên WSL: https://docs.nvidia.com/cuda/wsl-user-guide/index.html
- Các bản PyTorch và lệnh cài: https://pytorch.org/get-started/previous-versions/
- PyTorch ngừng gói CUDA 12.6 từ 2.15: https://dev-discuss.pytorch.org/t/notice-cuda-12-6-wheels-will-no-longer-be-published-from-pytorch-2-15-drops-maxwell-pascal-volta/3432
- Driver tối thiểu cho CUDA 13.x và 12.x: https://docs.nvidia.com/cuda/archive/13.2.0/cuda-toolkit-release-notes/

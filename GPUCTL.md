# gpuctl: quản lý GPU cho container giống Docker quản lý CPU

Với CPU, Docker có `--cpus`, `--cpuset-cpus`, `--memory`. Với GPU, Docker chỉ có `--gpus`, tức giao
nguyên chiếc. `gpuctl` thêm khối `gpu:` vào file khai báo kiểu docker-compose. Bạn ghi mỗi container
cần bao nhiêu phần SM, bao nhiêu VRAM và mức cách ly. `gpuctl` tự chọn MIG, MPS hay chia thời gian tùy
GPU hỗ trợ gì, rồi dựng và dọn mọi thứ giống `docker compose up` và `down`.

Có hai bản cùng cách dùng và cùng đầu ra: bản Python (`python -m gpuctl`) và bản C++17 trong
[`cpp/gpuctl/`](cpp/gpuctl/README.md), build ra một file chạy duy nhất. Các lệnh bên dưới viết cho bản
Python; với bản C++ chỉ cần thay `python -m gpuctl` bằng `./cpp/gpuctl/build/gpuctl`.

## Tương ứng với Docker CPU

| Docker với CPU | gpuctl với GPU | Cơ chế bên dưới |
|---|---|---|
| `--cpus 1.5` | `sm: 30%` | MPS, biến `CUDA_MPS_ACTIVE_THREAD_PERCENTAGE` |
| `--memory 4g` | `memory: 8GiB` | MPS, biến `CUDA_MPS_PINNED_DEVICE_MEM_LIMIT`; hoặc kích thước instance MIG |
| `--cpuset-cpus 2,3` | `isolation: hard` | instance MIG riêng, hoặc nguyên một GPU nếu GPU đó không có MIG |
| không đặt giới hạn | `isolation: none` | chia thời gian, cách GPU vẫn làm mặc định |
| `docker compose up` / `down` | `gpuctl up` / `down` | tạo và xóa instance MIG, bật và tắt daemon MPS, chạy và xóa container |

## Pipeline

```
gpu-stack.yml
  │
  ├─[1] Dò phần cứng    nvidia-smi: GPU nào, MIG bật hay tắt, profile còn trống, có MPS không, có phải WSL không
  ├─[2] Lập kế hoạch    hard → MIG riêng │ soft → MPS │ none → chia thời gian
  ├─[3] Bật MIG         chỉ khi cần, và chỉ khi có --enable-mig
  ├─[4] Tạo instance    nvidia-smi mig -cgi <profile> -C, lớn trước nhỏ sau
  ├─[5] Khởi động MPS   mỗi GPU hoặc instance MIG một daemon, thư mục pipe riêng
  └─[6] Chạy container  docker run --gpus device=<uuid> + biến MPS + --cpus/--memory như thường
  │
  └─ .gpuctl/<dự án>.json ghi lại mọi thứ đã tạo → status, down (dọn theo thứ tự ngược)
```

## Khai báo

```yaml
name: lab
x-gpuctl:
  allow_degrade: false      # true: thiếu phần cứng riêng thì hạ 'hard' xuống 'soft'
services:
  train:
    image: moe-async-lab-gpu:cu132
    command: python gpu_burn.py --seconds 60
    cpus: 8                 # CPU giới hạn như Docker thường
    mem_limit: 32g
    gpu:
      sm: 40%               # phần sức tính so với cả GPU
      memory: 30GiB         # trần VRAM
      isolation: hard       # hard | soft (mặc định) | none
      device: 0             # tùy chọn: ghim vào GPU số 0
  monitor:                  # không có khối gpu: chạy như container thường
    image: alpine
    command: sleep infinity
    cpus: 0.5
```

Ngoài ra còn dùng được `environment`, `volumes` (đường dẫn `./...` tính từ thư mục file khai báo),
`ports`, `user`, `working_dir`, `cpuset`, và `x-docker-args` để thêm cờ Docker tùy ý.

**Quy tắc xếp chỗ:**

- **hard**: nếu có GPU đang bật MIG, `gpuctl` lấy instance nhỏ nhất vẫn đủ SM và VRAM. VRAM được phép
  hụt 5%, vì instance `1g.10gb` thật ra chỉ khoảng 9,75 GiB. Nếu không có MIG mà có GPU còn trống, dịch
  vụ giữ nguyên chiếc GPU đó. Nếu GPU hỗ trợ MIG nhưng đang tắt, `up` cần thêm `--enable-mig`. Không còn
  cách nào thì báo lỗi, hoặc hạ xuống soft nếu đặt `allow_degrade: true`.
- **soft**: dịch vụ vào GPU không bật MIG còn đủ VRAM, ưu tiên GPU còn phần SM, và chạy làm client MPS.
  Nếu mọi GPU đều đang bật MIG, `gpuctl` gom các dịch vụ vào một instance đủ **tổng** SM và VRAM của cả
  nhóm, rồi chạy MPS bên trong instance đó. Trần SM được tính lại theo kích thước instance. Không có
  MPS (Windows, WSL2) thì chuyển sang chia thời gian và in cảnh báo.
- **none**: dịch vụ vào GPU đang ít dịch vụ nhất. Nếu mọi GPU đều bật MIG thì gom vào một instance
  dùng chung.
- Nếu tổng trần SM trên một GPU vượt 100%, `gpuctl` cảnh báo, giống đặt tổng `--cpus` vượt số lõi.

## Chạy thử không cần GPU

Cần Python 3.10 trở lên và `pip install pyyaml`. Thêm `--simulate` trước tên lệnh để dùng máy giả
lập: `a100-80gb` (có MIG), `rtx4090` (không MIG, có MPS), `laptop-wsl` (không MIG, không MPS). Ghép
nhiều máy bằng dấu phẩy.

```bash
python -m gpuctl --simulate a100-80gb,rtx4090 discover
python -m gpuctl --simulate a100-80gb,rtx4090 plan   -f examples/mixed-a100-4090.yml
python -m gpuctl --simulate a100-80gb,rtx4090 up     -f examples/mixed-a100-4090.yml --enable-mig
python -m gpuctl --simulate a100-80gb,rtx4090 status -f examples/mixed-a100-4090.yml
python -m gpuctl --simulate a100-80gb,rtx4090 down   -f examples/mixed-a100-4090.yml
python -m unittest discover -s tests -v            # 17 bài kiểm thử
```

Máy giả in đúng định dạng đầu ra trong tài liệu NVIDIA và kiểm tra lỗi như máy thật. Ví dụ, nó không
cho xóa instance MIG khi còn container đang dùng, và không cho client MPS chạy nếu không trỏ đúng
daemon của thiết bị mình.

## Chạy trên máy thật

Yêu cầu:

- Linux, có driver NVIDIA, Docker và NVIDIA Container Toolkit (xem `GPU.md`), cùng `pip install pyyaml`.
- Quyền root cho các bước MIG và MPS.
- `isolation: hard` qua MIG chỉ có trên GPU hỗ trợ MIG, như A100, A30, H100, H200, B200,
  RTX PRO 6000 Blackwell. GeForce không có MIG.

```bash
sudo python3 -m gpuctl plan   -f gpu-stack.yml
sudo python3 -m gpuctl up     -f gpu-stack.yml --enable-mig   # thêm --dry-run để chỉ xem lệnh
python3 -m gpuctl status      -f gpu-stack.yml
sudo python3 -m gpuctl down   -f gpu-stack.yml                # --keep-mig để giữ MIG ở trạng thái bật
```

Lưu ý:

- Bật MIG trên A100 sẽ reset GPU, nên mọi tiến trình đang dùng GPU đó phải dừng trước. Trên H100 trở
  lên thì không reset, nhưng MIG mất khi driver được nạp lại.
- Instance MIG không còn sau khi reset GPU hay khởi động lại máy. Khi đó chạy `up` lại.
- Container dùng MPS phải chạy cùng user với daemon MPS. `gpuctl` chạy daemon bằng user hiện tại,
  thường là root. Dịch vụ đặt `user:` khác sẽ gặp lỗi `CUDA_ERROR_NOT_PERMITTED`.
- `down` chỉ xóa những gì `up` đã tạo (ghi trong `.gpuctl/<dự án>.json`). Instance MIG có sẵn của người
  khác không bị đụng tới. Nếu `up` lỗi giữa chừng, chạy `down` để dọn phần đã tạo.
- Docker trên Windows và WSL chỉ nhận `--gpus all`, nên `gpuctl` tự chuyển sang cờ này. Khi đó không
  tách được GPU cho từng container.

## Kiểm chứng giới hạn bằng `gpu_burn.py`

`gpu_burn.py` nằm trong image GPU (`Dockerfile.gpu`). Script in ra số SM mà CUDA thấy, số TFLOPS mỗi
giây, và với `--probe-memory` thì thử xin VRAM tới khi bị chặn. Hai phép thử dễ thấy nhất:

1. **Trần SM, giống `--cpus`**: chỉ chạy `worker0` của `examples/four-workers.yml` (xóa ba worker kia
   khỏi file). Với `isolation: soft`, worker bị chặn quanh 25% TFLOPS dù GPU đang rảnh. Với `none`, nó
   lấy được gần hết GPU.
2. **Trần VRAM, giống `--memory`**: với `soft`, `--probe-memory` dừng quanh 4 GiB. Với `none`, nó xin
   được tới khi đầy VRAM. Ở chế độ chia thời gian, `gpu_burn.py` tự giới hạn PyTorch theo
   `GPUCTL_MEMORY_MIB`, nhưng đó chỉ là ứng dụng tự giác, không phải bị cưỡng chế.

## Giới hạn của gpuctl

- Mới chạy trên máy giả lập. Các lệnh và định dạng đầu ra bám theo tài liệu NVIDIA, nhưng chưa thử trên
  GPU thật.
- Cách tính chỗ trống MIG là gần đúng, theo số lát tính toán và lát bộ nhớ. Quy tắc đặt chỗ thật của
  NVIDIA chặt hơn. Nếu `nvidia-smi` từ chối tạo instance, `up` dừng và báo lỗi; chạy `down` để dọn.
- MPS không chia băng thông bộ nhớ, và một client MPS bị lỗi nặng có thể kéo theo các client khác
  dùng chung daemon. MIG thì cách ly cả hai.
- Chưa dùng lại instance MIG có sẵn, chưa hỗ trợ MPS v3 (namespace), và chưa hỗ trợ giới hạn VRAM qua
  cgroup `dmem` (cần driver 615 trở lên và kernel 6.14 trở lên).

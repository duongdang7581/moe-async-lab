# gpuctl bản C++

Bản viết lại bằng C++17 của `gpuctl` (công cụ chia GPU cho container như Docker chia CPU, dùng MIG và
MPS). Cùng file khai báo, cùng lệnh, cùng cách xếp chỗ và cùng đầu ra với bản Python. Cách viết file
khai báo và cơ chế bên dưới xem trong [`GPUCTL.md`](../../GPUCTL.md); file này chỉ nói những gì riêng
của bản C++.

Bản C++ là một file chạy duy nhất, không cần Python hay PyYAML trên máy GPU.

## Build

Cần Linux, WSL2 hoặc macOS (macOS chỉ để chạy giả lập), g++ 9 trở lên hoặc clang 10 trở lên, CMake
3.16 trở lên. Trên Windows, hãy build và chạy trong WSL2, vì `gpuctl` gọi lệnh bằng `fork`/`exec`.

```bash
sudo apt install g++ cmake libyaml-cpp-dev nlohmann-json3-dev   # Ubuntu, Debian, WSL2
cd cpp/gpuctl
cmake -B build
cmake --build build -j
./build/gpuctl_tests                  # 17 bài kiểm thử, giống bản Python
sudo cmake --install build            # tùy chọn: cài vào /usr/local/bin/gpuctl
```

Nếu máy chưa có `yaml-cpp` hoặc `nlohmann_json`, CMake tự tải yaml-cpp 0.8.0 và nlohmann_json 3.11.3
(cần mạng). Muốn bắt buộc dùng bản đã cài thì thêm `-DGPUCTL_FETCH_DEPS=OFF`. Trên macOS:
`brew install cmake yaml-cpp nlohmann-json`.

## Chạy thử không cần GPU

Thêm `--simulate` trước tên lệnh để dùng máy giả lập: `a100-80gb` (có MIG), `rtx4090` (không MIG, có
MPS), `laptop-wsl` (không MIG, không MPS). Ghép nhiều máy bằng dấu phẩy.

```bash
./build/gpuctl --simulate a100-80gb,rtx4090 discover
./build/gpuctl --simulate a100-80gb,rtx4090 plan   -f ../../examples/mixed-a100-4090.yml
./build/gpuctl --simulate a100-80gb,rtx4090 up     -f ../../examples/mixed-a100-4090.yml --enable-mig
./build/gpuctl --simulate a100-80gb,rtx4090 status -f ../../examples/mixed-a100-4090.yml
./build/gpuctl --simulate a100-80gb,rtx4090 down   -f ../../examples/mixed-a100-4090.yml
```

Máy giả lưu trạng thái trong `.gpuctl/sim-machine.json` cạnh file khai báo, cùng định dạng với bản
Python. Vì vậy có thể `up` bằng bản này rồi `status` hay `down` bằng bản kia.

## Chạy trên máy thật

Giống bản Python, chỉ thay `python -m gpuctl` bằng đường dẫn tới file chạy:

```bash
./build/gpuctl discover
./build/gpuctl plan -f gpu-stack.yml
sudo ./build/gpuctl up -f gpu-stack.yml --enable-mig    # bật MIG và chạy MPS cần root
./build/gpuctl status -f gpu-stack.yml
sudo ./build/gpuctl down -f gpu-stack.yml
```

Mã thoát cũng giống bản Python: 0 là xong, 1 là lỗi, 2 là cần bật MIG trước (thêm `--enable-mig`)
hoặc sai cú pháp lệnh.

## Mã nguồn

| File trong `src/` | Tương ứng bản Python | Vai trò |
|---|---|---|
| `text`, `units` | `units.py` | Chuỗi, bảng căn cột cho chữ có dấu, đọc `8GiB`, `30%` |
| `spec` | `spec.py` | Đọc file khai báo bằng yaml-cpp, kiểm tra và báo lỗi bằng tiếng Việt |
| `shell` | `shell.py` | Chạy lệnh bằng `fork`/`execvp`, đọc stdout và stderr bằng `poll` |
| `discover` | `discover.py` | Bước 1: đọc `nvidia-smi --query-gpu`, `-L`, `mig -lgip` |
| `planner` | `planner.py` | Bước 2: xếp từng dịch vụ vào MIG, MPS hoặc chia thời gian |
| `executor`, `state` | `executor.py`, `state.py` | Bước 3 đến 6, `down`, và file trạng thái `.gpuctl/<dự án>.json` |
| `simulator` | `simulator.py` | Máy giả: `nvidia-smi`, MPS và `docker` giả |
| `cli`, `main` | `cli.py` | Các lệnh `discover`, `plan`, `up`, `status`, `down` |

`tests/test_main.cpp` là 17 bài kiểm thử chép từ `tests/test_gpuctl.py`. Chạy một nhóm:
`./build/gpuctl_tests planner`. `tests/compare_with_python.sh` và `tests/specs/` dùng để so đầu ra
với bản Python.

## Đã kiểm chứng

- 17/17 bài kiểm thử qua, build với `-Wall -Wextra -Wpedantic` không có cảnh báo, và qua sạch khi build
  với AddressSanitizer và UndefinedBehaviorSanitizer.
- Chạy cả hai bản trên 72 lệnh thuộc 10 kịch bản giả lập: máy trộn A100 và 4090, bốn worker MPS, laptop
  WSL, lỗi giữa chừng rồi `down`, từ chối xác nhận sau khi đã bật MIG, và 22 file khai báo mà 19 file cố
  tình viết sai. Sau khi bỏ đường dẫn thư mục tạm và giờ tạo, đầu ra giống nhau từng byte, kể cả UUID
  và ID container giả. Chạy lại bằng `bash tests/compare_with_python.sh` (cần `python3` và `pyyaml`).
- Chạy `up`, `status`, `down` qua đường chạy lệnh thật, với `nvidia-smi`, `docker` và
  `nvidia-cuda-mps-control` giả đặt trong `PATH`. Biến môi trường và lệnh `quit` qua stdin tới đúng
  chỗ, và `gpuctl` không bị treo khi daemon MPS giữ stdout.
- Chưa chạy trên GPU thật, giống bản Python.

## Khác với bản Python

- Giá trị trong YAML được giữ đúng như viết: `DEBUG: true` thành `-e DEBUG=true` (bản Python ra
  `True`), `cpus: 1.50` giữ nguyên `1.50`.
- Lỗi cú pháp YAML do yaml-cpp báo nên câu chữ khác PyYAML. Chỗ cần một giá trị đơn mà lại ghi danh
  sách hay mapping thì bản C++ báo lỗi, còn bản Python đổi nó thành chuỗi. Volume `~ten/...` với người
  dùng không tồn tại được báo bằng một dòng `Lỗi: ...` thay vì traceback.
- Dòng gợi ý cuối `up` và trong lỗi thiếu quyền root in đúng cách bạn đã gọi chương trình, ví dụ
  `sudo ./build/gpuctl ...`.
- Hướng dẫn `-h` và lỗi sai tham số viết bằng tiếng Việt.

# MoE Async Lab: thử nghiệm MoE chạy bất đồng bộ trong container

Môi trường nhỏ để thấy tận mắt vì sao các hệ MoE thật (DeepSeek, Mixtral, ...) cần lập trình
bất đồng bộ. Mỗi expert node là một container riêng, router gửi token qua mạng Docker,
và cùng một phép tính được chạy theo nhiều cách điều phối khác nhau để so sánh thời gian.
Mọi chế độ đều được đối chiếu với một bản tính tham chiếu chạy trong một tiến trình, nên
nhanh hơn mà sai kết quả là bị phát hiện ngay.

## Cấu trúc

| File | Vai trò |
|---|---|
| `moe_core.py` | Lõi MoE bằng numpy: router top-k, expert FFN, gộp kết quả, bản tính tham chiếu |
| `wire.py` | Giao thức TCP (nhiều yêu cầu chạy chung một kết nối) và đường truyền giả lập (độ trễ, băng thông) |
| `expert_node.py` | Server asyncio giữ một phần các expert. Mỗi container chạy một node |
| `router.py` | **Thí nghiệm 1**: expert parallel qua mạng, so sánh `sync` / `async` / `pipeline` |
| `offload_prefetch.py` | **Thí nghiệm 2**: offload expert ra RAM và nạp trước bất đồng bộ (pre-gating) |
| `Dockerfile`, `docker-compose.yml` | Cụm 4 container expert + 1 container router trên mạng `moe-net` |
| `compose.sandbox.yml` | Chỉ dùng cho máy không kéo được image từ Docker Hub, bình thường bỏ qua |
| `Dockerfile.gpu`, `docker-compose.gpu.yml`, `.env` | Container có GPU NVIDIA (PyTorch + CUDA), hướng dẫn trong **`GPU.md`** |
| `gpu_check.py` | Kiểm tra GPU từ trong container: tốc độ, băng thông, chép và tính cùng lúc, MoE trên GPU |
| `gpuctl/` | Công cụ chia GPU cho container như Docker chia CPU, dùng MIG và MPS; hướng dẫn trong **`GPUCTL.md`** |
| `cpp/gpuctl/` | Cùng công cụ `gpuctl` viết lại bằng C++17, một file chạy duy nhất; hướng dẫn trong **`cpp/gpuctl/README.md`** |
| `examples/`, `gpu_burn.py`, `tests/` | File khai báo mẫu cho `gpuctl`, script tải GPU để kiểm chứng giới hạn, và kiểm thử |
| `results/` | Kết quả JSON của lần chạy mẫu bên dưới |

```
            mạng Docker "moe-net" (độ trễ + băng thông giả lập)
 ┌────────┐ ───────────► expert0  (expert 0, 4)
 │ router │ ───────────► expert1  (expert 1, 5)
 │ gating │ ───────────► expert2  (expert 2, 6)
 │ + gộp  │ ───────────► expert3  (expert 3, 7)
 └────────┘
```

## Cách chạy

**Với Docker** (Docker Desktop hoặc Docker Engine có `docker compose`):

```bash
docker compose build
docker compose run --rm router                              # thí nghiệm 1 (~1,5 phút)
docker compose run --rm router python offload_prefetch.py   # thí nghiệm 2 (~20 giây)
docker compose down
```

**Với GPU NVIDIA:** xem `GPU.md` để cài đặt máy, rồi chạy
`docker compose -f docker-compose.gpu.yml run --rm gpu`.

**Chia một GPU cho nhiều container** (trần SM và VRAM như `--cpus`, `--memory`): xem `GPUCTL.md`.
Thử ngay không cần GPU:
`python -m gpuctl --simulate a100-80gb,rtx4090 up -f examples/mixed-a100-4090.yml --enable-mig`.

**Không cần Docker** (Python 3.10+):

```bash
pip install numpy
python router.py --spawn 4        # tự bật 4 expert node trên máy này
python offload_prefetch.py
```

**Thử thay đổi tham số:**

```bash
# mạng chậm, trễ cao, chia nhiều micro-batch hơn
docker compose run --rm router python router.py \
  --nodes expert0:9000,expert1:9000,expert2:9000,expert3:9000 \
  --latency-ms 50 --bandwidth-mbps 100 --micro 8

# nhiều expert hơn, mỗi token đi tới 4 expert
python router.py --spawn 4 --experts 16 --top-k 4

# GPU yếu hơn (PCIe chậm), attention nặng hơn, batch lớn hơn
python offload_prefetch.py --pcie-gbs 1 --attn-ms 5 --batch 1,8
```

## Thí nghiệm 1: expert parallel qua mạng

Mô hình 4 lớp, mỗi lớp 8 expert, top-2, d_model 256, xử lý 1024 token. Ba cách điều phối:

- **sync**: gọi từng expert một, chờ trả lời xong mới gọi expert tiếp theo.
- **async**: gửi token tới mọi expert của lớp cùng lúc (`asyncio.gather`), rồi chờ tất cả.
- **pipeline**: chia batch thành 4 micro-batch chạy song song. Trong lúc micro-batch này chờ
  mạng, micro-batch khác dùng CPU của router (giống ý tưởng chồng hai micro-batch của DeepSeek).

Kết quả mẫu (máy ảo 2 lõi CPU, trung vị 5 lần chạy; chạy trong 1 tiến trình không mạng mất 72 ms):

| Độ trễ | Băng thông | sync | async | pipeline |
|---|---|---|---|---|
| 1 ms | 100 Mbit/s | 1563 ms | 344 ms (4.5x) | 188 ms (8.3x) |
| 5 ms | 100 Mbit/s | 1833 ms | 373 ms (4.9x) | 200 ms (9.2x) |
| 20 ms | 100 Mbit/s | 2781 ms | 494 ms (5.6x) | 294 ms (9.5x) |
| 1 ms | 1 Gbit/s | 332 ms | 101 ms (3.3x) | 83 ms (4.0x) |
| 5 ms | 1 Gbit/s | 613 ms | 142 ms (4.3x) | 116 ms (5.3x) |
| 20 ms | 1 Gbit/s | 1582 ms | 256 ms (6.2x) | 231 ms (6.9x) |
| 1 ms | 10 Gbit/s | 200 ms | 80 ms (2.5x) | 90 ms (2.2x) |
| 5 ms | 10 Gbit/s | 450 ms | 103 ms (4.4x) | 97 ms (4.7x) |
| 20 ms | 10 Gbit/s | 1457 ms | 237 ms (6.2x) | 233 ms (6.3x) |

Sai số so với bản tham chiếu: 0 với sync/async, khoảng 1e-6 với pipeline (do chia micro-batch
nên thứ tự cộng số thực hơi khác), tức là kết quả như nhau.

**Đọc kết quả:**

- **sync luôn thua xa**, vì mỗi lớp phải chịu 8 lần "đi + về" nối đuôi nhau. Mạng càng trễ thì
  càng thua: ở 20 ms, mỗi lượt chạy có 32 lần chờ khứ hồi 40 ms.
- **async** gộp 8 lần chờ thành 1 lần mỗi lớp, nên nhanh hơn 2,5–6 lần. Nhưng 4 lớp vẫn phải
  chạy nối tiếp nhau, nên ở 20 ms thời gian không xuống dưới khoảng 4 × 40 ms = 160 ms.
- **pipeline** thắng rõ khi **băng thông hẹp** (100 Mbit/s). Khi đó mạng là nút cổ chai, và
  chia micro-batch giúp đường truyền luôn bận thay vì lúc chạy lúc nghỉ. Kết quả gần chạm giới
  hạn lý thuyết: 4 lớp × 0,52 MB mỗi node ở 12,5 MB/s ≈ 170 ms.
- **pipeline có thể còn chậm hơn async** khi mạng nhanh và trễ thấp (10 Gbit/s, 1 ms). Lúc đó
  không còn gì để giấu, mà chia nhỏ batch lại sinh thêm tin nhắn và chi phí luồng.
  Bài học: bất đồng bộ chỉ có lợi khi có thời gian chờ để chồng lên.

## Thí nghiệm 2: offload expert và nạp trước

Tình huống chạy MoE trên máy ít VRAM: trọng số expert nằm ở RAM, mỗi lần dùng phải chép qua
PCIe (2 GB/s, mỗi expert 4,2 MB ≈ 2,1 ms). Mô hình 8 lớp, 16 expert, top-2, sinh token từng bước.
Attention giả lập 3 ms mỗi lớp.

- **sync**: chép một expert, tính, rồi mới chép expert sau.
- **async**: chép mọi expert cần cho lớp cùng lúc, expert nào tới trước thì tính trước.
- **prefetch**: như async, và đoán trước expert của lớp sau bằng router của lớp sau, áp vào
  đầu vào hiện tại (pre-gating). Expert đoán được sẽ chép sẵn trong lúc tính phần còn lại.
- **prefetch+1**: đoán top-3 thay vì top-2.

| Batch | Chế độ | ms/bước | Nhanh hơn | Chép (MB/bước) | Phí (MB/bước) | Đoán trúng |
|---|---|---|---|---|---|---|
| 1 | sync | 71.5 | 1.00x | 67.1 | 0.0 | - |
| 1 | async | 69.2 | 1.03x | 67.1 | 0.0 | - |
| 1 | prefetch | 46.5 | 1.54x | 74.4 | 7.3 | 88% |
| 1 | prefetch+1 | 53.7 | 1.33x | 99.4 | 32.3 | 95% |
| 4 | sync | 184.0 | 1.00x | 223.8 | 0.0 | - |
| 4 | async | 155.7 | 1.18x | 223.8 | 0.0 | - |
| 4 | prefetch | 128.9 | 1.43x | 247.0 | 23.3 | 87% |
| 4 | prefetch+1 | 153.3 | 1.20x | 296.3 | 72.6 | 97% |

**Đọc kết quả:**

- **async gần như không giúp gì khi batch = 1**: các lần chép vẫn phải xếp hàng trên cùng một
  đường PCIe, còn phần tính cho 1 token quá nhỏ để chồng lên.
- **prefetch giúp nhiều nhất**: việc chép expert của lớp sau chạy cùng lúc với phần tính expert
  của lớp này và attention của lớp sau. Đoán trúng khoảng 88%, chỉ phí khoảng 10% băng thông.
- **Đoán rộng hơn (prefetch+1) lại chậm hơn**: trúng 95–97% nhưng chép thừa nhiều, làm nghẽn
  chính đường PCIe. Đây là đánh đổi giữa độ chính xác và băng thông.

## Giới hạn cần biết

- Dữ liệu đi qua TCP thật giữa các container, nhưng **độ trễ và băng thông là giả lập trong code**
  (`wire.Link`), vì máy ảo dùng để thử không hỗ trợ `tc netem`. Điểm hay là cách này chạy giống
  nhau trên mọi máy.
- Router đứng giữa (hình sao). Hệ thật dùng all-to-all trực tiếp giữa các GPU.
- 5 container dùng chung CPU, nên khi phần tính lớn thì chúng tranh nhau CPU.
- Trọng số là ngẫu nhiên, nên tỉ lệ đoán trúng của pre-gating sẽ khác với mô hình thật đã huấn luyện.
- Thí nghiệm 2 giả lập thời gian attention và PCIe, vì container không có GPU.
- Bộ hẹn giờ dùng `select` thay vì `epoll` (xem `wire.run`), để `asyncio.sleep` chính xác cỡ
  0,1 ms thay vì bị làm tròn lên nguyên mili-giây.

"""Giao thức gửi/nhận qua TCP và mô hình đường truyền giả lập.

Mỗi tin nhắn: 8 byte (độ dài header, độ dài payload) + header JSON + payload nhị phân.
Header luôn có "req" (mã yêu cầu) để nhiều yêu cầu chạy chung một kết nối
mà vẫn ghép đúng câu trả lời (multiplexing), như các thư viện RPC bất đồng bộ.
"""
import asyncio
import json
import selectors
import struct
import sys

_HDR = struct.Struct("!II")


def run(coro):
    """asyncio.run nhưng dùng select thay cho epoll.

    epoll làm tròn thời gian chờ lên nguyên mili-giây (sleep 2,1 ms thành ~3,1 ms),
    còn select chính xác cỡ 0,1 ms, nên đường truyền giả lập sát thực tế hơn.
    """
    def factory():
        return asyncio.SelectorEventLoop(selectors.SelectSelector())

    if sys.version_info >= (3, 12):
        return asyncio.run(coro, loop_factory=factory)
    loop = factory()
    try:
        asyncio.set_event_loop(loop)
        return loop.run_until_complete(coro)
    finally:
        loop.close()


async def send_msg(writer, lock, header, payload=b""):
    h = json.dumps(header).encode()
    async with lock:  # nhiều coroutine cùng ghi một socket nên cần khóa
        writer.write(_HDR.pack(len(h), len(payload)) + h + payload)
        await writer.drain()


async def recv_msg(reader):
    hlen, plen = _HDR.unpack(await reader.readexactly(_HDR.size))
    header = json.loads(await reader.readexactly(hlen))
    payload = await reader.readexactly(plen) if plen else b""
    return header, payload


class Link:
    """Đường truyền giả lập giữa router và một node (hoặc PCIe giữa RAM và GPU).

    - Băng thông: dữ liệu phải xếp hàng đi qua dây (mỗi chiều một làn riêng),
      gói sau chỉ bắt đầu khi gói trước đã đi hết.
    - Độ trễ: thời gian lan truyền, các gói khác nhau chồng lên nhau được.
    Lịch được tính theo mốc thời gian tuyệt đối nên sai số nhỏ của asyncio.sleep
    không cộng dồn qua các gói xếp hàng.
    """

    def __init__(self, latency_ms=0.0, bandwidth_mbps=0.0):
        self.latency = latency_ms / 1000
        self.bytes_per_s = bandwidth_mbps * 1e6 / 8 if bandwidth_mbps > 0 else None
        self._free_at = {"in": 0.0, "out": 0.0}  # lúc làn rảnh trở lại
        self.busy_s = 0.0

    async def transfer(self, nbytes, direction="in"):
        if not self.bytes_per_s and not self.latency:
            return
        now = asyncio.get_running_loop().time()
        done = now
        if self.bytes_per_s:
            wire_s = nbytes / self.bytes_per_s
            start = max(now, self._free_at[direction])  # xếp hàng sau các gói trước
            done = start + wire_s
            self._free_at[direction] = done
            self.busy_s += wire_s
        await asyncio.sleep(done + self.latency - now)

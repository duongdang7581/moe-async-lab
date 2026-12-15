"""Expert node: server asyncio giữ một phần các expert của mô hình MoE.

Mỗi container chạy một node. Router gửi token tới, node tính expert rồi trả kết quả.
Một kết nối nhận được nhiều yêu cầu cùng lúc: mỗi yêu cầu là một task riêng,
nên trong lúc yêu cầu này đang "trên dây" thì node vẫn tính được yêu cầu khác.
"""
import argparse
import asyncio
import signal
import socket
import time

import numpy as np

from moe_core import MoEConfig, expert_forward, expert_weights
from wire import Link, recv_msg, run, send_msg


class ExpertNode:
    def __init__(self):
        self.name = socket.gethostname()
        self.cfg = None
        self.mine = []
        self.link = Link()
        self.compute_s = 0.0
        self.requests = 0

    def setup(self, hdr):
        """Router gửi cấu hình mô hình + thông số đường truyền trước mỗi lượt đo."""
        self.cfg = MoEConfig(**hdr["cfg"])
        self.link = Link(hdr["latency_ms"], hdr["bandwidth_mbps"])
        self.mine = [e for e in range(self.cfg.n_experts) if e % hdr["n_nodes"] == hdr["node_index"]]
        for layer in range(self.cfg.n_layers):
            for e in self.mine:
                expert_weights(self.cfg, layer, e)  # sinh sẵn trọng số
        self.compute_s, self.requests = 0.0, 0
        return {"ok": True, "host": self.name, "experts": self.mine}

    async def forward(self, hdr, payload):
        if hdr["expert"] not in self.mine:
            return {"error": f"expert {hdr['expert']} không nằm trên node {self.name}"}, b""
        await self.link.transfer(len(payload), "in")  # token đi từ router tới node
        x = np.frombuffer(payload, np.float32).reshape(hdr["rows"], self.cfg.d_model)
        w1, w2 = expert_weights(self.cfg, hdr["layer"], hdr["expert"])
        t0 = time.perf_counter()
        y = await asyncio.to_thread(expert_forward, x, w1, w2)  # tính trong thread, event loop vẫn rảnh
        self.compute_s += time.perf_counter() - t0
        self.requests += 1
        out = np.ascontiguousarray(y, dtype=np.float32).tobytes()
        await self.link.transfer(len(out), "out")  # kết quả quay về router
        return {"rows": hdr["rows"]}, out

    async def handle(self, reader, writer):
        lock = asyncio.Lock()
        tasks = set()

        async def serve(hdr, payload):
            op = hdr.get("op")
            if op == "setup":
                reply, out = self.setup(hdr), b""
            elif op == "forward":
                reply, out = await self.forward(hdr, payload)
            elif op == "stats":
                reply, out = {"host": self.name, "compute_s": self.compute_s,
                              "requests": self.requests, "link_busy_s": self.link.busy_s}, b""
            else:
                reply, out = {"error": f"op lạ: {op}"}, b""
            reply["req"] = hdr["req"]
            await send_msg(writer, lock, reply, out)

        try:
            while True:
                hdr, payload = await recv_msg(reader)
                task = asyncio.create_task(serve(hdr, payload))
                tasks.add(task)
                task.add_done_callback(tasks.discard)
        except (asyncio.IncompleteReadError, ConnectionResetError):
            pass  # router đã ngắt kết nối
        finally:
            for task in tasks:
                task.cancel()
            writer.close()


async def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", type=int, default=9000)
    args = ap.parse_args()

    node = ExpertNode()
    server = await asyncio.start_server(node.handle, "0.0.0.0", args.port)
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            loop.add_signal_handler(sig, stop.set)  # để `docker stop` tắt node ngay
        except (NotImplementedError, RuntimeError):
            pass  # Windows không hỗ trợ, dùng Ctrl+C như bình thường
    print(f"[{node.name}] expert node đang nghe ở cổng {args.port}", flush=True)
    async with server:
        await stop.wait()


if __name__ == "__main__":
    run(main())

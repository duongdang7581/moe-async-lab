"""Router: chạy mô hình MoE, gửi token tới các expert node (mỗi node một container).

Cùng một phép tính, ba cách điều phối:
  sync      gọi từng expert một, chờ xong mới gọi expert tiếp theo
  async     gọi mọi expert của một lớp cùng lúc (asyncio.gather)
  pipeline  chia batch thành micro-batch chạy song song: trong lúc micro-batch này
            chờ mạng, micro-batch khác dùng CPU của router (chồng giao tiếp lên tính toán)

Ví dụ:
  python router.py --nodes expert0:9000,expert1:9000,expert2:9000,expert3:9000
  python router.py --spawn 4          # không cần Docker: tự bật 4 node trên máy này
"""
import argparse
import asyncio
import itertools
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from moe_core import (MoEConfig, combine, dispatch_plan, gate_weights, make_tokens,
                      mixer_forward, mixer_weights, reference_forward, rms_norm, route)
from wire import recv_msg, run, send_msg

HERE = Path(__file__).resolve().parent


class NodeClient:
    """Một kết nối bền tới một expert node; nhiều lời gọi chạy đồng thời trên đó."""

    def __init__(self, addr):
        host, port = addr.rsplit(":", 1)
        self.host, self.port = host, int(port)
        self._ids = itertools.count()
        self._pending = {}

    async def connect(self, timeout=60):
        deadline = time.monotonic() + timeout
        while True:
            try:
                self.reader, self.writer = await asyncio.open_connection(self.host, self.port)
                break
            except OSError:
                if time.monotonic() > deadline:
                    raise
                await asyncio.sleep(0.5)  # node có thể chưa khởi động xong
        self._lock = asyncio.Lock()
        self._reader_task = asyncio.create_task(self._read_loop())

    async def _read_loop(self):
        try:
            while True:
                hdr, payload = await recv_msg(self.reader)
                fut = self._pending.pop(hdr["req"], None)
                if fut and not fut.done():
                    fut.set_result((hdr, payload))
        except (asyncio.IncompleteReadError, ConnectionResetError):
            for fut in self._pending.values():
                if not fut.done():
                    fut.set_exception(ConnectionError(f"mất kết nối tới {self.host}"))

    async def call(self, header, payload=b""):
        req = next(self._ids)
        fut = asyncio.get_running_loop().create_future()
        self._pending[req] = fut
        await send_msg(self.writer, self._lock, {**header, "req": req}, payload)
        hdr, data = await fut
        if "error" in hdr:
            raise RuntimeError(f"{self.host}: {hdr['error']}")
        return hdr, data

    async def close(self):
        self._reader_task.cancel()
        self.writer.close()


async def moe_remote(cfg, clients, layer, hn, concurrent):
    """Một lớp MoE: router chọn expert, gửi token đi, nhận về rồi gộp."""
    idx, w = route(hn, gate_weights(cfg, layer), cfg.top_k)
    plan = dispatch_plan(idx, cfg.n_experts)

    async def ask(e):
        tok, _ = plan[e]
        node = clients[e % len(clients)]
        _, data = await node.call({"op": "forward", "layer": layer, "expert": e, "rows": int(tok.size)},
                                  np.ascontiguousarray(hn[tok]).tobytes())
        return e, np.frombuffer(data, np.float32).reshape(tok.size, cfg.d_model)

    if concurrent:  # bất đồng bộ: mọi expert cùng lúc
        outs = dict(await asyncio.gather(*(ask(e) for e in plan)))
    else:           # đồng bộ: lần lượt từng expert
        outs = {}
        for e in plan:
            key, val = await ask(e)
            outs[key] = val
    return combine(hn.shape, plan, w, outs)


async def run_chunk(cfg, clients, x, concurrent, threaded):
    for layer in range(cfg.n_layers):
        mw = mixer_weights(cfg, layer)
        # threaded=True: phần tính của router chạy trong thread để micro-batch khác vẫn gửi/nhận được
        x = await asyncio.to_thread(mixer_forward, x, mw) if threaded else mixer_forward(x, mw)
        x = x + await moe_remote(cfg, clients, layer, rms_norm(x), concurrent)
    return x


async def forward(cfg, clients, x, mode, micro):
    if mode == "sync":
        return await run_chunk(cfg, clients, x, concurrent=False, threaded=False)
    if mode == "async":
        return await run_chunk(cfg, clients, x, concurrent=True, threaded=False)
    if mode == "pipeline":
        parts = np.array_split(x, micro)
        outs = await asyncio.gather(*(run_chunk(cfg, clients, p, True, True) for p in parts))
        return np.concatenate(outs)
    raise ValueError(mode)


async def setup_nodes(cfg, clients, latency_ms, bandwidth_mbps):
    msgs = [{"op": "setup", "cfg": cfg.to_dict(), "latency_ms": latency_ms, "bandwidth_mbps": bandwidth_mbps,
             "n_nodes": len(clients), "node_index": i} for i in range(len(clients))]
    return [h for h, _ in await asyncio.gather(*(c.call(m) for c, m in zip(clients, msgs)))]


async def bench(cfg, clients, x, ref, mode, micro, repeats):
    await forward(cfg, clients, x, mode, micro)  # chạy nháp
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        y = await forward(cfg, clients, x, mode, micro)
        times.append(time.perf_counter() - t0)
    return statistics.median(times) * 1000, float(np.max(np.abs(y - ref)))


def spawn_local_nodes(n, base_port=9100):
    procs = [subprocess.Popen([sys.executable, str(HERE / "expert_node.py"), "--port", str(base_port + i)])
             for i in range(n)]
    return procs, [f"127.0.0.1:{base_port + i}" for i in range(n)]


def floats(s):
    return [float(v) for v in s.split(",") if v]


async def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--nodes", help="danh sách host:port của expert node, cách nhau bởi dấu phẩy")
    ap.add_argument("--spawn", type=int, default=0, help="tự bật N node cục bộ (không dùng Docker)")
    ap.add_argument("--tokens", type=int, default=1024)
    ap.add_argument("--micro", type=int, default=4, help="số micro-batch ở chế độ pipeline")
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--latency-ms", default="1,5", help="các độ trễ cần thử, vd 1,5,20")
    ap.add_argument("--bandwidth-mbps", default="1000", help="các băng thông cần thử (Mbit/s)")
    ap.add_argument("--modes", default="sync,async,pipeline")
    ap.add_argument("--d-model", type=int, default=256)
    ap.add_argument("--d-ff", type=int, default=512)
    ap.add_argument("--experts", type=int, default=8)
    ap.add_argument("--top-k", type=int, default=2)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--out", default=str(HERE / "results" / "ep_results.json"))
    args = ap.parse_args()

    procs = []
    if args.spawn:
        procs, addrs = spawn_local_nodes(args.spawn)
    else:
        addrs = [a for a in (args.nodes or "").split(",") if a]
    if not addrs:
        ap.error("cần --nodes hoặc --spawn")

    cfg = MoEConfig(args.d_model, args.d_ff, args.experts, args.top_k, args.layers)
    x = make_tokens(cfg, args.tokens)
    ref = reference_forward(cfg, x)  # lần đầu còn tốn thời gian sinh trọng số
    t0 = time.perf_counter()
    reference_forward(cfg, x)
    local_ms = (time.perf_counter() - t0) * 1000

    clients = [NodeClient(a) for a in addrs]
    try:
        await asyncio.gather(*(c.connect() for c in clients))
        infos = await setup_nodes(cfg, clients, 0, 0)
        print(f"Mô hình: {cfg}")
        for info in infos:
            print(f"  node {info['host']:<14} giữ expert {info['experts']}")
        idx, _ = route(rms_norm(mixer_forward(x, mixer_weights(cfg, 0))), gate_weights(cfg, 0), cfg.top_k)
        print(f"  số token mỗi expert ở lớp 0: {np.bincount(idx.ravel(), minlength=cfg.n_experts).tolist()}")
        print(f"  chạy cục bộ trong 1 tiến trình (không mạng): {local_ms:.1f} ms\n")
        print(f"{'trễ(ms)':>7} {'BW(Mbps)':>9} {'chế độ':>9} {'thời gian(ms)':>14} {'nhanh hơn sync':>15} {'sai số max':>11}")

        rows = []
        for bw in floats(args.bandwidth_mbps):
            for lat in floats(args.latency_ms):
                await setup_nodes(cfg, clients, lat, bw)
                base = None
                for mode in args.modes.split(","):
                    ms, err = await bench(cfg, clients, x, ref, mode, args.micro, args.repeats)
                    base = base or ms
                    rows.append({"latency_ms": lat, "bandwidth_mbps": bw, "mode": mode,
                                 "time_ms": round(ms, 2), "speedup_vs_sync": round(base / ms, 2),
                                 "max_abs_err": err})
                    print(f"{lat:>7g} {bw:>9g} {mode:>9} {ms:>14.1f} {base / ms:>14.2f}x {err:>11.1e}")
        stats = [h for h, _ in await asyncio.gather(*(c.call({"op": "stats"}) for c in clients))]

        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"config": cfg.to_dict(), "tokens": args.tokens, "micro": args.micro,
                                   "local_ms": round(local_ms, 2), "nodes": infos, "results": rows,
                                   "last_node_stats": stats}, indent=2, ensure_ascii=False))
        print(f"\nĐã lưu kết quả vào {out}")
    finally:
        for c in clients:
            if hasattr(c, "writer"):
                await c.close()
        for p in procs:
            p.terminate()


if __name__ == "__main__":
    run(main())

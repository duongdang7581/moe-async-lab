"""Thí nghiệm 2: offload expert + nạp trước bất đồng bộ (mô phỏng chạy MoE trên máy ít VRAM).

Tình huống: GPU không chứa nổi mọi expert. Trọng số nằm ở RAM của CPU và phải chép
qua PCIe lên GPU khi cần. GPU chỉ giữ expert của lớp đang tính và lớp kế tiếp.
Mỗi bước sinh token (decode) đi qua mọi lớp, và cần chép lại expert.

Bốn cách điều phối:
  sync        chép từng expert, chép xong mới tính, rồi mới chép expert sau
  async       chép mọi expert cần cho lớp cùng lúc, expert nào tới trước tính trước
  prefetch    như async, và đoán trước expert của lớp sau bằng router của lớp sau
              (áp vào đầu vào hiện tại, kiểu "pre-gating") để chép sẵn trong lúc tính
  prefetch+1  đoán top-(k+1) thay vì top-k: trúng nhiều hơn nhưng tốn băng thông hơn

Container không có GPU nên thời gian attention được giả lập bằng --attn-ms và PCIe
bằng một Link có băng thông giới hạn. Phép tính expert vẫn là phép tính thật, và
kết quả được đối chiếu với reference_forward.
"""
import argparse
import asyncio
import json
import statistics
import time
from pathlib import Path

import numpy as np

from moe_core import (MoEConfig, combine, dispatch_plan, expert_forward, expert_weights, gate_weights,
                      make_tokens, mixer_forward, mixer_weights, reference_forward, rms_norm, route)
from wire import Link, run

HERE = Path(__file__).resolve().parent


class Device:
    """GPU giả lập: giữ trọng số expert đã chép lên, theo từng lớp."""

    def __init__(self, cfg, link):
        self.cfg, self.link = cfg, link
        self.slots = {}          # (lớp, expert) -> task chép trọng số
        self.prefetched = set()  # các (lớp, expert) được chép do đoán trước
        self.reserved = set()    # các (lớp, expert) đã bắt đầu chiếm đường truyền
        self.stats = {"loaded_mb": 0.0, "wasted_mb": 0.0, "hits": 0, "misses": 0}

    def load(self, layer, e, prefetch=False):
        key = (layer, e)
        if key not in self.slots:
            self.slots[key] = asyncio.create_task(self._copy(layer, e))
            if prefetch:
                self.prefetched.add(key)
        return self.slots[key]

    def _mb(self, layer, e):
        return sum(w.nbytes for w in expert_weights(self.cfg, layer, e)) / 1e6

    async def _copy(self, layer, e):
        w1, w2 = expert_weights(self.cfg, layer, e)  # nằm sẵn trong RAM của CPU
        self.reserved.add((layer, e))
        self.stats["loaded_mb"] += self._mb(layer, e)
        await self.link.transfer(w1.nbytes + w2.nbytes, "in")  # chép qua PCIe
        return w1, w2

    def count_hits(self, layer, needed):
        if layer == 0:
            return  # lớp đầu không có gì để đoán
        for e in needed:
            self.stats["hits" if (layer, e) in self.prefetched else "misses"] += 1

    def free_layer(self, layer, used):
        """Tính xong một lớp thì giải phóng chỗ; expert đoán sai là băng thông phí."""
        for key in [k for k in self.slots if k[0] == layer]:
            task = self.slots.pop(key)
            if key[1] not in used:
                if key in self.reserved:  # đã chiếm đường truyền dù chép xong hay chưa
                    self.stats["wasted_mb"] += self._mb(*key)
                task.cancel()
            self.prefetched.discard(key)
            self.reserved.discard(key)


def predict(hn, wg, k):
    return set(np.argsort(-(hn @ wg), axis=1, kind="stable")[:, :k].ravel().tolist())


async def decode_step(cfg, dev, x, mode, attn_ms):
    for layer in range(cfg.n_layers):
        await asyncio.sleep(attn_ms / 1000)          # attention trên GPU (giả lập thời gian)
        x = mixer_forward(x, mixer_weights(cfg, layer))
        hn = rms_norm(x)
        idx, w = route(hn, gate_weights(cfg, layer), cfg.top_k)
        plan = dispatch_plan(idx, cfg.n_experts)
        dev.count_hits(layer, plan)

        if mode == "sync":
            outs = {}
            for e, (tok, _) in plan.items():
                w1, w2 = await dev.load(layer, e)      # chép xong mới tính
                outs[e] = expert_forward(hn[tok], w1, w2)
        else:
            for e in plan:                             # xin chép các expert đang cần trước
                dev.load(layer, e)
            if mode.startswith("prefetch") and layer + 1 < cfg.n_layers:
                extra = 1 if mode == "prefetch+1" else 0
                for e in predict(hn, gate_weights(cfg, layer + 1), cfg.top_k + extra):
                    dev.load(layer + 1, e, prefetch=True)  # rồi mới chép sẵn cho lớp sau

            async def run(e):
                tok, _ = plan[e]
                w1, w2 = await dev.load(layer, e)
                return e, await asyncio.to_thread(expert_forward, hn[tok], w1, w2)

            outs = dict(await asyncio.gather(*(run(e) for e in plan)))

        x = x + combine(hn.shape, plan, w, outs)
        dev.free_layer(layer, used=set(plan))
    return x


async def run_mode(cfg, mode, batches, refs, attn_ms, pcie_gbs):
    dev = Device(cfg, Link(latency_ms=0, bandwidth_mbps=pcie_gbs * 8000))
    times, err = [], 0.0
    for x, ref in zip(batches, refs):
        t0 = time.perf_counter()
        y = await decode_step(cfg, dev, x, mode, attn_ms)
        times.append(time.perf_counter() - t0)
        err = max(err, float(np.max(np.abs(y - ref))))
    n = len(batches)
    s = dev.stats
    judged = s["hits"] + s["misses"]
    return {"mode": mode, "ms_per_step": round(statistics.mean(times) * 1000, 2),
            "loaded_mb_per_step": round(s["loaded_mb"] / n, 1), "wasted_mb_per_step": round(s["wasted_mb"] / n, 1),
            "hit_rate": round(s["hits"] / judged, 3) if judged and mode.startswith("prefetch") else None,
            "max_abs_err": err}


async def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--batch", default="1,4", help="số token mỗi bước decode, vd 1,4")
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--attn-ms", type=float, default=3.0, help="thời gian attention mỗi lớp (giả lập)")
    ap.add_argument("--pcie-gbs", type=float, default=2.0, help="băng thông chép RAM->GPU (GB/s)")
    ap.add_argument("--modes", default="sync,async,prefetch,prefetch+1")
    ap.add_argument("--out", default=str(HERE / "results" / "offload_results.json"))
    args = ap.parse_args()

    cfg = MoEConfig(d_model=512, d_ff=1024, n_experts=16, top_k=2, n_layers=8)
    print("Đang tạo trọng số mọi expert trong RAM (không tính vào thời gian đo)...", flush=True)
    for layer in range(cfg.n_layers):
        for e in range(cfg.n_experts):
            expert_weights(cfg, layer, e)
    mb = sum(w.nbytes for w in expert_weights(cfg, 0, 0)) / 1e6
    print(f"Mô hình: {cfg}")
    print(f"  mỗi expert {mb:.1f} MB, chép mất {mb / 1000 / args.pcie_gbs * 1000:.1f} ms ở {args.pcie_gbs:g} GB/s;"
          f" attention giả lập {args.attn_ms:g} ms/lớp\n")
    print(f"{'batch':>5} {'chế độ':>11} {'ms/bước':>8} {'nhanh hơn':>10} {'chép MB':>8} {'phí MB':>7} {'đoán trúng':>11} {'sai số':>8}")

    rows = []
    for b in [int(v) for v in args.batch.split(",")]:
        batches = [make_tokens(cfg, b, seed=1000 + i) for i in range(args.steps)]
        refs = [reference_forward(cfg, x) for x in batches]
        base = None
        for mode in args.modes.split(","):
            r = await run_mode(cfg, mode, batches, refs, args.attn_ms, args.pcie_gbs)
            base = base or r["ms_per_step"]
            r.update(batch=b, speedup_vs_sync=round(base / r["ms_per_step"], 2))
            rows.append(r)
            hit = "-" if r["hit_rate"] is None else f"{r['hit_rate'] * 100:.0f}%"
            print(f"{b:>5} {mode:>11} {r['ms_per_step']:>8.1f} {r['speedup_vs_sync']:>9.2f}x"
                  f" {r['loaded_mb_per_step']:>8.1f} {r['wasted_mb_per_step']:>7.1f} {hit:>11} {r['max_abs_err']:>8.0e}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"config": cfg.to_dict(), "attn_ms": args.attn_ms, "pcie_gbs": args.pcie_gbs,
                               "steps": args.steps, "results": rows}, indent=2, ensure_ascii=False))
    print(f"\nĐã lưu kết quả vào {out}")


if __name__ == "__main__":
    run(main())

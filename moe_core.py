"""Lõi tính toán MoE (numpy), dùng chung cho router, expert node và bản tham chiếu.

Mô hình "đồ chơi" gồm n_layers khối, mỗi khối:
    x = x + mixer(rms_norm(x))   # đứng thay cho attention, chạy ở router
    x = x + moe(rms_norm(x))     # FFN dạng MoE, các expert chạy ở expert node

Trọng số được sinh từ seed, nên container nào cũng tự tạo đúng trọng số của
expert mình giữ, không cần gửi trọng số qua mạng.
"""
from dataclasses import asdict, dataclass
from functools import lru_cache

import numpy as np


@dataclass(frozen=True)
class MoEConfig:
    d_model: int = 256     # kích thước vector của mỗi token
    d_ff: int = 512        # kích thước lớp ẩn trong mỗi expert
    n_experts: int = 8     # số expert mỗi lớp
    top_k: int = 2         # mỗi token được gửi tới bao nhiêu expert
    n_layers: int = 4
    seed: int = 0

    def to_dict(self):
        return asdict(self)


def _rng(cfg, *tag):
    return np.random.default_rng([cfg.seed, *tag])


def _branch_scale(cfg):
    # Thu nhỏ đầu ra mỗi nhánh residual (cách GPT-2 làm) để luồng residual ổn định.
    return 1.0 / np.sqrt(2 * cfg.n_layers)


@lru_cache(maxsize=None)
def expert_weights(cfg, layer, expert):
    r = _rng(cfg, 1, layer, expert)
    w1 = r.standard_normal((cfg.d_model, cfg.d_ff), dtype=np.float32) / np.float32(np.sqrt(cfg.d_model))
    w2 = r.standard_normal((cfg.d_ff, cfg.d_model), dtype=np.float32) * np.float32(
        _branch_scale(cfg) / np.sqrt(cfg.d_ff))
    return w1, w2


@lru_cache(maxsize=None)
def gate_weights(cfg, layer):
    r = _rng(cfg, 2, layer)
    return r.standard_normal((cfg.d_model, cfg.n_experts), dtype=np.float32) / np.float32(np.sqrt(cfg.d_model))


@lru_cache(maxsize=None)
def mixer_weights(cfg, layer):
    r = _rng(cfg, 3, layer)
    wa = r.standard_normal((cfg.d_model, 2 * cfg.d_model), dtype=np.float32) / np.float32(np.sqrt(cfg.d_model))
    wo = r.standard_normal((2 * cfg.d_model, cfg.d_model), dtype=np.float32) * np.float32(
        _branch_scale(cfg) / np.sqrt(2 * cfg.d_model))
    return wa, wo


def rms_norm(x, eps=1e-6):
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + np.float32(eps))


def mixer_forward(x, weights):
    """Khối đứng thay attention (có residual)."""
    wa, wo = weights
    return x + np.tanh(rms_norm(x) @ wa) @ wo


def expert_forward(x, w1, w2):
    """Một expert = mạng FFN 2 lớp với ReLU."""
    return np.maximum(x @ w1, np.float32(0)) @ w2


def route(hn, wg, top_k):
    """Router (gating): chọn top-k expert cho mỗi token, trọng số = softmax trên top-k."""
    logits = hn @ wg
    idx = np.argsort(-logits, axis=1, kind="stable")[:, :top_k]
    sel = np.take_along_axis(logits, idx, axis=1)
    p = np.exp(sel - sel.max(axis=1, keepdims=True))
    return idx, (p / p.sum(axis=1, keepdims=True)).astype(np.float32)


def dispatch_plan(idx, n_experts):
    """{expert: (chỉ số token, vị trí trong top-k)} cho các expert có token."""
    plan = {}
    for e in range(n_experts):
        tok, slot = np.nonzero(idx == e)
        if tok.size:
            plan[e] = (tok, slot)
    return plan


def combine(shape, plan, w, outputs):
    """Gộp kết quả các expert lại theo trọng số của router."""
    out = np.zeros(shape, np.float32)
    for e in sorted(plan):
        tok, slot = plan[e]
        out[tok] += w[tok, slot][:, None] * outputs[e]
    return out


def moe_local(cfg, layer, hn):
    idx, w = route(hn, gate_weights(cfg, layer), cfg.top_k)
    plan = dispatch_plan(idx, cfg.n_experts)
    outs = {e: expert_forward(hn[tok], *expert_weights(cfg, layer, e)) for e, (tok, _) in plan.items()}
    return combine(hn.shape, plan, w, outs)


def reference_forward(cfg, x):
    """Chạy toàn bộ mô hình trong một tiến trình, dùng làm đáp án để đối chiếu."""
    for layer in range(cfg.n_layers):
        x = mixer_forward(x, mixer_weights(cfg, layer))
        x = x + moe_local(cfg, layer, rms_norm(x))
    return x


def make_tokens(cfg, n_tokens, seed=123):
    return np.random.default_rng(seed).standard_normal((n_tokens, cfg.d_model), dtype=np.float32)

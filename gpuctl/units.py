"""Đọc giá trị theo kiểu Docker: dung lượng (8GiB, 512m) và tỉ lệ (30%, 0.3)."""
from __future__ import annotations

import math
import re

_UNITS = {
    "": 1, "b": 1,
    "k": 2**10, "kb": 2**10, "kib": 2**10,
    "m": 2**20, "mb": 2**20, "mib": 2**20,
    "g": 2**30, "gb": 2**30, "gib": 2**30,
    "t": 2**40, "tb": 2**40, "tib": 2**40,
}


def parse_memory(value):
    """'8GiB', '8g', '512MiB' hoặc số byte -> số byte. Giống Docker, k/m/g là bội của 1024."""
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(f"dung lượng không hợp lệ: {value!r}")
    if isinstance(value, (int, float)):
        nbytes = int(value)
    else:
        m = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*([A-Za-z]*)\s*", str(value))
        if not m or m.group(2).lower() not in _UNITS:
            raise ValueError(f"không đọc được dung lượng {value!r} (ví dụ hợp lệ: 8GiB, 512MiB, 4g)")
        nbytes = int(float(m.group(1)) * _UNITS[m.group(2).lower()])
    if nbytes <= 0:
        raise ValueError(f"dung lượng phải lớn hơn 0: {value!r}")
    return nbytes


def parse_fraction(value):
    """'30%', 30 hoặc 0.3 -> 0.3, tức phần SM của một GPU nguyên chiếc."""
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(f"tỉ lệ SM không hợp lệ: {value!r}")
    text = str(value).strip()
    try:
        if text.endswith("%"):
            frac = float(text[:-1]) / 100
        else:
            frac = float(text)
            if frac > 1:
                frac /= 100  # viết 30 nghĩa là 30%
    except ValueError:
        raise ValueError(f"không đọc được tỉ lệ SM {value!r} (ví dụ hợp lệ: 30%, 0.3)") from None
    if not 0 < frac <= 1:
        raise ValueError(f"tỉ lệ SM phải nằm trong khoảng (0%, 100%]: {value!r}")
    return frac


def to_mib(nbytes):
    return int(nbytes // 2**20)


def ceil_pct(frac):
    """0.3 -> 30, 0.301 -> 31; luôn trong [1, 100]."""
    return min(100, max(1, math.ceil(round(frac * 100, 6))))


def fmt_bytes(nbytes):
    if not nbytes:
        return "-"
    if nbytes >= 2**30:
        return f"{nbytes / 2**30:.1f} GiB"
    return f"{nbytes / 2**20:.0f} MiB"


def fmt_pct(frac):
    return "-" if frac is None else f"{frac * 100:.0f}%"

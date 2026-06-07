"""Configure matplotlib Chinese font support."""

from __future__ import annotations

import platform

import matplotlib.pyplot as plt


def setup_chinese_font(preferred: str | None = None) -> None:
    system = platform.system()
    candidates = []
    if system == "Windows":
        candidates = ["Microsoft YaHei", "SimHei", "SimSun"]
    elif system == "Darwin":
        candidates = ["PingFang SC", "Heiti SC", "STHeiti"]
    else:
        candidates = ["WenQuanYi Micro Hei", "Noto Sans CJK SC", "DejaVu Sans"]

    if preferred:
        candidates = [preferred] + [c for c in candidates if c != preferred]

    plt.rcParams["font.sans-serif"] = candidates + ["DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

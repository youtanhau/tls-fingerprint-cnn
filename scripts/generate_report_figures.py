#!/usr/bin/env python3
"""Batch 300-DPI Chinese academic figure generator for the TLS 1.3 fingerprinting report.

Strictly read-only with respect to existing codebase, datasets, checkpoints, and logs:
- Reads verified metrics from ``runs/comparison_summary.json``.
- Performs read-only inference (``torch.no_grad()``) via ``evaluate.py`` on existing
  ``data/*.npz`` and ``runs/*/best_model.pt`` to render exact test-set confusion matrices
  (gracefully skips with a clear terminal notice if ``.npz`` / ``.pt`` files are absent).
- Explicitly reports and skips unrecorded plots (such as per-epoch numerical curves or
  multi-seed classification error bars) rather than fabricating any unlogged values.
- Outputs unified 300-DPI PNG figures to ``reports/figures/``.
"""

from __future__ import annotations

from decimal import Decimal, ROUND_HALF_UP
import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".mplconfig"))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

TARGET_DPI = 300
OUT_DIR = PROJECT_ROOT / "reports" / "figures"
SUMMARY_JSON = PROJECT_ROOT / "runs" / "comparison_summary.json"

# Unified academic color palette (IEEE / ACM colorblind-friendly tones)
PALETTE = {
    "navy": "#1B4965",
    "coral": "#C0392B",
    "teal": "#2A9D8F",
    "amber": "#D97706",
    "slate": "#5C6B73",
    "light_bg": "#F7F9FB",
    "border": "#CBD5E1",
}

CLASS_DISPLAY_NAMES = {
    "json_probe": "json_probe\n(短JSON探测)",
    "static_asset": "static_asset\n(静态资源块)",
    "chunked_stream": "chunked_stream\n(分块流式)",
    "large_download": "large_download\n(大文件下载)",
    "high_freq_rpc": "high_freq_rpc\n(多轮短交互)",
    "mixed_multipart": "mixed_multipart\n(混合多段)",
}


def configure_chinese_academic_style() -> str:
    """Auto-detect available CJK font across Windows/macOS/Linux and configure rcParams."""
    candidates = [
        "Microsoft YaHei",
        "SimHei",
        "PingFang SC",
        "Hiragino Sans GB",
        "Noto Sans CJK SC",
        "Source Han Sans SC",
        "WenQuanYi Micro Hei",
        "SimSun",
    ]
    available = {f.name for f in fm.fontManager.ttflist}
    chosen = next((name for name in candidates if name in available), "DejaVu Sans")

    plt.rcParams.update(
        {
            "font.sans-serif": [chosen, "DejaVu Sans"],
            "axes.unicode_minus": False,
            "figure.dpi": TARGET_DPI,
            "savefig.dpi": TARGET_DPI,
            "axes.edgecolor": "#334155",
            "axes.linewidth": 0.9,
            "axes.grid": True,
            "grid.linestyle": "--",
            "grid.alpha": 0.32,
            "grid.color": "#94A3B8",
            "xtick.color": "#1E293B",
            "ytick.color": "#1E293B",
            "text.color": "#0F172A",
        }
    )
    return chosen


def _style_ax(ax: plt.Axes, keep_top_right: bool = False) -> None:
    if not keep_top_right:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    ax.set_axisbelow(True)


def fmt_half_up(val: float, decimals: int = 1) -> str:
    """Format decimal value using commercial ROUND_HALF_UP (avoids IEEE-754 13.95 -> 13.9)."""
    quant = Decimal("1") if decimals == 0 else Decimal("0." + "0" * (decimals - 1) + "1")
    return str(Decimal(str(val)).quantize(quant, rounding=ROUND_HALF_UP))


# ---------------------------------------------------------------------------
# Figure 1: System Architecture & Attack-Defense Evaluation Pipeline
# ---------------------------------------------------------------------------


def draw_fig1_system_pipeline(out_path: Path) -> None:
    """Draw clean vector-to-300DPI system and attack/defense workflow diagram."""
    fig, ax = plt.subplots(figsize=(13.6, 6.2), dpi=TARGET_DPI)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 56)
    ax.axis("off")

    # Title banner
    ax.text(
        50,
        53.2,
        "TLS 1.3 加密流量记录层侧信道提取、1D-CNN 分类与随机填充攻防评估流程",
        ha="center",
        va="center",
        fontsize=13.5,
        fontweight="bold",
        color="#0F172A",
    )

    def add_box(
        x: float,
        y: float,
        w: float,
        h: float,
        title: str,
        body: str,
        edge_color: str,
        face_color: str = "#FFFFFF",
        title_bg: str | None = None,
    ) -> None:
        rect = mpatches.FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.4,rounding_size=1.1",
            linewidth=1.4,
            edgecolor=edge_color,
            facecolor=face_color,
        )
        ax.add_patch(rect)
        if title_bg:
            hdr_h = min(4.2, h * 0.30)
            hdr = mpatches.FancyBboxPatch(
                (x, y + h - hdr_h),
                w,
                hdr_h,
                boxstyle="round,pad=0.4,rounding_size=1.0",
                linewidth=0.0,
                edgecolor="none",
                facecolor=title_bg,
            )
            ax.add_patch(hdr)
            ax.text(
                x + w / 2,
                y + h - hdr_h / 2 + 0.1,
                title,
                ha="center",
                va="center",
                fontsize=10.2,
                fontweight="bold",
                color="#FFFFFF",
            )
            ax.text(
                x + w / 2,
                y + (h - hdr_h) / 2 - 0.1,
                body,
                ha="center",
                va="center",
                fontsize=8.8,
                color="#1E293B",
                linespacing=1.42,
            )
        else:
            ax.text(
                x + w / 2,
                y + h * 0.70,
                title,
                ha="center",
                va="center",
                fontsize=10.0,
                fontweight="bold",
                color=edge_color,
            )
            ax.text(
                x + w / 2,
                y + h * 0.33,
                body,
                ha="center",
                va="center",
                fontsize=8.6,
                color="#1E293B",
                linespacing=1.38,
            )

    def add_arrow(
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        label: str = "",
        color: str = "#334155",
        dx: float = 0.0,
        dy: float = 1.65,
        ha: str = "center",
    ) -> None:
        arr = mpatches.FancyArrowPatch(
            (x1, y1),
            (x2, y2),
            arrowstyle="-|>,head_length=6.0,head_width=3.8",
            mutation_scale=1.0,
            linewidth=1.45,
            color=color,
        )
        ax.add_patch(arr)
        if label:
            ax.text(
                (x1 + x2) / 2 + dx,
                (y1 + y2) / 2 + dy,
                label,
                ha=ha,
                va="center",
                fontsize=8.1,
                color=color,
                fontweight="bold",
                bbox={"boxstyle": "round,pad=0.15", "facecolor": "white", "edgecolor": "none", "alpha": 0.92},
            )

    # Top Row: Main Feature Extraction & 1D-CNN Classification Pipeline
    add_box(
        1.5,
        30.5,
        20.2,
        18.0,
        "1. 本地 HTTPS 靶场 (collector.py)",
        "• 6 类 HTTP/1.1 业务接口\n  (探测/静态块/流式/下载/多轮RPC/多段)\n• RSA-2048 自签名证书 + TLS 1.3 加密\n• 每类 180 条独立连接 (共 1,080 条/集)",
        edge_color=PALETTE["navy"],
        face_color="#F8FAFC",
        title_bg=PALETTE["navy"],
    )

    add_box(
        26.8,
        30.5,
        20.8,
        18.0,
        "2. 旁路探针与记录提取",
        "• TCP_NODELAY 透明中继监测\n• 解析 5B 明文 TLS 记录头定界\n• 超 1,460 B 记录按以太网 MSS 切片\n• 输出长度 X_len、方向 X_dir (±1)、间隔 X_iat",
        edge_color=PALETTE["navy"],
        face_color="#F8FAFC",
        title_bg=PALETTE["navy"],
    )

    add_box(
        52.7,
        30.5,
        20.5,
        18.0,
        "3. 特征对齐与切分 (dataset.py)",
        "• 截断/右侧补零至 seq_len = 128\n• 70/15/15 分层切分 (756/162/162, seed=42)\n• signed_len (1ch): sign(x)·ln(1+|x|)\n• len_iat (2ch): 叠加训练集 P95 归一化 IAT",
        edge_color=PALETTE["teal"],
        face_color="#F4FBF9",
        title_bg=PALETTE["teal"],
    )

    add_box(
        78.3,
        30.5,
        20.2,
        18.0,
        "4. TrafficCNN1D (model.py)",
        "• 3 层一维卷积块 (k=7, 5, 3)\n  Conv1d(64→128→256)+BN+GELU+MaxPool\n• 拼接 AdaptiveMaxPool + AvgPool (512维)\n• Dropout(0.3) + Linear(512→6) 输出类别",
        edge_color=PALETTE["teal"],
        face_color="#F4FBF9",
        title_bg=PALETTE["teal"],
    )

    add_arrow(22.2, 39.5, 26.3, 39.5, "TLS 密文流", dy=2.2)
    add_arrow(48.1, 39.5, 52.2, 39.5, ".npz 序列", dy=2.2)
    add_arrow(73.7, 39.5, 77.8, 39.5, "(B, C, 128)", dy=2.2)

    # Bottom Row: Defense Injection & Dual-Adversary Evaluation Loop
    add_box(
        2.0,
        4.5,
        28.2,
        18.5,
        "5. 随机响应填充防御 (--padding)",
        "• 服务端对各接口响应附加多尺度随机字节\n• 响应 >1 KB 时随机切为 2~6 片逐片 flush\n• 片间以 0.45 概率注入 0.5~1.8 ms 微时延抖动\n• 实测代价：均流字节 15,253→30,674 B (+101.10%)",
        edge_color=PALETTE["coral"],
        face_color="#FEF7F6",
        title_bg=PALETTE["coral"],
    )

    add_box(
        36.2,
        4.5,
        28.0,
        18.5,
        "6A. 非自适应攻击评估 (静态离线对手)",
        "• 冻结无填充基线权重 θ_unpad (基线 Acc 100.00%)\n• 直接对开启填充后的测试集 (N=162) 推理\n• 决策边界失配：Acc 骤降至 27.78% (-72.22 pp)\n• 验证防御上线初期的即时规避效能",
        edge_color=PALETTE["amber"],
        face_color="#FFFBEB",
        title_bg=PALETTE["amber"],
    )

    add_box(
        70.2,
        4.5,
        28.3,
        18.5,
        "6B. 自适应重训评估 (强预言机对手)",
        "• 攻击者采集填充后标注流从头重训 θ_adapt (35 轮)\n• 测试集 Acc 回升至 86.42% (仍较基线降 13.58 pp)\n• 多轮双向接口凭客户端负向请求骨架恢复 100% F1\n• 单轮同构 GET (probe vs static) 保留显著混淆 (~60% F1)",
        edge_color="#3B4252",
        face_color="#F8FAFC",
        title_bg="#3B4252",
    )

    # Vertical & horizontal connectors to defense row
    add_arrow(14.5, 23.6, 14.5, 29.9, "注入服务端响应扰动", color=PALETTE["coral"], dx=1.2, dy=0.0, ha="left")
    add_arrow(30.8, 13.8, 35.6, 13.8, "跨集直测", color=PALETTE["coral"], dy=2.2)
    add_arrow(64.8, 13.8, 69.6, 13.8, "对手重采重训", color="#3B4252", dy=2.2)
    add_arrow(88.4, 29.9, 88.4, 23.6, "evaluate.py 对比审计", color=PALETTE["teal"], dx=-1.2, dy=0.0, ha="right")

    fig.tight_layout(pad=0.6)
    fig.savefig(out_path, dpi=TARGET_DPI)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 2: Attack-Defense Experiment Overview (Overall + Per-Class F1)
# ---------------------------------------------------------------------------


def draw_fig2_attack_defense_overview(summary: dict, out_path: Path) -> None:
    """Plot overall Accuracy/Macro-F1 and per-class F1 across the 3 defense scenarios."""
    exp = summary["adaptive_padding_experiment"]
    base = exp["unpadded_baseline"]
    direct = exp["direct_cross_eval_unpadded_on_padded"]
    adapt = exp["adaptive_retrained_padded_on_padded"]

    fig, (ax1, ax2) = plt.subplots(
        1,
        2,
        figsize=(14.0, 5.8),
        dpi=TARGET_DPI,
        gridspec_kw={"width_ratios": [1.0, 1.55]},
    )

    # Panel (a): Overall Accuracy & Macro-F1
    scenarios = ["无填充基线\n(unpadded→unpadded)", "随机填充-非自适应\n(unpadded→padded)", "随机填充-自适应重训\n(padded→padded)"]
    accs = [base["accuracy"], direct["accuracy"], adapt["accuracy"]]
    f1s = [base["macro_f1"], direct["macro_f1"], adapt["macro_f1"]]

    x1 = np.arange(len(scenarios))
    w1 = 0.34
    bars_acc = ax1.bar(x1 - w1 / 2, accs, width=w1, color=PALETTE["navy"], label="测试集 Accuracy (%)", edgecolor="white")
    bars_f1 = ax1.bar(x1 + w1 / 2, f1s, width=w1, color=PALETTE["teal"], label="测试集 Macro-F1 (%)", edgecolor="white")

    for bar_group in (bars_acc, bars_f1):
        for b in bar_group:
            val = b.get_height()
            ax1.text(
                b.get_x() + b.get_width() / 2,
                val + 1.6,
                f"{val:.2f}%",
                ha="center",
                va="bottom",
                fontsize=8.6,
                fontweight="bold",
            )

    ax1.set_xticks(x1)
    ax1.set_xticklabels(scenarios, fontsize=9.2)
    ax1.set_ylabel("百分比 (%)", fontsize=10.2)
    ax1.set_ylim(0, 122)
    ax1.set_title("(a) 三种攻防态势下总体分类性能对比", fontsize=11.2, fontweight="bold", pad=10)
    ax1.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.94, fontsize=8.6)
    _style_ax(ax1)

    # Panel (b): Per-Class F1-Score Breakdown
    cls_keys = list(base["per_class"].keys())
    cls_labels = [CLASS_DISPLAY_NAMES.get(k, k) for k in cls_keys]
    f1_base = [base["per_class"][k]["f1"] for k in cls_keys]
    f1_dir = [direct["per_class"][k]["f1"] for k in cls_keys]
    f1_adp = [adapt["per_class"][k]["f1"] for k in cls_keys]

    x2 = np.arange(len(cls_keys))
    w2 = 0.26
    b1 = ax2.bar(x2 - w2, f1_base, width=w2, color=PALETTE["navy"], label="无填充基线 F1", edgecolor="white")
    b2 = ax2.bar(x2, f1_dir, width=w2, color=PALETTE["coral"], label="随机填充-非自适应 F1", edgecolor="white")
    b3 = ax2.bar(x2 + w2, f1_adp, width=w2, color=PALETTE["teal"], label="随机填充-自适应重训 F1", edgecolor="white")

    for grp in (b1, b2, b3):
        for b in grp:
            val = b.get_height()
            ax2.text(
                b.get_x() + b.get_width() / 2,
                val + 1.3,
                fmt_half_up(val, 1),
                ha="center",
                va="bottom",
                fontsize=7.3,
            )

    # Highlight single-turn GET residual confusion zone
    ax2.axvspan(-0.48, 1.48, color="#FEF2F2", alpha=0.55, zorder=0)
    ax2.text(
        0.5,
        111.0,
        "单轮同构 GET 接口：重训后仍显著混淆",
        ha="center",
        va="center",
        fontsize=8.4,
        color=PALETTE["coral"],
        fontweight="bold",
    )

    ax2.set_xticks(x2)
    ax2.set_xticklabels(cls_labels, fontsize=8.6)
    ax2.set_ylabel("F1-Score (%)", fontsize=10.2)
    ax2.set_ylim(0, 128)
    ax2.set_title("(b) 6 类加密业务接口在防御与自适应重训下的 F1 分化", fontsize=11.2, fontweight="bold", pad=10)
    ax2.legend(loc="upper right", ncol=3, frameon=True, facecolor="white", framealpha=0.95, fontsize=8.2)
    _style_ax(ax2)

    fig.text(
        0.5,
        0.012,
        "注：所有指标均源自仓库真实评估记录（单次受控运行 seed=42，特征模式 signed_len，独立测试集 N=162，每类 Support=27；仓库无多次随机种子运行记录，故不叠加误差棒）。",
        ha="center",
        va="bottom",
        fontsize=8.3,
        color="#475569",
    )
    fig.tight_layout(rect=[0.0, 0.04, 1.0, 1.0])
    fig.savefig(out_path, dpi=TARGET_DPI)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 3: Feature Ablation (signed_len vs len_iat) & CPU Latency Overhead
# ---------------------------------------------------------------------------


def draw_fig3_feature_ablation(summary: dict, out_path: Path) -> None:
    """Compare 1-channel signed_len vs 2-channel len_iat classification & CPU latency."""
    feat = summary["feature_mode_and_inference_overhead"]
    s1 = feat["signed_len_1ch"]
    s2 = feat["len_iat_2ch"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.3), dpi=TARGET_DPI)

    # Panel (a): Classification metrics comparison
    metric_names = [
        "无填充测试集\nAccuracy (%)",
        "无填充测试集\nMacro-F1 (%)",
        "非自适应直测有填充\nAccuracy (%)",
    ]
    v1 = [s1["accuracy"], s1["macro_f1"], s1["direct_on_padded_accuracy"]]
    v2 = [s2["accuracy"], s2["macro_f1"], s2["direct_on_padded_accuracy"]]

    x1 = np.arange(len(metric_names))
    w = 0.33
    b_s1 = ax1.bar(
        x1 - w / 2,
        v1,
        width=w,
        color=PALETTE["navy"],
        label=f"signed_len (1通道, {s1['trainable_params']:,} 参数)",
        edgecolor="white",
    )
    b_s2 = ax1.bar(
        x1 + w / 2,
        v2,
        width=w,
        color=PALETTE["amber"],
        label=f"len_iat (2通道, {s2['trainable_params']:,} 参数)",
        edgecolor="white",
    )

    for grp in (b_s1, b_s2):
        for b in grp:
            val = b.get_height()
            ax1.text(
                b.get_x() + b.get_width() / 2,
                val + 1.6,
                f"{val:.2f}%",
                ha="center",
                va="bottom",
                fontsize=8.6,
                fontweight="bold",
            )

    ax1.text(
        2.0,
        62.0,
        "注：无填充测试集\n100.00% (162/162) vs 99.38% (161/162)\n仅差 1 条样本，统计上无显著差异",
        ha="center",
        va="center",
        fontsize=8.0,
        color="#334155",
        linespacing=1.35,
        bbox={"boxstyle": "round,pad=0.4", "facecolor": "#F8FAFC", "edgecolor": "#CBD5E1"},
    )
    ax1.set_xticks(x1)
    ax1.set_xticklabels(metric_names, fontsize=9.2)
    ax1.set_ylabel("百分比 (%)", fontsize=10.2)
    ax1.set_ylim(0, 124)
    ax1.set_title("(a) 单/双通道特征在无填充与直测防御下的表现", fontsize=11.0, fontweight="bold", pad=10)
    ax1.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.95, fontsize=8.4)
    _style_ax(ax1)

    # Panel (b): CPU forward inference latency with genuine 400-run ± std error bars
    lat_labels = ["单 Batch 前向推理\n(Batch Size = 32)", "单样本实时前向推理\n(Batch Size = 1)"]
    m_s1 = [s1["batch32_ms_mean"], s1["single_sample_b1_ms_mean"]]
    e_s1 = [s1["batch32_ms_std"], s1["single_sample_b1_ms_std"]]
    m_s2 = [s2["batch32_ms_mean"], s2["single_sample_b1_ms_mean"]]
    e_s2 = [s2["batch32_ms_std"], s2["single_sample_b1_ms_std"]]

    x2 = np.arange(len(lat_labels))
    l1 = ax2.bar(
        x2 - w / 2,
        m_s1,
        yerr=e_s1,
        capsize=5,
        width=w,
        color=PALETTE["navy"],
        error_kw={"elinewidth": 1.3, "ecolor": "#0F172A"},
        label="signed_len (1通道)",
        edgecolor="white",
    )
    l2 = ax2.bar(
        x2 + w / 2,
        m_s2,
        yerr=e_s2,
        capsize=5,
        width=w,
        color=PALETTE["amber"],
        error_kw={"elinewidth": 1.3, "ecolor": "#0F172A"},
        label="len_iat (2通道, +0.31% 参数)",
        edgecolor="white",
    )

    for bars, errs in ((l1, e_s1), (l2, e_s2)):
        for b, sd in zip(bars, errs):
            val = b.get_height()
            ax2.text(
                b.get_x() + b.get_width() / 2,
                val + sd + 0.22,
                f"{val:.2f}±{sd:.2f} ms",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
            )

    ax2.set_xticks(x2)
    ax2.set_xticklabels(lat_labels, fontsize=9.4)
    ax2.set_ylabel("CPU 前向推理耗时 (ms)", fontsize=10.2)
    ax2.set_ylim(0, 8.8)
    ax2.set_title("(b) CPU 前向推理延迟对比（预热 60 次后连续计时 400 次均值±标准差）", fontsize=10.8, fontweight="bold", pad=10)
    ax2.legend(loc="upper right", frameon=True, facecolor="white", fontsize=8.8)
    _style_ax(ax2)

    fig.text(
        0.5,
        0.012,
        "注：仓库未记录 len_iat 在有填充集上的自适应重训结果，故图 (a) 仅展示已有实测项；图 (b) 误差棒为 400 次前向推理实测标准差（不含特征预处理耗时）。",
        ha="center",
        va="bottom",
        fontsize=8.2,
        color="#475569",
    )
    fig.tight_layout(rect=[0.0, 0.04, 1.0, 1.0])
    fig.savefig(out_path, dpi=TARGET_DPI)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 4: 1x3 Confusion Matrices from Read-Only Test-Split Inference
# ---------------------------------------------------------------------------


def draw_fig4_confusion_matrices(out_path: Path) -> bool:
    """Compute genuine test-split confusion matrices via read-only inference and plot 1x3 grid."""
    unpad_npz = PROJECT_ROOT / "data" / "unpadded.npz"
    pad_npz = PROJECT_ROOT / "data" / "padded.npz"
    unpad_ckpt = PROJECT_ROOT / "runs" / "unpadded" / "best_model.pt"
    adapt_ckpt = PROJECT_ROOT / "runs" / "adaptive_padded" / "best_model.pt"

    required_files = [unpad_npz, pad_npz, unpad_ckpt, adapt_ckpt]
    missing = [str(p.relative_to(PROJECT_ROOT)) for p in required_files if not p.exists()]
    if missing:
        print(f"  [SKIP] 混淆矩阵图跳过：本地缺少未纳入 Git 追踪的数据/权重文件 {missing}")
        return False

    from evaluate import evaluate_dataset_with_checkpoint

    device = torch.device("cpu")
    m_base = evaluate_dataset_with_checkpoint(unpad_npz, unpad_ckpt, device, "base", split="test")
    m_direct = evaluate_dataset_with_checkpoint(pad_npz, unpad_ckpt, device, "direct", split="test")
    m_adapt = evaluate_dataset_with_checkpoint(pad_npz, adapt_ckpt, device, "adapt", split="test")

    panels = [
        ("(a) 无填充基线 (unpadded→unpadded)", m_base),
        ("(b) 随机填充-非自适应 (unpadded→padded)", m_direct),
        ("(c) 随机填充-自适应重训 (padded→padded)", m_adapt),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(15.6, 5.4), dpi=TARGET_DPI)
    for ax, (title, m) in zip(axes, panels):
        cm = m.confusion_matrix
        row_sums = np.maximum(cm.sum(axis=1, keepdims=True), 1)
        cm_norm = cm / row_sums * 100.0

        ax.grid(False)
        im = ax.imshow(cm_norm, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=100.0)
        n_cls = len(m.label_names)
        ticks = np.arange(n_cls)
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        ax.set_xticklabels(m.label_names, rotation=32, ha="right", fontsize=8.3)
        ax.set_yticklabels(m.label_names, fontsize=8.3)
        ax.set_xlabel("预测类别 (Predicted)", fontsize=9.3)
        if ax is axes[0]:
            ax.set_ylabel("真实类别 (True Label)", fontsize=9.5)
        ax.set_title(
            f"{title}\nAcc = {m.accuracy * 100:.2f}% | Macro-F1 = {m.macro_f1 * 100:.2f}%",
            fontsize=9.8,
            fontweight="bold",
            pad=8,
        )

        for r in range(n_cls):
            for c in range(n_cls):
                cnt = int(cm[r, c])
                pct = cm_norm[r, c]
                cell_str = f"{cnt}\n({pct:.0f}%)" if cnt > 0 else "0"
                ax.text(
                    c,
                    r,
                    cell_str,
                    ha="center",
                    va="center",
                    fontsize=7.6 if cnt > 0 else 8.0,
                    fontweight="bold" if cnt > 0 else "normal",
                    color="white" if pct > 52.0 else "#0F172A",
                )

    fig.subplots_adjust(left=0.075, right=0.895, top=0.86, bottom=0.22, wspace=0.28)
    cbar_ax = fig.add_axes([0.915, 0.23, 0.014, 0.62])
    cbar = fig.colorbar(im, cax=cbar_ax)
    cbar.set_label("行归一化召回比例 (%)", fontsize=9.2)

    fig.text(
        0.5,
        0.01,
        "注：基于只读加载本地 best_model.pt 在分层独立测试集（seed=42，N=162，每类 27 条）上的真实逐样本预测输出绘制；单元格格式为“样本计数 (行百分比)”。",
        ha="center",
        va="bottom",
        fontsize=8.2,
        color="#475569",
    )
    fig.savefig(out_path, dpi=TARGET_DPI)
    plt.close(fig)
    return True


# ---------------------------------------------------------------------------
# Figure 5: Per-Class Bandwidth & Packet Overhead vs. Adaptive Residual Error
# ---------------------------------------------------------------------------


def draw_fig5_bandwidth_overhead(summary: dict, out_path: Path) -> None:
    """Plot per-class byte/packet overhead alongside adaptive residual classification error."""
    bw = summary["bandwidth_overhead"]
    rows = bw["per_class_traffic"]
    adapt_pc = summary["adaptive_padding_experiment"]["adaptive_retrained_padded_on_padded"]["per_class"]

    labels = [r["label"] for r in rows] + ["全集平均"]
    u_kb = [r["unpadded_avg_bytes"] / 1000.0 for r in rows] + [bw["unpadded_mean_flow_bytes"] / 1000.0]
    p_kb = [r["padded_avg_bytes"] / 1000.0 for r in rows] + [bw["padded_mean_flow_bytes"] / 1000.0]
    ov_pcts = [r["overhead_pct"] for r in rows] + [bw["overhead_pct"]]

    fig, (ax1, ax2) = plt.subplots(
        1,
        2,
        figsize=(14.0, 5.4),
        dpi=TARGET_DPI,
        gridspec_kw={"width_ratios": [1.35, 1.0]},
    )

    # Panel (a): Average single-flow bytes (KB) before & after random padding
    x1 = np.arange(len(labels))
    w = 0.35
    b_u = ax1.bar(x1 - w / 2, u_kb, width=w, color=PALETTE["navy"], label="无填充平均单流体积 (KB)", edgecolor="white")
    b_p = ax1.bar(x1 + w / 2, p_kb, width=w, color=PALETTE["coral"], label="随机填充后平均单流体积 (KB)", edgecolor="white")

    for idx, (bu, bp, ov) in enumerate(zip(b_u, b_p, ov_pcts)):
        ax1.text(
            bp.get_x() + bp.get_width() / 2,
            bp.get_height() + 1.0,
            f"+{fmt_half_up(ov, 1)}%",
            ha="center",
            va="bottom",
            fontsize=8.0,
            fontweight="bold",
            color=PALETTE["coral"],
        )
        ax1.text(
            bu.get_x() + bu.get_width() / 2,
            bu.get_height() + 0.8,
            fmt_half_up(u_kb[idx], 1),
            ha="center",
            va="bottom",
            fontsize=7.6,
            color="#334155",
        )

    ax1.axvline(5.5, linestyle=":", color="#64748B", linewidth=1.1)
    ax1.set_xticks(x1)
    ax1.set_xticklabels(labels, rotation=22, ha="right", fontsize=8.8)
    ax1.set_ylabel("平均单流传输字节数 (10³ Bytes)", fontsize=10.0)
    ax1.set_ylim(0, 63)
    ax1.set_title("(a) 随机响应填充前后的单流传输体积与相对增幅 (N=1,080/集)", fontsize=10.8, fontweight="bold", pad=10)
    ax1.legend(loc="upper left", frameon=True, facecolor="white", fontsize=8.6)
    _style_ax(ax1)

    # Panel (b): Bandwidth overhead (%) vs. Adaptive residual classification error (100 - F1 %)
    cls_only = [r["label"] for r in rows]
    cls_ov = [r["overhead_pct"] for r in rows]
    residual_err = [100.0 - adapt_pc[name]["f1"] for name in cls_only]

    x2 = np.arange(len(cls_only))
    ax2_twin = ax2.twinx()
    ax2_twin.grid(False)

    bars_ov = ax2.bar(x2 - 0.18, cls_ov, width=0.34, color="#94A3B8", label="相对带宽增幅 (%)", edgecolor="white")
    bars_err = ax2_twin.bar(
        x2 + 0.18,
        residual_err,
        width=0.34,
        color=PALETTE["teal"],
        label="自适应重训后残余误差 (100%-F1)",
        edgecolor="white",
    )

    for b in bars_err:
        val = b.get_height()
        ax2_twin.text(
            b.get_x() + b.get_width() / 2,
            val + 1.2,
            f"{val:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.0,
            fontweight="bold",
            color=PALETTE["teal"],
        )

    ax2.set_xticks(x2)
    ax2.set_xticklabels(cls_only, rotation=24, ha="right", fontsize=8.6)
    ax2.set_ylabel("相对带宽开销增幅 (%)", fontsize=9.8, color="#475569")
    ax2_twin.set_ylabel("自适应重训后残余错误率 100%-F1 (%)", fontsize=9.8, color=PALETTE["teal"])
    ax2.set_ylim(0, 560)
    ax2_twin.set_ylim(0, 55)
    ax2.spines["top"].set_visible(False)
    ax2_twin.spines["top"].set_visible(False)
    ax2.set_title("(b) 各接口带宽投入与抗自适应重训收益的不对称性", fontsize=10.8, fontweight="bold", pad=10)

    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2_twin.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, loc="upper right", frameon=True, facecolor="white", fontsize=8.2)

    fig.tight_layout()
    fig.savefig(out_path, dpi=TARGET_DPI)
    plt.close(fig)


def verify_saved_figures(paths: list[Path]) -> None:
    """Verify every generated PNG is non-empty and embeds 300 DPI metadata."""
    print("\n[Figure Verification] 已生成高清图片核查清单：")
    for p in paths:
        if not p.exists() or p.stat().st_size == 0:
            raise RuntimeError(f"Generated figure missing or empty: {p}")
        with Image.open(p) as im:
            dpi_info = im.info.get("dpi", (0, 0))
            print(
                f"  - {p.relative_to(PROJECT_ROOT)} | "
                f"pixels={im.width}x{im.height} | "
                f"dpi=({round(dpi_info[0])}, {round(dpi_info[1])}) | "
                f"size={p.stat().st_size:,} B"
            )


def main() -> None:
    if not SUMMARY_JSON.exists():
        raise FileNotFoundError(f"Missing required real summary data: {SUMMARY_JSON}")

    chosen_font = configure_chinese_academic_style()
    summary = json.loads(SUMMARY_JSON.read_text(encoding="utf-8"))
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 76)
    print(f"[Generate Figures] 检测到可用中文字体: {chosen_font} | 目标分辨率: {TARGET_DPI} DPI")
    print("[Missing / Skipped Audit] 真实数据边界与跳过项核查：")
    print("  1. [SKIP] 逐轮训练 Loss/Accuracy 折线重绘：仓库未保存逐 epoch 数值日志 (history.csv/json)，严守不反推/不编造原则跳过重绘。")
    print("  2. [NOTE] 分类指标多次运行误差棒：仓库仅含单一种子 (seed=42) 运行结果，柱状图不叠加虚拟误差棒并在图注中注明；CPU 延迟图使用实测 400 次标准差绘制真实误差棒。")
    print("  3. [SKIP] len_iat 双通道自适应重训对比项：仓库无 padded.npz + len_iat 重训记录，不绘制未测柱项。")
    print("=" * 76)

    generated: list[Path] = []

    f1 = OUT_DIR / "fig1_system_pipeline.png"
    draw_fig1_system_pipeline(f1)
    generated.append(f1)

    f2 = OUT_DIR / "fig2_attack_defense_overview.png"
    draw_fig2_attack_defense_overview(summary, f2)
    generated.append(f2)

    f3 = OUT_DIR / "fig3_feature_ablation_overhead.png"
    draw_fig3_feature_ablation(summary, f3)
    generated.append(f3)

    f4 = OUT_DIR / "fig4_confusion_matrices.png"
    if draw_fig4_confusion_matrices(f4):
        generated.append(f4)

    f5 = OUT_DIR / "fig5_bandwidth_overhead.png"
    draw_fig5_bandwidth_overhead(summary, f5)
    generated.append(f5)

    verify_saved_figures(generated)
    print("=" * 76)


if __name__ == "__main__":
    main()

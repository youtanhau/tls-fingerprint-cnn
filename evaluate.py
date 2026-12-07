#!/usr/bin/env python3
"""Evaluation, defense comparison, and overhead summary suite for TLS fingerprinting.

Supports:
1. Single-dataset evaluation mode (``--data`` + ``--model``).
2. Defense comparison mode (``--unpadded-data`` + ``--padded-data`` with either
   a shared ``--model`` / ``--unpadded-model`` or dedicated ``--unpadded-model``
   and ``--padded-model`` adaptive retraining checkpoints).
3. Optional feature-mode & CPU/GPU inference latency benchmark (``--len-iat-model``)
   and structured report export (``--summary-dir`` -> ``comparison_summary.json``
   & ``comparison_summary.md``).
"""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parent / ".mplconfig"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from dataset import (
    FEATURE_MODES,
    TrafficSequenceDataset,
    build_feature_tensor,
    create_dataloaders,
    load_npz_archive,
)
from model import TrafficCNN1D, count_params


@dataclass
class EvalMetrics:
    """Classification metrics and byte statistics for one evaluated dataset."""

    tag: str
    accuracy: float
    macro_f1: float
    precisions: np.ndarray
    recalls: np.ndarray
    f1s: np.ndarray
    supports: np.ndarray
    confusion_matrix: np.ndarray
    label_names: list[str]
    mean_flow_bytes: float


def load_checkpoint_compat(ckpt_path: str | Path, device: torch.device) -> dict[str, object]:
    """Load PyTorch checkpoint safely across PyTorch versions."""
    path = Path(ckpt_path)
    if not path.exists():
        raise FileNotFoundError(f"Model checkpoint not found: {path}")
    try:
        return torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=device)


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    label_names: list[str],
    tag: str,
    mean_flow_bytes: float,
) -> EvalMetrics:
    """Compute confusion matrix, Accuracy, Macro-F1, and per-class Precision/Recall."""
    num_classes = len(label_names)
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(cm, (y_true, y_pred), 1)

    total = int(cm.sum())
    accuracy = float(np.trace(cm) / total) if total > 0 else 0.0

    precisions = np.zeros(num_classes, dtype=np.float64)
    recalls = np.zeros(num_classes, dtype=np.float64)
    f1s = np.zeros(num_classes, dtype=np.float64)
    supports = cm.sum(axis=1).astype(np.int64)

    for c in range(num_classes):
        tp = float(cm[c, c])
        fp = float(cm[:, c].sum() - cm[c, c])
        fn = float(cm[c, :].sum() - cm[c, c])
        p = tp / (tp + fp) if (tp + fp) > 0.0 else 0.0
        r = tp / (tp + fn) if (tp + fn) > 0.0 else 0.0
        f1 = (2.0 * p * r / (p + r)) if (p + r) > 0.0 else 0.0
        precisions[c] = p
        recalls[c] = r
        f1s[c] = f1

    macro_f1 = float(np.mean(f1s)) if num_classes > 0 else 0.0
    return EvalMetrics(
        tag=tag,
        accuracy=accuracy,
        macro_f1=macro_f1,
        precisions=precisions,
        recalls=recalls,
        f1s=f1s,
        supports=supports,
        confusion_matrix=cm,
        label_names=label_names,
        mean_flow_bytes=mean_flow_bytes,
    )


def build_eval_loader(
    npz_path: str | Path,
    feature_mode: str,
    seq_len: int,
    iat_scale: float | None,
    batch_size: int,
    seed: int,
    split: str,
) -> tuple[DataLoader, list[str], float]:
    """Create evaluation DataLoader on either stratified ``test`` split or ``all`` samples."""
    if split == "test":
        _, _, test_loader, meta = create_dataloaders(
            npz_path=npz_path,
            seq_len=seq_len,
            feature_mode=feature_mode,
            batch_size=batch_size,
            seed=seed,
            iat_scale=iat_scale,
        )
        return (
            test_loader,
            [str(n) for n in meta["label_names"]],  # type: ignore[union-attr]
            float(meta["mean_flow_bytes"]),
        )

    archive = load_npz_archive(npz_path)
    features, _ = build_feature_tensor(
        archive=archive,
        seq_len=seq_len,
        feature_mode=feature_mode,
        iat_scale=iat_scale,
    )
    ds = TrafficSequenceDataset(features, archive.y)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False)
    return loader, archive.label_names, archive.mean_flow_bytes


def evaluate_dataset_with_checkpoint(
    npz_path: str | Path,
    ckpt_path: str | Path,
    device: torch.device,
    tag: str,
    batch_size: int = 32,
    feature_mode_override: str | None = None,
    seq_len_override: int | None = None,
    split: str = "test",
) -> EvalMetrics:
    """Load checkpoint, run inference on ``npz_path``, and compute full metrics."""
    ckpt = load_checkpoint_compat(ckpt_path, device)
    feature_mode = str(feature_mode_override or ckpt.get("feature_mode", "signed_len"))
    seq_len = int(seq_len_override or ckpt.get("seq_len", 128))
    iat_scale = float(ckpt["iat_scale"]) if "iat_scale" in ckpt else None
    seed = int(ckpt.get("seed", 42))
    in_channels = int(ckpt["in_channels"])
    num_classes = int(ckpt["num_classes"])

    expected_ch = 1 if feature_mode == "signed_len" else 2
    if expected_ch != in_channels:
        raise ValueError(
            f"Checkpoint {ckpt_path} expects in_channels={in_channels}, "
            f"but feature_mode={feature_mode!r} produces {expected_ch} channel(s)."
        )

    loader, label_names, mean_flow_bytes = build_eval_loader(
        npz_path=npz_path,
        feature_mode=feature_mode,
        seq_len=seq_len,
        iat_scale=iat_scale,
        batch_size=batch_size,
        seed=seed,
        split=split,
    )
    if len(label_names) != num_classes:
        raise ValueError(
            f"Dataset class count ({len(label_names)}) != checkpoint num_classes ({num_classes})."
        )

    model = TrafficCNN1D(in_channels=in_channels, num_classes=num_classes).to(device)
    model.load_state_dict(ckpt["model_state_dict"])  # type: ignore[arg-type]
    model.eval()

    all_preds: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []
    with torch.no_grad():
        for inputs, targets in loader:
            logits = model(inputs.to(device))
            preds = logits.argmax(dim=1).cpu().numpy()
            all_preds.append(preds)
            all_targets.append(targets.numpy())

    y_pred = np.concatenate(all_preds, axis=0)
    y_true = np.concatenate(all_targets, axis=0)
    return compute_classification_metrics(
        y_true=y_true,
        y_pred=y_pred,
        label_names=label_names,
        tag=tag,
        mean_flow_bytes=mean_flow_bytes,
    )


def benchmark_checkpoint_latency(
    ckpt_path: str | Path,
    device: torch.device,
    batch_size: int = 32,
    warmup: int = 50,
    repeats: int = 300,
) -> dict[str, float | int]:
    """Measure trainable parameters and forward inference latency (batch and single-sample)."""
    ckpt = load_checkpoint_compat(ckpt_path, device)
    in_ch = int(ckpt["in_channels"])
    num_cls = int(ckpt["num_classes"])
    seq_len = int(ckpt.get("seq_len", 128))

    net = TrafficCNN1D(in_channels=in_ch, num_classes=num_cls).to(device)
    net.load_state_dict(ckpt["model_state_dict"])  # type: ignore[arg-type]
    net.eval()
    params = count_params(net)

    xb_batch = torch.randn(batch_size, in_ch, seq_len, device=device)
    xb_single = torch.randn(1, in_ch, seq_len, device=device)

    with torch.no_grad():
        for _ in range(warmup):
            _ = net(xb_batch)
        t_batch: list[float] = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            _ = net(xb_batch)
            t_batch.append((time.perf_counter() - t0) * 1000.0)

        for _ in range(warmup):
            _ = net(xb_single)
        t_single: list[float] = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            _ = net(xb_single)
            t_single.append((time.perf_counter() - t0) * 1000.0)

    b_mean = float(np.mean(t_batch))
    b_std = float(np.std(t_batch))
    s_mean = float(np.mean(t_single))
    s_std = float(np.std(t_single))
    return {
        "trainable_params": int(params),
        "batch32_ms_mean": round(b_mean, 4),
        "batch32_ms_std": round(b_std, 4),
        "amortized_per_sample_ms": round(b_mean / float(batch_size), 5),
        "single_sample_b1_ms_mean": round(s_mean, 4),
        "single_sample_b1_ms_std": round(s_std, 4),
    }


def _pack_metrics_dict(m: EvalMetrics) -> dict[str, object]:
    return {
        "accuracy": round(m.accuracy * 100.0, 2),
        "macro_f1": round(m.macro_f1 * 100.0, 2),
        "mean_flow_bytes": round(m.mean_flow_bytes, 1),
        "per_class": {
            name: {
                "precision": round(float(m.precisions[i]) * 100.0, 2),
                "recall": round(float(m.recalls[i]) * 100.0, 2),
                "f1": round(float(m.f1s[i]) * 100.0, 2),
                "support": int(m.supports[i]),
            }
            for i, name in enumerate(m.label_names)
        },
    }


def export_comparison_summaries(
    summary_dir: Path,
    device: torch.device,
    unpadded_npz: str | Path,
    padded_npz: str | Path,
    unpadded_ckpt: str | Path,
    base_metrics: EvalMetrics,
    direct_metrics: EvalMetrics,
    adaptive_metrics: EvalMetrics | None,
    len_iat_ckpt: str | Path | None = None,
    batch_size: int = 32,
    split: str = "test",
) -> tuple[Path, Path]:
    """Export comprehensive JSON & Markdown comparison summaries into ``summary_dir``."""
    os.makedirs(summary_dir, exist_ok=True)
    arc_unpad = load_npz_archive(unpadded_npz)
    arc_pad = load_npz_archive(padded_npz)

    unpad_flow_bytes = np.abs(arc_unpad.X_len.astype(np.float64)).sum(axis=1)
    pad_flow_bytes = np.abs(arc_pad.X_len.astype(np.float64)).sum(axis=1)
    unpad_flow_pkts = (np.abs(arc_unpad.X_len) > 0).sum(axis=1)
    pad_flow_pkts = (np.abs(arc_pad.X_len) > 0).sum(axis=1)

    per_class_traffic: list[dict[str, object]] = []
    for cid, cname in enumerate(arc_unpad.label_names):
        u_b = float(unpad_flow_bytes[arc_unpad.y == cid].mean())
        p_b = float(pad_flow_bytes[arc_pad.y == cid].mean())
        u_p = float(unpad_flow_pkts[arc_unpad.y == cid].mean())
        p_p = float(pad_flow_pkts[arc_pad.y == cid].mean())
        per_class_traffic.append(
            {
                "class_id": cid,
                "label": cname,
                "unpadded_avg_bytes": round(u_b, 1),
                "padded_avg_bytes": round(p_b, 1),
                "delta_bytes": round(p_b - u_b, 1),
                "overhead_pct": round((p_b - u_b) / u_b * 100.0, 2) if u_b > 0 else 0.0,
                "unpadded_avg_pkts": round(u_p, 1),
                "padded_avg_pkts": round(p_p, 1),
            }
        )

    bench_base = benchmark_checkpoint_latency(unpadded_ckpt, device, batch_size=batch_size)
    feat_section: dict[str, object] = {
        "signed_len_1ch": {
            **_pack_metrics_dict(base_metrics),
            "direct_on_padded_accuracy": round(direct_metrics.accuracy * 100.0, 2),
            **bench_base,
        }
    }

    iat_metrics: EvalMetrics | None = None
    iat_direct: EvalMetrics | None = None
    bench_iat: dict[str, float | int] | None = None
    if len_iat_ckpt and Path(len_iat_ckpt).exists():
        iat_metrics = evaluate_dataset_with_checkpoint(
            unpadded_npz, len_iat_ckpt, device, "unpadded_len_iat", batch_size=batch_size, split=split
        )
        iat_direct = evaluate_dataset_with_checkpoint(
            padded_npz, len_iat_ckpt, device, "len_iat_on_padded", batch_size=batch_size, split=split
        )
        bench_iat = benchmark_checkpoint_latency(len_iat_ckpt, device, batch_size=batch_size)
        feat_section["len_iat_2ch"] = {
            **_pack_metrics_dict(iat_metrics),
            "direct_on_padded_accuracy": round(iat_direct.accuracy * 100.0, 2),
            **bench_iat,
        }

    eff_adapt = adaptive_metrics if adaptive_metrics is not None else direct_metrics
    u_mean = float(unpad_flow_bytes.mean())
    p_mean = float(pad_flow_bytes.mean())

    summary_obj: dict[str, object] = {
        "device": str(device),
        "dataset_info": {
            "num_classes": len(arc_unpad.label_names),
            "total_flows_per_archive": int(arc_unpad.X_len.shape[0]),
            "evaluated_samples": int(base_metrics.supports.sum()),
        },
        "adaptive_padding_experiment": {
            "unpadded_baseline": _pack_metrics_dict(base_metrics),
            "direct_cross_eval_unpadded_on_padded": _pack_metrics_dict(direct_metrics),
            "adaptive_retrained_padded_on_padded": (
                _pack_metrics_dict(adaptive_metrics) if adaptive_metrics is not None else None
            ),
            "comparison_deltas": {
                "direct_defense_acc_drop_pp": round(
                    (base_metrics.accuracy - direct_metrics.accuracy) * 100.0, 2
                ),
                "direct_defense_f1_drop_pp": round(
                    (base_metrics.macro_f1 - direct_metrics.macro_f1) * 100.0, 2
                ),
                "adaptive_recovery_acc_gain_pp": round(
                    (eff_adapt.accuracy - direct_metrics.accuracy) * 100.0, 2
                ),
                "residual_defense_acc_drop_vs_unpadded_pp": round(
                    (base_metrics.accuracy - eff_adapt.accuracy) * 100.0, 2
                ),
            },
        },
        "feature_mode_and_inference_overhead": feat_section,
        "bandwidth_overhead": {
            "unpadded_mean_flow_bytes": round(u_mean, 1),
            "padded_mean_flow_bytes": round(p_mean, 1),
            "delta_bytes_per_flow": round(p_mean - u_mean, 1),
            "overhead_pct": round((p_mean - u_mean) / u_mean * 100.0, 2) if u_mean > 0 else 0.0,
            "per_class_traffic": per_class_traffic,
        },
    }

    json_path = summary_dir / "comparison_summary.json"
    json_path.write_text(json.dumps(summary_obj, indent=2, ensure_ascii=False), encoding="utf-8")

    md_lines = [
        "# TLS 加密流量指纹识别与随机填充防御对比实验汇总报告",
        "",
        f"- **运行设备**：`{device}`",
        f"- **每集样本总数**：`{arc_unpad.X_len.shape[0]}` 条 TLS 流（评估集样本数 `{int(base_metrics.supports.sum())}` 条）",
        "",
        "---",
        "",
        "## 一、攻防态势与自适应重训对比",
        "",
        "| 实验场景 | 测试集 Accuracy | 测试集 Macro-F1 | 相对无填充基线变化 |",
        "| :--- | :---: | :---: | :--- |",
        f"| **无填充基线** | **{base_metrics.accuracy * 100:.2f}%** | **{base_metrics.macro_f1 * 100:.2f}%** | — |",
        (
            f"| **无填充训练 → 直接测有填充** | **{direct_metrics.accuracy * 100:.2f}%** | "
            f"**{direct_metrics.macro_f1 * 100:.2f}%** | "
            f"Accuracy **{(direct_metrics.accuracy - base_metrics.accuracy) * 100:+.2f} pp** / "
            f"Macro-F1 **{(direct_metrics.macro_f1 - base_metrics.macro_f1) * 100:+.2f} pp** |"
        ),
    ]
    if adaptive_metrics is not None:
        md_lines.append(
            f"| **有填充自适应重训 → 测有填充** | **{adaptive_metrics.accuracy * 100:.2f}%** | "
            f"**{adaptive_metrics.macro_f1 * 100:.2f}%** | "
            f"Accuracy **{(adaptive_metrics.accuracy - base_metrics.accuracy) * 100:+.2f} pp** "
            f"（较直接评估回升 **{(adaptive_metrics.accuracy - direct_metrics.accuracy) * 100:+.2f} pp**） |"
        )

    md_lines.extend(
        [
            "",
            "## 二、特征模式与推理开销对照",
            "",
            "| 特征模式 | 可训练参数量 | 无填充测试集 Accuracy | 无填充测试集 Macro-F1 | 单 Batch 推理耗时 | 折合单样本耗时 | 单样本实时 (`B=1`) 耗时 |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
            (
                f"| **`signed_len`（1 通道）** | `{bench_base['trainable_params']:,}` | "
                f"**{base_metrics.accuracy * 100:.2f}%** | **{base_metrics.macro_f1 * 100:.2f}%** | "
                f"`{bench_base['batch32_ms_mean']:.2f} ± {bench_base['batch32_ms_std']:.2f} ms` | "
                f"`{bench_base['amortized_per_sample_ms']:.3f} ms` | "
                f"`{bench_base['single_sample_b1_ms_mean']:.2f} ± {bench_base['single_sample_b1_ms_std']:.2f} ms` |"
            ),
        ]
    )
    if iat_metrics is not None and bench_iat is not None:
        md_lines.append(
            f"| **`len_iat`（2 通道）** | `{bench_iat['trainable_params']:,}` | "
            f"**{iat_metrics.accuracy * 100:.2f}%** | **{iat_metrics.macro_f1 * 100:.2f}%** | "
            f"`{bench_iat['batch32_ms_mean']:.2f} ± {bench_iat['batch32_ms_std']:.2f} ms` | "
            f"`{bench_iat['amortized_per_sample_ms']:.3f} ms` | "
            f"`{bench_iat['single_sample_b1_ms_mean']:.2f} ± {bench_iat['single_sample_b1_ms_std']:.2f} ms` |"
        )

    md_lines.extend(
        [
            "",
            "## 三、通信带宽与分组数开销汇总",
            "",
            "| 业务类别 | 无填充平均单流字节 | 有填充平均单流字节 | 单流字节净增 | 字节增幅百分比 | 无填充平均包数 | 有填充平均包数 |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for row in per_class_traffic:
        md_lines.append(
            f"| `[{row['class_id']}] {row['label']}` | `{row['unpadded_avg_bytes']:,.1f} B` | "
            f"`{row['padded_avg_bytes']:,.1f} B` | `{row['delta_bytes']:+,.1f} B` | "
            f"`{row['overhead_pct']:+.2f}%` | `{row['unpadded_avg_pkts']:.1f}` | `{row['padded_avg_pkts']:.1f}` |"
        )
    u_pkt_mean = float(unpad_flow_pkts.mean())
    p_pkt_mean = float(pad_flow_pkts.mean())
    ov_pct = (p_mean - u_mean) / u_mean * 100.0 if u_mean > 0 else 0.0
    md_lines.append(
        f"| **全集总体平均** | **{u_mean:,.1f} B** | **{p_mean:,.1f} B** | "
        f"**{p_mean - u_mean:+,.1f} B** | **{ov_pct:+.2f}%** | "
        f"**{u_pkt_mean:.1f}** | **{p_pkt_mean:.1f}** |"
    )

    md_path = summary_dir / "comparison_summary.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return json_path, md_path


def print_metrics_report(metrics: EvalMetrics) -> None:
    """Pretty-print overall Accuracy, Macro-F1, and per-class Precision/Recall."""
    print("=" * 74)
    print(f"[Eval] {metrics.tag}")
    print(
        f"  Accuracy : {metrics.accuracy * 100:6.2f}%  |  "
        f"Macro-F1 : {metrics.macro_f1 * 100:6.2f}%  |  "
        f"Avg Flow Bytes : {metrics.mean_flow_bytes:,.1f} B"
    )
    print("-" * 74)
    print(f"  {'Class':<18s} {'Precision':>10s} {'Recall':>10s} {'F1-Score':>10s} {'Support':>9s}")
    print("-" * 74)
    for idx, name in enumerate(metrics.label_names):
        print(
            f"  {name:<18s} "
            f"{metrics.precisions[idx] * 100:9.2f}% "
            f"{metrics.recalls[idx] * 100:9.2f}% "
            f"{metrics.f1s[idx] * 100:9.2f}% "
            f"{int(metrics.supports[idx]):9d}"
        )


def _draw_cm_panel(ax: plt.Axes, metrics: EvalMetrics, title: str) -> None:
    cm = metrics.confusion_matrix
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    n_cls = len(metrics.label_names)
    ticks = np.arange(n_cls)
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(metrics.label_names, rotation=32, ha="right", fontsize=8.5)
    ax.set_yticklabels(metrics.label_names, fontsize=8.5)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title(
        f"{title}\nAcc={metrics.accuracy * 100:.2f}% | Macro-F1={metrics.macro_f1 * 100:.2f}%",
        fontsize=10.5,
    )

    thresh = cm.max() / 2.0 if cm.size > 0 else 0.0
    for i in range(n_cls):
        for j in range(n_cls):
            val = int(cm[i, j])
            ax.text(
                j,
                i,
                str(val),
                ha="center",
                va="center",
                color="white" if val > thresh else "#1a1a1a",
                fontsize=8.5,
            )


def save_confusion_matrix_figure(metrics_list: list[EvalMetrics], titles: list[str], out_path: Path) -> None:
    """Save single or side-by-side confusion matrix plot to ``confusion_matrix.png``."""
    count = len(metrics_list)
    fig_width = 6.8 if count == 1 else 13.4
    fig, axes = plt.subplots(1, count, figsize=(fig_width, 5.8), dpi=160)
    if count == 1:
        _draw_cm_panel(axes, metrics_list[0], titles[0])
    else:
        for ax, m, title in zip(axes, metrics_list, titles):
            _draw_cm_panel(ax, m, title)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate 1D-CNN TLS fingerprinting accuracy and random padding defense impact."
    )
    # Single-dataset mode arguments
    parser.add_argument("--data", type=str, default=None, help="Dataset .npz path (single evaluation mode).")
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Model checkpoint .pt path (used in single mode or as shared baseline model in comparison mode).",
    )

    # Dual-dataset defense comparison mode arguments
    parser.add_argument("--unpadded-data", type=str, default=None, help="Unpadded baseline .npz dataset path.")
    parser.add_argument("--padded-data", type=str, default=None, help="Random-padded defense .npz dataset path.")
    parser.add_argument(
        "--unpadded-model",
        type=str,
        default=None,
        help="Checkpoint trained on unpadded traffic (falls back to --model if omitted).",
    )
    parser.add_argument(
        "--padded-model",
        type=str,
        default=None,
        help="Optional adaptive checkpoint trained on padded traffic (falls back to --unpadded-model / --model).",
    )
    parser.add_argument(
        "--len-iat-model",
        type=str,
        default=None,
        help="Optional 2-channel len_iat checkpoint for feature & latency overhead comparison.",
    )
    parser.add_argument(
        "--summary-dir",
        type=str,
        default=None,
        help="Optional directory to write comparison_summary.json and comparison_summary.md.",
    )

    # Common configuration options
    parser.add_argument(
        "--feature-mode",
        type=str,
        choices=list(FEATURE_MODES),
        default=None,
        help="Optional feature-mode override (defaults to value stored in checkpoint).",
    )
    parser.add_argument(
        "--seq-len",
        type=int,
        default=None,
        help="Optional sequence length override (defaults to value stored in checkpoint).",
    )
    parser.add_argument("--batch-size", type=int, default=32, help="Evaluation batch size (default: 32).")
    parser.add_argument(
        "--split",
        type=str,
        choices=["test", "all"],
        default="test",
        help="Dataset split to evaluate: held-out 'test' (default) or 'all'.",
    )
    parser.add_argument(
        "--save-dir",
        type=str,
        default="results",
        help="Output directory for confusion_matrix.png (default: results).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    save_dir = Path(args.save_dir)
    os.makedirs(save_dir, exist_ok=True)
    cm_path = save_dir / "confusion_matrix.png"

    is_dual = bool(args.unpadded_data or args.padded_data)

    if not is_dual:
        if not args.data or not args.model:
            raise SystemExit(
                "Error: Provide either (--data and --model) for single evaluation mode, "
                "or (--unpadded-data, --padded-data, and --model / --unpadded-model) for comparison mode."
            )
        metrics = evaluate_dataset_with_checkpoint(
            npz_path=args.data,
            ckpt_path=args.model,
            device=device,
            tag=f"Single Dataset ({args.data}, split={args.split})",
            batch_size=args.batch_size,
            feature_mode_override=args.feature_mode,
            seq_len_override=args.seq_len,
            split=args.split,
        )
        print_metrics_report(metrics)
        save_confusion_matrix_figure([metrics], ["Confusion Matrix"], cm_path)
        print("=" * 74)
        print(f"[Eval] Saved confusion matrix: {cm_path}")
        return

    if not (args.unpadded_data and args.padded_data):
        raise SystemExit("Error: Comparison mode requires both --unpadded-data and --padded-data.")

    unpadded_ckpt = args.unpadded_model or args.model
    if not unpadded_ckpt:
        raise SystemExit("Error: Comparison mode requires --model or --unpadded-model.")
    padded_ckpt = args.padded_model or unpadded_ckpt
    has_adaptive_ckpt = Path(padded_ckpt).resolve() != Path(unpadded_ckpt).resolve()

    base_metrics = evaluate_dataset_with_checkpoint(
        npz_path=args.unpadded_data,
        ckpt_path=unpadded_ckpt,
        device=device,
        tag=f"Unpadded Baseline ({args.unpadded_data}, ckpt={unpadded_ckpt})",
        batch_size=args.batch_size,
        feature_mode_override=args.feature_mode,
        seq_len_override=args.seq_len,
        split=args.split,
    )
    def_metrics = evaluate_dataset_with_checkpoint(
        npz_path=args.padded_data,
        ckpt_path=padded_ckpt,
        device=device,
        tag=f"Random Padding Defense ({args.padded_data}, ckpt={padded_ckpt})",
        batch_size=args.batch_size,
        feature_mode_override=args.feature_mode,
        seq_len_override=args.seq_len,
        split=args.split,
    )

    print_metrics_report(base_metrics)
    print_metrics_report(def_metrics)

    save_confusion_matrix_figure(
        [base_metrics, def_metrics],
        ["Confusion Matrix (Unpadded)", "Confusion Matrix (Random Padding)"],
        cm_path,
    )

    direct_metrics = def_metrics
    if has_adaptive_ckpt:
        direct_metrics = evaluate_dataset_with_checkpoint(
            npz_path=args.padded_data,
            ckpt_path=unpadded_ckpt,
            device=device,
            tag="Cross-Eval (Unpadded Model -> Padded Traffic)",
            batch_size=args.batch_size,
            feature_mode_override=args.feature_mode,
            seq_len_override=args.seq_len,
            split=args.split,
        )

    acc_drop_pp = (base_metrics.accuracy - def_metrics.accuracy) * 100.0
    acc_rel_drop = (
        (base_metrics.accuracy - def_metrics.accuracy) / base_metrics.accuracy * 100.0
        if base_metrics.accuracy > 0.0
        else 0.0
    )
    f1_drop_pp = (base_metrics.macro_f1 - def_metrics.macro_f1) * 100.0
    byte_delta = def_metrics.mean_flow_bytes - base_metrics.mean_flow_bytes
    byte_overhead_pct = (
        byte_delta / base_metrics.mean_flow_bytes * 100.0 if base_metrics.mean_flow_bytes > 0.0 else 0.0
    )

    print("=" * 74)
    print("[Defense Summary] TLS Fingerprinting vs. Random Response Padding")
    print("-" * 74)
    print(
        f"  Unpadded Baseline      : Acc = {base_metrics.accuracy * 100:6.2f}% | "
        f"Macro-F1 = {base_metrics.macro_f1 * 100:6.2f}% | "
        f"Avg Bytes/Flow = {base_metrics.mean_flow_bytes:9.1f} B"
    )
    print(
        f"  Random Padding Defense : Acc = {def_metrics.accuracy * 100:6.2f}% | "
        f"Macro-F1 = {def_metrics.macro_f1 * 100:6.2f}% | "
        f"Avg Bytes/Flow = {def_metrics.mean_flow_bytes:9.1f} B"
    )
    if has_adaptive_ckpt:
        cross_drop_pp = (base_metrics.accuracy - direct_metrics.accuracy) * 100.0
        print(
            f"  Zero-Day Defense Eval  : Acc = {direct_metrics.accuracy * 100:6.2f}% "
            f"(unpadded model on padded traffic, -{cross_drop_pp:.2f} pp)"
        )
    print(
        f"  Accuracy Drop          : {acc_drop_pp:.2f} percentage points "
        f"({-acc_rel_drop:+.2f}% relative) | Macro-F1 Drop: {f1_drop_pp:.2f} pp"
    )
    print(
        f"  Bandwidth Overhead     : {byte_delta:+,.1f} B / flow "
        f"({byte_overhead_pct:+.2f}%)"
    )
    print(f"  Confusion Matrix Plot  : {cm_path}")

    if args.summary_dir:
        json_out, md_out = export_comparison_summaries(
            summary_dir=Path(args.summary_dir),
            device=device,
            unpadded_npz=args.unpadded_data,
            padded_npz=args.padded_data,
            unpadded_ckpt=unpadded_ckpt,
            base_metrics=base_metrics,
            direct_metrics=direct_metrics,
            adaptive_metrics=def_metrics if has_adaptive_ckpt else None,
            len_iat_ckpt=args.len_iat_model,
            batch_size=args.batch_size,
            split=args.split,
        )
        print(f"  Summary JSON / MD      : {json_out} | {md_out}")
    print("=" * 74)


if __name__ == "__main__":
    main()

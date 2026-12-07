#!/usr/bin/env python3
"""Dataset preprocessing, feature engineering, and stratified DataLoader builder.

Reads ``.npz`` archives produced by ``collector.py``, pads or truncates packet
sequences to ``seq_len`` (default 128), builds 1-channel (``signed_len``) or
2-channel (``len_iat``) tensors, and performs an exact 70% / 15% / 15%
stratified split into train / val / test ``DataLoader`` instances.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

FEATURE_MODES: tuple[str, ...] = ("signed_len", "len_iat")


@dataclass
class RawTrafficArchive:
    """Container for arrays loaded from a collected TLS traffic ``.npz`` file."""

    X_len: np.ndarray
    X_dir: np.ndarray
    X_iat: np.ndarray
    y: np.ndarray
    label_names: list[str]

    @property
    def mean_flow_bytes(self) -> float:
        return float(np.abs(self.X_len.astype(np.float64)).sum(axis=1).mean())


class TrafficSequenceDataset(Dataset):
    """PyTorch Dataset wrapping preprocessed `(N, C, seq_len)` traffic tensors."""

    def __init__(self, features: np.ndarray, labels: np.ndarray) -> None:
        if features.ndim != 3:
            raise ValueError(f"Expected 3D feature tensor (N, C, L), got shape {features.shape}.")
        if len(features) != len(labels):
            raise ValueError("Feature and label sample counts do not match.")
        self.features = torch.from_numpy(np.ascontiguousarray(features, dtype=np.float32))
        self.labels = torch.from_numpy(np.ascontiguousarray(labels, dtype=np.int64))

    def __len__(self) -> int:
        return int(self.labels.shape[0])

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.features[index], self.labels[index]


def load_npz_archive(npz_path: str | Path) -> RawTrafficArchive:
    """Load and validate a ``.npz`` traffic archive created by ``collector.py``."""
    path = Path(npz_path)
    if not path.exists():
        raise FileNotFoundError(f"Traffic archive not found: {path}")

    with np.load(path, allow_pickle=True) as data:
        required = ("X_len", "X_dir", "X_iat", "y", "label_names")
        missing = [key for key in required if key not in data]
        if missing:
            raise KeyError(f"Missing required keys {missing} in {path}.")

        X_len = np.asarray(data["X_len"], dtype=np.float32)
        X_dir = np.asarray(data["X_dir"], dtype=np.float32)
        X_iat = np.asarray(data["X_iat"], dtype=np.float32)
        y = np.asarray(data["y"], dtype=np.int64)
        label_names = [str(item) for item in data["label_names"].tolist()]

    if X_len.ndim != 2 or X_dir.shape != X_len.shape or X_iat.shape != X_len.shape:
        raise ValueError(
            f"Shape mismatch in {path}: X_len={X_len.shape}, X_dir={X_dir.shape}, X_iat={X_iat.shape}"
        )
    if y.ndim != 1 or y.shape[0] != X_len.shape[0]:
        raise ValueError(f"Label shape {y.shape} incompatible with X_len {X_len.shape}.")

    return RawTrafficArchive(
        X_len=X_len,
        X_dir=X_dir,
        X_iat=X_iat,
        y=y,
        label_names=label_names,
    )


def pad_or_truncate(arr: np.ndarray, seq_len: int = 128) -> np.ndarray:
    """Uniformly truncate or zero-pad a 2D sequence array ``(N, L)`` to ``(N, seq_len)``."""
    if seq_len <= 0:
        raise ValueError(f"seq_len must be positive, got {seq_len}.")
    num_samples, cur_len = arr.shape
    out = np.zeros((num_samples, seq_len), dtype=np.float32)
    keep = min(cur_len, seq_len)
    if keep > 0:
        out[:, :keep] = arr[:, :keep]
    return out


def compute_iat_scale(X_iat_fixed: np.ndarray, X_len_fixed: np.ndarray, indices: np.ndarray) -> float:
    """Compute log-millisecond IAT normalization scale on training indices only."""
    iat_sub = np.clip(X_iat_fixed[indices], 0.0, None)
    active_mask = np.abs(X_len_fixed[indices]) > 0.0
    iat_log = np.log1p(iat_sub * 1000.0)
    active_vals = iat_log[active_mask]
    if active_vals.size == 0:
        return 1.0
    p95 = float(np.percentile(active_vals, 95))
    return max(p95, 1e-3)


def build_feature_tensor(
    archive: RawTrafficArchive,
    seq_len: int = 128,
    feature_mode: str = "signed_len",
    iat_scale: float | None = None,
    scale_indices: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    """Transform raw sequence arrays into ``(N, C, seq_len)`` model input features.

    Args:
        archive: Loaded raw ``.npz`` traffic data.
        seq_len: Target sequence length (truncates or zero-pads).
        feature_mode: Either ``"signed_len"`` (1 channel) or ``"len_iat"`` (2 channels).
        iat_scale: Optional precomputed normalization factor for ``len_iat`` mode.
        scale_indices: Indices (e.g. training split) used to fit ``iat_scale`` if None.

    Returns:
        Tuple ``(features, resolved_iat_scale)`` where ``features`` has shape
        ``(N, 1, seq_len)`` or ``(N, 2, seq_len)``.
    """
    if feature_mode not in FEATURE_MODES:
        raise ValueError(f"Unsupported feature_mode={feature_mode!r}; choose from {FEATURE_MODES}.")

    len_fixed = pad_or_truncate(archive.X_len, seq_len=seq_len)
    dir_fixed = pad_or_truncate(archive.X_dir, seq_len=seq_len)
    iat_fixed = pad_or_truncate(archive.X_iat, seq_len=seq_len)

    # Inbound (+1) -> positive, Outbound (-1) -> negative, Zero-pad (0) -> 0.0
    signed_bytes = dir_fixed * np.abs(len_fixed)
    scaled_signed_len = np.sign(signed_bytes) * np.log1p(np.abs(signed_bytes))

    if feature_mode == "signed_len":
        features = scaled_signed_len[:, np.newaxis, :].astype(np.float32)
        return features, float(iat_scale if iat_scale is not None else 1.0)

    if iat_scale is None:
        idx = (
            scale_indices
            if scale_indices is not None
            else np.arange(len_fixed.shape[0], dtype=np.int64)
        )
        resolved_scale = compute_iat_scale(iat_fixed, len_fixed, idx)
    else:
        resolved_scale = max(float(iat_scale), 1e-3)

    active_mask = (np.abs(len_fixed) > 0.0).astype(np.float32)
    iat_log = np.log1p(np.clip(iat_fixed, 0.0, None) * 1000.0)
    norm_iat = (iat_log / resolved_scale) * active_mask

    features = np.stack([scaled_signed_len, norm_iat], axis=1).astype(np.float32)
    return features, resolved_scale


def stratified_split_indices(
    labels: np.ndarray,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Stratified 70% / 15% / 15% index split preserving class distribution."""
    rng = np.random.default_rng(seed)
    train_parts: list[np.ndarray] = []
    val_parts: list[np.ndarray] = []
    test_parts: list[np.ndarray] = []

    unique_classes = np.unique(labels)
    for cls in unique_classes:
        cls_idx = np.flatnonzero(labels == cls).copy()
        rng.shuffle(cls_idx)
        n = len(cls_idx)
        if n < 3:
            raise ValueError(
                f"Class {cls} has only {n} samples; need at least 3 for train/val/test split."
            )

        n_train = max(1, int(round(n * train_ratio)))
        n_val = max(1, int(round(n * val_ratio)))
        if n_train + n_val >= n:
            n_train = max(1, n - 2)
            n_val = 1

        train_parts.append(cls_idx[:n_train])
        val_parts.append(cls_idx[n_train : n_train + n_val])
        test_parts.append(cls_idx[n_train + n_val :])

    train_idx = np.concatenate(train_parts)
    val_idx = np.concatenate(val_parts)
    test_idx = np.concatenate(test_parts)

    rng.shuffle(train_idx)
    rng.shuffle(val_idx)
    rng.shuffle(test_idx)
    return train_idx, val_idx, test_idx


def create_dataloaders(
    npz_path: str | Path,
    seq_len: int = 128,
    feature_mode: str = "signed_len",
    batch_size: int = 32,
    seed: int = 42,
    iat_scale: float | None = None,
) -> tuple[DataLoader, DataLoader, DataLoader, dict[str, object]]:
    """Load ``.npz`` data and return stratified ``(train_loader, val_loader, test_loader, meta)``."""
    archive = load_npz_archive(npz_path)
    train_idx, val_idx, test_idx = stratified_split_indices(archive.y, seed=seed)

    features, resolved_iat_scale = build_feature_tensor(
        archive=archive,
        seq_len=seq_len,
        feature_mode=feature_mode,
        iat_scale=iat_scale,
        scale_indices=train_idx,
    )

    train_ds = TrafficSequenceDataset(features[train_idx], archive.y[train_idx])
    val_ds = TrafficSequenceDataset(features[val_idx], archive.y[val_idx])
    test_ds = TrafficSequenceDataset(features[test_idx], archive.y[test_idx])

    gen = torch.Generator()
    gen.manual_seed(seed)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, generator=gen)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    meta: dict[str, object] = {
        "in_channels": int(features.shape[1]),
        "num_classes": int(len(archive.label_names)),
        "seq_len": int(seq_len),
        "feature_mode": feature_mode,
        "iat_scale": float(resolved_iat_scale),
        "label_names": archive.label_names,
        "mean_flow_bytes": archive.mean_flow_bytes,
        "split_sizes": {
            "train": int(len(train_ds)),
            "val": int(len(val_ds)),
            "test": int(len(test_ds)),
        },
    }
    return train_loader, val_loader, test_loader, meta


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Inspect and verify TLS traffic .npz preprocessing & stratified DataLoader splits."
    )
    parser.add_argument("--data", type=str, required=True, help="Path to input .npz dataset.")
    parser.add_argument(
        "--feature-mode",
        type=str,
        choices=list(FEATURE_MODES),
        default="signed_len",
        help="Feature representation: 'signed_len' (1ch) or 'len_iat' (2ch).",
    )
    parser.add_argument(
        "--seq-len",
        type=int,
        default=128,
        help="Sequence length after truncation / zero-padding (default: 128).",
    )
    parser.add_argument("--batch-size", type=int, default=32, help="Mini-batch size (default: 32).")
    parser.add_argument("--seed", type=int, default=42, help="Split random seed (default: 42).")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    tr_loader, va_loader, te_loader, info = create_dataloaders(
        npz_path=args.data,
        seq_len=args.seq_len,
        feature_mode=args.feature_mode,
        batch_size=args.batch_size,
        seed=args.seed,
    )
    xb, yb = next(iter(tr_loader))
    print(f"[Dataset] Loaded: {args.data}")
    print(f"[Dataset] Feature mode: {info['feature_mode']} | Split sizes: {info['split_sizes']}")
    print(f"[Dataset] Sample batch shapes: X={tuple(xb.shape)}, y={tuple(yb.shape)}")
    print(f"[Dataset] Labels ({info['num_classes']}): {info['label_names']}")
    print(f"[Dataset] Average single-flow bytes: {info['mean_flow_bytes']:.1f} B")

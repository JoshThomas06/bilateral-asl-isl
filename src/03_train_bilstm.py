"""Step A4: PyTorch Bi-LSTM + Temporal Attention trainer for ASL/ISL pose classification.

Supports both primary Full + Face NMM tensors (30, 255) and Hands-Only ablation
tensors (30, 126), plus a --dummy dry-run mode for verifying the full CUDA
training, evaluation, checkpointing, and plotting pipeline before MediaPipe
extraction completes.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import confusion_matrix, f1_score
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

SEQ_LEN = 30
MODE_TO_DIM = {"hands": 126, "full": 255}
# In 255D full layout, Upper Body [0:45] has 15 landmarks: indices 13 & 14 are Pose #23 & #24 (hips) -> floats [39:45]
HIP_SLICE_255 = slice(39, 45)


def mask_hip_landmarks(seq: np.ndarray, mode: str) -> np.ndarray:
    """Zero out off-screen hip landmarks (Pose #23, #24) in 255D full tensors for seated-webcam robustness."""
    if mode != "full":
        return seq
    out = seq.copy()
    out[..., HIP_SLICE_255] = 0.0
    return out


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_concept_map(config_path: Path) -> List[dict]:
    if not config_path.exists():
        raise FileNotFoundError(f"Concept map not found: {config_path}")
    concept_map = json.loads(config_path.read_text(encoding="utf-8"))
    concept_map.sort(key=lambda x: x["concept_id"])
    ids = [c["concept_id"] for c in concept_map]
    if ids != list(range(len(concept_map))):
        raise ValueError("concept_id values in concept_map.json must be contiguous 0..N-1")
    return concept_map


def augment_pose_sequence(seq: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Train-only webcam-robust pose augmentation: translation, scale, Gaussian jitter, frame dropout, temporal shift.

    Strictly NO horizontal flipping (preserves handedness channel semantics).
    """
    x = seq.copy().astype(np.float32, copy=False)
    t_len, dim = x.shape
    pts = x.reshape(t_len, dim // 3, 3)
    valid_pts = np.any(pts != 0.0, axis=-1, keepdims=True)  # (T, J, 1)

    # 1. Random x/y translation shift U[-0.08, +0.08] (p = 0.5) on detected landmarks
    if rng.random() < 0.5:
        dx = np.float32(rng.uniform(-0.08, 0.08))
        dy = np.float32(rng.uniform(-0.08, 0.08))
        shift_xy = np.array([dx, dy, 0.0], dtype=np.float32)
        pts = np.where(valid_pts, pts + shift_xy, 0.0)

    # 2. Random spatial scale jitter U[0.85, 1.15] (p = 0.5)
    if rng.random() < 0.5:
        scale = np.float32(rng.uniform(0.85, 1.15))
        pts = pts * scale

    # 3. Additive Gaussian coordinate jitter (sigma = 0.02, p = 0.5) on detected landmarks
    if rng.random() < 0.5:
        noise = rng.normal(loc=0.0, scale=0.02, size=pts.shape).astype(np.float32)
        pts = np.where(valid_pts, pts + noise, 0.0)

    x = pts.reshape(t_len, dim)

    # 4. Random frame dropout (p = 0.10 per frame) to simulate webcam hand/pose tracking glitches
    drop_mask = rng.random(t_len) < 0.10
    if drop_mask.any() and drop_mask.sum() < (t_len // 2):
        x[drop_mask] = 0.0

    # 5. Random temporal shift (+/- 2 frames, p = 0.5) with edge padding
    if rng.random() < 0.5:
        shift = int(rng.choice([-2, -1, 1, 2]))
        if shift > 0:
            x = np.concatenate([np.repeat(x[:1], shift, axis=0), x[:-shift]], axis=0)
        else:
            k = -shift
            x = np.concatenate([x[k:], np.repeat(x[-1:], k, axis=0)], axis=0)

    return x.astype(np.float32, copy=False)


def append_temporal_velocity(seq: np.ndarray) -> np.ndarray:
    """Concatenate first-order temporal velocity dx[t] = x[t] - x[t-1] along feature axis."""
    vel = np.zeros_like(seq, dtype=np.float32)
    vel[1:] = seq[1:] - seq[:-1]
    return np.concatenate([seq, vel], axis=-1).astype(np.float32, copy=False)


def append_temporal_kinematics(
    seq: np.ndarray,
    use_velocity: bool = False,
    use_accel: bool = False,
) -> np.ndarray:
    """Optionally concatenate 1st-order velocity (dx) and 2nd-order acceleration (ddx)."""
    if not use_velocity and not use_accel:
        return seq.astype(np.float32, copy=False)
    vel = np.zeros_like(seq, dtype=np.float32)
    vel[1:] = seq[1:] - seq[:-1]
    if not use_accel:
        return np.concatenate([seq, vel], axis=-1).astype(np.float32, copy=False)
    acc = np.zeros_like(seq, dtype=np.float32)
    acc[2:] = vel[2:] - vel[1:-1]
    return np.concatenate([seq, vel, acc], axis=-1).astype(np.float32, copy=False)


class PoseSequenceDataset(Dataset):
    """Loads (30, D) float32 pose tensors with hip masking, optional augmentation, velocity & accel."""

    def __init__(
        self,
        samples: np.ndarray,
        labels: np.ndarray,
        mode: str = "full",
        augment: bool = False,
        use_velocity: bool = False,
        use_accel: bool = False,
        seed: int = 42,
    ) -> None:
        self.samples = mask_hip_landmarks(samples.astype(np.float32, copy=False), mode)
        self.labels = labels.astype(np.int64, copy=False)
        self.mode = mode
        self.augment = augment
        self.use_velocity = use_velocity
        self.use_accel = use_accel
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.samples[idx]
        if self.augment:
            x = augment_pose_sequence(x, self.rng)
            x = mask_hip_landmarks(x, self.mode)
        if self.use_velocity or self.use_accel:
            x = append_temporal_kinematics(x, use_velocity=self.use_velocity, use_accel=self.use_accel)
        return torch.from_numpy(x), torch.tensor(self.labels[idx], dtype=torch.long)


def build_dummy_data(
    num_classes: int,
    input_dim: int,
    train_per_class: int = 8,
    test_per_class: int = 2,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate synthetic (30, D) float32 tensors with mild class prototypes for dry-run."""
    rng = np.random.default_rng(seed)
    prototypes = rng.normal(0.0, 0.35, size=(num_classes, SEQ_LEN, input_dim)).astype(np.float32)

    x_train, y_train, x_test, y_test = [], [], [], []
    for cid in range(num_classes):
        for _ in range(train_per_class):
            x_train.append(prototypes[cid] + rng.normal(0.0, 0.5, size=(SEQ_LEN, input_dim)).astype(np.float32))
            y_train.append(cid)
        for _ in range(test_per_class):
            x_test.append(prototypes[cid] + rng.normal(0.0, 0.5, size=(SEQ_LEN, input_dim)).astype(np.float32))
            y_test.append(cid)

    return (
        np.stack(x_train, axis=0),
        np.array(y_train, dtype=np.int64),
        np.stack(x_test, axis=0),
        np.array(y_test, dtype=np.int64),
    )


def load_real_data(
    lang: str,
    mode: str,
    concept_map: List[dict],
    data_root: Path = Path("data"),
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load extracted .npy tensors matched against data/splits_{lang}.json."""
    expected_dim = MODE_TO_DIM[mode]
    processed_dir = data_root / f"processed_{mode}" / lang
    splits_path = data_root / f"splits_{lang}.json"

    if not splits_path.exists():
        raise FileNotFoundError(f"Split manifest not found: {splits_path}")
    if not processed_dir.exists():
        raise FileNotFoundError(
            f"Processed tensor directory not found: {processed_dir}. "
            "Run src/02_extract_landmarks.py first or pass --dummy for a dry run."
        )

    splits: Dict[str, str] = json.loads(splits_path.read_text(encoding="utf-8"))
    folder_key = f"{lang}_folder"
    folder_to_cid = {entry[folder_key]: entry["concept_id"] for entry in concept_map}

    x_train: List[np.ndarray] = []
    y_train: List[int] = []
    x_test: List[np.ndarray] = []
    y_test: List[int] = []
    missing_count = 0

    for rel_path, split_name in sorted(splits.items()):
        parts = rel_path.replace("\\", "/").split("/")
        if len(parts) < 2:
            continue
        folder, filename = parts[0], parts[-1]
        if folder not in folder_to_cid:
            continue
        cid = folder_to_cid[folder]
        clip_stem = Path(filename).stem
        npy_path = processed_dir / f"{cid}_{clip_stem}.npy"
        if not npy_path.exists():
            missing_count += 1
            continue

        arr = np.load(npy_path).astype(np.float32, copy=False)
        if arr.shape != (SEQ_LEN, expected_dim):
            raise ValueError(
                f"Contract violation in {npy_path}: expected {(SEQ_LEN, expected_dim)}, got {arr.shape}"
            )
        if not np.isfinite(arr).all():
            raise ValueError(f"Non-finite values found in {npy_path}")

        if split_name == "train":
            x_train.append(arr)
            y_train.append(cid)
        elif split_name == "test":
            x_test.append(arr)
            y_test.append(cid)

    if not x_train or not x_test:
        raise RuntimeError(
            f"Loaded {len(x_train)} train and {len(x_test)} test samples from {processed_dir} "
            f"({missing_count} split entries missing .npy files)."
        )

    print(
        f"Loaded real {lang.upper()} ({mode}) tensors: "
        f"{len(x_train)} train, {len(x_test)} test ({missing_count} skipped/missing)."
    )
    return (
        np.stack(x_train, axis=0),
        np.array(y_train, dtype=np.int64),
        np.stack(x_test, axis=0),
        np.array(y_test, dtype=np.int64),
    )


class PoseBiLSTM(nn.Module):
    """Bidirectional LSTM with Learned Temporal Attention Pooling for pose sequences."""

    def __init__(self, input_dim: int, num_classes: int) -> None:
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.LayerNorm(128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.25),
        )
        self.lstm = nn.LSTM(
            input_size=128,
            hidden_size=128,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.35,
        )
        self.attn_score = nn.Linear(256, 1)
        self.classifier = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.35),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 30, D)
        h = self.input_proj(x)  # (B, 30, 128)
        lstm_out, _ = self.lstm(h)  # (B, 30, 256)
        attn_weights = torch.softmax(self.attn_score(lstm_out), dim=1)  # (B, 30, 1)
        context = torch.sum(attn_weights * lstm_out, dim=1)  # (B, 256)
        return self.classifier(context)  # (B, num_classes)


class PoseCNN1D(nn.Module):
    """3-block temporal Conv1d(k=3) + BatchNorm + ReLU + GlobalAvgPool + Linear head."""

    def __init__(self, input_dim: int, num_classes: int) -> None:
        super().__init__()
        self.conv_blocks = nn.Sequential(
            nn.Conv1d(input_dim, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.25),
            nn.Conv1d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.25),
            nn.Conv1d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.30),
        )
        self.classifier = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.35),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 30, D) -> (B, D, 30)
        h = self.conv_blocks(x.transpose(1, 2))
        pooled = h.mean(dim=-1)
        return self.classifier(pooled)


class PoseCNNBiLSTM(nn.Module):
    """1-layer Conv1d(k=3, padding=1) local-motion stem feeding 2-layer Bi-LSTM + Attention."""

    def __init__(self, input_dim: int, num_classes: int) -> None:
        super().__init__()
        self.conv_stem = nn.Sequential(
            nn.Conv1d(input_dim, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.25),
        )
        self.lstm = nn.LSTM(
            input_size=128,
            hidden_size=128,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.35,
        )
        self.attn_score = nn.Linear(256, 1)
        self.classifier = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.35),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv_stem(x.transpose(1, 2)).transpose(1, 2)  # (B, 30, 128)
        lstm_out, _ = self.lstm(h)  # (B, 30, 256)
        attn_weights = torch.softmax(self.attn_score(lstm_out), dim=1)  # (B, 30, 1)
        context = torch.sum(attn_weights * lstm_out, dim=1)  # (B, 256)
        return self.classifier(context)


class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 64) -> None:
        super().__init__()
        pe = torch.zeros(max_len, d_model, dtype=torch.float32)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32) * (-np.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1), :]


class PoseTransformer(nn.Module):
    """Linear projection + sinusoidal PE + 2-layer TransformerEncoder + mean pooling + Linear head."""

    def __init__(self, input_dim: int, num_classes: int) -> None:
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.LayerNorm(128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.25),
        )
        self.pos_enc = SinusoidalPositionalEncoding(d_model=128, max_len=64)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=128,
            nhead=4,
            dim_feedforward=256,
            dropout=0.3,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.classifier = nn.Sequential(
            nn.Linear(128, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.35),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.pos_enc(self.input_proj(x))
        enc_out = self.encoder(h)  # (B, 30, 128)
        pooled = enc_out.mean(dim=1)  # (B, 128)
        return self.classifier(pooled)


ARCH_CHOICES = ("bilstm", "cnn1d", "cnn_bilstm", "transformer")


def build_model(arch: str, input_dim: int, num_classes: int) -> nn.Module:
    arch = arch.lower()
    if arch == "bilstm":
        return PoseBiLSTM(input_dim=input_dim, num_classes=num_classes)
    if arch == "cnn1d":
        return PoseCNN1D(input_dim=input_dim, num_classes=num_classes)
    if arch == "cnn_bilstm":
        return PoseCNNBiLSTM(input_dim=input_dim, num_classes=num_classes)
    if arch == "transformer":
        return PoseTransformer(input_dim=input_dim, num_classes=num_classes)
    raise ValueError(f"Unsupported architecture '{arch}'. Choose from {ARCH_CHOICES}.")


@torch.no_grad()
def measure_inference_latency_ms(
    model: nn.Module,
    input_dim: int,
    device: torch.device,
    warmup: int = 30,
    runs: int = 200,
) -> float:
    model.eval()
    sample = torch.randn(1, SEQ_LEN, input_dim, device=device, dtype=torch.float32)
    for _ in range(warmup):
        _ = model(sample)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    for _ in range(runs):
        _ = model(sample)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return ((time.perf_counter() - t0) * 1000.0) / float(runs)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Dict[str, object]:
    model.eval()
    total_loss = 0.0
    total_samples = 0
    top1_correct = 0
    top5_correct = 0
    all_preds: List[int] = []
    all_targets: List[int] = []

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        logits = model(x)
        loss = criterion(logits, y)

        bs = y.size(0)
        total_loss += loss.item() * bs
        total_samples += bs

        preds = logits.argmax(dim=1)
        top1_correct += (preds == y).sum().item()

        k = min(5, logits.size(1))
        topk_preds = logits.topk(k, dim=1).indices
        top5_correct += topk_preds.eq(y.unsqueeze(1)).any(dim=1).sum().item()

        all_preds.extend(preds.cpu().tolist())
        all_targets.extend(y.cpu().tolist())

    top1_acc = top1_correct / max(1, total_samples)
    top5_acc = top5_correct / max(1, total_samples)
    macro_f1 = float(f1_score(all_targets, all_preds, average="macro", zero_division=0))

    return {
        "loss": total_loss / max(1, total_samples),
        "top1_acc": top1_acc,
        "top5_acc": top5_acc,
        "macro_f1": macro_f1,
        "preds": all_preds,
        "targets": all_targets,
    }


def save_confusion_matrix(
    targets: List[int],
    preds: List[int],
    glosses: List[str],
    out_path: Path,
    title: str,
) -> None:
    num_classes = len(glosses)
    cm = confusion_matrix(targets, preds, labels=list(range(num_classes)))
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm.astype(np.float32), np.maximum(row_sums, 1))

    fig_size = max(10.0, num_classes * 0.28)
    fig, ax = plt.subplots(figsize=(fig_size, fig_size * 0.9), dpi=160)
    im = ax.imshow(cm_norm, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=1.0)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Recall (Row-Normalized)")

    ticks = np.arange(num_classes)
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(glosses, rotation=90, fontsize=7)
    ax.set_yticklabels(glosses, fontsize=7)
    ax.set_xlabel("Predicted Gloss", fontsize=11)
    ax.set_ylabel("True Gloss", fontsize=11)
    ax.set_title(title, fontsize=12, pad=12)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def update_metrics_json(metrics_path: Path, run_key: str, payload: dict) -> None:
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    if metrics_path.exists():
        try:
            existing = json.loads(metrics_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            existing = {}
    else:
        existing = {}
    existing[run_key] = payload
    metrics_path.write_text(json.dumps(existing, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train temporal pose classifiers for ASL/ISL sign recognition.")
    parser.add_argument("--lang", choices=["asl", "isl"], required=True)
    parser.add_argument("--mode", choices=["full", "hands"], required=True)
    parser.add_argument(
        "--arch",
        choices=list(ARCH_CHOICES),
        default="bilstm",
        help="Temporal backbone architecture: bilstm, cnn1d, cnn_bilstm, or transformer.",
    )
    parser.add_argument("--dummy", action="store_true", help="Dry-run on synthetic (30, D) tensors.")
    parser.add_argument(
        "--use-velocity",
        action="store_true",
        help="Concatenate first-order temporal velocity dx[t] = x[t] - x[t-1] (D -> 2*D).",
    )
    parser.add_argument(
        "--use-accel",
        action="store_true",
        help="Concatenate both 1st-order velocity (dx) and 2nd-order acceleration (ddx) (D -> 3*D).",
    )
    parser.add_argument(
        "--init-from",
        type=Path,
        default=None,
        help="Initialize encoder weights from a pretrained checkpoint (skipping final classifier head).",
    )
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--label_smoothing", type=float, default=0.1)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--config", type=Path, default=Path("configs/concept_map.json"))
    parser.add_argument(
        "--metrics-out",
        type=Path,
        default=Path("results/recognition_metrics.json"),
        help="Target JSON file for logging metrics.",
    )
    parser.add_argument(
        "--run-key",
        type=str,
        default=None,
        help="Optional explicit key for checkpoint naming and metrics JSON.",
    )
    parser.add_argument(
        "--ckpt-out",
        type=Path,
        default=None,
        help="Optional explicit checkpoint output path.",
    )
    args = parser.parse_args()

    seed_everything(args.seed)
    concept_map = load_concept_map(args.config)
    num_classes = len(concept_map)
    glosses = [c["gloss"] for c in concept_map]
    base_dim = MODE_TO_DIM[args.mode]
    eff_velocity = bool(args.use_velocity or args.use_accel)
    eff_accel = bool(args.use_accel)
    kin_mult = 3 if eff_accel else (2 if eff_velocity else 1)
    input_dim = base_dim * kin_mult

    if args.run_key:
        run_key = args.run_key
    else:
        suffix = ""
        if eff_accel:
            suffix += "_accel"
        elif eff_velocity:
            suffix += "_vel"
        if args.arch != "bilstm":
            suffix += f"_{args.arch}"
        if args.init_from is not None:
            suffix += "_transfer"
        run_key = f"{args.lang}_{args.mode}{suffix}"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        gpu_name = torch.cuda.get_device_name(device)
    else:
        gpu_name = "CPU"

    print(
        f"=== {args.arch.upper()} Training | run={run_key} | lang={args.lang.upper()} | mode={args.mode} "
        f"(D={input_dim}, vel={eff_velocity}, accel={eff_accel}) | classes={num_classes} | dummy={args.dummy} "
        f"| device={device} ({gpu_name}) ==="
    )

    if args.dummy:
        x_train, y_train, x_test, y_test = build_dummy_data(
            num_classes=num_classes,
            input_dim=base_dim,
            train_per_class=8,
            test_per_class=2,
            seed=args.seed,
        )
        print(f"Generated synthetic tensors: train={x_train.shape}, test={x_test.shape}")
    else:
        x_train, y_train, x_test, y_test = load_real_data(args.lang, args.mode, concept_map)

    train_ds = PoseSequenceDataset(
        x_train,
        y_train,
        mode=args.mode,
        augment=True,
        use_velocity=eff_velocity,
        use_accel=eff_accel,
        seed=args.seed,
    )
    test_ds = PoseSequenceDataset(
        x_test,
        y_test,
        mode=args.mode,
        augment=False,
        use_velocity=eff_velocity,
        use_accel=eff_accel,
        seed=args.seed + 1,
    )

    # Inverse-class-frequency WeightedRandomSampler to balance class exposure
    class_counts = np.bincount(y_train, minlength=num_classes)
    sample_weights = np.array([1.0 / max(1, class_counts[cid]) for cid in y_train], dtype=np.float64)
    sampler = WeightedRandomSampler(
        weights=torch.from_numpy(sample_weights),
        num_samples=len(y_train),
        replacement=True,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        sampler=sampler,
        shuffle=False,
        drop_last=False,
        pin_memory=(device.type == "cuda"),
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=args.batch_size,
        shuffle=False,
        drop_last=False,
        pin_memory=(device.type == "cuda"),
    )

    model = build_model(arch=args.arch, input_dim=input_dim, num_classes=num_classes).to(device)
    num_params = int(sum(p.numel() for p in model.parameters()))
    print(f"Architecture: {args.arch} | Parameters: {num_params:,}")
    if args.init_from is not None:
        if not args.init_from.exists():
            raise FileNotFoundError(f"Pretrained checkpoint not found: {args.init_from}")
        pre_ckpt = torch.load(args.init_from, map_location=device, weights_only=False)
        pre_state = pre_ckpt["model_state_dict"]
        cur_state = model.state_dict()
        loaded_keys, skipped_keys = [], []
        for k, v in pre_state.items():
            # Skip final classification head (classifier.3.*) and any mismatched shapes
            if k.startswith("classifier.3.") or k not in cur_state or cur_state[k].shape != v.shape:
                skipped_keys.append(k)
            else:
                cur_state[k] = v
                loaded_keys.append(k)
        model.load_state_dict(cur_state)
        print(
            f"Initialized from {args.init_from}: loaded {len(loaded_keys)} encoder tensors, "
            f"skipped {len(skipped_keys)} ({skipped_keys})."
        )

    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs))

    ckpt_path = args.ckpt_out if args.ckpt_out is not None else (Path("checkpoints") / f"{run_key}.pt")
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    plot_path = Path("results/plots") / f"cm_{run_key}.png"
    metrics_path = args.metrics_out

    best_f1 = -1.0
    best_top1 = -1.0
    best_epoch = 0
    best_eval: Dict[str, object] = {}
    epochs_no_improve = 0
    t0 = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        seen = 0
        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            bs = y.size(0)
            running_loss += loss.item() * bs
            seen += bs

        scheduler.step()
        train_loss = running_loss / max(1, seen)
        eval_res = evaluate(model, test_loader, criterion, device)

        val_f1 = float(eval_res["macro_f1"])
        val_top1 = float(eval_res["top1_acc"])
        val_top5 = float(eval_res["top5_acc"])

        improved = (val_f1 > best_f1) or (val_f1 == best_f1 and val_top1 > best_top1)
        if improved:
            best_f1 = val_f1
            best_top1 = val_top1
            best_epoch = epoch
            best_eval = eval_res
            epochs_no_improve = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "arch": args.arch,
                    "lang": args.lang,
                    "mode": args.mode,
                    "input_dim": input_dim,
                    "use_velocity": eff_velocity,
                    "use_accel": eff_accel,
                    "hips_masked": (args.mode == "full"),
                    "init_from": str(args.init_from).replace("\\", "/") if args.init_from else None,
                    "num_classes": num_classes,
                    "num_params": num_params,
                    "glosses": glosses,
                    "best_epoch": best_epoch,
                    "dummy": args.dummy,
                    "metrics": {
                        "top1_acc": val_top1,
                        "top5_acc": val_top5,
                        "macro_f1": val_f1,
                    },
                },
                ckpt_path,
            )
        else:
            epochs_no_improve += 1

        print(
            f"Epoch {epoch:02d}/{args.epochs:02d} | train_loss={train_loss:.4f} | "
            f"test_loss={eval_res['loss']:.4f} | Top-1={val_top1*100:5.2f}% | "
            f"Top-5={val_top5*100:5.2f}% | Macro-F1={val_f1:.4f}"
            + (" *" if improved else "")
        )

        if epochs_no_improve >= args.patience:
            print(f"Early stopping triggered at epoch {epoch} (patience={args.patience}).")
            break

    elapsed = time.perf_counter() - t0
    peak_vram_mb = (
        torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
    )
    peak_reserved_mb = (
        torch.cuda.max_memory_reserved(device) / (1024 ** 2) if device.type == "cuda" else 0.0
    )

    # Measure single-sample inference latency on best weights
    best_ckpt_loaded = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt_loaded["model_state_dict"])
    inf_latency_ms = measure_inference_latency_ms(model, input_dim=input_dim, device=device)

    title = (
        f"Confusion Matrix: {run_key.upper()} [{args.arch}] (D={input_dim})"
        f"{' [DUMMY]' if args.dummy else ''}\n"
        f"Top-1: {best_eval['top1_acc']*100:.2f}% | Top-5: {best_eval['top5_acc']*100:.2f}% | "
        f"Macro-F1: {best_eval['macro_f1']:.4f}"
    )
    save_confusion_matrix(
        targets=best_eval["targets"],
        preds=best_eval["preds"],
        glosses=glosses,
        out_path=plot_path,
        title=title,
    )

    metrics_payload = {
        "arch": args.arch,
        "lang": args.lang,
        "mode": args.mode,
        "input_dim": input_dim,
        "use_velocity": eff_velocity,
        "use_accel": eff_accel,
        "init_from": str(args.init_from).replace("\\", "/") if args.init_from else None,
        "num_classes": num_classes,
        "num_params": num_params,
        "dummy": args.dummy,
        "best_epoch": best_epoch,
        "epochs_requested": args.epochs,
        "top1_acc": round(float(best_eval["top1_acc"]), 4),
        "top5_acc": round(float(best_eval["top5_acc"]), 4),
        "macro_f1": round(float(best_eval["macro_f1"]), 4),
        "inference_latency_ms": round(float(inf_latency_ms), 4),
        "peak_vram_allocated_mb": round(peak_vram_mb, 2),
        "peak_vram_reserved_mb": round(peak_reserved_mb, 2),
        "train_seconds": round(elapsed, 2),
        "checkpoint": str(ckpt_path).replace("\\", "/"),
        "confusion_matrix_plot": str(plot_path).replace("\\", "/"),
    }
    update_metrics_json(metrics_path, run_key, metrics_payload)

    print("\n--- Summary ---")
    print(f"Architecture    : {args.arch} ({num_params:,} params)")
    print(f"Best Epoch      : {best_epoch}/{args.epochs}")
    print(f"Top-1 Accuracy  : {best_eval['top1_acc']*100:.2f}%")
    print(f"Top-5 Accuracy  : {best_eval['top5_acc']*100:.2f}%")
    print(f"Macro-F1        : {best_eval['macro_f1']:.4f}")
    print(f"Inf Latency     : {inf_latency_ms:.3f} ms/clip")
    print(f"Peak GPU VRAM   : {peak_vram_mb:.2f} MB allocated | {peak_reserved_mb:.2f} MB reserved")
    print(f"Checkpoint      : {ckpt_path}")
    print(f"Metrics JSON    : {metrics_path} (key='{run_key}')")
    print(f"Confusion Matrix: {plot_path}")


if __name__ == "__main__":
    main()

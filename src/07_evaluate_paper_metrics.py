"""Module 7: Paper Evaluation Aggregator & Publication-Quality Plot Generator.

Reads `results/recognition_metrics.json`, `results/architecture_benchmark.json`,
`results/grammar_metrics.json`, and `results/smoothness_latency.json`, prints
paper-ready tables for all experiments (PRD Section 9 + Architecture & CPU Portability),
and exports 200-DPI comparison charts to `results/plots/`:
  - `results/plots/ablation_comparison.png`
  - `results/plots/architecture_comparison.png`
  - `results/plots/grammar_benchmark.png`
  - `results/plots/jerk_smoothness.png`
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load_json(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Required metrics artifact missing: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def plot_ablation_comparison(rec: Dict[str, dict], out_path: Path) -> None:
    keys = [
        ("isl_full", "ISL Full\n(255D)"),
        ("isl_hands", "ISL Hands\n(126D)"),
        ("asl_full", "ASL Full\n(255D)"),
        ("asl_hands", "ASL Hands\n(126D)"),
    ]
    if "asl_hands_vel" in rec:
        keys.append(("asl_hands_vel", "ASL Hands\n+Vel (252D)"))
    if "asl_full_transfer" in rec:
        keys.append(("asl_full_transfer", "ASL Full\n+ISL Transfer"))

    labels = [lbl for k, lbl in keys if k in rec]
    valid_keys = [k for k, _ in keys if k in rec]
    top1 = [rec[k]["top1_acc"] * 100.0 for k in valid_keys]
    top5 = [rec[k]["top5_acc"] * 100.0 for k in valid_keys]
    f1 = [rec[k]["macro_f1"] * 100.0 for k in valid_keys]

    x = np.arange(len(labels))
    w = 0.25

    fig, ax = plt.subplots(figsize=(10.5, 5.2), dpi=200)
    b1 = ax.bar(x - w, top1, width=w, label="Top-1 Accuracy (%)", color="#2563eb")
    b2 = ax.bar(x, top5, width=w, label="Top-5 Accuracy (%)", color="#10b981")
    b3 = ax.bar(x + w, f1, width=w, label="Macro-F1 (×100)", color="#f59e0b")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.1f}",
                xy=(bar.get_x() + bar.get_width() / 2.0, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.5,
                fontweight="bold",
            )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(0, 112)
    ax.set_ylabel("Score (%)", fontsize=10)
    ax.set_title(
        "Experiments 1 & 2: Bidirectional 50-Word Recognition, Articulator Ablation & Cross-Lingual Transfer",
        fontsize=11,
        fontweight="bold",
        pad=12,
    )
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=True, loc="upper right", fontsize=9)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _fmt_params(n: int) -> str:
    if n >= 1_000_000:
        return f"{n / 1_000_000:.2f}M"
    return f"{n / 1_000:.0f}K"


def plot_architecture_comparison(arch_bench: Dict[str, dict], out_path: Path) -> None:
    """Publication-ready 200-DPI 2-panel comparison of 4 temporal architectures on ISL & ASL."""
    isl_specs = [
        ("isl_full_cnn1d", "CNN-1D"),
        ("isl_full_bilstm", "Bi-LSTM"),
        ("isl_full_cnn_bilstm", "CNN-BiLSTM"),
        ("isl_full_transformer", "Transformer"),
    ]
    asl_specs = [
        ("asl_hands_vel_cnn1d", "CNN-1D"),
        ("asl_hands_vel_bilstm", "Bi-LSTM"),
        ("asl_hands_vel_cnn_bilstm", "CNN-BiLSTM"),
        ("asl_hands_vel_transformer", "Transformer"),
        ("asl_hands_vel_cnn_bilstm_transfer", "CNN-BiLSTM\n+ISL Trans."),
        ("asl_hands_vel_transformer_transfer", "Transformer\n+ISL Trans."),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2), dpi=200)
    w = 0.25

    panel_cfg = [
        (axes[0], isl_specs, "(a) ISL Full + Face NMM (255D)", 118),
        (axes[1], asl_specs, "(b) ASL Hands + Velocity (252D / Transfer)", 108),
    ]

    for ax, specs, title, y_max in panel_cfg:
        valid = [(k, lbl) for k, lbl in specs if k in arch_bench]
        if not valid:
            ax.text(0.5, 0.5, "No benchmark data", ha="center", va="center")
            ax.axis("off")
            continue

        keys = [k for k, _ in valid]
        xlabels = [
            f"{lbl}\n({_fmt_params(arch_bench[k]['num_params'])})"
            for k, lbl in valid
        ]
        top1 = [arch_bench[k]["top1_acc"] * 100.0 for k in keys]
        top5 = [arch_bench[k]["top5_acc"] * 100.0 for k in keys]
        f1 = [arch_bench[k]["macro_f1"] * 100.0 for k in keys]

        x = np.arange(len(valid))
        b1 = ax.bar(x - w, top1, width=w, label="Top-1 Accuracy (%)", color="#2563eb")
        b2 = ax.bar(x, top5, width=w, label="Top-5 Accuracy (%)", color="#10b981")
        b3 = ax.bar(x + w, f1, width=w, label="Macro-F1 (×100)", color="#f59e0b")

        for bars in (b1, b2, b3):
            for bar in bars:
                h = bar.get_height()
                ax.annotate(
                    f"{h:.1f}",
                    xy=(bar.get_x() + bar.get_width() / 2.0, h),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=7.2,
                    fontweight="bold",
                )

        ax.set_xticks(x)
        ax.set_xticklabels(xlabels, fontsize=8.3)
        ax.set_ylim(0, y_max)
        ax.set_ylabel("Score (%)", fontsize=9.5)
        ax.set_title(title, fontsize=10.5, fontweight="bold", pad=10)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.legend(frameon=True, loc="upper center", ncol=3, fontsize=8.0)

    fig.suptitle(
        "Temporal Architecture Comparison: CNN-1D vs. Bi-LSTM vs. CNN-BiLSTM vs. Transformer (50-Word Vocabulary)",
        fontsize=11.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_grammar_benchmark(gram: dict, out_path: Path) -> None:
    groups = ["ASL → ISL\n(Exact-Match %)", "ASL → ISL\n(sacreBLEU)", "ISL → ASL\n(Exact-Match %)", "ISL → ASL\n(sacreBLEU)"]
    base = [
        gram["asl_to_isl"]["baseline"]["exact_match_pct"],
        gram["asl_to_isl"]["baseline"]["bleu"],
        gram["isl_to_asl"]["baseline"]["exact_match_pct"],
        gram["isl_to_asl"]["baseline"]["bleu"],
    ]
    reord = [
        gram["asl_to_isl"]["reordered"]["exact_match_pct"],
        gram["asl_to_isl"]["reordered"]["bleu"],
        gram["isl_to_asl"]["reordered"]["exact_match_pct"],
        gram["isl_to_asl"]["reordered"]["bleu"],
    ]

    x = np.arange(len(groups))
    w = 0.34

    fig, ax = plt.subplots(figsize=(8.6, 4.6), dpi=200)
    b1 = ax.bar(x - w / 2, base, width=w, label="Word-for-Word Baseline", color="#94a3b8")
    b2 = ax.bar(x + w / 2, reord, width=w, label="SVO ↔ SOV Grammar Reorderer", color="#2563eb")

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.1f}",
                xy=(bar.get_x() + bar.get_width() / 2.0, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
            )

    ax.set_xticks(x)
    ax.set_xticklabels(groups, fontsize=9)
    ax.set_ylim(0, 124)
    ax.set_ylabel("Score", fontsize=10)
    ax.set_title(
        f"Experiment 3: Cross-Lingual SVO ↔ SOV Grammar Benchmark ({gram['num_phrases_per_direction']} Bilingual Phrases)",
        fontsize=11,
        fontweight="bold",
        pad=12,
    )
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=True, loc="upper center", ncol=2, fontsize=9)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _fmt_params(n: int) -> str:
    if n >= 1_000_000:
        return f"{n / 1_000_000:.2f}M"
    return f"{n / 1_000:.0f}K"


def plot_architecture_comparison(arch_bench: Dict[str, dict], out_path: Path) -> None:
    """Publication-ready 200-DPI 2-panel comparison of 4 temporal architectures on ISL & ASL."""
    isl_specs = [
        ("isl_full_cnn1d", "CNN-1D"),
        ("isl_full_bilstm", "Bi-LSTM"),
        ("isl_full_cnn_bilstm", "CNN-BiLSTM"),
        ("isl_full_transformer", "Transformer"),
    ]
    asl_specs = [
        ("asl_hands_vel_cnn1d", "CNN-1D"),
        ("asl_hands_vel_bilstm", "Bi-LSTM"),
        ("asl_hands_vel_cnn_bilstm", "CNN-BiLSTM"),
        ("asl_hands_vel_transformer", "Transformer"),
        ("asl_hands_vel_cnn_bilstm_transfer", "CNN-BiLSTM\n+ISL Trans."),
        ("asl_hands_vel_transformer_transfer", "Transformer\n+ISL Trans."),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2), dpi=200)
    w = 0.25

    panel_cfg = [
        (axes[0], isl_specs, "(a) ISL Full + Face NMM (255D)", 118),
        (axes[1], asl_specs, "(b) ASL Hands + Velocity (252D / Transfer)", 108),
    ]

    for ax, specs, title, y_max in panel_cfg:
        valid = [(k, lbl) for k, lbl in specs if k in arch_bench]
        if not valid:
            ax.text(0.5, 0.5, "No benchmark data", ha="center", va="center")
            ax.axis("off")
            continue

        keys = [k for k, _ in valid]
        xlabels = [
            f"{lbl}\n({_fmt_params(arch_bench[k]['num_params'])})"
            for k, lbl in valid
        ]
        top1 = [arch_bench[k]["top1_acc"] * 100.0 for k in keys]
        top5 = [arch_bench[k]["top5_acc"] * 100.0 for k in keys]
        f1 = [arch_bench[k]["macro_f1"] * 100.0 for k in keys]

        x = np.arange(len(valid))
        b1 = ax.bar(x - w, top1, width=w, label="Top-1 Accuracy (%)", color="#2563eb")
        b2 = ax.bar(x, top5, width=w, label="Top-5 Accuracy (%)", color="#10b981")
        b3 = ax.bar(x + w, f1, width=w, label="Macro-F1 (×100)", color="#f59e0b")

        for bars in (b1, b2, b3):
            for bar in bars:
                h = bar.get_height()
                ax.annotate(
                    f"{h:.1f}",
                    xy=(bar.get_x() + bar.get_width() / 2.0, h),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=7.2,
                    fontweight="bold",
                )

        ax.set_xticks(x)
        ax.set_xticklabels(xlabels, fontsize=8.3)
        ax.set_ylim(0, y_max)
        ax.set_ylabel("Score (%)", fontsize=9.5)
        ax.set_title(title, fontsize=10.5, fontweight="bold", pad=10)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.legend(frameon=True, loc="upper center", ncol=3, fontsize=8.0)

    fig.suptitle(
        "Temporal Architecture Comparison: CNN-1D vs. Bi-LSTM vs. CNN-BiLSTM vs. Transformer (50-Word Vocabulary)",
        fontsize=11.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_jerk_and_latency(sl: dict, out_path: Path) -> None:
    sm = sl["smoothness"]
    lat = sl.get("latency", {})

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=200)

    # Left subplot: Raw vs Spline Mean Joint Jerk
    ax = axes[0]
    cats = ["ASL → ISL", "ISL → ASL", "Macro Avg"]
    raw_vals = [
        sm["asl_to_isl"]["raw_mean_joint_jerk"],
        sm["isl_to_asl"]["raw_mean_joint_jerk"],
        sm["macro_average"]["raw_mean_joint_jerk"],
    ]
    spl_vals = [
        sm["asl_to_isl"]["spline_mean_joint_jerk"],
        sm["isl_to_asl"]["spline_mean_joint_jerk"],
        sm["macro_average"]["spline_mean_joint_jerk"],
    ]
    reds = [
        sm["asl_to_isl"]["jerk_reduction_pct"],
        sm["isl_to_asl"]["jerk_reduction_pct"],
        sm["macro_average"]["jerk_reduction_pct"],
    ]
    x = np.arange(len(cats))
    w = 0.34
    b1 = ax.bar(x - w / 2, raw_vals, width=w, label="Raw Concatenation", color="#ef4444")
    b2 = ax.bar(x + w / 2, spl_vals, width=w, label="Cubic-Spline Stitching (K=6)", color="#10b981")

    for i, bar in enumerate(b1):
        h = bar.get_height()
        ax.annotate(f"{h:.3f}", (bar.get_x() + bar.get_width() / 2, h), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8)
    for i, bar in enumerate(b2):
        h = bar.get_height()
        ax.annotate(
            f"{h:.3f}\n(-{reds[i]:.1f}%)",
            (bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            fontsize=8,
            fontweight="bold",
            color="#047857",
        )

    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=9)
    ax.set_ylim(0, max(raw_vals) * 1.25)
    ax.set_ylabel("Boundary Mean Joint Jerk (Lower = Smoother)", fontsize=9)
    ax.set_title("Experiment 4a: Boundary Motion Smoothness", fontsize=10.5, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=True, loc="upper right", fontsize=8.5)

    # Right subplot: Latency Breakdown (CUDA vs CPU-Only Portability)
    ax2 = axes[1]
    lat_cuda = sl.get("latency_cuda") or sl.get("latency")
    lat_cpu = sl.get("latency_cpu")
    if lat_cuda:
        stages = [
            "MediaPipe\nHolistic",
            "Classifier\nInference",
            "Grammar\nReorder",
            "Cubic-Spline\nStitching",
            "2.5D Bot\nRender",
        ]
        cuda_vals = [
            lat_cuda["mediapipe_frame_ms"],
            lat_cuda["bilstm_inference_ms"],
            lat_cuda["grammar_reorder_ms"],
            lat_cuda["pose_stitch_ms"],
            lat_cuda["skeleton_render_ms"],
        ]
        y_pos = np.arange(len(stages))
        if lat_cpu:
            cpu_vals = [
                lat_cpu["mediapipe_frame_ms"],
                lat_cpu["bilstm_inference_ms"],
                lat_cpu["grammar_reorder_ms"],
                lat_cpu["pose_stitch_ms"],
                lat_cpu["skeleton_render_ms"],
            ]
            h_bar = 0.36
            b_gpu = ax2.barh(y_pos - h_bar / 2, cuda_vals, height=h_bar, color="#2563eb", label="CUDA (RTX 4070)")
            b_cpu = ax2.barh(y_pos + h_bar / 2, cpu_vals, height=h_bar, color="#f59e0b", label="CPU-Only (0 MB VRAM)")
            for bars in (b_gpu, b_cpu):
                for bar in bars:
                    val = bar.get_width()
                    ax2.annotate(
                        f" {val:.2f} ms" if val >= 0.1 else f" {val:.4f} ms",
                        xy=(val, bar.get_y() + bar.get_height() / 2),
                        va="center",
                        ha="left",
                        fontsize=7.3,
                        fontweight="bold",
                    )
            ax2.set_yticks(y_pos)
            ax2.set_yticklabels(stages, fontsize=8.5)
            ax2.invert_yaxis()
            ax2.set_xlim(0, max(max(cuda_vals), max(cpu_vals)) * 1.36)
            ax2.legend(frameon=True, loc="lower right", fontsize=8.0)
            ax2.set_title(
                f"Experiment 4b: CUDA ({lat_cuda['phrase_trigger_e2e_ms']:.1f}ms) vs CPU-Only ({lat_cpu['phrase_trigger_e2e_ms']:.1f}ms)",
                fontsize=10.0,
                fontweight="bold",
            )
        else:
            colors = ["#6366f1", "#2563eb", "#0ea5e9", "#10b981", "#f59e0b"]
            bars = ax2.barh(stages, cuda_vals, color=colors)
            ax2.invert_yaxis()
            for bar, val in zip(bars, cuda_vals):
                ax2.annotate(
                    f" {val:.3f} ms",
                    xy=(val, bar.get_y() + bar.get_height() / 2),
                    va="center",
                    ha="left",
                    fontsize=8.5,
                    fontweight="bold",
                )
            ax2.set_xlim(0, max(cuda_vals) * 1.32)
            ax2.set_title(
                f"Experiment 4b: E2E Latency ({lat_cuda['live_fps']:.1f} FPS Live | {lat_cuda['phrase_trigger_e2e_ms']:.2f} ms Translate)",
                fontsize=10.5,
                fontweight="bold",
            )
        ax2.set_xlabel("Latency (ms)", fontsize=9)
        ax2.grid(axis="x", linestyle="--", alpha=0.35)
    else:
        ax2.text(0.5, 0.5, "Run 06_live_demo.py --benchmark-headless", ha="center", va="center")
        ax2.axis("off")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _fmt_params(n: int) -> str:
    if n >= 1_000_000:
        return f"{n / 1_000_000:.2f}M"
    return f"{n / 1_000:.0f}K"


def plot_architecture_comparison(arch_bench: Dict[str, dict], out_path: Path) -> None:
    """Publication-ready 200-DPI 2-panel comparison of 4 temporal architectures on ISL & ASL."""
    isl_specs = [
        ("isl_full_cnn1d", "CNN-1D"),
        ("isl_full_bilstm", "Bi-LSTM"),
        ("isl_full_cnn_bilstm", "CNN-BiLSTM"),
        ("isl_full_transformer", "Transformer"),
    ]
    asl_specs = [
        ("asl_hands_vel_cnn1d", "CNN-1D"),
        ("asl_hands_vel_bilstm", "Bi-LSTM"),
        ("asl_hands_vel_cnn_bilstm", "CNN-BiLSTM"),
        ("asl_hands_vel_transformer", "Transformer"),
        ("asl_hands_vel_cnn_bilstm_transfer", "CNN-BiLSTM\n+ISL Trans."),
        ("asl_hands_vel_transformer_transfer", "Transformer\n+ISL Trans."),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2), dpi=200)
    w = 0.25

    panel_cfg = [
        (axes[0], isl_specs, "(a) ISL Full + Face NMM (255D)", 118),
        (axes[1], asl_specs, "(b) ASL Hands + Velocity (252D / Transfer)", 108),
    ]

    for ax, specs, title, y_max in panel_cfg:
        valid = [(k, lbl) for k, lbl in specs if k in arch_bench]
        if not valid:
            ax.text(0.5, 0.5, "No benchmark data", ha="center", va="center")
            ax.axis("off")
            continue

        keys = [k for k, _ in valid]
        xlabels = [
            f"{lbl}\n({_fmt_params(arch_bench[k]['num_params'])})"
            for k, lbl in valid
        ]
        top1 = [arch_bench[k]["top1_acc"] * 100.0 for k in keys]
        top5 = [arch_bench[k]["top5_acc"] * 100.0 for k in keys]
        f1 = [arch_bench[k]["macro_f1"] * 100.0 for k in keys]

        x = np.arange(len(valid))
        b1 = ax.bar(x - w, top1, width=w, label="Top-1 Accuracy (%)", color="#2563eb")
        b2 = ax.bar(x, top5, width=w, label="Top-5 Accuracy (%)", color="#10b981")
        b3 = ax.bar(x + w, f1, width=w, label="Macro-F1 (×100)", color="#f59e0b")

        for bars in (b1, b2, b3):
            for bar in bars:
                h = bar.get_height()
                ax.annotate(
                    f"{h:.1f}",
                    xy=(bar.get_x() + bar.get_width() / 2.0, h),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=7.2,
                    fontweight="bold",
                )

        ax.set_xticks(x)
        ax.set_xticklabels(xlabels, fontsize=8.3)
        ax.set_ylim(0, y_max)
        ax.set_ylabel("Score (%)", fontsize=9.5)
        ax.set_title(title, fontsize=10.5, fontweight="bold", pad=10)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.legend(frameon=True, loc="upper center", ncol=3, fontsize=8.0)

    fig.suptitle(
        "Temporal Architecture Comparison: CNN-1D vs. Bi-LSTM vs. CNN-BiLSTM vs. Transformer (50-Word Vocabulary)",
        fontsize=11.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    rec = load_json(Path("results/recognition_metrics.json"))
    gram = load_json(Path("results/grammar_metrics.json"))
    sl = load_json(Path("results/smoothness_latency.json"))
    arch_path = Path("results/architecture_benchmark.json")
    arch_bench = load_json(arch_path) if arch_path.exists() else {}

    plot_dir = Path("results/plots")
    p_ablation = plot_dir / "ablation_comparison.png"
    p_arch = plot_dir / "architecture_comparison.png"
    p_grammar = plot_dir / "grammar_benchmark.png"
    p_smooth = plot_dir / "jerk_smoothness.png"

    plot_ablation_comparison(rec, p_ablation)
    if arch_bench:
        plot_architecture_comparison(arch_bench, p_arch)
    plot_grammar_benchmark(gram, p_grammar)
    plot_jerk_and_latency(sl, p_smooth)

    print("\n" + "=" * 102)
    print("PAPER EVALUATION SUITE — ALL EXPERIMENTS SUMMARY (PRD SECTION 9 + ARCHITECTURE & CPU PORTABILITY)")
    print("=" * 102)

    print("\n[EXPERIMENTS 1 & 2] Bidirectional 50-Word Recognition, Ablation & ASL Boost (Baseline Log)")
    print("-" * 102)
    print(f"{'Run Key':<20} | {'Dim':>4} | {'Top-1':>8} | {'Top-5':>8} | {'Macro-F1':>9} | {'Peak VRAM':>10} | {'Time':>7}")
    print("-" * 102)
    for k in ["isl_full", "isl_hands", "asl_full", "asl_hands", "asl_hands_vel", "asl_full_transfer"]:
        if k not in rec:
            continue
        r = rec[k]
        print(
            f"{k:<20} | {r['input_dim']:>4} | {r['top1_acc']*100:7.2f}% | {r['top5_acc']*100:7.2f}% | "
            f"{r['macro_f1']:9.4f} | {r['peak_vram_allocated_mb']:7.2f} MB | {r['train_seconds']:5.1f} s"
        )
    print("-" * 102)

    if arch_bench:
        print("\n[ARCHITECTURE BENCHMARK] CNN-1D vs. Bi-LSTM vs. CNN-BiLSTM vs. Transformer + Transfer")
        print("-" * 102)
        print(
            f"{'Run Key':<34} | {'Arch':<11} | {'Params':>9} | {'Top-1':>7} | {'Top-5':>7} | "
            f"{'F1':>6} | {'Inf(ms)':>7} | {'VRAM':>8}"
        )
        print("-" * 102)
        for k, r in arch_bench.items():
            print(
                f"{k:<34} | {r['arch']:<11} | {r['num_params']:>9,} | {r['top1_acc']*100:6.2f}% | "
                f"{r['top5_acc']*100:6.2f}% | {r['macro_f1']:6.4f} | {r['inference_latency_ms']:7.3f} | "
                f"{r['peak_vram_allocated_mb']:5.1f} MB"
            )
        print("-" * 102)

    print("\n[EXPERIMENT 3] Cross-Lingual SVO <-> SOV Grammar Reordering (60 Bilingual Phrases)")
    print("-" * 102)
    for lbl, key in [("ASL -> ISL", "asl_to_isl"), ("ISL -> ASL", "isl_to_asl")]:
        g = gram[key]
        print(
            f"  {lbl}: Baseline EM={g['baseline']['exact_match_pct']:5.2f}%, BLEU={g['baseline']['bleu']:6.2f}  -->  "
            f"Reordered EM={g['reordered']['exact_match_pct']:6.2f}%, BLEU={g['reordered']['bleu']:6.2f} "
            f"(+{g['delta']['exact_match_pct']:.2f} pp EM, +{g['delta']['bleu']:.2f} BLEU)"
        )

    print("\n[EXPERIMENT 4] Cubic-Spline Co-Articulation Smoothness & CUDA vs. CPU-Only Portability")
    print("-" * 102)
    sm = sl["smoothness"]
    for lbl, key in [("ASL -> ISL", "asl_to_isl"), ("ISL -> ASL", "isl_to_asl")]:
        s = sm[key]
        print(
            f"  {lbl}: Raw Jerk={s['raw_mean_joint_jerk']:.4f}  -->  Spline Jerk={s['spline_mean_joint_jerk']:.4f} "
            f"(-{s['jerk_reduction_pct']:.2f}% jerk reduction, {s['avg_stitch_latency_ms']:.2f} ms stitch)"
        )

    port_rows = []
    if "latency_cuda" in sl:
        port_rows.append(("CUDA (RTX 4070)", sl["latency_cuda"]))
    elif "latency" in sl:
        port_rows.append(("CUDA (RTX 4070)", sl["latency"]))
    if "latency_cpu" in sl:
        port_rows.append(("CPU-Only (0 MB)", sl["latency_cpu"]))

    if port_rows:
        print("\n  Hardware Portability Benchmark (100 Headless E2E Passes):")
        print(
            f"  {'Profile':<18} | {'MP(ms)':>7} | {'Clf(ms)':>7} | {'Gram(ms)':>8} | {'Stitch':>7} | "
            f"{'Bot(ms)':>7} | {'Phrase E2E':>10} | {'Live FPS':>8} | {'VRAM':>8}"
        )
        for lbl, lat in port_rows:
            vram = float(lat.get("peak_vram_mb", 0.0))
            print(
                f"  {lbl:<18} | {lat['mediapipe_frame_ms']:7.2f} | {lat['bilstm_inference_ms']:7.3f} | "
                f"{lat['grammar_reorder_ms']:8.4f} | {lat['pose_stitch_ms']:7.2f} | {lat['skeleton_render_ms']:7.2f} | "
                f"{lat['phrase_trigger_e2e_ms']:7.2f} ms | {lat['live_fps']:8.2f} | {vram:5.1f} MB"
            )

    print("\nGenerated Paper Figures:")
    print(f"  - {p_ablation}")
    if arch_bench:
        print(f"  - {p_arch}")
    print(f"  - {p_grammar}")
    print(f"  - {p_smooth}")
    print("=" * 102)


if __name__ == "__main__":
    main()

"""Module 7: Paper Evaluation Aggregator & Publication-Quality Plot Generator.

Reads `results/recognition_metrics.json`, `results/grammar_metrics.json`, and
`results/smoothness_latency.json`, prints paper-ready tables for all 4 experiments
(PRD Section 9), and exports high-DPI comparison charts to `results/plots/`:
  - `results/plots/ablation_comparison.png`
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

    # Right subplot: Latency Breakdown (ms)
    ax2 = axes[1]
    if lat:
        stages = [
            "MediaPipe\nHolistic",
            "PoseBiLSTM\n(RTX 4070)",
            "Grammar\nReorder",
            "Cubic-Spline\nStitching",
            "2D Skeleton\nRender",
        ]
        ms_vals = [
            lat["mediapipe_frame_ms"],
            lat["bilstm_inference_ms"],
            lat["grammar_reorder_ms"],
            lat["pose_stitch_ms"],
            lat["skeleton_render_ms"],
        ]
        colors = ["#6366f1", "#2563eb", "#0ea5e9", "#10b981", "#f59e0b"]
        bars = ax2.barh(stages, ms_vals, color=colors)
        ax2.invert_yaxis()
        for bar, val in zip(bars, ms_vals):
            ax2.annotate(
                f" {val:.3f} ms",
                xy=(val, bar.get_y() + bar.get_height() / 2),
                va="center",
                ha="left",
                fontsize=8.5,
                fontweight="bold",
            )
        ax2.set_xlim(0, max(ms_vals) * 1.32)
        ax2.set_xlabel("Latency (ms)", fontsize=9)
        ax2.set_title(
            f"Experiment 4b: E2E Latency ({lat['live_fps']:.1f} FPS Live | {lat['phrase_trigger_e2e_ms']:.2f} ms Translate)",
            fontsize=10.5,
            fontweight="bold",
        )
        ax2.grid(axis="x", linestyle="--", alpha=0.35)
    else:
        ax2.text(0.5, 0.5, "Run 06_live_demo.py --benchmark-headless", ha="center", va="center")
        ax2.axis("off")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    rec = load_json(Path("results/recognition_metrics.json"))
    gram = load_json(Path("results/grammar_metrics.json"))
    sl = load_json(Path("results/smoothness_latency.json"))

    plot_dir = Path("results/plots")
    p_ablation = plot_dir / "ablation_comparison.png"
    p_grammar = plot_dir / "grammar_benchmark.png"
    p_smooth = plot_dir / "jerk_smoothness.png"

    plot_ablation_comparison(rec, p_ablation)
    plot_grammar_benchmark(gram, p_grammar)
    plot_jerk_and_latency(sl, p_smooth)

    print("\n" + "=" * 90)
    print("PAPER EVALUATION SUITE — ALL 4 EXPERIMENTS SUMMARY (PRD SECTION 9)")
    print("=" * 90)

    print("\n[EXPERIMENTS 1 & 2] Bidirectional 50-Word Recognition, Ablation & ASL Boost")
    print("-" * 90)
    print(f"{'Run Key':<20} | {'Dim':>4} | {'Top-1':>8} | {'Top-5':>8} | {'Macro-F1':>9} | {'Peak VRAM':>10} | {'Time':>7}")
    print("-" * 90)
    for k in ["isl_full", "isl_hands", "asl_full", "asl_hands", "asl_hands_vel", "asl_full_transfer"]:
        if k not in rec:
            continue
        r = rec[k]
        print(
            f"{k:<20} | {r['input_dim']:>4} | {r['top1_acc']*100:7.2f}% | {r['top5_acc']*100:7.2f}% | "
            f"{r['macro_f1']:9.4f} | {r['peak_vram_allocated_mb']:7.2f} MB | {r['train_seconds']:5.1f} s"
        )
    print("-" * 90)

    print("\n[EXPERIMENT 3] Cross-Lingual SVO <-> SOV Grammar Reordering (60 Bilingual Phrases)")
    print("-" * 90)
    for lbl, key in [("ASL -> ISL", "asl_to_isl"), ("ISL -> ASL", "isl_to_asl")]:
        g = gram[key]
        print(
            f"  {lbl}: Baseline EM={g['baseline']['exact_match_pct']:5.2f}%, BLEU={g['baseline']['bleu']:6.2f}  -->  "
            f"Reordered EM={g['reordered']['exact_match_pct']:6.2f}%, BLEU={g['reordered']['bleu']:6.2f} "
            f"(+{g['delta']['exact_match_pct']:.2f} pp EM, +{g['delta']['bleu']:.2f} BLEU)"
        )

    print("\n[EXPERIMENT 4] Cubic-Spline Co-Articulation Smoothness & RTX 4070 Efficiency")
    print("-" * 90)
    sm = sl["smoothness"]
    for lbl, key in [("ASL -> ISL", "asl_to_isl"), ("ISL -> ASL", "isl_to_asl")]:
        s = sm[key]
        print(
            f"  {lbl}: Raw Jerk={s['raw_mean_joint_jerk']:.4f}  -->  Spline Jerk={s['spline_mean_joint_jerk']:.4f} "
            f"(-{s['jerk_reduction_pct']:.2f}% jerk reduction, {s['avg_stitch_latency_ms']:.2f} ms stitch)"
        )
    if "latency" in sl:
        lat = sl["latency"]
        print(
            f"  Efficiency ({lat['gpu_name']}): MediaPipe={lat['mediapipe_frame_ms']:.2f} ms | "
            f"Bi-LSTM={lat['bilstm_inference_ms']:.2f} ms | Grammar={lat['grammar_reorder_ms']:.4f} ms | "
            f"Stitch={lat['pose_stitch_ms']:.2f} ms | Render={lat['skeleton_render_ms']:.2f} ms"
        )
        print(
            f"  Live Loop FPS={lat['live_fps']:.2f} FPS | Playback Render={lat['playback_render_fps']:.1f} FPS | "
            f"Phrase Translate E2E={lat['phrase_trigger_e2e_ms']:.2f} ms"
        )

    print("\nGenerated Paper Figures:")
    print(f"  - {p_ablation}")
    print(f"  - {p_grammar}")
    print(f"  - {p_smooth}")
    print("=" * 90)


if __name__ == "__main__":
    main()

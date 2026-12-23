"""Module 5: Cubic-Spline Co-Articulation Pose Stitcher & Boundary Jerk Benchmark.

Loads canonical (30, 255) pose clips from `data/canonical_poses/{target_lang}/`,
synthesizes smooth K-frame transitions across sign boundaries via
`scipy.interpolate.CubicSpline`, and quantifies boundary Mean Joint Jerk reduction
(Raw Concatenation vs. Cubic-Spline Stitching) across all 60 bilingual phrases in
`configs/grammar_test_phrases.json`.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
from scipy.interpolate import CubicSpline

# In the locked 255D layout:
#   Upper body (45): 15 points -> indices 5 & 6 are Pose #15 (L_wrist) & #16 (R_wrist) => floats [15:21]
#   Left hand  (63): 21 points => floats [45:108]
#   Right hand (63): 21 points => floats [108:171]
WRIST_SLICE = slice(15, 21)
LEFT_HAND_SLICE = slice(45, 108)
RIGHT_HAND_SLICE = slice(108, 171)


def load_canonical_pose(
    concept_id: int,
    target_lang: str,
    canonical_root: Path = Path("data/canonical_poses"),
) -> np.ndarray:
    path = canonical_root / target_lang / f"{int(concept_id)}.npy"
    if not path.exists():
        raise FileNotFoundError(f"Canonical pose clip missing: {path}")
    arr = np.load(path).astype(np.float32, copy=False)
    if arr.shape != (30, 255):
        raise ValueError(f"Expected canonical shape (30, 255), got {arr.shape} in {path}")
    return arr


def concat_raw_poses(
    concept_ids: Sequence[int],
    target_lang: str,
    canonical_root: Path = Path("data/canonical_poses"),
) -> Tuple[np.ndarray, List[int]]:
    """Directly concatenate canonical poses with zero transition synthesis."""
    if not concept_ids:
        return np.zeros((0, 255), dtype=np.float32), []
    clips = [load_canonical_pose(cid, target_lang, canonical_root) for cid in concept_ids]
    if len(clips) == 1:
        return clips[0].copy(), []

    boundaries: List[int] = []
    cursor = 0
    for clip in clips[:-1]:
        cursor += clip.shape[0]
        boundaries.append(cursor)
    return np.concatenate(clips, axis=0).astype(np.float32, copy=False), boundaries


def stitch_poses_with_boundaries(
    concept_ids: Sequence[int],
    target_lang: str,
    transition_frames: int = 6,
    anchor_frames: int = 3,
    canonical_root: Path = Path("data/canonical_poses"),
) -> Tuple[np.ndarray, List[Tuple[int, int]]]:
    """Concatenate canonical poses with CubicSpline co-articulation transition frames.

    For each adjacent pair (P_i, P_{i+1}), anchors on the last `anchor_frames` (3)
    of P_i at t=[0, 1, 2] and first `anchor_frames` (3) of P_{i+1} at
    t=[3+K, 4+K, 5+K], fits `CubicSpline` across all 255 channels, and evaluates
    at t=[3 .. 2+K] to synthesize K smooth transition frames.

    Returns:
        (stitched_sequence, transition_spans) where each span is (start_idx, end_idx).
    """
    if not concept_ids:
        return np.zeros((0, 255), dtype=np.float32), []

    clips = [load_canonical_pose(cid, target_lang, canonical_root) for cid in concept_ids]
    if len(clips) == 1:
        return clips[0].copy(), []

    k = int(transition_frames)
    a = int(anchor_frames)
    t_anchors = np.concatenate(
        [np.arange(0, a, dtype=np.float64), np.arange(a + k, 2 * a + k, dtype=np.float64)]
    )
    t_eval = np.arange(a, a + k, dtype=np.float64)

    segments: List[np.ndarray] = [clips[0]]
    spans: List[Tuple[int, int]] = []
    cursor = clips[0].shape[0]

    for i in range(len(clips) - 1):
        p_prev = clips[i]
        p_next = clips[i + 1]
        y_anchors = np.concatenate([p_prev[-a:], p_next[:a]], axis=0).astype(np.float64)
        spline = CubicSpline(t_anchors, y_anchors, axis=0, bc_type="not-a-knot")
        trans = spline(t_eval).astype(np.float32)
        trans = np.nan_to_num(trans, nan=0.0, posinf=0.0, neginf=0.0)

        spans.append((cursor, cursor + k))
        segments.append(trans)
        cursor += k

        segments.append(p_next)
        cursor += p_next.shape[0]

    stitched = np.concatenate(segments, axis=0).astype(np.float32, copy=False)
    assert np.isfinite(stitched).all(), "Non-finite values produced by cubic-spline stitcher!"
    return stitched, spans


def stitch_poses(
    concept_ids: Sequence[int],
    target_lang: str,
    transition_frames: int = 6,
    canonical_root: Path = Path("data/canonical_poses"),
) -> np.ndarray:
    """Public helper returning the stitched (T_total, 255) float32 pose array."""
    seq, _ = stitch_poses_with_boundaries(
        concept_ids=concept_ids,
        target_lang=target_lang,
        transition_frames=transition_frames,
        canonical_root=canonical_root,
    )
    return seq


def _extract_hand_wrist_xyz(pose_seq: np.ndarray) -> np.ndarray:
    """Extract (T, 44, 3) hand + wrist 3D coordinates from (T, 255) pose array."""
    wrists = pose_seq[:, WRIST_SLICE]  # (T, 6) = 2 joints
    l_hand = pose_seq[:, LEFT_HAND_SLICE]  # (T, 63) = 21 joints
    r_hand = pose_seq[:, RIGHT_HAND_SLICE]  # (T, 63) = 21 joints
    combined = np.concatenate([wrists, l_hand, r_hand], axis=-1)  # (T, 132)
    return combined.reshape(pose_seq.shape[0], 44, 3)


def compute_boundary_jerk(
    pose_seq: np.ndarray,
    boundary_indices: Sequence[int | Tuple[int, int]],
    window: int = 5,
) -> float:
    """Compute Mean Joint Jerk (3rd-order discrete derivative) over transition boundary windows.

    Args:
        pose_seq: (T, 255) pose trajectory.
        boundary_indices: List of scalar boundary frame indices `b` (for raw concat) or
            `(start, end)` transition spans (for spline-stitched sequences).
        window: Frames before/after each boundary to include in the jerk window.

    Returns:
        Mean Euclidean jerk magnitude across all 44 hand+wrist 3D joints over boundary windows.
    """
    if pose_seq.shape[0] < 4 or not boundary_indices:
        return 0.0

    p = _extract_hand_wrist_xyz(pose_seq).astype(np.float64)
    v = p[1:] - p[:-1]
    a = v[1:] - v[:-1]
    j = a[1:] - a[:-1]  # (T-3, 44, 3)
    jerk_mag = np.linalg.norm(j, axis=-1)  # (T-3, 44)
    max_t = jerk_mag.shape[0]

    window_chunks: List[np.ndarray] = []
    for b in boundary_indices:
        if isinstance(b, tuple):
            lo = max(0, b[0] - window)
            hi = min(max_t, b[1] + window)
        else:
            lo = max(0, int(b) - window)
            hi = min(max_t, int(b) + window)
        if hi > lo:
            window_chunks.append(jerk_mag[lo:hi])

    if not window_chunks:
        return 0.0
    return float(np.mean(np.concatenate(window_chunks, axis=0)))


def benchmark_smoothness(
    config_path: Path = Path("configs/concept_map.json"),
    phrases_path: Path = Path("configs/grammar_test_phrases.json"),
    canonical_root: Path = Path("data/canonical_poses"),
    out_path: Path = Path("results/smoothness_latency.json"),
    transition_frames: int = 6,
    window: int = 5,
) -> dict:
    concepts = json.loads(config_path.read_text(encoding="utf-8"))
    gloss_to_id = {c["gloss"].upper(): int(c["concept_id"]) for c in concepts}
    phrases = json.loads(phrases_path.read_text(encoding="utf-8"))

    dir_results: Dict[str, dict] = {}
    for direction, target_lang, gloss_key in [
        ("asl_to_isl", "isl", "isl_gloss"),
        ("isl_to_asl", "asl", "asl_gloss"),
    ]:
        raw_jerks: List[float] = []
        spline_jerks: List[float] = []
        stitch_ms_list: List[float] = []

        for item in phrases:
            cids = [gloss_to_id[g.upper()] for g in item[gloss_key]]
            if len(cids) < 2:
                continue

            raw_seq, raw_bounds = concat_raw_poses(cids, target_lang, canonical_root)
            t0 = time.perf_counter()
            spline_seq, spline_spans = stitch_poses_with_boundaries(
                cids, target_lang, transition_frames=transition_frames, canonical_root=canonical_root
            )
            stitch_ms_list.append((time.perf_counter() - t0) * 1000.0)

            raw_jerks.append(compute_boundary_jerk(raw_seq, raw_bounds, window=window))
            spline_jerks.append(compute_boundary_jerk(spline_seq, spline_spans, window=window))

        raw_mean = float(np.mean(raw_jerks))
        spline_mean = float(np.mean(spline_jerks))
        reduction_pct = ((raw_mean - spline_mean) / max(raw_mean, 1e-9)) * 100.0

        dir_results[direction] = {
            "target_lang": target_lang,
            "num_phrases": len(raw_jerks),
            "transition_frames": transition_frames,
            "boundary_window": window,
            "raw_mean_joint_jerk": round(raw_mean, 6),
            "spline_mean_joint_jerk": round(spline_mean, 6),
            "jerk_reduction_pct": round(reduction_pct, 2),
            "avg_stitch_latency_ms": round(float(np.mean(stitch_ms_list)), 3),
        }

    overall_raw = float(
        np.mean([dir_results["asl_to_isl"]["raw_mean_joint_jerk"], dir_results["isl_to_asl"]["raw_mean_joint_jerk"]])
    )
    overall_spline = float(
        np.mean([dir_results["asl_to_isl"]["spline_mean_joint_jerk"], dir_results["isl_to_asl"]["spline_mean_joint_jerk"]])
    )
    overall_red = ((overall_raw - overall_spline) / max(overall_raw, 1e-9)) * 100.0

    # Merge into smoothness_latency.json so headless latency benchmark can coexist cleanly
    existing = {}
    if out_path.exists():
        try:
            existing = json.loads(out_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            existing = {}

    existing["smoothness"] = {
        "asl_to_isl": dir_results["asl_to_isl"],
        "isl_to_asl": dir_results["isl_to_asl"],
        "macro_average": {
            "raw_mean_joint_jerk": round(overall_raw, 6),
            "spline_mean_joint_jerk": round(overall_spline, 6),
            "jerk_reduction_pct": round(overall_red, 2),
        },
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(existing, indent=2) + "\n", encoding="utf-8")

    print("\n" + "=" * 84)
    print(f"POSE STITCHING SMOOTHNESS BENCHMARK ({len(phrases)} Bilingual Phrases, K={transition_frames}, W=+/-{window})")
    print("-" * 84)
    print(f"{'Direction':<14} | {'Raw Jerk':>12} | {'Spline Jerk':>12} | {'Reduction':>11} | {'Avg Stitch ms':>14}")
    print("-" * 84)
    for label, key in [("ASL -> ISL", "asl_to_isl"), ("ISL -> ASL", "isl_to_asl")]:
        r = dir_results[key]
        print(
            f"{label:<14} | {r['raw_mean_joint_jerk']:12.6f} | {r['spline_mean_joint_jerk']:12.6f} | "
            f"{r['jerk_reduction_pct']:10.2f}% | {r['avg_stitch_latency_ms']:11.3f} ms"
        )
    print("-" * 84)
    print(
        f"MACRO AVERAGE  | {overall_raw:12.6f} | {overall_spline:12.6f} | {overall_red:10.2f}% |"
    )
    print(f"Saved results  : {out_path}")
    print("=" * 84)
    return existing


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Cubic-Spline pose stitching smoothness.")
    parser.add_argument("--config", type=Path, default=Path("configs/concept_map.json"))
    parser.add_argument("--phrases", type=Path, default=Path("configs/grammar_test_phrases.json"))
    parser.add_argument("--canonical-root", type=Path, default=Path("data/canonical_poses"))
    parser.add_argument("--out", type=Path, default=Path("results/smoothness_latency.json"))
    parser.add_argument("--transition-frames", type=int, default=6)
    parser.add_argument("--window", type=int, default=5)
    args = parser.parse_args()

    benchmark_smoothness(
        config_path=args.config,
        phrases_path=args.phrases,
        canonical_root=args.canonical_root,
        out_path=args.out,
        transition_frames=args.transition_frames,
        window=args.window,
    )


if __name__ == "__main__":
    main()

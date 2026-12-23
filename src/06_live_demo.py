"""Module 6: Real-Time 30+ FPS Split-Screen Bidirectional ASL <-> ISL Live Demo.

Features:
  - Split-screen 1280x540 OpenCV UI:
      * Left pane (640x540): Live webcam + MediaPipe Holistic overlay, active
        direction (`ASL -> ISL` / `ISL -> ASL`), wrist-velocity indicator, and
        recognized gloss buffer.
      * Right pane (640x540): Real-time 30+ FPS rendered 2D target skeleton
        playing the SVO<->SOV reordered, cubic-spline-stitched translation with
        gloss subtitles and live latency readout.
  - Dual capture reliability: automatic wrist-velocity motion-pause capture
    AND manual hotkeys (`SPACE` capture, `ENTER` translate, `TAB` toggle
    direction, `C` clear buffer, `Q` quit).
  - `--benchmark-headless`: Runs 100 end-to-end passes (MediaPipe extraction +
    RTX 4070 Bi-LSTM inference + grammar reordering + cubic-spline stitching +
    skeleton rendering) and logs latency (ms) & FPS to `results/smoothness_latency.json`.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np
import torch

# Ensure sibling imports work when invoked as `python src/06_live_demo.py`
SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from mediapipe_utils import DIM_HAND, DIM_UPPER_BODY, extract_frame


def _load_module(module_name: str, filename: str):
    spec = importlib.util.spec_from_file_location(module_name, SRC_DIR / filename)
    mod = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


train_mod = _load_module("train_bilstm", "03_train_bilstm.py")
grammar_mod = _load_module("grammar_reorder", "04_grammar_reorder.py")
stitcher_mod = _load_module("pose_stitcher", "05_pose_stitcher.py")

PoseBiLSTM = train_mod.PoseBiLSTM
append_temporal_velocity = train_mod.append_temporal_velocity
reorder_phrase = grammar_mod.reorder_phrase
stitch_poses_with_boundaries = stitcher_mod.stitch_poses_with_boundaries

# Connections for rendering the 15 extracted upper-body landmarks:
# Local indices map to MediaPipe Pose: [0:nose, 1:11 L_sh, 2:12 R_sh, 3:13 L_elb, 4:14 R_elb,
#   5:15 L_wri, 6:16 R_wri, 7:17 L_pky, 8:18 R_pky, 9:19 L_idx, 10:20 R_idx,
#   11:21 L_thm, 12:22 R_thm, 13:23 L_hip, 14:24 R_hip]
UPPER_BODY_EDGES = [
    (1, 2), (1, 3), (3, 5), (2, 4), (4, 6),
    (1, 13), (2, 14), (13, 14),
]

HAND_EDGES = list(mp.solutions.hands.HAND_CONNECTIONS)

# Local indices into the 28 FaceMesh NMM points:
# 0..4 right brow, 5..9 left brow, 10..11 left eye, 12..13 right eye, 14 nose, 15 chin, 16..27 lips
FACE_CONTOURS = [
    [0, 1, 2, 3, 4],
    [5, 6, 7, 8, 9],
    [10, 11],
    [12, 13],
    [16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 16],
]


def select_best_checkpoint(lang: str, metrics_path: Path = Path("results/recognition_metrics.json")) -> Path:
    """Select the highest Macro-F1 (tie-break Top-1) real checkpoint for `lang`."""
    default_ckpt = Path("checkpoints") / f"{lang}_full.pt"
    if not metrics_path.exists():
        return default_ckpt

    try:
        data = json.loads(metrics_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return default_ckpt

    best_entry = None
    best_score = (-1.0, -1.0)
    for key, entry in data.items():
        if entry.get("lang") != lang or entry.get("dummy", False):
            continue
        ckpt_p = Path(entry.get("checkpoint", ""))
        if not ckpt_p.exists():
            continue
        score = (float(entry.get("macro_f1", 0.0)), float(entry.get("top1_acc", 0.0)))
        if score > best_score:
            best_score = score
            best_entry = ckpt_p

    return best_entry if best_entry is not None else default_ckpt


class SignClassifier:
    """Wrapper around a trained PoseBiLSTM checkpoint (auto-handles full/hands & velocity)."""

    def __init__(self, ckpt_path: Path, device: torch.device) -> None:
        self.ckpt_path = ckpt_path
        self.device = device
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        self.lang: str = ckpt["lang"]
        self.mode: str = ckpt["mode"]
        self.input_dim: int = int(ckpt["input_dim"])
        self.use_velocity: bool = bool(ckpt.get("use_velocity", False))
        self.num_classes: int = int(ckpt["num_classes"])
        self.glosses: List[str] = list(ckpt["glosses"])

        self.model = PoseBiLSTM(input_dim=self.input_dim, num_classes=self.num_classes).to(device)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.eval()

    @torch.no_grad()
    def predict(self, seq_126: np.ndarray, seq_255: np.ndarray) -> Tuple[int, str, float]:
        seq = seq_255 if self.mode == "full" else seq_126
        if self.use_velocity:
            seq = append_temporal_velocity(seq)
        tensor = torch.from_numpy(seq.astype(np.float32, copy=False)).unsqueeze(0).to(self.device)
        logits = self.model(tensor)
        probs = torch.softmax(logits, dim=-1)[0]
        conf, idx = torch.max(probs, dim=0)
        cid = int(idx.item())
        return cid, self.glosses[cid], float(conf.item())


def _project_points(pts_xyz: np.ndarray, width: int, height: int, scale: float = 195.0) -> np.ndarray:
    """Map shoulder-centered normalized (x, y) into pixel coordinates on the right canvas."""
    cx = width * 0.5
    cy = height * 0.44
    px = cx + pts_xyz[:, 0] * scale
    py = cy + pts_xyz[:, 1] * scale
    return np.stack([px, py], axis=-1).astype(np.int32)


def render_skeleton_frame(
    vec_255: Optional[np.ndarray],
    width: int = 640,
    height: int = 540,
    header_text: str = "Target Skeleton Output",
    phrase_glosses: Optional[List[str]] = None,
    active_word_idx: int = -1,
    is_transition: bool = False,
    latency_ms: Optional[float] = None,
    fps_text: str = "",
) -> np.ndarray:
    """Render a 255D normalized pose vector as a clean 2D skeleton on a dark canvas."""
    canvas = np.full((height, width, 3), (20, 24, 34), dtype=np.uint8)

    # Top status bar
    cv2.rectangle(canvas, (0, 0), (width, 44), (30, 36, 50), -1)
    cv2.putText(canvas, header_text, (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (235, 240, 250), 2)
    if fps_text:
        cv2.putText(canvas, fps_text, (width - 135, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (120, 230, 170), 1)

    if vec_255 is not None and vec_255.shape[0] == 255:
        upper = vec_255[0:45].reshape(15, 3)
        l_hand = vec_255[45:108].reshape(21, 3)
        r_hand = vec_255[108:171].reshape(21, 3)
        face = vec_255[171:255].reshape(28, 3)

        # Upper body
        if np.any(upper != 0.0):
            u_px = _project_points(upper, width, height)
            for a, b in UPPER_BODY_EDGES:
                cv2.line(canvas, tuple(u_px[a]), tuple(u_px[b]), (210, 175, 75), 3, cv2.LINE_AA)
            for pt in u_px[:7]:
                cv2.circle(canvas, tuple(pt), 4, (240, 215, 120), -1, cv2.LINE_AA)

        # Face NMM contours
        if np.any(face != 0.0):
            f_px = _project_points(face, width, height)
            for contour in FACE_CONTOURS:
                for i in range(len(contour) - 1):
                    cv2.line(
                        canvas,
                        tuple(f_px[contour[i]]),
                        tuple(f_px[contour[i + 1]]),
                        (210, 190, 235),
                        1,
                        cv2.LINE_AA,
                    )
            for pt in f_px:
                cv2.circle(canvas, tuple(pt), 2, (230, 220, 250), -1, cv2.LINE_AA)

        # Left hand (emerald green)
        if np.any(l_hand != 0.0):
            lh_px = _project_points(l_hand, width, height)
            for a, b in HAND_EDGES:
                cv2.line(canvas, tuple(lh_px[a]), tuple(lh_px[b]), (90, 220, 130), 2, cv2.LINE_AA)
            for pt in lh_px:
                cv2.circle(canvas, tuple(pt), 3, (150, 255, 180), -1, cv2.LINE_AA)

        # Right hand (warm orange)
        if np.any(r_hand != 0.0):
            rh_px = _project_points(r_hand, width, height)
            for a, b in HAND_EDGES:
                cv2.line(canvas, tuple(rh_px[a]), tuple(rh_px[b]), (70, 165, 255), 2, cv2.LINE_AA)
            for pt in rh_px:
                cv2.circle(canvas, tuple(pt), 3, (130, 205, 255), -1, cv2.LINE_AA)
    else:
        cv2.putText(
            canvas,
            "Sign a phrase & press ENTER to translate",
            (115, height // 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (145, 155, 175),
            1,
        )

    if is_transition:
        cv2.rectangle(canvas, (width - 215, 52), (width - 12, 78), (55, 95, 145), -1)
        cv2.putText(canvas, "CUBIC-SPLINE BLEND", (width - 205, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (240, 248, 255), 1)

    # Bottom subtitle bar
    cv2.rectangle(canvas, (0, height - 76), (width, height), (28, 33, 46), -1)
    if phrase_glosses:
        x_cursor = 16
        for idx, g in enumerate(phrase_glosses):
            color = (90, 240, 170) if idx == active_word_idx else (215, 222, 235)
            thickness = 2 if idx == active_word_idx else 1
            cv2.putText(canvas, g, (x_cursor, height - 42), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, thickness)
            x_cursor += int(len(g) * 14 + 22)
    else:
        cv2.putText(canvas, "Translated Gloss: --", (16, height - 42), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (140, 150, 170), 1)

    if latency_ms is not None:
        cv2.putText(
            canvas,
            f"Translation E2E Latency: {latency_ms:.2f} ms (Reorder + Spline Stitch)",
            (16, height - 14),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (160, 180, 210),
            1,
        )
    return canvas


def _compute_wrist_velocity(buf_255: deque) -> float:
    """Compute mean Euclidean wrist displacement over the last 5 frames."""
    if len(buf_255) < 5:
        return 0.0
    recent = np.stack(list(buf_255)[-5:], axis=0)  # (5, 255)
    wrists = recent[:, 15:21].reshape(5, 2, 3)  # L_wrist, R_wrist
    diffs = np.linalg.norm(wrists[1:] - wrists[:-1], axis=-1)
    return float(np.mean(diffs))


def run_headless_benchmark(
    isl_ckpt: Path,
    asl_ckpt: Path,
    config_path: Path = Path("configs/concept_map.json"),
    out_path: Path = Path("results/smoothness_latency.json"),
    num_passes: int = 100,
) -> dict:
    """Run 100 real end-to-end passes (MediaPipe + RTX 4070 Bi-LSTM + Reorder + Stitch + Render)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"

    concepts = json.loads(config_path.read_text(encoding="utf-8"))
    by_gloss = {c["gloss"].upper(): (int(c["concept_id"]), c["gloss"].upper(), c["pos_tag"].upper()) for c in concepts}

    isl_clf = SignClassifier(isl_ckpt, device)
    asl_clf = SignClassifier(asl_ckpt, device)

    # Load real sample video frames so MediaPipe benchmarks on genuine human imagery
    sample_videos = sorted(Path("data/raw_isl").rglob("*.MOV"))[:1] or sorted(Path("data/raw_asl").rglob("*.mp4"))[:1]
    if not sample_videos:
        raise FileNotFoundError("No sample video found in data/raw_isl/ or data/raw_asl/ for headless benchmark.")
    cap = cv2.VideoCapture(str(sample_videos[0]))
    sample_frames = []
    while len(sample_frames) < 40:
        ok, frame = cap.read()
        if not ok:
            break
        sample_frames.append(cv2.resize(frame, (640, 360)))
    cap.release()
    assert sample_frames, "Failed to read sample video frames!"

    # Sample 4-word bilingual test phrase strictly from locked vocab
    sample_phrase_asl = [by_gloss[g] for g in ["WE", "PAINT", "RED", "HOUSE"]]

    mp_times, bilstm_times, grammar_times, stitch_times, render_times = [], [], [], [], []
    seq_126 = np.zeros((30, 126), dtype=np.float32)
    seq_255 = np.zeros((30, 255), dtype=np.float32)

    with mp.solutions.holistic.Holistic(
        static_image_mode=False,
        model_complexity=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ) as holistic:
        # Warmup (10 frames + CUDA kernel warmup)
        for i in range(10):
            v126, v255, _, _ = extract_frame(sample_frames[i % len(sample_frames)], holistic)
            seq_126[i % 30] = v126
            seq_255[i % 30] = v255
        _ = asl_clf.predict(seq_126, seq_255)
        _ = isl_clf.predict(seq_126, seq_255)
        if device.type == "cuda":
            torch.cuda.synchronize(device)

        for i in range(num_passes):
            frame = sample_frames[i % len(sample_frames)]

            t0 = time.perf_counter()
            v126, v255, _, _ = extract_frame(frame, holistic)
            t1 = time.perf_counter()
            mp_times.append((t1 - t0) * 1000.0)

            seq_126[i % 30] = v126
            seq_255[i % 30] = v255

            clf = asl_clf if (i % 2 == 0) else isl_clf
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t2 = time.perf_counter()
            _ = clf.predict(seq_126, seq_255)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t3 = time.perf_counter()
            bilstm_times.append((t3 - t2) * 1000.0)

            direction = "asl_to_isl" if (i % 2 == 0) else "isl_to_asl"
            target_lang = "isl" if direction == "asl_to_isl" else "asl"
            t4 = time.perf_counter()
            reordered = reorder_phrase(sample_phrase_asl, direction=direction)
            t5 = time.perf_counter()
            grammar_times.append((t5 - t4) * 1000.0)

            cids = [tok[0] for tok in reordered]
            t6 = time.perf_counter()
            stitched, _ = stitch_poses_with_boundaries(cids, target_lang=target_lang, transition_frames=6)
            t7 = time.perf_counter()
            stitch_times.append((t7 - t6) * 1000.0)

            t8 = time.perf_counter()
            _ = render_skeleton_frame(
                stitched[i % len(stitched)],
                phrase_glosses=[tok[1] for tok in reordered],
                active_word_idx=0,
            )
            t9 = time.perf_counter()
            render_times.append((t9 - t8) * 1000.0)

    mp_ms = float(np.mean(mp_times))
    bilstm_ms = float(np.mean(bilstm_times))
    grammar_ms = float(np.mean(grammar_times))
    stitch_ms = float(np.mean(stitch_times))
    render_ms = float(np.mean(render_times))

    # Per-frame live loop latency (MediaPipe extraction + skeleton render)
    per_frame_ms = mp_ms + render_ms
    live_fps = 1000.0 / max(per_frame_ms, 1e-6)
    # Full phrase-trigger end-to-end latency (Bi-LSTM + Grammar Reorder + Cubic-Spline Stitch + Render)
    phrase_trigger_e2e_ms = bilstm_ms + grammar_ms + stitch_ms + render_ms
    # Worst-case single-pass full stack latency (including one MediaPipe frame)
    total_e2e_ms = mp_ms + bilstm_ms + grammar_ms + stitch_ms + render_ms

    latency_payload = {
        "num_passes": num_passes,
        "device": str(device),
        "gpu_name": gpu_name,
        "isl_checkpoint": str(isl_ckpt).replace("\\", "/"),
        "asl_checkpoint": str(asl_ckpt).replace("\\", "/"),
        "mediapipe_frame_ms": round(mp_ms, 3),
        "bilstm_inference_ms": round(bilstm_ms, 3),
        "grammar_reorder_ms": round(grammar_ms, 4),
        "pose_stitch_ms": round(stitch_ms, 3),
        "skeleton_render_ms": round(render_ms, 3),
        "phrase_trigger_e2e_ms": round(phrase_trigger_e2e_ms, 3),
        "total_e2e_ms": round(total_e2e_ms, 3),
        "per_frame_loop_ms": round(per_frame_ms, 3),
        "live_fps": round(live_fps, 2),
        "playback_render_fps": round(1000.0 / max(render_ms, 1e-6), 1),
    }

    existing = {}
    if out_path.exists():
        try:
            existing = json.loads(out_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            existing = {}
    existing["latency"] = latency_payload
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(existing, indent=2) + "\n", encoding="utf-8")

    print("\n" + "=" * 78)
    print(f"HEADLESS END-TO-END LATENCY BENCHMARK ({num_passes} Passes on {gpu_name})")
    print("-" * 78)
    print(f"  ISL Checkpoint          : {isl_ckpt} (mode={isl_clf.mode}, vel={isl_clf.use_velocity})")
    print(f"  ASL Checkpoint          : {asl_ckpt} (mode={asl_clf.mode}, vel={asl_clf.use_velocity})")
    print(f"  MediaPipe Holistic/frame: {mp_ms:7.3f} ms")
    print(f"  PoseBiLSTM Inference    : {bilstm_ms:7.3f} ms")
    print(f"  SVO<->SOV Grammar       : {grammar_ms:7.4f} ms")
    print(f"  Cubic-Spline Stitching  : {stitch_ms:7.3f} ms")
    print(f"  2D Skeleton Render/frame: {render_ms:7.3f} ms ({latency_payload['playback_render_fps']:.1f} FPS)")
    print("-" * 78)
    print(f"  Phrase Translation E2E  : {phrase_trigger_e2e_ms:7.3f} ms (Bi-LSTM + Reorder + Stitch + Render)")
    print(f"  Full Single-Pass E2E    : {total_e2e_ms:7.3f} ms (incl. MediaPipe frame)")
    print(f"  Live Webcam Loop FPS    : {live_fps:7.2f} FPS")
    print(f"  Saved to                : {out_path}")
    print("=" * 78)
    return existing


def run_live_webcam(
    isl_ckpt: Path,
    asl_ckpt: Path,
    config_path: Path = Path("configs/concept_map.json"),
    camera_index: int = 0,
    conf_threshold: float = 0.65,
) -> None:
    """Launch interactive 1280x540 split-screen live bidirectional webcam translator."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    concepts = json.loads(config_path.read_text(encoding="utf-8"))
    id_to_pos = {int(c["concept_id"]): c["pos_tag"].upper() for c in concepts}

    isl_clf = SignClassifier(isl_ckpt, device)
    asl_clf = SignClassifier(asl_ckpt, device)

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open webcam index {camera_index}.")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    direction = "asl_to_isl"  # TAB toggles between asl_to_isl and isl_to_asl
    buf_126: deque = deque(maxlen=30)
    buf_255: deque = deque(maxlen=30)

    phrase_tokens: List[Tuple[int, str, str]] = []
    phrase_confs: List[float] = []
    last_capture_time = 0.0
    in_motion = False
    still_frames = 0
    v_start = 0.045
    v_stop = 0.018

    # Playback state for right pane
    playback_seq: Optional[np.ndarray] = None
    playback_spans: List[Tuple[int, int]] = []
    playback_glosses: List[str] = []
    playback_idx = 0
    last_e2e_ms: Optional[float] = None

    mp_drawing = mp.solutions.drawing_utils
    mp_holistic = mp.solutions.holistic
    fps_window: deque = deque(maxlen=20)

    def trigger_capture() -> None:
        nonlocal last_capture_time
        if len(buf_255) < 30:
            return
        s126 = np.stack(list(buf_126), axis=0)
        s255 = np.stack(list(buf_255), axis=0)
        clf = asl_clf if direction == "asl_to_isl" else isl_clf
        cid, gloss, conf = clf.predict(s126, s255)
        if conf >= conf_threshold:
            phrase_tokens.append((cid, gloss, id_to_pos[cid]))
            phrase_confs.append(conf)
            last_capture_time = time.perf_counter()

    def trigger_translate() -> None:
        nonlocal playback_seq, playback_spans, playback_glosses, playback_idx, last_e2e_ms
        if not phrase_tokens:
            return
        t0 = time.perf_counter()
        reordered = reorder_phrase(phrase_tokens, direction=direction)
        target_lang = "isl" if direction == "asl_to_isl" else "asl"
        cids = [tok[0] for tok in reordered]
        seq, spans = stitch_poses_with_boundaries(cids, target_lang=target_lang, transition_frames=6)
        last_e2e_ms = (time.perf_counter() - t0) * 1000.0
        playback_seq = seq
        playback_spans = spans
        playback_glosses = [tok[1] for tok in reordered]
        playback_idx = 0

    with mp_holistic.Holistic(
        static_image_mode=False,
        model_complexity=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ) as holistic:
        while True:
            t_loop = time.perf_counter()
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)

            v126, v255, left_ok, right_ok = extract_frame(frame, holistic)
            buf_126.append(v126)
            buf_255.append(v255)

            vel = _compute_wrist_velocity(buf_255)
            if vel > v_start and (left_ok or right_ok):
                in_motion = True
                still_frames = 0
            elif in_motion:
                if vel < v_stop:
                    still_frames += 1
                    if still_frames >= 8:
                        trigger_capture()
                        in_motion = False
                        still_frames = 0
                else:
                    still_frames = 0

            # Auto-translate after 1.5s pause if >=1 sign buffered
            if phrase_tokens and not in_motion and (time.perf_counter() - last_capture_time) > 1.5 and playback_seq is None:
                trigger_translate()

            # Build left pane (640x540)
            left = cv2.resize(frame, (640, 540))
            cv2.rectangle(left, (0, 0), (640, 44), (25, 30, 42), -1)
            mode_str = "MODE: ASL -> ISL (SVO -> SOV)" if direction == "asl_to_isl" else "MODE: ISL -> ASL (SOV -> SVO)"
            cv2.putText(left, mode_str, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (110, 235, 195), 2)

            state_str = "SIGNING" if in_motion else ("READY" if len(buf_255) == 30 else f"WARMUP {len(buf_255)}/30")
            cv2.putText(left, f"State: {state_str} | Vel: {vel:.3f}", (12, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (235, 240, 250), 1)

            cv2.rectangle(left, (0, 464), (640, 540), (25, 30, 42), -1)
            buf_text = " ".join(f"{t[1]}({c:.2f})" for t, c in zip(phrase_tokens, phrase_confs)) or "(empty)"
            cv2.putText(left, f"Buffer: {buf_text[:52]}", (12, 494), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 230, 140), 1)
            cv2.putText(
                left,
                "[TAB] Switch  [SPACE] Capture  [ENTER] Translate  [C] Clear  [Q] Quit",
                (12, 524),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.44,
                (170, 185, 205),
                1,
            )

            # Build right pane (640x540)
            fps_window.append(time.perf_counter() - t_loop)
            avg_fps = 1.0 / max(float(np.mean(fps_window)), 1e-6)
            target_label = "Target: ISL Skeleton" if direction == "asl_to_isl" else "Target: ASL Skeleton"

            cur_vec = None
            active_w = -1
            is_trans = False
            if playback_seq is not None and len(playback_seq) > 0:
                cur_vec = playback_seq[playback_idx]
                is_trans = any(s <= playback_idx < e for s, e in playback_spans)
                # Map frame index to active word index (each sign is 30f + 6f spline gap)
                active_w = min(len(playback_glosses) - 1, playback_idx // 36)
                playback_idx = (playback_idx + 1) % len(playback_seq)

            right = render_skeleton_frame(
                vec_255=cur_vec,
                width=640,
                height=540,
                header_text=target_label,
                phrase_glosses=playback_glosses,
                active_word_idx=active_w,
                is_transition=is_trans,
                latency_ms=last_e2e_ms,
                fps_text=f"{avg_fps:5.1f} FPS",
            )

            combined = np.concatenate([left, right], axis=1)  # 1280 x 540
            cv2.imshow("Bilateral ASL <-> ISL Live Translator (1280x540)", combined)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            elif key == 9:  # TAB
                direction = "isl_to_asl" if direction == "asl_to_isl" else "asl_to_isl"
                phrase_tokens.clear()
                phrase_confs.clear()
                playback_seq = None
                playback_glosses = []
            elif key == 32:  # SPACE
                trigger_capture()
            elif key in (13, 10):  # ENTER
                trigger_translate()
            elif key in (ord("c"), ord("C")):
                phrase_tokens.clear()
                phrase_confs.clear()
                playback_seq = None
                playback_glosses = []
                last_e2e_ms = None

    cap.release()
    cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description="Real-time split-screen ASL <-> ISL live translator.")
    parser.add_argument("--isl-ckpt", type=Path, default=None)
    parser.add_argument("--asl-ckpt", type=Path, default=None)
    parser.add_argument("--config", type=Path, default=Path("configs/concept_map.json"))
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--conf-threshold", type=float, default=0.65)
    parser.add_argument(
        "--benchmark-headless",
        action="store_true",
        help="Run 100 simulated end-to-end passes without opening a webcam window.",
    )
    parser.add_argument("--passes", type=int, default=100)
    args = parser.parse_args()

    isl_ckpt = args.isl_ckpt or select_best_checkpoint("isl")
    asl_ckpt = args.asl_ckpt or select_best_checkpoint("asl")

    if args.benchmark_headless:
        run_headless_benchmark(
            isl_ckpt=isl_ckpt,
            asl_ckpt=asl_ckpt,
            config_path=args.config,
            num_passes=args.passes,
        )
    else:
        run_live_webcam(
            isl_ckpt=isl_ckpt,
            asl_ckpt=asl_ckpt,
            config_path=args.config,
            camera_index=args.camera,
            conf_threshold=args.conf_threshold,
        )


if __name__ == "__main__":
    main()

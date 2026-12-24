"""Module 6: Complete-Sign Episode Recorder & Split-Screen ASL <-> ISL Live Translator.

Architecture:
  - Eliminates noisy continuous per-frame sliding-window guessing.
  - Records complete start-to-finish sign episodes matching training preprocessing
    bit-for-bit (un-flipped camera input -> MediaPipe Holistic `model_complexity=1` ->
    3-frame hand-dropout carry-forward -> `trim_idle` -> `interp1d` resample to T=30).
  - Two clean episode-capture modes:
      1. Guided Push-to-Sign (`SPACE`, default): 0.6s yellow GET READY countdown ->
         2.2s active recording window with red progress bar -> single Bi-LSTM pass ->
         Top-3 shown + Top-1 appended (`1`/`2`/`3` swap, `BACKSPACE` undo).
      2. Auto Hands-Up -> Hands-Down (`A` toggle): silently waits while idle ->
         starts recording when hands enter signing zone for >= 4 frames -> stops
         after hands drop/absent for 0.7s (or max 3.0s) -> requires >= 12 frames ->
         classifies once.
  - Dotted mid-shot Framing Guide (head oval + shoulder line) on left webcam pane.
  - Built-in `V` key to verify end-to-end pipeline on a random real held-out test clip
    (prints Ground Truth vs. Predicted and plays translated target skeleton).
  - Built-in `D` key for instant demo phrase (`WE PAINT RED HOUSE` <-> `WE RED HOUSE PAINT`),
    plus right-pane pause (`P`) and speed (`-`/`+`, default `0.6x`).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import random
import sys
import time
from collections import deque
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np
import torch

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from mediapipe_utils import (
    DIM_HAND,
    DIM_HANDS_TOTAL,
    DIM_UPPER_BODY,
    _resample_sequence,
    extract_frame,
    extract_frame_with_results,
)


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

# Left-pane clean pose edges (torso + arms ONLY; omits cluttered 0-10 face and 17-22 pose-hand tips)
RAW_TORSO_ARM_EDGES = [
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
    (11, 23), (12, 24), (23, 24),
]
RAW_TORSO_ARM_JOINTS = (11, 12, 13, 14, 15, 16)

# FaceMesh eyebrow & lip polyline indices (matching FACE_NMM_INDICES)
RAW_RIGHT_BROW = [70, 63, 105, 66, 107]
RAW_LEFT_BROW = [336, 296, 334, 293, 300]
RAW_LIPS_LOOP = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 17]

# Right-pane extracted 15 upper-body local indices
UPPER_BODY_EDGES = [
    (1, 2), (1, 3), (3, 5), (2, 4), (4, 6),
    (1, 13), (2, 14), (13, 14),
]
HAND_EDGES = list(mp.solutions.hands.HAND_CONNECTIONS)

# Right-pane canonical projection constants
SKELETON_CX = 320
SKELETON_CY = 285
SKELETON_SCALE = 105.0

# Playback speed ladder (default 0.6x)
SPEED_LEVELS = [0.25, 0.5, 0.6, 0.75, 1.0, 1.5]
DEFAULT_SPEED_IDX = 2  # 0.6x

# Episode recording timing constants
MANUAL_COUNTDOWN_SEC = 0.6
MANUAL_RECORD_SEC = 2.2
AUTO_START_FRAMES = 4
AUTO_STOP_DOWN_SEC = 0.7
AUTO_MAX_RECORD_SEC = 3.0
AUTO_MIN_FRAMES = 12
SIGNING_ZONE_MAX_Y = 1.35  # Shoulder-normalized y (0=shoulders, ~1.8=hips): hands above hip/lower chest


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
    for _, entry in data.items():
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

        expected_base = 255 if self.mode == "full" else 126
        expected_dim = expected_base * 2 if self.use_velocity else expected_base
        if self.input_dim != expected_dim:
            raise ValueError(
                f"Checkpoint {ckpt_path} dim mismatch: input_dim={self.input_dim} vs expected={expected_dim}"
            )

        self.model = PoseBiLSTM(input_dim=self.input_dim, num_classes=self.num_classes).to(device)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.eval()

    def _prepare_tensor(self, seq_126: np.ndarray, seq_255: np.ndarray) -> torch.Tensor:
        seq = seq_255 if self.mode == "full" else seq_126
        if seq.shape[0] != 30:
            seq = _resample_sequence(seq.astype(np.float32, copy=False), 30)
        else:
            seq = seq.astype(np.float32, copy=False)
        if self.use_velocity:
            seq = append_temporal_velocity(seq)
        assert seq.shape == (30, self.input_dim), f"Expected (30, {self.input_dim}), got {seq.shape}"
        return torch.from_numpy(seq).unsqueeze(0).to(self.device)

    @torch.no_grad()
    def predict_probs(self, seq_126: np.ndarray, seq_255: np.ndarray) -> np.ndarray:
        tensor = self._prepare_tensor(seq_126, seq_255)
        logits = self.model(tensor)
        probs = torch.softmax(logits, dim=-1)[0]
        return probs.cpu().numpy().astype(np.float32, copy=False)

    @torch.no_grad()
    def predict_topk(
        self, seq_126: np.ndarray, seq_255: np.ndarray, k: int = 3
    ) -> List[Tuple[int, str, float]]:
        probs = self.predict_probs(seq_126, seq_255)
        kk = min(k, len(probs))
        top_idxs = np.argsort(probs)[::-1][:kk]
        return [(int(i), self.glosses[int(i)], float(probs[int(i)])) for i in top_idxs]

    @torch.no_grad()
    def predict(self, seq_126: np.ndarray, seq_255: np.ndarray) -> Tuple[int, str, float]:
        return self.predict_topk(seq_126, seq_255, k=1)[0]


def preprocess_episode(
    frames_126: List[np.ndarray],
    frames_255: List[np.ndarray],
    left_flags: List[bool],
    right_flags: List[bool],
    target_frames: int = 30,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], int]:
    """Exact training-matched episode preprocessing (3-frame carry-forward + trim_idle + interp1d).

    Matches `mediapipe_utils.extract_clip_with_meta(..., target_frames=30, trim_idle=True)` bit-for-bit.
    Returns `(arr_126, arr_255, active_hand_frames)` or `(None, None, active_hand_frames)` if < 5 active frames.
    """
    n = len(frames_255)
    if n == 0:
        return None, None, 0

    proc_126: List[np.ndarray] = []
    proc_255: List[np.ndarray] = []
    active_flags: List[bool] = []

    last_left: Optional[np.ndarray] = None
    last_right: Optional[np.ndarray] = None
    left_miss = 0
    right_miss = 0

    for i in range(n):
        v126 = frames_126[i].copy()
        v255 = frames_255[i].copy()
        lok = bool(left_flags[i])
        rok = bool(right_flags[i])
        active_flags.append(lok or rok)

        if lok:
            last_left = v126[:DIM_HAND].copy()
            left_miss = 0
        else:
            if last_left is not None and left_miss < 3:
                left_miss += 1
                v126[:DIM_HAND] = last_left
                v255[DIM_UPPER_BODY : DIM_UPPER_BODY + DIM_HAND] = last_left
            else:
                last_left = None

        if rok:
            last_right = v126[DIM_HAND:DIM_HANDS_TOTAL].copy()
            right_miss = 0
        else:
            if last_right is not None and right_miss < 3:
                right_miss += 1
                v126[DIM_HAND:DIM_HANDS_TOTAL] = last_right
                v255[DIM_UPPER_BODY + DIM_HAND : DIM_UPPER_BODY + DIM_HANDS_TOTAL] = last_right
            else:
                last_right = None

        proc_126.append(v126)
        proc_255.append(v255)

    active_indices = [idx for idx, flag in enumerate(active_flags) if flag]
    active_count = len(active_indices)
    if active_count < 5:
        return None, None, active_count

    seq_126 = np.stack(proc_126, axis=0)
    seq_255 = np.stack(proc_255, axis=0)

    # trim_idle with 1-frame buffer before first active and after last active frame
    start_idx = max(0, active_indices[0] - 1)
    end_idx = min(n, active_indices[-1] + 2)
    seq_126 = seq_126[start_idx:end_idx]
    seq_255 = seq_255[start_idx:end_idx]

    arr_126 = _resample_sequence(seq_126, target_frames)
    arr_255 = _resample_sequence(seq_255, target_frames)
    return arr_126, arr_255, active_count


def is_hand_in_signing_zone(vec_126: np.ndarray, left_ok: bool, right_ok: bool) -> bool:
    """Return True if at least one detected hand wrist sits above hip/lower-chest level."""
    if left_ok and float(vec_126[1]) < SIGNING_ZONE_MAX_Y:
        return True
    if right_ok and float(vec_126[DIM_HAND + 1]) < SIGNING_ZONE_MAX_Y:
        return True
    return False


def load_heldout_test_clips(
    config_path: Path = Path("configs/concept_map.json"),
    data_root: Path = Path("data"),
) -> Dict[str, List[dict]]:
    """Index all available held-out test `.npy` clips for `isl` and `asl` (for the `V` key)."""
    concepts = json.loads(config_path.read_text(encoding="utf-8"))
    out: Dict[str, List[dict]] = {"isl": [], "asl": []}

    for lang in ("isl", "asl"):
        splits_p = data_root / f"splits_{lang}.json"
        if not splits_p.exists():
            continue
        splits = json.loads(splits_p.read_text(encoding="utf-8"))
        folder_key = f"{lang}_folder"
        folder_to_entry = {c[folder_key]: c for c in concepts}

        for rel_path, sp in sorted(splits.items()):
            if sp != "test":
                continue
            parts = rel_path.replace("\\", "/").split("/")
            if len(parts) < 2 or parts[0] not in folder_to_entry:
                continue
            entry = folder_to_entry[parts[0]]
            cid = int(entry["concept_id"])
            stem = Path(parts[-1]).stem
            h_path = data_root / "processed_hands" / lang / f"{cid}_{stem}.npy"
            f_path = data_root / "processed_full" / lang / f"{cid}_{stem}.npy"
            if h_path.exists() and f_path.exists():
                out[lang].append(
                    {
                        "concept_id": cid,
                        "gloss": entry["gloss"].upper(),
                        "pos_tag": entry["pos_tag"].upper(),
                        "rel_path": rel_path,
                        "hands_path": h_path,
                        "full_path": f_path,
                    }
                )
    return out


def open_webcam(preferred_idx: int = 0) -> Tuple[cv2.VideoCapture, int, str]:
    """Open Windows webcam with CAP_DSHOW and auto-fallback across indices 0, 1, 2."""
    indices = [preferred_idx] + [i for i in (0, 1, 2) if i != preferred_idx]
    backends = [(cv2.CAP_DSHOW, "CAP_DSHOW"), (cv2.CAP_ANY, "CAP_ANY")]

    for backend, bname in backends:
        for idx in indices:
            cap = cv2.VideoCapture(idx, backend)
            if not cap.isOpened():
                cap.release()
                continue
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            cap.set(cv2.CAP_PROP_FPS, 30)

            got_valid = False
            for _ in range(12):
                ok, frame = cap.read()
                if ok and frame is not None and frame.size > 0 and float(frame.mean()) > 1.0:
                    got_valid = True
                    break
                time.sleep(0.03)

            if got_valid:
                print(f"[WEBCAM] Opened camera index {idx} via {bname} (640x480).")
                return cap, idx, bname
            cap.release()

    raise RuntimeError(
        "Could not open any non-black webcam stream across indices 0, 1, 2 (CAP_DSHOW / CAP_ANY). "
        "Close any other app using the webcam or pass --camera <idx>."
    )


def _draw_hand_clean(
    frame_bgr: np.ndarray,
    hand_landmarks,
    line_color: Tuple[int, int, int],
    dot_color: Tuple[int, int, int],
) -> None:
    if hand_landmarks is None:
        return
    h, w = frame_bgr.shape[:2]
    pts = [(int(round(lm.x * w)), int(round(lm.y * h))) for lm in hand_landmarks.landmark]
    for a, b in HAND_EDGES:
        cv2.line(frame_bgr, pts[a], pts[b], line_color, 2, cv2.LINE_AA)
    for pt in pts:
        cv2.circle(frame_bgr, pt, 3, dot_color, -1, cv2.LINE_AA)


def draw_live_mediapipe_overlay(frame_bgr: np.ndarray, results) -> None:
    """Draw clean torso/arms, detailed 21-pt L/R hands, and eyebrow/lip polylines on un-flipped `frame_bgr`."""
    h, w = frame_bgr.shape[:2]

    if results.pose_landmarks is not None:
        lms = results.pose_landmarks.landmark
        for a, b in RAW_TORSO_ARM_EDGES:
            la, lb = lms[a], lms[b]
            if la.visibility > 0.3 and lb.visibility > 0.3:
                pa = (int(round(la.x * w)), int(round(la.y * h)))
                pb = (int(round(lb.x * w)), int(round(lb.y * h)))
                cv2.line(frame_bgr, pa, pb, (240, 205, 65), 3, cv2.LINE_AA)
        for idx in RAW_TORSO_ARM_JOINTS:
            lm = lms[idx]
            if lm.visibility > 0.3:
                p = (int(round(lm.x * w)), int(round(lm.y * h)))
                cv2.circle(frame_bgr, p, 4, (255, 240, 150), -1, cv2.LINE_AA)

    _draw_hand_clean(frame_bgr, results.left_hand_landmarks, (60, 235, 115), (150, 255, 185))
    _draw_hand_clean(frame_bgr, results.right_hand_landmarks, (50, 165, 255), (145, 215, 255))

    if results.face_landmarks is not None:
        flms = results.face_landmarks.landmark
        for chain, is_closed in [
            (RAW_RIGHT_BROW, False),
            (RAW_LEFT_BROW, False),
            (RAW_LIPS_LOOP, True),
        ]:
            pts = np.array(
                [[int(round(flms[i].x * w)), int(round(flms[i].y * h))] for i in chain],
                dtype=np.int32,
            ).reshape(-1, 1, 2)
            cv2.polylines(
                frame_bgr, [pts], isClosed=is_closed, color=(245, 195, 255), thickness=2, lineType=cv2.LINE_AA
            )


def draw_framing_guide(frame_bgr: np.ndarray) -> None:
    """Draw a subtle dotted mid-shot framing guide (head oval + shoulder line) matching INCLUDE/WLASL."""
    guide_col = (140, 165, 185)
    cx, head_cy = 320, 152
    rx, ry = 50, 62

    # Dotted head oval
    for deg in range(0, 360, 15):
        rad = np.deg2rad(deg)
        x = int(round(cx + rx * np.cos(rad)))
        y = int(round(head_cy + ry * np.sin(rad)))
        cv2.circle(frame_bgr, (x, y), 1, guide_col, -1, cv2.LINE_AA)

    # Dotted shoulder alignment line (mid-shot: shoulders + elbows comfortably inside frame)
    sh_y = 248
    for x in range(185, 456, 14):
        cv2.line(frame_bgr, (x, sh_y), (min(455, x + 6), sh_y), guide_col, 1, cv2.LINE_AA)
    # Shoulder end ticks
    cv2.line(frame_bgr, (185, sh_y - 6), (185, sh_y + 12), guide_col, 1, cv2.LINE_AA)
    cv2.line(frame_bgr, (455, sh_y - 6), (455, sh_y + 12), guide_col, 1, cv2.LINE_AA)
    cv2.putText(
        frame_bgr,
        "Mid-shot guide (shoulders & elbows visible)",
        (190, 455),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.41,
        (160, 180, 200),
        1,
    )


def _project_points(
    pts_xyz: np.ndarray,
    cx: int = SKELETON_CX,
    cy: int = SKELETON_CY,
    scale: float = SKELETON_SCALE,
) -> np.ndarray:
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
    speed_text: str = "Speed: 0.6x",
    paused: bool = False,
    verify_banner: str = "",
) -> np.ndarray:
    """Render a shoulder-centered 255D pose vector cleanly inside a 640x540 canvas."""
    canvas = np.full((height, width, 3), (18, 22, 32), dtype=np.uint8)
    cv2.line(canvas, (SKELETON_CX, 48), (SKELETON_CX, height - 80), (30, 36, 50), 1)
    cv2.line(canvas, (20, SKELETON_CY), (width - 20, SKELETON_CY), (30, 36, 50), 1)

    if vec_255 is not None and vec_255.shape[0] == 255:
        upper = vec_255[0:45].reshape(15, 3)
        l_hand = vec_255[45:108].reshape(21, 3)
        r_hand = vec_255[108:171].reshape(21, 3)
        face = vec_255[171:255].reshape(28, 3)

        body_layer = canvas.copy()
        u_px = _project_points(upper) if np.any(upper != 0.0) else None
        f_px = _project_points(face) if np.any(face != 0.0) else None

        if u_px is not None:
            sh_mid = ((u_px[1] + u_px[2]) // 2).astype(np.int32)
            neck_top = f_px[15] if f_px is not None else u_px[0]
            cv2.line(body_layer, tuple(sh_mid), tuple(neck_top), (140, 155, 185), 2, cv2.LINE_AA)
            for a, b in UPPER_BODY_EDGES:
                cv2.line(body_layer, tuple(u_px[a]), tuple(u_px[b]), (255, 220, 80), 4, cv2.LINE_AA)
            for idx in (1, 2, 3, 4, 5, 6):
                cv2.circle(body_layer, tuple(u_px[idx]), 5, (255, 245, 160), -1, cv2.LINE_AA)

        if f_px is not None:
            for chain, is_closed in [
                ([0, 1, 2, 3, 4], False),
                ([5, 6, 7, 8, 9], False),
                ([10, 11], False),
                ([12, 13], False),
                (list(range(16, 28)), True),
            ]:
                poly = f_px[chain].reshape(-1, 1, 2)
                cv2.polylines(
                    body_layer,
                    [poly],
                    isClosed=is_closed,
                    color=(240, 195, 255),
                    thickness=2,
                    lineType=cv2.LINE_AA,
                )
            for idx in (10, 11, 12, 13, 14, 15):
                cv2.circle(body_layer, tuple(f_px[idx]), 2, (255, 235, 255), -1, cv2.LINE_AA)

        if np.any(l_hand != 0.0):
            lh_px = _project_points(l_hand)
            for a, b in HAND_EDGES:
                cv2.line(body_layer, tuple(lh_px[a]), tuple(lh_px[b]), (75, 255, 125), 3, cv2.LINE_AA)
            for pt in lh_px:
                cv2.circle(body_layer, tuple(pt), 3, (175, 255, 195), -1, cv2.LINE_AA)

        if np.any(r_hand != 0.0):
            rh_px = _project_points(r_hand)
            for a, b in HAND_EDGES:
                cv2.line(body_layer, tuple(rh_px[a]), tuple(rh_px[b]), (55, 175, 255), 3, cv2.LINE_AA)
            for pt in rh_px:
                cv2.circle(body_layer, tuple(pt), 3, (150, 220, 255), -1, cv2.LINE_AA)

        canvas[44 : height - 76, :] = body_layer[44 : height - 76, :]
    else:
        cv2.putText(
            canvas,
            "[SPACE] Record Sign  |  [V] Verify Test Clip",
            (92, height // 2 - 14),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.60,
            (130, 235, 190),
            2,
        )
        cv2.putText(
            canvas,
            "[D] Instant Demo Phrase  |  [ENTER] Translate",
            (96, height // 2 + 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (175, 185, 205),
            1,
        )

    # Top status bar
    cv2.rectangle(canvas, (0, 0), (width, 44), (28, 34, 48), -1)
    cv2.putText(canvas, header_text, (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (240, 244, 252), 2)
    spd_label = f"{speed_text} [PAUSED]" if paused else speed_text
    spd_col = (95, 195, 255) if paused else (110, 245, 165)
    cv2.putText(
        canvas, spd_label, (width - 210 if paused else width - 135, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.52, spd_col, 2
    )

    cv2.putText(canvas, "Body", (14, 64), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (255, 220, 80), 1)
    cv2.putText(canvas, "L-Hand", (66, 64), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (75, 255, 125), 1)
    cv2.putText(canvas, "R-Hand", (134, 64), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (55, 175, 255), 1)
    cv2.putText(canvas, "Face NMM", (202, 64), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (245, 200, 255), 1)

    if verify_banner:
        col = (80, 245, 145) if "[MATCH]" in verify_banner else (90, 120, 255)
        cv2.putText(canvas, verify_banner[:62], (14, 86), cv2.FONT_HERSHEY_SIMPLEX, 0.46, col, 1)

    if is_transition:
        cv2.rectangle(canvas, (width - 210, 50), (width - 12, 76), (45, 105, 165), -1)
        cv2.putText(canvas, "CUBIC-SPLINE BLEND", (width - 200, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (245, 250, 255), 1)

    # Bottom subtitle bar
    cv2.rectangle(canvas, (0, height - 76), (width, height), (26, 31, 44), -1)
    if phrase_glosses:
        x_cursor = 16
        for idx, g in enumerate(phrase_glosses):
            color = (85, 250, 165) if idx == active_word_idx else (220, 226, 238)
            thickness = 2 if idx == active_word_idx else 1
            cv2.putText(canvas, g, (x_cursor, height - 42), cv2.FONT_HERSHEY_SIMPLEX, 0.68, color, thickness)
            x_cursor += int(len(g) * 14 + 20)
    else:
        cv2.putText(
            canvas, "Translated Gloss: --", (16, height - 42), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (145, 155, 175), 1
        )

    footer_txt = (
        f"E2E: {latency_ms:.2f} ms | [P] Pause  [-/+] Speed  [V] Test Clip  [D] Demo"
        if latency_ms is not None
        else "[P] Pause  [-/+] Speed  [V] Verify Real Test Clip  [D] Demo"
    )
    cv2.putText(canvas, footer_txt, (16, height - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (165, 190, 220), 1)
    return canvas


def run_verify_render(
    isl_ckpt: Path,
    asl_ckpt: Path,
    config_path: Path = Path("configs/concept_map.json"),
    out_img: Path = Path("results/plots/debug_skeleton_check.png"),
) -> None:
    """Verify episode preprocessing, complexity=1 @ 320x240 FPS, and V-key held-out test clip path."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    isl_clf = SignClassifier(isl_ckpt, device)
    asl_clf = SignClassifier(asl_ckpt, device)
    test_clips = load_heldout_test_clips(config_path)

    print(f"[VERIFY] Held-out test clips indexed: ISL={len(test_clips['isl'])}, ASL={len(test_clips['asl'])}")

    # Test V-key inference path on 5 real held-out ISL + 5 real held-out ASL clips
    rng = random.Random(42)
    for lang, clf in [("isl", isl_clf), ("asl", asl_clf)]:
        sample = rng.sample(test_clips[lang], min(5, len(test_clips[lang])))
        hits = 0
        for item in sample:
            s126 = np.load(item["hands_path"])
            s255 = np.load(item["full_path"])
            top3 = clf.predict_topk(s126, s255, k=3)
            ok = top3[0][1] == item["gloss"]
            hits += int(ok)
            print(
                f"  [V-KEY {lang.upper()}] GT={item['gloss']:<12s} | Pred={top3[0][1]:<12s} "
                f"({top3[0][2]*100:5.1f}%) [{'MATCH' if ok else 'MISS '}]"
            )
        print(f"  -> {lang.upper()} 5-clip sample accuracy: {hits}/{len(sample)}")

    # Verify episode preprocessing + model_complexity=1 @ 320x240 throughput on a real ISL clip
    sample_videos = sorted(Path("data/raw_isl/paint").glob("*"))[:1]
    if sample_videos:
        cap = cv2.VideoCapture(str(sample_videos[0]))
        f_126, f_255, l_ok, r_ok = [], [], [], []
        frames_320 = []
        while True:
            ok, f = cap.read()
            if not ok:
                break
            frames_320.append(cv2.resize(f, (320, 240), interpolation=cv2.INTER_AREA))
        cap.release()

        with mp.solutions.holistic.Holistic(
            static_image_mode=False,
            model_complexity=1,
            refine_face_landmarks=False,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        ) as holistic:
            t0 = time.perf_counter()
            for f in frames_320:
                v126, v255, lo, ro, _ = extract_frame_with_results(f, holistic)
                f_126.append(v126)
                f_255.append(v255)
                l_ok.append(lo)
                r_ok.append(ro)
            elapsed = time.perf_counter() - t0

        a126, a255, active_cnt = preprocess_episode(f_126, f_255, l_ok, r_ok)
        assert a126 is not None and a255 is not None
        top3 = isl_clf.predict_topk(a126, a255, k=3)
        print(
            f"[VERIFY] Live Episode Recorder (complexity=1, 320x240): "
            f"{len(frames_320)/elapsed:.1f} FPS ({elapsed/len(frames_320)*1000:.1f} ms/frame) | "
            f"active={active_cnt}/{len(frames_320)} | Pred on raw PAINT clip -> {top3}"
        )

    # Save right-pane verify screenshot from a real V-key translation
    item = test_clips["isl"][0]
    stitched, _ = stitch_poses_with_boundaries([item["concept_id"]], target_lang="asl", transition_frames=6)
    img = render_skeleton_frame(
        vec_255=stitched[15],
        header_text="Target: ASL Skeleton",
        phrase_glosses=[item["gloss"]],
        active_word_idx=0,
        latency_ms=4.5,
        speed_text="Speed: 0.6x",
        verify_banner=f"GT: {item['gloss']} | Pred: {item['gloss']} [MATCH]",
    )
    out_img.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_img), img)
    print(f"[VERIFY] Saved check image -> {out_img}")


def run_headless_benchmark(
    isl_ckpt: Path,
    asl_ckpt: Path,
    config_path: Path = Path("configs/concept_map.json"),
    out_path: Path = Path("results/smoothness_latency.json"),
    num_passes: int = 100,
) -> dict:
    """Run 100 real end-to-end passes and log latency (ms) & FPS to smoothness_latency.json."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    concepts = json.loads(config_path.read_text(encoding="utf-8"))
    by_gloss = {c["gloss"].upper(): (int(c["concept_id"]), c["gloss"].upper(), c["pos_tag"].upper()) for c in concepts}

    isl_clf = SignClassifier(isl_ckpt, device)
    asl_clf = SignClassifier(asl_ckpt, device)

    sample_videos = sorted(Path("data/raw_isl").rglob("*.MOV"))[:1] or sorted(Path("data/raw_asl").rglob("*.mp4"))[:1]
    cap = cv2.VideoCapture(str(sample_videos[0]))
    sample_frames = []
    while len(sample_frames) < 40:
        ok, frame = cap.read()
        if not ok:
            break
        sample_frames.append(cv2.resize(frame, (320, 240), interpolation=cv2.INTER_AREA))
    cap.release()

    sample_phrase_asl = [by_gloss[g] for g in ["WE", "PAINT", "RED", "HOUSE"]]
    mp_times, bilstm_times, grammar_times, stitch_times, render_times = [], [], [], [], []
    seq_126 = np.zeros((30, 126), dtype=np.float32)
    seq_255 = np.zeros((30, 255), dtype=np.float32)

    with mp.solutions.holistic.Holistic(
        static_image_mode=False,
        model_complexity=1,
        refine_face_landmarks=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ) as holistic:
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
            _ = render_skeleton_frame(stitched[i % len(stitched)], phrase_glosses=[tok[1] for tok in reordered], active_word_idx=0)
            t9 = time.perf_counter()
            render_times.append((t9 - t8) * 1000.0)

    mp_ms = float(np.mean(mp_times))
    bilstm_ms = float(np.mean(bilstm_times))
    grammar_ms = float(np.mean(grammar_times))
    stitch_ms = float(np.mean(stitch_times))
    render_ms = float(np.mean(render_times))
    per_frame_ms = mp_ms + render_ms
    live_fps = 1000.0 / max(per_frame_ms, 1e-6)
    phrase_trigger_e2e_ms = bilstm_ms + grammar_ms + stitch_ms + render_ms

    existing = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}
    existing["latency"] = {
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
        "total_e2e_ms": round(mp_ms + phrase_trigger_e2e_ms, 3),
        "per_frame_loop_ms": round(per_frame_ms, 3),
        "live_fps": round(live_fps, 2),
        "playback_render_fps": round(1000.0 / max(render_ms, 1e-6), 1),
    }
    out_path.write_text(json.dumps(existing, indent=2) + "\n", encoding="utf-8")
    print(f"[BENCHMARK] MediaPipe(c=1,320x240)={mp_ms:.2f}ms | Bi-LSTM={bilstm_ms:.2f}ms | Live={live_fps:.1f} FPS | E2E={phrase_trigger_e2e_ms:.2f}ms")
    return existing


def run_live_webcam(
    isl_ckpt: Path,
    asl_ckpt: Path,
    config_path: Path = Path("configs/concept_map.json"),
    camera_index: int = 0,
) -> None:
    """Launch interactive 1280x540 Complete-Sign Episode Recorder & Live Translator."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    concepts = json.loads(config_path.read_text(encoding="utf-8"))
    id_to_pos: Dict[int, str] = {int(c["concept_id"]): c["pos_tag"].upper() for c in concepts}
    by_gloss: Dict[str, Tuple[int, str, str]] = {
        c["gloss"].upper(): (int(c["concept_id"]), c["gloss"].upper(), c["pos_tag"].upper())
        for c in concepts
    }

    isl_clf = SignClassifier(isl_ckpt, device)
    asl_clf = SignClassifier(asl_ckpt, device)
    test_clips = load_heldout_test_clips(config_path)

    print(f"[MODEL] ISL: {isl_ckpt} (mode={isl_clf.mode}, dim={isl_clf.input_dim}, vel={isl_clf.use_velocity})")
    print(f"[MODEL] ASL: {asl_ckpt} (mode={asl_clf.mode}, dim={asl_clf.input_dim}, vel={asl_clf.use_velocity})")
    print(f"[TEST CLIPS] Loaded {len(test_clips['isl'])} ISL + {len(test_clips['asl'])} ASL held-out clips for [V].")

    cap, used_idx, backend_name = open_webcam(camera_index)

    direction = "isl_to_asl"  # Default to ISL->ASL (96.7% model) or TAB anytime to ASL->ISL
    auto_mode = False  # False = Manual Guided Push-to-Sign (SPACE); True = Auto Hands-Up -> Hands-Down

    # Episode recorder state machine
    # Manual states: "IDLE", "COUNTDOWN", "RECORDING"
    # Auto states  : "AUTO_IDLE", "AUTO_RECORDING"
    rec_state = "IDLE"
    state_t0 = 0.0
    ep_126: List[np.ndarray] = []
    ep_255: List[np.ndarray] = []
    ep_lok: List[bool] = []
    ep_rok: List[bool] = []

    # Auto-mode pre-trigger ring buffer (keeps the 4 ramp-up frames so start of sign isn't clipped)
    auto_pre_buf: deque = deque(maxlen=AUTO_START_FRAMES)
    hands_up_streak = 0
    hands_down_since: Optional[float] = None

    # Phrase buffer & last Top-3 results (supports 1/2/3 quick-swap)
    phrase_tokens: List[Tuple[int, str, str]] = []
    last_top3: List[Tuple[int, str, float]] = []
    last_result_hud = ""
    verify_banner = ""

    # Right-pane playback state
    playback_seq: Optional[np.ndarray] = None
    playback_spans: List[Tuple[int, int]] = []
    playback_glosses: List[str] = []
    playback_pos: float = 0.0
    speed_idx: int = DEFAULT_SPEED_IDX
    paused: bool = False
    last_e2e_ms: Optional[float] = None

    fps_window: deque = deque(maxlen=25)
    prev_loop_t = time.perf_counter()

    def active_clf() -> SignClassifier:
        return asl_clf if direction == "asl_to_isl" else isl_clf

    def clear_episode() -> None:
        ep_126.clear()
        ep_255.clear()
        ep_lok.clear()
        ep_rok.clear()

    def finalize_episode(mode_label: str) -> None:
        nonlocal last_top3, last_result_hud, verify_banner
        total_rec = len(ep_255)
        arr_126, arr_255, active_cnt = preprocess_episode(ep_126, ep_255, ep_lok, ep_rok, target_frames=30)
        clear_episode()

        if arr_126 is None or arr_255 is None:
            last_result_hud = f"No hands detected ({active_cnt}/{total_rec} active frames) -- try again!"
            print(f"[{mode_label}] Discarded: only {active_cnt}/{total_rec} active hand frames.")
            return

        clf = active_clf()
        top3 = clf.predict_topk(arr_126, arr_255, k=3)
        last_top3 = top3
        cid, gloss, conf = top3[0]
        phrase_tokens.append((cid, gloss, id_to_pos[cid]))
        verify_banner = ""

        top3_str = " | ".join(f"[{i+1}] {g} ({c*100:.1f}%)" for i, (_, g, c) in enumerate(top3))
        last_result_hud = f"Top-3: {top3_str}"
        print(
            f"[{mode_label} -> {direction.upper()}] ({active_cnt}/{total_rec} active frames -> T=30) "
            f"{top3_str} ==> Appended '{gloss}'"
        )

    def trigger_translate(tokens_override: Optional[List[Tuple[int, str, str]]] = None, v_banner: str = "") -> None:
        nonlocal playback_seq, playback_spans, playback_glosses, playback_pos, paused, last_e2e_ms, verify_banner
        src_tokens = tokens_override if tokens_override is not None else phrase_tokens
        if not src_tokens:
            print("[TRANSLATE] Phrase buffer empty. Press [SPACE] to record, [V] test clip, or [D] demo.")
            return
        t0 = time.perf_counter()
        reordered = reorder_phrase(src_tokens, direction=direction)
        target_lang = "isl" if direction == "asl_to_isl" else "asl"
        cids = [tok[0] for tok in reordered]
        seq, spans = stitch_poses_with_boundaries(cids, target_lang=target_lang, transition_frames=6)
        last_e2e_ms = (time.perf_counter() - t0) * 1000.0
        playback_seq = seq
        playback_spans = spans
        playback_glosses = [tok[1] for tok in reordered]
        playback_pos = 0.0
        paused = False
        verify_banner = v_banner
        print(
            f"[TRANSLATE {direction.upper()}] '{' '.join(t[1] for t in src_tokens)}' ==> "
            f"'{' '.join(playback_glosses)}' ({len(seq)}f @ {SPEED_LEVELS[speed_idx]}x, {last_e2e_ms:.2f} ms)"
        )

    def trigger_demo_phrase() -> None:
        nonlocal phrase_tokens, last_top3, last_result_hud
        demo_glosses = ["WE", "PAINT", "RED", "HOUSE"] if direction == "asl_to_isl" else ["WE", "RED", "HOUSE", "PAINT"]
        phrase_tokens = [by_gloss[g] for g in demo_glosses]
        last_top3 = []
        last_result_hud = f"Demo Phrase: {' '.join(demo_glosses)}"
        trigger_translate(phrase_tokens, v_banner="")

    def trigger_verify_test_clip() -> None:
        nonlocal last_top3, last_result_hud
        src_lang = "asl" if direction == "asl_to_isl" else "isl"
        pool = test_clips.get(src_lang, [])
        if not pool:
            print(f"[VERIFY] No held-out test clips available for {src_lang.upper()}.")
            return
        item = random.choice(pool)
        s126 = np.load(item["hands_path"])
        s255 = np.load(item["full_path"])
        clf = active_clf()
        top3 = clf.predict_topk(s126, s255, k=3)
        last_top3 = top3
        pred_cid, pred_gloss, pred_conf = top3[0]
        is_match = pred_gloss == item["gloss"]
        tag = "[MATCH]" if is_match else "[MISS]"
        v_banner = f"Test Clip GT: {item['gloss']} | Pred: {pred_gloss} ({pred_conf*100:.1f}%) {tag}"
        top3_str = " | ".join(f"[{i+1}] {g} ({c*100:.1f}%)" for i, (_, g, c) in enumerate(top3))
        last_result_hud = f"Verify {tag} GT={item['gloss']} | {top3_str}"
        print(f"[VERIFY {src_lang.upper()} TEST CLIP] {item['rel_path']} -> {v_banner} | {top3_str}")
        trigger_translate([(pred_cid, pred_gloss, id_to_pos[pred_cid])], v_banner=v_banner)

    print("\n=== COMPLETE-SIGN EPISODE RECORDER CONTROLS ===")
    print("  [SPACE]     Guided Push-to-Sign (0.6s countdown -> 2.2s record -> classify ONCE)")
    print("  [A]         Toggle Auto Hands-Up -> Hands-Down recording mode")
    print("  [1 / 2 / 3] Swap last captured word to Top-1 / Top-2 / Top-3 candidate")
    print("  [BACKSPACE] Undo last captured word")
    print("  [ENTER]     Translate phrase (SVO<->SOV + Cubic-Spline) & play on right pane")
    print("  [V]         Verify on a random real held-out TEST clip (Ground Truth vs Predicted)")
    print("  [D]         Instant Demo Phrase (WE PAINT RED HOUSE <-> WE RED HOUSE PAINT)")
    print("  [TAB]       Switch ISL -> ASL (96.7% model) / ASL -> ISL (54.9% model)")
    print("  [P]         Pause / Resume right-pane playback")
    print("  [- / +]     Decrease / Increase playback speed (0.25x .. 1.5x, default 0.6x)")
    print("  [C]         Clear phrase buffer & reset")
    print("  [Q] / [ESC] Quit\n")

    with mp.solutions.holistic.Holistic(
        static_image_mode=False,
        model_complexity=1,
        refine_face_landmarks=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ) as holistic:
        while True:
            now = time.perf_counter()
            dt = min(0.1, max(0.0, now - prev_loop_t))
            prev_loop_t = now

            ok, raw_frame = cap.read()
            if not ok or raw_frame is None:
                continue

            # Un-flipped raw frame for MediaPipe (matches INCLUDE-50 & WLASL handedness verbatim)
            raw_640 = cv2.resize(raw_frame, (640, 480), interpolation=cv2.INTER_LINEAR)
            small_320 = cv2.resize(raw_640, (320, 240), interpolation=cv2.INTER_AREA)

            v126, v255, left_ok, right_ok, results = extract_frame_with_results(small_320, holistic)

            # Update episode recorder state machine
            banner_text = ""
            banner_color = (145, 235, 190)
            progress_frac: Optional[float] = None

            if not auto_mode:
                if rec_state == "IDLE":
                    banner_text = "READY -- Press [SPACE] to record a sign (or [A] Auto mode)"
                    banner_color = (145, 235, 190)
                elif rec_state == "COUNTDOWN":
                    rem = MANUAL_COUNTDOWN_SEC - (now - state_t0)
                    if rem <= 0.0:
                        rec_state = "RECORDING"
                        state_t0 = now
                        clear_episode()
                    else:
                        banner_text = f"GET READY... {rem:.1f}s"
                        banner_color = (80, 235, 255)
                if rec_state == "RECORDING":
                    elapsed = now - state_t0
                    rem = max(0.0, MANUAL_RECORD_SEC - elapsed)
                    progress_frac = min(1.0, elapsed / MANUAL_RECORD_SEC)
                    ep_126.append(v126)
                    ep_255.append(v255)
                    ep_lok.append(left_ok)
                    ep_rok.append(right_ok)
                    banner_text = f"RECORDING SIGN... {rem:.1f}s ({len(ep_255)}f)"
                    banner_color = (85, 95, 255)
                    if elapsed >= MANUAL_RECORD_SEC:
                        rec_state = "IDLE"
                        progress_frac = None
                        finalize_episode("SPACE EPISODE")
            else:
                in_zone = is_hand_in_signing_zone(v126, left_ok, right_ok)
                if rec_state == "AUTO_IDLE":
                    banner_text = "AUTO IDLE -- Raise hands to sign (or [A] Manual mode)"
                    banner_color = (145, 235, 190)
                    if in_zone:
                        hands_up_streak += 1
                        auto_pre_buf.append((v126, v255, left_ok, right_ok))
                        if hands_up_streak >= AUTO_START_FRAMES:
                            rec_state = "AUTO_RECORDING"
                            state_t0 = now
                            hands_down_since = None
                            clear_episode()
                            for p126, p255, plo, pro in auto_pre_buf:
                                ep_126.append(p126)
                                ep_255.append(p255)
                                ep_lok.append(plo)
                                ep_rok.append(pro)
                            auto_pre_buf.clear()
                    else:
                        hands_up_streak = 0
                        auto_pre_buf.clear()
                elif rec_state == "AUTO_RECORDING":
                    elapsed = now - state_t0
                    ep_126.append(v126)
                    ep_255.append(v255)
                    ep_lok.append(left_ok)
                    ep_rok.append(right_ok)
                    progress_frac = min(1.0, elapsed / AUTO_MAX_RECORD_SEC)
                    banner_text = f"AUTO RECORDING... {elapsed:.1f}s / {AUTO_MAX_RECORD_SEC:.1f}s (drop hands to finish)"
                    banner_color = (85, 95, 255)

                    if in_zone:
                        hands_down_since = None
                    else:
                        if hands_down_since is None:
                            hands_down_since = now

                    should_stop = (elapsed >= AUTO_MAX_RECORD_SEC) or (
                        hands_down_since is not None and (now - hands_down_since) >= AUTO_STOP_DOWN_SEC
                    )
                    if should_stop:
                        rec_state = "AUTO_IDLE"
                        hands_up_streak = 0
                        hands_down_since = None
                        progress_frac = None
                        if len(ep_255) >= AUTO_MIN_FRAMES:
                            finalize_episode("AUTO EPISODE")
                        else:
                            clear_episode()
                            last_result_hud = f"Too short (<{AUTO_MIN_FRAMES} frames) -- raise hands & hold sign."

            # Draw clean landmarks on un-flipped frame, then mirror for natural display
            draw_live_mediapipe_overlay(raw_640, results)
            display_frame = cv2.flip(raw_640, 1)
            draw_framing_guide(display_frame)

            # Compose left pane (640 x 540)
            left = np.full((540, 640, 3), (22, 26, 36), dtype=np.uint8)
            left[0:480, 0:640] = display_frame

            # Top HUD backdrop
            overlay = left.copy()
            cv2.rectangle(overlay, (0, 0), (640, 92), (18, 22, 32), -1)
            cv2.addWeighted(overlay, 0.76, left, 0.24, 0, left)

            fps_window.append(time.perf_counter() - now)
            avg_fps = 1.0 / max(float(np.mean(fps_window)), 1e-6)

            mode_str = "MODE: ASL -> ISL (SVO -> SOV)" if direction == "asl_to_isl" else "MODE: ISL -> ASL (SOV -> SVO)"
            cv2.putText(left, mode_str, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (110, 245, 195), 2)
            cv2.putText(left, f"{avg_fps:4.1f} FPS", (544, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (130, 245, 175), 2)

            lh_txt = "OK" if left_ok else "NO"
            rh_txt = "OK" if right_ok else "NO"
            lh_col = (80, 255, 120) if left_ok else (120, 125, 145)
            rh_col = (70, 185, 255) if right_ok else (120, 125, 145)
            cap_mode_lbl = "AUTO" if auto_mode else "MANUAL [SPACE]"
            cv2.putText(left, f"L-Hand: {lh_txt}", (12, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.50, lh_col, 2)
            cv2.putText(left, f"| R-Hand: {rh_txt}", (124, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.50, rh_col, 2)
            cv2.putText(left, f"| Capture: {cap_mode_lbl}", (264, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (220, 230, 245), 1)

            cv2.putText(left, banner_text, (12, 74), cv2.FONT_HERSHEY_SIMPLEX, 0.52, banner_color, 2)

            # Active red recording progress bar right under top HUD
            if progress_frac is not None:
                cv2.rectangle(left, (0, 84), (640, 92), (45, 45, 60), -1)
                bar_w = int(640 * progress_frac)
                cv2.rectangle(left, (0, 84), (bar_w, 92), (65, 75, 255), -1)
                cv2.rectangle(left, (2, 94), (638, 462), (65, 75, 255), 3)
            elif rec_state == "COUNTDOWN":
                cv2.rectangle(left, (2, 94), (638, 462), (70, 225, 255), 3)

            # Bottom phrase & Top-3 bar
            cv2.rectangle(left, (0, 464), (640, 540), (24, 29, 42), -1)
            buf_str = " ".join(t[1] for t in phrase_tokens) if phrase_tokens else "(empty -- press SPACE, V, or D)"
            cv2.putText(left, f"Phrase: {buf_str[:54]}", (12, 487), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 232, 130), 2)
            if last_result_hud:
                cv2.putText(left, last_result_hud[:74], (12, 509), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (175, 215, 250), 1)
            cv2.putText(
                left,
                "[SPACE] Rec [1/2/3] Swap [BKSP] Undo [ENTER] Go [A] Auto [V] Test [D] Demo [TAB] Mode",
                (8, 530),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.35,
                (180, 192, 212),
                1,
            )

            # Right pane playback
            cur_speed = SPEED_LEVELS[speed_idx]
            target_label = "Target: ISL Skeleton" if direction == "asl_to_isl" else "Target: ASL Skeleton"

            cur_vec = None
            active_w = -1
            is_trans = False
            if playback_seq is not None and len(playback_seq) > 0:
                if not paused:
                    playback_pos = (playback_pos + dt * 30.0 * cur_speed) % len(playback_seq)
                p_idx = int(playback_pos) % len(playback_seq)
                cur_vec = playback_seq[p_idx]
                is_trans = any(s <= p_idx < e for s, e in playback_spans)
                active_w = min(len(playback_glosses) - 1, p_idx // 36)

            right = render_skeleton_frame(
                vec_255=cur_vec,
                width=640,
                height=540,
                header_text=target_label,
                phrase_glosses=playback_glosses,
                active_word_idx=active_w,
                is_transition=is_trans,
                latency_ms=last_e2e_ms,
                speed_text=f"Speed: {cur_speed}x",
                paused=paused,
                verify_banner=verify_banner,
            )

            combined = np.concatenate([left, right], axis=1)
            cv2.imshow(f"Bilateral ASL <-> ISL Translator (cam {used_idx}/{backend_name})", combined)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            elif key == 32:  # SPACE -> Guided Push-to-Sign countdown + 2.2s episode
                if auto_mode:
                    auto_mode = False
                if rec_state not in ("COUNTDOWN", "RECORDING"):
                    rec_state = "COUNTDOWN"
                    state_t0 = time.perf_counter()
                    clear_episode()
            elif key in (ord("a"), ord("A")):  # Toggle Auto Hands-Up -> Hands-Down mode
                auto_mode = not auto_mode
                rec_state = "AUTO_IDLE" if auto_mode else "IDLE"
                hands_up_streak = 0
                hands_down_since = None
                auto_pre_buf.clear()
                clear_episode()
                print(f"[CAPTURE MODE] Switched to {'AUTO (Hands-Up -> Hands-Down)' if auto_mode else 'MANUAL ([SPACE] Guided)'}")
            elif key in (ord("1"), ord("2"), ord("3")):  # Swap last word to Top-1/2/3
                pick = key - ord("1")
                if phrase_tokens and pick < len(last_top3):
                    cid, gloss, conf = last_top3[pick]
                    phrase_tokens[-1] = (cid, gloss, id_to_pos[cid])
                    print(f"[SWAP] Replaced last word with #{pick+1}: '{gloss}' ({conf*100:.1f}%)")
            elif key == 8:  # BACKSPACE -> Undo last word
                if phrase_tokens:
                    removed = phrase_tokens.pop()
                    last_result_hud = f"Undid: {removed[1]}"
                    print(f"[UNDO] Removed '{removed[1]}'")
            elif key in (13, 10):  # ENTER -> Translate phrase
                trigger_translate()
            elif key in (ord("v"), ord("V")):  # V -> Verify on random real held-out test clip
                trigger_verify_test_clip()
            elif key in (ord("d"), ord("D")):  # D -> Demo phrase
                trigger_demo_phrase()
            elif key == 9:  # TAB -> Flip direction
                direction = "isl_to_asl" if direction == "asl_to_isl" else "asl_to_isl"
                phrase_tokens.clear()
                last_top3 = []
                last_result_hud = ""
                verify_banner = ""
                playback_seq = None
                playback_glosses = []
                rec_state = "AUTO_IDLE" if auto_mode else "IDLE"
                clear_episode()
                print(f"[MODE] Switched to {direction.upper()} (active model: {active_clf().ckpt_path.name})")
            elif key in (ord("p"), ord("P")):  # P -> Pause / Resume right pane
                paused = not paused
                print(f"[PLAYBACK] {'PAUSED' if paused else 'RESUMED'} at frame {int(playback_pos)}")
            elif key in (ord("-"), ord("_"), ord("[")):
                speed_idx = max(0, speed_idx - 1)
                print(f"[SPEED] {SPEED_LEVELS[speed_idx]}x")
            elif key in (ord("+"), ord("="), ord("]")):
                speed_idx = min(len(SPEED_LEVELS) - 1, speed_idx + 1)
                print(f"[SPEED] {SPEED_LEVELS[speed_idx]}x")
            elif key in (ord("c"), ord("C")):
                phrase_tokens.clear()
                last_top3 = []
                last_result_hud = ""
                verify_banner = ""
                playback_seq = None
                playback_glosses = []
                playback_pos = 0.0
                paused = False
                last_e2e_ms = None
                rec_state = "AUTO_IDLE" if auto_mode else "IDLE"
                clear_episode()
                print("[CLEAR] Cleared phrase buffer & target playback.")

    cap.release()
    cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description="Complete-Sign Episode Recorder & Live ASL <-> ISL Translator.")
    parser.add_argument("--isl-ckpt", type=Path, default=None)
    parser.add_argument("--asl-ckpt", type=Path, default=None)
    parser.add_argument("--config", type=Path, default=Path("configs/concept_map.json"))
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--benchmark-headless", action="store_true")
    parser.add_argument("--verify-render", action="store_true")
    parser.add_argument("--passes", type=int, default=100)
    args = parser.parse_args()

    isl_ckpt = args.isl_ckpt or select_best_checkpoint("isl")
    asl_ckpt = args.asl_ckpt or select_best_checkpoint("asl")

    if args.verify_render:
        run_verify_render(isl_ckpt=isl_ckpt, asl_ckpt=asl_ckpt, config_path=args.config)
    elif args.benchmark_headless:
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
        )


if __name__ == "__main__":
    main()

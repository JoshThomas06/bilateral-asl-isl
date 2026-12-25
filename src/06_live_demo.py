"""Module 6: Lightweight .npy-Only Two-Mode Live Bidirectional ASL <-> ISL Translator.

Features:
  - 100% lightweight canonical `.npy` pose rendering (zero raw video playback, zero extra VRAM).
  - 2.5D/3D-shaded Articulated Signing Bot rendered directly from (30, 255) `.npy` keypoints:
      * Shaded head silhouette + neck + shaded torso trapezoid
      * Thick rounded capsule arms with z-depth shading & circular joint caps
      * Depth-sorted filled palm polygons + crisp color-coded articulated fingers
      * Smooth eyebrow & lip NMM polylines
  - Webcam-robust MediaPipe Holistic (`480x360`, `model_complexity=1`, `min_conf=0.35`)
    with hip landmarks (#23, #24) masked identically to `03_train_bilstm.py`.
  - Clean Communication Mode webcam (no cluttered skeleton over face/body; clean green/red
    `L-Hand` / `R-Hand` status pills; `[K]` optionally toggles debug skeleton overlay).
  - Dedicated two-line `CAPTURED (<SRC>)` + natural `ENGLISH: "..."` box below camera
    powered by deterministic `gloss_to_english()` in `04_grammar_reorder.py`.
  - Two distinct modes toggled with `[M]`:
      * Mode 1 — TRAINING MODE (Default): 5 curated phrase challenges with color-coded
        word pills (`N`/`B` cycle, `R` reset), locked exact `concept_id` lookup (`WE=45.npy`),
        and automatic full translated target playback on completion.
      * Mode 2 — COMMUNICATION MODE: Live captured phrase + natural English + immediate
        spline-stitched target bot playback + hands-free Undo (Crossed-Wrists 0.7s) &
        Send (Thumbs-Up 0.7s).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import queue
import random
import sys
import threading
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
build_model = train_mod.build_model
append_temporal_velocity = train_mod.append_temporal_velocity
append_temporal_kinematics = train_mod.append_temporal_kinematics
mask_hip_landmarks = train_mod.mask_hip_landmarks
reorder_phrase = grammar_mod.reorder_phrase
gloss_to_english = grammar_mod.gloss_to_english
stitch_poses_with_boundaries = stitcher_mod.stitch_poses_with_boundaries
load_canonical_pose = stitcher_mod.load_canonical_pose

# Optional debug left-pane overlay constants (toggled via [K])
RAW_TORSO_ARM_EDGES = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16)]
RAW_TORSO_ARM_JOINTS = (11, 12, 13, 14, 15, 16)
RAW_RIGHT_BROW = [70, 63, 105, 66, 107]
RAW_LEFT_BROW = [336, 296, 334, 293, 300]
RAW_LIPS_LOOP = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 17]
HAND_EDGES = list(mp.solutions.hands.HAND_CONNECTIONS)

# Finger chains for articulated bot hands & 2.2x Handshape Magnifier
FINGER_CHAINS = [
    [1, 2, 3, 4],      # Thumb
    [5, 6, 7, 8],      # Index
    [9, 10, 11, 12],   # Middle
    [13, 14, 15, 16],  # Ring
    [17, 18, 19, 20],  # Pinky
]
# Distinct BGR finger colors: Thumb=Yellow, Index=Cyan, Middle=Green, Ring=Orange, Pinky=Magenta
FINGER_COLORS_BGR = [
    (0, 235, 255),     # Thumb: Yellow
    (255, 235, 40),    # Index: Cyan
    (70, 235, 95),     # Middle: Green
    (35, 165, 255),    # Ring: Orange
    (235, 75, 255),    # Pinky: Magenta
]
FINGER_SHORT_LABELS = ["T", "I", "M", "R", "P"]
PALM_LOOP = [0, 1, 5, 9, 13, 17]

# Pane geometry (1280 x 560 split-screen -> 640 x 560 each)
PANE_W = 640
PANE_H = 560
CANVAS_BOTTOM = 452  # y=452..560 is spacious 108px bottom bar (zero text overlap)

BOT_CX = 320
BOT_CY = 278
BOT_SCALE = 112.0

# 2.2x Zoomed Handshape Magnifier Inset (bottom-right of right-pane stage)
MAG_W = 160
MAG_H = 140
MAG_ZOOM = 2.2

SPEED_LEVELS = [0.25, 0.5, 0.6, 0.75, 1.0, 1.5]
DEFAULT_SPEED_IDX = 1  # 0.5x readable default

# Episode capture & anti-spam Auto-Mode constants
MANUAL_MAX_RECORD_SEC = 4.5
AUTO_START_FRAMES = 4
AUTO_REST_BEFORE_START_SEC = 0.8
AUTO_STOP_DOWN_SEC = 0.7
AUTO_MAX_RECORD_SEC = 3.0
AUTO_MIN_FRAMES = 12
AUTO_MIN_CONF = 0.55
COMM_MIN_CONF = 0.40
AUTO_DUP_SUPPRESS_SEC = 2.5
POST_SIGN_COOLDOWN_SEC = 1.5
SIGNING_ZONE_MAX_Y = 1.35

GESTURE_HOLD_SEC = 0.7
GESTURE_COOLDOWN_SEC = 1.4
CONFIRM_FLASH_SEC = 1.6

CHALLENGE_PHRASE_IDS = [1, 18, 19, 20, 17]


def select_best_checkpoint(
    lang: str,
    metrics_path: Path = Path("results/recognition_metrics.json"),
    prefer_calibrated: bool = True,
) -> Path:
    """Priority: {lang}_calibrated.pt -> {lang}_best.pt -> highest-scoring base checkpoint."""
    if prefer_calibrated:
        cal_ckpt = Path("checkpoints") / f"{lang}_calibrated.pt"
        if cal_ckpt.exists():
            return cal_ckpt
    best_ckpt = Path("checkpoints") / f"{lang}_best.pt"
    if best_ckpt.exists():
        return best_ckpt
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


def load_challenge_phrases(phrases_path: Path = Path("configs/grammar_test_phrases.json")) -> List[dict]:
    fallback = [
        {"id": 1, "asl_gloss": ["WE", "PAINT", "HOUSE"], "isl_gloss": ["WE", "HOUSE", "PAINT"]},
        {"id": 18, "asl_gloss": ["SHE", "LOCK", "BIG", "DOOR"], "isl_gloss": ["SHE", "BIG", "DOOR", "LOCK"]},
        {"id": 19, "asl_gloss": ["YOU", "SIGN", "GOOD", "BOOK"], "isl_gloss": ["YOU", "GOOD", "BOOK", "SIGN"]},
        {"id": 20, "asl_gloss": ["BROTHER", "DREAM", "NEW", "CAR"], "isl_gloss": ["BROTHER", "NEW", "CAR", "DREAM"]},
        {"id": 17, "asl_gloss": ["WE", "PAINT", "RED", "HOUSE"], "isl_gloss": ["WE", "RED", "HOUSE", "PAINT"]},
    ]
    if not phrases_path.exists():
        return fallback
    all_phrases = json.loads(phrases_path.read_text(encoding="utf-8"))
    by_id = {int(p["id"]): p for p in all_phrases}
    selected = [by_id[i] for i in CHALLENGE_PHRASE_IDS if i in by_id]
    return selected if selected else fallback


class OfflineTTSWorker:
    """Non-blocking offline pyttsx3 daemon worker (0 MB GPU VRAM, zero OpenCV FPS drop)."""

    def __init__(self) -> None:
        self._queue: "queue.Queue[Optional[str]]" = queue.Queue(maxsize=4)
        self.available: bool = False
        try:
            import pyttsx3  # noqa: F401
            self.available = True
        except Exception:
            self.available = False
        self._thread: Optional[threading.Thread] = None
        if self.available:
            self._thread = threading.Thread(target=self._run, name="OfflineTTSWorker", daemon=True)
            self._thread.start()

    def _run(self) -> None:
        try:
            import comtypes
            comtypes.CoInitialize()
        except Exception:
            pass
        engine = None
        try:
            import pyttsx3
            engine = pyttsx3.init()
            engine.setProperty("rate", 172)
        except Exception as exc:
            print(f"[TTS] Offline engine init failed (continuing silent): {exc}")
            self.available = False
            return

        while True:
            text = self._queue.get()
            if text is None:
                break
            try:
                engine.say(text)
                engine.runAndWait()
            except Exception as exc:
                print(f"[TTS] Speak error: {exc}")

    def speak(self, text: str) -> None:
        if not self.available or not text.strip():
            return
        # Drop stale queued utterances so TTS stays snappy and never backs up
        while not self._queue.empty():
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
        try:
            self._queue.put_nowait(text.strip())
        except queue.Full:
            pass

    def close(self) -> None:
        if self.available:
            try:
                self._queue.put_nowait(None)
            except queue.Full:
                pass


class SignClassifier:
    """Wrapper around any saved temporal checkpoint (50-class base/best OR 51-class calibrated w/ IDLE)."""

    def __init__(self, ckpt_path: Path, device: torch.device) -> None:
        self.ckpt_path = ckpt_path
        self.device = device
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        self.arch: str = str(ckpt.get("arch", "bilstm"))
        self.lang: str = ckpt["lang"]
        self.mode: str = ckpt["mode"]
        self.input_dim: int = int(ckpt["input_dim"])
        self.use_accel: bool = bool(ckpt.get("use_accel", False))
        self.use_velocity: bool = bool(ckpt.get("use_velocity", False) or self.use_accel)
        self.hips_masked: bool = bool(ckpt.get("hips_masked", self.mode == "full"))
        self.num_classes: int = int(ckpt["num_classes"])
        self.glosses: List[str] = list(ckpt["glosses"])
        if ckpt.get("has_idle_class") and ckpt.get("idle_class_id") is not None:
            self.idle_class_id: Optional[int] = int(ckpt["idle_class_id"])
        elif self.num_classes > 50 and self.glosses and self.glosses[-1].upper() == "IDLE":
            self.idle_class_id = self.num_classes - 1
        else:
            self.idle_class_id = None

        expected_base = 255 if self.mode == "full" else 126
        kin_mult = 3 if self.use_accel else (2 if self.use_velocity else 1)
        expected_dim = expected_base * kin_mult
        if self.input_dim != expected_dim:
            raise ValueError(
                f"Checkpoint {ckpt_path} dim mismatch: input_dim={self.input_dim} vs expected={expected_dim}"
            )

        self.model = build_model(arch=self.arch, input_dim=self.input_dim, num_classes=self.num_classes).to(device)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.eval()

    def _prepare_tensor(self, seq_126: np.ndarray, seq_255: np.ndarray) -> torch.Tensor:
        seq = seq_255 if self.mode == "full" else seq_126
        if seq.shape[0] != 30:
            seq = _resample_sequence(seq.astype(np.float32, copy=False), 30)
        else:
            seq = seq.astype(np.float32, copy=False)
        if self.hips_masked and self.mode == "full":
            seq = mask_hip_landmarks(seq, "full")
        if self.use_velocity or self.use_accel:
            seq = append_temporal_kinematics(seq, use_velocity=self.use_velocity, use_accel=self.use_accel)
        assert seq.shape == (30, self.input_dim), f"Expected (30, {self.input_dim}), got {seq.shape}"
        return torch.from_numpy(seq).unsqueeze(0).to(self.device)

    @torch.no_grad()
    def predict_probs(self, seq_126: np.ndarray, seq_255: np.ndarray) -> np.ndarray:
        logits = self.model(self._prepare_tensor(seq_126, seq_255))
        return torch.softmax(logits, dim=-1)[0].cpu().numpy().astype(np.float32, copy=False)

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
    """Training-matched episode preprocessing (3-frame carry-forward + hip mask + trim_idle + interp1d)."""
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
        v255 = mask_hip_landmarks(frames_255[i], "full")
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
    start_idx = max(0, active_indices[0] - 1)
    end_idx = min(n, active_indices[-1] + 2)
    return (
        _resample_sequence(seq_126[start_idx:end_idx], target_frames),
        _resample_sequence(seq_255[start_idx:end_idx], target_frames),
        active_count,
    )


def is_hand_in_signing_zone(vec_126: np.ndarray, left_ok: bool, right_ok: bool) -> bool:
    if left_ok and float(vec_126[1]) < SIGNING_ZONE_MAX_Y:
        return True
    if right_ok and float(vec_126[DIM_HAND + 1]) < SIGNING_ZONE_MAX_Y:
        return True
    return False


def detect_crossed_wrists(vec_126: np.ndarray, left_ok: bool, right_ok: bool) -> bool:
    if not (left_ok and right_ok):
        return False
    l_w = vec_126[0:2]
    r_w = vec_126[DIM_HAND : DIM_HAND + 2]
    dist_xy = float(np.linalg.norm(l_w - r_w))
    avg_y = 0.5 * (float(l_w[1]) + float(r_w[1]))
    return dist_xy < 0.18 and (-0.35 < avg_y < 1.15)


def _is_single_hand_thumbs_up(hand_21x3: np.ndarray) -> bool:
    if not np.any(hand_21x3 != 0.0):
        return False
    wrist = hand_21x3[0, :2]
    mid_mcp = hand_21x3[9, :2]
    hand_scale = float(np.linalg.norm(mid_mcp - wrist)) + 1e-6

    thumb_mcp, thumb_ip, thumb_tip = hand_21x3[2, :2], hand_21x3[3, :2], hand_21x3[4, :2]
    if not ((thumb_mcp[1] - thumb_tip[1]) > 0.35 * hand_scale and (thumb_ip[1] - thumb_tip[1]) > 0.12 * hand_scale):
        return False

    other_pips = [hand_21x3[i, :2] for i in (6, 10, 14, 18)]
    other_tips = [hand_21x3[i, :2] for i in (8, 12, 16, 20)]
    if any(thumb_tip[1] >= p[1] - 0.10 * hand_scale for p in other_pips):
        return False
    if any(thumb_tip[1] >= t[1] - 0.12 * hand_scale for t in other_tips):
        return False

    for _, pip_i, tip_i in ((5, 6, 8), (9, 10, 12), (13, 14, 16), (17, 18, 20)):
        pip_xy, tip_xy = hand_21x3[pip_i, :2], hand_21x3[tip_i, :2]
        curled_y = tip_xy[1] > (pip_xy[1] - 0.04 * hand_scale)
        tucked = float(np.linalg.norm(tip_xy - wrist)) < float(np.linalg.norm(pip_xy - wrist)) * 1.12
        if not (curled_y or tucked):
            return False
    return True


def detect_thumbs_up(vec_126: np.ndarray, left_ok: bool, right_ok: bool) -> bool:
    if detect_crossed_wrists(vec_126, left_ok, right_ok):
        return False
    if left_ok and _is_single_hand_thumbs_up(vec_126[:DIM_HAND].reshape(21, 3)):
        return True
    if right_ok and _is_single_hand_thumbs_up(vec_126[DIM_HAND:DIM_HANDS_TOTAL].reshape(21, 3)):
        return True
    return False


def load_heldout_test_clips(
    config_path: Path = Path("configs/concept_map.json"),
    data_root: Path = Path("data"),
) -> Dict[str, List[dict]]:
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
    indices = [preferred_idx] + [i for i in (0, 1, 2) if i != preferred_idx]
    for backend, bname in ((cv2.CAP_DSHOW, "CAP_DSHOW"), (cv2.CAP_ANY, "CAP_ANY")):
        for idx in indices:
            cap = cv2.VideoCapture(idx, backend)
            if not cap.isOpened():
                cap.release()
                continue
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            cap.set(cv2.CAP_PROP_FPS, 30)
            for _ in range(12):
                ok, frame = cap.read()
                if ok and frame is not None and frame.size > 0 and float(frame.mean()) > 1.0:
                    print(f"[WEBCAM] Opened camera index {idx} via {bname} (640x480).")
                    return cap, idx, bname
                time.sleep(0.03)
            cap.release()
    raise RuntimeError("Could not open any non-black webcam stream across indices 0, 1, 2.")


def _draw_hand_debug(frame_bgr: np.ndarray, hand_landmarks, line_col: Tuple[int, int, int], dot_col: Tuple[int, int, int]) -> None:
    if hand_landmarks is None:
        return
    h, w = frame_bgr.shape[:2]
    pts = [(int(round(lm.x * w)), int(round(lm.y * h))) for lm in hand_landmarks.landmark]
    for a, b in HAND_EDGES:
        cv2.line(frame_bgr, pts[a], pts[b], line_col, 2, cv2.LINE_AA)
    for pt in pts:
        cv2.circle(frame_bgr, pt, 3, dot_col, -1, cv2.LINE_AA)


def draw_debug_mediapipe_overlay(frame_bgr: np.ndarray, results) -> None:
    """Optional debug overlay (toggled via [K]) on un-flipped webcam frame."""
    h, w = frame_bgr.shape[:2]
    if results.pose_landmarks is not None:
        lms = results.pose_landmarks.landmark
        for a, b in RAW_TORSO_ARM_EDGES:
            la, lb = lms[a], lms[b]
            if la.visibility > 0.3 and lb.visibility > 0.3:
                cv2.line(
                    frame_bgr,
                    (int(round(la.x * w)), int(round(la.y * h))),
                    (int(round(lb.x * w)), int(round(lb.y * h))),
                    (240, 205, 65),
                    3,
                    cv2.LINE_AA,
                )
        for idx in RAW_TORSO_ARM_JOINTS:
            lm = lms[idx]
            if lm.visibility > 0.3:
                cv2.circle(frame_bgr, (int(round(lm.x * w)), int(round(lm.y * h))), 4, (255, 240, 150), -1, cv2.LINE_AA)

    _draw_hand_debug(frame_bgr, results.left_hand_landmarks, (60, 235, 115), (150, 255, 185))
    _draw_hand_debug(frame_bgr, results.right_hand_landmarks, (50, 165, 255), (145, 215, 255))

    if results.face_landmarks is not None:
        flms = results.face_landmarks.landmark
        for chain, is_closed in ((RAW_RIGHT_BROW, False), (RAW_LEFT_BROW, False), (RAW_LIPS_LOOP, True)):
            pts = np.array([[int(round(flms[i].x * w)), int(round(flms[i].y * h))] for i in chain], dtype=np.int32).reshape(-1, 1, 2)
            cv2.polylines(frame_bgr, [pts], isClosed=is_closed, color=(245, 195, 255), thickness=2, lineType=cv2.LINE_AA)


def draw_framing_guide(frame_bgr: np.ndarray) -> None:
    guide_col = (145, 175, 195)
    cx, head_cy, rx, ry = 320, 156, 48, 58
    for deg in range(0, 360, 15):
        rad = np.deg2rad(deg)
        cv2.circle(frame_bgr, (int(round(cx + rx * np.cos(rad))), int(round(head_cy + ry * np.sin(rad)))), 1, guide_col, -1, cv2.LINE_AA)
    sh_y = 246
    for x in range(185, 456, 14):
        cv2.line(frame_bgr, (x, sh_y), (min(455, x + 6), sh_y), guide_col, 1, cv2.LINE_AA)
    cv2.line(frame_bgr, (185, sh_y - 6), (185, sh_y + 12), guide_col, 1, cv2.LINE_AA)
    cv2.line(frame_bgr, (455, sh_y - 6), (455, sh_y + 12), guide_col, 1, cv2.LINE_AA)


def _shade_bgr(base: Tuple[int, int, int], z_val: float) -> Tuple[int, int, int]:
    """Subtle 2.5D depth shading: closer to camera (negative z) = brighter, farther = darker."""
    factor = float(np.clip(1.0 - 0.32 * float(z_val), 0.72, 1.28))
    return tuple(int(np.clip(c * factor, 0, 255)) for c in base)


def _project_2d(pts_xyz: np.ndarray, cx: int = BOT_CX, cy: int = BOT_CY, scale: float = BOT_SCALE) -> np.ndarray:
    px = cx + pts_xyz[:, 0] * scale
    py = cy + pts_xyz[:, 1] * scale
    return np.stack([px, py], axis=-1).astype(np.int32)


def _draw_capsule(
    canvas: np.ndarray,
    p1: Tuple[int, int],
    p2: Tuple[int, int],
    fill_col: Tuple[int, int, int],
    rim_col: Tuple[int, int, int],
    thickness: int = 16,
) -> None:
    cv2.line(canvas, p1, p2, rim_col, thickness + 4, cv2.LINE_AA)
    cv2.line(canvas, p1, p2, fill_col, thickness, cv2.LINE_AA)
    # Soft specular highlight slightly offset along capsule
    hi_col = tuple(min(255, int(c * 1.18)) for c in fill_col)
    cv2.line(canvas, (p1[0] - 1, p1[1] - 1), (p2[0] - 1, p2[1] - 1), hi_col, max(2, thickness // 4), cv2.LINE_AA)


def _draw_bot_hand(
    canvas: np.ndarray,
    hand_xyz: np.ndarray,
    palm_base: Tuple[int, int, int],
    finger_base: Tuple[int, int, int],
    tip_col: Tuple[int, int, int],
    cx: int,
    cy: int,
    scale: float,
) -> None:
    """Draw a filled shaded palm polygon + crisp color-coded articulated finger bones."""
    if not np.any(hand_xyz != 0.0):
        return
    h_px = _project_2d(hand_xyz, cx=cx, cy=cy, scale=scale)
    mean_z = float(np.mean(hand_xyz[:, 2]))
    palm_col = _shade_bgr(palm_base, mean_z)
    palm_rim = tuple(min(255, int(c * 1.25)) for c in palm_col)
    bone_col = _shade_bgr(finger_base, mean_z)

    # 1. Filled palm polygon (wrist + 5 MCP knuckles)
    palm_poly = h_px[PALM_LOOP].reshape(-1, 1, 2)
    cv2.fillConvexPoly(canvas, palm_poly, palm_col, cv2.LINE_AA)
    cv2.polylines(canvas, [palm_poly], isClosed=True, color=palm_rim, thickness=2, lineType=cv2.LINE_AA)

    # 2. Crisp articulated finger bones (base slightly thicker than tip)
    for chain_idx, chain in enumerate(FINGER_CHAINS):
        # Connect wrist/CMC smoothly for thumb, MCP->PIP->DIP->TIP for all fingers
        if chain_idx == 0:
            cv2.line(canvas, tuple(h_px[0]), tuple(h_px[1]), bone_col, 4, cv2.LINE_AA)
        for seg_i in range(len(chain) - 1):
            a, b = chain[seg_i], chain[seg_i + 1]
            thick = 4 if seg_i == 0 else 3
            cv2.line(canvas, tuple(h_px[a]), tuple(h_px[b]), (25, 32, 44), thick + 2, cv2.LINE_AA)
            cv2.line(canvas, tuple(h_px[a]), tuple(h_px[b]), bone_col, thick, cv2.LINE_AA)

    # 3. Joint & fingertip dots (distinct thumb/tip highlights for instant handshape clarity)
    for idx in range(21):
        is_tip = idx in (4, 8, 12, 16, 20)
        r = 4 if is_tip else 2
        col = tip_col if is_tip else palm_rim
        cv2.circle(canvas, tuple(h_px[idx]), r, col, -1, cv2.LINE_AA)


def draw_stylized_bot(
    canvas: np.ndarray,
    vec_255: np.ndarray,
    cx: int = BOT_CX,
    cy: int = BOT_CY,
    scale: float = BOT_SCALE,
) -> None:
    """Render a sleek 2.5D/3D-shaded articulated signing bot directly from (255,) .npy pose."""
    upper = vec_255[0:45].reshape(15, 3)
    l_hand = vec_255[45:108].reshape(21, 3)
    r_hand = vec_255[108:171].reshape(21, 3)
    face = vec_255[171:255].reshape(28, 3)

    has_upper = bool(np.any(upper != 0.0))
    has_face = bool(np.any(face != 0.0))
    u_px = _project_2d(upper, cx=cx, cy=cy, scale=scale) if has_upper else None
    f_px = _project_2d(face, cx=cx, cy=cy, scale=scale) if has_face else None

    if u_px is not None:
        l_sh, r_sh = u_px[1], u_px[2]
        sh_mid = ((l_sh + r_sh) * 0.5).astype(np.int32)
        sh_w = max(65.0, float(np.linalg.norm(l_sh - r_sh)))

        # 1. Filled shaded torso trapezoid (synthesized cleanly from shoulder width so hips aren't needed)
        waist_y = int(sh_mid[1] + sh_w * 1.38)
        waist_hw = int(sh_w * 0.37)
        sh_left_x = min(int(l_sh[0]), int(r_sh[0]))
        sh_right_x = max(int(l_sh[0]), int(r_sh[0]))
        sh_top_y = int(sh_mid[1])

        torso_poly = np.array(
            [
                [sh_left_x - 10, sh_top_y + 4],
                [sh_right_x + 10, sh_top_y + 4],
                [int(sh_mid[0]) + waist_hw, waist_y],
                [int(sh_mid[0]) - waist_hw, waist_y],
            ],
            dtype=np.int32,
        )
        cv2.fillPoly(canvas, [torso_poly], (44, 58, 84), cv2.LINE_AA)
        # Inner chest highlight panel for 2.5D volume
        chest_poly = np.array(
            [
                [sh_left_x + 8, sh_top_y + 12],
                [sh_right_x - 8, sh_top_y + 12],
                [int(sh_mid[0]) + int(waist_hw * 0.72), waist_y - 12],
                [int(sh_mid[0]) - int(waist_hw * 0.72), waist_y - 12],
            ],
            dtype=np.int32,
        )
        cv2.fillPoly(canvas, [chest_poly], (56, 74, 106), cv2.LINE_AA)
        cv2.polylines(canvas, [torso_poly], isClosed=True, color=(102, 134, 178), thickness=2, lineType=cv2.LINE_AA)

        # 2. Neck + Filled Shaded Head Silhouette anchored to face landmarks
        if f_px is not None:
            head_cx = int(np.mean(f_px[:, 0]))
            head_cy = int(0.5 * (float(np.min(f_px[:, 1])) + float(f_px[15, 1])))
            head_rx = max(32, int(sh_w * 0.31))
            head_ry = max(40, int(max(sh_w * 0.39, (f_px[15, 1] - np.min(f_px[:, 1])) * 0.64)))
            neck_top = (int(f_px[15, 0]), int(f_px[15, 1] - 4))
        else:
            head_cx = int(u_px[0, 0])
            head_cy = int(u_px[0, 1] - sh_w * 0.08)
            head_rx = max(32, int(sh_w * 0.31))
            head_ry = max(40, int(sh_w * 0.39))
            neck_top = (head_cx, head_cy + head_ry - 6)

        # Neck capsule
        _draw_capsule(canvas, (int(sh_mid[0]), sh_top_y + 6), neck_top, (84, 98, 126), (48, 58, 78), thickness=18)

        # Shaded head oval + subtle top-left highlight
        cv2.ellipse(canvas, (head_cx, head_cy), (head_rx + 2, head_ry + 2), 0, 0, 360, (120, 146, 185), -1, cv2.LINE_AA)
        cv2.ellipse(canvas, (head_cx, head_cy), (head_rx, head_ry), 0, 0, 360, (66, 80, 108), -1, cv2.LINE_AA)
        cv2.ellipse(
            canvas,
            (head_cx - head_rx // 5, head_cy - head_ry // 5),
            (int(head_rx * 0.68), int(head_ry * 0.68)),
            0,
            0,
            360,
            (80, 96, 128),
            -1,
            cv2.LINE_AA,
        )

        # Smooth eyebrow, eye, and lip NMM polylines on the head silhouette
        if f_px is not None:
            for chain, is_closed, col, thick in (
                ([0, 1, 2, 3, 4], False, (245, 215, 255), 2),
                ([5, 6, 7, 8, 9], False, (245, 215, 255), 2),
                ([10, 11], False, (220, 240, 255), 2),
                ([12, 13], False, (220, 240, 255), 2),
                (list(range(16, 28)), True, (235, 175, 225), 2),
            ):
                poly = f_px[chain].reshape(-1, 1, 2)
                cv2.polylines(canvas, [poly], isClosed=is_closed, color=col, thickness=thick, lineType=cv2.LINE_AA)
            cv2.circle(canvas, tuple(f_px[14]), 2, (205, 220, 245), -1, cv2.LINE_AA)

        # 3. Thick Rounded Capsule Arms (sorted by average arm z-depth so nearer arm renders in front)
        arms = [
            ("left", 1, 3, 5, (72, 165, 132), (105, 215, 175)),
            ("right", 2, 4, 6, (165, 130, 68), (220, 180, 105)),
        ]
        arms.sort(key=lambda a: float(upper[a[2], 2] + upper[a[3], 2]), reverse=True)  # Farther first
        for _, sh_i, el_i, wr_i, arm_base, cap_col in arms:
            z_up = 0.5 * (float(upper[sh_i, 2]) + float(upper[el_i, 2]))
            z_lo = 0.5 * (float(upper[el_i, 2]) + float(upper[wr_i, 2]))
            c_up = _shade_bgr(arm_base, z_up)
            c_lo = _shade_bgr(arm_base, z_lo)
            _draw_capsule(canvas, tuple(u_px[sh_i]), tuple(u_px[el_i]), c_up, (30, 38, 54), thickness=15)
            _draw_capsule(canvas, tuple(u_px[el_i]), tuple(u_px[wr_i]), c_lo, (30, 38, 54), thickness=13)
            for j_i, r in ((sh_i, 9), (el_i, 8), (wr_i, 7)):
                cv2.circle(canvas, tuple(u_px[j_i]), r + 2, (30, 38, 54), -1, cv2.LINE_AA)
                cv2.circle(canvas, tuple(u_px[j_i]), r, _shade_bgr(cap_col, float(upper[j_i, 2])), -1, cv2.LINE_AA)

    # 4. Filled Palm Polygons + Articulated Fingers (z-sorted so nearer hand draws on top)
    hand_specs = [
        (l_hand, (50, 168, 95), (85, 245, 140), (195, 255, 215)),   # L-Hand: emerald green
        (r_hand, (45, 135, 215), (75, 185, 255), (185, 232, 255)),  # R-Hand: warm amber-orange
    ]
    hand_specs.sort(key=lambda hs: float(np.mean(hs[0][:, 2])) if np.any(hs[0] != 0.0) else 99.0, reverse=True)
    for h_arr, palm_c, fing_c, tip_c in hand_specs:
        _draw_bot_hand(canvas, h_arr, palm_c, fing_c, tip_c, cx=cx, cy=cy, scale=scale)


def draw_hand_magnifier_inset(canvas: np.ndarray, vec_255: np.ndarray) -> None:
    """Draw a crisp 160x140 bottom-right inset zooming 2.2x onto active hand(s) with per-finger colors."""
    x0 = PANE_W - MAG_W - 10
    y0 = CANVAS_BOTTOM - MAG_H - 8
    x1 = x0 + MAG_W
    y1 = y0 + MAG_H

    roi = np.full((MAG_H, MAG_W, 3), (15, 19, 30), dtype=np.uint8)
    # Subtle interior crosshair centered in drawable area (y=20..122)
    cx_roi = MAG_W // 2
    cy_roi = 71
    cv2.line(roi, (cx_roi, 20), (cx_roi, 122), (28, 35, 50), 1)
    cv2.line(roi, (6, cy_roi), (MAG_W - 6, cy_roi), (28, 35, 50), 1)

    l_hand = vec_255[45:108].reshape(21, 3)
    r_hand = vec_255[108:171].reshape(21, 3)
    l_ok = bool(np.any(l_hand != 0.0))
    r_ok = bool(np.any(r_hand != 0.0))

    zoom_scale = BOT_SCALE * MAG_ZOOM  # 2.2x magnification
    hands_to_draw: List[Tuple[str, np.ndarray]] = []
    title = "HAND 2.2x"

    if l_ok and r_ok:
        both_xy = np.concatenate([l_hand[:, :2], r_hand[:, :2]], axis=0)
        span_x = float(both_xy[:, 0].max() - both_xy[:, 0].min()) * zoom_scale
        span_y = float(both_xy[:, 1].max() - both_xy[:, 1].min()) * zoom_scale
        if span_x <= 144.0 and span_y <= 98.0:
            hands_to_draw = [("L", l_hand), ("R", r_hand)]
            title = "HANDS 2.2x (L+R)"
        else:
            # Focus 2.2x zoom on the higher / more prominent signing hand (lower y = higher on screen)
            if float(np.mean(l_hand[:, 1])) < float(np.mean(r_hand[:, 1])) - 0.05:
                hands_to_draw = [("L", l_hand)]
                title = "HAND 2.2x (L)"
            else:
                hands_to_draw = [("R", r_hand)]
                title = "HAND 2.2x (R)"
    elif r_ok:
        hands_to_draw = [("R", r_hand)]
        title = "HAND 2.2x (R)"
    elif l_ok:
        hands_to_draw = [("L", l_hand)]
        title = "HAND 2.2x (L)"

    if hands_to_draw:
        all_xy = np.concatenate([h[:, :2] for _, h in hands_to_draw], axis=0)
        min_xy = all_xy.min(axis=0)
        max_xy = all_xy.max(axis=0)
        mid_xy = 0.5 * (min_xy + max_xy)
        raw_span_x = max(1e-4, float(max_xy[0] - min_xy[0]))
        raw_span_y = max(1e-4, float(max_xy[1] - min_xy[1]))
        # Keep true 2.2x zoom unless hand exceeds inset bounds, in which case gently fit inside ROI
        eff_scale = min(zoom_scale, 138.0 / raw_span_x, 92.0 / raw_span_y)

        for _, hand_xyz in hands_to_draw:
            rel_xy = hand_xyz[:, :2] - mid_xy
            px = np.round(cx_roi + rel_xy[:, 0] * eff_scale).astype(np.int32)
            py = np.round(cy_roi + rel_xy[:, 1] * eff_scale).astype(np.int32)
            pts = np.stack([px, py], axis=-1)

            # Subtle filled palm silhouette
            palm_poly = pts[PALM_LOOP].reshape(-1, 1, 2)
            cv2.fillConvexPoly(roi, palm_poly, (36, 46, 66), cv2.LINE_AA)
            cv2.polylines(roi, [palm_poly], isClosed=True, color=(92, 112, 146), thickness=1, lineType=cv2.LINE_AA)

            # Color-coded fingers: Thumb=Yellow, Index=Cyan, Middle=Green, Ring=Orange, Pinky=Magenta
            for f_idx, chain in enumerate(FINGER_CHAINS):
                col = FINGER_COLORS_BGR[f_idx]
                # Wrist -> finger base knuckle
                cv2.line(roi, tuple(pts[0]), tuple(pts[chain[0]]), (14, 18, 28), 4, cv2.LINE_AA)
                cv2.line(roi, tuple(pts[0]), tuple(pts[chain[0]]), col, 2, cv2.LINE_AA)
                for seg_i in range(len(chain) - 1):
                    a, b = chain[seg_i], chain[seg_i + 1]
                    cv2.line(roi, tuple(pts[a]), tuple(pts[b]), (14, 18, 28), 5, cv2.LINE_AA)
                    cv2.line(roi, tuple(pts[a]), tuple(pts[b]), col, 3, cv2.LINE_AA)
                for j_i in chain[:-1]:
                    cv2.circle(roi, tuple(pts[j_i]), 2, (235, 242, 255), -1, cv2.LINE_AA)
                # Bright fingertip marker
                cv2.circle(roi, tuple(pts[chain[-1]]), 4, col, -1, cv2.LINE_AA)
                cv2.circle(roi, tuple(pts[chain[-1]]), 1, (255, 255, 255), -1, cv2.LINE_AA)

            cv2.circle(roi, tuple(pts[0]), 3, (210, 224, 245), -1, cv2.LINE_AA)
    else:
        cv2.putText(roi, "No hand active", (28, 76), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (130, 145, 170), 1)

    # Top header bar inside inset
    cv2.rectangle(roi, (0, 0), (MAG_W, 18), (28, 38, 56), -1)
    cv2.putText(roi, title, (7, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.37, (225, 240, 255), 1)

    # Bottom compact 5-finger color key (T=Yellow, I=Cyan, M=Green, R=Orange, P=Magenta)
    cv2.rectangle(roi, (0, MAG_H - 16), (MAG_W, MAG_H), (22, 28, 42), -1)
    for f_idx, (lbl, col) in enumerate(zip(FINGER_SHORT_LABELS, FINGER_COLORS_BGR)):
        lx = 8 + f_idx * 30
        cv2.circle(roi, (lx + 4, MAG_H - 8), 3, col, -1, cv2.LINE_AA)
        cv2.putText(roi, lbl, (lx + 10, MAG_H - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.34, col, 1)

    cv2.rectangle(roi, (0, 0), (MAG_W - 1, MAG_H - 1), (102, 136, 188), 1)
    canvas[y0:y1, x0:x1] = roi


def _draw_checkmark(canvas: np.ndarray, x: int, y: int, color: Tuple[int, int, int] = (255, 255, 255)) -> None:
    cv2.line(canvas, (x, y + 5), (x + 4, y + 9), color, 2, cv2.LINE_AA)
    cv2.line(canvas, (x + 4, y + 9), (x + 11, y + 1), color, 2, cv2.LINE_AA)


def _draw_flash_banner(
    canvas: np.ndarray,
    text: str,
    bg_color: Tuple[int, int, int],
    icon: str = "check",
    y_top: int = 92,
) -> None:
    y_bot = y_top + 34
    cv2.rectangle(canvas, (10, y_top), (630, y_bot), bg_color, -1)
    cv2.rectangle(canvas, (10, y_top), (630, y_bot), (245, 250, 255), 1)
    if icon == "check":
        _draw_checkmark(canvas, 22, y_top + 12)
    elif icon == "cross":
        cv2.line(canvas, (23, y_top + 10), (35, y_top + 22), (255, 255, 255), 2, cv2.LINE_AA)
        cv2.line(canvas, (35, y_top + 10), (23, y_top + 22), (255, 255, 255), 2, cv2.LINE_AA)
    elif icon == "undo":
        cv2.line(canvas, (22, y_top + 17), (36, y_top + 17), (255, 255, 255), 2, cv2.LINE_AA)
        cv2.line(canvas, (22, y_top + 17), (28, y_top + 11), (255, 255, 255), 2, cv2.LINE_AA)
        cv2.line(canvas, (22, y_top + 17), (28, y_top + 23), (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(canvas, text[:56], (44, y_top + 23), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 2)


def compose_left_pane(
    display_frame: np.ndarray,
    app_mode: str,
    direction: str,
    left_ok: bool,
    right_ok: bool,
    auto_mode: bool,
    show_debug_overlay: bool,
    avg_fps: float,
    banner_text: str,
    banner_color: Tuple[int, int, int],
    rec_state: str,
    progress_frac: Optional[float],
    gesture_hold_label: str,
    gesture_hold_frac: float,
    gesture_hold_col: Tuple[int, int, int],
    flash_active: bool,
    flash_text: str,
    flash_color: Tuple[int, int, int],
    flash_icon: str,
    challenge_idx: int,
    challenge_total: int,
    challenge_words: List[str],
    challenge_step: int,
    phrase_tokens: List[Tuple[int, str, str]],
    english_sentence: str,
    last_top3: List[Tuple[int, str, float]],
    tts_enabled: bool = False,
    transcript_log: Optional[List[Tuple[str, str]]] = None,
) -> np.ndarray:
    """Render clean 640x560 left pane with Captured + Natural English box & Two-Way Transcript."""
    src_lang = "ASL" if direction == "asl_to_isl" else "ISL"
    left = np.full((PANE_H, PANE_W, 3), (20, 24, 34), dtype=np.uint8)
    cam_view = cv2.resize(display_frame, (PANE_W, CANVAS_BOTTOM), interpolation=cv2.INTER_LINEAR)
    left[0:CANVAS_BOTTOM, 0:PANE_W] = cam_view

    # 1. Top Mode Tab Bar (y=0..32)
    cv2.rectangle(left, (0, 0), (PANE_W, 32), (16, 20, 30), -1)
    t1_bg = (165, 115, 25) if app_mode == "training" else (32, 38, 52)
    t2_bg = (45, 135, 78) if app_mode == "communication" else (32, 38, 52)
    t1_fg = (255, 255, 255) if app_mode == "training" else (150, 162, 182)
    t2_fg = (255, 255, 255) if app_mode == "communication" else (150, 162, 182)

    cv2.rectangle(left, (6, 4), (262, 28), t1_bg, -1)
    cv2.putText(left, "[M] 1: TRAINING MODE", (16, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.48, t1_fg, 2 if app_mode == "training" else 1)
    cv2.rectangle(left, (270, 4), (534, 28), t2_bg, -1)
    cv2.putText(left, "2: COMMUNICATION MODE", (282, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.48, t2_fg, 2 if app_mode == "communication" else 1)
    cv2.putText(left, f"{avg_fps:4.1f} FPS", (546, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (130, 245, 175), 2)

    # 2. Compact Status Strip with Clean Green/Red Hand Status Pills + TTS Indicator (y=32..86)
    overlay = left.copy()
    cv2.rectangle(overlay, (0, 32), (PANE_W, 86), (20, 24, 36), -1)
    cv2.addWeighted(overlay, 0.80, left, 0.20, 0, left)

    dir_txt = "ASL -> ISL" if direction == "asl_to_isl" else "ISL -> ASL"
    cv2.putText(left, dir_txt, (10, 53), cv2.FONT_HERSHEY_SIMPLEX, 0.49, (110, 240, 200), 2)

    # Clean green/red L-Hand & R-Hand pills
    l_pill_bg = (35, 145, 72) if left_ok else (50, 50, 150)
    r_pill_bg = (35, 145, 72) if right_ok else (50, 50, 150)
    cv2.rectangle(left, (112, 37), (206, 57), l_pill_bg, -1)
    cv2.putText(left, f"L-Hand:{'OK' if left_ok else 'NO'}", (118, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.41, (255, 255, 255), 1)
    cv2.rectangle(left, (212, 37), (306, 57), r_pill_bg, -1)
    cv2.putText(left, f"R-Hand:{'OK' if right_ok else 'NO'}", (218, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.41, (255, 255, 255), 1)

    cap_txt = "AUTO" if auto_mode else "MAN"
    ov_txt = "ON" if show_debug_overlay else "OFF"
    cv2.putText(left, f"Cap:{cap_txt} [K]Skel:{ov_txt}", (314, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.41, (210, 222, 240), 1)

    tts_bg = (35, 138, 95) if tts_enabled else (46, 52, 68)
    tts_fg = (255, 255, 255) if tts_enabled else (170, 182, 202)
    cv2.rectangle(left, (524, 37), (632, 57), tts_bg, -1)
    cv2.putText(left, f"[T] TTS:{'ON' if tts_enabled else 'OFF'}", (531, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.41, tts_fg, 1)

    cv2.putText(left, banner_text[:68], (12, 76), cv2.FONT_HERSHEY_SIMPLEX, 0.48, banner_color, 2)

    if progress_frac is not None:
        cv2.rectangle(left, (0, 82), (PANE_W, 88), (45, 45, 60), -1)
        cv2.rectangle(left, (0, 82), (int(PANE_W * progress_frac), 88), (65, 75, 255), -1)
        cv2.rectangle(left, (2, 89), (PANE_W - 2, CANVAS_BOTTOM - 2), (65, 75, 255), 3)
    elif rec_state == "COUNTDOWN":
        cv2.rectangle(left, (2, 89), (PANE_W - 2, CANVAS_BOTTOM - 2), (70, 225, 255), 3)

    if gesture_hold_label:
        gy = 94
        cv2.rectangle(left, (16, gy), (624, gy + 32), (24, 30, 44), -1)
        cv2.rectangle(left, (16, gy), (16 + int(608 * gesture_hold_frac), gy + 32), gesture_hold_col, -1)
        cv2.rectangle(left, (16, gy), (624, gy + 32), (240, 248, 255), 1)
        cv2.putText(left, gesture_hold_label, (28, gy + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (15, 20, 28), 2)
    elif flash_active and flash_text:
        _draw_flash_banner(left, flash_text, flash_color, icon=flash_icon, y_top=94)

    # 2b. Compact Two-Way Conversation Transcript Log (Communication Mode only, bottom of camera pane)
    if app_mode == "communication" and transcript_log:
        recent_turns = list(transcript_log)[-4:]
        box_h = 20 + len(recent_turns) * 18 + 6
        y_top_tr = max(134, CANVAS_BOTTOM - box_h - 6)
        y_bot_tr = CANVAS_BOTTOM - 6
        tr_overlay = left.copy()
        cv2.rectangle(tr_overlay, (8, y_top_tr), (PANE_W - 8, y_bot_tr), (16, 21, 33), -1)
        cv2.addWeighted(tr_overlay, 0.78, left, 0.22, 0, left)
        cv2.rectangle(left, (8, y_top_tr), (PANE_W - 8, y_bot_tr), (70, 92, 128), 1)
        cv2.putText(left, "CONVERSATION TRANSCRIPT", (16, y_top_tr + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.37, (155, 195, 230), 1)
        for t_idx, (dir_tag, sentence) in enumerate(recent_turns):
            ty = y_top_tr + 31 + t_idx * 18
            tag_col = (110, 240, 195) if "ISL->ASL" in dir_tag else (95, 205, 255)
            cv2.putText(left, dir_tag, (16, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.40, tag_col, 1)
            cv2.putText(left, f'"{sentence}"'[:54], (102, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.41, (238, 244, 255), 1)

    # 3. Spacious Bottom Panel (y=452..560, height 108px)
    cv2.rectangle(left, (0, CANVAS_BOTTOM), (PANE_W, PANE_H), (22, 27, 40), -1)
    cv2.line(left, (0, CANVAS_BOTTOM), (PANE_W, CANVAS_BOTTOM), (60, 72, 98), 1)

    if app_mode == "training":
        # Row 1: Target Phrase Challenge Status Pills
        lbl = f"CHALLENGE ({challenge_idx+1}/{challenge_total}):"
        cv2.putText(left, lbl, (10, 476), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (185, 200, 222), 1)
        x_cur = 152
        for idx, word in enumerate(challenge_words):
            if idx < challenge_step:
                p_w = len(word) * 10 + 28
                cv2.rectangle(left, (x_cur, 458), (min(632, x_cur + p_w), 483), (38, 155, 78), -1)
                _draw_checkmark(left, x_cur + 6, 466, (255, 255, 255))
                cv2.putText(left, word, (x_cur + 23, 476), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 2)
            elif idx == challenge_step:
                pill_txt = f"> {word} <"
                p_w = len(pill_txt) * 9 + 16
                cv2.rectangle(left, (x_cur, 458), (min(632, x_cur + p_w), 483), (45, 195, 235), -1)
                cv2.putText(left, pill_txt, (x_cur + 8, 476), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (15, 20, 28), 2)
            else:
                p_w = len(word) * 9 + 14
                cv2.rectangle(left, (x_cur, 458), (min(632, x_cur + p_w), 483), (44, 50, 66), -1)
                cv2.putText(left, word, (x_cur + 7, 476), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (160, 170, 190), 1)
            x_cur += p_w + 8

        # Row 2: Natural English meaning of the target challenge
        cv2.putText(
            left,
            f'ENGLISH: "{english_sentence}"' if english_sentence else 'ENGLISH: --',
            (10, 505),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            (140, 245, 200),
            1,
        )

        # Row 3: Top-3 feedback chips
        if last_top3:
            x_chip = 10
            for idx, (_, g, c) in enumerate(last_top3):
                chip = f"#{idx+1} {g} {c*100:.0f}%"
                c_w = len(chip) * 8 + 14
                bg = (42, 115, 72) if idx == 0 else (40, 48, 66)
                cv2.rectangle(left, (x_chip, 514), (min(630, x_chip + c_w), 534), bg, -1)
                cv2.putText(left, chip, (x_chip + 6, 528), cv2.FONT_HERSHEY_SIMPLEX, 0.41, (240, 246, 255), 1)
                x_chip += c_w + 8
        else:
            msg = (
                "PHRASE COMPLETE! Press [N] next challenge or [R] replay."
                if challenge_step >= len(challenge_words)
                else f"Watch the bot on the right, then press [SPACE] to sign '{challenge_words[challenge_step]}'."
            )
            cv2.putText(left, msg[:78], (10, 528), cv2.FONT_HERSHEY_SIMPLEX, 0.41, (165, 210, 245), 1)

        # Row 4: Key legend
        cv2.putText(
            left,
            "[M] Comm Mode  [SPACE] Record  [N/B] Challenge  [R] Reset  [TAB] Lang  [K] Skel  [V] Test  [Q] Quit",
            (8, 551),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.34,
            (175, 188, 210),
            1,
        )
    else:
        # MODE 2 — COMMUNICATION MODE: Dedicated Two-Line Captured + Natural English Box
        cap_words = "  ".join(t[1] for t in phrase_tokens) if phrase_tokens else "(empty -- press SPACE to sign)"
        cv2.putText(
            left,
            f"CAPTURED ({src_lang}): {cap_words[:48]}",
            (10, 474),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (255, 234, 130),
            2,
        )
        eng_disp = f'ENGLISH: "{english_sentence}"' if english_sentence else 'ENGLISH: "..."'
        cv2.putText(
            left,
            eng_disp[:62],
            (10, 500),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (120, 248, 190),
            2,
        )

        # Row 3: Top-3 swap chips OR hands-free gesture guide
        if last_top3:
            x_chip = 10
            for idx, (_, g, c) in enumerate(last_top3):
                chip = f"[{idx+1}] {g} {c*100:.0f}%"
                c_w = len(chip) * 8 + 14
                bg = (42, 118, 72) if idx == 0 else (40, 48, 66)
                cv2.rectangle(left, (x_chip, 511), (min(630, x_chip + c_w), 531), bg, -1)
                cv2.putText(left, chip, (x_chip + 6, 525), cv2.FONT_HERSHEY_SIMPLEX, 0.41, (240, 246, 255), 1)
                x_chip += c_w + 8
        else:
            cv2.putText(
                left,
                "Hands-free: Cross-Wrists (0.7s) = Undo  |  Thumbs-Up (0.7s) = Translate",
                (10, 525),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.41,
                (155, 198, 232),
                1,
            )

        # Row 4: Key legend
        cv2.putText(
            left,
            "[M] Train [SPACE] Start/Stop [R] Re-Rec [1-3] Swap [BKSP] Undo [ENTER] Send [T] TTS [TAB] Lang [C] Clr",
            (6, 551),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.32,
            (175, 188, 210),
            1,
        )

    return left


def render_bot_frame(
    vec_255: Optional[np.ndarray],
    width: int = PANE_W,
    height: int = PANE_H,
    header_text: str = "Target Signing Bot",
    header_bg: Tuple[int, int, int] = (28, 34, 48),
    subtitle_prefix: str = "TRANSLATION",
    phrase_glosses: Optional[List[str]] = None,
    active_word_idx: int = -1,
    is_transition: bool = False,
    latency_ms: Optional[float] = None,
    speed_text: str = "Speed: 0.5x",
    paused: bool = False,
    status_badge: str = "",
    status_badge_col: Tuple[int, int, int] = (85, 245, 155),
) -> np.ndarray:
    """Render clean 640x560 right-pane 2.5D/3D-shaded articulated signing bot."""
    canvas = np.full((height, width, 3), (18, 22, 32), dtype=np.uint8)
    # Subtle radial stage backdrop
    cv2.ellipse(canvas, (BOT_CX, BOT_CY + 10), (220, 175), 0, 0, 360, (24, 30, 44), -1, cv2.LINE_AA)
    cv2.line(canvas, (BOT_CX, 48), (BOT_CX, CANVAS_BOTTOM - 4), (32, 39, 56), 1)
    cv2.line(canvas, (24, BOT_CY), (width - 24, BOT_CY), (32, 39, 56), 1)

    if vec_255 is not None and vec_255.shape[0] == 255:
        bot_layer = canvas.copy()
        draw_stylized_bot(bot_layer, vec_255, cx=BOT_CX, cy=BOT_CY, scale=BOT_SCALE)
        canvas[44:CANVAS_BOTTOM, :] = bot_layer[44:CANVAS_BOTTOM, :]
        draw_hand_magnifier_inset(canvas, vec_255)
    else:
        cv2.putText(canvas, "Waiting for your sign...", (195, height // 2 - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (130, 235, 190), 2)
        cv2.putText(
            canvas,
            "[SPACE] Record  |  [M] Switch Mode  |  [D] Manual Demo",
            (86, height // 2 + 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            (175, 188, 210),
            1,
        )

    # Top header bar (y=0..44)
    cv2.rectangle(canvas, (0, 0), (width, 44), header_bg, -1)
    cv2.putText(canvas, header_text[:40], (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (242, 246, 255), 2)
    spd_label = f"{speed_text} [PAUSED]" if paused else speed_text
    spd_col = (95, 195, 255) if paused else (110, 245, 165)
    cv2.putText(canvas, spd_label, (width - 210 if paused else width - 135, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.50, spd_col, 2)

    # Color key + optional spline transition pill + status badge
    cv2.putText(canvas, "L-Hand", (14, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (85, 245, 140), 1)
    cv2.putText(canvas, "R-Hand", (82, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (75, 185, 255), 1)
    cv2.putText(canvas, "Face NMM", (150, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (245, 210, 255), 1)

    if is_transition:
        cv2.rectangle(canvas, (width - 204, 48), (width - 10, 72), (45, 105, 165), -1)
        cv2.putText(canvas, "CUBIC-SPLINE BLEND", (width - 194, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (245, 250, 255), 1)

    if status_badge:
        cv2.rectangle(canvas, (10, 74), (630, 102), (24, 34, 50), -1)
        cv2.putText(canvas, status_badge[:64], (18, 93), cv2.FONT_HERSHEY_SIMPLEX, 0.47, status_badge_col, 2)

    # Bottom Output Bar (y=452..560, matches left pane height)
    cv2.rectangle(canvas, (0, CANVAS_BOTTOM), (width, height), (24, 29, 42), -1)
    cv2.line(canvas, (0, CANVAS_BOTTOM), (width, CANVAS_BOTTOM), (60, 72, 98), 1)

    cv2.putText(canvas, f"{subtitle_prefix}:", (14, 476), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (160, 180, 210), 1)
    if phrase_glosses:
        x_cursor = 14
        for idx, g in enumerate(phrase_glosses):
            color = (85, 250, 165) if idx == active_word_idx else (225, 230, 242)
            thickness = 2 if idx == active_word_idx else 1
            cv2.putText(canvas, g, (x_cursor, 512), cv2.FONT_HERSHEY_SIMPLEX, 0.72, color, thickness)
            x_cursor += int(len(g) * 15 + 22)
    else:
        cv2.putText(canvas, "--", (14, 512), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (145, 155, 175), 1)

    footer_txt = (
        f"E2E: {latency_ms:.2f} ms | [P] Pause  [-/+] Speed  [V] Test Clip  [D] Demo"
        if latency_ms is not None
        else "[P] Pause  [-/+] Speed  [V] Verify Real Test Clip  [D] Manual Demo"
    )
    cv2.putText(canvas, footer_txt, (14, 551), cv2.FONT_HERSHEY_SIMPLEX, 0.41, (165, 190, 220), 1)
    return canvas


def run_verify_render(
    isl_ckpt: Path,
    asl_ckpt: Path,
    config_path: Path = Path("configs/concept_map.json"),
) -> None:
    """Verify the 2.5D bot on WE (45.npy), gloss_to_english(), and both full mode layouts."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    concepts = json.loads(config_path.read_text(encoding="utf-8"))
    by_gloss = {c["gloss"].upper(): (int(c["concept_id"]), c["gloss"].upper(), c["pos_tag"].upper()) for c in concepts}
    challenges = load_challenge_phrases()

    # 1. Verify exact concept_id lookup & gloss_to_english()
    assert by_gloss["WE"][0] == 45, f"Expected WE=45, got {by_gloss['WE']}"
    assert by_gloss["PAINT"][0] == 30, f"Expected PAINT=30, got {by_gloss['PAINT']}"

    e1 = gloss_to_english([by_gloss[w] for w in ["WE", "HOUSE", "PAINT"]], source_lang="isl")
    e2 = gloss_to_english([by_gloss[w] for w in ["SHE", "BIG", "DOOR", "LOCK"]], source_lang="isl")
    e3 = gloss_to_english([by_gloss[w] for w in ["YOU", "GOOD", "BOOK", "SIGN"]], source_lang="isl")
    e4 = gloss_to_english([by_gloss[w] for w in ["BROTHER", "NEW", "CAR", "DREAM"]], source_lang="isl")
    print(f"[VERIFY ENGLISH] WE HOUSE PAINT     -> {e1}")
    print(f"[VERIFY ENGLISH] SHE BIG DOOR LOCK  -> {e2}")
    print(f"[VERIFY ENGLISH] YOU GOOD BOOK SIGN -> {e3}")
    print(f"[VERIFY ENGLISH] BROTHER NEW CAR DREAM -> {e4}")
    assert e1 == "We paint the house.", e1
    assert e2 == "She locks the big door.", e2

    # 2. Render 2.5D/3D-shaded bot explicitly on WE (45.npy) -> debug_skeleton_check.png
    we_pose = load_canonical_pose(45, "isl")
    bot_we = render_bot_frame(
        vec_255=we_pose[15],
        header_text="REFERENCE (ISL): WE (#45)",
        header_bg=(32, 62, 92),
        subtitle_prefix="ACTIVE CHALLENGE WORD (1/3)",
        phrase_glosses=["WE"],
        active_word_idx=0,
        speed_text="Speed: 0.5x",
        status_badge="Canonical 45.npy (WE) -- 2.5D Articulated Signing Bot",
        status_badge_col=(105, 225, 255),
    )
    out_bot = Path("results/plots/debug_skeleton_check.png")
    out_bot.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_bot), bot_we)

    # 3. Render Mode 1 (Training) & Mode 2 (Communication) 1280x560 layout checks
    bg = np.full((480, 640, 3), (36, 42, 56), dtype=np.uint8)
    draw_framing_guide(bg)

    ch0 = challenges[0]
    left_m1 = compose_left_pane(
        display_frame=bg.copy(),
        app_mode="training",
        direction="isl_to_asl",
        left_ok=True,
        right_ok=True,
        auto_mode=False,
        show_debug_overlay=False,
        avg_fps=20.1,
        banner_text="READY -- Press [SPACE] to sign 'WE' (or [A] Auto)",
        banner_color=(145, 235, 190),
        rec_state="IDLE",
        progress_frac=None,
        gesture_hold_label="",
        gesture_hold_frac=0.0,
        gesture_hold_col=(80, 235, 145),
        flash_active=False,
        flash_text="",
        flash_color=(35, 165, 80),
        flash_icon="check",
        challenge_idx=0,
        challenge_total=len(challenges),
        challenge_words=ch0["isl_gloss"],
        challenge_step=0,
        phrase_tokens=[],
        english_sentence=e1,
        last_top3=[],
    )
    cv2.imwrite("results/plots/debug_mode1_training.png", np.concatenate([left_m1, bot_we], axis=1))

    toks = [by_gloss["WE"], by_gloss["HOUSE"], by_gloss["PAINT"]]
    reord = reorder_phrase(toks, direction="isl_to_asl")
    stitched, _ = stitch_poses_with_boundaries([t[0] for t in reord], target_lang="asl", transition_frames=6)
    left_m2 = compose_left_pane(
        display_frame=bg.copy(),
        app_mode="communication",
        direction="isl_to_asl",
        left_ok=True,
        right_ok=True,
        auto_mode=False,
        show_debug_overlay=False,
        avg_fps=20.4,
        banner_text="READY -- Press [SPACE] to record a sign (or [A] Auto)",
        banner_color=(145, 235, 190),
        rec_state="IDLE",
        progress_frac=None,
        gesture_hold_label="",
        gesture_hold_frac=0.0,
        gesture_hold_col=(80, 235, 145),
        flash_active=True,
        flash_text="RECOGNIZED: PAINT (93.8%)",
        flash_color=(35, 165, 80),
        flash_icon="check",
        challenge_idx=0,
        challenge_total=len(challenges),
        challenge_words=ch0["isl_gloss"],
        challenge_step=0,
        phrase_tokens=toks,
        english_sentence=gloss_to_english(toks, source_lang="isl"),
        last_top3=[(30, "PAINT", 0.938), (25, "LOCK", 0.019), (37, "SIGN", 0.011)],
        tts_enabled=True,
        transcript_log=[
            ("[ISL->ASL]", "We paint the house."),
            ("[ASL->ISL]", "She locks the big door."),
        ],
    )
    right_m2 = render_bot_frame(
        vec_255=stitched[50],
        header_text="TRANSLATION (ASL) -- Signing Bot",
        header_bg=(26, 68, 52),
        subtitle_prefix="TRANSLATION (ASL - SVO)",
        phrase_glosses=[t[1] for t in reord],
        active_word_idx=1,
        latency_ms=7.85,
        speed_text="Speed: 0.5x",
        status_badge="SOV -> SVO: WE HOUSE PAINT -> WE PAINT HOUSE",
        status_badge_col=(85, 245, 155),
    )
    cv2.imwrite("results/plots/debug_mode2_communication.png", np.concatenate([left_m2, right_m2], axis=1))

    # 4. Verify updated checkpoints load cleanly with architecture & hip-masking metadata
    isl_clf = SignClassifier(isl_ckpt, device)
    asl_clf = SignClassifier(asl_ckpt, device)
    print(
        f"[VERIFY] Loaded ISL ({isl_ckpt.name}, arch={isl_clf.arch}, hips_masked={isl_clf.hips_masked}) "
        f"& ASL ({asl_ckpt.name}, arch={asl_clf.arch}, vel={asl_clf.use_velocity}, accel={asl_clf.use_accel})"
    )
    print(f"[VERIFY] Saved bot + 2.2x magnifier check -> {out_bot}")


def _sample_benchmark_frames(max_frames: int = 12) -> List[np.ndarray]:
    """Load real 640x480 frames from an existing raw video (fallback to synthetic frames if absent)."""
    frames: List[np.ndarray] = []
    for root in (Path("data/raw_isl"), Path("data/raw_asl")):
        if not root.exists():
            continue
        for vid in sorted(root.rglob("*")):
            if vid.suffix.lower() not in (".mp4", ".mov", ".avi", ".mkv"):
                continue
            cap = cv2.VideoCapture(str(vid))
            while len(frames) < max_frames:
                ok, frm = cap.read()
                if not ok or frm is None:
                    break
                frames.append(cv2.resize(frm, (640, 480), interpolation=cv2.INTER_LINEAR))
            cap.release()
            if len(frames) >= max_frames:
                return frames
    if not frames:
        rng = np.random.default_rng(42)
        for _ in range(max_frames):
            frames.append(rng.integers(40, 180, size=(480, 640, 3), dtype=np.uint8))
    return frames


def run_headless_benchmark(
    isl_ckpt: Path,
    asl_ckpt: Path,
    device_str: str = "cuda",
    config_path: Path = Path("configs/concept_map.json"),
    num_passes: int = 100,
    out_path: Path = Path("results/smoothness_latency.json"),
) -> None:
    """Run 100 headless E2E inference passes on CUDA or CPU-Only and save to smoothness_latency.json."""
    if device_str == "cuda" and torch.cuda.is_available():
        device = torch.device("cuda")
        torch.cuda.reset_peak_memory_stats(device)
        hw_name = torch.cuda.get_device_name(device)
    else:
        device = torch.device("cpu")
        hw_name = "CPU-Only (0 MB GPU VRAM)"

    concepts = json.loads(config_path.read_text(encoding="utf-8"))
    by_gloss = {c["gloss"].upper(): (int(c["concept_id"]), c["gloss"].upper(), c["pos_tag"].upper()) for c in concepts}
    sample_tokens = [by_gloss[w] for w in ["WE", "PAINT", "RED", "HOUSE"]]

    isl_clf = SignClassifier(isl_ckpt, device)
    asl_clf = SignClassifier(asl_ckpt, device)
    frames = _sample_benchmark_frames(max_frames=12)

    # Real canonical sequence for realistic classifier & renderer timing
    seq_255 = load_canonical_pose(45, "isl")
    seq_126 = seq_255[:, 45:171].copy()

    mp_times: List[float] = []
    isl_inf_times: List[float] = []
    asl_inf_times: List[float] = []
    gram_times: List[float] = []
    stitch_times: List[float] = []
    render_times: List[float] = []

    print(
        f"\n=== HEADLESS E2E BENCHMARK ({num_passes} passes | device={device.type.upper()} | {hw_name}) ===\n"
        f"  ISL ckpt: {isl_ckpt} (arch={isl_clf.arch}, dim={isl_clf.input_dim})\n"
        f"  ASL ckpt: {asl_ckpt} (arch={asl_clf.arch}, dim={asl_clf.input_dim})"
    )

    with mp.solutions.holistic.Holistic(
        static_image_mode=False,
        model_complexity=1,
        refine_face_landmarks=False,
        min_detection_confidence=0.30,
        min_tracking_confidence=0.30,
    ) as holistic:
        # Warmup passes
        for i in range(10):
            _ = extract_frame_with_results(frames[i % len(frames)], holistic)
            _ = isl_clf.predict_probs(seq_126, seq_255)
            _ = asl_clf.predict_probs(seq_126, seq_255)
        if device.type == "cuda":
            torch.cuda.synchronize(device)

        for i in range(num_passes):
            frm = frames[i % len(frames)]

            t0 = time.perf_counter()
            _ = extract_frame_with_results(frm, holistic)
            mp_times.append((time.perf_counter() - t0) * 1000.0)

            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            _ = isl_clf.predict_probs(seq_126, seq_255)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            isl_inf_times.append((time.perf_counter() - t0) * 1000.0)

            t0 = time.perf_counter()
            _ = asl_clf.predict_probs(seq_126, seq_255)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            asl_inf_times.append((time.perf_counter() - t0) * 1000.0)

            t0 = time.perf_counter()
            reordered = reorder_phrase(sample_tokens, direction="asl_to_isl")
            gram_times.append((time.perf_counter() - t0) * 1000.0)

            t0 = time.perf_counter()
            stitched, _ = stitch_poses_with_boundaries([t[0] for t in reordered], target_lang="isl", transition_frames=6)
            stitch_times.append((time.perf_counter() - t0) * 1000.0)

            t0 = time.perf_counter()
            _ = render_bot_frame(
                vec_255=stitched[i % len(stitched)],
                phrase_glosses=[t[1] for t in reordered],
                active_word_idx=0,
            )
            render_times.append((time.perf_counter() - t0) * 1000.0)

    peak_vram_mb = (
        torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
    )
    mp_ms = float(np.mean(mp_times))
    isl_ms = float(np.mean(isl_inf_times))
    asl_ms = float(np.mean(asl_inf_times))
    clf_ms = 0.5 * (isl_ms + asl_ms)
    gram_ms = float(np.mean(gram_times))
    stitch_ms = float(np.mean(stitch_times))
    render_ms = float(np.mean(render_times))
    phrase_e2e_ms = clf_ms + gram_ms + stitch_ms + render_ms
    total_e2e_ms = mp_ms + phrase_e2e_ms
    per_frame_ms = mp_ms + render_ms
    live_fps = 1000.0 / max(per_frame_ms, 1e-6)
    playback_fps = 1000.0 / max(render_ms, 1e-6)

    entry = {
        "num_passes": num_passes,
        "device": device.type,
        "gpu_name": hw_name,
        "peak_vram_mb": round(peak_vram_mb, 2),
        "isl_checkpoint": str(isl_ckpt).replace("\\", "/"),
        "isl_arch": isl_clf.arch,
        "asl_checkpoint": str(asl_ckpt).replace("\\", "/"),
        "asl_arch": asl_clf.arch,
        "mediapipe_frame_ms": round(mp_ms, 3),
        "bilstm_inference_ms": round(clf_ms, 3),
        "isl_inference_ms": round(isl_ms, 3),
        "asl_inference_ms": round(asl_ms, 3),
        "grammar_reorder_ms": round(gram_ms, 4),
        "pose_stitch_ms": round(stitch_ms, 3),
        "skeleton_render_ms": round(render_ms, 3),
        "phrase_trigger_e2e_ms": round(phrase_e2e_ms, 3),
        "total_e2e_ms": round(total_e2e_ms, 3),
        "per_frame_loop_ms": round(per_frame_ms, 3),
        "live_fps": round(live_fps, 2),
        "playback_render_fps": round(playback_fps, 1),
    }

    existing = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}
    existing[f"latency_{device.type}"] = entry
    if device.type == "cuda":
        existing["latency"] = entry
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(existing, indent=2) + "\n", encoding="utf-8")

    print(
        f"  MediaPipe (640x480) : {mp_ms:.3f} ms\n"
        f"  Classifier Avg      : {clf_ms:.3f} ms (ISL={isl_ms:.3f} ms, ASL={asl_ms:.3f} ms)\n"
        f"  Grammar Reorder     : {gram_ms:.4f} ms\n"
        f"  Cubic-Spline Stitch : {stitch_ms:.3f} ms\n"
        f"  2.5D Bot + 2.2x Mag : {render_ms:.3f} ms ({playback_fps:.1f} FPS)\n"
        f"  Phrase Translate E2E: {phrase_e2e_ms:.3f} ms | Full Frame+Translate: {total_e2e_ms:.3f} ms\n"
        f"  Live Loop FPS       : {live_fps:.2f} FPS | Peak GPU VRAM: {peak_vram_mb:.2f} MB\n"
        f"  Saved to            : {out_path} (key='latency_{device.type}')"
    )


def run_live_webcam(
    isl_ckpt: Path,
    asl_ckpt: Path,
    config_path: Path = Path("configs/concept_map.json"),
    camera_index: int = 0,
) -> None:
    """Launch lightweight .npy-only Two-Mode 1280x560 ASL <-> ISL Live Translator."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    concepts = sorted(json.loads(config_path.read_text(encoding="utf-8")), key=lambda x: int(x["concept_id"]))
    id_to_pos: Dict[int, str] = {int(c["concept_id"]): c["pos_tag"].upper() for c in concepts}
    by_gloss: Dict[str, Tuple[int, str, str]] = {
        c["gloss"].upper(): (int(c["concept_id"]), c["gloss"].upper(), c["pos_tag"].upper())
        for c in concepts
    }

    isl_clf = SignClassifier(isl_ckpt, device)
    asl_clf = SignClassifier(asl_ckpt, device)
    challenges = load_challenge_phrases()
    test_clips = load_heldout_test_clips(config_path)

    print(f"[MODEL] ISL: {isl_ckpt} (arch={isl_clf.arch}, mode={isl_clf.mode}, dim={isl_clf.input_dim}, hips_masked={isl_clf.hips_masked})")
    print(f"[MODEL] ASL: {asl_ckpt} (arch={asl_clf.arch}, mode={asl_clf.mode}, dim={asl_clf.input_dim}, vel={asl_clf.use_velocity}, accel={asl_clf.use_accel})")

    cap, used_idx, backend_name = open_webcam(camera_index)

    # Modes: "training" (default) | "communication" toggled with [M]
    app_mode = "training"
    direction = "isl_to_asl"  # Default ISL->ASL (95%+); TAB flips ASL->ISL
    auto_mode = False
    show_debug_overlay = True  # Clean live body + 21-pt L/R hands + face NMM ON by default in BOTH modes ([K] toggles)

    rec_state = "IDLE"
    state_t0 = 0.0
    ep_126: List[np.ndarray] = []
    ep_255: List[np.ndarray] = []
    ep_lok: List[bool] = []
    ep_rok: List[bool] = []

    auto_pre_buf: deque = deque(maxlen=AUTO_START_FRAMES)
    hands_up_streak = 0
    hands_down_since: Optional[float] = None
    hands_rested_since: Optional[float] = time.perf_counter()
    auto_armed = True
    post_sign_cooldown_until: float = 0.0

    # Strictly locked Training Mode state (ONLY changes on explicit match or N/B/R/TAB)
    challenge_idx = 0
    challenge_step = 0
    challenge_ref_seq: Optional[np.ndarray] = None
    challenge_ref_cid: int = -1
    challenge_ref_pos: float = 0.0

    # Communication Mode buffer & Two-Way Transcript Log (starts EMPTY)
    phrase_tokens: List[Tuple[int, str, str]] = []
    last_top3: List[Tuple[int, str, float]] = []
    last_comm_capture_t: float = 0.0
    transcript_log: deque = deque(maxlen=4)
    tts_enabled: bool = False
    tts_worker = OfflineTTSWorker()

    flash_text = ""
    flash_color: Tuple[int, int, int] = (35, 165, 80)
    flash_icon = "check"
    flash_until = 0.0

    # Right-pane playback state
    playback_seq: Optional[np.ndarray] = None
    playback_spans: List[Tuple[int, int]] = []
    playback_glosses: List[str] = []
    playback_header: Optional[str] = None
    playback_header_bg: Tuple[int, int, int] = (26, 68, 52)
    playback_pos: float = 0.0
    speed_idx: int = DEFAULT_SPEED_IDX
    paused: bool = False
    last_e2e_ms: Optional[float] = None
    right_badge = ""
    right_badge_col: Tuple[int, int, int] = (85, 245, 155)

    undo_hold_start: Optional[float] = None
    send_hold_start: Optional[float] = None
    gesture_cooldown_until: float = 0.0

    fps_window: deque = deque(maxlen=25)
    prev_loop_t = time.perf_counter()

    def src_lang() -> str:
        return "asl" if direction == "asl_to_isl" else "isl"

    def tgt_lang() -> str:
        return "isl" if direction == "asl_to_isl" else "asl"

    def active_clf() -> SignClassifier:
        return asl_clf if direction == "asl_to_isl" else isl_clf

    def current_challenge_words() -> List[str]:
        key = "asl_gloss" if direction == "asl_to_isl" else "isl_gloss"
        return list(challenges[challenge_idx][key])

    def set_flash(msg: str, bg: Tuple[int, int, int], icon: str = "check", duration: float = CONFIRM_FLASH_SEC) -> None:
        nonlocal flash_text, flash_color, flash_icon, flash_until
        flash_text = msg
        flash_color = bg
        flash_icon = icon
        flash_until = time.perf_counter() + duration

    def clear_episode() -> None:
        ep_126.clear()
        ep_255.clear()
        ep_lok.clear()
        ep_rok.clear()

    def load_active_challenge_reference() -> None:
        nonlocal challenge_ref_seq, challenge_ref_cid, challenge_ref_pos
        words = current_challenge_words()
        if 0 <= challenge_step < len(words):
            word = words[challenge_step]
            cid = int(by_gloss[word][0])
            challenge_ref_cid = cid
            challenge_ref_seq = load_canonical_pose(cid, src_lang())
            challenge_ref_pos = 0.0
            print(f"[TRAINING REF] Loaded {src_lang().upper()} '{word}' -> data/canonical_poses/{src_lang()}/{cid}.npy")
        else:
            challenge_ref_seq = None
            challenge_ref_cid = -1

    def play_translation(tokens: List[Tuple[int, str, str]], header_title: str, badge: str = "", badge_col: Tuple[int, int, int] = (85, 245, 155)) -> None:
        nonlocal playback_seq, playback_spans, playback_glosses, playback_header, playback_header_bg
        nonlocal playback_pos, paused, last_e2e_ms, right_badge, right_badge_col
        if not tokens:
            return
        t0 = time.perf_counter()
        reordered = reorder_phrase(tokens, direction=direction)
        cids = [tok[0] for tok in reordered]
        seq, spans = stitch_poses_with_boundaries(cids, target_lang=tgt_lang(), transition_frames=6)
        last_e2e_ms = (time.perf_counter() - t0) * 1000.0
        playback_seq = seq
        playback_spans = spans
        playback_glosses = [tok[1] for tok in reordered]
        playback_header = header_title
        playback_header_bg = (26, 68, 52)
        playback_pos = 0.0
        paused = False
        right_badge = badge
        right_badge_col = badge_col
        print(
            f"[TRANSLATE {direction.upper()}] '{' '.join(t[1] for t in tokens)}' ==> "
            f"'{' '.join(playback_glosses)}' ({len(seq)}f @ {SPEED_LEVELS[speed_idx]}x, {last_e2e_ms:.2f} ms)"
        )

    def perform_undo(via_gesture: bool = False) -> None:
        nonlocal last_top3, playback_seq, playback_glosses, right_badge
        if app_mode != "communication" or not phrase_tokens:
            return
        removed = phrase_tokens.pop()
        last_top3 = []
        prefix = "GESTURE UNDO" if via_gesture else "UNDO"
        set_flash(f'{prefix}: Removed "{removed[1]}" -- Ready to re-sign', (45, 95, 195), icon="undo")
        if phrase_tokens:
            play_translation(phrase_tokens, f"TRANSLATION ({tgt_lang().upper()}) -- Signing Bot", badge=f"Removed '{removed[1]}'")
        else:
            playback_seq = None
            playback_glosses = []
            right_badge = ""

    def log_and_speak_turn(tokens: List[Tuple[int, str, str]]) -> str:
        eng = gloss_to_english(tokens, source_lang=src_lang())
        if eng:
            dir_tag = f"[{src_lang().upper()}->{tgt_lang().upper()}]"
            entry = (dir_tag, eng)
            if not transcript_log or transcript_log[-1] != entry:
                transcript_log.append(entry)
            if tts_enabled:
                tts_worker.speak(eng)
        return eng

    def finalize_episode(mode_label: str, is_auto: bool = False, timed_out: bool = False) -> None:
        nonlocal last_top3, challenge_step, post_sign_cooldown_until, auto_armed, hands_rested_since
        nonlocal last_comm_capture_t
        total_rec = len(ep_255)
        arr_126, arr_255, active_cnt = preprocess_episode(ep_126, ep_255, ep_lok, ep_rok, target_frames=30)
        clear_episode()

        now_fin = time.perf_counter()
        post_sign_cooldown_until = now_fin + POST_SIGN_COOLDOWN_SEC
        auto_armed = False
        hands_rested_since = None

        active_ratio = float(active_cnt) / float(max(1, total_rec))
        if arr_126 is None or arr_255 is None or active_ratio < 0.50:
            set_flash(
                "LOW HAND TRACKING -- Move hands inside frame and retry",
                (40, 65, 210),
                icon="cross",
                duration=2.0,
            )
            print(
                f"[{mode_label}] LOW HAND TRACKING: {active_cnt}/{total_rec} active frames "
                f"({active_ratio*100:.1f}% < 50%) -- retry with hands clearly inside frame."
            )
            return

        clf = active_clf()
        top3 = clf.predict_topk(arr_126, arr_255, k=3)
        cid, gloss, conf = top3[0]
        top3_str = " | ".join(f"#{i+1} {g} ({c*100:.1f}%)" for i, (_, g, c) in enumerate(top3))

        # 51st class IDLE / NON-SIGN rejection (seamless for both 50-class & 51-class checkpoints)
        if (clf.idle_class_id is not None and cid == clf.idle_class_id) or gloss.upper() == "IDLE":
            set_flash(
                "IDLE / NON-SIGN DETECTED -- Ready",
                (115, 95, 45),
                icon="cross",
                duration=1.4,
            )
            print(f"[{mode_label}] REJECTED CLASS #50 IDLE ({conf*100:.1f}%) | {top3_str}")
            return

        # Guardrail 1: Reject unclear / low-confidence captures in Communication Mode (< 40%)
        if app_mode == "communication" and conf < COMM_MIN_CONF:
            set_flash(
                f"UNCLEAR SIGN ({gloss} {conf*100:.0f}% < 40%) -- Please sign again",
                (20, 125, 225),  # Orange warning banner (BGR)
                icon="cross",
                duration=1.8,
            )
            print(f"[{mode_label}] REJECTED UNCLEAR SIGN: {top3_str} (< {COMM_MIN_CONF*100:.0f}% threshold)")
            return

        if is_auto and conf < AUTO_MIN_CONF:
            reason = "timeout " if timed_out else ""
            set_flash(f"Auto ignored ({reason}{gloss} {conf*100:.0f}% < 55%) -- rest hands", (55, 70, 120), icon="cross", duration=1.4)
            return

        # Guardrail 3: Prevent accidental back-to-back duplicate spam in Auto Mode (< 2.5s)
        if (
            is_auto
            and app_mode == "communication"
            and phrase_tokens
            and phrase_tokens[-1][1] == gloss
            and (now_fin - last_comm_capture_t) < AUTO_DUP_SUPPRESS_SEC
        ):
            set_flash(
                f"Auto skipped duplicate '{gloss}' (< {AUTO_DUP_SUPPRESS_SEC:.1f}s)",
                (55, 85, 145),
                icon="cross",
                duration=1.2,
            )
            print(f"[{mode_label}] SUPPRESSED DUPLICATE '{gloss}' ({now_fin - last_comm_capture_t:.2f}s < {AUTO_DUP_SUPPRESS_SEC:.1f}s)")
            return

        last_top3 = top3

        if app_mode == "training":
            words = current_challenge_words()
            if challenge_step >= len(words):
                return  # Locked completed until user presses N, B, or R
            target_word = words[challenge_step]
            top2_glosses = [g for _, g, _ in top3[:2]]
            if target_word in top2_glosses:
                matched_conf = next(c for _, g, c in top3[:2] if g == target_word)
                challenge_step += 1
                print(f"[TRAINING MATCH] Target='{target_word}' ({matched_conf*100:.1f}%) | {top3_str}")
                if challenge_step >= len(words):
                    set_flash("PHRASE COMPLETE -- TRANSLATED!", (30, 165, 80), icon="check", duration=2.5)
                    full_tokens = [by_gloss[w] for w in words]
                    play_translation(
                        full_tokens,
                        f"PHRASE COMPLETE -- {tgt_lang().upper()} BOT",
                        badge=f"PHRASE COMPLETE -- TRANSLATED! ({' '.join(words)})",
                        badge_col=(85, 250, 155),
                    )
                else:
                    nxt = words[challenge_step]
                    set_flash(f"VERIFIED: {target_word} ({matched_conf*100:.0f}%) -- Next: {nxt}", (35, 165, 80), icon="check")
                    load_active_challenge_reference()
            else:
                set_flash(f"TRY AGAIN: Got {gloss} ({conf*100:.0f}%) -- Target: '{target_word}'", (40, 65, 205), icon="cross", duration=1.8)
                print(f"[TRAINING MISMATCH] Target='{target_word}' | {top3_str}")
        else:
            phrase_tokens.append((cid, gloss, id_to_pos[cid]))
            last_comm_capture_t = now_fin
            set_flash(f"RECOGNIZED: {gloss} ({conf*100:.1f}%)", (35, 165, 80), icon="check")
            print(f"[{mode_label} -> {direction.upper()}] {top3_str} ==> Appended '{gloss}'")
            play_translation(
                phrase_tokens,
                f"TRANSLATION ({tgt_lang().upper()}) -- Signing Bot",
                badge=f"Captured #{len(phrase_tokens)}: {gloss} ({conf*100:.1f}%)",
            )

    def trigger_verify_test_clip() -> None:
        nonlocal last_top3
        sl = src_lang()
        pool = test_clips.get(sl, [])
        if not pool:
            return
        item = random.choice(pool)
        top3 = active_clf().predict_topk(np.load(item["hands_path"]), np.load(item["full_path"]), k=3)
        last_top3 = top3
        pred_cid, pred_gloss, pred_conf = top3[0]
        is_match = pred_gloss == item["gloss"]
        badge = f"TEST CLIP GT: {item['gloss']} | Pred: {pred_gloss} ({pred_conf*100:.1f}%) {'[MATCH]' if is_match else '[MISS]'}"
        set_flash(badge, (35, 165, 80) if is_match else (40, 65, 205), icon="check" if is_match else "cross", duration=2.0)
        print(f"[VERIFY {sl.upper()}] {item['rel_path']} -> {badge}")
        if app_mode == "communication":
            play_translation(
                [(pred_cid, pred_gloss, id_to_pos[pred_cid])],
                f"TEST CLIP -> {tgt_lang().upper()} BOT",
                badge=badge,
                badge_col=(85, 250, 155) if is_match else (95, 125, 255),
            )

    load_active_challenge_reference()

    print("\n=== LIGHTWEIGHT .NPY TWO-MODE TRANSLATOR CONTROLS ===")
    print("  [M]         Toggle Mode 1: TRAINING MODE  <->  Mode 2: COMMUNICATION MODE")
    print("  [SPACE]     Start/Stop Toggle Recording (press once to START, again to STOP & classify; max 4.5s)")
    print("  [N / B]     (Training Mode) Next / Previous Target Phrase Challenge")
    print("  [R]         Training: Reset phrase | Comm: Re-record last word")
    print("  [1 / 2 / 3] (Comm Mode) Swap last word to Top-1 / Top-2 / Top-3")
    print("  [BACKSPACE] (Comm Mode) Undo last word (or hold Crossed-Wrists 0.7s)")
    print("  [ENTER]     (Comm Mode) Translate full sentence (or hold Thumbs-Up 0.7s)")
    print("  [K]         Toggle debug MediaPipe skeleton overlay on webcam (default ON)")
    print("  [T]         Toggle offline Text-to-Speech (pyttsx3 daemon thread, 0 MB VRAM)")
    print("  [A]         Toggle opt-in Auto Mode | [TAB] Flip ISL <-> ASL | [V] Test clip")
    print("  [P]         Pause/Resume bot | [- / +] Speed (default 0.5x) | [C] Clear | [Q] Quit\n")

    with mp.solutions.holistic.Holistic(
        static_image_mode=False,
        model_complexity=1,
        refine_face_landmarks=False,
        min_detection_confidence=0.30,
        min_tracking_confidence=0.30,
    ) as holistic:
        while True:
            now = time.perf_counter()
            dt = min(0.1, max(0.0, now - prev_loop_t))
            prev_loop_t = now

            ok, raw_frame = cap.read()
            if not ok or raw_frame is None:
                continue

            # Full 640x480 un-flipped frame directly into MediaPipe Holistic (min_conf=0.30)
            raw_640 = cv2.resize(raw_frame, (640, 480), interpolation=cv2.INTER_LINEAR)
            v126, v255, left_ok, right_ok, results = extract_frame_with_results(raw_640, holistic)
            v255 = mask_hip_landmarks(v255, "full")

            # Guardrail 2: Detect control gestures BEFORE Auto-Mode so Thumbs-Up / Crossed-Wrists never trigger Auto-Recording
            is_crossed_wrists = detect_crossed_wrists(v126, left_ok, right_ok)
            is_thumbs_up = detect_thumbs_up(v126, left_ok, right_ok)
            control_gesture_active = is_crossed_wrists or is_thumbs_up

            # 1. Episode Recorder State Machine
            banner_text = ""
            banner_color = (145, 235, 190)
            progress_frac: Optional[float] = None

            if not auto_mode:
                if rec_state == "IDLE":
                    if app_mode == "training" and challenge_step < len(current_challenge_words()):
                        w_act = current_challenge_words()[challenge_step]
                        banner_text = f"READY -- Press [SPACE] to start signing '{w_act}' (or [A] Auto)"
                    else:
                        banner_text = "READY -- Press [SPACE] to start signing (or [A] Auto)"
                    banner_color = (145, 235, 190)
                elif rec_state == "RECORDING":
                    elapsed = now - state_t0
                    progress_frac = min(1.0, elapsed / MANUAL_MAX_RECORD_SEC)
                    ep_126.append(v126)
                    ep_255.append(v255)
                    ep_lok.append(left_ok)
                    ep_rok.append(right_ok)
                    banner_text = f"REC {elapsed:.1f}s / {MANUAL_MAX_RECORD_SEC:.1f}s -- Press [SPACE] when done"
                    banner_color = (85, 95, 255)
                    if elapsed >= MANUAL_MAX_RECORD_SEC:
                        rec_state = "IDLE"
                        progress_frac = None
                        finalize_episode("SPACE EPISODE", is_auto=False)
            else:
                in_zone = is_hand_in_signing_zone(v126, left_ok, right_ok)
                if control_gesture_active:
                    # Immediately cancel/suppress Auto-Mode recording while holding Thumbs-Up or Crossed-Wrists
                    if rec_state == "AUTO_RECORDING":
                        rec_state = "AUTO_IDLE"
                        clear_episode()
                        hands_down_since = None
                        progress_frac = None
                        auto_armed = False
                        hands_rested_since = None
                    hands_up_streak = 0
                    auto_pre_buf.clear()
                    banner_text = "CONTROL GESTURE ACTIVE -- Auto-recording suppressed"
                    banner_color = (90, 225, 255)
                elif rec_state == "AUTO_IDLE":
                    if not in_zone:
                        if hands_rested_since is None:
                            hands_rested_since = now
                        elif (now - hands_rested_since) >= AUTO_REST_BEFORE_START_SEC:
                            auto_armed = True
                    else:
                        hands_rested_since = None

                    gest_active = (undo_hold_start is not None) or (send_hold_start is not None)
                    if now < post_sign_cooldown_until:
                        banner_text = f"AUTO COOLDOWN ({post_sign_cooldown_until - now:.1f}s) -- drop hands"
                        banner_color = (160, 185, 215)
                        hands_up_streak = 0
                        auto_pre_buf.clear()
                    elif not auto_armed:
                        banner_text = "AUTO WAITING -- Drop/rest hands 0.8s before next sign"
                        banner_color = (90, 210, 255)
                        hands_up_streak = 0
                        auto_pre_buf.clear()
                    else:
                        banner_text = "AUTO ARMED -- Raise hands to sign (drop to finish)"
                        banner_color = (145, 235, 190)
                        if in_zone and not gest_active and now >= gesture_cooldown_until:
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
                    banner_text = f"AUTO RECORDING... {elapsed:.1f}s / {AUTO_MAX_RECORD_SEC:.1f}s (drop hands)"
                    banner_color = (85, 95, 255)

                    if in_zone:
                        hands_down_since = None
                    elif hands_down_since is None:
                        hands_down_since = now

                    timed_out = elapsed >= AUTO_MAX_RECORD_SEC
                    dropped = hands_down_since is not None and (now - hands_down_since) >= AUTO_STOP_DOWN_SEC
                    if timed_out or dropped:
                        rec_state = "AUTO_IDLE"
                        hands_up_streak = 0
                        hands_down_since = None
                        progress_frac = None
                        if len(ep_255) >= AUTO_MIN_FRAMES:
                            finalize_episode("AUTO EPISODE", is_auto=True, timed_out=timed_out)
                        else:
                            clear_episode()
                            auto_armed = False
                            hands_rested_since = None
                            post_sign_cooldown_until = now + 1.0

            # 2. Hands-Free Gesture Controls (Communication Mode only, when NOT recording)
            is_recording_active = rec_state in ("COUNTDOWN", "RECORDING", "AUTO_RECORDING")
            gesture_hold_label = ""
            gesture_hold_frac = 0.0
            gesture_hold_col = (80, 235, 145)

            if app_mode == "communication" and not is_recording_active and phrase_tokens and now >= gesture_cooldown_until:
                if is_crossed_wrists:
                    send_hold_start = None
                    undo_hold_start = undo_hold_start or now
                    held = now - undo_hold_start
                    gesture_hold_frac = min(1.0, held / GESTURE_HOLD_SEC)
                    gesture_hold_label = f"HOLD CROSSED WRISTS TO UNDO... {gesture_hold_frac*100:.0f}%"
                    gesture_hold_col = (75, 130, 255)
                    if held >= GESTURE_HOLD_SEC:
                        undo_hold_start = None
                        gesture_cooldown_until = now + GESTURE_COOLDOWN_SEC
                        auto_armed = False
                        hands_rested_since = None
                        post_sign_cooldown_until = now + POST_SIGN_COOLDOWN_SEC
                        perform_undo(via_gesture=True)
                elif is_thumbs_up:
                    undo_hold_start = None
                    send_hold_start = send_hold_start or now
                    held = now - send_hold_start
                    gesture_hold_frac = min(1.0, held / GESTURE_HOLD_SEC)
                    gesture_hold_label = f"HOLD THUMBS-UP TO TRANSLATE... {gesture_hold_frac*100:.0f}%"
                    gesture_hold_col = (75, 240, 140)
                    if held >= GESTURE_HOLD_SEC:
                        send_hold_start = None
                        gesture_cooldown_until = now + GESTURE_COOLDOWN_SEC
                        auto_armed = False
                        hands_rested_since = None
                        post_sign_cooldown_until = now + POST_SIGN_COOLDOWN_SEC
                        eng_out = log_and_speak_turn(phrase_tokens)
                        set_flash("GESTURE SEND: Translating full sentence!", (35, 165, 80), icon="check")
                        play_translation(
                            phrase_tokens,
                            f"TRANSLATION ({tgt_lang().upper()}) -- Full Sentence",
                            badge=f"Translated: {eng_out}",
                        )
                else:
                    undo_hold_start = None
                    send_hold_start = None
            else:
                undo_hold_start = None
                send_hold_start = None

            # 3. Clean Webcam View (optional [K] debug skeleton overlay; clean raw webcam by default)
            if show_debug_overlay:
                draw_debug_mediapipe_overlay(raw_640, results)
            display_frame = cv2.flip(raw_640, 1)
            if app_mode == "training" or show_debug_overlay:
                draw_framing_guide(display_frame)

            fps_window.append(time.perf_counter() - now)
            avg_fps = 1.0 / max(float(np.mean(fps_window)), 1e-6)

            ch_words = current_challenge_words()
            if app_mode == "training":
                eng_text = gloss_to_english([by_gloss[w] for w in ch_words], source_lang=src_lang())
            else:
                eng_text = gloss_to_english(phrase_tokens, source_lang=src_lang())

            left = compose_left_pane(
                display_frame=display_frame,
                app_mode=app_mode,
                direction=direction,
                left_ok=left_ok,
                right_ok=right_ok,
                auto_mode=auto_mode,
                show_debug_overlay=show_debug_overlay,
                avg_fps=avg_fps,
                banner_text=banner_text,
                banner_color=banner_color,
                rec_state=rec_state,
                progress_frac=progress_frac,
                gesture_hold_label=gesture_hold_label,
                gesture_hold_frac=gesture_hold_frac,
                gesture_hold_col=gesture_hold_col,
                flash_active=(now < flash_until),
                flash_text=flash_text,
                flash_color=flash_color,
                flash_icon=flash_icon,
                challenge_idx=challenge_idx,
                challenge_total=len(challenges),
                challenge_words=ch_words,
                challenge_step=challenge_step,
                phrase_tokens=phrase_tokens,
                english_sentence=eng_text,
                last_top3=last_top3,
                tts_enabled=tts_enabled,
                transcript_log=list(transcript_log),
            )

            # 4. Compose Right Pane (2.5D/3D-Shaded Articulated Bot)
            cur_speed = SPEED_LEVELS[speed_idx]
            cur_vec = None
            active_w = -1
            is_trans = False
            r_header = f"TRANSLATION ({tgt_lang().upper()}) -- Signing Bot"
            r_header_bg = (28, 34, 48)
            r_sub_prefix = f"TRANSLATION ({tgt_lang().upper()})"
            r_glosses = playback_glosses
            r_badge = right_badge
            r_badge_col = right_badge_col

            if app_mode == "training" and challenge_step < len(ch_words):
                if challenge_ref_seq is None:
                    load_active_challenge_reference()
                if challenge_ref_seq is not None:
                    if not paused:
                        challenge_ref_pos = (challenge_ref_pos + dt * 30.0 * cur_speed) % len(challenge_ref_seq)
                    cur_vec = challenge_ref_seq[int(challenge_ref_pos) % len(challenge_ref_seq)]
                    act_word = ch_words[challenge_step]
                    r_header = f"REFERENCE ({src_lang().upper()}): {act_word} (#{challenge_ref_cid})"
                    r_header_bg = (32, 62, 92)
                    r_sub_prefix = f"ACTIVE CHALLENGE WORD ({challenge_step+1}/{len(ch_words)})"
                    r_glosses = [act_word]
                    active_w = 0
                    r_badge = f"Watch bot sign '{act_word}', then press [SPACE] to attempt!"
                    r_badge_col = (105, 225, 255)
            elif playback_seq is not None and len(playback_seq) > 0:
                if not paused:
                    playback_pos = (playback_pos + dt * 30.0 * cur_speed) % len(playback_seq)
                p_idx = int(playback_pos) % len(playback_seq)
                cur_vec = playback_seq[p_idx]
                is_trans = any(s <= p_idx < e for s, e in playback_spans)
                active_w = min(len(playback_glosses) - 1, p_idx // 36)
                r_header = playback_header or r_header
                r_header_bg = playback_header_bg

            right = render_bot_frame(
                vec_255=cur_vec,
                width=PANE_W,
                height=PANE_H,
                header_text=r_header,
                header_bg=r_header_bg,
                subtitle_prefix=r_sub_prefix,
                phrase_glosses=r_glosses,
                active_word_idx=active_w,
                is_transition=is_trans,
                latency_ms=last_e2e_ms if (app_mode == "communication" or challenge_step >= len(ch_words)) else None,
                speed_text=f"Speed: {cur_speed}x",
                paused=paused,
                status_badge=r_badge,
                status_badge_col=r_badge_col,
            )

            combined = np.concatenate([left, right], axis=1)
            cv2.imshow(f"Bilateral ASL <-> ISL Signing Bot Translator (cam {used_idx}/{backend_name})", combined)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            elif key in (ord("m"), ord("M")):
                app_mode = "communication" if app_mode == "training" else "training"
                last_top3 = []
                rec_state = "AUTO_IDLE" if auto_mode else "IDLE"
                clear_episode()
                playback_seq = None
                playback_glosses = []
                right_badge = ""
                if app_mode == "training":
                    challenge_step = 0
                    load_active_challenge_reference()
                    set_flash("MODE 1: TRAINING / VERIFICATION MODE", (35, 115, 175), icon="check", duration=1.4)
                else:
                    set_flash("MODE 2: COMMUNICATION MODE (Clean Webcam)", (35, 145, 85), icon="check", duration=1.4)
            elif key in (ord("k"), ord("K")):
                show_debug_overlay = not show_debug_overlay
                print(f"[OVERLAY] Debug skeleton overlay: {'ON' if show_debug_overlay else 'OFF'}")
            elif key in (ord("t"), ord("T")):
                if not tts_worker.available:
                    set_flash("TTS unavailable (install pyttsx3)", (40, 85, 185), icon="cross")
                else:
                    tts_enabled = not tts_enabled
                    set_flash(
                        f"OFFLINE TTS: {'ENABLED' if tts_enabled else 'MUTED'} (0 MB VRAM)",
                        (35, 145, 95) if tts_enabled else (65, 75, 95),
                        icon="check",
                        duration=1.3,
                    )
                    print(f"[TTS] Offline speech: {'ON' if tts_enabled else 'OFF'}")
            elif key == 32:  # SPACE -> Start/Stop Toggle (max 4.5s)
                if auto_mode:
                    auto_mode = False
                    rec_state = "IDLE"
                    clear_episode()
                if rec_state == "RECORDING":
                    rec_state = "IDLE"
                    finalize_episode("SPACE EPISODE", is_auto=False)
                else:
                    rec_state = "RECORDING"
                    state_t0 = time.perf_counter()
                    clear_episode()
            elif key in (ord("n"), ord("N")):
                if app_mode == "training":
                    challenge_idx = (challenge_idx + 1) % len(challenges)
                    challenge_step = 0
                    last_top3 = []
                    playback_seq = None
                    playback_glosses = []
                    right_badge = ""
                    load_active_challenge_reference()
            elif key in (ord("b"), ord("B")):
                if app_mode == "training":
                    challenge_idx = (challenge_idx - 1) % len(challenges)
                    challenge_step = 0
                    last_top3 = []
                    playback_seq = None
                    playback_glosses = []
                    right_badge = ""
                    load_active_challenge_reference()
            elif key in (ord("r"), ord("R")):
                if app_mode == "training":
                    challenge_step = 0
                    last_top3 = []
                    playback_seq = None
                    playback_glosses = []
                    right_badge = ""
                    load_active_challenge_reference()
                    set_flash("Challenge reset -- ready for word 1!", (45, 110, 175), icon="undo")
                else:
                    if phrase_tokens:
                        phrase_tokens.pop()
                    auto_mode = False
                    rec_state = "RECORDING"
                    state_t0 = time.perf_counter()
                    clear_episode()
            elif key in (ord("a"), ord("A")):
                auto_mode = not auto_mode
                rec_state = "AUTO_IDLE" if auto_mode else "IDLE"
                hands_up_streak = 0
                hands_down_since = None
                hands_rested_since = time.perf_counter()
                auto_armed = False
                auto_pre_buf.clear()
                clear_episode()
            elif key in (ord("1"), ord("2"), ord("3")):
                if app_mode == "communication" and phrase_tokens:
                    pick = key - ord("1")
                    if pick < len(last_top3):
                        cid, gloss, conf = last_top3[pick]
                        if cid in id_to_pos and gloss.upper() != "IDLE":
                            phrase_tokens[-1] = (cid, gloss, id_to_pos[cid])
                            set_flash(f"SWAPPED TO #{pick+1}: {gloss} ({conf*100:.1f}%)", (42, 130, 175), icon="check")
                            play_translation(phrase_tokens, f"TRANSLATION ({tgt_lang().upper()}) -- Signing Bot", badge=f"Swapped to '{gloss}'")
            elif key == 8:  # BACKSPACE
                perform_undo(via_gesture=False)
            elif key in (13, 10):  # ENTER
                if app_mode == "communication":
                    if phrase_tokens:
                        eng_out = log_and_speak_turn(phrase_tokens)
                        play_translation(
                            phrase_tokens,
                            f"TRANSLATION ({tgt_lang().upper()}) -- Full Sentence",
                            badge=f"English: {eng_out}",
                        )
                    else:
                        set_flash("Buffer empty -- press [SPACE] to sign!", (50, 85, 145), icon="cross")
            elif key in (ord("v"), ord("V")):
                trigger_verify_test_clip()
            elif key in (ord("d"), ord("D")):
                app_mode = "communication"
                demo_glosses = ["WE", "PAINT", "RED", "HOUSE"] if direction == "asl_to_isl" else ["WE", "RED", "HOUSE", "PAINT"]
                phrase_tokens = [by_gloss[g] for g in demo_glosses]
                last_top3 = []
                eng_out = log_and_speak_turn(phrase_tokens)
                set_flash(f"MANUAL DEMO: {' '.join(demo_glosses)}", (45, 115, 175), icon="check")
                play_translation(
                    phrase_tokens,
                    f"TRANSLATION ({tgt_lang().upper()}) -- Demo Sentence",
                    badge=f"English: {eng_out}",
                )
            elif key == 9:  # TAB -> Flip ISL <-> ASL
                direction = "isl_to_asl" if direction == "asl_to_isl" else "asl_to_isl"
                phrase_tokens.clear()
                last_top3 = []
                challenge_step = 0
                playback_seq = None
                playback_glosses = []
                right_badge = ""
                rec_state = "AUTO_IDLE" if auto_mode else "IDLE"
                clear_episode()
                if app_mode == "training":
                    load_active_challenge_reference()
            elif key in (ord("p"), ord("P")):
                paused = not paused
            elif key in (ord("-"), ord("_"), ord("[")):
                speed_idx = max(0, speed_idx - 1)
            elif key in (ord("+"), ord("="), ord("]")):
                speed_idx = min(len(SPEED_LEVELS) - 1, speed_idx + 1)
            elif key in (ord("c"), ord("C")):
                phrase_tokens.clear()
                last_top3 = []
                challenge_step = 0
                playback_seq = None
                playback_glosses = []
                right_badge = ""
                playback_pos = 0.0
                paused = False
                last_e2e_ms = None
                rec_state = "AUTO_IDLE" if auto_mode else "IDLE"
                clear_episode()
                if app_mode == "training":
                    load_active_challenge_reference()

    tts_worker.close()
    cap.release()
    cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description="Lightweight .npy-Only Two-Mode ASL <-> ISL Translator.")
    parser.add_argument("--isl-ckpt", type=Path, default=None)
    parser.add_argument("--asl-ckpt", type=Path, default=None)
    parser.add_argument("--config", type=Path, default=Path("configs/concept_map.json"))
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument(
        "--base-model",
        action="store_true",
        help="Ignore checkpoints/{lang}_calibrated.pt and force the best/base pretrained model.",
    )
    parser.add_argument("--verify-render", action="store_true")
    parser.add_argument(
        "--benchmark-headless",
        action="store_true",
        help="Run 100 headless E2E inference passes and log latency/FPS to results/smoothness_latency.json.",
    )
    parser.add_argument(
        "--device",
        choices=["cuda", "cpu"],
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device for --benchmark-headless (cuda or cpu-only).",
    )
    parser.add_argument("--passes", type=int, default=100, help="Number of headless benchmark passes.")
    args = parser.parse_args()

    prefer_cal = not args.base_model
    isl_ckpt = args.isl_ckpt or select_best_checkpoint("isl", prefer_calibrated=prefer_cal)
    asl_ckpt = args.asl_ckpt or select_best_checkpoint("asl", prefer_calibrated=prefer_cal)

    if args.benchmark_headless:
        run_headless_benchmark(
            isl_ckpt=isl_ckpt,
            asl_ckpt=asl_ckpt,
            device_str=args.device,
            config_path=args.config,
            num_passes=args.passes,
        )
    elif args.verify_render:
        run_verify_render(isl_ckpt=isl_ckpt, asl_ckpt=asl_ckpt, config_path=args.config)
    else:
        run_live_webcam(
            isl_ckpt=isl_ckpt,
            asl_ckpt=asl_ckpt,
            config_path=args.config,
            camera_index=args.camera,
        )


if __name__ == "__main__":
    main()

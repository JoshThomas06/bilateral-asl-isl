"""Module 6: Two-Mode Live Bidirectional ASL <-> ISL Translator (Training & Communication).

Two distinct modes toggled anytime with the [M] key:
  1. MODE 1 — TRAINING / VERIFICATION MODE (Default):
     - Displays a Target Phrase Challenge from `configs/grammar_test_phrases.json`
       (`N` / `B` cycles through 5 built-in phrases) as color-coded word pills:
         * Completed words: bright GREEN with checkmark
         * Active word to sign: bright YELLOW/CYAN (`> WORD <`)
         * Upcoming words: muted gray
     - Right pane loops the source-language canonical reference skeleton for the
       active word at readable 0.5x speed.
     - Recording (`SPACE`) checks if Top-1 or Top-2 matches the active word, marks
       it GREEN, advances, and upon completing all words automatically plays the
       full SVO<->SOV reordered + cubic-spline stitched target-language translation
       with a `PHRASE COMPLETE -- TRANSLATED!` banner.
  2. MODE 2 — COMMUNICATION MODE:
     - Distraction-free live translator: Left pane shows webcam + clean skeleton +
       confirmed input (`YOU SIGNED (<SRC>): ...`) + Top-3 swap chips (`1/2/3`,
       `R` re-record, `BACKSPACE` or Crossed-Wrists `0.7s` undo).
     - Right pane shows dedicated live translation output (`TRANSLATION (<TGT>): ...`)
       and plays the smooth spline-stitched target skeleton immediately after each
       word or on `ENTER` / Thumbs-Up (`0.7s`).

Anti-Spam Capture Safeguards:
  - Defaults to MANUAL `SPACE` guided push-to-sign (`0.6s` countdown -> `2.2s` record).
  - Auto Mode (`A`, opt-in) requires: hands rested/dropped for >= 0.8s before re-arming,
    confidence >= 0.55 (discards noisy max-timeout clips < 0.55), and a 1.5s pacing
    cooldown after each sign.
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
load_canonical_pose = stitcher_mod.load_canonical_pose

# Left-pane clean pose edges (torso + arms ONLY)
RAW_TORSO_ARM_EDGES = [
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
    (11, 23), (12, 24), (23, 24),
]
RAW_TORSO_ARM_JOINTS = (11, 12, 13, 14, 15, 16)
RAW_RIGHT_BROW = [70, 63, 105, 66, 107]
RAW_LEFT_BROW = [336, 296, 334, 293, 300]
RAW_LIPS_LOOP = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 17]

# Right-pane 15 upper-body local edges
UPPER_BODY_EDGES = [
    (1, 2), (1, 3), (3, 5), (2, 4), (4, 6),
    (1, 13), (2, 14), (13, 14),
]
HAND_EDGES = list(mp.solutions.hands.HAND_CONNECTIONS)

SKELETON_CX = 320
SKELETON_CY = 285
SKELETON_SCALE = 105.0

SPEED_LEVELS = [0.25, 0.5, 0.6, 0.75, 1.0, 1.5]
DEFAULT_SPEED_IDX = 1  # 0.5x default for readable reference & target playback

# Episode recording & anti-spam Auto-Mode constants
MANUAL_COUNTDOWN_SEC = 0.6
MANUAL_RECORD_SEC = 2.2
AUTO_START_FRAMES = 4
AUTO_REST_BEFORE_START_SEC = 0.8
AUTO_STOP_DOWN_SEC = 0.7
AUTO_MAX_RECORD_SEC = 3.0
AUTO_MIN_FRAMES = 12
AUTO_MIN_CONF = 0.55
POST_SIGN_COOLDOWN_SEC = 1.5
SIGNING_ZONE_MAX_Y = 1.35

GESTURE_HOLD_SEC = 0.7
GESTURE_COOLDOWN_SEC = 1.4
CONFIRM_FLASH_SEC = 1.6

# 5 curated challenge phrase IDs from configs/grammar_test_phrases.json
CHALLENGE_PHRASE_IDS = [1, 18, 19, 20, 17]


def select_best_checkpoint(lang: str, metrics_path: Path = Path("results/recognition_metrics.json")) -> Path:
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
    """Load 5 built-in bilingual challenge phrases from grammar_test_phrases.json."""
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
    """Exact training-matched episode preprocessing (3-frame carry-forward + trim_idle + interp1d)."""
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
    """Hands-free UNDO gesture: both wrists crossed close together near chest level."""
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
    """Hands-free TRANSLATE/SEND gesture: clear thumbs-up on one hand."""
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


def _draw_hand_clean(frame_bgr: np.ndarray, hand_landmarks, line_col: Tuple[int, int, int], dot_col: Tuple[int, int, int]) -> None:
    if hand_landmarks is None:
        return
    h, w = frame_bgr.shape[:2]
    pts = [(int(round(lm.x * w)), int(round(lm.y * h))) for lm in hand_landmarks.landmark]
    for a, b in HAND_EDGES:
        cv2.line(frame_bgr, pts[a], pts[b], line_col, 2, cv2.LINE_AA)
    for pt in pts:
        cv2.circle(frame_bgr, pt, 3, dot_col, -1, cv2.LINE_AA)


def draw_live_mediapipe_overlay(frame_bgr: np.ndarray, results) -> None:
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

    _draw_hand_clean(frame_bgr, results.left_hand_landmarks, (60, 235, 115), (150, 255, 185))
    _draw_hand_clean(frame_bgr, results.right_hand_landmarks, (50, 165, 255), (145, 215, 255))

    if results.face_landmarks is not None:
        flms = results.face_landmarks.landmark
        for chain, is_closed in ((RAW_RIGHT_BROW, False), (RAW_LEFT_BROW, False), (RAW_LIPS_LOOP, True)):
            pts = np.array([[int(round(flms[i].x * w)), int(round(flms[i].y * h))] for i in chain], dtype=np.int32).reshape(-1, 1, 2)
            cv2.polylines(frame_bgr, [pts], isClosed=is_closed, color=(245, 195, 255), thickness=2, lineType=cv2.LINE_AA)


def draw_framing_guide(frame_bgr: np.ndarray) -> None:
    guide_col = (140, 165, 185)
    cx, head_cy, rx, ry = 320, 162, 48, 58
    for deg in range(0, 360, 15):
        rad = np.deg2rad(deg)
        cv2.circle(frame_bgr, (int(round(cx + rx * np.cos(rad))), int(round(head_cy + ry * np.sin(rad)))), 1, guide_col, -1, cv2.LINE_AA)
    sh_y = 252
    for x in range(185, 456, 14):
        cv2.line(frame_bgr, (x, sh_y), (min(455, x + 6), sh_y), guide_col, 1, cv2.LINE_AA)
    cv2.line(frame_bgr, (185, sh_y - 6), (185, sh_y + 12), guide_col, 1, cv2.LINE_AA)
    cv2.line(frame_bgr, (455, sh_y - 6), (455, sh_y + 12), guide_col, 1, cv2.LINE_AA)


def _project_points(pts_xyz: np.ndarray, cx: int = SKELETON_CX, cy: int = SKELETON_CY, scale: float = SKELETON_SCALE) -> np.ndarray:
    px = cx + pts_xyz[:, 0] * scale
    py = cy + pts_xyz[:, 1] * scale
    return np.stack([px, py], axis=-1).astype(np.int32)


def _draw_skeleton_bones(canvas: np.ndarray, vec_255: np.ndarray, cx: int, cy: int, scale: float) -> None:
    upper = vec_255[0:45].reshape(15, 3)
    l_hand = vec_255[45:108].reshape(21, 3)
    r_hand = vec_255[108:171].reshape(21, 3)
    face = vec_255[171:255].reshape(28, 3)

    u_px = _project_points(upper, cx=cx, cy=cy, scale=scale) if np.any(upper != 0.0) else None
    f_px = _project_points(face, cx=cx, cy=cy, scale=scale) if np.any(face != 0.0) else None

    if u_px is not None:
        sh_mid = ((u_px[1] + u_px[2]) // 2).astype(np.int32)
        neck_top = f_px[15] if f_px is not None else u_px[0]
        cv2.line(canvas, tuple(sh_mid), tuple(neck_top), (140, 155, 185), 2, cv2.LINE_AA)
        for a, b in UPPER_BODY_EDGES:
            cv2.line(canvas, tuple(u_px[a]), tuple(u_px[b]), (255, 220, 80), 4, cv2.LINE_AA)
        for idx in (1, 2, 3, 4, 5, 6):
            cv2.circle(canvas, tuple(u_px[idx]), 5, (255, 245, 160), -1, cv2.LINE_AA)

    if f_px is not None:
        for chain, is_closed in (
            ([0, 1, 2, 3, 4], False),
            ([5, 6, 7, 8, 9], False),
            ([10, 11], False),
            ([12, 13], False),
            (list(range(16, 28)), True),
        ):
            poly = f_px[chain].reshape(-1, 1, 2)
            cv2.polylines(canvas, [poly], isClosed=is_closed, color=(240, 195, 255), thickness=2, lineType=cv2.LINE_AA)
        for idx in (10, 11, 12, 13, 14, 15):
            cv2.circle(canvas, tuple(f_px[idx]), 2, (255, 235, 255), -1, cv2.LINE_AA)

    if np.any(l_hand != 0.0):
        lh_px = _project_points(l_hand, cx=cx, cy=cy, scale=scale)
        for a, b in HAND_EDGES:
            cv2.line(canvas, tuple(lh_px[a]), tuple(lh_px[b]), (75, 255, 125), 3, cv2.LINE_AA)
        for pt in lh_px:
            cv2.circle(canvas, tuple(pt), 3, (175, 255, 195), -1, cv2.LINE_AA)

    if np.any(r_hand != 0.0):
        rh_px = _project_points(r_hand, cx=cx, cy=cy, scale=scale)
        for a, b in HAND_EDGES:
            cv2.line(canvas, tuple(rh_px[a]), tuple(rh_px[b]), (55, 175, 255), 3, cv2.LINE_AA)
        for pt in rh_px:
            cv2.circle(canvas, tuple(pt), 3, (150, 220, 255), -1, cv2.LINE_AA)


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
    # Training mode props
    challenge_idx: int,
    challenge_total: int,
    challenge_words: List[str],
    challenge_step: int,
    # Communication mode props
    phrase_tokens: List[Tuple[int, str, str]],
    last_top3: List[Tuple[int, str, float]],
) -> np.ndarray:
    """Render the clean, zero-overlap 640x540 left pane for either Training or Communication mode."""
    src_lang = "ASL" if direction == "asl_to_isl" else "ISL"
    left = np.full((540, 640, 3), (20, 24, 34), dtype=np.uint8)
    left[0:480, 0:640] = display_frame

    # 1. Prominent Top Mode Tab Bar (y=0..32)
    cv2.rectangle(left, (0, 0), (640, 32), (16, 20, 30), -1)
    t1_bg = (165, 115, 25) if app_mode == "training" else (32, 38, 52)
    t2_bg = (45, 135, 78) if app_mode == "communication" else (32, 38, 52)
    t1_fg = (255, 255, 255) if app_mode == "training" else (150, 162, 182)
    t2_fg = (255, 255, 255) if app_mode == "communication" else (150, 162, 182)

    cv2.rectangle(left, (6, 4), (262, 28), t1_bg, -1)
    cv2.putText(left, "[M] 1: TRAINING MODE", (16, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.48, t1_fg, 2 if app_mode == "training" else 1)
    cv2.rectangle(left, (270, 4), (534, 28), t2_bg, -1)
    cv2.putText(left, "2: COMMUNICATION MODE", (282, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.48, t2_fg, 2 if app_mode == "communication" else 1)
    cv2.putText(left, f"{avg_fps:4.1f} FPS", (546, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (130, 245, 175), 2)

    # 2. Compact Status Strip (y=32..84)
    overlay = left.copy()
    cv2.rectangle(overlay, (0, 32), (640, 84), (20, 24, 36), -1)
    cv2.addWeighted(overlay, 0.80, left, 0.20, 0, left)

    dir_txt = "ASL -> ISL (SVO -> SOV)" if direction == "asl_to_isl" else "ISL -> ASL (SOV -> SVO)"
    lh_col = (80, 255, 120) if left_ok else (120, 125, 145)
    rh_col = (70, 185, 255) if right_ok else (120, 125, 145)
    cap_txt = "AUTO" if auto_mode else "MANUAL [SPACE]"
    cv2.putText(left, dir_txt, (12, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (110, 240, 200), 2)
    cv2.putText(left, f"L:{'OK' if left_ok else 'NO'}", (245, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.46, lh_col, 2)
    cv2.putText(left, f"R:{'OK' if right_ok else 'NO'}", (305, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.46, rh_col, 2)
    cv2.putText(left, f"| Cap: {cap_txt}", (368, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (215, 225, 242), 1)
    cv2.putText(left, banner_text[:68], (12, 74), cv2.FONT_HERSHEY_SIMPLEX, 0.48, banner_color, 2)

    # Active recording progress bar & frame border
    if progress_frac is not None:
        cv2.rectangle(left, (0, 80), (640, 86), (45, 45, 60), -1)
        cv2.rectangle(left, (0, 80), (int(640 * progress_frac), 86), (65, 75, 255), -1)
        cv2.rectangle(left, (2, 87), (638, 453), (65, 75, 255), 3)
    elif rec_state == "COUNTDOWN":
        cv2.rectangle(left, (2, 87), (638, 453), (70, 225, 255), 3)

    # Hands-free gesture hold bar OR flash banner (y=92..126)
    if gesture_hold_label:
        gy = 92
        cv2.rectangle(left, (16, gy), (624, gy + 32), (24, 30, 44), -1)
        cv2.rectangle(left, (16, gy), (16 + int(608 * gesture_hold_frac), gy + 32), gesture_hold_col, -1)
        cv2.rectangle(left, (16, gy), (624, gy + 32), (240, 248, 255), 1)
        cv2.putText(left, gesture_hold_label, (28, gy + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (15, 20, 28), 2)
    elif flash_active and flash_text:
        _draw_flash_banner(left, flash_text, flash_color, icon=flash_icon, y_top=92)

    # 3. Clean 3-Row Bottom Bar (y=454..540) — Zero Overlapping Text
    cv2.rectangle(left, (0, 454), (640, 540), (22, 27, 40), -1)
    cv2.line(left, (0, 454), (640, 454), (55, 65, 88), 1)

    if app_mode == "training":
        # Row 1 (y=460..488): Target Phrase Challenge Status Pills
        lbl = f"CHALLENGE ({challenge_idx+1}/{challenge_total}):"
        cv2.putText(left, lbl, (10, 479), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (185, 200, 222), 1)
        x_cur = 152
        for idx, word in enumerate(challenge_words):
            if idx < challenge_step:
                # Completed word -> bright GREEN pill with checkmark
                pill_txt = word
                p_w = len(pill_txt) * 10 + 26
                cv2.rectangle(left, (x_cur, 461), (min(632, x_cur + p_w), 486), (38, 155, 78), -1)
                _draw_checkmark(left, x_cur + 6, 469, (255, 255, 255))
                cv2.putText(left, pill_txt, (x_cur + 21, 479), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 2)
            elif idx == challenge_step:
                # Current active word -> bright YELLOW/CYAN pill
                pill_txt = f"> {word} <"
                p_w = len(pill_txt) * 9 + 16
                cv2.rectangle(left, (x_cur, 461), (min(632, x_cur + p_w), 486), (45, 195, 235), -1)
                cv2.putText(left, pill_txt, (x_cur + 8, 479), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (15, 20, 28), 2)
            else:
                # Upcoming word -> muted gray pill
                pill_txt = word
                p_w = len(pill_txt) * 9 + 14
                cv2.rectangle(left, (x_cur, 461), (min(632, x_cur + p_w), 486), (44, 50, 66), -1)
                cv2.putText(left, pill_txt, (x_cur + 7, 479), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (160, 170, 190), 1)
            x_cur += p_w + 8

        # Row 2 (y=493..514): Top-3 feedback chips or prompt
        if last_top3:
            x_chip = 10
            for idx, (_, g, c) in enumerate(last_top3):
                chip = f"#{idx+1} {g} {c*100:.0f}%"
                c_w = len(chip) * 8 + 14
                bg = (42, 115, 72) if idx == 0 else (40, 48, 66)
                cv2.rectangle(left, (x_chip, 493), (min(630, x_chip + c_w), 513), bg, -1)
                cv2.putText(left, chip, (x_chip + 6, 507), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (240, 246, 255), 1)
                x_chip += c_w + 8
        else:
            msg = (
                "PHRASE COMPLETE! Press [N] for next challenge or [R] to replay."
                if challenge_step >= len(challenge_words)
                else f"Watch the right pane, then press [SPACE] to sign '{challenge_words[challenge_step]}'."
            )
            cv2.putText(left, msg[:76], (10, 507), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (165, 210, 245), 1)

        # Row 3 (y=531): Compact key legend
        cv2.putText(
            left,
            "[M] Comm Mode  [SPACE] Record  [N/B] Next/Prev  [R] Reset  [TAB] Lang  [A] Auto  [V] Test  [Q] Quit",
            (8, 531),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.34,
            (175, 188, 210),
            1,
        )
    else:
        # MODE 2 — COMMUNICATION MODE
        # Row 1 (y=479): Confirmed User Input ONLY
        if phrase_tokens:
            signed_str = " ".join(f"[{i+1}. {t[1]}]" for i, t in enumerate(phrase_tokens))
        else:
            signed_str = "(empty -- press SPACE to sign)"
        cv2.putText(
            left,
            f"YOU SIGNED ({src_lang}): {signed_str[:46]}",
            (10, 479),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (255, 234, 130),
            2,
        )

        # Row 2 (y=493..513): Top-3 swap chips OR hands-free hint
        if last_top3:
            x_chip = 10
            for idx, (_, g, c) in enumerate(last_top3):
                chip = f"[{idx+1}] {g} {c*100:.0f}%"
                c_w = len(chip) * 8 + 14
                bg = (42, 118, 72) if idx == 0 else (40, 48, 66)
                cv2.rectangle(left, (x_chip, 493), (min(630, x_chip + c_w), 513), bg, -1)
                cv2.putText(left, chip, (x_chip + 6, 507), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (240, 246, 255), 1)
                x_chip += c_w + 8
        else:
            cv2.putText(
                left,
                "Hands-free: Cross-Wrists (0.7s) = Undo  |  Thumbs-Up (0.7s) = Translate",
                (10, 507),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.41,
                (155, 198, 232),
                1,
            )

        # Row 3 (y=531): Compact key legend
        cv2.putText(
            left,
            "[M] Train Mode [SPACE] Rec [R] Re-Rec [1-3] Swap [BKSP] Undo [ENTER] Send [TAB] Lang [C] Clr",
            (8, 531),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.34,
            (175, 188, 210),
            1,
        )

    return left


def render_skeleton_frame(
    vec_255: Optional[np.ndarray],
    width: int = 640,
    height: int = 540,
    header_text: str = "Target Skeleton Output",
    header_bg: Tuple[int, int, int] = (28, 34, 48),
    subtitle_prefix: str = "TRANSLATION",
    phrase_glosses: Optional[List[str]] = None,
    active_word_idx: int = -1,
    is_transition: bool = False,
    latency_ms: Optional[float] = None,
    speed_text: str = "Speed: 0.5x",
    paused: bool = False,
    status_badge: str = "",
    status_badge_col: Tuple[int, int, int] = (80, 245, 145),
) -> np.ndarray:
    """Render clean, zero-overlap 640x540 right-pane skeleton & translation output."""
    canvas = np.full((height, width, 3), (18, 22, 32), dtype=np.uint8)
    cv2.line(canvas, (SKELETON_CX, 48), (SKELETON_CX, height - 88), (30, 36, 50), 1)
    cv2.line(canvas, (20, SKELETON_CY), (width - 20, SKELETON_CY), (30, 36, 50), 1)

    if vec_255 is not None and vec_255.shape[0] == 255:
        body_layer = canvas.copy()
        _draw_skeleton_bones(body_layer, vec_255, cx=SKELETON_CX, cy=SKELETON_CY, scale=SKELETON_SCALE)
        canvas[44 : height - 86, :] = body_layer[44 : height - 86, :]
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

    # Top status bar (y=0..44)
    cv2.rectangle(canvas, (0, 0), (width, 44), header_bg, -1)
    cv2.putText(canvas, header_text[:40], (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (242, 246, 255), 2)
    spd_label = f"{speed_text} [PAUSED]" if paused else speed_text
    spd_col = (95, 195, 255) if paused else (110, 245, 165)
    cv2.putText(canvas, spd_label, (width - 210 if paused else width - 135, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.50, spd_col, 2)

    # Legend (y=62) + optional badge (y=86)
    cv2.putText(canvas, "Body", (14, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (255, 220, 80), 1)
    cv2.putText(canvas, "L-Hand", (64, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (75, 255, 125), 1)
    cv2.putText(canvas, "R-Hand", (130, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (55, 175, 255), 1)
    cv2.putText(canvas, "Face NMM", (196, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (245, 200, 255), 1)

    if is_transition:
        cv2.rectangle(canvas, (width - 204, 48), (width - 10, 72), (45, 105, 165), -1)
        cv2.putText(canvas, "CUBIC-SPLINE BLEND", (width - 194, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (245, 250, 255), 1)

    if status_badge:
        cv2.rectangle(canvas, (10, 76), (630, 106), (26, 36, 52), -1)
        cv2.putText(canvas, status_badge[:62], (18, 96), cv2.FONT_HERSHEY_SIMPLEX, 0.48, status_badge_col, 2)

    # Bottom Output Bar (y=454..540) — matches left pane height cleanly
    cv2.rectangle(canvas, (0, 454), (width, height), (24, 29, 42), -1)
    cv2.line(canvas, (0, 454), (width, 454), (55, 65, 88), 1)

    cv2.putText(canvas, f"{subtitle_prefix}:", (14, 476), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (160, 180, 210), 1)
    if phrase_glosses:
        x_cursor = 14
        for idx, g in enumerate(phrase_glosses):
            color = (85, 250, 165) if idx == active_word_idx else (225, 230, 242)
            thickness = 2 if idx == active_word_idx else 1
            cv2.putText(canvas, g, (x_cursor, 506), cv2.FONT_HERSHEY_SIMPLEX, 0.66, color, thickness)
            x_cursor += int(len(g) * 14 + 20)
    else:
        cv2.putText(canvas, "--", (14, 506), cv2.FONT_HERSHEY_SIMPLEX, 0.64, (145, 155, 175), 1)

    footer_txt = (
        f"E2E: {latency_ms:.2f} ms | [P] Pause  [-/+] Speed  [V] Test Clip  [D] Demo"
        if latency_ms is not None
        else "[P] Pause  [-/+] Speed  [V] Verify Real Test Clip  [D] Manual Demo"
    )
    cv2.putText(canvas, footer_txt, (14, 531), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (165, 190, 220), 1)
    return canvas


def run_verify_render(
    isl_ckpt: Path,
    asl_ckpt: Path,
    config_path: Path = Path("configs/concept_map.json"),
) -> None:
    """Render BOTH Mode 1 (Training) and Mode 2 (Communication) 1280x540 frames to verify zero text overlap."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    concepts = json.loads(config_path.read_text(encoding="utf-8"))
    by_gloss = {c["gloss"].upper(): (int(c["concept_id"]), c["gloss"].upper(), c["pos_tag"].upper()) for c in concepts}
    challenges = load_challenge_phrases()

    # Load one real frame as left-pane background
    sample_videos = sorted(Path("data/raw_isl").rglob("*.MOV"))[:1]
    bg = np.full((480, 640, 3), (38, 44, 58), dtype=np.uint8)
    if sample_videos:
        cap = cv2.VideoCapture(str(sample_videos[0]))
        ok, fr = cap.read()
        cap.release()
        if ok and fr is not None:
            bg = cv2.resize(fr, (640, 480))
    draw_framing_guide(bg)

    # 1. Verify Mode 1 — TRAINING MODE (WE completed GREEN, > HOUSE < active, PAINT upcoming)
    ch0 = challenges[0]  # WE HOUSE PAINT
    ref_house = load_canonical_pose(by_gloss["HOUSE"][0], "isl")
    left_m1 = compose_left_pane(
        display_frame=bg.copy(),
        app_mode="training",
        direction="isl_to_asl",
        left_ok=True,
        right_ok=True,
        auto_mode=False,
        avg_fps=18.2,
        banner_text="READY -- Press [SPACE] to record 'HOUSE' (or [A] Auto mode)",
        banner_color=(145, 235, 190),
        rec_state="IDLE",
        progress_frac=None,
        gesture_hold_label="",
        gesture_hold_frac=0.0,
        gesture_hold_col=(80, 235, 145),
        flash_active=True,
        flash_text="VERIFIED: WE (94.8%) -- Now sign 'HOUSE'!",
        flash_color=(35, 165, 80),
        flash_icon="check",
        challenge_idx=0,
        challenge_total=len(challenges),
        challenge_words=ch0["isl_gloss"],
        challenge_step=1,
        phrase_tokens=[],
        last_top3=[(45, "WE", 0.948), (49, "YOU", 0.022), (34, "SHE", 0.011)],
    )
    right_m1 = render_skeleton_frame(
        vec_255=ref_house[15],
        header_text="REFERENCE (ISL): Sign 'HOUSE'",
        header_bg=(32, 62, 92),
        subtitle_prefix="ACTIVE CHALLENGE WORD (2/3)",
        phrase_glosses=["HOUSE"],
        active_word_idx=0,
        speed_text="Speed: 0.5x",
        status_badge="Watch reference sign, then press [SPACE] to attempt!",
        status_badge_col=(105, 225, 255),
    )
    out_m1 = Path("results/plots/debug_mode1_training.png")
    out_m1.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_m1), np.concatenate([left_m1, right_m1], axis=1))

    # 2. Verify Mode 2 — COMMUNICATION MODE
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
        avg_fps=18.4,
        banner_text="READY -- Press [SPACE] to record a sign (or [A] Auto mode)",
        banner_color=(145, 235, 190),
        rec_state="IDLE",
        progress_frac=None,
        gesture_hold_label="",
        gesture_hold_frac=0.0,
        gesture_hold_col=(80, 235, 145),
        flash_active=True,
        flash_text="RECOGNIZED: PAINT (93.3%)",
        flash_color=(35, 165, 80),
        flash_icon="check",
        challenge_idx=0,
        challenge_total=len(challenges),
        challenge_words=ch0["isl_gloss"],
        challenge_step=0,
        phrase_tokens=toks,
        last_top3=[(30, "PAINT", 0.933), (25, "LOCK", 0.021), (37, "SIGN", 0.012)],
    )
    right_m2 = render_skeleton_frame(
        vec_255=stitched[50],
        header_text="TRANSLATION (ASL) -- Live Output",
        header_bg=(26, 68, 52),
        subtitle_prefix="TRANSLATION (ASL - SVO)",
        phrase_glosses=[t[1] for t in reord],
        active_word_idx=1,
        latency_ms=8.42,
        speed_text="Speed: 0.5x",
        status_badge="SOV -> SVO: WE HOUSE PAINT -> WE PAINT HOUSE",
        status_badge_col=(85, 245, 155),
    )
    out_m2 = Path("results/plots/debug_mode2_communication.png")
    cv2.imwrite(str(out_m2), np.concatenate([left_m2, right_m2], axis=1))

    # 3. Quick gesture detector & classifier sanity checks
    isl_clf = SignClassifier(isl_ckpt, device)
    asl_clf = SignClassifier(asl_ckpt, device)
    assert isl_clf.num_classes == 50 and asl_clf.num_classes == 50
    cw = np.zeros(126, dtype=np.float32)
    cw[0:3], cw[DIM_HAND : DIM_HAND + 3] = [0.02, 0.45, 0.0], [-0.03, 0.48, 0.0]
    assert detect_crossed_wrists(cw, True, True) is True
    print(f"[VERIFY] Rendered BOTH mode layouts cleanly -> {out_m1}, {out_m2}")


def run_live_webcam(
    isl_ckpt: Path,
    asl_ckpt: Path,
    config_path: Path = Path("configs/concept_map.json"),
    camera_index: int = 0,
) -> None:
    """Launch interactive Two-Mode 1280x540 ASL <-> ISL Live Translator."""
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

    print(f"[MODEL] ISL: {isl_ckpt} (mode={isl_clf.mode}, dim={isl_clf.input_dim}, vel={isl_clf.use_velocity})")
    print(f"[MODEL] ASL: {asl_ckpt} (mode={asl_clf.mode}, dim={asl_clf.input_dim}, vel={asl_clf.use_velocity})")
    print(f"[CHALLENGES] Loaded {len(challenges)} Training Mode phrase challenges.")

    cap, used_idx, backend_name = open_webcam(camera_index)

    # Two distinct modes toggled with [M]: "training" (default) | "communication"
    app_mode = "training"
    direction = "isl_to_asl"  # Default ISL->ASL (96.7%); TAB toggles ASL->ISL
    auto_mode = False  # Strictly opt-in via [A]

    rec_state = "IDLE"  # Manual: IDLE/COUNTDOWN/RECORDING | Auto: AUTO_IDLE/AUTO_RECORDING
    state_t0 = 0.0
    ep_126: List[np.ndarray] = []
    ep_255: List[np.ndarray] = []
    ep_lok: List[bool] = []
    ep_rok: List[bool] = []

    # Anti-spam Auto-Mode trackers
    auto_pre_buf: deque = deque(maxlen=AUTO_START_FRAMES)
    hands_up_streak = 0
    hands_down_since: Optional[float] = None
    hands_rested_since: Optional[float] = time.perf_counter()
    auto_armed = True
    post_sign_cooldown_until: float = 0.0

    # Training Mode challenge state
    challenge_idx = 0
    challenge_step = 0
    challenge_ref_seq: Optional[np.ndarray] = None
    challenge_ref_pos: float = 0.0

    # Communication Mode buffer (starts EMPTY)
    phrase_tokens: List[Tuple[int, str, str]] = []
    last_top3: List[Tuple[int, str, float]] = []

    # Flash banner
    flash_text = ""
    flash_color: Tuple[int, int, int] = (35, 165, 80)
    flash_icon = "check"
    flash_until = 0.0

    # Right-pane translation playback state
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

    # Hands-free gesture hold timers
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
        nonlocal challenge_ref_seq, challenge_ref_pos
        words = current_challenge_words()
        if challenge_step < len(words):
            cid = by_gloss[words[challenge_step]][0]
            challenge_ref_seq = load_canonical_pose(cid, src_lang())
            challenge_ref_pos = 0.0
        else:
            challenge_ref_seq = None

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
        set_flash(f'{prefix}: Removed "{removed[1]}" -- Ready to re-sign', (45, 95, 195), icon="undo", duration=1.6)
        print(f"[{prefix}] Removed '{removed[1]}'. Remaining: {[t[1] for t in phrase_tokens]}")
        if phrase_tokens:
            play_translation(
                phrase_tokens,
                f"TRANSLATION ({tgt_lang().upper()}) -- Live Output",
                badge=f"Updated after removing '{removed[1]}'",
            )
        else:
            playback_seq = None
            playback_glosses = []
            right_badge = ""

    def finalize_episode(mode_label: str, is_auto: bool = False, timed_out: bool = False) -> None:
        nonlocal last_top3, challenge_step, post_sign_cooldown_until, auto_armed, hands_rested_since
        total_rec = len(ep_255)
        arr_126, arr_255, active_cnt = preprocess_episode(ep_126, ep_255, ep_lok, ep_rok, target_frames=30)
        clear_episode()

        # Pacing cooldown + require hands to drop/rest before Auto re-arms
        post_sign_cooldown_until = time.perf_counter() + POST_SIGN_COOLDOWN_SEC
        auto_armed = False
        hands_rested_since = None

        if arr_126 is None or arr_255 is None:
            set_flash(f"No hands detected ({active_cnt}/{total_rec}f) -- Try again!", (45, 70, 190), icon="cross")
            return

        top3 = active_clf().predict_topk(arr_126, arr_255, k=3)
        cid, gloss, conf = top3[0]

        # Auto-Mode anti-spam gate: discard low-confidence (< 0.55) / noisy timeout clips
        if is_auto and conf < AUTO_MIN_CONF:
            reason = "timeout " if timed_out else ""
            set_flash(f"Auto ignored ({reason}{gloss} {conf*100:.0f}% < 55%) -- rest hands", (55, 70, 120), icon="cross", duration=1.4)
            print(f"[AUTO IGNORED] Low confidence {reason}clip: {gloss} ({conf*100:.1f}% < {AUTO_MIN_CONF*100:.0f}%)")
            return

        last_top3 = top3
        top3_str = " | ".join(f"#{i+1} {g} ({c*100:.1f}%)" for i, (_, g, c) in enumerate(top3))

        if app_mode == "training":
            words = current_challenge_words()
            if challenge_step >= len(words):
                challenge_step = 0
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
                        f"PHRASE COMPLETE -- {tgt_lang().upper()} TRANSLATION",
                        badge=f"PHRASE COMPLETE -- TRANSLATED! ({' '.join(words)})",
                        badge_col=(85, 250, 155),
                    )
                else:
                    nxt = words[challenge_step]
                    set_flash(f"VERIFIED: {target_word} ({matched_conf*100:.0f}%) -- Next: {nxt}", (35, 165, 80), icon="check")
                    load_active_challenge_reference()
            else:
                set_flash(f"MISMATCH: Got {gloss} ({conf*100:.0f}%) -- Sign '{target_word}'", (40, 65, 205), icon="cross", duration=1.8)
                print(f"[TRAINING MISMATCH] Target='{target_word}' | {top3_str}")
        else:
            phrase_tokens.append((cid, gloss, id_to_pos[cid]))
            set_flash(f"RECOGNIZED: {gloss} ({conf*100:.1f}%)", (35, 165, 80), icon="check")
            print(f"[{mode_label} -> {direction.upper()}] {top3_str} ==> Appended '{gloss}'")
            play_translation(
                phrase_tokens,
                f"TRANSLATION ({tgt_lang().upper()}) -- Live Output",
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
        play_translation(
            [(pred_cid, pred_gloss, id_to_pos[pred_cid])],
            f"TEST CLIP -> {tgt_lang().upper()} TARGET",
            badge=badge,
            badge_col=(85, 250, 155) if is_match else (95, 125, 255),
        )

    load_active_challenge_reference()

    print("\n=== TWO-MODE TRANSLATOR CONTROLS ===")
    print("  [M]         Toggle Mode 1: TRAINING MODE  <->  Mode 2: COMMUNICATION MODE")
    print("  [SPACE]     Record sign (0.6s countdown -> 2.2s capture -> classify ONCE)")
    print("  [N / B]     (Training Mode) Next / Previous Target Phrase Challenge")
    print("  [R]         Training: Reset current phrase | Comm: Re-record last word")
    print("  [1 / 2 / 3] (Comm Mode) Swap last word to Top-1 / Top-2 / Top-3")
    print("  [BACKSPACE] (Comm Mode) Undo last word (or hold CROSSED WRISTS for 0.7s)")
    print("  [ENTER]     (Comm Mode) Translate full phrase (or hold THUMBS-UP for 0.7s)")
    print("  [A]         Toggle opt-in Auto Mode (Hands-Up -> Hands-Down, conf >= 55%)")
    print("  [TAB]       Switch ISL -> ASL (96.7% model) / ASL -> ISL (54.9% model)")
    print("  [V]         Verify on a random real held-out TEST clip | [D] Manual Demo Phrase")
    print("  [P]         Pause / Resume playback | [- / +] Speed (default 0.5x) | [C] Clear | [Q] Quit\n")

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

            raw_640 = cv2.resize(raw_frame, (640, 480), interpolation=cv2.INTER_LINEAR)
            small_320 = cv2.resize(raw_640, (320, 240), interpolation=cv2.INTER_AREA)
            v126, v255, left_ok, right_ok, results = extract_frame_with_results(small_320, holistic)

            # 1. Episode Recorder State Machine (Manual SPACE default; opt-in anti-spam Auto)
            banner_text = ""
            banner_color = (145, 235, 190)
            progress_frac: Optional[float] = None
            is_recording_active = rec_state in ("COUNTDOWN", "RECORDING", "AUTO_RECORDING")

            if not auto_mode:
                if rec_state == "IDLE":
                    if app_mode == "training" and challenge_step < len(current_challenge_words()):
                        w_act = current_challenge_words()[challenge_step]
                        banner_text = f"READY -- Press [SPACE] to sign '{w_act}' (or [A] Auto)"
                    else:
                        banner_text = "READY -- Press [SPACE] to record a sign (or [A] Auto)"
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
                        finalize_episode("SPACE EPISODE", is_auto=False)
            else:
                in_zone = is_hand_in_signing_zone(v126, left_ok, right_ok)
                if rec_state == "AUTO_IDLE":
                    # Enforce hands-rested >= 0.8s AND 1.5s pacing cooldown before re-arming
                    if not in_zone:
                        if hands_rested_since is None:
                            hands_rested_since = now
                        elif (now - hands_rested_since) >= AUTO_REST_BEFORE_START_SEC:
                            auto_armed = True
                    else:
                        hands_rested_since = None

                    gest_active = (undo_hold_start is not None) or (send_hold_start is not None)
                    if now < post_sign_cooldown_until:
                        banner_text = f"AUTO COOLDOWN ({post_sign_cooldown_until - now:.1f}s) -- drop hands to rest"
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

            # 2. Hands-Free Gesture Controls (Communication Mode only, when NOT recording & buffer non-empty)
            gesture_hold_label = ""
            gesture_hold_frac = 0.0
            gesture_hold_col = (80, 235, 145)

            if app_mode == "communication" and not is_recording_active and phrase_tokens and now >= gesture_cooldown_until:
                if detect_crossed_wrists(v126, left_ok, right_ok):
                    send_hold_start = None
                    undo_hold_start = undo_hold_start or now
                    held = now - undo_hold_start
                    gesture_hold_frac = min(1.0, held / GESTURE_HOLD_SEC)
                    gesture_hold_label = f"HOLD CROSSED WRISTS TO UNDO... {gesture_hold_frac*100:.0f}%"
                    gesture_hold_col = (75, 130, 255)
                    if held >= GESTURE_HOLD_SEC:
                        undo_hold_start = None
                        gesture_cooldown_until = now + GESTURE_COOLDOWN_SEC
                        perform_undo(via_gesture=True)
                elif detect_thumbs_up(v126, left_ok, right_ok):
                    undo_hold_start = None
                    send_hold_start = send_hold_start or now
                    held = now - send_hold_start
                    gesture_hold_frac = min(1.0, held / GESTURE_HOLD_SEC)
                    gesture_hold_label = f"HOLD THUMBS-UP TO TRANSLATE... {gesture_hold_frac*100:.0f}%"
                    gesture_hold_col = (75, 240, 140)
                    if held >= GESTURE_HOLD_SEC:
                        send_hold_start = None
                        gesture_cooldown_until = now + GESTURE_COOLDOWN_SEC
                        set_flash("GESTURE SEND: Translating full phrase!", (35, 165, 80), icon="check")
                        play_translation(
                            phrase_tokens,
                            f"TRANSLATION ({tgt_lang().upper()}) -- Full Phrase",
                            badge=f"Reordered: {' '.join(t[1] for t in phrase_tokens)}",
                        )
                else:
                    undo_hold_start = None
                    send_hold_start = None
            else:
                undo_hold_start = None
                send_hold_start = None

            # 3. Compose Left Pane
            draw_live_mediapipe_overlay(raw_640, results)
            display_frame = cv2.flip(raw_640, 1)
            draw_framing_guide(display_frame)

            fps_window.append(time.perf_counter() - now)
            avg_fps = 1.0 / max(float(np.mean(fps_window)), 1e-6)

            left = compose_left_pane(
                display_frame=display_frame,
                app_mode=app_mode,
                direction=direction,
                left_ok=left_ok,
                right_ok=right_ok,
                auto_mode=auto_mode,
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
                challenge_words=current_challenge_words(),
                challenge_step=challenge_step,
                phrase_tokens=phrase_tokens,
                last_top3=last_top3,
            )

            # 4. Compose Right Pane
            cur_speed = SPEED_LEVELS[speed_idx]
            cur_vec = None
            active_w = -1
            is_trans = False
            r_header = f"TRANSLATION ({tgt_lang().upper()}) -- Live Output"
            r_header_bg = (28, 34, 48)
            r_sub_prefix = f"TRANSLATION ({tgt_lang().upper()})"
            r_glosses = playback_glosses
            r_badge = right_badge
            r_badge_col = right_badge_col

            if app_mode == "training" and challenge_step < len(current_challenge_words()):
                # Mode 1 Active Challenge -> Loop Source-Language Reference Skeleton on Right Pane!
                if challenge_ref_seq is None:
                    load_active_challenge_reference()
                if challenge_ref_seq is not None:
                    if not paused:
                        challenge_ref_pos = (challenge_ref_pos + dt * 30.0 * cur_speed) % len(challenge_ref_seq)
                    cur_vec = challenge_ref_seq[int(challenge_ref_pos) % len(challenge_ref_seq)]
                    act_word = current_challenge_words()[challenge_step]
                    r_header = f"REFERENCE ({src_lang().upper()}): Sign '{act_word}'"
                    r_header_bg = (32, 62, 92)
                    r_sub_prefix = f"ACTIVE CHALLENGE WORD ({challenge_step+1}/{len(current_challenge_words())})"
                    r_glosses = [act_word]
                    active_w = 0
                    r_badge = f"Watch reference sign, then press [SPACE] to sign '{act_word}'!"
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

            right = render_skeleton_frame(
                vec_255=cur_vec,
                width=640,
                height=540,
                header_text=r_header,
                header_bg=r_header_bg,
                subtitle_prefix=r_sub_prefix,
                phrase_glosses=r_glosses,
                active_word_idx=active_w,
                is_transition=is_trans,
                latency_ms=last_e2e_ms if (app_mode == "communication" or challenge_step >= len(current_challenge_words())) else None,
                speed_text=f"Speed: {cur_speed}x",
                paused=paused,
                status_badge=r_badge,
                status_badge_col=r_badge_col,
            )

            combined = np.concatenate([left, right], axis=1)
            cv2.imshow(f"Bilateral ASL <-> ISL Translator (cam {used_idx}/{backend_name})", combined)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            elif key in (ord("m"), ord("M")):  # Toggle Mode 1 (Training) <-> Mode 2 (Communication)
                app_mode = "communication" if app_mode == "training" else "training"
                last_top3 = []
                rec_state = "AUTO_IDLE" if auto_mode else "IDLE"
                clear_episode()
                if app_mode == "training":
                    challenge_step = 0
                    playback_seq = None
                    playback_glosses = []
                    right_badge = ""
                    load_active_challenge_reference()
                    set_flash("MODE 1: TRAINING / VERIFICATION MODE", (35, 115, 175), icon="check", duration=1.4)
                else:
                    playback_seq = None
                    playback_glosses = []
                    right_badge = ""
                    set_flash("MODE 2: COMMUNICATION MODE", (35, 145, 85), icon="check", duration=1.4)
                print(f"[APP MODE] Switched to {app_mode.upper()}")
            elif key == 32:  # SPACE -> Guided Push-to-Sign
                if auto_mode:
                    auto_mode = False
                if rec_state not in ("COUNTDOWN", "RECORDING"):
                    rec_state = "COUNTDOWN"
                    state_t0 = time.perf_counter()
                    clear_episode()
            elif key in (ord("n"), ord("N")):  # Next challenge phrase (Training Mode)
                if app_mode == "training":
                    challenge_idx = (challenge_idx + 1) % len(challenges)
                    challenge_step = 0
                    last_top3 = []
                    playback_seq = None
                    playback_glosses = []
                    right_badge = ""
                    load_active_challenge_reference()
                    print(f"[CHALLENGE NEXT] #{challenge_idx+1}: {current_challenge_words()}")
            elif key in (ord("b"), ord("B")):  # Previous challenge phrase (Training Mode)
                if app_mode == "training":
                    challenge_idx = (challenge_idx - 1) % len(challenges)
                    challenge_step = 0
                    last_top3 = []
                    playback_seq = None
                    playback_glosses = []
                    right_badge = ""
                    load_active_challenge_reference()
                    print(f"[CHALLENGE PREV] #{challenge_idx+1}: {current_challenge_words()}")
            elif key in (ord("r"), ord("R")):  # Reset challenge OR Re-record last word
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
                        removed = phrase_tokens.pop()
                        print(f"[RE-RECORD] Popped '{removed[1]}' and starting fresh 2.2s capture...")
                    auto_mode = False
                    rec_state = "COUNTDOWN"
                    state_t0 = time.perf_counter()
                    clear_episode()
            elif key in (ord("a"), ord("A")):  # Opt-in Auto Mode
                auto_mode = not auto_mode
                rec_state = "AUTO_IDLE" if auto_mode else "IDLE"
                hands_up_streak = 0
                hands_down_since = None
                hands_rested_since = time.perf_counter()
                auto_armed = False
                auto_pre_buf.clear()
                clear_episode()
                print(f"[CAPTURE MODE] {'AUTO (opt-in, conf>=55%, 0.8s rest)' if auto_mode else 'MANUAL [SPACE]'}")
            elif key in (ord("1"), ord("2"), ord("3")):
                if app_mode == "communication" and phrase_tokens:
                    pick = key - ord("1")
                    if pick < len(last_top3):
                        cid, gloss, conf = last_top3[pick]
                        phrase_tokens[-1] = (cid, gloss, id_to_pos[cid])
                        set_flash(f"SWAPPED TO #{pick+1}: {gloss} ({conf*100:.1f}%)", (42, 130, 175), icon="check")
                        play_translation(phrase_tokens, f"TRANSLATION ({tgt_lang().upper()}) -- Live Output", badge=f"Swapped to '{gloss}'")
            elif key == 8:  # BACKSPACE
                perform_undo(via_gesture=False)
            elif key in (13, 10):  # ENTER
                if app_mode == "communication":
                    if phrase_tokens:
                        play_translation(
                            phrase_tokens,
                            f"TRANSLATION ({tgt_lang().upper()}) -- Full Phrase",
                            badge=f"Reordered: {' '.join(t[1] for t in phrase_tokens)}",
                        )
                    else:
                        set_flash("Buffer empty -- press [SPACE] to sign!", (50, 85, 145), icon="cross")
            elif key in (ord("v"), ord("V")):
                trigger_verify_test_clip()
            elif key in (ord("d"), ord("D")):  # Manual Demo Phrase
                app_mode = "communication"
                demo_glosses = ["WE", "PAINT", "RED", "HOUSE"] if direction == "asl_to_isl" else ["WE", "RED", "HOUSE", "PAINT"]
                phrase_tokens = [by_gloss[g] for g in demo_glosses]
                last_top3 = []
                set_flash(f"MANUAL DEMO: {' '.join(demo_glosses)}", (45, 115, 175), icon="check")
                play_translation(phrase_tokens, f"TRANSLATION ({tgt_lang().upper()}) -- Demo Phrase", badge=f"Demo: {' '.join(demo_glosses)}")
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
                print(f"[LANG] Switched to {direction.upper()} (model: {active_clf().ckpt_path.name})")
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

    cap.release()
    cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description="Two-Mode Live Bidirectional ASL <-> ISL Translator.")
    parser.add_argument("--isl-ckpt", type=Path, default=None)
    parser.add_argument("--asl-ckpt", type=Path, default=None)
    parser.add_argument("--config", type=Path, default=Path("configs/concept_map.json"))
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--verify-render", action="store_true")
    args = parser.parse_args()

    isl_ckpt = args.isl_ckpt or select_best_checkpoint("isl")
    asl_ckpt = args.asl_ckpt or select_best_checkpoint("asl")

    if args.verify_render:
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

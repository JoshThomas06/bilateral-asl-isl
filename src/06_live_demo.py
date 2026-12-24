"""Module 6: Complete-Sign Episode Recorder, Reference Verify Mode & Hands-Free Translator.

Interactive UX Highlights:
  1. Clear Input-to-Output Confirmation:
     - Starts with an EMPTY phrase buffer (`D` demo phrase is strictly manual).
     - Left bottom bar shows ONLY what the user actually signed:
       `CAPTURED (<SRC>): [1. WORD] [2. WORD] ...`.
     - After every recorded sign finishes classifying, flashes a 1.5s bright green
       confirmation banner (`RECOGNIZED: <GLOSS> (XX.X%)`), shows Top-3 hotkey chips
       (`[1] TOP1 91%  [2] TOP2 5%  [3] TOP3 2%`), and immediately previews that
       translated target sign on the right pane.
     - Pressing `ENTER` (or holding Thumbs-Up for 0.7s) runs full SVO<->SOV
       reordering + cubic-spline stitching across the entire captured phrase.
  2. Reference & Practice Verification Mode (`G` toggle, `N` next, `B` prev):
     - Shows `REFERENCE TARGET (<SRC>): <WORD> (idx/50)` and loops the source
       language's canonical `.npy` skeleton in a clean corner PiP box (and right pane
       before signing) so the user can watch the exact target sign.
     - Compares each recorded attempt against the reference word with a clear
       `VERIFIED MATCH` (green) or `MISMATCH -- Try Again` (red/orange) banner.
  3. Hands-Free Gesture Controls (0.7s hold bar, inactive while recording):
     - Crossed Wrists (`||L_wrist - R_wrist|| < 0.18` near chest) -> Undo last word.
     - Thumbs-Up Hold (when phrase buffer non-empty) -> Translate & play full phrase.
     - Keyboard parity: `SPACE` record, `R` re-record last word, `1/2/3` swap Top-3,
       `BACKSPACE` undo, `ENTER` translate, `A` Auto mode, `V` verify test clip,
       `G`/`N`/`B` Reference mode, `P` pause, `-`/`+` speed, `TAB` flip language.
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

# Episode recording & gesture-hold timing constants
MANUAL_COUNTDOWN_SEC = 0.6
MANUAL_RECORD_SEC = 2.2
AUTO_START_FRAMES = 4
AUTO_STOP_DOWN_SEC = 0.7
AUTO_MAX_RECORD_SEC = 3.0
AUTO_MIN_FRAMES = 12
SIGNING_ZONE_MAX_Y = 1.35

GESTURE_HOLD_SEC = 0.7
GESTURE_COOLDOWN_SEC = 1.4
CONFIRM_FLASH_SEC = 1.5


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


def detect_crossed_wrists(vec_126: np.ndarray, left_ok: bool, right_ok: bool) -> bool:
    """Hands-free UNDO gesture: both wrists crossed close together near chest level.

    Requires `||L_wrist - R_wrist||_xy < 0.18` in shoulder-normalized units, with
    wrists near chest level (`-0.35 < avg_y < 1.15`).
    """
    if not (left_ok and right_ok):
        return False
    l_w = vec_126[0:2]
    r_w = vec_126[DIM_HAND : DIM_HAND + 2]
    dist_xy = float(np.linalg.norm(l_w - r_w))
    avg_y = 0.5 * (float(l_w[1]) + float(r_w[1]))
    return dist_xy < 0.18 and (-0.35 < avg_y < 1.15)


def _is_single_hand_thumbs_up(hand_21x3: np.ndarray) -> bool:
    """Check if one 21x3 hand forms a clear thumbs-up (thumb tip high, 4 fingers curled)."""
    if not np.any(hand_21x3 != 0.0):
        return False
    wrist = hand_21x3[0, :2]
    mid_mcp = hand_21x3[9, :2]
    hand_scale = float(np.linalg.norm(mid_mcp - wrist)) + 1e-6

    thumb_mcp = hand_21x3[2, :2]
    thumb_ip = hand_21x3[3, :2]
    thumb_tip = hand_21x3[4, :2]

    # Note: smaller y = higher on screen
    thumb_above_mcp = (thumb_mcp[1] - thumb_tip[1]) > 0.35 * hand_scale
    thumb_above_ip = (thumb_ip[1] - thumb_tip[1]) > 0.12 * hand_scale
    if not (thumb_above_mcp and thumb_above_ip):
        return False

    # Thumb tip must be clearly above all 4 other PIP joints & fingertips
    other_pips = [hand_21x3[i, :2] for i in (6, 10, 14, 18)]
    other_tips = [hand_21x3[i, :2] for i in (8, 12, 16, 20)]
    if any(thumb_tip[1] >= p[1] - 0.10 * hand_scale for p in other_pips):
        return False
    if any(thumb_tip[1] >= t[1] - 0.12 * hand_scale for t in other_tips):
        return False

    # All 4 fingers curled (fingertip below PIP or tucked close to palm/wrist)
    for mcp_i, pip_i, tip_i in ((5, 6, 8), (9, 10, 12), (13, 14, 16), (17, 18, 20)):
        pip_xy = hand_21x3[pip_i, :2]
        tip_xy = hand_21x3[tip_i, :2]
        curled_y = tip_xy[1] > (pip_xy[1] - 0.04 * hand_scale)
        tucked_in = float(np.linalg.norm(tip_xy - wrist)) < float(np.linalg.norm(pip_xy - wrist)) * 1.12
        if not (curled_y or tucked_in):
            return False

    return True


def detect_thumbs_up(vec_126: np.ndarray, left_ok: bool, right_ok: bool) -> bool:
    """Hands-free TRANSLATE/SEND gesture: clear thumbs-up on one hand (not crossed wrists)."""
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

    for deg in range(0, 360, 15):
        rad = np.deg2rad(deg)
        x = int(round(cx + rx * np.cos(rad)))
        y = int(round(head_cy + ry * np.sin(rad)))
        cv2.circle(frame_bgr, (x, y), 1, guide_col, -1, cv2.LINE_AA)

    sh_y = 248
    for x in range(185, 456, 14):
        cv2.line(frame_bgr, (x, sh_y), (min(455, x + 6), sh_y), guide_col, 1, cv2.LINE_AA)
    cv2.line(frame_bgr, (185, sh_y - 6), (185, sh_y + 12), guide_col, 1, cv2.LINE_AA)
    cv2.line(frame_bgr, (455, sh_y - 6), (455, sh_y + 12), guide_col, 1, cv2.LINE_AA)


def _project_points(
    pts_xyz: np.ndarray,
    cx: int = SKELETON_CX,
    cy: int = SKELETON_CY,
    scale: float = SKELETON_SCALE,
) -> np.ndarray:
    px = cx + pts_xyz[:, 0] * scale
    py = cy + pts_xyz[:, 1] * scale
    return np.stack([px, py], axis=-1).astype(np.int32)


def _draw_skeleton_bones(
    canvas: np.ndarray,
    vec_255: np.ndarray,
    cx: int,
    cy: int,
    scale: float,
    body_thick: int = 4,
    hand_thick: int = 3,
    dot_r: int = 4,
) -> None:
    """Draw upper body + neck + smooth eyebrow/lip NMM polylines + 21-pt L/R hands."""
    upper = vec_255[0:45].reshape(15, 3)
    l_hand = vec_255[45:108].reshape(21, 3)
    r_hand = vec_255[108:171].reshape(21, 3)
    face = vec_255[171:255].reshape(28, 3)

    u_px = _project_points(upper, cx=cx, cy=cy, scale=scale) if np.any(upper != 0.0) else None
    f_px = _project_points(face, cx=cx, cy=cy, scale=scale) if np.any(face != 0.0) else None

    if u_px is not None:
        sh_mid = ((u_px[1] + u_px[2]) // 2).astype(np.int32)
        neck_top = f_px[15] if f_px is not None else u_px[0]
        cv2.line(canvas, tuple(sh_mid), tuple(neck_top), (140, 155, 185), max(1, body_thick - 2), cv2.LINE_AA)
        for a, b in UPPER_BODY_EDGES:
            cv2.line(canvas, tuple(u_px[a]), tuple(u_px[b]), (255, 220, 80), body_thick, cv2.LINE_AA)
        for idx in (1, 2, 3, 4, 5, 6):
            cv2.circle(canvas, tuple(u_px[idx]), max(2, dot_r + 1), (255, 245, 160), -1, cv2.LINE_AA)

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
                canvas,
                [poly],
                isClosed=is_closed,
                color=(240, 195, 255),
                thickness=max(1, hand_thick - 1),
                lineType=cv2.LINE_AA,
            )
        for idx in (10, 11, 12, 13, 14, 15):
            cv2.circle(canvas, tuple(f_px[idx]), max(1, dot_r - 2), (255, 235, 255), -1, cv2.LINE_AA)

    if np.any(l_hand != 0.0):
        lh_px = _project_points(l_hand, cx=cx, cy=cy, scale=scale)
        for a, b in HAND_EDGES:
            cv2.line(canvas, tuple(lh_px[a]), tuple(lh_px[b]), (75, 255, 125), hand_thick, cv2.LINE_AA)
        for pt in lh_px:
            cv2.circle(canvas, tuple(pt), max(2, dot_r - 1), (175, 255, 195), -1, cv2.LINE_AA)

    if np.any(r_hand != 0.0):
        rh_px = _project_points(r_hand, cx=cx, cy=cy, scale=scale)
        for a, b in HAND_EDGES:
            cv2.line(canvas, tuple(rh_px[a]), tuple(rh_px[b]), (55, 175, 255), hand_thick, cv2.LINE_AA)
        for pt in rh_px:
            cv2.circle(canvas, tuple(pt), max(2, dot_r - 1), (150, 220, 255), -1, cv2.LINE_AA)


def render_pip_reference(vec_255: np.ndarray, title: str, width: int = 186, height: int = 166) -> np.ndarray:
    """Render a compact corner PiP reference skeleton box for Practice/Verify Mode."""
    pip = np.full((height, width, 3), (16, 20, 30), dtype=np.uint8)
    _draw_skeleton_bones(pip, vec_255, cx=width // 2, cy=int(height * 0.57), scale=39.0, body_thick=2, hand_thick=2, dot_r=2)
    cv2.rectangle(pip, (0, 0), (width, 22), (32, 65, 92), -1)
    cv2.putText(pip, title[:24], (6, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (235, 248, 255), 1)
    cv2.rectangle(pip, (0, 0), (width - 1, height - 1), (95, 210, 255), 2)
    return pip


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
    status_badge: str = "",
    status_badge_col: Tuple[int, int, int] = (80, 245, 145),
) -> np.ndarray:
    """Render a shoulder-centered 255D pose vector cleanly inside a 640x540 canvas."""
    canvas = np.full((height, width, 3), (18, 22, 32), dtype=np.uint8)
    cv2.line(canvas, (SKELETON_CX, 48), (SKELETON_CX, height - 80), (30, 36, 50), 1)
    cv2.line(canvas, (20, SKELETON_CY), (width - 20, SKELETON_CY), (30, 36, 50), 1)

    if vec_255 is not None and vec_255.shape[0] == 255:
        body_layer = canvas.copy()
        _draw_skeleton_bones(body_layer, vec_255, cx=SKELETON_CX, cy=SKELETON_CY, scale=SKELETON_SCALE)
        canvas[44 : height - 76, :] = body_layer[44 : height - 76, :]
    else:
        cv2.putText(
            canvas,
            "Ready for your sign!",
            (205, height // 2 - 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.72,
            (130, 235, 190),
            2,
        )
        cv2.putText(
            canvas,
            "[SPACE] Record  |  [G] Reference Practice  |  [V] Test Clip",
            (58, height // 2 + 16),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            (180, 192, 212),
            1,
        )
        cv2.putText(
            canvas,
            "[D] Manual Demo Phrase  |  Thumbs-Up = Send  |  Cross-Wrists = Undo",
            (32, height // 2 + 44),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.47,
            (145, 165, 195),
            1,
        )

    # Top status bar
    cv2.rectangle(canvas, (0, 0), (width, 44), (28, 34, 48), -1)
    cv2.putText(canvas, header_text, (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (240, 244, 252), 2)
    spd_label = f"{speed_text} [PAUSED]" if paused else speed_text
    spd_col = (95, 195, 255) if paused else (110, 245, 165)
    cv2.putText(
        canvas, spd_label, (width - 210 if paused else width - 135, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.52, spd_col, 2
    )

    cv2.putText(canvas, "Body", (14, 64), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (255, 220, 80), 1)
    cv2.putText(canvas, "L-Hand", (66, 64), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (75, 255, 125), 1)
    cv2.putText(canvas, "R-Hand", (134, 64), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (55, 175, 255), 1)
    cv2.putText(canvas, "Face NMM", (202, 64), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (245, 200, 255), 1)

    if status_badge:
        cv2.putText(canvas, status_badge[:64], (14, 88), cv2.FONT_HERSHEY_SIMPLEX, 0.48, status_badge_col, 2)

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
            canvas, "Translated Output: --", (16, height - 42), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (145, 155, 175), 1
        )

    footer_txt = (
        f"E2E: {latency_ms:.2f} ms | [P] Pause  [-/+] Speed  [G] Ref Mode  [V] Test Clip"
        if latency_ms is not None
        else "[P] Pause  [-/+] Speed  [G] Reference Mode  [V] Verify Test Clip"
    )
    cv2.putText(canvas, footer_txt, (16, height - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (165, 190, 220), 1)
    return canvas


def _draw_flash_banner(
    canvas: np.ndarray,
    text: str,
    bg_color: Tuple[int, int, int],
    icon: str = "check",
    y_top: int = 96,
) -> None:
    """Draw a high-contrast confirmation/undo/verify banner across the left pane."""
    y_bot = y_top + 36
    cv2.rectangle(canvas, (10, y_top), (630, y_bot), bg_color, -1)
    cv2.rectangle(canvas, (10, y_top), (630, y_bot), (245, 250, 255), 1)

    if icon == "check":
        cv2.line(canvas, (24, y_top + 19), (30, y_top + 25), (255, 255, 255), 3, cv2.LINE_AA)
        cv2.line(canvas, (30, y_top + 25), (41, y_top + 11), (255, 255, 255), 3, cv2.LINE_AA)
    elif icon == "cross":
        cv2.line(canvas, (25, y_top + 11), (39, y_top + 25), (255, 255, 255), 3, cv2.LINE_AA)
        cv2.line(canvas, (39, y_top + 11), (25, y_top + 25), (255, 255, 255), 3, cv2.LINE_AA)
    elif icon == "undo":
        cv2.line(canvas, (24, y_top + 18), (40, y_top + 18), (255, 255, 255), 3, cv2.LINE_AA)
        cv2.line(canvas, (24, y_top + 18), (31, y_top + 11), (255, 255, 255), 3, cv2.LINE_AA)
        cv2.line(canvas, (24, y_top + 18), (31, y_top + 25), (255, 255, 255), 3, cv2.LINE_AA)

    cv2.putText(canvas, text[:54], (50, y_top + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 255, 255), 2)


def run_verify_render(
    isl_ckpt: Path,
    asl_ckpt: Path,
    config_path: Path = Path("configs/concept_map.json"),
    out_img: Path = Path("results/plots/debug_skeleton_check.png"),
) -> None:
    """Verify gesture detectors, Reference PiP, episode pipeline, and V-key held-out test clips."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    isl_clf = SignClassifier(isl_ckpt, device)
    asl_clf = SignClassifier(asl_ckpt, device)
    test_clips = load_heldout_test_clips(config_path)

    # 1. Unit-test hands-free gesture detectors (crossed wrists & thumbs-up)
    cw_vec = np.zeros(126, dtype=np.float32)
    cw_vec[0:3] = [0.02, 0.45, 0.0]
    cw_vec[DIM_HAND : DIM_HAND + 3] = [-0.03, 0.48, 0.0]
    assert detect_crossed_wrists(cw_vec, True, True) is True, "Crossed wrists positive check failed!"
    assert detect_crossed_wrists(cw_vec, True, False) is False, "Crossed wrists single-hand check failed!"

    tu_vec = np.zeros(126, dtype=np.float32)
    h = np.zeros((21, 3), dtype=np.float32)
    h[0] = [0.4, 0.6, 0.0]  # wrist
    h[9] = [0.4, 0.35, 0.0]  # middle MCP (hand_scale = 0.25)
    h[2] = [0.38, 0.45, 0.0]  # thumb MCP
    h[3] = [0.38, 0.30, 0.0]  # thumb IP
    h[4] = [0.38, 0.15, 0.0]  # thumb TIP (high!)
    for mcp_i, pip_i, tip_i, y_off in ((5, 6, 8, 0.42), (9, 10, 12, 0.47), (13, 14, 16, 0.52), (17, 18, 20, 0.57)):
        h[mcp_i] = [0.40, y_off, 0.0]
        h[pip_i] = [0.48, y_off, 0.0]
        h[tip_i] = [0.42, y_off + 0.03, 0.0]  # curled tightly toward palm
    tu_vec[DIM_HAND : DIM_HAND + 63] = h.reshape(-1)
    assert detect_thumbs_up(tu_vec, False, True) is True, "Thumbs-up positive check failed!"
    # Open palm negative check (fingertips extended high above PIPs)
    h_open = h.copy()
    for tip_i in (8, 12, 16, 20):
        h_open[tip_i] = [0.40, 0.05, 0.0]
    tu_open = np.zeros(126, dtype=np.float32)
    tu_open[DIM_HAND : DIM_HAND + 63] = h_open.reshape(-1)
    assert detect_thumbs_up(tu_open, False, True) is False, "Open palm should NOT trigger thumbs-up!"
    print("[VERIFY] Hands-free gesture detectors PASSED (crossed-wrists undo + thumbs-up send + negative checks).")

    # 2. Verify held-out test clip V-key inference
    rng = random.Random(42)
    for lang, clf in [("isl", isl_clf), ("asl", asl_clf)]:
        sample = rng.sample(test_clips[lang], min(3, len(test_clips[lang])))
        hits = sum(
            int(clf.predict(np.load(it["hands_path"]), np.load(it["full_path"]))[1] == it["gloss"])
            for it in sample
        )
        print(f"[VERIFY] {lang.upper()} 3-clip held-out sample: {hits}/{len(sample)}")

    # 3. Verify Reference PiP + Right-Pane skeleton render
    ref_clip = load_canonical_pose(24, "isl")  # HOUSE
    pip = render_pip_reference(ref_clip[15], "REF ISL: HOUSE")
    assert pip.shape == (166, 186, 3)

    stitched, _ = stitch_poses_with_boundaries([24], target_lang="asl", transition_frames=6)
    img = render_skeleton_frame(
        vec_255=stitched[15],
        header_text="Target: ASL Skeleton (Preview)",
        phrase_glosses=["HOUSE"],
        active_word_idx=0,
        latency_ms=4.1,
        speed_text="Speed: 0.6x",
        status_badge="VERIFIED MATCH: HOUSE (94.2%)",
        status_badge_col=(80, 245, 145),
    )
    out_img.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_img), img)
    print(f"[VERIFY] Reference PiP ({pip.shape}) + Right-pane render saved -> {out_img}")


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
    print(f"[BENCHMARK] Live={live_fps:.1f} FPS | Phrase E2E={phrase_trigger_e2e_ms:.2f}ms")
    return existing


def run_live_webcam(
    isl_ckpt: Path,
    asl_ckpt: Path,
    config_path: Path = Path("configs/concept_map.json"),
    camera_index: int = 0,
) -> None:
    """Launch interactive 1280x540 Complete-Sign Episode Recorder & Hands-Free Translator."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    concepts = sorted(json.loads(config_path.read_text(encoding="utf-8")), key=lambda x: int(x["concept_id"]))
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

    direction = "isl_to_asl"  # Starts in ISL->ASL (96.7% model); TAB switches to ASL->ISL
    auto_mode = False
    rec_state = "IDLE"  # Manual: IDLE/COUNTDOWN/RECORDING | Auto: AUTO_IDLE/AUTO_RECORDING
    state_t0 = 0.0

    ep_126: List[np.ndarray] = []
    ep_255: List[np.ndarray] = []
    ep_lok: List[bool] = []
    ep_rok: List[bool] = []

    auto_pre_buf: deque = deque(maxlen=AUTO_START_FRAMES)
    hands_up_streak = 0
    hands_down_since: Optional[float] = None

    # Always start with an EMPTY phrase buffer (D demo is strictly manual)
    phrase_tokens: List[Tuple[int, str, str]] = []
    last_top3: List[Tuple[int, str, float]] = []

    # 1.5s visual confirmation / undo / verify flash banner on left pane
    flash_text = ""
    flash_color: Tuple[int, int, int] = (40, 165, 85)
    flash_icon = "check"
    flash_until = 0.0

    # Right-pane playback state
    playback_seq: Optional[np.ndarray] = None
    playback_spans: List[Tuple[int, int]] = []
    playback_glosses: List[str] = []
    playback_header_override: Optional[str] = None
    playback_pos: float = 0.0
    speed_idx: int = DEFAULT_SPEED_IDX
    paused: bool = False
    last_e2e_ms: Optional[float] = None
    right_badge = ""
    right_badge_col: Tuple[int, int, int] = (80, 245, 145)

    # Reference & Practice Verification Mode (`G` toggle, `N` next, `B` prev)
    ref_mode = False
    ref_idx = 24  # HOUSE (great recognizable starting word)
    ref_clip_seq: Optional[np.ndarray] = None
    ref_pos: float = 0.0

    # Hands-free gesture hold timers (Undo crossed-wrists & Send thumbs-up)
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

    def reload_reference_clip() -> None:
        nonlocal ref_clip_seq, ref_pos
        cid = int(concepts[ref_idx]["concept_id"])
        ref_clip_seq = load_canonical_pose(cid, src_lang())
        ref_pos = 0.0

    def preview_single_word(cid: int, gloss: str, badge: str = "", badge_col: Tuple[int, int, int] = (80, 245, 145)) -> None:
        nonlocal playback_seq, playback_spans, playback_glosses, playback_header_override
        nonlocal playback_pos, paused, last_e2e_ms, right_badge, right_badge_col
        t0 = time.perf_counter()
        seq, spans = stitch_poses_with_boundaries([cid], target_lang=tgt_lang(), transition_frames=6)
        last_e2e_ms = (time.perf_counter() - t0) * 1000.0
        playback_seq = seq
        playback_spans = spans
        playback_glosses = [gloss]
        playback_header_override = f"Target ({tgt_lang().upper()}) Single-Sign Preview"
        playback_pos = 0.0
        paused = False
        right_badge = badge
        right_badge_col = badge_col

    def trigger_translate(tokens_override: Optional[List[Tuple[int, str, str]]] = None, badge: str = "", badge_col: Tuple[int, int, int] = (80, 245, 145)) -> None:
        nonlocal playback_seq, playback_spans, playback_glosses, playback_header_override
        nonlocal playback_pos, paused, last_e2e_ms, right_badge, right_badge_col
        src_tokens = tokens_override if tokens_override is not None else phrase_tokens
        if not src_tokens:
            set_flash("Phrase buffer empty -- press [SPACE] to sign!", (50, 85, 145), icon="cross")
            return
        t0 = time.perf_counter()
        reordered = reorder_phrase(src_tokens, direction=direction)
        cids = [tok[0] for tok in reordered]
        seq, spans = stitch_poses_with_boundaries(cids, target_lang=tgt_lang(), transition_frames=6)
        last_e2e_ms = (time.perf_counter() - t0) * 1000.0
        playback_seq = seq
        playback_spans = spans
        playback_glosses = [tok[1] for tok in reordered]
        playback_header_override = f"Target ({tgt_lang().upper()}) Full Reordered Translation"
        playback_pos = 0.0
        paused = False
        right_badge = badge or f"Reordered: {' '.join(t[1] for t in src_tokens)} -> {' '.join(playback_glosses)}"
        right_badge_col = badge_col
        print(
            f"[TRANSLATE {direction.upper()}] '{' '.join(t[1] for t in src_tokens)}' ==> "
            f"'{' '.join(playback_glosses)}' ({len(seq)}f @ {SPEED_LEVELS[speed_idx]}x, {last_e2e_ms:.2f} ms)"
        )

    def perform_undo(via_gesture: bool = False) -> None:
        nonlocal last_top3
        if not phrase_tokens:
            return
        removed = phrase_tokens.pop()
        last_top3 = []
        prefix = "GESTURE UNDO" if via_gesture else "UNDO"
        msg = f'{prefix}: Removed "{removed[1]}" -- Ready to re-sign'
        set_flash(msg, (45, 95, 195), icon="undo", duration=1.6)
        print(f"[{prefix}] Removed '{removed[1]}'. Remaining: {[t[1] for t in phrase_tokens]}")

    def finalize_episode(mode_label: str) -> None:
        nonlocal last_top3
        total_rec = len(ep_255)
        arr_126, arr_255, active_cnt = preprocess_episode(ep_126, ep_255, ep_lok, ep_rok, target_frames=30)
        clear_episode()

        if arr_126 is None or arr_255 is None:
            set_flash(f"No hands detected ({active_cnt}/{total_rec}f) -- Try again!", (45, 70, 190), icon="cross", duration=1.6)
            print(f"[{mode_label}] Discarded: only {active_cnt}/{total_rec} active hand frames.")
            return

        clf = active_clf()
        top3 = clf.predict_topk(arr_126, arr_255, k=3)
        last_top3 = top3
        cid, gloss, conf = top3[0]
        top3_str = " | ".join(f"[{i+1}] {g} ({c*100:.1f}%)" for i, (_, g, c) in enumerate(top3))

        if ref_mode:
            ref_entry = concepts[ref_idx]
            ref_gloss = ref_entry["gloss"].upper()
            top3_glosses = [g for _, g, _ in top3]
            if gloss == ref_gloss:
                badge = f"VERIFIED MATCH: {ref_gloss} ({conf*100:.1f}%)"
                set_flash(badge, (35, 165, 80), icon="check", duration=2.0)
                phrase_tokens.append((cid, gloss, id_to_pos[cid]))
                preview_single_word(cid, gloss, badge=badge, badge_col=(80, 245, 145))
                print(f"[REF VERIFY MATCH] Target={ref_gloss} | {top3_str}")
            elif ref_gloss in top3_glosses:
                rank = top3_glosses.index(ref_gloss) + 1
                badge = f"CLOSE (#{rank}): Got {gloss} ({conf*100:.0f}%) vs {ref_gloss}"
                set_flash(badge, (30, 125, 200), icon="cross", duration=2.0)
                preview_single_word(cid, gloss, badge=badge, badge_col=(90, 210, 255))
                print(f"[REF VERIFY CLOSE #{rank}] Target={ref_gloss} | {top3_str}")
            else:
                badge = f"MISMATCH: Got {gloss} ({conf*100:.0f}%) -- Try Again"
                set_flash(badge, (40, 65, 210), icon="cross", duration=2.0)
                preview_single_word(cid, gloss, badge=badge, badge_col=(95, 125, 255))
                print(f"[REF VERIFY MISMATCH] Target={ref_gloss} | {top3_str}")
        else:
            phrase_tokens.append((cid, gloss, id_to_pos[cid]))
            conf_msg = f"RECOGNIZED: {gloss} ({conf*100:.1f}%)"
            set_flash(conf_msg, (35, 165, 80), icon="check", duration=CONFIRM_FLASH_SEC)
            preview_single_word(cid, gloss, badge=f"Captured #{len(phrase_tokens)}: {gloss} ({conf*100:.1f}%)")
            print(
                f"[{mode_label} -> {direction.upper()}] ({active_cnt}/{total_rec}f -> T=30) "
                f"{top3_str} ==> Appended '{gloss}'"
            )

    def trigger_demo_phrase() -> None:
        nonlocal phrase_tokens, last_top3
        demo_glosses = ["WE", "PAINT", "RED", "HOUSE"] if direction == "asl_to_isl" else ["WE", "RED", "HOUSE", "PAINT"]
        phrase_tokens = [by_gloss[g] for g in demo_glosses]
        last_top3 = []
        set_flash(f"DEMO LOADED: {' '.join(demo_glosses)}", (45, 115, 175), icon="check", duration=1.5)
        trigger_translate(phrase_tokens)

    def trigger_verify_test_clip() -> None:
        nonlocal last_top3
        sl = src_lang()
        pool = test_clips.get(sl, [])
        if not pool:
            set_flash(f"No held-out test clips for {sl.upper()}", (45, 70, 190), icon="cross")
            return
        item = random.choice(pool)
        s126 = np.load(item["hands_path"])
        s255 = np.load(item["full_path"])
        top3 = active_clf().predict_topk(s126, s255, k=3)
        last_top3 = top3
        pred_cid, pred_gloss, pred_conf = top3[0]
        is_match = pred_gloss == item["gloss"]
        badge = f"TEST CLIP GT: {item['gloss']} | Pred: {pred_gloss} ({pred_conf*100:.1f}%) {'[MATCH]' if is_match else '[MISS]'}"
        set_flash(badge, (35, 165, 80) if is_match else (40, 65, 210), icon="check" if is_match else "cross", duration=2.0)
        print(f"[VERIFY {sl.upper()}] {item['rel_path']} -> {badge}")
        preview_single_word(pred_cid, pred_gloss, badge=badge, badge_col=(80, 245, 145) if is_match else (95, 125, 255))

    print("\n=== INTERACTIVE TRANSLATOR CONTROLS ===")
    print("  [SPACE]     Record sign (0.6s countdown -> 2.2s record -> green confirmation + target preview)")
    print("  [R]         Re-record last word (pops last word & starts a fresh 2.2s recording immediately)")
    print("  [1 / 2 / 3] Swap last captured word to Top-1 / Top-2 / Top-3 candidate")
    print("  [BACKSPACE] Undo last captured word  (or hold CROSSED WRISTS for 0.7s)")
    print("  [ENTER]     Translate full phrase    (or hold THUMBS-UP for 0.7s)")
    print("  [G]         Toggle Reference & Practice Verify Mode ([N] Next word, [B] Previous word)")
    print("  [A]         Toggle Auto Hands-Up -> Hands-Down recording mode")
    print("  [V]         Verify on a random real held-out TEST clip")
    print("  [D]         Manual Demo Phrase (`WE PAINT RED HOUSE` <-> `WE RED HOUSE PAINT`)")
    print("  [TAB]       Switch ISL -> ASL (96.7% model) / ASL -> ISL (54.9% model)")
    print("  [P]         Pause / Resume right-pane playback | [- / +] Speed (0.25x..1.5x, default 0.6x)")
    print("  [C]         Clear phrase buffer | [Q] / [ESC] Quit\n")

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

            # Un-flipped frame for MediaPipe (matches INCLUDE-50 & WLASL handedness verbatim)
            raw_640 = cv2.resize(raw_frame, (640, 480), interpolation=cv2.INTER_LINEAR)
            small_320 = cv2.resize(raw_640, (320, 240), interpolation=cv2.INTER_AREA)
            v126, v255, left_ok, right_ok, results = extract_frame_with_results(small_320, holistic)

            # 1. Episode Recorder State Machine
            banner_text = ""
            banner_color = (145, 235, 190)
            progress_frac: Optional[float] = None
            is_recording_active = rec_state in ("COUNTDOWN", "RECORDING", "AUTO_RECORDING")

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
                    # Don't trigger auto-recording while holding Undo or Send gestures
                    gest_active = (undo_hold_start is not None) or (send_hold_start is not None)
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
                            set_flash(f"Too short (<{AUTO_MIN_FRAMES}f) -- hold sign longer!", (45, 85, 165), icon="cross")

            # 2. Hands-Free Gesture Controls (active ONLY when NOT recording and phrase_tokens non-empty)
            gesture_hold_label = ""
            gesture_hold_frac = 0.0
            gesture_hold_col = (80, 235, 145)

            if not is_recording_active and phrase_tokens and now >= gesture_cooldown_until:
                if detect_crossed_wrists(v126, left_ok, right_ok):
                    send_hold_start = None
                    if undo_hold_start is None:
                        undo_hold_start = now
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
                    if send_hold_start is None:
                        send_hold_start = now
                    held = now - send_hold_start
                    gesture_hold_frac = min(1.0, held / GESTURE_HOLD_SEC)
                    gesture_hold_label = f"HOLD THUMBS-UP TO TRANSLATE... {gesture_hold_frac*100:.0f}%"
                    gesture_hold_col = (75, 240, 140)
                    if held >= GESTURE_HOLD_SEC:
                        send_hold_start = None
                        gesture_cooldown_until = now + GESTURE_COOLDOWN_SEC
                        set_flash("GESTURE SEND: Translating full phrase!", (35, 165, 80), icon="check", duration=1.4)
                        trigger_translate()
                else:
                    undo_hold_start = None
                    send_hold_start = None
            else:
                undo_hold_start = None
                send_hold_start = None

            # 3. Compose Left Pane (640 x 540)
            draw_live_mediapipe_overlay(raw_640, results)
            display_frame = cv2.flip(raw_640, 1)
            draw_framing_guide(display_frame)

            left = np.full((540, 640, 3), (22, 26, 36), dtype=np.uint8)
            left[0:480, 0:640] = display_frame

            # Reference Mode Corner PiP (bottom-right of webcam area)
            cur_speed = SPEED_LEVELS[speed_idx]
            if ref_mode:
                if ref_clip_seq is None:
                    reload_reference_clip()
                if not paused:
                    ref_pos = (ref_pos + dt * 30.0 * cur_speed) % len(ref_clip_seq)
                r_idx = int(ref_pos) % len(ref_clip_seq)
                ref_gloss = concepts[ref_idx]["gloss"].upper()
                pip_img = render_pip_reference(ref_clip_seq[r_idx], f"REF {src_lang().upper()}: {ref_gloss}")
                ph, pw = pip_img.shape[:2]
                left[460 - ph : 460, 632 - pw : 632] = pip_img

            # Top HUD backdrop
            overlay = left.copy()
            hud_h = 112 if ref_mode else 90
            cv2.rectangle(overlay, (0, 0), (640, hud_h), (18, 22, 32), -1)
            cv2.addWeighted(overlay, 0.78, left, 0.22, 0, left)

            fps_window.append(time.perf_counter() - now)
            avg_fps = 1.0 / max(float(np.mean(fps_window)), 1e-6)

            mode_str = "MODE: ASL -> ISL (SVO -> SOV)" if direction == "asl_to_isl" else "MODE: ISL -> ASL (SOV -> SVO)"
            cv2.putText(left, mode_str, (12, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.57, (110, 245, 195), 2)
            cv2.putText(left, f"{avg_fps:4.1f} FPS", (544, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (130, 245, 175), 2)

            lh_txt = "OK" if left_ok else "NO"
            rh_txt = "OK" if right_ok else "NO"
            lh_col = (80, 255, 120) if left_ok else (120, 125, 145)
            rh_col = (70, 185, 255) if right_ok else (120, 125, 145)
            cap_lbl = "AUTO" if auto_mode else "MANUAL"
            cv2.putText(left, f"L-Hand: {lh_txt}", (12, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.49, lh_col, 2)
            cv2.putText(left, f"| R-Hand: {rh_txt}", (120, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.49, rh_col, 2)
            cv2.putText(left, f"| Cap: {cap_lbl}", (256, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.49, (220, 230, 245), 1)
            cv2.putText(left, banner_text, (12, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.50, banner_color, 2)

            if ref_mode:
                ref_gloss = concepts[ref_idx]["gloss"].upper()
                cv2.putText(
                    left,
                    f"REFERENCE TARGET ({src_lang().upper()}): {ref_gloss} ({ref_idx+1}/{len(concepts)})  [N] Next  [B] Prev",
                    (12, 98),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.48,
                    (105, 225, 255),
                    2,
                )

            # Recording progress bar & border
            if progress_frac is not None:
                cv2.rectangle(left, (0, hud_h - 6), (640, hud_h), (45, 45, 60), -1)
                cv2.rectangle(left, (0, hud_h - 6), (int(640 * progress_frac), hud_h), (65, 75, 255), -1)
                cv2.rectangle(left, (2, hud_h + 2), (638, 462), (65, 75, 255), 3)
            elif rec_state == "COUNTDOWN":
                cv2.rectangle(left, (2, hud_h + 2), (638, 462), (70, 225, 255), 3)

            # Hands-free gesture hold bar (Undo / Send)
            if gesture_hold_label:
                gy = hud_h + 10
                cv2.rectangle(left, (20, gy), (620, gy + 34), (24, 30, 44), -1)
                cv2.rectangle(left, (20, gy), (20 + int(600 * gesture_hold_frac), gy + 34), gesture_hold_col, -1)
                cv2.rectangle(left, (20, gy), (620, gy + 34), (240, 248, 255), 1)
                cv2.putText(left, gesture_hold_label, (34, gy + 23), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (15, 20, 28), 2)
            elif now < flash_until and flash_text:
                _draw_flash_banner(left, flash_text, flash_color, icon=flash_icon, y_top=hud_h + 8)

            # Bottom Bar: ONLY user's captured signs + Top-3 swap chips + compact hotkeys
            cv2.rectangle(left, (0, 464), (640, 540), (24, 29, 42), -1)
            if phrase_tokens:
                cap_str = " ".join(f"[{i+1}. {t[1]}]" for i, t in enumerate(phrase_tokens))
            else:
                cap_str = "(empty -- press SPACE to sign)"
            cv2.putText(
                left,
                f"CAPTURED ({src_lang().upper()}): {cap_str[:46]}",
                (10, 486),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (255, 234, 130),
                2,
            )

            if last_top3:
                x_chip = 10
                for idx, (_, g, c) in enumerate(last_top3):
                    chip = f"[{idx+1}] {g} {c*100:.0f}%"
                    c_w = len(chip) * 8 + 14
                    bg = (42, 118, 72) if idx == 0 else (42, 50, 68)
                    cv2.rectangle(left, (x_chip, 494), (min(630, x_chip + c_w), 514), bg, -1)
                    cv2.putText(left, chip, (x_chip + 6, 509), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (240, 246, 255), 1)
                    x_chip += c_w + 8
            else:
                cv2.putText(
                    left,
                    "Hands-free: Cross-Wrists (0.7s) = Undo  |  Thumbs-Up (0.7s) = Translate",
                    (10, 509),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.40,
                    (155, 195, 230),
                    1,
                )

            cv2.putText(
                left,
                "[SPACE] Rec [R] Re-Rec [1-3] Swap [BKSP] Undo [ENTER] Go [G] Ref [A] Auto [V] Test [D] Demo",
                (8, 531),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.34,
                (180, 192, 212),
                1,
            )

            # 4. Compose Right Pane (640 x 540)
            cur_vec = None
            active_w = -1
            is_trans = False
            r_header = playback_header_override or (
                "Target: ISL Skeleton" if direction == "asl_to_isl" else "Target: ASL Skeleton"
            )
            r_glosses = playback_glosses
            r_badge = right_badge
            r_badge_col = right_badge_col

            if playback_seq is not None and len(playback_seq) > 0:
                if not paused:
                    playback_pos = (playback_pos + dt * 30.0 * cur_speed) % len(playback_seq)
                p_idx = int(playback_pos) % len(playback_seq)
                cur_vec = playback_seq[p_idx]
                is_trans = any(s <= p_idx < e for s, e in playback_spans)
                active_w = min(len(playback_glosses) - 1, p_idx // 36)
            elif ref_mode and ref_clip_seq is not None:
                # Before recording in Reference Mode, also display the large source reference on right pane
                r_idx = int(ref_pos) % len(ref_clip_seq)
                ref_gloss = concepts[ref_idx]["gloss"].upper()
                cur_vec = ref_clip_seq[r_idx]
                r_header = f"Reference Demo ({src_lang().upper()}): {ref_gloss}"
                r_glosses = [ref_gloss]
                active_w = 0
                r_badge = f"Watch how to sign '{ref_gloss}', then press [SPACE]!"
                r_badge_col = (105, 225, 255)

            right = render_skeleton_frame(
                vec_255=cur_vec,
                width=640,
                height=540,
                header_text=r_header,
                phrase_glosses=r_glosses,
                active_word_idx=active_w,
                is_transition=is_trans,
                latency_ms=last_e2e_ms,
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
            elif key == 32:  # SPACE -> Guided Push-to-Sign
                if auto_mode:
                    auto_mode = False
                if rec_state not in ("COUNTDOWN", "RECORDING"):
                    rec_state = "COUNTDOWN"
                    state_t0 = time.perf_counter()
                    clear_episode()
            elif key in (ord("r"), ord("R")):  # R -> Re-record last word directly
                if phrase_tokens:
                    removed = phrase_tokens.pop()
                    print(f"[RE-RECORD] Popped '{removed[1]}' and starting fresh 2.2s capture...")
                auto_mode = False
                rec_state = "COUNTDOWN"
                state_t0 = time.perf_counter()
                clear_episode()
            elif key in (ord("g"), ord("G")):  # G -> Toggle Reference & Practice Verify Mode
                ref_mode = not ref_mode
                if ref_mode:
                    reload_reference_clip()
                    playback_seq = None
                    playback_glosses = []
                    playback_header_override = None
                    print(f"[REF MODE ON] Target ({src_lang().upper()}): {concepts[ref_idx]['gloss']} ({ref_idx+1}/{len(concepts)})")
                else:
                    print("[REF MODE OFF]")
            elif key in (ord("n"), ord("N")):  # N -> Next reference word
                if ref_mode:
                    ref_idx = (ref_idx + 1) % len(concepts)
                    reload_reference_clip()
                    playback_seq = None
                    playback_glosses = []
                    playback_header_override = None
                    print(f"[REF NEXT] {concepts[ref_idx]['gloss']} ({ref_idx+1}/{len(concepts)})")
            elif key in (ord("b"), ord("B")):  # B -> Previous reference word
                if ref_mode:
                    ref_idx = (ref_idx - 1) % len(concepts)
                    reload_reference_clip()
                    playback_seq = None
                    playback_glosses = []
                    playback_header_override = None
                    print(f"[REF PREV] {concepts[ref_idx]['gloss']} ({ref_idx+1}/{len(concepts)})")
            elif key in (ord("a"), ord("A")):  # A -> Toggle Auto Hands-Up mode
                auto_mode = not auto_mode
                rec_state = "AUTO_IDLE" if auto_mode else "IDLE"
                hands_up_streak = 0
                hands_down_since = None
                auto_pre_buf.clear()
                clear_episode()
                print(f"[CAPTURE MODE] {'AUTO (Hands-Up -> Hands-Down)' if auto_mode else 'MANUAL ([SPACE])'}")
            elif key in (ord("1"), ord("2"), ord("3")):  # 1/2/3 -> Swap last captured word
                pick = key - ord("1")
                if phrase_tokens and pick < len(last_top3):
                    cid, gloss, conf = last_top3[pick]
                    phrase_tokens[-1] = (cid, gloss, id_to_pos[cid])
                    set_flash(f"SWAPPED TO #{pick+1}: {gloss} ({conf*100:.1f}%)", (42, 130, 175), icon="check", duration=1.4)
                    preview_single_word(cid, gloss, badge=f"Swapped to #{pick+1}: {gloss} ({conf*100:.1f}%)")
                    print(f"[SWAP] Last word -> #{pick+1}: '{gloss}' ({conf*100:.1f}%)")
            elif key == 8:  # BACKSPACE -> Undo last word
                perform_undo(via_gesture=False)
            elif key in (13, 10):  # ENTER -> Translate full phrase
                trigger_translate()
            elif key in (ord("v"), ord("V")):  # V -> Verify random real held-out test clip
                trigger_verify_test_clip()
            elif key in (ord("d"), ord("D")):  # D -> Manual Demo Phrase
                trigger_demo_phrase()
            elif key == 9:  # TAB -> Flip direction
                direction = "isl_to_asl" if direction == "asl_to_isl" else "asl_to_isl"
                phrase_tokens.clear()
                last_top3 = []
                right_badge = ""
                playback_seq = None
                playback_glosses = []
                playback_header_override = None
                rec_state = "AUTO_IDLE" if auto_mode else "IDLE"
                clear_episode()
                if ref_mode:
                    reload_reference_clip()
                print(f"[MODE] Switched to {direction.upper()} (active model: {active_clf().ckpt_path.name})")
            elif key in (ord("p"), ord("P")):
                paused = not paused
                print(f"[PLAYBACK] {'PAUSED' if paused else 'RESUMED'}")
            elif key in (ord("-"), ord("_"), ord("[")):
                speed_idx = max(0, speed_idx - 1)
                print(f"[SPEED] {SPEED_LEVELS[speed_idx]}x")
            elif key in (ord("+"), ord("="), ord("]")):
                speed_idx = min(len(SPEED_LEVELS) - 1, speed_idx + 1)
                print(f"[SPEED] {SPEED_LEVELS[speed_idx]}x")
            elif key in (ord("c"), ord("C")):
                phrase_tokens.clear()
                last_top3 = []
                right_badge = ""
                playback_seq = None
                playback_glosses = []
                playback_header_override = None
                playback_pos = 0.0
                paused = False
                last_e2e_ms = None
                rec_state = "AUTO_IDLE" if auto_mode else "IDLE"
                clear_episode()
                print("[CLEAR] Cleared phrase buffer & target playback.")

    cap.release()
    cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive Complete-Sign ASL <-> ISL Live Translator.")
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

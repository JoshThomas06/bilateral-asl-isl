"""Module 6: Real-Time 25–30 FPS Split-Screen Bidirectional ASL <-> ISL Live Demo.

Features:
  - Un-flipped MediaPipe Holistic extraction (`model_complexity=0`, `320x240`
    inference copy) so Left/Right hand channels match INCLUDE-50 & WLASL training
    data exactly, with horizontal mirror applied purely for left-pane display.
  - EMA probability smoothing (`0.75 * prev + 0.25 * curr`) + 10-frame wrist
    motion-energy idle gate to eliminate flickering predictions at rest.
  - Clean left-pane overlay: torso/arms only (shoulders -> elbows -> wrists),
    detailed 21-keypoint L/R hand skeletons, and smooth eyebrow/lip polylines.
  - Clean right-pane 2D target skeleton (`cx=320, cy=285, scale=105`) with
    neck connector, smooth eyebrow/lip polylines, pause (`P`), and adjustable
    playback speed (`-`/`+` or `[`/`]`, default `0.6x`).
  - Controls:
      * [SPACE]     Capture current 30-frame window -> print Top-3 & append Top-1
      * [BACKSPACE] Undo last captured word
      * [ENTER]     SVO<->SOV grammar reorder + cubic-spline stitch & play
      * [D]         Instant Demo Phrase (`WE PAINT RED HOUSE` <-> `WE RED HOUSE PAINT`)
      * [TAB]       Toggle `ASL -> ISL` <-> `ISL -> ASL`
      * [P]         Pause / Resume right-pane playback
      * [-/+ or [/]] Decrease / Increase playback speed (0.25x .. 1.5x)
      * [C]         Clear phrase buffer & reset right pane
      * [Q] / [ESC] Quit
"""

from __future__ import annotations

import argparse
import importlib.util
import json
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

# Left-pane clean pose edges (raw MediaPipe Pose 33 indices: torso + arms ONLY, no 0-10 or 17-22)
RAW_TORSO_ARM_EDGES = [
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
    (11, 23), (12, 24), (23, 24),
]
RAW_TORSO_ARM_JOINTS = (11, 12, 13, 14, 15, 16)

# Raw FaceMesh eyebrow & lip polyline indices (matching FACE_NMM_INDICES)
RAW_RIGHT_BROW = [70, 63, 105, 66, 107]
RAW_LEFT_BROW = [336, 296, 334, 293, 300]
RAW_LIPS_LOOP = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 17]

# Right-pane extracted 15 upper-body local indices:
# [0:nose, 1:L_sh(11), 2:R_sh(12), 3:L_elb(13), 4:R_elb(14), 5:L_wri(15), 6:R_wri(16),
#  7..12:pose hand tips (unused), 13:L_hip(23), 14:R_hip(24)]
UPPER_BODY_EDGES = [
    (1, 2), (1, 3), (3, 5), (2, 4), (4, 6),
    (1, 13), (2, 14), (13, 14),
]
HAND_EDGES = list(mp.solutions.hands.HAND_CONNECTIONS)

# Right-pane canonical projection constants (generous head/torso/hand margins)
SKELETON_CX = 320
SKELETON_CY = 285
SKELETON_SCALE = 105.0

# Playback speed ladder (default 0.6x for readable signing)
SPEED_LEVELS = [0.25, 0.5, 0.6, 0.75, 1.0, 1.5]
DEFAULT_SPEED_IDX = 2  # 0.6x

# Live smoothing & motion-energy gate
EMA_PREV_WEIGHT = 0.75
EMA_CURR_WEIGHT = 0.25
IDLE_MOTION_THRESH = 0.020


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


def _draw_hand_clean(frame_bgr: np.ndarray, hand_landmarks, line_color: Tuple[int, int, int], dot_color: Tuple[int, int, int]) -> None:
    if hand_landmarks is None:
        return
    h, w = frame_bgr.shape[:2]
    pts = [
        (int(round(lm.x * w)), int(round(lm.y * h)))
        for lm in hand_landmarks.landmark
    ]
    for a, b in HAND_EDGES:
        cv2.line(frame_bgr, pts[a], pts[b], line_color, 2, cv2.LINE_AA)
    for pt in pts:
        cv2.circle(frame_bgr, pt, 3, dot_color, -1, cv2.LINE_AA)


def draw_live_mediapipe_overlay(frame_bgr: np.ndarray, results) -> None:
    """Draw clean torso/arms, detailed 21-pt L/R hands, and eyebrow/lip polylines on un-flipped `frame_bgr`.

    Deliberately omits cluttered pose-face (0-10) and pose-hand (17-22) lines.
    """
    h, w = frame_bgr.shape[:2]

    # 1. Clean torso + arms (shoulders -> elbows -> wrists + torso box)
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

    # 2. Detailed 21-point Left Hand (green) & Right Hand (orange)
    _draw_hand_clean(frame_bgr, results.left_hand_landmarks, (60, 235, 115), (150, 255, 185))
    _draw_hand_clean(frame_bgr, results.right_hand_landmarks, (50, 165, 255), (145, 215, 255))

    # 3. Smooth eyebrow & lip polylines from FaceMesh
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
            cv2.polylines(frame_bgr, [pts], isClosed=is_closed, color=(245, 195, 255), thickness=2, lineType=cv2.LINE_AA)


def _project_points(
    pts_xyz: np.ndarray,
    cx: int = SKELETON_CX,
    cy: int = SKELETON_CY,
    scale: float = SKELETON_SCALE,
) -> np.ndarray:
    """Map shoulder-centered normalized (x, y) explicitly to (cx + x*scale, cy + y*scale)."""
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
) -> np.ndarray:
    """Render a shoulder-centered 255D pose vector cleanly inside a 640x540 canvas."""
    canvas = np.full((height, width, 3), (18, 22, 32), dtype=np.uint8)

    # Subtle reference crosshair at shoulder origin (cx=320, cy=285)
    cv2.line(canvas, (SKELETON_CX, 48), (SKELETON_CX, height - 80), (30, 36, 50), 1)
    cv2.line(canvas, (20, SKELETON_CY), (width - 20, SKELETON_CY), (30, 36, 50), 1)

    if vec_255 is not None and vec_255.shape[0] == 255:
        upper = vec_255[0:45].reshape(15, 3)
        l_hand = vec_255[45:108].reshape(21, 3)
        r_hand = vec_255[108:171].reshape(21, 3)
        face = vec_255[171:255].reshape(28, 3)

        body_layer = canvas.copy()
        has_upper = bool(np.any(upper != 0.0))
        has_face = bool(np.any(face != 0.0))

        u_px = _project_points(upper) if has_upper else None
        f_px = _project_points(face) if has_face else None

        # Subtle neck connector: shoulder midpoint -> chin (face[15]) or nose (upper[0])
        if u_px is not None:
            sh_mid = ((u_px[1] + u_px[2]) // 2).astype(np.int32)
            neck_top = f_px[15] if f_px is not None else u_px[0]
            cv2.line(body_layer, tuple(sh_mid), tuple(neck_top), (140, 155, 185), 2, cv2.LINE_AA)

        # 1. Clean upper body (shoulders -> elbows -> wrists + torso)
        if u_px is not None:
            for a, b in UPPER_BODY_EDGES:
                cv2.line(body_layer, tuple(u_px[a]), tuple(u_px[b]), (255, 220, 80), 4, cv2.LINE_AA)
            for idx in (1, 2, 3, 4, 5, 6):
                cv2.circle(body_layer, tuple(u_px[idx]), 5, (255, 245, 160), -1, cv2.LINE_AA)

        # 2. Face NMM smooth eyebrow & lip polylines + eye/nose/chin anchors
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

        # 3. Left hand — all 21 bones (bright neon green)
        if np.any(l_hand != 0.0):
            lh_px = _project_points(l_hand)
            for a, b in HAND_EDGES:
                cv2.line(body_layer, tuple(lh_px[a]), tuple(lh_px[b]), (75, 255, 125), 3, cv2.LINE_AA)
            for pt in lh_px:
                cv2.circle(body_layer, tuple(pt), 3, (175, 255, 195), -1, cv2.LINE_AA)

        # 4. Right hand — all 21 bones (bright vivid orange)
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
            "Press [D] for instant Demo Phrase",
            (130, height // 2 - 14),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.68,
            (130, 235, 190),
            2,
        )
        cv2.putText(
            canvas,
            "or [SPACE] capture + [ENTER] translate",
            (122, height // 2 + 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (175, 185, 205),
            1,
        )

    # Top status bar
    cv2.rectangle(canvas, (0, 0), (width, 44), (28, 34, 48), -1)
    cv2.putText(canvas, header_text, (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (240, 244, 252), 2)
    spd_label = f"{speed_text} [PAUSED]" if paused else speed_text
    spd_col = (95, 195, 255) if paused else (110, 245, 165)
    cv2.putText(canvas, spd_label, (width - 210 if paused else width - 135, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.52, spd_col, 2)

    # Color legend under header
    cv2.putText(canvas, "Body", (14, 64), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (255, 220, 80), 1)
    cv2.putText(canvas, "L-Hand", (66, 64), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (75, 255, 125), 1)
    cv2.putText(canvas, "R-Hand", (134, 64), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (55, 175, 255), 1)
    cv2.putText(canvas, "Face NMM", (202, 64), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (245, 200, 255), 1)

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
            canvas,
            "Translated Gloss: --",
            (16, height - 42),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (145, 155, 175),
            1,
        )

    footer_txt = (
        f"E2E: {latency_ms:.2f} ms | [P] Pause  [-/+] Speed  [D] Demo"
        if latency_ms is not None
        else "[P] Pause  [-/+] Speed  [D] Instant Demo Phrase"
    )
    cv2.putText(canvas, footer_txt, (16, height - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (165, 190, 220), 1)
    return canvas


def _compute_wrist_motion_energy(buf_255: deque, lookback: int = 10) -> float:
    """Average Euclidean wrist displacement over the last `lookback` frames."""
    if len(buf_255) < 2:
        return 0.0
    n = min(lookback, len(buf_255))
    recent = np.stack(list(buf_255)[-n:], axis=0)  # (n, 255)
    wrists = recent[:, 15:21].reshape(n, 2, 3)  # L_wrist + R_wrist
    diffs = np.linalg.norm(wrists[1:] - wrists[:-1], axis=-1)
    return float(np.mean(diffs))


def run_verify_render(
    isl_ckpt: Path,
    asl_ckpt: Path,
    config_path: Path = Path("configs/concept_map.json"),
    out_img: Path = Path("results/plots/debug_skeleton_check.png"),
) -> None:
    """Quick verification: tests model inference, fast 320x240 Holistic FPS, and right-pane framing."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    concepts = json.loads(config_path.read_text(encoding="utf-8"))
    by_gloss = {c["gloss"].upper(): (int(c["concept_id"]), c["gloss"].upper(), c["pos_tag"].upper()) for c in concepts}

    isl_clf = SignClassifier(isl_ckpt, device)
    asl_clf = SignClassifier(asl_ckpt, device)

    # 1. Verify inference on canonical PAINT clips
    sample_isl_full = np.load(Path("data/canonical_poses/isl/30.npy"))
    sample_isl_hands = np.concatenate([sample_isl_full[:, 45:108], sample_isl_full[:, 108:171]], axis=-1)
    print(f"[VERIFY] ISL ({isl_ckpt.name}) on PAINT -> Top-3: {isl_clf.predict_topk(sample_isl_hands, sample_isl_full, 3)}")

    sample_asl_full = np.load(Path("data/canonical_poses/asl/30.npy"))
    sample_asl_hands = np.concatenate([sample_asl_full[:, 45:108], sample_asl_full[:, 108:171]], axis=-1)
    print(f"[VERIFY] ASL ({asl_ckpt.name}) on PAINT -> Top-3: {asl_clf.predict_topk(sample_asl_hands, sample_asl_full, 3)}")

    # 2. Measure live-mode 320x240 + model_complexity=0 FPS on 40 real frames
    sample_videos = sorted(Path("data/raw_isl").rglob("*.MOV"))[:1]
    if sample_videos:
        cap = cv2.VideoCapture(str(sample_videos[0]))
        frames_320 = []
        while len(frames_320) < 40:
            ok, f = cap.read()
            if not ok:
                break
            frames_320.append(cv2.resize(f, (320, 240), interpolation=cv2.INTER_AREA))
        cap.release()
        with mp.solutions.holistic.Holistic(
            static_image_mode=False,
            model_complexity=0,
            refine_face_landmarks=False,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        ) as holistic:
            for f in frames_320[:5]:
                extract_frame_with_results(f, holistic)
            t0 = time.perf_counter()
            for f in frames_320:
                extract_frame_with_results(f, holistic)
            elapsed = time.perf_counter() - t0
            print(f"[VERIFY] Live Holistic (complexity=0, 320x240): {len(frames_320)/elapsed:.1f} FPS ({elapsed/len(frames_320)*1000:.1f} ms/frame)")

    # 3. Render updated scale=105, cy=285 target skeleton with neck + smooth polylines
    demo_tokens = [by_gloss[g] for g in ["WE", "PAINT", "RED", "HOUSE"]]
    t0 = time.perf_counter()
    reordered = reorder_phrase(demo_tokens, direction="asl_to_isl")
    stitched, spans = stitch_poses_with_boundaries([t[0] for t in reordered], target_lang="isl", transition_frames=6)
    e2e_ms = (time.perf_counter() - t0) * 1000.0
    glosses = [t[1] for t in reordered]

    img = render_skeleton_frame(
        vec_255=stitched[15],
        header_text="Target: ISL Skeleton",
        phrase_glosses=glosses,
        active_word_idx=0,
        is_transition=False,
        latency_ms=e2e_ms,
        speed_text="Speed: 0.6x",
        paused=False,
    )
    out_img.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_img), img)
    print(f"[VERIFY] Saved updated right-pane check -> {out_img}")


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
    if not sample_videos:
        raise FileNotFoundError("No sample video found in data/raw_isl/ or data/raw_asl/ for headless benchmark.")
    cap = cv2.VideoCapture(str(sample_videos[0]))
    sample_frames = []
    while len(sample_frames) < 40:
        ok, frame = cap.read()
        if not ok:
            break
        sample_frames.append(cv2.resize(frame, (320, 240), interpolation=cv2.INTER_AREA))
    cap.release()
    assert sample_frames, "Failed to read sample video frames!"

    sample_phrase_asl = [by_gloss[g] for g in ["WE", "PAINT", "RED", "HOUSE"]]
    mp_times, bilstm_times, grammar_times, stitch_times, render_times = [], [], [], [], []
    seq_126 = np.zeros((30, 126), dtype=np.float32)
    seq_255 = np.zeros((30, 255), dtype=np.float32)

    with mp.solutions.holistic.Holistic(
        static_image_mode=False,
        model_complexity=0,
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
    per_frame_ms = mp_ms + render_ms
    live_fps = 1000.0 / max(per_frame_ms, 1e-6)
    phrase_trigger_e2e_ms = bilstm_ms + grammar_ms + stitch_ms + render_ms
    total_e2e_ms = mp_ms + phrase_trigger_e2e_ms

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

    print(
        f"[BENCHMARK] MediaPipe(320x240, c=0)={mp_ms:.2f}ms | Bi-LSTM={bilstm_ms:.2f}ms | "
        f"Live Loop={live_fps:.2f} FPS | Phrase E2E={phrase_trigger_e2e_ms:.2f}ms"
    )
    return existing


def run_live_webcam(
    isl_ckpt: Path,
    asl_ckpt: Path,
    config_path: Path = Path("configs/concept_map.json"),
    camera_index: int = 0,
) -> None:
    """Launch interactive 1280x540 split-screen live bidirectional webcam translator."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    concepts = json.loads(config_path.read_text(encoding="utf-8"))
    id_to_pos: Dict[int, str] = {int(c["concept_id"]): c["pos_tag"].upper() for c in concepts}
    by_gloss: Dict[str, Tuple[int, str, str]] = {
        c["gloss"].upper(): (int(c["concept_id"]), c["gloss"].upper(), c["pos_tag"].upper())
        for c in concepts
    }

    isl_clf = SignClassifier(isl_ckpt, device)
    asl_clf = SignClassifier(asl_ckpt, device)
    print(f"[MODEL] ISL: {isl_ckpt} (mode={isl_clf.mode}, dim={isl_clf.input_dim}, vel={isl_clf.use_velocity})")
    print(f"[MODEL] ASL: {asl_ckpt} (mode={asl_clf.mode}, dim={asl_clf.input_dim}, vel={asl_clf.use_velocity})")

    cap, used_idx, backend_name = open_webcam(camera_index)

    direction = "asl_to_isl"
    buf_126: deque = deque(maxlen=30)
    buf_255: deque = deque(maxlen=30)

    phrase_tokens: List[Tuple[int, str, str]] = []
    phrase_confs: List[float] = []
    ema_probs: Optional[np.ndarray] = None
    idle_streak = 0
    live_hud_text = "IDLE / READY (Sign to translate)"
    live_hud_is_idle = True
    last_top3_hud = ""

    # Playback state (smooth delta-time frame accumulator with speed & pause)
    playback_seq: Optional[np.ndarray] = None
    playback_spans: List[Tuple[int, int]] = []
    playback_glosses: List[str] = []
    playback_pos: float = 0.0
    speed_idx: int = DEFAULT_SPEED_IDX
    paused: bool = False
    last_e2e_ms: Optional[float] = None

    fps_window: deque = deque(maxlen=25)
    frame_counter = 0
    prev_loop_t = time.perf_counter()

    def active_clf() -> SignClassifier:
        return asl_clf if direction == "asl_to_isl" else isl_clf

    def trigger_manual_capture() -> None:
        nonlocal last_top3_hud
        if len(buf_255) < 5:
            print("[CAPTURE] Buffer too short (<5 frames) — wait 1 second and press SPACE again.")
            return
        s126 = np.stack(list(buf_126), axis=0)
        s255 = np.stack(list(buf_255), axis=0)
        clf = active_clf()
        probs = clf.predict_probs(s126, s255)
        if ema_probs is not None:
            probs = 0.5 * ema_probs + 0.5 * probs
        top_idxs = np.argsort(probs)[::-1][:3]
        top3 = [(int(i), clf.glosses[int(i)], float(probs[int(i)])) for i in top_idxs]
        cid, gloss, conf = top3[0]
        phrase_tokens.append((cid, gloss, id_to_pos[cid]))
        phrase_confs.append(conf)
        top3_str = " | ".join(f"{i+1}.{g} ({c*100:.1f}%)" for i, (_, g, c) in enumerate(top3))
        last_top3_hud = f"Captured: {top3_str}"
        print(f"[SPACE CAPTURE -> {direction.upper()}] {top3_str}  ==> Appended '{gloss}'")

    def trigger_translate(tokens_override: Optional[List[Tuple[int, str, str]]] = None) -> None:
        nonlocal playback_seq, playback_spans, playback_glosses, playback_pos, paused, last_e2e_ms
        src_tokens = tokens_override if tokens_override is not None else phrase_tokens
        if not src_tokens:
            print("[TRANSLATE] Phrase buffer is empty. Press [SPACE] to capture or [D] for demo phrase.")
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
        src_str = " ".join(t[1] for t in src_tokens)
        out_str = " ".join(playback_glosses)
        print(
            f"[TRANSLATE {direction.upper()}] '{src_str}'  ==>  '{out_str}' "
            f"({len(seq)} frames @ {SPEED_LEVELS[speed_idx]}x, {last_e2e_ms:.2f} ms)"
        )

    def trigger_demo_phrase() -> None:
        nonlocal phrase_tokens, phrase_confs, last_top3_hud
        demo_glosses = ["WE", "PAINT", "RED", "HOUSE"] if direction == "asl_to_isl" else ["WE", "RED", "HOUSE", "PAINT"]
        phrase_tokens = [by_gloss[g] for g in demo_glosses]
        phrase_confs = [1.0] * len(phrase_tokens)
        last_top3_hud = f"Demo Loaded: {' '.join(demo_glosses)}"
        trigger_translate(phrase_tokens)

    print("\n=== LIVE CONTROLS ===")
    print("  [SPACE]     Capture current 30-frame window & append Top-1 (prints Top-3)")
    print("  [BACKSPACE] Undo last captured word")
    print("  [ENTER]     Translate phrase (SVO<->SOV + Cubic-Spline) & play on right pane")
    print("  [D]         Instant Demo Phrase (WE PAINT RED HOUSE <-> WE RED HOUSE PAINT)")
    print("  [TAB]       Switch ASL -> ISL / ISL -> ASL (try ISL -> ASL for 96.7% model!)")
    print("  [P]         Pause / Resume right-pane skeleton playback")
    print("  [- / +]     Decrease / Increase playback speed (0.25x .. 1.5x, default 0.6x)")
    print("  [C]         Clear buffer & reset right pane")
    print("  [Q] / [ESC] Quit\n")

    with mp.solutions.holistic.Holistic(
        static_image_mode=False,
        model_complexity=0,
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

            # 1. CRITICAL: Keep raw_frame UN-FLIPPED for MediaPipe so L/R hand channels match training data!
            raw_640 = cv2.resize(raw_frame, (640, 480), interpolation=cv2.INTER_LINEAR)
            small_320 = cv2.resize(raw_640, (320, 240), interpolation=cv2.INTER_AREA)

            v126, v255, left_ok, right_ok, results = extract_frame_with_results(small_320, holistic)
            buf_126.append(v126)
            buf_255.append(v255)
            frame_counter += 1

            # 2. Draw clean skeleton on UN-FLIPPED 640x480 frame, THEN mirror purely for natural preview!
            draw_live_mediapipe_overlay(raw_640, results)
            display_frame = cv2.flip(raw_640, 1)

            # 3. Live EMA smoothing + 10-frame motion-energy idle gate (Bi-LSTM only every 4 frames)
            if len(buf_255) >= 10 and (frame_counter % 4 == 0):
                motion_energy = _compute_wrist_motion_energy(buf_255, lookback=10)
                if (not left_ok and not right_ok) or motion_energy < IDLE_MOTION_THRESH:
                    idle_streak += 1
                    live_hud_text = "IDLE / READY (Sign to translate)"
                    live_hud_is_idle = True
                    if idle_streak >= 3:
                        ema_probs = None
                else:
                    idle_streak = 0
                    s126 = np.stack(list(buf_126), axis=0)
                    s255 = np.stack(list(buf_255), axis=0)
                    clf = active_clf()
                    curr_probs = clf.predict_probs(s126, s255)
                    if ema_probs is None or ema_probs.shape != curr_probs.shape:
                        ema_probs = curr_probs
                    else:
                        ema_probs = EMA_PREV_WEIGHT * ema_probs + EMA_CURR_WEIGHT * curr_probs
                    best_id = int(np.argmax(ema_probs))
                    best_conf = float(ema_probs[best_id])
                    live_hud_text = f"Top-1 Live Guess: {clf.glosses[best_id]} ({best_conf * 100:.1f}%)"
                    live_hud_is_idle = False

            # Compose left pane (640 x 540)
            left = np.full((540, 640, 3), (22, 26, 36), dtype=np.uint8)
            left[0:480, 0:640] = display_frame

            # Semi-transparent top HUD backdrop (drawn AFTER flip so text is crisp & un-mirrored)
            overlay = left.copy()
            cv2.rectangle(overlay, (0, 0), (640, 88), (18, 22, 32), -1)
            cv2.addWeighted(overlay, 0.72, left, 0.28, 0, left)

            fps_window.append(time.perf_counter() - now)
            avg_fps = 1.0 / max(float(np.mean(fps_window)), 1e-6)

            mode_str = "MODE: ASL -> ISL (SVO -> SOV)" if direction == "asl_to_isl" else "MODE: ISL -> ASL (SOV -> SVO)"
            cv2.putText(left, mode_str, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (110, 245, 195), 2)
            cv2.putText(left, f"{avg_fps:4.1f} FPS", (542, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (130, 245, 175), 2)

            lh_txt = "OK" if left_ok else "NO"
            rh_txt = "OK" if right_ok else "NO"
            lh_col = (80, 255, 120) if left_ok else (120, 125, 145)
            rh_col = (70, 185, 255) if right_ok else (120, 125, 145)

            cv2.putText(left, f"L-Hand: {lh_txt}", (12, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.52, lh_col, 2)
            cv2.putText(left, f"| R-Hand: {rh_txt}", (128, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.52, rh_col, 2)
            cv2.putText(
                left,
                f"| Buffer: {len(buf_255):2d}/30",
                (274, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (235, 240, 250),
                1,
            )

            hud_col = (145, 235, 190) if live_hud_is_idle else (255, 230, 115)
            cv2.putText(left, live_hud_text, (12, 76), cv2.FONT_HERSHEY_SIMPLEX, 0.54, hud_col, 2)

            # Bottom buffer & hotkeys bar
            cv2.rectangle(left, (0, 464), (640, 540), (24, 29, 42), -1)
            buf_str = " ".join(t[1] for t in phrase_tokens) if phrase_tokens else "(empty — press SPACE or D)"
            cv2.putText(left, f"Phrase: {buf_str[:54]}", (12, 488), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 232, 130), 2)
            if last_top3_hud:
                cv2.putText(left, last_top3_hud[:68], (12, 509), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (175, 210, 245), 1)
            cv2.putText(
                left,
                "[SPACE] Cap [BKSP] Undo [ENTER] Go [D] Demo [TAB] Mode [P] Pause [-/+] Spd [C] Clr",
                (8, 530),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.36,
                (180, 192, 212),
                1,
            )

            # 4. Compose right pane (640 x 540) with adjustable speed & pause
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
            )

            combined = np.concatenate([left, right], axis=1)  # 1280 x 540
            cv2.imshow(f"Bilateral ASL <-> ISL Live Translator (cam {used_idx}/{backend_name})", combined)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            elif key == 9:  # TAB
                direction = "isl_to_asl" if direction == "asl_to_isl" else "asl_to_isl"
                phrase_tokens.clear()
                phrase_confs.clear()
                ema_probs = None
                idle_streak = 0
                live_hud_text = "IDLE / READY (Sign to translate)"
                live_hud_is_idle = True
                playback_seq = None
                playback_glosses = []
                last_top3_hud = ""
                print(f"[MODE] Switched to {direction.upper()} (active model: {active_clf().ckpt_path.name})")
            elif key == 32:  # SPACE
                trigger_manual_capture()
            elif key == 8:  # BACKSPACE
                if phrase_tokens:
                    removed = phrase_tokens.pop()
                    phrase_confs.pop()
                    last_top3_hud = f"Undid: {removed[1]}"
                    print(f"[UNDO] Removed '{removed[1]}'")
            elif key in (13, 10):  # ENTER
                trigger_translate()
            elif key in (ord("d"), ord("D")):  # D -> Demo Phrase
                trigger_demo_phrase()
            elif key in (ord("p"), ord("P")):  # P -> Pause / Resume
                paused = not paused
                print(f"[PLAYBACK] {'PAUSED' if paused else 'RESUMED'} at frame {int(playback_pos)}")
            elif key in (ord("-"), ord("_"), ord("[")):  # Slower
                speed_idx = max(0, speed_idx - 1)
                print(f"[SPEED] {SPEED_LEVELS[speed_idx]}x")
            elif key in (ord("+"), ord("="), ord("]")):  # Faster
                speed_idx = min(len(SPEED_LEVELS) - 1, speed_idx + 1)
                print(f"[SPEED] {SPEED_LEVELS[speed_idx]}x")
            elif key in (ord("c"), ord("C")):
                phrase_tokens.clear()
                phrase_confs.clear()
                ema_probs = None
                playback_seq = None
                playback_glosses = []
                playback_pos = 0.0
                paused = False
                last_e2e_ms = None
                last_top3_hud = ""
                print("[CLEAR] Cleared phrase buffer & target playback.")

    cap.release()
    cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description="Real-time split-screen ASL <-> ISL live translator.")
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

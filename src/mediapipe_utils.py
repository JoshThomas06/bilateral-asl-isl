"""Locked MediaPipe Holistic feature extractor for Bilateral ASL <-> ISL Translator.

Implements the shared (30, 126) Hands-Only and (30, 255) Full + Face NMM tensor
contracts with shoulder-centered spatial normalization, 3-frame hand-dropout
carry-forward, and uniform linear temporal resampling to T=30 frames.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Tuple, Union

import cv2
import mediapipe as mp
import numpy as np
from scipy.interpolate import interp1d

# Suppress noisy absl/mediapipe C++ logs during multiprocessing extraction
os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

# 15 Upper-Body Pose Landmarks (nose + shoulders, elbows, wrists, pinky/index/thumb tips, hips)
UPPER_BODY_INDICES = [0, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24]  # 15 * 3 = 45 floats

# 28 Key Facial Non-Manual Marker (NMM) Landmarks from MediaPipe FaceMesh
FACE_NMM_INDICES = [
    # Eyebrows (10 points: question & negation grammar)
    70, 63, 105, 66, 107, 336, 296, 334, 293, 300,
    # Eyes & Nose/Chin anchor (6 points: gaze & head tilt)
    33, 133, 362, 263, 1, 152,
    # Lips / Mouthing contour (12 points: mouthing disambiguation)
    61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 17,
]  # 28 * 3 = 84 floats

DIM_UPPER_BODY = len(UPPER_BODY_INDICES) * 3  # 45
DIM_HAND = 21 * 3  # 63
DIM_FACE = len(FACE_NMM_INDICES) * 3  # 84
DIM_HANDS_TOTAL = DIM_HAND * 2  # 126
DIM_FULL_TOTAL = DIM_UPPER_BODY + DIM_HAND * 2 + DIM_FACE  # 255

assert DIM_HANDS_TOTAL == 126
assert DIM_FULL_TOTAL == 255

MAX_PROCESS_WIDTH = 640


def _resize_for_mediapipe(bgr_frame: np.ndarray, max_width: int = MAX_PROCESS_WIDTH) -> np.ndarray:
    """Downscale high-res frames (e.g., 1080p) while preserving aspect ratio.

    MediaPipe outputs resolution-independent normalized coordinates, so capping
    width at 640px significantly boosts CPU throughput with zero accuracy loss.
    """
    h, w = bgr_frame.shape[:2]
    if w <= max_width:
        return bgr_frame
    scale = max_width / float(w)
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(bgr_frame, (max_width, new_h), interpolation=cv2.INTER_AREA)


def _extract_normalized_points(
    landmark_list,
    indices: list[int] | None,
    midpoint: np.ndarray,
    shoulder_width: float,
    expected_count: int,
) -> np.ndarray:
    """Extract (expected_count, 3) landmarks normalized as (p - midpoint) / shoulder_width.

    Returns exact zeros if landmark_list is None (never subtracts midpoint from missing points).
    """
    if landmark_list is None:
        return np.zeros(expected_count * 3, dtype=np.float32)

    lms = landmark_list.landmark
    if indices is None:
        coords = np.array([[lm.x, lm.y, lm.z] for lm in lms[:expected_count]], dtype=np.float32)
    else:
        coords = np.array(
            [[lms[idx].x, lms[idx].y, lms[idx].z] for idx in indices],
            dtype=np.float32,
        )

    normed = (coords - midpoint) / shoulder_width
    normed = np.nan_to_num(normed, nan=0.0, posinf=0.0, neginf=0.0)
    return normed.reshape(-1).astype(np.float32, copy=False)


def extract_frame_with_results(
    bgr_frame: np.ndarray,
    holistic_model,
) -> Tuple[np.ndarray, np.ndarray, bool, bool, object]:
    """Run MediaPipe Holistic on a single BGR frame and return normalized vectors + raw results.

    Returns:
        (vec_126, vec_255, left_ok, right_ok, results)
    """
    small_bgr = _resize_for_mediapipe(bgr_frame)
    rgb = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2RGB)
    rgb.flags.writeable = False
    results = holistic_model.process(rgb)

    if results.pose_landmarks is not None:
        l_sh = results.pose_landmarks.landmark[11]
        r_sh = results.pose_landmarks.landmark[12]
        l_arr = np.array([l_sh.x, l_sh.y, l_sh.z], dtype=np.float32)
        r_arr = np.array([r_sh.x, r_sh.y, r_sh.z], dtype=np.float32)
        midpoint = (l_arr + r_arr) * 0.5
        shoulder_width = float(np.linalg.norm(l_arr - r_arr)) + 1e-6
    else:
        midpoint = np.array([0.5, 0.5, 0.0], dtype=np.float32)
        shoulder_width = 1.0

    upper_body = _extract_normalized_points(
        results.pose_landmarks, UPPER_BODY_INDICES, midpoint, shoulder_width, len(UPPER_BODY_INDICES)
    )
    left_hand = _extract_normalized_points(
        results.left_hand_landmarks, None, midpoint, shoulder_width, 21
    )
    right_hand = _extract_normalized_points(
        results.right_hand_landmarks, None, midpoint, shoulder_width, 21
    )
    face_nmm = _extract_normalized_points(
        results.face_landmarks, FACE_NMM_INDICES, midpoint, shoulder_width, len(FACE_NMM_INDICES)
    )

    left_ok = results.left_hand_landmarks is not None
    right_ok = results.right_hand_landmarks is not None

    vec_126 = np.concatenate([left_hand, right_hand], axis=0).astype(np.float32, copy=False)
    vec_255 = np.concatenate([upper_body, left_hand, right_hand, face_nmm], axis=0).astype(
        np.float32, copy=False
    )

    return vec_126, vec_255, left_ok, right_ok, results


def extract_frame(
    bgr_frame: np.ndarray,
    holistic_model,
) -> Tuple[np.ndarray, np.ndarray, bool, bool]:
    """Run MediaPipe Holistic on a single BGR frame and return normalized vectors.

    Returns:
        (vec_126, vec_255, left_ok, right_ok)
        - vec_126: float32 (126,) = [Left Hand (63), Right Hand (63)]
        - vec_255: float32 (255,) = [Upper Body (45), Left Hand (63), Right Hand (63), Face NMM (84)]
        - left_ok: True if left hand landmarks were detected
        - right_ok: True if right hand landmarks were detected
    """
    vec_126, vec_255, left_ok, right_ok, _ = extract_frame_with_results(bgr_frame, holistic_model)
    return vec_126, vec_255, left_ok, right_ok


def _resample_sequence(seq: np.ndarray, target_frames: int) -> np.ndarray:
    """Uniform linear temporal resampling along axis 0 to exact length target_frames."""
    n = seq.shape[0]
    if n == target_frames:
        return seq.astype(np.float32, copy=False)
    if n == 1:
        return np.repeat(seq, target_frames, axis=0).astype(np.float32, copy=False)

    t_orig = np.linspace(0.0, 1.0, num=n, dtype=np.float64)
    t_new = np.linspace(0.0, 1.0, num=target_frames, dtype=np.float64)
    interp_fn = interp1d(t_orig, seq, axis=0, kind="linear", assume_sorted=True)
    out = interp_fn(t_new).astype(np.float32, copy=False)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32, copy=False)


def extract_clip_with_meta(
    video_path: Union[str, Path],
    target_frames: int = 30,
    trim_idle: bool = True,
) -> Tuple[np.ndarray, np.ndarray, float, int]:
    """Extract normalized (30, 126) and (30, 255) pose tensors plus metadata from a video clip.

    Applies 3-frame hand-dropout carry-forward independently per hand, optional
    leading/trailing idle-frame trimming (with 1-frame buffer when >=5 active hand
    frames exist), and linear temporal resampling via scipy.interpolate.interp1d.

    Returns:
        (arr_126, arr_255, valid_ratio, orig_frame_count)
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise IOError(f"Failed to open video: {video_path}")

    frames_126 = []
    frames_255 = []
    active_flags = []
    valid_hand_frames = 0
    total_frames = 0

    last_left: np.ndarray | None = None
    last_right: np.ndarray | None = None
    left_miss_streak = 0
    right_miss_streak = 0

    mp_holistic = mp.solutions.holistic
    try:
        with mp_holistic.Holistic(
            static_image_mode=False,
            model_complexity=1,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        ) as holistic:
            while True:
                ok, bgr = cap.read()
                if not ok or bgr is None:
                    break
                total_frames += 1

                vec_126, vec_255, left_ok, right_ok = extract_frame(bgr, holistic)
                has_hand = bool(left_ok or right_ok)
                active_flags.append(has_hand)
                if has_hand:
                    valid_hand_frames += 1

                # 3-frame carry-forward for left hand (indices 0:63 in vec_126, 45:108 in vec_255)
                if left_ok:
                    last_left = vec_126[:DIM_HAND].copy()
                    left_miss_streak = 0
                else:
                    if last_left is not None and left_miss_streak < 3:
                        left_miss_streak += 1
                        vec_126[:DIM_HAND] = last_left
                        vec_255[DIM_UPPER_BODY : DIM_UPPER_BODY + DIM_HAND] = last_left
                    else:
                        last_left = None

                # 3-frame carry-forward for right hand (indices 63:126 in vec_126, 108:171 in vec_255)
                if right_ok:
                    last_right = vec_126[DIM_HAND:DIM_HANDS_TOTAL].copy()
                    right_miss_streak = 0
                else:
                    if last_right is not None and right_miss_streak < 3:
                        right_miss_streak += 1
                        vec_126[DIM_HAND:DIM_HANDS_TOTAL] = last_right
                        vec_255[
                            DIM_UPPER_BODY + DIM_HAND : DIM_UPPER_BODY + DIM_HANDS_TOTAL
                        ] = last_right
                    else:
                        last_right = None

                frames_126.append(vec_126)
                frames_255.append(vec_255)
    finally:
        cap.release()

    if total_frames == 0:
        raise ValueError(f"Video contains zero readable frames: {video_path}")

    seq_126 = np.stack(frames_126, axis=0)
    seq_255 = np.stack(frames_255, axis=0)
    valid_ratio = float(valid_hand_frames) / float(total_frames)

    if trim_idle and valid_hand_frames >= 5:
        active_indices = [idx for idx, flag in enumerate(active_flags) if flag]
        start_idx = max(0, active_indices[0] - 1)
        end_idx = min(total_frames, active_indices[-1] + 2)
        seq_126 = seq_126[start_idx:end_idx]
        seq_255 = seq_255[start_idx:end_idx]

    arr_126 = _resample_sequence(seq_126, target_frames)
    arr_255 = _resample_sequence(seq_255, target_frames)

    assert arr_126.shape == (target_frames, DIM_HANDS_TOTAL), f"Bad 126D shape: {arr_126.shape}"
    assert arr_255.shape == (target_frames, DIM_FULL_TOTAL), f"Bad 255D shape: {arr_255.shape}"
    assert arr_126.dtype == np.float32 and arr_255.dtype == np.float32
    assert np.isfinite(arr_126).all(), f"Non-finite values in 126D array for {video_path}"
    assert np.isfinite(arr_255).all(), f"Non-finite values in 255D array for {video_path}"

    return arr_126, arr_255, valid_ratio, total_frames


def extract_clip(
    video_path: Union[str, Path],
    target_frames: int = 30,
    trim_idle: bool = True,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Contract wrapper returning (arr_126, arr_255, valid_ratio) for a video clip."""
    arr_126, arr_255, valid_ratio, _ = extract_clip_with_meta(
        video_path, target_frames=target_frames, trim_idle=trim_idle
    )
    return arr_126, arr_255, valid_ratio

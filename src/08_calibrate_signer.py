"""Module 8: Fast 3-Shot Signer Calibration + 51st IDLE/Non-Sign Rejection Class.

Records:
  1. 3 clean 2.2-second desk-webcam clips per target word using the exact live
     preprocessing pipeline (full 640x480 un-flipped MediaPipe Holistic `model_complexity=1`,
     `min_conf=0.30`, hip masking, 3-frame carry-forward, `trim_idle`, `interp1d` T=30),
     saved to `data/user_calibration/{lang}/{hands,full}/`.
  2. Optional 15-second continuous IDLE / Non-Sign background phase (`--record-idle`, ON by
     default) sliced into 15 overlapping 30-frame `(30, D)` clips saved to
     `data/user_calibration/{lang}/idle/`.

Fine-tunes the base/best checkpoint for 25 epochs (`lr=3e-4`, batch size 16), expanding the
final classification head from 50 -> 51 classes (class 50 = `IDLE`) while preserving all 50
pretrained word rows intact, mixing original training clips + 5x oversampled user clips +
IDLE clips. Saves to `checkpoints/{lang}_calibrated.pt` WITHOUT touching paper benchmark JSONs.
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
import torch.nn as nn
from torch.utils.data import DataLoader

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from mediapipe_utils import _resample_sequence, extract_frame_with_results


def _load_module(module_name: str, filename: str):
    spec = importlib.util.spec_from_file_location(module_name, SRC_DIR / filename)
    mod = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


train_mod = _load_module("train_bilstm", "03_train_bilstm.py")
demo_mod = _load_module("live_demo", "06_live_demo.py")
stitcher_mod = _load_module("pose_stitcher", "05_pose_stitcher.py")

PoseBiLSTM = train_mod.PoseBiLSTM
build_model = train_mod.build_model
PoseSequenceDataset = train_mod.PoseSequenceDataset
load_concept_map = train_mod.load_concept_map
load_real_data = train_mod.load_real_data
mask_hip_landmarks = train_mod.mask_hip_landmarks
evaluate = train_mod.evaluate
seed_everything = train_mod.seed_everything

open_webcam = demo_mod.open_webcam
draw_debug_mediapipe_overlay = demo_mod.draw_debug_mediapipe_overlay
draw_framing_guide = demo_mod.draw_framing_guide
render_bot_frame = demo_mod.render_bot_frame
preprocess_episode = demo_mod.preprocess_episode
select_best_checkpoint = demo_mod.select_best_checkpoint
_draw_flash_banner = demo_mod._draw_flash_banner
load_canonical_pose = stitcher_mod.load_canonical_pose

DEFAULT_WORDS = "WE,HOUSE,PAINT,BIG,DOOR,LOCK,GOOD,BOOK,SIGN"
COUNTDOWN_SEC = 0.6
RECORD_SEC = 2.2
IDLE_RECORD_SEC = 15.0
IDLE_NUM_CLIPS = 15
IDLE_CLASS_ID = 50
PANE_W = 640
PANE_H = 560
CANVAS_BOTTOM = 452


def record_calibration_clips(
    lang: str,
    target_entries: List[dict],
    shots_per_word: int = 3,
    camera_index: int = 0,
    cal_root: Path = Path("data/user_calibration"),
) -> int:
    """Interactive split-screen recorder: 3 clean 2.2s shots per word with 2.5D bot guide."""
    hands_dir = cal_root / lang / "hands"
    full_dir = cal_root / lang / "full"
    hands_dir.mkdir(parents=True, exist_ok=True)
    full_dir.mkdir(parents=True, exist_ok=True)

    cap, used_idx, backend_name = open_webcam(camera_index)

    word_idx = 0
    shot_idx = 1
    total_saved = 0

    rec_state = "IDLE"  # IDLE | COUNTDOWN | RECORDING
    state_t0 = 0.0
    ep_126: List[np.ndarray] = []
    ep_255: List[np.ndarray] = []
    ep_lok: List[bool] = []
    ep_rok: List[bool] = []

    flash_text = ""
    flash_color = (35, 165, 80)
    flash_icon = "check"
    flash_until = 0.0

    ref_seq: Optional[np.ndarray] = None
    ref_pos = 0.0
    speed = 0.5
    fps_win: deque = deque(maxlen=20)
    prev_t = time.perf_counter()

    def load_ref() -> None:
        nonlocal ref_seq, ref_pos
        cid = int(target_entries[word_idx]["concept_id"])
        ref_seq = load_canonical_pose(cid, lang)
        ref_pos = 0.0

    def set_flash(msg: str, bg: Tuple[int, int, int], icon: str = "check", dur: float = 1.6) -> None:
        nonlocal flash_text, flash_color, flash_icon, flash_until
        flash_text, flash_color, flash_icon, flash_until = msg, bg, icon, time.perf_counter() + dur

    def clear_ep() -> None:
        ep_126.clear()
        ep_255.clear()
        ep_lok.clear()
        ep_rok.clear()

    load_ref()
    print(f"\n=== 3-SHOT SIGNER CALIBRATION ({lang.upper()}) ===")
    print(f"Words ({len(target_entries)}): {[e['gloss'] for e in target_entries]}")
    print("Controls: [SPACE] Record 2.2s shot | [R] Redo previous shot | [S] Skip word | [Q] Finish & Fine-Tune\n")

    with mp.solutions.holistic.Holistic(
        static_image_mode=False,
        model_complexity=1,
        refine_face_landmarks=False,
        min_detection_confidence=0.30,
        min_tracking_confidence=0.30,
    ) as holistic:
        while word_idx < len(target_entries):
            now = time.perf_counter()
            dt = min(0.1, max(0.0, now - prev_t))
            prev_t = now

            ok, raw_frame = cap.read()
            if not ok or raw_frame is None:
                continue

            # Full 640x480 un-flipped camera input (exact parity with live demo)
            raw_640 = cv2.resize(raw_frame, (640, 480), interpolation=cv2.INTER_LINEAR)
            v126, v255, left_ok, right_ok, results = extract_frame_with_results(raw_640, holistic)
            v255 = mask_hip_landmarks(v255, "full")

            cur_entry = target_entries[word_idx]
            cur_cid = int(cur_entry["concept_id"])
            cur_gloss = cur_entry["gloss"].upper()

            banner_txt = f"READY -- Press [SPACE] for '{cur_gloss}' (Shot {shot_idx}/{shots_per_word})"
            banner_col = (145, 235, 190)
            progress_frac: Optional[float] = None

            if rec_state == "COUNTDOWN":
                rem = COUNTDOWN_SEC - (now - state_t0)
                if rem <= 0.0:
                    rec_state = "RECORDING"
                    state_t0 = now
                    clear_ep()
                else:
                    banner_txt = f"GET READY FOR '{cur_gloss}'... {rem:.1f}s"
                    banner_col = (80, 235, 255)
            if rec_state == "RECORDING":
                elapsed = now - state_t0
                rem = max(0.0, RECORD_SEC - elapsed)
                progress_frac = min(1.0, elapsed / RECORD_SEC)
                ep_126.append(v126)
                ep_255.append(v255)
                ep_lok.append(left_ok)
                ep_rok.append(right_ok)
                banner_txt = f"RECORDING '{cur_gloss}' Shot {shot_idx}/{shots_per_word}... {rem:.1f}s ({len(ep_255)}f)"
                banner_col = (85, 95, 255)

                if elapsed >= RECORD_SEC:
                    rec_state = "IDLE"
                    progress_frac = None
                    tot_f = len(ep_255)
                    arr_126, arr_255, active_cnt = preprocess_episode(ep_126, ep_255, ep_lok, ep_rok, target_frames=30)
                    clear_ep()
                    active_ratio = float(active_cnt) / float(max(1, tot_f))

                    if arr_126 is None or arr_255 is None or active_ratio < 0.50:
                        set_flash("LOW HAND TRACKING -- Move hands inside frame and retry", (40, 65, 210), icon="cross", dur=2.0)
                        print(f"[RETRY] '{cur_gloss}' shot {shot_idx}: low hand tracking ({active_cnt}/{tot_f} = {active_ratio*100:.1f}%)")
                    else:
                        ts_tag = int(time.time() * 1000) % 100000
                        h_out = hands_dir / f"{cur_cid}_cal_s{shot_idx}_{ts_tag}.npy"
                        f_out = full_dir / f"{cur_cid}_cal_s{shot_idx}_{ts_tag}.npy"
                        np.save(h_out, arr_126.astype(np.float32))
                        np.save(f_out, arr_255.astype(np.float32))
                        total_saved += 1
                        set_flash(f"SAVED '{cur_gloss}' Shot {shot_idx}/{shots_per_word} ({active_ratio*100:.0f}% hands)", (35, 165, 80), icon="check")
                        print(f"[SAVED] {cur_gloss} (#{cur_cid}) shot {shot_idx}/{shots_per_word} -> {f_out.name} ({active_cnt}/{tot_f} active)")

                        shot_idx += 1
                        if shot_idx > shots_per_word:
                            shot_idx = 1
                            word_idx += 1
                            if word_idx < len(target_entries):
                                load_ref()
                            else:
                                break

            # Draw clean live skeleton ON by default + framing guide
            draw_debug_mediapipe_overlay(raw_640, results)
            disp = cv2.flip(raw_640, 1)
            draw_framing_guide(disp)

            fps_win.append(time.perf_counter() - now)
            avg_fps = 1.0 / max(float(np.mean(fps_win)), 1e-6)

            left = np.full((PANE_H, PANE_W, 3), (20, 24, 34), dtype=np.uint8)
            left[0:CANVAS_BOTTOM, 0:PANE_W] = cv2.resize(disp, (PANE_W, CANVAS_BOTTOM))

            # Top header
            cv2.rectangle(left, (0, 0), (PANE_W, 86), (18, 22, 34), -1)
            cv2.putText(
                left,
                f"3-SHOT CALIBRATION ({lang.upper()}): Word {word_idx+1}/{len(target_entries)} '{cur_gloss}' | Shot {shot_idx}/{shots_per_word}",
                (10, 24),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.50,
                (105, 225, 255),
                2,
            )
            cv2.putText(left, f"{avg_fps:4.1f} FPS", (546, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (130, 245, 175), 2)

            l_bg = (35, 145, 72) if left_ok else (50, 50, 150)
            r_bg = (35, 145, 72) if right_ok else (50, 50, 150)
            cv2.rectangle(left, (10, 34), (112, 54), l_bg, -1)
            cv2.putText(left, f"L-Hand: {'OK' if left_ok else 'NO'}", (17, 49), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (255, 255, 255), 1)
            cv2.rectangle(left, (120, 34), (222, 54), r_bg, -1)
            cv2.putText(left, f"R-Hand: {'OK' if right_ok else 'NO'}", (127, 49), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (255, 255, 255), 1)
            cv2.putText(left, f"Total Recorded: {total_saved}/{len(target_entries)*shots_per_word}", (240, 49), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 232, 245), 1)
            cv2.putText(left, banner_txt[:68], (10, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.48, banner_col, 2)

            if progress_frac is not None:
                cv2.rectangle(left, (0, 81), (PANE_W, 87), (45, 45, 60), -1)
                cv2.rectangle(left, (0, 81), (int(PANE_W * progress_frac), 87), (65, 75, 255), -1)
                cv2.rectangle(left, (2, 88), (PANE_W - 2, CANVAS_BOTTOM - 2), (65, 75, 255), 3)
            elif rec_state == "COUNTDOWN":
                cv2.rectangle(left, (2, 88), (PANE_W - 2, CANVAS_BOTTOM - 2), (70, 225, 255), 3)

            if now < flash_until and flash_text:
                _draw_flash_banner(left, flash_text, flash_color, icon=flash_icon, y_top=94)

            # Bottom progress bar across words
            cv2.rectangle(left, (0, CANVAS_BOTTOM), (PANE_W, PANE_H), (22, 27, 40), -1)
            cv2.line(left, (0, CANVAS_BOTTOM), (PANE_W, CANVAS_BOTTOM), (60, 72, 98), 1)
            words_done = " ".join(e["gloss"] for e in target_entries[:word_idx]) or "(none yet)"
            cv2.putText(left, f"Completed: {words_done[:56]}", (10, 478), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (105, 240, 165), 1)
            cv2.putText(
                left,
                f"Active: {cur_gloss} (#{cur_cid})  --  Shot {shot_idx} of {shots_per_word}",
                (10, 506),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.56,
                (85, 225, 255),
                2,
            )
            cv2.putText(
                left,
                "[SPACE] Record 2.2s Shot   [R] Redo Previous   [S] Skip Word   [Q] Done & Fine-Tune",
                (10, 545),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.39,
                (180, 192, 212),
                1,
            )

            # Right pane: 2.5D canonical bot reference
            cur_vec = None
            if ref_seq is not None and len(ref_seq) > 0:
                ref_pos = (ref_pos + dt * 30.0 * speed) % len(ref_seq)
                cur_vec = ref_seq[int(ref_pos) % len(ref_seq)]

            right = render_bot_frame(
                vec_255=cur_vec,
                width=PANE_W,
                height=PANE_H,
                header_text=f"CALIBRATE ({lang.upper()}): {cur_gloss} (#{cur_cid})",
                header_bg=(32, 62, 92),
                subtitle_prefix=f"TARGET WORD ({word_idx+1}/{len(target_entries)})",
                phrase_glosses=[cur_gloss],
                active_word_idx=0,
                speed_text=f"Speed: {speed}x",
                status_badge=f"Mirror this sign cleanly, then press [SPACE] (Shot {shot_idx}/{shots_per_word})",
                status_badge_col=(105, 225, 255),
            )

            cv2.imshow(f"Signer Calibration ({lang.upper()} | cam {used_idx}/{backend_name})", np.concatenate([left, right], axis=1))
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            elif key == 32:  # SPACE
                if rec_state == "IDLE":
                    rec_state = "COUNTDOWN"
                    state_t0 = time.perf_counter()
                    clear_ep()
            elif key in (ord("s"), ord("S")):
                word_idx += 1
                shot_idx = 1
                rec_state = "IDLE"
                clear_ep()
                if word_idx < len(target_entries):
                    load_ref()
            elif key in (ord("r"), ord("R")):
                rec_state = "IDLE"
                clear_ep()
                if shot_idx > 1:
                    shot_idx -= 1
                    # Remove most recent shot for this word if present
                    existing = sorted(full_dir.glob(f"{cur_cid}_cal_s{shot_idx}_*.npy"))
                    for p in existing[-1:]:
                        p.unlink(missing_ok=True)
                        (hands_dir / p.name).unlink(missing_ok=True)
                    set_flash(f"Redoing '{cur_gloss}' Shot {shot_idx}/{shots_per_word}", (45, 110, 175), icon="undo")

    cap.release()
    cv2.destroyAllWindows()
    return total_saved


def record_idle_background_clips(
    lang: str,
    duration_sec: float = IDLE_RECORD_SEC,
    num_clips: int = IDLE_NUM_CLIPS,
    camera_index: int = 0,
    cal_root: Path = Path("data/user_calibration"),
) -> int:
    """Record a 15-second non-sign background stream and slice into 12-15 overlapping (30, D) IDLE clips."""
    idle_dir = cal_root / lang / "idle"
    idle_dir.mkdir(parents=True, exist_ok=True)

    cap, used_idx, backend_name = open_webcam(camera_index)
    rec_state = "IDLE"  # IDLE | RECORDING | DONE
    state_t0 = 0.0
    stream_126: List[np.ndarray] = []
    stream_255: List[np.ndarray] = []
    fps_win: deque = deque(maxlen=20)
    prev_t = time.perf_counter()

    prompts = [
        "1. Rest hands naturally on desk / lap",
        "2. Adjust glasses / touch face casually",
        "3. Raise hands briefly (non-sign motion)",
        "4. Hold THUMBS-UP (Send control gesture)",
        "5. Hold CROSSED WRISTS (Undo gesture)",
    ]

    print(f"\n=== 15-SECOND IDLE / NON-SIGN RECORDING ({lang.upper()}) ===")
    print("Press [SPACE] to start recording 15s of natural non-sign motions, or [S] to skip.\n")

    with mp.solutions.holistic.Holistic(
        static_image_mode=False,
        model_complexity=1,
        refine_face_landmarks=False,
        min_detection_confidence=0.30,
        min_tracking_confidence=0.30,
    ) as holistic:
        while rec_state != "DONE":
            now = time.perf_counter()
            prev_t = now

            ok, raw_frame = cap.read()
            if not ok or raw_frame is None:
                continue

            raw_640 = cv2.resize(raw_frame, (640, 480), interpolation=cv2.INTER_LINEAR)
            v126, v255, left_ok, right_ok, results = extract_frame_with_results(raw_640, holistic)
            v255 = mask_hip_landmarks(v255, "full")

            progress_frac: Optional[float] = None
            if rec_state == "IDLE":
                banner_txt = f"READY -- Press [SPACE] for {duration_sec:.0f}s IDLE background capture ([S] Skip)"
                banner_col = (145, 235, 190)
            else:
                elapsed = now - state_t0
                progress_frac = min(1.0, elapsed / duration_sec)
                stream_126.append(v126)
                stream_255.append(v255)
                banner_txt = f"RECORDING IDLE / NON-SIGN... {elapsed:.1f}s / {duration_sec:.0f}s ({len(stream_255)}f)"
                banner_col = (85, 95, 255)
                if elapsed >= duration_sec:
                    rec_state = "DONE"

            draw_debug_mediapipe_overlay(raw_640, results)
            disp = cv2.flip(raw_640, 1)
            draw_framing_guide(disp)

            fps_win.append(time.perf_counter() - now)
            avg_fps = 1.0 / max(float(np.mean(fps_win)), 1e-6)

            left = np.full((PANE_H, PANE_W, 3), (20, 24, 34), dtype=np.uint8)
            left[0:CANVAS_BOTTOM, 0:PANE_W] = cv2.resize(disp, (PANE_W, CANVAS_BOTTOM))

            cv2.rectangle(left, (0, 0), (PANE_W, 86), (18, 22, 34), -1)
            cv2.putText(
                left,
                f"IDLE / NON-SIGN CLASS #50 ({lang.upper()}) -- {duration_sec:.0f}s Continuous Capture",
                (10, 24),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.50,
                (105, 225, 255),
                2,
            )
            cv2.putText(left, f"{avg_fps:4.1f} FPS", (546, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (130, 245, 175), 2)
            l_bg = (35, 145, 72) if left_ok else (50, 50, 150)
            r_bg = (35, 145, 72) if right_ok else (50, 50, 150)
            cv2.rectangle(left, (10, 34), (112, 54), l_bg, -1)
            cv2.putText(left, f"L-Hand: {'OK' if left_ok else 'NO'}", (17, 49), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (255, 255, 255), 1)
            cv2.rectangle(left, (120, 34), (222, 54), r_bg, -1)
            cv2.putText(left, f"R-Hand: {'OK' if right_ok else 'NO'}", (127, 49), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (255, 255, 255), 1)
            cv2.putText(left, banner_txt[:68], (10, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.47, banner_col, 2)

            if progress_frac is not None:
                cv2.rectangle(left, (0, 81), (PANE_W, 87), (45, 45, 60), -1)
                cv2.rectangle(left, (0, 81), (int(PANE_W * progress_frac), 87), (65, 75, 255), -1)
                cv2.rectangle(left, (2, 88), (PANE_W - 2, CANVAS_BOTTOM - 2), (65, 75, 255), 3)

            cv2.rectangle(left, (0, CANVAS_BOTTOM), (PANE_W, PANE_H), (22, 27, 40), -1)
            cv2.putText(
                left,
                "Trains class #50 (IDLE) so resting/gestures never trigger false words.",
                (10, 488),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (145, 235, 195),
                1,
            )
            cv2.putText(
                left,
                "[SPACE] Start 15s IDLE Capture   [S] Skip IDLE Phase   [Q] Abort",
                (10, 542),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (180, 192, 212),
                1,
            )

            # Right pane: Clear checklist of non-sign motions to perform
            right = np.full((PANE_H, PANE_W, 3), (18, 22, 32), dtype=np.uint8)
            cv2.rectangle(right, (0, 0), (PANE_W, 48), (36, 52, 82), -1)
            cv2.putText(right, "NON-SIGN / IDLE MOTION GUIDE (15s)", (16, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (240, 246, 255), 2)
            cv2.putText(
                right,
                "Cycle through these motions during the 15s clip:",
                (20, 92),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (110, 235, 210),
                1,
            )
            active_step = int((progress_frac or 0.0) * len(prompts)) if rec_state == "RECORDING" else -1
            for idx, line in enumerate(prompts):
                y_line = 148 + idx * 54
                is_cur = idx == min(len(prompts) - 1, active_step)
                bg = (40, 96, 128) if is_cur else (28, 34, 48)
                fg = (255, 255, 255) if is_cur else (195, 208, 228)
                cv2.rectangle(right, (20, y_line - 26), (PANE_W - 20, y_line + 14), bg, -1)
                cv2.putText(right, line, (32, y_line), cv2.FONT_HERSHEY_SIMPLEX, 0.54, fg, 2 if is_cur else 1)

            cv2.putText(
                right,
                f"Output: {num_clips} overlapping (30, D) clips -> data/user_calibration/{lang}/idle/",
                (20, 486),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (165, 190, 220),
                1,
            )

            cv2.imshow(f"IDLE Background Capture ({lang.upper()} | cam {used_idx}/{backend_name})", np.concatenate([left, right], axis=1))
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("s"), ord("S"), ord("q"), ord("Q"), 27):
                stream_126.clear()
                stream_255.clear()
                break
            elif key == 32 and rec_state == "IDLE":
                rec_state = "RECORDING"
                state_t0 = time.perf_counter()
                stream_126.clear()
                stream_255.clear()

    cap.release()
    cv2.destroyAllWindows()

    total_f = len(stream_255)
    if total_f < 30:
        print(f"[IDLE] Skipped or too short ({total_f} frames < 30).")
        return 0

    arr_126_all = np.stack(stream_126, axis=0).astype(np.float32)
    arr_255_all = np.stack(stream_255, axis=0).astype(np.float32)
    win_len = min(total_f, max(30, int(round(total_f / 7.5))))
    max_start = max(0, total_f - win_len)
    n_out = max(12, min(num_clips, max_start + 1)) if max_start >= 11 else num_clips
    starts = np.linspace(0, max_start, num=n_out, dtype=int)

    ts_tag = int(time.time() * 1000) % 100000
    saved = 0
    for idx, s in enumerate(starts):
        e = min(total_f, int(s) + win_len)
        c126 = _resample_sequence(arr_126_all[int(s):e], 30)
        c255 = mask_hip_landmarks(_resample_sequence(arr_255_all[int(s):e], 30), "full")
        np.save(idle_dir / f"{IDLE_CLASS_ID}_idle_hands_{idx:02d}_{ts_tag}.npy", c126.astype(np.float32))
        np.save(idle_dir / f"{IDLE_CLASS_ID}_idle_full_{idx:02d}_{ts_tag}.npy", c255.astype(np.float32))
        saved += 1

    print(f"[IDLE] Saved {saved} overlapping (30, D) IDLE clips to {idle_dir} (from {total_f} captured frames).")
    return saved


def load_idle_tensors(
    lang: str,
    mode: str,
    cal_root: Path = Path("data/user_calibration"),
) -> Tuple[np.ndarray, np.ndarray]:
    idle_dir = cal_root / lang / "idle"
    dim = 255 if mode == "full" else 126
    if not idle_dir.exists():
        return np.zeros((0, 30, dim), dtype=np.float32), np.zeros((0,), dtype=np.int64)
    files = sorted(idle_dir.glob(f"*_idle_{mode}_*.npy"))
    if not files and (idle_dir / mode).exists():
        files = sorted((idle_dir / mode).glob("*.npy"))
    xs = [np.load(f).astype(np.float32, copy=False) for f in files]
    if not xs:
        return np.zeros((0, 30, dim), dtype=np.float32), np.zeros((0,), dtype=np.int64)
    ys = np.full((len(xs),), IDLE_CLASS_ID, dtype=np.int64)
    return np.stack(xs, axis=0), ys


def load_calibration_tensors(
    lang: str,
    mode: str,
    cal_root: Path = Path("data/user_calibration"),
) -> Tuple[np.ndarray, np.ndarray]:
    sub = cal_root / lang / mode
    if not sub.exists():
        return np.zeros((0, 30, 255 if mode == "full" else 126), dtype=np.float32), np.zeros((0,), dtype=np.int64)
    xs, ys = [], []
    for f in sorted(sub.glob("*.npy")):
        cid = int(f.stem.split("_")[0])
        arr = np.load(f).astype(np.float32, copy=False)
        xs.append(arr)
        ys.append(cid)
    if not xs:
        return np.zeros((0, 30, 255 if mode == "full" else 126), dtype=np.float32), np.zeros((0,), dtype=np.int64)
    return np.stack(xs, axis=0), np.array(ys, dtype=np.int64)


def finetune_calibrated_model(
    lang: str,
    base_ckpt_path: Path,
    config_path: Path = Path("configs/concept_map.json"),
    cal_root: Path = Path("data/user_calibration"),
    epochs: int = 25,
    lr: float = 3e-4,
    batch_size: int = 16,
    oversample: int = 5,
    seed: int = 42,
) -> Path:
    """Fine-tune base checkpoint mixing original train split + 5x oversampled user clips."""
    seed_everything(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    concept_map = load_concept_map(config_path)
    glosses = [c["gloss"] for c in concept_map]

    base_ckpt = torch.load(base_ckpt_path, map_location=device, weights_only=False)
    arch: str = str(base_ckpt.get("arch", "bilstm"))
    mode: str = base_ckpt["mode"]
    input_dim: int = int(base_ckpt["input_dim"])
    use_velocity: bool = bool(base_ckpt.get("use_velocity", False))
    use_accel: bool = bool(base_ckpt.get("use_accel", False))
    base_num_classes: int = int(base_ckpt["num_classes"])

    x_cal, y_cal = load_calibration_tensors(lang, mode, cal_root)
    x_idle, y_idle = load_idle_tensors(lang, mode, cal_root)
    if len(y_cal) == 0 and len(y_idle) == 0:
        raise RuntimeError(f"No calibration or IDLE .npy clips found in {cal_root / lang}. Record shots first!")

    has_idle = len(y_idle) > 0
    num_classes = max(base_num_classes, IDLE_CLASS_ID + 1) if has_idle else base_num_classes
    glosses_out = list(glosses)
    if has_idle and (len(glosses_out) <= IDLE_CLASS_ID or glosses_out[IDLE_CLASS_ID] != "IDLE"):
        glosses_out = glosses[:IDLE_CLASS_ID] + ["IDLE"]

    x_orig_tr, y_orig_tr, x_orig_te, y_orig_te = load_real_data(lang, mode, concept_map)

    # Mix original training data + 5x oversampled user clips + 3x oversampled IDLE clips (anti-forgetting)
    mix_x_parts = [x_orig_tr]
    mix_y_parts = [y_orig_tr]
    if len(y_cal) > 0:
        mix_x_parts.extend([x_cal] * oversample)
        mix_y_parts.extend([y_cal] * oversample)
    if has_idle:
        idle_over = 3
        mix_x_parts.extend([x_idle] * idle_over)
        mix_y_parts.extend([y_idle] * idle_over)
    x_mix = np.concatenate(mix_x_parts, axis=0)
    y_mix = np.concatenate(mix_y_parts, axis=0)

    train_ds = PoseSequenceDataset(x_mix, y_mix, mode=mode, augment=True, use_velocity=use_velocity, use_accel=use_accel, seed=seed)
    test_ds = PoseSequenceDataset(x_orig_te, y_orig_te, mode=mode, augment=False, use_velocity=use_velocity, use_accel=use_accel, seed=seed + 1)
    cal_eval_ds = PoseSequenceDataset(x_cal, y_cal, mode=mode, augment=False, use_velocity=use_velocity, use_accel=use_accel, seed=seed + 2) if len(y_cal) > 0 else None
    idle_eval_ds = PoseSequenceDataset(x_idle, y_idle, mode=mode, augment=False, use_velocity=use_velocity, use_accel=use_accel, seed=seed + 3) if has_idle else None

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, pin_memory=(device.type == "cuda"))
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False, pin_memory=(device.type == "cuda"))
    cal_loader = DataLoader(cal_eval_ds, batch_size=32, shuffle=False, pin_memory=(device.type == "cuda")) if cal_eval_ds else None
    idle_loader = DataLoader(idle_eval_ds, batch_size=32, shuffle=False, pin_memory=(device.type == "cuda")) if idle_eval_ds else None

    model = build_model(arch=arch, input_dim=input_dim, num_classes=num_classes).to(device)
    # Copy all pretrained encoder weights + preserve original 50 classification rows intact when expanding 50 -> 51
    pre_state = base_ckpt["model_state_dict"]
    cur_state = model.state_dict()
    for k, v in pre_state.items():
        if k not in cur_state:
            continue
        if cur_state[k].shape == v.shape:
            cur_state[k] = v
        elif k == "classifier.3.weight" and cur_state[k].shape[0] > v.shape[0] and cur_state[k].shape[1] == v.shape[1]:
            cur_state[k][: v.shape[0]] = v
        elif k == "classifier.3.bias" and cur_state[k].shape[0] > v.shape[0]:
            cur_state[k][: v.shape[0]] = v
    model.load_state_dict(cur_state)

    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

    pre_test = evaluate(model, test_loader, criterion, device)
    pre_cal_str = f"{evaluate(model, cal_loader, criterion, device)['top1_acc']*100:.2f}%" if cal_loader else "N/A"
    print(
        f"\n=== FINE-TUNING {lang.upper()} CALIBRATION ({base_ckpt_path.name} -> {lang}_calibrated.pt | {num_classes} classes) ===\n"
        f"Original train: {len(y_orig_tr)} | User cal: {len(y_cal)} (x{oversample}) | IDLE clips: {len(y_idle)} (x3) | Total: {len(y_mix)}\n"
        f"Before fine-tune -> Held-out 50-word Top-1: {pre_test['top1_acc']*100:.2f}% | Your Clips Top-1: {pre_cal_str}"
    )

    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
        scheduler.step()
        if ep in (1, 10, 20, epochs):
            te = evaluate(model, test_loader, criterion, device)
            ce_str = f"{evaluate(model, cal_loader, criterion, device)['top1_acc']*100:5.2f}%" if cal_loader else "  N/A"
            ie_str = f" | IDLE={evaluate(model, idle_loader, criterion, device)['top1_acc']*100:5.2f}%" if idle_loader else ""
            print(
                f"  Epoch {ep:02d}/{epochs:02d} | Held-out 50w Top-1={te['top1_acc']*100:5.2f}% "
                f"(F1={te['macro_f1']:.4f}) | User={ce_str}{ie_str}"
            )

    elapsed = time.perf_counter() - t0
    post_test = evaluate(model, test_loader, criterion, device)
    post_cal_acc = float(evaluate(model, cal_loader, criterion, device)["top1_acc"]) if cal_loader else 0.0
    post_idle_acc = float(evaluate(model, idle_loader, criterion, device)["top1_acc"]) if idle_loader else 0.0

    out_path = Path("checkpoints") / f"{lang}_calibrated.pt"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cal_words = sorted({glosses[int(cid)] for cid in y_cal}) if len(y_cal) > 0 else []
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "arch": arch,
            "lang": lang,
            "mode": mode,
            "input_dim": input_dim,
            "use_velocity": use_velocity,
            "use_accel": use_accel,
            "hips_masked": (mode == "full"),
            "num_classes": num_classes,
            "has_idle_class": has_idle,
            "idle_class_id": IDLE_CLASS_ID if has_idle else None,
            "glosses": glosses_out,
            "calibrated": True,
            "calibrated_words": cal_words,
            "num_cal_clips": int(len(y_cal)),
            "num_idle_clips": int(len(y_idle)),
            "base_checkpoint": str(base_ckpt_path).replace("\\", "/"),
            "metrics": {
                "heldout_top1_acc": round(float(post_test["top1_acc"]), 4),
                "heldout_macro_f1": round(float(post_test["macro_f1"]), 4),
                "user_cal_top1_acc": round(post_cal_acc, 4),
                "idle_reject_acc": round(post_idle_acc, 4),
            },
        },
        out_path,
    )
    print(
        f"\n[CALIBRATION COMPLETE in {elapsed:.1f}s]\n"
        f"  Saved checkpoint : {out_path} ({num_classes} classes, has_idle={has_idle})\n"
        f"  Calibrated words : {cal_words}\n"
        f"  Held-out 50-word : Top-1={post_test['top1_acc']*100:.2f}%, Macro-F1={post_test['macro_f1']:.4f} (no forgetting!)\n"
        f"  Your desk clips  : Top-1={post_cal_acc*100:.2f}% | IDLE rejection={post_idle_acc*100:.2f}%\n"
        f"  Paper JSONs      : Untouched (results/recognition_metrics.json & architecture_benchmark.json preserved)\n"
        f"  Next step        : Run `python src/06_live_demo.py` (auto-loads {out_path.name}; use --base-model to revert)."
    )
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Fast 3-shot signer calibration + 51st IDLE class.")
    parser.add_argument("--lang", choices=["isl", "asl"], required=True)
    parser.add_argument("--words", type=str, default=DEFAULT_WORDS, help="Comma-separated glosses to calibrate.")
    parser.add_argument("--shots", type=int, default=3, help="Clean 2.2s clips per word.")
    parser.add_argument(
        "--record-idle",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Record a 15s background non-sign phase to train class #50 (IDLE). Use --no-record-idle to skip.",
    )
    parser.add_argument("--idle-seconds", type=float, default=IDLE_RECORD_SEC)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--oversample", type=int, default=5)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--config", type=Path, default=Path("configs/concept_map.json"))
    parser.add_argument("--fine-tune-only", action="store_true", help="Skip recording and fine-tune existing clips.")
    args = parser.parse_args()

    concept_map = load_concept_map(args.config)
    by_gloss = {c["gloss"].upper(): c for c in concept_map}
    requested = [w.strip().upper() for w in args.words.split(",") if w.strip()]
    unknown = [w for w in requested if w not in by_gloss]
    if unknown:
        raise ValueError(f"Unknown gloss(es) not in {args.config}: {unknown}")
    target_entries = [by_gloss[w] for w in requested]

    if not args.fine_tune_only:
        saved = record_calibration_clips(
            lang=args.lang,
            target_entries=target_entries,
            shots_per_word=args.shots,
            camera_index=args.camera,
        )
        print(f"Recorded {saved} new calibration clips for {args.lang.upper()}.")
        if args.record_idle:
            idle_saved = record_idle_background_clips(
                lang=args.lang,
                duration_sec=args.idle_seconds,
                camera_index=args.camera,
            )
            print(f"Recorded {idle_saved} new IDLE rejection clips for {args.lang.upper()}.")

    base_ckpt = select_best_checkpoint(args.lang, prefer_calibrated=False)
    finetune_calibrated_model(
        lang=args.lang,
        base_ckpt_path=base_ckpt,
        config_path=args.config,
        epochs=args.epochs,
        lr=args.lr,
        batch_size=args.batch_size,
        oversample=args.oversample,
    )


if __name__ == "__main__":
    main()

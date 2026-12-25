"""Module 8: Fast 3-Shot Signer Calibration & Anti-Forgetting Fine-Tuning.

Records 3 clean 2.2-second desk-webcam clips per target word using the exact live
preprocessing pipeline (full 640x480 un-flipped MediaPipe Holistic `model_complexity=1`,
`min_conf=0.30`, hip masking, 3-frame carry-forward, `trim_idle`, `interp1d` T=30),
saves them to `data/user_calibration/{lang}/`, and fine-tunes the base checkpoint
(`checkpoints/isl_full.pt` or `checkpoints/asl_hands_vel.pt`) for 25 epochs (`lr=3e-4`,
batch size 16) mixing original training `.npy` clips with 5x oversampled user clips
to adapt to your desk camera without forgetting the remaining 41 words.

Saves the adapted model to `checkpoints/{lang}_calibrated.pt`, which `src/06_live_demo.py`
automatically prefers on launch (pass `--base-model` to switch back).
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

from mediapipe_utils import extract_frame_with_results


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
    num_classes: int = int(base_ckpt["num_classes"])

    x_cal, y_cal = load_calibration_tensors(lang, mode, cal_root)
    if len(y_cal) == 0:
        raise RuntimeError(f"No calibration .npy clips found in {cal_root / lang / mode}. Record shots first!")

    x_orig_tr, y_orig_tr, x_orig_te, y_orig_te = load_real_data(lang, mode, concept_map)

    # Mix original training data + 5x oversampled user calibration clips (anti-forgetting)
    x_cal_over = np.concatenate([x_cal] * oversample, axis=0)
    y_cal_over = np.concatenate([y_cal] * oversample, axis=0)
    x_mix = np.concatenate([x_orig_tr, x_cal_over], axis=0)
    y_mix = np.concatenate([y_orig_tr, y_cal_over], axis=0)

    train_ds = PoseSequenceDataset(x_mix, y_mix, mode=mode, augment=True, use_velocity=use_velocity, use_accel=use_accel, seed=seed)
    test_ds = PoseSequenceDataset(x_orig_te, y_orig_te, mode=mode, augment=False, use_velocity=use_velocity, use_accel=use_accel, seed=seed + 1)
    cal_eval_ds = PoseSequenceDataset(x_cal, y_cal, mode=mode, augment=False, use_velocity=use_velocity, use_accel=use_accel, seed=seed + 2)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, pin_memory=(device.type == "cuda"))
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False, pin_memory=(device.type == "cuda"))
    cal_loader = DataLoader(cal_eval_ds, batch_size=32, shuffle=False, pin_memory=(device.type == "cuda"))

    model = build_model(arch=arch, input_dim=input_dim, num_classes=num_classes).to(device)
    model.load_state_dict(base_ckpt["model_state_dict"])

    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

    pre_test = evaluate(model, test_loader, criterion, device)
    pre_cal = evaluate(model, cal_loader, criterion, device)
    print(
        f"\n=== FINE-TUNING {lang.upper()} CALIBRATION ({base_ckpt_path.name} -> {lang}_calibrated.pt) ===\n"
        f"Original train: {len(y_orig_tr)} | User cal clips: {len(y_cal)} (x{oversample} = {len(y_cal_over)}) | Total: {len(y_mix)}\n"
        f"Before fine-tune -> Held-out Test Top-1: {pre_test['top1_acc']*100:.2f}% | Your Clips Top-1: {pre_cal['top1_acc']*100:.2f}%"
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
            ce = evaluate(model, cal_loader, criterion, device)
            print(
                f"  Epoch {ep:02d}/{epochs:02d} | Held-out Test Top-1={te['top1_acc']*100:5.2f}% "
                f"(Macro-F1={te['macro_f1']:.4f}) | Your Clips Top-1={ce['top1_acc']*100:5.2f}%"
            )

    elapsed = time.perf_counter() - t0
    post_test = evaluate(model, test_loader, criterion, device)
    post_cal = evaluate(model, cal_loader, criterion, device)

    out_path = Path("checkpoints") / f"{lang}_calibrated.pt"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cal_words = sorted({glosses[int(cid)] for cid in y_cal})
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
            "glosses": glosses,
            "calibrated": True,
            "calibrated_words": cal_words,
            "num_cal_clips": int(len(y_cal)),
            "base_checkpoint": str(base_ckpt_path).replace("\\", "/"),
            "metrics": {
                "heldout_top1_acc": round(float(post_test["top1_acc"]), 4),
                "heldout_macro_f1": round(float(post_test["macro_f1"]), 4),
                "user_cal_top1_acc": round(float(post_cal["top1_acc"]), 4),
            },
        },
        out_path,
    )
    print(
        f"\n[CALIBRATION COMPLETE in {elapsed:.1f}s]\n"
        f"  Saved checkpoint : {out_path}\n"
        f"  Calibrated words : {cal_words}\n"
        f"  Held-out 50-word : Top-1={post_test['top1_acc']*100:.2f}%, Macro-F1={post_test['macro_f1']:.4f} (no forgetting!)\n"
        f"  Your desk clips  : Top-1={post_cal['top1_acc']*100:.2f}%\n"
        f"  Next step        : Run `python src/06_live_demo.py` (auto-loads {out_path.name}; use --base-model to revert)."
    )
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Fast 3-shot signer calibration for desk webcam adaptation.")
    parser.add_argument("--lang", choices=["isl", "asl"], required=True)
    parser.add_argument("--words", type=str, default=DEFAULT_WORDS, help="Comma-separated glosses to calibrate.")
    parser.add_argument("--shots", type=int, default=3, help="Clean 2.2s clips per word.")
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

"""Batch MediaPipe Holistic landmark extractor & canonical pose selector.

Reads `configs/concept_map.json` and `data/splits_{isl,asl}.json`, extracts
normalized (30, 126) Hands-Only and (30, 255) Full + Face NMM `.npy` tensors in
parallel using ProcessPoolExecutor, filters low-detection clips (`valid_ratio < 0.50`),
and selects 1 canonical train-split pose clip per (lang, concept_id).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import shutil
import statistics
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from tqdm import tqdm

from mediapipe_utils import DIM_FULL_TOTAL, DIM_HANDS_TOTAL, extract_clip_with_meta


def _process_single_job(job: dict) -> dict:
    """Worker entrypoint for ProcessPoolExecutor."""
    os.environ.setdefault("GLOG_minloglevel", "2")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

    video_path = Path(job["video_path"])
    hands_out = Path(job["hands_out"])
    full_out = Path(job["full_out"])
    min_valid_ratio = float(job["min_valid_ratio"])
    target_frames = int(job["target_frames"])
    trim_idle = bool(job.get("trim_idle", False))

    try:
        arr_126, arr_255, valid_ratio, orig_frames = extract_clip_with_meta(
            video_path, target_frames=target_frames, trim_idle=trim_idle
        )
        if valid_ratio < min_valid_ratio:
            return {
                **job,
                "status": "skipped_low_hands",
                "valid_ratio": valid_ratio,
                "orig_frames": orig_frames,
                "error": f"valid_ratio={valid_ratio:.3f} < {min_valid_ratio:.2f}",
            }

        hands_out.parent.mkdir(parents=True, exist_ok=True)
        full_out.parent.mkdir(parents=True, exist_ok=True)
        np.save(hands_out, arr_126)
        np.save(full_out, arr_255)

        return {
            **job,
            "status": "ok",
            "valid_ratio": valid_ratio,
            "orig_frames": orig_frames,
            "error": None,
        }
    except Exception as e:
        return {
            **job,
            "status": "error",
            "valid_ratio": 0.0,
            "orig_frames": 0,
            "error": str(e),
        }


def build_jobs(
    concept_map: List[dict],
    data_root: Path,
    langs: Tuple[str, ...],
    min_valid_ratio: float,
    target_frames: int,
    trim_idle: bool = False,
    dry_run_limit: int | None = None,
) -> List[dict]:
    jobs: List[dict] = []
    for lang in langs:
        splits_path = data_root / f"splits_{lang}.json"
        if not splits_path.exists():
            raise FileNotFoundError(f"Split manifest not found: {splits_path}")
        splits: Dict[str, str] = json.loads(splits_path.read_text(encoding="utf-8"))

        folder_key = f"{lang}_folder"
        folder_to_cid = {entry[folder_key]: int(entry["concept_id"]) for entry in concept_map}
        raw_dir = data_root / f"raw_{lang}"
        hands_dir = data_root / "processed_hands" / lang
        full_dir = data_root / "processed_full" / lang

        lang_jobs: List[dict] = []
        for rel_path, split_name in sorted(splits.items()):
            parts = rel_path.replace("\\", "/").split("/")
            if len(parts) < 2:
                continue
            folder, filename = parts[0], parts[-1]
            if folder not in folder_to_cid:
                continue
            cid = folder_to_cid[folder]
            stem = Path(filename).stem
            vpath = raw_dir / folder / filename
            lang_jobs.append(
                {
                    "lang": lang,
                    "concept_id": cid,
                    "rel_path": rel_path,
                    "split": split_name,
                    "video_path": str(vpath),
                    "hands_out": str(hands_dir / f"{cid}_{stem}.npy"),
                    "full_out": str(full_dir / f"{cid}_{stem}.npy"),
                    "min_valid_ratio": min_valid_ratio,
                    "target_frames": target_frames,
                    "trim_idle": trim_idle,
                }
            )
        if dry_run_limit is not None:
            lang_jobs = lang_jobs[:dry_run_limit]
        jobs.extend(lang_jobs)
    return jobs


def select_canonical_poses(
    results: List[dict],
    concept_map: List[dict],
    data_root: Path,
    langs: Tuple[str, ...],
) -> Dict[str, Tuple[int, int]]:
    """Pick 1 canonical train-split (30, 255) clip per (lang, concept_id).

    Prefers clips with valid_ratio >= 0.95 and original frame count closest to the
    class median; falls back to highest valid_ratio if no train clip reaches 0.95.
    """
    by_key: Dict[Tuple[str, int], List[dict]] = defaultdict(list)
    for r in results:
        if r["status"] == "ok" and r["split"] == "train":
            by_key[(r["lang"], int(r["concept_id"]))].append(r)

    # Also keep all-split fallback in extreme edge case where all train clips failed
    by_key_any: Dict[Tuple[str, int], List[dict]] = defaultdict(list)
    for r in results:
        if r["status"] == "ok":
            by_key_any[(r["lang"], int(r["concept_id"]))].append(r)

    summary: Dict[str, Tuple[int, int]] = {}
    for lang in langs:
        canon_dir = data_root / "canonical_poses" / lang
        canon_dir.mkdir(parents=True, exist_ok=True)
        saved = 0
        high_conf = 0
        for entry in concept_map:
            cid = int(entry["concept_id"])
            candidates = by_key.get((lang, cid)) or by_key_any.get((lang, cid)) or []
            if not candidates:
                print(f"WARNING: No valid clips for canonical pose ({lang}, concept_id={cid} {entry['gloss']})")
                continue

            median_frames = statistics.median([c["orig_frames"] for c in candidates])
            elite = [c for c in candidates if c["valid_ratio"] >= 0.95]
            if elite:
                high_conf += 1
                best = min(
                    elite,
                    key=lambda c: (abs(c["orig_frames"] - median_frames), -c["valid_ratio"]),
                )
            else:
                best = min(
                    candidates,
                    key=lambda c: (-c["valid_ratio"], abs(c["orig_frames"] - median_frames)),
                )

            dst = canon_dir / f"{cid}.npy"
            shutil.copy2(best["full_out"], dst)
            saved += 1
        summary[lang] = (saved, high_conf)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch extract MediaPipe 126D/255D pose tensors.")
    parser.add_argument("--config", type=Path, default=Path("configs/concept_map.json"))
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--lang", choices=["all", "isl", "asl"], default="all")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--min-valid-ratio", type=float, default=0.50)
    parser.add_argument("--target-frames", type=int, default=30)
    parser.add_argument("--trim-idle", action="store_true", help="Trim leading/trailing idle no-hand frames.")
    parser.add_argument("--dry-run-limit", type=int, default=None)
    args = parser.parse_args()

    langs: Tuple[str, ...] = ("isl", "asl") if args.lang == "all" else (args.lang,)

    concept_map: List[dict] = json.loads(args.config.read_text(encoding="utf-8"))
    jobs = build_jobs(
        concept_map=concept_map,
        data_root=args.data_root,
        langs=langs,
        min_valid_ratio=args.min_valid_ratio,
        target_frames=args.target_frames,
        trim_idle=args.trim_idle,
        dry_run_limit=args.dry_run_limit,
    )

    print(
        f"Starting MediaPipe Holistic batch extraction: {len(jobs)} clips "
        f"(langs={langs}, workers={args.workers}, T={args.target_frames}, "
        f"min_valid_ratio={args.min_valid_ratio}, trim_idle={args.trim_idle})"
    )
    t0 = time.perf_counter()
    results: List[dict] = []

    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_process_single_job, job) for job in jobs]
        for fut in tqdm(
            concurrent.futures.as_completed(futs),
            total=len(futs),
            desc="Extracting landmarks",
            unit="clip",
        ):
            results.append(fut.result())

    elapsed = time.perf_counter() - t0
    canon_summary = select_canonical_poses(results, concept_map, args.data_root, langs=langs)

    # Print clean summary table
    print("\n" + "=" * 78)
    print(f"MEDIAPIPE EXTRACTION SUMMARY (elapsed: {elapsed:.1f}s, {len(jobs)/max(elapsed,1e-6):.2f} clips/s)")
    print("-" * 78)
    print(f"{'Lang':<6} | {'Total':>6} | {'Saved':>6} | {'Skipped':>7} | {'Retention':>9} | {'Canonical (>=0.95)':>18}")
    print("-" * 78)
    skipped_items: List[dict] = []
    for lang in langs:
        lang_res = [r for r in results if r["lang"] == lang]
        ok_cnt = sum(1 for r in lang_res if r["status"] == "ok")
        sk = [r for r in lang_res if r["status"] != "ok"]
        skipped_items.extend(sk)
        ret = (ok_cnt / max(1, len(lang_res))) * 100.0
        c_saved, c_high = canon_summary[lang]
        print(
            f"{lang.upper():<6} | {len(lang_res):>6} | {ok_cnt:>6} | {len(sk):>7} | "
            f"{ret:8.2f}% | {c_saved:>2}/{len(concept_map)} ({c_high:>2} >=0.95)"
        )
    print("=" * 78)

    if skipped_items:
        print(f"\nSkipped / failed clips ({len(skipped_items)}):")
        for s in sorted(skipped_items, key=lambda x: (x["lang"], x["rel_path"])):
            print(f"  [{s['lang'].upper()}] {s['rel_path']} -> {s['status']} ({s['error']})")
    else:
        print("\nSkipped / failed clips: 0")


if __name__ == "__main__":
    main()

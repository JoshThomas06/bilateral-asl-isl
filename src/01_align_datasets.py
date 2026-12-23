"""Step A3: Align overlapping ISL (INCLUDE-50) and ASL (WLASL) video folders.

Scans `data/raw_isl/` and `data/raw_asl/`, validates video files with OpenCV,
selects overlapping vocabulary meeting clip-count thresholds, writes
`configs/concept_map.json`, and generates deterministic stratified 80/20 splits
in `data/splits_isl.json` and `data/splits_asl.json`.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
from sklearn.model_selection import train_test_split

VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv"}

VALID_POS_TAGS = {"PRON", "VERB", "NOUN", "WH", "NEG", "ADJ", "INTJ"}

# Canonical uppercase glosses for clean folder names
GLOSS_OVERRIDES: Dict[str, str] = {
    "big_large": "BIG",
    "small_little": "SMALL",
    "store_or_shop": "STORE",
    "you_plural": "YOU",
    "t_shirt": "T_SHIRT",
    "cell_phone": "CELL_PHONE",
    "thank_you": "THANK_YOU",
    "good_morning": "GOOD_MORNING",
    "train_ticket": "TRAIN_TICKET",
}

# Linguistic POS tags for SVO <-> SOV cross-lingual grammar reordering
POS_TAG_MAP: Dict[str, str] = {
    # Pronouns / Subjects
    "i": "PRON",
    "it": "PRON",
    "you": "PRON",
    "you_plural": "PRON",
    "we": "PRON",
    "he": "PRON",
    "she": "PRON",
    "they": "PRON",
    # Verbs
    "paint": "VERB",
    "sign": "VERB",
    "dream": "VERB",
    "lock": "VERB",
    "go": "VERB",
    "want": "VERB",
    "help": "VERB",
    "eat": "VERB",
    "drink": "VERB",
    "see": "VERB",
    "come": "VERB",
    "like": "VERB",
    "work": "VERB",
    "sleep": "VERB",
    # WH-Questions
    "what": "WH",
    "where": "WH",
    "who": "WH",
    "when": "WH",
    "why": "WH",
    "how": "WH",
    # Negation
    "no": "NEG",
    "not": "NEG",
    # Interjections / Greetings
    "hello": "INTJ",
    "good_morning": "INTJ",
    "thank_you": "INTJ",
    "sorry": "INTJ",
    "please": "INTJ",
    # Adjectives (including colors & descriptors)
    "big_large": "ADJ",
    "big": "ADJ",
    "black": "ADJ",
    "dry": "ADJ",
    "good": "ADJ",
    "bad": "ADJ",
    "happy": "ADJ",
    "hot": "ADJ",
    "long": "ADJ",
    "loud": "ADJ",
    "new": "ADJ",
    "quiet": "ADJ",
    "red": "ADJ",
    "short": "ADJ",
    "small_little": "ADJ",
    "small": "ADJ",
    "white": "ADJ",
    # Nouns
    "bank": "NOUN",
    "bird": "NOUN",
    "book": "NOUN",
    "boy": "NOUN",
    "brother": "NOUN",
    "car": "NOUN",
    "cell_phone": "NOUN",
    "court": "NOUN",
    "cow": "NOUN",
    "death": "NOUN",
    "doctor": "NOUN",
    "dog": "NOUN",
    "door": "NOUN",
    "election": "NOUN",
    "fall": "NOUN",
    "family": "NOUN",
    "fan": "NOUN",
    "father": "NOUN",
    "friend": "NOUN",
    "girl": "NOUN",
    "hat": "NOUN",
    "house": "NOUN",
    "monday": "NOUN",
    "money": "NOUN",
    "pen": "NOUN",
    "priest": "NOUN",
    "school": "NOUN",
    "shoes": "NOUN",
    "store_or_shop": "NOUN",
    "summer": "NOUN",
    "t_shirt": "NOUN",
    "teacher": "NOUN",
    "time": "NOUN",
    "train_ticket": "NOUN",
    "window": "NOUN",
    "year": "NOUN",
}


def normalize_name(name: str) -> str:
    w = re.sub(r"^\d+\.\s*", "", name).strip().lower()
    w = re.sub(r"[^a-z0-9]+", "_", w).strip("_")
    return w


def is_valid_video(video_path: Path) -> bool:
    if not video_path.is_file() or video_path.stat().st_size == 0:
        return False
    cap = cv2.VideoCapture(str(video_path))
    try:
        if not cap.isOpened():
            return False
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if frame_count > 0:
            return True
        ok, _ = cap.read()
        return bool(ok)
    finally:
        cap.release()


def scan_language_dir(raw_dir: Path) -> Tuple[Dict[str, str], Dict[str, List[str]], int]:
    """Return (norm_key -> actual_folder, norm_key -> valid rel_paths, invalid_count)."""
    norm_to_folder: Dict[str, str] = {}
    norm_to_clips: Dict[str, List[str]] = {}
    invalid_count = 0

    if not raw_dir.exists():
        return norm_to_folder, norm_to_clips, invalid_count

    for sub in sorted(p for p in raw_dir.iterdir() if p.is_dir()):
        norm = normalize_name(sub.name)
        valid_rel: List[str] = []
        for f in sorted(sub.iterdir()):
            if f.is_file() and f.suffix.lower() in VIDEO_EXTS:
                if is_valid_video(f):
                    valid_rel.append(f"{sub.name}/{f.name}")
                else:
                    invalid_count += 1
        if valid_rel:
            norm_to_folder[norm] = sub.name
            norm_to_clips[norm] = valid_rel

    return norm_to_folder, norm_to_clips, invalid_count


def make_stratified_split(
    concept_map: List[dict],
    clips_by_folder: Dict[str, List[str]],
    folder_key: str,
    seed: int = 42,
    test_size: float = 0.2,
) -> Dict[str, str]:
    all_paths: List[str] = []
    all_labels: List[int] = []
    for entry in concept_map:
        cid = entry["concept_id"]
        folder = entry[folder_key]
        for rel in sorted(clips_by_folder[folder]):
            all_paths.append(rel)
            all_labels.append(cid)

    train_paths, test_paths, train_y, test_y = train_test_split(
        all_paths,
        all_labels,
        test_size=test_size,
        random_state=seed,
        stratify=all_labels,
    )

    # Guarantee every aligned class is represented in both train and test
    expected_ids = {entry["concept_id"] for entry in concept_map}
    assert set(train_y) == expected_ids, "Missing class in train split!"
    assert set(test_y) == expected_ids, "Missing class in test split!"

    splits: Dict[str, str] = {}
    for p in train_paths:
        splits[p] = "train"
    for p in test_paths:
        splits[p] = "test"
    return dict(sorted(splits.items()))


def main() -> None:
    parser = argparse.ArgumentParser(description="Align ISL and ASL datasets and generate splits.")
    parser.add_argument("--raw-isl", type=Path, default=Path("data/raw_isl"))
    parser.add_argument("--raw-asl", type=Path, default=Path("data/raw_asl"))
    parser.add_argument("--concept-map-out", type=Path, default=Path("configs/concept_map.json"))
    parser.add_argument("--splits-isl-out", type=Path, default=Path("data/splits_isl.json"))
    parser.add_argument("--splits-asl-out", type=Path, default=Path("data/splits_asl.json"))
    parser.add_argument("--min-isl", type=int, default=10)
    parser.add_argument("--min-asl", type=int, default=6)
    parser.add_argument("--relaxed-min-asl", type=int, default=6)
    parser.add_argument("--target-min-words", type=int, default=25)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    print(f"Scanning ISL videos in {args.raw_isl} ...")
    isl_folders, isl_clips, isl_invalid = scan_language_dir(args.raw_isl)
    print(
        f"  Found {len(isl_folders)} ISL folders, "
        f"{sum(len(v) for v in isl_clips.values())} valid clips ({isl_invalid} invalid)."
    )

    print(f"Scanning ASL videos in {args.raw_asl} ...")
    asl_folders, asl_clips, asl_invalid = scan_language_dir(args.raw_asl)
    print(
        f"  Found {len(asl_folders)} ASL folders, "
        f"{sum(len(v) for v in asl_clips.values())} valid clips ({asl_invalid} invalid)."
    )

    overlap = sorted(set(isl_folders.keys()) & set(asl_folders.keys()))
    strict_pass = [
        k
        for k in overlap
        if len(isl_clips[k]) >= args.min_isl and len(asl_clips[k]) >= args.min_asl
    ]

    used_min_asl = args.min_asl
    if len(strict_pass) < args.target_min_words:
        used_min_asl = args.relaxed_min_asl
        selected = [
            k
            for k in overlap
            if len(isl_clips[k]) >= args.min_isl and len(asl_clips[k]) >= used_min_asl
        ]
        print(
            f"\nStrict filter (ISL>={args.min_isl}, ASL>={args.min_asl}) yielded "
            f"{len(strict_pass)} words (< {args.target_min_words}). "
            f"Relaxed ASL threshold to >= {used_min_asl} -> {len(selected)} aligned words."
        )
    else:
        selected = strict_pass
        print(
            f"\nStrict filter (ISL>={args.min_isl}, ASL>={args.min_asl}) yielded "
            f"{len(selected)} aligned words."
        )

    if not selected:
        raise RuntimeError("No overlapping words met the clip-count thresholds!")

    concept_map: List[dict] = []
    for cid, norm_key in enumerate(selected):
        gloss = GLOSS_OVERRIDES.get(norm_key, norm_key.upper())
        pos_tag = POS_TAG_MAP.get(norm_key, "NOUN")
        assert pos_tag in VALID_POS_TAGS, f"Invalid POS tag {pos_tag} for {norm_key}"
        concept_map.append(
            {
                "concept_id": cid,
                "gloss": gloss,
                "pos_tag": pos_tag,
                "isl_folder": isl_folders[norm_key],
                "asl_folder": asl_folders[norm_key],
            }
        )

    args.concept_map_out.parent.mkdir(parents=True, exist_ok=True)
    args.concept_map_out.write_text(json.dumps(concept_map, indent=2) + "\n", encoding="utf-8")

    # Build folder-keyed clip maps for splitting
    isl_by_folder = {isl_folders[k]: isl_clips[k] for k in selected}
    asl_by_folder = {asl_folders[k]: asl_clips[k] for k in selected}

    splits_isl = make_stratified_split(concept_map, isl_by_folder, "isl_folder", seed=args.seed)
    splits_asl = make_stratified_split(concept_map, asl_by_folder, "asl_folder", seed=args.seed)

    args.splits_isl_out.parent.mkdir(parents=True, exist_ok=True)
    args.splits_isl_out.write_text(json.dumps(splits_isl, indent=2) + "\n", encoding="utf-8")
    args.splits_asl_out.write_text(json.dumps(splits_asl, indent=2) + "\n", encoding="utf-8")

    # Print clean summary table
    print("\n" + "=" * 78)
    print(f"{'ID':>3} | {'GLOSS':<14} | {'POS':<5} | {'ISL FOLDER':<15} | {'ISL':>4} | {'ASL FOLDER':<15} | {'ASL':>4}")
    print("-" * 78)
    total_isl = 0
    total_asl = 0
    pos_counts: Dict[str, int] = {}
    for entry in concept_map:
        n_isl = len(isl_by_folder[entry["isl_folder"]])
        n_asl = len(asl_by_folder[entry["asl_folder"]])
        total_isl += n_isl
        total_asl += n_asl
        pos_counts[entry["pos_tag"]] = pos_counts.get(entry["pos_tag"], 0) + 1
        print(
            f"{entry['concept_id']:>3} | {entry['gloss']:<14} | {entry['pos_tag']:<5} | "
            f"{entry['isl_folder']:<15} | {n_isl:>4} | {entry['asl_folder']:<15} | {n_asl:>4}"
        )
    print("-" * 78)
    print(f"TOTAL ALIGNED WORDS: {len(concept_map)} | ISL CLIPS: {total_isl} | ASL CLIPS: {total_asl}")
    print(f"THRESHOLDS USED: ISL >= {args.min_isl}, ASL >= {used_min_asl}")
    print(f"POS DISTRIBUTION: {dict(sorted(pos_counts.items()))}")

    isl_tr = sum(1 for v in splits_isl.values() if v == "train")
    isl_te = sum(1 for v in splits_isl.values() if v == "test")
    asl_tr = sum(1 for v in splits_asl.values() if v == "train")
    asl_te = sum(1 for v in splits_asl.values() if v == "test")
    print(f"ISL SPLITS (seed={args.seed}): {isl_tr} train / {isl_te} test ({isl_tr + isl_te} total)")
    print(f"ASL SPLITS (seed={args.seed}): {asl_tr} train / {asl_te} test ({asl_tr + asl_te} total)")
    print(f"Saved: {args.concept_map_out}, {args.splits_isl_out}, {args.splits_asl_out}")
    print("=" * 78)


if __name__ == "__main__":
    main()

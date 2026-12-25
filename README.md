# Bilateral ASL ↔ ISL Pose-Based Sign Language Translator

A lightweight, real-time, bidirectional **American Sign Language (ASL) ↔ Indian Sign Language (ISL)** word and short-phrase translator powered by **3D skeletal pose landmarks**, **temporal neural classifiers**, **explicit SVO ↔ SOV grammar reordering**, and **cubic-spline co-articulation synthesis** rendered on a 2.5D articulated signing bot with a 2.2× zoomed handshape magnifier.

> **Clone-and-Run Ready (~5.3 MB bundled assets):** This repository ships with the two winning production checkpoints (`checkpoints/isl_best.pt` — 1.11 MB, `checkpoints/asl_best.pt` — 1.27 MB) and all 100 canonical `.npy` sign poses (`data/canonical_poses/` — 2.92 MB). **No raw dataset downloads are required to run the live translator.** Runs smoothly on **GTX 1650 / 8 GB RAM** laptops as well as **CPU-only machines (0 MB GPU VRAM)**.

---

## 1. System Architecture & Locked Specifications

```
Live Webcam (640x480 BGR, Un-flipped)
   │
   ▼  MediaPipe Holistic (model_complexity=1, min_conf=0.30)
   │  Shoulder-Centered 3D Normalization: M = (L_sh + R_sh)/2, S = ||L_sh - R_sh|| + 1e-6
   │  3-Frame Carry-Forward + Off-Screen Hip Masking (#23, #24) + Idle Trim + Linear interp1d (T=30)
   │
   ├── Track A (Hands-Only + Velocity):  (30, 126) -> (30, 252) float32  [ASL: Transformer + ISL Transfer]
   └── Track B (Full + Face NMM):        (30, 255) float32               [ISL: 1D-CNN / Bi-LSTM]
   │
   ▼  Temporal Sign Classifier (50 Aligned Concepts; Optional 51st Class #50 = IDLE via Calibration)
   │  40% Confidence Guardrail + Control-Gesture Suppression + 2.5s Auto-Duplicate Guard
   │
   ▼  Module 4: Deterministic SVO ↔ SOV Cross-Lingual Grammar Reordering (src/04_grammar_reorder.py)
   │  ASL (SVO): [PRON/NOUN, VERB, (ADJ), NOUN]  ↔  ISL (SOV): [PRON/NOUN, (ADJ), NOUN, VERB]
   │  + Natural English Framing (gloss_to_english) & Optional Offline pyttsx3 TTS (0 MB VRAM)
   │
   ▼  Module 5: Cubic-Spline Co-Articulation Pose Stitcher (src/05_pose_stitcher.py)
   │  K=6 Smooth Transition Frames Anchored on Last 3 Frames of Sign A & First 3 Frames of Sign B
   │
   ▼  Module 6: Lightweight .npy-Only 2.5D Signing Bot + 2.2x Color-Coded Handshape Magnifier
```

### Locked Tensor Contracts (`src/mediapipe_utils.py`)
| Track | Tensor Shape & Dtype | Feature Layout |
|---|---|---|
| **Track A (Hands-Only)** | `(30, 126)` `float32` | Left Hand (`21×3 = 63`) + Right Hand (`21×3 = 63`) |
| **Track A + Velocity** | `(30, 252)` `float32` | `[x (126), dx (126)]` where `dx[t] = x[t] - x[t-1]` |
| **Track B (Full + Face NMM)** | `(30, 255)` `float32` | Upper Body (`15×3 = 45`, hips `#23/#24` zero-masked) + L-Hand (`63`) + R-Hand (`63`) + Face NMM (`28×3 = 84`: eyebrows, eyes, nose/chin, lips) |

- **Aligned Bilingual Vocabulary:** 50 overlapping concepts (`configs/concept_map.json`, IDs `0..49`, covering `NOUN`, `ADJ`, `VERB`, `PRON`, `INTJ`) curated from **INCLUDE-50 / INCLUDE-263** (ISL, 914 extracted clips) and **WLASL-Processed** (ASL, 407 extracted clips) with deterministic stratified 80/20 splits (`seed=42`).

---

## 2. Quickstart (Person B / Low-Spec Laptops: GTX 1650 8 GB or CPU-Only)

> **Important:** Use **Python 3.10 or 3.11** (MediaPipe `0.10.21` requires Python ≤ 3.11 and `numpy<2.0.0`).

### Windows (PowerShell)
```powershell
# 1. Clone and create a Python 3.10/3.11 virtual environment
git clone https://github.com/JoshThomas06/bilateral-asl-isl.git
cd bilateral-asl-isl
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install PyTorch (choose ONE) + lightweight dependencies
# Option A — NVIDIA GPU (GTX 1650 / RTX 4070, CUDA 12.1):
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
# Option B — CPU-Only Laptop (0 MB GPU VRAM, ~20 ms translate latency):
# pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

# 3. Launch the live bidirectional translator immediately (zero dataset downloads!)
python src/06_live_demo.py
```

### Linux / macOS
```bash
# 1. Clone and create a Python 3.10/3.11 virtual environment
git clone https://github.com/JoshThomas06/bilateral-asl-isl.git
cd bilateral-asl-isl
python3.10 -m venv .venv
source .venv/bin/activate

# 2. Install PyTorch (CUDA or CPU-only) + dependencies
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

# 3. Launch the live translator
python src/06_live_demo.py
```

### Optional Verification & Fast 3-Shot Desk Calibration
- **Headless render self-test (no webcam needed):**
  ```powershell
  python src/06_live_demo.py --verify-render
  ```
- **Personal 3-Shot + 15-Second `IDLE` Calibration** *(requires extracted training `.npy` tensors; adapts to your desk lighting/angle and adds class `#50 = IDLE` without forgetting the remaining words)*:
  ```powershell
  python src/08_calibrate_signer.py --lang isl --words WE,HOUSE,PAINT,BIG,DOOR,LOCK,GOOD,BOOK,SIGN
  ```
  `src/06_live_demo.py` automatically loads checkpoints in priority order: `checkpoints/{lang}_calibrated.pt` → `checkpoints/{lang}_best.pt` → highest-scoring base model. Pass `--base-model` to force `isl_best.pt` / `asl_best.pt`.

---

## 3. Live Translator Controls & Hands-Free Gestures

| Input | Mode | Action |
|---|---|---|
| **`M`** | Both | Switch between **Mode 1: Training Challenge** (reference bot + phrase pills) and **Mode 2: Communication** (live two-way translator + conversation transcript) |
| **`SPACE`** | Both | **Start/Stop Toggle Recording** (press once to START, press again when done to classify; auto-stops at `4.5s` max) |
| **`ENTER`** | Comm | Translate full captured phrase (SVO↔SOV reorder + cubic-spline bot + transcript log + optional TTS) |
| **`TAB`** | Both | Flip translation direction (`ISL → ASL` ↔ `ASL → ISL`) |
| **`T`** | Both | Toggle **Offline Text-to-Speech** (`pyttsx3` background daemon thread, `0 MB` VRAM, zero FPS drop) |
| **`K`** | Both | Toggle live MediaPipe body + 21-point L/R hand + face NMM skeleton overlay (default ON) |
| **`A`** | Both | Toggle opt-in **Auto Hands-Up/Down Mode** (with 0.8s rest arming, 55% min confidence, 2.5s duplicate guard, and control-gesture suppression) |
| **`1` / `2` / `3`** | Comm | Swap the last captured word to Top-1 / Top-2 / Top-3 prediction |
| **`R`** | Both | Training: reset current phrase challenge; Comm: pop & immediately re-record last word |
| **`BACKSPACE`** | Comm | Undo / remove the last captured word |
| **`N` / `B`** | Training | Cycle Next / Previous Target Phrase Challenge |
| **`P`** | Both | Pause / Resume right-pane signing bot playback |
| **`-` / `+`** (or `[` / `]`) | Both | Decrease / Increase bot playback speed (`0.25x` – `1.5x`, default `0.5x`) |
| **`V`** | Both | Run a random held-out real test clip (when extracted test `.npy` clips are present) |
| **`D`** | Both | Play built-in demo phrase (`WE PAINT RED HOUSE` ↔ `WE RED HOUSE PAINT`) |
| **`C`** | Both | Clear captured buffer and reset playback |
| **`Q` / `ESC`** | Both | Quit cleanly |
| **Crossed Wrists (0.7s hold)** | Comm | **Hands-Free Undo** — pops the last word (automatically suppresses Auto-Mode) |
| **Thumbs-Up (0.7s hold)** | Comm | **Hands-Free Translate / Send** — plays full reordered translation, logs transcript, and speaks if TTS is ON (automatically suppresses Auto-Mode) |

---

## 4. Paper-Ready Experimental Benchmarks (All Verified Metrics)

All raw JSON logs live in `results/` and all 200-DPI publication figures live in `results/plots/` (regenerable via `python src/07_evaluate_paper_metrics.py`).

### Experiment 1 & 2 — Articulator Ablation & Feature Kinematics (`results/recognition_metrics.json`)
50-word aligned vocabulary, stratified 80/20 splits (`seed=42`), webcam-robust augmentation + inverse-frequency `WeightedRandomSampler`, baseline `PoseBiLSTM`:

| Run Key | Mode / Dim | Top-1 Acc | Top-5 Acc | Macro-F1 | Peak VRAM | Train Time |
|---|---|---:|---:|---:|---:|---:|
| `isl_full` | Full + Face NMM (255D) | **95.05%** | **99.45%** | **0.9432** | 94.60 MB | 48.3 s |
| `isl_hands` | Hands-Only (126D) | 94.51% | 97.80% | 0.9417 | 93.93 MB | 46.7 s |
| `asl_full` | Full + Face NMM (255D) | 43.90% | 75.61% | 0.3894 | 94.60 MB | 20.7 s |
| `asl_hands` | Hands-Only (126D) | 45.12% | 75.61% | 0.4274 | 93.93 MB | 11.3 s |
| `asl_hands_vel` | Hands + Velocity (252D) | 50.00% | 79.27% | 0.4629 | 94.58 MB | 24.9 s |
| `asl_full_transfer` | Full + ISL Transfer (255D) | 50.00% | 82.93% | 0.4353 | 97.39 MB | 11.1 s |

![Articulator Ablation Comparison](results/plots/ablation_comparison.png)

---

### Architecture Comparison & Cross-Lingual Transfer (`results/architecture_benchmark.json`)
Controlled comparison across **4 temporal backbones** (`CNN-1D`, `Bi-LSTM`, `CNN-BiLSTM`, `Transformer`), 2nd-order acceleration (`--use-accel`), and **ISL → ASL velocity transfer** (`--epochs 100 --batch_size 32` on RTX 4070):

| Run Key | Architecture | Params | Top-1 Acc | Top-5 Acc | Macro-F1 | Inf (ms) | Peak VRAM |
|---|---|---:|---:|---:|---:|---:|---:|
| **`isl_full_cnn1d`** *(shipped `isl_best.pt`)* | `cnn1d` | 286,258 | **96.15%** | **99.45%** | **0.9543** | 0.980 | **27.66 MB** |
| `isl_full_bilstm` | `bilstm` | 732,083 | 95.05% | 99.45% | 0.9432 | 0.854 | 94.60 MB |
| `isl_full_cnn_bilstm` | `cnn_bilstm` | 797,363 | 95.05% | 98.35% | 0.9493 | 1.267 | 95.34 MB |
| `isl_full_transformer` | `transformer` | 320,946 | 93.96% | 98.90% | 0.9387 | 1.823 | 37.14 MB |
| **`isl_hands_vel_transformer`** *(pretrain)* | `transformer` | 320,562 | **96.70%** | **99.45%** | **0.9632** | 1.966 | 37.13 MB |
| `asl_hands_vel_cnn1d` | `cnn1d` | 285,106 | 62.20% | **89.02%** | 0.6061 | 1.144 | 27.64 MB |
| `asl_hands_vel_bilstm` | `bilstm` | 731,699 | 50.00% | 79.27% | 0.4629 | 1.086 | 94.58 MB |
| `asl_hands_vel_cnn_bilstm` | `cnn_bilstm` | 796,211 | 45.12% | 74.39% | 0.4034 | 1.352 | 95.31 MB |
| `asl_hands_vel_transformer` | `transformer` | 320,562 | 68.29% | 87.80% | 0.6413 | 1.825 | 37.13 MB |
| `asl_hands_vel_cnn_bilstm_transfer` | `cnn_bilstm` | 796,211 | 43.90% | 76.83% | 0.4397 | 1.520 | 99.17 MB |
| `asl_hands_accel_cnn_bilstm` | `cnn_bilstm` | 844,595 | 39.02% | 70.73% | 0.3277 | 1.827 | 96.33 MB |
| **`asl_hands_vel_transformer_transfer`** *(shipped `asl_best.pt`)* | `transformer` | 320,562 | **69.51%** | 87.80% | **0.6587** | 1.565 | 38.38 MB |

> **Key Paper Takeaway:** On low-resource 50-class WLASL (~6.5 train clips/class), compact attention/convolutional models (`Transformer` 321K and `CNN-1D` 285K) avoid overfitting and outperform 732K–845K recurrent backbones by **+12.2 to +18.3 pp**. Adding **ISL → ASL cross-lingual velocity transfer** on the Transformer lifts ASL to **69.51% Top-1 / 87.80% Top-5 / 0.6587 Macro-F1** (**+25.61 pp** over the initial ASL Full Bi-LSTM baseline), while ISL reaches **96.70% Top-1** (`Transformer` Hands+Vel) and **96.15% Top-1** (`CNN-1D` Full 255D, 27.7 MB VRAM).

![Temporal Architecture Comparison](results/plots/architecture_comparison.png)

---

### Experiment 3 — Cross-Lingual SVO ↔ SOV Grammar Reordering (`results/grammar_metrics.json`)
Evaluated across 60 bilingual 2–5 word test phrases (`configs/grammar_test_phrases.json`) strictly composed of the 50 aligned glosses:

| Direction | Word-for-Word Baseline (EM / BLEU) | SVO ↔ SOV Reorderer (EM / BLEU) | Improvement |
|---|---:|---:|---:|
| **ASL → ISL (SVO → SOV)** | 8.33% / 27.13 | **100.00% / 100.00** | **+91.67 pp EM / +72.87 BLEU** |
| **ISL → ASL (SOV → SVO)** | 8.33% / 27.13 | **100.00% / 100.00** | **+91.67 pp EM / +72.87 BLEU** |

![Grammar Benchmark](results/plots/grammar_benchmark.png)

---

### Experiment 4 — Co-Articulation Motion Smoothness & CUDA vs. CPU-Only Portability (`results/smoothness_latency.json`)

#### 4a. Cubic-Spline Co-Articulation Smoothness (`K = 6` transition frames, 60 phrases/direction)
| Direction | Raw Concatenation Jerk | Cubic-Spline Jerk | Jerk Reduction | Avg Stitch Time |
|---|---:|---:|---:|---:|
| **ASL → ISL** | 1.0090 | **0.4903** | **−51.41%** | 3.41 ms |
| **ISL → ASL** | 0.6800 | **0.1456** | **−78.58%** | 3.47 ms |
| **Macro Average** | 0.8445 | **0.3180** | **−62.35%** | 3.44 ms |

#### 4b. Hardware Portability Benchmark (100 Headless E2E Passes, 640×480 MediaPipe + 2.5D Bot + 2.2× Magnifier)
| Hardware Profile | MediaPipe (640×480) | Classifier Avg | Grammar | Stitch (K=6) | Bot + 2.2× Mag | Phrase Translate E2E | Live Loop FPS | Peak GPU VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **CUDA (RTX 4070)** | 57.34 ms | 2.770 ms | 0.0232 ms | 4.66 ms | 6.38 ms (156.7 FPS) | **13.84 ms** | **15.69 FPS** | 47.23 MB |
| **CPU-Only (0 MB VRAM)** | 59.51 ms | 9.887 ms *(ASL Transf: 3.76 ms)* | 0.0275 ms | 4.42 ms | 5.97 ms (167.5 FPS) | **20.30 ms** | **15.27 FPS** | **0.00 MB** |

![Smoothness and Hardware Portability](results/plots/jerk_smoothness.png)

---

## 5. Repository Structure

```text
bilateral-asl-isl/
├── configs/
│   ├── concept_map.json                 # 50 locked bilingual concepts + POS tags
│   └── grammar_test_phrases.json        # 60 bilingual SVO <-> SOV evaluation phrases
├── checkpoints/
│   ├── isl_best.pt                      # Production ISL Full 255D CNN-1D (96.15%, 1.11 MB)
│   └── asl_best.pt                      # Production ASL Hands+Vel Transformer Transfer (69.51%, 1.27 MB)
├── data/
│   ├── canonical_poses/{isl,asl}/       # 100 canonical (30, 255) .npy signing bot poses (2.92 MB)
│   ├── splits_isl.json                  # Deterministic stratified 80/20 ISL split manifest
│   └── splits_asl.json                  # Deterministic stratified 80/20 ASL split manifest
├── results/
│   ├── recognition_metrics.json         # Experiments 1 & 2 baseline & ablation metrics
│   ├── architecture_benchmark.json      # 4-architecture + transfer + accel comparison metrics
│   ├── grammar_metrics.json             # Experiment 3 SVO <-> SOV benchmark
│   ├── smoothness_latency.json          # Experiment 4 jerk reduction + CUDA/CPU portability
│   └── plots/                           # Publication-ready 200-DPI figures & confusion matrices
└── src/
    ├── mediapipe_utils.py               # Locked (30, 126) / (30, 255) extractor & normalization
    ├── 01_align_datasets.py             # INCLUDE + WLASL vocabulary alignment & stratified splits
    ├── 02_extract_landmarks.py          # Multiprocessing MediaPipe extractor & canonical selector
    ├── 03_train_bilstm.py               # Multi-architecture trainer (cnn1d, bilstm, cnn_bilstm, transformer)
    ├── 04_grammar_reorder.py            # Deterministic SVO <-> SOV reorderer & English framing
    ├── 05_pose_stitcher.py              # Cubic-spline co-articulation stitcher & jerk benchmark
    ├── 06_live_demo.py                  # Two-mode live webcam app, 2.5D bot, 2.2x magnifier, TTS
    ├── 07_evaluate_paper_metrics.py     # Paper metrics aggregator & 200-DPI plot exporter
    └── 08_calibrate_signer.py           # Optional 3-shot desk calibration + 15s IDLE class (#50)
```

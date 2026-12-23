# PRD & Engineering Build Guide: Pose-Based Bidirectional ASL ↔ ISL Word & Short-Phrase Translator

**Version:** 1.0 (48-Hour Research Sprint Edition)  
**Target Hardware:** Laptop with NVIDIA RTX 4070 (8 GB VRAM), 16 GB RAM, 720p Webcam  
**Target Output:** Reproducible Python Software + Quantitative Benchmarks for IEEE / ACL-WSLP Research Paper  

---

## 1. Executive Context & Problem Statement

### 1.1 Why This Project Exists
Deaf users from different regions cannot communicate directly because regional sign languages are **mutually unintelligible natural languages**, not hand-coded English:
- **American Sign Language (ASL, `ase`):** Descends from Old French Sign Language (LSF); uses a **1-handed** manual alphabet; predominantly **SVO / topic-comment** word order.
- **Indian Sign Language (ISL, `ins`):** Independent Indo-Pakistani Sign Language family (distinct from Irish Sign Language `isg`); uses a **2-handed** manual alphabet; predominantly **SOV** word order with **clause-final WH-question words** and negation.

As of December 2026, peer-reviewed literature sits at two unhelpful extremes:
1. **Alphabet-Only Prototypes:** Published ASL-to-ISL work (e.g., Kumar et al., *IEEE Access* Vol. 13, 2025) translates only **one-way static A–Z fingerspelling**, ignoring dynamic words, grammar, and facial non-manual markers.
2. **Open-Domain Multi-GPU Models:** Open-domain continuous ISL translation on `iSign` still scores single-digit BLEU-4 (**3.61–8.58**), and blind test sets at ACL WSLP 2026 hovered near zero BLEU—producing unusable output on unseen signers. Direct continuous Sign-to-Sign models (Wu et al., May 2026; `arXiv:2609.35608`, Sep 2026) exist only for ASL ↔ CSL ↔ DGS and require multi-GPU A100/H100 clusters.

### 1.2 Core Objective & Novelty Thesis
Build and empirically evaluate the **first lightweight, true bidirectional (ASL ↔ ISL) dynamic word and short-phrase (2–4 word) translator** operating entirely in **MediaPipe pose space**. The system achieves novelty through four concrete contributions:
1. **True Bidirectional Dynamic Vocabulary:** Translates **30–50 overlapping everyday dynamic signs** both ways (`ASL → ISL` and `ISL → ASL`) via a shared semantic Concept ID bridge.
2. **Explicit Cross-Lingual Grammar Reordering:** Converts recognized phrase sequences between **ASL SVO / WH-fronted** syntax and **ISL SOV / WH-final** syntax.
3. **Smooth Pose-Stitched Live Output:** Uses **cubic-spline keypoint interpolation** over canonical target skeletons to render fluid, co-articulated output at **30+ FPS** without slow pixel-space diffusion.
4. **Empirical Articulator Ablation:** Quantifies `Hands-Only` vs. `Hands + Upper Body + Face (NMM)` recognition accuracy across 1-handed-dominant ASL vs. 2-handed-heavy ISL.

### 1.3 Strict Non-Goals (Do Not Build These)
To guarantee completion in 48 hours on an 8 GB RTX 4070, developers and coding agents MUST avoid:
- **No raw RGB video neural networks** (no I3D, VideoMAE, 3D-CNNs, or ViT frame backbones — they will OOM on 8 GB VRAM and take days to train).
- **No pixel-space diffusion or GAN video generation** (too slow for live calls and prone to Conditional Collapse on small datasets).
- **No local 7B+ LLM inference** for grammar reordering (keep reordering deterministic/rule-based for `<1 ms` latency and `0 MB` VRAM).
- **No static A–Z alphabet-only mode** and **no custom dataset filming** from scratch.

---

## 2. Environment & Hardware Specifications

### 2.1 Hardware Requirements
| Component | Minimum Supported | Target Development Machine |
| :--- | :--- | :--- |
| **GPU** | None (CPU-only works; ~30 min train) or 4 GB CUDA GPU | NVIDIA RTX 4070 Laptop (8 GB VRAM; ~5–10 min train) |
| **CPU** | 4-core modern CPU (i5 10th gen / Ryzen 5 4000+) | 6–8+ core CPU (accelerates MediaPipe `.npy` extraction) |
| **RAM** | 8 GB | 16 GB |
| **Disk Space** | 10 GB free (raw datasets + Python env; `.npy` cache is `<100 MB`) | 20 GB SSD |
| **Camera** | 720p @ 30 FPS built-in webcam | 720p/1080p webcam with even front lighting |

### 2.2 Software Stack & Installation
**CRITICAL:** Use **Python 3.10 or 3.11** (do not use Python 3.13+, as `mediapipe` prebuilt wheels frequently fail on newer Python releases).

```bash
# 1. Create and activate virtual environment (Python 3.10 or 3.11)
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux / macOS:
source .venv/bin/activate

# 2. Install PyTorch with CUDA (verify CUDA version via nvidia-smi)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# 3. Install core computer vision, ML, and evaluation dependencies
pip install mediapipe==0.10.14 opencv-python numpy scipy scikit-learn matplotlib sacrebleu tqdm
```

Verify GPU availability before proceeding:
```bash
python -c "import torch, mediapipe; print('CUDA:', torch.cuda.is_available(), '| MP:', mediapipe.__version__)"
```

---

## 3. Target Repository Structure

Create this exact folder layout so every script reads and writes deterministic paths:

```text
bilateral-asl-isl/
├── configs/
│   ├── concept_map.json            # Shared 30–50 Concept IDs, POS tags, and ASL/ISL folder mappings
│   └── grammar_test_phrases.json   # 50–100 bilingual ASL↔ISL test phrases for grammar evaluation
├── data/
│   ├── raw_isl/                    # Extracted INCLUDE-50 video folders
│   ├── raw_asl/                    # Matching WLASL / ASL Citizen video folders
│   ├── processed_hands/            # Track A .npy tensors: shape (30, 126) for ablation
│   │   ├── asl/
│   │   └── isl/
│   ├── processed_full/             # Track B .npy tensors: shape (30, 255) for primary model
│   │   ├── asl/
│   │   └── isl/
│   └── canonical_poses/            # 1 clean representative (30, 255) .npy clip per Concept ID
│       ├── asl/
│       └── isl/
├── checkpoints/
│   ├── asl_full.pt
│   ├── isl_full.pt
│   ├── asl_hands.pt
│   └── isl_hands.pt
├── results/
│   ├── recognition_metrics.json    # Top-1, Top-5, Macro-F1 (Full vs. Hands-Only ablation)
│   ├── grammar_metrics.json        # Exact-Match & BLEU before vs. after SVO↔SOV reordering
│   ├── smoothness_latency.json     # Latency (ms), FPS, and Mean Joint Jerk (Raw vs. Spline)
│   └── plots/                      # Confusion matrices & comparison charts for paper
├── src/
│   ├── 01_align_datasets.py        # Inspects raw folders, verifies overlap, generates concept_map.json
│   ├── 02_extract_landmarks.py     # MediaPipe Holistic batch extractor -> normalized (30, D) .npy files
│   ├── 03_train_bilstm.py          # PyTorch Bi-LSTM trainer & evaluator (Full + Hands-Only ablation)
│   ├── 04_grammar_reorder.py       # Deterministic SVO↔SOV & WH-final syntactic reordering module
│   ├── 05_pose_stitcher.py         # Cubic-spline co-articulation transition generator + jerk calculator
│   ├── 06_live_demo.py             # Real-time webcam input + live stitched target skeleton visualizer
│   └── 07_evaluate_paper_metrics.py# Aggregates all 4 experiments into paper-ready tables & plots
├── requirements.txt
└── README.md
```

---

## 4. Data Acquisition & Shared Concept Alignment

### 4.1 Exact Open-Source Datasets
1. **Indian Sign Language (ISL) — INCLUDE-50:**
   - **Source:** Zenodo (`https://zenodo.org/records/4010759`) / GitHub (`https://github.com/AI4Bharat/INCLUDE`)
   - **Scale & License:** 958 studio RGB videos, 50 everyday ISL words, CC BY 4.0.
2. **American Sign Language (ASL) — WLASL or ASL Citizen:**
   - **Source:** WLASL (`https://github.com/dxli94/WLASL`) or Microsoft ASL Citizen (`https://www.microsoft.com/en-us/research/project/asl-citizen/dataset-description/`).
   - **Action:** Download **only** the video clips corresponding to the **30–50 overlapping English glosses** present in `INCLUDE-50` (do not download the full 2,000-word WLASL archive if bandwidth is limited).

### 4.2 Target Vocabulary Selection Criteria
Prioritize overlapping words that allow constructing natural 2–4 word conversational phrases across 4 grammatical roles:
- **Pronouns / Subjects (`PRON`):** `I`, `YOU`, `WE`, `HE`, `SHE`, `THEY`
- **Verbs (`VERB`):** `GO`, `WANT`, `HELP`, `EAT`, `DRINK`, `SEE`, `COME`, `LIKE`, `WORK`, `SLEEP`
- **Nouns / Objects (`NOUN`):** `WATER`, `FOOD`, `HOME`, `DOCTOR`, `FAMILY`, `FRIEND`, `NAME`, `SCHOOL`, `BOOK`, `CAR`, `DOG`, `MONEY`
- **Questions / Negation / Social (`WH`, `NEG`, `INTJ`, `ADJ`):** `WHAT`, `WHERE`, `WHO`, `NO`, `NOT`, `HELLO`, `THANK_YOU`, `SORRY`, `PLEASE`, `GOOD`, `BAD`, `HAPPY`, `MORNING`

### 4.3 `configs/concept_map.json` Schema
Every word in the shared vocabulary MUST follow this schema:
```json
[
  {
    "concept_id": 0,
    "gloss": "WATER",
    "pos_tag": "NOUN",
    "isl_folder": "water",
    "asl_folder": "water"
  },
  {
    "concept_id": 1,
    "gloss": "WANT",
    "pos_tag": "VERB",
    "isl_folder": "want",
    "asl_folder": "want"
  },
  {
    "concept_id": 2,
    "gloss": "WHAT",
    "pos_tag": "WH",
    "isl_folder": "what",
    "asl_folder": "what"
  }
]
```

### 4.4 Data Quality Gate & Splits
- **Minimum clip threshold:** Every included `concept_id` MUST have **≥ 10 valid videos** in both ASL and ISL. Drop any overlapping class with fewer than 10 usable clips.
- **Train/Test Split:** Stratified **80% Train / 20% Test** per language with fixed `random_state=42` (use signer-disjoint splits if signer IDs are present in metadata). Save split manifests to `data/splits_asl.json` and `data/splits_isl.json` so both `Full` and `Hands-Only` models train and test on the exact same clips.

---

## 5. Feature Engineering & Tensor Specification (`src/02_extract_landmarks.py`)

Run **MediaPipe Holistic** (`static_image_mode=False`, `model_complexity=1`, `min_detection_confidence=0.5`, `min_tracking_confidence=0.5`) on every video clip.

### 5.1 Exact Feature Vector Dimensions (Per Frame)
Extract two parallel `.npy` versions for the ablation study:

| Track | Folder | Included Landmarks | Exact Float Count (`D`) |
| :--- | :--- | :--- | :--- |
| **Track A (Ablation)** | `data/processed_hands/` | Left Hand (`21 × 3`) + Right Hand (`21 × 3`) | **`126`** |
| **Track B (Primary)** | `data/processed_full/` | Upper Body Pose (`15 × 3 = 45`, indices `0, 11–24`) + Left Hand (`63`) + Right Hand (`63`) + Key Face NMMs (`28 × 3 = 84`, eyebrows, eyes, nose tip, outer/inner lip contour) | **`255`** |

**Selected 28 MediaPipe FaceMesh NMM Indices (for Track B):**
- Eyebrows (question/negation grammar): `[70, 63, 105, 66, 107, 336, 296, 334, 293, 300]` (10 points)
- Eyes & Nose anchor (gaze/head tilt): `[33, 133, 362, 263, 1, 152]` (6 points)
- Lips / Mouthing contour: `[61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 17]` (12 points)

### 5.2 Spatial Normalization & Dropout Mitigation
1. **Shoulder-Centered Normalization:** For each frame, compute the shoulder midpoint `M = (L_shoulder + R_shoulder) / 2` (Pose landmarks `#11` and `#12`) and shoulder width `S = ||L_shoulder - R_shoulder||_2 + 1e-6`. Normalize every `(x, y, z)` coordinate as `(p - M) / S`. This makes features invariant to camera distance, framing, and signer height.
2. **Binary Hand-Dropout Mitigation:** MediaPipe snaps lost hands to all-zeros (`c=0`). If a hand is missing on frame `t`, **carry forward** the previous valid frame `t-1` (for up to 3 consecutive frames); otherwise zero-fill. Discard any video clip where **>50% of frames** have both hands undetected.
3. **Temporal Resampling (`T = 30`):** Resample every variable-length clip to exactly **`T = 30` frames** using uniform linear interpolation along the time axis (`scipy.interpolate.interp1d`).
4. **Output Format:** Save as `np.float32` `.npy` arrays of shape `(30, 126)` (Track A) and `(30, 255)` (Track B).
5. **Canonical Dictionary Selection:** For each `concept_id` in ASL and ISL, automatically select the training clip with the **highest hand-detection completeness (>95% valid frames) and closest-to-median duration** and copy its `(30, 255)` array to `data/canonical_poses/{lang}/{concept_id}.npy`.

---

## 6. Model Architecture & Training Specification (`src/03_train_bilstm.py`)

Train **four** lightweight PyTorch models using the exact same script (`--lang {asl|isl} --mode {full|hands}`):
- `checkpoints/asl_full.pt` (`D=255`) and `checkpoints/isl_full.pt` (`D=255`)
- `checkpoints/asl_hands.pt` (`D=126`) and `checkpoints/isl_hands.pt` (`D=126`)

### 6.1 Neural Architecture (`PoseBiLSTM`)
1. **Input Projection:** `Linear(D, 128) → LayerNorm(128) → ReLU → Dropout(0.2)`
2. **Sequence Encoder:** `nn.LSTM(input_size=128, hidden_size=128, num_layers=2, batch_first=True, bidirectional=True, dropout=0.3)` → output shape `(B, 30, 256)`
3. **Temporal Attention Pooling:** Learned scalar attention weights `α = softmax(Linear(256, 1))` over the 30 frames → weighted sum `context = sum(α_t * h_t)` → shape `(B, 256)`
4. **Classification Head:** `Linear(256, 128) → ReLU → Dropout(0.3) → Linear(128, num_classes)`

### 6.2 Training Hyperparameters & Augmentation
- **Optimizer:** `AdamW(lr=1e-3, weight_decay=1e-4)`
- **Loss:** `CrossEntropyLoss(label_smoothing=0.1)`
- **Scheduler:** `CosineAnnealingLR(T_max=80)`
- **Batch Size / Epochs:** Batch size `32`, max `80` epochs, early stopping patience `15` on validation Macro-F1.
- **On-the-fly Pose Augmentation (Train split only):**
  - Additive Gaussian coordinate jitter (`σ = 0.015`, `p = 0.5`)
  - Random spatial scale jitter (`× U[0.92, 1.08]`, `p = 0.5`)
  - Random temporal shift/crop (`±2` frames, `p = 0.5`)
  - *Do NOT horizontally flip* unless dominant/non-dominant hand channels are also swapped.

---

## 7. Cross-Lingual SVO ↔ SOV Grammar Reordering (`src/04_grammar_reorder.py`)

### 7.1 Deterministic Linguistic Rules
Each input is a list of `(concept_id, gloss, pos_tag)` tuples from the recognizer.

- **Direction: `ASL → ISL` (SVO / WH-fronted → SOV / WH-final):**
  1. Extract any `WH` tokens (`WHAT`, `WHERE`, `WHO`) and append them to the **end** of the clause.
  2. Extract any `NEG` tokens (`NO`, `NOT`) and place them **after the main `VERB`** (before trailing `WH` if any).
  3. If the remaining sequence contains a `VERB` followed by one or more `NOUN` / `OBJ` tokens, swap them so the **`VERB` moves after the object** (`[Subj, Verb, Obj]` → `[Subj, Obj, Verb]`).
- **Direction: `ISL → ASL` (SOV / WH-final → SVO / WH-fronted):**
  1. Extract clause-final `WH` tokens and move them to the **front** of the clause.
  2. If a `VERB` sits at the end after `Subject + Object`, move the **`VERB` between Subject and Object** (`[Subj, Obj, Verb]` → `[Subj, Verb, Obj]`).
  3. Move post-verbal `NEG` tokens directly **before the `VERB`**.

### 7.2 Transformation Examples
| Direction | Input Gloss Sequence | Reordered Target Sequence | Rule Triggered |
| :--- | :--- | :--- | :--- |
| `ASL → ISL` | `[I, WANT, WATER]` | `[I, WATER, WANT]` | SVO → SOV |
| `ASL → ISL` | `[WHAT, YOUR, NAME]` | `[YOUR, NAME, WHAT]` | WH-Final |
| `ASL → ISL` | `[I, NOT, EAT, FOOD]` | `[I, FOOD, EAT, NOT]` | SOV + Post-verbal Negation |
| `ISL → ASL` | `[I, HOME, GO]` | `[I, GO, HOME]` | SOV → SVO |
| `ISL → ASL` | `[DOCTOR, WHERE]` | `[WHERE, DOCTOR]` | WH-Fronting |

### 7.3 Grammar Test Benchmark (`configs/grammar_test_phrases.json`)
Author **50–100 everyday 2–5 word bilingual gloss pairs** using strictly words from `concept_map.json`, covering statements, negations, and WH-questions. Evaluate `Exact-Match Accuracy (%)` and corpus `BLEU` (`sacrebleu`) comparing **Word-for-Word Baseline (no reordering)** vs. **SVO↔SOV Reorderer**.

---

## 8. Cubic-Spline Pose Stitching & Live Renderer (`src/05_pose_stitcher.py`, `src/06_live_demo.py`)

### 8.1 Smooth Co-Articulation Stitching Algorithm
Given a reordered target sequence `[C_1, C_2, ..., C_m]`:
1. Load canonical `(30, 255)` pose arrays `P_1, P_2, ..., P_m` from `data/canonical_poses/{target_lang}/`.
2. For each adjacent pair `(P_i, P_{i+1})`:
   - Take the last 3 frames of `P_i` (at timestamps `t = [0, 1, 2]`) and the first 3 frames of `P_{i+1}` (at timestamps `t = [9, 10, 11]`, leaving a `K = 6` transition gap).
   - Fit `scipy.interpolate.CubicSpline` independently across all 255 coordinate channels and evaluate at `t = [3, 4, 5, 6, 7, 8]` to synthesize `6` smooth transition frames.
   - Concatenate `[P_1, Trans_{1→2}, P_2, Trans_{2→3}, ..., P_m]`.

### 8.2 Motion Smoothness Metric (Mean Joint Jerk)
Compute discrete 3rd-order temporal derivative (jerk) across all 3D hand and wrist coordinates `p(t)`:
- Velocity: `v(t) = p(t+1) - p(t)`
- Acceleration: `a(t) = v(t+1) - v(t)`
- Jerk: `j(t) = a(t+1) - a(t)`
- **Metric:** `Mean Joint Jerk = mean(||j(t)||_2)` over the boundary windows (`±5` frames around every sign transition). Compare **Raw Concatenation** vs. **Cubic-Spline Stitching** (expect a sharp, statistically clear drop in boundary jerk).

### 8.3 Live Bidirectional Webcam Loop (`src/06_live_demo.py`)
- **UI Layout:** Split-screen OpenCV window (`1280 × 540`):
  - **Left Pane:** Live webcam feed with MediaPipe skeleton overlay, active mode indicator (`ASL → ISL` or `ISL → ASL`, toggled via keyboard `TAB`), and live recognized word buffer.
  - **Right Pane:** Real-time 30+ FPS rendered 2D/3D target skeleton playing back the reordered, spline-stitched translation with gloss subtitles underneath.
- **Sign Segmentation Trigger (Simple & Reliable for Live Demos):**
  - Maintain a rolling 30-frame normalized pose buffer.
  - Compute mean wrist velocity over the last 5 frames. When the signer enters active motion (`velocity > v_start`) and then pauses (`velocity < v_stop` for 8 frames) OR presses `SPACE` to capture a sign, classify the 30-frame buffer and append the Concept ID to the phrase buffer (ignore predictions with `softmax confidence < 0.65`).
  - Pressing `ENTER` (or pausing 1.5 seconds with ≥1 sign in buffer) runs `04_grammar_reorder.py` → `05_pose_stitcher.py` and plays the target skeleton smoothly in the right pane while logging exact end-to-end latency in milliseconds.

---

## 9. Quantitative Paper Evaluation Suite (`src/07_evaluate_paper_metrics.py`)

Every claim in the final research paper MUST be backed by these 4 automated output artifacts saved in `results/`:

| Experiment | Metric(s) Reported | What It Proves |
| :--- | :--- | :--- |
| **1. Bidirectional Word Recognition** | Top-1 Acc, Top-5 Acc, Macro-F1, Per-Class Confusion Matrices (ASL & ISL) | Proves viable full-word bidirectional translation beyond static A–Z letters. |
| **2. Articulator Ablation Study** | `Hands-Only (126D)` vs. `Hands + Body + Face (255D)` accuracy delta | Empirically validates that upper-body and facial NMMs boost 2-handed ISL more than ASL (aligning with Elaswad & Saqr, WSLP 2026). |
| **3. SVO ↔ SOV Grammar Benchmark** | Exact-Match % & `sacrebleu` BLEU on 50–100 bilingual phrases (Baseline vs. Reordered) | Proves cross-lingual syntactic fidelity rather than word-for-word lookup. |
| **4. Live Efficiency & Smoothness** | End-to-end latency (ms), live FPS on RTX 4070, Boundary Mean Joint Jerk (Raw vs. Spline) | Proves real-time consumer-laptop viability and quantitative motion smoothness. |

---

## 10. Exact 48-Hour Execution Checklist

### Day 1 — Data, Extraction & Core Models (Hours 0–16)
- [ ] **Hours 0–1:** Set up Python 3.10/3.11 `.venv`, install dependencies, verify RTX 4070 CUDA.
- [ ] **Hours 1–5:** Download `INCLUDE-50` + matching `WLASL` / `ASL Citizen` clips; run `01_align_datasets.py` to lock 30–50 overlapping words (`≥10` clips each) and save `configs/concept_map.json` + 80/20 splits.
- [ ] **Hours 5–10:** Run `02_extract_landmarks.py` to generate `data/processed_hands/`, `data/processed_full/`, and `data/canonical_poses/`. Verify `>95%` clean clip extraction.
- [ ] **Hours 10–16:** Run `03_train_bilstm.py` for all 4 models (`asl_full`, `isl_full`, `asl_hands`, `isl_hands`). Verify `≥80%` test Top-1 on primary models and export confusion matrices + ablation deltas.

### Day 2 — Grammar, Pose Stitching, Live Demo & Paper (Hours 16–48)
- [ ] **Hours 16–20:** Implement `04_grammar_reorder.py`, author `configs/grammar_test_phrases.json` (50–100 phrases), and record Exact-Match & BLEU gains.
- [ ] **Hours 20–26:** Implement `05_pose_stitcher.py` and `06_live_demo.py`. Verify smooth 30+ FPS split-screen live webcam demo and log Mean Joint Jerk reduction.
- [ ] **Hours 26–32:** Run `07_evaluate_paper_metrics.py` to generate final paper-ready JSON tables, latency/FPS logs, and high-DPI PNG figures; document real failure modes (2-handed ISL self-occlusion, unseen lighting).
- [ ] **Hours 32–48:** Draft and polish the research paper (Introduction, Related Work citing Kumar et al. 2025, Wu et al. 2026, WSLP 2025/2026, Bragg et al. ASSETS '23; Methodology; 4-Experiment Results; Honest Limitations & Future Work).

---

## 11. Honest Limitations & Future Scaling Notes (Include in Paper Discussion)
To ensure credibility with academic reviewers and Deaf community stakeholders (Bragg et al., ACM ASSETS '23; De Meulder, 2025):
1. **Closed Vocabulary:** Scope is intentionally bounded to 30–50 overlapping everyday words to establish a clean, reproducible low-compute baseline; scaling to open-domain sentences requires synthetic cross-lingual sign back-translation (adapting Wu et al., 2026 to `How2Sign` + `iSign`).
2. **Two-Handed Occlusion:** Single-camera MediaPipe tracking still degrades when ISL two-handed signs overlap; future iterations should integrate multi-view pose priors or dominance canonicalization (Lanza, WSLP 2026).
3. **Deaf-in-the-Loop Evaluation:** Automated metrics (Top-1, BLEU, Jerk) validate engineering feasibility, but real-world deployment requires native Deaf ASL and ISL signer comprehension testing and regional ISL dialect coverage.

# Person A — Phase 1 Line-by-Line Execution Guide
**Project:** Pose-Based Bidirectional ASL ↔ ISL Word & Short-Phrase Translator  
**Role:** Data Pipeline, Alignment, Batch Extraction Runner & PyTorch ML Lead  
**Hardware:** Core i9 (14th Gen) · NVIDIA RTX 4070 (8 GB VRAM) · 32 GB RAM · Gemini Pro  
**Phase 1 Window:** Hours 0–4 (Parallel with Person B)  
**Reference Master Spec:** `PRD_Bilateral_ASL_ISL_Translator.md`

---

## 1. Big-Picture Context & Why Your Role Matters
We are building a **reproducible, low-compute, true bidirectional (ASL ↔ ISL) translator** for **30–50 overlapping everyday dynamic words** and **2–4 word grammatical phrases** (SVO ↔ SOV + WH-final reordering) with **30+ FPS cubic-spline pose-stitched output**. Unlike prior IEEE Access work limited to one-way static A–Z letters (Kumar et al., 2025) or datacenter-only open-domain models scoring 3–8 BLEU-4 on ISL (`iSign`), our pose-space pipeline trains in minutes on your RTX 4070 and runs smoothly even on Person B’s weaker GTX 1650 laptop.

**Your Phase 1 Mission:**
1. Initialize the shared GitHub repository and lock the exact folder/contract structure.
2. Download the raw **INCLUDE-50** (ISL) and matching **WLASL / ASL Citizen** (ASL) video datasets on your 32 GB RAM machine (so Person B never chokes their 8 GB RAM laptop with gigabytes of `.mp4` files).
3. Align the **30–50 overlapping words**, generate `configs/concept_map.json` + fixed 80/20 splits, and push them to `main`.
4. Pre-build and test `src/03_train_bilstm.py` on **dummy tensors** so training is ready the second Person B merges the MediaPipe extractor.
5. At the Phase 1 Sync Point, pull Person B’s extractor, run batch extraction on your i9 across all ~1,500–2,000 videos, and send the `<100 MB` `.npy` zip to Person B.

---

## 2. What Person B Is Doing in Parallel (So You Stay Synced)
While you execute this guide, **Person B** (i5 10th Gen, GTX 1650 4 GB, 8 GB RAM, Claude Pro, MediaPipe specialist) is working on branch `feat/mediapipe-extractor` to deliver **two files** via Pull Request:
- **`src/mediapipe_utils.py`** exposing:
  - `extract_frame(bgr_frame) -> (vec_126, vec_255, hands_detected)`
  - `extract_clip(video_path, target_frames=30) -> (arr_126, arr_255, valid_ratio)`
- **`src/02_extract_landmarks.py`** — the batch runner that reads **your** `configs/concept_map.json`, calls `extract_clip()` on `data/raw_isl/` and `data/raw_asl/`, and writes normalized `float32` `.npy` arrays to `data/processed_hands/`, `data/processed_full/`, and `data/canonical_poses/`.

### Non-Negotiable Shared Contract (Both Laptops Must Match)
| Contract Item | Locked Value | Owned By |
| :--- | :--- | :--- |
| Python Version | **3.10 or 3.11** (never 3.13+) | Both |
| MediaPipe Version | **`mediapipe==0.10.14`** | Both |
| Track A `.npy` Shape (Hands-Only Ablation) | **`(30, 126)`**, `dtype=float32` | Person B produces → Person A trains |
| Track B `.npy` Shape (Primary Full + Face) | **`(30, 255)`**, `dtype=float32` | Person B produces → Person A trains |
| Shared Label Mapping | `configs/concept_map.json` (`concept_id: 0..N-1`) | Person A produces → Person B consumes |
| Train/Test Splits | `data/splits_asl.json`, `data/splits_isl.json` (80/20, `seed=42`) | Person A produces → Both reference |

---

## 3. Step-by-Step Line-by-Line Execution (Person A)

### Step A1: Create the Shared GitHub Repository & Environment (0:00 – 0:25)
1. Create a new private GitHub repository named `bilateral-asl-isl` and invite Person B as a collaborator.
2. Open your terminal (PowerShell on Windows or Bash on Linux) and run:
```bash
mkdir bilateral-asl-isl
cd bilateral-asl-isl
git init
git branch -M main
```
3. Create the exact directory skeleton:
```bash
mkdir -p configs data/raw_isl data/raw_asl data/processed_hands/asl data/processed_hands/isl data/processed_full/asl data/processed_full/isl data/canonical_poses/asl data/canonical_poses/isl checkpoints results/plots src
```
4. Create `.gitignore` in the repo root with these exact lines (so large videos and weights never bloat Git):
```text
.venv/
__pycache__/
*.pyc
data/raw_isl/
data/raw_asl/
data/processed_hands/
data/processed_full/
data/canonical_poses/
checkpoints/
*.mp4
*.avi
*.mov
*.zip
*.pt
*.npy
```
5. Create `requirements.txt` in the repo root:
```text
mediapipe==0.10.14
opencv-python>=4.9.0
numpy>=1.26.0,<2.0.0
scipy>=1.11.0
scikit-learn>=1.4.0
matplotlib>=3.8.0
sacrebleu>=2.4.0
tqdm>=4.66.0
```
6. Create your Python 3.10/3.11 virtual environment and install PyTorch with CUDA for your RTX 4070:
```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux:
# source .venv/bin/activate

pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```
7. **Verification Gate A1:** Run this one-liner and confirm `CUDA: True` and `MP: 0.10.14`:
```bash
python -c "import torch, mediapipe, cv2, scipy; print('CUDA:', torch.cuda.is_available(), '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None', '| MP:', mediapipe.__version__)"
```
8. Commit and push the initial scaffold to `main` so **Person B can clone immediately**:
```bash
git add .gitignore requirements.txt
git commit -m "chore: initialize bilateral-asl-isl repo structure and pinned requirements"
git remote add origin <YOUR_GITHUB_REPO_URL>
git push -u origin main
```
*Ping Person B right now: "Repo is live on `main` — clone it and start branch `feat/mediapipe-extractor`."*

---

### Step A2: Download Raw ISL & ASL Datasets (0:25 – 1:45)
1. **Download INCLUDE-50 (ISL):**
   - Go to Zenodo (`https://zenodo.org/records/4010759`) or AI4Bharat INCLUDE GitHub (`https://github.com/AI4Bharat/INCLUDE`) and download the **INCLUDE-50** subset (~958 videos, 50 classes, CC BY 4.0).
   - Unzip into `data/raw_isl/` so each word has its own subfolder (e.g., `data/raw_isl/water/*.MOV`, `data/raw_isl/hello/*.MOV`).
2. **Download Matching ASL Clips (WLASL or ASL Citizen):**
   - Download **WLASL** (`https://github.com/dxli94/WLASL` or Kaggle mirror of WLASL videos) OR **Microsoft ASL Citizen** (`https://www.microsoft.com/en-us/research/project/asl-citizen/dataset-description/`).
   - Organize matching word clips into `data/raw_asl/<word>/` (lowercase folder names, e.g., `data/raw_asl/water/*.mp4`).
   - **Time-Saver Tip:** Only copy/extract folders whose English word matches a word in `data/raw_isl/`! You do **not** need all 2,000 WLASL classes.

---

### Step A3: Build & Run `src/01_align_datasets.py` (1:45 – 2:45)
1. Write `src/01_align_datasets.py` to perform four exact jobs:
   - Scan `data/raw_isl/` and `data/raw_asl/` folder names (normalizing case/whitespace and mapping obvious synonyms if needed, e.g., `thank you` → `thank_you`).
   - Filter to overlapping words that have **≥ 10 valid video files** in **both** `data/raw_isl/` and `data/raw_asl/`. Aim for **30–50 overlapping words** covering `PRON`, `VERB`, `NOUN`, `WH`, `NEG`, `ADJ`, and `INTJ` so Phase 2 grammar reordering has rich 2–4 word phrases.
   - Write `configs/concept_map.json` with this **exact schema** (Person B’s `02_extract_landmarks.py` depends on these exact key names):
```json
[
  {
    "concept_id": 0,
    "gloss": "WATER",
    "pos_tag": "NOUN",
    "isl_folder": "water",
    "asl_folder": "water"
  }
]
```
   - Generate deterministic stratified **80% train / 20% test** splits (`random_state=42`) saved to `data/splits_asl.json` and `data/splits_isl.json` mapping each relative filename to `"train"` or `"test"`.
2. **Verification Gate A3:** Confirm:
   - `configs/concept_map.json` has 30–50 entries with contiguous `concept_id` values `0..N-1`.
   - Every entry has a valid `pos_tag` (`PRON`, `VERB`, `NOUN`, `WH`, `NEG`, `ADJ`, `INTJ`).
   - Every class has `≥ 10` clips in both ASL and ISL.
3. Push `src/01_align_datasets.py`, `configs/concept_map.json`, and `data/splits_*.json` to `main`:
```bash
git add src/01_align_datasets.py configs/concept_map.json data/splits_asl.json data/splits_isl.json
git commit -m "feat: align overlapping ASL-ISL vocabulary and lock concept_map.json"
git push origin main
```
*Ping Person B: "`configs/concept_map.json` is pushed to `main` — pull it to test your batch script schema."*

---

### Step A4: Pre-Build & Dry-Run `src/03_train_bilstm.py` on Dummy Data (2:45 – 3:45)
Do **not** sit idle waiting for Person B’s MediaPipe PR! Build the entire PyTorch training pipeline now using synthetic random tensors matching the locked contract:
1. Implement `PoseBiLSTM` in `src/03_train_bilstm.py` matching PRD Section 6:
   - Input `(B, 30, D)` where `D=255` (`--mode full`) or `D=126` (`--mode hands`).
   - `Linear(D, 128) → LayerNorm(128) → ReLU → Dropout(0.2)`
   - `nn.LSTM(128, 128, num_layers=2, batch_first=True, bidirectional=True, dropout=0.3)` → `(B, 30, 256)`
   - Learned Temporal Attention Pooling (`Linear(256, 1) → softmax`) → `(B, 256)`
   - `Linear(256, 128) → ReLU → Dropout(0.3) → Linear(128, num_classes)`
2. Add CLI arguments: `--lang {asl|isl}`, `--mode {full|hands}`, `--dummy` (generates fake `(30, D)` tensors for dry-run testing), `--epochs 80`, `--batch_size 32`.
3. Include on-the-fly pose augmentation (Gaussian noise `σ=0.015`, scale jitter `U[0.92, 1.08]`, temporal shift `±2` frames — **no horizontal flip**).
4. Include automated logging of **Top-1 Accuracy, Top-5 Accuracy, Macro-F1**, and Confusion Matrix PNG export to `results/plots/`.
5. **Verification Gate A4:** Run a 5-epoch dry run on your RTX 4070:
```bash
python src/03_train_bilstm.py --lang isl --mode full --dummy --epochs 5
python src/03_train_bilstm.py --lang asl --mode hands --dummy --epochs 5
```
Confirm zero CUDA errors, peak VRAM `< 1.5 GB`, and checkpoint saving to `checkpoints/`. Commit and push `src/03_train_bilstm.py` to `main`.

---

### Step A5: Phase 1 Sync Point — Merge Person B’s Extractor & Run Batch Extraction (3:45 – 4:15)
1. Review and merge Person B’s Pull Request (`feat/mediapipe-extractor` → `main`), which adds `src/mediapipe_utils.py` and `src/02_extract_landmarks.py`.
2. Pull `main` on your i9 laptop and execute batch extraction across all aligned ASL and ISL clips:
```bash
git pull origin main
python src/02_extract_landmarks.py --config configs/concept_map.json
```
3. Verify extraction output:
   - `data/processed_hands/{asl,isl}/*.npy` all have shape `(30, 126)`, `float32`, zero `NaN`s.
   - `data/processed_full/{asl,isl}/*.npy` all have shape `(30, 255)`, `float32`, zero `NaN`s.
   - `data/canonical_poses/{asl,isl}/{concept_id}.npy` has exactly 1 clean clip per `concept_id`.
   - Valid clip retention rate is `> 90–95%`.
4. **Package & Share with Person B:** Zip `data/processed_hands/`, `data/processed_full/`, and `data/canonical_poses/` into `processed_npy_bundle.zip` (`< 100 MB` total) and upload it to your shared Google Drive folder for Person B.

**Phase 1 Complete!** You are now ready for Phase 2: you will train all 4 real PyTorch checkpoints (`asl_full`, `isl_full`, `asl_hands`, `isl_hands`) on your RTX 4070 (~25 minutes total) and run the ablation study, while Person B builds the cubic-spline pose stitcher and live 30 FPS demo using `data/canonical_poses/`.

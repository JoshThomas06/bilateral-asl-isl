# Person B — Phase 1 Line-by-Line Execution Guide
**Project:** Pose-Based Bidirectional ASL ↔ ISL Word & Short-Phrase Translator  
**Role:** MediaPipe Holistic Tracking, Normalization & Hardware-Efficiency Lead  
**Hardware:** Core i5 (10th Gen) · NVIDIA GTX 1650 (4 GB VRAM) · 8 GB RAM · Claude Pro  
**Phase 1 Window:** Hours 0–4 (Parallel with Person A)  
**Reference Master Spec:** `PRD_Bilateral_ASL_ISL_Translator.md`

---

## 1. Big-Picture Context & Why Your Role Matters
We are building a **reproducible, low-compute, true bidirectional (ASL ↔ ISL) translator** for **30–50 overlapping everyday dynamic words** and **2–4 word grammatical phrases** (SVO ↔ SOV + WH-final reordering) with **30+ FPS cubic-spline pose-stitched output**. Unlike prior IEEE Access work limited to one-way static A–Z letters (Kumar et al., 2025) or heavy multi-GPU models scoring 3–8 BLEU-4 on continuous ISL (`iSign`), our entire system runs in **MediaPipe pose space**.

Because you have stronger MediaPipe/tracking intuition **and** you are developing on the weaker laptop (i5 + 8 GB RAM + GTX 1650), **your machine is our official performance benchmark**: if your MediaPipe extractor and live loop run cleanly at 20–30 FPS on your laptop, we guarantee the final product runs on both of your machines and weaker student laptops.

**Your Phase 1 Mission:**
1. Clone the repo initialized by Person A and set up the exact pinned Python + MediaPipe environment.
2. Build `src/mediapipe_utils.py` implementing the locked **126D (Hands-Only)** and **255D (Upper Body + Hands + 28 Face NMMs)** feature extractors with **shoulder-centered normalization** and **3-frame hand-dropout carry-forward**.
3. Stress-test `mediapipe_utils.py` locally on 3–5 sample videos / webcam clips on your i5 laptop (you do **NOT** need to download the gigabytes of raw datasets!).
4. Build `src/02_extract_landmarks.py` (the batch extraction script + canonical pose selector) and open a Pull Request to `main` so Person A can run it across all ~2,000 videos on their i9-14th gen.

---

## 2. What Person A Is Doing in Parallel (So You Stay Synced)
While you execute this guide, **Person A** (Core i9 14th Gen, RTX 4070 8 GB, 32 GB RAM, Gemini Pro) is working on `main` to deliver:
- **Initial Repo + `requirements.txt` + `.gitignore`** (pushed within the first 25 minutes).
- **Raw Dataset Downloads (`INCLUDE-50` + matching `WLASL`/`ASL Citizen`)** stored locally on Person A’s SSD (you never have to download these).
- **`configs/concept_map.json`** (pushed around Hour 2.5) defining the 30–50 overlapping words with exact keys: `concept_id`, `gloss`, `pos_tag`, `isl_folder`, `asl_folder`.
- **`src/03_train_bilstm.py`** — the PyTorch Bi-LSTM trainer pre-tested on dummy `(30, 126)` and `(30, 255)` tensors, waiting to train on the real `.npy` files your extractor produces.

### Non-Negotiable Shared Contract (Both Laptops Must Match)
| Contract Item | Locked Value | Owned By |
| :--- | :--- | :--- |
| Python Version | **3.10 or 3.11** (never 3.13+) | Both |
| MediaPipe Version | **`mediapipe==0.10.14`** | Both |
| Track A `.npy` Shape (Hands-Only Ablation) | **`(30, 126)`**, `dtype=float32` | Person B produces → Person A trains |
| Track B `.npy` Shape (Primary Full + Face) | **`(30, 255)`**, `dtype=float32` | Person B produces → Person A trains |
| Shared Label Mapping | `configs/concept_map.json` (`concept_id: 0..N-1`) | Person A produces → Person B consumes |
| Zero NaN/Inf Guarantee | Strictly finite `float32` values on every frame | Person B enforces |

---

## 3. Step-by-Step Line-by-Line Execution (Person B)

### Step B1: Clone Repo, Create Branch & Match Environment (0:25 – 0:45)
Wait for Person A’s ping that `main` is pushed, then run:
```bash
git clone <YOUR_GITHUB_REPO_URL>
cd bilateral-asl-isl
git checkout -b feat/mediapipe-extractor

# Create Python 3.10 or 3.11 venv
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt
```
*(Note: You do not need to install the heavy CUDA PyTorch wheel during Phase 1 unless you want to; CPU PyTorch or installing `torch` in Phase 2 is fine since Phase 1 is pure MediaPipe + OpenCV + NumPy + SciPy.)*

**Verification Gate B1:** Run:
```bash
python -c "import mediapipe, cv2, numpy, scipy; print('MP:', mediapipe.__version__, '| CV2:', cv2.__version__)"
```
Confirm `MP: 0.10.14`.

---

### Step B2: Build `src/mediapipe_utils.py` (0:45 – 2:30)
This is the single most important reusable module in the entire project—Person A will call it for batch dataset extraction, and **you** will call the exact same `extract_frame()` function in Phase 2 for the live 30 FPS webcam demo.

Implement these exact specifications inside `src/mediapipe_utils.py`:

1. **Exact Landmark Index Constants (Copy Verbatim):**
```python
# 15 Upper-Body Pose Landmarks (nose + shoulders, elbows, wrists, pinky/index/thumb tips, hips)
UPPER_BODY_INDICES = [0, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24]  # 15 * 3 = 45 floats

# 28 Key Facial Non-Manual Marker (NMM) Landmarks from MediaPipe FaceMesh
FACE_NMM_INDICES = [
    # Eyebrows (10 points: question & negation grammar)
    70, 63, 105, 66, 107, 336, 296, 334, 293, 300,
    # Eyes & Nose/Chin anchor (6 points: gaze & head tilt)
    33, 133, 362, 263, 1, 152,
    # Lips / Mouthing contour (12 points: mouthing disambiguation)
    61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 17
]  # 28 * 3 = 84 floats
```
2. **Exact Channel Layout Verification:**
   - **`vec_126` (Track A — Hands-Only):** `[Left Hand (21×3 = 63), Right Hand (21×3 = 63)]` → **126 floats**.
   - **`vec_255` (Track B — Full Body + Face):** `[Upper Body (15×3 = 45), Left Hand (63), Right Hand (63), Face NMM (28×3 = 84)]` → **`45 + 63 + 63 + 84 = 255` floats**.
3. **Shoulder-Centered Spatial Normalization (Critical for Signer Independence):**
   - Extract Left Shoulder (`pose_landmarks[11]`) and Right Shoulder (`pose_landmarks[12]`) as `(x, y, z)`.
   - Compute midpoint `M = (L_sh + R_sh) / 2.0` and shoulder width `S = np.linalg.norm(L_sh - R_sh) + 1e-6`.
   - If pose landmarks are missing on a frame, fallback to `M = [0.5, 0.5, 0.0]`, `S = 1.0`.
   - Normalize every detected landmark point `p` as `(p - M) / S`. Leave undetected hand/face points as `0.0` (do **not** subtract `M` from missing all-zero points!).
4. **Function 1 — `extract_frame(bgr_frame, holistic_model)`:**
   - Converts BGR → RGB, runs `holistic_model.process(rgb)`, and returns `(vec_126, vec_255, left_ok, right_ok)` where both vectors are `np.float32` and `left_ok`/`right_ok` are booleans.
   - Keep `model_complexity=1`, `static_image_mode=False`, `min_detection_confidence=0.5`, `min_tracking_confidence=0.5`.
5. **Function 2 — `extract_clip(video_path, target_frames=30)`:**
   - Reads all frames from `video_path` via `cv2.VideoCapture`.
   - **3-Frame Hand-Dropout Carry-Forward Fix:** MediaPipe snaps occluded hands to `0.0` (especially common in 2-handed ISL). If `left_ok` is `False` at frame `t`, copy the previous valid left-hand `63` floats from `t-1` for up to **3 consecutive frames** before falling back to zeros. Do the exact same independently for the right hand.
   - Compute `valid_ratio = (frames where at least one hand was detected) / total_frames`.
   - Resample the `(num_frames, 126)` and `(num_frames, 255)` arrays to exact length `T = 30` using `scipy.interpolate.interp1d` (linear interpolation along axis 0).
   - Assert `arr_126.shape == (30, 126)`, `arr_255.shape == (30, 255)`, `np.isfinite(arr_126).all()`, and `np.isfinite(arr_255).all()`.
   - Return `(arr_126.astype(np.float32), arr_255.astype(np.float32), float(valid_ratio))`.

---

### Step B3: Stress-Test Locally on Your i5 / GTX 1650 Laptop (2:30 – 3:00)
Write a tiny quick-check script (or `if __name__ == "__main__":` block inside `src/mediapipe_utils.py`) and test on **your own webcam** for 5 seconds + **2–3 short test `.mp4` videos**:
1. **Check 1 (Shapes & NaNs):** Verify output shapes are strictly `(30, 126)` and `(30, 255)` with `dtype=float32` and zero `NaN`/`Inf`.
2. **Check 2 (Normalization Invariance):** Sign the same gesture 1 foot from your webcam and 4 feet from your webcam—confirm the shoulder-normalized wrist coordinates stay within roughly `[-2.5, +2.5]` in both positions.
3. **Check 3 (Weak-Hardware Live FPS):** Print the average FPS of `extract_frame()` on your live webcam (i5 + 8 GB RAM). Target **≥ 20–30 FPS**. If it dips below 18 FPS, resize incoming webcam frames to `640 × 360` before feeding MediaPipe (MediaPipe operates internally on resized crops anyway, so downscaling speeds up CPU throughput dramatically with zero accuracy loss!).

---

### Step B4: Build Batch Extractor `src/02_extract_landmarks.py` & Open PR (3:00 – 3:45)
1. Pull Person A’s latest `main` so you have the real `configs/concept_map.json`:
```bash
git fetch origin
git merge origin/main
```
2. Write `src/02_extract_landmarks.py` so Person A can run **one command** on their i9-14th gen:
   - Reads `configs/concept_map.json` (keys: `concept_id`, `gloss`, `isl_folder`, `asl_folder`).
   - Loops over both languages (`isl` from `data/raw_isl/<isl_folder>/`, `asl` from `data/raw_asl/<asl_folder>/`) with a `tqdm` progress bar (or `ProcessPoolExecutor` with configurable `--workers 4` so Person A’s i9 flies through 2,000 videos in ~10 minutes!).
   - Calls `extract_clip(video_path, target_frames=30)` from `src/mediapipe_utils.py`.
   - **Quality Filter:** Skips and logs any corrupted video or clip where `valid_ratio < 0.50` (more than 50% of frames have zero hands detected).
   - Saves `.npy` files using consistent naming:
     - `data/processed_hands/{lang}/{concept_id}_{clip_stem}.npy`
     - `data/processed_full/{lang}/{concept_id}_{clip_stem}.npy`
   - **Automatic Canonical Pose Selection (For Your Phase 2 Pose Stitcher!):** For each `(lang, concept_id)`, pick the training clip with the **highest `valid_ratio` (≥ 0.95) and original frame count closest to the class median**, and save a copy to:
     - `data/canonical_poses/{lang}/{concept_id}.npy` (shape `(30, 255)`).
   - Prints a clean summary table at the end: total videos processed, skipped count, retention %, and confirms every `concept_id` has a canonical pose saved.
3. Test `02_extract_landmarks.py` with a `--dry_run_limit 2` flag on 2 tiny dummy videos to verify zero path bugs or crashes.
4. Commit and push your branch, then open a Pull Request to `main`:
```bash
git add src/mediapipe_utils.py src/02_extract_landmarks.py
git commit -m "feat: add MediaPipe 126D/255D normalized extractor and batch runner"
git push -u origin feat/mediapipe-extractor
```
*Ping Person A: "PR is up for `mediapipe_utils.py` + `02_extract_landmarks.py` — merge and run batch extraction on your i9!"*

---

### Step B5: Phase 1 Sync Point (3:45 – 4:15)
1. Person A merges your PR, runs `python src/02_extract_landmarks.py` across all ~1,500–2,000 raw videos on the i9-14th gen (~10–15 minutes), and uploads `processed_npy_bundle.zip` (`< 100 MB`) to Google Drive.
2. Download and unzip `processed_npy_bundle.zip` into your `data/` folder so you now have `data/canonical_poses/asl/` and `data/canonical_poses/isl/`.

**Phase 1 Complete!** In Phase 2, while Person A trains the 4 PyTorch Bi-LSTM models + ablations on the RTX 4070, you will immediately use `data/canonical_poses/` and `src/mediapipe_utils.py` to build the **cubic-spline pose stitcher (`05_pose_stitcher.py`)** and the **30+ FPS split-screen live webcam demo (`06_live_demo.py`)** right on your GTX 1650 laptop.

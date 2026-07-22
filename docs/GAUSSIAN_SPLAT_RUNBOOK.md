# 360 Video → Gaussian Splat — Findings & End‑to‑End Runbook

> **Purpose:** A self‑contained spec an automated tool/agent can follow to take a 360°
> walkthrough video and produce a **clean, single, whole‑scene Gaussian splat** — with the
> exact settings that were proven to work, and the exact mistakes that must be avoided.
> Compiled 2026‑07‑22 from a full audit of ~1,350 splat files and months of prior attempts.

---

## 0. TL;DR — the one‑paragraph answer

The pipeline was never broken at making splats — it made dozens. The failures came from **three
stacked problems**: (1) COLMAP was fed the **wrong focal length** and **did not share camera
intrinsics** across the perspective crops, so it **fragmented** a single walk into many
disconnected sub‑models; (2) training used **Brush defaults with no logging**, leaving floater
haze; (3) infrastructure friction (DGX transfer/VPN, Mac Metal instability, TCC permissions).
The **winning recipe** (produced the healthiest splat, "model23") = **one COLMAP model with a
single shared camera + correct focal + Brush trained with `growth-stop-iter 20000`, `ssim 0.4`,
`lpips 0.1`, 30k iters**, followed by a floater‑cleanup pass.

---

## 1. Root causes (verified from `Heart Film/_all_splats/manifest.json` + logs)

| # | Problem | Evidence | Fix |
|---|---------|----------|-----|
| 1 | **Wrong focal init** | "COLMAP focal length init 1440px vs true 503.5px — 186% mismatch for 100° FOV crops" | Initialize focal from crop geometry: `f_px = (crop_width/2) / tan(fov_h/2)`. For 1200px crop @100° FOV → **503.5px**. |
| 2 | **No shared intrinsics** | Floor 2 / HighBay‑OLD built **1 camera per image** (696 / 690 cameras) → degenerate geometry | Force **one shared camera** for all crops of the same lens (`--ImageReader.single_camera 1`, `camera_model OPENCV`). |
| 3 | **Fragmentation on 360** | One Feb‑26 video shattered into **55 disconnected sub‑models**; Floor 1 non‑rig run split into 8 | Sequential **+ loop‑closure + vocab‑tree** matching so the walk reconnects. |
| 4 | **yaw_offset conflict** | "yaw_offset=15° per‑frame rotation conflicts with fixed rig config" | If using a rig, keep yaw offset constant, or drop the rig and use per‑crop shared‑intrinsics. |
| 5 | **Nearest‑neighbor resample** | "Nearest‑neighbor resampling in equirect→rectilinear (no bilinear)" | Use **bilinear** interpolation in the equirect→perspective remap. |
| 6 | **Brush defaults + no logs** | "Brush launched with zero training parameters"; "all brush logs are 0 bytes" | Use the tuned flags in §3 and capture stdout to a real log. |
| 7 | **Mac/Metal instability** | Brush `burn-fusion` panics ("Ordering is bigger than operations", "index out of bounds"); OOM `Killed: 9` on tuned/large runs | Prefer training on **CUDA (DGX Spark)**; on Mac cap model size and expect crashes on >~1M‑point inputs. |

---

## 2. What actually reconstructed (objective COLMAP registration)

| Area (project) | Best variant | Registered / Input | Camera model | Verdict |
|---|---|---|---|---|
| **Floor 1.1** (`Floor1.1_project/sparse/0`) | rig | **2104 / 2104 = 100%** | OPENCV | ✅ SOLID — single connected model (the target quality) |
| **Floor 1** (`1stfloor_project`, v7 masked) | rig | 2336 / 2456 = 95% | OPENCV | ✅ SOLID |
| **HighBay‑2D** (`HighBay_2d_project/sparse/1`) | **2D monocular, single shared cam** | 280 / 303 = 92% | OPENCV | ✅ SOLID — proves shared‑intrinsics fix |
| Floor 2 | no‑rig | 696 / 1072 = 65% | 696 cameras(!) | ⚠️ degenerate intrinsics |
| Gallery | COLMAP | 216 / 374 = 58% | — | ⚠️ partial |
| Floor 3 | rig | 672 / 1864 = 36% | OPENCV | ❌ fragmented (3 stitched pieces) |

**Golden case:** `Floor1.1_project` is the *one* capture that reached **100% in a single model** — it
did not fragment. It was only ever trained to a 5k checkpoint (`sparse/0_exports/export_05000.ply`),
so it is the best candidate for a proper retrain.

---

## 3. The winning training recipe (produced "model23", the healthiest splat)

Source: `train_all_models.sh` (v2 tuned). model23 = sub‑model #23 of a fragmented run, trained on a
**coherent single‑shared‑camera** COLMAP model (1 camera, SIMPLE_RADIAL, 1200×1200, 2288 images, 88.6k pts).

```bash
export WGPU_BACKEND=metal   # on Mac; on the Spark use CUDA/Vulkan backend
brush \
  --total-train-iters 30000 \
  --export-every 5000 \
  --ssim-weight 0.4 \          # structural loss up = sharper edges
  --lpips-loss-weight 0.1 \    # perceptual loss = better fine texture
  --growth-stop-iter 20000 \   # STOP spawning gaussians at 20k, refine last 10k = fewer floaters
  --export-path "$OUT" \
  --export-name "model_export_{iter}.ply" \
  "$SPARSE_MODEL_DIR"          # a COLMAP model dir with a {dir}/images symlink
```

`--growth-stop-iter 20000` is the key lever the default runs lacked. Training time ≈ 45 min per
model on the Mac Studio for ~1M‑point inputs.

---

## 4. End‑to‑end pipeline spec (beginning → clean whole‑scene splat)

### Step 1 — Extract frames
- ffmpeg from the source 360 video. Target **~1 fps** for normal walking pace (every ~30 frames @30fps).
- Keep **highest resolution** (8K equirect if available). Low ISO.

### Step 2 — Quality gates
- Sharpness filter (drop blurry), pHash dedup (drop near‑duplicates).
- **Operator/monopod mask** (YOLOv8 person + nadir circle). Mask convention for COLMAP: **white = keep**.

### Step 3 — Equirect → perspective crops
- Render **6–8 perspective crops** per equirect frame covering the sphere.
- **FOV ≈ 90–100°**, **crop 1200–1920px** (1200 for standard, 1920 for 8K source).
- **Use BILINEAR interpolation** (not nearest‑neighbor).
- Treat the crops of one frame as a **rig** (COLMAP `panorama_sfm.py` model), OR flatten to a
  single shared camera (simpler, and what worked for HighBay‑2D).

### Step 4 — COLMAP SfM (the part that must NOT fragment)
Critical settings:
- `--ImageReader.camera_model OPENCV`
- `--ImageReader.single_camera 1`  ← **one shared camera** (or one per rig slot, never one per image)
- Initialize focal correctly: `f_px = (crop_width/2)/tan(fov_h/2)` (e.g. 1200px @100° → 503.5).
- Matching: **sequential + vocab‑tree + loop detection** (`--SequentialMatching.loop_detection 1`,
  provide a vocab tree). This is what lets the end of the walk reconnect to the start.
- Mapper: allow it to keep one growing model; inspect `model_analyzer` output — **target ≥90%
  registered in ONE model**. If it splits into many sub‑models, matching/intrinsics are still wrong.
- Output to a **new dated folder**, e.g. `~/…/floor1_colmap_YYYY-MM-DD/`.

### Step 5 — Train (Brush, tuned)
- Use the §3 flags. Capture stdout to a real log (the prior runs logged 0 bytes).
- Prefer the **DGX Spark (CUDA)** for large/tuned runs — Mac Metal `burn-fusion` crashes on big inputs.

### Step 6 — Cleanup (floater removal → final `.ply`)
Proven cleanup (removes ~50% junk, keeps a valid full‑SH splat). Techniques:
1. Drop low opacity: `sigmoid(opacity) > 0.10`
2. Drop oversized "bokeh" gaussians: remove top ~1% by `max(exp(scale))`
3. Crop bounding‑box floater shell: keep within `[p1 − 0.1·range, p99 + 0.1·range]`
4. **Statistical Outlier Removal**: KD‑tree, drop points whose mean‑distance to 8 neighbors
   `> mean + 2·std`
- Write a standard `binary_little_endian` PLY preserving all properties
  (`x y z nx ny nz f_dc_* f_rest_* opacity scale_* rot_*`).

---

## 5. Known failure signatures (quick triage)

- **Many `sparse/0,1,2,…` sub‑models** → fragmentation → fix matching/intrinsics (Step 4).
- **`cameras.bin` count ≈ image count** → "one camera per image" → set `single_camera 1`.
- **Splat renders as a fog cloud** → floaters → run Step 6 cleanup and/or add `growth-stop-iter`.
- **Splat only looks right from *inside*** → it's an interior capture; view from within the walk path.
- **Brush panic `burn-fusion … Ordering/index out of bounds` or `Killed: 9`** → Metal instability/OOM
  → train on CUDA / reduce input size.
- **PLY mostly NaN / giant symmetric bbox** → diverged/corrupt → discard, retrain.

---

## 6. Data map (where the good stuff lives)

- **Organized index (aliases, originals untouched):** `~/Desktop/GS_Organized/`
  - `by_success/HEALTHY/` (49), `FLOATY/` (61), `FOGGY/` (12), `BROKEN/` (1)
  - `by_date_and_success/<month>/<day>/<success>/`
  - `catalog_classified.csv` — every file with date, quality, size, opacity, path
- **Best existing splats:** `Heart Film/_all_splats/floor1_MAIN_L-shape_87pct.ply`,
  `floor3_MAIN_rig_672imgs.ply`; `New Folder With Items/model23_export_30000.ply`.
- **Cleaned outputs (this session):** `~/Desktop/cleaned_splats/` (9 fragments) and
  `~/Desktop/cleaned_splats/floor_one/` (pieces 18, 23, 29).
- **Golden re‑train source:** `Documents/Heart Film/Floor1.1_project/` (100% single model).

---

## 7. The immediate next job — floor‑one re‑run

Feb‑26 video (`VID_20260226_143610_00_006`) spanned **multiple floors**; its fragments split across
floors. **Floor one = fragments 18 + 23 + 29.** Two viable paths:

- **A (preferred):** retrain `Floor1.1_project` (already 100% single model) with the §3 flags →
  cleanest whole floor, no new SfM.
- **B:** extract the registered image list from sub‑models 18/23/29, re‑run **Step 4** on that
  combined set as ONE shared‑camera model with loop closure → then §5 + §6.

Run on the **DGX Spark** when reachable (Mac COLMAP is slow / Brush Metal is crash‑prone).

---

## 8. Environment notes

- **Mac:** COLMAP CPU‑only SIFT (Metal GPU SIFT crashes); vocab‑tree matching can take 7+ hrs on
  ~6k images. Brush uses `WGPU_BACKEND=metal` and is crash‑prone on large/tuned runs.
- **DGX Spark:** aarch64 + Blackwell (sm_121) + CUDA — prebuilt GS wheels don't exist; build from
  source / PyTorch nightly. Networking: **GlobalProtect only (no Tailscale)**; Spark sleeps and
  drops off VPN; DGX↔DGX transfer has failed at the link layer — verify reachability before jobs.
- **TCC permissions** can block ffmpeg / neural‑SfM (hloc) on the Mac.

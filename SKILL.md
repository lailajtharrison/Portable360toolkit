---
name: portable-360-toolkit
description: Process 360 video footage into Gaussian splats via a 5-step pipeline (extract frames, quality gates, split 360, COLMAP SfM, splat training). Use when user says "process 360 video", "360 to splat", "gaussian splat from 360", "run the 360 pipeline", "split 360 footage", or "COLMAP 360". Requires macOS with Python 3, numpy, Pillow. Optional deps - ffmpeg, COLMAP, Brush/OpenSplat, ultralytics.
license: MIT
metadata:
  author: lailajtharrison
  version: "2.0"
---

# Portable 360 Toolkit

Single-file macOS-native tool that processes 360 video into Gaussian splats through a browser GUI.

## Quick Start

```bash
# Install required deps
pip3 install numpy pillow

# Install optional deps for full pipeline
brew install ffmpeg colmap
pip3 install ultralytics  # for YOLOv8 operator masking

# Launch the toolkit
python3 portable360toolkit.py
# Opens http://127.0.0.1:8360 in your browser
```

## Instructions

### Step 1: Launch the Server

Run `python3 portable360toolkit.py` from the skill directory. It starts an HTTP server on port 8360 and opens the browser automatically. The server uses `ThreadingMixIn` for concurrent request handling during long operations.

If port 8360 is busy:
```bash
lsof -i :8360  # find the process
kill <PID>      # kill it
python3 portable360toolkit.py  # restart
```

### Step 2: The 5-Step Pipeline

The browser GUI walks through 5 steps sequentially:

**Step 1 - Extract Frames:**
- User selects a 360 video file via native macOS file picker
- Creates project workspace: `{video_name}_project/` next to the video
- ffprobe shows video metadata (resolution, duration, fps, codec)
- ffmpeg extracts frames to `frames_raw/` at specified fps (default: 1fps for walking pace)
- Budget calculator shows: frames x splits = total images

**Step 2 - Quality Gates:**
- **Sharpness filtering:** PIL edge-variance scoring, percentile threshold (default top 70%), copies passing frames to `frames/`
- **Deduplication:** Average hash (8x8 grayscale), consecutive-only Hamming distance comparison (default threshold 5), removes near-duplicates
- **Operator masking:** YOLOv8n person detection + nadir circle mask, outputs to `masks_equirect/`. Falls back to nadir-only if ultralytics not installed

**Step 3 - Split 360 Images:**
- Equirectangular-to-rectilinear projection using numpy vectorized math
- Configurable: num_splits (default 8), resolution (1200px), FOV (100 deg)
- Yaw offset (default 15 deg) staggers crop boundaries across frames for better feature matching
- Optional pitch rings (+-30 deg) for ceiling/floor coverage (doubles crop count)
- Mask propagation: splits corresponding equirectangular masks through same projection
- Outputs perspective crops to `images/`, per-crop masks to `masks/`
- Writes `rig_config.json` in COLMAP-native format
- Resume support: skips already-processed frames

**Step 4 - COLMAP SfM:**
- Requires `colmap` on PATH (`brew install colmap`)
- Quality presets: Fast (sequential matching) / Standard / High (exhaustive)
- Inverts masks for COLMAP convention (our white=masked -> COLMAP white=keep)
- Sequential matching overlap = num_splits + 4 to connect cross-frame features
- Resume support: detects last completed stage via manifest.json
- Outputs sparse reconstruction to `sparse/`

**Step 5 - Train Gaussian Splat:**
- Detects Brush, OpenSplat, or custom tool via PATH
- Selects largest sub-model if COLMAP produced multiple
- Creates `images` symlink in sparse dir for Brush compatibility
- Launches with `--with-viewer` flag for GUI

### Step 3: Common Issues and Solutions

**COLMAP produces many sub-models (fragmented reconstruction):**
- Normal for large multi-floor captures without loop closure
- Sequential matching connects nearby frames but can't bridge floors
- Solutions: use exhaustive matching (slower), or run model_merger post-hoc

**COLMAP mask issues (few features extracted, tiny database):**
- Masks must be inverted for COLMAP (white=keep, black=ignore)
- The toolkit handles inversion automatically into `masks_colmap/`
- Mask filenames must match: `{image_name}.png` (e.g., `image_0001_split00.jpg.png`)

**Brush "Not Responding" during training:**
- Normal behavior - training thread runs at 100% CPU, GUI thread starves
- Check `ps aux | grep brush` to confirm CPU usage
- Brush writes checkpoint .ply files every 5000 iterations to `sparse/0_exports/`
- Later iterations are significantly slower as gaussian count grows
- 30,000 iterations on 600+ images can take 2-3+ hours on CPU

**Server blocked during long operations:**
- The server uses ThreadingMixIn so the GUI remains responsive
- If it freezes, check that portable360toolkit.py was not modified to remove ThreadingMixIn

**Sequential matcher finds zero matches:**
- Overlap parameter must span at least num_splits to connect adjacent frames
- Default: `num_splits + 4` (e.g., 12 for 8 splits)

### Step 4: Project Directory Structure

After a full pipeline run:
```
{video_name}_project/
  frames_raw/       -- all extracted frames
  frames/           -- filtered frames (post-sharpness, post-dedup)
  masks_equirect/   -- equirectangular masks
  images/           -- perspective crops (COLMAP input)
  masks/            -- per-crop masks
  masks_colmap/     -- inverted masks for COLMAP
  sparse/           -- COLMAP output (may contain sub-models 0/, 1/, ...)
  sparse/0_exports/ -- Brush checkpoint .ply files
  database.db       -- COLMAP feature database
  rig_config.json   -- camera rig definition
  manifest.json     -- image hash for resume validation
```

### Step 5: Viewing Results

Gaussian splat .ply files can be viewed at supersplat.io (drag and drop).

Export checkpoints (export_05000.ply, export_10000.ply, etc.) are usable intermediate results. Higher iteration counts produce more refined splats, but 15,000+ iterations is often sufficient for evaluation.

## Dependencies

| Dependency | Required | Install | Purpose |
|-----------|----------|---------|---------|
| Python 3 | Yes | Pre-installed on macOS | Runtime |
| numpy | Yes | `pip3 install numpy` | Equirect-to-rectilinear math |
| Pillow | Yes | `pip3 install pillow` | Image I/O, sharpness scoring |
| ffmpeg | Recommended | `brew install ffmpeg` | Frame extraction + video probe |
| COLMAP | For SfM | `brew install colmap` | Structure-from-Motion |
| ultralytics | Optional | `pip3 install ultralytics` | YOLOv8 operator masking |
| Brush | For splats | Build from source (Rust) | Gaussian splat training |

## Performance Notes

- Take your time with COLMAP — it's the longest step (hours for large datasets)
- A Mac Studio with M2/M4 Ultra will be significantly faster than a MacBook
- For large captures (1000+ frames), use Fast quality preset first to validate the pipeline
- Monitor Brush training via `ps aux | grep brush` and check for .ply exports
- The 15000-iteration checkpoint is often good enough to evaluate reconstruction quality

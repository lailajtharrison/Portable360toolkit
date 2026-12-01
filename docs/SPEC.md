# Portable 360 Toolkit: specification

**Status:** v1.0, 2026-10-12. First written spec, reverse-engineered from the code as it stands.
**Owner:** Laila Harrison (KSU Office of Research). **Reviewer:** unassigned.
**Source of requirements:** `portable360toolkit.py`, `scripts/colmap_360_dgx.sh`, `SKILL.md`, `docs/GAUSSIAN_SPLAT_RUNBOOK.md`, and the previous README.

This document is the contract for the code. Every change starts here: update the spec, then the code, then the tests, in one pull request. Each requirement has an ID and says how it is verified. **Auto** means a test checks it on every pull request. **Manual** means a reviewer checks it by hand before approving. **None** means nothing checks it today.

## 1. Purpose

A person with a consumer 360 camera walks through a space and records a video. This tool turns that video into a Gaussian splat on a Mac, with no rig, no cloud service, and no photogrammetry expertise. The user opens a browser page, picks the video, and presses one button per step. Done means a `.ply` splat file that opens in SuperSplat and shows the whole walk as one connected scene.

## 2. Scope

**In scope:** Frame extraction with ffmpeg. Sharpness filtering, deduplication, and operator masking. Equirectangular to perspective splitting with mask propagation and rig metadata. COLMAP Structure from Motion, or SfM, with three quality presets and resume. Launching a Gaussian splat trainer on the COLMAP output. Installing Brush from source. A legacy flat sequence export for Postshot and Meshroom. A standalone Bash runner for the COLMAP step on a CUDA machine.

**Out of scope:** Running on Linux or Windows. The file pickers are macOS only. Running COLMAP through `pycolmap`. The code detects it but returns "not yet implemented". Splitting with AliceVision in Docker. The code for it exists but is never called. Per-floor SfM. The GUI lets the user mark floor boundaries but never sends them to the server. Floater cleanup after training. The runbook describes it, the tool does not do it. Multi-user or remote use. The server binds to localhost and has no authentication. Transferring files to the DGX.

## 3. Requirements

### Server and GUI (S)

| ID | Requirement | Verify |
|---|---|---|
| S1 | `python3 portable360toolkit.py` starts an HTTP server on 127.0.0.1 port 8360 and opens that URL in the default browser. | Manual: run it and watch the browser open. |
| S2 | The server handles requests on separate threads so the page stays responsive during a long step. | Manual: start Step 4, then confirm `/api/progress` still answers. |
| S3 | `GET /` returns the embedded single-page GUI with five step cards and a collapsible capture guide. | Manual: load the page. |
| S4 | Every `POST /api/...` route accepts a JSON body and returns a JSON object. Unknown routes return `{"error": "Unknown endpoint"}`. | Manual: curl an unknown route. |
| S5 | The server stops cleanly on SIGINT or SIGTERM. | Manual: press Ctrl+C. |
| S6 | Importing the file requires only the standard library, `numpy`, and `Pillow`. All other tools are discovered at run time and reported as errors when missing. | Manual: run in a fresh venv with only those two packages. |

### Ingest (I)

| ID | Requirement | Verify |
|---|---|---|
| I1 | `/api/pick-file` opens a native Finder dialog filtered to movie types and returns the chosen path. | Manual: click the Step 1 drop zone. |
| I2 | Picking a video creates `{video_stem}_project/` next to the video with `frames_raw/`, `frames/`, `masks_equirect/`, `images/`, `masks/`, and `sparse/`. | Manual: inspect the folder after picking. |
| I3 | `/api/probe-video` runs ffprobe and returns width, height, duration, fps, codec, and file size in MB. A missing ffprobe returns an install hint. | Manual: pick a video and read the info bar. |
| I4 | `/api/extract-frames` runs `ffmpeg -vf fps=N -qscale:v 1` and writes `frames_raw/image_%04d.jpg`. Default N is 1. The call times out after 10 minutes. | Manual: extract and count files. |
| I5 | The GUI shows a frame budget. Frames times splits is green up to 3,000 crops, yellow up to 5,000, red above. Pitch rings multiply the shown budget by 2. | Manual: change fps and splits and watch the color. |

### Quality gates (Q)

| ID | Requirement | Verify |
|---|---|---|
| Q1 | `/api/filter-sharpness` scores each frame in `frames_raw/` by the variance of a grayscale `FIND_EDGES` filter. | None. |
| Q2 | Sharpness keeps the top N percent. Default N is 70. The cutoff is the percentile at 100 minus N across all scores. Frames at or above the cutoff are copied to `frames/`. N of 100 keeps every frame. | None. |
| Q3 | The sharpness response reports total, kept, removed, median, min, max, and cutoff scores. | Manual: read the Step 2 status line. |
| Q4 | `/api/deduplicate` computes an 8 by 8 grayscale average hash for each file in `frames/` and compares each frame only to the previous one. | None. |
| Q5 | A frame is deleted from `frames/` when its Hamming distance to the previous frame is below the threshold. Default threshold is 5. | None. |
| Q6 | `/api/generate-masks` writes one `masks_equirect/{stem}.png` per frame in `frames/`. Pixel 255 means masked, 0 means keep. | None. |
| Q7 | The mask includes YOLOv8n person boxes when `ultralytics` is importable, plus a circle at the bottom center of the frame. The circle radius is N percent of image height. Default N is 8. | Manual: open a mask and look for the circle. |
| Q8 | Without `ultralytics` the method falls back to `nadir-only` and the response says so. The GUI shows an install tip. | Manual: run without ultralytics. |
| Q9 | `/api/generate-masks` accepts an `import_path`. When given, every image in that folder is copied into `masks_equirect/` and no masks are generated. The GUI does not expose this. | None. |
| Q10 | After the gates run, the GUI loads up to 12 evenly spaced thumbnails from `frames/` through `GET /api/thumbnail`. | Manual: check the thumbnail strip. |

### Split (P)

| ID | Requirement | Verify |
|---|---|---|
| P1 | `/api/split-360` converts every image in the input folder whose name does not contain `_split` into perspective crops named `{stem}_split{NN}.jpg` at JPEG quality 95. | Manual: count outputs. |
| P2 | A folder that holds only already-split images is rejected with a message telling the user to select the original frames folder. | Manual: point Step 3 at `images/`. |
| P3 | Defaults are 8 splits, 1200 pixel square crops, 100 degree horizontal field of view, 15 degree yaw offset, pitch rings off. | Manual: check the Step 3 inputs. |
| P4 | The projection builds a ray per output pixel, rotates by pitch then yaw, converts to longitude and latitude, and samples the source with nearest-neighbor lookup. Longitude wraps. | None. |
| P5 | Crop k of frame i is rendered at yaw `(360 / splits) * k + (yaw_offset * i) mod 360`. | None. |
| P6 | With pitch rings on, each frame is rendered at pitch minus 30, 0, and plus 30 degrees. Split indices run through all pitches in order. | None. |
| P7 | When `masks_equirect/{stem}.png` exists, the mask is projected with the same yaw, pitch, FOV, and size and written to `masks/{stem}_split{NN}.png`. | Manual: compare a crop and its mask. |
| P8 | A crop whose output file already exists is skipped and counted as resumed. The mask crop is not regenerated for skipped crops. | Manual: rerun Step 3 and read the resumed count. |
| P9 | When a project dir is given, outputs go to `{project}/images/` and `rig_config.json` is written with `num_splits`, `pitch_rings`, `fov_deg`, `yaw_offset_deg`, and a `cameras` list with one entry per split index. | Manual: open `rig_config.json`. |
| P10 | Without a project dir, outputs go to a sibling folder named `{prefix}_{splits}splits_{fov}FOV`. No masks or rig config are written. | None. |
| P11 | During the split, `/api/progress` reports step, current, total, message, and done. | Manual: watch the Step 3 progress bar. |

### Legacy flat export (L)

| ID | Requirement | Verify |
|---|---|---|
| L1 | `/api/combine-frames` groups files matching `{base}_split{NN}.{ext}` by base name, sorts each group by split index, and copies them in that order to `{folder}_sequence/frame_{NNNNNN}.jpg` starting at 1. | None. |
| L2 | When no split files are found, the handler looks for a `rig/` subfolder layout and interleaves the i-th file of every subfolder in turn. | None. |
| L3 | A folder with neither layout returns an error that names the split output folder. | Manual: point it at an empty folder. |

### COLMAP (C)

| ID | Requirement | Verify |
|---|---|---|
| C1 | `/api/run-colmap` requires `{project}/images/` and a `colmap` binary on PATH. A missing binary returns an install hint. | Manual: rename colmap and try. |
| C2 | The handler writes an MD5 hash of the sorted image filenames to `manifest.json` with `last_stage`. A rerun with a different hash is refused with instructions to delete `database.db` and `sparse/`. | Manual: add an image and rerun. |
| C3 | A rerun with a matching hash resumes at the stage after `last_stage`. Stages are extraction, matching, mapping. | Manual: kill COLMAP mid-match and rerun. |
| C4 | Sequential overlap is `num_splits + 8`, reading `num_splits` from `rig_config.json` and defaulting to 8. | None. |
| C5 | The `fast` preset uses sequential matching, `--ImageReader.single_camera 1`, and `--SiftExtraction.max_image_size 1000`. | None. |
| C6 | The `standard` preset uses sequential matching with `loop_detection 1`, `loop_detection_period 8`, `loop_detection_num_images 30`, and the vocabulary tree from C8. It does not set `single_camera`. | None. |
| C7 | The `high` preset uses exhaustive matching and `--SiftExtraction.max_image_size 4000`. | None. |
| C8 | The FAISS vocabulary tree is downloaded once from the COLMAP 3.11.1 release into `~/.colmap/`, verified by SHA-256 on every use, and redownloaded on mismatch. If the download fails, the standard preset falls back to sequential matching without loop detection and logs a warning. | Manual: delete the cached file and run Standard. |
| C9 | When `masks/` is non-empty, each mask is inverted and saved as `masks_colmap/{stem}.jpg.png`, then passed with `--ImageReader.mask_path`. Existing inverted masks are reused. | Manual: open a file in `masks_colmap/`. |
| C10 | The three COLMAP commands run in order with timeouts of 2 hours for extraction and 4 hours each for matching and mapping. Each command is printed to stdout before it runs. A non-zero exit returns the last 300 characters of stderr. | Manual: read the terminal. |
| C11 | Sparse models are written to `{project}/sparse/`. The success message names the preset and says whether it resumed and whether masks were applied. | Manual: read the Step 4 status line. |

### Train (T)

| ID | Requirement | Verify |
|---|---|---|
| T1 | `/api/launch-splat` uses `sparse_dir` directly when it holds `cameras.bin`. Otherwise it picks the sub-model folder with the largest total file size. | None. |
| T2 | The handler creates a symlink `{model}/images` to `{project}/images` when it does not already exist. | Manual: `ls -la` the model folder. |
| T3 | Trainers are looked up on PATH in the order `brush_cli`, `brush`, `opensplat`, `gsplat`. A custom path from the GUI is used only if the file exists. The first match wins. | None. |
| T4 | `brush_cli` is launched as `brush_cli --colmap-path {model}`. `brush` is launched as `brush --with-viewer {model}`. All others receive `{model}` as their only argument. No training hyperparameters are passed. | None. |
| T5 | On macOS the launched process receives `WGPU_BACKEND=metal`. | None. |
| T6 | The trainer runs detached. The response reports the tool name and tells the user to open the `.ply` in SuperSplat. | Manual: confirm the page returns while training runs. |
| T7 | When no trainer is found, the response error contains "No Gaussian splat tools" and the GUI reveals an Install Brush button. | Manual: hide brush from PATH and press Launch. |
| T8 | `/api/install-brush` installs Rust through rustup when `cargo` is missing, clones `ArthurBrussee/brush` into `~/brush` when absent, runs `cargo install --path crates/brush-cli`, and verifies a `brush` binary exists on PATH or in `~/.cargo/bin`. Timeouts are 5 minutes for rustup and 15 minutes for the build. | Manual: run on a machine without Brush. |

### DGX runner (D)

| ID | Requirement | Verify |
|---|---|---|
| D1 | `scripts/colmap_360_dgx.sh IMAGE_DIR OUTPUT_DIR [MASK_DIR] [VOCAB_TREE]` exits non-zero when either required argument is missing. | Manual: run with no arguments. |
| D2 | Focal length is computed as `(CROP_W / 2) / tan(FOV_DEG / 2)` and passed as `fx`, `fy` with the principal point at the crop center and zero distortion. With the defaults this is about 503.5 pixels. | None. |
| D3 | Feature extraction uses the OPENCV camera model, `single_camera 1`, GPU SIFT, affine shape estimation, and domain size pooling. `MASK_DIR` is passed through unchanged. | None. |
| D4 | With a vocabulary tree, matching is sequential with overlap 10 and loop detection on. Without one, the script warns that loop closure is off and runs plain sequential matching. | Manual: run both ways and read the output. |
| D5 | After mapping, the script prints the input image count, the number of models, and `model_analyzer` lines for each model, then the tuned Brush command from the runbook. | Manual: read the result block. |

### Privacy and data (V)

| ID | Requirement | Verify |
|---|---|---|
| V1 | All processing happens on the local machine. The only outbound requests are the vocabulary tree download, the rustup installer, and the Brush git clone, and each happens only when the user triggers the step that needs it. | Manual: review the code for network calls. |
| V2 | The server listens on 127.0.0.1 only and never on a public interface. | Manual: `lsof -i :8360`. |
| V3 | `GET /api/thumbnail` reads any readable file path passed to it and returns a JPEG. It is not restricted to the project folder. | None. |
| V4 | No credentials, tokens, or user identifiers are stored or sent. | Manual: review the code. |
| V5 | Project folders match `*_project/` and are ignored by git. | Manual: check `.gitignore`. |

## 4. Interfaces

### Command line

| Command | What it does |
|---|---|
| `python3 portable360toolkit.py` | Starts the server and opens the GUI. No flags. |
| `scripts/colmap_360_dgx.sh IMAGE_DIR OUTPUT_DIR [MASK_DIR] [VOCAB_TREE]` | Runs COLMAP on a CUDA machine. Edit `CROP_W`, `CROP_H`, `FOV_DEG` in the script to match the crops. |

### HTTP routes

All routes are served on `http://127.0.0.1:8360`. POST bodies are JSON. Responses are JSON with `success` true or false, except where noted.

| Method | Route | Request fields | Response fields |
|---|---|---|---|
| GET | `/` | none | HTML page |
| GET | `/api/thumbnail?path=&size=` | file path, pixel size default 200 | JPEG bytes, or 404 |
| POST | `/api/pick-file` | none | `path`, `project_dir` |
| POST | `/api/pick-folder` | `prompt` | `path` |
| POST | `/api/probe-video` | `path` | `width`, `height`, `duration`, `fps`, `codec`, `file_size_mb` |
| POST | `/api/extract-frames` | `path`, `fps` | `output_folder`, `project_dir`, `frame_count` |
| POST | `/api/filter-sharpness` | `project_dir`, `threshold` | `total`, `kept`, `removed`, `median_score`, `min_score`, `max_score`, `cutoff` |
| POST | `/api/deduplicate` | `project_dir`, `threshold` | `removed`, `remaining` |
| POST | `/api/generate-masks` | `project_dir`, `nadir_radius`, `import_path` | `method`, `mask_count`, `yolo_available` |
| POST | `/api/split-360` | `path`, `splits`, `resolution`, `fov`, `yaw_offset`, `pitch_rings`, `project_dir` | `output_folder`, `images_processed`, `total_outputs`, `resumed`, `engine` |
| POST | `/api/combine-frames` | `path` | `output_folder`, `total_frames` |
| POST | `/api/list-frames` | `path` | `frames`, `count` |
| POST | `/api/run-colmap` | `project_dir`, `quality` | `sparse_dir`, `message` |
| POST | `/api/launch-splat` | `project_dir`, `sparse_dir`, `custom_tool` | `tool`, `message`, `available_tools` |
| POST | `/api/install-brush` | none | `message` |
| POST | `/api/open-folder` | `path` | `success` |
| POST | `/api/progress` | none | `step`, `current`, `total`, `message`, `done` |

### GUI settings

| Step | Setting | Default | Range |
|---|---|---|---|
| 1 | Frames per second | 1 | 1 to 30 |
| 2 | Sharpness, keep top percent | 70 | 10 to 100 |
| 2 | Dedup distance | 5 | 1 to 20 |
| 2 | Nadir radius percent | 8 | 1 to 25 |
| 3 | Splits | 8 | 2 to 24 |
| 3 | Resolution | 1200 | 100 and up |
| 3 | FOV degrees | 100 | 30 to 180 |
| 3 | Yaw offset degrees | 15 | 0 to 45 |
| 3 | Pitch rings | off | on or off |
| 4 | COLMAP quality | standard | fast, standard, high |
| 5 | Custom tool path | empty | any file path |

### Files written

| Path | Written by | Format |
|---|---|---|
| `{project}/frames_raw/image_NNNN.jpg` | Step 1 | JPEG, equirectangular |
| `{project}/frames/` | Step 2 | Copies of frames that passed both gates |
| `{project}/masks_equirect/{stem}.png` | Step 2 | 8-bit grayscale, 255 = masked |
| `{project}/images/{stem}_splitNN.jpg` | Step 3 | JPEG perspective crop |
| `{project}/masks/{stem}_splitNN.png` | Step 3 | 8-bit grayscale, 255 = masked |
| `{project}/rig_config.json` | Step 3 | JSON, see P9 |
| `{project}/masks_colmap/{stem}.jpg.png` | Step 4 | 8-bit grayscale, 255 = keep |
| `{project}/database.db` | Step 4 | COLMAP SQLite database |
| `{project}/manifest.json` | Step 4 | JSON with `image_hash` and `last_stage` |
| `{project}/sparse/N/` | Step 4 | COLMAP binary model |
| `{project}/sparse/N/images` | Step 5 | Symlink to `{project}/images` |
| `{folder}_sequence/frame_NNNNNN.jpg` | Legacy export | JPEG |
| `~/.colmap/vocab_tree_faiss_flickr100K_words256K.bin` | Step 4 standard | COLMAP FAISS vocabulary tree |
| `~/brush/` | Install Brush | Git clone |

### Environment

| Variable | Read or set | Notes |
|---|---|---|
| `PATH` | read | Tool discovery. See S6. |
| `WGPU_BACKEND` | set | `metal` on macOS for the launched trainer. |

## 5. Open decisions

1. **Pitch rings count.** The GUI says pitch rings double the crop count and the budget bar multiplies by 2. The code renders three pitches, minus 30, 0, and plus 30, so the real multiplier is 3. One of them should change.
2. **Floor markers go nowhere.** The thumbnail strip lets the user mark floor boundaries and says per-floor SfM is available in the COLMAP step. `runColmap()` never sends the markers. Either wire them through or remove the UI.
3. **Focal length and shared camera in the GUI.** The runbook names a wrong focal init and one camera per image as the top two causes of fragmentation. The DGX script fixes both. The GUI COLMAP step sets `single_camera` only in the fast preset and never sets `camera_model` or `camera_params`. Decide whether to port the DGX fixes into `handle_run_colmap`.
4. **Nearest-neighbor resampling.** The runbook lists this as root cause 5 and asks for bilinear. `equirect_to_rectilinear()` still uses integer lookup.
5. **Yaw offset versus rig.** The runbook says a per-frame yaw offset conflicts with a fixed rig config. The tool writes `rig_config.json` with fixed yaws and also applies the per-frame offset. The rig config is not passed to COLMAP today, so nothing breaks, but the two are inconsistent.
6. **Untuned training.** Step 5 launches Brush with only `--with-viewer`. The runbook's recipe is 30k iterations, export every 5k, SSIM weight 0.4, LPIPS weight 0.1, growth stop at 20k. The DGX script prints that command but the GUI does not use it.
7. **Dead code.** `split_360_docker()`, `split_360_image()`, `find_docker()`, `HAS_ALICE_DOCKER`, and `ALICE_DOCKER_IMAGE` are never called from any handler. The module docstring still says Docker is used when available. Remove or revive.
8. **pycolmap path.** The handler detects `pycolmap` and then returns "pycolmap CLI wrapper not yet implemented".
9. **Vocabulary tree format mismatch.** The GUI downloads the FAISS tree required by COLMAP 3.13 and newer. The DGX script warning points to the older `demuc.de` tree. Which COLMAP version runs on the DGX is unknown.
10. **Overlap mismatch across docs.** `SKILL.md` says sequential overlap is `num_splits + 4`. The code uses `num_splits + 8`. The DGX script uses a fixed 10.
11. **Thumbnail route reads any path.** `GET /api/thumbnail` is unrestricted. Fine for a localhost tool, but worth a path check if the bind address ever changes.
12. **License file.** Resolved: MIT, see `LICENSE` at the repo root.
13. **IP disclosure is stale.** It describes a 980-line three-step tool with Docker fallback. The current file is 2,177 lines and five steps. Decide whether to update it or mark it historical.
14. **No tests.** Every requirement above is Manual or None.

## 6. How changes ship

1. Open a branch. If behavior changes, update this spec first, in the same branch.
2. Open a pull request into `main`.
3. No CI today. Run the quick-start commands by hand before asking for review. At minimum, start the server, extract frames from a short clip, and run Steps 2 and 3.
4. One approving review before merge.

## 7. Review log

None yet.

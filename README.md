# Portable 360 Toolkit

A single-file macOS tool that turns a 360 walkthrough video into a Gaussian splat through a browser-based graphical user interface, or GUI. It is for anyone with a consumer 360 camera and a Mac who wants a 3D capture without a camera rig or a GPU cluster.

**Status:** Active, as of 2026-10-12. The GUI pipeline runs end to end on a Mac, and a companion script moves the COLMAP step to a CUDA machine for large captures.
**Owner:** Laila Harrison, KSU Office of Research.

## What it does

The pipeline has five steps. Each step is a card in the browser, and each card calls one or more local HTTP endpoints.

| Step | Name | What happens |
|---|---|---|
| 1 | Extract Frames | ffprobe reads the video metadata. ffmpeg writes one JPEG per frame at a chosen rate, default 1 fps. |
| 2 | Quality Gates | Blurry frames are dropped, near-duplicate frames are dropped, and an operator mask is drawn for each surviving frame. |
| 3 | Split 360 Images | Each equirectangular frame becomes 8 perspective crops. Masks are split the same way. A rig config is written. |
| 4 | COLMAP SfM | COLMAP runs Structure from Motion, or SfM, on the crops with one of three quality presets. The run can resume. |
| 5 | Train Gaussian Splat | The tool finds Brush, OpenSplat, or gsplat on PATH and launches training on the largest COLMAP model. |

Everything runs locally. The server binds to 127.0.0.1 only. Nothing leaves the machine except two optional downloads, the COLMAP vocabulary tree and the Brush source.

**Also in the repo:**
- **A DGX runner.** `scripts/colmap_360_dgx.sh` reruns the COLMAP step on a CUDA machine with the fixes from the runbook. See "Deploy / distribute" below.
- **A Claude Code skill.** `SKILL.md` lets Claude walk a user through the pipeline. The standalone copy lives at [lailajtharrison/portable-360-toolkit-skill](https://github.com/lailajtharrison/portable-360-toolkit-skill).

## Quick start

```bash
# Required
pip3 install numpy pillow

# Recommended: frame extraction and SfM
brew install ffmpeg colmap

# Optional: YOLOv8 person detection for operator masking
pip3 install ultralytics

# Run
python3 portable360toolkit.py
# Opens http://127.0.0.1:8360 in your default browser
```

Requires macOS and Python 3.8 or newer. File pickers use native Finder dialogs through osascript, so the tool does not run on Linux or Windows.

Brush, the Gaussian splat trainer, can be installed from the GUI when you reach Step 5. The install button clones the Brush repo into `~/brush` and builds it with Cargo. It installs the Rust toolchain first if Cargo is missing. Expect 5 to 10 minutes.

If port 8360 is busy:

```bash
lsof -i :8360
kill <PID>
python3 portable360toolkit.py
```

## Repository layout

| Path | What lives there |
|---|---|
| `portable360toolkit.py` | The whole product. HTTP server, embedded HTML and JavaScript, projection math, quality gates, COLMAP driver, trainer launcher. |
| `scripts/colmap_360_dgx.sh` | Bash runner for COLMAP on a DGX or any CUDA box. Forces a shared camera and the correct focal length. |
| `docs/GAUSSIAN_SPLAT_RUNBOOK.md` | Findings from auditing about 1,350 splat files. Root causes of fragmentation and the winning training recipe. |
| `docs/SPEC.md` | Requirements and how changes ship. |
| `SKILL.md` | Claude Code skill. Pipeline walkthrough, common failures, project folder map. |

There are no tests and no CI workflow today.

## How it works

- **One Python file serves everything.** `main()` starts a threaded HTTP server on 127.0.0.1:8360 and opens the browser. `ThreadingMixIn` keeps the page responsive while a long step runs.
- **The page talks JSON.** Every button posts JSON to an `/api/...` route in `ToolkitHandler.do_POST`. Step 3 polls `/api/progress` once a second to drive its progress bar.
- **A project folder is created next to the video.** Picking a video creates `{video_name}_project/` with `frames_raw/`, `frames/`, `masks_equirect/`, `images/`, `masks/`, and `sparse/`. Later steps read and write inside it.
- **Quality gates run in order.** Sharpness scoring uses the variance of a PIL edge filter. Deduplication uses an 8 by 8 average hash and compares each frame to the one before it. Masking combines YOLOv8n person boxes with a circle at the nadir, and falls back to the circle alone when `ultralytics` is not installed.
- **Splitting is pure numpy.** `equirect_to_rectilinear()` builds a ray for every output pixel, rotates by pitch then yaw, converts to longitude and latitude, and samples the source. A per-frame yaw offset staggers crop boundaries so seams do not land in the same place every frame.
- **COLMAP runs as three subprocesses.** `feature_extractor`, then `sequential_matcher` or `exhaustive_matcher`, then `mapper`. `manifest.json` records the last finished stage and a hash of the image list, so a rerun resumes instead of starting over. Masks are inverted into `masks_colmap/` because COLMAP treats white as keep.
- **Training launches and detaches.** Step 5 picks the largest sub-model under `sparse/`, symlinks `images/` into it, and starts the trainer with `subprocess.Popen`. On macOS it sets `WGPU_BACKEND=metal`.

See `SKILL.md` for the full project folder map after a run and for triage of common failures.

## Configuration

The tool reads no environment variables and has no config file. Settings live in the GUI or as constants at the top of the file.

| Name | Where | Required | What it does |
|---|---|---|---|
| `HOST`, `PORT` | constants in `portable360toolkit.py` | yes | Bind address and port. 127.0.0.1 and 8360. |
| `VOCAB_TREE_URL`, `VOCAB_TREE_SHA256`, `VOCAB_TREE_PATH` | constants | yes for the Standard preset | Source, checksum, and cache path of the COLMAP vocabulary tree. Cached under `~/.colmap/`. |
| `WGPU_BACKEND` | set by the tool when a trainer launches | no | Set to `metal` on macOS. Not read by the tool itself. |
| `PATH` | shell | yes | Used to find `ffmpeg`, `ffprobe`, `colmap`, `brush_cli`, `brush`, `opensplat`, `gsplat`, and `cargo`. |
| `CROP_W`, `CROP_H`, `FOV_DEG` | constants in `scripts/colmap_360_dgx.sh` | yes | Must match the Step 3 settings used to make the crops. Defaults 1200, 1200, 100. |

GUI settings and defaults are listed in `docs/SPEC.md` section 4.

## Deploy / distribute

**Mac.** Copy `portable360toolkit.py` anywhere and run it. There is no package and no installer.

**DGX or CUDA box.** COLMAP on a Mac is CPU-only and slow, and Brush on Metal crashes on large inputs. The runbook recommends moving the COLMAP step to a CUDA machine. `scripts/colmap_360_dgx.sh` does that:

```bash
./scripts/colmap_360_dgx.sh <IMAGE_DIR> <OUTPUT_DIR> [MASK_DIR] [VOCAB_TREE.bin]
```

It forces one shared OPENCV camera, computes the focal length from crop width and field of view, uses GPU SIFT, and runs sequential matching with loop closure when a vocabulary tree is given. At the end it prints how many models COLMAP produced and the registration ratio. The goal is one model with at least 90 percent of images registered. Pass `masks_colmap/` as `MASK_DIR`, not `masks/`, because the script does not invert masks. Edit `CROP_W`, `CROP_H`, and `FOV_DEG` at the top if you changed the Step 3 defaults. How the crops get to the DGX is not covered in this repo.

## Related

- Org copy: [github.com/ksu-oor/Portable360toolkit](https://github.com/ksu-oor/Portable360toolkit)
- Personal copy: [github.com/lailajtharrison/Portable360toolkit](https://github.com/lailajtharrison/Portable360toolkit)
- Companion skill: [github.com/lailajtharrison/portable-360-toolkit-skill](https://github.com/lailajtharrison/portable-360-toolkit-skill)
- Runbook: [docs/GAUSSIAN_SPLAT_RUNBOOK.md](docs/GAUSSIAN_SPLAT_RUNBOOK.md)
- Brush trainer: [github.com/ArthurBrussee/brush](https://github.com/ArthurBrussee/brush)
- View a splat: [SuperSplat editor](https://playcanvas.com/supersplat/editor). Drag and drop a `.ply` file.

## License

The previous README stated MIT. No LICENSE file is in the repo yet.

## Spec
See [docs/SPEC.md](docs/SPEC.md) for requirements and how changes ship.

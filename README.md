# Portable 360 Toolkit

A single-file macOS-native tool that processes 360 video footage into Gaussian splats through a browser-based GUI.

## Pipeline

1. **Extract Frames** - ffmpeg extraction with video metadata probe
2. **Quality Gates** - Sharpness filtering, deduplication, operator masking (YOLOv8)
3. **Split 360 Images** - Equirectangular-to-rectilinear projection with rig metadata
4. **COLMAP SfM** - Structure-from-Motion with sequential/exhaustive matching
5. **Gaussian Splat Training** - Launch Brush/OpenSplat on COLMAP output

## Install

```bash
# Required
pip3 install numpy pillow

# Recommended
brew install ffmpeg colmap

# Optional
pip3 install ultralytics  # YOLOv8 operator masking
```

Brush (Gaussian splat trainer) is auto-installed from the GUI when you reach Step 5. No manual setup needed.

## Usage

```bash
python3 portable360toolkit.py
```

Opens a browser GUI at http://127.0.0.1:8360. Select a 360 video and walk through the 5-step pipeline.

## Claude Code Skill

`SKILL.md` in this repo is a Claude Code skill that walks you through the pipeline interactively. Copy it into `~/.claude/skills/portable-360-toolkit/` to use it.

## How It Works

The toolkit runs a local Python HTTP server with an embedded HTML/CSS/JS frontend. All processing happens locally on your machine.

**Key technical details:**
- Equirectangular-to-rectilinear projection via vectorized numpy
- Average hash (pHash) for frame deduplication
- PIL edge-variance for sharpness scoring
- YOLOv8n person detection + nadir circle for operator masking
- COLMAP-native rig metadata format
- Yaw offset per frame for staggered crop boundaries
- Mask inversion for COLMAP convention (white=keep)
- Sequential matching overlap spans num_splits for cross-frame connectivity
- ThreadingMixIn for concurrent HTTP handling during long operations

## Requirements

- macOS (uses native file pickers via osascript)
- Python 3.8+
- numpy, Pillow

## License

MIT. See [LICENSE](LICENSE).

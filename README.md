# Portable 360 Toolkit

A single-file macOS-native tool that processes 360 video footage into Gaussian splats through a browser-based GUI. Also works as a [Claude Code skill](https://docs.anthropic.com/en/docs/claude-code/skills).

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

For Gaussian splat training, install [Brush](https://github.com/ArthurBrussworst/brush):
```bash
git clone https://github.com/ArthurBrussworst/brush.git
cd brush
cargo build --release
cargo install --path crates/brush-cli
```

## Usage

### As a standalone tool

```bash
python3 portable360toolkit.py
```

Opens a browser GUI at http://127.0.0.1:8360. Select a 360 video and walk through the 5-step pipeline.

### As a Claude Code skill

Add to your project's `.claude/skills/` or install globally:

```bash
# Clone into Claude Code skills directory
git clone https://github.com/lailajtharrison/portable-360-toolkit.git ~/.claude/skills/portable-360-toolkit
```

Then ask Claude: "process my 360 video" or "run the 360 pipeline".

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

MIT

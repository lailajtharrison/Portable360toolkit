#!/usr/bin/env python3
"""
Portable 360 Toolkit - macOS Edition
Drop-zone GUI with native Finder file/folder pickers.
Uses Docker AliceVision when available, falls back to numpy.
"""

import http.server
import json
import math
import re
import os
import shutil
import signal
import subprocess
import sys
import threading
import webbrowser
from pathlib import Path

import hashlib
import urllib.request
import numpy as np
from PIL import Image, ImageFilter

# --- COLMAP vocab tree (FAISS format, required by COLMAP 3.13+) ---

VOCAB_TREE_URL = "https://github.com/colmap/colmap/releases/download/3.11.1/vocab_tree_faiss_flickr100K_words256K.bin"
VOCAB_TREE_SHA256 = "96ca8ec8ea60b1f73465aaf2c401fd3b3ca75cdba2d3c50d6a2f6f760f275ddc"
VOCAB_TREE_PATH = os.path.expanduser("~/.colmap/vocab_tree_faiss_flickr100K_words256K.bin")


def ensure_vocab_tree():
    """Download FAISS-format vocab tree once into ~/.colmap/, verify SHA-256.
    Returns absolute path on success, raises on failure."""
    if os.path.isfile(VOCAB_TREE_PATH):
        try:
            with open(VOCAB_TREE_PATH, "rb") as f:
                actual = hashlib.sha256(f.read()).hexdigest()
            if actual == VOCAB_TREE_SHA256:
                return VOCAB_TREE_PATH
            print(f"[vocab_tree] sha mismatch on cached file, re-downloading", flush=True)
            os.remove(VOCAB_TREE_PATH)
        except Exception as e:
            print(f"[vocab_tree] error reading cached file ({e}), re-downloading", flush=True)
    os.makedirs(os.path.dirname(VOCAB_TREE_PATH), exist_ok=True)
    print(f"[vocab_tree] downloading {VOCAB_TREE_URL}", flush=True)
    urllib.request.urlretrieve(VOCAB_TREE_URL, VOCAB_TREE_PATH)
    with open(VOCAB_TREE_PATH, "rb") as f:
        actual = hashlib.sha256(f.read()).hexdigest()
    if actual != VOCAB_TREE_SHA256:
        os.remove(VOCAB_TREE_PATH)
        raise RuntimeError(f"vocab tree SHA-256 mismatch: got {actual}, expected {VOCAB_TREE_SHA256}")
    print(f"[vocab_tree] cached at {VOCAB_TREE_PATH}", flush=True)
    return VOCAB_TREE_PATH


# --- Project Workspace ---

def create_project_workspace(video_path):
    """Create COLMAP-compatible project directory structure next to the video file.
    Returns the project root path."""
    video_name = Path(video_path).stem
    project_dir = os.path.join(os.path.dirname(video_path), f"{video_name}_project")
    for subdir in [
        "frames_raw", "frames", "masks_equirect",
        "images", "masks", "sparse",
    ]:
        os.makedirs(os.path.join(project_dir, subdir), exist_ok=True)
    return project_dir


# --- Docker / AliceVision detection ---

DOCKER_BIN = None
ALICE_DOCKER_IMAGE = "alicevision/alicevision:3.3.0-ubuntu22.04-cuda12.1.1"

def find_docker():
    """Find docker binary."""
    for path in [
        "/Applications/Docker.app/Contents/Resources/bin/docker",
        shutil.which("docker"),
    ]:
        if path and os.path.isfile(path):
            return path
    return None

def docker_image_available():
    """Check if the AliceVision Docker image is pulled."""
    if not DOCKER_BIN:
        return False
    try:
        result = subprocess.run(
            [DOCKER_BIN, "image", "inspect", ALICE_DOCKER_IMAGE],
            capture_output=True, timeout=10
        )
        return result.returncode == 0
    except Exception:
        return False

DOCKER_BIN = find_docker()
HAS_ALICE_DOCKER = docker_image_available()

HOST = "127.0.0.1"
PORT = 8360

# Track progress for SSE
progress_state = {"step": "", "current": 0, "total": 0, "message": "", "done": False}
progress_lock = threading.Lock()


def update_progress(step, current, total, message, done=False):
    with progress_lock:
        progress_state["step"] = step
        progress_state["current"] = current
        progress_state["total"] = total
        progress_state["message"] = message
        progress_state["done"] = done


# --- Native macOS Dialogs ---

def pick_file():
    """Open native macOS file picker, return selected path or empty string."""
    script = '''
    set chosenFile to choose file with prompt "Select a 360° video file" of type {"public.movie", "public.mpeg-4", "com.apple.quicktime-movie", "public.avi"}
    return POSIX path of chosenFile
    '''
    try:
        result = subprocess.run(
            ["osascript", "-e", script],
            capture_output=True, text=True, timeout=120
        )
        return result.stdout.strip() if result.returncode == 0 else ""
    except Exception:
        return ""


def pick_folder(prompt="Select a folder"):
    """Open native macOS folder picker, return selected path or empty string."""
    script = f'set chosenFolder to choose folder with prompt "{prompt}"\nreturn POSIX path of chosenFolder'
    try:
        result = subprocess.run(
            ["osascript", "-e", script],
            capture_output=True, text=True, timeout=120
        )
        path = result.stdout.strip()
        # Remove trailing slash for consistency
        return path.rstrip("/") if path else ""
    except Exception:
        return ""


# --- 360° Image Splitting (numpy vectorized) ---

def equirect_to_rectilinear(img, yaw_deg, pitch_deg, fov_deg, out_size):
    """Convert equirectangular region to rectilinear view using vectorized numpy."""
    src = np.array(img)
    height, width = src.shape[:2]
    fov = math.radians(fov_deg)
    yaw = math.radians(yaw_deg)
    pitch = math.radians(pitch_deg)

    out_w = out_h = out_size
    f = out_w / (2 * math.tan(fov / 2))

    # Build coordinate grids
    i_coords = np.arange(out_w, dtype=np.float64)
    j_coords = np.arange(out_h, dtype=np.float64)
    ii, jj = np.meshgrid(i_coords, j_coords)

    x = ii - out_w / 2
    y = out_h / 2 - jj
    z = np.full_like(x, f)

    # Rotate by pitch
    cos_p, sin_p = math.cos(pitch), math.sin(pitch)
    x2 = x
    y2 = y * cos_p - z * sin_p
    z2 = y * sin_p + z * cos_p

    # Rotate by yaw
    cos_y, sin_y = math.cos(yaw), math.sin(yaw)
    x3 = x2 * cos_y + z2 * sin_y
    y3 = y2
    z3 = -x2 * sin_y + z2 * cos_y

    # Spherical coordinates
    r = np.sqrt(x3 * x3 + y3 * y3 + z3 * z3)
    lon = np.arctan2(x3, z3)
    lat = np.arcsin(np.clip(y3 / r, -1, 1))

    # Map to equirectangular pixel coordinates
    px = ((lon / math.pi + 1) / 2 * width).astype(np.int64) % width
    py = np.clip(((0.5 - lat / math.pi) * height).astype(np.int64), 0, height - 1)

    out_arr = src[py, px]
    return Image.fromarray(out_arr.astype(np.uint8))


def split_360_image(input_path, output_dir, num_splits=8, resolution=1200, fov=100):
    """Split a single equirectangular image into multiple rectilinear views."""
    img = Image.open(input_path)
    base_name = Path(input_path).stem
    results = []

    for k in range(num_splits):
        yaw = (360.0 / num_splits) * k
        out_path = os.path.join(output_dir, f"{base_name}_split{k:02d}.jpg")
        out_img = equirect_to_rectilinear(img, yaw, 0, fov, resolution)
        out_img.save(out_path, "JPEG", quality=95)
        results.append(out_path)

    return results


def split_360_docker(input_dir, output_dir, num_splits=8, resolution=1200, fov=100):
    """Split using real AliceVision via Docker. Returns (success, message)."""
    sfm_out = os.path.join(output_dir, "sfm_data.json")
    cmd = [
        DOCKER_BIN, "run", "--rm",
        "-v", f"{input_dir}:/input:ro",
        "-v", f"{output_dir}:/output",
        ALICE_DOCKER_IMAGE,
        "aliceVision_split360Images",
        "-i", "/input",
        "-o", "/output",
        "--outSfMData", "/output/sfm_data.json",
        "--equirectangularNbSplits", str(num_splits),
        "--equirectangularSplitResolution", str(resolution),
        "--fov", str(fov),
    ]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
        if result.returncode == 0:
            return True, "AliceVision split completed via Docker."
        return False, result.stderr[-500:] if result.stderr else "AliceVision failed"
    except subprocess.TimeoutExpired:
        return False, "AliceVision timed out (30 min limit)"
    except Exception as e:
        return False, str(e)


# --- HTML UI ---

HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Portable 360 Toolkit</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    font-family: -apple-system, BlinkMacSystemFont, 'SF Pro Display', 'Helvetica Neue', sans-serif;
    background: #111;
    color: #e0e0e0;
    min-height: 100vh;
  }
  .container { max-width: 720px; margin: 0 auto; padding: 40px 20px; }

  header { text-align: center; margin-bottom: 36px; }
  header h1 {
    font-size: 24px; font-weight: 700; letter-spacing: -0.5px;
    color: #fff;
  }
  header p { color: #666; font-size: 13px; margin-top: 6px; }

  /* Step cards */
  .step {
    background: #1a1a1a;
    border: 1px solid #2a2a2a;
    border-radius: 14px;
    padding: 28px;
    margin-bottom: 16px;
    transition: border-color 0.3s, box-shadow 0.3s;
  }
  .step.active { border-color: #3b82f6; box-shadow: 0 0 0 1px #3b82f644; }
  .step.done { border-color: #22c55e44; }

  .step-header {
    display: flex; align-items: center; gap: 14px;
    margin-bottom: 20px;
  }
  .step-num {
    width: 32px; height: 32px; border-radius: 50%;
    background: #2a2a2a; color: #666;
    display: flex; align-items: center; justify-content: center;
    font-size: 14px; font-weight: 700; flex-shrink: 0;
    transition: all 0.3s;
  }
  .step.active .step-num { background: #3b82f6; color: #fff; }
  .step.done .step-num { background: #22c55e; color: #fff; }
  .step-title { font-size: 16px; font-weight: 600; }
  .step-desc { font-size: 13px; color: #666; margin-top: 2px; }

  /* Drop zones */
  .drop-zone {
    border: 2px dashed #333;
    border-radius: 12px;
    padding: 32px 20px;
    text-align: center;
    cursor: pointer;
    transition: all 0.2s;
    margin-bottom: 16px;
    position: relative;
  }
  .drop-zone:hover { border-color: #3b82f6; background: #3b82f608; }
  .drop-zone.has-file { border-color: #22c55e; border-style: solid; background: #22c55e08; }

  .drop-zone .dz-icon {
    font-size: 32px; margin-bottom: 10px; display: block;
    opacity: 0.4;
  }
  .drop-zone.has-file .dz-icon { opacity: 0.8; }
  .drop-zone .dz-label {
    font-size: 14px; font-weight: 500; color: #888;
    display: block; margin-bottom: 4px;
  }
  .drop-zone.has-file .dz-label { color: #22c55e; }
  .drop-zone .dz-path {
    font-size: 12px; color: #555; word-break: break-all;
    display: block; margin-top: 6px;
  }
  .drop-zone .dz-hint {
    font-size: 11px; color: #444; margin-top: 8px; display: block;
  }
  .drop-zone.has-file .dz-hint { display: none; }

  /* Settings row */
  .settings {
    display: flex; gap: 12px; margin-bottom: 16px;
    flex-wrap: wrap;
  }
  .setting {
    flex: 1; min-width: 100px;
  }
  .setting label {
    display: block; font-size: 11px; color: #666;
    margin-bottom: 4px; text-transform: uppercase;
    letter-spacing: 0.5px; font-weight: 600;
  }
  .setting input {
    width: 100%; padding: 8px 12px;
    border-radius: 8px; border: 1px solid #2a2a2a;
    background: #111; color: #e0e0e0;
    font-size: 14px; outline: none;
    transition: border-color 0.2s;
  }
  .setting input:focus { border-color: #3b82f6; }

  /* Buttons */
  .actions { display: flex; gap: 10px; flex-wrap: wrap; }
  .btn {
    padding: 12px 28px; border-radius: 10px;
    border: none; font-size: 14px; font-weight: 600;
    cursor: pointer; transition: all 0.15s;
    display: inline-flex; align-items: center; gap: 8px;
  }
  .btn-run {
    background: #3b82f6; color: #fff;
  }
  .btn-run:hover { background: #2563eb; }
  .btn-run:disabled { background: #333; color: #666; cursor: not-allowed; }
  .btn-open {
    background: #222; color: #aaa; border: 1px solid #333;
  }
  .btn-open:hover { background: #2a2a2a; color: #fff; }
  .btn-next {
    background: #22c55e22; color: #22c55e; border: 1px solid #22c55e44;
  }
  .btn-next:hover { background: #22c55e33; }

  /* Progress */
  .progress-area {
    margin-top: 16px; display: none;
  }
  .progress-area.active { display: block; }
  .progress-bar-bg {
    width: 100%; height: 6px; background: #222;
    border-radius: 3px; overflow: hidden;
  }
  .progress-bar-fill {
    height: 100%; border-radius: 3px;
    background: #3b82f6;
    transition: width 0.3s;
    width: 0%;
  }
  .progress-bar-fill.indeterminate {
    width: 30%;
    animation: slide 1.5s ease-in-out infinite;
  }
  @keyframes slide {
    0% { transform: translateX(-100%); }
    100% { transform: translateX(400%); }
  }
  .progress-text {
    font-size: 12px; color: #666; margin-top: 8px;
  }

  /* Status */
  .status-msg {
    margin-top: 14px; padding: 12px 16px;
    border-radius: 10px; font-size: 13px;
    display: none; line-height: 1.4;
  }
  .status-msg.info { display: block; background: #172554; color: #60a5fa; }
  .status-msg.success { display: block; background: #14532d; color: #4ade80; }
  .status-msg.error { display: block; background: #450a0a; color: #f87171; }

  /* Connected arrow */
  .connector {
    text-align: center; padding: 4px 0; color: #333; font-size: 18px;
  }

  /* Capture guide */
  .guide-panel {
    background: #1a1a1a; border: 1px solid #2a2a2a;
    border-radius: 14px; margin-bottom: 16px; overflow: hidden;
  }
  .guide-toggle {
    display: flex; align-items: center; justify-content: space-between;
    padding: 16px 20px; cursor: pointer; user-select: none;
  }
  .guide-toggle:hover { background: #222; }
  .guide-toggle h3 { font-size: 14px; font-weight: 600; color: #888; }
  .guide-toggle .arrow { color: #555; font-size: 12px; transition: transform 0.2s; }
  .guide-panel.open .guide-toggle .arrow { transform: rotate(90deg); }
  .guide-body {
    display: none; padding: 0 20px 20px;
    font-size: 13px; color: #999; line-height: 1.7;
  }
  .guide-panel.open .guide-body { display: block; }
  .guide-body h4 { color: #bbb; font-size: 12px; text-transform: uppercase;
    letter-spacing: 0.5px; margin: 14px 0 6px; }
  .guide-body h4:first-child { margin-top: 0; }
  .guide-body ul { margin: 0; padding-left: 18px; }
  .guide-body li { margin-bottom: 3px; }

  /* Video info bar */
  .video-info {
    background: #172554; border-radius: 10px; padding: 12px 16px;
    margin-bottom: 16px; font-size: 13px; color: #60a5fa;
    display: none; line-height: 1.6;
  }
  .video-info.visible { display: block; }
  .video-info .vi-row { display: flex; gap: 20px; flex-wrap: wrap; }
  .video-info .vi-item { white-space: nowrap; }
  .video-info .vi-label { color: #3b82f680; }

  /* Frame budget */
  .budget-bar {
    background: #1a1a1a; border: 1px solid #2a2a2a;
    border-radius: 10px; padding: 12px 16px;
    margin-bottom: 16px; font-size: 13px; display: none;
  }
  .budget-bar.visible { display: block; }
  .budget-bar .budget-text { font-weight: 600; }
  .budget-bar.green { color: #4ade80; border-color: #22c55e44; }
  .budget-bar.yellow { color: #facc15; border-color: #eab30844; }
  .budget-bar.red { color: #f87171; border-color: #ef444444; }
  .budget-bar .budget-note { font-size: 11px; color: #666; margin-top: 4px; }
  .budget-bar .pitch-warn { color: #facc15; font-size: 12px; margin-top: 4px; }

  /* Thumbnail strip */
  .thumb-item {
    flex-shrink: 0; cursor: pointer; border-radius: 6px;
    border: 2px solid transparent; transition: border-color 0.2s;
    position: relative;
  }
  .thumb-item:hover { border-color: #3b82f6; }
  .thumb-item.floor-mark { border-color: #facc15; }
  .thumb-item img { display: block; border-radius: 4px; height: 60px; width: auto; }
  .thumb-item .thumb-label {
    position: absolute; bottom: 2px; left: 2px; right: 2px;
    font-size: 9px; color: #fff; text-align: center;
    background: #000a; border-radius: 0 0 4px 4px;
  }
</style>
</head>
<body>
<div class="container">
  <header>
    <h1>Portable 360 Toolkit</h1>
    <p>360 video &rarr; quality gates &rarr; split perspectives &rarr; COLMAP SfM &rarr; Gaussian splat</p>
  </header>

  <!-- Capture Guide -->
  <div class="guide-panel" id="captureGuide" onclick="this.classList.toggle('open')">
    <div class="guide-toggle">
      <h3>360 Capture Guide</h3>
      <span class="arrow">&#9654;</span>
    </div>
    <div class="guide-body" onclick="event.stopPropagation()">
      <h4>Movement</h4>
      <ul>
        <li>Walk 0.3 &ndash; 0.5 m/s, smooth and steady</li>
        <li>Create loop paths &mdash; end near where you started (helps SfM loop closure)</li>
        <li>Avoid sudden turns or direction changes</li>
      </ul>
      <h4>Camera Setup</h4>
      <ul>
        <li>Use highest resolution, lowest ISO your camera supports</li>
        <li>Clean both lenses before every capture</li>
        <li>Use a monopod or selfie stick (reduces operator visibility)</li>
      </ul>
      <h4>Multi-Floor</h4>
      <ul>
        <li>Use stairs, not elevators &mdash; capture stairs in both directions</li>
        <li>Hold camera at chest height on stairs</li>
        <li>Place a scale reference (ruler, known-size item) on each floor</li>
      </ul>
      <h4>Capture Strategy</h4>
      <ul>
        <li>Make passes: perimeter + center corridor + targeted rescan of complex areas</li>
        <li>Avoid mirrors, glass, and repetitive textures (low feature density = SfM failure)</li>
      </ul>
      <h4>Budget</h4>
      <ul>
        <li>Keep under ~700 original 360 frames (~5,600 at 8 splits)</li>
        <li>More frames is not always better &mdash; diminishing returns above 5,000 crops</li>
      </ul>
    </div>
  </div>

  <!-- STEP 1: Extract Frames -->
  <div class="step active" id="step1">
    <div class="step-header">
      <div class="step-num">1</div>
      <div>
        <div class="step-title">Extract Frames</div>
        <div class="step-desc">Pull frames from your 360 video using FFmpeg</div>
      </div>
    </div>

    <div class="drop-zone" id="dz-video" onclick="browseFile()">
      <span class="dz-icon">&#127916;</span>
      <span class="dz-label">Click to select your 360 video</span>
      <span class="dz-path" id="dz-video-path"></span>
      <span class="dz-hint">Opens native Finder file picker</span>
    </div>

    <div class="video-info" id="videoInfo">
      <div class="vi-row">
        <span class="vi-item"><span class="vi-label">Resolution </span><span id="vi-res"></span></span>
        <span class="vi-item"><span class="vi-label">Duration </span><span id="vi-dur"></span></span>
        <span class="vi-item"><span class="vi-label">FPS </span><span id="vi-fps"></span></span>
        <span class="vi-item"><span class="vi-label">Codec </span><span id="vi-codec"></span></span>
        <span class="vi-item"><span class="vi-label">Size </span><span id="vi-size"></span></span>
      </div>
      <div style="margin-top:6px;font-size:12px;color:#3b82f6aa" id="vi-estimate"></div>
    </div>

    <div class="settings">
      <div class="setting">
        <label>Frames per second</label>
        <input type="number" id="fps" value="1" min="1" max="30" oninput="updateBudget()">
      </div>
    </div>

    <div class="budget-bar" id="budgetBar">
      <div class="budget-text" id="budgetText"></div>
      <div class="budget-note" id="budgetNote"></div>
      <div class="pitch-warn" id="pitchWarn"></div>
    </div>

    <div class="actions">
      <button class="btn btn-run" id="btn-extract" onclick="extractFrames()">Extract Frames</button>
      <button class="btn btn-open" id="btn-open1" onclick="openFolder('step1')" style="display:none">Open in Finder</button>
      <button class="btn btn-next" id="btn-next1" onclick="feedStep2()" style="display:none">Use in Step 2 &rarr;</button>
    </div>

    <div class="progress-area" id="progress1">
      <div class="progress-bar-bg"><div class="progress-bar-fill indeterminate" id="fill1"></div></div>
      <div class="progress-text" id="ptext1">Extracting frames...</div>
    </div>
    <div class="status-msg" id="status1"></div>
  </div>

  <div class="connector">&darr;</div>

  <!-- STEP 2: Quality Gates -->
  <div class="step" id="step2">
    <div class="step-header">
      <div class="step-num">2</div>
      <div>
        <div class="step-title">Quality Gates</div>
        <div class="step-desc">Filter blurry frames, remove duplicates, generate operator masks</div>
      </div>
    </div>

    <div class="settings" style="margin-bottom:12px">
      <div class="setting">
        <label>Sharpness (keep top %)</label>
        <input type="number" id="sharpThreshold" value="70" min="10" max="100">
      </div>
      <div class="setting">
        <label>Dedup distance</label>
        <input type="number" id="dedupThreshold" value="5" min="1" max="20">
      </div>
      <div class="setting">
        <label>Nadir radius %</label>
        <input type="number" id="nadirRadius" value="8" min="1" max="25">
      </div>
    </div>

    <div class="actions">
      <button class="btn btn-run" id="btn-quality" onclick="runQualityGates()">Run Quality Gates</button>
      <button class="btn btn-open" id="btn-open2" onclick="openFolder('step2')" style="display:none">Open in Finder</button>
    </div>

    <div class="progress-area" id="progress2">
      <div class="progress-bar-bg"><div class="progress-bar-fill indeterminate" id="fill2"></div></div>
      <div class="progress-text" id="ptext2">Running quality gates...</div>
    </div>
    <div class="status-msg" id="status2"></div>

    <!-- Frame Preview & Floor Markers -->
    <div id="previewStrip" style="display:none;margin-top:16px">
      <div style="font-size:12px;color:#666;margin-bottom:6px">
        Click a frame to mark as new floor start. <span style="color:#facc15">Yellow border = floor boundary.</span>
      </div>
      <div id="thumbStrip" style="display:flex;gap:4px;overflow-x:auto;padding:4px 0"></div>
      <div id="floorInfo" style="font-size:12px;color:#888;margin-top:6px"></div>
    </div>
  </div>

  <div class="connector">&darr;</div>

  <!-- STEP 3: Split 360 Images -->
  <div class="step" id="step3">
    <div class="step-header">
      <div class="step-num">3</div>
      <div>
        <div class="step-title">Split 360 Images</div>
        <div class="step-desc">Convert equirectangular frames into perspective views with rig metadata</div>
      </div>
    </div>

    <div class="drop-zone" id="dz-folder" onclick="browseFolder('split')">
      <span class="dz-icon">&#127758;</span>
      <span class="dz-label">Click to select folder with 360 images</span>
      <span class="dz-path" id="dz-folder-path"></span>
      <span class="dz-hint">Opens native Finder folder picker (or auto-filled from Step 2)</span>
    </div>

    <div class="settings">
      <div class="setting">
        <label>Splits</label>
        <input type="number" id="splits" value="8" min="2" max="24" oninput="updateBudget()">
      </div>
      <div class="setting">
        <label>Resolution</label>
        <input type="number" id="resolution" value="1200" min="100">
      </div>
      <div class="setting">
        <label>FOV</label>
        <input type="number" id="fov" value="100" min="30" max="180">
      </div>
      <div class="setting">
        <label>Yaw offset</label>
        <input type="number" id="yawOffset" value="15" min="0" max="45">
      </div>
    </div>
    <div style="margin-bottom:16px;display:flex;gap:16px;align-items:center">
      <label style="font-size:13px;color:#888;display:flex;align-items:center;gap:6px;cursor:pointer">
        <input type="checkbox" id="pitchRings" onchange="updateBudget()"> Pitch rings (+/-30&deg;)
      </label>
      <span style="font-size:11px;color:#666">Adds ceiling/floor coverage, doubles crop count</span>
    </div>

    <div class="actions">
      <button class="btn btn-run" id="btn-split" onclick="splitImages()">Split Images</button>
      <button class="btn btn-open" id="btn-open3" onclick="openFolder('step3')" style="display:none">Open in Finder</button>
    </div>

    <div class="progress-area" id="progress3">
      <div class="progress-bar-bg"><div class="progress-bar-fill" id="fill3"></div></div>
      <div class="progress-text" id="ptext3">Splitting images...</div>
    </div>
    <div class="status-msg" id="status3"></div>
  </div>

  <div class="connector">&darr;</div>

  <!-- STEP 4: Prepare for Reconstruction -->
  <div class="step" id="step4">
    <div class="step-header">
      <div class="step-num">4</div>
      <div>
        <div class="step-title">Prepare for Reconstruction</div>
        <div class="step-desc">Choose COLMAP (rig-aware) or export flat sequence for Postshot/Meshroom</div>
      </div>
    </div>

    <div class="actions">
      <button class="btn btn-run" id="btn-colmap" onclick="runColmap()">Run COLMAP SfM</button>
      <button class="btn btn-open" id="btn-export-legacy" onclick="combineFrames()" style="background:#222;color:#aaa;border:1px solid #333">Export Flat Sequence (legacy)</button>
      <button class="btn btn-open" id="btn-open4" onclick="openFolder('step4')" style="display:none">Open in Finder</button>
    </div>

    <div class="settings" style="margin-top:12px">
      <div class="setting">
        <label>COLMAP Quality</label>
        <select id="colmapQuality" style="width:100%;padding:8px 12px;border-radius:8px;border:1px solid #2a2a2a;background:#111;color:#e0e0e0;font-size:14px">
          <option value="fast">Fast (sequential, half res)</option>
          <option value="standard" selected>Standard</option>
          <option value="high">High (exhaustive, full res)</option>
        </select>
      </div>
    </div>

    <div class="progress-area" id="progress4">
      <div class="progress-bar-bg"><div class="progress-bar-fill indeterminate" id="fill4"></div></div>
      <div class="progress-text" id="ptext4">Running COLMAP...</div>
    </div>
    <div class="status-msg" id="status4"></div>
  </div>

  <div class="connector">&darr;</div>

  <!-- STEP 5: Train Gaussian Splat -->
  <div class="step" id="step5">
    <div class="step-header">
      <div class="step-num">5</div>
      <div>
        <div class="step-title">Train Gaussian Splat</div>
        <div class="step-desc">Launch splat training with COLMAP output</div>
      </div>
    </div>

    <div class="settings">
      <div class="setting" style="flex:2">
        <label>Custom tool path (optional)</label>
        <input type="text" id="splatToolPath" placeholder="e.g. /usr/local/bin/opensplat">
      </div>
    </div>

    <div class="actions">
      <button class="btn btn-run" id="btn-splat" onclick="launchSplat()">Launch Training</button>
      <button class="btn btn-run" id="btn-install-brush" onclick="installBrush()" style="display:none;background:#e67e22">Install Brush</button>
      <button class="btn btn-open" id="btn-supersplat" onclick="window.open('https://playcanvas.com/supersplat/editor','_blank')" style="display:none">Open in SuperSplat</button>
    </div>

    <div class="progress-area" id="progress5">
      <div class="progress-bar-bg"><div class="progress-bar-fill indeterminate" id="fill5"></div></div>
      <div class="progress-text" id="ptext5">Training...</div>
    </div>
    <div class="status-msg" id="status5"></div>
  </div>
</div>

<script>
const state = {
  videoPath: '',
  projectDir: '',
  frameCount: 0,
  probe: null,
  step1Output: '',
  step3Output: '',
  step4Output: '',
};

async function api(endpoint, data) {
  const r = await fetch(endpoint, {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify(data)
  });
  return r.json();
}

function setStatus(step, msg, type) {
  const el = document.getElementById('status' + step);
  if (!el) return;
  el.textContent = msg;
  el.className = 'status-msg ' + type;
}

function clearStatus(step) {
  const el = document.getElementById('status' + step);
  if (el) el.className = 'status-msg';
}

function showProgress(step, show) {
  const el = document.getElementById('progress' + step);
  if (el) el.className = show ? 'progress-area active' : 'progress-area';
}

function setProgress(step, pct, text) {
  const fill = document.getElementById('fill' + step);
  if (!fill) return;
  fill.style.width = pct + '%';
  fill.className = 'progress-bar-fill';
  document.getElementById('ptext' + step).textContent = text;
}

function markStepDone(step) {
  const el = document.getElementById('step' + step);
  if (el) el.className = 'step done';
}

function activateStep(step) {
  const el = document.getElementById('step' + step);
  if (el) el.className = 'step active';
}

// --- File/Folder Pickers ---

async function browseFile() {
  clearStatus(1);
  const result = await api('/api/pick-file', {});
  if (result.path) {
    state.videoPath = result.path;
    if (result.project_dir) state.projectDir = result.project_dir;
    document.getElementById('dz-video').className = 'drop-zone has-file';
    document.getElementById('dz-video-path').textContent = result.path;
    document.querySelector('#dz-video .dz-label').textContent = result.path.split('/').pop();
    // Probe video metadata
    const probe = await api('/api/probe-video', {path: result.path});
    if (probe.success) {
      state.probe = probe;
      document.getElementById('vi-res').textContent = probe.width + ' x ' + probe.height;
      document.getElementById('vi-dur').textContent = probe.duration + 's';
      document.getElementById('vi-fps').textContent = probe.fps;
      document.getElementById('vi-codec').textContent = probe.codec;
      document.getElementById('vi-size').textContent = probe.file_size_mb + ' MB';
      document.getElementById('videoInfo').className = 'video-info visible';
      updateBudget();
    }
  }
}

async function browseFolder(target) {
  clearStatus(3);
  const result = await api('/api/pick-folder', {prompt: 'Select folder with 360 images'});
  if (result.path) {
    document.getElementById('dz-folder').className = 'drop-zone has-file';
    document.getElementById('dz-folder-path').textContent = result.path;
    document.querySelector('#dz-folder .dz-label').textContent = result.path.split('/').pop();
  }
}

// --- Actions ---

async function extractFrames() {
  if (!state.videoPath) { setStatus(1, 'Select a video file first.', 'error'); return; }

  const fps = parseInt(document.getElementById('fps').value) || 1;
  document.getElementById('btn-extract').disabled = true;
  showProgress(1, true);
  clearStatus(1);

  const result = await api('/api/extract-frames', {path: state.videoPath, fps});
  showProgress(1, false);
  document.getElementById('btn-extract').disabled = false;

  if (result.success) {
    state.step1Output = result.output_folder;
    state.frameCount = result.frame_count;
    if (result.project_dir) state.projectDir = result.project_dir;
    markStepDone(1);
    document.getElementById('btn-open1').style.display = '';
    document.getElementById('btn-next1').style.display = '';
    setStatus(1, result.frame_count + ' frames extracted to project workspace.', 'success');
    updateBudget();
  } else {
    setStatus(1, result.error, 'error');
  }
}

function feedStep2() {
  if (!state.projectDir) return;
  activateStep(2);
  document.getElementById('step2').scrollIntoView({behavior: 'smooth', block: 'center'});
}

async function runQualityGates() {
  if (!state.projectDir) { setStatus(2, 'Extract frames first (Step 1).', 'error'); return; }

  document.getElementById('btn-quality').disabled = true;
  showProgress(2, true);
  clearStatus(2);

  const sharpThreshold = parseInt(document.getElementById('sharpThreshold').value) || 70;
  const dedupThreshold = parseInt(document.getElementById('dedupThreshold').value) || 5;
  const nadirRadius = parseInt(document.getElementById('nadirRadius').value) || 8;
  const pd = state.projectDir;
  let report = [];

  // 1. Sharpness filtering
  const sharp = await api('/api/filter-sharpness', {project_dir: pd, threshold: sharpThreshold});
  if (sharp.success) {
    report.push('Sharpness: kept ' + sharp.kept + '/' + sharp.total + ' (median=' + sharp.median_score + ', cutoff=' + sharp.cutoff + ')');
    state.frameCount = sharp.kept;
  } else {
    showProgress(2, false);
    document.getElementById('btn-quality').disabled = false;
    setStatus(2, 'Sharpness filter failed: ' + sharp.error, 'error');
    return;
  }

  // 2. Deduplication
  const dedup = await api('/api/deduplicate', {project_dir: pd, threshold: dedupThreshold});
  if (dedup.success) {
    report.push('Dedup: removed ' + dedup.removed + ', ' + dedup.remaining + ' unique frames remain');
    state.frameCount = dedup.remaining;
  } else {
    report.push('Dedup skipped: ' + dedup.error);
  }

  // 3. Mask generation
  const masks = await api('/api/generate-masks', {project_dir: pd, nadir_radius: nadirRadius});
  if (masks.success) {
    report.push('Masks: ' + masks.mask_count + ' generated (' + masks.method + ')');
    if (!masks.yolo_available) {
      report.push('Tip: pip install ultralytics for person detection (nadir-only fallback used)');
    }
  } else {
    report.push('Masks failed: ' + masks.error);
  }

  showProgress(2, false);
  document.getElementById('btn-quality').disabled = false;
  markStepDone(2);
  document.getElementById('btn-open2').style.display = '';
  setStatus(2, report.join(' | '), 'success');
  updateBudget();

  // Auto-fill Step 3 with project frames dir
  const framesDir = pd + '/frames';
  document.getElementById('dz-folder').className = 'drop-zone has-file';
  document.getElementById('dz-folder-path').textContent = framesDir;
  document.querySelector('#dz-folder .dz-label').textContent = 'frames';
  activateStep(3);

  // Load thumbnail preview strip
  loadPreviewStrip(framesDir);
}

const floorMarkers = new Set();

async function loadPreviewStrip(framesDir) {
  // Get file listing via a helper -- we'll use the frames we know about
  const result = await api('/api/list-frames', {path: framesDir});
  if (!result.success || !result.frames.length) return;

  const strip = document.getElementById('thumbStrip');
  strip.innerHTML = '';
  // Show ~12 evenly-spaced samples
  const frames = result.frames;
  const step = Math.max(1, Math.floor(frames.length / 12));
  const samples = [];
  for (let i = 0; i < frames.length; i += step) samples.push(frames[i]);
  if (samples.length > 12) samples.length = 12;

  for (const f of samples) {
    const div = document.createElement('div');
    div.className = 'thumb-item';
    div.dataset.frame = f;
    div.innerHTML = '<img src="/api/thumbnail?path=' + encodeURIComponent(framesDir + '/' + f) + '&size=120">'
      + '<div class="thumb-label">' + f.replace(/\.\w+$/, '') + '</div>';
    div.onclick = () => toggleFloorMarker(div, f);
    strip.appendChild(div);
  }
  document.getElementById('previewStrip').style.display = 'block';
  updateFloorInfo();
}

function toggleFloorMarker(el, frame) {
  if (floorMarkers.has(frame)) {
    floorMarkers.delete(frame);
    el.classList.remove('floor-mark');
  } else {
    floorMarkers.add(frame);
    el.classList.add('floor-mark');
  }
  updateFloorInfo();
}

function updateFloorInfo() {
  const info = document.getElementById('floorInfo');
  if (floorMarkers.size === 0) {
    info.textContent = 'No floor markers set. All frames treated as single floor.';
  } else {
    info.textContent = (floorMarkers.size + 1) + ' floor segments marked. Per-floor SfM available in COLMAP step.';
  }
}

async function splitImages() {
  const folder = document.getElementById('dz-folder-path').textContent.trim();
  if (!folder) { setStatus(3, 'Select a folder first.', 'error'); return; }

  const splits = parseInt(document.getElementById('splits').value) || 8;
  const resolution = parseInt(document.getElementById('resolution').value) || 1200;
  const fov = parseInt(document.getElementById('fov').value) || 100;
  const yawOffset = parseInt(document.getElementById('yawOffset').value) || 0;
  const pitchRings = document.getElementById('pitchRings').checked;

  document.getElementById('btn-split').disabled = true;
  showProgress(3, true);
  clearStatus(3);
  setProgress(3, 0, 'Starting split...');

  const pollId = setInterval(async () => {
    const p = await api('/api/progress', {});
    if (p.total > 0) {
      const pct = Math.round((p.current / p.total) * 100);
      setProgress(3, pct, p.message);
    }
  }, 1000);

  const result = await api('/api/split-360', {
    path: folder, splits, resolution, fov,
    yaw_offset: yawOffset, pitch_rings: pitchRings,
    project_dir: state.projectDir
  });
  clearInterval(pollId);
  showProgress(3, false);
  document.getElementById('btn-split').disabled = false;

  if (result.success) {
    state.step3Output = result.output_folder;
    markStepDone(3);
    document.getElementById('btn-open3').style.display = '';
    const engine = result.engine ? ' [' + result.engine + ']' : '';
    let msg = result.images_processed + ' images x ' + splits + ' splits';
    if (pitchRings) msg += ' x 2 rings';
    msg += ' = ' + result.total_outputs + ' crops created.' + engine;
    if (result.resumed > 0) msg += ' (Resumed: ' + result.resumed + ' already done)';
    setStatus(3, msg, 'success');
    activateStep(4);
  } else {
    setStatus(3, result.error, 'error');
  }
}

async function combineFrames() {
  // Legacy flat export
  if (!state.step3Output && !state.projectDir) { setStatus(4, 'Run split first.', 'error'); return; }
  const folder = state.step3Output || (state.projectDir + '/images');

  document.getElementById('btn-export-legacy').disabled = true;
  showProgress(4, true);
  clearStatus(4);

  const result = await api('/api/combine-frames', {path: folder});
  showProgress(4, false);
  document.getElementById('btn-export-legacy').disabled = false;

  if (result.success) {
    markStepDone(4);
    document.getElementById('btn-open4').style.display = '';
    setStatus(4, result.total_frames + ' frames exported as flat sequence. Ready for Postshot / Meshroom.', 'success');
  } else {
    setStatus(4, result.error, 'error');
  }
}

async function runColmap() {
  if (!state.projectDir) { setStatus(4, 'No project workspace. Run previous steps first.', 'error'); return; }

  const quality = document.getElementById('colmapQuality').value;
  document.getElementById('btn-colmap').disabled = true;
  showProgress(4, true);
  clearStatus(4);

  const result = await api('/api/run-colmap', {project_dir: state.projectDir, quality});
  showProgress(4, false);
  document.getElementById('btn-colmap').disabled = false;

  if (result.success) {
    state.step4Output = result.sparse_dir;
    markStepDone(4);
    document.getElementById('btn-open4').style.display = '';
    setStatus(4, result.message, 'success');
    activateStep(5);
  } else {
    setStatus(4, result.error, 'error');
  }
}

async function launchSplat() {
  if (!state.step4Output && !state.projectDir) { setStatus(5, 'Run COLMAP first.', 'error'); return; }

  const customPath = document.getElementById('splatToolPath').value.trim();
  document.getElementById('btn-splat').disabled = true;
  showProgress(5, true);
  clearStatus(5);

  const result = await api('/api/launch-splat', {
    project_dir: state.projectDir,
    sparse_dir: state.step4Output || (state.projectDir + '/sparse'),
    custom_tool: customPath
  });
  showProgress(5, false);
  document.getElementById('btn-splat').disabled = false;

  if (result.success) {
    markStepDone(5);
    document.getElementById('btn-supersplat').style.display = '';
    document.getElementById('btn-install-brush').style.display = 'none';
    setStatus(5, result.message, 'success');
  } else {
    if (result.error && result.error.includes('No Gaussian splat tools')) {
      document.getElementById('btn-install-brush').style.display = '';
    }
    setStatus(5, result.error, 'error');
  }
}

async function installBrush() {
  document.getElementById('btn-install-brush').disabled = true;
  document.getElementById('btn-install-brush').textContent = 'Installing Brush...';
  showProgress(5, true);
  setStatus(5, 'Installing Brush (cloning repo + building from source). This may take 5-10 minutes...', 'info');

  const result = await api('/api/install-brush', {});
  showProgress(5, false);
  document.getElementById('btn-install-brush').disabled = false;

  if (result.success) {
    document.getElementById('btn-install-brush').style.display = 'none';
    setStatus(5, result.message, 'success');
  } else {
    document.getElementById('btn-install-brush').textContent = 'Install Brush';
    setStatus(5, result.error, 'error');
  }
}

function openFolder(step) {
  let path = '';
  if (step === 'step1') path = state.step1Output;
  else if (step === 'step2') path = state.projectDir;
  else if (step === 'step3') path = state.step3Output;
  else if (step === 'step4') path = state.step4Output || (state.projectDir + '/sparse');
  if (path) api('/api/open-folder', {path});
}

// --- Frame Budget Calculator ---
function updateBudget() {
  const bar = document.getElementById('budgetBar');
  const extractFps = parseInt(document.getElementById('fps').value) || 1;
  const splits = parseInt(document.getElementById('splits').value) || 8;
  const pitchRings = document.getElementById('pitchRings') && document.getElementById('pitchRings').checked;

  let frameCount = state.frameCount || 0;
  if (!frameCount && state.probe) {
    frameCount = Math.floor(state.probe.duration * extractFps);
  }
  if (!frameCount) { bar.className = 'budget-bar'; return; }

  const multiplier = pitchRings ? 2 : 1;
  const totalCrops = frameCount * splits * multiplier;

  document.getElementById('budgetText').textContent =
    frameCount + ' frames x ' + splits + ' splits' +
    (pitchRings ? ' x 2 (pitch rings)' : '') +
    ' = ' + totalCrops.toLocaleString() + ' total images';

  document.getElementById('budgetNote').textContent =
    'In rig mode, COLMAP sees ' + frameCount + ' effective poses (not ' + totalCrops + ')';

  const warn = document.getElementById('pitchWarn');
  warn.textContent = pitchRings ? 'Pitch rings enabled: 2x crop count' : '';

  let color = 'green';
  if (totalCrops > 5000) color = 'red';
  else if (totalCrops > 3000) color = 'yellow';
  bar.className = 'budget-bar visible ' + color;

  if (state.probe) {
    const est = Math.floor(state.probe.duration * extractFps);
    document.getElementById('vi-estimate').textContent = 'At ' + extractFps + ' fps, expect ~' + est + ' frames';
  }
}
</script>
</body>
</html>"""


# --- HTTP Handler ---

class ToolkitHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass

    def do_GET(self):
        # Thumbnail API
        if self.path.startswith("/api/thumbnail"):
            from urllib.parse import urlparse, parse_qs
            params = parse_qs(urlparse(self.path).query)
            img_path = params.get("path", [""])[0]
            size = int(params.get("size", ["200"])[0])
            if img_path and os.path.isfile(img_path):
                try:
                    img = Image.open(img_path)
                    img.thumbnail((size, size))
                    import io
                    buf = io.BytesIO()
                    img.save(buf, "JPEG", quality=80)
                    data = buf.getvalue()
                    self.send_response(200)
                    self.send_header("Content-Type", "image/jpeg")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return
                except Exception:
                    pass
            self.send_response(404)
            self.end_headers()
            return

        self.send_response(200)
        self.send_header("Content-Type", "text/html")
        self.end_headers()
        self.wfile.write(HTML_PAGE.encode())

    def do_POST(self):
        content_length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(content_length)
        data = json.loads(body) if body else {}

        handlers = {
            "/api/pick-file": self.handle_pick_file,
            "/api/pick-folder": self.handle_pick_folder,
            "/api/probe-video": self.handle_probe_video,
            "/api/extract-frames": self.handle_extract_frames,
            "/api/filter-sharpness": self.handle_filter_sharpness,
            "/api/deduplicate": self.handle_deduplicate,
            "/api/generate-masks": self.handle_generate_masks,
            "/api/split-360": self.handle_split_360,
            "/api/combine-frames": self.handle_combine_frames,
            "/api/list-frames": self.handle_list_frames,
            "/api/run-colmap": self.handle_run_colmap,
            "/api/launch-splat": self.handle_launch_splat,
            "/api/install-brush": self.handle_install_brush,
            "/api/open-folder": self.handle_open_folder,
            "/api/progress": self.handle_progress,
        }

        handler = handlers.get(self.path)
        result = handler(data) if handler else {"error": "Unknown endpoint"}

        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(result).encode())

    def handle_pick_file(self, data):
        path = pick_file()
        result = {"path": path}
        if path and os.path.isfile(path):
            project_dir = create_project_workspace(path)
            result["project_dir"] = project_dir
        return result

    def handle_pick_folder(self, data):
        prompt = data.get("prompt", "Select a folder")
        path = pick_folder(prompt)
        return {"path": path}

    def handle_progress(self, data):
        with progress_lock:
            return dict(progress_state)

    def handle_probe_video(self, data):
        """Run ffprobe on the selected video and return metadata."""
        video_path = data.get("path", "").strip()
        if not video_path or not os.path.isfile(video_path):
            return {"success": False, "error": "Video file not found"}

        ffprobe = shutil.which("ffprobe")
        if not ffprobe:
            return {"success": False, "error": "ffprobe not found. Install with: brew install ffmpeg"}

        try:
            result = subprocess.run(
                [ffprobe, "-v", "quiet", "-print_format", "json",
                 "-show_format", "-show_streams", video_path],
                capture_output=True, text=True, timeout=30
            )
            if result.returncode != 0:
                return {"success": False, "error": "ffprobe failed"}

            probe = json.loads(result.stdout)
            # Find video stream
            video_stream = None
            for s in probe.get("streams", []):
                if s.get("codec_type") == "video":
                    video_stream = s
                    break

            if not video_stream:
                return {"success": False, "error": "No video stream found"}

            fmt = probe.get("format", {})
            duration = float(fmt.get("duration", 0))
            # Parse frame rate from r_frame_rate (e.g. "30000/1001")
            r_fps = video_stream.get("r_frame_rate", "30/1")
            try:
                num, den = r_fps.split("/")
                fps_val = float(num) / float(den)
            except (ValueError, ZeroDivisionError):
                fps_val = 30.0

            file_size_mb = round(float(fmt.get("size", 0)) / 1048576, 1)

            return {
                "success": True,
                "width": int(video_stream.get("width", 0)),
                "height": int(video_stream.get("height", 0)),
                "duration": round(duration, 1),
                "fps": round(fps_val, 2),
                "codec": video_stream.get("codec_name", "unknown"),
                "file_size_mb": file_size_mb,
            }
        except Exception as e:
            return {"success": False, "error": str(e)}

    def handle_extract_frames(self, data):
        video_path = data.get("path", "").strip()
        fps = data.get("fps", 1)

        if not video_path or not os.path.isfile(video_path):
            return {"success": False, "error": f"Video file not found: {video_path}"}

        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            return {"success": False, "error": "ffmpeg not found. Install with: brew install ffmpeg"}

        # Use project workspace
        project_dir = create_project_workspace(video_path)
        output_dir = os.path.join(project_dir, "frames_raw")
        output_pattern = os.path.join(output_dir, "image_%04d.jpg")

        try:
            result = subprocess.run(
                [ffmpeg, "-i", video_path, "-vf", f"fps={fps}", "-qscale:v", "1", output_pattern],
                capture_output=True, text=True, timeout=600
            )
            if result.returncode != 0:
                return {"success": False, "error": result.stderr[-500:] if result.stderr else "FFmpeg failed"}

            frame_count = len([f for f in os.listdir(output_dir) if f.endswith(".jpg")])
            return {
                "success": True,
                "output_folder": output_dir,
                "project_dir": project_dir,
                "frame_count": frame_count,
            }
        except subprocess.TimeoutExpired:
            return {"success": False, "error": "FFmpeg timed out (10 min limit)"}
        except Exception as e:
            return {"success": False, "error": str(e)}

    def handle_filter_sharpness(self, data):
        """Score frames by sharpness, copy passing frames to frames/ directory."""
        project_dir = data.get("project_dir", "").strip()
        threshold_pct = data.get("threshold", 70)  # keep top N%

        frames_raw = os.path.join(project_dir, "frames_raw")
        frames_out = os.path.join(project_dir, "frames")

        if not os.path.isdir(frames_raw):
            return {"success": False, "error": "frames_raw/ not found in project"}

        image_files = sorted([f for f in os.listdir(frames_raw)
                              if Path(f).suffix.lower() in {".jpg", ".jpeg", ".png"}])
        if not image_files:
            return {"success": False, "error": "No images in frames_raw/"}

        # Score each frame
        scores = []
        for f in image_files:
            path = os.path.join(frames_raw, f)
            try:
                img = Image.open(path).convert("L")
                edges = img.filter(ImageFilter.FIND_EDGES)
                score = float(np.array(edges).var())
                scores.append((f, score))
            except Exception:
                scores.append((f, 0.0))

        all_scores = [s for _, s in scores]
        median_score = float(np.median(all_scores)) if all_scores else 0
        min_score = min(all_scores) if all_scores else 0
        max_score = max(all_scores) if all_scores else 0

        # Determine threshold from percentile
        if threshold_pct >= 100:
            cutoff = 0
        else:
            cutoff = float(np.percentile(all_scores, 100 - threshold_pct))

        # Copy passing frames
        os.makedirs(frames_out, exist_ok=True)
        kept = 0
        for f, score in scores:
            if score >= cutoff:
                shutil.copy2(os.path.join(frames_raw, f), os.path.join(frames_out, f))
                kept += 1

        return {
            "success": True,
            "total": len(scores),
            "kept": kept,
            "removed": len(scores) - kept,
            "median_score": round(median_score, 1),
            "min_score": round(min_score, 1),
            "max_score": round(max_score, 1),
            "cutoff": round(cutoff, 1),
        }

    def handle_deduplicate(self, data):
        """Remove near-duplicate consecutive frames using average hash."""
        project_dir = data.get("project_dir", "").strip()
        threshold = data.get("threshold", 5)  # Hamming distance threshold

        frames_dir = os.path.join(project_dir, "frames")
        if not os.path.isdir(frames_dir):
            return {"success": False, "error": "frames/ not found. Run sharpness filter first."}

        image_files = sorted([f for f in os.listdir(frames_dir)
                              if Path(f).suffix.lower() in {".jpg", ".jpeg", ".png"}])
        if len(image_files) < 2:
            return {"success": True, "removed": 0, "remaining": len(image_files)}

        def avg_hash(path):
            img = Image.open(path).convert("L").resize((8, 8), Image.LANCZOS)
            pixels = np.array(img).flatten()
            mean = pixels.mean()
            return int("".join("1" if p > mean else "0" for p in pixels), 2)

        def hamming(a, b):
            return bin(a ^ b).count("1")

        hashes = []
        for f in image_files:
            hashes.append(avg_hash(os.path.join(frames_dir, f)))

        to_remove = set()
        for i in range(1, len(hashes)):
            if hamming(hashes[i], hashes[i - 1]) < threshold:
                to_remove.add(image_files[i])

        for f in to_remove:
            os.remove(os.path.join(frames_dir, f))

        return {
            "success": True,
            "removed": len(to_remove),
            "remaining": len(image_files) - len(to_remove),
        }

    def handle_generate_masks(self, data):
        """Generate operator masks using YOLOv8n (if available) + nadir circle."""
        project_dir = data.get("project_dir", "").strip()
        import_path = data.get("import_path", "").strip()
        nadir_radius_pct = data.get("nadir_radius", 8)  # % of image height

        frames_dir = os.path.join(project_dir, "frames")
        masks_dir = os.path.join(project_dir, "masks_equirect")
        os.makedirs(masks_dir, exist_ok=True)

        # Option: import pre-made masks
        if import_path and os.path.isdir(import_path):
            count = 0
            for f in os.listdir(import_path):
                if Path(f).suffix.lower() in {".jpg", ".jpeg", ".png"}:
                    shutil.copy2(os.path.join(import_path, f), os.path.join(masks_dir, f))
                    count += 1
            return {"success": True, "method": "imported", "mask_count": count}

        if not os.path.isdir(frames_dir):
            return {"success": False, "error": "frames/ not found. Run sharpness filter first."}

        image_files = sorted([f for f in os.listdir(frames_dir)
                              if Path(f).suffix.lower() in {".jpg", ".jpeg", ".png"}])
        if not image_files:
            return {"success": False, "error": "No images in frames/"}

        # Try YOLO
        has_yolo = False
        yolo_model = None
        try:
            from ultralytics import YOLO
            yolo_model = YOLO("yolov8n.pt")
            has_yolo = True
        except ImportError:
            pass

        method = "yolo+nadir" if has_yolo else "nadir-only"

        for f in image_files:
            img_path = os.path.join(frames_dir, f)
            img = Image.open(img_path)
            w, h = img.size
            # Start with blank mask (0 = unmasked, 255 = masked)
            mask = np.zeros((h, w), dtype=np.uint8)

            # YOLO person detection
            if has_yolo and yolo_model is not None:
                results = yolo_model(img_path, classes=[0], verbose=False)  # class 0 = person
                for r in results:
                    for box in r.boxes:
                        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                        mask[y1:y2, x1:x2] = 255

            # Nadir circle mask (bottom pole / monopod)
            nadir_r = int(h * nadir_radius_pct / 100)
            cy, cx = h - 1, w // 2
            yy, xx = np.ogrid[:h, :w]
            nadir_mask = ((xx - cx) ** 2 + (yy - cy) ** 2) <= nadir_r ** 2
            mask[nadir_mask] = 255

            mask_name = Path(f).stem + ".png"
            Image.fromarray(mask).save(os.path.join(masks_dir, mask_name))

        return {
            "success": True,
            "method": method,
            "mask_count": len(image_files),
            "yolo_available": has_yolo,
        }

    def handle_split_360(self, data):
        input_dir = data.get("path", "").strip()
        num_splits = data.get("splits", 8)
        resolution = data.get("resolution", 1200)
        fov = data.get("fov", 100)
        yaw_offset = data.get("yaw_offset", 0)
        pitch_rings = data.get("pitch_rings", False)
        project_dir = data.get("project_dir", "").strip()

        if not input_dir or not os.path.isdir(input_dir):
            return {"success": False, "error": f"Folder not found: {input_dir}"}

        image_extensions = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}
        images = sorted([
            f for f in os.listdir(input_dir)
            if Path(f).suffix.lower() in image_extensions
            and "_split" not in f
        ])

        if not images:
            all_images = [f for f in os.listdir(input_dir)
                if Path(f).suffix.lower() in image_extensions]
            if all_images and all(("_split" in f) for f in all_images):
                return {"success": False, "error": "This folder contains already-split images. Select the original frames folder instead."}
            return {"success": False, "error": "No images found in the specified folder"}

        # Use project workspace images/ dir if available
        if project_dir:
            output_dir = os.path.join(project_dir, "images")
            masks_equirect_dir = os.path.join(project_dir, "masks_equirect")
            masks_output_dir = os.path.join(project_dir, "masks")
        else:
            parent_dir = os.path.dirname(input_dir)
            folder_name = os.path.basename(input_dir)
            prefix = folder_name.split("_")[0] if "_" in folder_name else folder_name
            output_dir = os.path.join(parent_dir, f"{prefix}_{num_splits}splits_{fov}FOV")
            if os.path.normpath(output_dir) == os.path.normpath(input_dir):
                output_dir = os.path.join(parent_dir, f"{folder_name}_resplit_{num_splits}x{fov}")
            masks_equirect_dir = None
            masks_output_dir = None

        os.makedirs(output_dir, exist_ok=True)
        if masks_output_dir:
            os.makedirs(masks_output_dir, exist_ok=True)

        # Check for masks to propagate
        has_masks = (masks_equirect_dir and os.path.isdir(masks_equirect_dir)
                     and len(os.listdir(masks_equirect_dir)) > 0)

        # Build pitch list
        pitch_list = [0]
        if pitch_rings:
            pitch_list = [-30, 0, 30]

        # Build rig config from parameters (independent of resume state)
        rig_cameras = []
        split_idx = 0
        for pitch in pitch_list:
            for k in range(num_splits):
                yaw = (360.0 / num_splits) * k
                rig_cameras.append({
                    "camera_id": split_idx,
                    "image_prefix": f"_split{split_idx:02d}",
                    "ref_camera_id": 0,
                    "yaw_deg": round(yaw % 360, 2),
                    "pitch_deg": pitch,
                    "fov_deg": fov,
                    "x_provenance": "equirect_to_rectilinear",
                })
                split_idx += 1

        total_outputs = 0
        resumed = 0
        update_progress("split", 0, len(images), "Splitting with numpy...", False)

        try:
            for idx, img_file in enumerate(images):
                update_progress("split", idx, len(images),
                    f"Splitting {img_file} ({idx+1}/{len(images)})")
                img_path = os.path.join(input_dir, img_file)
                base_name = Path(img_file).stem

                # Per-frame yaw offset for staggered crop boundaries
                frame_yaw_offset = (yaw_offset * idx) % 360 if yaw_offset else 0

                # Load mask if available
                mask_img = None
                if has_masks:
                    mask_stem = base_name + ".png"
                    mask_path = os.path.join(masks_equirect_dir, mask_stem)
                    if os.path.isfile(mask_path):
                        mask_img = Image.open(mask_path)

                img = Image.open(img_path)
                split_idx = 0
                for pitch in pitch_list:
                    for k in range(num_splits):
                        yaw = (360.0 / num_splits) * k + frame_yaw_offset

                        out_name = f"{base_name}_split{split_idx:02d}.jpg"
                        out_path = os.path.join(output_dir, out_name)

                        # Resume: skip if output exists
                        if os.path.isfile(out_path):
                            resumed += 1
                            split_idx += 1
                            total_outputs += 1
                            continue

                        out_img = equirect_to_rectilinear(img, yaw, pitch, fov, resolution)
                        out_img.save(out_path, "JPEG", quality=95)

                        # Mask propagation
                        if mask_img and masks_output_dir:
                            mask_crop = equirect_to_rectilinear(mask_img, yaw, pitch, fov, resolution)
                            mask_crop_name = f"{base_name}_split{split_idx:02d}.png"
                            mask_crop.save(os.path.join(masks_output_dir, mask_crop_name))

                        total_outputs += 1
                        split_idx += 1

            update_progress("split", len(images), len(images), "Done!", True)

            # Write rig_config.json
            if project_dir:
                rig_config = {
                    "num_splits": num_splits,
                    "pitch_rings": pitch_rings,
                    "fov_deg": fov,
                    "yaw_offset_deg": yaw_offset,
                    "cameras": rig_cameras,
                }
                rig_path = os.path.join(project_dir, "rig_config.json")
                with open(rig_path, "w") as f:
                    json.dump(rig_config, f, indent=2)

            return {
                "success": True,
                "output_folder": output_dir,
                "images_processed": len(images),
                "total_outputs": total_outputs,
                "resumed": resumed,
                "engine": "numpy"
            }
        except Exception as e:
            update_progress("split", 0, 0, str(e), True)
            return {"success": False, "error": str(e)}

    def handle_combine_frames(self, data):
        selected_folder = data.get("path", "").strip()

        if not selected_folder or not os.path.isdir(selected_folder):
            return {"success": False, "error": f"Folder not found: {selected_folder}"}

        image_extensions = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}

        # Detect flat split files (image_NNNN_splitNN.ext)
        split_pattern = re.compile(r"^(.+?)_split(\d+)(\.\w+)$")
        all_files = sorted([
            f for f in os.listdir(selected_folder)
            if Path(f).suffix.lower() in image_extensions
            and os.path.isfile(os.path.join(selected_folder, f))
        ])
        split_files = [f for f in all_files if split_pattern.match(f)]

        if split_files:
            # Flat split format from our numpy splitter
            # Group by base name (e.g. image_0001) and interleave
            from collections import OrderedDict
            groups = OrderedDict()
            for f in split_files:
                m = split_pattern.match(f)
                base, split_idx = m.group(1), int(m.group(2))
                if base not in groups:
                    groups[base] = []
                groups[base].append((split_idx, f))

            # Sort splits within each group
            for base in groups:
                groups[base].sort(key=lambda x: x[0])

            parent_dir = os.path.dirname(selected_folder)
            folder_name = os.path.basename(selected_folder)
            output_folder = os.path.join(parent_dir, f"{folder_name}_sequence")
            os.makedirs(output_folder, exist_ok=True)

            total_combined = 0
            seq_num = 1
            for base in groups:
                for _, filename in groups[base]:
                    src = os.path.join(selected_folder, filename)
                    dst = os.path.join(output_folder, f"frame_{seq_num:06d}.jpg")
                    shutil.copy2(src, dst)
                    total_combined += 1
                    seq_num += 1

            return {"success": True, "output_folder": output_folder, "total_frames": total_combined}

        # Fallback: subfolder-based format (AliceVision rig output)
        rig_path = os.path.join(selected_folder, "rig")
        if os.path.isdir(rig_path):
            input_folder = rig_path
        elif os.path.basename(selected_folder) == "rig":
            input_folder = selected_folder
        else:
            input_folder = selected_folder

        subfolders = sorted([
            d for d in os.listdir(input_folder)
            if os.path.isdir(os.path.join(input_folder, d))
        ])

        if not subfolders:
            return {"success": False, "error": "No split images or subfolders found. Select the split output folder from Step 2."}

        try:
            parent_dir = os.path.dirname(input_folder)
            folder_name = os.path.basename(selected_folder)
            output_folder = os.path.join(parent_dir, f"{folder_name}_sequence")
            os.makedirs(output_folder, exist_ok=True)

            max_frames = 0
            for sf in subfolders:
                sf_path = os.path.join(input_folder, sf)
                files = sorted([f for f in os.listdir(sf_path) if os.path.isfile(os.path.join(sf_path, f))])
                max_frames = max(max_frames, len(files))

            total_combined = 0
            seq_num = 1
            for i in range(max_frames):
                for sf in subfolders:
                    sf_path = os.path.join(input_folder, sf)
                    files = sorted([f for f in os.listdir(sf_path) if os.path.isfile(os.path.join(sf_path, f))])
                    if i < len(files):
                        src = os.path.join(sf_path, files[i])
                        dst = os.path.join(output_folder, f"frame_{seq_num:06d}.jpg")
                        shutil.copy2(src, dst)
                        total_combined += 1
                        seq_num += 1

            return {"success": True, "output_folder": output_folder, "total_frames": total_combined}
        except Exception as e:
            return {"success": False, "error": str(e)}

    def handle_list_frames(self, data):
        """List image files in a directory."""
        path = data.get("path", "").strip()
        if not path or not os.path.isdir(path):
            return {"success": False, "error": "Directory not found"}
        exts = {".jpg", ".jpeg", ".png"}
        frames = sorted([f for f in os.listdir(path) if Path(f).suffix.lower() in exts])
        return {"success": True, "frames": frames, "count": len(frames)}

    def handle_run_colmap(self, data):
        """Run COLMAP SfM pipeline on the project workspace."""
        project_dir = data.get("project_dir", "").strip()
        quality = data.get("quality", "standard")
        print(f"[step4] handle_run_colmap project_dir={project_dir!r} quality={quality!r}", flush=True)

        if not project_dir or not os.path.isdir(project_dir):
            return {"success": False, "error": "Project directory not found"}

        images_dir = os.path.join(project_dir, "images")
        masks_dir = os.path.join(project_dir, "masks")
        sparse_dir = os.path.join(project_dir, "sparse")
        db_path = os.path.join(project_dir, "database.db")
        manifest_path = os.path.join(project_dir, "manifest.json")

        if not os.path.isdir(images_dir):
            return {"success": False, "error": "images/ directory not found. Run split step first."}

        # Detect COLMAP
        colmap_bin = shutil.which("colmap")
        has_pycolmap = False
        try:
            import pycolmap
            has_pycolmap = True
        except ImportError:
            pass

        if not colmap_bin and not has_pycolmap:
            return {
                "success": False,
                "error": "COLMAP not found. Install with: brew install colmap (or pip install pycolmap)"
            }

        # Image list hash for resume validation
        image_list = sorted(os.listdir(images_dir))
        image_hash = hashlib.md5("".join(image_list).encode()).hexdigest()

        # Check manifest for resume
        resume_from = None
        if os.path.isfile(manifest_path):
            try:
                with open(manifest_path) as f:
                    manifest = json.load(f)
                if manifest.get("image_hash") != image_hash:
                    return {
                        "success": False,
                        "error": "Images changed since last COLMAP run. Delete database.db and sparse/ to start over, or re-run split."
                    }
                resume_from = manifest.get("last_stage")
            except Exception:
                pass

        # Save manifest
        os.makedirs(sparse_dir, exist_ok=True)

        # Read rig config to get num_splits for sequential overlap
        rig_path = os.path.join(project_dir, "rig_config.json")
        num_splits = 8
        if os.path.isfile(rig_path):
            try:
                with open(rig_path) as f:
                    num_splits = json.load(f).get("num_splits", 8)
            except Exception:
                pass

        # Quality presets
        # Sequential overlap covers all 7 same-timestamp rig views (num_splits-1)
        # plus ~9 next-timestamp views — strong local connectivity.
        seq_overlap = num_splits + 8
        if quality == "fast":
            match_type = "sequential"
            extra_extract = ["--ImageReader.single_camera", "1",
                           "--SiftExtraction.max_image_size", "1000"]
            extra_match = ["--SequentialMatching.overlap", str(seq_overlap)]
        elif quality == "high":
            match_type = "exhaustive"
            extra_extract = ["--SiftExtraction.max_image_size", "4000"]
            extra_match = []
        else:
            # default "standard" — sequential + vocab-tree loop closure.
            # Loop closure catches cross-trajectory revisits (operator walking
            # past their own viewpoint, hallway returns, doorways crossed twice)
            # that pure sequential matching misses. Empirically transforms a
            # fragmented 7-submodel run into 1-2 unified models on building
            # walkthroughs.
            match_type = "sequential"
            extra_extract = []
            try:
                vocab_path = ensure_vocab_tree()
                extra_match = [
                    "--SequentialMatching.overlap", str(seq_overlap),
                    "--SequentialMatching.loop_detection", "1",
                    "--SequentialMatching.loop_detection_period", "8",
                    "--SequentialMatching.loop_detection_num_images", "30",
                    "--SequentialMatching.vocab_tree_path", vocab_path,
                ]
            except Exception as e:
                print(f"[step4] WARN failed to provision vocab tree: {e}; "
                      f"falling back to sequential without loop detection", flush=True)
                extra_match = ["--SequentialMatching.overlap", str(seq_overlap)]

        # Check for masks — COLMAP expects mask files with same name as image but .png
        # and pixel value 0 = ignore, 255 = use (inverted from our convention)
        mask_args = []
        try:
            has_masks = os.path.isdir(masks_dir) and len(os.listdir(masks_dir)) > 0
            if has_masks:
                # Our masks: 255 = masked (operator/nadir), 0 = unmasked
                # COLMAP expects: 0 = ignore, 255 = keep (white = use for features)
                # Invert masks into a COLMAP-compatible directory
                colmap_masks_dir = os.path.join(project_dir, "masks_colmap")
                os.makedirs(colmap_masks_dir, exist_ok=True)
                mask_files = [mf for mf in os.listdir(masks_dir) if mf.endswith(".png")]
                print(f"[step4] inverting {len(mask_files)} masks into {colmap_masks_dir}", flush=True)
                ok = 0
                skipped = 0
                for mf in mask_files:
                    src = os.path.join(masks_dir, mf)
                    dst = os.path.join(colmap_masks_dir, Path(mf).stem + ".jpg.png")
                    if os.path.isfile(dst):
                        ok += 1
                        continue
                    try:
                        m = np.array(Image.open(src).convert("L"), dtype=np.uint8)
                        inverted = (255 - m).astype(np.uint8)
                        Image.fromarray(inverted, mode="L").save(dst)
                        ok += 1
                    except Exception as e:
                        skipped += 1
                        print(f"[step4] WARN skipping mask {mf}: {e}", flush=True)
                print(f"[step4] mask inversion done: ok={ok} skipped={skipped}", flush=True)
                mask_args = ["--ImageReader.mask_path", colmap_masks_dir]
        except Exception as e:
            import traceback
            traceback.print_exc()
            return {"success": False, "error": f"Mask preparation failed: {e}"}

        stages = ["extraction", "matching", "mapping"]
        start_idx = stages.index(resume_from) + 1 if resume_from in stages else 0

        try:
            if colmap_bin:
                # Feature extraction
                if start_idx <= 0:
                    cmd = [colmap_bin, "feature_extractor",
                           "--database_path", db_path,
                           "--image_path", images_dir] + mask_args + extra_extract
                    print(f"[step4] feature_extractor: {' '.join(cmd)}", flush=True)
                    r = subprocess.run(cmd, capture_output=True, text=True, timeout=7200)
                    if r.returncode != 0:
                        print(f"[step4] feature_extractor stderr:\n{r.stderr}", flush=True)
                        return {"success": False, "error": f"Feature extraction failed: {r.stderr[-300:]}"}
                    with open(manifest_path, "w") as f:
                        json.dump({"image_hash": image_hash, "last_stage": "extraction"}, f)
                    print(f"[step4] feature_extractor done", flush=True)

                # Matching
                if start_idx <= 1:
                    if match_type == "sequential":
                        cmd = [colmap_bin, "sequential_matcher",
                               "--database_path", db_path] + extra_match
                    else:
                        cmd = [colmap_bin, "exhaustive_matcher",
                               "--database_path", db_path]
                    print(f"[step4] {match_type}_matcher: {' '.join(cmd)}", flush=True)
                    r = subprocess.run(cmd, capture_output=True, text=True, timeout=14400)
                    if r.returncode != 0:
                        print(f"[step4] {match_type}_matcher stderr:\n{r.stderr}", flush=True)
                        return {"success": False, "error": f"Matching failed: {r.stderr[-300:]}"}
                    with open(manifest_path, "w") as f:
                        json.dump({"image_hash": image_hash, "last_stage": "matching"}, f)
                    print(f"[step4] {match_type}_matcher done", flush=True)

                # Mapping
                if start_idx <= 2:
                    cmd = [colmap_bin, "mapper",
                           "--database_path", db_path,
                           "--image_path", images_dir,
                           "--output_path", sparse_dir]
                    print(f"[step4] mapper: {' '.join(cmd)}", flush=True)
                    r = subprocess.run(cmd, capture_output=True, text=True, timeout=14400)
                    if r.returncode != 0:
                        print(f"[step4] mapper stderr:\n{r.stderr}", flush=True)
                        return {"success": False, "error": f"Mapping failed: {r.stderr[-300:]}"}
                    with open(manifest_path, "w") as f:
                        json.dump({"image_hash": image_hash, "last_stage": "mapping"}, f)
                    print(f"[step4] mapper done", flush=True)

                return {
                    "success": True,
                    "sparse_dir": sparse_dir,
                    "message": f"COLMAP SfM complete. Sparse reconstruction in sparse/. Quality: {quality}."
                        + (f" Resumed from {resume_from}." if resume_from else "")
                        + (" Masks applied." if has_masks else ""),
                }
            else:
                return {"success": False, "error": "pycolmap CLI wrapper not yet implemented. Install colmap binary."}
        except subprocess.TimeoutExpired:
            return {"success": False, "error": "COLMAP timed out"}
        except Exception as e:
            import traceback
            traceback.print_exc()
            return {"success": False, "error": str(e)}

    def handle_launch_splat(self, data):
        """Launch Gaussian splat training tool."""
        project_dir = data.get("project_dir", "").strip()
        sparse_dir = data.get("sparse_dir", "").strip()
        custom_tool = data.get("custom_tool", "").strip()

        if not sparse_dir or not os.path.isdir(sparse_dir):
            return {"success": False, "error": "Sparse reconstruction not found. Run COLMAP first."}

        # Find the largest sub-model (COLMAP creates sparse/0/, sparse/1/, etc.)
        # If sparse_dir contains cameras.bin directly, use it as-is
        if not os.path.isfile(os.path.join(sparse_dir, "cameras.bin")):
            sub_models = [d for d in os.listdir(sparse_dir)
                          if os.path.isdir(os.path.join(sparse_dir, d))
                          and os.path.isfile(os.path.join(sparse_dir, d, "cameras.bin"))]
            if sub_models:
                # Pick largest by directory size
                largest = max(sub_models,
                    key=lambda d: sum(os.path.getsize(os.path.join(sparse_dir, d, f))
                                      for f in os.listdir(os.path.join(sparse_dir, d))
                                      if os.path.isfile(os.path.join(sparse_dir, d, f))))
                sparse_dir = os.path.join(sparse_dir, largest)

        # Ensure images are accessible from the sparse model directory
        # Many splat tools expect an 'images/' folder relative to the model
        images_dir = os.path.join(project_dir, "images") if project_dir else ""
        if images_dir and os.path.isdir(images_dir):
            link_path = os.path.join(sparse_dir, "images")
            if not os.path.exists(link_path):
                try:
                    os.symlink(images_dir, link_path)
                except OSError:
                    pass

        # Detect available tools
        tools = {}
        for name in ["brush_cli", "brush", "opensplat", "gsplat"]:
            path = shutil.which(name)
            if path:
                tools[name] = path

        if custom_tool:
            if os.path.isfile(custom_tool):
                tools["custom"] = custom_tool
            else:
                return {"success": False, "error": f"Custom tool not found: {custom_tool}"}

        if not tools:
            return {
                "success": False,
                "error": "No Gaussian splat tools found. Install one of: brush_cli, opensplat, gsplat. Or provide a custom path."
            }

        # Pick the first available tool
        tool_name = list(tools.keys())[0]
        tool_path = tools[tool_name]

        # Launch training (non-blocking)
        images_dir = os.path.join(project_dir, "images") if project_dir else ""
        try:
            if tool_name in ("opensplat", "custom"):
                cmd = [tool_path, sparse_dir]
            elif tool_name == "brush_cli":
                cmd = [tool_path, "--colmap-path", sparse_dir]
            elif tool_name == "brush":
                cmd = [tool_path, "--with-viewer", sparse_dir]
            elif tool_name == "gsplat":
                cmd = [tool_path, sparse_dir]
            else:
                cmd = [tool_path, sparse_dir]

            # Force Metal GPU backend on macOS to avoid CPU-only training
            env = os.environ.copy()
            if sys.platform == "darwin":
                env["WGPU_BACKEND"] = "metal"

            subprocess.Popen(cmd, env=env)
            return {
                "success": True,
                "tool": tool_name,
                "message": f"Launched {tool_name} training. When complete, open the .ply output in SuperSplat.",
                "available_tools": list(tools.keys()),
            }
        except Exception as e:
            return {"success": False, "error": str(e)}

    def handle_install_brush(self, data):
        """Auto-install Brush Gaussian splat trainer from source."""
        # Check if Rust/Cargo is available
        cargo = shutil.which("cargo")
        if not cargo:
            # Try to install Rust via rustup
            rustup = shutil.which("rustup")
            if not rustup:
                try:
                    update_progress("install-brush", 0, 3, "Installing Rust toolchain...")
                    result = subprocess.run(
                        ["bash", "-c", "curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y"],
                        capture_output=True, text=True, timeout=300
                    )
                    if result.returncode != 0:
                        return {"success": False, "error": f"Failed to install Rust: {result.stderr}"}
                    # Update PATH for this process
                    cargo_bin = os.path.expanduser("~/.cargo/bin")
                    os.environ["PATH"] = cargo_bin + ":" + os.environ.get("PATH", "")
                    cargo = os.path.join(cargo_bin, "cargo")
                except Exception as e:
                    return {"success": False, "error": f"Failed to install Rust: {e}"}
            else:
                try:
                    subprocess.run([rustup, "default", "stable"], capture_output=True, timeout=120)
                    cargo = os.path.expanduser("~/.cargo/bin/cargo")
                except Exception:
                    pass

        if not cargo or not os.path.isfile(cargo):
            return {"success": False, "error": "Cargo not found. Install Rust from https://rustup.rs"}

        # Clone Brush into ~/brush if not already there
        brush_dir = os.path.expanduser("~/brush")
        if not os.path.isdir(brush_dir):
            update_progress("install-brush", 1, 3, "Cloning Brush repository...")
            try:
                result = subprocess.run(
                    ["git", "clone", "https://github.com/ArthurBrussee/brush.git", brush_dir],
                    capture_output=True, text=True, timeout=300
                )
                if result.returncode != 0:
                    return {"success": False, "error": f"Failed to clone Brush: {result.stderr}"}
            except Exception as e:
                return {"success": False, "error": f"Failed to clone Brush: {e}"}

        # Build and install
        update_progress("install-brush", 2, 3, "Building Brush (this takes a few minutes)...")
        try:
            result = subprocess.run(
                [cargo, "install", "--path", os.path.join(brush_dir, "crates", "brush-cli")],
                capture_output=True, text=True, timeout=900,
                cwd=brush_dir
            )
            if result.returncode != 0:
                return {"success": False, "error": f"Build failed: {result.stderr[-500:]}"}
        except subprocess.TimeoutExpired:
            return {"success": False, "error": "Build timed out (>15 min). Try running manually: cd ~/brush && cargo install --path crates/brush-cli"}
        except Exception as e:
            return {"success": False, "error": f"Build failed: {e}"}

        # Verify installation
        brush_path = shutil.which("brush") or os.path.expanduser("~/.cargo/bin/brush")
        if os.path.isfile(brush_path):
            update_progress("install-brush", 3, 3, "Brush installed successfully!", done=True)
            return {"success": True, "message": f"Brush installed at {brush_path}. You can now launch training."}
        else:
            return {"success": False, "error": "Build completed but brush binary not found. Check ~/.cargo/bin/"}

    def handle_open_folder(self, data):
        folder = data.get("path", "")
        if folder and os.path.isdir(folder):
            subprocess.Popen(["open", folder])
            return {"success": True}
        return {"success": False, "error": "Folder not found"}


def main():
    import socketserver

    class ThreadedServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
        daemon_threads = True

    server = ThreadedServer((HOST, PORT), ToolkitHandler)
    print(f"\n  Portable 360 Toolkit")
    print(f"  Running at http://{HOST}:{PORT}")
    print(f"  Press Ctrl+C to stop\n")

    webbrowser.open(f"http://{HOST}:{PORT}")

    def shutdown(sig, frame):
        print("\n  Shutting down...")
        server.shutdown()
        sys.exit(0)

    signal.signal(signal.SIGINT, shutdown)
    signal.signal(signal.SIGTERM, shutdown)

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n  Shutting down...")
        server.shutdown()


if __name__ == "__main__":
    main()

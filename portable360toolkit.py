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

import numpy as np
from PIL import Image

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
</style>
</head>
<body>
<div class="container">
  <header>
    <h1>Portable 360 Toolkit</h1>
    <p>360 video &rarr; frames &rarr; split perspectives &rarr; ready for photogrammetry</p>
  </header>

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

    <div class="settings">
      <div class="setting">
        <label>Frames per second</label>
        <input type="number" id="fps" value="1" min="1" max="30">
      </div>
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

  <!-- STEP 2: Split 360 Images -->
  <div class="step" id="step2">
    <div class="step-header">
      <div class="step-num">2</div>
      <div>
        <div class="step-title">Split 360 Images</div>
        <div class="step-desc">Convert equirectangular frames into perspective views</div>
      </div>
    </div>

    <div class="drop-zone" id="dz-folder" onclick="browseFolder('split')">
      <span class="dz-icon">&#127758;</span>
      <span class="dz-label">Click to select folder with 360 images</span>
      <span class="dz-path" id="dz-folder-path"></span>
      <span class="dz-hint">Opens native Finder folder picker</span>
    </div>

    <div class="settings">
      <div class="setting">
        <label>Splits</label>
        <input type="number" id="splits" value="8" min="2" max="24">
      </div>
      <div class="setting">
        <label>Resolution</label>
        <input type="number" id="resolution" value="1200" min="100">
      </div>
      <div class="setting">
        <label>FOV</label>
        <input type="number" id="fov" value="100" min="30" max="180">
      </div>
    </div>

    <div class="actions">
      <button class="btn btn-run" id="btn-split" onclick="splitImages()">Split Images</button>
      <button class="btn btn-open" id="btn-open2" onclick="openFolder('step2')" style="display:none">Open in Finder</button>
      <button class="btn btn-next" id="btn-next2" onclick="feedStep3()" style="display:none">Use in Step 3 &rarr;</button>
    </div>

    <div class="progress-area" id="progress2">
      <div class="progress-bar-bg"><div class="progress-bar-fill" id="fill2"></div></div>
      <div class="progress-text" id="ptext2">Splitting images...</div>
    </div>
    <div class="status-msg" id="status2"></div>
  </div>

  <div class="connector">&darr;</div>

  <!-- STEP 3: Combine Sequences -->
  <div class="step" id="step3">
    <div class="step-header">
      <div class="step-num">3</div>
      <div>
        <div class="step-title">Combine Sequences</div>
        <div class="step-desc">Interleave split views into a flat image sequence for Postshot / Meshroom</div>
      </div>
    </div>

    <div class="drop-zone" id="dz-combine" onclick="browseFolder('combine')">
      <span class="dz-icon">&#128247;</span>
      <span class="dz-label">Click to select folder with split output</span>
      <span class="dz-path" id="dz-combine-path"></span>
      <span class="dz-hint">Opens native Finder folder picker</span>
    </div>

    <div class="actions">
      <button class="btn btn-run" id="btn-combine" onclick="combineFrames()">Create Sequence</button>
      <button class="btn btn-open" id="btn-open3" onclick="openFolder('step3')" style="display:none">Open in Finder</button>
    </div>

    <div class="progress-area" id="progress3">
      <div class="progress-bar-bg"><div class="progress-bar-fill indeterminate" id="fill3"></div></div>
      <div class="progress-text" id="ptext3">Combining frames...</div>
    </div>
    <div class="status-msg" id="status3"></div>
  </div>
</div>

<script>
const state = {
  videoPath: '',
  step1Output: '',
  step2Output: '',
  step3Output: ''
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
  el.textContent = msg;
  el.className = 'status-msg ' + type;
}

function clearStatus(step) {
  document.getElementById('status' + step).className = 'status-msg';
}

function showProgress(step, show) {
  document.getElementById('progress' + step).className = show ? 'progress-area active' : 'progress-area';
}

function setProgress(step, pct, text) {
  const fill = document.getElementById('fill' + step);
  fill.style.width = pct + '%';
  fill.className = 'progress-bar-fill';
  document.getElementById('ptext' + step).textContent = text;
}

function markStepDone(step) {
  document.getElementById('step' + step).className = 'step done';
}

function activateStep(step) {
  document.getElementById('step' + step).className = 'step active';
}

// --- File/Folder Pickers ---

async function browseFile() {
  clearStatus(1);
  const result = await api('/api/pick-file', {});
  if (result.path) {
    state.videoPath = result.path;
    document.getElementById('dz-video').className = 'drop-zone has-file';
    document.getElementById('dz-video-path').textContent = result.path;
    document.querySelector('#dz-video .dz-label').textContent = result.path.split('/').pop();
  }
}

async function browseFolder(target) {
  const step = target === 'split' ? 2 : 3;
  clearStatus(step);
  const prompt = target === 'split'
    ? 'Select folder with 360 images'
    : 'Select folder with split output';
  const result = await api('/api/pick-folder', {prompt});
  if (result.path) {
    if (target === 'split') {
      document.getElementById('dz-folder').className = 'drop-zone has-file';
      document.getElementById('dz-folder-path').textContent = result.path;
      document.querySelector('#dz-folder .dz-label').textContent = result.path.split('/').pop();
      state.step1Output = result.path;
    } else {
      document.getElementById('dz-combine').className = 'drop-zone has-file';
      document.getElementById('dz-combine-path').textContent = result.path;
      document.querySelector('#dz-combine .dz-label').textContent = result.path.split('/').pop();
      state.step2Output = result.path;
    }
  }
}

// --- Auto-chain helpers ---

function feedStep2() {
  if (!state.step1Output) return;
  activateStep(2);
  document.getElementById('dz-folder').className = 'drop-zone has-file';
  document.getElementById('dz-folder-path').textContent = state.step1Output;
  document.querySelector('#dz-folder .dz-label').textContent = state.step1Output.split('/').pop();
  document.getElementById('step2').scrollIntoView({behavior: 'smooth', block: 'center'});
}

function feedStep3() {
  if (!state.step2Output) return;
  activateStep(3);
  document.getElementById('dz-combine').className = 'drop-zone has-file';
  document.getElementById('dz-combine-path').textContent = state.step2Output;
  document.querySelector('#dz-combine .dz-label').textContent = state.step2Output.split('/').pop();
  document.getElementById('step3').scrollIntoView({behavior: 'smooth', block: 'center'});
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
    markStepDone(1);
    document.getElementById('btn-open1').style.display = '';
    document.getElementById('btn-next1').style.display = '';
    setStatus(1, result.frame_count + ' frames extracted successfully.', 'success');
  } else {
    setStatus(1, result.error, 'error');
  }
}

async function splitImages() {
  const folder = document.getElementById('dz-folder-path').textContent.trim();
  if (!folder) { setStatus(2, 'Select a folder first.', 'error'); return; }

  const splits = parseInt(document.getElementById('splits').value) || 8;
  const resolution = parseInt(document.getElementById('resolution').value) || 1200;
  const fov = parseInt(document.getElementById('fov').value) || 100;

  document.getElementById('btn-split').disabled = true;
  showProgress(2, true);
  clearStatus(2);
  setProgress(2, 0, 'Starting split...');

  // Poll progress
  const pollId = setInterval(async () => {
    const p = await api('/api/progress', {});
    if (p.total > 0) {
      const pct = Math.round((p.current / p.total) * 100);
      setProgress(2, pct, p.message);
    }
  }, 1000);

  const result = await api('/api/split-360', {path: folder, splits, resolution, fov});
  clearInterval(pollId);
  showProgress(2, false);
  document.getElementById('btn-split').disabled = false;

  if (result.success) {
    state.step2Output = result.output_folder;
    markStepDone(2);
    document.getElementById('btn-open2').style.display = '';
    document.getElementById('btn-next2').style.display = '';
    const engine = result.engine ? ' [' + result.engine + ']' : '';
    setStatus(2, result.images_processed + ' images \u00d7 ' + splits + ' splits = ' + result.total_outputs + ' perspective views created.' + engine, 'success');
  } else {
    setStatus(2, result.error, 'error');
  }
}

async function combineFrames() {
  const folder = document.getElementById('dz-combine-path').textContent.trim();
  if (!folder) { setStatus(3, 'Select a folder first.', 'error'); return; }

  document.getElementById('btn-combine').disabled = true;
  showProgress(3, true);
  clearStatus(3);

  const result = await api('/api/combine-frames', {path: folder});
  showProgress(3, false);
  document.getElementById('btn-combine').disabled = false;

  if (result.success) {
    state.step3Output = result.output_folder;
    markStepDone(3);
    document.getElementById('btn-open3').style.display = '';
    setStatus(3, result.total_frames + ' frames combined. Ready for Postshot / Meshroom / Reality Capture.', 'success');
  } else {
    setStatus(3, result.error, 'error');
  }
}

function openFolder(step) {
  const path = step === 'step1' ? state.step1Output
             : step === 'step2' ? state.step2Output
             : state.step3Output;
  if (path) api('/api/open-folder', {path});
}
</script>
</body>
</html>"""


# --- HTTP Handler ---

class ToolkitHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass

    def do_GET(self):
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
            "/api/extract-frames": self.handle_extract_frames,
            "/api/split-360": self.handle_split_360,
            "/api/combine-frames": self.handle_combine_frames,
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
        return {"path": path}

    def handle_pick_folder(self, data):
        prompt = data.get("prompt", "Select a folder")
        path = pick_folder(prompt)
        return {"path": path}

    def handle_progress(self, data):
        with progress_lock:
            return dict(progress_state)

    def handle_extract_frames(self, data):
        video_path = data.get("path", "").strip()
        fps = data.get("fps", 1)

        if not video_path or not os.path.isfile(video_path):
            return {"success": False, "error": f"Video file not found: {video_path}"}

        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            return {"success": False, "error": "ffmpeg not found. Install with: brew install ffmpeg"}

        input_dir = os.path.dirname(video_path)
        video_name = Path(video_path).stem
        output_dir = os.path.join(input_dir, f"{video_name}_{fps}fps")
        os.makedirs(output_dir, exist_ok=True)
        output_pattern = os.path.join(output_dir, "image_%04d.jpg")

        try:
            result = subprocess.run(
                [ffmpeg, "-i", video_path, "-vf", f"fps={fps}", "-qscale:v", "1", output_pattern],
                capture_output=True, text=True, timeout=600
            )
            if result.returncode != 0:
                return {"success": False, "error": result.stderr[-500:] if result.stderr else "FFmpeg failed"}

            frame_count = len([f for f in os.listdir(output_dir) if f.endswith(".jpg")])
            return {"success": True, "output_folder": output_dir, "frame_count": frame_count}
        except subprocess.TimeoutExpired:
            return {"success": False, "error": "FFmpeg timed out (10 min limit)"}
        except Exception as e:
            return {"success": False, "error": str(e)}

    def handle_split_360(self, data):
        input_dir = data.get("path", "").strip()
        num_splits = data.get("splits", 8)
        resolution = data.get("resolution", 1200)
        fov = data.get("fov", 100)

        if not input_dir or not os.path.isdir(input_dir):
            return {"success": False, "error": f"Folder not found: {input_dir}"}

        image_extensions = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}
        # Filter out already-split files to prevent double-splitting
        images = sorted([
            f for f in os.listdir(input_dir)
            if Path(f).suffix.lower() in image_extensions
            and "_split" not in f
        ])

        if not images:
            # Check if there are split files but no originals (user pointed at output)
            all_images = [f for f in os.listdir(input_dir)
                if Path(f).suffix.lower() in image_extensions]
            if all_images and all(("_split" in f) for f in all_images):
                return {"success": False, "error": "This folder contains already-split images. Select the original frames folder instead."}
            return {"success": False, "error": "No images found in the specified folder"}

        parent_dir = os.path.dirname(input_dir)
        folder_name = os.path.basename(input_dir)
        prefix = folder_name.split("_")[0] if "_" in folder_name else folder_name
        output_dir = os.path.join(parent_dir, f"{prefix}_{num_splits}splits_{fov}FOV")

        # Guard: never write output into the same directory as input
        if os.path.normpath(output_dir) == os.path.normpath(input_dir):
            output_dir = os.path.join(parent_dir, f"{folder_name}_resplit_{num_splits}x{fov}")

        os.makedirs(output_dir, exist_ok=True)

        # Try Docker AliceVision first (re-check in case image was pulled since startup)
        global HAS_ALICE_DOCKER
        HAS_ALICE_DOCKER = docker_image_available()

        if HAS_ALICE_DOCKER:
            update_progress("split", 0, 1, "Running AliceVision via Docker...", False)
            success, msg = split_360_docker(input_dir, output_dir, num_splits, resolution, fov)
            if success:
                total_outputs = len([f for f in os.listdir(output_dir)
                    if Path(f).suffix.lower() in image_extensions])
                update_progress("split", 1, 1, "Done! (AliceVision Docker)", True)
                return {
                    "success": True,
                    "output_folder": output_dir,
                    "images_processed": len(images),
                    "total_outputs": total_outputs,
                    "engine": "AliceVision (Docker)"
                }
            else:
                # Fall through to numpy if Docker fails
                print(f"  Docker AliceVision failed: {msg}, falling back to numpy")

        # Fallback: numpy vectorized split
        total_outputs = 0
        update_progress("split", 0, len(images), "Splitting with numpy...", False)

        try:
            for idx, img_file in enumerate(images):
                update_progress("split", idx, len(images),
                    f"Splitting {img_file} ({idx+1}/{len(images)})")
                img_path = os.path.join(input_dir, img_file)
                results = split_360_image(img_path, output_dir, num_splits, resolution, fov)
                total_outputs += len(results)

            update_progress("split", len(images), len(images), "Done!", True)

            return {
                "success": True,
                "output_folder": output_dir,
                "images_processed": len(images),
                "total_outputs": total_outputs,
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

    def handle_open_folder(self, data):
        folder = data.get("path", "")
        if folder and os.path.isdir(folder):
            subprocess.Popen(["open", folder])
            return {"success": True}
        return {"success": False, "error": "Folder not found"}


def main():
    server = http.server.HTTPServer((HOST, PORT), ToolkitHandler)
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

#!/usr/bin/env bash
# =============================================================================
# COLMAP SfM for 360 perspective crops — DGX / CUDA build
# Produces ONE connected model (the whole point: stop the fragmentation).
# Implements the fixes from docs/GAUSSIAN_SPLAT_RUNBOOK.md:
#   - single SHARED camera (not one-per-image)         [root cause #2]
#   - correct focal length initialized from crop FOV   [root cause #1]
#   - sequential + loop-closure matching               [root cause #3]
#   - GPU SIFT (works on CUDA; on Mac it must be CPU)
#
# Usage:
#   ./colmap_360_dgx.sh <IMAGE_DIR> <OUTPUT_DIR> [MASK_DIR] [VOCAB_TREE.bin]
#
# Example:
#   ./colmap_360_dgx.sh ~/floor1/images ~/floor1_colmap_2026-07-22 ~/floor1/masks ~/vocab_tree_flickr100K_words256K.bin
# =============================================================================
set -euo pipefail

IMAGES="${1:?usage: IMAGE_DIR OUTPUT_DIR [MASK_DIR] [VOCAB_TREE]}"
OUT="${2:?output dir required}"
MASKS="${3:-}"
VOCAB="${4:-}"

# ---- CONFIG: set these to match how the crops were generated -----------------
CROP_W=1200          # perspective crop width  (px)
CROP_H=1200          # perspective crop height (px)
FOV_DEG=100          # horizontal FOV used in the equirect->perspective split
# -----------------------------------------------------------------------------

DB="$OUT/database.db"
SPARSE="$OUT/sparse"
mkdir -p "$SPARSE"

# Correct focal from crop geometry:  f_px = (W/2) / tan(FOV/2)
# (1200px @100deg -> ~503.5px. The old runs wrongly init'd ~1440 = 186% off.)
F=$(python3 -c "import math;print(round((${CROP_W}/2)/math.tan(math.radians(${FOV_DEG})/2),3))")
CX=$(python3 -c "print(${CROP_W}/2)")
CY=$(python3 -c "print(${CROP_H}/2)")
echo ">> Forcing shared OPENCV camera: fx=fy=$F cx=$CX cy=$CY  (${CROP_W}x${CROP_H} @${FOV_DEG}deg)"

# ---- 1. Feature extraction: GPU SIFT, ONE shared camera, correct intrinsics --
colmap feature_extractor \
  --database_path "$DB" \
  --image_path "$IMAGES" \
  ${MASKS:+--ImageReader.mask_path "$MASKS"} \
  --ImageReader.camera_model OPENCV \
  --ImageReader.single_camera 1 \
  --ImageReader.camera_params "$F,$F,$CX,$CY,0,0,0,0" \
  --SiftExtraction.use_gpu 1 \
  --SiftExtraction.estimate_affine_shape 1 \
  --SiftExtraction.domain_size_pooling 1

# ---- 2. Matching: sequential + loop closure (reconnects the walk) ------------
if [ -n "$VOCAB" ]; then
  colmap sequential_matcher \
    --database_path "$DB" \
    --SiftMatching.use_gpu 1 \
    --SequentialMatching.overlap 10 \
    --SequentialMatching.loop_detection 1 \
    --SequentialMatching.vocab_tree_path "$VOCAB"
else
  echo ">> WARNING: no vocab tree given -> loop closure OFF (walk may not reconnect)."
  echo ">> Download one: https://demuc.de/colmap/vocab_tree_flickr100K_words256K.bin"
  colmap sequential_matcher \
    --database_path "$DB" \
    --SiftMatching.use_gpu 1 \
    --SequentialMatching.overlap 10
fi

# ---- 3. Mapping --------------------------------------------------------------
colmap mapper \
  --database_path "$DB" \
  --image_path "$IMAGES" \
  --output_path "$SPARSE"

# ---- 4. Report: how many models, and % registered ---------------------------
echo ""
echo "================ RESULT ================"
NMODELS=$(ls -d "$SPARSE"/*/ 2>/dev/null | wc -l | tr -d ' ')
NIMG=$(ls "$IMAGES" | wc -l | tr -d ' ')
echo "input images: $NIMG   models produced: $NMODELS   (GOAL: 1 model, >=90% registered)"
for m in "$SPARSE"/*/; do
  echo "--- $m ---"
  colmap model_analyzer --path "$m" 2>&1 | grep -Ei 'Cameras|Images|Points|reprojection' || true
done
echo ""
echo ">> If you got MANY models or <90% registered: the walk still fragmented."
echo ">>   Try: raise --SequentialMatching.overlap, ensure vocab tree loop detection is ON,"
echo ">>   and confirm CROP_W/CROP_H/FOV_DEG above match your actual crops."
echo ">> When you have ONE good model, train it with Brush (see runbook section 3):"
echo ">>   brush --total-train-iters 30000 --export-every 5000 --ssim-weight 0.4 \\"
echo ">>         --lpips-loss-weight 0.1 --growth-stop-iter 20000 \\"
echo ">>         --export-path OUT --export-name model_export_{iter}.ply $SPARSE/0"

#!/usr/bin/env bash
# Download the model weights into weights/ (about 6.6 GB in total).
#
#   weights/3db-dinov3/model.ckpt, model_config.yaml   SAM 3D Body (DINOv3 backbone)
#   weights/assets/mhr_model.pt, lod*.fbx, ...          MHR body model, 4.5 GB
#
# The SAM 3D Body checkpoint is GATED on Hugging Face: request access at
# https://huggingface.co/facebook/sam-3d-body-dinov3 (you accept Meta's SAM
# License there), then `hf auth login` once. MHR's assets are a plain GitHub
# release, Apache 2.0, no account needed. The ViTDet person detector
# (~2.5 GB) is not fetched here: detectron2 downloads it into
# ~/.torch/iopath_cache/ the first time extract.py runs.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p weights

if [ -f weights/3db-dinov3/model.ckpt ]; then
    echo "SAM 3D Body checkpoint: already present"
else
    command -v hf >/dev/null || { echo "!! 'hf' not found: pip install huggingface_hub"; exit 1; }
    hf download facebook/sam-3d-body-dinov3 --local-dir weights/3db-dinov3 \
        || { echo "!! download refused: request access at https://huggingface.co/facebook/sam-3d-body-dinov3 and run 'hf auth login'"; exit 1; }
fi

if [ -f weights/assets/mhr_model.pt ]; then
    echo "MHR assets: already present"
else
    curl -L --fail -o weights/mhr_assets.zip \
        https://github.com/facebookresearch/MHR/releases/latest/download/assets.zip
    unzip -q -o weights/mhr_assets.zip -d weights/
    rm weights/mhr_assets.zip
fi

# the check that matters: both files the pipeline opens exist
ls -la weights/3db-dinov3/model.ckpt weights/assets/mhr_model.pt

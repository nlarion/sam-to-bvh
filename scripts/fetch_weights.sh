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
#
# Pinned like the submodules. The hashes are of the exact files every result
# in this repo was produced with, so a changed upload upstream stops here
# instead of quietly giving you different numbers:
#   - MHR assets: the v1.0.1 release, the one the MHR submodule (aaa8507,
#     v1.0.1-5) belongs to. Not releases/latest: MHR has shipped v1.1.0 to
#     v1.2.2 since (all byte-identical to v1.0.1 as of 2026-12-03, but nothing
#     promises the next one is).
#   - SAM 3D Body: Hugging Face shows a gated repo's revisions only to
#     logged-in users, so the checkpoint is pinned by its hash instead
#     (2,109,129,346 bytes, as the repo lists it).
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p weights

MHR_ZIP_URL=https://github.com/facebookresearch/MHR/releases/download/v1.0.1/assets.zip
MHR_ZIP_SHA256=e4f4f205cd87c0fa106577ba1de4fc763e4eb197c924461d2ef7e6944e9d6b94
MHR_PT_SHA256=352e271a6c42729c68554ceaea0c955e866970160c31e35506d782dc0f7377bc
CKPT_SHA256=b5a2f9d305dd02626b967aa2e86021fba07065df66ce7a7e00ffb9664f150abf

check() {   # check <file> <sha256>: prints the verdict, returns non-zero on a mismatch
    local got
    got=$(sha256sum "$1" | cut -d' ' -f1)
    if [ "$got" = "$2" ]; then
        echo "  ok        $1"
    else
        echo "  MISMATCH  $1"
        echo "            expected $2"
        echo "            got      $got"
        return 1
    fi
}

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
    curl -L --fail -o weights/mhr_assets.zip "$MHR_ZIP_URL"
    check weights/mhr_assets.zip "$MHR_ZIP_SHA256" \
        || { echo "!! MHR's v1.0.1 assets.zip changed upstream; not unpacking it"; exit 1; }
    unzip -q -o weights/mhr_assets.zip -d weights/
    rm weights/mhr_assets.zip
fi

# the check that matters: the two files the pipeline opens are the pinned ones
echo "verifying (sha256 of ~2.8 GB, a few seconds):"
fail=0
check weights/3db-dinov3/model.ckpt "$CKPT_SHA256" || fail=1
check weights/assets/mhr_model.pt "$MHR_PT_SHA256" || fail=1
if [ $fail -ne 0 ]; then
    echo "!! weights differ from the ones this repo was tested with."
    echo "   The pipeline may still run, but test_convert.py's bounds were set on these exact files."
    exit 1
fi
echo "weights OK"

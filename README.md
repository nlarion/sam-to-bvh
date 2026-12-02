# sam-to-bvh

**Phone video in, animation-ready BVH out.** Film yourself doing a move, run one
command, and get a Mixamo-named, T-pose-referenced BVH with real root motion
that drops onto any humanoid rig in Blender, Unity, Unreal or Godot.

<p align="center">
  <img src="docs/media/kick_001.gif" width="720" alt="a front kick: source video, extracted skeleton, retargeted character">
</p>

Each row below is one take: **the source video → the BVH this repo writes →
that BVH retargeted onto a rigged character**. No suit, no markers, one
ordinary phone camera.

| | |
|---|---|
| <img src="docs/media/jump_001.gif" width="420"> | <img src="docs/media/punch_001.gif" width="420"> |
| <img src="docs/media/boxjump_002.gif" width="420"> | <img src="docs/media/flex_001.gif" width="420"> |

> The characters in the right-hand panels come from the author's own
> photo-to-rigged-character pipeline (built around
> [UniRig](https://github.com/VAST-AI-Research/UniRig)); that part is not in
> this repo. Any Mixamo-style rig works: the BVH bone names are the Mixamo ones.

## What it does

```
video.mp4 ──ffmpeg──▶ frames ──SAM 3D Body──▶ per-joint rotations (MHR, 127 joints)
                                                   │
          BVH ◀── smooth ◀── root motion ◀── MHR → Mixamo retarget (numpy, no Blender)
```

Built on Meta's [SAM 3D Body](https://github.com/facebookresearch/sam-3d-body),
which predicts **joint rotations** directly, and the
[MHR](https://github.com/facebookresearch/MHR) body model. That is the key
difference from landmark-based approaches (MediaPipe and similar): those give
you points and leave you to guess the bone twist, and the guessing is where
they fall apart. This project replaced a year-long MediaPipe-to-BVH effort
that never converged.

What you get in the BVH:

- **Mixamo bone names, T-pose rest.** MHR rests in a hard A-pose; the BVH
  declares a T-pose reference so it retargets onto Mixamo/UniRig-style rigs
  without the arms riding 45° low (`--reference mhr` keeps MHR's own rest).
- **World root motion in metres.** Travel comes from the estimator's metric
  camera translation, then a gravity alignment stands the body upright and
  puts the planted foot on the floor, whatever the camera's tilt.
- **Temporal smoothing in rotation space**, with dropped-frame repair (a
  frame where the person detector misses is refilled, not snapped).
- **The right frame rate, always.** It is read from the video with ffprobe,
  never typed, because a wrong Frame Time silently breaks every speed and
  cadence downstream.
- **Optional fingers** (`--fingers`): 30 finger bones on top of the 22 body bones.

## Requirements

- Linux with an NVIDIA GPU. Developed on an RTX 3090 (24 GB): about 1.4 s
  per frame, so a 5-second clip takes a few minutes, a minute of which is
  loading the model.
- conda (or any Python 3.11 env), `ffmpeg` and `ffprobe` on `PATH`, `git`.
- A Hugging Face account, to accept Meta's licence for the SAM 3D Body
  checkpoint.

## Install

```bash
git clone --recursive https://github.com/<you>/sam-to-bvh.git
cd sam-to-bvh
# (cloned without --recursive?  git submodule update --init)

conda create -y -n sam3db python=3.11 && conda activate sam3db
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
pip install 'git+https://github.com/facebookresearch/detectron2.git@a1ce2f9' --no-build-isolation --no-deps
pip install -e ./MHR

# weights (~6.6 GB). Request access to the SAM 3D Body checkpoint first:
#   https://huggingface.co/facebook/sam-3d-body-dinov3   then:  hf auth login
./scripts/fetch_weights.sh
```

`sam-3d-body/` and `MHR/` are git submodules pinned to the commits this was
tested against; nothing of Meta's is copied into this repo.

Two install traps worth knowing:

- **`setuptools` must stay below 81** (pinned in `requirements.txt`). 81
  removed `pkg_resources`, which detectron2 imports, and the person detector
  only fails at the first frame.
- **Do not `pip install pymomentum`.** `sam_3d_body` warns that "Momentum is
  not enabled"; that is fine (it falls back to the TorchScript MHR model). The
  PyPI package of that name is an unrelated SMS library.

## Usage

```bash
# one clip
python pipeline/video_to_bvh.py examples/kick_001.mp4 --out pipeline/results
#   -> pipeline/results/kick_001.bvh        the animation
#      pipeline/results/kick_001_full.npz   every estimator output (the tests read it)

# with fingers, or at a lower rate (stride 3: 30 fps -> 10 fps)
python pipeline/video_to_bvh.py myclip.mp4 --out pipeline/results --fingers
python pipeline/video_to_bvh.py myclip.mp4 --out pipeline/results --stride 3

# many clips with ONE model load: put them in videos/<name>.mp4, then
./pipeline/batch.sh walking_001 jump_001 wave_001

# check a result by eye: source video beside the BVH skeleton, no Blender needed
python pipeline/preview.py --bvh pipeline/results/kick_001.bvh \
    --video examples/kick_001.mp4 --out kick_preview.mp4 --view front

# numeric guards over every converted clip
./pipeline/test_all.sh
```

Re-converting without re-running the model (different smoothing, root mode
or rest pose) is just the last step:

```bash
python pipeline/convert.py pipeline/results/kick_001_full.npz --out kick_raw.bvh --smooth-ms 0
python pipeline/convert.py pipeline/results/kick_001_full.npz --out kick_inplace.bvh --root none
```

### Filming tips

What made the difference across ~90 takes:

- **Whole body in frame for the whole take**, feet included. A tripod or a
  phone propped on a shelf is plenty; the camera should not move.
- **One person in shot.** The detector picks the most confident person.
- **Portrait 1080×1920 at 30 fps** is what most of the examples are.
- **Commit to the move.** Slow, tentative walking converts faithfully, and
  then looks slow and tentative on the character. Output quality is limited by
  the footage, not the pipeline.

## Turning takes into game clips

A take is a one-off performance; a game wants loops and in-place one-shots.
These tools each print a `[gate]` line with the evidence that the cut is good:

| tool | what it does |
|---|---|
| `pipeline/loop_cut.py` | take → seamless in-place cycle (walk / run / idle), loop seam blended |
| `pipeline/take_trim.py` | turn take → in-place one-shot, net yaw written to a sidecar |
| `pipeline/emote_trim.py` | action take → in-place emote one-shot |
| `pipeline/mirror_bvh.py` | clip → left/right mirror (strafe right from a strafe-left take) |
| `pipeline/yaw_align.py` | rotate a clip to a shared facing so crossfades do not spin |

## How well it works

`test_convert.py` checks each conversion numerically: Euler round-trips,
world rotations surviving write → parse → forward kinematics, MHR rest in →
identity out, gravity alignment rotating the animation by exactly the
correction, the residual of the rigid BVH skeleton being explained by the
estimator's own bone-length wobble, smoothed rotations staying orthonormal,
dropped frames refilled.

On the author's library, **85 of 90 converted takes pass every check**. The
five that do not are all hard action takes (a squat, a box jump, a ladder
lean, pointing down, a finger-length ordering on a pointing take), and in at
least one case the miss is 0.03 cm over a bound.

Known limits:

- One person, one static camera.
- Body and fingers only; facial animation is not part of this repo.
- Fast motion blur and occluded limbs come out as smoothed guesses, as with
  any single-camera method.

## Files

| file | what it does |
|---|---|
| `pipeline/video_to_bvh.py` | video → BVH, one clip; derives the frame rate itself |
| `pipeline/batch.sh` | many clips, one model load |
| `pipeline/extract.py` | runs SAM 3D Body, saves all outputs to `*_full.npz` |
| `pipeline/convert.py` | npz → Mixamo-named BVH (the conversion) |
| `pipeline/root.py` | world root motion + gravity alignment |
| `pipeline/smooth.py` | rotation-space smoothing + dropped-frame repair |
| `pipeline/skeleton.py` | MHR 127 joints → 22 Mixamo body bones (+30 finger bones) map |
| `pipeline/rest.py` | rest skeleton (re-runs MHR at rest) |
| `pipeline/reference.py` | which rest pose the BVH declares |
| `pipeline/bvh.py` | BVH writer + an independent reader/FK used by the tests |
| `pipeline/test_convert.py`, `test_all.sh` | the numeric guards |
| `pipeline/preview.py` | video-beside-skeleton mp4 for any BVH |
| `pipeline/jitter.py` | frame-to-frame jitter report for any BVH |

The reasoning behind each number lives in the docstrings and comments next to
it, including the traps that cost the most time.

## Licences and credits

- This repository's code: [MIT](LICENSE). The submodules keep their own licences below.
- [SAM 3D Body](https://github.com/facebookresearch/sam-3d-body) (submodule)
  and its checkpoint: Meta's **SAM License**, accepted by each user when
  downloading the weights. It allows commercial use royalty-free and places no
  restriction on outputs like these BVHs; it does bar military, weapons and
  sanctioned uses. Read [the full text](https://github.com/facebookresearch/sam-3d-body/blob/main/LICENSE).
- [MHR](https://github.com/facebookresearch/MHR) (submodule) and its assets:
  Apache 2.0.
- [detectron2](https://github.com/facebookresearch/detectron2): Apache 2.0.
- The footage and characters in `docs/media/` and `examples/` are the
  author's own.

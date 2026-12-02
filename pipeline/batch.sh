#!/usr/bin/env bash
# Convert a set of clips video -> BVH with ONE model load.
#
# video_to_bvh.py spawns extract.py per clip, which reloads the 1.28B-parameter
# checkpoint every time — about a minute of the ~3 minutes a short clip costs.
# Here the ffmpeg passes all run first, then a single extract.py handles every
# sequence, then each npz is converted.
#
#   ./pipeline/batch.sh walking_009 kick_001 jump_001
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1

PY=${PY:-python}
# The clip library: one action per clip, videos/<clip>.mp4 (override VIDEOS=).
VIDEOS=${VIDEOS:-videos}
OUT=pipeline/results
mkdir -p "$OUT"

[ $# -gt 0 ] || { echo "usage: $0 <clip> [clip ...]" >&2; exit 1; }

DIRS=()
for clip in "$@"; do
    src="$VIDEOS/$clip.mp4"
    [ -f "$src" ] || { echo "!! missing $src"; continue; }
    # Guard from memory: a whole batch once turned out to be audio-only files.
    if ! ffprobe -v error -select_streams v:0 -show_entries stream=codec_type \
                 -of csv=p=0 "$src" | grep -q video; then
        echo "!! $clip has no video stream — skipping"
        continue
    fi
    fps=$(ffprobe -v error -select_streams v:0 -show_entries stream=r_frame_rate \
                  -of csv=p=0 "$src" | awk -F/ '{print $1/$2}')
    d="$OUT/${clip}_frames"
    mkdir -p "$d"
    if [ -z "$(ls -A "$d" 2>/dev/null)" ]; then
        ffmpeg -v error -i "$src" -vsync 0 "$d/f%04d.png" -y
    fi
    echo "  $clip: $(ls "$d" | wc -l) frames @ ${fps} fps"
    DIRS+=("$d")
    echo "$fps" > "$d/.fps"
done
[ ${#DIRS[@]} -gt 0 ] || { echo "nothing to do" >&2; exit 1; }

echo ""
echo "=== SAM 3D Body over ${#DIRS[@]} sequence(s), one model load"
# --fps is per-run, and these clips are not all the same rate, so pass each
# sequence's own rate by running groups of equal fps together.
declare -A BYFPS=()
for d in "${DIRS[@]}"; do
    f=$(cat "$d/.fps")
    BYFPS[$f]="${BYFPS[$f]:-} $d"
done
for f in "${!BYFPS[@]}"; do
    echo "--- ${f} fps: ${BYFPS[$f]}"
    # shellcheck disable=SC2086
    $PY pipeline/extract.py --frames ${BYFPS[$f]} --out "$OUT" --fps "$f" || exit 1
done

echo ""
echo "=== BVH"
for clip in "$@"; do
    npz="$OUT/${clip}_full.npz"
    [ -f "$npz" ] || { echo "!! no npz for $clip"; continue; }
    echo "--- $clip"
    $PY pipeline/convert.py "$npz" --out "$OUT/$clip.bvh" 2>&1 | sed -n '1,10p'
    rm -rf "$OUT/${clip}_frames"
done
echo ""
echo "=== done"

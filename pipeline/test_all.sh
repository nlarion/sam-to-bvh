#!/usr/bin/env bash
# Run the numeric guards over every converted clip.
#
# One clip is not enough. Four of the thresholds in test_convert.py were first
# written against walking_010 + aiming_004 and looked fine, then failed on the
# next five clips — not because the conversion was wrong, but because they were
# absolute numbers standing in for invariants (per-clip non-rigidity, chain
# accumulation, short-bone normalisation, frame rate). Run the whole set.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
PY=${PY:-python}

pass=0; fail=0; failed=()
for npz in pipeline/results/*_full.npz; do
    label=$(basename "$npz" _full.npz)
    printf '%-24s ' "$label"
    out=$("$PY" pipeline/test_convert.py "$npz" 2>&1)
    if grep -q "all checks passed" <<<"$out"; then
        printf 'ok\n'; pass=$((pass + 1))
    else
        printf 'FAIL\n'; fail=$((fail + 1)); failed+=("$label")
        grep -E '^\s+\[FAIL\]' <<<"$out" | sed 's/^/    /'
    fi
done
echo ""
echo "=== $pass passed, $fail failed"
[ $fail -eq 0 ] || { printf '  %s\n' "${failed[@]}"; exit 1; }

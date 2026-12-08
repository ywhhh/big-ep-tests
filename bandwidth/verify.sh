#!/bin/bash
# apply -> measure -> restore -> measure, on one physical card.
#
#   ./verify.sh                 # npu0, limit 1024 GB/s, read+add probes, 3 s each
#   DEV=1 LIMIT=2T ./verify.sh
#   MODES="read" DURATION=5 ./verify.sh
#
# The card must be idle.  Restore is guaranteed on normal exit and on
# SIGINT/SIGTERM; if the process is killed -9, run:
#   ./bwlimit restore --devices <dev>
set -u

HERE=$(cd "$(dirname "$0")" && pwd)
DEV=${DEV:-0}
LIMIT=${LIMIT:-1024}
DURATION=${DURATION:-3}
MODES=${MODES:-"read add"}
ENV_LOCAL=${ENV_LOCAL:-}
PROBE="$HERE/tools/bw_probe.py"
PY=${PY:-python3}

if [ -f "$ENV_LOCAL" ]; then
    # shellcheck disable=SC1090
    source "$ENV_LOCAL" >/dev/null 2>&1 || true
fi
export ASCEND_RT_VISIBLE_DEVICES="$DEV"
# The selected card is logical npu:0 inside each process.
unset TMPDIR

restore() {
    "$HERE/bwlimit" restore --devices "$DEV" || true
}
trap restore EXIT INT TERM

run_probe() {
    local mode=$1
    timeout -k 5 60 "$PY" "$PROBE" --mode "$mode" --device 0 --seconds "$DURATION" || {
        echo "  [warn] probe '$mode' failed or timed out" >&2
        return 1
    }
}

echo "=================================================================="
echo " card=$DEV  limit=$LIMIT GB/s  modes='$MODES'  duration=${DURATION}s"
echo "=================================================================="
"$HERE/bwlimit" status --devices "$DEV" || true

echo
echo "--- baseline (no limit) ---"
for m in $MODES; do run_probe "$m" || true; done

echo
echo "--- apply limit $LIMIT ---"
"$HERE/bwlimit" apply --devices "$DEV" --limit "$LIMIT"

echo
echo "--- throttled ---"
for m in $MODES; do run_probe "$m" || true; done

echo
echo "--- restore ---"
restore
trap - EXIT INT TERM

echo
echo "--- restored ---"
for m in $MODES; do run_probe "$m" || true; done

echo
"$HERE/bwlimit" status --devices "$DEV" || true
echo "done."

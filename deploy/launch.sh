#!/bin/bash
set -euo pipefail
umask 077
mode=${1:-serve}
case "$mode" in serve|drill) ;; *) echo "Expected serve or drill" >&2; exit 2;; esac
group=${MENDSET_GROUP:-${HOSTNAME##*-}}
[[ "$group" =~ ^[01]$ && "${MENDSET_RUN_ID:?}" =~ ^[a-zA-Z0-9_-]+$ ]]
root="${MENDSET_RESULTS:-/results}/$MENDSET_RUN_ID"
export MENDSET_OWNER_DIR=$(mktemp -d)
width=${MENDSET_WIDTH:-4}
if [[ "$group" == 1 ]]; then
    exec python3 -um mendset.node "$root" "$group" "$width"
fi
python3 -um mendset.node "$root" "$group" "$width" &
agent=$!
trap 'kill "$agent" 2>/dev/null || true' EXIT
args=("$root" "${MODEL:-/model}" --width "$width" --groups "${MENDSET_GROUPS:-2}" --context "${MENDSET_CONTEXT:-512}")
if [[ "$mode" == serve ]]; then
    args+=(--host 0.0.0.0 --port 30000)
fi
python3 -um "mendset.$mode" "${args[@]}"
wait "$agent"


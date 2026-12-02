#!/bin/bash
#SBATCH --partition=hpg-b200
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=b200:4
#SBATCH --cpus-per-task=20
#SBATCH --mem=220G
#SBATCH --time=00:30:00
#SBATCH --output=work/%j.log
set -euo pipefail
umask 077
export MODEL="${MODEL:?set MODEL to the local GPT-OSS-120B checkpoint directory}"
export PY="${MENDSET_PY:-$(command -v python3)}"
export PATH="$(dirname "$PY"):${CUDA_HOME:+$CUDA_HOME/bin:}$PATH"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$HOME/.cache}"
export HF_HOME="${HF_HOME:-$XDG_CACHE_HOME/huggingface}" HF_HUB_OFFLINE=1
export VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_USE_V2_MODEL_RUNNER=0 MAX_JOBS=3 OMP_NUM_THREADS=2
export ROOT="$PWD/work/run-$SLURM_JOB_ID"
runtime="$PWD/work/runtime-$SLURM_JOB_ID"
mkdir -m 700 "$runtime"
git ls-files -z mendset ghostserve harness/drill/rank_memory | tar -cf - --null -T - | tar -C "$runtime" -xf -
git rev-parse HEAD > "$runtime/revision"
git diff HEAD -- mendset ghostserve harness/drill/rank_memory > "$runtime/changes.patch"
export PYTHONPATH="$runtime"
cd "$runtime"
export MENDSET_WIDTH=${MENDSET_WIDTH:-4}
export VLLM_ALLREDUCE_USE_FLASHINFER=0
export VLLM_PLUGINS=""
srun --kill-on-bad-exit=1 bash -c '
set -eu
export MENDSET_OWNER_DIR=$(mktemp -d "/tmp/mendset-$SLURM_JOB_ID-XXXXXX")
export FLASHINFER_WORKSPACE_BASE="$XDG_CACHE_HOME"
exec "$PY" -um mendset.node "$ROOT" "$SLURM_NODEID" "$MENDSET_WIDTH"' &
nodes=$!
trap 'kill "$nodes" 2>/dev/null || true' EXIT
args=(--context "${MENDSET_CONTEXT:-512}" --tokens "${MENDSET_TOKENS:-128}" --fault-after "${MENDSET_FAULT_AFTER:-0}" --interval "${MENDSET_INTERVAL:-4}")
if [[ -n "${MENDSET_FAULTS:-}" ]]; then
    read -ra faults <<< "$MENDSET_FAULTS"
    args+=(--faults "${faults[@]}")
fi
if [[ -n "${MENDSET_PROMPT_TOKENS:-}" ]]; then args+=(--prompt-tokens "$MENDSET_PROMPT_TOKENS"); fi
if [[ "${MENDSET_BENCHMARK:-0}" == 1 ]]; then args+=(--benchmark); fi
"$PY" -um mendset.drill "$ROOT" "$MODEL" --groups "$SLURM_NNODES" --width "$MENDSET_WIDTH" --port "$((22000+SLURM_JOB_ID%9000))" "${args[@]}"
wait "$nodes"


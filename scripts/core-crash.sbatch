#!/bin/bash
#SBATCH --partition=hpg-b200
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=b200:4
#SBATCH --cpus-per-task=20
#SBATCH --mem=220G
#SBATCH --time=00:12:00
#SBATCH --output=work/%j.log
set -euo pipefail
umask 077
export MODEL="${MODEL:?set MODEL to the local GPT-OSS-120B checkpoint directory}"
export PY="${MENDSET_PY:-$(command -v python3)}"
export PATH="$(dirname "$PY"):${CUDA_HOME:+$CUDA_HOME/bin:}$PATH"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$HOME/.cache}"
export HF_HOME="${HF_HOME:-$XDG_CACHE_HOME/huggingface}" HF_HUB_OFFLINE=1
export VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_USE_V2_MODEL_RUNNER=0 MAX_JOBS=3 OMP_NUM_THREADS=2
export ROOT="$PWD/work/core-$SLURM_JOB_ID"
mkdir -m 700 "$ROOT"
export MENDSET_OWNER_DIR=$(mktemp -d "/tmp/mendset-core-$SLURM_JOB_ID-XXXXXX")
export PYTHONPATH="$PWD" VLLM_WORKER_MULTIPROC_METHOD=spawn
export FLASHINFER_WORKSPACE_BASE="$XDG_CACHE_HOME" VLLM_PLUGINS=""
export VLLM_ALLREDUCE_USE_SYMM_MEM=0 VLLM_ALLREDUCE_USE_FLASHINFER=0 VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC=0
if [[ ${MENDSET_CORE_COMPARE:-0} == 1 ]]; then
    "$PY" -um mendset.core_crash --mode reload
fi
"$PY" -um mendset.core_crash --mode reuse

#!/bin/bash
#SBATCH --partition=hpg-b200
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=b200:4
#SBATCH --cpus-per-task=20
#SBATCH --mem=220G
#SBATCH --time=00:25:00
#SBATCH --output=work/image-drill-%j.log
set -euo pipefail
export IMG=$(realpath "${1:?pass an Apptainer image}")
export RESULTS="$PWD/work" MODEL="${MODEL:?set MODEL to the local GPT-OSS-120B checkpoint directory}"
srun --kill-on-bad-exit=1 bash -c '
set -eu
scratch=$(mktemp -d "${SLURM_TMPDIR:-/tmp}/mendset-image-XXXXXXXX")
trap '\''rm -rf -- "$scratch"'\'' EXIT
export APPTAINERENV_CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES"
export APPTAINERENV_MENDSET_RUN_ID="image-run-$SLURM_JOB_ID"
export APPTAINERENV_MENDSET_GROUP="$SLURM_NODEID"
export APPTAINERENV_MENDSET_WIDTH="${MENDSET_WIDTH:-4}"
export APPTAINERENV_OMP_NUM_THREADS=2 APPTAINERENV_MAX_JOBS=4
mkdir -p "$RESULTS/image-cache"
export APPTAINERENV_TRITON_CACHE_DIR=/results/image-cache/triton
export APPTAINERENV_TORCH_EXTENSIONS_DIR=/results/image-cache/extensions
export APPTAINERENV_CUDA_CACHE_PATH=/results/image-cache/cuda
export APPTAINERENV_FLASHINFER_WORKSPACE_BASE=/results/image-cache
export APPTAINERENV_XDG_CACHE_HOME=/results/image-cache APPTAINERENV_HF_HOME=/tmp/hf APPTAINERENV_HF_HUB_OFFLINE=1
apptainer exec --nv --cleanenv --containall --pwd /opt/mendset \
    -B "$MODEL:/model:ro" -B "$RESULTS:/results" -B "$scratch:/tmp" \
    "$IMG" bash /opt/mendset/launch.sh drill'

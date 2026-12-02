#!/bin/bash
#SBATCH --partition=hpg-turin
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=00:35:00
#SBATCH --output=work/sif-%j.log
set -euo pipefail
archive=$(realpath "${1:?pass an OCI archive}")
scratch=$(mktemp -d "${SLURM_TMPDIR:-/tmp}/mendset-sif-XXXXXXXX")
trap 'rm -rf -- "$scratch"' EXIT
export APPTAINER_TMPDIR="$scratch" APPTAINER_CACHEDIR="$scratch/cache"
image="${archive%.tar}.sif"
apptainer build --disable-cache "$image" "oci-archive://$archive"
apptainer exec --cleanenv --containall --pwd /opt/mendset "$image" python3 -c 'import mendset.serve, vllm; print(vllm.__version__)'

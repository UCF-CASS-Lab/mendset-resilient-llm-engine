#!/bin/bash
#SBATCH --partition=hpg-turin
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --output=work/image-%j.log
set -euo pipefail
umask 077
scratch=$(mktemp -d "${SLURM_TMPDIR:-/tmp}/mendset-image-XXXXXX")
export XDG_RUNTIME_DIR="$scratch/runtime" TMPDIR="$scratch/tmp"
mkdir -m 700 "$XDG_RUNTIME_DIR" "$TMPDIR"
pod=(podman --cgroup-manager=cgroupfs --storage-opt overlay.ignore_chown_errors=true --root "$scratch/storage" --runroot "$scratch/run")
trap '"${pod[@]}" system reset -f >/dev/null 2>&1 || true; rm -rf -- "$scratch"' EXIT
"${pod[@]}" build --isolation=rootless --network host -t localhost/mendset-vllm:0.1.0 .
"${pod[@]}" run --rm --cgroups=disabled --entrypoint python3 localhost/mendset-vllm:0.1.0 -c \
    'import vllm; import mendset.serve, mendset.worker; assert vllm.__version__ == "0.30.0"'
"${pod[@]}" save --format oci-archive -o "work/mendset-vllm-$SLURM_JOB_ID.tar" localhost/mendset-vllm:0.1.0


#!/bin/bash
#SBATCH --partition=hpg-turin
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH --output=work/cpu-%j.log
set -eu
export OMP_NUM_THREADS=1
"${MENDSET_PY:-python3}" -m pytest -q


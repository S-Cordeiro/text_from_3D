#!/usr/bin/env bash
# sbatch scripts/extract_features_bentley.sbatch DATASET OUT LAYER [LAYER ...]
#SBATCH --job-name=dino-features
#SBATCH --partition=SallesInfo
#SBATCH --nodelist=bentley
#SBATCH --exclusive
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --no-requeue
#SBATCH --output=logs/dino_features_%j.log
set -euo pipefail
export TZ=Europe/Paris OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1
dataset="${1:?Missing dataset}"; out="${2:?Missing output directory}"; shift 2
.venv/bin/python -m src.language_schedule budget > /dev/null  # refuses outside the allowed window
nvidia-smi --query-gpu=name,memory.used,utilization.gpu --format=csv
.venv/bin/python -u -m scripts.extract_dino_features "$dataset" "$out" --layers "$@" --workers 12
du -sh "$out"

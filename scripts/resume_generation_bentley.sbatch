#!/usr/bin/env bash
#SBATCH --job-name=resume-generation
#SBATCH --partition=SallesInfo
#SBATCH --nodelist=bentley
#SBATCH --exclusive
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=28
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --no-requeue
# Complete an interrupted dataset generation, check every split, then
# optionally submit a vision campaign on it.
# Usage (from the project): sbatch --begin=... scripts/resume_generation_bentley.sbatch DATASET [CAMPAIGN PLAN]
set -euo pipefail
export TZ=Europe/Paris PYTHONUNBUFFERED=1
dataset="$(realpath "${1:?Missing dataset directory}")"
campaign="${2:-}"
plan="${3:-data_scaling}"
project="$PWD"
python="$project/.venv/bin/python"
blender="$HOME/software/blender-5.2.2-linux-x64/blender"
# Refuses to run outside the allowed window (weekdays 08:00-18:05).
remaining="$("$python" -m src.language_schedule budget)"
echo "Start: $(date --iso-8601=seconds); window remaining: ${remaining}s"
"$blender" --background --python-exit-code 1 --python src/generate_data/generate_dataset.py \
    -- --output "$dataset" --resume
"$python" - "$dataset" <<'EOF'
import json, sys
from pathlib import Path
dataset = Path(sys.argv[1])
splits = json.loads((dataset / 'generation_config.json').read_text())['splits']
for split, expected in splits.items():
    folder = dataset / split
    scenes = sorted(folder.glob('scene_*')) if folder.exists() else []
    stale = list(folder.glob('.scene_*')) if folder.exists() else []
    complete = [s for s in scenes if (s / 'ground_truth.json').is_file() and (s / 'questions.json').is_file()]
    print(f'{split}: {len(complete)}/{expected} complete scenes, {len(stale)} temporaries')
    if len(scenes) != expected or len(complete) != expected or stale:
        sys.exit('Incomplete dataset; campaign not submitted')
EOF
echo "Generation checked: $(date --iso-8601=seconds)"
if [[ -n "$campaign" ]]; then
    mkdir -p "$campaign/code"
    rsync -a --exclude='__pycache__' scripts src "$campaign/code/"
    "$python" scripts/submit_vision_campaign.py "$campaign" --project "$project" --dataset "$dataset" --plan "$plan"
fi

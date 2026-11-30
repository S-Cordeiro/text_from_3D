#!/usr/bin/env bash
# Regenerate questions.json of every scene with answers of at most 2 words
# (drops G_closest_pair, "cube and sphere"). CPU only; backs up the previous
# questions first. Submit ON Bentley from the project root:
#   sbatch --begin=18:05 scripts/questions_bentley.sbatch data/occlusion_questions
#SBATCH --job-name=questions
#SBATCH --partition=SallesInfo
#SBATCH --nodelist=bentley
#SBATCH --exclusive
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=01:30:00
#SBATCH --no-requeue
#SBATCH --output=logs/questions_%j.log
set -euo pipefail
export TZ=Europe/Paris PYTHONUNBUFFERED=1
dataset="${1:?Missing dataset directory}"
project="${SLURM_SUBMIT_DIR:?Submit from the project root}"
cd "$project"
python="$project/.venv/bin/python"
# Refuses to start in the forbidden window (weekdays 08:00-18:05).
"$python" -m src.language_schedule budget > /dev/null
echo "Start $(date --iso-8601=seconds) on $(hostname)"
backup="$dataset/questions_v1_backup.tar.gz"
if [[ ! -f "$backup" ]]; then
    (cd "$dataset" && find train val test -maxdepth 2 -name questions.json -print0 2>/dev/null \
        | tar --null -czf questions_v1_backup.tar.gz.partial --files-from=-)
    mv "$dataset/questions_v1_backup.tar.gz.partial" "$backup"
    echo "Backup: $backup ($(du -h "$backup" | cut -f1))"
fi
"$python" src/generate_data/questions.py --dataset "$dataset" --overwrite --max-answer-words 2
echo "End $(date --iso-8601=seconds)"

#!/usr/bin/env bash
# One allocation of a BERT pretraining run (see scripts/submit_bert_bentley.sh).
# Resubmits itself when train_bert exits 75 (time budget reached), at most 12
# allocations, never starting a segment with less than 15 minutes of window left.
#SBATCH --job-name=bert
#SBATCH --partition=SallesInfo
#SBATCH --nodelist=bentley
#SBATCH --exclusive
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --no-requeue
#SBATCH --signal=B:USR1@180
set -euo pipefail
export TZ=Europe/Paris OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONUNBUFFERED=1
run="${1:?Missing run directory}"
project="${2:?Missing project directory}"
python="$project/.venv/bin/python"
cd "$run/code"
exec 9>"$run/.lock"
flock -n 9 || { echo 'This run is already active'; exit 1; }
# Refuses to start in the forbidden window (weekdays 08:00-18:05).
remaining="$("$python" -m src.language_schedule budget)"
if (( remaining > 7200 )); then remaining=7200; fi
budget=$((remaining - 360))  # Leaves time for the last evaluation and last.pt.
if (( budget < 300 )); then echo 'Not enough time left in this window'; exit 1; fi
mapfile -t arguments < "$run/args.txt"
echo "Start $(date --iso-8601=seconds) on $(hostname); budget ${budget}s"
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv
child=''
forward_stop() { if [[ -n "$child" ]]; then kill -USR1 "$child" 2>/dev/null || true; fi; }
trap forward_stop USR1 TERM
set +e
timeout --signal=USR1 --kill-after=120s "$((budget + 240))s" \
    "$python" -u -m src.train_bert "${arguments[@]}" --out-dir "$run" --max-seconds "$budget" &
child=$!
wait "$child"
result=$?
# wait returns early when a signal is trapped while the trainer saves last.pt.
if kill -0 "$child" 2>/dev/null; then wait "$child"; result=$?; fi
set -e
if (( result == 75 )); then
    if (( $(wc -l < "$run/jobs.txt") >= 12 )); then echo 'Allocation cap reached'; exit 1; fi
    begin="$("$python" -m src.language_schedule next --min-seconds 900)"
    job="$(sbatch --parsable --begin="$begin" --output="$run/slurm_%j.log" \
        "$run/bert_bentley.sbatch" "$run" "$project")"
    echo "${job%%;*}" >> "$run/jobs.txt"
    echo "Resubmitted as ${job%%;*} (begin $begin)"
elif (( result != 0 )); then
    echo "Training failed (exit $result)"
    exit "$result"
fi
echo "End $(date --iso-8601=seconds)"

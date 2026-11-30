#!/usr/bin/env bash
# Run ON Bentley from the project root: bash scripts/submit_bert_bentley.sh NAME [train_bert options]
# Freezes the code in RUN/code and submits the first allocation at the next
# allowed start (18:05 on weekdays). Default data: data/language + data/language_extra.
# Set AFTER=<jobid> to start only after that job ends (any outcome).
set -euo pipefail
export TZ=Europe/Paris
name="${1:?Usage: submit_bert_bentley.sh NAME [train_bert options]}"
shift
[[ "$name" =~ ^[a-zA-Z0-9_-]+$ ]] || { echo 'NAME: letters, digits, _ and - only' >&2; exit 2; }
project="$PWD"
run="$project/runs/bert_${name}_$(date +%Y%m%d_%H%M)"
[[ ! -e "$run" ]] || { echo "$run already exists" >&2; exit 1; }
for root in data/language data/language_extra; do
    .venv/bin/python -c 'import json,sys; assert json.load(open(sys.argv[1]))["status"] == "complete", sys.argv[1]' \
        "$root/manifest.json"
done
mkdir -p "$run/code"
rsync -a --exclude='__pycache__' src scripts "$run/code/"
cp scripts/bert_bentley.sbatch "$run/"
printf '%s\n' \
    --data-roots "$project/data/language" "$project/data/language_extra" \
    --compile \
    "$@" > "$run/args.txt"
begin="$(.venv/bin/python -m src.language_schedule next --min-seconds 900)"
dependency=()
if [[ -n "${AFTER:-}" ]]; then dependency=(--dependency="afterany:$AFTER"); fi
job="$(sbatch --parsable --begin="$begin" "${dependency[@]}" --output="$run/slurm_%j.log" \
    "$run/bert_bentley.sbatch" "$run" "$project")"
echo "${job%%;*}" > "$run/jobs.txt"
printf 'Run: %s\nJob: %s (begin %s)\n' "$run" "${job%%;*}" "$begin"

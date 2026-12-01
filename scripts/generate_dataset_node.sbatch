#!/usr/bin/env bash
#SBATCH --job-name=generate
#SBATCH --partition=SallesInfo
#SBATCH --exclusive
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=28
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --no-requeue
# One allocation of a dataset generation chain (see scripts/submit_generation.py).
# Usage: generate_dataset_node.sbatch DATASET PROJECT MINUTES SHARDS
set -euo pipefail
export TZ=Europe/Paris PYTHONUNBUFFERED=1
dataset="${1:?Missing dataset}"
project="${2:?Missing project}"
minutes="${3:?Missing allocation minutes}"
shards="${4:?Missing shard count}"
cd "$project"
python="$project/.venv/bin/python"
blender="$HOME/software/blender-5.2.2-linux-x64/blender"
[[ -x "$python" ]] || { echo "No venv on $(hostname)"; exit 1; }
exec 9>"$dataset/.generation.lock"
flock -n 9 || { echo "Generation already running for $dataset"; exit 1; }
# Refuses to run outside the allowed window (weekdays 08:00-18:05).
remaining="$("$python" -m src.language_schedule budget)"
allocation=$((minutes * 60))
if (( remaining > allocation )); then remaining="$allocation"; fi
# Stop rendering 6 minutes before the limit: check, then submit what comes next.
budget=$((remaining - 360))
if (( budget < 300 )); then echo "Not enough time left"; exit 1; fi
threads=$(( $(nproc) / shards ))
(( threads >= 1 )) || threads=1
echo "Start $(date --iso-8601=seconds) on $(hostname): $shards shards x $threads threads, ${budget}s"
pids=()
for ((k = 0; k < shards; k++)); do
    timeout --signal=TERM --kill-after=60s "${budget}s" \
        "$blender" --background -t "$threads" --python-exit-code 1 \
        --python src/generate_data/generate_dataset.py -- \
        --output "$dataset" --resume --shard "$k/$shards" \
        > "$dataset/logs/shard${k}_${SLURM_JOB_ID}.log" 2>&1 &
    pids+=($!)
done
crashed=0
for k in "${!pids[@]}"; do
    set +e
    wait "${pids[$k]}"
    code=$?
    set -e
    # 124/137: stopped by timeout, resumed by the next allocation.
    if (( code != 0 && code != 124 && code != 137 )); then
        echo "Shard $k failed with exit code $code (log: logs/shard${k}_${SLURM_JOB_ID}.log)"
        crashed=1
    fi
done
echo "Rendering stopped $(date --iso-8601=seconds)"
if (( crashed )); then
    echo "{\"job\": \"$SLURM_JOB_ID\", \"at\": \"$(date --iso-8601=seconds)\"}" > "$dataset/generation_failed.json"
    echo "A Blender process crashed: chain stopped"
    exit 1
fi
set +e
"$python" - "$dataset" <<'EOF'
import json, sys
from pathlib import Path
dataset = Path(sys.argv[1])
config = json.loads((dataset / 'generation_config.json').read_text())
views = len(config['cameras']['azimuths_deg'])
complete = True
for split, expected in config['splits'].items():
    folder = dataset / split
    scenes = sorted(folder.glob('scene_*')) if folder.exists() else []
    done = [s for s in scenes if (s / 'ground_truth.json').is_file()
            and all((s / f'view_{v}.png').is_file() for v in range(views))]
    stale = list(folder.glob('.scene_*')) if folder.exists() else []
    print(f'{split}: {len(done)}/{expected} complete scenes, {len(stale)} temporaries', flush=True)
    complete &= len(done) == expected == len(scenes)
if complete:
    (dataset / 'generation_done.json').write_text(json.dumps({'complete': True}) + '\n')
sys.exit(0 if complete else 3)
EOF
status=$?
set -e
if (( status == 3 )); then
    "$python" scripts/submit_generation.py "$dataset" --continue-chain
    exit 0
elif (( status != 0 )); then
    exit "$status"
fi
echo "Generation complete $(date --iso-8601=seconds)"
campaign="$("$python" -c 'import json,sys; print(json.load(open(sys.argv[1]))["campaign"] or "")' "$dataset/generation_plan.json")"
plan="$("$python" -c 'import json,sys; print(json.load(open(sys.argv[1]))["plan"])' "$dataset/generation_plan.json")"
node="$("$python" -c 'import json,sys; print(json.load(open(sys.argv[1]))["node"])' "$dataset/generation_plan.json")"
if [[ -n "$campaign" && ! -e "$campaign/manifest.json" ]]; then
    mkdir -p "$campaign/code"
    rsync -a --exclude='__pycache__' scripts src "$campaign/code/"
    "$python" "$campaign/code/scripts/submit_vision_campaign.py" "$campaign" --project "$project" \
        --dataset "$dataset" --plan "$plan" --nodes "$node"
fi

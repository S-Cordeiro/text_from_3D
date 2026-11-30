#!/usr/bin/env bash
#SBATCH --job-name=vision-campaign
#SBATCH --partition=SallesInfo
#SBATCH --nodelist=bentley  # default; submit_vision_campaign.py passes --nodelist=NODE
#SBATCH --exclusive
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --no-requeue
#SBATCH --signal=B:USR1@180
set -euo pipefail
export TZ=Europe/Paris
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONUNBUFFERED=1
campaign="${1:?Missing campaign directory}"
project="${2:?Missing project directory}"
node="${4:-bentley}"
cd "$campaign/code"
# One chain per node: the lock only stops two allocations of the same chain overlapping.
exec 9>"$campaign/.campaign.$node.lock"
flock -n 9 || { echo "Campaign already running on $node"; exit 1; }
# .venv points to node-local /Data: a node without it has not been prepared (setup_campaign_nodes.sh).
[[ -x "$project/.venv/bin/python" ]] || { echo "No venv on $(hostname) ($(readlink "$project/.venv"))"; exit 1; }
remaining="$("$project/.venv/bin/python" -m src.language_schedule budget)"
allocation_seconds=$(( ${3:?Missing allocation minutes} * 60 ))
if (( remaining > allocation_seconds )); then remaining="$allocation_seconds"; fi
remaining=$((remaining - 360))
if (( remaining < 240 )); then exit 1; fi
nvidia-smi --query-gpu=timestamp,name,memory.used,memory.total,utilization.gpu,power.draw --format=csv --loop=30 >> "$campaign/gpu_${SLURM_JOB_ID}.csv" &
monitor_pid=$!
child_pid=''
cleanup() { kill "$monitor_pid" 2>/dev/null || true; }
forward_stop() { if [[ -n "$child_pid" ]]; then kill -USR1 -- "-$child_pid" 2>/dev/null || true; fi; }
trap cleanup EXIT
trap forward_stop USR1 TERM
# Package inventory only: the uv-built venv has no pip, and this must never stop the job (job 734).
"$project/.venv/bin/python" -c 'import importlib.metadata as m; print(*sorted(d.name + "==" + d.version for d in m.distributions()), sep="\n")' \
    > "$campaign/environment_$node.txt" 2>&1 || true
# A separate process group lets Slurm signals reach trainer and controller.
setsid timeout --signal=USR1 --kill-after=120s "$((remaining + 120))s" \
    "$project/.venv/bin/python" -u scripts/run_vision_campaign.py "$campaign" --seconds "$remaining" --node "$node" &
child_pid=$!
set +e
wait "$child_pid"
result=$?
# wait can be interrupted by the signal trap while the child saves its checkpoint.
if kill -0 "$child_pid" 2>/dev/null; then wait "$child_pid"; result=$?; fi
set -e
if (( result == 75 )); then
    "$project/.venv/bin/python" scripts/submit_vision_campaign.py "$campaign" --continue-campaign --node "$node"
elif (( result != 0 )); then
    echo "Campaign failed (exit $result); no further job submitted"
    exit "$result"
fi

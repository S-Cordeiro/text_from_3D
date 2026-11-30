#!/usr/bin/env bash
# GPU smoke test of MDETR before its first campaign: every code path once, with timings.
#   sbatch --begin=YYYY-MM-DDT18:05:00 --nodelist=NODE scripts/mdetr_smoketest_bentley.sbatch RUN_DIR
# Each step is independent: a failure is recorded in RUN_DIR/results.tsv and the next step runs.
#SBATCH --job-name=mdetr-smoke
#SBATCH --partition=SallesInfo
#SBATCH --nodelist=bentley
#SBATCH --exclusive
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --no-requeue
set -uo pipefail
export TZ=Europe/Paris OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONUNBUFFERED=1
run="${1:?Missing run directory}"
project="$HOME/text_from_3D"
python="$project/.venv/bin/python"
dataset="$project/data/occlusion_questions"
features=/Data/samuel.cordeiro/dino_features/occlusion_questions_dinov2s
muon="$project/runs/bert_mlm50m_muon_rope_20261122_1808/bert_final.pt"
adamw="$project/runs/bert_mlm50m_adamw_20261126_0020/bert_final.pt"
cd "$run/code"
"$python" -m src.language_schedule budget > /dev/null || { echo 'Outside the allowed GPU window'; exit 1; }
nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv --loop=15 >> "$run/gpu_${SLURM_JOB_ID}.csv" &
monitor=$!
trap 'kill $monitor 2>/dev/null' EXIT
printf 'step\texit\tseconds\n' > "$run/results.tsv"

step() {  # step NAME COMMAND...
    local name="$1"; shift
    local start=$SECONDS
    echo "== $name: $*"
    "$@" > "$run/$name.log" 2>&1
    local status=$?
    printf '%s\t%s\t%s\n' "$name" "$status" "$((SECONDS - start))" >> "$run/results.tsv"
    echo "== $name: exit $status in $((SECONDS - start)) s"
}
# Short runs: N train scenes x 1 epoch = N / 2 steps at 2 scenes per batch; 200 validation scenes.
mdetr() {  # mdetr NAME TRAIN_SCENES [ARGS...]
    local name="$1" scenes="$2"; shift 2
    step "$name" "$python" -u -m src.train_mdetr --dataset "$dataset" --bert-checkpoint "$muon" \
        --out-dir "$run/$name" --train-scenes "$scenes" --max-val-scenes 200 --epochs 1 \
        --eval-every 500 --log-every 50 --warmup-steps 100 "$@"
}

# 0. CPU checks on this node's venv, then the cache against the real images.
step cpu_checks env CUDA_VISIBLE_DEVICES='' "$python" -m scripts.check_mdetr
step cache_check "$python" -m scripts.check_mdetr_cache "$dataset" "$features" --scenes 32 \
    --output "$run/cache_check.json"
# 1. Reference configuration on cached features: speed and memory of the planned runs.
mdetr features_ref 2000 --features "$features"
# 2. Same on images (DINO on the fly): the speed-up of the cache, and the path stays alive.
mdetr images_ref 400
# 3. Controls and options used by the planned experiments.
mdetr vision_single 400 --features "$features" --vision single
mdetr vision_none 400 --features "$features" --vision none
mdetr layer08 400 --features "$features" --dino-layer 8
step bert_adamw "$python" -u -m src.train_mdetr --dataset "$dataset" --bert-checkpoint "$adamw" \
    --out-dir "$run/bert_adamw" --train-scenes 400 --max-val-scenes 200 --epochs 1 --eval-every 500 \
    --warmup-steps 100 --features "$features"
mdetr batch8 1600 --features "$features" --scenes-per-batch 8
# 4. Interrupted then resumed on GPU (the CPU check already compares weights).
mdetr resume 1000 --features "$features" --max-seconds 45
if [[ -f "$run/resume/last.pt" ]]; then mdetr resume_2 1000 --features "$features" --out-dir "$run/resume"; fi
echo "Done:"; column -t "$run/results.tsv"

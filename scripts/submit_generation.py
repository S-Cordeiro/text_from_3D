"""Generate a dataset on one SallesInfo node in 2h night allocations, then start a
vision campaign on it on the same node.

The dataset directory must already hold its `generation_config.json` (every job runs
`generate_dataset.py --resume`). Each allocation renders the scenes with SHARDS
Blender processes in parallel (scene index modulo SHARDS), stops a few minutes
before its time limit, and submits the next allocation if scenes remain. Once
every scene exists, it optionally creates CAMPAIGN (code copy + manifest) and
submits it with `submit_vision_campaign.py --nodes NODE`.

New chain (from the project directory on Bentley):
    .venv/bin/python scripts/submit_generation.py data/mv_combined --node porsche --shards 4 \
        --campaign runs/mv_variants_20261201/mv_combined --plan multiview_variants
Next allocation (called by the job itself):
    .venv/bin/python scripts/submit_generation.py data/mv_combined --continue-chain

Files in the dataset: generation_plan.json, generation_jobs.jsonl, logs/ (Slurm and
one log per shard), generation_failed.json if a Blender process crashed.
Questions are not generated (shards cannot share the answer balancer): run
`questions.py --dataset DATASET --overwrite` later if needed.
"""
import argparse
from datetime import timedelta
import json
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.language_schedule import night_window  # noqa: E402

MAX_ALLOCATIONS = 6


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('dataset', type=Path)
    parser.add_argument('--node')
    parser.add_argument('--shards', type=int, default=4)
    parser.add_argument('--campaign', type=Path, help='Vision campaign to create and submit once generated')
    parser.add_argument('--plan', default='multiview_variants')
    parser.add_argument('--continue-chain', action='store_true')
    args = parser.parse_args()
    dataset = args.dataset.resolve()
    project = Path(__file__).resolve().parents[1]
    plan_path = dataset / 'generation_plan.json'
    if not (dataset / 'generation_config.json').is_file():
        parser.error(f'{dataset}/generation_config.json is missing')
    if args.continue_chain:
        plan = json.loads(plan_path.read_text())
    else:
        if plan_path.exists():
            parser.error(f'{plan_path} exists: use --continue-chain')
        if not args.node or args.shards < 1:
            parser.error('A new chain needs --node and a positive --shards')
        plan = dict(node=args.node, shards=args.shards, project=str(project),
                    campaign=str(args.campaign.resolve()) if args.campaign else None, plan=args.plan)
        plan_path.write_text(json.dumps(plan, indent=2) + '\n')
    jobs_file = dataset / 'generation_jobs.jsonl'
    previous = [json.loads(line) for line in jobs_file.read_text().splitlines()] if jobs_file.exists() else []
    if len(previous) >= MAX_ALLOCATIONS:
        raise SystemExit(f'{MAX_ALLOCATIONS} allocations already used: chain stopped for review')
    begin, end = night_window()
    minutes = min(120, int((end - begin).total_seconds() // 60) - 1)
    if minutes < 20:  # Too close to 08:00: wait for the next window.
        begin, end = night_window(end + timedelta(minutes=1))
        minutes = 120
    (dataset / 'logs').mkdir(exist_ok=True)
    command = ['sbatch', '--parsable', f'--begin={begin:%Y-%m-%dT%H:%M:%S}',
               f'--deadline={end:%Y-%m-%dT%H:%M:%S}', f'--time={minutes}', f"--nodelist={plan['node']}",
               f"--job-name=gen-{plan['node']}", f'--output={dataset}/logs/slurm_%j.log']
    command += [str(project / 'scripts/generate_dataset_node.sbatch'), str(dataset), plan['project'],
                str(minutes), str(plan['shards'])]
    job = subprocess.check_output(command, text=True, cwd=plan['project']).strip().split(';')[0]
    with jobs_file.open('a') as f:
        f.write(json.dumps(dict(job_id=job, node=plan['node'], begin=begin.isoformat(),
                                deadline=end.isoformat(), minutes=minutes)) + '\n')
    print(f"Dataset: {dataset}\nNode: {plan['node']}\nSubmitted job: {job}\nBegin: {begin.isoformat()}",
          flush=True)


if __name__ == '__main__':
    main()

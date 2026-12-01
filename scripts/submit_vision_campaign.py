"""Submit bounded 2h night allocations, continuing only after a clean pause."""
import argparse
import copy
from datetime import timedelta
import hashlib
import json
from pathlib import Path
import subprocess
import sys

# Run from CAMPAIGN/code or from the project: both contain src/.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.language_schedule import night_window  # noqa: E402


def ablation_plan():
    """Campaign of 2026-11-06: capacity and DINO unfreezing, 80 epochs, 5000 scenes."""
    experiments = []
    for name, width, depth in [('baseline', 256, 4), ('depth6', 256, 6), ('width384', 384, 4)]:
        experiments.append(dict(name=name, d_model=width, mv_layers=depth, epochs=80,
            unfreeze=0, lr=1e-4, min_lr=3e-6, dino_lr=1e-6, warmup=750))
    for blocks in (0, 1, 2):
        experiments.append(dict(name=f'finetune_dino{blocks}', d_model=256, mv_layers=4,
            epochs=10, unfreeze=blocks, lr=2e-5, min_lr=2e-6, dino_lr=1e-6,
            warmup=100, initialize_from='baseline'))
    protocol = ('One seed (1337); same effective batch 16, microbatch 4; 80 epochs from scratch; '
                'three matched 10-epoch branches from baseline best (frozen control, last 1/2 DINO blocks); '
                '15M trainable parameter limit; weeknights 18:05-08:00 and weekends Europe/Paris.')
    return experiments, protocol


def data_scaling_plan():
    """Effect of the number of training scenes at a fixed compute budget."""
    common = dict(unfreeze=0, lr=1e-4, min_lr=3e-6, dino_lr=1e-6, warmup=750,
                  max_steps=50_000, eval_every=1000, select_on='objects')
    experiments = [dict(name=f'data{n}', d_model=256, mv_layers=4, train_scenes=n, **common)
                   for n in (2500, 5000, 10000)]
    experiments.append(dict(name='width384_data10000', d_model=384, mv_layers=4, train_scenes=10000, **common))
    protocol = ('One seed (1337); effective batch 16, microbatch 4; 50000 optimizer steps for every run '
                '(same compute, so 320/160/80 epochs for 2500/5000/10000 scenes); nested train subsets '
                '(first N scenes); same 1000 validation scenes; best.pt selected on the validation '
                'object loss (class + position + rotation), not the camera-dominated total; '
                '15M trainable parameter limit; weeknights 18:05-08:00 and weekends Europe/Paris.')
    return experiments, protocol


def dinov3_data_scaling_plan():
    """data_scaling (2026-11-08) unchanged except for the frozen DINOv3 ViT-S/16 backbone."""
    experiments, protocol = data_scaling_plan()
    for experiment in experiments:
        experiment['backbone'] = 'dinov3_small'
    protocol = ('Same as data_scaling (2026-11-08) with a frozen DINOv3 ViT-S/16 backbone '
                '(timm/vit_small_patch16_dinov3.lvd1689m) instead of DINOv2 ViT-S/14: 224 px views give '
                '14x14 = 196 patch tokens per view instead of 16x16 = 256; CLS and 4 register tokens dropped. '
                + protocol)
    return experiments, protocol


FEATURES_DINOV2S = {'path': '/Data/samuel.cordeiro/dino_features/occlusion_questions_dinov2s',
                    'layers': [4, 8, 12]}


def vision_ablations_plan():
    """Weekend of 2026-11-27: seeds, view fusion, sizes, DINO layer, rotation loss.

    Runs are listed by priority: whatever the weekend does not reach stays pending.
    """
    common = dict(d_model=256, mv_layers=4, unfreeze=0, lr=1e-4, min_lr=3e-6, dino_lr=1e-6, warmup=750,
                  max_steps=50_000, eval_every=2000, select_on='objects', micro_batch=16, seed=1337)

    def run(name, group, extra_args=(), **overrides):
        return dict(common, name=name, group=group, extra_args=list(extra_args), **overrides)

    experiments = [
        run('base_s1337', '0_seeds'),
        run('base_s2024', '0_seeds', seed=2024),
        run('base_s7', '0_seeds', seed=7),
        run('mv_per_view', '2_fusion', ['--mv-attention', 'per_view']),
        run('mv0', '2_fusion', mv_layers=0),
        run('no_cam_emb', '2_fusion', ['--no-camera-embedding']),
        run('layer08', '4_dino_layer', ['--dino-layers', '8']),
        run('layer04', '4_dino_layer', ['--dino-layers', '4']),
        run('layers04_08_12', '4_dino_layer', ['--dino-layers', '4', '8', '12']),
        run('geodesic', '5_rotation_loss', ['--rotation-loss', 'geodesic']),
        run('mv2', '3_sizes', mv_layers=2),
        run('mv6', '3_sizes', mv_layers=6),
        run('obj1', '3_sizes', ['--obj-layers', '1']),
        run('obj4', '3_sizes', ['--obj-layers', '4']),
        run('obj6', '3_sizes', ['--obj-layers', '6']),
        run('obj4_aux', '3_sizes', ['--obj-layers', '4', '--aux-loss']),
        run('cam2', '3_sizes', ['--cam-layers', '2']),
        run('cam4', '3_sizes', ['--cam-layers', '4']),
    ]
    # Second seed of every single-change ablation of groups 2, 4 and 5.
    for experiment in [e for e in experiments if e['group'] in ('2_fusion', '4_dino_layer', '5_rotation_loss')]:
        experiments.append(dict(experiment, name=experiment['name'] + '_s2024', seed=2024))
    experiments.append(run('view_dropout', '1_views', ['--view-dropout']))
    protocol = ('Cached frozen DINOv2 ViT-S/14 tokens (layers 4, 8, 12; LayerNorm applied; bf16, as the '
                'projection sees them under autocast), so no image decoding or backbone pass. Every run: '
                'data/occlusion_questions, 10000 train / 1000 val scenes, 50000 optimizer steps (80 epochs), '
                'batch 16 without accumulation (micro-batch 16: not comparable bit-for-bit with earlier '
                'micro-batch-4 campaigns), AdamW lr 1e-4 cosine to 3e-6, warmup 750, validation every 2000 '
                'steps, best.pt on validation objects_total. Reference: d_model 256, 4 multiview blocks, '
                '2 object / 1 camera decoder blocks, layer 12, Frobenius rotation loss, seed 1337. Each '
                'ablation changes one thing. After each run: eval-only probes (views subsets, permutation, '
                'occlusion strata), last.pt deleted. Crashed runs are recorded and skipped. Priority order; '
                'weeknights 18:05-08:00 and weekends Europe/Paris.')
    return experiments, protocol


def timing_plan():
    """Night of 2026-11-30: cost of vision_ablations runs on cached features, on every node.

    2000 of the 50000 steps for the lightest to the heaviest variants, probes included; the first
    allocation of each node also times its DINO feature extraction.
    """
    keep = ('base_s1337', 'mv0', 'mv_per_view', 'mv6', 'obj6', 'layers04_08_12')
    experiments, _ = vision_ablations_plan()
    experiments = [dict(e, max_steps=2000, eval_every=1000) for e in experiments if e['name'] in keep]
    protocol = ('Timing only, results are not comparable with full runs: vision_ablations settings cut to '
                '2000 steps (validation every 1000), the same runs on every node, each followed by the usual '
                'probes. Steady-state cost per step from metrics.jsonl elapsed_seconds.')
    return experiments, protocol


def multiview_variants_plan():
    """Night of 2026-12-01: does the model need several views on each dataset variant?

    Same runs on every dataset (one campaign per dataset), listed by priority. Reference:
    a small multi-view encoder (2 blocks), layer 12, Frobenius rotation loss, 8 views.
    view_dropout: view 0 plus a random subset of the others at every step; its probes give
    the error with 1, 2, 4 and 8 views. The _filtered runs also drop from the targets the
    objects with fewer than 100 visible pixels in every kept view.
    """
    common = dict(d_model=256, mv_layers=2, unfreeze=0, lr=1e-4, min_lr=3e-6, dino_lr=1e-6, warmup=750,
                  max_steps=50_000, eval_every=2000, select_on='objects', micro_batch=16, seed=1337)
    # Eight object queries on every dataset (variants with partial coverage have up to 7 objects),
    # so the runs only differ by their data.
    queries = ['--n-objects', '8']
    dropout = ['--view-dropout']
    filtered = dropout + ['--view-dropout-min-pixels', '100']

    def run(name, group, extra_args=(), **overrides):
        return dict(common, name=name, group=group, extra_args=queries + list(extra_args), **overrides)

    experiments = [
        run('view_dropout_mv2', '1_views', dropout),
        run('base_mv2', '0_reference'),
        run('base_mv0', '2_fusion', mv_layers=0),
        run('view_dropout_filtered_mv2', '1_views', filtered),
        run('view_dropout_mv0', '1_views', dropout, mv_layers=0),
        run('layer08_mv2', '4_dino_layer', ['--dino-layers', '8']),
        run('layer04_mv2', '4_dino_layer', ['--dino-layers', '4']),
        run('layers04_08_12_mv2', '4_dino_layer', ['--dino-layers', '4', '8', '12']),
        run('geodesic_mv2', '5_rotation_loss', ['--rotation-loss', 'geodesic']),
        run('view_dropout_filtered_mv0', '1_views', filtered, mv_layers=0),
    ]
    protocol = ('One campaign per dataset (data/mv_* variants; reference data/occlusion_questions_5000 = first '
                '5000 train / 500 val scenes of occlusion_questions, which only runs the first five runs), '
                '5000 train / 500 val scenes each. Cached frozen DINOv2 ViT-S/14 tokens (layers 4, 8, 12; '
                'reference: 12 only). 50000 steps, batch 16, AdamW 1e-4 cosine to 3e-6, warmup 750, '
                'validation every 2000 steps, best.pt on validation objects_total, seed 1337, 8 object queries. '
                'Reference model: d_model 256, 2 multi-view blocks, 2 object / 1 camera decoder blocks, layer 12, '
                'Frobenius rotation loss, 8 views. One change per run. Probes after each run (1/2/4/8 views, '
                'permutation, occlusion strata). The multi-view need is the gap between 1 and 8 views of '
                'view_dropout, and between base_mv2 and base_mv0.')
    return experiments, protocol


def multiview_reference_plan():
    """The first five multiview_variants runs, on the reference dataset (layer 12 only)."""
    experiments, protocol = multiview_variants_plan()
    return experiments[:5], protocol


PLANS = {'ablation': ablation_plan, 'data_scaling': data_scaling_plan,
         'dinov3_data_scaling': dinov3_data_scaling_plan, 'vision_ablations': vision_ablations_plan,
         'timing': timing_plan, 'multiview_variants': multiview_variants_plan,
         'multiview_reference': multiview_reference_plan}
# Manifest options of feature campaigns (see run_vision_campaign.py).
PLAN_OPTIONS = {'vision_ablations': dict(features=FEATURES_DINOV2S, continue_on_failure=True,
                                         min_free_quota_bytes=2_000_000_000, max_allocations=40),
                # per_node: every node runs the whole plan (run names suffixed with the node).
                'timing': dict(features=FEATURES_DINOV2S, continue_on_failure=True,
                               min_free_quota_bytes=2_000_000_000, max_allocations=3, per_node=True),
                # Features path filled in from the dataset name (one cache per dataset and node).
                'multiview_variants': dict(features={'path': None, 'layers': [4, 8, 12]}, continue_on_failure=True,
                                           min_free_quota_bytes=2_000_000_000, max_allocations=12),
                'multiview_reference': dict(features={'path': None, 'layers': [12]}, continue_on_failure=True,
                                            min_free_quota_bytes=2_000_000_000, max_allocations=12)}


def assign_nodes(experiments, nodes):
    """Round-robin in priority order: every node starts with the most important runs left.

    A run initialised from another one goes to that run's node, which trains it first.
    """
    for i, experiment in enumerate(experiments):
        parent = next((e for e in experiments if e['name'] == experiment.get('initialize_from')), None)
        experiment['node'] = parent['node'] if parent else nodes[i % len(nodes)]
    return experiments


def jobs_path(campaign, manifest, node):
    """One allocation chain per node; single-node campaigns keep their historical jobs.jsonl."""
    return campaign / ('jobs.jsonl' if len(manifest.get('nodes', [])) <= 1 else f'jobs_{node}.jsonl')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('campaign', type=Path)
    parser.add_argument('--project', type=Path)
    parser.add_argument('--dataset', type=Path)
    parser.add_argument('--plan', choices=sorted(PLANS), default='data_scaling')
    parser.add_argument('--nodes', default='bentley',
                        help='Comma-separated SallesInfo nodes, each with the venv in /Data (setup_campaign_nodes.sh)')
    parser.add_argument('--node', help='With --continue-campaign: the node whose chain continues')
    parser.add_argument('--continue-campaign', action='store_true')
    args = parser.parse_args()
    campaign = args.campaign.resolve()
    manifest_path = campaign / 'manifest.json'
    if not args.continue_campaign:
        if manifest_path.exists():
            raise ValueError('Campaign already exists; refusing duplicate submission')
        if not all((args.project, args.dataset)):
            parser.error('New campaigns require project and dataset')
        nodes = list(dict.fromkeys(n.strip() for n in args.nodes.split(',') if n.strip()))
        experiments, protocol = PLANS[args.plan]()
        if PLAN_OPTIONS.get(args.plan, {}).get('per_node'):
            experiments = [dict(e, name=f"{e['name']}_{node}", node=node) for node in nodes for e in experiments]
        else:
            experiments = assign_nodes(experiments, nodes)
        hashes = {str(p.relative_to(campaign / 'code')): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted((campaign / 'code').rglob('*')) if p.is_file() and '__pycache__' not in str(p)}
        manifest = dict(project=str(args.project.resolve()), python=str(args.project.resolve() / '.venv/bin/python'),
            dataset=str(args.dataset.resolve()), plan=args.plan, nodes=nodes,
            experiments=experiments, code_sha256=hashes, max_allocations=32,
            protocol=protocol)
        manifest.update(copy.deepcopy(PLAN_OPTIONS.get(args.plan, {})))
        if manifest.get('features', {}).get('path', '') is None:
            manifest['features']['path'] = f'/Data/samuel.cordeiro/dino_features/{args.dataset.resolve().name}_dinov2s'
        manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')
        manifest = json.loads(manifest_path.read_text())
        for node in nodes:
            if any(e['node'] == node for e in experiments):
                submit(campaign, manifest, node)
        return
    manifest = json.loads(manifest_path.read_text())
    nodes = manifest.get('nodes', ['bentley'])
    if args.node is None and len(nodes) > 1:
        parser.error('Multi-node campaign: --continue-campaign needs --node')
    submit(campaign, manifest, args.node or nodes[0])


def submit(campaign, manifest, node):
    jobs_file = jobs_path(campaign, manifest, node)
    previous = [json.loads(line) for line in jobs_file.read_text().splitlines()] if jobs_file.exists() else []
    if len(previous) >= manifest['max_allocations']:
        raise RuntimeError('Allocation cap reached; campaign paused for review')
    begin, end = night_window()
    minutes = min(120, int((end - begin).total_seconds() // 60) - 1)
    if minutes < 20:  # Too close to 08:00: wait for the next window.
        begin, end = night_window(end + timedelta(minutes=1))
        minutes = 120
    command = ['sbatch', '--parsable', f'--begin={begin:%Y-%m-%dT%H:%M:%S}',
        f'--deadline={end:%Y-%m-%dT%H:%M:%S}', f'--time={minutes}', f'--nodelist={node}',
        f'--job-name=vision-{node}', f'--output={campaign}/slurm_%j.log', '--kill-on-invalid-dep=yes']
    # Chain on the previous allocation only while Slurm still knows it: after a failed job
    # (e.g. 734), afterok plus --kill-on-invalid-dep would cancel the new job at once.
    if previous and subprocess.run(['squeue', '-h', '-j', previous[-1]['job_id']],
                                   capture_output=True, text=True).stdout.strip():
        command += [f'--dependency=afterok:{previous[-1]["job_id"]}']
    command += [str(campaign / 'code/scripts/vision_campaign_bentley.sbatch'), str(campaign), manifest['project'],
                str(minutes), node]
    job = subprocess.check_output(command, text=True, cwd=manifest['project']).strip().split(';')[0]
    with jobs_file.open('a') as f:
        f.write(json.dumps(dict(job_id=job, node=node, begin=begin.isoformat(), deadline=end.isoformat(),
                                minutes=minutes)) + '\n')
    print(f'Campaign: {campaign}\nNode: {node}\nSubmitted job: {job}\nBegin: {begin.isoformat()}\n'
          f'Deadline: {end.isoformat()}', flush=True)


if __name__ == '__main__':
    main()

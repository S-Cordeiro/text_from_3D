"""Evaluation-only probes of a best checkpoint trained on cached DINO features.

    python -m scripts.analyze_vision_ablation RUN --max-seconds 1800

1. Exports `best_validation_predictions.jsonl.gz` (all eight views), the input of
   `src.vision_metrics`, which this script then runs.
2. `ablation_probes.json`:
   - `views`: metrics when the model sees only k views (k = 1, 2, 4; 8 for
     reference). View 0 is always kept: it defines the reference frame of every
     target. The other views are drawn at random per scene (3 draws, fixed seeds)
     and keep their camera embeddings. Camera errors cover the kept views only.
     A model trained on 8 views sees an unfamiliar input: a first signal, not
     the clean measurement (that is the view-dropout run).
   - `permutation`: views 1..7 shuffled across camera slots (3 draws). A model
     that fuses views independently of their slot keeps its object metrics;
     cameras are scored against the image now in each slot.
   - `occlusion`: errors of every target object (eight views) grouped by the
     number of views where it is mostly visible (visible fraction >= 0.5).
"""
import argparse
import gzip
import json
from pathlib import Path
import signal
import time

import torch

from src.dataset.feature_dataset import FeatureSceneDataset
from src.losses.scene_loss import SceneLoss
from src.models.vision.model import SceneModel
from src.train import predict
from src.vision_metrics import analyze_run, scene_rows, stats, summarize

KEY_METRICS = {
    'object_position_error_mean': ('object_position_error', 'mean'),
    'cube_rotation_deg_mean': ('cube_rotation_error_deg', 'mean'),
    'cube_rotation_deg_median': ('cube_rotation_error_deg', 'median'),
    'cylinder_axis_deg_mean': ('cylinder_axis_error_deg', 'mean'),
    'class_accuracy': ('class_accuracy',),
    'count_accuracy': ('count_accuracy',),
    'missed_objects': ('missed_objects',),
    'false_positives': ('false_positives',),
    'camera_position_error_mean': ('camera_position_error', 'mean'),
    'camera_rotation_deg_mean': ('camera_rotation_error_deg', 'mean'),
}


def flatten(summary):
    out = {}
    for name, path in KEY_METRICS.items():
        value = summary
        for key in path:
            value = None if value is None else value.get(key)
        out[name] = value
    return out


def records(model, loss, dataset, device, choose, batch_size=25, budget=None):
    """One record per scene (vision_metrics format) for views chosen by choose(B, V).

    choose returns (order, view_ids): order (B, k) are the views fed, in slot order;
    view_ids (B, k) their camera slots, or None for slots 0..k-1.
    """
    for start in range(0, len(dataset), batch_size):
        if budget and budget():
            raise TimeoutError
        indices = range(start, min(start + batch_size, len(dataset)))
        tokens = torch.stack([dataset.tokens(i) for i in indices])
        order, view_ids = choose(len(indices), tokens.shape[1])
        fed = torch.stack([tokens[b, order[b]] for b in range(len(indices))])
        with torch.no_grad():
            pred = predict(model, fed, device, view_ids)
        slots = view_ids if view_ids is not None else torch.arange(order.shape[1]).expand_as(order)
        for b, i in enumerate(indices):
            target = dataset.targets[i]
            classes = target['objects']['classes'].to(device)
            positions = target['objects']['positions'].to(device)
            queries, objects = loss.matcher.forward(pred['objects']['class_logits'][b:b + 1],
                                                    pred['objects']['position'][b:b + 1],
                                                    [classes], [positions])[0]
            cams = {name: value[b, slots[b].to(device)].tolist() for name, value in pred['cameras'].items()}
            yield dict(
                scene=dataset.scene_names[i],
                predictions={'objects': {k: v[b].tolist() for k, v in pred['objects'].items()},
                             'cameras': cams},
                targets={'objects': {k: v.tolist() for k, v in target['objects'].items()},
                         'cameras': {k: v[order[b]].tolist() for k, v in target['cameras'].items()}},
                matched_query_indices=queries.tolist(), matched_target_indices=objects.tolist())


def condition_metrics(rows_source):
    scenes, objects, cameras, positions = [], [], [], []
    for record in rows_source:
        scene, scene_objects, scene_cameras = scene_rows(record)
        scenes.append(scene)
        objects.extend(scene_objects)
        cameras.extend(scene_cameras)
        positions.extend(record['targets']['objects']['positions'])
    return flatten(summarize(scenes, objects, cameras, positions)), objects


def occlusion_groups(objects, dataset):
    by_scene = {name: i for i, name in enumerate(dataset.scene_names)}
    groups = {}
    for row in objects:
        visibility = dataset.targets[by_scene[row['scene']]]['visibility']
        fraction = visibility['visible_fraction'][:, row['object']]
        unoccluded = visibility['unoccluded_pixels'][:, row['object']]
        visible_views = int((fraction >= 0.5).sum())
        occluded_views = int(((unoccluded > 0) & (fraction < 0.5)).sum())
        groups.setdefault(visible_views, []).append(dict(row, occluded_views=occluded_views))
    result = {}
    for visible_views, rows in sorted(groups.items()):
        found = [r for r in rows if r['position_error'] is not None]
        result[str(visible_views)] = {
            'objects': len(rows),
            'mean_occluded_views': sum(r['occluded_views'] for r in rows) / len(rows),
            'detected_share': sum(r['detected'] for r in rows) / len(rows),
            'class_accuracy': sum(r['class_correct'] for r in rows) / len(rows),
            'position_error': stats([r['position_error'] for r in found]),
            'cube_rotation_error_deg': stats([r['rotation_error_deg'] for r in found if r['target_class'] == 'cube']),
            'cylinder_axis_error_deg': stats(
                [r['rotation_error_deg'] for r in found if r['target_class'] == 'cylinder']),
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('run', type=Path)
    parser.add_argument('--max-seconds', type=float, required=True)
    parser.add_argument('--draws', type=int, default=3)
    args = parser.parse_args()
    start = time.monotonic()
    interrupted = False

    def stop(signum, frame):
        nonlocal interrupted
        interrupted = True
    for sig in (signal.SIGUSR1, signal.SIGTERM):
        signal.signal(sig, stop)

    def budget():
        return interrupted or time.monotonic() - start >= args.max_seconds

    config = json.loads((args.run / 'config.json').read_text())
    features = config['features']
    dataset = FeatureSceneDataset(features['path'], 'val', features['layers'])
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = SceneModel.from_checkpoint(args.run / 'best.pt', device=device)
    loss = SceneLoss(**{k: config['loss'][k] for k in ('weights', 'no_object_weight', 'class_cost', 'position_cost')})

    def all_views(B, V):
        return torch.arange(V).expand(B, V), None

    try:
        output = args.run / 'best_validation_predictions.jsonl.gz'
        if not output.exists():
            temporary = output.with_suffix('.tmp')
            with gzip.open(temporary, 'wt') as file:
                for record in records(model, loss, dataset, device, all_views, budget=budget):
                    file.write(json.dumps(record) + '\n')
            temporary.replace(output)
        analyze_run(args.run)

        probes = {'protocol': __doc__.split('2. ', 1)[1].strip(), 'views': {}, 'permutation': {}}
        full, objects = condition_metrics(records(model, loss, dataset, device, all_views, budget=budget))
        probes['views']['8'] = full
        probes['occlusion'] = occlusion_groups(objects, dataset)
        for k in (1, 2, 4):
            draws = []
            for draw in range(args.draws):
                generator = torch.Generator().manual_seed(1000 * k + draw)

                def subset(B, V, k=k, generator=generator):
                    ids = torch.stack([torch.cat((torch.zeros(1, dtype=torch.long),
                                                  torch.randperm(V - 1, generator=generator)[:k - 1] + 1))
                                       for _ in range(B)])
                    return ids, ids
                draws.append(condition_metrics(records(model, loss, dataset, device, subset, budget=budget))[0])
            probes['views'][str(k)] = {'draws': draws, 'mean': mean_of(draws)}
        draws = []
        for draw in range(args.draws):
            generator = torch.Generator().manual_seed(9000 + draw)

            def permuted(B, V, generator=generator):
                order = torch.stack([torch.cat((torch.zeros(1, dtype=torch.long),
                                                torch.randperm(V - 1, generator=generator) + 1))
                                     for _ in range(B)])
                return order, None
            draws.append(condition_metrics(records(model, loss, dataset, device, permuted, budget=budget))[0])
        probes['permutation'] = {'draws': draws, 'mean': mean_of(draws)}
    except TimeoutError:
        return 75
    (args.run / 'ablation_probes.json').write_text(json.dumps(probes, indent=2) + '\n')
    return 0


def mean_of(draws):
    return {key: (sum(d[key] for d in draws) / len(draws) if all(d[key] is not None for d in draws) else None)
            for key in draws[0]}


if __name__ == '__main__':
    raise SystemExit(main())

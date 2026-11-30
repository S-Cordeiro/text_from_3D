"""Errors of trivial predictors on the validation split, for scale (CPU, seconds).

    python -m scripts.trivial_vision_baselines FEATURES OUTPUT.json

Statistics are fitted on the train targets cached with the features, scored on
val with the same definitions as src.vision_metrics. Each object is scored
against its own target (perfect assignment), which flatters these baselines.
- class / count: majority value of train.
- position: mean train object position (camera-0 frame).
- cube rotation: a uniformly random rotation, and the identity.
- cylinder axis: a random axis, and the best constant axis of train (principal
  direction of the axes: upright cylinders seen from a tilted camera 0 share one).
- cameras 1..7: per-slot train mean position and per-slot mean rotation
  (mean matrix projected on SO(3)).
"""
import argparse
import json
from pathlib import Path

import torch

from src.vision_metrics import object_angle_deg, rotation_angle_deg, stats


def random_rotations(n, generator):
    q = torch.randn(n, 4, generator=generator, dtype=torch.float64)
    w, x, y, z = (q / q.norm(dim=1, keepdim=True)).unbind(1)
    return torch.stack([
        torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
        torch.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
        torch.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1),
    ], -2)


def project_rotation(matrix):
    u, _, vt = torch.linalg.svd(matrix)
    d = torch.sign(torch.det(u @ vt))
    return u @ torch.diag(torch.tensor([1.0, 1.0, float(d)], dtype=matrix.dtype)) @ vt


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('features', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    load = lambda split: torch.load(args.features / f'{split}_targets.pt', weights_only=False)['targets']
    train, val = load('train'), load('val')
    generator = torch.Generator().manual_seed(0)

    def objects(scenes):
        classes = torch.cat([t['objects']['classes'] for t in scenes])
        positions = torch.cat([t['objects']['positions'] for t in scenes]).double()
        rotations = torch.cat([t['objects']['rotations'] for t in scenes]).double()
        return classes, positions, rotations

    tc, tp, tr = objects(train)
    vc, vp, vr = objects(val)
    majority_class = int(tc.mode().values)
    counts = torch.tensor([len(t['objects']['classes']) for t in train])
    majority_count = int(counts.mode().values)
    mean_position = tp.mean(0)
    axes = tr[tc == 2][:, :, 2]
    best_axis = torch.linalg.eigh(axes.T @ axes).eigenvectors[:, -1]
    cube_rotations = vr[vc == 0]
    random_cubes = random_rotations(len(cube_rotations), generator)
    cylinder_axes = vr[vc == 2][:, :, 2]
    random_axes = torch.randn(len(cylinder_axes), 3, generator=generator, dtype=torch.float64)
    random_axes /= random_axes.norm(dim=1, keepdim=True)

    def axis_error(axis, target):
        return float(torch.rad2deg(torch.acos((axis * target).sum().abs().clamp(max=1))))

    identity = torch.eye(3, dtype=torch.float64)
    result = {
        'protocol': __doc__.split('\n\n', 2)[2].strip(),
        'train_scenes': len(train), 'val_scenes': len(val),
        'class_accuracy_majority': float((vc == majority_class).double().mean()),
        'majority_class': majority_class,
        'count_accuracy_majority': sum(len(t['objects']['classes']) == majority_count for t in val) / len(val),
        'majority_count': majority_count,
        'object_position_error_train_mean': stats((vp - mean_position).norm(dim=1).tolist()),
        'cube_rotation_deg_random': stats([object_angle_deg(p, t, 0) for p, t in zip(random_cubes, cube_rotations)],
                                          threshold=10),
        'cube_rotation_deg_identity': stats([object_angle_deg(identity, t, 0) for t in cube_rotations], threshold=10),
        'cylinder_axis_deg_random': stats([axis_error(a, t) for a, t in zip(random_axes, cylinder_axes)],
                                          threshold=10),
        'cylinder_axis_deg_best_constant': stats([axis_error(best_axis, t) for t in cylinder_axes], threshold=10),
    }
    cam_pos = torch.stack([t['cameras']['positions'] for t in train]).double()
    cam_rot = torch.stack([t['cameras']['rotations'] for t in train]).double()
    mean_cam_pos = cam_pos.mean(0)
    mean_cam_rot = torch.stack([project_rotation(m) for m in cam_rot.mean(0)])
    position_errors, rotation_errors = [], []
    for t in val:
        for k in range(1, len(t['cameras']['positions'])):
            position_errors.append(float((t['cameras']['positions'][k].double() - mean_cam_pos[k]).norm()))
            rotation_errors.append(rotation_angle_deg(mean_cam_rot[k], t['cameras']['rotations'][k].double()))
    result['camera_position_error_slot_mean'] = stats(position_errors)
    result['camera_rotation_deg_slot_mean'] = stats(rotation_errors)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: v for k, v in result.items() if k != 'protocol'}, indent=1))


if __name__ == '__main__':
    main()

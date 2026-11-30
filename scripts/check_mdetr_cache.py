"""GPU check that cached DINO tokens are the ones MDETR computes from the images.

    python -m scripts.check_mdetr_cache data/occlusion_questions FEATURES --scenes 32

For the first validation scenes, DINOv2 runs on the PNGs exactly as in
src/train_mdetr.py (bf16 autocast) and is compared with the cache: a wrong scene
order or a stale cache gives a low cosine. Exit 1 on mismatch.
"""
import argparse
import json
from pathlib import Path

import torch

from src.train_mdetr import FrozenEncoders, SceneFeatures, SceneImages, scene_dirs


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('dataset', type=Path)
    parser.add_argument('features', type=Path)
    parser.add_argument('--scenes', type=int, default=32)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    device = torch.device('cuda')
    paths = scene_dirs(args.dataset, 'val')
    images, cache = SceneImages(paths), SceneFeatures(args.features, 'val', 12, paths)
    from transformers import AutoModel
    dino = AutoModel.from_pretrained('facebook/dinov2-small').eval().to(device)
    worst, diffs = 1.0, []
    for i in range(min(args.scenes, len(paths))):
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            live = dino(pixel_values=images[i][1].to(device)).last_hidden_state[:, 1:].float()
        cached = cache[i][1].to(device).float()
        cosine = torch.nn.functional.cosine_similarity(live.flatten(), cached.flatten(), dim=0).item()
        worst = min(worst, cosine)
        diffs.append((live - cached).abs().max().item())
    # The other scene as a control: what a misalignment would look like.
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
        other = dino(pixel_values=images[1][1].to(device)).last_hidden_state[:, 1:].float()
    shifted = torch.nn.functional.cosine_similarity(other.flatten(), cache[0][1].to(device).float().flatten(),
                                                    dim=0).item()
    result = {'scenes': len(diffs), 'worst_cosine': worst, 'max_abs_diff': max(diffs),
              'wrong_scene_cosine': shifted, 'ok': worst > 0.99 and shifted < worst - 0.05}
    print(json.dumps(result), flush=True)
    if args.output:
        args.output.write_text(json.dumps(result, indent=2) + '\n')
    raise SystemExit(0 if result['ok'] else 1)


if __name__ == '__main__':
    main()

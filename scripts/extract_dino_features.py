"""Precompute frozen DINOv2 ViT-S/14 patch tokens once, for fast vision ablations.

    python -m scripts.extract_dino_features DATASET OUT --layers 4 8 12

For each split, writes in OUT:
- `{split}_layer{L:02d}.bin`: raw bf16 tokens, shape (scenes, views, 256, 384),
  the model's final LayerNorm applied to the output of block L (as DINOv2's
  `get_intermediate_layers(norm=True)`). Layer 12 equals `last_hidden_state`,
  i.e. exactly what `VisualEncoder` feeds to its projection; bf16 is the
  precision that projection sees under autocast anyway. CLS token dropped.
- `{split}_targets.pt`: SceneDataset targets per scene, plus per-view visibility
  (`visible_fraction` and `unoccluded_pixels`, shape (views, objects)).
- `{split}.done`, then `meta.json`. A split with a `.done` marker is skipped, so an
  interrupted extraction simply restarts the unfinished split.

Store OUT outside the home quota (Bentley: /Data/samuel.cordeiro).
"""
import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoImageProcessor, AutoModel

from src.dataset.scene_dataset import SceneDataset, collate_scenes

MODEL = 'facebook/dinov2-small'


def visibility(scene_path, n_views):
    """(views, objects) visible fraction and unoccluded pixel count of each object."""
    truth = json.loads((scene_path / 'ground_truth.json').read_text())
    ids = [obj['id'] for obj in truth['objects']]
    fraction = torch.zeros(n_views, len(ids))
    unoccluded = torch.zeros(n_views, len(ids))
    for v, camera in enumerate(truth['cameras']):
        for entry in camera.get('visibility', []):
            if entry['object'] in ids:
                i = ids.index(entry['object'])
                # None: out of frame (nothing to occlude), so not visible in that view.
                fraction[v, i] = entry['visible_fraction'] or 0.0
                unoccluded[v, i] = entry['unoccluded_pixels']
    return fraction, unoccluded


def detach_from_workers(value):
    """Deep copy of a target: a tensor received from a DataLoader worker keeps a
    shared-memory handle (a file descriptor) open for as long as it lives, and
    keeping 10 000 scenes of them exhausts `ulimit -n` (job 545, 2026-11-27)."""
    if isinstance(value, torch.Tensor):
        return value.clone()
    if isinstance(value, dict):
        return {key: detach_from_workers(item) for key, item in value.items()}
    return value


def extract_split(dataset_root, out, split, layers, model, transform, device, workers):
    dataset = SceneDataset(dataset_root, split=split, transform=transform)
    loader = DataLoader(dataset, batch_size=4, collate_fn=collate_scenes, num_workers=workers)
    first = dataset[0]['images']
    n_views, height, width = first.shape[0], first.shape[2], first.shape[3]
    n_tokens = (height // 14) * (width // 14)
    shape = (len(dataset), n_views, n_tokens, model.config.hidden_size)
    arrays = {layer: np.memmap(out / f'{split}_layer{layer:02d}.bin', dtype=np.uint16, mode='w+', shape=shape)
              for layer in layers}
    targets, start, index = [], time.monotonic(), 0
    with torch.no_grad():
        for batch in loader:
            images = batch['images'].to(device)
            B, V = images.shape[:2]
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
                hidden = model(pixel_values=images.flatten(0, 1), output_hidden_states=True).hidden_states
            for layer in layers:
                tokens = model.layernorm(hidden[layer])[:, 1:, :].to(torch.bfloat16)
                tokens = tokens.reshape(B, V, *tokens.shape[1:]).cpu()
                arrays[layer][index:index + B] = tokens.view(torch.int16).numpy().view(np.uint16)
            for b, target in enumerate(batch['targets']):
                target = detach_from_workers(target)
                fraction, unoccluded = visibility(dataset.scene_paths[index + b], V)
                target['visibility'] = {'visible_fraction': fraction, 'unoccluded_pixels': unoccluded}
                targets.append(target)
            index += B
            if index % 1000 < B:
                print(f'{split}: {index}/{len(dataset)} scenes, {time.monotonic() - start:.0f} s', flush=True)
    for array in arrays.values():
        array.flush()
    torch.save({'scenes': [p.name for p in dataset.scene_paths], 'targets': targets},
               out / f'{split}_targets.pt')
    (out / f'{split}.done').write_text(json.dumps({'scenes': len(dataset), 'shape': list(shape)}) + '\n')
    return {'scenes': len(dataset), 'shape': list(shape), 'seconds': time.monotonic() - start}


def main():
    # Every kept target tensor would otherwise hold a shared-memory file descriptor.
    torch.multiprocessing.set_sharing_strategy('file_system')
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('dataset', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--layers', type=int, nargs='+', default=[12])
    parser.add_argument('--splits', nargs='+', default=['train', 'val'])
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    if not all(1 <= layer <= 12 for layer in args.layers):
        parser.error('DINOv2 ViT-S has blocks 1 to 12')
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = AutoModel.from_pretrained(MODEL).to(device).eval()
    processor = AutoImageProcessor.from_pretrained(MODEL)

    def transform(image):
        return processor(images=image, do_rescale=False, do_resize=False,
                         do_center_crop=False, return_tensors='pt')['pixel_values'][0]

    meta_path = args.out / 'meta.json'
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    if meta and meta['layers'] != sorted(args.layers):
        parser.error(f'{args.out} already holds layers {meta["layers"]}')
    meta.update(model=MODEL, dataset=str(args.dataset.resolve()), layers=sorted(args.layers),
                dtype='bfloat16 stored as uint16', normalization='final LayerNorm on each block output, CLS dropped')
    meta.setdefault('splits', {})
    for split in args.splits:
        if (args.out / f'{split}.done').exists():
            print(f'{split}: already extracted', flush=True)
            continue
        meta['splits'][split] = extract_split(args.dataset, args.out, split, sorted(args.layers),
                                              model, transform, device, args.workers)
        meta['splits'][split]['finished_at'] = datetime.now(timezone.utc).isoformat()
        meta_path.write_text(json.dumps(meta, indent=2) + '\n')
    print(json.dumps(meta, indent=2), flush=True)


if __name__ == '__main__':
    main()

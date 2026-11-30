"""Scenes as cached DINO tokens (scripts/extract_dino_features.py) instead of images."""

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


class FeatureSceneDataset(Dataset):
    """Same samples as SceneDataset, with ``images`` replaced by cached tokens.

    ``images`` is a bf16 tensor (V, T, 384 * len(layers)): the requested DINO
    layers concatenated on the channel axis. Targets are SceneDataset's, with an
    extra ``visibility`` entry used only by the analyses. The scene list must
    match the dataset split, so features never pair with the wrong labels.
    """

    def __init__(self, features, split, layers, dataset_root=None):
        self.features = Path(features)
        meta = json.loads((self.features / 'meta.json').read_text())
        if split not in meta['splits'] or not (self.features / f'{split}.done').exists():
            raise FileNotFoundError(f'No complete {split} features in {self.features}')
        missing = sorted(set(layers) - set(meta['layers']))
        if missing:
            raise ValueError(f'Layers {missing} were not extracted (available: {meta["layers"]})')
        self.layers = list(layers)
        self.shape = tuple(meta['splits'][split]['shape'])
        stored = torch.load(self.features / f'{split}_targets.pt', weights_only=False)
        self.scene_names, self.targets = stored['scenes'], stored['targets']
        root = Path(dataset_root or meta['dataset'])
        self.directory = root / split
        self.scene_paths = [self.directory / name for name in self.scene_names]
        if dataset_root is not None:
            actual = sorted(p.name for p in self.directory.glob('scene_*') if p.is_dir())
            if actual != self.scene_names:
                raise ValueError(f'Cached {split} scenes do not match {self.directory}')
        self.split = split
        self._arrays = None  # opened lazily, once per DataLoader worker

    def __len__(self):
        return len(self.scene_names)

    def arrays(self):
        if self._arrays is None:
            self._arrays = [np.memmap(self.features / f'{self.split}_layer{layer:02d}.bin',
                                      dtype=np.uint16, mode='r', shape=self.shape)
                            for layer in self.layers]
        return self._arrays

    def tokens(self, index):
        parts = [torch.from_numpy(np.array(array[index])).view(torch.bfloat16) for array in self.arrays()]
        return parts[0] if len(parts) == 1 else torch.cat(parts, dim=-1)

    def __getitem__(self, index):
        return {'images': self.tokens(index), 'targets': self.targets[index]}

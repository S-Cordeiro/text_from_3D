from pathlib import Path

import numpy as np
import torch


class MultiRootLoader:
    """Contiguous (B, T) token windows read in order from the shards of several
    prepared directories (e.g. data/language then data/language_extra).

    There is no shifted target: masked language modeling predicts tokens in
    place. Shards are identified by directory/file so that
    identical file names in different roots stay distinct.
    """

    def __init__(self, B, T, roots, split, vocab_size=50257):
        if B <= 0 or T <= 0:
            raise ValueError('B and T must be positive')
        self.B, self.T, self.vocab_size = B, T, vocab_size
        self.shards = []
        for root in roots:
            found = sorted(Path(root).glob(f'{split}_*.npy'))
            self.shards += found
        if not self.shards:
            raise ValueError(f'No {split}_*.npy shards in {list(map(str, roots))}')
        self.reset()

    def _key(self, path):
        return f'{path.parent.name}/{path.name}'

    def _load_shard(self):
        self.tokens = np.load(self.shards[self.current_shard], mmap_mode='r', allow_pickle=False)
        if self.tokens.ndim != 1 or self.tokens.dtype.kind not in 'iu':
            raise ValueError('Token shards must be one-dimensional integer arrays')
        if len(self.tokens) < self.B * self.T:
            raise ValueError(f'{self.shards[self.current_shard]} needs at least B*T tokens')

    def reset(self):
        self.current_shard = 0
        self.current_position = 0
        self.epoch = 0
        self._load_shard()

    def total_tokens(self):
        """Tokens actually served per pass (each shard's tail shorter than B*T is skipped)."""
        windows = 0
        for path in self.shards:
            n = np.load(path, mmap_mode='r', allow_pickle=False).shape[0]
            windows += n // (self.B * self.T)
        return windows * self.B * self.T

    def next_batch(self):
        B, T = self.B, self.T
        if self.current_position + B * T > len(self.tokens):
            self.current_shard += 1
            if self.current_shard == len(self.shards):
                self.current_shard, self.epoch = 0, self.epoch + 1
            self.current_position = 0
            self._load_shard()
        window = self.tokens[self.current_position:self.current_position + B * T].astype(np.int64)
        self.current_position += B * T
        if window.max() >= self.vocab_size:
            raise ValueError('Token IDs outside the vocabulary')
        return torch.from_numpy(window).view(B, T)

    def state_dict(self):
        return dict(batch_size=self.B, block_size=self.T, vocab_size=self.vocab_size,
                    shards=[(self._key(p), p.stat().st_size) for p in self.shards],
                    current_shard=self.current_shard, current_position=self.current_position,
                    epoch=self.epoch)

    def load_state_dict(self, state):
        current = self.state_dict()
        for key in ('batch_size', 'block_size', 'vocab_size', 'shards'):
            if state[key] != current[key]:
                raise ValueError(f'Cannot resume: data loader {key} changed')
        shard, position = state['current_shard'], state['current_position']
        if not 0 <= shard < len(self.shards) or position < 0 or position % (self.B * self.T):
            raise ValueError('Invalid data loader position in checkpoint')
        self.current_shard, self.epoch = shard, state['epoch']
        self._load_shard()
        if position > len(self.tokens):
            raise ValueError('Checkpoint position exceeds shard length')
        self.current_position = position

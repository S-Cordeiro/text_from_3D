"""CPU checks for BERT pretraining: size, masking, RoPE, Muon, padding, exact resume.

    python -m scripts.check_bert
"""
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

from src.models.blocks import RotaryEmbedding, apply_rotary
from src.models.language.bert import (BERT, BertConfig, EOT_TOKEN, MASK_TOKEN, mask_tokens, pad_batch)


def check_size_and_optimizers():
    model = BERT(BertConfig())
    total = sum(p.numel() for p in model.parameters())
    assert 45e6 < total < 55e6, total
    muon, adamw = model.configure_optimizers(adam_lr=8e-4, muon_lr=0.02)
    in_muon = [p for g in muon.param_groups for p in g['params']]
    in_adamw = [p for g in adamw.param_groups for p in g['params']]
    ids = [id(p) for p in in_muon + in_adamw]
    assert len(ids) == len(set(ids)) == len(list(model.parameters())), 'each parameter in exactly one optimizer'
    assert all(p.ndim == 2 for p in in_muon)
    assert any(p is model.wte.weight for p in in_adamw), 'embedding (tied output) goes to AdamW'
    assert model.mlm_head.embedding.weight is model.wte.weight
    print(f'size ok: {total / 1e6:.1f}M parameters, {sum(p.numel() for p in in_muon) / 1e6:.1f}M with Muon')
    (adamw_only,) = model.configure_optimizers(adam_lr=8e-4, muon_lr=0.02, optimizer='adamw')
    ids = [id(p) for g in adamw_only.param_groups for p in g['params']]
    assert len(ids) == len(set(ids)) == len(list(model.parameters())), 'adamw ablation: every parameter once'
    hidden = {id(p) for p in in_muon}
    for group in adamw_only.param_groups:
        if {id(p) for p in group['params']} == hidden:
            assert group['weight_decay'] == 0.0 and group['lr'] == 8e-4
            break
    else:
        raise AssertionError('adamw ablation: the hidden matrices must form one group')
    print('adamw ablation ok: one optimizer, hidden matrices at the AdamW lr')


def check_rope():
    torch.manual_seed(0)
    cos, sin = RotaryEmbedding(16, 64)(64)
    q, k = torch.randn(16), torch.randn(16)
    def score(m, n):
        qm = apply_rotary(q.expand(1, 1, 64, 16), cos, sin)[0, 0, m]
        kn = apply_rotary(k.expand(1, 1, 64, 16), cos, sin)[0, 0, n]
        return (qm @ kn).item()
    assert abs(score(3, 1) - score(40, 38)) < 1e-4, 'q.k must depend on m - n only'
    assert abs(score(3, 1) - score(1, 3)) > 1e-3, 'and on its sign'
    model = BERT(BertConfig(block_size=16, n_layer=2, n_head=2, n_embd=32)).eval()
    idx = torch.tensor([[5, 6, 7, 8]])
    swapped = model.encode(idx.flip(1)).flip(1)
    assert not torch.allclose(model.encode(idx), swapped, atol=1e-4), 'the encoder must see word order'
    print('rope ok: attention scores depend on relative positions only')


def check_muon():
    """One torch.optim.Muon step from zero weights, without momentum: the update
    is the orthogonalized gradient, whose singular values all land near 1
    (condition number 30 here; five iterations cannot lift much smaller ones)."""
    torch.manual_seed(0)
    for shape in ((64, 64), (192, 64), (64, 170)):
        k = min(shape)
        U = torch.linalg.qr(torch.randn(shape[0], k))[0]
        V = torch.linalg.qr(torch.randn(shape[1], k))[0]
        weight = torch.nn.Parameter(torch.zeros(shape))
        weight.grad = U @ torch.diag(torch.logspace(-1.5, 0, k)) @ V.T
        torch.optim.Muon([weight], lr=1.0, momentum=0.0, nesterov=False, weight_decay=0.0,
                         adjust_lr_fn='original').step()
        update = -weight.detach() / max(1.0, shape[0] / shape[1]) ** 0.5
        s = torch.linalg.svdvals(update)
        assert 0.6 < s.min() and s.max() < 1.25, (shape, s.min(), s.max())
    print('muon ok: the update is the gradient with every singular value set near 1')


def check_masking():
    tokens = torch.randint(0, 50000, (64, 256))
    tokens[:, ::50] = EOT_TOKEN
    inputs, labels = mask_tokens(tokens, torch.Generator().manual_seed(0))
    chosen = labels != -100
    share = chosen.float().mean().item()
    assert 0.28 < share < 0.32, share
    assert not chosen[tokens == EOT_TOKEN].any(), 'EOT must never be masked'
    assert (labels[chosen] == tokens[chosen]).all()
    assert (inputs[~chosen] == tokens[~chosen]).all()
    as_mask = (inputs[chosen] == MASK_TOKEN).float().mean().item()
    kept = (inputs[chosen] == tokens[chosen]).float().mean().item()
    assert 0.77 < as_mask < 0.83 and 0.08 < kept < 0.13, (as_mask, kept)
    print(f'masking ok: {share:.3f} chosen, {as_mask:.2f} [MASK], {kept:.2f} kept')


def check_padding():
    torch.manual_seed(0)
    model = BERT(BertConfig(block_size=32, n_layer=2, n_head=2, n_embd=32)).eval()
    short, long = [5, 6, 7], [8, 9, 10, 11, 12, 13]
    idx, mask = pad_batch([short, long])
    batched = model.encode(idx, mask)
    alone = model.encode(torch.tensor([short]))
    assert torch.allclose(batched[0, :3], alone[0], atol=1e-5), 'padding changes real tokens'
    print('padding ok: padded keys are ignored')


def run(args, cwd):
    return subprocess.run([sys.executable, '-m', 'src.train_bert', *args], cwd=cwd,
                          capture_output=True, text=True)


def check_resume(optimizer='muon'):
    project = Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        rng = np.random.default_rng(0)
        for name, n_shards in (('language', 2), ('language_extra', 1)):
            root = tmp / name
            root.mkdir()
            for i in range(n_shards):
                np.save(root / f'train_{i:06d}.npy', rng.integers(0, 1000, 3000).astype(np.uint16))
            if name == 'language':
                np.save(root / 'val_000000.npy', rng.integers(0, 1000, 2000).astype(np.uint16))
        common = ['--data-roots', str(tmp / 'language'), str(tmp / 'language_extra'),
                  '--device', 'cpu', '--batch-size', '4', '--block-size', '64',
                  '--total-batch-size', '512', '--n-layer', '2', '--n-head', '2', '--n-embd', '32',
                  '--warmup-steps', '2', '--eval-every', '4', '--eval-batches', '2', '--log-every', '2']
        # 3 shards x 3000 tokens = 33 windows of 256 tokens, 2 per step: 20 steps cross
        # both roots and wrap around to the first shard.
        common += ['--max-steps', '20', '--optimizer', optimizer]
        straight = run(common + ['--out-dir', str(tmp / 'straight')], project)
        assert straight.returncode == 0, straight.stderr
        sessions = 0
        while True:
            sessions += 1
            result = run(common + ['--out-dir', str(tmp / 'pieces'), '--max-seconds', '0'], project)
            if result.returncode == 0:
                break
            assert result.returncode == 75, result.stderr
            assert sessions < 20
        a = torch.load(tmp / 'straight/bert_final.pt', weights_only=True)
        b = torch.load(tmp / 'pieces/bert_final.pt', weights_only=True)
        for key in a['model']:
            assert torch.equal(a['model'][key], b['model'][key]), f'{key} differs after resume'
        assert a['history'] == b['history']
        assert not (tmp / 'pieces/last.pt').exists()
        print(f'resume ok ({optimizer}): {sessions} sessions give the same weights and validation history as one run')
        print(f"final val loss {a['history'][-1]['val_loss']:.3f}")


if __name__ == '__main__':
    check_size_and_optimizers()
    check_rope()
    check_muon()
    check_masking()
    check_padding()
    check_resume('muon')
    check_resume('adamw')

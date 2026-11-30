"""CPU checks for the MDETR-style VQA model and its training script.

    python -m scripts.check_mdetr

1. Padded question tokens change nothing (the attention masks hold).
2. Sharing the image projection through scene_index equals repeating the scenes.
3. Gradients reach every trainable parameter.
4. A tiny model overfits a fixed batch (the answer is learnable from the text).
5. train_mdetr runs end to end on a synthetic dataset with a tiny BERT,
   then resumes after interruptions (needs DINOv2-small in the Hugging Face cache).
6. --features (cached DINO tokens) trains exactly like images up to bf16 rounding;
   --vision single and --vision none run end to end.
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from src.models.language.bert import BERT, BertConfig
from src.models.mdetr import MDETR, MDETRConfig

TINY = dict(answers=['left', 'right', 'yes', 'no'], d_model=32, n_head=4, n_encoder_layers=2,
            n_decoder_layers=2, n_object_queries=2, dropout=0.0, visual_dim=12, text_dim=16,
            n_views=8, patches_per_view=4)


def check_masks_and_sharing():
    torch.manual_seed(0)
    model = MDETR(MDETRConfig(**TINY)).eval()
    patches = torch.randn(2, 8, 4, 12)
    text = torch.randn(3, 5, 16)
    mask = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1], [1, 1, 0, 0, 0]], dtype=torch.bool)
    index = torch.tensor([0, 1, 1])
    shared = model(patches, text, mask, index)
    repeated = model(patches[index], text, mask)
    assert torch.allclose(shared, repeated, atol=1e-5), 'scene_index sharing differs from repetition'
    noisy = text.clone()
    noisy[~mask] = 100.0  # garbage in padded positions
    assert torch.allclose(model(patches, noisy, mask, index), shared, atol=1e-5), 'padding leaks'
    print('masks ok: padded words are ignored; scene sharing is exact')


def check_gradients_and_overfit():
    torch.manual_seed(0)
    model = MDETR(MDETRConfig(**TINY))
    patches = torch.randn(4, 8, 4, 12)
    text = torch.randn(4, 5, 16)
    mask = torch.ones(4, 5, dtype=torch.bool)
    targets = torch.tensor([0, 1, 2, 3])
    loss = model.loss(model(patches, text, mask), targets)
    loss.backward()
    missing = [n for n, p in model.named_parameters() if p.grad is None or not p.grad.abs().sum()]
    assert not missing, f'no gradient for {missing}'
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for _ in range(150):
        optimizer.zero_grad()
        loss = model.loss(model(patches, text, mask), targets)
        loss.backward()
        optimizer.step()
    assert loss.item() < 0.05, loss.item()
    print(f'gradients ok on every parameter; overfit loss {loss.item():.4f}')


def make_dataset(root):
    rng = np.random.default_rng(0)
    for split, n in (('train', 4), ('val', 2)):
        for s in range(n):
            scene = root / split / f'scene_{s:06d}'
            scene.mkdir(parents=True)
            cameras = []
            for v in range(8):
                Image.fromarray(rng.integers(0, 255, (224, 224, 3), dtype=np.uint8)).save(scene / f'view_{v}.png')
                cameras.append({'image': f'view_{v}.png'})
            (scene / 'ground_truth.json').write_text(json.dumps({'cameras': cameras}))
            questions = [{'id': f'scene_{s:06d}_q{q:02d}', 'family': 'A', 'template': f'T{q % 2}',
                          'question': f'Is the cube {"left" if q % 2 else "right"} of camera {q}?',
                          'answer': ['left', 'right', 'yes', 'no'][q % 4]} for q in range(4)]
            (scene / 'questions.json').write_text(json.dumps({'scene_id': scene.name, 'questions': questions}))


def check_training_script():
    project = Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        make_dataset(tmp / 'data')
        bert = BERT(BertConfig(block_size=64, n_layer=1, n_head=2, n_embd=16))
        torch.save({'model': bert.state_dict(), 'config': vars(bert.config)}, tmp / 'bert.pt')
        common = [sys.executable, '-m', 'src.train_mdetr', '--dataset', str(tmp / 'data'),
                  '--bert-checkpoint', str(tmp / 'bert.pt'), '--device', 'cpu', '--workers', '0',
                  '--epochs', '3', '--scenes-per-batch', '2', '--d-model', '32', '--n-head', '4',
                  '--encoder-layers', '1', '--decoder-layers', '1', '--warmup-steps', '1',
                  '--eval-every', '2', '--log-every', '1']
        straight = subprocess.run(common + ['--out-dir', str(tmp / 'straight')], cwd=project,
                                  capture_output=True, text=True)
        assert straight.returncode == 0, straight.stderr[-3000:]
        sessions = 0
        while True:
            sessions += 1
            result = subprocess.run(common + ['--out-dir', str(tmp / 'pieces'), '--max-seconds', '0'],
                                    cwd=project, capture_output=True, text=True)
            if result.returncode == 0:
                break
            assert result.returncode == 75, result.stderr[-3000:]
            assert sessions < 10
        final = json.loads((tmp / 'straight/final_eval.json').read_text())
        assert {'val_select', 'val_report', 'best'} <= set(final)
        assert (tmp / 'pieces/final_eval.json').exists() and not (tmp / 'pieces/last.pt').exists()
        print(f"training script ok: 6 steps straight and in {sessions} sessions; "
              f"best step {final['best']['step']}")
        check_features_and_vision(tmp, common, project)


def write_feature_cache(data, out):
    """The format of scripts/extract_dino_features.py (layer 12 only), from the real DINOv2."""
    from src.train_mdetr import FrozenEncoders, SceneImages, scene_dirs
    dino = FrozenEncoders.__new__(FrozenEncoders)
    torch.nn.Module.__init__(dino)
    from transformers import AutoModel
    dino.dino = AutoModel.from_pretrained('facebook/dinov2-small').eval()
    dino.cached, dino.vision = False, 'all'
    out.mkdir()
    splits = {}
    for split in ('train', 'val'):
        paths = scene_dirs(data, split)
        images = torch.stack([SceneImages(paths)[i][1] for i in range(len(paths))])
        tokens = dino.patches(images).to(torch.bfloat16)
        array = np.memmap(out / f'{split}_layer12.bin', dtype=np.uint16, mode='w+', shape=tuple(tokens.shape))
        array[:] = tokens.view(torch.uint16).numpy()
        array.flush()
        torch.save({'scenes': [p.name for p in paths], 'targets': [None] * len(paths)}, out / f'{split}_targets.pt')
        (out / f'{split}.done').write_text('ok')
        splits[split] = {'scenes': len(paths), 'shape': list(tokens.shape)}
    (out / 'meta.json').write_text(json.dumps({'layers': [12], 'dataset': str(data), 'splits': splits}))


def first_loss(run):
    return next(json.loads(l)['loss'] for l in (run / 'metrics.jsonl').read_text().splitlines() if 'loss' in l)


def check_features_and_vision(tmp, common, project):
    write_feature_cache(tmp / 'data', tmp / 'features')
    one_epoch = [a if a != '3' else '1' for a in common]  # --epochs 1
    def run(name, *extra):
        result = subprocess.run(one_epoch + ['--out-dir', str(tmp / name), *extra], cwd=project,
                                capture_output=True, text=True)
        assert result.returncode == 0, result.stderr[-3000:]
        return tmp / name
    images = run('images')
    cached = run('cached', '--features', str(tmp / 'features'))
    gap = abs(first_loss(images) - first_loss(cached))
    assert gap < 1e-2, f'cached features train differently: loss gap {gap}'
    for vision in ('single', 'none'):
        out = run(f'vision_{vision}', '--features', str(tmp / 'features'), '--vision', vision)
        assert 'multiview/True' in json.loads((out / 'final_eval.json').read_text())['val_select']['argmax'] \
            or 'multiview/None' in json.loads((out / 'final_eval.json').read_text())['val_select']['argmax']
    print(f'features ok: same first loss as images (gap {gap:.1e}); --vision single/none run end to end')


if __name__ == '__main__':
    check_masks_and_sharing()
    check_gradients_and_overfit()
    check_training_script()

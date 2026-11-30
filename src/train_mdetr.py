"""Train the MDETR-style VQA model (src/models/mdetr) on the multi-view questions.

Frozen inputs, computed on the fly at every step:
  - DINOv2 ViT-S/14 patch tokens of the 8 views (8 x 256 tokens of 384), once
    per scene and shared by all its questions; with `--features`, read from the
    cache of scripts/extract_dino_features.py instead (same tokens, no images);
  - BERT (src/train_bert.py) embeddings of the question tokens.
Only the fusion encoder, the decoder and the answer classifier are trained,
with a cross-entropy over the global answer vocabulary (answers of the
training questions).

`--vision single` keeps only view 0 and `--vision none` drops the image (blind,
question-only control). Accuracies are also split by `requires_multiview`.

A batch holds `--scenes-per-batch` scenes and all their questions (16 each).
Evaluation reports two accuracies on the two validation halves (the first
selects best.pt, the second is only reported):
  - `argmax`: the best answer among the whole vocabulary;
  - `template`: the best answer among those seen for the question's template
    in training.

Interruptible: on budget or SIGUSR1/SIGTERM it saves last.pt
and exits 75; the same command resumes.

    python -m src.train_mdetr --dataset data/occlusion_questions \
        --bert-checkpoint runs/bert_.../bert_final.pt --out-dir runs/mdetr
"""
import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
import json
import math
from pathlib import Path
import signal
import time

import numpy as np
from PIL import Image
import torch

from src.models.language.bert import BERT, pad_batch
from src.models.language.tokenizer import Tokenizer
from src.models.mdetr import MDETR, MDETRConfig

RESUME_EXIT = 75
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


# --------------------------------------------------------------------------
# Data


def scene_dirs(root, split):
    directory = Path(root) / split
    paths = sorted(p for p in directory.glob('scene_*') if p.is_dir())
    if not paths:
        raise FileNotFoundError(f'No scenes in {directory}')
    return paths


def accuracy_table(records, predictions):
    groups = defaultdict(lambda: [0, 0])
    for r, p in zip(records, predictions):
        for key in ('all', f"family/{r['family']}", f"template/{r['template']}",
                    f"multiview/{r['requires_multiview']}"):
            groups[key][0] += p == r['answer']
            groups[key][1] += 1
    return {k: {'accuracy': c / n, 'n': n} for k, (c, n) in sorted(groups.items())}


def prior_baseline(train, halves):
    """Most frequent train answer of each template: what text-only priors give for free."""
    counts = defaultdict(Counter)
    for r in train:
        counts[r['template']][r['answer']] += 1
    majority = {t: c.most_common(1)[0][0] for t, c in counts.items()}
    return {name: accuracy_table(records, [majority.get(r['template']) for r in records])
            for name, records in halves.items()}


def load_scenes(root, split, tokenizer, max_scenes=None):
    """Scene paths and one record per question (`scene` = index in the scene list)."""
    paths = scene_dirs(root, split)[:max_scenes]
    records = []
    for scene, path in enumerate(paths):
        data = json.loads((path / 'questions.json').read_text())
        if data['scene_id'] != path.name:
            raise ValueError(f'questions.json does not match {path}')
        for q in data['questions']:
            records.append({'id': q['id'], 'scene': scene, 'family': q['family'],
                            'template': q['template'], 'question': q['question'],
                            'requires_multiview': q.get('requires_multiview'),
                            'answer': q['answer'], 'tokens': tokenizer.encode(q['question'])})
    return paths, records


class SceneImages(torch.utils.data.Dataset):
    """The views of one scene, normalized for DINOv2: (V, 3, H, W)."""

    def __init__(self, paths):
        self.paths = paths

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        truth = json.loads((self.paths[index] / 'ground_truth.json').read_text())
        views = []
        for camera in truth['cameras']:
            with Image.open(self.paths[index] / camera['image']) as image:
                pixels = np.asarray(image.convert('RGB'), dtype=np.float32) / 255.0
            tensor = torch.from_numpy(pixels).permute(2, 0, 1)
            views.append((tensor - IMAGENET_MEAN) / IMAGENET_STD)
        return index, torch.stack(views)


class SceneFeatures(torch.utils.data.Dataset):
    """Cached DINO tokens of one scene: (V, P, 384) bf16, for the same scene list as `paths`."""

    def __init__(self, features, split, layer, paths):
        from src.dataset.feature_dataset import FeatureSceneDataset
        self.cache = FeatureSceneDataset(features, split, [layer])
        names = [p.name for p in paths]
        if self.cache.scene_names[:len(names)] != names:
            raise ValueError(f'Cached {split} scenes in {features} do not match the dataset scenes')
        self.n = len(names)

    def __len__(self):
        return self.n

    def __getitem__(self, index):
        return index, self.cache.tokens(index)


def collate(samples):
    return [i for i, _ in samples], torch.stack([x for _, x in samples])


class FrozenEncoders(torch.nn.Module):
    """DINOv2 patch tokens and BERT token embeddings, without gradients."""

    def __init__(self, bert_checkpoint, cached=False, vision='all'):
        super().__init__()
        self.cached, self.vision = cached, vision
        self.dino = None
        if not cached and vision != 'none':
            from transformers import AutoModel
            self.dino = AutoModel.from_pretrained('facebook/dinov2-small').eval().requires_grad_(False)
        self.bert = BERT.from_checkpoint(bert_checkpoint).requires_grad_(False)

    def train(self, mode=True):
        return super().train(False)  # always in eval mode (no dropout)

    @torch.no_grad()
    def patches(self, images):
        """(S, V, P, 384) patch tokens from images (S, V, 3, H, W) or cached tokens (S, V, P, 384)."""
        keep = {'all': images.shape[1], 'single': 1, 'none': 0}[self.vision]
        images = images[:, :keep]
        if self.cached:
            return images.float()  # bf16 on disk; autocast brings it back to bf16 on GPU
        S, V = images.shape[:2]
        if V == 0:
            return images.new_zeros(S, 0, 0, 384)
        tokens = self.dino(pixel_values=images.flatten(0, 1)).last_hidden_state[:, 1:]  # drop CLS
        return tokens.reshape(S, V, tokens.shape[1], tokens.shape[2])

    @torch.no_grad()
    def text(self, token_lists, device):
        idx, mask = pad_batch(token_lists, device)
        return self.bert.encode(idx, mask), mask


# --------------------------------------------------------------------------
# Evaluation


@torch.no_grad()
def evaluate(model, encoders, loader, by_scene, answer_ids, template_mask, device, autocast):
    """Predictions (argmax over all answers, and within the template's answers) per question id."""
    model.eval()
    predictions = {}
    answers = model.config.answers
    for scenes, images in loader:
        rows = [r for s in scenes for r in by_scene[s]]
        if not rows:
            continue
        with autocast:
            patches = encoders.patches(images.to(device))
            text, mask = encoders.text([r['tokens'] for r in rows], device)
            local = {s: i for i, s in enumerate(scenes)}
            index = torch.tensor([local[r['scene']] for r in rows], device=device)
            logits = model(patches, text, mask, index).float()
        allowed = torch.stack([template_mask[r['template']] for r in rows]).to(device)
        best = logits.argmax(-1).tolist()
        within = logits.masked_fill(~allowed, float('-inf')).argmax(-1).tolist()
        for r, a, b in zip(rows, best, within):
            predictions[r['id']] = (answers[a], answers[b])
    model.train()
    return predictions


def report(records, predictions):
    return {'argmax': accuracy_table(records, [predictions[r['id']][0] for r in records]),
            'template': accuracy_table(records, [predictions[r['id']][1] for r in records])}


# --------------------------------------------------------------------------
# Training


def lr_factor(step, warmup, total, min_ratio):
    if step < warmup:
        return (step + 1) / warmup
    progress = min(1.0, (step - warmup) / max(1, total - warmup))
    return min_ratio + 0.5 * (1 - min_ratio) * (1 + math.cos(math.pi * progress))


def atomic_save(payload, path):
    temporary = path.with_suffix('.tmp')
    torch.save(payload, temporary)
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--bert-checkpoint', type=Path, required=True)
    parser.add_argument('--out-dir', type=Path, required=True)
    parser.add_argument('--features', type=Path,
                        help='Cached DINO tokens (scripts/extract_dino_features.py) instead of images')
    parser.add_argument('--dino-layer', type=int, default=12, help='Cached layer to use with --features')
    parser.add_argument('--vision', choices=('all', 'single', 'none'), default='all',
                        help='All 8 views, view 0 only, or no image (blind control)')
    parser.add_argument('--train-scenes', type=int, help='Use only the first N training scenes')
    parser.add_argument('--max-val-scenes', type=int, help='Debug: fewer validation scenes')
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--scenes-per-batch', type=int, default=2, help='Each scene brings its ~16 questions')
    parser.add_argument('--d-model', type=int, default=256)
    parser.add_argument('--n-head', type=int, default=8)
    parser.add_argument('--encoder-layers', type=int, default=6)
    parser.add_argument('--decoder-layers', type=int, default=6)
    parser.add_argument('--object-queries', type=int, default=5)
    parser.add_argument('--dropout', type=float, default=0.1)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--min-lr-ratio', type=float, default=0.1)
    parser.add_argument('--warmup-steps', type=int, default=1000)
    parser.add_argument('--weight-decay', type=float, default=1e-4)
    parser.add_argument('--eval-every', type=int, default=2500)
    parser.add_argument('--log-every', type=int, default=50)
    parser.add_argument('--max-seconds', type=float, help='Save last.pt and exit 75 after this budget')
    parser.add_argument('--save-seconds', type=float, default=900)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--seed', type=int, default=1337)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    started = time.monotonic()
    stop = {'requested': False}
    signal.signal(signal.SIGUSR1, lambda *_: stop.update(requested=True))
    signal.signal(signal.SIGTERM, lambda *_: stop.update(requested=True))

    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    autocast = torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda')
    tokenizer = Tokenizer()

    train_paths, train = load_scenes(args.dataset, 'train', tokenizer, args.train_scenes)
    val_paths, val = load_scenes(args.dataset, 'val', tokenizer, args.max_val_scenes)
    n_val = len(val_paths)
    halves = {'val_select': [r for r in val if r['scene'] < n_val // 2],
              'val_report': [r for r in val if r['scene'] >= n_val // 2]}
    answers = sorted({r['answer'] for r in train})
    answer_ids = {a: i for i, a in enumerate(answers)}
    template_mask = {}  # answers seen in training for each template
    for r in train:
        mask = template_mask.setdefault(r['template'], torch.zeros(len(answers), dtype=torch.bool))
        mask[answer_ids[r['answer']]] = True
    missing = {r['template'] for r in val} - set(template_mask)
    if missing:
        raise ValueError(f'Validation templates absent from training: {sorted(missing)}')
    unseen = sum(r['answer'] not in answer_ids for r in val)
    print(f'{len(train)} train / {len(val)} val questions; {len(answers)} answers; '
          f'{unseen} val answers unseen in train', flush=True)
    train_by_scene, val_by_scene = defaultdict(list), defaultdict(list)
    for r in train:
        train_by_scene[r['scene']].append(r)
    for r in val:
        val_by_scene[r['scene']].append(r)

    if args.features is None and args.dino_layer != 12:
        parser.error('--dino-layer needs --features (the on-the-fly path uses the last layer)')
    encoders = FrozenEncoders(args.bert_checkpoint, args.features is not None, args.vision).to(device)
    config = MDETRConfig(answers=answers, d_model=args.d_model, n_head=args.n_head,
                         n_encoder_layers=args.encoder_layers, n_decoder_layers=args.decoder_layers,
                         n_object_queries=args.object_queries, dropout=args.dropout,
                         visual_dim=384, text_dim=encoders.bert.config.n_embd)

    def scenes_dataset(paths, split):
        if args.features is not None:
            return SceneFeatures(args.features, split, args.dino_layer, paths)
        return SceneImages(paths)
    torch.manual_seed(args.seed)  # same initialization whether or not DINO was loaded first
    model = MDETR(config).to(device)
    model.train()
    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    optimizer = torch.optim.AdamW([{'params': decay, 'weight_decay': args.weight_decay},
                                   {'params': no_decay, 'weight_decay': 0.0}],
                                  lr=args.lr, betas=(0.9, 0.999), fused=device.type == 'cuda')

    steps_per_epoch = len(train_paths) // args.scenes_per_batch
    total_steps = args.epochs * steps_per_epoch
    step, best = 0, {'accuracy': -1.0, 'step': None}
    last_path, best_path = out / 'last.pt', out / 'best.pt'
    if last_path.exists():
        state = torch.load(last_path, map_location='cpu', weights_only=False)
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        step, best = state['step'], state['best']
        torch.set_rng_state(state['rng_cpu'])
        print(f'resumed from {last_path} at step {step}', flush=True)
    else:
        (out / 'config.json').write_text(json.dumps({
            'arguments': {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            'model': asdict(config), 'train_questions': len(train), 'val_questions': len(val),
            'steps_per_epoch': steps_per_epoch, 'total_steps': total_steps,
            'trainable_parameters': sum(p.numel() for p in model.parameters()),
        }, indent=2) + '\n')
        (out / 'prior_baseline.json').write_text(json.dumps(prior_baseline(train, halves), indent=2))

    val_loader = torch.utils.data.DataLoader(scenes_dataset(val_paths, 'val'), batch_size=8, num_workers=args.workers,
                                             collate_fn=collate)

    def checkpoint_payload():
        return {'model': model.state_dict(), 'config': asdict(config), 'step': step,
                'args': {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}}

    def save_last():
        atomic_save({**checkpoint_payload(), 'optimizer': optimizer.state_dict(), 'best': best,
                     'rng_cpu': torch.get_rng_state()}, last_path)
        print(f'saved {last_path} at step {step}', flush=True)

    def log(entry):
        with (out / 'metrics.jsonl').open('a') as file:
            file.write(json.dumps(entry) + '\n')

    def run_eval():
        nonlocal best
        predictions = evaluate(model, encoders, val_loader, val_by_scene, answer_ids, template_mask,
                               device, autocast)
        result = {name: report(records, predictions) for name, records in halves.items()}
        select = result['val_select']['template']['all']['accuracy']
        families = {k.split('/')[1]: round(v['accuracy'], 3)
                    for k, v in result['val_select']['template'].items() if k.startswith('family/')}
        print(f"eval step {step} | select {select:.4f} (argmax "
              f"{result['val_select']['argmax']['all']['accuracy']:.4f}) | report "
              f"{result['val_report']['template']['all']['accuracy']:.4f} | {families}", flush=True)
        log({'step': step, 'eval': result})
        if select > best['accuracy']:
            best = {'accuracy': select, 'step': step}
            atomic_save(checkpoint_payload(), best_path)
        return predictions

    train_scenes = scenes_dataset(train_paths, 'train')
    last_save = time.monotonic()
    loss_sum, correct, seen, tick = 0.0, 0, 0, time.monotonic()
    while step < total_steps:
        epoch, position = divmod(step, steps_per_epoch)
        order = torch.randperm(len(train_paths), generator=torch.Generator().manual_seed(args.seed + epoch))
        order = order[:steps_per_epoch * args.scenes_per_batch].tolist()
        loader = torch.utils.data.DataLoader(
            torch.utils.data.Subset(train_scenes, order[position * args.scenes_per_batch:]),
            batch_size=args.scenes_per_batch, num_workers=args.workers, collate_fn=collate,
            pin_memory=device.type == 'cuda', persistent_workers=False)
        for scenes, images in loader:
            rows = [r for s in scenes for r in train_by_scene[s]]
            targets = torch.tensor([answer_ids[r['answer']] for r in rows], device=device)
            factor = lr_factor(step, args.warmup_steps, total_steps, args.min_lr_ratio)
            for group in optimizer.param_groups:
                group['lr'] = args.lr * factor
            with autocast:
                patches = encoders.patches(images.to(device, non_blocking=True))
                text, mask = encoders.text([r['tokens'] for r in rows], device)
                local = {s: i for i, s in enumerate(scenes)}
                index = torch.tensor([local[r['scene']] for r in rows], device=device)
                logits = model(patches, text, mask, index)
            loss = model.loss(logits, targets)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            step += 1
            loss_sum += loss.item()
            correct += (logits.argmax(-1) == targets).sum().item()
            seen += len(rows)
            if step % args.log_every == 0:
                elapsed = time.monotonic() - tick
                entry = {'step': step, 'epoch': epoch, 'loss': loss_sum / args.log_every,
                         'train_accuracy': correct / seen, 'grad_norm': float(norm), 'lr': args.lr * factor}
                print(f"step {step}/{total_steps} | epoch {epoch} | loss {entry['loss']:.4f} "
                      f"| acc {entry['train_accuracy']:.3f} | norm {float(norm):.2f} "
                      f"| lr {entry['lr']:.2e} | {args.log_every / elapsed:.1f} it/s", flush=True)
                log(entry)
                loss_sum, correct, seen, tick = 0.0, 0, 0, time.monotonic()
            if step % args.eval_every == 0 or step == total_steps:
                run_eval()
            out_of_time = args.max_seconds is not None and time.monotonic() - started > args.max_seconds
            if (stop['requested'] or out_of_time) and step < total_steps:
                save_last()
                print('stopping early; resume by running the same command again', flush=True)
                raise SystemExit(RESUME_EXIT)
            if time.monotonic() - last_save > args.save_seconds:
                save_last()
                last_save = time.monotonic()
            if step % steps_per_epoch == 0:
                break  # next epoch: new order

    # Final report with the selected checkpoint.
    model.load_state_dict(torch.load(best_path, map_location='cpu', weights_only=False)['model'])
    predictions = evaluate(model, encoders, val_loader, val_by_scene, answer_ids, template_mask, device, autocast)
    result = {name: report(records, predictions) for name, records in halves.items()}
    (out / 'final_eval.json').write_text(json.dumps({'best': best, **result}, indent=2))
    with (out / 'val_predictions.jsonl').open('w') as file:
        for name, records in halves.items():
            for r in records:
                argmax, within = predictions[r['id']]
                file.write(json.dumps({'id': r['id'], 'split': name, 'template': r['template'],
                                       'answer': r['answer'], 'argmax': argmax, 'template_argmax': within}) + '\n')
    (out / 'status.json').write_text(json.dumps({'completed': True, 'best': best}))
    last_path.unlink(missing_ok=True)
    print(f"done | best step {best['step']} | val_select {best['accuracy']:.4f} | val_report "
          f"{result['val_report']['template']['all']['accuracy']:.4f}", flush=True)


if __name__ == '__main__':
    main()

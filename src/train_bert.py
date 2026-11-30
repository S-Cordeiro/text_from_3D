"""Single-GPU BERT pretraining by masked language modeling on the FineWeb-Edu shards.

Reads contiguous windows of `--block-size` GPT-2 tokens from every prepared
directory in order (default: data/language then data/language_extra), masks
30% of the tokens as in ModernBERT (80% [MASK], 10% random, 10% unchanged;
never <|endoftext|>) and predicts them. By default the run makes exactly one
pass over the training tokens.

Two optimizers share one schedule (linear warmup, cosine decay to
--min-lr-ratio of the peak): Muon for the hidden 2D matrices, AdamW for the
tied embedding / output matrix, biases and LayerNorm gains. `--optimizer adamw`
(ablation) puts the hidden matrices in AdamW too, at --adam-lr.

Interruptible: after `--max-seconds` or on SIGUSR1/SIGTERM it saves last.pt
(weights, optimizer, data position, masking RNG) and exits with code 75; the
same command resumes exactly. On completion it writes bert_final.pt (weights
and config only) and deletes last.pt.

    python -m src.train_bert --out-dir runs/bert --compile
"""
import argparse
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import signal
import time

import torch

from src.models.language.bert import BERT, BertConfig, GPT2_VOCAB, mask_tokens
from src.models.language.data import MultiRootLoader

RESUME_EXIT = 75


def lr_factor(step, warmup_steps, max_steps, min_ratio):
    """Multiplier of each optimizer's peak learning rate."""
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    ratio = min(1.0, (step - warmup_steps) / max(1, max_steps - 1 - warmup_steps))
    return min_ratio + 0.5 * (1.0 + math.cos(math.pi * ratio)) * (1.0 - min_ratio)


def atomic_save(payload, path):
    temporary = path.with_suffix('.tmp')
    torch.save(payload, temporary)
    temporary.replace(path)


def main():
    started = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data-roots', type=Path, nargs='+',
                        default=[Path('data/language'), Path('data/language_extra')])
    parser.add_argument('--out-dir', type=Path, required=True)
    parser.add_argument('--max-seconds', type=float, help='Save last.pt and exit 75 after this budget')
    parser.add_argument('--save-seconds', type=float, default=900)
    parser.add_argument('--batch-size', type=int, default=64, help='Sequences per micro-batch')
    parser.add_argument('--block-size', type=int, default=256)
    parser.add_argument('--total-batch-size', type=int, default=65536, help='Tokens per optimizer step')
    parser.add_argument('--n-layer', type=int, default=8)
    parser.add_argument('--n-head', type=int, default=8)
    parser.add_argument('--n-embd', type=int, default=512)
    parser.add_argument('--max-steps', type=int, help='Default: one pass over the training tokens')
    parser.add_argument('--warmup-steps', type=int, default=2000)
    parser.add_argument('--adam-lr', type=float, default=8e-4, help='Peak AdamW learning rate')
    parser.add_argument('--muon-lr', type=float, default=0.02, help='Peak Muon learning rate')
    parser.add_argument('--muon-momentum', type=float, default=0.95)
    parser.add_argument('--min-lr-ratio', type=float, default=0.1, help='Final / peak learning rate')
    parser.add_argument('--weight-decay', type=float, default=0.01, help='AdamW, embedding only')
    parser.add_argument('--muon-weight-decay', type=float, default=0.0,
                        help='Weight decay of the hidden matrices (also with --optimizer adamw)')
    parser.add_argument('--optimizer', choices=['muon', 'adamw'], default='muon',
                        help='Update rule of the hidden matrices; adamw is the ablation baseline')
    parser.add_argument('--mask-prob', type=float, default=0.3)
    parser.add_argument('--eval-every', type=int, default=1000)
    parser.add_argument('--eval-batches', type=int, default=40)
    parser.add_argument('--log-every', type=int, default=50)
    parser.add_argument('--compile', action='store_true')
    parser.add_argument('--seed', type=int, default=1337)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()

    stop = {'reason': None}

    def request_stop(signum, frame):
        stop['reason'] = f'signal {signal.Signals(signum).name}'

    for signum in (signal.SIGTERM, signal.SIGINT, signal.SIGUSR1):
        signal.signal(signum, request_stop)

    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    last_path = out / 'last.pt'
    checkpoint = torch.load(last_path, map_location='cpu', weights_only=False) if last_path.exists() else None
    if checkpoint:
        # The schedule and the architecture are those of the first session.
        saved = checkpoint['args']
        for key in ('data_roots', 'batch_size', 'block_size', 'total_batch_size', 'n_layer', 'n_head',
                    'n_embd', 'max_steps', 'warmup_steps', 'adam_lr', 'muon_lr', 'muon_momentum',
                    'min_lr_ratio', 'weight_decay', 'muon_weight_decay', 'mask_prob', 'eval_every', 'eval_batches', 'seed', 'compile'):
            setattr(args, key, saved[key])
        args.optimizer = saved.get('optimizer', 'muon')  # runs before the option existed used Muon
        args.data_roots = [Path(p) for p in args.data_roots]
    elif (out / 'bert_final.pt').exists():
        parser.error(f'{out} already holds a finished run')

    B, T = args.batch_size, args.block_size
    if args.total_batch_size % (B * T):
        parser.error('total-batch-size must be divisible by batch-size * block-size')
    grad_accum = args.total_batch_size // (B * T)
    device = torch.device(args.device)
    if device.type == 'cuda':
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA requested but unavailable')
        if device.index is None:
            device = torch.device('cuda', 0)  # set_device rejects a device without an index
        torch.cuda.set_device(device)
        torch.set_float32_matmul_precision('high')
    torch.manual_seed(args.seed)

    config = BertConfig(**checkpoint['config']) if checkpoint else BertConfig(
        block_size=T, n_layer=args.n_layer, n_head=args.n_head, n_embd=args.n_embd)
    train_loader = MultiRootLoader(B, T, args.data_roots, 'train', GPT2_VOCAB)
    if args.max_steps is None:
        args.max_steps = train_loader.total_tokens() // args.total_batch_size
    if not 0 <= args.warmup_steps < args.max_steps:
        parser.error('Require 0 <= warmup-steps < max-steps')
    if not 0 <= args.min_lr_ratio <= 1 or not 0 < args.mask_prob < 1:
        parser.error('Require 0 <= min-lr-ratio <= 1 and 0 < mask-prob < 1')

    # Fixed validation set: the first eval_batches windows of the validation
    # shards, masked once with a dedicated generator.
    val_roots = [r for r in args.data_roots if any(r.glob('val_*.npy'))]
    val_loader = MultiRootLoader(B, T, val_roots[:1], 'val', GPT2_VOCAB)
    val_generator = torch.Generator().manual_seed(args.seed + 1)
    val_batches = [mask_tokens(val_loader.next_batch(), val_generator, args.mask_prob)
                   for _ in range(args.eval_batches)]

    model = BERT(config).to(device)
    optimizers = model.configure_optimizers(args.adam_lr, args.muon_lr, args.weight_decay,
                                            args.muon_momentum, args.muon_weight_decay, optimizer=args.optimizer)
    encode = torch.compile(model.encode) if args.compile else model.encode
    autocast = torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda')
    mask_generator = torch.Generator(device=device).manual_seed(args.seed)

    step, history = 0, []
    if checkpoint:
        model.load_state_dict(checkpoint['model'])
        for optimizer, state in zip(optimizers, checkpoint['optimizers']):
            optimizer.load_state_dict(state)
        train_loader.load_state_dict(checkpoint['train_loader'])
        mask_generator.set_state(checkpoint['mask_rng'])
        torch.set_rng_state(checkpoint['rng_cpu'])
        step, history = checkpoint['step'], checkpoint['history']
        print(f'resumed step {step}/{args.max_steps}; shard {train_loader.current_shard}, '
              f'token {train_loader.current_position}', flush=True)
        del checkpoint
    else:
        (out / 'config.json').write_text(json.dumps({
            'model': asdict(config),
            'arguments': {k: [str(p) for p in v] if k == 'data_roots' else str(v) if isinstance(v, Path) else v
                          for k, v in vars(args).items()},
            'parameters': sum(p.numel() for p in model.parameters()),
            'hidden_matrix_parameters': sum(p.numel() for p in model.muon_parameters()),
            'train_tokens_per_pass': train_loader.total_tokens(),
            'accumulation_steps': grad_accum,
        }, indent=2) + '\n')
    print(f'{sum(p.numel() for p in model.parameters()):,} parameters '
          f'({sum(p.numel() for p in model.muon_parameters()):,} in hidden matrices, {args.optimizer}) '
          f'| {grad_accum} accumulation steps '
          f'| {args.max_steps} steps of {args.total_batch_size} tokens', flush=True)

    def log(entry, line):
        print(line, flush=True)
        with (out / 'metrics.jsonl').open('a') as file:
            file.write(json.dumps(entry) + '\n')

    def save_last():
        atomic_save({
            'model': model.state_dict(), 'config': asdict(config),
            'optimizers': [optimizer.state_dict() for optimizer in optimizers],
            'step': step, 'history': history, 'train_loader': train_loader.state_dict(),
            'mask_rng': mask_generator.get_state(), 'rng_cpu': torch.get_rng_state(),
            'args': {k: [str(p) for p in v] if k == 'data_roots' else str(v) if isinstance(v, Path) else v
                     for k, v in vars(args).items()},
        }, last_path)
        print(f'saved {last_path} at step {step}', flush=True)

    def mlm_loss(inputs, labels):
        with autocast:
            hidden = encode(inputs)
            selected = labels != -100
            logits = model.mlm_head(hidden[selected])
        targets = labels[selected]
        loss = torch.nn.functional.cross_entropy(logits.float(), targets)
        return loss, (logits.argmax(-1) == targets).float().mean()

    @torch.no_grad()
    def evaluate():
        model.eval()
        loss = accuracy = 0.0
        for inputs, labels in val_batches:
            l, a = mlm_loss(inputs.to(device), labels.to(device))
            loss += l.item() / len(val_batches)
            accuracy += a.item() / len(val_batches)
        model.train()
        return loss, accuracy

    model.train()
    last_save = time.monotonic()
    tick, tick_step = time.monotonic(), step
    loss_sum = acc_sum = 0.0
    while step < args.max_steps:
        factor = lr_factor(step, args.warmup_steps, args.max_steps, args.min_lr_ratio)
        for optimizer in optimizers:
            for group in optimizer.param_groups:
                group['lr'] = group['initial_lr'] * factor
            optimizer.zero_grad(set_to_none=True)
        for _ in range(grad_accum):
            tokens = train_loader.next_batch().to(device, non_blocking=True)
            inputs, labels = mask_tokens(tokens, mask_generator, args.mask_prob)
            loss, accuracy = mlm_loss(inputs, labels)
            (loss / grad_accum).backward()
            loss_sum += loss.detach() / grad_accum  # tensors: no GPU sync per micro-batch
            acc_sum += accuracy.detach() / grad_accum
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        for optimizer in optimizers:
            optimizer.step()
        step += 1
        if step % args.log_every == 0:
            elapsed = time.monotonic() - tick
            n = step - tick_step
            entry = {'step': step, 'loss': float(loss_sum) / n, 'accuracy': float(acc_sum) / n,
                     'lr_factor': factor,
                     'grad_norm': float(norm), 'tokens_per_second': n * args.total_batch_size / elapsed,
                     'epoch': train_loader.epoch}
            log(entry, f"step {step}/{args.max_steps} | loss {entry['loss']:.4f} | acc {entry['accuracy']:.3f} "
                       f"| lr x{factor:.3f} | norm {float(norm):.2f} | {entry['tokens_per_second']:.0f} tok/s")
            tick, tick_step, loss_sum, acc_sum = time.monotonic(), step, 0.0, 0.0
        if step % args.eval_every == 0 or step == args.max_steps:
            val_loss, val_acc = evaluate()
            history.append({'step': step, 'val_loss': val_loss, 'val_accuracy': val_acc})
            log({'step': step, 'val_loss': val_loss, 'val_accuracy': val_acc},
                f'eval step {step} | val loss {val_loss:.4f} | val acc {val_acc:.3f}')
        out_of_time = args.max_seconds is not None and time.monotonic() - started > args.max_seconds
        if (stop['reason'] or out_of_time) and step < args.max_steps:
            save_last()
            print(f"stopping at step {step}: {stop['reason'] or 'time budget reached'}; "
                  'resume by running the same command again', flush=True)
            raise SystemExit(RESUME_EXIT)
        if time.monotonic() - last_save > args.save_seconds:
            save_last()
            last_save = time.monotonic()

    final = out / 'bert_final.pt'
    atomic_save({'model': model.state_dict(), 'config': asdict(config), 'step': step,
                 'history': history, 'tokenizer': 'gpt2+[MASK]+[PAD]'}, final)
    (out / 'status.json').write_text(json.dumps({'completed': True, 'step': step,
                                                 'final': history[-1] if history else None}) + '\n')
    last_path.unlink(missing_ok=True)
    print(f'done: {final}', flush=True)


if __name__ == '__main__':
    main()

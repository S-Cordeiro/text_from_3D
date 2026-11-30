"""Resumable night campaign of controlled vision runs."""
import argparse
import json
from pathlib import Path
import subprocess
import signal
import sys
import time


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def home_quota_free_bytes():
    """Free bytes under the home quota (`quota -w`), or None when unavailable."""
    try:
        lines = subprocess.run(['quota', '-w'], capture_output=True, text=True, timeout=30).stdout.splitlines()
        for line in lines:
            fields = line.split()
            if len(fields) >= 4 and fields[1].rstrip('*').isdigit() and fields[2].isdigit():
                used, limit = int(fields[1].rstrip('*')), int(fields[3]) or int(fields[2])
                return (limit - used) * 1024
    except (OSError, subprocess.SubprocessError, ValueError):
        pass
    return None


def features_ready(manifest):
    root = Path(manifest['features']['path'])
    return all((root / f'{split}.done').exists() for split in ('train', 'val'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('campaign', type=Path)
    parser.add_argument('--seconds', type=int, required=True)
    parser.add_argument('--node', help='Run only the experiments assigned to this node (multi-node campaigns)')
    args = parser.parse_args()
    campaign = args.campaign.resolve()
    manifest = read_json(campaign / 'manifest.json')
    nodes = manifest.get('nodes') or [args.node]
    multi = len(nodes) > 1
    node = args.node or nodes[0]
    if multi and node not in nodes:
        raise SystemExit(f'Node {node} is not in the campaign nodes {nodes}')
    # Shared files are written by the first node only; every node trains its own share.
    primary = node == nodes[0]
    suffix = f'_{node}' if multi else ''
    experiments = [e for e in manifest['experiments'] if e.get('node', node) == node]
    python = manifest['python']
    end = time.monotonic() + args.seconds
    def request_stop(signum, frame):
        nonlocal end
        end = time.monotonic()
    for sig in (signal.SIGUSR1, signal.SIGTERM):
        signal.signal(sig, request_stop)
    def remaining():
        return int(end - time.monotonic())
    def run(command, cwd, logfile):
        print('RUN', command, flush=True)
        with Path(logfile).open('a') as output:
            subprocess.run(command, cwd=cwd, stdout=output, stderr=subprocess.STDOUT, check=True)
    features = manifest.get('features')
    if features and not features_ready(manifest):
        if remaining() < 2400:
            return 75
        started = time.time()
        run([python, '-u', '-m', 'scripts.extract_dino_features', manifest['dataset'], features['path'],
             '--layers', *map(str, features['layers']), '--workers', '12'],
            campaign / 'code', campaign / f'features{suffix}.log')
        write_json(campaign / f'features_timing{suffix}.json', {'node': node, 'seconds': time.time() - started})
    if primary and features and not (campaign / 'trivial_baselines.json').exists():
        run([python, '-m', 'scripts.trivial_vision_baselines', features['path'],
             str(campaign / 'trivial_baselines.json')], campaign / 'code', campaign / 'trivial_baselines.log')
    def analyze_feature_run(experiment, directory):
        """Probes of a finished feature run, then drop last.pt (best.pt stays). False: out of time."""
        if not (directory / 'ablation_probes.json').exists():
            if remaining() < 900:
                return False
            result = subprocess.run([python, '-m', 'scripts.analyze_vision_ablation', str(directory),
                                     '--max-seconds', str(remaining() - 300)], cwd=campaign / 'code',
                                    stdout=(campaign / f'analysis{suffix}.log').open('a'), stderr=subprocess.STDOUT)
            if result.returncode == 75:
                return False
            if result.returncode:
                write_json(directory / 'analysis_failed.json', {'returncode': result.returncode})
        (directory / 'last.pt').unlink(missing_ok=True)
        # Partial summary after every run: results stay readable if the weekend ends early.
        subprocess.run([python, 'scripts/summarize_vision_campaign.py', str(campaign)], cwd=campaign / 'code',
                       stdout=(campaign / f'summary{suffix}.log').open('w'), stderr=subprocess.STDOUT)
        return True

    audit = campaign / 'dataset_audit.json'
    if primary and not audit.exists():
        run([python, '-m', 'src.vision_audit', manifest['dataset'], '--output', str(audit),
             '--historic-runs', str(Path(manifest['project']) / 'runs')],
            campaign / 'code', campaign / 'audit.log')
    while not audit.exists():  # Other nodes: the first node writes the audit (a few minutes).
        if remaining() < 900:
            return 75
        time.sleep(30)
    for experiment in experiments:
        directory = campaign / experiment['name']
        status = directory / 'status.json'
        if (directory / 'failed.json').exists():
            continue
        if status.exists() and read_json(status)['completed']:
            if features and not analyze_feature_run(experiment, directory):
                return 75
            continue
        if remaining() < 600:
            return 75
        free = home_quota_free_bytes()
        if free is not None and free < manifest.get('min_free_quota_bytes', 0):
            write_json(campaign / 'quota_stop.json', {'free_bytes': free, 'before': experiment['name']})
            print(f'Home quota nearly full ({free / 1e9:.2f} GB free): campaign stopped', flush=True)
            return 3
        command = [python, '-u', '-m', 'src.train', '--dataset', manifest['dataset'],
            '--dataset-audit', str(audit), '--run-dir', str(directory),
            '--epochs', str(experiment.get('epochs', 1)), '--d-model', str(experiment['d_model']),
            '--mv-layers', str(experiment['mv_layers']), '--dino-unfreeze-blocks', str(experiment['unfreeze']),
            '--lr', str(experiment['lr']), '--min-lr', str(experiment['min_lr']),
            '--dino-lr', str(experiment['dino_lr']), '--warmup-steps', str(experiment['warmup']),
            '--batch-size', '16', '--micro-batch-size', str(experiment.get('micro_batch', 4)),
            '--seed', str(experiment.get('seed', 1337)),
            '--eval-every', str(experiment.get('eval_every', 300)), '--log-every', '25',
            '--save-seconds', '900', '--select-on', experiment.get('select_on', 'total'),
            '--max-seconds', str(remaining() - 120)]
        for key, flag in (('max_steps', '--max-steps'), ('train_scenes', '--train-scenes'),
                          ('backbone', '--backbone')):
            if experiment.get(key) is not None:
                command += [flag, str(experiment[key])]
        if features:
            command += ['--features', features['path'], *experiment.get('extra_args', [])]
        if (directory / 'last.pt').exists():
            command += ['--resume', str(directory / 'last.pt')]
        elif experiment.get('initialize_from'):
            command += ['--init-checkpoint', str(campaign / experiment['initialize_from'] / 'best.pt')]
        write_json(campaign / f'active_experiment{suffix}.json', experiment)
        try:
            run(command, campaign / 'code', campaign / f"{experiment['name']}.console.log")
        except subprocess.CalledProcessError as error:
            if not manifest.get('continue_on_failure') or remaining() < 300:
                raise
            # A crashed ablation must not cost the rest of the weekend.
            directory.mkdir(parents=True, exist_ok=True)
            write_json(directory / 'failed.json', {'returncode': error.returncode, 'at_unix': time.time()})
            continue
        if not status.exists() or not read_json(status)['completed']:
            return 75
        if features and not analyze_feature_run(experiment, directory):
            return 75
    for experiment in experiments:
        directory = campaign / experiment['name']
        if features or (directory / 'best_validation_metrics.json').exists():
            continue
        if (directory / 'best_validation_predictions.jsonl.gz').exists():
            run([python, '-m', 'src.vision_metrics', str(directory)], campaign / 'code',
                campaign / f'analysis{suffix}.log')
            continue
        if remaining() < 600:
            return 75
        command = [python, '-m', 'scripts.analyze_vision_checkpoint', str(directory),
                   '--max-seconds', str(remaining() - 120)]
        with (campaign / f'analysis{suffix}.log').open('a') as output:
            result = subprocess.run(command, cwd=campaign / 'code', stdout=output, stderr=subprocess.STDOUT)
        if result.returncode == 75:
            return 75
        result.check_returncode()
        run([python, '-m', 'src.vision_metrics', str(directory)], campaign / 'code',
            campaign / f'analysis{suffix}.log')
    if multi:
        write_json(campaign / f'status_{node}.json', {'completed': True, 'finished_at_unix': time.time()})
        pending = [n for n in nodes if any(e.get('node') == n for e in manifest['experiments'])
                   and not (campaign / f'status_{n}.json').exists()]
        if pending:
            print(f'{node} done; still running: {pending}', flush=True)
            return 0
    # Last node to finish: campaign-wide summary and status.
    run([python, 'scripts/summarize_vision_campaign.py', str(campaign)], campaign / 'code',
        campaign / f'summary{suffix}.log')
    if features and any((campaign / e['name'] / 'failed.json').exists() for e in manifest['experiments']):
        write_json(campaign / 'status.json', {'completed': True, 'with_failures': True,
                                              'finished_at_unix': time.time()})
        return 0
    write_json(campaign / 'status.json', {'completed': True, 'finished_at_unix': time.time()})
    return 0


if __name__ == '__main__':
    sys.exit(main())

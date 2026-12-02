#!/usr/bin/env python3
"""Experiment matrix of the home Wi-Fi UNUM study: every job and its exact command.

  python3 experiments/home-unum/jobs.py list                       # jobs, grouped by experiment
  python3 experiments/home-unum/jobs.py command train:wifi-unum-full-s1 --root results/home-wifi/study
  python3 experiments/home-unum/jobs.py run-queue --root ... --jobs a,b,c --parallel 2

A study root holds
  campaign/                 run_campaign.py --preset study (raw traces, manifest)
  campaign/dataset/         build_dataset.py output
  tokens-<ms>ms/            tokenize_home.py output, one per token length
  tokens-<ms>ms-sub/        the same on a fixed 15% of households (10 ms tokens are ~250 MB per run)
  models/<config>-s<seed>/  train_home_unum.py output
  probes/<config>-s<seed>/  probe_home_embeddings.py output (and probes/raw-c<ctx>/)
  classical/                scripts/home-wifi/baselines.py report
  report/                   aggregate_home_study.py output

Job names: tokenize:<ms>, classical, train:<config>-s<seed>, probe:<config>-s<seed>,
probe-raw:<context>. A job is complete when its output marker exists, so queues resume.
Nothing here starts a VM; scripts/cloud/home_wifi_study.sh distributes the queue.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SEEDS = (1,)   # one training seed; uncertainty comes from the household bootstrap (homes.csv)
# Token sets: name -> (token length in ms, share of household profiles kept). The study samples
# every 10 ms; 10 ms tokens of every run would be about 300 GB, so the temporal-resolution
# experiment uses a fixed subset of households, tokenized at 10 ms and at 100 ms alike.
SUBSET = 0.15
TOKEN_SETS = {'100': (100, 1.0), '500': (500, 1.0), '1000': (1000, 1.0), '10sub': (10, SUBSET),
              '100sub': (100, SUBSET)}


def token_dir(name: str) -> str:
    ms, share = TOKEN_SETS[name]
    return f'tokens-{ms}ms' + ('' if share == 1.0 else '-sub')


def token_set(config: dict) -> str:
    return config.get('tokens', str(config['token_ms']))

# Shared defaults: 10 ms tokens of the 15% household subset, 10 tokens (100 ms) of history,
# 10 tokens (100 ms) ahead, the joint view: every client of the AP plus the AP-wide state in one
# model, predicting every associated client's 12 targets and the 6 AP-wide targets.
BASE = dict(token_ms=10, tokens='10sub', architecture='wifi-unum', tier='full', targets='primary',
            context=10, horizon=10)


def cfg(**changes):
    return {**BASE, **changes}


CONFIGS = {
    'wifi-unum': cfg(),                                   # the default: delta targets
    'absolute': cfg(target='absolute'),                   # predict the bucket index directly
    'lstm': cfg(architecture='lstm'),                     # on the flattened AP state
    'mlp': cfg(architecture='mlp'),
    'history-c50': cfg(context=50),                       # 50 tokens of history
    'tier-endpoint': cfg(tier='endpoint-joint'),          # every client's end-to-end and TCP data only
    # The comparison baseline: the original single-flow UNUM, one client's endpoint data
    # (by definition not joint).
    'unum-endpoint': cfg(architecture='flat-unum', tier='endpoint'),
    # The same Wi-Fi UNUM applied to one client at a time (every per-client feature, no other
    # client and no AP-wide state); trained last.
    'per-client': cfg(tier='per-client'),
}

EXPERIMENTS = {
    'E1 formulation and baselines': dict(
        configs=['wifi-unum', 'absolute', 'lstm', 'mlp'],
        question='Delta (offset from the last bucket) vs absolute bucket targets, against LSTM and MLP '
                 'baselines and the last-token and history-mean baselines (scored with every model).'),
    'E2 history': dict(
        configs=['wifi-unum', 'history-c50'],
        question='Does 50 tokens of history forecast the next 10 tokens better than 10 tokens?'),
    'E4 ablations': dict(
        configs=[], ablate=['wifi-unum'],
        question='Which input group does the trained default model rely on? Each group is shuffled across '
                 'test samples (permutation importance); no model is retrained.'),
    'E5 UNUM endpoint': dict(
        configs=['unum-endpoint', 'tier-endpoint', 'wifi-unum'],
        question='The original single-flow UNUM on one client\'s endpoint data vs joint Wi-Fi UNUM on the '
                 'same kind of data and on the full AP view (compared on the per-client targets).'),
}
EXPERIMENTS['E6 joint vs per-client'] = dict(
    configs=['wifi-unum', 'per-client'],
    question='Does one joint model of the whole AP beat the same model applied to each client separately '
             '(compared on the per-client targets)?')

# Every experiment runs twice: on the 10 ms subset above and on the full 100 ms token set (all
# 436 households; 10 + 10 tokens = 1 s of history, 1 s ahead). The 100 ms twin of config X is
# X-100ms.
VARIANT = '-100ms'
for _name, _c in list(CONFIGS.items()):
    CONFIGS[_name + VARIANT] = {**_c, 'token_ms': 100, 'tokens': '100'}
for _e in EXPERIMENTS.values():
    _e['configs'] = [x for c in _e['configs'] for x in (c, c + VARIANT)]
    if 'ablate' in _e:
        _e['ablate'] = [x for c in _e['ablate'] for x in (c, c + VARIANT)]
# The 10 ms per-client run diverged in bf16 at epoch 24 (loss 1.38 -> 141); it is retrained in fp32.
CONFIGS['per-client'] = {**CONFIGS['per-client'], 'precision': 'fp32'}
# Run order: experiment by experiment, each config at 10 ms then at 100 ms; the ablations right
# after their two default models.
ORDER = ['wifi-unum', 'absolute', 'lstm', 'mlp', 'history-c50', 'tier-endpoint', 'unum-endpoint', 'per-client']
ORDER = [x for c in ORDER for x in (c, c + VARIANT)]
ABLATED = sorted({c for e in EXPERIMENTS.values() for c in e.get('ablate', [])})
ABLATE_GROUPS = {'full': ('e2e', 'tcp', 'link', 'mac', 'aprtt', 'flow', 'ap', 'device')}
PROBED = sorted({c for e in EXPERIMENTS.values() for c in e.get('probes', [])})
RAW_PROBE_CONTEXTS = ()   # no probe experiment in this design

# Training budget per job. Every model trains all its epochs (patience = epochs, so no early
# stopping) over every train window each epoch; the test score uses the checkpoint with the best
# validation error.
TRAIN_ARGS = ['--epochs', '40', '--patience', '40', '--batch-size', '128', '--train-windows-per-epoch', '100000000',
              '--validation-windows', '20000', '--device', 'cpu']
# --smoke: tiny budgets that only check the pipeline (synthetic_campaign.py data, a laptop).
NON_UNUM_LR = 2e-4   # flat UNUM, LSTM and MLP (see command())
SMOKE_TRAIN_ARGS = ['--epochs', '1', '--patience', '1', '--batch-size', '32', '--train-windows-per-epoch', '256',
                    '--validation-windows', '128', '--test-windows', '256',
                    '--warmup-steps', '5', '--trial', 'compact', '--device', 'cpu']
SMOKE_PROBE_ARGS = ['--fit-windows', '300', '--eval-windows', '150', '--horizons', '0', '1', '5',
                    '--event-seconds', '2', '5']


def jobs():
    names = [f'tokenize:{t}' for t in TOKEN_SETS] + ['classical']
    names += [f'train:{c}-s{s}' for c in CONFIGS for s in SEEDS]
    names += [f'probe:{c}-s{s}' for c in PROBED for s in SEEDS]
    names += [f'probe-raw:{c}' for c in RAW_PROBE_CONTEXTS]
    names += [f'ablate:{c}-s{s}' for c in ABLATED for s in SEEDS]
    return names


def dependencies(job):
    kind, _, name = job.partition(':')
    if kind == 'train':
        return [f"tokenize:{token_set(CONFIGS[name.rsplit('-s', 1)[0]])}"]
    if kind in ('probe', 'ablate'):
        return [f'train:{name}']
    if kind == 'probe-raw':
        return ['tokenize:100']
    return []


def command(job, root: Path, threads: int = 0, smoke: bool = False, device: str = 'cpu'):
    """Shell argv of one job and the file that marks it complete."""
    py = sys.executable
    kind, _, name = job.partition(':')
    campaign = root/'campaign'
    if kind == 'tokenize':
        ms, share = TOKEN_SETS[name]
        out = root/token_dir(name)
        return [py, str(ROOT/'scripts/home-wifi/tokenize_home.py'), '--dataset', str(campaign/'dataset'),
                '--out', str(out), '--token-ms', str(ms)] + (['--profile-fraction', str(share)] if share < 1 else []) \
            + (['--buckets', '16'] if smoke else []), out/'token-index.json'
    if kind == 'classical':
        out = root/'classical'
        return [py, str(ROOT/'scripts/home-wifi/baselines.py'), '--dataset', str(campaign/'dataset'),
                '--out', str(out)], out/'report.json'
    if kind == 'train':
        config_name, seed = name.rsplit('-s', 1)
        c = CONFIGS[config_name]
        out = root/'models'/name
        argv = [py, str(ROOT/'scripts/models/train_home_unum.py'), '--tokens', str(root/token_dir(token_set(c))),
                '--output', str(out), '--architecture', c['architecture'], '--tier', c['tier'],
                '--targets', c['targets'], '--context', str(c['context']), '--horizon', str(c['horizon']),
                '--seed', seed, *(SMOKE_TRAIN_ARGS if smoke else TRAIN_ARGS), '--resume']
        argv[argv.index('--device') + 1] = device
        if c.get('drop'):
            argv += ['--drop-groups', *c['drop']]
        if c['architecture'] != 'wifi-unum' and not smoke:
            # The satellite baselines (flat UNUM, LSTM, MLP) train in fp32 like the satellite study:
            # under bf16 autocast flat UNUM diverged at epoch 5-6 (loss > 1000), at peak 5e-4 and
            # at 2e-4. 2e-4 is the satellite's compact-trial rate (w256's 5e-4 also diverged).
            argv += ['--learning-rate', str(NON_UNUM_LR), '--precision', 'fp32']
        if c.get('target'):
            argv += ['--target', c['target']]
        if c.get('precision') and not smoke:
            argv += ['--precision', c['precision']]
        if threads:
            argv += ['--threads', str(threads)]
        return argv, out/'comparison.json'
    if kind == 'probe':
        out = root/'probes'/name
        config_name = name.rsplit('-s', 1)[0]
        c = CONFIGS[config_name]
        argv = [py, str(ROOT/'scripts/models/probe_home_embeddings.py'), '--tokens',
                str(root/token_dir(token_set(c))), '--model', str(root/'models'/name), '--output', str(out),
                '--seed', name.rsplit('-s', 1)[1], '--device', device] + (SMOKE_PROBE_ARGS if smoke else [])
        return argv + (['--threads', str(threads)] if threads else []), out/'probes.json'
    if kind == 'ablate':
        config_name, seed = name.rsplit('-s', 1)
        c = CONFIGS[config_name]
        out = root/'ablations'/name
        argv = [py, str(ROOT/'scripts/models/train_home_unum.py'), '--tokens', str(root/token_dir(token_set(c))),
                '--output', str(out), '--evaluate-from', str(root/'models'/name),
                '--architecture', c['architecture'], '--tier', c['tier'], '--targets', c['targets'],
                '--context', str(c['context']), '--horizon', str(c['horizon']), '--seed', seed,
                *(SMOKE_TRAIN_ARGS if smoke else TRAIN_ARGS), '--permute-groups', *ABLATE_GROUPS[c['tier']]]
        argv[argv.index('--device') + 1] = device
        if c.get('target'):
            argv += ['--target', c['target']]
        return argv + (['--threads', str(threads)] if threads else []), out/'ablations.json'
    if kind == 'probe-raw':
        out = root/'probes'/f'raw-c{name}'
        return [py, str(ROOT/'scripts/models/probe_home_embeddings.py'), '--tokens', str(root/'tokens-100ms'),
                '--raw-only', '--context', name, '--output', str(out), '--device', device] \
            + (SMOKE_PROBE_ARGS if smoke else []) + (['--threads', str(threads)] if threads else []), out/'probes.json'
    raise ValueError(f'unknown job {job}')


def assign(nodes: int, phase: str) -> dict[int, list[str]]:
    """Deterministic node -> job list for one phase of the distributed study.

    prepare (collector only): tokenization and classical baselines.
    train: training jobs round-robin, the longest configs (wifi-unum, context 100,
           horizon 30) first so they start early.
    probe: each probe and ablation on the node that trained its model (checkpoints never
           move); raw-feature probes on node 0.
    """
    if phase == 'prepare':
        return {0: [f'tokenize:{t}' for t in TOKEN_SETS] + ['classical']}
    train = [j for j in jobs() if j.startswith('train:')]
    order = sorted(train, key=lambda j: (ORDER.index(j[6:].rsplit('-s', 1)[0]), j))
    node_of = {job: i % nodes for i, job in enumerate(order)}
    plan: dict[int, list[str]] = {i: [] for i in range(nodes)}
    if phase == 'train':
        for job in order:
            plan[node_of[job]].append(job)
    elif phase == 'probe':
        for job in jobs():
            if job.startswith('probe:'):
                plan[node_of['train:' + job[6:]]].append(job)
            elif job.startswith('probe-raw:'):
                plan[0].append(job)
            elif job.startswith('ablate:'):
                plan[node_of['train:' + job[7:]]].append(job)
    else:
        raise ValueError(phase)
    return {i: j for i, j in plan.items() if j}


def run_one(job, root, threads, smoke=False, device='cpu'):
    argv, marker = command(job, root, threads, smoke, device)
    if marker.exists():
        return job, 0, 'already complete'
    for dep in dependencies(job):
        if not command(dep, root)[1].exists():
            return job, 1, f'missing dependency {dep}'
    log = root/'logs'/(job.replace(':', '_') + '.log')
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open('a') as fh:
        code = subprocess.run(argv, stdout=fh, stderr=subprocess.STDOUT, cwd=ROOT).returncode
    return job, code, str(log)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='action', required=True)
    sub.add_parser('list')
    a = sub.add_parser('assign', help='print "<node index> <comma-separated jobs>" per node for one phase')
    a.add_argument('--nodes', type=int, required=True)
    a.add_argument('--phase', choices=('prepare', 'train', 'probe'), required=True)
    c = sub.add_parser('command')
    c.add_argument('job')
    c.add_argument('--root', type=Path, required=True)
    q = sub.add_parser('run-queue', help='run jobs in order, --parallel at a time; skips completed ones')
    q.add_argument('--root', type=Path, required=True)
    q.add_argument('--jobs', required=True, help='comma-separated job names')
    q.add_argument('--parallel', type=int, default=1)
    q.add_argument('--threads', type=int, default=0, help='torch threads per job (0 = torch default)')
    f = sub.add_parser('commandfile', help='PyLauncher command lines for one phase (one job per line)')
    f.add_argument('--root', type=Path, required=True)
    f.add_argument('--phase', choices=('prepare', 'train', 'probe'), required=True)
    f.add_argument('--cores', type=int, default=0,
                   help='prefix every line with "<cores>," for ClassicLauncher(cores="file"); 0 = no prefix')
    f.add_argument('--threads', type=int, default=0)
    f.add_argument('--gpus', type=int, default=0,
                   help='GPUs per node: pin line i to GPU i mod N (CUDA_VISIBLE_DEVICES), so several '
                        'small jobs share each GPU under ClassicLauncher; 0 = no pinning')
    f.add_argument('--only', help='comma-separated subset of the phase\'s jobs (pipeline tests)')
    f.add_argument('--smoke', action='store_true', help='tiny budgets (pipeline tests)')
    n = sub.add_parser('next', help='print the first unfinished job of a phase whose dependencies are '
                                    'complete (nothing if none); for one-job-at-a-time hosts such as GenAI-ECE')
    n.add_argument('--root', type=Path, required=True)
    n.add_argument('--phase', choices=('train', 'probe'), required=True)
    n.add_argument('--reverse', action='store_true',
                   help='from the end of the run order (a second machine working towards the first)')
    n.add_argument('--skip', default='', help='comma-separated jobs to pass over (running elsewhere)')
    for parser in (c, q, f):
        parser.add_argument('--device', default='cpu', help='cpu, or cuda on GPU queues')
    for parser in (c, q):
        parser.add_argument('--smoke', action='store_true', help='tiny budgets for a local pipeline check')
    args = p.parse_args()

    if args.action == 'list':
        all_jobs = jobs()
        for title, e in EXPERIMENTS.items():
            print(f"{title}: {e['question']}")
            for name in e['configs']:
                print(f'    {name:<22} {CONFIGS[name]}')
            for name in e.get('probes', []):
                print(f'    probe {name}')
            for name in e.get('ablate', []):
                print(f'    ablate {name} (groups {ABLATE_GROUPS[CONFIGS[name]["tier"]]})')
            for name in e.get('extra', []):
                print(f'    {name}')
        counts = {}
        for j in all_jobs:
            counts[j.split(':')[0]] = counts.get(j.split(':')[0], 0) + 1
        print(f'\n{len(all_jobs)} jobs: {counts}; seeds {SEEDS}')
        return
    if args.action == 'commandfile':
        root = args.root.resolve()
        names = [j for names in assign(1, args.phase).values() for j in names]
        if args.only:
            # "wifi-unum-full-s1" and "train:wifi-unum-full-s1" both name a training job.
            wanted = [w if ':' in w else f'{args.phase}:{w}' for w in args.only.split(',') if w]
            unknown = set(wanted) - set(names)
            if unknown:
                p.error(f'not jobs of phase {args.phase}: {sorted(unknown)}')
            names = [j for j in names if j in wanted]
        todo = [j for j in names if not command(j, root)[1].exists()]   # skip jobs finished earlier
        for i, job in enumerate(todo):
            line = shlex.join([sys.executable, str(Path(__file__).resolve()), 'run-queue', '--root', str(root),
                               '--jobs', job, '--threads', str(args.threads), '--device', args.device]
                              + (['--smoke'] if args.smoke else []))
            if args.gpus:
                line = f'env CUDA_VISIBLE_DEVICES={i % args.gpus} {line}'
            print(f'{args.cores},{line}' if args.cores else line)
        return
    if args.action == 'assign':
        for node, names in assign(args.nodes, args.phase).items():
            print(node, ','.join(names))
        return
    if args.action == 'next':
        root = args.root.resolve()
        order = [j for names in assign(1, args.phase).values() for j in names]
        skip = set(filter(None, args.skip.split(',')))
        for job in (reversed(order) if args.reverse else order):
            if job not in skip and not command(job, root)[1].exists() and \
                    all(command(dep, root)[1].exists() for dep in dependencies(job)):
                print(job)
                return
        return
    if args.action == 'command':
        argv, marker = command(args.job, args.root.resolve(), smoke=args.smoke, device=args.device)
        print(shlex.join(argv))
        print(f'# complete when {marker} exists')
        return
    root = args.root.resolve()
    queue = [j for j in args.jobs.split(',') if j]
    unknown = set(queue) - set(jobs())
    if unknown:
        p.error(f'unknown jobs: {sorted(unknown)}')
    failed = []
    with cf.ThreadPoolExecutor(max_workers=args.parallel) as pool:
        for job, code, info in pool.map(lambda j: run_one(j, root, args.threads, args.smoke, args.device), queue):
            print(f'{job}: exit {code} ({info})', flush=True)
            if code:
                failed.append(job)
    if failed:
        raise SystemExit(f'{len(failed)} jobs failed: {failed}')


if __name__ == '__main__':
    main()

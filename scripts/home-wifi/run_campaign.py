#!/usr/bin/env python3
"""Plan, run and resume a home-wifi simulation campaign.

  python3 scripts/home-wifi/run_campaign.py --preset pilot --out-dir results/home-wifi/pilot --jobs 16

Profiles are drawn from scripts/home-wifi/design.json: every in-distribution profile
takes one train value per knob; held-out profiles set one knob to a held-out value.
Each profile runs with matched RNG replicates (--RngRun). Repeat the command to
resume; completed runs are kept and the saved plan is reused. --clean deletes this
campaign's own files (and nothing else) before planning again.
"""

import argparse
import concurrent.futures as cf
import copy
import hashlib
import json
import random
import re
import shutil
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCENARIO = ROOT/'scratch/home-wifi'
SHARED_JSON = ROOT/'scratch/sat-bs-handset/common/json.cc'
BIN = ROOT/'ns-3-dev/build/scratch/home-wifi/ns3.48-home-wifi-optimized'
DESIGN = Path(__file__).with_name('design.json')
MARKER = '.home-wifi-campaign'
OWNED = ['manifest.json', 'source-hashes.json', 'run-outcomes.json', 'configs', 'logs', 'raw', 'dataset', MARKER]


def set_path(cfg, dotted, value):
    node = cfg
    *parents, leaf = dotted.split('.')
    for key in parents:
        node = node.setdefault(key, {})
    node[leaf] = value


def knob_updates(design, knob, value):
    """Config paths set by one knob value; '@' knobs name a group of paths."""
    if knob.startswith('@'):
        return design['groups'][knob][value]
    return {knob: value}


def build_config(design, values, sim_time, prefix):
    cfg = copy.deepcopy(design['base'])
    for knob, value in values.items():
        for path, v in knob_updates(design, knob, value).items():
            set_path(cfg, path, v)
    set_path(cfg, 'time.simTime', sim_time)
    set_path(cfg, 'output.prefix', prefix)
    return cfg


def slug(value):
    return re.sub(r'[^A-Za-z0-9]+', '-', str(value)).strip('-').lower()


def plan(design, settings):
    """Return the profile and run lists of a campaign without writing anything."""
    rng = random.Random(settings['designSeed'])
    knobs = design['knobs']
    draw = lambda: {knob: rng.choice(spec['train']) for knob, spec in knobs.items()}
    profiles, seen = [], set()
    for _ in range(100 * settings['profiles']):
        if len(profiles) == settings['profiles']:
            break
        values = draw()
        key = json.dumps(values, sort_keys=True)
        if key not in seen:
            seen.add(key)
            profiles.append(dict(id=f'p{len(profiles):04d}', values=values))
    if len(profiles) < settings['profiles']:
        raise SystemExit(f'only {len(profiles)} distinct profiles exist in the design')

    # In-distribution profiles are split whole: every replicate of a profile stays together.
    order = list(range(len(profiles)))
    rng.shuffle(order)
    fractions = design['splitFractions']
    n = len(order)
    n_test = max(1, round(fractions['test'] * n)) if n > 1 else 0
    n_val = round(fractions['validation'] * n) if n > 2 else 0
    for rank, i in enumerate(order):
        profiles[i]['split'] = 'test' if rank < n_test else 'validation' if rank < n_test + n_val else 'train'

    for knob, spec in knobs.items():
        for value in spec.get('heldOut', []):
            for k in range(settings['heldOutPerValue']):
                values = draw()
                values[knob] = value
                profiles.append(dict(id=f'ood-{slug(knob)}-{slug(value)}-{k}', values=values,
                                     split=f'heldout:{knob}'))

    runs = []
    for rep in range(settings['replicates']):
        for profile in profiles:
            runs.append(dict(id=f"{profile['id']}-r{rep}", profile=profile['id'], split=profile['split'],
                             replicate=rep, rngRun=settings['rngStart'] + rep))
    return profiles, runs


def describe(design, settings, profiles, runs):
    splits = {}
    for profile in profiles:
        splits[profile['split']] = splits.get(profile['split'], 0) + 1
    bins = settings['simTime'] - design['base']['time']['warmUp']
    bins = int(bins * 1000 / design['base']['time']['sampleIntervalMs'])
    client_bins = sum(next(p for p in profiles if p['id'] == r['profile'])['values']['clients.count']
                      for r in runs) * bins
    print(f"preset {settings['preset']}: {len(profiles)} profiles x {settings['replicates']} replicates "
          f"= {len(runs)} runs of {settings['simTime']} s")
    print(f'profiles per split: {splits}')
    print(f'{bins} bins per run, {client_bins:,} client-bins in total')
    for knob, spec in design['knobs'].items():
        print(f"  {knob}: train {spec['train']} held-out {spec.get('heldOut', [])}")


def source_hashes(manifest):
    files = sorted(p for p in SCENARIO.rglob('*') if p.suffix in ('.cc', '.h', '.txt'))
    hashes = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    hashes[str(SHARED_JSON.relative_to(ROOT))] = hashlib.sha256(SHARED_JSON.read_bytes()).hexdigest()
    hashes['binary'] = hashlib.sha256(BIN.read_bytes()).hexdigest()
    # The scenario links ns-3 dynamically: a TCP fix can change behavior without
    # changing the home-wifi executable. Protect runs against library changes too.
    dependencies = sorted((ROOT/'ns-3-dev/build/lib').glob('libns3*.so'))
    dependencies += sorted((ROOT/'patches').glob('ns3*.patch'))
    hashes['dependencies'] = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                              for p in dependencies}
    hashes['configs'] = {r['id']: hashlib.sha256(Path(r['config']).read_bytes()).hexdigest()
                         for r in manifest['runs']}
    return hashes


def write_plan(out, design, settings):
    profiles, runs = plan(design, settings)
    out.mkdir(parents=True, exist_ok=True)
    (out/MARKER).write_text('home-wifi campaign; --clean may delete the files listed in run_campaign.OWNED\n')
    (out/'configs').mkdir(exist_ok=True)
    by_id = {p['id']: p for p in profiles}
    for run in runs:
        cfg = build_config(design, by_id[run['profile']]['values'], settings['simTime'], run['id'])
        path = out/'configs'/f"{run['id']}.json"
        path.write_text(json.dumps(cfg, indent=2) + '\n')
        run['config'] = str(path)
        run['rawDir'] = str(out/'raw'/run['id'])
    manifest = dict(scenario='scratch/home-wifi', design=design, settings=settings,
                    profiles=profiles, runs=runs)
    (out/'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(f'planned {len(runs)} runs in {out}')
    return manifest


def check_stamp(out, manifest, write=True):
    """Refuse to mix binaries/configs within one campaign. Hashes always cover the full
    manifest, so every shard or run subset of the same plan has the same stamp."""
    if not BIN.exists():
        raise SystemExit(f'{BIN} not found; build it with: bash scripts/home-wifi/setup.sh')
    hashes = source_hashes(manifest)
    stamp = out/'source-hashes.json'
    if stamp.exists() and json.loads(stamp.read_text()) != hashes:
        raise SystemExit('scenario source, binary or configs changed since this campaign started; '
                         'use --clean or a new --out-dir')
    if not stamp.exists():
        if not write:
            raise SystemExit(f'{stamp} is missing; run with --stamp once before launching run subsets')
        tmp = stamp.with_suffix('.tmp')
        tmp.write_text(json.dumps(hashes, indent=2) + '\n')
        tmp.replace(stamp)


def execute(out, manifest, jobs, runs=None, record=True):
    """Run ``runs`` (default: every run of the manifest). ``record=False`` skips the shared
    run-outcomes.json, for many concurrent subsets on a shared file system."""
    check_stamp(out, manifest, write=record)
    (out/'logs').mkdir(exist_ok=True)

    def one(run):
        status = out/'logs'/f"{run['id']}.json"
        if status.exists() and json.loads(status.read_text())['exit'] == 0 and \
                (Path(run['rawDir'])/'summary.json').exists():
            return json.loads(status.read_text())
        command = [str(BIN), f"--config={run['config']}", f"--outDir={run['rawDir']}",
                   f"--RngRun={run['rngRun']}"]
        start = time.monotonic()
        with (out/'logs'/f"{run['id']}.log").open('w') as log:
            code = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT).returncode
        row = dict(id=run['id'], exit=code, wallS=round(time.monotonic() - start, 1), command=command)
        status.write_text(json.dumps(row, indent=2) + '\n')
        print(run['id'], 'exit', code, 'seconds', row['wallS'], flush=True)
        return row

    with cf.ThreadPoolExecutor(max_workers=jobs) as pool:
        rows = list(pool.map(one, manifest['runs'] if runs is None else runs))
    if record:
        (out/'run-outcomes.json').write_text(json.dumps(dict(runs=rows), indent=2) + '\n')
    failed = [r['id'] for r in rows if r['exit'] != 0]
    print(f'completed {len(rows) - len(failed)}/{len(rows)} runs', flush=True)
    if failed:
        raise SystemExit(f'{len(failed)} runs failed, e.g. {failed[:3]}; see {out}/logs/')


def clean(out):
    if not out.exists():
        return
    if not (out/MARKER).exists():
        raise SystemExit(f'{out} is not a home-wifi campaign directory; refusing to clean it')
    for name in OWNED:
        path = out/name
        if path.is_dir():
            shutil.rmtree(path)
        elif path.exists():
            path.unlink()
    print(f'cleaned {out}')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--preset', default='pilot', help='smoke, pilot or full (see design.json)')
    parser.add_argument('--out-dir', type=Path, help='default: results/home-wifi/<preset>')
    parser.add_argument('--design', type=Path, default=DESIGN)
    parser.add_argument('--jobs', type=int, default=4)
    parser.add_argument('--profiles', type=int, help='override the preset profile count')
    parser.add_argument('--replicates', type=int, help='override the preset replicate count')
    parser.add_argument('--sim-time', type=float, help='override the preset simulated seconds')
    parser.add_argument('--design-seed', type=int, help='override the design seed')
    parser.add_argument('--describe', action='store_true', help='print the plan and exit')
    parser.add_argument('--plan-only', action='store_true', help='write configs without simulating')
    parser.add_argument('--clean', action='store_true', help="delete this campaign's files first")
    parser.add_argument('--run-ids', help='comma-separated run ids to run (one task of a Slurm/PyLauncher '
                        'batch); needs the stamp from --stamp and does not write run-outcomes.json')
    parser.add_argument('--stamp', action='store_true',
                        help='write source-hashes.json for the built binary and exit (before --run-ids tasks)')
    parser.add_argument('--list-runs', action='store_true', help='print every planned run id and exit')
    parser.add_argument('--shard', help='K/N: run only runs whose manifest position is K mod N (0-based). '
                        'Every machine plans the same manifest; build_dataset.py on the collector then '
                        'needs all raw/<run-id>/ directories copied back into one campaign directory.')
    args = parser.parse_args()

    design = json.loads(args.design.read_text())
    if args.preset not in design['presets']:
        raise SystemExit(f"unknown preset {args.preset}; choose from {sorted(design['presets'])}")
    settings = dict(preset=args.preset, designSeed=design['designSeed'], rngStart=design['rngStart'],
                    **design['presets'][args.preset])
    for key, value in (('profiles', args.profiles), ('replicates', args.replicates),
                       ('simTime', args.sim_time), ('designSeed', args.design_seed)):
        if value is not None:
            settings[key] = value
    if args.describe:
        describe(design, settings, *plan(design, settings))
        return

    out = args.out_dir or ROOT/'results/home-wifi'/args.preset
    if args.clean:
        clean(out)
    if (out/'manifest.json').exists():
        manifest = json.loads((out/'manifest.json').read_text())
        if manifest['settings'] != settings:
            print(f'resuming with the saved plan in {out}/manifest.json (preset options ignored)')
    else:
        manifest = write_plan(out, design, settings)
    if args.list_runs:
        print('\n'.join(r['id'] for r in manifest['runs']))
        return
    if args.stamp:
        check_stamp(out, manifest)
        print(f'stamped {out}/source-hashes.json')
        return
    runs, record = None, True
    if args.run_ids:
        wanted = args.run_ids.split(',')
        by_id = {r['id']: r for r in manifest['runs']}
        unknown = [r for r in wanted if r not in by_id]
        if unknown:
            parser.error(f'unknown run ids: {unknown[:3]}')
        runs, record = [by_id[r] for r in wanted], False
    if args.shard:
        try:
            k, n = (int(x) for x in args.shard.split('/'))
        except ValueError:
            parser.error('--shard must be K/N, e.g. 3/20')
        if not 0 <= k < n:
            parser.error('--shard needs 0 <= K < N')
        runs = [r for i, r in enumerate(runs or manifest['runs']) if i % n == k]
        print(f"shard {k}/{n}: {len(runs)} runs", flush=True)
    if not args.plan_only:
        execute(out, manifest, args.jobs, runs, record)


if __name__ == '__main__':
    main()

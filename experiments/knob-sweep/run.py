#!/usr/bin/env python3
"""Plan, resume and analyze matched-seed home AP knob sweeps."""
import argparse
import json
import math
import subprocess
from pathlib import Path
from design import ROOT, HERE, sweeps
from run_campaign import execute
from plot import analyze


def canonical(value):
    """Integral floats as ints, so a level equal to the reference deduplicates."""
    if isinstance(value, dict):
        return {k: canonical(v) for k, v in value.items()}
    if isinstance(value, list):
        return [canonical(v) for v in value]
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return value


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out-dir', type=Path, default=ROOT/'results/home-wifi/knob-sweep')
    p.add_argument('--jobs', type=int, default=4)
    p.add_argument('--seeds', type=int, nargs='+')
    p.add_argument('--sim-time', type=float)
    p.add_argument('--only', nargs='+')
    p.add_argument('--plan-only', action='store_true')
    p.add_argument('--analyze-only', action='store_true')
    p.add_argument('--partial', action='store_true', help='analysis only: report completed runs with explicit counts')
    args = p.parse_args()
    if args.jobs < 1 or (args.seeds and (min(args.seeds) < 1 or len(set(args.seeds)) != len(args.seeds))):
        p.error('jobs and seeds must be positive; seeds must be unique')
    out = args.out_dir.resolve()
    if args.analyze_only:
        analyze(out, partial=args.partial)
        return
    settings = json.loads((HERE/'settings.json').read_text())
    if args.seeds:
        settings['rngRuns'] = args.seeds
    if args.sim_time is not None:
        settings['simTime'] = args.sim_time
    if not math.isfinite(settings['simTime']) or settings['simTime'] <= 5:
        p.error('sim-time must exceed the 5 s warmup')
    path = out/'manifest.json'
    if path.exists():
        manifest = json.loads(path.read_text())
        if manifest.get('kind') != 'home-wifi-knob-sweep':
            p.error('existing output is a different experiment; choose a fresh --out-dir')
        if args.seeds or args.sim_time or args.only:
            p.error('resume uses saved settings; omit overrides or choose a fresh --out-dir')
    else:
        groups = sweeps(settings)
        if args.only:
            unknown = set(args.only)-{g['key'] for g in groups}
            if unknown:
                p.error('unknown knobs: '+str(sorted(unknown)))
            groups = [g for g in groups if g['key'] in args.only]
        out.mkdir(parents=True, exist_ok=True)
        (out/'configs').mkdir(exist_ok=True)
        configs, runs = {}, []
        for group in groups:
            for level in group['levels']:
                cfg = level.pop('config')
                signature = json.dumps(canonical(cfg), sort_keys=True)  # 1 and 1.0 are one config
                if signature not in configs:
                    cid = f'c{len(configs):03d}'
                    configs[signature] = cid
                    for seed in settings['rngRuns']:
                        rid = f'{cid}-s{seed}'
                        config = out/'configs'/f'{rid}.json'
                        saved = json.loads(json.dumps(cfg))
                        saved['output']['prefix'] = rid
                        config.write_text(json.dumps(saved, indent=2)+'\n')
                        runs.append(dict(id=rid, configId=cid, rngRun=seed,
                                         config=str(config), rawDir=str(out/'raw'/rid)))
                level['configId'] = configs[signature]
        manifest = dict(kind='home-wifi-knob-sweep', settings=settings, groups=groups, runs=runs)
        path.write_text(json.dumps(manifest, indent=2)+'\n')
    print(f"{len(manifest['groups'])} knobs, {len(manifest['runs'])} simulations", flush=True)
    if not args.plan_only:
        subprocess.run(['./ns3', 'build', 'home-wifi', '-j', str(min(args.jobs, 4))], cwd=ROOT/'ns-3-dev', check=True)
        execute(out, manifest, args.jobs)
        analyze(out)


if __name__ == '__main__':
    main()

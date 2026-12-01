#!/usr/bin/env python3
"""Convert a finished home-wifi campaign into per-run arrays and one index.

  python3 scripts/home-wifi/build_dataset.py --campaign results/home-wifi/pilot --jobs 8

Writes <campaign>/dataset/runs/<run-id>.npz with
  client  float32 (T, C, F_client)  columns in index['clientColumns'] order
  ap      float32 (T, F_ap)         columns in index['apColumns'] order
  time_s  float64 (T,)              end of each bin
  device  int     (C,)              index into index['devices']
  client_aux float32 (T, C, A)      sample counts in index['auxClientColumns'] order (newer traces)
and <campaign>/dataset/index.json with column groups, splits and per-profile knob
values. Windows (history/horizon) are cut by the consumer, never across runs.
Existing run archives are reused unless --rebuild is given.
"""

import argparse
import concurrent.futures as cf
import json
from pathlib import Path

import numpy as np

from home_dataset import (ACTIVITIES, AP_COLUMNS, AP_GROUPS, AUX_CLIENT_COLUMNS, CLIENT_COLUMNS, CLIENT_GROUPS,
                          DEVICES, load_run)


def convert(run, target, rebuild):
    """Write one run archive; return (bins, clients, interval_s)."""
    if target.exists() and not rebuild:
        with np.load(target) as saved:
            return saved['client'].shape[0], saved['client'].shape[1], float(saved['interval_s'])
    data = load_run(run['rawDir'])
    tmp = target.with_suffix('.tmp.npz')
    np.savez_compressed(tmp, **data)
    tmp.replace(target)
    return data['client'].shape[0], data['client'].shape[1], data['interval_s']


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--campaign', type=Path, required=True)
    parser.add_argument('--jobs', type=int, default=4)
    parser.add_argument('--rebuild', action='store_true', help='rewrite existing run archives')
    args = parser.parse_args()

    manifest = json.loads((args.campaign/'manifest.json').read_text())
    out = args.campaign/'dataset'
    (out/'runs').mkdir(parents=True, exist_ok=True)
    done = [r for r in manifest['runs'] if (Path(r['rawDir'])/'summary.json').exists()]
    missing = len(manifest['runs']) - len(done)
    if missing:
        print(f'warning: {missing} planned runs have no completed traces and are left out')

    with cf.ProcessPoolExecutor(max_workers=args.jobs) as pool:
        shapes = list(pool.map(convert, done, [out/'runs'/f"{r['id']}.npz" for r in done],
                               [args.rebuild] * len(done)))
    intervals = {s[2] for s in shapes}
    if len(intervals) > 1:
        raise SystemExit(f'runs use different sample intervals: {sorted(intervals)}')

    runs = []
    for run, (bins, clients, _) in zip(done, shapes):
        runs.append(dict(id=run['id'], profile=run['profile'], split=run['split'],
                         replicate=run['replicate'], rngRun=run['rngRun'], bins=bins,
                         clients=clients, path=f"runs/{run['id']}.npz"))
    splits = {}
    for run in runs:
        splits.setdefault(run['split'], dict(runs=0, clientBins=0))
        splits[run['split']]['runs'] += 1
        splits[run['split']]['clientBins'] += run['bins'] * run['clients']
    group_of = lambda groups: {name: group for group, names in groups.items() for name in names}
    index = dict(format='home-wifi-npz-v1', campaign=str(args.campaign.resolve()),
                 intervalS=intervals.pop() if intervals else None,
                 clientColumns=CLIENT_COLUMNS, clientGroups=group_of(CLIENT_GROUPS),
                 auxClientColumns=AUX_CLIENT_COLUMNS,
                 apColumns=AP_COLUMNS, apGroups=group_of(AP_GROUPS),
                 activities=ACTIVITIES, devices=DEVICES, splits=splits,
                 profiles={p['id']: dict(split=p['split'], values=p['values']) for p in manifest['profiles']},
                 runs=runs)
    (out/'index.json').write_text(json.dumps(index, indent=2) + '\n')
    print(f'wrote {len(runs)} runs to {out}')
    for split, counts in sorted(splits.items()):
        print(f"  {split}: {counts['runs']} runs, {counts['clientBins']:,} client-bins")


if __name__ == '__main__':
    main()

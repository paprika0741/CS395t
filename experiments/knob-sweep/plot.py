"""Summaries and paired effects across independent RNG runs, never across bins."""
import json
import hashlib
import math
from pathlib import Path
import numpy as np
from metrics import summarize, METRICS


def stats(values):
    v = [x for x in values if x is not None and math.isfinite(x)]
    return dict(mean=float(np.mean(v)) if v else None,
                std=float(np.std(v, ddof=1)) if len(v) > 1 else None, n=len(v))


def analyze(out, partial=False):
    manifest = json.loads((out/'manifest.json').read_text())
    observed = {}
    excluded = []
    for r in manifest['runs']:
        status = out/'logs'/f"{r['id']}.json"
        if not status.exists() or json.loads(status.read_text())['exit'] != 0:
            if partial:
                excluded.append(r['id'])
                continue
            raise ValueError('missing successful run: '+r['id'])
        observed[r['configId'], r['rngRun']] = summarize(Path(r['rawDir']), json.loads(Path(r['config']).read_text()))
    if not observed:
        raise ValueError('no completed simulations yet')
    rows = []
    text = ['# Home AP knob sweep', '', f'Completed runs: {len(observed)}/{len(manifest["runs"])}. Incomplete levels have reduced n.', '',
            'Each result is a run-level KPI. Effects subtract the reference with the same RNG seed. '
            'Std is the sample standard deviation across seeds; n counts observed seeds. '
            'A shared seed does not guarantee identical traffic after a topology change.', '',
            'Excluded or incomplete runs: ' + (', '.join(excluded) or 'none') + '.', '',
            '| Knob | Value | Metric (scope; units) | Mean | Std | Paired effect | Effect std | n | Paired n |',
            '|---|---|---|---:|---:|---:|---:|---:|---:|']
    fmt = lambda v: 'NA' if v is None else f'{v:.4g}'
    for group in manifest['groups']:
        reference = group['levels'][group['reference']]['configId']
        for level in group['levels']:
            for key, scope, units in METRICS:
                values, effects = [], []
                for seed in manifest['settings']['rngRuns']:
                    if (level['configId'], seed) not in observed:
                        continue
                    value = observed[level['configId'], seed][key]
                    base = observed.get((reference, seed), {}).get(key)
                    values.append(value)
                    effects.append(value-base if value is not None and base is not None else None)
                row = dict(knob=group['key'], value=level['value'], metric=key, scope=scope,
                           units=units, summary=stats(values), pairedEffect=stats(effects))
                rows.append(row)
                s = row['summary']
                text.append(f"| {group['key']} | {level['value']} | {key} ({scope}; {units}) | {fmt(s['mean'])} | {fmt(s['std'])} | {fmt(row['pairedEffect']['mean'])} | {fmt(row['pairedEffect']['std'])} | {s['n']} | {row['pairedEffect']['n']} |")
    (out/'report.json').write_text(json.dumps(rows, indent=2, allow_nan=False)+'\n')
    (out/'report.md').write_text('\n'.join(text)+'\n')
    provenance = dict(manifestSha256=hashlib.sha256((out/'manifest.json').read_bytes()).hexdigest(),
                      excludedRuns=excluded, completedRuns=len(observed), plannedRuns=len(manifest['runs']),
                      analysisHashes={name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                                      for name in ('metrics.py', 'plot.py')})
    (out/'analysis-provenance.json').write_text(json.dumps(provenance, indent=2)+'\n')
    print('Report: '+str(out/'report.md'))

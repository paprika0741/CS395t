#!/usr/bin/env python3
"""Collect every job of the home Wi-Fi UNUM study into tables and plots.

  python3 scripts/models/aggregate_home_study.py --root results/home-wifi/study

Reads <root>/models/*/comparison.json (+ feature/run score CSVs), <root>/probes/*/probes.json
and <root>/classical/report.json. Writes <root>/report/:

  summary.csv            config x split: mean and sample std over training seeds of bucket-index
                         error (model, persistence, context mean), median MASE, change-detection
                         precision/recall
  report.md              one table per experiment of experiments/home-unum/jobs.py
  horizon-<exp>.png      bucket-index error by future step (test), every config of an experiment
  replicates.csv         spread of per-run error across the RNG replicates of each household
  homes.csv              test error per config with a 95% bootstrap interval over households, on all
                         of its targets and on the six outcome targets every config predicts
  comparisons.csv        paired differences between configs on the same households (bootstrap CI,
                         share of households where the first config is better), on a common target
                         subset; E2b by MASE and RPS ratio (token lengths bucket different quantities)
  units.csv              per target signal: model and last-value MAE in the signal's own unit, MASE,
                         MASE of the earlier bucket-median decode, and ranked-probability skill
  probes.csv             probe macro-F1, balanced accuracy and AUROC, mean and std over seeds
Configs with fewer seeds than planned are reported with their actual n.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'experiments/home-unum'))
sys.path.insert(0, str(ROOT/'scripts/models'))
from jobs import CONFIGS, EXPERIMENTS  # noqa: E402
from home_data import OUTCOME_TARGETS  # noqa: E402


def stat(values):
    v = [x for x in values if x is not None and math.isfinite(x)]
    return (float(np.mean(v)) if v else None, float(np.std(v, ddof=1)) if len(v) > 1 else None, len(v))


def fmt(mean, std=None, n=None, digits=3):
    if mean is None:
        return 'n/a'
    text = f'{mean:.{digits}f}'
    if std is not None:
        text += f' ± {std:.{digits}f}'
    return text


def load_models(root: Path):
    by_config = defaultdict(list)
    for path in sorted((root/'models').glob('*/comparison.json')):
        name = path.parent.name
        config = name.rsplit('-s', 1)[0]
        by_config[config].append((path.parent, json.loads(path.read_text())))
    return by_config


def split_metrics(result):
    m = result.get('methods') or {}
    if not m:
        return {}
    row = {
        'model_bucket_error': m['model']['meanBucketIndexError'],
        'persistence_bucket_error': m['persistence']['meanBucketIndexError'],
        'context_mean_bucket_error': m['context_mean']['meanBucketIndexError'],
        'model_within_one': m['model']['withinOneBucket'],
        'model_cross_entropy': m['model'].get('crossEntropy'),
        'model_rps': m['model'].get('rankedProbabilityScore'),
        'rpss': (1 - m['model']['rankedProbabilityScore'] / m['persistence']['meanBucketIndexError'])
                if m['model'].get('rankedProbabilityScore') is not None and m['persistence']['meanBucketIndexError']
                else None,
        'median_mase': (result.get('MASE') or {}).get('median'),
        'fraction_mase_below_1': (result.get('MASE') or {}).get('fractionBelowOne'),
    }
    # Pooled scores on a common target subset ('outcome': the six per-client end-to-end
    # outcomes every config predicts; 'client': every per-client target).
    for name, sub in (result.get('subsets') or {}).items():
        sm = sub['methods']
        row[f'{name}_model_bucket_error'] = sm['model']['meanBucketIndexError']
        row[f'{name}_persistence_bucket_error'] = sm['persistence']['meanBucketIndexError']
        rps, pers = sm['model'].get('rankedProbabilityScore'), sm['persistence']['meanBucketIndexError']
        row[f'{name}_rpss'] = 1 - rps / pers if rps is not None and pers else None
    outcome_mase = [f.get('MASE') for n, f in (result.get('features') or {}).items()
                    if n in OUTCOME_TARGETS and f.get('MASE') is not None]
    row['outcome_median_mase'] = float(np.median(outcome_mase)) if outcome_mase else None
    for kind, methods in (result.get('changeDetection') or {}).items():
        row[f'{kind}_precision'] = methods['model'].get('precision')
        row[f'{kind}_recall'] = methods['model'].get('recall')
    # Client outcome targets only: comparable across joint and focal models.
    for feature, scores in (result.get('features') or {}).items():
        row[f'mase:{feature}'] = scores.get('MASE')
        row[f'mae:{feature}'] = scores.get('modelMAE')
        row[f'pmae:{feature}'] = scores.get('persistenceMAE')
        row[f'mase_bucket_median:{feature}'] = scores.get('MASEBucketMedian')
        row[f'rpss:{feature}'] = scores.get('RPSS')
    return row


def summarize(by_config):
    rows = []
    for config, runs in sorted(by_config.items()):
        splits = sorted({s for _, c in runs for s in c['splits']})
        for split in splits:
            per_seed = [split_metrics(c['splits'][split]) for _, c in runs if split in c['splits']]
            keys = sorted({k for r in per_seed for k in r})
            row = dict(config=config, split=split, seeds=len(per_seed))
            for k in keys:
                mean, std, _ = stat([r.get(k) for r in per_seed])
                row[k] = mean
                row[k + '_std'] = std
            rows.append(row)
    return rows


def write_csv(path, rows):
    if not rows:
        path.write_text('')
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w', newline='') as fh:
        writer = csv.DictWriter(fh, keys)
        writer.writeheader()
        writer.writerows(rows)


def horizon_plot(root, out, experiment, configs, by_config):
    fig, ax = plt.subplots(figsize=(7, 4.2))
    drawn = False
    for config in configs:
        curves = []
        for directory, _ in by_config.get(config, []):
            path = directory/'feature-scores-test.csv'
            if not path.exists():
                continue
            err, n = defaultdict(float), defaultdict(float)
            with path.open() as fh:
                for r in csv.DictReader(fh):
                    if r['model_bucket_index_error'] == '' or r['scope'] != 'client':
                        continue
                    step, count = int(r['horizon_step']), float(r['observed'])
                    err[step] += float(r['model_bucket_index_error']) * count
                    n[step] += count
            curves.append([err[s] / n[s] for s in sorted(err)])
        if curves:
            length = min(map(len, curves))
            curve = np.mean([c[:length] for c in curves], axis=0)
            token_ms = CONFIGS[config]['token_ms']
            ax.plot(np.arange(1, length + 1) * token_ms / 1000, curve, marker='o', ms=3, label=config)
            drawn = True
    if drawn:
        ax.set(xlabel='Forecast horizon (s)', ylabel='Client bucket-index error (test)', title=experiment)
        ax.grid(alpha=.25)
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(out/f"horizon-{experiment.split()[0].lower()}.png", dpi=150)
    plt.close(fig)


def replicates(by_config):
    """Per config: the std of test error across the RNG replicates of one household, averaged
    over households (households with a single replicate in the test split are skipped)."""
    rows = []
    for config, runs in sorted(by_config.items()):
        per_rng = defaultdict(lambda: [0.0, 0.0])   # (profile, rng_run) -> [error sum, count]
        for directory, _ in runs:
            path = directory/'run-scores-test.csv'
            if not path.exists():
                continue
            with path.open() as fh:
                for r in csv.DictReader(fh):
                    if r['model_bucket_index_error'] == '':
                        continue
                    n = float(r['observed'])
                    key = (r['profile'], r['rng_run'])
                    per_rng[key][0] += float(r['model_bucket_index_error']) * n
                    per_rng[key][1] += n
        by_home = defaultdict(list)
        for (profile, _), (total, n) in per_rng.items():
            if n:
                by_home[profile].append(total / n)
        spread = [float(np.std(v, ddof=1)) for v in by_home.values() if len(v) > 1]
        if by_home:
            rows.append(dict(config=config, households=len(by_home), households_with_replicates=len(spread),
                             mean_replicates_per_household=float(np.mean([len(v) for v in by_home.values()])),
                             test_bucket_error_mean=float(np.mean([np.mean(v) for v in by_home.values()])),
                             test_bucket_error_std_across_replicates=float(np.mean(spread)) if spread else None))
    return rows


def probes(root):
    grouped = defaultdict(list)
    for path in sorted((root/'probes').glob('*/probes.json')):
        data = json.loads(path.read_text())
        for r in data['rows']:
            grouped[(r['model'], r['features'], r['split'], r['label'])].append(r)
    rows = []
    for (model, features, split, label), items in sorted(grouped.items()):
        row = dict(model=model, features=features, split=split, label=label, seeds=len(items))
        for k in ('macroF1', 'accuracy', 'balancedAccuracy', 'majorityAccuracy', 'positiveF1', 'auroc',
                  'positiveRate'):
            mean, std, _ = stat([i.get(k) for i in items])
            row[k] = mean
            row[k + '_std'] = std
        rows.append(row)
    return rows


# Display unit per target: (label, factor applied to the per-token value, unit). Byte counters
# become rates; the token length is filled in at run time.
UNITS = {
    'e2e_dl_bytes': ('DL throughput', 'rate', 'Mbit/s'), 'e2e_ul_bytes': ('UL throughput', 'rate', 'Mbit/s'),
    'e2e_dl_delay_ms': ('DL one-way delay', 1, 'ms'), 'e2e_ul_delay_ms': ('UL one-way delay', 1, 'ms'),
    'e2e_dl_lost': ('DL lost packets', 1, 'per token'), 'e2e_ul_lost': ('UL lost packets', 1, 'per token'),
    'dl_mac_delay_ms': ('MAC delay', 1, 'ms'), 'ap_queue_bytes': ('AP queue', 1e-3, 'kB'),
    'ul_snr_db': ('UL SNR', 1, 'dB'), 'dl_phy_mbps': ('DL PHY rate', 1, 'Mbit/s'),
    'dl_retries': ('DL retries', 1, 'per token'), 'dl_airtime_ms': ('DL airtime', 1, 'ms per token'),
    'idle_frac': ('Channel idle', 1, 'fraction'), 'cca_busy_frac': ('CCA busy', 1, 'fraction'),
    'qdisc_bytes': ('Qdisc backlog', 1e-3, 'kB'), 'transmitting_clients': ('Transmitting clients', 1, 'clients'),
    'associated_clients': ('Associated clients', 1, 'clients'), 'obss_airtime_ms': ('Neighbour airtime', 1, 'ms per token'),
}
UNIT_CONFIGS = tuple(c + v for c in ('wifi-unum', 'tier-endpoint', 'unum-endpoint', 'lstm', 'mlp') for v in ('', '-100ms'))


def units(summary, token_s):
    rows = []
    for r in summary:
        if r['split'] != 'test' or r['config'] not in UNIT_CONFIGS:
            continue
        for key in r:
            if not key.startswith('mae:') or r[key] is None:
                continue
            feature = key[4:]
            label, factor, unit = UNITS.get(feature, (feature, 1, ''))
            seconds = CONFIGS[r['config']]['token_ms'] / 1000 if r['config'] in CONFIGS else token_s
            factor = 8 / seconds / 1e6 if factor == 'rate' else factor
            scale = lambda v: v * factor if v is not None else None
            rows.append(dict(config=r['config'], feature=feature, signal=label, unit=unit,
                             model_mae=scale(r[key]), persistence_mae=scale(r.get('pmae:' + feature)),
                             mase=r.get('mase:' + feature), mase_bucket_median=r.get('mase_bucket_median:' + feature),
                             rpss=r.get('rpss:' + feature)))
    return rows


SUBSETS = {'all': lambda feature, scope: True,
           'client': lambda feature, scope: scope == 'client',
           'outcome': lambda feature, scope: feature in OUTCOME_TARGETS}


def run_sums(directory, split, subset):
    """Per run of one trained model, sums over the subset's targets: [n, model bucket error,
    persistence bucket error, model RPS, {feature: [model MAE sum, persistence MAE sum]}]."""
    path = directory/f"run-scores-{split.replace(':', '-')}.csv"
    if not path.exists():
        return {}
    comparison = json.loads((directory/'comparison.json').read_text())
    scope = {f: v.get('scope') for f, v in (comparison['splits'].get(split, {}).get('features') or {}).items()}
    keep = SUBSETS[subset]
    acc = {}
    with path.open() as fh:
        for r in csv.DictReader(fh):
            if r['model_bucket_index_error'] == '' or not keep(r['feature'], scope.get(r['feature'])):
                continue
            a = acc.setdefault(r['run'], dict(profile=r['profile'], n=0.0, m=0.0, p=0.0, rps=0.0, rps_n=0.0,
                                              mae=defaultdict(lambda: [0.0, 0.0])))
            n = float(r['observed'])
            a['n'] += n
            a['m'] += float(r['model_bucket_index_error']) * n
            a['p'] += float(r['persistence_bucket_index_error']) * n
            if r.get('model_rps') not in (None, ''):
                a['rps'] += float(r['model_rps']) * n
                a['rps_n'] += n
            un = float(r.get('unit_observed') or 0)
            if un and r['model_mae'] != '' and r['persistence_mae'] != '':
                a['mae'][r['feature']][0] += float(r['model_mae']) * un
                a['mae'][r['feature']][1] += float(r['persistence_mae']) * un
    return acc


def by_home(by_config, config, split, subset='all', metric='error'):
    """Household -> (model value, persistence value), pooled over its runs (and training seeds).

    metric 'error': mean bucket-index error; 'rps_ratio': model RPS / persistence RPS (= 1 - RPSS);
    'mase': mean over the subset's features of model MAE / last-value MAE. Lower is better for all.
    """
    pooled = {}
    for directory, _ in by_config.get(config, []):
        for a in run_sums(directory, split, subset).values():
            h = pooled.setdefault(a['profile'], dict(n=0.0, m=0.0, p=0.0, rps=0.0, rps_n=0.0, rps_p=0.0,
                                                     mae=defaultdict(lambda: [0.0, 0.0])))
            h['n'] += a['n']; h['m'] += a['m']; h['p'] += a['p']
            if a['rps_n'] == a['n']:
                h['rps'] += a['rps']; h['rps_n'] += a['rps_n']; h['rps_p'] += a['p']
            for f, (mm, pp) in a['mae'].items():
                h['mae'][f][0] += mm; h['mae'][f][1] += pp
    out = {}
    for home, h in pooled.items():
        if metric == 'error' and h['n']:
            out[home] = (h['m'] / h['n'], h['p'] / h['n'])
        elif metric == 'rps_ratio' and h['rps_n'] and h['rps_p']:
            out[home] = (h['rps'] / h['rps_p'], 1.0)
        elif metric == 'mase':
            ratios = [mm / pp for mm, pp in h['mae'].values() if pp > 0]
            if ratios:
                out[home] = (float(np.mean(ratios)), 1.0)
    return out


def bootstrap(values, reps=4000, seed=7):
    values = np.asarray(values, float)
    if len(values) < 2:
        return None, None
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, len(values), (reps, len(values)))].mean(1)
    return float(np.quantile(means, .025)), float(np.quantile(means, .975))


def homes(by_config):
    rows = []
    for config in sorted(by_config):
        h = by_home(by_config, config, 'test')
        if not h:
            continue
        errors = [m for m, _ in h.values()]
        skill = [1 - m / p for m, p in h.values() if p]
        lo, hi = bootstrap(errors)
        slo, shi = bootstrap(skill)
        row = dict(config=config, households=len(h), error=float(np.mean(errors)), error_ci_low=lo,
                   error_ci_high=hi, skill_vs_persistence=float(np.mean(skill)) if skill else None,
                   skill_ci_low=slo, skill_ci_high=shi)
        o = by_home(by_config, config, 'test', 'outcome')
        if o:
            oerr = [m for m, _ in o.values()]
            olo, ohi = bootstrap(oerr)
            row.update(outcome_error=float(np.mean(oerr)), outcome_error_ci_low=olo, outcome_error_ci_high=ohi)
        rows.append(row)
    return rows


# (first, second, split, target subset, metric): the first is expected to be better (lower).
# Configs with different target sets are compared on a subset both predict: 'outcome' (the six
# per-client end-to-end outcomes) or 'client' (every per-client target).
COMPARISONS = [
    # E1 formulation and baselines (all joint, 18 targets)
    ('wifi-unum', 'absolute', 'test', 'all', 'error'),
    ('wifi-unum', 'lstm', 'test', 'all', 'error'),
    ('wifi-unum', 'mlp', 'test', 'all', 'error'),
    # E2 history
    ('history-c50', 'wifi-unum', 'test', 'all', 'error'),
    # E5 the original UNUM predicts no AP targets: compare on the per-client targets and outcomes
    ('tier-endpoint', 'unum-endpoint', 'test', 'client', 'error'),
    ('wifi-unum', 'unum-endpoint', 'test', 'client', 'error'),
    ('wifi-unum', 'unum-endpoint', 'test', 'outcome', 'error'),
    # E6 joint vs per-client: the per-client model predicts no AP targets
    ('wifi-unum', 'per-client', 'test', 'client', 'error'),
    ('wifi-unum', 'per-client', 'test', 'outcome', 'error'),
]
# The same comparisons on the full 100 ms token set (jobs.VARIANT).
COMPARISONS += [(a + '-100ms', b + '-100ms', *rest) for a, b, *rest in COMPARISONS]


def comparisons(by_config):
    rows = []
    for first, second, split, subset, metric in COMPARISONS:
        a = by_home(by_config, first, split, subset, metric)
        b = by_home(by_config, second, split, subset, metric)
        shared = sorted(set(a) & set(b))
        if not shared:
            continue
        diff = [a[h][0] - b[h][0] for h in shared]
        lo, hi = bootstrap(diff)
        rows.append(dict(first=first, second=second, split=split, targets=subset, metric=metric,
                         households=len(shared), first_error=float(np.mean([a[h][0] for h in shared])),
                         second_error=float(np.mean([b[h][0] for h in shared])), difference=float(np.mean(diff)),
                         ci_low=lo, ci_high=hi, first_better_share=float(np.mean(np.asarray(diff) < 0))))
    return rows


def markdown(summary, probe_rows, classical, home_rows=(), compare_rows=(), unit_rows=(), root=Path('.')):
    lines = ['# Home Wi-Fi UNUM study', '',
             'Mean ± sample std over training seeds (n = seeds). Bucket error: mean |predicted - true| '
             'bucket index over associated clients and AP targets, lower is better; configs predict different '
             'target sets (outcome-only tiers and endpoint models: 6 targets; the others: 18), so compare across '
             'them with the outcome columns (the six per-client end-to-end outcomes). MASE: per-feature model '
             'MAE / raw last-value MAE (median over features), < 1 beats last-value. RPSS: ranked probability '
             'skill against last value (> 0 is better); it rewards a well-calibrated forecast distribution where '
             'the median alone cannot beat last value.', '']
    by = {(r['config'], r['split']): r for r in summary}
    if compare_rows:
        lines += ['## Paired differences across households', '',
                  'Error difference (first minus second, negative = first is better) averaged over the households '
                  'of the split, with a 95% bootstrap interval over households and the share of households where the '
                  'first config is better. Training seeds are averaged first, so the interval reflects variation '
                  'between homes, not training noise.', '',
                  '| first | second | targets | metric | households | first | second | difference [95% CI] | first better in |',
                  '|---|---|---|---|---|---|---|---|---|']
        for r in compare_rows:
            lines.append(f"| {r['first']} | {r['second']} | {r['targets']} | {r['metric']} | "
                         f"{r['households']} | {fmt(r['first_error'])} | {fmt(r['second_error'])} | "
                         f"{fmt(r['difference'])} [{fmt(r['ci_low'])}, {fmt(r['ci_high'])}] | "
                         f"{100 * r['first_better_share']:.0f}% |")
        lines.append('')
    if home_rows:
        lines += ['## Test error across households', '',
                  '| config | households | error [95% CI] | skill vs last value [95% CI] | outcome error [95% CI] |',
                  '|---|---|---|---|---|']
        for r in home_rows:
            lines.append(f"| {r['config']} | {r['households']} | {fmt(r['error'])} [{fmt(r['error_ci_low'])}, "
                         f"{fmt(r['error_ci_high'])}] | {fmt(r['skill_vs_persistence'])} [{fmt(r['skill_ci_low'])}, "
                         f"{fmt(r['skill_ci_high'])}] | {fmt(r.get('outcome_error'))} [{fmt(r.get('outcome_error_ci_low'))}, "
                         f"{fmt(r.get('outcome_error_ci_high'))}] |")
        lines.append('')
    if unit_rows:
        lines += ['## Per-signal errors in real units (test)', '',
                  'MAE of the model and of last value in each signal\'s unit (byte counters as rates). MASE (old '
                  'decode): the earlier bucket-median point forecast.', '',
                  '| config | signal | unit | model MAE | last-value MAE | MASE | MASE (old decode) | RPSS |',
                  '|---|---|---|---|---|---|---|---|']
        for r in unit_rows:
            lines.append(f"| {r['config']} | {r['signal']} | {r['unit']} | {fmt(r['model_mae'])} | "
                         f"{fmt(r['persistence_mae'])} | {fmt(r['mase'])} | {fmt(r['mase_bucket_median'])} | "
                         f"{fmt(r['rpss'])} |")
        lines.append('')
    for title, e in EXPERIMENTS.items():
        lines += [f'## {title}', '', e['question'], '']
        if e['configs']:
            lines += ['| config | n | test bucket error | persistence | context mean | median MASE | RPSS | '
                      'outcome error | outcome persistence | outcome RPSS | outcome median MASE | '
                      'drop P / R | spike P / R |', '|---|---|---|---|---|---|---|---|---|---|---|---|---|']
            for config in e['configs']:
                r = by.get((config, 'test'))
                if not r:
                    lines.append(f'| {config} | 0 | pending | | | | | | | | | | |')
                    continue
                pr = lambda k: f"{fmt(r.get(k + '_precision'), digits=2)} / {fmt(r.get(k + '_recall'), digits=2)}"
                lines.append(f"| {config} | {r['seeds']} | {fmt(r.get('model_bucket_error'), r.get('model_bucket_error_std'))} | "
                             f"{fmt(r.get('persistence_bucket_error'))} | {fmt(r.get('context_mean_bucket_error'))} | "
                             f"{fmt(r.get('median_mase'), r.get('median_mase_std'))} | {fmt(r.get('rpss'))} | "
                             f"{fmt(r.get('outcome_model_bucket_error'))} | {fmt(r.get('outcome_persistence_bucket_error'))} | "
                             f"{fmt(r.get('outcome_rpss'))} | {fmt(r.get('outcome_median_mase'))} | "
                             f"{pr('drop')} | {pr('spike')} |")
            lines.append('')
        number = title.split()[0]
        for config in e.get('ablate', []):
            for path in sorted((root/'ablations').glob(f'{config}-s*/ablations.json')):
                groups = json.loads(path.read_text())['groups']
                base = groups['none']['methods']['model']['meanBucketIndexError']
                lines += [f'Permutation ablation of `{path.parent.name}` (test): bucket error with one input group '
                          'shuffled across samples; the increase is how much the model relies on that group.', '',
                          '| shuffled group | bucket error | increase | outcome bucket error |', '|---|---|---|---|']
                for group, result in groups.items():
                    err = result['methods']['model']['meanBucketIndexError']
                    out_err = ((result.get('subsets') or {}).get('outcome') or {}).get('methods', {}).get('model', {})
                    lines.append(f"| {group} | {fmt(err)} | {fmt(err - base)} | {fmt(out_err.get('meanBucketIndexError'))} |")
                lines.append('')
        if number == 'E8':
            # Multiclass labels: balanced accuracy (chance = 1 / classes); binary event labels: AUROC
            # (chance = 0.5). Both ignore class imbalance, unlike accuracy.
            wanted = [('behaviour@0s', 'balancedAccuracy'), ('behaviour@5s', 'balancedAccuracy'),
                      ('behaviour@30s', 'balancedAccuracy'), ('time_to_switch', 'balancedAccuracy'),
                      ('switch_within@10s', 'auroc'), ('switch_within@60s', 'auroc'),
                      ('leaves_within@60s', 'auroc'), ('active_clients@0s', 'balancedAccuracy'),
                      ('neighbor_change_within@10s', 'auroc')]
            lines += ['| model | features | ' + ' | '.join(f'{w} ({"AUROC" if m == "auroc" else "bal. acc."})'
                                                          for w, m in wanted) + ' |',
                      '|---|---|' + '---|' * len(wanted)]
            table = defaultdict(dict)
            for r in probe_rows:
                if r['split'] == 'test':
                    table[(r['model'], r['features'])][r['label']] = r
            for (model, features), labels in sorted(table.items()):
                cells = [fmt(labels[w].get(m), labels[w].get(m + '_std')) if w in labels else 'n/a' for w, m in wanted]
                lines.append(f'| {model} | {features} | ' + ' | '.join(cells) + ' |')
            lines += ['', 'Test split. Probes are class-balanced. Every label, metric, split and seed: probes.csv.', '']
        if number == 'E1' and classical:
            lines += ['Classical baselines (unit-level, mean ± std over RNG replicates): '
                      '`classical/report.md`.', '']
    return '\n'.join(lines) + '\n'


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--tokens', type=Path, help='token directory with the profile table (default: <root>/tokens-10ms-sub)')
    args = p.parse_args()
    root = args.root.resolve()
    out = root/'report'
    out.mkdir(parents=True, exist_ok=True)
    token_index = (args.tokens or root/'tokens-10ms-sub')/'token-index.json'
    by_config = load_models(root)
    summary = summarize(by_config)
    probe_rows = probes(root) if (root/'probes').exists() else []
    write_csv(out/'summary.csv', summary)
    write_csv(out/'replicates.csv', replicates(by_config))
    write_csv(out/'probes.csv', probe_rows)
    token_s = json.loads(token_index.read_text())['tokenMs'] / 1000 if token_index.exists() else 0.1
    unit_rows = units(summary, token_s)
    home_rows = homes(by_config)
    compare_rows = comparisons(by_config)
    write_csv(out/'units.csv', unit_rows)
    write_csv(out/'homes.csv', home_rows)
    write_csv(out/'comparisons.csv', compare_rows)
    for title, e in EXPERIMENTS.items():
        if e['configs']:
            horizon_plot(root, out, title, e['configs'], by_config)
    (out/'report.md').write_text(markdown(summary, probe_rows, (root/'classical/report.json').exists(),
                                          home_rows, compare_rows, unit_rows, root))
    print(f'{len(by_config)} configs, {sum(map(len, by_config.values()))} trained models, '
          f'{len(probe_rows)} probe rows -> {out}/report.md')


if __name__ == '__main__':
    main()

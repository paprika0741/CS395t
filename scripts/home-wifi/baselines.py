#!/usr/bin/env python3
"""Classical forecasting baselines on a home-wifi dataset.

  python3 scripts/home-wifi/baselines.py --dataset results/home-wifi/pilot/dataset

Each target is a per-client or AP-wide series, optionally smoothed by a trailing
mean of --smooth bins. At bin t a predictor sees that series up to t and forecasts
bin t+h for every horizon h (in bins):

  last   y(t)                      ewma  exponential average, alpha chosen on train
  mean   mean of the last --history bins
  ar     linear model on the last --ar-order values, least squares on train

Per-client samples are taken only while the AP lists the client as associated.
Missing values (delay or SNR with no packets) are forward-filled as inputs and never
used as targets. Metrics: MAE, MASE (MAE / last-value MAE on the same samples),
precision/recall of throughput drops (y(t+h) < 0.5 y(t), y(t) >= 1 Mbit/s) and
delay spikes (y(t+h) > 2 y(t) and +20 ms), and F1 for "client active at t+h"
(ground truth) predicted from the AP-visible traffic of the last second. Results
are the mean and standard deviation over RNG replicates. Splits other than train
and validation (test, heldout:*) are reported.

Traces sampled finer than --bin-ms (e.g. every 10 ms) are first combined into --bin-ms bins
with the tokenizer's rules (sums, sample-weighted means, last values), so the baselines see
the same 100 ms resolution as the 100 ms-token models and --horizons/--history stay in 100 ms bins.
"""

import argparse
import json
import warnings
from pathlib import Path

import numpy as np

from home_dataset import AP_COLUMNS, AUX_CLIENT_COLUMNS, CLIENT_COLUMNS
from tokenize_home import AP_AGG, CLIENT_AGG, CLIENT_WEIGHTED, aggregate

ALPHAS = (0.05, 0.1, 0.2, 0.5, 0.8)


def client(run, name):
    return run['client'][..., CLIENT_COLUMNS.index(name)].astype(np.float64)


def ap(run, name):
    return run['ap'][:, AP_COLUMNS.index(name)].astype(np.float64)[:, None]


# name -> (per-client or AP-wide, series function returning (T, S), change kind)
TARGETS = {
    'dl_mbps': ('client', lambda r, dt: client(r, 'e2e_dl_bytes') * 8 / dt / 1e6, 'drop'),
    'ul_mbps': ('client', lambda r, dt: client(r, 'e2e_ul_bytes') * 8 / dt / 1e6, 'drop'),
    'e2e_dl_delay_ms': ('client', lambda r, dt: client(r, 'e2e_dl_delay_ms'), 'spike'),
    'dl_mac_delay_ms': ('client', lambda r, dt: client(r, 'dl_mac_delay_ms'), 'spike'),
    'ap_queue_kb': ('client', lambda r, dt: client(r, 'ap_queue_bytes') / 1024, None),
    'ul_snr_db': ('client', lambda r, dt: client(r, 'ul_snr_db'), None),
    'busy_frac': ('ap', lambda r, dt: 1 - ap(r, 'idle_frac'), None),
    'total_dl_mbps': ('ap', lambda r, dt: client(r, 'e2e_dl_bytes').sum(axis=1, keepdims=True) * 8 / dt / 1e6,
                      'drop'),
}


def trailing_mean(y, window):
    """Mean of the last `window` finite values at each bin (NaN when none)."""
    if window <= 1:
        return y
    finite = np.isfinite(y)
    total = np.cumsum(np.where(finite, y, 0.0), axis=0)
    count = np.cumsum(finite, axis=0)
    total[window:] -= total[:-window].copy()
    count[window:] -= count[:-window].copy()
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(count > 0, total / count, np.nan)


def forward_fill(y):
    index = np.where(np.isfinite(y), np.arange(len(y))[:, None], 0)
    np.maximum.accumulate(index, axis=0, out=index)
    return y[index, np.arange(y.shape[1])]  # still NaN before the first finite value


def ewma(x, alpha):
    """Exponential average of a forward-filled series, started at its first finite value."""
    out = np.empty_like(x)
    state = x[0].copy()
    for t in range(len(x)):
        state = np.where(np.isfinite(state), alpha * x[t] + (1 - alpha) * state, x[t])
        out[t] = state
    return out


def series(run, interval_s, smooth):
    """Smoothed target, forward-filled input and sample eligibility of every target."""
    associated = client(run, 'ap_associated') > 0
    result = {}
    for name, (scope, fn, _) in TARGETS.items():
        y = trailing_mean(fn(run, interval_s), smooth)
        eligible = associated if scope == 'client' else np.ones_like(y, dtype=bool)
        result[name] = (y, forward_fill(y), eligible)
    return result


def gather(runs, target, horizons, args):
    """Per horizon: target, last, mean, lag matrix, EWMAs and replicate of every sample."""
    out = {h: {k: [] for k in ('y', 'last', 'mean', 'lags', 'rng', *ALPHAS)} for h in horizons}
    first = max(args.history, args.ar_order) - 1
    for run in runs:
        y, x, eligible = run['series'][target]
        smoothed = {a: ewma(x, a) for a in ALPHAS}
        for h in horizons:
            t = np.arange(first, len(y) - h, args.stride)
            if not len(t):
                continue
            lags = np.stack([x[t - k] for k in range(args.ar_order - 1, -1, -1)], axis=-1)
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)  # all-NaN history before first sample
                mean = np.nanmean(np.stack([x[t - k] for k in range(args.history)]), axis=0)
            keep = eligible[t] & np.isfinite(y[t + h]) & np.all(np.isfinite(lags), axis=-1)
            d = out[h]
            d['y'].append(y[t + h][keep])
            d['last'].append(x[t][keep])
            d['mean'].append(mean[keep])
            d['lags'].append(lags[keep])
            d['rng'].append(np.broadcast_to(run['rngRun'], keep.shape)[keep])
            for a in ALPHAS:
                d[a].append(smoothed[a][t][keep])
    for h in horizons:
        for key, parts in out[h].items():
            width = (0, args.ar_order) if key == 'lags' else (0,)
            out[h][key] = np.concatenate(parts) if parts else np.empty(width)
    return out


def change_scores(kind, current, actual, predicted):
    """Precision and recall of the change events a controller would act on."""
    if kind == 'drop':
        base = current >= 1.0
        event, alarm = base & (actual < 0.5 * current), base & (predicted < 0.5 * current)
    else:
        event = (actual > 2 * current) & (actual - current > 20)
        alarm = (predicted > 2 * current) & (predicted - current > 20)
    hits = np.sum(event & alarm)
    precision = hits / alarm.sum() if alarm.sum() else np.nan
    recall = hits / event.sum() if event.sum() else np.nan
    return precision, recall


def summarize(values):
    values = np.array([v for v in values if np.isfinite(v)])
    return dict(mean=float(values.mean()) if len(values) else None,
                std=float(values.std()) if len(values) > 1 else None, replicates=len(values))


def evaluate_target(kind, fit, splits):
    """Fit EWMA alpha and AR weights on train, then score every reported split."""
    results = {}
    for h, train in fit.items():
        alpha = min(ALPHAS, key=lambda a: np.mean(np.abs(train[a] - train['y']))) if len(train['y']) else ALPHAS[0]
        design = np.concatenate([train['lags'], np.ones((len(train['y']), 1))], axis=1)
        ridge = 1e-6 * np.eye(design.shape[1])
        weights = np.linalg.solve(design.T @ design + ridge, design.T @ train['y']) if len(train['y']) \
            else np.zeros(design.shape[1])
        results[h] = dict(ewmaAlpha=alpha, splits={})
        for split, data in splits.items():
            d = data[h]
            predictions = dict(last=d['last'], ewma=d[alpha], mean=d['mean'],
                               ar=np.concatenate([d['lags'], np.ones((len(d['y']), 1))], axis=1) @ weights)
            per = {p: dict(mae=[], mase=[], precision=[], recall=[]) for p in predictions}
            for rng in np.unique(d['rng']):
                m = d['rng'] == rng
                base = np.mean(np.abs(d['last'][m] - d['y'][m]))
                for p, pred in predictions.items():
                    mae = np.mean(np.abs(pred[m] - d['y'][m]))
                    per[p]['mae'].append(mae)
                    per[p]['mase'].append(mae / base if base > 0 else np.nan)
                    if kind:
                        precision, recall = change_scores(kind, d['last'][m], d['y'][m], pred[m])
                        per[p]['precision'].append(precision)
                        per[p]['recall'].append(recall)
            results[h]['splits'][split] = dict(samples=int(len(d['y'])), predictors={
                p: {k: summarize(v) for k, v in metrics.items() if v} for p, metrics in per.items()})
    return results


def activity_f1(runs, horizons, args, interval_s):
    """F1 of 'active at t+h' from the AP-visible traffic of the last second, and of always-active."""
    window = max(1, round(1.0 / interval_s))
    scores = {h: {'last-traffic': {}, 'always-active': {}} for h in horizons}
    for run in runs:
        active = (client(run, 'present') > 0) & (client(run, 'activity') > 0)
        traffic = trailing_mean(client(run, 'dl_acked_bytes') + client(run, 'ul_rx_bytes'), window)
        observed = traffic * window >= args.active_bytes
        eligible = client(run, 'ap_associated') > 0
        for h in horizons:
            t = np.arange(args.history - 1, len(active) - h, args.stride)
            keep = eligible[t]
            for name, pred in (('last-traffic', observed[t]), ('always-active', np.ones_like(keep))):
                counts = scores[h][name].setdefault(run['rngRun'], np.zeros(3))
                truth = active[t + h][keep]
                guess = pred[keep]
                counts += [np.sum(truth & guess), np.sum(~truth & guess), np.sum(truth & ~guess)]
    result = {}
    for h, by_name in scores.items():
        result[h] = {}
        for name, by_rng in by_name.items():
            f1 = [2 * tp / (2 * tp + fp + fn) if tp + fp + fn else np.nan for tp, fp, fn in by_rng.values()]
            result[h][name] = summarize(f1)
    return result


def fmt(stat, digits=3):
    if stat is None or stat['mean'] is None:
        return 'n/a'
    std = f" ± {stat['std']:.{digits}f}" if stat['std'] is not None else ''
    return f"{stat['mean']:.{digits}f}{std}"


def write_markdown(path, report):
    lines = [f"# Home Wi-Fi baselines\n", f"Dataset: `{report['dataset']}`  ",
             f"Bin {report['intervalS'] * 1000:.0f} ms, smoothing {report['smoothBins']} bins, "
             f"history {report['historyBins']} bins, AR order {report['arOrder']}, stride {report['stride']}. "
             f"Values are mean ± std over RNG replicates.\n"]
    for split in report['reportedSplits']:
        lines += [f"## {split}\n", '| target | h (bins) | samples | MAE last | MASE ewma | MASE mean | MASE ar | '
                  'change P/R ewma | change P/R ar |', '|---|---|---|---|---|---|---|---|---|']
        for target, by_h in report['targets'].items():
            for h, result in by_h.items():
                s = result['splits'].get(split)
                if not s:
                    continue
                p = s['predictors']
                pr = lambda name: (f"{fmt(p[name].get('precision'), 2)} / {fmt(p[name].get('recall'), 2)}"
                                   if 'precision' in p[name] else '')
                lines.append(f"| {target} | {h} | {s['samples']} | {fmt(p['last']['mae'])} | "
                             f"{fmt(p['ewma']['mase'])} | {fmt(p['mean']['mase'])} | {fmt(p['ar']['mase'])} | "
                             f"{pr('ewma')} | {pr('ar')} |")
        lines += ['', '| client active F1 | h (bins) | last-traffic | always-active |', '|---|---|---|---|']
        for h, by_name in report['activity'].get(split, {}).items():
            lines.append(f"| | {h} | {fmt(by_name['last-traffic'])} | {fmt(by_name['always-active'])} |")
        lines.append('')
    path.write_text('\n'.join(lines) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--dataset', type=Path, required=True, help='<campaign>/dataset')
    parser.add_argument('--horizons', type=int, nargs='+', default=[1, 5, 10, 30, 50])
    parser.add_argument('--history', type=int, default=50, help='bins seen by the mean predictor')
    parser.add_argument('--ar-order', type=int, default=10)
    parser.add_argument('--smooth', type=int, default=5, help='trailing-mean bins applied to every target')
    parser.add_argument('--stride', type=int, default=10, help='bins between evaluated forecast origins')
    parser.add_argument('--active-bytes', type=float, default=10_000,
                        help='AP-visible bytes in the last second that count as active')
    parser.add_argument('--out', type=Path, help='default: <dataset>/baselines')
    parser.add_argument('--bin-ms', type=int, default=100,
                        help='combine finer trace bins into bins of this length first')
    args = parser.parse_args()

    index = json.loads((args.dataset/'index.json').read_text())
    trace_ms = round(index['intervalS'] * 1000)
    if args.bin_ms % trace_ms:
        raise SystemExit(f'--bin-ms must be a multiple of the {trace_ms} ms trace bin')
    k = args.bin_ms // trace_ms
    interval_s = index['intervalS'] * k
    by_split = {}
    for entry in index['runs']:
        with np.load(args.dataset/entry['path']) as saved:
            aux = ({name: saved['client_aux'][..., i] for i, name in enumerate(AUX_CLIENT_COLUMNS)}
                   if 'client_aux' in saved.files else None)
            run = dict(client=aggregate(saved['client'], CLIENT_COLUMNS, CLIENT_AGG, CLIENT_WEIGHTED, k, aux),
                       ap=aggregate(saved['ap'], AP_COLUMNS, AP_AGG, {}, k), rngRun=entry['rngRun'])
        run['series'] = series(run, interval_s, args.smooth)
        by_split.setdefault(entry['split'], []).append(run)
    if 'train' not in by_split:
        raise SystemExit('the dataset has no train split to fit EWMA/AR on')
    reported = sorted(s for s in by_split if s not in ('train', 'validation'))

    report = dict(dataset=str(args.dataset), intervalS=interval_s, smoothBins=args.smooth,
                  historyBins=args.history, arOrder=args.ar_order, stride=args.stride,
                  horizons=args.horizons, reportedSplits=reported, targets={}, activity={})
    for target, (_, _, kind) in TARGETS.items():
        fit = gather(by_split['train'], target, args.horizons, args)
        splits = {s: gather(by_split[s], target, args.horizons, args) for s in reported}
        report['targets'][target] = evaluate_target(kind, fit, splits)
        print('evaluated', target, flush=True)
    for split in reported:
        report['activity'][split] = activity_f1(by_split[split], args.horizons, args, interval_s)

    out = args.out or args.dataset/'baselines'
    out.mkdir(parents=True, exist_ok=True)
    (out/'report.json').write_text(json.dumps(report, indent=2) + '\n')
    write_markdown(out/'report.md', report)
    print(f'wrote {out}/report.json and report.md')


if __name__ == '__main__':
    main()

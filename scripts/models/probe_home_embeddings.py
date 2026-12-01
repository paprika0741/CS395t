#!/usr/bin/env python3
"""How well do forecasting embeddings encode latent user patterns?

  python3 scripts/models/probe_home_embeddings.py --tokens <tokens> \
      --model <trained output dir> --output <probe dir>
  python3 scripts/models/probe_home_embeddings.py --tokens <tokens> --raw-only --context 50 --output <dir>

A trained model is frozen; its embedding at the last context token t is read out:
the per-client entity state z(t, k) together with the AP summary z(t) for wifi-unum,
the whole-AP vector z(t) for flat models (one probe per client slot, since flat slots
are not interchangeable), and the focal vector for single-client models. Linear
(multinomial logistic) probes are fitted on train windows and scored on test windows
(the forecaster's window split, see home_data). Nothing is fine-tuned, so a probe measures what the forecasting
objective already put into the embedding.

Labels (never model inputs), for each client the AP lists as associated at t. State labels
are read at a fixed horizon; event labels ask whether something happens anywhere in a window,
which is far less imbalanced than the state at one instant:
  behaviour@Hs           activity, or 'away', H seconds after t (0 = the current state)
  active@Hs              present and not idle
  switch_within@Hs       the behaviour changes at least once in (t, t + H]
  leaves_within@Hs       the client is present at t and goes away in (t, t + H]
  time_to_switch         seconds to the next behaviour change: <10, 10-30, 30-60, >=60
  demand@0s              offered downlink bytes bucket at t (application demand, not delivery)
  device                 device type (also an input of the full tier: a sanity check)
and AP-wide: active_clients@Hs, neighbors_on@0s, neighbor_change_within@Hs, waveform_on@0s.

Probes weight classes inversely to their train frequency and pick the L2 penalty by balanced
accuracy, so a rare class cannot be ignored; scores include balanced accuracy and AUROC
(one-vs-rest, averaged over classes) besides macro-F1.

Controls on the same samples:
  random-init   the same architecture with untrained weights (what the input
                embedding and architecture give for free)
  raw-last      one-hot input buckets of that client (and the AP) at t
  raw-context   raw-last plus the per-feature mean bucket and missing share over the
                whole context: a strong no-learning summary of the history
  majority      the most frequent train class
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from home_data import MISSING, Tokens, view  # noqa: E402
from wifi_unum import Trial, build  # noqa: E402

PENALTIES = (1e-4, 1e-3, 1e-2, 1e-1)


def load_model(model_dir: Path, tokens: Tokens, device, untrained=False):
    saved = torch.load(model_dir/'best.pt', map_location=device, weights_only=False)
    schema = tokens.schema(saved['tier'], saved['targets'], tuple(saved.get('dropGroups') or ()))
    model = build(saved['architecture'], schema, saved['context'], saved['horizon'], Trial(**saved['trial']),
                  saved['delta']).to(device)
    if not untrained:
        model.load_state_dict(saved['state'])
    model.eval()
    return model, schema, saved


SWITCH_BINS_S = (10, 30, 60)   # time_to_switch classes: <10, 10-30, 30-60, >=60 s


def samples(tokens, split_name, context, length, reach, count, rng):
    """The split's windows of ``length`` tokens (the forecaster's own cut, so probe train windows
    are forecaster train windows) whose labels exist ``reach`` tokens after the last context token."""
    split = tokens.split(split_name)
    starts = split.windows(length)
    end = split.offsets[split.run_of[starts] + 1]
    starts = starts[starts + context + reach <= end]
    if len(starts) > count:
        starts = np.sort(rng.choice(starts, count, replace=False))
    return split, starts


def _ahead(array, origins, steps, slots=None, column=0):
    """Label values from each origin to origin + steps: (N, steps + 1), int64."""
    idx = origins[:, None] + np.arange(steps + 1)[None, :]
    if slots is None:
        return np.asarray(array[idx, column]).astype(np.int64)
    return np.asarray(array[idx, slots[:, None], column]).astype(np.int64)


def _first_change(values):
    """Steps until values[:, s] first differs from values[:, 0]; a large number if never."""
    changed = values[:, 1:] != values[:, :1]
    return np.where(changed.any(1), changed.argmax(1) + 1, 1 << 30)


def labels_for(tokens, split, starts, context, state_steps, event_steps, windows, slots):
    """Client and AP probe labels for (window, slot) samples, -1 = missing."""
    names = [s['name'] for s in tokens.index['clientLabels']]
    ap_names = [s['name'] for s in tokens.index['apLabels']]
    token_s = tokens.token_s
    tag = lambda steps: f'{steps * token_s:g}s'
    origins = np.asarray(starts)[windows] + context - 1
    cl, al = split.client_labels, split.ap_labels
    reach = max(max(state_steps), max(event_steps))
    behaviour = _ahead(cl, origins, reach, slots, names.index('behaviour'))
    present = _ahead(cl, origins, max(event_steps), slots, names.index('present'))
    active = _ahead(cl, origins, max(state_steps), slots, names.index('active'))
    valid = behaviour[:, 0] >= 0
    out = {}
    for h in state_steps:
        out[f'behaviour@{tag(h)}'] = behaviour[:, h]
        out[f'active@{tag(h)}'] = active[:, h]
    switch = _first_change(np.where(behaviour < 0, -2, behaviour))
    leave = _first_change(np.minimum(present, 1))
    here = present[:, 0] == 1
    for h in event_steps:
        out[f'switch_within@{tag(h)}'] = np.where(valid, (switch <= h).astype(np.int64), -1)
        out[f'leaves_within@{tag(h)}'] = np.where(valid & here, (leave <= h).astype(np.int64), -1)
    bins = np.asarray(SWITCH_BINS_S) / token_s
    seen = switch <= max(event_steps)
    out['time_to_switch'] = np.where(valid & (seen | (max(event_steps) >= bins[-1])),
                                     np.searchsorted(bins, switch, side='right'), -1)
    out['demand@0s'] = np.asarray(cl[origins, slots, names.index('offered_dl_bytes')]).astype(np.int64)
    out['device'] = split.slot_device[split.run_of[origins], slots].astype(np.int64)
    ap_origins = np.asarray(starts) + context - 1
    ap = {}
    active_clients = _ahead(al, ap_origins, max(state_steps), column=ap_names.index('active_clients'))
    for h in state_steps:
        ap[f'active_clients@{tag(h)}'] = active_clients[:, h]
    neighbors = _ahead(al, ap_origins, max(event_steps), column=ap_names.index('neighbors_on'))
    ap['neighbors_on@0s'] = neighbors[:, 0]
    change = _first_change(neighbors)
    for h in event_steps:
        ap[f'neighbor_change_within@{tag(h)}'] = (change <= h).astype(np.int64)
    ap['waveform_on@0s'] = np.asarray(al[ap_origins, ap_names.index('waveform_on')]).astype(np.int64)
    return out, ap


def one_hot(ids, classes):
    """(N, F) bucket IDs -> (N, sum(classes + 1)) one-hot, the last column of each = missing."""
    blocks = []
    for j, c in enumerate(classes):
        x = np.where(ids[:, j] == MISSING, c, np.minimum(ids[:, j], c)).astype(np.int64)
        block = np.zeros((len(ids), c + 1), np.float32)
        block[np.arange(len(ids)), x] = 1
        blocks.append(block)
    return np.concatenate(blocks, 1) if blocks else np.zeros((len(ids), 0), np.float32)


def raw_features(tokens, raw, context, windows, slots, with_context):
    schema = tokens.schema('full', 'primary')
    cols = [f.column for f in schema.client_inputs]
    classes = [f.classes for f in schema.client_inputs]
    acols = [f.column for f in schema.ap_inputs]
    aclasses = [f.classes for f in schema.ap_inputs]
    t = context - 1
    own = raw['client_buckets'][windows, :context, slots][..., cols]   # (N, L, F)
    ap = raw['ap_buckets'][windows, :context][..., acols]
    parts = [one_hot(own[:, t], classes), one_hot(ap[:, t], aclasses)]
    if with_context:
        for block in (own, ap):
            valid = block != MISSING
            mean = np.divide(np.where(valid, block, 0).sum(1), valid.sum(1), out=np.zeros(block.shape[::2], float),
                             where=valid.sum(1) > 0)
            parts += [mean.astype(np.float32), (1 - valid.mean(1)).astype(np.float32)]
    return np.concatenate(parts, 1)


def raw_ap_features(tokens, raw, context, with_context):
    """AP-level raw control, one row per window: one-hot AP input buckets at t (and their
    context mean and missing share), plus, per client input feature, the mean bucket over
    the slots that exist at t and the number of existing and associated clients."""
    schema = tokens.schema('full', 'primary')
    cols = [f.column for f in schema.client_inputs]
    acols = [f.column for f in schema.ap_inputs]
    aclasses = [f.classes for f in schema.ap_inputs]
    t = context - 1
    ap = raw['ap_buckets'][:, :context][..., acols]                      # (W, L, Fa)
    parts = [one_hot(ap[:, t], aclasses)]
    if with_context:
        valid = ap != MISSING
        mean = np.divide(np.where(valid, ap, 0).sum(1), valid.sum(1), out=np.zeros(ap.shape[::2], float),
                         where=valid.sum(1) > 0)
        parts += [mean.astype(np.float32), (1 - valid.mean(1)).astype(np.float32)]
    exists = raw['device'] >= 0                                           # (W, C)
    own = raw['client_buckets'][:, t][..., cols]                         # (W, C, Fc)
    valid = (own != MISSING) & exists[..., None]
    mean = np.divide(np.where(valid, own, 0).sum(1), valid.sum(1), out=np.zeros(own.shape[::2], float),
                     where=valid.sum(1) > 0)
    associated = exists & (raw['client_values'][:, t, :, schema.associated] > 0)
    parts += [mean.astype(np.float32), exists.sum(1, keepdims=True).astype(np.float32),
              associated.sum(1, keepdims=True).astype(np.float32)]
    return np.concatenate(parts, 1)


def embeddings(model, schema, tokens, split, starts, context, device, batch=256):
    """Per-sample probe inputs, sample (window, slot) indices and AP-level vectors."""
    feats, ap_feats, index, groups = [], [], [], []
    with torch.inference_mode():
        for i in range(0, len(starts), batch):
            raw = split.window(starts[i:i + batch], context)
            v = view(raw, schema, context)
            to = lambda x, dt=torch.long: torch.from_numpy(np.ascontiguousarray(x)).to(device=device, dtype=dt)
            tensors = dict(client=to(v['client']), ap=to(v['ap']), device=to(v['device']),
                           exists=to(v['exists'], torch.bool))
            if tensors['client'].shape[0] == 0:
                continue
            z = {k: x.float().cpu().numpy() for k, x in model.embed(tensors).items()}
            if schema.joint:
                w, k = np.nonzero(v['eligible'])
                if 'clients' in z:
                    feats.append(np.concatenate([z['clients'][w, k], z['global_'][w]], 1))
                else:
                    feats.append(z['global_'][w])
                groups.append(k if 'clients' not in z else np.zeros_like(k))
                ap_feats.append(z['global_'])
            else:
                w, k = v['sample'][:, 0], v['sample'][:, 1]
                feats.append(z['global_'])
                groups.append(np.zeros_like(k))
            index.append(np.stack([w + i, k], 1))
    return (np.concatenate(feats), np.concatenate(index), np.concatenate(groups),
            np.concatenate(ap_feats) if ap_feats else None)


class Probe:
    """Multinomial logistic regression, standardized inputs, L2 chosen on a holdout."""

    def __init__(self, classes, device):
        self.classes, self.device = classes, device

    def fit(self, x, y, rng):
        keep = y >= 0
        x, y = x[keep], y[keep]
        counts = np.bincount(y, minlength=self.classes) if len(y) else np.zeros(self.classes, np.int64)
        self.majority = int(counts.argmax())
        self.prior = counts / max(1, counts.sum())
        self.mean, self.std = x.mean(0), x.std(0) + 1e-6
        if (counts > 0).sum() < 2:
            self.weights = None
            return self
        # Balanced class weights: every present class carries the same total weight.
        present = counts > 0
        self.class_weight = np.where(present, counts.sum() / (present.sum() * np.maximum(counts, 1)), 0.0)
        order = rng.permutation(len(y))
        cut = max(1, len(y) // 5)
        hold, fit = order[:cut], order[cut:]
        best = None
        for penalty in PENALTIES:
            layer = self._train(x[fit], y[fit], penalty)
            guess = self._probs(layer, x[hold]).argmax(-1)
            seen = [c for c in np.unique(y[hold])]
            balanced = np.mean([(guess[y[hold] == c] == c).mean() for c in seen])
            if best is None or balanced > best[0]:
                best = (balanced, penalty)
        self.penalty = best[1]
        self.weights = self._train(x, y, self.penalty)
        return self

    def _train(self, x, y, penalty):
        xt = torch.from_numpy((x - self.mean) / self.std).float().to(self.device)
        yt = torch.from_numpy(y).long().to(self.device)
        weight = torch.from_numpy(self.class_weight).float().to(self.device)
        layer = nn.Linear(x.shape[1], self.classes).to(self.device)
        optimizer = torch.optim.LBFGS(layer.parameters(), max_iter=200, line_search_fn='strong_wolfe')

        def closure():
            optimizer.zero_grad()
            loss = (nn.functional.cross_entropy(layer(xt), yt, weight=weight)
                    + penalty * layer.weight.square().sum())
            loss.backward()
            return loss
        optimizer.step(closure)
        return layer

    def _probs(self, layer, x):
        with torch.no_grad():
            xt = torch.from_numpy((x - self.mean) / self.std).float().to(self.device)
            return layer(xt).softmax(-1).cpu().numpy()

    def probs(self, x):
        """Class probabilities (N, classes); the train prior when the probe could not be fitted."""
        if self.weights is None:
            return np.repeat(self.prior[None, :], len(x), axis=0)
        return self._probs(self.weights, x)


def auroc(score, positive):
    """Area under the ROC curve (Mann-Whitney U with tie correction); None without both classes."""
    n_pos, n_neg = positive.sum(), (~positive).sum()
    if not n_pos or not n_neg:
        return None
    order = np.argsort(score, kind='mergesort')
    ranks = np.empty(len(score))
    sorted_scores = score[order]
    # Average ranks over ties.
    _, first, counts = np.unique(sorted_scores, return_index=True, return_counts=True)
    avg = first + (counts - 1) / 2 + 1
    ranks[order] = np.repeat(avg, counts)
    return float((ranks[positive].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def score(truth, probs, classes, majority):
    keep = truth >= 0
    truth, probs = truth[keep], probs[keep]
    if not len(truth):
        return None
    guess = probs.argmax(-1)
    conf = np.zeros((classes, classes), np.int64)
    np.add.at(conf, (truth, np.clip(guess, 0, classes - 1)), 1)
    tp = np.diag(conf).astype(float)
    support, predicted = conf.sum(1), conf.sum(0)
    present = support > 0
    f1 = np.divide(2 * tp, support + predicted, out=np.zeros(classes), where=support + predicted > 0)
    recall = np.divide(tp, support, out=np.zeros(classes), where=support > 0)
    aucs = [auroc(probs[:, c], truth == c) for c in range(classes) if present[c]]
    aucs = [a for a in aucs if a is not None]
    result = dict(samples=int(len(truth)), accuracy=float(tp.sum() / len(truth)),
                  balancedAccuracy=float(recall[present].mean()), macroF1=float(f1[present].mean()),
                  majorityAccuracy=float((truth == majority).mean()),
                  auroc=float(np.mean(aucs)) if aucs else None)
    if classes == 2:
        result['positiveF1'] = float(f1[1])
        result['positiveRate'] = float((truth == 1).mean())
    return result


def probe_set(name, fit_x, fit_labels, fit_groups, eval_sets, classes_of, device, rng, rows, model_name):
    """Fit one probe per label (per group for flat models) and score every eval split."""
    for label, y in fit_labels.items():
        classes = classes_of(label)
        probes = {}
        for g in np.unique(fit_groups):
            mask = fit_groups == g
            probes[g] = Probe(classes, device).fit(fit_x[mask], y[mask], rng)
        counts = np.bincount(y[y >= 0], minlength=classes) if (y >= 0).any() else np.zeros(classes)
        majority = int(np.argmax(counts))
        prior = counts / max(1, counts.sum())
        for split, (x, labels, groups) in eval_sets.items():
            probs = np.empty((len(x), classes), np.float64)
            for g in np.unique(groups):
                mask = groups == g
                probe = probes.get(g)
                probs[mask] = probe.probs(x[mask]) if probe is not None else prior
            result = score(labels[label], probs, classes, majority)
            if result:
                rows.append(dict(model=model_name, features=name, split=split, label=label, **result))
                auc = f"{result['auroc']:.3f}" if result['auroc'] is not None else 'n/a'
                print(f'{model_name:>28} {name:>12} {split:>26} {label:>26} '
                      f"macroF1 {result['macroF1']:.3f} balanced {result['balancedAccuracy']:.3f} "
                      f"AUROC {auc}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--tokens', type=Path, required=True)
    p.add_argument('--model', type=Path, help='train_home_unum.py output directory (best.pt)')
    p.add_argument('--raw-only', action='store_true', help='only the raw-feature and majority controls')
    p.add_argument('--context', type=int, help='context for --raw-only (default: the model context)')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--horizons', type=float, nargs='+', default=[0, 5, 30],
                   help='seconds after the last context token for state labels (0 = current state)')
    p.add_argument('--event-seconds', type=float, nargs='+', default=[10, 30, 60],
                   help='windows for the event labels (switch_within, leaves_within, neighbor_change_within)')
    p.add_argument('--horizon', type=int, default=10,
                   help='--raw-only: forecast horizon that fixes the window cut (context + horizon)')
    p.add_argument('--fit-windows', type=int, default=20000)
    p.add_argument('--eval-windows', type=int, default=10000)
    p.add_argument('--no-random-init', action='store_true')
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--device', default='cpu')
    p.add_argument('--threads', type=int, default=0)
    args = p.parse_args()
    if not args.model and not args.raw_only:
        p.error('give --model or --raw-only')
    if args.threads:
        torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    tokens = Tokens(args.tokens)
    device = torch.device(args.device)
    rng = np.random.default_rng(args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    steps = lambda seconds: int(round(seconds / tokens.token_s))
    state_steps = sorted({steps(h) for h in args.horizons} | {0})
    event_steps = sorted({max(1, steps(h)) for h in args.event_seconds})
    reach = max(max(state_steps), max(event_steps))

    models = {}
    if args.model:
        trained, schema, saved = load_model(args.model, tokens, device)
        context = saved['context']
        length = context + saved['horizon']
        # Label rows by study config (directory name without the -s<seed> suffix).
        label = args.model.resolve().name.rsplit('-s', 1)[0]
        models[label] = (trained, schema)
        if not args.no_random_init:
            models[f'{label}:random-init'] = load_model(
                args.model, tokens, device, untrained=True)[:2]
    else:
        context = args.context or 50
        length = context + args.horizon
    eval_splits = [s for s in tokens.split_names if s not in ('train', 'validation')]
    client_spec = {s['name']: s for s in tokens.index['clientLabels']}
    ap_spec = {s['name']: s for s in tokens.index['apLabels']}

    def classes_of(label):
        base = label.split('@')[0]
        if base == 'device':
            return len(tokens.index['devices'])
        if base in ('switch_within', 'leaves_within', 'neighbor_change_within'):
            return 2
        if base == 'time_to_switch':
            return len(SWITCH_BINS_S) + 1
        if base == 'demand':
            return client_spec['offered_dl_bytes']['classes']
        return (client_spec.get(base) or ap_spec[base])['classes']

    # Fixed sample windows per split, shared by every feature set.
    windows = {}
    for split in ['train'] + eval_splits:
        count = args.fit_windows if split == 'train' else args.eval_windows
        windows[split] = samples(tokens, split, context, length, reach, count, np.random.default_rng(args.seed))

    rows = []
    reference_schema = tokens.schema('full', 'primary')

    def collect(split, model=None, schema=None, with_context=False):
        sp, starts = windows[split]
        raw = sp.window(starts, context)
        if model is not None:
            x, index, groups, ap_x = embeddings(model, schema, tokens, sp, starts, context, device)
        else:
            v = view(raw, reference_schema, context)
            w, k = np.nonzero(v['eligible'])
            index = np.stack([w, k], 1)
            x = raw_features(tokens, raw, context, w, k, with_context)
            groups = np.zeros(len(w), np.int64)
            ap_x = raw_ap_features(tokens, raw, context, with_context)
        client_labels, ap_labels = labels_for(tokens, sp, starts, context, state_steps, event_steps,
                                              index[:, 0], index[:, 1])
        return x, client_labels, groups, ap_x, ap_labels

    feature_sets = [(name, m, s, False) for name, (m, s) in models.items()]
    feature_sets += [('raw-last', None, None, False), ('raw-context', None, None, True)] if args.raw_only else []
    for name, model, schema, with_context in feature_sets:
        model_name = name if model is not None else 'raw'
        set_name = 'embedding' if model is not None and not name.endswith('random-init') else (
            'random-init' if model is not None else name)
        fit_x, fit_labels, fit_groups, fit_ap, fit_ap_labels = collect('train', model, schema, with_context)
        evals, ap_evals = {}, {}
        for split in eval_splits:
            x, labels, groups, ap_x, ap_labels = collect(split, model, schema, with_context)
            evals[split] = (x, labels, groups)
            if ap_x is not None:
                ap_evals[split] = (ap_x, ap_labels, np.zeros(len(ap_x), np.int64))
        probe_set(set_name, fit_x, fit_labels, fit_groups, evals, classes_of, device, rng, rows,
                  model_name.replace(':random-init', ''))
        if fit_ap is not None:
            probe_set(set_name, fit_ap, fit_ap_labels, np.zeros(len(fit_ap), np.int64), ap_evals, classes_of,
                      device, rng, rows, model_name.replace(':random-init', ''))

    (args.output/'probes.json').write_text(json.dumps(dict(
        tokens=str(tokens.root), model=str(args.model) if args.model else None, context=context,
        stateSteps=state_steps, eventSteps=event_steps, tokenMs=tokens.index['tokenMs'], rows=rows),
        indent=2) + '\n')
    with (args.output/'probes.csv').open('w', newline='') as fh:
        if rows:
            writer = csv.DictWriter(fh, sorted({k for r in rows for k in r}))
            writer.writeheader()
            writer.writerows(rows)
    print('wrote', args.output/'probes.json')


if __name__ == '__main__':
    main()

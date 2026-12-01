#!/usr/bin/env python3
"""Train and score one forecaster of the home Wi-Fi UNUM study.

  python3 scripts/models/train_home_unum.py --tokens results/home-wifi/study/tokens-100ms \
      --output results/home-wifi/study/models/wifi-unum-full-s1 \
      --architecture wifi-unum --tier full --targets primary --seed 1

The training loop follows scripts/models/train_unum_buckets.py of the satellite study:
per-feature cross entropy plus a small ordinal penalty, AdamW, cosine schedule with
warm-up, early stopping on validation mean absolute bucket-index error, then a full
evaluation of the selected checkpoint. Differences: the input is the Wi-Fi token
format (client slots + AP-wide features), the visibility tier decides which columns a
model may read, and the evaluation adds what the proposal asks for:

  * bucket-index error and within-one-bucket accuracy (satellite primary metric);
  * MAE in each signal's own units and MASE = MAE / MAE of
    the raw last value, so MASE < 1 beats last-value;
  * precision/recall of throughput drops and delay spikes a controller would act on;
  * per-run scores, so results can be averaged over RNG replicates and broken down by
    the knob values of held-out conditions.

Per-client targets are scored for every client the AP lists as associated at the last
context token, identically for joint (whole AP) and focal (one client) models. Every
split other than train and validation is evaluated (test and heldout:*).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import queue
import random
import sys
import threading
import time
import warnings
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from home_data import MISSING, OUTCOME_TARGETS, TARGET_SETS, TIERS, Tokens, view  # noqa: E402
from wifi_unum import ARCHITECTURES, TRIALS, build  # noqa: E402

DROP = ('e2e_dl_bytes', 'drop')        # throughput drop: y(t+h) < 0.5 y(t), y(t) >= 1 Mbit/s
SPIKE = ('e2e_dl_delay_ms', 'spike')   # delay spike: y(t+h) > 2 y(t) and +20 ms


def atomic_json(path: Path, value) -> None:
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False, default=_clean) + '\n')
    temporary.replace(path)


def _clean(value):
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    raise TypeError(type(value))


def finite_or_none(x):
    return float(x) if x is not None and np.isfinite(x) else None


# --------------------------------------------------------------------------- batches

class Batcher:
    """Turn window starts of one split into model tensors and scoring arrays."""

    def __init__(self, tokens: Tokens, schema, context: int, horizon: int, medians: dict):
        self.tokens, self.schema = tokens, schema
        self.context, self.horizon = context, horizon
        self.length = context + horizon
        self.medians = medians
        names = {f.name for f in schema.client_inputs}
        ap_names = {f.name for f in schema.ap_inputs}
        # Delta targets start from the last observed bucket only if the tier can see it.
        self.client_visible = np.array([f.name in names for f in schema.client_targets], bool)
        self.ap_visible = np.array([f.name in ap_names for f in schema.ap_targets], bool)

    def __call__(self, split, starts, device):
        raw = split.window(starts, self.length)
        batch = view(raw, self.schema, self.context)
        s, c = self.schema, self.context
        tc = [f.column for f in s.client_targets]
        ta = [f.column for f in s.ap_targets]
        if s.joint:
            client_buckets, client_values = raw['client_buckets'][..., tc], raw['client_values'][..., tc]
            runs = raw['run']
        else:
            w, k = batch['sample'][:, 0], batch['sample'][:, 1]
            client_buckets = raw['client_buckets'][w, :, k][..., tc][:, :, None]
            client_values = raw['client_values'][w, :, k][..., tc][:, :, None]
            runs = raw['run'][w]
        # (B, L, C, T) -> (B, C, L, T)
        client_buckets = client_buckets.transpose(0, 2, 1, 3)
        client_values = client_values.transpose(0, 2, 1, 3)
        ap_buckets = raw['ap_buckets'][..., ta] if s.joint else np.zeros((len(runs), self.length, 0), np.uint8)
        ap_values = raw['ap_values'][..., ta] if s.joint else np.zeros((len(runs), self.length, 0), np.float32)

        med_c = np.asarray(self.medians['client'], dtype=np.int64)
        med_a = np.asarray(self.medians['ap'], dtype=np.int64)
        last_c = client_buckets[:, :, c - 1].astype(np.int64)
        last_c = np.where((last_c == MISSING) | ~self.client_visible, med_c, last_c)
        last_a = ap_buckets[:, c - 1].astype(np.int64)
        last_a = np.where((last_a == MISSING) | ~self.ap_visible, med_a, last_a)
        to = lambda x, dtype=torch.long: torch.from_numpy(np.ascontiguousarray(x)).to(device=device, dtype=dtype)
        tensors = dict(client=to(batch['client'][:, :c]), ap=to(batch['ap'][:, :c]),
                       device=to(batch['device']), exists=to(batch['exists'], torch.bool),
                       last_client=to(last_c), last_ap=to(last_a))
        targets = dict(
            client=client_buckets[:, :, c:], ap=ap_buckets[:, c:], eligible=batch['eligible'],
            exists=batch['exists'],
            client_values=client_values, ap_values=ap_values,
            client_context=client_buckets[:, :, :c], ap_context=ap_buckets[:, :c], run=runs)
        return tensors, targets

    def resident(self, rs: 'ResidentSplit', starts):
        """Training batch built by tensor indexing on ``rs.device`` (no numpy, no copies).

        Returns the model tensors of __call__ and the targets objective() reads, as tensors.
        """
        s, c, dev = self.schema, self.context, rs.device
        starts = torch.as_tensor(starts, device=dev)
        idx = starts[:, None] + torch.arange(self.length, device=dev)
        device_ids = rs.slot_device[rs.run_of[starts]]                        # (B, C)
        exists = device_ids >= 0
        eligible = exists & rs.associated[starts + c - 1]
        cb, ab = rs.client_buckets[idx], rs.ap_buckets[idx]                   # (B, L, C, F), (B, L, Fa)
        cin, ain = self._columns['cin'], self._columns['ain']
        tc, ta = self._columns['tc'], self._columns['ta']
        if s.joint:
            client_in, ap_in = cb[..., cin], ab[..., ain]
            dev_in, ex, el = torch.where(exists, device_ids, 0), exists, eligible
            client_t = cb[..., tc].permute(0, 2, 1, 3)                        # (B, C, L, T)
            ap_t = ab[..., ta]
        else:
            w, k = eligible.nonzero(as_tuple=True)
            one = cb[w, :, k]                                                 # (B', L, F)
            n = len(w)
            client_in = one[..., cin][:, :, None, :]
            ap_in = torch.zeros((n, self.length, 0), dtype=torch.uint8, device=dev)
            dev_in = device_ids[w, k][:, None]
            ex = el = torch.ones((n, 1), dtype=torch.bool, device=dev)
            client_t = one[..., tc][:, None]                                  # (B', 1, L, T)
            ap_t = torch.zeros((n, self.length, 0), dtype=torch.uint8, device=dev)
        last_c = client_t[:, :, c - 1].long()
        last_c = torch.where((last_c == MISSING) | ~rs.client_visible, rs.med_c, last_c)
        last_a = ap_t[:, c - 1].long()
        last_a = torch.where((last_a == MISSING) | ~rs.ap_visible, rs.med_a, last_a)
        tensors = dict(client=client_in[:, :c].long(), ap=ap_in[:, :c].long(), device=dev_in.long(),
                       exists=ex, last_client=last_c, last_ap=last_a)
        targets = dict(client=client_t[:, :, c:], ap=ap_t[:, c:], eligible=el, exists=ex)
        return tensors, targets

    @property
    def _columns(self):
        s = self.schema
        return dict(cin=[f.column for f in s.client_inputs], ain=[f.column for f in s.ap_inputs],
                    tc=[f.column for f in s.client_targets], ta=[f.column for f in s.ap_targets])


class ResidentSplit:
    """The token arrays a training step reads, copied once to ``device``.

    Only bucket ids (uint8) and the association flag: the float values are needed for scoring only, which stays on the memory-mapped split.
    The train split of the 498-run study is about 0.7 GB at 100 ms tokens.
    """

    def __init__(self, split, batcher: Batcher, device):
        t = lambda a: torch.from_numpy(np.array(a)).to(device)   # copy: memmaps are read-only
        self.device = device
        self.client_buckets = t(split.client_buckets)                                  # (N, C, Fc)
        self.ap_buckets = t(split.ap_buckets)                                          # (N, Fa)
        associated = np.empty(split.client_buckets.shape[:2], dtype=bool)
        step = 1 << 20
        for i in range(0, len(associated), step):                                      # bounded memory
            associated[i:i + step] = np.asarray(split.client_values[i:i + step, :, batcher.schema.associated]) > 0
        self.associated = t(associated)                                                # (N, C)
        self.slot_device = t(split.slot_device)
        self.run_of = t(split.run_of)
        self.client_visible = t(batcher.client_visible)
        self.ap_visible = t(batcher.ap_visible)
        self.med_c = t(np.asarray(batcher.medians['client'], dtype=np.int64))
        self.med_a = t(np.asarray(batcher.medians['ap'], dtype=np.int64))


def as_tensor(x, device):
    return x if torch.is_tensor(x) else torch.from_numpy(np.ascontiguousarray(x)).to(device)


def batches(batcher, split, starts, batch_size, device, depth=4):
    """batcher() over consecutive slices of ``starts``. On a GPU the batches are built ahead
    in a thread (memmap reads and numpy indexing), so the CPU work overlaps the GPU's."""
    chunks = [starts[i:i + batch_size] for i in range(0, len(starts), batch_size)]
    if device.type != 'cuda':
        for chunk in chunks:
            yield batcher(split, chunk, device)
        return
    ready, done = queue.Queue(depth), object()

    def work():
        try:
            for chunk in chunks:
                ready.put(batcher(split, chunk, device))
            ready.put(done)
        except BaseException as error:  # re-raised in the consumer
            ready.put(error)
    threading.Thread(target=work, daemon=True).start()
    while (item := ready.get()) is not done:
        if isinstance(item, BaseException):
            raise item
        yield item


def sample_starts(split, length, count, rng):
    """The split's windows (see home_data: one fixed cut per window length), optionally a
    seeded random subset of ``count``."""
    starts = split.windows(length)
    if count is not None and len(starts) > count:
        starts = np.sort(rng.choice(starts, count, replace=False))
    return starts


# --------------------------------------------------------------------------- objective

def objective(out, targets, schema, ordinal, device):
    terms = []
    eligible = as_tensor(targets['eligible'], device)
    for j, f in enumerate(schema.client_targets):
        truth = as_tensor(targets['client'][..., j], device).long()  # (B, C, H)
        valid = (truth != MISSING) & eligible[:, :, None]
        if valid.any():
            terms.append(_ce(out['client'][j][valid], truth[valid], f.classes, ordinal))
    for j, f in enumerate(schema.ap_targets):
        truth = as_tensor(targets['ap'][..., j], device).long()      # (B, H)
        valid = truth != MISSING
        if valid.any():
            terms.append(_ce(out['ap'][j][valid], truth[valid], f.classes, ordinal))
    return torch.stack(terms).mean() if terms else None


def _ce(logits, truth, classes, ordinal):
    loss = F.cross_entropy(logits, truth)
    if ordinal:
        index = torch.arange(classes, device=logits.device, dtype=torch.float32)
        expected = (logits.softmax(-1) * index).sum(-1)
        loss = loss + ordinal * F.mse_loss(expected, truth.float()) / max(1, classes - 1) ** 2
    return loss


# --------------------------------------------------------------------------- scoring

class Scorer:
    """Accumulate every metric of one split for model, persistence and context mean."""

    METHODS = ('model', 'persistence', 'context_mean')

    def __init__(self, tokens, schema, horizon, medians, median_values, quantiles=None):
        self.tokens, self.schema, self.horizon = tokens, schema, horizon
        self.features = list(schema.client_targets) + list(schema.ap_targets)
        self.scope = ['client'] * len(schema.client_targets) + ['ap'] * len(schema.ap_targets)
        # A target the tier cannot read as an input must not borrow its exact last value.
        inputs = {f.name for f in schema.client_inputs}, {f.name for f in schema.ap_inputs}
        self.visible = [f.name in inputs[sc == 'ap'] for f, sc in zip(self.features, self.scope)]
        n = len(self.features)
        z = lambda dtype=np.float64: np.zeros((n, horizon), dtype=dtype)
        self.count, self.ce = z(np.int64), z()
        self.abs = {m: z() for m in self.METHODS}
        self.within = {m: z(np.int64) for m in self.METHODS}
        self.unit_count = z(np.int64)
        self.unit_abs = {m: z() for m in self.METHODS}
        self.rep = [tokens.representative(f) for f in self.features]
        # Within-bucket value quantiles from train (classes, G); without them each bucket's
        # train median stands for the whole bucket.
        self.quantiles = quantiles or [r[:, None] for r in self.rep]
        self.unit_abs_bucket_median = z()     # the earlier decode, kept for comparison
        self.rps = z()                        # ranked probability score of the model
        self.medians = list(medians['client']) + list(medians['ap'])
        self.median_values = list(median_values['client']) + list(median_values['ap'])
        self.runs = {}   # run index -> per-feature [count, model_abs, persistence_abs, model_unit, pers_unit, unit_n, model_rps]
        self.change = {kind: {m: np.zeros((horizon, 3), np.int64) for m in self.METHODS}
                       for _, kind in (DROP, SPIKE)}

    def add(self, out, targets):
        s, h = self.schema, self.horizon
        eligible = targets['eligible']
        for j, f in enumerate(self.features):
            client = self.scope[j] == 'client'
            k = j if client else j - len(s.client_targets)
            logits = out['client' if client else 'ap'][k].float()
            truth = (targets['client'][..., k] if client else targets['ap'][..., k]).astype(np.int64)
            context = targets['client_context'][..., k] if client else targets['ap_context'][..., k]
            values = targets['client_values'][..., k] if client else targets['ap_values'][..., k]
            context_values, future_values = values[..., :-h], values[..., -h:]
            mask = truth != MISSING
            if client:
                mask &= eligible[:, :, None]
            probs = logits.softmax(-1)
            cdf = probs.cumsum(-1)
            argmax = probs.argmax(-1).cpu().numpy()
            median_t = (cdf < .5).sum(-1).clamp_max(f.classes - 1)
            median = median_t.cpu().numpy()
            # Where the median falls inside its bucket: (0.5 - mass below) / mass of the bucket.
            p_med = probs.gather(-1, median_t[..., None])[..., 0]
            below = cdf.gather(-1, median_t[..., None])[..., 0] - p_med
            within = ((.5 - below) / p_med.clamp_min(1e-9)).clamp(0, 1).cpu().numpy()
            # Ranked probability score over buckets: sum_k (F(k) - 1[truth <= k])^2.
            truth_t = torch.from_numpy(np.where(truth == MISSING, 0, truth)).to(cdf.device)
            step = (torch.arange(f.classes, device=cdf.device) >= truth_t[..., None]).float()
            rps = (cdf.float() - step).square().sum(-1).cpu().numpy()
            nll = F.cross_entropy(logits.reshape(-1, f.classes),
                                  torch.from_numpy(np.where(mask, truth, 0).reshape(-1)).to(logits.device),
                                  reduction='none').reshape(truth.shape).cpu().numpy()
            last, mean = _context_baselines(context, self.medians[j])
            points = dict(model=argmax, persistence=np.broadcast_to(last[..., None], truth.shape),
                          context_mean=np.broadcast_to(mean[..., None], truth.shape))
            steps = tuple(range(truth.ndim - 1))
            self.count[j] += mask.sum(axis=steps)
            self.ce[j] += np.where(mask, nll, 0).sum(axis=steps)
            self.rps[j] += np.where(mask, rps, 0).sum(axis=steps)
            for m, p in points.items():
                err = np.abs(p - truth)
                self.abs[m][j] += np.where(mask, err, 0).sum(axis=steps)
                self.within[m][j] += (mask & (err <= 1)).sum(axis=steps)
            # Units. The model's point forecast is the median of its predictive distribution:
            # when that median stays in the last observed bucket, the precise last value (the
            # model predicts no change); otherwise the train value quantile at the median's
            # position inside its bucket. Persistence uses the raw last observed value, context
            # mean the raw mean.
            unit_mask = mask & np.isfinite(future_values)
            raw_last = _last_finite(context_values, self.median_values[j])
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)  # contexts with no observed value
                raw_mean = np.nanmean(context_values, axis=-1)
            raw_mean = np.where(np.isfinite(raw_mean), raw_mean, self.median_values[j])
            table = self.quantiles[j]
            pos = within * (table.shape[1] - 1)
            lo = np.floor(pos).astype(np.int64)
            hi = np.minimum(lo + 1, table.shape[1] - 1)
            interpolated = table[median, lo] + (table[median, hi] - table[median, lo]) * (pos - lo)
            last_finite = np.isfinite(context_values).any(axis=-1)
            stay = (median == last[..., None]) & last_finite[..., None] & self.visible[j]
            decoded = np.where(stay, raw_last[..., None], interpolated)
            self.unit_abs_bucket_median[j] += np.where(
                unit_mask, np.abs(self.rep[j][median] - np.where(unit_mask, future_values, 0)), 0).sum(axis=steps)
            unit_points = dict(model=decoded,
                               persistence=np.broadcast_to(raw_last[..., None], truth.shape),
                               context_mean=np.broadcast_to(raw_mean[..., None], truth.shape))
            truth_values = np.where(unit_mask, future_values, 0)
            self.unit_count[j] += unit_mask.sum(axis=steps)
            unit_err = {}
            for m, p in unit_points.items():
                unit_err[m] = np.where(unit_mask, np.abs(p - truth_values), 0)
                self.unit_abs[m][j] += unit_err[m].sum(axis=steps)
            self._per_run(j, targets['run'], mask, unit_mask, np.abs(argmax - truth),
                          np.abs(points['persistence'] - truth), unit_err, rps)
            if client and f.name in (DROP[0], SPIKE[0]):
                kind = DROP[1] if f.name == DROP[0] else SPIKE[1]
                current = context_values[..., -1]
                if f.name == DROP[0]:
                    current = current * 8 / self.tokens.token_s / 1e6
                    scale = 8 / self.tokens.token_s / 1e6
                else:
                    scale = 1.0
                for m, p in unit_points.items():
                    self._change(kind, m, current, future_values * scale, p * scale, unit_mask)

    def _per_run(self, j, runs, mask, unit_mask, model_err, pers_err, unit_err, rps):
        per_sample = lambda x: x.reshape(x.shape[0], -1).sum(axis=1)
        rows = np.stack([per_sample(mask), per_sample(np.where(mask, model_err, 0)),
                         per_sample(np.where(mask, pers_err, 0)), per_sample(unit_err['model']),
                         per_sample(unit_err['persistence']), per_sample(unit_mask),
                         per_sample(np.where(mask, rps, 0))], 1)
        for run in np.unique(runs):
            acc = self.runs.setdefault(int(run), np.zeros((len(self.features), 7)))
            acc[j] += rows[runs == run].sum(axis=0)

    def _change(self, kind, method, current, actual, predicted, mask):
        current = np.broadcast_to(current[..., None], actual.shape)
        if kind == 'drop':
            base = current >= 1.0
            event, alarm = base & (actual < .5 * current), base & (predicted < .5 * current)
        else:
            event = (actual > 2 * current) & (actual - current > 20)
            alarm = (predicted > 2 * current) & (predicted - current > 20)
        valid = mask & np.isfinite(current)
        steps = tuple(range(actual.ndim - 1))
        table = self.change[kind][method]
        table[:, 0] += (valid & event & alarm).sum(axis=steps)
        table[:, 1] += (valid & alarm).sum(axis=steps)
        table[:, 2] += (valid & event).sum(axis=steps)

    # ---- summaries
    def summary(self):
        total = self.count.sum()
        result = dict(observedTargets=int(total), methods={})
        if not total:
            return result
        unit_total = self.unit_count.sum(axis=1)
        for m in self.METHODS:
            result['methods'][m] = dict(
                meanBucketIndexError=float(self.abs[m].sum() / total),
                withinOneBucket=float(self.within[m].sum() / total))
        result['methods']['model']['crossEntropy'] = float(self.ce.sum() / total)
        result['methods']['model']['rankedProbabilityScore'] = float(self.rps.sum() / total)
        for m in ('persistence', 'context_mean'):
            result['methods'][m]['rankedProbabilityScore'] = result['methods'][m]['meanBucketIndexError']
        # The same pooled scores over a subset of targets, so configs with different target
        # sets compare on common ground: 'client' (focal tiers have no AP targets) and
        # 'outcome' (the six per-client end-to-end outcomes every config predicts).
        result['subsets'] = {}
        for name, keep in (('client', [sc == 'client' for sc in self.scope]),
                           ('outcome', [f.name in OUTCOME_TARGETS for f in self.features])):
            keep = np.array(keep, bool)
            n = self.count[keep].sum()
            if not n:
                continue
            sub = {m: dict(meanBucketIndexError=float(self.abs[m][keep].sum() / n),
                           withinOneBucket=float(self.within[m][keep].sum() / n)) for m in self.METHODS}
            sub['model'].update(crossEntropy=float(self.ce[keep].sum() / n),
                                rankedProbabilityScore=float(self.rps[keep].sum() / n))
            result['subsets'][name] = dict(observedTargets=int(n), features=int(keep.sum()), methods=sub)
        mase, client_mase = [], []
        features = {}
        for j, f in enumerate(self.features):
            n, un = self.count[j].sum(), unit_total[j]
            row = dict(scope=self.scope[j], observed=int(n))
            for m in self.METHODS:
                row[f'{m}BucketIndexError'] = finite_or_none(self.abs[m][j].sum() / n) if n else None
                row[f'{m}MAE'] = finite_or_none(self.unit_abs[m][j].sum() / un) if un else None
            base = row['persistenceMAE']
            row['MASE'] = (row['modelMAE'] / base) if base and row['modelMAE'] is not None else None
            row['modelMAEBucketMedian'] = finite_or_none(self.unit_abs_bucket_median[j].sum() / un) if un else None
            row['MASEBucketMedian'] = (row['modelMAEBucketMedian'] / base
                                       if base and row['modelMAEBucketMedian'] is not None else None)
            # RPS of a point forecast is its bucket distance, so persistence's RPS is its bucket error.
            row['modelRPS'] = finite_or_none(self.rps[j].sum() / n) if n else None
            row['persistenceRPS'] = row['persistenceBucketIndexError']
            row['RPSS'] = (1 - row['modelRPS'] / row['persistenceRPS']
                           if row['modelRPS'] is not None and row['persistenceRPS'] else None)
            row['contextMeanMASE'] = (row['context_meanMAE'] / base) if base and row['context_meanMAE'] is not None else None
            if row['MASE'] is not None:
                mase.append(row['MASE'])
                if self.scope[j] == 'client':
                    client_mase.append(row['MASE'])
            features[f.name] = row
        result['features'] = features
        result['MASE'] = dict(median=float(np.median(mase)), mean=float(np.mean(mase)),
                              fractionBelowOne=float(np.mean(np.asarray(mase) < 1)),
                              features=len(mase)) if mase else None
        result['clientMASE'] = dict(median=float(np.median(client_mase)), mean=float(np.mean(client_mase)),
                                    fractionBelowOne=float(np.mean(np.asarray(client_mase) < 1)),
                                    features=len(client_mase)) if client_mase else None
        result['changeDetection'] = {
            kind: {m: _pr(t.sum(axis=0)) | dict(byHorizon=[_pr(row) for row in t])
                   for m, t in by_method.items()}
            for kind, by_method in self.change.items()}
        return result

    def write(self, out: Path, split: str, run_table):
        slug = split.replace(':', '-')
        with (out/f'feature-scores-{slug}.csv').open('w', newline='') as fh:
            w = csv.writer(fh)
            w.writerow(['feature', 'scope', 'horizon_step', 'observed',
                        *[f'{m}_bucket_index_error' for m in self.METHODS],
                        *[f'{m}_within_one' for m in self.METHODS],
                        *[f'{m}_mae' for m in self.METHODS], 'model_cross_entropy', 'model_rps'])
            for j, f in enumerate(self.features):
                for step in range(self.horizon):
                    n, un = self.count[j, step], self.unit_count[j, step]
                    w.writerow([f.name, self.scope[j], step + 1, int(n),
                                *[self.abs[m][j, step] / n if n else '' for m in self.METHODS],
                                *[self.within[m][j, step] / n if n else '' for m in self.METHODS],
                                *[self.unit_abs[m][j, step] / un if un else '' for m in self.METHODS],
                                self.ce[j, step] / n if n else '', self.rps[j, step] / n if n else ''])
        with (out/f'run-scores-{slug}.csv').open('w', newline='') as fh:
            w = csv.writer(fh)
            w.writerow(['run', 'profile', 'rng_run', 'feature', 'observed', 'model_bucket_index_error',
                        'persistence_bucket_index_error', 'model_mae', 'persistence_mae', 'unit_observed',
                        'model_rps'])
            for run, acc in sorted(self.runs.items()):
                meta = run_table[run]
                for j, f in enumerate(self.features):
                    n, mb, pb, mu, pu, un, rp = acc[j]
                    w.writerow([meta['id'], meta['profile'], meta['rngRun'], f.name, int(n),
                                mb / n if n else '', pb / n if n else '',
                                mu / un if un else '', pu / un if un else '', int(un),
                                rp / n if n else ''])


def _context_baselines(context, median):
    """Last observed and mean context bucket per sample (median bucket if none)."""
    valid = context != MISSING
    idx = np.where(valid, np.arange(context.shape[-1]), -1).max(axis=-1)
    last = np.take_along_axis(context, np.maximum(idx, 0)[..., None], -1)[..., 0].astype(np.int64)
    last = np.where(idx >= 0, last, median)
    count = valid.sum(axis=-1)
    mean = np.divide(np.where(valid, context, 0).sum(axis=-1), count,
                     out=np.full(count.shape, float(median)), where=count > 0)
    return last, np.rint(mean).astype(np.int64)


def _last_finite(values, fallback):
    finite = np.isfinite(values)
    idx = np.where(finite, np.arange(values.shape[-1]), -1).max(axis=-1)
    last = np.take_along_axis(values, np.maximum(idx, 0)[..., None], -1)[..., 0]
    return np.where(idx >= 0, last, fallback)


def _pr(row):
    hits, alarms, events = (int(x) for x in row)
    return dict(precision=hits / alarms if alarms else None, recall=hits / events if events else None,
                alarms=alarms, events=events)


def train_medians(tokens, schema, split, rng, pool, windows=20000):
    """Median bucket and median value of every target on train tokens (baseline fallbacks)."""
    idx = np.sort(rng.choice(pool, min(windows, len(pool)), replace=False))
    exists = split.slot_device[split.run_of[idx]] >= 0
    out = dict(client=[], ap=[]), dict(client=[], ap=[])
    for f in schema.client_targets:
        b = split.client_buckets[idx][..., f.column][exists]
        v = split.client_values[idx][..., f.column][exists]
        out[0]['client'].append(_median_bucket(b))
        out[1]['client'].append(float(np.nanmedian(v)) if np.isfinite(v).any() else 0.0)
    for f in schema.ap_targets:
        b = split.ap_buckets[idx][:, f.column]
        v = split.ap_values[idx][:, f.column]
        out[0]['ap'].append(_median_bucket(b))
        out[1]['ap'].append(float(np.nanmedian(v)) if np.isfinite(v).any() else 0.0)
    return out


def bucket_quantiles(schema, split, rng, tokens, pool, windows=50000, grid=21):
    """Per target, the train value quantiles inside every bucket: (classes, grid) arrays.

    A bucket with fewer than 5 train samples falls back to its train median (a flat row).
    """
    idx = np.sort(rng.choice(pool, min(windows, len(pool)), replace=False))
    exists = split.slot_device[split.run_of[idx]] >= 0
    q = np.linspace(0, 1, grid)
    cb, cv = np.asarray(split.client_buckets[idx]), np.asarray(split.client_values[idx])
    ab, av = np.asarray(split.ap_buckets[idx]), np.asarray(split.ap_values[idx])
    tables = []
    for f, scope in [(f, 'client') for f in schema.client_targets] + [(f, 'ap') for f in schema.ap_targets]:
        if scope == 'client':
            b, v = cb[..., f.column][exists], cv[..., f.column][exists]
        else:
            b, v = ab[:, f.column], av[:, f.column]
        rep = tokens.representative(f)
        table = np.repeat(rep[:, None], grid, axis=1)
        keep = (b != MISSING) & np.isfinite(v)
        b, v = b[keep].astype(np.int64), v[keep].astype(np.float64)
        for k in range(min(f.classes, len(rep))):
            inside = v[b == k]
            if len(inside) >= 5:
                table[k] = np.quantile(inside, q)
        tables.append(table)
    return tables


def _median_bucket(b):
    b = b[b != MISSING]
    return int(np.median(b)) if len(b) else 0


def permuter(schema, group, seed, device):
    """Permutation ablation of one input group of a trained model: the group's input columns
    (and the last-value anchor of targets that are inputs of the group) are shuffled across the
    samples of each batch, so the model keeps its weights but loses that group's information."""
    cin = [i for i, f in enumerate(schema.client_inputs) if f.group == group]
    ain = list(range(len(schema.ap_inputs))) if group == 'ap' else []
    names = {f.name for f in schema.client_inputs if f.group == group} | \
            ({f.name for f in schema.ap_inputs} if group == 'ap' else set())
    tc = [j for j, f in enumerate(schema.client_targets) if f.name in names]
    ta = [j for j, f in enumerate(schema.ap_targets) if f.name in names]
    if not (cin or ain or (group == 'device' and schema.device)):
        raise ValueError(f'input group {group} is not an input of this model')
    generator = torch.Generator(device=device).manual_seed(seed)

    def apply(tensors):
        perm = torch.randperm(tensors['client'].shape[0], generator=generator, device=device)
        for key, cols in (('client', cin), ('ap', ain), ('last_client', tc), ('last_ap', ta)):
            if cols:
                t = tensors[key]
                t[..., cols] = t[perm][..., cols]
        if group == 'device':
            tensors['device'] = tensors['device'][perm]
        return tensors
    return apply


def evaluate(model, tokens, split_name, batcher, schema, horizon, medians, values, args, device, rng,
             limit, quantiles=None, permute=None):
    split = tokens.split(split_name)
    scorer = Scorer(tokens, schema, horizon, medians, values, quantiles)
    starts = sample_starts(split, batcher.length, limit, rng)
    model.eval()
    with torch.inference_mode():
        for tensors, targets in batches(batcher, split, starts, args.batch_size, device):
            if tensors['client'].shape[0] == 0:
                continue
            if permute is not None:
                tensors = permute(tensors)
            scorer.add(model(tensors), targets)
    return scorer


def train(args):
    tokens = Tokens(args.tokens)
    out = args.output.resolve()
    if out.exists() and (out/'comparison.json').exists() and not args.resume:
        raise SystemExit(f'{out} already holds results; choose a new --output')
    out.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.threads:
        torch.set_num_threads(args.threads)
    device = torch.device('cuda' if args.device == 'auto' and torch.cuda.is_available()
                          else 'cpu' if args.device == 'auto' else args.device)
    if device.type == 'cuda':
        torch.backends.cuda.matmul.allow_tf32 = True   # TF32 matmuls/convolutions on A100/H100
        torch.backends.cudnn.allow_tf32 = True
    # bf16 autocast for the training forward pass and loss (CUDA only; evaluation stays fp32).
    amp = args.precision == 'bf16' and device.type == 'cuda'
    schema = tokens.schema(args.tier, args.targets, tuple(args.drop_groups))
    trial = TRIALS[args.trial or ('joint128' if args.architecture == 'wifi-unum' else 'w256')]
    if args.learning_rate:
        trial = replace(trial, learning_rate=args.learning_rate)
    rng = np.random.default_rng(args.seed)
    train_split = tokens.split('train')
    length = args.context + args.horizon
    if not len(train_split.windows(length)):
        raise SystemExit('no train window fits context + horizon')
    pool = np.unique(train_split.token_pool(length))     # train statistics only from train windows
    medians, median_values = train_medians(tokens, schema, train_split, rng, pool)
    quantiles = bucket_quantiles(schema, train_split, np.random.default_rng(args.seed), tokens, pool)
    batcher = Batcher(tokens, schema, args.context, args.horizon, medians)
    # On a GPU the train split's bucket ids live in GPU memory and batches are built there;
    # otherwise they come from the memory-mapped arrays (identical batches either way).
    resident = None
    if args.resident == 'on' or (args.resident == 'auto' and device.type == 'cuda'):
        resident = ResidentSplit(train_split, batcher, device)
    model = build(args.architecture, schema, args.context, args.horizon, trial, args.target == 'delta').to(device)
    parameters = sum(p.numel() for p in model.parameters())
    plan = dict(tokens=str(tokens.root), schema=schema.to_json(), trial=asdict(trial), parameters=parameters,
                medians=medians, medianValues=median_values,
                windows={n: int(len(tokens.split(n).windows(length))) for n in tokens.split_names},
                args={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()})
    atomic_json(out/'run-plan.json', plan)
    print(f'device {device}' + (f' ({torch.cuda.get_device_name(device)}, bf16={amp})' if device.type == 'cuda' else '')
          + f', resident train data={resident is not None}', flush=True)
    print(f'{args.architecture} tier={args.tier} targets={args.targets} params={parameters:,} '
          f'client inputs={len(schema.client_inputs)} ap inputs={len(schema.ap_inputs)}', flush=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=trial.learning_rate, weight_decay=.01)
    # An epoch is min(--train-windows-per-epoch, all train windows), so the cosine schedule
    # spans exactly the steps taken and every model ends at the same 2% learning rate.
    epoch_windows = min(args.train_windows_per_epoch, len(train_split.windows(length)))
    steps_per_epoch = max(1, math.ceil(epoch_windows / args.batch_size))
    total_steps = max(1, args.epochs * steps_per_epoch)

    def factor(step):
        if step < args.warmup_steps:
            return (step + 1) / args.warmup_steps
        progress = min(1., (step - args.warmup_steps) / max(1, total_steps - args.warmup_steps))
        return .02 + .98 * .5 * (1 + math.cos(math.pi * progress))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, factor)
    source = (args.evaluate_from or out).resolve()
    checkpoint, latest = source/'best.pt', source/'latest.pt'
    best, best_epoch, history, start_epoch = math.inf, 0, [], 1
    if args.evaluate_from:
        # Re-score a trained model (new metrics) without training; results go to --output.
        saved = torch.load(latest, map_location='cpu', weights_only=False)
        best, best_epoch, start_epoch = saved['best'], saved['bestEpoch'], args.epochs + 1
        print('evaluating', checkpoint, flush=True)
    elif args.resume and latest.exists():
        saved = torch.load(latest, map_location='cpu', weights_only=False)
        model.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        scheduler.load_state_dict(saved['scheduler'])
        best, best_epoch, history, start_epoch = saved['best'], saved['bestEpoch'], saved['history'], saved['epoch'] + 1
        print('resuming after epoch', saved['epoch'], flush=True)
    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        epoch_rng = np.random.default_rng(args.seed + epoch)
        # The fixed train windows, reshuffled every epoch.
        picks = epoch_rng.permutation(train_split.windows(length))[:args.train_windows_per_epoch]
        losses, began = [], time.monotonic()
        stream = ((batcher.resident(resident, picks[i:i + args.batch_size])
                   for i in range(0, len(picks), args.batch_size)) if resident is not None
                  else batches(batcher, train_split, picks, args.batch_size, device))
        for tensors, targets in stream:
            if tensors['client'].shape[0] == 0:
                continue
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                loss = objective(model(tensors), targets, schema, trial.ordinal_weight, device)
            if loss is None:
                continue
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            scheduler.step()
            losses.append(loss.detach())
        if not losses:
            raise SystemExit('no observed training targets')
        val = evaluate(model, tokens, 'validation', batcher, schema, args.horizon, medians, median_values,
                       args, device, np.random.default_rng(args.seed), args.validation_windows,
                       quantiles).summary()
        criterion = val['methods']['model']['meanBucketIndexError']
        history.append(dict(epoch=epoch, trainLoss=float(torch.stack(losses).float().mean()), seconds=time.monotonic() - began,
                            validationBucketIndexError=criterion,
                            validationPersistence=val['methods']['persistence']['meanBucketIndexError'],
                            validationMASE=(val.get('MASE') or {}).get('median'),
                            learningRate=optimizer.param_groups[0]['lr']))
        print(f"epoch {epoch} loss {history[-1]['trainLoss']:.4f} val bucket error {criterion:.4f} "
              f"(persistence {history[-1]['validationPersistence']:.4f}) "
              f"{history[-1]['seconds']:.0f}s", flush=True)
        if criterion < best - args.min_improvement:
            best, best_epoch = criterion, epoch
            torch.save(dict(state=model.state_dict(), architecture=args.architecture, trial=asdict(trial),
                            schema=schema.to_json(), tier=args.tier, targets=args.targets,
                            dropGroups=args.drop_groups, context=args.context, horizon=args.horizon,
                            delta=args.target == 'delta', epoch=epoch), checkpoint)
        torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                        scheduler=scheduler.state_dict(), epoch=epoch, best=best, bestEpoch=best_epoch,
                        history=history), latest)
        atomic_json(out/'history.json', history)
        if epoch - best_epoch >= args.patience:
            break

    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=False)['state'])
    if args.permute_groups:
        # Ablation on the trained weights: test error with each input group shuffled.
        rows = {}
        for group in ['none'] + args.permute_groups:
            permute = None if group == 'none' else permuter(schema, group, args.seed, device)
            scorer = evaluate(model, tokens, 'test', batcher, schema, args.horizon, medians, median_values,
                              args, device, np.random.default_rng(args.seed), args.test_windows, quantiles, permute)
            rows[group] = scorer.summary()
            m = rows[group]['methods']['model']['meanBucketIndexError']
            print(f'permuted {group}: test bucket error {m:.4f}', flush=True)
        atomic_json(out/'ablations.json', dict(
            model=str(source), tier=args.tier, context=args.context, horizon=args.horizon, seed=args.seed,
            method='permutation: one input group shuffled across the samples of each test batch', groups=rows))
        print('wrote', out/'ablations.json')
        return
    splits = [s for s in tokens.split_names if s not in ('train', 'validation')]
    if args.eval_splits:
        splits = [s for s in splits if s in args.eval_splits]
    results = {}
    for split in splits:
        scorer = evaluate(model, tokens, split, batcher, schema, args.horizon, medians, median_values,
                          args, device, np.random.default_rng(args.seed), args.test_windows, quantiles)
        results[split] = scorer.summary()
        scorer.write(out, split, tokens.split(split).runs)
        m = results[split].get('methods', {})
        if m:
            print(f"{split}: bucket error model {m['model']['meanBucketIndexError']:.4f} "
                  f"persistence {m['persistence']['meanBucketIndexError']:.4f} "
                  f"median MASE {(results[split].get('MASE') or {}).get('median')}", flush=True)
    atomic_json(out/'comparison.json', dict(
        architecture=args.architecture, tier=args.tier, targets=args.targets, dropGroups=args.drop_groups,
        context=args.context, horizon=args.horizon, tokenMs=tokens.index['tokenMs'], seed=args.seed,
        target=args.target, bestEpoch=best_epoch,
        bestValidationBucketIndexError=best, parameters=parameters, splits=results,
        definitions=dict(
            bucketIndexError='mean |argmax bucket - true bucket| over observed targets of eligible clients',
            MAE='median of the predicted distribution in the feature unit per token: the last observed value '
                'when the median stays in the last bucket, else the train value quantile at the median\'s '
                'position inside its bucket (modelMAEBucketMedian: the bucket\'s train median instead)',
            RPS='ranked probability score over buckets (persistence: its bucket error); RPSS = 1 - model/persistence',
            MASE='model MAE / MAE of the raw last observed value (per feature); < 1 beats last-value',
            changeDetection='drop: y(t+h) < 0.5 y(t) with y(t) >= 1 Mbit/s on e2e_dl_bytes; '
                            'spike: y(t+h) > 2 y(t) and +20 ms on e2e_dl_delay_ms',
            eligibility='client slots the AP lists as associated at the last context token')))
    print('wrote', out/'comparison.json')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--tokens', type=Path, required=True, help='tokenize_home.py output directory')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--architecture', choices=sorted(ARCHITECTURES), default='wifi-unum')
    p.add_argument('--tier', choices=sorted(TIERS), default='full')
    p.add_argument('--targets', choices=sorted(TARGET_SETS) + ['all'], default='primary')
    p.add_argument('--drop-groups', nargs='*', default=[],
                   help='ablation: input groups to remove (e2e, tcp, link, mac, ap, device)')
    p.add_argument('--context', type=int, default=50, help='history tokens')
    p.add_argument('--horizon', type=int, default=10, help='future tokens')
    p.add_argument('--trial', choices=sorted(TRIALS), help='default: joint128 for wifi-unum, w256 otherwise')
    p.add_argument('--target', choices=('delta', 'absolute'), default='delta')
    p.add_argument('--learning-rate', type=float, help='override the trial\'s peak learning rate')
    p.add_argument('--epochs', type=int, default=30)
    p.add_argument('--patience', type=int, default=6)
    p.add_argument('--min-improvement', type=float, default=.001)
    p.add_argument('--batch-size', type=int, default=128)
    p.add_argument('--train-windows-per-epoch', type=int, default=200000)
    p.add_argument('--validation-windows', type=int, default=20000)
    p.add_argument('--test-windows', type=int, default=None, help='default: every evaluation window')
    p.add_argument('--eval-splits', nargs='*', help='default: test and every heldout:* split')
    p.add_argument('--warmup-steps', type=int, default=500)
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--threads', type=int, default=0)
    p.add_argument('--device', choices=('auto', 'cpu', 'cuda', 'mps'), default='auto')
    p.add_argument('--precision', choices=('bf16', 'fp32'), default='bf16',
                   help='training autocast on CUDA (CPU and evaluation always run in fp32)')
    p.add_argument('--resident', choices=('auto', 'on', 'off'), default='auto',
                   help='keep the train split on the device and build batches there (auto: on CUDA)')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--permute-groups', nargs='*', default=[],
                   help='with --evaluate-from: write ablations.json, the test scores with each of these '
                        'input groups shuffled across samples (e2e, tcp, link, mac, aprtt, flow, ap, device)')
    p.add_argument('--evaluate-from', type=Path,
                   help='score the trained model in this directory (best.pt) without training; '
                        'results go to --output')
    args = p.parse_args()
    if min(args.context, args.horizon, args.epochs, args.patience, args.batch_size,
           args.train_windows_per_epoch, args.validation_windows) < 1:
        p.error('lengths, epochs and window counts must be positive')
    train(args)


if __name__ == '__main__':
    main()

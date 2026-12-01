#!/usr/bin/env python3
"""Tokenize a home-wifi dataset for UNUM-style forecasting and latent-pattern probes.

  python3 scripts/home-wifi/tokenize_home.py --dataset results/home-wifi/study/dataset \
      --out results/home-wifi/study/tokens-100ms --token-ms 100

Input is the output of build_dataset.py (index.json + runs/<id>.npz). One token is
--token-ms of simulated time (a multiple of the trace bin). Each token holds

  * one slot per client (C_max slots, the most clients of any run; unused slots are
    missing) with the AP-observable client columns (groups e2e, link, mac) plus the
    client's device type, and
  * the AP-wide columns (group ap).

This mirrors the satellite pipeline (scripts/dataset/bucketize_metrics.py): every
observed column gets UNUM quantile buckets (np.searchsorted, side='right'), with edges
fitted on a sample of every run. Nonnegative counters that are often exactly zero
(idle clients) reserve bucket 0 for zero and spread the remaining buckets over the
positive values, as the satellite TCP-loss features do. Edges are shared by all
client slots, so a feature means the same thing whichever slot a client occupies.

Ground-truth columns (group label) are never mixed into the inputs. They are written
to separate label arrays: per-client activity, presence, the derived behaviour state
(activity, or 'away' while absent), offered demand and hidden link loss, and the
AP-wide client, neighbour and interferer state. These are the latent user patterns.

Output (<out>/):
  token-index.json     schema, feature/label specs, token directory, run table
  boundaries.json      bucket edges per base feature and per bucketized label
  bucket-values.json   train median of each bucket, to map predictions back to units
  token-report.json    data-quality report: missing/zero/constant features, label
                       balance, activity and presence switches per client-hour,
                       within-run drift of AP busy time
  tokens/all/          every run in one stream, plain .npy files (memory-mappable; the
                       trainer splits it into train/validation/test windows):
     client_buckets uint8 (N, C_max, Fc)   255 = missing
     ap_buckets     uint8 (N, Fa)
     client_values  float32 (N, C_max, Fc) token values before bucketization
     ap_values      float32 (N, Fa)
     client_labels  int16 (N, C_max, Lc)  -1 = missing
     ap_labels      int16 (N, La)
     run_offsets    int64 (R+1,)  tokens of run r are [run_offsets[r], run_offsets[r+1])
     slot_device    int8  (R, C_max) device index, -1 = no client in that slot

Windows of any history length and horizon are cut by the trainer, never across runs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np

from home_dataset import (ACTIVITIES, AP_COLUMNS, AP_GROUPS, AUX_CLIENT_COLUMNS, CLIENT_COLUMNS,
                          CLIENT_GROUPS, DEVICES)

MISSING = 255
MAX_CLASSES = 250
INPUT_CLIENT_GROUPS = ('e2e', 'link', 'mac', 'aprtt', 'flow')
INPUT_AP_GROUPS = ('ap',)
# Sender-socket TCP state. The trace keeps it in the e2e group, but for downlink the
# sender is the Internet server, which the AP never sees, and most activities open exactly
# one connection (web/video/download/upload), so tcp_flows and the SRTT/cwnd resets reveal
# the hidden activity. What the AP does see of connections (its connection table) is the
# separate flow group. Tokens tag these columns 'tcp' so the trainer's
# visibility tiers use them only in the endpoint (original UNUM) view and the
# AP-only tier never sees them.
TCP_SENDER = ('tcp_flows', 'tcp_srtt_ms', 'tcp_cwnd_bytes', 'tcp_retx')

# How a trace column is combined when one token spans several bins.
SUM, LAST, MEAN, MIN, MAX = 'sum', 'last', 'mean', 'min', 'max'
CLIENT_AGG = {
    'present': LAST, 'sta_associated': LAST, 'activity': LAST, 'offered_dl_bytes': SUM,
    'offered_ul_bytes': SUM, 'local_loss_db': MEAN, 'distance_m': LAST,
    'e2e_dl_bytes': SUM, 'e2e_ul_bytes': SUM, 'e2e_dl_pkts': SUM, 'e2e_ul_pkts': SUM,
    'e2e_dl_lost': SUM, 'e2e_ul_lost': SUM, 'tcp_flows': MEAN, 'tcp_srtt_ms': MEAN,
    'tcp_cwnd_bytes': LAST, 'tcp_retx': SUM,
    'ul_ppdus': SUM, 'dl_ppdus': SUM, 'ul_mpdus': SUM, 'ul_retries': SUM, 'dl_mpdus': SUM,
    'dl_retries': SUM, 'dl_airtime_ms': SUM, 'ul_airtime_ms': SUM, 'dl_acked_bytes': SUM,
    'ul_rx_bytes': SUM, 'dl_failed_mpdus': SUM, 'dl_dropped_mpdus': SUM,
    'ap_queue_bytes': LAST, 'ap_queue_pkts': LAST, 'ap_associated': LAST, 'band': LAST,
    'ap_rtt_lan_ms': MIN, 'ap_rtt_wan_ms': MIN,
    'ap_tcp_conns': LAST, 'ap_udp_conns': LAST, 'ap_active_conns': MAX, 'ap_new_conns': SUM,
}
# Means weighted by the number of samples behind them (column -> weight column).
CLIENT_WEIGHTED = {
    'e2e_dl_delay_ms': 'e2e_dl_pkts', 'e2e_ul_delay_ms': 'e2e_ul_pkts',
    'ul_rssi_dbm': 'ul_ppdus', 'ul_snr_db': 'ul_ppdus',
    'ul_mcs': 'ul_mpdus', 'ul_phy_mbps': 'ul_mpdus', 'dl_mcs': 'dl_mpdus', 'dl_phy_mbps': 'dl_mpdus',
    'dl_mac_delay_ms': 'dl_acked_mpdus',  # falls back to dl_mpdus for traces without client_aux
}
AP_AGG = {
    'present_clients': LAST, 'active_clients': LAST, 'neighbors_on': LAST, 'waveform_on': LAST,
    'associated_clients': LAST, 'transmitting_clients': MEAN, 'idle_frac': MEAN,
    'cca_busy_frac': MEAN, 'rx_frac': MEAN, 'tx_frac': MEAN, 'obss_airtime_ms': SUM,
    'obss_ppdus': SUM, 'rx_failed_ppdus': SUM, 'bcast_airtime_ms': SUM,
    'qdisc_bytes': LAST, 'qdisc_pkts': LAST, 'qdisc_drops': SUM,
    'associated_clients_24': LAST, 'idle_frac_24': MEAN, 'cca_busy_frac_24': MEAN, 'rx_frac_24': MEAN,
    'tx_frac_24': MEAN,
}
assert set(CLIENT_AGG) | set(CLIENT_WEIGHTED) == set(CLIENT_COLUMNS)
assert set(AP_AGG) == set(AP_COLUMNS)

# Latent labels. 'class' labels are categorical; 'bucket' labels use quantile edges.
BEHAVIOURS = ACTIVITIES + ['away']
CLIENT_LABELS = {
    'activity': ('class', len(ACTIVITIES)),
    'behaviour': ('class', len(BEHAVIOURS)),   # activity while present, else 'away'
    'active': ('class', 2),                    # present and not idle
    'present': ('class', 2),
    'offered_dl_bytes': ('bucket', None),
    'offered_ul_bytes': ('bucket', None),
    'local_loss_db': ('bucket', None),
}
AP_LABELS = {
    'present_clients': ('count', None),
    'active_clients': ('count', None),
    'neighbors_on': ('count', None),
    'waveform_on': ('class', 2),
}


def slug(name: str) -> str:
    return re.sub(r'[^A-Za-z0-9]+', '-', name).strip('-').lower()


def atomic_json(path: Path, value) -> None:
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


# --------------------------------------------------------------------------- aggregation

def _group(array: np.ndarray, k: int) -> np.ndarray:
    """(T, ...) -> (T // k, k, ...), dropping an incomplete final token."""
    tokens = array.shape[0] // k
    return array[:tokens * k].reshape(tokens, k, *array.shape[1:])


def aggregate(values: np.ndarray, names: list[str], rules: dict, weighted: dict, k: int,
              aux: dict[str, np.ndarray] | None = None) -> np.ndarray:
    """Combine k consecutive bins into one token, column by column.

    ``values`` has the column axis last. Sums treat NaN as zero only when some bin in
    the token is finite; means ignore NaN; weighted means use the named count column
    (or ``aux``) and are NaN when no bin in the token has samples.
    """
    if k == 1:
        return values.astype(np.float32, copy=True)
    grouped = _group(values.astype(np.float64), k)
    out = np.full((grouped.shape[0], *values.shape[1:]), np.nan, dtype=np.float64)
    for j, name in enumerate(names):
        plane = grouped[..., j]
        finite = np.isfinite(plane)
        if name in weighted:
            source = weighted[name]
            if aux is not None and source in aux:
                weight = _group(aux[source].astype(np.float64), k)
            else:
                fallback = source if source in names else 'dl_mpdus'
                weight = grouped[..., names.index(fallback)]
            weight = np.where(finite & np.isfinite(weight) & (weight > 0), weight, 0.0)
            total = weight.sum(axis=1)
            out[..., j] = np.divide((np.where(finite, plane, 0) * weight).sum(axis=1), total,
                                    out=np.full(total.shape, np.nan), where=total > 0)
            continue
        rule = rules[name]
        any_finite = finite.any(axis=1)
        if rule == SUM:
            out[..., j] = np.where(any_finite, np.where(finite, plane, 0).sum(axis=1), np.nan)
        elif rule == MIN:
            out[..., j] = np.where(any_finite, np.where(finite, plane, np.inf).min(axis=1), np.nan)
        elif rule == MAX:
            out[..., j] = np.where(any_finite, np.where(finite, plane, -np.inf).max(axis=1), np.nan)
        elif rule == MEAN:
            count = finite.sum(axis=1)
            out[..., j] = np.divide(np.where(finite, plane, 0).sum(axis=1), count,
                                    out=np.full(count.shape, np.nan), where=count > 0)
        else:
            out[..., j] = plane[:, -1]
    return out.astype(np.float32)


def load_tokens(path: Path, k: int):
    """One run as tokens: client (N, C, F), ap (N, Fa), device (C,)."""
    with np.load(path, allow_pickle=False) as saved:
        client = saved['client']
        ap = saved['ap']
        device = saved['device'].astype(np.int64)
        aux = ({name: saved['client_aux'][..., i] for i, name in enumerate(AUX_CLIENT_COLUMNS)}
               if 'client_aux' in saved.files else None)
    if client.shape[1:] != (len(device), len(CLIENT_COLUMNS)) or ap.shape[1] != len(AP_COLUMNS):
        raise ValueError(f'{path}: archive does not match the home_dataset schema')
    return (aggregate(client, CLIENT_COLUMNS, CLIENT_AGG, CLIENT_WEIGHTED, k, aux),
            aggregate(ap, AP_COLUMNS, AP_AGG, {}, k), device)


def derive_client_labels(client: np.ndarray) -> dict[str, np.ndarray]:
    """Raw label values per client token (float; NaN = missing)."""
    col = lambda name: client[..., CLIENT_COLUMNS.index(name)]
    present = col('present') > 0
    activity = col('activity')
    behaviour = np.where(present, activity, len(BEHAVIOURS) - 1)
    return dict(activity=activity, behaviour=behaviour.astype(np.float32),
                active=(present & (activity > 0)).astype(np.float32),
                present=present.astype(np.float32), offered_dl_bytes=col('offered_dl_bytes'),
                offered_ul_bytes=col('offered_ul_bytes'), local_loss_db=col('local_loss_db'))


# --------------------------------------------------------------------------- buckets

def quantile_edges(values: np.ndarray, buckets: int) -> list[float]:
    """UNUM get_quantile_boundaries: interior percentiles, unique and sorted."""
    if values.size == 0 or buckets < 2:
        return []
    return sorted({float(x) for x in np.percentile(values, np.linspace(0, 100, buckets + 1)[1:-1])})


def fit_edges(values: np.ndarray, buckets: int, zero_fraction: float) -> tuple[list[float], bool]:
    """Edges for one feature, and whether bucket 0 is reserved for exact zero."""
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return [], False
    if finite.min() >= 0 and np.mean(finite == 0) >= zero_fraction:
        positive = finite[finite > 0]
        edges = quantile_edges(positive, buckets - 1)
        if positive.size:
            lo, hi = positive.min(), positive.max()
            edges = [edge for edge in edges if lo < edge < hi]
        return [float(np.nextafter(0.0, 1.0)), *edges], True
    return quantile_edges(finite, buckets), False


def bucketize(values: np.ndarray, edges: list[float]) -> np.ndarray:
    out = np.full(values.shape, MISSING, dtype=np.uint8)
    finite = np.isfinite(values)
    out[finite] = np.searchsorted(np.asarray(edges, dtype=np.float64), values[finite],
                                  side='right').astype(np.uint8) if edges else 0
    return out


def bucket_values(values: np.ndarray, edges: list[float]) -> list[float]:
    """Train median of every bucket (midpoint of its edges if it has no samples)."""
    finite = values[np.isfinite(values)]
    ids = np.searchsorted(np.asarray(edges), finite, side='right') if edges else np.zeros(len(finite), int)
    out = []
    for b in range(len(edges) + 1):
        inside = finite[ids == b]
        if inside.size:
            out.append(float(np.median(inside)))
        elif not edges:
            out.append(0.0)
        else:
            lo = edges[b - 1] if b > 0 else edges[0]
            hi = edges[b] if b < len(edges) else edges[-1]
            out.append(float((lo + hi) / 2))
    return out


# --------------------------------------------------------------------------- main passes

def input_features():
    client = [name for group in INPUT_CLIENT_GROUPS for name in CLIENT_GROUPS[group]]
    ap = [name for group in INPUT_AP_GROUPS for name in AP_GROUPS[group]]
    return client, ap


def fit(dataset: Path, index: dict, train_runs: list[dict], k: int, buckets: int,
        zero_fraction: float, per_run: int, seed: int):
    """Edges and bucket representatives from (a sample of) every run. Splits are cut later by window
    (home_data.py), so the edges also see test windows; they are unsupervised quantiles. Training
    statistics (medians, within-bucket quantiles) come from train windows only."""
    client_names, ap_names = input_features()
    rng = np.random.default_rng(seed)
    pools: dict[str, list[np.ndarray]] = {}

    def add(name, values):
        values = values[np.isfinite(values)].ravel()
        if values.size > per_run:
            values = rng.choice(values, per_run, replace=False)
        pools.setdefault(name, []).append(values.astype(np.float64))

    for run in train_runs:
        client, ap, _ = load_tokens(dataset/run['path'], k)
        for name in client_names:
            add(name, client[..., CLIENT_COLUMNS.index(name)])
        for name in ap_names:
            add(name, ap[:, AP_COLUMNS.index(name)])
        labels = derive_client_labels(client)
        for name, (kind, _) in CLIENT_LABELS.items():
            if kind == 'bucket':
                add('label:' + name, labels[name])
    edges, zero, values, observed = {}, {}, {}, {}
    for name, parts in pools.items():
        pooled = np.concatenate(parts) if parts else np.empty(0)
        edges[name], zero[name] = fit_edges(pooled, buckets, zero_fraction)
        # Buckets actually used on train; 1 means the feature never varies there.
        observed[name] = int(len(np.unique(bucketize(pooled, edges[name])))) if pooled.size else 0
        values[name] = bucket_values(pooled, edges[name])
        if len(edges[name]) + 1 > MAX_CLASSES:
            raise ValueError(f'{name}: too many buckets for uint8 storage')
    return edges, zero, values, observed


def label_classes(index: dict, edges: dict, slots: int, max_neighbors: int) -> tuple[dict, dict]:
    client = {}
    for name, (kind, classes) in CLIENT_LABELS.items():
        client[name] = dict(kind=kind, classes=classes if kind == 'class' else len(edges['label:' + name]) + 1)
    client['activity']['names'] = ACTIVITIES
    client['behaviour']['names'] = BEHAVIOURS
    ap = {}
    for name, (kind, classes) in AP_LABELS.items():
        if kind == 'count':
            classes = (max_neighbors if name == 'neighbors_on' else slots) + 1
        ap[name] = dict(kind=kind, classes=classes)
    return client, ap


def encode_labels(client: np.ndarray, ap: np.ndarray, slots: int, edges: dict,
                  client_spec: dict, ap_spec: dict) -> tuple[np.ndarray, np.ndarray]:
    raw = derive_client_labels(client)
    tokens, clients = client.shape[:2]
    out = np.full((tokens, slots, len(client_spec)), -1, dtype=np.int16)
    for j, (name, spec) in enumerate(client_spec.items()):
        values = raw[name]
        if spec['kind'] == 'bucket':
            ids = bucketize(values, edges['label:' + name]).astype(np.int16)
            ids[ids == MISSING] = -1
        else:
            ids = np.where(np.isfinite(values), values, -1).astype(np.int16)
            ids[(ids >= spec['classes'])] = -1
        out[:, :clients, j] = ids
    ap_out = np.full((tokens, len(ap_spec)), -1, dtype=np.int16)
    for j, (name, spec) in enumerate(ap_spec.items()):
        values = ap[:, AP_COLUMNS.index(name)]
        ids = np.where(np.isfinite(values), np.rint(values), -1).astype(np.int16)
        ids = np.minimum(ids, spec['classes'] - 1)  # counts above the largest class share it
        ap_out[:, j] = ids
    return out, ap_out


def tokenize(args):
    dataset = args.dataset.resolve()
    out = args.out.resolve()
    if out == dataset or dataset in out.parents and out.name == 'runs':
        raise SystemExit('choose an output directory outside the run archives')
    index = json.loads((dataset/'index.json').read_text())
    if index.get('format') != 'home-wifi-npz-v1':
        raise SystemExit('expected a build_dataset.py index (format home-wifi-npz-v1)')
    if index['clientColumns'] != CLIENT_COLUMNS or index['apColumns'] != AP_COLUMNS:
        raise SystemExit('dataset column order differs from home_dataset.py; rebuild the dataset')
    bin_ms = round(index['intervalS'] * 1000)
    if args.token_ms % bin_ms:
        raise SystemExit(f'--token-ms must be a multiple of the {bin_ms} ms trace bin')
    k = args.token_ms // bin_ms
    # Every run goes into one token stream; the trainer splits it by window (home_data.py).
    runs = sorted(index['runs'], key=lambda r: r['id'])
    if args.profile_fraction < 1:
        # A fixed share of household profiles (all their replicates): the same households for
        # every token length, so token sets built this way are comparable.
        share = lambda profile: int(hashlib.sha256(profile.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
        runs = [r for r in runs if share(r['profile']) < args.profile_fraction]
    if not runs:
        raise SystemExit('no runs to tokenize')
    slots = args.slots or max(r['clients'] for r in runs)
    if max(r['clients'] for r in runs) > slots:
        raise SystemExit(f'--slots {slots} is smaller than the largest run')

    # Bucket edges are unsupervised marginals fitted on a sample of every run (the windows that
    # will form the train split are cut later, per context + horizon).
    edges, zero, values, observed = fit(dataset, index, runs, k, args.buckets, args.zero_fraction,
                              args.fit_samples_per_run, args.seed)
    client_names, ap_names = input_features()
    max_neighbors = max(int(p['values'].get('interference.neighborBss', 0))
                        for p in index['profiles'].values()) if index.get('profiles') else 4
    client_spec, ap_spec = label_classes(index, edges, slots, max(max_neighbors, 1))

    out.mkdir(parents=True, exist_ok=True)
    split_dirs = {}
    report = dict(splits={})
    for split in ['all']:
        members = runs
        lengths = [r['bins'] // k for r in members]
        total = int(sum(lengths))
        directory = out/'tokens'/slug(split)
        directory.mkdir(parents=True, exist_ok=True)
        split_dirs[split] = str(directory.relative_to(out))
        mm = lambda name, shape, dtype: np.lib.format.open_memmap(directory/f'{name}.npy', 'w+', dtype, shape)
        cb = mm('client_buckets', (total, slots, len(client_names)), np.uint8)
        ab = mm('ap_buckets', (total, len(ap_names)), np.uint8)
        cv = mm('client_values', (total, slots, len(client_names)), np.float32)
        av = mm('ap_values', (total, len(ap_names)), np.float32)
        cl = mm('client_labels', (total, slots, len(client_spec)), np.int16)
        al = mm('ap_labels', (total, len(ap_spec)), np.int16)
        offsets = np.zeros(len(members) + 1, dtype=np.int64)
        devices = np.full((len(members), slots), -1, dtype=np.int8)
        quality = _Quality(client_names, ap_names, client_spec)
        position = 0
        for r, run in enumerate(members):
            client, ap, device = load_tokens(dataset/run['path'], k)
            n, c = client.shape[:2]
            if n != lengths[r]:
                raise SystemExit(f"{run['id']}: {n} tokens, index promised {lengths[r]}")
            span = slice(position, position + n)
            cvals = client[..., [CLIENT_COLUMNS.index(x) for x in client_names]]
            avals = ap[:, [AP_COLUMNS.index(x) for x in ap_names]]
            cv[span] = np.nan
            cv[span, :c] = cvals
            av[span] = avals
            cb[span] = MISSING
            for j, name in enumerate(client_names):
                cb[span, :c, j] = bucketize(cvals[..., j], edges[name])
            for j, name in enumerate(ap_names):
                ab[span, j] = bucketize(avals[:, j], edges[name])
            cl[span], al[span] = encode_labels(client, ap, slots, edges, client_spec, ap_spec)
            devices[r, :c] = device
            quality.add(cvals, avals, cl[span, :c], ap, k * index['intervalS'])
            position += n
            offsets[r + 1] = position
        for array in (cb, ab, cv, av, cl, al):
            array.flush()
        np.save(directory/'run_offsets.npy', offsets)
        np.save(directory/'slot_device.npy', devices)
        report['splits'][split] = quality.summary(len(members), total)
        print(f'{split}: {len(members)} runs, {total:,} tokens', flush=True)

    feature = lambda name, scope, group: dict(
        name=name, scope=scope, group=group, classes=len(edges[name]) + 1,
        zeroBucket=zero[name], trainBuckets=observed[name], constant=observed[name] <= 1)
    group_of = {name: group for group, names in CLIENT_GROUPS.items() for name in names}
    group_of.update({name: 'tcp' for name in TCP_SENDER})
    ap_group_of = {name: group for group, names in AP_GROUPS.items() for name in names}
    token_index = dict(
        format='home-wifi-tokens-v1', dataset=str(dataset),
        datasetIndexSha256=hashlib.sha256((dataset/'index.json').read_bytes()).hexdigest(),
        tokenMs=args.token_ms, binsPerToken=k, buckets=args.buckets, zeroFraction=args.zero_fraction,
        slots=slots, missing=MISSING, devices=DEVICES,
        clientFeatures=[feature(n, 'client', group_of[n]) for n in client_names],
        apFeatures=[feature(n, 'ap', ap_group_of[n]) for n in ap_names],
        clientLabels=[dict(name=n, **spec) for n, spec in client_spec.items()],
        apLabels=[dict(name=n, **spec) for n, spec in ap_spec.items()],
        splits={split: dict(directory=split_dirs[split],
                            runs=[dict(id=r['id'], profile=r['profile'], replicate=r['replicate'],
                                       rngRun=r['rngRun'], clients=r['clients'], tokens=r['bins'] // k)
                                  for r in runs])
                for split in split_dirs},
        windowSplit='every run cut into context+horizon windows (first at token 0, each next one a random '
                    '0..L-1 tokens after the previous ends), windows assigned 70/10/20 at random; see home_data.py',
        profiles=index.get('profiles', {}),
        args={key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()})
    atomic_json(out/'boundaries.json', {name: e for name, e in edges.items()})
    atomic_json(out/'bucket-values.json', values)
    atomic_json(out/'token-report.json', report)
    atomic_json(out/'token-index.json', token_index)
    print(f'wrote {out}/token-index.json ({slots} client slots, {len(client_names)} client and '
          f'{len(ap_names)} AP features)')


class _Quality:
    """Data-quality counters for token-report.json (one split)."""

    def __init__(self, client_names, ap_names, client_spec):
        self.client_names, self.ap_names = client_names, ap_names
        self.label_names = list(client_spec)
        self.classes = {n: s['classes'] for n, s in client_spec.items()}
        self.cells = np.zeros(len(client_names))
        self.missing = np.zeros(len(client_names))
        self.zero = np.zeros(len(client_names))
        self.ap_missing = np.zeros(len(ap_names))
        self.ap_tokens = 0
        self.behaviour = np.zeros(self.classes['behaviour'], dtype=np.int64)
        self.switches = dict(activity=0, present=0)
        self.client_seconds = 0.0
        self.drift = []

    def add(self, cvals, avals, labels, ap, token_s):
        flat = cvals.reshape(-1, cvals.shape[-1])
        self.cells += len(flat)
        self.missing += np.isnan(flat).sum(axis=0)
        self.zero += (flat == 0).sum(axis=0)
        self.ap_missing += np.isnan(avals).sum(axis=0)
        self.ap_tokens += len(avals)
        b = labels[..., self.label_names.index('behaviour')].ravel()
        self.behaviour += np.bincount(b[b >= 0], minlength=len(self.behaviour))[:len(self.behaviour)]
        for name in self.switches:
            series = labels[..., self.label_names.index(name)]
            valid = (series[1:] >= 0) & (series[:-1] >= 0)
            self.switches[name] += int(((series[1:] != series[:-1]) & valid).sum())
        self.client_seconds += labels.shape[0] * labels.shape[1] * token_s
        busy = 1 - ap[:, AP_COLUMNS.index('idle_frac')]
        half = len(busy) // 2
        if half:
            self.drift.append(float(np.nanmean(busy[half:]) - np.nanmean(busy[:half])))

    def summary(self, runs, tokens):
        hours = self.client_seconds / 3600
        drift = np.asarray(self.drift)
        return dict(
            runs=runs, tokens=tokens, clientHours=hours,
            clientFeatures={n: dict(missingFraction=float(self.missing[j] / max(self.cells[j], 1)),
                                    zeroFraction=float(self.zero[j] / max(self.cells[j], 1)))
                            for j, n in enumerate(self.client_names)},
            apFeatures={n: dict(missingFraction=float(self.ap_missing[j] / max(self.ap_tokens, 1)))
                        for j, n in enumerate(self.ap_names)},
            behaviourShare={n: float(c / max(self.behaviour.sum(), 1))
                            for n, c in zip(BEHAVIOURS, self.behaviour)},
            switchesPerClientHour={n: (v / hours if hours else None) for n, v in self.switches.items()},
            busyDriftSecondMinusFirstHalf=dict(
                mean=float(drift.mean()) if len(drift) else None,
                std=float(drift.std(ddof=1)) if len(drift) > 1 else None, runs=len(drift)))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--dataset', type=Path, required=True, help='<campaign>/dataset from build_dataset.py')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--token-ms', type=int, default=100, help='simulated time per token')
    parser.add_argument('--buckets', type=int, default=50, help='quantile buckets per feature (UNUM: 50)')
    parser.add_argument('--zero-fraction', type=float, default=0.05,
                        help='nonnegative features with at least this share of exact zeros reserve bucket 0')
    parser.add_argument('--slots', type=int, help='client slots (default: most clients in any run)')
    parser.add_argument('--fit-samples-per-run', type=int, default=20000,
                        help='finite values per feature and train run used to fit edges')
    parser.add_argument('--seed', type=int, default=2026)
    parser.add_argument('--profile-fraction', type=float, default=1.0,
                        help='keep this share of household profiles (deterministic by profile id), e.g. to '
                             'limit 10 ms tokens to a subset')
    args = parser.parse_args()
    if args.token_ms <= 0 or not 2 <= args.buckets <= MAX_CLASSES - 1 or not 0 < args.zero_fraction <= 1:
        parser.error('token-ms must be positive, buckets in [2, 249], zero-fraction in (0, 1]')
    tokenize(args)


if __name__ == '__main__':
    main()

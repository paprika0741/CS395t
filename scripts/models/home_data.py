"""Token data, visibility tiers and target sets for the home Wi-Fi UNUM study.

Reads the output of scripts/home-wifi/tokenize_home.py. Arrays stay memory-mapped;
a window is a start index into the token stream, and windows never cross runs.

Windows overlap: every run is cut into windows of L = context + horizon tokens, the first at
token 0 and each next one starting at a random token inside the previous window (1..L-1 tokens
after its start), so a run of n tokens gives about 2n / L windows. Every window of every
household is then assigned to train / validation / test (70 / 10 / 20 %) at random. Neighbouring
windows share tokens, so a test window usually overlaps train windows of the same run. The cut and
the assignment depend only on L and the run id, so every model with the same context + horizon
sees exactly the same windows.

Two views of a window exist:

  joint   the whole AP: every client slot plus the AP-wide features (Wi-Fi UNUM, and
          the flat satellite architecture applied to the whole AP)
  focal   one client at a time, with no other client and no AP-wide feature: what a
          single endpoint or a per-client model sees (original UNUM)

Visibility tiers follow the proposal (end-to-end -> + wireless link -> + cross-client
-> full AP) and add an AP-only tier that uses nothing a real AP could not measure.
"""
from __future__ import annotations

import json
import zlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

MISSING = 255
WINDOW_SPLITS = {'train': (0.0, 0.7), 'validation': (0.7, 0.8), 'test': (0.8, 1.0)}
SPLIT_SEED = 0

# Visibility tiers: client feature groups, AP features ('all' or a list), device input,
# and whether the model may combine clients (joint view) or sees one client (focal).
TIERS = {
    'endpoint': dict(client=('e2e', 'tcp'), ap=(), device=False, joint=False),
    'endpoint-link': dict(client=('e2e', 'tcp', 'link'), ap=(), device=False, joint=False),
    'cross-client': dict(client=('e2e', 'tcp', 'link'), ap=('associated_clients', 'transmitting_clients'),
                         device=False, joint=True),
    'full': dict(client=('e2e', 'tcp', 'link', 'mac', 'aprtt', 'flow'), ap='all', device=True, joint=True),
    # Only what a commodity AP measures: link, MAC, AP-wide state, passive TCP RTTs and its
    # connection table.
    'ap-only': dict(client=('link', 'mac', 'aprtt', 'flow'), ap='all', device=True, joint=True),
    # Full client features but one client at a time: the per-client model of the
    # proposal's "joint vs per-client" comparison.
    'per-client': dict(client=('e2e', 'tcp', 'link', 'mac', 'aprtt', 'flow'), ap=(), device=True, joint=False),
    # Every client's own end-to-end and TCP data, jointly, with no AP measurement: the endpoint
    # side of the joint endpoint-vs-AP comparison (ap-only is the AP side, full both).
    'endpoint-joint': dict(client=('e2e', 'tcp'), ap=(), device=False, joint=True),
}

# Per-client end-to-end outcomes (visible to every tier) and AP-side state.
OUTCOME_TARGETS = ('e2e_dl_bytes', 'e2e_ul_bytes', 'e2e_dl_delay_ms', 'e2e_ul_delay_ms',
                   'e2e_dl_lost', 'e2e_ul_lost')
CLIENT_STATE_TARGETS = ('dl_mac_delay_ms', 'ap_queue_bytes', 'ul_snr_db', 'dl_phy_mbps',
                        'dl_retries', 'dl_airtime_ms')
AP_STATE_TARGETS = ('idle_frac', 'cca_busy_frac', 'qdisc_bytes', 'transmitting_clients',
                    'obss_airtime_ms', 'associated_clients')
TARGET_SETS = {
    'outcome': (OUTCOME_TARGETS, ()),
    'state': (CLIENT_STATE_TARGETS, AP_STATE_TARGETS),
    'primary': (OUTCOME_TARGETS + CLIENT_STATE_TARGETS, AP_STATE_TARGETS),
}


@dataclass
class Feature:
    name: str
    scope: str          # 'client' or 'ap'
    column: int         # column in the split's client_* or ap_* arrays
    classes: int
    group: str


@dataclass
class Schema:
    """Which token columns a model reads (inputs) and predicts (targets)."""
    tier: str
    joint: bool
    slots: int                        # client slots in a sample (1 in the focal view)
    client_inputs: list[Feature]
    ap_inputs: list[Feature]
    device: bool
    client_targets: list[Feature]
    ap_targets: list[Feature]
    devices: int
    associated: int                   # token column of ap_associated (eligibility)
    client_labels: list[dict] = field(default_factory=list)
    ap_labels: list[dict] = field(default_factory=list)

    def to_json(self):
        pack = lambda xs: [x.__dict__ for x in xs]
        return dict(tier=self.tier, joint=self.joint, slots=self.slots, device=self.device,
                    clientInputs=pack(self.client_inputs), apInputs=pack(self.ap_inputs),
                    clientTargets=pack(self.client_targets), apTargets=pack(self.ap_targets),
                    devices=self.devices)


class Tokens:
    def __init__(self, root: Path):
        self.root = Path(root).resolve()
        self.index = json.loads((self.root/'token-index.json').read_text())
        if self.index.get('format') != 'home-wifi-tokens-v1':
            raise ValueError(f'{root}: not a tokenize_home.py output')
        self.values = json.loads((self.root/'bucket-values.json').read_text())
        self.client_features = self.index['clientFeatures']
        self.ap_features = self.index['apFeatures']
        self.token_s = self.index['tokenMs'] / 1000
        self._splits = {}

    @property
    def pooled(self) -> bool:
        """All runs in one token stream, split by window (the current tokenizer layout)."""
        return list(self.index['splits']) == ['all']

    @property
    def split_names(self):
        return list(WINDOW_SPLITS) if self.pooled else list(self.index['splits'])

    def split(self, name: str) -> 'Split':
        if name not in self._splits:
            if self.pooled and name in WINDOW_SPLITS:
                self._splits[name] = WindowSplit(self.split('all'), name)
            else:
                self._splits[name] = Split(self, name)
        return self._splits[name]

    def schema(self, tier: str, targets: str, drop_groups=(), drop_ap=False, no_device=False) -> Schema:
        if tier not in TIERS:
            raise ValueError(f'unknown tier {tier}; choose from {sorted(TIERS)}')
        spec = TIERS[tier]
        usable = lambda f: not f['constant']
        client_inputs = [Feature(f['name'], 'client', j, f['classes'], f['group'])
                         for j, f in enumerate(self.client_features)
                         if f['group'] in spec['client'] and f['group'] not in drop_groups and usable(f)]
        ap_names = [f['name'] for f in self.ap_features] if spec['ap'] == 'all' else list(spec['ap'])
        ap_inputs = [Feature(f['name'], 'ap', j, f['classes'], f['group'])
                     for j, f in enumerate(self.ap_features)
                     if f['name'] in ap_names and usable(f) and not drop_ap and 'ap' not in drop_groups]
        if not client_inputs:
            raise ValueError('the selected tier and ablation leave no client input')
        by_name = {f['name']: (j, f) for j, f in enumerate(self.client_features)}
        ap_by_name = {f['name']: (j, f) for j, f in enumerate(self.ap_features)}
        if targets == 'all':
            client_names = [f.name for f in client_inputs]
            ap_target_names = [f.name for f in ap_inputs]
        else:
            client_names, ap_target_names = TARGET_SETS[targets]
        client_targets = [Feature(n, 'client', by_name[n][0], by_name[n][1]['classes'], by_name[n][1]['group'])
                          for n in client_names if not by_name[n][1]['constant']]
        ap_targets = ([Feature(n, 'ap', ap_by_name[n][0], ap_by_name[n][1]['classes'], 'ap')
                       for n in ap_target_names if not ap_by_name[n][1]['constant']]
                      if spec['joint'] else [])
        return Schema(tier=tier, joint=spec['joint'], slots=self.index['slots'] if spec['joint'] else 1,
                      client_inputs=client_inputs, ap_inputs=ap_inputs,
                      device=spec['device'] and not no_device and 'device' not in drop_groups,
                      client_targets=client_targets, ap_targets=ap_targets,
                      devices=len(self.index['devices']),
                      associated=[f['name'] for f in self.client_features].index('ap_associated'),
                      client_labels=self.index['clientLabels'], ap_labels=self.index['apLabels'])

    def representative(self, feature: Feature) -> np.ndarray:
        return np.asarray(self.values[feature.name], dtype=np.float64)


class Split:
    """One split's memory-mapped token arrays."""

    NAMES = ('client_buckets', 'ap_buckets', 'client_values', 'ap_values', 'client_labels', 'ap_labels')

    def __init__(self, tokens: Tokens, name: str):
        self.tokens, self.name = tokens, name
        entry = tokens.index['splits'][name]
        directory = tokens.root/entry['directory']
        self.runs = entry['runs']
        for array in self.NAMES:
            setattr(self, array, np.load(directory/f'{array}.npy', mmap_mode='r'))
        self.offsets = np.load(directory/'run_offsets.npy')
        self.slot_device = np.load(directory/'slot_device.npy').astype(np.int64)
        if len(self.offsets) != len(self.runs) + 1 or self.offsets[-1] != len(self.ap_buckets):
            raise ValueError(f'{name}: run offsets do not match the token arrays')
        self.run_of = np.repeat(np.arange(len(self.runs)), np.diff(self.offsets))

    def starts(self, length: int, stride: int = 1) -> np.ndarray:
        """Every window start (global token index) whose whole length stays inside one run."""
        out = []
        for r in range(len(self.runs)):
            lo, hi = self.offsets[r], self.offsets[r + 1]
            if hi - lo >= length:
                out.append(np.arange(lo, hi - length + 1, stride))
        return np.concatenate(out) if out else np.empty(0, dtype=np.int64)

    def windows(self, length: int) -> np.ndarray:
        """Every window of this split (a run-level split keeps every window of its runs)."""
        return np.concatenate([self.offsets[r] + w for r, w in enumerate(self.run_windows(length))] or
                              [np.empty(0, np.int64)])

    def run_windows(self, length: int) -> list[np.ndarray]:
        """Per run, the local starts of the overlapping window cut (see the module docstring)."""
        out = []
        for r, run in enumerate(self.runs):
            n = int(self.offsets[r + 1] - self.offsets[r])
            rng = np.random.default_rng([SPLIT_SEED, length, zlib.crc32(run['id'].encode())])
            starts, s = [], 0
            while s + length <= n:
                starts.append(s)
                s += int(rng.integers(1, length)) if length > 1 else 1   # inside the current window
            out.append(np.asarray(starts, dtype=np.int64))
        return out

    def token_pool(self, length: int) -> np.ndarray:
        """Token indices covered by this split's windows (for train statistics)."""
        starts = self.windows(length)
        return (starts[:, None] + np.arange(length)[None, :]).ravel()

    def window(self, starts: np.ndarray, length: int) -> dict:
        """Raw arrays of the windows starting at ``starts`` (B, L, ...)."""
        idx = np.asarray(starts)[:, None] + np.arange(length)[None, :]
        runs = self.run_of[np.asarray(starts)]
        return dict(client_buckets=np.asarray(self.client_buckets[idx]),
                    ap_buckets=np.asarray(self.ap_buckets[idx]),
                    client_values=np.asarray(self.client_values[idx]),
                    ap_values=np.asarray(self.ap_values[idx]),
                    client_labels=np.asarray(self.client_labels[idx]),
                    ap_labels=np.asarray(self.ap_labels[idx]),
                    device=self.slot_device[runs], run=runs)


class WindowSplit:
    """The train, validation or test windows of the pooled token stream."""

    def __init__(self, base: Split, name: str):
        self.base, self.name = base, name
        self.lo, self.hi = WINDOW_SPLITS[name]
        self._cache = {}

    def __getattr__(self, attr):          # token arrays, runs, offsets, run_of, slot_device, window()
        return getattr(self.base, attr)

    def windows(self, length: int) -> np.ndarray:
        if length not in self._cache:
            out = []
            for r, local in enumerate(self.base.run_windows(length)):
                rng = np.random.default_rng([SPLIT_SEED + 1, length, zlib.crc32(self.base.runs[r]['id'].encode())])
                u = rng.random(len(local))
                out.append(self.base.offsets[r] + local[(u >= self.lo) & (u < self.hi)])
            self._cache[length] = np.concatenate(out) if out else np.empty(0, np.int64)
        return self._cache[length]

    def token_pool(self, length: int) -> np.ndarray:
        starts = self.windows(length)
        return (starts[:, None] + np.arange(length)[None, :]).ravel()


def view(raw: dict, schema: Schema, context: int, eligible_step: int | None = None) -> dict:
    """Model batch from raw windows.

    Joint: client (B, L, C, Fc) uint8 ids, ap (B, L, Fa), device (B, C), exists (B, C).
    Focal: one sample per (window, client slot that exists and is associated at the last
    context token): client (B', 1 slot), no AP features. ``sample`` maps each sample
    back to (window, slot) so focal and joint models are scored on identical targets.
    """
    exists = raw['device'] >= 0
    step = context - 1 if eligible_step is None else eligible_step
    eligible = exists & (raw['client_values'][:, step, :, schema.associated] > 0)
    cin = [f.column for f in schema.client_inputs]
    ain = [f.column for f in schema.ap_inputs]
    if schema.joint:
        return dict(client=raw['client_buckets'][..., cin], ap=raw['ap_buckets'][..., ain],
                    device=np.where(exists, raw['device'], 0), exists=exists, eligible=eligible,
                    raw=raw)
    windows, slots = np.nonzero(eligible)
    client = raw['client_buckets'][windows, :, slots][..., cin][:, :, None, :]
    return dict(client=client, ap=np.zeros((len(windows), client.shape[1], 0), dtype=np.uint8),
                device=raw['device'][windows, slots][:, None], exists=np.ones((len(windows), 1), bool),
                eligible=np.ones((len(windows), 1), bool), sample=np.stack([windows, slots], 1), raw=raw)

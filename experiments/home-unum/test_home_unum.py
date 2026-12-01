"""Checks for the home Wi-Fi UNUM pipeline (tokenizer, views, models, job matrix).

  python3 -m unittest discover -s experiments/home-unum -p 'test_*.py'

Needs numpy and torch. A tiny synthetic campaign (scripts/home-wifi/synthetic_campaign.py)
is built once in a temporary directory; no ns-3 is required.
"""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
for sub in ('scripts/home-wifi', 'scripts/models', 'experiments/home-unum'):
    sys.path.insert(0, str(ROOT/sub))

from home_dataset import AP_GROUPS, CLIENT_COLUMNS, CLIENT_GROUPS  # noqa: E402
from tokenize_home import (CLIENT_AGG, CLIENT_WEIGHTED, MISSING, TCP_SENDER, aggregate, bucketize,  # noqa: E402
                           fit_edges)
from home_data import TIERS, Tokens, view  # noqa: E402
from wifi_unum import TRIALS, build, to_absolute  # noqa: E402
import jobs  # noqa: E402

_TMP = None
_TOKENS = None


def tokens():
    """Synthetic campaign -> dataset -> tokens, built once per test run."""
    global _TMP, _TOKENS
    if _TOKENS is None:
        _TMP = tempfile.TemporaryDirectory()
        root = Path(_TMP.name)
        py = sys.executable
        for argv in ([py, 'scripts/home-wifi/synthetic_campaign.py', '--out', str(root/'c'), '--runs', '6',
                      '--seconds', '40'],
                     [py, 'scripts/home-wifi/build_dataset.py', '--campaign', str(root/'c'), '--jobs', '2'],
                     [py, 'scripts/home-wifi/tokenize_home.py', '--dataset', str(root/'c/dataset'),
                      '--out', str(root/'t'), '--buckets', '12']):
            subprocess.run(argv, cwd=ROOT, check=True, capture_output=True)
        _TOKENS = Tokens(root/'t')
    return _TOKENS


class Aggregation(unittest.TestCase):
    def test_sum_mean_last_and_weighted(self):
        names = ['e2e_dl_bytes', 'tcp_srtt_ms', 'ap_queue_bytes', 'e2e_dl_delay_ms', 'e2e_dl_pkts']
        rules = {n: CLIENT_AGG[n] for n in names if n in CLIENT_AGG}
        weighted = {'e2e_dl_delay_ms': CLIENT_WEIGHTED['e2e_dl_delay_ms']}
        x = np.array([[[100, 10, 5, 20, 1]], [[50, np.nan, 7, 50, 3]],
                      [[0, np.nan, 9, np.nan, 0]], [[0, np.nan, 2, np.nan, 0]]], dtype=np.float32)
        out = aggregate(x, names, rules, weighted, 2)
        self.assertEqual(out.shape, (2, 1, 5))
        np.testing.assert_allclose(out[0, 0, :3], [150, 10, 7])       # sum, NaN-ignoring mean, last
        self.assertAlmostEqual(float(out[0, 0, 3]), (20 * 1 + 50 * 3) / 4, places=4)  # packet-weighted delay
        self.assertTrue(np.isnan(out[1, 0, 1]) and np.isnan(out[1, 0, 3]))  # no samples stays missing
        self.assertEqual(out[1, 0, 0], 0)

    def test_every_trace_column_has_a_rule(self):
        self.assertEqual(set(CLIENT_AGG) | set(CLIENT_WEIGHTED), set(CLIENT_COLUMNS))


class Buckets(unittest.TestCase):
    def test_zero_reserved_and_missing(self):
        values = np.concatenate([np.zeros(80), np.arange(1, 21, dtype=float)])
        edges, zero = fit_edges(values, 5, .05)
        self.assertTrue(zero)
        ids = bucketize(np.array([0, 1e-9, 20, np.nan]), edges)
        self.assertEqual(ids[0], 0)
        self.assertGreater(ids[1], 0)
        self.assertEqual(ids[3], MISSING)

    def test_constant_features_are_flagged(self):
        t = tokens()
        dropped = next(f for f in t.client_features if f['name'] == 'dl_dropped_mpdus')
        self.assertTrue(dropped['constant'])     # all zero in the synthetic runs


class Views(unittest.TestCase):
    def test_window_cut_and_split(self):
        t = tokens()
        parts = {name: t.split(name).windows(20) for name in ('train', 'validation', 'test')}
        every = np.sort(np.concatenate(list(parts.values())))
        self.assertEqual(len(set(every)), len(every))                   # each window in exactly one split
        base = t.split('all')
        self.assertTrue(np.array_equal(every, base.windows(20)))        # and every window is in one
        local = base.run_windows(20)
        for w in local:
            self.assertEqual(w[0], 0)                                   # first window at token 0
            step = np.diff(w)
            self.assertTrue(((step >= 1) & (step < 20)).all())          # next start: inside the current window
        self.assertTrue((every + 20 <= base.offsets[base.run_of[every] + 1]).all())
        self.assertTrue(np.array_equal(parts['test'], Tokens(t.root).split('test').windows(20)))  # deterministic
        self.assertGreater(len(parts['train']), len(parts['test']))
        home = lambda name: {base.runs[r]['profile'] for r in base.run_of[parts[name]]}
        self.assertTrue(home('test') <= home('train'))                  # households mixed across splits

    def test_windows_stay_inside_runs(self):
        split = tokens().split('train')
        starts = split.windows(30)
        run = split.run_of[starts]
        self.assertTrue(np.all(split.run_of[starts + 29] == run))

    def test_no_labels_or_sender_state_in_ap_only_inputs(self):
        t = tokens()
        labels = set(CLIENT_GROUPS['label']) | set(AP_GROUPS['label'])
        for tier in TIERS:
            schema = t.schema(tier, 'primary')
            names = {f.name for f in schema.client_inputs + schema.ap_inputs}
            self.assertFalse(names & labels, tier)
        names = {f.name for f in t.schema('ap-only', 'primary').client_inputs}
        self.assertFalse(names & set(TCP_SENDER))
        self.assertFalse(any(n.startswith('e2e_') for n in names))

    def test_focal_and_joint_score_the_same_clients(self):
        t = tokens()
        split = t.split('test')
        raw = split.window(split.windows(30), 30)
        joint = view(raw, t.schema('full', 'outcome'), 20)
        focal = view(raw, t.schema('endpoint', 'outcome'), 20)
        self.assertEqual(int(joint['eligible'].sum()), len(focal['client']))
        self.assertEqual(focal['client'].shape[2], 1)


class Models(unittest.TestCase):
    def batch(self, schema, b=3, length=12, slots=None):
        g = torch.Generator().manual_seed(0)
        slots = slots or schema.slots
        rand = lambda *shape, hi: torch.randint(0, hi, shape, generator=g)
        exists = torch.ones(b, slots, dtype=torch.bool)
        exists[:, -1] = False
        return dict(client=rand(b, length, slots, len(schema.client_inputs), hi=4),
                    ap=rand(b, length, len(schema.ap_inputs), hi=4), device=rand(b, slots, hi=schema.devices),
                    exists=exists, last_client=rand(b, slots, len(schema.client_targets), hi=2),
                    last_ap=rand(b, len(schema.ap_targets), hi=2))

    def test_delta_offsets_map_to_absolute(self):
        piece = torch.full((2, 3, 9), -10.)
        piece[..., 4] = 10.                              # offset 0 of a 5-class head
        last = torch.tensor([1, 3])
        absolute = to_absolute(piece, last, 5)
        self.assertTrue(torch.equal(absolute.argmax(-1), last[:, None].expand(2, 3)))

    def test_wifi_unum_is_permutation_equivariant_and_takes_more_clients(self):
        schema = tokens().schema('full', 'primary')
        torch.manual_seed(0)
        model = build('wifi-unum', schema, 12, 4, TRIALS['compact'], True).eval()
        batch = self.batch(schema)
        perm = torch.tensor([2, 0, 1] + list(range(3, schema.slots)))
        permuted = {k: v for k, v in batch.items()}
        permuted['client'] = batch['client'][:, :, perm]
        permuted['device'] = batch['device'][:, perm]
        permuted['exists'] = batch['exists'][:, perm]
        permuted['last_client'] = batch['last_client'][:, perm]
        with torch.no_grad():
            a, b = model(batch), model(permuted)
            torch.testing.assert_close(a['client'][0][:, perm], b['client'][0], atol=1e-4, rtol=1e-4)
            torch.testing.assert_close(a['ap'][0], b['ap'][0], atol=1e-4, rtol=1e-4)
            bigger = self.batch(schema, slots=schema.slots + 4)   # unseen client count
            self.assertEqual(model(bigger)['client'][0].shape[1], schema.slots + 4)

    def test_every_architecture_and_tier_shapes(self):
        t = tokens()
        for arch in ('flat-unum', 'mlp', 'lstm', 'wifi-unum'):
            for tier in ('endpoint', 'full'):
                schema = t.schema(tier, 'primary')
                model = build(arch, schema, 12, 4, TRIALS['compact'], arch == 'wifi-unum')
                out = model(self.batch(schema))
                self.assertEqual(out['client'][0].shape[:3], (3, schema.slots, 4), (arch, tier))
                self.assertEqual(len(out['ap']), len(schema.ap_targets))


class JobMatrix(unittest.TestCase):
    def test_every_job_has_a_command_and_known_config(self):
        for experiment in jobs.EXPERIMENTS.values():
            for name in experiment['configs'] + experiment.get('probes', []):
                self.assertIn(name, jobs.CONFIGS)
        for job in jobs.jobs():
            argv, marker = jobs.command(job, Path('/study'))
            self.assertTrue(argv and marker.is_absolute(), job)
            for dep in jobs.dependencies(job):
                self.assertIn(dep, jobs.jobs())

    def test_assignment_covers_every_job_once_and_probes_follow_training(self):
        nodes = 20
        planned = []
        for phase in ('prepare', 'train', 'probe'):
            for names in jobs.assign(nodes, phase).values():
                planned += names
        self.assertEqual(sorted(planned), sorted(jobs.jobs()))
        train = {j: n for n, names in jobs.assign(nodes, 'train').items() for j in names}
        for node, names in jobs.assign(nodes, 'probe').items():
            for j in names:
                if j.startswith('probe:'):
                    self.assertEqual(train['train:' + j[6:]], node)



class ScoringAndProbeTest(unittest.TestCase):
    def test_event_labels_and_auroc(self):
        from probe_home_embeddings import _first_change, auroc
        values = np.array([[2, 2, 2, 5, 5], [1, 1, 1, 1, 1], [3, 4, 4, 4, 4]])
        self.assertEqual(_first_change(values).tolist(), [3, 1 << 30, 1])
        positive = np.array([False, False, True, True])
        self.assertEqual(auroc(np.array([.1, .2, .8, .9]), positive), 1.0)
        self.assertEqual(auroc(np.array([.9, .8, .2, .1]), positive), 0.0)
        self.assertEqual(auroc(np.array([.5, .5, .5, .5]), positive), 0.5)
        self.assertIsNone(auroc(np.array([.1, .2]), np.array([True, True])))

    def test_rps_of_a_point_forecast_is_its_bucket_distance(self):
        # The scorer reports persistence's RPS as its bucket error; check that identity.
        classes, truth, guess = 10, 7, 3
        cdf = (np.arange(classes) >= guess).astype(float)
        step = (np.arange(classes) >= truth).astype(float)
        self.assertEqual(((cdf - step) ** 2).sum(), abs(truth - guess))


if __name__ == '__main__':
    unittest.main()

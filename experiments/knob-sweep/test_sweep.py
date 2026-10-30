import unittest
import numpy as np
from design import sweeps
from metrics import weighted, ratio
from plot import stats


class SweepTests(unittest.TestCase):
    def test_reference_and_one_factor(self):
        groups = sweeps({'simTime': 30})
        references = [g['levels'][g['reference']]['config'] for g in groups]
        self.assertTrue(all(c == references[0] for c in references))
        self.assertEqual(len({g['key'] for g in groups}), len(groups))
        for g in groups:
            self.assertEqual(len(g['levels']), len({str(l['value']) for l in g['levels']}))

    def test_weighted_delay_and_missing_samples(self):
        c = {'delay': np.array([10., 100., np.nan]), 'count': np.array([9., 1., 0.])}
        self.assertEqual(weighted(c, 'delay', 'count'), 19.)
        self.assertTrue(np.isnan(ratio(0, 0)))
        self.assertEqual(stats([None, 2, 4]), {'mean': 3., 'std': np.sqrt(2), 'n': 2})

class AggregationTests(unittest.TestCase):
    def test_complete_trace_aggregation(self):
        import csv
        import tempfile
        from pathlib import Path
        from metrics import METRICS, summarize
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            fields = ['time_s', 'client', 'dl_acked_bytes', 'ul_rx_bytes', 'dl_retries',
                      'ul_retries', 'dl_mpdus', 'ul_mpdus', 'e2e_dl_bytes', 'e2e_ul_bytes',
                      'e2e_dl_pkts', 'e2e_ul_pkts', 'e2e_dl_delay_ms', 'e2e_ul_delay_ms',
                      'dl_failed_mpdus', 'dl_dropped_mpdus', 'dl_mac_delay_ms', 'dl_acked_mpdus',
                      'ul_snr_db', 'ul_ppdus', 'ap_queue_bytes', 'e2e_dl_lost', 'e2e_ul_lost']
            rows = []
            for t, count, delay in [(5.1, 9, 10), (5.2, 1, 100)]:
                row = dict.fromkeys(fields, 0)
                row.update(time_s=t, client=0, dl_acked_bytes=1000, dl_mpdus=count,
                           dl_acked_mpdus=count, dl_mac_delay_ms=delay)
                rows.append(row)
            with (directory/'client-bins.csv').open('w') as f:
                writer = csv.DictWriter(f, fields)
                writer.writeheader()
                writer.writerows(rows)
            fields = ['time_s', 'idle_frac', 'associated_clients', 'transmitting_clients',
                      'obss_airtime_ms', 'rx_failed_ppdus', 'qdisc_drops']
            with (directory/'ap-bins.csv').open('w') as f:
                writer = csv.DictWriter(f, fields)
                writer.writeheader()
                for t in [5.1, 5.2]:
                    row = dict.fromkeys(fields, 0)
                    row.update(time_s=t, idle_frac=0.75)
                    writer.writerow(row)
            cfg = {'time': {'simTime': 5.2, 'warmUp': 5, 'sampleIntervalMs': 100},
                   'clients': {'count': 1}}
            result = summarize(directory, cfg)
            self.assertEqual(set(result), {m[0] for m in METRICS})
            self.assertAlmostEqual(result['dl_acked_mac_mbps'], 0.08)
            self.assertEqual(result['dl_mac_delay_ms'], 19)
            self.assertEqual(result['busy_frac'], 0.25)
            self.assertIsNone(result['ul_decoded_retry_pct'])


class ProvenanceTests(unittest.TestCase):
    def test_library_fix_changes_provenance_without_relinking_scenario(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        import run_campaign
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            scenario = root/'scratch/home-wifi'
            scenario.mkdir(parents=True)
            (scenario/'main.cc').write_text('scenario')
            shared = root/'json.cc'
            shared.write_text('json reader')
            binary = root/'home-wifi'
            binary.write_bytes(b'unchanged executable')
            libraries = root/'ns-3-dev/build/lib'
            libraries.mkdir(parents=True)
            library = libraries/'libns3-internet.so'
            library.write_bytes(b'original TCP implementation')
            with patch.multiple(run_campaign, ROOT=root, SCENARIO=scenario,
                                SHARED_JSON=shared, BIN=binary):
                before = run_campaign.source_hashes({'runs': []})
                library.write_bytes(b'patched persist timer')
                after = run_campaign.source_hashes({'runs': []})
            self.assertEqual(before['binary'], after['binary'])
            self.assertNotEqual(before, after)


if __name__ == '__main__':
    unittest.main()

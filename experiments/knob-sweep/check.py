#!/usr/bin/env python3
"""Do the knob sweep's effects point the way the physics and the workload model say?

  python3 experiments/knob-sweep/check.py --out-dir results/home-wifi/knob-sweep

Reads report.json and the per-run summaries of a finished sweep. Each expectation names a
knob level, a KPI and the sign of its paired effect against the reference (same RNG
seeds). An effect is 'clear' when |mean| exceeds two standard errors across seeds:

  ok        clear effect in the expected direction
  WRONG     clear effect in the opposite direction
  unclear   no clear effect (too few seeds, or a weak/absent effect)

Invariants are checked on every run. Writes check.md next to report.md and exits non-zero
when an expectation is WRONG or an invariant fails.
"""
import argparse
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from metrics import summarize  # noqa: E402

# (knob, level compared with the reference, metric, expected sign, why)
EXPECTATIONS = [
    ('clients.count', 12, 'associated_clients', +1, 'more clients associate'),
    ('clients.count', 12, 'e2e_dl_mbps', +1, 'more clients offer more traffic'),
    ('clients.count', 12, 'busy_frac', +1, 'more traffic occupies the channel'),
    ('clients.count', 2, 'busy_frac', -1, 'fewer clients, less airtime'),
    ('clients.loadScale', 2, 'e2e_dl_mbps', +1, 'load scale multiplies offered bytes'),
    ('clients.loadScale', 0.5, 'e2e_dl_mbps', -1, 'load scale multiplies offered bytes'),
    ('clients.loadScale', 2, 'busy_frac', +1, 'more bytes, more airtime'),
    ('@mix', 'streaming', 'e2e_dl_mbps', +1, 'more TVs and consoles stream downlink'),
    ('@mix', 'smart-home', 'e2e_dl_mbps', -1, 'cameras replace downlink-heavy devices'),
    ('@home', 'large-house', 'ul_snr_client_db', -1, 'longer distances, more walls'),
    ('@home', 'apartment', 'ul_snr_client_db', +1, 'shorter distances, fewer walls'),
    ('churn.meanPresentS', 600, 'associated_clients', +1, 'clients stay connected longer'),
    ('churn.meanAbsentS', 120, 'associated_clients', -1, 'clients stay away longer'),
    ('churn.enabled', False, 'associated_clients', +1, 'without churn every client stays'),
    ('channel.wallLossDb', 8, 'ul_snr_client_db', -1, 'walls attenuate more'),
    ('channel.wallLossDb', 3, 'ul_snr_client_db', +1, 'walls attenuate less'),
    ('channel.blockageRatePerMin', 4, 'ul_snr_client_db', -1, 'more frequent body/door blockage'),
    ('interference.neighborBss', 0, 'obss_airtime_frac', -1, 'no neighbor network, no OBSS airtime'),
    ('interference.neighborBss', 2, 'obss_airtime_frac', +1, 'two neighbor networks'),
    ('interference.neighborRateMbps', 80, 'obss_airtime_frac', +1, 'neighbors send more'),
    ('interference.neighborRateMbps', 80, 'busy_frac', +1, 'neighbor airtime keeps the channel busy'),
    ('interference.neighborRateMbps', 2, 'obss_airtime_frac', -1, 'neighbors send less'),
    ('interference.neighborWallLossDb', 20, 'obss_airtime_frac', -1, 'weaker neighbor signals fall below detection'),
    ('interference.waveform.enabled', True, 'busy_frac', +1, 'a non-Wi-Fi waveform occupies the channel'),
    ('wifi.channelWidthMhz', 80, 'dl_mac_delay_ms', -1, 'wider channel, higher PHY rate'),
    ('wifi.channelWidthMhz', 80, 'ul_snr_client_db', -1, 'four times the noise bandwidth (-6 dB)'),
    ('wifi.channelWidthMhz', 40, 'ul_snr_client_db', -1, 'twice the noise bandwidth (-3 dB)'),
    ('wifi.apTxPowerDbm', 10, 'dl_retry_pct', +1, 'weaker downlink, more retransmissions'),
    ('wifi.apTxPowerDbm', 10, 'dl_mac_delay_ms', +1, 'weaker downlink, lower rate and more retries'),
    ('wifi.apTxPowerDbm', 10, 'busy_frac', +1, 'lower rates and retries keep the AP on air longer'),
    ('wifi.apTxPowerDbm', 10, 'obss_airtime_frac', -1,
     'the AP transmits longer and cannot hear neighbor frames while it transmits'),
    ('wan.delayMs', 30, 'e2e_dl_delay_ms', +1, 'longer WAN path'),
    ('wifi.dualBand', False, 'ul_snr_client_db', -1, 'without the 2.4 GHz radio, far clients and cameras stay on 5 GHz'),
    ('wifi.steerRssiDbm', -60, 'ul_snr_client_db', +1, 'more clients steered to the lower-loss 2.4 GHz radio'),
    ('wifi.steerRssiDbm', -80, 'ul_snr_client_db', -1, 'fewer clients steered to 2.4 GHz'),
    ('wan.delayMs', 2, 'e2e_dl_delay_ms', -1, 'shorter WAN path'),
]
# Paired effects that should be ~0: the knob does not act on that KPI. Flagged when the effect
# is clear AND larger than the tolerance (SINR moves a little with any change of load).
NULLS = [
    ('wan.delayMs', 30, 'ul_snr_client_db', 1.0, 'WAN delay does not change the radio link'),
    ('wan.rateMbps', 100, 'ul_snr_client_db', 1.0, 'WAN rate does not change the radio link'),
    ('clients.loadScale', 2, 'ul_snr_client_db', 1.0, 'offered load does not change the radio link'),
    # Observed OBSS airtime drops a little at 10 dBm (AP on air longer, see above); a bound well
    # below the -0.018 of a 20 dB neighbor wall still catches AP power leaking into neighbor power.
    ('wifi.apTxPowerDbm', 10, 'obss_airtime_frac', 0.012, 'home AP power does not change neighbor transmissions'),
    ('wifi.apTxPowerDbm', 25, 'obss_airtime_frac', 0.002, 'home AP power does not change neighbor transmissions'),
    ('traffic.camera.tcp', False, 'ul_snr_client_db', 1.0, 'camera transport does not change the radio link'),
    ('traffic.call.adaptive', False, 'ul_snr_client_db', 1.0, 'call rate control does not change the radio link'),
]


def on_off(directory, cfg, source, metric):
    """Mean AP KPI over bins where ``source`` is on minus bins where no interferer is on."""
    import csv
    import numpy as np
    on = {}
    with (directory/'events.csv').open() as f:
        for row in csv.reader(f):
            if len(row) >= 4 and (row[2] == 'waveform' or row[2].startswith('neighbor-')):
                on.setdefault(row[2], []).append((float(row[0]), row[3] == 'on'))
    with (directory/'ap-bins.csv').open() as f:
        bins = list(csv.DictReader(f))
    dt = cfg['time']['sampleIntervalMs'] / 1000

    def state(name, t):
        current = False
        for time, value in on.get(name, []):
            if time > t:
                break
            current = value
        return current
    values = {True: [], False: []}
    for b in bins:
        mid = float(b['time_s']) - dt / 2
        states = {name: state(name, mid) for name in on}
        mine = any(v for k, v in states.items() if k.startswith(source))
        if mine or not any(states.values()):
            x = float(b['obss_airtime_ms']) / (dt * 1000) if metric == 'obss_airtime_frac' else float(b[metric])
            values[mine].append(x)
    if not values[True] or not values[False]:
        return None
    return float(np.mean(values[True]) - np.mean(values[False]))


def clear(effect):
    m, s, n = effect['mean'], effect['std'], effect['n']
    if m is None or not n:
        return None
    if n < 2 or s is None:
        return None
    se = s / math.sqrt(n)
    return m if abs(m) > 2 * se and abs(m) > 1e-12 else 0.0


def same(a, b):
    return a == b or (isinstance(a, (int, float)) and isinstance(b, (int, float))
                      and not isinstance(a, bool) and not isinstance(b, bool) and float(a) == float(b))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out-dir', type=Path, required=True)
    args = p.parse_args()
    out = args.out_dir.resolve()
    rows = json.loads((out/'report.json').read_text())
    manifest = json.loads((out/'manifest.json').read_text())
    index = {}
    for r in rows:
        index.setdefault((r['knob'], json.dumps(r['value']), r['metric']), r)

    def find(knob, value, metric):
        for (k, v, m), r in index.items():
            if k == knob and m == metric and same(json.loads(v), value):
                return r
        raise KeyError((knob, value, metric))

    fmt = lambda v: 'NA' if v is None else f'{v:.4g}'
    text = ['# Knob sweep sanity check', '',
            'Paired effect = level minus reference with the same RNG seed; mean ± sample std over seeds. '
            '"clear" means |mean| > 2 standard errors.', '',
            '| Knob | Level | KPI | Expected | Paired effect | Verdict | Reason |', '|---|---|---|---|---|---|---|']
    wrong = 0
    for knob, value, metric, sign, why in EXPECTATIONS:
        e = find(knob, value, metric)['pairedEffect']
        c = clear(e)
        verdict = 'unclear' if not c else ('ok' if c * sign > 0 else 'WRONG')
        wrong += verdict == 'WRONG'
        text.append(f"| {knob} | {value} | {metric} | {'+' if sign > 0 else '-'} | "
                    f"{fmt(e['mean'])} ± {fmt(e['std'])} (n={e['n']}) | {verdict} | {why} |")
    text += ['', '| Knob | Level | KPI | Paired effect | Verdict | Reason |', '|---|---|---|---|---|---|']
    for knob, value, metric, tolerance, why in NULLS:
        e = find(knob, value, metric)['pairedEffect']
        c = clear(e)
        verdict = 'ok (no clear effect)' if not c else ('ok (small)' if abs(c) <= tolerance else 'UNEXPECTED')
        wrong += verdict == 'UNEXPECTED'
        text.append(f"| {knob} | {value} | {metric} | {fmt(e['mean'])} ± {fmt(e['std'])} (n={e['n']}) | {verdict} | {why} |")

    # Intermittent interferers: within each run, compare AP bins while a source is on with bins
    # while no source is on. Short runs may never switch a source on, which hides it from the
    # paired effects above; this tests the mechanism directly. Only KPIs the home's own demand
    # cannot drive are used (home traffic varies over the run too), and runs sharing an RNG seed
    # share most of their schedules, so differences are averaged per seed (n = seeds).
    text += ['', '## Interferer on vs off (same run)', '',
             'Per seed: mean over that seed\'s runs of (bins with the source on) - (bins with no source on); '
             'mean ± std over seeds. Runs where the source was never on or never off are skipped.', '',
             '| Source | KPI | Seeds (runs) | On - off | Verdict |', '|---|---|---|---|---|']
    for source, metric, sign in [('waveform', 'cca_busy_frac', +1), ('neighbor', 'obss_airtime_frac', +1),
                                 ('neighbor', 'rx_failed_ppdus', +1)]:
        by_seed = {}
        for run in manifest['runs']:
            cfg = json.loads(Path(run['config']).read_text())
            waveform = cfg['interference']['waveform']['enabled']
            if (source == 'waveform' and not waveform) or \
                    (source == 'neighbor' and (cfg['interference']['neighborBss'] == 0 or waveform)):
                continue
            d = on_off(Path(run['rawDir']), cfg, source, metric)
            if d is not None:
                by_seed.setdefault(run['rngRun'], []).append(d)
        diffs = [sum(v) / len(v) for v in by_seed.values()]
        runs = sum(len(v) for v in by_seed.values())
        if not diffs:
            text.append(f'| {source} | {metric} | 0 | NA | unclear |')
            continue
        mean = sum(diffs) / len(diffs)
        sd = (sum((x - mean) ** 2 for x in diffs) / (len(diffs) - 1)) ** .5 if len(diffs) > 1 else None
        c = clear(dict(mean=mean, std=sd, n=len(diffs)))
        verdict = 'unclear' if not c else ('ok' if c * sign > 0 else 'WRONG')
        wrong += verdict == 'WRONG'
        text.append(f'| {source} | {metric} | {len(diffs)} ({runs}) | {fmt(mean)} ± {fmt(sd)} | {verdict} |')

    # Invariants on every run.
    failures = []
    for run in manifest['runs']:
        status = out/'logs'/f"{run['id']}.json"
        if not status.exists() or json.loads(status.read_text())['exit'] != 0:
            failures.append(f"{run['id']}: did not complete")
            continue
        cfg = json.loads(Path(run['config']).read_text())
        k = summarize(Path(run['rawDir']), cfg)
        n = cfg['clients']['count']
        checks = [
            (k['associated_clients'] <= n + 1e-9, f"associated {k['associated_clients']:.2f} > {n} clients"),
            (k['transmitting_clients'] <= k['associated_clients'] + 1e-9, 'transmitting > associated'),
            (0 <= k['busy_frac'] <= 1, f"busy fraction {k['busy_frac']}"),
            (0 <= k['obss_airtime_frac'] <= 1, f"OBSS airtime fraction {k['obss_airtime_frac']}"),
            (k['obss_airtime_frac'] <= k['busy_frac'] + 0.02, 'OBSS airtime exceeds busy time'),
            (cfg['interference']['neighborBss'] > 0 or k['obss_airtime_frac'] == 0,
             'OBSS airtime without neighbor networks'),
            (cfg['churn']['enabled'] or abs(k['associated_clients'] - n) < 0.05,
             f"churn off but associated {k['associated_clients']:.2f} of {n}"),
            (k['dl_retry_pct'] is None or k['dl_retry_pct'] >= 0, 'negative retries'),
        ]
        failures += [f"{run['id']}: {msg}" for good, msg in checks if not good]
    text += ['', '## Invariants', '', f"{len(manifest['runs'])} runs checked: " +
             ('all hold.' if not failures else f'{len(failures)} failures.')]
    text += [f'* {f}' for f in failures[:50]]
    (out/'check.md').write_text('\n'.join(text) + '\n')
    print('\n'.join(text))
    sys.exit(1 if wrong or failures else 0)


if __name__ == '__main__':
    main()

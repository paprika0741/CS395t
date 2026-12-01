#!/usr/bin/env python3
"""Write a small synthetic campaign in the exact home-wifi trace format (no ns-3).

  python3 scripts/home-wifi/synthetic_campaign.py --out /tmp/synthetic --runs 12 --seconds 120

For pipeline checks only: build_dataset.py -> tokenize_home.py -> training, probes and
aggregation all run on it in minutes on a laptop. Clients follow a hidden activity
chain with churn; traffic, MAC and AP-wide columns follow the activity, so the data
has the same structure (and the same latent-pattern question) as real runs, but none
of its numbers mean anything about Wi-Fi.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from home_dataset import ACTIVITIES, AP_COLUMNS, AUX_CLIENT_COLUMNS, CLIENT_COLUMNS, DEVICES

RATE = {'idle': (0.02, 0.01), 'web': (3, .3), 'video': (6, .2), 'call': (1.5, 1.5), 'gaming': (.2, .1),
        'download': (30, 1), 'upload': (1, 20), 'camera': (.05, 2), 'browse': (3, .3)}
ALLOWED = {'phone': ['idle', 'web', 'video', 'call', 'gaming', 'browse'],
           'laptop': ['idle', 'web', 'video', 'download', 'upload', 'browse'],
           'tv': ['idle', 'video'], 'console': ['idle', 'gaming', 'download', 'video'], 'camera': ['camera']}


def simulate(path: Path, clients: int, seconds: float, seed: int, neighbor_rate: float, interval_ms: int = 100):
    rng = np.random.default_rng(seed)
    dt = interval_ms / 1000
    bins = int(round(seconds / dt))
    devices = rng.choice(DEVICES, clients, p=[.35, .25, .15, .1, .15])
    act = np.zeros((bins, clients), int)
    present = np.ones((bins, clients), bool)
    for c, d in enumerate(devices):
        t, here = 0, True
        while t < bins:
            a = ACTIVITIES.index(rng.choice(ALLOWED[d]))
            n = max(1, int(rng.exponential(30 / dt)))
            act[t:t + n, c] = a
            if d in ('phone', 'laptop') and rng.random() < .2:
                here = not here
            present[t:t + n, c] = here
            t += n
    span = int(round(5 / dt))
    nbr = np.repeat(rng.random(bins // span + 1) < .4, span)[:bins]
    busy_base = np.where(nbr, neighbor_rate / 100, 0.02)
    rows, ap_rows = [], []
    dist = rng.uniform(2, 12, clients)
    band = ((dist > 9) | (devices == 'camera')).astype(int)  # far or 2.4-only clients on 2.4 GHz
    for t in range(bins):
        dl = np.zeros(clients)
        for c in range(clients):
            name = ACTIVITIES[act[t, c]]
            on = present[t, c]
            r_dl, r_ul = RATE[name]
            dl[c] = on * r_dl * rng.lognormal(0, .5)
            ul = on * r_ul * rng.lognormal(0, .5)
            snr = 45 - 2.5 * dist[c] - 8 * nbr[t] + rng.normal(0, 2)
            dl_bytes, ul_bytes = dl[c] * 1e6 / 8 * dt, ul * 1e6 / 8 * dt
            mpdus = int(dl_bytes / 1500)
            delay = 15 + 40 * busy_base[t] + rng.exponential(5) if on and dl_bytes > 0 else np.nan
            v = dict(present=int(on), sta_associated=int(on), activity=act[t, c] if on else 0,
                     offered_dl_bytes=dl_bytes * 1.05, offered_ul_bytes=ul_bytes * 1.05,
                     local_loss_db=dist[c] * .8, distance_m=dist[c],
                     e2e_dl_bytes=dl_bytes, e2e_ul_bytes=ul_bytes, e2e_dl_pkts=mpdus, e2e_ul_pkts=int(ul_bytes / 1500),
                     e2e_dl_delay_ms=delay, e2e_ul_delay_ms=delay, e2e_dl_lost=int(rng.poisson(.05 * nbr[t])),
                     e2e_ul_lost=0, tcp_flows=int(name in ('web', 'video', 'download', 'upload') and on),
                     tcp_srtt_ms=delay, tcp_cwnd_bytes=on * 64000, tcp_retx=int(rng.poisson(.02)),
                     ul_ppdus=int(on) * (1 + mpdus // 8), ul_rssi_dbm=-40 - 2 * dist[c] if on else np.nan,
                     ul_snr_db=snr if on else np.nan, ul_mcs=min(11, max(0, snr / 4)) if on else np.nan,
                     ul_phy_mbps=snr * 4 if on else np.nan, dl_ppdus=mpdus // 8, dl_mcs=min(11, max(0, snr / 4)) if mpdus else np.nan,
                     dl_phy_mbps=snr * 4 if mpdus else np.nan, ul_mpdus=int(ul_bytes / 1500),
                     ul_retries=int(rng.poisson(.1 * nbr[t])), dl_mpdus=mpdus, dl_retries=int(rng.poisson(.05 * mpdus)),
                     dl_airtime_ms=dl_bytes * 8 / max(snr * 4e6, 1e6) * 1e3, ul_airtime_ms=ul_bytes * 8 / 1e8 * 1e3,
                     dl_acked_bytes=dl_bytes, ul_rx_bytes=ul_bytes, dl_failed_mpdus=int(rng.poisson(.02 * mpdus)),
                     dl_dropped_mpdus=0, dl_mac_delay_ms=delay / 3 if mpdus else np.nan,
                     ap_queue_bytes=dl_bytes * rng.random(), ap_queue_pkts=mpdus // 2, ap_associated=int(on),
                     band=band[c], ap_rtt_lan_ms=delay / 2 if mpdus else np.nan, ap_rtt_wan_ms=20.0 if on and ul_bytes else np.nan,
                     ap_tcp_conns=int(on) * (1 + int(name in ('web', 'video', 'download', 'upload'))
                                             + (int(rng.integers(4, 16)) if name == 'browse' else 0)),
                     ap_udp_conns=2 * int(on) + int(name in ('call', 'gaming', 'camera')) * 2,
                     ap_active_conns=int(on) * (1 + int(dl_bytes > 0)), ap_new_conns=int(rng.poisson(.2 if name == 'browse' else .01)),
                     dl_acked_mpdus=mpdus, ap_rtt_lan_n=mpdus // 2, ap_rtt_wan_n=int(on and ul_bytes > 0))
            rows.append([round((t + 1) * dt, 3), c] + [v[k] for k in CLIENT_COLUMNS] + [v[k] for k in AUX_CLIENT_COLUMNS])
        busy = min(.95, busy_base[t] + dl.sum() / 200)
        ap = dict(present_clients=int(present[t].sum()), active_clients=int((present[t] & (act[t] > 0)).sum()),
                  neighbors_on=int(nbr[t]), waveform_on=0, associated_clients=int(present[t].sum()),
                  transmitting_clients=int((dl > .1).sum()), idle_frac=1 - busy, cca_busy_frac=busy_base[t],
                  rx_frac=(busy - busy_base[t]) / 3, tx_frac=2 * (busy - busy_base[t]) / 3,
                  obss_airtime_ms=100 * busy_base[t] * rng.random(), obss_ppdus=int(nbr[t] * 20),
                  rx_failed_ppdus=int(rng.poisson(1)), bcast_airtime_ms=.5, qdisc_bytes=0, qdisc_pkts=0, qdisc_drops=0,
                  associated_clients_24=int((present[t] & (band == 1)).sum()), idle_frac_24=.9, cca_busy_frac_24=.04,
                  rx_frac_24=.02, tx_frac_24=.04)
        ap_rows.append([round((t + 1) * dt, 3)] + [ap[k] for k in AP_COLUMNS])
    path.mkdir(parents=True, exist_ok=True)
    with (path/'client-bins.csv').open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['time_s', 'client'] + CLIENT_COLUMNS + AUX_CLIENT_COLUMNS)
        w.writerows(rows)
    with (path/'ap-bins.csv').open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['time_s'] + AP_COLUMNS)
        w.writerows(ap_rows)
    with (path/'clients.csv').open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['client', 'device'])
        w.writerows([[c, d] for c, d in enumerate(devices)])
    (path/'summary.json').write_text(json.dumps(dict(sampleIntervalMs=interval_ms)))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--runs', type=int, default=12, help='in-distribution runs (2 replicates each profile)')
    p.add_argument('--seconds', type=float, default=120)
    p.add_argument('--seed', type=int, default=7)
    p.add_argument('--interval-ms', type=int, default=100, help='trace bin length')
    args = p.parse_args()
    rng = np.random.default_rng(args.seed)
    profiles, runs = [], []
    n_profiles = max(3, args.runs // 2)
    for i in range(n_profiles):
        split = 'test' if i % 5 == 0 else 'validation' if i % 5 == 1 else 'train'
        profiles.append(dict(id=f'p{i:04d}', split=split, values={'clients.count': int(rng.integers(2, 7)),
                             'interference.neighborBss': 1, 'interference.neighborRateMbps': 10}))
    profiles.append(dict(id='ood-clients-count-12-0', split='heldout:clients.count',
                         values={'clients.count': 12, 'interference.neighborBss': 1,
                                 'interference.neighborRateMbps': 10}))
    for rep in range(2):
        for p_ in profiles:
            run_id = f"{p_['id']}-r{rep}"
            raw = args.out/'raw'/run_id
            simulate(raw, p_['values']['clients.count'], args.seconds, args.seed * 1000 + len(runs),
                     p_['values']['interference.neighborRateMbps'], args.interval_ms)
            runs.append(dict(id=run_id, profile=p_['id'], split=p_['split'], replicate=rep, rngRun=rep + 1,
                             rawDir=str(raw)))
    (args.out/'manifest.json').write_text(json.dumps(dict(profiles=profiles, runs=runs), indent=2))
    print(f'wrote {len(runs)} synthetic runs to {args.out}')


if __name__ == '__main__':
    main()

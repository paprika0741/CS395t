"""AP-centric Wi-Fi KPIs; aggregate counters before computing rates and ratios.

End-to-end fields require endpoint instrumentation and are reported separately.
NaN means unobserved, including ratios with zero attempts. No ground-truth labels
are scored. PHY failures have no per-client attribution at an AP.
"""
import csv
import math
from pathlib import Path
import numpy as np

# (name, scope, units)
METRICS = [
    ('dl_acked_mac_mbps', 'ap', 'Mbit/s'), ('ul_decoded_mac_mbps', 'ap', 'Mbit/s'),
    ('dl_retry_pct', 'ap', '%'), ('ul_decoded_retry_pct', 'ap', '%'),
    ('dl_failed_attempt_pct', 'ap', '%'), ('dl_drops_per_s', 'ap', 'MPDU/s'),
    ('dl_mac_delay_ms', 'ap', 'ms'), ('ul_snr_db', 'ap', 'dB'), ('ul_snr_client_db', 'ap', 'dB'),
    ('queue_bytes', 'ap', 'bytes'), ('busy_frac', 'ap', 'fraction'),
    ('associated_clients', 'ap', 'clients'), ('transmitting_clients', 'ap', 'clients'),
    ('obss_airtime_frac', 'ap', 'fraction'), ('rx_failed_ppdus_per_s', 'ap', 'PPDU/s'),
    ('qdisc_drops_per_s', 'ap', 'packets/s'),
    ('e2e_dl_mbps', 'endpoint', 'Mbit/s'), ('e2e_ul_mbps', 'endpoint', 'Mbit/s'),
    ('e2e_dl_delay_ms', 'endpoint', 'ms'), ('e2e_ul_delay_ms', 'endpoint', 'ms'),
    ('e2e_lost_per_s', 'endpoint', 'packets/s'),
]


def load(path):
    with Path(path).open() as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f'empty trace: {path}')
    return {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}


def ratio(n, d, factor=1):
    return factor*n/d if d > 0 else math.nan


def weighted(c, field, weight):
    valid = np.isfinite(c[field]) & (c[weight] > 0)
    return ratio(np.sum(c[field][valid]*c[weight][valid]), np.sum(c[weight][valid]))


def client_mean(c, field, weight):
    """Mean over clients of each client's weighted mean: every client counts once, so a
    change in which client sends most PPDUs does not look like a change of the radio link."""
    means = [weighted({k: v[c['client'] == client] for k, v in c.items()}, field, weight)
             for client in np.unique(c['client'])]
    means = [m for m in means if np.isfinite(m)]
    return float(np.mean(means)) if means else math.nan


def summarize(directory, cfg):
    c, a = load(directory/'client-bins.csv'), load(directory/'ap-bins.csv')
    dt = cfg['time']['sampleIntervalMs']/1000
    duration = len(a['time_s'])*dt
    times = np.unique(c['time_s'])
    if not np.allclose(times, a['time_s']) or len(c['time_s']) != len(times)*cfg['clients']['count']:
        raise ValueError('incomplete or misaligned client/AP bins')
    expected = cfg['time']['simTime'] - cfg['time']['warmUp']
    if abs(duration-expected) > dt*1.01:
        raise ValueError('incomplete measurement duration')
    total = lambda k: float(np.sum(c[k]))
    result = {}
    for direction, field in [('dl', 'dl_acked_bytes'), ('ul', 'ul_rx_bytes')]:
        result[('dl_acked_mac_mbps' if direction == 'dl' else 'ul_decoded_mac_mbps')] = total(field)*8/duration/1e6
        result['dl_retry_pct' if direction == 'dl' else 'ul_decoded_retry_pct'] = ratio(total(direction+'_retries'), total(direction+'_mpdus'), 100)
        result['e2e_'+direction+'_mbps'] = total('e2e_'+direction+'_bytes')*8/duration/1e6
        result['e2e_'+direction+'_delay_ms'] = weighted(c, 'e2e_'+direction+'_delay_ms', 'e2e_'+direction+'_pkts')
    result.update(
        dl_failed_attempt_pct=ratio(total('dl_failed_mpdus'), total('dl_mpdus'), 100),
        dl_drops_per_s=total('dl_dropped_mpdus')/duration,
        dl_mac_delay_ms=weighted(c, 'dl_mac_delay_ms', 'dl_acked_mpdus'),
        ul_snr_db=weighted(c, 'ul_snr_db', 'ul_ppdus'),
        ul_snr_client_db=client_mean(c, 'ul_snr_db', 'ul_ppdus'),
        queue_bytes=total('ap_queue_bytes')/len(times),
        busy_frac=float(np.mean(1-a['idle_frac'])),
        associated_clients=float(np.mean(a['associated_clients'])),
        transmitting_clients=float(np.mean(a['transmitting_clients'])),
        obss_airtime_frac=float(np.sum(a['obss_airtime_ms']))/1000/duration,
        rx_failed_ppdus_per_s=float(np.sum(a['rx_failed_ppdus']))/duration,
        qdisc_drops_per_s=float(np.sum(a['qdisc_drops']))/duration,
        e2e_lost_per_s=(total('e2e_dl_lost')+total('e2e_ul_lost'))/duration)
    return {k: float(v) if np.isfinite(v) else None for k, v in result.items()}

#!/usr/bin/env python3
"""Trace schema and loaders for the home-wifi scenario.

Each run directory written by scratch/home-wifi holds client-bins.csv (one row per
bin and client), ap-bins.csv (one row per bin), clients.csv, events.csv and
summary.json. Every column belongs to one group:

  label  ground truth, never a model input (presence, activity, demand, link loss)
  e2e    endpoint view of each client: delivered bytes/packets, delay, loss, TCP state
  link   wireless link seen at the AP: RSSI/SNR, MCS/PHY rate, MPDU and retry counts
  mac    AP MAC per client: airtime, acked bytes, failures, MAC delay, queue, association, band
  aprtt  lowest TCP round-trip time per bin that the AP measures passively on forwarded segments:
         AP to client (downlink data to the client's ACK), AP to server (uplink data to the server's ACK)
  flow   the AP's connection table (as a router's NAT/conntrack keeps it from packet headers): the
         client's open TCP connections and live UDP flows, those with a packet in the bin, and new ones
  ap     AP-wide channel and queue state (busy fractions, OBSS, client counts, qdisc), with the
         2.4 GHz radio's state in the *_24 columns when the AP is dual-band

Check a run directory:  python3 scripts/home-wifi/home_dataset.py --check results/home-wifi/smoke
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

CLIENT_GROUPS = {
    'label': ['present', 'sta_associated', 'activity', 'offered_dl_bytes', 'offered_ul_bytes',
              'local_loss_db', 'distance_m'],
    'e2e': ['e2e_dl_bytes', 'e2e_ul_bytes', 'e2e_dl_pkts', 'e2e_ul_pkts', 'e2e_dl_delay_ms',
            'e2e_ul_delay_ms', 'e2e_dl_lost', 'e2e_ul_lost', 'tcp_flows', 'tcp_srtt_ms',
            'tcp_cwnd_bytes', 'tcp_retx'],
    'link': ['ul_ppdus', 'ul_rssi_dbm', 'ul_snr_db', 'ul_mcs', 'ul_phy_mbps', 'dl_ppdus', 'dl_mcs',
             'dl_phy_mbps', 'ul_mpdus', 'ul_retries', 'dl_mpdus', 'dl_retries'],
    'mac': ['dl_airtime_ms', 'ul_airtime_ms', 'dl_acked_bytes', 'ul_rx_bytes', 'dl_failed_mpdus',
            'dl_dropped_mpdus', 'dl_mac_delay_ms', 'ap_queue_bytes', 'ap_queue_pkts',
            'ap_associated', 'band'],
    'aprtt': ['ap_rtt_lan_ms', 'ap_rtt_wan_ms'],
    'flow': ['ap_tcp_conns', 'ap_udp_conns', 'ap_active_conns', 'ap_new_conns'],
}
AP_GROUPS = {
    'label': ['present_clients', 'active_clients', 'neighbors_on', 'waveform_on'],
    'ap': ['associated_clients', 'transmitting_clients', 'idle_frac', 'cca_busy_frac', 'rx_frac',
           'tx_frac', 'obss_airtime_ms', 'obss_ppdus', 'rx_failed_ppdus', 'bcast_airtime_ms',
           'qdisc_bytes', 'qdisc_pkts', 'qdisc_drops', 'associated_clients_24', 'idle_frac_24',
           'cca_busy_frac_24', 'rx_frac_24', 'tx_frac_24'],
}
CLIENT_COLUMNS = [name for names in CLIENT_GROUPS.values() for name in names]
# Auxiliary per-client trace columns kept outside the fixed feature order: sample
# counts used to aggregate means correctly (MAC delay is averaged over acked MPDUs, the
# passive RTTs over their samples).
AUX_CLIENT_COLUMNS = ['dl_acked_mpdus', 'ap_rtt_lan_n', 'ap_rtt_wan_n']
AP_COLUMNS = [name for names in AP_GROUPS.values() for name in names]
ACTIVITIES = ['idle', 'web', 'video', 'call', 'gaming', 'download', 'upload', 'camera', 'browse']
DEVICES = ['phone', 'laptop', 'tv', 'console', 'camera']


def read_csv(path):
    """Return (header, rows) with every value parsed as float ('nan' allowed)."""
    with open(path, newline='') as f:
        header = next(csv.reader(f))
    rows = np.loadtxt(path, delimiter=',', skiprows=1, ndmin=2, dtype=np.float64)
    return header, rows.reshape(-1, len(header))


def load_run(run_dir):
    """Load one run as arrays in schema order.

    Returns a dict with time_s (T,), client (T, C, len(CLIENT_COLUMNS)),
    ap (T, len(AP_COLUMNS)), device (C,) indices into DEVICES and interval_s.
    """
    run_dir = Path(run_dir)
    header, rows = read_csv(run_dir/'client-bins.csv')
    missing = set(['time_s', 'client'] + CLIENT_COLUMNS) - set(header)
    if missing:
        raise ValueError(f'{run_dir}: client-bins.csv lacks {sorted(missing)}')
    clients = int(rows[:, header.index('client')].max()) + 1 if len(rows) else 0
    if clients == 0 or len(rows) % clients:
        raise ValueError(f'{run_dir}: client-bins.csv is empty or has incomplete bins')
    bins = len(rows) // clients
    order = [header.index(name) for name in CLIENT_COLUMNS]
    client = rows[:, order].reshape(bins, clients, len(CLIENT_COLUMNS))
    if not np.array_equal(rows[:, header.index('client')].reshape(bins, clients),
                          np.tile(np.arange(clients), (bins, 1))):
        raise ValueError(f'{run_dir}: client rows are not in bin/client order')

    ap_header, ap_rows = read_csv(run_dir/'ap-bins.csv')
    missing = set(['time_s'] + AP_COLUMNS) - set(ap_header)
    if missing:
        raise ValueError(f'{run_dir}: ap-bins.csv lacks {sorted(missing)}')
    if len(ap_rows) != bins:
        raise ValueError(f'{run_dir}: {len(ap_rows)} AP bins but {bins} client bins')
    time_s = ap_rows[:, ap_header.index('time_s')]
    if not np.array_equal(time_s, rows[::clients, header.index('time_s')]):
        raise ValueError(f'{run_dir}: AP and client bin times differ')
    ap = ap_rows[:, [ap_header.index(name) for name in AP_COLUMNS]]

    with open(run_dir/'clients.csv', newline='') as f:
        device = np.array([DEVICES.index(row['device']) for row in csv.DictReader(f)])
    summary = json.loads((run_dir/'summary.json').read_text())
    result = dict(time_s=time_s, client=client.astype(np.float32), ap=ap.astype(np.float32),
                  device=device, interval_s=summary['sampleIntervalMs'] / 1000.0)
    # Traces written before dl_acked_mpdus existed simply lack client_aux.
    if all(name in header for name in AUX_CLIENT_COLUMNS):
        aux = rows[:, [header.index(name) for name in AUX_CLIENT_COLUMNS]]
        result['client_aux'] = aux.reshape(bins, clients, len(AUX_CLIENT_COLUMNS)).astype(np.float32)
    return result


def check_run(run_dir):
    """Validate one run directory and print a short summary; raise on inconsistent traces."""
    run = load_run(run_dir)
    ap = run['ap']
    fractions = ap[:, [AP_COLUMNS.index(c) for c in ('idle_frac', 'cca_busy_frac', 'rx_frac', 'tx_frac')]]
    total = fractions.sum(axis=1)
    if np.abs(total - 1).max() > 1e-3:
        raise ValueError(f'{run_dir}: PHY state fractions sum to {total.min():.4f}..{total.max():.4f}')
    band24 = ap[:, [AP_COLUMNS.index(c + '_24') for c in ('idle_frac', 'cca_busy_frac', 'rx_frac', 'tx_frac')]]
    if np.isfinite(band24).all() and np.abs(band24.sum(axis=1) - 1).max() > 1e-3:
        raise ValueError(f'{run_dir}: 2.4 GHz PHY state fractions do not sum to 1')
    client = run['client']
    dl_mbps = client[..., CLIENT_COLUMNS.index('e2e_dl_bytes')] * 8 / run['interval_s'] / 1e6
    present = client[..., CLIENT_COLUMNS.index('present')]
    if np.any(client[..., CLIENT_COLUMNS.index('e2e_dl_delay_ms')] < 0):
        raise ValueError(f'{run_dir}: negative end-to-end delay')
    print(f"{run_dir}: {client.shape[0]} bins x {client.shape[1]} clients, "
          f"devices={[DEVICES[d] for d in run['device']]}, mean present={present.mean():.2f}, "
          f"mean DL={dl_mbps.sum(axis=1).mean():.2f} Mbit/s, busy={1 - fractions[:, 0].mean():.2f}")
    return run


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--check', nargs='+', type=Path, required=True, metavar='RUN_DIR')
    for run_dir in parser.parse_args().check:
        check_run(run_dir)


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Replay traces of real video calls for the home Wi-Fi 'call' activity.

Source: the Purdue Video Conferencing Application dataset (Cherian, Prasad, Fahmy, PAM 2026,
https://www.cs.purdue.edu/homes/fahmy/datasets/VCAPurdue/, pam2026.zip): tcpdump packet
records of Zoom, Microsoft Teams, Google Meet and Cisco Webex calls through a shaped link.
Only the 10 Mbit/s, 1024-packet-buffer runs are used; no app needs that much, so the calls
are not network limited.

The measured laptop received the remote party's video and sent no camera video of its own, so
both directions of a simulated call replay received media: the downlink and the uplink use the
inbound media of two different sessions of the same app (a two-person call is roughly
symmetric). A trace is every UDP packet from the call's media server in a window that skips
the first --skip seconds (call set-up), as gap_s,payload_bytes (IP length minus 28 bytes of
IPv4 and UDP headers).

  python3 scripts/home-wifi/workloads/call_traces.py --dataset <unzipped pam2026> \
      --out scratch/home-wifi/traces
"""
import argparse
import collections
import csv
from pathlib import Path

APPS = {'zoom': 'Zoom', 'teams': 'MicrosoftTeams', 'meet': 'GoogleMeet', 'webex': 'CiscoWebex'}


def media(path, skip, length):
    rows = list(csv.DictReader(path.open()))
    by_server = collections.Counter()
    for r in rows:
        if r['protocol'] == '17':
            by_server[r['src']] += int(r['size'])
    server = by_server.most_common(1)[0][0]
    t0 = float(rows[0]['time']) + skip
    packets = [(float(r['time']), int(r['size']) - 28) for r in rows
               if r['protocol'] == '17' and r['src'] == server and t0 <= float(r['time']) < t0 + length]
    packets = [(t, b) for t, b in packets if b > 0]
    return server, packets


def write(packets, path):
    with path.open('w', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(['gap_s', 'payload_bytes'])
        previous = packets[0][0]
        for t, b in packets:
            w.writerow([f'{t - previous:.6f}', b])
            previous = t


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--dataset', type=Path, required=True, help='unzipped pam2026 directory')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--skip', type=float, default=20.0)
    p.add_argument('--length', type=float, default=120.0)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    summary = []
    for name, folder in APPS.items():
        runs = sorted((args.dataset/folder/'ConstantBandwidth').glob(f'*ConstantBandwidth_10_1024_*'))
        runs = [r for r in runs if (r/'inbound_traffic_buffer_in.csv').exists()]
        if len(runs) < 2:
            raise SystemExit(f'{name}: need two 10 Mbit/s sessions, found {len(runs)}')
        for direction, run in (('dl', runs[0]), ('ul', runs[1])):
            server, packets = media(run/'inbound_traffic_buffer_in.csv', args.skip, args.length)
            span = packets[-1][0] - packets[0][0]
            rate = sum(b for _, b in packets) * 8 / span / 1e6
            write(packets, args.out/f'call-{name}-{direction}.csv')
            summary.append((name, direction, run.name, len(packets), span, rate))
            print(f'{name} {direction}: {run.name}, {len(packets)} packets over {span:.0f} s, '
                  f'{rate:.2f} Mbit/s payload, {len(packets) / span:.0f} packets/s')


if __name__ == '__main__':
    main()

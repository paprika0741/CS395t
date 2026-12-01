#!/usr/bin/env python3
"""Replay traces of real smart cameras for the home Wi-Fi 'camera' activity.

Source: the UNSW smart-home testbed traces (Sivanathan et al., IEEE TMC 2018,
https://iotanalytics.unsw.edu.au/iottraces.html, MIT-0): daily pcap/pcapng captures of the
whole testbed (device MACs in resources/List_Of_Devices.txt); per-device files named
<Device>_<mac>.pcap, as in UNSW-IoTraffic, also work. For each camera the script keeps the
packets it sent to the Internet (source MAC = the camera, destination not private) and writes
the busiest --minutes window by bytes as gap_s,payload_bytes (IP length minus 28).
Cameras upload over TCP/TLS as well as UDP; the simulator replays every packet as UDP with the
recorded size and timing, so the upload rate and burst pattern are kept but not TCP's
congestion response.

  python3 scripts/home-wifi/workloads/camera_traces.py --pcap-dir <unzipped pcaps> \
      --camera netatmo=NetatmoWelcome_70ee50xxxxxx.pcap ... --out scratch/home-wifi/traces
"""
import argparse
import ipaddress
import re
import struct
from pathlib import Path


def frames(path):
    """(time_s, Ethernet frame) of a classic pcap or a pcapng file."""
    with open(path, 'rb') as f:
        magic = f.read(4)
        f.seek(0)
        if magic == b'\x0a\x0d\x0d\x0a':
            yield from _pcapng(f, path)
        else:
            yield from _pcap(f, path)


def _pcap(f, path):
    header = f.read(24)
    magic = header[:4]
    if magic in (b'\xd4\xc3\xb2\xa1', b'\x4d\x3c\xb2\xa1'):
        endian = '<'
    elif magic in (b'\xa1\xb2\xc3\xd4', b'\xa1\xb2\x3c\x4d'):
        endian = '>'
    else:
        raise SystemExit(f'{path}: neither pcap nor pcapng')
    nano = magic in (b'\x4d\x3c\xb2\xa1', b'\xa1\xb2\x3c\x4d')
    if struct.unpack(endian + 'I', header[20:24])[0] != 1:
        raise SystemExit(f'{path}: expected Ethernet link type')
    record = struct.Struct(endian + 'IIII')
    while len(head := f.read(16)) == 16:
        sec, frac, captured, _ = record.unpack(head)
        yield sec + frac / (1e9 if nano else 1e6), f.read(captured)


def _pcapng(f, path):
    """Section header, interface description and enhanced/simple packet blocks."""
    endian, interfaces = '<', []
    while len(head := f.read(8)) == 8:
        kind = struct.unpack(endian + 'I', head[:4])[0]
        if kind == 0x0A0D0D0A:  # section header: byte order from its magic
            endian = '<' if f.read(4) == b'\x4d\x3c\x2b\x1a' else '>'
            length = struct.unpack(endian + 'I', head[4:8])[0]
            f.seek(length - 12, 1)
            interfaces = []
            continue
        length = struct.unpack(endian + 'I', head[4:8])[0]
        body = f.read(length - 8)
        if kind == 1:  # interface description: link type and timestamp resolution option
            linktype = struct.unpack(endian + 'H', body[:2])[0]
            resolution, i = 1e-6, 8
            while i + 4 <= len(body) - 4:
                code, size = struct.unpack(endian + 'HH', body[i:i + 4])
                if code == 0:
                    break
                if code == 9:
                    value = body[i + 4]
                    resolution = 2.0 ** -(value & 0x7F) if value & 0x80 else 10.0 ** -value
                i += 4 + (size + 3) // 4 * 4
            interfaces.append((linktype, resolution))
        elif kind == 6:  # enhanced packet
            iface, high, low, captured = struct.unpack(endian + 'IIII', body[:16])
            linktype, resolution = interfaces[iface]
            if linktype != 1:
                raise SystemExit(f'{path}: expected Ethernet link type')
            yield ((high << 32) | low) * resolution, body[20:20 + captured]


def packets(path):
    """(time_s, src_mac, dst_ip, ip_length) of the IPv4 packets of an Ethernet capture."""
    for t, frame in frames(path):
        if len(frame) < 34:
            continue
        ethertype = struct.unpack('>H', frame[12:14])[0]
        offset = 14
        if ethertype == 0x8100:  # VLAN tag
            ethertype = struct.unpack('>H', frame[16:18])[0]
            offset = 18
        if ethertype != 0x0800 or len(frame) < offset + 20:
            continue
        ip = frame[offset:offset + 20]
        yield t, frame[6:12].hex(':'), ipaddress.IPv4Address(ip[16:20]), struct.unpack('>H', ip[2:4])[0]


def uploads(path, macs):
    """Per MAC: (time, payload bytes) of packets it sent to non-private addresses. One pass."""
    sent = {mac: [] for mac in macs}
    for t, src, dst, length in packets(path):
        if src in sent and length > 28 and not (dst.is_private or dst.is_multicast):
            sent[src].append((t, length - 28))
    return sent


def busiest(packets, seconds):
    best, j, total, start = (0, 0, 0), 0, 0, 0
    for i, (t, b) in enumerate(packets):
        total += b
        while packets[j][0] < t - seconds:
            total -= packets[j][1]
            j += 1
        if total > best[0]:
            best = (total, j, i)
    return packets[best[1]:best[2] + 1]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--pcap-dir', type=Path, required=True)
    p.add_argument('--camera', nargs='+', required=True, help='name=file.pcap[@mac]')
    p.add_argument('--minutes', type=float, default=10.0)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cameras = []
    for spec in args.camera:
        name, _, rest = spec.partition('=')
        file, _, mac = rest.partition('@')
        if not mac:  # UNSW-IoTraffic files are named <Device>_<mac without colons>.pcap
            m = re.search(r'_([0-9a-f]{12})\.pcap$', file)
            if not m:
                raise SystemExit(f'{spec}: give the camera MAC as name=file@mac')
            mac = ':'.join(m.group(1)[i:i + 2] for i in range(0, 12, 2))
        cameras.append((name, file, mac.lower()))
    by_file = {}
    for name, file, mac in cameras:
        by_file.setdefault(file, set()).add(mac)
    sent = {}
    for file, macs in by_file.items():
        for mac, rows in uploads(args.pcap_dir/file, macs).items():
            sent[file, mac] = rows
    for name, file, mac in cameras:
        rows = sent[file, mac]
        if not rows:
            print(f'{name}: no upload packets from {mac}; skipped')
            continue
        window = busiest(rows, args.minutes * 60)
        span = window[-1][0] - window[0][0]
        with (args.out/f'camera-{name}-ul.csv').open('w') as f:
            f.write('gap_s,payload_bytes\n')
            previous = window[0][0]
            for t, b in window:
                f.write(f'{t - previous:.6f},{b}\n')
                previous = t
        rate = sum(b for _, b in window) * 8 / max(span, 1e-9) / 1e6
        whole = sum(b for _, b in rows) * 8 / max(rows[-1][0] - rows[0][0], 1e-9) / 1e6
        print(f'{name}: {mac}, {len(window)} packets over {span:.0f} s, {rate:.3f} Mbit/s '
              f'(whole capture {whole:.4f} Mbit/s, {len(rows)} packets)')

if __name__ == '__main__':
    main()

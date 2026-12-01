#!/usr/bin/env python3
"""Per-segment sizes of a real DASH bitrate ladder for the home Wi-Fi video model.

Source: the ITEC multi-codec DASH dataset (Zabrovskiy, Feldmann, Timmerer, ACM MMSys 2018,
http://ftp.itec.aau.at/datasets/mmsys18/): ten 60 s 4K sequences, AVC (x264) at 19 bitrates
from 256x144 / 0.1 Mbit/s to 3840x2160 / 19 Mbit/s, 4 s segments. Only segment sizes are
read (HTTP HEAD), no video content is downloaded or stored.

  python3 scripts/home-wifi/workloads/video_segments.py --out scratch/home-wifi/traces/video-segments.csv
"""
import argparse
import concurrent.futures as cf
import csv
import re
import urllib.request
from pathlib import Path

BASE = 'http://ftp.itec.aau.at/datasets/mmsys18'
TITLES = ['BBB', 'Beauty', 'DrivingPOV', 'HoneyBee', 'Jockey', 'ReadySetGo', 'Sintel', 'TearsOfSteel',
          'WindAndNature', 'YachtRide']


def get(url, method='GET'):
    request = urllib.request.Request(url, method=method, headers={'User-Agent': 'research-dataset-client'})
    with urllib.request.urlopen(request, timeout=60) as response:
        return response if method == 'HEAD' else response.read().decode()


def size(url):
    for _ in range(3):
        try:
            return int(get(url, 'HEAD').headers['Content-Length'])
        except Exception:  # noqa: BLE001 - retry transient errors
            pass
    raise RuntimeError(url)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    jobs = []
    for title in TITLES:
        root = f'{BASE}/{title}/{title}_4sec'
        mpd = get(f'{root}/multi-codec.mpd')
        avc = mpd[mpd.index('<BaseURL>x264/</BaseURL>'):]
        avc = avc[:avc.index('</AdaptationSet>')]
        duration = re.search(r'mediaPresentationDuration="PT0H(\d+)M([\d.]+)S"', mpd)
        seconds = int(duration.group(1)) * 60 + float(duration.group(2))
        for rung, rep in enumerate(re.finditer(
                r'<Representation[^>]*width="(\d+)" height="(\d+)"[^>]*bandwidth="(\d+)"[^>]*>\s*'
                r'<SegmentTemplate media="([^"]+)"[^>]*duration="(\d+)"', avc)):
            width, height, bandwidth, media, seg = rep.groups()
            count = round(seconds / (int(seg) / 90000))
            for n in range(1, count + 1):
                jobs.append((title, rung, int(width), int(height), int(bandwidth), n,
                             f"{root}/x264/{media.replace('$Number$', str(n))}"))
    with cf.ThreadPoolExecutor(16) as pool:
        sizes = list(pool.map(lambda j: size(j[-1]), jobs))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('w', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(['title', 'rung', 'width', 'height', 'declared_bps', 'segment', 'bytes'])
        for job, b in zip(jobs, sizes):
            w.writerow([*job[:-1], b])
    print(f'{len(jobs)} segments of {len(TITLES)} titles -> {args.out}')


if __name__ == '__main__':
    main()

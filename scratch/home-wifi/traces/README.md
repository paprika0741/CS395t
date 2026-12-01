# Recorded workloads

The home Wi-Fi scenario reads these files when `traffic.traceDir` points here (the default
config and the campaign design do). With `traffic.traceDir` empty, every activity uses the
synthetic generator in `home-client.cc` instead. Each file is derived by a script in
`scripts/home-wifi/workloads/`; only sizes and timings are kept, no media or payload.

| Activity | File(s) | Source | What is real |
|---|---|---|---|
| Video | `video-segments.csv` | ITEC multi-codec DASH dataset (Zabrovskiy, Feldmann, Timmerer, ACM MMSys 2018), <http://ftp.itec.aau.at/datasets/mmsys18/> | Per-segment sizes of ten 4K titles, AVC, 4 s segments, 19-rung ladder from 256x144 / 0.1 Mbit/s to 3840x2160 / 19 Mbit/s (1,520 segments, read with HTTP HEAD) |
| Call | `call-{zoom,teams,meet,webex}-{dl,ul}.csv` | Purdue Video Conferencing Application dataset (Cherian, Prasad, Fahmy, PAM 2026), <https://www.cs.purdue.edu/homes/fahmy/datasets/VCAPurdue/> | Packet sizes and gaps of the media flows of real Zoom, Teams, Meet and Webex calls, 10 Mbit/s unconstrained runs, about 100–120 s each |
| Camera | `camera-{tplink,netatmo,dropcam}-ul.csv` | UNSW IoT testbed traces (Sivanathan et al., IEEE TMC 2018), <https://iotanalytics.unsw.edu.au/iottraces.html>, MIT-0 | Packet sizes and gaps of each camera's uploads to the Internet in its busiest 10 minutes: TP-Link Day/Night cloud camera 0.45 Mbit/s (2016-09-28), Netatmo Welcome 0.08 Mbit/s (2016-09-29), Dropcam 0.03 Mbit/s (2016-09-28) |
| Web | (parameters) | HTTP Archive Web Almanac 2025, page weight chapter | Lognormal page weight fitted to the mobile/desktop percentiles: median 2,285 KB, σ 1.07 |
| Gaming | (parameters) | Habibi Gharakheili et al., PAM 2022 (ten popular online games, Fortnite example) | 30 packets/s down, 35 up; packet sizes (300/120 B) remain assumptions |

How each is used:

* **Video.** A session plays a random title from a random segment. Before each segment
  request the client picks the highest rung its screen shows (phones up to 1080p, laptops
  1440p, TVs and consoles 2160p) whose declared bitrate is at most 0.85 × the harmonic mean
  of the last three segment download rates (2 Mbit/s before the first): the rate rule of
  dash.js. The buffer model (request when the buffer is below 20 s) is unchanged. Segment
  bytes are multiplied by `clients.loadScale`.
* **Call.** A session picks one app; the downlink replays `-dl`, the uplink `-ul`. The Purdue
  laptop only received video, so both files are received media, from two different sessions
  of the same app (a two-person call is roughly symmetric). Each source starts at a random
  packet and loops; `clients.loadScale` shortens the gaps.
* **Camera.** A camera picks one of the three recordings and replays it as UDP uplink with
  the recorded sizes and gaps (looped). Cameras that upload over TCP/TLS keep their rate and
  bursts but not TCP's congestion response. These 2016 cameras are event-driven: over whole
  days they upload 1–4 kbit/s on average, and the busiest windows used here are 0.03–0.45
  Mbit/s, far below the synthetic model's continuous 2 Mbit/s. A camera-heavy household is
  therefore a light uplink load. Samsung SmartCam, Insteon, Withings and a second Dropcam in the
  same captures sent almost nothing and are not used.

Licenses: the UNSW testbed traces are MIT-0. The ITEC and Purdue pages state no license; only
derived sizes and timings are stored here, for research use, with the citations above.
Regenerate with:

```bash
python3 scripts/home-wifi/workloads/video_segments.py --out scratch/home-wifi/traces/video-segments.csv
python3 scripts/home-wifi/workloads/call_traces.py --dataset <unzipped pam2026> --out scratch/home-wifi/traces
# UNSW daily captures: https://iotanalytics.unsw.edu.au/iottestbed/pcap/16-09-28.tar.gz (and 16-09-29)
python3 scripts/home-wifi/workloads/camera_traces.py --pcap-dir <unpacked captures> --minutes 10 \
    --camera tplink=16-09-28.pcap@f4:f2:6d:93:51:f1 dropcam=16-09-28.pcap@30:8c:fb:2f:e4:b2 \
    --out scratch/home-wifi/traces
python3 scripts/home-wifi/workloads/camera_traces.py --pcap-dir <unpacked captures> --minutes 10 \
    --camera netatmo=16-09-29.pcap@70:ee:50:18:34:43 --out scratch/home-wifi/traces
```

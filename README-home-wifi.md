# Shared home Wi-Fi simulation

An ns-3.48 scenario and data pipeline for *Predicting Network State in Shared Home
Wi-Fi Networks*: one home access point (AP) serves clients that arrive, leave and
change what they are doing. The AP observes traffic, per-client link quality, MAC
behavior and channel state. The goal is a dataset for forecasting the joint AP state.
This is separate from the satellite scenario described in [README.md](README.md).

```text
server ==WAN (p2p)== AP / home router ~~ 802.11ax ~~ phones, laptops, TVs, consoles, cameras
                       ~~ same channel ~~ neighbor apartments' BSSs, optional non-Wi-Fi interferer
```

| Path | Contents |
|---|---|
| [`scratch/home-wifi/`](scratch/home-wifi/) | ns-3 scenario (`home-wifi.cc`) and its JSON configs |
| [`scripts/home-wifi/`](scripts/home-wifi/) | setup, campaign runner, dataset builder, baselines (numpy only) |
| `results/home-wifi/` | all generated traces and datasets (ignored by Git) |

## What is simulated

**Network.** One AP at the center of a rectangular home, 802.11ax at 5 GHz with a
20 MHz channel and 2 spatial streams by default (`80211ac`/`80211n`, 2.4 GHz and
40/80/160 MHz are configurable). Minstrel-HT rate adaptation, Spectrum PHY. The AP
routes to a server over a WAN link (500 Mbit/s, 10 ms one way). Hosts use TCP CUBIC
with 4 MiB socket buffers. The AP keeps ns-3's default queueing: an `mq` root with
FQ-CoDel children above per-station Wi-Fi MAC queues of 500 packets.

**Clients.** Each client draws a device type from `clients.deviceMix`. The type sets
which activities it performs, and a hidden semi-Markov process switches between them
with exponential dwell times. These activities are the latent user patterns to predict.

| Activity | Traffic |
|---|---|
| idle | keepalives only (small UDP both ways, Poisson, mean 2 s) |
| web | TCP downlink pages, lognormal size (median 1.2 MB), exponential think time (6 s) |
| video | TCP downlink 4 s segments at 2–12 Mbit/s; buffer-based: start-up burst, then ON/OFF at a 20 s buffer |
| call | UDP video call, 1.5 Mbit/s each way, 30 frames/s |
| gaming | UDP 60 Hz ticks, 300 B down / 120 B up |
| download / upload | backlogged TCP bulk transfer |
| camera | UDP uplink video, 2 Mbit/s at 15 frames/s (camera devices only) |

Phones and laptops churn: they stay for an exponential time (`churn.meanPresentS`),
then send a Disassociation frame and switch the radio off. They return after
`churn.meanAbsentS` (at least 3 s) and re-associate. ns-3 stations never send that
frame themselves; without it the AP's station list would never shrink. If
interference prevents its delivery, the AP keeps a stale association, as real APs
do after an ungraceful leave. With `mobility.enabled`, phones and laptops walk
between random points in the home.

**Channel.** Log-distance loss (exponent 3, 46.7 dB at 1 m), plus per-client local
loss from three sources: interior walls crossed (a function of distance, so walking
clients cross walls), Ornstein-Uhlenbeck shadowing (σ 3 dB, τ 10 s) and Poisson
blockage events (1/min, 4 s, 10 dB). Nakagami-m per-frame fading (m = 3) comes last.
Neighbor apartments add a boundary wall loss.

**Interference.** `interference.neighborBss` co-channel neighbor BSSs, 15 m away
behind a 12 dB wall, whose downlink load switches on and off (exponential 20 s ON /
40 s OFF). An optional microwave-like waveform interferer on the Wi-Fi channel runs
16.7 ms periods at 50 % duty and also switches on and off.

All of these are knobs in [`config/config.json`](scratch/home-wifi/config/config.json),
whose values equal the built-in defaults. A config may give any subset of keys, and
unknown keys abort the run.

## Setup and a single run

The scenario needs ns-3.48 with the repository's ns-3 patch, but not 5G-LENA. The setup
script reuses `ns-3-dev/` when [`scripts/setup.sh`](scripts/setup.sh) already created it,
otherwise clones it. It links the scenario, builds only `home-wifi`, and runs and checks
the 30 s smoke config:

```bash
bash scripts/home-wifi/setup.sh
```

Run one configuration from the ns-3 directory. Traces go to `results/home-wifi/<output.prefix>/`
unless `--outDir` is given, and `--RngRun` selects the replicate:

```bash
cd ns-3-dev
./ns3 run "home-wifi --config=scratch/home-wifi/config/config.json --RngRun=2"
```

The default run (300 s, 6 clients, one neighbor) takes about 1.3–1.5 s of wall time per
simulated second on one core. Cost is driven by packet rate. The Yans PHY
(`wifi.phyModel: "yans"`) is about 25 % faster but cannot carry the waveform interferer.

The scenario reuses the JSON reader in `scratch/sat-bs-handset/common/json.cc`, so
keep that file when changing the satellite scenario.

## Campaigns

[`run_campaign.py`](scripts/home-wifi/run_campaign.py) draws profiles from
[`design.json`](scripts/home-wifi/design.json). Each profile takes one train value per
knob: client count, device mix, home size, load and activity time scale, churn, wall
loss, shadowing, blockage, neighbors and their load and wall, waveform, WAN rate.
Held-out profiles set one knob to a value never used in training: 12 clients, the
camera-heavy `smart-home` mix, a large house, or an 80 Mbit/s neighbor. Each profile
runs with matched RNG replicates.

```bash
python3 scripts/home-wifi/run_campaign.py --preset full --describe       # plan only, writes nothing
python3 scripts/home-wifi/run_campaign.py --preset pilot --jobs 16       # results/home-wifi/pilot
```

| Preset | Profiles | Replicates | Sim time | Held-out profiles per value |
|---|---|---|---|---|
| smoke | 2 | 1 | 30 s | 0 |
| pilot | 24 (+4 held-out) | 2 | 120 s | 1 |
| full | 300 (+16 held-out) | 3 | 300 s | 4 |

Repeat the command to resume: completed runs are kept and the saved plan in
`manifest.json` is reused. A changed scenario source, binary or config is rejected; use
`--clean` (deletes only this campaign's own files) or a new `--out-dir`.
`--profiles`, `--replicates`, `--sim-time` and `--design-seed` override the preset.
Each campaign directory holds `manifest.json`, `configs/`, `logs/` and `raw/<run-id>/`.

## Dataset

```bash
python3 scripts/home-wifi/build_dataset.py --campaign results/home-wifi/pilot --jobs 8
```

This writes `dataset/runs/<run-id>.npz` with `client` (T, C, 41) and `ap` (T, 17) in
fixed column order, plus `time_s` and `device`. `dataset/index.json` records each
column's group, every run's split, and the knob values of every profile. Windows of
any history length and horizon can be cut from these arrays, but never across runs.

Splits are by profile, so all replicates of a profile stay together:
`train`/`validation`/`test` (70/10/20 % of in-distribution profiles) and one
`heldout:<knob>` split per held-out knob.

## Baselines

```bash
python3 scripts/home-wifi/baselines.py --dataset results/home-wifi/pilot/dataset
```

The script runs the last-value, EWMA (α chosen on train), history-mean and AR(10)
predictors. Targets are per-client DL/UL throughput, end-to-end and MAC delay,
AP queue and UL SNR, plus AP busy fraction and total DL throughput. Horizons are
1/5/10/30/50 bins, after a 0.5 s trailing mean (`--smooth`). It reports MAE, MASE
(relative to last-value), precision/recall of throughput drops and delay spikes, and
F1 for "client active at t+h" against the AP-visible traffic of the last second. Each
metric is the mean ± std over RNG replicates, on `test` and every held-out split.
Output: `dataset/baselines/report.{json,md}`.

## Trace columns

A run directory holds `client-bins.csv` (one row per bin and client), `ap-bins.csv`
(one row per bin), `clients.csv` (device, MAC, IP, position), `events.csv` (arrivals,
departures, associations, activity changes, interferer switching) and `summary.json`.
Bins are 100 ms, measured from `time.warmUp`. `time_s` is the bin's end, and counts
cover that bin. A mean with no samples is `nan`.

The groups follow the proposal's observation tiers: end-to-end → wireless link →
cross-client (the same columns of all other clients) → full AP (MAC and AP-wide).
`label` columns are ground truth and must not be model inputs.

| Group | Client columns |
|---|---|
| label | `present` (radio on, at home), `sta_associated` (STA's view), `activity` (0 idle, 1 web, 2 video, 3 call, 4 gaming, 5 download, 6 upload, 7 camera), `offered_dl_bytes`/`offered_ul_bytes` (bytes the applications requested), `local_loss_db` (walls + shadowing + blockage), `distance_m` |
| e2e | `e2e_{dl,ul}_{bytes,pkts}` delivered to the receiver (IP level, includes TCP ACKs), `e2e_{dl,ul}_delay_ms` mean one-way delay (includes the WAN), `e2e_{dl,ul}_lost` packets declared lost in the bin (dropped, or undelivered 2 s after last seen), `tcp_flows`, `tcp_srtt_ms` (mean sender SRTT), `tcp_cwnd_bytes` (sum), `tcp_retx` |
| link | `ul_ppdus` frames the AP decoded from the client (incl. Block Acks), `ul_rssi_dbm`/`ul_snr_db` (mean over them; SNR includes interference), `{ul,dl}_mcs`/`{ul,dl}_phy_mbps` (data PPDUs), `{ul,dl}_mpdus` and `{ul,dl}_retries` (data MPDUs with the Retry bit), `dl_ppdus` |
| mac | `{dl,ul}_airtime_ms`, `dl_acked_bytes`, `ul_rx_bytes`, `dl_failed_mpdus` (no Ack / BA-negative), `dl_dropped_mpdus`, `dl_mac_delay_ms` (enqueue to Ack at the AP), `ap_queue_{bytes,pkts}` (AP MAC queue to this client, sampled at bin end), `ap_associated` (AP's station list) |

| Group | AP columns |
|---|---|
| label | `present_clients`, `active_clients` (present and not idle), `neighbors_on`, `waveform_on` |
| ap | `associated_clients`, `transmitting_clients` (any data MPDU), `idle_frac`/`cca_busy_frac`/`rx_frac`/`tx_frac` (AP PHY state, sum to 1), `obss_airtime_ms`/`obss_ppdus` (decoded frames of other BSSs), `rx_failed_ppdus`, `bcast_airtime_ms` (beacons), `qdisc_{bytes,pkts}` and `qdisc_drops` (AP queue disc) |

## Limitations

- Single AP and channel; no OFDMA/MU-MIMO scheduler, no band steering or roaming.
- Traffic models are parametric stand-ins for real applications. There is no ABR
  bitrate adaptation, and the video bitrate is fixed per session.
- Fading is i.i.d. per frame, with no Doppler. Walls are counted from distance, not
  from a floor plan.
- The AP never ages out a station whose Disassociation frame was lost; it stays
  associated until the client returns.
- `e2e_*_lost` is counted when a loss is detected, up to 2 s after the packet was sent.
- Ground-truth demand (`offered_*`) counts a whole web page or video segment when it is
  requested, and backlogged transfers as the socket accepts data.

## Controlled knob sweeps

See [experiments/knob-sweep](experiments/knob-sweep/README.md) for one-factor,
matched-seed sensitivity sweeps and AP-centric scoring. This replaces the former
satellite knob-sweep entry point. `client-bins.csv` additionally includes
`dl_acked_mpdus`, the sample count for correctly aggregating MAC delay; it is
auxiliary trace metadata and does not change the dataset feature order.

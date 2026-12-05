# Predicting Network State in Shared Home Wi-Fi Networks

CS 395T course project ([proposal](docs/proposal.pdf)). An ns-3.48 scenario and data
pipeline in which one home access point (AP) serves clients that arrive, leave and
change what they are doing. The AP observes traffic, per-client link quality, MAC
behavior and channel state. On the resulting dataset we train and compare forecasters
of the joint AP state, including a joint Wi-Fi UNUM model of all clients at once.

The tokenizer, the UNUM-style models and their loss are adapted from our earlier
satellite (LEO relay) UNUM study, which is not part of this repository.

```text
server ==WAN (p2p)== AP / home router ~~ 802.11ax ~~ phones, laptops, TVs, consoles, cameras
                       ~~ same channel ~~ neighbor apartments' BSSs, optional non-Wi-Fi interferer
```

| Path | Contents |
|---|---|
| [`scratch/home-wifi/`](scratch/home-wifi/) | ns-3 scenario (`home-wifi.cc`), its JSON configs and recorded workload traces |
| [`patches/ns-3.48.patch`](patches/ns-3.48.patch) | ns-3.48 fixes the scenario needs (Wi-Fi OFDMA scheduler, PHY, TCP persist timer) |
| [`scripts/home-wifi/`](scripts/home-wifi/) | setup, campaign runner, dataset builder, tokenizer, classical baselines |
| [`scripts/models/`](scripts/models/) | forecasters (flat UNUM, MLP, LSTM, Wi-Fi UNUM), trainer, embedding probes, report aggregation |
| [`experiments/knob-sweep/`](experiments/knob-sweep/) | one-factor sensitivity sweeps of the scenario and their results |
| [`experiments/home-unum/`](experiments/home-unum/) | the study's job matrix (E1–E10) and its tests |
| [`scripts/tacc/`](scripts/tacc/), [`scripts/genai/`](scripts/genai/), [`scripts/cloud/`](scripts/cloud/) | launchers for TACC, UT GenAI-ECE GPUs and GCP |
| [`docs/`](docs/) | proposal, study design ([unum-study.md](docs/home-wifi/unum-study.md)), GPU run guide ([run-10ms.md](docs/home-wifi/run-10ms.md)), bug-fix notes, knob-sweep slides |
| `results/home-wifi/` | all generated traces and datasets (ignored by Git) |

Python 3.10+ with `pip install -r requirements.txt` (numpy, matplotlib, PyTorch). The
tests run without ns-3 or a GPU:

```bash
python3 -m unittest discover -s experiments/home-unum -p 'test_*.py'
python3 -m unittest discover -s experiments/knob-sweep -p 'test_*.py'
```

## What is simulated

**Network.** One AP at the center of a rectangular home, 802.11ax at 5 GHz with a
20 MHz channel and 2 spatial streams by default (`80211ac`/`80211n`, 2.4 GHz and
40/80/160 MHz are configurable). Minstrel-HT rate adaptation, Spectrum PHY. The AP
routes to a server over a WAN link (500 Mbit/s, 10 ms one way). Hosts use TCP CUBIC
with 4 MiB socket buffers and Linux's 40 ms delayed-ACK timeout. The AP keeps ns-3's
default queueing: an `mq` root with FQ-CoDel children above per-station Wi-Fi MAC
queues of 500 packets.

* **OFDMA** (`wifi.ofdma`, default `dl`): the home AP runs ns-3's round-robin multi-user
  scheduler, so downlink frames to up to four clients share one HE MU PPDU on separate
  resource units; `dl-ul` adds trigger-based uplink OFDMA, `off` sends single-user PPDUs only.
  The repository's ns-3 patch fixes a scheduler bug this scenario triggers: a client that
  rejoins with a new association ID before the AP noticed it leaving kept a stale entry, and
  the next DL MU PPDU addressed it and aborted the run. It also fixes two more bugs found in
  the 1,308-run study:
  * When a client left before the Block Ack timeout of its RU, `ReportAmpduTxStatus` looked
    up the departed client's STA-ID and aborted the run. It now uses the same fallback as
    the Ack and Block Ack rates (`GetResponseStaId`).
  * Some preamble-detection paths left `InterferenceHelper` marked as receiving after the
    reception had ended. While that mark is set, old power changes are never pruned, so
    memory grew with every PPDU, much faster on 80 MHz OFDMA channels with their many
    resource-unit bands. 3% of study runs died of `std::bad_alloc` after reaching 8–90 GB.
    `WifiPhy::StartReceivePreamble` now clears the mark when nothing is being received.
* **Dual-band AP with band steering** (`wifi.dualBand`, default on): a second AP radio at
  2.4 GHz (20 MHz, its own subnet). At association, band steering sends single-band devices
  (cameras: `devices.camera.dualBand = false`) and dual-band clients whose expected 5 GHz
  signal at their position is below `wifi.steerRssiDbm` (-70 dBm) to 2.4 GHz. A 2.4 GHz link
  has 6.5 dB less spreading loss (free space, 2.437 vs 5.18 GHz) and walls attenuate 30% fewer
  dB. Clients keep their band for the run; neighbors and the waveform stay on 5 GHz.

**Clients.** Each client draws a device type from `clients.deviceMix`. The type sets
which activities it performs, and a hidden semi-Markov process switches between them
with exponential dwell times. These activities are the latent user patterns to predict.

Activity traffic comes from recorded workloads in `scratch/home-wifi/traces/` (sources and
derivation in its [README](scratch/home-wifi/traces/README.md)); `traffic.traceDir: ""`
switches back to the synthetic generators in parentheses.

| Activity | Traffic |
|---|---|
| idle | keepalives only (small UDP both ways, Poisson, mean 2 s) |
| web | TCP downlink pages, lognormal size fitted to the HTTP Archive 2025 page weights (median 2.3 MB), exponential think time (6 s), all on one connection |
| browse | The same pages and think time, fetched as a browser does: the HTML (3% of the page) on one connection, then the rest split with exponential shares over a lognormal number of parallel connections (median 10, at most 40) that open at uniform delays up to 1 s. Idle connections stay open 30 s; a same-site navigation (50%) reuses them, otherwise new ones open while the old ones idle out. An uplink connection carries 2 kB analytics beacons (exponential, mean 15 s) for the whole session (`traffic.browse.*`). Phones and laptops only |
| video | TCP downlink DASH: real per-segment sizes of a 19-rung ladder (0.1–19 Mbit/s, 144p–2160p, 4 s segments); rate-based adaptation capped by the screen (phone 1080p, laptop 1440p, TV/console 2160p); start-up burst, then ON/OFF at a 20 s buffer (synthetic: fixed 2–12 Mbit/s per session) |
| call | UDP replay of real Zoom, Teams, Meet or Webex media packets, 1.2–3.2 Mbit/s each way (synthetic: 1.5 Mbit/s, 30 frames/s). Closed loop (`traffic.call.adaptive`): every second the receiver reports loss and one-way delay, which reach the sender one more one-way delay later; loss above 10% cuts the encoder rate by half the loss share, queuing delay above 100 ms cuts it by 15%, a clean report raises it by 8% up to the recorded rate (a simplified GCC, as WebRTC uses). Packet sizes scale; recorded timing is kept |
| gaming | UDP ticks at the measured online-shooter rates, 30/s down at 300 B, 35/s up at 120 B |
| download / upload | backlogged TCP bulk transfer |
| camera | A real smart camera's recorded uploads (TP-Link, Netatmo or Dropcam; 0.03–0.45 Mbit/s), sent over TCP as the cameras do (`traffic.camera.tcp`; false replays them over UDP) (synthetic: 2 Mbit/s UDP at 15 frames/s); camera devices only |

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
40 s OFF). Neighbor APs transmit at `interference.neighborApTxPowerDbm` (20 dBm);
`wifi.apTxPowerDbm` sets the home AP only. An optional microwave-like waveform interferer on the Wi-Fi channel runs
16.7 ms periods at 50 % duty and also switches on and off.

All of these are knobs in [`config/config.json`](scratch/home-wifi/config/config.json),
whose values equal the built-in defaults. A config may give any subset of keys, and
unknown keys abort the run.

## Setup and a single run

The scenario needs ns-3.48 with the repository's ns-3 patch, a C++20 toolchain, CMake
3.25+, Ninja and Git. The setup script reuses an ns-3.48 checkout in `ns-3-dev/` (or
`$NS3_DIR`), otherwise clones it, and applies the patch. It links the scenario, builds
only `home-wifi`, and runs and checks the 30 s smoke config:

```bash
bash scripts/home-wifi/setup.sh
```

Run one configuration from the ns-3 directory. Traces go to `results/home-wifi/<output.prefix>/`
unless `--outDir` is given, and `--RngRun` selects the replicate:

```bash
cd ns-3-dev
./ns3 run "home-wifi --config=scratch/home-wifi/config/config.json --RngRun=2"
```

The default run (6 clients, one neighbor) takes about 1.4 s of wall time per simulated
second on one core (median of the 1,308-run study: 15 min for 630 s). Cost is per frame:
every PPDU is delivered to every radio on the channel and tracked per sub-band by the
spectrum PHY's interference helper, and packets and events are heap-allocated (about 20% of
the time is in malloc/free). It grows about 12% per client, 60% for double load or two
neighbor networks, and 5× for an 80 MHz channel. Sampling every 10 ms instead of 100 ms adds
about 2%. The Yans PHY (`wifi.phyModel: "yans"`) cannot carry the waveform interferer, the
dual-band AP or OFDMA (it cannot receive HE MU PPDUs), so it requires `wifi.ofdma: "off"`
and `wifi.dualBand: false`.

## Campaigns

[`run_campaign.py`](scripts/home-wifi/run_campaign.py) draws profiles from
[`design.json`](scripts/home-wifi/design.json). Each profile takes one train value per
knob: client count, device mix, home size, load and activity time scale, churn, wall
loss, shadowing, blockage, neighbors and their load and wall, waveform, WAN rate.
Held-out profiles set one knob to a value never used in training: 16 clients (training uses 2–12), the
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
Bins are `time.sampleIntervalMs` long (100 ms in the default config, 10 ms in the study design), measured from `time.warmUp`. `time_s` is the bin's end, and counts
cover that bin. A mean with no samples is `nan`.

The groups follow the proposal's observation tiers: end-to-end → wireless link →
cross-client (the same columns of all other clients) → full AP (MAC and AP-wide).
`label` columns are ground truth and must not be model inputs.

| Group | Client columns |
|---|---|
| label | `present` (radio on, at home), `sta_associated` (STA's view), `activity` (0 idle, 1 web, 2 video, 3 call, 4 gaming, 5 download, 6 upload, 7 camera), `offered_dl_bytes`/`offered_ul_bytes` (bytes the applications requested), `local_loss_db` (walls + shadowing + blockage), `distance_m` |
| e2e | `e2e_{dl,ul}_{bytes,pkts}` delivered to the receiver (IP level, includes TCP ACKs), `e2e_{dl,ul}_delay_ms` mean one-way delay (includes the WAN), `e2e_{dl,ul}_lost` packets declared lost in the bin (dropped, or undelivered 2 s after last seen), `tcp_flows`, `tcp_srtt_ms` (mean sender SRTT), `tcp_cwnd_bytes` (sum), `tcp_retx` |
| link | `ul_ppdus` frames the AP decoded from the client (incl. Block Acks), `ul_rssi_dbm`/`ul_snr_db` (mean over them; SNR includes interference), `{ul,dl}_mcs`/`{ul,dl}_phy_mbps` (data PPDUs), `{ul,dl}_mpdus` and `{ul,dl}_retries` (data MPDUs with the Retry bit), `dl_ppdus` |
| mac | `{dl,ul}_airtime_ms` (an OFDMA PPDU's airtime is shared equally by its users), `dl_acked_bytes`, `ul_rx_bytes`, `dl_failed_mpdus` (no Ack / BA-negative), `dl_dropped_mpdus`, `dl_mac_delay_ms` (enqueue to Ack at the AP), `ap_queue_{bytes,pkts}` (AP MAC queue to this client, sampled at bin end), `ap_associated` (AP's station list), `band` (1 = served by the 2.4 GHz radio) |
| flow | The AP's connection table, as a router keeps it for NAT (Linux conntrack) from packet headers alone: `ap_tcp_conns` open TCP connections of the client (from the SYN to a FIN or RST, or 300 s idle), `ap_udp_conns` live UDP flows (30 s idle timeout, 120 s once seen both ways), `ap_active_conns` entries with a packet in the bin, `ap_new_conns` entries opened in the bin |
| aprtt | `ap_rtt_lan_ms`, `ap_rtt_wan_ms`: lowest TCP round-trip time of the bin that the AP measures passively on segments it forwards (as pping or tcptrace do): downlink data to the client's ACK (AP to client: Wi-Fi hop and client stack), uplink data to the server's ACK (AP to server). Retransmitted data is skipped (Karn's rule); the minimum drops samples held by a delayed-ACK timer. `ap_rtt_{lan,wan}_n` (sample counts) are auxiliary columns |

| Group | AP columns |
|---|---|
| label | `present_clients`, `active_clients` (present and not idle), `neighbors_on`, `waveform_on` |
| ap | `associated_clients`, `transmitting_clients` (any data MPDU), `idle_frac`/`cca_busy_frac`/`rx_frac`/`tx_frac` (main radio's PHY state, sum to 1), `obss_airtime_ms`/`obss_ppdus` (PPDUs of other BSSs: decoded frames, plus HE PPDUs whose payload failed, which the BSS color identifies), `rx_failed_ppdus`, `bcast_airtime_ms` (beacons), `qdisc_{bytes,pkts}` and `qdisc_drops` (AP queue discs of both radios), `associated_clients_24` and `{idle,cca_busy,rx,tx}_frac_24` (the 2.4 GHz radio; empty when single-band) |

## Limitations

- One AP (two radios); no MU-MIMO, no roaming between APs, and band steering happens once
  per client (no re-steering when a mobile client walks away).
- Call rate control is a simplified GCC, not a WebRTC stack; call uplinks replay received
  media because the source dataset recorded receivers only. Web and gaming are calibrated
  generators, not traces. Bytes a TCP activity has queued
  are still delivered after the activity switches, so the next activity's first seconds
  can carry them.
- Fading is i.i.d. per frame, with no Doppler. Walls are counted from distance, not
  from a floor plan.
- The AP never ages out a station whose Disassociation frame was lost; it stays
  associated until the client returns.
- `e2e_*_lost` is counted when a loss is detected, up to 2 s after the packet was sent.
- Ground-truth demand (`offered_*`) counts a whole web page or video segment when it is
  requested, and backlogged transfers as the socket accepts data.

## Tokenization, training and the UNUM study

[docs/home-wifi/unum-study.md](docs/home-wifi/unum-study.md) describes the next stage. It
covers what the knob-sweep results imply, the fixes made to the scenario, and the
tokenizer (`scripts/home-wifi/tokenize_home.py`). It also covers the forecasters
(`scripts/models/train_home_unum.py`: original single-flow UNUM, UNUM on the flattened AP
state, MLP, LSTM and the joint Wi-Fi UNUM), the latent user-pattern probes
(`scripts/models/probe_home_embeddings.py`), the ten-experiment matrix
(`experiments/home-unum/jobs.py`) and the GCP launcher (`scripts/cloud/home_wifi_study.sh`).
The `study` preset of `run_campaign.py` produces its data: 1,308 runs of 600 s measured after a 30 s
warm-up. `scripts/home-wifi/synthetic_campaign.py` writes traces in the same format
without ns-3, for pipeline checks only.

## Controlled knob sweeps

See [experiments/knob-sweep](experiments/knob-sweep/README.md) for one-factor,
matched-seed sensitivity sweeps and AP-centric scoring. `client-bins.csv` additionally includes
`dl_acked_mpdus`, the sample count for correctly aggregating MAC delay; it is
auxiliary trace metadata and does not change the dataset feature order.

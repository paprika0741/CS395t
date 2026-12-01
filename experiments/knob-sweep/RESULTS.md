# Home Wi-Fi validation results

Validation used all 20 knobs, 44 unique configurations, RNG runs 30001/30002,
30 simulated seconds with 5 seconds of warmup and 100 ms bins. Of 88 simulations,
87 completed successfully. Raw observations, configurations, source/binary hashes,
logs and the machine-readable report are in
`results/home-wifi/knob-sweep-home-validation/` (ignored generated data).

These are exploratory checks, not reliable estimates for the final dataset.
Each number below is a mean across two independent seeds, except the failed
10 dBm level. The default experiment uses 120 seconds and three seeds.

| Knob | Low level | High level | Observed KPI, low → high |
|---|---|---|---|
| Client load scale | 0.5 | 2 | AP busy fraction 12.4% → 24.1%; endpoint DL 5.40 → 21.23 Mbit/s |
| Neighbor offered rate | 2 Mbit/s | 80 Mbit/s | AP busy fraction 11.5% → 41.8%; endpoint DL remained about 10.68 Mbit/s |
| Channel width | 20 MHz | 80 MHz | DL MAC delay 18.18 → 5.54 ms; AP busy fraction 16.1% → 9.6% |
| Wall attenuation | 3 dB | 8 dB | AP busy fraction 15.4% → 18.6%; endpoint DL remained about 10.7 Mbit/s |
| Client count | 2 | 12 | AP busy fraction 8.4% → 28.1% |

The channel-width and neighbor-rate comparisons show why endpoint throughput
alone is insufficient: MAC delay and channel occupation change even when the
applications deliver similar byte counts. These particular runs often appear
demand limited. Device mix and client-count changes also change the generated
workload; they are total environment effects, not isolated radio-capacity tests.
A shared RNG run ID does not ensure identical traffic after topology changes.
The six-client reference has endpoint DL 10.68 ± 11.63 Mbit/s (sample std), so
short-run traffic variability is substantial. Churn, movement, blockage and
intermittent waveform effects need longer observation windows.

## Reproducible simulation failure

`c038-s30002` (AP power 10 dBm, RNG run 30002) exits with SIGSEGV. A separate
execution under gdb with identical configuration/seed reproduced this stack:

```text
ns3::TcpTxItem::GetPacketCopy()
ns3::TcpSocketBase::PersistTimeout()
ns3::DefaultSimulatorImpl::ProcessOneEvent()
ns3::DefaultSimulatorImpl::Run()
main()
```

This identifies a crash in the current ns-3 TCP implementation; it does not yet
establish the root cause. No result is imputed and no substitute seed is used.
The 10 dBm level has n=1 and no seed standard deviation. Its paired effect uses
only that seed's reference. Fixing ns-3 should use a fresh experiment directory
because the physical binary changes.

Regenerate the report from preserved successful runs:

```bash
python3 experiments/knob-sweep/run.py --out-dir results/home-wifi/knob-sweep-home-validation --analyze-only --partial
```

Without `--partial`, analysis correctly refuses to present this as a complete
88-run sweep. `report.json` includes observation and paired-effect counts and
sample standard deviations; `analysis-provenance.json` fingerprints the manifest
and analysis code. Three aggregation/design tests pass, including weighted MAC
delay, counter-to-rate conversion and unavailable ratios.

## TCP fix follow-up

The persist-timer null dereference is now patched in
`patches/ns3-v3.48-local-ntn.patch`; see
[diagnosis and validation](../../docs/home-wifi/tcp-persist-fix.md). The exact
failed seed passes against the patched binary, with results stored separately
in `results/home-wifi/tcp-persist-fixed/`. The original report above remains
an 87-success observation set; it is not mixed with the new binary.

## Full sweep and sanity check (2026-11-17, Lonestar6)

All 20 knobs, 42 unique configurations, RNG runs 30001–30003, 120 simulated seconds: 126
simulations, all successful (`$SCRATCH/home-wifi/knob-sweep2` on Lonestar6, job 3591285, built with
both ns-3 patches and the fixes below). `check.py` found no contradiction:

| Knob, level vs reference | KPI | Paired effect (mean ± std, n = 3) |
|---|---|---|
| 12 vs 6 clients | associated clients | +5.33 ± 0.49 |
| 12 vs 6 clients | AP busy fraction | +0.153 ± 0.071 |
| load scale 2 vs 1 | AP busy fraction | +0.096 ± 0.010 |
| large house vs house | client-mean UL SNR | −6.2 ± 0.2 dB |
| apartment vs house | client-mean UL SNR | +9.8 ± 0.7 dB |
| wall loss 8 vs 5 dB | client-mean UL SNR | −3.7 ± 0.5 dB |
| 40 / 80 vs 20 MHz | client-mean UL SNR | −2.3 ± 0.1 / −4.3 ± 0.6 dB |
| 80 vs 20 MHz | DL MAC delay | −15.4 ± 4.3 ms |
| 2 vs 1 neighbor BSS | OBSS airtime fraction | +0.042 ± 0.005 |
| neighbor wall 20 vs 12 dB | OBSS airtime fraction | −0.028 ± 0.018 |
| AP power 10 vs 20 dBm | DL retry % | +6.7 ± 3.7 |
| WAN delay 30 vs 10 ms | end-to-end DL delay | +20.3 ± 5.7 ms |
| no churn vs churn | associated clients | +1.34 ± 0.29 |

Within runs, bins with a neighbor on have +0.111 ± 0.004 OBSS airtime fraction and +83 failed
PPDUs per 100 ms bin; bins with the waveform on have +0.43 ± 0.07 CCA-busy fraction. Effects
that depend on the household's random workload (device mix, client count on throughput, low
load scale) are not resolved by three 120 s seeds. Null checks hold: WAN delay/rate and load
leave client-mean SNR within ±0.2 dB, and home AP power leaves neighbor airtime unchanged.

### Fixed after the first full sweep

The first sweep with the same settings (job 3591247) exposed three tracking problems:

* **OBSS airtime counted only decoded neighbor frames.** Neighbor stations use high MCS at
  short range, so at the home AP almost every neighbor payload fails: with a neighbor on,
  the AP logged ~850 failed PPDUs/s but only 0.5–5 % OBSS airtime. `ap-observer.cc` now also
  counts HE PPDUs of another BSS whose payload fails (the BSS color in HE-SIG-A identifies them
  to a real AP). With one neighbor always on, OBSS airtime went from ~2 % to 10.3 %, which
  accounts for most of the 13-point rise in busy time.
* **`wifi.apTxPowerDbm` also set the neighbor APs' power.** Lowering it to 10 dBm reduced
  neighbor airtime at the AP (−0.0033 ± 0.0007 OBSS fraction, −265 failed PPDUs/s). Neighbor
  APs now use `interference.neighborApTxPowerDbm` (default 20 dBm, the previous value).
* **Adding a neighbor changed the home's random draws.** Neighbor placement used the
  client placement stream before the clients' initial presence was drawn, and neighbor
  devices took stream numbers ahead of the fading and mobility streams. With seed 30001 four
  clients started present without a neighbor and six with one. Neighbors and the waveform
  now draw from their own streams, and home streams are assigned first; the home's clients,
  devices and initial presence are identical with and without neighbors.

The sweep analysis also gained `ul_snr_client_db`: the PPDU-weighted `ul_snr_db` changed by
+4.7 dB with the WAN rate because the busiest client changed, not the link. Two effects are
modelling properties rather than tracking errors: mobility raised client-mean SNR (+4.4 dB)
because ns-3's random waypoint model concentrates walkers near the home's center, where the
AP is; and a longer activity time scale lowered throughput because each activity starts with a
burst (video buffer fill, page load), and longer dwells start fewer of them.

These fixes change simulated data, so the study500 campaign was simulated again with them.

## Sweep with recorded workloads (2026-11-18, Lonestar6)

Job 3592930 re-ran the full sweep after video, calls and cameras switched to the recorded
traces in `scratch/home-wifi/traces/` (dash.js rate rule for video, Zoom/Teams/Meet/Webex
packet traces for calls, UNSW camera uploads): 42 configurations × 5 seeds (30001–30005) ×
300 s = 210 runs, all completed, in 40 minutes on one node. The reference household (family
mix, house) carries 51 ± 23 Mbit/s downlink and 9.6 ± 5.8 Mbit/s uplink with the channel busy
51 % of the time; the streaming mix raises downlink by 29 Mbit/s, the smart-home mix lowers it
by 23 Mbit/s. All invariants hold and every expected direction is clear. Interferer on − off
within a run: waveform +0.40 CCA-busy fraction, neighbor +0.086 OBSS airtime and +59 failed
PPDUs per bin.

One null check failed and was a wrong expectation, not a tracking error: at 10 dBm the home
AP's observed OBSS airtime fell by 0.0069 ± 0.0042 (3.6 SE). Neighbor power and traffic are
unchanged (they no longer follow `wifi.apTxPowerDbm`), but the weaker AP falls to lower rates
and retries more (+8.8 retry points, +0.058 busy fraction), so it spends longer transmitting,
and an AP cannot receive neighbor frames while it transmits. The same effect shows the other
way with fewer home clients (2 clients: +0.013 OBSS airtime) and at 25 dBm (+0.002). The
checker now expects that decrease (with busy time rising) and keeps a 0.012 bound on it,
well below the −0.018 of a 20 dB neighbor wall, so AP power leaking into neighbor power would
still be caught.

## Sweep after the realism changes (2026-11-24, Lonestar6)

The scenario gained downlink OFDMA (`wifi.ofdma`), a dual-band AP with band steering
(`wifi.dualBand`, `wifi.steerRssiDbm`), closed-loop calls (`traffic.call.adaptive`), TCP camera
uploads (`traffic.camera.tcp`), passive TCP RTTs measured at the AP, and Linux's 40 ms
delayed-ACK timeout; all are on by default. The sweep added those five knobs, and
`clients.count` now spans 2-16. Job 3609567: 51 configurations × 5 seeds × 300 s = 255 runs,
all completed in 45 minutes on one node. Every invariant holds and no expectation is WRONG or
UNEXPECTED.

Two ns-3 bugs surfaced first, both from OFDMA meeting clients that leave and rejoin; the
repository patch (`patches/ns3-v3.48-local-ntn.patch`) fixes them:

* `RrMultiUserScheduler` kept a stale station entry when a client re-associated with a new AID
  before the AP noticed it leave (its deassociation handler skipped the removal because the
  address was associated again). The next DL MU PPDU addressed the old AID and the run aborted
  (`map::at` in `WifiTxVector::GetRu`). Association now drops older entries of the same address.
* A client that had just disassociated still received its RU of a DL MU PPDU and had no
  STA-ID with which to choose its Ack rate (assert in `WifiTxVector::GetMode`). Control
  responses to an MU PPDU that does not list the station now use a listed user's mode.

The observer also skipped every MU PPDU before (it assumed no MU scheduler); it now charges
each user an equal share of the PPDU's airtime and reads each user's MCS.

Effects of the new knobs (paired with the defaults, 5 seeds):

* **OFDMA.** Turning DL OFDMA off lowers MAC delay by 6.1 ± 6.4 ms and end-to-end loss by
  18 ± 10 packets/s; DL+UL OFDMA changes little more. ns-3's round-robin scheduler splits the
  20 MHz channel into small RUs even for bulk downloads, so in these homes OFDMA costs a little
  rather than helps. That is the scheduler, not a tracking error, and it is kept as the default
  because 802.11ax APs do schedule DL OFDMA.
* **Band steering.** In the reference house almost every dual-band client has a strong 5 GHz
  signal, so steering moves mainly the 2.4 GHz-only cameras: switching the 2.4 GHz radio off
  (-0.56 ± 0.95 dB client-mean SNR) or lowering the threshold to -80 dBm (exactly 0) changes
  little, while raising it to -60 dBm steers more clients and raises client-mean SNR
  (+0.94 ± 0.87 dB, clear).
* **Calls and cameras.** Closed-loop calls and TCP cameras leave the radio link unchanged (null
  checks hold). In the reference household calls rarely see loss above 10% or 100 ms of queuing,
  so the controller seldom cuts; a 16-client work-from-home smoke run (80 Mbit/s neighbours)
  kept calls at their recorded rate with 21 ms median uplink delay.

The passive AP-client RTT (lowest sample per 100 ms bin) has a 5 ms median in the default
home, against 3.7 ms of MAC delay; with ns-3's 200 ms delayed-ACK timeout the AP-server RTT of
sparse camera uploads read 220 ms instead of about 20 ms, which is why the timeout now follows
Linux.

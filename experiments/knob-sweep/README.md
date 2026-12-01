# Home AP knob sweep

See [results](RESULTS.md): the first 88-run validation and its ns-3 TCP crash, and the
full 126-run sweep with its sanity check and the tracking fixes it led to.

This experiment now runs `home-wifi`, independent of satellite queue calibration.
It varies one factor at a time around `scratch/home-wifi/config/config.json`,
uses all train and held-out levels in `scripts/home-wifi/design.json`, and adds
channel width, AP power, movement, churn enablement and WAN delay controls.
Grouped device mix and home size settings move together. Equivalent reference
configs are deduplicated. Each level uses the same RNG run IDs as its reference.

```bash
python3 experiments/knob-sweep/run.py --jobs 4
python3 experiments/knob-sweep/run.py --out-dir results/home-wifi/quick-sweep --sim-time 30 --seeds 30001 30002 --only clients.count clients.loadScale interference.neighborBss channel.wallLossDb --jobs 4
python3 experiments/knob-sweep/run.py --out-dir results/home-wifi/quick-sweep --analyze-only
python3 experiments/knob-sweep/check.py --out-dir results/home-wifi/knob-sweep
python3 -m unittest discover -s experiments/knob-sweep -p 'test_*.py'
```

`check.py` tests a finished sweep against what each knob should do (for example, more
walls lower uplink SNR, a neighbor network adds OBSS airtime, WAN delay raises end-to-end
delay) and against knobs that should not act on a KPI (AP power and neighbor airtime, WAN
settings and SNR). It also compares, within each run, the AP bins while an intermittent
interferer is on with the bins while none is, and checks invariants on every run. It writes
`check.md` and exits non-zero on a contradiction.

* Uplink SNR is compared as `ul_snr_client_db`, the mean over clients of each client's
  PPDU-weighted SNR. The PPDU-weighted `ul_snr_db` follows whichever client sends most, so a
  traffic change (WAN rate, channel width) moves it without any change of the radio link.
* Runs that share an RNG seed share most of their schedules, so within-run comparisons are
  averaged per seed before testing.
* Neighbor networks and the waveform switch on and off (means 20/40 s and 30/90 s). A 120 s
  run may never switch a source on (the waveform stayed off in one seed of the first sweep),
  which is why the within-run comparison exists.

Default: 120 simulated seconds, 5 s warmup, 100 ms bins, three independent seeds.
Repeat without overrides to resume. Source/binary/config hashes protect raw runs;
choose a fresh directory after changing the simulator. Existing satellite output
is preserved and cannot be resumed by this runner.

`report.json` and `report.md` contain seed means, sample standard deviations,
observed seed counts and paired differences from reference. Raw per-client and AP
traces remain in `raw/`. Short runs validate behavior but do not resolve slow
churn, blockage and activity dynamics; use longer runs for those effects.

Primary KPIs use AP-observable MAC bytes, retry attempts, failed attempts, drops,
queue occupancy, acknowledged-MPDU-weighted MAC delay, PPDU-weighted UL SNR,
channel busy fraction, OBSS airtime and association/traffic counts. MAC byte
rates include MAC traffic overhead and are not application goodput. UL retry
fraction is conditional on successful decoding; the AP cannot count undecoded
per-client attempts. RX failures are AP-wide. End-to-end throughput, one-way
delay and detected losses require endpoint instrumentation and are explicitly
marked `endpoint`. TCP SRTT, UE transport-block and satellite link losses are not
scored. Labels (activity, presence, demand, hidden channel loss) are not inputs.

Ratios use summed counters, not averages of bin percentages. Unobserved values
remain unavailable. MAC delay uses the new `dl_acked_mpdus` trace denominator;
the existing model feature schema remains unchanged. Lost packets are counted
when detected, including the simulator's 2 s timeout; runs have no extra drain,
so the final measurement interval can censor pending losses.

For a running campaign, `--analyze-only --partial` reports completed simulations
with explicit completion and observation counts; unavailable paired effects stay
NA until the matching reference seed completes. The running campaign writes its
full report automatically when all simulations finish.

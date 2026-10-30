# Home AP knob sweep

See [validation results](RESULTS.md) for the completed 88-run attempt, its
87 successful observations and the reproducible ns-3 TCP crash.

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
python3 -m unittest discover -s experiments/knob-sweep -p 'test_*.py'
```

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

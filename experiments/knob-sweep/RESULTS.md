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

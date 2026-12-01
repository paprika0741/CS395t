# Wi-Fi PHY double-reception crash

The first `pilot` campaign of the UNUM study on Lonestar6 (60 runs, 120 s each, ns-3.48 with
the repository patch) lost 4 runs inside ns-3's Wi-Fi PHY:

| Run | Optimized build | Assertion build (first broken invariant) |
|---|---|---|
| `ood-mix-smart-home-0-r0` | `NS_FATAL "Invalid WifiPhy state RX"` at 35.467 s, node 6 | 35.4667 s, node 6 |
| `ood-wifi-channelwidthmhz-80-0-r0` | same fatal error at 63.26 s, node 15 | 3.27 s, node 10 |
| `p0013-r1` | same fatal error at 92.38 s, node 2 | 64.31 s, node 5 |
| `p0020-r1` | hang: endless loop in `std::map` erase inside `PhyEntity::EndPreambleDetectionPeriod` | 75.60 s, node 4 |

The failing nodes include home clients, neighbor APs and neighbor stations, so the
scenario's client churn (`SetOffMode` / `ResumeFromOff`) is not involved. Every BSS shares one
channel, so overlapping PPDUs are frequent.

## Cause

With assertions on, all four runs stop at the same invariant in
`PhyEntity::StartReceivePreamble` (`phy-entity.cc`, `case WifiPhyState::IDLE`):

```
NS_ASSERT failed, cond="!m_wifiPhy->m_currentEvent"
```

`WifiPhyStateHelper::GetState()` derives the state from timestamps (`m_endCcaBusy > now`).
While the PHY header of the current PPDU is received, the state is CCA_BUSY until the end of
the field, and `EndReceiveField` extends it for the next field. When a field ends at the same
instant as a new PPDU arrives, and the arrival is processed first, the PHY reports IDLE although
`m_currentEvent` is being received. The IDLE branch then starts a second preamble detection. Two
receptions are in flight:

* both reach their payload and the second `SwitchToRx` finds the PHY in RX: the fatal error;
* or `EndPreambleDetectionPeriod` erases the `m_currentPreambleEvents` entry of an event that is
  no longer there. `erase(end())` is undefined behavior; it corrupted the map and the
  simulation looped forever.

In the optimized build the broken state is usually silent: the 80 MHz run broke the invariant
at 3.3 s but crashed only at 63 s. Runs that finish may therefore also contain mishandled
receptions, so results from the unpatched binary are not mixed with patched ones.

## Fix (in `patches/ns3-v3.48-local-ntn.patch`)

* `StartReceivePreamble`: IDLE falls through to the CCA_BUSY handling, so a PPDU that arrives
  while a reception is in progress is dropped as `BUSY_DECODING_PREAMBLE` (or captured, when a
  frame-capture model is installed), exactly as it would be one nanosecond earlier.
  IDLE without a current event still starts preamble detection.
* `EndPreambleDetectionPeriod`: erase the dropped event's entry only if it is present.

## Validation

The validation job rebuilt the production binary and a copy of ns-3 with `NS3_ASSERT=ON`,
then reran the four failing seeds and all 60 pilot configurations with assertions on
(Slurm job 3589497 on Lonestar6, 19 min). All 60 runs exited 0; the slowest (80 MHz) took
1078 s. The pilot campaign simulated again with the patched production binary completed all
60 runs (job 3589564, 17 min).

The campaign stamp (`run_campaign.py`) hashes `patches/ns3*.patch` and the ns-3 libraries,
so a campaign started with the old binary refuses to resume with the patched one; the pilot
is simulated again in a fresh directory.

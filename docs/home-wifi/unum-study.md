# Home Wi-Fi UNUM study: tokenization, training and experiments

This extends the home-AP scenario (`scratch/home-wifi/`, `scripts/home-wifi/`) from
simulation and knob sweeps to the satellite study's tokenize → train → compare
workflow, and adds the experiments of the proposal (`CS395T_Project_Proposal (2).pdf`).
Nothing in this document has been run at scale yet. All code paths were checked locally
on a synthetic campaign; the numbers in that check are meaningless and are not reported.

## 1. What existed and what the results show

| Piece | State before this change |
|---|---|
| ns-3 scenario | One 802.11ax AP, churning clients with hidden activity chains, neighbour BSSs, waveform interferer; 100 ms `client-bins.csv` / `ap-bins.csv` |
| Campaign runner | `run_campaign.py` with smoke / pilot / full presets, profile-level train/val/test and held-out knob splits |
| Dataset | `build_dataset.py` → per-run `.npz`; `baselines.py` (last value, EWMA, mean, AR(10), MASE, change P/R, active F1) |
| Knob sweep | 20 knobs, one at a time around the reference config; 30 s × 2 seeds validation (87/88 runs), then the patched 120 s × 4 seeds sweep in the preliminary deck (111/176 analysed) |
| Tokenization, training | None |

Reading the sweep results (`experiments/knob-sweep/RESULTS.md`, `home-ap-preliminary.pdf`):

* **Radio knobs act cleanly; demand knobs are buried in workload noise.** Wall loss
  3 → 8 dB moves UL SNR 38.2 → 30.9 dB with small spread. Load scale 0.5 → 2 moves busy
  time 34.8 → 48.5 %, but the seed standard deviation is about 25 percentage points at every level.
  Four 120 s seeds cannot separate those levels. The reference config's endpoint
  downlink is 10.7 ± 11.6 Mbit/s. A forecasting dataset therefore needs many long runs
  per condition, not a few short ones.
* **Run length changes the answer.** The reference config is about 16 % busy in the 30 s
  validation and 39 % in the 120 s sweep. The code explains it: every client starts a
  fresh activity at association, drawn by jump weights, not by the long-run time share.
  A phone starts idle 36 % of the time against a stationary 16 %, and video 18 % against 35 %.
  So load ramps up for minutes after the 5 s warm-up. Part of the difference may also
  come from the TCP-persist fix, which changed the binary between the two sweeps.
* **120 s holds almost no user-pattern signal.** Mean activity dwell is 75–100 s per
  visit (idle 45 s, web 60 s, video 150 s, call 120 s, gaming 180 s, transfers 40 s). So a
  120 s run gives each client about one activity switch, and about 37 % of phones never switch. A 600 s
  measurement gives about 5–6 switches per client and 2.5 departures per churning client.
* **Matched seeds were not matched.** UDP frame sources (keepalives, calls, gaming,
  camera, neighbour load) drew from automatically numbered RNG streams in creation order.
  Any change in one client's timing therefore reshuffled the others' traffic. That
  inflates the paired-effect spread of every knob comparison.

## 2. Changes to the simulation and dataset

**Scenario (C++; needs `bash scripts/home-wifi/setup.sh` to rebuild, and it has not been compiled here):**

| Change | Files |
|---|---|
| The first activity after an arrival is drawn from the stationary time share w_i(S − w_i)·d_i, so runs start in steady state. A device with a single activity, such as a camera, keeps its old draw. | `home-client.cc` (`NextActivity`) |
| Every UDP source gets pinned RNG streams: client streams × 10⁴ + 3k, neighbour streams likewise. Matched replicates now stay matched across knob values. | `home-traffic.{h,cc}`, `home-client.{h,cc}`, `home-interference.{h,cc}` |
| Fixed-period frames (call, gaming, camera) get ±10 % uniform gap jitter. A 15 fps camera no longer writes a 1, 2, 1, 2 frame pattern into 100 ms bins, which a model could learn as a spurious period-2 signal. The mean rate is unchanged. | `home-traffic.{h,cc}` |
| `e2e_*_lost` now includes packets FlowMonitor saw dropped (queue disc, MAC, IP). Before, it counted only timeouts, which contradicted the README. | `ap-observer.{h,cc}` |

These change the traces, so earlier sweep outputs and new runs must not be mixed. The
source hashes in `run_campaign.py` already refuse to resume a campaign across them.

**Known, not fixed** (documented so that labels and metrics are read with them in mind):

* **`tcp_flows`, `tcp_srtt_ms`, `tcp_cwnd_bytes`, `tcp_retx`** come from the sender's
  socket; for downlink that is the Internet server. Each web, video or transfer activity
  opens exactly one connection, so these columns reveal the hidden activity. The
  tokenizer tags them `tcp` (endpoint-only). The `ap-only` tier never sees them, and
  ablation E4 measures how much they contribute. What the AP itself sees of connections is
  the `flow` group (its connection table: open TCP and UDP entries, active and new ones), which
  the `full`, `ap-only` and `per-client` tiers use. The connection counts of the single-connection
  activities are still a strong hint; the `browse` activity (a page over a lognormal number of
  parallel, reused and idling connections) is the realistic multi-connection case.
* **`e2e_*_delay_ms` and `e2e_*_lost` use simulator truth** (a global clock, FlowMonitor).
  They are fine as targets. As inputs they belong to the endpoint (oracle) tier only.
* **`dl_failed_mpdus` may double-count Block Ack timeouts.** Both the NAcked and PSDU-timeout traces are counted. Check this on a smoke run before relying on that feature.
* **`local_loss_db` is labelled at the old value in the bin where a blockage ends.**
* **Activity labels switch before a bulk transfer's buffered bytes drain** (up to about 2 s).
* **A web or video session whose TCP connect fails stays labelled with no traffic.**

**Design** (`scripts/home-wifi/design.json`):

* Warm-up is now 30 s.
* A `study` preset adds 400 in-distribution profiles plus held-out profiles, × 3 replicates, 630 s per run (600 s measured): 1,308 runs.
* A `study500` preset is the same design with 130 in-distribution profiles: 498 runs (273 train, 39 validation, 78 test, 108 held-out). It is the size being run first.
* Two new held-out axes: `mobility.enabled = true` (the proposal's stretch goal) and an 80 MHz channel (the proposal's "multiple Wi-Fi configurations").
* `run_campaign.py --shard K/N` lets each VM run its slice of the same plan.

## 3. Tokenization (`scripts/home-wifi/tokenize_home.py`)

Mirrors the satellite bucketizer. A token is `--token-ms` of time: 100 ms bins, or
aggregated to 500 ms or 1 s with per-column rules. Counters are summed, means are
weighted by their sample counts (MAC delay by acknowledged MPDUs), and snapshots keep the last value.

* **Inputs.** Each token holds `C_max` client slots of the AP-observable client columns
  (groups e2e, tcp, link, mac), each client's device type, and the AP-wide columns. Every
  column gets UNUM quantile buckets (50 by default, `searchsorted(side='right')`), with
  edges fitted on train runs only and shared by all slots. Nonnegative counters with at
  least 5 % exact zeros reserve bucket 0 for zero, like the satellite loss features. A
  feature with one bucket on train is flagged constant and dropped.
* **Labels.** Labels are written to separate arrays and can never become inputs:
  per-client activity, behaviour (activity or away), active, present, offered DL/UL
  demand, hidden link loss; AP-wide present and active client counts, neighbours on,
  waveform on.
* **Storage.** One memory-mappable `.npy` set holding every run. Windows and splits are cut by
  the trainer (`home_data.py`), so the history-length and horizon experiments need no new
  materialization.
* **Quality report.** `token-report.json` records, per split: missing and zero shares
  per feature, behaviour shares, activity and presence switches per client-hour, and the
  second-half-minus-first-half drift of AP busy time. That drift should be about 0 after
  the stationarity fix; check it before training.

## 4. Models (`scripts/models/wifi_unum.py`, `train_home_unum.py`)

| Name | What it is |
|---|---|
| `flat-unum` | The satellite UNUM adaptation, re-implemented with separate input and target lists: summed per-feature bucket embeddings, causal Transformer encoder, learned future queries, per-feature heads, delta targets, CE + ordinal loss, AdamW + cosine. On one client's endpoint features it is the **original UNUM**. On the flattened AP state it is the naive joint model, with separate parameters per slot. |
| `mlp`, `lstm` | The UNUM paper's comparison backbones (`unum_baselines.py` in the satellite repo) on the same inputs |
| `wifi-unum` | **Ours.** Client entities with feature embeddings shared across slots, plus one AP entity. Blocks alternate attention across entities at each step with causal attention across time. Each entity is decoded with future queries, then one more entity-attention layer runs over the decoded future. The AP entity's state at the last context token is the single whole-AP embedding z(t), and per-client states z(t, k) sit beside it. It has no slot-position parameters, so it is permutation-equivariant (tested) and runs on unseen client counts. |
| persistence, context mean | Bucket baselines scored inside every job, on identical samples |
| last value, EWMA, mean, AR(10) | The unit-level classical baselines (`scripts/home-wifi/baselines.py`) |

**Visibility tiers** (`home_data.TIERS`):

| Tier | Input |
|---|---|
| `endpoint` | One client's e2e and tcp columns |
| `endpoint-link` | `endpoint`, plus that client's link columns |
| `cross-client` | All clients' e2e, tcp and link columns, plus associated and transmitting counts |
| `full` | Everything, including the AP's passive TCP RTTs (`aprtt`) and connection table (`flow`) |
| `ap-only` | Link, MAC, passive TCP RTTs (`aprtt`), connection table (`flow`) and AP-wide columns plus device type: nothing a real AP cannot measure |
| `per-client` | Full client columns, one client at a time |

Single-client tiers are scored on exactly the same (window, client) targets as joint
models: every client the AP lists as associated at the forecast origin.

**Targets.**

| Set | What it predicts |
|---|---|
| `outcome` | Per-client end-to-end throughput, delay and loss, DL and UL. Used for the tier comparison. |
| `state` | AP-side per-client MAC delay, queue, UL SNR, PHY rate, retries and airtime; AP busy, CCA, qdisc, transmitting and associated clients, and OBSS airtime |
| `primary` | `outcome` plus `state` |
| `all` | Every input feature, as in the satellite study |

**Metrics** (proposal §4):
* bucket-index error and within-one accuracy, as in the satellite study;
* MAE in the signal's own unit. The point forecast is the median of the predicted
  distribution: the precise last value when that median stays in the last observed bucket
  (the model predicts no change), otherwise the train value quantile at the median's
  position inside its bucket. The earlier decode (each bucket's train median) is still
  reported as `MASEBucketMedian`; it lost the heavy upload tail and made uplink throughput
  look worse than last value although its bucket error was half of last value's;
* ranked probability score over buckets and its skill against last value (RPSS). For a
  point forecast the RPS is its bucket distance, so last value's RPS is its bucket error.
  It shows skill where the median alone cannot beat last value, such as the associated-client
  count, whose best point forecast is usually "no change";
* MASE against the raw last value;
* precision and recall of throughput drops (y(t+h) < ½ y(t), with y(t) ≥ 1 Mbit/s) and delay spikes (more than 2× and +20 ms);
* macro-F1 and accuracy for latent labels;
* per-run scores, used for replicate spread and per-knob breakdowns.

Seeds: one training seed per config (30 models), so there is no training-seed spread. RNG
replicates: 3 per profile, reported in `replicates.csv`. Uncertainty comes from the test
households, which differ far more than training runs do. The report gives, per config, the test error with a
95% bootstrap interval over households (`homes.csv`), and paired differences between
configs on the same households with a bootstrap interval and the share of households where
the first config is better (`comparisons.csv`). Per-signal MAE in real units, MASE, the old
decode's MASE and RPSS are in `units.csv`.

## 5. Experiments (`experiments/home-unum/jobs.py`)

Defaults: 100 ms tokens, 5 s of history (context 50), 1 s ahead (horizon 10), primary targets.
Every model trains exactly 40 epochs (no early stopping). An epoch is every training window, at most 100,000, and the cosine learning-rate schedule decays to 2% of its peak by the last epoch for every model; the test score
uses the epoch with the lowest validation error.

| # | Experiment | Configs |
|---|---|---|
| E1 | Baseline predictability | classical baselines; persistence and context mean in every job |
| E2 | History and horizon | context 10 / 20 / 50 / 100; horizon 30 (3 s); 500 ms tokens (10 s of history, 5 s ahead); 1 s tokens (30 s of history, 10 s ahead) |
| E2b | Temporal resolution | 1 s of history, the next 100 ms: 10 ms tokens (`res10-c100`) vs 100 ms tokens (`res100-c10`) on the same fixed 15% of households; compared by MASE and RPSS because the token lengths bucket different quantities |
| E3 | Endpoint vs AP observations | the five visibility tiers, `outcome` targets |
| E4 | Ablation | full minus e2e / tcp / link / mac / aprtt / flow / ap / device |
| E5 | UNUM comparison | original UNUM (endpoint), UNUM on the flat AP state, Wi-Fi UNUM |
| E6 | Joint vs per-client | Wi-Fi UNUM per client vs joint |
| E7 | Architectures | MLP, LSTM, UNUM on endpoint and on full input |
| E8 | **Latent user patterns** | see below |
| E9 | Formulation | delta vs absolute bucket targets |

**E8, how well user patterns are embedded.** Each trained model is frozen. Linear probes
read its embedding at the forecast origin and predict:

* behaviour (activity or away) now, 5 s and 30 s ahead, and active at those horizons;
* event labels, which ask whether something happens anywhere in a window instead of the
  state at one instant (the earlier "present 10 s ahead" was 97% one class and
  "switched by 5 s" mostly 0, so no probe could learn them): switches behaviour within
  10 / 30 / 60 s, leaves within 10 / 30 / 60 s, and time to the next switch in four bins
  (<10, 10–30, 30–60, ≥60 s);
* offered demand;
* device type, as a sanity check;
* AP-wide active-client count, neighbours on, a neighbour switching on or off within
  10 / 30 s, and waveform on.

Probes weight classes inversely to their train frequency and choose the L2 penalty by
balanced accuracy. Scores: balanced accuracy (chance = 1 / classes), AUROC (one-vs-rest,
chance 0.5) and macro-F1. Event labels are read from the label arrays directly, so a 60 s
window does not load 60 s of inputs.

The same probes run on two controls:

* **The same architecture with random weights.** This separates what the forecasting objective put into the embedding from what the input embedding gives for free.
* **Raw inputs:** the last token, and the last token plus context means.

Probes are fitted on the forecaster's train windows and scored on its test windows. Comparing the
probed models shows whether the joint embedding encodes user state better than:
* the single-flow UNUM embedding;
* the flattened-AP models;
* the AP-only input, which rules out the TCP leak.

The labels are used only by these probes (and the dataset report): no model is ever trained on
them, as input or as a target.

## 6. Running it

Locally, a pipeline check only (about 5 min, no ns-3):

```bash
python3 scripts/home-wifi/synthetic_campaign.py --out /tmp/hw/campaign
python3 scripts/home-wifi/build_dataset.py --campaign /tmp/hw/campaign
python3 experiments/home-unum/jobs.py run-queue --smoke --root /tmp/hw --parallel 4 \
  --jobs tokenize:100,classical,train:wifi-unum-full-s1,train:unum-endpoint-s1,probe:wifi-unum-full-s1,probe-raw:50
python3 scripts/models/aggregate_home_study.py --root /tmp/hw
python3 -m unittest discover -s experiments/home-unum -p 'test_*.py'
```

### On TACC (primary)

`scripts/tacc/home_wifi_study.sh` runs on a TACC login node. It works on Lonestar6,
Stampede3 or Vista and picks queues from `$TACC_SYSTEM`. TACC nodes share `$WORK` and
`$SCRATCH`, so there is no gather or distribute step. Each phase is one Slurm job that
packs many single-run tasks onto whole nodes with TACC's PyLauncher.

| Item | Location |
|---|---|
| Code | `$WORK/cs395t` |
| Python venv | `$SCRATCH/home-wifi/venv` |
| Study data | `$STUDY`, default `$SCRATCH/home-wifi/study` (purged after 10 days without access) |
| Results copy | `report` copies everything except checkpoints, tokens and raw traces to `$WORK/home-wifi-results` |

**1. One-time SSH setup.** TACC asks for a password and an MFA token at every login. One shared connection avoids that. Add to `~/.ssh/config`:

```
Host tacc
  HostName login1.ls6.tacc.utexas.edu      # or login1.stampede3 / login1.vista
  User <tacc-username>
  ControlMaster auto
  ControlPath ~/.ssh/cm-%r@%h:%p
  ControlPersist 8h
```

Use a fixed login node: the round-robin name `ls6.tacc.utexas.edu` may land elsewhere.
Then run `ssh -fN tacc` once and authenticate. Later `ssh` and `rsync` calls reuse that connection for 8 h.

**2. Run the study:**

```bash
bash scripts/tacc/sync.sh info        # copy the working tree to $WORK/cs395t; show system, allocations, queues
ssh tacc 'cd $WORK/cs395t && bash scripts/tacc/home_wifi_study.sh setup'   # login node: venv, ns-3 source
ssh tacc 'cd $WORK/cs395t && bash scripts/tacc/home_wifi_study.sh build'   # dev queue: build + smoke run
ssh tacc 'cd $WORK/cs395t && ACCOUNT=<project> bash scripts/tacc/home_wifi_study.sh all'
ssh tacc 'cd $WORK/cs395t && bash scripts/tacc/home_wifi_study.sh status'
```

`all` submits five chained jobs: simulate → prepare → train → probe → report (`afterok`).
Each phase can also be submitted alone, and resubmitting a phase resumes it:
* finished runs and jobs are skipped;
* a training job continues from its last epoch.

`write` produces the batch scripts in `$STUDY/slurm/` without submitting them.

**Lonestar6** (projects CCR26050 and CCR26032). Billing is node-hours (SU): `normal` and
`development` 1 SU, `gpu-a100` (3 × A100 40 GB, 128 cores) 3 SU per node-hour.

| Item | Lonestar6 setting |
|---|---|
| Modules | `gcc/13.2.0`, `cmake/3.31.5`, `eigen/3.4.0`, `python/3.12.11`, `pylauncher`. The default Intel `python3` module cannot be used with GCC loaded |
| PyTorch | `whl/cu126`: the drivers support CUDA up to 12.8, so not PyPI's CUDA 13 build |
| SSH alias | `tacc-ls6`; run `TACC_HOST=tacc-ls6 bash scripts/tacc/sync.sh ...` |

The 500-run study on the GPUs:

```bash
ssh tacc-ls6 'cd $WORK/cs395t && ACCOUNT=CCR26050 PRESET=study500 STUDY=$SCRATCH/home-wifi/study500 \
  GPU=1 SIM_NODES=4 TRAIN_NODES=2 TRAIN_HOURS=12 PROBE_NODES=1 bash scripts/tacc/home_wifi_study.sh all'
```

| Phase | Queue and nodes | Notes | Worst case |
|---|---|---|---|
| simulate | `normal`, 4 nodes (512 cores), 6 h | 1 core per run, every run at once, largest households first | 24 SU |
| prepare | `normal`, 1 node, 8 h | build_dataset, tokenize ×3, classical baselines | 8 SU |
| train | `gpu-a100`, 2 nodes, 12 h | 84 jobs, 12 at a time: 2 per GPU (`JOBS_PER_GPU`), 21 cores each | 72 SU |
| probe | `gpu-a100`, 1 node, 3 h (`PROBE_HOURS`) | 25 jobs, 2 per GPU | 9 SU |

Measured on study500 with recorded workloads (Nov 2026): simulate 1 h 42 min, prepare 8.5 min,
train 5 h 02 min, probe about 2 h (24 model probes; the raw-feature probe now also runs on the GPU,
6.7 min), report 2.5 min; about 43 SU in all. The 12 h probe request waited a day in `gpu-a100`;
`PROBE_HOURS` now defaults to 3 h so the job backfills sooner (`gpu-a100-dev`, 2 h limit, is too short).

**Profiles, windows and splits.** Every household profile draws each knob uniformly from its
full list (a value listed twice is drawn twice as often: 20 MHz in half the profiles, 40 and
80 MHz in a quarter each); no knob value is held out. All runs are pooled and split by window,
not by household: each run is cut into windows of L = context + horizon tokens, the first at
token 0 and each next one starting a random 0..L-1 tokens after the previous one ends, and every
window is assigned to train (70%), validation (10%) or test (20%) at random. Windows never share a
token, so no test target is ever a training input. The cut and the assignment depend only on L
and the run id: every config with the same L (all but the history, horizon and token-length
configs, which use L = 50 + 10 tokens) is trained and scored on the same windows. Bucket edges
are fitted on a sample of every run (unsupervised marginals); target medians and decode quantiles
use train windows only. The satellite dataset uses x = y = 10 tokens of one RTT each (folded from
5 ms samples) with windows every 20 tokens; the main config here is x = 50, y = 10 tokens of
100 ms (5 s of history, 1 s ahead). The classical baselines (E1, at most 11 fitted parameters)
still fit on the campaign's random 70% of profiles. The former "changing conditions" experiment
(E10) is dropped.

**Sampling and simulation cost.** The study design samples the AP every 10 ms; the tokenizer
and the classical baselines combine bins exactly into 100 ms (and 500 ms, 1 s) tokens, and
10 ms tokens are built for a 15% household subset (E2b), since 10 ms tokens of every run would
take about 300 GB. Sampling every 10 ms instead of 100 ms costs about 2% more simulation time
and 9× the trace size (about 90 GB of raw traces for the 1,308 runs).

Measured on the 1,243 runs of the cancelled 100 ms study: one run needs about 1.4 s of CPU per
simulated second (median 15 min for 630 s; 2 clients 6 min, 16 clients 36 min, 80 MHz 78 min).
`perf` shows per-frame work, not one hotspot: every PPDU is delivered to every radio on the
channel and tracked per sub-band by the spectrum PHY's interference helper, and packets and
events are heap-allocated (about 20% of samples in malloc/free). Cost grows about 12% per
client and 60% with double load or two neighbor networks. With 11 nodes the job reserved about
2,500 core-hours for 330 core-hours of work (13% busy), because every node stays reserved until
the slowest run ends. Three nodes, longest runs first, finish in about the same time for about
a third of the SU: use `SIM_NODES=3`.

**GPU training.** With `GPU=1`:
* `jobs.py commandfile --gpus N` pins command line i to GPU i mod N, and ClassicLauncher runs
  `JOBS_PER_GPU` jobs per GPU.
* `train_home_unum.py` copies the train split's bucket ids to GPU memory (about 0.7 GB at 100 ms
  tokens; `--resident off` reads the memory-mapped arrays instead) and builds every training batch
  there. Batches are identical to the CPU path. Evaluation batches are built in a background thread.
* It uses TF32 matrix multiplies and trains in bf16 autocast (`--precision fp32` turns that off).
  Evaluation runs in fp32. The training log's first line names the device.

Profile on study500 data (one A100-40GB, batch 128, 100 ms tokens, job 3590918):

| Model | GPU step | Train epoch (100k windows) | Validation (20k windows) |
|---|---|---|---|
| Wi-Fi UNUM, full | 61 ms | 48 s | 11 s |
| flat UNUM, endpoint | 29 ms | 23 s | 2 s |
| LSTM, full | 23 ms | 18 s | 7 s |
| MLP, full | 24 ms | 19 s | 7 s |

The GPU step is the bottleneck: four Wi-Fi UNUM jobs on one GPU run at 100% SM use and each
takes 4.6× longer per step, so packing more jobs per GPU does not add throughput. A Wi-Fi UNUM
job (40 epochs plus the final evaluation) takes about 25 minutes of GPU time, so the
84 training jobs need roughly 30–40 GPU-hours: 2 nodes (6 GPUs) for 6–7 hours.

CPU training (`GPU=0`) runs on `normal`: 8 nodes, 4 jobs per node at 32 threads each, at most 48 h (384 SU).

**Vista** (this project's allocation: ASC26140, 10,000 SU). Vista is an Arm system (Grace CPUs).

| Item | Vista setting |
|---|---|
| CPU queue `gg` | 144 cores per node, 237 GB, 0.33 SU per node-hour, up to 2 days |
| GPU queue `gh` | 72 Grace cores and one H200 per node, 1 SU per node-hour |
| Build queue `gh-dev` | 2 h (there is no CPU development queue) |
| Compilers | ns-3 is built with `gcc/14.2.0` and `cmake/3.31.5`; Vista's default compilers are NVIDIA's |
| Python | No Python module: the venv uses system Python 3.9 |
| PyTorch | Arm CUDA build (`whl/cu129`), which also runs on `gg` |
| SSH alias | `tacc-vista`; run `TACC_HOST=tacc-vista bash scripts/tacc/sync.sh ...` |

Rough costs (estimates):

| Phase | Cost |
|---|---|
| Simulation | about 4 `gg` nodes × 1–2 h ≈ 3 SU |
| CPU training | 8 `gg` nodes for at most 48 h ≤ 127 SU |
| GPU training | about 1 SU per job-hour on `gh` |

If a phase hits its time limit, the chain stops (`afterok`). Resubmit that phase, then the rest.

Check the real queue limits with `qlimits` and your allocation balance with
`/usr/local/etc/taccinfo`; `info` prints both.

### On the GCP fleet (alternative)

`dataset-collector` plus `compute-node-01`…`20`; `scripts/cloud/home_wifi_study.sh`:

```bash
bash scripts/cloud/home_wifi_study.sh plan        # no VM contact
bash scripts/cloud/home_wifi_study.sh stage       # code + venv on every VM; ns-3 built on the collector, copied out
bash scripts/cloud/home_wifi_study.sh simulate    # 1,308 runs, --shard i/20 per worker
bash scripts/cloud/home_wifi_study.sh status
bash scripts/cloud/home_wifi_study.sh gather && bash scripts/cloud/home_wifi_study.sh prepare
#   check <study>/tokens-100ms/token-report.json (busy drift, switches per client-hour) here
bash scripts/cloud/home_wifi_study.sh distribute
bash scripts/cloud/home_wifi_study.sh train       # 84 jobs, 2 per node
bash scripts/cloud/home_wifi_study.sh probe       # 25 jobs, on the node that trained each model
bash scripts/cloud/home_wifi_study.sh collect     # report -> local/home-unum/report/report.md
bash scripts/cloud/home_wifi_study.sh stop
```

Before `simulate`:
* rebuild and run the smoke config and `scripts/home-wifi/check_tcp_persist.py`;
* confirm `dl_failed_mpdus` against `dl_retries` on one run;
* consider rerunning the 120 s knob sweep with the fixed scenario.

The sweep's paired effects should tighten now that RNG streams are pinned.

**Compute estimates**
* **Simulation:** about 450–650 core-hours, which is about 1–1.5 h on 20 × 46 slots; the slowest (16-client) runs set the end.
* **Training, measured on a 6-thread laptop CPU at study size:** Wi-Fi UNUM about 26 min per 100k-window epoch; flat UNUM about 5 min; LSTM about 2 min.
* **Training on the VMs (estimate, not measured):** with 24 threads per job and up to 20 epochs, a Wi-Fi UNUM job is a few hours. The whole queue is likely 10–15 h. Reduce `TRAIN_ARGS` in `jobs.py` first if that is too long.

**Disk:** raw traces are about 16 MB per run (about 21 GB on the collector); 100 ms tokens about 13 GB per worker.

**Credentials:** the launcher assumes the satellite fleet's private collector-to-worker SSH (`dataset@compute-node-NN`; override with `WORKER_SSH`) and IAP access from this machine, as the satellite `scripts/cloud/` jobs do.

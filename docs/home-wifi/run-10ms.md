# Run the home Wi-Fi study (10 ms and 100 ms) on a GPU machine

Every experiment runs twice, on two token sets: a 10 ms version, then a 100 ms version. Each
config is run at 10 ms and then at 100 ms before moving to the next config. Together that is
16 training jobs and 2 ablation jobs, one at a time on one GPU. Paths below are relative to the
repository root.

## What is trained

**Data.**

| Version | Token set | Households and runs | Tokens | 10 + 10 token window | Train / val / test windows |
|---|---|---|---|---|---|
| 10 ms | `tokens-10ms-sub` (a fixed 15% of households) | 73 households × 3 runs × 10 min | 13.1 M | 100 ms of history → 100 ms ahead | 920,220 / 130,888 / 262,058 |
| 100 ms | `tokens-100ms` (every household) | 436 households × 3 runs × 10 min | 7.85 M | 1 s of history → 1 s ahead | 547,464 / 78,354 / 156,184 |

- Both sets have up to 16 client slots, 41 client and 18 AP features, and 50 quantile buckets per feature.
- **Windows:** 10 tokens of history followed by 10 tokens to predict. They overlap: each next
  window starts at a random token inside the previous one. All windows of all households are
  assigned at random to train, validation and test (70/10/20).

**Model.** Joint Wi-Fi UNUM: one model of the whole AP.
- Input: every client plus the AP-wide state.
- Output: each associated client's 12 targets and the AP's 6 targets.
- Client targets, 6 end-to-end outcomes: DL/UL bytes, one-way delay and lost packets.
- Client targets, 6 more: MAC delay, AP queue, UL SNR, DL PHY rate, retries and airtime.
- AP targets: idle share, CCA busy share, qdisc backlog, transmitting clients, neighbour airtime and associated clients.

**Training.**
- Loss: the satellite loss, i.e. cross-entropy per feature plus 0.1 × an ordinal term.
- By default the model predicts the change from the last bucket (delta targets).
- 40 epochs over all train windows; no early stopping.
- Cosine learning-rate schedule down to 2% of the peak; batch size 128.
- The test score uses the checkpoint from the epoch with the lowest validation error.
- One seed.

| Exp. | Question | Configs (each also as `<config>-100ms`) |
|---|---|---|
| E1 | Delta vs absolute targets vs LSTM/MLP. Last-token and history-mean baselines are scored with every model. | `wifi-unum`, `absolute`, `lstm`, `mlp` |
| E2 | Does 50 tokens of history beat 10? | `history-c50` (vs `wifi-unum`) |
| E4 | Ablation on the trained weights: shuffle one input group at a time on the test set (permutation importance). No retraining. | `ablate:wifi-unum`, which needs the trained `wifi-unum` |
| E5 | Original single-flow UNUM on one client's endpoint data vs joint models | `unum-endpoint`, `tier-endpoint` (joint, every client's e2e and TCP data only) |
| E6 | Joint vs the same model applied to one client at a time | `per-client` |

`experiments/home-unum/jobs.py` defines every job, and `jobs.py list` prints them.

## 1. Setup

```bash
git clone https://github.com/paprika0741/CS395t.git && cd CS395t && git checkout home-wifi-genai
python3 -m venv venv && . venv/bin/activate
pip install torch numpy matplotlib        # a CUDA build of torch
```

Put both token sets in one study root, for example `ROOT=/data/home-wifi/study11`, so that you
have `$ROOT/tokens-10ms-sub/` and `$ROOT/tokens-100ms/`.

From the shared archives (`tokens-10ms-sub.tar.zst` is 1.8 GB and unpacks to 44 GB;
`tokens-100ms.tar.zst` is 2.2 GB and unpacks to 26 GB):

```bash
sha256sum -c tokens-10ms-sub.tar.zst.sha256 tokens-100ms.tar.zst.sha256
mkdir -p $ROOT
zstd -dc tokens-10ms-sub.tar.zst | tar -xf - -C $ROOT
zstd -dc tokens-100ms.tar.zst | tar -xf - -C $ROOT
```

Existing unpacked copies:
- TACC Lonestar6: `/scratch/12054/rishikavk/home-wifi/study11/`
- GenAI-ECE: `/ssd1/rk32245/datasets/home-wifi/study11/` (both sets on genai1, genai3 and genai4)

## 2. Smoke test (about 1 minute, tiny budget, separate root)

```bash
SMOKE=/tmp/smoke && mkdir -p $SMOKE && ln -s $ROOT/tokens-10ms-sub $ROOT/tokens-100ms $SMOKE/
python experiments/home-unum/jobs.py run-queue --root $SMOKE --device cuda --smoke \
  --jobs train:wifi-unum-s1,train:wifi-unum-100ms-s1,ablate:wifi-unum-100ms-s1
rm -rf $SMOKE
```

Every job should print `exit 0`.

## 3. Run, in this order, one job per GPU

```bash
for JOB in \
    train:wifi-unum-s1        train:wifi-unum-100ms-s1 \
    ablate:wifi-unum-s1       ablate:wifi-unum-100ms-s1 \
    train:absolute-s1         train:absolute-100ms-s1 \
    train:lstm-s1             train:lstm-100ms-s1 \
    train:mlp-s1              train:mlp-100ms-s1 \
    train:history-c50-s1      train:history-c50-100ms-s1 \
    train:tier-endpoint-s1    train:tier-endpoint-100ms-s1 \
    train:unum-endpoint-s1    train:unum-endpoint-100ms-s1 \
    train:per-client-s1       train:per-client-100ms-s1; do
  CUDA_VISIBLE_DEVICES=0 python experiments/home-unum/jobs.py run-queue --root $ROOT \
    --jobs $JOB --device cuda --threads 4
done
```

- **Logs:** `$ROOT/logs/<job>.log` has one line per epoch.
- **Outputs:**
  - `train:` jobs write `$ROOT/models/<config>-s1/` and finish with `comparison.json`;
  - ablations write `$ROOT/ablations/<config>-s1/ablations.json`.
- **Rerunning:** a job is skipped once its output file exists. Rerunning an interrupted
  training job resumes it from the last finished epoch (`latest.pt`).
- **Several GPUs:** run the 10 ms and 100 ms job of a pair at the same time on two GPUs
  (`CUDA_VISIBLE_DEVICES=0` and `1`). An ablation needs its `train:` job finished first.
- **Memory:** the train split is kept on the GPU: about 9 GB at 10 ms and 5 GB at 100 ms,
  plus the model.
- **Time:** an estimate, not yet measured: about 1–3 h per 10 ms model on an H100 and somewhat
  less per 100 ms model. Roughly 20–30 GPU-hours for everything.

## 4. Check and collect

- **Convergence:** in `models/<config>-s1/history.json`, the last epoch's `learningRate` should
  be about 6e-6 (2% of 3e-4). `validationBucketIndexError` should be flat over the last epochs.
- **Report:** run `python scripts/models/aggregate_home_study.py --root $ROOT` (CPU only).
  It writes `$ROOT/report/`:
  - `report.md` has one table per experiment, with the 10 ms and 100 ms configs side by side,
    plus the ablation tables;
  - `comparisons.csv` has the paired differences (95% bootstrap intervals over households) for
    each version. Models with different target sets are compared on the 12 per-client targets
    or the 6 outcomes.
- **Return the results:** send back `models/*/` without the `*.pt` files, plus `ablations/`,
  `logs/` and `report/`.

## Known caveats

- Neighbouring windows overlap and are split at random, so test windows share tokens with
  train windows. Test scores are optimistic, equally for every model.
- At 10 ms many targets are empty: about 80% of client tokens carry no traffic, and delay, SNR
  and PHY rate are missing whenever no packet arrives. At 100 ms that is about 60%, most of it
  idle clients. Compare the two versions with that in mind.

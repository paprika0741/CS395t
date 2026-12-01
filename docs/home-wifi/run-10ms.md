# Run the 10 ms home Wi-Fi study on a GPU machine

This is the current study: 8 training jobs and 1 ablation job, run one at a time on one GPU.
Paths below are relative to the repository root.

## What is trained

**Data.** `tokens-10ms-sub` holds 10 ms tokens of a fixed 15% of the simulated households: 73
households × 3 runs × 10 min. That is 13.1 M tokens, up to 16 client slots, 41 client and 18
AP features, and 50 quantile buckets per feature.

**Windows.** Each window is 10 tokens of history followed by 10 tokens to predict (100 ms → 100 ms).
- The windows overlap: each next window starts at a random token inside the previous one.
- All windows of all households are assigned at random to train, validation and test (70/10/20).
- For 10 + 10 tokens that gives 920,220 train, 130,888 validation and 262,058 test windows.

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

| Exp. | Question | Jobs |
|---|---|---|
| E1 | Delta vs absolute targets vs LSTM/MLP. Last-token and history-mean baselines are scored with every model. | `train:wifi-unum-s1`, `train:absolute-s1`, `train:lstm-s1`, `train:mlp-s1` |
| E2 | Does 50 tokens of history beat 10? | `train:history-c50-s1` (vs `wifi-unum`) |
| E4 | Ablation on the trained weights: shuffle one input group at a time on the test set (permutation importance). No retraining. | `ablate:wifi-unum-s1`, which needs `train:wifi-unum-s1` |
| E5 | Original single-flow UNUM on one client's endpoint data vs joint models | `train:unum-endpoint-s1`, `train:tier-endpoint-s1` (joint, every client's e2e and TCP data only) |
| E6 | Joint vs the same model applied to one client at a time | `train:per-client-s1` |

`experiments/home-unum/jobs.py` defines every job, and `jobs.py list` prints them.

## 1. Setup

```bash
git clone https://github.com/paprika0741/CS395t.git && cd CS395t && git checkout home-wifi-genai
python3 -m venv venv && . venv/bin/activate
pip install torch numpy matplotlib        # a CUDA build of torch
```

Copy the token set (44 GB) into a study root, for example `$ROOT=/data/home-wifi/study11`.
It must end up as `$ROOT/tokens-10ms-sub/`, holding `token-index.json`, `boundaries.json`,
`bucket-values.json`, `token-report.json` and `tokens/all/*.npy`. Existing copies:

- TACC Lonestar6: `/scratch/12054/rishikavk/home-wifi/study11/tokens-10ms-sub`
- GenAI-ECE (genai1, genai3, genai4): `/ssd1/rk32245/datasets/home-wifi/study11/tokens-10ms-sub`

Copy `token-index.json` last, so the set is never treated as complete while still copying.

## 2. Smoke test (about 1 minute, tiny budget, separate root)

```bash
SMOKE=/tmp/smoke && mkdir -p $SMOKE && ln -s $ROOT/tokens-10ms-sub $SMOKE/
python experiments/home-unum/jobs.py run-queue --root $SMOKE --device cuda --smoke \
  --jobs train:wifi-unum-s1,train:unum-endpoint-s1,ablate:wifi-unum-s1
rm -rf $SMOKE
```

Every job should print `exit 0`.

## 3. Run, in this order, one job per GPU

```bash
for JOB in train:wifi-unum-s1 train:history-c50-s1 train:absolute-s1 train:tier-endpoint-s1 \
           train:lstm-s1 train:mlp-s1 train:unum-endpoint-s1 train:per-client-s1 ablate:wifi-unum-s1; do
  CUDA_VISIBLE_DEVICES=0 python experiments/home-unum/jobs.py run-queue --root $ROOT \
    --jobs $JOB --device cuda --threads 4
done
```

- **Logs:** `$ROOT/logs/<job>.log` has one line per epoch.
- **Outputs:**
  - `train:` jobs write `$ROOT/models/<config>-s1/` and finish with `comparison.json`;
  - the ablation writes `$ROOT/ablations/wifi-unum-s1/ablations.json`.
- **Rerunning:** a job is skipped once its output file exists. Rerunning an interrupted
  training job resumes it from the last finished epoch (`latest.pt`).
- **Several GPUs:** you can run jobs in parallel on separate GPUs (`CUDA_VISIBLE_DEVICES=1`, …).
  `ablate:wifi-unum-s1` needs `train:wifi-unum-s1` finished.
- **Memory:** the train split is kept on the GPU, about 9 GB plus the model.
- **Time:** an estimate, not yet measured on this data: about 1–3 h per model on an H100,
  roughly 12–17 GPU-hours for the whole set.

## 4. Check and collect

- **Convergence:** in `models/<config>-s1/history.json`, the last epoch's `learningRate` should
  be about 6e-6 (2% of 3e-4). `validationBucketIndexError` should be flat over the last epochs.
- **Report:** run `python scripts/models/aggregate_home_study.py --root $ROOT` (CPU only).
  It writes `$ROOT/report/`:
  - `report.md` has one table per experiment, plus the ablation table;
  - `comparisons.csv` has paired differences with 95% bootstrap intervals over households.
    Models with different target sets are compared on the 12 per-client targets or the 6 outcomes.
- **Return the results:** send back `models/*/` without the `*.pt` files, plus `ablations/`,
  `logs/` and `report/`.

## Known caveats

- Neighbouring windows overlap and are split at random, so test windows share tokens with
  train windows. Test scores are optimistic, equally for every model.
- At 10 ms many targets are empty: about 80% of client tokens carry no traffic, and delay, SNR
  and PHY rate are missing whenever no packet arrives. 20–30 ms tokens are being considered.

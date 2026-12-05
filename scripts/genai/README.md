# Home Wi-Fi UNUM training on GenAI-ECE

Scripts for training the study's models on UT's GenAI-ECE GPU hosts. Before using a
GenAI-ECE machine, read the
[official GenAI-ECE guidelines](https://github.com/jacob-block/GenAI-ECE-Guidelines/)
for updates.

## Rules

- Four independent hosts, `genai1` to `genai4` (`ssh $GENAI_USER@genai4.ece.utexas.edu`;
  the hyphenated `genai-4` name does not resolve). Off campus, connect to the UT VPN.
  There is no job queue and no GPU reservation.
- TACC runs everything else: simulation, dataset build, tokenization and the
  classical baselines (`scripts/tacc/home_wifi_study.sh` up to `prepare`).
  GenAI only receives the finished `tokens-*` sets and `classical/`, and only trains
  and probes. Avoid CPU-heavy work on these hosts.
- One model per job, on one GPU, for less than 12 hours (`train.sh` caps a job at
  11 h). Training saves a checkpoint each epoch, and rerunning the same job resumes
  it. Never run the whole 30-model queue as one job. This study needs one GPU at a
  time, and the admins ask that no one use more than 8 of the 16 GPUs at once.
- Check `nvidia-smi` before starting. `train.sh` refuses a GPU using more than
  4 GiB or 20% compute, and runs ordinary `python` with `CUDA_VISIBLE_DEVICES`
  (the models do not use DDP).
- Paths are host-local: code in `/home/$GENAI_USER/cs395t`, data and models in
  `/ssd1/$GENAI_USER/datasets/home-wifi/study11`, and the CUDA venv in
  `/ssd1/$GENAI_USER/venv`. Check free space before a large transfer.
- Be considerate near conference deadlines.

`GENAI_USER` is your GenAI-ECE account; the scripts default it to `$USER`. The commands
below assume it is exported, for example `export GENAI_USER=<eid>`.

## Stage code and data (from your laptop)

The TACC SSH master connection must be open (`ssh tacc-ls6 true`), and the GenAI
host needs passwordless key login.

```bash
bash scripts/genai/sync.sh                                 # code -> genai4:/home/$GENAI_USER/cs395t
bash scripts/genai/stage_study.sh classical tokens-100ms   # 26 of the 30 models need only this set
bash scripts/genai/stage_study.sh                          # every set (about 85 GB)
```

The transfer goes TACC → `local/genai-stage/` (gitignored) → GenAI, uses resumable
`rsync`, and copies each set's `token-index.json` marker last. `GENAI_HOST=...`
selects another host. `stage_study.sh` finds the TACC study under `$SCRATCH/home-wifi/`
on TACC (`TACC_STUDY=...` overrides it). The study and models must stay on that one host.

## Train one model

```bash
ssh $GENAI_USER@genai4.ece.utexas.edu 'bash ~/cs395t/scripts/genai/setup.sh'   # checks the venv
ssh $GENAI_USER@genai4.ece.utexas.edu \
  'bash ~/cs395t/scripts/genai/train.sh --gpu 2 --next train --dry-run'
```

Remove `--dry-run` to run it. `--next train` picks the first unfinished training job
whose token set is staged (longest models first). `--job train:wifi-unum-full-s1`
names a specific job. Once its model is trained, `--next probe` does the same for the
probes. The log is `$STUDY/logs/<job>.log`.

To wait for an idle GPU instead, start the watcher inside tmux. It starts **one**
job on the first GPU that is idle on two checks 120 s apart, then exits:

```bash
ssh $GENAI_USER@genai4.ece.utexas.edu 'mkdir -p /ssd1/$USER/datasets/home-wifi/study11/logs && tmux new-session -d -s home-wifi \
  "bash ~/cs395t/scripts/genai/wait_for_gpu.sh --gpu auto --next train \
     2>&1 | tee -a /ssd1/$USER/datasets/home-wifi/study11/logs/watcher.log"'
```

Start it again for the next job, after checking occupancy. Locks under
`/ssd1/$USER/locks/` allow one watcher and one running job from this account per
host. Neither lock reserves the GPU against other users.

## Run the whole queue across hosts (from your laptop)

```bash
nohup caffeinate -i bash scripts/genai/run_loop.sh >> local/genai-loop.log 2>&1 &
```

`run_loop.sh` runs one job at a time on any of `genai4 genai1 genai3 genai2`. For each job
it takes the next unfinished job and waits for a GPU that is idle on two checks 120 s
apart, on a host whose copy of that job's token set is complete. It then starts
`train.sh --job` for that single job in tmux there, and copies the output back to
`local/genai-stage/home-wifi/study11/` when the job ends. The hosts cannot ssh to
each other and have no NAS folder, so the laptop coordinates and its copy records which
jobs are finished. Before a probe starts, its trained model is copied to that host.
Stage data to another host with `FROM_CACHE=1 GENAI_HOST=$GENAI_USER@genai1.ece.utexas.edu
bash scripts/genai/stage_study.sh ...`. The loop stops after a job fails twice in a
row. Keep the laptop awake (`caffeinate` is macOS-only; drop it elsewhere) and on the UT network or VPN.

## Progress and results

```bash
ssh $GENAI_USER@genai4.ece.utexas.edu 'cd /ssd1/$USER/datasets/home-wifi/study11 &&
  ls models/*/comparison.json 2>/dev/null | wc -l; ls probes/*/probes.json 2>/dev/null | wc -l;
  tail -n 3 logs/watcher.log; nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv'
```

There are 30 training and 8 probe jobs (one seed each). To aggregate, copy `models/`, `probes/` and
`classical/` back (skip `*.pt`) and run `scripts/models/aggregate_home_study.py --root <copy>`
locally or on TACC.

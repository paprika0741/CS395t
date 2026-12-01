# Home Wi-Fi UNUM experiments

`jobs.py` defines every training, probe, tokenization and baseline job of the study and
the experiment each belongs to (E1–E10). See
[docs/home-wifi/unum-study.md](../../docs/home-wifi/unum-study.md) for the design.

```bash
python3 experiments/home-unum/jobs.py list                                  # matrix
python3 experiments/home-unum/jobs.py command train:wifi-unum-full-s1 --root <study>
python3 experiments/home-unum/jobs.py assign --nodes 20 --phase train       # VM placement
python3 experiments/home-unum/jobs.py run-queue --root <study> --jobs a,b --parallel 2
python3 -m unittest discover -s experiments/home-unum -p 'test_*.py'
```

Jobs skip themselves when their output exists, so a queue can be rerun to resume.
`--smoke` swaps in tiny budgets for a laptop check on `scripts/home-wifi/synthetic_campaign.py` data.

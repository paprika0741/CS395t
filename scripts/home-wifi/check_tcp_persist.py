#!/usr/bin/env python3
"""Reproduce the former 10 dBm / seed 30002 persist-timer crash.
Run after building home-wifi. Outputs go to a fresh directory; old sweep data
is never overwritten. A successful run must also pass the home trace checker.
"""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path
from run_campaign import ROOT, BIN
from home_dataset import check_run

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--out-dir', type=Path, default=ROOT/'results/home-wifi/tcp-persist-fixed')
a = p.parse_args()
out = a.out_dir.resolve()
out.mkdir(parents=True, exist_ok=False)
cfg = ROOT/'scratch/home-wifi/config/tcp-persist-regression.json'
command = [str(BIN), '--config='+str(cfg), '--outDir='+str(out/'raw'), '--RngRun=30002']
paths = [BIN, cfg, ROOT/'patches/ns3-v3.48-local-ntn.patch',
         ROOT/'ns-3-dev/build/lib/libns3.48-internet-optimized.so']
provenance = dict(command=command, hashes={str(x.relative_to(ROOT)): hashlib.sha256(x.read_bytes()).hexdigest() for x in paths})
(out/'provenance.json').write_text(json.dumps(provenance, indent=2)+'\n')
with (out/'simulation.log').open('w') as log:
    result = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
if result.returncode:
    raise SystemExit(f'simulation failed: {result.returncode}; inspect {out}/simulation.log')
check_run(out/'raw')
(out/'passed.json').write_text(json.dumps(dict(rngRun=30002, exit=0, traceCheck='passed'))+'\n')
print('Persist crash regression passed:', out)

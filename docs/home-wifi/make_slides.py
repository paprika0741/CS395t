#!/usr/bin/env python3
"""Generate the short home AP study deck from the preserved validation report.
Requires python-pptx and matplotlib. Run from the repository root.
"""
import json
import argparse
import hashlib
from datetime import datetime, timezone
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--campaign', type=Path, default=ROOT/'results/home-wifi/knob-sweep-home-fixed')
args = parser.parse_args()
campaign = args.campaign.resolve()
DATA = campaign/'report.json'
if not all((campaign/name).exists() for name in ('report.json', 'manifest.json', 'analysis-provenance.json', 'run-outcomes.json')):
    raise SystemExit('Campaign is incomplete; leaving the existing deck unchanged.')
manifest = json.loads((campaign/'manifest.json').read_text())
analysis = json.loads((campaign/'analysis-provenance.json').read_text())
outcomes = json.loads((campaign/'run-outcomes.json').read_text())['runs']
if (analysis['completedRuns'] != len(manifest['runs']) or analysis['excludedRuns']
        or len(outcomes) != len(manifest['runs']) or any(r['exit'] != 0 for r in outcomes)):
    raise SystemExit('Deck requires a fully successful sweep and complete analysis')
if analysis['manifestSha256'] != hashlib.sha256((campaign/'manifest.json').read_bytes()).hexdigest():
    raise SystemExit('Analysis does not match the selected manifest')
if {r['id'] for r in outcomes} != {r['id'] for r in manifest['runs']}:
    raise SystemExit('Run outcomes do not match the selected manifest')
rows = json.loads(DATA.read_text())
seeds = manifest['settings']['rngRuns']
sim_time = manifest['settings']['simTime']
first_config = json.loads(Path(manifest['runs'][0]['config']).read_text())
warmup = first_config['time']['warmUp']
run_count = len(outcomes)

def value(knob, level, metric):
    return next(r['summary']['mean'] for r in rows
                if r['knob'] == knob and r['value'] == level and r['metric'] == metric)

load_low = 100*value('clients.loadScale', .5, 'busy_frac')
load_high = 100*value('clients.loadScale', 2, 'busy_frac')
neighbor_low = 100*value('interference.neighborRateMbps', 2, 'busy_frac')
neighbor_high = 100*value('interference.neighborRateMbps', 80, 'busy_frac')
delay_low = value('wifi.channelWidthMhz', 20, 'dl_mac_delay_ms')
delay_high = value('wifi.channelWidthMhz', 80, 'dl_mac_delay_ms')
neighbor_dl_low = value('interference.neighborRateMbps', 2, 'e2e_dl_mbps')
neighbor_dl_high = value('interference.neighborRateMbps', 80, 'e2e_dl_mbps')
width_dl_low = value('wifi.channelWidthMhz', 20, 'e2e_dl_mbps')
width_dl_high = value('wifi.channelWidthMhz', 80, 'e2e_dl_mbps')
study_label = f'{sim_time:g} s × {len(seeds)} seeds'
provenance_paths = [DATA, campaign/'manifest.json', campaign/'analysis-provenance.json',
                    campaign/'source-hashes.json', campaign/'run-outcomes.json']
(HERE/'deck-provenance.json').write_text(json.dumps(dict(
    campaign=str(campaign.relative_to(ROOT)), completedRuns=run_count,
    generatedUtc=datetime.now(timezone.utc).isoformat(),
    settings=manifest['settings'],
    hashes={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in provenance_paths}
), indent=2)+'\n')
plt.rcParams.update({'font.size': 13, 'axes.spines.top': False, 'axes.spines.right': False})
plots = [
 ('load', 'clients.loadScale', 'busy_frac', 'Client load scale', 'AP busy fraction'),
 ('neighbor', 'interference.neighborRateMbps', 'busy_frac', 'Neighbor rate (Mbit/s)', 'AP busy fraction'),
 ('width', 'wifi.channelWidthMhz', 'dl_mac_delay_ms', 'Channel width (MHz)', 'DL MAC delay (ms)')]
for name, knob, metric, xlabel, ylabel in plots:
    data = sorted([r for r in rows if r['knob']==knob and r['metric']==metric], key=lambda r:r['value'])
    fig, ax = plt.subplots(figsize=(7.5, 3.7), constrained_layout=True)
    ax.errorbar([r['value'] for r in data], [r['summary']['mean'] for r in data],
                yerr=[r['summary']['std'] or 0 for r in data], fmt='o-', color='#007f88', capsize=6, lw=2)
    ax.set(xlabel=xlabel, ylabel=ylabel)
    ax.grid(alpha=.2)
    fig.savefig(HERE/f'{name}.png', dpi=180)
    fig.savefig(HERE/f'{name}.svg')
    plt.close(fig)

slides = [
 ('Predicting the state of a shared home AP', [
  'An AP serves changing devices, activities and wireless conditions.',
  'Goal: forecast the joint AP/client state from observable network history.',
  'WAN server → home AP → Wi-Fi clients; neighbors share the channel.',
  'Adapted from a satellite / UE study to indoor Wi-Fi / AP observations.'], None),
 ('Why AP observations matter', [
  'The same delivered throughput can hide different contention and latency.',
  'Clients arrive, leave, move and change traffic: demand is not constant.',
  'Separate endpoint performance, wireless link evidence and AP MAC/channel state.',
  'Presence, activity and hidden channel loss are labels, not model inputs.',
  'This deck evaluates simulation sensitivity; no trained estimator is evaluated.'], None),
 ('20 knobs describe the home environment', [
  'Demand: client count, device mix, load scale, activity time scale.',
  'Home/channel: home size, wall loss, shadowing and blockage rate.',
  'Dynamics: movement, churn enablement, mean present and absent times.',
  'Interference: neighbor count, rate, wall loss; waveform enablement.',
  'Network: channel width, AP power, WAN rate and delay.',
  'One factor at a time; common reference; matched RNG run IDs.'], None),
 ('What we collect and score', [
  'AP/client MAC: acknowledged DL / decoded UL bytes, retries, failed attempts, drops.',
  'Queues and delay: AP queue occupancy; ACK-count-weighted DL MAC delay.',
  'Wireless/AP: UL SNR, busy fraction, OBSS airtime, RX failures, associations.',
  'Endpoint only: delivered throughput, one-way delay and detected packet loss.',
  'UL retry rate is conditional on successful decoding; failures are AP-wide.',
  'No satellite TB failures, feeder loss or smoothed UE RTT scoring.'], None),
 ('More offered traffic occupies more airtime', [
  f'Client load scale 0.5 → 2: AP busy time {load_low:.1f}% → {load_high:.1f}%.',
  f'Points: mean of {len(seeds)} seeds. Error bars: sample std across seeds.',
  f'{sim_time:g} s simulations; {warmup:g} s warmup. Exploratory sensitivity, not precise estimates.'], 'load'),
 ('Neighbors affect AP state beyond throughput', [
  f'Neighbor rate 2 → 80 Mbit/s: busy time {neighbor_low:.1f}% → {neighbor_high:.1f}%.',
  f'Endpoint DL: {neighbor_dl_low:.2f} → {neighbor_dl_high:.2f} Mbit/s across these same levels.',
  'Channel occupation reveals changes that throughput alone misses.'], 'neighbor'),
 ('Wider channels reduce observed MAC delay', [
  f'20 → 80 MHz: mean DL MAC delay {delay_low:.2f} → {delay_high:.2f} ms.',
  f'Endpoint DL: {width_dl_low:.2f} → {width_dl_high:.2f} Mbit/s; seed variability is substantial.',
  f'{run_count}/{run_count} runs succeeded with the TCP fix; all plots use the patched sweep.',
  'Use longer runs and more seeds for churn, blockage and general conclusions.'], 'width'),
]
prs = Presentation(); prs.slide_width= Inches(13.333); prs.slide_height= Inches(7.5)
with PdfPages(HERE/'home-ap-study.pdf') as pdf:
 for i,(title, bullets, chart) in enumerate(slides):
    slide=prs.slides.add_slide(prs.slide_layouts[6])
    slide.background.fill.solid(); slide.background.fill.fore_color.rgb=RGBColor.from_string('F7FAFC')
    def box(x,y,w,h,text,size,color='17324D'):
      tf=slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h)).text_frame
      tf.word_wrap=True
      for j,line in enumerate(text.split('\n')):
       p=tf.paragraphs[0] if j==0 else tf.add_paragraph(); p.text=line
       p.font.size=Pt(size); p.font.color.rgb=RGBColor.from_string(color)
    box(.6,.35,12.1,.8,title,30)
    body='\n\n'.join('• '+b for b in bullets)
    box(.65,1.4,12,2.0 if chart else 5.2,body,17 if chart else 22)
    if chart: slide.shapes.add_picture(str(HERE/f'{chart}.png'), Inches(3), Inches(3.6), width= Inches(7.3))
    box(.65,7.12,12,.25,f'Home AP network-state estimation  •  validation: {study_label}  •  {i+1}/{len(slides)}',10,'607D8B')
    fig=plt.figure(figsize=(13.333,7.5),facecolor='#F7FAFC')
    fig.text(.045,.91,title,fontsize=27,color='#17324D',weight='bold')
    y=.79
    for b in bullets:
      import textwrap
      lines=textwrap.wrap('• '+b, width=108 if chart else 88)
      fig.text(.05,y,'\n'.join(lines),fontsize=15 if chart else 20,color='#17324D',va='top')
      y-= (.065 if chart else .108)*len(lines)
    if chart:
      ax=fig.add_axes([.23,.035,.56,.49]); ax.imshow(plt.imread(HERE/f'{chart}.png')); ax.axis('off')
    fig.text(.05,.012,f'Home AP study | {study_label} | patched sweep | {i+1}/{len(slides)}',fontsize=9,color='#607D8B')
    pdf.savefig(fig); fig.savefig(HERE/f'slide-{i+1}.png',dpi=110); plt.close(fig)
prs.save(HERE/'home-ap-study.pptx')
print(HERE/'home-ap-study.pptx')

summary = [
    '# Patched home AP sweep', '',
    f'Completed: **{run_count}/{run_count} simulations**, {len(manifest["groups"])} knobs, '
    f'{sim_time:g} simulated seconds, {warmup:g} seconds of warmup, RNG runs {seeds}.', '',
    f'Source: `{campaign.relative_to(ROOT)}`. Every observation uses the patched simulator. '
    'The original sweep is preserved separately.', '',
    '| Comparison | Low level | High level | Mean KPI, low → high |',
    '|---|---|---|---|',
    f'| Client load scale | 0.5 | 2 | AP busy time {load_low:.1f}% → {load_high:.1f}% |',
    f'| Neighbor offered rate | 2 Mbit/s | 80 Mbit/s | AP busy time {neighbor_low:.1f}% → {neighbor_high:.1f}% |',
    f'| Channel width | 20 MHz | 80 MHz | DL MAC delay {delay_low:.2f} → {delay_high:.2f} ms |', '',
    'The previously failing AP-power level now includes both seeds. Error bars in '
    'the plots are sample standard deviations across seeds, not confidence intervals. '
    'These short runs establish simulation sensitivity; they do not establish precise '
    'population effect sizes or evaluate a trained estimator.', '',
    f'Full metrics and paired effects: `{campaign.relative_to(ROOT)}/report.md`.',
    'Deck source fingerprints: [deck-provenance.json](deck-provenance.json).',
]
(HERE/'latest-results.md').write_text('\n'.join(summary)+'\n')
(HERE/'README.md').write_text(f"""# Home AP study slides

- [PowerPoint deck](home-ap-study.pptx)
- [PDF deck](home-ap-study.pdf)
- [Patched sweep results](latest-results.md)

Seven slides cover context, AP observation tiers, 20 controlled knobs, metrics,
and three illustrative plots. All {run_count} runs succeeded with the patched
TCP implementation. Points are means across {len(seeds)} RNG runs; error bars
are sample standard deviations, not confidence intervals. This deck uses only
the patched sweep; no observations from the original binary are mixed in.

Regenerate from the complete `{campaign.relative_to(ROOT)}` campaign:

```bash
python3 -m pip install python-pptx matplotlib
python3 docs/home-wifi/make_slides.py --campaign {campaign.relative_to(ROOT)}
```

PNG previews and vector SVG plots accompany the editable deck. Manifest,
analysis and run-outcome fingerprints are saved in `deck-provenance.json`.
""")
# Publish a completion marker only after all deliverables have been produced.
with __import__('zipfile').ZipFile(HERE/'home-ap-study.pptx') as archive:
    slide_files = [n for n in archive.namelist()
                   if n.startswith('ppt/slides/slide') and n.endswith('.xml')]
    if len(slide_files) != len(slides):
        raise RuntimeError('PPTX slide count mismatch')
(campaign/'deck-updated.json').write_text(json.dumps(dict(
    completedRuns=run_count, slides=len(slides),
    generatedUtc=datetime.now(timezone.utc).isoformat(),
    artifacts={name: hashlib.sha256((HERE/name).read_bytes()).hexdigest()
               for name in ('home-ap-study.pptx', 'home-ap-study.pdf')}
), indent=2)+'\n')

# Home AP study slides

- [PowerPoint deck](home-ap-study.pptx)
- [PDF deck](home-ap-study.pdf)

Seven slides cover context, AP observation tiers, 20 controlled knobs, metrics,
and three illustrative plots. Points are means over two RNG runs; error bars
are sample standard deviations, not confidence intervals. Figures use the
original 87 successful runs; the failed low-power seed is not used in these
three comparisons. The full sweep has not been rerun with the TCP fix.

Regenerate from preserved `results/home-wifi/knob-sweep-home-validation/report.json`:

```bash
python3 -m pip install python-pptx matplotlib
python3 docs/home-wifi/make_slides.py
```

PNG previews and vector SVG plots are included alongside the editable deck.

"""Matched-seed, one-factor home Wi-Fi sweeps using campaign knob definitions."""
import copy
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'scripts/home-wifi'))
from run_campaign import knob_updates, set_path


def sweeps(settings):
    design = json.loads((ROOT/'scripts/home-wifi/design.json').read_text())
    base = json.loads((ROOT/'scratch/home-wifi/config/config.json').read_text())
    base['time']['simTime'] = settings['simTime']
    # Include both campaign ranges and useful protocol/mobility controls.
    specs = copy.deepcopy(design['knobs'])
    specs.update({
        'wifi.channelWidthMhz': {'train': [20, 40, 80]},
        'wifi.apTxPowerDbm': {'train': [10, 20, 25]},
        'mobility.enabled': {'train': [False, True]},
        'churn.enabled': {'train': [False, True]},
        'wan.delayMs': {'train': [2, 10, 30]},
        # Realism options of the scenario (on by default): OFDMA, the dual-band AP and its steering
        # threshold, closed-loop calls and TCP camera uploads.
        'wifi.ofdma': {'train': ['off', 'dl', 'dl-ul']},
        'wifi.dualBand': {'train': [False, True]},
        'wifi.steerRssiDbm': {'train': [-80, -70, -60]},
        'traffic.call.adaptive': {'train': [False, True]},
        'traffic.camera.tcp': {'train': [False, True]},
    })
    groups = []
    for key, spec in specs.items():
        values = list(dict.fromkeys(spec['train'] + spec.get('heldOut', [])))
        reference = {'@mix': 'family', '@home': 'house'}.get(key)
        if reference is None:
            node = base
            for part in key.split('.'):
                node = node[part]
            reference = node
        if reference not in values:
            values.append(reference)
        levels = []
        for value in values:
            cfg = copy.deepcopy(base)
            for path, v in knob_updates(design, key, value).items():
                set_path(cfg, path, v)
            cfg['output']['prefix'] = ''
            levels.append(dict(value=value, config=cfg))
        groups.append(dict(key=key, reference=values.index(reference), levels=levels))
    return groups

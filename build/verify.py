import json
import os
import sys
import numpy as np
import soundfile as sf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ASSETS = os.path.join(ROOT, 'assets')
MIN_PEAK = 0.3


def fail(message):
    sys.exit(message)


def check_scale(entry):
    path = os.path.join(ASSETS, entry['sprite'])
    if not os.path.exists(path):
        fail(f'missing {entry["sprite"]}')
    audio, rate = sf.read(path)
    if abs(len(audio) / rate - entry['duration']) > 0.1:
        fail(f'{entry["sprite"]}: length does not match manifest')
    for i, (start, duration) in enumerate(entry['offsets']):
        segment = audio[int(start * rate):int((start + duration) * rate)]
        if len(segment) == 0 or np.max(np.abs(segment)) < MIN_PEAK:
            fail(f'{entry["name"]}: row {i} is silent')


def check_bank(bank, columns):
    if len(bank['patterns']) != columns:
        fail(f'{bank["name"]}: needs {columns} patterns')
    for pattern in bank['patterns']:
        if not 1 <= len(pattern) <= columns or max(pattern) <= 0:
            fail(f'{bank["name"]}: bad pattern {pattern}')


def main():
    path = os.path.join(ASSETS, 'manifest.json')
    if not os.path.exists(path):
        fail('missing assets/manifest.json')
    with open(path) as f:
        manifest = json.load(f)
    for entry in manifest['scales']:
        check_scale(entry)
    for bank in manifest['banks']:
        check_bank(bank, manifest['columns'])
    if not os.path.exists(os.path.join(ASSETS, manifest['reverb'])):
        fail('missing reverb')
    print(f'{len(manifest["scales"])} scales, {len(manifest["banks"])} banks')


if __name__ == '__main__':
    main()

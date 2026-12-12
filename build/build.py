import json
import os
import music
import patterns
import sprite
import tone

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ASSETS = os.path.join(ROOT, 'assets')

DEFAULTS = {
    'bank': 'euclid',
    'scale': 'minor pentatonic',
    'bpm': 160,
    'rows': [-1, 7, -1, 3, -1, 2, -1, 0],
    }

SETTINGS = {
    'stepsPerBeat': 4,
    'tempo': [60, 240],
    'tempoStep': 4,
    'plotSpan': 192,
    'accent': patterns.ACCENT,
    'offbeat': patterns.OFFBEAT,
    'gain': 0.42,
    'reverbSend': 0.1,
    'delaySend': 0.12,
    'delayTimes': [0.33, 0.22],
    'delayFeedback': 0.25,
    'delayTone': 3000,
    }


def register(midi):
    return min(1, max(0, (midi - music.BOTTOM) / (music.TOP - music.BOTTOM)))


def scale_entry(name):
    notes = music.scale_midi(name, patterns.ROWS)
    segments = [
        tone.render(music.hz(midi), pan, register(midi))
        for midi, pan in zip(notes, tone.pans(len(notes)))
        ]
    entry = sprite.write(segments, os.path.join(ASSETS, f'scale-{music.slug(name)}.mp3'))
    entry['name'] = name
    entry['label'] = name.capitalize()
    print(f'{name}: ' + ' '.join(music.spell(midi) for midi in notes))
    return entry


def main():
    os.makedirs(ASSETS, exist_ok=True)
    sprite.export(tone.reverb(1.2), os.path.join(ASSETS, 'reverb.mp3'))
    manifest = {
        'rows': patterns.ROWS,
        'columns': patterns.COLUMNS,
        'banks': [
            {'name': name, 'label': name.capitalize(), 'patterns': bank}
            for name, bank in patterns.BANKS.items()
            ],
        'scales': [scale_entry(name) for name in music.SCALES],
        'euclid': patterns.EUCLID_TABLE,
        'reverb': 'reverb.mp3',
        'defaults': DEFAULTS,
        'settings': SETTINGS,
        }
    with open(os.path.join(ASSETS, 'manifest.json'), 'w') as f:
        json.dump(manifest, f)


if __name__ == '__main__':
    main()

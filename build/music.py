SCALES = {
    'minor pentatonic': (0, 3, 5, 7, 10),
    'major pentatonic': (0, 2, 4, 7, 9),
    'dorian': (0, 2, 3, 5, 7, 9, 10),
    }

ROOT = 9
TOP = 79
BOTTOM = 49

NAMES = ['c', 'c#', 'd', 'eb', 'e', 'f', 'f#', 'g', 'ab', 'a', 'bb', 'b']


def hz(midi):
    return 440.0 * 2 ** ((midi - 69) / 12)


def in_scale(name, midi):
    return (midi - ROOT) % 12 in SCALES[name]


def snap_down(name, midi):
    n = midi
    while not in_scale(name, n):
        n -= 1
    return n


def scale_midi(name, count):
    targets = [
        TOP - (TOP - BOTTOM) * i / (count - 1)
        for i in range(count)
        ]
    notes = []
    for target in targets:
        n = snap_down(name, round(target))
        if notes and n >= notes[-1]:
            n = snap_down(name, notes[-1] - 1)
        notes.append(n)
    return notes


def spell(midi):
    return f'{NAMES[midi % 12]}{midi // 12 - 1}'


def slug(name):
    return name.replace(' ', '-')

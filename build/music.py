SCALES = {
    'minor pentatonic': (0, 3, 5, 7, 10),
    'major pentatonic': (0, 2, 4, 7, 9),
    'dorian': (0, 2, 3, 5, 7, 9, 10),
    'hirajoshi': (0, 2, 3, 7, 8),
    'whole tone': (0, 2, 4, 6, 8, 10),
    }

ROOT = 9
TOP = 72

NAMES = ['c', 'c#', 'd', 'eb', 'e', 'f', 'f#', 'g', 'ab', 'a', 'bb', 'b']


def hz(midi):
    return 440.0 * 2 ** ((midi - 69) / 12)


def scale_midi(name, count):
    degrees = SCALES[name]
    notes = []
    n = TOP
    while len(notes) < count:
        if (n - ROOT) % 12 in degrees:
            notes.append(n)
        n -= 1
    return notes


def spell(midi):
    return f'{NAMES[midi % 12]}{midi // 12 - 1}'


def slug(name):
    return name.replace(' ', '-')

ROWS = 8
COLUMNS = 16

CAFE = [
    '1010101010101010',
    '1000100010001000',
    '1101110111011101',
    '1001100110011001',
    '1101101010101010',
    '1010110101010101',
    '1100101000101001',
    '1011010100010100',
    '1000001000100000',
    '1001001001001000',
    '1010010100100100',
    '1000101001001010',
    '0100100100100100',
    '1001010010001001',
    '0010001001000100',
    '1000010000100001',
    ]

CAFE_VELOCITY = [127, 36, 64, 36, 127, 36, 64, 36, 127, 36, 72, 36, 127, 36, 90, 36]

EUCLID = [
    (1, 2), (2, 3), (3, 4), (2, 5), (3, 5), (3, 7), (4, 7), (3, 8),
    (5, 8), (4, 9), (5, 9), (4, 11), (5, 11), (5, 12), (5, 13), (7, 16),
    ]

ACCENT = 1.0
OFFBEAT = 0.6


def level(i):
    return ACCENT if i == 0 else OFFBEAT


def cafe(text):
    return [
        round(CAFE_VELOCITY[i] / 127, 2) if ch == '1' else 0
        for i, ch in enumerate(text)
        ]


def euclid(hits, length):
    return [
        level(i) if (i * hits) % length < hits else 0
        for i in range(length)
        ]


def meter(length):
    return [level(i) if i == 0 else 0 for i in range(length)]


EUCLID_TABLE = [
    [euclid(hits, length) for hits in range(length + 1)] if length > 0 else []
    for length in range(COLUMNS + 1)
    ]

BANKS = {
    'cafe': [cafe(text) for text in CAFE],
    'euclid': [euclid(hits, length) for hits, length in EUCLID],
    'meter': [meter(c + 1) for c in range(COLUMNS)],
    }

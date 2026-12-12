import numpy as np

SR = 44100
PAN_SPREAD = 0.3

LOW = {'level': 0.75, 'seconds': 1.6, 'decay': 0.8, 'damping': 0.8, 'tilt': -7.0, 'click': 0.02}
HIGH = {'level': 1.0, 'seconds': 0.6, 'decay': 0.22, 'damping': 0.4, 'tilt': -1.0, 'click': 0.07}

PARTIALS = [
    (1, 0.0, 0, 0.00),
    (2, -3.3, 6, 2.41),
    (3, -0.1, -2, 4.83),
    (4, -11.5, 10, 1.17),
    (5, -17.9, -4, 3.62),
    (6, -11.0, 5, 5.94),
    (7, -29.8, -7, 0.78),
    (8, -16.8, 8, 2.05),
    (10, -30.0, -3, 4.26),
    (12, -40.8, 6, 3.11),
    ]

rng = np.random.default_rng(7)


def voice(register):
    return {
        key: LOW[key] + (HIGH[key] - LOW[key]) * register
        for key in LOW
        }


def partial(freq, t, v, ratio, db, cents, phase):
    f = freq * ratio * 2 ** (cents / 1200)
    if f >= min(SR / 2, 16000):
        return np.zeros_like(t)
    gain = db + v['tilt'] * np.log2(ratio)
    decay = v['decay'] * ratio ** -v['damping']
    return 10 ** (gain / 20) * np.sin(2 * np.pi * f * t + phase) * np.exp(-t / decay)


def click(n, amount):
    t = np.arange(int(SR * 0.007)) / SR
    burst = rng.uniform(-1, 1, len(t)) * np.exp(-t / 0.0025)
    out = np.zeros(n)
    out[:len(burst)] = burst
    return amount * out


def envelope(n):
    i = np.arange(n)
    rise = np.minimum(1, i / (SR * 0.0012))
    fall = np.minimum(1, (n - 1 - i) / (SR * 0.07))
    return rise * fall


def pan_stereo(mono, pan):
    angle = (pan + 1) * np.pi / 4
    return np.column_stack([mono * np.cos(angle), mono * np.sin(angle)]) * np.sqrt(2)


def render(freq, pan, register):
    v = voice(register)
    n = int(SR * v['seconds'])
    t = np.arange(n) / SR
    mono = (
        sum(
            partial(freq, t, v, ratio, db, cents, phase)
            for ratio, db, cents, phase in PARTIALS
            )
        + click(n, v['click'])
        )
    mono = 0.8 * v['level'] * mono / np.max(np.abs(mono)) * envelope(n)
    return pan_stereo(mono, pan)


def pans(count):
    return [
        PAN_SPREAD - 2 * PAN_SPREAD * row / max(1, count - 1)
        for row in range(count)
        ]


def reverb(seconds):
    n = int(SR * seconds)
    fade = (1 - np.arange(n) / n) ** 2.5
    channels = [
        np.convolve(rng.uniform(-1, 1, n) * fade, [0.5, 0.3, 0.2], mode='same')
        for _ in range(2)
        ]
    stereo = np.column_stack(channels)
    return 0.9 * stereo / np.max(np.abs(stereo))

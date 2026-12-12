import os
import subprocess
import numpy as np
import soundfile as sf
from tone import SR

SLOT = 2.0


def export(audio, path):
    wav = path + '.wav'
    sf.write(wav, audio, SR)
    subprocess.run(
        ['ffmpeg', '-y', '-loglevel', 'error', '-i', wav, '-b:a', '160k', path],
        check=True,
        )
    os.remove(wav)


def layout(segments):
    slot = int(SR * SLOT)
    audio = np.zeros((slot * len(segments), 2))
    for i, segment in enumerate(segments):
        audio[i * slot:i * slot + len(segment)] = segment
    return audio


def offsets(segments):
    return [
        [round(i * SLOT, 4), round(len(segment) / SR, 4)]
        for i, segment in enumerate(segments)
        ]


def write(segments, path):
    export(layout(segments), path)
    return {
        'sprite': os.path.basename(path),
        'offsets': offsets(segments),
        'duration': SLOT * len(segments),
        }

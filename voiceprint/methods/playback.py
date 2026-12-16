"""Offline playback stress test. Exports only grouped counts, never waveforms or templates."""
from pathlib import Path
from random import Random
import argparse
import json
import numpy as np
import soundfile as sf
import soxr


def mix(x, y, db):
    """Zero-align and pad at the end. Ratio of energy across the entire mixture."""
    n = max(len(x), len(y))
    x, y = [np.pad(z, (0, n - len(z))) for z in (x, y)]
    a = np.linalg.norm(x) / (np.linalg.norm(y) * (10 ** (db / 20)))
    z = x + a * y
    return (z * (0.9 / np.max(np.abs(z)))).astype('float32')


def load_sv(path):
    import torch
    import torchaudio
    if not hasattr(torchaudio, 'set_audio_backend'):
        torchaudio.set_audio_backend = lambda _: None
    from modelscope.pipelines import pipeline
    from modelscope.utils.constant import Tasks
    sv = pipeline(Tasks.speaker_verification, model=str(path), device='gpu')
    sv.model.to('cuda:0').eval()

    @torch.inference_mode()
    def embed(x):
        v = np.asarray(sv([x], output_emb=True)['embs'], dtype='float32').reshape(192)
        return v / (np.linalg.norm(v) + 1e-8)
    return embed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('cam', type=Path)
    parser.add_argument('reference', type=Path)
    parser.add_argument('playbacks', type=Path)
    args = parser.parse_args()
    embed = load_sv(args.cam)
    registration, rate = sf.read(args.reference, dtype='float32')
    assert rate == 16000 and registration.ndim == 1 and len(registration) >= 480000
    ref = embed(registration[:80000])
    clips = [registration[i:i + 80000] for i in range(80000, 480000, 80000)]
    candidates = sorted(p for p in args.playbacks.glob('*.wav') if sf.info(p).duration >= 5)
    samples = Random(20261216).sample(candidates, 100)
    other = []
    for path in samples:
        y, fs = sf.read(path, dtype='float32', always_2d=True)
        other.append(soxr.resample(y.mean(axis=1), fs, 16000)[:80000])
    def score(group):
        scores = [float(embed(x) @ ref) for x in group]
        return dict(total=len(scores), passed=sum(s >= .3 for s in scores),
                    median=round(float(np.median(scores)), 3))
    counts = dict(eligible=len(candidates), clean=score(clips), playback=score(other))
    for db in [6, 0, -6]:
        counts[str(db)] = score(mix(clips[i % 5], y, db) for i, y in enumerate(other))
    print(json.dumps(counts))


if __name__ == '__main__':
    main()

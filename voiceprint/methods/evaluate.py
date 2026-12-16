"""Paired Mandarin experiment on AISHELL-1 test. No private data required."""
from pathlib import Path
from collections import defaultdict
from time import perf_counter
from random import Random
import argparse
import csv
import hashlib
import io
import json
import re
import unicodedata
import numpy as np
import pyarrow.parquet as pq
from rapidfuzz.distance.Levenshtein import distance
import soundfile as sf
import soxr
import torch
from playback import load_sv, mix

SHA = 'fbafec7a3a6d41ca6e2b7ff75620616bcd36ea53e7806fa031bd280599c649e6'
SCENES = ['clean', 'plus6', 'equal', 'minus6', 'absent']
SEED = 20261216


def text(raw):
    stripped = re.sub(r'<[^<>]*>', '', raw)
    return ''.join(c for c in unicodedata.normalize('NFKC', stripped).lower() if c.isalnum())


def corpus(path, repeat=False):
    with open(path, 'rb') as f:
        assert hashlib.file_digest(f, 'sha256').hexdigest() == SHA
    data = pq.ParquetFile(path)
    speakers, labels, selected = defaultdict(list), {}, {}
    for batch in data.iter_batches(columns=['name', 'text', 'duration']):
        for item in batch.to_pylist():
            name, seconds = item['name'], item['duration']
            labels[name] = text(item['text'])
            if 3 <= seconds <= 6 and re.fullmatch(r'[一-龥]+', labels[name]):
                speakers[name[6:11]].append((name, seconds))
    rng = Random(SEED)
    for key in sorted(speakers):
        pool = sorted(speakers[key])
        ref = rng.choice([u for u, t in pool if t >= 5])
        selected[key] = [ref] + rng.sample([u for u, t in pool if u != ref], 10)
    # Follow-up uses new enrollment and test utterances from the same speakers.
    if repeat:
        rng = Random(SEED + 1)
        for key in sorted(speakers):
            pool = sorted((u, t) for u, t in speakers[key] if u not in selected[key])
            ref = rng.choice([u for u, t in pool if t >= 5])
            selected[key] = [ref] + rng.sample([u for u, t in pool if u != ref], 10)
    needed = {name for group in selected.values() for name in group}
    assert len(needed) == 220
    waves = {}
    for batch in data.iter_batches(batch_size=64, columns=['name', 'audio']):
        for item in batch.to_pylist():
            if item['name'] in needed:
                x, sr = sf.read(io.BytesIO(item['audio']['bytes']), dtype='float32')
                assert sr == 16000 and x.ndim == 1
                waves[item['name']] = x
    assert len(waves) == len(needed)
    pairs = []
    for j in range(1, 11):
        keys = sorted(selected)
        rng.shuffle(keys)
        pairs.extend((selected[a][j], selected[b][j]) for a, b in zip(keys[::2], keys[1::2]))
    return pairs, {k: v[0] for k, v in selected.items()}, waves, labels


def timed(func):
    torch.cuda.synchronize()
    start = perf_counter()
    value = func()
    torch.cuda.synchronize()
    return value, round((perf_counter() - start) * 1000, 3)


def trials(pairs, waves):
    # Generate a mixture once and swap enrollment. Both directions use identical samples.
    for i, (a, b) in enumerate(pairs, 1):
        x, y = waves[a], waves[b]
        plus, both, minus = (mix(x, y, db) for db in (6, 0, -6))
        for target, other, signals in [(a, b, (x, plus, both, minus, y)),
                                      (b, a, (y, minus, both, plus, x))]:
            for scene, signal in zip(SCENES, signals):
                yield i, target, other, scene, signal


def playback_trials(pairs, waves, folder):
    candidates = sorted(p for p in folder.glob('*.wav') if 3 <= sf.info(p).duration <= 6)
    sounds = iter(Random(SEED).sample(candidates, 200))
    for i, pair in enumerate(pairs, 1):
        for target in pair:
            y, sr = sf.read(next(sounds), dtype='float32', always_2d=True)
            y = soxr.resample(y.mean(axis=1), sr, 16000)
            yield i, target, 'TTS', 'playback', mix(waves[target], y, 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('parquet', type=Path)
    parser.add_argument('cam', type=Path)
    parser.add_argument('sense', type=Path)
    parser.add_argument('research', type=Path, help='Parent directory of Unified-TS-ASR and ckpt')
    parser.add_argument('--debug', type=Path, help='Optional local decodes for inspection')
    parser.add_argument('--tts', type=Path, help='Optional additional experiment with local playback clips')
    parser.add_argument('--repeat', action='store_true', help='Run a disjoint second draw of utterances')
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    pairs, ref_ids, waves, labels = corpus(args.parquet, args.repeat)
    verify = load_sv(args.cam)
    from funasr import AutoModel
    from target_asr import FilmASR, TargetASR
    sense = AutoModel(model=str(args.sense), device='cuda:0', vad_model=None, punc_model=None,
                      ncpu=4, disable_update=True, check_latest=False, disable_pbar=True)
    film, attn = [cls(device='cuda:0', root=args.research) for cls in (FilmASR, TargetASR)]
    refs = {}
    for key, name in ref_ids.items():
        x = waves[name][:80000]
        assert len(x) == 80000
        refs[key] = verify(x), film.enroll(x), attn.enroll(x)

    def asr(x, itn=True):
        output = sense.generate(input=x, cache={}, language='auto', use_itn=itn,
            ban_emo_unk=False, hotword=['茉子', 'makosama', '解包', 'gemini'])
        return output[0]['text']

    def run(task):
        i, a, b, scene, x = task
        svref, fref, aref = refs[a[6:11]]
        # Even on rejection, run the ASR separately for threshold counterfactuals.
        # Charge its time and its output to the cascade ONLY when the gate opens.
        score, sv_ms = timed(lambda: float(verify(x) @ svref))
        # Reuse the same CPU FBank dither for both target choices and ITN settings.
        seed = int.from_bytes(hashlib.sha256(x.tobytes()).digest()[:8], 'big') % (2**31)
        torch.random.default_generator.manual_seed(seed)
        raw, sense_ms = timed(lambda: asr(x))
        e1, film_ms = timed(lambda: film.transcribe(x, fref))
        e2, attn_ms = timed(lambda: attn.transcribe(x, aref))
        ref = '' if scene == 'absent' else labels[a]
        row = dict(pair=i, target=a, other=b, enrollment=ref_ids[a[6:11]], scene=scene,
                   seconds=round(len(x)/16000, 4), cosine=round(score, 7), chars=len(ref),
                   sv_ms=sv_ms, sense_ms=sense_ms, film_ms=film_ms, attn_ms=attn_ms)
        # Unscored latency sensitivity control for number formatting.
        torch.random.default_generator.manual_seed(seed)
        decoded = dict(sense=text(raw), film=text(e1), attn=text(e2), noitn=text(asr(x, False)))
        for key, hyp in decoded.items():
            row[key + '_edits'] = distance(ref, hyp)
            row[key + '_length'] = len(hyp)
        return row, dict(**row, ref=ref, **decoded)

    tasks = list(trials(pairs, waves))
    if args.tts:
        tasks.extend(playback_trials(pairs, waves, args.tts))
    Random(SEED).shuffle(tasks)
    for t in tasks[:12]:
        run(t)
    rows, debug = [], []
    for pos, task in enumerate(tasks, 1):
        row, detail = run(task)
        rows.append(row)
        if row['scene'] != 'playback':
            debug.append(detail)
        if pos % 100 == 0:
            print(pos, 'of', len(tasks), flush=True)
    with open('repeat.csv' if args.repeat else 'trials.csv', 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda r: (r['pair'], r['target'], (SCENES + ['playback']).index(r['scene']))))
    if args.debug:
        args.debug.write_text(json.dumps(debug, ensure_ascii=False))


if __name__ == '__main__':
    main()

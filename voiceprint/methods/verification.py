"""All 20 x 200 enrollment pairs. Select a clean-speech cutoff on round one only."""
import argparse
from pathlib import Path
import csv
import json
import numpy as np
import torch
from evaluate import corpus
from playback import load_sv


def metrics(genuine, other, threshold):
    return dict(threshold=threshold, false_accept=int((other >= threshold).sum()),
                false_reject=int((genuine < threshold).sum()),
                impostor_pairs=len(other), genuine_pairs=len(genuine))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('parquet', type=Path)
    parser.add_argument('cam', type=Path)
    parser.add_argument('data', type=Path, help='Folder containing trials.csv and repeat.csv')
    args = parser.parse_args()
    torch.set_num_threads(4)
    embed = load_sv(args.cam)
    selected, report = None, {}
    for repeat, fname in [(False, 'trials'), (True, 'repeat')]:
        pairs, refs, waves, _ = corpus(args.parquet, repeat=repeat)
        templates = {spk: embed(waves[utt][:80000]) for spk, utt in refs.items()}
        genuine, other = [], []
        with (args.data / (fname + '.csv')).open() as f:
            rows = list(csv.DictReader(f))
        baseline = {r['target']: float(r['cosine']) for r in rows if r['scene'] == 'clean'}
        for pair in pairs:
            for name in pair:
                v = embed(waves[name])
                for spk, reg in templates.items():
                    score = float(reg @ v)
                    if name[6:11] == spk:
                        assert abs(score - baseline[name]) < 1e-4
                        genuine.append(score)
                    else:
                        other.append(score)
        g, o = np.array(genuine), np.array(other)
        assert (len(g), len(o)) == (200, 3800)
        if not repeat:
            # Minimum balanced error rate over a fixed grid. Lowest threshold wins ties.
            selected = min([i / 100 for i in range(-100,101)],
                           key=lambda t: int((o >= t).sum()) + 19 * int((g < t).sum()))
        report[fname] = []
        for t in [.30, .50, selected]:
            stats = metrics(g, o, t)
            stats['equal_missed'] = sum(r['scene'] == 'equal' and float(r['cosine']) < t for r in rows)
            report[fname].append(stats)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()

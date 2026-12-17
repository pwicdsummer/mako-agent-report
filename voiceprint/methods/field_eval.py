"""本地语音的离线一致性实验，只向标准输出写汇总 JSON。

python field_eval.py cam sense research head dual separator reference playbacks

参数依次为 CAM++ 和 SenseVoice 目录、目标说话人 ASR 目录、两份分类器
参数、分离模型目录、注册 WAV 和已获授权的合成回复 WAV 目录。
使用前 5 秒注册，随后五个互不重叠的 5 秒片段各参与 20 个混音。
同一录音、同一说话人、无人工逐字稿。指标只能描述输出的一致性。
两次都为空不算一致。干净输出非空而混音为空时，计入全部删除。
"""
import argparse
from contextlib import contextmanager, redirect_stderr, redirect_stdout
import json
import os
from pathlib import Path
from random import Random
import sys

SEED = 20261216
RATE = 16000
WINDOW = RATE * 5
ROUTES = 'agbdef'
TOTAL = 100


@contextmanager
def silent_dependencies():
    """抑制第三方库的路径、转写和进度显示，包括底层文件描述符输出。"""
    sys.stdout.flush()
    sys.stderr.flush()
    with open(os.devnull, 'w') as sink:
        saved = [os.dup(1), os.dup(2)]
        try:
            os.dup2(sink.fileno(), 1)
            os.dup2(sink.fileno(), 2)
            with redirect_stdout(sink), redirect_stderr(sink):
                yield
        finally:
            for fd, original in enumerate(saved, 1):
                os.dup2(original, fd)
                os.close(original)


def audio_set(reference, playbacks, repeat=False):
    """重用 playback.py 的抽样规则。音频仅在内存中传递。"""
    import numpy as np
    import soundfile as sf
    import soxr
    from playback import mix

    def check(x):
        if (x.shape != (WINDOW,) or x.dtype != np.float32
                or not np.isfinite(x).all() or not np.any(x)):
            raise ValueError('Invalid audio window')
        return x

    wave, rate = sf.read(reference, dtype='float32', frames=6 * WINDOW)
    if rate != RATE or wave.shape != (6 * WINDOW,):
        raise ValueError('Expected a 16 kHz mono recording of at least 30 s')
    enrollment = check(wave[:WINDOW].copy())
    clean = [check(wave[i * WINDOW:(i + 1) * WINDOW].copy()) for i in range(1, 6)]
    eligible = sorted(p for p in playbacks.glob('*.wav') if sf.info(p).duration >= 5)
    selected = Random(SEED).sample(eligible, TOTAL)
    if repeat:
        # Exclude the exploratory set and all 3–6 second playback candidates.
        fresh=[p for p in eligible if p not in selected and sf.info(p).duration>6]
        selected=Random(SEED+1).sample(fresh,TOTAL)
    if reference.resolve() in {p.resolve() for p in selected}:
        raise ValueError('Reference included among playbacks')

    def pairs():
        for i, path in enumerate(selected):
            y, sr = sf.read(path, dtype='float32', always_2d=True)
            tts = check(soxr.resample(y.mean(axis=1), sr, RATE)[:WINDOW])
            j = i % 5
            yield j, tts, check(mix(clean[j], tts, 0))

    return enrollment, clean, len(eligible), pairs()


def summarize(clean, pairs, eligible, decode):
    """decode 返回各路规范化文本。只保留五组干净输出与累加器。"""
    from rapidfuzz.distance.Levenshtein import distance

    baseline = [decode(x) for x in clean]
    stats = {key: dict(clean_nonempty=sum(bool(row[key]) for row in baseline),
                       mixed_nonempty=0, exact_nonempty=0, tts_nonempty=0,
                       compared_pairs=0, edits=0, clean_chars=0) for key in ROUTES}
    counts = [0] * len(clean)
    for j, tts, mixture in pairs:
        counts[j] += 1
        mixed, absent = decode(mixture), decode(tts)
        for key, row in stats.items():
            before, after = baseline[j][key], mixed[key]
            row['mixed_nonempty'] += int(bool(after))
            row['tts_nonempty'] += int(bool(absent[key]))
            if before:
                row['compared_pairs'] += 1
                row['exact_nonempty'] += int(before == after)
                row['clean_chars'] += len(before)
                row['edits'] += distance(before, after)
    if counts != [20] * 5:
        raise ValueError('Unexpected pair counts')
    for row in stats.values():
        chars = row['clean_chars']
        row['edit_ratio'] = row['edits'] / chars if chars else None
    return dict(seed=SEED, enrollment_seconds=5, clean_segments=5, uses_per_segment=20,
                eligible_playbacks=eligible, mixture_db=0, mixed_segments=TOTAL,
                tts_segments=TOTAL, metric='self_consistency_without_ground_truth',
                results=stats)


def run(args):
    enrollment, clean, eligible, pairs = audio_set(args.reference, args.playbacks)
    import torch
    from evaluate_presence import Bench
    from dual import DualASR
    from selective_input import SelectiveInput, MossSeparator

    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    # Bench 初始化一次 playback.load_sv。六路共享参考音频与相同归一化。
    bench = Bench(args.cam, args.sense, args.research, args.head)
    bench.e = DualASR(bench.d, bench.verify, args.dual)
    bench.f = SelectiveInput(bench.e, MossSeparator(device='cuda:0', root=args.separator, bf16=True))
    refs = bench.enroll(enrollment)

    def decode(wave):
        return bench.run(wave, refs, list(ROUTES))[0]

    return summarize(clean, pairs, eligible, decode)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('cam', 'sense', 'research', 'head', 'dual', 'separator', 'reference', 'playbacks'):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    try:
        with silent_dependencies():
            result = run(args)
    except Exception as exc:
        # 异常正文及调用栈可能包含路径或输入内容。
        raise SystemExit('Evaluation failed (' + type(exc).__name__ + '). Check inputs and dependencies.') from None
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()

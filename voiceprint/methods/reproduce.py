"""可移植的 3 秒快检、整段验证课堂实验（CPU，无需私有工程、麦克风或 ASR）。

默认读取 ModelScope 官方权重内的三份示例。显式传入 --model 可完全离线。
  python reproduce.py --model ./v1.0.0
  python reproduce.py --model ./v1.0.0 --enroll my-reference.wav --clips ./test-wavs

模型标识为 damo/speech_campplus_sv_zh-cn_16k-common，版本 v1.0.0。
仅统计 VAD 和声纹两阶段。整段通过意味着会交给 ASR，不能推出一定会发消息。
用自备文件时请事先确认使用授权，并保证测试目录不包含注册音频。
"""
import argparse
import json
import os
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--model', type=Path, help='本地模型快照目录。未提供时首次从 ModelScope 下载')
parser.add_argument('--enroll', type=Path, help='注册 WAV 或已经提取的 192 维 NPY 向量')
parser.add_argument('--clips', type=Path, help='测试目录，仅读取当前层的 *.wav')
args = parser.parse_args()
if bool(args.enroll) != bool(args.clips):
    parser.error('请同时提供 --enroll 与 --clips，或省略两者以使用官方示例')

os.environ['CUDA_VISIBLE_DEVICES'] = ''
import numpy as np
import torch
import torchaudio
import soundfile as sf
from silero_vad import load_silero_vad
from silero_vad.utils_vad import VADIterator

# 新版 torchaudio 移除了旧接口。这里只向模型传入已读入内存的波形。
if not hasattr(torchaudio, 'set_audio_backend'):
    torchaudio.set_audio_backend = lambda _backend: None
from modelscope.pipelines import pipeline
from modelscope.utils.constant import Tasks

torch.set_num_threads(3)
SR, BLOCK, MIN_SCORE = 16000, 512, 0.30
directory = args.model
if directory is None:
    from modelscope import snapshot_download
    directory = Path(snapshot_download('damo/speech_campplus_sv_zh-cn_16k-common', revision='v1.0.0'))
sv = pipeline(Tasks.speaker_verification, model=str(directory.resolve()), device='cpu')
sv.model.to('cpu').eval()
vad = load_silero_vad()


def load(path):
    wave, rate = sf.read(path, dtype='float32', always_2d=True)
    audio = torch.from_numpy(wave[:, 0].copy())
    return torchaudio.functional.resample(audio, rate, SR).numpy()


def vector(wave):
    return sv([wave], output_emb=True)['embs'].flatten().astype('float32')


def unit(v):
    if v.shape != (192,) or not np.isfinite(v).all() or np.linalg.norm(v) < 1e-8:
        raise ValueError('声纹向量应有 192 维、非零且全部有限')
    return v / (np.linalg.norm(v) + 1e-8)


def score(wave):
    return float(np.dot(target, unit(vector(wave))))


def intervals(wave):
    """模拟无抖动的桌面音频流。起止均使用 VAD 发出相应事件的当前帧。"""
    stream = VADIterator(vad, threshold=0.5, sampling_rate=SR,
                         min_silence_duration_ms=300, speech_pad_ms=30)
    padded = np.pad(wave, (0, SR + (-(len(wave) + SR)) % BLOCK))
    start, checked = None, False
    for i in range(0, len(padded), BLOCK):
        stop = i + BLOCK
        event = stream(torch.from_numpy(padded[i:stop])) or {}
        if 'start' in event:
            start, checked = i, False
        elif 'end' in event:
            assert start is not None
            yield 'final', padded[start:stop]
            start = None
        elif start is not None and not checked and i - start >= 3 * SR:
            # 第 95 块与第 1 块相隔 94 × 32 ms。包括两端共 3.04 s。
            checked = True
            yield 'quick', padded[start:stop]
    assert start is None


def distribution(scores):
    edges = [-1., -.15, -.12, -.09, -.06, -.03, 0., .03, .06, .09, .12, .15, .30, 1.]
    return dict(bin_edges=edges, counts=np.histogram(scores, bins=edges)[0].tolist(),
                checked=len(scores), accepted=sum(s >= MIN_SCORE for s in scores),
                quantiles_min_q1_q2_q3_max=np.round(np.quantile(scores, [0,.25,.5,.75,1]), 5).tolist() if scores else [])


@torch.inference_mode()
def measure(files):
    if not files:
        raise ValueError('测试目录中没有 *.wav 文件')
    quick, final, segments, samples = [], [], 0, 0
    for path in files:
        wave = load(path)
        samples += len(wave)
        for kind, piece in intervals(wave):
            if kind == 'quick':
                assert len(piece) == 95 * BLOCK
                quick.append(score(piece))
            else:
                segments += 1
                if len(piece) >= SR // 2:
                    final.append(score(piece))
    return dict(files=len(files), seconds=round(samples / SR, 4), VAD_segments=segments,
                quick=distribution(quick), final=distribution(final))


with torch.inference_mode():
    examples = directory / 'examples'
    reference = args.enroll or examples / 'speaker1_a_cn_16k.wav'
    if reference.suffix.lower() == '.npy':
        target = unit(np.load(reference, allow_pickle=False).flatten().astype('float32'))
    else:
        target = unit(vector(load(reference)))
    if args.clips:
        paths = sorted(args.clips.glob('*.wav'))
        if reference.resolve() in {p.resolve() for p in paths}:
            parser.error('测试目录中包含注册文件，请将两者分开')
        output = measure(paths)
    else:
        output = {}
        for label, name in [('same_speaker','speaker1_b'), ('other_speaker','speaker2_a')]:
            path = examples / (name + '_cn_16k.wav')
            output[label] = dict(whole_file_cosine=round(score(load(path)), 5), **measure([path]))
    print(json.dumps(output, indent=2))

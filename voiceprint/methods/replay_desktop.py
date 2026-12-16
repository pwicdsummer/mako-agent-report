"""Desktop VAD + speaker verification, offline direct waveform replay.

Run from a checkout with the project's Python environment, cached CAM++,
enrolled embedding and your own TTS fixtures. No microphone or ASR is opened.
    .venv/bin/python -B replay_desktop.py . > desktop-summary.json

A second listener is initialized with a missing template path, without
changing any files. Both see the same VAD segments. Stub ASR models count
calls and return empty text. The counts do not measure sent chat messages.

This is a counterfactual test. It emulates an always-open Wait interval and
a silent tail for each independent file. There is no device, room, queue or
wait deadline in this simulation. The enrolled recording is a sanity check
ONLY; it is not an independent positive test set.
"""
import argparse
import contextlib
from importlib.metadata import version
import io
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('project', type=Path)
parser.add_argument('--tts', type=Path, help='Directory containing mono *.wav samples')
parser.add_argument('--limit', type=int, help='Optional smoke-test limit')
args = parser.parse_args()
project = args.project.resolve()
sys.path.insert(0, str(project))
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['MODELSCOPE_OFFLINE'] = '1'

from core import voice_listener as vl
import numpy as np
import soundfile as sf
import torch
import torchaudio
from silero_vad import load_silero_vad
from silero_vad.utils_vad import VADIterator
from modelscope.pipelines import pipeline
from modelscope.utils.constant import Tasks

torch.set_num_threads(3)
rate, block, threshold = vl.SAMPLE_RATE, vl.BLOCK_SIZE, vl.VOICE_MATCH_THRESHOLD
assert (rate, block, threshold, vl.VAD_THRESHOLD, vl.MIN_SILENCE_MS) == (16000, 512, 0.3, 0.5, 300)
cache = project / '.modelscope_cache/models/damo--speech_campplus_sv_zh-cn_16k-common/snapshots/v1.0.0'
speaker = pipeline(Tasks.speaker_verification, model=str(cache), device='cpu')
speaker.model.to('cpu').eval()

# Use a local time surrogate only inside voice_listener. The 95th block
# arrives 94 * 32 ms after the first one. Its snapshot includes both ends.
clock = SimpleNamespace(now=0., time=lambda: clock.now)
vl.time = clock

class ASRCounter:
    def __init__(self):
        self.calls = 0

    def generate(self, **arguments):
        self.calls += 1
        return [{"text": ""}]

missing_counter, ready_counter = ASRCounter(), ASRCounter()

class Capture:
    def __init__(self):
        self.reset()
    def reset(self):
        self.presence, self.wait, self.final = [], [], []
        self.signals = 0
    def score(self, inputs, output_emb):
        out = speaker(inputs, output_emb=output_emb)
        v, ref = out['embs'].flatten(), listener._target_embedding
        self.cosine = float(np.dot(v / (np.linalg.norm(v) + 1e-8), ref / (np.linalg.norm(ref) + 1e-8)))
        return out
    def signal(self):
        self.signals += 1
    def submit(self, method, audio):
        self.cosine = None
        with contextlib.redirect_stdout(io.StringIO()):
            if method == listener._quick_voicelock_check:
                assert len(audio) == 95 * block
                n = self.signals
                method(audio)
                assert self.cosine is not None and (self.signals - n) == int(self.cosine >= threshold)
                self.wait.append(self.cosine)
            elif method == listener._transcribe_with_voicelock:
                missing_start, ready_start = missing_counter.calls, ready_counter.calls
                missing._transcribe_with_voicelock(audio)
                assert missing_counter.calls == missing_start + 1
                method(audio)
                accepted = ready_counter.calls == ready_start + 1
                assert (self.cosine is None) == (len(audio) < rate // 2)
                assert accepted == (self.cosine is not None and self.cosine >= threshold)
                self.final.append(self.cosine)
            else:
                raise ValueError(method)

capture = Capture()
with contextlib.redirect_stdout(io.StringIO()):
    listener = vl.VoiceListener(asr_pool=capture, funasr_model=ready_counter)
    original = vl.EMBEDDING_PATH
    try:
        vl.EMBEDDING_PATH = str(Path(original).with_suffix('.missing-test'))
        assert not Path(vl.EMBEDDING_PATH).exists()
        missing = vl.VoiceListener(asr_pool=capture, funasr_model=missing_counter)
        assert missing._target_embedding is None and not missing.is_voicelock_active
    finally:
        vl.EMBEDDING_PATH = original
    assert listener._target_embedding is not None
    listener._sv_pipeline = capture.score
    listener._voicelock_available = True
    listener._is_running = True
    listener.start_wait_monitoring()
    listener.speech_presence.connect(lambda value: capture.presence.append(value))
    listener.voice_activity_during_wait.connect(capture.signal)
    vad = load_silero_vad()

@torch.inference_mode()
def replay(path):
    capture.reset()
    listener._audio_buffer = []
    listener._vad_iterator = VADIterator(vad, threshold=vl.VAD_THRESHOLD, sampling_rate=rate,
                                        min_silence_duration_ms=vl.MIN_SILENCE_MS, speech_pad_ms=30)
    signal, sr = sf.read(path, dtype="float32")
    assert signal.ndim == 1
    seconds = len(signal) / sr
    signal = torchaudio.functional.resample(torch.from_numpy(signal), sr, rate).numpy()
    signal = np.pad(signal, (0, rate + (-(len(signal) + rate)) % block))
    for i in range(0, len(signal), block):
        clock.now = 1. + i / rate
        listener._audio_callback(signal[i:i+block], block, None, None)
    assert capture.presence == [True, False] * len(capture.final)
    assert not listener._audio_buffer
    return seconds, capture.wait, capture.final

def stats(scores):
    edges = [-1.0, -.15, -.12, -.09, -.06, -.03, 0., .03, .06, .09, .12, .15, .30, 1.]
    return dict(bin_edges=edges, counts=np.histogram(scores, bins=edges)[0].tolist(), checked=len(scores), accepted=sum(s >= threshold for s in scores),
                quantiles_min_q1_q2_q3_max=np.round(np.quantile(scores,[0,.25,.5,.75,1]),5).tolist() if scores else [])

def summary(files):
    missing_counter.calls = ready_counter.calls = 0
    rows = []
    for i, f in enumerate(files):
        rows.append(replay(f))
        if (i + 1) % 100 == 0:
            print(f'{i+1}/{len(files)} files', file=sys.stderr, flush=True)
    return dict(asr_calls_missing_template=missing_counter.calls,
                asr_calls_ready=ready_counter.calls,
                files=len(rows), seconds=round(sum(d for d,_,_ in rows), 4),
                files_with_VAD_start=sum(bool(f) for _,_,f in rows),
                files_with_quick_check=sum(bool(q) for _,q,_ in rows),
                files_with_wait_signal=sum(any(s >= threshold for s in q) for _,q,_ in rows),
                files_with_final_pass=sum(any(s is not None and s >= threshold for s in f) for _,_,f in rows),
                VAD_segments=sum(len(f) for _,_,f in rows),
                quick=stats([s for _,q,_ in rows for s in q]),
                final=stats([s for _,_,f in rows for s in f if s is not None]))

files = sorted((args.tts or project / 'data/voice_data').glob('*.wav'))[:args.limit]
assert files
result = dict(versions={p:version(p) for p in ['silero-vad', 'modelscope', 'numpy', 'torch', 'torchaudio']},
              threshold=threshold, quick_samples=95*block, enrollment_sanity_check=summary([Path(vl.WARMUP_AUDIO_PATH)]),
              tts=summary(files))
print(json.dumps(result, ensure_ascii=False, indent=2))

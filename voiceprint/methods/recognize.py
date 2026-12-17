"""Run a local WAV file through target-speaker ASR with learned rejection."""
import argparse
import json
from pathlib import Path
import numpy as np
import soundfile as sf
import soxr
from presence_encoder import PresenceASR, FEATURE_NAMES, HERE


class SelectiveASR(PresenceASR):
    def __init__(self, head, **kwargs):
        super().__init__(**kwargs)
        data=json.loads(Path(head).read_text())
        if data['base_sha256']!=self.sha256:
            raise ValueError('Head and ASR weights do not match')
        self.coef=np.array(data['weights'],dtype=np.float64)
        self.bias=float(data['bias'])
        self.cutoff=float(data['cutoff'])
        if (self.coef.shape!=(len(FEATURE_NAMES),) or not np.isfinite(self.coef).all()
                or not np.isfinite([self.bias,self.cutoff]).all()):
            raise ValueError('Invalid presence parameters')

    def recognize(self, audio, ref):
        hypothesis,x=self.transcribe_with_features(audio,ref)
        score=float(self.coef@x+self.bias)
        return (hypothesis if score>=self.cutoff else ''),score


def load(filename):
    audio,sr=sf.read(filename,dtype='float32',always_2d=True)
    mono=soxr.resample(audio.mean(axis=1),sr,16000)
    if len(mono)<8000 or not np.isfinite(mono).all():
        raise ValueError('Expected at least half a second of audio')
    return mono


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('enrollment',type=Path,help='Speaker reference WAV (first 5 seconds)')
    parser.add_argument('speech',type=Path,help='Test utterance WAV')
    parser.add_argument('--head',type=Path,default=HERE.parent/'data'/'presence.json')
    parser.add_argument('--research',type=Path,default=HERE)
    parser.add_argument('--device',default='cpu')
    args=parser.parse_args()
    model=SelectiveASR(args.head,device=args.device,root=args.research)
    ref=model.enroll(load(args.enrollment))
    result,score=model.recognize(load(args.speech),ref)
    print(json.dumps(dict(accepted=score>=model.cutoff,transcript=result),ensure_ascii=False))

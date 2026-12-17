"""Local, offline speech input with selective two-source identity checks (F)."""
import argparse
import json
from pathlib import Path
import torch
from dual import DualASR
from evaluate import text
from playback import load_sv
from recognize import SelectiveASR, load
from moss_sep import MossSeparator

HERE = Path(__file__).resolve().parent


class SelectiveInput:
    def __init__(self, dual, separator):
        self.dual = dual
        self.separator = separator

    def enroll(self, wav):
        x = wav[:80000]
        return self.dual.verify(x), self.dual.model.enroll(x)

    def recognize(self, x, refs):
        # ASR runs exactly once. Separation is used only to confirm presence.
        proposal, score = self.dual.propose(x, refs)
        if not text(proposal):
            return '', score, 'empty', None
        if score >= 3.0:
            return proposal, score, 'accept', None
        if score < -2.5:
            return '', score, 'reject', None
        best = max(float(self.dual.verify(y) @ refs[0]) for y in self.separator.separate(x))
        return (proposal if best >= .58 else ''), score, 'separate', best


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('cam',type=Path)
    p.add_argument('registration',type=Path)
    p.add_argument('speech',type=Path)
    p.add_argument('--data',type=Path,default=HERE.parent/'data')
    p.add_argument('--research',type=Path,default=HERE)
    p.add_argument('--separator',type=Path,default=HERE)
    args=p.parse_args()
    torch.set_num_threads(4)
    verifier=load_sv(args.cam)
    model=SelectiveASR(args.data/'presence.json',device='cuda:0',root=args.research)
    system=SelectiveInput(DualASR(model,verifier,args.data/'dual.json'),
                          MossSeparator(device='cuda:0',root=args.separator,bf16=True))
    refs=system.enroll(load(args.registration))
    out,_,route,_=system.recognize(load(args.speech),refs)
    print(json.dumps(dict(route=route,transcript=out),ensure_ascii=False))

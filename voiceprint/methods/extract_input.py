"""Extract a matching speech track before passing it to the project's ASR."""
import argparse
from pathlib import Path
import json
import numpy as np
from playback import load_sv
from recognize import load
from evaluate import text
import torch

HERE=Path(__file__).resolve().parent


def setup(separator,folder):
    if separator=='moss':
        from moss_sep import MossSeparator
        return MossSeparator(device='cuda:0',root=folder,bf16=True)
    from tda_sep import TDASeparator
    return TDASeparator(device='cuda:0',root=folder)


class TrackInput:
    def __init__(self,cam,sense,sep=None):
        from funasr import AutoModel
        self.verify=load_sv(cam)
        self.sense=AutoModel(model=str(sense),device='cuda:0',vad_model=None,punc_model=None,
                             ncpu=4,disable_update=True,check_latest=False,disable_pbar=True)
        self.separator=sep

    def asr(self,x):
        res=self.sense.generate(input=x,cache={},language='auto',use_itn=True,
            ban_emo_unk=False,hotword=['茉子','makosama','解包','gemini'])
        return res[0]['text']

    def original(self,x,v):
        return self.asr(x) if float(self.verify(x)@v)>=.30 else ''

    def select(self,x,v):
        sources=self.separator.separate(x)
        scores=[float(self.verify(y)@v) for y in sources]
        k=int(np.argmax(scores))
        return sources[k],scores[k]

    def recognize(self,x,v):
        y,score=self.select(x,v)
        return (self.asr(y) if score>=.58 else ''),score,y


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['cam','sense','registration','speech']:
        p.add_argument(name,type=Path)
    p.add_argument('--model',choices=['moss','tda'],default='moss')
    p.add_argument('--separator',type=Path,default=HERE)
    args=p.parse_args()
    torch.set_num_threads(4)
    model=TrackInput(args.cam,args.sense,setup(args.model,args.separator))
    reference=model.verify(load(args.registration)[:80000])
    result,_,_=model.recognize(load(args.speech),reference)
    print(json.dumps(dict(transcript=text(result)),ensure_ascii=False))

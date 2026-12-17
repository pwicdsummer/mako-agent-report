"""Compare actual end-to-end inference calls on held-out target and interfering speakers."""
import argparse
import csv
import hashlib
import json
from random import Random
from pathlib import Path
import numpy as np
import torch
from rapidfuzz.distance.Levenshtein import distance
from playback import load_sv
from evaluate import text, timed
from next_data import TRAIN,TEST,SEED,generate, CROP
from recognize import SelectiveASR


class Bench:
    def __init__(self, cam, sense, research, head):
        self.verify=load_sv(cam)
        from funasr import AutoModel
        self.sense=AutoModel(model=str(sense),device='cuda:0',vad_model=None,punc_model=None,
                             ncpu=4,disable_update=True,check_latest=False,disable_pbar=True)
        self.d=SelectiveASR(head,device='cuda:0',root=research)

    def enroll(self, x):
        return self.verify(x),self.d.enroll(x)

    def run(self,x,refs,order):
        v,ref=refs

        def gate_sense():
            score=float(self.verify(x)@v)
            if score<.30:return '',score
            result=self.sense.generate(input=x,cache={},language='auto',use_itn=True,
                ban_emo_unk=False,hotword=['茉子','makosama','解包','gemini'])
            return result[0]['text'],score

        def gate_film():
            score=float(self.verify(x)@v)
            if score<.30:return '',score
            return self.d.transcribe(x,ref),score

        calls=dict(a=gate_sense,g=gate_film,b=lambda:(self.d.transcribe(x,ref),None),
                   d=lambda:self.d.recognize(x,ref))
        if 'e' in order:
            calls['e']=lambda:self.e.recognize(x,refs)
        if 'f' in order:
            calls['f']=lambda:self.f.recognize(x,refs)
        seed=int.from_bytes(hashlib.sha256(x.tobytes()).digest()[:8],'big')%(2**31)
        torch.random.default_generator.manual_seed(seed)
        raw={}
        for k in order:
            raw[k]=timed(calls[k])
        assert abs(raw['a'][0][1]-raw['g'][0][1])<.0001
        result={k:text(raw[k][0][0]) for k in calls}
        assert result['g'] == (result['b'] if raw['g'][0][1]>=.3 else '')
        assert result['d'] == (result['b'] if raw['d'][0][1]>=self.d.cutoff else '')
        if 'e' in order:
            assert result['e'] == (result['b'] if raw['e'][0][1]>=self.e.cut else '')
        info={k+'_ms':raw[k][1] for k in calls}
        if 'f' in order:
            _,combined,route,best=raw['f'][0]
            assert abs(combined-raw['e'][0][1])<.001
            retain=route=='accept' or (route=='separate' and best>=.58)
            assert result['f']==(result['b'] if retain else '')
            info.update(combined=round(combined,7),f_route=route,
                        f_peak=round(best,7) if best is not None else '')
        return result,info,raw['a'][0][1],raw['d'][0][1]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ['parquet','cam','sense','research','previous','head']:
        p.add_argument(key,type=Path)
    p.add_argument('--confirm',action='store_true',help='New utterances, same held-out speakers')
    p.add_argument('--dual',type=Path)
    p.add_argument('--separator',type=Path)
    p.add_argument('--tts',type=Path)
    p.add_argument('--output',type=Path,default=Path('heldout.csv'))
    args=p.parse_args()
    torch.set_num_threads(4)
    assert tuple(json.loads(args.head.read_text())['speakers'])==TRAIN
    templates,tasks=generate((args.parquet,args.previous),TEST,args.tts,args.confirm)
    system=Bench(args.cam,args.sense,args.research,args.head)
    if args.dual:
        from dual import DualASR
        system.e=DualASR(system.d,system.verify,args.dual)
    if args.separator:
        from selective_input import SelectiveInput, MossSeparator
        assert args.dual
        system.f=SelectiveInput(system.e,MossSeparator(device='cuda:0',root=args.separator,bf16=True))
    refs={k:system.enroll(x) for k,(_,x) in templates.items()}
    tasks=list(tasks)
    rng=Random(SEED)
    rng.shuffle(tasks)
    results=[]
    for i,(target,j,scene,u,v,x,label) in enumerate(tasks[:16]+tasks):
        order=list('agbdef' if args.separator else 'agbde' if args.dual else 'agbd')
        rng.shuffle(order)
        out,ms,cosine,score=system.run(x,refs[target],order)
        if i<16: continue
        row=dict(target=target,trial=j,scene=scene,enrollment=templates[target][0],
                 first=u,second=v,seconds=round(len(x)/16000,4),chars=len(label),
                 cosine=round(cosine,7),presence_score=round(score,7),**ms)
        for k,decoded in out.items():
            row[k+'_length']=len(decoded)
            row[k+'_edits']=distance(label,decoded) if scene not in CROP else ''
        results.append(row)
        if len(results)%100==0:print(len(results),'/',len(tasks), flush=True)
    with args.output.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(results[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(sorted(results,key=lambda r:(r['target'],r['trial'],r['scene'])))


if __name__=='__main__':
    main()

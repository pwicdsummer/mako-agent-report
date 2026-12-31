"""Matched speech/noise control. Requires only public AISHELL-1 data and model weights.

Each source sentence is used at every level of both interference types. A fixed
random phase gives a noise control with the interferer's whole-clip magnitude
spectrum, length and energy. No private waveforms or transcriptions are read.
"""
from pathlib import Path
from random import Random
import argparse
import csv
import hashlib
import numpy as np
import torch
from rapidfuzz.distance.Levenshtein import distance
from next_data import generate, TEST
from playback import mix
from evaluate import text, timed
from extract_input import TrackInput, setup
from recognize import SelectiveASR
from dual import DualASR
from selective_input import SelectiveInput

SEED = 20261231
LEVELS = [('minus6',-6),('equal',0),('plus6',6)]


def surrogate(y, rng):
    spec=np.fft.rfft(y.astype(np.float64))
    band=spec[1:-1] if len(y)%2==0 else spec[1:]
    band[:] *= np.exp(1j*rng.uniform(-np.pi,np.pi,len(band)))
    z=np.fft.irfft(spec,n=len(y)).astype(np.float32)
    assert np.isclose(np.linalg.norm(y),np.linalg.norm(z),rtol=1e-5)
    return z


def build(parquet, data):
    templates, tasks=generate((parquet, data),TEST,confirm=True)
    groups={}
    for s,j,scene,u,v,x,ref in tasks:
        groups.setdefault((s,j),{})[scene]=(u,v,x,ref)
    rng=np.random.default_rng(SEED)
    items=[]
    for (s,j),g in sorted(groups.items()):
        name,_,target,label=g['clean']
        other,_,interferer,_=g['absent']
        z=surrogate(interferer,rng)
        for key in ['clean','absent','double']+[k for k,db in LEVELS]:
            u,v,x,ref=g[key]
            items.append((s,j,u,v,key,x,ref))
        for key,db in LEVELS:
            assert g[key][1]==other and np.array_equal(mix(target,interferer,db),g[key][2])
            items.append((s,j,name,other,'noise_'+key,mix(target,z,db),label))
    assert len(items)==1800
    return templates,items


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ('parquet','cam','sense','research','separator','data'):
        p.add_argument(arg,type=Path)
    p.add_argument('--out',type=Path,default=Path('interference.csv'))
    args=p.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    templates,items=build(args.parquet,args.data)
    track=TrackInput(args.cam,args.sense,setup('moss',args.separator))
    speaker=SelectiveASR(args.data/'presence.json',device='cuda:0',root=args.research)
    fused=DualASR(speaker,track.verify,args.data/'dual.json')
    selective=SelectiveInput(fused,track.separator)
    refs={s:selective.enroll(x) for s,(_,x) in templates.items()}
    rng=Random(SEED)
    rng.shuffle(items)
    rows=[]
    for i,(s,j,u,v,scene,x,ref) in enumerate(items[:16]+items):
        r=refs[s]
        def original():
            score=float(track.verify(x)@r[0])
            return (track.asr(x) if score>=.30 else ''),score
        calls=dict(raw=lambda:(track.asr(x),), a=original,
                   b=lambda:(speaker.transcribe(x,r[1]),),
                   f=lambda:selective.recognize(x,r),
                   h=lambda:track.recognize(x,r[0]))
        seed=int.from_bytes(hashlib.sha256(x.tobytes()).digest()[:8],'big')%(2**31)
        out={}
        order=list(calls)
        rng.shuffle(order)
        scores={}
        for method in order:
            torch.random.default_generator.manual_seed(seed)
            record,ms=timed(calls[method])
            scores[method]=record
            out[method]=(text(record[0]),ms)
        cosine=scores['a'][1]
        assert out['a'][0]==(out['raw'][0] if cosine>=.30 else '')
        assert out['f'][0] in ('',out['b'][0])
        if i<16: continue
        row=dict(target=s,trial=j,scene=scene,enrollment=templates[s][0],first=u,second=v,
                 chars=len(ref),cosine=round(cosine,7),f_route=scores['f'][2],
                 h_peak=round(scores['h'][1],7))
        for key in calls:
            hyp,ms=out[key]
            row[key+'_length']=len(hyp)
            row[key+'_edits']=distance(ref,hyp)
            row[key+'_ms']=ms
        rows.append(row)
        if len(rows)%100==0: print(len(rows),'of',len(items),flush=True)
    with args.out.open('w',newline='') as stream:
        w=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(sorted(rows,key=lambda r:(r['target'],r['trial'],r['scene'])))


if __name__=='__main__':
    main()

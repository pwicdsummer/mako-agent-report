"""Private local replay. Export only acoustic and text consistency aggregates."""
import argparse
from pathlib import Path
import json
from statistics import median
import numpy as np
from rapidfuzz.distance.Levenshtein import distance
import torch
from evaluate import text,timed
from summarize import p95
from extract_input import TrackInput,setup
from field_eval import silent_dependencies,audio_set


def sisdr(ref,estimate):
    x=ref.astype('float64')-np.mean(ref)
    y=estimate.astype('float64')-np.mean(estimate)
    target=x*(y@x)/(x@x)
    return float(10*np.log10((target@target)/max(1e-12,np.sum((target-y)**2))))


def run(a):
    torch.set_num_threads(4)
    torch.manual_seed(20261216)
    enrollment,clean,_,pairs=audio_set(a.reference,a.playbacks,a.repeat)
    pairs=list(pairs)
    system=TrackInput(a.cam,a.sense)
    v=system.verify(enrollment)
    def reset():
        if a.repeat:
            torch.manual_seed(20261217)
    raw=[]
    for x in clean:
        reset()
        raw.append(system.original(x,v))
    ref=[text(x) for x in raw]
    assert all(ref)
    out=dict(pairs=len(pairs),clean_segments=len(clean),seed=20261216+int(a.repeat),
             reference_chars=sum(map(len,ref))*20)
    for k in ['original','moss','tda']:
        if k!='original':
            system.separator=setup(k,a.separator)
        def decode(x):
            reset()
            if k=='original':
                return text(system.original(x,v)),x
            raw,score,y=system.recognize(x,v)
            return text(raw),y
        clean_decodes=[decode(x)[0] for x in clean]
        exact=edits=nout=ntts=0
        by_clip=[0]*5
        sdr=[]
        times=[]
        for j,tts,mix in pairs:
            (hyp,y),t=timed(lambda:decode(mix))
            times.append(t)
            ntts+=bool(decode(tts)[0])
            sdr.append(sisdr(clean[j],y))
            exact+=hyp==ref[j]
            edits+=distance(hyp,ref[j])
            by_clip[j]+=distance(hyp,ref[j])
            nout+=bool(hyp)
        out[k]=dict(clean_emitted=sum(bool(h) for h in clean_decodes),
                    clean_exact=sum(x==y for x,y in zip(ref,clean_decodes)),
                    mixed_emitted=nout,tts_emitted=ntts,mixed_exact=exact,edits=edits,
                    edit_ratio_pct=round(100*edits/out['reference_chars'],2),
                    median_sisdr_db=round(median(sdr),2),positive_sisdr=sum(s>0 for s in sdr),
                    mixed_median_ms=round(median(times),2),mixed_p95_ms=round(p95(times),2))
        if a.repeat:
            out[k]['clip_edit_ratio_pct_sorted']=sorted(round(100*s/(20*len(r)),2) for s,r in zip(by_clip,ref))
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['cam','sense','separator','reference','playbacks']:
        p.add_argument(name,type=Path)
    p.add_argument('--repeat',action='store_true',help='100 different project replies, fixed per-call random seed')
    args=p.parse_args()
    with silent_dependencies():
        result=run(args)
    print(json.dumps(result,indent=2,allow_nan=False))

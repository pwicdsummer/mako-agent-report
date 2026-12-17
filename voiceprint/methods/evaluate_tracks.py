"""Descriptive follow-up on the same confirmation audio, using separation before ASR."""
import argparse
from pathlib import Path
import csv
from random import Random
import torch
from rapidfuzz.distance.Levenshtein import distance
from extract_input import TrackInput,setup
from evaluate import timed,text
from next_data import generate,TEST,SEED,CROP


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['parquet','cam','sense','separator','previous']:
        p.add_argument(k,type=Path)
    p.add_argument('--tts',type=Path)
    p.add_argument('--output',type=Path,default=Path('tracks.csv'))
    a=p.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    templates,iterator=generate((a.parquet,a.previous),TEST,a.tts,confirm=True)
    tasks=list(iterator)
    rng=Random(SEED)
    rng.shuffle(tasks)
    model=TrackInput(a.cam,a.sense,setup('moss',a.separator))
    refs={s:model.verify(x) for s,(_,x) in templates.items()}
    rows=[]
    for i,(s,j,scene,u,v,x,label) in enumerate(tasks[:16]+tasks):
        ref=refs[s]
        order=['a','h']
        rng.shuffle(order)
        row=dict(target=s,trial=j,scene=scene,enrollment=templates[s][0],first=u,
                 second=v,chars=len(label),seconds=round(len(x)/16000,4))
        for arm in order:
            torch.manual_seed(SEED)
            if arm=='a':
                raw,ms=timed(lambda:model.original(x,ref))
            else:
                (raw,score,_),ms=timed(lambda:model.recognize(x,ref))
                row['h_peak']=round(score,7)
            decoded=text(raw)
            row[arm+'_ms']=ms
            row[arm+'_length']=len(decoded)
            row[arm+'_edits']=distance(label,decoded) if scene not in CROP else ''
        if i<16:continue
        rows.append(row)
        if len(rows)%100==0:print(len(rows),'/',len(tasks),flush=True)
    with a.output.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(sorted(rows,key=lambda r:(r['target'],r['trial'],r['scene'])))


if __name__=='__main__':
    main()

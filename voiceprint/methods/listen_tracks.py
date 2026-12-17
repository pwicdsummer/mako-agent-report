"""Recreate two estimated tracks for the public AISHELL-1 demo with no private inputs."""
import argparse
from contextlib import redirect_stdout
import sys
import json
from pathlib import Path
import numpy as np
import soundfile as sf
from evaluate import corpus, mix, text
from extract_input import TrackInput, setup
from field_tracks import sisdr
import torch


def render(parquet,cam,sense,sep,output):
    pairs,reg,waves,labels=corpus(parquet)
    u,v=pairs[17]
    x=mix(waves[u],waves[v],0)
    if u[6:11]!='S0916': u,v=v,u
    with redirect_stdout(sys.stderr):
        system=TrackInput(cam,sense,sep)
    data={}
    for index,name in zip(('a','b'),(u,v)):
        ref=system.verify(waves[reg[name[6:11]]][:80000])
        transcript,score,y=system.recognize(x,ref)
        clean=np.pad(waves[name],(0,len(x)-len(waves[name])))
        data[index]=dict(cosine=round(score,3),mixture_db=round(sisdr(clean,x),2),
                       selected_db=round(sisdr(clean,y),2),transcript=text(transcript))
        sf.write(output/('track-'+index+'.wav'),y*.9/np.max(np.abs(y)),16000,subtype='PCM_16')
    print(json.dumps(data,ensure_ascii=False,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['parquet','cam','sense','separator','output']:
        p.add_argument(k,type=Path)
    a=p.parse_args()
    torch.set_num_threads(4)
    render(a.parquet,a.cam,a.sense,setup('moss',a.separator),a.output)

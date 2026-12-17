"""Train the small rejection head from fresh public speech, never project voices."""
from pathlib import Path
import argparse
import json
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from next_data import TRAIN, TEST, NEG, generate
from presence_encoder import PresenceASR, FEATURE_NAMES


def fit(x, y):
    scaler = StandardScaler().fit(x)
    learner = LogisticRegression(C=.01, max_iter=1000, class_weight='balanced')
    learner.fit(scaler.transform(x),y)
    w = learner.coef_[0] / scaler.scale_
    bias = learner.intercept_[0] - w @ scaler.mean_
    return w,bias


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('parquet',type=Path)
    parser.add_argument('research',type=Path)
    parser.add_argument('previous',type=Path)
    parser.add_argument('--out',type=Path,default=Path('presence.json'))
    args=parser.parse_args()
    torch.set_num_threads(4)
    templates,examples=generate((args.parquet,args.previous),TRAIN)
    model=PresenceASR(device='cuda:0',root=args.research)
    refs={key:model.enroll(audio) for key,(_,audio) in templates.items()}
    data=[]
    for key,j,scene,_,_,audio,_ in examples:
        _,vector=model.transcribe_with_features(audio,refs[key])
        data.append((j,scene,vector))
        if len(data)%400==0:print(len(data),'training examples',flush=True)
    x=np.stack([d[2] for d in data]).astype(np.float64)
    y=np.array([d[1] not in NEG for d in data])
    folds=np.array([d[0]%5 for d in data])
    # Same-speaker calibration within training only. All variants of a
    # recording are in the same fold. No test speaker contributes.
    pred=np.zeros(len(x))
    for fold in range(5):
        val=(folds==fold)
        w,bias=fit(x[~val],y[~val])
        pred[val]=x[val] @ w + bias
    grids=np.arange(-50,51)/10
    def balanced_loss(t):
        return np.mean(pred[y]<t)+np.mean(pred[~y]>=t)
    chosen=min(grids,key=lambda t:(balanced_loss(t),abs(t)))
    w,bias=fit(x,y)
    stats={}
    for s in sorted(set(d[1] for d in data)):
        vals=pred[[d[1]==s for d in data]]
        stats[s]=dict(n=len(vals),kept=int((vals>=chosen).sum()))
    assert np.isfinite(w).all() and np.isfinite(bias)
    arg=dict(base_sha256=model.sha256, feature_count=len(FEATURE_NAMES),
             speakers=list(TRAIN),samples=len(data),positives=int(y.sum()),
             negative=int((~y).sum()),development=stats,
             weights=w.tolist(),bias=float(bias),cutoff=float(chosen))
    args.out.write_text(json.dumps(arg,indent=2)+'\n')
    print(chosen,stats,flush=True)


if __name__=='__main__':
    main()

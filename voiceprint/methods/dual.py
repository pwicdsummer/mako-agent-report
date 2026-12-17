"""Learn a second, low-dimensional classifier on complementary identity evidence."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from next_data import TRAIN, NEG, generate
from playback import load_sv
from presence_encoder import PresenceASR


def normalized(x):
    return x/(np.linalg.norm(x,axis=-1,keepdims=True)+1e-8)


def evidence(scores,ref,obs,center):
    raw=np.sum(ref*obs,axis=-1)
    centered=np.sum(normalized(ref-center)*normalized(obs-center),axis=-1)
    return np.stack((np.clip(scores,-6,6),raw,centered),axis=-1)


def train(folder,previous,cam,research,output):
    from sklearn.linear_model import LogisticRegression
    from train_presence import fit
    from sklearn.preprocessing import StandardScaler
    torch.set_num_threads(4)
    templates,examples=generate((folder,previous),TRAIN)
    model=PresenceASR(device='cuda:0',root=research)
    verifier=load_sv(cam)
    refs={s:(model.enroll(x),verifier(x)) for s,(_,x) in templates.items()}
    records=[]
    for s,j,scene,_,_,audio,_ in examples:
        ref,reference=refs[s]
        _,v=model.transcribe_with_features(audio,ref)
        records.append((j,scene,v,reference,verifier(audio)))
        if len(records)%400==0: print('Collected',len(records),flush=True)
    folds=np.array([j%5 for j,*_ in records])
    scenes=np.array([r[1] for r in records])
    target=np.array([v not in NEG for v in scenes])
    x,ref,obs=(np.stack([r[col] for r in records]).astype(np.float64) for col in (2,3,4))
    # Out-of-fold first-stage scores. Pool the clean training voices only
    # to remove the common component, without a gallery of individual voices.
    ev=np.zeros((len(records),3))
    for fold in range(5):
        val=folds==fold
        w,b=fit(x[~val],target[~val])
        center=obs[(~val)&(scenes=='clean')].mean(axis=0)
        ev[val]=evidence(x[val]@w+b,ref[val],obs[val],center)

    def learn(indices):
        scaler=StandardScaler().fit(ev[indices])
        clf=LogisticRegression(C=1,max_iter=1000,class_weight='balanced')
        clf.fit(scaler.transform(ev[indices]),target[indices])
        w=clf.coef_[0]/scaler.scale_
        return w,float(clf.intercept_[0]-w@scaler.mean_)
    # Development summaries are for selecting an operating point only.
    pred=np.zeros(len(x))
    for fold in range(5):
        val=folds==fold
        w,b=learn(~val)
        pred[val]=ev[val]@w+b
    w,b=learn(np.ones(len(target),dtype=bool))
    # The cost of an erroneous transmission is twice the cost of a missed turn.
    grid=np.arange(-50,51)/10
    def loss(t):
        return np.mean(pred[target]<t)+2*np.mean(pred[~target]>=t)
    cut=min(grid,key=lambda t:(loss(t),abs(t)))
    stats={s:dict(n=int((scenes==s).sum()),kept=int((pred[scenes==s]>=cut).sum()))
           for s in sorted(set(scenes))}
    params=dict(center=obs[scenes=='clean'].mean(axis=0).tolist(),weights=w.tolist(),
                bias=b,cutoff=float(cut),development=stats)
    output.write_text(json.dumps(params,indent=2,ensure_ascii=False)+'\n')
    print(w,b,cut,stats)


class DualASR:
    def __init__(self, model, verify, params):
        self.model=model
        self.verify=verify
        p=json.loads(Path(params).read_text())
        self.center=np.array(p['center'])
        self.w=np.array(p['weights'])
        self.b=p['bias']
        self.cut=p['cutoff']

    def propose(self,x,refs):
        v,reference=refs
        raw,features=self.model.transcribe_with_features(x,reference)
        score=self.model.coef@features+self.model.bias
        obs=self.verify(x)
        decision=float(evidence(score,v,obs,self.center)@self.w+self.b)
        return raw,decision

    def recognize(self,x,refs):
        raw,decision=self.propose(x,refs)
        return (raw if decision>=self.cut else ''),decision


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ['parquet','previous','cam','research','output']:
        p.add_argument(key,type=Path)
    args=p.parse_args()
    train(args.parquet,args.previous,args.cam,args.research,args.output)

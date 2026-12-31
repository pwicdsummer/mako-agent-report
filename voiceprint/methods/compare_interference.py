"""Audit paired inputs and compute all metrics used in Figures 3–4 (stdlib only)."""
import csv
import json
import math
from pathlib import Path
from collections import defaultdict
from statistics import median, quantiles
from random import Random
import sys

METHODS = ('raw','a','b','f','h')
SCENES = ('clean','noise_plus6','noise_equal','noise_minus6','plus6','equal','minus6','absent','double')
REPS = 20000
SEED = 20261231


def read(path):
    with path.open(encoding='utf-8', newline='') as source:
        return list(csv.DictReader(source))


def summary(data):
    rows=read(data/'interference.csv')
    assert len(rows)==1800
    old={(r['target'],r['trial'],r['scene']):r for r in read(data/'confirm.csv')}
    groups=defaultdict(list)
    by_id=defaultdict(dict)
    for r in rows:
        k=(r['target'],r['trial'])
        s=r['scene']
        assert s not in by_id[k]
        by_id[k][s]=r
        groups[s].append(r)
        o=old[k+(s.removeprefix('noise_'),)]
        assert all(o[key]==r[key] for key in ('enrollment','first','second','chars'))
        c=int(r['chars'])
        assert (c==0)==(s in ('absent','double'))
        for m in METHODS:
            n=int(r[m+'_length'])
            e=int(r[m+'_edits'])
            assert abs(c-n)<=e<=max(c,n) and float(r[m+'_ms'])>0
        for field,fallback in [('_length','0'),('_edits',r['chars'])]:
            assert r['a'+field]==(r['raw'+field] if float(r['cosine'])>=.30 else fallback)
            assert r['f'+field]==(r['b'+field] if int(r['f_length']) else fallback)
        assert float(r['h_peak'])>=.58 or int(r['h_length'])==0
    assert len(by_id)==200 and all(set(c)==set(SCENES) for c in by_id.values())
    people=sorted({key[0] for key in by_id})
    assert len(people)==10
    rng=Random(SEED)
    draws=[rng.choices(range(len(people)),k=len(people)) for _ in range(REPS)]
    out={}
    for s in SCENES:
        group=groups[s]
        assert len(group)==200
        blocks=[[r for r in group if r['target']==person] for person in people]
        assert all(len(block)==20 for block in blocks)
        denom=[sum(int(r['chars']) for r in block) for block in blocks]
        rec=out[s]=dict(chars=sum(denom),n=len(group),accepted=sum(float(r['cosine'])>=.3 for r in group),
                        separated=sum(r['f_route']=='separate' for r in group))
        bootstrap={}
        for m in METHODS:
            times=sorted(float(r[m+'_ms']) for r in group)
            errors=[sum(int(r[m+'_edits']) for r in block) for block in blocks]
            cell=rec[m]=dict(emitted=sum(int(r[m+'_length'])>0 for r in group),
                p50_ms=round(median(times),2),p95_ms=times[math.ceil(.95*len(times))-1])
            if sum(denom):
                boot=[100*sum(errors[i] for i in draw)/sum(denom[i] for i in draw) for draw in draws]
                bootstrap[m]=boot
                q=quantiles(boot,n=40,method='inclusive')
                cell.update(cer=round(100*sum(errors)/sum(denom),2),edits=sum(errors),
                            ci95=[round(q[0],2),round(q[-1],2)],
                            exact=sum(int(r[m+'_edits'])==0 for r in group))
        if bootstrap:
            # Paired percentage point difference. Each draw uses the same people
            # (including repeated draws) in both systems.
            delta=[f-a for f,a in zip(bootstrap['f'],bootstrap['a'])]
            q=quantiles(delta,n=40,method='inclusive')
            rec['f_minus_a']=dict(
                percentage_points=round(100*(rec['f']['edits']-rec['a']['edits'])/sum(denom),2),
                ci95=[round(q[0],2),round(q[-1],2)],
                lower=sum(sum(int(r['f_edits'])-int(r['a_edits']) for r in block)<0
                          for block in blocks),
                rejected_at_review=sum(r['f_route']=='separate' and not int(r['f_length']) for r in group))
    return dict(seed=SEED,bootstrap=REPS,block='target',scenes=out)


if __name__=='__main__':
    folder=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parents[1]/'data'
    print(json.dumps(summary(folder),indent=2))

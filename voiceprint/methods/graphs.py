"""Export speaker-level aggregates and routing counts, with no waveforms or text."""
import csv
import json
import sys
from collections import Counter
from statistics import median


def plots(path):
    with open(path) as f:
        rows=list(csv.DictReader(f))
    targets=sorted({r['target'] for r in rows})
    def metric(scene, group, k):
        n=sum(int(r['chars']) for r in group)
        if n:
            return round(100*sum(int(r[k+'_edits']) for r in group)/n,2)
        return 100*sum(int(r[k+'_length'])>0 for r in group)//len(group)
    result={}
    for scene in sorted({r['scene'] for r in rows}):
        group=[r for r in rows if r['scene']==scene]
        assert len(group)==200 and len(targets)==10
        tracks={}
        for t in targets:
            sub=[r for r in group if r['target']==t]
            assert len(sub)==20
            tracks[t]=[metric(scene,sub,k) for k in 'agf']
        routes=dict(Counter(r['f_route'] for r in group))
        slow=[float(r['f_ms']) for r in group if r['f_route']=='separate']
        result[scene]=dict(speakers=tracks,routes=routes,
                           separate_median_ms=round(median(slow),2) if slow else None,
                           separate_kept=sum(int(r['f_length'])>0 and r['f_route']=='separate' for r in group))
    return result

if __name__=='__main__':
    print(json.dumps(plots(sys.argv[1]),indent=2))

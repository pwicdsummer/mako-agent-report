"""Summaries for the speaker-held-out comparison, using the standard library only."""
import csv
import json
import sys
from statistics import median
from summarize import p95

def describe(rows,k):
    n=len(rows)
    chars=sum(int(r['chars']) for r in rows)
    edits=sum(int(r[k+'_edits']) for r in rows) if chars else None
    times=[float(r[k+'_ms']) for r in rows]
    return dict(n=n,chars=chars,edits=edits,cer=round(100*edits/chars,2) if chars else None,
                emitted=sum(int(r[k+'_length'])>0 for r in rows),
                exact=sum(int(r[k+'_edits'])==0 for r in rows) if chars else None,
                median_ms=round(median(times),2),p95_ms=round(p95(times),2))

def summary(path):
    with open(path) as f:
        rows=list(csv.DictReader(f))
    results={}
    for scene in sorted({r['scene'] for r in rows}):
        group=[r for r in rows if r['scene']==scene]
        assert len(group)==len(set(r['first'] for r in group))==200
        assert all(r['enrollment'][6:11]==r['target'] and r['first']!=r['enrollment'] for r in group)
        results[scene]={k:describe(group,k) for k in ['a','b','g','d','e','f','h'] if k+'_ms' in rows[0]}
    return results

if __name__=='__main__':
    print(json.dumps(summary(sys.argv[1]),indent=2))

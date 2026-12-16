"""Check published results using the Python standard library."""
import csv
import json
import statistics
import sys
from pathlib import Path
from summarize import summarize

data = Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parents[1]/'data'
sets = []
for name, sname, count in [('trials', 'summary', 1200), ('repeat', 'summary2', 1000)]:
    out = json.loads((data/(sname+'.json')).read_text())
    with (data/(name+'.csv')).open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == count
    targets = {r['target'] for r in rows}
    refs = {r['enrollment'] for r in rows}
    assert len(refs)==20 and len(targets)==200 and not targets & refs
    sets.append(targets | refs)
    assert all(r['target'][6:11]==r['enrollment'][6:11] and r['target'][6:11]!=r['other'][6:11] for r in rows)
    for scene, expected in out.items():
        group = [r for r in rows if r['scene']==scene]
        assert len(group) == len({r['target'] for r in group}) == 200
        for method in ('sense','film','attn'):
            for gated in (False, True):
                key = ('gate_' if gated else '') + method
                assert summarize(group,method,gated) == expected[key], (name,scene,key)
        denom = sum(int(r['chars']) for r in group)
        noitn = sum(int(r['noitn_edits'] if float(r['cosine'])>=.3 else r['chars']) for r in group)
        assert expected['without_itn_cer'] == (round(noitn*100/denom,2) if denom else None)
    equal = [r for r in rows if r['scene']=='equal']
    absent = [r for r in rows if r['scene']=='absent']
    pairs = [[r for r in equal if int(r['pair'])==i] for i in range(1,101)]
    assert all(len(pair)==2 and pair[0]['other']==pair[1]['target'] and
               pair[1]['other']==pair[0]['target'] for pair in pairs)
    exact = sum(all(int(r['film_edits'])==0 for r in pair) for pair in pairs)
    assert exact == (30 if name=='trials' else 41)
    assert [statistics.median([int(r[k+'_length']) for r in absent if int(r[k+'_length']) and
                (k!='sense' or float(r['cosine'])>=.3)]) for k in ('sense','film','attn')]==[13,3,2]
    if name=='trials':
        assert sum(all(float(r['cosine'])>=.3 for r in pair) for pair in pairs)==78
        assert sum(float(r['cosine'])<.3 and int(r['film_edits'])==0 for r in equal)==13
        assert sum(float(r['cosine'])<.5 for r in equal)==84
        assert sum(float(r['cosine'])>=.5 for r in absent)==2
    for v in json.loads((data/'verification.json').read_text())[name]:
        assert v['equal_missed']==sum(float(r['cosine'])<v['threshold'] for r in equal)
    print(name, len(rows), 'trials checked')
assert not sets[0] & sets[1]
print('The two draws share no enrollment or test utterances.')

"""Audit source splits, decisions, scenario summaries and paired tests without model downloads."""
import csv
import json
from pathlib import Path
import sys

import paired
from graphs import plots
from stats_new import summary

data = Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parents[1]/'data'


def rows(name):
    with (data/(name+'.csv')).open() as f:
        return list(csv.DictReader(f))


def read(name):
    return json.loads((data/(name+'.json')).read_text())


excluded = {r[k] for name in ['trials','repeat'] for r in rows(name)
            for k in ['target','enrollment']}
assert len(excluded)==440
head, dual = read('presence'), read('dual')
assert len(head['speakers'])==10 and len(head['weights'])==528 and head['samples']==3200
assert len(dual['weights'])==3 and len(dual['center'])==192

for name in ['heldout','confirm']:
    batch=rows(name)
    assert len(batch)==len({(r['target'],r['scene'],r['trial']) for r in batch})==1800
    speakers={r['target'] for r in batch}
    assert len(speakers)==10 and not speakers.intersection(head['speakers'])
    sources={r[k] for k in ['enrollment','first','second'] for r in batch if r[k].startswith('BAC')}
    assert len(sources)==610 and not sources.intersection(excluded)
    assert {u[6:11] for u in sources}==speakers
    excluded.update(sources)
    assert len({r['enrollment'] for r in batch})==10
    stats=summary(data/(name+'.csv'))
    assert len(stats)==9 and stats==read(name+'-summary')
    for r in batch:
        scene=r['scene']
        absent=scene in ('absent','double','short_absent')
        assert (r['first'][6:11]!=r['target'])==absent
        if r['second'].startswith('BAC'):
            assert r['second'][6:11] not in (r['first'][6:11],r['target'])
        assert (int(r['chars'])==0)==(absent or scene=='short')
        crop=scene in ('short','short_absent')
        def check(k,accept):
            assert int(r[k+'_length'])==(int(r['b_length']) if accept else 0)
            assert r[k+'_edits']==('' if crop else r['b_edits'] if accept else r['chars'])
        check('g',float(r['cosine'])>=.3)
        check('d',float(r['presence_score'])>=head['cutoff'])
        if name=='confirm':
            v=float(r['combined'])
            check('e',v>=dual['cutoff'])
            route=('empty' if int(r['b_length'])==0 else 'accept' if v>=3
                   else 'reject' if v < -2.5 else 'separate')
            assert r['f_route']==route
            assert bool(r['f_peak'])==(route=='separate')
            check('f',route=='accept' or route=='separate' and float(r['f_peak'])>=.58)
    print(name, len(batch), 'tasks, 610 distinct fresh recordings, all decisions checked')
assert plots(data/"confirm.csv")==read("routes")
results=paired.analyze(data/'confirm.csv','f')
assert results==read('paired')
print('Six paired comparisons match published statistics.')

tracks=rows('tracks')
same=[(r['target'],r['trial'],r['scene'],r['enrollment'],r['first'],r['second'],r['chars']) for r in batch]
assert same==[(r['target'],r['trial'],r['scene'],r['enrollment'],r['first'],r['second'],r['chars']) for r in tracks]
assert summary(data/'tracks.csv')==read('tracks-summary')
assert all(float(r['h_peak'])>=.58 or int(r['h_length'])==0 for r in tracks)
for field in ['field-tracks','field-repeat']:
    values=read(field)
    assert values['pairs']==100 and values['clean_segments']==5
    for key in ['original','moss','tda']:
        v=values[key]
        assert 0<=v['mixed_exact']<=v['mixed_emitted']<=100 and v['tts_emitted']==0
        assert round(v['edits']*100/values['reference_chars'],2)==v['edit_ratio_pct']
print('Matched follow-up and internal consistency of field aggregates checked.')

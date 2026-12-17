"""Build speaker-disjoint train/test mixtures from fresh AISHELL utterances."""
from pathlib import Path
from collections import defaultdict
from random import Random
import csv
import hashlib
import io
import re
import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import soxr
from evaluate import SHA, text
from playback import mix

SEED = 20261217
# All 20 AISHELL-1 test speakers, separated by identity for this local study.
TRAIN = ('S0764','S0766','S0768','S0770','S0901','S0903','S0905','S0907','S0912','S0914')
TEST = ('S0765','S0767','S0769','S0902','S0904','S0906','S0908','S0913','S0915','S0916')
NEG = ('absent', 'double', 'short_absent')
CROP = ('short', 'short_absent')


def generate(paths, group, playback=None, confirm=False):
    train = tuple(group)==TRAIN
    assert train or tuple(group)==TEST
    assert not set(TRAIN)&set(TEST)
    n = 40 if train else 20
    path, previous = paths
    excluded = set()
    for name in ['trials.csv', 'repeat.csv']:
        with (previous/name).open() as f:
            for row in csv.DictReader(f):
                excluded.update([row['target'],row['enrollment']])
    assert len(excluded)==440
    with open(path,'rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest()==SHA
    parquet = pq.ParquetFile(path)
    labels, pool = {}, defaultdict(list)
    for batch in parquet.iter_batches(columns=['name','text','duration']):
        for r in batch.to_pylist():
            name,seconds=r['name'],r['duration']
            label=text(r['text'])
            if name[6:11] in group and name not in excluded and 3<=seconds<=6 and re.fullmatch('[一-龥]+',label):
                pool[name[6:11]].append((name,seconds))
                labels[name]=label
    if confirm:
        assert not train
        # Remove prior held-out enrollment and ALL source recordings, including distractors.
        with (previous/'heldout.csv').open() as f:
            for r in csv.DictReader(f):
                for field in ('enrollment','first','second'):
                    if r[field].startswith('BAC'): excluded.add(r[field])
        assert len(excluded)==440+610
        pool={k:[(u,t) for u,t in v if u not in excluded] for k,v in pool.items()}
    # Each person supplies one reference and three disjoint banks of n utterances.
    rng=Random(SEED+int(not train)+int(confirm))
    ids,refs={},{}
    for spk in group:
        choices=sorted(pool[spk])
        refs[spk]=rng.choice([name for name,t in choices if t>=5])
        ids[spk]=rng.sample([name for name,t in choices if name!=refs[spk]],3*n)
    needed=set(refs.values()).union(*(set(v) for v in ids.values()))
    assert len(needed)==len(group)*(1+3*n) and not needed&excluded
    waves={}
    for batch in parquet.iter_batches(batch_size=64,columns=['name','audio']):
        for r in batch.to_pylist():
            if r['name'] in needed:
                x,rate=sf.read(io.BytesIO(r['audio']['bytes']), dtype='float32')
                assert rate==16000 and x.ndim==1
                waves[r['name']]=x
    templates={k:(name,waves[name][:80000]) for k,name in refs.items()}
    assert all(len(v[1])==80000 for v in templates.values())
    fixtures=None
    if playback:
        assert not train
        files=[p for p in sorted(playback.glob('*.wav')) if 3<=sf.info(p).duration<=6]
        fixtures=iter(Random(SEED).sample(files,len(group)*n))

    def crop(x):
        center=len(x)//2
        return x[center-12000:center+12000]

    def cases():
        for j in range(n):
            order=list(group)
            rng.shuffle(order)
            # Cyclic permutations, so each source occurs once per condition.
            for i,spk in enumerate(order):
                t=ids[spk][j]
                y=ids[order[(i+1)%len(order)]][n+j]
                z=ids[order[(i+2)%len(order)]][2*n+j]
                a,b,c=waves[t],waves[y],waves[z]
                items=[
                    ('clean',t,'',a),
                    ('equal',t,y,mix(a,b,0)),
                    ('minus6',t,y,mix(a,b,-6)),
                    ('plus6',t,y,mix(a,b,6)),
                    ('absent',y,'',b),
                    ('double',y,z,mix(b,c,0)),
                    ('short',t,'',crop(a)),
                    ('short_absent',y,'',crop(b))]
                if fixtures:
                    d,fs=sf.read(next(fixtures),dtype='float32',always_2d=True)
                    d=soxr.resample(d.mean(axis=1),fs,16000)
                    items.append(('playback',t,'TTS',mix(a,d,0)))
                for scene,u,v,x in items:
                    yield (spk,j,scene,u,v,x,labels[t] if scene not in NEG+CROP else '')
    return templates,cases()

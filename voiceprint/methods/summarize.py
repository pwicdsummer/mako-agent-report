"""Recompute the tables from trials.csv, with no model or external packages."""
import csv
import json
import math
import statistics
import sys

def p95(values):
    return sorted(values)[math.ceil(.95 * len(values)) - 1]

def summarize(group, key, gated):
    def accepts(r):
        return not gated or float(r['cosine']) >= .30
    def edits(r):
        return int(r[key + '_edits']) if accepts(r) else int(r['chars'])
    def ms(r):
        if gated:
            return float(r['sv_ms']) + (float(r[key + '_ms']) if accepts(r) else 0)
        return float(r[key + '_ms'])
    n = sum(int(r['chars']) for r in group)
    errors = sum(edits(r) for r in group)
    latencies = [ms(r) for r in group]
    return dict(n=len(group), chars=n, edits=errors, cer=round(100*errors/n, 2) if n else None,
                opened=sum(accepts(r) for r in group),
                emitted=sum(accepts(r) and int(r[key + '_length']) > 0 for r in group),
                exact=sum(edits(r) == 0 for r in group),
                median_ms=round(statistics.median(latencies), 2), p95_ms=round(p95(latencies), 2))

if __name__ == '__main__':
    with open(sys.argv[1], encoding='utf8') as f:
        rows = list(csv.DictReader(f))
    results = {}
    for scene in dict.fromkeys(row['scene'] for row in rows):
        group = [r for r in rows if r['scene'] == scene]
        assert len(group) == len({r['target'] for r in group}) == 200
        assert all(r['target'] != r['enrollment'] and r['target'][6:11] != r['other'][6:11] for r in group)
        lines = results[scene] = {('gate_' if gated else '') + key: summarize(group, key, gated)
                                 for key in ('sense','film','attn') for gated in (False,True)}
        n = lines['gate_sense']['chars']
        lines['without_itn_cer'] = round(100*sum(int(r['noitn_edits'] if float(r['cosine'])>=.30 else r['chars'])
                                             for r in group)/n, 2) if n else None
    print(json.dumps(results, indent=2))

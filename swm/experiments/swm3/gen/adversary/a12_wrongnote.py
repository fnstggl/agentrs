"""A12: confound check for A11 -- does the fresh n=3 prompt carry the 'answers judged WRONG' note (or an old program)?
Splits round-1 P(right) by (n_avail, note) within the families of A11."""
import sys, json; sys.path.insert(0, '.')
from common_adv import *
from collections import defaultdict
R = [r for r in rows() if r['model'] == 'haiku' and r['arm'] in HAIKU_ARMS and r['round'] == 1 and r['purpose'] == 'carc_derive' and r['n_avail'] in (2, 3)]
need = defaultdict(list)
for r in R: need[(r['run'], r['step'])].append(r)
blocks = {}
for run in {k[0] for k in need}:
    d = RUNS / run
    calls = [json.loads(x) for x in open(d / 'calls.jsonl') if x.strip()]
    recs = {json.loads(x)['step']: json.loads(x) for x in open(d / 'records.jsonl') if x.strip()}
    if all('step' in (c.get('ctx') or {}) for c in calls):
        for c in calls: blocks.setdefault((run, c['ctx']['step']), []).append(c)
    else:
        i = 0
        for st in sorted(recs):
            rr = recs[st]['resources']; n = int(rr.get('llm_calls', 0) + rr.get('strong_calls', 0)); blocks[(run, st)] = calls[i:i + n]; i += n
cell = defaultdict(lambda: defaultdict(lambda: [0, 0]))
for k, rr in need.items():
    blk = blocks[k]
    for r in rr:
        first = next(m['content'] for m in blk[r['order']]['messages'] if m['role'] == 'user')
        note = 'wrong_note' if 'judged WRONG' in first else ('old_program' if 'A program written earlier' in first else 'plain')
        c = cell[r['fam']][(r['n_avail'], note)]; c[0] += 1; c[1] += r['right_output']
tot = defaultdict(lambda: [0, 0])
for f, d in cell.items():
    for k, v in d.items(): tot[k][0] += v[0]; tot[k][1] += v[1]
for k in sorted(tot): print(k, 'calls', tot[k][0], 'right', tot[k][1], f'P={tot[k][1]/tot[k][0]:.4f}')
# within family: n=3 plain vs n=2 plain
d = {}
for f, x in cell.items():
    a, b = x.get((2, 'plain')), x.get((3, 'plain'))
    if a and b and a[0] and b[0]: d[f] = b[1] / b[0] - a[1] / a[0]
if d: print('within-family n=3 plain - n=2 plain:', fmt(boot(d)), 'families', len(d))
json.dump({str(k): v for k, v in tot.items()}, open(OUT / 'a12_wrongnote.json', 'w'), indent=1)

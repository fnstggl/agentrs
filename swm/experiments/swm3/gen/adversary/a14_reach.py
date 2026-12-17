"""A14 (cross-examination): REACHABILITY of the 13 families where no Haiku call was ever right. Compare Opus's right
programs with Haiku's attempts on the same families: size, structure, operations used (called names), and how close
Haiku came (best example pair score, best test score). Count-only output."""
import sys, json, ast, re; sys.path.insert(0, '.')
from common_adv import *
from collections import defaultdict, Counter
import numpy as np
from swm2.carc.learner import extract_program
R = rows()
reach = defaultdict(bool)
for r in R:
    if r['model'] == 'haiku' and r['arm'] in HAIKU_ARMS: reach[r['fam']] |= r['right_output']
dead = {f for f in range(24) if not reach[f]}
def triv(r): return r['has_prog'] and r['lines'] <= 3 and r['mean_score'] == 0
blocks = {}
def block(run, step):
    if (run, step) not in blocks:
        d = RUNS / run
        calls = [json.loads(x) for x in open(d / 'calls.jsonl') if x.strip()]
        recs = {json.loads(x)['step']: json.loads(x) for x in open(d / 'records.jsonl') if x.strip()}
        if all('step' in (c.get('ctx') or {}) for c in calls):
            for c in calls: blocks.setdefault((run, c['ctx']['step']), []).append(c)
        else:
            i = 0
            for st in sorted(recs):
                rr = recs[st]['resources']; n = int(rr.get('llm_calls', 0) + rr.get('strong_calls', 0)); blocks[(run, st)] = calls[i:i + n]; i += n
    return blocks[(run, step)]
def prog(r):
    return extract_program(block(r['run'], r['step'])[r['order']].get('reply') or '')
def feats(p):
    t = ast.parse(p)
    names = set()
    for n in ast.walk(t):
        if isinstance(n, ast.Call):
            fn = n.func
            names.add(fn.attr if isinstance(fn, ast.Attribute) else fn.id if isinstance(fn, ast.Name) else '?')
    defs = {n.name for n in ast.walk(t) if isinstance(n, ast.FunctionDef)}
    def depth(n, d=0):
        kids = [depth(c, d + (isinstance(c, (ast.For, ast.While, ast.If, ast.comprehension)))) for c in ast.iter_child_nodes(n)]
        return max(kids) if kids else d
    lines = [l for l in p.splitlines() if l.strip() and not l.strip().startswith('#')]
    return {'lines': len(lines), 'nodes': sum(1 for _ in ast.walk(t)), 'defs': len(defs), 'depth': depth(t),
            'loops': sum(isinstance(n, (ast.For, ast.While)) for n in ast.walk(t)),
            'names': names - defs}
op_right, hk = defaultdict(list), defaultdict(list)
for r in R:
    if r['fam'] not in dead or not r['has_prog'] or not r.get('parse_ok', True): continue
    if r['model'] == 'opus' and r['right_output']:
        p = prog(r)
        if p: op_right[r['fam']].append(feats(p))
    elif r['model'] == 'haiku' and not triv(r):
        p = prog(r)
        if p:
            try: hk[r['fam']].append((feats(p), r['mean_score'], r['test_score']))
            except SyntaxError: pass
out = {'dead': sorted(dead), 'fams': {}}
allh = Counter(n for v in hk.values() for f, _, _ in v for n in f['names'])
print('fam | opus-right: lines nodes depth defs | haiku attempts: n, median lines/nodes, p90 nodes, max nodes | best haiku ex-score, test-score | opus names never in any haiku program of this family / of any dead family')
for f in sorted(dead):
    o, h = op_right.get(f, []), hk.get(f, [])
    if not o: print(f, 'no right Opus program'); continue
    hn = Counter(n for x, _, _ in h for n in x['names'])
    new_fam = sorted({n for x in o for n in x['names'] if n not in hn})
    new_all = sorted({n for x in o for n in x['names'] if n not in allh})
    om = {k: float(np.median([x[k] for x in o])) for k in ('lines', 'nodes', 'depth', 'defs')}
    hl = [x['lines'] for x, _, _ in h]; hn_ = [x['nodes'] for x, _, _ in h]
    pct_bigger = float(np.mean([x['nodes'] >= om['nodes'] for x, _, _ in h])) if h else None
    best_ex = max((s for _, s, _ in h), default=0); best_t = max((t for _, _, t in h), default=0)
    out['fams'][str(f)] = {'opus_right': len(o), **{'opus_' + k: v for k, v in om.items()}, 'haiku_n': len(h),
                           'haiku_med_lines': float(np.median(hl)) if h else None, 'haiku_med_nodes': float(np.median(hn_)) if h else None,
                           'haiku_share_as_big_as_opus': pct_bigger, 'haiku_best_ex_score': best_ex, 'haiku_best_test_score': best_t,
                           'n_opus_ops_new_to_family_haiku': len(new_fam), 'n_opus_ops_new_to_all_haiku': len(new_all)}
    print(f, '|', om, '|', len(h), np.median(hl), np.median(hn_), int(np.percentile(hn_, 90)), max(hn_), f'share>=opus size {pct_bigger:.2f}', '|', round(best_ex, 2), round(best_t, 2), '|', len(new_fam), len(new_all))
# reachable families for comparison: Haiku right programs vs Haiku attempts size
rs = []
for r in R:
    if r['fam'] in dead or r['model'] != 'haiku' or not r['right_output'] or not r['has_prog']: continue
    p = prog(r)
    if p:
        try: rs.append(feats(p)['nodes'])
        except SyntaxError: pass
om_all = [float(np.median([x['nodes'] for x in v])) for v in op_right.values()]
print('median AST nodes: Opus right (dead fams, per-family medians)', sorted(om_all), '; Haiku right programs (reachable fams) median', float(np.median(rs)), 'p90', float(np.percentile(rs, 90)))
out['haiku_right_nodes_median_reachable'] = float(np.median(rs)); out['opus_right_nodes_dead'] = sorted(om_all)
json.dump(out, open(OUT / 'a14_reach.json', 'w'), indent=1)

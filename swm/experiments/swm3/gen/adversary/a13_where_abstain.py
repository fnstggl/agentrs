"""A13: do B's extra abstentions (vs A) fall in REACHABLE families (some Haiku arm got a right output) or dead ones?"""
import sys; sys.path.insert(0, '.')
from common_adv import *
from collections import defaultdict
R = [r for r in rows() if r['model'] == 'haiku' and r['arm'] in HAIKU_ARMS]
def triv(r): return r['has_prog'] and r['lines'] <= 3 and r['mean_score'] == 0
reach = defaultdict(bool)
for r in R: reach[r['fam']] |= r['right_output']
fa = defaultdict(lambda: defaultdict(lambda: [0, 0]))
for r in R: v = fa[r['arm']][r['fam']]; v[0] += 1; v[1] += triv(r)
out = {}
for grp, sel in [('reachable', True), ('dead', False)]:
    d = {f: fa['B'][f][1] / fa['B'][f][0] - fa['A'][f][1] / fa['A'][f][0] for f in fa['A'] if reach[f] == sel}
    out[grp] = (boot(d), len(d))
    print(f'{grp:9s} families {len(d)}: B - A abstention {fmt(boot(d))}; A level {sum(fa["A"][f][1] for f in d)/sum(fa["A"][f][0] for f in d):.3f}')
json.dump(out, open(OUT / 'a13_where_abstain.json', 'w'), indent=1)

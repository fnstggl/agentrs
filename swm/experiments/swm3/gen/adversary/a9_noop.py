"""A9: the 'no-op on the test input' failure mode. Which proposals return the unchanged test input: placeholders
(trivial programs), programs that do something on the examples but nothing on the test input, consistent ones?
Does any training pair have output == input (then a no-op could be right)? Stability across families and arms
(is it a PROCESS property of the proposer, shared by train and test families?)."""
import sys, hashlib, json; sys.path.insert(0, '.'); sys.path.insert(0, '/home/user/agentrs/swm/experiments/swm3/transfer')
import common  # noqa
from common_adv import *
from collections import defaultdict, Counter
import numpy as np
from proposals import instance_data
from frozen_eval import selection
order = {t: i for i, t in enumerate(selection('D24'))}
data = {order[t]: v for t, v in instance_data('D24').items()}
idkey = {f: hashlib.sha1(json.dumps(v[1]).encode()).hexdigest()[:10] for f, v in data.items()}
anyid = {f: any(x == y for x, y in v[0][:3]) for f, v in data.items()}
print('families where some example has output == input:', sum(anyid.values()))
R = [r for r in rows() if r['model'] == 'haiku' and r['arm'] in HAIKU_ARMS and r['has_prog']]
for r in R: r['noop'] = r['test_out_key'] == idkey[r['fam']]
noop = [r for r in R if r['noop']]
print(f'Haiku proposals with a program: {len(R)}; no-op on test: {len(noop)} ({len(noop)/len(R):.3f})')
print('  of which trivial (<=3 lines):', sum(r['lines'] <= 3 for r in noop), '; mean pair score 0 on all examples:', sum(r['mean_score'] == 0 for r in noop),
      '; nontrivial AND scoring > 0 on examples:', sum(r['lines'] > 3 and r['mean_score'] > 0 for r in noop),
      '; consistent with examples:', sum(r['consistent'] for r in noop), '; consistent_avail:', sum(r['consistent_avail'] for r in noop))
print('  by round:', dict(sorted(Counter(r['round'] for r in noop).items())), ' all calls by round:', dict(sorted(Counter(r['round'] for r in R).items())))
# per-family share (stability): fraction of families where no-op share > 10%
fam = defaultdict(lambda: [0, 0])
for r in R: fam[r['fam']][0] += 1; fam[r['fam']][1] += r['noop']
sh = sorted(round(v[1] / v[0], 2) for v in fam.values())
print('per-family no-op share (sorted):', sh)
# consistent-but-wrong programs that are no-ops on the test: how many, and were they SUBMITTED? (wasted charge)
cw = [r for r in R if r['consistent_avail'] and not r['right_output']]
print(f'consistent(at call time)-but-wrong proposals: {len(cw)}; no-op on test among them: {sum(r["noop"] for r in cw)}; in families with no identity example: {sum(r["noop"] and not anyid[r["fam"]] for r in cw)}')
cr = [r for r in R if r['consistent_avail'] and r['right_output']]
print(f'consistent-and-right proposals: {len(cr)}; no-op on test among them: {sum(r["noop"] for r in cr)}')
# arm comparison
for a in HAIKU_ARMS:
    rr = [r for r in R if r['arm'] == a]
    print(f'  {a}: no-op share {sum(r["noop"] for r in rr)/len(rr):.3f}, trivial-program share {sum(r["lines"] <= 3 for r in rr)/len(rr):.3f}')
# the counterfactual value of a no-op guard: if no-op replies (nontrivial ones) had instead been fresh draws at the
# arm's non-no-op P(right), how many more right outputs per instance?
p_nn = sum(r['right_output'] for r in R if not r['noop']) / sum(not r['noop'] for r in R)
print(f'P(right | not no-op) = {p_nn:.4f} vs overall {sum(r["right_output"] for r in R)/len(R):.4f}')
json.dump({'noop_share': len(noop) / len(R), 'trivial_noop': sum(r['lines'] <= 3 for r in noop), 'n_noop': len(noop),
           'noop_consistent': sum(r['consistent'] for r in noop), 'fam_shares': sh, 'p_right_not_noop': p_nn},
          open(OUT / 'a9_noop.json', 'w'), indent=1)

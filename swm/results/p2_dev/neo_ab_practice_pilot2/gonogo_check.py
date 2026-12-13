"""Go/no-go checks for the practice pilot rerun (PREREG_neo_ab_practice §4 + amendment P2). $0, read-only on a COPY."""
import re, json, shutil, sys, tempfile, collections
from pathlib import Path
sys.path.insert(0, 'src')
from swm2.envs import ab
B = Path('results/p2_dev/neo_ab_practice_pilot2/builds/swm_flash_1x_practice')
part = json.load(open('experiments/p2/neo_ab/partition.json'))
dev = set(ab.dev_task_names()); test_dev = set(part['test_dev']); excl = set(part['exclude'])
learn10 = set(part['learn'][:10]); pool = set(part['practice_pool'])
out = {}
# 1. every instance touched by practice / the stream (ledger metas + practice logs)
touched = collections.Counter()
for l in open('results/cost_ledger.jsonl'):
    r = json.loads(l)
    if r.get('run_id', '').startswith('p2neo_live_learn_swm-flash-1x-practice_20261210r'):
        t = (r.get('meta') or {}).get('task')
        if t and not t.startswith('ep'):
            touched[t] += 1
for f in ('natural_pool.jsonl', 'sw_evidence.jsonl', 'executor_calls.jsonl'):
    for l in open(B / 'practice' / f):
        r = json.loads(l)
        for k in ('instance', 'instance_ref', 'task', 'ref'):
            v = r.get(k)
            if isinstance(v, str) and '.' in v and not v.startswith(('ep', 'trace', 'p2neo')):
                touched[v] += 0
names = {n for n in touched if re.fullmatch(r'[a-z_]+\.[a-z0-9_]+', n)}; out['synthetic_task_texts'] = len(set(touched) - names)
out['instances_touched'] = len(names)
out['in_test_dev'] = sorted(names & test_dev)
out['excluded'] = sorted(names & excl)
out['not_dev'] = sorted(names - dev)
out['outside_learn10_and_pool'] = sorted(names - learn10 - pool)
# 2. natural practice episodes
nat = [json.loads(l) for l in open(B / 'practice' / 'natural_pool.jsonl')]
out['natural_pool_rows'] = len(nat)
# 3. provenance of admitted records, on a copy of the library
from swm2.skills import SkillLibrary
tmp = Path(tempfile.mkdtemp())
shutil.copytree(B / 'system' / 'knowledge', tmp / 'knowledge')
shutil.copy(B / 'system' / 'skills' / 'llm_calls.jsonl', tmp / 'llm_calls.jsonl')
lib = SkillLibrary.open(tmp / 'knowledge', tmp / 'llm_calls.jsonl')
adm = [r for r in lib.records() if r.status in ('admitted_L1', 'admitted_L2', 'trusted')]
cur = {}
for r in adm:
    cur[r.record_id] = (r.status, lib.verify_provenance(r), sorted(r.l2_instances_passed()), r.provenance.kind,
                        r.meta.get('origin'))
out['admitted'] = cur
out['provenance_ok'] = all(not v[1] for v in cur.values())
print(json.dumps(out, indent=1, default=str))

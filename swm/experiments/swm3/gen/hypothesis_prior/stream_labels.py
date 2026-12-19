"""(b) Is the prior learnable from the learning stream's own state? Every program ever stored in a stream ensemble
(26 authentic checkpoints) was consistent with its task's suite when stored. Re-run each on the task's FINAL suite
(final-state demos, i.e. examples bought later): broken = a consistent-but-wrong program (negative), surviving =
positive. Then: does program length (and the other static features) separate them WITHIN a task? Count-only output."""
import json, glob, math, sys, ast, re
from collections import defaultdict
sys.path.insert(0, '/home/user/agentrs/swm/src')
sys.path.insert(0, '/home/user/agentrs/swm/experiments/swm3/transfer')
sys.path.insert(0, '/home/user/agentrs/swm/experiments/swm3/gen/hypothesis_prior')
from swm2.carc.sandbox import run_programs
from common_hp import auc, within_auc
D = '/home/user/carc/runs/f200r_ours/'
snaps = sorted(glob.glob(D + 'snapshots/*.json')) + [D + 'final-state.json']
first_seen = {}
for i, p in enumerate(snaps):
    st = json.load(open(p)); st = st.get('stores', st)
    for t, ms in st['ens'].items():
        for m in ms:
            k = (t, m['program'])
            if k not in first_seen:
                first_seen[k] = (i, m.get('lib') or '', m.get('origin'))
final = json.load(open(D + 'final-state.json'))['stores']
demos = final['demos']
rows = []
by_task = defaultdict(list)
for (t, prog), (i, lib, origin) in first_seen.items():
    by_task[t].append((prog, lib, origin))
for t, items in by_task.items():
    suite = demos.get(t) or []
    if not suite:
        continue
    srcs = [(lib + '\n\n' + prog) if lib else prog for prog, lib, _ in items]
    res = run_programs(srcs, [p[0] for p in suite])
    for (prog, lib, origin), per in zip(items, res):
        ok = all(e is None and g == p[1] for (g, e), p in zip(per, suite))
        try:
            tree = ast.parse(prog)
            nums = [n for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, int)
                    and not isinstance(n.value, bool)]
            big = sum(1 for n in nums if abs(n.value) > 2)
            loops = sum(isinstance(n, (ast.For, ast.While)) for n in ast.walk(tree))
            cmpc = sum(1 for n in ast.walk(tree) if isinstance(n, ast.Compare) for c in [n.left, *n.comparators]
                       if isinstance(c, ast.Constant) and isinstance(c.value, int) and abs(c.value) > 2)
        except SyntaxError:
            big = loops = cmpc = 0
        rows.append(dict(task=t, ok=int(ok), log_chars=math.log(1 + len(prog)), big=big, loops=loops, cmp=cmpc,
                         origin=origin, n_suite=len(suite)))
ys = [r['ok'] for r in rows]
grp = [r['task'] for r in rows]
out = {'programs': len(rows), 'surviving': sum(ys), 'broken': len(ys) - sum(ys),
       'tasks': len(set(grp)), 'tasks_mixed': sum(1 for t in set(grp) if 0 < sum(r['ok'] for r in rows if r['task'] == t) < sum(1 for r in rows if r['task'] == t))}
for f in ('log_chars', 'big', 'loops', 'cmp'):
    s = [r[f] for r in rows]
    out[f] = {'pooled_auc': round(auc(s, ys), 3), 'within_task_auc': [round(within_auc(s, ys, grp)[0], 3), within_auc(s, ys, grp)[1]]}
print(json.dumps(out, indent=1))
json.dump(out, open('/home/user/agentrs/swm/results/swm3/gen/hypothesis_prior/stream_labels.json', 'w'), indent=1)

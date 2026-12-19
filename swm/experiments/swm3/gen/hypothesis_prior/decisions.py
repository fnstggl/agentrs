"""Reconstruct the logged learner's DECISION POINTS (non-fallback submissions of the Haiku-only arms) from the
calltable: candidates = each conversation's latest program before the submission, consistent with the examples
bought by then, whose answer was not already judged wrong. Validated against the trace's live / groups counts.
Gives (i) the honest labels a learner observes (the submitted answer's verdict) and (ii) the real selection problems."""
import json, math, sys
from collections import defaultdict, Counter
sys.path.insert(0, '/home/user/agentrs/swm/experiments/swm3/gen/hypothesis_prior')
from common_hp import load, HAIKU_ARMS

W = '/home/user/carc/runs/'


def decision_points():
    rows, inst, cons = load()
    byk = {(c['run'], c['step'], c['order']): c for c in cons}
    traces = {}
    for run in {r['run'] for r in rows}:
        for x in open(W + run + '/trace.jsonl'):
            t = json.loads(x)
            traces[(run, t['step'])] = t
    dps = []
    match = Counter()
    for (run, st), rs in inst.items():
        if rs[0]['arm'] not in HAIKU_ARMS:
            continue
        t = traces[(run, st)]
        wrong = set()
        for si, s in enumerate(t['submits']):
            if s['kind'] == 'fallback':
                continue
            c, b = s['calls'], s['bought']
            latest = {}
            for r in rs:
                if r['order'] < c:
                    latest[r['conv']] = r
            live = [r for r in latest.values() if r['test_out_key'] and len(r['pair_exact']) >= b
                    and all(r['pair_exact'][:b]) and r['test_out_key'] not in wrong]
            groups = Counter(r['test_out_key'] for r in live)
            ok = (len(live) == s['live'] and len(groups) == s['groups'])
            match[ok] += 1
            # the logged choice: the plurality answer (ties: the earliest-written)
            if groups:
                top = max(groups.items(), key=lambda kv: (kv[1], -min(r['order'] for r in live if r['test_out_key'] == kv[0])))[0]
            else:
                top = None
            right = [k for k in groups if any(r['right_output'] for r in live if r['test_out_key'] == k)]
            if s['correct'] and top not in right and right:
                top = right[0]                 # the verdict pins the submitted answer down
            ans = []
            for k, n in groups.items():
                rr = [r for r in live if r['test_out_key'] == k]
                fs = [byk.get((run, st, r['order'])) or r for r in rr]
                ans.append({'key': k, 'y': int(rr[0]['right_output']), 'agree': n,
                            'first': min(r['order'] for r in rr),
                            'log_chars': sum(math.log(1 + f['chars']) for f in fs) / len(fs),
                            'loops': sum(f.get('loops', 0) for f in fs) / len(fs),
                            'big_literals': sum(f.get('big_literals', 0) for f in fs) / len(fs),
                            'cmp_const': sum(f.get('cmp_const', 0) or 0 for f in fs) / len(fs),
                            'n_eq_ex': sum(f.get('n_eq_ex', 0) or 0 for f in fs) / len(fs),
                            'eq_gain': sum(f.get('eq_gain', 0) or 0 for f in fs) / len(fs),
                            'repair': sum(int(f['round'] > 1) for f in fs) / len(fs),
                            'submitted': int(k == top)})
            dps.append({'key': (run, st), 'fam': rs[0]['fam'], 'arm': rs[0]['arm'], 'i': si, 'kind': s['kind'],
                        'correct': bool(s['correct']), 'recon_ok': ok, 'answers': ans, 'calls': c, 'bought': b,
                        'top': top})
            if not s['correct'] and top is not None:
                wrong.add(top)
    return dps, match


if __name__ == '__main__':
    dps, match = decision_points()
    print('decision points', len(dps), 'reconstruction matches trace live/groups:', dict(match))
    ok = [d for d in dps if d['recon_ok']]
    print('kinds', Counter((d['kind'], d['correct']) for d in dps))
    mixed = [d for d in dps if any(a['y'] for a in d['answers']) and any(not a['y'] for a in d['answers'])]
    print('mixed decision points', len(mixed), 'families', len({d['fam'] for d in mixed}),
          'logged choice right', sum(d['correct'] for d in mixed))
    only_wrong = [d for d in dps if d['answers'] and not any(a['y'] for a in d['answers'])]
    print('all-wrong decision points', len(only_wrong), 'kinds', Counter(d['kind'] for d in only_wrong))
    # consistency of verdict with reconstruction
    agree = sum(1 for d in dps if d['answers'] and any(a['submitted'] and a['y'] == int(d['correct']) for a in d['answers']))
    print('submitted-answer label agrees with trace verdict', agree, 'of', sum(1 for d in dps if d['answers']))

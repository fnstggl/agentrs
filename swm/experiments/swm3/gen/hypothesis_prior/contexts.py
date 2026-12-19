"""Decision contexts: the candidates a learner actually chooses among.
  G2: an instance's proposals written with 2 examples available and consistent with them (the 2-example stage);
  G3: an instance's proposals consistent with its first 3 examples (any time; the 3-example stage, end of instance).
A candidate ANSWER = a distinct test output among the context's programs; its features = mean over its programs;
agreement = distinct conversations producing it (visible to the learner at the end of the stage)."""
import math, sys
from collections import defaultdict, Counter
sys.path.insert(0, '/home/user/agentrs/swm/experiments/swm3/gen/hypothesis_prior')
from common_hp import load

FEATS = ["lines", "chars", "int_literals", "big_literals", "branches", "loops", "funcs", "uses_len", "cmp_const",
         "dim_literals", "grid_literal", "colour_literals", "repair", "n_eq_ex", "n_eq_test", "eq_break", "eq_gain",
         "ceq_ex", "ceq_test", "err_frac_tf", "change_dev", "change_rel_dev", "identity_on_test", "ncol_out_outside",
         "size_ratio_outside"]


def contexts():
    rows, inst, cons = load()
    byk = {(c['run'], c['step'], c['order']): c for c in cons}
    out = []          # list of contexts: dict(key, fam, arm, stage, answers=[dict(feats..., y, agree, n_prog)])
    for (run, st), rs in inst.items():
        for stage in (2, 3):
            if stage == 2:
                cand = [r for r in rs if min(r['n_avail'], r['n_pos']) == 2 and r['consistent_avail']]
            else:
                if rs[0]['n_pos'] < 3:
                    continue
                cand = [r for r in rs if len(r['pair_exact']) >= 3 and all(r['pair_exact'][:3]) and r['test_out_key']]
            cand = [r for r in cand if r['test_out_key']]
            if not cand:
                continue
            by = defaultdict(list)
            for r in cand:
                by[r['test_out_key']].append(r)
            ans = []
            for kk, rr in by.items():
                feats = [byk.get((run, st, r['order'])) for r in rr]
                feats = [f for f in feats if f is not None and f.get('run_ok', True)]
                a = {'key': kk, 'y': int(rr[0]['right_output']), 'agree': len({r['conv'] for r in rr}),
                     'n_prog': len(rr), 'first': min(r['order'] for r in rr)}
                for f in FEATS:
                    v = [float(x.get(f, 0) or 0) for x in feats] or [float(rr[0].get(f, 0) or 0)]
                    a[f] = sum(v) / len(v)
                a['log_chars'] = math.log(1 + a['chars'])
                ans.append(a)
            out.append({'key': (run, st), 'fam': rs[0]['fam'], 'arm': rs[0]['arm'], 'stage': stage,
                        'solved': rs[0]['solved'], 'answers': ans})
    return out


if __name__ == '__main__':
    cx = contexts()
    print(len(cx), 'contexts')
    for stage in (2, 3):
        c = [x for x in cx if x['stage'] == stage]
        mixed = [x for x in c if any(a['y'] for a in x['answers']) and any(not a['y'] for a in x['answers'])]
        print('stage', stage, 'contexts', len(c), 'with right', sum(any(a['y'] for a in x['answers']) for x in c),
              'mixed', len(mixed), 'fams mixed', len({x['fam'] for x in mixed}),
              'answers/ctx', round(sum(len(x['answers']) for x in c) / len(c), 2))

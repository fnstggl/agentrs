"""(b)+(c) The learned prior at the logged learner's REAL decision points (Haiku-only arms, 240 instances), leave-
family-out. Rankers: logged plurality choice; length only; a small logistic prior fitted (i) on full labels of other
families' consistent answers (decision contexts G2/G3) or (ii) HONESTLY on the verdicts of the answers other families'
learners actually submitted. First-order replay: at each decision point the policy's choice replaces the logged one;
a right choice ends the instance there (no later wrong answers, no later purchases), a wrong one is charged as logged."""
import json, math, random, sys
from collections import defaultdict, Counter
sys.path.insert(0, '/home/user/agentrs/swm/experiments/swm3/gen/hypothesis_prior')
from decisions import decision_points
from contexts import contexts
RES = '/home/user/agentrs/swm/results/swm3/gen/hypothesis_prior/'
FE = ['log_chars', 'loops', 'big_literals', 'cmp_const', 'n_eq_ex', 'agree']


def logit_fit(X, Y, lam=1.0, iters=400, lr=0.2):
    d = len(X[0])
    mu = [sum(x[j] for x in X) / len(X) for j in range(d)]
    sd = [(sum((x[j] - mu[j]) ** 2 for x in X) / len(X)) ** .5 or 1.0 for j in range(d)]
    Z = [[(x[j] - mu[j]) / sd[j] for j in range(d)] for x in X]
    w, b = [0.0] * d, 0.0
    for _ in range(iters):
        gw, gb = [lam * wi / len(Z) for wi in w], 0.0
        for z, y in zip(Z, Y):
            p = 1 / (1 + math.exp(-max(-30, min(30, b + sum(wi * zi for wi, zi in zip(w, z))))))
            for j in range(d):
                gw[j] += (p - y) * z[j] / len(Z)
            gb += (p - y) / len(Z)
        w = [wi - lr * g for wi, g in zip(w, gw)]
        b -= lr * gb
    return lambda x: b + sum(wi * (xi - m) / s for wi, xi, m, s in zip(w, x, mu, sd)), dict(zip(FE, [round(v, 2) for v in w]))


def main():
    dps, _ = decision_points()
    cx = contexts()
    by_inst = defaultdict(list)
    for d in dps:
        by_inst[d['key']].append(d)
    fams = sorted({d['fam'] for d in dps})
    pol = {}
    weights = defaultdict(list)
    for f in fams:
        # (i) full labels: every consistent answer of other families' decision contexts (Haiku + escalation arms)
        tr = [a for c in cx if c['fam'] != f for a in c['answers']]
        full, wf = logit_fit([[a[k] for k in FE] for a in tr], [a['y'] for a in tr])
        # (ii) honest labels: only the answers the learner SUBMITTED, with their verdicts (other families)
        hs = [a for d in dps if d['fam'] != f for a in d['answers'] if a['submitted']]
        honest, wh = logit_fit([[a[k] for k in FE] for a in hs], [a['y'] for a in hs])
        weights['full'].append(wf); weights['honest'].append(wh)
        pol[f] = {'full': full, 'honest': honest}
    out = {}
    rng = random.Random(0)
    for name in ('logged', 'length', 'full', 'honest', 'oracle'):
        per_fam = defaultdict(lambda: Counter())
        for key, ds in by_inst.items():
            fam = ds[0]['fam']
            res = Counter()
            first = True
            for d in sorted(ds, key=lambda x: x['i']):
                if not d['answers']:
                    continue
                if name == 'logged':
                    ok = d['correct']
                else:
                    if name == 'length':
                        s = lambda a: a['log_chars']
                    elif name == 'oracle':
                        s = lambda a: a['y']
                    else:
                        m = pol[fam][name]
                        s = lambda a: m([a[k] for k in FE])
                    best = max(d['answers'], key=lambda a: (s(a), a['agree']))
                    ok = bool(best['y'])
                if first:
                    res['first_correct'] += int(ok)
                    res['first_n'] += 1
                    first = False
                if ok:
                    res['solved_at_dp'] += 1
                    break
                res['wrong'] += 1
            res['inst'] += 1
            per_fam[fam] += res
        tot = sum(per_fam.values(), Counter())
        out[name] = dict(instances=tot['inst'], solved_at_decision=tot['solved_at_dp'], wrong_before=tot['wrong'],
                         first_correct=tot['first_correct'], first_n=tot['first_n'])
        out[name]['_per_fam'] = {f: dict(v) for f, v in per_fam.items()}
    base = out['logged']['_per_fam']
    for name in ('length', 'full', 'honest', 'oracle'):
        pf = out[name]['_per_fam']
        diffs = [(pf[f].get('solved_at_dp', 0) - base[f].get('solved_at_dp', 0)) for f in base]
        dw = [(pf[f].get('wrong', 0) - base[f].get('wrong', 0)) for f in base]
        dfc = [(pf[f].get('first_correct', 0) - base[f].get('first_correct', 0)) for f in base]
        out[name]['delta_vs_logged'] = {'solved_at_decision': sum(diffs), 'wrong': sum(dw), 'first_correct': sum(dfc),
                                        'fams_better_first': sum(1 for x in dfc if x > 0),
                                        'fams_worse_first': sum(1 for x in dfc if x < 0)}
    for name in out:
        out[name].pop('_per_fam')
    out['mean_weights'] = {k: {f: round(sum(w[f] for w in v) / len(v), 2) for f in FE} for k, v in weights.items()}
    out['honest_training_labels'] = Counter(a['y'] for d in dps for a in d['answers'] if a['submitted'])
    print(json.dumps(out, indent=1))
    json.dump(out, open(RES + 'decision_replay.json', 'w'), indent=1)


if __name__ == '__main__':
    main()

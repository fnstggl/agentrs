"""(a)/(b) A learned prior over consistent answers, fitted leave-FAMILY-out as a conditional logit (softmax over the
candidate answers of one decision context), evaluated on the held-out family's MIXED contexts (a right and a wrong
consistent answer coexist) against the agreement/earliest baseline the learner uses."""
import json, math, random, sys
from collections import defaultdict
sys.path.insert(0, '/home/user/agentrs/swm/experiments/swm3/gen/hypothesis_prior')
from contexts import contexts

RES = '/home/user/agentrs/swm/results/swm3/gen/hypothesis_prior/'


def zfit(cx, feats):
    vals = defaultdict(list)
    for c in cx:
        for a in c['answers']:
            for f in feats:
                vals[f].append(a[f])
    mu = {f: sum(v) / len(v) for f, v in vals.items()}
    sd = {f: (sum((x - mu[f]) ** 2 for x in v) / len(v)) ** 0.5 or 1.0 for f, v in vals.items()}
    return mu, sd


def fit(cx, feats, lam=1.0, iters=300, lr=0.1, labels='y'):
    """conditional logit; contexts with >=2 answers and exactly the labelled structure needed."""
    mu, sd = zfit(cx, feats)
    use = [c for c in cx if len(c['answers']) >= 2 and any(a[labels] == 1 for a in c['answers'])
           and any(a[labels] == 0 for a in c['answers'])]
    w = [0.0] * len(feats)
    X = [[[(a[f] - mu[f]) / sd[f] for f in feats] for a in c['answers']] for c in use]
    Y = [[a[labels] for a in c['answers']] for c in use]
    for _ in range(iters):
        g = [lam * wi for wi in w]
        for xs, ys in zip(X, Y):
            s = [sum(wi * xi for wi, xi in zip(w, x)) for x in xs]
            m = max(s)
            e = [math.exp(v - m) for v in s]
            Z = sum(e)
            p = [v / Z for v in e]
            npos = sum(ys)
            for x, pi, yi in zip(xs, p, ys):
                coef = pi - yi / npos
                for j in range(len(w)):
                    g[j] += coef * x[j]
        n = max(1, len(X))
        w = [wi - lr * gi / n * (1 if True else 0) for wi, gi in zip(w, g)]
    return w, mu, sd, len(use)


def score(a, w, mu, sd, feats):
    return sum(wi * (a[f] - mu[f]) / sd[f] for wi, f in zip(w, feats))


def rank_metrics(ans, key):
    """expected number of wrong answers ranked before the first right one (ties broken uniformly) and P(top right)."""
    s = sorted(ans, key=lambda a: -key(a))
    # tie-aware expectation by random tie breaking (Monte Carlo light: exact via groups)
    groups = []
    for a in s:
        if groups and abs(key(groups[-1][0]) - key(a)) < 1e-12:
            groups[-1].append(a)
        else:
            groups.append([a])
    wrong_before, top = 0.0, 0.0
    first = True
    for gset in groups:
        r = sum(a['y'] for a in gset)
        n = len(gset)
        if r:
            wrong_before += (n - r) / (r + 1)
            if first:
                top = r / n
            break
        wrong_before += n
        first = False
    return wrong_before, top


def boot(per, n=2000, seed=1):
    keys = list(per)
    rng = random.Random(seed)
    v = []
    for _ in range(n):
        smp = [rng.choice(keys) for _ in keys]
        num = sum(per[k][0] for k in smp)
        den = sum(per[k][1] for k in smp)
        v.append(num / den if den else 0)
    v.sort()
    return [round(v[int(.025 * n)], 3), round(v[int(.975 * n) - 1], 3)]


def evaluate(cx, feats, lam=1.0, labels='y', train_filter=None, name=''):
    fams = sorted({c['fam'] for c in cx})
    per_model, per_base, per_rand, per_top_m, per_top_b = {}, {}, {}, {}, {}
    weights = []
    for f in fams:
        tr = [c for c in cx if c['fam'] != f]
        if train_filter:
            tr = train_filter(tr)
        w, mu, sd, nuse = fit(tr, feats, lam=lam, labels=labels)
        weights.append(w)
        te = [c for c in cx if c['fam'] == f and any(a['y'] for a in c['answers'])
              and any(not a['y'] for a in c['answers'])]
        if not te:
            continue
        wm = wb = wr = tm = tb = 0.0
        for c in te:
            a1, t1 = rank_metrics(c['answers'], lambda a: score(a, w, mu, sd, feats) + 1e-9 * 0)
            a2, t2 = rank_metrics(c['answers'], lambda a: a['agree'] * 1000 - a['first'])
            a3, _ = rank_metrics(c['answers'], lambda a: 0.0)
            wm += a1; wb += a2; wr += a3; tm += t1; tb += t2
        per_model[f] = (wm, len(te)); per_base[f] = (wb, len(te)); per_rand[f] = (wr, len(te))
        per_top_m[f] = (tm, len(te)); per_top_b[f] = (tb, len(te))
    n = sum(v[1] for v in per_model.values())
    diff = {f: (per_model[f][0] - per_base[f][0], per_model[f][1]) for f in per_model}
    dtop = {f: (per_top_m[f][0] - per_top_b[f][0], per_top_m[f][1]) for f in per_model}
    wins = sum(1 for f in per_model if per_model[f][0] < per_base[f][0] - 1e-9)
    loss = sum(1 for f in per_model if per_model[f][0] > per_base[f][0] + 1e-9)
    avgw = [round(sum(w[j] for w in weights) / len(weights), 3) for j in range(len(feats))]
    r = dict(name=name, feats=feats, contexts=n, families=len(per_model),
             wrong_before_model=round(sum(v[0] for v in per_model.values()) / n, 3),
             wrong_before_base=round(sum(v[0] for v in per_base.values()) / n, 3),
             wrong_before_random=round(sum(v[0] for v in per_rand.values()) / n, 3),
             diff_model_minus_base=round(sum(v[0] for v in diff.values()) / n, 3), diff_ci=boot(diff),
             top_model=round(sum(v[0] for v in per_top_m.values()) / n, 3),
             top_base=round(sum(v[0] for v in per_top_b.values()) / n, 3), dtop_ci=boot(dtop),
             fam_wins=wins, fam_losses=loss, mean_weights=dict(zip(feats, avgw)))
    return r


if __name__ == '__main__':
    cx = contexts()
    out = []
    SETS = {
        'agree_only': ['agree'],
        'occam_static': ['log_chars', 'big_literals', 'cmp_const', 'loops'],
        'static+agree': ['log_chars', 'big_literals', 'cmp_const', 'loops', 'agree'],
        'invariance': ['n_eq_ex', 'eq_gain', 'agree'],
        'all_small': ['log_chars', 'loops', 'big_literals', 'cmp_const', 'n_eq_ex', 'agree', 'repair'],
        'length_only': ['log_chars'],
    }
    for stage in (2, 3, 0):
        c = [x for x in cx if stage == 0 or x['stage'] == stage]
        for nm, fs in SETS.items():
            r = evaluate(c, fs, lam=1.0, name=f'stage{stage or "both"}:{nm}')
            out.append(r)
            print(r['name'], 'ctx', r['contexts'], 'fams', r['families'], 'wrong-before model', r['wrong_before_model'],
                  'base', r['wrong_before_base'], 'rand', r['wrong_before_random'], 'diff', r['diff_model_minus_base'],
                  r['diff_ci'], 'top', r['top_model'], 'vs', r['top_base'], r['dtop_ci'], 'W/L', r['fam_wins'],
                  r['fam_losses'], r['mean_weights'])
    json.dump(out, open(RES + 'rank_lofo.json', 'w'), indent=1)

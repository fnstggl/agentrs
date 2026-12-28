"""Post-hoc practice intervention. Use replay.py's directory to resolve imports.

From engineering/:
    OPENBLAS_NUM_THREADS=1 python3 -B finding_a/forensics/intervene.py study.json out.json

One arm removes only the known raw conditional trend from bend, an oracle change
to the practice distribution. One arm averages gradients on y and -y, doubling
forward/backward work while keeping distinct responses and updates fixed.
Controls use one fair sign per episode or an extra ordinary optimizer pass
through the exact same supports and queries. The latter uses twice the updates.
Evaluation uses unchanged, unseen draws of the original generators.
"""
import argparse
import json
from pathlib import Path
from time import process_time
import numpy as np

from replay import prior_digest, episodes, diagnose, sci, summarize


ARMS = ('original', 'center_bend', 'random_sign', 'two_pass', 'sign_average')


def train(seed, count, arm):
    """Replicate the original Adam steps, changing only the indicated signal."""
    if arm not in ARMS:
        raise ValueError(arm)
    params = sci.init(seed)
    m, v = [[np.zeros_like(p) for p in params] for _ in range(2)]
    sign_rng = np.random.default_rng(10_000_000 + seed)
    labels = 0
    for step in range(count*(2 if arm == 'two_pass' else 1)):
        i = step % count
        if i == 0:
            rng = np.random.default_rng(seed)
        family = sci.PRACTICE[i % len(sci.PRACTICE)]
        x, y = sci.world(seed*100000 + i, family)
        n = int(rng.integers(8, 32))
        perm = rng.permutation(len(x))
        ids, q = perm[:n], perm[n:n+24]
        if arm == 'center_bend' and family == 'bend':
            y = y - (np.mean(x**2, axis=1) - 1.)
        if arm == 'random_sign' and sign_rng.integers(2):
            y = -y
        x = sci.standardize(x)
        _, grads = sci.objective(params, x, y, ids, q)
        if arm == 'sign_average':
            _, opposite = sci.objective(params, x, -y, ids, q)
            grads = [(a+b)*0.5 for a, b in zip(grads, opposite)]
        if step < count:
            labels += n + 24
        for j, g in enumerate(grads):
            m[j] = 0.9*m[j] + 0.1*g
            v[j] = 0.999*v[j] + 0.001*g*g
            params[j] -= 0.01 * (m[j]/(1-0.9**(step+1))) / (np.sqrt(v[j]/(1-0.999**(step+1))) + 1e-8)
    return params, labels


def gradient_check(params):
    """Check all weights and both branches of the normalization floor."""
    _, x, y, ids, q = next(episodes(760225, 760_000_000, 1, ('joint',)))
    out = []
    eps = 1e-5
    for scale in (0.1, 1.0):
        response = y * (scale / y[ids].std())

        def value(p):
            return sci.objective(p, x, response, ids, q)

        _, analytic = value(params)
        numeric = []
        for j, par in enumerate(params):
            est = np.zeros_like(par)
            for ij in np.ndindex(par.shape):
                minus, plus = [p.copy() for p in params], [p.copy() for p in params]
                minus[j][ij] -= eps
                plus[j][ij] += eps
                est[ij] = (value(plus)[0]-value(minus)[0]) / (2*eps)
            numeric.append(est)
        a, b = [np.concatenate([g.ravel() for g in grads]) for grads in [analytic, numeric]]
        np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-8)
        out.append(dict(support_sd=scale, eps=eps, coordinates=len(a),
                        max_abs_error=float(abs(a-b).max()),
                        relative_l2=float(np.linalg.norm(a-b) / np.linalg.norm(a))))
    return out


def run(study, tasks=256):
    count = max(study['counts'])
    seeds = study['seeds']
    rows = {r['seed']: r for r in study['rows'] if r['n'] == count}
    result = dict(seeds=seeds, episodes=count, families=study['worlds'],
                  tasks_per_family=tasks, numpy=np.__version__,
                  summary_order=['mean', 'SE over worlds conditional on seeds', 'seed means'],
                  delta_sign='arm minus comparator (lower error is better)',
                  distinct_labels_by_seed=[rows[s]['practice_labels'] for s in seeds],
                  checkpoints={}, results={})
    fitted = {}
    for arm in ARMS:
        t0 = process_time()
        digests = []
        for seed in seeds:
            model, labels = train(seed, count, arm)
            digest = prior_digest(model)
            if labels != rows[seed]['practice_labels']:
                raise ValueError('practice budget mismatch')
            if arm == 'original' and digest != rows[seed]['weights_digest']:
                raise ValueError('original checkpoint mismatch')
            digests.append(digest)
            fitted[arm, seed] = model
        result['checkpoints'][arm] = dict(
            cpu_s=process_time()-t0, digests=digests,
            gradient_evals_per_seed=count*(2 if arm in ('sign_average', 'two_pass') else 1),
            optimizer_steps_per_seed=count*(2 if arm == 'two_pass' else 1))
    result['gradient_check'] = gradient_check(fitted['original', seeds[0]])
    fresh = list(episodes(761113, 761_000_000, tasks*len(study['worlds']), study['worlds']))
    for family in study['worlds']:
        subset = [ep for ep in fresh if ep[0] == family]
        result['results'][family] = {}
        for arm in ARMS:
            metrics = [[diagnose(fitted[arm, seed], ep, None, extra=True) for ep in subset]
                       for seed in seeds]
            arrays = {k: np.array([[case[k] for case in lineage] for lineage in metrics])
                      for k in metrics[0][0]}
            if arm == 'original':
                reference = arrays
            if arm == 'two_pass':
                repeated = arrays
            stats = {k: summarize(a) for k, a in arrays.items()}
            for k in ('mse', 'loss', 'radial_delta', 'slope_over_scale'):
                stats[k+'_vs_original'] = summarize(arrays[k]-reference[k])
                if arm == 'sign_average':
                    stats[k+'_vs_two_pass'] = summarize(arrays[k]-repeated[k])
            result['results'][family][arm] = stats
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('study', type=Path)
    p.add_argument('out', type=Path)
    args = p.parse_args()
    t0 = process_time()
    result = run(json.loads(args.study.read_text()))
    result['cpu_s'] = process_time()-t0
    with args.out.open('x') as fp:
        json.dump(result, fp, allow_nan=False)

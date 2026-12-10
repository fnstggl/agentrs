"""Latent-concept-DAG stream ("compositional boolean world") for the I2 toy.

Inputs x in {0,1}^n (uniform).  Latent concepts are built level by level; each
concept is a random non-degenerate, roughly balanced boolean function of 2 or 3
parents drawn from the previous one or two levels (level 0 = raw bits).  A
fraction of concepts is HIDDEN (never presented as a task) but still used as a
parent: a learner can only reach the concepts above them by inventing an
unsupervised intermediate unit.  Every presented concept is a task: K labelled
examples (label noise eps), shown once, in a jittered level order.

After the main stream a LATE block probes plasticity / unit-class bias:
  * 'novel'  : fresh gates over raw bits (should be as easy as at the start),
  * 'dense'  : majority of 7 raw bits (a dense linear-threshold concept that
               is costly to express with sparse lookup units).

The generator is NOT the learner's hypothesis class: generator gates have
fan-in 3 with prob p_fan3 and concepts may hide; the learner only has fan-in<=3
lookup units and at most one hidden helper per search.
"""
import numpy as np


def _depends_on_all(table, k):
    for b in range(k):
        bit = 1 << (k - 1 - b)
        idx = np.arange(2 ** k)
        if np.all(table[idx] == table[idx ^ bit]):
            return False
    return True


def _pattern(vals, parents):
    idx = np.zeros(vals[0].shape[0], dtype=np.int64)
    for p in parents:
        idx = idx * 2 + vals[p]
    return idx


class ConceptWorld:
    def __init__(self, n_in=32, level_sizes=(10, 10, 10, 8, 8), p_fan3=0.3,
                 hidden_frac=0.2, jitter=0.75, n_novel=4, n_dense=3, seed=0,
                 n_ref=20000):
        rng = np.random.default_rng(seed)
        self.n_in = n_in
        Xref = rng.integers(0, 2, size=(n_ref, n_in), dtype=np.int64)
        vals = [Xref[:, i] for i in range(n_in)]
        self.concepts = []          # list of dicts; concept id = n_in + position
        levels = [0] * n_in

        def ok_new(v):
            m = v.mean()
            if m < 0.25 or m > 0.75:
                return False
            for c in range(n_in, len(vals)):
                agree = (v == vals[c]).mean()
                if agree > 0.95 or agree < 0.05:
                    return False
            return True

        for L, size in enumerate(level_sizes, start=1):
            made, tries = 0, 0
            while made < size:
                tries += 1
                if tries > 20000:
                    raise RuntimeError("generator stuck")
                k = 3 if rng.random() < p_fan3 else 2
                prev = [i for i, l in enumerate(levels) if l == L - 1]
                lower = [i for i, l in enumerate(levels) if max(0, L - 2) <= l <= L - 1]
                first = int(rng.choice(prev))
                cand = [i for i in lower if i != first]
                others = [int(o) for o in rng.choice(cand, size=k - 1, replace=False)]
                parents = [first] + others
                table = rng.integers(0, 2, size=2 ** k)
                if not _depends_on_all(table, k):
                    continue
                v = table[_pattern(vals, parents)]
                if not ok_new(v):
                    continue
                self.concepts.append(dict(kind='lut', level=L, parents=parents,
                                          table=table, hidden=False, block='main'))
                vals.append(v)
                levels.append(L)
                made += 1

        # hide a fraction of non-top-level concepts
        main_ids = [j for j, c in enumerate(self.concepts) if c['level'] < len(level_sizes)]
        n_hide = int(round(hidden_frac * len(main_ids)))
        for j in rng.choice(main_ids, size=n_hide, replace=False):
            self.concepts[int(j)]['hidden'] = True

        # late block
        made = 0
        while made < n_novel:
            k = 3 if rng.random() < p_fan3 else 2
            parents = [int(p) for p in rng.choice(n_in, size=k, replace=False)]
            table = rng.integers(0, 2, size=2 ** k)
            if not _depends_on_all(table, k):
                continue
            v = table[_pattern(vals, parents)]
            if not ok_new(v):
                continue
            self.concepts.append(dict(kind='lut', level=1, parents=parents, table=table,
                                      hidden=False, block='novel'))
            vals.append(v)
            levels.append(1)
            made += 1
        for _ in range(n_dense):
            parents = [int(p) for p in rng.choice(n_in, size=7, replace=False)]
            self.concepts.append(dict(kind='maj', level=1, parents=parents, table=None,
                                      hidden=False, block='dense'))
            vals.append((Xref[:, parents].sum(1) >= 4).astype(np.int64))
            levels.append(1)

        # task order: main tasks by jittered level, then late block
        main_tasks = [j for j, c in enumerate(self.concepts)
                      if c['block'] == 'main' and not c['hidden']]
        keys = [self.concepts[j]['level'] + rng.uniform(-jitter, jitter) for j in main_tasks]
        order = [main_tasks[i] for i in np.argsort(keys)]
        late = [j for j, c in enumerate(self.concepts) if c['block'] != 'main']
        rng.shuffle(late)
        self.task_order = order + list(late)
        self.rng = rng

    # ------------------------------------------------------------------
    def eval_all(self, X):
        """Values of all concepts (list index = concept position) on X (N x n_in)."""
        X = X.astype(np.int64)
        vals = [X[:, i] for i in range(self.n_in)]
        for c in self.concepts:
            if c['kind'] == 'lut':
                vals.append(c['table'][_pattern(vals, c['parents'])])
            else:
                vals.append((X[:, c['parents']].sum(1) >= 4).astype(np.int64))
        return np.stack(vals[self.n_in:], axis=1).astype(np.uint8)   # N x n_concepts

    def sample_task(self, j, K, eps, rng):
        X = rng.integers(0, 2, size=(K, self.n_in), dtype=np.uint8)
        y = self.eval_all(X)[:, j].copy()
        flip = rng.random(K) < eps
        y[flip] ^= 1
        return X, y

    def describe(self):
        out = []
        for j, c in enumerate(self.concepts):
            out.append(dict(id=j, level=c['level'], block=c['block'], hidden=bool(c['hidden']),
                            fan_in=len(c['parents']), kind=c['kind']))
        return out

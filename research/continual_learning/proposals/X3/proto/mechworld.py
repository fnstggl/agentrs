"""MechWorld: a CPU-scale controlled world with KNOWN causal structure and a finite library of
recurring mechanism versions (ARCH-X3 prototype).

State s in R^J (J=6), action a in [-1,1]^2.  Variable j evolves by its *current mechanism version* v=ctx[j]:

    s'_j = 1.2 * tanh( b_{jv} * s_j + h_{jv}(s_{q_{jv}}) + g_{jv} * a_{act(j)} + d_{jv} ) + eps,  eps ~ N(0, noise^2)

  * parent set of (j, v) is {j} U {q_jv} (q may be None) plus, for actuated variables 0 and 1, one action dim;
    versions of the same variable may have DIFFERENT parents (structural mechanism change);
  * h_jv is a random 1-D tanh network (not representable exactly by the learner's random features);
  * g_jv may flip sign between versions ("reversed controls").
Default causal chain: a0->s0->s2->s4->s5, a1->s1->s3->(s4|s5).  Non-actuated variables can only be
controlled through causal chains, so novel objectives on them require multi-step planning.

A "context" is the tuple ctx=(v_0..v_{J-1}); there are M^J contexts but only J*M mechanisms.
"""
import numpy as np

CAND_PARENTS = {0: [None, 1], 1: [None, 0], 2: [0, 1], 3: [1, 0], 4: [2, 3], 5: [4, 3]}
ACTUATED = {0: 0, 1: 1}


class MechWorld:
    def __init__(self, seed, J=6, M=3, noise=0.03):
        assert J == 6
        rng = np.random.default_rng(10_000 + seed)
        self.J, self.M, self.A, self.noise = J, M, 2, noise
        self.mech = []
        for j in range(J):
            vs = []
            for v in range(M):
                q = CAND_PARENTS[j][0] if v == 0 else CAND_PARENTS[j][rng.integers(len(CAND_PARENTS[j]))]
                H = 6
                vs.append(dict(
                    q=q,
                    b=rng.uniform(0.3, 0.9),
                    w=rng.normal(0, 2.0, H), c=rng.uniform(-1, 1, H), u=rng.normal(0, 1.2 / np.sqrt(H), H) * 1.5,
                    g=(rng.choice([-1, 1]) * rng.uniform(0.8, 1.3)) if j in ACTUATED else 0.0,
                    d=rng.uniform(-0.3, 0.3),
                ))
            self.mech.append(vs)

    def true_parents(self, j, v):
        q = self.mech[j][v]['q']
        return tuple(sorted({j} | ({q} if q is not None else set())))

    def mean_next(self, S, Aa, ctx, drift=None):
        """S (N,J), Aa (N,2), ctx length-J tuple -> mean of s' (N,J). drift: optional dict j->(alpha, v_to)
        mixing pre-activations of two versions (used only by the drift stress test)."""
        S = np.atleast_2d(S); Aa = np.atleast_2d(Aa)
        out = np.empty_like(S)
        for j in range(self.J):
            z = self._pre(S, Aa, j, ctx[j])
            if drift is not None and j in drift:
                al, v2 = drift[j]
                z = (1 - al) * z + al * self._pre(S, Aa, j, v2)
            out[:, j] = 1.2 * np.tanh(z)
        return out

    def _pre(self, S, Aa, j, v):
        m = self.mech[j][v]
        z = m['b'] * S[:, j] + m['d']
        if m['q'] is not None:
            x = S[:, m['q']]
            z = z + np.tanh(np.outer(x, m['w']) + m['c']) @ m['u']
        if j in ACTUATED:
            z = z + m['g'] * Aa[:, ACTUATED[j]]
        return z

    def step(self, S, Aa, ctx, rng, drift=None):
        mu = self.mean_next(S, Aa, ctx, drift)
        return mu + self.noise * rng.standard_normal(mu.shape)


class OUExplorer:
    """Shared behaviour policy for data collection (identical across learners): OU-like random actions."""
    def __init__(self, rng, rho=0.7, scale=0.6):
        self.rng, self.rho, self.scale = rng, rho, scale
        self.a = np.zeros(2)

    def __call__(self):
        self.a = np.clip(self.rho * self.a + self.scale * self.rng.standard_normal(2), -1, 1)
        return self.a.copy()


def rollout(world, ctx, rng, n_steps, reset_every=25, drift=None):
    """Random-exploration transitions in context ctx: returns S, A, S2 arrays."""
    S, A, S2 = [], [], []
    pol = OUExplorer(rng)
    s = rng.uniform(-1, 1, world.J)
    for t in range(n_steps):
        if t % reset_every == 0:
            s = rng.uniform(-1, 1, world.J)
        a = pol()
        s2 = world.step(s[None], a[None], ctx, rng, drift)[0]
        S.append(s); A.append(a); S2.append(s2)
        s = s2
    return np.array(S), np.array(A), np.array(S2)


def ctx_seed(seed, ctx, salt):
    h = 0
    for v in ctx:
        h = h * 7 + int(v) + 1
    return (seed * 1_000_003 + h * 101 + salt) % (2**31 - 1)


def make_stream(seed, n_seg, J=6, M=3, p2=0.4):
    """Sequence of contexts with SPARSE mechanism shifts: at each boundary 1 (or 2 w.p. p2) variables switch
    to a different (recurring) version.  Returns list of ctx tuples."""
    rng = np.random.default_rng(20_000 + seed)
    ctx = list(rng.integers(M, size=J))
    out = [tuple(ctx)]
    for _ in range(n_seg - 1):
        k = 2 if rng.random() < p2 else 1
        for j in rng.choice(J, size=k, replace=False):
            ctx[j] = int((ctx[j] + rng.integers(1, M)) % M)
        out.append(tuple(int(c) for c in ctx))
    return out

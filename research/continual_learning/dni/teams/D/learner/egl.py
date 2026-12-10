"""EGL — Explain-then-Grow Library learner (PROPOSAL_D1.md). Team D prototype for RQ-C / Family 3.

State: a library of FROZEN capacity-bounded neural modules (radius-r token-distribution transformers on the shared
tape interface), macros (call graphs over modules, no parameters), a program per context, and a small pending store
of tasks it could not yet explain.

Per new task (ctx, x, y):
  1. EXPLAIN (assimilation, zero new parameters): enumerate programs over modules (+ macros) up to `d_max` symbols,
     score each by log-likelihood on the task data plus a program prior (each symbol costs log |library| nats);
     accept the best if its chance-normalised accuracy >= tau_explain.
  2. GROW (one new module): hypotheses prefix + (NEW,) + suffix with |prefix| + |suffix| <= d_max - 1 over frozen
     modules. Suffix-free hypotheses are screened exactly (majority-label table of the prefix's output windows on a
     25 % hold-out); hypotheses with a suffix get a short gradient fit. The top `topk` are trained fully; the best is
     accepted iff its HELD-OUT normalised accuracy >= tau_grow (then the new module is frozen).
  3. DEFER: otherwise the task is stored as pending (bounded memory) and retried after every growth event.
  4. COMPRESS: contiguous sub-programs used by >= macro_min distinct contexts become macros.
Few-shot adaptation to a new ctx (adapt) is EXPLAIN only: k shots select a program; no parameters are added.
The learner never sees programs, depths or the number of primitives.
"""
from __future__ import annotations

import itertools
import math
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(1)


class Mod(nn.Module):
    """radius-r module: token distributions (n, V, L) -> logits (n, V, L)."""

    def __init__(self, V, hidden=48, radius=1):
        super().__init__()
        self.c1 = nn.Conv1d(V, hidden, 2 * radius + 1, padding=radius, padding_mode="circular")
        self.c2 = nn.Conv1d(hidden, hidden, 1)
        self.c3 = nn.Conv1d(hidden, V, 1)

    def forward(self, p):
        return self.c3(F.relu(self.c2(F.relu(self.c1(p)))))


class BatchedMods(nn.Module):
    """H independent Mod-shaped modules evaluated in one grouped convolution (hypothesis screening only)."""

    def __init__(self, H, V, hidden=48, radius=1):
        super().__init__()
        self.H, self.V = H, V
        self.c1 = nn.Conv1d(H * V, H * hidden, 2 * radius + 1, padding=radius, padding_mode="circular", groups=H)
        self.c2 = nn.Conv1d(H * hidden, H * hidden, 1, groups=H)
        self.c3 = nn.Conv1d(H * hidden, H * V, 1, groups=H)

    def forward(self, p):                       # p (n, H*V, L) -> logits (n, H, V, L)
        out = self.c3(F.relu(self.c2(F.relu(self.c1(p)))))
        return out.view(out.shape[0], self.H, self.V, out.shape[-1])


def onehot(x, V):
    return torch.from_numpy(np.eye(V, dtype=np.float32)[x]).transpose(1, 2).contiguous()


def nacc_t(logits, y, V):
    acc = (logits.argmax(1) == y).float().mean().item()
    return (acc - 1.0 / V) / (1.0 - 1.0 / V)


class EGL:
    def __init__(self, V, L, hidden=48, radius=1, d_max=3, tau_explain=0.9, tau_grow=0.9, macro_min=3,
                 use_macros=True, defer=True, mem_cap=512, short_steps=40, full_steps=400, final_steps=600, topk=2, screen_min=0.25, lr=1e-2,
                 seed=0, verbose=False):
        self.V, self.L, self.hidden, self.radius, self.d_max = V, L, hidden, radius, d_max
        self.tau_explain, self.tau_grow, self.macro_min = tau_explain, tau_grow, macro_min
        self.use_macros, self.defer, self.mem_cap = use_macros, defer, mem_cap
        self.short_steps, self.full_steps, self.topk, self.lr = short_steps, full_steps, topk, lr
        self.final_steps, self.screen_min = final_steps, screen_min
        self.rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        self.mods = nn.ModuleList()
        self.macros: list = []            # tuples of module ids
        self.progs: dict = {}             # ctx -> tuple of module ids (expanded)
        self.syms: dict = {}              # ctx -> tuple of symbols (for macro mining)
        self.pending: dict = {}           # ctx -> (X, Y)
        self.partial: dict = {}           # ctx -> best (unaccepted) program for pending ctxs
        self.events: list = []            # growth / explain / defer log
        self.n_scored = 0                 # programs scored (search effort)
        self.verbose = verbose

    # ------------------------------------------------------------------------------------------------ programs
    def _symbols(self):
        s = [(i,) for i in range(len(self.mods))]
        if self.use_macros:
            s += [tuple(m) for m in self.macros]
        return s

    def _programs(self, max_sym=None):
        """(expanded program, n_symbols) pairs, deduplicated by expansion (fewest symbols kept)."""
        max_sym = max_sym or self.d_max
        syms = self._symbols()
        best = {}
        for k in range(1, max_sym + 1):
            for combo in itertools.product(syms, repeat=k):
                prog = tuple(itertools.chain(*combo))
                if len(prog) > self.d_max + (1 if self.use_macros else 0):
                    continue
                if prog not in best or best[prog] > k:
                    best[prog] = k
        return list(best.items())

    @torch.no_grad()
    def _explain(self, X, Y):
        """best program over the library: returns (prog, nacc, loglik/token) or (None, -1, -inf)."""
        if len(self.mods) == 0:
            return None, -1.0, -math.inf
        p0 = onehot(X, self.V)
        y = torch.from_numpy(Y)
        cache = {}
        nsym = len(self._symbols())
        best = (None, -1.0, -math.inf, -math.inf)
        for prog, k in self._programs():
            # evaluate through the prefix cache (inputs of a depth-j module = softmax of the depth-(j-1) logits)
            key = ()
            for m in prog:
                nk = key + (m,)
                if nk not in cache:
                    inp = p0 if key == () else F.softmax(cache[key], 1)
                    cache[nk] = self.mods[m](inp)
                key = nk
            logits = cache[key]
            self.n_scored += 1
            ll = -F.cross_entropy(logits, y, reduction="sum").item()
            score = ll - k * math.log(max(nsym, 2))           # program prior: each symbol costs log|library|
            if score > best[3]:
                best = (prog, nacc_t(logits, y, self.V), ll / y.numel(), score)
        return best[0], best[1], best[2]

    # ------------------------------------------------------------------------------------------------ growth
    @torch.no_grad()
    def _prefix_out(self, prefix, p):
        for k in prefix:
            p = F.softmax(self.mods[k](p), 1)
        return p

    def _table_screen(self, pin_tr, ytr, pin_va, yva):
        """exact screen for suffix-free hypotheses: majority label per (hard) input window."""
        r = self.radius

        def win(p):
            t = p.argmax(1).numpy()
            cols = [np.roll(t, -o, axis=1) for o in range(-r, r + 1)]
            code = np.zeros_like(t)
            for c in cols:
                code = code * self.V + c
            return code.ravel()
        ctr, cva = win(pin_tr), win(pin_va)
        cnt = {}
        for c, yy in zip(ctr, ytr.numpy().ravel()):
            cnt.setdefault(c, Counter())[yy] += 1
        pred = np.array([cnt[c].most_common(1)[0][0] if c in cnt else -1 for c in cva])
        acc = float((pred == yva.numpy().ravel()).mean())
        return (acc - 1.0 / self.V) / (1.0 - 1.0 / self.V)

    def _fit(self, mod, pin_tr, ytr, suffix, steps, pin_va=None, yva=None):
        opt = torch.optim.Adam(mod.parameters(), lr=self.lr, foreach=False)
        best_state, best_va = None, -math.inf
        for s in range(steps):
            out = mod(pin_tr)
            for k in suffix:
                out = self.mods[k](F.softmax(out, 1))
            loss = F.cross_entropy(out, ytr)
            opt.zero_grad()
            loss.backward()
            opt.step()
            if pin_va is not None and (s + 1) % 50 == 0:
                va = self._eval_hyp(mod, pin_va, yva, suffix)
                if va > best_va:
                    best_va, best_state = va, {k: v.clone() for k, v in mod.state_dict().items()}
        if best_state is not None:
            mod.load_state_dict(best_state)
        return mod

    @torch.no_grad()
    def _eval_hyp(self, mod, pin, y, suffix):
        out = mod(pin)
        for k in suffix:
            out = self.mods[k](F.softmax(out, 1))
        return nacc_t(out, y, self.V)

    def _screen_batch(self, hyps, cache_tr, cache_va, ytr, yva, steps):
        """short joint fit of one fresh module per hypothesis (prefix, suffix) -> held-out nacc per hypothesis.
        Independent parameters per hypothesis, so the summed loss trains each exactly as if alone."""
        H = len(hyps)
        bm = BatchedMods(H, self.V, self.hidden, self.radius)
        xin_tr = torch.cat([cache_tr[pre] for pre, _ in hyps], 1)
        xin_va = torch.cat([cache_va[pre] for pre, _ in hyps], 1)
        groups = {}
        for i, (_, suf) in enumerate(hyps):
            groups.setdefault(tuple(suf), []).append(i)

        def head(xin, y):
            lg = bm(xin)                                       # (n, H, V, L)
            outs = [None] * H
            for suf, ii in groups.items():
                z = lg[:, ii]                                   # (n, h, V, L)
                n, h = z.shape[0], z.shape[1]
                z = z.reshape(n * h, self.V, -1)
                for k in suf:
                    z = self.mods[k](F.softmax(z, 1))
                z = z.view(n, h, self.V, -1)
                for j, i in enumerate(ii):
                    outs[i] = z[:, j]
            return torch.stack(outs, 1)                         # (n, H, V, L)

        opt = torch.optim.Adam(bm.parameters(), lr=self.lr, foreach=False)
        for _ in range(steps):
            out = head(xin_tr, ytr)
            loss = F.cross_entropy(out.permute(0, 2, 1, 3), ytr.unsqueeze(1).expand(-1, H, -1), reduction="mean") * H
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            out = head(xin_va, yva)
            acc = (out.argmax(2) == yva.unsqueeze(1)).float().mean(dim=(0, 2)).numpy()
        return (acc - 1.0 / self.V) / (1.0 - 1.0 / self.V)

    def _grow(self, X, Y):
        """best single-new-module explanation: ((nacc_heldout, prefix, suffix, module) | None, n_hypotheses_tried).
        Level-wise (Occam order), early exit as soon as a fully fitted hypothesis reaches tau_grow:
          level 0  prefix + NEW                 (|prefix| <= d_max-1; exact table screen, no gradient)
          level 1  NEW + suffix                 (|suffix| = 1)
          level 2  prefix + NEW + suffix        (|prefix| = |suffix| = 1)
          level 3  NEW + suffix                 (|suffix| = 2)
        Within a level: screen every hypothesis (exact table or a short fit), fully fit the top `topk`."""
        n = len(X)
        idx = self.rng.permutation(n)
        nva = max(2, n // 4)
        va, tr = idx[:nva], idx[nva:]
        p_tr, p_va = onehot(X[tr], self.V), onehot(X[va], self.V)
        ytr, yva = torch.from_numpy(Y[tr]), torch.from_numpy(Y[va])
        mods = list(range(len(self.mods)))
        P = lambda k: list(itertools.product(mods, repeat=k))          # noqa: E731
        levels = [[(pre, ()) for k in range(self.d_max) for pre in P(k)],
                  [((), suf) for suf in P(1)] if self.d_max >= 2 else [],
                  [(pre, suf) for pre in P(1) for suf in P(1)] if self.d_max >= 3 else [],
                  [((), suf) for suf in P(2)] if self.d_max >= 3 else []]
        cache_tr, cache_va = {}, {}
        best, tried = None, 0
        for hyps in levels:
            if not hyps:
                continue
            scored = []
            for pre, suf in hyps:
                tried += 1
                if pre not in cache_tr:
                    cache_tr[pre] = self._prefix_out(pre, p_tr)
                    cache_va[pre] = self._prefix_out(pre, p_va)
            sufhyps = [h for h in hyps if h[1]]
            if sufhyps:
                scs = self._screen_batch(sufhyps, cache_tr, cache_va, ytr, yva, self.short_steps)
                scored += [(float(sc), len(p) + len(q), p, q) for sc, (p, q) in zip(scs, sufhyps)]
            if self.radius == 1:      # exact table screen (216 windows) for suffix-free hypotheses
                for pre, suf in hyps:
                    if not suf:
                        sc = self._table_screen(cache_tr[pre], ytr, cache_va[pre], yva)
                        scored.append((sc, len(pre), pre, suf))
            else:                     # V^(2r+1) windows cannot be tabulated from one task: neural short fit instead
                nosuf = [h for h in hyps if not h[1]]
                if nosuf:
                    scs = self._screen_batch(nosuf, cache_tr, cache_va, ytr, yva, self.short_steps)
                    scored += [(float(sc), len(p), p, q) for sc, (p, q) in zip(scs, nosuf)]
            scored.sort(key=lambda t: (-t[0], t[1]))
            for sc, _, pre, suf in scored[:self.topk]:
                if sc < self.screen_min:             # not promising: a correct hypothesis screens far above chance
                    continue
                mod = Mod(self.V, self.hidden, self.radius)
                self._fit(mod, cache_tr[pre], ytr, suf, self.full_steps, cache_va[pre], yva)
                va_sc = self._eval_hyp(mod, cache_va[pre], yva, suf)
                if best is None or va_sc > best[0] + 1e-9:
                    best = (va_sc, pre, suf, mod)
            if best is not None and best[0] >= self.tau_grow:
                break
        if best is not None and best[0] >= self.tau_grow and self.final_steps:
            # consolidation fit: warm-start the accepted module on ALL the task's tapes (train + hold-out)
            va_sc, pre, suf, mod = best
            p_all = torch.cat([cache_tr[pre], cache_va[pre]])
            y_all = torch.cat([ytr, yva])
            self._fit(mod, p_all, y_all, suf, self.final_steps)
        return best, tried

    def _add_module(self, mod):
        for p in mod.parameters():
            p.requires_grad_(False)
        mod.eval()
        self.mods.append(mod)
        return len(self.mods) - 1

    # ------------------------------------------------------------------------------------------------ macros
    def _mine_macros(self):
        if not self.use_macros:
            return
        cnt = Counter()
        for prog in self.progs.values():
            subs = {tuple(prog[i:i + 2]) for i in range(len(prog) - 1)}
            cnt.update(subs)
        for sub, c in cnt.items():
            if c >= self.macro_min and sub not in self.macros:
                self.macros.append(sub)
                self.events.append(("macro", sub, c))

    # ------------------------------------------------------------------------------------------------ protocol
    def _try(self, ctx, X, Y, allow_grow=True):
        prog, sc, ll = self._explain(X, Y)
        if prog is not None and sc >= self.tau_explain:
            self.progs[ctx] = prog
            self.events.append(("explain", ctx, prog, round(sc, 3)))
            return True
        if not allow_grow:
            self.partial[ctx] = prog
            return False
        best, nh = self._grow(X, Y)
        if best is not None and best[0] >= self.tau_grow:
            va_sc, pre, suf, mod = best
            k = self._add_module(mod)
            self.progs[ctx] = tuple(pre) + (k,) + tuple(suf)
            self.events.append(("grow", ctx, self.progs[ctx], round(va_sc, 3), nh))
            return True
        self.partial[ctx] = prog
        self.events.append(("fail", ctx, prog, round(sc, 3), None if best is None else round(best[0], 3)))
        if not self.defer and best is not None:      # ablation: accept the best (possibly wrong) growth anyway
            va_sc, pre, suf, mod = best
            k = self._add_module(mod)
            self.progs[ctx] = tuple(pre) + (k,) + tuple(suf)
            self.events.append(("grow-forced", ctx, self.progs[ctx], round(va_sc, 3)))
            return True
        return False

    def _retry_pending(self):
        changed = True
        while changed and self.pending:
            changed = False
            for ctx in list(self.pending):
                X, Y = self.pending[ctx]
                if self._try(ctx, X, Y):
                    del self.pending[ctx]
                    self.partial.pop(ctx, None)
                    changed = True

    def learn(self, ctx, x, y):
        x, y = np.asarray(x), np.asarray(y)
        if ctx in self.progs:                         # recurrence: verify the stored program
            with torch.no_grad():
                sc = nacc_t(self._run_prog(self.progs[ctx], x), torch.from_numpy(y), self.V)
            if sc >= self.tau_explain:
                self.events.append(("recur-ok", ctx, self.progs[ctx], round(sc, 3)))
                return
            del self.progs[ctx]
        if ctx in self.pending:
            X0, Y0 = self.pending.pop(ctx)
            x, y = np.concatenate([X0, x]), np.concatenate([Y0, y])
        n0 = len(self.mods)
        if self._try(ctx, x, y):
            self.partial.pop(ctx, None)
        elif self.defer:
            self.pending[ctx] = (x, y)
            self._enforce_memory()
        # defer=False (ablation): the task keeps its best partial program; its data is not kept and never retried
        if len(self.mods) > n0:
            self._retry_pending()
        self._mine_macros()

    def _enforce_memory(self):
        while sum(len(v[0]) for v in self.pending.values()) > self.mem_cap:
            oldest = next(iter(self.pending))
            self.events.append(("drop-pending", oldest))
            del self.pending[oldest]

    def adapt(self, ctx, x, y):
        """few-shot: program selection only (no growth: k shots cannot pay for a module's description length)."""
        prog, sc, _ = self._explain(np.asarray(x), np.asarray(y))
        if prog is not None:
            self.progs[ctx] = prog

    @torch.no_grad()
    def _run_prog(self, prog, x):
        p = onehot(np.asarray(x), self.V)
        logits = None
        for k in prog:
            logits = self.mods[k](p)
            p = F.softmax(logits, 1)
        return logits

    @torch.no_grad()
    def predict(self, ctx, x):
        prog = self.progs.get(ctx) or self.partial.get(ctx)
        if not prog:
            return np.zeros(np.asarray(x).shape, np.int64)
        return self._run_prog(prog, x).argmax(1).numpy()

    def program(self, ctx):
        return self.progs.get(ctx)

    def stats(self):
        per = sum(p.numel() for p in Mod(self.V, self.hidden, self.radius).parameters())
        return {"total_params": per * len(self.mods), "active_params_per_depth": per, "n_modules": len(self.mods),
                "n_macros": len(self.macros), "pending": len(self.pending),
                "stored_sequences": int(sum(len(v[0]) for v in self.pending.values())),
                "programs_scored": self.n_scored}

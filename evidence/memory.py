"""Self-supervised consolidation of unlabeled repeated two-input functions.

The observation model assumes independent perturbations, sign and input-order
ambiguity, a common grid and recurrent structure. It knows neither the number
of recurring functions nor which tables are related. This is a supplied
clustering algorithm, not a learned discovery of the alignment group.
"""
import torch


def _unit(x):
    g = torch.linspace(-4, 4, x.size(-1), device=x.device)
    w = (-0.5 * g.square()).softmax(0)
    w = w[:, None] * w[None]
    x = x - (x * w).sum((-2, -1), keepdim=True)
    return x / (x.square() * w).sum((-2, -1), keepdim=True).clamp_min(1e-14).sqrt()


def _key(x):
    # Compare the whole function, including away from the dense central region.
    y = x[:, ::4, ::4].flatten(1)
    return torch.nn.functional.normalize(y - y.mean(1, keepdim=True), dim=1)


def _match(x, p):
    sim = _key(x) @ torch.cat((_key(p), _key(p.mT)), 0).T
    score, i = sim.abs().max(1)
    sign = sim.gather(1, i[:, None]).sign().view(-1, 1, 1)
    return score, i % len(p), i >= len(p), sign


def _align(x, flip, sign):
    return torch.where(flip[:, None, None], x.mT, x) * sign


class Memory:
    """Fit once on a history of independent banks, then read without writes."""

    @torch.no_grad()
    def fit(self, tables):
        x = tables.flatten(0, 1)
        self.prototypes = x[:0].clone()
        if len(tables) < 3:
            return self
        # Find dense modes. Count distinct source banks, not table copies.
        a = x[::max(1, (len(x) + 511) // 512)]
        k = _key(x)
        sim = torch.maximum((k @ _key(a).T).abs(), (k @ _key(a.mT).T).abs())
        support = (sim > .78).view(*tables.shape[:2], -1).any(1).sum(0)
        minimum = max(3, len(tables) // 12)
        remaining = support >= minimum
        seeds = []
        while remaining.any():
            j = int((support * remaining).argmax())
            seeds.append(j)
            remaining &= _match(a, a[j:j+1])[0] < .69
            remaining[j] = False
        if not seeds:
            return self
        p = a[seeds]
        for _ in range(4):
            score, label, flip, sign = _match(x, p)
            aligned = _align(x, flip, sign)
            weights = ((score - .64) / .26).clamp(0, 1).square()
            share = x.new_zeros((len(x), len(p)))
            share.scatter_(1, label[:, None], weights[:, None])
            p = _unit((share.T @ aligned.flatten(1)).reshape_as(p))
        self.prototypes = p
        return self

    @torch.no_grad()
    def apply(self, tables, strength=1.):
        if not len(self.prototypes) or strength == 0:
            return tables.clone()
        x = tables.flatten(0, 1)
        score, j, flip, sign = _match(x, self.prototypes)
        target = _align(self.prototypes[j], flip, sign)
        alpha = strength * ((score - .66) / .18).clamp(0, 1)[:, None, None]
        revised = _unit(torch.lerp(x, target, alpha))
        return torch.where(alpha == 0, x, revised).view_as(tables)


class WhitenedMemory(Memory):
    """Also discount directions that vary frequently in unmatched tables.

    This estimates the perturbation geometry from historical banks. No
    generator outputs, labels, test-bank statistics or operation IDs are used.
    A low match need not be noise, so retain a raw similarity term as well.
    """

    @staticmethod
    def _center(x):
        z = x[:, ::4, ::4].flatten(1)
        return z - z.mean(1, keepdim=True)

    def _metric_match(self, x, p):
        def key(v):
            y = self._center(v) @ self.whitener
            return torch.nn.functional.normalize(y, dim=1)

        pp = torch.cat([p, p.mT])
        sim = .65 * (key(x) @ key(pp).T) + .35 * (_key(x) @ _key(pp).T)
        score, i = sim.abs().max(1)
        sign = sim.gather(1, i[:, None]).sign().view(-1, 1, 1)
        return score, i % len(p), i >= len(p), sign

    @torch.no_grad()
    def fit(self, tables):
        super().fit(tables)
        self.whitener = None
        p = self.prototypes
        if len(tables) < 8 or not len(p):
            return self
        x = tables.flatten(0, 1)
        residual = x[_match(x, p)[0] < .63]
        if len(residual) < 36:
            return self
        a = self._center(torch.cat([residual, residual.mT]))
        values, axes = torch.linalg.eigh(a.T @ a / len(a))
        self.whitener = axes * (values.clamp_min(0.) + .001).rsqrt()
        for _ in range(3):
            score, j, flip, sign = self._metric_match(x, p)
            aligned = _align(x, flip, sign)
            weights = ((score - .44) / .32).clamp(0, 1)
            share = x.new_zeros((len(x), len(p)))
            share.scatter_(1, j[:, None], weights[:, None])
            fresh = _unit((share.T @ aligned.flatten(1)).reshape_as(p))
            p = torch.where((share.sum(0) >= 3)[:, None, None], fresh, p)
        self.prototypes = p
        return self

    @torch.no_grad()
    def apply(self, tables, strength=1.):
        if self.whitener is None or strength == 0:
            return super().apply(tables, strength)
        x = tables.flatten(0, 1)
        score, j, flip, sign = self._metric_match(x, self.prototypes)
        target = _align(self.prototypes[j], flip, sign)
        alpha = strength * ((score - .46) / .23).clamp(0, 1)[:, None, None]
        revised = _unit(torch.lerp(x, target, alpha))
        return torch.where(alpha == 0, x, revised).view_as(tables)


class AdaptiveMemory(WhitenedMemory):
    """Consolidate weakly matched functions within each current bank as well.

    Infers candidate repeated views by mutual nearest neighbors across
    different table entries, with no pairing IDs. Assumes that some unseen
    functions may have multiple perturbed views in a bank. Fit on zero banks
    for a fixed, cosine-only peer baseline. No writes during application.
    """

    @torch.no_grad()
    def apply(self, tables, strength=1.):
        if strength == 0 or tables.size(1) < 2:
            return super().apply(tables, strength)
        out = super().apply(tables, strength)
        n, m = tables.shape[:2]
        x = tables.flatten(0, 1)

        def keys(v):
            z = _key(v)
            if self.whitener is not None:
                w = torch.nn.functional.normalize(self._center(v) @ self.whitener, dim=1)
                z = torch.cat((.8 * w, .6 * z), 1)
            return z.reshape(n, m, -1)

        z = keys(x)
        scores = z @ torch.cat((z, keys(x.mT)), 1).transpose(1, 2)
        same = torch.eye(m, device=x.device, dtype=torch.bool).repeat(1, 2)
        scores.masked_fill_(same[None], 0.)
        confidence, i = scores.abs().max(-1)
        sign = scores.gather(2, i[..., None]).sign()[..., None]
        j = i % m
        mutual = j.gather(1, j) == torch.arange(m, device=x.device)[None]
        eligible = mutual & ((out == tables).flatten(2).all(2))
        amount = eligible * ((confidence - .43) / .29).clamp(0, 1)
        peer = tables[torch.arange(n, device=x.device)[:, None], j]
        aligned = torch.where((i >= m)[:, :, None, None], peer.mT, peer) * sign
        alpha = .85 * strength * amount[:, :, None, None]
        return torch.where(alpha > 0, _unit(out + alpha * aligned), out)

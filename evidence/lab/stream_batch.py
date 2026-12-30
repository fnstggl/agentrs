"""Independent cold reconstruction from a complete batch of observed traces.

Each explicit state is a set of prefixes. Unbound outgoing edges form the
blue fringe. Joining a fringe class to an existing state propagates all
consequent identifications, including through cycles. Search also tries a
fresh state, even when a merge is possible. No access to target grammar.
"""
from collections import Counter, defaultdict
from time import process_time_ns

LIMIT = 2400
SYMS = range(4)


def _trie(records, graph):
    tags = {}
    for w, y in records:
        w = tuple(w)
        if len(w) + 1 != len(y) or any(a not in SYMS for a in w):
            raise ValueError("invalid word")
        for i, v in enumerate(y):
            if v not in SYMS or tags.setdefault(w[:i], v) != v:
                raise ValueError("contradictory trace")
    if not tags:
        raise ValueError("empty records")
    keys = sorted(tags, key=lambda p: (len(p), p))
    ids = {w: i for i, w in enumerate(keys)}
    src = [0]
    labels = [tags[w] for w in keys]
    children = [[] for _ in keys]
    suffix = defaultdict(lambda: [0]*4)
    for i, w in enumerate(keys):
        if w:
            p = ids[w[:-1]]
            children[p].append((w[-1], i))
            src.append(graph[src[p]][w[-1]])
        for j in range(len(w)+1):
            suffix[w[j:]][labels[i]] |= 1 << ids[w[:j]]
    # Two prefixes with a common observed suffix and different outcomes
    # at its end can never have the same latent state.
    bad = [0]*len(keys)
    for row in suffix.values():
        all_nodes = row[0] | row[1] | row[2] | row[3]
        for group in row:
            rest, incompatible = group, all_nodes ^ group
            while rest:
                bit = rest & -rest
                bad[bit.bit_length()-1] |= incompatible
                rest ^= bit
    return labels, children, src, bad


def _members(bits):
    while bits:
        bit = bits & -bits
        yield bit.bit_length()-1
        bits ^= bit


def _complete(table, clusters, labels, source, base):
    """Prefer short machines, ties favor reusing source and simple transitions.

    Estimate source correspondence only from recorded prefixes. Fit missing
    cells from source analogues, persistence, and observed destination counts.
    No output weights are transferred to the final program.
    """
    n = len(clusters)
    ref = base['graph']
    hist = [Counter(source[j] for j in _members(mask)) for mask in clusters]
    y = [labels[(m & -m).bit_length()-1] for m in clusters]
    def match(i, q):
        return hist[i][q] + 2*(base['labels'][q] == y[i]) + 4*(i == q == 0)
    old = [max(range(len(ref)), key=lambda q: match(i, q)) for i in range(n)]
    new = [max(range(n), key=lambda i: match(i, q)) for q in range(len(ref))]
    graph = [list(table[i:i+4]) for i in range(0, 4*n, 4)]
    cost = 0
    for a in SYMS:
        known = Counter(row[a] for row in graph if row[a] >= 0)
        self_edges = sum(row[a] == i for i, row in enumerate(graph))
        for i, row in enumerate(graph):
            prior = new[ref[old[i]][a]]
            if row[a] < 0:
                row[a] = max(range(n), key=lambda z:
                             3*(prior == z) + known[z] + self_edges*(z == i))
            else:
                cost += int(prior != row[a])
        cost += min(sum(known.values()) - self_edges,
                    sum(known.values()) - max(known.values(), default=0))
    # Favor a simpler transition partition at equal state count.
    return (n, cost, sum(len(h)-1 for h in hist)), graph


def solve(base, records, seed):
    """Return graph and operation counters. Seed is unused. Starts cold."""
    start = process_time_ns()
    records = list(records)
    labels, children, src, bad = _trie(records, base['graph'])
    bill = dict(nodes=len(labels), attempted=0, rejected=0, pruned=0,
                deferred=0, trie_fallback=0, records=len(records), commands=sum(len(w) for w,_ in records),
                propagated=0, checks=0, solutions=0, truncated=0)
    def done(g):
        bill['states'] = len(g)
        bill['cpu_ns'] = process_time_ns() - start
        return g, bill

    same = {}
    if all(same.setdefault(q, y) == y for q, y in zip(src, labels)):
        bill['solutions'] = 1
        return done([list(r) for r in base['graph']])

    # A pending edge owns a set of trie nodes. Assigning it transfers
    # every member to its destination and advances the boundary.
    # The uncompressed prefix tree is always a consistent upper bound.
    best, winner = (len(labels)+1,), [[0]*4 for _ in labels]
    for q, succ in enumerate(children):
        for a, child in succ:
            winner[q][a] = child
    nonleaf = sum(1 << i for i,row in enumerate(children) if row)
    def visit(table, clusters, forbidden, fringe, slack):
        nonlocal best, winner
        n = len(clusters)
        if not fringe:
            bill['solutions'] += 1
            score, g = _complete(table, clusters, labels, src, base)
            if score < best:
                best, winner = score, g
            return

        # Process nonterminal evidence first and prefer forced promotions.
        # Equal ties prefer the richest shared evidence.
        choice = None
        bill['checks'] += len(fringe)*n
        for edge, members in fringe.items():
            targets = [j for j in range(n) if not (forbidden[j] & members)]
            key = (not (members & nonleaf), len(targets), -members.bit_count(), edge)
            if choice is None or key < choice[0]:
                choice = key, edge, members, targets
        _, edge, members, targets = choice
        terminal = not (members & nonleaf)
        if len(targets) > 1:
            # Rank overlap with the source trajectory and with known tails.
            # Terminal-only merges entail no new transitions, so decide
            # those greedily rather than enumerate equivalent leaf choices.
            ref = src[(members & -members).bit_length()-1]
            def affinity(j):
                q = src[(clusters[j] & -clusters[j]).bit_length()-1]
                return (4*(ref == q) + 2*(j == edge // 4) +
                        sum(table[i] == j for i in range(edge % 4, len(table), 4)),
                        clusters[j].bit_count())
            targets.sort(key=affinity, reverse=True)
            if terminal:
                bill['pruned'] += len(targets)-1
                targets = targets[:1]
        if n < best[0] and (not terminal or not targets):
            targets.append(n)
        if not targets:
            bill['pruned'] += 1
            return
        alternative = 0
        for rank, t in enumerate(targets):
            if alternative and not slack:
                bill['deferred'] += len(targets)-rank
                break
            if bill['attempted'] >= LIMIT:
                bill['truncated'] = 1
                return
            if t == n and n >= best[0]:
                bill['pruned'] += 1
                continue
            bill['attempted'] += 1
            links, states, conflicts, pending = table[:], clusters[:], forbidden[:], fringe.copy()
            if t == n:
                links.extend([-1]*4)
                states.append(0)
                conflicts.append(0)
            links[edge] = t
            del pending[edge]
            stack = [(t, j) for j in _members(members)]
            while stack:
                q, node = stack.pop()
                bill['propagated'] += 1
                bit = 1 << node
                if conflicts[q] & bit:
                    bill['rejected'] += 1
                    break
                states[q] |= bit
                conflicts[q] |= bad[node]
                for a, child in children[node]:
                    e = 4*q+a
                    if links[e] < 0:
                        pending[e] = pending.get(e, 0) | (1 << child)
                    else:
                        stack.append((links[e], child))
            else:
                visit(links, states, conflicts, pending, slack-alternative)
                alternative = 1

    # Limited-discrepancy search exposes early alternatives before a large
    # subtree of interchangeable decisions can consume the entire budget.
    for slack in range(1, len(labels)+1):
        deferred = bill['deferred']
        visit([-1]*4, [1], [bad[0]], {a: 1 << j for a,j in children[0]}, slack)
        if bill['truncated'] or deferred == bill['deferred']:
            break
    bill['trie_fallback'] = int(not bill['solutions'])
    return done(winner)

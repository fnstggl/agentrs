"""Retrospective higher-budget checks, kept separate from every archived score."""
from collections import Counter
import json
from pathlib import Path
import sys

from grade import read
from material import count_paths, engine, independently, key, recommend, require, scores, sha


def check_limited(root, limit=100_000_000):
    seen, additional = {}, []
    count = Counter()
    with engine() as solver:
        for h in range(8):
            for r in read(root, h):
                for b, path in r['paths'].items():
                    for cap, fit in path['exact']['fits'].items():
                        rows = [[w, 64-y if r['head'] else y] for w, y in path['paid'][:int(cap)]]
                        stats = fit['stats']
                        for mode, branch in enumerate(stats['modes']):
                            if branch['complete']:
                                continue
                            name = sha(rows), mode
                            count['limited'] += 1
                            if name not in seen:
                                seen[name] = independently(solver, rows, mode, limit)
                                count['visits'] += seen[name][1]
                            materials, visits = seen[name]
                            if materials is None:
                                count['unresolved'] += 1
                                continue
                            bank = sorted((mode, g) for g in materials)
                            existing = {key(w) for w in stats['witnesses'] if w[2] == mode}
                            require(existing <= set(bank), 'previous witness lost')
                            require(key(r['ref'])[0] != mode or key(r['ref']) in bank, 'truth lost')
                            weights, graphs = [], []
                            for _, mask in bank:
                                weight, paths = count_paths(mask)
                                g = [*paths, mode]
                                q, y = zip(*rows)
                                require(scores(g, q).tolist() == list(y), 'new witness failed')
                                weights.append(weight)
                                graphs.append(g)
                            best, quality = recommend(bank, weights)
                            item = dict(group=h, kind=r['kind'], buyer=b, cap=int(cap), mode=mode,
                                        visits=visits, prior_count=len(existing), count=len(bank),
                                        bank=sha(graphs), weights=sha(weights))
                            if len(existing) < len(graphs):
                                item.update(extended=graphs, masses=weights, index=best, within_mode=quality)
                            additional.append(item)
    count.update(distinct=len(seen), completed=len(additional))
    return dict(work=dict(count), trial_limit=limit, support_limit=49, recovered=additional)


if __name__ == '__main__':
    root = Path(sys.argv[1] if len(sys.argv)>1 else 'strata')
    print(json.dumps(check_limited(root), sort_keys=True, indent=2))

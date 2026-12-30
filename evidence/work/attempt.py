"""Immutable action and result links for local D09 units. Run from evidence/."""
import json
import subprocess
from pathlib import Path
from .route import HERE, PIN, atomic, base, canonical, digest, require

LOG = HERE/'attempts.jsonl'


def chain():
    rows = []
    parent = digest(canonical(base()[-1]))
    for line in LOG.read_bytes().splitlines() if LOG.exists() else []:
        row = json.loads(line)
        require(row['parent'] == parent and row['ticket'] == 'D09', 'broken chain')
        require(row['attempt'] not in {r['attempt'] for r in rows}, 'repeated attempt')
        for file, h in row['files'].items():
            require(digest(Path(file).read_bytes()) == h, 'stale file ' + file)
        parent = digest(canonical(row))
        rows.append(row)
    return rows, parent


def record(name, plan, split, raw, verify, command, claim, signature, bill,
           verdict, result, follow, *, status='pass', gate_receipt=None):
    rows, parent = chain()
    require(name not in {r['attempt'] for r in rows}, 'already closed')
    sha = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
    rec = dict(ticket='D09', attempt=name, parent=parent, source=sha,
               plan=plan, split=split, raw=raw, verification=verify, command=command,
               claim=claim, expected_failure=signature, cost=bill, status=status,
               verdict=verdict, interpretation=result, next=follow, lock=digest(canonical(PIN)),
               files={str(p): digest(Path(p).read_bytes()) for p in (plan, split, raw, verify)})
    if gate_receipt is not None:
        rec['gate_receipt'] = gate_receipt
    atomic(LOG, (LOG.read_bytes() if LOG.exists() else b'') + canonical(rec) + b'\n')
    chain()


if __name__ == '__main__':
    print([r['attempt'] for r in chain()[0]])

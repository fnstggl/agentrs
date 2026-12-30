"""D09-only projection of immutable development receipts. No execution or approval."""
import hashlib
import json
import os
import tempfile
from pathlib import Path

from roadmap import BOOK, CARDS, next_card

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
rules = ['chronological', 'pooled', 'frozen', 'random', 'no-growth', 'cut', 'restore',
         'keep', 'relabel', '16', '32']
PIN = {'development.jsonl': '67b43688dd7d18576bfb7b64fd5be143b8d6f23ed84905ebd33918b32fde025b',
       'roadmap.json': '46a1093545d3aaf295543c49e936c4851c20da3c6e3694d81012335caa1b7a49',
       'INVENTION.md': 'c0408e16f280b88cd1827fa23f6aff33a6f23d5e6b89c2b77259e5c51880dd44',
       'structural_plan.md': '25a67e9fac5991512304a5fc9dcae752c97901262f9e1020dddf897d51230102',
       'workflow_plan.md': '63167a07445b554a36452600c7befa2661d7c51070e8de7710e5e04c20697998'}
# No signed-off successors. Only independently adjudicated, exact receipt
# digests can ever be installed by a reviewer. Never read trust from the run.
REVIEWS = {}


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def require(ok, why):
    if not ok:
        raise ValueError(why)


def atomic(p, data):
    with tempfile.NamedTemporaryFile(dir=p.parent, delete=False) as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, p)


def commit_once(p, data):
    if p.exists():
        require(p.read_bytes() == data, 'different data for existing unit')
        return False
    atomic(p, data)
    return True


def base():
    for p, h in PIN.items():
        require(digest((ROOT/p).read_bytes()) == h, p + ' lock')
    rows = [json.loads(s) for s in (ROOT/'development.jsonl').read_text().splitlines()]
    require([r['id'] for r in rows] == list(CARDS)[:42] and len(BOOK['tickets']) == 72, 'ledger')
    return rows


def unit(name, verdict, raw='regression.json', review='test_regression.py'):
    for rel in (raw, review):
        require(Path(rel).name == rel and (HERE/rel).resolve().parent == HERE, 'foreign path')
    require(raw != review, 'self review')
    return dict(id='D09', name=name, verdict=verdict, status='pass', lock=digest(canonical(PIN)),
                controls=rules, parent=digest(canonical(base()[-1])), raw=raw,
                raw_sha=digest((HERE/raw).read_bytes()), review=review,
                review_sha=digest((HERE/review).read_bytes()))


def authorized(trust, row):
    key = digest(canonical(row))
    if key not in trust:
        return False
    review = trust[key]
    require(isinstance(review, dict) and set(review) == {'decision', 'reader', 'tests', 'evidence'}
            and review['decision'] == 'independently accepted' and review['tests'] == 'passed'
            and review['evidence'] == key and isinstance(review['reader'], str)
            and len(review['reader']) == 64 and review['reader'] != key, 'invalid approval')
    return True


def project(history, trust=None):
    trust = REVIEWS if trust is None else trust
    rows = base()
    root = rows[-1]
    seen = set()
    route = 'research D09'
    for receipt in history:
        name = receipt['name']
        require(name and name not in seen and route != 'execute E01', 'duplicate or stale attempt')
        seen.add(name)
        verdict = receipt['verdict']
        require(verdict in ('pass', 'fail', 'inconclusive'), 'verdict')
        require(receipt == unit(name, verdict, receipt['raw'], receipt['review']), 'altered receipt')
        route = {'fail': 'research D09', 'inconclusive': 'power D09', 'pass': 'verify D09'}[verdict]
        if verdict == 'pass' and authorized(trust, receipt):
            if not authorized(trust, rows[32]):
                route = 'verify C14'
            else:
                rows[-1] = dict(root, verdict='pass', historical=digest(canonical(root)),
                                evidence=receipt['raw'], successor=receipt)
                route = 'execute E01'
    return rows, route


if __name__ == '__main__':
    from work.attempt import chain
    records, _ = chain()
    rows, action = project([r['gate_receipt'] for r in records if 'gate_receipt' in r])
    p = HERE/'ACTIVE.jsonl'
    atomic(p, b''.join(canonical(row)+b'\n' for row in rows))
    print(action, next_card(p), sep='\n')

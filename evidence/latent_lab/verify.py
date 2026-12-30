"""Independent implementation check, from evidence run python3 -I latent_lab/verify.py."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent


def read(name):
    return list(map(json.loads, (HERE / (name + '.jsonl')).read_text().splitlines()))


def deploy():
    # No learner, hypothesis state or query labels enter the fresh process.
    sys.path.insert(0, str(HERE.parent / 'lab'))
    from graph import Program
    raw, rows, queries = json.load(sys.stdin)
    graph = Program.load(raw)
    counts = [[0, 0], [0, 0]]
    for w, y in rows:
        for bit, target in zip(graph.run(list(map(int, w))), y, strict=True):
            counts[bit][int(target)] += 1
    head = [int(a < b) for a, b in counts]
    outputs = [''.join(str(head[x]) for x in graph.run(list(map(int, w)))) for w in queries]
    print(json.dumps([head, outputs]))


def validate(ok):
    if not ok:
        raise ValueError('deployment mismatch')


def run():
    answers = {(b, k): held for k in range(4) for b, k, held in read(f'held{k}')}
    validate(len(answers) == 32)
    snapshots = {k: read(f'grades{k}') for k in range(4)}
    for b in range(201, 209):
        for part in 'ab':
            for r in read(f'block{b}{part}'):
                k = r['k']
                g = snapshots[k][b-201]
                validate((g['block'], g['k']) == (b, k))
                data = r['initial'] + [[event['w'], y] for event, y in r['arms']['live']['log']] + r['late']
                targets = answers.pop((b, k))
                validate(len(data) == 32 and len(targets) == 128)
                validate(len(set(w for w, _ in data + targets)) == 160)
                raw = g['raw']
                for n in (16, 32):
                    payload = [raw, data[:n], [w for w, _ in targets]]
                    proc = subprocess.run([sys.executable, '-I', '-B', __file__, '--deploy'],
                                          input=json.dumps(payload), capture_output=True, text=True, check=True)
                    head, predicted = json.loads(proc.stdout)
                    pairs = list(zip(predicted, (y for w, y in targets), strict=True))
                    whole = sum(a == y for a, y in pairs)
                    bits = sum(p == q for a, y in pairs for p, q in zip(a, y, strict=True))
                    final = sum(a[-1] == y[-1] for a, y in pairs)
                    old = g['grades'][str(n)]['live']
                    validate((whole, bits, final, head) == tuple(old[z] for z in ('whole','bits','final','head')))
                    print(json.dumps([b,k,n,hashlib.sha256(raw.encode()).hexdigest(),head,whole,bits,final]))
    validate(not answers)


if __name__ == '__main__':
    deploy() if sys.argv[1:] == ['--deploy'] else run()

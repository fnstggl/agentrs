"""Graph extraction and integer-mass controls on independent inputs and planted permutations."""
import json
from pathlib import Path
from random import Random
import unittest
import numpy as np

from lab.exchange import compile_edit
from reconcile.review.population import success
if __package__:
    from . import paired_exact as pe
else:
    import paired_exact as pe


class PairedExactTests(unittest.TestCase):
    def test_threshold_from_steps(self):
        draw = Random(9341051)
        words = [[draw.randrange(4) for _ in range(9)]+[draw.randrange(64) for _ in range(9)]
                 for _ in range(32)]
        raw = np.array(words).T
        fields = dict(H=raw[:9], X=raw[9:] % 4, Y=raw[9:]//4 % 4, B=raw[9:]//16)
        def substitute(node):
            if type(node) is int:
                return node
            op, arg, *children = node
            if op in fields:
                return 'v', op, arg
            return op, arg, *(substitute(v) for v in children)
        for k in ('direct', 'range', 'peak'):
            world, _ = pe.truth(19, k)
            edits = [[0, 1], [15, 16], [26, 27], [35, 32]]
            if k != 'direct':
                edits[1][0] += 36
                edits[2][0] += 72
            for choices in ([], edits):
                vm = compile_edit(world, choices)
                pred = pe.score(substitute(pe.expression(vm)), fields)
                self.assertEqual(pred.tolist(), [vm.run(word)[-1] for word in words])

    def test_conditioned_mass(self):
        for law in ('direct', 'range', 'peak'):
            world, _ = pe.truth(23, law)
            pivot = json.loads(json.dumps(world))
            pivot[1][0], pivot[1][1] = pivot[1][1], pivot[1][0]
            for spec, a, b in ((world, (), ()), (pivot, (1, 0), (0, 1))):
                exact, size = pe.measure(compile_edit(spec, []).dump(), world)
                self.assertEqual(size, max(1, len(a)))
                self.assertEqual(exact, success(law, a, b))

    def test_join_and_cap(self):
        world = ['direct', list(range(9)), []]
        pivot = ['direct', [1, 0, 2, 3, 4, 5, 6, 7, 8], []]
        exact, size = pe.measure(compile_edit(pivot, [[1, 32]]).dump(), world)
        self.assertEqual(size, 3)
        self.assertEqual(exact, success('direct', (2, 0, 1), (0, 1, 2)))
        pivot[1][:5] = [1, 2, 3, 4, 0]
        self.assertEqual(pe.measure(compile_edit(pivot, []).dump(), world), (None, 5))

    def test_commitment(self):
        path = Path('reconcile/.cache/edits/1-peak.json')
        record = json.loads(path.read_bytes())[0]['16']
        world, _ = pe.truth(1, 'peak')
        pe.deployment(record, 'live', world)
        record['arms']['live']['raw'] = '0'*64
        with self.assertRaises(ValueError):
            pe.deployment(record, 'live', world)

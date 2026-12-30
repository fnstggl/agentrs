import unittest
import numpy as np
import json
from pathlib import Path
from lab.contour_memory import admit,retain,OperationMemory
from lab.contour_check import rows
from lab.contour_host import history
from lab.fold import compile_graph
from lab.contour_trial import deploy

class TestMemory(unittest.TestCase):
    def test_no_consensus(self):
        u,v=np.indices((11,11))
        A=np.stack([np.maximum(u,v),np.minimum(u,v)])
        self.assertIsNone(admit([((0,1,2),False),((1,1,2),False)],A,[],[])[0])
        self.assertIsNone(admit([],A,[],[])[0])
        same=admit([((0,1,2),False),((0,7,9),False)],A,[],[])[0]
        self.assertIs(retain(A,same),A)

    def test_prior_failures_no_extra_labels(self):
        # Replay each paid log. Never fetch results from a downstream task.
        for s in (97829,97843):
            r=json.loads(Path('contours/main',f'{s}.json').read_text())
            cal,job=history(s)
            A=[[[cal(i,j,k) for k in range(11)] for j in range(11)] for i in range(3)]
            mem=OperationMemory(A)
            for i,k in enumerate(('keep','second')):
                p=r['practice'][i]
                X=rows(job(i,k)[0],[q[0] for q in p['events']])
                if i:
                    self.assertFalse(mem.update(X[:8],p['Y'][:8]))
                self.assertTrue(mem.update(X[:16],p['Y'][:16]))
            T,terms=mem.editor()
            self.assertEqual(len(terms),18)
            # Behavior-level probe of admitted operation after serialization.
            q=compile_graph((1,0,1),T)
            values=deploy([q],[[a,b] for a in range(11) for b in range(11)])[0]
            self.assertEqual(values,[b if T[0,a,b]==a else a for a in range(11) for b in range(11)])

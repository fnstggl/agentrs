"""Checks for the update, altered dynamics and reservation measurements."""
import unittest
from copy import deepcopy

if __package__:
    from . import repair_audit as audit
else:
    import repair_audit as audit


class TestRepair(unittest.TestCase):
    def test_ties(self):
        event=dict(candidate='later',earlier='old',proposed=2,incumbent=2,
                   replaced=False,choice='old',loss=2)
        self.assertEqual(audit.selection(event,'old',2,2),'old')
        event.update(replaced=True,choice='later')
        self.assertRaises(ValueError,audit.selection,event,'old',2,2)
        event.update(proposed=1,loss=1)
        self.assertEqual(audit.selection(event,'old',2,1),'later')
        self.assertRaises(ValueError,audit.selection,event,'old',2,0)

    def test_calibration(self):
        self.assertEqual(audit.fresh([0,0,1,1],[1,0,1,0]),[0,1])
        self.assertEqual(audit.fresh([0],[1]),[1,1])
        self.assertEqual(audit.fresh([1],[0]),[0,0])
        self.assertEqual(audit.fresh([0,0,1,1],[1,1,0,0]),[1,0])

    def test_interventions(self):
        edges=[(1,2),(0,1),(0,2)]
        jobs=edges+[w for w in audit.h.PAIRS if w not in edges][:21]
        graph=audit.h.model('reserve',jobs)
        for mode in ('intact','sham'):
            self.assertEqual(list(audit.altered([[1,2,3]],graph,mode)),[1,1,0])
        self.assertEqual(list(audit.altered([[1,2,3]],graph,'propagate')),[1,1,1])
        room=audit.h.model('fill',jobs)
        self.assertEqual(list(audit.altered([[1,1,1]],room,'intact')),[1,1,0])
        self.assertEqual(list(audit.altered([[1,1,1]],room,'spare')),[1,1,1])
        self.assertEqual(audit.chosen_edit('reserve','spare'),'intact')
        self.assertEqual(audit.chosen_edit('single','merge'),'intact')

    def test_evidence(self):
        root=audit.Path('reserve')
        key=(388707,'Reserve')
        x=audit.rec.read(root,'tapes-late')[key]
        ctrl=audit.rec.read(root,'twins-late')[key]
        u=audit.forks(x,ctrl,{})
        self.assertEqual(u['actual'][1][:31],u['paired'][1][:31])
        self.assertNotEqual(u['actual'][1][-1],u['paired'][1][-1])
        m=deepcopy(ctrl)
        m['bill']['neutral']['actions']-=1
        self.assertRaises(ValueError,audit.forks,x,m,{})
        m=deepcopy(ctrl)
        m['twin'][-1][0]^=1
        self.assertRaises(ValueError,audit.forks,x,m,{})


if __name__=='__main__':
    unittest.main()

"""Synthetic challenges for nested receiver choices and packed outcomes."""
from copy import deepcopy
import unittest
if __package__:
    from . import cold_check as audit
else:
    import cold_check as audit


A=[[2,1,3,1],[4,1,5,1],[6,1,7,1]]
D=[[2,1,3,0],[4,1,5,1],[6,1,7,1]]
L=['latch',A,D]
R=['recheck',A,D]


class TestGrades(unittest.TestCase):
    def test_storage_order(self):
        # New approval before an old approval with a lower score.
        rows=[[0,L],[5,['latch',D,A]],[1,R]]
        self.assertEqual(audit.membership(rows,L),dict(exact=[1],short=[1,3],full=[1]))
        self.assertEqual(audit.membership(rows,R),dict(exact=[3],short=[1,3],full=[3]))
        with self.assertRaises(ValueError):
            audit.membership(rows+[[2,R]],L)

    def test_tie_and_endianness(self):
        raw=(1<<8)-1 | (((1<<16)-1)<<16)
        goal_bits=sum(1<<j for j in (0,64,129,255))
        raw|=goal_bits<<32
        focus=sum(1<<j for j in (0,1,63,64))
        first=audit.grade(raw,16,0,0,focus,'a',1)
        later=audit.grade(raw,32,0,0,focus,'a',1)
        self.assertEqual((first['paid'],first['sign'],first['hits']),([8,8],0,252))
        self.assertEqual((later['paid'],later['sign'],later['hits']),([24,8],1,4))
        self.assertEqual((first['focus'],first['parts']),(2,[63]*4))
        self.assertEqual((later['focus'],later['parts']),(2,[1]*4))
        self.assertEqual(audit.bits(first['answers']),goal_bits)
        self.assertEqual(audit.bits(later['answers']),audit.ALL^goal_bits)

    def test_hidden_sign_effect(self):
        # Reversing a fully changed raw output hides the difference.
        before=audit.grade(audit.ALL<<32,16,0,audit.ALL,0,'b',1)
        cut=audit.grade((1<<16)-1,16,0,audit.ALL,0,'c',2)
        audit.compare_edit(before,cut,audit.ALL,80,'cut')
        self.assertEqual((cut['sign'],cut['lost'],cut['gained']),(1,0,0))
        with self.assertRaises(ValueError):
            audit.compare_edit(before,cut,audit.ALL,80,'sham')

    def test_binding_and_replay(self):
        model=['linear',[],[]]
        x=[[453],[449]]+[[448+2*i,897] for i in range(30)]
        y=[1,1]+[0]*30
        tape=dict(x=x,y=y,bill=audit.vm.p.charges(x))
        graph=dict(model=model,**audit.vm.p.machine(audit.wire(model))[2])
        selected={}
        for label in audit.LABELS:
            n=int(label.split('-')[1])
            selected[label]=dict(prefix=audit.sha([x[:n],y[:n]]),
                                 pool=[[0,model]],graph=graph)
        expected=audit.replay(789,'keep',tape,selected)
        self.assertEqual(expected[16]['scores']['live-16']['hits'],256)
        self.assertIsNone(expected[32]['scores']['cut-16']['edit'])
        for key in ('prefix','source','truth','scores'):
            bad=deepcopy(expected)
            if key=='scores':
                bad[32][key]['sham-16']['answers'][255]^=1
            else:
                bad[16][key]='altered'
            with self.assertRaises(ValueError):
                audit.check_pair(expected,bad)
        bad=deepcopy(selected)
        bad['exact-16']['pool'][0][1]=L
        with self.assertRaises(ValueError):
            audit.replay(789,'keep',tape,bad)


if __name__=='__main__':
    unittest.main()

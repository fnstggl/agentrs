"""Hand-worked reconciliation cases. No learner, VM or campaign inputs."""
from copy import deepcopy
import unittest
from unittest.mock import patch

if __package__:
    from . import host
else:
    import host

STATUS = ('status', 0, 1, 2, 3, 1, 2, 3)
BALANCE = ('balance', 0, 1, 2, 3, 4, 1, 2, 3, 4)


def row(q=1, p=0, a=0, b=0, c=0, x=0, f=0, g=0, w=0, u=0):
    return [q,p,a,b,c,0,0,0,x,f,g,w,u,0,0,0]


class Events(unittest.TestCase):
    def test_simple(self):
        data = [row(x=0,w=1),row(x=1,w=1),row(x=1,w=0)]
        self.assertEqual(host.answer(['keep'],data),[0,1,1])
        self.assertEqual(host.answer(('invert',),data),[1,0,0])
        self.assertEqual(host.answer(('wire',3),data),[1,1,0])
        data[0][-1] = 1
        self.assertEqual(host.answer(['wire',7],data),[1,0,0])

    def test_latest_marked_status(self):
        data = [row(b=1,g=1,w=1),row(b=1,w=0),row(b=2,g=1,w=0),
                row(b=1,g=1,w=0,x=1),row(),row(q=3,x=1)]
        # The new zero supersedes the earlier one only after the fourth read.
        self.assertEqual(host.answer(STATUS,data),[0,1,1,0,0,1])

    def test_one_hop_zero_key(self):
        data = [row(p=1,a=0,f=1,b=0,g=1,w=1),row(p=0,a=3,f=1,b=3,g=1),
                row(p=1,a=3,f=0,b=0),row(p=1,a=3,f=1),
                row(b=3,g=1,w=1),row(x=1)]
        # Lookup 1 follows the first link to 0, never recursively from 0 to 3.
        self.assertEqual(host.answer(STATUS,data),[0,1,1,1,0,0])

    def test_signed_balance(self):
        data = [row(b=1,u=1),row(b=1,w=1),row(b=1,w=1),
                row(b=1,w=1,u=1),row(b=1,c=1,u=1,g=0),row(x=1)]
        # Signed totals before the rows are 0, -1, 0, 1, 1, 0.
        self.assertEqual(host.answer(BALANCE,data),[0,0,0,1,1,1])

    def test_inclusive_latest_reset(self):
        data = [row(b=1,w=1),row(b=1,w=1),row(b=1,c=1,g=1,u=1),
                row(b=1,w=1),row(b=1,w=1),row(b=1,c=2,g=1,w=1,u=1),
                row(b=2,c=1,g=1,u=1),row(x=1)]
        # The first reset includes its own debit. The last reset clears account
        # 1 while posting to 2, so account 1 has zero matching entries after it.
        self.assertEqual(host.answer(BALANCE,data),[0,1,1,0,0,1,1,1])

    def test_link_and_reset_same_row(self):
        data = [row(b=1,w=1),row(b=2,u=1),row(p=1,a=2,f=1,c=2,g=1,b=2,w=1),
                row(x=1,b=2,u=1),row(),row(q=2,x=1)]
        self.assertEqual(host.answer(BALANCE,data),[0,1,1,0,0,1])

    def test_permuted_roles(self):
        # Reassign every role including the zero key index and the last flag.
        data = [row(b=2,w=1,g=1),row(p=1,a=2,f=1),row(),row(x=1)]
        shifted = [v[7::-1]+[v[8]]+v[15:8:-1] for v in data]
        for spec in [('status',7,6,5,4,7,6,5),('balance',7,6,5,4,3,7,6,5,4)]:
            self.assertEqual(host.answer(spec,shifted),[0,0,1,0])

    def test_limit_and_isolation(self):
        data = [row(b=1,g=1,w=1)]+[row() for _ in range(23)]
        saved = deepcopy(data)
        for spec in (STATUS,BALANCE,STATUS):
            result = host.answer(spec,data)
            self.assertEqual(result,[0]+[1]*23)
            self.assertTrue(all(type(v) is int for v in result))
            self.assertEqual(host.answer(spec,[row()]),[0])
        self.assertEqual(data,saved)

    def test_interrupted_tape(self):
        db = host._database()
        reads = 0
        # Abort immediately before a second lookup, after a row was inserted.
        class Interrupted:
            def __init__(self):
                self.underlying = db.cursor()
            def execute(self, statement, args=()):
                nonlocal reads
                if statement==host._LINK:
                    reads += 1
                    if reads==2:
                        raise RuntimeError('interrupted')
                return self.underlying.execute(statement,args)
            def close(self):
                self.underlying.close()
        class Database:
            cursor = Interrupted
            rollback = db.rollback
        with patch.object(host,'_database',return_value=Database()):
            with self.assertRaisesRegex(RuntimeError,'interrupted'):
                host.answer(STATUS,[row(g=1,b=1,w=1),row()])
        self.assertFalse(db.in_transaction)
        self.assertEqual(host.answer(STATUS,[row()]),[0])

    def test_invalid_roles(self):
        bad = [None,[],[[]],'keep',('unknown',),('keep',1),('wire',),
               ('wire',0),('wire',8),('wire',True),('wire',1.0),
               STATUS[:-1],BALANCE+(0,),('status',0,0,2,3,1,2,3),
               ('status',-1,1,2,3,1,2,3),('status',0,1,2,8,1,2,3),
               ('status',0,1,2,3,0,2,3),('status',0,1,2,3,1,2,2),
               ('balance',0,1,2,3,1,1,2,3,4),BALANCE[:-1]+(8,),
               BALANCE[:-1]+(3,),BALANCE[:-1]+('4',)]
        for spec in bad:
            with self.subTest(spec=spec),self.assertRaises(ValueError):
                host.answer(spec,[row()])

    def test_invalid_rows(self):
        data = [None,[],[row()]*25,(row(),),[tuple(row())],[row()[:-1]],[row()+[0]]]
        for index,value in [(0,True),(1,1.0),(2,-1),(7,4),(8,False),(9,None),(14,-1),(15,2)]:
            invalid = row()
            invalid[index] = value
            data.append([row(),invalid])
        for tape in data:
            with self.subTest(tape=tape),self.assertRaises(ValueError):
                host.answer(('keep',),tape)


if __name__=='__main__':
    unittest.main()

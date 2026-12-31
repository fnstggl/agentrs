"""Ordering, withheld evidence and label normalization on artificial examples."""
import unittest
from runoff.review import writer_check as old
from runoff.review.practice_check import plan
if __package__:
    from . import buyer_deploy as reader
else:
    import buyer_deploy as reader


class BuyerAudit(unittest.TestCase):
    def test_order(self):
        menu=plan()
        reordered=menu[:10]+menu[-6:]+menu[10:-6]
        index=reader.rank(reordered,menu)
        self.assertEqual(index,list(range(10))+list(range(26,32))+list(range(10,26)))
        observations=dict(x=reordered,y=index)
        choices={'16':{'records':{'live':{'proposal':{'estimate':list(range(32))}}}}}
        result=reader.forecast(observations,choices,index,None,None,None)
        self.assertEqual(result['correct'],0.)
        self.assertEqual(result['displaced'],16)
        self.assertGreater(result['unpermuted'],0.)
        repeat,r=old.prefix(reordered,index,'repeat')
        self.assertTrue(all(w in reordered[:16] for w in repeat))
        self.assertEqual(r[-4:],list(range(26,30)))
        with self.assertRaises(ValueError):
            reader.rank(menu[:-1]+[menu[10]],menu)
        with self.assertRaises(ValueError):
            reader.rank(menu[:-2]+menu[-2:][::-1],menu)

    def test_labels(self):
        fields=dict(hits=51,solved=0,absolute=40.,gain_error=.1,cases=1)
        old_row=dict(fields,links=4,correct_link=0,same_capacity=8,perfect=0,complete=0)
        new_row=dict(fields,links=0,capacities=8,exact=0,all_links=0)
        self.assertEqual(reader.normalized(old_row),new_row)
        self.assertEqual(reader.normalized(new_row),new_row)

    def test_control_assignment(self):
        entry={}
        for tag in ('live_first','live_tuned'):
            for suffix in ('','_cut','_sham','_restored'):
                entry[tag+suffix]=dict(sha='control',counts='q',fits='r')
        models={'live_first':['Keep',[],[]],'live_tuned':['Local',[],[]]}
        reader.live_checks(entry,models,reader.Counter())
        entry['live_tuned_cut']['sha']='changed'
        with self.assertRaises(ValueError):
            reader.live_checks(entry,models,reader.Counter())


if __name__=='__main__':
    unittest.main()

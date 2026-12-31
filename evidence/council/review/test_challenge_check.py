"""Counter, tie, readout and rank-slot mutations for independent readback."""
from copy import deepcopy
from pathlib import Path
import unittest
from council.review import pilot_source as s
if __package__:
    from . import challenge_check as audit,challenge_steps as steps
else:
    import challenge_check as audit,challenge_steps as steps


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root=Path('council')
        key=(375500,'Leader')
        cls.old=s.read(root,'fit-blind')[key]['arms']['projected']
        cls.new=s.read(root,'strong-blind')[key]['arms']['challenge']
        cls.tape=s.read(root,'tapes-blind')[key]
        cls.grade=s.read(root,'competition-blind')[key]['arms']['challenge']
        cls.goal=s.read(root,'goals')[key]

    def test_accounting(self):
        r=self.new['work']
        audit.validate_meter(r,self.old,16)
        for name in ('slots','double_steps','policies','predictive_frames','anchor_frames',
                     'coordinates','final_frames','slot_losses','trajectories','head_evaluations'):
            with self.subTest(field=name):
                self.assertRaises(ValueError,audit.validate_meter,r|{name:r[name]+1},self.old,16)
        self.assertRaises(ValueError,audit.validate_meter,r|{'anchor':[True,[]]},self.old,16)

        bad=deepcopy(r)
        bad['scores'][3]+=bad['scores'][0]
        bad['scores'][0]=0
        self.assertRaisesRegex(ValueError,'family bounds',audit.validate_meter,bad,self.old,16)

    def test_conditional_score(self):
        x,y=self.tape['x'][:16],self.tape['y'][:16]
        audit.fitted(x,y,self.new)
        wrong=deepcopy(self.new)
        wrong['work']['ll']+=.01
        self.assertRaises(ValueError,audit.fitted,x,y,wrong)
        wrong=deepcopy(self.new)
        wrong['work']['head'][0]+=.1
        self.assertRaises(ValueError,audit.fitted,x,y,wrong)

    def test_refit(self):
        bad=deepcopy(self.grade)
        bad['32']['head'][1]+=.1
        self.assertRaises(ValueError,audit.readback.application,self.tape,self.goal,
                          self.new,bad,'challenge')
        bad=deepcopy(self.grade)
        bad['16']['goal']='0'*64
        self.assertRaises(ValueError,audit.readback.application,self.tape,self.goal,
                          self.new,bad,'challenge')

    def test_ties(self):
        w={k:0 for k in steps.FIELDS}
        w.update(anchor_loss=.2,loss=.2,finalists=2)
        row=dict(appeal=False,ranks=[list(range(25))],work=w)
        rec=dict(**w,appeal=False,ranks=row['ranks'],losses=[.2,.2-1.e-13])
        steps.compare(rec,row)
        rec['losses'][1]=.19
        self.assertRaisesRegex(ValueError,'earliest',steps.compare,rec,row)


if __name__=='__main__':
    unittest.main()

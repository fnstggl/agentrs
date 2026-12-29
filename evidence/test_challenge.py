import unittest
from lab.worlds.bench import press,READ,HOME,STOP
from lab.worlds.pairs import twins
from lab.oracle import support
from lab.schema import Decision
from lab.deploy import Challenge,matched
from lab.run import episode,replay


class Stub:
    bytes=0
    def __init__(self,world,actions,bad=False):
        self.w,self.seq,self.bad=world,actions,bad

    def begin(self,v):
        self.i=0

    def choose(self,v):
        a=self.seq[self.i]
        self.i+=1
        return Decision(a,((.5,),)*len(v.legal)),[int(k==a) for k in v.legal]

    def export(self,v):
        return [self.w.correct(x)^int(self.bad) for x in range(64)]


class Grade(unittest.TestCase):
    def test_freeze_and_act(self):
        ws=twins(987)
        a,b=ws
        domain=support(ws)
        host=Challenge(a,domain)
        host.reset()
        with self.assertRaises(ValueError):host.cases()
        seq=[press(0),READ,HOME,press(1),READ,STOP]
        good=episode(host,Stub(a,seq))
        self.assertTrue(replay(good,Stub(a,seq)))
        self.assertEqual(good['quality'],1.)
        self.assertEqual(good['cost'],90)
        self.assertTrue(host.observed.isdisjoint(x for x,y in good['grading']))
        self.assertTrue(all(a.correct(x)!=b.correct(x) for x,y in good['grading']))
        bad=episode(host,Stub(a,seq,True))
        self.assertEqual(good['log'],bad['log'])
        self.assertEqual(bad['quality'],0.)
        r=episode(host,Stub(a,[STOP]))
        self.assertEqual(matched([good,bad,r]),[1.,0.,1.])
        self.assertEqual(good['counters']['readings'],2)
        self.assertEqual(good['counters']['resets'],1)


    def test_interface(self):
        from lab.human_port import play,render
        from lab.schema import load,View
        ws=twins(17)
        w=ws[0]
        host=Challenge(w,support(ws))
        seq=[press(1),press(0),READ,HOME,STOP]
        r=episode(host,Stub(w,seq))
        lines=iter(['1','0','6','7','8']+[''.join(map(str,r['table']))])
        screens=[]
        s=play(host,lambda _:next(lines),screens.append)
        self.assertEqual(s['log'],[render(load(v['view'],View)) for v in r['log']])
        self.assertEqual(s['table'],r['table'])
        self.assertEqual(s['cost'],r['cost'])
        self.assertEqual(s['quality'],r['quality'])
        self.assertEqual(s['views'],[v['view'] for v in r['log']])
        self.assertEqual(s['grading'],r['grading'])
        from lab.schema import Step,dump
        self.assertEqual(s['final'],dump(load(r['steps'][-1],Step).post))


    def test_reader_after_freeze(self):
        from lab.deploy import TargetChallenge
        from lab.reader import Reader
        from lab.schema import Step
        from lab.run import evaluate
        for w in twins(72):
            domain=support(twins(72))
            host=TargetChallenge(w,domain,cap=12)
            v=host.reset()
            reader=Reader()
            reader.begin(v)
            for k in range(6):
                for a in (press(k),READ):
                    post,price=host.step(a)
                    d=Decision(a,((.5,),)*len(v.legal))
                    reader.update(Step(v,d,post,price,not post.legal))
                    v=post
            with self.assertRaises(ValueError):host.issue(1)
            answer=reader.targets()
            host.commit(answer)
            with self.assertRaises(ValueError):host.cases()
            host.issue(1-w.target)
            fresh=host.cases()
            self.assertEqual(evaluate([host.act(x) for x in range(64)],fresh)[0],1.)
            self.assertEqual(evaluate(answer[w.target],fresh)[0],0.)
            with self.assertRaises(ValueError):host.issue(w.target)

    def test_zero(self):
        w=twins(3)
        record=episode(Challenge(w[0],support(w),0),Stub(w[0],[]))
        self.assertEqual(record['cost'],0)
        self.assertTrue(replay(record,Stub(w[0],[])))

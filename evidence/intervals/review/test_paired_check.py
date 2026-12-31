"""Adversarial tie, control, information and synthetic signing tests."""
import unittest
import numpy as np
import torch
from lab.joint_credit import initialize
if __package__:
    from . import paired_check as review
else:
    import paired_check as review
p=review.p


class Challenge(unittest.TestCase):
    def test_report(self):
        # The replay receipt excludes telemetry and keeps controls pooled.
        result=p.v.read(p.v.Path(__file__).with_name('paired_check.json'))
        report=p.v.read(p.v.ROOT/'intervals'/'paired_report.json')
        charges={'eligible':'eligible','joint':'joint','neither_helps':'both',
                 'gain_over_single':'benefit','paid':'paid','prefixes':'cases'}
        for band,rows in result['scores'].items():
            d,subset,m=band.split('/')
            cases=p.v.KINDS[:3] if subset=='control' else [subset]
            for arm,row in zip(result['arms'],rows,strict=True):
                for field,value in zip(result['fields'],row,strict=True):
                    if field in charges:
                        title=charges[field]
                        metric=title if title in ('eligible','cases') else arm+'-'+title
                        expected=sum(report['paid'][f'{d}-{k}-{m}'].get(metric,0) for k in cases)
                    else:
                        metric=arm+'-'+field.replace('later_','').replace('absolute_error','loss')
                        n='32' if field.startswith('later_') else m
                        expected=sum(report['goals'][f'{d}-{k}-{m}-{n}'][metric] for k in cases)
                    self.assertEqual(value,expected,(d,subset,m,arm,field))
        for g,row in enumerate(result['gain_by_group']):
            self.assertEqual(row,[report['benefits']['active'][g][a] for a in result['arms']])

    def test_duplicates(self):
        values=np.arange(28).reshape(-1,1,1)
        values[2]=0
        values[4]=1
        taken,n=p.shortlist(range(len(values)),values,0,np.random.default_rng(101))
        self.assertEqual(n,25)
        self.assertFalse({0,2,4}.intersection(taken))
        self.assertTrue({1,3,*range(5,15)}<=set(taken))
        self.assertEqual(len(set(taken)),16)

    def test_scores(self):
        zero=p.top(np.zeros(256))
        self.assertEqual(zero['order'],list(range(8)))
        with self.assertRaises(ValueError):
            p.top(np.full(256,np.nan))
        z=np.random.default_rng(19376).normal(size=(256,83)).astype(np.float32)
        for mode in ('blind','live','separate'):
            net=initialize(mode).eval()
            layers=[(net.layers[i].weight,net.layers[i].bias) for i in (0,2,4)]
            logits=p.score(mode,layers,z)
            with torch.no_grad():
                np.testing.assert_array_equal(logits,net(torch.from_numpy(z)).numpy())
            if mode!='live':
                alt=z.copy()
                alt[:,64:]+=3
                if mode=='blind':
                    alt[:,14:32]-=8
                    alt[:,46:64]+=4
                np.testing.assert_array_equal(logits,p.score(mode,layers,alt))

    def test_selection(self):
        parent=[30,31,32,33,-1,2]
        rows=p.cartesian(parent,[list(range(16))]*4)
        self.assertEqual(rows[16],[1,0,32,33,-1,2])
        self.assertEqual(rows[256+1],[0,31,1,33,-1,2])
        costs=np.full((1536,2),17)
        costs[256,0]=costs[17,1]=5
        alternatives=np.full((4,40,2),9)
        first=dict(kind='single',paid=5)
        action,choice,ties=p.joint_result(costs,rows,alternatives,first,parent,[256,17,90])
        self.assertEqual((action['first'],action['kind'],ties,choice),([0,17],'single',2,parent))
        action,choice,_=p.joint_result(costs,rows,alternatives,dict(kind='keep',paid=8),parent,[256,17])
        self.assertEqual((action['kind'],action['singles'],choice),('joint',[9,9],rows[17]))
        action,_,_=p.joint_result(costs,rows,alternatives,first,parent,[90])
        self.assertEqual(action['offer'],17)

    def test_skip(self):
        x=p.v.draw(1977113,16)
        y=-x[...,2]
        programs,local=p.sl.solve(p.sl.terms(x),y,x)
        graph=lambda t:p.pilot.image(t)[0]
        src=dict(prefix=p.sha([x.tolist(),y.tolist()]),local=local,graphs=dict(local=graph(programs['local'])))
        lock,counts=p.reconstruct(x,y,src,{},graph)
        self.assertEqual((lock['skip'],counts['fit']),('fit',1))
        self.assertTrue(all(lock['graphs'][k]==graph(2) for k in p.ARMS))
        with self.assertRaises(ValueError):
            p.reconstruct(x,-y,src,{},graph)

    def test_refit(self):
        # Only the stored graph is carried forward. Later observations change the sign.
        class Example:
            y=np.array([[1]*8]*16+[[-3]*8]*16)
            truth=np.array([[-1]*13])
            def execute(self,tree):
                return dict(tree=tree,sha='same'),np.abs(self.y),-self.truth
        lock={'16':dict(graphs={'a':dict(tree=0,sha='same')},actions={'a':dict(paid=0)})}
        out=[review.grade(Example(),lock,n)['scores']['a-16'] for n in (16,32)]
        self.assertEqual([q['sign'] for q in out],[1,-1])
        self.assertEqual([q['last'] for q in out],[0,1])


if __name__=='__main__':
    unittest.main()

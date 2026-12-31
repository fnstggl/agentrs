"""Public-syntax intervention fixtures and tampering controls."""
import unittest
import json
if __package__:
    from . import joint_edits as edits
else:
    import joint_edits as edits


class Interventions(unittest.TestCase):
    def test_reversal(self):
        # Emit fixtures, then check from the serialized graph at the boundary.
        from lab.joints import build
        for shift,masks in ((True,[0,15,6,5,9]),(False,[0,1,2,11,13])):
            original=build(shift,masks).dump()
            solves={m:build(shift,masks,m).dump() for m in ('sham','cut')}
            for edit,raw in solves.items():
                edits.validate(raw,original,shift,masks,edit)
                self.assertRaises(ValueError,edits.validate,original,original,shift,masks,edit)
            edits.validate(original,original,shift,masks,'restore')
            self.assertRaises(ValueError,edits.validate,solves['sham'],original,shift,masks,'restore')
            variant=json.loads(solves['cut'])
            address,=[n for n in variant['nodes'] if n[0]=='gather' and len(n[2])==90]
            address[2][-1]=1
            changed=edits.s.canonical(variant).decode()
            self.assertRaises(ValueError,edits.validate,changed,original,shift,masks,'cut')


    def test_paid_refit(self):
        from lab.joints import build
        s=edits.s
        x=[[],[0,1]]+[[9,14,16],[9,14],[0,9,2]]*10
        y=[1,0]+[1,1,0]*5+[0,0,1]*5
        goals=[[0,2,9],[1,3,9],[0,2,9]*3,[1,2,9]*3]*64
        shift=False
        masks=[6,9,15,1,0]
        raw=build(shift,masks).dump()
        model=dict(raw=raw,shift=shift,masks=masks)
        z=s.feasible(x+goals,shift,masks)
        target=[15 if v else 1 for v in z[32:]]
        records={}
        for tag,n in (('16',16),('frozen',32)):
            head=s.head(z[:n],y[:n])
            v,l,_=s.quality(head,z[32:],target)
            records[tag]=dict(z=z[32:],fit_z=z[:n],head=list(map(float,head)),
                             prefix=s.sha([x[:n],y[:n]]),hash=s.sha(raw.encode()),
                             cost=dict(cpu=1,kib=16),within=True,q=float(v),long=float(l))
        def validate():
            return edits.measurement(raw,model,'intact',x,y,goals,target,z[32:],records,True,'16')
        self.assertEqual(validate()[0],z)
        self.assertNotEqual(records['16']['head'],records['frozen']['head'])
        for property in ('head','fit_z','prefix'):
            point=records['frozen']
            prior=point[property]
            point[property]=records['16'][property]
            self.assertRaises(ValueError,validate)
            point[property]=prior
        records['16']['z'][255]^=1
        self.assertRaises(ValueError,validate)


if __name__=='__main__':
    unittest.main()

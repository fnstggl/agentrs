"""Adversarial verifier fixtures. Only constructed graphs and real hosts."""
import copy
import json
import unittest
from . import verify as v

ZERO = '{"initial":[],"nodes":[["constant",0]],"out":0}'


def example():
    # First doc case depends only on bit zero. No knowledge in a constant
    # feature. Exactly balanced labels at both caps. Ties predict zero.
    first = [j*9 for j in range(8)]
    ids = (first + [i for i in range(64) if i not in first])[:32]
    return dict(domain='doc', kind=0, seed=17, policy='control',
                ids=ids, y=[i % 2 for i in ids], units=384,
                graphs={'locked':ZERO, 'pool_32':ZERO},
                scores={'locked':[32,32], 'pool_32':[None,32]})


class Challenges(unittest.TestCase):
    def test_reconstructed(self):
        r = example()
        report = v.audit([r], [['doc',0,17,'control']], list(r['graphs']))
        self.assertEqual(report['interaction_units'],384)
        self.assertEqual(len(report['groups']),3)
        self.assertTrue(all(entry['excluded_total']==32 for entry in report['groups']))

    def test_corruptions(self):
        for key, value, why in [
            ('units',383,'charge'), ('seed',True,'identity'), ('kind',False,'kind type'),
            ('y',[1]*32,'reply'), ('ids',list(range(32)),'commissioning'),
            ('ids',example()['ids']+[17],'event count'), ('ids',example()['ids'][:-1]+[0],'repeat'),
            ('scores',{'locked':[32,32]},'arm'),
            ('scores',{'locked':[33,32],'pool_32':[None,32]},'expected 32'),
            ('scores',{'locked':[32,32],'pool_32':[32,32]},'future graph')]:
            with self.subTest(key=key,why=why), self.assertRaisesRegex(ValueError,why):
                v.audit([{**example(),key:value}])
        with self.assertRaisesRegex(ValueError,'duplicate JSON'):
            v.parse('{"y":1,"y":0}')

    def test_missing_duplicate_and_partial(self):
        r = example()
        bad = [['doc',0,17,'control'],['doc',1,17,'control']]
        for rows, expected, why in [([],None,'empty'),([r,r],None,'duplicate'),
                                    ([r],bad,'missing'),([r],bad[1:],'unexpected')]:
            with self.assertRaisesRegex(ValueError,why):
                v.audit(rows,expected)
        with self.assertRaisesRegex(ValueError,'arm'):
            v.audit([r], arms=['locked','other','pool_32'])

    def test_identical_prefix(self):
        # Host 16 is an exact purchased-transcript twin of 0.
        left=example()
        right=copy.deepcopy(left)
        right['kind']=16
        a=right['ids']
        a[8],a[9]=a[9],a[8]
        right['y']=[i % 2 for i in a]
        with self.assertRaisesRegex(ValueError,'different action'):
            v.audit([left,right])
        right=copy.deepcopy(left)
        right['kind']=16
        right['graphs']['locked']=ZERO.replace('constant",0','constant",1')
        with self.assertRaisesRegex(ValueError,'different graph'):
            v.audit([left,right])

    def test_machine(self):
        # Delayed read after write must see previous state. Uneven lengths
        # and independent resets, including a scalar-to-batch transition.
        code = json.dumps(dict(initial=[0],nodes=[
            ['input'],['write',0,0],['read',0],['constant',1],['constant',0],
            ['compare',2,3],['select',5,3,4],['combine',6,4],['affine',7,1,0]],out=8))
        values=v.execute(code,((1,),(0,1,0),(0,0),(1,1)))
        self.assertEqual(values.tolist(),[0,1,0,1])
        for nodes,why in [([['read',1]], 'register'),
                          ([['input'],['write',0,0],['write',0,0]], 'duplicate'),
                          ([['gather',0,[0]]], 'unsupported'),
                          ([['compare',0,0]], 'dependency'),
                          ([['constant',2**30],['affine',0,2,0]], 'overflow'),
                          ([['constant',2]], 'binary feature')]:
            raw=json.dumps(dict(initial=[0],nodes=nodes,out=0))
            with self.assertRaisesRegex(ValueError,why):
                v.execute(raw,((0,),))

    def test_event_exclusion(self):
        from .host import episode
        _,y,first=episode('unchanged',202)
        ids=(first+[i for i in range(1024) if i not in first])[:32]
        r=dict(domain='event',kind='unchanged',seed=202,policy='fixed',
               ids=ids,y=y[ids].tolist(),graphs={'x':ZERO},scores={'x':[512,512]},units=384)
        for g in v.audit([r])['groups']:
            n = g['cap']
            label = int(sum(r['y'][:n]) > n//2)
            self.assertEqual(g['excluded_correct'],512-r['y'].count(label))
            self.assertEqual(g['excluded_total'],992)

    def test_observability(self):
        bound=v.orbit_bound('scope')
        self.assertEqual(bound['functions'],2520)
        self.assertEqual(bound['perfect_at_most'],2120)
        self.assertEqual(bound['prefix_sizes'],[252]*8+[504])
        self.assertEqual(bound['min_distance'],128)

    def test_separate_nuisance_from_novelty(self):
        # Eight cells on three active bits. Pay all but one by 16,
        # then the missing cell by 32. Each cell has eight nuisance variants.
        import numpy as np
        truth=np.array([(i&7).bit_count()%2 for i in range(64)])
        order=[i for i in range(64) if (i&7) != 7][:16]+list(range(31,47))
        novelty=v.novel_masks(truth,order)
        self.assertEqual(novelty[16].nonzero()[0].tolist(),list(range(7,64,8)))
        self.assertEqual(int(novelty[32].sum()),0)
        for g in v.audit([example()])['groups']:
            self.assertEqual((g['novel_correct'],g['novel_total']),(0,0))

    def test_replay_identity_and_trace(self):
        # A constant complement would fit to exactly the same scores here.
        # Semantics and bytes must nevertheless be checked.
        r=example()
        r['graphs']['live']=ZERO
        r['scores']['live']=[32,32]
        r['trace']=[[i] for i in r['ids'][8:]]
        v.audit([r])
        for arm in ('restore','repeat','sham'):
            broken=copy.deepcopy(r)
            broken['graphs'][arm]=ZERO.replace('constant",0','constant",1')
            broken['scores'][arm]=[32,32]
            with self.assertRaisesRegex(ValueError,arm):
                v.audit([broken])
        r['trace'][-1]=[r['ids'][0]]
        with self.assertRaisesRegex(ValueError,'trace'):
            v.audit([r])

    def test_transfer_challenges(self):
        from .host import episode
        import numpy as np
        units, donors = [], []
        for kind in ('scope','rollback'):
            x,truth,first=episode(kind,200,recipient='fresh')
            remaining=sorted(set(range(len(x)))-set(first))
            ids=first+np.random.default_rng(65221).permutation(remaining).tolist()[:24]
            donors.append(dict(domain='event',policy='entropy',seed=200,kind=kind,
                               trees={'live':0,'revise_32':0}))
            for m in (16,32):
                y=truth[ids[:m]]
                z=x[:,0]
                pred=np.array([np.mean(y[z[ids[:m]]==q])>.5 if np.any(z[ids[:m]]==q)
                              else False for q in range(2)])[z]
                good=pred==truth
                mask=np.ones(len(x),dtype=bool)
                mask[ids]=False
                novel=mask & v.novel_masks(truth,ids)[m]
                score=dict(tree=0,errors=0,right=int(good[mask].sum()),
                           novel=int(good[novel].sum()),novel_total=int(novel.sum()))
                for n in (16,32):
                    units.append(dict(kind=kind,seed=200,donor_cap=n,n=m,donor=0,mismatch=0,
                        ids=ids[:m],y=y.tolist(),units=12*m,
                        scores={tag:dict(score) for tag in ('without','intact','restored',
                                'wrong_ports','misleading','deleted','anonymous')}))
        self.assertEqual(len(v.audit_transfer(units,donors,[200])),56)
        for field,value,msg in [('units',0,'cost'),('donor',1,'donor mismatch'),('ids',[],'observations')]:
            altered=copy.deepcopy(units)
            altered[0][field]=value
            with self.assertRaisesRegex(ValueError,msg):
                v.audit_transfer(altered,donors,[200])
        bad=copy.deepcopy(units)
        bad[0]['scores']['deleted']['right']+=1
        with self.assertRaisesRegex(ValueError,'bad transfer score'):
            v.audit_transfer(bad,donors,[200])
        with self.assertRaisesRegex(ValueError,'missing transfers'):
            v.audit_transfer(units[:-1],donors,[200])

    def test_reuse_binding_and_accounting(self):
        import numpy as np
        x=((np.arange(1024)[:,None]>>np.arange(9,-1,-1))&1).astype(np.uint8)
        y=x[:,0]
        first=[512,256,128,64,32,16,8,4]
        ids=first+[int(j) for j in np.random.default_rng(501).permutation(1024)
                   if j not in first][:8]
        row=dict(ids=ids,donor=0,probes=[[j,None,1] for j in ids[8:]],
                 active=False,tests=160,estimates=[.1,-.02],
                 trees={j:0 for j in ('accept','anonymous','fresh','consistent','learned','shuffled')},
                 features=[1,1,0,0,np.log(2),np.log(2),0,.5,.5,0,0,abs(y[ids].mean()-.5)])
        v._reuse_checks(row,x,y,range(10))
        for field,change,msg in [
            ('tests',159,'binding work'), ('probes',[],'probe count'),
            ('trees',{**row['trees'],'learned':3},'gate decision'),
            ('trees',{**row['trees'],'anonymous':3},'altered binding'),
            ('features',[0]*12,'gate features')]:
            with self.assertRaisesRegex(ValueError,msg):
                v._reuse_checks({**row,field:change},x,y,range(10))
        with self.assertRaisesRegex(ValueError,'missing reuse'):
            v.audit_reuse([],seeds=[300])

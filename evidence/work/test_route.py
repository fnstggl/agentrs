from tempfile import TemporaryDirectory
import json
import unittest
from pathlib import Path
from unittest.mock import patch

from interlock.read import ARMS, STRATA, TRANSFER, decode, read
from . import route
from .route import base, commit_once, digest, project, canonical, unit


def mock_panel(n):
    # Synthetic endpoints for routing only. No such review in production.
    one=digest(b'one')
    m=dict(protocol='G2-v2',claim='representation',stage='confirmation',margin=.05,
           implementation=dict.fromkeys(ARMS,one),arms=ARMS.copy(),goals=8,panels=['a','b'],
           registration=one,source_reader=digest(b'test reader'),prior=one,split=one,
           cap=100,n=n,commit='1'*40)
    lock=digest(canonical(m))
    def endpoint(arms,hard):
        zeros=('live','identity','sham','restore','intact') if hard else arms
        return dict(gold=0,output={a:0 if a in zeros else (15 if a=='library' else 255) for a in arms},
                    hash=dict.fromkeys(arms,one),work=dict.fromkeys(arms,1))
    strata={}
    for k in STRATA:
        hard=k in ('latch','reset')
        reuse=dict(purchases=8,donor_rows=0,delivered=endpoint(TRANSFER,hard))
        strata[k]={'16':endpoint(set(ARMS)-{'rebuild'},hard),'32':endpoint(ARMS,hard),'reuse':reuse}
    def block(pid,i):
        h=digest(canonical([pid,i]))
        return dict(id=[pid,i],history=h,generator=h,traces=h,strata=strata)
    return dict(manifest=m,panels=[dict(id=p,manifest=lock,units=[block(p,i) for i in range(n)])
                                   for p in m['panels']])


def fixture(trust,r,root):
    key=digest(canonical(r))
    upstream=r['id']=='C14'
    artifact=r['id']+'.json'
    lock=digest((route.ROOT/r['evidence']).read_bytes()) if upstream else digest(canonical(
             json.loads((root/r['raw']).read_bytes())['manifest']))
    proof=dict(evidence=key,tests='passed',reader=digest(b'test reader'),manifest=lock,
               scope='C14 external' if upstream else 'G2-v2 representation',
               decision='independently accepted')
    (root/artifact).write_bytes(canonical(proof))
    trust[key]=dict(proof,artifact=artifact,report=digest(canonical(proof)))


class Route(unittest.TestCase):
    def test_hold(self):
        self.assertEqual(project([])[1], 'research D09')
        self.assertEqual(project([unit('x','fail')])[1], 'research D09')
        self.assertEqual(project([unit('x','inconclusive')])[1], 'power D09')

    def test_no_self_approval(self):
        r=unit('x','pass')
        self.assertEqual(project([r])[1],'verify D09')
        for change in (dict(approved=True),dict(protocol='G2'),dict(claim='retention'),
                       dict(lock=''),dict(controls=[]),dict(status='fail'),dict(raw_sha='x'),
                       dict(parent='stale'),dict(review_sha='x')):
            with self.assertRaises(ValueError):
                project([dict(r,**change)])
        with self.assertRaises(ValueError):
            project([r],{digest(canonical(r)):False})
        with self.assertRaises(ValueError):
            unit('x','pass','../g1.md')
        with self.assertRaises(ValueError):
            project([r,r])

    def test_positive_only_with_both_reviews(self):
        with TemporaryDirectory() as path,patch.object(route,'HERE',Path(path)):
            root=Path(path)
            data=mock_panel(1000)
            (root/'reader.py').write_bytes(b'test reader')
            (root/'regression.json').write_bytes(canonical(data))
            (root/'candidate.json').hardlink_to(root/'regression.json')
            trust={}
            r=unit('new','pass','candidate.json','reader.py')
            bad=unit('old','pass','regression.json','reader.py')
            fixture(trust,bad,root)
            with self.assertRaisesRegex(ValueError,'retired'):
                project([bad],trust)
            fixture(trust,r,root)
            self.assertEqual(project([r],trust)[1],'verify C14')
            fixture(trust,base()[32],root)
            rows,action=project([r],trust)
            self.assertEqual(action,'execute E01')
            self.assertEqual(len(rows),len(set(t['id'] for t in rows)))
            p=root/'projected'
            p.write_bytes(b''.join(canonical(t)+b'\n' for t in rows))
            self.assertIn('E01 |',route.next_card(p))
            self.assertEqual(base()[-1]['verdict'],'fail')
            (root/'D09.json').write_text('{}')
            with self.assertRaisesRegex(ValueError,'superseded'):
                project([r],trust)

    def test_raw(self):
        b=mock_panel(2)
        m=b['manifest']
        x=b['panels'][0]['units'][0]
        decode(x,m)
        d=x['strata']['latch']
        for field,key,z in [(d['32']['hash'],'best',digest(b'changed')),
                            (d['16']['work'],'pooled',True),(d['16']['output'],'live',1),
                            (d['16']['output'],'cut',-1),(d['reuse'],'donor_rows',1)]:
            with patch.dict(field,{key:z}),self.assertRaises(ValueError):
                decode(x,m)
        b['panels'][0]['units'][1]['generator']=x['generator']
        with self.assertRaisesRegex(ValueError,'duplicate generator'):
            read(b,digest(canonical(m)))
        with self.assertRaisesRegex(ValueError,'precommit'):
            read(b,digest(b'stale'))

    def test_crash(self):
        with TemporaryDirectory() as d:
            p=Path(d)/'raw'
            commit_once(p,b'first')
            self.assertFalse(commit_once(p,b'first'))
            with self.assertRaises(ValueError):
                commit_once(p,b'second')
            self.assertEqual(p.read_bytes(),b'first')

"""Small tests on independent non-evaluation seeds."""
import unittest
from random import Random
import numpy as np
from grow_other import other
from word_software import software
from word_exact import _compare
from word_agent import deploy_from_arrays
from lift_model import practice,compile_list,mix
from lift_audit import equal
from scan_world import build,flip_head,random_rule
from scan import make,merge,bind,initial,lessons
from scan_audit import signatures
from grow_agent import infer,generate,export
from lift import investigate


class DynamicPrograms(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        prior=[w(1370+j,2) for w in (software,other) for j in range(4)]
        h,c=practice(prior,9200)
        assert all(v for n,v in c)
        cls.history=h
        f=mix(h)
        cls.lib=merge(make(f),compile_list(f))

    def test_extension(self):
        self.assertEqual([signatures(n) for n in [1,2,3,4]],[2,10,30,30])
        self.assertLess(len(mix(self.history,True,False)),len(mix(self.history)))
        self.assertLess(len(mix(self.history,False)),len(mix(self.history)))

    def test_equivalence_checks(self):
        for p in [flip_head(),random_rule(21)]:
            r,target=build(p,7,4)
            y=target["labels"].copy()
            y[1]=(y[1]+1)%4
            altered=dict(target,labels=y)
            self.assertFalse(equal(target,altered))
            w=_compare(target,altered)["witness"]
            self.assertNotEqual(r(w),deploy_from_arrays(altered["graph"],y)(w))

    def test_single_feedback_channel(self):
        run,target=build(random_rule(48),9173,4)
        b=bind(self.lib,initial())
        live,z,_=investigate(b,run,701)
        refs=[]
        for mode in ["blind","swap","trained"]:
            log=[]
            def observe(w):
                log.append(w)
                return run(w)
            t,post,notes=investigate(b,observe,701,mode)
            self.assertEqual(log,[a for a,v in t])
            self.assertEqual(len(log),4)
            self.assertEqual(t[0],live[0])
            if mode!="trained":self.assertEqual(t[1],live[1])
            self.assertEqual(export(b,post,t),export(b,infer(b,t),t))
            self.assertTrue(post is not None)
        self.assertEqual(investigate(b,run,701)[0],live)
        e=export(b,z,live)
        for a,y in live:
            self.assertEqual(deploy_from_arrays(e["graph"],e["labels"])(a),y)

    def test_practice_and_restart(self):
        h,t=lessons(self.lib,[build(flip_head(),107+j,3)[0] for j in range(4)],88)
        self.assertTrue(all(np.isclose(p.sum(),1.) for p in h))
        self.assertLess(np.count_nonzero(h[-1]),len(h[0]))
        a=bind(self.lib,initial())
        b=bind(self.lib,h[-1])
        self.assertTrue(np.all(b[-1]>0))
        for x,y in zip(a[:3],b[:3]):self.assertIs(x,y)
        self.assertFalse(np.allclose(a[-1],b[-1]))

"""Synthetic cases exercise failures without training or archive access."""
from copy import deepcopy
import unittest
if __package__:
    from . import market_check as c
else:
    import market_check as c


def fixture():
    h=922136
    k,b="code","coverage"
    spec,flip=c.d.source(h,k)
    words=c.fixed(h)
    initial,choices,tail=words
    paid=[[q,64-c.d.reading(spec,q)] for q in initial+choices[b]+tail]
    log=[]
    for j,(q,y) in enumerate(paid[8:16],8):
        histogram=[0.]*33
        histogram[64-y]=1.
        record=dict(question=q,prefix=c.sha(paid[:j]),expected=histogram,head=1,count=1)
        log.append(dict(decision=record,seal=c.sha(record),prob=1.))
    same=dict(group=h,kind=k,buyer=b)
    before=dict(same,paid=paid[:16],weights={},log=log)
    after=dict(same,paid=paid,seal=c.sha(before))
    return (h,k,b,spec,flip,{},words),dict(before=before,after=after)


class Check(unittest.TestCase):
    def test_wrong_prefix_even_if_resealed(self):
        args,p=fixture()
        self.assertEqual(c.purchases(*args,p)[1],0)
        v=p["before"]["log"][0]
        v["decision"]["prefix"]=c.sha(p["after"]["paid"][:9])
        v["seal"]=c.sha(v["decision"])
        p["after"]["seal"]=c.sha(p["before"])
        with self.assertRaisesRegex(ValueError,"sealed question"):
            c.purchases(*args,p)

    def test_bad_calibration_or_late_token(self):
        args,p=fixture()
        p["after"]["paid"][-1][1]-=1
        with self.assertRaisesRegex(ValueError,"purchase response"):
            c.purchases(*args,p)
        args,p=fixture()
        p["after"]["paid"][-1][0]=[193]*32
        with self.assertRaisesRegex(ValueError,"opening or late"):
            c.purchases(*args,p)

    def test_incompatible_owner(self):
        _,p=fixture()
        b=p["before"]
        key=c.sha(b["paid"])
        fits={key:{"version":1}}
        b["lock"]=dict(owner="active",paid=key,seal=c.sha(fits[key]))
        with self.assertRaisesRegex(ValueError,"first owner"):
            c.link(p,"coverage",16,fits,{})
        self.assertEqual(c.link(p,"coverage",16,fits,{key:"active"}),key)
        bad=deepcopy(fits)
        bad[key]["version"]=2
        with self.assertRaisesRegex(ValueError,"fit seal"):
            c.link(p,"coverage",16,bad,{key:"active"})

    def test_edited_candidate(self):
        _,p=fixture()
        for j,row in enumerate(p["before"]["log"],8):
            z=row["decision"]
            hot=min(z["question"])
            words=[z["question"]]+[[k if v==hot else v for v in z["question"]] for k in range(193)]
            z.update(first=z["question"],count=773,menu="",weights="",bank="",edits=c.sha(words))
            z.update(common=dict(pick=0,count=579,horizon=1+(j<15)),final=dict(pick=0,count=194,horizon=1+(j<15)))
        c.treatment(p["before"],"credit",{})
        p["before"]["log"][0]["decision"]["final"]["pick"]=193
        with self.assertRaisesRegex(ValueError,"final edit"):
            c.treatment(p["before"],"credit",{})

    def test_physical_both_modes(self):
        words=c.np.array(c.a.goals(881933))
        cache={}
        for kind in c.d.KINDS:
            spec,flip=c.d.source(881933,kind)
            y=c.np.array([c.d.reading(spec,t) for t in words])
            s=c.grade(spec,words,64-y if flip else y,flip,cache)
            self.assertEqual((s["iid"],s["smooth"]),([512,0],[512,0]))
        self.assertEqual(len(cache),3)

    def test_missing_search(self):
        item=c.d.grade(None,[],[],1,{})
        self.assertTrue(item["missing"])
        self.assertEqual((item["head"],item["hash"],item["iid"],item["smooth"]),
                         (1,None,[0,24576],[0,24576]))


if __name__=="__main__":
    unittest.main()

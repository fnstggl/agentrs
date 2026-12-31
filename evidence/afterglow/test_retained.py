import unittest
import numpy as np
from . import survivors as s,retrain,walk,buy,host,search,editor
from .records import digest


class Retained(unittest.TestCase):
    def test_path(self):
        for k in ('Fade','Trail'):
            t=buy.collect(2,'plain',host.meter(host.device(983,k),host.noise(983)))
            a=host.device(321,k)[0]
            prior=np.zeros(len(editor.candidates(a)))
            best,w=walk.chain(a,t['x'],t['y'],editor.candidates(a),prior)
            bank,keep,tr,log=s.recover(search.pack(a),t['x'],t['y'],prior)
            self.assertEqual(search.unpack(bank[0]),best)
            self.assertEqual([digest(z.tobytes())for z in tr],w['trace'])
            self.assertEqual(len(np.unique(bank,axis=0)),keep.sum())
            for v in bank:
                search.unpack(v)

    def test_validation(self):
        group=retrain.batch(0,retrain.practice(0)['valid'])
        f,keep,t,swap,_=group
        for i,mask in enumerate(keep):
            self.assertTrue(np.array_equal(np.sort(t[i,mask]),np.sort(swap[i,mask])))
        self.assertTrue((f[0][:,0]==0).all())
        decisions=s.predict(f,np.zeros((90,2)),keep)
        self.assertTrue((decisions['learning']==0).all())
        for v in decisions.values():
            self.assertTrue(keep[np.arange(len(v)),v].all())

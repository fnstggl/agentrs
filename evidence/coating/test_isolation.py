"""Substitute a fake host and inspect every argument on the public side."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch
from . import isolated
from . import solve


class Port(unittest.TestCase):
    def test_only_constants(self):
        for family in ('spacing','coating'):
            for secret in (0,7777777,1):
                calls = []
                def ask(line):
                    return len(line)
                def buy(fn,measure,policy,tape):
                    calls.append(tape)
                    self.assertIs(measure,ask)
                    x = [[1]]*16+[[1,2]]*16
                    return x,[measure(w) for w in x],[]
                def search(fn,x,y,tape):
                    calls.append(tape)
                    self.assertEqual(y,list(map(len,x)))
                    self.assertNotIn(secret if secret!=1 else 7,x[0])
                    x[0][0] = 0
                    y[0] = -50
                    return [],[]
                app = SimpleNamespace(port=lambda spec:ask,search=search,charges=lambda x:len(x))
                with patch.dict(isolated.CONFIG,{family:(app,buy,lambda g,k:(g,k),0)}):
                    result = isolated.collect(None,family,secret,'test','uniform')
                self.assertEqual(calls,[5791,990447017,990447033])
                self.assertEqual(result['x'][0],[1])
                self.assertEqual(result['y'][0],1)

    def test_no_purchase_on_bad_order(self):
        calls = []
        with self.assertRaises(ValueError):
            solve.acquire(None,calls.append,71500,'uniform')
        self.assertEqual(calls,[])

    def test_forecast_corruption(self):
        for family in ('coating','spacing'):
            record = next(isolated.pairs(family))[0]['record']
            record['x'][0] = [17]
            with self.assertRaises(ValueError):
                isolated.reconstruct(None,family,record)

    def test_gate(self):
        for family in ('spacing','coating'):
            rows = list(isolated.pairs(family))
            self.assertEqual(len(rows),120)
            for a,b in rows:
                for n in ('16','32'):
                    self.assertEqual(set(a['record']['plans'][n])|{'oracle'},set(b['record']['scores'][n]))
                for model in b['record']['scores']['16'].values():
                    self.assertEqual(set(model['fit']),{'16','32'})


if __name__=='__main__':
    unittest.main()

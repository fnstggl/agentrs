"""Prefix, cache, application and counter corruption tests."""
import unittest
from pathlib import Path
if __package__:
    from . import read_service as s
else:
    import read_service as s

t=s.t


class Service(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root=Path(t.__file__).resolve().parents[1]
        cls.cases=t.get(root,'tapes-stars',{})
        cls.packets=t.get(root,'service-cache-stream',{})

    def test_tap(self):
        x=t.OPEN+[t.DETECT+t.BITS[:2],t.BITS[2:]+[[3]*27]]
        for k in range(1,27):
            spec=dict(kind='tap',tap=k)
            for bit in (0,1):
                y=t.forecast(spec,x,bit).tolist()
                self.assertEqual(s.deadline(x,y),(spec,[],0))

    def test_cache(self):
        tape=self.cases[2]
        x,y=tape['x'],tape['y']
        spec,_=t.truth(tape['g'],tape['k'])
        state=dict(n=4,head=int(y[0][0]==7),miss=0,spec=spec)
        self.assertEqual(s.validate(state,x[:8],y[:8]),(True,16,'match'))
        with_bad_sign=dict(state,head=1-state['head'])
        self.assertEqual(s.validate(with_bad_sign,x[:8],y[:8]),(False,16,'conflict'))
        self.assertEqual(s.validate(dict(state,miss=1),x[:8],y[:8]),(False,0,'dirty'))
        self.assertEqual(s.validate({},x[:8],y[:8]),(False,0,'empty'))

    def test_profiles(self):
        for k in range(5):
            case=self.cases[k]
            spec,bits,active=s.deadline(case['x'],case['y'])
            self.assertEqual((len(bits),active),[(12,12),(12,12),(0,0),(96,82),(96,82)][k])
            self.assertEqual(s.programs.shape(spec),s.programs.shape(t.truth(case['g'],case['k'])[0]))
            if k<2:
                self.assertEqual(s.deadline(case['x'][:4],case['y'][:4])[0]['kind'],'drop')

    def test_payload(self):
        tap=self.cases[2]
        proposed={n:s.deadline(tap['x'][:n],tap['y'][:n]) for n in (4,8)}
        expected=s.expected(tap,'cache',(4,8),proposed)[8]
        packet=self.packets[2]['records']['8']
        s.message(packet,expected,'cache',8,1)
        for key in ('stored','sent','checks','miss','hit'):
            with self.assertRaisesRegex(ValueError,'payload'):
                s.message(dict(packet,**{key:packet[key]^1}),expected,'cache',8,1)


if __name__=='__main__':
    unittest.main()

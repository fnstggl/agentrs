import unittest
from collections import Counter
from lab.dialogue import distinguish,session,predict,teach
from lab.fieldgate import world
from lab.dialogue_run import practice,trial


class TestDialogue(unittest.TestCase):
    def test_shortest(self):
        a=([[1,0,0,0],[0,0,0,0]],[0,1])
        b=([[1,0,0,0],[0,0,0,1]],[0,1])
        self.assertIsNone(distinguish(a,b,Counter(),1))
        w=distinguish(a,b,Counter())
        self.assertEqual(w,(0,3))
        self.assertNotEqual(predict(a,w),predict(b,w))
        self.assertIsNone(distinguish(a,a,Counter()))

    def test_mask(self):
        b,run,initial,_=world(570003,'compound')
        w=[1.]*7
        def test(mask):
            # Send different replies from an admissible device for later probes.
            a,_=session(b,initial,mask,347,w,'blind')
            return [e['w'] for e in a['events']]
        self.assertEqual(test(run),test(lambda word:predict((b['graph'],b['labels']),word)))

    def test_link(self):
        fit=teach([next(practice(90))])
        for kind in ('compound','nested','relabel','keep'):
            z=trial(570003,kind,fit['weights'])
            self.assertEqual(z['fixed']['g'],z['fixed']['checks']['restored']['g'])
            for a in ('learned','blind','fixed','pool','cover','chance'):
                self.assertEqual(len(set(e['w'] for e in z[a]['events'])),8)
                self.assertEqual(z[a]['bill']['fee'],8)

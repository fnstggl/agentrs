"""Deliberate corruption of decision, evidence, deployment and accounting records."""
from copy import deepcopy
import unittest

if __package__:
    from . import probe_deploy as p
else:
    import probe_deploy as p


class Probes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.panel = p.archive('panel-0')[0][0]
        cls.base,cls.target = p.tapes(cls.panel)
        cls.rows = {b:p.archive('probe-0-'+b)[0][0] for b in p.RULES}
        cls.ordered = {b:p.evidence(cls.panel,row,cls.base,cls.target)
                       for b,row in cls.rows.items()}

    def test_groups(self):
        rows = p.archive('probe-0-active')[0]
        p.membership(rows,0,'active')
        for altered in (rows[:-1],rows[::-1],rows[:1]*2+rows[2:],rows+rows[:1]):
            with self.assertRaisesRegex(ValueError,'cohort'):
                p.membership(altered,0,'active')

    def test_evidence(self):
        faults = [
            ('purchase prefix',lambda a:a['events'][2].update(prefix='later')),
            ('pre-response commitment',lambda a:a['events'][1].update(commitment='invalid')),
            ('response',lambda a:a['rows'][0][1].__setitem__(0,5)),
            ('word',lambda a:a['rows'][3].__setitem__(0,a['rows'][2][0])),
            ('forecast matches',lambda a:a['events'][0].update(match=100000)),
            ('selection input',lambda a:a['events'][1]['updated'].update(rows='future')),
            ('previous memory',lambda a:a['events'][2]['updated'].update(previous='restart')),
            ('buyer work',lambda a:a.update(steps=0))]
        for condition,alter in faults:
            q = deepcopy(self.rows['active'])
            alter(q['purchase'])
            q['audit']['signature'] = p.r.sha(q['purchase'])
            with self.assertRaisesRegex(ValueError,condition):
                p.evidence(self.panel,q,self.base,self.target)
        q = deepcopy(self.rows['active'])
        q['audit']['signature'] = 'unaudited'
        with self.assertRaisesRegex(ValueError,'buyer audit'):
            p.evidence(self.panel,q,self.base,self.target)

    def test_control(self):
        faults = [
            ('active','restored script',lambda q:q['graphs'].update(restore=q['graphs']['cut'])),
            ('active','first binding',lambda q:q['graphs'].update(cut=q['graphs']['live'])),
            ('active','renaming',lambda q:q['graphs'].update(sham=q['graphs']['live'])),
            ('active','replay steps',lambda q:q['bills']['identity'].update(steps=0)),
            ('active','ordered suffix',lambda q:q['bills']['live']['work']['suffix'].reverse()),
            ('active','selection input',lambda q:q['bills']['reopen']['search'].update(
                rows=q['bills']['omit']['search']['rows'])),
            ('active','terminal work',lambda q:q['bills']['wide_vote'].update(steps=0)),
            ('original','original cadence',lambda q:q['bills']['stride2']['work']['suffix'].reverse()),
            ('original','shared updates',lambda q:q['bills']['live']['work']['start'].reverse()),
            ('zero','graph membership',lambda q:q['graphs'].pop('wide_vote32')),
            ('public','library work',lambda q:q['bills']['library'].update(tested=0))]
        for rule,condition,alter in faults:
            q = deepcopy(self.rows[rule])
            alter(q)
            with self.assertRaisesRegex(ValueError,condition):
                p.work(self.panel,q,self.ordered[rule],self.base)

    def test_vm(self):
        faults = [
            ('score live',lambda q:q['results']['32']['live'].update(vm='invalid')),
            ('score live',lambda q:q['results']['32']['live']['labels'].__setitem__(0,5)),
            ('score cut',lambda q:q['results']['16']['cut'].update(correct=-1)),
            ('score wide',lambda q:q['results']['32']['wide'].update(exact=None)),
            ('arm membership',lambda q:q['results']['32'].pop('filtered32'))]
        for condition,alter in faults:
            q = deepcopy(self.rows['active'])
            alter(q)
            with self.assertRaisesRegex(ValueError,condition):
                p.grades(self.panel,q,self.ordered['active'],self.target,p.Counter())


if __name__=='__main__':
    unittest.main()

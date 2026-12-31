import inspect
import unittest
from .timing import judge as original
from .timing_grade import judge,intermediate
from .control import deploy


class Diagnostic(unittest.TestCase):
    def test_only_intermediate(self):
        old = inspect.getsource(deploy).replace('def deploy(','def intermediate(')
        self.assertEqual(inspect.getsource(intermediate),old.replace('len(x) in (16,32)','len(x)==24'))
        planned = inspect.getsource(original).replace('r = deploy(',
            'execute = intermediate if cap==24 else deploy\n                r = execute(')
        self.assertEqual(inspect.getsource(judge),planned)

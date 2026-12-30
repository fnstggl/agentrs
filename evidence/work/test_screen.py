import unittest
from work import document as host
from lab import scoped as vm


class Screen(unittest.TestCase):
    def test_all_reference(self):
        for i, expr in enumerate(host.references()):
            p = vm.Program.load(vm.compile_vm(expr))
            self.assertLessEqual(len(p.ops), 256)
            self.assertLessEqual(len(p.initial), 32)
            for x in range(64):
                w = host.fresh(x, 176, 1)
                self.assertEqual(vm.context(w), x)
                y = host.render(i, w)
                self.assertEqual(p.run(w)[-1] ^ int(i == 1), y)
                self.assertNotEqual(1 - y, y)

    def test_lookalikes(self):
        for i in range(2, 16, 2):
            self.assertEqual(host.examples(i, 0), host.examples(i+1, 0))
            self.assertTrue(any(host.render(i,w) != host.render(i+1,w)
                                for w in map(vm.make_word, range(64))))

    def test_scope_and_name(self):
        for x in range(64):
            for swap in (0,1):
                w = vm.make_word(x, swap)
                self.assertEqual(len(w), 10)
                self.assertEqual(vm.context(w), x)
                self.assertEqual(vm.context(host.fresh(x, 3, swap)), x)
        with self.assertRaises(ValueError):
            host.buy(1, (2,)*9+(15,))
        with self.assertRaises(ValueError):
            host.buy(1, (0,)*8+(15,))

    def test_function_classes(self):
        space = vm.enumerate_syntax()
        self.assertEqual(len(space), len(set(space)))
        self.assertTrue(all(vm.mask(t) == m for m,t in space.items()))
        self.assertFalse(vm.mask(host.references()[-1]) in space)
        self.assertTrue(vm.mask(host.references()[-3]) in space)

    def test_coalition(self):
        single = [host.render(8, vm.make_word(i)) for i in (0,1,16)]
        self.assertEqual(single, [0]*3)
        self.assertEqual(host.render(8, vm.make_word(17)), 1)
        word = vm.make_word(1)
        self.assertEqual(host.render(16, word), host.render(17, word))
        w = (0,) + word
        self.assertNotEqual(host.render(16, w), host.render(17, w))

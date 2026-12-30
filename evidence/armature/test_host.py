"""Fixed kinematic fixtures. The second evaluator uses distal-to-root vector rotations."""
import unittest
from copy import deepcopy

if __package__:
    from . import host
else:
    import host


def _rotate(axis, point):
    # Positive quarter turns via vector projection plus cross product.
    a, b, c = (int(axis == j) for j in (1, 2, 3))
    x, y, z = point
    dot = a*x + b*y + c*z
    return [a*dot + b*z - c*y, b*dot + c*x - a*z, c*dot + a*y - b*x]


def _from_tip(program, offset, prefix):
    point = [0, 0, 0]
    for axis, arm, motors, play in reversed(program):
        signs = [1 if x < 6 else -1 for x in prefix if x % 6 in motors]
        amount = sum(s for j, s in enumerate(signs)
                     if j == 0 or not play or signs[j-1] == s)
        point = [p+d for p,d in zip(point, arm)]
        for _ in range((amount if axis > 0 else -amount) % 4):
            point = _rotate(abs(axis), point)
    return [p+d for p,d in zip(point, offset)]


class Mechanics(unittest.TestCase):
    def test_signed_quarters(self):
        rest = [1, 2, 3]
        expected = {1:[1,-3,2], -1:[1,3,-2], 2:[3,2,-1], -2:[-3,2,1],
                    3:[-2,1,3], -3:[2,-1,3]}
        for axis, positive in expected.items():
            with self.subTest(axis=axis):
                program = [[axis, rest, [0], 0]]
                self.assertEqual(host.answer(program, [0,0,0], [0,6,6,0]),
                                 [rest, positive, rest, expected[-axis], rest])

    def test_noncommuting_local_frames(self):
        program = [[1,[0,1,0],[0],0], [3,[1,0,0],[1],0]]
        self.assertEqual(host.answer(program, [3,-2,5], [0,1,6,7]),
                         [[4,-1,5],[4,-2,6],[3,-2,7],[3,0,5],[4,-1,5]])

    def test_play_and_repeated_reversals(self):
        program = [[3,[1,0,0],[0],1]]
        x, minus_y = [1,0,0], [0,-1,0]
        got = host.answer(program, [0,0,0], [6,5,0,6,0,0,6,6])
        self.assertEqual(got, [x,minus_y,minus_y,minus_y,minus_y,minus_y,x,x,minus_y])

    def test_shared_motor_separate_joint_histories(self):
        # The first pulse of motor two advances the root but takes up
        # play at the child. On the last pulse those roles are reversed.
        program = [[3,[1,0,0],[0,2],1], [3,[1,0,0],[1,2],1]]
        self.assertEqual(host.answer(program, [0,0,0], [0,7,2,8,1,2]),
                         [[2,0,0],[0,2,0],[1,1,0],[-1,1,0],[-1,1,0],[-1,1,0],[-2,0,0]])

    def test_four_turn_period_and_zero_link(self):
        program = [[3,[0,0,0],[3],0], [1,[2,0,0],[4],1]]
        self.assertEqual(host.answer(program, [0,0,0], [3,3,3,3]),
                         [[2,0,0],[0,2,0],[-2,0,0],[0,-2,0],[2,0,0]])

    def test_reset_and_storage(self):
        program, shift, pulses = [[-2,[0,0,4],[5],1]], [10,2,-10], [11,11]
        original = deepcopy((program, shift, pulses))
        got = host.answer(program, shift, pulses)
        self.assertEqual(got, [[10,2,-6],[14,2,-10],[10,2,-14]])
        got[-1][0] = 90
        self.assertEqual(got[0], [10,2,-6])
        self.assertEqual((program, shift, pulses), original)
        self.assertEqual(host.answer(program, shift, [5]), [[10,2,-6],[6,2,-10]])

    def test_long_chain_against_vector_algebra(self):
        program = [[-1,[1,2,-4],[0,5],1], [2,[2,3,1],[1,2],0],
                   [-3,[-3,0,2],[3,5],1], [3,[4,2,-1],[0,4],0],
                   [-2,[0,-1,0],[2,4],1], [1,[1,0,3],[1],1]]
        commands = [0,5,11,9,4,2,10,5,1,8,7,1,3,6,5,7,2,4,10,5,3,8,9,11]
        shift = [-6,4,10]
        points = host.answer(program, shift, commands)
        self.assertEqual(points, [_from_tip(program, shift, commands[:j]) for j in range(25)])
        self.assertTrue(all(type(v) is int for pt in points for v in pt))

    def test_invalid(self):
        good = [[3,[1,2,-3],[0,5],0]]
        for bad in ([], good*7, None, [None], [[0,[1,2,3],[1],0]],
                    [[True,[1,2,3],[1],0]], [[1,[1,2,5],[1],0]],
                    [[1,[1,2,3],[],0]], [[1,[1,2,3],[1,1],0]],
                    [[1,[1,2,3],[4,1],0]], [[1,[1,2,3],[6],0]],
                    [[1,[1,2,3],[1,2,3],0]], [[1,[1,2,3],[3],True]]):
            with self.subTest(program=bad), self.assertRaises(ValueError):
                host.answer(bad, [0,0,0], [0])
        for off in ([0,0,11], [1,2], [1,2,3.0], None):
            with self.assertRaises(ValueError):
                host.answer(good, off, [0])
        for cmd in ([], [0]*25, [12], [False], [-1], [2.0], None):
            with self.assertRaises(ValueError):
                host.answer(good, [0,0,0], cmd)


if __name__ == '__main__':
    unittest.main()

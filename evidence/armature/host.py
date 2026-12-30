"""Evaluator-only integer kinematics. The observation is the tip in the world frame."""

__all__ = ['answer']


def _vector(value, length, low, high):
    return (type(value) is list and len(value) == length and
            all(type(x) is int and low <= x <= high for x in value))


def _validate(program, offset, tape):
    if type(program) is not list or not 1 <= len(program) <= 6:
        raise ValueError('invalid chain')
    for link in program:
        if type(link) is not list or len(link) != 4:
            raise ValueError('invalid link')
        axis, vector, drives, play = link
        if type(axis) is not int or not 1 <= abs(axis) <= 3:
            raise ValueError('invalid axis')
        if not _vector(vector, 3, -4, 4):
            raise ValueError('invalid displacement')
        if (type(drives) is not list or len(drives) not in (1, 2) or
                not _vector(drives, len(drives), 0, 5) or
                len(drives) == 2 and drives[0] >= drives[1]):
            raise ValueError('invalid drives')
        if type(play) is not int or play not in (0, 1):
            raise ValueError('invalid play')
    if not _vector(offset, 3, -10, 10):
        raise ValueError('invalid offset')
    if (type(tape) is not list or not 1 <= len(tape) <= 24 or
            not _vector(tape, len(tape), 0, 11)):
        raise ValueError('invalid tape')


def _tip(program, turns, offset):
    # Each of the three matrix columns is a signed world unit vector.
    frame = [1, 2, 3]
    point = offset.copy()
    for (axis, vector, _, _), count in zip(program, turns):
        # Postmultiply by a LOCAL rotation. On a positive turn u maps
        # to v and v to -u, for the cyclic pair following the fixed axis.
        u = abs(axis) % 3
        v = (u + 1) % 3
        for _ in range((count if axis > 0 else -count) % 4):
            frame[u], frame[v] = frame[v], -frame[u]
        for direction, value in zip(frame, vector):
            point[abs(direction) - 1] += value if direction > 0 else -value
    return point


def answer(program, offset, tape):
    """Return the reset point followed by one independent point per motor pulse."""
    _validate(program, offset, tape)
    turns = [0] * len(program)
    previous = [0] * len(program)
    result = [_tip(program, turns, offset)]
    for command in tape:
        motor = command % 6
        direction = 1 if command < 6 else -1
        for j, (_, _, drives, play) in enumerate(program):
            if motor in drives:
                if not (play and previous[j] == -direction):
                    turns[j] = (turns[j] + direction) % 4
                previous[j] = direction
        result.append(_tip(program, turns, offset))
    return result

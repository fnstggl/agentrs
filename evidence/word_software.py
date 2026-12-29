"""A bounded software work queue with four opaque commands and a status lamp.

The queue holds two job types. A producer either gets blocked at capacity
or overwrites the oldest job, as in a rolling buffer. The consumer removes
the front job or changes the service order by a one-place rotation. Empty
and full mask the front job type. The queue contents never leave run().
"""

from collections import deque
from random import Random


def software(seed,limit=None):
    """Return a deterministic, reset-on-call transducer for this installation."""
    rng = Random(seed)
    capacity = rng.choice((2, 3))
    if limit is not None:capacity=limit
    overwrite = rng.choice((False, True))
    rotation = rng.choice((-1, 1))
    commands = rng.sample(range(4), 4)
    lamp = rng.sample(range(4), 4)

    def run(word):
        queue = deque(maxlen=capacity)

        def status():
            if not queue:
                return lamp[2]
            if len(queue) == capacity:
                return lamp[3]
            return lamp[queue[0]]

        observations = [status()]
        for action in word:
            if action not in (0, 1, 2, 3):
                raise ValueError("Expected a command in 0..3")
            cmd = commands[action]
            if cmd < 2:
                if overwrite or len(queue) < capacity:
                    queue.append(cmd)
            elif cmd == 2:
                if queue:
                    queue.popleft()
            else:
                queue.rotate(rotation)
            observations.append(status())
        return tuple(observations)

    return run

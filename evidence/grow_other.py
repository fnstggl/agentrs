"""Bounded bit editor. The status indicator masks the cursor at both limits."""

from random import Random


def other(seed, limit):
    """Create a reset-on-call binary editing device with a fixed wiring."""
    if limit < 2:
        raise ValueError("limit must be at least two")
    rng = Random(seed)
    buttons = rng.sample(range(4), 4)
    lights = rng.sample(range(4), 4)

    def run(word):
        bits = []
        out = [lights[2]]
        for button in word:
            if button not in (0, 1, 2, 3):
                raise ValueError("command must be in 0..3")
            edit = buttons[button]
            if edit < 2:
                if len(bits) < limit:
                    bits.append(edit)
            elif edit == 2:
                if bits:
                    bits.pop()
            else:
                # Exchange bit order and polarity, preserving the occupied length.
                bits = [1 - b for b in reversed(bits)]

            if not bits:
                status = 2
            elif len(bits) == limit:
                status = 3
            else:
                status = bits[-1]
            out.append(lights[status])
        return tuple(out)

    return run

"""crucible6_client: the only Crucible code a jailed learner process can import (D6-13, acceptance E11).

    from crucible6_client import connect
    env = connect()                         # RemoteVecEnv over the inherited L-channel
    obs = env.reset(); obs, r, done, info = env.step(actions)

`frames` is the C6F1 wire format (JSON header + raw little-endian arrays, never pickle). The package imports only
the standard library and numpy; a test checks that it imports nothing else.
"""
from .env import PROTOCOL, RemoteError, RemoteVecEnv, Spec, connect  # noqa: F401
from .frames import FrameError  # noqa: F401

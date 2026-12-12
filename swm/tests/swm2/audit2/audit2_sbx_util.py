"""Shared helper for the item-7 sandbox tests: run the escaped payload through the real skill path in a child
process (so the parent's peak RSS is measurable) and return the driver's JSON."""
import json
import os
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))


def nsbox_or_skip():
    if not sys.platform.startswith("linux"):
        pytest.skip("nsbox needs Linux: run with scripts/vm/run.sh python -m pytest tests/swm2/audit2/test_audit2_sandbox.py")
    from swm2.sandbox.runner import unavailable_reason
    if unavailable_reason():
        pytest.skip("nsbox unavailable here: " + unavailable_reason()[:120])


def drive(mode: str, arg: int = 0, wall: float = 20.0) -> dict:
    nsbox_or_skip()
    env = dict(os.environ, AUDIT2_WALL=str(wall))
    p = subprocess.run([sys.executable, os.path.join(HERE, "audit2_sbx_driver.py"), mode, str(arg)],
                       capture_output=True, text=True, timeout=wall + 120, env=env)
    assert p.returncode == 0, p.stderr[-800:]
    return json.loads(p.stdout.strip().splitlines()[-1])

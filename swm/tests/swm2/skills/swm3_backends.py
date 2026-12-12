"""Capability probes for the skill executor backends (sandbox_exec.BACKENDS), shared by the swm2.skills tests.

Tests that need "a skill can be executed behind the broker" use ``needs_executor`` (any backend: nsbox on Linux, the
dialect interpreter elsewhere). Tests that assert a property only the kernel sandbox provides (the skill has escaped
to full Python and is still contained: no host files, no network, no subprocess, a scrubbed environment) use
``needs_nsbox`` and stay skipped where nsbox cannot run -- the interpreter gives no OS isolation and does not let
the escape happen in the first place (covered by test_swm3_interp_adversarial.py)."""
from __future__ import annotations

import pytest

from swm2.sandbox.skills import Broker
from swm2.skills.sandbox_exec import backend_family, backend_status, run_sandboxed, select_backend


def executor_ok() -> bool:
    """The active backend runs a trivial skill (a probe run, not a platform check)."""
    try:
        return run_sandboxed({"f": "def f():\n    return 1\n"}, "f", {}, Broker(lambda a, k: (False, ""), ())).ok
    except Exception:  # noqa: BLE001
        return False


def nsbox_ok() -> bool:
    return backend_status("nsbox")[0]


def active_backend() -> str:
    return select_backend()


def active_is_nsbox() -> bool:
    return backend_family(select_backend()) == "python" and nsbox_ok()


needs_executor = pytest.mark.skipif(not executor_ok(), reason="no skill executor backend can run here")
needs_nsbox = pytest.mark.skipif(
    not active_is_nsbox(),
    reason="asserts OS isolation by the nsbox backend (Linux namespaces), which is not available / not active here")

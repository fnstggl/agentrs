"""pytest plugin (workstream C6-A, regression baseline): cap every test's timeout at C6A_CAP seconds, including tests
that declare a longer `@pytest.mark.timeout(...)`, so a gate test that needs hours is recorded as not completed within
the budget instead of holding the shared machine. The declared timeout is kept as a user property in the JUnit file."""
import os

import pytest

CAP = float(os.environ.get("C6A_CAP", "900"))


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(config, items):
    for it in items:
        m = it.get_closest_marker("timeout")
        declared = None
        if m is not None:
            declared = m.args[0] if m.args else m.kwargs.get("timeout")
        it.user_properties.append(("declared_timeout", declared))
        if declared is None or float(declared) > CAP:
            it.add_marker(pytest.mark.timeout(CAP), append=False)

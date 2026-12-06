"""collect-only helper: write each item's declared timeout and markers to $C6A_DECLARED_OUT."""
import json, os
def pytest_collection_modifyitems(config, items):
    out = {}
    for it in items:
        m = it.get_closest_marker("timeout")
        d = (m.args[0] if m.args else m.kwargs.get("timeout")) if m else None
        out[it.nodeid] = {"declared_timeout": d, "markers": sorted({x.name for x in it.iter_markers()} - {"timeout", "parametrize", "usefixtures", "filterwarnings"})}
    json.dump(out, open(os.environ["C6A_DECLARED_OUT"], "w"), indent=0)

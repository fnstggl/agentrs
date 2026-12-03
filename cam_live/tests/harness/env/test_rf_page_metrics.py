"""RF (directive 2026-12-03 §19): metric discovery and tracking on unfamiliar pages through the real structured browser
(run with ``-m browser``). No code knows any of these layouts: the extractor sees only the page observation."""
import pytest

from cam_live.contracts import TaskSpec
from cam_live.feedback.page_metrics import PageView, extract, match
from cam_live.harness.browser import BrowserExecutor
from cam_live.harness.env import ComputerEnvironment
from cam_live.harness.staging.feedback_sites import KINDS, FeedbackSites
from cam_live.harness.staging.server import SiteServer
from eb_support import Driver, GrantPolicy

pytestmark = pytest.mark.browser

#: other legitimate counts the layouts show (per-comment points, a table, a labelled price, the rating) - found
#: metrics outside truth and these are false discoveries
EXTRAS = {"forum": {"point"}, "dashboard": {"table.top_pages.home.views", "table.top_pages.home.visitors",
                                            "table.top_pages.about.views", "table.top_pages.about.visitors"},
          "store": {"price"}, "qa": set(), "blog": set(), "repo": set(), "video": set()}


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    site = FeedbackSites(seed=3)
    srv = SiteServer(site).start()
    run_dir = str(tmp_path_factory.mktemp("rf_pages"))
    policy = GrantPolicy()
    env = ComputerEnvironment(run_dir, policy)
    env.register(BrowserExecutor(run_dir, clock=env.clock))
    d = Driver(env, policy, TaskSpec("obj_rf_pages", "read pages", mode="staging"))
    yield site, srv.url, d
    env.close()
    srv.stop()


def view(d, url):
    """What a scheduled observation does: a blank tab in the isolated read-only session, navigate (records the HTTP
    status), close."""
    d.do("browser.open_tab", session="research:watch")
    res = d.do("browser.navigate", url=url, session="research:watch")
    obs = res.observations[0]
    d.do("browser.close_tab", session="research:watch")
    return PageView.from_observation(obs), res


def test_unfamiliar_layouts_their_counts_are_discovered_and_tracked_as_they_change(world):
    site, base, d = world
    report = {}
    locs = {}
    for kind in KINDS:
        v, _ = view(d, base + site.url(kind))
        found = extract(v)
        truth = site.truth(kind)
        got = {}
        for k, val in truth.items():
            hit = [pm for pm in found if pm.key == k and pm.ordinal == 0 and abs(pm.value - val) < 1e-6]
            got[k] = bool(hit)
            if hit:
                locs.setdefault(kind, []).append((k, hit[0].locator))
        false = [pm.key for pm in found if pm.key not in truth and pm.key not in EXTRAS[kind]]
        report[kind] = {"recall": sum(got.values()) / len(got), "missed": [k for k, ok in got.items() if not ok],
                        "false": false}
    recall = sum(r["recall"] for r in report.values()) / len(report)
    n_false = sum(len(r["false"]) for r in report.values())
    assert recall >= 0.95 and n_false <= 1, report
    site.tick(5)
    tracked, total = 0, 0
    for kind, items in locs.items():
        v, _ = view(d, base + site.url(kind))
        found = extract(v)
        truth = site.truth(kind)
        for (k, loc), pm in zip(items, match([l for _, l in items], found)):
            total += 1
            tracked += int(pm is not None and abs(pm.value - truth[k]) < 1e-6)
    assert tracked == total, (tracked, total)
    site.remove("forum")
    v, res = view(d, base + site.url("forum"))
    assert v.http_status == 404

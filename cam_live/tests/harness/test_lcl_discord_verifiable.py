"""LCL in live Discord: CAM's own messages / invites carry verifiable outcome queries; the membership verifier answers
them with its own read of the guild (counts only) and signs them; anything it cannot read is unobservable."""
from types import SimpleNamespace as NS

from cam_live.harness.discord import INVITE_JOINS, RESPONSES, verifiable_queries


def test_message_and_invite_results_carry_verifiable_queries():
    q = verifiable_queries("discord.send_message", {"message_id": "11", "channel_id": "22"}, 100.0)
    assert len(q) == 1 and q[0].metric == f"{RESPONSES}22.11" and "verifiable" in q[0].categories
    assert q[0].due_at == 100.0 + 6 * 3600 and not q[0].goal_relevant
    q = verifiable_queries("discord.create_invite", {"invite_code": "abc"}, 5.0)
    assert q[0].metric == f"{INVITE_JOINS}abc" and q[0].horizon_s == 24 * 3600
    assert verifiable_queries("discord.list_channels", {}, 0.0) == []
    assert verifiable_queries("discord.send_message", {"message_id": "11"}, 0.0) == []      # no channel: nothing


def test_membership_verifier_answers_and_signs_them(tmp_path):
    from cam_live.contracts import OutcomeKind, OutcomeQuery, OutcomeStatus, WallClock
    from cam_live.runtime.verifier import MembershipVerifier
    from cam_live.runtime.tasks import load_task
    import os
    task = load_task(os.path.join(os.path.dirname(__file__), "..", "..", "tasks", "discord_100_live.yaml"), for_run=True)

    class Src:
        name, live = "fake", False

        def list_members(self):
            return []

        def message_responses(self, cid, mid):
            assert (cid, mid) == ("22", "11")
            return 3

        def invite_uses(self, code):
            return 2 if code == "abc" else 0

    class Clock:
        t = 10 ** 9

        def now(self):
            return self.t

    clock = Clock()
    v = MembershipVerifier(Src(), clock, str(tmp_path), pinned_task=task)
    qs = [OutcomeQuery("q1", f"{RESPONSES}22.11", OutcomeKind.COUNT, horizon_s=10.0, issued_at=clock.t - 20.0,
                       categories=["verifiable"]),
          OutcomeQuery("q2", f"{INVITE_JOINS}abc", OutcomeKind.COUNT, horizon_s=10.0, issued_at=clock.t - 20.0,
                       categories=["verifiable"]),
          OutcomeQuery("q3", f"{RESPONSES}22.11", OutcomeKind.COUNT, horizon_s=10 ** 6, issued_at=clock.t,
                       categories=["verifiable"])]
    out = {o.query_id: o for o in v.measure(qs)}
    assert out["q1"].status == OutcomeStatus.OBSERVED and out["q1"].value == 3.0 and out["q1"].verified
    assert out["q2"].value == 2.0 and v.check_measurement(out["q1"]) and v.check_measurement(out["q2"])
    assert out["q3"].status == OutcomeStatus.PENDING                     # not yet due

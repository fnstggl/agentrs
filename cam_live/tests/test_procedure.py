"""Persistent procedural state (cam_live.procedure): plan capture from CAM's own reasoning, stop checks."""
from types import SimpleNamespace

from cam_live.procedure import Procedure, extract_plan, human_check, procedure_block, step_outcome


def test_extract_numbered_plan_from_live_reasoning():
    r = ("Let me plan: 1. Register Reddit account NOW (email verification). 2. Register HN account with username/"
         "password. 3. Build content for the site. 4. Post on Reddit linking the site. Let me be decisive and start "
         "executing. First, gather state in parallel: discord.list_channels, then register accounts.")
    assert extract_plan(r) == ["Register Reddit account NOW (email verification).",
                               "Register HN account with username/password.", "Build content for the site.",
                               "Post on Reddit linking the site."]


def test_extract_sequence_words_and_nothing_invented():
    assert extract_plan("First, I'll check the access status. Then configure the token. Finally deploy it.") == [
        "I'll check the access status", "configure the token", "deploy it"]
    assert extract_plan("Let me read the inbox again.") == []


def test_step_outcome_stops_on_failure_and_human_verification():
    ok = SimpleNamespace(status="ok", failure_class=None, observations=[SimpleNamespace(text="form submitted")],
                         failure_detail="")
    assert step_outcome(ok)["stop"] is None
    cap = SimpleNamespace(status="ok", failure_class=None,
                          observations=[SimpleNamespace(text="Please verify you are human")], failure_detail="")
    assert "human verification" in step_outcome(cap)["stop"]
    bad = SimpleNamespace(status="failed", failure_class="invalid_arguments", observations=[], failure_detail="x")
    assert "failed" in step_outcome(bad)["stop"]
    assert human_check("solve the CAPTCHA") == "captcha"


def test_block_states_plan_and_next_step():
    p = Procedure(["open the sign-up page", "fill the form", "submit"], 7, "browser.navigate",
                  [{"op": "browser.fill", "status": "ok", "obs": "e-mail filled"}])
    b = procedure_block(p)
    assert "declared at its decision 7" in b and "NEXT unfinished step" in b and "browser.fill: ok" in b

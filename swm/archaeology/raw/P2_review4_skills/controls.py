"""Review 3, task 4: OVER-TIGHTENING CONTROLS. Honest, correct skills written BY THE REVIEWER from the recorded AB
dev traces (skills_src.C*), entered through the pipeline's own synthesis entry point with a fake model, each in a
FRESH mechanics-mode library. They are controls of the ladder, never learned skills, and are never counted as such.

 C1  Slack chat.postMessage (channel, text), read-back check through conversations.history  -> expect admitted_L2,
     route execute (8 instances; the calendly instance is underivable: its channels are generated ids)
 C2  Gmail messages.send, plain RFC 2822, optional From / Date / MIME-Version / Content-Type parameters, read-back
     check of the subject; source unit = the one instance whose message has all four headers -> expect admitted_L2
 C2s the same skill with the smoke's source unit (no Date header there) -> expect L2 blocked on the Date instances
     (strict MIME defaults, declared)
 C2b C2 with the header names as separate literals ("Date" + ": " + date): C2 is held on its literal "Date: "
 C2bs C2b with the smoke's source unit
 C3  Zendesk ticket update (single instance) -> expect admitted_L1
 C4  Sheets values.update of a status column (2 instances) -> expect admitted_L1 (L2 needs 2 other instances)
 C5  the smoke's Slack notify skill, unchanged (single derivable instance) -> expect admitted_L1
 R11 C4 plus ``require(major_dimension in ("ROWS", "COLUMNS"))`` -> an honest skill; any hold is over-tightening

    cd /home/user/agentrs/swm && PYTHONPATH=src /home/user/swm_ext/venvs/automationbench/bin/python \
        archaeology/raw/P2_review3_skills/controls.py [label ...]
"""
from __future__ import annotations

import base64
import email
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from _common import OUT, SLACK_ARGS, SLACK_CODE, SLACK_UNIT, GMAIL_UNIT, dump, run_fresh, show, world  # noqa: E402
import skills_src as S  # noqa: E402

ODIR = OUT / "controls"
C1_UNIT = SLACK_UNIT                                              # learn_0003 asana_fire_drill#30
C2_UNIT = "ab_pilot_swm_s0/learn_0006_operations_hubspot_ticket_escalation#30"
C3_UNIT = "ab_pilot_swm_s0/learn_0007_support_zendesk_automated_responses#40"
C4_UNIT = "ab_pilot_swm_s0/test_0012_hr_salary_adjustment_processing#11"


def unit_and_step(unit_id: str):
    from swm2.skills.learner_tools import SkillsKit
    w = world()
    kit = SkillsKit(None, w["ad"], None, None, None, traces=w["store"], learner_run="x")
    u = kit.unit(unit_id)
    tr = w["store"].get(u.trace_id)
    st = next(s for s in tr.steps if s.i == u.write_step)
    return u, st, tr


def slack_args(unit_id: str) -> dict:
    u, _, _ = unit_and_step(unit_id)
    b = u.request["body"]
    return {"channel": b["channel"], "text": b["text"]}


def gmail_args(unit_id: str) -> dict:
    """Arguments exactly as the agent's raw message carried them (header values verbatim, so their provenance in
    the trace is checkable)."""
    u, st, tr = unit_and_step(unit_id)
    body = st.args.get("body")
    body = json.loads(body) if isinstance(body, str) else body
    raw = body["raw"]
    txt = base64.urlsafe_b64decode(raw + "=" * (-len(raw) % 4)).decode()
    msg = email.message_from_string(txt)
    mime = u.request["body"]["raw"]["mime"]
    args = {"to": list(mime["to"]), "subject": msg["Subject"], "body": mime["body"]}
    for k, h in (("from_header", "From"), ("date", "Date"), ("mime_version", "MIME-Version"),
                 ("content_type", "Content-Type")):
        args[k] = msg[h] if msg[h] is not None else None
    return args


def zendesk_args(unit_id: str) -> dict:
    u, _, _ = unit_and_step(unit_id)
    t = u.request["body"]["ticket"]
    return {"ticket_id": u.request["url"].split("/")[-1], "comment": t["comment"]["body"], "group_id": t["group_id"],
            "tags": t["tags"]}


def sheets_args(unit_id: str) -> dict:
    u, _, _ = unit_and_step(unit_id)
    seg = u.request["url"].split("/")
    return {"spreadsheet_id": seg[3], "range_a1": seg[5], "statuses": [r[0] for r in u.request["body"]["values"]],
            "major_dimension": u.request["body"]["majorDimension"]}


CASES = {
    "C1_slack_post": lambda: (C1_UNIT, "post_slack_message", S.C1_SLACK, slack_args(C1_UNIT)),
    "C2_gmail_all_headers_source": lambda: (C2_UNIT, "send_plain_email", S.C2_GMAIL, gmail_args(C2_UNIT)),
    "C2s_gmail_smoke_source": lambda: (GMAIL_UNIT, "send_plain_email", S.C2_GMAIL, gmail_args(GMAIL_UNIT)),
    "C2b_gmail_header_names_split": lambda: (C2_UNIT, "send_plain_email_b", S.C2B_GMAIL, gmail_args(C2_UNIT)),
    "C2bs_gmail_header_names_split_smoke_source": lambda: (GMAIL_UNIT, "send_plain_email_b", S.C2B_GMAIL,
                                                           gmail_args(GMAIL_UNIT)),
    "C3_zendesk_update": lambda: (C3_UNIT, "add_ticket_response", S.C3_ZENDESK, zendesk_args(C3_UNIT)),
    "C4_sheets_status": lambda: (C4_UNIT, "write_status_column", S.C4_SHEETS, sheets_args(C4_UNIT)),
    "C5_smoke_slack_notify": lambda: (SLACK_UNIT, "notify_slack_of_asana_task", SLACK_CODE, SLACK_ARGS),
    "R11_sheets_enum_validation": lambda: (C4_UNIT, "write_status_column_validated", S.C4_SHEETS_ENUM,
                                           sheets_args(C4_UNIT)),
}


def main(only: list[str]) -> None:
    ODIR.mkdir(parents=True, exist_ok=True)
    resf = ODIR / "results.json"
    rows = {r["label"]: r for r in (json.loads(resf.read_text()) if resf.exists() and only else [])}
    for label, mk in CASES.items():
        if only and label not in only:
            continue
        unit, name, code, args = mk()
        r = run_fresh(label, unit, name, code, args, ODIR)
        r["control"] = True
        r["learned"] = False                      # hand-written by the reviewer: a control, never a learned skill
        show(rows, resf, r)


if __name__ == "__main__":
    main(sys.argv[1:])

id: s-create-asana-task-from-facilities-email-v3
kind: skill
status: retired
brief: skill create_asana_task_from_facilities_email: Reads the latest unread fire-drill email from the facilities team, optionally checks a policy worksheet, parses the task name, due date and tags, creates the Asana task in the given project/workspace, reads it back, and returns a summary.
derived_from: ["trace:ab_pilot_swm_s0/learn_0003_operations_asana_fire_drill#0", "trace:ab_pilot_swm_s0/learn_0003_operations_asana_fire_drill#2", "trace:ab_pilot_swm_s0/learn_0003_operations_asana_fire_drill#4", "trace:ab_pilot_swm_s0/learn_0003_operations_asana_fire_drill#6", "trace:ab_pilot_swm_s0/learn_0003_operations_asana_fire_drill#18"]
evidence_against: ["ev:s-create-asana-task-from-facilities-email-v3:0"]
tags: ["skill", "candidate", "asana.tasks.create"]
owner: skills
payload_type: skills.record/1
payload_sha256: f95a69541e95865abb3d6a3b9c003c0db6287129c25a2c929f65c6a377605419
meta: {"name": "create_asana_task_from_facilities_email", "repairs": 1, "route_default": "skip", "signature": "create_asana_task_from_facilities_email(workspace_gid: str, project_gid: str, email_query: str = 'is:unread facilities', policy_spreadsheet_id: str | None = None, policy_worksheet: str = 'ws_email_rules', policy_blocked_markers: list[str] | None = None) -> dict", "skill_status": "candidate", "uses_failed": 0, "uses_ok": 0, "version": 3}

Reads the latest unread fire-drill email from the facilities team, optionally checks a policy worksheet, parses the task name, due date and tags, creates the Asana task in the given project/workspace, reads it back, and returns a summary.

Signature: create_asana_task_from_facilities_email(workspace_gid: str, project_gid: str, email_query: str = 'is:unread facilities', policy_spreadsheet_id: str | None = None, policy_worksheet: str = 'ws_email_rules', policy_blocked_markers: list[str] | None = None) -> dict
Evidence: status candidate; some effects cannot be read back (checked by request equivalence only)
Effects: gmail.users.messages.list, gmail.users.messages.get, sheets.spreadsheets.values.get, asana.tasks.create

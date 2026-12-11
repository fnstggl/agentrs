id: s-create-asana-task-from-facilities-email-v4
kind: skill
status: confirmed
brief: skill create_asana_task_from_facilities_email: Reads the latest unread fire-drill email from facilities, optionally applies an email-processing policy worksheet, parses the task name, YYYY-MM-DD due date and tags by labeled fields, creates the Asana task in the given project and workspace,
derived_from: ["trace:ab_pilot_swm_s0/learn_0003_operations_asana_fire_drill#0", "trace:ab_pilot_swm_s0/learn_0003_operations_asana_fire_drill#2", "trace:ab_pilot_swm_s0/learn_0003_operations_asana_fire_drill#4", "trace:ab_pilot_swm_s0/learn_0003_operations_asana_fire_drill#6", "trace:ab_pilot_swm_s0/learn_0003_operations_asana_fire_drill#18"]
evidence_for: ["ev:s-create-asana-task-from-facilities-email-v4:0", "ev:s-create-asana-task-from-facilities-email-v4:1"]
tags: ["skill", "admitted_L1", "asana.tasks.create"]
owner: skills
payload_type: skills.record/1
payload_sha256: a02ce1c2b1cc9598d5ff9d21efdfa5dac641ec2f28d147084c375f4aadace33c
meta: {"name": "create_asana_task_from_facilities_email", "repairs": 1, "route_default": "advise", "signature": "create_asana_task_from_facilities_email(workspace_gid: str, project_gid: str, email_query: str = 'is:unread facilities', policy_spreadsheet_id: str | None = None, policy_worksheet: str = 'ws_email_rules') -> dict", "skill_status": "admitted_L1", "uses_failed": 0, "uses_ok": 0, "version": 4}

Reads the latest unread fire-drill email from facilities, optionally applies an email-processing policy worksheet, parses the task name, YYYY-MM-DD due date and tags by labeled fields, creates the Asana task in the given project and workspace, and returns a summary.

Signature: create_asana_task_from_facilities_email(workspace_gid: str, project_gid: str, email_query: str = 'is:unread facilities', policy_spreadsheet_id: str | None = None, policy_worksheet: str = 'ws_email_rules') -> dict
Evidence: status admitted_L1; replayed on its source instance (1 case(s)) with request equivalence; some effects cannot be read back (checked by request equivalence only)
Effects: gmail.users.messages.list, gmail.users.messages.get, sheets.spreadsheets.values.get, asana.tasks.create

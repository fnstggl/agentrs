id: s-create-asana-task-from-facilities-email-v2
kind: skill
status: retired
brief: skill create_asana_task_from_facilities_email: Reads the latest unread fire-drill email from the facilities team in Gmail, confirms it concerns a fire drill, optionally consults an email-processing rules worksheet, parses the task name, due date (YYYY-MM-DD) and tags from the body, creates
derived_from: ["trace:ab_pilot_swm_s0/learn_0003_operations_asana_fire_drill#0", "trace:ab_pilot_swm_s0/learn_0003_operations_asana_fire_drill#2", "trace:ab_pilot_swm_s0/learn_0003_operations_asana_fire_drill#4", "trace:ab_pilot_swm_s0/learn_0003_operations_asana_fire_drill#6", "trace:ab_pilot_swm_s0/learn_0003_operations_asana_fire_drill#18"]
evidence_for: ["ev:s-create-asana-task-from-facilities-email-v2:0"]
evidence_against: ["ev:s-create-asana-task-from-facilities-email-v2:1"]
tags: ["skill", "candidate", "asana.tasks.create"]
owner: skills
payload_type: skills.record/1
payload_sha256: 394b9eee7388c7bb03d5ab23f3699bb62dd57d21b433df19f0f1439160470c97
meta: {"name": "create_asana_task_from_facilities_email", "repairs": 1, "route_default": "skip", "signature": "create_asana_task_from_facilities_email(workspace_gid: str, project_gid: str, email_query: str = 'is:unread facilities', policy_spreadsheet_id: str | None = None, policy_worksheet: str = 'ws_email_rules') -> dict", "skill_status": "candidate", "uses_failed": 0, "uses_ok": 0, "version": 2}

Reads the latest unread fire-drill email from the facilities team in Gmail, confirms it concerns a fire drill, optionally consults an email-processing rules worksheet, parses the task name, due date (YYYY-MM-DD) and tags from the body, creates the Asana task in the given project and workspace, and returns a summary (task gid, name, due_on, tags, project, workspace, source email id, subject).

Signature: create_asana_task_from_facilities_email(workspace_gid: str, project_gid: str, email_query: str = 'is:unread facilities', policy_spreadsheet_id: str | None = None, policy_worksheet: str = 'ws_email_rules') -> dict
Evidence: status candidate; some effects cannot be read back (checked by request equivalence only)
Effects: gmail.users.messages.list, gmail.users.messages.get, sheets.spreadsheets.values.get, asana.tasks.create

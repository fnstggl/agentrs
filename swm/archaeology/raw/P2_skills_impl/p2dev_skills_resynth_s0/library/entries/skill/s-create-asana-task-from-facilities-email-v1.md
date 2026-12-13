id: s-create-asana-task-from-facilities-email-v1
kind: skill
status: retired
brief: skill create_asana_task_from_facilities_email: Reads the latest unread fire-drill email from the facilities team in Gmail (list + full get), confirms the message really concerns a fire drill, optionally consults the email-processing rules worksheet before acting, and parses the task name,
superseded_by: s-create-asana-task-from-facilities-email-v4
derived_from: ["trace:ab_pilot_swm_s0/learn_0003_operations_asana_fire_drill#0", "trace:ab_pilot_swm_s0/learn_0003_operations_asana_fire_drill#2", "trace:ab_pilot_swm_s0/learn_0003_operations_asana_fire_drill#4", "trace:ab_pilot_swm_s0/learn_0003_operations_asana_fire_drill#6", "trace:ab_pilot_swm_s0/learn_0003_operations_asana_fire_drill#18"]
evidence_for: ["ev:s-create-asana-task-from-facilities-email-v1:0", "ev:s-create-asana-task-from-facilities-email-v1:1"]
tags: ["skill", "retired", "asana.tasks.create"]
owner: skills
payload_type: skills.record/1
payload_sha256: ad6fd9d9f92f0a7da877ba70fba27402bce36441878bad057aba01169acc06ec
meta: {"name": "create_asana_task_from_facilities_email", "repairs": 0, "route_default": "skip", "signature": "create_asana_task_from_facilities_email(workspace_gid: str, project_gid: str, email_query: str = 'is:unread facilities', policy_spreadsheet_id: str | None = None, policy_worksheet: str = 'ws_email_rules') -> dict", "skill_status": "retired", "uses_failed": 0, "uses_ok": 0, "version": 1}

Reads the latest unread fire-drill email from the facilities team in Gmail (list + full get), confirms the message really concerns a fire drill, optionally consults the email-processing rules worksheet before acting, and parses the task name, due date (YYYY-MM-DD) and tag(s) straight out of the email body. It then creates the corresponding Asana task in the given project and workspace with those verbatim values and returns a small JSON summary (task gid, name, due_on, tags, project, workspace, source email id). Use it whenever a facilities fire-drill instruction arrives by email and must be turned into an Asana task; it does not create the section placement or send notifications.

Signature: create_asana_task_from_facilities_email(workspace_gid: str, project_gid: str, email_query: str = 'is:unread facilities', policy_spreadsheet_id: str | None = None, policy_worksheet: str = 'ws_email_rules') -> dict
Evidence: status retired; replayed on its source instance (1 case(s)) with request equivalence; some effects cannot be read back (checked by request equivalence only)
Effects: gmail.users.messages.list, gmail.users.messages.get, sheets.spreadsheets.values.get, asana.tasks.create

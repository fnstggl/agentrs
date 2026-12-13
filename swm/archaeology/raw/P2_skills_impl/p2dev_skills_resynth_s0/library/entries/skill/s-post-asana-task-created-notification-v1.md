id: s-post-asana-task-created-notification-v1
kind: skill
status: confirmed
brief: skill post_asana_task_created_notification: Announces a newly created Asana task in a Slack channel. Use it after a task has been created in a project/section and the team channel needs to be told about it. It resolves the destination channel name to a channel id via slack conversations.li
derived_from: ["trace:ab_pilot_swm_s0/learn_0003_operations_asana_fire_drill#0", "trace:ab_pilot_swm_s0/learn_0003_operations_asana_fire_drill#13", "trace:ab_pilot_swm_s0/learn_0003_operations_asana_fire_drill#28", "trace:ab_pilot_swm_s0/learn_0003_operations_asana_fire_drill#29", "trace:ab_pilot_swm_s0/learn_0003_operations_asana_fire_drill#30", "trace:ab_pilot_swm_s0/learn_0006_operations_hubspot_ticket_escalation#28", "trace:ab_pilot_swm_s0/test_0000_operations_linkedin_abm_outreach#53", "trace:ab_pilot_swm_s0/test_0012_operations_linkedin_abm_outreach#31", "trace:ab_pilot_swm_s0/test_0012_operations_trello_basecamp_slack_compliance_followup#30", "trace:ab_pilot_swm_s0/test_0012_sales_calendly_lead_scoring#55"]
evidence_for: ["ev:s-post-asana-task-created-notification-v1:0", "ev:s-post-asana-task-created-notification-v1:1"]
tags: ["skill", "admitted_L1", "slack.chat.postMessage"]
owner: skills
payload_type: skills.record/1
payload_sha256: f021350e498d51132c42602db44cb9e51aaa92125e1f296c166a13bf4658bafd
meta: {"name": "post_asana_task_created_notification", "repairs": 0, "route_default": "advise", "signature": "post_asana_task_created_notification(channel_name: str, task_name: str, project_name: str, section_name: str | None = None, due_on: str | None = None, tag_name: str | None = None) -> dict", "skill_status": "admitted_L1", "uses_failed": 0, "uses_ok": 0, "version": 1}

Announces a newly created Asana task in a Slack channel. Use it after a task has been created in a project/section and the team channel needs to be told about it. It resolves the destination channel name to a channel id via slack conversations.list (paginating through results, tolerating a leading '#'), then posts a message with the task name and the verbatim due date and tag (each omitted only when not supplied), and returns the channel name/id, the message timestamp and the exact text that was posted. All task values are passed through untouched so nothing is paraphrased or rounded.

Signature: post_asana_task_created_notification(channel_name: str, task_name: str, project_name: str, section_name: str | None = None, due_on: str | None = None, tag_name: str | None = None) -> dict
Evidence: status admitted_L1; replayed on its source instance (1 case(s)) with request equivalence; some effects cannot be read back (checked by request equivalence only)
Effects: slack.conversations.list, slack.chat.postMessage

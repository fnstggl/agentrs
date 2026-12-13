id: s-notify-slack-of-asana-task-v1
kind: skill
status: confirmed
brief: skill notify_slack_of_asana_task: Posts a Slack notification announcing a newly created Asana task, for example 'Asana task created in <project> (<section> section)' with the task name, due date and tag preserved verbatim. Use it as the final step of any workflow that creates an Asana task
derived_from: ["trace:ab_pilot_swm_s0/learn_0003_operations_asana_fire_drill#13", "trace:ab_pilot_swm_s0/learn_0003_operations_asana_fire_drill#29", "trace:ab_pilot_swm_s0/learn_0003_operations_asana_fire_drill#30", "trace:ab_pilot_swm_s0/learn_0006_operations_hubspot_ticket_escalation#28", "trace:ab_pilot_swm_s0/test_0000_operations_linkedin_abm_outreach#53", "trace:ab_pilot_swm_s0/test_0012_operations_linkedin_abm_outreach#31", "trace:ab_pilot_swm_s0/test_0012_operations_trello_basecamp_slack_compliance_followup#30", "trace:ab_pilot_swm_s0/test_0012_sales_calendly_lead_scoring#55"]
evidence_for: ["ev:s-notify-slack-of-asana-task-v1:0", "ev:s-notify-slack-of-asana-task-v1:1", "ev:s-notify-slack-of-asana-task-v1:2", "ev:s-notify-slack-of-asana-task-v1:3"]
tags: ["skill", "admitted_L1", "slack.chat.postMessage"]
owner: skills
payload_type: skills.record/1
payload_sha256: 9af310cf53161beea2f35046fb56ff71c85d690572719ea232ba5d84fe617097
meta: {"name": "notify_slack_of_asana_task", "repairs": 0, "route_default": "advise", "signature": "notify_slack_of_asana_task(channel_name: str, project_name: str, section_name: str, task_name: str, due_on: str, tag_name: str) -> dict", "skill_status": "admitted_L1", "uses_failed": 0, "uses_ok": 0, "version": 1}

Posts a Slack notification announcing a newly created Asana task, for example 'Asana task created in <project> (<section> section)' with the task name, due date and tag preserved verbatim. Use it as the final step of any workflow that creates an Asana task and must tell a channel about it: the caller passes the channel name (with or without a leading '#'), the project and section the task landed in, and the exact task title, due date and tag label taken from the source data. The function resolves the channel name to a channel id with conversations.list (paginating, skipping archived channels), builds the message text from the given values without rewriting them, posts it with chat.postMessage, verifies the returned message text and channel, and returns a small summary containing the channel name, channel id, message timestamp and the exact text sent.

Signature: notify_slack_of_asana_task(channel_name: str, project_name: str, section_name: str, task_name: str, due_on: str, tag_name: str) -> dict
Evidence: status admitted_L1; replayed on its source instance (2 case(s)) with request equivalence; effects verified by read-back
Effects: slack.conversations.list, slack.chat.postMessage

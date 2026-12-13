id: s-add-asana-tag-from-email-v1
kind: skill
status: retired
brief: skill add_asana_tag_from_email: Adds a tag to an existing Asana task using the tag value found in the latest unread facilities email about a given topic (default: fire drill). It lists unread Gmail messages matching a query, filters by sender and topic, picks the most recent matching messa
superseded_by: s-add-asana-tag-from-email-v2
derived_from: ["trace:ab_pilot_swm_s0/learn_0003_operations_asana_fire_drill#0", "trace:ab_pilot_swm_s0/learn_0003_operations_asana_fire_drill#2", "trace:ab_pilot_swm_s0/learn_0003_operations_asana_fire_drill#4", "trace:ab_pilot_swm_s0/learn_0003_operations_asana_fire_drill#6", "trace:ab_pilot_swm_s0/learn_0003_operations_asana_fire_drill#18", "trace:ab_pilot_swm_s0/learn_0003_operations_asana_fire_drill#27"]
evidence_against: ["ev:s-add-asana-tag-from-email-v1:0"]
tags: ["skill", "retired", "asana.tasks.addTag"]
owner: skills
payload_type: skills.record/1
payload_sha256: cbf03f52d8b78f267dffc6393055ed67404514d7f834f080da3c30e12c5d98de
meta: {"name": "add_asana_tag_from_email", "repairs": 0, "route_default": "skip", "signature": "add_asana_tag_from_email(task_gid: str, email_query: str = 'is:unread facilities', sender_contains: str = 'facilities', topic: str = 'fire drill', max_messages: int = 50, tag_override: str | None = None) -> dict", "skill_status": "retired", "uses_failed": 0, "uses_ok": 0, "version": 1}

Adds a tag to an existing Asana task using the tag value found in the latest unread facilities email about a given topic (default: fire drill). It lists unread Gmail messages matching a query, filters by sender and topic, picks the most recent matching message, extracts the text after 'Tag:', posts it to asana.tasks.addTag, reads the task back to verify the tag is present, and returns the task GID, tag, and status. Use when the task already exists and the tag should come from the source email rather than being supplied manually.

Signature: add_asana_tag_from_email(task_gid: str, email_query: str = 'is:unread facilities', sender_contains: str = 'facilities', topic: str = 'fire drill', max_messages: int = 50, tag_override: str | None = None) -> dict
Evidence: status retired; some effects cannot be read back (checked by request equivalence only)
Effects: gmail.users.messages.list, gmail.users.messages.get, asana.tasks.addTag

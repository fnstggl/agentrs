id: s-add-asana-tag-from-email-v2
kind: skill
status: confirmed
brief: skill add_asana_tag_from_email: Adds a tag to an existing Asana task using the tag value found in the latest unread facilities email about a given topic (default: fire drill). It lists unread Gmail messages matching a query, filters by sender and topic, picks the most recent matching messa
derived_from: ["trace:ab_pilot_swm_s0/learn_0003_operations_asana_fire_drill#0", "trace:ab_pilot_swm_s0/learn_0003_operations_asana_fire_drill#2", "trace:ab_pilot_swm_s0/learn_0003_operations_asana_fire_drill#4", "trace:ab_pilot_swm_s0/learn_0003_operations_asana_fire_drill#6", "trace:ab_pilot_swm_s0/learn_0003_operations_asana_fire_drill#18", "trace:ab_pilot_swm_s0/learn_0003_operations_asana_fire_drill#27"]
evidence_for: ["ev:s-add-asana-tag-from-email-v2:0", "ev:s-add-asana-tag-from-email-v2:1"]
tags: ["skill", "admitted_L1", "asana.tasks.addTag"]
owner: skills
payload_type: skills.record/1
payload_sha256: 408c8f259acb049e3bff25ea2d59c89ba05c550165ef5bd074c9f14ff1d0add3
meta: {"name": "add_asana_tag_from_email", "repairs": 1, "route_default": "advise", "signature": "add_asana_tag_from_email(task_gid: str, email_query: str = 'is:unread facilities', sender_contains: str = 'facilities', topic: str = 'fire drill', max_messages: int = 50, tag_override: str | None = None) -> dict", "skill_status": "admitted_L1", "uses_failed": 0, "uses_ok": 0, "version": 2}

Adds a tag to an existing Asana task using the tag value found in the latest unread facilities email about a given topic (default: fire drill). It lists unread Gmail messages matching a query, filters by sender and topic, picks the most recent matching message, extracts the text after 'Tag:', posts it to asana.tasks.addTag, and returns the task GID, tag, and status. Use when the task already exists and the tag should come from the source email rather than being supplied manually.

Signature: add_asana_tag_from_email(task_gid: str, email_query: str = 'is:unread facilities', sender_contains: str = 'facilities', topic: str = 'fire drill', max_messages: int = 50, tag_override: str | None = None) -> dict
Evidence: status admitted_L1; replayed on its source instance (1 case(s)) with request equivalence; some effects cannot be read back (checked by request equivalence only)
Effects: gmail.users.messages.list, gmail.users.messages.get, asana.tasks.addTag

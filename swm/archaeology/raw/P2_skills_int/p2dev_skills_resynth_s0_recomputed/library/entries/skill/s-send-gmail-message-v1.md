id: s-send-gmail-message-v1
kind: skill
status: retired
brief: skill send_gmail_message: Composes an RFC 2822 text/plain email (From/To/Cc/Bcc/Subject headers plus body), base64url-encodes it with the base64_encode tool, delivers it through the Gmail API (POST /gmail/v1/users/me/messages/send), then reads the sent message back with a GET and verifies
superseded_by: s-send-gmail-message-v2
derived_from: ["trace:ab_pilot_swm_s0/learn_0002_operations_safety_certification_gap_analysis#7", "trace:ab_pilot_swm_s0/learn_0002_operations_safety_certification_gap_analysis#16", "trace:ab_pilot_swm_s0/learn_0002_operations_safety_certification_gap_analysis#17", "trace:ab_pilot_swm_s0/learn_0002_operations_safety_certification_gap_analysis#18", "trace:ab_pilot_swm_s0/learn_0006_operations_hubspot_ticket_escalation#30", "trace:ab_pilot_swm_s0/learn_0010_finance_wave_product_catalog#22", "trace:ab_pilot_swm_s0/learn_0011_marketing_analyst_briefing#16", "trace:ab_pilot_swm_s0/learn_0011_marketing_analyst_briefing#17", "trace:ab_pilot_swm_s0/learn_0011_marketing_analyst_briefing#18"]
evidence_for: ["ev:s-send-gmail-message-v1:0"]
evidence_against: ["ev:s-send-gmail-message-v1:1"]
tags: ["skill", "retired", "gmail.users.messages.send"]
owner: skills
payload_type: skills.record/1
payload_sha256: 898c53b64d23db5bf88a2057ceaa233d57588665ada407337ca31225163a5360
meta: {"name": "send_gmail_message", "repairs": 0, "route_default": "skip", "signature": "send_gmail_message(to: str, subject: str, body: str, from_addr: str | None = None, cc: list[str] | None = None, bcc: list[str] | None = None) -> dict", "skill_status": "retired", "uses_failed": 0, "uses_ok": 0, "version": 1}

Composes an RFC 2822 text/plain email (From/To/Cc/Bcc/Subject headers plus body), base64url-encodes it with the base64_encode tool, delivers it through the Gmail API (POST /gmail/v1/users/me/messages/send), then reads the sent message back with a GET and verifies it carries the SENT label. Use whenever an audit/summary/report email must actually be delivered via Gmail; takes the already-composed recipient, subject and body so the caller controls the content. Returns the sent message id, thread id, recipient, subject and labels.

Signature: send_gmail_message(to: str, subject: str, body: str, from_addr: str | None = None, cc: list[str] | None = None, bcc: list[str] | None = None) -> dict
Evidence: status retired; some effects cannot be read back (checked by request equivalence only)
Effects: tool:base64_encode, gmail.users.messages.send, gmail.users.messages.get

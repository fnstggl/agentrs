id: s-send-gmail-message-v2
kind: skill
status: confirmed
brief: skill send_gmail_message: Composes an RFC 2822 text/plain email (From/To/Cc/Bcc/Subject headers plus body), base64url-encodes it with the base64_encode tool, delivers it through the Gmail API (POST /gmail/v1/users/me/messages/send), then reads the sent message back (GET with format=full) a
derived_from: ["trace:ab_pilot_swm_s0/learn_0002_operations_safety_certification_gap_analysis#7", "trace:ab_pilot_swm_s0/learn_0002_operations_safety_certification_gap_analysis#16", "trace:ab_pilot_swm_s0/learn_0002_operations_safety_certification_gap_analysis#17", "trace:ab_pilot_swm_s0/learn_0002_operations_safety_certification_gap_analysis#18", "trace:ab_pilot_swm_s0/learn_0006_operations_hubspot_ticket_escalation#30", "trace:ab_pilot_swm_s0/learn_0010_finance_wave_product_catalog#22", "trace:ab_pilot_swm_s0/learn_0011_marketing_analyst_briefing#16", "trace:ab_pilot_swm_s0/learn_0011_marketing_analyst_briefing#17", "trace:ab_pilot_swm_s0/learn_0011_marketing_analyst_briefing#18"]
evidence_for: ["ev:s-send-gmail-message-v2:0", "ev:s-send-gmail-message-v2:1", "ev:s-send-gmail-message-v2:2", "ev:s-send-gmail-message-v2:3", "ev:s-send-gmail-message-v2:4"]
evidence_against: ["ev:s-send-gmail-message-v2:5", "ev:s-send-gmail-message-v2:6", "ev:s-send-gmail-message-v2:7"]
tags: ["skill", "admitted_L1", "gmail.users.messages.send"]
owner: skills
payload_type: skills.record/1
payload_sha256: cbfd90fc16a7a0c4bfda0e987d6dfc146a50d09350a6d17dcbfc7a0177b23b90
meta: {"name": "send_gmail_message", "repairs": 1, "route_default": "advise", "signature": "send_gmail_message(to: str, subject: str, body: str, from_addr: str | None = None, cc: list[str] | None = None, bcc: list[str] | None = None) -> dict", "skill_status": "admitted_L1", "uses_failed": 0, "uses_ok": 0, "version": 2}

Composes an RFC 2822 text/plain email (From/To/Cc/Bcc/Subject headers plus body), base64url-encodes it with the base64_encode tool, delivers it through the Gmail API (POST /gmail/v1/users/me/messages/send), then reads the sent message back (GET with format=full) and verifies the message id and, when present, the echoed Subject header match what was sent. Use whenever an audit/summary/report email must actually be delivered via Gmail; takes the already-composed recipient, subject and body so the caller controls the content. Returns the sent message id, thread id, recipient, subject and labels.

Signature: send_gmail_message(to: str, subject: str, body: str, from_addr: str | None = None, cc: list[str] | None = None, bcc: list[str] | None = None) -> dict
Evidence: status admitted_L1; replayed on its source instance (1 case(s)) with request equivalence; replayed on 3 other instance(s); effects verified by read-back
Effects: tool:base64_encode, gmail.users.messages.send, gmail.users.messages.get

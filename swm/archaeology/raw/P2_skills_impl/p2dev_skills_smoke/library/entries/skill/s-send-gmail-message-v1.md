id: s-send-gmail-message-v1
kind: skill
status: confirmed
brief: skill send_gmail_message: Builds an RFC 2822 MIME message from a recipient list, subject and plain-text (or HTML) body, base64url-encodes it with the base64_encode tool, and delivers it through the Gmail API messages.send endpoint on behalf of the given user (default 'me'). Returns the cre
derived_from: ["trace:ab_pilot_swm_s0/learn_0002_operations_safety_certification_gap_analysis#17", "trace:ab_pilot_swm_s0/learn_0002_operations_safety_certification_gap_analysis#18", "trace:ab_pilot_swm_s0/learn_0006_operations_hubspot_ticket_escalation#30", "trace:ab_pilot_swm_s0/learn_0010_finance_wave_product_catalog#22", "trace:ab_pilot_swm_s0/learn_0011_marketing_analyst_briefing#16", "trace:ab_pilot_swm_s0/learn_0011_marketing_analyst_briefing#17", "trace:ab_pilot_swm_s0/learn_0011_marketing_analyst_briefing#18"]
evidence_for: ["ev:s-send-gmail-message-v1:0", "ev:s-send-gmail-message-v1:1", "ev:s-send-gmail-message-v1:2", "ev:s-send-gmail-message-v1:3", "ev:s-send-gmail-message-v1:5", "ev:s-send-gmail-message-v1:6"]
evidence_against: ["ev:s-send-gmail-message-v1:4"]
tags: ["skill", "admitted_L2", "gmail.users.messages.send"]
owner: skills
payload_type: skills.record/1
payload_sha256: f16030462c6c8c33edb8de4a3de98f18e257e9c95c710e301ff50d531290f2ef
meta: {"name": "send_gmail_message", "repairs": 0, "route_default": "execute", "signature": "send_gmail_message(to: list[str], subject: str, body: str, cc: list[str] | None = None, bcc: list[str] | None = None, from_header: str | None = None, content_type: str = 'text/plain; charset=\"UTF-8\"', user_id: str = 'me') -> dict", "skill_status": "admitted_L2", "uses_failed": 0, "uses_ok": 0, "version": 1}

Builds an RFC 2822 MIME message from a recipient list, subject and plain-text (or HTML) body, base64url-encodes it with the base64_encode tool, and delivers it through the Gmail API messages.send endpoint on behalf of the given user (default 'me'). Returns the created Gmail message id and thread id together with the envelope that was sent, or raises if encoding or delivery fails. Use it whenever an audit/report summary has to be emailed to one or more people.

Signature: send_gmail_message(to: list[str], subject: str, body: str, cc: list[str] | None = None, bcc: list[str] | None = None, from_header: str | None = None, content_type: str = 'text/plain; charset="UTF-8"', user_id: str = 'me') -> dict
Evidence: status admitted_L2; replayed on its source instance (2 case(s)) with request equivalence; replayed on 2 other instance(s); effects verified by read-back
Effects: tool:base64_encode, gmail.users.messages.send

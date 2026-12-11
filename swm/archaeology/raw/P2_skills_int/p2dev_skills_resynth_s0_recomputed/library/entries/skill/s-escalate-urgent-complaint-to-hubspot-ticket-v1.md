id: s-escalate-urgent-complaint-to-hubspot-ticket-v1
kind: skill
status: retired
brief: skill escalate_urgent_complaint_to_hubspot_ticket: Reads the escalation guidelines spreadsheet from Drive, scans the Gmail inbox for un-replied emails whose subject contains one of the urgency keywords, opens the most recent qualifying message in full, screens it against the guideline rule
derived_from: ["trace:ab_pilot_swm_s0/learn_0006_operations_hubspot_ticket_escalation#0", "trace:ab_pilot_swm_s0/learn_0006_operations_hubspot_ticket_escalation#2", "trace:ab_pilot_swm_s0/learn_0006_operations_hubspot_ticket_escalation#3", "trace:ab_pilot_swm_s0/learn_0006_operations_hubspot_ticket_escalation#4", "trace:ab_pilot_swm_s0/learn_0006_operations_hubspot_ticket_escalation#7", "trace:ab_pilot_swm_s0/learn_0006_operations_hubspot_ticket_escalation#15", "trace:ab_pilot_swm_s0/learn_0006_operations_hubspot_ticket_escalation#24", "trace:ab_pilot_swm_s0/learn_0006_operations_hubspot_ticket_escalation#26"]
evidence_for: ["ev:s-escalate-urgent-complaint-to-hubspot-ticket-v1:0"]
evidence_against: ["ev:s-escalate-urgent-complaint-to-hubspot-ticket-v1:1"]
tags: ["skill", "candidate", "hubspot.crm.tickets.create"]
owner: skills
payload_type: skills.record/1
payload_sha256: f7846f1df252840fbd03147b49178df82fc1f980166e59581f6e10505975d32c
meta: {"name": "escalate_urgent_complaint_to_hubspot_ticket", "repairs": 0, "route_default": "skip", "signature": "escalate_urgent_complaint_to_hubspot_ticket(subject_keywords: list[str] | None = None, priority: str = 'HIGH', rules_spreadsheet_name: str = 'Escalation Configuration', rules_range: str = 'A1:Z200', max_messages: int = 100, max_candidates: int = 12) -> dict", "skill_status": "candidate", "uses_failed": 0, "uses_ok": 0, "version": 1}

Reads the escalation guidelines spreadsheet from Drive, scans the Gmail inbox for un-replied emails whose subject contains one of the urgency keywords, opens the most recent qualifying message in full, screens it against the guideline rules (synthetic/monitoring sender exclusion, retraction language, account suspension), looks up internal inbox messages about the customer's domain to pull any incident bridge number and any cost impact quoted in the customer's message, and then creates a HIGH-priority HubSpot support ticket whose subject is the customer's subject verbatim and whose description carries the customer email, company/domain, cost impact, incident bridge and the full customer message. Reads the ticket list back to confirm the ticket exists and returns a small summary (ticket id, subject, customer email/domain, cost impact, incident id, emails reviewed).

Signature: escalate_urgent_complaint_to_hubspot_ticket(subject_keywords: list[str] | None = None, priority: str = 'HIGH', rules_spreadsheet_name: str = 'Escalation Configuration', rules_range: str = 'A1:Z200', max_messages: int = 100, max_candidates: int = 12) -> dict
Evidence: status candidate; some effects cannot be read back (checked by request equivalence only)
Effects: gmail.users.messages.list, gmail.users.messages.list, google_drive.files.list, sheets.spreadsheets.values.get, gmail.users.messages.get, gmail.users.messages.get, gmail.users.messages.list, gmail.users.messages.get, hubspot.crm.tickets.create, hubspot.crm.tickets.list

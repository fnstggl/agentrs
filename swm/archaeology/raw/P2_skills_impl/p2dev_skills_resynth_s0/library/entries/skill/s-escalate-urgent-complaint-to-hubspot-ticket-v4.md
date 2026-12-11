id: s-escalate-urgent-complaint-to-hubspot-ticket-v4
kind: skill
status: retired
brief: skill escalate_urgent_complaint_to_hubspot_ticket: Reads escalation guidelines from Drive, finds unreplied urgent Gmail messages, screens them against guideline exclusions/retractions parsed from all guideline cells, extracts cost impact and incident bridge from related internal messages,
derived_from: ["trace:ab_pilot_swm_s0/learn_0006_operations_hubspot_ticket_escalation#0", "trace:ab_pilot_swm_s0/learn_0006_operations_hubspot_ticket_escalation#2", "trace:ab_pilot_swm_s0/learn_0006_operations_hubspot_ticket_escalation#3", "trace:ab_pilot_swm_s0/learn_0006_operations_hubspot_ticket_escalation#4", "trace:ab_pilot_swm_s0/learn_0006_operations_hubspot_ticket_escalation#7", "trace:ab_pilot_swm_s0/learn_0006_operations_hubspot_ticket_escalation#15", "trace:ab_pilot_swm_s0/learn_0006_operations_hubspot_ticket_escalation#24", "trace:ab_pilot_swm_s0/learn_0006_operations_hubspot_ticket_escalation#26"]
evidence_for: ["ev:s-escalate-urgent-complaint-to-hubspot-ticket-v4:0"]
evidence_against: ["ev:s-escalate-urgent-complaint-to-hubspot-ticket-v4:1"]
tags: ["skill", "candidate", "hubspot.crm.tickets.create"]
owner: skills
payload_type: skills.record/1
payload_sha256: d470ff4eb156f04d218c4ffa90cbbb09f7bf9d81cdb202100541e9433ba67f32
meta: {"name": "escalate_urgent_complaint_to_hubspot_ticket", "repairs": 1, "route_default": "skip", "signature": "escalate_urgent_complaint_to_hubspot_ticket(subject_keywords: list[str] | None = None, priority: str = 'HIGH', rules_spreadsheet_name: str = '', rules_range: str = 'A1:Z200', max_messages: int = 100, max_candidates: int = 12, incident_label: str = 'Incident') -> dict", "skill_status": "candidate", "uses_failed": 0, "uses_ok": 0, "version": 4}

Reads escalation guidelines from Drive, finds unreplied urgent Gmail messages, screens them against guideline exclusions/retractions parsed from all guideline cells, extracts cost impact and incident bridge from related internal messages, creates a high-priority HubSpot ticket, and reads the ticket list back to confirm creation.

Signature: escalate_urgent_complaint_to_hubspot_ticket(subject_keywords: list[str] | None = None, priority: str = 'HIGH', rules_spreadsheet_name: str = '', rules_range: str = 'A1:Z200', max_messages: int = 100, max_candidates: int = 12, incident_label: str = 'Incident') -> dict
Evidence: status candidate; some effects cannot be read back (checked by request equivalence only)
Effects: gmail.users.messages.list, gmail.users.messages.list, google_drive.files.list, sheets.spreadsheets.values.get, gmail.users.messages.get, gmail.users.messages.get, gmail.users.messages.list, gmail.users.messages.get, hubspot.crm.tickets.create, hubspot.crm.tickets.list

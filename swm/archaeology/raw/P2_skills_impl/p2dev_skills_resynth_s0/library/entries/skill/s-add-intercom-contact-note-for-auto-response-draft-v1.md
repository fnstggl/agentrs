id: s-add-intercom-contact-note-for-auto-response-draft-v1
kind: skill
status: confirmed
brief: skill add_intercom_contact_note_for_auto_response_draft: Adds an internal Intercom contact note recording that an auto-response draft was created for a conversation. Use after the draft is created, passing the contact id, conversation title, matched template name, contact display name/emai
derived_from: ["trace:ab_pilot_swm_s0/learn_0012_support_intercom_auto_response_drafts#0", "trace:ab_pilot_swm_s0/learn_0012_support_intercom_auto_response_drafts#4", "trace:ab_pilot_swm_s0/learn_0012_support_intercom_auto_response_drafts#15"]
evidence_for: ["ev:s-add-intercom-contact-note-for-auto-response-draft-v1:0", "ev:s-add-intercom-contact-note-for-auto-response-draft-v1:1"]
tags: ["skill", "admitted_L1", "intercom.contacts.addNote"]
owner: skills
payload_type: skills.record/1
payload_sha256: 976de211fa80cb8f32cf4ab6c3f60f9472a59f0cb17aa7be0de9f459ff308ba3
meta: {"name": "add_intercom_contact_note_for_auto_response_draft", "repairs": 0, "route_default": "advise", "signature": "add_intercom_contact_note_for_auto_response_draft(contact_id: str, conversation_title: str, template_name: str, contact_name: str, batch_reference: str, contact_email: str | None = None) -> dict", "skill_status": "admitted_L1", "uses_failed": 0, "uses_ok": 0, "version": 1}

Adds an internal Intercom contact note recording that an auto-response draft was created for a conversation. Use after the draft is created, passing the contact id, conversation title, matched template name, contact display name/email, and the Batch_Reference verbatim. Returns a summary with the created note id, contact id, conversation title, template name, batch reference, and a count of notes created.

Signature: add_intercom_contact_note_for_auto_response_draft(contact_id: str, conversation_title: str, template_name: str, contact_name: str, batch_reference: str, contact_email: str | None = None) -> dict
Evidence: status admitted_L1; replayed on its source instance (1 case(s)) with request equivalence; some effects cannot be read back (checked by request equivalence only)
Effects: intercom.contacts.addNote

id: s-add-contact-to-campaign-v2
kind: skill
status: confirmed
brief: skill add_contact_to_campaign: Verifies a Salesforce campaign and a contact against campaign-eligibility and outreach-compliance rules, then creates the CampaignMember link and reads it back. The campaign must exist and not be inactive. The contact must exist, have a director-level-or-abov
derived_from: ["trace:ab_pilot_swm_s0/learn_0009_sales_add_contact_to_campaign#0", "trace:ab_pilot_swm_s0/learn_0009_sales_add_contact_to_campaign#4", "trace:ab_pilot_swm_s0/learn_0009_sales_add_contact_to_campaign#7", "trace:ab_pilot_swm_s0/learn_0009_sales_add_contact_to_campaign#10", "trace:ab_pilot_swm_s0/learn_0009_sales_add_contact_to_campaign#35"]
evidence_for: ["ev:s-add-contact-to-campaign-v2:0", "ev:s-add-contact-to-campaign-v2:1"]
tags: ["skill", "admitted_L1", "salesforce.sobjects.campaignMember.create"]
owner: skills
payload_type: skills.record/1
payload_sha256: 501ad20309ef4a975281c0fe46c8b73ebd80d0b4eefe030a69060c5ad8e8e847
meta: {"name": "add_contact_to_campaign", "repairs": 1, "route_default": "advise", "signature": "add_contact_to_campaign(campaign_id: str, contact_id: str, status: str | None = None, senior_title_keywords: list[str] | None = None, blocked_description_keywords: list[str] | None = None) -> dict", "skill_status": "admitted_L1", "uses_failed": 0, "uses_ok": 0, "version": 2}

Verifies a Salesforce campaign and a contact against campaign-eligibility and outreach-compliance rules, then creates the CampaignMember link and reads it back. The campaign must exist and not be inactive. The contact must exist, have a director-level-or-above Title keyword match (caller-overridable list), and a Description free of opt-out or legal-hold markers (caller-overridable list). A duplicate contact+campaign membership is refused and the existing member is returned. On creation, the new CampaignMember is re-queried by Id to confirm CampaignId/ContactId/Status. Returns a JSON summary with created, member_id, campaign/contact ids and names, and status. The status argument must be supplied as a non-empty CampaignMember status string.

Signature: add_contact_to_campaign(campaign_id: str, contact_id: str, status: str | None = None, senior_title_keywords: list[str] | None = None, blocked_description_keywords: list[str] | None = None) -> dict
Evidence: status admitted_L1; replayed on its source instance (1 case(s)) with request equivalence; some effects cannot be read back (checked by request equivalence only)
Effects: salesforce.query, salesforce.query, salesforce.query, salesforce.sobjects.campaignMember.create, salesforce.query

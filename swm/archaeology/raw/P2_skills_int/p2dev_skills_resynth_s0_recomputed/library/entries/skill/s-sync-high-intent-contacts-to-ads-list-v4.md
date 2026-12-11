id: s-sync-high-intent-contacts-to-ads-list-v4
kind: skill
status: retired
brief: skill sync_high_intent_contacts_to_ads_list: Syncs high-intent CRM contacts into a Google Ads customer-match user list. Resolves the target user list by name (or uses a supplied list id), pages through HubSpot contacts, keeps only those whose lead score meets a threshold, drops anyone who
derived_from: ["trace:ab_pilot_swm_s0/learn_0005_marketing_google_ads_high_intent_list_from_hubspot#0", "trace:ab_pilot_swm_s0/learn_0005_marketing_google_ads_high_intent_list_from_hubspot#1", "trace:ab_pilot_swm_s0/learn_0005_marketing_google_ads_high_intent_list_from_hubspot#6", "trace:ab_pilot_swm_s0/learn_0005_marketing_google_ads_high_intent_list_from_hubspot#14"]
evidence_for: ["ev:s-sync-high-intent-contacts-to-ads-list-v4:0"]
evidence_against: ["ev:s-sync-high-intent-contacts-to-ads-list-v4:1"]
tags: ["skill", "candidate", "google_ads.offlineUserDataJobs.addOperations"]
owner: skills
payload_type: skills.record/1
payload_sha256: 6df91647d9330628daf4725bc8f1679540c3a8bea72532fee032b6e68e73ad51
meta: {"name": "sync_high_intent_contacts_to_ads_list", "repairs": 1, "route_default": "skip", "signature": "sync_high_intent_contacts_to_ads_list(customer_id: str, list_name: str, min_lead_score: int = 80, exclusion_keywords: list[str] | None = None, list_id: str | None = None, page_size: int = 100, max_contacts: int = 1000) -> dict", "skill_status": "candidate", "uses_failed": 0, "uses_ok": 0, "version": 4}

Syncs high-intent CRM contacts into a Google Ads customer-match user list. Resolves the target user list by name (or uses a supplied list id), pages through HubSpot contacts, keeps only those whose lead score meets a threshold, drops anyone who opted out of marketing or is flagged non-marketable, drops contacts whose notes carry any of the supplied exclusion keywords, and de-duplicates by email. It then finds the offline user data job already attached to that user list (normalising list ids to their resource-name tail, trying several search queries and honouring jobs whose metadata omits the user list) and enqueues one create operation per qualifying email with enablePartialFailure; only when the list has no job at all does it create (and run) a fresh job. Returns the resolved list id, the job id used, the emails added, and per-reason skip counts.

Signature: sync_high_intent_contacts_to_ads_list(customer_id: str, list_name: str, min_lead_score: int = 80, exclusion_keywords: list[str] | None = None, list_id: str | None = None, page_size: int = 100, max_contacts: int = 1000) -> dict
Evidence: status candidate; some effects cannot be read back (checked by request equivalence only)
Effects: google_ads.googleAds.search, hubspot.crm.contacts.list, google_ads.googleAds.search, google_ads.offlineUserDataJobs.create, google_ads.offlineUserDataJobs.addOperations, google_ads.offlineUserDataJobs.run

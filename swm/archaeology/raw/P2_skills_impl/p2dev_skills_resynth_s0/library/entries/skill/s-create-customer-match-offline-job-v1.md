id: s-create-customer-match-offline-job-v1
kind: skill
status: confirmed
brief: skill create_customer_match_offline_job: Instantiates a Google Ads CUSTOMER_MATCH_USER_LIST offline user data job for an existing customer match user list, so that member add/remove operations can subsequently be queued and executed. It resolves the target list's resource name at run time
derived_from: ["trace:ab_pilot_swm_s0/learn_0005_marketing_google_ads_high_intent_list_from_hubspot#0", "trace:ab_pilot_swm_s0/learn_0005_marketing_google_ads_high_intent_list_from_hubspot#1", "trace:ab_pilot_swm_s0/learn_0005_marketing_google_ads_high_intent_list_from_hubspot#3", "trace:ab_pilot_swm_s0/learn_0005_marketing_google_ads_high_intent_list_from_hubspot#11", "trace:ab_pilot_swm_s0/learn_0005_marketing_google_ads_high_intent_list_from_hubspot#13"]
evidence_for: ["ev:s-create-customer-match-offline-job-v1:0", "ev:s-create-customer-match-offline-job-v1:1"]
tags: ["skill", "admitted_L1", "google_ads.offlineUserDataJobs.create"]
owner: skills
payload_type: skills.record/1
payload_sha256: 357815ce1ca852c016d8255d1e5c4dc9bb3790abb958f63680f16250b8f53153
meta: {"name": "create_customer_match_offline_job", "repairs": 0, "route_default": "advise", "signature": "create_customer_match_offline_job(customer_id: str, list_name: str, list_id: str | None = None) -> dict", "skill_status": "admitted_L1", "uses_failed": 0, "uses_ok": 0, "version": 1}

Instantiates a Google Ads CUSTOMER_MATCH_USER_LIST offline user data job for an existing customer match user list, so that member add/remove operations can subsequently be queued and executed. It resolves the target list's resource name at run time by running a GAQL user_list query on the given account (matching by list name, or using an explicit list id when supplied), then POSTs the job creation request. Use it as the first step of any HubSpot/CRM-to-Google-Ads audience sync. Returns a small summary with the customer id, the resolved user list resource name, and the created offline user data job resource name.

Signature: create_customer_match_offline_job(customer_id: str, list_name: str, list_id: str | None = None) -> dict
Evidence: status admitted_L1; replayed on its source instance (1 case(s)) with request equivalence; some effects cannot be read back (checked by request equivalence only)
Effects: google_ads.googleAds.search, google_ads.offlineUserDataJobs.create

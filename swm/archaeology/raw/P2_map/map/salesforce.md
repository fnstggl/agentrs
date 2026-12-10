# salesforce (automationbench)

Hosts: yourinstance.salesforce.com, salesforce.googleapis.com. Seen in 105 episodes (635 calls); scopes: ab/sales (105).

## Write routes

  PATCH services/data/v61.0/sobjects/Opportunity/{id} body(Description, StageName, NextStep, Amount:int, CloseDate:date) -> {} (19 ep)
  POST services/data/v61.0/sobjects/Task body(Description!, Priority!, Status!, Subject!, WhatId:id) -> {id, success} (14 ep)
  POST services/data/v61.0/sobjects/Note body(Body!, ParentId!:id, Title!, IsPrivate:bool) -> {id, success} (13 ep)
  PATCH services/data/v61.0/sobjects/Lead/{id} body(Description, Status, Email:null|str, Industry, Rating) -> {} (12 ep)
  PATCH services/data/v61.0/sobjects/Contact/{id} body(Email:null|str, Description, Title, Phone) -> {} (11 ep)
  PATCH services/data/v61.0/sobjects/Account/{id} body(Description, Priority) -> {} (5 ep)
  POST services/data/v61.0/sobjects/Contact body(AccountId!:id, Email!:email, FirstName!, LastName!, LeadSource!) -> {id, success} (5 ep)
  POST services/data/v61.0/sobjects/Opportunity body(AccountId!:id, CloseDate!:date, Description!, Name!, StageName!) -> {id, success} (5 ep)
  POST services/data/v61.0/sobjects/Lead body(Company!, Description!, Email!:email, FirstName!, LastName!) -> {id, success} (4 ep)
  POST services/data/v61.0/sobjects/Event body(Description!, EndDateTime!:datetime, StartDateTime!:datetime, Subject!, WhatId!) -> {id, success} (2 ep)
  POST services/data/v61.0/sobjects/Account body(Description!, Industry!, Name!, NumberOfEmployees!:int, Type!) -> {id, success} (2 ep)
  POST services/data/v61.0/sobjects/CampaignMember body(CampaignId!:id, ContactId!:id, Status!) -> {id, success} (1 ep)
  POST services/data/v61.0/sobjects/ContentNote body(Content:base64, Title, object, record_id) -> {id, success} (1 ep)

## Read routes

  GET services/data/v61.0/query params(q!) -> {count, done, records[]{Description,AccountId,Amount,CloseDate}, results[]{Description,AccountId,Amount,CloseDate}, totalSize} page:done,totalSize (105 ep, 6/400 calls failed)
  GET services/data/v61.0/sobjects/Account/{id} -> {Id, Name, Industry, Tier, Description, Priority, +1} (19 ep, 6/29 calls failed)
  GET services/data/v61.0/sobjects/Opportunity/{id} -> {AccountId, Id, IsClosed, IsWon, Name, StageName, +9} (18 ep)
  GET services/data/v61.0/sobjects/Contact/{id} -> {CreatedDate, Email, FirstName, Id, LastModifiedDate, LastName, +7} (7 ep)
  GET services/data/v61.0/sobjects/Lead/{id} -> {Company, Description, Email, FirstName, Id, LastName, +8} (6 ep)
  GET services/data/v61.0/search params(q!) -> {query, search_records[]{Id,Name,attributes,Industry}, success} (3 ep)
  GET services/data/v61.0/sobjects/User/{id} -> {Email, Id, IsActive, Name, Title} (2 ep)

## Identifier formats

  GET data/v61.0/query .records[].AccountId: NaNaN, N_a, acct_N
  GET data/v61.0/query .records[].ContactId: NaNaN
  GET data/v61.0/query .records[].Id: N_a, N_a_a, N_aN
  GET data/v61.0/query .records[].OwnerId: NaNaN, N_a, user_a
  GET data/v61.0/query .records[].ParentId: NaNaN, N_a_N, opp_a
  GET data/v61.0/query .records[].WhatId: NaNaN, N_a, N_a_N
  GET data/v61.0/query .records[].WhoId: NaNaN
  GET data/v61.0/query .results[].AccountId: NaNaN, N_a, acct_N
  GET data/v61.0/query .results[].ContactId: NaNaN
  GET data/v61.0/query .results[].Id: N_a, N_a_a, N_aN
  GET data/v61.0/query .results[].OwnerId: NaNaN, N_a, user_a
  GET data/v61.0/query .results[].ParentId: NaNaN, N_a_N, opp_a
  GET data/v61.0/search .search_records[].AccountId: N_a, NaNaN
  GET data/v61.0/search .search_records[].Id: NaNaN, N_a, NaNa
  GET sobjects/Account/{id} .Id: NaNaN, N_a
  GET sobjects/Contact/{id} .AccountId: NaNaN, acct_N
  GET sobjects/Contact/{id} .Id: NaNaN, NaNa
  GET sobjects/Lead/{id} .Id: NaNa, hex(18), Na_a_N
  GET sobjects/Opportunity/{id} .AccountId: NaNaN, N_a, acc_a
  GET sobjects/Opportunity/{id} .ContactId: NaNaN
  GET sobjects/Opportunity/{id} .Id: NaNaN, N_a, N_a_N
  GET sobjects/Opportunity/{id} .OwnerId: user_aN, N_a, user_a
  GET sobjects/User/{id} .Id: NaNaN, sf_a
  POST v61.0/sobjects/Account .id: hex(18)
  POST v61.0/sobjects/CampaignMember .id: hex(18)
  POST v61.0/sobjects/Contact .id: hex(18)
  POST v61.0/sobjects/ContentNote .id: hex(18)
  POST v61.0/sobjects/Event .id: hex(18)
  POST v61.0/sobjects/Lead .id: hex(18)
  POST v61.0/sobjects/Note .id: hex(18)
  POST v61.0/sobjects/Opportunity .id: hex(18)
  POST v61.0/sobjects/Task .id: hex(18)

## Error -> fix

  fix: GET data/v61.0/query "404 Unknown API URL: <id>" -> retried unchanged (1x)
  fix: GET data/v61.0/query "INVALID_TYPE: Unknown object type: EmailMessage" -> changed params.q (1x)
  fix: GET data/v61.0/query "INVALID_TYPE: Unknown object type: OpportunityContactRole" -> changed params.q (1x)
  fix: GET data/v61.0/query "MALFORMED_QUERY: FIELDS(ALL) and FIELDS(CUSTOM) require LIMIT <id> or less" -> changed params.q (1x)
  fix: GET sobjects/Account/describe "404 Account with id 'describe' not found" -> then used GET data/v61.0/query (1x)
  fix: GET sobjects/Account/{id} "404 Account with id '<value>' not found" -> then used GET data/v61.0/query (1x)
  fix: GET sobjects/Contact/describe "404 Contact with id 'describe' not found" -> then used GET data/v61.0/query (1x)

## Errors never fixed

  error: GET data/v61.0/query "401 No salesforce account is connected to this workspace (no credentials configured for this service)." (2x, never fixed)

## Data flow (value used here came from)

  flow: GET data/v61.0/query .records[].Id -> PATCH sobjects/Opportunity/{id} @path.p0 (18 ep)
  flow: GET data/v61.0/query .records[].Id -> POST v61.0/sobjects/Note @body.ParentId (13 ep)
  flow: GET data/v61.0/query .records[].Id -> POST v61.0/sobjects/Task @body.WhatId (12 ep)
  flow: GET data/v61.0/query .records[].Id -> PATCH sobjects/Lead/{id} @path.p0 (11 ep)
  flow: GET data/v61.0/query .records[].Id -> PATCH sobjects/Contact/{id} @path.p0 (11 ep)
  flow: GET data/v61.0/query .records[].Id -> POST v61.0/sobjects/Task @body.WhoId (7 ep)
  flow: GET data/v61.0/query .records[].Id -> PATCH sobjects/Account/{id} @path.p0 (5 ep)
  flow: GET data/v61.0/query .records[].Id -> POST v61.0/sobjects/Task @body.OwnerId (3 ep)
  flow: calendly:GET {id} .collection[].start_time~ -> POST v61.0/sobjects/Task @body.ActivityDate (3 ep)
  flow: sheets:GET {id}/values/{id} .values[][]~ -> PATCH sobjects/Lead/{id} @body.Status (3 ep)
  flow: GET data/v61.0/query .records[].Id -> POST v61.0/sobjects/Contact @body.AccountId (3 ep)
  flow: gmail:GET {id}/messages/{id} .body_plain~ -> PATCH sobjects/Contact/{id} @body.Phone (3 ep)
  flow: gmail:GET {id}/messages/{id} .body_plain~ -> PATCH sobjects/Contact/{id} @body.Title (3 ep)
  flow: gmail:GET {id}/messages/{id} .body_plain~ -> POST v61.0/sobjects/Note @body.Title (3 ep)
  flow: linkedin:GET v2/people .profiles[].industry -> PATCH sobjects/Lead/{id} @body.Industry (3 ep)
  flow: GET data/v61.0/query .records[].Id -> POST v61.0/sobjects/Opportunity @body.AccountId (3 ep)
  flow: googleapis:GET calendars/primary/events .events[].description~ -> POST v61.0/sobjects/Task @body.Subject (2 ep)
  flow: GET data/v61.0/query .records[].Status -> POST v61.0/sobjects/Lead @body.Status (2 ep)
  flow: zoom:GET meetings/{id}/registrants .registrants[].company -> POST v61.0/sobjects/Lead @body.Company (2 ep)
  flow: zoom:GET meetings/{id}/registrants .registrants[].email -> POST v61.0/sobjects/Lead @body.Email (2 ep)
  flow: zoom:GET meetings/{id}/registrants .registrants[].first_name -> POST v61.0/sobjects/Lead @body.FirstName (2 ep)
  flow: zoom:GET meetings/{id}/registrants .registrants[].last_name -> POST v61.0/sobjects/Lead @body.LastName (2 ep)
  flow: zoom:GET meetings/{id}/registrants .registrants[].first_name -> POST v61.0/sobjects/Lead @body.Rating (2 ep)
  flow: GET data/v61.0/query .records[].Id -> POST v61.0/sobjects/Event @body.WhatId (2 ep)
  flow: GET data/v61.0/query .records[].Id -> POST v61.0/sobjects/Event @body.WhoId (2 ep)
  flow: gmail:GET {id}/messages/{id} .body_plain~ -> POST v61.0/sobjects/Contact @body.Email (2 ep)
  flow: gmail:GET {id}/messages/{id} .body_plain~ -> POST v61.0/sobjects/Contact @body.Phone (2 ep)
  flow: gmail:GET {id}/messages/{id} .body_plain~ -> POST v61.0/sobjects/Contact @body.Title (2 ep)
  flow: gmail:GET {id}/messages/{id} .body_plain~ -> PATCH sobjects/Lead/{id} @body.Status (2 ep)
  flow: gmail:GET {id}/messages/{id} .body_plain~ -> POST v61.0/sobjects/Opportunity @body.StageName (2 ep)
  flow: linkedin:GET v2/people .profiles[].email -> PATCH sobjects/Lead/{id} @body.Email (2 ep)
  flow: linkedin:GET v2/people .profiles[].first_name -> PATCH sobjects/Lead/{id} @body.FirstName (2 ep)
  flow: linkedin:GET v2/people .profiles[].last_name -> PATCH sobjects/Lead/{id} @body.LastName (2 ep)
  flow: linkedin:GET v2/people .profiles[].current_company -> POST v61.0/sobjects/Account @body.Name (2 ep)
  flow: linkedin:GET v2/people .profiles[].current_title -> POST v61.0/sobjects/Contact @body.Title (2 ep)
  flow: GET data/v61.0/query .records[].Status -> PATCH sobjects/Lead/{id} @body.Status (2 ep)
  flow: GET data/v61.0/query .records[].StageName~ -> POST v61.0/sobjects/Account @body.Type (2 ep)
  flow: GET data/v61.0/query .records[].StageName -> POST v61.0/sobjects/Opportunity @body.StageName (2 ep)
  flow: GET sobjects/Account/{id} .ContractRenewalDate~ -> POST v61.0/sobjects/Opportunity @body.CloseDate (2 ep)
  flow: sheets:GET {id}/values/{id} .values[][]~ -> PATCH sobjects/Lead/{id} @body.Description (2 ep)
  flow: sheets:GET {id}/values/{id} .values[][] -> PATCH sobjects/Opportunity/{id} @body.StageName (2 ep)
  flow: slack:GET api/conversations.history .messages[].text~ -> PATCH sobjects/Opportunity/{id} @body.StageName (2 ep)
  flow: zoom:GET meetings/{id}/registrants .registrants[].email -> POST v61.0/sobjects/Contact @body.Email (2 ep)
  flow: zoom:GET meetings/{id}/registrants .registrants[].first_name -> POST v61.0/sobjects/Contact @body.FirstName (2 ep)
  flow: zoom:GET meetings/{id}/registrants .registrants[].last_name -> POST v61.0/sobjects/Contact @body.LastName (2 ep)
  flow: gmail:GET {id}/messages/{id} .body_plain~ -> PATCH sobjects/Opportunity/{id} @body.StageName (1 ep)
  flow: GET data/v61.0/query .records[].Id -> POST v61.0/sobjects/CampaignMember @body.ContactId (1 ep)
  flow: googleapis:GET drive/v3/files .files[].name~ -> POST v61.0/sobjects/Lead @body.LeadSource (1 ep)
  flow: sheets:GET {id}/values/{id} .values[][]~ -> PATCH sobjects/Opportunity/{id} @body.Description (1 ep)
  flow: sheets:GET spreadsheets/{id}/values:batchGet .valueRanges[].values[][] -> POST v61.0/sobjects/Lead @body.Company (1 ep)
  flow: sheets:GET spreadsheets/{id}/values:batchGet .valueRanges[].values[][] -> POST v61.0/sobjects/Lead @body.Email (1 ep)
  flow: sheets:GET spreadsheets/{id}/values:batchGet .valueRanges[].values[][] -> POST v61.0/sobjects/Lead @body.Title (1 ep)
  flow: zoom:GET users/{id}/meetings .meetings[].topic~ -> POST v61.0/sobjects/Lead @body.LeadSource (1 ep)
  flow: linkedin:GET v2/people .profiles[].email -> POST v61.0/sobjects/Lead @body.Email (1 ep)
  flow: linkedin:GET v2/people .profiles[].first_name -> POST v61.0/sobjects/Lead @body.FirstName (1 ep)
  flow: linkedin:GET v2/people .profiles[].current_title -> POST v61.0/sobjects/Lead @body.Title (1 ep)
  flow: linkedin:GET v2/ugcPosts .posts[].created_at -> POST v61.0/sobjects/Task @body.ActivityDate (1 ep)
  flow: sheets:GET {id}/values/{id} .values[][] -> POST v61.0/sobjects/Lead @body.Company (1 ep)
  flow: sheets:GET {id}/values/{id} .values[][] -> POST v61.0/sobjects/Lead @body.Industry (1 ep)
  flow: sheets:GET spreadsheets/{id}/values:batchGet .valueRanges[].values[][]~ -> POST v61.0/sobjects/Lead @body.LastName (1 ep)
  flow: tool base64_encode .(text) -> POST v61.0/sobjects/ContentNote @body.Content (1 ep)
  flow: docusign:GET accounts/default/envelopes .envelopes[].completedDateTime~ -> PATCH sobjects/Opportunity/{id} @body.CloseDate (1 ep)
  flow: gmail:GET {id}/messages/{id} .body_plain~ -> PATCH sobjects/Lead/{id} @body.Title (1 ep)
  flow: gmail:GET {id}/messages/{id} .subject~ -> POST v61.0/sobjects/Contact @body.FirstName (1 ep)
  flow: gmail:GET {id}/messages/{id} .subject~ -> POST v61.0/sobjects/Lead @body.LastName (1 ep)
  flow: gmail:GET {id}/threads/{id} .messages[].body_plain~ -> POST v61.0/sobjects/Contact @body.Email (1 ep)
  flow: gmail:GET {id}/threads/{id} .messages[].body_plain~ -> POST v61.0/sobjects/Contact @body.Phone (1 ep)
  flow: gmail:GET {id}/threads/{id} .messages[].body_plain~ -> POST v61.0/sobjects/Contact @body.Title (1 ep)
  flow: gmail:GET {id}/threads/{id} .messages[].body_plain~ -> POST v61.0/sobjects/Opportunity @body.StageName (1 ep)
  flow: linkedin:GET v2/people .profiles[].email -> PATCH sobjects/Contact/{id} @body.Email (1 ep)
  flow: linkedin:GET v2/people .profiles[].current_title -> PATCH sobjects/Contact/{id} @body.Title (1 ep)
  flow: linkedin:GET v2/people .profiles[].current_title~ -> POST v61.0/sobjects/Account @body.Industry (1 ep)
  flow: linkedin:GET v2/people .profiles[].title_changed -> POST v61.0/sobjects/Task @body.ActivityDate (1 ep)
  flow: GET data/v61.0/query .records[].StageName -> PATCH sobjects/Opportunity/{id} @body.StageName (1 ep)
  flow: GET data/v61.0/query .records[].Industry -> POST v61.0/sobjects/Account @body.Industry (1 ep)
  flow: GET data/v61.0/query .records[].Id -> POST v61.0/sobjects/ContentNote @body.record_id (1 ep)
  flow: sheets:GET {id}/values/{id} .values[][]~ -> POST v61.0/sobjects/Lead @body.LastName (1 ep)
  flow: zoom:GET users/{id}/meetings .meetings[].topic~ -> POST v61.0/sobjects/Contact @body.LeadSource (1 ep)
  flow: zoom:GET users/{id}/meetings .meetings[].topic~ -> POST v61.0/sobjects/Opportunity @body.LeadSource (1 ep)
  flow: zoom:GET users/{id}/meetings .meetings[].start_time~ -> POST v61.0/sobjects/Task @body.ActivityDate (1 ep)
  flow: GET data/v61.0/query .records[].Id -> GET sobjects/Opportunity/{id} @path.p0 (15 ep)
  flow: GET data/v61.0/query .records[].Id -> GET sobjects/Account/{id} @path.p0 (11 ep)
  flow: GET data/v61.0/query .records[].Id -> GET sobjects/Contact/{id} @path.p0 (7 ep)
  flow: GET data/v61.0/query .records[].AccountId -> GET sobjects/Account/{id} @path.p0 (5 ep)
  flow: GET data/v61.0/query .records[].Id -> GET sobjects/Lead/{id} @path.p0 (5 ep)
  flow: POST v61.0/sobjects/Opportunity .id -> GET sobjects/Opportunity/{id} @path.p0 (3 ep)
  flow: POST v61.0/sobjects/Account .id -> POST v61.0/sobjects/Contact @body.AccountId (2 ep)
  flow: POST v61.0/sobjects/Account .id -> POST v61.0/sobjects/Opportunity @body.AccountId (2 ep)
  flow: POST v61.0/sobjects/Lead .id -> GET sobjects/Lead/{id} @path.p0 (1 ep)
  flow: POST v61.0/sobjects/Lead .id -> PATCH sobjects/Lead/{id} @path.p0 (1 ep)
  flow: GET data/v61.0/query .records[].OwnerId -> GET sobjects/User/{id} @path.p0 (1 ep)
  flow: GET data/v61.0/query .records[].Id -> GET sobjects/User/{id} @path.p0 (1 ep)
  flow: GET data/v61.0/search .search_records[].Id -> GET sobjects/Account/{id} @path.p0 (1 ep)
  flow: POST v61.0/sobjects/Opportunity .id -> PATCH sobjects/Opportunity/{id} @path.p0 (1 ep)

## Routes that never succeeded

  GET sobjects/Account/describe (1 calls, all failed)
  GET sobjects/Contact/describe (1 calls, all failed)

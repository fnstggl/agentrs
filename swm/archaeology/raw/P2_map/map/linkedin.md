# linkedin (automationbench)

Hosts: api.linkedin.com. Seen in 21 episodes (107 calls); scopes: ab/sales (21).

## Write routes

  POST v2/invitations body(message!, profile_url:url, invitee) -> {id, invitation_id, invitation_type, message, profile_url, recipient_profile_url, +4} (7 ep)
  POST v2/messages body(profile_id, subject, text) -> {message, success} (1 ep)

## Read routes

  GET v2/people params(count:int, keywords, company, title, location) -> {count, profiles[]{connections_count,current_company,education,experiences}, success} (20 ep)
  GET v2/people/{id} -> {profile, success} (10 ep, 1/13 calls failed)
  GET v2/organizations params(name, role_type) -> {companies[]{admin_ids,follower_count,id,is_verified}, success, total_count} (6 ep)
  GET v2/connections params(count!:int, q, keywords) -> {elements[]{to}, paging} page:paging.total (5 ep)
  GET v2/ugcPosts params(q, author:id, sortBy) -> {count, posts[]{author_id,author_type,comments,comments_count}, success} (4 ep)
  GET v2/organizations/{id} params(company_id:id) -> {company, success} (4 ep)
  GET v2/me -> {headline, id, localizedFirstName, localizedLastName, location, phone, +4} (3 ep)

## Identifier formats

  GET v2/organizations .companies[].id: li_a_N, a_a_N, li_a_a_N
  GET v2/organizations/{id} .company.id: li_a_N, a_a_N
  GET v2/people .profiles[].current_company_id: li_a_N
  GET v2/people .profiles[].id: li_a, urn:a:a:a_a, prof_a
  GET v2/people/{id} .profile.current_company_id: li_a_N
  GET v2/people/{id} .profile.id: prof_a_a_N, urn:a:a:a_a, li_a
  GET v2/ugcPosts .posts[].author_id: li_a_N
  GET v2/ugcPosts .posts[].id: post_a, post_a_a
  GET v2/me .id: urn:a:a:aN
  POST v2/invitations .id: inv_NaNaNaNa, inv_NaNaNaNaNaNa, inv_aNaN
  POST v2/invitations .invitation_id: inv_NaNaNaNa, inv_NaNaNaNaNaNa, inv_aNaN
  POST v2/invitations .sender_profile_id: urn:a:a:aN, prof_a_a_N, a_a
  POST v2/messages .message.id: urn:a:a:N
  POST v2/messages .message.recipient_profile_id: li_a
  POST v2/messages .message.sender_profile_id: a_a

## Error -> fix

  fix: GET v2/people/{id} "Profile '<value>' not found" -> then used GET v2/people (1x)

## Errors never fixed

  (none)

## Data flow (value used here came from)

  flow: GET v2/people .profiles[].public_profile_url -> POST v2/invitations @body.profile_url (6 ep)
  flow: GET v2/people .profiles[].id -> POST v2/invitations @body.invitee (5 ep)
  flow: GET v2/connections .elements[].to~ -> POST v2/messages @body.profile_id (1 ep)
  flow: GET v2/people .profiles[].id -> GET v2/people/{id} @path.p0 (6 ep)
  flow: salesforce:GET data/v61.0/query .records[].Name -> GET v2/people @params.keywords (5 ep)
  flow: zoom:GET meetings/{id}/registrants .registrants[].email~ -> GET v2/people @params.keywords (3 ep)
  flow: GET v2/organizations .companies[].id -> GET v2/organizations/{id} @path.p0 (3 ep)
  flow: salesforce:GET data/v61.0/query .records[].Name -> GET v2/people @params.company (3 ep)
  flow: GET v2/connections .elements[].to~ -> GET v2/people/{id} @path.p0 (2 ep)
  flow: GET v2/organizations .companies[].name -> GET v2/people @params.company (2 ep)
  flow: GET v2/organizations .companies[].id -> GET v2/ugcPosts @params.author (2 ep)
  flow: GET v2/ugcPosts .posts[].author_id -> GET v2/organizations/{id} @path.p0 (2 ep)
  flow: gmail:GET {id}/messages/{id} .from -> GET v2/people @params.keywords (1 ep)
  flow: zoom:GET meetings/{id}/registrants .registrants[].email -> GET v2/people @params.keywords (1 ep)
  flow: salesforce:GET data/v61.0/query .records[].Name -> GET v2/connections @params.keywords (1 ep)
  flow: sheets:GET {id}/values/{id} .values[][] -> GET v2/people @params.company (1 ep)
  flow: GET v2/organizations .companies[].id -> GET v2/people @params.company (1 ep)
  flow: GET v2/organizations .companies[].name -> GET v2/people @params.keywords (1 ep)
  flow: GET v2/organizations .companies[].admin_ids[] -> GET v2/people/{id} @path.p0 (1 ep)
  flow: GET v2/people .profiles[].current_company~ -> GET v2/organizations @params.name (1 ep)
  flow: GET v2/people .profiles[].current_company -> GET v2/organizations @params.name (1 ep)
  flow: GET v2/people .profiles[].current_company -> GET v2/people @params.company (1 ep)
  flow: GET v2/ugcPosts .posts[].author_id -> GET v2/organizations/{id} @params.company_id (1 ep)
  flow: GET v2/ugcPosts .posts[].author_id -> GET v2/ugcPosts @params.author (1 ep)
  flow: salesforce:GET data/v61.0/query .records[].Company -> GET v2/people @params.company (1 ep)
  flow: zoom:GET meetings/{id}/registrants .registrants[].last_name -> GET v2/people @params.keywords (1 ep)
  flow: zoom:GET users/{id}/meetings .meetings[].topic~ -> GET v2/organizations @params.name (1 ep)

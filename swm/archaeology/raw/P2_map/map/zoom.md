# zoom (automationbench)

Hosts: api.zoom.us. Seen in 26 episodes (177 calls); scopes: ab/sales (26).

## Write routes

  POST v2/meetings/{id}/registrants body(email!:email, first_name!, last_name!) -> {id, join_url, registrant_id, start_time, topic} (6 ep)
  POST v2/users/{id}/meetings body(duration!:int, registration_required!:bool, timezone!, topic!, type!:int) -> {agenda, created_at, duration, host_id, id, join_url, +6} (6 ep)

## Read routes

  GET v2/users/me/meetings params(page_size:int, type, page_number:int, next_page_token) -> {meetings[]{agenda,created_at,duration,host_id}, page_count, page_number, page_size, total_records} page:page_count,page_number,page_size (21 ep, 4/39 calls failed)
  GET v2/meetings/{id}/registrants -> {page_count, page_size, participants[]{duration,meeting_id,user_email,user_name}, registrants[]{create_time,email,first_name,id}, total_records} page:page_count,page_size,total_records (19 ep)
  GET v2/meetings/{id} -> {agenda, created_at, duration, host_id, id, join_url, +8} (12 ep)
  GET v2/users/me/recordings params(page_size!:int) -> {from, meetings, next_page_token, page_count, page_number, page_size, +2} page:next_page_token,page_count,page_number (4 ep)
  GET v2/meetings/{id}/recordings -> {duration, id, recording_count, recording_files[]{download_url,file_type,id,meeting_id}, start_time, topic, +2} page:total_size (1 ep)

## Identifier formats

  GET v2/meetings/{id} .host_id: email
  GET v2/meetings/{id} .id: zoom_a_N, mtg_a_N, mtg_a
  GET v2/meetings/{id} .uuid: uuid
  GET meetings/{id}/recordings .id: mtg_a_N
  GET meetings/{id}/recordings .recording_files[].id: rec_a_a_N
  GET meetings/{id}/recordings .recording_files[].meeting_id: mtg_a_N
  GET meetings/{id}/recordings .uuid: uuid
  GET meetings/{id}/registrants .participants[].meeting_id: mtg_aN, mtg_a_N, mtg_a
  GET meetings/{id}/registrants .registrants[].id: uuid, aNa, r_a
  GET users/me/meetings .meetings[].host_id: email
  GET users/me/meetings .meetings[].id: zoom_a_N, mtg_aN, mtg_a_N
  GET users/me/meetings .meetings[].uuid: uuid
  POST meetings/{id}/registrants .registrant_id: uuid
  POST users/{id}/meetings .host_id: email
  POST users/{id}/meetings .uuid: uuid

## Error -> fix

  (none)

## Errors never fixed

  error: GET users/me/meetings "401 No zoom account is connected to this workspace (no credentials configured for this service)." (4x, never fixed)

## Data flow (value used here came from)

  flow: salesforce:GET data/v61.0/query .records[].Email -> POST meetings/{id}/registrants @body.email (4 ep)
  flow: salesforce:GET data/v61.0/query .records[].FirstName -> POST meetings/{id}/registrants @body.first_name (3 ep)
  flow: salesforce:GET data/v61.0/query .records[].LastName -> POST meetings/{id}/registrants @body.last_name (3 ep)
  flow: GET meetings/{id}/registrants .registrants[].email -> POST meetings/{id}/registrants @body.email (2 ep)
  flow: salesforce:GET data/v61.0/query .records[].Name~ -> POST meetings/{id}/registrants @body.last_name (1 ep)
  flow: salesforce:GET sobjects/Contact/{id} .FirstName -> POST meetings/{id}/registrants @body.first_name (1 ep)
  flow: GET meetings/{id}/registrants .registrants[].first_name -> POST meetings/{id}/registrants @body.first_name (1 ep)
  flow: GET meetings/{id}/registrants .registrants[].last_name -> POST meetings/{id}/registrants @body.last_name (1 ep)
  flow: GET users/me/meetings .meetings[].id -> GET meetings/{id}/registrants @path.p0 (8 ep)
  flow: GET users/me/meetings .meetings[].id -> GET v2/meetings/{id} @path.p0 (6 ep)
  flow: POST users/{id}/meetings .id -> POST meetings/{id}/registrants @path.p0 (6 ep)
  flow: POST users/{id}/meetings .id -> GET meetings/{id}/registrants @path.p0 (5 ep)
  flow: slack:GET api/conversations.history .messages[].text~ -> GET users/me/meetings @params.type (3 ep)
  flow: POST users/{id}/meetings .id -> GET v2/meetings/{id} @path.p0 (2 ep)
  flow: GET users/me/meetings .meetings[].id -> GET meetings/{id}/recordings @path.p0 (1 ep)

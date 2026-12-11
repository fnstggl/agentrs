# zoom (automationbench)

Hosts: api.zoom.us. Seen in 1 episodes (5 calls); scopes: ab/sales (1).

## Write routes

  (none)

## Read routes

  GET v2/meetings/{id}/registrants -> {page_count, page_size, participants[]{duration,meeting_id,user_email,user_name}, registrants[]{create_time,email,first_name,id}, total_records} page:page_count,page_size,total_records (1 ep)
  GET v2/users/me/meetings params(page_size!:int, page_number:int, type) -> {meetings[]{agenda,created_at,duration,host_id}, page_count, page_number, page_size, total_records} page:page_count,page_number,page_size (1 ep)

## Identifier formats

  GET meetings/{id}/registrants .participants[].meeting_id: mtg_a_N
  GET meetings/{id}/registrants .registrants[].id: uuid
  GET users/me/meetings .meetings[].host_id: email
  GET users/me/meetings .meetings[].id: mtg_a_N, zoom_a_N
  GET users/me/meetings .meetings[].uuid: uuid

## Error -> fix

  (none)

## Errors never fixed

  (none)

## Data flow (value used here came from)

  flow: GET users/me/meetings .meetings[].id -> GET meetings/{id}/registrants @path.p0 (1 ep)

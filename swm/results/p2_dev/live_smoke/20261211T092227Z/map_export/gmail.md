# gmail (automationbench)

Hosts: gmail.googleapis.com. Seen in 3 episodes (19 calls); scopes: ab/sales (3).

## Write routes

  POST gmail/v1/users/me/messages/{id}/modify body(removeLabelIds[]!) -> {id, labelIds, threadId} (1 ep)

## Read routes

  GET gmail/v1/users/me/messages params(maxResults!:int, q, includeSpamTrash:bool, labelIds) -> {messages[]{id,threadId}, resultSizeEstimate} page:resultSizeEstimate (3 ep, 1/5 calls failed)
  GET gmail/v1/users/me/messages/{id} params(format!) -> {attachment_ids, bcc, body_plain, cc, date, from, +11} (2 ep)
  GET gmail/v1/users/{id}/labels -> {labels} (1 ep)

## Identifier formats

  GET users/me/messages .messages[].id: msg_a_N, msg_a_a, msg_a_a_N_N
  GET users/me/messages .messages[].threadId: a_a_a, th_a_N, a_a
  GET me/messages/{id} .id: msg_a_a, msg_a_a_N_N, msg_a_a_a
  GET me/messages/{id} .message_id: msg_a_a, msg_a_a_N_N, msg_a_a_a
  GET me/messages/{id} .thread_id: a_a_a, th_a_a_N_N, a_a
  POST messages/{id}/modify .id: msg_a_NaN, msg_a_a
  POST messages/{id}/modify .threadId: a_a, a_a_aN

## Error -> fix

  (none)

## Errors never fixed

  error: GET users/me/messages "401 No gmail account is connected to this workspace (no credentials configured for this service)." (1x, never fixed)

## Data flow (value used here came from)

  flow: GET me/messages/{id} .label_ids[] -> POST messages/{id}/modify @body.removeLabelIds[] (1 ep)
  flow: GET users/me/messages .messages[].id -> POST messages/{id}/modify @path.p1 (1 ep)
  flow: GET users/me/messages .messages[].id -> GET me/messages/{id} @path.p1 (2 ep)

# gmail (automationbench)

Hosts: gmail.googleapis.com. Seen in 18 episodes (117 calls); scopes: ab/finance (4), ab/hr (3), ab/marketing (4), ab/operations (4), ab/sales (2), ab/support (1).

## Write routes

  POST gmail/v1/users/me/messages/send body(raw!:base64-mime[body,subject,to,from,content-type,mime-version], subject, to[]:email, body) -> {id, labelIds, threadId} (14 ep, 3/33 calls failed)

## Read routes

  GET gmail/v1/users/me/messages params(maxResults!:int, q, includeSpamTrash:bool) -> {messages[]{id,threadId}, resultSizeEstimate} page:resultSizeEstimate (15 ep, 2/27 calls failed)
  GET gmail/v1/users/me/messages/{id} params(format!) -> {attachment_ids, bcc, body_plain, cc, date, from, +11} (14 ep)
  GET gmail/v1/users/me/threads/{id} params(format!) -> {id, messages[]{attachment_ids,bcc,body_plain,cc}, snippet} (1 ep)

## Identifier formats

  GET users/me/messages .messages[].id: msg_a_a, a_a_aN, msg_a_a_a
  GET users/me/messages .messages[].threadId: th_a_a, a_a_aN, th_a
  GET me/messages/{id} .id: a_a_aN, msg_a_a, msg_a_N
  GET me/messages/{id} .message_id: a_a_aN, msg_a_a, msg_a_N
  GET me/messages/{id} .thread_id: a_a_aN, th_a_a, thr_a_N
  GET me/threads/{id} .id: th_a, th_a_a
  GET me/threads/{id} .messages[].id: msg_a_a
  GET me/threads/{id} .messages[].message_id: msg_a_a
  GET me/threads/{id} .messages[].thread_id: th_a, th_a_a
  POST me/messages/send .id: hex(16)
  POST me/messages/send .threadId: hex(16)

## Error -> fix

  fix: GET users/me/messages "400 Invalid JSON: Expecting '<value>' delimiter: line <id> column <id> (char <id>)" -> added params.maxResults, params.q; removed params (1x)
  fix: POST me/messages/send "400 Invalid JSON payload received. Unknown name 'body': the Message resource carries content in 'raw' (<id> RF" -> added body.raw, body.raw#mime.body, body.raw#mime.content-type, body.raw#mime.from; removed body.body, body.subject, body.to (1x)
  fix: POST me/messages/send "422 Invalid field value: subject: Input should be a valid string" -> added body.body, body.subject, body.to[] (1x)
  fix: POST me/messages/send "422 Invalid field value: subject: Input should be a valid string" -> added body.raw#mime.mime-version; changed body.raw, body.raw#mime.subject (1x)

## Errors never fixed

  error: GET users/me/messages "401 No gmail account is connected to this workspace (no credentials configured for this service)." (1x, never fixed)

## Data flow (value used here came from)

  flow: tool base64_encode .(text) -> POST me/messages/send @body.raw (13 ep)
  flow: GET me/messages/{id} .body_plain~ -> POST me/messages/send @body.raw(mime).to[] (4 ep)
  flow: sheets:GET spreadsheets/{id}/values:batchGet .valueRanges[].values[][] -> POST me/messages/send @body.raw(mime).to[] (3 ep)
  flow: GET me/messages/{id} .from -> POST me/messages/send @body.raw(mime).to[] (2 ep)
  flow: GET me/messages/{id} .from -> POST me/messages/send @body.to[] (1 ep)
  flow: GET me/messages/{id} .body_plain~ -> POST me/messages/send @body.to[] (1 ep)
  flow: sheets:GET {id}/values/{id} .values[][] -> POST me/messages/send @body.raw(mime).to[] (1 ep)
  flow: GET me/messages/{id} .to[] -> POST me/messages/send @body.raw(mime).to[] (1 ep)
  flow: GET me/messages/{id} .to[] -> POST me/messages/send @body.to[] (1 ep)
  flow: GET users/me/messages .messages[].id -> GET me/messages/{id} @path.p1 (14 ep)
  flow: GET users/me/messages .messages[].threadId -> GET me/threads/{id} @path.p1 (1 ep)
  flow: sheets:POST v4/spreadsheets .properties.title -> POST me/messages/send @body.raw(mime).subject (1 ep)

# gmail (automationbench)

Hosts: gmail.googleapis.com. Seen in 103 episodes (931 calls); scopes: ab/sales (103).

## Write routes

  POST gmail/v1/users/me/messages/send body(raw!:base64-mime[body,subject,to,from,content-type,mime-version]) -> {id, labelIds, threadId} (26 ep, 3/36 calls failed)
  POST gmail/v1/users/me/messages/{id}/modify body(removeLabelIds[], addLabelIds[]:id) -> {id, labelIds, threadId} (21 ep)
  POST gmail/v1/users/me/drafts body(message.raw!:base64-mime[body,subject,to,in-reply-to,references,content-type], message.threadId:id) -> {id, message} (4 ep)
  POST gmail/v1/users/me/labels body(labelListVisibility!, messageListVisibility!, name!) -> {id, labelListVisibility, messageListVisibility, messagesTotal, messagesUnread, name, +1} (3 ep)
  POST gmail/v1/users/me/threads/{id}/modify body(addLabelIds[]!:id) -> {id, messages[]{attachment_ids,bcc,body_plain,cc}} (1 ep)
  POST gmail/v1/users/{userId}/messages/send body(raw:base64-mime[body,content-type,date,mime-version,subject,to]) -> {id, labelIds, threadId} (1 ep)

## Read routes

  GET gmail/v1/users/me/messages params(maxResults:int, q, labelIds[], labelIds, includeSpamTrash:bool) -> {messages[]{id,threadId}, resultSizeEstimate} page:resultSizeEstimate (96 ep, 20/232 calls failed)
  GET gmail/v1/users/me/messages/{id} params(format) -> {id, attachment_ids, bcc, cc, date, from, +14} (74 ep)
  GET gmail/v1/users/me/threads/{id} params(format) -> {id, messages[]{attachment_ids,bcc,cc,date}, snippet} (16 ep)
  GET gmail/v1/users/me/threads params(maxResults:int, q, labelIds:json-string, labelIds[]:id) -> {resultSizeEstimate, threads[]{historyId,id,snippet}} page:resultSizeEstimate (8 ep, 1/15 calls failed)
  GET gmail/v1/users/me/labels -> {labels[]{id,labelListVisibility,messageListVisibility,messagesTotal}} (5 ep)
  GET gmail/v1/users/me/drafts/{id} params(format!) -> {id, message} (3 ep)
  GET gmail/v1/users/me/labels/{id} -> {id, labelListVisibility, messageListVisibility, messagesTotal, messagesUnread, name, +1} (2 ep)
  GET gmail/v1/users/{userId}/messages/{id} -> {attachment_ids, bcc, body_plain, cc, date, from, +13} (1 ep)
  GET gmail/v1/users/{userId}/messages params(maxResults!:int, q, includeSpamTrash:bool, labelIds) -> {messages[]{id,threadId}, resultSizeEstimate} page:resultSizeEstimate (1 ep)
  GET gmail/v1/users/{userId}/threads/{id} -> {id, messages[]{attachment_ids,bcc,body_plain,cc}, snippet} (1 ep)
  GET gmail/v1/users/{userId}/labels -> {labels} (1 ep)

## Identifier formats

  GET me/drafts/{id} .id: hex(16)
  GET me/drafts/{id} .message.id: hex(16)
  GET me/drafts/{id} .message.message_id: hex(16)
  GET me/drafts/{id} .message.thread_id: a_a_N, hex(16)
  GET users/me/labels .labels[].id: a_NaNaNaNa, a_aNaNaN
  GET me/labels/{id} .id: a_NaNaNaNa, a_NaNaNaNaNa
  GET users/me/messages .messages[].id: msg_a_N, msg_a_a_N_N, msg_a_a
  GET users/me/messages .messages[].threadId: th_a_N, th_a_a_N_N, a_a_a
  GET me/messages/{id} .id: msg_a_N, msg_a_a_N_N, msg_a_a
  GET me/messages/{id} .message_id: msg_a_N, msg_a_a_N_N, msg_a_a
  GET me/messages/{id} .threadId: a_a_a_N
  GET me/messages/{id} .thread_id: th_a_a_N_N, th_a_N, a_a_a
  GET users/me/threads .threads[].historyId: digits(1)
  GET users/me/threads .threads[].id: th_a_N, th_a_a_N_N, a_a_N
  GET me/threads/{id} .id: a_a_N, hex(16), a_a_a
  GET me/threads/{id} .messages[].id: msg_a_N, msg_aN, msg_a_a_N_N
  GET me/threads/{id} .messages[].message_id: msg_a_N, msg_aN, msg_a_a_N_N
  GET me/threads/{id} .messages[].thread_id: a_a_N, hex(16), a_a_a
  GET users/{userId}/messages .messages[].id: msg_a_aN_N, msg_a_a, msg_a_aN
  GET users/{userId}/messages .messages[].threadId: a_a, a_a_a, th_a_N
  GET {userId}/messages/{id} .id: msg_a_N, msg_a_aN, hex(16)
  GET {userId}/messages/{id} .message_id: msg_a_N, msg_a_aN, hex(16)
  GET {userId}/messages/{id} .thread_id: a_a, th_a_N, a_a_a
  GET {userId}/threads/{id} .id: th_a_a_N_N, a_a
  GET {userId}/threads/{id} .messages[].id: msg_a_a_N_N, msg_a_aN, msg_a_aN_N
  GET {userId}/threads/{id} .messages[].message_id: msg_a_a_N_N, msg_a_aN, msg_a_aN_N
  GET {userId}/threads/{id} .messages[].thread_id: th_a_a_N_N, a_a
  POST users/me/drafts .id: hex(16)
  POST users/me/drafts .message.id: hex(16)
  POST users/me/drafts .message.threadId: a_a_N, hex(16)
  POST users/me/labels .id: a_NaNaNaNa, a_NaNaNaNaNa, a_aNaNaN
  POST me/messages/send .id: hex(16)
  POST me/messages/send .threadId: hex(16)
  POST messages/{id}/modify .id: msg_a_N, msg_a_a_a, msg_a_a
  POST messages/{id}/modify .threadId: a_a_N, a_a_a, hex(16)
  POST threads/{id}/modify .id: a_a_N
  POST threads/{id}/modify .messages[].id: msg_a_N
  POST threads/{id}/modify .messages[].message_id: msg_a_N
  POST threads/{id}/modify .messages[].thread_id: a_a_N
  POST {userId}/messages/send .id: hex(16)
  POST {userId}/messages/send .threadId: hex(16)

## Error -> fix

  fix: POST me/messages/send "422 Invalid field value: subject: Input should be a valid string" -> changed body.raw, body.raw#mime.body, body.raw#mime.subject (2x)
  fix: GET users/me/messages "401 No gmail account is connected to this workspace (no credentials configured for this service)." -> then used salesforce:GET sobjects/Account/{id} (1x)
  fix: GET {userId}/labels/APPROVED "404 Label APPROVED not found" -> then used GET {userId}/threads/{id} (1x)

## Errors never fixed

  error: POST me/messages/send "400 Invalid <id> encoding in message body" (1x, never fixed)
  error: GET users/me/threads "401 No gmail account is connected to this workspace (no credentials configured for this service)." (1x, never fixed)

## Data flow (value used here came from)

  flow: tool base64_encode .(text) -> POST me/messages/send @body.raw (24 ep)
  flow: GET users/me/messages .messages[].id -> POST messages/{id}/modify @path.p1 (17 ep)
  flow: GET me/messages/{id} .label_ids[] -> POST messages/{id}/modify @body.removeLabelIds[] (12 ep)
  flow: GET me/messages/{id} .to[] -> POST me/messages/send @body.raw(mime).to[] (5 ep)
  flow: GET me/messages/{id} .from -> POST me/messages/send @body.raw(mime).to[] (5 ep)
  flow: salesforce:GET data/v61.0/query .records[].Email -> POST me/messages/send @body.raw(mime).to[] (4 ep)
  flow: tool base64_encode .(text) -> POST users/me/drafts @body.message.raw (4 ep)
  flow: GET me/messages/{id} .cc[] -> POST me/messages/send @body.raw(mime).cc[] (3 ep)
  flow: GET users/me/messages .messages[].threadId -> POST users/me/drafts @body.message.threadId (3 ep)
  flow: GET me/messages/{id} .from -> POST users/me/drafts @body.message.raw(mime).to[] (3 ep)
  flow: sheets:GET {id}/values/{id} .values[][] -> POST users/me/labels @body.name (3 ep)
  flow: sheets:GET {id}/values/{id} .values[][]~ -> POST me/messages/send @body.raw(mime).subject (3 ep)
  flow: zoom:GET meetings/{id}/registrants .registrants[].email -> POST me/messages/send @body.raw(mime).to[] (2 ep)
  flow: GET me/threads/{id} .messages[].id -> POST messages/{id}/modify @path.p1 (2 ep)
  flow: GET users/me/threads .threads[].id -> POST threads/{id}/modify @path.p1 (1 ep)
  flow: zoom:GET meetings/{id}/registrants .participants[].user_email -> POST me/messages/send @body.raw(mime).to[] (1 ep)
  flow: sheets:GET spreadsheets/{id}/values:batchGet .valueRanges[].values[][] -> POST me/messages/send @body.raw(mime).to[] (1 ep)
  flow: sheets:GET spreadsheets/{id}/values:batchGet .valueRanges[].values[][] -> POST me/messages/send @body.raw(mime).subject (1 ep)
  flow: linkedin:GET v2/people .profiles[].email -> POST me/messages/send @body.raw(mime).to[] (1 ep)
  flow: tool base64_encode .(text) -> POST {userId}/messages/send @body.raw (1 ep)
  flow: GET me/messages/{id} .to[] -> POST users/me/drafts @body.message.raw(mime).cc[] (1 ep)
  flow: GET me/messages/{id} .to[] -> POST me/messages/send @body.raw(mime).cc[] (1 ep)
  flow: GET me/messages/{id} .body_plain~ -> POST me/messages/send @body.raw(mime).subject (1 ep)
  flow: GET me/messages/{id} .subject -> POST me/messages/send @body.raw(mime).subject (1 ep)
  flow: GET me/messages/{id} .body_plain~ -> POST me/messages/send @body.raw(mime).to[] (1 ep)
  flow: GET me/threads/{id} .messages[].to[] -> POST me/messages/send @body.raw(mime).to[] (1 ep)
  flow: GET me/threads/{id} .messages[].from -> POST me/messages/send @body.raw(mime).to[] (1 ep)
  flow: salesforce:GET sobjects/User/{id} .Email -> POST me/messages/send @body.raw(mime).cc[] (1 ep)
  flow: sheets:GET spreadsheets/{id}/values:batchGet .valueRanges[].values[][]~ -> POST me/messages/send @body.raw(mime).subject (1 ep)
  flow: slack:GET api/conversations.history .messages[].text~ -> POST me/messages/send @body.raw(mime).to[] (1 ep)
  flow: GET users/me/messages .messages[].id -> GET me/messages/{id} @path.p1 (74 ep)
  flow: GET users/me/messages .messages[].threadId -> GET me/threads/{id} @path.p1 (10 ep)
  flow: POST me/messages/send .id -> GET me/messages/{id} @path.p1 (7 ep)
  flow: GET users/me/threads .threads[].id -> GET me/threads/{id} @path.p1 (6 ep)
  flow: GET me/messages/{id} .label_ids[] -> GET users/me/messages @params.labelIds[] (3 ep)
  flow: GET me/messages/{id} .body_plain~ -> GET users/me/messages @params.q (3 ep)
  flow: POST users/me/drafts .id -> GET me/drafts/{id} @path.p1 (3 ep)
  flow: POST users/me/labels .id -> POST messages/{id}/modify @body.addLabelIds[] (2 ep)
  flow: POST users/me/labels .id -> GET me/labels/{id} @path.p1 (2 ep)
  flow: POST users/me/labels .id -> GET users/me/messages @params.labelIds[] (2 ep)
  flow: GET users/{userId}/messages .messages[].id -> GET {userId}/messages/{id} @path.p0 (1 ep)
  flow: POST users/me/labels .id -> POST threads/{id}/modify @body.addLabelIds[] (1 ep)
  flow: GET users/{userId}/messages .messages[].threadId -> GET {userId}/threads/{id} @path.p0 (1 ep)
  flow: GET me/messages/{id} .from~ -> GET users/me/messages @params.q (1 ep)
  flow: GET me/messages/{id} .label_ids[] -> GET users/me/messages @params.labelIds (1 ep)
  flow: GET me/threads/{id} .messages[].from~ -> GET users/me/threads @params.q (1 ep)
  flow: GET {userId}/messages/{id} .label_ids[] -> GET users/{userId}/messages @params.labelIds (1 ep)
  flow: salesforce:GET data/v61.0/query .records[].Email~ -> GET users/me/messages @params.q (1 ep)
  flow: POST users/me/labels .id -> GET users/me/threads @params.labelIds[] (1 ep)
  flow: POST {userId}/messages/send .id -> GET {userId}/messages/{id} @path.p0 (1 ep)

## Routes that never succeeded

  GET {userId}/labels/APPROVED (1 calls, all failed)

# googleapis (automationbench)

Hosts: www.googleapis.com. Seen in 81 episodes (111 calls); scopes: ab/sales (81).

## Write routes

  POST calendar/v3/calendars/primary/events body(conferencing:bool, description, location, summary, end.dateTime:datetime) -> {event, success} (1 ep)

## Read routes

  GET drive/v3/files params(pageSize:int, q, orderBy, fields) -> {files[]{alternateLink,id,kind,mimeType}, incompleteSearch, kind} (73 ep, 17/87 calls failed)
  GET calendar/v3/calendars/primary/events params(timeMin:datetime, q, timeMax:datetime) -> {events[]{attendees,calendarId,creator,end}, resultCount, success} (15 ep, 8/21 calls failed)
  GET drive/v3/files/{id} -> {id, kind, mimeType, name, parents, title, +1} (1 ep)

## Identifier formats

  GET calendars/primary/events .events[].calendarId: a
  GET calendars/primary/events .events[].id: evt_a_N, hex(32)
  GET drive/v3/files .files[].id: ss_a_a, ss_a_a_N, ss_a_N
  GET v3/files/{id} .id: ss_a_N, ss_a_a
  POST calendars/primary/events .event.calendarId: a
  POST calendars/primary/events .event.id: hex(32)

## Error -> fix

  fix: GET drive/v3/files "401 No <id> account is connected to this workspace (no credentials configured for this service)." -> then used GET calendars/primary/events (1x)

## Errors never fixed

  error: GET calendars/primary/events "401 No <id> account is connected to this workspace (no credentials configured for this service)." (8x, never fixed)

## Data flow (value used here came from)

  flow: gmail:GET {id}/messages/{id} .body_plain~ -> POST calendars/primary/events @body.attendees[].displayName (1 ep)
  flow: gmail:GET {id}/messages/{id} .to[] -> POST calendars/primary/events @body.attendees[].email (1 ep)
  flow: salesforce:GET data/v61.0/query .records[].Email -> POST calendars/primary/events @body.attendees[].email (1 ep)
  flow: gmail:GET {id}/messages/{id} .body_plain~ -> GET calendars/primary/events @params.q (2 ep)
  flow: GET drive/v3/files .files[].id -> GET v3/files/{id} @path.p0 (1 ep)

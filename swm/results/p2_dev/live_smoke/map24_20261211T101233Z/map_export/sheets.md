# sheets (automationbench)

Hosts: sheets.googleapis.com. Seen in 23 episodes (63 calls); scopes: ab/finance (4), ab/hr (4), ab/marketing (4), ab/operations (4), ab/sales (3), ab/support (4).

## Write routes

  PUT v4/spreadsheets/{id}/values/{id} body(majorDimension!, range!, values[][]!) params(valueInputOption!) -> {spreadsheetId, updatedCells, updatedColumns, updatedData, updatedRange, updatedRows} (8 ep, 1/9 calls failed)
  POST v4/spreadsheets body(properties.title!) -> {properties, sheets[]{properties}, spreadsheetId, spreadsheetUrl} (2 ep)
  POST v4/spreadsheets/{id}/values/{id}:append body(values[][]:int/id) params(insertDataOption, valueInputOption) -> {spreadsheetId, tableRange, updates} (1 ep)

## Read routes

  GET v4/spreadsheets/{id}/values/{id} params(valueRenderOption) -> {majorDimension, range, values} (19 ep, 1/28 calls failed)
  GET v4/spreadsheets/{id} params(includeGridData:bool) -> {properties, sheets[]{properties}, spreadsheetId, spreadsheetUrl} (14 ep)
  GET v4/spreadsheets/{id}/values:batchGet params(ranges[]!) -> {spreadsheetId, valueRanges[]{majorDimension,range,values}} (7 ep)

## Identifier formats

  GET v4/spreadsheets/{id} .sheets[].properties.sheetId: ws_a, ws_a_a, ws_a_N
  GET v4/spreadsheets/{id} .spreadsheetId: ss_a, ss_a_a, ss_a_N
  GET spreadsheets/{id}/values:batchGet .spreadsheetId: ss_a, ss_a_a
  POST v4/spreadsheets .sheets[].properties.sheetId: hex(32)
  POST v4/spreadsheets .spreadsheetId: hex(32)
  POST {id}/values/{id}:append .spreadsheetId: ss_a
  POST {id}/values/{id}:append .updates.spreadsheetId: ss_a
  PUT {id}/values/{id} .spreadsheetId: ss_a, hex(32)

## Error -> fix

  fix: PUT {id}/values/{id} "400 Unable to parse range: <id>" -> changed body.range, body.values[][], path.p1 (1x)
  fix: GET {id}/values/{id} "400 Unable to parse range: <id>" -> then used GET v4/spreadsheets/{id} (1x)

## Errors never fixed

  (none)

## Data flow (value used here came from)

  flow: googleapis:GET drive/v3/files .files[].id -> PUT {id}/values/{id} @path.p0 (5 ep)
  flow: GET {id}/values/{id} .values[][] -> PUT {id}/values/{id} @body.values[][] (4 ep)
  flow: gmail:GET {id}/messages/{id} .body_plain~ -> PUT {id}/values/{id} @body.values[][] (4 ep)
  flow: zoho:GET api/v1/accounts .[].account_name -> PUT {id}/values/{id} @body.values[][] (1 ep)
  flow: zoho:GET api/v1/tickets .[].account_id -> PUT {id}/values/{id} @body.values[][] (1 ep)
  flow: gmail:GET {id}/messages/{id} .subject~ -> PUT {id}/values/{id} @body.values[][] (1 ep)
  flow: GET spreadsheets/{id}/values:batchGet .valueRanges[].values[][] -> POST {id}/values/{id}:append @body.values[][] (1 ep)
  flow: gmail:GET {id}/messages/{id} .subject~ -> POST v4/spreadsheets @body.sheets[].properties.title (1 ep)
  flow: GET {id}/values/{id} .majorDimension -> PUT {id}/values/{id} @body.majorDimension (1 ep)
  flow: zoho:GET api/v1/tickets .[].description~ -> POST {id}/values/{id}:append @body.values[][] (1 ep)
  flow: zoho:GET api/v1/tickets .[].subject~ -> POST {id}/values/{id}:append @body.values[][] (1 ep)
  flow: googleapis:GET drive/v3/files .files[].id -> GET {id}/values/{id} @path.p0 (12 ep)
  flow: googleapis:GET drive/v3/files .files[].id -> GET v4/spreadsheets/{id} @path.p0 (11 ep)
  flow: googleapis:GET drive/v3/files .files[].id -> GET spreadsheets/{id}/values:batchGet @path.p0 (3 ep)
  flow: POST v4/spreadsheets .spreadsheetId -> PUT {id}/values/{id} @path.p0 (2 ep)

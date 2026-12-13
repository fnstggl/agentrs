# sheets (automationbench)

Hosts: sheets.googleapis.com. Seen in 64 episodes (152 calls); scopes: ab/sales (64).

## Write routes

  PUT v4/spreadsheets/{id}/values/{id} body(majorDimension!, range!:id, values[][]!:date) params(valueInputOption!) -> {spreadsheetId, updatedCells, updatedColumns, updatedData, updatedRange, updatedRows} (3 ep)
  POST v4/spreadsheets/{id}/values/{id}:append body(values[][]:date) params(insertDataOption, valueInputOption) -> {spreadsheetId, tableRange, updates} (1 ep)

## Read routes

  GET v4/spreadsheets/{id} params(includeGridData:bool) -> {properties, sheets[]{properties}, spreadsheetId, spreadsheetUrl} (52 ep, 8/61 calls failed)
  GET v4/spreadsheets/{id}/values/{id} -> {majorDimension, range, values} (37 ep, 3/51 calls failed)
  GET v4/spreadsheets/{id}/values:batchGet params(ranges[]!, valueRenderOption) -> {spreadsheetId, valueRanges[]{majorDimension,range,values}} (28 ep, 1/32 calls failed)

## Identifier formats

  GET v4/spreadsheets/{id} .sheets[].properties.sheetId: ws_a_a, ws_a, ws_a_N
  GET v4/spreadsheets/{id} .spreadsheetId: ss_a_a, ss_a_a_N, ss_a_N
  GET spreadsheets/{id}/values:batchGet .spreadsheetId: ss_a_a, ss_a_N, ss_a_a_N
  POST {id}/values/{id}:append .spreadsheetId: ss_a_N
  POST {id}/values/{id}:append .updates.spreadsheetId: ss_a_N
  PUT {id}/values/{id} .spreadsheetId: ss_a_N

## Error -> fix

  fix: GET v4/spreadsheets/{id} "Spreadsheet with id '<value>' not found" -> changed path.p0 (2x)
  fix: GET {id}/values/{id} "400 Unable to parse range: <id>" -> changed path.p1 (1x)
  fix: GET spreadsheets/{id}/values:batchGet "400 Unable to parse range: <id>" -> changed params.ranges[], path.p0 (1x)
  fix: GET {id}/values/{id} "400 Unable to parse range: <id>" -> then used GET v4/spreadsheets/{id} (1x)

## Errors never fixed

  error: GET v4/spreadsheets/{id} "401 No <id> account is connected to this workspace (no credentials configured for this service)." (3x, never fixed)
  error: GET {id}/values/{id} "401 No <id> account is connected to this workspace (no credentials configured for this service)." (1x, never fixed)

## Data flow (value used here came from)

  flow: googleapis:GET drive/v3/files .files[].id -> PUT {id}/values/{id} @path.p0 (3 ep)
  flow: salesforce:GET data/v61.0/query .records[].Id -> POST {id}/values/{id}:append @body.values[][] (1 ep)
  flow: salesforce:GET data/v61.0/query .records[].Status -> PUT {id}/values/{id} @body.values[][] (1 ep)
  flow: salesforce:GET data/v61.0/query .records[].Id -> PUT {id}/values/{id} @body.values[][] (1 ep)
  flow: salesforce:GET data/v61.0/query .records[].LastName -> POST {id}/values/{id}:append @body.values[][] (1 ep)
  flow: salesforce:GET data/v61.0/query .records[].Email -> POST {id}/values/{id}:append @body.values[][] (1 ep)
  flow: salesforce:GET data/v61.0/query .records[].LastName -> PUT {id}/values/{id} @body.values[][] (1 ep)
  flow: salesforce:GET data/v61.0/query .records[].Email -> PUT {id}/values/{id} @body.values[][] (1 ep)
  flow: GET spreadsheets/{id}/values:batchGet .valueRanges[].majorDimension -> PUT {id}/values/{id} @body.majorDimension (1 ep)
  flow: googleapis:GET drive/v3/files .files[].id -> POST {id}/values/{id}:append @path.p0 (1 ep)
  flow: GET {id}/values/{id} .values[][] -> POST {id}/values/{id}:append @body.values[][] (1 ep)
  flow: GET {id}/values/{id} .values[][] -> PUT {id}/values/{id} @body.values[][] (1 ep)
  flow: googleapis:GET drive/v3/files .files[].id -> GET v4/spreadsheets/{id} @path.p0 (39 ep)
  flow: googleapis:GET drive/v3/files .files[].id -> GET {id}/values/{id} @path.p0 (26 ep)
  flow: googleapis:GET drive/v3/files .files[].id -> GET spreadsheets/{id}/values:batchGet @path.p0 (25 ep)
  flow: gmail:GET {id}/messages/{id} .body_plain~ -> GET v4/spreadsheets/{id} @path.p0 (2 ep)
  flow: salesforce:POST v61.0/sobjects/Lead .id -> PUT {id}/values/{id} @body.values[][] (1 ep)
  flow: PUT {id}/values/{id} .updatedData.values[][] -> PUT {id}/values/{id} @body.values[][] (1 ep)
  flow: gmail:GET {id}/messages/{id} .body_plain~ -> GET {id}/values/{id} @path.p0 (1 ep)
  flow: gmail:GET {id}/messages/{id} .body_plain~ -> GET spreadsheets/{id}/values:batchGet @path.p0 (1 ep)
  flow: GET v4/spreadsheets/{id} .sheets[].properties.sheetId -> GET {id}/values/{id} @path.p1 (1 ep)
  flow: GET spreadsheets/{id}/values:batchGet .valueRanges[].range -> GET spreadsheets/{id}/values:batchGet @params.ranges[] (1 ep)

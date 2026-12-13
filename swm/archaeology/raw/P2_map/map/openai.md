# openai (automationbench)

Hosts: api.openai.com. Seen in 5 episodes (7 calls); scopes: ab/sales (5).

## Write routes

  POST v1/chat/completions body(model!:id, messages[].content!, messages[].role!, temperature:float|int, response_format.type) -> {choices[]{finish_reason,index,message}, created, id, model, object, usage} (5 ep)
  POST v1/responses body(input, instructions, model:id) -> {created_at, id, max_output_tokens, model, object, output[]{content,id,role,status}, +6} (1 ep)

## Read routes

  (none)

## Identifier formats

  POST v1/chat/completions .id: resp_aNaNaNaNa, resp_aNaNa, resp_NaNaNaNaNa
  POST v1/responses .id: resp_aNaNaNaN
  POST v1/responses .output[].id: msg_aNaNaN

## Error -> fix

  (none)

## Errors never fixed

  (none)

## Data flow (value used here came from)

  flow: gmail:GET {id}/messages/{id} .body_plain -> POST v1/chat/completions @body.messages[].content (1 ep)

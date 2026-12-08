# API

[README](../README.md) · [Run guide](how-to-run.md) · [Prompts](prompt.md)

## GET /health

Checks Ollama/model availability and Wikidata MCP. Returns 200 when both are available, otherwise 503.

## POST /analyze

### Request

```json
{"text": "Alan Turing was a human.", "max_rdf_attempts": 3, "request_id": "request-123"}
```

`text` is required and cannot be blank. `max_rdf_attempts` is an integer clamped to 1-3, defaulting to 3. `request_id` is an optional string for log correlation; a UUID is generated when omitted. It does not deduplicate requests. `prompt_name` and `system_prompt_name` are optional paths restricted to the `prompt/` directory.

### Processing and response

All model calls use `/api/generate`. Grounding sets `format` to a JSON Schema derived from the discovered MCP tool names and argument schemas; RDF generation does not send a `format` field. With grounding enabled, the prompt includes the MCP tool catalog and asks for JSON tool requests or `{"grounding_complete":true}`. The application executes requested tools through MCP and supplies their results in subsequent prompts. The RDF phase then asks for a complete RDF string as raw Turtle. JSON wrappers and JSON triples arrays are invalid RDF output.

RDFLib parses the model string and serializes the graph as Turtle. The HTTP response includes `text`, `rdf`, `prompt_name`, `system_prompt_name`, `source_attribution`, and `mcp_calls` in execution order; `rdf` contains RDFLib's serialized string. Formatting, prefix order, repeated statements and literal spelling may change during serialization. Validation checks Turtle parsing and nonempty graph content, without an additional namespace, relationship or datatype policy. Syntax validation does not guarantee factual accuracy.

Empty RDF, invalid Turtle, or a JSON-wrapped RDF response triggers another attempt with feedback. There are at most three RDF attempts in total, reusing completed lookups. Generation stops immediately on valid output.

The `source_attribution` field is a fixed label, not proof of a successful lookup; inspect `mcp_calls` for actual consultations. Each audit entry includes `name`, `arguments`, `result`, `model_result` and `isError`. `model_result` is the evidence shown to the model, with configured truncation.

Malformed grounding JSON or an invalid action receives correction feedback, with at most three invalid replies within the grounding round limit. Exhausting that reply budget returns HTTP 422 with `error: "Wikidata grounding failed."`, `attempts` and `details`. Grounding corrections have their own budget and do not consume RDF attempts. Model tool-argument schema errors are returned to the model as feedback without a remote call. Transport failures, invalid server schemas and phase-limit failures return HTTP 502/504 as appropriate. The RDF phase itself cannot dispatch tools. `REQUIRE_WIKIDATA_MCP=false` skips grounding but does not disable the MCP health check.

### Status codes

| Status | Reason |
|---|---|
| 200 | Analysis completed. |
| 400 | Invalid request body or fields. |
| 404 | Prompt file not found. |
| 422 | RDF attempts exhausted, or three invalid grounding replies. The error identifies the phase. |
| 502 | External failure, invalid tool, or MCP phase limit exceeded. |
| 504 | External call timed out. |


## Configuration and logs

Configure the application in `.env`, using [`.env.example`](../.env.example) as a reference. Logs are stored in `logs/`. Model requests and responses use `llm_generation_request` and `llm_generation_response`; tool audit entries use `wikidata_tool_result`. RDF outcomes use `rdf_validated` and `rdf_validation_failed`; invalid grounding replies use `grounding_validation_failed` with the full raw response and error. See the [prompt guide](prompt.md#implementation-and-logs) for the current client interface and log contents.

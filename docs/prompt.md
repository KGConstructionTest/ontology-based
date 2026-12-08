# Prompts, MCP grounding and RDF processing

[README](../README.md) | [API](analyze.md) | [Testing](how-to-test.md)

## Templates

| Setting | Default path under `prompt/` |
| --- | --- |
| `DEFAULT_SYSTEM_PROMPT_NAME` | `system/knowledge_graph.txt` |
| `DEFAULT_PROMPT_NAME` | `prompts/few-shot.txt` |
| RDF retry template | `prompts/retry.txt` |

The [system prompt](../prompt/system/knowledge_graph.txt), examples, remaining task instructions and retry template match prompt-based. The [few-shot template](../prompt/prompts/few-shot.txt) differs by exactly one added sentence:

> Use Wikidata MCP during grounding to resolve entities before generating the RDF graph.

The combined-workspace regression check verifies that removing only this sentence makes the few-shot files identical. The system and retry files must remain identical without any removal.

## Grounding phase

All model requests use `/api/generate`. Grounding alone sets `format` to a JSON Schema derived from the discovered MCP catalog, constraining tool names, argument shapes and the completion marker; RDF requests never set `format`. The application includes the discovered MCP tool catalog, a grounding-only instruction and the complete source text in the prompt. The RDF few-shot task and its examples are excluded from this phase to avoid conflicting output instructions. It accepts either a tool request, for example:

```json
{"tool_calls":[{"function":{"name":"search_items","arguments":{"query":"Alan Turing"}}}]}
```

or the completion marker:

```json
{"grounding_complete":true}
```

The example illustrates the protocol; available tool names and argument schemas come from MCP discovery. The application validates the requested name and argument object, checks arguments against the published schema, executes the actual MCP call, and supplies its result in the next prompt. This is an application-managed protocol; no native `tools` field is sent to Ollama.

Dependent entity lookups must use IDs returned by earlier visible evidence. An unsupported lookup ID produces feedback without a remote lookup. `MAX_TOOL_ROUNDS`, `MAX_TOOL_CALLS` and `MAX_TOOL_RESULT_CHARS` bound this phase. Tool argument/schema checks are separate from RDF validation.

`REQUIRE_WIKIDATA_MCP=true` offers grounding, but the model can return the completion marker without a consultation. Setting it to `false` skips grounding; `/health` still checks Ollama and MCP. Malformed grounding JSON and invalid action shapes receive correction feedback containing the full latest response and error. Up to three invalid grounding replies are allowed within `MAX_TOOL_ROUNDS`; the third raises HTTP 422 with `Wikidata grounding failed.` Successful MCP results are retained, and older correction messages are replaced. This budget is separate from the three RDF attempts. Model argument-schema errors become tool feedback without executing the invalid request. Transport failures, malformed server schemas and phase limits still return HTTP 502/504 as appropriate.

## RDF phase

The task contains the complete original text and the same examples as prompt-based, plus the single MCP instruction. Tool result messages are supplied as data in a separate `<<<WIKIDATA_MCP_EVIDENCE>>>` block before the task. Grounding instructions, tool-request messages, completion markers and discarded drafts are excluded from the RDF context.

The RDF phase cannot execute tools. RDF correction retains the evidence without repeating lookups. If there are no tool results, only the ontology task is sent; compared with prompt-based, its sole template difference is the MCP sentence. The complete HTTP prompts can therefore differ because one pipeline has retrieved evidence, even though their extraction templates differ by only one sentence.

## RDF output and validation

The RDF generation stage uses Ollama's `/api/generate`, with `model`, `system`, `prompt`, `options` and `stream=false`. No `format`, JSON Schema or grammar is sent for RDF generation.

The model returns the RDF string itself as raw Turtle. RDFLib parses it, the service rejects an empty graph, and RDFLib serializes the graph with `graph.serialize(format="turtle")`. The HTTP API places that serialized string in its `rdf` field.

Validation has no additional namespace, relationship, datatype or QID-provenance policy. A label-only graph is accepted. RDFLib datatype warnings alone do not trigger a retry. Prefix names and order, labels, explicit triples and source-supported facts are prompt instructions, rather than extra parser checks. A used prefix must still be declared for Turtle to parse.

Serialization may reorder prefixes and statements, use Turtle abbreviations, remove duplicate statements and normalize literal values. The serialized HTTP value need not match the model text byte for byte. JSON envelopes, JSON-quoted RDF strings, triples arrays and Markdown fences are not extracted or repaired; they fail Turtle parsing.

## RDF retries

There are up to three RDF attempts, including the initial response. `max_rdf_attempts` can lower that limit and is clamped to 1-3. With three attempts, the second uses the original task, complete latest response and parser error through `prompts/retry.txt`; the final attempt regenerates from the original task through `prompts/regenerate.txt`, excluding invalid drafts and parser excerpts to reduce copying. With a two-attempt budget, the second attempt is regeneration. Both strategies preserve the source, system prompt, model parameters and completed MCP evidence. Raw failures and errors remain in the logs. No additional attempt is introduced.

Focused diagnostics can identify parser lines, missing objects, unbound prefixes, incomplete statements, bare numeric datatype suffixes, prose, extra tokens, four-resource statements and repeated complete statements. Four-resource feedback identifies the actual lines and explains why renaming a predicate does not remove an extra term. They provide feedback without modifying the graph. The retry builder is RDF-only; it has no NED correction mode or diagnostics for the removed datatype-lexical validator. Both projects use the same [retry template](../prompt/prompts/retry.txt).

## Loading and changes

Prompt files are loaded per request. Restart the API after Python changes. Docker images contain copies of the source and prompts, so rebuild and recreate a running service after either changes. Historical logs retain the prompts used at the time; `system_prompt_sha256` identifies the actual system text sent.

## Implementation and logs

[OntologyKnowledgeGraphService](../src/ontology_based/application/services.py) uses [OllamaGenerateClient.generate_conversation](../src/ontology_based/infrastructure/ollama_client.py) for both phases. The adapter calls `generate` at `/api/generate` and returns assistant content and optional tool actions directly. It has no chat-response envelope or legacy chat method. [model_response_to_turtle](../src/ontology_based/domain/structured_rdf.py) handles RDFLib parsing and serialization.

`logs/analyze_log.jsonl` records `llm_generation_request`, `llm_generation_response`, `wikidata_tool_result`, `rdf_validated`, `rdf_validation_failed`, `grounding_validation_failed` and request lifecycle events. Model-request events identify the phase and system-prompt hash. `logs/ollama_responses.jsonl` records raw response strings, logical conversation messages and parsed tool actions, including replies that fail grounding validation. When supplied by Ollama, `done_reason`, `eval_count` and `prompt_eval_count` are retained to distinguish truncation from malformed output. JSON parsing errors include the decoder message, line and column. Each `grounding_validation_failed` event includes the attempt, full response and error. The HTTP `mcp_calls` audit retains results in execution order, including the truncated model-visible `model_result` and rejected lookup feedback. Correlation uses `request_id`.

The HTTP `source_attribution` label is fixed metadata; inspect `mcp_calls` to determine whether a consultation actually occurred. Successful parsing does not establish that graph IDs came from evidence or that the extracted facts are correct.

Missing-object feedback explains that extending a predicate name still leaves a two-term statement, gives a generic invalid/valid three-term example, and asks the model to check every statement. Both base prompts demonstrate coordinated actions with separate object terms. Corrections are generated by the model; the application never invents an object or repairs Turtle before RDFLib parsing.

The shared few-shot prompt also demonstrates coordinated actions (a workshop creates furniture while repairing tools) as two complete triples. Retry diagnostics list each detected two-term resource statement with its actual subject, predicate and `object=MISSING`, including statements after the first parser error. The final retry instruction asks for re-extraction from the original source rather than copying the invalid draft. These diagnostics do not supply or invent object values.

For excess resource terms, retry diagnostics enumerate every actual term and report the count instead of just quoting the line. The shared prompt models linking-verb relation phrases with one property (for example, `kg:part_of`). Corrections must rebuild the relation from source, rather than rename an extra term or remove its final object. This applies to arbitrary source texts; there are no entity-specific rewrite rules.

The shared instructions no longer recommend a generic `kg:is` property for relation phrases. A linking verb belongs to the phrase represented by a single source-derived property. This is a generation instruction; RDFLib validation still accepts any syntactically valid RDF predicate. The corrective retry preserves the complete invalid draft and parser error as correction context and ends with the original task. The final regeneration prompt contains only fresh extraction instructions and the original task; invalid drafts remain in logs.

Excess-term diagnostics recognize quoted literals with language tags or datatype suffixes as single RDF objects, so they also identify an extra resource immediately before a literal. RDF-type prefix errors explain the standard `a` keyword or its RDF namespace declaration. An intransitive activity may use a source-derived literal rather than an invented recipient. These are correction instructions, not local graph rewrites or additional validation policies.

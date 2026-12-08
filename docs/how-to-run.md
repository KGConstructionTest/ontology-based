# Run guide

[README](../README.md) · [API](analyze.md) · [Testing](how-to-test.md)

## Requirements

Use Python 3.12, a running Ollama instance and access to Wikidata MCP. All LLM calls use `/api/generate`; the model requests MCP actions through a prompted JSON protocol with grounding-only JSON output mode. Run all commands from `ontology-based/` in the combined workspace, or the repository root if this project is checked out separately.

## Install

PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
```

Bash (Linux/macOS):

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
```

## Configure and start

Copy [.env.example](../.env.example) only if `.env` does not exist:

```powershell
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

Bash equivalent: `test -f .env || cp .env.example .env`.

Edit the model, endpoints, limits, and log paths in `.env`. The application loads this file automatically. Keep Ollama running (start `ollama serve` in a separate terminal if necessary), then run:

```powershell
ollama pull llama3.1:8b
python -m ontology_based
```

If you change the model in `.env`, pull that model instead. The default address is `http://127.0.0.1:5100`.

## Verify

From another terminal:

```powershell
Invoke-RestMethod http://127.0.0.1:5100/health
```

Bash equivalent: `curl http://127.0.0.1:5100/health`. Once healthy, send the [README request](../README.md#usage). See the [API](analyze.md) for error codes.

## Pipeline settings

The two generation APIs use these defaults in their configuration and `.env.example` files. Settings in an existing `.env` can override them.

| Setting | Default |
| --- | --- |
| `DEFAULT_PROMPT_NAME` | `prompts/few-shot.txt` |
| `DEFAULT_SYSTEM_PROMPT_NAME` | `system/knowledge_graph.txt` |
| `OLLAMA_API_URL` | `http://localhost:11434` |
| `OLLAMA_MODEL` | `llama3.1:8b` |
| `OLLAMA_SEED` | `42` |
| `OLLAMA_TEMPERATURE` | `0` |
| `OLLAMA_TOP_K` / `OLLAMA_TOP_P` / `OLLAMA_MIN_P` | `1` / `1` / `0` |
| `OLLAMA_NUM_CTX` / `OLLAMA_NUM_PREDICT` | `8192` / `2048` |
| `OLLAMA_TIMEOUT_SECONDS` | `660` seconds per model call |
| `OLLAMA_STOP` | Empty; no stop sequence |

Use a base Ollama URL; the client calls `/api/generate`. The ontology adapter uses the same endpoint for grounding and RDF. The model must return an RDF string as raw Turtle for the RDF stage. RDFLib parses it, rejects an empty graph and serializes the graph as Turtle in the HTTP `rdf` field. JSON wrappers are invalid RDF output.

Both pipelines use RDF retries with `max_rdf_attempts` clamped to 1-3. Ontology additionally corrects up to three invalid grounding replies within `MAX_TOOL_ROUNDS`; that separate budget does not repeat successful lookups. A complete request may include several model calls, so the per-call timeout is not a total analysis budget. See the [prompt guide](prompt.md) for the exact template difference and parser behavior.

Ontology-specific settings:

| Setting | Default / purpose |
| --- | --- |
| `WIKIDATA_MCP_URL` | `https://wd-mcp.wmcloud.org/mcp/` |
| `WIKIDATA_MCP_TOOLS` | `search_items,get_instance_and_subclass_hierarchy` |
| `WIKIDATA_LANGUAGE` | `en` |
| `WIKIDATA_TIMEOUT_SECONDS` | `60` seconds per MCP HTTP call |
| `WIKIDATA_USER_AGENT` | `ontology-based-agent/1.0` |
| `REQUIRE_WIKIDATA_MCP` | `true`; enable the grounding phase |
| `MAX_TOOL_ROUNDS` | `8` model rounds during grounding |
| `MAX_TOOL_CALLS` | `4` executed/recorded actions across grounding |
| `MAX_TOOL_RESULT_CHARS` | `1500` characters per model-visible result, plus a truncation marker |

The model can finish grounding without a tool call. Disabling grounding skips that phase, while `/health` still checks both dependencies. RDF retries reuse the results and do not repeat MCP consultations. Native tool-calling support in the model API is not required; the model must follow the prompted grounding JSON protocol.

## Logs and troubleshooting

Runtime log directories are created automatically. Inspect `logs/analyze_log.jsonl` for request events and `logs/ollama_responses.jsonl` for model responses. Ontology uses `llm_generation_request` and `llm_generation_response` events; these replace the old chat event names.

- For HTTP 503, inspect the health response and check the configured dependencies.
- For timeouts, check the service endpoints and adjust the relevant timeout in `.env`.
- For invalid RDF (HTTP 422), inspect `rdf_validation_failed` events and the generation token limit.
- For invalid grounding replies (HTTP 422), inspect `grounding_validation_failed` and the raw response log.
- For grounding transport/schema/limit failures (HTTP 502), inspect `llm_generation_request` and `wikidata_tool_result`, the returned error, the discovered schemas and MCP limits.
- After changing dependencies, reinstall with `python -m pip install -e ".[dev]"`.

After source or prompt changes in Docker, rebuild and recreate the service from the workspace root:

```bash
docker compose up -d --build ontology-based
```


### Total analysis deadline

`OLLAMA_TIMEOUT_SECONDS` is also the total analysis budget (660 seconds by default), including grounding and RDF attempts. Each Ollama request and, in ontology-based, each MCP request uses the smaller of its configured timeout and the remaining analysis time. Budget state is isolated per request. An exhausted budget returns HTTP 504 before starting another model call; three attempts are a maximum, not a guarantee that all fit in the deadline. The default notebook read timeout is 700 seconds.

# Tests and quality checks

[README](../README.md) · [Run guide](how-to-run.md)

## Setup

Use Python 3.12 and activate the project virtual environment as described in the [run guide](how-to-run.md). Run from this project directory:

```powershell
python -m pip install -e ".[dev]"
```

## Automated checks

Run the same checks as CI, in this order:

```powershell
python -m ruff format --check .
python -m ruff check .
python -m pyright
python -m pytest
```

These commands also work in Bash. Formatting and lint checks do not modify files. To apply formatting intentionally, run `python -m ruff format .`.

## Test coverage

Tests cover `/api/generate` payloads, prompted grounding actions, real service/client integration with simulated IO, MCP dispatch and result reuse, invalid-grounding correction and exhaustion, raw invalid-response logging, RDFLib parsing/serialization, arbitrary declared namespaces, label-only graphs and RDF retry behavior. The generation adapter returns assistant content directly, without a chat envelope.

External services are replaced with test doubles; these tests do not need a running Ollama instance or live Wikidata. Removed NED retry modes and retired datatype-lexical validation are no longer part of either pipeline.

Run only unit tests with `python -m pytest tests/unit`, or integration tests with `python -m pytest tests/integration`.

## Combined-workspace checks

With the notebook requirements installed, run from the combined workspace root:

```powershell
python -m unittest discover -s notebooks/tests -v
```

These checks verify the single MCP sentence in the ontology few-shot template, identical system/retry files, matching prompt paths and LLM defaults, expanded Compose settings, notebook generation, evaluation and resume behavior. Project virtual environments are used for client request capture; missing environments cause those captures to be skipped.

## Live verification

Start the dependencies and API following the [run guide](how-to-run.md). Check `GET /health`, then send the [README example](../README.md#usage). Inspect the RDF and JSONL logs, including the response's `mcp_calls`. Live checks depend on model behavior and network availability and are not part of CI.

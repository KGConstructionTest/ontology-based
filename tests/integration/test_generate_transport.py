"""Exercise real service/client boundaries with simulated Ollama and MCP IO."""

import json
from unittest.mock import Mock

import pytest
from rdflib import Graph
from rdflib.compare import isomorphic

from ontology_based.application.services import OntologyKnowledgeGraphService
from ontology_based.config import OllamaClientConfig
from ontology_based.domain.errors import GroundingValidationError
from ontology_based.domain.models import AnalyzeRequest
from ontology_based.infrastructure.ollama_client import OllamaGenerateClient
from ontology_based.infrastructure.prompt_repository import PromptRepository


def test_generate_executes_mcp_and_retries_rdf_without_repeating_grounding(monkeypatch, tmp_path):
    raw = (
        "@prefix ex: <urn:example:> .\n"
        "ex:alice ex:knows ex:bob .\n"
        "ex:alice ex:knows ex:bob .\n"
        'ex:alice ex:name "Alice"@en .'
    )
    tool = {"type": "function", "function": {"name": "search_items", "parameters": {"type": "object"}}}
    outputs = iter(
        [
            json.dumps(
                {"tool_calls": [{"function": {"name": "search_items", "arguments": {"query": "Alice"}}}]}
            ),
            '{"grounding_complete":true}',
            "not valid Turtle",
            raw,
        ]
    )
    requests = []

    def post(url, *, json, timeout):
        requests.append((url, json, timeout))
        response = Mock(status_code=200)
        response.json.return_value = {"response": next(outputs), "model": "test"}
        return response

    monkeypatch.setattr("ontology_based.infrastructure.ollama_client.requests.post", post)
    wikidata = Mock()
    wikidata.ollama_tools.return_value = [tool]
    wikidata.call_tool.return_value = '[{"id":"Q700001","label":"Alice"}]'
    service = OntologyKnowledgeGraphService(
        PromptRepository(),
        "prompts/few-shot.txt",
        "system/knowledge_graph.txt",
        OllamaGenerateClient(OllamaClientConfig(jsonl_path=tmp_path / "ollama.jsonl")),
        wikidata,
    )
    result = service.analyze(AnalyzeRequest(text="Alice knows Bob."))

    wikidata.call_tool.assert_called_once_with("search_items", {"query": "Alice"})
    assert len(requests) == 4
    for index, (url, payload, timeout) in enumerate(requests):
        assert url == "http://localhost:11434/api/generate"
        expected = {"model", "system", "prompt", "stream", "options"}
        assert set(payload) == (expected | {"format"} if index < 2 else expected)
        if index < 2:
            assert payload["format"]["oneOf"]
        assert payload["stream"] is False
        assert 0 < timeout <= 3600
    assert "Q700001" in requests[1][1]["prompt"]
    assert "Q700001" in requests[-1][1]["prompt"]
    task = PromptRepository().load_prompt("prompts/few-shot.txt").replace("${USER_TEXT}", "Alice knows Bob.")
    assert requests[2][1]["prompt"].endswith(task)
    assert "Current stage: Wikidata grounding only" not in requests[2][1]["prompt"]
    assert requests[2][1]["prompt"].count(task) == 1
    assert raw != result.rdf
    actual = Graph().parse(data=result.rdf, format="turtle")
    assert len(actual) == 2
    assert isomorphic(actual, Graph().parse(data=raw, format="turtle"))
    assert len(result.mcp_calls) == 1


@pytest.mark.parametrize("grounding", [False, True])
def test_generation_without_evidence_sends_exact_shared_task(monkeypatch, tmp_path, grounding):
    raw = "<urn:alice> <urn:knows> <urn:bob> ."
    outputs = iter(['{"grounding_complete":true}', raw] if grounding else [raw])
    captured = []

    def post(url, *, json, timeout):
        captured.append(json)
        response = Mock(status_code=200)
        response.json.return_value = {"response": next(outputs)}
        return response

    monkeypatch.setattr("ontology_based.infrastructure.ollama_client.requests.post", post)
    wikidata = Mock()
    wikidata.ollama_tools.return_value = [{"function": {"name": "search_items"}}]
    repository = PromptRepository()
    service = OntologyKnowledgeGraphService(
        repository,
        "prompts/few-shot.txt",
        "system/knowledge_graph.txt",
        OllamaGenerateClient(OllamaClientConfig(jsonl_path=tmp_path / "ollama.jsonl")),
        wikidata,
        require_mcp=grounding,
    )
    service.analyze(AnalyzeRequest(text="Alice knows Bob."))
    assert captured[-1]["prompt"] == repository.load_prompt("prompts/few-shot.txt").replace(
        "${USER_TEXT}", "Alice knows Bob."
    )
    assert captured[-1]["system"] == repository.load_prompt("system/knowledge_graph.txt")
    wikidata.call_tool.assert_not_called()


@pytest.mark.parametrize(
    "action",
    [
        "not JSON",
        '{"grounding_complete":false}',
        '{"tool_calls":[]}',
        '{"tool_calls":[{"function":{"name":"unknown","arguments":{}}}]}',
        '{"tool_calls":[{"function":{"name":"search_items","arguments":"{}"}}]}',
    ],
)
def test_grounding_rejects_malformed_or_unavailable_tool_requests(monkeypatch, tmp_path, action):
    response = Mock(status_code=200)
    response.json.return_value = {"response": action}
    monkeypatch.setattr(
        "ontology_based.infrastructure.ollama_client.requests.post", Mock(return_value=response)
    )
    client = OllamaGenerateClient(OllamaClientConfig(jsonl_path=tmp_path / "ollama.jsonl"))
    with pytest.raises(RuntimeError, match="Grounding"):
        client.generate_conversation(
            [{"role": "user", "content": "Alice"}], tools=[{"function": {"name": "search_items"}}]
        )
    logged = json.loads((tmp_path / "ollama.jsonl").read_text(encoding="utf-8"))
    assert logged["response"] == action


def test_grounding_corrects_invalid_replies_and_preserves_real_evidence(monkeypatch, tmp_path):
    source = "A maker uses a tool."
    first_invalid = "<urn:maker> <urn:uses> <urn:tool> ."
    second_invalid = "The lookup is complete."
    call = {"tool_calls": [{"function": {"name": "search_items", "arguments": {"query": "maker"}}}]}
    rdf = "@prefix ex: <urn:example:> .\nex:maker ex:uses ex:tool ."
    outputs = iter([first_invalid, json.dumps(call), second_invalid, '{"grounding_complete":true}', rdf])
    captured = []

    def post(url, *, json, timeout):
        captured.append(json)
        response = Mock(status_code=200)
        response.json.return_value = {"response": next(outputs)}
        return response

    monkeypatch.setattr("ontology_based.infrastructure.ollama_client.requests.post", post)
    wikidata = Mock()
    wikidata.ollama_tools.return_value = [{"function": {"name": "search_items"}}]
    wikidata.call_tool.return_value = '[{"id":"Q700001","label":"maker"}]'
    repository = PromptRepository()
    service = OntologyKnowledgeGraphService(
        repository,
        "prompts/few-shot.txt",
        "system/knowledge_graph.txt",
        OllamaGenerateClient(OllamaClientConfig(jsonl_path=tmp_path / "ollama.jsonl")),
        wikidata,
    )
    result = service.analyze(AnalyzeRequest(text=source))
    assert len(captured) == 5
    assert "Example response:" not in captured[0]["prompt"]
    assert source in captured[0]["prompt"]
    assert first_invalid in captured[1]["prompt"]
    assert second_invalid in captured[3]["prompt"]
    assert first_invalid not in captured[3]["prompt"]
    assert "Q700001" in captured[3]["prompt"]
    assert "Q700001" in captured[4]["prompt"]
    assert first_invalid not in captured[4]["prompt"]
    assert second_invalid not in captured[4]["prompt"]
    assert captured[4]["prompt"].endswith(
        repository.load_prompt("prompts/few-shot.txt").replace("${USER_TEXT}", source)
    )
    wikidata.call_tool.assert_called_once_with("search_items", {"query": "maker"})
    assert len(Graph().parse(data=result.rdf, format="turtle")) == 1
    logged = [
        json.loads(line) for line in (tmp_path / "ollama.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert [entry["response"] for entry in logged] == [
        first_invalid,
        json.dumps(call),
        second_invalid,
        '{"grounding_complete":true}',
        rdf,
    ]


def test_grounding_stops_after_three_invalid_replies_without_rdf_generation(monkeypatch, tmp_path):
    response = Mock(status_code=200)
    response.json.return_value = {"response": "invalid grounding response"}
    post = Mock(return_value=response)
    monkeypatch.setattr("ontology_based.infrastructure.ollama_client.requests.post", post)
    wikidata = Mock()
    wikidata.ollama_tools.return_value = [{"function": {"name": "search_items"}}]
    service = OntologyKnowledgeGraphService(
        PromptRepository(),
        "prompts/few-shot.txt",
        "system/knowledge_graph.txt",
        OllamaGenerateClient(OllamaClientConfig(jsonl_path=tmp_path / "ollama.jsonl")),
        wikidata,
    )
    with pytest.raises(GroundingValidationError) as failure:
        service.analyze(AnalyzeRequest(text="A maker uses a tool."))
    assert failure.value.attempts == 3
    assert post.call_count == 3
    wikidata.call_tool.assert_not_called()


@pytest.mark.parametrize("suffix", ["", "/", "/api/generate/", "/api/chat", "/api/tags"])
def test_generate_normalizes_configured_endpoint(monkeypatch, suffix):
    response = Mock(status_code=200)
    response.json.return_value = {"response": "<urn:s> <urn:p> <urn:o> ."}
    post = Mock(return_value=response)
    monkeypatch.setattr("ontology_based.infrastructure.ollama_client.requests.post", post)
    client = OllamaGenerateClient(OllamaClientConfig(url="http://ollama:11434" + suffix))
    client.generate("system", "source")
    assert post.call_args.args[0] == "http://ollama:11434/api/generate"


@pytest.mark.parametrize(
    "payload", [{}, {"response": None}, {"response": []}, {"message": {"content": "RDF"}}]
)
def test_generate_requires_a_string_response(monkeypatch, payload):
    response = Mock(status_code=200)
    response.json.return_value = payload
    monkeypatch.setattr(
        "ontology_based.infrastructure.ollama_client.requests.post", Mock(return_value=response)
    )
    with pytest.raises(RuntimeError, match="string response"):
        OllamaGenerateClient(OllamaClientConfig()).generate("system", "source")

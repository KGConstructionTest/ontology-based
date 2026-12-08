import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from ontology_based.config import OllamaClientConfig
from ontology_based.infrastructure.ollama_client import OllamaGenerateClient


class StubResponse:
    status_code = 200

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict:
        return {"model": "test", "response": "{}"}


def test_generate_conversation_leaves_rdf_output_format_unforced(monkeypatch, tmp_path: Path):
    captured = {}

    def fake_post(url, json, timeout):
        captured.update(json)
        captured["url"] = url
        return StubResponse()

    monkeypatch.setattr("ontology_based.infrastructure.ollama_client.requests.post", fake_post)
    client = OllamaGenerateClient(
        OllamaClientConfig(url="http://ollama:11434", jsonl_path=tmp_path / "responses.jsonl")
    )

    client.generate_conversation([{"role": "user", "content": "build graph"}])

    assert "format" not in captured
    assert captured["options"]["num_predict"] == 2048
    assert captured["options"] == client.config.options
    assert captured["prompt"] == "build graph"
    assert captured["system"] == ""
    assert captured["url"] == "http://ollama:11434/api/generate"
    assert "tools" not in captured
    assert "messages" not in captured


def test_generate_conversation_appends_jsonl_with_nested_messages_and_tool_calls(monkeypatch, tmp_path):
    messages = [{"role": "user", "content": "S\u00e3o Paulo\nBrazil"}]
    tool_calls = [{"function": {"name": "search_items", "arguments": {"query": "S\u00e3o Paulo"}}}]
    response_data = {
        "model": "test-model",
        "created_at": "2026-11-09T12:00:00Z",
        "response": json.dumps({"tool_calls": tool_calls}),
    }
    monkeypatch.setattr(StubResponse, "json", lambda self: response_data)
    monkeypatch.setattr(
        "ontology_based.infrastructure.ollama_client.requests.post", lambda *a, **kw: StubResponse()
    )
    path = tmp_path / "logs" / "responses.jsonl"
    client = OllamaGenerateClient(OllamaClientConfig(jsonl_path=path))
    client.generate_conversation(messages, tools=[{"function": {"name": "search_items"}}])
    client.generate_conversation(messages, tools=[{"function": {"name": "search_items"}}])

    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert [json.loads(line) for line in lines] == [
        {
            "model": "test-model",
            "messages": messages,
            "response": json.dumps({"tool_calls": tool_calls}),
            "tool_calls": tool_calls,
            "created_at": "2026-11-09T12:00:00Z",
        }
    ] * 2


def test_generate_conversation_succeeds_when_jsonl_cannot_be_written(monkeypatch, tmp_path):
    monkeypatch.setattr(
        "ontology_based.infrastructure.ollama_client.requests.post", lambda *a, **kw: StubResponse()
    )
    blocked = tmp_path / "blocked"
    blocked.write_text("file instead of directory", encoding="utf-8")
    client = OllamaGenerateClient(OllamaClientConfig(jsonl_path=blocked / "responses.jsonl"))
    assert client.generate_conversation([{"role": "user", "content": "Example"}])["content"] == "{}"
    assert client._logging_disabled


@pytest.mark.parametrize("suffix", ["", "/", "/api/chat", "/api/chat/", "/api/generate", "/api/tags"])
def test_health_uses_base_url_for_configured_ollama_endpoints(monkeypatch, suffix):
    response = Mock()
    response.json.return_value = {"models": [{"name": "llama3.1:8b"}]}
    get = Mock(return_value=response)
    monkeypatch.setattr("ontology_based.infrastructure.ollama_client.requests.get", get)
    client = OllamaGenerateClient(OllamaClientConfig(url="http://ollama:11434" + suffix))
    assert client.health_check()["status"] == "ok"
    get.assert_called_once_with("http://ollama:11434/api/tags", timeout=5)


@pytest.mark.parametrize(
    "removed_options",
    [
        {"num_predict": 1},
        {"response_format": {"type": "object"}},
        {"response_format": None},
    ],
)
def test_generate_conversation_rejects_removed_per_call_options_before_http(monkeypatch, removed_options):
    post = Mock()
    monkeypatch.setattr("ontology_based.infrastructure.ollama_client.requests.post", post)
    client = OllamaGenerateClient(OllamaClientConfig())
    with pytest.raises(TypeError, match="unexpected keyword argument"):
        client.generate_conversation([], **removed_options)
    post.assert_not_called()


def test_only_grounding_requests_catalog_schema(monkeypatch, tmp_path):
    responses = iter(['{"grounding_complete":true}', "<urn:s> <urn:p> <urn:o> ."])
    captured = []

    def post(url, *, json, timeout):
        captured.append(json)
        response = Mock(status_code=200)
        response.json.return_value = {"response": next(responses)}
        return response

    monkeypatch.setattr("ontology_based.infrastructure.ollama_client.requests.post", post)
    client = OllamaGenerateClient(OllamaClientConfig(jsonl_path=tmp_path / "ollama.jsonl"))
    messages = [{"role": "user", "content": "source"}]
    client.generate_conversation(messages, tools=[{"function": {"name": "search_items"}}])
    client.generate_conversation(messages)
    assert captured[0]["format"]["oneOf"]
    assert "format" not in captured[1]
    assert captured[0]["options"] == captured[1]["options"]


def test_grounding_schema_enforces_real_names_arguments_and_completion():
    from jsonschema import Draft202012Validator

    from ontology_based.infrastructure.ollama_client import _grounding_schema

    parameters = {
        "type": "object",
        "properties": {"query": {"type": "string"}},
        "required": ["query"],
        "additionalProperties": False,
    }
    tools = [{"function": {"name": "search_items", "parameters": parameters}}]
    schema = _grounding_schema(tools)
    Draft202012Validator.check_schema(schema)
    validator = Draft202012Validator(schema)
    assert validator.is_valid({"grounding_complete": True})
    assert validator.is_valid(
        {"tool_calls": [{"function": {"name": "search_items", "arguments": {"query": "Example Entity"}}}]}
    )
    for name, arguments in (("catalog_tool_name", {}), ("search_items", {}), ("search_items", {"query": 1})):
        assert not validator.is_valid({"tool_calls": [{"function": {"name": name, "arguments": arguments}}]})
    assert not validator.is_valid({"tool_calls": []})
    assert not validator.is_valid({"grounding_complete": False})
    assert tools[0]["function"]["parameters"] == parameters


def test_truncated_grounding_logs_finish_metadata_and_precise_json_error(monkeypatch, tmp_path):
    from ontology_based.domain.errors import GroundingResponseError

    raw = '{"tool_calls":[{"function":{"name":"search_items","arguments":{"query":"Example Entity"}}}]'
    response = Mock(status_code=200)
    response.json.return_value = {
        "response": raw,
        "done_reason": "length",
        "eval_count": 2048,
        "prompt_eval_count": 500,
    }
    post = Mock(return_value=response)
    monkeypatch.setattr("ontology_based.infrastructure.ollama_client.requests.post", post)
    path = tmp_path / "responses.jsonl"
    client = OllamaGenerateClient(OllamaClientConfig(jsonl_path=path))
    with pytest.raises(GroundingResponseError, match=r"JSON error: .* at line 1, column"):
        client.generate_conversation([], tools=[{"function": {"name": "search_items"}}])
    log = json.loads(path.read_text(encoding="utf-8"))
    assert log["response"] == raw
    assert log["done_reason"] == "length"
    assert log["eval_count"] == 2048
    assert log["prompt_eval_count"] == 500
    assert "catalog_tool_name" not in post.call_args.kwargs["json"]["prompt"]

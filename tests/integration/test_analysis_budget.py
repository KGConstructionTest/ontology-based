from unittest.mock import Mock

import requests

from ontology_based.app import create_app
from ontology_based.config import WikidataMCPConfig
from ontology_based.domain import processing_budget as budget
from ontology_based.infrastructure.wikidata_mcp_client import WikidataMCPClient


def test_grounding_and_rdf_share_budget_and_return_504_without_queued_rdf(monkeypatch, tmp_path):
    clock = [100.0]
    monkeypatch.setattr(budget, "monotonic", lambda: clock[0])
    monkeypatch.setenv("OLLAMA_TIMEOUT_SECONDS", "20")
    monkeypatch.setenv("ANALYZE_LOG_PATH", str(tmp_path / "analysis.jsonl"))
    monkeypatch.setenv("OLLAMA_JSONL_PATH", str(tmp_path / "responses.jsonl"))
    wikidata = Mock()

    def tools():
        clock[0] += 5
        return [{"function": {"name": "search_items", "parameters": {"type": "object"}}}]

    wikidata.ollama_tools.side_effect = tools
    monkeypatch.setattr("ontology_based.app.WikidataMCPClient", lambda config: wikidata)
    calls = []

    def post(url, *, json, timeout):
        calls.append(timeout)
        clock[0] += 16
        response = Mock(status_code=200)
        response.json.return_value = {"response": '{"grounding_complete":true}'}
        return response

    monkeypatch.setattr(requests, "post", post)
    response = create_app().test_client().post("/analyze", json={"text": "A generic source."})
    assert response.status_code == 504
    assert "shared processing budget" in response.get_json()["details"]
    assert calls == [15]
    wikidata.call_tool.assert_not_called()
    assert budget.request_timeout(60) == 60


def test_mcp_http_uses_the_remaining_analysis_budget(monkeypatch):
    monkeypatch.setattr(budget, "monotonic", lambda: 100.0)
    response = Mock(status_code=200)
    response.text = "{}"
    response.json.return_value = {}
    post = Mock(return_value=response)
    monkeypatch.setattr(requests, "post", post)
    client = WikidataMCPClient(WikidataMCPConfig(timeout_seconds=60))
    with budget.processing_budget(7):
        client._post_jsonrpc({"jsonrpc": "2.0", "method": "tools/list"})
    assert post.call_args.kwargs["timeout"] == 7

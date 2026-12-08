from __future__ import annotations

from typing import Any
from unittest.mock import Mock

import pytest

from ontology_based.config import WikidataMCPConfig
from ontology_based.infrastructure.wikidata_mcp_client import WikidataMCPClient


class FakeResponse:
    def __init__(self, data: dict[str, Any], headers: dict[str, str] | None = None):
        self._data = data
        self.headers = headers or {}
        self.text = "json"
        self.encoding: str | None = None

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict[str, Any]:
        return self._data


def test_discovers_allowlisted_tools_and_calls_with_default_language(monkeypatch):
    payloads: list[dict[str, Any]] = []
    responses: list[FakeResponse] = []

    def fake_post(url, headers, json, timeout):
        payloads.append(json)
        method = json["method"]
        if method == "initialize":
            response = FakeResponse({"jsonrpc": "2.0", "id": 1, "result": {}}, {"Mcp-Session-Id": "s1"})
        elif method == "notifications/initialized":
            response = FakeResponse({})
        elif method == "tools/list":
            response = FakeResponse(
                {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "result": {
                        "tools": [
                            {
                                "name": "search_items",
                                "description": "Search items",
                                "inputSchema": {
                                    "type": "object",
                                    "properties": {"query": {"type": "string"}, "lang": {"type": "string"}},
                                },
                            },
                            {"name": "execute_sparql", "inputSchema": {"type": "object"}},
                        ]
                    },
                }
            )
        else:
            assert method == "tools/call"
            response = FakeResponse(
                {
                    "jsonrpc": "2.0",
                    "id": 3,
                    "result": {"content": [{"type": "text", "text": "Q7251: Alan Turing"}]},
                }
            )
        responses.append(response)
        return response

    monkeypatch.setattr("ontology_based.infrastructure.wikidata_mcp_client.requests.post", fake_post)
    client = WikidataMCPClient(WikidataMCPConfig(language="pt", allowed_tools=("search_items",)))

    tools = client.ollama_tools()
    result = client.call_tool("search_items", {"query": "Alan Turing"})

    assert [tool["function"]["name"] for tool in tools] == ["search_items"]
    assert result == "Q7251: Alan Turing"
    call_payload = next(payload for payload in payloads if payload["method"] == "tools/call")
    assert call_payload["params"]["arguments"]["lang"] == "pt"
    assert all(tool["function"]["name"] != "execute_sparql" for tool in tools)
    assert all(response.encoding == "utf-8" for response in responses)


@pytest.fixture()
def hierarchy_client(monkeypatch):
    client = WikidataMCPClient(WikidataMCPConfig())
    client._tool_cache = [
        {
            "name": "get_instance_and_subclass_hierarchy",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "entity_id": {"type": "string"},
                    "max_depth": {"type": "integer"},
                    "lang": {"type": "string"},
                },
                "required": ["entity_id"],
                "additionalProperties": False,
            },
        }
    ]
    post = Mock(
        return_value=(
            {"result": {"content": [{"type": "text", "text": "hierarchy"}]}},
            FakeResponse({}),
        )
    )
    monkeypatch.setattr(client, "_post_jsonrpc", post)
    return client, post


@pytest.mark.parametrize("entity_id", ["Q7251", "wd:Q7251", " Q7251 "])
def test_schema_valid_arguments_are_forwarded_without_identity_or_type_normalization(
    hierarchy_client, entity_id
):
    client, post = hierarchy_client
    arguments = {"entity_id": entity_id, "max_depth": 2, "lang": "pt"}
    original = dict(arguments)
    assert client.call_tool("get_instance_and_subclass_hierarchy", arguments) == "hierarchy"
    dispatched = post.call_args.args[0]["params"]["arguments"]
    assert dispatched == original
    assert arguments == original
    assert dispatched is not arguments


@pytest.mark.parametrize("alias", ["ids", "qids", "entity_ids", "qid", "id"])
@pytest.mark.parametrize("value", [["Q7251", "Q5"], '["wd:Q7251"]', "Q7251"])
def test_argument_aliases_are_not_accepted_in_place_of_required_schema_field(hierarchy_client, alias, value):
    client, post = hierarchy_client
    arguments = {alias: value, "max_depth": 2}
    original = dict(arguments)
    with pytest.raises(ValueError, match="Invalid arguments for MCP tool"):
        client.call_tool("get_instance_and_subclass_hierarchy", arguments)
    assert arguments == original
    post.assert_not_called()


@pytest.mark.parametrize(
    "arguments",
    [
        {"entity_id": "Q7251", "max_depth": "2"},
        {"entity_id": "Q7251", "max_depth": True},
        {"entity_id": ["Q7251", "Q5"], "max_depth": 2},
        {"entity_id": "Q7251", "max_depth": 2, "qids": ["Q5"]},
        {"entity_id": "Q7251", "max_depth": 2, "extra": 1},
    ],
)
def test_schema_rejects_wrong_argument_types_and_unsupported_keys_before_dispatch(
    hierarchy_client, arguments
):
    client, post = hierarchy_client
    original = dict(arguments)
    with pytest.raises(ValueError, match="Invalid arguments for MCP tool"):
        client.call_tool("get_instance_and_subclass_hierarchy", arguments)
    assert arguments == original
    post.assert_not_called()


@pytest.mark.parametrize("arguments", ['{"entity_id":"Q7251"}', [], None, 0, False])
def test_client_requires_argument_object_without_json_string_decoding(hierarchy_client, arguments):
    client, post = hierarchy_client
    with pytest.raises(ValueError, match="arguments must be a JSON object"):
        client.call_tool("get_instance_and_subclass_hierarchy", arguments)
    post.assert_not_called()


def test_server_schema_pattern_is_enforced_without_stripping_wd_prefix(hierarchy_client):
    client, post = hierarchy_client
    client._tool_cache[0]["inputSchema"]["properties"]["entity_id"]["pattern"] = "^Q[1-9][0-9]*$"
    with pytest.raises(ValueError, match="Invalid arguments for MCP tool"):
        client.call_tool("get_instance_and_subclass_hierarchy", {"entity_id": "wd:Q7251"})
    post.assert_not_called()


def test_invalid_tool_schema_is_reported_without_dispatch(hierarchy_client):
    client, post = hierarchy_client
    client._tool_cache[0]["inputSchema"] = {"type": "unsupported"}
    with pytest.raises(RuntimeError, match="Invalid input schema"):
        client.call_tool("get_instance_and_subclass_hierarchy", {"entity_id": "Q7251"})
    post.assert_not_called()

from __future__ import annotations

import json
from typing import Any

import pytest

from ontology_based.application.services import OntologyKnowledgeGraphService, RDFValidationError
from ontology_based.domain.models import AnalyzeRequest
from ontology_based.infrastructure.request_logger import RequestLogger


class StubPromptRepository:
    def load_prompt(self, prompt_name: str) -> str:
        if prompt_name in {"prompts/retry.txt", "prompts/regenerate.txt"}:
            from ontology_based.infrastructure.prompt_repository import PromptRepository

            return PromptRepository().load_prompt(prompt_name)
        if prompt_name.startswith("system/"):
            return "Use Wikidata MCP, then return raw RDF/Turtle."
        return "Build raw RDF/Turtle for: ${USER_TEXT}"


class StubWikidata:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def ollama_tools(self) -> list[dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": "search_items",
                    "description": "search",
                    "parameters": {"type": "object"},
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "get_instance_and_subclass_hierarchy",
                    "description": "hierarchy",
                    "parameters": {"type": "object"},
                },
            },
        ]

    def call_tool(self, name: str, arguments: dict[str, Any]) -> str:
        self.calls.append((name, arguments))
        if name == "search_items":
            return '[{"id":"Q7251","label":"Alan Turing"}]'
        return '{"Q7251":{"instance_of":[{"id":"Q5","label":"human"}]}}'

    def health(self) -> dict[str, Any]:
        return {"status": "ok"}


class StubLLM:
    def __init__(self, messages: list[dict[str, Any]]) -> None:
        self.responses = list(messages)
        self.requests: list[list[dict[str, Any]]] = []
        self.tool_requests: list[list[dict[str, Any]] | None] = []

    def generate_conversation(self, messages, tools=None):
        self.requests.append(list(messages))
        self.tool_requests.append(tools)
        return self.responses.pop(0)

    def health_check(self) -> dict[str, Any]:
        return {"status": "ok"}


def tool_call(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [{"function": {"name": name, "arguments": arguments}}],
    }


def valid_rdf() -> str:
    return (
        "@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .\n"
        "@prefix wd: <http://www.wikidata.org/entity/> .\n"
        "@prefix kg: <https://example.org/wikidata-description/> .\n"
        'wd:Q7251 rdfs:label "Alan Turing"@en ; kg:is kg:human .\n'
        'kg:human rdfs:label "human"@en .'
    )


def test_analyze_uses_search_and_hierarchy_before_returning_rdf():
    wikidata = StubWikidata()
    llm = StubLLM(
        [
            tool_call("search_items", {"query": "Alan Turing"}),
            tool_call("get_instance_and_subclass_hierarchy", {"entity_id": "Q7251"}),
            {"role": "assistant", "content": valid_rdf()},
            {"role": "assistant", "content": valid_rdf()},
        ]
    )
    service = OntologyKnowledgeGraphService(
        StubPromptRepository(),
        default_prompt="prompts/few-shot.txt",
        default_system_prompt="system/knowledge_graph.txt",
        llm=llm,
        wikidata=wikidata,
    )

    response = service.analyze(AnalyzeRequest(text="Alan Turing was a human."))

    assert "wd:Q7251" in response.rdf
    assert [call[0] for call in wikidata.calls] == [
        "search_items",
        "get_instance_and_subclass_hierarchy",
    ]
    assert [call["name"] for call in response.mcp_calls] == [
        "search_items",
        "get_instance_and_subclass_hierarchy",
    ]
    assert (
        "<<<SOURCE_TEXT>>>\nAlan Turing was a human.\n<<<END_SOURCE_TEXT>>>" in llm.requests[0][1]["content"]
    )
    assert "Build raw RDF/Turtle for:" not in llm.requests[0][1]["content"]
    assert llm.requests[1][-1]["role"] == "tool"
    assert llm.tool_requests[-1] is None


def test_analyze_accepts_valid_rdf_without_tool_calls_when_tools_are_enabled():
    raw = valid_rdf().replace("Q7251", "Q700003")
    llm = StubLLM(
        [
            {"role": "assistant", "content": raw},
            {"role": "assistant", "content": raw},
        ]
    )
    wikidata = StubWikidata()
    service = OntologyKnowledgeGraphService(
        StubPromptRepository(),
        default_prompt="prompts/few-shot.txt",
        default_system_prompt="system/knowledge_graph.txt",
        llm=llm,
        wikidata=wikidata,
    )

    response = service.analyze(AnalyzeRequest(text="source entity"))

    assert_same_graph(response.rdf, raw)
    assert "wd:Q700003" in response.rdf
    assert response.mcp_calls == []
    assert wikidata.calls == []
    assert len(llm.requests) == 2
    assert llm.tool_requests[0]
    assert llm.tool_requests[1] is None
    assert not any(
        "Use the available Wikidata tools before answering" in message["content"]
        for request in llm.requests
        for message in request
    )
    assert not any(
        "The previous RDF response failed validation" in message["content"]
        for request in llm.requests
        for message in request
    )


def test_invalid_rdf_is_retried_without_requiring_duplicate_mcp_calls():
    wikidata = StubWikidata()
    llm = StubLLM(
        [
            tool_call("search_items", {"query": "Alan Turing"}),
            {"role": "assistant", "content": "not rdf"},
            {"role": "assistant", "content": "not rdf"},
            {"role": "assistant", "content": valid_rdf()},
        ]
    )
    service = OntologyKnowledgeGraphService(
        StubPromptRepository(),
        default_prompt="prompts/few-shot.txt",
        default_system_prompt="system/knowledge_graph.txt",
        llm=llm,
        wikidata=wikidata,
    )

    response = service.analyze(AnalyzeRequest(text="Alan Turing was a human.", max_rdf_attempts=2))

    assert "wd:Q7251" in response.rdf
    assert len(response.mcp_calls) == 1
    assert llm.tool_requests[-1] is None
    assert all(tools is None for tools in llm.tool_requests[2:])
    assert "fresh extraction" in llm.requests[-1][-1]["content"]
    assert "not rdf" not in llm.requests[-1][-1]["content"]


def test_invalid_rdf_is_rejected_without_local_repair():
    invalid_rdf = "wd:Q7251 kg:is wd:Q5 ."
    llm = StubLLM(
        [
            tool_call("search_items", {"query": "Alan Turing"}),
            {"role": "assistant", "content": invalid_rdf},
            {"role": "assistant", "content": invalid_rdf},
        ]
    )
    service = OntologyKnowledgeGraphService(
        StubPromptRepository(),
        default_prompt="prompts/few-shot.txt",
        default_system_prompt="system/knowledge_graph.txt",
        llm=llm,
        wikidata=StubWikidata(),
    )

    with pytest.raises(RDFValidationError):
        service.analyze(AnalyzeRequest(text="Alan Turing was a human.", max_rdf_attempts=1))


def test_limits_tool_calls_and_result_context():
    wikidata = StubWikidata()
    requested_calls = [
        {
            "function": {
                "name": "search_items",
                "arguments": {"query": f"entity {index}"},
            }
        }
        for index in range(6)
    ]
    llm = StubLLM(
        [
            {"role": "assistant", "content": "", "tool_calls": requested_calls},
            {"role": "assistant", "content": valid_rdf()},
        ]
    )
    service = OntologyKnowledgeGraphService(
        StubPromptRepository(),
        default_prompt="prompts/few-shot.txt",
        default_system_prompt="system/knowledge_graph.txt",
        llm=llm,
        wikidata=wikidata,
        max_tool_calls=2,
        max_tool_result_chars=20,
    )

    response = service.analyze(AnalyzeRequest(text="Alan Turing was a human."))

    assert len(response.mcp_calls) == 2
    assert len(wikidata.calls) == 2
    assert llm.tool_requests[0]
    assert llm.tool_requests[1] is None
    tool_messages = [message for message in llm.requests[1] if message["role"] == "tool"]
    assert all(len(message["content"]) <= 23 for message in tool_messages)
    assert llm.requests[1][-1]["content"] == "Build raw RDF/Turtle for: Alan Turing was a human."


def test_analyze_logs_request_lifecycle_with_request_id(tmp_path):
    log_path = tmp_path / "analyze.jsonl"
    service = OntologyKnowledgeGraphService(
        StubPromptRepository(),
        default_prompt="prompts/few-shot.txt",
        default_system_prompt="system/knowledge_graph.txt",
        llm=StubLLM([{"role": "assistant", "content": valid_rdf()}]),
        wikidata=StubWikidata(),
        require_mcp=False,
        request_logger=RequestLogger(log_path),
    )

    service.analyze(AnalyzeRequest(text="Alan Turing was a human.", request_id="request-123"))

    entries = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
    assert {entry["request_id"] for entry in entries} == {"request-123"}
    assert [entry["event"] for entry in entries] == [
        "analyze_started",
        "llm_generation_request",
        "llm_generation_response",
        "rdf_validated",
        "analyze_completed",
    ]


@pytest.mark.parametrize("max_attempts", [0, -1, 1, 2, 3, 9])
def test_generation_attempts_are_clamped_without_discovering_tools(max_attempts):
    class UnavailableWikidata(StubWikidata):
        def ollama_tools(self):
            pytest.fail("Disabled grounding must not discover MCP tools.")

    attempts = max(1, min(max_attempts, 3))
    llm = StubLLM([{"content": "invalid JSON"}] * attempts)
    service = OntologyKnowledgeGraphService(
        StubPromptRepository(),
        "prompt",
        "system/prompt",
        llm,
        UnavailableWikidata(),
        require_mcp=False,
    )
    with pytest.raises(RDFValidationError) as error:
        service.analyze(AnalyzeRequest(text="Example", max_rdf_attempts=max_attempts))

    assert error.value.attempts == attempts
    assert len(llm.requests) == attempts
    assert all(tools is None for tools in llm.tool_requests)


def test_final_generation_has_its_own_round_after_tool_budget_is_used():
    llm = StubLLM(
        [
            tool_call("search_items", {"query": "Alan Turing"}),
            {"content": valid_rdf()},
        ]
    )
    service = OntologyKnowledgeGraphService(
        StubPromptRepository(),
        "prompt",
        "system/prompt",
        llm,
        StubWikidata(),
        max_tool_rounds=1,
        max_tool_calls=1,
    )
    response = service.analyze(AnalyzeRequest(text="Alan Turing was a human."))

    assert len(response.mcp_calls) == 1
    assert len(llm.requests) == 2
    assert llm.tool_requests[-1] is None


def test_grounding_round_limit_does_not_silently_accept_unfinished_tool_gathering():
    llm = StubLLM([tool_call("search_items", {"query": "Alan Turing"})])
    service = OntologyKnowledgeGraphService(
        StubPromptRepository(),
        "prompt",
        "system/prompt",
        llm,
        StubWikidata(),
        max_tool_rounds=1,
    )
    with pytest.raises(RuntimeError, match="round limit"):
        service.analyze(AnalyzeRequest(text="Alan Turing was a human."))


def test_generation_accepts_valid_rdf_with_unused_tool_call_metadata():
    raw = valid_rdf()
    assistant = tool_call("search_items", {"query": "source entity"})
    assistant["content"] = raw
    llm = StubLLM([assistant])
    wikidata = StubWikidata()
    service = OntologyKnowledgeGraphService(
        StubPromptRepository(),
        "prompt",
        "system/prompt",
        llm,
        wikidata,
        require_mcp=False,
    )
    response = service.analyze(AnalyzeRequest(text="source entity", max_rdf_attempts=1))
    assert_same_graph(response.rdf, raw)
    assert response.mcp_calls == []
    assert wikidata.calls == []
    assert len(llm.requests) == 1
    assert llm.tool_requests == [None]


@pytest.mark.parametrize("invalid", ["", '{"rdf": ""}', '{"rdf": "invalid turtle"}', '{"triples": []}'])
def test_empty_or_invalid_rdf_can_succeed_on_third_and_final_attempt(invalid):
    llm = StubLLM([{"content": invalid}, {"content": invalid}, {"content": valid_rdf()}])
    service = OntologyKnowledgeGraphService(
        StubPromptRepository(),
        "prompt",
        "system/prompt",
        llm,
        StubWikidata(),
        require_mcp=False,
    )
    response = service.analyze(AnalyzeRequest(text="Alan Turing was a human."))
    assert_same_graph(response.rdf, valid_rdf())
    assert len(llm.requests) == 3
    assert "Validation error" in llm.requests[1][-1]["content"]
    assert all(tools is None for tools in llm.tool_requests)


def test_corrective_retry_then_final_regeneration_keep_original_without_copying_last_draft():
    llm = StubLLM([{"content": "first invalid"}, {"content": "second invalid"}, {"content": valid_rdf()}])
    service = OntologyKnowledgeGraphService(
        StubPromptRepository(), "prompt", "system/prompt", llm, StubWikidata(), require_mcp=False
    )
    service.analyze(AnalyzeRequest(text="Synthetic source text."))
    original, correction, regeneration = [messages[-1]["content"] for messages in llm.requests]
    assert original in correction
    assert "Previous invalid response:\nfirst invalid" in correction
    assert "Validation error:" in correction
    assert original in regeneration
    assert "fresh extraction" in regeneration
    assert "first invalid" not in regeneration
    assert "second invalid" not in regeneration
    assert regeneration.rstrip().endswith(original)


def test_unknown_lookup_ids_are_returned_as_errors_without_querying_them():
    wikidata = StubWikidata()
    batch = tool_call("search_items", {"query": "source entity"})
    batch["tool_calls"].extend(
        tool_call("get_instance_and_subclass_hierarchy", {"entity_id": "Q987654"})["tool_calls"]
    )
    llm = StubLLM(
        [
            batch,
            tool_call("get_instance_and_subclass_hierarchy", {"entity_id": "Q7251"}),
            {"content": "discarded grounding draft"},
            {"content": valid_rdf()},
        ]
    )
    service = OntologyKnowledgeGraphService(StubPromptRepository(), "prompt", "system/prompt", llm, wikidata)
    service.analyze(AnalyzeRequest(text="source entity"))
    assert [arguments.get("entity_id") for _, arguments in wikidata.calls] == [None, "Q7251"]
    feedback = [m["content"] for m in llm.requests[1] if m["role"] == "tool"]
    assert any("not returned by prior successful evidence" in content for content in feedback)
    assert not any(m["content"] == "discarded grounding draft" for m in llm.requests[-1])


def test_final_rdf_accepts_unqueried_qid_and_invalid_lexical_form_without_retry():
    rdf = (
        "@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .\n"
        + valid_rdf().replace("Q7251", "Q5107")
        + '\nwd:Q5107 kg:population "94,080"^^xsd:integer .'
    )
    model_response = rdf
    llm = StubLLM(
        [
            tool_call("search_items", {"query": "source entity"}),
            {"content": model_response},
        ]
    )
    wikidata = StubWikidata()
    service = OntologyKnowledgeGraphService(
        StubPromptRepository(), "prompt", "system/prompt", llm, wikidata, max_tool_calls=1
    )
    response = service.analyze(AnalyzeRequest(text="source entity population: 94,080"))
    assert_same_graph(response.rdf, rdf)
    assert len(response.mcp_calls) == 1
    assert "Q7251" in response.mcp_calls[0]["model_result"]
    assert "Q5107" not in response.mcp_calls[0]["model_result"]
    assert len(llm.requests) == 2
    assert llm.tool_requests[-1] is None
    assert not any(
        "The previous RDF response failed validation" in message["content"]
        for request in llm.requests
        for message in request
    )


def test_final_rdf_accepts_qid_from_later_multiline_evidence_and_repeats_source():
    evidence = "Q700001: first candidate\nQ700002: selected candidate"

    class MultilineWikidata(StubWikidata):
        def call_tool(self, name, arguments):
            return evidence

    llm = StubLLM(
        [
            tool_call("search_items", {"query": "source entity"}),
            {"content": valid_rdf().replace("Q7251", "Q700002")},
        ]
    )
    service = OntologyKnowledgeGraphService(
        StubPromptRepository(), "prompt", "system/prompt", llm, MultilineWikidata(), max_tool_calls=1
    )
    source = "first source line\nsecond source line ${USER_TEXT}"
    response = service.analyze(AnalyzeRequest(text=source))
    assert "Q700002" in response.rdf
    assert response.mcp_calls[0]["model_result"] == evidence
    assert llm.requests[-1][-1]["content"] == "Build raw RDF/Turtle for: " + source


def test_final_rdf_does_not_reject_ids_outside_visible_tool_result_truncation():
    visible = "Q700001: visible candidate\n"
    evidence = visible + "Q700002: hidden candidate"

    class TruncatedWikidata(StubWikidata):
        def call_tool(self, name, arguments):
            return evidence

    llm = StubLLM(
        [
            tool_call("search_items", {"query": "source entity"}),
            {"content": valid_rdf().replace("Q7251", "Q700002")},
        ]
    )
    service = OntologyKnowledgeGraphService(
        StubPromptRepository(),
        "prompt",
        "system/prompt",
        llm,
        TruncatedWikidata(),
        max_tool_calls=1,
        max_tool_result_chars=len(visible),
    )
    response = service.analyze(AnalyzeRequest(text="source entity", max_rdf_attempts=1))
    assert_same_graph(response.rdf, valid_rdf().replace("Q7251", "Q700002"))
    assert len(llm.requests) == 2
    shown = next(m["content"] for m in llm.requests[-1] if m["role"] == "tool")
    assert "Q700002" not in shown


def test_visible_result_does_not_invent_partial_qids():
    from ontology_based.application.services import _visible_result
    from ontology_based.domain.evidence import evidence_qids

    assert evidence_qids(_visible_result("Q7000123: full identifier", 5)) == set()
    assert evidence_qids(_visible_result("Q7000123: full identifier", 8)) == {"Q7000123"}


def test_grounding_disabled_does_not_require_qid_provenance():
    llm = StubLLM([{"content": valid_rdf().replace("Q7251", "Q8023")}])
    service = OntologyKnowledgeGraphService(
        StubPromptRepository(), "prompt", "system/prompt", llm, StubWikidata(), require_mcp=False
    )
    response = service.analyze(AnalyzeRequest(text="source entity"))
    assert "Q8023" in response.rdf


def test_grounding_stage_requests_small_marker_before_final_source_generation():
    llm = StubLLM(
        [
            tool_call("search_items", {"query": "source entity"}),
            {"content": '{"grounding_complete":true}'},
            {"content": valid_rdf()},
        ]
    )
    service = OntologyKnowledgeGraphService(
        StubPromptRepository(), "prompt", "system/prompt", llm, StubWikidata()
    )
    source = "source entity was mentioned here."
    service.analyze(AnalyzeRequest(text=source))
    stage = llm.requests[0][-1]["content"]
    assert "Wikidata grounding only" in stage
    assert "Do not generate RDF, Turtle, or an extraction draft" in stage
    assert '{"grounding_complete":true}' in stage
    assert llm.tool_requests[0]
    assert llm.tool_requests[-1] is None
    assert llm.requests[-1][-1]["content"] == "Build raw RDF/Turtle for: " + source
    assert not any(m["content"] == '{"grounding_complete":true}' for m in llm.requests[-1])


def test_rdf_generation_and_retry_use_only_messages_and_tools_interface():
    llm = StubLLM([{"content": "invalid Turtle"}, {"content": valid_rdf()}])
    service = OntologyKnowledgeGraphService(
        StubPromptRepository(), "prompt", "system/prompt", llm, StubWikidata(), require_mcp=False
    )
    result = service.analyze(AnalyzeRequest(text="source entity"))
    assert_same_graph(result.rdf, valid_rdf())
    assert len(llm.requests) == 2
    assert llm.tool_requests == [None, None]


def test_raw_turtle_is_primary_output_without_forced_format_and_can_retry():
    raw = valid_rdf()
    llm = StubLLM([{"content": "invalid turtle"}, {"content": raw}])
    service = OntologyKnowledgeGraphService(
        StubPromptRepository(), "prompt", "system/prompt", llm, StubWikidata(), require_mcp=False
    )
    result = service.analyze(AnalyzeRequest(text="source entity"))
    assert_same_graph(result.rdf, raw)
    assert "Raw Turtle from the previous response" in llm.requests[-1][-1]["content"]


def test_generation_and_retries_keep_visible_evidence_separate_from_shared_task():
    evidence = "Q700001: first candidate\nQ700002: second candidate"

    class EligibilityWikidata(StubWikidata):
        def call_tool(self, name, arguments):
            return evidence

    llm = StubLLM(
        [
            tool_call("search_items", {"query": "source entity"}),
            {"content": "invalid turtle"},
            {"content": valid_rdf().replace("Q7251", "Q700001")},
        ]
    )
    service = OntologyKnowledgeGraphService(
        StubPromptRepository(), "prompt", "system/prompt", llm, EligibilityWikidata(), max_tool_calls=1
    )
    source = "source entity text"
    service.analyze(AnalyzeRequest(text=source))
    for request in llm.requests[1:]:
        context = "\n".join(message["content"] for message in request)
        assert [message["content"] for message in request if message["role"] == "tool"] == [evidence]
        assert "Eligible Wikidata IDs" not in context
        assert "Current stage: Wikidata grounding only" not in context
        assert "Build raw RDF/Turtle for: " + source in request[-1]["content"]
        assert source in context


def test_generation_evidence_excludes_tool_results_outside_model_visible_limit():
    visible = "Q700001: visible candidate\n"

    class LimitedWikidata(StubWikidata):
        def call_tool(self, name, arguments):
            return visible + "Q700002: hidden candidate"

    llm = StubLLM(
        [
            tool_call("search_items", {"query": "source entity"}),
            {"content": valid_rdf().replace("Q7251", "Q700001")},
        ]
    )
    service = OntologyKnowledgeGraphService(
        StubPromptRepository(),
        "prompt",
        "system/prompt",
        llm,
        LimitedWikidata(),
        max_tool_calls=1,
        max_tool_result_chars=len(visible),
    )
    service.analyze(AnalyzeRequest(text="source entity"))
    final = "\n".join(message["content"] for message in llm.requests[-1])
    assert "Q700001" in final
    assert "Q700002" not in final


def test_rdf_after_rejected_tool_lookup_is_accepted_without_extra_generation_attempt():
    raw = valid_rdf().replace("Q7251", "Q700003")
    llm = StubLLM(
        [
            tool_call("get_instance_and_subclass_hierarchy", {"entity_id": "Q700003"}),
            {"content": "no more consultations"},
            {"content": raw},
        ]
    )
    wikidata = StubWikidata()
    service = OntologyKnowledgeGraphService(StubPromptRepository(), "prompt", "system/prompt", llm, wikidata)
    response = service.analyze(AnalyzeRequest(text="source entity"))
    assert_same_graph(response.rdf, raw)
    assert len(response.mcp_calls) == 1
    assert response.mcp_calls[0]["isError"] is True
    assert wikidata.calls == []
    assert len(llm.requests) == 3


@pytest.mark.parametrize("require_mcp,consult_tools", [(False, False), (True, False), (True, True)])
def test_rdf_retries_keep_original_once_and_only_real_grounding_context(require_mcp, consult_tools):
    responses = []
    if require_mcp:
        if consult_tools:
            responses.append(tool_call("search_items", {"query": "source entity"}))
        responses.append({"content": '{"grounding_complete":true}'})
    invalid = ["first invalid RDF", "second invalid RDF"]
    responses.extend({"content": draft} for draft in invalid)
    responses.append({"content": valid_rdf()})
    llm = StubLLM(responses)
    wikidata = StubWikidata()
    service = OntologyKnowledgeGraphService(
        StubPromptRepository(), "prompt", "system/prompt", llm, wikidata, require_mcp=require_mcp
    )
    source = "Synthetic source ${USER_TEXT} marker"
    service.analyze(AnalyzeRequest(text=source))
    original_prompt = "Build raw RDF/Turtle for: " + source
    generation_requests = [
        request for request, tools in zip(llm.requests, llm.tool_requests, strict=True) if tools is None
    ]
    assert len(generation_requests) == 3
    for index, request in enumerate(generation_requests[1:]):
        retry = request[-1]["content"]
        assert request[0] == generation_requests[0][0]
        assert original_prompt in retry
        assert sum(message["content"].count(original_prompt) for message in request) == 1
        if index == 0:
            assert invalid[index] in retry
        else:
            assert "fresh extraction" in retry
            assert all(draft not in retry for draft in invalid)
        assert not any(message["content"] in invalid for message in request)
        assert not any("Current stage: Wikidata grounding only" in message["content"] for message in request)
        assert not any(message["content"] == '{"grounding_complete":true}' for message in request)
        tool_messages = [message for message in request if message["role"] == "tool"]
        tool_request_messages = [message for message in request if message.get("tool_calls")]
        assert len(tool_messages) == int(consult_tools)
        assert tool_request_messages == []
        if consult_tools:
            assert "Q7251" in tool_messages[0]["content"]
        assert generation_requests[0][-1]["content"] == original_prompt
        assert [message["role"] for message in request] == (
            ["system", "tool", "user"] if consult_tools else ["system", "user"]
        )
    assert len(wikidata.calls) == int(consult_tools)


def test_json_rdf_envelope_is_retried_as_invalid_instead_of_extracted():
    envelope = json.dumps({"rdf": valid_rdf()})
    llm = StubLLM([{"content": envelope}, {"content": valid_rdf()}])
    service = OntologyKnowledgeGraphService(
        StubPromptRepository(), "prompt", "system/prompt", llm, StubWikidata(), require_mcp=False
    )
    response = service.analyze(AnalyzeRequest(text="source entity"))
    assert_same_graph(response.rdf, valid_rdf())
    assert len(llm.requests) == 2
    retry = llm.requests[-1][-1]["content"]
    assert envelope in retry
    assert "Invalid Turtle:" in retry
    assert "Decoded Turtle" not in retry


def test_json_rdf_envelope_is_rejected_after_three_attempts():
    envelope = json.dumps({"rdf": valid_rdf()})
    llm = StubLLM([{"content": envelope}] * 3)
    service = OntologyKnowledgeGraphService(
        StubPromptRepository(), "prompt", "system/prompt", llm, StubWikidata(), require_mcp=False
    )
    with pytest.raises(RDFValidationError) as error:
        service.analyze(AnalyzeRequest(text="source entity"))
    assert error.value.attempts == 3
    assert "Invalid Turtle:" in (error.value.last_error or "")
    assert len(llm.requests) == 3


@pytest.mark.parametrize("task_prompt", ["", "Return a Turtle graph."])
def test_task_prompt_requires_user_text_placeholder_before_any_llm_or_tool_call(task_prompt):
    class MissingPlaceholderRepository(StubPromptRepository):
        def load_prompt(self, prompt_name):
            return task_prompt if prompt_name == "prompt" else super().load_prompt(prompt_name)

    llm = StubLLM([])
    wikidata = StubWikidata()
    service = OntologyKnowledgeGraphService(
        MissingPlaceholderRepository(), "prompt", "system/prompt", llm, wikidata
    )
    with pytest.raises(ValueError, match=r"Task prompt must contain the \$\{USER_TEXT\} placeholder"):
        service.analyze(AnalyzeRequest(text="source entity"))
    assert llm.requests == []
    assert wikidata.calls == []


@pytest.mark.parametrize("arguments", ['{"query":"source entity"}', "", [], None, 0, False])
def test_tool_request_arguments_must_be_objects_without_decoding_or_empty_value_fallback(arguments):
    llm = StubLLM(
        [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"function": {"name": "search_items", "arguments": arguments}}],
            }
        ]
    )
    wikidata = StubWikidata()
    service = OntologyKnowledgeGraphService(StubPromptRepository(), "prompt", "system/prompt", llm, wikidata)
    with pytest.raises(RuntimeError, match="non-object arguments"):
        service.analyze(AnalyzeRequest(text="source entity"))
    assert wikidata.calls == []
    assert len(llm.requests) == 1


def test_tool_request_requires_explicit_arguments_object():
    llm = StubLLM([{"role": "assistant", "tool_calls": [{"function": {"name": "search_items"}}]}])
    wikidata = StubWikidata()
    service = OntologyKnowledgeGraphService(StubPromptRepository(), "prompt", "system/prompt", llm, wikidata)
    with pytest.raises(RuntimeError, match="non-object arguments"):
        service.analyze(AnalyzeRequest(text="source entity"))
    assert wikidata.calls == []


def assert_same_graph(actual, expected):
    from rdflib import Graph
    from rdflib.compare import isomorphic

    assert isomorphic(
        Graph().parse(data=actual, format="turtle"), Graph().parse(data=expected, format="turtle")
    )


def test_invalid_tool_schema_arguments_are_feedback_and_keep_successful_evidence():
    from ontology_based.domain.errors import MCPToolArgumentsError

    class SchemaWikidata(StubWikidata):
        def call_tool(self, name, arguments):
            if name == "search_items" and arguments.get("query") is True:
                raise MCPToolArgumentsError("query must be a string")
            return super().call_tool(name, arguments)

    llm = StubLLM(
        [
            tool_call("search_items", {"query": True}),
            tool_call("search_items", {"query": "maker"}),
            {"content": '{"grounding_complete":true}'},
            {"content": valid_rdf()},
        ]
    )
    wikidata = SchemaWikidata()
    service = OntologyKnowledgeGraphService(StubPromptRepository(), "prompt", "system/prompt", llm, wikidata)
    result = service.analyze(AnalyzeRequest(text="A maker uses a tool."))
    assert result.mcp_calls[0]["isError"] is True
    assert result.mcp_calls[1]["isError"] is False
    assert "query must be a string" in llm.requests[1][-1]["content"]
    assert wikidata.calls == [("search_items", {"query": "maker"})]
    assert_same_graph(result.rdf, valid_rdf())

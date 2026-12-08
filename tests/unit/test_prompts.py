import re
from pathlib import Path

from ontology_based.domain.structured_rdf import model_response_to_turtle

PROMPT_NAMESPACES = {
    "rdfs": "http://www.w3.org/2000/01/rdf-schema#",
    "wd": "http://www.wikidata.org/entity/",
    "kg": "https://example.org/wikidata-description/",
}


def test_user_prompt_examples_use_descriptive_resources_and_valid_turtle():
    prompt = Path("prompt/prompts/few-shot.txt").read_text(encoding="utf-8")
    examples = re.findall(r"Example response:\s*\n(.*?)(?=\nExample text:|\nText:)", prompt, re.S)
    assert len(examples) == 4
    for example in examples:
        assert_same_graph(model_response_to_turtle(example), example.strip())
        assert not re.search(r"wd:Q[1-9][0-9]*", example)
    assert "${USER_TEXT}" in prompt
    assert (
        prompt.count("Use Wikidata MCP during grounding to resolve entities before generating the RDF graph.")
        == 1
    )
    assert "Without Wikidata tools or supplied NED evidence" in prompt
    assert "Never invent QIDs or copy QIDs from unrelated examples" in prompt


def test_system_prompt_requires_raw_turtle_grounding_and_exact_prefixes():
    prompt = Path("prompt/system/knowledge_graph.txt").read_text(encoding="utf-8")
    assert "Return only the Turtle text itself" in prompt
    assert "Do not wrap this RDF response in JSON" in prompt
    assert "only when Wikidata returned that QID during the current request" in prompt
    assert "During the grounding phase" in prompt
    assert "do not return JSON, a triples array, Markdown fences, comments, or explanations" in prompt
    for prefix, iri in PROMPT_NAMESPACES.items():
        assert f"@prefix {prefix}: <{iri}> ." in prompt


def assert_same_graph(actual, expected):
    from rdflib import Graph
    from rdflib.compare import isomorphic

    assert isomorphic(
        Graph().parse(data=actual, format="turtle"), Graph().parse(data=expected, format="turtle")
    )

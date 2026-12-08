import json

import pytest
from rdflib import Graph

from ontology_based.domain.structured_rdf import model_response_to_turtle

PROMPT_NAMESPACES = {
    "rdfs": "http://www.w3.org/2000/01/rdf-schema#",
    "wd": "http://www.wikidata.org/entity/",
    "kg": "https://example.org/wikidata-description/",
}

PREFIXES = "".join(f"@prefix {prefix}: <{iri}> .\n" for prefix, iri in PROMPT_NAMESPACES.items())
TURTLE = PREFIXES + 'wd:Q7251 rdfs:label "Alan Turing"@en ; kg:is wd:Q5 .'


def test_serializes_valid_turtle_preserving_graph():
    turtle = model_response_to_turtle(TURTLE)
    assert_same_graph(turtle, TURTLE)
    assert len(Graph().parse(data=turtle, format="turtle")) == 2


@pytest.mark.parametrize(
    "payload",
    [
        [],
        {},
        {"triples": []},
        {"rdf": None},
        {"rdf": 123},
        {"rdf": ""},
        {"rdf": "  "},
        {"rdf": TURTLE},
        {"rdf": TURTLE, "other": True},
        TURTLE,
        None,
        True,
        42,
    ],
)
def test_rejects_json_output_even_when_rdf_field_contains_valid_turtle(payload):
    with pytest.raises(ValueError):
        model_response_to_turtle(json.dumps(payload))


@pytest.mark.parametrize("response", ["", "not turtle", '```json\n{"rdf": ""}\n```'])
def test_rejects_empty_non_turtle_and_markdown_responses(response):
    with pytest.raises(ValueError):
        model_response_to_turtle(response)


@pytest.mark.parametrize(
    "turtle",
    [
        PREFIXES,
        PREFIXES + "wd:Q7251 kg:is .",
        "wd:Q7251 kg:is wd:Q5 .",
    ],
)
def test_rejects_empty_graph_and_invalid_turtle(turtle):
    with pytest.raises(ValueError):
        model_response_to_turtle(turtle)


@pytest.mark.parametrize("prefix", PROMPT_NAMESPACES)
def test_accepts_arbitrary_declared_prefixes(prefix):
    declaration = f"@prefix {prefix}: <{PROMPT_NAMESPACES[prefix]}> .\n"
    body = "<urn:alice> <urn:knows> <urn:bob> ."
    for replacement in ("", f"@prefix {prefix}: <https://wrong.example/> .\n"):
        assert_same_graph(model_response_to_turtle(PREFIXES.replace(declaration, replacement) + body), body)


@pytest.mark.parametrize("value", ["7,654", "not_a_number"])
def test_accepts_syntactically_valid_typed_literals_without_changing_lexical_form(value):
    turtle = (
        "@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .\n"
        "@prefix wd: <http://www.wikidata.org/entity/> .\n"
        "@prefix kg: <https://example.org/wikidata-description/> .\n"
        "@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .\n"
        f'kg:sample kg:measurement "{value}"^^xsd:integer .'
    )
    response = turtle
    assert_same_graph(model_response_to_turtle(response), turtle)


def test_accepts_valid_typed_numeric_literal():
    turtle = (
        "@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .\n"
        "@prefix wd: <http://www.wikidata.org/entity/> .\n"
        "@prefix kg: <https://example.org/wikidata-description/> .\n"
        "@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .\n"
        'kg:sample kg:measurement "7654"^^xsd:integer .'
    )
    model_response_to_turtle(turtle)


@pytest.mark.parametrize("position", ["subject", "predicate", "object"])
def test_accepts_wikidata_resources_in_all_triple_positions_without_evidence(position):
    terms = {"subject": "kg:sample", "predicate": "kg:relation", "object": "kg:target"}
    terms[position] = "<http://www.wikidata.org/entity/Q700003>"
    turtle = PREFIXES + " ".join(terms[key] for key in ("subject", "predicate", "object")) + " ."
    response = turtle
    assert_same_graph(model_response_to_turtle(response), turtle)


def test_serializes_raw_turtle():
    assert_same_graph(model_response_to_turtle(TURTLE), TURTLE)


@pytest.mark.parametrize("json_value", ['"raw-looking text"', "null", "true", "42"])
def test_rejects_other_json_scalar_shapes(json_value):
    with pytest.raises(ValueError):
        model_response_to_turtle(json_value)


def test_accepts_label_only_graph_without_namespace_policy():
    rdf = '<urn:subject> <http://www.w3.org/2000/01/rdf-schema#label> "Subject"@en .'
    assert_same_graph(model_response_to_turtle(rdf), rdf)


def assert_same_graph(actual, expected):
    from rdflib import Graph
    from rdflib.compare import isomorphic

    assert isomorphic(
        Graph().parse(data=actual, format="turtle"), Graph().parse(data=expected, format="turtle")
    )

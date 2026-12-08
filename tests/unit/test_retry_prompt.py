import json

import pytest

from ontology_based.application.services import OntologyKnowledgeGraphService
from ontology_based.infrastructure.prompt_repository import PromptRepository


def retry_service():
    service = object.__new__(OntologyKnowledgeGraphService)
    service.prompt_repository = PromptRepository()
    return service


def test_retry_includes_original_raw_turtle_and_focused_line_without_repair():
    rdf = (
        "@prefix kg: <https://example.org/kg/> .\n"
        'kg:item kg:label "A \\"quote\\" and \\\\path ${VALIDATION_ERROR}" .\n'
        "kg:item kg:incomplete .\n"
    )
    response = rdf
    original = "Original ${RDF_DIAGNOSTIC} input"
    error = "at line 2: expected directive or statement ${ORIGINAL_PROMPT}"
    retry = retry_service()._build_retry_prompt(original, response, error)
    assert original in retry
    assert response in retry
    assert error in retry
    assert "Raw Turtle from the previous response (reference only):" in retry
    assert f"Reported Turtle line 2 (reference only):\n{rdf.splitlines()[1]}" in retry
    assert "1 | @prefix" not in retry
    assert "Do not copy them into the corrected Turtle text" in retry
    assert "3 | kg:item kg:incomplete ." not in retry
    assert "${VALIDATION_ERROR}" in retry


@pytest.mark.parametrize("response", ["not JSON", '{"rdf":', "[]", '{"rdf": 7}', '{"entities": []}'])
def test_invalid_response_is_preserved_without_decoding_json(response):
    retry = retry_service()._build_retry_prompt("original", response, "parse error")
    assert response in retry
    assert "parse error" in retry
    assert "Decoded Turtle from the previous response" not in retry
    assert "${RDF_DIAGNOSTIC}" not in retry


def test_retry_preserves_complete_long_inputs():
    original = "source " + "s" * 7000
    response = json.dumps({"rdf": "text ${INVALID_RESPONSE} " + "r" * 8000})
    error = "error " + "e" * 3000
    retry = retry_service()._build_retry_prompt(original, response, error)
    assert original in retry
    assert response in retry
    assert error in retry
    assert retry.count(response) == 1
    assert "1 | text ${INVALID_RESPONSE}" not in retry


def test_raw_turtle_retry_numbers_the_original_invalid_lines_without_repair():
    rdf = "@prefix kg: <https://example.org/kg/> .\nkg:source kg:unfinished .\n"
    error = "at line 2: objectList expected"
    retry = retry_service()._build_retry_prompt("source task", rdf, error)
    assert "Raw Turtle from the previous response (reference only):" in retry
    assert rdf in retry
    assert "Reported Turtle line 2 (reference only):\nkg:source kg:unfinished ." in retry
    assert error in retry


def test_missing_object_feedback_explains_fault_and_shows_actual_turtle_line():
    rdf = "@prefix kg: <https://example.org/kg/> .\n\nkg:sample kg:unfinished .\n"
    response = rdf
    error = "Invalid Turtle: at line 3 of <>:\nBad syntax (objectList expected)"
    original = "source prompt ${RDF_DIAGNOSTIC}"
    retry = retry_service()._build_retry_prompt(original, response, error)
    assert original in retry
    assert response in retry
    assert error in retry
    assert "A predicate alone is not a complete triple" in retry
    assert "object entity/resource or literal" in retry
    assert "Do not hide the object entirely inside the predicate name" in retry
    assert "omit the assertion if its object cannot be supported" in retry
    assert "Reported Turtle line 3 (reference only):\nkg:sample kg:unfinished ." in retry


def test_unbound_prefix_feedback_explains_declarations_without_changing_input():
    rdf = "wrong:sample wrong:relation wrong:target .\n"
    error = 'at line 1 of <>: Bad syntax (Prefix "wrong:" not bound)'
    retry = retry_service()._build_retry_prompt("source prompt", rdf, error)
    assert rdf in retry
    assert error in retry
    assert "Use the exact declared prefix spellings" in retry
    assert "declare its correct IRI before using it" in retry


def test_unrelated_validation_error_does_not_receive_syntax_specific_hints():
    retry = retry_service()._build_retry_prompt("task", "raw response", "unrelated validation error")
    assert "Validation-based correction guidance:" not in retry


def test_missing_object_feedback_flags_other_two_resource_statements_without_reading_literals():
    rdf = (
        "@prefix kg: <https://example.org/kg/> .\n"
        "kg:first kg:missing .\n"
        "kg:second kg:also_missing .\n"
        'kg:third kg:label "kg:literal kg:not_an_assertion ." .\n'
    )
    retry = retry_service()._build_retry_prompt("task", rdf, "at line 2: objectList expected")
    assert rdf in retry
    candidates = retry.split("Other potentially incomplete statements", 1)[1]
    candidates = candidates.split("Validation error:", 1)[0]
    assert "3 | kg:second kg:also_missing ." in candidates
    assert "2 | kg:first kg:missing ." not in candidates
    assert "4 |" not in candidates


def test_typed_literal_and_eof_feedback_lists_bare_suffix_lines_without_repair():
    rdf = (
        "@prefix kg: <https://example.org/kg/> .\n"
        "kg:sample kg:count 23^^xsd:integer .\n"
        'kg:incomplete "7"^^xsd:integer .\n'
    )
    response = rdf
    error = "at line 3 of <>: Bad syntax (EOF found in middle of path syntax)"
    retry = retry_service()._build_retry_prompt("source", response, error)
    assert response in retry
    assert error in retry
    assert 'typed form "7"^^xsd:integer is valid' in retry
    assert "bare 7 with no ^^ suffix" in retry
    assert "subject plus a literal has no predicate" in retry
    assert "Potential bare numeric datatype suffixes (reference only):" in retry
    assert "2 | kg:sample kg:count 23^^xsd:integer ." in retry
    assert 'Reported Turtle line 3 (reference only):\nkg:incomplete "7"^^xsd:integer .' in retry


def test_bare_suffix_scan_does_not_read_numeric_text_inside_quoted_literals():
    rdf = (
        "@prefix kg: <https://example.org/kg/> .\n"
        'kg:sample kg:label "text 23^^xsd:integer stays text" .\n'
        'kg:sample kg:count "7"^^xsd:integer .\n'
    )
    retry = retry_service()._build_retry_prompt("source", rdf, "Bad syntax: EOF")
    assert "Potential bare numeric datatype suffixes (reference only):" not in retry


def test_prose_parse_error_requests_graph_only_and_points_to_note_line():
    rdf = "@prefix kg: <urn:kg:> .\nNote that the graph was corrected.\n"
    response = rdf
    error = "at line 2 of <>: Bad syntax (expected directive or statement)"
    retry = retry_service()._build_retry_prompt("source", response, error)
    assert response in retry
    assert "Remove introductory prose, explanations, correction notes and summaries" in retry
    assert "Reported Turtle line 2 (reference only):\nNote that the graph was corrected." in retry


def test_focused_diagnostics_preserve_full_long_response_without_second_graph_dump():
    rdf = "\n".join(f"kg:item_{index} kg:relation kg:target ." for index in range(100))
    response = rdf
    retry = retry_service()._build_retry_prompt(
        "source", response, "at line 50: expected directive or statement"
    )
    assert response in retry
    assert retry.count(response) == 1
    assert "Reported Turtle line 50 (reference only):\nkg:item_49 kg:relation kg:target ." in retry
    assert "1 | kg:item_0" not in retry
    assert "99 | kg:item_98" not in retry


def test_extra_tokens_feedback_treats_bare_number_as_complete_object_without_repair():
    rdf = "@prefix kg: <urn:kg:> .\nkg:left kg:offset 7 unit_words kg:right .\n"
    response = rdf
    error = "at line 2 of <>: Bad syntax (expected '.' or '}' or ']' at end of statement)"
    original = "source task"
    retry = retry_service()._build_retry_prompt(original, response, error)
    assert original in retry
    assert response in retry
    assert error in retry
    assert "A triple has exactly one RDF object" in retry
    assert "A bare number is already a complete object" in retry
    assert "quote it as one literal" in retry
    assert "do not invent endpoints from search candidates" in retry
    assert ("Reported Turtle line 2 (reference only):\nkg:left kg:offset 7 unit_words kg:right .") in retry


def test_any_rdf_parser_line_is_reported_even_without_specialized_guidance():
    rdf = "@prefix kg: <urn:kg:> .\nkg:source kg:relation kg:target .\n"
    error = "at line 2 of <>: a new parser-specific failure reason"
    retry = retry_service()._build_retry_prompt("source", rdf, error)
    assert "Reported Turtle line 2 (reference only):\nkg:source kg:relation kg:target ." in retry
    assert "Validation-based correction guidance:" not in retry


def test_repeated_complete_statement_feedback_counts_facts_and_labels_without_mutation():
    rdf = (
        "@prefix kg: <urn:kg:> .\n"
        "@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .\n"
        "kg:source kg:relation kg:target .\n"
        'kg:source rdfs:label "source"@en .\n'
        "kg:source kg:relation kg:target .\n"
        'kg:source rdfs:label "source"@en .\n'
        "kg:source kg:unfinished"
    )
    response = rdf
    error = "Invalid Turtle: string index out of range"
    retry = retry_service()._build_retry_prompt("source", response, error)
    assert response in retry
    assert error in retry
    assert retry.count(response) == 1
    detail = retry.split("Repeated complete Turtle statements (reference only):", 1)[1]
    detail = detail.split("Validation error:", 1)[0]
    assert "2 occurrences, lines 3, 5: kg:source kg:relation kg:target ." in detail
    assert '2 occurrences, lines 4, 6: kg:source rdfs:label "source"@en .' in detail
    assert "Write each exact source-supported fact and label once" in detail
    assert "Stop after the last complete triple" in detail
    assert "kg:unfinished" not in detail


def test_duplicate_detection_does_not_treat_incomplete_lines_or_prefixes_as_facts():
    rdf = (
        "@prefix kg: <urn:kg:> .\n"
        "@prefix kg: <urn:kg:> .\n"
        "kg:source kg:unfinished .\n"
        "kg:source kg:unfinished .\n"
    )
    retry = retry_service()._build_retry_prompt("source", rdf, "objectList expected")
    assert "Repeated complete Turtle statements (reference only):" not in retry


def test_repetition_diagnostic_is_not_added_when_statements_are_distinct():
    rdf = "@prefix kg: <urn:kg:> .\nkg:source kg:relation kg:first .\nkg:source kg:relation kg:second .\n"
    retry = retry_service()._build_retry_prompt("source", rdf, "some validation failure")
    assert "Repeated complete Turtle statements (reference only):" not in retry


def test_missing_object_guidance_handles_source_purpose_without_inventing_participants():
    rdf = "@prefix kg: <urn:kg:> .\nkg:alarm kg:warns .\n"
    response = rdf
    original = "The alarm is intended to warn."
    error = "Invalid Turtle: at line 2: objectList expected"
    retry = retry_service()._build_retry_prompt(original, response, error)
    assert original in retry
    assert response in retry
    assert error in retry
    assert "purpose or activity without an explicit target" in retry
    assert "source-derived quoted literal or link to a labeled action resource" in retry
    assert "Do not invent a participant" in retry
    assert "do not emit an intransitive verb as an objectless predicate" in retry
    assert "do not turn an entire clause into the predicate name" in retry


def test_json_rdf_envelope_is_preserved_as_opaque_response_without_decoded_line_diagnostics():
    rdf = "@prefix kg: <urn:kg:> .\nkg:sample kg:unfinished .\n"
    response = json.dumps({"rdf": rdf})
    error = "Invalid Turtle: at line 2: objectList expected"
    retry = retry_service()._build_retry_prompt("source prompt", response, error)
    assert response in retry
    assert error in retry
    assert "Decoded Turtle" not in retry
    assert "Reported Turtle line 2" not in retry
    assert "Other potentially incomplete statements" not in retry


@pytest.mark.parametrize(
    "statement",
    [
        "kg:subject kg:is kg:related_to kg:object .",
        "<urn:subject> <urn:is> <urn:related_to> <urn:object> .",
    ],
)
def test_four_resource_statement_receives_shape_feedback_without_local_repair(statement):
    from rdflib import Graph

    rdf = "@prefix kg: <urn:example:> .\n" + statement + '\nkg:subject kg:name "Subject" .'
    with pytest.raises(Exception) as failure:
        Graph().parse(data=rdf, format="turtle")
    retry = retry_service()._build_retry_prompt(
        "Source with an incomplete relation.", rdf, str(failure.value)
    )
    assert rdf in retry
    assert retry.count(rdf) == 1
    assert "Statements with four or more RDF terms" in retry
    assert "2 | " + statement in retry
    assert "Changing the spelling of a predicate does not fix an extra RDF term" in retry
    assert "omit the unsupported assertion" in retry


def test_four_resource_scan_does_not_read_terms_inside_literal_text():
    rdf = (
        "@prefix kg: <urn:example:> .\n"
        'kg:subject kg:label "kg:one kg:two kg:three kg:four" .\n'
        "kg:subject kg:unfinished ."
    )
    retry = retry_service()._build_retry_prompt("source", rdf, "objectList expected")
    assert "Statements with four or more RDF terms" not in retry


def test_missing_object_feedback_requires_a_separate_term_even_after_renaming():
    raw = "@prefix kg: <urn:kg:> .\nkg:reader kg:reads_book ."
    retry = retry_service()._build_retry_prompt(
        "A reader reads a book.", raw, "at line 2: objectList expected"
    )
    assert raw in retry
    assert "renaming or extending a predicate still leaves only two terms" in retry
    assert "kg:reader kg:reads_book . is invalid (two terms)" in retry
    assert "kg:reader kg:reads kg:book . is valid (three terms)" in retry
    assert "This example is not a fact to add to the graph" in retry


def test_missing_object_slots_cover_every_two_term_line_without_guessing_objects():
    raw = (
        "@prefix ex: <urn:ex:> .\n"
        "ex:entity ex:performs_action .\n"
        "<urn:other> <urn:predicate> .\n"
        'ex:entity ex:label "ex:fake ex:missing ." .\n'
    )
    retry = retry_service()._build_retry_prompt("source", raw, "at line 2: objectList expected")
    assert "Line 2: subject=ex:entity; predicate=ex:performs_action; object=MISSING." in retry
    assert "Line 3: subject=<urn:other>; predicate=<urn:predicate>; object=MISSING." in retry
    assert "Line 4: subject=" not in retry
    assert "Do not copy any listed two-term statement into the answer" in retry
    assert raw in retry


def test_four_term_diagnostics_identify_every_slot_without_rewriting_graph():
    raw = "@prefix ex: <urn:ex:> .\nex:wing ex:is ex:part_of ex:building ."
    retry = retry_service()._build_retry_prompt(
        "A wing is part of a building.", raw, "at line 2: extra token"
    )
    assert raw in retry
    assert "Line 2: term 1=ex:wing; term 2=ex:is; term 3=ex:part_of; term 4=ex:building" in retry
    assert "4 RDF terms instead of 3" in retry
    assert "Do not copy any listed four-term statement" in retry
    assert "delete the final object to hide the extra term" in retry


def test_retry_ends_with_original_task_after_invalid_draft_and_diagnostics():
    original = "Extract the graph from the original source."
    raw = "ex:wing ex:is ex:part_of ex:building ."
    error = "extra token"
    retry = retry_service()._build_retry_prompt(original, raw, error)
    assert retry.rstrip().endswith(original)
    assert retry.index(raw) < retry.index("Validation error:") < retry.index("Original prompt:")
    assert "previous draft is not a template to copy" in retry


def test_excess_object_diagnostic_keeps_typed_literal_as_one_term():
    raw = 'ex:event ex:occurred_on ex:date "2038-09-16"^^xsd:date .'
    retry = retry_service()._build_retry_prompt("source", raw, "at line 1: extra token")
    assert 'term 3=ex:date; term 4="2038-09-16"^^xsd:date; 4 RDF terms' in retry
    assert "put that single literal directly after its predicate" in retry
    assert raw in retry


def test_literal_contents_are_not_counted_as_additional_rdf_terms():
    raw = 'ex:item ex:label "ex:one ex:two ex:three ex:four"@en .'
    retry = retry_service()._build_retry_prompt("source", raw, "unrelated error")
    assert "Excess RDF term slots" not in retry


def test_unbound_rdf_type_feedback_explains_the_standard_keyword_without_repair():
    raw = "ex:item rdf:type ex:kind ."
    retry = retry_service()._build_retry_prompt("source", raw, 'Prefix "rdf:" not bound')
    assert raw in retry
    assert "use the Turtle keyword a as the predicate" in retry
    assert "http://www.w3.org/1999/02/22-rdf-syntax-ns#" in retry


def test_regeneration_preserves_complete_source_and_does_not_expand_source_placeholders():
    source = "Complete task with literal ${ORIGINAL_PROMPT} and ${USER_TEXT} markers."
    regeneration = retry_service()._build_regeneration_prompt(source)
    assert regeneration.count(source) == 1
    assert regeneration.rstrip().endswith(source)
    assert "fresh extraction" in regeneration
    assert "Previous invalid response" not in regeneration

import json

import pytest

from ontology_based.domain.evidence import evidence_qids


@pytest.mark.parametrize(
    "value",
    [
        "Q700001: first\nQ700002: second\nQ700003: third",
        {"content": [{"type": "text", "text": "Q700001: first\nQ700002: second\nQ700003: third"}]},
        json.dumps(
            {"content": [{"type": "text", "text": "Q700001: first\nQ700002: second\nQ700003: third"}]}
        ),
        {"Entity (Q700001)": ["Q700002", {"id": "Q700003"}]},
    ],
)
def test_reads_all_ids_from_decoded_multiline_evidence(value):
    assert evidence_qids(value) == {"Q700001", "Q700002", "Q700003"}


def test_does_not_read_partial_or_non_qid_tokens():
    assert evidence_qids("Q0 fakeQ123 Q123suffix Q") == set()

from __future__ import annotations

from rdflib import Graph


def model_response_to_turtle(response_text: str) -> str:
    """Parse the model's Turtle string and serialize the graph using RDFLib."""
    if not isinstance(response_text, str) or not response_text.strip():
        raise ValueError("RDF must be a non-empty Turtle string.")
    rdf = response_text.strip()
    try:
        graph = Graph(bind_namespaces="none").parse(data=rdf, format="turtle")
    except Exception as exc:  # RDFLib exposes parser-specific exception classes.
        raise ValueError(f"Invalid Turtle: {exc}") from exc
    if not graph:
        raise ValueError("RDF response contains no triples.")
    return graph.serialize(format="turtle")

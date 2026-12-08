from __future__ import annotations

import json
import re
from typing import Any


def evidence_qids(value: Any) -> set[str]:
    """Read QIDs from decoded evidence, including multiline and structured results."""
    if isinstance(value, dict):
        return set().union(*(evidence_qids(part) for pair in value.items() for part in pair))
    if isinstance(value, list):
        return set().union(*(evidence_qids(part) for part in value))
    if not isinstance(value, str):
        return set()
    try:
        decoded = json.loads(value)
    except (ValueError, TypeError):
        decoded = None
    if isinstance(decoded, (dict, list, str)) and decoded != value:
        return evidence_qids(decoded)
    return set(re.findall(r"\bQ[1-9]\d*\b", value))

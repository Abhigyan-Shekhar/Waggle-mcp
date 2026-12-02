from __future__ import annotations

import pytest

from waggle.errors import ValidationFailure
from waggle.tools.validation import validate_against_schema


def test_schema_validation_error_does_not_retain_rejected_value_or_cause() -> None:
    synthetic_api_key = "sk-SYNTHETICVALUE0123456789abcdef"
    schema = {
        "type": "object",
        "properties": {"node_type": {"type": "string", "enum": ["note", "decision"]}},
        "required": ["node_type"],
    }

    with pytest.raises(ValidationFailure) as raised:
        validate_against_schema("store_node", {"node_type": synthetic_api_key}, schema)

    error = raised.value
    assert error.code == "validation_failed"
    assert str(error) == "Invalid arguments for tool 'store_node': enum constraint failed."
    assert synthetic_api_key not in str(error)
    assert error.__cause__ is None
    assert error.__context__ is None


def test_missing_required_field_has_safe_useful_diagnostic() -> None:
    schema = {
        "type": "object",
        "properties": {"query": {"type": "string"}},
        "required": ["query"],
    }

    with pytest.raises(ValidationFailure, match="query") as raised:
        validate_against_schema("query_graph", {}, schema)

    assert raised.value.code == "validation_failed"

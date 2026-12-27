import json
from copy import deepcopy

import pytest
from jsonschema import Draft202012Validator

from guardrails import AsyncGuard, Guard, ValidationOutcome
from guardrails.utils.parsing_utils import coerce_types, prune_extra_keys


def answer_schema():
    return {
        "type": "object",
        "properties": {"answer": {"type": "string"}},
        "patternProperties": {"^source_[0-9]+$": {"type": "integer"}},
        "additionalProperties": False,
    }


@pytest.mark.parametrize("value", [7, 0, "invalid"])
def test_guard_validates_the_returned_sources(value):
    guard = Guard(output_schema=answer_schema(), use_server=False)
    guard.configure(allow_metrics_collection=False)
    answer = {"answer": "yes", "source_1": value}
    result = guard.parse(json.dumps(answer), num_reasks=0)
    assert result.validation_passed == Draft202012Validator(answer_schema()).is_valid(
        answer
    )
    if result.validation_passed:
        assert result.validated_output == answer


@pytest.mark.asyncio
async def test_async_guard_preserves_sources():
    guard = AsyncGuard(output_schema=answer_schema(), use_server=False)
    guard.configure(allow_metrics_collection=False)
    answer = {"answer": "yes", "source_2": 4}
    result = await guard.parse(json.dumps(answer), num_reasks=0)
    assert isinstance(result, ValidationOutcome)
    assert result.validation_passed
    assert result.validated_output == answer


@pytest.mark.parametrize("with_fixed_key", [True, False])
def test_pattern_is_a_search_on_the_key_only(with_fixed_key):
    schema = answer_schema()
    if not with_fixed_key:
        del schema["properties"]
    schema["patternProperties"] = {r"\.score": {}, "^标签": {}}
    expected = {"a.score.value": 0, "标签": False, "b.score": None}
    data = {**expected, "score": 1, "other": "a.score"}
    assert prune_extra_keys(data, schema) == expected


@pytest.mark.parametrize("composition", ["allOf", "anyOf", "oneOf"])
def test_patterns_are_local_to_their_parent(composition):
    schema = {
        "$defs": {"answer": answer_schema()},
        "type": "object",
        "properties": {
            "items": {
                "type": "array",
                "items": {composition: [{"$ref": "#/$defs/answer"}]},
            },
            "item": {"type": "object", "properties": {"answer": {}}},
        },
    }
    original = deepcopy(schema)
    row = {"answer": "yes", "source_1": 1, "extra": 3}
    data = {"items": [row.copy(), row.copy()], "item": row.copy()}
    expected = {"answer": "yes", "source_1": 1}
    assert prune_extra_keys(data, schema) == {
        "items": [expected, expected],
        "item": {"answer": "yes"},
    }
    assert schema == original


def test_preserve_matched_subtree_for_validation():
    schema = answer_schema()
    schema["patternProperties"] = {"^meta": {"type": "object"}, "data$": {}}
    data = {"metadata": {"tags": [{"key": "x"}]}, "unknown": {}}
    assert prune_extra_keys(data, schema) == {"metadata": {"tags": [{"key": "x"}]}}


def test_only_unmatched_keys_get_additional_property_coercion():
    schema = answer_schema()
    schema["additionalProperties"] = {"type": "string"}
    data = {"answer": "yes", "source_1": 7, "other": 9}
    assert coerce_types(prune_extra_keys(data, schema), schema) == {
        "answer": "yes",
        "source_1": 7,
        "other": "9",
    }


@pytest.mark.parametrize("value,valid", [(4, True), (9, False), (-1, False)])
def test_overlapping_patterns_are_both_validated(value, valid):
    schema = answer_schema()
    schema["patternProperties"] = {"^source_": {"minimum": 0}, "1$": {"maximum": 5}}
    guard = Guard(output_schema=schema, use_server=False)
    guard.configure(allow_metrics_collection=False)
    answer = {"source_1": value}
    result = guard.parse(json.dumps(answer), num_reasks=0)
    assert result.validation_passed is valid
    if valid:
        assert result.validated_output == answer


def test_pattern_collection_is_scoped_to_one_parse():
    schema = answer_schema()
    data = {"source_1": 0}
    assert prune_extra_keys(data.copy(), schema) == data
    del schema["patternProperties"]
    assert prune_extra_keys(data.copy(), schema) == {}


def test_open_pattern_map_retains_unmatched_values():
    schema = answer_schema()
    del schema["properties"]
    schema["additionalProperties"] = True
    data = {"source_1": 1, "other": {"tag": 1}}
    assert prune_extra_keys(deepcopy(data), schema) == data

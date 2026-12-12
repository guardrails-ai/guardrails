from typing import Any, Dict

import pytest

from guardrails.schema.rail_schema import rail_string_to_schema
from guardrails.validator_base import (
    OnFailAction,
    PassResult,
    ValidationResult,
    Validator,
    register_validator,
)
from tests.integration_tests.test_assets.validators import (  # noqa: F401
    RegexMatch,
    TwoWords,
)


@register_validator(name="valid_length", data_type="string")
class LocalValidLength(Validator):
    def validate(self, value: Any, metadata: Dict[str, Any]) -> ValidationResult:
        return PassResult()


@register_validator(name="guardrails/toxic_language", data_type="string")
class LocalToxicLanguage(Validator):
    def validate(self, value: Any, metadata: Dict[str, Any]) -> ValidationResult:
        return PassResult()


@register_validator(name="toxic_language", data_type="string")
class LocalToxicLanguageShort(Validator):
    def validate(self, value: Any, metadata: Dict[str, Any]) -> ValidationResult:
        return PassResult()


@register_validator(name="a/shared_name", data_type="string")
class SharedNameA(Validator):
    def validate(self, value: Any, metadata: Dict[str, Any]) -> ValidationResult:
        return PassResult()


@register_validator(name="b/shared_name", data_type="string")
class SharedNameB(Validator):
    def validate(self, value: Any, metadata: Dict[str, Any]) -> ValidationResult:
        return PassResult()


def _rail_string(validators: str = "", handler_attributes: str = "") -> str:
    return f"""
<rail version="0.1">
<output>
    <string
        name="text"
        validators="{validators}"
        {handler_attributes}
    />
</output>
</rail>
"""


def _validators_by_alias(rail: str) -> Dict[str, Validator]:
    schema = rail_string_to_schema(rail)
    (validators,) = schema.validator_map.values()
    return {validator.rail_alias: validator for validator in validators}


@pytest.mark.parametrize(
    "validators,handler_attributes,expected_action",
    [
        ("valid_length", 'on-fail-valid-length="exception"', OnFailAction.EXCEPTION),
        (
            "guardrails/toxic_language",
            'on-fail-toxic-language="exception"',
            OnFailAction.EXCEPTION,
        ),
        (
            "guardrails/toxic_language",
            'on-fail-guardrails_toxic_language="exception"',
            OnFailAction.EXCEPTION,
        ),
        (
            "guardrails/toxic_language",
            'on-fail-guardrails-toxic-language="exception"',
            OnFailAction.EXCEPTION,
        ),
        ("regex_match: {'.*'}", 'on-fail-regex-match="fix"', OnFailAction.FIX),
        ("two-words", 'on-fail-two-words="fix"', OnFailAction.FIX),
    ],
)
def test_on_fail_handler_binds_natural_spellings(
    validators: str,
    handler_attributes: str,
    expected_action: OnFailAction,
):
    schema = rail_string_to_schema(_rail_string(validators, handler_attributes))
    (resolved_validators,) = schema.validator_map.values()
    assert resolved_validators[0].on_fail_descriptor == expected_action


def test_on_fail_defaults_to_noop_without_a_handler():
    schema = rail_string_to_schema(_rail_string("valid_length"))
    (resolved_validators,) = schema.validator_map.values()
    assert resolved_validators[0].on_fail_descriptor == OnFailAction.NOOP


def test_unmatched_on_fail_handler_raises_and_names_declared_validators():
    with pytest.raises(ValueError) as exc_info:
        rail_string_to_schema(_rail_string("two-words", 'on-fail-two-wrd="fix"'))

    message = str(exc_info.value)
    assert "'on-fail-two-wrd'" in message
    assert "[two-words]" in message


def test_all_unmatched_on_fail_handlers_are_listed():
    with pytest.raises(ValueError) as exc_info:
        rail_string_to_schema(
            _rail_string(
                "valid_length",
                'on-fail-valid-length-typo="fix" on-fail-length-typo="reask"',
            )
        )

    message = str(exc_info.value)
    assert "'on-fail-length-typo'" in message
    assert "'on-fail-valid-length-typo'" in message
    assert "[valid_length]" in message


def test_ambiguous_short_name_raises_and_lists_candidates():
    with pytest.raises(ValueError) as exc_info:
        rail_string_to_schema(
            _rail_string(
                "a/shared_name; b/shared_name",
                'on-fail-shared-name="fix"',
            )
        )

    message = str(exc_info.value)
    assert "'on-fail-shared-name'" in message
    assert "a/shared_name" in message
    assert "b/shared_name" in message


def test_full_alias_match_wins_over_short_name_match():
    validators = _validators_by_alias(
        _rail_string(
            "guardrails/toxic_language; toxic_language",
            'on-fail-toxic-language="filter"',
        )
    )

    assert validators["toxic_language"].on_fail_descriptor == OnFailAction.FILTER
    assert (
        validators["guardrails/toxic_language"].on_fail_descriptor == OnFailAction.NOOP
    )


def test_conflicting_handler_spellings_raise():
    with pytest.raises(ValueError) as exc_info:
        rail_string_to_schema(
            _rail_string(
                "valid_length",
                'on-fail-valid-length="fix" on-fail-valid_length="reask"',
            )
        )

    assert "Conflicting actions" in str(exc_info.value)


def test_conflicting_handlers_for_the_same_validator_raise():
    with pytest.raises(ValueError) as exc_info:
        rail_string_to_schema(
            _rail_string(
                "guardrails/toxic_language",
                'on-fail-toxic-language="fix" '
                'on-fail-guardrails_toxic_language="reask"',
            )
        )

    assert "Conflicting on-fail handlers" in str(exc_info.value)


def test_elements_without_validators_keep_inert_on_fail_attributes():
    legacy_format_rail = """
<rail version="0.1">
<output>
    <string
        name="text"
        format="two-words"
        on-fail-two-words="fix"
        on-fail-two_words="reask"
    />
</output>
</rail>
"""
    assert rail_string_to_schema(legacy_format_rail).validators == []

    choice_rail = """
<rail version="0.1">
<output>
    <choice name="action" discriminator="kind" on-fail-choice="exception">
        <case name="first">
            <string name="value" />
        </case>
    </choice>
</output>
</rail>
"""
    assert rail_string_to_schema(choice_rail).validators == []

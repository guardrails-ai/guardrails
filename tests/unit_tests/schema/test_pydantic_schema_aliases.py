import json
from pydantic import (
    AliasChoices,
    AliasGenerator,
    AliasPath,
    BaseModel,
    ConfigDict,
    Field,
)
from guardrails import Guard
from guardrails.classes.schema.processed_schema import ProcessedSchema
from guardrails.schema.pydantic_schema import (
    _collect_aliases,
    _resolve_alias,
    pydantic_model_to_schema,
)
from guardrails.validator_base import (
    FailResult,
    PassResult,
    Validator,
    register_validator,
)


@register_validator(name="test/non-empty-string", data_type="string")
class NonEmptyStringValidator(Validator):
    def validate(self, value, metadata):
        if not isinstance(value, str) or not value.strip():
            return FailResult(error_message="Value must be non-empty.")
        return PassResult()


def test_resolve_alias_path():
    assert _resolve_alias("simple") == ["simple"]
    assert _resolve_alias(AliasPath("user", "name")) == ["user.name"]
    assert _resolve_alias(AliasPath("items", 0, "title")) == ["items.0.title"]
    assert _resolve_alias(
        AliasChoices("nick", AliasPath("profile", "display_name"))
    ) == ["nick", "profile.display_name"]


def test_pydantic_model_to_schema_with_alias_generator():
    validator = NonEmptyStringValidator(on_fail="exception")

    class User(BaseModel):
        model_config = ConfigDict(
            alias_generator=AliasGenerator(
                alias=lambda name: f"a_{name}",
                validation_alias=lambda name: AliasPath("payload", name),
                serialization_alias=lambda name: f"ser_{name}",
            )
        )

        first_name: str = Field(json_schema_extra={"validators": [validator]})
        last_name: str = Field(
            alias="surname", json_schema_extra={"validators": [validator]}
        )

    processed_schema: ProcessedSchema = pydantic_model_to_schema(User)

    assert processed_schema.validator_map["$.first_name"] == [validator]
    assert processed_schema.validator_map["$.a_first_name"] == [validator]
    assert processed_schema.validator_map["$.ser_first_name"] == [validator]
    assert processed_schema.validator_map["$.payload.first_name"] == [validator]

    assert processed_schema.validator_map["$.last_name"] == [validator]
    assert processed_schema.validator_map["$.surname"] == [validator]
    assert processed_schema.validator_map["$.a_last_name"] == [validator]
    assert processed_schema.validator_map["$.ser_last_name"] == [validator]
    assert processed_schema.validator_map["$.payload.last_name"] == [validator]


def test_collect_aliases_skips_none_and_deduplicates():
    class Item(BaseModel):
        model_config = ConfigDict(
            alias_generator=AliasGenerator(
                validation_alias=lambda name: (
                    None if name == "internal_id" else f"v_{name}"
                ),
            )
        )

        title: str = Field(alias="item_title")
        internal_id: str

    assert _collect_aliases(Item.model_fields["title"], "title", Item) == [
        "item_title",
        "v_title",
    ]
    assert _collect_aliases(Item.model_fields["internal_id"], "internal_id", Item) == []


def test_pydantic_model_to_schema_with_alias_path():
    validator = NonEmptyStringValidator(on_fail="reask")

    class Account(BaseModel):
        display_name: str = Field(
            validation_alias=AliasChoices("nick", AliasPath("profile", "name")),
            json_schema_extra={"validators": [validator]},
        )

    processed_schema = pydantic_model_to_schema(Account)

    assert "$.nick" in processed_schema.validator_map
    assert "$.profile.name" in processed_schema.validator_map
    assert processed_schema.validator_map["$.profile.name"] == [validator]


def test_guard_for_pydantic_with_alias_generator_validates_aliased_field():
    validator = NonEmptyStringValidator(on_fail="noop")

    class Profile(BaseModel):
        model_config = ConfigDict(
            alias_generator=AliasGenerator(
                alias=lambda name: "".join(
                    word if i == 0 else word.capitalize()
                    for i, word in enumerate(name.split("_"))
                )
            )
        )

        full_name: str = Field(json_schema_extra={"validators": [validator]})

    guard = Guard.for_pydantic(Profile)

    failed = guard.parse(json.dumps({"fullName": "   "}))
    assert failed.validation_passed is False

    passed = guard.parse(json.dumps({"fullName": "Ada Lovelace"}))
    assert passed.validation_passed is True
    assert passed.validated_output == {"fullName": "Ada Lovelace"}

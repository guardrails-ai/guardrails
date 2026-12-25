from pydantic import BaseModel, Field
from typing import List

from guardrails.schema.pydantic_schema import pydantic_model_to_schema

from guardrails.utils.structured_data_utils import (
    json_function_calling_tool,
    schema_to_tool,
    output_format_json_schema,
    set_additional_properties_false_iteratively,
)


class Delivery(BaseModel):
    customer: str = Field(description="customer name")
    pickup_time: str = Field(description="date and time of pickup")
    pickup_location: str = Field(description="address of pickup")
    dropoff_time: str = Field(description="date and time of dropoff")
    dropoff_location: str = Field(description="address of dropoff")
    price: str = Field(description="price of delivery with currency symbol included")
    items: str = Field(
        description="items for pickup/delivery typically"
        " something a single person can carry on a bike",
    )
    number_items: int = Field(description="number of items")


class Schedule(BaseModel):
    deliveries: List[Delivery] = Field(description="deliveries for messenger")


class Person(BaseModel):
    name: str
    age: int
    hair_color: str


def test_pydantic_model_to_schema():
    schema = pydantic_model_to_schema(Schedule)
    tool = schema_to_tool(schema.json_schema)
    assert tool == {
        "type": "function",
        "function": {
            "name": "gd_response_tool",
            "description": "A tool for generating responses to guardrails."
            " It must be called last in every response.",
            "parameters": {
                "$defs": {
                    "Delivery": {
                        "properties": {
                            "customer": {
                                "description": "customer name",
                                "title": "Customer",
                                "type": "string",
                            },
                            "pickup_time": {
                                "description": "date and time of pickup",
                                "title": "Pickup Time",
                                "type": "string",
                            },
                            "pickup_location": {
                                "description": "address of pickup",
                                "title": "Pickup Location",
                                "type": "string",
                            },
                            "dropoff_time": {
                                "description": "date and time of dropoff",
                                "title": "Dropoff Time",
                                "type": "string",
                            },
                            "dropoff_location": {
                                "description": "address of dropoff",
                                "title": "Dropoff Location",
                                "type": "string",
                            },
                            "price": {
                                "description": "price of delivery with"
                                " currency symbol included",
                                "title": "Price",
                                "type": "string",
                            },
                            "items": {
                                "description": "items for pickup/delivery typically"
                                " something a single person can carry on a bike",
                                "title": "Items",
                                "type": "string",
                            },
                            "number_items": {
                                "description": "number of items",
                                "title": "Number Items",
                                "type": "integer",
                            },
                        },
                        "required": [
                            "customer",
                            "pickup_time",
                            "pickup_location",
                            "dropoff_time",
                            "dropoff_location",
                            "price",
                            "items",
                            "number_items",
                        ],
                        "title": "Delivery",
                        "type": "object",
                    }
                },
                "properties": {
                    "deliveries": {
                        "description": "deliveries for messenger",
                        "items": {"$ref": "#/$defs/Delivery"},
                        "title": "Deliveries",
                        "type": "array",
                    }
                },
                "required": ["deliveries"],
                "title": "Schedule",
                "type": "object",
            },
            "required": ["deliveries"],
        },
    }


def test_json_function_calling_tool():
    schema = pydantic_model_to_schema(Person)
    tools = json_function_calling_tool(schema.json_schema)
    assert tools == [
        {
            "type": "function",
            "function": {
                "name": "gd_response_tool",
                "description": "A tool for generating responses to guardrails."
                " It must be called last in every response.",
                "parameters": {
                    "properties": {
                        "name": {"title": "Name", "type": "string"},
                        "age": {"title": "Age", "type": "integer"},
                        "hair_color": {"title": "Hair Color", "type": "string"},
                    },
                    "required": ["name", "age", "hair_color"],
                    "title": "Person",
                    "type": "object",
                },
                "required": ["name", "age", "hair_color"],
            },
        }
    ]


def test_output_format_json_schema():
    schema = output_format_json_schema(Schedule)
    assert schema == {
        "type": "json_schema",
        "json_schema": {
            "name": "Schedule",
            "schema": {
                "additionalProperties": False,
                "$defs": {
                    "Delivery": {
                        "additionalProperties": False,
                        "properties": {
                            "customer": {
                                "description": "customer name",
                                "title": "Customer",
                                "type": "string",
                            },
                            "pickup_time": {
                                "description": "date and time of pickup",
                                "title": "Pickup Time",
                                "type": "string",
                            },
                            "pickup_location": {
                                "description": "address of pickup",
                                "title": "Pickup Location",
                                "type": "string",
                            },
                            "dropoff_time": {
                                "description": "date and time of dropoff",
                                "title": "Dropoff Time",
                                "type": "string",
                            },
                            "dropoff_location": {
                                "description": "address of dropoff",
                                "title": "Dropoff Location",
                                "type": "string",
                            },
                            "price": {
                                "description": "price of delivery with"
                                " currency symbol included",
                                "title": "Price",
                                "type": "string",
                            },
                            "items": {
                                "description": "items for pickup/delivery typically"
                                " something a single person can carry on a bike",
                                "title": "Items",
                                "type": "string",
                            },
                            "number_items": {
                                "description": "number of items",
                                "title": "Number Items",
                                "type": "integer",
                            },
                        },
                        "required": [
                            "customer",
                            "pickup_time",
                            "pickup_location",
                            "dropoff_time",
                            "dropoff_location",
                            "price",
                            "items",
                            "number_items",
                        ],
                        "title": "Delivery",
                        "type": "object",
                    }
                },
                "properties": {
                    "deliveries": {
                        "description": "deliveries for messenger",
                        "items": {"$ref": "#/$defs/Delivery"},
                        "title": "Deliveries",
                        "type": "array",
                    }
                },
                "required": ["deliveries"],
                "title": "Schedule",
                "type": "object",
            },
            "strict": True,
        },
    }


def test_output_format_json_schema_preserves_fields_named_like_schema_keywords():
    class PriceRange(BaseModel):
        minimum: float = Field(ge=0)
        maximum: float = Field(le=100)
        default: float = 5.0
        properties: str = "usd"

    result = output_format_json_schema(PriceRange)
    schema = result["json_schema"]["schema"]
    assert set(schema["properties"].keys()) == {
        "minimum",
        "maximum",
        "default",
        "properties",
    }
    assert schema["required"] == ["minimum", "maximum", "default", "properties"]
    assert schema["additionalProperties"] is False
    # Unsupported constraints are stripped from field schemas, not from properties map
    assert "minimum" not in schema["properties"]["minimum"]
    assert "maximum" not in schema["properties"]["maximum"]
    assert "default" not in schema["properties"]["default"]
    assert "default" not in schema["properties"]["properties"]


def test_set_additional_properties_preserves_defs_named_like_schema_keywords():
    schema = {
        "type": "object",
        "properties": {
            "cfg": {"$ref": "#/$defs/default"},
        },
        "$defs": {
            "default": {
                "type": "object",
                "properties": {
                    "limit": {"type": "integer", "minimum": 1, "maximum": 10},
                },
            },
        },
    }

    set_additional_properties_false_iteratively(schema)

    assert "default" in schema["$defs"]
    nested = schema["$defs"]["default"]
    assert nested["additionalProperties"] is False
    assert nested["required"] == ["limit"]
    assert "minimum" not in nested["properties"]["limit"]
    assert "maximum" not in nested["properties"]["limit"]


def test_set_additional_properties_descends_into_all_subschema_keywords():
    def _obj(field_name: str):
        return {
            "type": "object",
            "properties": {
                field_name: {
                    "type": "integer",
                    "minimum": 0,
                    "maximum": 10,
                    "default": 1,
                }
            },
        }

    schema = {
        "type": "object",
        "patternProperties": {"^x-": _obj("a")},
        "dependentSchemas": {"flag": _obj("b")},
        "dependencies": {
            "schema_dep": _obj("c"),
            "prop_dep": ["other_field"],
        },
        "contains": _obj("d"),
        "propertyNames": {"type": "string", "default": "k"},
        "unevaluatedProperties": _obj("e"),
        "unevaluatedItems": _obj("f"),
        "items": [_obj("g"), {"type": "integer", "minimum": 1, "maximum": 5}],
    }

    set_additional_properties_false_iteratively(schema)

    for sub, field_name in [
        (schema["patternProperties"]["^x-"], "a"),
        (schema["dependentSchemas"]["flag"], "b"),
        (schema["dependencies"]["schema_dep"], "c"),
        (schema["contains"], "d"),
        (schema["unevaluatedProperties"], "e"),
        (schema["unevaluatedItems"], "f"),
        (schema["items"][0], "g"),
    ]:
        assert sub["additionalProperties"] is False
        assert sub["required"] == [field_name]
        prop = sub["properties"][field_name]
        assert "minimum" not in prop
        assert "maximum" not in prop
        assert "default" not in prop

    assert schema["dependencies"]["prop_dep"] == ["other_field"]
    assert "default" not in schema["propertyNames"]
    assert "minimum" not in schema["items"][1]
    assert "maximum" not in schema["items"][1]

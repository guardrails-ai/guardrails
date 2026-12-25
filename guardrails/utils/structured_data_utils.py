from typing import Dict, List, Optional
from guardrails.logger import logger
from guardrails.types.pydantic import ModelOrListOfModels


# takes processed schema and converts it to a openai tool object
def schema_to_tool(schema: Dict) -> dict:
    tool = {
        "type": "function",
        "function": {
            "name": "gd_response_tool",
            "description": "A tool for generating responses to guardrails."
            " It must be called last in every response.",
            "parameters": schema,
            "required": schema.get("required") or [],
        },
    }
    return tool


def set_additional_properties_false_iteratively(schema):
    stack = [schema]
    while stack:
        current = stack.pop()
        if not isinstance(current, dict):
            continue

        if "properties" in current and isinstance(current["properties"], dict):
            current["required"] = list(
                current["properties"].keys()
            )  # this has to be set
            stack.extend(current["properties"].values())

        for map_key in (
            "$defs",
            "definitions",
            "patternProperties",
            "dependentSchemas",
        ):
            mapping = current.get(map_key)
            if isinstance(mapping, dict):
                stack.extend(mapping.values())

        dependencies = current.get("dependencies")
        if isinstance(dependencies, dict):
            stack.extend(v for v in dependencies.values() if isinstance(v, dict))

        if "maximum" in current:
            logger.warning("Property maximum is not supported. Dropping")
            current.pop("maximum")  # the api does not like these set
        if "minimum" in current:
            logger.warning("Property minimum is not supported. Dropping")
            current.pop("minimum")  # the api does not like these set
        if "default" in current:
            logger.warning("Property default is not supported. Marking field Required")
            current.pop("default")  # the api does not like these set

        if "additionalProperties" not in current and current.get("type") == "object":
            current["additionalProperties"] = False  # the api needs these set

        items = current.get("items")
        if isinstance(items, dict):
            stack.append(items)
        elif isinstance(items, list):
            stack.extend(items)

        for subschema_key in (
            "additionalProperties",
            "contains",
            "propertyNames",
            "unevaluatedProperties",
            "unevaluatedItems",
            "not",
            "if",
            "then",
            "else",
        ):
            subschema = current.get(subschema_key)
            if isinstance(subschema, dict):
                stack.append(subschema)

        for list_key in ("anyOf", "oneOf", "allOf", "prefixItems"):
            subschemas = current.get(list_key)
            if isinstance(subschemas, list):
                stack.extend(subschemas)


def json_function_calling_tool(
    schema: Dict,
    tools: Optional[List] = None,
) -> List:
    tools = tools or []
    tools.append(schema_to_tool(schema))  # type: ignore
    return tools


def output_format_json_schema(schema: ModelOrListOfModels) -> dict:
    parsed_schema = schema.model_json_schema()  # type: ignore

    set_additional_properties_false_iteratively(parsed_schema)

    return {
        "type": "json_schema",
        "json_schema": {
            "name": parsed_schema["title"],
            "schema": parsed_schema,
            "strict": True,
        },  # type: ignore
    }

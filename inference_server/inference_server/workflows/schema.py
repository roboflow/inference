"""Build the server's structural V2 JSON Schema from installed declarations."""

from roboflow_workflows.v2.engine.compilation import definition
from roboflow_workflows.v2.engine.operators.contract import INPUT_MAP_ROLES
from roboflow_workflows.v2.engine.reactions.plan import (
    DEFAULT_HANDLER_INPUT_OWNERSHIP,
    HANDLER_ERROR_POLICIES,
    HANDLER_INPUT_OWNERSHIPS,
    OVERFLOW_POLICIES,
    SYSTEM_EVENTS,
)
from roboflow_workflows.v2.engine.recovery import ERROR_POLICIES, RECOVERY_MODES, Policy


def _object(properties, *required):
    return {
        "type": "object",
        "properties": properties,
        "required": list(required),
        "additionalProperties": False,
    }


def _array(items, **limits):
    return {"type": "array", "items": items, **limits}


def _ref(key):
    return {"$ref": f"#/$defs/{key}"}


def _scope_refs(value, *, prefix):
    # Each Pydantic parameter schema owns a separate $defs namespace.
    if isinstance(value, list):
        return [_scope_refs(item, prefix=prefix) for item in value]
    if isinstance(value, dict):
        return {key: _scope_refs(item, prefix=prefix) for key, item in value.items()}
    if isinstance(value, str) and value.startswith("#/$defs/"):
        return prefix + value[1:]
    return value


def _components(entries, *, defs, category):
    choices = []
    for index, entry in enumerate(entries):
        key = f"{category}{index}"
        schema = _scope_refs(entry["params_schema"], prefix=_ref(key)["$ref"])
        schema["title"] = entry["type"]
        schema["description"] = entry["description"] or entry["type"]
        props = schema.setdefault("properties", {})
        props.update(name=_ref("Name"), type={"enum": entry["identities"]})
        required = schema.setdefault("required", [])
        required.extend(["type", "name"])
        for key_name in (
            "model_package_id",
            "text_detection_package_id",
            "text_recognition_package_id",
        ):
            if key_name in props:
                props[key_name] = {"type": "null"}
        for field, allowed in (
            ("sms_provider", "Roboflow Managed API Key"),
            ("email_provider", "Roboflow Managed API Key"),
            ("write_to_event_store", False),
        ):
            if field in props:
                props[field] = {"const": allowed}
        if category == "Block" and "execution" not in entry.get("fields", {}):
            props.setdefault("execution", _ref("StepExecution"))
        if category == "Source":
            # The pipeline binds camera references from video_configuration.
            schema["required"] = [
                k for k in required if k not in ("reference", "references")
            ]
        if category == "Operator":
            maps = [
                k for k, role in INPUT_MAP_ROLES.items() if role in entry["input_roles"]
            ]
            for field in maps:
                props[field] = {
                    "type": "object",
                    "additionalProperties": _ref("Selector"),
                }
            schema["anyOf"] = [
                {"required": [field], "properties": {field: {"minProperties": 1}}}
                for field in maps
            ]
        defs[key] = schema
        choices.append(_ref(key))
    return choices


def _inputs():
    name = _ref("Name")
    kinds = _ref("Kinds")
    axis = _object(
        {
            "id": name,
            "kind": {"enum": list(definition.INPUT_AXIS_KINDS)},
            "stationary": {"type": "boolean"},
        },
        "id",
        "kind",
    )
    choices = [
        _object(
            {"name": name, "kind": kinds, "axes": _array(axis), "default_value": {}},
            "name",
        )
    ]
    for identity, fixed in definition.BATCH_INPUT_KINDS.items():
        fields = {"type": {"const": identity}, "name": name}
        if fixed is None:
            fields.update(
                kind=kinds,
                dimensionality={
                    "type": "integer",
                    "minimum": 1,
                    "maximum": definition.MAX_INPUT_DIMENSIONALITY,
                },
            )
        else:
            fields.update(
                kind={"enum": [fixed[0], list(fixed)]}, dimensionality={"const": 1}
            )
        choices.append(_object(fields, "type", "name"))
    choices.append(
        _object(
            {
                "type": {"enum": list(definition.PARAMETER_TYPES)},
                "name": name,
                "kind": kinds,
                "default_value": {},
                "dimensionality": {"const": 0},
            },
            "type",
            "name",
        )
    )
    return {"oneOf": choices}


def _reactions(segment):
    name = _ref("Name")
    path = rf"{segment}(?:/{segment})*"
    event = {
        "type": "string",
        "pattern": rf"^\$(?:(?:steps|state_machines)\.{path}\.events\.{segment}|signals\.{segment}|system\.events\.(?:{'|'.join(SYSTEM_EVENTS)}))$",
    }
    queue = _object(
        {
            "max_depth": {"type": "integer", "minimum": 1},
            "overflow": {"enum": list(OVERFLOW_POLICIES)},
        }
    )

    def execution_fields(mode):
        return {
            "mode": {"const": mode},
            "on_error": {"enum": list(HANDLER_ERROR_POLICIES)},
            "input_ownership": {
                "enum": list(HANDLER_INPUT_OWNERSHIPS),
                "default": DEFAULT_HANDLER_INPUT_OWNERSHIP[mode],
            },
        }

    execution = {
        "oneOf": [
            _object(execution_fields("sync")),
            _object({**execution_fields("async"), "queue": queue}, "mode"),
        ]
    }
    names = {"anyOf": [name, _array(name, minItems=1, uniqueItems=True)]}
    transition = _object(
        {
            "name": name,
            "from": names,
            "to": names,
            "on": event,
            "handler": name,
            "emit": _object({"name": name, "fields": {"type": "object"}}, "name"),
        },
        "name",
        "from",
        "to",
    )
    transition["oneOf"] = [
        {"required": ["on"], "properties": {"to": name}},
        {"required": ["handler"]},
    ]
    return {
        "state": _object({"global": {"type": "object"}, "source": {"type": "object"}}),
        "signals": _array(
            _object(
                {
                    "name": name,
                    "fields": {"type": "object", "additionalProperties": _ref("Kinds")},
                    "description": {"type": "string"},
                },
                "name",
            )
        ),
        "handlers": _array(
            _object(
                {
                    "name": name,
                    "on": event,
                    "execution": execution,
                    "bindings": {"type": "object"},
                    "workflow": _ref("HandlerWorkflow"),
                },
                "name",
                "on",
                "workflow",
            )
        ),
        "state_machines": _array(
            _object(
                {
                    "name": name,
                    "scope": {"enum": list(definition.MACHINE_SCOPES)},
                    "states": names,
                    "initial_state": name,
                    "on_state_loss": {
                        "default": "fail",
                        "oneOf": [
                            {"enum": ["fail", "reinitialize"]},
                            _object(
                                {"action": {"const": "recover"}, "state": name},
                                "action",
                                "state",
                            ),
                        ],
                    },
                    "transitions": _array(transition),
                    "description": {"type": "string"},
                },
                "name",
                "scope",
                "states",
                "initial_state",
                "transitions",
            )
        ),
    }


def _failure_options(*, inherit):
    fields = {
        "on_error": {"enum": list(ERROR_POLICIES)},
        "recovery_mode": {"enum": list(RECOVERY_MODES)},
    }
    if not inherit:
        defaults = Policy()
        fields["on_error"]["default"] = defaults.on_error
        fields["recovery_mode"]["default"] = defaults.recovery_mode

    return fields


def _settings(segment):
    enable = _object(
        {
            "type": {"const": "enable"},
            "steps": _array(
                {"type": "string", "pattern": r"^\$steps\..+"},
                minItems=1,
                uniqueItems=True,
            ),
            "enabled": {"type": "boolean"},
            "state": {"enum": list(definition.CONTROL_STATE_POLICIES)},
            "suspends_effects": {"type": "boolean"},
        },
        "type",
        "steps",
    )
    control = _object(
        {
            "type": {"const": "input"},
            "input": {"type": "string", "pattern": rf"^(?:\$inputs\.)?{segment}$"},
            "default": {},
        },
        "type",
        "input",
    )
    quality = {"type": "string", "minLength": 1}
    return {
        "controls": {
            "type": "object",
            "additionalProperties": {"oneOf": [enable, control]},
        },
        "execution": _object(
            {
                **_failure_options(inherit=False),
                "quality": quality,
                "step_quality": {"type": "object", "additionalProperties": quality},
            }
        ),
    }


def definition_schema(catalogue: dict) -> dict:
    """Describe the JSON accepted for authoring a V2 graph on this deployment.

    Args:
        catalogue: Native engine introspection document.

    Returns:
        A self-contained Draft 2020-12 schema. Graph semantics require compilation.
    """
    grammar = catalogue["selector_grammar"]
    segment = grammar["name_segment"]
    name = _ref("Name")
    kind = {"type": "string", "minLength": 1}
    defs = {
        "Name": {"type": "string", "pattern": f"^{segment}$"},
        "Kinds": {"anyOf": [kind, _array(kind, minItems=1)]},
        "Selector": {"type": "string", "pattern": grammar["data_selector"]},
        "Input": _inputs(),
        "StepExecution": {
            **_object(_failure_options(inherit=True)),
            "description": "Each omitted field inherits the workflow setting.",
        },
        "Nested": _object(
            {
                "type": {"enum": list(definition.NESTED_WORKFLOW_TYPES)},
                "name": name,
                "execution_mode": {"const": "embedded"},
                "parameter_bindings": {"type": "object"},
                "workflow_definition": _ref("Embedded"),
                "workflow_workspace_id": {"type": "string", "pattern": r"\S"},
                "workflow_id": {"type": "string", "pattern": r"\S"},
                "workflow_version_id": {"type": "string"},
            },
            "type",
            "name",
        ),
        "JsonField": _object(
            {
                "name": name,
                "type": {"const": definition.JSON_FIELD_TYPE},
                "selector": _ref("Selector"),
                "coordinates_system": {"enum": list(definition.COORDINATES_SYSTEMS)},
            },
            "name",
            "selector",
        ),
    }
    defs["Nested"]["oneOf"] = [
        {"required": ["workflow_definition"]},
        {"required": ["workflow_workspace_id", "workflow_id"]},
    ]
    defs["Nested"]["dependentRequired"] = {
        "workflow_workspace_id": ["workflow_id"],
        "workflow_id": ["workflow_workspace_id"],
    }
    flat = _array(_ref("JsonField"))
    handler = rf"\$handlers\.{segment}(?:/{segment})*"
    defs["OutputGroup"] = _object(
        {
            "name": name,
            "type": {"const": definition.OUTPUT_GROUP_TYPE},
            "anchor": {
                "type": "string",
                "pattern": rf"^(?:\$(?:sources|operators)\.{segment}\.{segment}|{handler}(?:\.{segment})?)$",
            },
            "outputs": _array(
                {
                    "oneOf": [
                        _ref("JsonField"),
                        _object(
                            {
                                "name": name,
                                "type": {"const": "JsonField"},
                                "selector": {
                                    "type": "string",
                                    "pattern": rf"^{handler}\.{segment}$",
                                },
                            },
                            "name",
                            "selector",
                        ),
                    ]
                }
            ),
        },
        "type",
        "name",
        "anchor",
        "outputs",
    )
    steps = _components(catalogue["blocks"], defs=defs, category="Block")
    if catalogue.get("deployment", {}).get("nested_workflows", True):
        steps.append(_ref("Nested"))
    else:
        del defs["Nested"]
    sources = _components(catalogue["sources"], defs=defs, category="Source")
    operators = _components(catalogue["operators"], defs=defs, category="Operator")
    shared = {
        "version": {"const": definition.SUPPORTED_VERSION},
        "inputs": _array(_ref("Input")),
        "steps": _array({"oneOf": steps} if steps else False),
        "outputs": {"anyOf": [flat, _array(_ref("OutputGroup"), minItems=1)]},
        "dynamic_blocks_definitions": _array(False),
        **_reactions(segment),
    }
    if not sources:
        shared["state_machines"] = _array(False)
    embedded = {**shared, "steps": {**shared["steps"], "minItems": 1}, "outputs": flat}
    embedded.pop("signals")
    defs["Embedded"] = _object(embedded, "version", "steps")
    handler_fields = {
        key: value
        for key, value in embedded.items()
        if key not in ("handlers", "state_machines", "state")
    }
    defs["HandlerWorkflow"] = _object(handler_fields, "steps")
    root = _object(
        {
            **shared,
            **_settings(segment),
            "sources": _array({"oneOf": sources} if sources else False, maxItems=1),
            "operators": _array({"oneOf": operators} if operators else False),
        },
        "version",
    )
    root.update(
        {
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "title": "Workflows V2",
            "$defs": defs,
            "if": {"required": ["sources"], "properties": {"sources": {"minItems": 1}}},
            "then": {
                "required": ["outputs"],
                "properties": {
                    "outputs": _array(_ref("OutputGroup"), minItems=1, maxItems=1)
                },
            },
        }
    )
    return root

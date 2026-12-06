"""Making a Pydantic schema acceptable to a provider's strict JSON mode.

Sending ``model_json_schema()`` to Groq with
``response_format.type = "json_schema"`` and ``strict: true`` returns
**HTTP 400**, and not because the model lacks support.

**Which clause is actually missing, measured by a control call rather than
inferred.** the LLM follow-up recorded the cause as a missing
``additionalProperties: false``. That is wrong for the schemas in this
project, and the correction is worth stating because it changes what the fix
has to do. Pydantic *does* emit ``additionalProperties: false`` whenever the
model sets ``extra="forbid"``, which every schema here does. What it omits is
``required``: a field with a default is left out of it, so an extraction
schema whose 24 fields all default to ``None`` arrives with ``required``
absent entirely. Sending that exact schema returns::

    400: invalid JSON schema for response_format: 'InvoiceFields':
    /required: `required` is required to be ...

So ``required`` was the blocker. ``additionalProperties`` is still set here,
because it is genuinely absent from any object that does *not* declare
``extra="forbid"`` -- nested ``$defs`` generated from a plain model, for
instance -- and a schema that is accepted for two reasons is cheaper than one
accepted for one.

So the schema is post-processed here rather than at the call site. Two
transformations, applied to every object node at every depth including
``$defs``:

1. ``additionalProperties: false``.
2. ``required`` set to *all* properties.

The second needs care, and this is the part worth reading. Strict mode has no
notion of an optional field: a property is either required or forbidden. The
extraction schema needs "this field is not on the page", which is normally
expressed by omission. Forcing every key into ``required`` would make the model
invent a value for every field it could not find -- the exact failure the
hallucination metric exists to catch. The resolution is that optionality is
carried in the *type* (``str | None``) instead of in ``required``: the key must
always be present, and ``null`` is the way to say "not found". Pydantic already
emits ``anyOf: [{"type": "string"}, {"type": "null"}]`` for those fields, so
the two mechanisms compose, and the model is told to return a key with ``null``
rather than drop it.

The local validation in :class:`~doculens.llm.base.BaseLLMClient` is kept
either way. The provider's mode reduces how often a corrective retry is needed;
it is not what is trusted.
"""

from __future__ import annotations

import copy
from typing import Any

_OBJECT = "object"


def _is_object_node(node: Any) -> bool:
    """Report whether a schema node describes a JSON object.

    A node counts as an object when it says so, or when it carries
    ``properties`` without a type -- which Pydantic emits for some models.

    Args:
        node: A JSON Schema node.

    Returns:
        Whether to apply the strict-mode transformations to it.
    """
    if not isinstance(node, dict):
        return False
    if node.get("type") == _OBJECT:
        return True
    return "properties" in node and "type" not in node


def _tighten(node: Any) -> None:
    """Apply the strict-mode rules to one node and everything under it.

    Args:
        node: A JSON Schema node, mutated in place.
    """
    if isinstance(node, list):
        for item in node:
            _tighten(item)
        return
    if not isinstance(node, dict):
        return

    if _is_object_node(node):
        node["additionalProperties"] = False
        properties = node.get("properties")
        if isinstance(properties, dict) and properties:
            # Every property required; absence is expressed as null in the
            # type, not by omission. See the module docstring.
            node["required"] = list(properties)

    for value in node.values():
        _tighten(value)


def strict_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of ``schema`` that a strict JSON mode will accept.

    Args:
        schema: The output of ``model_json_schema()``.

    Returns:
        A deep copy with ``additionalProperties: false`` and a complete
        ``required`` list on every object node, at every depth.
    """
    tightened = copy.deepcopy(schema)
    _tighten(tightened)
    return tightened

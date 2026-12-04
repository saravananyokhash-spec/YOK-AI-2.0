"""Production Requirements Agent interface contract (Phase 4.1; non-executable)."""

from copy import deepcopy
from typing import Any

from pydantic import BaseModel, ConfigDict

from yok_ai.multi_agent.protocol import AgentRole
from yok_ai.multi_agent.specialists.requirements.enums import RequestIntent
from yok_ai.multi_agent.specialists.requirements.schemas import (
    REQUIREMENTS_SCHEMA_VERSION,
    RequirementsInput,
    RequirementsSpecification,
)

REQUIREMENTS_AGENT_ID = "requirements-agent"
REQUIREMENTS_AGENT_ROLE = AgentRole.REQUIREMENTS.value
REQUIREMENTS_AGENT_CAPABILITY = "requirements_analysis"
REQUIREMENTS_ALLOWED_TOOLS: tuple[str, ...] = ()
REQUIREMENTS_OUTPUT_ARTIFACT = "requirements_specification.json"


def _inline_json_schema_refs(schema: dict[str, Any]) -> dict[str, Any]:
    """Expand local #/$defs/... $ref entries for WorkflowTask self-contained schema rules."""
    defs = schema.get("$defs", {})

    def _resolve(node: Any) -> Any:
        if isinstance(node, dict):
            if "$ref" in node and isinstance(node["$ref"], str):
                ref_name = node["$ref"].removeprefix("#/$defs/")
                if ref_name in defs:
                    resolved = _resolve(deepcopy(defs[ref_name]))
                    extra = {k: _resolve(v) for k, v in node.items() if k != "$ref"}
                    if isinstance(resolved, dict):
                        return {**resolved, **extra}
                    return resolved
            return {k: _resolve(v) for k, v in node.items() if k != "$defs"}
        if isinstance(node, list):
            return [_resolve(item) for item in node]
        return node

    return _resolve(deepcopy(schema))


class RequirementsAgentContract(BaseModel):
    """Static interface specification for the upcoming Phase 4.2 Requirements Agent.

    This contract defines identity, capability, tool boundaries, and schemas without
    registering an executable placeholder or invoking any model provider.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    agent_id: str = REQUIREMENTS_AGENT_ID
    role: str = REQUIREMENTS_AGENT_ROLE
    capabilities: tuple[str, ...] = (REQUIREMENTS_AGENT_CAPABILITY,)
    allowed_tools: tuple[str, ...] = REQUIREMENTS_ALLOWED_TOOLS
    supported_intents: tuple[RequestIntent, ...] = tuple(RequestIntent)
    input_schema_version: str = REQUIREMENTS_SCHEMA_VERSION
    output_schema_version: str = REQUIREMENTS_SCHEMA_VERSION
    output_artifact: str = REQUIREMENTS_OUTPUT_ARTIFACT
    requires_model_router: bool = True
    allows_filesystem_mutation: bool = False
    allows_shell_execution: bool = False

    @staticmethod
    def input_json_schema() -> dict[str, Any]:
        """Return the JSON Schema for RequirementsInput."""
        return RequirementsInput.model_json_schema()

    @staticmethod
    def output_json_schema(*, inline_refs: bool = False) -> dict[str, Any]:
        """Return the JSON Schema for RequirementsSpecification."""
        raw = RequirementsSpecification.model_json_schema()
        return _inline_json_schema_refs(raw) if inline_refs else raw

    @staticmethod
    def workflow_output_schema() -> dict[str, Any]:
        """Return a $ref-free JSON Schema compatible with WorkflowTask.expected_output_schema."""
        return _inline_json_schema_refs(RequirementsSpecification.model_json_schema())

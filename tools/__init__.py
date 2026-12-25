"""ULTRON centralized Tool Registry & built-in permission-controlled tools."""

from tools.builtin import register_builtin_tools
from tools.registry import (
    ToolAuthorityError,
    ToolDefinition,
    ToolExecutionRecord,
    ToolHealth,
    ToolInputSchema,
    ToolParameterSpec,
    ToolRegistrationError,
    ToolRegistry,
    ToolRegistryError,
    ToolResult,
    ToolRiskLevel,
    ToolValidationError,
)

__all__ = [
    "ToolAuthorityError",
    "ToolDefinition",
    "ToolExecutionRecord",
    "ToolHealth",
    "ToolInputSchema",
    "ToolParameterSpec",
    "ToolRegistrationError",
    "ToolRegistry",
    "ToolRegistryError",
    "ToolResult",
    "ToolRiskLevel",
    "ToolValidationError",
    "register_builtin_tools",
]

"""Cross-app MCP and Skill integration helpers."""

from llm_council.integrations.installer import (
    COUNCIL_SKILL_MARKDOWN,
    IntegrationAction,
    install_integrations,
    resolve_mcp_command,
)

__all__ = [
    "COUNCIL_SKILL_MARKDOWN",
    "IntegrationAction",
    "install_integrations",
    "resolve_mcp_command",
]

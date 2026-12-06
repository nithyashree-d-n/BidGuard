"""BidGuard FastMCP server package."""

from __future__ import annotations

from typing import Any

__all__ = [
    "TOOL_NAMES",
    "call_tool",
    "create_mcp_server",
    "create_streamable_http_app",
    "get_tool_registry",
    "run_server",
]


def __getattr__(name: str) -> Any:
    if name in __all__:
        from bidguard.mcp_server import server

        return getattr(server, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

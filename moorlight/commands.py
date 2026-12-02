"""The command table shared by the UI, the HTTP API and the MCP tools (filled by @command on Session methods)."""
from __future__ import annotations

COMMANDS: dict[str, dict] = {}


def command(desc, params=None, view_only=False):
    """Register a Session method as a command. params: {name: (json_type, description)}."""
    def deco(fn):
        COMMANDS[fn.__name__] = {"fn": fn, "desc": desc, "params": params or {}, "view_only": view_only}
        return fn
    return deco

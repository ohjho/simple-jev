"""Workaround for a Gradio MCP bug with ``gr.File(file_count="multiple")`` inputs.

Verified against Gradio 6.27.0 / mcp 1.30.0 (identical code in 6.28.0; present since 5.38).

The bug
-------
A multi-file input's API schema is Pydantic's ``ListFiles`` document::

    {"$defs": {"FileData": ...}, "items": {"$ref": "#/$defs/FileData"}, "type": "array"}

``GradioMCPServer.get_input_schema`` pastes it verbatim as a *property* of the MCP tool's
``inputSchema``. The ``$ref`` is root-relative, the root has no ``$defs``, so the reference
dangles. The ``mcp`` SDK validates every tool call against ``inputSchema`` and rejects any
non-empty list with ``PointerToNowhere: '/$defs/FileData' does not exist`` (an empty list never
dereferences the ``$ref`` and passes, so the tool looks healthy until used).

``GradioMCPServer.simplify_filedata_schema`` only rewrites the scalar ``FileData`` case. For lists
it (a) leaves ``$defs``/``$ref`` in place and (b) records *schema* paths
(``['images', 'items']``) instead of *data* paths (``['images', 0]``), so
``convert_strings_to_filedata`` never turns the URLs into the ``{"path": ...}`` dicts that
``gradio_client`` needs — fixing the schema alone is not enough.

The fix
-------
``apply()`` wraps those two methods: list-of-file ``items`` become the same
``{"type": "string", "format": "Gradio File Input ..."}`` node Gradio emits for single files, the
position is recorded as ``[..., "*"]`` (every element), and the converter treats ``"*"`` as a
wildcard for list indices while reusing Gradio's own string -> FileData logic (http(s) and
``data:`` URLs). Single-file inputs are untouched.

Retiring this file
------------------
``apply_if_needed`` checks the real schema first and logs an INFO line when Gradio no longer emits
a dangling ``$ref``. When you see that line, delete this module and its call in ``app.py``.
"""

from __future__ import annotations

import json
from typing import Any

from loguru import logger

FILE_FMT = "Gradio File Input - a http or https url to a file"
_FLAG = "_listfiles_patched"


def _descend(node: Any, key: Any) -> Any:
    # Gradio's recorded paths skip the "properties" level of object schemas.
    if isinstance(node, dict) and key not in node and "properties" in node:
        node = node["properties"]
    return node[key]


def apply() -> None:
    """Patch ``GradioMCPServer`` in place (idempotent)."""
    from gradio.mcp import GradioMCPServer

    if getattr(GradioMCPServer, _FLAG, False):
        return
    orig_simplify = GradioMCPServer.simplify_filedata_schema
    orig_convert = GradioMCPServer.convert_strings_to_filedata

    def simplify_filedata_schema(self, schema):  # noqa: ANN001 - mirrors Gradio's signature
        simplified, positions = orig_simplify(self, schema)
        fixed: list[list[Any]] = []
        for pos in positions:
            if pos and pos[-1] == "items":  # list-of-files input (ListFiles)
                arr_path = list(pos[:-1])
                node = simplified
                for key in arr_path:
                    node = _descend(node, key)
                node.pop("$defs", None)
                node.pop("title", None)
                node["items"] = {"type": "string", "format": FILE_FMT}
                fixed.append(arr_path + ["*"])  # data path: every element of the list
            elif "$defs" in pos:
                continue  # a definition, not a data location
            else:
                fixed.append(list(pos))
        return simplified, fixed

    def convert_strings_to_filedata(self, value, positions):  # noqa: ANN001
        wanted = [[("*" if isinstance(p, int) else p) for p in pos] for pos in positions]

        def walk(node: Any, path: list[Any]) -> Any:
            if isinstance(node, dict):
                return {k: walk(v, path + [k]) for k, v in node.items()}
            if isinstance(node, list):
                return [walk(v, path + ["*"]) for v in node]
            if isinstance(node, str) and path in wanted:
                # Reuse Gradio's own str -> FileData logic (http(s) URLs, data: URLs, error text).
                return orig_convert(self, {"x": node}, [["x"]])["x"]
            return node

        return walk(value, [])

    GradioMCPServer.simplify_filedata_schema = simplify_filedata_schema
    GradioMCPServer.convert_strings_to_filedata = convert_strings_to_filedata
    setattr(GradioMCPServer, _FLAG, True)


def _tool_schemas(blocks, api_name: str | None) -> list[dict[str, Any]]:  # noqa: ANN001
    """Input schemas of the MCP tool(s) behind ``api_name`` (or of every tool when None).

    Looked up by endpoint, not by tool name: on a Hugging Face Space Gradio prefixes every tool
    name with the Space name (``<space>_ask_vlm``), so the local name would not be found there.
    """
    from gradio.mcp import GradioMCPServer

    server = GradioMCPServer(blocks)
    endpoint = None if api_name is None else "/" + api_name.lstrip("/")
    names = [tool for tool, ep in server.tool_to_endpoint.items() if endpoint is None or ep == endpoint]
    if not names:
        raise ValueError(f"no MCP tool is bound to endpoint {endpoint!r}; tools: {list(server.tool_to_endpoint)}")
    return [server.get_input_schema(name)[0] for name in names]


def needed(blocks, api_name: str | None = None) -> bool:  # noqa: ANN001
    """True when Gradio still emits a dangling ``$ref`` in the tool's input schema."""
    return any('"$ref"' in json.dumps(schema) for schema in _tool_schemas(blocks, api_name))


def apply_if_needed(blocks, api_name: str | None = None) -> bool:  # noqa: ANN001
    """Patch only when the bug is present. Returns True when the patch was applied.

    ``api_name`` is the REST endpoint name (``"ask_vlm"``), which is stable across local runs and
    Spaces; None checks every tool. Must run before ``blocks.launch()``, which constructs the
    ``GradioMCPServer``.
    """
    import gradio as gr

    if not needed(blocks, api_name):
        logger.info(
            "gradio {} emits a valid MCP schema for list-of-files inputs; "
            "the patch is no longer needed - delete gradio_mcp_listfiles_patch.py",
            gr.__version__,
        )
        return False
    apply()
    if needed(blocks, api_name):  # fail loudly rather than ship a broken tool
        raise RuntimeError("gradio_mcp_listfiles_patch did not remove the dangling $ref; Gradio internals changed")
    logger.warning(
        "gradio {}: patched GradioMCPServer so MCP calls with a non-empty list of files validate "
        "(see gradio_mcp_listfiles_patch.py)",
        gr.__version__,
    )
    return True

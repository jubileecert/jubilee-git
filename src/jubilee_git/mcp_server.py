"""Pure-stdlib Model Context Protocol (MCP) JSON-RPC 2.0 stdio server for `jubilee-git` (`jbit mcp`; legacy alias `jit mcp`).

Zero external MCP dependencies, zero version conflicts, zero `assert` statements (`python -O -B` safe).
Supports both standard MCP newline-delimited JSON-RPC over stdio AND `Content-Length:` framing.
Never writes diagnostic output to stdout (stdout is reserved strictly for JSON-RPC frames).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, BinaryIO, Dict, List, Mapping, Optional, Tuple, Union

from . import __version__
from .errors import JitError
from .repo import JitRepo

SERVER_NAME: str = "jubilee-git"
SERVER_VERSION: str = __version__
DEFAULT_PROTOCOL_VERSION: str = "2024-11-05"
SUPPORTED_PROTOCOL_VERSIONS: frozenset[str] = frozenset(
    {"2024-11-05", "2025-03-26", "2025-06-18"}
)

MCP_INSTRUCTIONS: str = (
    "Git for AI Agent Memory (jubilee-git / jbit CLI; legacy alias: jit) powered by jubilee-ai exact Hot==Cold unlearning. "
    "Use jit_query to retrieve relevant episodic facts alongside always-active zero-cue standing rules, "
    "jit_remember to commit facts with provenance DAG parents, jit_add_rule to add standing zero-cue rules, "
    "jit_forget for exact cascading excision with Sticky C* anti-resurrection and Ed25519 deletion receipts, "
    "jit_branch / jit_checkout for isolated memory workspaces, and jit_verify for live k! permutation audits."
)

TOOLS_SPEC: List[Dict[str, Any]] = [
    {
        "name": "jit_remember",
        "description": (
            "Commit an episodic fact to the active (or specified) memory branch with optional "
            "provenance DAG parents and source URI. Protected by Sticky C* against deleted IDs, "
            "normalized duplicate content hashes, and tainted parents."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "text": {
                    "type": "string",
                    "description": "Fact text to store in episodic memory.",
                },
                "item_id": {
                    "type": "string",
                    "description": "Optional explicit unique ID (auto-generated if omitted).",
                },
                "parents": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional parent memory IDs for provenance DAG tracking.",
                },
                "source": {
                    "type": "string",
                    "description": "Optional source URI or origin metadata.",
                },
                "branch": {
                    "type": "string",
                    "description": "Optional target branch (defaults to active HEAD branch).",
                },
            },
            "required": ["text"],
            "additionalProperties": False,
        },
    },
    {
        "name": "jit_add_rule",
        "description": (
            "Commit an always-active zero-cue standing rule to the P-lane rule registry. "
            "Standing rules are returned on every jit_query sorted canonically by (priority, item_id) "
            "and never silently drop out regardless of query wording."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "text": {
                    "type": "string",
                    "description": "Standing rule instruction text.",
                },
                "item_id": {
                    "type": "string",
                    "description": "Optional explicit unique rule ID (auto-generated if omitted).",
                },
                "priority": {
                    "type": "integer",
                    "default": 1,
                    "description": "Canonical priority integer (lower value = higher precedence; default 1).",
                },
                "parents": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional parent IDs for provenance DAG tracking.",
                },
                "source": {
                    "type": "string",
                    "description": "Optional source URI or origin metadata.",
                },
                "branch": {
                    "type": "string",
                    "description": "Optional target branch (defaults to active HEAD branch).",
                },
            },
            "required": ["text"],
            "additionalProperties": False,
        },
    },
    {
        "name": "jit_query",
        "description": (
            "Retrieve top-k relevant episodic facts plus always-active standing rules and the current "
            "canonical D_serve digest. Protected by Unicode homoglyph/zero-width normalization and OOD abstention."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Natural-language or structured-ID query text.",
                },
                "top_k": {
                    "type": "integer",
                    "default": 5,
                    "minimum": 0,
                    "description": "Maximum number of episodic facts to return (default 5).",
                },
                "include_rules": {
                    "type": "boolean",
                    "default": True,
                    "description": "Whether to include always-active standing rules (default true).",
                },
                "branch": {
                    "type": "string",
                    "description": "Optional branch to query (defaults to active HEAD branch).",
                },
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    },
    {
        "name": "jit_forget",
        "description": (
            "Permanently excise an item with exact Hot==Cold (DelSHA==0) unlearning, optional transitive "
            "provenance DAG cascade deletion, Sticky C* anti-resurrection lock (item ID + normalized content "
            "hash), and an offline-verifiable Ed25519 Deletion Receipt."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "item_id": {
                    "type": "string",
                    "description": "ID of the fact or standing rule to permanently forget.",
                },
                "cascade": {
                    "type": "boolean",
                    "default": True,
                    "description": "Cascade deletion to all provenance DAG descendants (default true).",
                },
                "reason": {
                    "type": "string",
                    "default": "user_forget",
                    "description": "Audit reason recorded in the signed deletion receipt.",
                },
                "branch": {
                    "type": "string",
                    "description": "Optional target branch (defaults to active HEAD branch).",
                },
                "receipt_path": {
                    "type": "string",
                    "description": "Optional filesystem path to write a copy of the Ed25519 receipt JSON.",
                },
                "witness_url": {
                    "type": "string",
                    "description": "Optional external witness URL (posts root hashes ONLY, zero plaintext).",
                },
                "all_branches": {
                    "type": "boolean",
                    "default": False,
                    "description": "If true, excise and tombstone across every branch in the repository.",
                },
            },
            "required": ["item_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "jit_branch",
        "description": "Create a new isolated memory branch (when `name` is provided) or list all branches.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "description": "New branch name to create. Omit to list existing branches.",
                },
                "from_branch": {
                    "type": "string",
                    "description": "Source branch to fork from (defaults to active HEAD branch).",
                },
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "jit_checkout",
        "description": "Switch the active HEAD memory workspace to an existing branch.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "description": "Existing branch name to check out.",
                },
            },
            "required": ["name"],
            "additionalProperties": False,
        },
    },
    {
        "name": "jit_status",
        "description": (
            "Inspect repository status: active branch, fact count, rule count, Sticky C* tombstone count, "
            "archived receipt count, WAL length, and canonical D_serve digest."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "branch": {
                    "type": "string",
                    "description": "Optional branch to inspect (defaults to active HEAD branch).",
                },
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "jit_verify",
        "description": (
            "Run a live cryptographic audit verifying WAL hash-chain integrity, Hot==Cold (DelSHA==0) across "
            "random k! survivor permutations, zero tombstone leakage into D_serve, and Ed25519 receipt signatures."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "branch": {
                    "type": "string",
                    "description": "Optional branch to verify (defaults to active HEAD branch).",
                },
                "permutations": {
                    "type": "integer",
                    "default": 10,
                    "minimum": 1,
                    "description": "Number of random k! survivor insertion permutations to test (default 10).",
                },
                "receipt_path": {
                    "type": "string",
                    "description": "Optional specific deletion receipt JSON file to verify offline.",
                },
            },
            "additionalProperties": False,
        },
    },
]

RESOURCES_SPEC: List[Dict[str, Any]] = [
    {
        "uri": "jit://rules/active",
        "name": "Active Standing Rules",
        "description": (
            "All active zero-cue standing rules on the current HEAD branch, sorted canonically by (priority, item_id)."
        ),
        "mimeType": "application/json",
    },
    {
        "uri": "jit://status",
        "name": "Repository Verification Status",
        "description": (
            "Current branch status, fact/rule/tombstone counts, canonical D_serve digest, and live verification summary."
        ),
        "mimeType": "application/json",
    },
]


class JitMcpServer:
    """Stateless-wrapper JSON-RPC 2.0 MCP server backed by a local `JitRepo`."""

    def __init__(self, repo: JitRepo) -> None:
        self.repo = repo

    def _error_response(self, req_id: Any, code: int, message: str, data: Any = None) -> Dict[str, Any]:
        err: Dict[str, Any] = {"code": int(code), "message": str(message)}
        if data is not None:
            err["data"] = data
        return {"jsonrpc": "2.0", "id": req_id, "error": err}

    def _ok_response(self, req_id: Any, result: Any) -> Dict[str, Any]:
        return {"jsonrpc": "2.0", "id": req_id, "result": result}

    def _tool_result(self, payload: Mapping[str, Any], *, is_error: bool = False) -> Dict[str, Any]:
        text = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True)
        return {
            "content": [{"type": "text", "text": text}],
            "structuredContent": dict(payload),
            "isError": bool(is_error),
        }

    @staticmethod
    def _opt_str(args: Mapping[str, Any], key: str, default: str = "") -> str:
        val = args.get(key)
        if val is None:
            return default
        if type(val) is not str:
            raise ValueError(f"Argument {key!r} must be a string.")
        return val

    @staticmethod
    def _opt_nullable_str(args: Mapping[str, Any], key: str) -> Optional[str]:
        val = args.get(key)
        if val is None:
            return None
        if type(val) is not str:
            raise ValueError(f"Argument {key!r} must be a string.")
        return val

    @staticmethod
    def _opt_str_list(args: Mapping[str, Any], key: str) -> Tuple[str, ...]:
        val = args.get(key)
        if val is None:
            return ()
        if not isinstance(val, (list, tuple)) or not all(type(x) is str for x in val):
            raise ValueError(f"Argument {key!r} must be a list of strings.")
        return tuple(val)

    @staticmethod
    def _opt_int(args: Mapping[str, Any], key: str, default: int) -> int:
        val = args.get(key)
        if val is None:
            return default
        if type(val) is not int:
            raise ValueError(f"Argument {key!r} must be an integer.")
        return val

    @staticmethod
    def _opt_bool(args: Mapping[str, Any], key: str, default: bool) -> bool:
        val = args.get(key)
        if val is None:
            return default
        if type(val) is not bool:
            raise ValueError(f"Argument {key!r} must be a boolean.")
        return val

    def _dispatch_tool(self, name: str, args: Mapping[str, Any]) -> Dict[str, Any]:
        if name == "jit_remember":
            text = args.get("text")
            if type(text) is not str:
                raise ValueError("Missing or invalid required argument 'text' (must be string).")
            res = self.repo.commit(
                text,
                item_id=self._opt_nullable_str(args, "item_id"),
                branch=self._opt_nullable_str(args, "branch"),
                parents=self._opt_str_list(args, "parents"),
                source=self._opt_str(args, "source", ""),
                is_rule=False,
            )
            return res.to_dict()

        if name == "jit_add_rule":
            text = args.get("text")
            if type(text) is not str:
                raise ValueError("Missing or invalid required argument 'text' (must be string).")
            priority = self._opt_int(args, "priority", 1)
            res = self.repo.commit(
                text,
                item_id=self._opt_nullable_str(args, "item_id"),
                branch=self._opt_nullable_str(args, "branch"),
                parents=self._opt_str_list(args, "parents"),
                source=self._opt_str(args, "source", ""),
                is_rule=True,
                priority=priority,
            )
            return res.to_dict()

        if name == "jit_query":
            q = args.get("query")
            if type(q) is not str:
                raise ValueError("Missing or invalid required argument 'query' (must be string).")
            top_k = self._opt_int(args, "top_k", 5)
            if top_k < 0:
                raise ValueError("Argument 'top_k' must be a non-negative integer.")
            include_rules = self._opt_bool(args, "include_rules", True)
            res = self.repo.query(
                q,
                branch=self._opt_nullable_str(args, "branch"),
                top_k=top_k,
                include_rules=include_rules,
            )
            return res.to_dict()

        if name == "jit_forget":
            item_id = args.get("item_id")
            if type(item_id) is not str:
                raise ValueError("Missing or invalid required argument 'item_id' (must be string).")
            cascade = self._opt_bool(args, "cascade", True)
            all_branches = self._opt_bool(args, "all_branches", False)
            res = self.repo.forget(
                item_id,
                branch=self._opt_nullable_str(args, "branch"),
                cascade=cascade,
                reason=self._opt_str(args, "reason", "user_forget"),
                receipt_path=self._opt_nullable_str(args, "receipt_path"),
                witness_url=self._opt_nullable_str(args, "witness_url"),
                all_branches=all_branches,
            )
            return res.to_dict()

        if name == "jit_branch":
            bname = self._opt_nullable_str(args, "name")
            if bname is None or not bname.strip():
                return self.repo.list_branches()
            return self.repo.branch_create(bname, from_branch=self._opt_nullable_str(args, "from_branch"))

        if name == "jit_checkout":
            bname = args.get("name")
            if type(bname) is not str:
                raise ValueError("Missing or invalid required argument 'name' (must be string).")
            return self.repo.checkout(bname)

        if name == "jit_status":
            return self.repo.status(branch=self._opt_nullable_str(args, "branch")).to_dict()

        if name == "jit_verify":
            perms = self._opt_int(args, "permutations", 10)
            if perms < 1:
                raise ValueError("Argument 'permutations' must be a positive integer.")
            res = self.repo.verify(
                branch=self._opt_nullable_str(args, "branch"),
                receipt_path=self._opt_nullable_str(args, "receipt_path"),
                permutations=perms,
            )
            return res.to_dict()

        raise KeyError(name)

    def handle_message(self, message: Any) -> Optional[Dict[str, Any]]:
        """Process one decoded JSON-RPC 2.0 message and return a response dict (or None for notifications)."""
        if not isinstance(message, Mapping):
            return self._error_response(None, -32600, "Invalid Request: JSON-RPC message must be an object.")

        has_id = "id" in message
        req_id = message.get("id")
        method = message.get("method")
        params = message.get("params")

        if type(method) is not str or not method:
            if not has_id:
                return None
            return self._error_response(req_id, -32600, "Invalid Request: missing method.")

        if params is None:
            params_map: Mapping[str, Any] = {}
        elif isinstance(params, Mapping):
            params_map = params
        else:
            if not has_id:
                return None
            return self._error_response(req_id, -32602, "Invalid params: must be an object.")

        # Notifications (no id) never elicit a JSON-RPC response
        if method == "notifications/initialized" or (method.startswith("notifications/") and not has_id):
            return None

        if method == "initialize":
            req_ver = params_map.get("protocolVersion")
            negotiated = (
                req_ver
                if type(req_ver) is str and req_ver in SUPPORTED_PROTOCOL_VERSIONS
                else DEFAULT_PROTOCOL_VERSION
            )
            return self._ok_response(
                req_id,
                {
                    "protocolVersion": negotiated,
                    "capabilities": {
                        "tools": {"listChanged": False},
                        "resources": {"subscribe": False, "listChanged": False},
                    },
                    "serverInfo": {
                        "name": SERVER_NAME,
                        "version": SERVER_VERSION,
                    },
                    "instructions": MCP_INSTRUCTIONS,
                },
            )

        if method == "ping":
            return self._ok_response(req_id, {})

        if method == "tools/list":
            return self._ok_response(req_id, {"tools": TOOLS_SPEC})

        if method == "tools/call":
            tool_name = params_map.get("name")
            tool_args = params_map.get("arguments", {})
            if type(tool_name) is not str or not tool_name:
                return self._error_response(req_id, -32602, "tools/call requires non-empty string 'name'.")
            if tool_args is None:
                tool_args = {}
            if not isinstance(tool_args, Mapping):
                return self._error_response(req_id, -32602, "tools/call 'arguments' must be an object.")
            known_names = {t["name"] for t in TOOLS_SPEC}
            if tool_name not in known_names:
                return self._error_response(req_id, -32601, f"Unknown tool: {tool_name!r}")
            try:
                out = self._dispatch_tool(tool_name, tool_args)
                return self._ok_response(req_id, self._tool_result(out, is_error=False))
            except JitError as exc:
                err_payload: Dict[str, Any] = {
                    "ok": False,
                    "error_code": exc.code,
                    "error": str(exc),
                }
                return self._ok_response(req_id, self._tool_result(err_payload, is_error=True))
            except Exception as exc:
                err_payload = {
                    "ok": False,
                    "error_code": "INVALID_ARGUMENTS",
                    "error": str(exc),
                }
                return self._ok_response(req_id, self._tool_result(err_payload, is_error=True))

        if method == "resources/list":
            return self._ok_response(req_id, {"resources": RESOURCES_SPEC})

        if method == "resources/read":
            uri = params_map.get("uri")
            if type(uri) is not str or not uri:
                return self._error_response(req_id, -32602, "resources/read requires non-empty string 'uri'.")
            if uri == "jit://rules/active":
                branch = self.repo.active_branch()
                rules = [r.to_dict() for r in self.repo.get_active_rules(branch=branch)]
                payload = {
                    "branch": branch,
                    "rule_count": len(rules),
                    "active_rules": rules,
                }
                return self._ok_response(
                    req_id,
                    {
                        "contents": [
                            {
                                "uri": uri,
                                "mimeType": "application/json",
                                "text": json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True),
                            }
                        ]
                    },
                )
            if uri == "jit://status":
                st = self.repo.status().to_dict()
                vr = self.repo.verify(permutations=3).to_dict()
                payload = {
                    "status": st,
                    "verification": vr,
                }
                return self._ok_response(
                    req_id,
                    {
                        "contents": [
                            {
                                "uri": uri,
                                "mimeType": "application/json",
                                "text": json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True),
                            }
                        ]
                    },
                )
            return self._error_response(req_id, -32002, f"Resource not found: {uri!r}")

        if not has_id:
            return None
        return self._error_response(req_id, -32601, f"Method not found: {method!r}")

    def _read_frame(self, inp: BinaryIO) -> Optional[Tuple[bytes, bool]]:
        """Read one JSON-RPC message from `inp`, returning `(raw_json_bytes, use_content_length)` or None on EOF."""
        while True:
            line = inp.readline()
            if not line:
                return None
            stripped = line.strip()
            if not stripped:
                continue
            low = stripped.lower()
            if low.startswith(b"content-length:"):
                content_len_str = stripped.split(b":", 1)[1].strip()
                try:
                    content_len = int(content_len_str)
                except ValueError as exc:
                    raise ValueError(f"Invalid Content-Length header: {stripped!r}") from exc
                if content_len < 0:
                    raise ValueError(f"Negative Content-Length header: {content_len}")
                # Drain remaining headers until blank separator line
                while True:
                    hdr = inp.readline()
                    if not hdr or hdr in (b"\r\n", b"\n"):
                        break
                body = inp.read(content_len)
                if len(body) < content_len:
                    return None
                return body, True
            return stripped, False

    def _write_frame(self, out: BinaryIO, response: Mapping[str, Any], *, use_content_length: bool) -> None:
        raw = json.dumps(response, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("utf-8")
        if use_content_length:
            header = f"Content-Length: {len(raw)}\r\n\r\n".encode("ascii")
            out.write(header)
            out.write(raw)
        else:
            out.write(raw + b"\n")
        out.flush()

    def serve_streams(self, inp: BinaryIO, out: BinaryIO) -> int:
        """Serve JSON-RPC 2.0 MCP requests from `inp` to `out` until EOF."""
        while True:
            try:
                frame = self._read_frame(inp)
            except Exception as exc:
                self._write_frame(
                    out,
                    self._error_response(None, -32700, f"Parse error: {exc}"),
                    use_content_length=False,
                )
                continue
            if frame is None:
                return 0
            raw_bytes, use_cl = frame
            try:
                msg = json.loads(raw_bytes.decode("utf-8"))
            except Exception as exc:
                self._write_frame(
                    out,
                    self._error_response(None, -32700, f"Parse error: {exc}"),
                    use_content_length=use_cl,
                )
                continue
            resp = self.handle_message(msg)
            if resp is not None:
                self._write_frame(out, resp, use_content_length=use_cl)


def run_mcp_stdio_server(repo_path: Optional[Union[str, Path]] = None) -> int:
    """Open (or auto-initialize) a `JitRepo` and serve MCP JSON-RPC 2.0 over stdio."""
    repo = JitRepo.open_or_init(repo_path)
    server = JitMcpServer(repo)
    return server.serve_streams(sys.stdin.buffer, sys.stdout.buffer)


__all__ = [
    "DEFAULT_PROTOCOL_VERSION",
    "JitMcpServer",
    "RESOURCES_SPEC",
    "SERVER_NAME",
    "SERVER_VERSION",
    "TOOLS_SPEC",
    "run_mcp_stdio_server",
]

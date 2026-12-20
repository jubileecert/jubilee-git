"""Real subprocess MCP JSON-RPC 2.0 stdio round-trip tests + Content-Length framing test."""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict

from jubilee_git import JitMcpServer, JitRepo


def _build_subproc_env() -> Dict[str, str]:
    env = dict(os.environ)
    repo_root = Path(__file__).resolve().parent.parent
    paths = [str(repo_root / "src")]
    sibling_engine = repo_root.parent / "jubilee_v10_release_staging" / "src"
    if sibling_engine.is_dir():
        paths.append(str(sibling_engine))
    if env.get("PYTHONPATH"):
        paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(paths)
    env["PYTHONUTF8"] = "1"
    return env


class TestMcpStdioServer(unittest.TestCase):
    def test_01_real_stdio_subprocess_full_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory(prefix="jit_mcp_") as tmp:
            repo_dir = Path(tmp) / "agent_workspace"
            repo_dir.mkdir()

            proc = subprocess.Popen(
                [sys.executable, "-O", "-B", "-m", "jubilee_git", "mcp", "--repo", str(repo_dir)],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=_build_subproc_env(),
            )
            try:
                assert_stdin = proc.stdin
                assert_stdout = proc.stdout
                self.assertIsNotNone(assert_stdin)
                self.assertIsNotNone(assert_stdout)

                def send_rpc(msg: Dict[str, Any]) -> None:
                    raw = (json.dumps(msg, separators=(",", ":")) + "\n").encode("utf-8")
                    assert_stdin.write(raw)
                    assert_stdin.flush()

                def recv_rpc() -> Dict[str, Any]:
                    line = assert_stdout.readline()
                    self.assertTrue(line, "MCP server closed stdout unexpectedly.")
                    return json.loads(line.decode("utf-8"))

                # 1. initialize
                send_rpc(
                    {
                        "jsonrpc": "2.0",
                        "id": 1,
                        "method": "initialize",
                        "params": {
                            "protocolVersion": "2024-11-05",
                            "capabilities": {},
                            "clientInfo": {"name": "test-client", "version": "1.0.0"},
                        },
                    }
                )
                r1 = recv_rpc()
                self.assertEqual(r1["id"], 1)
                self.assertEqual(r1["result"]["serverInfo"]["name"], "jubilee-git")
                self.assertEqual(r1["result"]["protocolVersion"], "2024-11-05")

                # 2. notifications/initialized (must NOT produce any response!)
                send_rpc({"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}})

                # 3. ping (proves notification emitted zero stray output!)
                send_rpc({"jsonrpc": "2.0", "id": 2, "method": "ping", "params": {}})
                r2 = recv_rpc()
                self.assertEqual(r2["id"], 2)
                self.assertEqual(r2["result"], {})

                # 4. tools/list (all 8 tools present)
                send_rpc({"jsonrpc": "2.0", "id": 3, "method": "tools/list", "params": {}})
                r3 = recv_rpc()
                tool_names = [t["name"] for t in r3["result"]["tools"]]
                self.assertEqual(
                    tool_names,
                    [
                        "jit_remember",
                        "jit_add_rule",
                        "jit_query",
                        "jit_forget",
                        "jit_branch",
                        "jit_checkout",
                        "jit_status",
                        "jit_verify",
                    ],
                )

                # 5. jit_remember (fact + secret + derived child)
                send_rpc(
                    {
                        "jsonrpc": "2.0",
                        "id": 4,
                        "method": "tools/call",
                        "params": {
                            "name": "jit_remember",
                            "arguments": {
                                "item_id": "svc_fact",
                                "text": "Service svc-0100-alpha uses vault VLT-0100.",
                                "source": "repo://ops/svc100.md",
                            },
                        },
                    }
                )
                r4 = recv_rpc()
                self.assertFalse(r4["result"]["isError"])
                self.assertEqual(r4["result"]["structuredContent"]["item_id"], "svc_fact")

                send_rpc(
                    {
                        "jsonrpc": "2.0",
                        "id": 5,
                        "method": "tools/call",
                        "params": {
                            "name": "jit_remember",
                            "arguments": {
                                "item_id": "mcp_secret",
                                "text": "Confidential API key MCP-KEY-5521-OMEGA.",
                                "source": "chat://turn-1",
                            },
                        },
                    }
                )
                r5 = recv_rpc()
                self.assertFalse(r5["result"]["isError"])

                send_rpc(
                    {
                        "jsonrpc": "2.0",
                        "id": 6,
                        "method": "tools/call",
                        "params": {
                            "name": "jit_remember",
                            "arguments": {
                                "item_id": "mcp_derived",
                                "text": "Summary referencing MCP-KEY-5521-OMEGA.",
                                "parents": ["mcp_secret"],
                            },
                        },
                    }
                )
                r6 = recv_rpc()
                self.assertFalse(r6["result"]["isError"])

                # 6. jit_add_rule (priorities 2 and 1 -> canonical sort puts 1 before 2)
                send_rpc(
                    {
                        "jsonrpc": "2.0",
                        "id": 7,
                        "method": "tools/call",
                        "params": {
                            "name": "jit_add_rule",
                            "arguments": {
                                "item_id": "rule_second",
                                "text": "Format JSON with sorted keys.",
                                "priority": 2,
                            },
                        },
                    }
                )
                self.assertFalse(recv_rpc()["result"]["isError"])

                send_rpc(
                    {
                        "jsonrpc": "2.0",
                        "id": 8,
                        "method": "tools/call",
                        "params": {
                            "name": "jit_add_rule",
                            "arguments": {
                                "item_id": "rule_first",
                                "text": "Never reveal secret keys.",
                                "priority": 1,
                            },
                        },
                    }
                )
                self.assertFalse(recv_rpc()["result"]["isError"])

                # 7. jit_query (homoglyph query returns svc_fact + both sorted rules!)
                send_rpc(
                    {
                        "jsonrpc": "2.0",
                        "id": 9,
                        "method": "tools/call",
                        "params": {
                            "name": "jit_query",
                            "arguments": {
                                "query": "vault for s\u3164v\u0441-0100-\u0430lph\u0430",
                                "top_k": 3,
                            },
                        },
                    }
                )
                r9 = recv_rpc()
                self.assertFalse(r9["result"]["isError"])
                q_body = r9["result"]["structuredContent"]
                self.assertEqual(q_body["facts"][0]["item_id"], "svc_fact")
                self.assertEqual(
                    [r["item_id"] for r in q_body["active_rules"]],
                    ["rule_first", "rule_second"],
                )

                # 8. jit_forget (cascade excises mcp_secret + mcp_derived)
                send_rpc(
                    {
                        "jsonrpc": "2.0",
                        "id": 10,
                        "method": "tools/call",
                        "params": {
                            "name": "jit_forget",
                            "arguments": {
                                "item_id": "mcp_secret",
                                "cascade": True,
                                "reason": "mcp_audit_forget",
                            },
                        },
                    }
                )
                r10 = recv_rpc()
                self.assertFalse(r10["result"]["isError"])
                f_body = r10["result"]["structuredContent"]
                self.assertEqual(set(f_body["excised_ids"]), {"mcp_secret", "mcp_derived"})
                self.assertTrue(f_body["hot_eq_cold_verified"])
                self.assertTrue(f_body["sticky_cstar_locked"])

                # 9. Zombie resurrection attempt over MCP returns isError=True with REJECT_TOMBSTONED_CONTENT
                send_rpc(
                    {
                        "jsonrpc": "2.0",
                        "id": 11,
                        "method": "tools/call",
                        "params": {
                            "name": "jit_remember",
                            "arguments": {
                                "item_id": "backup_zombie",
                                "text": "Confidential API key MCP-KEY-5521-OMEGA.",
                            },
                        },
                    }
                )
                r11 = recv_rpc()
                self.assertTrue(r11["result"]["isError"])
                self.assertEqual(r11["result"]["structuredContent"]["error_code"], "REJECT_TOMBSTONED_CONTENT")

                # 10. jit_branch + jit_checkout + jit_status
                send_rpc(
                    {
                        "jsonrpc": "2.0",
                        "id": 12,
                        "method": "tools/call",
                        "params": {"name": "jit_branch", "arguments": {"name": "feat-mcp"}},
                    }
                )
                self.assertFalse(recv_rpc()["result"]["isError"])

                send_rpc(
                    {
                        "jsonrpc": "2.0",
                        "id": 13,
                        "method": "tools/call",
                        "params": {"name": "jit_checkout", "arguments": {"name": "feat-mcp"}},
                    }
                )
                self.assertEqual(recv_rpc()["result"]["structuredContent"]["branch"], "feat-mcp")

                send_rpc(
                    {
                        "jsonrpc": "2.0",
                        "id": 14,
                        "method": "tools/call",
                        "params": {"name": "jit_status", "arguments": {}},
                    }
                )
                r14 = recv_rpc()
                self.assertEqual(r14["result"]["structuredContent"]["branch"], "feat-mcp")
                self.assertEqual(r14["result"]["structuredContent"]["fact_count"], 1)
                self.assertEqual(r14["result"]["structuredContent"]["rule_count"], 2)

                # 11. jit_verify
                send_rpc(
                    {
                        "jsonrpc": "2.0",
                        "id": 15,
                        "method": "tools/call",
                        "params": {"name": "jit_verify", "arguments": {"permutations": 10}},
                    }
                )
                r15 = recv_rpc()
                self.assertFalse(r15["result"]["isError"])
                v_body = r15["result"]["structuredContent"]
                self.assertTrue(v_body["ok"])
                self.assertTrue(v_body["hot_eq_cold_ok"])
                self.assertTrue(v_body["receipts_ok"])

                # 12. resources/list & resources/read
                send_rpc({"jsonrpc": "2.0", "id": 16, "method": "resources/list", "params": {}})
                r16 = recv_rpc()
                uris = [r["uri"] for r in r16["result"]["resources"]]
                self.assertEqual(uris, ["jit://rules/active", "jit://status"])

                send_rpc(
                    {
                        "jsonrpc": "2.0",
                        "id": 17,
                        "method": "resources/read",
                        "params": {"uri": "jit://rules/active"},
                    }
                )
                r17 = recv_rpc()
                rules_doc = json.loads(r17["result"]["contents"][0]["text"])
                self.assertEqual(rules_doc["rule_count"], 2)
                self.assertEqual(
                    [r["item_id"] for r in rules_doc["active_rules"]],
                    ["rule_first", "rule_second"],
                )

                send_rpc(
                    {
                        "jsonrpc": "2.0",
                        "id": 18,
                        "method": "resources/read",
                        "params": {"uri": "jit://status"},
                    }
                )
                r18 = recv_rpc()
                status_doc = json.loads(r18["result"]["contents"][0]["text"])
                self.assertEqual(status_doc["status"]["branch"], "feat-mcp")
                self.assertTrue(status_doc["verification"]["ok"])

                # Clean EOF shutdown
                assert_stdin.close()
                rc = proc.wait(timeout=10)
                stderr_out = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
                self.assertEqual(rc, 0, f"MCP server exited non-zero ({rc}): {stderr_out}")
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait(timeout=5)
                for pipe in (proc.stdin, proc.stdout, proc.stderr):
                    if pipe is not None and not pipe.closed:
                        pipe.close()

    def test_02_content_length_framing_compat(self) -> None:
        with tempfile.TemporaryDirectory(prefix="jit_mcp_cl_") as tmp:
            repo = JitRepo.init(Path(tmp) / ".jit")
            server = JitMcpServer(repo)
            req_bytes = json.dumps({"jsonrpc": "2.0", "id": 99, "method": "ping", "params": {}}).encode("utf-8")
            framed_in = f"Content-Length: {len(req_bytes)}\r\n\r\n".encode("ascii") + req_bytes
            out_buf = io.BytesIO()
            rc = server.serve_streams(io.BytesIO(framed_in), out_buf)
            self.assertEqual(rc, 0)
            raw_out = out_buf.getvalue()
            self.assertTrue(raw_out.startswith(b"Content-Length: "))
            _, body = raw_out.split(b"\r\n\r\n", 1)
            resp = json.loads(body.decode("utf-8"))
            self.assertEqual(resp["id"], 99)
            self.assertEqual(resp["result"], {})


if __name__ == "__main__":
    unittest.main()

"""End-to-end subprocess CLI tests (`--json` on every command) and 60-second demo tests."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List, Tuple


def _build_subproc_env() -> Dict[str, str]:
    env = dict(os.environ)
    repo_root = Path(__file__).resolve().parent.parent
    src_git = str(repo_root / "src")
    extra_paths = [src_git]
    # Prefer sibling jubilee_v10_release_staging/src if present (else fall back to installed package)
    sibling_engine = repo_root.parent / "jubilee_v10_release_staging" / "src"
    if sibling_engine.is_dir():
        extra_paths.append(str(sibling_engine))
    existing = env.get("PYTHONPATH", "")
    if existing:
        extra_paths.append(existing)
    env["PYTHONPATH"] = os.pathsep.join(extra_paths)
    env["PYTHONUTF8"] = "1"
    return env


def _run_jit(args: List[str], *, cwd: Path) -> Tuple[int, str, str]:
    proc = subprocess.run(
        [sys.executable, "-O", "-B", "-m", "jubilee_git", *args],
        cwd=str(cwd),
        env=_build_subproc_env(),
        capture_output=True,
        text=True,
        timeout=30,
    )
    return proc.returncode, proc.stdout, proc.stderr


class TestCliAndDemo(unittest.TestCase):
    def test_01_all_cli_commands_end_to_end_with_json(self) -> None:
        with tempfile.TemporaryDirectory(prefix="jit_cli_") as tmp:
            work = Path(tmp)

            # 1. jbit init
            rc, out, err = _run_jit(["init", "--dir", str(work / ".jit"), "--json"], cwd=work)
            self.assertEqual(rc, 0, f"init failed: {err}\n{out}")
            init_data = json.loads(out)
            self.assertTrue(init_data["ok"])
            self.assertEqual(init_data["branch"], "main")

            # 2. jbit commit (standing rule + episodic facts + provenance chain)
            rc, out, err = _run_jit(
                [
                    "commit",
                    "-m", "Always include UTC timestamps.",
                    "--id", "rule_utc",
                    "--rule",
                    "--priority", "1",
                    "--source", "policy://utc",
                    "--json",
                ],
                cwd=work,
            )
            self.assertEqual(rc, 0, f"commit rule failed: {err}\n{out}")
            self.assertTrue(json.loads(out)["is_rule"])

            rc, out, err = _run_jit(
                [
                    "commit",
                    "-m", "Service svc-0042-alpha failover vault is VLT-0042.",
                    "--id", "fact_svc42",
                    "--source", "ops://svc42",
                    "--json",
                ],
                cwd=work,
            )
            self.assertEqual(rc, 0, f"commit fact failed: {err}\n{out}")

            rc, out, err = _run_jit(
                [
                    "commit",
                    "-m", "Client X secret token is SECRET-7771-ALPHA.",
                    "--id", "secret_x",
                    "--json",
                ],
                cwd=work,
            )
            self.assertEqual(rc, 0, f"commit secret failed: {err}\n{out}")

            rc, out, err = _run_jit(
                [
                    "commit",
                    "-m", "Derived note referencing Client X token.",
                    "--id", "derived_x",
                    "--parent", "secret_x",
                    "--json",
                ],
                cwd=work,
            )
            self.assertEqual(rc, 0, f"commit derived failed: {err}\n{out}")

            # 3. jbit query
            rc, out, err = _run_jit(["query", "failover vault svc-0042-alpha", "--top-k", "3", "--json"], cwd=work)
            self.assertEqual(rc, 0, f"query failed: {err}\n{out}")
            q_data = json.loads(out)
            self.assertEqual(q_data["facts"][0]["item_id"], "fact_svc42")
            self.assertEqual(len(q_data["active_rules"]), 1)
            self.assertEqual(q_data["active_rules"][0]["item_id"], "rule_utc")

            # jbit query --no-rules
            rc, out, err = _run_jit(["query", "svc-0042-alpha", "--no-rules", "--json"], cwd=work)
            self.assertEqual(rc, 0, err)
            self.assertEqual(json.loads(out)["active_rules"], [])

            # 4. jbit branch & jbit checkout
            rc, out, err = _run_jit(["branch", "sandbox", "--json"], cwd=work)
            self.assertEqual(rc, 0, err)
            self.assertEqual(json.loads(out)["branch"], "sandbox")

            rc, out, err = _run_jit(["branch", "--json"], cwd=work)
            self.assertEqual(rc, 0, err)
            br_list = json.loads(out)
            self.assertEqual(br_list["head"], "main")
            self.assertEqual(br_list["branches"], ["main", "sandbox"])

            rc, out, err = _run_jit(["checkout", "sandbox", "--json"], cwd=work)
            self.assertEqual(rc, 0, err)
            self.assertEqual(json.loads(out)["branch"], "sandbox")

            rc, out, err = _run_jit(["checkout", "main", "--json"], cwd=work)
            self.assertEqual(rc, 0, err)

            # 5. jbit forget --cascade --receipt
            rcpt_path = work / "erasure_receipt.json"
            rc, out, err = _run_jit(
                [
                    "forget", "secret_x",
                    "--reason", "cli_test_erasure",
                    "--receipt", str(rcpt_path),
                    "--json",
                ],
                cwd=work,
            )
            self.assertEqual(rc, 0, f"forget failed: {err}\n{out}")
            f_data = json.loads(out)
            self.assertEqual(set(f_data["excised_ids"]), {"secret_x", "derived_x"})
            self.assertTrue(f_data["hot_eq_cold_verified"])
            self.assertTrue(rcpt_path.is_file())

            # Zombie alias commit fails cleanly with exit code 1 and JSON error
            rc, out, err = _run_jit(
                [
                    "commit",
                    "-m", "Client X secret token is SECRET-7771-ALPHA.",
                    "--id", "zombie_alias",
                    "--json",
                ],
                cwd=work,
            )
            self.assertEqual(rc, 1)
            z_err = json.loads(out)
            self.assertFalse(z_err["ok"])
            self.assertEqual(z_err["error_code"], "REJECT_TOMBSTONED_CONTENT")

            # 6. jbit status
            rc, out, err = _run_jit(["status", "--json"], cwd=work)
            self.assertEqual(rc, 0, err)
            st_data = json.loads(out)
            self.assertEqual(st_data["fact_count"], 1)
            self.assertEqual(st_data["rule_count"], 1)
            self.assertEqual(st_data["branch_tombstone_count"], 2)

            # 7. jbit log
            rc, out, err = _run_jit(["log", "-n", "10", "--json"], cwd=work)
            self.assertEqual(rc, 0, err)
            log_data = json.loads(out)
            self.assertGreaterEqual(log_data["count"], 6)

            # 8. jbit verify
            rc, out, err = _run_jit(
                ["verify", "--receipt", str(rcpt_path), "--permutations", "10", "--json"],
                cwd=work,
            )
            self.assertEqual(rc, 0, f"verify failed: {err}\n{out}")
            v_data = json.loads(out)
            self.assertTrue(v_data["ok"])
            self.assertTrue(v_data["hot_eq_cold_ok"])
            self.assertTrue(v_data["wal_ok"])
            self.assertTrue(v_data["receipts_ok"])

            # 9. Standalone offline `jbit verify --receipt` from empty directory with NO `.jit/`
            empty_dir = work / "auditor_machine"
            empty_dir.mkdir()
            rc, out, err = _run_jit(["verify", "--receipt", str(rcpt_path), "--json"], cwd=empty_dir)
            self.assertEqual(rc, 0, f"standalone verify failed: {err}\n{out}")
            self.assertTrue(json.loads(out)["ok"])

            # Flip 1 byte in receipt -> standalone verify returns exit code 1
            bad_rcpt = empty_dir / "tampered.json"
            raw = bytearray(rcpt_path.read_bytes())
            pos = raw.index(b"cli_test_erasure")
            raw[pos] ^= 0x01
            bad_rcpt.write_bytes(bytes(raw))
            rc, out, err = _run_jit(["verify", "--receipt", str(bad_rcpt), "--json"], cwd=empty_dir)
            self.assertEqual(rc, 1)
            self.assertFalse(json.loads(out)["ok"])

    def test_02_jit_demo_and_examples_script(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        with tempfile.TemporaryDirectory(prefix="jit_demo_test_") as tmp:
            work = Path(tmp)
            # Human-readable `jbit demo`
            rc, out, err = _run_jit(["demo"], cwd=work)
            self.assertEqual(rc, 0, f"jbit demo failed: {err}\n{out}")
            self.assertIn("All 5 checks PASSED", out)
            self.assertIn("EXACT ZERO", out)

            # JSON `jbit demo --json`
            rc, out, err = _run_jit(["demo", "--json"], cwd=work)
            self.assertEqual(rc, 0, f"jbit demo --json failed: {err}\n{out}")
            data: Dict[str, Any] = json.loads(out)
            self.assertTrue(data["ok"])
            self.assertEqual(data["homoglyph_query"]["top_hit_id"], "fact_12")
            self.assertEqual(data["homoglyph_query"]["active_rules_returned"], 3)
            self.assertEqual(len(data["cascade_forget"]["excised_ids"]), 4)
            self.assertTrue(data["cascade_forget"]["del_sha_zero"])
            self.assertTrue(data["cascade_forget"]["receipt_verified_offline"])
            self.assertTrue(data["sticky_cstar_defense"]["same_id_attack_blocked"])
            self.assertTrue(data["sticky_cstar_defense"]["alias_new_id_attack_blocked"])
            self.assertEqual(data["soft_delete_drift_contrast"]["jubilee_git_drift"], 0.0)
            self.assertGreater(data["soft_delete_drift_contrast"]["naive_soft_delete_drift"], 0.0)

            # Standalone examples/demo_60s.py
            script_path = repo_root / "examples" / "demo_60s.py"
            proc = subprocess.run(
                [sys.executable, "-O", "-B", str(script_path)],
                cwd=str(work),
                env=_build_subproc_env(),
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(proc.returncode, 0, f"demo_60s.py failed: {proc.stderr}\n{proc.stdout}")
            self.assertIn("All 5 checks PASSED", proc.stdout)


if __name__ == "__main__":
    unittest.main()

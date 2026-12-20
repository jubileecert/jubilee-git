"""Comprehensive v0.3.2 pre-launch hardening regression tests (P9 red-team fixes).

Covers:
  1. `--cascade` and `--no-cascade` CLI flags on `forget` and `forget-batch` (including mutual exclusion).
  2. `jbit init` honoring `$JBIT_DIR`, `$JBIT_REPO`, `$JIT_DIR`, `$JIT_REPO`, and `./.jit` fallback.
  3. Receipt forgery rejection: wrong Ed25519 key, spoofed `repo_id != derive_repo_id(pub32)`,
     cross-branch receipt rejection, and non-skipping of archived `.jit/audit/receipts/`.
  4. Honest Ed25519 attestation under `verify_cold=False` (`hot_eq_cold_verified=False`,
     `del_sha_zero=False` in signed receipt + `ForgetResult`, fail-closed on strict verification).
  5. `Hot == Cold` `embedding_dim` history leak elimination (insert 64-d dense fact -> forget ->
     byte-identical `branches/main.json` and bit-identical `serve_digest` vs fresh cold repo!).
  6. Pre-mutation `--witness-url` validation (zero partial mutation on bad URLs) + `User-Agent` version.
  7. Cross-process `.jit/audit/.lock` safety + torn trailing WAL partial JSON line resilience
     (`log`/`status` tolerate safely; `verify` fails closed cleanly).
  8. `--all-branches` sibling-branch isolation (never bricks unrelated sibling IDs; excises
     homoglyph/exact alias plaintext copies across sibling branches cleanly).
  9. Batch cascade O(N + E) hoisted DAG adjacency build (built once per `forget_batch`).
  10. MCP JSON `null` (`None`) handling (never coerces `source`/`reason` into `"None"`).
"""

from __future__ import annotations

import ast
import concurrent.futures
import copy
import http.server
import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from unittest import mock

import numpy as np

import jubilee_git
from jubilee_git import (
    ANCHOR_V4_SCHEMA,
    DEFAULT_EMBEDDING_DIM,
    JitMcpServer,
    JitRepo,
    JitStickyBlockedError,
    JitWitnessError,
    verify_deletion_receipt,
    verify_receipt_offline,
)
from jubilee_git import crypto as jit_crypto
from jubilee_git import mcp_server as jit_mcp


def _subproc_env(extra: Optional[Dict[str, str]] = None, remove_keys: Tuple[str, ...] = ()) -> Dict[str, str]:
    env = dict(os.environ)
    for k in remove_keys:
        env.pop(k, None)
    repo_root = Path(__file__).resolve().parent.parent
    paths = [str(repo_root / "src")]
    sibling_engine = repo_root.parent / "jubilee_v10_release_staging" / "src"
    if sibling_engine.is_dir():
        paths.append(str(sibling_engine))
    if env.get("PYTHONPATH"):
        paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(paths)
    env["PYTHONUTF8"] = "1"
    if extra:
        env.update(extra)
    return env


def _run_cli(
    args: List[str],
    *,
    cwd: Path,
    extra_env: Optional[Dict[str, str]] = None,
    remove_env: Tuple[str, ...] = (),
) -> Tuple[int, str, str]:
    proc = subprocess.run(
        [sys.executable, "-O", "-B", "-m", "jubilee_git", *args],
        cwd=str(cwd),
        env=_subproc_env(extra_env, remove_env),
        capture_output=True,
        text=True,
        timeout=30,
    )
    return proc.returncode, proc.stdout, proc.stderr


class TestV032Hardening(unittest.TestCase):
    def test_01_cli_cascade_flag_on_forget_and_forget_batch(self) -> None:
        with tempfile.TemporaryDirectory(prefix="jit_v032_cascade_") as tmp:
            work = Path(tmp)
            rc, out, err = _run_cli(["init", "--dir", str(work / ".jit"), "--json"], cwd=work)
            self.assertEqual(rc, 0, f"init failed: {err}\n{out}")

            # Commit secret + derived child for `forget --cascade`
            for args in (
                ["commit", "-m", "Keep safe fact K-101.", "--id", "keep_1", "--json"],
                ["commit", "-m", "Secret Client X token ORION-9941.", "--id", "secret_client_x", "--json"],
                ["commit", "-m", "Derived note X.", "--id", "derived_x", "--parent", "secret_client_x", "--json"],
                ["commit", "-m", "Batch root A.", "--id", "b_root_a", "--json"],
                ["commit", "-m", "Batch child A.", "--id", "b_child_a", "--parent", "b_root_a", "--json"],
                ["commit", "-m", "Batch root B.", "--id", "b_root_b", "--json"],
                ["commit", "-m", "No-cascade parent.", "--id", "nc_p", "--json"],
                ["commit", "-m", "No-cascade child.", "--id", "nc_c", "--parent", "nc_p", "--json"],
            ):
                rc, out, err = _run_cli(args, cwd=work)
                self.assertEqual(rc, 0, f"commit failed ({args}): {err}\n{out}")

            # 1) README command: `jbit forget secret_client_x --cascade` succeeds with rc=0
            rc, out, err = _run_cli(["forget", "secret_client_x", "--cascade", "--json"], cwd=work)
            self.assertEqual(rc, 0, f"forget --cascade failed: {err}\n{out}")
            f_data = json.loads(out)
            self.assertEqual(set(f_data["excised_ids"]), {"secret_client_x", "derived_x"})
            self.assertTrue(f_data["receipt"]["cascade"])

            # 2) `jbit forget-batch ... --cascade` succeeds with rc=0
            rc, out, err = _run_cli(
                ["forget-batch", "b_root_a", "b_root_b", "--cascade", "--json"],
                cwd=work,
            )
            self.assertEqual(rc, 0, f"forget-batch --cascade failed: {err}\n{out}")
            fb_data = json.loads(out)
            self.assertEqual(set(fb_data["excised_ids"]), {"b_root_a", "b_child_a", "b_root_b"})
            self.assertEqual(fb_data["cascade_descendants"], ["b_child_a"])

            # 3) `jbit forget ... --no-cascade` still preserves child
            rc, out, err = _run_cli(["forget", "nc_p", "--no-cascade", "--json"], cwd=work)
            self.assertEqual(rc, 0, f"forget --no-cascade failed: {err}\n{out}")
            nc_data = json.loads(out)
            self.assertEqual(nc_data["excised_ids"], ["nc_p"])
            self.assertFalse(nc_data["receipt"]["cascade"])

            # 4) Mutually exclusive: `--cascade --no-cascade` rejected by argparse (rc=2)
            rc, _out, err = _run_cli(["forget", "keep_1", "--cascade", "--no-cascade"], cwd=work)
            self.assertEqual(rc, 2)
            self.assertIn("not allowed with argument", err)

            rc, _out, err = _run_cli(["forget-batch", "keep_1", "--cascade", "--no-cascade"], cwd=work)
            self.assertEqual(rc, 2)
            self.assertIn("not allowed with argument", err)

    def test_02_cli_init_respects_jbit_dir_and_jit_dir_env_vars(self) -> None:
        env_vars_to_clear = ("JBIT_DIR", "JBIT_REPO", "JIT_DIR", "JIT_REPO")
        with tempfile.TemporaryDirectory(prefix="jit_v032_init_env_") as tmp:
            work = Path(tmp)

            # 1) $JBIT_DIR honored by `jbit init` (and does NOT create ./work/.jit)
            target_jbit = work / "custom_jbit_store"
            rc, out, err = _run_cli(
                ["init", "--json"],
                cwd=work,
                extra_env={"JBIT_DIR": str(target_jbit)},
                remove_env=env_vars_to_clear,
            )
            self.assertEqual(rc, 0, f"init with JBIT_DIR failed: {err}\n{out}")
            self.assertEqual(Path(json.loads(out)["repo_path"]).resolve(), target_jbit.resolve())
            self.assertTrue((target_jbit / "audit" / "wal.jsonl").is_file())
            self.assertFalse((work / ".jit").exists())

            # 2) $JIT_DIR honored when $JBIT_DIR/$JBIT_REPO are unset
            target_jit = work / "legacy_jit_store"
            rc, out, err = _run_cli(
                ["init", "--json"],
                cwd=work,
                extra_env={"JIT_DIR": str(target_jit)},
                remove_env=env_vars_to_clear,
            )
            self.assertEqual(rc, 0, f"init with JIT_DIR failed: {err}\n{out}")
            self.assertEqual(Path(json.loads(out)["repo_path"]).resolve(), target_jit.resolve())
            self.assertTrue((target_jit / "serve" / "HEAD").is_file())
            self.assertFalse((work / ".jit").exists())

            # 3) Fallback to ./.jit when all env vars are unset
            rc, out, err = _run_cli(
                ["init", "--json"],
                cwd=work,
                remove_env=env_vars_to_clear,
            )
            self.assertEqual(rc, 0, f"init fallback failed: {err}\n{out}")
            self.assertEqual(Path(json.loads(out)["repo_path"]).resolve(), (work / ".jit").resolve())
            self.assertTrue((work / ".jit" / "serve" / "HEAD").is_file())

    def test_03_receipt_forgery_repo_id_spoofing_cross_branch_and_archived_audit(self) -> None:
        with tempfile.TemporaryDirectory(prefix="jit_v032_forgery_") as tmp:
            tmp_path = Path(tmp)
            victim = JitRepo.init(tmp_path / "victim" / ".jit")
            attacker = JitRepo.init(tmp_path / "attacker" / ".jit")

            victim.commit("Victim keep fact V-1001.", item_id="v_keep")
            victim.commit("Victim secret V-9999.", item_id="v_secret")
            v_rcpt_path = tmp_path / "victim_rcpt.json"
            v_fres = victim.forget("v_secret", reason="victim_erasure", receipt_path=v_rcpt_path)

            attacker.commit("Attacker secret A-1111.", item_id="a_secret")
            a_rcpt_path = tmp_path / "attacker_rcpt.json"
            a_fres = attacker.forget("a_secret", reason="attacker_erasure", receipt_path=a_rcpt_path)

            # 1) Attacker's valid receipt from a DIFFERENT Ed25519 key MUST be rejected by victim.verify(receipt_path=...)
            v_bad_key = victim.verify(receipt_path=a_rcpt_path, permutations=3)
            self.assertFalse(v_bad_key.ok)
            self.assertFalse(v_bad_key.receipts_ok)
            self.assertTrue(any("issuer_public_key" in e for e in v_bad_key.errors))

            # 2) Spoofed repo_id: attacker signs a receipt with attacker's OWN real Ed25519 key
            #    while claiming victim's repo_id! MUST FAIL CLOSED even in standalone offline mode!
            a_seed, a_pub = jit_crypto.load_ed25519_keypair(attacker.paths.keys_dir)
            spoofed = jit_crypto.sign_deletion_receipt(
                a_seed,
                a_pub,
                receipt_id="rcpt_spoofed_repo_id",
                repo_id=victim.repo_id,  # SPOOFED victim repo_id under attacker key!
                branch="main",
                root_item_id="v_secret",
                excised_ids=["v_secret"],
                cascade=True,
                cascade_descendants=[],
                excised_content_sha256=list(v_fres.receipt["excised_content_sha256"]),
                reason="spoofed",
                issued_at_utc=jit_crypto.utc_now_iso(),
                pre_serve_digest=v_fres.pre_serve_digest,
                post_serve_digest=v_fres.post_serve_digest,
                pre_memory_digest=v_fres.pre_memory_digest,
                post_memory_digest=v_fres.post_memory_digest,
                surviving_fact_count=1,
                surviving_rule_count=0,
                hot_eq_cold_verified=True,
                del_sha_zero=True,
                sticky_cstar_locked=True,
                wal_seq=1,
                wal_tip_hash="a" * 64,
                splice_merkle_proof=None,
            )
            ok_spoof, errs_spoof = verify_deletion_receipt(spoofed)
            self.assertFalse(ok_spoof, "Spoofed repo_id under attacker key unexpectedly PASSED standalone verify!")
            self.assertTrue(any("repo_id" in e for e in errs_spoof))

            spoofed_path = tmp_path / "spoofed_repo_id.json"
            spoofed_path.write_text(json.dumps(spoofed), encoding="utf-8")
            off_spoof = verify_receipt_offline(spoofed_path)
            self.assertFalse(off_spoof["ok"])
            self.assertTrue(any("repo_id" in e for e in off_spoof["errors"]))

            v_spoof = victim.verify(receipt_path=spoofed_path, permutations=3)
            self.assertFalse(v_spoof.ok)
            self.assertFalse(v_spoof.receipts_ok)

            # 3) Cross-branch receipt passed to `victim.verify(branch="main", receipt_path=feat_rcpt)` MUST fail
            #    unless `allow_cross_branch_receipt=True` is passed explicitly!
            victim.branch_create("feat")
            victim.commit("Feature secret F-2222.", item_id="f_secret", branch="feat")
            feat_rcpt_path = tmp_path / "feat_rcpt.json"
            victim.forget("f_secret", branch="feat", reason="feat_erasure", receipt_path=feat_rcpt_path)

            v_cross_denied = victim.verify(branch="main", receipt_path=feat_rcpt_path, permutations=3)
            self.assertFalse(v_cross_denied.ok)
            self.assertFalse(v_cross_denied.receipts_ok)
            self.assertTrue(any("branch" in e for e in v_cross_denied.errors))

            v_cross_allowed = victim.verify(
                branch="main",
                receipt_path=feat_rcpt_path,
                permutations=3,
                allow_cross_branch_receipt=True,
            )
            self.assertTrue(v_cross_allowed.ok, f"Explicit cross-branch verify failed: {v_cross_allowed.errors}")

            # 4) Passing a valid exported `receipt_path` MUST NOT skip checking archived receipts!
            archived_file = Path(v_fres.receipt_file)
            orig_bytes = archived_file.read_bytes()
            tampered_bytes = bytearray(orig_bytes)
            idx = tampered_bytes.index(b"victim_erasure")
            tampered_bytes[idx] ^= 0x01
            archived_file.write_bytes(bytes(tampered_bytes))

            v_tampered_archive = victim.verify(branch="main", receipt_path=v_rcpt_path, permutations=3)
            self.assertFalse(v_tampered_archive.ok, "Tampered archived receipt was skipped when receipt_path was set!")
            self.assertFalse(v_tampered_archive.receipts_ok)
            self.assertGreaterEqual(v_tampered_archive.receipts_checked, 2)

            # Restore archived receipt and confirm clean pass
            archived_file.write_bytes(orig_bytes)
            self.assertTrue(victim.verify(branch="main", receipt_path=v_rcpt_path, permutations=3).ok)
            self.assertEqual(a_fres.receipt["repo_id"], attacker.repo_id)

    def test_04_verify_cold_false_signs_honest_unverified_flags(self) -> None:
        with tempfile.TemporaryDirectory(prefix="jit_v032_unverified_") as tmp:
            tmp_path = Path(tmp)
            repo = JitRepo.init(tmp_path / ".jit")
            for i in range(6):
                repo.commit(f"Record {i} ID-{i:03d}.", item_id=f"r_{i}")

            # 1) forget(..., verify_cold=False)
            f1 = repo.forget("r_0", reason="fast_unverified_single", verify_cold=False)
            self.assertFalse(f1.hot_eq_cold_verified)
            self.assertFalse(f1.receipt["hot_eq_cold_verified"])
            self.assertFalse(f1.receipt["del_sha_zero"])
            self.assertTrue(f1.receipt["sticky_cstar_locked"])

            # Strict compliance verifier rejects unverified receipt fail-closed
            ok_strict, errs_strict = verify_deletion_receipt(
                f1.receipt, expected_public_key=repo.issuer_public_key_hex
            )
            self.assertFalse(ok_strict)
            self.assertTrue(any("hot_eq_cold_verified" in e for e in errs_strict))
            self.assertTrue(any("del_sha_zero" in e for e in errs_strict))

            # Signature-only verification (`require_hot_eq_cold=False`) confirms authentic Ed25519 + SPLICE signature
            ok_sig, errs_sig = verify_deletion_receipt(
                f1.receipt,
                expected_public_key=repo.issuer_public_key_hex,
                require_hot_eq_cold=False,
            )
            self.assertTrue(ok_sig, f"Unverified receipt signature check failed: {errs_sig}")

            # 2) forget_batch(..., verify_cold=False)
            f2 = repo.forget_batch(["r_1", "r_2"], reason="fast_unverified_batch", verify_cold=False)
            self.assertFalse(f2.hot_eq_cold_verified)
            self.assertFalse(f2.receipt["hot_eq_cold_verified"])
            self.assertFalse(f2.receipt["del_sha_zero"])
            self.assertTrue(f2.receipt["sticky_cstar_locked"])

            ok_b_strict, _ = verify_deletion_receipt(f2.receipt, expected_public_key=repo.issuer_public_key_hex)
            self.assertFalse(ok_b_strict)
            ok_b_sig, errs_b_sig = verify_deletion_receipt(
                f2.receipt,
                expected_public_key=repo.issuer_public_key_hex,
                require_hot_eq_cold=False,
            )
            self.assertTrue(ok_b_sig, f"Unverified batch receipt signature check failed: {errs_b_sig}")

    def test_05_embedding_dim_history_leak_eliminated_hot_eq_cold_byte_identical(self) -> None:
        rng = np.random.default_rng(20261220)
        with tempfile.TemporaryDirectory(prefix="jit_v032_dim_") as tmp:
            tmp_path = Path(tmp)
            hot_dir = tmp_path / "hot" / ".jit"
            cold_dir = tmp_path / "cold" / ".jit"

            hot_repo = JitRepo.init(hot_dir)
            cold_repo = JitRepo.init(cold_dir)

            # Both repos receive the surviving BM25-only fact and standing rule
            hot_repo.commit("Always include UTC timestamps.", item_id="rule_utc", is_rule=True, priority=1)
            cold_repo.commit("Always include UTC timestamps.", item_id="rule_utc", is_rule=True, priority=1)
            hot_repo.commit("Surviving fact svc-0042-alpha.", item_id="keep_bm25", source="ops://svc42")
            cold_repo.commit("Surviving fact svc-0042-alpha.", item_id="keep_bm25", source="ops://svc42")

            # Hot repo ALSO inserts a 64-d dense fact and then forgets it!
            vec64 = rng.normal(size=64)
            hot_repo.commit("Transient 64-d secret SEC-6400.", item_id="dense_64", embedding=vec64)
            self.assertEqual(hot_repo.status().dense_fact_count, 1)
            hot_repo.forget("dense_64", reason="forget_dense_64")

            # branches/main.json MUST be EXACT BYTE-IDENTICAL to fresh cold repo!
            hot_branch_bytes = (hot_dir / "serve" / "branches" / "main.json").read_bytes()
            cold_branch_bytes = (cold_dir / "serve" / "branches" / "main.json").read_bytes()
            self.assertEqual(hot_branch_bytes, cold_branch_bytes)

            hot_branch_doc = json.loads(hot_branch_bytes.decode("utf-8"))
            self.assertEqual(hot_branch_doc["embedding_dim"], DEFAULT_EMBEDDING_DIM)

            # serve_digest and memory_digest MUST be BIT-IDENTICAL to fresh cold repo!
            self.assertEqual(hot_repo.status().serve_digest, cold_repo.status().serve_digest)
            self.assertEqual(hot_repo.status().memory_digest, cold_repo.status().memory_digest)
            self.assertTrue(hot_repo.verify(permutations=5).ok)

            # Same check via `forget_batch` with two 96-d dense vectors!
            hot_repo.commit("Batch dense 1.", item_id="d96_1", embedding=rng.normal(size=96))
            hot_repo.commit("Batch dense 2.", item_id="d96_2", embedding=rng.normal(size=96))
            hot_repo.forget_batch(["d96_1", "d96_2"], reason="forget_batch_dense_96")
            self.assertEqual((hot_dir / "serve" / "branches" / "main.json").read_bytes(), cold_branch_bytes)
            self.assertEqual(hot_repo.status().serve_digest, cold_repo.status().serve_digest)
            self.assertTrue(hot_repo.verify(permutations=5).ok)

            # And if a tampered/legacy D_serve file leaks embedding_dim=64 with 0 dense facts, verify() MUST fail!
            leaked_doc = copy.deepcopy(hot_branch_doc)
            leaked_doc["embedding_dim"] = 64
            (hot_dir / "serve" / "branches" / "main.json").write_text(
                json.dumps(leaked_doc, sort_keys=True), encoding="utf-8"
            )
            vres_leak = hot_repo.verify(permutations=3)
            self.assertFalse(vres_leak.ok)
            self.assertFalse(vres_leak.hot_eq_cold_ok)
            self.assertTrue(any("embedding_dim" in e for e in vres_leak.errors))

    def test_06_bad_witness_url_fails_closed_before_any_mutation_and_user_agent(self) -> None:
        seen_user_agents: List[str] = []

        class _MockWitness(http.server.BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                seen_user_agents.append(str(self.headers.get("User-Agent", "")))
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                resp = json.dumps(
                    {
                        "schema_version": ANCHOR_V4_SCHEMA,
                        "status": "WITNESSED",
                        "commit_epoch": body["commit_epoch"],
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp)))
                self.end_headers()
                self.wfile.write(resp)

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _MockWitness)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()

        try:
            with tempfile.TemporaryDirectory(prefix="jit_v032_witness_") as tmp:
                jit_dir = Path(tmp) / ".jit"
                repo = JitRepo.init(jit_dir)
                repo.commit("Keep me untouched W-101.", item_id="target_1")
                repo.commit("Second item W-102.", item_id="target_2")
                repo.branch_create("sib")

                def _snapshot() -> Tuple[bytes, bytes, bytes, int, str]:
                    return (
                        (jit_dir / "serve" / "branches" / "main.json").read_bytes(),
                        (jit_dir / "audit" / "tombstones.json").read_bytes(),
                        (jit_dir / "audit" / "wal.jsonl").read_bytes(),
                        repo.status().receipt_count,
                        repo.status().serve_digest,
                    )

                before = _snapshot()
                bad_urls = (
                    "http://example.com/api/v4/anchor",
                    "ftp://jubileecert.com/anchor",
                    "https://",
                    "https://example.com:99999/anchor",
                    "https://example.com/bad url",
                    "   ",
                )
                for bad_url in bad_urls:
                    with self.assertRaises(JitWitnessError):
                        repo.forget("target_1", witness_url=bad_url)
                    self.assertEqual(_snapshot(), before, f"forget mutated repo on bad witness_url={bad_url!r}")

                    with self.assertRaises(JitWitnessError):
                        repo.forget("target_1", all_branches=True, witness_url=bad_url)
                    self.assertEqual(_snapshot(), before, f"all_branches mutated repo on bad witness_url={bad_url!r}")

                    with self.assertRaises(JitWitnessError):
                        repo.forget_batch(["target_1", "target_2"], witness_url=bad_url)
                    self.assertEqual(_snapshot(), before, f"forget_batch mutated repo on bad witness_url={bad_url!r}")

                # Valid loopback witness works and sends dynamic User-Agent matching __version__!
                repo.forget("target_1", witness_url=f"http://127.0.0.1:{port}")
                self.assertEqual(seen_user_agents, [f"jubilee-git/{jubilee_git.__version__}"])
                self.assertTrue(repo.verify(permutations=3).ok)
        finally:
            server.shutdown()
            server.server_close()

    def test_07_cross_process_lock_and_torn_wal_tail_handling(self) -> None:
        with tempfile.TemporaryDirectory(prefix="jit_v032_wal_lock_") as tmp:
            jit_dir = Path(tmp) / ".jit"
            repo = JitRepo.init(jit_dir)
            self.assertTrue((jit_dir / "audit" / ".lock").is_file())

            # Concurrent commits across threads (via separate JitRepo instances) serialize cleanly!
            def _worker(idx: int) -> str:
                r = JitRepo.open(jit_dir)
                res = r.commit(f"Concurrent fact {idx} token CONC-{idx:04d}.", item_id=f"conc_{idx:02d}")
                return res.item_id

            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
                ids = list(pool.map(_worker, range(8)))
            self.assertEqual(len(set(ids)), 8)
            self.assertTrue(repo.verify(permutations=3).ok)

            # Real cross-process concurrent CLI commits serialize cleanly via `.jit/audit/.lock`
            procs = [
                subprocess.Popen(
                    [
                        sys.executable,
                        "-O",
                        "-B",
                        "-m",
                        "jubilee_git",
                        "--repo",
                        str(jit_dir),
                        "commit",
                        "-m",
                        f"Cross-process fact {p_idx} token PROC-{p_idx:04d}.",
                        "--id",
                        f"proc_{p_idx:02d}",
                        "--json",
                    ],
                    cwd=str(Path(tmp)),
                    env=_subproc_env(),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                for p_idx in range(3)
            ]
            for p in procs:
                out_p, err_p = p.communicate(timeout=30)
                self.assertEqual(p.returncode, 0, f"Cross-process commit failed: {err_p}\n{out_p}")
            self.assertEqual(repo.status().fact_count, 11)
            self.assertTrue(repo.verify(permutations=3).ok)

            # Inject a torn trailing partial JSON line into wal.jsonl (simulating mid-write crash)
            wal_path = jit_dir / "audit" / "wal.jsonl"
            clean_wal_bytes = wal_path.read_bytes()
            clean_count = len(repo.log(limit=100))
            wal_path.write_bytes(clean_wal_bytes + b'{"branch":"main","event_type":"COM')

            # Read-only audit inspection (`log` & `status`) MUST tolerate torn tail without crashing!
            events = repo.log(limit=100)
            self.assertEqual(len(events), clean_count)
            st = repo.status()
            self.assertEqual(st.wal_events, clean_count)

            # `verify()` MUST fail closed cleanly (ok=False, wal_ok=False, clear torn-line error)
            vres = repo.verify(permutations=3)
            self.assertFalse(vres.ok)
            self.assertFalse(vres.wal_ok)
            self.assertEqual(vres.wal_event_count, clean_count)
            self.assertTrue(any("Torn trailing" in e for e in vres.errors))

            # Restore clean WAL and confirm recovery
            wal_path.write_bytes(clean_wal_bytes)
            self.assertTrue(repo.verify(permutations=3).ok)

    def test_08_all_branches_no_sibling_bricking_and_alias_plaintext_excised(self) -> None:
        with tempfile.TemporaryDirectory(prefix="jit_v032_allbr_") as tmp:
            jit_dir = Path(tmp) / ".jit"
            repo = JitRepo.init(jit_dir)

            repo.commit("Baseline shared fact BASE-0001.", item_id="base_fact")
            repo.branch_create("sib_unrelated")
            repo.branch_create("sib_alias")

            # On `main`: commit `secret_x` and cascade descendant `shared_child_id`
            secret_txt = "Confidential Client Secret ORION-7744-OMEGA."
            repo.commit(secret_txt, item_id="secret_x", branch="main")
            repo.commit("Main derived summary.", item_id="shared_child_id", parents=("secret_x",), branch="main")

            # On `sib_unrelated`: NO secret_x, but an UNRELATED fact using the same ID `shared_child_id`!
            repo.commit(
                "Completely unrelated sibling engineering note ENG-8888.",
                item_id="shared_child_id",
                branch="sib_unrelated",
            )

            # On `sib_alias`: NO ID `secret_x`, instead an ALIAS ID with homoglyph-obfuscated identical secret
            # PLUS a derived child of that alias!
            obf_secret = "  C\u043enfidential Client\u3164 Secret ORION-7744-OMEGA. "
            repo.commit(obf_secret, item_id="alias_copy_99", branch="sib_alias")
            repo.commit("Alias derived summary.", item_id="alias_child_99", parents=("alias_copy_99",), branch="sib_alias")

            # Run `forget("secret_x", cascade=True, all_branches=True)`!
            fres = repo.forget("secret_x", cascade=True, all_branches=True, reason="global_gdpr_erasure")
            self.assertEqual(fres.branch, "main")
            self.assertEqual(set(fres.excised_ids), {"secret_x", "shared_child_id"})
            # `sib_alias` must have been excised too (generating an extra branch receipt)
            self.assertEqual(len(fres.extra_branch_receipts), 1)
            self.assertEqual(fres.extra_branch_receipts[0]["branch"], "sib_alias")
            self.assertEqual(
                set(fres.extra_branch_receipts[0]["excised_ids"]),
                {"alias_copy_99", "alias_child_99"},
            )

            # Re-open fresh repo from disk to ensure NO branch is bricked!
            reloaded = JitRepo.open(jit_dir)

            # 1) `sib_unrelated` is NOT bricked, keeps its unrelated `shared_child_id`, and passes verify!
            q_sib = reloaded.query("ENG-8888", branch="sib_unrelated")
            self.assertEqual(len(q_sib.facts), 1)
            self.assertEqual(q_sib.facts[0].item_id, "shared_child_id")
            self.assertTrue(reloaded.verify(branch="sib_unrelated", permutations=5).ok)

            # 2) `sib_alias` has ZERO alias plaintext left on disk and passes verify!
            sib_alias_raw = (jit_dir / "serve" / "branches" / "sib_alias.json").read_text(encoding="utf-8")
            self.assertNotIn("ORION-7744-OMEGA", sib_alias_raw)
            self.assertNotIn("alias_copy_99", sib_alias_raw)
            self.assertNotIn("alias_child_99", sib_alias_raw)
            self.assertTrue(reloaded.verify(branch="sib_alias", permutations=5).ok)

            # 3) `main` passes verify and ALL 3 branches block resurrection of `secret_x` and its plaintext!
            self.assertTrue(reloaded.verify(branch="main", permutations=5).ok)
            for br in ("main", "sib_unrelated", "sib_alias"):
                with self.assertRaises(JitStickyBlockedError):
                    reloaded.commit("New text", item_id="secret_x", branch=br)
                with self.assertRaises(JitStickyBlockedError):
                    reloaded.commit(secret_txt, item_id=f"zombie_{br}", branch=br)

    def test_09_forget_batch_hoists_dag_adjacency_build_to_single_pass(self) -> None:
        with tempfile.TemporaryDirectory(prefix="jit_v032_hoist_") as tmp:
            repo = JitRepo.init(Path(tmp) / ".jit")
            for i in range(15):
                repo.commit(f"Root {i} R-{i:03d}.", item_id=f"root_{i:02d}")
                repo.commit(f"Child {i}.", item_id=f"child_{i:02d}", parents=(f"root_{i:02d}",))
                repo.commit(f"Grandchild {i}.", item_id=f"gc_{i:02d}", parents=(f"child_{i:02d}",))

            orig_builder = JitRepo._build_children_adjacency_locked
            call_count = 0

            def _counting_builder(self_repo: JitRepo, rt: Any) -> Any:
                nonlocal call_count
                call_count += 1
                return orig_builder(self_repo, rt)

            with mock.patch.object(JitRepo, "_build_children_adjacency_locked", _counting_builder):
                targets = [f"root_{i:02d}" for i in range(10)]
                res = repo.forget_batch(targets, cascade=True, reason="batch_hoist_test")

            self.assertEqual(call_count, 1, f"Expected single O(N+E) adjacency build, got {call_count}")
            self.assertEqual(len(res.excised_ids), 30)
            self.assertEqual(len(res.cascade_descendants), 20)
            self.assertTrue(repo.verify(permutations=3).ok)

    def test_10_mcp_json_null_arguments_never_coerce_to_string_none(self) -> None:
        with tempfile.TemporaryDirectory(prefix="jit_v032_mcp_null_") as tmp:
            repo = JitRepo.init(Path(tmp) / ".jit")
            server = JitMcpServer(repo)

            # Verify SERVER_VERSION == __version__ == "0.3.3"
            init_resp = server.handle_message({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
            self.assertIsNotNone(init_resp)
            self.assertEqual(init_resp["result"]["serverInfo"]["version"], "0.3.3")
            self.assertEqual(jit_mcp.SERVER_VERSION, jubilee_git.__version__)

            # 1) jit_remember with explicit JSON null (`None`) for optional args
            r1 = server.handle_message(
                {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "tools/call",
                    "params": {
                        "name": "jit_remember",
                        "arguments": {
                            "text": "Fact with explicit null optionals N-101.",
                            "item_id": "null_fact",
                            "source": None,
                            "parents": None,
                            "branch": None,
                        },
                    },
                }
            )
            self.assertFalse(r1["result"]["isError"], f"jit_remember failed: {r1}")
            self.assertEqual(r1["result"]["structuredContent"]["source"], "")
            self.assertNotEqual(r1["result"]["structuredContent"]["source"], "None")

            # 2) jit_add_rule with explicit JSON null (`None`)
            r2 = server.handle_message(
                {
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "tools/call",
                    "params": {
                        "name": "jit_add_rule",
                        "arguments": {
                            "text": "Rule with null source and priority.",
                            "item_id": "null_rule",
                            "source": None,
                            "priority": None,
                            "parents": None,
                            "branch": None,
                        },
                    },
                }
            )
            self.assertFalse(r2["result"]["isError"], f"jit_add_rule failed: {r2}")
            self.assertEqual(r2["result"]["structuredContent"]["source"], "")
            self.assertEqual(r2["result"]["structuredContent"]["priority"], 1)

            # 3) jit_forget with explicit JSON null (`None`) for reason/cascade/all_branches/witness_url
            r3 = server.handle_message(
                {
                    "jsonrpc": "2.0",
                    "id": 4,
                    "method": "tools/call",
                    "params": {
                        "name": "jit_forget",
                        "arguments": {
                            "item_id": "null_fact",
                            "reason": None,
                            "cascade": None,
                            "all_branches": None,
                            "branch": None,
                            "receipt_path": None,
                            "witness_url": None,
                        },
                    },
                }
            )
            self.assertFalse(r3["result"]["isError"], f"jit_forget failed: {r3}")
            self.assertEqual(r3["result"]["structuredContent"]["receipt"]["reason"], "user_forget")
            self.assertNotEqual(r3["result"]["structuredContent"]["receipt"]["reason"], "None")

            # 4) Wrong argument types (e.g. non-string source or non-string element in parents) rejected cleanly
            r4 = server.handle_message(
                {
                    "jsonrpc": "2.0",
                    "id": 5,
                    "method": "tools/call",
                    "params": {
                        "name": "jit_remember",
                        "arguments": {"text": "Bad source type.", "source": 12345},
                    },
                }
            )
            self.assertTrue(r4["result"]["isError"])

            r5 = server.handle_message(
                {
                    "jsonrpc": "2.0",
                    "id": 6,
                    "method": "tools/call",
                    "params": {
                        "name": "jit_remember",
                        "arguments": {"text": "Bad parents element.", "parents": [None]},
                    },
                }
            )
            self.assertTrue(r5["result"]["isError"])

    def test_11_zero_asserts_across_all_source_files(self) -> None:
        src_dir = Path(__file__).resolve().parent.parent / "src" / "jubilee_git"
        for py_path in sorted(src_dir.glob("*.py")):
            tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
            asserts = [n for n in ast.walk(tree) if isinstance(n, ast.Assert)]
            self.assertEqual(asserts, [], f"Forbidden assert found in {py_path.name}: {asserts}")


if __name__ == "__main__":
    unittest.main(verbosity=2)

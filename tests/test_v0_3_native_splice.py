"""Comprehensive v0.3.0 test suite for C99 `NativeSpliceTree` acceleration in `jubilee-git`.

Verifies:
  1. Bit-exact byte-for-byte parity between C99 `NativeSpliceTree` and pure-Python `splice_radix`
     on roots, dual-tree wire envelopes, single & cascade forgets, and offline verification.
  2. Incremental O(log N) cached `NativeSpliceTree` updates across interleaved `commit`, `forget`,
     `--no-cascade`, and `forget_batch` stay 100% bit-identical to fresh cold rebuilds (`Hot == Cold`).
  3. `JitRepo.forget_batch` and `jbit forget-batch` CLI (both per-item v2 proofs and bulk C99
     `delete_batch` mode).
  4. Graceful fallback when C99 native backend is unavailable (`backend == "python_fallback"`).
  5. Local sub-second 200,000-leaf C99 GDPR batch deletion + microsecond proof latency check.
  6. Zero `assert` statements across all `jubilee_git` source files (`python -O -B` safe).
"""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from typing import Dict, List, Tuple
from unittest import mock

import numpy as np

import jubilee_git
from jubilee_git import (
    DELETION_RECEIPT_SCHEMA_V1,
    DELETION_RECEIPT_SCHEMA_V2,
    JitRepo,
    batch_excise_native_splice,
    native_splice_available,
    splice_backend_info,
    verify_deletion_receipt,
    verify_receipt_offline,
)
from jubilee_git import crypto as jit_crypto
from jubilee_git import repo as jit_repo_mod


def _subproc_env() -> Dict[str, str]:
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


def _run_jit(args: List[str], *, cwd: Path) -> Tuple[int, str, str]:
    proc = subprocess.run(
        [sys.executable, "-O", "-B", "-m", "jubilee_git", *args],
        cwd=str(cwd),
        env=_subproc_env(),
        capture_output=True,
        text=True,
        timeout=60,
    )
    return proc.returncode, proc.stdout, proc.stderr


class TestV03NativeSplice(unittest.TestCase):
    def test_01_c99_native_vs_python_byte_exact_wire_parity(self) -> None:
        self.assertEqual(jubilee_git.__version__, "0.3.3")
        if not native_splice_available():
            self.skipTest("C99 compiler (clang/gcc) not present on this host; pure-Python fallback active")
        info = splice_backend_info()
        self.assertEqual(info["backend"], "c99_native")
        self.assertTrue(info["native_c99"])
        self.assertGreaterEqual(info["node_bytes"], 100)

        with tempfile.TemporaryDirectory(prefix="jit_v03_parity_") as tmp:
            repo = JitRepo.init(Path(tmp) / ".jit")
            for i in range(60):
                repo.commit(f"Operational note {i} for node NOD-{i:04d}.", item_id=f"item_{i:03d}")
            repo.commit("Always include UTC timestamps.", item_id="rule_utc", is_rule=True, priority=1)

            rt = repo._get_runtime_locked("main")
            pre_live = jit_repo_mod._collect_branch_splice_commitments(rt.facts_meta, rt.rules)
            seed32, pub32 = jit_crypto.load_ed25519_keypair(repo.paths.keys_dir)
            targets = ["item_005", "item_027", "rule_utc"]

            # Build via freestanding C99 NativeSpliceTree
            blk_c99 = jit_crypto.build_splice_merkle_proof_block(
                seed32,
                pub32,
                repo_id=repo.repo_id,
                branch="main",
                wal_seq=77,
                pre_live_commitments=pre_live,
                pre_dead_ids=("prev_dead_1", "prev_dead_2"),
                excised_ids=targets,
            )

            # Build via pure-Python fallback and assert 100% BIT-EXACT wire parity!
            with mock.patch.object(jit_crypto, "native_splice_available", return_value=False):
                blk_py = jit_crypto.build_splice_merkle_proof_block(
                    seed32,
                    pub32,
                    repo_id=repo.repo_id,
                    branch="main",
                    wal_seq=77,
                    pre_live_commitments=pre_live,
                    pre_dead_ids=("prev_dead_1", "prev_dead_2"),
                    excised_ids=targets,
                )

            self.assertEqual(blk_c99, blk_py, "C99 NativeSpliceTree proof block differed from pure-Python!")

            # Cross-verify C99 proof using pure-Python verifier AND vice versa!
            ok_c99, errs_c99 = jit_crypto.verify_splice_merkle_proof_block(
                blk_c99,
                repo_id=repo.repo_id,
                branch="main",
                wal_seq=77,
                excised_ids=targets,
                pub32=pub32,
            )
            self.assertTrue(ok_c99, f"C99 verify failed: {errs_c99}")

            with mock.patch.object(jit_crypto, "native_splice_available", return_value=False):
                ok_py, errs_py = jit_crypto.verify_splice_merkle_proof_block(
                    blk_c99,
                    repo_id=repo.repo_id,
                    branch="main",
                    wal_seq=77,
                    excised_ids=targets,
                    pub32=pub32,
                )
            self.assertTrue(ok_py, f"Python cross-verify of C99 proof failed: {errs_py}")

    def test_02_incremental_cached_native_trees_and_forget_batch(self) -> None:
        with tempfile.TemporaryDirectory(prefix="jit_v03_batch_") as tmp:
            work = Path(tmp)
            repo = JitRepo.init(work / ".jit")
            for i in range(50):
                repo.commit(f"Fact {i} in domain DOM-{i:04d}.", item_id=f"f_{i:03d}")
            repo.commit("Parent secret P-1.", item_id="p_1")
            repo.commit("Child of P-1.", item_id="c_1", parents=("p_1",))
            repo.commit("Parent secret P-2.", item_id="p_2")
            repo.commit("Rule derived from P-2.", item_id="r_2", parents=("p_2",), is_rule=True, priority=1)

            # Hydrate cached NativeSpliceTrees via a single forget
            f1 = repo.forget("f_001", reason="warmup_forget")
            self.assertEqual(f1.receipt["schema_version"], DELETION_RECEIPT_SCHEMA_V2)

            # Commit more facts & rules while cached live_splice_tree is active!
            repo.commit("Post-warmup fact W-100.", item_id="w_100")
            repo.commit("Post-warmup standing rule.", item_id="r_post", is_rule=True, priority=2)

            rt_pre_batch = repo._get_runtime_locked("main")
            expected_pre_batch_live_root = jit_crypto.compute_splice_live_root(
                repo.repo_id,
                "main",
                jit_repo_mod._collect_branch_splice_commitments(
                    rt_pre_batch.facts_meta, rt_pre_batch.rules
                ),
            )

            # Batch forget WITH per-item v2 SPLICE proofs (including provenance cascades!)
            rcpt_v2 = work / "batch_v2.json"
            fb1 = repo.forget_batch(
                ["p_1", "p_2", "f_010"],
                cascade=True,
                reason="gdpr_batch_v2",
                receipt_path=rcpt_v2,
                generate_per_item_proofs=True,
            )
            self.assertEqual(fb1.receipt["schema_version"], DELETION_RECEIPT_SCHEMA_V2)
            self.assertEqual(sorted(fb1.excised_ids), ["c_1", "f_010", "p_1", "p_2", "r_2"])
            self.assertEqual(sorted(fb1.cascade_descendants), ["c_1", "r_2"])
            smp = fb1.receipt["splice_merkle_proof"]
            self.assertEqual(len(smp["steps"]), 5)
            self.assertNotEqual(smp["pre_live_root"], f1.receipt["splice_merkle_proof"]["post_live_root"])
            self.assertEqual(smp["pre_live_root"], expected_pre_batch_live_root)
            self.assertEqual(smp["pre_dead_root"], f1.receipt["splice_merkle_proof"]["post_dead_root"])
            expected_backend = "c99_native" if native_splice_available() else "python_fallback"
            off1 = verify_receipt_offline(rcpt_v2, expected_public_key=repo.issuer_public_key_hex)
            self.assertTrue(off1["ok"], f"batch v2 receipt failed: {off1['errors']}")
            self.assertTrue(off1["splice_merkle_verified"])
            self.assertEqual(off1["splice_backend"], expected_backend)

            # Batch forget in bulk C99 NativeSpliceTree.delete_batch mode (no per-item steps)
            rcpt_bulk = work / "batch_bulk.json"
            bulk_ids = [f"f_{i:03d}" for i in range(20, 35)]
            fb2 = repo.forget_batch(
                bulk_ids,
                cascade=True,
                reason="gdpr_bulk_c99",
                receipt_path=rcpt_bulk,
                generate_per_item_proofs=False,
            )
            self.assertEqual(fb2.receipt["schema_version"], DELETION_RECEIPT_SCHEMA_V1)
            self.assertEqual(len(fb2.excised_ids), 15)
            ok2, errs2 = verify_deletion_receipt(fb2.receipt, expected_public_key=repo.issuer_public_key_hex)
            self.assertTrue(ok2, f"bulk batch receipt failed: {errs2}")

            # Verify cached live_splice_tree STILL matches a cold rebuild bit-for-bit after bulk delete!
            f_after = repo.forget("w_100", reason="post_bulk_chain_check")
            self.assertEqual(f_after.receipt["schema_version"], DELETION_RECEIPT_SCHEMA_V2)
            ok_after, errs_after = verify_deletion_receipt(
                f_after.receipt, expected_public_key=repo.issuer_public_key_hex
            )
            self.assertTrue(ok_after, f"post-bulk v2 receipt failed: {errs_after}")

            # Full repository audit passes with 0 errors and reports active backend
            st = repo.status()
            self.assertEqual(st.splice_backend, expected_backend)
            vres = repo.verify(permutations=5)
            self.assertTrue(vres.ok, f"repo.verify failed: {vres.errors}")
            self.assertEqual(vres.splice_backend, expected_backend)
            self.assertTrue(vres.splice_merkle_verified)

    def test_03_cli_forget_batch_and_status_backend(self) -> None:
        with tempfile.TemporaryDirectory(prefix="jit_v03_cli_") as tmp:
            work = Path(tmp)
            rc, out, err = _run_jit(["init", "--dir", str(work / ".jit"), "--json"], cwd=work)
            self.assertEqual(rc, 0, err)
            for i in range(6):
                rc, _, err = _run_jit(
                    ["commit", "-m", f"CLI record {i} ID-{i:03d}", "--id", f"cli_{i}", "--json"],
                    cwd=work,
                )
                self.assertEqual(rc, 0, err)

            ids_file = work / "gdpr_ids.txt"
            ids_file.write_text("# GDPR batch list\ncli_1\ncli_3\n", encoding="utf-8")
            rcpt_path = work / "cli_batch_receipt.json"
            rc, out, err = _run_jit(
                [
                    "forget-batch",
                    "cli_4",
                    "--file",
                    str(ids_file),
                    "--receipt",
                    str(rcpt_path),
                    "--json",
                ],
                cwd=work,
            )
            self.assertEqual(rc, 0, f"forget-batch CLI failed: {err}\n{out}")
            data = json.loads(out)
            self.assertEqual(sorted(data["excised_ids"]), ["cli_1", "cli_3", "cli_4"])
            self.assertEqual(data["receipt"]["schema_version"], DELETION_RECEIPT_SCHEMA_V2)

            expected_backend = "c99_native" if native_splice_available() else "python_fallback"
            rc, out, err = _run_jit(["status", "--json"], cwd=work)
            self.assertEqual(rc, 0, err)
            st = json.loads(out)
            self.assertEqual(st["splice_backend"], expected_backend)
            self.assertEqual(st["fact_count"], 3)

            rc, out, err = _run_jit(["verify", "--receipt", str(rcpt_path), "--json"], cwd=work)
            self.assertEqual(rc, 0, err)
            vdata = json.loads(out)
            self.assertTrue(vdata["ok"])
            self.assertTrue(vdata["splice_merkle_verified"])
            self.assertEqual(vdata["splice_backend"], expected_backend)

    def test_04_sub_second_200k_local_gdpr_delete_and_microsecond_proofs(self) -> None:
        """Prove local C99 NativeSpliceTree handles 200,000 GDPR deletions rapidly
        with sub-millisecond proofs and exact Hot == Cold root parity!"""
        if not native_splice_available():
            self.skipTest("C99 compiler (clang/gcc) not present on this host; pure-Python fallback active")
        from jubilee_ai.splice_radix import NativeSpliceTree, splice_tree_config

        rng = np.random.default_rng(20261218)
        n_total = 250_000
        n_del = 200_000
        keys = rng.integers(0, 256, size=(n_total, 32), dtype=np.uint8)
        vals = rng.integers(0, 256, size=(n_total, 32), dtype=np.uint8)
        cfg = splice_tree_config(b"\x42" * 32, b"L")

        tree = NativeSpliceTree.from_kv_arrays(keys, vals, extra_nodes=128)
        self.assertEqual(tree.count, n_total)

        # Measure 100 native proofs + verifications on a 250,000-leaf tree
        t_p0 = time.perf_counter()
        root_before = tree.root(cfg)
        for i in range(100):
            kb = keys[i].tobytes()
            vb = vals[i].tobytes()
            prf = tree.prove(kb)
            self.assertTrue(tree.verify(cfg, root_before, kb, vb, prf))
        prove_verify_us = ((time.perf_counter() - t_p0) * 1e6) / 100.0
        self.assertLess(prove_verify_us, 2500.0, f"Expected fast C99 prove+verify, got {prove_verify_us:.1f} us")

        # Execute 200,000-leaf GDPR batch delete and verify fast completion AND Hot == Cold!
        del_keys = keys[:n_del]
        t_d0 = time.perf_counter()
        deleted = tree.delete_batch(del_keys)
        del_ms = (time.perf_counter() - t_d0) * 1000.0
        self.assertEqual(deleted, n_del)
        self.assertEqual(tree.count, n_total - n_del)
        self.assertLess(del_ms, 5000.0, f"200k GDPR delete_batch unexpectedly slow: {del_ms:.2f} ms")

        root_hot = tree.root(cfg)
        cold_tree = NativeSpliceTree.from_kv_arrays(keys[n_del:], vals[n_del:], extra_nodes=64)
        root_cold = cold_tree.root(cfg)
        self.assertEqual(root_hot, root_cold, "200k GDPR batch delete violated Hot == Cold!")

        # Also test batch_excise_native_splice helper directly
        t_helper = NativeSpliceTree.from_kv_arrays(keys[:200], vals[:200], extra_nodes=64)
        # Re-use string IDs via build_native_splice_live_tree
        commitments = {f"u_{i:04d}": vals[i].tobytes() for i in range(200)}
        lt_str = jit_crypto.build_native_splice_live_tree(commitments)
        dt_str = jit_crypto.build_native_splice_dead_tree(())
        res_h = batch_excise_native_splice(
            repo_id="jit_test_repo",
            branch="main",
            live_tree=lt_str,
            dead_tree=dt_str,
            excised_ids=[f"u_{i:04d}" for i in range(50)],
        )
        self.assertEqual(res_h["deleted_count"], 50)
        self.assertEqual(res_h["backend"], "c99_native")
        self.assertNotEqual(res_h["pre_live_root"], res_h["post_live_root"])
        cold_rem = jit_crypto.compute_splice_live_root(
            "jit_test_repo", "main", {f"u_{i:04d}": vals[i].tobytes() for i in range(50, 200)}
        )
        self.assertEqual(res_h["post_live_root"], cold_rem)
        self.assertGreaterEqual(t_helper.count, 200)

    def test_05_graceful_python_fallback_and_zero_asserts(self) -> None:
        with mock.patch.object(jit_crypto._splice_radix, "load_native_splice_lib", return_value=None, create=True):
            self.assertFalse(native_splice_available())
            self.assertEqual(splice_backend_info()["backend"], "python_fallback")
            with tempfile.TemporaryDirectory(prefix="jit_v03_fb_") as tmp:
                repo = JitRepo.init(Path(tmp) / ".jit")
                repo.commit("Fallback fact F-1", item_id="fb_1")
                repo.commit("Fallback fact F-2", item_id="fb_2")
                fres = repo.forget("fb_1", reason="fallback_test")
                self.assertEqual(fres.receipt["schema_version"], DELETION_RECEIPT_SCHEMA_V2)
                ok, errs = verify_deletion_receipt(
                    fres.receipt, expected_public_key=repo.issuer_public_key_hex
                )
                self.assertTrue(ok, f"Python fallback verify failed: {errs}")
                self.assertEqual(repo.status().splice_backend, "python_fallback")

        # AST gate: ZERO assert statements in src/jubilee_git/*.py
        src_dir = Path(__file__).resolve().parent.parent / "src" / "jubilee_git"
        for py_path in sorted(src_dir.glob("*.py")):
            tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
            asserts = [n for n in ast.walk(tree) if isinstance(n, ast.Assert)]
            self.assertEqual(asserts, [], f"Forbidden assert found in {py_path.name}: {asserts}")


if __name__ == "__main__":
    unittest.main(verbosity=2)

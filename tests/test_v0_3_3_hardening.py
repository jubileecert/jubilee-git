"""Comprehensive v0.3.3 Wave-2 launch-blocker hardening regression tests.

Covers:
  1. `JitRepo.init(..., embedding_dim=64)` persists configured default in `.jit/serve/config.json`,
     initial `branches/main.json`, and WAL `BRANCH_CREATE`, and maintains bit-identical `Hot == Cold`
     across insert + forget (including transient mismatched dense dims) and legacy fallback.
  2. `branch_create` executes `tombstones.inherit_branch` + `tombstones.save` strictly BEFORE
     `write_branch_serve` so a mid-fork crash cannot spawn a tombstone-free branch file.
  3. Ghost in-memory RAM eviction on ANY persistence failure (`commit`, `forget`, `forget_batch`,
     `forget(..., all_branches=True)`, `branch_create`) so failed writes never serve or leak ghost state.
  4. `verify()` WAL vs. `tombstones.json` and archived `receipts/` cross-checks closing wipe,
     truncation, deletion, and archived-receipt swap bypasses.
  5. ASCII control-character (`0x00-0x1F`) rejection in `reason` on BOTH receipt creation
     (`forget`, `forget_batch`, `sign_deletion_receipt`) and receipt verification
     (`verify_deletion_receipt`), matching Browser WASM Gate 4 100%.
  6. POSIX `_write_key_file` single-close `fd` ownership safety (zero double-close hazard) and
     post-`os.replace` `_fsync_dir_posix(path.parent)` durability call.
  7. Apache-2.0 `NOTICE`, `pyproject.toml` `0.3.3` + `jubilee-ai>=10.3.3` + `license-files`,
     `README.md` WASM byte-size & witness URL sync, and zero AST `assert` statements in `src/`.
"""

from __future__ import annotations

import ast
import copy
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from typing import Any, List
from unittest import mock

try:
    import tomllib  # Python 3.11+
except ImportError:  # pragma: no cover - Python 3.10 stdlib fallback
    tomllib = None

import numpy as np

from jubilee_ai._ed25519 import ed25519_sign

import jubilee_git
from jubilee_git import (
    DEFAULT_EMBEDDING_DIM,
    DELETION_RECEIPT_DOMAIN_TAG_V1,
    DELETION_RECEIPT_SCHEMA_V1,
    JitRepo,
    verify_deletion_receipt,
)
from jubilee_git import crypto as jit_crypto
from jubilee_git import repo as jit_repo_mod
from jubilee_git import storage as jit_storage


class TestV033Hardening(unittest.TestCase):
    def test_01_init_custom_embedding_dim_persisted_and_hot_eq_cold(self) -> None:
        rng = np.random.default_rng(20261221)
        with tempfile.TemporaryDirectory(prefix="jit_v033_dim64_") as tmp:
            tmp_path = Path(tmp)
            hot_dir = tmp_path / "hot" / ".jit"
            cold_dir = tmp_path / "cold" / ".jit"

            # Reject bool / non-positive dims fail-closed
            with self.assertRaises(ValueError):
                JitRepo.init(tmp_path / "bad_bool" / ".jit", embedding_dim=True)  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                JitRepo.init(tmp_path / "bad_zero" / ".jit", embedding_dim=0)

            hot_repo = JitRepo.init(hot_dir, embedding_dim=64)
            cold_repo = JitRepo.init(cold_dir, embedding_dim=64)

            self.assertEqual(hot_repo.default_embedding_dim, 64)
            cfg_doc = json.loads((hot_dir / "serve" / "config.json").read_text(encoding="utf-8"))
            self.assertEqual(cfg_doc["embedding_dim"], 64)

            main_doc = json.loads((hot_dir / "serve" / "branches" / "main.json").read_text(encoding="utf-8"))
            self.assertEqual(main_doc["embedding_dim"], 64)

            init_events = [e for e in hot_repo.log(limit=10) if e["event_type"] == "BRANCH_CREATE"]
            self.assertEqual(len(init_events), 1)
            self.assertEqual(init_events[0]["metadata"]["embedding_dim"], 64)

            # Re-open from disk preserves configured default embedding_dim == 64
            reopened = JitRepo.open(hot_dir)
            self.assertEqual(reopened.default_embedding_dim, 64)
            self.assertEqual(reopened.load_branch_memory("main").dense.dim, 64)
            self.assertTrue(reopened.verify(permutations=5).ok)

            # Shared surviving BM25 fact
            hot_repo.commit("Surviving fact svc-0064-alpha.", item_id="keep_1")
            cold_repo.commit("Surviving fact svc-0064-alpha.", item_id="keep_1")

            # Insert & forget a 64-d dense fact -> Hot == Cold byte-identical with dim=64
            hot_repo.commit("Dense 64 secret SEC-64.", item_id="dense_64", embedding=rng.normal(size=64))
            self.assertEqual(hot_repo.status().dense_fact_count, 1)
            hot_repo.forget("dense_64", reason="forget_64")

            hot_bytes = (hot_dir / "serve" / "branches" / "main.json").read_bytes()
            cold_bytes = (cold_dir / "serve" / "branches" / "main.json").read_bytes()
            self.assertEqual(hot_bytes, cold_bytes)
            self.assertEqual(json.loads(hot_bytes.decode("utf-8"))["embedding_dim"], 64)
            self.assertEqual(hot_repo.status().serve_digest, cold_repo.status().serve_digest)
            self.assertEqual(hot_repo.status().memory_digest, cold_repo.status().memory_digest)
            self.assertTrue(hot_repo.verify(permutations=5).ok)

            # Insert & forget a transient 128-d dense fact -> resets canonically to configured 64 (NOT 256!)
            hot_repo.commit("Transient 128 secret SEC-128.", item_id="dense_128", embedding=rng.normal(size=128))
            hot_repo.forget("dense_128", reason="forget_128")
            self.assertEqual((hot_dir / "serve" / "branches" / "main.json").read_bytes(), cold_bytes)
            self.assertEqual(hot_repo.status().serve_digest, cold_repo.status().serve_digest)
            self.assertTrue(hot_repo.verify(permutations=5).ok)

            # Forked empty-dense branch inherits configured 64
            hot_repo.branch_create("feat64")
            feat_doc = json.loads((hot_dir / "serve" / "branches" / "feat64.json").read_text(encoding="utf-8"))
            self.assertEqual(feat_doc["embedding_dim"], 64)
            self.assertTrue(hot_repo.verify(branch="feat64", permutations=5).ok)

            # Tampering config.json to disagree with WAL init dim fails verify() cleanly
            orig_cfg = (hot_dir / "serve" / "config.json").read_bytes()
            (hot_dir / "serve" / "config.json").write_text(
                json.dumps({"schema_version": jit_storage.CONFIG_SCHEMA_VERSION, "embedding_dim": 256}),
                encoding="utf-8",
            )
            vres_bad_cfg = hot_repo.verify(permutations=3)
            self.assertFalse(vres_bad_cfg.ok)
            self.assertFalse(vres_bad_cfg.hot_eq_cold_ok)
            (hot_dir / "serve" / "config.json").write_bytes(orig_cfg)
            self.assertTrue(hot_repo.verify(permutations=3).ok)

            # Legacy pre-v0.3.3 repo lacking config.json falls back cleanly to DEFAULT_EMBEDDING_DIM (256)
            legacy_dir = tmp_path / "legacy" / ".jit"
            legacy_repo = JitRepo.init(legacy_dir)
            legacy_repo.commit("Legacy fact LEG-1.", item_id="leg_1")
            (legacy_dir / "serve" / "config.json").unlink()
            legacy_reopen = JitRepo.open(legacy_dir)
            self.assertEqual(legacy_reopen.default_embedding_dim, DEFAULT_EMBEDDING_DIM)
            self.assertTrue(legacy_reopen.verify(permutations=3).ok)

    def test_02_branch_create_saves_tombstones_strictly_before_write_branch_serve(self) -> None:
        with tempfile.TemporaryDirectory(prefix="jit_v033_fork_order_") as tmp:
            jit_dir = Path(tmp) / ".jit"
            repo = JitRepo.init(jit_dir)
            repo.commit("Safe baseline fact B-100.", item_id="base_1")
            repo.commit("Forgotten secret SEC-999.", item_id="secret_1")
            repo.forget("secret_1", reason="erasure_before_fork")

            # 1) Verify strict ordering: tombstones.save MUST run BEFORE write_branch_serve
            call_order: List[str] = []
            orig_tomb_save = jit_storage.TombstoneRegistry.save
            orig_write_branch = jit_repo_mod.write_branch_serve

            def _tracked_tomb_save(self_tomb: Any, path: Path) -> None:
                call_order.append("tombstones.save")
                return orig_tomb_save(self_tomb, path)

            def _tracked_write_branch(*args: Any, **kwargs: Any) -> None:
                call_order.append("write_branch_serve")
                return orig_write_branch(*args, **kwargs)

            with (
                mock.patch.object(jit_storage.TombstoneRegistry, "save", _tracked_tomb_save),
                mock.patch.object(jit_repo_mod, "write_branch_serve", _tracked_write_branch),
            ):
                repo.branch_create("ordered_fork")

            self.assertEqual(call_order, ["tombstones.save", "write_branch_serve"])
            self.assertTrue(repo.verify(branch="ordered_fork", permutations=3).ok)

            # 2) Simulate mid-fork crash inside write_branch_serve: NO tombstone-free branch file spawned!
            with mock.patch.object(
                jit_repo_mod,
                "write_branch_serve",
                side_effect=OSError("simulated mid-fork disk failure"),
            ):
                with self.assertRaises(OSError):
                    repo.branch_create("crashed_fork")

            self.assertFalse((jit_dir / "serve" / "branches" / "crashed_fork.json").exists())
            self.assertNotIn("crashed_fork", repo._runtimes)
            tomb_disk = jit_storage.TombstoneRegistry.load(jit_dir / "audit" / "tombstones.json")
            self.assertIn("secret_1", tomb_disk.branch_item_ids("crashed_fork"))
            self.assertTrue(repo.verify(branch="main", permutations=3).ok)

    def test_03_ghost_ram_evicted_on_persistence_failures(self) -> None:
        with tempfile.TemporaryDirectory(prefix="jit_v033_ghost_ram_") as tmp:
            jit_dir = Path(tmp) / ".jit"
            repo = JitRepo.init(jit_dir)
            repo.commit("Initial fact INIT-1001.", item_id="init_1")
            repo.commit("Keep target KEEP-2002.", item_id="keep_2")
            repo.commit("Batch target B-3003.", item_id="batch_3")
            baseline_digest = repo.status().serve_digest

            # Warm runtime cache
            self.assertIn("main", repo._runtimes)

            # 1) Persistence failure on commit (write_branch_serve raises OSError)
            with mock.patch.object(
                jit_repo_mod,
                "write_branch_serve",
                side_effect=OSError("disk full on commit"),
            ):
                with self.assertRaises(OSError):
                    repo.commit("Ghost uncommitted secret GHOST-9999.", item_id="ghost_fact")

            self.assertNotIn("main", repo._runtimes)
            self.assertEqual(repo.query("GHOST-9999").facts, ())
            self.assertEqual(repo.status().serve_digest, baseline_digest)

            # Subsequent healthy commit MUST NOT flush ghost_fact to disk!
            repo.commit("Legit follow-up fact LEGIT-4004.", item_id="legit_4")
            self.assertEqual(repo.query("GHOST-9999").facts, ())
            raw_main = (jit_dir / "serve" / "branches" / "main.json").read_text(encoding="utf-8")
            self.assertNotIn("ghost_fact", raw_main)
            self.assertNotIn("GHOST-9999", raw_main)
            self.assertTrue(repo.verify(permutations=3).ok)

            # 2) Persistence failure on commit WAL write also evicts runtime cache
            with mock.patch.object(
                jit_repo_mod,
                "append_wal_event",
                side_effect=OSError("wal write failure"),
            ):
                with self.assertRaises(OSError):
                    repo.commit("WAL failed fact WALF-5005.", item_id="wal_fail_5")
            self.assertNotIn("main", repo._runtimes)

            # Clean repo for forget failure tests (restore clean fresh repo)
            jit_dir2 = Path(tmp) / "repo2" / ".jit"
            repo2 = JitRepo.init(jit_dir2)
            repo2.commit("Surviving fact S-1001.", item_id="surv_1")
            repo2.commit("Target fact T-2002.", item_id="targ_2")
            repo2.commit("Target fact T-3003.", item_id="targ_3")
            repo2.branch_create("sib")
            # Warm both branch runtimes
            repo2.status(branch="main")
            repo2.status(branch="sib")
            self.assertIn("main", repo2._runtimes)
            self.assertIn("sib", repo2._runtimes)

            # 3) Persistence failure on single forget (tombstones.save fails before disk write)
            with mock.patch.object(
                jit_storage.TombstoneRegistry,
                "save",
                side_effect=OSError("tombstones save failed"),
            ):
                with self.assertRaises(OSError):
                    repo2.forget("targ_2", reason="failing_forget")

            self.assertNotIn("main", repo2._runtimes)
            # Item MUST still be cleanly queryable from disk (no ghost excision in RAM!)
            self.assertEqual(repo2.query("T-2002").facts[0].item_id, "targ_2")
            self.assertTrue(repo2.verify(permutations=3).ok)

            # 4) Persistence failure on forget_batch (tombstones.save fails)
            with mock.patch.object(
                jit_storage.TombstoneRegistry,
                "save",
                side_effect=OSError("batch tombstones save failed"),
            ):
                with self.assertRaises(OSError):
                    repo2.forget_batch(["targ_2", "targ_3"], reason="failing_batch")

            self.assertNotIn("main", repo2._runtimes)
            self.assertEqual(repo2.query("T-3003").facts[0].item_id, "targ_3")
            self.assertTrue(repo2.verify(permutations=3).ok)

            # 5) Persistence failure on all_branches sibling tombstone propagation evicts cached sibling RAM
            repo2.commit("Main-only secret MO-7777.", item_id="main_only_sec", branch="main")
            repo2.status(branch="sib")
            self.assertIn("sib", repo2._runtimes)

            orig_save = jit_storage.TombstoneRegistry.save
            save_calls = {"n": 0}

            def _fail_second_save(self_tomb: Any, path: Path) -> None:
                save_calls["n"] += 1
                if save_calls["n"] == 2:
                    raise OSError("sibling propagation tombstones.save failure")
                return orig_save(self_tomb, path)

            with mock.patch.object(jit_storage.TombstoneRegistry, "save", _fail_second_save):
                with self.assertRaises(OSError):
                    repo2.forget("main_only_sec", all_branches=True, reason="all_br_prop_fail")

            self.assertNotIn("sib", repo2._runtimes)
            # Reloading `sib` from disk confirms zero ghost tombstone leaked into RAM
            sib_rt = repo2._get_runtime_locked("sib")
            self.assertNotIn("main_only_sec", sib_rt.cstar.tombstoned_skills)

    def test_04_verify_blocks_tombstones_wipe_truncation_and_archived_receipt_deletion(self) -> None:
        with tempfile.TemporaryDirectory(prefix="jit_v033_verify_wipe_") as tmp:
            jit_dir = Path(tmp) / ".jit"
            repo = JitRepo.init(jit_dir)
            repo.commit("Keep baseline K-1001.", item_id="keep_1")
            repo.commit("Secret Alpha SEC-1111.", item_id="sec_alpha")
            repo.commit("Secret Beta SEC-2222.", item_id="sec_beta")

            f_alpha = repo.forget("sec_alpha", reason="erasure_alpha")
            repo.branch_create("feat")
            f_beta = repo.forget("sec_beta", branch="feat", reason="erasure_beta")

            self.assertTrue(repo.verify(branch="main", permutations=3).ok)
            self.assertTrue(repo.verify(branch="feat", permutations=3).ok)

            tomb_path = jit_dir / "audit" / "tombstones.json"
            orig_tomb_bytes = tomb_path.read_bytes()

            # Attack 1: Wipe tombstones.json with an empty valid TombstoneRegistry
            jit_storage.TombstoneRegistry().save(tomb_path)
            v_wiped = repo.verify(branch="main", permutations=3)
            self.assertFalse(v_wiped.ok)
            self.assertFalse(v_wiped.zero_tombstone_leak_ok)
            self.assertTrue(any("tombstones.json missing WAL-forgotten" in e for e in v_wiped.errors))

            # Attack 2: Selectively strip ONLY forked branch `feat`'s inherited tombstone for `sec_alpha`
            tomb_doc = json.loads(orig_tomb_bytes.decode("utf-8"))
            tomb_doc["by_branch"]["feat"]["item_ids"] = [
                x for x in tomb_doc["by_branch"]["feat"]["item_ids"] if x != "sec_alpha"
            ]
            tomb_path.write_text(json.dumps(tomb_doc, sort_keys=True), encoding="utf-8")
            v_fork_strip = repo.verify(branch="main", permutations=3)
            self.assertFalse(v_fork_strip.ok)
            self.assertFalse(v_fork_strip.zero_tombstone_leak_ok)
            self.assertTrue(any("sec_alpha" in e and "feat" in e for e in v_fork_strip.errors))

            # Attack 3: Truncate tombstones.json to 0 bytes -> verify() MUST fail cleanly (not crash!)
            tomb_path.write_bytes(b"")
            v_trunc = repo.verify(branch="main", permutations=3)
            self.assertFalse(v_trunc.ok)
            self.assertFalse(v_trunc.zero_tombstone_leak_ok)
            self.assertTrue(any("tombstones" in e.lower() for e in v_trunc.errors))

            # Restore tombstones.json -> verify() passes cleanly again
            tomb_path.write_bytes(orig_tomb_bytes)
            self.assertTrue(repo.verify(branch="main", permutations=3).ok)

            # Attack 4: Delete an archived receipt referenced by WAL RECEIPT_ISSUED
            rcpt_alpha_path = Path(f_alpha.receipt_file)
            rcpt_beta_path = Path(f_beta.receipt_file)
            orig_alpha_bytes = rcpt_alpha_path.read_bytes()
            orig_beta_bytes = rcpt_beta_path.read_bytes()

            rcpt_alpha_path.unlink()
            v_missing_rcpt = repo.verify(branch="main", permutations=3)
            self.assertFalse(v_missing_rcpt.ok)
            self.assertFalse(v_missing_rcpt.receipts_ok)
            self.assertTrue(any("Missing archived receipt" in e and f_alpha.receipt_id in e for e in v_missing_rcpt.errors))

            # Attack 5: Swap archived receipt A's file contents with valid receipt B from the same repo!
            rcpt_alpha_path.write_bytes(orig_beta_bytes)
            v_swapped_rcpt = repo.verify(branch="main", permutations=3)
            self.assertFalse(v_swapped_rcpt.ok)
            self.assertFalse(v_swapped_rcpt.receipts_ok)
            self.assertTrue(any(f_alpha.receipt_id in e for e in v_swapped_rcpt.errors))

            # Restore archived receipt A -> passes both default verify and explicit archived-path verify!
            rcpt_alpha_path.write_bytes(orig_alpha_bytes)
            self.assertTrue(repo.verify(branch="main", permutations=3).ok)
            self.assertTrue(repo.verify(branch="main", receipt_path=rcpt_alpha_path, permutations=3).ok)

    def test_05_ascii_control_chars_rejected_in_reason_create_and_verify(self) -> None:
        with tempfile.TemporaryDirectory(prefix="jit_v033_reason_") as tmp:
            jit_dir = Path(tmp) / ".jit"
            repo = JitRepo.init(jit_dir)
            repo.commit("Fact one F-1001.", item_id="f_1")
            repo.commit("Fact two F-2002.", item_id="f_2")
            repo.commit("Fact three F-3003.", item_id="f_3")

            bad_reasons = (
                "line1\nline2",
                "cr\rinjection",
                "tab\tchar",
                "nul\x00byte",
                "unit\x1fsep",
                "   ",
                "",
            )
            for bad in bad_reasons:
                with self.assertRaises(ValueError, msg=f"forget accepted bad reason {bad!r}"):
                    repo.forget("f_1", reason=bad)
                with self.assertRaises(ValueError, msg=f"forget_batch accepted bad reason {bad!r}"):
                    repo.forget_batch(["f_1", "f_2"], reason=bad)

            # Repo state must be completely untouched after rejected bad reasons
            self.assertEqual(repo.status().fact_count, 3)

            # Produce a legitimate receipt first, then craft cryptographically valid Ed25519-signed
            # receipts containing ASCII control chars in `reason` and confirm verifier rejects ALL!
            good_fres = repo.forget("f_3", reason="valid_reason_ok")
            seed32, pub32 = jit_crypto.load_ed25519_keypair(repo.paths.keys_dir)

            # sign_deletion_receipt itself rejects control chars
            for bad in ("a\nb", "a\rb", "a\tb", "a\x00b"):
                with self.assertRaises(ValueError):
                    jit_crypto.sign_deletion_receipt(
                        seed32,
                        pub32,
                        receipt_id="rcpt_bad_sign",
                        repo_id=repo.repo_id,
                        branch="main",
                        root_item_id="f_3",
                        excised_ids=["f_3"],
                        cascade=True,
                        cascade_descendants=[],
                        excised_content_sha256=list(good_fres.receipt["excised_content_sha256"]),
                        reason=bad,
                        issued_at_utc=jit_crypto.utc_now_iso(),
                        pre_serve_digest=good_fres.pre_serve_digest,
                        post_serve_digest=good_fres.post_serve_digest,
                        pre_memory_digest=good_fres.pre_memory_digest,
                        post_memory_digest=good_fres.post_memory_digest,
                        surviving_fact_count=2,
                        surviving_rule_count=0,
                        hot_eq_cold_verified=True,
                        del_sha_zero=True,
                        sticky_cstar_locked=True,
                        wal_seq=1,
                        wal_tip_hash="a" * 64,
                        splice_merkle_proof=None,
                    )

            # Even a genuinely Ed25519-signed receipt with ASCII control chars in `reason` MUST FAIL verify!
            for bad in ("gdpr\nerasure", "gdpr\rerasure", "gdpr\terasure", "gdpr\x00erasure", "gdpr\x1ferasure"):
                signed_body = {
                    "schema_version": DELETION_RECEIPT_SCHEMA_V1,
                    "domain_tag": DELETION_RECEIPT_DOMAIN_TAG_V1,
                    "receipt_id": "rcpt_ctrl_crafted",
                    "repo_id": repo.repo_id,
                    "branch": "main",
                    "root_item_id": "f_3",
                    "excised_ids": ["f_3"],
                    "cascade": True,
                    "cascade_descendants": [],
                    "excised_content_sha256": list(good_fres.receipt["excised_content_sha256"]),
                    "reason": bad,
                    "issued_at_utc": jit_crypto.utc_now_iso(),
                    "pre_serve_digest": good_fres.pre_serve_digest,
                    "post_serve_digest": good_fres.post_serve_digest,
                    "pre_memory_digest": good_fres.pre_memory_digest,
                    "post_memory_digest": good_fres.post_memory_digest,
                    "surviving_fact_count": 2,
                    "surviving_rule_count": 0,
                    "hot_eq_cold_verified": True,
                    "del_sha_zero": True,
                    "sticky_cstar_locked": True,
                    "wal_seq": 1,
                    "wal_tip_hash": "a" * 64,
                    "issuer_public_key": pub32.hex(),
                }
                msg = jit_crypto._receipt_signing_bytes(signed_body, DELETION_RECEIPT_DOMAIN_TAG_V1)
                crafted = copy.deepcopy(signed_body)
                crafted["signature_hex"] = ed25519_sign(seed32, msg).hex()
                crafted["external_witness"] = None

                ok_c, errs_c = verify_deletion_receipt(crafted, expected_public_key=repo.issuer_public_key_hex)
                self.assertFalse(ok_c, f"Verifier unexpectedly ACCEPTED control-char reason {bad!r}!")
                self.assertTrue(any("control" in e.lower() for e in errs_c))

            self.assertTrue(repo.verify(permutations=3).ok)

    def test_06_posix_write_key_file_no_double_close_and_dir_fsync(self) -> None:
        with tempfile.TemporaryDirectory(prefix="jit_v033_posix_fd_") as tmp:
            target = Path(tmp) / "issuer_ed25519.key"

            class _FakeFile(io.BytesIO):
                def __init__(self, *, fail_write: bool = False) -> None:
                    super().__init__()
                    self._fail_write = fail_write
                    self.was_closed = False

                def fileno(self) -> int:
                    return 42

                def write(self, b: Any) -> int:
                    if self._fail_write:
                        raise OSError("simulated write failure after fdopen")
                    return super().write(b)

                def close(self) -> None:
                    self.was_closed = True
                    super().close()

            # Case 1: Normal POSIX write -> single close via context manager + _fsync_dir_posix after os.replace
            events: List[str] = []
            fake_ok = _FakeFile(fail_write=False)

            def _rec_replace(src: str, dst: str) -> None:
                events.append("replace")

            def _rec_fsync_dir(d: Path) -> None:
                events.append(f"fsync_dir:{d.name}")

            with (
                mock.patch.object(jit_crypto.os, "name", "posix"),
                mock.patch.object(jit_crypto.os, "open", return_value=42),
                mock.patch.object(jit_crypto.os, "fdopen", return_value=fake_ok),
                mock.patch.object(jit_crypto.os, "fsync"),
                mock.patch.object(jit_crypto.os, "chmod"),
                mock.patch.object(jit_crypto.os, "replace", side_effect=_rec_replace),
                mock.patch.object(jit_crypto.os, "close") as mock_close,
                mock.patch.object(jit_crypto, "_fsync_dir_posix", side_effect=_rec_fsync_dir),
            ):
                jit_crypto._write_key_file(target, b"deadbeef\n", restrict_mode=True)

            self.assertTrue(fake_ok.was_closed)
            mock_close.assert_not_called()
            self.assertEqual(events, ["replace", f"fsync_dir:{target.parent.name}"])

            # Case 2: Write error AFTER fdopen succeeds -> ZERO double-close via os.close(fd)!
            fake_fail = _FakeFile(fail_write=True)
            with (
                mock.patch.object(jit_crypto.os, "name", "posix"),
                mock.patch.object(jit_crypto.os, "open", return_value=42),
                mock.patch.object(jit_crypto.os, "fdopen", return_value=fake_fail),
                mock.patch.object(jit_crypto.os, "close") as mock_close_fail,
            ):
                with self.assertRaises(OSError):
                    jit_crypto._write_key_file(target, b"deadbeef\n", restrict_mode=True)

            self.assertTrue(fake_fail.was_closed)
            mock_close_fail.assert_not_called()

            # Case 3: os.fdopen itself raises -> os.close(fd) called exactly ONCE (zero fd leak)
            with (
                mock.patch.object(jit_crypto.os, "name", "posix"),
                mock.patch.object(jit_crypto.os, "open", return_value=42),
                mock.patch.object(jit_crypto.os, "fdopen", side_effect=OSError("fdopen failed")),
                mock.patch.object(jit_crypto.os, "close") as mock_close_fdopen_err,
            ):
                with self.assertRaises(OSError):
                    jit_crypto._write_key_file(target, b"deadbeef\n", restrict_mode=True)

            mock_close_fdopen_err.assert_called_once_with(42)

    def test_07_apache_notice_packaging_readme_and_zero_asserts(self) -> None:
        root = Path(__file__).resolve().parent.parent

        # 1) Apache-2.0 NOTICE exists and contains required attribution
        notice_path = root / "NOTICE"
        self.assertTrue(notice_path.is_file(), "Missing Apache-2.0 NOTICE file.")
        notice_text = notice_path.read_text(encoding="utf-8")
        self.assertGreater(len(notice_text.strip()), 50)
        self.assertIn("Apache License, Version 2.0", notice_text)
        self.assertIn("Jubilee Cert", notice_text)
        self.assertIn("Jellyball LLC", notice_text)
        self.assertIn("Thaddeus Holston", notice_text)
        self.assertIn("https://github.com/jubileecert/jubilee-git", notice_text)

        # 2) pyproject.toml version, license-files, and jubilee-ai>=10.3.3
        raw_toml = (root / "pyproject.toml").read_text(encoding="utf-8")
        if tomllib is not None:
            proj = tomllib.loads(raw_toml)["project"]
            self.assertEqual(proj["version"], "0.3.3")
            self.assertEqual(jubilee_git.__version__, "0.3.3")
            self.assertEqual(proj["license-files"], ["LICENSE", "NOTICE"])
            self.assertIn("jubilee-ai>=10.3.3", proj["dependencies"])
        else:
            self.assertIn('version = "0.3.3"', raw_toml)
            self.assertIn('license-files = ["LICENSE", "NOTICE"]', raw_toml)
            self.assertIn('"jubilee-ai>=10.3.3"', raw_toml)

        # 3) README.md sync: rebuilt 9,992 bytes WASM + self-hosted witness placeholder
        readme_text = (root / "README.md").read_text(encoding="utf-8")
        self.assertIn("9,992 bytes", readme_text)
        self.assertIn("9.76 KiB", readme_text)
        self.assertIn("https://witness.example.com/api/v4/anchor", readme_text)
        self.assertNotIn("--witness-url https://jubileecert.com", readme_text)

        # 4) ZERO AST assert statements across src/jubilee_git/
        src_dir = root / "src" / "jubilee_git"
        for py_path in sorted(src_dir.glob("*.py")):
            tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
            asserts = [n for n in ast.walk(tree) if isinstance(n, ast.Assert)]
            self.assertEqual(asserts, [], f"Forbidden AST assert found in {py_path.name}: {asserts}")


if __name__ == "__main__":
    unittest.main(verbosity=2)

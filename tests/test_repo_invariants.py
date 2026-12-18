"""Core invariants test suite for `jubilee-git`:
  - Zero `assert` statements across all library modules (`python -O -B` safe) + IP boundary hygiene.
  - 20/20 random k! permutation `Hot == Cold` (`DelSHA == 0`) + disk reload persistence.
  - Strict `D_audit ->> D_serve` separation (zero tombstones or deleted parents in `branches/*.json`).
  - Provenance DAG cascade excision (facts + derived rules) & Sticky C* anti-resurrection
    (same-ID, alias/new-ID duplicate content, homoglyph-obfuscated duplicate, tainted descendants).
  - Homoglyph + invisible-filler retrieval + clean OOD abstention + always-active standing rules.
  - Multi-branch zero-cross-bleed isolation + inherited tombstones + `--all-branches` forget.
  - Dense embeddings & deterministic char-ngram fallback + WAL hash-chain tamper detection.
"""

from __future__ import annotations

import ast
import json
import random
import tempfile
import unittest
from pathlib import Path

import numpy as np

from jubilee_ai.hybrid_memory import TwoWorldHybridMemory

from jubilee_git import (
    JitBranchError,
    JitDuplicateItemError,
    JitNotFoundError,
    JitRepo,
    JitStickyBlockedError,
    char_ngram_embedding,
)
from jubilee_git.storage import read_branch_serve


class TestRepoInvariants(unittest.TestCase):
    def test_01_zero_asserts_and_clean_ip_boundaries(self) -> None:
        src_root = Path(__file__).resolve().parent.parent / "src" / "jubilee_git"
        py_files = sorted(src_root.glob("*.py"))
        self.assertGreaterEqual(len(py_files), 8)
        forbidden_tokens = (
            "v11_omniscale_10t_mining",
            "day6_kill_bars",
            "jubilee_glasswing_v1",
        )
        for p in py_files:
            text = p.read_text(encoding="utf-8")
            tree = ast.parse(text, filename=str(p))
            asserts = [n for n in ast.walk(tree) if isinstance(n, ast.Assert)]
            self.assertEqual(asserts, [], f"Forbidden assert statement found in {p.name}: {asserts}")
            for tok in forbidden_tokens:
                self.assertNotIn(tok, text, f"Forbidden private reference {tok!r} in {p.name}")

    def test_02_hot_eq_cold_20_k_permutations_and_crash_reload(self) -> None:
        rng = np.random.default_rng(20261218)
        dim = 64
        with tempfile.TemporaryDirectory(prefix="jit_perm_") as tmp:
            jit_dir = Path(tmp) / ".jit"
            repo = JitRepo.init(jit_dir)

            # Enroll 30 facts with dense embeddings + 3 standing rules
            items = []
            for i in range(30):
                fid = f"item_{i:02d}"
                txt = f"Service svc-{i:04d}-alpha stores vault VLT-{i:04d} in zone eu-{i % 4}."
                vec = rng.normal(size=dim)
                items.append((fid, txt, vec))
                repo.commit(txt, item_id=fid, source=f"doc://{fid}", embedding=vec)

            repo.commit("Rule Beta", item_id="rule_b", is_rule=True, priority=2)
            repo.commit("Rule Alpha", item_id="rule_a", is_rule=True, priority=1)
            repo.commit("Rule Alpha-2", item_id="rule_a2", is_rule=True, priority=1)

            # Excising 10 items via hot_excise
            deleted_ids = {f"item_{i:02d}" for i in range(0, 30, 3)}
            for did in sorted(deleted_ids):
                fres = repo.forget(did, reason="test_excise")
                self.assertTrue(fres.hot_eq_cold_verified)
                self.assertTrue(fres.sticky_cstar_locked)

            # 1) Live verify across 20 random k! permutations
            vres_hot = repo.verify(permutations=20)
            self.assertTrue(vres_hot.ok, f"Verify failed: {vres_hot.errors}")
            self.assertTrue(vres_hot.hot_eq_cold_ok)
            self.assertTrue(vres_hot.del_sha_zero)
            self.assertEqual(vres_hot.permutations_tested, 20)
            self.assertTrue(vres_hot.zero_tombstone_leak_ok)
            self.assertTrue(vres_hot.wal_ok)
            self.assertTrue(vres_hot.receipts_ok)
            self.assertEqual(vres_hot.receipts_checked, len(deleted_ids))

            # 2) Simulate crash / fresh process reload from disk
            reloaded = JitRepo.open(jit_dir)
            st_reloaded = reloaded.status()
            self.assertEqual(st_reloaded.serve_digest, vres_hot.serve_digest)
            self.assertEqual(st_reloaded.memory_digest, vres_hot.memory_digest)
            self.assertEqual(st_reloaded.fact_count, 20)
            self.assertEqual(st_reloaded.dense_fact_count, 20)
            self.assertEqual(st_reloaded.rule_count, 3)

            # 3) Pure D_serve TwoWorldHybridMemory load vs 20 independent cold k! builds
            pure_mem = reloaded.load_branch_memory("main")
            self.assertEqual(pure_mem.canonical_digest(), vres_hot.memory_digest)

            survivors = [it for it in items if it[0] not in deleted_ids]
            prng = random.Random(999)
            for _ in range(20):
                perm = list(survivors)
                prng.shuffle(perm)
                cold = TwoWorldHybridMemory(dim_e=dim, bm25_ood_threshold=0.0, dense_ood_threshold=0.50)
                for fid, txt, vec in perm:
                    self.assertTrue(cold.enroll_fact(fid, txt, embedding=vec, answer=txt))
                self.assertEqual(cold.canonical_digest(), vres_hot.memory_digest)
                self.assertEqual(cold.canonical_digest(), pure_mem.canonical_digest())

            # 4) Verify D_serve JSON contains ZERO tombstones or audit history
            raw_branch_text = (jit_dir / "serve" / "branches" / "main.json").read_text(encoding="utf-8")
            for did in deleted_ids:
                self.assertNotIn(did, raw_branch_text)
            self.assertNotIn("tombstone", raw_branch_text.lower())

    def test_03_cascade_dag_and_sticky_cstar_anti_resurrection(self) -> None:
        with tempfile.TemporaryDirectory(prefix="jit_dag_") as tmp:
            repo = JitRepo.init(Path(tmp) / ".jit")

            secret_txt = "Confidential client key for Acme Corp: ACME-8821-ZETA."
            repo.commit(secret_txt, item_id="secret_root", source="chat://1")
            repo.commit("Note A derived from root", item_id="child_a", parents=("secret_root",))
            repo.commit("Note B derived from root", item_id="child_b", parents=("secret_root",))
            repo.commit("Diamond merge note", item_id="grandchild_diamond", parents=("child_a", "child_b"))
            repo.commit("Derived standing rule", item_id="rule_derived", parents=("child_a",), is_rule=True, priority=1)
            repo.commit("Unrelated surviving fact", item_id="survivor_1")

            fres = repo.forget("secret_root", cascade=True, reason="gdpr_erasure")
            self.assertEqual(
                set(fres.excised_ids),
                {"secret_root", "child_a", "child_b", "grandchild_diamond", "rule_derived"},
            )
            self.assertEqual(
                set(fres.cascade_descendants),
                {"child_a", "child_b", "grandchild_diamond", "rule_derived"},
            )
            self.assertEqual(repo.status().fact_count, 1)
            self.assertEqual(repo.status().rule_count, 0)

            # Attack 1: Same-ID re-commit blocked
            with self.assertRaises(JitStickyBlockedError) as ctx1:
                repo.commit("Completely new text", item_id="secret_root")
            self.assertEqual(ctx1.exception.reason, "REJECT_TOMBSTONED_ITEM_ID")

            # Attack 2: Same-ID re-commit of cascade descendant blocked
            with self.assertRaises(JitStickyBlockedError) as ctx2:
                repo.commit("Completely new text", item_id="grandchild_diamond")
            self.assertEqual(ctx2.exception.reason, "REJECT_TOMBSTONED_ITEM_ID")

            # Attack 3: Brand-new alias ID with identical secret content blocked
            with self.assertRaises(JitStickyBlockedError) as ctx3:
                repo.commit(secret_txt, item_id="backup_alias_99")
            self.assertEqual(ctx3.exception.reason, "REJECT_TOMBSTONED_CONTENT")

            # Attack 4: Brand-new alias ID with Cyrillic homoglyph + U+3164 invisible filler + case/space obfuscation!
            obfuscated_secret = "  c\u043enfidenti\u0430l   client\u3164 key for  \u0410cme Corp: ACME-8821-ZETA.  "
            with self.assertRaises(JitStickyBlockedError) as ctx4:
                repo.commit(obfuscated_secret, item_id="sneaky_homoglyph_copy")
            self.assertEqual(ctx4.exception.reason, "REJECT_TOMBSTONED_CONTENT")

            # Attack 5: Tainted-descendant referencing deleted root OR deleted cascade child blocked
            with self.assertRaises(JitStickyBlockedError) as ctx5:
                repo.commit("Fresh note linked to deleted root", item_id="tainted_1", parents=("secret_root",))
            self.assertEqual(ctx5.exception.reason, "REJECT_TAINTED_PARENT")

            with self.assertRaises(JitStickyBlockedError) as ctx6:
                repo.commit("Fresh note linked to deleted child", item_id="tainted_2", parents=("child_b",))
            self.assertEqual(ctx6.exception.reason, "REJECT_TAINTED_PARENT")

            # Active duplicate item_id rejected cleanly
            with self.assertRaises(JitDuplicateItemError):
                repo.commit("Duplicate survivor text", item_id="survivor_1")

            # Missing non-tombstoned parent rejected cleanly
            with self.assertRaises(JitNotFoundError):
                repo.commit("Orphan note", item_id="orphan_1", parents=("never_existed",))

            self.assertTrue(repo.verify(permutations=10).ok)

    def test_04_no_cascade_strips_excised_parent_from_d_serve(self) -> None:
        with tempfile.TemporaryDirectory(prefix="jit_nocascade_") as tmp:
            repo = JitRepo.init(Path(tmp) / ".jit")
            repo.commit("Parent fact alpha", item_id="p_1")
            repo.commit("Child fact beta", item_id="c_1", parents=("p_1",))

            fres = repo.forget("p_1", cascade=False, reason="single_node_only")
            self.assertEqual(fres.excised_ids, ("p_1",))
            self.assertEqual(fres.cascade_descendants, ())

            branch_data = read_branch_serve(repo.paths, "main")
            self.assertEqual(len(branch_data["facts"]), 1)
            self.assertEqual(branch_data["facts"][0]["item_id"], "c_1")
            self.assertEqual(branch_data["facts"][0]["parents"], [])
            self.assertTrue(repo.verify(permutations=5).ok)

    def test_05_homoglyph_retrieval_ood_abstention_and_standing_rules(self) -> None:
        with tempfile.TemporaryDirectory(prefix="jit_query_") as tmp:
            repo = JitRepo.init(Path(tmp) / ".jit")
            for i in range(15):
                repo.commit(
                    f"Enterprise service svc-{i:04d}-bravo uses primary vault VLT-{i:04d}.",
                    item_id=f"svc_{i:02d}",
                    source=f"ops://svc-{i:04d}",
                )

            # Commit rules out of priority order to verify canonical (priority, item_id) sort
            repo.commit("Rule priority 5", item_id="r_p5", is_rule=True, priority=5)
            repo.commit("Rule priority 1b", item_id="r_p1_b", is_rule=True, priority=1)
            repo.commit("Rule priority 1a", item_id="r_p1_a", is_rule=True, priority=1)

            # 1) Cyrillic homoglyphs + U+3164 invisible filler retrieves #1 cleanly
            q_obf = repo.query("primary vault for service s\u3164v\u0441-0007-br\u0430v\u043e", top_k=3)
            self.assertGreaterEqual(len(q_obf.facts), 1)
            self.assertEqual(q_obf.facts[0].item_id, "svc_07")
            self.assertEqual(
                [r.item_id for r in q_obf.active_rules],
                ["r_p1_a", "r_p1_b", "r_p5"],
            )

            # 2) OOD abstention: missing structured ID abstains cleanly despite matching boilerplate words
            q_missing_id = repo.query("primary vault for enterprise service svc-9500-omega", top_k=5)
            self.assertEqual(q_missing_id.facts, ())
            # Standing rules STILL never drop out on OOD queries!
            self.assertEqual(len(q_missing_id.active_rules), 3)

            # 3) OOD abstention: completely unrelated query
            q_unrelated = repo.query("quantum flamingo zeppelin recipe", top_k=5)
            self.assertEqual(q_unrelated.facts, ())
            self.assertEqual(len(q_unrelated.active_rules), 3)

            # 4) include_rules=False omits rules
            q_no_rules = repo.query("svc-0007-bravo", top_k=2, include_rules=False)
            self.assertEqual(q_no_rules.active_rules, ())
            self.assertEqual(q_no_rules.facts[0].item_id, "svc_07")

    def test_06_multi_branch_zero_cross_bleed_and_all_branches_forget(self) -> None:
        with tempfile.TemporaryDirectory(prefix="jit_branch_") as tmp:
            repo = JitRepo.init(Path(tmp) / ".jit")
            repo.commit("Shared baseline fact base-0001-x", item_id="base_1")
            repo.commit("Shared secret token SEC-4411-X", item_id="shared_secret")
            repo.commit("Baseline rule", item_id="rule_base", is_rule=True, priority=1)
            main_digest_before = repo.status(branch="main").serve_digest

            # Create isolated branch `exp`
            repo.branch_create("exp")
            repo.checkout("exp")
            self.assertEqual(repo.active_branch(), "exp")

            repo.commit("Experiment-only fact exp-9999-z", item_id="exp_only")
            repo.commit("Experiment-only rule", item_id="rule_exp", is_rule=True, priority=2)
            repo.forget("base_1", reason="exp_cleanup")

            # Verify zero cross-bleed back into `main`!
            self.assertEqual(repo.status(branch="main").serve_digest, main_digest_before)
            main_q_exp = repo.query("exp-9999-z", branch="main")
            self.assertEqual(main_q_exp.facts, ())
            self.assertEqual([r.item_id for r in main_q_exp.active_rules], ["rule_base"])
            main_q_base = repo.query("base-0001-x", branch="main")
            self.assertEqual(main_q_base.facts[0].item_id, "base_1")

            # Verify `exp` has its own changes and passes full verify
            self.assertEqual(repo.query("base-0001-x", branch="exp").facts, ())
            self.assertEqual(repo.query("exp-9999-z", branch="exp").facts[0].item_id, "exp_only")
            self.assertTrue(repo.verify(branch="exp", permutations=5).ok)
            self.assertTrue(repo.verify(branch="main", permutations=5).ok)

            # Fork `exp_child` from `exp` -> inherits `exp`'s Sticky C* tombstones!
            repo.branch_create("exp_child", from_branch="exp")
            with self.assertRaises(JitStickyBlockedError):
                repo.commit("Shared baseline fact base-0001-x", item_id="reincarnate_base", branch="exp_child")

            # `--all-branches` forget excises `shared_secret` from EVERY branch
            res_all = repo.forget("shared_secret", all_branches=True, reason="global_compliance_erasure")
            self.assertEqual(len(res_all.extra_branch_receipts), 2)
            for br in ("main", "exp", "exp_child"):
                self.assertEqual(repo.query("SEC-4411-X", branch=br).facts, ())
                self.assertTrue(repo.verify(branch=br, permutations=5).ok)
                with self.assertRaises(JitStickyBlockedError):
                    repo.commit("Shared secret token SEC-4411-X", item_id=f"zombie_{br}", branch=br)

            # Invalid branch names rejected fail-closed
            for bad in ("../escape", "a/b", "CON", ".hidden", ""):
                with self.assertRaises(JitBranchError):
                    repo.branch_create(bad)

    def test_07_char_ngram_dense_fallback_and_wal_tamper_detection(self) -> None:
        with tempfile.TemporaryDirectory(prefix="jit_dense_") as tmp:
            jit_dir = Path(tmp) / ".jit"
            repo = JitRepo.init(jit_dir)

            # Deterministic char-ngram embedding produces identical vectors across calls
            v1 = char_ngram_embedding("Kubernetes ingress gateway configuration")
            v2 = char_ngram_embedding("Kubernetes ingress gateway configuration")
            np.testing.assert_array_equal(v1, v2)

            repo.commit(
                "Kubernetes ingress gateway routes TLS traffic on port 8443.",
                item_id="k8s_ingress",
                use_char_ngram_fallback=True,
            )
            repo.commit(
                "PostgreSQL replication uses streaming WAL archival to S3.",
                item_id="pg_wal",
                use_char_ngram_fallback=True,
            )
            q = repo.query("kubernetes ingress tls port 8443", use_char_ngram_fallback=True, top_k=2)
            self.assertGreaterEqual(len(q.facts), 1)
            self.assertEqual(q.facts[0].item_id, "k8s_ingress")
            self.assertTrue(repo.verify(permutations=5).ok)

            # Tamper with 1 field in WAL -> verify() MUST fail closed!
            wal_path = jit_dir / "audit" / "wal.jsonl"
            lines = wal_path.read_text(encoding="utf-8").splitlines()
            first = json.loads(lines[0])
            first["source_uri"] = "jit://tampered"
            lines[0] = json.dumps(first, sort_keys=True, separators=(",", ":"))
            wal_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

            vres_bad = repo.verify(permutations=3)
            self.assertFalse(vres_bad.ok)
            self.assertFalse(vres_bad.wal_ok)
            self.assertGreater(len(vres_bad.errors), 0)


if __name__ == "__main__":
    unittest.main()

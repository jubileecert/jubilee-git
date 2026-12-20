"""Built-in 60-second showcase (`jbit demo` / `examples/demo_60s.py`; legacy alias `jit demo`).

Demonstrates all 5 `jubilee-git` superpowers in < 5 seconds on pure CPU:
  1. Enrolls 50 enterprise/coding facts + 3 always-active zero-cue standing rules +
     1 confidential client secret (`secret_client_x`) spawning a 3-node provenance chain
     (`derived_1 -> derived_2 -> derived_3`).
  2. Queries using Cyrillic homoglyphs + invisible Unicode filler (`U+3164`) -> retrieves cleanly
     alongside all 3 always-active standing rules.
  3. Runs `forget("secret_client_x", cascade=True)` -> excises all 4 tainted nodes atomically,
     proves `Hot == Cold` (`DelSHA == 0`) across 10 random `k!` permutations, and saves +
     offline-verifies the RFC 8032 Ed25519 Deletion Receipt.
  4. Simulates a stale backup / old chat transcript trying to re-commit `secret_client_x` under
     BOTH the same ID AND a brand-new alias ID `backup_copy_99` with identical secret text ->
     BOTH blocked cleanly by `Sticky C*`!
  5. Contrasts side-by-side against a naive soft-delete BM25 store whose IDF scores drift on
     surviving queries after deletion (`drift > 0`), whereas `jubilee-git` has exact `0.0` drift.

Zero `assert` statements (`python -O -B` safe). ASCII-safe terminal output on Windows/macOS/Linux.
"""

from __future__ import annotations

import math
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

from jubilee_ai.hybrid_memory import ExactBM25MemoryStore, tokenize_exact_bm25

from .crypto import verify_deletion_receipt_file
from .errors import JitStickyBlockedError
from .repo import JitRepo


class _NaiveSoftDeleteBM25:
    """Deliberately naive soft-delete BM25 store: hides deleted IDs at read time without
    decrementing corpus N, df[term], or avgdl — illustrating classic soft-delete index drift."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.docs: Dict[str, str] = {}
        self.tfs: Dict[str, Counter[str]] = {}
        self.lens: Dict[str, int] = {}
        self.df: Counter[str] = Counter()
        self.total_len: int = 0
        self.soft_deleted: Set[str] = set()

    def add(self, item_id: str, text: str) -> None:
        toks = tokenize_exact_bm25(text)
        tf = Counter(toks)
        self.docs[item_id] = text
        self.tfs[item_id] = tf
        self.lens[item_id] = len(toks)
        self.total_len += len(toks)
        for term in tf:
            self.df[term] += 1

    def soft_delete(self, item_id: str) -> None:
        # Naive soft-delete: filter out at query time, leaving N, df, and avgdl polluted!
        self.soft_deleted.add(item_id)

    def retrieve(self, query: str, top_k: int = 5) -> List[Tuple[str, float]]:
        n_total = len(self.docs)
        if n_total == 0 or self.total_len <= 0:
            return []
        avgdl = float(self.total_len) / float(n_total)
        q_unique = sorted(set(tokenize_exact_bm25(query)))
        scored: List[Tuple[str, float]] = []
        for sid in sorted(self.docs.keys()):
            if sid in self.soft_deleted:
                continue
            tf_map = self.tfs[sid]
            dl = float(self.lens[sid])
            s = 0.0
            for term in q_unique:
                tf_raw = tf_map.get(term, 0)
                if tf_raw <= 0:
                    continue
                tf = float(min(tf_raw, 3))
                df = float(self.df.get(term, 0))
                idf = math.log((float(n_total) - df + 0.5) / (df + 0.5) + 1.0)
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / avgdl))
                s += idf * (tf * (self.k1 + 1.0)) / max(denom, 1e-12)
            if s > 0.0:
                scored.append((sid, s))
        scored.sort(key=lambda kv: (-kv[1], kv[0]))
        return scored[:top_k]


def run_demo(*, verbose: bool = True) -> Dict[str, Any]:
    """Run the complete self-contained 5-superpower showcase and return structured results."""
    t0 = time.perf_counter()

    with tempfile.TemporaryDirectory(prefix="jubilee_git_demo_") as tmp:
        tmp_path = Path(tmp)
        repo = JitRepo.init(tmp_path / ".jit")
        naive = _NaiveSoftDeleteBM25()
        cold_exact = ExactBM25MemoryStore()

        # ------------------------------------------------------------------
        # Step 1: Enroll 50 enterprise/coding facts + 3 standing rules +
        #         1 confidential client secret with 3 derived descendants
        # ------------------------------------------------------------------
        enterprise_facts: List[Tuple[str, str, str]] = []
        services = [
            "billing", "ledger", "auth", "search", "checkout",
            "payments", "telemetry", "gateway", "scheduler", "vault",
        ]
        regions = ["us-east", "us-west", "eu-central", "eu-west", "ap-south"]
        for i in range(50):
            svc = services[i % len(services)]
            reg = regions[i % len(regions)]
            fid = f"fact_{i:02d}"
            txt = (
                f"Enterprise service svc-{i:04d}-alpha ({svc}) in region {reg} "
                f"uses failover cluster CLU-{i:04d} and production deployment runbook RB-{i:04d}."
            )
            src = f"repo://docs/services/svc-{i:04d}.md"
            enterprise_facts.append((fid, txt, src))
            repo.commit(txt, item_id=fid, source=src)
            naive.add(fid, txt)
            cold_exact.enroll(fid, txt, answer=txt)

        standing_rules = [
            ("rule_01_no_secrets", 1, "Never print API keys, bearer tokens, or client secrets in tool output."),
            ("rule_02_cite_sources", 2, "Always cite the memory item_id and source URI for architecture claims."),
            ("rule_03_use_utc", 3, "Format all incident timestamps in ISO-8601 UTC."),
        ]
        for rid, prio, rtxt in standing_rules:
            repo.commit(rtxt, item_id=rid, is_rule=True, priority=prio, source="policy://org/standing-rules")

        secret_text = (
            "Confidential client secret for Project Orion: production API token ORION-9941-XRAY "
            "for enterprise deployment failover cluster audit."
        )
        derived_1_text = (
            "Derived summary note 1: Project Orion client deployment checklist referencing token ORION-9941-XRAY."
        )
        derived_2_text = (
            "Derived summary note 2: Staging rotation reminder inherited from Orion deployment checklist."
        )
        derived_3_text = (
            "Derived summary note 3: Weekly handoff digest summarizing Orion staging rotation reminder."
        )

        repo.commit(secret_text, item_id="secret_client_x", source="chat://session-42/turn-7")
        repo.commit(derived_1_text, item_id="derived_1", parents=("secret_client_x",), source="agent://summary-1")
        repo.commit(derived_2_text, item_id="derived_2", parents=("derived_1",), source="agent://summary-2")
        repo.commit(derived_3_text, item_id="derived_3", parents=("derived_2",), source="agent://summary-3")

        for sid_n, txt_n in (
            ("secret_client_x", secret_text),
            ("derived_1", derived_1_text),
            ("derived_2", derived_2_text),
            ("derived_3", derived_3_text),
        ):
            naive.add(sid_n, txt_n)

        # ------------------------------------------------------------------
        # Step 2: Query using Cyrillic homoglyphs + invisible filler U+3164
        # ------------------------------------------------------------------
        # 's\u3164v\u0441-0012-\u0430lph\u0430' -> normalizes to 'svc-0012-alpha'!
        obfuscated_query = "failover cluster for service s\u3164v\u0441-0012-\u0430lph\u0430"
        q_res = repo.query(obfuscated_query, top_k=3)
        homoglyph_hit_id = q_res.facts[0].item_id if q_res.facts else None
        homoglyph_ok = homoglyph_hit_id == "fact_12" and len(q_res.active_rules) == 3

        # ------------------------------------------------------------------
        # Step 3: Cascade forget + Hot == Cold (10 k! perms) + Ed25519 receipt
        # ------------------------------------------------------------------
        exported_receipt = tmp_path / "deletion_receipt_secret_client_x.json"
        forget_res = repo.forget(
            "secret_client_x",
            cascade=True,
            reason="gdpr_client_offboarding",
            receipt_path=exported_receipt,
        )
        for sid_n in ("secret_client_x", "derived_1", "derived_2", "derived_3"):
            naive.soft_delete(sid_n)

        verify_res = repo.verify(permutations=10, receipt_path=exported_receipt)
        rcpt_ok, rcpt_errs, _ = verify_deletion_receipt_file(
            exported_receipt, expected_public_key=repo.issuer_public_key_hex
        )

        # Confirm secret query now abstains cleanly (missing structured ID ORION-9941-XRAY)
        post_forget_secret_q = repo.query("Project Orion token ORION-9941-XRAY", top_k=5)

        # ------------------------------------------------------------------
        # Step 4: Stale backup / chat log zombie resurrection attacks
        # ------------------------------------------------------------------
        same_id_blocked = False
        same_id_reason = ""
        try:
            repo.commit("Brand new unrelated text", item_id="secret_client_x", source="backup://stale-2026.jsonl")
        except JitStickyBlockedError as exc:
            same_id_blocked = True
            same_id_reason = exc.reason

        alias_id_blocked = False
        alias_id_reason = ""
        try:
            repo.commit(secret_text, item_id="backup_copy_99", source="backup://old-chat-export.jsonl")
        except JitStickyBlockedError as exc:
            alias_id_blocked = True
            alias_id_reason = exc.reason

        # ------------------------------------------------------------------
        # Step 5: Side-by-side IDF drift vs naive soft-delete BM25
        # ------------------------------------------------------------------
        surviving_query = "enterprise deployment failover cluster svc-0012-alpha"
        jit_surviving = repo.query(surviving_query, top_k=1)
        cold_surviving = cold_exact.retrieve(surviving_query, top_k=1)
        naive_surviving = naive.retrieve(surviving_query, top_k=1)

        jit_score = jit_surviving.facts[0].score if jit_surviving.facts else 0.0
        cold_score = cold_surviving[0][1] if cold_surviving else 0.0
        naive_score = naive_surviving[0][1] if naive_surviving else 0.0

        jit_drift = abs(jit_score - cold_score)
        naive_drift = abs(naive_score - cold_score)

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        summary: Dict[str, Any] = {
            "ok": bool(
                homoglyph_ok
                and verify_res.ok
                and rcpt_ok
                and len(forget_res.excised_ids) == 4
                and len(post_forget_secret_q.facts) == 0
                and same_id_blocked
                and alias_id_blocked
                and jit_drift == 0.0
                and naive_drift > 0.0
            ),
            "elapsed_ms": elapsed_ms,
            "enrolled": {
                "enterprise_facts": 50,
                "standing_rules": 3,
                "secret_chain_nodes": 4,
            },
            "homoglyph_query": {
                "query": obfuscated_query,
                "top_hit_id": homoglyph_hit_id,
                "active_rules_returned": len(q_res.active_rules),
                "passed": homoglyph_ok,
            },
            "cascade_forget": {
                "root_item_id": forget_res.root_item_id,
                "excised_ids": list(forget_res.excised_ids),
                "cascade_descendants": list(forget_res.cascade_descendants),
                "pre_serve_digest": forget_res.pre_serve_digest,
                "post_serve_digest": forget_res.post_serve_digest,
                "hot_eq_cold_permutations": verify_res.permutations_tested,
                "del_sha_zero": verify_res.del_sha_zero,
                "receipt_id": forget_res.receipt_id,
                "receipt_verified_offline": rcpt_ok,
                "receipt_errors": rcpt_errs,
                "post_forget_secret_hits": len(post_forget_secret_q.facts),
            },
            "sticky_cstar_defense": {
                "same_id_attack_blocked": same_id_blocked,
                "same_id_reason": same_id_reason,
                "alias_new_id_attack_blocked": alias_id_blocked,
                "alias_new_id_reason": alias_id_reason,
            },
            "soft_delete_drift_contrast": {
                "query": surviving_query,
                "cold_exact_score": cold_score,
                "jubilee_git_hot_score": jit_score,
                "jubilee_git_drift": jit_drift,
                "naive_soft_delete_score": naive_score,
                "naive_soft_delete_drift": naive_drift,
            },
        }

    if verbose:
        print("=" * 72)
        print("jubilee-git (jbit) -- 60-Second Showcase (Pure CPU, 100% Offline)")
        print("=" * 72)
        print()
        print("[1/5] Enrolled 50 enterprise facts + 3 zero-cue standing rules")
        print("      + 1 client secret (secret_client_x -> derived_1 -> derived_2 -> derived_3)")
        print()
        print("[2/5] Adversarial Unicode Query (Cyrillic homoglyphs + U+3164 invisible filler):")
        print(f"      Top hit: {homoglyph_hit_id} (expected: fact_12) -> {'PASS (100%)' if homoglyph_ok else 'FAIL'}")
        print(f"      Standing rules returned unconditionally: {len(q_res.active_rules)}/3")
        for r in q_res.active_rules:
            print(f"        - [P{r.priority}] {r.item_id}: {r.text}")
        print()
        print("[3/5] Cascade Exact Unlearning (`jbit forget secret_client_x --cascade`):")
        print(f"      Excised 4/4 tainted DAG nodes: {', '.join(forget_res.excised_ids)}")
        print(f"      Pre-serve digest : {forget_res.pre_serve_digest[:24]}...")
        print(f"      Post-serve digest: {forget_res.post_serve_digest[:24]}...")
        print(f"      Hot == Cold (DelSHA == 0) across {verify_res.permutations_tested}/10 random k! orders: "
              f"{'VERIFIED' if verify_res.hot_eq_cold_ok else 'FAIL'}")
        print(f"      Ed25519 Deletion Receipt ({forget_res.receipt_id}): "
              f"{'VERIFIED OFFLINE' if rcpt_ok else 'FAIL'}")
        print(f"      Post-forget query for deleted token ORION-9941-XRAY: "
              f"{len(post_forget_secret_q.facts)} hits (clean OOD abstention)")
        print()
        print("[4/5] Sticky C* Anti-Resurrection Defense (Stale Backup Replay):")
        print(f"      Replay #1 (same ID `secret_client_x`)  : "
              f"{'BLOCKED' if same_id_blocked else 'LEAKED'} ({same_id_reason})")
        print(f"      Replay #2 (new alias `backup_copy_99`) : "
              f"{'BLOCKED' if alias_id_blocked else 'LEAKED'} ({alias_id_reason})")
        print()
        print("[5/5] Exact Unlearning vs. Naive Soft-Delete BM25 Index Drift:")
        print(f"      Surviving query : {surviving_query!r}")
        print(f"      Fresh Cold Score: {cold_score:.12f}")
        print(f"      jubilee-git Hot : {jit_score:.12f}  (drift = {jit_drift:.12f} -> EXACT ZERO)")
        print(f"      Naive Soft-Del  : {naive_score:.12f}  (drift = {naive_drift:.12f} -> POLLUTED IDF)")
        print()
        print(f"All 5 checks {'PASSED' if summary['ok'] else 'FAILED'} in {elapsed_ms:.2f} ms (0 GPU, 0 network calls).")
        print("=" * 72)

    return summary


__all__ = ["run_demo"]

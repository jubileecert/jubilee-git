"""Core `JitRepo` engine — Git for AI Agent Memory backed by Apache-2.0 `jubilee-ai`.

Wraps `TwoWorldHybridMemory`, `CStarTwoPhaseSemilattice`, and `jubilee_ai._ed25519` to provide:
  - Strict `D_audit ->> D_serve` on-disk separation (`.jit/audit/` vs `.jit/serve/`).
  - Exact `Hot == Cold` (`DelSHA == 0`) unlearning across all `k!` survivor insertion orders.
  - Provenance DAG tracking & transitive `--cascade` excision.
  - Permanent `Sticky C*` anti-resurrection blocking same-ID, alias/new-ID duplicate-content
    (even under homoglyph/zero-width obfuscation), and tainted-descendant commits.
  - Always-active standing zero-cue rules (`P`-lane registry) sorted canonically by `(priority, item_id)`.
  - Offline-verifiable RFC 8032 Ed25519 Deletion Receipts + optional zero-plaintext external witnessing.

Zero `assert` statements (`python -O -B` safe).
"""

from __future__ import annotations

import hashlib
import hmac
import inspect
import math
import os
import random
import re
import secrets
import threading
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple, Union

import numpy as np

from jubilee_ai.audit_ledger import (
    CStarTwoPhaseSemilattice,
    canonical_json_bytes,
    sha256_bytes,
)
from jubilee_ai.hybrid_memory import (
    ExactBM25MemoryStore,
    TwoWorldHybridMemory,
    _normalize_bm25_text,
)

try:
    from jubilee_ai.hybrid_memory import extract_structured_ids as _native_extract_structured_ids
except ImportError:
    _native_extract_structured_ids = None

_HAS_NATIVE_DUAL_RRF: bool = hasattr(TwoWorldHybridMemory, "retrieve_dual_rrf")
_BM25_HAS_STRUCTURED_ID_GUARD: bool = (
    "require_structured_id_hit" in inspect.signature(ExactBM25MemoryStore.retrieve).parameters
)
_COMPAT_IDENT_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-_./:=][a-z0-9]+)*")
_COMPAT_STRUCTURED_ID_RE = re.compile(r"(?=.*[a-z])(?=.*[0-9])[a-z0-9]+(?:[-_./:=][a-z0-9]+)+")


def _extract_structured_ids_compat(text: str) -> List[str]:
    if _native_extract_structured_ids is not None:
        return list(_native_extract_structured_ids(text))
    low = _normalize_bm25_text(text).lower()
    seen: Set[str] = set()
    out: List[str] = []
    for tok in _COMPAT_IDENT_TOKEN_RE.findall(low):
        if _COMPAT_STRUCTURED_ID_RE.fullmatch(tok) and tok not in seen:
            seen.add(tok)
            out.append(tok)
    return out


def _retrieve_bm25_compat(
    memory: TwoWorldHybridMemory,
    query_text: str,
    *,
    top_k: int,
    require_structured_id_hit: bool,
) -> List[Tuple[str, float, str]]:
    if _BM25_HAS_STRUCTURED_ID_GUARD:
        return memory.bm25.retrieve(
            query_text,
            top_k=top_k,
            require_structured_id_hit=require_structured_id_hit,
        )
    if require_structured_id_hit:
        sids_in_q = _extract_structured_ids_compat(query_text)
        if sids_in_q:
            with memory.bm25._lock:
                memory.bm25._sync_cstar_locked()
                if not any(memory.bm25._df.get(cid, 0) > 0 for cid in sids_in_q):
                    return []
    return memory.bm25.retrieve(query_text, top_k=top_k)


def _retrieve_dual_rrf_compat(
    memory: TwoWorldHybridMemory,
    query_text: str,
    *,
    query_embedding: np.ndarray,
    top_k: int,
    require_structured_id_hit: bool,
    use_margin_ood_gate: bool = True,
) -> List[Tuple[str, float, str, str]]:
    if _HAS_NATIVE_DUAL_RRF:
        return memory.retrieve_dual_rrf(
            query_text,
            query_embedding=query_embedding,
            top_k=top_k,
            require_structured_id_hit=require_structured_id_hit,
            use_margin_ood_gate=use_margin_ood_gate,
        )
    # Order-invariant compatibility fallback for jubilee-ai==10.0.0
    k_req = max(0, int(top_k))
    if k_req == 0:
        return []
    cand_k = max(k_req, 10)
    with memory._lock:
        with memory.bm25._lock:
            with memory.dense._lock:
                memory._sync_cstar_locked()
                if require_structured_id_hit:
                    sids_in_q = _extract_structured_ids_compat(query_text)
                    if sids_in_q and not any(memory.bm25._df.get(cid, 0) > 0 for cid in sids_in_q):
                        return []
                b_hits = memory.bm25.retrieve(query_text, top_k=cand_k)
                d_hits: List[Tuple[str, float, str]] = []
                if use_margin_ood_gate and memory.dense.vectors:
                    all_d = memory.dense.retrieve(
                        query_embedding,
                        top_k=len(memory.dense.vectors),
                        ood_threshold=-2.0,
                    )
                    if all_d:
                        sims = np.asarray([float(x[1]) for x in all_d], dtype=np.float64)
                        top1 = float(sims[0])
                        top2 = float(sims[1]) if sims.size >= 2 else -1.0
                        margin = top1 - top2 if sims.size >= 2 else top1
                        if sims.size >= 4:
                            med = float(np.median(sims))
                            mad = float(np.median(np.abs(sims - med)))
                            z_top1 = (top1 - med) / max(1.4826 * mad, 1e-6)
                        else:
                            z_top1 = float("inf") if top1 >= 0.56 else 0.0
                        admitted = (
                            (math.isfinite(top1) and top1 >= 0.56 and margin >= 0.005)
                            or (math.isfinite(top1) and top1 >= 0.35 and margin >= 0.008 and z_top1 >= 3.0)
                        )
                        if admitted:
                            d_hits = [x for x in all_d[:cand_k] if float(x[1]) >= 0.35]
                else:
                    d_hits = memory.dense.retrieve(query_embedding, top_k=cand_k)
                if not b_hits and not d_hits:
                    return []
                rrf_scores: Dict[str, float] = {}
                ans_map: Dict[str, str] = {}
                src_flags: Dict[str, int] = {}
                for rank, (sid, _sc, ans) in enumerate(b_hits, 1):
                    rrf_scores[sid] = rrf_scores.get(sid, 0.0) + 1.0 / (60.0 + float(rank))
                    ans_map[sid] = ans
                    src_flags[sid] = src_flags.get(sid, 0) | 1
                for rank, (sid, _sc, ans) in enumerate(d_hits, 1):
                    rrf_scores[sid] = rrf_scores.get(sid, 0.0) + 1.0 / (60.0 + float(rank))
                    ans_map[sid] = ans
                    src_flags[sid] = src_flags.get(sid, 0) | 2
                ranked = sorted(rrf_scores.items(), key=lambda kv: (-kv[1], kv[0]))[:k_req]
                out: List[Tuple[str, float, str, str]] = []
                for sid, sc in ranked:
                    fl = src_flags[sid]
                    src = "dual_rrf" if fl == 3 else ("bm25" if fl == 1 else "dense")
                    out.append((sid, sc, ans_map[sid], src))
                return out

from .crypto import (
    DELETION_RECEIPT_SCHEMA_V2,
    ED25519_PROVIDER,
    _splice_item_key_bytes,
    batch_excise_native_splice,
    build_native_splice_dead_tree,
    build_native_splice_live_tree,
    build_splice_merkle_proof_block,
    compute_content_sha256,
    compute_splice_item_commitment,
    compute_splice_live_root,
    derive_repo_id,
    generate_ed25519_keypair,
    is_lower_hex,
    load_ed25519_keypair,
    load_ed25519_public_key,
    native_splice_available,
    request_external_witness,
    save_ed25519_keypair,
    sign_deletion_receipt,
    splice_backend_info,
    splice_radix_available,
    utc_now_iso,
    validate_reason,
    validate_witness_url,
    verify_deletion_receipt,
    verify_deletion_receipt_file,
)
from .embeddings import DEFAULT_EMBEDDING_DIM, char_ngram_embedding
from .errors import (
    JitBranchError,
    JitDuplicateItemError,
    JitIntegrityError,
    JitNotFoundError,
    JitRepoNotFoundError,
    JitStickyBlockedError,
)
from .storage import (
    JitPaths,
    RepoFileLock,
    TombstoneRegistry,
    append_wal_event,
    atomic_write_json,
    decode_embedding_f64_b64,
    encode_embedding_f64_b64,
    list_branches,
    read_branch_serve,
    read_head,
    read_repo_config,
    read_wal_events,
    validate_branch_name,
    validate_item_id,
    verify_wal_chain,
    write_branch_serve,
    write_head,
    write_repo_config,
)

SERVE_DIGEST_SCHEMA: str = "jubilee.git.serve_digest.v1"
SERVE_DIGEST_DOMAIN: bytes = b"JUBILEE-GIT-SERVE-DIGEST-V1\x00"


@dataclass(frozen=True)
class FactRecord:
    """Surviving episodic memory item in `D_serve`."""

    item_id: str
    text: str
    source: str = ""
    parents: Tuple[str, ...] = ()
    has_embedding: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "item_id": self.item_id,
            "text": self.text,
            "source": self.source,
            "parents": list(self.parents),
            "has_embedding": self.has_embedding,
        }


@dataclass(frozen=True)
class RuleRecord:
    """Always-active standing zero-cue rule sorted canonically by `(priority, item_id)`."""

    item_id: str
    text: str
    priority: int = 1
    source: str = ""
    parents: Tuple[str, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "item_id": self.item_id,
            "text": self.text,
            "priority": int(self.priority),
            "source": self.source,
            "parents": list(self.parents),
        }


@dataclass(frozen=True)
class QueryHit:
    """Single retrieved episodic memory hit."""

    item_id: str
    score: float
    text: str
    source: str
    parents: Tuple[str, ...]
    retrieval_lane: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "item_id": self.item_id,
            "score": float(self.score),
            "text": self.text,
            "source": self.source,
            "parents": list(self.parents),
            "retrieval_lane": self.retrieval_lane,
        }


@dataclass(frozen=True)
class QueryResult:
    """Structured retrieval result with matched facts, always-active rules, and `D_serve` digest."""

    branch: str
    query: str
    facts: Tuple[QueryHit, ...]
    active_rules: Tuple[RuleRecord, ...]
    serve_digest: str
    memory_digest: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "branch": self.branch,
            "query": self.query,
            "facts": [f.to_dict() for f in self.facts],
            "active_rules": [r.to_dict() for r in self.active_rules],
            "serve_digest": self.serve_digest,
            "memory_digest": self.memory_digest,
        }


@dataclass(frozen=True)
class CommitResult:
    """Structured result of committing an episodic fact or standing rule."""

    item_id: str
    branch: str
    is_rule: bool
    priority: Optional[int]
    source: str
    parents: Tuple[str, ...]
    content_sha256: str
    serve_digest: str
    memory_digest: str
    wal_seq: int
    wal_event_hash: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "item_id": self.item_id,
            "branch": self.branch,
            "is_rule": self.is_rule,
            "priority": self.priority,
            "source": self.source,
            "parents": list(self.parents),
            "content_sha256": self.content_sha256,
            "serve_digest": self.serve_digest,
            "memory_digest": self.memory_digest,
            "wal_seq": self.wal_seq,
            "wal_event_hash": self.wal_event_hash,
        }


@dataclass(frozen=True)
class ForgetResult:
    """Structured result of exact `Hot == Cold` forgetting with Ed25519 receipt."""

    branch: str
    root_item_id: str
    excised_ids: Tuple[str, ...]
    cascade_descendants: Tuple[str, ...]
    pre_serve_digest: str
    post_serve_digest: str
    pre_memory_digest: str
    post_memory_digest: str
    hot_eq_cold_verified: bool
    sticky_cstar_locked: bool
    receipt_id: str
    receipt_file: str
    exported_receipt_path: Optional[str]
    receipt: Dict[str, Any]
    extra_branch_receipts: Tuple[Dict[str, Any], ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "branch": self.branch,
            "root_item_id": self.root_item_id,
            "excised_ids": list(self.excised_ids),
            "cascade_descendants": list(self.cascade_descendants),
            "pre_serve_digest": self.pre_serve_digest,
            "post_serve_digest": self.post_serve_digest,
            "pre_memory_digest": self.pre_memory_digest,
            "post_memory_digest": self.post_memory_digest,
            "hot_eq_cold_verified": self.hot_eq_cold_verified,
            "sticky_cstar_locked": self.sticky_cstar_locked,
            "receipt_id": self.receipt_id,
            "receipt_file": self.receipt_file,
            "exported_receipt_path": self.exported_receipt_path,
            "receipt": self.receipt,
        }
        if self.extra_branch_receipts:
            out["extra_branch_receipts"] = list(self.extra_branch_receipts)
        return out


@dataclass(frozen=True)
class BranchStatus:
    """Repository and active-branch inspection summary."""

    repo_id: str
    repo_path: str
    branch: str
    head: str
    branches: Tuple[str, ...]
    fact_count: int
    dense_fact_count: int
    rule_count: int
    branch_tombstone_count: int
    total_tombstone_count: int
    receipt_count: int
    wal_events: int
    serve_digest: str
    memory_digest: str
    issuer_public_key: str
    ed25519_provider: str
    splice_backend: str = "unavailable"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "repo_id": self.repo_id,
            "repo_path": self.repo_path,
            "branch": self.branch,
            "head": self.head,
            "branches": list(self.branches),
            "fact_count": self.fact_count,
            "dense_fact_count": self.dense_fact_count,
            "rule_count": self.rule_count,
            "branch_tombstone_count": self.branch_tombstone_count,
            "total_tombstone_count": self.total_tombstone_count,
            "receipt_count": self.receipt_count,
            "wal_events": self.wal_events,
            "serve_digest": self.serve_digest,
            "memory_digest": self.memory_digest,
            "issuer_public_key": self.issuer_public_key,
            "ed25519_provider": self.ed25519_provider,
            "splice_backend": self.splice_backend,
        }


@dataclass(frozen=True)
class VerifyResult:
    """Full cryptographic and `Hot == Cold` k! permutation audit report."""

    ok: bool
    repo_id: str
    branch: str
    wal_ok: bool
    wal_event_count: int
    wal_tip_hash: str
    hot_eq_cold_ok: bool
    permutations_tested: int
    del_sha_zero: bool
    serve_digest: str
    memory_digest: str
    zero_tombstone_leak_ok: bool
    receipts_ok: bool
    receipts_checked: int
    errors: Tuple[str, ...]
    splice_merkle_verified: bool = False
    proof_bytes: Optional[int] = None
    splice_backend: str = "unavailable"

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "ok": self.ok,
            "repo_id": self.repo_id,
            "branch": self.branch,
            "wal_ok": self.wal_ok,
            "wal_event_count": self.wal_event_count,
            "wal_tip_hash": self.wal_tip_hash,
            "hot_eq_cold_ok": self.hot_eq_cold_ok,
            "permutations_tested": self.permutations_tested,
            "del_sha_zero": self.del_sha_zero,
            "serve_digest": self.serve_digest,
            "memory_digest": self.memory_digest,
            "zero_tombstone_leak_ok": self.zero_tombstone_leak_ok,
            "receipts_ok": self.receipts_ok,
            "receipts_checked": self.receipts_checked,
            "splice_merkle_verified": self.splice_merkle_verified,
            "splice_backend": self.splice_backend,
            "errors": list(self.errors),
        }
        if self.proof_bytes is not None:
            out["proof_bytes"] = int(self.proof_bytes)
        return out


class _BranchRuntime:
    """In-memory hot runtime for one branch, synchronized with `.jit/serve/branches/<branch>.json`."""

    def __init__(
        self,
        *,
        branch: str,
        embedding_dim: int,
        cstar: CStarTwoPhaseSemilattice,
        memory: TwoWorldHybridMemory,
        facts_meta: Dict[str, Dict[str, Any]],
        rules: Dict[str, Dict[str, Any]],
        disk_sig: Tuple[int, int, str],
    ) -> None:
        self.branch = branch
        self.embedding_dim = int(embedding_dim)
        self.cstar = cstar
        self.memory = memory
        self.facts_meta = facts_meta
        self.rules = rules
        self.disk_sig = disk_sig
        self.live_splice_tree: Any = None
        self.dead_splice_tree: Any = None


def resolve_jit_dir(path: Optional[Union[str, Path]] = None, *, for_init: bool = False) -> Path:
    """Resolve a `.jit` repository directory cleanly across Windows, macOS, and Linux."""
    if path is None:
        env_dir = (
            os.environ.get("JBIT_DIR")
            or os.environ.get("JBIT_REPO")
            or os.environ.get("JIT_DIR")
            or os.environ.get("JIT_REPO")
        )
        if env_dir:
            p = Path(env_dir).expanduser()
        else:
            p = Path.cwd() / ".jit"
    else:
        p = Path(path).expanduser()

    if for_init:
        return p.resolve()

    if (p / "audit").is_dir() and (p / "serve").is_dir():
        return p.resolve()
    if (p / ".jit" / "audit").is_dir() and (p / ".jit" / "serve").is_dir():
        return (p / ".jit").resolve()
    if p.name == ".jit":
        return p.resolve()
    return (p / ".jit").resolve()


def _file_signature(path: Path, extra_path: Optional[Path] = None) -> Tuple[int, int, str]:
    st = path.stat()
    h = hashlib.sha256(path.read_bytes())
    size = int(st.st_size)
    mtime_ns = int(st.st_mtime_ns)
    if extra_path is not None and extra_path.is_file():
        st2 = extra_path.stat()
        h.update(b"\x00")
        h.update(extra_path.read_bytes())
        size += int(st2.st_size)
        mtime_ns = max(mtime_ns, int(st2.st_mtime_ns))
    return (mtime_ns, size, h.hexdigest())


def _compute_branch_serve_digest(
    memory: TwoWorldHybridMemory,
    facts_meta: Mapping[str, Mapping[str, Any]],
    rules: Mapping[str, Mapping[str, Any]],
) -> Tuple[str, str]:
    """Compute `(serve_digest, memory_digest)` with zero tombstone leakage and zero order dependence."""
    mem_digest = memory.canonical_digest()
    projection = {
        "schema_version": SERVE_DIGEST_SCHEMA,
        "hybrid_memory_digest": mem_digest,
        "fact_provenance": [
            {
                "item_id": sid,
                "source": str(facts_meta[sid].get("source", "")),
                "parents": sorted(set(str(p) for p in facts_meta[sid].get("parents", ()))),
            }
            for sid in sorted(facts_meta.keys())
        ],
        "active_rules": [
            {
                "item_id": str(r["item_id"]),
                "priority": int(r["priority"]),
                "text": str(r["text"]),
                "source": str(r.get("source", "")),
                "parents": sorted(set(str(p) for p in r.get("parents", ()))),
            }
            for r in sorted(rules.values(), key=lambda x: (int(x["priority"]), str(x["item_id"])))
        ],
    }
    serve_digest = sha256_bytes(SERVE_DIGEST_DOMAIN + canonical_json_bytes(projection))
    return serve_digest, mem_digest


def _collect_branch_splice_commitments(
    facts_meta: Mapping[str, Mapping[str, Any]],
    rules: Mapping[str, Mapping[str, Any]],
) -> Dict[str, bytes]:
    """Build canonical per-item 32-byte SPLICE leaf commitments for all live facts and rules."""
    out: Dict[str, bytes] = {}
    for sid, meta in facts_meta.items():
        out[sid] = compute_splice_item_commitment(
            kind="fact",
            item_id=sid,
            text=str(meta["text"]),
            source=str(meta.get("source", "")),
            embedding_f64_b64=meta.get("embedding_f64_b64"),
        )
    for rid, meta in rules.items():
        out[rid] = compute_splice_item_commitment(
            kind="rule",
            item_id=rid,
            text=str(meta["text"]),
            priority=int(meta.get("priority", 1)),
            source=str(meta.get("source", "")),
        )
    return out


def _build_cold_memory_from_facts(
    facts_list: Sequence[Mapping[str, Any]],
    *,
    embedding_dim: int,
) -> TwoWorldHybridMemory:
    """Build a fresh cold `TwoWorldHybridMemory` from surviving facts in the given sequence order."""
    cold_cstar = CStarTwoPhaseSemilattice()
    cold_mem = TwoWorldHybridMemory(
        dim_e=int(embedding_dim),
        cstar=cold_cstar,
        bm25_ood_threshold=0.0,
        dense_ood_threshold=0.50,
    )
    for item in facts_list:
        sid = str(item["item_id"])
        txt = str(item["text"])
        emb_b64 = item.get("embedding_f64_b64")
        emb = decode_embedding_f64_b64(emb_b64, int(embedding_dim)) if emb_b64 is not None else None
        admitted = cold_mem.enroll_fact(sid, txt, embedding=emb, answer=txt)
        if not admitted:
            raise JitIntegrityError(f"Cold rebuild rejected surviving fact {sid!r}.")
    return cold_mem


class JitRepo:
    """Local-first Git-for-AI-Memory repository powered by Apache-2.0 `jubilee-ai`."""

    def __init__(self, jit_dir: Union[str, Path]) -> None:
        self.paths = JitPaths(Path(jit_dir).resolve())
        self._lock = threading.RLock()
        self._runtimes: Dict[str, _BranchRuntime] = {}
        self._pub32 = load_ed25519_public_key(self.paths.keys_dir)
        self.repo_id = derive_repo_id(self._pub32)
        self._default_embedding_dim = int(read_repo_config(self.paths)["embedding_dim"])

    @property
    def root(self) -> Path:
        return self.paths.root

    @property
    def issuer_public_key_hex(self) -> str:
        return self._pub32.hex()

    @property
    def default_embedding_dim(self) -> int:
        return self._default_embedding_dim

    def _repo_lock(self) -> RepoFileLock:
        return RepoFileLock(self.paths.lock_path)

    @classmethod
    def init(
        cls,
        path: Optional[Union[str, Path]] = None,
        *,
        default_branch: str = "main",
        embedding_dim: int = DEFAULT_EMBEDDING_DIM,
        exist_ok: bool = False,
    ) -> "JitRepo":
        """Initialize a new Two-World `.jit/` repository on disk."""
        clean_branch = validate_branch_name(default_branch)
        if isinstance(embedding_dim, bool):
            raise ValueError(f"embedding_dim must be a positive integer (got {embedding_dim!r}).")
        dim_i = int(embedding_dim)
        if dim_i <= 0:
            raise ValueError(f"embedding_dim must be > 0 (got {embedding_dim!r}).")

        jit_dir = resolve_jit_dir(path, for_init=True)
        paths = JitPaths(jit_dir)
        paths.audit_dir.mkdir(parents=True, exist_ok=True)
        with RepoFileLock(paths.lock_path):
            already_initialized = (paths.keys_dir / "issuer_ed25519.pub").is_file() and paths.head_path.is_file()
            if already_initialized:
                if exist_ok:
                    return cls.open(jit_dir)
                raise JitBranchError(f"Repository already initialized at {jit_dir}")

            paths.keys_dir.mkdir(parents=True, exist_ok=True)
            paths.receipts_dir.mkdir(parents=True, exist_ok=True)
            paths.serve_dir.mkdir(parents=True, exist_ok=True)
            paths.branches_dir.mkdir(parents=True, exist_ok=True)

            seed32, pub32 = generate_ed25519_keypair()
            save_ed25519_keypair(paths.keys_dir, seed32, pub32)

            tombstones = TombstoneRegistry()
            tombstones.ensure_branch(clean_branch)
            tombstones.save(paths.tombstones_path)

            write_repo_config(paths, embedding_dim=dim_i)

            write_branch_serve(
                paths,
                branch=clean_branch,
                embedding_dim=dim_i,
                facts=(),
                rules=(),
            )
            write_head(paths, clean_branch)

            append_wal_event(
                paths.wal_path,
                event_type="BRANCH_CREATE",
                branch=clean_branch,
                item_id=clean_branch,
                parent_ids=(),
                source_uri="jit://init",
                content_sha256="",
                metadata={"from_branch": None, "embedding_dim": dim_i},
            )
            return cls(jit_dir)

    @classmethod
    def open(cls, path: Optional[Union[str, Path]] = None) -> "JitRepo":
        """Open an existing `.jit/` repository."""
        jit_dir = resolve_jit_dir(path, for_init=False)
        paths = JitPaths(jit_dir)
        if not (paths.audit_dir.is_dir() and paths.serve_dir.is_dir() and paths.head_path.is_file()):
            raise JitRepoNotFoundError(
                f"No initialized jubilee-git repository found at {jit_dir}. Run `jbit init` first."
            )
        return cls(jit_dir)

    @classmethod
    def open_or_init(
        cls,
        path: Optional[Union[str, Path]] = None,
        *,
        default_branch: str = "main",
        embedding_dim: int = DEFAULT_EMBEDDING_DIM,
    ) -> "JitRepo":
        """Open an existing `.jit/` repository or initialize one cleanly if absent."""
        jit_dir = resolve_jit_dir(path, for_init=False)
        paths = JitPaths(jit_dir)
        if paths.audit_dir.is_dir() and paths.serve_dir.is_dir() and paths.head_path.is_file():
            return cls(jit_dir)
        return cls.init(jit_dir, default_branch=default_branch, embedding_dim=embedding_dim, exist_ok=True)

    def active_branch(self) -> str:
        """Return active HEAD branch name."""
        with self._lock, self._repo_lock():
            return read_head(self.paths)

    def _resolve_branch_locked(self, branch: Optional[str]) -> str:
        if branch is None:
            return read_head(self.paths)
        clean = validate_branch_name(branch)
        if not self.paths.branch_path(clean).is_file():
            raise JitBranchError(f"Branch {clean!r} does not exist.")
        return clean

    def _load_tombstones_locked(self) -> TombstoneRegistry:
        return TombstoneRegistry.load(self.paths.tombstones_path)

    def _get_runtime_locked(self, branch: str) -> _BranchRuntime:
        bpath = self.paths.branch_path(branch)
        if not bpath.is_file():
            raise JitBranchError(f"Branch {branch!r} does not exist.")
        cur_sig = _file_signature(bpath, self.paths.tombstones_path)
        cached = self._runtimes.get(branch)
        if cached is not None and cached.disk_sig == cur_sig:
            return cached

        data = read_branch_serve(self.paths, branch)
        dim_e = int(data["embedding_dim"])
        tombstones = self._load_tombstones_locked()

        cstar = CStarTwoPhaseSemilattice()
        # Hydrate Sticky C* tombstones for this branch before enrolling surviving items
        with cstar._lock:
            cstar.tombstoned_skills.update(tombstones.branch_item_ids(branch))
            cstar.tombstoned_roles.update(tombstones.branch_roles(branch))
            cstar._revision += 1

        memory = TwoWorldHybridMemory(
            dim_e=dim_e,
            cstar=cstar,
            bm25_ood_threshold=0.0,
            dense_ood_threshold=0.50,
        )
        facts_meta: Dict[str, Dict[str, Any]] = {}
        for item in data["facts"]:
            sid = str(item["item_id"])
            txt = str(item["text"])
            emb_b64 = item.get("embedding_f64_b64")
            emb = decode_embedding_f64_b64(emb_b64, dim_e) if emb_b64 is not None else None
            admitted = memory.enroll_fact(sid, txt, embedding=emb, answer=txt)
            if not admitted:
                raise JitIntegrityError(
                    f"Branch {branch!r} D_serve contains tombstoned or duplicate fact {sid!r}."
                )
            facts_meta[sid] = {
                "item_id": sid,
                "text": txt,
                "source": str(item.get("source", "")),
                "parents": sorted(set(str(p) for p in item.get("parents", ()))),
                "embedding_f64_b64": emb_b64,
            }

        rules: Dict[str, Dict[str, Any]] = {}
        for r in data["rules"]:
            rid = str(r["item_id"])
            admitted, reason = cstar.enroll(rid, role_key=f"rule_role:{rid}")
            if not admitted:
                raise JitIntegrityError(
                    f"Branch {branch!r} D_serve contains tombstoned or colliding rule {rid!r} ({reason})."
                )
            rules[rid] = {
                "item_id": rid,
                "text": str(r["text"]),
                "priority": int(r.get("priority", 1)),
                "source": str(r.get("source", "")),
                "parents": sorted(set(str(p) for p in r.get("parents", ()))),
            }

        rt = _BranchRuntime(
            branch=branch,
            embedding_dim=dim_e,
            cstar=cstar,
            memory=memory,
            facts_meta=facts_meta,
            rules=rules,
            disk_sig=cur_sig,
        )
        self._runtimes[branch] = rt
        return rt

    def _reconcile_empty_dense_dim_locked(self, rt: _BranchRuntime) -> None:
        """Reset branch embedding_dim to the repo's configured default once zero dense vectors remain.

        Ensures no deleted transient vector's dimension persists in `branches/*.json` or `dense.dim`,
        preserving exact byte-identical `Hot == Cold` (`DelSHA == 0`) parity with fresh cold state.
        """
        default_dim = self._default_embedding_dim
        if len(rt.memory.dense.vectors) == 0 and rt.embedding_dim != default_dim:
            rt.embedding_dim = default_dim
            new_mem = TwoWorldHybridMemory(
                dim_e=default_dim,
                cstar=rt.cstar,
                bm25_ood_threshold=0.0,
                dense_ood_threshold=0.50,
            )
            for existing_sid in sorted(rt.facts_meta.keys()):
                existing_txt = rt.facts_meta[existing_sid]["text"]
                ok_re = new_mem.enroll_fact(
                    existing_sid,
                    existing_txt,
                    embedding=None,
                    answer=existing_txt,
                    check_cstar=False,
                )
                if not ok_re:
                    raise JitIntegrityError(
                        f"Failed to re-attach BM25 fact {existing_sid!r} after resetting empty dense dim."
                    )
            rt.memory = new_mem

    def _persist_runtime_locked(self, rt: _BranchRuntime) -> None:
        has_dense = len(rt.memory.dense.vectors) > 0
        persisted_dim = rt.embedding_dim if has_dense else self._default_embedding_dim
        write_branch_serve(
            self.paths,
            branch=rt.branch,
            embedding_dim=persisted_dim,
            facts=list(rt.facts_meta.values()),
            rules=list(rt.rules.values()),
        )
        rt.disk_sig = _file_signature(self.paths.branch_path(rt.branch), self.paths.tombstones_path)

    def _ensure_native_splice_trees_locked(
        self,
        rt: _BranchRuntime,
        tombstones: TombstoneRegistry,
    ) -> Tuple[Any, Any]:
        """Lazily hydrate persistent per-branch C99 `NativeSpliceTree` live & dead handles."""
        if not native_splice_available():
            return None, None
        if rt.live_splice_tree is None:
            live_commitments = _collect_branch_splice_commitments(rt.facts_meta, rt.rules)
            rt.live_splice_tree = build_native_splice_live_tree(live_commitments)
        if rt.dead_splice_tree is None:
            rt.dead_splice_tree = build_native_splice_dead_tree(tombstones.branch_item_ids(rt.branch))
        return rt.live_splice_tree, rt.dead_splice_tree

    def load_branch_memory(self, branch: Optional[str] = None) -> TwoWorldHybridMemory:
        """Load a pure `TwoWorldHybridMemory` strictly from `.jit/serve/` (ZERO `.jit/audit/` reads).

        Touches ZERO files in `.jit/audit/`, enforcing strict `D_audit ->> D_serve` separation.
        """
        with self._lock:
            br = self._resolve_branch_locked(branch)
            data = read_branch_serve(self.paths, br)
            default_dim = int(read_repo_config(self.paths)["embedding_dim"])
            facts_list = data["facts"]
            has_dense = any(f.get("embedding_f64_b64") is not None for f in facts_list)
            dim_e = int(data["embedding_dim"]) if has_dense else default_dim
            return _build_cold_memory_from_facts(facts_list, embedding_dim=dim_e)

    def commit(
        self,
        text: str,
        *,
        item_id: Optional[str] = None,
        branch: Optional[str] = None,
        parents: Sequence[str] = (),
        source: str = "",
        is_rule: bool = False,
        priority: int = 1,
        embedding: Optional[np.ndarray] = None,
        use_char_ngram_fallback: bool = False,
    ) -> CommitResult:
        """Commit an episodic fact (`is_rule=False`) or standing zero-cue rule (`is_rule=True`).

        Enforces `Sticky C*` against:
          1. Direct `item_id` re-enrollment,
          2. Normalized canonical `content_sha256` resurrection under a brand-new alias ID
             (including homoglyph/zero-width obfuscated duplicates), AND
          3. Tainted descendants referencing any tombstoned parent in `parents`.
        """
        if type(text) is not str or not text.strip():
            raise ValueError("Committed memory text must be a non-empty string.")
        if type(is_rule) is not bool:
            raise ValueError("is_rule must be a strict bool.")
        if type(priority) is not int:
            raise ValueError("priority must be a strict int.")
        if type(source) is not str:
            raise ValueError("source must be a string.")
        if is_rule and embedding is not None:
            raise ValueError("Standing rules (`is_rule=True`) do not take dense embeddings.")

        with self._lock, self._repo_lock():
            br = self._resolve_branch_locked(branch)
            rt = self._get_runtime_locked(br)
            tombstones = self._load_tombstones_locked()
            tomb_ids = tombstones.branch_item_ids(br)
            tomb_hashes = tombstones.branch_content_hashes(br)

            if item_id is None:
                prefix = "rule_" if is_rule else "mem_"
                while True:
                    cand = f"{prefix}{secrets.token_hex(6)}"
                    if cand not in tomb_ids and cand not in rt.facts_meta and cand not in rt.rules:
                        sid = cand
                        break
            else:
                sid = validate_item_id(item_id)

            parent_list = sorted(set(validate_item_id(p) for p in parents))
            if sid in parent_list:
                raise ValueError(f"Item {sid!r} cannot list itself as a provenance parent.")

            c_hash = compute_content_sha256(text)

            # 1) Sticky C* check on item_id
            if sid in tomb_ids or sid in rt.cstar.tombstoned_skills:
                raise JitStickyBlockedError(
                    f"Sticky C* blocked commit: item_id {sid!r} was permanently forgotten on branch {br!r}.",
                    reason="REJECT_TOMBSTONED_ITEM_ID",
                    item_id=sid,
                    blocked_by=sid,
                )

            # 2) Sticky C* check on normalized canonical content_sha256 (blocks alias/new-ID zombie resurrection!)
            if c_hash in tomb_hashes:
                raise JitStickyBlockedError(
                    f"Sticky C* blocked commit: normalized content hash {c_hash[:16]}... "
                    f"matches permanently forgotten content on branch {br!r} (zombie alias {sid!r} rejected).",
                    reason="REJECT_TOMBSTONED_CONTENT",
                    item_id=sid,
                    blocked_by=c_hash,
                )

            # 3) Sticky C* check on every provenance parent (blocks tainted descendants!)
            for p_id in parent_list:
                if p_id in tomb_ids or p_id in rt.cstar.tombstoned_skills:
                    raise JitStickyBlockedError(
                        f"Sticky C* blocked commit: parent {p_id!r} was permanently forgotten on branch {br!r} "
                        f"(tainted descendant {sid!r} rejected).",
                        reason="REJECT_TAINTED_PARENT",
                        item_id=sid,
                        blocked_by=p_id,
                    )
                if p_id not in rt.facts_meta and p_id not in rt.rules:
                    raise JitNotFoundError(
                        f"Provenance parent {p_id!r} does not exist on branch {br!r}."
                    )

            # 4) Reject active duplicate item_id
            if sid in rt.facts_meta or sid in rt.rules:
                raise JitDuplicateItemError(
                    f"Item {sid!r} already exists on branch {br!r}."
                )

            # 5) Route to P-lane standing rules or N-lane TwoWorldHybridMemory
            #    Evict cached runtime on ANY mutation or persistence error so failed writes
            #    NEVER leave ghost in-memory RAM state behind.
            try:
                if is_rule:
                    admitted, reason = rt.cstar.enroll(sid, role_key=f"rule_role:{sid}")
                    if not admitted:
                        raise JitStickyBlockedError(
                            f"Sticky C* rejected rule {sid!r}: {reason}.",
                            reason=reason,
                            item_id=sid,
                            blocked_by=sid,
                        )
                    rt.rules[sid] = {
                        "item_id": sid,
                        "text": text,
                        "priority": int(priority),
                        "source": source,
                        "parents": parent_list,
                    }
                else:
                    emb_arr: Optional[np.ndarray] = None
                    emb_b64: Optional[str] = None
                    if embedding is not None:
                        emb_b64 = encode_embedding_f64_b64(embedding)
                        arr_dim = int(np.asarray(embedding).reshape(-1).size)
                        if len(rt.memory.dense.vectors) == 0 and arr_dim != rt.embedding_dim:
                            # Adopt caller's embedding dimension cleanly before any dense vectors are stored
                            rt.embedding_dim = arr_dim
                            new_mem = TwoWorldHybridMemory(
                                dim_e=arr_dim,
                                cstar=rt.cstar,
                                bm25_ood_threshold=0.0,
                                dense_ood_threshold=0.50,
                            )
                            # Re-hydrate existing BM25-only facts into the resized hybrid memory
                            for existing_sid in sorted(rt.facts_meta.keys()):
                                existing_txt = rt.facts_meta[existing_sid]["text"]
                                ok_re = new_mem.enroll_fact(
                                    existing_sid,
                                    existing_txt,
                                    embedding=None,
                                    answer=existing_txt,
                                    check_cstar=False,
                                )
                                if not ok_re:
                                    raise JitIntegrityError(
                                        f"Failed to re-attach BM25 fact {existing_sid!r} after dim resize."
                                    )
                            rt.memory = new_mem
                        elif arr_dim != rt.embedding_dim:
                            raise ValueError(
                                f"Embedding dim mismatch on branch {br!r}: expected {rt.embedding_dim}, got {arr_dim}."
                            )
                        emb_arr = decode_embedding_f64_b64(emb_b64, rt.embedding_dim)
                    elif use_char_ngram_fallback:
                        vec = char_ngram_embedding(text, dim=rt.embedding_dim)
                        emb_b64 = encode_embedding_f64_b64(vec)
                        emb_arr = decode_embedding_f64_b64(emb_b64, rt.embedding_dim)

                    admitted = rt.memory.enroll_fact(sid, text, embedding=emb_arr, answer=text)
                    if not admitted:
                        raise JitStickyBlockedError(
                            f"Sticky C* rejected fact {sid!r} on branch {br!r}.",
                            reason="REJECT_CSTAR_ADMISSION",
                            item_id=sid,
                            blocked_by=sid,
                        )
                    rt.facts_meta[sid] = {
                        "item_id": sid,
                        "text": text,
                        "source": source,
                        "parents": parent_list,
                        "embedding_f64_b64": emb_b64,
                    }

                # Incrementally keep cached C99 NativeSpliceTree synchronized in O(log N)
                if rt.live_splice_tree is not None:
                    if is_rule:
                        item_commit = compute_splice_item_commitment(
                            kind="rule",
                            item_id=sid,
                            text=text,
                            priority=int(priority),
                            source=source,
                        )
                    else:
                        item_commit = compute_splice_item_commitment(
                            kind="fact",
                            item_id=sid,
                            text=text,
                            source=source,
                            embedding_f64_b64=rt.facts_meta[sid]["embedding_f64_b64"],
                        )
                    try:
                        rt.live_splice_tree.insert_one(_splice_item_key_bytes(sid), item_commit)
                    except Exception:
                        rt.live_splice_tree = None

                self._persist_runtime_locked(rt)
                serve_digest, mem_digest = _compute_branch_serve_digest(rt.memory, rt.facts_meta, rt.rules)

                wal_ev = append_wal_event(
                    self.paths.wal_path,
                    event_type="RULE_ADD" if is_rule else "COMMIT",
                    branch=br,
                    item_id=sid,
                    parent_ids=parent_list,
                    source_uri=source,
                    content_sha256=c_hash,
                    metadata={
                        "is_rule": is_rule,
                        "priority": int(priority) if is_rule else None,
                        "has_embedding": (not is_rule) and (rt.facts_meta[sid]["embedding_f64_b64"] is not None),
                        "serve_digest": serve_digest,
                        "memory_digest": mem_digest,
                    },
                )
            except Exception:
                self._runtimes.pop(br, None)
                raise

            return CommitResult(
                item_id=sid,
                branch=br,
                is_rule=is_rule,
                priority=int(priority) if is_rule else None,
                source=source,
                parents=tuple(parent_list),
                content_sha256=c_hash,
                serve_digest=serve_digest,
                memory_digest=mem_digest,
                wal_seq=int(wal_ev["seq"]),
                wal_event_hash=str(wal_ev["event_hash"]),
            )

    def get_active_rules(self, *, branch: Optional[str] = None) -> List[RuleRecord]:
        """Return all active standing zero-cue rules sorted canonically by `(priority, item_id)`."""
        with self._lock, self._repo_lock():
            br = self._resolve_branch_locked(branch)
            rt = self._get_runtime_locked(br)
            ordered = sorted(rt.rules.values(), key=lambda r: (int(r["priority"]), str(r["item_id"])))
            return [
                RuleRecord(
                    item_id=str(r["item_id"]),
                    text=str(r["text"]),
                    priority=int(r["priority"]),
                    source=str(r.get("source", "")),
                    parents=tuple(r.get("parents", ())),
                )
                for r in ordered
            ]

    def query(
        self,
        query_text: str,
        *,
        branch: Optional[str] = None,
        top_k: int = 5,
        include_rules: bool = True,
        query_embedding: Optional[np.ndarray] = None,
        use_char_ngram_fallback: bool = False,
        require_structured_id_hit: bool = True,
    ) -> QueryResult:
        """Query episodic memory (`N`-lane) and standing zero-cue rules (`P`-lane).

        Protected by Jubilee's Unicode homoglyph/zero-width sanitizer and clean OOD abstention
        (returns `facts=()` on non-matching queries or missing structured alphanumeric IDs).
        """
        if type(query_text) is not str:
            raise ValueError("query_text must be a string.")
        k_req = max(0, int(top_k))
        with self._lock, self._repo_lock():
            br = self._resolve_branch_locked(branch)
            rt = self._get_runtime_locked(br)
            serve_digest, mem_digest = _compute_branch_serve_digest(rt.memory, rt.facts_meta, rt.rules)

            hits: List[QueryHit] = []
            if k_req > 0 and query_text.strip():
                q_emb = query_embedding
                if q_emb is None and use_char_ngram_fallback and len(rt.memory.dense.vectors) > 0:
                    q_emb = char_ngram_embedding(query_text, dim=rt.embedding_dim)

                if q_emb is not None and len(rt.memory.dense.vectors) > 0:
                    raw_hits = _retrieve_dual_rrf_compat(
                        rt.memory,
                        query_text,
                        query_embedding=q_emb,
                        top_k=k_req,
                        require_structured_id_hit=require_structured_id_hit,
                        use_margin_ood_gate=True,
                    )
                    for sid, score, _ans, lane in raw_hits:
                        meta = rt.facts_meta[sid]
                        hits.append(
                            QueryHit(
                                item_id=sid,
                                score=float(score),
                                text=str(meta["text"]),
                                source=str(meta.get("source", "")),
                                parents=tuple(meta.get("parents", ())),
                                retrieval_lane=str(lane),
                            )
                        )
                else:
                    raw_bm25 = _retrieve_bm25_compat(
                        rt.memory,
                        query_text,
                        top_k=k_req,
                        require_structured_id_hit=require_structured_id_hit,
                    )
                    for sid, score, _ans in raw_bm25:
                        meta = rt.facts_meta[sid]
                        hits.append(
                            QueryHit(
                                item_id=sid,
                                score=float(score),
                                text=str(meta["text"]),
                                source=str(meta.get("source", "")),
                                parents=tuple(meta.get("parents", ())),
                                retrieval_lane="bm25",
                            )
                        )

            rules_out: Tuple[RuleRecord, ...] = ()
            if include_rules:
                ordered = sorted(rt.rules.values(), key=lambda r: (int(r["priority"]), str(r["item_id"])))
                rules_out = tuple(
                    RuleRecord(
                        item_id=str(r["item_id"]),
                        text=str(r["text"]),
                        priority=int(r["priority"]),
                        source=str(r.get("source", "")),
                        parents=tuple(r.get("parents", ())),
                    )
                    for r in ordered
                )

            return QueryResult(
                branch=br,
                query=query_text,
                facts=tuple(hits),
                active_rules=rules_out,
                serve_digest=serve_digest,
                memory_digest=mem_digest,
            )

    def _build_children_adjacency_locked(self, rt: _BranchRuntime) -> Dict[str, Set[str]]:
        """Build the branch provenance DAG `parent -> children` adjacency map once in O(N + E)."""
        children: Dict[str, Set[str]] = {}
        for sid, meta in rt.facts_meta.items():
            for p_id in meta.get("parents", ()):
                children.setdefault(str(p_id), set()).add(sid)
        for rid, meta in rt.rules.items():
            for p_id in meta.get("parents", ()):
                children.setdefault(str(p_id), set()).add(rid)
        return children

    def _compute_descendants_locked(
        self,
        rt: _BranchRuntime,
        root_id: Union[str, Sequence[str], Set[str]],
        *,
        children: Optional[Mapping[str, Set[str]]] = None,
    ) -> List[str]:
        """Compute exact transitive closure of descendants in O(N + E) for one or more roots."""
        adj = children if children is not None else self._build_children_adjacency_locked(rt)
        roots = [root_id] if isinstance(root_id, str) else list(root_id)
        root_set = set(roots)
        visited: Set[str] = set(root_set)
        queue: deque[str] = deque(sorted(root_set))
        descendants: List[str] = []
        while queue:
            cur = queue.popleft()
            for child in sorted(adj.get(cur, ())):
                if child not in visited:
                    visited.add(child)
                    descendants.append(child)
                    queue.append(child)
        return sorted(descendants)

    def _forget_single_branch_locked(
        self,
        *,
        br: str,
        sid: str,
        cascade: bool,
        reason: str,
        receipt_path: Optional[Union[str, Path]],
        witness_url: Optional[str],
        verify_cold: bool = True,
    ) -> ForgetResult:
        clean_reason = validate_reason(reason)
        if witness_url is not None:
            validate_witness_url(witness_url)

        rt = self._get_runtime_locked(br)
        tombstones = self._load_tombstones_locked()

        if sid not in rt.facts_meta and sid not in rt.rules:
            if sid in tombstones.branch_item_ids(br):
                raise JitNotFoundError(
                    f"Item {sid!r} is already forgotten/tombstoned on branch {br!r}."
                )
            raise JitNotFoundError(f"Item {sid!r} not found on branch {br!r}.")

        cascade_descendants = self._compute_descendants_locked(rt, sid) if cascade else []
        excised_ids = sorted([sid] + cascade_descendants)
        excised_set = set(excised_ids)

        pre_serve_digest, pre_memory_digest = _compute_branch_serve_digest(rt.memory, rt.facts_meta, rt.rules)

        # Snapshot pre-excision SPLICE live commitments & dead tombstones before mutation (when >= 10.2.0)
        use_splice = splice_radix_available()
        use_native_splice = use_splice and native_splice_available()
        live_nt: Any = None
        dead_nt: Any = None
        pre_splice_live: Dict[str, bytes] = {}
        pre_splice_dead: Set[str] = set()
        if use_native_splice:
            live_nt, dead_nt = self._ensure_native_splice_trees_locked(rt, tombstones)
        elif use_splice:
            pre_splice_live = _collect_branch_splice_commitments(rt.facts_meta, rt.rules)
            pre_splice_dead = set(tombstones.branch_item_ids(br))

        # Collect content hashes & roles BEFORE excising
        excised_details: List[Tuple[str, str, str]] = []  # (item_id, content_sha256, role_key)
        for eid in excised_ids:
            if eid in rt.facts_meta:
                txt = str(rt.facts_meta[eid]["text"])
                role_k = rt.memory.bm25.roles.get(eid, f"skill_role:{eid}")
                excised_details.append((eid, compute_content_sha256(txt), role_k))
            elif eid in rt.rules:
                txt = str(rt.rules[eid]["text"])
                role_k = rt.cstar.skill_roles.get(eid, f"rule_role:{eid}")
                excised_details.append((eid, compute_content_sha256(txt), role_k))

        # Evict cached in-memory runtime on ANY mutation or persistence error so failed writes
        # NEVER leave ghost RAM state behind.
        try:
            # Atomically excise from live TwoWorldHybridMemory / C* / rules
            for eid in excised_ids:
                if eid in rt.facts_meta:
                    rt.memory.hot_excise(eid, update_cstar=True)
                    rt.facts_meta.pop(eid, None)
                if eid in rt.rules:
                    rt.cstar.excise(eid)
                    rt.rules.pop(eid, None)

            # Strip excised IDs from any surviving item's parents list (zero D_serve tombstone leakage under --no-cascade)
            for meta in rt.facts_meta.values():
                if meta["parents"]:
                    meta["parents"] = [p for p in meta["parents"] if p not in excised_set]
            for meta in rt.rules.values():
                if meta["parents"]:
                    meta["parents"] = [p for p in meta["parents"] if p not in excised_set]

            # Reset embedding_dim canonically to configured default when zero dense vectors remain
            self._reconcile_empty_dense_dim_locked(rt)

            post_serve_digest, post_memory_digest = _compute_branch_serve_digest(rt.memory, rt.facts_meta, rt.rules)

            # Immediate Hot == Cold self-check against fresh reversed-order cold survivor rebuild BEFORE disk writes!
            if verify_cold:
                surviving_facts_rev = [rt.facts_meta[k] for k in reversed(sorted(rt.facts_meta.keys()))]
                cold_dim = rt.embedding_dim if len(rt.memory.dense.vectors) > 0 else self._default_embedding_dim
                cold_mem = _build_cold_memory_from_facts(surviving_facts_rev, embedding_dim=cold_dim)
                cold_serve_digest, cold_memory_digest = _compute_branch_serve_digest(cold_mem, rt.facts_meta, rt.rules)
                if cold_memory_digest != post_memory_digest or cold_serve_digest != post_serve_digest:
                    raise JitIntegrityError(
                        f"Hot == Cold self-check FAILED after forgetting {sid!r} on branch {br!r}: "
                        f"hot_mem={post_memory_digest} vs cold_mem={cold_memory_digest}"
                    )

            receipt_id = f"rcpt_{utc_now_iso().replace(':', '').replace('-', '').replace('.', '')}_{secrets.token_hex(4)}"
            issued_at_utc = utc_now_iso()

            # Permanently lock Sticky C* tombstones (item_ids + normalized content_sha256 + roles)
            for eid, c_hash, role_k in excised_details:
                tombstones.add_tombstone(
                    br,
                    item_id=eid,
                    content_hash=c_hash,
                    role_key=role_k,
                    reason=clean_reason,
                    receipt_id=receipt_id,
                    excised_at_utc=issued_at_utc,
                )

            # Persist D_audit tombstones and D_serve branch atomically
            tombstones.save(self.paths.tombstones_path)
            self._persist_runtime_locked(rt)

            excised_hashes = sorted(set(c_hash for _, c_hash, _ in excised_details))

            wal_forget = append_wal_event(
                self.paths.wal_path,
                event_type="FORGET",
                branch=br,
                item_id=sid,
                parent_ids=cascade_descendants,
                source_uri="",
                content_sha256=excised_hashes[0] if excised_hashes else "",
                metadata={
                    "cascade": bool(cascade),
                    "excised_ids": excised_ids,
                    "cascade_descendants": cascade_descendants,
                    "excised_content_sha256": excised_hashes,
                    "reason": clean_reason,
                    "pre_serve_digest": pre_serve_digest,
                    "post_serve_digest": post_serve_digest,
                    "pre_memory_digest": pre_memory_digest,
                    "post_memory_digest": post_memory_digest,
                    "hot_eq_cold_verified": bool(verify_cold),
                },
            )

            seed32, pub32 = load_ed25519_keypair(self.paths.keys_dir)
            splice_block: Optional[Dict[str, Any]] = None
            if use_splice:
                try:
                    splice_block = build_splice_merkle_proof_block(
                        seed32,
                        pub32,
                        repo_id=self.repo_id,
                        branch=br,
                        wal_seq=int(wal_forget["seq"]),
                        pre_live_commitments=pre_splice_live,
                        pre_dead_ids=pre_splice_dead,
                        excised_ids=excised_ids,
                        live_native_tree=live_nt,
                        dead_native_tree=dead_nt,
                    )
                except Exception:
                    rt.live_splice_tree = None
                    rt.dead_splice_tree = None
                    raise
                if verify_cold and len(rt.facts_meta) + len(rt.rules) <= 2048:
                    post_splice_live = _collect_branch_splice_commitments(rt.facts_meta, rt.rules)
                    cold_splice_live_root = compute_splice_live_root(self.repo_id, br, post_splice_live)
                    if cold_splice_live_root != splice_block["post_live_root"]:
                        rt.live_splice_tree = None
                        rt.dead_splice_tree = None
                        raise JitIntegrityError(
                            f"SPLICE Hot == Cold live root mismatch after forgetting {sid!r} on branch {br!r}."
                        )

            receipt = sign_deletion_receipt(
                seed32,
                pub32,
                receipt_id=receipt_id,
                repo_id=self.repo_id,
                branch=br,
                root_item_id=sid,
                excised_ids=excised_ids,
                cascade=bool(cascade),
                cascade_descendants=cascade_descendants,
                excised_content_sha256=excised_hashes,
                reason=clean_reason,
                issued_at_utc=issued_at_utc,
                pre_serve_digest=pre_serve_digest,
                post_serve_digest=post_serve_digest,
                pre_memory_digest=pre_memory_digest,
                post_memory_digest=post_memory_digest,
                surviving_fact_count=len(rt.facts_meta),
                surviving_rule_count=len(rt.rules),
                hot_eq_cold_verified=bool(verify_cold),
                del_sha_zero=bool(verify_cold),
                sticky_cstar_locked=True,
                wal_seq=int(wal_forget["seq"]),
                wal_tip_hash=str(wal_forget["event_hash"]),
                splice_merkle_proof=splice_block,
            )

            ok_self, errs_self = verify_deletion_receipt(
                receipt,
                expected_public_key=self.issuer_public_key_hex,
                require_hot_eq_cold=bool(verify_cold),
            )
            if not ok_self:
                raise JitIntegrityError(f"Self-verification of newly signed receipt failed: {errs_self}")

            archived_path = self.paths.receipt_path(receipt_id)
            atomic_write_json(archived_path, receipt)

            exported_path_str: Optional[str] = None
            if receipt_path is not None:
                exp_p = Path(receipt_path).expanduser().resolve()
                atomic_write_json(exp_p, receipt)
                exported_path_str = str(exp_p)

            receipt_sha = sha256_bytes(canonical_json_bytes(receipt))
            append_wal_event(
                self.paths.wal_path,
                event_type="RECEIPT_ISSUED",
                branch=br,
                item_id=receipt_id,
                parent_ids=excised_ids,
                source_uri=str(archived_path),
                content_sha256=receipt_sha,
                metadata={
                    "root_item_id": sid,
                    "for_wal_seq": int(wal_forget["seq"]),
                    "post_serve_digest": post_serve_digest,
                    "witness_requested": witness_url is not None,
                },
            )

            # Optional zero-plaintext external witness counter-signature (NEVER called offline!)
            if witness_url is not None:
                witness_envelope = request_external_witness(witness_url, receipt)
                receipt["external_witness"] = witness_envelope
                atomic_write_json(archived_path, receipt)
                if exported_path_str is not None:
                    atomic_write_json(Path(exported_path_str), receipt)
        except Exception:
            self._runtimes.pop(br, None)
            raise

        return ForgetResult(
            branch=br,
            root_item_id=sid,
            excised_ids=tuple(excised_ids),
            cascade_descendants=tuple(cascade_descendants),
            pre_serve_digest=pre_serve_digest,
            post_serve_digest=post_serve_digest,
            pre_memory_digest=pre_memory_digest,
            post_memory_digest=post_memory_digest,
            hot_eq_cold_verified=bool(verify_cold),
            sticky_cstar_locked=True,
            receipt_id=receipt_id,
            receipt_file=str(archived_path),
            exported_receipt_path=exported_path_str,
            receipt=receipt,
        )

    def _forget_batch_locked(
        self,
        *,
        br: str,
        root_targets: Sequence[str],
        primary_root_id: Optional[str] = None,
        cascade: bool,
        reason: str,
        receipt_path: Optional[Union[str, Path]],
        witness_url: Optional[str],
        generate_per_item_proofs: bool,
        verify_cold: bool,
    ) -> ForgetResult:
        clean_reason = validate_reason(reason)
        if witness_url is not None:
            validate_witness_url(witness_url)

        ordered_roots = sorted(set(str(x) for x in root_targets))
        rt = self._get_runtime_locked(br)
        tombstones = self._load_tombstones_locked()
        tomb_branch = tombstones.branch_item_ids(br)

        for sid in ordered_roots:
            if sid not in rt.facts_meta and sid not in rt.rules:
                if sid in tomb_branch:
                    raise JitNotFoundError(
                        f"Item {sid!r} is already forgotten/tombstoned on branch {br!r}."
                    )
                raise JitNotFoundError(f"Item {sid!r} not found on branch {br!r}.")

        root_set = set(ordered_roots)
        if cascade:
            adj = self._build_children_adjacency_locked(rt)
            cascade_descendants = self._compute_descendants_locked(rt, ordered_roots, children=adj)
        else:
            cascade_descendants = []
        excised_ids = sorted(root_set | set(cascade_descendants))
        excised_set = set(excised_ids)
        chosen_primary_root = (
            primary_root_id if (primary_root_id is not None and primary_root_id in root_set) else ordered_roots[0]
        )

        pre_serve_digest, pre_memory_digest = _compute_branch_serve_digest(
            rt.memory, rt.facts_meta, rt.rules
        )

        use_splice = splice_radix_available()
        use_native = use_splice and native_splice_available()
        live_nt: Any = None
        dead_nt: Any = None
        pre_splice_live: Dict[str, bytes] = {}
        pre_splice_dead: Set[str] = set()
        if use_native:
            live_nt, dead_nt = self._ensure_native_splice_trees_locked(rt, tombstones)
        elif use_splice and generate_per_item_proofs:
            pre_splice_live = _collect_branch_splice_commitments(rt.facts_meta, rt.rules)
            pre_splice_dead = set(tomb_branch)

        excised_details: List[Tuple[str, str, str]] = []
        for eid in excised_ids:
            if eid in rt.facts_meta:
                txt = str(rt.facts_meta[eid]["text"])
                role_k = rt.memory.bm25.roles.get(eid, f"skill_role:{eid}")
                excised_details.append((eid, compute_content_sha256(txt), role_k))
            elif eid in rt.rules:
                txt = str(rt.rules[eid]["text"])
                role_k = rt.cstar.skill_roles.get(eid, f"rule_role:{eid}")
                excised_details.append((eid, compute_content_sha256(txt), role_k))

        # Evict cached in-memory runtime on ANY mutation or persistence error so failed writes
        # NEVER leave ghost RAM state behind.
        try:
            for eid in excised_ids:
                if eid in rt.facts_meta:
                    rt.memory.hot_excise(eid, update_cstar=True)
                    rt.facts_meta.pop(eid, None)
                if eid in rt.rules:
                    rt.cstar.excise(eid)
                    rt.rules.pop(eid, None)

            for meta in rt.facts_meta.values():
                if meta["parents"]:
                    meta["parents"] = [p for p in meta["parents"] if p not in excised_set]
            for meta in rt.rules.values():
                if meta["parents"]:
                    meta["parents"] = [p for p in meta["parents"] if p not in excised_set]

            # Reset embedding_dim canonically to configured default when zero dense vectors remain
            self._reconcile_empty_dense_dim_locked(rt)

            post_serve_digest, post_memory_digest = _compute_branch_serve_digest(
                rt.memory, rt.facts_meta, rt.rules
            )

            if verify_cold:
                surviving_facts_rev = [rt.facts_meta[k] for k in reversed(sorted(rt.facts_meta.keys()))]
                cold_dim = rt.embedding_dim if len(rt.memory.dense.vectors) > 0 else self._default_embedding_dim
                cold_mem = _build_cold_memory_from_facts(surviving_facts_rev, embedding_dim=cold_dim)
                cold_serve_digest, cold_memory_digest = _compute_branch_serve_digest(
                    cold_mem, rt.facts_meta, rt.rules
                )
                if cold_memory_digest != post_memory_digest or cold_serve_digest != post_serve_digest:
                    raise JitIntegrityError(
                        f"Hot == Cold self-check FAILED after forget_batch on branch {br!r}."
                    )

            receipt_id = (
                f"rcpt_{utc_now_iso().replace(':', '').replace('-', '').replace('.', '')}_{secrets.token_hex(4)}"
            )
            issued_at_utc = utc_now_iso()

            for eid, c_hash, role_k in excised_details:
                tombstones.add_tombstone(
                    br,
                    item_id=eid,
                    content_hash=c_hash,
                    role_key=role_k,
                    reason=clean_reason,
                    receipt_id=receipt_id,
                    excised_at_utc=issued_at_utc,
                )

            tombstones.save(self.paths.tombstones_path)
            self._persist_runtime_locked(rt)

            batch_splice_meta: Optional[Dict[str, Any]] = None
            if not generate_per_item_proofs and use_native and live_nt is not None:
                try:
                    batch_splice_meta = batch_excise_native_splice(
                        repo_id=self.repo_id,
                        branch=br,
                        live_tree=live_nt,
                        dead_tree=dead_nt,
                        excised_ids=excised_ids,
                    )
                except Exception:
                    rt.live_splice_tree = None
                    rt.dead_splice_tree = None
                    raise
                if verify_cold and len(rt.facts_meta) + len(rt.rules) <= 4096:
                    post_splice_live = _collect_branch_splice_commitments(rt.facts_meta, rt.rules)
                    cold_root = compute_splice_live_root(self.repo_id, br, post_splice_live)
                    if cold_root != batch_splice_meta["post_live_root"]:
                        rt.live_splice_tree = None
                        rt.dead_splice_tree = None
                        raise JitIntegrityError("SPLICE batch Hot == Cold live root mismatch.")

            excised_hashes = sorted(set(c_hash for _, c_hash, _ in excised_details))
            wal_meta: Dict[str, Any] = {
                "batch": True,
                "cascade": bool(cascade),
                "target_ids": ordered_roots,
                "excised_ids": excised_ids,
                "cascade_descendants": cascade_descendants,
                "excised_content_sha256": excised_hashes,
                "reason": clean_reason,
                "pre_serve_digest": pre_serve_digest,
                "post_serve_digest": post_serve_digest,
                "pre_memory_digest": pre_memory_digest,
                "post_memory_digest": post_memory_digest,
                "hot_eq_cold_verified": bool(verify_cold),
            }
            if batch_splice_meta is not None:
                wal_meta["splice_batch_roots"] = batch_splice_meta

            wal_forget = append_wal_event(
                self.paths.wal_path,
                event_type="FORGET",
                branch=br,
                item_id=chosen_primary_root,
                parent_ids=cascade_descendants,
                source_uri="",
                content_sha256=excised_hashes[0] if excised_hashes else "",
                metadata=wal_meta,
            )

            seed32, pub32 = load_ed25519_keypair(self.paths.keys_dir)
            splice_block: Optional[Dict[str, Any]] = None
            if use_splice and generate_per_item_proofs:
                try:
                    splice_block = build_splice_merkle_proof_block(
                        seed32,
                        pub32,
                        repo_id=self.repo_id,
                        branch=br,
                        wal_seq=int(wal_forget["seq"]),
                        pre_live_commitments=pre_splice_live,
                        pre_dead_ids=pre_splice_dead,
                        excised_ids=excised_ids,
                        live_native_tree=live_nt,
                        dead_native_tree=dead_nt,
                    )
                except Exception:
                    rt.live_splice_tree = None
                    rt.dead_splice_tree = None
                    raise
                if verify_cold and len(rt.facts_meta) + len(rt.rules) <= 2048:
                    post_splice_live = _collect_branch_splice_commitments(rt.facts_meta, rt.rules)
                    cold_splice_live_root = compute_splice_live_root(self.repo_id, br, post_splice_live)
                    if cold_splice_live_root != splice_block["post_live_root"]:
                        rt.live_splice_tree = None
                        rt.dead_splice_tree = None
                        raise JitIntegrityError("SPLICE Hot == Cold live root mismatch after forget_batch.")

            receipt = sign_deletion_receipt(
                seed32,
                pub32,
                receipt_id=receipt_id,
                repo_id=self.repo_id,
                branch=br,
                root_item_id=chosen_primary_root,
                excised_ids=excised_ids,
                cascade=bool(cascade),
                cascade_descendants=cascade_descendants,
                excised_content_sha256=excised_hashes,
                reason=clean_reason,
                issued_at_utc=issued_at_utc,
                pre_serve_digest=pre_serve_digest,
                post_serve_digest=post_serve_digest,
                pre_memory_digest=pre_memory_digest,
                post_memory_digest=post_memory_digest,
                surviving_fact_count=len(rt.facts_meta),
                surviving_rule_count=len(rt.rules),
                hot_eq_cold_verified=bool(verify_cold),
                del_sha_zero=bool(verify_cold),
                sticky_cstar_locked=True,
                wal_seq=int(wal_forget["seq"]),
                wal_tip_hash=str(wal_forget["event_hash"]),
                splice_merkle_proof=splice_block,
            )

            ok_self, errs_self = verify_deletion_receipt(
                receipt,
                expected_public_key=self.issuer_public_key_hex,
                require_hot_eq_cold=bool(verify_cold),
            )
            if not ok_self:
                raise JitIntegrityError(f"Self-verification of batch receipt failed: {errs_self}")

            archived_path = self.paths.receipt_path(receipt_id)
            atomic_write_json(archived_path, receipt)

            exported_path_str: Optional[str] = None
            if receipt_path is not None:
                exp_p = Path(receipt_path).expanduser().resolve()
                atomic_write_json(exp_p, receipt)
                exported_path_str = str(exp_p)

            receipt_sha = sha256_bytes(canonical_json_bytes(receipt))
            append_wal_event(
                self.paths.wal_path,
                event_type="RECEIPT_ISSUED",
                branch=br,
                item_id=receipt_id,
                parent_ids=excised_ids,
                source_uri=str(archived_path),
                content_sha256=receipt_sha,
                metadata={
                    "root_item_id": chosen_primary_root,
                    "for_wal_seq": int(wal_forget["seq"]),
                    "post_serve_digest": post_serve_digest,
                    "witness_requested": witness_url is not None,
                    "batch_count": len(excised_ids),
                },
            )

            if witness_url is not None:
                witness_envelope = request_external_witness(witness_url, receipt)
                receipt["external_witness"] = witness_envelope
                atomic_write_json(archived_path, receipt)
                if exported_path_str is not None:
                    atomic_write_json(Path(exported_path_str), receipt)
        except Exception:
            self._runtimes.pop(br, None)
            raise

        return ForgetResult(
            branch=br,
            root_item_id=chosen_primary_root,
            excised_ids=tuple(excised_ids),
            cascade_descendants=tuple(cascade_descendants),
            pre_serve_digest=pre_serve_digest,
            post_serve_digest=post_serve_digest,
            pre_memory_digest=pre_memory_digest,
            post_memory_digest=post_memory_digest,
            hot_eq_cold_verified=bool(verify_cold),
            sticky_cstar_locked=True,
            receipt_id=receipt_id,
            receipt_file=str(archived_path),
            exported_receipt_path=exported_path_str,
            receipt=receipt,
        )

    def forget(
        self,
        item_id: str,
        *,
        branch: Optional[str] = None,
        cascade: bool = True,
        reason: str = "user_forget",
        receipt_path: Optional[Union[str, Path]] = None,
        witness_url: Optional[str] = None,
        all_branches: bool = False,
        verify_cold: bool = True,
    ) -> ForgetResult:
        """Exact `Hot == Cold` unlearning with provenance cascade, Sticky C* lock, and Ed25519 receipt."""
        sid = validate_item_id(item_id)
        if type(cascade) is not bool:
            raise ValueError("cascade must be a strict bool.")
        if type(all_branches) is not bool:
            raise ValueError("all_branches must be a strict bool.")
        if type(verify_cold) is not bool:
            raise ValueError("verify_cold must be a strict bool.")
        clean_reason = validate_reason(reason)
        if witness_url is not None:
            validate_witness_url(witness_url)

        with self._lock, self._repo_lock():
            primary_br = self._resolve_branch_locked(branch)
            if not all_branches:
                return self._forget_single_branch_locked(
                    br=primary_br,
                    sid=sid,
                    cascade=cascade,
                    reason=clean_reason,
                    receipt_path=receipt_path,
                    witness_url=witness_url,
                    verify_cold=verify_cold,
                )

            all_brs = list_branches(self.paths)
            branches_with_sid: List[str] = []
            root_content_hashes: Set[str] = set()
            for br_name in all_brs:
                rt = self._get_runtime_locked(br_name)
                if sid in rt.facts_meta:
                    branches_with_sid.append(br_name)
                    root_content_hashes.add(compute_content_sha256(str(rt.facts_meta[sid]["text"])))
                elif sid in rt.rules:
                    branches_with_sid.append(br_name)
                    root_content_hashes.add(compute_content_sha256(str(rt.rules[sid]["text"])))

            if not branches_with_sid:
                raise JitNotFoundError(f"Item {sid!r} not found on any branch.")

            # Find every branch holding `sid` OR any alias copy with matching normalized content hash
            # so zero alias plaintext survives on sibling branches and no sibling branch gets bricked.
            branch_targets: Dict[str, List[str]] = {}
            for br_name in all_brs:
                rt = self._get_runtime_locked(br_name)
                matched: Set[str] = set()
                for fid, meta in rt.facts_meta.items():
                    if fid == sid or compute_content_sha256(str(meta["text"])) in root_content_hashes:
                        matched.add(fid)
                for rid, meta in rt.rules.items():
                    if rid == sid or compute_content_sha256(str(meta["text"])) in root_content_hashes:
                        matched.add(rid)
                if matched:
                    branch_targets[br_name] = sorted(matched)

            lead_br = primary_br if primary_br in branch_targets else branches_with_sid[0]
            ordered_targets = [lead_br] + [b for b in sorted(branch_targets.keys()) if b != lead_br]
            primary_res: Optional[ForgetResult] = None
            extra_receipts: List[Dict[str, Any]] = []

            for idx, br_name in enumerate(ordered_targets):
                targets_for_br = branch_targets[br_name]
                if len(targets_for_br) == 1:
                    res = self._forget_single_branch_locked(
                        br=br_name,
                        sid=targets_for_br[0],
                        cascade=cascade,
                        reason=clean_reason,
                        receipt_path=receipt_path if idx == 0 else None,
                        witness_url=witness_url,
                        verify_cold=verify_cold,
                    )
                else:
                    res = self._forget_batch_locked(
                        br=br_name,
                        root_targets=targets_for_br,
                        primary_root_id=(sid if sid in targets_for_br else targets_for_br[0]),
                        cascade=cascade,
                        reason=clean_reason,
                        receipt_path=receipt_path if idx == 0 else None,
                        witness_url=witness_url,
                        generate_per_item_proofs=True,
                        verify_cold=verify_cold,
                    )
                if idx == 0:
                    primary_res = res
                else:
                    extra_receipts.append(res.receipt)

            # Propagate Sticky C* tombstones ONLY for the globally targeted `sid` and its root
            # content hashes (guaranteed absent from every branch's D_serve after the loop above);
            # never inject branch-local cascade descendant IDs onto unrelated sibling branches.
            # Persist tombstones.json BEFORE mutating cached sibling runtimes, and evict on failure.
            tombstones = self._load_tombstones_locked()
            tombstones_changed = False
            propagated_branches: List[Tuple[str, bool]] = []
            for br_name in all_brs:
                bucket = tombstones.ensure_branch(br_name)
                id_added = sid not in bucket["item_ids"]
                hashes_added = not root_content_hashes.issubset(bucket["content_sha256"])
                if id_added or hashes_added:
                    bucket["item_ids"].add(sid)
                    bucket["content_sha256"].update(root_content_hashes)
                    tombstones_changed = True
                    propagated_branches.append((br_name, id_added))
            if tombstones_changed:
                try:
                    tombstones.save(self.paths.tombstones_path)
                    for br_name, id_added in propagated_branches:
                        if br_name in self._runtimes:
                            with self._runtimes[br_name].cstar._lock:
                                self._runtimes[br_name].cstar.tombstoned_skills.add(sid)
                                self._runtimes[br_name].cstar._revision += 1
                            if id_added:
                                self._runtimes[br_name].dead_splice_tree = None
                    for br_name, rt_cached in list(self._runtimes.items()):
                        bpath = self.paths.branch_path(br_name)
                        if bpath.is_file():
                            rt_cached.disk_sig = _file_signature(bpath, self.paths.tombstones_path)
                except Exception:
                    for br_name in all_brs:
                        self._runtimes.pop(br_name, None)
                    raise

            if primary_res is None:
                raise JitIntegrityError("Unexpected empty primary forget result.")
            return ForgetResult(
                branch=primary_res.branch,
                root_item_id=primary_res.root_item_id,
                excised_ids=primary_res.excised_ids,
                cascade_descendants=primary_res.cascade_descendants,
                pre_serve_digest=primary_res.pre_serve_digest,
                post_serve_digest=primary_res.post_serve_digest,
                pre_memory_digest=primary_res.pre_memory_digest,
                post_memory_digest=primary_res.post_memory_digest,
                hot_eq_cold_verified=primary_res.hot_eq_cold_verified,
                sticky_cstar_locked=primary_res.sticky_cstar_locked,
                receipt_id=primary_res.receipt_id,
                receipt_file=primary_res.receipt_file,
                exported_receipt_path=primary_res.exported_receipt_path,
                receipt=primary_res.receipt,
                extra_branch_receipts=tuple(extra_receipts),
            )

    def forget_batch(
        self,
        item_ids: Sequence[str],
        *,
        branch: Optional[str] = None,
        cascade: bool = True,
        reason: str = "gdpr_batch_forget",
        receipt_path: Optional[Union[str, Path]] = None,
        witness_url: Optional[str] = None,
        generate_per_item_proofs: bool = True,
        verify_cold: bool = True,
    ) -> ForgetResult:
        """Atomically excise a batch of items (plus provenance cascades) with C99 `NativeSpliceTree`.

        When `generate_per_item_proofs=True` (default), produces a full `v2` receipt containing
        compact `~1.3 KiB` SPLICE dual-tree proofs for every excised ID.
        When `generate_per_item_proofs=False` (for massive bulk GDPR storms), accelerates live
        radix excision via freestanding C99 `NativeSpliceTree.delete_batch` (sub-second for 200k
        leaves) and commits the exact pre/post SPLICE roots to the audit WAL.
        """
        if not item_ids:
            raise ValueError("item_ids must be a non-empty sequence.")
        if type(cascade) is not bool:
            raise ValueError("cascade must be a strict bool.")
        if type(generate_per_item_proofs) is not bool:
            raise ValueError("generate_per_item_proofs must be a strict bool.")
        if type(verify_cold) is not bool:
            raise ValueError("verify_cold must be a strict bool.")
        clean_reason = validate_reason(reason)
        if witness_url is not None:
            validate_witness_url(witness_url)
        root_targets = sorted(set(validate_item_id(x) for x in item_ids))

        with self._lock, self._repo_lock():
            br = self._resolve_branch_locked(branch)
            return self._forget_batch_locked(
                br=br,
                root_targets=root_targets,
                primary_root_id=root_targets[0],
                cascade=cascade,
                reason=clean_reason,
                receipt_path=receipt_path,
                witness_url=witness_url,
                generate_per_item_proofs=generate_per_item_proofs,
                verify_cold=verify_cold,
            )

    def branch_create(self, name: str, *, from_branch: Optional[str] = None) -> Dict[str, Any]:
        """Create a new isolated memory branch forked from `from_branch` (default: HEAD)."""
        new_br = validate_branch_name(name)
        with self._lock, self._repo_lock():
            src_br = self._resolve_branch_locked(from_branch)
            if self.paths.branch_path(new_br).is_file():
                raise JitBranchError(f"Branch {new_br!r} already exists.")

            src_data = read_branch_serve(self.paths, src_br)
            has_dense = any(f.get("embedding_f64_b64") is not None for f in src_data["facts"])

            # Inherit & persist source branch Sticky C* tombstones BEFORE creating the branch
            # serve file so a mid-fork crash can NEVER spawn a tombstone-free branch that
            # resurrects forgotten secrets!
            tombstones = self._load_tombstones_locked()
            tombstones.inherit_branch(src_br, new_br)
            try:
                tombstones.save(self.paths.tombstones_path)

                write_branch_serve(
                    self.paths,
                    branch=new_br,
                    embedding_dim=(int(src_data["embedding_dim"]) if has_dense else self._default_embedding_dim),
                    facts=src_data["facts"],
                    rules=src_data["rules"],
                )

                rt_new = self._get_runtime_locked(new_br)
                serve_digest, mem_digest = _compute_branch_serve_digest(
                    rt_new.memory, rt_new.facts_meta, rt_new.rules
                )

                wal_ev = append_wal_event(
                    self.paths.wal_path,
                    event_type="BRANCH_CREATE",
                    branch=new_br,
                    item_id=new_br,
                    parent_ids=(src_br,),
                    source_uri=f"jit://branch/{src_br}",
                    content_sha256="",
                    metadata={
                        "from_branch": src_br,
                        "fact_count": len(rt_new.facts_meta),
                        "rule_count": len(rt_new.rules),
                        "serve_digest": serve_digest,
                    },
                )
            except Exception:
                self._runtimes.pop(new_br, None)
                raise

            return {
                "branch": new_br,
                "from_branch": src_br,
                "fact_count": len(rt_new.facts_meta),
                "rule_count": len(rt_new.rules),
                "serve_digest": serve_digest,
                "memory_digest": mem_digest,
                "wal_seq": int(wal_ev["seq"]),
            }

    def checkout(self, name: str) -> Dict[str, Any]:
        """Switch active HEAD workspace to an existing branch."""
        target = validate_branch_name(name)
        with self._lock, self._repo_lock():
            if not self.paths.branch_path(target).is_file():
                raise JitBranchError(f"Branch {target!r} does not exist.")
            prev = read_head(self.paths)
            write_head(self.paths, target)
            rt = self._get_runtime_locked(target)
            serve_digest, mem_digest = _compute_branch_serve_digest(rt.memory, rt.facts_meta, rt.rules)
            return {
                "previous_branch": prev,
                "branch": target,
                "fact_count": len(rt.facts_meta),
                "rule_count": len(rt.rules),
                "serve_digest": serve_digest,
                "memory_digest": mem_digest,
            }

    def list_branches(self) -> Dict[str, Any]:
        """List all branches and active HEAD."""
        with self._lock, self._repo_lock():
            head = read_head(self.paths)
            branches = list_branches(self.paths)
            return {
                "head": head,
                "branches": branches,
            }

    def log(self, *, limit: int = 20, branch: Optional[str] = None) -> List[Dict[str, Any]]:
        """Return recent audit WAL events in reverse chronological order (newest first)."""
        lim = max(0, int(limit))
        with self._lock, self._repo_lock():
            events = read_wal_events(self.paths.wal_path, tolerate_torn_tail=True)
            if branch is not None:
                br = validate_branch_name(branch)
                events = [ev for ev in events if ev.get("branch") == br]
            events_desc = list(reversed(events))
            return events_desc[:lim] if lim > 0 else []

    def status(self, *, branch: Optional[str] = None) -> BranchStatus:
        """Return complete status summary for the active or specified branch."""
        with self._lock, self._repo_lock():
            head = read_head(self.paths)
            br = self._resolve_branch_locked(branch)
            rt = self._get_runtime_locked(br)
            tombstones = self._load_tombstones_locked()
            serve_digest, mem_digest = _compute_branch_serve_digest(rt.memory, rt.facts_meta, rt.rules)
            wal_events = read_wal_events(self.paths.wal_path, tolerate_torn_tail=True)
            receipt_files = (
                [p for p in self.paths.receipts_dir.iterdir() if p.is_file() and p.suffix == ".json"]
                if self.paths.receipts_dir.is_dir()
                else []
            )
            return BranchStatus(
                repo_id=self.repo_id,
                repo_path=str(self.paths.root),
                branch=br,
                head=head,
                branches=tuple(list_branches(self.paths)),
                fact_count=len(rt.facts_meta),
                dense_fact_count=len(rt.memory.dense.vectors),
                rule_count=len(rt.rules),
                branch_tombstone_count=len(tombstones.branch_item_ids(br)),
                total_tombstone_count=len(tombstones.all_item_ids()),
                receipt_count=len(receipt_files),
                wal_events=len(wal_events),
                serve_digest=serve_digest,
                memory_digest=mem_digest,
                issuer_public_key=self.issuer_public_key_hex,
                ed25519_provider=ED25519_PROVIDER,
                splice_backend=str(splice_backend_info()["backend"]),
            )

    def verify(
        self,
        *,
        branch: Optional[str] = None,
        receipt_path: Optional[Union[str, Path]] = None,
        permutations: int = 10,
        seed: int = 20261218,
        allow_cross_branch_receipt: bool = False,
    ) -> VerifyResult:
        """Verify WAL chain, `Hot == Cold` across k! permutations, D_serve isolation, and Ed25519 receipts."""
        n_perms = max(1, int(permutations))
        errors: List[str] = []

        with self._lock, self._repo_lock():
            br = self._resolve_branch_locked(branch)

            # 1) Audit WAL hash-chain integrity (fail-closed on torn trailing lines or tampering)
            wal_ok, wal_count, wal_tip, wal_errors = verify_wal_chain(self.paths.wal_path)
            errors.extend(wal_errors)

            wal_events: List[Dict[str, Any]] = []
            if self.paths.wal_path.is_file():
                try:
                    wal_events = read_wal_events(self.paths.wal_path, tolerate_torn_tail=True)
                except JitIntegrityError:
                    wal_events = []

            # Replay WAL FORGET + BRANCH_CREATE inheritance + init embedding_dim for cross-checks
            wal_init_embedding_dim: Optional[int] = None
            expected_tomb_ids_by_branch: Dict[str, Set[str]] = {}
            expected_tomb_hashes_by_branch: Dict[str, Set[str]] = {}
            wal_receipt_events: List[Dict[str, Any]] = []
            for ev in wal_events:
                ev_type = ev.get("event_type")
                ev_br = ev.get("branch")
                ev_meta = ev.get("metadata") if isinstance(ev.get("metadata"), dict) else {}
                if ev_type == "BRANCH_CREATE" and isinstance(ev_br, str):
                    src_br = ev_meta.get("from_branch")
                    if ev.get("source_uri") == "jit://init" and src_br is None:
                        raw_dim = ev_meta.get("embedding_dim")
                        if type(raw_dim) is int and raw_dim > 0:
                            wal_init_embedding_dim = raw_dim
                    elif isinstance(src_br, str) and src_br:
                        expected_tomb_ids_by_branch.setdefault(ev_br, set()).update(
                            expected_tomb_ids_by_branch.get(src_br, set())
                        )
                        expected_tomb_hashes_by_branch.setdefault(ev_br, set()).update(
                            expected_tomb_hashes_by_branch.get(src_br, set())
                        )
                elif ev_type == "FORGET" and isinstance(ev_br, str):
                    excised_ids_meta = ev_meta.get("excised_ids")
                    ids_in_ev = (
                        [str(x) for x in excised_ids_meta if isinstance(x, str) and x]
                        if isinstance(excised_ids_meta, list)
                        else []
                    )
                    ev_item_id = ev.get("item_id")
                    if isinstance(ev_item_id, str) and ev_item_id and ev_item_id not in ids_in_ev:
                        ids_in_ev.append(ev_item_id)
                    expected_tomb_ids_by_branch.setdefault(ev_br, set()).update(ids_in_ev)

                    hashes_meta = ev_meta.get("excised_content_sha256")
                    hashes_in_ev = (
                        [str(x) for x in hashes_meta if isinstance(x, str) and x]
                        if isinstance(hashes_meta, list)
                        else []
                    )
                    ev_chash = ev.get("content_sha256")
                    if isinstance(ev_chash, str) and ev_chash and ev_chash not in hashes_in_ev:
                        hashes_in_ev.append(ev_chash)
                    expected_tomb_hashes_by_branch.setdefault(ev_br, set()).update(hashes_in_ev)
                elif ev_type == "RECEIPT_ISSUED":
                    wal_receipt_events.append(ev)

            # 2) Load repo config, tombstones (fail-closed if wiped/truncated/corrupted),
            #    live hot runtime, AND pure D_serve file independently
            hot_eq_cold_ok = True
            zero_leak_ok = True

            try:
                cfg = read_repo_config(self.paths)
                default_dim = int(cfg["embedding_dim"])
            except JitIntegrityError as exc:
                hot_eq_cold_ok = False
                errors.append(str(exc))
                default_dim = self._default_embedding_dim

            if wal_init_embedding_dim is not None and default_dim != wal_init_embedding_dim:
                hot_eq_cold_ok = False
                errors.append(
                    f"Repo config embedding_dim={default_dim} does not match WAL init "
                    f"embedding_dim={wal_init_embedding_dim}."
                )

            tombstones: Optional[TombstoneRegistry] = None
            try:
                tombstones = self._load_tombstones_locked()
            except JitIntegrityError as exc:
                zero_leak_ok = False
                errors.append(f"Sticky C* tombstones integrity failure: {exc}")

            serve_data = read_branch_serve(self.paths, br)
            facts_list = list(serve_data["facts"])
            has_dense = any(f.get("embedding_f64_b64") is not None for f in facts_list)
            stored_dim = int(serve_data["embedding_dim"])
            dim_e = stored_dim if has_dense else default_dim
            if not has_dense and stored_dim != default_dim:
                hot_eq_cold_ok = False
                errors.append(
                    f"D_serve branch {br!r} has 0 dense facts but leaked non-default "
                    f"embedding_dim={stored_dim} (expected {default_dim})."
                )

            # Pure D_serve reload (reads ZERO files from .jit/audit/)
            try:
                pure_serve_mem = self.load_branch_memory(br)
            except JitIntegrityError as exc:
                hot_eq_cold_ok = False
                errors.append(str(exc))
                pure_serve_mem = _build_cold_memory_from_facts(facts_list, embedding_dim=dim_e)
            pure_mem_digest = pure_serve_mem.canonical_digest()

            rt: Optional[_BranchRuntime] = None
            if tombstones is not None:
                try:
                    rt = self._get_runtime_locked(br)
                except JitIntegrityError as exc:
                    zero_leak_ok = False
                    errors.append(str(exc))

            if rt is not None:
                hot_serve_digest, hot_mem_digest = _compute_branch_serve_digest(rt.memory, rt.facts_meta, rt.rules)
            else:
                serve_facts_meta = {str(f["item_id"]): f for f in facts_list}
                serve_rules_map = {str(r["item_id"]): r for r in serve_data["rules"]}
                hot_serve_digest, hot_mem_digest = _compute_branch_serve_digest(
                    pure_serve_mem, serve_facts_meta, serve_rules_map
                )

            if pure_mem_digest != hot_mem_digest:
                hot_eq_cold_ok = False
                errors.append(
                    f"Pure D_serve load digest mismatch: pure={pure_mem_digest} != hot={hot_mem_digest}"
                )

            # Test n_perms random k! survivor insertion orders against canonical embedding_dim
            prng = random.Random(int(seed))
            for perm_idx in range(n_perms):
                perm_facts = list(facts_list)
                if perm_idx == 0:
                    perm_facts.reverse()
                else:
                    prng.shuffle(perm_facts)
                cold_mem = _build_cold_memory_from_facts(perm_facts, embedding_dim=dim_e)
                cold_facts_meta = {str(f["item_id"]): f for f in perm_facts}
                cold_rules = {str(r["item_id"]): r for r in serve_data["rules"]}
                cold_serve_dig, cold_mem_dig = _compute_branch_serve_digest(cold_mem, cold_facts_meta, cold_rules)
                if cold_mem_dig != hot_mem_digest or cold_serve_dig != hot_serve_digest:
                    hot_eq_cold_ok = False
                    errors.append(
                        f"Hot == Cold mismatch on k! permutation {perm_idx}: "
                        f"cold_mem={cold_mem_dig} vs hot_mem={hot_mem_digest}"
                    )
                    break

            # 3) Zero tombstoned items / hashes / dangling parent references in D_serve
            #    AND WAL FORGET vs tombstones.json completeness cross-check (blocks wipe/truncation bypass!)
            if tombstones is not None:
                for t_br, req_ids in sorted(expected_tomb_ids_by_branch.items()):
                    present_ids = tombstones.branch_item_ids(t_br)
                    missing_ids = sorted(req_ids - present_ids)
                    if missing_ids:
                        zero_leak_ok = False
                        errors.append(
                            f"tombstones.json missing WAL-forgotten item_id(s) on branch {t_br!r}: {missing_ids}"
                        )
                for t_br, req_hashes in sorted(expected_tomb_hashes_by_branch.items()):
                    present_hashes = tombstones.branch_content_hashes(t_br)
                    missing_hashes = sorted(req_hashes - present_hashes)
                    if missing_hashes:
                        zero_leak_ok = False
                        errors.append(
                            f"tombstones.json missing WAL-forgotten content_sha256(s) on branch {t_br!r}: "
                            f"{[h[:16] + '...' for h in missing_hashes]}"
                        )
                tomb_ids = tombstones.branch_item_ids(br) | expected_tomb_ids_by_branch.get(br, set())
                tomb_hashes = tombstones.branch_content_hashes(br) | expected_tomb_hashes_by_branch.get(br, set())
            else:
                tomb_ids = set(expected_tomb_ids_by_branch.get(br, set()))
                tomb_hashes = set(expected_tomb_hashes_by_branch.get(br, set()))

            for f in serve_data["facts"]:
                fid = str(f["item_id"])
                fhash = compute_content_sha256(str(f["text"]))
                if fid in tomb_ids:
                    zero_leak_ok = False
                    errors.append(f"Tombstoned fact ID {fid!r} leaked into D_serve branch {br!r}.")
                if fhash in tomb_hashes:
                    zero_leak_ok = False
                    errors.append(f"Tombstoned content hash {fhash[:16]}... leaked in fact {fid!r} on branch {br!r}.")
                for p_id in f.get("parents", ()):
                    if p_id in tomb_ids:
                        zero_leak_ok = False
                        errors.append(f"Tombstoned parent reference {p_id!r} leaked in fact {fid!r} on branch {br!r}.")

            for r in serve_data["rules"]:
                rid = str(r["item_id"])
                rhash = compute_content_sha256(str(r["text"]))
                if rid in tomb_ids:
                    zero_leak_ok = False
                    errors.append(f"Tombstoned rule ID {rid!r} leaked into D_serve branch {br!r}.")
                if rhash in tomb_hashes:
                    zero_leak_ok = False
                    errors.append(f"Tombstoned content hash {rhash[:16]}... leaked in rule {rid!r} on branch {br!r}.")
                for p_id in r.get("parents", ()):
                    if p_id in tomb_ids:
                        zero_leak_ok = False
                        errors.append(f"Tombstoned parent reference {p_id!r} leaked in rule {rid!r} on branch {br!r}.")

            # 4) Offline Ed25519 + SPLICE dual-tree receipt verification
            #    Always pin this repo's issuer_public_key + repo_id, verify explicit receipt's branch,
            #    always audit archived receipts in `.jit/audit/receipts/` (never skip!), AND
            #    cross-check every WAL RECEIPT_ISSUED event against archived `receipts/` (blocks wipe bypass!).
            receipts_ok = True
            receipts_checked = 0
            splice_v2_seen = 0
            splice_v2_all_ok = True
            splice_total_bytes = 0
            seen_splice_receipt_ids: Set[str] = set()
            archived_verified: Dict[str, Tuple[bool, Optional[Dict[str, Any]]]] = {}
            resolved_receipts_dir = self.paths.receipts_dir.resolve()

            def _record_splice(r_ok_flag: bool, r_data_obj: Optional[Dict[str, Any]]) -> None:
                nonlocal splice_v2_seen, splice_v2_all_ok, splice_total_bytes
                if isinstance(r_data_obj, dict) and r_data_obj.get("schema_version") == DELETION_RECEIPT_SCHEMA_V2:
                    splice_v2_seen += 1
                    if not r_ok_flag:
                        splice_v2_all_ok = False
                    smp = r_data_obj.get("splice_merkle_proof")
                    if isinstance(smp, dict) and type(smp.get("proof_bytes")) is int:
                        rid_val = r_data_obj.get("receipt_id")
                        if type(rid_val) is str and rid_val:
                            if rid_val not in seen_splice_receipt_ids:
                                seen_splice_receipt_ids.add(rid_val)
                                splice_total_bytes += int(smp["proof_bytes"])
                        else:
                            splice_total_bytes += int(smp["proof_bytes"])

            resolved_explicit: Optional[Path] = None
            if receipt_path is not None:
                exp_rpath = Path(receipt_path).expanduser()
                resolved_explicit = exp_rpath.resolve()
                r_ok, r_errs, r_data = verify_deletion_receipt_file(
                    exp_rpath,
                    expected_public_key=self.issuer_public_key_hex,
                )
                r_errs = list(r_errs)
                if isinstance(r_data, dict):
                    if r_data.get("repo_id") != self.repo_id:
                        r_ok = False
                        r_errs.append(
                            f"Receipt repo_id {r_data.get('repo_id')!r} does not match repository repo_id {self.repo_id!r}."
                        )
                    if not allow_cross_branch_receipt and r_data.get("branch") != br:
                        r_ok = False
                        r_errs.append(
                            f"Receipt branch {r_data.get('branch')!r} does not match verified branch {br!r}."
                        )
                receipts_checked += 1
                _record_splice(r_ok, r_data)
                if resolved_explicit.parent == resolved_receipts_dir and resolved_explicit.suffix == ".json":
                    archived_verified[resolved_explicit.stem] = (r_ok, r_data)
                if not r_ok:
                    receipts_ok = False
                    errors.extend(f"[receipt {receipt_path}] {e}" for e in r_errs)

            if self.paths.receipts_dir.is_dir():
                archived = sorted(
                    (p for p in self.paths.receipts_dir.iterdir() if p.is_file() and p.suffix == ".json"),
                    key=lambda p: p.name,
                )
                for rfile in archived:
                    if resolved_explicit is not None and rfile.resolve() == resolved_explicit:
                        continue
                    r_ok, r_errs, r_data = verify_deletion_receipt_file(
                        rfile,
                        expected_public_key=self.issuer_public_key_hex,
                    )
                    r_errs = list(r_errs)
                    if isinstance(r_data, dict) and r_data.get("repo_id") != self.repo_id:
                        r_ok = False
                        r_errs.append(
                            f"Archived receipt repo_id {r_data.get('repo_id')!r} does not match repository repo_id {self.repo_id!r}."
                        )
                    receipts_checked += 1
                    _record_splice(r_ok, r_data)
                    archived_verified[rfile.stem] = (r_ok, r_data)
                    if not r_ok:
                        receipts_ok = False
                        errors.extend(f"[receipt {rfile.name}] {e}" for e in r_errs)

            # Cross-check WAL RECEIPT_ISSUED events against archived receipts on disk
            for ev in wal_receipt_events:
                rcpt_id = ev.get("item_id")
                expected_sha = ev.get("content_sha256")
                ev_br = ev.get("branch")
                ev_meta = ev.get("metadata") if isinstance(ev.get("metadata"), dict) else {}
                if not isinstance(rcpt_id, str) or not rcpt_id:
                    receipts_ok = False
                    errors.append(f"WAL RECEIPT_ISSUED event seq={ev.get('seq')!r} has invalid receipt item_id.")
                    continue
                if rcpt_id not in archived_verified:
                    receipts_ok = False
                    errors.append(
                        f"Missing archived receipt for WAL RECEIPT_ISSUED {rcpt_id!r} "
                        f"(expected {self.paths.receipt_path(rcpt_id).name})."
                    )
                    continue
                r_ok_flag, r_data_obj = archived_verified[rcpt_id]
                if not r_ok_flag or not isinstance(r_data_obj, dict):
                    receipts_ok = False
                    continue
                if r_data_obj.get("receipt_id") != rcpt_id:
                    receipts_ok = False
                    errors.append(
                        f"Archived receipt {rcpt_id!r} internal receipt_id mismatch: "
                        f"{r_data_obj.get('receipt_id')!r} != {rcpt_id!r}."
                    )
                if isinstance(ev_br, str) and r_data_obj.get("branch") != ev_br:
                    receipts_ok = False
                    errors.append(
                        f"Archived receipt {rcpt_id!r} branch mismatch against WAL RECEIPT_ISSUED: "
                        f"{r_data_obj.get('branch')!r} != {ev_br!r}."
                    )
                if is_lower_hex(expected_sha, 64):
                    actual_sha = sha256_bytes(canonical_json_bytes(r_data_obj))
                    sha_ok = hmac.compare_digest(actual_sha.encode("ascii"), str(expected_sha).encode("ascii"))
                    if (
                        not sha_ok
                        and r_data_obj.get("external_witness") is not None
                        and bool(ev_meta.get("witness_requested"))
                    ):
                        unwitnessed = dict(r_data_obj)
                        unwitnessed["external_witness"] = None
                        unwitnessed_sha = sha256_bytes(canonical_json_bytes(unwitnessed))
                        sha_ok = hmac.compare_digest(
                            unwitnessed_sha.encode("ascii"), str(expected_sha).encode("ascii")
                        )
                    if not sha_ok:
                        receipts_ok = False
                        errors.append(
                            f"Archived receipt {rcpt_id!r} SHA-256 mismatch against WAL RECEIPT_ISSUED "
                            f"(seq={ev.get('seq')})."
                        )

            overall_ok = bool(wal_ok and hot_eq_cold_ok and zero_leak_ok and receipts_ok and len(errors) == 0)
            return VerifyResult(
                ok=overall_ok,
                repo_id=self.repo_id,
                branch=br,
                wal_ok=wal_ok,
                wal_event_count=wal_count,
                wal_tip_hash=wal_tip,
                hot_eq_cold_ok=hot_eq_cold_ok,
                permutations_tested=n_perms,
                del_sha_zero=hot_eq_cold_ok,
                serve_digest=hot_serve_digest,
                memory_digest=hot_mem_digest,
                zero_tombstone_leak_ok=zero_leak_ok,
                receipts_ok=receipts_ok,
                receipts_checked=receipts_checked,
                errors=tuple(errors),
                splice_merkle_verified=bool(splice_v2_seen > 0 and splice_v2_all_ok),
                proof_bytes=splice_total_bytes if splice_v2_seen > 0 else None,
                splice_backend=str(splice_backend_info()["backend"]),
            )


def verify_receipt_offline(
    receipt_path: Union[str, Path],
    *,
    expected_public_key: Optional[str] = None,
    require_hot_eq_cold: bool = True,
) -> Dict[str, Any]:
    """Standalone offline Ed25519 + SPLICE deletion receipt verifier (requires ZERO repo state)."""
    ok, errs, data = verify_deletion_receipt_file(
        Path(receipt_path),
        expected_public_key=expected_public_key,
        require_hot_eq_cold=require_hot_eq_cold,
    )
    has_splice = (
        isinstance(data, dict)
        and data.get("schema_version") == DELETION_RECEIPT_SCHEMA_V2
        and isinstance(data.get("splice_merkle_proof"), dict)
    )
    proof_bytes_val = (
        int(data["splice_merkle_proof"]["proof_bytes"])
        if has_splice and type(data["splice_merkle_proof"].get("proof_bytes")) is int
        else None
    )
    out: Dict[str, Any] = {
        "ok": ok,
        "receipt_path": str(Path(receipt_path)),
        "schema_version": data.get("schema_version") if isinstance(data, dict) else None,
        "receipt_id": data.get("receipt_id") if isinstance(data, dict) else None,
        "repo_id": data.get("repo_id") if isinstance(data, dict) else None,
        "branch": data.get("branch") if isinstance(data, dict) else None,
        "issuer_public_key": data.get("issuer_public_key") if isinstance(data, dict) else None,
        "splice_merkle_verified": bool(ok and has_splice),
        "splice_backend": str(splice_backend_info()["backend"]),
        "errors": errs,
    }
    if proof_bytes_val is not None:
        out["proof_bytes"] = proof_bytes_val
    return out


__all__ = [
    "BranchStatus",
    "CommitResult",
    "FactRecord",
    "ForgetResult",
    "JitRepo",
    "QueryHit",
    "QueryResult",
    "RuleRecord",
    "VerifyResult",
    "resolve_jit_dir",
    "verify_receipt_offline",
]

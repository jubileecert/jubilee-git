"""Cryptographic primitives, Ed25519 deletion receipts (v1 + v2 SPLICE dual-tree), and optional external witnessing.

Built strictly on public Apache-2.0 `jubilee_ai._ed25519`, `jubilee_ai.audit_ledger`,
`jubilee_ai.hybrid_memory`, and (when installed on `jubilee-ai >= 10.2.0`)
`jubilee_ai.splice_radix` plus Python stdlib. Zero `assert` statements (`python -O -B` safe).
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from jubilee_ai._ed25519 import (
    ED25519_PROVIDER,
    ed25519_is_valid_public_key,
    ed25519_public_key,
    ed25519_sign,
    ed25519_verify,
)
from jubilee_ai.audit_ledger import (
    canonical_json_bytes,
    loads_strict_json,
    sha256_bytes,
)
from jubilee_ai.hybrid_memory import _normalize_bm25_text

try:
    from jubilee_ai import splice_radix as _splice_radix

    _HAS_SPLICE_RADIX: bool = True
    _HAS_NATIVE_SPLICE_API: bool = hasattr(_splice_radix, "NativeSpliceTree") and hasattr(
        _splice_radix, "load_native_splice_lib"
    )
except ImportError:  # pragma: no cover - graceful compatibility with jubilee-ai < 10.2.0
    _splice_radix = None  # type: ignore[assignment]
    _HAS_SPLICE_RADIX = False
    _HAS_NATIVE_SPLICE_API = False

from . import __version__
from .errors import JitIntegrityError, JitWitnessError

DELETION_RECEIPT_SCHEMA_V1: str = "jubilee.git.deletion_receipt.v1"
DELETION_RECEIPT_DOMAIN_TAG_V1: str = "JUBILEE-GIT-DELETION-RECEIPT-V1\x00"
DELETION_RECEIPT_SCHEMA_V2: str = "jubilee.git.deletion_receipt.v2"
DELETION_RECEIPT_DOMAIN_TAG_V2: str = "JUBILEE-GIT-DELETION-RECEIPT-V2\x00"

DELETION_RECEIPT_SCHEMA: str = (
    DELETION_RECEIPT_SCHEMA_V2 if _HAS_SPLICE_RADIX else DELETION_RECEIPT_SCHEMA_V1
)
DELETION_RECEIPT_DOMAIN_TAG: str = (
    DELETION_RECEIPT_DOMAIN_TAG_V2 if _HAS_SPLICE_RADIX else DELETION_RECEIPT_DOMAIN_TAG_V1
)

SPLICE_MERKLE_ALGORITHM: str = "SPLICE-D05xPORTICO-D06-v2"
SPLICE_GIT_DOMAIN_TAG: bytes = b"JUBILEE-GIT-SPLICE-V2\x00"
SPLICE_GIT_CFG_DOMAIN_TAG: bytes = b"JUBILEE-GIT-SPLICE-CFG-V2\x00"
SPLICE_ITEM_DOMAIN_TAG: bytes = b"JUBILEE-GIT-SPLICE-ITEM-V2\x00"

WAL_HASH_DOMAIN_TAG: bytes = b"JUBILEE-GIT-WAL-V1\x00"
CONTENT_HASH_DOMAIN_TAG: bytes = b"JUBILEE-GIT-CONTENT-V1\x00"
REPO_ID_DOMAIN_TAG: bytes = b"JUBILEE-GIT-REPO-ID-V1\x00"
ANCHOR_V4_SCHEMA: str = "jubilee.cert.anchor.v4"
GENESIS_WAL_HASH: str = "0" * 64

_LOWER_HEX: frozenset[str] = frozenset("0123456789abcdef")

_RECEIPT_V1_SIGNED_KEYS: frozenset[str] = frozenset(
    {
        "schema_version",
        "domain_tag",
        "receipt_id",
        "repo_id",
        "branch",
        "root_item_id",
        "excised_ids",
        "cascade",
        "cascade_descendants",
        "excised_content_sha256",
        "reason",
        "issued_at_utc",
        "pre_serve_digest",
        "post_serve_digest",
        "pre_memory_digest",
        "post_memory_digest",
        "surviving_fact_count",
        "surviving_rule_count",
        "hot_eq_cold_verified",
        "del_sha_zero",
        "sticky_cstar_locked",
        "wal_seq",
        "wal_tip_hash",
        "issuer_public_key",
    }
)

_RECEIPT_V2_SIGNED_KEYS: frozenset[str] = _RECEIPT_V1_SIGNED_KEYS | frozenset(
    {"splice_merkle_proof"}
)

_RECEIPT_V1_ALL_KEYS: frozenset[str] = _RECEIPT_V1_SIGNED_KEYS | frozenset(
    {"signature_hex", "external_witness"}
)

_RECEIPT_V2_ALL_KEYS: frozenset[str] = _RECEIPT_V2_SIGNED_KEYS | frozenset(
    {"signature_hex", "external_witness"}
)

# Aliases retained for callers referencing v1 keysets
_RECEIPT_SIGNED_KEYS: frozenset[str] = _RECEIPT_V1_SIGNED_KEYS
_RECEIPT_ALL_KEYS: frozenset[str] = _RECEIPT_V1_ALL_KEYS

_SPLICE_PROOF_BLOCK_KEYS: frozenset[str] = frozenset(
    {
        "algorithm",
        "config_digest",
        "pre_live_root",
        "post_live_root",
        "pre_dead_root",
        "post_dead_root",
        "proof_bytes",
        "steps",
    }
)

_SPLICE_STEP_KEYS: frozenset[str] = frozenset({"item_id", "wire_bytes", "envelope_b64"})

_FORBIDDEN_WITNESS_PLAINTEXT_KEYS: frozenset[str] = frozenset(
    {"text", "content", "fact", "rule", "memory", "plaintext", "source_uri", "source"}
)


def splice_radix_available() -> bool:
    """Return True iff `jubilee_ai.splice_radix` (`jubilee-ai >= 10.2.0`) is available."""
    return bool(_HAS_SPLICE_RADIX and _splice_radix is not None)


def native_splice_available() -> bool:
    """Return True iff the freestanding C99 `NativeSpliceTree` backend is available."""
    if not (_HAS_SPLICE_RADIX and _HAS_NATIVE_SPLICE_API and _splice_radix is not None):
        return False
    return _splice_radix.load_native_splice_lib() is not None


def splice_backend_info() -> Dict[str, Any]:
    """Return metadata describing the active SPLICE Merkle backend."""
    if not splice_radix_available():
        return {
            "backend": "unavailable",
            "native_c99": False,
            "omp_threads": 0,
            "node_bytes": 0,
        }
    if native_splice_available():
        lib = _splice_radix.load_native_splice_lib()
        return {
            "backend": "c99_native",
            "native_c99": True,
            "omp_threads": int(lib.splice_c_omp_max_threads()) if lib is not None else 1,
            "node_bytes": int(lib.splice_c_node_bytes()) if lib is not None else 120,
        }
    return {
        "backend": "python_fallback",
        "native_c99": False,
        "omp_threads": 1,
        "node_bytes": 0,
    }


def _splice_item_key_bytes(item_id: str) -> bytes:
    """Compute canonical 32-byte big-endian SPLICE key for `item_id`."""
    sr = _splice_radix
    return sr.splice_key_bytes(sr.splice_key(str(item_id)))


def build_native_splice_live_tree(live_commitments: Mapping[str, bytes]) -> Any:
    """Bulk-build a C99 `NativeSpliceTree` from `{item_id: commitment32}` in `O(N log N)`."""
    if not native_splice_available():
        return None
    sr = _splice_radix
    n = len(live_commitments)
    if n == 0:
        return sr.NativeSpliceTree(capacity_nodes=64)
    keys_arr = np.empty((n, 32), dtype=np.uint8)
    vals_arr = np.empty((n, 32), dtype=np.uint8)
    for i, (iid, val32) in enumerate(live_commitments.items()):
        keys_arr[i] = np.frombuffer(sr.splice_key_bytes(sr.splice_key(iid)), dtype=np.uint8)
        vals_arr[i] = np.frombuffer(val32, dtype=np.uint8)
    return sr.NativeSpliceTree.from_kv_arrays(keys_arr, vals_arr, extra_nodes=max(256, n // 4))


def build_native_splice_dead_tree(dead_ids: Iterable[str]) -> Any:
    """Bulk-build a C99 `NativeSpliceTree` over tombstoned item IDs."""
    if not native_splice_available():
        return None
    sr = _splice_radix
    ordered = sorted(set(str(x) for x in dead_ids))
    n = len(ordered)
    if n == 0:
        return sr.NativeSpliceTree(capacity_nodes=64)
    keys_arr = np.empty((n, 32), dtype=np.uint8)
    for i, did in enumerate(ordered):
        keys_arr[i] = np.frombuffer(sr.splice_key_bytes(sr.splice_key(did)), dtype=np.uint8)
    blk_row = np.frombuffer(sr.SPLICE_BLOCKED_VALUE, dtype=np.uint8)
    vals_arr = np.broadcast_to(blk_row, (n, 32)).copy()
    return sr.NativeSpliceTree.from_kv_arrays(keys_arr, vals_arr, extra_nodes=max(256, n // 4))


def utc_now_iso() -> str:
    """Return canonical UTC ISO-8601 timestamp with microsecond precision."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def is_lower_hex(value: Any, length: int) -> bool:
    """Return True iff value is a strict lowercase ASCII hex string of exact length."""
    return type(value) is str and len(value) == length and all(ch in _LOWER_HEX for ch in value)


def canonicalize_content(text: str) -> str:
    """Normalize text with Jubilee's homoglyph & invisible-filler sanitizer for Sticky C* hashing."""
    norm = _normalize_bm25_text(str(text))
    return " ".join(norm.split()).lower()


def compute_content_sha256(text: str) -> str:
    """Compute canonical domain-tagged SHA-256 fingerprint of normalized memory content."""
    canon = canonicalize_content(text)
    h = hashlib.sha256(CONTENT_HASH_DOMAIN_TAG)
    h.update(canon.encode("utf-8"))
    return h.hexdigest()


def derive_repo_id(public_key32: bytes) -> str:
    """Derive deterministic repository ID cryptographically bound to the issuer Ed25519 public key."""
    if not isinstance(public_key32, (bytes, bytearray)) or len(public_key32) != 32:
        raise ValueError("public_key32 must be exactly 32 bytes.")
    h = hashlib.sha256(REPO_ID_DOMAIN_TAG)
    h.update(bytes(public_key32))
    return f"jit_{h.hexdigest()[:24]}"


def compute_splice_branch_config_digest(repo_id: str, branch: str) -> bytes:
    """Derive deterministic 32-byte SPLICE tree config digest bound to `(repo_id, branch)`."""
    if type(repo_id) is not str or not repo_id:
        raise ValueError("repo_id must be a non-empty string.")
    if type(branch) is not str or not branch:
        raise ValueError("branch must be a non-empty string.")
    h = hashlib.sha256(SPLICE_GIT_CFG_DOMAIN_TAG)
    h.update(canonical_json_bytes({"repo_id": repo_id, "branch": branch}))
    return h.digest()


def compute_splice_item_commitment(
    *,
    kind: str,
    item_id: str,
    text: str,
    source: str = "",
    priority: Optional[int] = None,
    embedding_f64_b64: Optional[str] = None,
) -> bytes:
    """Compute canonical 32-byte SPLICE leaf commitment for a live fact or standing rule.

    Deliberately excludes stripped provenance `parents` (which are committed inside
    `serve_digest`) so `--no-cascade` excisions never alter surviving leaf hashes and every
    excision produces an exact singleton SPLICE two-root proof.
    """
    if kind == "fact":
        body: Dict[str, Any] = {
            "kind": "fact",
            "item_id": str(item_id),
            "text": str(text),
            "source": str(source),
            "embedding_f64_b64": embedding_f64_b64,
        }
    elif kind == "rule":
        body = {
            "kind": "rule",
            "item_id": str(item_id),
            "priority": int(priority if priority is not None else 1),
            "text": str(text),
            "source": str(source),
        }
    else:
        raise ValueError(f"Unsupported SPLICE item kind: {kind!r}")
    h = hashlib.sha256(SPLICE_ITEM_DOMAIN_TAG)
    h.update(canonical_json_bytes(body))
    return h.digest()


def compute_splice_live_root(
    repo_id: str,
    branch: str,
    live_commitments: Mapping[str, bytes],
    *,
    live_native_tree: Any = None,
) -> str:
    """Compute canonical hex SPLICE live root over `{item_id: commitment32}` for `(repo_id, branch)`.

    Uses C99 `NativeSpliceTree` automatically when available (100% bit-identical to pure Python).
    """
    if not splice_radix_available():
        raise JitIntegrityError("SPLICE live root requires jubilee-ai >= 10.2.0 (jubilee_ai.splice_radix).")
    sr = _splice_radix
    cfg_d = compute_splice_branch_config_digest(repo_id, branch)
    cfg_live = sr.splice_tree_config(cfg_d, b"L")
    if live_native_tree is not None:
        return live_native_tree.root(cfg_live).hex()
    if native_splice_available():
        nt = build_native_splice_live_tree(live_commitments)
        if nt is not None:
            return nt.root(cfg_live).hex()
    tips = [sr.splice_tip(sr.splice_key(iid), val32, 0) for iid, val32 in live_commitments.items()]
    return sr.splice_root(cfg_live, sr.splice_cold(tips)).hex()


def build_splice_merkle_proof_block(
    seed32: bytes,
    pub32: bytes,
    *,
    repo_id: str,
    branch: str,
    wal_seq: int,
    pre_live_commitments: Mapping[str, bytes],
    pre_dead_ids: Iterable[str],
    excised_ids: Sequence[str],
    live_native_tree: Any = None,
    dead_native_tree: Any = None,
) -> Dict[str, Any]:
    """Build compact `SPLICE × PORTICO` dual-tree Merkle proofs for every ID in `excised_ids`.

    Automatically accelerates via freestanding C99 `NativeSpliceTree` (`~10 µs` per proof) when
    available, producing 100% wire-byte-identical proofs to pure-Python `splice_radix.py`.
    When `live_native_tree` and `dead_native_tree` are provided, they are updated in-place in
    `O(log N)` without rebuilding the tree.
    """
    if not splice_radix_available():
        raise JitIntegrityError("SPLICE proof generation requires jubilee-ai >= 10.2.0 (jubilee_ai.splice_radix).")
    sr = _splice_radix
    if type(wal_seq) is not int or wal_seq < 1:
        raise ValueError("wal_seq must be a positive integer.")
    ordered_excised = sorted(set(str(x) for x in excised_ids))
    if not ordered_excised:
        raise ValueError("excised_ids must be non-empty for SPLICE deletion proof.")

    cfg_d = compute_splice_branch_config_digest(repo_id, branch)
    cfg_live = sr.splice_tree_config(cfg_d, b"L")
    cfg_dead = sr.splice_tree_config(cfg_d, b"D")

    use_native = native_splice_available() and hasattr(sr, "build_dual_tree_deletion_proof_native")
    if use_native:
        lt = live_native_tree if live_native_tree is not None else build_native_splice_live_tree(pre_live_commitments)
        dt = dead_native_tree if dead_native_tree is not None else build_native_splice_dead_tree(pre_dead_ids)
        if lt is not None and dt is not None:
            pre_live_root = lt.root(cfg_live)
            pre_dead_root = dt.root(cfg_dead)

            steps: List[Dict[str, Any]] = []
            total_wire_bytes = 0
            for idx, eid in enumerate(ordered_excised):
                step_seq = (wal_seq << 20) + idx
                env = sr.build_dual_tree_deletion_proof_native(
                    config_digest=cfg_d,
                    seq=step_seq,
                    live_tree=lt,
                    dead_tree=dt,
                    key_bytes32=sr.splice_key_bytes(sr.splice_key(eid)),
                    seed32=bytes(seed32),
                    public_key=bytes(pub32),
                    domain_tag=SPLICE_GIT_DOMAIN_TAG,
                    blocked_value=sr.SPLICE_BLOCKED_VALUE,
                )
                wire = env.to_bytes()
                total_wire_bytes += len(wire)
                steps.append(
                    {
                        "item_id": eid,
                        "wire_bytes": len(wire),
                        "envelope_b64": base64.b64encode(wire).decode("ascii"),
                    }
                )

            post_live_root = lt.root(cfg_live)
            post_dead_root = dt.root(cfg_dead)
            return {
                "algorithm": SPLICE_MERKLE_ALGORITHM,
                "config_digest": cfg_d.hex(),
                "pre_live_root": pre_live_root.hex(),
                "post_live_root": post_live_root.hex(),
                "pre_dead_root": pre_dead_root.hex(),
                "post_dead_root": post_dead_root.hex(),
                "proof_bytes": total_wire_bytes,
                "steps": steps,
            }

    live_tips = [sr.splice_tip(sr.splice_key(iid), val32, 0) for iid, val32 in pre_live_commitments.items()]
    dead_tips = [
        sr.splice_tip(sr.splice_key(did), sr.SPLICE_BLOCKED_VALUE, 0)
        for did in sorted(set(str(x) for x in pre_dead_ids))
    ]
    live_tree = sr.splice_cold(live_tips)
    dead_tree = sr.splice_cold(dead_tips)

    pre_live_root = sr.splice_root(cfg_live, live_tree)
    pre_dead_root = sr.splice_root(cfg_dead, dead_tree)

    steps = []
    total_wire_bytes = 0
    for idx, eid in enumerate(ordered_excised):
        step_seq = (wal_seq << 20) + idx
        env, live_tree, dead_tree = sr.build_dual_tree_deletion_proof(
            config_digest=cfg_d,
            seq=step_seq,
            old_live_tree=live_tree,
            old_dead_tree=dead_tree,
            key_int=sr.splice_key(eid),
            seed32=bytes(seed32),
            public_key=bytes(pub32),
            domain_tag=SPLICE_GIT_DOMAIN_TAG,
            blocked_value=sr.SPLICE_BLOCKED_VALUE,
        )
        wire = env.to_bytes()
        total_wire_bytes += len(wire)
        steps.append(
            {
                "item_id": eid,
                "wire_bytes": len(wire),
                "envelope_b64": base64.b64encode(wire).decode("ascii"),
            }
        )

    post_live_root = sr.splice_root(cfg_live, live_tree)
    post_dead_root = sr.splice_root(cfg_dead, dead_tree)

    return {
        "algorithm": SPLICE_MERKLE_ALGORITHM,
        "config_digest": cfg_d.hex(),
        "pre_live_root": pre_live_root.hex(),
        "post_live_root": post_live_root.hex(),
        "pre_dead_root": pre_dead_root.hex(),
        "post_dead_root": post_dead_root.hex(),
        "proof_bytes": total_wire_bytes,
        "steps": steps,
    }


def batch_excise_native_splice(
    *,
    repo_id: str,
    branch: str,
    live_tree: Any,
    dead_tree: Optional[Any],
    excised_ids: Sequence[str],
) -> Dict[str, Any]:
    """Execute sub-second C99 `NativeSpliceTree.delete_batch` over `excised_ids` (GDPR bulk forget).

    Mutates `live_tree` (and optionally `dead_tree`) in-place with zero C heap allocations and
    returns exact pre/post sealed SPLICE roots plus wall-clock timing.
    """
    if not native_splice_available():
        raise JitIntegrityError("batch_excise_native_splice requires freestanding C99 NativeSpliceTree.")
    sr = _splice_radix
    cfg_d = compute_splice_branch_config_digest(repo_id, branch)
    cfg_live = sr.splice_tree_config(cfg_d, b"L")
    cfg_dead = sr.splice_tree_config(cfg_d, b"D")

    ordered = sorted(set(str(x) for x in excised_ids))
    k_arr = np.empty((len(ordered), 32), dtype=np.uint8)
    for i, eid in enumerate(ordered):
        k_arr[i] = np.frombuffer(sr.splice_key_bytes(sr.splice_key(eid)), dtype=np.uint8)

    pre_live = live_tree.root(cfg_live).hex()
    pre_dead = dead_tree.root(cfg_dead).hex() if dead_tree is not None else None

    t0 = time.perf_counter()
    deleted_count = int(live_tree.delete_batch(k_arr))
    if dead_tree is not None:
        blk = sr.SPLICE_BLOCKED_VALUE
        for i in range(len(ordered)):
            dead_tree.insert_one(k_arr[i].tobytes(), blk)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    post_live = live_tree.root(cfg_live).hex()
    post_dead = dead_tree.root(cfg_dead).hex() if dead_tree is not None else None
    return {
        "backend": "c99_native",
        "config_digest": cfg_d.hex(),
        "requested_count": len(ordered),
        "deleted_count": deleted_count,
        "pre_live_root": pre_live,
        "post_live_root": post_live,
        "pre_dead_root": pre_dead,
        "post_dead_root": post_dead,
        "elapsed_ms": elapsed_ms,
    }


def verify_splice_merkle_proof_block(
    smp: Any,
    *,
    repo_id: str,
    branch: str,
    wal_seq: int,
    excised_ids: Sequence[str],
    pub32: bytes,
) -> Tuple[bool, List[str]]:
    """Fail-closed offline verification of every SPLICE dual-tree proof step in a v2 receipt."""
    if not splice_radix_available():
        return False, [
            "Receipt contains SPLICE v2 Merkle proof which requires jubilee-ai >= 10.2.0 (jubilee_ai.splice_radix)."
        ]
    sr = _splice_radix
    errors: List[str] = []
    if not isinstance(smp, Mapping):
        return False, ["Field 'splice_merkle_proof' must be a JSON object."]

    keys = set(smp.keys())
    if keys != _SPLICE_PROOF_BLOCK_KEYS:
        missing = sorted(_SPLICE_PROOF_BLOCK_KEYS - keys)
        extra = sorted(keys - _SPLICE_PROOF_BLOCK_KEYS)
        if missing:
            errors.append(f"Missing splice_merkle_proof fields: {missing}")
        if extra:
            errors.append(f"Unexpected extra splice_merkle_proof fields: {extra}")
        return False, errors

    if smp.get("algorithm") != SPLICE_MERKLE_ALGORITHM:
        errors.append(f"Unsupported SPLICE algorithm: {smp.get('algorithm')!r}")

    for hex_f in ("config_digest", "pre_live_root", "post_live_root", "pre_dead_root", "post_dead_root"):
        if not is_lower_hex(smp.get(hex_f), 64):
            errors.append(f"splice_merkle_proof.{hex_f} must be a 64-char lowercase hex string.")

    proof_bytes = smp.get("proof_bytes")
    if type(proof_bytes) is not int or proof_bytes <= 0:
        errors.append("splice_merkle_proof.proof_bytes must be a positive integer.")

    steps = smp.get("steps")
    if not isinstance(steps, list) or not steps:
        errors.append("splice_merkle_proof.steps must be a non-empty list.")

    if errors:
        return False, errors

    expected_cfg = compute_splice_branch_config_digest(repo_id, branch)
    if not hmac.compare_digest(bytes.fromhex(str(smp["config_digest"])), expected_cfg):
        return False, ["splice_merkle_proof.config_digest does not match (repo_id, branch)."]

    expected_excised = sorted(str(x) for x in excised_ids)
    if len(steps) != len(expected_excised):
        return False, [
            f"splice_merkle_proof.steps length ({len(steps)}) does not match excised_ids ({len(expected_excised)})."
        ]

    cur_live = bytes.fromhex(str(smp["pre_live_root"]))
    cur_dead = bytes.fromhex(str(smp["pre_dead_root"]))
    total_wire = 0

    for idx, (step, expected_eid) in enumerate(zip(steps, expected_excised)):
        if not isinstance(step, Mapping) or set(step.keys()) != _SPLICE_STEP_KEYS:
            return False, [f"Malformed splice_merkle_proof.steps[{idx}] schema."]
        eid = step.get("item_id")
        if eid != expected_eid:
            return False, [f"splice_merkle_proof.steps[{idx}].item_id={eid!r} != expected {expected_eid!r}."]
        wb = step.get("wire_bytes")
        b64 = step.get("envelope_b64")
        if type(wb) is not int or wb <= 0 or type(b64) is not str or not b64:
            return False, [f"Invalid wire_bytes or envelope_b64 in splice_merkle_proof.steps[{idx}]."]
        try:
            wire = base64.b64decode(b64.encode("ascii"), validate=True)
        except Exception as exc:
            return False, [f"Corrupted base64 in splice_merkle_proof.steps[{idx}]: {exc}"]
        if len(wire) != wb:
            return False, [
                f"wire_bytes mismatch in splice_merkle_proof.steps[{idx}]: declared {wb} != actual {len(wire)}."
            ]
        try:
            env = sr.SpliceDualTreeProof.from_bytes(wire)
        except Exception as exc:
            return False, [f"Invalid SPLICE dual-tree envelope in steps[{idx}]: {exc}"]

        step_seq = (wal_seq << 20) + idx
        verify_fn = (
            sr.verify_dual_tree_deletion_proof_native
            if native_splice_available() and hasattr(sr, "verify_dual_tree_deletion_proof_native")
            else sr.verify_dual_tree_deletion_proof
        )
        ok_step = verify_fn(
            wire if verify_fn is getattr(sr, "verify_dual_tree_deletion_proof_native", None) else env,
            public_key=pub32,
            expected_domain_tag=SPLICE_GIT_DOMAIN_TAG,
            expected_config_digest=expected_cfg,
            expected_seq=step_seq,
            expected_old_live_root=cur_live,
            expected_old_dead_root=cur_dead,
            expected_key_int=sr.splice_key(expected_eid),
            blocked_value=sr.SPLICE_BLOCKED_VALUE,
        )
        if not ok_step:
            return False, [
                f"SPLICE dual-tree Merkle proof verification FAILED for excised item {expected_eid!r} (step {idx})."
            ]
        cur_live = env.new_live_root
        cur_dead = env.new_dead_root
        total_wire += len(wire)

    if not hmac.compare_digest(cur_live, bytes.fromhex(str(smp["post_live_root"]))):
        return False, ["SPLICE live root chain terminal mismatch against post_live_root."]
    if not hmac.compare_digest(cur_dead, bytes.fromhex(str(smp["post_dead_root"]))):
        return False, ["SPLICE dead root chain terminal mismatch against post_dead_root."]
    if total_wire != proof_bytes:
        return False, [f"splice_merkle_proof.proof_bytes ({proof_bytes}) != summed step bytes ({total_wire})."]

    return True, []


def generate_ed25519_keypair() -> Tuple[bytes, bytes]:
    """Generate a fresh 32-byte Ed25519 seed and validated prime-order 32-byte public key."""
    seed32 = secrets.token_bytes(32)
    pub32 = ed25519_public_key(seed32)
    if not ed25519_is_valid_public_key(pub32):
        raise JitIntegrityError("Generated Ed25519 public key failed prime-order validation.")
    return seed32, pub32


def _fsync_dir_posix(directory: Path) -> None:
    if os.name == "nt":
        return
    try:
        fd = os.open(str(directory), os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError:
        pass


def validate_reason(reason: Any) -> str:
    """Validate deletion receipt `reason` string (non-empty, zero ASCII control chars 0x00-0x1f).

    Enforces 100% parity with Browser WASM Gate 4 receipt canonical validation.
    """
    if type(reason) is not str or not reason.strip():
        raise ValueError("reason must be a non-empty string.")
    if any(ord(ch) < 0x20 for ch in reason):
        raise ValueError(
            f"reason must not contain ASCII control characters (0x00-0x1f): {reason!r}"
        )
    return reason


def _write_key_file(path: Path, payload: bytes, *, restrict_mode: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.parent / f".{path.name}.tmp.{os.getpid()}.{secrets.token_hex(6)}"
    try:
        if restrict_mode and os.name != "nt":
            flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC
            fd = os.open(str(tmp_path), flags, 0o600)
            try:
                fh = os.fdopen(fd, "wb")
            except Exception:
                os.close(fd)
                raise
            with fh:
                fh.write(payload)
                fh.flush()
                os.fsync(fh.fileno())
            os.chmod(str(tmp_path), 0o600)
        else:
            with open(tmp_path, "wb") as fh:
                fh.write(payload)
                fh.flush()
                os.fsync(fh.fileno())
        os.replace(str(tmp_path), str(path))
        if restrict_mode and os.name != "nt":
            os.chmod(str(path), 0o600)
        _fsync_dir_posix(path.parent)
    except Exception:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
        raise


def save_ed25519_keypair(keys_dir: Path, seed32: bytes, pub32: bytes) -> None:
    """Persist Ed25519 keypair to `.jit/audit/keys/issuer_ed25519.{key,pub}`."""
    if len(seed32) != 32 or len(pub32) != 32:
        raise ValueError("Ed25519 seed and public key must each be exactly 32 bytes.")
    if not ed25519_is_valid_public_key(pub32):
        raise JitIntegrityError("Refusing to persist invalid Ed25519 public key.")
    keys_dir.mkdir(parents=True, exist_ok=True)
    if os.name != "nt":
        try:
            os.chmod(str(keys_dir), 0o700)
        except OSError:
            pass
    _write_key_file(keys_dir / "issuer_ed25519.key", (seed32.hex() + "\n").encode("ascii"), restrict_mode=True)
    _write_key_file(keys_dir / "issuer_ed25519.pub", (pub32.hex() + "\n").encode("ascii"), restrict_mode=False)


def load_ed25519_public_key(keys_dir: Path) -> bytes:
    """Load and validate the 32-byte issuer Ed25519 public key."""
    pub_path = keys_dir / "issuer_ed25519.pub"
    if not pub_path.is_file():
        raise JitIntegrityError(f"Missing issuer Ed25519 public key: {pub_path}")
    raw_hex = pub_path.read_text(encoding="ascii").strip()
    if not is_lower_hex(raw_hex, 64):
        raise JitIntegrityError(f"Corrupted issuer Ed25519 public key format in {pub_path}.")
    pub32 = bytes.fromhex(raw_hex)
    if not ed25519_is_valid_public_key(pub32):
        raise JitIntegrityError(f"Issuer Ed25519 public key failed prime-order subgroup check: {pub_path}")
    return pub32


def load_ed25519_keypair(keys_dir: Path) -> Tuple[bytes, bytes]:
    """Load and cross-check the 32-byte Ed25519 private seed and public key."""
    key_path = keys_dir / "issuer_ed25519.key"
    if not key_path.is_file():
        raise JitIntegrityError(f"Missing issuer Ed25519 private key: {key_path}")
    seed_hex = key_path.read_text(encoding="ascii").strip()
    if not is_lower_hex(seed_hex, 64):
        raise JitIntegrityError(f"Corrupted issuer Ed25519 private key format in {key_path}.")
    seed32 = bytes.fromhex(seed_hex)
    pub_expected = load_ed25519_public_key(keys_dir)
    pub_derived = ed25519_public_key(seed32)
    if not hmac.compare_digest(pub_derived, pub_expected):
        raise JitIntegrityError("Issuer Ed25519 private key does not match issuer_ed25519.pub.")
    return seed32, pub_expected


def compute_wal_event_hash(event_without_hash: Mapping[str, Any]) -> str:
    """Compute canonical domain-tagged SHA-256 hash of a WAL event excluding `event_hash`."""
    body = {k: v for k, v in event_without_hash.items() if k != "event_hash"}
    h = hashlib.sha256(WAL_HASH_DOMAIN_TAG)
    h.update(canonical_json_bytes(body))
    return h.hexdigest()


def _receipt_signing_bytes(signed_body: Mapping[str, Any], domain_tag: str) -> bytes:
    return domain_tag.encode("utf-8") + canonical_json_bytes(dict(signed_body))


def sign_deletion_receipt(
    seed32: bytes,
    pub32: bytes,
    *,
    receipt_id: str,
    repo_id: str,
    branch: str,
    root_item_id: str,
    excised_ids: List[str],
    cascade: bool,
    cascade_descendants: List[str],
    excised_content_sha256: List[str],
    reason: str,
    issued_at_utc: str,
    pre_serve_digest: str,
    post_serve_digest: str,
    pre_memory_digest: str,
    post_memory_digest: str,
    surviving_fact_count: int,
    surviving_rule_count: int,
    hot_eq_cold_verified: bool,
    del_sha_zero: bool,
    sticky_cstar_locked: bool,
    wal_seq: int,
    wal_tip_hash: str,
    splice_merkle_proof: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Construct and Ed25519-sign a canonical Deletion Receipt (v2 with SPLICE proof or v1 fallback)."""
    clean_reason = validate_reason(reason)
    is_v2 = splice_merkle_proof is not None
    schema_ver = DELETION_RECEIPT_SCHEMA_V2 if is_v2 else DELETION_RECEIPT_SCHEMA_V1
    dom_tag = DELETION_RECEIPT_DOMAIN_TAG_V2 if is_v2 else DELETION_RECEIPT_DOMAIN_TAG_V1

    signed_body: Dict[str, Any] = {
        "schema_version": schema_ver,
        "domain_tag": dom_tag,
        "receipt_id": str(receipt_id),
        "repo_id": str(repo_id),
        "branch": str(branch),
        "root_item_id": str(root_item_id),
        "excised_ids": sorted(str(x) for x in excised_ids),
        "cascade": bool(cascade),
        "cascade_descendants": sorted(str(x) for x in cascade_descendants),
        "excised_content_sha256": sorted(set(str(x) for x in excised_content_sha256)),
        "reason": clean_reason,
        "issued_at_utc": str(issued_at_utc),
        "pre_serve_digest": str(pre_serve_digest),
        "post_serve_digest": str(post_serve_digest),
        "pre_memory_digest": str(pre_memory_digest),
        "post_memory_digest": str(post_memory_digest),
        "surviving_fact_count": int(surviving_fact_count),
        "surviving_rule_count": int(surviving_rule_count),
        "hot_eq_cold_verified": bool(hot_eq_cold_verified),
        "del_sha_zero": bool(del_sha_zero),
        "sticky_cstar_locked": bool(sticky_cstar_locked),
        "wal_seq": int(wal_seq),
        "wal_tip_hash": str(wal_tip_hash),
        "issuer_public_key": bytes(pub32).hex(),
    }
    if is_v2:
        signed_body["splice_merkle_proof"] = dict(splice_merkle_proof)  # type: ignore[arg-type]

    msg = _receipt_signing_bytes(signed_body, dom_tag)
    sig64 = ed25519_sign(seed32, msg)
    receipt = dict(signed_body)
    receipt["signature_hex"] = sig64.hex()
    receipt["external_witness"] = None
    return receipt


def verify_deletion_receipt(
    receipt: Mapping[str, Any],
    *,
    expected_public_key: Optional[str] = None,
    require_hot_eq_cold: bool = True,
) -> Tuple[bool, List[str]]:
    """Fail-closed offline RFC 8032 Ed25519 + SPLICE dual-tree verification of v1 and v2 receipts."""
    errors: List[str] = []
    if not isinstance(receipt, Mapping):
        return False, ["Receipt must be a JSON object."]

    schema_ver = receipt.get("schema_version")
    if schema_ver == DELETION_RECEIPT_SCHEMA_V1:
        expected_all_keys = _RECEIPT_V1_ALL_KEYS
        expected_signed_keys = _RECEIPT_V1_SIGNED_KEYS
        expected_dom_tag = DELETION_RECEIPT_DOMAIN_TAG_V1
        is_v2 = False
    elif schema_ver == DELETION_RECEIPT_SCHEMA_V2:
        expected_all_keys = _RECEIPT_V2_ALL_KEYS
        expected_signed_keys = _RECEIPT_V2_SIGNED_KEYS
        expected_dom_tag = DELETION_RECEIPT_DOMAIN_TAG_V2
        is_v2 = True
    else:
        return False, [f"Unsupported schema_version: {schema_ver!r}"]

    keys = set(receipt.keys())
    if keys != expected_all_keys:
        missing = sorted(expected_all_keys - keys)
        extra = sorted(keys - expected_all_keys)
        if missing:
            errors.append(f"Missing required receipt fields: {missing}")
        if extra:
            errors.append(f"Unexpected extra receipt fields: {extra}")
        return False, errors

    if receipt.get("domain_tag") != expected_dom_tag:
        errors.append(f"Invalid domain_tag: {receipt.get('domain_tag')!r}")

    for str_field in ("receipt_id", "repo_id", "branch", "root_item_id", "reason", "issued_at_utc"):
        val = receipt.get(str_field)
        if type(val) is not str or not val:
            errors.append(f"Field {str_field!r} must be a non-empty string.")

    reason_val = receipt.get("reason")
    if type(reason_val) is str and reason_val:
        if not reason_val.strip():
            errors.append("Field 'reason' must be a non-empty, non-whitespace string.")
        elif any(ord(ch) < 0x20 for ch in reason_val):
            errors.append("Field 'reason' must not contain ASCII control characters (0x00-0x1f).")

    for list_field in ("excised_ids", "cascade_descendants", "excised_content_sha256"):
        val = receipt.get(list_field)
        if not isinstance(val, list) or not all(type(x) is str and len(x) > 0 for x in val):
            errors.append(f"Field {list_field!r} must be a list of non-empty strings.")

    if isinstance(receipt.get("excised_ids"), list) and isinstance(receipt.get("root_item_id"), str):
        if receipt["root_item_id"] not in receipt["excised_ids"]:
            errors.append("root_item_id must appear in excised_ids.")

    if isinstance(receipt.get("excised_content_sha256"), list):
        for hval in receipt["excised_content_sha256"]:
            if not is_lower_hex(hval, 64):
                errors.append(f"Invalid SHA-256 entry in excised_content_sha256: {hval!r}")
                break

    for bool_field in ("cascade", "hot_eq_cold_verified", "del_sha_zero", "sticky_cstar_locked"):
        if type(receipt.get(bool_field)) is not bool:
            errors.append(f"Field {bool_field!r} must be a strict bool.")

    if require_hot_eq_cold:
        if receipt.get("hot_eq_cold_verified") is not True:
            errors.append("hot_eq_cold_verified must be True.")
        if receipt.get("del_sha_zero") is not True:
            errors.append("del_sha_zero must be True.")
    else:
        if (
            type(receipt.get("hot_eq_cold_verified")) is bool
            and type(receipt.get("del_sha_zero")) is bool
            and receipt.get("hot_eq_cold_verified") != receipt.get("del_sha_zero")
        ):
            errors.append("hot_eq_cold_verified and del_sha_zero must match when cold verification is optional.")
    if receipt.get("sticky_cstar_locked") is not True:
        errors.append("sticky_cstar_locked must be True.")

    for int_field in ("surviving_fact_count", "surviving_rule_count", "wal_seq"):
        val = receipt.get(int_field)
        if type(val) is not int or val < 0:
            errors.append(f"Field {int_field!r} must be a non-negative integer.")
    if type(receipt.get("wal_seq")) is int and receipt["wal_seq"] < 1:
        errors.append("wal_seq must be >= 1.")

    for hex64_field in (
        "pre_serve_digest",
        "post_serve_digest",
        "pre_memory_digest",
        "post_memory_digest",
        "wal_tip_hash",
        "issuer_public_key",
    ):
        if not is_lower_hex(receipt.get(hex64_field), 64):
            errors.append(f"Field {hex64_field!r} must be a 64-char lowercase hex string.")

    sig_hex = receipt.get("signature_hex")
    if not is_lower_hex(sig_hex, 128):
        errors.append("Field 'signature_hex' must be a 128-char lowercase hex string.")

    ext = receipt.get("external_witness")
    if ext is not None and not isinstance(ext, Mapping):
        errors.append("Field 'external_witness' must be null or a JSON object.")

    if errors:
        return False, errors

    pub_hex = str(receipt["issuer_public_key"])
    pub32 = bytes.fromhex(pub_hex)
    sig64 = bytes.fromhex(str(sig_hex))

    if not ed25519_is_valid_public_key(pub32):
        return False, ["issuer_public_key failed RFC 8032 prime-order subgroup check ([8]A != O, [L]A == O)."]

    if expected_public_key is not None:
        if not is_lower_hex(expected_public_key, 64) or not hmac.compare_digest(
            pub_hex.encode("ascii"), expected_public_key.encode("ascii")
        ):
            return False, ["issuer_public_key does not match expected repository public key."]

    # Unconditionally bind repo_id to the issuer Ed25519 public key even in standalone offline mode
    derived_repo_id = derive_repo_id(pub32)
    if not hmac.compare_digest(str(receipt["repo_id"]).encode("utf-8"), derived_repo_id.encode("utf-8")):
        return False, [
            f"repo_id {receipt['repo_id']!r} does not match issuer_public_key-derived repo_id {derived_repo_id!r}."
        ]

    signed_body = {k: receipt[k] for k in expected_signed_keys}
    msg = _receipt_signing_bytes(signed_body, expected_dom_tag)
    if not ed25519_verify(pub32, msg, sig64):
        return False, ["Ed25519 signature verification failed (receipt tampered or invalid signature)."]

    if is_v2:
        ok_smp, smp_errs = verify_splice_merkle_proof_block(
            receipt["splice_merkle_proof"],
            repo_id=str(receipt["repo_id"]),
            branch=str(receipt["branch"]),
            wal_seq=int(receipt["wal_seq"]),
            excised_ids=receipt["excised_ids"],
            pub32=pub32,
        )
        if not ok_smp:
            return False, smp_errs

    return True, []


def verify_deletion_receipt_file(
    receipt_path: Path,
    *,
    expected_public_key: Optional[str] = None,
    require_hot_eq_cold: bool = True,
) -> Tuple[bool, List[str], Optional[Dict[str, Any]]]:
    """Read a JSON deletion receipt file strictly and verify its Ed25519 + SPLICE proofs offline."""
    p = Path(receipt_path)
    if not p.is_file():
        return False, [f"Receipt file does not exist: {p}"], None
    try:
        raw = p.read_bytes()
        data = loads_strict_json(raw)
    except Exception as exc:
        return False, [f"Malformed or non-strict JSON in receipt file {p}: {exc}"], None
    if not isinstance(data, dict):
        return False, [f"Receipt JSON root must be an object in {p}."], None
    ok, errs = verify_deletion_receipt(
        data,
        expected_public_key=expected_public_key,
        require_hot_eq_cold=require_hot_eq_cold,
    )
    return ok, errs, data


def build_anchor_v4_commitment(receipt: Mapping[str, Any]) -> Dict[str, Any]:
    """Build a strict zero-plaintext Jubilee Cert Anchor v4 witness request payload.

    Transmits ONLY cryptographic root commitments and metadata counts — NEVER memory text,
    item IDs, or source URIs.
    """
    signed_keys = (
        _RECEIPT_V2_SIGNED_KEYS
        if receipt.get("schema_version") == DELETION_RECEIPT_SCHEMA_V2
        else _RECEIPT_V1_SIGNED_KEYS
    )
    signed_body = {k: receipt[k] for k in signed_keys if k in receipt}
    receipt_sha256 = sha256_bytes(canonical_json_bytes(signed_body))
    excised_ids = receipt.get("excised_ids", [])
    payload: Dict[str, Any] = {
        "schema_version": ANCHOR_V4_SCHEMA,
        "store_key": f"{receipt['repo_id']}:{receipt['branch']}",
        "repo_id": str(receipt["repo_id"]),
        "branch": str(receipt["branch"]),
        "receipt_id": str(receipt["receipt_id"]),
        "commit_epoch": int(receipt["wal_seq"]),
        "pre_serve_digest": str(receipt["pre_serve_digest"]),
        "post_serve_digest": str(receipt["post_serve_digest"]),
        "pre_memory_digest": str(receipt["pre_memory_digest"]),
        "post_memory_digest": str(receipt["post_memory_digest"]),
        "receipt_sha256": receipt_sha256,
        "issuer_public_key": str(receipt["issuer_public_key"]),
        "excised_count": len(excised_ids) if isinstance(excised_ids, list) else 0,
        "hot_eq_cold_verified": bool(receipt["hot_eq_cold_verified"]),
        "sticky_cstar_locked": bool(receipt["sticky_cstar_locked"]),
    }
    if any(k in payload for k in _FORBIDDEN_WITNESS_PLAINTEXT_KEYS):
        raise JitIntegrityError("Witness commitment payload unexpectedly contained plaintext key.")
    return payload


def validate_witness_url(witness_url: str) -> str:
    """Validate and normalize an optional external witness URL fail-closed before any repo mutation."""
    if type(witness_url) is not str:
        raise JitWitnessError(f"Invalid witness_url (must be a string, got {type(witness_url).__name__}).")
    raw = witness_url.strip()
    if not raw or any(ord(ch) <= 32 or ord(ch) == 127 for ch in raw):
        raise JitWitnessError(f"Invalid witness_url (empty or contains whitespace/control characters): {witness_url!r}")
    parsed = urllib.parse.urlparse(raw)
    scheme = parsed.scheme.lower()
    host = (parsed.hostname or "").lower()
    if not host:
        raise JitWitnessError(f"Invalid witness_url (missing host): {witness_url!r}")
    try:
        _ = parsed.port
    except ValueError as exc:
        raise JitWitnessError(f"Invalid witness_url port in {witness_url!r}: {exc}") from exc
    if scheme == "https":
        pass
    elif scheme == "http" and host in ("127.0.0.1", "localhost", "::1"):
        pass
    else:
        raise JitWitnessError(
            f"Unsupported witness_url scheme/host {witness_url!r}: require https:// (or http:// on loopback only)."
        )
    path = parsed.path or ""
    if path in ("", "/"):
        parsed = parsed._replace(path="/api/v4/anchor")
    return urllib.parse.urlunparse(parsed)


def _normalize_witness_endpoint(witness_url: str) -> str:
    return validate_witness_url(witness_url)


def request_external_witness(
    witness_url: str,
    receipt: Mapping[str, Any],
    *,
    timeout_seconds: float = 10.0,
) -> Dict[str, Any]:
    """POST zero-plaintext root commitments to an optional external witness (Anchor v4 compatible)."""
    endpoint = validate_witness_url(witness_url)
    commitment = build_anchor_v4_commitment(receipt)
    body_bytes = json.dumps(commitment, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")
    req = urllib.request.Request(
        endpoint,
        data=body_bytes,
        headers={
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": f"jubilee-git/{__version__}",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=float(timeout_seconds)) as resp:
            status_code = int(getattr(resp, "status", 200))
            raw_resp = resp.read(262_144)
    except urllib.error.HTTPError as exc:
        raise JitWitnessError(f"External witness HTTP error {exc.code} from {endpoint}: {exc.reason}") from exc
    except Exception as exc:
        raise JitWitnessError(f"External witness request to {endpoint} failed: {exc}") from exc

    if status_code < 200 or status_code >= 300:
        raise JitWitnessError(f"External witness returned non-2xx status {status_code} from {endpoint}.")

    try:
        parsed_resp = loads_strict_json(raw_resp)
    except Exception as exc:
        raise JitWitnessError(f"External witness returned invalid JSON: {exc}") from exc
    if not isinstance(parsed_resp, dict):
        raise JitWitnessError("External witness response must be a JSON object.")

    return {
        "schema_version": ANCHOR_V4_SCHEMA,
        "witness_url": endpoint,
        "witnessed_at_utc": utc_now_iso(),
        "commitment_sent": commitment,
        "witness_response": parsed_resp,
    }


__all__ = [
    "ANCHOR_V4_SCHEMA",
    "CONTENT_HASH_DOMAIN_TAG",
    "DELETION_RECEIPT_DOMAIN_TAG",
    "DELETION_RECEIPT_DOMAIN_TAG_V1",
    "DELETION_RECEIPT_DOMAIN_TAG_V2",
    "DELETION_RECEIPT_SCHEMA",
    "DELETION_RECEIPT_SCHEMA_V1",
    "DELETION_RECEIPT_SCHEMA_V2",
    "ED25519_PROVIDER",
    "GENESIS_WAL_HASH",
    "SPLICE_GIT_CFG_DOMAIN_TAG",
    "SPLICE_GIT_DOMAIN_TAG",
    "SPLICE_ITEM_DOMAIN_TAG",
    "SPLICE_MERKLE_ALGORITHM",
    "WAL_HASH_DOMAIN_TAG",
    "batch_excise_native_splice",
    "build_anchor_v4_commitment",
    "build_native_splice_dead_tree",
    "build_native_splice_live_tree",
    "build_splice_merkle_proof_block",
    "canonicalize_content",
    "compute_content_sha256",
    "compute_splice_branch_config_digest",
    "compute_splice_item_commitment",
    "compute_splice_live_root",
    "compute_wal_event_hash",
    "derive_repo_id",
    "generate_ed25519_keypair",
    "is_lower_hex",
    "load_ed25519_keypair",
    "load_ed25519_public_key",
    "native_splice_available",
    "request_external_witness",
    "save_ed25519_keypair",
    "sign_deletion_receipt",
    "splice_backend_info",
    "splice_radix_available",
    "utc_now_iso",
    "validate_reason",
    "validate_witness_url",
    "verify_deletion_receipt",
    "verify_deletion_receipt_file",
    "verify_splice_merkle_proof_block",
]

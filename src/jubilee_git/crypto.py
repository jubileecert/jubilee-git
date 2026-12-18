"""Cryptographic primitives, Ed25519 deletion receipts, and optional external witnessing.

Built strictly on public Apache-2.0 `jubilee_ai._ed25519`, `jubilee_ai.audit_ledger`, and
`jubilee_ai.hybrid_memory` plus Python stdlib. Zero `assert` statements (`python -O -B` safe).
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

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

from .errors import JitIntegrityError, JitWitnessError

DELETION_RECEIPT_SCHEMA: str = "jubilee.git.deletion_receipt.v1"
DELETION_RECEIPT_DOMAIN_TAG: str = "JUBILEE-GIT-DELETION-RECEIPT-V1\x00"
WAL_HASH_DOMAIN_TAG: bytes = b"JUBILEE-GIT-WAL-V1\x00"
CONTENT_HASH_DOMAIN_TAG: bytes = b"JUBILEE-GIT-CONTENT-V1\x00"
REPO_ID_DOMAIN_TAG: bytes = b"JUBILEE-GIT-REPO-ID-V1\x00"
ANCHOR_V4_SCHEMA: str = "jubilee.cert.anchor.v4"
GENESIS_WAL_HASH: str = "0" * 64

_LOWER_HEX: frozenset[str] = frozenset("0123456789abcdef")

_RECEIPT_SIGNED_KEYS: frozenset[str] = frozenset(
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

_RECEIPT_ALL_KEYS: frozenset[str] = _RECEIPT_SIGNED_KEYS | frozenset(
    {"signature_hex", "external_witness"}
)

_FORBIDDEN_WITNESS_PLAINTEXT_KEYS: frozenset[str] = frozenset(
    {"text", "content", "fact", "rule", "memory", "plaintext", "source_uri", "source"}
)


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


def generate_ed25519_keypair() -> Tuple[bytes, bytes]:
    """Generate a fresh 32-byte Ed25519 seed and validated prime-order 32-byte public key."""
    seed32 = secrets.token_bytes(32)
    pub32 = ed25519_public_key(seed32)
    if not ed25519_is_valid_public_key(pub32):
        raise JitIntegrityError("Generated Ed25519 public key failed prime-order validation.")
    return seed32, pub32


def _write_key_file(path: Path, payload: bytes, *, restrict_mode: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.parent / f".{path.name}.tmp.{os.getpid()}.{secrets.token_hex(6)}"
    try:
        if restrict_mode and os.name != "nt":
            flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC
            fd = os.open(str(tmp_path), flags, 0o600)
            try:
                with os.fdopen(fd, "wb") as fh:
                    fh.write(payload)
                    fh.flush()
                    os.fsync(fh.fileno())
            except Exception:
                try:
                    os.close(fd)
                except OSError:
                    pass
                raise
            os.chmod(str(tmp_path), 0o600)
        else:
            with open(tmp_path, "wb") as fh:
                fh.write(payload)
                fh.flush()
                os.fsync(fh.fileno())
        os.replace(str(tmp_path), str(path))
        if restrict_mode and os.name != "nt":
            os.chmod(str(path), 0o600)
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


def _receipt_signing_bytes(signed_body: Mapping[str, Any]) -> bytes:
    return DELETION_RECEIPT_DOMAIN_TAG.encode("utf-8") + canonical_json_bytes(dict(signed_body))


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
) -> Dict[str, Any]:
    """Construct and Ed25519-sign a canonical Deletion Receipt."""
    signed_body: Dict[str, Any] = {
        "schema_version": DELETION_RECEIPT_SCHEMA,
        "domain_tag": DELETION_RECEIPT_DOMAIN_TAG,
        "receipt_id": str(receipt_id),
        "repo_id": str(repo_id),
        "branch": str(branch),
        "root_item_id": str(root_item_id),
        "excised_ids": sorted(str(x) for x in excised_ids),
        "cascade": bool(cascade),
        "cascade_descendants": sorted(str(x) for x in cascade_descendants),
        "excised_content_sha256": sorted(set(str(x) for x in excised_content_sha256)),
        "reason": str(reason),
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
    msg = _receipt_signing_bytes(signed_body)
    sig64 = ed25519_sign(seed32, msg)
    receipt = dict(signed_body)
    receipt["signature_hex"] = sig64.hex()
    receipt["external_witness"] = None
    return receipt


def verify_deletion_receipt(
    receipt: Mapping[str, Any],
    *,
    expected_public_key: Optional[str] = None,
) -> Tuple[bool, List[str]]:
    """Fail-closed offline RFC 8032 Ed25519 verification of a Deletion Receipt."""
    errors: List[str] = []
    if not isinstance(receipt, Mapping):
        return False, ["Receipt must be a JSON object."]

    keys = set(receipt.keys())
    if keys != _RECEIPT_ALL_KEYS:
        missing = sorted(_RECEIPT_ALL_KEYS - keys)
        extra = sorted(keys - _RECEIPT_ALL_KEYS)
        if missing:
            errors.append(f"Missing required receipt fields: {missing}")
        if extra:
            errors.append(f"Unexpected extra receipt fields: {extra}")
        return False, errors

    if receipt.get("schema_version") != DELETION_RECEIPT_SCHEMA:
        errors.append(f"Unsupported schema_version: {receipt.get('schema_version')!r}")
    if receipt.get("domain_tag") != DELETION_RECEIPT_DOMAIN_TAG:
        errors.append(f"Invalid domain_tag: {receipt.get('domain_tag')!r}")

    for str_field in ("receipt_id", "repo_id", "branch", "root_item_id", "reason", "issued_at_utc"):
        val = receipt.get(str_field)
        if type(val) is not str or not val:
            errors.append(f"Field {str_field!r} must be a non-empty string.")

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

    if receipt.get("hot_eq_cold_verified") is not True:
        errors.append("hot_eq_cold_verified must be True.")
    if receipt.get("del_sha_zero") is not True:
        errors.append("del_sha_zero must be True.")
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

    signed_body = {k: receipt[k] for k in _RECEIPT_SIGNED_KEYS}
    msg = _receipt_signing_bytes(signed_body)
    if not ed25519_verify(pub32, msg, sig64):
        return False, ["Ed25519 signature verification failed (receipt tampered or invalid signature)."]

    return True, []


def verify_deletion_receipt_file(
    receipt_path: Path,
    *,
    expected_public_key: Optional[str] = None,
) -> Tuple[bool, List[str], Optional[Dict[str, Any]]]:
    """Read a JSON deletion receipt file strictly and verify its Ed25519 signature offline."""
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
    ok, errs = verify_deletion_receipt(data, expected_public_key=expected_public_key)
    return ok, errs, data


def build_anchor_v4_commitment(receipt: Mapping[str, Any]) -> Dict[str, Any]:
    """Build a strict zero-plaintext Jubilee Cert Anchor v4 witness request payload.

    Transmits ONLY cryptographic root commitments and metadata counts — NEVER memory text,
    item IDs, or source URIs.
    """
    signed_body = {k: receipt[k] for k in _RECEIPT_SIGNED_KEYS if k in receipt}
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


def _normalize_witness_endpoint(witness_url: str) -> str:
    raw = str(witness_url).strip()
    parsed = urllib.parse.urlparse(raw)
    scheme = parsed.scheme.lower()
    host = (parsed.hostname or "").lower()
    if scheme == "https":
        pass
    elif scheme == "http" and host in ("127.0.0.1", "localhost", "::1"):
        pass
    else:
        raise JitWitnessError(
            f"Unsupported witness_url scheme/host {witness_url!r}: require https:// (or http:// on loopback only)."
        )
    if not host:
        raise JitWitnessError(f"Invalid witness_url (missing host): {witness_url!r}")
    path = parsed.path or ""
    if path in ("", "/"):
        parsed = parsed._replace(path="/api/v4/anchor")
    return urllib.parse.urlunparse(parsed)


def request_external_witness(
    witness_url: str,
    receipt: Mapping[str, Any],
    *,
    timeout_seconds: float = 10.0,
) -> Dict[str, Any]:
    """POST zero-plaintext root commitments to an optional external witness (Anchor v4 compatible)."""
    endpoint = _normalize_witness_endpoint(witness_url)
    commitment = build_anchor_v4_commitment(receipt)
    body_bytes = json.dumps(commitment, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")
    req = urllib.request.Request(
        endpoint,
        data=body_bytes,
        headers={
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "jubilee-git/0.1.0",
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
    "DELETION_RECEIPT_SCHEMA",
    "ED25519_PROVIDER",
    "GENESIS_WAL_HASH",
    "WAL_HASH_DOMAIN_TAG",
    "build_anchor_v4_commitment",
    "canonicalize_content",
    "compute_content_sha256",
    "compute_wal_event_hash",
    "derive_repo_id",
    "generate_ed25519_keypair",
    "is_lower_hex",
    "load_ed25519_keypair",
    "load_ed25519_public_key",
    "request_external_witness",
    "save_ed25519_keypair",
    "sign_deletion_receipt",
    "utc_now_iso",
    "verify_deletion_receipt",
    "verify_deletion_receipt_file",
]

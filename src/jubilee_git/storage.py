"""Two-World on-disk storage layer (.jit/audit/ vs .jit/serve/) with atomic fsynced persistence.

Strict D_audit ->> D_serve separation:
  - `.jit/audit/` (`D_audit`): append-only hash-chained `wal.jsonl`, Ed25519 `keys/`,
    permanent Sticky C* `tombstones.json`, and archived `receipts/<receipt_id>.json`.
    NEVER exposed to live retrieval!
  - `.jit/serve/` (`D_serve`): `HEAD` and `branches/<branch>.json` containing ONLY active
    surviving facts, active standing zero-cue rules, and surviving provenance edges
    (ZERO tombstones, ZERO audit history).

Zero `assert` statements (`python -O -B` safe). Cross-platform Windows + macOS + Linux safe.
"""

from __future__ import annotations

import base64
import json
import math
import os
import re
import secrets
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

if os.name == "nt":
    import msvcrt  # type: ignore[import-not-found]
    fcntl = None  # type: ignore[assignment]
else:
    msvcrt = None  # type: ignore[assignment]
    import fcntl  # type: ignore[import-not-found]

import numpy as np

from jubilee_ai.audit_ledger import canonical_json_bytes, loads_strict_json

from .crypto import (
    GENESIS_WAL_HASH,
    compute_wal_event_hash,
    is_lower_hex,
    utc_now_iso,
)
from .embeddings import DEFAULT_EMBEDDING_DIM
from .errors import JitBranchError, JitIntegrityError

BRANCH_SCHEMA_VERSION: str = "jubilee.git.branch.v1"
CONFIG_SCHEMA_VERSION: str = "jubilee.git.config.v1"
TOMBSTONES_SCHEMA_VERSION: str = "jubilee.git.tombstones.v1"

WAL_EVENT_TYPES: frozenset[str] = frozenset(
    {"COMMIT", "RULE_ADD", "FORGET", "BRANCH_CREATE", "RECEIPT_ISSUED"}
)

_BRANCH_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_WINDOWS_RESERVED_NAMES: frozenset[str] = frozenset(
    {
        "CON", "PRN", "AUX", "NUL",
        "COM1", "COM2", "COM3", "COM4", "COM5", "COM6", "COM7", "COM8", "COM9",
        "LPT1", "LPT2", "LPT3", "LPT4", "LPT5", "LPT6", "LPT7", "LPT8", "LPT9",
    }
)


def validate_branch_name(name: str) -> str:
    """Validate branch name against path traversal and Windows/macOS/Linux filename hazards."""
    if type(name) is not str:
        raise JitBranchError(f"Branch name must be a string, got {type(name).__name__}.")
    clean = name.strip()
    if not clean or not _BRANCH_NAME_RE.fullmatch(clean) or ".." in clean:
        raise JitBranchError(
            f"Invalid branch name {name!r}: must match ^[A-Za-z0-9][A-Za-z0-9._-]{{0,63}}$ without '..'."
        )
    if clean.upper().split(".", 1)[0] in _WINDOWS_RESERVED_NAMES:
        raise JitBranchError(f"Invalid reserved branch name {name!r}.")
    return clean


def validate_item_id(item_id: str) -> str:
    """Validate item_id as a safe, non-empty UTF-8 identifier."""
    if type(item_id) is not str:
        raise ValueError(f"item_id must be a string, got {type(item_id).__name__}.")
    if not item_id or item_id != item_id.strip():
        raise ValueError("item_id must be non-empty without leading or trailing whitespace.")
    if len(item_id.encode("utf-8")) > 256:
        raise ValueError("item_id exceeds maximum length of 256 UTF-8 bytes.")
    for ch in item_id:
        if ord(ch) < 32 or ch == "\x7f":
            raise ValueError(f"item_id contains forbidden control character: {item_id!r}")
    return item_id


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


def atomic_write_bytes(path: Path, data: bytes) -> None:
    """Atomically write bytes to `path` via same-directory temp file + fsync + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.tmp.{os.getpid()}.{secrets.token_hex(6)}"
    try:
        with open(tmp, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(str(tmp), str(path))
        _fsync_dir_posix(path.parent)
    except Exception:
        try:
            if tmp.exists():
                tmp.unlink()
        except OSError:
            pass
        raise


def atomic_write_json(path: Path, obj: Any) -> None:
    """Atomically write canonical sorted-key strict JSON to `path`."""
    atomic_write_bytes(path, canonical_json_bytes(obj))


class _ProcessLockState:
    __slots__ = ("rlock", "depth", "fh")

    def __init__(self) -> None:
        self.rlock = threading.RLock()
        self.depth = 0
        self.fh: Optional[Any] = None


_PATH_LOCKS_GUARD = threading.Lock()
_PATH_LOCKS: Dict[str, _ProcessLockState] = {}


class RepoFileLock:
    """Cross-process advisory file lock (`.jit/audit/.lock`) via stdlib `msvcrt`/`fcntl`.

    Re-entrant within the same thread (via a process-local per-path `RLock`), serializes
    concurrent threads in the same process AND concurrent processes on Windows/macOS/Linux,
    and always closes the underlying OS file handle on exit so temp directories clean up cleanly.
    """

    def __init__(self, lock_path: Path, *, timeout_seconds: float = 30.0) -> None:
        self.lock_path = Path(lock_path)
        self.timeout_seconds = float(timeout_seconds)
        self._state: Optional[_ProcessLockState] = None

    def _get_state(self) -> _ProcessLockState:
        key = os.path.normcase(str(self.lock_path.resolve()))
        with _PATH_LOCKS_GUARD:
            st = _PATH_LOCKS.get(key)
            if st is None:
                st = _ProcessLockState()
                _PATH_LOCKS[key] = st
            return st

    def __enter__(self) -> "RepoFileLock":
        st = self._get_state()
        st.rlock.acquire()
        self._state = st
        fh: Optional[Any] = None
        try:
            if st.depth == 0:
                self.lock_path.parent.mkdir(parents=True, exist_ok=True)
                fd = os.open(str(self.lock_path), os.O_RDWR | os.O_CREAT, 0o600)
                try:
                    fh = os.fdopen(fd, "r+b")
                except Exception:
                    os.close(fd)
                    raise

                deadline = time.monotonic() + self.timeout_seconds
                if os.name == "nt":
                    while True:
                        fh.seek(0)
                        try:
                            msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
                            break
                        except OSError:
                            if time.monotonic() >= deadline:
                                raise TimeoutError(
                                    f"Timed out waiting for repository lock: {self.lock_path}"
                                )
                            time.sleep(0.005)
                else:
                    while True:
                        try:
                            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                            break
                        except OSError:
                            if time.monotonic() >= deadline:
                                raise TimeoutError(
                                    f"Timed out waiting for repository lock: {self.lock_path}"
                                )
                            time.sleep(0.005)
                st.fh = fh
            st.depth += 1
            return self
        except Exception:
            if fh is not None and st.fh is not fh:
                try:
                    fh.close()
                except OSError:
                    pass
            st.rlock.release()
            self._state = None
            raise

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        st = self._state
        self._state = None
        if st is None:
            return
        try:
            st.depth = max(0, st.depth - 1)
            if st.depth == 0 and st.fh is not None:
                fh = st.fh
                st.fh = None
                try:
                    if os.name == "nt":
                        try:
                            fh.seek(0)
                            msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
                        except OSError:
                            pass
                    else:
                        try:
                            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
                        except OSError:
                            pass
                finally:
                    fh.close()
        finally:
            st.rlock.release()


def encode_embedding_f64_b64(embedding: np.ndarray) -> str:
    """Encode a finite non-zero 1D embedding vector as canonical little-endian float64 base64."""
    raw = np.asarray(embedding)
    if raw.dtype.kind not in ("f", "i", "u"):
        raise ValueError(f"Embedding must be a real numeric vector (got dtype={raw.dtype}).")
    arr = np.ascontiguousarray(raw, dtype="<f8").reshape(-1)
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        raise ValueError("Embedding must be a non-empty finite numeric vector.")
    # Canonicalize -0.0 to +0.0 for cross-platform bit stability
    arr = np.where(arr == 0.0, 0.0, arr).astype("<f8", copy=False)
    nrm = float(np.linalg.norm(arr))
    if not math.isfinite(nrm) or nrm <= 1e-12:
        raise ValueError("Embedding vector must have non-zero norm.")
    return base64.b64encode(arr.tobytes()).decode("ascii")


def decode_embedding_f64_b64(encoded: str, expected_dim: int) -> np.ndarray:
    """Decode a canonical base64 little-endian float64 embedding vector."""
    if type(encoded) is not str or not encoded:
        raise JitIntegrityError("Encoded embedding must be a non-empty base64 string.")
    try:
        raw = base64.b64decode(encoded.encode("ascii"), validate=True)
    except Exception as exc:
        raise JitIntegrityError(f"Corrupted base64 embedding: {exc}") from exc
    if len(raw) != int(expected_dim) * 8:
        raise JitIntegrityError(
            f"Embedding byte length mismatch: expected {int(expected_dim) * 8}, got {len(raw)}."
        )
    arr = np.frombuffer(raw, dtype="<f8").copy()
    if not np.all(np.isfinite(arr)) or float(np.linalg.norm(arr)) <= 1e-12:
        raise JitIntegrityError("Decoded embedding is non-finite or zero-norm.")
    return arr


@dataclass(frozen=True)
class JitPaths:
    """Canonical directory and file paths for a `.jit` repository."""

    root: Path

    @property
    def audit_dir(self) -> Path:
        return self.root / "audit"

    @property
    def serve_dir(self) -> Path:
        return self.root / "serve"

    @property
    def wal_path(self) -> Path:
        return self.audit_dir / "wal.jsonl"

    @property
    def lock_path(self) -> Path:
        return self.audit_dir / ".lock"

    @property
    def keys_dir(self) -> Path:
        return self.audit_dir / "keys"

    @property
    def tombstones_path(self) -> Path:
        return self.audit_dir / "tombstones.json"

    @property
    def receipts_dir(self) -> Path:
        return self.audit_dir / "receipts"

    @property
    def head_path(self) -> Path:
        return self.serve_dir / "HEAD"

    @property
    def config_path(self) -> Path:
        return self.serve_dir / "config.json"

    @property
    def branches_dir(self) -> Path:
        return self.serve_dir / "branches"

    def branch_path(self, branch: str) -> Path:
        clean = validate_branch_name(branch)
        return self.branches_dir / f"{clean}.json"

    def receipt_path(self, receipt_id: str) -> Path:
        return self.receipts_dir / f"{receipt_id}.json"


def _parse_wal_lines(wal_path: Path) -> Tuple[List[Dict[str, Any]], Optional[str], bool]:
    """Parse `.jit/audit/wal.jsonl`, distinguishing torn trailing lines from interior corruption.

    Returns `(events, torn_tail_error, missing_trailing_newline)`.
    Raises `JitIntegrityError` immediately if any non-final (interior) line is corrupt.
    """
    if not wal_path.is_file():
        return [], None, False
    events: List[Dict[str, Any]] = []
    raw_bytes = wal_path.read_bytes()
    if not raw_bytes:
        return events, None, False
    missing_trailing_nl = not raw_bytes.endswith(b"\n")
    lines = raw_bytes.splitlines()
    torn_tail_error: Optional[str] = None
    total_lines = len(lines)
    for line_no, raw_line in enumerate(lines, 1):
        is_last = line_no == total_lines
        if not raw_line.strip():
            msg = f"Unexpected blank line in WAL at line {line_no}."
            if is_last:
                torn_tail_error = f"Torn or blank trailing line in WAL at line {line_no}."
                break
            raise JitIntegrityError(msg)
        try:
            obj = loads_strict_json(raw_line)
        except Exception as exc:
            if is_last:
                torn_tail_error = f"Torn trailing partial JSON line in WAL at line {line_no}: {exc}"
                break
            raise JitIntegrityError(f"Malformed JSON in WAL at line {line_no}: {exc}") from exc
        if not isinstance(obj, dict):
            if is_last:
                torn_tail_error = f"Torn trailing non-object entry in WAL at line {line_no}."
                break
            raise JitIntegrityError(f"WAL entry at line {line_no} is not a JSON object.")
        events.append(obj)
    return events, torn_tail_error, missing_trailing_nl


def read_wal_events(wal_path: Path, *, tolerate_torn_tail: bool = False) -> List[Dict[str, Any]]:
    """Read events from `.jit/audit/wal.jsonl`.

    When `tolerate_torn_tail=False` (default), raises `JitIntegrityError` on any torn trailing
    partial JSON line. When `tolerate_torn_tail=True`, safely returns the valid prefix events
    so read-only recovery/inspection commands do not crash unexpectedly.
    """
    events, torn_tail_error, _missing_nl = _parse_wal_lines(wal_path)
    if torn_tail_error is not None and not tolerate_torn_tail:
        raise JitIntegrityError(torn_tail_error)
    return events


def verify_wal_chain(wal_path: Path) -> Tuple[bool, int, str, List[str]]:
    """Verify full hash-chain integrity of `.jit/audit/wal.jsonl` (fail-closed on torn tails).

    Returns `(ok, event_count, tip_hash, errors)`.
    """
    errors: List[str] = []
    if not wal_path.is_file():
        return False, 0, GENESIS_WAL_HASH, [f"Missing audit WAL file: {wal_path}"]
    try:
        events, torn_tail_error, missing_trailing_nl = _parse_wal_lines(wal_path)
    except JitIntegrityError as exc:
        return False, 0, GENESIS_WAL_HASH, [str(exc)]

    prev_hash = GENESIS_WAL_HASH
    expected_seq = 1
    required_keys = {
        "seq",
        "prev_hash",
        "event_hash",
        "timestamp_utc",
        "event_type",
        "branch",
        "item_id",
        "parent_ids",
        "source_uri",
        "content_sha256",
        "metadata",
    }
    for idx, ev in enumerate(events, 1):
        if set(ev.keys()) != required_keys:
            errors.append(f"WAL line {idx} keys mismatch: {sorted(ev.keys())}")
            continue
        if type(ev["seq"]) is not int or ev["seq"] != expected_seq:
            errors.append(f"WAL line {idx} sequence mismatch: expected {expected_seq}, got {ev['seq']!r}")
        if ev["prev_hash"] != prev_hash:
            errors.append(f"WAL line {idx} prev_hash broken: expected {prev_hash}, got {ev['prev_hash']!r}")
        if ev["event_type"] not in WAL_EVENT_TYPES:
            errors.append(f"WAL line {idx} unknown event_type: {ev['event_type']!r}")
        if not is_lower_hex(ev["event_hash"], 64):
            errors.append(f"WAL line {idx} invalid event_hash format.")
        else:
            recomputed = compute_wal_event_hash(ev)
            if recomputed != ev["event_hash"]:
                errors.append(
                    f"WAL line {idx} event_hash tamper detected: stored={ev['event_hash']} != computed={recomputed}"
                )
        prev_hash = str(ev["event_hash"])
        expected_seq += 1

    if torn_tail_error is not None:
        errors.append(torn_tail_error)
    elif missing_trailing_nl:
        errors.append("WAL file missing terminating newline (possible torn trailing write).")

    return len(errors) == 0, len(events), prev_hash, errors


def append_wal_event(
    wal_path: Path,
    *,
    event_type: str,
    branch: str,
    item_id: str,
    parent_ids: Sequence[str] = (),
    source_uri: str = "",
    content_sha256: str = "",
    metadata: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Atomically append one hash-chained, fsynced event line to `.jit/audit/wal.jsonl`."""
    if event_type not in WAL_EVENT_TYPES:
        raise ValueError(f"Unsupported WAL event_type: {event_type!r}")
    events, torn_tail_error, missing_trailing_nl = _parse_wal_lines(wal_path)
    if torn_tail_error is not None:
        raise JitIntegrityError(torn_tail_error)
    if missing_trailing_nl:
        raise JitIntegrityError("WAL file missing terminating newline (possible torn trailing write).")
    if events:
        last = events[-1]
        seq = int(last["seq"]) + 1
        prev_hash = str(last["event_hash"])
    else:
        seq = 1
        prev_hash = GENESIS_WAL_HASH

    record: Dict[str, Any] = {
        "seq": seq,
        "prev_hash": prev_hash,
        "timestamp_utc": utc_now_iso(),
        "event_type": str(event_type),
        "branch": str(branch),
        "item_id": str(item_id),
        "parent_ids": sorted(str(p) for p in parent_ids),
        "source_uri": str(source_uri),
        "content_sha256": str(content_sha256),
        "metadata": dict(metadata) if metadata is not None else {},
    }
    record["event_hash"] = compute_wal_event_hash(record)

    line = (json.dumps(record, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False) + "\n").encode(
        "ascii"
    )
    existing = wal_path.read_bytes() if wal_path.is_file() else b""
    atomic_write_bytes(wal_path, existing + line)
    return record


class TombstoneRegistry:
    """Permanent Sticky C* tombstone registry stored strictly in `.jit/audit/tombstones.json`.

    Tracks tombstoned `item_id`s, normalized canonical `content_sha256` hashes, and C* roles
    per branch (inherited when creating new branches; unioned across all branches for repo audit).
    """

    def __init__(
        self,
        *,
        by_branch: Optional[Dict[str, Dict[str, Set[str]]]] = None,
        records: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> None:
        self.by_branch: Dict[str, Dict[str, Set[str]]] = {}
        if by_branch:
            for br, entry in by_branch.items():
                self.by_branch[str(br)] = {
                    "item_ids": set(entry.get("item_ids", ())),
                    "content_sha256": set(entry.get("content_sha256", ())),
                    "roles": set(entry.get("roles", ())),
                }
        self.records: Dict[str, Dict[str, Any]] = dict(records) if records else {}

    def ensure_branch(self, branch: str) -> Dict[str, Set[str]]:
        if branch not in self.by_branch:
            self.by_branch[branch] = {
                "item_ids": set(),
                "content_sha256": set(),
                "roles": set(),
            }
        return self.by_branch[branch]

    def inherit_branch(self, source_branch: str, target_branch: str) -> None:
        src = self.ensure_branch(source_branch)
        self.by_branch[target_branch] = {
            "item_ids": set(src["item_ids"]),
            "content_sha256": set(src["content_sha256"]),
            "roles": set(src["roles"]),
        }

    def add_tombstone(
        self,
        branch: str,
        *,
        item_id: str,
        content_hash: str,
        role_key: Optional[str] = None,
        reason: str = "user_forget",
        receipt_id: str = "",
        excised_at_utc: Optional[str] = None,
    ) -> None:
        bucket = self.ensure_branch(branch)
        bucket["item_ids"].add(str(item_id))
        if content_hash:
            bucket["content_sha256"].add(str(content_hash))
        if role_key:
            bucket["roles"].add(str(role_key))
        rec_key = f"{branch}:{item_id}"
        self.records[rec_key] = {
            "branch": str(branch),
            "item_id": str(item_id),
            "content_sha256": str(content_hash),
            "reason": str(reason),
            "receipt_id": str(receipt_id),
            "excised_at_utc": excised_at_utc or utc_now_iso(),
        }

    def branch_item_ids(self, branch: str) -> Set[str]:
        bucket = self.by_branch.get(branch)
        return set(bucket["item_ids"]) if bucket else set()

    def branch_content_hashes(self, branch: str) -> Set[str]:
        bucket = self.by_branch.get(branch)
        return set(bucket["content_sha256"]) if bucket else set()

    def branch_roles(self, branch: str) -> Set[str]:
        bucket = self.by_branch.get(branch)
        return set(bucket["roles"]) if bucket else set()

    def all_item_ids(self) -> Set[str]:
        out: Set[str] = set()
        for bucket in self.by_branch.values():
            out.update(bucket["item_ids"])
        return out

    def all_content_hashes(self) -> Set[str]:
        out: Set[str] = set()
        for bucket in self.by_branch.values():
            out.update(bucket["content_sha256"])
        return out

    def all_roles(self) -> Set[str]:
        out: Set[str] = set()
        for bucket in self.by_branch.values():
            out.update(bucket["roles"])
        return out

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": TOMBSTONES_SCHEMA_VERSION,
            "tombstoned_item_ids": sorted(self.all_item_ids()),
            "tombstoned_content_sha256": sorted(self.all_content_hashes()),
            "tombstoned_roles": sorted(self.all_roles()),
            "by_branch": {
                br: {
                    "item_ids": sorted(bucket["item_ids"]),
                    "content_sha256": sorted(bucket["content_sha256"]),
                    "roles": sorted(bucket["roles"]),
                }
                for br, bucket in sorted(self.by_branch.items())
            },
            "records": {k: self.records[k] for k in sorted(self.records.keys())},
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "TombstoneRegistry":
        if not isinstance(data, Mapping):
            raise JitIntegrityError("tombstones.json root must be a JSON object.")
        if data.get("schema_version") != TOMBSTONES_SCHEMA_VERSION:
            raise JitIntegrityError(f"Unsupported tombstones schema_version: {data.get('schema_version')!r}")
        raw_by_branch = data.get("by_branch")
        if not isinstance(raw_by_branch, Mapping):
            raise JitIntegrityError("tombstones.json missing 'by_branch' mapping.")
        by_branch: Dict[str, Dict[str, Set[str]]] = {}
        for br, entry in raw_by_branch.items():
            if not isinstance(entry, Mapping):
                raise JitIntegrityError(f"Malformed tombstone branch entry for {br!r}.")
            by_branch[str(br)] = {
                "item_ids": set(str(x) for x in entry.get("item_ids", ())),
                "content_sha256": set(str(x) for x in entry.get("content_sha256", ())),
                "roles": set(str(x) for x in entry.get("roles", ())),
            }
        raw_records = data.get("records", {})
        records = dict(raw_records) if isinstance(raw_records, Mapping) else {}
        return cls(by_branch=by_branch, records=records)

    def save(self, path: Path) -> None:
        atomic_write_json(path, self.to_dict())

    @classmethod
    def load(cls, path: Path) -> "TombstoneRegistry":
        if not path.is_file():
            raise JitIntegrityError(f"Missing Sticky C* tombstones registry: {path}")
        try:
            data = loads_strict_json(path.read_bytes())
        except Exception as exc:
            raise JitIntegrityError(f"Corrupted tombstones.json: {exc}") from exc
        return cls.from_dict(data)


def read_repo_config(paths: JitPaths) -> Dict[str, Any]:
    """Read repository serving configuration from `.jit/serve/config.json`.

    Falls back cleanly to `DEFAULT_EMBEDDING_DIM` for legacy repositories created before v0.3.3
    that do not yet have a `config.json` manifest.
    """
    cpath = paths.config_path
    if not cpath.is_file():
        return {
            "schema_version": CONFIG_SCHEMA_VERSION,
            "embedding_dim": int(DEFAULT_EMBEDDING_DIM),
        }
    try:
        data = loads_strict_json(cpath.read_bytes())
    except Exception as exc:
        raise JitIntegrityError(f"Corrupted repo config file {cpath}: {exc}") from exc
    if not isinstance(data, dict):
        raise JitIntegrityError(f"Repo config file {cpath} must be a JSON object.")
    if data.get("schema_version") != CONFIG_SCHEMA_VERSION:
        raise JitIntegrityError(
            f"Unsupported repo config schema_version in {cpath}: {data.get('schema_version')!r}"
        )
    allowed_keys = {"schema_version", "embedding_dim"}
    if set(data.keys()) != allowed_keys:
        raise JitIntegrityError(
            f"Repo config hygiene violation in {cpath}: keys={sorted(data.keys())} != {sorted(allowed_keys)}"
        )
    dim = data.get("embedding_dim")
    if type(dim) is not int or dim <= 0:
        raise JitIntegrityError(
            f"Invalid embedding_dim in repo config {cpath}: {dim!r}"
        )
    return data


def write_repo_config(paths: JitPaths, *, embedding_dim: int) -> None:
    """Atomically write repository serving configuration to `.jit/serve/config.json`."""
    if isinstance(embedding_dim, bool):
        raise ValueError(f"embedding_dim must be a positive integer (got {embedding_dim!r}).")
    dim_i = int(embedding_dim)
    if dim_i <= 0:
        raise ValueError(f"embedding_dim must be > 0 (got {embedding_dim!r}).")
    payload: Dict[str, Any] = {
        "schema_version": CONFIG_SCHEMA_VERSION,
        "embedding_dim": dim_i,
    }
    atomic_write_json(paths.config_path, payload)


def read_head(paths: JitPaths) -> str:
    """Read active branch name from `.jit/serve/HEAD`."""
    if not paths.head_path.is_file():
        raise JitIntegrityError(f"Missing HEAD file: {paths.head_path}")
    return validate_branch_name(paths.head_path.read_text(encoding="utf-8").strip())


def write_head(paths: JitPaths, branch: str) -> None:
    """Atomically write active branch name to `.jit/serve/HEAD`."""
    clean = validate_branch_name(branch)
    atomic_write_bytes(paths.head_path, (clean + "\n").encode("utf-8"))


def list_branches(paths: JitPaths) -> List[str]:
    """List all branches present in `.jit/serve/branches/` canonically sorted."""
    if not paths.branches_dir.is_dir():
        return []
    out: List[str] = []
    for entry in sorted(paths.branches_dir.iterdir(), key=lambda p: p.name):
        if entry.is_file() and entry.suffix == ".json" and not entry.name.startswith("."):
            out.append(entry.stem)
    return sorted(out)


def read_branch_serve(paths: JitPaths, branch: str) -> Dict[str, Any]:
    """Load pure `D_serve` branch state from `.jit/serve/branches/<branch>.json`."""
    bpath = paths.branch_path(branch)
    if not bpath.is_file():
        raise JitBranchError(f"Branch {branch!r} does not exist.")
    try:
        data = loads_strict_json(bpath.read_bytes())
    except Exception as exc:
        raise JitIntegrityError(f"Corrupted branch serve file {bpath}: {exc}") from exc
    if not isinstance(data, dict):
        raise JitIntegrityError(f"Branch serve file {bpath} must be a JSON object.")
    if data.get("schema_version") != BRANCH_SCHEMA_VERSION:
        raise JitIntegrityError(f"Unsupported branch schema_version in {bpath}: {data.get('schema_version')!r}")
    allowed_keys = {"schema_version", "branch", "embedding_dim", "facts", "rules"}
    if set(data.keys()) != allowed_keys:
        raise JitIntegrityError(
            f"D_serve hygiene violation in {bpath}: keys={sorted(data.keys())} != {sorted(allowed_keys)}"
        )
    return data


def write_branch_serve(
    paths: JitPaths,
    *,
    branch: str,
    embedding_dim: int,
    facts: Sequence[Mapping[str, Any]],
    rules: Sequence[Mapping[str, Any]],
) -> None:
    """Atomically write pure `D_serve` branch projection (ZERO tombstones, ZERO audit history)."""
    clean_branch = validate_branch_name(branch)
    canon_facts = sorted(
        (
            {
                "item_id": str(f["item_id"]),
                "text": str(f["text"]),
                "source": str(f.get("source", "")),
                "parents": sorted(set(str(p) for p in f.get("parents", ()))),
                "embedding_f64_b64": f.get("embedding_f64_b64", None),
            }
            for f in facts
        ),
        key=lambda x: x["item_id"],
    )
    canon_rules = sorted(
        (
            {
                "item_id": str(r["item_id"]),
                "text": str(r["text"]),
                "priority": int(r.get("priority", 1)),
                "source": str(r.get("source", "")),
                "parents": sorted(set(str(p) for p in r.get("parents", ()))),
            }
            for r in rules
        ),
        key=lambda x: (x["priority"], x["item_id"]),
    )
    payload: Dict[str, Any] = {
        "schema_version": BRANCH_SCHEMA_VERSION,
        "branch": clean_branch,
        "embedding_dim": int(embedding_dim),
        "facts": canon_facts,
        "rules": canon_rules,
    }
    atomic_write_json(paths.branch_path(clean_branch), payload)


__all__ = [
    "BRANCH_SCHEMA_VERSION",
    "CONFIG_SCHEMA_VERSION",
    "JitPaths",
    "RepoFileLock",
    "TOMBSTONES_SCHEMA_VERSION",
    "TombstoneRegistry",
    "WAL_EVENT_TYPES",
    "append_wal_event",
    "atomic_write_bytes",
    "atomic_write_json",
    "decode_embedding_f64_b64",
    "encode_embedding_f64_b64",
    "list_branches",
    "read_branch_serve",
    "read_head",
    "read_repo_config",
    "read_wal_events",
    "validate_branch_name",
    "validate_item_id",
    "verify_wal_chain",
    "write_branch_serve",
    "write_head",
    "write_repo_config",
]

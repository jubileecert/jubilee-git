"""Structured exception hierarchy for jubilee-git (zero assert, fail-closed)."""

from __future__ import annotations

from typing import Optional


class JitError(Exception):
    """Base error for all jubilee-git operations."""

    code: str = "JIT_ERROR"

    def __init__(self, message: str, *, code: Optional[str] = None) -> None:
        super().__init__(message)
        if code is not None:
            self.code = str(code)


class JitRepoNotFoundError(JitError):
    """Raised when no initialized .jit repository exists at the target path."""

    code = "REPO_NOT_FOUND"


class JitNotFoundError(JitError):
    """Raised when a requested item, parent, receipt, or resource does not exist."""

    code = "ITEM_NOT_FOUND"


class JitDuplicateItemError(JitError):
    """Raised when attempting to commit an item_id that is already active on the branch."""

    code = "DUPLICATE_ITEM"


class JitStickyBlockedError(JitError):
    """Raised when Sticky C* blocks re-enrollment of a tombstoned ID, content hash, or parent."""

    code = "STICKY_CSTAR_BLOCKED"

    def __init__(
        self,
        message: str,
        *,
        reason: str = "STICKY_CSTAR_BLOCKED",
        item_id: Optional[str] = None,
        blocked_by: Optional[str] = None,
    ) -> None:
        super().__init__(message, code=reason)
        self.reason = str(reason)
        self.item_id = item_id
        self.blocked_by = blocked_by


class JitBranchError(JitError):
    """Raised on invalid, missing, or duplicate branch operations."""

    code = "BRANCH_ERROR"


class JitIntegrityError(JitError):
    """Raised when Hot==Cold, WAL hash chain, D_serve isolation, or receipt crypto checks fail."""

    code = "INTEGRITY_ERROR"


class JitWitnessError(JitError):
    """Raised when optional external witness counter-signing fails."""

    code = "WITNESS_ERROR"


__all__ = [
    "JitBranchError",
    "JitDuplicateItemError",
    "JitError",
    "JitIntegrityError",
    "JitNotFoundError",
    "JitRepoNotFoundError",
    "JitStickyBlockedError",
    "JitWitnessError",
]
